import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import run_tabletop_demo as demo


def apply_retreat(t, targets, order, args, limits, side="right", full=False):
    """Position-only, damped FK/IK offset on the selected seven recorded arm joints."""
    import xml.etree.ElementTree as ET
    urdf=ROOT/'.cache/assets/unitreerobotics/unitree_ros/robots/g1_with_brainco_hand/g1_29dof_mode_15_brainco_hand.urdf'
    children={j.find('child').get('link'):j for j in ET.parse(urdf).getroot().findall('joint')}
    def rot(axis,theta):
        x,y,z=axis
        k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        return np.eye(3)+np.sin(theta)*k+(1-np.cos(theta))*(k@k)
    chain=[]
    link=side+'_wrist_yaw_link'
    while link!='pelvis':
        j=children[link];link=j.find('parent').get('link')
        o=j.find('origin'); r,p,y=map(float,o.get('rpy','0 0 0').split()); xyz=list(map(float,o.get('xyz','0 0 0').split()))
        om=rot((0,0,1),y)@rot((0,1,0),p)@rot((1,0,0),r)
        name=j.get('name'); a=j.find('axis')
        axis=None if a is None else np.fromstring(a.get('xyz'),sep=' ')
        chain.append((order.index(name) if name in order else None,np.asarray(xyz),om,axis))
    chain.reverse()
    ids=np.array([order.index(side+'_'+a+'_joint') for a in demo.ARM_AXES])
    lo=np.array([limits[order[i]]['lower'] for i in ids]); hi=np.array([limits[order[i]]['upper'] for i in ids])
    def fk(q):
        x=np.zeros(3); r=np.eye(3); origins={}; axes={}
        for i,d,o,a in chain:
            x=x+r@d;r=r@o
            if i is not None and a is not None:
                origins[i]=x.copy();axes[i]=r@a;r=r@rot(a,q[i])
        jac=np.stack([np.cross(axes[i],x-origins[i]) for i in ids],axis=1)
        return x,jac,r,np.stack([axes[i] for i in ids],axis=1)
    startup=getattr(args,'startup',False)
    offset=np.asarray(args.retreat_xyz)
    indices=range(len(t)) if full else (np.flatnonzero(t<t[0]+1.0) if startup else np.flatnonzero(t>args.release_at+args.retreat_delay))
    for step in indices:
        u=1.0 if full else (np.clip((t[0]+1.0-t[step])/.65,0,1) if startup else np.clip((t[step]-args.release_at-args.retreat_delay)/.55,0,1))
        q=targets[step].copy()
        x0,_,r0,_=fk(q)
        goal=x0+(u*u*(3-2*u))*offset
        for _ in range(5):
            x,j,r,w=fk(q)
            e=goal-x
            if getattr(args,'lock_orientation',False):
                e=np.r_[e, .06*.5*sum((np.cross(r[:,i],r0[:,i]) for i in range(3)))]
                j=np.vstack((j,.06*w))
            dq=j.T@np.linalg.solve(j@j.T+.004**2*np.eye(len(e)),e)
            q[ids]=np.clip(q[ids]+np.clip(dq,-.12,.12),lo,hi)
        targets[step,ids]=q[ids]


def run(args,physics):
    import torch
    from pxr import Usd, UsdGeom, Gf, UsdPhysics
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext, UsdFileCfg
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import NewtonManager

    body,hands=demo.read_mapping()
    inp=np.load(args.input,allow_pickle=False)
    ts=inp['timestamp'].astype('float64')
    q=inp['observation.state']
    if not (q.shape==(len(ts),29) and np.all(np.diff(ts)>0) and np.isfinite(q).all()):
        raise ValueError('invalid body data/time')
    limits={c['joint']:c['urdf_limits'] for group in hands.values() for c in group}
    mimic={m['joint']:(c['joint'],m['multiplier'],m['offset_rad'])
           for group in hands.values() for c in group for m in c['mimic']}
    order=list(body)+list(limits)
    schema=json.loads((ROOT/'runtime/frame_cache/manifest.json').read_text())
    assert schema['state_names']==list(body)
    assert schema['action_names']==list(body)+['left_grasp_cmd','right_grasp_cmd']
    dt=1/240
    if args.start < ts[0] or args.end > ts[-1]+1e-5:
        raise ValueError('requested window outside recording')
    total=round((args.end-args.start)*240)
    if total%10: raise ValueError('window duration must be a multiple of 1/24 second')
    t=args.start+np.arange(total+1)*dt
    targets=np.stack([np.interp(t,ts,v) for v in q.T],axis=1)
    for j,n in enumerate(body):
        if targets[:,j].min()<body[n]['lower']-.005 or targets[:,j].max()>body[n]['upper']+.005:
            raise ValueError('recording exceeds joint limit: '+n)
    if args.place_arm_hold is not None:
        if args.release_at is None or not args.start < args.place_arm_hold < args.release_at:
            raise ValueError('placement hold requires a time before release')
        stamp=args.place_arm_hold
        ids=[list(body).index('right_'+axis+'_joint') for axis in demo.ARM_AXES]
        anchor=np.array([np.interp(stamp,t,targets[:,i]) for i in ids])
        alpha=np.clip((t-stamp)/.15,0,1)*np.clip((args.release_at+1.7-t)/.6,0,1)
        alpha=(alpha*alpha*(3-2*alpha))[:,None]
        targets[:,ids]=(1-alpha)*targets[:,ids]+alpha*anchor
    if args.approach_lift_m:
        from types import SimpleNamespace
        apply_retreat(t, targets, list(body), SimpleNamespace(startup=True,retreat_xyz=[0.,0.,args.approach_lift_m]),body)
    if args.retreat_xyz is not None:
        if args.release_at is None: raise ValueError('retreat requires release time')
        apply_retreat(t, targets, list(body), args, body)
    if any(args.bottle_xy):
        from types import SimpleNamespace
        apply_retreat(t,targets,list(body),SimpleNamespace(retreat_xyz=[*args.bottle_xy,0.],lock_orientation=True),body,full=True)
    if args.left_clear_xyz is not None:
        from types import SimpleNamespace
        apply_retreat(t, targets, list(body), SimpleNamespace(retreat_xyz=args.left_clear_xyz),body,side='left',full=True)
    # Scalar from original recording. Use recorded median hand opening as the
    # retarget pose for 0, and the median settled closure for 1. Sensor scale
    # assumed 0..1000 as device units, not calibrated joint radians.
    hand_cal={}
    for side,group in hands.items():
        cmd=inp[f'action.{side}_grasp_cmd']
        idx=np.searchsorted(ts,t,side='right').clip(1,len(ts))-1
        u=cmd[idx].copy()
        if side=='right' and args.release_at is not None:
            u[t>=args.release_at]=0.0
        raw=inp[f'state.{side}_hand_joint']
        op=np.median(raw[cmd==0],axis=0)
        closed=np.flatnonzero(cmd==1)
        cl=np.median(raw[closed[len(closed)//4:3*len(closed)//4]],axis=0) if len(closed)>8 else op
        hand_cal[side]={'open_device':op.tolist(),'closed_device':cl.tolist()}
        scal=op+u[:,None]*(cl-op)
        ranges=np.asarray([c['model_command_range_rad'] for c in group])
        targets=np.c_[targets,ranges[:,0]+np.clip(scal/1000,0,1)*(ranges[:,1]-ranges[:,0])]
    hand_map=[]
    for side in ('left','right'):
        group=hands[side]
        vals=hand_cal[side]
        ranges=np.asarray([c['model_command_range_rad'] for c in group])
        hand_map.append((ranges,np.asarray(vals['open_device']),np.asarray(vals['closed_device'])))
    bound=np.asarray([(v['lower'],v['upper']) for v in body.values()])
    initial=dict(zip(order,targets[0].tolist(),strict=True))
    initial.update({n:initial[l]*m+o for n,(l,m,o) in mimic.items()})
    out=args.output.resolve()
    clean=args.scene.resolve(strict=True) if args.scene else ROOT/'scenes/real_capture_v2_clean/scene.usda'
    if any(args.bottle_xy):
        variant=out/'layout.usda'
        layer=Usd.Stage.CreateNew(str(variant))
        layer.GetRootLayer().subLayerPaths=[str(clean)]
        obj=UsdGeom.Xformable(layer.GetPrimAtPath('/World/Capture/Bottle'))
        assert obj
        ops=obj.GetOrderedXformOps()
        shift=obj.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,'mimicLayoutXY')
        shift.Set(Gf.Vec3d(*args.bottle_xy,0.))
        obj.SetXformOpOrder([shift,*ops],obj.GetResetXformStack())
        layer.GetRootLayer().Save()
        clean=variant
    work=out/'capture_wrapper.usda'
    work.write_text('#usda 1.0\n(defaultPrim = "Capture")\ndef Xform "Capture" (prepend references = @'+str(clean)+'@</World/Capture>) {}\n')
    sim=SimulationContext(SimulationCfg(physics=physics,device=args.device,dt=dt,render_interval=10,use_newton_actuators=False))
    cfg=InteractiveSceneCfg(num_envs=1,env_spacing=1.0)
    cfg.workcell=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Capture',spawn=UsdFileCfg(usd_path=str(work)))
    cfg.robot=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',
        spawn=UsdFileCfg(usd_path=str(demo.ROBOT),variants={'Physics':'mujoco'},fix_root_link=True),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(args.pelvis),joint_pos=initial),
        actuators={'body':demo.group_actuator(body,110.,2.5,.02),'hands':demo.group_actuator(limits,2.,.06,.001)})
    cfg.bottle_contact=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Capture/Bottle')
    NewtonManager.request_extended_contact_attribute('force')
    scene=instantiate(cfg)
    sim.reset(); scene.reset()
    model=NewtonManager.get_model()
    robot=scene['robot']
    assert robot.is_fixed_base and model.constraint_mimic_count==len(mimic)
    assert set(robot.joint_names)==set(order)|set(mimic)
    ids=torch.tensor([robot.joint_names.index(n) for n in order],device=args.device)
    targets=torch.as_tensor(targets,device=args.device,dtype=torch.float32)
    robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
    sim.forward()
    bottle,=[i for i,n in enumerate(model.body_label) if n.endswith('/Capture/Bottle')]
    palm,=[i for i,n in enumerate(model.body_label) if n.endswith('/right_wrist_yaw_link')]
    tips=[i for i,n in enumerate(model.body_label) if '/right_' in n and any(f in n for f in ('thumb','index','middle','ring','pinky'))]
    bsh=set(model.body_shapes[bottle])
    left_links=[i for i,n in enumerate(model.body_label) if '/left_shoulder_pitch_link' in n]
    lsh={i for j in left_links for i in model.body_shapes[j]}
    assert len(left_links)>=8 and len(lsh)>=6, (left_links,lsh)
    labels=list(model.shape_label)
    print('Left audited shapes:', [labels[i] for i in sorted(lsh)],flush=True)
    lcount={}; lfirst={}; tissue_count={}; nframes=0
    samples=[]; rows=[]
    print('Finger links:',[model.body_label[i] for i in tips],flush=True)
    paths=[str(n).replace('/World/envs/env_0','/World') for n in model.body_label]
    queue=[]
    clamped=0
    call=0
    applied=targets[0:1]
    prev_applied=applied
    hands_now=[float(inp[f'action.{side}_grasp_cmd'][np.searchsorted(ts,t[0],side='right')-1]) for side in ('left','right')]
    if args.bridge and not args.recorded:
        (args.bridge/'body_labels.json').write_text(json.dumps(paths))
    def corrected(frame):
        nonlocal branch_q, retreat_q
        if branch_q is None:
            branch_q=applied[0,:29].cpu().numpy().astype(np.float64).copy()
            arr=branch_q.copy()[None]
            from types import SimpleNamespace
            opts=SimpleNamespace(retreat_xyz=args.retreat_correction,lock_orientation=True)
            apply_retreat(np.array([0.]),arr,list(body),opts,body,full=True)
            retreat_q=arr[0]
        u=np.clip((frame-args.branch-args.release_wait-args.hold_open)/28.,0.,1.)
        q=branch_q+(retreat_q-branch_q)*(u*u*(3-2*u))
        return np.r_[q,0.,float(frame<args.branch+args.release_wait)]
    branch_q=retreat_q=None
    def query(x,q,frame):
        nonlocal call
        call+=1
        if args.recorded:
            pred=np.load(args.recorded/f'action.{call}.npy',allow_pickle=False)
            return list(pred[:args.consume])
        tmp=args.bridge/f'request.{call}.tmp'
        with tmp.open('wb') as f: np.savez(f,poses=x,state=q,frame=np.array(frame,dtype=np.int32))
        tmp.replace(args.bridge/f'request.{call}.npz')
        dest=args.bridge/f'action.{call}.npy'
        until=time.monotonic()+180
        while not dest.is_file():
            if time.monotonic()>until: raise TimeoutError(f'no actions for query {call}')
            time.sleep(.015)
        pred=np.load(dest,allow_pickle=False)
        assert pred.shape==(16,31) and np.isfinite(pred).all()
        return list(pred[:args.consume])

    for step,ti in enumerate(t):
        if step:
            if args.bridge and (step-1)%10==0:
                frame=(step-1)//10
                if args.recorded and frame>=args.branch:
                    decision=corrected(frame)
                else:
                    if not queue:
                        x=NewtonManager.get_state_0().body_q.numpy().copy()
                        q=robot.data.joint_pos.torch[0,ids[:29]].cpu().numpy().copy()
                        queue=query(x,q,frame)
                    decision=queue.pop(0)
                bounded=np.clip(decision[:29],bound[:,0],bound[:,1])
                clamped+=int(np.count_nonzero(bounded!=decision[:29]))
                vals=[bounded]
                hands_now=(decision[-2:]>=.5).astype(int).tolist()
                for u,(ranges,op,cl) in zip(hands_now,hand_map,strict=True):
                    scal=op+u*(cl-op)
                    vals.append(ranges[:,0]+np.clip(scal/1000,0,1)*(ranges[:,1]-ranges[:,0]))
                prev_applied=applied
                applied=torch.as_tensor(np.concatenate(vals)[None],device=args.device,dtype=torch.float32)
            elif not args.bridge:
                k=min(total,1+((step-1)//10)*10) if args.teacher_zoh else step
                applied=targets[k:k+1]
                if args.teacher_zoh and args.interpolate:
                    i0=((step-1)//10)*10
                    i1=i0+10
                    scale=(step-i0)/10.
                    q_exact=targets[i0:i0+1,:29]*(1-scale)+targets[i1:i1+1,:29]*scale
                    applied=torch.cat([q_exact,applied[:,29:]],dim=-1)
                if step%10==0:
                    idx_g=np.searchsorted(ts,t[k],side='right').clip(1,len(ts))-1
                    hands_now=[float(inp['action.left_grasp_cmd'][idx_g]),
                               float(inp['action.right_grasp_cmd'][idx_g] if args.release_at is None or t[k]<args.release_at else 0)]
            command=applied
            if args.bridge and args.interpolate:
                ratio=(((step-1)%10)+1)/10.
                q_ramp=prev_applied[:,:29]*(1-ratio)+applied[:,:29]*ratio
                command=torch.cat([q_ramp,applied[:,29:]],dim=-1)
            robot.actuators.target_command.set_position_index(value=command,joint_ids=ids)
            scene.write_data_to_sim(); sim.step(render=False); scene.update(dt)
        contacts=NewtonManager.get_contacts()
        nc=int(contacts.rigid_contact_count.numpy()[0])
        pairs=list(zip(contacts.rigid_contact_shape0.numpy()[:nc],contacts.rigid_contact_shape1.numpy()[:nc]))
        if step:
            nframes+=1
            others={labels[j] if j>=0 else 'unlabelled_world' for p in pairs for i,j in (p,p[::-1]) if i in lsh and j not in lsh}
            for n in others:
                lcount[n]=lcount.get(n,0)+1
                lfirst.setdefault(n,float(ti))
            for n in {labels[j] for p in pairs for i,j in (p,p[::-1]) if i>=0 and j>=0 and '/Capture/TissuePack/' in labels[i] and '/Capture/TissuePack/' not in labels[j]}:
                tissue_count[n]=tissue_count.get(n,0)+1
        if step%10 and step!=total: continue
        x=NewtonManager.get_state_0().body_q.numpy().copy()
        assert np.isfinite(x).all()
        partners=sorted({labels[j] for p in pairs for i,j in (p,p[::-1]) if i in bsh and j>=0})
        idx=np.searchsorted(ts,ti,side='right').clip(1,len(ts))-1
        rows.append({'source_time_s':float(ti),'frame_index':int(idx),'source_right_grasp_cmd':float(inp['action.right_grasp_cmd'][idx]),
                     'left_grasp_cmd':hands_now[0],
                     'right_grasp_cmd':hands_now[1],
                     'bottle_xyz':x[bottle,:3].tolist(),'bottle_quat_xyzw':x[bottle,3:].tolist(),'wrist_xyz':x[palm,:3].tolist(),'finger_xyz':x[tips,:3].tolist(),
                     'body_measured_sim_rad':robot.data.joint_pos.torch[0,ids[:29]].cpu().tolist(),
                     'body_reference_rad':applied[0,:29].cpu().tolist(),'contact_partners':partners})
        samples.append(x)
    (out/'left_contacts.json').write_text(json.dumps({
        'ticks':nframes,'hz':240,'left_shape_labels':[labels[i] for i in sorted(lsh)],
        'other_shape_tick_counts':lcount,'first_touched_source_s':lfirst,'tissue_other_shape_tick_counts':tissue_count,
    },indent=2)+'\n')
    trace=out/'trajectory.jsonl'
    with trace.open('x') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    heights=np.asarray([r['bottle_xyz'][2] for r in rows])
    err=np.asarray([np.array(r['body_measured_sim_rad'])-r['body_reference_rad'] for r in rows])
    report={'source_window_s':[args.start,args.end],'fixed_pelvis_m':args.pelvis,'backend':sim.physics_manager.__name__,
        'source_joint_order_assumption':'G1 MuJoCo/URDF 29 order; packet labels are generic joint_N',
        'bottle_xy_offset_m':args.bottle_xy,'left_clear_xyz_m':args.left_clear_xyz,'approach_lift_m':args.approach_lift_m,'hand_mapping':hand_cal,'retargeted_release_s':args.release_at,'retreat_xyz_m':args.retreat_xyz,'retreat_delay_s':args.retreat_delay,'place_arm_hold_s':args.place_arm_hold,'max_bottle_rise_m':float(heights.max()-heights[0]),
        'bottle_hand_contact_samples':sum(any('/Robot/' in n for n in r['contact_partners']) for r in rows),
        'body_tracking_rmse_rad':float(np.sqrt(np.mean(err**2))),'sample_count':len(rows),'model_queries':call,'consume':args.consume,'joint_clip_count':clamped,'correction_branch':args.branch,'correction_release_wait':args.release_wait,'interpolated_targets':args.interpolate}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Reuse the source visual layer so its material relationships remain intact.
    # Animate only rigid-body transforms sampled from Newton.
    stage=Usd.Stage.CreateNew(str(out/'replay.usda'))
    stage.GetRootLayer().subLayerPaths=[os.path.relpath(clean,out)]
    stage.SetTimeCodesPerSecond(24); stage.SetFramesPerSecond(24)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(samples)-1)
    world=stage.GetPrimAtPath('/World'); stage.SetDefaultPrim(world)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage,1.)
    cam=UsdGeom.Camera.Define(stage,'/World/ReplayCamera');cam.CreateFocalLengthAttr(29.)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.95,-1.75,1.7),Gf.Vec3d(.45,0,.74),Gf.Vec3d(0,0,1)).GetInverse())
    front=UsdGeom.Camera.Define(stage,'/World/ReferenceFront')
    front.CreateFocalLengthAttr(24.); front.CreateHorizontalApertureAttr(32.); front.CreateVerticalApertureAttr(18.)
    front.CreateClippingRangeAttr(Gf.Vec2f(.025,30.))
    front.AddTransformOp().Set(Gf.Matrix4d(.03932141768027415,.9992266139928487,0,0,-.3429881945954474,.013497220620654183,.9392427393404077,0,.9385163421484835,-.036932356056769026,.34325366217467673,0,2.96,-.1,1.51,1))
    xc=UsdGeom.XformCache()
    overlay_paths=[str(n).replace('/World/envs/env_0','/World') for n in model.body_label]
    scales=[xc.GetLocalToWorldTransform(stage.GetPrimAtPath(n)) for n in overlay_paths]
    for i,n in enumerate(overlay_paths):
        p=stage.GetPrimAtPath(n)
        if not p: raise RuntimeError('missing replay prim '+n)
        xb=UsdGeom.Xformable(p);xb.ClearXformOpOrder();op=xb.AddTransformOp(opSuffix='recordedNewton')
        xb.SetResetXformStack(True)
        UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        scale=Gf.Matrix4d().SetScale(Gf.Transform(scales[i]).GetScale())
        for frame,x in enumerate(samples):
            a,b,c,qx,qy,qz,qw=map(float,x[i])
            rot=Gf.Quatd(qw,Gf.Vec3d(qx,qy,qz)).GetNormalized()
            mat=scale*Gf.Matrix4d().SetRotate(rot).SetTranslateOnly(Gf.Vec3d(a,b,c))
            op.Set(mat,frame)
            if frame==0:op.Set(mat)
    stage.GetRootLayer().Save()
    print(report,flush=True)

def main():
    os.environ.setdefault('WARP_CACHE_PATH',str(ROOT/'.cache/warp'))
    from isaaclab.app import add_launcher_args, launch_simulation
    p=argparse.ArgumentParser()
    p.add_argument('--recorded',type=Path);p.add_argument('--branch',type=int,default=282);p.add_argument('--release-wait',type=int,default=12);p.add_argument('--hold-open',type=int,default=16);p.add_argument('--retreat-correction',nargs=3,type=float,default=[-.07,-.035,.018]);p.add_argument('--interpolate',action='store_true');p.add_argument('--teacher-zoh',action='store_true');p.add_argument('--bridge',type=Path);p.add_argument('--consume',type=int,choices=(1,2,4,8,16),default=8)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',type=Path)
    p.add_argument('--bottle-xy',type=float,nargs=2,default=[0.,0.])
    p.add_argument('--left-clear-xyz',type=float,nargs=3,help='Constant left wrist clearance offset in meters, retaining smooth recorded variation')
    p.add_argument('--approach-lift-m',type=float,default=0.,help='Z clearance for the first one second; back to recorded body targets before grasp')
    p.add_argument('--start',type=float,default=8.);p.add_argument('--end',type=float,default=23.)
    p.add_argument('--pelvis',type=float,nargs=3,default=[0.,0.,.8])
    p.add_argument('--release-at',type=float,help='Retarget only the opening edge, in source seconds')
    p.add_argument('--retreat-xyz',type=float,nargs=3,help='Added right wrist retreat in world meters, from original arm reference')
    p.add_argument('--retreat-delay',type=float,default=.10)
    p.add_argument('--place-arm-hold',type=float,help='Hold the place-down arm pose briefly before opening, then blend back to source')
    add_launcher_args(p);args=p.parse_args()
    if args.release_at is not None and not args.start<args.release_at<args.end:
        p.error('release timestamp must fall in the replay window')
    if not 0<=args.start<args.end: p.error('invalid window')
    if args.recorded: args.bridge=args.recorded
    args.output.mkdir(parents=True,exist_ok=False)
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    cfg=NewtonCfg(use_cuda_graph=False,solver_cfg=MJWarpSolverCfg(nconmax=1024,integrator='implicitfast'))
    with launch_simulation(cfg,args) as physics:run(args,physics)

if __name__=='__main__':main()
