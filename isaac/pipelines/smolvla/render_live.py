import argparse, json, os, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ANCHOR=Path(os.environ.get("G1_RENDER_ANCHOR", HERE.parents[1]/"runtime/seed/render_anchor.usda")).resolve(strict=True)

def wait(path,seconds=180):
    end=time.monotonic()+seconds
    while not path.is_file():
        if (path.parent/'done').exists(): return False
        if time.monotonic()>end: raise TimeoutError(path)
        time.sleep(.02)
    return True

def atomic_array(path,a):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f: np.save(f,a)
    tmp.replace(path)

def loop(args):
    import carb.settings
    import omni.kit.app
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom

    setting=carb.settings.get_settings()
    setting.set("/app/player/playSimulations",False)
    setting.set("/rtx/hydra/readTransformsFromFabricInRenderDelegate",False)
    setting.set("/rtx/post/dlss/execMode",2)
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(ANCHOR))
    stage=ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    timeline=omni.timeline.get_timeline_interface()
    timeline.pause()
    timeline.set_current_time(0)
    timeline.commit()
    app=omni.kit.app.get_app()
    rep.orchestrator.set_capture_on_play(False)
    product=rep.create.render_product("/World/ReferenceFront",(640,360))
    rgb=rep.AnnotatorRegistry.get_annotator("rgb",device="cpu")
    rgb.attach([product])
    if not wait(args.bridge/"body_labels.json"): return
    labels=json.loads((args.bridge/"body_labels.json").read_text())
    ops=[]
    for l in labels:
        node=stage.GetPrimAtPath(l)
        assert node,l
        op,=[a for a in UsdGeom.Xformable(node).GetOrderedXformOps() if a.GetOpName()=="xformOp:transform:recordedNewton"]
        ops.append((op,Gf.Matrix4d().SetScale(Gf.Transform(op.Get(Usd.TimeCode(0))).GetScale())))
    for i in range(1,500):
        p=args.bridge/f"request.{i}.npz"
        if not wait(p): break
        with np.load(p,allow_pickle=False) as request: poses=request["poses"]
        assert len(poses)==len(ops)
        for (op,scale),(x,y,z,qx,qy,qz,qw) in zip(ops,poses,strict=True):
            q=Gf.Quatd(float(qw),Gf.Vec3d(float(qx),float(qy),float(qz))).GetNormalized()
            pos=Gf.Vec3d(float(x),float(y),float(z))
            op.Set(scale*Gf.Matrix4d().SetRotate(q).SetTranslateOnly(pos),Usd.TimeCode(0))
        for _ in range(12 if i==1 else 3): app.update()
        frame=np.asarray(rgb.get_data())[...,:3].copy()
        assert frame.shape==(360,640,3) and frame.dtype==np.uint8 and frame.max()-frame.min()>12
        Image.fromarray(frame).save(args.bridge/f"image.{i:03d}.jpg",quality=86)
        resized = np.asarray(Image.fromarray(frame).resize((256,144),Image.Resampling.BILINEAR))
        atomic_array(args.bridge/f"rgb.{i}.npy",resized)
        if i%10==1: print("live RTX",i,flush=True)
    rgb.detach([product])
    product.destroy()

if __name__=="__main__":
    from isaaclab.app import add_launcher_args, launch_simulation
    p=argparse.ArgumentParser()
    p.add_argument("--bridge",type=Path,required=True)
    add_launcher_args(p)
    a=p.parse_args()
    a.enable_cameras=True
    a.require_kit=True
    from isaaclab_newton.physics import NewtonCfg
    with launch_simulation(NewtonCfg(),a): loop(a)
