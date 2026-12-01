"""Build or independently validate multi-episode LeRobot v3 from simulated traces and RGB."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO = "local/g1-bottle-isaac-pilot-multi"
CAMERA = "observation.images.replay"
TASK = "Pick up the water bottle and put it back down on the table."
FPS = 24

def read(p):
    return json.loads(p.read_text())

def load_candidate(p):
    assert read(p/"acceptance.json")["success"], p
    assert not read(p/"left_contacts.json")["other_shape_tick_counts"], p
    trace = p/"trajectory.jsonl"
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    q = np.asarray([r["body_measured_sim_rad"] for r in rows], dtype=np.float32)
    ac = np.asarray([r["body_reference_rad"] + [r["left_grasp_cmd"], r["right_grasp_cmd"]] for r in rows], dtype=np.float32)
    assert q.shape==(len(rows),29) and ac.shape==(len(rows),31)
    assert np.isfinite(q).all() and np.isfinite(ac).all() and np.isin(ac[:,-2:], [0.,1.]).all()
    ts=np.asarray([r["source_time_s"] for r in rows]); assert np.allclose(ts-ts[0],np.arange(len(rows))/FPS)
    imgs=sorted((p/"preview/frames").glob("frame-*.png"))
    assert [f.name for f in imgs]==[f"frame-{i:06d}.png" for i in range(len(rows))]
    return q,ac,imgs,{"candidate":p.name,"seed_episode":1103,"frames":len(rows),
                      "offset_xy_m":read(p/"report.json")["bottle_xy_offset_m"],
                      "trace_sha256":hashlib.sha256(trace.read_bytes()).hexdigest()}

def image(p):
    with Image.open(p) as rgb:
        return np.asarray(rgb.convert("RGB"))

def build(root,names,cases):
    h,w,_=image(cases[0][2][0]).shape
    features={
        "observation.state":{"dtype":"float32","shape":(29,),"names":names},
        "action":{"dtype":"float32","shape":(31,),"names":names+["left_grasp_cmd","right_grasp_cmd"]},
        CAMERA:{"dtype":"video","shape":(h,w,3),"names":["height","width","channels"]},
    }
    ds=LeRobotDataset.create(repo_id=REPO, root=root, fps=FPS, robot_type="unitree_g1_revo2_fixed_base_sim",
                            use_videos=True, vcodec="h264", features=features)
    for q,ac,imgs,_ in cases:
        for state, action, path in zip(q, ac, imgs, strict=True):
            rgb=image(path)
            assert rgb.shape==(h,w,3)
            ds.add_frame({"observation.state":state,"action":action,CAMERA:rgb,"task":TASK})
        ds.save_episode()
    ds.finalize()

def validate(root,cases):
    ds=LeRobotDataset(REPO,root=root,video_backend="pyav",delta_timestamps={"action":[i/FPS for i in range(4)]})
    assert ds.num_episodes==len(cases) and len(ds)==sum(len(q) for q,_,_,_ in cases) and ds.fps==FPS
    table=ds.hf_dataset
    results=[]; g=0
    for ep,(q,ac,imgs,info) in enumerate(cases):
        end=g+len(q); idx=slice(g,end)
        assert np.all(np.asarray(table["episode_index"][idx])==ep)
        assert np.array_equal(np.asarray(table["frame_index"][idx]),np.arange(len(q)))
        assert np.allclose(np.asarray(table["timestamp"][idx]),np.arange(len(q))/FPS,atol=1e-6)
        assert np.allclose(np.asarray(table["action"][idx]),ac,atol=1e-7)
        assert np.allclose(np.asarray(table["observation.state"][idx]),q,atol=1e-7)
        errors={}
        for local in (0, len(q)//2, len(q)-2, len(q)-1):
            row=ds[g+local]
            rgb=row[CAMERA].permute(1,2,0).numpy()
            ref=image(imgs[local]).astype(np.float32)/255.
            error=float(np.abs(rgb-ref).mean()); assert error<.035, (ep,local,error)
            errors[local]=error
            frame_ids=np.minimum(np.arange(local,local+4),len(q)-1)
            assert np.allclose(row["action"].numpy(),ac[frame_ids],atol=1e-7)
            assert row["action_is_pad"].tolist()==[i>=len(q) for i in range(local,local+4)]
        meta=ds.meta.episodes[ep]
        start=meta[f"videos/{CAMERA}/from_timestamp"]
        if ep and all(meta[f"videos/{CAMERA}/{k}"]==ds.meta.episodes[ep-1][f"videos/{CAMERA}/{k}"]
                      for k in ("chunk_index","file_index")):
            assert start>results[-1]["video_start_s"] > -1.
        results.append(dict(info,video_start_s=start,rgb_l1=errors,boundary_action_pads_correctly=True))
        g=end
    payload={"format":"LeRobotDataset v3.0","fps":FPS,"sensor":CAMERA,"verification":results}
    (root/"batch_verified.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))

p=argparse.ArgumentParser()
p.add_argument("mode",choices=["build","verify"])
p.add_argument("root",type=Path)
p.add_argument("mapping",type=Path)
p.add_argument("candidates",type=Path,nargs="+")
a=p.parse_args()
data=[load_candidate(c) for c in a.candidates]
names=list(read(a.mapping)["body"]["combined_urdf_limits"])
assert len(names)==29
if a.mode=="build": build(a.root,names,data)
else: validate(a.root,data)
