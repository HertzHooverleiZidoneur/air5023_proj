#!/usr/bin/env python3
"""Decode one sample from the 1103/1111 G1 bottle archive without unpacking it."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MEMBERS={"1103":"1103/episode_000068.parquet","1111":"1111/episode_000000.parquet"}
WIDTHS={"observation.state":29,"observation.projected_gravity":3,"action.motion_token":64,
        "state.left_hand_joint":6,"state.right_hand_joint":6,"action.left_grasp_cmd":1,"action.right_grasp_cmd":1,
        "timestamp":1,"frame_index":1}
def decode(source, episode):
    with tarfile.open(source) as archive:
        member=archive.getmember("g1_bottle_one_episode_each/"+MEMBERS[episode])
        if not member.isfile() or member.size>20_000_000:
            raise ValueError("unexpected Parquet member")
        b=archive.extractfile(member).read()
    table=pq.read_table(pa.BufferReader(b), columns=list(WIDTHS))
    data={}
    n=len(table)
    for k,w in WIDTHS.items():
        x=np.asarray(table[k].to_pylist())
        if x.shape not in ((n,w),) + (((n,),) if w==1 else ()) or not np.isfinite(x).all():
            raise ValueError("invalid shape/values: "+k)
        data[k]=x.reshape(n) if w==1 else x
    if not np.array_equal(data["frame_index"],np.arange(n)) or not np.allclose(np.diff(data["timestamp"]),.02,atol=1e-5):
        raise ValueError("episode does not have a contiguous 50 Hz timeline")
    for side in ("left","right"):
        if not np.isin(data[f"action.{side}_grasp_cmd"],[0,1]).all():
            raise ValueError("expected a binary grasp command")
    return data,hashlib.sha256(b).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("episode",choices=MEMBERS)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data,digest=decode(a.archive,a.episode)
    with a.output.open("xb") as f:
        np.savez_compressed(f,**data)
    print(json.dumps({"episode":a.episode,"frames":len(data["timestamp"]),"source_parquet_sha256":digest,
                      "closed_frames":{side:int(data[f"action.{side}_grasp_cmd"].sum()) for side in ("left","right")}}))
if __name__=="__main__":
    main()
