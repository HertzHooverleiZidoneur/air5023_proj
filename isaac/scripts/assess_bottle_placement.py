#!/usr/bin/env python3
"""Score a replay from sampled physics state, not from scripted actions alone."""
import argparse
import itertools
import json
import math
from pathlib import Path

def assess(rows):
    def hand(x): return any('/Robot/' in p for p in x['contact_partners'])
    def table(x): return any('/Table/' in p for p in x['contact_partners'])
    def off_table(x):
        return x['bottle_xyz'][2]>base+.02 and hand(x) and not table(x)
    def tilt(x):
        q=x['bottle_quat_xyzw']
        return math.degrees(math.acos(max(-1,min(1,1-2*(q[0]**2+q[1]**2)))))
    def place(x):
        return (x['right_grasp_cmd']==0 and not hand(x) and table(x) and tilt(x)<=8
                and all('/Table/' in p for p in x['contact_partners'])
                and abs(x['bottle_xyz'][2]-base)<.015)
    def intervals(fn):
        return [a for ok,g in itertools.groupby(rows,key=fn) if (a:=list(g)) and ok]
    def duration(a):
        return a[-1]['source_time_s']-a[0]['source_time_s'] if a else 0.
    def times(a):
        return [a[0]['source_time_s'],a[-1]['source_time_s']] if a else None
    base=rows[0]['bottle_xyz'][2]
    lift=max(intervals(lambda x:off_table(x) and x['right_grasp_cmd']==1),key=duration,default=[])
    last=rows[-1]
    placed=max((a for a in intervals(place) if a[-1] is last and (not lift or a[0]['source_time_s']>lift[-1]['source_time_s'])),key=duration,default=[])
    hold=placed[-25:]
    steady_drift=max((math.dist(x['bottle_xyz'],last['bottle_xyz']) for x in hold),default=None)
    terminal_speed=math.dist(last['bottle_xyz'],rows[-2]['bottle_xyz'])/(last['source_time_s']-rows[-2]['source_time_s'])
    return {
        'success': bool(duration(lift)>=.5 and duration(placed)>=1 and steady_drift is not None and steady_drift<=.005 and terminal_speed<=.02),
        'lift_interval_s':times(lift),'lift_duration_s':duration(lift),'max_bottle_origin_rise_cm':100*(max(x['bottle_xyz'][2] for x in rows)-base),
        'upright_table_only_interval_s':times(placed),'upright_table_only_duration_s':duration(placed),
        'final_tilt_deg':tilt(last),'final_xy_offset_cm':100*math.dist(last['bottle_xyz'][:2],rows[0]['bottle_xyz'][:2]),
        'last_upright_second_max_drift_mm':None if steady_drift is None else 1000*steady_drift,'terminal_speed_mps':terminal_speed,
        'final_contacts':last['contact_partners'],
    }
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path); a=p.parse_args()
    rows=[json.loads(x) for x in a.trajectory.read_text().splitlines()]
    print(json.dumps(assess(rows),indent=2))
