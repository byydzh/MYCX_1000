"""Compare old T1000 and new reward cutoffs as aggregate event curves, matched by event type."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chronos_cutoff_history as history
from scripts import replay_chronos2_rolling as rolling

GRID = np.arange(10,91,5)/100
FINISH_HOURS = (24,6,1)


def fractions(curve, times):
    if times[0]<curve.times[0]:
        return None
    # This descriptive distance uses completed curves from both eras, not model input.
    return np.interp(times,np.append(curve.times,curve.end),np.append(curve.scores,curve.actual))/curve.actual


def finishing_share(curve,hours):
    at = curve.end-hours*history.data.HOUR
    times = np.append(curve.times,curve.end)
    i = int(np.searchsorted(times,at))
    if i==0 or i==len(times):
        return None
    # HHWX is normally polled every half hour. Keep a missing stretch from being
    # interpreted as an observed last-hour sprint.
    if times[i]!=at and times[i]-times[i-1]>1.5*history.data.HOUR:
        return None
    level = np.interp(at,times,np.append(curve.scores,curve.actual))
    return float(100*(1-level/curve.actual))


def compare(new_ids):
    ev = history.data.timeline.ev
    first = min(ev.load_hhwx_event(ev.DEFAULT_CACHE_DIR,e).event.start_at for e in rolling.ORDER[:2])
    old_ids = [*range(284,310),312,313]
    old,old_files,missing = history.archive(old_ids,before=first)
    end = max(ev.load_hhwx_event(ev.DEFAULT_CACHE_DIR,e).event.end_at for e in new_ids)
    new,new_files,_ = history.archive(new_ids,before=end+24*history.data.HOUR)
    old = [h for h in old if h.tier==1000 and h.reward=="voice_stamp_standard"]
    result,skipped = [],[]
    for eid in new_ids:
        current = {h.tier:h for h in new if h.event_id==eid and h.reward is not None}
        if not set((500,1500))<=set(current):
            raise ValueError(f"{eid}: new rewards incomplete")
        ref = [h for h in old if h.event_type==current[500].event_type]
        ref_shapes,ref_ids = [],[]
        for h in ref:
            f = fractions(h,h.start+GRID*(h.end-h.start))
            if f is not None:
                ref_shapes.append(f)
                ref_ids.append(h.event_id)
        if len(ref_shapes)<2:
            skipped.append(dict(event_id=eid,reason="fewer than two old same-type curves cover 10–90%",usable=ref_ids))
            continue
        template = np.median(ref_shapes,axis=0)
        row = dict(event_id=eid,event_type=current[500].event_type,old_same_type=ref_ids,
                   old_median_fraction=template.tolist(),ranks={},finish={})
        for hours in FINISH_HOURS:
            old_shares = {h.event_id:v for h in ref if h.event_id in ref_ids
                          and (v:=finishing_share(h,hours)) is not None}
            t500,t1500 = (finishing_share(current[t],hours) for t in (500,1500))
            if len(old_shares)>=2 and t500 is not None and t1500 is not None:
                middle = median(old_shares.values())
                row["finish"][str(hours)] = dict(old_median_pct=middle,old=old_shares,
                    t500_pct=t500,t1500_pct=t1500,delta500_pp=abs(t500-middle),delta1500_pp=abs(t1500-middle))
        for tier,h in current.items():
            f = fractions(h,h.start+GRID*(h.end-h.start))
            if f is None:
                break
            row["ranks"][str(tier)] = dict(fraction=f.tolist(),mean_distance_pp=float(100*np.abs(f-template).mean()))
        if set((500,1500))<=set(map(int,row["ranks"])):
            result.append(row)
        else:
            skipped.append(dict(event_id=eid,reason="new curve does not cover 10–90%"))
    margins = [r["ranks"]["500"]["mean_distance_pp"]-r["ranks"]["1500"]["mean_distance_pp"] for r in result]
    sprint = {}
    for h in FINISH_HOURS:
        entries = [r["finish"][str(h)] for r in result if str(h) in r["finish"]]
        if entries:
            sprint[str(h)] = dict(events=len(entries),closer_t1500=sum(r["delta1500_pp"]<r["delta500_pp"] for r in entries),
                median={k:median(r[k] for r in entries) for k in
                        ("old_median_pct","t500_pct","t1500_pct","delta500_pp","delta1500_pp")})
    return dict(old_ids=[h.event_id for h in old],grid=GRID.tolist(),old_cache_hashes=old_files,new_cache_hashes=new_files,
        old_absence=missing,rows=result,skipped=skipped,finishing_shares=sprint,
        median_gap_t500_minus_t1500_pp=median(margins),closer_t1500=sum(x>0 for x in margins),
        closer_t500=sum(x<0 for x in margins),source=history.data.timeline.pilot.sha256(Path(__file__)),
        archive_source=history.data.timeline.pilot.sha256(Path(history.__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through",type=int,choices=(326,329),default=326)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    ids=rolling.ORDER[:rolling.ORDER.index(args.through)+1]
    document=compare(ids)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps({k:document[k] for k in ("closer_t1500","closer_t500","median_gap_t500_minus_t1500_pp","skipped")},ensure_ascii=False))
