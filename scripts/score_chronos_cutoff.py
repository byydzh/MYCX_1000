"""Align forecast changes in wall time and score only the requested methods' shared support."""
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_chronos2_rolling as rolling
from scripts import report_chronos2_timeline as report
from scripts import train_timeline_chronos2 as hourly

OUT = ROOT/"output/chronos2_cutoff"
HOUR = report.H


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def frozen_rows(block):
    result = {}
    if block=="327":
        old = read(report.RESULT)
        complete = read(hourly.RESULT)
        if hourly.pilot.sha256(report.RESULT)!=complete["timeline_sha256"]:
            raise ValueError("baseline timeline digest changed")
        for line in old["lines"]:
            eid,tier = line["event_id"],line["tier"]
            points = line["rows"]
            pred = complete["predictions"][f"{eid}/T{tier}"]
            series = {m:[(r["at"],r[m]) for r in points] for m in ("skeleton","reward","old")}
            series["aligned"] = [(r["at"],v) for r,v in zip(points,pred,strict=True)]
            result[eid,tier] = series
    else:
        align = read(rolling.OUT/f"replay_{block}.json.gz")
        skeleton = read(ROOT/"output/chronos2_rolling_skeleton/replay.json.gz")
        for eid in rolling.BLOCKS[block]:
            for tier in (500,1500,2000):
                key = f"{eid}/T{tier}"
                sk = skeleton["timelines"][key]
                result[eid,tier] = dict(aligned=align["predictions"][key],
                                        skeleton=[(r["at"],r.get("prediction")) for r in sk])
    return result


def make_block(block, kinds, *, baseline=True, seed=42, sources=None):
    series = frozen_rows(block) if baseline else {}
    if sources is None:
        sources = {k:OUT/k/block/f"seed{seed}"/"replay.json.gz" for k in kinds}
    metadata, observed = {},{}
    for kind in kinds:
        receipt = read(sources[kind])
        if receipt["kind"]!=kind or receipt["block"]!=block:
            raise ValueError("wrong model or block")
        for line in receipt["rows"]:
            key = line["event_id"],line["tier"]
            meta = {field:line[field] for field in ("event_id","tier","actual","truth_at","start","end")}
            obs = [(at,anchor_at,score) for at,anchor_at,score,_ in line["states"]]
            if key in metadata and (metadata[key]!=meta or observed[key]!=obs):
                raise ValueError(f"candidate inputs or truth differ for {key}")
            metadata[key],observed[key] = meta,obs
            series.setdefault(key,{})[kind] = [(r[0],r[3]) for r in line["states"]]
    if set(metadata)!=set(series) or len(metadata)!=len(rolling.BLOCKS[block])*3:
        raise ValueError("incomplete candidate block")
    lines = []
    for key in sorted(metadata):
        meta = metadata[key]
        streams = series[key]
        times = {m:[int(t) for t,_ in rr] for m,rr in streams.items()}
        obs = observed[key]
        obs_times = [r[0] for r in obs]
        union = sorted({meta["start"]} | {t for tt in times.values() for t in tt})
        if not union[-1]<meta["end"]:
            raise ValueError("post-finish prediction entered scoring timeline")
        rows = []
        for at in union:
            idx = bisect_right(obs_times,at)-1
            row = dict(at=at,anchor_at=obs[idx][1] if idx>=0 else None,score=obs[idx][2] if idx>=0 else None)
            for m,rr in streams.items():
                i = bisect_right(times[m],at)-1
                row[m] = rr[i][1] if i>=0 else None
            rows.append(row)
        lines.append(dict(event_id=key[0],tier=key[1],start_at=meta["start"],end_at=meta["end"],
                          actual=meta["actual"],truth_at=meta["truth_at"],rows=rows))
    return lines


def score(lines, methods, *, before_ready=None):
    periods = defaultdict(list)
    for line in lines:
        start,end = line["start_at"],line["end_at"]
        times = np.array([r["at"] for r in line["rows"]],dtype=np.int64)
        stops = np.append(times[1:],end)
        actual = line["actual"]
        values = np.array([[np.nan if r[m] is None else r[m] for m in methods] for r in line["rows"]])
        mask = np.all(np.isfinite(values),axis=1)
        if before_ready:
            mask &= np.array([r[before_ready] is None for r in line["rows"]])
        spans = report.intervals(start,end)
        spans["first_day"] = [(start,start+24*HOUR)]
        spans["last_day"] = [(end-24*HOUR,end)]
        for label, intervals in spans.items():
            elapsed = sum(np.maximum(0,np.minimum(stops,b)-np.maximum(times,a)) for a,b in intervals)
            total = sum(b-a for a,b in intervals)
            weight = elapsed[mask]
            duration = int(weight.sum())
            mape,bias = {},{}
            if duration:
                error = 100*(values[mask]/actual-1)
                for i,m in enumerate(methods):
                    mape[m] = float(np.average(np.abs(error[:,i]),weights=weight))
                    bias[m] = float(np.average(error[:,i],weights=weight))
            periods[label].append(dict(event_id=line["event_id"],tier=line["tier"],total_ms=total,
                                       paired_ms=duration,mape=mape,bias=bias))
    summary = {}
    for label, details in periods.items():
        covered = [d for d in details if d["paired_ms"]]
        def event_mean(field, method):
            by_event = defaultdict(list)
            for d in covered:
                by_event[d["event_id"]].append(d[field][method])
            return mean(mean(v) for v in by_event.values()) if by_event else None
        summary[label] = dict(lines=len(covered),coverage=mean(d["paired_ms"]/d["total_ms"] for d in details),
            mape={m:event_mean("mape",m) for m in methods},bias={m:event_mean("bias",m) for m in methods},
            details=details)
    return summary
