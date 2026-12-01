"""Historical finishing curves at the same rank and at the same published reward breakpoint."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts import chronos_cutoff_data as data
from scripts import replay_chronos2_rolling as rolling

CHANNELS = ("same_reward", "same_rank", "same_reward_type", "same_rank_type")
LIMIT = 8


@dataclass
class PastCurve:
    event_id: int
    event_type: str
    tier: int
    reward: str | None
    start: int
    end: int
    truth_at: int
    actual: float
    times: np.ndarray
    scores: np.ndarray


def archive(ids, *, before):
    ev = data.timeline.ev
    curves,files,missing = [],{},[]
    for eid in ids:
        loaded = ev.load_hhwx_event(ev.DEFAULT_CACHE_DIR,eid)
        if not isinstance(loaded,ev.LoadedEvaluationEvent):
            missing.append(dict(event_id=eid,reason=loaded.reason))
            continue
        e = loaded.event
        if e.end_at>=before:
            continue
        files[str(eid)] = loaded.cache_sha256
        reward_by_rank = {t:name for name,t in ev._reward_class_rank_map(
            loaded.reward_provenance["last_appearance"],event_id=eid).items()}
        for tier in sorted(set(data.TIERS)|set(reward_by_rank)):
            if tier not in loaded.raw_tier_records:
                missing.append(dict(event_id=eid,tier=tier,reason="rank absent"))
                continue
            # The evaluation frame may select only target ranks. Read the same primary raw
            # series for a physical-rank control even when that rank carried no special prize.
            records = loaded.raw_tier_records[tier]
            curve = {int(r["time"]):float(r["ep"]) for r in records if e.start_at<=int(r["time"])<e.end_at}
            if not curve or not any(int(r["time"])>e.end_at for r in records):
                missing.append(dict(event_id=eid,tier=tier,reason="prefix or first post-end label absent"))
                continue
            actual,truth_at = ev._actual_final_bucket(loaded,tier)
            if truth_at>=before:
                continue
            times = np.array(sorted(curve),dtype=np.int64)
            scores = np.array([curve[t] for t in times])
            if not np.isfinite(scores).all() or np.any(np.diff(scores)<0) or actual<scores[-1]:
                missing.append(dict(event_id=eid,tier=tier,reason="nonmonotone historical cutoff"))
                continue
            curves.append(PastCurve(eid,e.event_type,tier,reward_by_rank.get(tier),e.start_at,e.end_at,
                                    truth_at,actual,times,scores))
    return sorted(curves,key=lambda h:(h.truth_at,h.event_id),reverse=True),files,missing


def eligible_ids(first):
    # IDs 312/313 predate the reform chronologically. Each curve is additionally gated by truth_at.
    old = set(range(284,310)) | {312,313}
    until = rolling.ORDER.index(rolling.BLOCKS[first][-1])
    return sorted(old|set(rolling.ORDER[:until]))


def historical_features(line, curves, *, prior_hours=8.0):
    event,tier = line.event,line.tier
    role = next(k for k,v in data.timeline.sk.REWARDS.items() if v==tier)
    past = [h for h in curves if h.truth_at<event.start and h.event_id!=event.event_id]
    selected = {key:[] for key in CHANNELS}
    for h in past:
        for key in CHANNELS:
            match = h.reward==role if "reward" in key else h.tier==tier
            if match and (not key.endswith("_type") or h.event_type==event.event_type) and len(selected[key])<LIMIT:
                selected[key].append(h)
    at = np.array([p.anchor_at for p in line.points])
    observed = np.array([p.anchor for p in line.points])
    first = int(event.ranks[tier].times[0])
    progress = (at-first)/(event.end-first)
    hours = (event.end-at)/data.HOUR
    features,estimates = [],{}
    windows = {k:[(h.event_id,h.tier) for h in v] for k,v in selected.items()}
    for key,histories in selected.items():
        if not histories:
            features.append(np.zeros((len(at),5)))
            estimates[key] = np.full(len(at),np.nan)
            continue
        inferred,absolute,shares = [],[],[]
        for h in histories:
            hist_first = int(h.times[0])
            matched = hist_first+progress*(h.end-hist_first)
            level = np.interp(matched,np.append(h.times,h.end),np.append(h.scores,h.actual))
            share = level/h.actual
            # Eight hours of equivalent prior exposure stabilize intensity estimates when
            # both the current score and a historical first bucket are very small.
            active_ratio = (event.end-first)/(h.end-hist_first)
            reference_final = h.actual*active_ratio
            penalty = prior_hours*h.actual/((h.end-hist_first)/data.HOUR)
            scale = (observed+penalty)/(level*active_ratio+penalty)
            remaining = np.maximum(0,reference_final*(1-share))
            inferred.append(remaining*scale/hours)
            absolute.append(remaining/hours)
            shares.append(share)
        center = np.median(inferred,axis=0)
        quantiles = np.quantile(inferred,[0.25,0.75],axis=0)
        estimates[key] = observed+hours*center
        features.append(np.column_stack([np.full(len(at),len(histories)/LIMIT),np.log1p(center/1e4),
            np.log1p(np.median(absolute,axis=0)/1e4),np.median(shares,axis=0),
            np.log1p((quantiles[1]-quantiles[0])/1e4)]))
    return np.column_stack(features).astype(np.float32), estimates, windows
