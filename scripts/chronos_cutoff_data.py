"""As-of cutoff inputs shared by offline training and an in-progress event query."""
from dataclasses import dataclass
import math

import numpy as np

from scripts import replay_chronos2_timeline as timeline

HOUR = timeline.ev.MS_PER_HOUR
STEP = HOUR // 2
RANKS = (10, 500, 1500, 2000)
TIERS = RANKS[1:]
EVENT_TYPES = ("challenge", "festival", "versus", "mission_live", "live_try", "medley")


@dataclass
class Series:
    times: np.ndarray
    scores: np.ndarray


@dataclass
class CutoffEvent:
    event_id: int
    event_type: str
    start: int
    end: int
    ranks: dict


@dataclass
class Point:
    event_id: int
    tier: int
    at: int
    anchor_at: int
    anchor: float
    remaining: float
    duration: float
    context: np.ndarray
    features: np.ndarray


@dataclass
class Line:
    event: CutoffEvent
    tier: int
    points: list
    stop_times: np.ndarray
    actual: float | None = None
    truth_at: int | None = None


def event_from_frame(event_id, event_type, start_at, end_at, frame):
    ranks = {}
    for tier in RANKS:
        rows = frame.loc[(frame.tier == tier) & (frame.time >= start_at) & (frame.time < end_at),
                         ["time", "score"]].sort_values("time", kind="stable").drop_duplicates("time", keep="last")
        times = rows.time.to_numpy(dtype=np.int64)
        scores = rows.score.to_numpy(dtype=np.float64)
        if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(np.diff(scores) < 0):
            raise ValueError(f"invalid cumulative observations for {event_id}/T{tier}")
        ranks[tier] = Series(times, scores)
    return CutoffEvent(event_id, event_type, int(start_at), int(end_at), ranks)


def half_hour_pace(series, start, index):
    """Last observed EP and past cumulative mean EP/hour on a half-hour grid ending there."""
    times = series.times[:index+1]
    scores = series.scores[:index+1]
    anchor = int(times[-1])
    # HHWX's scheduled updates commonly differ by a few milliseconds. A one-second
    # tolerance includes the real first sample in the adjacent nominal grid slot.
    steps = (anchor-int(times[0])+1000)//STEP
    grid = anchor - np.arange(steps,-1,-1,dtype=np.int64)*STEP
    grid[0] = max(grid[0],times[0])
    if grid[0] <= start:
        raise ValueError("cumulative pace requires positive elapsed time")
    levels = np.interp(grid,times,scores)
    return (levels / ((grid-start)/HOUR)).astype(np.float32)


def rank_features(series, start, at, index):
    if index < 0:
        return [0.0]*7
    stamp = int(series.times[index])
    elapsed = (stamp-start)/HOUR
    score = float(series.scores[index])
    first = int(series.times[0])
    observed = (stamp-first)/HOUR
    window_at = max(first, stamp-6*HOUR)
    width = (stamp-window_at)/HOUR
    recent_rate = 0.0
    if width > 0:
        past = np.interp(window_at,series.times[:index+1],series.scores[:index+1])
        recent_rate = (score-past)/width
    return [1.0, math.log1p(score/1e5), math.log1p(score/(max(elapsed,1/3600)*1e4)),
            math.log1p(recent_rate/1e4), math.log1p(observed), math.log1p((at-stamp)/HOUR),
            math.log1p((first-start)/HOUR)]


def point_at(event, tier, at, *, contexts=None):
    """Uses only data stamped at or before the last input update. Queries between updates are flat."""
    if not event.start <= at < event.end:
        raise ValueError("query is outside event time")
    indices = {t:int(s.times.searchsorted(at,side="right"))-1 for t,s in event.ranks.items()}
    index = indices[tier]
    if index < 0:
        return None
    last_update = max(int(event.ranks[t].times[i]) for t,i in indices.items() if i>=0)
    target = event.ranks[tier]
    anchor_at = int(target.times[index])
    if anchor_at <= event.start:
        return None
    context = (contexts[index] if contexts is not None else half_hour_pace(target,event.start,index))
    duration = (event.end-event.start)/HOUR
    elapsed = (anchor_at-event.start)/HOUR
    local_angle = 2*math.pi*((last_update/HOUR+8)%24)/24
    features = [math.log(duration/192),elapsed/duration,math.log1p(elapsed),
                math.sin(local_angle),math.cos(local_angle)]
    features.extend(float(tier==t) for t in TIERS)
    features.extend(float(event.event_type==name) for name in EVENT_TYPES)
    # Target-relative and cross-rank inputs have fixed meanings across reward lines.
    for t in (tier,*RANKS):
        features.extend(rank_features(event.ranks[t],event.start,last_update,indices[t]))
    return Point(event.event_id,tier,last_update,anchor_at,float(target.scores[index]),
                 (event.end-anchor_at)/HOUR,duration,context,np.array(features,dtype=np.float32))


def make_lines(event, truths=None):
    updates = np.unique(np.concatenate([s.times for s in event.ranks.values()]))
    lines = []
    for tier in TIERS:
        target = event.ranks[tier]
        contexts = [half_hour_pace(target,event.start,i) if t>event.start else None
                    for i,t in enumerate(target.times)]
        points = [point for at in updates if (point:=point_at(event,tier,int(at),contexts=contexts)) is not None]
        if not points:
            raise ValueError(f"no usable target prefix for {event.event_id}/T{tier}")
        stops = np.array([p.at for p in points[1:]]+[event.end],dtype=np.int64)
        actual,truth_at = truths[tier] if truths is not None else (None,None)
        if actual is not None and (not math.isfinite(actual) or not actual>=points[-1].anchor
                                   or not truth_at>event.end):
            raise ValueError("invalid retrospective label")
        lines.append(Line(event,tier,points,stops,actual,truth_at))
    return lines


def load_lines(eid, expected_hash, before=None):
    loaded = timeline.pilot.load_hhwx_event(timeline.ev.DEFAULT_CACHE_DIR,eid)
    if loaded.cache_sha256 != expected_hash:
        raise ValueError(f"event {eid} cache differs from frozen input")
    timeline.sk.reward_ranks(loaded)
    raw = loaded.event
    event = event_from_frame(eid,raw.event_type,raw.start_at,raw.end_at,raw.frame)
    truths = {tier:timeline.ev._actual_final_bucket(loaded,tier) for tier in TIERS}
    if before is not None and max(t for _,t in truths.values())>=before:
        raise ValueError(f"event {eid} labels cross the chronological boundary")
    return make_lines(event,truths)
