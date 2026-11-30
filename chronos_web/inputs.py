"""Frozen input transformations for the 329-trained Chronos-2 policy."""
from dataclasses import dataclass
from typing import Any, Mapping
import math
import numpy as np

HOUR = MS_PER_HOUR = 3600000
STEP = HOUR // 2
RANKS = (10, 500, 1500, 2000)
TIERS = RANKS[1:]
EVENT_TYPES = ('challenge', 'festival', 'versus', 'mission_live', 'live_try', 'medley')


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


def hourly_context(target):
    """End the grid at the last visible tracker row. Interpolate only inside the prefix."""
    times = target["time"].to_numpy(dtype=np.int64)
    scores = target["score"].to_numpy(dtype=np.float64)
    if np.any(np.diff(scores) < 0):
        raise ValueError("cumulative tracker score decreased inside visible prefix")
    anchor = int(times[-1])
    hours = (anchor - int(times[0])) // MS_PER_HOUR
    if hours < 1:
        raise ValueError("visible observations span less than one hour")
    grid = anchor - np.arange(hours, -1, -1, dtype=np.int64) * MS_PER_HOUR
    increments = np.diff(np.interp(grid, times, scores)).astype(np.float32)
    return increments, anchor, float(scores[-1])


def _reward_behavior_class(reward_key: str) -> str | None:
    """Infer the stable reward-behaviour class used by this diagnostic replay."""

    reward_type, separator, raw_id = str(reward_key).partition(":")
    if reward_type == "deco_pins":
        return "deco_pins"
    if reward_type != "voice_stamp" or not separator:
        return None
    try:
        reward_id = int(raw_id)
    except ValueError as exc:
        raise ValueError(f"voice_stamp rewardId is not an integer: {reward_key}") from exc
    # This threshold is an explicit inference from the HHWX master data for the
    # evaluated candidate window, not an upstream HHWX or game taxonomy.
    return "voice_stamp_premium" if reward_id >= 10_000 else "voice_stamp_standard"


def _reward_class_rank_map(
    last_appearance: Mapping[str, Any],
    *,
    event_id: int,
) -> dict[str, int]:
    by_class: dict[str, set[int]] = {}
    for reward_key, raw_rank in last_appearance.items():
        reward_class = _reward_behavior_class(str(reward_key))
        if reward_class is None:
            continue
        by_class.setdefault(reward_class, set()).add(int(raw_rank))
    ambiguous = {
        reward_class: sorted(ranks)
        for reward_class, ranks in by_class.items()
        if len(ranks) != 1
    }
    if ambiguous:
        raise ValueError(
            f"event {event_id} has ambiguous reward-class ranks: {ambiguous}"
        )
    return {
        reward_class: next(iter(ranks))
        for reward_class, ranks in sorted(by_class.items())
    }
