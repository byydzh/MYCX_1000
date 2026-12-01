"""Transform an observed prefix into final-equivalent rates using past reward-matched shapes."""
from dataclasses import replace
import numpy as np

from scripts import chronos_cutoff_data as data


def enrich(line, curves):
    event = line.event
    role = next(k for k,v in data.timeline.sk.REWARDS.items() if v==line.tier)
    past = [h for h in curves if h.truth_at<event.start and h.reward==role]
    general = past[:8]
    same_type = [h for h in past if h.event_type==event.event_type][:5]
    # Only transfer normalized shape across a rank move. Borrow absolute pace only from
    # the same actual rank when it carried the same reward, before this event started.
    same_rank = [h for h in past if h.tier==line.tier][:8]
    historical_rate = (float(np.median([h.actual/((h.end-h.start)/data.HOUR) for h in same_rank]))
                       if same_rank else None)
    history = {h.event_id:h for h in (*general,*same_type)}
    profiles = {i:(np.append((h.times-h.times[0])/(h.end-h.times[0]),1.0),
                   np.append(h.scores/h.actual,1.0)) for i,h in history.items()}
    series = event.ranks[line.tier]
    first = int(series.times[0])
    cache = {}
    out = []
    for p in line.points:
        if p.anchor_at not in cache:
            idx = series.times.searchsorted(p.anchor_at,side="right")
            n = (p.anchor_at-first+1000)//data.STEP
            grid = p.anchor_at-np.arange(n,-1,-1,dtype=np.int64)*data.STEP
            grid[0] = max(grid[0],first)
            levels = np.interp(grid,series.times[:idx],series.scores[:idx])
            active = (grid-first)/(event.end-first)
            scheduled = (grid-event.start)/(event.end-event.start)
            samples = {i:np.interp(active,*profile) for i,profile in profiles.items()}
            shape = scheduled
            if general:
                shape = (scheduled+len(general)*np.median([samples[h.event_id] for h in general],axis=0))/(1+len(general))
            if same_type:
                shape = (2*shape+len(same_type)*np.median([samples[h.event_id] for h in same_type],axis=0))/(2+len(same_type))
            exposure = p.duration*shape
            if historical_rate is None:
                rate = levels/exposure
            else:
                # The historical pace contributes four equivalent hours at opening and vanishes at closure.
                prior = 4*(1-active)
                rate = (levels+prior*historical_rate)/(exposure+prior)
            if not np.isfinite(rate).all() or np.any(rate<0):
                raise ValueError(f"invalid shape-adjusted rate at {event.event_id}/{line.tier}/{p.at}")
            cache[p.anchor_at] = rate.astype(np.float32)
        out.append(replace(p,context=cache[p.anchor_at]))
    windows = {k:[(h.event_id,h.tier) for h in seq] for k,seq in
               (("reward",general),("type_reward",same_type),("physical_reward",same_rank))}
    return replace(line,points=out),windows
