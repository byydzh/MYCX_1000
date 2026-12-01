"""Exercise the real sparse T1500 prefix that exposed the training/replay mismatch."""
import json

import numpy as np
import pytest

from scripts import chronos_cutoff_data as data


def test_328_opening_replay_matches_physically_truncated_input():
    eid,tier = 328,1500
    cache = data.timeline.ev.DEFAULT_CACHE_DIR/f"{eid}.json"
    if not cache.exists():
        pytest.skip("requires the frozen HHWX event-328 input")
    receipt = json.loads(data.timeline.RECEIPT.read_bytes())
    line = next(l for l in data.load_lines(eid,receipt["test_inputs"][str(eid)]) if l.tier==tier)
    at = line.event.start + 4*data.HOUR
    state = next(p for p in reversed(line.points) if p.at<=at)
    raw = data.timeline.ev.load_hhwx_event(cache.parent,eid).event
    truncated = data.event_from_frame(eid,raw.event_type,raw.start_at,raw.end_at,
                                      raw.frame.loc[raw.frame.time<=at])
    point = data.point_at(truncated,tier,at)
    assert (point.at,point.anchor_at,point.anchor)==(state.at,state.anchor_at,state.anchor)
    assert len(point.context)==4
    np.testing.assert_array_equal(point.context,state.context)
    np.testing.assert_array_equal(point.features,state.features)
