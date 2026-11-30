"""Compare the web policy against the original PyTorch fit on real activity 330."""
import numpy as np

from chronos_web import runtime


def test_opening_and_first_hourly_prediction():
    start = 1795496400000
    meta = dict(event_id=330, start_at=start, end_at=1796223599000, event_type="mission_live")
    offsets = [8100032, 9900014, 11700017, 13500013]
    series = {10: [232440, 1204740, 1742715, 2280690], 500: [59960, 223800, 300420, 337830],
              1500: [2180, 98115, 145815, 170360], 2000: [72555, 114810, 136720]}
    records = [(tier, start + dt, ep) for tier, scores in series.items()
               for dt, ep in zip(offsets[-len(scores):], scores, strict=True)]
    policy = runtime.Policy()
    early = runtime.observed_event(meta, [r for r in records if r[1] <= start + 3 * runtime.inputs.HOUR])
    ranks = runtime.inputs.TIERS
    first = policy.predict(early)
    np.testing.assert_allclose([first[t] for t in ranks], [7314333.441, 4367308.955, 2880097.085],
                               rtol=2e-6, atol=1)
    assert policy.hourly is None
    scores = policy.predict(runtime.observed_event(meta, records))
    np.testing.assert_allclose([scores[t] for t in ranks], [10375918.841, 6587708.101, 3370961.455],
                               rtol=2e-6, atol=1)
