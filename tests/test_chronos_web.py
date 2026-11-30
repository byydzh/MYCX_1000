"""Compare the web policy against the original PyTorch fit on real activity 330."""
import numpy as np

from chronos_web import runtime
from chronos_web.chart import forecast_chart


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
    for tier, path in policy.predict_paths(early).items():
        assert path.opening_only and np.ptp(path.hourly_rates) == 0
        assert path.scores[-1] == first[tier]
    scores = policy.predict(runtime.observed_event(meta, records))
    np.testing.assert_allclose([scores[t] for t in ranks], [10375918.841, 6587708.101, 3370961.455],
                               rtol=2e-6, atol=1)

    # The next two real updates provide two distinct hourly increments.
    for offset, values in [(15300013, [2819490, 366195, 187805, 151780]),
                           (17100016, [3357375, 396270, 201930, 162840])]:
        records.extend((tier, start + offset, value) for tier, value in zip((10, *ranks), values, strict=True))
    event = runtime.observed_event(meta, records)
    paths = policy.predict_paths(event)
    fig = forecast_chart(event, paths, {})
    for tier, path in paths.items():
        target = event.ranks[tier]
        assert path.times[0] == target.times[-1] and path.scores[0] == target.scores[-1]
        assert path.times[-1] == event.end and 0 < np.diff(path.times)[-1] < runtime.inputs.HOUR
        assert not path.opening_only and np.ptp(path.hourly_rates) > 0
        increments = path.hourly_rates * np.diff(path.times) / runtime.inputs.HOUR
        np.testing.assert_allclose(np.diff(path.scores), increments, atol=1e-7)
        score_line, speed_line = [t for t in fig.data if t.legendgroup == f"T{tier}" and t.line.dash == "dash"]
        np.testing.assert_array_equal(score_line.customdata, path.scores)
        np.testing.assert_allclose(speed_line.y[:-1], path.hourly_rates / 60)
