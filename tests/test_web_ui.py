"""Focused unit tests for the redesigned web UI helpers and chart builders."""
import numpy as np
import pandas as pd

from chronos_web.chart import _endpoint_yshifts, forecast_chart
from chronos_web.inputs import HOUR, Series
from chronos_web.page import _checkpoint_rows, _recent_observed_pace, _remaining_mean_pace
from chronos_web import runtime
from chronos_web.theme import (
    format_attribute,
    format_band,
    format_duration,
    format_event_type,
    format_wan,
    render_event_tags,
)
from domain_models import EventData, EventMeta, PredictionResult
from plotly_viz import plot_prediction_plotly


def test_theme_formatters():
    assert format_wan(11_667_200) == "1,166.7 万"
    assert format_wan(8_500) == "8,500"
    assert format_wan(None) == "—"
    assert format_duration(26 * HOUR + 15 * 60_000) == "1 天 2 小时"
    assert format_duration(3 * HOUR + 40 * 60_000) == "3 小时 40 分"
    assert format_event_type("mission_live") == "任务 Live"
    assert format_band("pp")[0] == "Pastel*Palettes"
    assert format_attribute("pure")[0] == "Pure"
    tags = render_event_tags(band="pp", event_type="mission_live", attribute="pure")
    assert "Pastel*Palettes" in tags and "任务 Live" in tags and "Pure" in tags


def test_endpoint_yshifts_separates_close_labels():
    shifts = _endpoint_yshifts({500: 10_000_000.0, 1500: 4_100_000.0, 2000: 3_950_000.0})
    assert shifts[500] == 0
    assert shifts[1500] > shifts[2000]


def test_recent_pace_uses_a_full_hour_despite_jitter():
    # Event 327, T500, October 26 at 16:45 Beijing time.
    times = np.array([1793000700006, 1793002500015, 1793004300028])
    scores = np.array([178590, 220950, 241065])
    assert round(_recent_observed_pace(Series(times, scores))) == 1041
    assert _recent_observed_pace(Series(times[1:], scores[1:])) is None


def test_checkpoints_and_paces_and_chart_windows():
    start = 1795496400000
    end = start + 120 * HOUR
    meta = dict(event_id=330, start_at=start, end_at=end, event_type="mission_live")
    records = [
        (10, start + 2 * HOUR, 200_000.0),
        (500, start + 2 * HOUR, 100_000.0),
        (500, start + 3 * HOUR, 160_000.0),
        (1500, start + 2 * HOUR, 50_000.0),
        (1500, start + 3 * HOUR, 80_000.0),
        (2000, start + 2 * HOUR, 30_000.0),
        (2000, start + 3 * HOUR, 48_000.0),
    ]
    event = runtime.observed_event(meta, records)
    edges = np.append(np.arange(start + 3 * HOUR, end, HOUR, dtype=np.int64), end)
    rates = np.full(len(edges) - 1, 60_000.0)
    scores = 160_000.0 + np.r_[0.0, np.cumsum(rates * (np.diff(edges) / HOUR))]
    paths = {500: runtime.ForecastPath(edges, scores, rates, opening_only=False)}

    assert _recent_observed_pace(event.ranks[500]) == 1000.0
    assert _remaining_mean_pace(paths[500]) == 1000.0

    rows = _checkpoint_rows(event, paths)
    assert len(rows) >= 2
    assert rows[-1][1] == end
    assert all(rows[i][1] < rows[i + 1][1] for i in range(len(rows) - 1))

    for window in ("全场", "剩余赛程", "收官24小时"):
        fig = forecast_chart(event, paths, {}, window=window)
        assert len(fig.data) >= 3


def test_skeleton_plotly_chart_smoke():
    start = 1795496400000
    meta = EventMeta(
        event_id=330,
        start_at=start,
        end_at=start + 120 * HOUR,
        aggregate_at=start + 120 * HOUR,
        event_type="mission_live",
    )
    df = pd.DataFrame({
        "time": [start + HOUR, start + 2 * HOUR, start + 3 * HOUR],
        "value": [100_000.0, 220_000.0, 340_000.0],
        "hours_elapsed": [1.0, 2.0, 3.0],
        "norm_speed": [0.1, 0.12, 0.11],
    })
    ev = EventData(meta=meta, df=df, scale=10_000.0, tier=1000)
    ev.full_df = df.copy()
    res = PredictionResult(
        event_id=330,
        future_t=np.array([3.0, 60.0, 120.0]),
        future_score=np.array([340_000.0, 2_500_000.0, 5_000_000.0]),
        future_speed=np.array([0.11, 0.10, 0.20]),
        final_score=5_000_000.0,
        used_params=np.array([0.1, 0.0, 0.0, 0.2]),
        ratio=1.05,
        scale_factor=1.0,
        full_t_score=np.array([3.0, 60.0, 120.0]),
        full_score=np.array([340_000.0, 2_500_000.0, 5_000_000.0]),
    )
    fig = plot_prediction_plotly({1000: ev}, {1000: res}, debug_hours=3.0)
    assert len(fig.data) >= 6
