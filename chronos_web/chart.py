"""Minimalist dual-panel cumulative cutoff and speed chart on Beijing time."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chronos_web.inputs import HOUR, TIERS
from plotly_viz import TIER_COLORS

GRID_COLOR = "rgba(17, 24, 39, 0.065)"
AXIS_COLOR = "#6B7280"
INK_COLOR = "#111827"
FONT_FAMILY = (
    "Inter, HarmonyOS Sans SC, PingFang SC, Hiragino Sans GB, "
    "Microsoft YaHei, -apple-system, BlinkMacSystemFont, sans-serif"
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    if len(value) != 6:
        return f"rgba(71, 85, 105, {alpha})"
    r, g, b = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def beijing_times(ms):
    # Wall times keep Plotly ticks and hover labels in Beijing time in any browser.
    return pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Asia/Shanghai").tz_localize(None)


def _endpoint_yshifts(endpoints: dict[int, float]) -> dict[int, int]:
    """Compute subtle pixel y-shifts so nearby end-of-event score labels never overlap."""
    if len(endpoints) <= 1:
        return {tier: 0 for tier in endpoints}
    ordered = sorted(endpoints.items(), key=lambda item: item[1])
    span = max(max(endpoints.values()), 1.0)
    shifts = {tier: 0 for tier, _ in ordered}
    for idx in range(1, len(ordered)):
        prev_tier, prev_val = ordered[idx - 1]
        cur_tier, cur_val = ordered[idx]
        if (cur_val - prev_val) / span < 0.075:
            shifts[prev_tier] -= 9
            shifts[cur_tier] += 9
    return shifts


def forecast_chart(event, paths, settled, window="全场"):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        row_heights=[0.60, 0.40],
        subplot_titles=("累计档线（万分）", "涨分速度（分/分钟）"),
    )

    for title in fig.layout.annotations:
        title.update(
            x=0,
            xanchor="left",
            font=dict(size=13, color="#374151", family=FONT_FAMILY),
        )

    final_values: dict[int, float] = {}
    for tier in TIERS:
        if tier in paths:
            final_values[tier] = float(paths[tier].scores[-1])
        elif tier in settled:
            final_values[tier] = float(settled[tier])
    yshifts = _endpoint_yshifts(final_values)

    for tier in TIERS:
        series = event.ranks[tier]
        path = paths.get(tier)
        final = settled.get(tier)
        if not len(series.times) and final is None:
            continue

        color = TIER_COLORS.get(tier, "#475569")
        group = dict(legendgroup=f"T{tier}", name=f"T{tier}")
        times = beijing_times(series.times)
        observed = dict(color=color, width=2.2)
        predicted = dict(color=color, width=2.4, dash="dash")

        if len(times):
            fig.add_scatter(
                x=times,
                y=series.scores / 10_000,
                customdata=series.scores,
                mode="markers" if len(times) == 1 else "lines",
                marker=dict(color=color, size=6),
                line=observed,
                **group,
                hovertemplate=f"T{tier} 实测　%{{customdata:,.0f}} 分<extra></extra>",
                row=1,
                col=1,
            )

        if len(times) >= 2:
            speed = np.diff(series.scores) / (np.diff(series.times) / 60_000)
            fig.add_scatter(
                x=times,
                y=np.r_[speed, speed[-1]],
                mode="lines",
                **group,
                showlegend=False,
                line=dict(color=color, width=1.4, shape="hv"),
                fill="tozeroy",
                fillcolor=_hex_to_rgba(color, 0.055),
                hovertemplate=f"T{tier} 实测　%{{y:,.0f}} 分/分<extra></extra>",
                row=2,
                col=1,
            )

        if path is not None:
            future = beijing_times(path.times)
            method = "开场均速推算" if path.opening_only else "预测"
            fig.add_scatter(
                x=future,
                y=path.scores / 10_000,
                customdata=path.scores,
                mode="lines",
                **group,
                showlegend=False,
                line=predicted,
                hovertemplate=f"T{tier} {method}　%{{customdata:,.0f}} 分<extra></extra>",
                row=1,
                col=1,
            )
            speed = path.hourly_rates / 60
            fig.add_scatter(
                x=future,
                y=np.r_[speed, speed[-1]],
                mode="lines",
                **group,
                showlegend=False,
                line=dict(**predicted, shape="hv"),
                hovertemplate=f"T{tier} {method}　%{{y:,.0f}} 分/分<extra></extra>",
                row=2,
                col=1,
            )
            final = path.scores[-1]

        if final is not None:
            label = "预测终分" if path is not None else "收官实分"
            end_x = beijing_times([event.end])
            fig.add_scatter(
                x=end_x,
                y=[final / 10_000],
                mode="markers",
                marker=dict(
                    color=color,
                    symbol="diamond",
                    size=7,
                    line=dict(color="#FFFFFF", width=1.2),
                ),
                cliponaxis=False,
                **group,
                showlegend=not len(times),
                customdata=[final],
                hovertemplate=f"T{tier} {label}　%{{customdata:,.0f}} 分<extra></extra>",
                row=1,
                col=1,
            )
            fig.add_annotation(
                x=end_x[0],
                y=final / 10_000,
                xref="x",
                yref="y",
                text=f"<b>{final / 10_000:,.1f}万</b>",
                showarrow=False,
                xanchor="left",
                xshift=8,
                yshift=yshifts.get(tier, 0),
                font=dict(color=color, size=11, family=FONT_FAMILY),
            )

    # Subtle highlight for the final 24h sprint window
    sprint_start_ms = max(event.start, event.end - 24 * HOUR)
    sprint_start = beijing_times([sprint_start_ms])[0]
    event_end_dt = beijing_times([event.end])[0]
    fig.add_shape(
        type="rect",
        xref="x",
        yref="paper",
        x0=sprint_start,
        x1=event_end_dt,
        y0=0,
        y1=1,
        fillcolor="rgba(217, 119, 6, 0.04)",
        line=dict(width=0),
        layer="below",
    )

    # Determine visible x-range before placing reference markers so labels never collide
    if window == "剩余赛程" and paths:
        visible_start_ms = min(int(path.times[0]) for path in paths.values())
    elif window == "收官24小时":
        visible_start_ms = sprint_start_ms
    else:
        visible_start_ms = int(event.start)

    # Latest observation reference line (skip when it sits directly on the left axis edge)
    if paths:
        latest_ms = max(int(path.times[0]) for path in paths.values())
        visible_span = max(int(event.end) - visible_start_ms, 1)
        rel_pos = (latest_ms - visible_start_ms) / visible_span
        if 0.03 < rel_pos < 0.99:
            latest = beijing_times([latest_ms])[0]
            latest_clock = latest.strftime("%m-%d %H:%M")
            fig.add_shape(
                type="line",
                xref="x",
                yref="paper",
                x0=latest,
                x1=latest,
                y0=0,
                y1=1,
                line=dict(color="rgba(100, 116, 139, 0.55)", width=1.2, dash="dot"),
                layer="below",
            )
            near_left = rel_pos < 0.24
            fig.add_annotation(
                x=latest,
                y=0.985 if near_left else 1.015,
                xref="x",
                yref="paper",
                text=f"最新实测 {latest_clock}",
                showarrow=False,
                xanchor="left" if near_left else "center",
                xshift=6 if near_left else 0,
                yanchor="top" if near_left else "bottom",
                font=dict(size=11, color="#475569", family=FONT_FAMILY),
                bgcolor="rgba(255, 255, 255, 0.92)",
                bordercolor="rgba(17, 24, 39, 0.1)",
                borderwidth=1,
                borderpad=3,
            )

    fig.update_yaxes(
        rangemode="tozero",
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(17, 24, 39, 0.12)",
        zerolinewidth=1,
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        title_text="",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        rangemode="tozero",
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(17, 24, 39, 0.12)",
        zerolinewidth=1,
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        title_text="",
        row=2,
        col=1,
    )
    fig.update_xaxes(
        hoverformat="%m-%d %H:%M",
        tickformat="%m-%d\n%H:%M",
        nticks=7,
        showgrid=False,
        linecolor="rgba(17, 24, 39, 0.1)",
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(100, 116, 139, 0.35)",
        spikethickness=1,
        spikedash="solid",
    )

    if window in ("剩余赛程", "收官24小时"):
        fig.update_xaxes(range=beijing_times([visible_start_ms, event.end]))

    fig.update_xaxes(
        title_text="北京时间 (UTC+8)",
        title_font=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=610,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.96)",
            bordercolor="rgba(17, 24, 39, 0.14)",
            font=dict(size=12, color=INK_COLOR, family=FONT_FAMILY),
        ),
        uirevision=f"chronos-{event.event_id}-{window}",
        legend=dict(
            orientation="h",
            x=1.0,
            xanchor="right",
            y=1.085,
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=INK_COLOR, family=FONT_FAMILY),
            groupclick="togglegroup",
            itemdoubleclick="toggleothers",
        ),
        margin=dict(l=46, r=76, t=48, b=46),
        font=dict(family=FONT_FAMILY, color=INK_COLOR),
    )
    return fig
