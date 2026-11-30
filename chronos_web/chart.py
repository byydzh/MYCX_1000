"""Matched cumulative scores and interval speeds on one Beijing-time axis."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chronos_web.inputs import HOUR, TIERS
from plotly_viz import TIER_COLORS


def beijing_times(ms):
    # Wall times keep Plotly ticks and hover labels in Beijing time in any browser.
    return pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Asia/Shanghai").tz_localize(None)


def forecast_chart(event, paths, settled, window="全场"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.15,
                        row_heights=[0.62, 0.38], subplot_titles=("累计档线", "涨分速度"))
    for title in fig.layout.annotations:
        title.update(x=0, xanchor="left", font_size=15)

    for tier in TIERS:
        series = event.ranks[tier]
        path = paths.get(tier)
        final = settled.get(tier)
        if not len(series.times) and final is None:
            continue
        color = TIER_COLORS[tier]
        group = dict(legendgroup=f"T{tier}", name=f"T{tier}")
        times = beijing_times(series.times)
        observed = dict(color=color, width=2)
        predicted = dict(color=color, width=2.5, dash="dash")
        if len(times):
            fig.add_scatter(x=times, y=series.scores / 10_000, customdata=series.scores,
                            mode="markers" if len(times) == 1 else "lines", line=observed, **group,
                            hovertemplate=f"T{tier} 实测　%{{customdata:,.0f}} 分<extra></extra>", row=1, col=1)
        if len(times) >= 2:
            speed = np.diff(series.scores) / (np.diff(series.times) / 60_000)
            fig.add_scatter(x=times, y=np.r_[speed, speed[-1]], mode="lines", **group, showlegend=False,
                            line=dict(color=color, width=1.5, shape="hv"),
                            hovertemplate=f"T{tier} 实测　%{{y:,.0f}} 分/分钟<extra></extra>", row=2, col=1)
        if path is not None:
            future = beijing_times(path.times)
            method = "开场均速推算" if path.opening_only else "预测"
            fig.add_scatter(x=future, y=path.scores / 10_000, customdata=path.scores, mode="lines",
                            **group, showlegend=False, line=predicted,
                            hovertemplate=f"T{tier} {method}　%{{customdata:,.0f}} 分<extra></extra>", row=1, col=1)
            speed = path.hourly_rates / 60
            fig.add_scatter(x=future, y=np.r_[speed, speed[-1]], mode="lines", **group, showlegend=False,
                            line=dict(**predicted, shape="hv"),
                            hovertemplate=f"T{tier} {method}　%{{y:,.0f}} 分/分钟<extra></extra>", row=2, col=1)
            final = path.scores[-1]
        if final is not None:
            label = "预测终分" if path is not None else "收官实分"
            fig.add_scatter(x=beijing_times([event.end]), y=[final / 10_000],
                            mode="markers+text", marker=dict(color=color, symbol="diamond", size=7),
                            text=[f"{final / 10_000:,.1f}万"], textposition="middle right",
                            textfont=dict(color=color, size=11), cliponaxis=False, **group,
                            showlegend=not len(times), customdata=[final],
                            hovertemplate=f"T{tier} {label}　%{{customdata:,.0f}} 分<extra></extra>", row=1, col=1)

    if paths:
        latest = beijing_times([max(path.times[0] for path in paths.values())])[0]
        fig.add_shape(type="line", xref="x", yref="paper", x0=latest, x1=latest, y0=0, y1=1,
                      line=dict(color="#858a94", width=1, dash="dot"), layer="below")
        fig.add_annotation(x=latest, y=1, xref="x", yref="paper", text="最新榜分", showarrow=False,
                           yanchor="bottom", font=dict(size=11, color="#707580"))
    fig.update_yaxes(title_text="万分", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="分/分钟", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(hoverformat="%m-%d %H:%M", tickformat="%m-%d\n%H:%M", nticks=6)
    if window == "剩余赛程" and paths:
        start = min(path.times[0] for path in paths.values())
        fig.update_xaxes(range=beijing_times([start, event.end]))
    elif window == "收官24小时":
        fig.update_xaxes(range=beijing_times([max(event.start, event.end - 24 * HOUR), event.end]))
    fig.update_xaxes(title_text="北京时间", row=2, col=1)
    fig.update_layout(height=640, hovermode="x unified", uirevision=f"chronos-{event.event_id}-{window}",
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.18,
                                  groupclick="togglegroup", itemdoubleclick="toggleothers"),
                      margin=dict(l=48, r=74, t=32, b=56))
    return fig
