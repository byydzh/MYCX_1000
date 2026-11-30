"""Default live forecast, served from a shared observation-keyed result cache."""
from datetime import datetime, timedelta, timezone
import logging
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chronos_web import runtime

TZ = timezone(timedelta(hours=8))
COLORS = {500: "#2268aa", 1500: "#a54277", 2000: "#14816a"}


def clock(ms):
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%m-%d %H:%M")


@st.cache_data(ttl=60, max_entries=1, show_spinner=False)
def current_snapshot():
    return runtime.fetch_current()


@st.cache_resource(show_spinner=False)
def model():
    return runtime.Policy()


@st.cache_data(max_entries=16, show_spinner=False)
def predict(meta, records):
    return model().predict(runtime.observed_event(meta, records))


def show_forecast(meta, records, ended):
    event = runtime.observed_event(meta, records)
    if ended:
        scores = {}
        for tier in runtime.inputs.TIERS:
            final = sorted((at, ep) for rank, at, ep in records if rank == tier and at > event.end)
            if final:
                scores[tier] = final[0][1]
    else:
        scores = predict(meta, records)
        if time.time_ns() // 1_000_000 >= event.end:
            st.info("活动刚刚结束，刷新榜线即可查看收官记录。")
            return
    columns = st.columns(3)
    chart = go.Figure()
    for tier, column in zip(runtime.inputs.TIERS, columns):
        series = event.ranks[tier]
        final = scores.get(tier)
        label = "收官实分" if ended else "预测终分"
        column.metric(f"T{tier} · {label}", f"{final:,.0f}" if final is not None else "等待榜线")
        if len(series.times):
            column.caption(f"最近观测 {series.scores[-1]:,.0f} 分 · {clock(series.times[-1])}")
            # Plotly's date axis receives Beijing wall time, independent of browser timezone.
            times = pd.to_datetime(series.times, unit="ms", utc=True).tz_convert(TZ).tz_localize(None)
            chart.add_scatter(x=times, y=series.scores, mode="lines", name=f"T{tier} 实际",
                              line=dict(color=COLORS[tier]), legendgroup=str(tier))
        if final is not None:
            chart.add_scatter(x=[datetime.fromtimestamp(event.end / 1000, TZ).replace(tzinfo=None)],
                              y=[final], mode="markers", marker=dict(color=COLORS[tier], size=11, symbol="diamond"),
                              name=f"T{tier} {label}", legendgroup=str(tier))
    if chart.data:
        chart.update_layout(xaxis_title="北京时间", yaxis_title="累计分数", hovermode="x unified",
                            margin=dict(l=0, r=16, t=24, b=8), height=400)
        st.plotly_chart(chart, width="stretch", config={"displaylogo": False})
    elif not ended:
        st.info("等待本场第一笔奖励档榜分。")


st.title("活动档线预测")
st.caption("Chronos-2 · 开场速度校准与小时榜线预测")


@st.fragment(run_every="2min")
def live_panel():
    if st.button("刷新榜线"):
        current_snapshot.clear()
    try:
        with st.spinner("正在读取 HHWX 榜线…"):
            meta, records = current_snapshot()
        now = time.time_ns() // 1_000_000
        st.subheader(f"国服活动 {meta['event_id']}")
        st.caption(f"{clock(meta['start_at'])} 开场 · {clock(meta['end_at'])} 收官（北京） · 数据来自 HHWX")
        if now < meta["start_at"]:
            st.info("活动尚未开始。")
            return
        with st.spinner("正在计算三档终分…"):
            show_forecast(meta, records, now >= meta["end_at"])
    except Exception as exc:
        logging.getLogger("predictor.chronos").exception("Live forecast unavailable")
        st.error(f"暂时无法取得本场结果：{exc}")


live_panel()
