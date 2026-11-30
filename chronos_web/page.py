"""Default live forecast, served from a shared observation-keyed result cache."""
from datetime import datetime, timedelta, timezone
import logging
import time

import streamlit as st

from chronos_web import runtime
from chronos_web.chart import forecast_chart

TZ = timezone(timedelta(hours=8))


def clock(ms):
    return datetime.fromtimestamp(ms / 1000, TZ).strftime("%m-%d %H:%M")


@st.cache_data(ttl=60, max_entries=1, show_spinner=False)
def current_snapshot():
    return runtime.fetch_current()


@st.cache_resource(show_spinner=False)
def load_policy():
    return runtime.Policy()


@st.cache_data(max_entries=16, show_spinner=False)
def predict_paths(meta, records):
    return load_policy().predict_paths(runtime.observed_event(meta, records))


def show_forecast(meta, records, ended):
    event = runtime.observed_event(meta, records)
    paths = {}
    settled = {}
    if ended:
        for tier in runtime.inputs.TIERS:
            final = sorted((at, ep) for rank, at, ep in records if rank == tier and at > event.end)
            if final:
                settled[tier] = final[0][1]
    else:
        paths = predict_paths(meta, records)
        if time.time_ns() // 1_000_000 >= event.end:
            st.info("活动刚刚结束，刷新榜线即可查看收官记录。")
            return
    columns = st.columns(3)
    label = "收官实分" if ended else "预测终分"
    for tier, column in zip(runtime.inputs.TIERS, columns):
        series = event.ranks[tier]
        final = paths[tier].scores[-1] if tier in paths else settled.get(tier)
        column.metric(f"T{tier} · {label}", f"{final:,.0f}" if final is not None else "等待榜线")
        if len(series.times):
            column.caption(f"最近观测 {series.scores[-1]:,.0f} 分 · {clock(series.times[-1])}")
    if paths or settled or any(len(event.ranks[tier].times) for tier in runtime.inputs.TIERS):
        options = ["全场", "剩余赛程", "收官24小时"] if paths else ["全场", "收官24小时"]
        window = st.segmented_control("图表时段", options, default="全场", label_visibility="collapsed",
                                      key=f"chart-window-{event.event_id}") or "全场"
        chart = forecast_chart(event, paths, settled, window)
        if paths:
            st.caption("实线为实测，虚线为预测。点击图例开关档位，双击只看一档。")
        if any(path.opening_only for path in paths.values()):
            tiers = "、".join(f"T{t}" for t, path in paths.items() if path.opening_only)
            st.caption(f"{tiers} 的观测不足一小时，虚线按开场模型估计的平均涨速延伸。")
        st.plotly_chart(chart, key=f"event-chart-{event.event_id}", width="stretch",
                        config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                                "toImageButtonOptions": {"filename": f"活动{event.event_id}-档线预测", "scale": 2}})
    elif not ended:
        st.info("等待本场第一笔奖励档榜分。")


st.title("活动档线预测")
st.caption("Chronos-2 · 开场速度校准与小时榜线预测")


@st.fragment(run_every="2min")
def live_panel():
    heading, refresh = st.columns([4, 1], vertical_alignment="center")
    if refresh.button("刷新榜线"):
        current_snapshot.clear()
    try:
        with st.spinner("正在读取 HHWX 榜线…"):
            meta, records = current_snapshot()
        now = time.time_ns() // 1_000_000
        heading.subheader(f"国服活动 {meta['event_id']}")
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
