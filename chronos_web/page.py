"""Default live forecast, served from a shared observation-keyed result cache."""
from datetime import datetime, timedelta
from html import escape
import logging
import time

import numpy as np
import streamlit as st

from chronos_web import runtime
from chronos_web.chart import forecast_chart
from chronos_web.theme import (
    TIER_LABELS,
    TZ,
    format_clock,
    format_duration,
    format_score,
    format_wan,
    inject_theme,
    render_empty_state,
    render_event_tags,
    render_html,
    tier_color,
)


@st.cache_data(ttl=60, max_entries=1, show_spinner=False)
def current_snapshot():
    return runtime.fetch_current()


@st.cache_resource(show_spinner=False)
def load_policy():
    return runtime.Policy()


@st.cache_data(max_entries=16, show_spinner=False)
def predict_paths(meta, records):
    return load_policy().predict_paths(runtime.observed_event(meta, records))


def _recent_observed_pace(series) -> float | None:
    """Mean EP/min over the full hour ending at the latest observation."""
    if len(series.times) < 2:
        return None
    hour_start = int(series.times[-1]) - runtime.inputs.HOUR
    if hour_start < series.times[0]:
        return None
    # HHWX updates can miss the hour boundary by a few milliseconds.
    start_score = np.interp(hour_start, series.times, series.scores)
    return float(series.scores[-1] - start_score) / 60


def _remaining_mean_pace(path) -> float | None:
    if path is None or len(path.times) < 2:
        return None
    dt_min = (int(path.times[-1]) - int(path.times[0])) / 60_000.0
    if dt_min <= 0:
        return None
    return max(0.0, (float(path.scores[-1]) - float(path.scores[0])) / dt_min)


def _checkpoint_rows(event, paths) -> list[tuple[str, int]]:
    """Select concise upcoming Beijing-time checkpoints between now and event close."""
    if not paths:
        return []
    anchor = max(int(p.times[0]) for p in paths.values())
    end = int(event.end)
    if end <= anchor:
        return []

    hour = runtime.inputs.HOUR
    candidates: list[tuple[int, str, int]] = []  # (ts_ms, label, priority)

    # Upcoming 22:00 Beijing evening checkpoints (up to 2)
    anchor_dt = datetime.fromtimestamp(anchor / 1000.0, TZ)
    evening = anchor_dt.replace(hour=22, minute=0, second=0, microsecond=0)
    if int(evening.timestamp() * 1000) <= anchor + hour:
        evening += timedelta(days=1)
    added_evenings = 0
    while added_evenings < 2:
        ts = int(evening.timestamp() * 1000)
        if ts >= end - 2 * hour:
            break
        day_diff = (evening.date() - anchor_dt.date()).days
        prefix = "今晚" if day_diff == 0 else ("明晚" if day_diff == 1 else evening.strftime("%m-%d"))
        candidates.append((ts, f"{prefix} 22:00", 1))
        evening += timedelta(days=1)
        added_evenings += 1

    # Final sprint milestones
    for hours_left, label, priority in (
        (24, "收官前 24 小时", 2),
        (6, "收官前 6 小时", 3),
        (1, "收官前 1 小时", 3),
    ):
        ts = end - hours_left * hour
        if anchor + hour // 2 < ts < end - 20 * 60_000:
            candidates.append((ts, f"{label} · {format_clock(ts)}", priority))

    # Deduplicate checkpoints within 2 hours, preferring higher-priority sprint milestones
    candidates.sort(key=lambda item: item[0])
    chosen: list[tuple[int, str, int]] = []
    for item in candidates:
        if chosen and abs(item[0] - chosen[-1][0]) < 2 * hour:
            if item[2] > chosen[-1][2]:
                chosen[-1] = item
        else:
            chosen.append(item)

    rows = [(label, ts) for ts, label, _ in chosen[:5]]
    rows.append((f"活动收官 · {format_clock(end)}", end))
    return rows


def _render_header(meta, now_ms: int, latest_obs_ms: int | None):
    event_id = meta["event_id"]
    event_name = (meta.get("event_name") or "").strip()
    start_ms = int(meta["start_at"])
    end_ms = int(meta["end_at"])

    if now_ms < start_ms:
        status_cls = "fc-status-upcoming"
        status_html = "尚未开始"
    elif now_ms >= end_ms:
        status_cls = "fc-status-ended"
        status_html = "已收官"
    else:
        status_cls = "fc-status-live"
        status_html = '<span class="fc-pulse"></span>进行中'

    title_text = event_name or f"第 {event_id} 期活动"
    tags_html = render_event_tags(
        band=meta.get("band"),
        event_type=meta.get("event_type"),
        attribute=meta.get("attribute"),
    )
    obs_note = (
        f'<span class="fc-meta-sep">·</span><span class="tnum">最新榜分 {format_clock(latest_obs_ms)}</span>'
        if latest_obs_ms is not None
        else ""
    )

    render_html(
        f"""
        <div class="fc-header">
            <div class="fc-eyebrow-row">
                <span class="fc-eyebrow tnum">国服第 {event_id} 期 · BanG Dream! 档线预测</span>
                <span class="fc-status-pill {status_cls}">{status_html}</span>
            </div>
            <div class="fc-title-row">
                <h1 class="fc-title">{escape(title_text)}</h1>
            </div>
            {tags_html}
            <div class="fc-meta-line">
                <span class="tnum">{format_clock(start_ms)} — {format_clock(end_ms)}（北京时间）</span>
                {obs_note}
            </div>
        </div>
        """
    )


def _render_progress_bar(start_ms: int, end_ms: int, now_ms: int):
    total = max(end_ms - start_ms, 1)
    elapsed = min(max(now_ms - start_ms, 0), total)
    pct = 100.0 * elapsed / total
    if now_ms < start_ms:
        left_text = f"距开场 <strong>{format_duration(start_ms - now_ms)}</strong>"
        right_text = "等待活动开始"
    elif now_ms >= end_ms:
        left_text = "<strong>赛程已结束</strong>"
        right_text = "100%"
    else:
        left_text = f"距收官 <strong>{format_duration(end_ms - now_ms)}</strong>"
        right_text = f"赛程进度 <strong>{pct:.1f}%</strong>"

    render_html(
        f"""
        <div class="fc-progress-wrap">
            <div class="fc-progress-top tnum">
                <span>{left_text}</span>
                <span>{right_text}</span>
            </div>
            <div class="fc-progress-track">
                <div class="fc-progress-fill" style="width:{pct:.2f}%"></div>
            </div>
        </div>
        """
    )


def _render_tier_cards(event, paths, settled, ended: bool):
    cards_html = []
    score_label = "收官实分" if ended else "预测收官终分"

    for tier in runtime.inputs.TIERS:
        color = tier_color(tier)
        reward = TIER_LABELS.get(tier, "")
        series = event.ranks[tier]
        path = paths.get(tier)
        final = float(path.scores[-1]) if path is not None else settled.get(tier)

        has_obs = len(series.times) > 0
        current_score = float(series.scores[-1]) if has_obs else None
        current_time = int(series.times[-1]) if has_obs else None

        if ended:
            chip_cls = "fc-chip fc-chip-ok" if final is not None else "fc-chip"
            chip_text = "已结算" if final is not None else "等待结算"
        elif path is None:
            chip_cls = "fc-chip"
            chip_text = "等待榜线"
        elif path.opening_only:
            chip_cls = "fc-chip fc-chip-warn"
            chip_text = "开场均速估算"
        else:
            chip_cls = "fc-chip"
            chip_text = "Chronos-2"

        if final is not None:
            main_val = format_score(final)
            wan_val = format_wan(final)
            delta_html = ""
            if not ended and current_score is not None:
                rem = max(0.0, final - current_score)
                delta_html = f'<span class="fc-delta-badge tnum">余 +{format_wan(rem)}</span>'
            sub_html = f'<span class="tnum">≈ {wan_val}</span>{delta_html}'
        else:
            main_val = "等待榜线"
            sub_html = "<span>暂无可用预测</span>"

        # Mini progress bar of current observed score relative to predicted final
        if has_obs and final and final > 0:
            ratio = min(100.0, max(0.0, 100.0 * current_score / final))
            progress_html = (
                f'<div class="fc-mini-bar-wrap">'
                f'  <div class="fc-mini-bar-label tnum">'
                f'    <span>当前 {format_score(current_score)}</span>'
                f'    <span>{format_clock(current_time, "%H:%M")} · {ratio:.0f}%</span>'
                f'  </div>'
                f'  <div class="fc-mini-bar-track">'
                f'    <div class="fc-mini-bar-fill" style="width:{ratio:.1f}%;background:{color};"></div>'
                f'  </div>'
                f'</div>'
            )
        elif has_obs:
            progress_html = (
                f'<div class="fc-mini-bar-wrap">'
                f'  <div class="fc-mini-bar-label tnum">'
                f'    <span>当前 {format_score(current_score)}</span>'
                f'    <span>{format_clock(current_time, "%H:%M")} 实测</span>'
                f'  </div>'
                f'</div>'
            )
        else:
            progress_html = (
                '<div class="fc-mini-bar-wrap">'
                '  <div class="fc-mini-bar-label"><span>尚无实测榜线</span><span>—</span></div>'
                '</div>'
            )

        cur_pace = _recent_observed_pace(series)
        rem_pace = _remaining_mean_pace(path)
        cur_pace_str = f"{cur_pace:,.0f} 分/分" if cur_pace is not None else "—"
        if ended:
            right_stat_k = "全场均速"
            total_min = max((event.end - event.start) / 60_000.0, 1.0)
            right_stat_v = f"{final / total_min:,.0f} 分/分" if final is not None else "—"
        else:
            right_stat_k = "预计剩余均速"
            right_stat_v = f"{rem_pace:,.0f} 分/分" if rem_pace is not None else "—"

        cards_html.append(
            f"""
            <div class="fc-card">
                <div class="fc-card-accent" style="background:{color};"></div>
                <div class="fc-card-head">
                    <span class="fc-tier-id">
                        <span class="fc-dot" style="background:{color};"></span>
                        T{tier}
                        <span class="fc-tier-reward">{escape(reward)}</span>
                    </span>
                    <span class="{chip_cls}">{escape(chip_text)}</span>
                </div>
                <div class="fc-score-block">
                    <span class="fc-score-label">{score_label}</span>
                    <div class="fc-score-main tnum">{main_val}</div>
                    <div class="fc-score-sub">{sub_html}</div>
                </div>
                {progress_html}
                <div class="fc-card-foot">
                    <div class="fc-stat">
                        <span class="fc-stat-k">近 1h 实测涨速</span>
                        <span class="fc-stat-v tnum">{cur_pace_str}</span>
                    </div>
                    <div class="fc-stat">
                        <span class="fc-stat-k">{right_stat_k}</span>
                        <span class="fc-stat-v tnum">{right_stat_v}</span>
                    </div>
                </div>
            </div>
            """
        )

    render_html(f'<div class="fc-tier-grid">{"".join(cards_html)}</div>')


def _render_checkpoints(event, paths):
    rows = _checkpoint_rows(event, paths)
    if not rows:
        return

    tiers = [tier for tier in runtime.inputs.TIERS if tier in paths]
    if not tiers:
        return

    header_cells = "".join(
        f'<th><span class="fc-dot" style="background:{tier_color(t)};margin-right:6px;"></span>T{t}</th>'
        for t in tiers
    )

    body_rows = []
    for label, ts in rows:
        cells = []
        for tier in tiers:
            path = paths[tier]
            if ts < int(path.times[0]):
                cells.append('<td class="tnum">—</td>')
                continue
            val = float(np.interp(ts, path.times, path.scores))
            delta = max(0.0, val - float(path.scores[0]))
            cells.append(
                f'<td class="tnum">{format_score(val)}'
                f'<span class="fc-td-sub">+{format_wan(delta)}</span></td>'
            )
        body_rows.append(f"<tr><td>{escape(label)}</td>{''.join(cells)}</tr>")

    render_html(
        f"""
        <div class="fc-table-wrap">
            <div class="fc-section-head" style="margin:0;">
                <div>
                    <div class="fc-section-title">关键节点预估</div>
                    <div class="fc-section-sub">按当前预测曲线在各北京时间节点插值估算，小字为相对最新实测的预计增量</div>
                </div>
            </div>
            <table class="fc-table">
                <thead>
                    <tr>
                        <th>北京时间节点</th>
                        {header_cells}
                    </tr>
                </thead>
                <tbody>
                    {"".join(body_rows)}
                </tbody>
            </table>
        </div>
        """
    )


def show_forecast(meta, records, ended: bool):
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
            render_empty_state("活动刚刚结束", "点击右上角「刷新榜线」即可读取收官实分。")
            return

    _render_tier_cards(event, paths, settled, ended)

    has_series = any(len(event.ranks[tier].times) for tier in runtime.inputs.TIERS)
    if paths or settled or has_series:
        with st.container(border=True):
            ctrl_left, ctrl_right = st.columns([3, 2], vertical_alignment="center")
            with ctrl_left:
                render_html(
                    """
                    <div style="margin-bottom:0.1rem;">
                        <div class="fc-section-title">走势与涨速曲线</div>
                        <div class="fc-section-sub">实线为实测榜线，虚线为预测路径 · 点击图例可开关档位，双击可单独查看</div>
                    </div>
                    """
                )
            with ctrl_right:
                options = ["全场", "剩余赛程", "收官24小时"] if paths else ["全场", "收官24小时"]
                window = (
                    st.segmented_control(
                        "图表时段",
                        options,
                        default="全场",
                        label_visibility="collapsed",
                        key=f"chart-window-{event.event_id}",
                    )
                    or "全场"
                )

            chart = forecast_chart(event, paths, settled, window)
            st.plotly_chart(
                chart,
                key=f"event-chart-{event.event_id}",
                width="stretch",
                theme=None,
                config={
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                    "toImageButtonOptions": {
                        "filename": f"活动{event.event_id}-档线预测",
                        "scale": 2,
                    },
                },
            )

            if any(path.opening_only for path in paths.values()):
                opening_tiers = "、".join(f"T{t}" for t, path in paths.items() if path.opening_only)
                render_html(
                    f'<div class="fc-notice">{opening_tiers} 当前观测不足 1 小时，虚线暂按开场模型估计的平均涨速延伸，积累满 1 小时后自动切换至小时 Chronos-2 预测。</div>'
                )

        if paths and not ended:
            _render_checkpoints(event, paths)
    elif not ended:
        render_empty_state("等待首笔榜线", "活动已开始，正在等待 HHWX 返回本场第一笔奖励档观测数据。")


inject_theme()


@st.fragment(run_every="2min")
def live_panel():
    header_col, action_col = st.columns([5, 1], vertical_alignment="top")
    with action_col:
        render_html('<div style="height:0.35rem;"></div>')
        if st.button("↻ 刷新榜线", width="stretch"):
            current_snapshot.clear()

    try:
        with st.spinner("正在同步 HHWX 实时榜线…"):
            meta, records = current_snapshot()
        now = time.time_ns() // 1_000_000
        latest_obs = max((at for _, at, _ in records if at <= meta["end_at"]), default=None)

        with header_col:
            _render_header(meta, now, latest_obs)

        _render_progress_bar(int(meta["start_at"]), int(meta["end_at"]), now)

        if now < meta["start_at"]:
            ev_label = (meta.get("event_name") or "").strip() or f"第 {meta['event_id']} 期活动"
            render_empty_state(
                "活动尚未开始",
                f"「{ev_label}」将于 {format_clock(meta['start_at'])}（北京时间）开启，开场后自动开始预测。",
            )
        else:
            with st.spinner("正在计算三档预测曲线…"):
                show_forecast(meta, records, now >= meta["end_at"])

        render_html(
            """
            <div class="fc-footer">
                <span>模型：开场速度校准 + Chronos-2 小时预测（训练截至第 329 期）· 点预测仅供参考</span>
                <span>数据源：HHWX · 每 2 分钟自动刷新 · 需要 T1000 或历史回放可切换顶部「Skeleton 参照」</span>
            </div>
            """
        )
    except Exception as exc:
        logging.getLogger("predictor.chronos").exception("Live forecast unavailable")
        with header_col:
            render_html(
                """
                <div class="fc-header">
                    <div class="fc-eyebrow-row"><span class="fc-eyebrow">BanG Dream! CN · 档线预测</span></div>
                    <h1 class="fc-title">活动档线预测</h1>
                </div>
                """
            )
        st.error(f"暂时无法取得本场预测：{exc}")
        st.caption("如遇奖励档结构变更或 HHWX 临时不可用，可点击顶部导航切换到「Skeleton 参照」查看。")


live_panel()
