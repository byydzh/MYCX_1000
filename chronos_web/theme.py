"""Shared minimalist visual system and formatting helpers for the forecast web UI."""
from datetime import datetime, timedelta, timezone
from html import escape
import math

import streamlit as st

from plotly_viz import TIER_COLORS

TZ = timezone(timedelta(hours=8))

TIER_LABELS = {
    500: "高级贴纸",
    1000: "T1000",
    1500: "普通贴纸",
    2000: "徽章",
}

EVENT_TYPE_LABELS = {
    "mission_live": "任务 Live",
    "challenge": "挑战 Live",
    "versus": "竞演 Live",
    "live_try": "Live 试炼",
    "medley": "组曲 Live",
    "festival": "团队 Live 祭",
    "team_live_festival": "团队 Live 祭",
    "story": "普通活动",
}

BAND_INFO = {
    "ppp": ("Poppin'Party", "#FF3B72"),
    "ag": ("Afterglow", "#E53344"),
    "pp": ("Pastel*Palettes", "#34C79B"),
    "roselia": ("Roselia", "#3B4EC2"),
    "hhw": ("Hello, Happy World!", "#F59E0B"),
    "morfonica": ("Morfonica", "#38BDF8"),
    "ras": ("RAISE A SUILEN", "#14B8A6"),
    "mygo": ("MyGO!!!!!", "#3388BB"),
    "ave": ("Ave Mujica", "#7C2D4D"),
    "avemujica": ("Ave Mujica", "#7C2D4D"),
    "mix": ("跨团混合", "#64748B"),
}

ATTRIBUTE_INFO = {
    "pure": ("Pure", "#22A06B"),
    "cool": ("Cool", "#3B66F5"),
    "powerful": ("Powerful", "#E5484D"),
    "happy": ("Happy", "#EA7B16"),
}


def format_clock(ms: int | float, fmt: str = "%m-%d %H:%M") -> str:
    return datetime.fromtimestamp(float(ms) / 1000.0, TZ).strftime(fmt)


def format_wan(score: float | None) -> str:
    if score is None or not math.isfinite(score):
        return "—"
    if abs(score) >= 10_000:
        return f"{score / 10_000:,.1f} 万"
    return f"{score:,.0f}"


def format_score(score: float | None) -> str:
    if score is None or not math.isfinite(score):
        return "—"
    return f"{score:,.0f}"


def format_duration(ms: int | float) -> str:
    total_minutes = max(0, int(round(float(ms) / 60_000.0)))
    days, rem_minutes = divmod(total_minutes, 1440)
    hours, minutes = divmod(rem_minutes, 60)
    parts = []
    if days:
        parts.append(f"{days} 天")
    if hours or days:
        parts.append(f"{hours} 小时")
    if not days and (minutes or not parts):
        parts.append(f"{minutes} 分")
    return " ".join(parts)


def format_event_type(event_type: str | None) -> str:
    if not event_type:
        return ""
    return EVENT_TYPE_LABELS.get(str(event_type), str(event_type).replace("_", " "))


def format_band(band: str | None) -> tuple[str, str] | None:
    if not band:
        return None
    key = str(band).strip().lower()
    if key in BAND_INFO:
        return BAND_INFO[key]
    return (str(band), "#64748B")


def format_attribute(attribute: str | None) -> tuple[str, str] | None:
    if not attribute:
        return None
    key = str(attribute).strip().lower()
    if key in ATTRIBUTE_INFO:
        return ATTRIBUTE_INFO[key]
    return (str(attribute).title(), "#64748B")


def render_event_tags(
    *,
    band: str | None = None,
    event_type: str | None = None,
    attribute: str | None = None,
    extra: str | None = None,
) -> str:
    """Build concise inline pill badges for band, event type, and attribute."""
    tags = []
    band_meta = format_band(band)
    if band_meta:
        label, color = band_meta
        tags.append(
            f'<span class="fc-type-badge">'
            f'<span class="fc-dot" style="background:{color};margin-right:0.38rem;"></span>'
            f'{escape(label)}</span>'
        )
    type_label = format_event_type(event_type)
    if type_label:
        tags.append(f'<span class="fc-type-badge">{escape(type_label)}</span>')
    attr_meta = format_attribute(attribute)
    if attr_meta:
        label, color = attr_meta
        tags.append(
            f'<span class="fc-type-badge">'
            f'<span class="fc-dot" style="background:{color};margin-right:0.38rem;"></span>'
            f'{escape(label)}</span>'
        )
    if extra:
        tags.append(f'<span class="fc-type-badge">{escape(extra)}</span>')
    if not tags:
        return ""
    return f'<div class="fc-tag-row">{"".join(tags)}</div>'


def tier_color(tier: int) -> str:
    return TIER_COLORS.get(int(tier), "#475569")


def render_html(markup: str) -> None:
    """Render raw HTML safely without triggering Markdown 4-space indented code blocks."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_theme() -> None:
    """Inject a calm, editorial forecast stylesheet that breaks away from default dashboard chrome."""
    render_html(
        """
        <style>
        :root {
            --bg-canvas: #F7F8F6;
            --bg-surface: #FFFFFF;
            --bg-subtle: #F1F3EF;
            --ink-primary: #111827;
            --ink-secondary: #4B5563;
            --ink-muted: #6B7280;
            --line-subtle: rgba(17, 24, 39, 0.08);
            --line-strong: rgba(17, 24, 39, 0.14);
            --accent: #2563EB;
            --radius-card: 16px;
            --radius-pill: 999px;
            --shadow-card: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.025);
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: var(--bg-canvas);
            color: var(--ink-primary);
            font-family: "Inter", "HarmonyOS Sans SC", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        /* Clean centered editorial frame (clear fixed 60px top nav bar) */
        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"] {
            max-width: 1120px;
            padding-top: 4.75rem;
            padding-bottom: 3.5rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }

        /* Refine top navigation bar */
        header[data-testid="stHeader"] {
            background: rgba(247, 248, 246, 0.88);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--line-subtle);
        }

        [data-testid="stTopNavLink"] {
            font-weight: 500;
            font-size: 0.9rem;
            letter-spacing: 0.01em;
        }

        /* Hide noisy Streamlit chrome */
        #MainMenu, footer, [data-testid="stDecoration"] {
            display: none !important;
        }

        /* Tabular numbers everywhere */
        .tnum {
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1;
        }

        /* Editorial Page Header */
        .fc-header {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            margin-bottom: 0.25rem;
        }

        .fc-eyebrow-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.55rem;
        }

        .fc-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--ink-muted);
        }

        .fc-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.16rem 0.6rem;
            border-radius: var(--radius-pill);
            font-size: 0.74rem;
            font-weight: 600;
            line-height: 1.4;
        }

        .fc-status-live {
            background: rgba(16, 185, 129, 0.11);
            color: #047857;
        }

        .fc-status-ended {
            background: rgba(100, 116, 139, 0.12);
            color: #334155;
        }

        .fc-status-upcoming {
            background: rgba(37, 99, 235, 0.1);
            color: #1D4ED8;
        }

        .fc-pulse {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
            display: inline-block;
        }

        .fc-title-row {
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.65rem;
        }

        .fc-title {
            margin: 0;
            font-size: clamp(1.5rem, 2.6vw, 2rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ink-primary);
            line-height: 1.2;
        }

        .fc-type-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.62rem;
            border-radius: 8px;
            background: var(--bg-subtle);
            color: var(--ink-secondary);
            font-size: 0.79rem;
            font-weight: 500;
            border: 1px solid var(--line-subtle);
            line-height: 1.3;
        }

        .fc-tag-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.42rem;
            margin-top: 0.1rem;
        }

        .fc-meta-line {
            font-size: 0.85rem;
            color: var(--ink-muted);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }

        .fc-meta-sep {
            opacity: 0.45;
        }

        /* Slim Event Progress Strip */
        .fc-progress-wrap {
            margin: 0.85rem 0 1.25rem 0;
            padding: 0.78rem 1.05rem;
            background: var(--bg-surface);
            border: 1px solid var(--line-subtle);
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.025);
        }

        .fc-progress-top {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.75rem;
            flex-wrap: wrap;
            font-size: 0.82rem;
            color: var(--ink-secondary);
            margin-bottom: 0.48rem;
        }

        .fc-progress-top strong {
            color: var(--ink-primary);
            font-weight: 600;
        }

        .fc-progress-track {
            width: 100%;
            height: 5px;
            border-radius: 999px;
            background: #E9ECEF;
            overflow: hidden;
        }

        .fc-progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #2563EB 0%, #3B82F6 65%, #D97706 100%);
            transition: width 0.35s ease;
        }

        /* Tier Cards Grid */
        .fc-tier-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 0 0 1.35rem 0;
        }

        .fc-tier-grid-4 {
            grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
        }

        .fc-card {
            position: relative;
            background: var(--bg-surface);
            border: 1px solid var(--line-subtle);
            border-radius: var(--radius-card);
            padding: 1.15rem 1.2rem 1.05rem 1.2rem;
            box-shadow: var(--shadow-card);
            overflow: hidden;
            display: flex;
            flex-direction: column;
            gap: 0.7rem;
        }

        .fc-card-accent {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }

        .fc-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }

        .fc-tier-id {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--ink-primary);
            letter-spacing: -0.01em;
        }

        .fc-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        .fc-tier-reward {
            font-size: 0.76rem;
            font-weight: 500;
            color: var(--ink-muted);
        }

        .fc-chip {
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: var(--radius-pill);
            background: var(--bg-subtle);
            color: var(--ink-secondary);
            white-space: nowrap;
        }

        .fc-chip-warn {
            background: rgba(217, 119, 6, 0.12);
            color: #B45309;
        }

        .fc-chip-ok {
            background: rgba(16, 185, 129, 0.11);
            color: #047857;
        }

        .fc-score-block {
            display: flex;
            flex-direction: column;
            gap: 0.22rem;
        }

        .fc-score-label {
            font-size: 0.74rem;
            color: var(--ink-muted);
            font-weight: 500;
        }

        .fc-score-main {
            font-size: clamp(1.55rem, 2.2vw, 1.85rem);
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--ink-primary);
            line-height: 1.12;
        }

        .fc-score-sub {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            font-size: 0.8rem;
            color: var(--ink-secondary);
        }

        .fc-delta-badge {
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.1rem 0.42rem;
            border-radius: 6px;
            background: var(--bg-subtle);
            color: var(--ink-secondary);
        }

        /* Mini card progress bar */
        .fc-mini-bar-wrap {
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
        }

        .fc-mini-bar-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            color: var(--ink-muted);
        }

        .fc-mini-bar-track {
            width: 100%;
            height: 4px;
            border-radius: 999px;
            background: #EEF0F2;
            overflow: hidden;
        }

        .fc-mini-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        .fc-card-foot {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.5rem;
            padding-top: 0.65rem;
            border-top: 1px solid var(--line-subtle);
        }

        .fc-stat {
            display: flex;
            flex-direction: column;
            gap: 0.1rem;
        }

        .fc-stat-k {
            font-size: 0.71rem;
            color: var(--ink-muted);
        }

        .fc-stat-v {
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--ink-primary);
        }

        /* Section Surface & Chart Header */
        .fc-section-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.2rem 0 0.55rem 0;
        }

        .fc-section-title {
            font-size: 1rem;
            font-weight: 650;
            color: var(--ink-primary);
            letter-spacing: -0.015em;
            margin: 0;
        }

        .fc-section-sub {
            font-size: 0.8rem;
            color: var(--ink-muted);
            margin: 0.15rem 0 0 0;
        }

        /* Elevated white surface for Streamlit containers with border=True */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--bg-surface) !important;
            border: 1px solid var(--line-subtle) !important;
            border-radius: var(--radius-card) !important;
            box-shadow: var(--shadow-card) !important;
            padding: 1.05rem 1.2rem !important;
        }

        /* Clean minimalist checkpoint table */
        .fc-table-wrap {
            background: var(--bg-surface);
            border: 1px solid var(--line-subtle);
            border-radius: var(--radius-card);
            box-shadow: var(--shadow-card);
            padding: 1rem 1.2rem;
            margin-top: 1.2rem;
            overflow-x: auto;
        }

        .fc-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.65rem;
            font-size: 0.86rem;
        }

        .fc-table th {
            text-align: right;
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--ink-muted);
            padding: 0.55rem 0.65rem;
            border-bottom: 1px solid var(--line-strong);
            white-space: nowrap;
        }

        .fc-table th:first-child {
            text-align: left;
            padding-left: 0.25rem;
        }

        .fc-table td {
            text-align: right;
            padding: 0.62rem 0.65rem;
            border-bottom: 1px solid var(--line-subtle);
            color: var(--ink-primary);
            white-space: nowrap;
        }

        .fc-table td:first-child {
            text-align: left;
            padding-left: 0.25rem;
            font-weight: 500;
            color: var(--ink-secondary);
        }

        .fc-table tr:last-child td {
            border-bottom: none;
            font-weight: 700;
            background: rgba(17, 24, 39, 0.02);
        }

        .fc-table tr:last-child td:first-child {
            color: var(--ink-primary);
        }

        .fc-td-sub {
            display: block;
            font-size: 0.72rem;
            font-weight: 400;
            color: var(--ink-muted);
        }

        /* Buttons & Segmented controls polish */
        .stButton > button {
            border-radius: 10px !important;
            border: 1px solid var(--line-strong) !important;
            background: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            padding: 0.42rem 0.9rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
            transition: all 0.15s ease !important;
        }

        .stButton > button:hover {
            border-color: rgba(37, 99, 235, 0.4) !important;
            color: #1D4ED8 !important;
            background: #F8FAFF !important;
        }

        .stButton > button[kind="primary"] {
            background: #111827 !important;
            border-color: #111827 !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"]:hover {
            background: #1F2937 !important;
            border-color: #1F2937 !important;
            color: #FFFFFF !important;
        }

        /* Expander polish */
        details[data-testid="stExpander"] {
            background: var(--bg-surface);
            border: 1px solid var(--line-subtle) !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.025);
        }

        /* Subtle footer */
        .fc-footer {
            margin-top: 1.6rem;
            padding-top: 1rem;
            border-top: 1px solid var(--line-subtle);
            font-size: 0.78rem;
            color: var(--ink-muted);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .fc-notice {
            margin-top: 0.65rem;
            padding: 0.55rem 0.85rem;
            border-radius: 10px;
            background: rgba(217, 119, 6, 0.08);
            border: 1px solid rgba(217, 119, 6, 0.18);
            color: #92400E;
            font-size: 0.8rem;
        }

        .fc-empty {
            background: var(--bg-surface);
            border: 1px dashed var(--line-strong);
            border-radius: var(--radius-card);
            padding: 2.2rem 1.5rem;
            text-align: center;
            color: var(--ink-secondary);
            margin: 1rem 0;
        }

        .fc-empty-title {
            font-size: 1rem;
            font-weight: 600;
            color: var(--ink-primary);
            margin-bottom: 0.35rem;
        }

        /* Mobile responsiveness */
        @media (max-width: 820px) {
            .stMainBlockContainer,
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 4.1rem;
            }
            .fc-tier-grid {
                grid-template-columns: 1fr;
                gap: 0.75rem;
            }
        }
        </style>
        """
    )


def render_empty_state(title: str, subtitle: str) -> None:
    render_html(
        f"""
        <div class="fc-empty">
            <div class="fc-empty-title">{escape(title)}</div>
            <div>{escape(subtitle)}</div>
        </div>
        """
    )
