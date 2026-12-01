"""Skeleton + Kalman Filter reference prediction & historical replay page."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html import escape
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chronos_web.theme import (
    TIER_LABELS,
    format_score,
    format_wan,
    inject_theme,
    render_empty_state,
    render_event_tags,
    render_html,
    tier_color,
)
from config import API_SOURCE_CONFIGS, DEFAULT_CONFIG, list_presets, load_preset
from data_source import create_data_source
from domain_models import EventData, EventMeta
from math_models import CosineModeler, SeasonalityHandler
from plotly_viz import plot_prediction_plotly
from prediction_engine import PredictionEngine

logger = logging.getLogger('predictor.app')


# ==========================================
# 0. 辅助函数 (与 main_pipeline 保持口径一致)
# ==========================================
def wrap_event_data(data_pack) -> EventData:
    """将原始数据包转换为领域对象"""
    if not data_pack:
        return None
    meta_obj = data_pack['meta']
    if isinstance(meta_obj, dict):
        meta_obj = EventMeta.from_dict(data_pack['event_id'], meta_obj)

    return EventData(
        meta=meta_obj,
        df=data_pack['dataframe'],
        scale=data_pack['scale'],
        tier=data_pack.get('tier', 1000),
    )


def calculate_derived_columns(event_data: EventData) -> EventData:
    """计算派生列：hours_elapsed, speed, norm_speed"""
    df = event_data.df
    event_data.clean_data()

    # 维护延迟修复
    original_start = event_data.meta.start_at
    valid_points = df[df['value'] > 0]
    if not valid_points.empty:
        first_valid_ts = valid_points.iloc[0]['time']
        # 限制修正范围在开服 24 小时内，避免误判
        if first_valid_ts > original_start and (first_valid_ts - original_start) < 86400000:
            dt_first = datetime.fromtimestamp(first_valid_ts / 1000, timezone.utc)
            dt_corrected = dt_first.replace(minute=0, second=0, microsecond=0)
            corrected_start = int(dt_corrected.timestamp() * 1000)

            if corrected_start > original_start:
                event_data.meta.start_at = corrected_start

    start_ts = event_data.meta.start_at
    df['hours_elapsed'] = (df['time'] - start_ts) / 3600000.0

    if 'speed' not in df.columns:
        diff_val = df['value'].diff()
        diff_time = df['time'].diff() / 60000.0
        speed = diff_val / diff_time
        df['speed'] = speed.fillna(0.0)
        df.loc[~np.isfinite(df['speed']), 'speed'] = 0.0
        df.loc[df['speed'] < 0, 'speed'] = 0.0

    if 'norm_speed' not in df.columns:
        if event_data.scale is None or event_data.scale <= 0:
            raise ValueError(
                "无法获取有效的 T10 scale，请检查所选 API 数据源是否提供对应的 tier=10 / eventtop 数据。"
            )
        df['norm_speed'] = df['speed'] / event_data.scale

    event_data.df = df
    return event_data


PRESET_STATE_KEY = "selected_preset"
PRESET_SIGNATURE_KEY = "preset_applied_signature"
IGNORE_IDS_TEXT_KEY = "cfg_ignore_event_ids_text"
DEFAULT_PRESET_BY_MODEL = {
    "skeleton_kf": "learned_notebook",
}

PRIMARY_CONFIG_KEYS = [
    "api_source",
    "weekend_multiplier",
    "panic_scaler",
    "panic_ease_power",
    "refit_weight_scale",
    "similar_count",
    "ratio_min",
    "ratio_max",
    "scale_min",
    "scale_max",
    "t_start_cmp",
    "t_end_cap",
    "corr_min",
    "corr_max",
    "smooth_thresh1",
    "smooth_thresh2",
    "smooth_hard_cap",
]

ADVANCED_CONFIG_KEYS = [
    "refit_min_points",
    "refit_lambda",
    "refit_start_hours",
    "refit_recent_hours",
    "refit_conf_norm_hours",
    "refit_conf_max",
    "refit_base_min_ratio",
    "refit_base_max_ratio",
    "refit_linear_bound_scale",
    "refit_linear_zero_ratio",
    "refit_quad_min_ratio",
    "refit_quad_max_ratio",
]


def _config_state_key(param_name: str) -> str:
    return f"cfg_{param_name}"


def _format_ignore_ids(ignore_ids) -> str:
    if not ignore_ids:
        return ""
    return ", ".join(str(int(item)) for item in ignore_ids)


def _parse_ignore_ids(ignore_ids_str: str):
    if not ignore_ids_str or not ignore_ids_str.strip():
        return []
    return [int(x.strip()) for x in ignore_ids_str.replace("，", ",").split(",") if x.strip()]


def _apply_preset_to_session(model_id: str, preset_name: str) -> dict:
    preset_config = load_preset(model_id, preset_name)
    for key in PRIMARY_CONFIG_KEYS + ADVANCED_CONFIG_KEYS:
        st.session_state[_config_state_key(key)] = preset_config.get(key, DEFAULT_CONFIG.get(key))

    st.session_state[IGNORE_IDS_TEXT_KEY] = _format_ignore_ids(
        preset_config.get("ignore_event_ids", DEFAULT_CONFIG.get("ignore_event_ids", []))
    )
    st.session_state[PRESET_SIGNATURE_KEY] = f"{model_id}:{preset_name}"
    return preset_config


# ==========================================
# 1. 页面样式与标题
# ==========================================
inject_theme()

# ==========================================
# 2. 初始化 Session State
# ==========================================
defaults = {
    'img_bytes': None,
    'last_update_str': '暂无数据',
    'has_initialized': False,
    'last_run_error': None,
    PRESET_SIGNATURE_KEY: None,
    'current_score': None,
    'predicted_score': None,
    'actual_score': None,
    'current_event_id': None,
    'current_event_name': None,
    'current_event_band': None,
    'current_event_attr': None,
    'current_event_type': None,
    'is_debug_mode': False,
    'tier_results': {},
    'tier_targets': {},
    'tier_errors': {},
    'tier_warnings': {},
    'selected_tiers': [500, 1000, 1500, 2000],
    'run_timings': {},
    'data_source_status': [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==========================================
# 3. 顶部控制栏（无侧边栏）
# ==========================================
selected_model = "skeleton_kf"
available_presets = list_presets(selected_model)
if not available_presets:
    available_presets = [{
        "id": "default",
        "name": "default",
        "description": "Fallback to DEFAULT_CONFIG",
    }]

preset_options = [item["id"] for item in available_presets]
preset_lookup = {item["id"]: item for item in available_presets}
preferred_preset = DEFAULT_PRESET_BY_MODEL.get(selected_model, preset_options[0])
if preferred_preset not in preset_options:
    preferred_preset = preset_options[0]
if st.session_state.get(PRESET_STATE_KEY) not in preset_options:
    st.session_state[PRESET_STATE_KEY] = preferred_preset

ALL_TIERS = [500, 1000, 1500, 2000]
st.session_state['selected_tiers'] = [
    tier for tier in st.session_state.get('selected_tiers', ALL_TIERS)
    if tier in ALL_TIERS
] or ALL_TIERS

header_slot = st.empty()


def _render_skeleton_header():
    ev_id = st.session_state.get('current_event_id')
    ev_name = (st.session_state.get('current_event_name') or '').strip()
    if ev_id:
        skel_eyebrow = f"国服第 {ev_id} 期 · Skeleton + Kalman Filter 参照"
        skel_title = ev_name or f"第 {ev_id} 期 · Skeleton 参照"
        skel_tags = render_event_tags(
            band=st.session_state.get('current_event_band'),
            event_type=st.session_state.get('current_event_type'),
            attribute=st.session_state.get('current_event_attr'),
            extra="历史回放" if st.session_state.get('is_debug_mode') else None,
        )
    else:
        skel_eyebrow = "Skeleton + Kalman Filter · 历史参照与回放"
        skel_title = "Skeleton 历史参照"
        skel_tags = ""

    with header_slot.container():
        render_html(
            f"""
            <div class="fc-header" style="margin-bottom:1rem;">
                <div class="fc-eyebrow-row">
                    <span class="fc-eyebrow tnum">{escape(skel_eyebrow)}</span>
                </div>
                <div class="fc-title-row">
                    <h1 class="fc-title">{escape(skel_title)}</h1>
                </div>
                {skel_tags}
                <div class="fc-meta-line">
                    <span>基于历史同类型同档骨架与卡尔曼滤波，支持 T500 / T1000 / T1500 / T2000、参数微调及历史截断回放</span>
                </div>
            </div>
            """
        )


_render_skeleton_header()

with st.container(border=True):
    ctrl_preset, ctrl_tiers, ctrl_run = st.columns([2.2, 3.2, 1.3], vertical_alignment="bottom")
    with ctrl_preset:
        selected_preset = st.selectbox(
            "配置预设",
            options=preset_options,
            format_func=lambda preset_id: preset_lookup[preset_id].get("name", preset_id),
            key=PRESET_STATE_KEY,
        )
    with ctrl_tiers:
        selected_tiers = st.multiselect(
            "预测档位",
            options=ALL_TIERS,
            format_func=lambda t: f"T{t}",
            key='selected_tiers',
        )
    with ctrl_run:
        manual_btn = st.button("运行预测", type="primary", width="stretch")

    selected_preset_meta = preset_lookup[selected_preset]
    if selected_preset_meta.get("description"):
        st.caption(selected_preset_meta["description"])

    current_signature = f"{selected_model}:{selected_preset}"
    if (
        st.session_state.get(PRESET_SIGNATURE_KEY) != current_signature
        or _config_state_key('weekend_multiplier') not in st.session_state
    ):
        _apply_preset_to_session(selected_model, selected_preset)

    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        with st.expander("数据源与模型参数", expanded=False):
            st.caption("切换预设会重置控件；手动修改仅作用于当前会话，不回写配置文件。")

            api_source_keys = list(API_SOURCE_CONFIGS.keys())
            selected_api_source = st.selectbox(
                "API 数据源",
                options=api_source_keys,
                format_func=lambda key: API_SOURCE_CONFIGS[key].get('label', key),
                help=(
                    "HHWX 为主源；其请求、结构或空数据失败时会自动切换 "
                    "Bestdori，并在页面明示实际来源。直接选 Bestdori 时不会再切换。"
                ),
                key=_config_state_key('api_source'),
            )

            p_c1, p_c2 = st.columns(2)
            with p_c1:
                weekend_mult = st.slider(
                    "周末增强系数", 0.8, 1.5, step=0.05, key=_config_state_key('weekend_multiplier')
                )
                panic_scaler = st.slider(
                    "恐慌期最小加速倍数", 1.0, 3.0, step=0.05, key=_config_state_key('panic_scaler')
                )
                panic_ease_power = st.slider(
                    "恐慌期缓动指数", 0.1, 5.0, step=0.1, key=_config_state_key('panic_ease_power')
                )
                refit_weight_scale = st.number_input(
                    "拟合权重系数 (Log Scale)", 1.0, 100.0, step=1.0, key=_config_state_key('refit_weight_scale')
                )
                similar_count = st.number_input(
                    "参考历史活动数", 1, 10, step=1, key=_config_state_key('similar_count')
                )
            with p_c2:
                ratio_min = st.number_input("Ratio Min", step=0.05, key=_config_state_key('ratio_min'))
                ratio_max = st.number_input("Ratio Max", step=0.1, key=_config_state_key('ratio_max'))
                scale_min = st.number_input("Scale Min", step=0.1, key=_config_state_key('scale_min'))
                scale_max = st.number_input("Scale Max", step=0.1, key=_config_state_key('scale_max'))
                t_start_cmp = st.number_input("对比窗口起始", step=0.5, key=_config_state_key('t_start_cmp'))
                t_end_cap = st.number_input("窗口结束上限", step=1.0, key=_config_state_key('t_end_cap'))

            ignore_ids_str = st.text_input(
                "忽略的活动 ID (逗号分隔)",
                help="例如: 297, 298",
                key=IGNORE_IDS_TEXT_KEY,
            )
            ignore_ids = []
            if ignore_ids_str.strip():
                try:
                    ignore_ids = _parse_ignore_ids(ignore_ids_str)
                except ValueError:
                    st.error("忽略 ID 格式错误，请使用逗号分隔的数字")

            s_c1, s_c2 = st.columns(2)
            with s_c1:
                corr_min = st.number_input("24h 修正下限", step=0.05, key=_config_state_key('corr_min'))
                smooth_thresh1 = st.number_input(
                    "平滑阈值 1", 0.0, 1.0, step=0.01, key=_config_state_key('smooth_thresh1')
                )
                smooth_hard_cap = st.number_input(
                    "绝对硬顶", 0.0, 1.0, step=0.01, key=_config_state_key('smooth_hard_cap')
                )
            with s_c2:
                corr_max = st.number_input("24h 修正上限", step=0.05, key=_config_state_key('corr_max'))
                smooth_thresh2 = st.number_input(
                    "平滑阈值 2", 0.0, 1.0, step=0.01, key=_config_state_key('smooth_thresh2')
                )

        with st.expander("高级重拟合参数", expanded=False):
            st.caption("开放线上重拟合相关参数，便于 preset 覆盖和精细微调。")
            r_c1, r_c2 = st.columns(2)
            with r_c1:
                refit_min_points = st.number_input(
                    "Refit 最少点数", 1, 100, step=1, key=_config_state_key('refit_min_points')
                )
                refit_start_hours = st.number_input(
                    "Refit 起始小时", step=0.5, key=_config_state_key('refit_start_hours')
                )
                refit_conf_norm_hours = st.number_input(
                    "置信度归一化时长", step=1.0, key=_config_state_key('refit_conf_norm_hours')
                )
                refit_base_min_ratio = st.number_input(
                    "Base 下界比例", step=0.05, key=_config_state_key('refit_base_min_ratio')
                )
                refit_linear_bound_scale = st.number_input(
                    "A 边界缩放", step=0.05, key=_config_state_key('refit_linear_bound_scale')
                )
                refit_quad_min_ratio = st.number_input(
                    "B 下界比例", step=0.05, key=_config_state_key('refit_quad_min_ratio')
                )
            with r_c2:
                refit_lambda = st.number_input(
                    "Refit 正则强度", step=0.05, key=_config_state_key('refit_lambda')
                )
                refit_recent_hours = st.number_input(
                    "Refit 最近窗口", step=1.0, key=_config_state_key('refit_recent_hours')
                )
                refit_conf_max = st.number_input(
                    "Refit 最大权重", step=0.01, key=_config_state_key('refit_conf_max')
                )
                refit_base_max_ratio = st.number_input(
                    "Base 上界比例", step=0.05, key=_config_state_key('refit_base_max_ratio')
                )
                refit_linear_zero_ratio = st.number_input(
                    "A 向零收缩比例", step=0.05, key=_config_state_key('refit_linear_zero_ratio')
                )
                refit_quad_max_ratio = st.number_input(
                    "B 上界比例", step=0.05, key=_config_state_key('refit_quad_max_ratio')
                )

    with exp_col2:
        with st.expander("历史回放与假设性干预 (Debug)", expanded=bool(st.session_state.get('is_debug_mode'))):
            enable_debug = st.checkbox("启用历史回放模式", value=False)
            if enable_debug:
                d_c1, d_c2 = st.columns(2)
                with d_c1:
                    debug_event_id = st.number_input("目标 Event ID", min_value=1, value=312, step=1)
                with d_c2:
                    use_max_time = st.checkbox("使用最大观测时间 (禁用冻结)", value=False)

                if not use_max_time:
                    debug_freeze_str = st.text_input(
                        "冻结时间 (相对小时 或 UTC+8 时间)",
                        value="60.0",
                        help="输入数字（如 60.0）表示相对小时，或日期时间（如 2025-11-22 12:00:00）",
                    )
                else:
                    debug_freeze_str = None

                manual_points_raw = []
                manual_text = st.text_area(
                    "未来假设性数据点（每行：YYYY-MM-DD HH:MM 分数，UTC+8）",
                    value="",
                    height=88,
                    placeholder="2025-11-23 18:00 1000000\n2025-11-24 09:00 1500000",
                )
                if manual_text.strip():
                    for line in manual_text.strip().split('\n'):
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) >= 2:
                            try:
                                score_val = float(parts[-1])
                                time_str = " ".join(parts[:-1])
                                manual_points_raw.append({'time_str': time_str, 'score': score_val})
                            except ValueError:
                                st.error(f"无法解析行: {line}")
            else:
                debug_event_id = None
                debug_freeze_str = None
                use_max_time = True
                manual_points_raw = []

# ==========================================
# 4. 核心逻辑
# ==========================================
should_run = False
trigger_reason = ""

if manual_btn:
    should_run = True
    trigger_reason = "手动触发"
elif not st.session_state['has_initialized']:
    should_run = True
    trigger_reason = "首次加载"

if should_run:
    st.session_state['last_run_error'] = None
    st.session_state['data_source_status'] = []
    run_timings = {}
    timing_state = {'last': time.perf_counter(), 'start': time.perf_counter()}

    def _mark_timing(label: str):
        now = time.perf_counter()
        run_timings[label] = now - timing_state['last']
        timing_state['last'] = now

    current_config = load_preset(selected_model, selected_preset)
    current_config.update({
        'api_source': selected_api_source,
        'weekend_multiplier': weekend_mult,
        'panic_scaler': panic_scaler,
        'panic_ease_power': panic_ease_power,
        'refit_weight_scale': refit_weight_scale,
        'similar_count': int(similar_count),
        'ignore_event_ids': ignore_ids,
        'ratio_min': ratio_min, 'ratio_max': ratio_max,
        'scale_min': scale_min, 'scale_max': scale_max,
        't_start_cmp': t_start_cmp, 't_end_cap': t_end_cap,
        'corr_min': corr_min, 'corr_max': corr_max,
        'smooth_thresh1': smooth_thresh1, 'smooth_thresh2': smooth_thresh2,
        'smooth_hard_cap': smooth_hard_cap,
        'refit_min_points': int(refit_min_points),
        'refit_lambda': refit_lambda,
        'refit_start_hours': refit_start_hours,
        'refit_recent_hours': refit_recent_hours,
        'refit_conf_norm_hours': refit_conf_norm_hours,
        'refit_conf_max': refit_conf_max,
        'refit_base_min_ratio': refit_base_min_ratio,
        'refit_base_max_ratio': refit_base_max_ratio,
        'refit_linear_bound_scale': refit_linear_bound_scale,
        'refit_linear_zero_ratio': refit_linear_zero_ratio,
        'refit_quad_min_ratio': refit_quad_min_ratio,
        'refit_quad_max_ratio': refit_quad_max_ratio,
    })

    with st.spinner(f"正在拉取历史参考并运行 Skeleton 预测（{trigger_reason}）…"):
        ds = None
        try:
            source_key = current_config.get('api_source')
            fallback_enabled = str(source_key).lower() == 'hhwx'
            ds = create_data_source(source_key, allow_fallback=fallback_enabled)
            source_status = []

            def _capture_source_status(label, record):
                if not isinstance(record, dict):
                    return
                source_status.append({
                    'label': str(label),
                    'requested_source': record.get('requested_source', source_key),
                    'source': record.get('source', source_key),
                    'fallback_used': bool(record.get('fallback_used', False)),
                    'primary_error': record.get('primary_error'),
                })

            if enable_debug and debug_event_id:
                target_eid = int(debug_event_id)
            else:
                event_index_url = API_SOURCE_CONFIGS.get(source_key, {}).get('event_index_url', '未配置')
                try:
                    target_eid = ds.get_current_event_id()
                    _capture_source_status("活动列表/当前活动", ds.get_provenance("current_event"))
                except Exception as exc:
                    raise RuntimeError(
                        f"{str(source_key).upper()} 自动活动选择异常"
                        f"（事件列表 {event_index_url}）："
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

            if not target_eid:
                raise RuntimeError(
                    f"{str(source_key).upper()} 自动活动选择失败："
                    f"事件列表 {event_index_url} 已加载，"
                    "但 get_current_event_id() 未找到可用活动。"
                )
            elif not selected_tiers:
                st.warning("请至少选择一个预测档位。")
            else:
                meta_raw = ds.fetch_event_meta(target_eid)
                if not meta_raw:
                    raise RuntimeError(f"无法获取活动 {target_eid} 的元数据。")
                else:
                    _capture_source_status("活动元数据", ds.get_provenance("event_meta"))
                    meta_obj = EventMeta.from_dict(target_eid, meta_raw)
                    start_ts = meta_obj.start_at
                    tz_utc8 = timezone(timedelta(hours=8))

                    target_debug_h = None
                    if enable_debug and not use_max_time and debug_freeze_str:
                        try:
                            target_debug_h = float(debug_freeze_str)
                        except ValueError:
                            try:
                                for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"]:
                                    try:
                                        dt_freeze = datetime.strptime(debug_freeze_str, fmt)
                                        break
                                    except ValueError:
                                        continue
                                else:
                                    raise ValueError("无法识别的时间格式")
                                dt_freeze = dt_freeze.replace(tzinfo=tz_utc8)
                                ts_freeze = dt_freeze.timestamp() * 1000
                                target_debug_h = (ts_freeze - start_ts) / 3600000.0
                            except Exception as e:
                                st.error(f"冻结时间解析失败: {e}")
                                target_debug_h = None
                        if target_debug_h is not None and target_debug_h < 0:
                            target_debug_h = 0.0

                    manual_points = []
                    if manual_points_raw:
                        for mp in manual_points_raw:
                            try:
                                t_str = mp['time_str']
                                for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"]:
                                    try:
                                        dt_mp = datetime.strptime(t_str, fmt)
                                        break
                                    except ValueError:
                                        continue
                                else:
                                    continue
                                dt_mp = dt_mp.replace(tzinfo=tz_utc8)
                                ts_mp = dt_mp.timestamp() * 1000
                                h_mp = (ts_mp - start_ts) / 3600000.0
                                manual_points.append({'hours': h_mp, 'score': mp['score']})
                            except Exception:
                                pass

                    seasonality = SeasonalityHandler(
                        weekend_multiplier=float(current_config.get('weekend_multiplier', weekend_mult)),
                        panic_scaler=float(current_config.get('panic_scaler', panic_scaler)),
                        panic_ease_power=float(current_config.get('panic_ease_power', panic_ease_power)),
                    )
                    modeler = CosineModeler()
                    engine = PredictionEngine(seasonality, modeler, config=current_config)

                    event_type = meta_raw.get('event_type', 'unknown')
                    target_debug_limit_ts = None
                    if target_debug_h is not None:
                        target_debug_limit_ts = int(start_ts + target_debug_h * 3600000)
                    scale_observation = ds.fetch_top10_max_speed_observation(
                        target_eid,
                        debug_limit_ts=target_debug_limit_ts,
                        allow_fallback=fallback_enabled,
                    )
                    _capture_source_status(
                        "T10 scale",
                        {
                            'requested_source': source_key,
                            'source': scale_observation.source,
                            'fallback_used': scale_observation.fallback_used,
                            'primary_error': scale_observation.primary_error,
                        },
                    )
                    scale_val = scale_observation.value
                    if scale_val is None or not np.isfinite(scale_val) or scale_val <= 0:
                        scale_url = ds.api_config['top10_url'].format(
                            server=ds.server_index,
                            event_id=target_eid,
                        )
                        failure_details = [scale_observation.primary_error or scale_url]
                        if fallback_enabled:
                            failure_details.append(
                                scale_observation.fallback_error or 'Bestdori 回退未返回可计算速度'
                            )
                        raise RuntimeError("T10 scale 获取失败：" + "；".join(failure_details))
                    _mark_timing("共享资源: meta/scale")

                    def _fetch_one_tier(tier):
                        tds = create_data_source(
                            current_config.get('api_source'),
                            allow_fallback=fallback_enabled,
                        )
                        try:
                            tp = tds.fetch_event_data_pack(target_eid, tier=tier, meta=meta_raw, scale=scale_val)
                            if not tp:
                                return tier, None, None, "数据不可用", []
                            sp = tds.find_similar_events(
                                target_eid,
                                event_type,
                                count=int(current_config.get('similar_count', similar_count)),
                                ignore_ids=current_config.get('ignore_event_ids', ignore_ids),
                                tier=tier,
                                allow_scale_fallback=fallback_enabled,
                                allow_tier_interpolation=False,
                            )
                            notices = []
                            tracker_provenance = tp.get('source_provenance', {}).get('tracker') or {}
                            if tracker_provenance:
                                notices.append({'label': f'T{tier} 当前榜线', **tracker_provenance})
                            history_sources = {}
                            for pack in sp:
                                tracker_source = str(pack.get('source') or '').lower()
                                if tracker_source:
                                    history_sources.setdefault(tracker_source, False)
                                if pack.get('fallback_used'):
                                    history_sources[str(tds.fallback_api_source).lower()] = True

                            for actual_source, used_fallback in sorted(history_sources.items()):
                                notices.append({
                                    'label': f'T{tier} 历史参考',
                                    'requested_source': source_key,
                                    'source': actual_source,
                                    'fallback_used': used_fallback,
                                })
                            return tier, tp, sp, None, notices
                        except Exception as exc:
                            return tier, None, None, str(exc), []
                        finally:
                            tds.close()

                    tier_packs = {}
                    tier_similar = {}
                    tier_errors_dict = {}
                    tier_warnings_dict = {}
                    max_workers = min(len(selected_tiers), 4)
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {executor.submit(_fetch_one_tier, t): t for t in selected_tiers}
                        for f in as_completed(futures):
                            tier, tp, sp, err, notices = f.result()
                            for notice in notices:
                                _capture_source_status(notice.get('label'), notice)
                            if err:
                                tier_errors_dict[tier] = err
                            else:
                                tier_packs[tier] = tp
                                tier_similar[tier] = sp
                    _mark_timing("API: 当前档线+相似活动")

                    tier_data_dict = {}
                    tier_results_dict = {}

                    for tier in selected_tiers:
                        if tier not in tier_packs:
                            if tier not in tier_errors_dict:
                                tier_errors_dict[tier] = "数据不可用"
                            continue

                        tier_target = wrap_event_data(tier_packs[tier])
                        try:
                            tier_target = calculate_derived_columns(tier_target)
                        except Exception:
                            tier_errors_dict[tier] = "数据异常"
                            continue

                        tier_target.full_df = tier_target.df.copy()

                        if target_debug_h is not None:
                            limit_ts = tier_target.meta.start_at + (target_debug_h * 3600 * 1000)
                            tier_target.df = tier_target.df[tier_target.df['time'] <= limit_ts].copy()

                        history_events = []
                        for pack in tier_similar.get(tier, []):
                            if pack.get('is_interpolated_tier'):
                                source_tiers = pack.get('interpolated_from_tiers') or []
                                if source_tiers:
                                    tier_warnings_dict[tier] = (
                                        f"历史先验缺失，使用 T{source_tiers[0]}/T{source_tiers[1]} "
                                        f"相邻榜线合成 baseline"
                                    )
                            h_data = wrap_event_data(pack)
                            try:
                                h_data = calculate_derived_columns(h_data)
                                history_events.append(h_data)
                            except Exception:
                                pass

                        try:
                            result = engine.predict(
                                tier_target,
                                history_events,
                                debug_hours=target_debug_h,
                                manual_points=manual_points,
                            )
                        except Exception as e:
                            tier_errors_dict[tier] = f"预测失败: {e}"
                            continue

                        tier_data_dict[tier] = tier_target
                        tier_results_dict[tier] = result
                    _mark_timing("模型预测")

                    if tier_data_dict:
                        fig = plot_prediction_plotly(
                            tier_data_dict,
                            tier_results_dict,
                            debug_hours=target_debug_h,
                            manual_points=manual_points,
                        )
                        st.session_state['img_bytes'] = fig
                    else:
                        st.session_state['img_bytes'] = None
                    _mark_timing("主图绘制")

                    st.session_state['tier_results'] = tier_results_dict
                    st.session_state['tier_targets'] = tier_data_dict
                    st.session_state['tier_errors'] = tier_errors_dict
                    st.session_state['tier_warnings'] = tier_warnings_dict
                    st.session_state['current_event_id'] = target_eid
                    st.session_state['current_event_name'] = meta_raw.get('event_name')
                    st.session_state['current_event_band'] = meta_raw.get('band')
                    st.session_state['current_event_attr'] = meta_raw.get('attribute')
                    st.session_state['current_event_type'] = event_type
                    st.session_state['data_source_status'] = source_status
                    st.session_state['is_debug_mode'] = enable_debug
                    if not tier_results_dict:
                        error_details = "；".join(
                            f"T{tier}: {message}"
                            for tier, message in sorted(tier_errors_dict.items())
                        ) or "未生成任何榜线结果"
                        raise RuntimeError(f"Event {target_eid} 预测失败：{error_details}")

                    run_timings["总计"] = time.perf_counter() - timing_state['start']
                    st.session_state['run_timings'] = run_timings
                    logger.warning(
                        "[perf] " + " | ".join(
                            f"{label}={elapsed:.2f}s" for label, elapsed in run_timings.items()
                        )
                    )

                    beijing_tz = timezone(timedelta(hours=8))
                    st.session_state['last_update_str'] = datetime.now(beijing_tz).strftime('%H:%M:%S')
                    st.session_state['has_initialized'] = True
                    st.session_state['last_run_error'] = None
                    _render_skeleton_header()

        except Exception as e:
            st.session_state['has_initialized'] = False
            if 'source_status' in locals():
                st.session_state['data_source_status'] = source_status
            st.session_state['last_run_error'] = f"{type(e).__name__}: {e}"
            logger.exception("预测运行失败")
        finally:
            if ds is not None:
                ds.close()

# ==========================================
# 5. 结果展示
# ==========================================
render_html('<div style="height:0.65rem;"></div>')

if st.session_state.get('last_run_error'):
    st.error(f"本轮运行失败：{st.session_state['last_run_error']}")

tier_results = st.session_state.get('tier_results', {})
tier_targets = st.session_state.get('tier_targets', {})
tier_errors = st.session_state.get('tier_errors', {})
tier_warnings = st.session_state.get('tier_warnings', {})

if tier_results or tier_errors:
    cards_html = []
    all_shown_tiers = sorted(set(tier_results.keys()) | set(tier_errors.keys()))
    for tier in all_shown_tiers:
        color = tier_color(tier)
        reward = TIER_LABELS.get(tier, "")
        if tier in tier_results:
            r = tier_results[tier]
            t = tier_targets.get(tier)
            cur = float(t.df['value'].max()) if t is not None and not t.df.empty else None
            pred = float(r.final_score)
            rem_html = (
                f'<span class="fc-delta-badge tnum">余 +{format_wan(max(0.0, pred - cur))}</span>'
                if cur is not None
                else ""
            )

            debug_stat_html = ""
            if st.session_state.get('is_debug_mode') and t is not None and t.full_df is not None and not t.full_df.empty:
                actual = float(t.full_df.iloc[-1]['value'])
                err_pct = 100.0 * (pred - actual) / actual if actual > 0 else 0.0
                sign = "+" if err_pct >= 0 else ""
                debug_stat_html = (
                    f'<div class="fc-card-foot">'
                    f'  <div class="fc-stat"><span class="fc-stat-k">实际终分</span>'
                    f'    <span class="fc-stat-v tnum">{format_score(actual)}</span></div>'
                    f'  <div class="fc-stat"><span class="fc-stat-k">相对误差</span>'
                    f'    <span class="fc-stat-v tnum">{sign}{err_pct:.2f}%</span></div>'
                    f'</div>'
                )
            else:
                ratio_val = getattr(r, 'ratio', None)
                ratio_str = f"{ratio_val:.2f}×" if ratio_val is not None and np.isfinite(ratio_val) else "—"
                debug_stat_html = (
                    f'<div class="fc-card-foot">'
                    f'  <div class="fc-stat"><span class="fc-stat-k">当前观测</span>'
                    f'    <span class="fc-stat-v tnum">{format_score(cur)}</span></div>'
                    f'  <div class="fc-stat"><span class="fc-stat-k">强度 Ratio</span>'
                    f'    <span class="fc-stat-v tnum">{ratio_str}</span></div>'
                    f'</div>'
                )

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
                        <span class="fc-chip">Skeleton</span>
                    </div>
                    <div class="fc-score-block">
                        <span class="fc-score-label">预测收官终分</span>
                        <div class="fc-score-main tnum">{format_score(pred)}</div>
                        <div class="fc-score-sub">
                            <span class="tnum">≈ {format_wan(pred)}</span>
                            {rem_html}
                        </div>
                    </div>
                    {debug_stat_html}
                </div>
                """
            )
        else:
            err_msg = tier_errors.get(tier, "数据不可用")
            cards_html.append(
                f"""
                <div class="fc-card">
                    <div class="fc-card-accent" style="background:{color};opacity:0.35;"></div>
                    <div class="fc-card-head">
                        <span class="fc-tier-id">
                            <span class="fc-dot" style="background:{color};"></span>
                            T{tier}
                        </span>
                        <span class="fc-chip fc-chip-warn">不可用</span>
                    </div>
                    <div class="fc-score-block">
                        <span class="fc-score-label">状态说明</span>
                        <div style="font-size:0.86rem;color:#92400E;line-height:1.45;">{escape(err_msg)}</div>
                    </div>
                </div>
                """
            )

    render_html(f'<div class="fc-tier-grid fc-tier-grid-4">{"".join(cards_html)}</div>')

for tier, warn in sorted(tier_warnings.items()):
    st.warning(f"T{tier}: {warn}")

if st.session_state.get('img_bytes'):
    with st.container(border=True):
        render_html(
            """
            <div class="fc-section-head" style="margin-top:0;">
                <div>
                    <div class="fc-section-title">Skeleton 累计分与归一化速度</div>
                    <div class="fc-section-sub">实线为实测，虚线为骨架预测 · 点击图例可开关档位，双击可单独查看</div>
                </div>
            </div>
            """
        )
        st.plotly_chart(
            st.session_state['img_bytes'],
            width='stretch',
            theme=None,
            config={
                'displaylogo': False,
                'modeBarButtonsToRemove': [
                    'select2d',
                    'lasso2d',
                    'autoScale2d',
                    'toggleSpikelines',
                ],
                'toImageButtonOptions': {
                    'format': 'png',
                    'filename': f'event_{st.session_state.get("current_event_id") or "skeleton"}_prediction',
                    'height': 900,
                    'width': 1200,
                    'scale': 2,
                },
            },
        )
elif not st.session_state.get('last_run_error') and not tier_errors:
    render_empty_state("暂无预测结果", "点击上方「运行预测」拉取当前或历史活动数据。")

# 底部极简元信息栏
source_status = st.session_state.get('data_source_status', [])
actual_sources = []
for item in source_status:
    actual_source = str(item.get('source') or '').strip().upper()
    if actual_source and actual_source not in actual_sources:
        actual_sources.append(actual_source)
source_summary = " / ".join(actual_sources) if actual_sources else "—"
if any(item.get('fallback_used') for item in source_status):
    source_summary += "（已自动切换）"

timings = st.session_state.get('run_timings') or {}
total_sec = f"{timings['总计']:.2f}s" if '总计' in timings else "—"

render_html(
    f"""
    <div class="fc-footer tnum">
        <span>数据来源：{escape(source_summary)} · 更新于 {escape(st.session_state['last_update_str'])}</span>
        <span>本轮耗时：{total_sec} · 预设：{escape(selected_preset)}</span>
    </div>
    """
)

if timings:
    with st.expander("查看本轮耗时明细", expanded=False):
        timing_lines = " · ".join(f"{label} `{elapsed:.2f}s`" for label, elapsed in timings.items())
        st.markdown(timing_lines)
