# plotly_viz.py
from datetime import datetime, timedelta, timezone
from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from domain_models import EventData, PredictionResult

TIER_COLORS: Dict[int, str] = {
    500: '#2563EB',
    1000: '#0F766E',
    1500: '#D97706',
    2000: '#DC2626',
}

TIER_DASH_STYLES: Dict[int, str] = {
    500: 'dash',
    1000: 'dash',
    1500: 'dash',
    2000: 'dash',
}

GRID_COLOR = 'rgba(17, 24, 39, 0.065)'
AXIS_COLOR = '#6B7280'
INK_COLOR = '#111827'
FONT_FAMILY = (
    'Inter, HarmonyOS Sans SC, PingFang SC, Hiragino Sans GB, '
    'Microsoft YaHei, -apple-system, BlinkMacSystemFont, sans-serif'
)


def _to_real_time(hours_array, start_ts, tz_offset=8):
    start_dt_utc = datetime.fromtimestamp(start_ts / 1000, timezone.utc)
    start_dt_local = (start_dt_utc + timedelta(hours=tz_offset)).replace(tzinfo=None)
    deltas = pd.to_timedelta(hours_array, unit='h')
    result = start_dt_local + deltas
    if hasattr(result, 'to_pydatetime'):
        converted = result.to_pydatetime()
        if isinstance(converted, np.ndarray):
            return converted
        return np.array([converted]) if not hasattr(converted, '__iter__') else converted
    return result


def _first(arr):
    if hasattr(arr, 'iloc'):
        val = arr.iloc[0]
    elif hasattr(arr, '__getitem__'):
        val = arr[0]
    else:
        val = arr
    return val.to_pydatetime() if hasattr(val, 'to_pydatetime') else val


def _last(arr):
    if hasattr(arr, 'iloc'):
        val = arr.iloc[-1]
    elif hasattr(arr, '__getitem__'):
        val = arr[-1]
    else:
        val = arr
    return val.to_pydatetime() if hasattr(val, 'to_pydatetime') else val


def _endpoint_yshifts(endpoints: Dict[int, float]) -> Dict[int, int]:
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


def plot_prediction_plotly(
    tier_data: Dict[int, EventData],
    tier_results: Dict[int, PredictionResult],
    debug_hours: float = None,
    manual_points: list = None,
    tz_offset: int = 8,
) -> go.Figure:
    """使用 Plotly 绘制多线交互式预测图（累计分 + 归一化速度双面板）"""

    tiers = sorted(t for t in tier_data if t in tier_results)
    if not tiers:
        return go.Figure()

    primary = tier_data[tiers[0]]
    start_ts = primary.meta.start_at
    has_manual = 'is_manual' in primary.df.columns

    if debug_hours is not None:
        now_hours = debug_hours
    else:
        if has_manual:
            real_df = primary.df[~primary.df['is_manual']]
            now_hours = real_df['hours_elapsed'].max() if not real_df.empty else 0
        else:
            now_hours = primary.df['hours_elapsed'].max()
    now_dt = _first(_to_real_time(np.array([now_hours]), start_ts, tz_offset))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        row_heights=[0.60, 0.40],
        subplot_titles=('累计档线（万分）', '归一化涨分速度（相对 T10）'),
    )
    for title in fig.layout.annotations:
        title.update(
            x=0,
            xanchor='left',
            font=dict(size=13, color='#374151', family=FONT_FAMILY),
        )

    final_scores = {tier: float(tier_results[tier].final_score) for tier in tiers}
    yshifts = _endpoint_yshifts(final_scores)

    # ========== 面板 1: 累计档线（万分）==========
    for tier in tiers:
        data = tier_data[tier]
        result = tier_results[tier]
        color = TIER_COLORS.get(tier, '#475569')
        dash = TIER_DASH_STYLES.get(tier, 'dash')
        tier_label = f'T{tier}'

        if has_manual:
            mask_real = ~data.df['is_manual']
            obs_hours = data.df.loc[mask_real, 'hours_elapsed'].values
            obs_score = data.df.loc[mask_real, 'value'].values
        else:
            obs_hours = data.df['hours_elapsed'].values
            obs_score = data.df['value'].values
        obs_time = _to_real_time(obs_hours, start_ts, tz_offset)
        full_time = _to_real_time(result.full_t_score, start_ts, tz_offset)

        fig.add_trace(
            go.Scatter(
                x=obs_time,
                y=obs_score / 10_000.0,
                customdata=obs_score,
                mode='lines',
                name=tier_label,
                line=dict(color=color, width=2.2),
                legendgroup=f't{tier}',
                hovertemplate=f'{tier_label} 实测　%{{customdata:,.0f}} 分<extra></extra>',
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=full_time,
                y=result.full_score / 10_000.0,
                customdata=result.full_score,
                mode='lines',
                name=f'{tier_label} 预测',
                line=dict(color=color, dash=dash, width=2.4),
                legendgroup=f't{tier}',
                showlegend=False,
                hovertemplate=f'{tier_label} 预测　%{{customdata:,.0f}} 分<extra></extra>',
            ),
            row=1,
            col=1,
        )

        pred_final_time = _last(full_time)
        pred_final_score = float(result.final_score)
        fig.add_trace(
            go.Scatter(
                x=[pred_final_time],
                y=[pred_final_score / 10_000.0],
                customdata=[pred_final_score],
                mode='markers',
                marker=dict(
                    color=color,
                    symbol='diamond',
                    size=7,
                    line=dict(color='#FFFFFF', width=1.2),
                ),
                legendgroup=f't{tier}',
                showlegend=False,
                cliponaxis=False,
                hovertemplate=f'{tier_label} 预测终分　%{{customdata:,.0f}} 分<extra></extra>',
            ),
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=pred_final_time,
            y=pred_final_score / 10_000.0,
            xref='x',
            yref='y',
            text=f'<b>{pred_final_score / 10_000:,.1f}万</b>',
            showarrow=False,
            font=dict(color=color, size=11, family=FONT_FAMILY),
            xanchor='left',
            xshift=8,
            yshift=yshifts.get(tier, 0),
        )

    # 人工干预（分数面板）
    if has_manual:
        mask_manual = primary.df['is_manual']
        manual_hours = primary.df.loc[mask_manual, 'hours_elapsed'].values
        manual_score = primary.df.loc[mask_manual, 'value'].values
        if len(manual_hours) > 0:
            manual_time_dt = _to_real_time(manual_hours, start_ts, tz_offset)
            fig.add_trace(
                go.Scatter(
                    x=manual_time_dt,
                    y=manual_score / 10_000.0,
                    customdata=manual_score,
                    mode='lines',
                    name='假设路径',
                    line=dict(color='#9333EA', dash='dot', width=2),
                    opacity=0.85,
                    hovertemplate='假设路径　%{customdata:,.0f} 分<extra></extra>',
                    legendgroup='manual',
                    showlegend=True,
                ),
                row=1,
                col=1,
            )
        if manual_points:
            mp_hours = np.array([p['hours'] for p in manual_points])
            mp_scores = np.array([p['score'] for p in manual_points])
            mp_times = _to_real_time(mp_hours, start_ts, tz_offset)
            fig.add_trace(
                go.Scatter(
                    x=mp_times,
                    y=mp_scores / 10_000.0,
                    customdata=mp_scores,
                    mode='markers',
                    marker=dict(symbol='star', size=11, color='#9333EA'),
                    name='假设点',
                    hovertemplate='假设点　%{customdata:,.0f} 分<extra></extra>',
                    legendgroup='manual',
                    showlegend=True,
                ),
                row=1,
                col=1,
            )

    # 实际曲线（debug 模式）
    if debug_hours is not None:
        for tier in tiers:
            data = tier_data[tier]
            if data.full_df is None or data.full_df.empty:
                continue
            color = TIER_COLORS.get(tier, '#475569')
            full_df = data.full_df
            full_real_time = _to_real_time(full_df['hours_elapsed'].values, start_ts, tz_offset)
            fig.add_trace(
                go.Scatter(
                    x=full_real_time,
                    y=full_df['value'] / 10_000.0,
                    customdata=full_df['value'],
                    mode='lines',
                    name=f'T{tier} 实际走势',
                    line=dict(color=color, dash='dot', width=1.6),
                    opacity=0.55,
                    hovertemplate=f'T{tier} 实际　%{{customdata:,.0f}} 分<extra></extra>',
                    legendgroup=f't{tier}',
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            real_final_score = float(full_df.iloc[-1]['value'])
            real_final_time = _last(full_real_time)
            fig.add_trace(
                go.Scatter(
                    x=[real_final_time],
                    y=[real_final_score / 10_000.0],
                    customdata=[real_final_score],
                    mode='markers',
                    name=f'T{tier} 实分',
                    marker=dict(color=color, size=9, symbol='x'),
                    hovertemplate=f'T{tier} 实收　%{{customdata:,.0f}} 分<extra></extra>',
                    legendgroup=f't{tier}',
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    # ========== 面板 2: 归一化速度 ==========
    for tier in tiers:
        data = tier_data[tier]
        result = tier_results[tier]
        color = TIER_COLORS.get(tier, '#475569')
        dash = TIER_DASH_STYLES.get(tier, 'dash')
        tier_label = f'T{tier}'

        if has_manual:
            mask_real = ~data.df['is_manual']
            obs_hours = data.df.loc[mask_real, 'hours_elapsed'].values
            obs_speed = data.df.loc[mask_real, 'norm_speed'].values
        else:
            obs_hours = data.df['hours_elapsed'].values
            obs_speed = data.df['norm_speed'].values
        obs_time = _to_real_time(obs_hours, start_ts, tz_offset)
        pred_time = _to_real_time(result.future_t, start_ts, tz_offset)

        fig.add_trace(
            go.Scatter(
                x=obs_time,
                y=obs_speed,
                mode='lines',
                name=f'{tier_label} 实测速度',
                line=dict(color=color, width=1.6),
                legendgroup=f't{tier}',
                showlegend=False,
                hovertemplate=f'{tier_label} 实测　%{{y:.4f}}<extra></extra>',
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=pred_time,
                y=result.future_speed,
                mode='lines',
                name=f'{tier_label} 预测速度',
                line=dict(color=color, dash=dash, width=1.8),
                opacity=0.85,
                legendgroup=f't{tier}',
                showlegend=False,
                hovertemplate=f'{tier_label} 预测　%{{y:.4f}}<extra></extra>',
            ),
            row=2,
            col=1,
        )

    if has_manual:
        mask_manual = primary.df['is_manual']
        manual_hours = primary.df.loc[mask_manual, 'hours_elapsed'].values
        manual_speed = primary.df.loc[mask_manual, 'norm_speed'].values
        if len(manual_hours) > 0:
            manual_time_dt = _to_real_time(manual_hours, start_ts, tz_offset)
            fig.add_trace(
                go.Scatter(
                    x=manual_time_dt,
                    y=manual_speed,
                    mode='lines',
                    name='假设路径速度',
                    line=dict(color='#9333EA', dash='dot', width=1.8),
                    opacity=0.8,
                    legendgroup='manual',
                    showlegend=False,
                    hovertemplate='假设速度　%{y:.4f}<extra></extra>',
                ),
                row=2,
                col=1,
            )

    # ===== 当前截断/观测竖线 =====
    now_label = '冻结时刻' if debug_hours is not None else '最新实测'
    fig.add_shape(
        type='line',
        x0=now_dt,
        x1=now_dt,
        y0=0,
        y1=1,
        xref='x',
        yref='paper',
        line=dict(color='rgba(100, 116, 139, 0.55)', width=1.2, dash='dot'),
        layer='below',
    )
    fig.add_annotation(
        x=now_dt,
        y=1.015,
        xref='x',
        yref='paper',
        text=f'{now_label} {now_dt.strftime("%m-%d %H:%M")}',
        showarrow=False,
        font=dict(color='#475569', size=11, family=FONT_FAMILY),
        bgcolor='rgba(255, 255, 255, 0.92)',
        bordercolor='rgba(17, 24, 39, 0.1)',
        borderwidth=1,
        borderpad=3,
        yanchor='bottom',
    )

    # ===== 轻水印 =====
    fig.add_annotation(
        x=1,
        y=-0.08,
        xref='paper',
        yref='paper',
        text='mycx_1000 · Skeleton + KF',
        showarrow=False,
        font=dict(color='#9CA3AF', size=10, family=FONT_FAMILY),
        xanchor='right',
        yanchor='top',
    )

    # ===== Layout =====
    fig.update_yaxes(
        rangemode='tozero',
        gridcolor=GRID_COLOR,
        zerolinecolor='rgba(17, 24, 39, 0.12)',
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        title_text='',
        row=1,
        col=1,
    )
    fig.update_yaxes(
        rangemode='tozero',
        gridcolor=GRID_COLOR,
        zerolinecolor='rgba(17, 24, 39, 0.12)',
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        title_text='',
        row=2,
        col=1,
    )
    fig.update_xaxes(
        rangeslider_visible=False,
        hoverformat='%m-%d %H:%M',
        tickformat='%m-%d\n%H:%M',
        nticks=7,
        showgrid=False,
        linecolor='rgba(17, 24, 39, 0.1)',
        tickfont=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        showspikes=True,
        spikemode='across',
        spikesnap='cursor',
        spikecolor='rgba(100, 116, 139, 0.35)',
        spikethickness=1,
    )
    fig.update_xaxes(
        title_text='北京时间 (UTC+8)',
        title_font=dict(size=11, color=AXIS_COLOR, family=FONT_FAMILY),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=640,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified',
        hoverlabel=dict(
            bgcolor='rgba(255, 255, 255, 0.96)',
            bordercolor='rgba(17, 24, 39, 0.14)',
            font=dict(size=12, color=INK_COLOR, family=FONT_FAMILY),
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.085,
            xanchor='right',
            x=1.0,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=12, color=INK_COLOR, family=FONT_FAMILY),
            groupclick='togglegroup',
            itemdoubleclick='toggleothers',
        ),
        margin=dict(l=46, r=76, t=48, b=52),
        font=dict(family=FONT_FAMILY, color=INK_COLOR, size=12),
    )

    return fig
