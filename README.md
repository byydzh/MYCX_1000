<div align="center">

# mycx_1000

**BanG Dream! 国服活动档线实时预测工具**

实时预测 T500 / T1500 / T2000（及历史参照 T1000）收官终分、累计走势、涨分速度与关键时间节点

<p align="center">
  <a href="https://mycx1000.streamlit.app"><img src="https://img.shields.io/badge/Online-mycx1000.streamlit.app-2563EB?style=flat-square&logo=streamlit&logoColor=white" alt="Online App" height="20" /></a>
  <a href="#-快速开始"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" height="20" /></a>
  <a href="https://streamlit.io"><img src="https://img.shields.io/badge/Streamlit-1.51-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" height="20" /></a>
  <a href="#运行时与权重缓存"><img src="https://img.shields.io/badge/Inference-ONNX%20CPU-0F766E?style=flat-square" alt="ONNX Runtime" height="20" /></a>
</p>

[**在线体验**](https://mycx1000.streamlit.app) · [**核心特性**](#-核心特性) · [**快速开始**](#-快速开始) · [**模型效果**](#-模型与评估表现) · [**配置说明**](#-数据源与配置) · [**目录结构**](#-目录结构)

<br/>

<img src="example/web_preview.png" alt="mycx_1000 实时预测界面预览" width="960" />

</div>

---

## ✨ 核心特性

- **双模型按需切换**：默认首页使用 **开场速度校准 + 小时 Chronos-2** 预测国服三大奖励档（T500 / T1500 / T2000）；顶部导航可切换至 **Skeleton + Kalman Filter** 参照页查看 T1000、调参或进行历史回放，未访问时不触发额外计算。
- **真实活动上下文**：自动读取国服当期活动名称、乐队、活动类型、属性标签、北京时间赛程与实时倒计时进度。
- **一目了然的档位卡片**：同步呈现各档预测收官终分、剩余需涨分数、当前实测进度，以及近 1 小时实测涨速与预计剩余均速。实测涨速以该档最新榜分为终点，按完整 60 分钟计算。一小时前的榜分按相邻两笔观测线性插值，观测不足一小时显示「—」。
- **互动双图 + 冲刺视角**：累计分与涨分速度共用北京时间轴（实线实测、虚线预测），轻度标注收官 24 小时冲刺区；支持一键切换「全场 / 剩余赛程 / 收官 24 小时」、点击图例开关档位、双击单看、框选缩放与高清 PNG 导出。
- **关键节点预估**：按当前预测曲线自动插值输出今晚/明晚 22:00、收官前 24h / 6h / 1h 等常用节点的预计分数与增量，方便安排清火与冲刺节奏。
- **纯 CPU 推理与共享缓存**：线上 Chronos-2 基于 ONNX Runtime 在 CPU 上运行，首页每 2 分钟自动刷新，同一批榜线观测的预测结果在访客间共享。

---

## 🖥️ 页面入口

| 页面 | 使用模型 | 支持档位 | 适用场景 |
|---|---|---|---|
| **实时预测**（默认首页） | 开场速度校准 + 小时 Chronos-2 | `T500` · `T1500` · `T2000` | 日常追踪当期活动终分、走势、涨速与关键节点 |
| **Skeleton 参照**（`/skeleton`） | Skeleton + Kalman Filter | `T500` · `T1000` · `T1500` · `T2000` | 查看 T1000、切换数据源与参数预设、历史活动截断回放与假设点推演 |

---

## 🚀 快速开始

### 环境要求

- Python `3.11+`（无需 GPU）

### 启动网页端

```powershell
# 1. 克隆仓库并进入目录
git clone https://github.com/byydzh/MYCX_1000.git
cd MYCX_1000

# 2. 创建虚拟环境并安装依赖（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 3. 启动 Streamlit 应用
python -m streamlit run app.py
```

<details>
<summary>macOS / Linux 启动命令</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

</details>

### 命令行运行（Skeleton CLI）

```powershell
python main_pipeline.py --api-source hhwx --tiers "500,1000,1500,2000"
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--event_id`, `-e` | 自动选择当前活动 | 指定目标活动 ID |
| `--tiers`, `-t` | `1000` | 逗号分隔的固定档位列表 |
| `--api-source` | `hhwx` | 数据源：`hhwx` 或 `bestdori` |
| `--debug_hours`, `-d` | 无 | 将目标档观测截断到开赛后指定时刻，例如 `-d 6` 只看开赛后头 6 小时的榜分 |

> [!NOTE]
> CLI 会计算全部请求档位，但绘图窗口仅展示第一个成功档位。

### 运行时与权重缓存

> [!TIP]
> 首次触发小时 Chronos-2 模型时，程序会自动从 Hugging Face 下载并校验固定版本的官方基础权重（约 **478 MB**，三档共用），默认缓存至 `.tmp/chronos-2/`。
> 若本机已有该文件，可通过环境变量 `CHRONOS_BASE_FILE` 直接指向同一份 `model.safetensors`，避免重复下载：
>
> ```powershell
> $env:CHRONOS_BASE_FILE = "D:\path\to\model.safetensors"
> python -m streamlit run app.py
> ```

---

## 📊 模型与评估表现

第 327–329 期共有 1,187 个榜线更新时刻，每个时刻分别回放三个奖励档，得到 3,561 个状态。加上三场各三档的 9 个开场状态，共 3,570 个。回放使用截至第 326 期训练的 Chronos 权重。线上默认组合已用截至第 329 期的数据续训。

下表比较四种方法都能预测的时段。每场每档先按预测持续时间计算终分平均绝对百分比误差（MAPE），再对三档、三场等权平均。[实验结果与复现](docs/chronos-cutoff.md)

| 模型 | 全程 MAPE | 开场 0–6h | 首日 | 中段 | 最后 1h | 当前状态 |
|---|---:|---:|---:|---:|---:|---|
| **开场速度校准 + 小时 Chronos-2** | **9.17%** | **14.76%** | **12.40%** | **9.66%** | 1.69% | 线上默认 |
| 独立半小时增速 Chronos-2 | 10.42% | 42.31% | 19.35% | 10.41% | 1.14% | 离线对照 |
| 原小时 Chronos-2 | 10.41% | 65.01% | 22.54% | 9.74% | 1.69% | 离线对照 |
| 同名次 Skeleton + KF | 19.39% | 53.11% | 26.29% | 20.76% | **1.07%** | 网页参照页 & CLI |

> 开场 0–6h 四模型共同覆盖率为 `34.7%`；开场组合从目标档首笔榜分起覆盖率提升至 `56.9%`（含新增时段整体误差 `19.80%`）。另有一条离线研究路线 **Pace / Cohort** 用于研究终局追分行为，详见 [Pace 原理](BEHAVIOR_MODEL_THEORY.md) 与 [Cohort 实验报告](event_data/cohort_experiment_20260908/report.md)。

---

## ⚙️ 数据源与配置

| 入口 | 数据源路由 | 默认参数 / 权重 |
|---|---|---|
| **实时预测页** | 国服 HHWX（活动信息、奖励表、T10 与 T500/T1500/T2000） | [chronos_web/assets/manifest.json](chronos_web/assets/manifest.json) |
| **Skeleton 参照页** | 默认 HHWX，异常时自动回退 Bestdori 并明示；直选 Bestdori 时不回退 | [`learned_notebook.json`](configs/models/skeleton_kf/learned_notebook.json) |
| **Skeleton CLI** | 严格按 `--api-source` 指定来源读取 | [`config.py`](config.py) 中的 `DEFAULT_CONFIG` |

- Skeleton 参照页可在页面内切换 [`default.json`](configs/models/skeleton_kf/default.json) 与 `learned_notebook.json`，或展开参数面板临时微调（仅影响当前会话，不回写 JSON）。
- 预设目录位于 `configs/models/skeleton_kf/`，模型注册表位于 [`configs/models.json`](configs/models.json)。
- Skeleton 的 **历史回放与假设性干预（Debug）** 支持指定历史 Event ID、相对小时或 UTC+8 冻结时间以及未来假设点，口径见 [开发说明 · 历史回放](docs/development.md#历史回放)。

---

## ⚠️ 预测边界与注意事项

- **开场冷启动过渡**：Chronos 组合在目标档出现首笔有效榜分后即开始预测；观测不足 1 小时时，虚线按开场速度校准模型的平均涨速延伸，积累满 1 小时后逐步过渡至小时 Chronos-2。当前线上权重训练截至第 329 期活动。
- **奖励档结构校验**：若某期活动奖励档位分布与模型训练期不一致，实时预测页会显式报错提示，届时可切换顶部「Skeleton 参照」查看。
- **Skeleton 独立建模**：各档分别匹配同类型同档历史活动并依赖有效 T10 速度尺度；单档历史或数据不足时会显式报告失败，不伪造结果。
- **点预测性质**：当前输出为点预测，不含概率置信区间；昼夜节律、终局加速与速度上限属于模型假设。在线数据来自公共 API 且仅做短期缓存，严格复现需自行留存输入快照。

---

## 🗂️ 目录结构

```text
mycx_1000/
├── app.py                        # Streamlit 顶部导航入口（按需执行页面）
├── .streamlit/config.toml        # 浅色极简主题与前端展示配置
├── chronos_web/                  # 默认 Chronos 实时预测模块
│   ├── page.py                   # 实时预测页（活动头、档位卡片、关键节点表）
│   ├── chart.py                  # 累计分 / 涨速联动 Plotly 双图
│   ├── theme.py                  # 共享样式系统与活动元数据格式化
│   ├── inputs.py                 # 冻结输入特征与半小时 / 小时序列变换
│   ├── runtime.py                # HHWX 拉取、权重校验与 ONNX Runtime 推理
│   └── assets/                   # 导出的 ONNX 计算图、适配器与 manifest.json
├── skeleton.py                   # Skeleton 历史参照与 Debug 回放页
├── plotly_viz.py                 # Skeleton 网页交互双图
├── main_pipeline.py              # Skeleton CLI 入口
├── visualizer.py                 # CLI 静态绘图
├── data_source.py                # HHWX / Bestdori 请求、回退与短期缓存
├── domain_models.py              # 活动元数据、观测与预测结果领域对象
├── math_models.py                # 昼夜节律与骨架拟合数学模型
├── prediction_engine.py          # 局部重拟合、卡尔曼滤波与速度上限积分
├── config.py                     # Skeleton 基础默认配置与预设加载
├── configs/                      # 模型注册表与参数 preset JSON
├── tuner/                        # Skeleton 参数训练与离线快照评估
├── scripts/                      # 离线实验、回放、导出与报告脚本
├── docs/                         # 模型原理、Chronos 实验与开发文档
└── tests/                        # 单元测试
```

---

## 📚 相关文档

- **Chronos-2 离线实验与复现**：[docs/chronos-cutoff.md](docs/chronos-cutoff.md)
- **Skeleton + KF 模型方程与参数**：[docs/model.md](docs/model.md)
- **开发指南、训练入口与回放口径**：[docs/development.md](docs/development.md)
- **行为模型离线研究**：[BEHAVIOR_MODEL_THEORY.md](BEHAVIOR_MODEL_THEORY.md) · [EXPERIMENT_20260908.md](EXPERIMENT_20260908.md)

---

## 🙏 数据与模型致谢

- 国服实时活动元数据与榜线数据由 **HHWX** 与 **Bestdori** 公共 API 提供。
- 小时级时间序列基础权重来自 [Amazon Chronos-2](https://huggingface.co/amazon/chronos-2)。
