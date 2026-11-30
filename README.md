# mycx_1000

预测 BanG Dream! 国服活动结束时的档线分数，提供累计分和速度曲线。

**在线使用：[mycx1000.streamlit.app](https://mycx1000.streamlit.app)**

首页用**开场速度校准＋小时 Chronos-2** 预测 T500、T1500、T2000 的收官分数。侧栏的 **Skeleton 历史参照** 可查看这三档和 T1000，进入该页时才计算。

首页的累计分和涨速图共用北京时间轴。实线画已公布的榜分，虚线从各档最近观测延伸到收官。点图例可开关档位，双击可单独查看；框选可放大冲刺时段。

## 本地运行

在仓库根目录执行。以下为 Windows PowerShell 命令：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

首页打开后每两分钟检查榜线，也可点击“刷新榜线”。相同观测在访客间共享预测结果。首次需要小时模型时，服务器下载并校验固定版本的官方权重（约 478 MB），保存在项目的 `.tmp/chronos-2/`。已有权重可通过环境变量 `CHRONOS_BASE_FILE` 指向同一份 `model.safetensors`。推理使用 CPU。

Skeleton 页提供档位、参数预设、历史调试和手动重算。

命令行运行：

```powershell
python main_pipeline.py --api-source hhwx --tiers "500,1000,1500,2000"
```

| 参数 | 用途 |
|---|---|
| `--event_id`, `-e` | 指定活动；省略时选择当前活动 |
| `--tiers`, `-t` | 逗号分隔的固定档位，默认 `1000` |
| `--api-source` | `hhwx`（默认）或 `bestdori` |
| `--debug_hours`, `-d` | 只保留目标档前若干小时的数据，用于调试 |

CLI 计算全部请求档位，绘图仅显示第一个成功档位。

## 数据与配置

Chronos 首页读取国服 HHWX 的当前奖励表、T10 和三个奖励档的真实榜线。Skeleton 页默认读取 HHWX，数据不可用时转向 Bestdori，并显示实际来源；选择 Bestdori
时只读取该来源。CLI 按 `--api-source` 指定来源读取。

| 入口 | 默认参数 |
|---|---|
| Chronos 首页 | [已训练权重与模型版本](chronos_web/assets/manifest.json) |
| Skeleton 页 | [`learned_notebook.json`](configs/models/skeleton_kf/learned_notebook.json) |
| CLI | [`config.py`](config.py) 中的 `DEFAULT_CONFIG` |

Skeleton 页可切换到 [`default.json`](configs/models/skeleton_kf/default.json)。
预设文件位于 `configs/models/skeleton_kf/`，模型注册表位于
[`configs/models.json`](configs/models.json)。

Skeleton 的 Debug 模式可指定历史活动、冻结时间和未来假设点。回放操作与数据口径见
[开发说明](docs/development.md#历史回放)。

## 预测边界

- Chronos 从目标档第一笔有效榜分开始预测。目标档积累一小时观测后，小时模型逐渐接手；当前版本使用截至 329 场的训练数据。
- Skeleton 各档独立建模，需要有效 T10 速度尺度和至少一个可拟合的同档历史活动；
  单档数据不足会报告失败。
- 输出是点预测，没有概率预测区间；昼夜节律、终局追分和速度上限属于模型假设。
- 数据来自公共 API，在线仅有短期进程缓存；严格复现需要保存输入数据。

模型方程、参数与数据处理见 [Skeleton 模型说明](docs/model.md)。

## 开发与实验

| 代码 | 职责 |
|---|---|
| `app.py` / `chronos_web/` / `skeleton.py` | 网页导航、默认 Chronos 组合及可选 Skeleton 页面 |
| `main_pipeline.py` | Skeleton CLI |
| `data_source.py` / `domain_models.py` | 数据读取与活动数据对象 |
| `math_models.py` / `prediction_engine.py` | 节律、骨架拟合与预测 |
| `plotly_viz.py` / `visualizer.py` | 网页 / CLI 绘图 |
| `tuner/` | 参数训练与离线评估 |
| `behavior_*.py` / `tier_surface.py` / `scripts/` | 离线行为模型、多档数据与实验工具 |
| `tests/` | 按模块组织的测试 |

训练命令、测试入口和现有代码边界见 [开发说明](docs/development.md)。
行为模型仍处于实验阶段，未接入网页；数学定义见
[Pace v1](BEHAVIOR_MODEL_THEORY.md)，后续方案见
[Cohort 实验](EXPERIMENT_20260908.md)及[结果报告](event_data/cohort_experiment_20260908/report.md)。
