# 开发说明

返回 [README](../README.md)。模型方程见 [Skeleton 模型说明](model.md)。

## 模块边界

`app.py` 使用 Streamlit 顶部导航（`position="top"`）按需执行页面，界面主题由 `.streamlit/config.toml` 与 `chronos_web/theme.py` 统一维护。首页 `chronos_web/page.py` 按活动及可见榜分缓存结果，CPU 推理共用一个 ONNX Runtime 会话。权重清单见 [manifest.json](../chronos_web/assets/manifest.json)。小时模型使用固定的官方 FP32 权重、旧 T1000 更新及对应奖励档更新；开场校准的权重按目标档已有观测小时数以 12 小时为时间常数衰减。

在训练工作区，`scripts/export_chronos_web.py` 从经过校验的训练产物导出计算图、校准头和各档权重。导出环境需要训练依赖和 ONNX 1.17。核对开场和切换时刻可运行 `python -m pytest tests/test_chronos_web.py`。

首页保留小时模型输出的每个预测涨速。用本次观测的组合权重，将每小时涨速与开场模型估计的剩余平均涨速混合，再从各档最后一笔实分逐段积分到收官。末段按实际剩余时长积分，卡片直接读取曲线终点。观测不足一小时的档位只显示开场均速推算，并在图上说明。

`skeleton.py` 和 `main_pipeline.py` 各自编排数据读取和预测，共用 `PredictionEngine`、
`SeasonalityHandler`、`CosineModeler` 和 `EventData`。目前两入口与
`tuner/offline_evaluator.py` 仍分别维护数据预处理，修改时需要核对三个调用方。
`scripts/evaluate_reward_tiers_318_319.py` 还复用了 CLI 的私有预处理方法。

`data_source.py` 管理 HHWX/Bestdori 请求、来源路由、短期进程缓存、历史选择与
T10 尺度。`plotly_viz.py` 和 `visualizer.py` 分别用于网页和 CLI 输出。

实验模型为 `behavior_pace_model.py`、`behavior_cohort_model.py`，先验构建位于
`behavior_pace_prior.py`；`tier_surface.py` 处理多档观测，`scripts/` 提供收集、
评估和报告入口。这些实验没有注册为线上模型。

## 参数训练

训练与 benchmark 会读取或准备历史数据，首次运行可能联网。明确指定候选输出，
保留现有线上 preset：

```powershell
python -m tuner.train --tier 1 --history-count 80 --use-formal-holdout-split --output configs/models/skeleton_kf/learned_candidate.json
python -m tuner.global_benchmark --prepare-cache --model-id skeleton_kf --preset-id learned_notebook
```

训练命令的 `--tier` 指参数搜索层级，当前仅支持 `1`；目标榜线仍为 T1000。
`tuner/offline_evaluator.py` 负责快照评估，`tuner/global_benchmark.py` 比较 preset。
新候选经评估后再决定是否使用；Skeleton 页默认 preset 由 `skeleton.py` 的
`DEFAULT_PRESET_BY_MODEL` 指定。新增 JSON 可供网页选择，但不会自动成为默认项。

## 历史回放

Skeleton 页 Debug 支持指定 Event ID、相对小时或 UTC+8 时间，以及未来假设点。
假设点用于 what-if 模拟，评估时应关闭。

回放按截止时间保留目标档观测。T10 用作整场速度归一化尺度，其玩家行为依据见
[模型说明](model.md#数据与速度尺度)。CLI 从全场 T10 数据计算尺度，
`tuner/offline_evaluator.py` 使用缓存尺度；网页实现还会按 Debug 时间截断 T10。
T10 截断属于网页 Debug 的数据读取方式。

生产历史搜索按活动 ID 过滤，评估时需另按真实起止时间核对历史样本。
复现实验应保留输入文件、所用尺度及历史样本。

## 行为模型实验

[Pace v1](../BEHAVIOR_MODEL_THEORY.md) 与 [Cohort 实验](../EXPERIMENT_20260908.md)
分别说明模型方程和训练边界。Cohort 的[冻结报告](../event_data/cohort_experiment_20260908/report.md)
包含候选选择、逐阶段结果和失败记录；其整体误差改善不足以支持替换线上模型。

从已提交结果重新生成报告：

```powershell
python scripts/report_behavior_cohorts.py
```

完整重跑还需要未入库的 `event_data/tier_surface_cache/192.json` 至 `319.json`、
`event_data/reward_tier_evaluation_284_319_36events_224cea9f.json`，以及已入库的
`configs/behavior_model/pace_prior_train192_283.json`。已有匹配数据时按顺序运行：

```powershell
python scripts/experiment_behavior_cohorts.py screen
python scripts/experiment_behavior_cohorts.py repair
python scripts/experiment_behavior_cohorts.py confirm
python scripts/experiment_behavior_cohorts.py replay
python scripts/report_behavior_cohorts.py
```

这些命令会覆盖对应实验产物。冻结结果的原始源码版本为 `bfd5259`，结果中的
`source_sha256` 对应生成时文件字节；后续代码修改不应改写旧结果的来源摘要。
新克隆可阅读冻结结果并重建报告，完整重跑需要上述本地输入。旧 Skeleton 对照
复用原评估结果，部分原始 T10 响应未保存，因此其从头复算仍有边界。

## 按全程回放对齐奖励线训练

2026-12-01 完成了开场稀疏输入、九种候选、后训练消融及近期逐点回放。327–329 的开场组合全程 MAPE 为 9.17%，原小时 Chronos 为 10.41%。复现命令、同时间覆盖范围和进行中活动的前瞻记录见[奖励线全程预测](chronos-cutoff.md)。

另外预先指定一项直接监督对照 `opening_shrink`。它与 `shrink` 共用输入、历史矩、初始化和每轮优化步数，但反向传播本身也采用 75% 全程时长和 25% 首日时长。两者分别在相同的早期活动上选轮，检验提高开场监督权重是否真的改善后来的活动。

2026-11-30 的追加实验沿用 HHWX 实绩和上轮冻结结果。开场输入优先比较两种可从首条目标档观测工作的设计：半小时累计均速序列接 Chronos 原生预测头，以及用 Chronos 的前缀表示和当时可见的榜线水平直接学习剩余得分。后者另与只用相同数值特征的模型对照。先在至少两个连续的历史时间块上比较全程、首日、中盘和收官，候选与轮数只按历史验证选择，再复核 327–329 和仍在进行的 330。不同覆盖范围分别报告共同可预测时长与新增可服务时段。330 的结果须在结算前留存；实绩揭晓前只能报告预测。

这些候选的训练损失仍以各场各档等权、场内按持续时间加权。选择轮数的指标为 75% 全程 MAPE 加 25% 首日 MAPE，同时单列中盘和收官误差。两段开发回放为 321–323 和 324–326，分别用更早的 318–320 和 321–323 选轮，再用当时所有更早的三奖线活动重训。旧的小时增量模型也按这两个边界重新训练；Skeleton 按当时已有的同类型、同名次窗口逐次推理。候选筛选使用这六场，327–329 在方案确定后用于近期复核。

同时检验半小时增速输入的归一化。对极短前缀，把样本均值和方差向训练场次同档首日增速的均值和方差收缩，和相同输入、相同监督、普通样本归一化的 Chronos 对照。另保留一个实际查看策略：在旧小时模型可用后，早段模型的权重按目标档已观测时长指数衰减。可选时间常数为 0、3、6、12、24、48、96 小时，以及始终采用新模型；缺少小时模型的开场单独计入覆盖。只在两个开发块的共同可预测时段全程误差均不高于小时模型的策略中，按上述全程/首日指标选取一个。纯 Transformer 单独选取和报告。开发阶段还用第一块做选择，原样应用到第二块，检查一次跨块转移。

原奖励线模型从每场开赛满 24 小时开始，每 24 小时取一次监督样本。逐次回放覆盖的起点更早，也包含白天、夜间和收官冲刺。全程训练沿用旧 T1000 初始化、分奖励档 LoRA、单档可见小时增量、剩余时长和第一桶结算终分。每次目标榜线更新，只要已积累至少一个完整小时的历史，就建立一条监督样本。该样本的损失是终分绝对百分比误差，权重为从该更新到下次更新（最后一次到活动结束）的时长除以本场本档可预测的总时长。每个活动每档的权重合计为 1，验证选轮也使用相同口径。

沿用原来的 12 场训练、3 场验证和 3 场测试。训练集有 14,744 个档位起点，其中 1,499 个在开赛 24 小时内；验证集有 4,252 个，其中 346 个在首日。每轮覆盖所有有效起点。每档沿用前次实验的每轮优化器更新次数，按相同输出 patch 数分小批计算梯度，累计后更新。仅用 324–326 选择轮数，然后从相同的旧 T1000 权重重新在 15 场上拟合。327–329 只参与比较，前次已查看过这三场的回放。

验证集各档选中的轮数为 T500 第 5 轮、T1500 第 2 轮、T2000 第 8 轮。同一批 3,534 个可比更新点上，三场全程 MAPE 分别从 14.03%、10.98%、14.17% 降至 13.07%、8.32%、9.82%。329 上旧 T1000 为 9.35%。下表按实际持续时长计分，再对场次、档位等权平均。

| 时段 | 每日起点续训 | 全程起点续训 | 同名次 Skeleton |
|---|---:|---:|---:|
| 开赛后 0–6 小时的可预测时段（共同覆盖 34.72%） | 63.90% | 65.01% | 53.11% |
| 开赛后 6–12 小时 | 34.37% | 22.93% | 16.34% |
| 开赛后 12–24 小时 | 21.99% | 14.66% | 26.93% |
| 满 24 小时至收官前 24 小时 | 11.76% | 9.74% | 20.76% |
| 距收官 24–6 小时 | 5.19% | 4.12% | 4.31% |
| 距收官 6–1 小时 | 5.37% | 2.71% | 2.94% |
| 最后 1 小时 | 1.53% | 1.69% | 1.07% |
| 全程（共同覆盖 97.94%） | 13.06% | 10.41% | 19.39% |

328 场 T1500 在开赛后 4 小时可见 4 条原始榜线记录，用现有预处理只能得到一个完整小时增量，约 54,753 分。单个增量的上下文标准差为零，Chronos 的逐序列归一化此时使用极小的尺度。按这个增量把最新榜线 138,034 分外推到收官，可复现两版续训模型的 8,364,679 分，结算实绩为 3,217,761 分。到开赛后 6 小时可见 3 个小时增量，新模型预测 3,963,735 分，每日起点模型预测 4,358,355 分。

在原 Chronos 训练环境执行 `python scripts/train_timeline_chronos2.py` 可重训三档，在 `output/chronos2_timeline_adapters/` 生成相对于旧 T1000 初始化的 LoRA 权重，再逐点推理。为查看四模型对照，在仓库环境执行以下命令后打开 `output/chronos2_timeline_327_329.html`。图中的“全程起点续训”和“每日起点续训”分别对应本次训练与原奖励线模型。[训练与选轮代码](../scripts/train_timeline_chronos2.py) · [选轮记录、数据指纹和逐次预测](../event_data/chronos2_aligned_327_329.json.gz)

```powershell
.\venv\Scripts\python.exe scripts/train_timeline_chronos2.py --viewer-only
```

## 逐次更新的全程回放

在 327、328、329 三场留出活动上，每次目标档或 T10 更新就用当时可见的数据重算预测，沿用下节已训练的权重、当时冻结的同名次历史窗口和结束后的第一桶实绩。首条记录之前显示无数据。相邻更新之间，Chronos 的输入和距收官的预测长度都由最后一条目标档记录决定，Skeleton 按网页普通模式使用最后可见观测点；此时用户打开页面会看到相同的模型输出。历史缓存保留了记录时间，缺少当时的接口到达日志和用户访问日志。

三场共 9 条奖励线时间轴，合计 3,561 个更新时刻（按场次和档位分别计数），其中 3,534 个时刻三个模型都能给出终分。每场每档先按预测持续的毫秒数计算终分绝对百分比误差，然后对三档、三场等权平均。共同覆盖率也按场、档等权计算。误差分母只包含三个模型均可用的时长。Skeleton 首次预测在计划开赛后约 2 小时 45 分至 3 小时 15 分，Chronos 在约 3 小时 45 分至 4 小时 15 分。每场每档的所有预测共享同一个结算实绩。

| 查看时段 | 共同覆盖 | 奖励线续训 | 旧 T1000 | Skeleton |
|---|---:|---:|---:|---:|
| 开赛 0–6 小时 | 34.72% | 63.90% | 65.61% | 53.11% |
| 开赛 6–12 小时 | 100% | 34.37% | 41.34% | 16.34% |
| 开赛 12–24 小时 | 100% | 21.99% | 23.42% | 26.93% |
| 开赛满 24 小时至收官前 24 小时 | 100% | 11.76% | 13.51% | 20.76% |
| 距收官 24–6 小时 | 100% | 5.19% | 5.31% | 4.31% |
| 距收官 6–1 小时 | 100% | 5.37% | 4.64% | 2.94% |
| 最后 1 小时 | 100% | 1.53% | 1.45% | 1.07% |
| 全程 | 97.94% | 13.06% | 14.69% | 19.39% |

按 UTC+8 划分，08:00–20:00 的奖励线续训、旧 T1000、Skeleton 误差为 12.55%、14.46%、21.83%，其余时段为 13.58%、14.91%、16.95%。三场分别以奖励线续训（327，14.03%）、Skeleton（328，9.14%）、旧 T1000（329，9.35%）的全程误差最低。两套 Chronos 在下节原有的 69 个每日查看时刻逐分复现原预测；Skeleton 按普通网页模式重算，原脚本用调试查看时刻设置对比窗口，虽有单点差异，两者在这 69 点的 MAPE 均四舍五入为 23.34%。按日监督的训练集没有开赛首日的预测起点。

要查看某一时刻，把下列命令生成的 `output/chronos2_timeline_327_329.html` 在浏览器打开。可选择活动、档位、UTC+8 日期和时间，查看当时的三套终分预测、目标档最近观测、结算实绩和有符号误差。绘图仅需仓库环境和[已冻结的逐次预测](../event_data/chronos2_timeline_327_329.json.gz)。

```powershell
.\venv\Scripts\python.exe scripts/report_chronos2_timeline.py --viewer-only
```

重新推理时，在仓库环境运行 `scripts/replay_chronos2_timeline.py skeleton`，在 Chronos 训练环境运行 `scripts/replay_chronos2_timeline.py chronos`，然后在仓库环境运行 `scripts/report_chronos2_timeline.py`。两条推理命令使用下节的原始缓存及其指纹；评分阶段才读取结束后第一桶实绩。[逐次推理](../scripts/replay_chronos2_timeline.py) · [时段积分与绘图](../scripts/report_chronos2_timeline.py)

## 改版奖励线续训与最近三场回放

截至 2026-11-28，国服最近三场已结算活动为 327（11-03）、328（11-11）、329（11-22）。330 正在进行。三场均按开赛后每 24 小时回放 T500、T1500、T2000，三个模型都完成了全部 69 个预测点。历史输入按记录时间截断，终分沿用结束后第一条 HHWX 记录。近期缓存来自赛后采集，无法验证每条观测在当时的实际发布时间。九条奖励线中，第一条赛后记录与稍后的 `isFinal` 记录相差最多 6,602 分。[HHWX 活动索引](https://hhwx.org/api/bandori/master/events) · [冻结预测与训练记录](../event_data/chronos2_reward_327_329.json)

从旧 T1000 LoRA 权重出发，分别为高阶语音贴纸（T500）、普通语音贴纸（T1500）、徽章（T2000）训练一个适配器。两阶段使用同一套小时增量输入和终分损失。按真实时间，311、310、314–323 共 12 场用于训练，324–326 共 3 场用于选轮次，每档有 95 个训练点和 28 个验证点。三档分别选中第 2、4、6 轮；随后各自从同一旧模型重新开始，用全部 15 场、每档 123 个预测点按选定轮次拟合。测试期间固定三份权重。

Skeleton 通过网页使用的 `find_similar_events` 和 `learned_notebook` 参数按活动类型、同名次选过去最多 5 场，历史关闭时间早于目标开赛时间。测试时仅给目标档和 T10 当时可见的数据。以 329 为例，T500 的窗口为 325、317、311、306、299，T1500 的窗口为 325、317、311。首次采集 329 的 T500 窗口只取到前四场，复取补齐了 299；Skeleton 的三场平均 MAPE 由 23.95% 降到 23.34%。冻结文件记录实际选入的历史及输入，部分历史 T10 通过网页已有的 Bestdori 路径取得。按奖励类别换历史是另一个离线实验。

| 终分 MAPE | 旧 T1000 模型 | 分奖励线续训 | 线上同名次 Skeleton |
|---|---:|---:|---:|
| 327 | 23.86% | 11.82% | 35.47% |
| 328 | 12.00% | 5.91% | 10.82% |
| 329 | 4.98% | 11.26% | 23.74% |
| 三场等权 | 13.61% | 9.66% | 23.34% |
| T500 | 10.21% | 8.65% | 20.99% |
| T1500 | 11.50% | 10.57% | 30.62% |
| T2000 | 19.12% | 9.76% | 18.43% |

三场平均绝对误差分别为 53.85 万、46.68 万、114.00 万分。分线续训对 T2000 的平均改善最大，但在 329 的 T2000 上误差从旧模型的 4.61% 增至 17.28%。按活动实际进度三等分，续训版与 Skeleton 的早段 MAPE 分别为 12.08% 和 40.57%，中段为 11.06% 和 27.09%，末段为 6.09% 和 5.89%。同一场活动内的多次预测共享一个终分，独立活动数为三。

**复跑。** 本机三个适配器位于 `output/chronos2_reward_adapters/`。推理需先将旧 T1000 适配器合入固定版本的官方基础权重，再加载对应奖励线适配器；训练脚本中的 `load_reward_model` 封装了这两步。以下命令在仓库根目录执行，依赖上次保存的旧 T1000 权重和本地活动缓存。缺少新缓存时先运行第一条；Skeleton 命令访问网络并记录新的线上历史窗口，权重训练与终分评估读取本地数据。[训练与推理脚本](../scripts/train_recent_chronos2.py) · [线上基线回放脚本](../scripts/replay_recent_skeleton.py)

```powershell
.\venv\Scripts\python.exe scripts/collect_tier_surface_cache.py --min-event-id 320 --max-event-id 329 --tiers 10 500 1500 2000 --api-source hhwx --server 3
.\venv\Scripts\python.exe scripts/replay_recent_skeleton.py
$env:PATH = 'D:\Software\anaconda3\Library\bin;D:\Software\anaconda3\DLLs;' + $env:PATH
.\.tmp\chronos-ft-env\Scripts\python.exe scripts/train_recent_chronos2.py
```

仅使用已训练权重重评，可在最后一条命令加 `--replay-from event_data/chronos2_reward_327_329.json`。默认结果写入 `output/chronos2_reward_327_329.json`。

## Chronos-2 零样本回放

本次选用 Amazon 的 1.2 亿参数时序 Transformer。2026-11-28 查询时，官方权重近月下载约 1,076 万次。它支持单序列、多变量及协变量预测。首轮只回答一个问题：比赛进行中，只观察目标档的得分速度，能否直接外推终分？[官方模型卡](https://huggingface.co/amazon/chronos-2) · [论文](https://arxiv.org/abs/2510.15821)

固定使用活动 311–316 的全部奖励档，每 24 小时预测一次。每次先截断 HHWX 记录，以最后一笔可见观测为锚点，向前按整小时对累计分做线性插值，再取相邻小时的增量。Chronos-2 独立预测每条序列，对每小时的预测中位数取非负值并累加到锚点分数，末尾不足一小时按时长折算。此次使用官方预训练权重，无本地训练或调参，输入仅含目标档增量，活动结束时间用于确定预测长度。

终分真值取结束后的第一条 HHWX 记录。Skeleton（同档历史，网页 `learned_notebook` 参数）、Cohort 和匀速外推均取自[原始回放](../event_data/cohort_experiment_20260908/replay.json)。脚本校验六场缓存摘要、预测时刻与终分真值；原基线从头复算的 T10 限制见上节。

| 同一批 82 个预测点 | 终分 MAPE | 平均绝对误差（万分） | 平均偏差 |
|---|---:|---:|---:|
| Skeleton + KF | 9.31% | 69.89 | −1.28% |
| Cohort | 14.75% | 126.85 | −12.88% |
| 按开赛以来均速外推 | 23.79% | 204.10 | −22.43% |
| Chronos-2 | 27.30% | 218.89 | −21.71% |

误差先在每场每档的预测时刻取平均，再在场内按档位、最后按活动等权平均。六场中 Skeleton 逐场 MAPE 均较低。中、后段的 60 个配对预测点，零样本 Chronos-2 全部低估。以活动 313 的 T1000 为例，第 192 小时它预测终分 482.69 万，Skeleton 预测 582.54 万，实际为 602.40 万。

Chronos-2 完成全部 115 个预测点，全样本 MAPE 为 28.12%。其中有 33 个 T1500 预测点的 Skeleton 缺少合规同档历史，未进入配对比较。六场为历史开发样本。逐点预测、失败原因、依赖版本、权重版本和输入摘要见[本次结果](../event_data/chronos2_pilot_311_316.json)。

本机已在独立实验环境准备好官方权重，可直接离线复跑：

```powershell
.\.tmp\chronos-env\Scripts\python.exe scripts/replay_chronos2.py --model-dir .tmp/chronos-2/29ec3766d36d6f73f0696f85560a422f50e8498c
```

其他机器需要 Python 3.11+ 的独立环境和本次使用的六个 `event_data/tier_surface_cache/{311..316}.json` 本地缓存。安装依赖后运行以下命令会下载固定版本的官方权重（约 478 MB）。默认在 CPU 推理，输出写入 `output/chronos2_pilot_311_316.json`。

```powershell
python -m pip install -r requirements.txt "chronos-forecasting==2.3.2" "transformers==4.57.2" "torch==2.9.0"
python scripts/replay_chronos2.py
```

## Chronos-2 监督微调

在相同的小时增量输入上，对 Chronos-2 的时间注意力和输出层训练 LoRA（秩 8，缩放系数 `lora_alpha=16`）。每个样本来自一场已结束活动的一个回放时刻，输入仅使用当时可见的目标档记录，标签取活动结束后第一条 HHWX 终分。训练时将逐小时预测中位数按剩余时长累加，用预测终分与真实终分的绝对百分比误差反向传播。该适配器用于终分点预测，其他分位数和小时曲线精度尚未评估。

活动 192–283 中有 55 场提供可用奖励档标签。34 场的奖励档列表为空，238、280 和 282 缺少终分记录。418 个训练样本都来自 T1000。284–292 的 9 场、67 个时刻用于按活动等权的终分 MAPE 选择轮次。训练标签的记录时间早于最早验证开赛时间，验证标签早于六场评估中最早开赛的 312（2025-11-10）。评估沿用 311–316，所以可以逐点比较权重更新前后；这六场的零样本成绩在本次训练之前已经公开。

在 RTX 4080 SUPER 上训练 8 轮，更新约 121 万个参数。独立验证集的 MAPE 从训练前 35.18% 降至第 7 轮的 11.86%，第 8 轮回升至 13.49%。下表使用第 7 轮适配器；每行都按同一组预测点和活动等权统计。

| 终分 MAPE | 预测点 | 零样本 | LoRA | 同名次历史 Skeleton |
|---|---:|---:|---:|---:|
| 三者可比，6 场 | 82 | 27.30% | 18.57% | 9.31% |
| T1000，2 场 | 16 | 36.40% | 7.62% | 9.06% |
| T500，4 场 | 33 | 25.69% | 23.31% | 9.50% |
| T2000，4 场 | 33 | 19.81% | 24.79% | 9.37% |
| T1500，4 场 | 33 | 26.43% | 11.02% | 缺同档历史 |

**按奖励看改版前后。** 55 场训练活动的 T1000 都是普通语音贴纸的最后获奖名次。评估中的 312、313 仍沿用旧制。311、314、315、316 将普通语音贴纸放到 T1500，T500 有更稀有的语音贴纸，T2000 有徽章。仓库按 HHWX 的具体奖励 ID 区分两类语音贴纸，类别名称为项目推断。玩家为保住贴纸而在末日冲线的动机可能同时体现在新 T1500 和 T500；每条线的得分记录可以度量冲刺强度，无法识别同一批玩家去了哪一档。[奖励分类与历史匹配代码](../scripts/evaluate_reward_tiers_318_319.py)

沿普通贴纸奖励线合并旧 T1000 与新 T1500，六场共 49 个预测点，零样本、LoRA、按奖励类别换线的 Skeleton 的活动等权 MAPE 分别为 **29.75%、9.89%、22.10%**。单看新 T1500，换线 Skeleton 有完整 33 个预测点，MAPE 为 **28.63%**。新 T500 在这四场均缺少满足历史筛选条件的同类贴纸线，表中的 9.50% 来自同名次 T500。上述分组复用同一批终分预测；Chronos-2 的输入只含目标档小时增量，没有奖励类别特征。[冻结的换线 Skeleton 预测](../event_data/cohort_experiment_20260908/replay.json) · [Chronos-2 预测](../event_data/chronos2_lora_311_316.json)

在两场 T1000 上，微调后的逐场误差均低于 Skeleton。活动 313 的第 192 小时，预测从 482.69 万修正到 596.54 万，实际为 602.40 万。跨档结果更不稳定：82 个配对点的平均偏差从低估 21.71% 变成高估 11.77%，早段 MAPE 从 32.71% 升到 34.75%，后段从 21.54% 降到 8.45%。Chronos-2 覆盖的全部 115 个预测点上，微调前后 MAPE 分别为 28.12% 和 15.68%。[训练记录及逐点结果](../event_data/chronos2_lora_311_316.json)

本机使用以下命令重新训练，保存验证 MAPE 最低的已训练适配器，再从磁盘加载并回放。默认结果位于 `output/chronos2_lora_311_316.json`，可复用权重位于 `output/chronos2_lora_adapter/`。新环境需要在 Chronos-2 依赖之外安装 `peft==0.18.0`，并备齐固定版本的基础权重及上述训练、验证、评估活动缓存。[训练脚本](../scripts/finetune_chronos2.py)

```powershell
$env:PATH = 'D:\Software\anaconda3\Library\bin;D:\Software\anaconda3\DLLs;' + $env:PATH
.\.tmp\chronos-ft-env\Scripts\python.exe scripts/finetune_chronos2.py
```

## 测试

先安装开发所需的 pytest：`python -m pip install pytest`。
只选择与本次改动相关的文件，例如：

| 修改范围 | 测试文件（位于 `tests/`） |
|---|---|
| 数据源与路由 | `test_api_sources.py`, `test_baseline_fallback.py` |
| Skeleton 数学 | `test_duration_alignment.py`, `test_refit_guardrails.py` |
| 配置 | `test_config_loading.py`, `test_backward_compat.py` |
| 离线评估 | `test_offline_evaluator.py`, `test_global_benchmark.py` |
| Cohort 模型与缓存 | `test_behavior_cohort_model.py` |

```powershell
python -m pytest tests/test_behavior_cohort_model.py -q
```
