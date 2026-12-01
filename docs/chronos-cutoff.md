# Chronos-2 奖励线全程预测

本实验给正在查看活动榜线的人预测 T500、T1500、T2000 的**收官终分**。一场活动有数百次榜线更新。查看两次更新之间的任意时刻，会读到最近一次可见数据对应的预测。回放页面使用北京时间，可拖动时间轴、输入日期时间，或跳到第一笔观测和收官前一小时。

**结果入口**　[交互回放](../output/chronos2_timeline_327_329.html) · [逐点预测与训练记录](../event_data/chronos2_cutoff_20261130/replay.json.gz) · [开发阶段选择](../event_data/chronos2_cutoff_20261130/selection.json) · [330 场前瞻预测](../event_data/chronos2_cutoff_20261130/forward_330.json) · [选定权重](../event_data/chronos2_cutoff_20261130/weights.zip)

## 最近三场的效果

组合在 321–323 选定，将开场速度校准模型的权重设为 `exp(-已观察小时数 / 12)`，余下权重给原小时 Chronos。原小时模型还没有足够观测时，开场模型承担全部权重。保持这个选择，324–326 的共同时间全程误差为 **8.34%**，原小时模型为 **9.44%**。用两个开发块一起选，结论相同。

下表是 327–329 的三个奖励档，共 3,570 个回放状态，其中 3,561 个是按档计的榜线更新时间，另有 9 个活动开场状态。327、328、329 各档分别有 413、317、460 个状态。每列只统计四种方法都能给出预测的时间。

| 终分 MAPE | 全程 | 开场 0–6 小时 | 首日 | 跨过首日和最后一天的中段 | 最后 1 小时 |
|---|---:|---:|---:|---:|---:|
| 开场速度校准 + 小时 Chronos | **9.17%** | **14.76%** | **12.40%** | **9.66%** | 1.69% |
| 独立半小时增速 Chronos | 10.42% | 42.31% | 19.35% | 10.41% | 1.14% |
| 原小时 Chronos | 10.41% | 65.01% | 22.54% | 9.74% | 1.69% |
| 同名次 Skeleton | 19.39% | 53.11% | 26.29% | 20.76% | **1.07%** |

头六小时的共同覆盖率只有 **34.7%**。新组合从目标档第一笔榜分起可以覆盖这六小时的 **56.9%**，把多覆盖的时间也算进去，误差为 **19.80%**。单看原小时模型尚无输出的那段，误差为 **27.40%**。全程共同时间上，组合在 9 条线中有 8 条优于原小时模型，329 的 T2000 从 11.77% 升到 11.97%。

在多覆盖的那段，独立 Chronos 的误差为 48.21%，开场前只按过去五场速度估分为 35.25%。两三笔实时数据已经让组合优于这个历史参照，独立 Chronos 在这段仍有明显偏差。全程预测落在实绩 ±10% 内的时间，组合占 62.68%，原小时模型占 60.10%，独立 Chronos 占 57.78%。

若把预测终分直接当作冲榜目标，还要看低估。组合低估超过 10% 的时间占 19.86%，原小时模型为 18.74%，Skeleton 为 13.16%。相应的高估超过 10% 时间占比分别为 17.46%、21.16% 和 43.72%。组合的平均误差较低，主要减少了过度高估；点预测仍有偏低的时段。

按北京时间拆开，08:00–20:00 组合的共同时间误差为 9.21%，原小时模型为 10.85%；20:00–次日 08:00 分别为 9.13% 和 9.96%。这里按查看时刻的持续时间加权；没有实际访问日志，无法据此推算玩家最常在哪个时段查看。

| 三场等权的全程 MAPE | T500 高级贴纸 | T1500 普通贴纸 | T2000 徽章 |
|---|---:|---:|---:|
| 开场速度校准 + 小时 Chronos | **9.65%** | 9.77% | **8.10%** |
| 独立半小时增速 Chronos | 13.06% | **9.62%** | 8.58% |
| 原小时 Chronos | 10.46% | 11.16% | 9.59% |
| 同名次 Skeleton | 18.97% | 24.89% | 14.32% |

T1500 的表现随时间变化尤其明显。组合的开场 6 小时误差是 11.99%，到最后 1 小时为 3.42%；同一档最后 1 小时，独立 Chronos 为 1.44%，Skeleton 为 1.18%。

328 场 T1500 实际终分为 **321.78 万**。开场 4 小时，原小时模型报 836.47 万，组合报 348.54 万，同名次 Skeleton 报 337.03 万。到 6 小时，三者分别更新到 396.37 万、307.66 万和 356.53 万。[查看这条线在开场 4 小时的预测](../output/chronos2_timeline_327_329.html#event=328&tier=1500&h=4)

## 开场训练如何对齐

旧的每日训练从第 24 小时起取样，逐次训练已经修复了这个采样错位。剩下的问题发生在很短的输入上。328 场 T1500 在开场 4 小时只有一项完整小时增量；改用真实前缀的半小时输入可以形成 4 项。固定到这个时刻后，物理删除后续所有档位的观测，再算输入，与整场回放截取出的特征和序列逐项一致。用现场预测入口读取这个截断前缀，组合重新报出 3,485,371 分，与网页回放一致。

独立 Transformer 使用半小时增速，把稀疏前缀的均值、方差向过去同一奖励档的首日统计量收缩，随后对收官误差反向传播。在相同输入、初始化和每轮优化步数下，再把 25% 的训练权重专门分给首日，两个开发块从第一笔起的首日误差反而从 28.29% 和 21.43% 升至 31.95% 和 27.04%。最终采用的开场组合和独立 Chronos 均按真实预测持续时间训练，早期能力在更晚活动上单独验证。

固定 327–329 的同一批半小时输入和收官真值，从第一笔可见观测起比较四种权重状态。官方零样本仅用本场前缀计算归一化统计量。中间两行换回原始或旧骨干，但保留与完成续训模型完全相同的本地尺度校准。关闭改版后 LoRA 后，全程误差从 10.68% 升回 22.72%，首日从 21.15% 升回 79.76%。末小时旧骨干略好。[逐点权重对照](../event_data/chronos2_cutoff_20261130/backbone_327.json.gz)

| 同一半小时输入 | 全程 MAPE | 开场 0–6 小时 | 首日 | 最后 1 小时 |
|---|---:|---:|---:|---:|
| 官方 Chronos-2，零样本 | 27.94% | 214.76% | 83.83% | 1.97% |
| 官方骨干 + 本地尺度校准 | 27.64% | 199.45% | 81.68% | 1.97% |
| 旧 T1000 骨干 + 同一尺度校准 | 22.72% | 173.91% | 79.76% | **1.03%** |
| 再用改版后真实活动续训 | **10.68%** | **44.65%** | **21.15%** | 1.14% |

将随机种子从 42 改为 137，保持时间划分和选轮规则，独立 Chronos 的最佳轮数从 8 变为 3。它在原小时模型也能预测的时段，全程误差从 10.42% 变为 10.86%，开场 6 小时从 42.31% 变为 49.52%。单独重训组合的开场模型，原小时模型固定，两次组合的全程误差为 9.17% 和 9.22%，开场 6 小时为 14.76% 和 15.83%。这是一次独立重训，不能据此估计所有随机种子的分布。[独立 Chronos 重训](../event_data/chronos2_cutoff_20261130/seed_137.json) · [组合重训](../event_data/chronos2_cutoff_20261130/policy_seed_137.json)

## 每场收官后立即更新

主回放在 327 开场前锁定模型，连续评估三场。另一次回放模拟逐场重训，328 只加入刚结算的 327，329 再加入刚结算的 328。固定同一模型、种子、学习率、训练轮数和 12 小时权重，评估使用完全相同的真实查看时刻。

| 活动 | 组合全程（固定 → 更新） | 组合开场 6 小时（固定 → 更新） | 小时 Chronos 全程（固定 → 更新） |
|---|---:|---:|---:|
| 328 | 6.44% → 7.32% | 15.45% → 13.66% | 8.32% → 8.91% |
| 329 | 9.58% → 10.54% | 17.14% → 12.92% | 9.82% → 11.06% |

在这两场，刚加入的活动改善了组合的头六小时预测，但中段误差增加，全程反而退步。这两场是事后模拟，330 的现场输入可继续对照训练截至 326 与 329 的版本。[328 逐点结果](../event_data/chronos2_cutoff_20261130/refresh_328.json.gz) · [329 逐点结果](../event_data/chronos2_cutoff_20261130/refresh_329.json.gz)

独立半小时 Chronos 在同样的两次更新中得到不同结果。固定 8 轮和种子 42，328 的全程误差从 10.29% 降到 **8.92%**，329 从 10.40% 降到 **9.53%**。其中 329 首日误差从 29.39% 升到 34.73%。可逐场复现为先运行 `replay_chronos_after_each_event.py --events 328 329`，再运行 `replay_chronos_sparse_refresh.py --events 328 329`，两者使用同一训练环境。[328 独立模型更新](../event_data/chronos2_cutoff_20261130/refresh_sparse_328.json.gz) · [329 独立模型更新](../event_data/chronos2_cutoff_20261130/refresh_sparse_329.json.gz)

## 旧 T1000 的迁移

以 28 场旧 T1000 普通语音贴纸榜线为历史，按活动类型比较 10%–90% 赛程的累计完成比例。在 16 场有足够同类型历史的改版后活动里，14 场的新 T1500 比 T500 更接近旧 T1000。看最后 24 小时的得分占比，也是 14/16 场更接近 T1500；最后 6 小时为 12/16，最后 1 小时为 6/16。另有两场同类型旧历史不足。[曲线、匹配场次和冲刺占比](../event_data/chronos2_cutoff_20261130/reward_shapes.json)

固定同一套已训练的历史进度模型，去掉旧 T1000 的**归一化进度**，同名次绝对速度、权重和当场观测都保持一致。在 321–323，保留旧曲线把 T1500 开场 6 小时误差从 83.04% 降到 58.00%，全程从 11.41% 降到 11.06%。在 324–326，保留旧曲线把开场误差从 65.03% 提到 67.94%，全程从 11.48% 提到 14.69%。旧奖励线在同类历史稀少时有帮助，这两组的结果支持按时期检验其作用。[321–323 逐点对照](../event_data/chronos2_cutoff_20261130/transfer_321.json.gz) · [324–326 逐点对照](../event_data/chronos2_cutoff_20261130/transfer_324.json.gz)

## 实验口径

- 开场后首次看到目标档正时间戳的榜分，即可形成样本。输入来自当时已出现的真实榜分。部分模型还接收 T10、其他奖励档、赛事类型或更早活动。尚无目标档观测的时间单独算作缺失。
- 各档的监督都是 HHWX 在官方结束时间之后的第一条榜分。训练一场活动之前使用的历史模板和全部训练标签，均须在该场开场前可用。开发块依真实日期排列，312、313 虽然编号较大，但举办于改版前。
- 用 318–320 选轮、回放 321–323，再用 321–323 选轮、回放 324–326。每次选轮后重新用当时全部历史训练。两个回放块用来定模型和组合，最后用 324–326 选轮、回放 327–329。后面三场曾用于前一次研究，330 场保留收官前实际发出的预测。
- 在共同可预测时段内，单场单档的每次误差乘以预测持续时间，然后按档、活动等权平均。另报从目标档首笔到收官的误差、原小时模型尚不能预测的时段和覆盖率。浏览者实际访问时间的分布未知。
- 开场前参照只用最近五场同名次、同奖励的终分平均速度中位数乘以本场时长，在整场保持同一数值。它用于判断头几笔观察是否已经比只看历史更有价值，不参与选型。
- 独立 Transformer 和使用场景分别选择。组合在目标档观测很少时使用开场模型，之后按观测时长逐步交给原小时增量 Chronos。开发时要求组合在两个活动块的全程共同时间上都不退步，再最小化 75% 全程加 25% 首日的误差。名单、每个候选的结果和系数见选择记录。
- 种子 42 用于全部候选的比较。独立 Transformer 的重复拟合按相同训练/验证划分使用种子 137，衡量改变初始化与批次顺序的影响，保留原来的模型选择。
- 同名次 Skeleton 保留网页默认的同类型、同名次历史窗口。旧 T1000 对新奖励档的研究只比较归一化得分进度与奖励的对应关系。活动榜线不能识别个人玩家的迁移。
- 来源按实际调用区分。训练、目标档回放、终分真值和 330 的现场榜分来自国服 HHWX。327–329 的 Skeleton 使用了 39 条历史档位输入，活动元数据和档位榜分均来自 HHWX，其中 6 条历史 T10 速度尺度采用网页已有的 Bestdori 回退。330 的 14 条所选历史输入中有 2 条使用此回退。当前场 T10 则按查看时刻截断。

## 复现

项目的普通 Python 环境即可打开冻结回放。HTML 内嵌图表库和数据，生成后可以离线使用。

```powershell
.\venv\Scripts\python.exe -B scripts/report_chronos_cutoff.py --viewer-only
```

训练使用固定的 Amazon Chronos-2 基础权重（修订 `29ec3766d36d6f73f0696f85560a422f50e8498c`）、旧 T1000 LoRA 和真实 HHWX 国服缓存。实测环境为 Python 3.12、`chronos-forecasting 2.3.2`、`torch 2.5.1+cu121`、`peft 0.18.0`、`transformers 4.57.2`。权重 ZIP 保存选中模型在 327 与 330 场之前的检查点、组合需要的小时适配器、旧 T1000 适配器和校验清单。归档内的相对路径与仓库一致。[官方基础权重](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c) · [权重初始化](development.md#chronos-2-监督微调)

```powershell
$env:PATH = 'D:\Software\anaconda3\Library\bin;D:\Software\anaconda3\DLLs;' + $env:PATH
$cutoffPython = '.\.tmp\chronos-ft-env\Scripts\python.exe'
.\venv\Scripts\python.exe -B scripts/replay_rolling_skeleton.py
& $cutoffPython -B scripts/replay_chronos2_rolling.py --blocks 321 324
foreach ($kind in 'native','readout') {
    & $cutoffPython -B scripts/fit_chronos_cutoff.py --kind $kind --blocks 321 324
}
& $cutoffPython -B scripts/fit_chronos_cutoff.py --kind scalar --blocks 321 324 --device cpu
foreach ($kind in 'scaled_scalar','history_scalar') {
    & $cutoffPython -B scripts/fit_chronos_cutoff_residual.py --kind $kind --blocks 321 324 --device cpu
}
foreach ($kind in 'shrink','half_delta') {
    & $cutoffPython -B scripts/fit_chronos_sparse.py --kind $kind --blocks 321 324
}
foreach ($kind in 'shape','opening_shrink') {
    & $cutoffPython -B scripts/fit_chronos_cutoff_history.py --kind $kind --blocks 321 324
}
.\venv\Scripts\python.exe -B scripts/select_chronos_cutoff.py --kinds native readout shrink half_delta shape opening_shrink scalar scaled_scalar history_scalar --transformers native readout shrink half_delta shape opening_shrink --output output/reproduced_cutoff_selection.json
```

选择记录按创建时刻冻结。独立重复选择时输出到新的文件，再核对模型、系数和输入摘要。将选中模型的同一训练命令改为 `--blocks 327` 即可重放最近三场。冻结文件内同时保存每个模型的具体轮次、训练数据指纹和预测时戳。

独立重训和权重对照可从下面的命令复算。第二种子汇总写入新文件，原有选型继续使用种子 42。

```powershell
& $cutoffPython -B scripts/audit_chronos_sparse_adaptation.py --device cpu
& $cutoffPython -B scripts/fit_chronos_sparse.py --kind shrink --blocks 327 --seed 137
& $cutoffPython -B scripts/fit_chronos_cutoff_residual.py --kind scaled_scalar --blocks 327 --seed 137 --device cpu
```

330 场的刷新版本使用 329 场在内的 18 场改版后历史，沿用此前选定轮次。已有选定权重时，可直接从新采集的 HHWX 数据给出一份离线预测。以下命令须在 330 场收官前运行；每次使用新的输出文件名，记录实际发出时刻。原始现场输入及同名次 Skeleton 的历史窗口已冻结在[前瞻输入包](../event_data/chronos2_cutoff_20261130/forward_inputs_330.zip)。

```powershell
.\venv\Scripts\python.exe -B scripts/collect_tier_surface_cache.py --api-source hhwx --server 3 --event-ids 330 --tiers 10 500 1500 2000 --cache-dir output/chronos2_forward_330/new_observation
& $cutoffPython -B scripts/forecast_chronos_cutoff.py --cache output/chronos2_forward_330/new_observation/330.json --method policy --fit-dir output/chronos2_cutoff/scaled_scalar/330/seed42 --hourly-fit output/chronos2_forward_330/hourly_adapters --output output/chronos2_forward_330/new_policy.json
```

## 330 场到期核分

前瞻记录保存数据截点、服务端榜分时戳、采集时首次看到数据的时刻、实际发出预测的时间及权重来源。活动结束于 **2026-12-02 22:59:59（北京时间）**。收官后重新采集，获得第一个赛后榜分即可核分，评分脚本会核对原预测的出具时间。

本次覆盖 11 月 30 日 22:05、23:03、23:53 和 12 月 1 日 00:51 四个现场截点，共 15 份预测，每份包含三档。最后一批的榜分更新于 00:45，实际观测为 T500 **679.07 万**、T1500 **331.32 万**、T2000 **270.70 万**，七份终分预测在 00:51:17–00:52:10 发出。此时已进入活动中后段，开场模型的组合权重低于 0.001%，与小时模型四舍五入到百位后相同。

| 12 月 1 日 00:51 截点，预计终分（万） | 训练截至 | T500 | T1500 | T2000 |
|---|---|---:|---:|---:|
| 开场校准组合 | 329 | 1,221.86 | 586.70 | 429.05 |
| 独立半小时 Chronos | 329 | 1,230.25 | 573.45 | 375.66 |
| 开场校准组合 | 326 | 1,221.44 | 598.84 | 426.85 |
| 独立半小时 Chronos | 326 | 1,252.25 | 551.76 | 384.39 |
| Skeleton | 同名次历史窗口 | 1,121.85 | 553.54 | 392.33 |

四个截点的每份原记录均在收官前封存，页面顶部可逐个切换。01:01:17 再查 HHWX，T10 和三个奖励档的最新榜分及时间戳仍与 00:45 那批相同。330 目前只有预测，终分误差须等 12 月 2 日活动结束后才能计算。[前瞻记录与输入摘要](../event_data/chronos2_cutoff_20261130/forward_330.json)

```powershell
.\venv\Scripts\python.exe -B scripts/collect_tier_surface_cache.py --api-source hhwx --server 3 --event-ids 330 --tiers 10 500 1500 2000 --cache-dir output/chronos2_forward_330/settlement
.\venv\Scripts\python.exe -B scripts/settle_chronos_forward.py score --cache-dir output/chronos2_forward_330/settlement --output output/chronos2_forward_330/settled.json
```
