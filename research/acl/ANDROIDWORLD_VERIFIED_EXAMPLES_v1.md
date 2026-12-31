# 已核验点击的本地定位样本

对 trial_002 的 local 和 transfer 重新执行 [trial_audit](../../collect/androidworld_trial_audit.py) 后，[导出器](../../collect/androidworld_verified_examples.py)产生 **57 条可供定位训练的不同输入，涉及 52 张动作前截图**。已重新解码全部 57 行并核对像素摘要、像素点与框的关系及来源索引。没有训练模型，没有独立人评或泛化结论。

| 范围 | 核验通过的点击次数 | 精确去重后输入 |
|---|---:|---:|
| 本地打开控件 | 24 | 22 |
| Clock 迁移 | 43 | 35 |
| 合计 | 67 | 57 |

36 次尝试中有 4 次未成功，排除其全部 7 次点击。成功记录还剔除 11 次准备点击，包括引导遮罩、起始页恢复和前置切页。校准仅作为迁移审计依赖。剩余 67 次都通过了额外的控件几何检查。相同截图像素和相同单步意图只保留一行，其中 8 次同点重复、2 次同框异点，异点保留首次实际点击。相同输入若目标框冲突则中止。

**任务与样本分开计数。** 按应用、意图、屏幕尺寸和目标框分为 23 个近似组。这会合并部分动态状态，也可能拆分位置移动的同类控件。按应用、任务类及目标文本有 18 个不同目标，仅覆盖 LocalOpen、ClockTimerEntry 和 ClockStopWatchRunning 三个模板。重复模式、不同数字、同一轨迹的多步及近似组均不能充当独立任务。全部限本地开发，不应随机按行切出评测集，也不能把同模板迁移成绩作为这些数据训练后的独立证据。

## 复现和追加

在仓库根目录用已配置的 pilot Python 执行。输出必须是新目录。再次导出时更换版本号；要追加通过相同审计的迁移批次，在同一命令再传一组 `--source 新清单 新批次/transfer`，保留原来的来源顺序，共同重算去重结果。

```powershell
$root = 'tmp/aw_methods_v1'
python -B -m unittest research.acl.tests.test_androidworld_verified_examples research.acl.tests.test_androidworld_trial_audit
python -B -m collect.androidworld_verified_examples `
  --source "$root/trials_v2.json" "$root/trial_002/local" `
  --source "$root/trials_v2.json" "$root/trial_002/transfer" `
  --output "$root/verified/v1"
```

## 输入和标签边界

- 依赖可信清单及原始证据。每个来源先核验绑定、校准、收据、动作与前后观测摘要。只取初态阴性、正常返回、终态阳性的执行。局部判据检查可见变化，Clock 依赖记录的任务 oracle，不能由终态推断每一个动作都必要。
- 意图来自观测前已绑定的单步决策。动作前目标必须可见、启用、可点击且未选中，标签唯一，点击处没有其他交互框重叠。仅复制动作前 RGB 像素并去除图片元数据。未做截图内容脱敏，目录和原始来源均须留在本机。
- `train.json` 中图片路径相对导出目录，读取时以该目录为工作目录。沿用 [make_inputs](../../collect/grounding_experiment.py) 的字段约定，模型输入仅为图片与 `instruction`；点坐标是监督答案，框用于核验，不能把整行序列化进提示词。训练行不含完整目标、历史、初始参数、后态、oracle 或执行方案。Clock 单步数字是该步待定位的控件名称。来源和近似组单存 `provenance.json`，计数及文件摘要存 `report.json`。
