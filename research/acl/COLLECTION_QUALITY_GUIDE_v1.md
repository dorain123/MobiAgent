# AutoSearch 自由探索采集前检查（开发版）

目标是在没有外部任务指令时，收集能从当时画面解释、能从后续状态核验的动作。旧版通用 Explorer 优先导航栏，AndroidWorld profile 优先应用内功能。基线 24 条去重定位候选中 23 条命中导航词表。这个分布值得检查，单凭它无法确定原因或判断标签对错。

## 采集前

1. 隔离开发环境，只操作本地合成内容。隐藏任务、参数和 oracle 结果留在评估端，禁止用于生成、补写意图或挑选示例。检查实际模型请求，确认未透传整个 manifest。
2. 冻结开发实例、起始状态、模型版本、解码设置、提示词、profile、动作协议和预算。记录哈希，分开保存预热、失败与正式尝试。基线 `--prepare` 使用固定实例和种子，换输出目录不会得到独立新样本。
3. 检查渲染后的 Explorer 请求。先依据当前截图和历史选择可见、未尝试的功能，再考虑必要的入口跳转。已选标签无需重选。搜索入口、已聚焦输入框和结果行分步处理。Explorer 不接收完整 UI 树。提示词允许空候选，但四组共用的解析器对未检测到弹窗的空列表会按失败重试，消耗调用预算。报告各组实际重试数。

## 准备四组开发清单

按[运行指南](ANDROIDWORLD_PILOT_RUNBOOK.md)准备本机独立 Python 环境。在仓库根目录的 PowerShell 会话执行以下命令，只写仓库外的新清单，不启动设备或模型。清单包含评估端私有数据，不要提交或作为模型输入。

```powershell
$pilotPython = 'D:/cdl/aw_pilot_v1/env/python.exe'
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
$out = Join-Path 'D:/cdl/aw_pilot_v1' ("quality_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$base = @('-m', 'collect.run_androidworld_collection', '--prepare', '--seed-start', '20261231')
$guided = $base + @('--explorer-prompt', 'auto_explore/prompts/explorer_collection_quality_v1.md')
$examples = $guided + @('--collection-examples', 'auto_explore/profiles/examples/trajectory_quality_v1.md')
& $pilotPython @base --manifest "$out/C0.json"
if ($LASTEXITCODE) { throw 'C0 preparation failed' }
& $pilotPython @guided --manifest "$out/C1.json"
if ($LASTEXITCODE) { throw 'C1 preparation failed' }
& $pilotPython @examples --manifest "$out/C2.json"
if ($LASTEXITCODE) { throw 'C2 preparation failed' }
& $pilotPython @examples --ui-rules --manifest "$out/C3.json"
if ($LASTEXITCODE) { throw 'C3 preparation failed' }
```

| 组别 | 本组变化 | 清单检查 |
|---|---|---|
| C0 | 旧默认模板，四坐标 Decider，无 profile、独立 Grounder 或 UI 规则 | 版本 2，默认模板来自源码，另固定源码快照 |
| C1 | 只换[功能优先模板](../../auto_explore/prompts/explorer_collection_quality_v1.md) | 版本 6，含模板正文及 `explorer_prompt_sha256` |
| C2 | 在 C1 末尾追加[人工正反例](../../auto_explore/profiles/examples/trajectory_quality_v1.md) | 版本 6，另含 `collection_examples_sha256` |
| C3 | 在 C2 开启动作执行前 UI 规则 | 版本 7，`ui_rules` 与 `explorer_prompt_required` 均为真，两个哈希与 C2 相同 |

`--collection-examples` 依赖显式 `--explorer-prompt`。准备器按 UTF-8 读取并去掉首尾空白，先计算示例哈希，再转义示例中的花括号，连同固定说明追加到模板，最后计算完整模板哈希。无需改 profile。版本 6 缺模板会拒绝执行。版本 7 也可单独用 `--ui-rules` 搭配旧默认模板，此时 `explorer_prompt_required` 为假。若另测 profile，可在构造 `$guided` 前给 `$base` 追加 `@('--profile-dir', 'auto_explore/profiles/androidworld')`，四组保持一致，另列实验，C0 变为版本 3。这些开关只用于准备清单。

核对四份清单中的 `episodes`、预算、模型和坐标协议一致。每份含 **20 个槽位**。[开发矩阵](ANDROIDWORLD_QUALITY_EXPERIMENTS_v1.md) 的固定 6 例需另冻结相同子集，直接执行整份清单会运行全部 20 例。省略 `--seed-start` 与上例相同；各槽位种子为起始值加 1 至 20。新批次统一更换起始值仅改变参数生成种子，应用顺序不变。不会自动分块、排重或保证目标独立，尤其 Clock 仍是重复观测。

## 怎样验收一条记录

以动作前的候选及理由确定局部子目标。按 episode、动作内容和时序将轨迹与 `observed_actions/action_*/` 对齐，核对 `action.json`、`before.png`、`after.png` 和相应的元素文件。DFS 回退和重放可能增加物理动作，不能仅按步骤号配对。无法唯一对齐、画面空白或仍在过渡时保留原始记录，标为待核。

| 验收层级 | 可接受的证据 | 证据不足时 |
|---|---|---|
| 点击定位 | 动作前截图能唯一识别描述的控件，实际点击命中该控件，复核遮挡和嵌套框 | 仅坐标合法或落在父框内，暂不入训 |
| 局部子目标 | 动作后可见预期变化，如编辑器显示刚输入的文字 | 只证明可见输入，持久保存另需证据 |
| 整段轨迹 | 每一步都有当时依据，终态支持事先提出的子目标 | 达到深度、SDK 返回或控制器追加的 `done/success` 均不能证明完成 |

单步可独立验收，整段失败也可保留有证据的步骤。当前定位导出只覆盖点击，输入需另审。保留 `semantic_completion=unverified` 和 `instruction_quality=not_human_validated` 原值，独立复核另存结论和证据引用。最终 oracle 单列为偶然达成率。

## 单独测量 few-shot 的影响

- 比较 C2 与 C1，检查模板差异仅为末尾说明及示例。C1 与 C0 比较模板改动，C3 与 C2 比较在已有示例下开启 UI 规则的增量，核查 `action.json` 中的 `ui_rule` 和拒绝记录。
- 在独立开发实例上配对重置，交替运行顺序。固定深度、宽度、调用、物理动作和时间上限。示例可跨多步，预算截断照实记录。保留零产出、拒绝和超时，检查是否照抄示例中屏幕不存在的控件或文本。
- 隐去组别，独立复核两组全部去重候选。主指标为每组通过复核的唯一功能内点击数除以计划尝试数，按 App 列出分子和分母。功能内点击直接操作内容或功能控件，排除纯切页。另报重复导航、无法判定数、子目标证据充分率（有证据的子目标数 / 事前记录的子目标数）、调用量和耗时。分母为零标为不可估计。
- C2 同时增加上下文长度，差异只能归于加入整段示例的总体影响。示例、本文及调试轨迹仅供开发，不能充当独立测试评分依据。最终评测另设隔离实例和预先冻结的独立标准。仅准备清单无法证明采集质量或训练收益。
