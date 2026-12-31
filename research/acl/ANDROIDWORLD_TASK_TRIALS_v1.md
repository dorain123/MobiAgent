# 从探索记录到可复核的局部目标

这组开发实验把三个问题分开。历史轨迹能提出多少不同的操作目标？重置环境后，固定坐标与实时 UI 定位能否再次达到指定局部状态？接入新任务时，给模型和固定脚本相同的公开指令，最终 AndroidWorld 检查分别能通过几次？只有最后一项使用完整任务终态评分。三者均不进入独立下游测试集。

## 发现与预先约定

按 baseline、profile、point、native 的顺序读取四个旧开发批次，所有 38 个回合、158 个动作都进入分母。工具先核对 PNG 和元素摘要。137 次真实点击中，80 次落在唯一可点击且有已支持名称的控件上，其余 57 次保留为无匹配、歧义或未覆盖。设备日志含恢复和回放，不能据此还原原始探索意图。

从新出现的选中控件或编辑框数量增加提出局部目标，只保留预先支持的名称。按应用与目标去重得到 12 个提议，其中 9 个切换页面，3 个打开搜索或新建表单。每个提议保留首次动作来源和指纹。检查器要求目的页独有的控件组合，切换页另要求目标为选中态，编辑页另查可见编辑框。检查器、允许的名称和控件组合均依据这批开发画面编写。局部目标只要求打开页面，未要求输入或保存。

这 80 次历史提议全部符合开发页签名。80 次原画面配原画面、299 次同应用改用其他目标的诊断中，观察到的新目标命中均为 0。签名开发与检查使用了相同记录，提议与检查也共享 UI 信息。这是测试检查器行为的自检，不能当作 100% 语义正确或任务完成的证据。

## 重置后执行

| 实验 | 冻结范围 | 执行方可见信息 | 验收 |
|---|---|---|---|
| 局部目标 | 12 个目标 × 两种方法，逐对交换先后 | fixed 用首次历史坐标并在当前页做目标安全检查，live 只按名称解析当前可见控件 | 同一组局部签名，动作前未满足，动作后出现 |
| 独立校准 | 计时器 12 小时 34 分 56 秒，1 次 | 公开任务指令，固定脚本 | 初态 0、执行后 1、重置后 0，全部通过才能计分 |
| 新任务 | ClockTimerEntry 的 5 个参数实例 × 两种方法 | 同一句英文指令，script 解析时间，model 用一次本地 3B 规划按键，二者共用控件执行器 | 官方最终状态，禁止启动计时器 |
| 已知任务对照 | ClockStopWatchRunning 的一个固定目标 × 两种方法 | 同一句英文指令，同一按键接口 | 官方最终状态，另列两次重复 |

每次从头初始化并清理，120 秒内最多发起 8 次动作、1 次模型调用。时限在发起新请求或动作时检查，在途操作及清理可能超时。固定目标任务种子 430001–430005。计时器脚本和模型都知道按 HHMMSS 键入的规则，模型只做文本到按键序列的规划，接受允许范围内的错误数字，禁止重试与补正。不得从该试验推断端到端视觉代理性能。两组指令明确的 Clock 结果均与自由探索偶然命中分列。

局部重放中若目的页是默认页，两种方法均先用同一规则打开另一个页。Contacts 全屏提示层仅在签名吻合时按确定性规则关闭。准备动作计入预算。若固定坐标无法唯一落在目标上则放弃，不点击其他位置。每组分开列已计划、已尝试、实际观察到终态、命中、准备失败和无证据。缺失终态不能补为成功。两种重放共享发现池、预备步骤和相同分辨率，未比较任务发现成本或证明对改版稳健。

## 四轮实际结果

| 轮次 | 时钟任务所见指令 | 模型计时器通过 | 脚本计时器通过 | 模型方案被拒 | 模型秒表通过 |
|---|---|---:|---:|---:|---:|
| 1 | 原始按键说明 | 0/5 | 5/5 | 计时器 5，秒表 1 | 0/1 |
| 2 | 加两个演示 | 1/5 | 5/5 | 计时器 3 | 1/1 |
| 3 | 相同演示目标，提取时分秒后代码生成按键 | 5/5 | 5/5 | 0 | 1/1 |
| 4 | 沿用第三轮，另取 20 个新时间参数 | 20/20 | 20/20 | 0 | 不重复 |

前三轮的秒表脚本均为 1/1。四轮各自校准通过，所有 76 次有指令的执行均观察到最终评分。四轮共 38 条模型请求，按发生顺序重构的请求与日志一致，重放每个回答得到的计划或拒绝与记录相符。重复输入和同一教师模型使这些观察相关。前两轮直接输出逐键列表时，第二轮有一个格式正确但数字错误的计划。第三轮只让模型返回三个受限整数字段，再由代码展开按键。脚本和模型都限制在已知的标准指令语法，不能外推到自然语言改写。

第 4 轮各执行 126 次点击，模型用了 20 次请求，脚本不调用模型。两臂逐步观测和控件均核验通过。按训练输入去重后的并集为 182 条，涉及 153 张界面和 11 个控件组，见[小样本对照](ANDROIDWORLD_SMALL_TRANSFER_v1.md)。任务参数不同，操作类型仍然集中。

局部目标第一轮固定坐标确认 9/12，实时定位 7/12。8 次未确认都涉及 Contacts，其中固定坐标 1 次技术失败、2 次放弃，实时定位 3 次技术失败、2 次初态已不合要求。第二轮增加两次稳定观察及必要的起始页恢复，固定与实时各 12/12，连准备在内各 16、19 次点击。后两轮没有重复这一组。两种方案都能复现这些局部操作，未建立实时定位更优。

## 复现

先按照[设备运行说明](ANDROIDWORLD_PILOT_RUNBOOK.md)准备专用模拟器，核对工作区中 AndroidWorld 版本和真实校准报告。下例假设工作目录为项目根目录，环境变量 AW_PILOT、ANDROID_HOME、AW_SMOKE 分别指向包含历史记录的私有目录、SDK 和校准报告。原始画面与模型请求没有公开，重建完全相同的目标与首次坐标需要同一批发现记录。换新发现池时应另记版本和实际目标数。

```powershell
$pilot = $env:AW_PILOT
$py = "$pilot/env/python.exe"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
$out = 'tmp/task_trials_new'
New-Item -ItemType Directory -Path $out
& $py -B -m collect.androidworld_contracts --episodes "$pilot/pilot_004" "$pilot/pilot_profile_001" "$pilot/pilot_point_001" "$pilot/pilot_native_001" --output "$out/goals.json"
$inputs = @('--discovery', "$out/goals.json", '--manifest', "$out/design.json")
& $py -B -m collect.run_androidworld_task_trials --phase prepare --version 2 @inputs
$runtime = @('--sdk', $env:ANDROID_HOME, '--smoke-proof', $env:AW_SMOKE)
& $py -B -m collect.run_androidworld_task_trials --phase calibration @inputs @runtime --output "$out/calibration"
& $py -B -m collect.run_androidworld_task_trials --phase local @inputs @runtime --history-root $pilot --output "$out/local"
# Start the pinned local 3B BF16 teacher before transfer.
& $py -B -m collect.run_androidworld_task_trials --phase transfer @inputs @runtime --calibration "$out/calibration/records.json" --output "$out/transfer"
foreach ($phase in 'calibration','local','transfer') {
    & $py -B -m collect.androidworld_trial_audit --manifest "$out/design.json" --episodes "$out/$phase" --output "$out/audit_$phase.json"
}
```

在准备阶段用 `--version 1` 至 `--version 4` 选择设计，后续从清单读取，3 和 4 跳过 local。逐阶段保留失败，不重复使用输出目录。实际执行期间独占专用模拟器和本地 teacher。清单绑定源码字节。第一轮和第二轮的采集源码分别见提交 `86d7d04` 和 `28db001`，新版本在相同设计下须重新生成清单。审计 transfer 可另传 `--teacher "$out/teacher"` 复查该批专用服务的请求和回答。模型服务原始响应与单条试验未通过调用 ID 绑定。代码和输入的可信副本是复核前提。计时器终态截图在上游检查后另采一次，未保留判分瞬间的活动页。可以复核末屏元素与计划，不能完整重放上游检查。

## 独立的自由探索日志

后续新清单可在 prepare 时打开 `--record-frontiers`。它只为 AndroidWorld 记录首次过滤及页面变化后重新生成的候选序列、前缀与可识别控件。每个决策在执行前生成独立编号，并将文件摘要传到所有物理尝试。点击后输入可包含两次动作，没有动作的决策也保留。执行范围之外的恢复、弹窗不会继承上一决策。这项记录不更改已冻结的模型规模组和说明消融组，也不会回填旧日志。
