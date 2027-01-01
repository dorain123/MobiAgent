# 只读导航能否迁移到系统设置

## 任务和范围

在同一台英语 API 33 专用模拟器上，另选系统 Settings，以便在不改系统选项的情况下验证应用适配。此次复用了设备环境、教师服务、受限结构化输出和终态复核思路。Settings 采用单独的 ADB 与 XML 执行器，未使用 AndroidWorld 任务注册表或其评分器。它测试适配后的六个单步目标，不能作为新应用零样本泛化或正式 AndroidWorld 分数。

应用适配包括主页识别、栏目白名单、同名标题消歧、滚动条件、点击区域、页面特征和重置逻辑。代码见[控件与判据](../../collect/androidworld_settings.py)、[执行器](../../collect/run_androidworld_settings_trials.py)及[离线复核](scripts/audit_androidworld_settings.py)。人工编写这些规则的工时未记录。此次仅导出结构化操作与界面树，没有生成供定位训练使用的新截图。

两种方法收到同一句英语指令，直接点名应用内栏目，并要求不改动设置。脚本按预定义目标表查找。模型从可见名称列表中抽取一个栏目，限一个 JSON 字段、一次请求、温度 0。错选可见栏目时按模型原答案执行和计分，不用已知答案改写。不安全或无法定位的选择提前停止。两组交替先后，采用相同的实时定位、前台检查和结果复核。

每次从设置主页开始，遇到已知顶部布局最多执行一次统一滚动。点击前复查，排除含开关、被遮挡或重名的条目，点击标题中心。原目标在起点必须为阴性。点击后两次必须同时出现原目标标题和对应的两个页面标志，返回后目标为阴性且主页可再次定位原栏目。此判据只验证页面导航，未检查整个系统配置是否逐字节不变。

## 校准与失败记录

| 阶段 | 结果 | 诊断及处理 |
|---|---|---|
| 初次校准 | 0/6，点击 5 次 | 标题位于工具栏的无障碍描述；两页的标志词不同，Display 在首屏之外 |
| 滚动修订 | 首个 Apps 点击后停止 | 在采集首个后态时没有确认前台，缺少结果；之后仅对切换时的空焦点进行限次等待，若前台是其他应用立即中止 |
| 第二次完整校准 | 5/6 | Display 页的两次界面树都有标题与亮度，但没有 Adaptive brightness。改为两次都有的 Screen timeout，保持双标志要求 |
| 冻结后校准 | 6/6 | 一次统一准备滚动，六次点击，30 个替代页面检查没有误命中 |

四次均保留记录，前三次没有进入配对分数。工具栏标志在校准中调整，因此下面六个页面均已见过。没有为提高目标分数重复执行正式配对。

## 正式配对与逐项复核

| 目标 | 脚本 | 3B 模型 |
|---|---:|---:|
| Apps | 1/1 | 1/1 |
| Notifications | 1/1 | 1/1 |
| Battery | 1/1 | 1/1 |
| Storage | 1/1 | 1/1 |
| Sound & vibration | 1/1 | 1/1 |
| Display | 1/1 | 1/1 |
| 合计 | 6/6 | 6/6 |

配对阶段共 12 次点击，无额外准备滚动，均成功返回。Qwen2.5-VL-3B-Instruct BF16 的六次请求共输入 434 个 token，生成 62 个 token。核对每个问题、可选项、返回值、事前决策、坐标、文件摘要、前后态和返回状态。对每个实际结果再应用其余五个页面判据，60 次均未匹配。同一批画面的重复检查不能当成 60 次独立运行。结果支持定制后可复用，脚本在这个任务上已达到相同分数。

## 复跑

先按[环境说明](ANDROIDWORLD_PILOT_RUNBOOK.md)准备专用 API 33 设备。以下命令在项目根目录运行，使用空的输出目录。配对前按环境说明启动独立的本地 3B BF16 服务，并将请求保存到下述 `teacher` 目录。复核可以离线执行。

```powershell
$py = "$env:AW_PILOT/env/python.exe"
$out = "$env:AW_EXPERIMENT/settings_fresh"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
& $py -B -m collect.run_androidworld_settings_trials --sdk $env:ANDROID_SDK_ROOT --output "$out/calibration"
if ($LASTEXITCODE -ne 0) { throw "Calibration stopped" }
& $py -B -m research.acl.scripts.audit_androidworld_settings --episodes "$out/calibration"
if ($LASTEXITCODE -ne 0) { throw "Invalid calibration evidence" }
& $py -B -m collect.run_androidworld_settings_trials --sdk $env:ANDROID_SDK_ROOT --calibration "$out/calibration" --output "$out/episodes"
if ($LASTEXITCODE -ne 0) { throw "Paired trial stopped" }
& $py -B -m research.acl.scripts.audit_androidworld_settings --episodes "$out/episodes" --teacher "$out/teacher"
```
