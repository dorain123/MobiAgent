# 用计时器数据训练定位模型

首轮完成，属于开发研究。运行前的[固定方案](ANDROIDWORLD_SMALL_TRANSFER_v1.md)保留原文。初始运行源码见 `f6fd971`。本次额外记录的两个训练种子是在查看种子 42 的结果后安排的稳健性检查，使用同一批数据和同一公开回归集，不作为新的独立测试。

## 自动产出随指令数的变化

| 累计时长指令 | 各组真实点击 | 模型组不同图文输入 | 脚本组不同图文输入 | 两组各自的控件组 |
|---:|---:|---:|---:|---:|
| 5 | 32 | 31 | 31 | 10 |
| 10 | 62 | 56 | 57 | 11 |
| 20 | 126 | 108 | 107 | 11 |

模型与脚本均完成 20/20 个新时间参数。两组执行生命周期合计分别为 706.13 和 665.84 秒，不含权重加载和校准。每个模型实例一次本地 3B 调用，无重试。两组并集 252 次动作中，70 次为已有输入的重复，余下 182 条对应 153 张动作前画面。只覆盖一个任务模板。约束控件和检查器已针对该应用编写，不能用新增参数的数量代替广泛任务迁移。

可一一配对且臂内去重的步骤共 101 对，固定取 64 对。两份训练清单共享 19 个输入 ID。保持目标和步骤对应时，15 对全图像素相同，去除上下各 10% 行后为 61 对，指令、点和控件框则 64 对全部相同。时间显示等画面差异会增加输入数。没有依据声称模型规划产生了更丰富的控件监督。

## 实际下游评测

Qwen2.5-VL-3B-Instruct 原生像素坐标。每臂只训练一个 epoch，共 16 次优化器更新。种子 42 两个适配器的逐步损失和保存张量均为有限数，均有非零更新。评测全部输出，无法解析计错。基座公开预测按相同解析器重新计分。人工逐步点击未参与实例执行，模板、校准、设备维护和结果检查都需要工程工作。

| 数据与指标 | 基座 | 模型加规则采集后训练 | 脚本采集后训练 |
|---|---:|---:|---:|
| Contacts 开发 | 8/10 | 9/10 | 9/10 |
| Markor 开发 | 6/8 | 7/8 | 8/8 |
| 两应用共 15 张图 | 14/18 | 16/18 | 17/18 |
| ScreenSpot-v2 mobile | 425/501 | 431/501 | 427/501 |
| mobile 命中率 | 84.83% | 86.03% | 85.23% |
| 相对基座修正 / 新错 | — | 17 / 11 | 13 / 11 |
| 无效输出 | 8 | 9 | 9 |
| 相对基座差值，百分点 | — | +1.20 | +0.40 |
| 配对 95% 区间，百分点 | — | [−0.80, +3.21] | [−1.41, +2.26] |

公开结果按 247 个解码截图簇进行 10,000 次配对重采样，固定样本和模型，种子 42。模型对脚本 5 条由错变对、1 条由对变错，差 +0.80 个百分点，区间 [−0.19, +1.80]。开发集两组相对基座的下界均为 0。小样本观察支持在这些条件下可以完成训练和迁移评测，无法证明稳定提升、方法优越性或质量非劣。

事后拆分的公开图标类按基座、模型、脚本分别为 152、158、155 / 211。文字类分别为 273、273、272 / 290。公开评测任务和应用已在此前研究中看过。旧 512 条中文训练和本次 64 条英文计时器训练在曝光量、应用、语言、采集器及做法上都有区别，不能根据两次实验把分数差归因于某一因素。

## 复跑

先按[任务实验说明](ANDROIDWORLD_TASK_TRIALS_v1.md)执行第 2 版和第 4 版。下面的 `$work` 目录下，v2 和 v4 分别存放各版的 design.json、calibration、transfer 等，另有第 2 版 local。真实记录均用新目录，严禁在公共仓库提交原始数据和权重。先用 pilot 环境生成样本，再用具备本地 CUDA 训练依赖的 Python 执行。

```powershell
$work = $env:AW_EXPERIMENT
$pilot = "$env:AW_PILOT/env/python.exe"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
$public = "$env:GROUNDING_ROOT/screenspot_mobile_full/test.json"
$base = "$env:GROUNDING_ROOT/base_native_screenspot/predictions.jsonl"
& $pilot -B -m collect.androidworld_verified_examples --source "$work/v2/design.json" "$work/v2/local" --source "$work/v2/design.json" "$work/v2/transfer" --output "$work/verified_dev"
& $pilot -B -m collect.androidworld_verified_examples --source "$work/v4/design.json" "$work/v4/transfer" --output "$work/verified_clock"
& $pilot -B -m collect.androidworld_paired_grounding --timer "$work/verified_clock" --local "$work/verified_dev" --manifest "$work/v4/design.json" --public $public --output "$work/pairs"
python -B -m research.acl.scripts.run_androidworld_small_transfer --root "$work/pairs" --public $public --baseline $base --model $env:QWEN3B --output "$work/run42"
```

配对程序按本轮 10 条 Contacts 和 8 条 Markor 设计，重新采集可能改变图像去重数量。任一预设检查不通过则停止，另行声明新实验的分母和版本。旧基座预测须和当前清单的 ID、图像、指令及框逐一一致。没有旧预测时，可先用 `collect.grounding_experiment evaluate` 的相同原生像素配置生成。旧数据及模型路径由运行者提供。

## 追加检查

种子 43 和 44 固定取上述两份训练清单，模型和脚本各一遍。只改训练随机种子，评测固定种子 42。保留每个结果，报告各种子分数和跨种子均值，不以最高分选模型。两次运行分别在原命令上增加 `--seed 43` 与 `--seed 44`，且更换输出目录。独立数据采集批次的变异仍未包含在内。

汇总命令同时读取基座生成时的 `summary.json` 和原始回答。它检查评测种子、权重版本记录、适配器路径、文字及画面摘要，逐项对照每条基座预测，允许重评分只改变解析点与命中标记。首次实验需指定 `--initial` 且仅提供种子 42。完整汇总要求且仅接受 42、43、44 各一次。原始训练文件夹和记录的适配器路径须保持一致。

```powershell
& $pilot -B -m research.acl.scripts.summarize_androidworld_small_transfer --root "$work/pairs" --public $public --baseline $base --runs "$work/run42" "$work/run43" "$work/run44" --output "$work/three_seeds.json"
```
