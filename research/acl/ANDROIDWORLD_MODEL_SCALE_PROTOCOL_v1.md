# AndroidWorld 模型容量与有效采集产出对照

在新采集前固定：沿用pilot_manifest_v2.json的全部20实例、顺序、任务参数、应用准备、自由探索模式、四坐标提示词、depth2/breadth2、240秒、16次调用及16次动作预算。不加入新profile或独立Grounder，不在此对照同时改变流程。原3B BF16结果是历史参照；新的主比较为同系列Qwen2.5-VL的3B NF4和7B NF4，均BF16计算、double quantization、seed42、301056最大像素。7B加载失败不算正式episode，另存技术失败。原始attempt不得覆盖。

7B官方revision：cc594898137f460bfe9f0759e9844b3ce807cfb5；3B沿用66285546d2b821cf421d4f5eb2576359d3770cd3。12GB显存不容纳7B BF16，匹配量化的3B控制用于区分模型规模与精度变化。下载逐权重核官方LFS SHA256。所有模型仅为基础指令模型，本轮不训练。

主问题是自动流程的有效数据产出，而非默认追求任务分数增加。报告全部20次分母、终止/初始化/预算/teardown失败、原始动作、完整路径、模型响应与schema接受数、去重定位候选、重复比例、导航标签占比、覆盖标签、实际记录时间和token。有效训练样本数必须经语义验收，未经人评只能叫候选产出。分别报告去重候选/episode和去重候选/记录采集小时；初始化、smoke、下载和准备时间另列，不把生成计时冒充总成本。模型变大同时可能改变推理速度，固定240秒比较是系统预算条件下的结果，不是无算力约束的纯容量因果效应。

隐藏任务goal仍不提供给collector，官方oracle只衡量偶然达成率。不能用两个0/20证明模型同等，也不能据此定位指定任务执行能力。需要任务成功率主张时应另开任务条件对照，给所有策略相同goal并记录为不同实验。

按作者澄清，主张是无需人工逐条执行的自动化数据构建、可扩展产出与框架可复用，不是比人工更快。人工计时不作为本轮必要基线，不以外部论文成本估算本系统优势。记录运行期间是否有人工替代交互或修复；环境搭建和模型配置属于工程准备，不冒称零人力。质量验收仍需独立证据。

规模证据应同时展示预算递增时的总轨迹、去重样本和新增状态/任务覆盖，识别DFS前缀重复与导航页堆积。更多原始路径不自动等于更多有效数据。复用证据包括固定源码、依赖、配置、运行命令、完整失败记录；迁移证据必须列出已实测的新App/任务以及改动文件、配置和运行结果，不从模块化设计推断任意任务可迁移。本轮只验证三类AndroidWorld任务。

若要证明质量不显著降低，应在独立正式实验前确定可接受下降界限、盲评单位、样本量与区间方法。本20实例pilot不预设非劣效结论。真实独立评分未返回前，不报告语义合格率或人工样本产出率。已有数据训练迁移结果不等同本轮采集质量。

## 复现设置

用[设备运行说明](ANDROIDWORLD_PILOT_RUNBOOK.md)产生未经提示干预的 20 个实例清单。两臂从同一文件读取全部字段，只追加比较元数据并指定对应服务名。每一臂都重新校准，验证教师服务身份，按顺序独占设备。这里的模型名仅是本地服务配置，加载前还要校验实际权重。新实现的教师服务默认不量化。

```powershell
$py = "$env:AW_PILOT/env/python.exe"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
$out = $env:AW_EXPERIMENT
& $py -B -m collect.run_androidworld_collection --prepare --manifest "$out/parent.json"
@'
import hashlib
import json
import os
from pathlib import Path
root = Path(os.environ['AW_EXPERIMENT'])
source = (root / 'parent.json').read_bytes()
for size in ('3b', '7b'):
    manifest = json.loads(source)
    manifest['model'] = 'autosearch-local-qwen' + size + '-nf4'
    manifest['comparison'] = dict(protocol='ANDROIDWORLD_MODEL_SCALE_PROTOCOL_v1',
        original_manifest_sha256=hashlib.sha256(source).hexdigest(), model_size=size,
        quantization='nf4_double_quant_bf16_compute', all_original_instances_and_order_preserved=True)
    with (root / (size + '.json')).open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
'@ | & $py -B -
```

在 GPU 环境中每次只启动一条教师命令。收集器读对应 3b.json 或 7b.json。两臂各自按运行指南执行采集和 grounding 导出。各自的 `--output` 指向全新目录。命令在新代码上重建同一方案，旧数据源摘要与新代码的字节摘要不同。

```powershell
python -B -m collect.serve_local_teacher --model $env:QWEN3B --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --source-model Qwen/Qwen2.5-VL-3B-Instruct --model-id autosearch-local-qwen3b-nf4 --quantization nf4 --output "$out/teacher3b"
python -B -m collect.serve_local_teacher --model $env:QWEN7B --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --source-model Qwen/Qwen2.5-VL-7B-Instruct --model-id autosearch-local-qwen7b-nf4 --quantization nf4 --output "$out/teacher7b"
```

逐臂使用 `python -B -m research.acl.scripts.audit_androidworld_calls --episodes <采集目录> --teacher <教师日志目录> --output <新审计文件>` 核对调用和解析器，使用 `collect.androidworld_yield_audit` 核对增长。NF4 需要兼容的 bitsandbytes、CUDA 和 GPU。实测环境的双重量化采用 BF16 计算。

## 同实例实测结果

两臂各 20 次，清单逐实例相同，记录的 47 个源码文件的摘要逐一相同。共 40 次均正常返回，初始检查为负，终态均可观察，清理均完成，无预算耗尽、执行期人工代操作或填补样本。首次 7B 权重获取没有完成，后续逐文件核验，实际使用的 5 个权重分片均与固定官方版本的 SHA-256 一致。模拟器启动阶段有校准失败，保留诊断，在正式 7B 采集前重新通过三项正负检查及连续重置。下载、模型加载、校准与环境维护不计入下表的回合用时。

| 两臂均 NF4，BF16 计算 | 3B | 7B |
|---|---:|---:|
| 实际模型调用 | 102 | 124 |
| 输入 / 生成 token | 174,916 / 13,465 | 175,688 / 12,660 |
| Explorer 解析接受 | 86/86 | 75/75 |
| Decider 解析接受 | 12/16 | 41/49 |
| 设备执行 / 点击 | 123 / 120 | 156 / 86 |
| 打开应用 / 返回 / 输入 | 2 / 1 / 0 | 32 / 24 / 14 |
| 前后像素与控件记录均未变 / 完全重复转移 | 13 / 1 | 43 / 6 |
| 满深度路径 / 部分路径 | 16 / 0 | 10 / 0 |
| 路径与单步的点击引用 | 32 + 42 | 20 + 29 |
| 重复引用 | 49/74 | 28/49 |
| 第 5 / 10 / 20 次后的累计候选 | 10 / 18 / 25 | 3 / 12 / 21 |
| 去上下各一成画面后按控件框合并 | 7 / 12 / 17 | 3 / 11 / 17 |
| Contacts / Markor / Clock 候选 | 8 / 7 / 10 | 2 / 11 / 8 |
| 不同画面 / 规范描述 | 22 / 10 | 19 / 8 |
| 导航词表内 / 词表外候选 | 24 / 1 | 11 / 10 |
| 每次尝试的不同候选数 | 1.25 | 1.05 |
| 记录回合用时（秒） | 2,768.17 | 2,373.67 |
| 每记录小时的不同候选数 | 32.51 | 31.85 |
| 偶然达成隐藏任务 | 0/20 | 0/20 |

模型变大后，词表外候选从 1 条变为 10 条，后者涉及 4 种描述、5 个应用内矩形，8 条来自 Markor，2 条来自 Contacts。应用行为分布改变了，但词表外不保证非导航或语义正确。7B 的额外执行较多用于打开应用、返回和输入；当前导出器只保留点击。43 次未观测到变化的动作中，21 次是打开应用、14 次点击、8 次输入。该信号可能漏掉异步和隐状态变化。两组没有显示出随教师规模增长的候选总量或每小时产量优势。

独立回放覆盖全部 226 份教师应答，所有 Explorer 请求都包含各自模板静态段落，未在模型请求文字内发现完整隐藏目标字符串。每组各有一个空目录缺少轨迹 JSON，未计入有效引用。全部 279 次实际动作的前后图与元素记录通过摘要复核，旧元素记录均需兼容 Windows 文件末尾换行。重复与不变标记有交集，复核队列为 14 和 44 条。复用三应用固定局部检查器，两个条件分别发现 77 与 21 次符合目标页签名的转移，对应 10 与 4 种局部目标。其余未覆盖操作也可能有效。检查器偏重原始基线的页签和编辑入口，不能把通过比例作为总体质量。

## 相同口径的质量诊断

合并两组 46 个候选，两个全新 GPT-6.3 Astra 会话各自按独立随机次序，只看动作前图与描述，先判断是否存在明确且唯一的目标，再给出可接受点击框。两次返回的匿名表都按原始顺序核对，按[定位包协议](ANDROIDWORLD_BLIND_REVIEW_v1.md)检查原始点位。两组没有共享 ID。两次判为歧义的都是 7B 的文件夹图标。重复使用同一模型可能带来共同偏差，以下均为模型诊断，无新增真人评分。

| 按候选 ID 计数 | 3B | 7B |
|---|---:|---:|
| 两个模型框均覆盖原点击 | 25/25 | 19/21 |
| 其中导航词表外 | 1 | 8 |
| 唯一匹配物理点击且命中交互控件 | 13/25 | 16/21 |
| 对应多次物理点击 / 无相符点击 | 11 / 1 | 4 / 1 |
| 同时满足双框命中和唯一可交互点击 | 13/25 | 14/21 |
| 放宽到至少一个步骤可唯一匹配交互点击，不要求双框 | 23/25 | 19/21 |

匹配规则与[原有回溯诊断](ANDROIDWORLD_ALIGNMENT_PROBE_v1.md)相同，核对 206 次执行点击的动作前后证据，按回合、原坐标、动作前截图重编码后的字节匹配。严格交集只多一条，多次匹配可能来自真实重复执行。不能据此声称 7B 提升了整体数据质量。原始画面和评审表仅在本地保存。
