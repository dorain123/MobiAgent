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
