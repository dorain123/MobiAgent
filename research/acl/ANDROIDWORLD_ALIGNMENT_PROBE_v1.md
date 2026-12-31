# AndroidWorld 历史点击与模型框的交叉核对

四批开发数据有 32 个不同的导出 ID。**16 个 ID 的所有来源合并后，只匹配一次物理点击且命中可见、启用的可交互节点。** 如果只问是否至少有一条来源步骤能唯一匹配可交互点击，则为 25 个。两种口径的分母相同，重复执行会使第一种口径更严格。

| 批次 | ID | 无匹配 | 多次匹配 | 唯一但无交互框 | 唯一且可交互 | 模型两次均命中 |
|---|---:|---:|---:|---:|---:|---:|
| pilot_004 | 24 | 4 | 9 | 1 | 10 | 24 |
| pilot_profile_001 | 2 | 1 | 0 | 0 | 1 | 1 |
| pilot_point_001 | 1 | 0 | 0 | 0 | 1 | 1 |
| pilot_native_001 | 5 | 0 | 0 | 1 | 4 | 5 |
| 合计 | 32 | 5 | 9 | 2 | 16 | 31 |

## 证据边界

1. [核对脚本](../../collect/androidworld_alignment_probe.py)验证四份导出、源批次绑定及模型评分包。72 个步骤目录中 19 个缺少动作或反应 JSON，53 个有效单步覆盖全部 32 个 ID 及其来源 episode。137 次已执行点击均核验动作前后图片与元素摘要。仅在同一 episode 内按原生像素点和动作前 PNG 重编码 JPEG 字节与步骤原图完全一致匹配。47 步匹配一次，6 步只有坐标相同。没有按时间补配。
2. 对每个 ID 合并匹配到的不同物理事件，按 episode 和动作序号区分。18 个只匹配一次，其中 16 个命中一个可见、启用、可点击节点；放宽到可编辑或长按仍为 16 个。使用左闭右开像素框，逐节点计数。4 个唯一匹配的导航词表候选落入已选节点，其中 2 个也命中交互框。已选节点与可点击节点可能不同，不能由此直接认定重复操作。
3. 复用 [score](../../collect/androidworld_blind_review.py) 读取 model_A.csv 和 model_B.csv。31 个双框通过项包含上述 16 个，另外 15 个中有 9 个多次匹配、4 个无匹配、2 个唯一但无交互框。余下 1 个模型未通过项无匹配。两次模型判断不能当作独立人评；设备几何也无法证明事前意图、控件语义或完成状态。JPEG 相同仅支持观测对齐，旧日志仍可能包含恢复、重试或回放。

## 本机复现

在根目录运行。输出仅存聚合计数，复跑需指定新文件。

```powershell
$py = "$env:AW_PILOT/env/python.exe"
& $py -B -m unittest research.acl.tests.test_androidworld_alignment_probe
& $py -B -m collect.androidworld_alignment_probe --pilot $env:AW_PILOT --review tmp/aw_methods_v1/review/model_only_v1 --output tmp/aw_methods_v1/alignment/aggregate_v1.json
```
