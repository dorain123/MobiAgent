# 采集说明、正反例与界面规则

同一份 Qwen2.5-VL-3B-Instruct BF16 权重，同一套 6 个开发实例，按[冻结方案](ANDROIDWORLD_QUALITY_EXPERIMENTS_v1.md)逐项增加干预。各组各启动一次独立教师，温度、实例、顺序、DFS 参数和预算相同，均已校准。所有 24 次正常返回并清理，未耗尽预算，隐藏任务均无偶然达成。每组只运行一次，每轮模型调用数不同会改变后续抽样，不能据此把两个条件的差异全部归因于单个开关。

| 开发条件 | 设备执行 / 点击 | 模型调用 | Explorer 接受 | Decider 接受 | 引用 / 去重候选 | 词表外候选 | 记录秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 既有提示 | 42 / 34 | 35 | 28/28 | 3/7 | 16 / 9 | 1 | 772 |
| C1 换采集说明 | 18 / 11 | 37 | 18/18 | 11/19 | 3 / 3 | 3 | 425 |
| C2 在 C1 增加长示例 | 7 / 4 | 44 | 14/14 | 4/30 | 1 / 1 | 1 | 445 |
| C3 在 C2 增加点击检查 | 10 / 7 | 45 | 14/14 | 6/31 | 1 / 1 | 1 | 468 |

组间合并后共有 12 条候选。C0、C1、C2、C3 分别有 7、2、1、1 种规范标签，裁去上下各 10% 画面并按控件框合并后为 7、3、1、1 组。四组均没有独立真人验收。C1 减少了导航候选，词表外只增加 2 条。C2、C3 都只有 Contacts 的一条候选。C3 对全部 7 次点击回放规则，3 次命中可交互控件，4 次不能唯一确定已选导航。没有实际拦截，因此无法估计拦截带来的收益。

配对比较 C0 和 C3 的动作前初始状态。6 对的整幅 RGB 均不相同，6 对的可点击布局均一致。布局按已启用且可见的可点击控件，对框、资源标识、控件类别和选中状态排序，不包含文字。三个应用各只有 1 种这样的布局。相同布局可能有不同内容，也不能保证内部状态相同。

## 哪一环损失最多

核验了全部 161 次调用与 74 条 Explorer 实际提示中的固定文本，未发现完整隐藏任务句子。C0 至 C3 的输入 token 分别为 58,015、35,883、43,275、43,956，生成 token 为 4,573、2,594、2,860、2,912。各组都有多个动作可对应同一决策，且界面文字快捷定位不会请求 Decider。不能把模型调用、设备动作、落盘路径或去重候选混作同一分母。

逐条回放实际返回，四组分别有 4、8、25、25 个被拒点击仅提供两项 bbox，C2 另有一次未提供 bbox。四项框要求左右上下边界，两项数组无法说明坐标系或框宽高，本轮不事后改写。C2 的 30 个 Decider 请求中有 29 个当前指令包含 Tap，其中可能包含同一动作的重试。旧快捷路径只识别部分点击写法，包括小写 click 和中文点击，且还需要引用可匹配的名称。Tap 不触发该通路。不同动作类型与界面也可能影响模型输出，不能只归因于英文动词。

## 补充开发对照 C4

在检查 C2 后增加[引用可见名称的短示例](../../auto_explore/profiles/examples/literal_actions_v1.md)。保留 C3 的提示正文、UI 规则、模型、任务、预算和语法检查，只替换示例文件。覆盖同 6 条实例，清单 SHA-256 为 `23c1f6e631cec6de9ddcf3e5337b2a1fc546847bd21b18d56db2fb38af471c39`。示例同时改变了长度、表述和演示内容，只能评价这个组合。它不替换[提前冻结的两批 C0/C3 对照](ANDROIDWORLD_PAIRED_PROTOCOL_v1.md)。

6 次均正常返回，隐藏任务偶然达成 0 次。记录用时 408.59 秒，实际执行 18 次动作，9 次为点击。8 次动作前后都未观察到像素或元素变化。39 个模型请求与返回全部核对，输入 40,000、生成 2,520 个 token。Explorer 的 18 个回复全部通过，Decider 的 21 次请求有 19 次包含小写 click，仍有 9 次回复只给出两项框，5 次因其他原因被拒。解析通过率由 C3 的 6/31 变为 7/21。界面规则没有拦截点击。3 次候选引用去重后为 2 条，分别来自 Contacts 与 Clock，都在导航词表外。

## 开发组盲检和设备核验

五组有 16 个组内唯一 ID，跨组合并后共 14 个。用两份独立乱序的动作前截图和说明，分别在隔离的 GPT-6.3 Astra 上标出接受区域，预先隐藏坐标、控件框、来源和结果。两次都认为 14 个目标可唯一定位，实际点击同时落入两个框内的有 13 个。严格的设备检查另要求所有来源中的对应动作唯一，并且该动作命中可交互控件。重复的正确执行也可能被此条件排除。

| 条件 | 双次预测框命中 / 候选 | 同时符合唯一可交互动作 |
|---|---:|---:|
| C0 | 9/9 | 5 |
| C1 | 3/3 | 3 |
| C2 | 1/1 | 1 |
| C3 | 1/1 | 1 |
| C4 | 1/2 | 0 |

C4 未命中的一条在两次标框中都落在框外，对应的唯一点击未击中可交互控件。另一条在两次框内，但可匹配多个设备动作。当前证据显示短示例改变了输出写法，没有显示可严格追溯的训练输入增加。两次模型判断共享同一模型及可能的误差来源，不能代替真人验收。可按[盲检和动作关联说明](ANDROIDWORLD_ALIGNMENT_PROBE_v1.md)复核。

## 核验方法

按照[使用说明](COLLECTION_QUALITY_GUIDE_v1.md)准备各组，按上述顺序开关新模板、示例和 UI 检查。C4 的 `--collection-examples` 指定 `auto_explore/profiles/examples/literal_actions_v1.md`。以下命令以单组的 `$manifest`、`$episodes`、`$teacher`、`$quality` 和新的输出目录 `$out` 为例，先设置 `$env:PYTHONPATH="$PWD/auto_explore/src;$PWD"`。检查只在原始日志持有者本地进行。

```powershell
python -B -m research.acl.scripts.audit_androidworld_calls --episodes $episodes --teacher $teacher --output "$out/calls.json"
python -B -m research.acl.scripts.audit_androidworld_guidance --manifest $manifest --episodes $episodes --teacher $teacher --output "$out/guidance.json"
python -B -m collect.androidworld_transition_audit --episodes $episodes --output "$out/transitions.json"
python -B -m collect.androidworld_yield_audit --batch test $manifest $episodes $quality --at 6 --output "$out/yield.json"
```
