# AndroidWorld 本机采集：20 次基线结果

2026-12-31，正式版本 `pilot_004` 已完成。模型为 `Qwen/Qwen2.5-VL-3B-Instruct`，revision `66285546d2b821cf421d4f5eb2576359d3770cd3`，本地GPU/BF16；Explorer与Decider共用原始指令模型。没有新增模型训练，也没有调用付费provider。

本轮复用AutoSearch自由探索，不把隐藏任务goal或其随机参数交给collector。20次含8 ContactsAddContact、8 MarkorCreateNote、4 ClockStopWatchRunning，只有3个任务模板、17个不同goal字符串。每次限制depth2、breadth2、240秒、16模型调用及16物理动作尝试；在途调用和清理可能使实际episode耗时超过240秒。

| 指标 | 实际结果 |
|---|---:|
| 完成尝试 / teardown完成 | 20/20、20/20 |
| Collector正常返回 / 预算结束 | 19 / 1 |
| 初始化失败 / collector异常 | 0 / 0 |
| 完整探索路径 | 21 |
| 留证动作记录 | 122 |
| 独立隐藏任务oracle达成 | 0/20 |
| 候选出现次数 → 去重候选 | 87 → 24 |
| 不同候选标签 | 10 |
| Contacts / Markor / Clock候选 | 8 / 13 / 3 |
| 导航词表内候选 | 23/24 |
| 候选指令含CJK汉字 | 0/24 |
| 训练侧Pillow11.0.0核验PNG像素hash | 24/24一致 |

122条动作的`executed`表示SDK调用返回并保存前后观测，不认证语义执行成功。116次原始点击中，83次落入可交互框，33次没有；另一次逐条检查确认，这33次全部落在已选中元素内，属于重复点当前标签的风险记录，不能直接当成33条错误训练标签。完整原始动作、模型调用及重复记录都保留。

87次候选出现包含完整路径前缀和单步目录的重复引用；63次引用被去重，不等于63次无效模型动作。另有6个不完整trace目录缺JSON，导出明确计数；成功单步仍可独立导出。24条候选均通过当前导出的点/框及图像格式检查，中部近纯色标记0；这些自动检查不证明目标描述正确或唯一。

模型实际调用105次：Explorer68次、Decider37次，全部收到本地返回，均非长度截断。按原四坐标schema重放，Explorer68次可解析，Decider仅7次通过；29次点击给了两个坐标，1次click_input缺坐标。此接口不兼容消耗了大量重试，不能简单归为模型没有生成动作。

数据规模和覆盖仍不足以开始一轮有说服力的训练：23/24候选属于导航标签，唯一非导航标签为Search contacts。所有候选保留`semantic_completion=unverified`及`instruction_quality=not_human_validated`，真实人评数量为0；本pilot排除在后续最终测试之外。0/20是自由探索偶然达成率，不是任务条件策略benchmark成绩。

运行入口见[本机运行说明](ANDROIDWORLD_PILOT_RUNBOOK.md)。本机原始数据在`D:/cdl/aw_pilot_v1/pilot_004`，导出与自动审计在`quality_004_v1`，均不进入Git。固定清单SHA256为`19f9eb66ee5b107bb262bb64e9b81cca28827debad67ba3d99815c39caf37277`。49个采集源文件与启动时绑定一致；旧训练/统计入口未修改。

独立工作副本已通过真实导入、新增21项窄测试及原有159项collector测试。这证明该范围的工程检查通过，不代替语义人评或新benchmark结果。后续将单独报告应用profile和点坐标接口诊断，不覆盖这份基线记录。
