# 两批新参数上的采集复跑

按[预先方案](ANDROIDWORLD_QUALITY_EXPERIMENTS_v1.md)的 P1/P2，在打开 C0 至 C3 六实例开发结果前指定 C0 与 C3 为唯一主比较。不要按开发结果更换挑战组。两组使用[同一份框架源码](https://github.com/dorain123/MobiAgent/tree/0a2599471b235202cbb86d025bb3506a9772a787)，都记录过滤后的候选、事前决策与物理动作的联系。此项日志是两组共用的观测功能。两组都不根据历史结果重排分支，不提供隐藏任务，不进行额外重试。

| 执行顺序 | seed-start | 条件 | 清单 SHA-256 |
|---:|---:|---|---|
| 1 | 310000 | C0 | `37fcd99db24b345edd25c52ed4cdbe3cc29be8a96f3a86273811843435f41c99` |
| 2 | 310000 | C3 | `6e8801221c9b4606457d58c31778caaff78aef83288058eb09b82252c6be2c48` |
| 3 | 320000 | C3 | `baf772049b3d5b08aabf1ab956536cdcda739b3494f08d47a674af0543128604` |
| 4 | 320000 | C0 | `2c9df9873e25406be0f70adba279e573285c49fdf96ca01c510520c2d51daa1e` |

每行 20 次。本地协议摘要为 `faf60a49424e7066763f2dbc98c5cda1297dc2cafcf7d7a17927c32f530e97d6`。已逐项检查两个条件在同一批的实例、参数和顺序相等。Contacts 与 Markor 各 16 个实例，每个任务分别按去 seed 的参数和规范化完整目标核对。两批之间、批内和相对最初 20 次均无重复；每条件另有 8 次无可变参数的 Clock 重复。不同参数未必改变可见页面，需另外报告初始画面与页面结构的重复。

每个条件从全新 3B BF16 教师进程启动，服务 seed 42。各保持同一 SDK、专用设备、校准、重置、解码配置和预算。C0 使用默认提示。C3 替换采集模板，加上固定正反例和已选导航点击检查。规则拒绝占用动作预算。其余配置与 [P0](ANDROIDWORLD_QUALITY_EXPERIMENTS_v1.md) 相同。检查器规则在 [Prompt 说明](COLLECTION_QUALITY_GUIDE_v1.md)中。实际执行需用[设备说明](ANDROIDWORLD_PILOT_RUNBOOK.md)校准和采集，每批启用单独的全新目录。冻结清单的准备命令如下。

```powershell
$py = "$env:AW_PILOT/env/python.exe"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
foreach ($row in @("310000_C0","310000_C3","320000_C3","320000_C0")) {
    $seed, $arm = $row.Split('_')
    $opts = @("--prepare","--seed-start",$seed,"--record-frontiers","--manifest","$env:AW_EXPERIMENT/$row.json")
    if ($arm -eq "C3") {
        $opts += @("--explorer-prompt","auto_explore/prompts/explorer_collection_quality_v1.md",
                   "--collection-examples","auto_explore/profiles/examples/trajectory_quality_v1.md","--ui-rules")
    }
    & $py -B -m collect.run_androidworld_collection @opts
    if ($LASTEXITCODE -ne 0) { throw "Manifest preparation failed" }
}
```

按批、按条件并集分别重算累计 5、10、20、40 次的定位候选 U，单列导航词表外、规范化标签、去掉上下 10% 后相同控件框、执行及调用、正常返回和预算耗尽。按[局部目标检查](ANDROIDWORLD_TASK_TRIALS_v1.md)记录原始点击的可观察效果和有事前意图的子集，报告未支持意图、无绑定与无法判定。独立双人评分的合格数 V 在收到真实评分前未知。局部检查、模型评阅和几何检查都不能代填 V。不以显著性或质量非劣作为两批实验的结论。
