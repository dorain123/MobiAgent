# AndroidWorld 定位候选独立盲审 v1

本工具执行[质量实验方案](ANDROIDWORLD_QUALITY_EXPERIMENTS_v1.md)中单步图文定位的材料准备和双人计数。与旧[局部语言核验](human_validation_v1.md)不同，评分者看不到点击标记、建议框、动作记录、后继帧、条件、来源路径或 oracle。A、B 是两位评分者的独立材料包，各自随机编号和排序。每包包含相同的全部候选。管理员能看到私有映射，同一画面、应用和指令风格可能使评分者猜出来源，不能声称完全双盲。

## 已准备的材料

仓库本地 `tmp/aw_methods_v1/review/pilot_v1/` 下有 `A/`、`B/` 和 `private/`。仅完成材料检查，**实际人评为 0**。空表试算的 32 例全部为未知，合格数、合格率和一致率均不可用。两个包内共64张去元数据 PNG 已核对解码像素指纹。不得当成64个独立样本。

| 开发条件 | 计划尝试 | 已记录尝试 | 组内唯一候选 |
|---|---:|---:|---:|
| baseline | 20 | 20 | 24 |
| profile | 6 | 6 | 2 |
| point | 6 | 6 | 1 |
| native | 6 | 6 | 5 |

按导出器 ID 合并后共32条，没有跨组完全相同的 ID。基线含完整20次，其余为固定6次子集，不能按总量直接排名。这些材料不进入最终留出集，后续 C0–C3 须另开版本。

## 评分与封存

1. 管理员先检查截图和文字的隐私、授权及研究安排。匿名编号与移除图片元数据不会遮盖画面中的个人信息。仅在获准环境中分别给两位评分者各自的整个 A 或 B 文件夹，勿发父目录、另一包或 private。记录实际人数、独立性、作者身份、培训、经验和报酬等事实，不在回传表中填写实名。
2. 各自离线打开 `index.html`，仅依据动作前画面和给定描述，判断是否可见、明确且唯一可定位。是则拖出紧贴目标的一个可接受点击矩形并点“是”。目标不存在或多个目标同样合理选“否”，证据不足选“不确定”。不根据推测的后续效果打分。独立填写，不交流或查看执行结果。
3. 翻页可复查，关闭或刷新会清空网页内进度。导出 CSV，另存原始回传文件。也可复制 `blank.csv` 后按同一规范填写，不能直接改冻结包。坐标为原图整数像素，左上原点，左上边界包含、右下边界不含。仅 yes 必须填完整框，no、uncertain 和空白均留空坐标。不要换编号、加行或改表头。
4. 两份回传独立存档并锁定后才由管理员评分。保存原始文件、私有结果与冻结文件哈希，任何后续裁决单列。脚本检查两套编号和文件，但无法证明实际由两个独立的人填写。不得将空白试算、测试夹具或模型预测当作真人结果。

## 复用命令

在项目根目录用安装 Pillow 的 Python 运行。准备版号必须全新，已有 pilot_v1 不可覆盖。每个 --group 传条件名和一个由 [grounding 导出器](../../collect/androidworld_grounding.py) 生成的目录。若同一条件有多批，可按预定顺序重复同一条件名，不能重复同一个输入绑定。

```powershell
$py = 'D:/cdl/aw_pilot_v1/env/python.exe'
$pilot = 'D:/cdl/aw_pilot_v1'
$base = 'tmp/aw_methods_v1/review'
& $py -m collect.androidworld_blind_review prepare `
  --group baseline "$pilot/quality_004_v1" --group profile "$pilot/quality_profile_001" `
  --group point "$pilot/quality_point_001" --group native "$pilot/quality_native_001" `
  --output "$base/pilot_v2"

# Only after separate, real returns for pilot_v1 have been archived, in A then B order.
& $py -m collect.androidworld_blind_review score --root "$base/pilot_v1" `
  --ratings "$base/returned_A.csv" "$base/returned_B.csv" `
  --output "$base/pilot_v1/private/results_001.json"
```

## 统计定义

- 准备时比对导出文件哈希、数量、会话归属、图像尺寸、RGB 像素指纹和点范围。采用上游 ID，避免用去空白后的文本反推原 ID。跨批同 ID 的像素、导出指令和像素点必须一致，关联来源按批次及 episode 保留。上游已折叠的逐条引用须回原始轨迹审查。私有 key 保存映射与来源，freeze 记录评分前材料指纹。新建包会重排，不能混用旧回传表。
- 每个 ID 全局审一次，每条件只计一次。U 为唯一候选数。仅两人均 yes 且原像素点同时落在两个独立框内才严格通过。明确作答且不满足条件计失败。缺行、空白或任一 uncertain 记未知，保留原判、双框、点命中和分歧。未知存在时 V 与比率为 null，已确认下界为 confirmed_pass，上界为该数加 unknown。错表、重复编号、非法框和冻结包变更直接报错。
- 一致率按两人都有判断的案例计算三类原判相等比例，包括 uncertain；无双评时为 null。判断一致不保证两个框都命中。按组报告 V/N 和 V/U，N 来自所有批次的计划尝试，另报实际记录数。U 为零时 V/U 未定义，未记录计划不得补作已观察失败。多组汇总 pooled 不设尝试分母。
- confirmed_non_navigation 沿用 pilot 固定导航词表。confirmed_unique_box_pairs 将相同截图指纹与两位评分者各自完全相同的框组合折叠，仅作精确重复敏感性检查，无法自动消除近似框或动态画面。组间样本共享、非导航比例和单步通过均不能证明完整任务达成、训练增益或非劣效。
