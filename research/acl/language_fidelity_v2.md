# 训练指令盲评：给作者的操作说明

当前只准备了材料，真实新评分数为 **0**。本方案审计固定512条训练语料中的64个案例，不代表历史全量语料，也不验证描述最初写于动作之前。

本机材料目录为 `auto_explore/results/acl_study/language_fidelity_v2/`。每个 `rater_slot_1/`、`rater_slot_2/` 文件夹有独立随机顺序的128条指令及动作前图片。64个案例同时覆盖短标签与恢复描述，来源、原点击、原框、后继画面及模型成绩不出现在查看页中；文本风格仍可能让人猜到条件。

同目录已备好 `PRIVATE_rater_slot_1.zip`、`PRIVATE_rater_slot_2.zip`，各只包含对应文件夹的65个文件，解压后打开其中的 `index.html`。CRC及全部压缩文件字节均与冻结材料核对一致；私有映射key和准备manifest不在包内。两包仅本地准备，尚未分发，不属于公开源码包。`private_packet_delivery_v1.json`记录两包SHA/大小与验收结果。作者完成下面第1步后，才将各自的包分别交给相应真实评分者。

这是来源标签被遮蔽的评测，不是完全盲法：每张画面在同一packet里出现两次，图片路径也相同，评分者可能识别配对。页面没有显式配对key。补充binding在真人评分前固定私有映射、准备manifest、HTML及图像树指纹；若材料改变，原分析拒绝继续，需另记版本。

1. 作者先检查图片隐私与分享授权、取得相应同意。私有截图未放入公开源码包。
2. 分别安排两位能阅读中文App界面与指令的真实评分者，尽量使用非作者；记录作者参与、语言能力、招募和同意方式。两个文件夹不是已经存在的两位评分者。
3. 只提供对应的 `rater_slot_*` 整个文件夹，保留其中 `images/`。不要提供根目录的 `assignment_key_private.json`，也不要让评分者互相讨论或查看对方答案。
4. 评分者用现有Edge/Chrome打开 `index.html`，填写匿名ID和作者身份，分别判断 supported / unique，并在能够定位时点击图片中的目标。不能确定就保留 uncertain，不推定后续任务成功。
5. 页面可暂存当前填写状态，也可随时导出CSV保存进度；分类答案留空的文件仍是未完成材料。直接保留浏览器导出的原始CSV，避免Excel另存改变item ID或编码。不要用模型生成的答案填充真人评分。
6. 收回两份CSV后保留原文件、不覆盖分歧。作者核实确为独立真实人员，再运行下面的验证与汇总；代码无法验证人的身份或独立性。

从仓库根目录执行，输出文件使用新的版本名：

```powershell
python -m collect.summarize_language_fidelity --materials auto_explore/results/acl_study/language_fidelity_v2 --ratings path/to/rater1.csv --ratings path/to/rater2.csv --output work/language_fidelity_results_v1.json
```

分析拒绝缺失/重复的item、两个文件对应同一slot、同一评分者ID、未完成分类及非法目标坐标。主指标是两人共同确认的对应关系，按来源层的 `N_h/512` 加权；不将两位评分者变成两倍案例数，不确定和缺失目标点称为“未确认”，不直接称为语义错误。原框范围仍不是独立真值。

页面功能已用单独的合成QA材料检查显示、目标点击及CSV导出。文件名含 `QA_SMOKE`、ID为 `TEST_AUTOMATION_NOT_HUMAN` 的测试输出不是研究标注；实际分析不会接受它。

这个新审计不能解释旧50条人评或八处completeness修改，旧相关系数仍不回填进论文。
