# AutoSearch 转交文档

更新时间：2026-12-07（Asia/Shanghai）

本机仓库：`D:\cdl\MobiAgent`

范围：`auto_explore/` 自动轨迹采集、后处理、评分及本轮框架修复。

## 1. 接手时先确认的状态

当前工作已完成一轮框架修复和离线验证，下一阶段是小规模设备验收与数据质量审核。

| 项目 | 当前状态 |
|---|---|
| 分支 | `cdl-branch` |
| 文档编写时的源码基线 HEAD | `9637d3225856640162a9528a0fdebb511dbd9ed8` |
| 已推送的版本 | [9637d32：修复前源码快照](https://github.com/dorain123/MobiAgent/commit/9637d3225856640162a9528a0fdebb511dbd9ed8) |
| 本轮修复 | 保存在工作区，尚未提交、尚未推送；包含未跟踪的新源码和测试文件 |
| 离线测试 | Auto Explore 149 个、comparison 6 个，合计 155 个通过，无跳过 |
| 其他检查 | 30 个修改/新增 Python 文件语法检查通过；5 个 CLI 入口帮助检查通过 |
| 真实模型、真机、多模拟器运行 | 尚未完成验收 |
| 下游训练收益 | 尚未验证 |

2026-12-07 已重新核对代码、环境、测试和入口。`origin/cdl-branch` 的本地跟踪引用与 HEAD 相同；本次没有重新访问远端确认其最新状态。

**仅从 GitHub 克隆上述提交，得不到本轮修复。** 转交给另一台机器前，应先提交本轮相关源码，或完整移交这些工作区文件。不要只复制 Git diff：新建且未跟踪的文件也必须包含。

本文档单独发布到 GitHub，不代表工作区中的框架修复已同步上传。

`CHANGELOG.md` 是此前已有的用户修改，包含本地服务信息，本轮没有改动或提交它。数据、截图、人工评分、论文输出、压缩包和临时目录也未纳入源码快照。

## 2. 系统流程与关键文件

主要流程：设备截图与 hierarchy → Explorer 提出单步候选 → Decider 定位并执行 → DFS 判断进展 → 恢复并验证父状态 → 保存轨迹 → 可选后处理 → 离线评分。

| 文件或目录 | 职责 |
|---|---|
| `auto_explore/src/auto_explore/cli/auto_search.py` | 单设备入口，参数校验、运行目录、配置与后台资源管理 |
| `auto_explore/src/auto_explore/cli/parallel_runner.py` | 通过 MobileWorld backend 初始化模拟器快照并启动多个采集进程 |
| `auto_explore/src/auto_explore/core/dfs.py` | 候选展开、进展判断、递归控制 |
| `auto_explore/src/auto_explore/core/recovery.py` | 父状态恢复与重播验证，本轮新增 |
| `auto_explore/src/auto_explore/core/trace_store.py` | 完整/部分轨迹的暂存与原子发布，本轮新增 |
| `auto_explore/src/auto_explore/core/artifacts.py` | 截图、hierarchy、JSON、可视化及异步写入 |
| `auto_explore/src/auto_explore/core/explorer.py` | Explorer 调用、页面稳定等待和缓存 |
| `auto_explore/src/auto_explore/core/decider.py` | 动作定位、目标检查、执行与输入验证 |
| `auto_explore/src/auto_explore/core/fingerprints.py` | 页面指纹与状态验证 |
| `utils/mobile_device.py` | 共享设备操作及模型响应工具；设备驱动按需导入，本轮新增 |
| `utils/screen_capture.py` | 按运行隔离的临时截图，本轮新增 |
| `auto_explore/src/auto_explore/cli/postprocess_traces.py` | 任务描述整理、派生前缀 |
| `auto_explore/src/auto_explore/eval/cli.py` | 离线评分入口 |
| `auto_explore/comparison/` | 消融汇总、随机基线对比及绘图工具 |
| `runner/mobiagent/config/apps_android.json` | App 名称到包名的映射 |
| `auto_explore/tests/` | 单元、文件系统、真实图片、进程退出和入口集成测试 |

本轮实施记录见 `docs/superpowers/plans/2026-12-02-autosearch-hardening.md`，完整参数说明见 `auto_explore/README.md`。本文中的源码路径均相对于仓库根目录。

## 3. 运行环境与前置条件

### 3.1 本机环境

截至本次交接核对：

- 当前默认 `python` 是 Anaconda base，Python 3.12.7，可以运行本轮离线测试，但缺少 `uiautomator2`、`hmdriver2`。
- 本机存在 `MobiAgent` Conda 环境，Python 3.10.20；模块探测确认包含 `openai`、Pillow、OpenCV、`uiautomator2`、`hmdriver2`、`dotenv`、`requests`。
- `AGENTS.md` 和部分旧说明提到的 `collect` 环境，当前 `conda env list` 中没有列出。实际设备测试先使用 `MobiAgent` 环境。
- `adb` 在 PATH 中可找到；本次没有连接设备或读取其屏幕。

PowerShell 初始化：

```powershell
Set-Location -LiteralPath 'D:\cdl\MobiAgent'
conda activate MobiAgent
$env:PYTHONPATH = "$PWD\auto_explore\src;$PWD\auto_explore\tests;$PWD;$env:PYTHONPATH"
python --version
adb devices
```

在新机器上，先建立 Python 3.10+ 环境，按现有 `requirements_simple.txt` 安装基础依赖，再检查下列导入。当前最小依赖文件未显式列出本轮代码会使用的全部直接依赖，例如 OpenCV、python-dotenv 和 requests；依赖清单仍需后续整理，不应承诺仅安装该文件就一定能启动所有功能。

```powershell
python -c "import openai, PIL, cv2, uiautomator2, dotenv, requests; print('Android runtime imports OK')"
```

Harmony 运行另需 `hmdriver2` 及实际可连接的鸿蒙设备。模块可导入不等于设备已连通。

### 3.2 设备准备

Android 设备需要开启开发者选项和 USB 调试，完成调试授权，安装并配置项目要求的 ADBKeyboard。确认目标 App 已安装、登录状态明确，且能手动打开。

App 参数必须匹配包名映射中的键，例如 `淘宝`、`小红书`、`携程`。不要直接沿用旧 README 中的英文名称，除非已确认映射中存在该名称。

单设备可先省略 `--adb_endpoint`。多设备时必须明确传入各自可连接的设备标识或 ADB 地址，防止操作到错误设备。

### 3.3 模型与凭据

最小采集需要 Explorer 和 Decider 两个模型角色，均通过 OpenAI-compatible 接口调用；它们可以部署在不同服务上。当前并未确认真实服务地址、模型 ID、服务可用性或坐标协议。

以下是配置变量名称与示例占位值，接手人必须按实际服务修改；`example` 地址不可用于实际运行：

```powershell
$env:AUTO_EXPLORE_EXPLORER_BASE_URL = 'https://explorer.example/v1'
$env:AUTO_EXPLORE_EXPLORER_MODEL = '<actual-explorer-model-id>'
$env:AUTO_EXPLORE_DECIDER_BASE_URL = 'http://127.0.0.1:8000/v1'
$env:AUTO_EXPLORE_DECIDER_MODEL = '<actual-decider-model-id>'

# OPENROUTER_API_KEY：提前通过已有配置方式设置，供 Explorer 使用。
# DECIDER_API_KEY：Decider 服务需要鉴权时设置。
# 本文不包含真实密钥，也不要把真实密钥写进待提交的脚本。
```

注意：

- CLI 的 `--openrouter_base_url` 名称沿用历史命名，实际可指定其他兼容服务。
- 主采集 CLI 需要显式传入 URL 和模型参数；设置 `AUTO_EXPLORE_*` 后，下面的命令会把它们传入，CLI 不会自动读取所有这些变量。
- 仅把配置保存在 `.env` 文件中，不代表主采集 CLI 已自动加载它；需要通过现有加载机制导出到当前终端。
- 当前 CLI 要求 Explorer Key 非空。无鉴权本地服务可使用该服务允许的非空占位值，不能把占位值用于需鉴权的远程服务。
- `--use_qwen3 on` 应与 Decider 的坐标输出约定相符，不能仅按 Explorer 的模型名称决定。下面示例假设 Decider 使用该坐标约定。
- thinking 参数及额外请求字段的兼容性，需在实际模型服务上验证。

## 4. 推荐运行顺序

### 4.1 先做离线检查

在仓库根目录、已设置上述 `PYTHONPATH` 的终端执行：

```powershell
python -m unittest discover -s auto_explore/tests
python -m unittest discover -s auto_explore/comparison -p test_comparison.py

python -m auto_explore.cli.auto_search --help
python -m auto_explore.cli.parallel_runner --help
python -m auto_explore.cli.ablation_runner --help
python -m auto_explore.cli.postprocess_traces --help
python -m auto_explore.eval.cli --help
```

2026-12-07 的测试复核使用 base Python：149 + 6 个通过、无跳过；`MobiAgent` 环境另检查了上述 5 个 CLI 帮助入口。尚未在 `MobiAgent` 环境重跑全套测试，不应混淆两种验证范围。

### 4.2 单设备最小采集

先完成真实模型配置，并确认 `OPENROUTER_API_KEY` 已设置。建议从 `depth=2`、`breadth=2` 开始，启用敏感操作保护，关闭 UI 语义附加采集和自动后处理，便于定位采集主链路问题。

```powershell
if ([string]::IsNullOrWhiteSpace($env:OPENROUTER_API_KEY)) {
    throw 'Configure OPENROUTER_API_KEY before collection.'
}

$runsRoot = Join-Path $PWD 'auto_explore/results/smoke'
New-Item -ItemType Directory -Path $runsRoot -Force | Out-Null
$runDir = Join-Path $runsRoot ('run-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8))

python -m auto_explore.cli.auto_search `
  --app_name '淘宝' `
  --depth 2 `
  --breadth 2 `
  --collect_number 4 `
  --device Android `
  --openrouter_base_url "$env:AUTO_EXPLORE_EXPLORER_BASE_URL" `
  --explorer_model "$env:AUTO_EXPLORE_EXPLORER_MODEL" `
  --decider_base_url "$env:AUTO_EXPLORE_DECIDER_BASE_URL" `
  --decider_model "$env:AUTO_EXPLORE_DECIDER_MODEL" `
  --use_qwen3 on `
  --enable_sensitive_action_guard on `
  --enable_ui_semantic_collect off `
  --postprocess_traces off `
  --data_dir "$runDir"

if ($LASTEXITCODE -ne 0) { throw 'Collection failed; inspect the log and run_state.json.' }
Get-Content -LiteralPath (Join-Path $runDir 'run_state.json')
```

采集上限 `4` 是停止条件，不保证一定得到 4 条路径。没有足够候选、没有有效进展或恢复失败时，路径数可能更少。不要仅凭退出码或 `completed` 状态认定自然语言任务完成。

复测小红书时，将 App 改为 `小红书`，并生成新的 `$runDir`。所有重复运行都需要新的目录；不要先把日志写进待采集目录，也不要删除旧数据来绕过目录保护。

`run_single.bat` 仍可使用，但其当前默认值是携程、深度 6、宽度 20、路径数不限，并开启后处理及 UI 附加采集；脚本没有与上面 CLI 完全等价的敏感保护参数透传。首次验收优先使用本文的小规模 CLI 命令。

### 4.3 后续再启用 UI 语义采集

主采集验收通过后，在新运行中加入：

```text
--enable_ui_semantic_collect on
--ui_collect_async on
--ui_collect_process_timeout_sec 180
--ui_collect_drain_on_exit on
--ui_collect_drain_timeout_sec 180
```

如 UI 采集使用独立模型服务，还需配置 `--ui_collect_base_url`、`--ui_collect_vlm_model` 和相应凭据。当前代码不支持“启用 UI 采集但关闭异步”的组合，会显式报错。

### 4.4 独立后处理

后处理会改写输入轨迹 `actions.json` 的任务描述，并保留 `old_task_description`；`--output_dir` 只控制派生轨迹位置，不会阻止输入描述被改写。因此先在独立副本上操作：

```powershell
$reviewRun = "$runDir-review-" + [guid]::NewGuid().ToString('N').Substring(0, 8)
Copy-Item -LiteralPath $runDir -Destination $reviewRun -Recurse

# This example reuses the Explorer service and its matching credential.
$env:AUTO_EXPLORE_POSTPROCESS_API_KEY = $env:OPENROUTER_API_KEY

python -m auto_explore.cli.postprocess_traces `
  --input_path "$reviewRun" `
  --base_url "$env:AUTO_EXPLORE_EXPLORER_BASE_URL" `
  --model "$env:AUTO_EXPLORE_EXPLORER_MODEL" `
  --summarize_tasks on `
  --derive_truncated on `
  --max_derived_per_trace 2 `
  --run_eval off `
  --disable_thinking off
```

默认派生目录为副本下的 `postprocess/truncated/paths/`。此例显式使用 Explorer 的凭据，避免环境中已有的评分服务 Key 被后处理的默认回退顺序误选。模型未配置或调用失败时不再生成启发式成功前缀。模型认定前缀可描述，仍不等于独立验证了任务完成。

### 4.5 离线评分

提前在终端配置 `AUTO_EXPLORE_EVAL_BASE_URL`、`AUTO_EXPLORE_EVAL_MODEL`、`AUTO_EXPLORE_EVAL_API_KEY`。先只评价少量样本：

```powershell
python -m auto_explore.eval.cli `
  --input_path "$runDir" `
  --target_level paths `
  --judge_mode path_multimodal `
  --max_samples 10 `
  --temperature 0 `
  --max_tokens 8192 `
  --enable_thinking off `
  --continue_on_error on `
  --output_path (Join-Path $runDir 'eval_summary.json')
```

检查 `success_count`、`error_count`、具体错误及各维度分数；不要只读取均分。评分响应缺少必填分数会计为错误，不再自动补成 1 分。比较原始路径与派生前缀时应分开报告，评价时保留可发现的采集 `metrics.json`。

### 4.6 多设备与快照并行

最简单的设备验收方法是开两个终端，各执行一次第 4.2 节命令，分别追加各自的 `--adb_endpoint`，并使用不同的新目录。

`parallel_runner` 则另有 MobileWorld backend 前置条件：需要可用的 backend、已存在的任务快照和匹配的 ADB 地址。它不是只安装 ADB 就能直接使用的通用启动器。

参考 `auto_explore/configs/simulators.example.json`，在仓库外准备个人配置文件。模板中的空 backend URL 和 `xxxxxxx` 地址必须替换。命令结构如下，所有尖括号内容均需替换：

```powershell
python -m auto_explore.cli.parallel_runner `
  --simulator-file '<absolute-path-to-local-simulators.json>' `
  --task-name '<existing-backend-task-name>' `
  --app_name '淘宝' `
  --depth 2 `
  --breadth 2 `
  --output-root '<new-parallel-output-root>' `
  -- `
  --device Android `
  --collect_number 4 `
  --openrouter_base_url "$env:AUTO_EXPLORE_EXPLORER_BASE_URL" `
  --explorer_model "$env:AUTO_EXPLORE_EXPLORER_MODEL" `
  --decider_base_url "$env:AUTO_EXPLORE_DECIDER_BASE_URL" `
  --decider_model "$env:AUTO_EXPLORE_DECIDER_MODEL" `
  --enable_sensitive_action_guard on `
  --enable_ui_semantic_collect off `
  --postprocess_traces off
```

各模拟器数据写入 `<output-root>/<simulator-name>/`，日志写入 `<output-root>/logs/<simulator-name>.log`。数据与日志分开，避免触发新目录保护。并行入口的真实设备和 backend 流程仍待验收。

## 5. 输出口径与验收方式

```text
run/
├── steps/                  # 单步截图、hierarchy、动作和推理记录
├── paths/path_XXXX/        # 达到深度条件并成功发布的路径
├── partial_paths/          # 保留的部分路径及失败原因
├── ui-pages/               # 可选 UI 语义数据
├── metrics.json            # 采集参数、耗时、调用与恢复统计
└── run_state.json          # 运行 ID、状态及异常类型
```

完整路径内还有 `actions.json`、`react.json`、编号截图、对应 hierarchy 和 `trace_meta.json`。部分路径使用 `terminal.jpg` 等文件记录停止状态。

必须区分三个概念：

1. `run_state.json` 的 `completed`：采集入口正常结束，不代表每个分支都成功。
2. `paths/` 的深度完整路径：达到搜索深度并通过保存流程，不等于完成一个用户任务。
3. 语义任务完成：需要独立终态检查、人工审核或重新执行验证，目前尚未建立完整证据链。

新完整路径的元数据会记录 `termination_reason=depth_limit`、`semantic_completion=unknown`、`done_label_source=controller`。兼容格式中的 `done(success)` 是合成标签，不能直接作为成功率或高质量结束动作监督的证据；历史数据和派生轨迹也需要单独审核。

第一次人工验收逐条检查：

- 截图属于正确设备和 App；动作、坐标、hierarchy、下一屏能够对应。
- 路径没有混入其他分支，必要文件齐全。
- 回溯后的 tab、输入状态和页面身份与预期父状态一致。
- 无法确认恢复时，没有继续执行该层的兄弟候选。
- 原始路径和派生前缀的数量、来源和统计分别记录。
- 中断后没有持续运行的采集子进程，旧输出目录内容保留。

## 6. 本轮已完成的进展

| 改进项 | 实现及离线证据 |
|---|---|
| 截图隔离 | 每个运行独立临时截图目录；真实图片并发测试覆盖串图风险 |
| 依赖边界 | 公共设备工具脱离主 Runner；导入适配层不加载驱动、不重置日志 |
| 文件完整性 | 相关异步写入完成后才复制，完整/部分路径在暂存目录完成后原子发布 |
| 错误传播 | 必要证据写入失败向上传播，避免被当作普通分支失败后继续后处理 |
| 输出保护 | 非空目录拒绝启动；独占运行标记；默认目录含随机后缀 |
| 生命周期 | 配置按运行隔离；后台子进程支持超时、取消和回收；采集失败不启动后处理 |
| 恢复约束 | 恢复逻辑独立；根路径重播仍需验证；无进展和输入失败也不能绕过父状态确认 |
| 状态验证 | 缺失 hierarchy 不判等；区分选中 tab，包括复用 ID 的容器；稳定标签不能单独覆盖冲突证据 |
| 缓存 | 页面缓存支持复用和失效；Explorer key 纳入内容、历史、profile、模型；检测到弹窗的结果不进入候选缓存 |
| Windows 兼容 | 读取尺寸后关闭图片句柄，等待旧步骤写完才删除并复用编号，保留鸿蒙按键延迟导入 |
| 数据质量 | 后处理失败不生成启发式成功标签；缺少主评分字段报错 |
| 入口与说明 | 补 `run_ablation_all.bat`；批处理采集上限与 CLI 对齐；更新 README 和回归测试 |

剩余 DFS 调度函数仍较大；本轮已经抽出恢复与保存职责，没有重写整个搜索算法。没有新增第三方依赖，也没有修改历史研究数据或验证真实模型的收益。

## 7. 下一步工作与完成标准

以下均为待执行事项，不应记为已完成实验。

| 优先级 | 工作 | 交付物与完成标准 |
|---|---|---|
| P0 | 保存可交接版本 | 审查本轮文件清单，包含新增源码和测试；仅提交相关代码和文档，再推送独立提交，记录新 SHA |
| P1 | 单设备两应用验收 | 淘宝、小红书各做小规模新采集；逐条核对截图/动作/恢复；保存配置、运行状态和问题清单 |
| P1 | 并行与异常退出 | 两设备同 App 同时运行；测试 Ctrl+C、设备断连、模型服务失败；记录退出耗时、子进程状态和数据完整性 |
| P2 | 独立审核恢复验证器 | 保留恢复前后截图，人工判断其接受是否正确；报告误接受和误拒绝，不能只使用验证器自己的成功率 |
| P2 | 建立可信训练数据清单 | 区分深度路径、语义完成路径、派生前缀和失败诊断；保留来源与结束标签来源；审核输入动作和结束动作 |
| P2 | 修训练导出入口 | 检查 `collect/construct_sft.py` 跳过独立 input 动作的逻辑；按源交互/采集会话分组划分集合，防止前缀、兄弟分支共享画面跨集合 |
| P3 | 重复运行与强基线 | 固定初始状态和交互/模型预算，重复运行并报告误差；补审稿意见要求的相关方法对照 |
| P3 | 最小下游训练实验 | 固定模型、数据量与训练预算，对比原始模型、AutoSearch 数据、等量对照数据，在独立任务上评价 |
| P3 | 论文修订 | 根据真实结果修正完整路径、质量分和训练价值的口径，补模型、参数、人工样本、方差、代码与数据说明 |

审稿意见仍需重点回应：缺少下游训练收益；根据轨迹生成任务后再评价匹配性的循环问题；强基线和重复实验不足。框架测试通过不能替代这些研究证据。

接手人近期目标是得到一小批人工确认可信的轨迹，以及可复现的单设备、并行和异常退出记录，然后再扩大采集。

## 8. 已知限制和交接纪律

- 真实服务地址、API Key、模型 ID、设备连接、账户状态和 backend 快照均需接手人确认；本文未包含真实凭据。
- 敏感操作保护是代码过滤措施，首次设备验收仍需有人观察；本轮未验证其真实设备覆盖率。
- 当前不能原地续跑非空目录，也不支持同步 UI 语义采集；使用新目录和受支持的选项组合。
- 后处理默认开启，最小设备验收必须显式关闭；单独执行后处理前先保留原始副本。
- 训练数据导出、去重、分组划分、成功结束动作筛选和下游训练尚未接通验证。
- 不执行 `git add .`。先检查源码和文档清单，避免把用户 CHANGELOG、本地配置、截图、日志、评分表、权重或论文输出一起提交。
- 本次交接只新增本文档并进行只读核对/离线验证，没有替用户连接设备、调用真实模型、重新推送代码或改写历史数据。
