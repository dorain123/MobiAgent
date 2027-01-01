# AndroidWorld 本机技术 pilot

在 PowerShell 里将 `$env:AW_PILOT` 指向独立的 AndroidWorld 工作目录，`$env:AW_MODEL_COMPARE` 指向模型规模对照目录，`$env:AW_EXPERIMENT` 指向另一个用于新输出的目录。首次搭建可在项目根目录使用以下示例。已有实验请填入对应真实目录并保留原始记录。

```powershell
$parent = Split-Path -Parent $PWD.Path
$env:AW_PILOT = Join-Path $parent 'aw_pilot_v1'
$env:AW_MODEL_COMPARE = Join-Path $parent 'aw_model_compare_v1'
$env:AW_EXPERIMENT = Join-Path $parent 'aw_experiment'
```

20次基线与18次固定子集诊断已完成，见[完整结果](ANDROIDWORLD_PILOT_RESULTS_v1.md)及[历史基线](ANDROIDWORLD_PILOT_BASELINE_v1.md)。此pilot不训练模型，不进入以后最终测试集。模式A复用AutoSearch自由探索，隐藏任务goal不提供给collector，因此task oracle只能报告偶然达成率，不能当成任务条件策略成功率。

## 已建立的隔离范围

- 外部工作目录：`$env:AW_PILOT/`，源码固定到`2482603679e6e0f021b71885a39cd22fb4676550`。
- 独立Python：`$env:AW_PILOT/env/python.exe`，3.11.18。安装上游requirements和editable源码；没有改现有finetun环境。实际依赖清单在该目录`requirements_observed_001.txt`。
- 专用AVD：`AutoSearchAndroidWorldAPI33`，serial `emulator-5584`，console5584/gRPC8556，1080×2400；脚本拒绝其他AVD。
- 本地teacher：Qwen/Qwen2.5-VL-3B-Instruct，revision `66285546d2b821cf421d4f5eb2576359d3770cd3`，BF16/301056 pixels，监听`127.0.0.1:8126`。两份权重已重新核SHA；各版本请求/响应分别在teacher_004至teacher_008等目录保留，不调用付费provider。最后一轮使用teacher_008，同一基础模型承担三个角色，没有加载LoRA。
- 临时进程级防休眠不请求显示器常亮、不改电源计划；任务结束创建本工作目录的`stop_power_lease`并核实helper退出/receipt released。

## 当前已定位并修正的问题

1. 首次teacher启动遗漏原实验所需的runtime PYTHONPATH，加载到旧Transformers4.46.3；第二次按既有4.57.6 runtime启动成功，原失败日志保留。
2. AndroidEnv1.2.3用打开的NamedTemporaryFile把blob APK交给ADB，Windows子进程无法打开。`collect/androidworld_compat.py`仅在Windows将blob转为已关闭、生命周期覆盖同步安装的临时filesystem请求。跨进程回归先失败后通过；没有直接修改第三方源码。
3. AndroidEnv INFO日志可能输出完整环境变量。pilot子进程移除凭据环境变量，并在日志格式化前遮蔽这条上游消息；不要输出或提交原始环境转储日志。
4. 现有API33 `default`镜像没有官方任务依赖的Google Clock/Contacts。不能靠改包名冒充匹配环境；改用官方API33 `google_apis/x86_64` r17，启动脚本现在事前校验tag/ABI/API，AOSP拒绝测试先失败后通过。
5. Warmup001模型多次将bbox输出为两个数，且旧提示词动作列表与实际校验器矛盾。pilot改为紧凑的四坐标示例及实际动作白名单；不补造坐标，严格保留拒绝记录。Warmup002生成1条完整路径；这不代表任务oracle成功。
6. 英文单引号目标不能被现有目标解析器识别，导致`'Clock'`被解析成整句目标。修复Explorer/Decider的提取，并测试英文缩写中的apostrophe不会被当作起始引号。原冻结训练数据与训练器未修改。
7. 第一版正式尝试中，Contacts默认VIEW URI被API33镜像解析至Messaging；前2次初始化超时，第3次由操作者中止。旧目录及源码完整保留，不作为成功采集。改用上游登记的显式activity，回归测试先失败后通过；重新校准后使用同一20组参数在新版本目录运行。
8. 加严后的检查发现Contacts仍停留在通知权限弹窗。上游setup捕获ValueError后仍保存快照。实测首次Skip后主页面已就绪，通知弹窗可能到下一次启动才出现；替换曲引号和等待按钮resource-id的中间方案均失败并保留日志。最终准备方式为显式启动、Skip账户引导，然后通过`pm revoke`及`pm set-permission-flags ... user-set user-fixed`固定拒绝POST_NOTIFICATIONS。它对应上游准备流程拒绝通知的意图，但属于明确记录的API33准备差异；以后比较策略时所有条件必须使用同一准备方式。异常时不保存快照，三个目标应用都必须真实控件就绪；不会把系统权限弹窗或键盘当作应用就绪。
9. 旧默认forwarder在连续task重置后出现就绪超时，独立UIAutomator观测仍显示App按钮。切换官方UIAUTOMATOR后端后，又确认shell `uiautomator dump`在运行中秒表报`could not get idle state`，上游仍读取旧文件，使运行截图配上旧Start树。pilot用仓库已有uiautomator2实时取XML、关闭idle等待，再交给官方UIAUTOMATOR解析；不改oracle判定、不补造Pause/Lap标签。故障原XML/截图及修复后真实Pause/Lap探针均保留。新增同连接6次连续重置检查，失败时保留最后PNG/树，旧版smoke证明不能通过新版runner的执行前置检查。

Google镜像来源、大小及官方SHA1在工作目录`google_apis_image_source_v2.json`；原错误URL元数据及404日志也保留。下载为精确Content-Range、有限重试，保留已完成及未完成分段；整包最终必须通过官方SHA1、另记SHA256、CRC和路径安全检查。不能仅凭下载进度称镜像验收成功。

## 使用入口

新机器先在仓库外建Python3.11环境，固定AndroidWorld源码revision并安装其依赖；本机环境已完成，不要对已存在的输出重新初始化。

```powershell
conda create --prefix "$env:AW_PILOT/env" -c conda-forge python=3.11.18 -y
git clone https://github.com/google-research/android_world.git "$env:AW_PILOT/android_world"
git -C "$env:AW_PILOT/android_world" checkout 2482603679e6e0f021b71885a39cd22fb4676550
& "$env:AW_PILOT/env/python.exe" -m pip install -r "$env:AW_PILOT/android_world/requirements.txt"
& "$env:AW_PILOT/env/python.exe" -m pip install -e "$env:AW_PILOT/android_world" openai uiautomator2 python-dotenv
```

SDK/镜像另行提供官方API33 Google APIs x86_64 r17，并核上文官方SHA1。本次只安装3个目标App及必要辅助App，不宣称116个AndroidWorld任务全部可用。teacher启动见下方说明，必须在warmup/正式采集之前启动。

以下在仓库根目录PowerShell执行，已存在的输出目录不得覆盖；重新试跑时使用新的attempt后缀。长任务检查具体PID/进程状态与日志后继续，不能仅因一次观察超时重启。

```powershell
$pilotRoot = $env:AW_PILOT
$pilotPython = "$pilotRoot/env/python.exe"
$sdkRoot = "$PWD/auto_explore/results/acl_study/android_sdk_ascii"
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:TEMP = "$pilotRoot/emulator_google_001/android-home/tmp"
$env:TMP = $env:TEMP

# Google APIs镜像验证解压后，用专用AVD目录启动；旧设备必须先核身份再停止。
python research/acl/scripts/boot_androidworld_pilot.py `
  --sdk $sdkRoot --root "$pilotRoot/emulator_google_001" `
  --system-image "$pilotRoot/google_api_image/x86_64"

# 首次新AVD才setup，只安装本次需要的辅助应用、Clock、Contacts和Markor。
& $pilotPython -m collect.androidworld_smoke --sdk $sdkRoot `
  --output "$pilotRoot/smoke_new_attempt" --setup --repair-contacts-setup

# 只在三个task的正/负及teardown→reinitialize检查都通过后执行。
& $pilotPython -m collect.run_androidworld_collection `
  --manifest "$pilotRoot/pilot_manifest_v1.json" --prepare
& $pilotPython -m collect.run_androidworld_collection `
  --manifest "$pilotRoot/pilot_manifest_v1.json" --sdk $sdkRoot `
  --smoke-proof "$pilotRoot/smoke_new_attempt/report.json" `
  --output "$pilotRoot/warmup_new_attempt" --warmup

# 技术warmup、来源及预算核完后才正式采集；清单4 Clock+8 Contacts+8 Markor。
& $pilotPython -m collect.run_androidworld_collection `
  --manifest "$pilotRoot/pilot_manifest_v1.json" --sdk $sdkRoot `
  --smoke-proof "$pilotRoot/smoke_new_attempt/report.json" `
  --output "$pilotRoot/pilot_new_attempt"
& $pilotPython -m collect.androidworld_grounding `
  --manifest "$pilotRoot/pilot_manifest_v1.json" `
  --episodes "$pilotRoot/pilot_new_attempt" --output "$pilotRoot/quality_new_attempt"
```

运行teacher要使用现有finetun Python，并在独立进程设置：

```powershell
$env:PYTHONPATH = "$PWD/auto_explore/results/local_training/runtime;$PWD"
$teacherModel = (Get-Content -LiteralPath 'auto_explore/results/local_training/autosearch_native_lora/config.json' -Raw -Encoding utf8 | ConvertFrom-Json).model
conda run --no-capture-output -n finetun python -m collect.serve_local_teacher `
  --model $teacherModel --output "$pilotRoot/teacher_fresh_attempt" --port 8126 --max-new-tokens 1024
```

同一端口已有本次teacher时不要重复启动。公开复现时自行提供获准访问的固定模型缓存，源码不含模型权重。Python读取含中文路径的JSON必须明确`encoding='utf-8'`，不能依赖Windows默认编码。

## 如何解释结果

- 每episode单独保存初态观测、动作前后PNG/UI元素、真实动作状态、原始模型调用索引、DFS steps/完整及部分paths、metrics、最终oracle及teardown状态。预算为depth2/breadth2、240秒、16模型调用和16物理动作尝试；budget结束仍是一次尝试，不能删掉。
- Clock正例由UI点击建立，Contacts校准用脚本intent预填加UI保存，Markor正例用受控文件创建；这些只校准环境oracle，不计模型成功，也不作为采集训练数据。
- `ContactsAddContact`继承联系人记录检查，`ContactsNewContactDraft`才检查输入框；Clock主要检查UI/activity，MarkorCreateNote检查文件状态。不同oracle范围分别说明。
- 20次尝试只有3类task；4个Clock重复不等于4个不同任务goal。清单含隐藏goal只是用于外层oracle/审计，代理仅收到当前截图/树和自己的探索子目标。
- `quality_report.json`统计终止状态、有效留证、点击落框、重复prefix、唯一候选指令及含CJK数。点击落在可交互框内不证明语义正确或唯一，controller done不证明任务成功。
- `grounding_candidates.json`保持`semantic_completion=unverified`、`instruction_quality=not_human_validated`。原JPEG保留，另外按当前采集decoder的RGB生成PNG，训练侧必须另核PNG像素指纹，不把不同JPEG decoder的尾差误判为泄漏。
- 不根据pilot成绩换题/挑episode；基础设施修复后的重跑另存版本，保留旧失败、参数和分母。20次完成与否、实际可用数据量及偶然oracle率以实际文件审计为准。

## 已执行的检查

独立环境中的现有collector159测试通过。最终新增窄测试43项通过，覆盖临时APK跨进程读取、环境日志遮蔽、设备归属/预算、失败留证、App就绪/重置、失败路径单步保留、目标引号、Contacts准备、实时UI树、镜像保护、profile不泄露goal、严格点坐标/UI框、原生像素尺寸、冲突坐标拒绝、嵌套Grounder共享预算和溯源。原训练/统计冻结文件未修改。这些测试不替代真实AndroidWorld连接、采集或语义人评。

## 最新独立Grounder入口

前文命令保留四坐标基线入口。最新接口需要在准备新manifest时显式开启，profile内容与接口版本会冻结进manifest；不要修改已经运行的清单或复用输出目录。下面生成完整20实例清单，实际本轮最新诊断只运行固定6实例子集；再次运行完整20次属于下一轮实验。

```powershell
# 在collector终端执行，teacher必须先在另一个终端以前文runtime设置启动。
$env:PYTHONPATH = "$PWD/auto_explore/src;$PWD"
& $pilotPython -m collect.run_androidworld_collection `
  --manifest "$pilotRoot/native_new_manifest.json" --prepare `
  --profile-dir "$PWD/auto_explore/profiles/androidworld" --native-grounder
& $pilotPython -m collect.run_androidworld_collection `
  --manifest "$pilotRoot/native_new_manifest.json" --sdk $sdkRoot `
  --smoke-proof "$pilotRoot/smoke_new_attempt/report.json" `
  --output "$pilotRoot/native_new_attempt"
& $pilotPython -m collect.androidworld_grounding `
  --manifest "$pilotRoot/native_new_manifest.json" `
  --episodes "$pilotRoot/native_new_attempt" --output "$pilotRoot/native_new_quality"
python -m unittest discover -s research/acl/tests -p 'test_androidworld*.py'
```

teacher的health须声明native_grounding_supported，recipe SHA须与冻结grounding_experiment.py一致。语义Decider只描述目标，Grounder使用同一3B原始权重和既有make_inputs的原生像素协议。请求显式记录模型输入尺寸，再转为设备坐标；缺目标、越界或冲突坐标直接拒绝，不能猜比例或补字段。独立Grounder也占共享16次调用预算，所以各版调用分配不同。

Windows依赖锁在androidworld_pilot_windows_requirements.txt，仅覆盖本轮AndroidWorld采集环境，源码editable安装需另做。它不是GPU teacher环境锁。teacher依赖本机既有finetun与runtime overlay；未验证从空机器重建完整GPU环境，权重、SDK及本机runtime不随源码分发。

## 保留AVD的再次启动

boot_androidworld_pilot.py仅创建全新AVD，遇到既有profile会拒绝覆盖。已保留的本机AVD可用以下命令启动；先确认5584/8556没有其他进程，且adb devices没有占用emulator-5584。不要杀全局ADB服务或操作个人设备。以下是保留配置的启动方式，不是另一次完整复现实验的证明。

```powershell
$avdHome = "$pilotRoot/emulator_google_001/android-home"
$env:ANDROID_AVD_HOME = "$avdHome/avd"
$env:ANDROID_EMULATOR_HOME = $avdHome
$env:ANDROID_USER_HOME = $avdHome
$env:ANDROID_HOME = $sdkRoot
$env:ANDROID_SDK_ROOT = $sdkRoot
$env:TEMP = "$avdHome/tmp"
$env:TMP = $env:TEMP
Start-Process -FilePath "$sdkRoot/emulator/emulator.exe" -WindowStyle Hidden `
  -ArgumentList @('-avd','AutoSearchAndroidWorldAPI33','-port','5584','-grpc','8556',
    '-no-window','-no-audio','-no-snapshot','-no-boot-anim','-no-metrics','-gpu','swiftshader')
& "$sdkRoot/platform-tools/adb.exe" -s emulator-5584 emu avd name
& "$sdkRoot/platform-tools/adb.exe" -s emulator-5584 shell getprop sys.boot_completed
```

仅当AVD名称完全匹配且boot_completed为1时继续；重新跑不带--setup的smoke取得新的证明，沿用既有Contacts准备状态。重新建AVD才使用--setup及--repair-contacts-setup。工作结束可在核实身份后停止本轮teacher和专用AVD，保留磁盘数据，并释放临时防休眠请求。

本轮交付时已核身份后停止teacher_008和专用AVD，8126不再监听，临时防休眠receipt为released；磁盘数据保留。teacher由操作者在采集完成后显式终止，外层服务wrapper因此返回非零退出，不是episode或模型请求失败。没有改持久电源配置。下一次采集需分别启动保留的AVD、teacher并重新取得smoke证明。
