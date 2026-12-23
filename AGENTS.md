# GenTac

## 1. 项目目标

在 Genesis 中实现可挂载到机器人夹爪的视触觉传感器。GelSight Mini 和 GF225 使用参考 UniVTAC 的平板预设。千觉夸克 N1 使用官网尺寸及厚度范围，曲面为沿局部 Y 方向的抛物线近似。

物理层交付三项读数：

1. **凝胶表面几何**。输出变形后的三维表面，用于观察压痕、接触边缘和周围形变。
2. **表面标记运动**。用稳定 ID 跟踪同一批材料点，在传感器坐标系中输出三维位置和相对静止状态的位移。
3. **接触载荷**。输出作用在凝胶上的三分量力图，以及相对指定传感器参考点的六维力。

## 2. 系统边界

| 部分 | 职责 |
| --- | --- |
| **传感器定义** | 描述静止几何、材料本构及参数、实际粘接区域、接触摩擦、静止表面上的标记布局，以及内部相机与照明。几何可由尺寸生成或从网格导入，体积由几何得到。 |
| **安装** | 指定父对象和相对安装位姿。外壳随静态台架或指定夹爪 link，凝胶的粘接区域随外壳运动，自由接触面由物理后端求解。 |
| **物理后端** | 把传感器定义映射为求解器的离散表示、材料和粘接约束，处理凝胶与压头的接触及摩擦，并输出变形状态。压头可以由给定轨迹驱动。 |
| **传感器读数** | 从变形状态读出表面几何和标记轨迹。各后端负责把静止标记绑定到自身的离散表示，例如 FEM 表面三角形的重心坐标。相机投影和触觉 RGB 消费这些物理输出。 |

标记定义独立于 FEM 顶点编号和 MPM 粒子编号。

## 3. 接触后端

在建场景时选择后端。FEM 和 MPM 决定凝胶如何离散，SAP、IPC 和 Legacy 决定接触如何耦合。共享传感器定义与读数格式，各后端配置自己的材料映射、粘接约束和接触参数。

| 组合 | 计划与验证状态 |
| --- | --- |
| **FEM + SAP** | 已在本机跑通球形、立方体和圆柱台架实验，以及三种传感器的 Franka 双指抬升与释放。球面交叠、切向滑移及与实物的一致性仍需评估。 |
| **FEM + IPC** | CUDA 环境下的对照路线。接触和挂载能力待验证。 |
| **MPM + Legacy** | 三款传感器均已跑通台架实验及 Franka 双指抬升、保持与释放。使用粒子位移重建表面，按网格动量变化读出接触力。网格接触范围和表面交叠仍需标定。与 FEM 路线比较时，离散方法和接触实现均有变化。 |

## 4. 当前基线与实施顺序

### 当前基线

离线 v2 存档在 `physics/` 下拆分通用读数、静止几何和可选的内部节点或粒子，`renders/` 按光学变体独立保存。动作阶段边界额外采样，对齐使用真实时间戳。Mini 方块 58 步短程检查中，0 级细化、初始间隙 0.1 mm、压入 0.35 mm、XY 各滑动 0.1 mm 后绕 Z 扭转 15°，保持末端 FEM / MPM 实际角度 14.83° / 14.97°，最大交叠约 0.143 / 0.332 mm。MPM 末帧仍有约 1.13 mN 压缩载荷。新 410 步 Mini FEM 抓取预设保持期最低离桌 21.90 mm，释放通过。旧 Mini 台架 25 帧 Raster 回放已与原存档核对。以上均为仿真工程检查。

在线固定台架入口为 `scripts/interactive.py` 和 `gentac.BenchEnv`。FEM 与 MPM 共用离线台架建场逻辑，在线使用 XYZ 滑台，离线位控另有绕 Z 轴扭转。每次动作后直接从当前状态读取载荷和形变并渲染，默认不录制。在线逐帧同步不保证实时速度，Franka 使用独立离线抓取入口。

项目依赖锁定在 Genesis 1.4.6。固定台架的 FEM + SAP 与 MPM + Legacy 默认使用 CPU，可显式选择 CUDA，设备选择与接触后端选择独立。`scripts/sim_press.py` 为台架入口。`scripts/sim_grasp.py` 为 Franka 双指入口。两者在建场景前选择后端和传感器，预设集中于 `src/gentac/presets.py`。两种后端共用表面、内部相机、标记、力图和六维力读数。力图采用传感器 XYZ 分量，采样最后一个物理子步。N1 另存静止曲面切向与法向分量及每行基向量。曲面接触区按朝外三角面的法向选取，不按最高点筛选。SAP 与 Legacy 读数均依赖锁定版本的内部接口。

### UniVTAC 操作基准

`gentac.benchmark` 使用独立的 Franka 任务场景，按种子创建八种操作任务。刚体与视触觉共用 Environment、Expert、窗口、视频和采集流程。视触觉模式复用双指 FEM + SAP 粘接和延迟载荷反馈。默认 Genesis IK 后按相邻路点的 TCP 位移和关节变化分流，短段优先关节直连，长段使用 plan_path。刚体直连允许手指接触目标工件，遇到其他碰撞回退至 plan_path。Genesis 规划只裁剪手指开度副本，不改变实时力控。刚体长段在手指接触工件时检查能否安全直连，逐点通过后才简化规划路径。另有可选 cuRobo 末端位姿规划。视触觉模式沿用简化的机械臂碰撞配置，任务工件由物理接触驱动，多物体场景启用刚体四面体接触。按实际物体姿态评分，采集时从准备完成后的交接帧开始，双指数据随 v2 物理记录保存。资产来源和网格处理见 `assets/univtac/README.md`。

专家基线按 UniVTAC 0dafa10 的准备、示范和评分逻辑迁移。夹具按上游密度动态建模。FEM + SAP 模式的刚体选 Euler 积分，自适应夹持按形变换算参考深度。接近路径、夹爪安装、深度换算和采样时序存在跨引擎差异。专家从原版 Franka 关节姿态和单指 20 mm 开度启动。120 Hz 控制指令按累计时间映射到 Genesis 物理步。Genesis 用路点近似原版接近和部分位姿约束，cuRobo 使用 plan_single。已检查八项初始采样和 CPU 刚体翻罐种子 0 的准备阶段。旧版运行结果不计入本次对齐后的基线。八项任务的成功率和 CUDA 上的 cuRobo 路径待验证。

八项任务的 19 个物体使用原 USD 显示网格与 PBR 参数，接触继续使用独立 OBJ。桌板为 Cherry 贴图，照明按原 EXR 近似。已核对 19 个物体的显示和碰撞包围盒、Genesis 单物体渲染、纯刚体翻罐视频及分拣双指短存档回放。原始资产与缺失项见 `assets/univtac/README.md`。

刚体孔座、管座、HDMI 座和钥匙槽关闭凸化及封孔，两种瓶子用 CoACD 分解保留瓶颈。刚体力控夹持期间机械臂连续跟踪位置、速度目标。刚体模式直接加载带碰撞的原装 Panda，每指添加 Genesis 原生 `ContactForce`。反馈读取工件施加在手指张开方向上的载荷，刚体存档在状态中记录双指载荷，不生成凝胶数据。自适应闭合在首次接触后切换至单指向内驱动，默认 3 N，刚体翻瓶预览取 5 N，重力扶正每次调整 0.2 N，张开恢复位置控制。分拣保留固定开度。刚体驱动力仅用于近似预览，与原版触觉深度未做标定。

夹取中心在对称初始开度下按双侧指垫表面中点确定，保留 hand 坐标轴。Genesis IK、cuRobo、专家动作、观测和存档共用建场时得到的变换，评分读取真实 hand 高度。原装 Panda 指垫碰撞盒对应的 TCP 偏移为 102.9 mm，五款凝胶当前安装模型均为 101.4 mm，沿夹持方向增加的厚度在左右指之间相互抵消。各任务直接使用上游抓点及其随机扰动，移除了根据指垫长度和工件外形修正抓点的逻辑。

重新迁移后，`_base_task.py` 的 BaseTask 管理共用动作与示范边界。八个同名任务文件分别包含 TaskCfg 和 Task，保留各自的建场、随机化、准备、示范和判据。`tasks.py` 仅负责注册和加载，`expert.py` 兼容旧调用。Genesis 对象在建场前采样、建场后绑定。旧版抓点修正下的运行结果不适用于此次迁移，刚体与视触觉均未完成八项回归。

### 固定台架与双指挂载

台架按名义压头范围和滑动轨迹预先细化，各传感器预设默认两级。FEM 细化上表面后再四面体化，MPM 的局部细化仅增加材料表面读数，粒子和全局网格间距可独立设置。Mini 球压滑动、释放与偏置细条负向滑动已复核，细化后球压交叠降低，细条交叠仍明显，未验证指纹分辨率。

Franka 与 UniVTAC 视触觉模式默认沿用传感器预设的凝胶基础网格、全面积细化等级（默认两级）和摩擦。普通抓取可显式覆盖基础网格和细化等级。UniVTAC 任务摩擦应用于刚体工件侧。台架和双指仍分别使用各自的接触求解参数、重力和安装边界。

Mini、GF225、Photon 和 `lab_white` 启用 `HousingSpec.plate`。外壳固定在台架或指端，刚性亚克力板固定在外壳上，硅胶底面粘在板的 z = 0 面。Mini 板厚暂取 4 mm，折射率 1.49，双指计入板质量、惯量和安装偏移。外壳仍为简化实心外形。Mini 的 raster 和 Mitsuba volpath 使用三边矩形侧入光和板、胶两个介质，N1 维持原结构。Mini 两后端均已复核球头下压、横滑和释放，以及计入板惯量的 Franka 双指抬升和释放。410 步抓取中，FEM / MPM 保持段最低离桌 22.10 / 23.01 mm，采样帧底面相对板最大偏移 0.215 / 0.162 mm。运行记录保留底面偏差，活动粘接仍有数值误差。24 张球压图用于确定灯位朝向，原 3 × 2 采样的分层 raster 增量相关系数 0.685，8 spp 光追增量误差仍高于零变化基线。

千觉光子 `xense_photon` 独立于夸克 N1。参考官网 17.5 × 29.5 mm 感应面、G1-WS 外壳轮廓与 UniVTAC XenseWS 的 2.168 mm 平面胶厚。台架用五截面楔形外壳，双指用紧凑载板。3 mm 透明板、19 × 33 标记和三边 RGB 光照未实测。Photon 台架默认 MPM 粒子 / 网格间距为 0.4 / 0.45 mm。球压滑动释放、两后端 128 spp 光学回放及 Franka 双指抬升释放已核对，FEM / MPM 保持段最低离桌间隙 6.10 / 6.73 mm。未用 DreamTac 标定。

GF225 采用三侧等效荧光发光面，省略激发源与波长转换。暂定 3 mm PMMA 支撑板、21 mm 台架外壳及 24 mm 展开虚拟机位。单次反射按图像 Y 轴翻转处理，三维传感器坐标不变。依据纬钛专利构建候选模型，未核实量产机的光路。新结构已跑 FEM / MPM 台架方块压入、横滑和释放，双指抓取尚未复测。

`lab_white` 是独立的方形白光实验预设，24 × 24 × 4 mm 平板，尺寸、灯位和材料暂定。沿用 Mini 的分层结构，硅胶粘接在 4 mm PMMA 板上，台架外壳厚 18 mm。四侧各用一个 22 × 3 mm 等效矩形发光面向板内注入白光，可替换的 sRGB 图像绑定到静止材料坐标。13 × 13 个材料点保留位移读数，默认不在贴图上绘制。独立配置和默认灰度测试场在 `src/gentac/optics/lab_white.*`。球头压入 0.4 mm、横滑 0.6 mm 后释放，两后端均已检查 Raster 和 Mitsuba 输出，FEM / MPM 最大几何交叠分别为 0.103 / 0.263 mm。

固定台架覆盖 UniVTAC 的 14 类接触形状，复杂压头使用参数化重建的闭合网格，尺寸和朝向为实验假设。三款传感器与两种后端已跑过压入、横滑和释放。复核时分别检查载荷、滑动期间的受载采样数和几何交叠。当前短程预设下 MPM 四面体有间歇失载，GF225 的多种 MPM 工况交叠较大。

固定台架的世界系与传感器系重合，离线位置控制支持 XYZ 滑动关节与 Z 轴转动，动作在 YAML 中按秒描述。力控模式使用六自由度自由压头，施加已知三轴力和力矩，可单独计入压头自重。仅用运动稳定的满载保持段对照同一参考点的合力和力矩。Mini 球头已跑通两后端法向力控，短程 MPM 未达到准静态。FEM 圆柱已跑通切向和扭转载荷，动态输入不可直接视为接触真值。FEM 约束底面顶点，MPM 通过弹簧将底层粒子绑定到固定支撑板或无板型号的外壳。Franka 每个手指分别绑定独立凝胶，局部 +Z 指向夹爪中间。活动粘接采用 FEM 顶点约束或 MPM 粒子弹簧。上一步的接触合力和力矩回传至指端，属于延迟近似。抓取结论需同时检查双侧载荷、保持阶段离桌高度与释放结果。

每款传感器的灯光、凝胶光学参数、涂层和相机参数分别放在 `src/gentac/optics/`。Mini、GF225、Photon 和 `lab_white` 的 raster 按发光面宽高以 1 mm 最大间距做中点积分，支持用光学配置覆盖间距或固定点数。默认 raster 使用直接光、折射和 GGX，可选 Mitsuba volpath 路径追踪。Raster 光照默认使用 NumPy，也可用 PyTorch CUDA 双精度分块计算。ICC A100 上 Mini FEM 球压 61 帧的 CPU 和 CUDA RGB、深度、法线及标记数组逐项一致，属于此存档的工程验证。物理渲染不读取标定图或预训练权重。仅显式旧模式保留 Mini Taxim、GF225 ViTai 和 N1 背景拟合灯光。三款传感器均已用两后端形变复核光学输出。Mini 已用 24 张球压图检查理想球冠光学响应，绝对颜色尚有偏差，GF225 和 N1 缺少独立配对实拍。灯位、材质、相机与接触参数均为未标定假设。

Raster 的 CUDA 路径使用 PyTorch 在 GPU 上完成逐帧投影、折射、光栅化、法线、光源遮挡、光照积分与成像。光源视角空间分区只筛选候选面，实际相交与深度容差沿用 CPU 判据。ICC 上 Mini FEM、GF225 FEM / MPM、Photon FEM 各取静止与接触帧，共 8 帧原分辨率 RGB 与旧版混合渲染一致。规则网格共边处单面法线归属可能不同，抽帧一致性不代表实物标定。

## 5. 验证与维护

- 仿真跑通属于工程检查。真实性分别看三维表面轮廓和同一批标记的轨迹，并说明哪些结论已有实物依据。
- 对比后端时，记录实际使用的几何、材料本构、粘接边界、压头轨迹和接触参数。尽量共用传感器定义和标记读数。
- 传感器定义、后端决策或验证状态有实质变化时，更新本文件。运行命令和使用说明放在 `README.md`。

## 6. 项目规范

- **单位统一**。物理量使用 SI 单位，图像坐标使用像素。
- **坐标系统一**。世界系为右手系，Z 轴向上。凝胶几何和标记位移使用传感器局部坐标系。
- **参数可追溯**。记录凝胶几何、材料和接触参数的来源，区分实测值、参考值和暂定值。
- **读数含义统一**。更换传感器或求解后端时，保持凝胶表面和标记位移的定义一致。

## 7. 仓库开发约定

- **功能交付**。用户要求完成的功能应纳入项目实现，通过正式入口交付。临时 Python 脚本仅用于排查或验证。若需求范围或交付方式不明确，先说明拟实现的功能和入口，待用户二次确认后再实施。
- **仿真可视化交付**。两个离线 sim 入口仅生成物理数据，根目录记录实验配置，physics/ 下按状态、几何、可选内部离散分档。用 `render_tactile.py` 计算内部光学，`render_physics.py` 从存档几何和位姿回放场景与物理量，`review.py` 组合检查。旧存档保留原生相机时可直接播放。双指读数分开显示。光学实拍对照用 `eval_optics.py`。

- **目录布局**。可导入的项目源码放在 `src/gentac/`，日常 CLI 入口放在 `scripts/`，固定演示与复现命令放在 `examples/`，自动化测试放在 `tests/`。CLI 从已安装的 `gentac` 包导入核心逻辑。

- **输入路径**。仓库自带资产从仓库根目录定位。CLI 相对路径以当前工作目录为准，配置中的相对资产路径以配置文件所在目录为准。外部资产由 CLI 或配置显式指定，避免硬编码个人机器路径。
- **输出路径**。开发测试阶段每次运行使用独立目录，默认写入 `output/<run-id>/`，也可用 `--out` 指定。图像、状态和日志归入同一目录。已有结果默认报错，显式传入 `--overwrite` 才可覆盖。生成物、缓存和本地环境通过 `.gitignore` 排除。
- **Python**。遵循 PEP 8，用 `ruff format` 和 `ruff check`。函数、变量和模块使用 `snake_case`，类使用 `PascalCase`。公共函数和公共方法加类型标注，公共接口写简短 docstring。CLI 负责参数解析和启动，核心逻辑可直接导入。格式化限于本次改动涉及的文件，全仓格式整理单独提交。
- **Git 提交**。遵循 Conventional Commits 1.0.0，使用 `<type>(<scope>): <description>`，scope 可省略。常用类型为 `feat`、`fix`、`refactor`、`docs`、`test`、`chore`。一次提交聚焦一个目的，提交前检查状态和暂存差异。
- **Git 权限**。Agent 可自行创建本地提交，只暂存本次任务相关改动。推送前须列出目标远程、分支和待推送提交，并等待用户明确二次确认。强推、改写历史或丢弃已有改动须单独确认。
- **测试**。仅在用户明确要求时新增测试代码。验证改动可运行现有测试、示例或仿真脚本。

## 8. 对话输出约定

完成任务时请说明：

- 修改了哪些文件
- 行为变化是什么
- 运行了哪些命令
- 如果有新的运行脚本，启动指令是什么

每次最终回复以「喵」结尾。

<skills_system priority="1">

## Available Skills

<!-- SKILLS_TABLE_START -->
<usage>
When users ask you to perform tasks, check if any of the available skills below can help complete the task more effectively. Skills provide specialized capabilities and domain knowledge.

How to use skills:
- Invoke: `npx openskills read <skill-name>` (run in your shell)
  - For multiple: `npx openskills read skill-one,skill-two`
- The skill content will load with detailed instructions on how to complete the task
- Base directory provided in output for resolving bundled resources (references/, scripts/, assets/)

Usage notes:
- Only use skills listed in <available_skills> below
- Do not invoke a skill that is already loaded in your context
- Each skill invocation is stateless
</usage>

<available_skills>

<skill>
<name>codex-cowork</name>
<description>Co-work protocol for collaborating with the local Codex CLI on complex debugging, root-cause analysis, targeted fixes, and independent code reviews. Use when debugging is non-trivial or stalled after one attempt, when a high-risk code change needs a second opinion, or whenever the user asks to work with Codex.</description>
<location>global</location>
</skill>

<skill>
<name>grill-me</name>
<description>A relentless interview to sharpen a plan or design.</description>
<location>global</location>
</skill>

<skill>
<name>grilling</name>
<description>Grill the user relentlessly about a plan, decision, or idea. Use when the user wants to stress-test their thinking, or uses any 'grill' trigger phrases.</description>
<location>global</location>
</skill>

<skill>
<name>in-your-own-words</name>
<description>"Restate in your own words what you think the user's goals are and what problem they're trying to solve. Use for /in-your-own-words."</description>
<location>global</location>
</skill>

<skill>
<name>reframe</name>
<description>"Teach the expert words for what the operator is building, borrow words from neighboring fields that solved the same problem, then rewrite their description with them. Use for /reframe."</description>
<location>global</location>
</skill>

<skill>
<name>tdd</name>
<description>"Use only when the user explicitly asks for TDD, a failing test, or a regression test, OR when the bug has an obvious cheap local test target. Skip when the test path is unclear, expensive, integration-heavy, or not requested."</description>
<location>global</location>
</skill>

<skill>
<name>why</name>
<description>"Use for 'why does X work this way', 'why we picked Y', design rationale, regressions, postmortems, or data-backed thresholds. Returns a cited read on decisions and tradeoffs. Use how for runtime behavior."</description>
<location>global</location>
</skill>

</available_skills>
<!-- SKILLS_TABLE_END -->

</skills_system>

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->
