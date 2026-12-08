# GenTac

基于 Genesis 1.4.6 的视触觉仿真。固定台架和 Franka 双指场景共用传感器定义和读数格式，可选择 FEM + SAP 或 MPM + Legacy。默认同步输出三维表面、深度、触觉 RGB、标记轨迹、三分量接触力图和六维力。

## [实验入口与常用命令](examples/README.md)

| 想做的事 | 入口 |
| --- | --- |
| 键盘移动压头、逐帧看图或用力反馈控制 | [在线台架](examples/README.md#在线台架) · `scripts/run_interactive.py`、`gentac.BenchEnv` |
| 下压、滑动、释放、施力或扭转 | [固定台架](examples/README.md#固定台架) · `scripts/run_bench.py` |
| 双指抓取、抬升、保持和释放 | [Franka 双指](examples/README.md#franka-双指) · `scripts/run_grasp.py` |
| 比较 FEM 与 MPM，批量切换传感器和压头 | [批量实验](examples/README.md#批量实验) · `examples/run_experiments.py` |
| 换材质、灯光或光追，复用已保存的形变 | [离线渲染](examples/README.md#离线渲染) · `scripts/render_tactile.py` |
| 看单帧、补做同步视频、合成对照视频 | [画图与视频](examples/README.md#画图与视频) · `scripts/plot_indentation.py`、`scripts/render_review.py` |
| 读取力图、六维力、标记和相机，或对比实拍 | [检查数据](examples/README.md#检查数据) · [实拍光学对照](#实拍光学对照) |

## 目录结构

- `src/gentac/` 存放可导入的仿真、传感器定义和读数代码。
- `scripts/` 存放日常运行的 CLI 入口。
- `examples/` 存放固定示例及其运行命令。
- `tests/` 预留给自动化测试。

## 快速开始

使用 Python 3.12–3.14 和 uv。仿真默认在 CPU 运行，首次启动需编译 Genesis 内核。生成 MP4 需要 PATH 上的 FFmpeg。

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/run_bench.py --backend fem --sensor gelsight_mini --shape sphere
uv run --frozen python scripts/run_bench.py --backend mpm --sensor gf225 --shape box --depth-mm 0.3 --slide-mm 0.6 --release --video
uv run --frozen python scripts/run_grasp.py --backend fem --sensor gelsight_mini --video
```

### 传感器与求解后端

| `--sensor` | 凝胶 X × Y × Z（mm） | 标记列 × 行 | 默认图像（像素） |
| --- | --- | --- | --- |
| [gelsight_mini](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py) | 25.25 × 20.75 × 4.5 | 11 × 9 | 320 × 240 |
| [gf225](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/sensors/gf225/gf225_cfg.py) | 27 × 29 × 2 | 15 × 15 | 480 × 480 |
| [xense_photon](https://www.xenserobotics.com/zh/product/367/detail/9) | 17.5 × 29.5 × 2.168 | 19 × 33 | 240 × 400 |
| [xense_n1](https://www.xenserobotics.com/zh/product/367/detail/10) | 18 × 33 × 2–5 | 18 × 33 | 400 × 700 |
| `lab_white` | 24 × 24 × 4 | 13 × 13 虚拟跟踪点，无印点 | 400 × 400 |

GelSight Mini 与 GF225 均以 UniVTAC 内置 TacEx 的名义尺寸、标记行列数为参考，X 对应 length、Y 对应 width。GF225 台架外壳为 28 × 32 × 21 mm，另有 3 mm 支撑板，展开光路后的虚拟相机距离粘接面 24 mm。这两款凝胶使用平板，标记边距、照明和材料参数未经标定。两者暂用 50 kPa 杨氏模量、0.45 泊松比、1000 kg/m³ 密度和 0.6 摩擦系数。程序不依赖本机的 UniVTAC 仓库。

- `--backend fem` 使用四面体 FEM 和 SAP，底面顶点随粘接面运动，表面直接取边界三角形。
- `--backend mpm` 使用 MPM 粒子和 Legacy 耦合。台架通过弹簧将底层粒子绑定到固定粘接面，表面顶点由静止时绑定的邻域粒子位移重建。两种后端均以静止三角面重心坐标连续跟踪标记。粒子间距、材料映射及子步时长见运行记录。MPM 网格接触区域可延伸到几何边界外，重建表面与刚体可能交叠。
- 两后端共用目标轨迹，接触实现、离散方法和子步数不同。对照时还应核对实际压头轨迹与表面交叠，不能把全部差异归于材料本构。

在旧版 GF225 方块下压 0.3 mm、横拖 0.6 mm 后释放的 120 步实验中，FEM 和 MPM 的最大表面交叠估计分别为 0.136 mm 和 0.406 mm。两者卸载后均无接触力。交叠是压头理想几何与重建表面的差异，不能将目标行程直接当成凝胶形变量。

## 千觉夸克 N1

```bash
uv run --frozen python scripts/run_bench.py --sensor xense_n1 --backend fem --shape sphere --depth-mm 0.5 --slide-mm 1 --steps 40 --save-every 2 --release --video
uv run --frozen python scripts/run_bench.py --sensor xense_n1 --backend mpm --shape sphere --depth-mm 0.5 --slide-mm 1 --steps 40 --save-every 2 --release --video
uv run --frozen python scripts/run_grasp.py --sensor xense_n1 --backend fem --steps 240 --save-every 8 --lift-mm 25 --video
uv run --frozen python scripts/run_grasp.py --sensor xense_n1 --backend mpm --steps 220 --save-every 10 --lift-mm 25 --video
```

- [千觉官网](https://www.xenserobotics.com/zh/product/367/detail/10)给出外形 54.3 × 26.7 × 22 mm、感应面 18 × 33 mm、柔性层厚度范围 2–5 mm、标记密度 100 个/cm²。按投影面积和 1 mm 间距生成 594 个标记，未取得原厂逐点坐标。
- X 为短边，Y 为长边，Z 从粘接面指向接触面。静止厚度按 `5 - 3 (y / 16.5)²` mm 取样，y 以 mm 计，网格条带间线性插值。台架以压头和静止曲面初次接触时的高度为压入零点。台架使用带倒角、后端加宽的简化壳体，感应区靠近 +Y 端。Franka 采用 6 mm 载板。曲线、外壳细节和粘接方式为工程近似，沿用前两款暂定材料。模型没有使用 XenseWS 的几何和标定表。
- [OmniVTA 论文 III-A3](https://arxiv.org/html/2603.19201v1)记录 N1 的 700 × 400 RGB 流。这里按长边竖向输出宽 400、高 700。六个虚拟近场光源按每帧曲面和视线计算反射。仅旧版 `--renderer legacy` 的光源增益与环境色以 [OmniVTA 样例视频](https://mrsecant.github.io/OmniVTA/assets/moive/dataset.mp4) 8 秒处第三行左侧原始触觉视图为外观参考。在 1920 × 1080 帧中取 x=[860,1000)、y=[530,772)，用 7 × 7 中值滤波抑制标记，对可见像素拟合每通道非负照明系数。样例拼图未逐帧注明设备，不能据此确认灯位、曝光、镜头参数或受力响应。光源、模糊和标记大小均可用 `--optics` 调整。
- 同步视频并排显示内相机原图和差分预览 `clip(128 + 3 × (RGB - RGB₀), 0, 255)`。灰色表示没有变化。差分增强只用于显示，存档的 `tactile_rgb` 保留原值。视频帧率与仿真采样间隔按项目约定设置，未复刻硬件时序。

上述 N1 短程实验中，FEM 和 MPM 的保持阶段最低离桌高度分别为 6.23 和 5.47 mm，松开后两侧卸载。台架压入 0.5 mm 时，最大表面交叠分别约 0.106 和 0.368 mm。当前 MPM 的接触结果仍受网格尺度影响。

## 千觉光子 Photon

`xense_photon` 与 `xense_n1` 是两个独立预设。光子使用平面胶和背部渐薄的楔形外壳，长边沿局部 Y。以下命令分别跑台架、同一段形变的 Mitsuba 光追和双指抓取。

```bash
uv run --frozen python scripts/run_bench.py --sensor xense_photon --backend fem --shape sphere --depth-mm 0.3 --slide-mm 0.6 --release --steps 40 --save-every 8 --video --out output/photon-demo
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/photon-demo --renderer pathtrace --spp 128 --out output/photon-trace
uv run --frozen python scripts/run_grasp.py --sensor xense_photon --backend fem --steps 260 --save-every 20 --lift-mm 25 --video
```

- [产品页](https://www.xenserobotics.com/zh/product/367/detail/9) 给出整机 52.8 × 27 × 22 mm、传感区 17.5 × 29.5 mm、柔性层 2–5 mm 和 120 点/cm²。按投影面积布置 627 个黑色标记（约 121.5 点/cm²），未取得原厂点位。
- [千觉 WS 外形 STP](https://docs.xenserobotics.com/en/docs/latest/hardware/sensor-models/) 的 G1-WS 主体顶点包围盒约 52.8 × 27 × 22.015 mm。台架用五个截面近似背部楔形，感应区中心沿长轴偏向窄端 8.88 mm。未证实两型号内部完全相同。双指使用紧凑安装板，保留透明板质量与粘接位置。
- 取 [UniVTAC XenseWS 配置](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/sensors/xensews/xensews_cfg.py) 的 2.168 mm 作为均匀胶厚近似。台架外壳厚端 16.832 mm，透明 PMMA 板暂取 3 mm。材料常数未标定。
- [独立光学配置](src/gentac/optics/xense_photon.json) 暂设 −X 红、+X 绿、−Y 蓝三条矩形侧光源。相机位于粘接面下方 23 mm，朝 +Z。三边的 1 mm 光栅采样网格分别为 27 × 3、27 × 3、15 × 3。支持 raster、pathtrace 和 analytic，无 legacy 标定。图像尺寸按长宽比选取。[DreamTac](https://huggingface.co/datasets/cloudfan/DreamTac) 提供的双指 224 × 224 图像是数据集格式，尚未用实拍校准。
- Photon 台架 MPM 默认 `--particle-mm 0.4 --grid-mm 0.45`，两个参数可以单独覆盖。上述球压轨迹下，FEM 和细化 MPM 的最大几何交叠为 0.070 / 0.119 mm，MPM 两种间距均为 0.65 mm 时交叠为 0.444 mm。
- 双指使用原有求解设置。抬升目标 25 mm，FEM 260 步、MPM 220 步、每 20 步采样，保持阶段最低离桌间隙为 6.10 / 6.73 mm。两组释放后均落桌、双侧卸载。

## 固定台架

`scripts/run_indentation.py` 兼容旧命令，使用与 `scripts/run_bench.py` 相同的入口。默认 FEM、GelSight Mini、球形压头。基础压头为球、立方体和轴向沿 Z 的圆柱。也可用下表中的名称选择复杂压头。原生相机模式下可见支撑桌面，固定外壳直接约束到世界，桌面不参与额外碰撞。`--video` 自动打开相机并生成同步视频。

`--depth-mm` 控制压头的目标压入量，默认 0.5 mm。`--radius-mm` 和 `--hydroelastic-modulus-pa` 分别设置压头名义半径和仅 FEM 可用的 SAP 凝胶接触模量，默认 3 mm 和 2 MPa。`--steps` 和 `--save-every` 控制仿真与采样。每次运行写入独立的 `output/indent-*/`，可用 `--out` 指定目录，已有目录须显式加 `--overwrite` 才能复用。

### 台架接触区细化

`--refine-levels` 控制局部细分次数。GelSight Mini 和 Photon 的台架默认 2 级，其余型号默认 0 级。每级将选中三角形的三条边对半分，邻接面共用边上的新顶点。范围按压头初始偏移、名义半径及 X 向滑动终点的包围框在建场景前确定。力控时只覆盖初始压头范围，压头自由移动后不会自动重划网格。双指入口保持原设置。

- **FEM** 在生成四面体前细化凝胶上表面，局部新增的顶点参与接触求解。远处和底面保留原始输入网格，四面体化仍可能插入额外顶点。
- **MPM** 使用 `--particle-mm` 设置全体粒子的名义采样间距，用 `--grid-mm` 设置全局背景网格的单元边长。两者独立，Mini 缺省均为 0.65 mm。粒子更密会增加材料采样点，网格更细会改变动量交换、接触软化距离和稳定步长。`--refine-levels` 只加密 MPM 的表面读数，不能替代求解精度。建议粒子间距不大于网格边长，单独缩小网格时需检查失载和几何交叠。

下面两条命令分别运行三级 FEM 和细化 MPM。复现旧版 Mini 网格时设置 `--refine-levels 0` 并省略两个 MPM 间距参数。

```bash
uv run --frozen python scripts/run_bench.py --sensor gelsight_mini --backend fem --refine-levels 3 --steps 40 --save-every 4 --slide-mm 0.6 --release
uv run --frozen python scripts/run_bench.py --sensor gelsight_mini --backend mpm --particle-mm 0.45 --grid-mm 0.50 --refine-levels 2 --steps 40 --save-every 4 --slide-mm 0.6 --release
```

`run.json` 的 `refinement` 记录局部范围、细化对象、级数和表面点数，`contact` 记录 FEM 体顶点和四面体数量，或 MPM 粒子数量、两种间距和子步。相机分辨率、标记布局及力图分辨率均独立于网格。比较不同离散精度时，需同时查看实际压入、几何交叠和载荷。

Mini 短程检查中，球头半径 3 mm、目标压入 0.5 mm、横移 0.6 mm、40 步含释放。FEM 在 0 / 2 / 3 级下最大交叠分别为 0.118 / 0.093 / 0.063 mm。MPM 从原始配置改为上例配置后，最大交叠从 0.282 降至 0.198 mm。另用 `--shape line --steps 24 --save-every 6 --offset-mm 1 -1 --slide-mm -0.6` 检查细条，FEM 从 0 级改为 3 级后边缘更清楚，但最大交叠从 0.245 增至 0.304 mm。以上是离散化对比，尚未验证实物接触精度。

### 台架运动与读数

默认 `--control position`，压头由固定基座上的 X/Z 滑动关节做位置控制。`--slide-mm 1` 会在压入并保持 Z 目标后沿 +X 横拖 1 mm，负值沿 −X，默认 0。接触载荷会影响关节的实际位置。滑台等效质量和控制增益是暂定值，记录在 `run.json`。`state.npz` 保存实际压头基准点 `indenter_center_m`、目标基准点 `indenter_target_center_m` 和实际速度 `indenter_velocity_m_s`。

- `state.npz` 包含时序 `surface_xyz_m`、共享三角面索引 `surface_faces`、`marker_id`、`marker_xyz_m` 和 `marker_disp_m`。坐标均为传感器局部坐标，单位为米。标记用同一组重心权重跟踪表面材料点。
- `run.json` 记录材料、挂载、目标深度和诊断结果。`surface_overlap_m` 根据球心到变形后三角表面的最近距离计算，记录与球面的交叠深度。平底压头则以底面网格、边缘及覆盖范围内的顶点估算最大交叠。

### 用已知载荷验证合力与力矩

```bash
uv run --frozen python scripts/run_bench.py --backend fem --control force --force-n 0 0 -0.05 --steps 120 --save-every 2
uv run --frozen python scripts/run_bench.py --backend mpm --control force --force-n 0 0 -0.05 --steps 100 --save-every 2
uv run --frozen python scripts/run_bench.py --control force --shape cylinder --force-n 0.005 0.002 -0.05 --torque-nm 0 0 0.000002 --release --steps 90 --save-every 2
```

力控使用六自由度刚体。每步在压头质心沿传感器 XYZ 施加力（N）和力矩（N·m），向下为负 Z。不能同时指定 `--depth-mm` 或 `--slide-mm`。可用 `--offset-mm` 改变初始位置，用 `--reference-mm` 改变报告力矩的参考点。自由球头受切向力可能滚动，压头也可能滑出凝胶。要确认滑移或扭转，需检查实际运动。非球压头的交叠沿压头局部 Z 估计，大角度倾翻后底面估计不再可靠。

- 默认全场零重力。`--gravity-m-s2 9.81` 从第一步起仅对压头额外施加向下的 mg，质量取 Genesis 实际值。当前暂定 0.02 kg，自重为 0.1962 N。原始形状按均匀几何计算惯量，复杂网格使用同半尺寸立方体近似，质心设在压头基准点。
- 加载段前 30% 平滑施加 Z 力，40% 至 60% 加入 XY 力和三轴力矩，余下 40% 保持。`--load-cycles N` 将保持段替换为 N 个余弦加载周期（满载、零载、满载），动态段不评分。`--release` 把加载段压缩到总时长的前 70%，再用 20% 将命令降为零。自重继续作用，卸载不保证离开凝胶。
- `state.npz` 中 `command_wrench` 是质心处的下发命令。`applied_wrench` 包含自重，力矩为下发力矩加上从参考点指向当前质心的向量与总外力的叉积。第 0 帧为施力前初态。两者与 `contact_wrench` 均按 Fx、Fy、Fz、Mx、My、Mz 排列。另存 `indenter_quat_wxyz` 和 `indenter_angular_velocity_rad_s`，力控没有位置目标。
- 仅在 `quasistatic_mask` 为真时将外载荷作为准静态参考。满载保持时连续 5 个场景步的线速度、角速度、线加速度和角加速度模长须分别低于 0.0001 m/s、0.1 rad/s、0.05 m/s² 和 50 rad/s²。这些是暂定筛选阈值，独立于存档间隔和待验证的接触读数。保持段若漏报接触仍计入误差。`run.json` 的 `stage` 记录阈值、样本数、漏报数、六分量平均误差（凝胶读数减参考值）和 RMSE。无合格样本时误差为 `null`。单步末子步接触力可能有振荡，准静态筛选不能证明瞬时平衡，也不能给出局部力图真值。

台架外壳固定于世界系，传感器原点为凝胶底面中心。Mini、GF225、Photon 和 `lab_white` 的凝胶粘在亚克力板上，N1 仍粘在外壳上。支撑结构通过粘接约束承载，不参与压头碰撞。GelSight Mini 的凝胶尺寸与标记行列数参考 UniVTAC 的 TacEx 配置，外壳几何和材料参数为暂定值。

### 方形白光传感器与实验室贴图

`lab_white` 的独立配置见 [lab_white.json](src/gentac/optics/lab_white.json)。沿用 GelSight Mini 的分层结构，24 × 24 × 4 mm 硅胶粘接在同面积的 4 mm PMMA 板上。板的四条侧边各居中放置一个 22 × 3 mm 的等效矩形发光面，向板内发出等强白光。相机正对接触面，距粘接面 22 mm。默认 [lab_white.png](src/gentac/optics/lab_white.png) 是 800 × 800 的多尺度灰度随机测试场。台架外壳 26 × 26 × 18 mm，含板的背部总厚度为 22 mm，尺寸、灯位、曝光和材料均为暂定值。两种物理渲染器共用本型号配置，未提供 legacy 标定。

```bash
uv run --frozen python scripts/run_bench.py --sensor lab_white --shape star --radius-mm 4.5 --slide-mm 1 --release --camera --out output/white-demo
uv run --frozen python scripts/render_tactile.py output/white-demo --texture ./my_material.png --video
```

第二条命令只重算光学，在新目录保留相同的力、轨迹和几何。`run_bench.py`、`run_grasp.py` 和 `examples/run_experiments.py` 也支持直接传 `--texture`。命令行路径相对当前目录，优先于光学 JSON 的 `texture_path`。如需固定自己的默认图，可在单独的 JSON 写 `{"texture_path":"my_material.png"}`，通过 `--optics` 加载，路径相对此 JSON。

建议使用正方形、无光照烘焙的 sRGB PNG，亦可用 JPEG、BMP 等 Pillow 可读图像。透明区合成到白底，彩色纹理保留颜色。整图铺满静止接触面一次，左上对应最小 X、最小 Y，非方图会拉伸。UV 绑定材料坐标，随形变移动。默认 `texture_srgb: true` 将颜色转为线性反射率再计算照明，线性输入可设为 false。`draw_markers: false` 关闭额外印点，位移面板的跟踪点仅为物理读数。存档记录贴图路径和 SHA-256。

### UniVTAC 形状对照

当前 `--sensor all` 包含五款传感器，14 种压头双后端共 140 组。选择 legacy 时跳过没有标定的 lab_white 和 xense_photon。此前在 Mini、GF225 和 N1 上用 `slide --shape univtac` 运行的 84 组均产生载荷并在末帧卸载，81 组在横滑的 4 个内部采样点均受载。MPM 四面体在 Mini、GF225、N1 分别仅有 3、1、3 个采样点受载。最大几何交叠达到或超过目标压入量的有 15 组，均为 MPM（Mini 2、GF225 12、N1 1）。这些结果用于筛查接触问题，尚无对应实物精度验证。

形状名参考 [UniVTAC 的 14 个接触类别](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/encoder/dataloader.py#L116)。本地未提供对应的 `Bar_*.usd`，下列几何由 GenTac 参数化重建，尺寸与朝向均为实验假设。实验使用固定台架的 Z 向压入和 X 向滑动，未复现 UniVTAC 的夹持旋转轨迹。

| `--shape` | 接触几何 |
| --- | --- |
| `star`、`cross`、`s`、`pacman` | 五角星、十字、S 形、带 72° 缺口的圆盘 |
| `circle_shell`、`cubehole`、`torus` | 平底圆筒、方形通孔方框、圆截面圆环体。前两者的内外尺寸比为 0.56，圆环体管半径为 0.30 R |
| `line`、`doubleslope`、`tetrahedron` | 沿 X 的窄条、沿 X 的双斜面棱、顶点朝下的四面体 |
| `sphere`、`hemisphere`、`cylinder`、`cuboid` | 球、半球、圆柱和长方体。另保留原有正方体 `box` |

R 由 `--radius-mm` 给定。基准点在最低点上方 R 的高度，不一定是质心。基础三形状使用 Genesis 图元，其他形状用同一份闭合三角网格做显示与碰撞，关闭凸化、简化和自动修补。两滑动关节均不允许转动，沿用滑台等效质量。新增网格存档含局部 `indenter_vertices_m`、`indenter_faces` 和实际包围盒尺寸 `indenter_size_m`。曲面初始接触高度与交叠估计在压头朝下的三角面采样，保留中空区。网格交叠按 Z 方向计，球体按径向计。

```bash
uv run --frozen python scripts/run_bench.py --sensor gelsight_mini --backend fem --shape star --radius-mm 4.5 --depth-mm 0.5 --slide-mm 1 --steps 40 --save-every 2 --release --video
uv run --frozen python examples/run_experiments.py slide --shape univtac --sensor all --review
```

批量入口省略 `--shape` 保持原三种图元，`all` 运行全部 15 种，`univtac` 运行表中 14 种。专用对照预设为 R = 4.5 mm、40 步、隔 2 步采样。Mini 和 N1 压入 0.5 mm，GF225 和 Photon 压入 0.3 mm。`slide` 增加 1 mm 横移，`press` 只压入与释放。批处理检查采样峰值压缩力大于 1 µN，释放后末帧合力小于 1 µN。通过只表示产生及解除载荷。尖端、窄边或小孔可能接近网格尺度，需结合几何交叠和形变读数判断可信度。

`--review` 需要两个后端，自动记录原生相机并在 `video/` 下生成带章节的 MP4、每款传感器的接触图和 `contacts.csv`。也可以用 `scripts/render_review.py <manifest.json> --shape-report` 从已有台架清单导出。接触图选择各后端自己的峰值帧，将原始点载荷的压缩分量按压头局部 XY 分到覆盖 ±1.25 R 的 36 × 36 网格，逐图平方根映射。右图为相机中央区域三倍差分。视频按同一仿真步对齐。CSV 中 `closest_loaded_radius_mm` 只统计载荷模长超过 1 µN 的点，`overlap_ge_target` 标记最大几何交叠达到目标压入量的工况，便于筛查。橙红色数字表示交叠达到目标值。`slide_samples` 统计目标 X 严格处于起止位置之间的采样帧，`loaded_slide_samples` 统计其中压缩合力超过 1 µN 的帧。两者不等提示横移中存在弱接触或失载。

## Franka 双指实验

```bash
uv run --frozen python scripts/run_grasp.py --backend fem --sensor gelsight_mini --video
uv run --frozen python scripts/run_grasp.py --backend mpm --sensor gf225 --camera
uv run --frozen python scripts/plot_indentation.py output/<grasp-run-id> --combined
```

使用 Genesis 自带的 Franka Panda 关节模型。两块凝胶的 +Z 均指向夹爪中间，外壳随左右指运动。为容纳传感器，指端采用紧凑安装板。机械臂接近、合指、抬升、保持、松开，方块由场景接触求解。用 `--lift-mm` 设置目标抬升量，`--compression-mm` 设置单侧目标压入量。控制目标和实际物体位移可不同。手指载体厚度上限 6 mm，GF225 和 N1 使用缩短的安装板。机械臂模型的碰撞关闭，方块与凝胶和支撑面接触。凝胶粘接约束驱动材料随动，上一仿真步的接触力和力矩显式施加给手指，存在一步延迟，未模拟外壳和胶层的完整动力学。

台架 FEM 的 2 MPa 接触模量在抓取中曾引起瞬时弹飞，抓取默认使用暂定的 35 kPa 和每轴 9 个初始表面节点。默认每侧目标压入量为 FEM 厚度的 20%、MPM 厚度的 30%。抓取时 FEM 凝胶使用场景重力，MPM 凝胶关闭自重，两者的自由方块都受重力作用。若要比较同一压入目标，可显式传入相同的 `--compression-mm`、`--lift-mm`、`--steps`。

- 根目录 `state.npz` 保存时间、关节位置、物体位姿和可选原生相机图像。左右指的 `left/`、`right/` 分别保存传感器局部读数、传感器世界位姿和独立的 `run.json`。可对单侧目录执行离线重渲染。
- `--camera` 仅记录场景相机，`--video` 同时输出 `combined-video/grasp-combined.mp4`。已经使用 `--video` 时无需再执行绘图命令。
- 核对保持阶段两侧法向载荷、物体相对桌面的高度及释放后的轨迹。仅有瞬时高度峰值不能判定抓取成功。根目录 `run.json` 的 `grasp_succeeded` 要求保持期至少三个采样、方块最低点持续离桌、两侧都有压缩载荷且最高位置未大幅超过目标。`release_succeeded` 还要求末帧回到桌面附近且两侧卸载。阈值与实际读数均保存在报告内。这是工程判据，不能证明无滑移或实物抓取成功。

### 已验证的短程抓取

以下配置均观察到双侧持续受力、方块离桌和释放后落回桌面。两种 MPM 传感器使用同一条抬升轨迹，FEM 的两组轨迹不同。这些命令用于复现功能检查，不能据此比较后端精度。

```bash
uv run --frozen python scripts/run_grasp.py --backend fem --sensor gelsight_mini --steps 290 --surface-grid 7 --lift-mm 25 --save-every 6 --video
uv run --frozen python scripts/run_grasp.py --backend fem --sensor gf225 --steps 300 --surface-grid 9 --lift-mm 45 --compression-mm 0.4 --video
uv run --frozen python scripts/run_grasp.py --backend mpm --sensor gelsight_mini --steps 220 --lift-mm 25 --save-every 10 --video
uv run --frozen python scripts/run_grasp.py --backend mpm --sensor gf225 --steps 220 --lift-mm 25 --save-every 10 --video
```

## 批量对照实验

```bash
uv run --frozen python examples/run_experiments.py press --sensor gelsight_mini
uv run --frozen python examples/run_experiments.py slide --sensor gf225 --shape box --video
uv run --frozen python examples/run_experiments.py grasp --backend fem --sensor all
```

`press` 对球、立方体和圆柱各压入 0.3 mm 后释放，`slide` 在相同深度增加 0.6 mm 横拖，`grasp` 运行自由方块抓取。默认比较两种后端和 GelSight Mini。用 `--backend`、`--sensor` 和台架的 `--shape` 选单项或 `all`。每组工况在独立进程运行，输出放在同一个 `output/comparison-*/` 下，`summary.json` 记录各次命令参数、退出状态和读数摘要。每项的 `exit_code` 表示进程状态，`passed` 表示是否完成运行并通过相应检查。抓取还要求抬升与释放均达标。任一项失败时，批处理会在其余实验完成后以非零状态退出。批量运行 MPM 抓取在 CPU 上耗时较长。

## 多工况检查视频

用 `scripts/render_review.py` 把带有 Genesis 原生相机和触觉 RGB 的运行目录合成一个带章节的 MP4。需要带 libx264 的 FFmpeg 和中文字体（冬青黑体、Noto Sans CJK 或微软雅黑）。将下面的示例保存为 `output/manifest.json`，按实际目录调整路径。路径相对于清单，数组顺序就是播放顺序。

```json
[
  {"sensor":"gelsight_mini","mode":"slide","shape":"box","runs":["box-fem","box-mpm"]},
  {"sensor":"xense_n1","mode":"grasp","shape":"mpm","runs":["n1-grasp-mpm"]}
]
```

```bash
uv run --frozen python scripts/render_review.py output/manifest.json --out output/review
```

台架用 `--camera --release` 录制，同一章按 FEM、MPM 排列，采样步、时间、目标轨迹及力图尺寸须一致。`mode` 选 `press` 或 `slide`，`shape` 填该章实际使用的[压头名](#univtac-形状对照)。抓取用 `grasp`，每章指定一个后端和一个含左右指的运行目录，片尾最多汇总十组。台架每章最多 80 个采样点，抓取最多 110 个。所有读数使用传感器原点作为力矩参考点。

输出为 `GenTac-review.mp4` 和记录时间及来源的 `index.json`。每个采样点至少展示一帧，部分阶段慢放，实际仿真时间见画面右上角。同一章上下两行按分量共用量程。力矩阵显示传感器 XYZ 分量（mN/格），六维力显示 N 和 N·mm。内相机差分以灰色表示无变化，显示相对首帧的三倍有符号 RGB 差值。

### 光栅化与路径追踪对照视频

对同一份带场景相机的台架记录分别运行两次 `scripts/render_tactile.py`，依次选择 `--renderer raster` 和 `--renderer pathtrace --spp 64`。在独立的清单中按此顺序列出两个结果目录，所有章节都加上 `"comparison":"optics"`。再用上面的 `scripts/render_review.py` 合成。

```json
[
  {"comparison":"optics","sensor":"gelsight_mini","mode":"slide","shape":"box","runs":["mini-raster","mini-pathtrace"]}
]
```

每章上排为光栅化，下排为路径追踪，两排均显示内部 RGB 和相对首帧的三倍差分。两侧显示同一时刻的场景、法向力图、表面、标记与六维力。渲染前检查两路的物理后端、采样、网格、标记、接触读数、场景帧和光学设计是否一致。

## 早期位移约束原型

原型入口继续提供 UV 点阵渲染和四种形状的演示。它用解析形状指定受压点的位移，用于查看早期渲染和同步输出。

```bash
uv run --frozen python examples/displacement_indentation.py --shape all
uv run --frozen python examples/displacement_indentation.py --shape sphere --depth-mm 0.8 --vis --show-indenter
```

`--depth-mm` 是从凝胶静止表面量起的压入量。相机默认只拍凝胶，`--show-indenter` 会在画面中显示压头。

每种压头的输出位于 `output/<shape>/`，也可以通过 `--out` 指定目录。

- `rgb_*.png` 是按仿真步编号的相机帧。
- `summary.png` 并排显示压入前和压入后的 RGB。
- `state.npz` 保存与 RGB 对齐的 `step`、`time_s`、`indenter_tip_z`、相机原始 `depth` 和顶面位移 `top_disp`，以及网格静止位置 `rest`、末帧位置 `pos` 和顶面索引 `top_rest_idx`。长度单位为米。

## 查看固定台架结果

把运行结束时打印的目录传给绘图脚本。绘图直接读取 `state.npz`，也支持已有的固定台架结果。

```bash
uv run --frozen python scripts/plot_indentation.py output/<run-id>
uv run --frozen python scripts/plot_indentation.py output/<run-id> --video
uv run --frozen python scripts/plot_indentation.py output/<run-id> --frame 10 --texture ./pattern.png
```

将命令中的 `<run-id>` 替换为实际目录名。默认使用最后一个采样帧。`--frame` 是从零开始的采样索引，支持负数。每帧生成独立的 `plots-step-*/` 目录，已有同名目录时报错。

- `diagnostics.png` 显示压陷、标记位移、压头交叠的时序及选中帧的位移场。
- `simulation.png` 左侧显示三维凝胶和压头，右侧显示俯视位移场。颜色表示下沉量，箭头为放大 20 倍的标记面内位移。各帧共享色标和视野。
- `indentation.mp4` 由 `--video` 启用，需在 PATH 上安装 FFmpeg。视频用上述视图按 10 FPS 播放所有采样帧，画面显示实际仿真时间。
- `texture.png` 默认直接比较静止与所选帧的内相机 RGB。显式传入 `--texture` 时，改为显示俯视 UV 贴图诊断。图像上边对应传感器 +Y，区别于内相机的向下 +Y。

### Genesis 外部相机与内部触觉相机

```bash
uv run --frozen python scripts/run_indentation.py --camera
uv run --frozen python scripts/plot_indentation.py output/<run-id> --camera-texture
uv run --frozen python scripts/plot_indentation.py output/<run-id> --combined
```

`--camera` 将 Genesis 外部调试相机的 RGB 与凝胶表面状态在同一仿真步保存到 `state.npz`。`--camera-texture` 使用 FFmpeg 生成 `genesis-and-texture.mp4` 及静态预览。左侧是相机画面，右侧默认是相同采样步的 `tactile_rgb`，保留相机图像方向，不附加散点。显式指定 `--texture` 或跳过内相机时，右侧为几何诊断视图。

`--combined` 将 Genesis 相机和内相机 RGB 放在上排，表面三维重建和俯视位移图放在下排，合成为一个同步视频 `combined-video/indentation-combined.mp4`。同样支持 `--texture`。同步视频的标记箭头倍率按全程最大面内位移确定并显示在标题中，避免大位移时遮挡。重复生成同一组图或视频时需显式加 `--overwrite`，不会改写原始仿真数据。

## 接触力图与六维力

```bash
uv run --frozen python scripts/run_indentation.py --offset-mm 1 2 --slide-mm 1 --release --steps 150 --save-every 5 --force-resolution 48 36 --reference-mm 0 0 4.5
```

`--offset-mm X Y` 设置压头起始中心的平面偏移。横拖距离相对于压头起始中心。无释放时起始间隙为 0.1 mm。加 `--release` 后，起止间隙均为 1 mm 以避开 MPM 网格的影响范围，前 70% 的时间完成压入和可选横拖，随后 20% 抬回初始高度，最后 10% 保持。采样间隔应足够小以覆盖受载阶段。

- `contact_force_map_n` 的形状为 (帧数, 高, 宽, 3)。`--force-resolution 宽 高` 默认 32 × 24，独立于相机。每格累加作用在凝胶上的力，单位 N。按传感器 +X、+Y、+Z 排列，向底面压缩为负 Z。网格覆盖静止凝胶的 XY 范围，列沿 +X，行沿 +Y。按当前接触位置归格，越界点计入边缘格。没有接触时全零。
- N1 额外导出 `contact_surface_force_map_n`，按静止曲面网格行中心的 X 切向、纵向切向、朝外法向排列。`contact_surface_basis` 为每行的 3 × 3 正交基，行向量用传感器 XYZ 表示。应先转回 XYZ 再跨行求和。六维力始终从原始接触点和力计算。
- `contact_wrench` 每帧依次给出 Fx、Fy、Fz（N）和 Mx、My、Mz（N·m）。`--reference-mm X Y Z` 指定传感器系参考点，默认凝胶底面中心 (0, 0, 0)，按米保存为 `wrench_reference_m`。力矩直接累加每个接触点相对参考点的位置与力的叉积，不受网格分辨率影响。
- 第 i 帧的接触点用 `a, b = state["contact_offsets"][i:i+2]` 定位，读取 `contact_points_m[a:b]` 和 `contact_forces_n[a:b]`。点是 SAP 三角形与四面体相交区域的质心或 Legacy 发生动量交换的 MPM 网格节点，随接触变化，没有稳定材料 ID。
- 每个采样步取最后一个物理子步的 SAP 接触冲量或 Legacy 碰撞前后节点的动量变化，转到传感器系后除以该后端的子步时长。它表示该子步内的平均力，未跨采样间隔做平均。读取依赖 Genesis 1.4.6 内部字段，升级时需重新核对。材料、滑台和接触参数尚未标定，纯压入也可能出现横向力波动。

## GelSight Mini 的支撑板与侧入光

从接触面向内依次为反射涂层、4.5 mm 硅胶、4 mm 亚克力板和相机侧空气。板与硅胶在 `z = 0` 直接粘接，没有空气夹层。板的平面尺寸随凝胶，为 25.25 × 20.75 mm。板背面与简化外壳前端同在 `z = −4 mm`。外壳固定到台架或指端，沿用实心外形，内部光学场景省略壳体，相机位于 `z = −20 mm`，朝向 +Z。

[支撑板定义](src/gentac/sensor.py) 的 `HousingSpec.plate` 同时决定机械装配和光学界面。板按刚体处理，忽略弯曲。Franka 每指把板与外壳装在同一刚体上，合并质量和惯量，按板厚补偿手指开度。板密度暂取 1180 kg/m³，每侧约 2.47 g。旧存档重渲染只能更新光学结果，复核装配需要重新运行物理仿真。

台架和双指各侧的 `run.json` 在 `surface_diagnostics` 中记录粘接面相对支撑板的最大三维偏移 `max_bond_displacement_m` 与最大法向偏差 `max_bond_normal_error_m`。两者分别在全部采样帧和底面顶点上取最大值，单位为米。它们包含求解器约束更新和 MPM 表面重建误差，不能直接解释成材料脱胶。

层次和侧入光参考 [OptiSense 图 9](https://arxiv.org/html/2504.14739v1#S7.F9)，颜色相对位置参考 [拆机图 2.1(b)](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/ErikHelmut/msc_erik_forceful_umi.pdf#page=15)。按球压图的颜色梯度选定传感器坐标朝向。红光在 −Y、蓝光在 +Y，两者发光面均为 21 × 3 mm，绿光在 +X，发光面为 17 × 3 mm。三块等效矩形光源居中贴合板侧面，水平向内发光。板厚、材料参数、发光面积和强度均为暂定值。

用同一次台架形变对比默认光栅和光追：

```bash
uv run --frozen python scripts/run_bench.py --sensor gelsight_mini --backend fem --shape sphere --steps 40 --save-every 4 --slide-mm 0.6 --release --camera --out output/mini-plate-demo
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/mini-plate-demo --renderer pathtrace --spp 256 --out output/mini-plate-trace
```

## GF225 等效荧光发光面

[GF225 配置](src/gentac/optics/gf225.json) 参考[纬钛专利的候选光路](https://patents.google.com/patent/CN121631958A/zh)，量产型号的内部参数尚未核实。沿用 27 × 29 × 2 mm 的仿真凝胶和一层 15 × 15 的黑色标记贴图。透明硅胶与 3 mm 厚 PMMA 板直接粘接，板固定到外壳。Franka 指端使用简化载板，计入 PMMA 的质量和安装偏移。

三条矩形发光面覆盖板的整个对应侧壁，−X 红、+X 蓝、−Y 绿，从侧面向板内发光。+Y 保留透明板与空气的界面。光强由各边的 `rgb` 直接给出，表示受激后出射光的相对强度。省略激发光源、波长转换及额外的白光贡献。两种物理渲染器读取同一套发光面。

直接指定展开后的虚拟相机位于 (0, 0, −24 mm)，朝向 +Z。默认 `mirror_y: true` 保留单次平面反射的图像翻转，画面向右为 +X，向下为 −Y。RGB、深度、法线图和标记像素坐标同步翻转，三维读数保留传感器坐标。若实机输出已校正，可用 `--optics` 设置 `{"mirror_y":false}`。未建模镜面损耗或遮挡，板厚、虚拟机位、颜色顺序和强度均为假设。

```bash
uv run --frozen python scripts/run_bench.py --sensor gf225 --backend fem --shape box --depth-mm 0.3 --slide-mm 0.6 --release --steps 40 --save-every 8 --out output/gf225-box
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/gf225-box --renderer pathtrace --spp 64 --out output/gf225-box-pt
```

## 内部触觉相机

默认使用 `raster`。每款传感器有独立的光学设计文件，选择传感器时加载对应的灯位、强度、涂层、介质和相机，不会加载标定背景、查色表或神经网络。表中的 LED 布局、等效透明层厚度、折射率及曝光均为建模假设，尚未通过拆机或实物标定。

| 传感器配置 | 余弦 LED | 空气界面 Z | 折射率 | 涂层粗糙度 α | 曝光增益 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GelSight Mini](src/gentac/optics/gelsight_mini.json) | 3 个矩形 | −4 mm | 1.49 / 1.41 | 0.45 | 2.8 |
| [GF225](src/gentac/optics/gf225.json) | 3 个等效荧光面 | −3 mm | 1.49 / 1.42 | 0.52 | 3.5 |
| [千觉光子](src/gentac/optics/xense_photon.json) | 3 个矩形 | −3 mm | 1.49 / 1.41 | 0.45 | 3.0 |
| [实验室白光](src/gentac/optics/lab_white.json) | 4 个白光矩形 | −4 mm | 1.49 / 1.41 | 0.48 | 3.0 |
| [千觉夸克 N1](src/gentac/optics/xense_n1.json) | 6 | −7 mm | 1.40 | 0.48 | 2.6 |

在台架、Franka、批量实验和离线重渲染中可使用以下选项。光学选项与 FEM / MPM 独立，`--renderer legacy` 和 MPM 的 Legacy 接触耦合器是两件事。

- `--renderer raster` 从变形接触面向相机投影，按 Snell 定律穿过平面界面。光栅化后在选中三角形内重新计算折射射线交点、平滑法线及材料坐标。Mini、GF225、Photon 和 `lab_white` 按矩形发光面的实际尺寸做等面积中点积分，计算板到凝胶的折射和立体角变化，自遮挡用直线近似。N1 使用点源近似。统一计算余弦发射、距离平方反比、入射余弦、网格自遮挡、Beer 消光及 Fresnel 透射。只计算直达光。曲面折射投影的三角形边界以直线近似。
- `--renderer pathtrace --spp 64` 使用可选 Mitsuba 3 的 CPU scalar_rgb 和 volpath。真实几何为变形网格，Mini、GF225、Photon 和 `lab_white` 使用板侧矩形面光源、有限尺寸板和随形变更新的硅胶侧壁，N1 使用有限圆盘，照明包含介质内各向同性散射、吸收、介电界面折射与多次反射。默认每像素 8 条路径、最大深度 8、固定随机种子，低采样率会产生噪声和亮点。通过 `uv run --frozen --extra pathtrace` 启用，缺少依赖时显式报错。
- `--renderer legacy` 恢复上版预设。Mini 使用 Taxim 背景与多项式，GF225 使用 ViTai 背景与四层网络，N1 使用 [旧版拟合灯光](src/gentac/optics/xense_n1_legacy.json)。参见[光学资产来源](src/gentac/calibration/README.md)。
- `--renderer analytic` 使用旧版方向光和 Blinn–Phong，可通过 `examples/near_field_leds.json` 改用旧版近场灯。旧配置中的方向光、环境光和 Phong 参数会选中这条路径。

同一个传感器的两种物理渲染器使用该型号自己的参数。Mini、GF225、Photon 和 `lab_white` 的 `edge_lights` 按板边、宽、高与相对强度定义。N1 仍使用单一均匀介质，省略侧壁，LED 位于介质中。各型号均省略真实多层涂层和完整镜头组。非矩形 LED 的 `position_m`、`axis` 使用传感器坐标，`rgb` 为轴向 10 mm 处的相对照度，`order` 为 1。`absorption_m_inv`、`scattering_m_inv` 以 m⁻¹ 计。涂层用 Lambert 漫反射与理想导体 GGX 混合，`gloss` 表示镜面面积比例，设为 0 可关闭。标记和反射层共用随凝胶运动的材料 UV。

### Raster 面光源采样

Mini、GF225、Photon 和 `lab_white` 默认沿发光面的宽、高分别按 1 mm 间距向上取整，每格取中心点，整块发光面的功率均分到所有采样点。Mini 三边为 21 × 3、17 × 3、21 × 3，GF225 为 29 × 3、29 × 3、27 × 3，`lab_white` 四边均为 22 × 3。每边的实际点数保存在 `run.json` 的 `tactile_camera.edge_grids_wh`。采样越密耗时越长。Mitsuba 仍使用连续矩形发光面，采样由 `--spp` 控制。

用 `--optics` 传入包含以下任一设置的 JSON 文件，适用于台架、双指与离线重渲染。

- `{"edge_sample_pitch_m":0.002}` 将最大间距调到 2 mm，适合快速预览。
- `{"edge_samples_wh":[15,2]}` 将每块发光面固定为宽 15 列、高 2 行。固定点数优先于间距，设为 `null` 可恢复自动计算。用 `[3,2]` 复现原版。

### 更换光照或重新生成视频

```bash
uv run --frozen python scripts/render_tactile.py output/<run-id> --renderer raster --video
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/<run-id> --renderer pathtrace --spp 64
uv run --frozen python scripts/run_bench.py --sensor gf225 --renderer legacy
uv run --frozen python scripts/run_grasp.py --sensor xense_n1 --renderer raster --video
```

`render_tactile.py` 读取台架、双指根目录或单指目录。生成新目录，保留原始力和几何。生成同步视频要求原存档有 Genesis 相机帧。绘图入口只读取已保存的 RGB。使用 `--optics 文件.json` 覆盖所选型号的部分设置。两种物理渲染器之间以显式 CLI 选择优先。贴图路径相对于配置文件，左上对应最小 X、最小 Y。贴图已含标记时设 `texture_has_markers` 为 true。实际设置写入 `run.json`。

相机默认按静止面的折射投影自动选取视场，可指定 `focal_length_px`。支持 `blur_sigma_px`、径向畸变 `radial_k1` 和 `radial_k2`、曝光增益 `exposure`、白平衡 `white_balance` 和幂律 `gamma`。把 `full_well_e` 设为正值启用泊松散粒噪声，可另设以电子数计的 `read_noise_e`。路径追踪可设置 `aperture_radius_m` 与 `focus_distance_m` 启用薄透镜。几何与标记仍记录中心光线投影，未对光圈和随机路径做平均。

### 实拍光学对照

```bash
uv run --frozen python scripts/compare_optics.py /path/to/dataPack.npz --sensor gelsight_mini --order bgr --radius-mm 2.35 --pitch-mm 0.0295
```

输入包含无标记背景 `f0`、接触图 `imgs`、像素圆心 `touch_center`（X、Y）与半径 `touch_radius`。图像按 0–255 计。依实测填写球半径和每像素毫米数。物理渲染在静止平面上构造理想球冠网格，按像素间距估算近轴焦距，用折射射线反投影圆心。受压图和无载图都来自渲染器，渲染不读取实拍背景。仅对标注圆内计算原始 RGB 误差 `mae`、相对各自背景的增量误差 `delta_mae`、无变化基线 `flat_mae` 和增量相关系数。不覆盖凝胶力学或标记位移。旧版 `--renderer legacy` 使用理想球面法线与实拍背景。

Mini 标定包 24 帧、假设球半径 2.35 mm、0.0295 mm/px 的检查结果如下。MAE 单位为 8 位 RGB 数值，零变化基线的增量 MAE 为 30.01。本批图用于选择分层模型的灯位朝向，不能作为独立验证。分层光追在 8 spp 下增量误差高于零变化基线。旧 Taxim 模型使用同源标定数据。两份 640 × 480 标定包重复，GF225 和 N1 仍缺独立配对数据。

| 模式 | RGB MAE | 增量 MAE | 增量相关系数 |
| --- | ---: | ---: | ---: |
| 分层 raster（原 3 × 2 采样） | 70.03 | 21.25 | 0.685 |
| 分层 pathtrace，8 spp | 52.18 | 36.24 | 0.297 |
| 旧单层 raster | 57.27 | 24.50 | 0.558 |
| 旧单层 pathtrace，8 spp | 55.03 | 28.14 | 0.299 |
| legacy，Taxim | 20.23 | 20.23 | 0.732 |

### 读数

- `tactile-preview.png` 并排显示初始与末帧的触觉 RGB。释放工况还会加入抬升前的采样帧。单指预览会加入峰值压缩力帧。相机投影发生重叠时，按深度选择最近三角形，涉及的帧记录在 `z_buffer_frames`。
- `state.npz` 中的 `tactile_rgb`、`tactile_depth_m`、`tactile_depth_delta_m` 和 `tactile_normal` 共享像素坐标和采样步。深度是相机轴向距离，视野内没有表面的像素用 NaN 表示。法线朝向相机，以传感器系表达。`tactile_normal` 为三角面法线，`tactile_shading_normal` 为中心光线处的平滑法线。
- `tactile_marker_uv_px` 和 `tactile_marker_disp_px` 保存同一相机下的标记坐标和位移。相机参数记录在 `run.json`。
