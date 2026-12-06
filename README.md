# GenTac

基于 Genesis 1.4.6 的视触觉仿真。固定台架以 GelSight Mini 的公开仿真配置为尺寸参考，通过原生 FEM + SAP 接触求解球形压头和凝胶的相互作用。默认同步输出三维表面、深度、触觉 RGB、标记轨迹、三分量接触力图和六维力。

## 目录结构

- `src/gentac/` 存放可导入的仿真、传感器定义和读数代码。
- `scripts/` 存放日常运行的 CLI 入口。
- `examples/` 存放固定示例及其运行命令。
- `tests/` 预留给自动化测试。

## 固定台架

需要 Python 3.12–3.14 和 uv，固定台架使用 CPU。

```bash
uv sync --frozen --python 3.12
uv run --frozen python scripts/run_indentation.py
```

`--depth-mm` 控制压头的目标压入量，默认 0.5 mm。`--radius-mm` 和 `--hydroelastic-modulus-pa` 分别设置球半径和 SAP 凝胶接触模量，默认 3 mm 和 2 MPa。`--steps` 和 `--save-every` 控制仿真与采样。每次运行写入独立的 `output/indent-*/`，可用 `--out` 指定目录，已有目录须显式加 `--overwrite` 才能复用。

压头由固定基座上的 X/Z 滑动关节做位置控制。`--slide-mm 1` 会在压入并保持 Z 目标后沿 +X 横拖 1 mm，负值沿 −X，默认 0。接触载荷会影响关节的实际位置。滑台等效质量和控制增益是暂定值，记录在 `run.json`。`state.npz` 保存实际球心 `indenter_center_m`、目标球心 `indenter_target_center_m` 和实际速度 `indenter_velocity_m_s`。

- `state.npz` 包含时序 `surface_xyz_m`、共享三角面索引 `surface_faces`、`marker_id`、`marker_xyz_m` 和 `marker_disp_m`。坐标均为传感器局部坐标，单位为米。标记用同一组重心权重跟踪表面材料点。
- `run.json` 记录材料、挂载、目标深度和诊断结果。`surface_overlap_m` 根据球心到变形后三角表面的最近距离计算，记录各采样时刻凝胶与理想球面的交叠深度。

台架采用平板凝胶和刚性块状外壳。外壳固定于世界系，顶面为传感器的 `z = 0`，凝胶底面粘接到外壳 link。当前外壳只通过粘接约束支撑凝胶，外壳碰撞关闭。GelSight Mini 的凝胶尺寸与标记行列数参考 UniVTAC 的 TacEx 配置，外壳几何和材料参数为暂定值。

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

- `diagnostics.png` 显示压陷、标记位移、球面交叠的时序及选中帧的位移场。
- `simulation.png` 左侧显示三维凝胶和球形压头，右侧显示俯视位移场。颜色表示下沉量，箭头为放大 20 倍的标记面内位移。各帧共享色标和视野。
- `indentation.mp4` 由 `--video` 启用，需在 PATH 上安装 FFmpeg。视频用上述视图按 10 FPS 播放所有采样帧，画面显示实际仿真时间。
- `texture.png` 在传感器 XY 平面俯视比较静止和变形贴图。默认使用棋盘格。指定图片时，图像上边对应传感器的 +Y 方向。每个表面三角形携带从静止位置计算的 UV，绘图时用变形后的顶点插值。该图显示面内形变，三维高度变化可在仿真网格图和压陷图中查看。

### Genesis 相机与贴图对照

```bash
uv run --frozen python scripts/run_indentation.py --camera
uv run --frozen python scripts/plot_indentation.py output/<run-id> --camera-texture
uv run --frozen python scripts/plot_indentation.py output/<run-id> --combined
```

`--camera` 将 Genesis 外部调试相机的 RGB 与 FEM 网格状态在同一仿真步保存到 `state.npz`。`--camera-texture` 使用 FFmpeg 生成 `genesis-and-texture.mp4` 及静态预览。左侧是相机画面，右侧是接触区域贴图与真实位移比例的标记。可以加 `--texture` 替换默认棋盘格。

`--combined` 将 Genesis 相机和材质贴图放在上排，FEM 三维重建和俯视位移图放在下排，合成为一个同步视频 `combined-video/indentation-combined.mp4`。同样支持 `--texture`。

## 接触力图与六维力

```bash
uv run --frozen python scripts/run_indentation.py --offset-mm 1 2 --slide-mm 1 --release --steps 150 --save-every 5 --force-resolution 48 36 --reference-mm 0 0 4.5
```

`--offset-mm X Y` 设置起始球心的平面偏移。横拖距离相对于起始球心。加 `--release` 后，前 70% 的时间完成压入和可选横拖，随后 20% 抬回初始高度，最后 10% 保持。采样间隔应足够小以覆盖受载阶段。

- `contact_force_map_n` 的形状为 (帧数, 高, 宽, 3)。`--force-resolution 宽 高` 默认 32 × 24，独立于相机。每格累加作用在凝胶上的力，单位 N。按静止平板的两条切向 +X、+Y 和法向 +Z 排列，压缩为负 Z。网格覆盖静止凝胶的 XY 范围，列沿 +X，行沿 +Y。按当前接触位置归格，越界点计入边缘格。没有接触时全零。
- `contact_wrench` 每帧依次给出 Fx、Fy、Fz（N）和 Mx、My、Mz（N·m）。`--reference-mm X Y Z` 指定传感器系参考点，默认外壳顶面中心 (0, 0, 0)，按米保存为 `wrench_reference_m`。力矩直接累加每个接触点相对参考点的位置与力的叉积，不受网格分辨率影响。
- 第 i 帧的接触点用 `a, b = state["contact_offsets"][i:i+2]` 定位，读取 `contact_points_m[a:b]` 和 `contact_forces_n[a:b]`。点是 SAP 三角形与四面体相交区域的质心，随接触变化，没有稳定材料 ID。
- 每个采样步取最后一个物理子步的 SAP 接触冲量，转到传感器系后除以子步时长 0.001 s。它表示该子步内的平均力，未跨采样间隔做平均。读取依赖 Genesis 1.4.6 内部字段，升级时需重新核对。材料、滑台和接触参数尚未标定，纯压入也可能出现横向力波动。

## 内部触觉相机

```bash
uv run --frozen python scripts/run_indentation.py --optics examples/optics.json
uv run --frozen python scripts/render_tactile.py output/<run-id> --optics examples/optics.json
```

默认开启内部相机，`--no-tactile-camera` 可跳过成像。外部调试相机仍由 `--camera` 单独控制。第二条命令读取已有运行目录，在独立目录保存更新后的完整结果，不启动 Genesis。旧运行中缺少的力读数无法通过重渲染补回。

复制 `examples/optics.json` 即可修改光学参数，缺省字段使用内置值。

- `texture_path` 为贴图路径，相对路径从 JSON 文件所在目录解析。默认底纹由程序生成。图片左上角对应最小 X、最小 Y，向右为 +X、向下为 +Y，与内部相机一致。黑点按静止 marker 位置绘入同一张材质贴图，再按变形表面的材料坐标采样。已带黑点的图片可设置 `"texture_has_markers": true`，此时需要自行确保图中黑点与数值布局吻合。
- `ambient_rgb`、`diffuse_rgb`、`specular_rgb` 设置环境光、漫反射和镜面反射，`shininess` 是 Blinn–Phong 高光指数。每盏方向光的 `direction` 从表面指向光源，`rgb` 是三通道强度。配置保存在 `run.json` 的 `tactile_camera.settings`，外部贴图另记 SHA-256。
- `width_px`、`height_px` 为图像尺寸，`standoff_m` 为相机到凝胶底面的距离，`marker_diameter_m` 为静止圆点直径。

内部相机读取每个采样步的 FEM 接触面，从凝胶背侧用针孔模型投影。默认分辨率 320 × 240，使用三方向 RGB 照明近似和随表面变形的圆点。当前模型直接观察反光层，省略凝胶折射和外壳光路，光学参数尚未标定。

- `tactile-preview.png` 并排显示初始与末帧的触觉 RGB。释放工况还会加入抬升前的采样帧。
- `state.npz` 中的 `tactile_rgb`、`tactile_depth_m`、`tactile_depth_delta_m` 和 `tactile_normal` 共享像素坐标和采样步。深度是相机轴向距离，视野内没有表面的像素用 NaN 表示。法线朝向相机，以传感器系表达。
- `tactile_marker_uv_px` 和 `tactile_marker_disp_px` 保存同一相机下的标记坐标和位移。相机参数记录在 `run.json`。
