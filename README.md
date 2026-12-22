# GenTac

GenTac 用 Genesis 1.4.6 模拟固定台架和 Franka 双指接触。**先存物理状态，再按需要渲染**。材质、灯光和相机可反复调整，改变传感器几何、力学参数或动作时重新仿真。

## 快速开始

在仓库根目录使用 Python 3.12–3.14 和 uv。先运行 `uv sync --frozen --python 3.12` 并激活环境（macOS / Linux 用 `source .venv/bin/activate`）。视频需要 PATH 上的 FFmpeg。Genesis 默认用 CPU，第一次编译内核可能较慢。

```bash
python scripts/sim_press.py --motion slide --out output/slide01
python scripts/render_tactile.py output/slide01
python scripts/render_physics.py output/slide01
python scripts/review.py output/slide01
```

第一条命令只保存物理数据。后面三条彼此独立，Review 可直接读取存档和光学结果，不需要先生成其他 MP4。只想一键运行全流程可执行 `python examples/02_sliding.py`。更多流程见 [11 个完整示例](examples/README.md)。

| 入口 | 用途 |
| --- | --- |
| [sim_press.py](scripts/sim_press.py) | 固定台架下压、滑动、扭转或力控 |
| [sim_grasp.py](scripts/sim_grasp.py) | Franka 接近、闭合、抬升、保持和释放 |
| [render_tactile.py](scripts/render_tactile.py) | 内部相机独立光学计算、纯 RGB 视频和深度等数组 |
| [render_physics.py](scripts/render_physics.py) | 从状态回放场景或导出指定物理量 |
| [review.py](scripts/review.py) | 组合检查、多组对照或拼接已有视频 |
| [interactive.py](scripts/interactive.py) | 在线调试，保留键盘和 Python 控制 |
| [eval_optics.py](scripts/eval_optics.py) | [实拍球压光学对照](#实拍光学对照) |

每个脚本可加 `--help`。仿真省略 `--out` 时在 `output/` 下生成带时间戳的目录。相对路径以命令执行目录为准，配置文件中的相对资产路径以该文件所在目录为准。已有结果默认拒绝覆盖。仿真使用 `--overwrite` 会替换整次实验和其下游结果，建议换新目录。渲染仅覆盖所选渲染目录或文件。

## 00 全量实验

[00_full_experiment.py](examples/00_full_experiment.py) 支持串行或多 GPU 并行执行 4 款传感器 × 2 个后端 × 15 种压头 × 4 套动作，共 480 组。先在文件顶部删减 `SENSORS`、`BACKENDS`、`SHAPES` 和 `MOTIONS` 即可缩小范围。建议先预览并试跑一组，再按磁盘占用和实测耗时决定批量规模。

```bash
python examples/00_full_experiment.py --dry-run
python examples/00_full_experiment.py --out output/full01
# 中断后或修复某组错误后，复用相同批次目录
python examples/00_full_experiment.py --resume output/full01
```

省略 `--out` 时自动创建带时间戳的目录。每组独立存入 `<批次>/<传感器>/<后端>/<压头>/<动作>/`。进度行显示当前组合、序号和预计剩余时间。每组结束后刷新批次根目录的 `summary.csv`，记录状态、耗时、最大下压形变、峰值压缩力、最大交叠和错误。单组失败后继续，结束时如有失败则返回非零退出码。详见[续跑说明](examples/README.md#00-全量实验)。

固定台架默认使用 CPU。Linux 服务器可用 `CUDA_VISIBLE_DEVICES=3 GENTAC_DEVICE=cuda python examples/00_full_experiment.py --min-free-gib 15` 显式选择 CUDA。选择不可用时会报错。`GENTAC_DEVICE` 只影响台架 Genesis 仿真。全量示例另加 `--raster-device cuda` 开启 GPU Raster 渲染，默认使用 CPU。每组开始前检查批次目录所在文件系统，剩余空间低于指定 GiB 则停止，可用相同参数加 `--resume 批次目录` 接续。

### 多 GPU 并行

在 [00 示例](examples/00_full_experiment.py) 顶部设置 `GPU_WORKERS = {2: 2, 3: 4}`，或用命令行覆盖。默认空字典保留串行行为。下面是配置示例，实际并发数需根据显存和 CPU 负载选择。

```bash
# 预览只检查计划，不探测硬件，也不创建目录
python examples/00_full_experiment.py --gpu-workers 2:2 3:4 --dry-run
# 在 2 号卡并发 2 组、3 号卡并发 4 组，每个进程的数值库线程数设为 4
python examples/00_full_experiment.py --gpu-workers 2:2 3:4 --cpu-threads 4 --min-free-gib 15 --out output/full02
# 停止原批次后，可换成单卡两个并发任务继续
python examples/00_full_experiment.py --gpu-workers 3:2 --min-free-gib 15 --resume output/full02
```

- 编号按 `nvidia-smi` 的物理 GPU 索引解释，实际启动前检查 PyTorch 可见设备，以 UUID 绑定子进程。已被 `CUDA_VISIBLE_DEVICES` 屏蔽的卡不能使用。每个子进程只看到自己的卡，日志中显示为 `cuda:0`。
- 指定 GPU 后，Genesis 台架与 Raster 默认都使用 CUDA。可单独加 `--sim-device cpu` 或 `--raster-device cpu`。物理可视化和 Review 仍在 CPU 上运行。`--cpu-threads` 控制 OpenMP、OpenBLAS、MKL、NumExpr 的线程环境变量，不是 CPU 核数硬限制。
- 每个并发位置按顺序调用各阶段脚本，空闲后从同一队列领取下一组。预览中的分配仅作示意。主进程显示进度、阶段和基于已完成组吞吐量的 ETA，独占更新 `summary.csv`。按 `logs/gpu3-w1.log` 查看调度记录，按 `logs/gelsight_mini-fem-sphere-press.log` 查看单组命令、输出和报错。
- 同一批次目录仅运行一个调度器。新版本使用目录锁，旧版没有锁，迁移时先停止旧任务。磁盘低于阈值后停止分发，已经在跑的组继续完成，仍会占用空间。Ctrl+C 会中断各子进程，续跑复用已完成的阶段。

## 仿真与动作

```bash
python scripts/sim_press.py --sensor gelsight_mini --backend fem --shape cylinder --motion twist
python scripts/sim_press.py --sensor gf225 --backend mpm --shape box --motion slide
python scripts/sim_press.py --shape cylinder --motion force
python scripts/sim_press.py --config configs/press.yaml
python scripts/sim_grasp.py --motion lift --out output/grasp01
```

- 默认 Mini、FEM、球头下压或 Franka 抬升。台架预设 [press](configs/motions/press.yaml)、[slide](configs/motions/slide.yaml)、[twist](configs/motions/twist.yaml)、[combined](configs/motions/combined.yaml)、[force](configs/motions/force.yaml)，抓取预设 [lift](configs/grasps/lift.yaml)。`--motion ./my.yaml` 可直接换入自定义序列。
- 完整实验可复制 [configs/press.yaml](configs/press.yaml)。用 `motion` 引用预设名或文件，也可直接写 `sequence`，二选一。显式 CLI 选择优先。动作与实验文件都有同名配置项时，实验文件优先。
- `simulation.dt_s` 默认 0.002 秒，Franka 固定为该值。台架默认 100 Hz、双指 50 Hz。每段时长和采样周期必须为时间步的整数倍。除定期采样外还保存初始帧、动作边界和末帧，分析请读取实际 `time_s`。
- `object.radius_mm`、`object.offset_mm` 指定压头尺寸及初始 XY 偏置。抓取用 `object.size_mm` 和 `mass_kg` 描述方块。FEM 接触模量可通过 `simulation.hydroelastic_modulus_pa` 设置，缺省值为台架 2 MPa、抓取 35 kPa。双指沿用传感器的基础网格，普通抓取可显式设置 `simulation.surface_grid`。

自定义位控实验可直接保存为 YAML，以 `--config` 传入。

```yaml
sensor: gelsight_mini
backend: fem
object: {shape: cylinder, radius_mm: 3}
control: position
initial: {clearance_mm: 1}
simulation: {dt_s: 0.002, sample_hz: 100}
recording: {level: full}
sequence:
  - {action: press, depth_mm: 0.5, duration_s: 0.1}
  - {action: hold, duration_s: 0.05}
  - {action: slide, dx_mm: 1, dy_mm: -0.5, duration_s: 0.15}
  - {action: rotate, axis: z, angle_deg: 30, duration_s: 0.2}
  - {action: release, duration_s: 0.1}
```

`press` 按静止接触面给出目标深度，`slide` 和 `move` 分别使用相对 XY 和 XYZ 位移，`rotate` 给出绕 Z 的相对角度。`hold` 保持上一目标，`release` 在当前 XY 和转角回撤至初始间隙。位置伺服有跟踪误差，请同时检查实际位置和姿态。

`control: force` 使用自由压头。用 `wrench` 给出目标 `force_n`、`torque_nm` 三分量，省略的向量取零。负 Z 表示下压。用 `hold` 保持，再用 `unload` 将命令减至零。卸载不保证脱离。仅在 `quasistatic_mask` 为真时比较同一参考点的 `applied_wrench` 和 `contact_wrench`。力控和位控不能混用。

抓取按 `approach → close → hold → lift → hold → open → hold` 编排。省略开头的 `approach` 时自动补入 82 ms 接近段。`close.compression_mm` 代表单侧目标压入量，`lift.height_mm` 相对抓取起点计算。两者均可在对应动作内设置。

## 独立渲染与检查

```bash
# 复用同一份物理记录，默认 Raster 已在快速开始中生成
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/slide01 --renderer pathtrace --spp 32
python scripts/review.py output/slide01 --layout optics --renders raster pathtrace
python scripts/render_tactile.py output/slide01 --optics configs/optics/preview.yaml --name preview
python scripts/render_physics.py output/slide01 --type physics --view section --frame 5
python scripts/render_physics.py output/slide01 --type physics --view surface
python scripts/render_physics.py output/slide01 --type debug
python scripts/render_physics.py output/slide01 --debug contact bond --frame 5
python scripts/review.py output/slide01 --panels scene tactile force physics --out output/slide01/reviews/custom.mp4
```

`render_tactile.py` 默认使用该传感器的相机分辨率。支持 `--optics` JSON/YAML、`--texture ./material.png` 和 `--name` 独立变体。要让 Review 自动发现结果，请保留默认的 `renders/<名称>/` 结构。自选 `--out` 时仍可直接组合 MP4。

| `render_physics.py --type` | 显示内容 |
| --- | --- |
| `scene` | 从存档几何、位姿和表面重建外部视角，旧存档有原生相机帧时优先使用原画面 |
| `physics` | 默认 `--view volume` 显示 FEM 四面体或 MPM 粒子及接触物体。`--view surface` 显示凝胶表面与 Z 位移，`--view section` 显示中间剖面 |
| `force` | Fz 热力图叠加 (Fx, Fy) 切向力箭头 |
| `wrench` | 合力与力矩时间曲线 |
| `marker` | 材料点位移 |
| `debug` | 按需导出原始接触点与受力（contact）、底面粘接偏移（bond）、刚体轨迹（trajectory） |

默认或 `--type all` 只导出存档支持的常规视频。可用 `--type scene force` 单独选取。`--type debug` 只导出可用的调试项，`--debug contact bond` 只选其中两项。调试结果存入 `videos/debug/` 或 `figures/debug/`，指定 `--out` 时存入该目录下的 `debug/`。

体网格和剖面需要 `recording.level: full`，表面视图支持 standard 存档。三种视图分别写入 `physics.mp4`、`physics-surface.mp4` 和 `physics-section.mp4`。原先的 `--type surface` 改用 `--type physics --view surface`。也可用 `--view top` 或 `--view side` 切换视角。

`force` 与 Review 的同名面板共用一张图。蓝色表示负 Z（平板受压），橙色表示正 Z。箭头以网格中心为中点，向右为 +X，向上为 +Y，长度与每格 XY 合力大小成正比。顶部标注色阶上限和参考箭头对应的力（mN/格）。画面按整段记录的接触范围固定裁切，左右指共用量程。不同实验的量程可能不同。曲面传感器也使用传感器局部 XYZ 轴。

`--frame` 是从 0 开始的样本索引。新存档的场景回放使用离线几何投影与着色，不调用 Genesis 原生相机，外观与原生光照会有差异。

```bash
python scripts/review.py output/slide01 --config configs/reviews/overview.yaml --out output/custom.mp4
python scripts/review.py output/fem output/mpm --layout backend
python scripts/review.py output/mini output/gf225 --layout sensor
python scripts/review.py output/slide01/videos/scene.mp4 output/slide01/renders/raster/tactile.mp4 --out output/pair.mp4
```

单次 Review 默认采用两行三列布局。上排依次为仿真场景、触觉 RGB、接触力矩阵，下排依次为体网格或粒子（Volume）、标记位移、六维力。用 `--physics-view surface` 或 YAML 的 `physics_view: surface` 更换物理面板。Review 默认优先显示 raster，`--renders 名称` 选择其他结果。没有触觉图时自动略过相应面板，显式指定缺失面板会报错。差分视图 `delta` 使用相对初始帧的 RGB 变化放大三倍。多实验以第一组时间轴为准，取共同时间范围内的最近样本。独立视频默认为每秒播放 10 个样本，`--fps` 只调播放速度。直接拼接 MP4 时起点对齐，到最短视频结束。仍可用 `review.py manifest.json` 处理旧版章节清单。

## 结果目录与兼容性

```text
output/slide01/
├── run.json、config.yaml、simulation.log
├── physics/
│   ├── state.npz、geometry.npz、scene.json
│   └── backend.npz
├── renders/raster/
│   ├── config.json、tactile.npz
│   └── tactile.mp4、preview.png
├── videos/
├── figures/
└── reviews/overview.mp4
```

抓取的物体和机器人在根物理记录中，左右指在 `physics/left`、`physics/right`，光学结果也按左右指拆分。默认 `recording.level: full` 保存 `backend_xyz_m` 及 FEM 的 `backend_tets`。`standard` 省略内部离散文件，仍保留表面、Marker、力、物体与场景回放数据。现有平铺的 `run.json + state.npz` 可直接读取，原始物理记录不会被重渲染修改。旧记录缺少的内部离散无法补算。

```python
from pathlib import Path
from gentac.recording import Recording

run = Recording.load(Path("output/slide01"))
for side, (report, data) in run.sensors().items():
    print(side, data["time_s"], data["contact_wrench"].shape)
```

## 在线调试

`python scripts/interactive.py` 保留同步窗口。Q/E 下压与抬起，WASD 平移，空格暂停，N 单步，R 重置，Esc 退出。可加 `--demo` 自动演示，`--record` 保存旧格式分轮存档，`--video` 导出原四视图。默认原生分辨率，`--width 96` 可降低光学开销。Python 可使用 `from gentac import BenchEnv`，通过 `reset()`、`step((dx,dy,dz), steps=2)` 和 `close()` 控制，位移单位为米。在线联动不保证实时速度。

## 模型参考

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

- [千觉官网](https://www.xenserobotics.com/zh/product/367/detail/10)给出外形 54.3 × 26.7 × 22 mm、感应面 18 × 33 mm、柔性层厚度范围 2–5 mm、标记密度 100 个/cm²。按投影面积和 1 mm 间距生成 594 个标记，未取得原厂逐点坐标。
- X 为短边，Y 为长边，Z 从粘接面指向接触面。静止厚度按 `5 - 3 (y / 16.5)²` mm 取样，y 以 mm 计，网格条带间线性插值。台架以压头和静止曲面初次接触时的高度为压入零点。台架使用带倒角、后端加宽的简化壳体，感应区靠近 +Y 端。Franka 采用 6 mm 载板。曲线、外壳细节和粘接方式为工程近似，沿用前两款暂定材料。模型没有使用 XenseWS 的几何和标定表。
- [OmniVTA 论文 III-A3](https://arxiv.org/html/2603.19201v1)记录 N1 的 700 × 400 RGB 流。这里按长边竖向输出宽 400、高 700。六个虚拟近场光源按每帧曲面和视线计算反射。仅旧版 `--renderer legacy` 的光源增益与环境色以 [OmniVTA 样例视频](https://mrsecant.github.io/OmniVTA/assets/moive/dataset.mp4) 8 秒处第三行左侧原始触觉视图为外观参考。在 1920 × 1080 帧中取 x=[860,1000)、y=[530,772)，用 7 × 7 中值滤波抑制标记，对可见像素拟合每通道非负照明系数。样例拼图未逐帧注明设备，不能据此确认灯位、曝光、镜头参数或受力响应。光源、模糊和标记大小均可用 `--optics` 调整。
- 同步视频并排显示内相机原图和差分预览 `clip(128 + 3 × (RGB - RGB₀), 0, 255)`。灰色表示没有变化。差分增强只用于显示，存档的 `tactile_rgb` 保留原值。视频帧率与仿真采样间隔按项目约定设置，未复刻硬件时序。

历史 N1 短程实验中，FEM 和 MPM 的保持阶段最低离桌高度分别为 6.23 和 5.47 mm，松开后两侧卸载。台架压入 0.5 mm 时，最大表面交叠分别约 0.106 和 0.368 mm。当前 MPM 的接触结果仍受网格尺度影响。

## 千觉光子 Photon

`xense_photon` 与 `xense_n1` 是两个独立预设。光子使用平面胶和背部渐薄的楔形外壳，长边沿局部 Y。
- [产品页](https://www.xenserobotics.com/zh/product/367/detail/9) 给出整机 52.8 × 27 × 22 mm、传感区 17.5 × 29.5 mm、柔性层 2–5 mm 和 120 点/cm²。按投影面积布置 627 个黑色标记（约 121.5 点/cm²），未取得原厂点位。
- [千觉 WS 外形 STP](https://docs.xenserobotics.com/en/docs/latest/hardware/sensor-models/) 的 G1-WS 主体顶点包围盒约 52.8 × 27 × 22.015 mm。台架用五个截面近似背部楔形，感应区中心沿长轴偏向窄端 8.88 mm。未证实两型号内部完全相同。双指使用紧凑安装板，保留透明板质量与粘接位置。
- 取 [UniVTAC XenseWS 配置](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/sensors/xensews/xensews_cfg.py) 的 2.168 mm 作为均匀胶厚近似。台架外壳厚端 16.832 mm，透明 PMMA 板暂取 3 mm。材料常数未标定。
- [独立光学配置](src/gentac/optics/xense_photon.json) 暂设 −X 红、+X 绿、−Y 蓝三条矩形侧光源。相机位于粘接面下方 23 mm，朝 +Z。三边的 1 mm 光栅采样网格分别为 27 × 3、27 × 3、15 × 3。支持 raster、pathtrace 和 analytic，无 legacy 标定。图像尺寸按长宽比选取。[DreamTac](https://huggingface.co/datasets/cloudfan/DreamTac) 提供的双指 224 × 224 图像是数据集格式，尚未用实拍校准。
- Photon 台架 MPM 默认 `simulation.particle_mm: 0.4, simulation.grid_mm: 0.45`，两个参数可以单独覆盖。历史球压轨迹下，FEM 和细化 MPM 的最大几何交叠为 0.070 / 0.119 mm，MPM 两种间距均为 0.65 mm 时交叠为 0.444 mm。
- 双指使用原有求解设置。抬升目标 25 mm，FEM 260 步、MPM 220 步、每 20 步采样，保持阶段最低离桌间隙为 6.10 / 6.73 mm。两组释放后均落桌、双侧卸载。

### 台架接触区细化

`simulation.refine_levels` 控制局部细分次数。GelSight Mini 和 Photon 的台架默认 2 级，其余型号默认 0 级。每级将选中三角形的三条边对半分，邻接面共用边上的新顶点。范围按位置序列中各步的压头投影范围在建场景前确定。力控时只覆盖初始压头范围，压头自由移动后不会自动重划网格。双指入口保持原设置。

- **FEM** 在生成四面体前细化凝胶上表面，局部新增的顶点参与接触求解。远处和底面保留原始输入网格，四面体化仍可能插入额外顶点。
- **MPM** 使用 `simulation.particle_mm` 设置全体粒子的名义采样间距，用 `simulation.grid_mm` 设置全局背景网格的单元边长。两者独立，Mini 缺省均为 0.65 mm。粒子更密会增加材料采样点，网格更细会改变动量交换、接触软化距离和稳定步长。`simulation.refine_levels` 只加密 MPM 的表面读数，不能替代求解精度。建议粒子间距不大于网格边长，单独缩小网格时需检查失载和几何交叠。

`run.json` 的 `refinement` 记录局部范围、细化对象、级数和表面点数，`contact` 记录 FEM 体顶点和四面体数量，或 MPM 粒子数量、两种间距和子步。相机分辨率、标记布局及力图分辨率均独立于网格。比较不同离散精度时，需同时查看实际压入、几何交叠和载荷。

台架外壳固定于世界系，传感器原点为凝胶底面中心。Mini、GF225、Photon 和 `lab_white` 的凝胶粘在亚克力板上，N1 仍粘在外壳上。支撑结构通过粘接约束承载，不参与压头碰撞。GelSight Mini 的凝胶尺寸与标记行列数参考 UniVTAC 的 TacEx 配置，外壳几何和材料参数为暂定值。

### 方形白光传感器与实验室贴图

`lab_white` 的独立配置见 [lab_white.json](src/gentac/optics/lab_white.json)。沿用 GelSight Mini 的分层结构，24 × 24 × 4 mm 硅胶粘接在同面积的 4 mm PMMA 板上。板的四条侧边各居中放置一个 22 × 3 mm 的等效矩形发光面，向板内发出等强白光。相机正对接触面，距粘接面 22 mm。默认 [lab_white.png](src/gentac/optics/lab_white.png) 是 800 × 800 的多尺度灰度随机测试场。台架外壳 26 × 26 × 18 mm，含板的背部总厚度为 22 mm，尺寸、灯位、曝光和材料均为暂定值。两种物理渲染器共用本型号配置，未提供 legacy 标定。

建议使用正方形、无光照烘焙的 sRGB PNG，亦可用 JPEG、BMP 等 Pillow 可读图像。透明区合成到白底，彩色纹理保留颜色。整图铺满静止接触面一次，左上对应最小 X、最小 Y，非方图会拉伸。UV 绑定材料坐标，随形变移动。默认 `texture_srgb: true` 将颜色转为线性反射率再计算照明，线性输入可设为 false。`draw_markers: false` 关闭额外印点，位移面板的跟踪点仅为物理读数。存档记录贴图路径和 SHA-256。

#### 彩色散斑贴图

按 [NeoteAI OpenNeoData OXT](https://huggingface.co/datasets/NeoteAIEmbodied/OpenNeoData_OXT)（CC BY-NC-SA 4.0）中 `arx5_single__task_0003_clip_chips` 第 0 帧左指图像估计外观。取 x=[100,340)、y=[80,280) 的 RGB 均值，减去 σ=16 px 的高斯低频分量后估算通道协方差。实拍水平自相关在约 7 px 处降至 0.5。生成器在两种尺度上独立均匀抽取点位，允许重叠，用高斯核扩散随机颜色。默认主尺度 σ=7 贴图像素，辅尺度为其 0.35 倍，权重 0.32。这些是外观近似，无法确定真实粒径、深度、配方或排布工艺。贴图只影响光学，不改变力学或跟踪点。

```bash
python scripts/generate_speckle.py --out output/spots/texture.png --seed 42 --size 800 --sigma-px 7 --contrast 1
python examples/08_custom_texture.py --texture output/spots/texture.png --optics configs/optics/speckle.json
```

预览配置把曝光从 3 调至 17，以接近参考图中央亮度，每边光源采用 6 × 2 采样。固定尺寸时增大 `--sigma-px` 会让斑点更大、更稀疏。种子、尺寸、尺度与对比度写入 PNG 元数据。已有白光台架存档可直接运行 `python scripts/render_tactile.py output/slide01 --texture output/spots/texture.png --name speckle`，将路径换成实际存档。

### UniVTAC 形状对照

形状名参考 [UniVTAC 的 14 个接触类别](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/encoder/dataloader.py#L116)。本地未提供对应的 `Bar_*.usd`，下列几何由 GenTac 参数化重建，尺寸与朝向均为实验假设。实验使用固定台架的 Z 向压入和 X 向滑动，未复现 UniVTAC 的夹持旋转轨迹。

| `--shape` | 接触几何 |
| --- | --- |
| `star`、`cross`、`s`、`pacman` | 五角星、十字、S 形、带 72° 缺口的圆盘 |
| `circle_shell`、`cubehole`、`torus` | 平底圆筒、方形通孔方框、圆截面圆环体。前两者的内外尺寸比为 0.56，圆环体管半径为 0.30 R |
| `line`、`doubleslope`、`tetrahedron` | 沿 X 的窄条、沿 X 的双斜面棱、顶点朝下的四面体 |
| `sphere`、`hemisphere`、`cylinder`、`cuboid` | 球、半球、圆柱和长方体。另保留原有正方体 `box` |

R 由 `object.radius_mm` 给定。基准点在最低点上方 R 的高度，不一定是质心。基础三形状使用 Genesis 图元，其他形状用同一份闭合三角网格做显示与碰撞，关闭凸化、简化和自动修补。位控滑台支持 XYZ 平移和绕 Z 轴转动。新增网格存档含局部 `indenter_vertices_m`、`indenter_faces` 和实际包围盒尺寸 `indenter_size_m`。曲面初始接触高度与交叠估计在压头朝下的三角面采样，保留中空区。网格交叠按 Z 方向计，球体按径向计。

## Franka 双指实验

使用 Genesis 自带的 Franka Panda 关节模型。两块凝胶的 +Z 均指向夹爪中间，外壳随左右指运动。为容纳传感器，指端采用紧凑安装板。机械臂接近、合指、抬升、保持、松开，方块由场景接触求解。用 `height_mm` 设置目标抬升量，`compression_mm` 设置单侧目标压入量。控制目标和实际物体位移可不同。手指载体厚度上限 6 mm，GF225 和 N1 使用缩短的安装板。机械臂模型的碰撞关闭，方块与凝胶和支撑面接触。凝胶粘接约束驱动材料随动，上一仿真步的接触力和力矩显式施加给手指，存在一步延迟，未模拟外壳和胶层的完整动力学。

台架 FEM 的 2 MPa 接触模量在抓取中曾引起瞬时弹飞，抓取默认使用暂定的 35 kPa 和每轴 9 个初始表面节点。默认每侧目标压入量为 FEM 厚度的 20%、MPM 厚度的 30%。抓取时 FEM 凝胶使用场景重力，MPM 凝胶关闭自重，两者的自由方块都受重力作用。若要比较同一压入目标，可显式传入相同的 `compression_mm`、`height_mm`、`duration_s`。

- 核对保持阶段两侧法向载荷、物体相对桌面的高度及释放后的轨迹。仅有瞬时高度峰值不能判定抓取成功。根目录 `run.json` 的 `grasp_succeeded` 要求保持期至少三个采样、方块最低点持续离桌、两侧都有压缩载荷且最高位置未大幅超过目标。`release_succeeded` 还要求末帧回到桌面附近且两侧卸载。阈值与实际读数均保存在报告内。这是工程判据，不能证明无滑移或实物抓取成功。

## 接触力图与六维力

- `contact_force_map_n` 的形状为 (帧数, 高, 宽, 3)。`simulation.force_resolution` 默认 32 × 24，独立于相机。每格累加作用在凝胶上的力，单位 N。按传感器 +X、+Y、+Z 排列，向底面压缩为负 Z。网格覆盖静止凝胶的 XY 范围，列沿 +X，行沿 +Y。按当前接触位置归格，越界点计入边缘格。没有接触时全零。
- N1 额外导出 `contact_surface_force_map_n`，按静止曲面网格行中心的 X 切向、纵向切向、朝外法向排列。`contact_surface_basis` 为每行的 3 × 3 正交基，行向量用传感器 XYZ 表示。应先转回 XYZ 再跨行求和。六维力始终从原始接触点和力计算。
- `contact_wrench` 每帧依次给出 Fx、Fy、Fz（N）和 Mx、My、Mz（N·m）。`simulation.reference_mm` 指定传感器系参考点，默认凝胶底面中心 (0, 0, 0)，按米保存为 `wrench_reference_m`。力矩直接累加每个接触点相对参考点的位置与力的叉积，不受网格分辨率影响。
- 第 i 帧的接触点用 `a, b = state["contact_offsets"][i:i+2]` 定位，读取 `contact_points_m[a:b]` 和 `contact_forces_n[a:b]`。点是 SAP 三角形与四面体相交区域的质心或 Legacy 发生动量交换的 MPM 网格节点，随接触变化，没有稳定材料 ID。
- 每个采样步取最后一个物理子步的 SAP 接触冲量或 Legacy 碰撞前后节点的动量变化，转到传感器系后除以该后端的子步时长。它表示该子步内的平均力，未跨采样间隔做平均。读取依赖 Genesis 1.4.6 内部字段，升级时需重新核对。材料、滑台和接触参数尚未标定，纯压入也可能出现横向力波动。

## GelSight Mini 的支撑板与侧入光

从接触面向内依次为反射涂层、4.5 mm 硅胶、4 mm 亚克力板和相机侧空气。板与硅胶在 `z = 0` 直接粘接，没有空气夹层。板的平面尺寸随凝胶，为 25.25 × 20.75 mm。板背面与简化外壳前端同在 `z = −4 mm`。外壳固定到台架或指端，沿用实心外形，内部光学场景省略壳体，相机位于 `z = −20 mm`，朝向 +Z。

[支撑板定义](src/gentac/sensor.py) 的 `HousingSpec.plate` 同时决定机械装配和光学界面。板按刚体处理，忽略弯曲。Franka 每指把板与外壳装在同一刚体上，合并质量和惯量，按板厚补偿手指开度。板密度暂取 1180 kg/m³，每侧约 2.47 g。旧存档重渲染只能更新光学结果，复核装配需要重新运行物理仿真。

台架和双指各侧的 `run.json` 在 `surface_diagnostics` 中记录粘接面相对支撑板的最大三维偏移 `max_bond_displacement_m` 与最大法向偏差 `max_bond_normal_error_m`。两者分别在全部采样帧和底面顶点上取最大值，单位为米。它们包含求解器约束更新和 MPM 表面重建误差，不能直接解释成材料脱胶。

层次和侧入光参考 [OptiSense 图 9](https://arxiv.org/html/2504.14739v1#S7.F9)，颜色相对位置参考 [拆机图 2.1(b)](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/ErikHelmut/msc_erik_forceful_umi.pdf#page=15)。按球压图的颜色梯度选定传感器坐标朝向。红光在 −Y、蓝光在 +Y，两者发光面均为 21 × 3 mm，绿光在 +X，发光面为 17 × 3 mm。三块等效矩形光源居中贴合板侧面，水平向内发光。板厚、材料参数、发光面积和强度均为暂定值。

## GF225 等效荧光发光面

[GF225 配置](src/gentac/optics/gf225.json) 参考[纬钛专利的候选光路](https://patents.google.com/patent/CN121631958A/zh)，量产型号的内部参数尚未核实。沿用 27 × 29 × 2 mm 的仿真凝胶和一层 15 × 15 的黑色标记贴图。透明硅胶与 3 mm 厚 PMMA 板直接粘接，板固定到外壳。Franka 指端使用简化载板，计入 PMMA 的质量和安装偏移。

三条矩形发光面覆盖板的整个对应侧壁，−X 红、+X 蓝、−Y 绿，从侧面向板内发光。+Y 保留透明板与空气的界面。光强由各边的 `rgb` 直接给出，表示受激后出射光的相对强度。省略激发光源、波长转换及额外的白光贡献。两种物理渲染器读取同一套发光面。

直接指定展开后的虚拟相机位于 (0, 0, −24 mm)，朝向 +Z。默认 `mirror_y: true` 保留单次平面反射的图像翻转，画面向右为 +X，向下为 −Y。RGB、深度、法线图和标记像素坐标同步翻转，三维读数保留传感器坐标。若实机输出已校正，可用 `--optics` 设置 `{"mirror_y":false}`。未建模镜面损耗或遮挡，板厚、虚拟机位、颜色顺序和强度均为假设。

## 内部触觉相机

默认使用 `raster`。每款传感器有独立的光学设计文件，选择传感器时加载对应的灯位、强度、涂层、介质和相机，不会加载标定背景、查色表或神经网络。表中的 LED 布局、等效透明层厚度、折射率及曝光均为建模假设，尚未通过拆机或实物标定。

| 传感器配置 | 余弦 LED | 空气界面 Z | 折射率 | 涂层粗糙度 α | 曝光增益 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GelSight Mini](src/gentac/optics/gelsight_mini.json) | 3 个矩形 | −4 mm | 1.49 / 1.41 | 0.45 | 2.8 |
| [GF225](src/gentac/optics/gf225.json) | 3 个等效荧光面 | −3 mm | 1.49 / 1.42 | 0.52 | 3.5 |
| [千觉光子](src/gentac/optics/xense_photon.json) | 3 个矩形 | −3 mm | 1.49 / 1.41 | 0.45 | 3.0 |
| [实验室白光](src/gentac/optics/lab_white.json) | 4 个白光矩形 | −4 mm | 1.49 / 1.41 | 0.48 | 3.0 |
| [千觉夸克 N1](src/gentac/optics/xense_n1.json) | 6 | −7 mm | 1.40 | 0.48 | 2.6 |

在 render_tactile.py 可使用以下选项。光学选项与 FEM / MPM 独立，`--renderer legacy` 和 MPM 的 Legacy 接触耦合器是两件事。

- `--renderer raster` 从变形接触面向相机投影，按 Snell 定律穿过平面界面。光栅化后在选中三角形内重新计算折射射线交点、平滑法线及材料坐标。Mini、GF225、Photon 和 `lab_white` 按矩形发光面的实际尺寸做等面积中点积分，计算板到凝胶的折射和立体角变化，自遮挡用直线近似。N1 使用点源近似。统一计算余弦发射、距离平方反比、入射余弦、网格自遮挡、Beer 消光及 Fresnel 透射。只计算直达光。曲面折射投影的三角形边界以直线近似。
- `--renderer pathtrace --spp 64` 使用可选 Mitsuba 3 的 CPU scalar_rgb 和 volpath。真实几何为变形网格，Mini、GF225、Photon 和 `lab_white` 使用板侧矩形面光源、有限尺寸板和随形变更新的硅胶侧壁，N1 使用有限圆盘，照明包含介质内各向同性散射、吸收、介电界面折射与多次反射。默认每像素 8 条路径、最大深度 8、固定随机种子，低采样率会产生噪声和亮点。通过 `uv run --frozen --extra pathtrace` 启用，缺少依赖时显式报错。
- `--renderer legacy` 恢复上版预设。Mini 使用 Taxim 背景与多项式，GF225 使用 ViTai 背景与四层网络，N1 使用 [旧版拟合灯光](src/gentac/optics/xense_n1_legacy.json)。参见[光学资产来源](src/gentac/calibration/README.md)。

同一个传感器的两种物理渲染器使用该型号自己的参数。Mini、GF225、Photon 和 `lab_white` 的 `edge_lights` 按板边、宽、高与相对强度定义。N1 仍使用单一均匀介质，省略侧壁，LED 位于介质中。各型号均省略真实多层涂层和完整镜头组。非矩形 LED 的 `position_m`、`axis` 使用传感器坐标，`rgb` 为轴向 10 mm 处的相对照度，`order` 为 1。`absorption_m_inv`、`scattering_m_inv` 以 m⁻¹ 计。涂层用 Lambert 漫反射与理想导体 GGX 混合，`gloss` 表示镜面面积比例，设为 0 可关闭。标记和反射层共用随凝胶运动的材料 UV。

### Raster 的 PyTorch CUDA 加速

```bash
# 已有物理存档，保留原 Raster 输出
CUDA_VISIBLE_DEVICES=3 python scripts/render_tactile.py output/slide01 --renderer raster --device cuda --name raster_cuda
python scripts/review.py output/slide01 --renders raster_cuda --out output/slide01/reviews/cuda.mp4

# 同时选择台架仿真设备与 Raster 光照设备
CUDA_VISIBLE_DEVICES=3 GENTAC_DEVICE=cuda python examples/00_full_experiment.py --raster-device cuda --min-free-gib 15
```

`--device cpu` 默认使用 NumPy。`--device cuda` 需要支持 CUDA 的 PyTorch，仅适用于 Raster，设备不可用时显式报错。逐帧网格投影、光栅化、法线、折射、遮挡、GGX 光照积分、贴图采样和相机成像均由 GPU 计算。CPU 准备静态纹理、光源和相机配置，读取物理存档、整理标记坐标、保存数组并编码视频。几何和光照用 float64 计算。光源位置、采样密度、22 次折射二分和遮挡深度容差保持不变。遮挡查询按光源视角分区，在连续投影坐标上逐个检查候选三角形，分区大小不决定阴影分辨率。

像素中心恰好落在三角形共边时，CUDA 深度裁决与 CPU 三角形查找器可能选择相邻的不同面，导致单面法线 `tactile_normal` 不同。着色使用插值后的 `tactile_shading_normal`。显式开启电子噪声时，CUDA 和 NumPy 使用不同的随机数生成器，相同种子不保证跨设备逐像素相同。

设备写入渲染目录的 config.json。批次续跑会复用已有光学结果，只有待渲染的组才会使用新设备。

### Raster 面光源采样

Mini、GF225、Photon 和 `lab_white` 默认沿发光面的宽、高分别按 1 mm 间距向上取整，每格取中心点，整块发光面的功率均分到所有采样点。Mini 三边为 21 × 3、17 × 3、21 × 3，GF225 为 29 × 3、29 × 3、27 × 3，`lab_white` 四边均为 22 × 3。每边的实际点数保存在 `run.json` 的 `tactile_camera.edge_grids_wh`。采样越密耗时越长。Mitsuba 仍使用连续矩形发光面，采样由 `--spp` 控制。

用 `--optics` 传入包含以下任一设置的 JSON 文件，适用于台架、双指与离线重渲染。

- `{"edge_sample_pitch_m":0.002}` 将最大间距调到 2 mm，适合快速预览。
- `{"edge_samples_wh":[15,2]}` 将每块发光面固定为宽 15 列、高 2 行。固定点数优先于间距，设为 `null` 可恢复自动计算。用 `[3,2]` 复现原版。

相机默认按静止面的折射投影自动选取视场，可指定 `focal_length_px`。支持 `blur_sigma_px`、径向畸变 `radial_k1` 和 `radial_k2`、曝光增益 `exposure`、白平衡 `white_balance` 和幂律 `gamma`。把 `full_well_e` 设为正值启用泊松散粒噪声，可另设以电子数计的 `read_noise_e`。路径追踪可设置 `aperture_radius_m` 与 `focus_distance_m` 启用薄透镜。几何与标记仍记录中心光线投影，未对光圈和随机路径做平均。

### 实拍光学对照

```bash
uv run --frozen python scripts/eval_optics.py /path/to/dataPack.npz --sensor gelsight_mini --order bgr --radius-mm 2.35 --pitch-mm 0.0295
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

- `tactile.npz` 中的 `tactile_rgb`、`tactile_depth_m`、`tactile_depth_delta_m` 和 `tactile_normal` 共享像素坐标和采样步。深度是相机轴向距离，视野内没有表面的像素用 NaN 表示。法线朝向相机，以传感器系表达。`tactile_normal` 为三角面法线，`tactile_shading_normal` 为中心光线处的平滑法线。
- `tactile_marker_uv_px` 和 `tactile_marker_disp_px` 保存同一相机下的标记坐标和位移。相机参数记录在渲染目录的 `config.json`。

## UniVTAC 专家运行与采集

八个任务共用 [UniVTAC 原始资产和材质](assets/univtac/README.md)。窗口、视频和采集相机均自动加载原始物体外观、Cherry 桌板贴图和基于原始 EXR 的近似光照。已打开的窗口需要重启才能加载新资源。旧视频及存档保持原样。

八个任务统一使用 `scripts/run_expert.py`。默认 `--sensor rigid` 使用 Genesis 原生双指接触力。指定项目传感器预设时使用 FEM + SAP。两种配置共用任务采样、环境、专家、评分和记录流程。接触几何、反馈和规划碰撞设置会影响实际轨迹。

加 `--contact ipc` 可在任一任务中启用 Incremental Potential Contact。刚体模式将双指指垫、工件、夹具和桌面接触交给 IPC。视触觉模式由 IPC 推进双指 FEM，凝胶底面通过随指端更新的软位置约束粘接。IPC 默认使用 CUDA，需要 NVIDIA GPU 和支持接触梯度导出的 PyUIPC。

```bash
uv pip install --python .venv/bin/python pyuipc==1.0.1
python scripts/run_expert.py lift_can --contact ipc --sensor rigid --viewer
python scripts/run_expert.py lift_can --contact ipc --sensor gelsight_mini --viewer
python scripts/run_experts_parallel.py --contact ipc --sensor rigid --jobs 2 --video
```

Python 入口 `run_expert()`、`collect()` 和 `Environment` 可传 `contact="ipc"`。直接构建 `Environment` 时先用 CUDA 初始化 Genesis。运行和采集元数据分别用 `genesis-rigid-ipc`、`genesis-fem-ipc` 标识后端。IPC 读数来自最后一个物理子步的顶点接触梯度，刚体夹持反馈只计入操作目标施加到指垫上的载荷。IPC 模式的 Genesis 规划检查仍读取原生碰撞对，交由 IPC 的工件和夹具接触在执行时求解。

`--viewer` 在 Genesis 窗口循环运行同一种子，按空格暂停或继续，关闭窗口退出。单独使用时不写文件。

```bash
python scripts/run_expert.py lift_can --seed 0 --viewer
python scripts/run_expert.py lift_can --sensor gelsight_mini --viewer
python scripts/run_expert.py lift_can --sensor gf225 --viewer
```

同时省略 `--viewer` 和 `--record` 时导出视频。

```bash
python scripts/run_expert.py lift_can --seed 1
python scripts/run_expert.py grasp_classify --seed 1
```

八个任务均可使用同一预览入口。默认使用 CPU、Genesis IK 和 plan_path。需要 OpenGL 和 ffmpeg。每次只执行一个种子，在独立输出目录写入 25 fps 双视角 `preview.mp4` 和 `run.json`。可用 `--out` 指定目录。左侧为机械臂全景，右侧为操作区域。录制从准备阶段开始。若途中规划中断，保留已录片段并记录规划错误。`completed` 只表示专家流程是否走完。

夹取中心（TCP）在建场后由左右指对称张开时的接触面中心取中点，坐标轴沿用 `hand`。裸指取 Panda 指垫碰撞盒，视触觉取实际安装位姿和未受压凝胶表面中心。该变换在本轮仿真中固定，供 Genesis IK、cuRobo、转腕、放置和 TCP 读数共用。评分直接读取 `hand` 高度。当前裸指中心距手部 102.9 mm，五款凝胶共用安装基准，均为 101.4 mm。板厚和胶厚沿夹持方向延伸，在对称安装时不改变中点。

视触觉模式沿用传感器预设的凝胶基础网格与摩擦。UniVTAC 任务指定的摩擦系数应用于刚体工件侧。双指记录在 `run.json` 的 `mechanics` 分别写入 `surface_grid`、`gel_friction` 和 `rigid_coupling_friction`。

任务代码按 [UniVTAC 0dafa10](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs) 迁移，许可证见 [Apache 2.0](assets/univtac/LICENSE)。[BaseTask](src/gentac/benchmark/_base_task.py) 负责准备、示范、夹爪旋转、重力扶正和试探推进。[tasks.py](src/gentac/benchmark/tasks.py) 根据任务名加载同名模块。各模块的 `Task(BaseTask)` 自己声明物体、采样初始位姿、执行 `pre_move()` 和 `_play_once()`，并定义判据。抓点沿用原任务的局部偏移和扰动，不再按指垫长度二次修正。

Genesis 建场前先调用 `create_actors()` 和 `_reset_actors()`，仅实例化当前选中的工件和场景内夹具。建场后将声明的物体绑定到 Genesis 实体。机械臂和夹爪接口见 [robot/robot.py](src/gentac/benchmark/robot/robot.py)，触觉接口见 [sensors/tactile.py](src/gentac/benchmark/sensors/tactile.py)。采集文件的 `expert_parameters` 保存各任务自行写入的 `metadata`，字段因任务而异。

`--sensor rigid` 直接加载原装 Panda，使用刚体碰撞，不创建外壳、凝胶或触觉相机。试管底座、两种试管插座、HDMI 座和钥匙槽加载原始非凸碰撞网格，关闭凸化和封孔处理。两种瓶子强制启用 CoACD 凸分解（阈值 0.02），以保留瓶颈。Genesis 规划只将起点副本中的手指值裁到关节限位，各段终点继承该开度，实际开度和力控不受裁剪。刚体短距离直连逐点检查碰撞，允许手指与目标物接触，遇到其他碰撞时回退到启用碰撞检查的 `plan_path`。大范围运动仍用 `plan_path`（`ignore_collision=True`）。若手指正接触工件，额外检查起终点之间的关节直连。逐点检查通过时，用相同时长的直连消除绕行，否则保留规划路径。检查使用当前工件位姿，未预测工件随手运动时的扫掠体积。执行时保留物理碰撞。每指挂一个 Genesis `ContactForce`，只读取工件施加的力，取沿手指张开方向的分量。自适应闭合时先按位置接近，任一手指检测到工件载荷后，两个手指分别通过 `control_dofs_force` 持续向内驱动，默认每指 3 N，刚体翻瓶（`lift_bottle`）每指 5 N。5 N 是为在四段翻转期间保持瓶颈接触而选的预览参数。实际载荷可能与驱动力不同。重力扶正根据角度变化和两指中的较大载荷调节驱动力，转得慢且载荷高于 1.5 N 时减力，转得快且载荷低于 2.5 N 时加力。每次调整 0.2 N（按 2000 N/m × 0.1 mm 估算），范围为 0–3 N。重新夹紧时恢复该任务的夹持力，张开时切回位置控制。力阈值为刚体模式参数，未与原版触觉深度标定。分拣仍使用专家已知的物体类别和指定开度。

### 采集示范

`--record` 按成功条数采集，叠加 `--viewer` 可同步查看每次尝试。以下命令从种子 1 开始采集，成功后可用相同目录回放。每次默认分配独立输出目录。指定已有目录时需显式使用 `--overwrite`。

```bash
python scripts/run_expert.py grasp_classify --record --sensor gelsight_mini --seed 1 --episodes 1 --max-attempts 3 --keep-failed --out output/classify01
python scripts/render_physics.py output/classify01/episode-1 --type scene force --frame 0
python scripts/render_tactile.py output/classify01/episode-1 --renderer raster
```

回放路径中的数字取采集目录 `run.json` 里成功记录的 seed。任务可选 `lift_can`、`lift_bottle`、`put_bottle_in_shelf`、`grasp_classify`、`insert_hole`、`insert_tube`、`insert_HDMI`、`pull_out_key`。对应专家负责翻正罐子、靠墙翻正瓶子、放瓶入架、按粗糙度分拣、判断斜孔方向后插入、纠偏插管、插接 HDMI、转动并拔出钥匙。场景及判据参照 [UniVTAC main 0dafa10](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/envs)，[资产说明](assets/univtac/README.md) 记录几何处理。

- 默认使用 `--sensor rigid --device cpu --planner genesis`。选择视触觉预设时使用 Genesis FEM + SAP，刚体积分选 Euler，以保留自由物体接触时的角速度。支持 `--device cuda` 和项目传感器预设。换传感器时应检查开口、接触和工作空间。Genesis IK 求解手部目标。相邻路点的 TCP 位移不超过 50 mm、七个臂关节各自变化不超过 0.25 rad 且目标在关节限位内时，优先按关节角线性插值。其余情况调用 `plan_path`（RRTConnect）。两个分流阈值是 GenTac 的工程选择。FEM 场景沿用关闭机械臂刚体碰撞的设置，直连阶段不预判凝胶接触。指定 `--planner curobo` 时需另装支持 MotionGen 的 NVlabs cuRobo 和 NVIDIA CUDA，使用 cuRobo 自带 Franka 模型的 `panda_hand` 和 `plan_single`，传入原版接近距离、部分位姿约束和时间缩放。没有复现 Isaac Sim 的 USD 碰撞世界。当前沿用抓取场景的简化机器人碰撞设置，规划不保证机械臂与夹具避碰。
- 每个种子独立建场，按上游 `_reset_actors`、`pre_move` 和 `_play_once` 的顺序抽取随机参数。专家从准备完成时的交接帧开始记录。仅 HDMI 记录最后的 20 个等待周期，其他任务在最终等待前结束采集，等待后评分。`steps` 为已记录物理步数，`evaluation_step` 包含评分前等待。夹具和工件都是可动刚体，墙、孔座、管座、HDMI 座和钥匙槽使用上游高密度设置。放置目标按准备阶段读到的夹具位姿更新。翻罐和翻瓶分别绕工件分四次转 70° 和 75°，入架保留随机抬升、转腕和重力扶正，插管保留试探和二次对准，HDMI 保留 5 mm 和 2 mm 两次推进。专家可读取仿真物体位姿，策略 `observe()` 不返回这些真值。
- 机械臂从原版关节角 `[0, 0, 0, -2.46, 0, 2.5, 0.741]` rad 开始，两指各 20 mm。工件建场后等待 20 + 5 个原版控制周期，再执行各任务的准备动作。专家按 120 Hz 累计时间映射到 Genesis 的 2 ms 物理步，在每条新控制指令开始时写入关节位置和位置、速度目标。刚体力控夹持期间，机械臂仅跟踪位置和速度目标，不直接写入关节状态。策略接口 `step(action)` 仍每步发送位置目标。Genesis 用工具轴接近路点和手部位姿插值近似 cuRobo 的软约束，路径和绝对耗时可能不同。外部相机按上游配置，腕部相机按 GenTac 夹爪重新安装。
- 视触觉模式的自适应夹持以双指表面相对静止状态的最大局部 Z 向压入量，换算为原版参考深度（mm）。Mini、GF225 和 Photon 分别采用 Mini、GF225 和 XenseWS 的参考距离与阈值，其他预设暂用 Mini 参数。自适应夹持和重力扶正按实际指关节位置反馈。分拣按原版线性插值，单指关节目标为 6.5–7.5 mm。这些深度与接触参数未做跨引擎标定。原版流程迁移后暂未评估成功率。
- `--episodes` 指目标成功条数，`--max-attempts` 限制连续尝试的种子数，默认取 10 和目标条数中的较大值。耗尽尝试后保留结果并以非零状态退出。`--keep-failed` 保存已进入示范阶段的失败轨迹。批次清单记录成功与失败的种子及规划错误。
- 每条轨迹采用 GenTac v2 存档，`physics/state.npz` 保存 `step`、`time_s`、`phase`、`robot_qpos`、`action_qpos`、`tcp_world`、`actor_world` 等。动作是采样时刻刚执行的 7 个关节目标（rad）和单指位置（m）。每个物理步 2 ms，默认每 8 步采样并保留首尾帧和动作边界。`control_qpos[i]` 保存第 i 步到第 i+1 步的位置目标，单独使用它无法还原专家的速度目标和直接写入关节状态的时机，逐步保存观测用 `--save-every 1`。加 `--cameras` 录制 480 × 270 的外部及腕部相机 RGB 和深度（m），同时保存相机内参和逐帧外参（世界到 OpenCV 相机系），需要可用的 Genesis 图形上下文。刚体模式直接在 `physics/state.npz` 保存左右指张开方向载荷 `grip_loads_n`（N）、采样时的力控状态 `grip_force_mode` 和单指向内驱动力 `grip_drive_n`（N）。力控期间位置命令中的手指值仅记录下发命令时的开度，不生成凝胶或触觉图像。视触觉模式的双指读数在 `physics/left`、`physics/right`，内相机图像由 `render_tactile.py` 按需计算。

在 Python 中可通过 `gentac.benchmark` 接管同一环境。每个 `Environment` 上下文负责一个种子，`env.task.reset()` 返回后可运行专家或自行调用 `env.step(action)`。每次 `step` 执行一次物理步，`evaluate(action_count=n)` 返回成功和提前失败两个布尔值，n 为已经执行的策略动作数。旧的 `Expert.prepare()` 和 `Expert.run()` 保留为兼容入口。

```python
import genesis as gs
from gentac.benchmark import Environment, sample

gs.init(backend=gs.cpu, precision="64", logging_level="warning")
with Environment(sample("grasp_classify", 1), "gelsight_mini", "genesis", 8) as env:
    env.task.reset()
    observation = env.observe()
    print(observation["left"]["tactile_rgb"].shape)
    print(env.task.play_once())
```
