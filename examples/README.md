# GenTac 实验入口与常用命令

从仓库根目录运行，首次使用先按[快速开始](../README.md#快速开始)安装依赖。生成视频需要 FFmpeg。每个脚本都支持 `--help`。

[在线台架](#在线台架) · [固定台架](#固定台架) · [Franka 双指](#franka-双指) · [批量实验](#批量实验) · [离线渲染](#离线渲染) · [画图与视频](#画图与视频) · [检查数据](#检查数据)

## 在线台架

从下面三条命令中任选一条。第一条打开 Mini 的 FEM 交互窗口，第二条切换到白光传感器和 MPM 并录制，第三条自动下压、沿 X 和 Y 滑动、回撤并导出视频。无窗口运行第三条时加 `--headless`。

```bash
uv run --frozen python scripts/run_interactive.py
uv run --frozen python scripts/run_interactive.py --sensor lab_white --backend mpm --record
uv run --frozen python scripts/run_interactive.py --demo --video
```

点击窗口后用 Q 下压、E 回撤，A/D 沿 −X/+X、S/W 沿 −Y/+Y 移动。空格暂停或继续，N 单步并暂停，R 重置，Esc 退出。暂停后可先按方向键再按 N。求解中只保留最近一次方向输入，当前帧完成后才会暂停或退出。

每帧显示同一时刻的 Genesis 相机、触觉 RGB、表面形变、法向力图和六维力。默认每次移动 0.05 mm，每帧推进两个 2 ms 物理步，可调 `--increment-mm` 和 `--steps-per-frame`。仿真时间与墙钟时间独立，CPU 上一帧可能需要数秒或更久。交互版多一个 Y 滑台，局部细化区固定在初始位置，移动时不会重新划分网格。

默认 Raster 按传感器配置的分辨率渲染（Mini 为 320 × 240，等同于 `--width 0`）。可用 `--width 96` 加快预览，录制的触觉图也会降至相应分辨率。支持 `--shape`、`--radius-mm`、`--refine-levels`、`--optics` 和 `--texture`。光追可用 `uv run --frozen --extra pathtrace python scripts/run_interactive.py --renderer pathtrace --spp 8`，每帧耗时会增加。

默认不存历史。`--record`、`--out` 或 `--video` 会在内存中保留本轮观测，重置或退出时分轮写入 `output/live-<时间>/episode-001/` 等目录，含 `state.npz` 和 `run.json`。`--out` 指定本次会话目录，已有目录需显式加 `--overwrite`。`--video` 额外生成同步视频。长时间录制请定期重置以释放内存。

**Python 力反馈示例**。从仓库根目录执行以下命令。每次下压后立刻读取作用在凝胶上的 Fz，压缩达到 0.01 N 或达到循环上限就回撤。

```bash
uv run --frozen python - <<'PY'
from gentac import BenchEnv

with BenchEnv(sensor="gelsight_mini", backend="fem") as env:
    obs = env.reset()
    for _ in range(9):
        normal_force = -obs.wrench[2]
        print(obs.step, "Fz (N)", obs.wrench[2], "RGB", obs.rgb.shape)
        if normal_force >= 0.01:
            print("Contact at", obs.center, "m")
            break
        obs = env.step(env.move(dz=-0.00005), steps=2)
    obs = env.step(env.move(dz=0.0005), steps=12)
    print("After withdrawal", obs.wrench)
PY
```

`env.step((dx, dy, dz), steps=n)` 把以米为单位的相对位移均分到 n 步，返回最后一步的观测。无动作时保持目标位置。用 `obs.center` 和 `obs.target` 区分实际位置和指令。可直接读取 `obs.rgb`、`depth`、`surface`、`markers`、`marker_disp`、`force_map`、`wrench`、`step` 和 `time_s`。默认使用原始分辨率，传入 `capture_camera=True` 可同时读取 `obs.camera_rgb`。要存档，构造时加 `record=True`，在重置或退出上下文前调用 `env.save(Path("output/my-episode"))`，其中 `Path` 从 `pathlib` 导入。

## 固定台架

**先看一次完整实验。** 这条命令用 GelSight Mini 和 FEM 跑球头下压、横滑、释放，保存原始数据并生成四视图视频。后面的离线示例会复用这次结果。

```bash
uv run --frozen python scripts/run_bench.py \
  --sensor gelsight_mini --backend fem --shape sphere \
  --radius-mm 3 --depth-mm 0.5 --slide-mm 1 --release \
  --steps 120 --save-every 5 --video --out output/mini-slide
```

打开 `output/mini-slide/combined-video/indentation-combined.mp4`。省略 `--out` 可自动生成独立目录，终端会打印路径。重复实验请换目录，确认要覆盖已有结果时才加 `--overwrite`。

| 想改变什么 | 怎样改 |
| --- | --- |
| 传感器 | `--sensor` 选 `gelsight_mini`、`gf225`、`xense_n1`、`xense_photon` 或 `lab_white`。[尺寸与相机](../README.md#传感器与求解后端) |
| 后端 | `--backend fem` 用 FEM + SAP，`--backend mpm` 用 MPM + Legacy |
| 只下压并保持 | 去掉 `--slide-mm 1` 和 `--release`。只下压再抬起则保留 `--release` |
| 压头和轨迹 | `--shape star --radius-mm 4.5` 换五角星，`--offset-mm 1 0` 改起点，`--slide-mm -1` 沿负 X 滑动。[全部形状](../README.md#univtac-形状对照) |
| 记录频率 | `--steps` 是总步数，`--save-every` 是记录间隔。查接触峰值可用 `--save-every 1` |
| 相机与视频 | 默认输出内部触觉图像。加 `--camera` 保存外部场景帧，`--video` 自动录制并合成。只取物理数据可用 `--no-tactile-camera` 并省略外部相机和视频选项 |
| 离散精度 | `--refine-levels 2` 细化 FEM 接触网格或 MPM 表面读数。MPM 粒子和背景网格另用 `--particle-mm`、`--grid-mm`。[精度设置](../README.md#台架接触区细化) |
| 力图与力矩 | `--force-resolution 32 24` 设置宽、高，`--reference-mm 0 0 0` 设置传感器系力矩参考点 |

**实验室白光传感器。** 下面使用内置贴图。要直接用实验室图片，在命令末尾加 `--texture ./my_material.png`。

```bash
uv run --frozen python scripts/run_bench.py --sensor lab_white --backend mpm \
  --shape star --radius-mm 4.5 --depth-mm 0.3 --slide-mm 0.6 --release --camera \
  --out output/white-star
```

**力控和扭转。** 输入力的单位是 N，力矩为 N·m。负 Z 向下。力控不能同时指定压入深度或横滑距离。评估力误差前检查是否有准静态样本。

```bash
uv run --frozen python scripts/run_bench.py --backend fem --control force \
  --shape cylinder --force-n 0.005 0.002 -0.05 --torque-nm 0 0 0.000002 \
  --steps 90 --save-every 2 --release --video
```

## Franka 双指

抓取自由方块、抬升、保持再释放。用 `--compression-mm` 指定单侧压入目标。跨后端比较时应显式统一压入目标、抬升量、总步数和采样间隔。

```bash
uv run --frozen python scripts/run_grasp.py --sensor xense_photon --backend fem \
  --steps 260 --save-every 20 --lift-mm 25 --video --out output/photon-grasp
```

打开 `combined-video/grasp-combined.mp4`。根目录的 `run.json` 看 `grasp_succeeded` 和 `release_succeeded`，`state.npz` 看机械臂与物体运动。左右指各自的读数在 `left/`、`right/`。核对双侧载荷、实际离桌高度和释放结果，抬升目标不等于实际抬升量。

## 批量实验

第一个参数选 `press`、`slide` 或 `grasp`。默认运行两个后端，默认传感器为 Mini。下列命令相互独立，建议从第一条开始。

```bash
# 同一颗球，双后端对照，生成力图、六维力和内外相机同步视频
uv run --frozen python examples/run_experiments.py slide --sensor gelsight_mini --shape sphere --review --out output/paired-slide

# GF225 的 14 种压头，限定 FEM
uv run --frozen python examples/run_experiments.py press --sensor gf225 --shape univtac --backend fem

# 五款传感器双后端抓取，共 10 组
uv run --frozen python examples/run_experiments.py grasp --sensor all

# 完整台架横滑对照，共 140 组，耗时较长
uv run --frozen python examples/run_experiments.py slide --sensor all --shape univtac --review
```

- 台架省略 `--shape` 跑球、方块、圆柱。`univtac` 选 14 种，`all` 选 15 种。抓取不传 `--shape`。
- `--video` 给每次运行分别生成视频。`--review` 仅用于双后端台架，所有工况通过后生成 `manifest.json`、`video/GenTac-review.mp4`、`video/contacts.csv` 和接触图册。若中途有失败，先查 `summary.json` 中的 `passed` 和 `exit_code`。
- 批量入口使用固定轨迹。自定义深度、步数、力控或 `--optics` 时用单次入口。

## 离线渲染

复用已有物理记录，不再运行 Genesis。输入可以是台架目录、双指根目录或单指目录。重新生成同步视频需要原记录带外部相机，双指视频从抓取根目录生成。

```bash
# 使用前面的白光台架记录，先准备自己的图片
uv run --frozen python scripts/render_tactile.py output/white-star --texture ./my_material.png --video

# 使用第一条 Mini 记录，将同一段形变交给 Mitsuba
uv run --frozen --extra pathtrace python scripts/render_tactile.py output/mini-slide \
  --renderer pathtrace --spp 64 --out output/mini-trace --video
```

默认使用传感器自己的 `raster` 配置。改灯光或曝光用 `--optics ./my_optics.json`，换纹理用 `--texture`。离线入口按型号重新加载预设，原先自定义的配置或贴图需要再次传入。改硅胶、支撑板或接触轨迹要重跑物理。旧的 `examples/optics.json` 使用解析光照，查看默认物理光照时省略它。[渲染选项](../README.md#内部触觉相机)

## 画图与视频

```bash
# 读取 Mini 台架的第 13 个保存样本，索引从 0 开始
uv run --frozen python scripts/plot_indentation.py output/mini-slide --frame 12

# 为之前仅录了 --camera 的白光实验补做四视图视频
uv run --frozen python scripts/plot_indentation.py output/white-star --combined

# 从批量实验已有的清单重做双后端对照视频和图册
uv run --frozen python scripts/render_review.py output/paired-slide/manifest.json --shape-report
```

要把 Mini 的 Raster 和光追放进同一视频，先完成上面的 `mini-slide` 和 `mini-trace`，然后把以下内容保存为 `output/mini-optics.json`。目录相对清单文件解析。

```json
[
  {"comparison":"optics","sensor":"gelsight_mini","mode":"slide","shape":"sphere","runs":["mini-slide","mini-trace"]}
]
```

```bash
uv run --frozen python scripts/render_review.py output/mini-optics.json
```

更多组合见[多工况检查视频](../README.md#多工况检查视频)。没有外部相机帧的存档仍可重算内部 RGB、查看台架单帧，无法用 `--combined` 补录场景。

## 检查数据

先看 `run.json` 确认参数，再读 `state.npz`。下例找出保存样本中压缩力最大的时刻。双指数据可将路径换成 `output/photon-grasp/left/state.npz` 或右指对应路径。

```python
import numpy as np

with np.load("output/mini-slide/state.npz") as data:
    i = int(np.argmax(-data["contact_wrench"][:, 2]))
    print(data["time_s"][i], data["contact_wrench"][i])
    print(data["contact_force_map_n"][i].shape)
    print(data.files)
```

| 数据 | 数组与单位 |
| --- | --- |
| 表面、标记 | `surface_xyz_m`、`marker_id`、`marker_xyz_m`、`marker_disp_m`，位置和位移为 m |
| 力图、六维力 | `contact_force_map_n` 每格三轴力（N），`contact_wrench` 依次为 Fx、Fy、Fz（N）和 Tx、Ty、Tz（N·m） |
| 内外相机 | `tactile_rgb`、`tactile_depth_m`；外部场景为 `camera_rgb`，仅录制后可用，双指场景在根目录 |
| 台架接触诊断 | `indenter_center_m` 为实际压头中心，`surface_overlap_m` 为几何交叠估计（m）。MPM 结果可能受背景网格位置和表面外推影响 |

**实拍光学对照**使用 Taxim 格式球压数据，支持 Mini 和 GF225。以下是 Mini 示例，按实拍数据修改路径、颜色顺序、球半径和像素尺寸。

```bash
uv run --frozen python scripts/compare_optics.py ./dataPack.npz --sensor gelsight_mini --order bgr --radius-mm 2.35 --pitch-mm 0.0295
```

输出为 `metrics.json` 和 `comparison.png`。这里用理想球冠检查光学响应，不能据此判断接触求解精度。

## 旧入口

`scripts/run_indentation.py` 兼容转发到 `scripts/run_bench.py`。早期位移约束演示独立保留，研究真实接触时使用上面的台架或抓取入口。

```bash
uv run --frozen python examples/displacement_indentation.py --shape all --out output/displacement-demo
```
