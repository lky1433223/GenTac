# GenTac 完整流程

在仓库根目录按 [README](../README.md) 安装后运行。每个示例都会执行真实仿真、光学计算、独立视频导出和综合展示。只想处理已有存档时使用 [scripts](../scripts)，不会重复仿真。

每次完整仿真默认导出 5 个物理视频（scene、physics、force、wrench、marker），另有触觉视频和综合检查视频。物理视频和综合检查视频均默认使用 Volume。想观察表面时，在示例的物理渲染命令末尾加上 `"--view", "surface"`，在 Review 命令中加上 `"--physics-view", "surface"`。需要排查问题时，单独运行 `python scripts/render_physics.py 实验目录 --type debug`。

每个示例直接调用 `scripts/` 下的命令。打开示例即可修改传感器、后端、动作和渲染参数。运行前会打印完整命令，加 `--dry-run` 只预览命令，不启动仿真或写入结果。例如 `python examples/02_sliding.py --dry-run`。

| 命令 | 实验 |
| --- | --- |
| `python examples/00_full_experiment.py` | 四款传感器、双后端、15 种压头、4 套动作，共 480 组 |
| `python examples/01_indentation.py` | 球头下压、保持、释放 |
| `python examples/02_sliding.py` | 沿 X 方向滑动 |
| `python examples/03_twisting.py` | 圆柱下压后绕 Z 轴旋转 30° |
| `python examples/04_grasp.py` | Franka 双指抓取、抬升、保持和释放 |
| `python examples/05_compare_backends.py` | 同轨迹 FEM 与 MPM，并排检查 |
| `python examples/06_compare_sensors.py` | 五款传感器分别仿真，按时间对照 |
| `uv run --frozen --extra pathtrace python examples/07_compare_optics.py` | 复用一份物理记录，对照 Raster 与 32 spp 光追 |
| `python examples/08_custom_texture.py --texture ./material.png` | 方形白光传感器，省略贴图使用内置图 |
| `python examples/09_shape_collection.py` | 逐个运行 UniVTAC 14 种接触形状，耗时较长 |
| `python examples/10_force_control.py` | 圆柱法向加载后施加绕 Z 力矩，再卸载 |

程序会打印输出目录。比较实验的各次运行分别存放，综合对照视频在本次实验根目录。长流程建议先跑单组，运行开销取决于接触状态、离散精度和光学分辨率。

## 00 全量实验

默认 `GPU_WORKERS = {}` 串行执行。设置 `GPU_WORKERS = {2: 2, 3: 4}` 或传入 `--gpu-workers 2:2 3:4` 可启用 6 个并发任务，仿真和光照均默认使用 CUDA。单卡并发可用 `--gpu-workers 3:2`。文件顶部的 `SIM_DEVICE` 和 `RASTER_DEVICE` 可分别指定 `"cpu"` 或 `"cuda"`，命令行的 `--sim-device`、`--raster-device` 优先。串行且未显式指定设备时，仿真沿用 `GENTAC_DEVICE` 或 CPU，光照用 CPU。详见[多 GPU 并行与日志](../README.md#多-gpu-并行)。

直接编辑 [00_full_experiment.py](00_full_experiment.py) 顶部的四个元组。默认包含 GelSight Mini、GF225、Xense Photon 和 Lab White，不含 N1。压头覆盖 09 中的 14 种形状和额外的方块 `box`。每个组合分别运行 `press`、`slide`、`twist` 和 [combined](../configs/motions/combined.yaml)。连续动作在同一次仿真中下压 0.5 mm、沿 +X 滑动 1 mm、绕 Z 旋转 30° 后释放。每套动作各 120 组，使用 [collection.yaml](../configs/collection.yaml) 中的 4.5 mm 名义半径、250 Hz 采样和完整存档。

例如先用一个压头比较两个后端，只需把文件顶部的选择改成下面这样。

```python
SENSORS = ("gelsight_mini",)
BACKENDS = ("fem", "mpm")
SHAPES = ("sphere",)
MOTIONS = ("combined",)
```

```bash
python examples/00_full_experiment.py --dry-run
python examples/00_full_experiment.py --gpu-workers 2:2 3:4 --dry-run
python examples/00_full_experiment.py --out output/full01
python examples/00_full_experiment.py --resume output/full01
```

- 批次按传感器、后端、压头、动作逐层建目录。每组直接调用四个 scripts 入口，使用 Raster 和 Volume。全部跑完会有 3360 个视频，另有物理和光学数组。
- `--resume` 按当前选择检查已保存的仿真配置和产物。已完成的组跳过，已有仿真可继续渲染，已生成的独立视频无需重复导出。中断的仿真从该组起点重跑。若存档损坏或仿真配置不匹配，会记录失败并保留原文件。更改光学参数或代码后想全部重算时请使用新目录。
- `--resume output/full01 --dry-run` 仅预览待执行命令。不要同时启动两个进程写同一批次。单组失败后继续，Ctrl+C 可停止整个批次。
- `summary.csv` 按组合更新，保留本次筛选范围外的记录。耗时为批处理记录到的各次尝试累计秒数，形变和交叠单位为 m，力为 N。状态 `ok` 只说明流程完成，不表示物理精度通过验证。
