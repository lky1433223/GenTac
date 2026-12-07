# 固定示例

从仓库根目录执行。首次使用先按根目录 README 同步依赖。

## 固定台架球形压入

使用默认 Mini 参考预设、3 mm 球半径和 0.5 mm 目标压入量，输出表面与标记轨迹。

```bash
uv run --frozen python scripts/run_indentation.py
```

## 双后端对照

以下命令分别复现球形压入、方块横拖和 Franka 抓取。每组会依次运行 FEM 与 MPM，汇总结果写入本次运行的 `summary.json`。省略台架的 `--shape` 会依次运行球、方块和圆柱。

```bash
uv run --frozen python examples/run_experiments.py press --shape sphere
uv run --frozen python examples/run_experiments.py slide --sensor gf225 --shape box --video
uv run --frozen python examples/run_experiments.py grasp --sensor gelsight_mini
```

## 方形白光传感器

使用内置灰度测试材质可直接运行以下示例。加上 `--texture ./my_material.png` 可替换为自己的图片。

```bash
uv run --frozen python examples/run_experiments.py slide --sensor lab_white --shape star --radius-mm 4.5 --review
```

## 多形状接触

以下命令运行四款传感器各 14 类压头的 FEM 和 MPM 台架对照，按同帧生成视频、按各自峰值生成接触图与 CSV。可将 `all` 改为单款传感器，或将 `univtac` 改成 `star`、`torus` 等单个形状。

```bash
uv run --frozen python examples/run_experiments.py slide --sensor all --shape univtac --review
```

## 位移约束原型

依次运行球、立方体、圆柱和楔形压头的 RGB 演示。用 `--out` 指定本次演示的结果目录。

```bash
uv run --frozen python examples/displacement_indentation.py --shape all --out output/displacement-demo
```
