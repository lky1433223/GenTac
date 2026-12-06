# Optical data provenance

Derived from [UniVTAC at 0dafa10](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx/source/tacex_assets/tacex_assets/data/Sensors). See LICENSE-UniVTAC and LICENSE-Taxim. These files contain converted numerical data, with no executable checkpoints. They are reference profiles and have no device serial numbers or independent validation records.

* `gelsight_mini.npz` uses `GelSight_Mini/calibs/640x480`. The empty image is `dataPack.npz` field `f0` converted from BGR to RGB. Coefficients are `polycalib.npz` fields `grad_b, grad_g, grad_r` stacked along axis 2 in float32, following TacEx's channel correction. The 24 contact images are excluded. The calibration package is associated with this preset by UniVTAC. It does not establish the exact hardware revision of the source camera.
* `gf225.npz` uses `GF225/calibs/480x480`. It preserves the channel order of `vitai_bg.npy` and all four linear layers of `mlp_n2c_vitai5.pth`, read with PyTorch weights_only=True and stored as NumPy arrays. The ViTai renderer treats the channels as RGB. It does not use the Mini lookup table.

Original SHA-256 values

```
a728d126e6c6bea277ad2511c459af2f684829143be9d9d9cfce49932a169bc1  dataPack.npz
596341551a4eb3927b19d14bc1a3fe5e5ff5ac95207b8064c090442e1e294b56  polycalib.npz
fa2c4a70a12eb24571ffc53cf3afbc1874c5e2ceeadf1433b704974809c0cf28  vitai_bg.npy
6b26b9a8d436384b7cf92c85bb9057880d9f3bd0303899d97bfe3dc5ffee4275  mlp_n2c_vitai5.pth
```
