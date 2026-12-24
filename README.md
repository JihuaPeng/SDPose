# SDPose


This is the official implementation for "Pose-Anchored Structure–Depth Fusion for Monocular 3D Human Pose Estimation" on PyTorch platform.

## Dependencies

Make sure you have the following dependencies installed:

* pytorch >= 1.8.1
* matplotlib=3.1.0
* einops
* timm


## Dataset

The Human3.6M dataset and HumanEva dataset setting follow the [VideoPose3D](https://github.com/facebookresearch/VideoPose3D).
Please refer to it to set up the Human3.6M dataset (under ./data directory).

The MPI-INF-3DHP dataset setting follows the [P-STMO](https://github.com/paTRICK-swk/P-STMO).
Please refer it to set up the MPI-INF-3DHP dataset (also under ./data directory).


## Training from scratch

```bash
python train.py --config experiments/human36m/human36m.yaml --backbone hrnet_32 --logdir ./logs
```
## Evaluating
```bash
python train.py --config experiments/human36m/human36m.yaml --backbone hrnet_32 --logdir ./logs --eval
```
