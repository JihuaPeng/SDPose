# SDPose


This is the official implementation for "Pose-Anchored Structure–Depth Fusion for Monocular 3D Human Pose Estimation" on PyTorch platform.

## Dependencies

Make sure you have the following dependencies installed:

* pytorch >= 1.8.1
* matplotlib=3.1.0
* einops
* timm


## Dataset

### Human3.6M

1. Please refer to [H36M-Toolbox](https://github.com/CHUNYUWANG/H36M-Toolbox) to set up RGB images from the Human3.6M dataset.
2. Download `data_2d_h36m_cpn_ft_h36m_dbb.npz` from [VideoPose3D](https://github.com/facebookresearch/VideoPose3D/blob/main/DATASETS.md) and put it under `code_root/H36M-Toolbox/data/`.
3. Run `generate_labels_h36m.py` to generate labels (`h36m_train.pkl` and `h36m_validation.pkl`) for training and testing.
4. Move `h36m_train.pkl` and `h36m_validation.pkl` from `code_root/H36M-Toolbox/` to `code_root/SDPose/data/`.
5. Download (COCO) pretrained weights for [HRNet-32](https://drive.google.com/drive/folders/1nzM_OBV9LbAEA7HClC0chEyf_7ECDXYA) and place them under `code_root/ContextPose/data/`.

### MPI-INF-3DHP
The MPI-INF-3DHP dataset setting follows the [P-STMO](https://github.com/paTRICK-swk/P-STMO).
Please refer it to set up the MPI-INF-3DHP dataset (also under ./data directory).


## Depth Anything V2 Setup
We use [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) as a frozen depth foundation model to extract intermediate dense features from its DPT decoder.
Download the pretrained [Depth Anything V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) checkpoint and place it in `SDPose/Depth_Anything_V2/checkpoints/`.


## Human3.6M

### Training from scratch

```bash
python train.py --config experiments/human36m/human36m.yaml --backbone hrnet_32 --logdir ./logs
```
### Evaluating
```bash
python train.py --config experiments/human36m/human36m.yaml --backbone hrnet_32 --logdir ./logs --eval
```

## MPI-INF-3DHP
### Training from scratch
```bash
python train.py -f 1 -b 40 --train 1 --lr 0.0007 -lrd 0.97 --backbone hrnet_32
```

### Evaluating
```bash
python train.py -f 1 -b 40 --train 0 --reload 1 --backbone hrnet_32
```

