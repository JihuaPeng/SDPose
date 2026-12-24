import torch
from torch import nn

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'ContextPose'))

from Depth_Anything_V2.depth_anything_v2.dpt_feat import DepthAnythingV2

import pdb
import numpy as np

import math
import torch.nn.functional as F

from model import pose_hrnet
from model.sdpose_former import PoseAnchored



class SDPose(nn.Module):
    def __init__(self, config, device=None):
        super().__init__()

        if device is None:
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        elif not isinstance(device, torch.device):
            device = torch.device(device)

        self.num_joints = config.model.backbone.num_joints

        self.backbone = pose_hrnet.get_pose_net(config.model.backbone)

        if config.model.backbone.fix_weights:
            print("model backbone weights are fixed")
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.poseanchored = PoseAnchored(config.model.poseformer)

        ##### Depth Anything V2########
        depth_cfg = config.model.depth_anything

        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }

        self.depth_model = DepthAnythingV2(**model_configs[depth_cfg.encoder])
        self.depth_model.load_state_dict(
                torch.load(depth_cfg.ckpt, map_location='cpu')
        )
        self.depth_model = self.depth_model.to(device).eval()

        for p in self.depth_model.parameters():
            p.requires_grad = False


    def forward(self, images, keypoints_2d_cpn, keypoints_2d_cpn_crop):
        device = keypoints_2d_cpn.device

        images = images.permute(0, 3, 1, 2).contiguous()

        # === prepare for depth model input
        images_for_depth = images.clone()   # (B, 3, H, W)
        B, C, H, W = images_for_depth.shape
        new_H = math.ceil(H / 14) * 14
        new_W = math.ceil(W / 14) * 14

        images_for_depth = F.interpolate(images_for_depth, (new_H, new_W), mode="bilinear", align_corners=True)  # (B, 3, 266, 196)


        keypoints_2d_cpn_crop[..., :2] /= torch.tensor([192//2, 256//2], device=device)
        keypoints_2d_cpn_crop[..., :2] -= torch.tensor([1, 1], device=device)

        # forward backbone
        features_list = self.backbone(images) 

        depth, depth_maps = self.depth_model(images_for_depth)   # depth (B, 266, 196), depth_maps (B, 128, 152, 112)
    
        depth_maps = F.interpolate(
            depth_maps,
            size=(H, W),    # 原图 256,192
            mode="bilinear",
            align_corners=True
        )

        keypoints_3d = self.poseanchored(keypoints_2d_cpn, keypoints_2d_cpn_crop, features_list, depth_maps)

        # (B, 1, P, 3) -> (B, 1, 1, P, 3) to match run_3dhp expected 5D format
        # keypoints_3d = keypoints_3d.unsqueeze(1)

        return keypoints_3d, keypoints_3d

