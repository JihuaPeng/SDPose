## Our PoseFormer model was revised from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py

import math
from functools import partial
from einops import rearrange

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_

from timm.models.layers import DropPath
import torch_dct as dct




class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x



class FDSR(nn.Module):
    def __init__(self, dim, drop_path, mlp_ratio=2, act_layer=nn.GELU, drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        hidden_features = int(dim * mlp_ratio)
        self.norm = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=hidden_features, out_features=dim, act_layer=act_layer, drop=drop)
        self.drop_path = drop_path

    def _fdsr(self, x):
        x = dct.dct(x.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        x = self.mlp(x)
        x = dct.idct(x.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        return x

    def forward(self, x):
        b, l, p, c = x.shape
        x = rearrange(x, 'b l p c -> (b l) p c')
        x = x + self.drop_path(self._fdsr(self.norm(x)))
        x = rearrange(x, '(b l) p c -> b l p c', b=b, l=l)
        return x



class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_bias=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if attn_bias is not None:
            attn = attn + attn_bias

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, attn_bias=None):
        x = x + self.drop_path(self.attn(self.norm1(x), attn_bias=attn_bias))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class SDF(nn.Module):
    def __init__(self, dim, drop_path, mlp_ratio=2, norm_layer=nn.LayerNorm):
        super().__init__()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.sdf_gate = nn.Parameter(torch.ones(1, 1, 1, dim))   # channel-wise
        self.norm = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=0.)
        self.drop_path = drop_path

    def forward(self, sampled_visual_features, depth_priors, residual):
        gamma = torch.sigmoid(self.sdf_gate)
        out_fused = (1 - gamma) * sampled_visual_features + gamma * depth_priors

        x = residual + self.drop_path(out_fused)
        x = x + self.drop_path(self.mlp(self.norm(x)))
        return x


class PoseAnchoredBlock(nn.Module):

    def __init__(self, feature_dim_list, dim, num_heads, num_samples, qkv_bias=False, drop_path=0., mlp_ratio=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_heads = num_heads
        self.num_samples = num_samples
        head_dim = dim // num_heads
        self.norm1 = norm_layer(dim)
        self.attention_weights = nn.Linear(dim, num_heads * num_samples)
        self.sampling_offsets = nn.Linear(dim, 2 * num_heads * num_samples)
        self.embed_proj = nn.ModuleList([nn.Linear(dim_in, head_dim) for dim_in in feature_dim_list])

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.depth_proj = nn.Linear(128, head_dim)
        self.attention_weights_dep = nn.Linear(dim, num_heads * num_samples)
        self.sampling_offsets_dep = nn.Linear(dim, 2 * num_heads * num_samples)

        self.sdf = SDF(dim=dim, drop_path=self.drop_path, mlp_ratio=mlp_ratio, norm_layer=norm_layer)

        self.fdsr = FDSR(dim=dim, drop_path=self.drop_path, mlp_ratio=mlp_ratio, norm_layer=norm_layer)

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = 0.01 * (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.num_heads, 1, 2).repeat(1, self.num_samples, 1)
        for i in range(self.num_samples):
            grid_init[:, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)

    def forward(self, x, ref, features_list, depth_maps):
        x_0, x_vis, x_dep = x[:, :1], x[:, 1:5], x[:, 5:]
        b, l, p, c = x_vis.shape
        residual = x_vis
        x_vis = self.norm1(x_vis + x_0)

        weights = self.attention_weights(x_vis).view(b, l, p, self.num_heads, self.num_samples)
        weights = F.softmax(weights, dim=-1).unsqueeze(-1) # b, l, p, num_heads, num_samples, 1
        offsets = self.sampling_offsets(x_vis).reshape(b, l, p, self.num_heads*self.num_samples, 2).tanh()
        pos_vis = offsets + ref.view(b, 1, p, 1, -1)
        features_sampled = [
            F.grid_sample(features, pos_vis[:, idx], padding_mode='border', align_corners=True).permute(0, 2, 3, 1).contiguous() \
            for idx, features in enumerate(features_list)]


        weights_dep = self.attention_weights_dep(x_dep).view(b, p, self.num_heads, self.num_samples)
        weights_dep = F.softmax(weights_dep, dim=-1).unsqueeze(-1) # b, l, p, num_heads, num_samples, 1
        offsets_dep = self.sampling_offsets_dep(x_dep).reshape(b, p, self.num_heads*self.num_samples, 2).tanh()
        pos_dep = offsets_dep + ref.view(b, p, 1, -1)
        depth_sampled = F.grid_sample(
            depth_maps,    
            pos_dep,    
            padding_mode='border',
            align_corners=True
        )  
        depth_sampled = depth_sampled.permute(0, 2, 3, 1).contiguous()  
        depth_sampled = self.depth_proj(depth_sampled)  

        depth_sampled = depth_sampled.view(b, p, self.num_heads, self.num_samples, -1)
        depth_priors = (weights_dep * depth_sampled).sum(dim=-2).view(b, p, -1)

        depth_priors = depth_priors.unsqueeze(1)
        depth_priors_ = depth_priors.expand(-1, l, -1, -1)


        features_sampled = [embed(features_sampled[idx]) for idx, embed in enumerate(self.embed_proj)]
        features_sampled = torch.stack(features_sampled, dim=1)
        sampled_visual_features = (weights * features_sampled.view(b, l, p, self.num_heads, self.num_samples, -1)).sum(dim=-2).view(b, l, p, -1)
        
        x_fuse = self.sdf(sampled_visual_features, depth_priors_, residual)

        x_fuse = self.fdsr(x_fuse)

        x = torch.cat([x_0,x_fuse,depth_priors], dim=1)
        return x


class PoseAnchored(nn.Module):
    def __init__(self, config=None, backbone='hrnet_32', num_joints=17, in_chans=2,
                 num_heads=8, mlp_ratio=2., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.2,  norm_layer=None):
        super().__init__()

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        base_dim = config.base_dim
        embed_dim_ratio = config.embed_dim_ratio
        depth = config.levels
        out_dim = 3    
        self.levels = config.levels
        embed_dim = embed_dim_ratio * (self.levels+1)

        self.coord_embed = nn.Linear(in_chans, embed_dim_ratio)

        if backbone in ['hrnet_32', 'hrnet_48']:
            feature_dim_list = [base_dim, base_dim * 2, base_dim * 4, base_dim * 8]
        elif backbone == 'cpn':
            feature_dim_list = [base_dim] * 4

        self.feat_embed = nn.ModuleList([nn.Linear(dim_in, embed_dim_ratio) for dim_in in feature_dim_list])

        self.Spatial_pos_embed = nn.Parameter(torch.zeros(1, 1+self.levels+1, num_joints, embed_dim_ratio))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        self.joint_interaction = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])

        self.scale_wise_fusion = nn.ModuleList([
            Block(
                dim=embed_dim_ratio, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])

        self.poseanchored_blocks = nn.ModuleList([
            PoseAnchoredBlock(feature_dim_list=feature_dim_list, dim=embed_dim_ratio, num_heads=4, num_samples=4, qkv_bias=qkv_bias, drop_path=dpr[i])
            for i in range(depth)])

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, out_dim),
        )


        self.depth_embed = nn.Sequential(
            nn.LayerNorm(embed_dim_ratio),
            nn.Linear(embed_dim_ratio, embed_dim_ratio),
        )


    def forward(self, keypoints_2d, ref, features_list, depth_maps):
        b, p, c = keypoints_2d.shape
        x_pose = self.coord_embed(keypoints_2d)

        features_ref_list = [
            F.grid_sample(features, ref.unsqueeze(-2), align_corners=True).squeeze(-1).permute(0, 2, 1).contiguous() \
            for features in features_list]
        features_ref_list = [embed(features_ref_list[idx]) \
                             for idx, embed in enumerate(self.feat_embed)]

        depth_ref = F.grid_sample(depth_maps, ref.unsqueeze(-2), align_corners=True).squeeze(-1).permute(0, 2, 1).contiguous() 
        depth_ref = self.depth_embed(depth_ref)

        x = torch.stack([x_pose,*features_ref_list,depth_ref], dim=1) 
        x += self.Spatial_pos_embed
        x = self.pos_drop(x)
        
        for blk in self.poseanchored_blocks:
            x = blk(x, ref, features_list, depth_maps)

        x_pose, x_fuse = x[:, :1], x[:, 1:5]

        x = torch.cat([x_pose, x_fuse], dim=1)

        x = rearrange(x, 'b l p c -> (b p) l c')

        for blk in self.scale_wise_fusion:
            x = blk(x)
        x = rearrange(x, '(b p) l c -> b p (l c)', b=b)

        for blk in self.joint_interaction:
            x = blk(x, attn_bias=None)

        x = self.head(x).view(b, 1, p, -1)
        return x

