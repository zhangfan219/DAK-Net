import numpy as np
import os
import torch
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet
from pretrainedmodels import se_resnet50
from transformers import ViTModel, ViTConfig
from torch import nn
from torchvision.models import resnext101_32x8d
from torchvision.ops import FeaturePyramidNetwork
import config as c
from freia_funcs import *
import torchvision


MODEL_DIR = './models'


def get_nf(input_dim=c.n_feat, channels_hidden=c.channels_hidden_teacher):
    nodes = list()
    if c.pos_enc:
        nodes.append(InputNode(c.pos_enc_dim, name='input'))
    nodes.append(InputNode(input_dim, name='input'))
    for k in range(c.n_coupling_blocks):
        nodes.append(Node([nodes[-1].out0], permute_layer, {'seed': k}, name=F'permute_{k}'))
        if c.pos_enc:
            nodes.append(Node([nodes[-1].out0, nodes[0].out0], glow_coupling_layer_cond,
                              {'clamp': c.clamp,
                               'F_class': F_conv,
                               'cond_dim': c.pos_enc_dim,
                               'F_args': {'channels_hidden': channels_hidden,
                                          'kernel_size': c.kernel_sizes[k]}},
                              name=F'conv_{k}'))
        else:
            nodes.append(Node([nodes[-1].out0], glow_coupling_layer_cond,
                              {'clamp': c.clamp,
                               'F_class': F_conv,
                               'F_args': {'channels_hidden': channels_hidden,
                                          'kernel_size': c.kernel_sizes[k]}},
                              name=F'conv_{k}'))
    nodes.append(OutputNode([nodes[-1].out0], name='output'))
    nf = ReversibleGraphNet(nodes, n_jac=1)
    return nf


import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet


class FeatureExtractor(nn.Module):
    def __init__(self, layer_indices=[10, 20, 35]):
        super(FeatureExtractor, self).__init__()
        self.feature_extractor = EfficientNet.from_pretrained('efficientnet-b5')
        self.layer_indices = sorted(layer_indices)

        # 多尺度特征融合模块
        self.fusion_blocks = nn.ModuleDict()
        for i, idx in enumerate(self.layer_indices[1:]):
            # 通道调整 + 空间上采样
            self.fusion_blocks[f'fusion_{idx}'] = nn.Sequential(
                nn.Conv2d(self._get_channel(idx), self._get_channel(self.layer_indices[0]), 1),
                nn.Upsample(scale_factor=2 ** (i + 1), mode='bilinear', align_corners=True)
            )
        if len(layer_indices) == 1:
            self.final_fusion = nn.Identity()
        else:
            # 最终融合卷积
            self.final_fusion = nn.Sequential(
                nn.Conv2d(len(self.layer_indices) * self._get_channel(self.layer_indices[0]), 304, 1),
                nn.ReLU(),
                nn.Conv2d(304, 304, 3, padding=1)
            )

    def _get_channel(self, layer_idx):
        """获取指定层的输出通道数"""
        return self.feature_extractor._blocks[layer_idx]._block_args.output_filters

    def forward(self, x):
        features = []
        x = self.feature_extractor._swish(self.feature_extractor._bn0(
            self.feature_extractor._conv_stem(x)))

        # 提取多尺度特征
        for idx, block in enumerate(self.feature_extractor._blocks):
            x = block(x)
            if idx in self.layer_indices:
                features.append(x)
                if idx == self.layer_indices[-1]:
                    break

        # 特征对齐与融合
        fused = [features[0]]
        for i, feat in enumerate(features[1:]):
            fused.append(self.fusion_blocks[f'fusion_{self.layer_indices[i + 1]}'](feat))

        # 多尺度拼接
        fused_feat = torch.cat([
            F.interpolate(f, scale_factor=2 ** i, mode='bilinear', align_corners=True)
            for i, f in enumerate(fused)
        ], dim=1)

        # 最终特征融合
        return self.final_fusion(fused_feat)

'''
class FeatureExtractor(nn.Module):
    def __init__(self, layer_idx=7):
        super(FeatureExtractor, self).__init__()
        # 加载预训练ResNet-50
        self.model = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

        # 精确截取特征层：保留到layer3的第3个block
        self.features = nn.Sequential(
            self.model.conv1,       # 输出尺寸: 384x384 (输入768x768)
            self.model.bn1,
            self.model.relu,
            self.model.maxpool,    # 输出尺寸: 192x192

            self.model.layer1,      # 输出尺寸: 192x192 (通道256)
            self.model.layer2,      # 输出尺寸: 96x96 (通道512)
            self.model.layer3[:3]   # 输出尺寸: 48x48 (通道1024)
        )

        # 增强型适配层设计
        self.adapt_conv = nn.Sequential(
            nn.Conv2d(1024, 768, kernel_size=3, padding=1, stride=2),  # 下采样至24x24
            nn.BatchNorm2d(768),
            nn.ReLU(inplace=True),
            nn.Conv2d(768, 304, kernel_size=1),  # 通道压缩至304
            nn.BatchNorm2d(304),
            nn.ReLU(inplace=True)
        )

        # 权重初始化
        for m in self.adapt_conv:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        x = self.features(x)      # 输出尺寸: 48x48, 通道1024
        x = self.adapt_conv(x)    # 输出尺寸: 24x24, 通道304
        return x


class FeatureExtractor(nn.Module):
    def __init__(self, layer_idx=35):
        super(FeatureExtractor, self).__init__()
        self.feature_extractor = EfficientNet.from_pretrained('efficientnet-b5')
        self.layer_idx = layer_idx

    def forward(self, x):
        x = self.feature_extractor._swish(self.feature_extractor._bn0(self.feature_extractor._conv_stem(x)))
        # Blocks
        for idx, block in enumerate(self.feature_extractor._blocks):
            drop_connect_rate = self.feature_extractor._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.feature_extractor._blocks)  # scale drop connect_rate
            x = block(x, drop_connect_rate=drop_connect_rate)
            if idx == self.layer_idx:
                return x

class FeatureExtractor(nn.Module):
    def __init__(self, layer_idx=3):  # 修改为更深的层（如layer4）
        super(FeatureExtractor, self).__init__()
        self.model = se_resnet50(pretrained='imagenet')
        self.model.avg_pool = nn.Identity()
        self.model.last_linear = nn.Identity()

        # 获取SE-ResNet50的层定义
        self.layers = [
            nn.Sequential(self.model.layer0),  # 初始层（Conv+BN+ReLU+MaxPool）
            self.model.layer1,
            self.model.layer2,
            self.model.layer3,
            self.model.layer4
        ]
        self.layer_idx = layer_idx
        # 冻结指定层之前的所有参数
        for i in range(self.layer_idx + 1):  # +1 包含目标层本身
            for param in self.layers[i].parameters():
                param.requires_grad_(False)

    def forward(self, x):
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx == self.layer_idx:
                return x
        return x
        
class FeatureExtractor(nn.Module):
    def __init__(self, layer_idx=4):
        super(FeatureExtractor, self).__init__()
        # 加载预训练的 ResNeXt-101
        backbone = resnext101_32x8d(weights=True)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 输出通道 256
        self.layer2 = backbone.layer2  # 输出通道 512
        self.layer3 = backbone.layer3  # 输出通道 1024
        self.layer4 = backbone.layer4  # 输出通道 2048

        # 添加特征金字塔网络（FPN）
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[256, 512, 1024, 2048],
            out_channels=256  # 统一输出通道数
        )
        self.layer_idx = layer_idx

    def forward(self, x):
        # 基础特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        c1 = self.layer1(x)  # [B, 256, H/4, W/4]
        c2 = self.layer2(c1)  # [B, 512, H/8, W/8]
        c3 = self.layer3(c2)  # [B, 1024, H/16, W/16]
        c4 = self.layer4(c3)  # [B, 2048, H/32, W/32]

        # 多尺度特征融合
        features = {
            'c1': c1,
            'c2': c2,
            'c3': c3,
            'c4': c4
        }
        fpn_features = self.fpn(features)

        # 根据 layer_idx 返回指定层特征
        if self.layer_idx == 1:
            return fpn_features['c1']
        elif self.layer_idx == 2:
            return fpn_features['c2']
        elif self.layer_idx == 3:
            return fpn_features['c3']
        elif self.layer_idx == 4:
            return fpn_features['c4']

class FeatureExtractor(nn.Module):
    def __init__(self, layer_idx):
        super(FeatureExtractor, self).__init__()
        # 加载预训练ViT模型
        # self.vit = ViTModel.from_pretrained("./ViT/vit-base-patch16-224")  # 指向本地路径
        self.vit = ViTModel.from_pretrained("./ViT/dino-vitb8")  # 指向本地路径
        self.vit = self.vit.to(c.device)
        self.layer_idx = layer_idx


    def forward(self, x):
        norm_mean = torch.tensor(c.norm_mean).view(1, 3, 1, 1).to(x.device)  # 动态匹配设备
        norm_std = torch.tensor(c.norm_std).view(1, 3, 1, 1).to(x.device)

        # ViT输入预处理：调整尺寸并归一化
        x = F.interpolate(x, size=(224, 224), mode='bilinear')
        x = (x - norm_mean) / norm_std  # 此时所有张量均在相同设备

        # 提取指定层特征
        outputs = self.vit(x, output_hidden_states=True)
        features = outputs.hidden_states[self.layer_idx]  # [B, seq_len, feat_dim]

        # 将序列转换为2D特征图
        b, seq_len, d = features.shape
        h = w = int(seq_len ** 0.5)
        features = features[:, 1:].view(b, h, w, d).permute(0, 3, 1, 2)  # 忽略CLS token

        return features
'''
def positionalencoding2d(D, H, W):
    """
    taken from https://github.com/gudovskiy/cflow-ad
    :param D: dimension of the model
    :param H: H of the positions
    :param W: W of the positions
    :return: DxHxW position matrix
    """
    if D % 4 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with odd dimension (got dim={:d})".format(D))
    P = torch.zeros(D, H, W)
    # Each dimension use half of D
    D = D // 2
    div_term = torch.exp(torch.arange(0.0, D, 2) * -(np.log(1e4) / D))
    pos_w = torch.arange(0.0, W).unsqueeze(1)
    pos_h = torch.arange(0.0, H).unsqueeze(1)
    P[0:D:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, H, 1)
    P[1:D:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, H, 1)
    P[D::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, W)
    P[D + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, W)
    return P.to(c.device)[None]

class CustomUnshuffle(nn.Module):
    def __init__(self, downscale_factor):
        super().__init__()
        self.downscale_factor = downscale_factor

    def forward(self, x):
        b, c, h, w = x.shape
        factor = self.downscale_factor
        # 确保输入尺寸可被下采样因子整除
        if h % factor != 0 or w % factor != 0:
            raise ValueError(f"输入尺寸 ({h}, {w}) 必须能被 {factor} 整除")
        out_h, out_w = h // factor, w // factor
        out_c = c * (factor ** 2)
        # 重塑张量并交换维度以匹配PixelUnshuffle的行为
        x = x.view(b, c, out_h, factor, out_w, factor)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, out_c, out_h, out_w)
        return x

class Model(nn.Module):
    def __init__(self, nf=True, n_blocks=c.n_coupling_blocks, channels_hidden=c.channels_hidden_teacher):
        super(Model, self).__init__()

        if not c.pre_extracted:
            self.feature_extractor = FeatureExtractor(layer_indices=c.extract_layer)

        if nf:
            self.net = get_nf()
        else:
            self.net = Student(channels_hidden=channels_hidden, n_blocks=n_blocks)

        if c.pos_enc:
            self.pos_enc = positionalencoding2d(c.pos_enc_dim, c.map_len, c.map_len)

        self.unshuffle = CustomUnshuffle(c.depth_downscale)



    def forward(self, x, depth):
        if not c.pre_extracted and c.mode != 'depth':
            with torch.no_grad():
                f = self.feature_extractor(x)
        else:
            f = x

        if c.mode == 'RGB':
            inp = f
        elif c.mode == 'depth':
            inp = self.unshuffle(depth)
        elif c.mode == 'combi':
            inp = torch.cat([f, self.unshuffle(depth)], dim=1)
        else:
            raise RuntimeError('no valid mode selected, choose from {\'RGB\', \'depth\', \'combi\'}')

        if c.pos_enc:
            cond = self.pos_enc.tile(inp.shape[0], 1, 1, 1)
            z = self.net([cond, inp])
        else:
            z = self.net(inp)
        jac = self.net.jacobian(run_forward=False)[0]
        return z, jac
'''


class Model(nn.Module):
    def __init__(self, nf=True, n_blocks=c.n_coupling_blocks,channels_hidden=c.channels_hidden_teacher):
        super(Model, self).__init__()

        # 1. 初始化网络核心模块（必须显式定义 self.net）
        if nf:
            self.net = get_nf()  # 教师模型分支
        else:
            self.net = Student(channels_hidden=channels_hidden, n_blocks=n_blocks)  # 学生模型分支

        # 2. 其他模块初始化
        if not c.pre_extracted:
            self.feature_extractor = FeatureExtractor(layer_idx=c.extract_layer)  # 教师特征提取器


        self.student_feature_extractor = FeatureExtractor(layer_idx=c.extract_layer)  # 学生特征提取器
        self.wmb = WeightMaskBlock()  # WMB模块

        # 3. 位置编码与下采样
        if c.pos_enc:
            self.pos_enc = positionalencoding2d(c.pos_enc_dim, c.map_len, c.map_len)
        self.unshuffle = CustomUnshuffle(c.depth_downscale)  # 深度图下采样


    def forward(self, x, depth):
        # 教师网络特征提取
        if not c.pre_extracted and c.mode != 'depth':
            with torch.no_grad():
                f_teacher = self.feature_extractor(x)  # 从原始图像提取
        else:
            f_teacher = x  # 直接使用预提取特征

        # 学生网络分块处理（非对称输入）
        if c.asymmetric_student:
            if not c.pre_extracted:
                # 分块原始图像（3通道）
                patches = generate_patches(x, patch_size=c.depth_downscale)
            else:
                # 分块预提取特征（304通道）
                patches = generate_patches(f_teacher, patch_size=c.depth_downscale)

            B, num_patches = patches.shape[:2]
            student_features = []
            for i in range(num_patches):
                patch = patches[:, i]
                if not c.pre_extracted:
                    # 从原始图像分块提取特征（需调用EfficientNet）
                    with torch.no_grad():
                        feat = self.student_feature_extractor(patch)
                else:
                    # 直接使用预提取特征分块（无需特征提取）
                    feat = patch
                student_features.append(feat)

            # 重组学生特征图并调整尺寸
            f_student = torch.stack(student_features, dim=1).mean(dim=1)  # 聚合为 [B, C, H_s, W_s]

            # 调整学生特征图尺寸以匹配教师特征图
            if f_student.shape[-2:] != f_teacher.shape[-2:]:
                f_student = F.interpolate(
                    f_student,
                    size=f_teacher.shape[-2:],  # 目标尺寸为教师特征图的 H 和 W
                    mode='bilinear',
                    align_corners=False
                )
        else:
            f_student = f_teacher

        # 应用WMB模块
        C_i = self.wmb(f_teacher, f_student)

        # 组合输入（根据模式选择）
        if c.mode == 'RGB':
            inp = C_i
        elif c.mode == 'depth':
            inp = self.unshuffle(depth)
        elif c.mode == 'combi':
            inp = torch.cat([C_i, self.unshuffle(depth)], dim=1)
        else:
            raise RuntimeError('Invalid mode')

        # 后续网络处理
        if c.pos_enc:
            cond = self.pos_enc.tile(inp.shape[0], 1, 1, 1)
            z = self.net([cond, inp])
        else:
            z = self.net(inp)

        jac = self.net.jacobian(run_forward=False)[0]
        return z, jac
'''

class res_block(nn.Module):
    def __init__(self, channels):
        super(res_block, self).__init__()
        self.l1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.l2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU()
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        inp = x
        x = self.l1(x)
        x = self.bn1(x)
        x = self.act(x)

        x = self.l2(x)
        x = self.bn2(x)
        x = self.act(x)
        x = x + inp
        return x


class Student(nn.Module):
    def __init__(self, channels_hidden=c.channels_hidden_student, n_blocks=c.n_st_blocks):
        super(Student, self).__init__()
        inp_feat = c.n_feat if not c.pos_enc else c.n_feat + c.pos_enc_dim
        self.conv1 = nn.Conv2d(inp_feat, channels_hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels_hidden, c.n_feat, kernel_size=3, padding=1)
        self.res = list()
        for _ in range(n_blocks):
            self.res.append(res_block(channels_hidden))
        self.res = nn.ModuleList(self.res)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.act = nn.LeakyReLU()

    def forward(self, x):
        if c.pos_enc:
            x = torch.cat(x, dim=1)

        x = self.act(self.conv1(x))
        for i in range(len(self.res)):
            x = self.res[i](x)

        x = self.conv2(x)
        return x

    def jacobian(self, run_forward=False):
        return [0]


def save_weights(model, suffix):
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    model.to('cpu')
    torch.save(model.net.state_dict(), join(MODEL_DIR, f'{c.modelname}_{c.class_name}_{suffix}.pth'))
    print(suffix+' saved')
    model.to(c.device)


def load_weights(model, suffix):
    model.net.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'{c.modelname}_{c.class_name}_{suffix}.pth')))
    model.eval()
    model.to(c.device)
    return model
