import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AdaptiveScaleSelection(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.in_channels = in_channels

        # 多尺度特征提取器
        self.scale1 = nn.Conv2d(in_channels, in_channels, 1, padding=0)
        self.scale2 = nn.Conv2d(in_channels, in_channels, 3, padding=1, dilation=1)
        self.scale3 = nn.Conv2d(in_channels, in_channels, 3, padding=2, dilation=2)
        self.scale4 = nn.Conv2d(in_channels, in_channels, 3, padding=4, dilation=4)

        # 自适应权重生成
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, 4),  # 4个尺度的权重
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        b, c, h, w = x.shape

        # 提取多尺度特征
        f1 = self.scale1(x)
        f2 = self.scale2(x)
        f3 = self.scale3(x)
        f4 = self.scale4(x)

        # 生成自适应权重
        weights = self.gap(x).view(b, c)
        weights = self.fc(weights).view(b, 4, 1, 1, 1)

        # 加权融合
        features = torch.stack([f1, f2, f3, f4], dim=1)  # [b, 4, c, h, w]
        weighted_features = features * weights
        output = weighted_features.sum(dim=1)

        return output


class MedicalSpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        # 医学特征强调：梯度信息和纹理信息
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

        # 病变边界增强模块
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(1, 1, 3, padding=1)
        )

    def forward(self, x):
        # 提取医学相关特征：梯度和纹理
        avg_out = torch.mean(x, dim=1, keepdim=True)  # 平均特征图
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # 最大特征图

        # 计算梯度特征
        sobel_x = F.conv2d(avg_out, torch.tensor([[[[1, 0, -1],
                                                    [2, 0, -2],
                                                    [1, 0, -1]]]],
                                                 dtype=torch.float32, device=x.device), padding=1)
        sobel_y = F.conv2d(avg_out, torch.tensor([[[[1, 2, 1],
                                                    [0, 0, 0],
                                                    [-1, -2, -1]]]],
                                                 dtype=torch.float32, device=x.device), padding=1)
        gradient = torch.sqrt(sobel_x ** 2 + sobel_y ** 2)

        # 结合梯度信息
        x_combined = torch.cat([gradient, max_out], dim=1)

        # 生成注意力图
        attention = self.conv(x_combined)
        attention = self.sigmoid(attention)

        # 边界增强
        boundary_attention = self.boundary_conv(attention)
        enhanced_attention = attention + 0.3 * boundary_attention

        return x * enhanced_attention


class HierarchicalChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16, levels=3):
        super().__init__()
        self.levels = levels
        self.channels = channels

        # 不同层次的特征压缩
        self.gap_layers = nn.ModuleList([
            nn.AdaptiveAvgPool2d(pool_size)
            for pool_size in [1, 2, 4]
        ])

        # 多分辨率特征处理
        self.fc_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(channels * (pool_size ** 2), channels // reduction),
                nn.ReLU(inplace=True),
                nn.Linear(channels // reduction, channels)
            )
            for pool_size in [1, 2, 4]
        ])

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape

        channel_weights = []
        for i in range(self.levels):
            # 不同分辨率的池化
            pooled = self.gap_layers[i](x)
            # 展平
            flattened = pooled.reshape(b, -1)
            # 生成权重
            weights = self.fc_layers[i](flattened).reshape(b, c, 1, 1)
            channel_weights.append(weights)

        # 融合不同层次的权重
        combined_weights = sum(channel_weights) / self.levels
        weights = self.sigmoid(combined_weights)

        return x * weights


class ACMA_Block(nn.Module):


    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # 自适应尺度选择
        self.scale_selector = AdaptiveScaleSelection(in_channels)

        # 标准卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 医学专用注意力机制
        self.channel_attention = HierarchicalChannelAttention(out_channels)
        self.spatial_attention = MedicalSpatialAttention()

        # 残差连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 多尺度特征提取
        out = self.scale_selector(x)  # (50, 384, 14, 14)
        out = F.relu(self.bn1(self.conv1(out)))  # (50, 512, 7, 7)

        # 应用层次化注意力
        out = self.channel_attention(out)
        out = self.spatial_attention(out)

        # 残差连接
        out += self.shortcut(x)
        out = F.relu(out)

        return out


class ACMANet(nn.Module):

    def __init__(self, num_classes=7):
        super().__init__()

        # 骨干网络
        convnext = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        features = [*convnext.features.children()]
        self.backbone = nn.Sequential(*features[:6])

        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 224, 224)
            dummy_output = self.backbone(dummy_input)
            backbone_out_channels = dummy_output.shape[1]

        self.layer1 = self._make_layer(backbone_out_channels, 512, 1, stride=2)

        # 分类头
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 512),  # 融合深层和FPN特征
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ACMA_Block(in_channels, out_channels, stride))

        for _ in range(1, blocks):
            layers.append(ACMA_Block(out_channels, out_channels, stride=1))

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.backbone(x)
        f1 = self.layer1(x)
        global_feat = self.gap(f1).view(f1.size(0), -1)
        output = self.fc(global_feat)

        return output
