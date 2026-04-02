import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dilation=1):
        super(DepthwiseSeparableConv, self).__init__()
        padding = dilation
        self.depthwise = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_ch,
            dilation=dilation,
            bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()

        # Dilated conv for larger receptive field
        self.conv1 = DepthwiseSeparableConv(channels, channels, dilation=2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = DepthwiseSeparableConv(channels, channels, dilation=2)
        self.se = SEBlock(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.se(out)
        return self.relu(out + residual)


class ResLNet(nn.Module):
    """
    Improved Residual Lightweight Network
    ~250k parameters
    """

    def __init__(self, num_blocks=12, channels=64):
        super(ResLNet, self).__init__()

        self.head = nn.Conv2d(3, channels, 3, 1, 1)

        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResBlock(channels))
        self.body = nn.Sequential(*blocks)

        # Global illumination modeling branch
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_scale = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

        self.tail = nn.Conv2d(channels, 3, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.relu(self.head(x))
        out = self.body(out)

        # Global adaptive scaling
        scale = self.global_pool(out)
        scale = self.global_scale(scale)
        out = out * scale

        out = self.tail(out)

        return torch.sigmoid(out + residual)


if __name__ == "__main__":
    model = ResLNet()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params}")
    print(f"Model Size (FP32): {total_params * 4 / (1024 * 1024):.4f} MB")
