import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = x.contiguous()
        return self.act(self.bn(x))


class UpConvBlock(nn.Module):
    """Bilinear upsampling followed by standard convolution to eliminate checkerboard artifacts."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ConvBlock(nn.Module):
    """Standard Convolution Block with Residual Connection to smooth feature maps."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class SubPixelUpBlock(nn.Module):
    """Sub-pixel convolution upsampling to eliminate checkerboard/screendoor artifacts."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # PixelShuffle reduces channels by factor of 4 while doubling height and width
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            ConvBlock(out_channels, out_channels)
        )

    def forward(self, x):
        return self.conv(x)


class VisualCortexDecoder(nn.Module):
    def __init__(self, img_channels=1, latent_dim=512, rgb_latent_dim=16384):
        super().__init__()

        latent = 32

        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            DepthwiseSeparableConv(img_channels, latent, stride=2),  # 256x256
            DepthwiseSeparableConv(latent, 1, stride=2),  # 128x128
            # DepthwiseSeparableConv(32, 64, stride=2),  # 64x64
            # DepthwiseSeparableConv(128, 256, stride=2),  # 28x28
            # DepthwiseSeparableConv(256, 512, stride=2),  # 14x14
        )

        self.decoder = nn.Sequential(
            # SubPixelUpBlock(512, 256),  # 14x14
            # SubPixelUpBlock(256, 128),  # 28x28
            # SubPixelUpBlock(68, 32),  # 56x56
            SubPixelUpBlock(5, latent),  # 112x112
            SubPixelUpBlock(latent, latent),  # 224x224
            nn.Conv2d(latent, img_channels, kernel_size=1, padding=0),  # Final output projection
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x: torch.Tensor, camera_vector: torch.Tensor):
        x = self.encode(x)
        x = torch.concat([x, camera_vector], dim=1)

        return self.decode(x)
