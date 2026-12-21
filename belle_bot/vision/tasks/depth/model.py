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

        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            DepthwiseSeparableConv(img_channels, 32, stride=2),  # 224x224
            DepthwiseSeparableConv(32, 64, stride=2),  # 112x112
            DepthwiseSeparableConv(64, 128, stride=2),  # 56x56
            DepthwiseSeparableConv(128, 256, stride=2),  # 28x28
            DepthwiseSeparableConv(256, 512, stride=2),  # 14x14
        )

        self.flatten_dim = 512 * 7 * 7
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        self.flatten_dim = 512 * 7 * 7

        self.decoder_input = nn.Linear(latent_dim + rgb_latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            SubPixelUpBlock(512, 256),  # 14x14
            SubPixelUpBlock(256, 128),  # 28x28
            SubPixelUpBlock(128, 64),  # 56x56
            SubPixelUpBlock(64, 32),  # 112x112
            SubPixelUpBlock(32, 32),  # 224x224
            nn.Conv2d(32, img_channels, kernel_size=1, padding=0),  # Final output projection
        )

    def encode(self, x):
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1).contiguous()
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        h = self.decoder_input(z)
        h = h.reshape(-1, 512, 7, 7)
        return self.decoder(h)

    def forward(self, x: torch.Tensor, camera_vector: torch.Tensor):
        mu, logvar = self.encode(x)
        x = self.reparameterize(mu, logvar)
        x = torch.concat([x, camera_vector.flatten(1)], dim=1)
        x = self.decode(x)

        return x, mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
