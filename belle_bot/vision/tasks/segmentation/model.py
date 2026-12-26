import torch.nn as nn


class ConvBlock(nn.Module):
    """Standard Convolution Block with Residual Connection and dilation support to expand receptive field."""
    def __init__(self, in_channels, out_channels, dilation: int = 1):
        super().__init__()
        padding = dilation
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation, bias=False),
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

    def __init__(self, in_channels, out_channels, num_blocks: int = 2):
        super().__init__()
        # PixelShuffle reduces channels by factor of 4 while doubling height and width
        layers = [
            nn.Conv2d(in_channels, out_channels * 4, kernel_size=5, padding=2, bias=False),
            nn.PixelShuffle(2),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        ]
        for i in range(num_blocks):
            dilation = 2 ** i if i > 0 else 1
            layers.append(ConvBlock(out_channels, out_channels, dilation=dilation))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class VisualCortexSegmentationDecoder(nn.Module):
    def __init__(self, img_channels=18, latent_dim=64*64*4):
        super().__init__()

        self.latent_dim = latent_dim

        self.flatten_dim = 128 * 7 * 7

        self.decoder_input = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            # Receptive field expansion on initial latent features (64x64)
            ConvBlock(4, 64),
            ConvBlock(64, 64, dilation=2),
            # Progressive upsampling stages with residual convolutional blocks
            SubPixelUpBlock(64, 64, num_blocks=2),  # 64x64 -> 128x128
            SubPixelUpBlock(64, 32, num_blocks=2),  # 128x128 -> 256x256
            SubPixelUpBlock(32, 16, num_blocks=2),  # 256x256 -> 512x512
            # Post-upsampling refinement layers
            ConvBlock(16, 16),
            ConvBlock(16, 16, dilation=2),
            nn.Conv2d(16, img_channels, kernel_size=3, padding=1),  # Final output projection
        )

    def forward(self, x):
        return self.decode(x)
