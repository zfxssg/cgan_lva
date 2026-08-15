"""Residual generator and discriminator used by the cGAN workflow."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import spectral_norm


class ResidualBlock(nn.Module):
    """Residual block used by the cGAN generator and discriminator."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dropout: float = 0.5,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.lrelu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout2d(p=dropout)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.lrelu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.lrelu(out)


class AblationGenerator(nn.Module):
    """Configurable generator used for the main and depth-sensitivity models."""

    def __init__(
        self,
        *,
        channels: int = 128,
        num_blocks: int = 8,
        dropout: float = 0.5,
        negative_slope: float = 0.2,
        long_skips: bool = True,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        self.initial_deconv = nn.ConvTranspose2d(
            1, channels, kernel_size=3, stride=1, padding=1
        )
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(
                    channels,
                    channels,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_conv = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.long_skips = long_skips

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, angle: torch.Tensor) -> torch.Tensor:
        output = self.initial_deconv(angle)
        previous: list[torch.Tensor] = []
        block_count = len(self.blocks)
        for index, block in enumerate(self.blocks):
            output = block(output)
            if self.long_skips and block_count // 2 <= index < block_count - 1:
                source = block_count - 2 - index
                if 0 <= source < len(previous):
                    output = output + previous[source]
            previous.append(output)
        return self.final_conv(output)


class AblationDiscriminator(nn.Module):
    """Configurable discriminator with bounded channel width."""

    def __init__(
        self,
        *,
        image_size: int = 121,
        base_channels: int = 32,
        num_blocks: int = 3,
        maximum_channels: int = 256,
        dropout: float = 0.5,
        negative_slope: float = 0.2,
        output_activation: str = "linear",
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        if output_activation not in {"sigmoid", "linear"}:
            raise ValueError("output_activation must be 'sigmoid' or 'linear'")
        self.output_activation = output_activation
        self.initial_conv = spectral_norm(
            nn.Conv2d(2, base_channels, kernel_size=3, stride=2, padding=1)
        )
        blocks = []
        in_channels = base_channels
        for index in range(num_blocks):
            out_channels = min(base_channels * (2 ** (index + 1)), maximum_channels)
            blocks.append(
                ResidualBlock(
                    in_channels,
                    out_channels,
                    dropout=dropout,
                    negative_slope=negative_slope,
                )
            )
            in_channels = out_channels
        self.residual_blocks = nn.Sequential(*blocks)
        self.final_conv = spectral_norm(
            nn.Conv2d(in_channels, 1, kernel_size=3, stride=2, padding=1)
        )
        after_first = (image_size + 2 - 3) // 2 + 1
        after_final = (after_first + 2 - 3) // 2 + 1
        self.fc = spectral_norm(nn.Linear(after_final * after_final, 1))

    def forward(self, angle: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
        x = torch.cat((angle, field), dim=1)
        x = self.initial_conv(x)
        x = self.residual_blocks(x)
        x = self.final_conv(x).reshape(x.size(0), -1)
        x = self.fc(x)
        return torch.sigmoid(x) if self.output_activation == "sigmoid" else x


# The default constructors are the selected eight-block generator and
# three-block discriminator used by the main configuration.
Generator = AblationGenerator
Discriminator = AblationDiscriminator


def configure_generator_inference(model: nn.Module, stochastic: bool) -> None:
    """Use fixed batch-normalization statistics and optionally enable MC dropout."""

    model.eval()
    if stochastic:
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()
