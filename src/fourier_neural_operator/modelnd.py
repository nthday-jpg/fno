from collections.abc import Sequence
from itertools import product

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import fft

class SpectralConvnD(nn.Module):
    def __init__(self, modes: Sequence[int], in_channel: int) -> None:
        super().__init__()
        self.modes = tuple(modes)
        self.in_channel = in_channel
        self.corners = tuple(product((False, True), repeat=len(self.modes) - 1))
        scale = 1.0 / (in_channel * in_channel)

        self.weights = nn.ParameterList(
            nn.Parameter(scale * torch.randn(*self.modes, in_channel, in_channel, 2))
            for _ in self.corners
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != len(self.modes) + 2 or x.shape[-1] != self.in_channel:
            raise ValueError(
                f"Expected (batch, {len(self.modes)} spatial axes, "
                f"{self.in_channel} channels), got shape {tuple(x.shape)}"
            )
        spatial_shape = x.shape[1:-1]
        max_modes = tuple(size // 2 for size in spatial_shape[:-1]) + (
            spatial_shape[-1] // 2 + 1,
        )
        if any(size == 0 for size in spatial_shape) or any(
            mode > maximum for mode, maximum in zip(self.modes, max_modes)
        ):
            raise ValueError(
                f"Modes {self.modes} do not fit spatial shape {tuple(spatial_shape)} "
                f"(maximum modes: {max_modes})"
            )

        original_dtype = x.dtype
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()

        spatial_dims = tuple(range(1, x.ndim - 1))
        spectrum = fft.rfftn(x, dim=spatial_dims, norm="ortho")
        output_spectrum = torch.zeros_like(spectrum)
        for corner, weights in zip(self.corners, self.weights):
            spatial_slices = tuple(
                slice(-mode, None) if negative else slice(0, mode)
                for mode, negative in zip(self.modes[:-1], corner)
            )
            index = (slice(None), *spatial_slices, slice(0, self.modes[-1]), slice(None))
            complex_weights = torch.view_as_complex(weights.to(dtype=x.dtype))
            output_spectrum[index] = torch.einsum(
                "b...i,...io->b...o", spectrum[index], complex_weights
            )

        output = fft.irfftn(
            output_spectrum, s=spatial_shape, dim=spatial_dims, norm="ortho"
        )
        return output.to(original_dtype)

class FNOnDBlock(nn.Module):
    def __init__(self, modes: Sequence[int], in_channel: int,*,
                 layer_norm: bool=True, gelu: bool=True) -> None:
        super().__init__()
        self.gelu = gelu

        self.spectral = SpectralConvnD(modes, in_channel)
        self.linear = nn.Linear(in_channel, in_channel)
        self.norm = nn.LayerNorm(in_channel) if layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        x1 = self.spectral(normed)
        x2 = self.linear(normed)
        output = x1 + x2
        if self.gelu:
            output = nn.functional.gelu(output)
        return output

class FNOnD(nn.Module):
    def __init__(self, modes: Sequence[int],*, 
                 n_layer: int, in_channel: int, out_channel: int, hidden: int,
                 padding: float) -> None:
        super().__init__()

        modes = tuple(modes)
        self.padding = padding

        self.lift = nn.Linear(in_channel, hidden)
        self.project = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden,out_channel)
        )

        self.blocks = nn.Sequential()
        for i in range(n_layer-1):
            self.blocks.append(FNOnDBlock(modes, hidden))
            self.blocks.append(nn.GELU())
        self.blocks.append(FNOnDBlock(modes, hidden, gelu=False, layer_norm=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x has shape (batch, *spatial_shape, in_channel).
        spatial_shape = x.shape[1:-1]
        pad_sizes = tuple(int(size * self.padding) for size in spatial_shape)

        x = self.lift(x)
        if any(pad_sizes):
            # F.pad takes pairs from the last axis to the first.
            padding = [0, 0]
            for pad in reversed(pad_sizes):
                padding.extend((pad, pad))
            x = F.pad(x, padding)

        x = self.blocks(x)
        if any(pad_sizes):
            spatial_slices = tuple(
                slice(pad, pad + size)
                for pad, size in zip(pad_sizes, spatial_shape)
            )
            x = x[(slice(None), *spatial_slices, slice(None))]

        return self.project(x)
