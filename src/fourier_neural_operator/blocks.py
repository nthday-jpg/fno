from typing import Any

from torch import fft
import torch.nn as nn
import torch

Tensor = torch.Tensor

class SpectralConv2d(nn.Module):
    def __init__(self, mode1: int, mode2: int, in_channel: int) -> None:
        super().__init__()
        self.mode1, self.mode2 = mode1, mode2

        scale = 1.0 / (in_channel * in_channel)
        self.weights1 = nn.Parameter(
            scale * torch.randn(mode1, mode2, in_channel, in_channel, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(mode1, mode2, in_channel, in_channel, dtype=torch.cfloat)
        )


    def forward(self, input: Tensor)-> Tensor:
        orig_shape = input.shape[1:3]
        spectrum = fft.rfftn(input, dim=(1,2)) 
        out_ft = torch.zeros_like(spectrum)
        out_ft[:,:self.mode1, :self.mode2, :] = torch.einsum("bxyi,xyio->bxyo",spectrum[:,:self.mode1, :self.mode2, :], self.weights1)
        out_ft[:, -self.mode1:, :self.mode2, :] = torch.einsum("bxyi,xyio->bxyo",spectrum[:, -self.mode1:, :self.mode2, :], self.weights2)
        output = fft.irfftn(out_ft, s=orig_shape, dim=(1, 2))
        return output

class FNOBlock2d(nn.Module):
    def __init__(self, mode1: int, mode2: int, in_channel: 
                 int , use_gelu: bool) -> None:
        super().__init__()
        self.use_gelu = use_gelu

        self.spectral = SpectralConv2d(mode1, mode2, in_channel)
        self.linear = nn.Linear(in_channel, in_channel)

    def forward(self, input) -> Tensor:
        x1 = self.spectral(input)
        x2 = self.linear(input) 
        output = x1 + x2
        if self.use_gelu:
            output = nn.functional.gelu(output)
        return output

class FNO(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        