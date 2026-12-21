from torch import fft
import torch.nn as nn
import torch

Tensor = torch.Tensor

class SpectralConv2d(nn.Module):
    def __init__(self, mode1, mode2, in_channel) -> None:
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
