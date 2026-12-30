from torch import fft
import torch.nn as nn
import torch.nn.functional as F
import torch

Tensor = torch.Tensor

class SpectralConv2d(nn.Module):
    def __init__(self, mode1: int, mode2: int, in_channel: int) -> None:
        super().__init__()
        self.mode1, self.mode2 = mode1, mode2

        scale = 1.0 / (in_channel * in_channel)
        # Store real/imaginary parts as a real tensor so AMP GradScaler works
        # (it does not support complex-valued parameters).
        self.weights1 = nn.Parameter(
            scale * torch.randn(mode1, mode2, in_channel, in_channel, 2)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(mode1, mode2, in_channel, in_channel, 2)
        )


    def forward(self, input: Tensor)-> Tensor:
        orig_shape = input.shape[1:3]
        orig_dtype = input.dtype
        # FFTs do not support half precision reliably; compute in float32.
        if input.dtype in (torch.float16, torch.bfloat16):
            input = input.float()

        # Fail fast if the configured modes do not fit this resolution.
        n1, n2 = input.shape[1], input.shape[2]
        max_mode1 = n1 // 2
        max_mode2 = n2 // 2 + 1
        if self.mode1 > max_mode1 or self.mode2 > max_mode2:
            raise ValueError(
                f"SpectralConv2d configured with mode1={self.mode1}, "
                f"mode2={self.mode2}, but input resolution {n1}x{n2} supports "
                f"at most mode1={max_mode1}, mode2={max_mode2}. Reduce the "
                f"modes or remove this resolution from the training scales."
            )

        weights1 = torch.view_as_complex(self.weights1)
        weights2 = torch.view_as_complex(self.weights2)

        spectrum = fft.rfftn(input, dim=(1,2), norm="ortho")
        out_ft = torch.zeros_like(spectrum)
        out_ft[:, :self.mode1, :self.mode2, :] = torch.einsum(
            "bxyi,xyio->bxyo",
            spectrum[:, :self.mode1, :self.mode2, :],
            weights1,
        )
        out_ft[:, -self.mode1:, :self.mode2, :] = torch.einsum(
            "bxyi,xyio->bxyo",
            spectrum[:, -self.mode1:, :self.mode2, :],
            weights2,
        )
        output = fft.irfftn(out_ft, s=orig_shape, dim=(1, 2), norm="ortho")
        return output.to(orig_dtype)

class FNOBlock2d(nn.Module):
    def __init__(self, mode1: int, mode2: int, in_channel: 
                 int , use_gelu: bool = True, use_layernorm: bool = True) -> None:
        super().__init__()
        self.use_gelu = use_gelu

        self.spectral = SpectralConv2d(mode1, mode2, in_channel)
        self.linear = nn.Linear(in_channel, in_channel)
        self.norm = nn.LayerNorm(in_channel) if use_layernorm else nn.Identity()

    def forward(self, input) -> Tensor:
        normed = self.norm(input)
        x1 = self.spectral(normed)
        x2 = self.linear(normed)
        output = x1 + x2
        if self.use_gelu:
            output = nn.functional.gelu(output)
        return output

class FNO2d(nn.Module):
    def __init__(self, mode1: int, mode2: int, 
                 n_layers: int, in_channel: int, out_channel: int, hidden: int,
                 padding: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= padding < 1.0:
            raise ValueError(f"padding must be in [0, 1), got {padding}")
        self.padding = padding
        self.lift = nn.Sequential(
            nn.Linear(in_channel, hidden),
            nn.GELU()
        )
        self.project = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_channel),
        )

        self.fno_blocks = nn.Sequential()
        for i in range(n_layers-1):
            self.fno_blocks.append(
                FNOBlock2d(mode1, mode2, hidden)
            )  
        self.fno_blocks.append(
            FNOBlock2d(mode1, mode2, hidden, use_gelu=False, use_layernorm=False)
            ) 

    def forward(self, input: Tensor)->Tensor:
        height, width = input.shape[1], input.shape[2]
        lifted = self.lift(input)
        # Dynamic padding: scale the ratio by the current input resolution
        # and pad after lifting so the hidden features are padded.
        pad_h = int(height * self.padding)
        pad_w = int(width * self.padding)
        if pad_h > 0 or pad_w > 0:
            # Lifted is (B, H, W, hidden): pad H and W only with zeros so the
            # periodic FFT sees a smoother, non-wrapping boundary.
            lifted = F.pad(lifted, (0, 0, pad_w, pad_w, pad_h, pad_h))
        v = self.fno_blocks(lifted)
        projection = self.project(v)
        if pad_h > 0 or pad_w > 0:
            projection = projection[
                :, pad_h:pad_h + height, pad_w:pad_w + width, :
            ]
        return projection
