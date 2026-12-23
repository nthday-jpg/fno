"""Dataset generation for 2D Darcy flow, a standard FNO benchmark.

Solves, on the unit square with zero Dirichlet boundary conditions,

    -div(a(x, y) grad u(x, y)) = f(x, y),   f = 1,

where ``a`` is a positive log-normal Gaussian random field (GRF). The PDE is
discretized with finite differences on an interior ``resolution x resolution``
grid and solved with a batched, matrix-free conjugate gradient (CG) solver.
Only PyTorch is required.

Typical usage::

    from fourier_neural_operator.dataset import make_darcy_dataset

    data = make_darcy_dataset(n_samples=100, resolution=128)
    x, y = data["x"], data["y"]  # shapes (100, 128, 128, 1)

For multi-scale / super-resolution training, keep the fine-resolution dataset
and let the training loop pick a coarser resolution each epoch::

    from torch.utils.data import DataLoader
    from fourier_neural_operator.dataset import MultiScaleDarcyDataset

    ds = MultiScaleDarcyDataset(data["x"], data["y"], scales=(16, 32, 64, 128))
    for epoch in range(epochs):
        res = ds.sample_resolution()
        loader = DataLoader(ds.at_resolution(res), batch_size=16, shuffle=True)
        for x, y in loader:  # coarse tensors at `res`
            ...
    # Evaluate on the fine grid:
    loader = DataLoader(ds.at_resolution(ds.fine_resolution), batch_size=16)

Command line usage::

    python -m fourier_neural_operator.dataset \
        --resolution 128 --n-train 100 --n-test 20 --out data/darcy.pt
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm.auto import tqdm

Tensor = torch.Tensor


def sample_grf(
    n_samples: int,
    resolution: int,
    length_scale: float = 0.1,
    sigma: float = 0.5,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample positive log-normal Gaussian random fields on the unit square.

    Args:
        n_samples: Number of fields to sample.
        resolution: Grid size ``N`` (returns shape ``(n_samples, N, N)``).
        length_scale: Correlation length in physical units (domain is [0, 1]).
        sigma: Standard deviation of the underlying log field; controls contrast.
        device: Device on which to generate the fields.
        generator: Optional RNG for reproducibility.

    Returns:
        Positive permeability field ``a`` with shape ``(n_samples, N, N)``.
    """
    white = torch.randn(
        n_samples, resolution, resolution, device=device, generator=generator
    )

    # Power spectrum of a squared-exponential kernel with length scale `ell`.
    k = torch.fft.fftfreq(resolution, d=1.0 / resolution, device=device)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    power = torch.exp(-2.0 * (torch.pi * length_scale) ** 2 * (kx**2 + ky**2))
    amplitude = torch.sqrt(power)

    white_ft = torch.fft.fft2(white)
    field = torch.fft.ifft2(white_ft * amplitude).real

    field = (field - field.mean(dim=(1, 2), keepdim=True)) / (
        field.std(dim=(1, 2), keepdim=True) + 1e-8
    )
    return torch.exp(sigma * field)


def _darcy_operator(u: Tensor, a: Tensor) -> Tensor:
    """Apply the finite-difference Darcy operator ``-div(a grad u)``.

    Args:
        u: Solution field of shape ``(B, N, N)``; values outside the grid are 0.
        a: Positive coefficient field of shape ``(B, N, N)``.

    Returns:
        ``A u`` of shape ``(B, N, N)``.
    """
    n = u.shape[-1]
    h = 1.0 / (n + 1)

    # Face conductivities: arithmetic average, with boundary faces using the
    # neighboring interior value (boundary is Dirichlet u = 0).
    a_right = torch.empty_like(a)
    a_right[:, :-1, :] = a[:, 1:, :]
    a_right[:, -1, :] = a[:, -1, :]
    a_east = 0.5 * (a + a_right)

    a_left = torch.empty_like(a)
    a_left[:, 1:, :] = a[:, :-1, :]
    a_left[:, 0, :] = a[:, 0, :]
    a_west = 0.5 * (a + a_left)

    a_up = torch.empty_like(a)
    a_up[:, :, :-1] = a[:, :, 1:]
    a_up[:, :, -1] = a[:, :, -1]
    a_north = 0.5 * (a + a_up)

    a_down = torch.empty_like(a)
    a_down[:, :, 1:] = a[:, :, :-1]
    a_down[:, :, 0] = a[:, :, 0]
    a_south = 0.5 * (a + a_down)

    # Zero-padded neighbor values (Dirichlet boundary).
    u_east = torch.zeros_like(u)
    u_east[:, :-1, :] = u[:, 1:, :]
    u_west = torch.zeros_like(u)
    u_west[:, 1:, :] = u[:, :-1, :]
    u_north = torch.zeros_like(u)
    u_north[:, :, :-1] = u[:, :, 1:]
    u_south = torch.zeros_like(u)
    u_south[:, :, 1:] = u[:, :, :-1]

    return (
        a_east * (u - u_east)
        + a_west * (u - u_west)
        + a_north * (u - u_north)
        + a_south * (u - u_south)
    ) / (h * h)


def _darcy_diagonal(a: Tensor) -> Tensor:
    """Diagonal of the Darcy operator, used for Jacobi preconditioning."""
    n = a.shape[-1]
    h = 1.0 / (n + 1)

    a_right = torch.empty_like(a)
    a_right[:, :-1, :] = a[:, 1:, :]
    a_right[:, -1, :] = a[:, -1, :]
    a_left = torch.empty_like(a)
    a_left[:, 1:, :] = a[:, :-1, :]
    a_left[:, 0, :] = a[:, 0, :]
    a_up = torch.empty_like(a)
    a_up[:, :, :-1] = a[:, :, 1:]
    a_up[:, :, -1] = a[:, :, -1]
    a_down = torch.empty_like(a)
    a_down[:, :, 1:] = a[:, :, :-1]
    a_down[:, :, 0] = a[:, :, 0]

    return (
        0.5 * (a + a_right)
        + 0.5 * (a + a_left)
        + 0.5 * (a + a_up)
        + 0.5 * (a + a_down)
    ) / (h * h)


def solve_darcy(
    a: Tensor,
    f: Tensor | None = None,
    tol: float = 1e-6,
    max_iter: int = 2000,
) -> tuple[Tensor, dict]:
    """Solve ``-div(a grad u) = f`` with zero Dirichlet BCs using batched CG.

    Args:
        a: Positive coefficient field of shape ``(B, N, N)``.
        f: Right-hand side of shape ``(B, N, N)``. Defaults to ones.
        tol: Relative residual tolerance.
        max_iter: Maximum CG iterations.

    Returns:
        Tuple ``(u, info)`` where ``u`` has shape ``(B, N, N)`` and ``info``
        contains ``iterations`` and ``relative_residual``.
    """
    if f is None:
        f = torch.ones_like(a)
    if a.shape != f.shape:
        raise ValueError(f"a and f must have the same shape, got {a.shape} and {f.shape}")

    diag = _darcy_diagonal(a)
    x = torch.zeros_like(f)
    r = f.clone()
    z = r / diag
    p = z.clone()
    rz = (r * z).sum(dim=(1, 2))
    f_norm = f.flatten(1).norm(dim=1).clamp_min(1e-12)

    eps = 1e-30
    iterations = 0
    rel = torch.ones(a.shape[0], device=a.device)

    for it in range(1, max_iter + 1):
        iterations = it
        ap = _darcy_operator(p, a)
        pap = (p * ap).sum(dim=(1, 2))
        alpha = rz / (pap + eps)

        x = x + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * ap

        rel = r.flatten(1).norm(dim=1) / f_norm
        if rel.max().item() < tol:
            break

        z = r / diag
        rz_new = (r * z).sum(dim=(1, 2))
        beta = rz_new / (rz + eps)
        p = z + beta[:, None, None] * p
        rz = rz_new

    info = {
        "iterations": iterations,
        "relative_residual": rel.detach().cpu(),
    }
    return x, info


def _resolve_workers(workers: int | None) -> int:
    """Resolve worker count: ``None`` or ``<= 0`` means all CPU cores."""
    if workers is None or workers <= 0:
        return os.cpu_count() or 1
    return int(workers)


def _init_solver_worker() -> None:
    """Avoid N processes each spawning N intra-op threads (oversubscription)."""
    torch.set_num_threads(1)


def _solve_darcy_chunk(
    a_chunk: Tensor,
    tol: float,
    max_iter: int,
) -> tuple[Tensor, int, float]:
    """Solve one chunk of samples; top-level so it can run in a worker process."""
    u_chunk, info = solve_darcy(a_chunk, tol=tol, max_iter=max_iter)
    return (
        u_chunk,
        int(info["iterations"]),
        float(info["relative_residual"].max()),
    )


def make_darcy_dataset(
    n_samples: int,
    resolution: int = 32,
    length_scale: float = 0.1,
    sigma: float = 0.5,
    tol: float = 1e-6,
    max_iter: int = 2000,
    seed: int = 42,
    device: torch.device | str = "cpu",
    chunk_size: int = 32,
    workers: int | None = None,
    progress: bool = True,
) -> dict:
    """Generate a 2D Darcy flow dataset compatible with the 2D FNO.

    Returns:
        Dict with:
            - ``x``: coefficient fields, shape ``(n_samples, N, N, 1)``.
            - ``y``: solutions, shape ``(n_samples, N, N, 1)``.
            - ``meta``: generation parameters and solver diagnostics.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    a = sample_grf(
        n_samples,
        resolution,
        length_scale=length_scale,
        sigma=sigma,
        device=device,
        generator=generator,
    )

    if chunk_size <= 0:
        chunk_size = max(n_samples, 1)
    chunks = [
        (start, min(start + chunk_size, n_samples))
        for start in range(0, n_samples, chunk_size)
    ]
    u_chunks: list[Tensor | None] = [None] * len(chunks)
    iterations = 0
    max_residual = 0.0
    resolved_workers = _resolve_workers(workers)
    use_parallel = (
        resolved_workers > 1
        and len(chunks) > 1
        and torch.device(device).type == "cpu"
    )
    chunk_bar = tqdm(
        total=n_samples,
        desc="Generating Darcy",
        unit="sample",
        disable=not progress,
    )
    if use_parallel:
        # "spawn" is safe with PyTorch; fork after FFT/torch thread-pool setup
        # can deadlock. Each worker solves full chunks independently.
        mp_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(resolved_workers, len(chunks)),
            mp_context=mp_context,
            initializer=_init_solver_worker,
        ) as executor:
            futures = {
                executor.submit(
                    _solve_darcy_chunk, a[start:end], tol, max_iter
                ): (index, start, end)
                for index, (start, end) in enumerate(chunks)
            }
            for future in as_completed(futures):
                index, start, end = futures[future]
                u_chunk, chunk_iterations, chunk_residual = future.result()
                u_chunks[index] = u_chunk
                iterations = max(iterations, chunk_iterations)
                max_residual = max(max_residual, chunk_residual)
                chunk_bar.update(end - start)
                chunk_bar.set_postfix_str(
                    f"it={chunk_iterations}, rel={max_residual:.2e}"
                )
    else:
        for index, (start, end) in enumerate(chunks):
            u_chunk, info = solve_darcy(
                a[start:end],
                tol=tol,
                max_iter=max_iter,
            )
            u_chunks[index] = u_chunk
            iterations = max(iterations, int(info["iterations"]))
            max_residual = max(
                max_residual, float(info["relative_residual"].max())
            )
            chunk_bar.update(end - start)
            chunk_bar.set_postfix_str(
                f"it={info['iterations']}, rel={max_residual:.2e}"
            )
    chunk_bar.close()

    u = torch.cat([chunk for chunk in u_chunks if chunk is not None], dim=0)

    return {
        "x": a.unsqueeze(-1),
        "y": u.unsqueeze(-1),
        "meta": {
            "equation": "darcy_2d",
            "resolution": resolution,
            "length_scale": length_scale,
            "sigma": sigma,
            "tol": tol,
            "max_iter": max_iter,
            "seed": seed,
            "iterations": iterations,
            "max_relative_residual": max_residual,
        },
    }


def save_dataset(path: str | Path, payload: dict) -> None:
    """Save a dataset dict (or train/test payload) to disk with ``torch.save``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_dataset(path: str | Path) -> dict:
    """Load a dataset saved by :func:`save_dataset`."""
    return torch.load(path, map_location="cpu", weights_only=False)


class DarcyDataset(Dataset):
    """Simple PyTorch dataset wrapping Darcy ``x`` and ``y`` tensors."""

    def __init__(self, x: Tensor, y: Tensor) -> None:
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"x and y batch sizes differ: {x.shape[0]} vs {y.shape[0]}")
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.x[index], self.y[index]


def downsample(
    field: Tensor,
    resolution: int,
    mode: str = "area",
) -> Tensor:
    """Resample a ``(B, N, N, C)`` field to ``(B, resolution, resolution, C)``.

    Args:
        field: Fine-resolution field with channels last.
        resolution: Target grid size.
        mode: ``"area"`` for area-average pooling (recommended for
            super-resolution training, low-pass filtered) or ``"nearest"`` for
            point sampling (matches simply picking every k-th grid node).

    Returns:
        Resampled field.
    """
    if field.ndim != 4:
        raise ValueError(f"expected a (B, N, N, C) tensor, got shape {field.shape}")
    if resolution == field.shape[1]:
        return field
    if resolution <= 0 or resolution > field.shape[1]:
        raise ValueError(
            f"resolution must be in [1, {field.shape[1]}], got {resolution}"
        )

    nchw = field.permute(0, 3, 1, 2)
    nchw = F.interpolate(nchw, size=(resolution, resolution), mode=mode)
    return nchw.permute(0, 2, 3, 1).contiguous()


class MultiScaleDarcyDataset(Dataset):
    """Fine-resolution Darcy dataset with cached coarser-resolution views.

    The dataset holds one fine-resolution solve per sample. Training can then
    draw random resolutions with :meth:`sample_resolution` and obtain a
    downsampled, cached dataset via :meth:`at_resolution`::

        ds = MultiScaleDarcyDataset(x, y, scales=(16, 32, 64, 128))
        res = ds.sample_resolution()
        coarse = ds.at_resolution(res)  # a DarcyDataset at that resolution

    Accessing the dataset directly (``ds[i]``) returns fine-resolution samples.
    """

    def __init__(
        self,
        x: Tensor,
        y: Tensor,
        scales: tuple[int, ...] | list[int] | None = None,
        mode: str = "area",
        generator: torch.Generator | None = None,
    ) -> None:
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"x and y batch sizes differ: {x.shape[0]} vs {y.shape[0]}")
        if x.shape[1] != y.shape[1]:
            raise ValueError(
                f"x and y resolutions differ: {x.shape[1]} vs {y.shape[1]}"
            )
        self.fine_resolution = x.shape[1]
        self.x = x
        self.y = y
        self.mode = mode
        self.generator = generator

        if scales is None:
            scales = (16, 32, 64, self.fine_resolution)
        scales = tuple(sorted({int(s) for s in scales} | {self.fine_resolution}))
        for res in scales:
            if res <= 0 or res > self.fine_resolution:
                raise ValueError(
                    f"invalid scale {res}; must be in [1, {self.fine_resolution}]"
                )
        self.scales = scales
        self._cache: dict[int, DarcyDataset] = {}

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.x[index], self.y[index]

    def sample_resolution(self, exclude_fine: bool = False) -> int:
        """Pick a scale uniformly at random.

        Args:
            exclude_fine: If true, never return the fine resolution (useful when
                the fine grid is reserved for validation).
        """
        candidates = self.scales[:-1] if exclude_fine else self.scales
        if not candidates:
            return self.fine_resolution
        index = int(
            torch.randint(
                len(candidates), (1,), generator=self.generator, device="cpu"
            ).item()
        )
        return candidates[index]

    def at_resolution(self, resolution: int) -> DarcyDataset:
        """Return a (cached) dataset downsampled to ``resolution``."""
        if resolution == self.fine_resolution:
            return DarcyDataset(self.x, self.y)
        if resolution not in self.scales:
            raise ValueError(
                f"resolution {resolution} not in scales {self.scales}"
            )
        if resolution not in self._cache:
            self._cache[resolution] = DarcyDataset(
                downsample(self.x, resolution, mode=self.mode),
                downsample(self.y, resolution, mode=self.mode),
            )
        return self._cache[resolution]

    def clear_cache(self) -> None:
        """Free cached coarse-resolution datasets."""
        self._cache.clear()



def _default_scales(resolution: int) -> list[int]:
    """Powers of two up to ``resolution``, always including the fine grid."""
    scales = [2**k for k in range(4, 16) if 2**k <= resolution]
    scales.append(resolution)
    return sorted(set(scales))


def _parse_scales(value: str | None, resolution: int) -> list[int]:
    if value is None:
        return _default_scales(resolution)
    scales = [int(part) for part in value.split(",") if part.strip()]
    if not scales:
        raise ValueError("--scales must contain at least one resolution")
    return sorted(set(scales) | {resolution})


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 2D Darcy flow dataset.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=128,
        help="Fine resolution to solve the PDE on (default: 128).",
    )
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--length-scale", type=float, default=0.1)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "Worker processes for solving chunks on CPU; 0 auto-detects and "
            "uses all CPU cores (default: 0)."
        ),
    )
    parser.add_argument(
        "--scales",
        type=str,
        default=None,
        help=(
            "Comma-separated training resolutions, e.g. '16,32,64,128'. "
            "Defaults to powers of two up to --resolution."
        ),
    )
    parser.add_argument(
        "--downsample-mode",
        choices=("area", "nearest"),
        default="area",
        help="How to build coarse views from the fine solve (default: area).",
    )
    parser.add_argument("--out", type=str, default="data/darcy.pt")
    args = parser.parse_args()

    scales = _parse_scales(args.scales, args.resolution)
    if scales[-1] != args.resolution:
        raise ValueError("scales must not exceed --resolution")
    if scales[0] <= 0:
        raise ValueError("scales must be positive")

    combined = make_darcy_dataset(
        n_samples=args.n_train + args.n_test,
        resolution=args.resolution,
        length_scale=args.length_scale,
        sigma=args.sigma,
        tol=args.tol,
        max_iter=args.max_iter,
        seed=42,
        chunk_size=args.chunk_size,
        workers=args.workers,
        progress=True,
    )
    x_all, y_all = combined["x"], combined["y"]
    train = {
        "x": x_all[: args.n_train],
        "y": y_all[: args.n_train],
        "meta": {**combined["meta"], "n_samples": args.n_train},
    }
    test = {
        "x": x_all[args.n_train :],
        "y": y_all[args.n_train :],
        "meta": {**combined["meta"], "n_samples": args.n_test},
    }

    payload = {
        "x_train": train["x"],
        "y_train": train["y"],
        "x_test": test["x"],
        "y_test": test["y"],
        "meta": {
            "train": train["meta"],
            "test": test["meta"],
            "fine_resolution": args.resolution,
            "scales": scales,
            "downsample_mode": args.downsample_mode,
        },
    }
    save_dataset(args.out, payload)
    print(
        f"Saved {args.n_train} train / {args.n_test} test fine-resolution "
        f"({args.resolution}x{args.resolution}) samples to {args.out}\n"
        f"  train scales: {scales} (downsample={args.downsample_mode})\n"
        f"  CG iters train={train['meta']['iterations']}, "
        f"test={test['meta']['iterations']}, "
        f"max residual={train['meta']['max_relative_residual']:.2e}"
    )



if __name__ == "__main__":
    main()
