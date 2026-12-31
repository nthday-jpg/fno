"""Train the 2D FNO on the Darcy flow dataset.

Configuration is read from environment variables with the ``FNO_`` prefix, e.g.
``FNO_EPOCHS=100``, ``FNO_LR=1e-3``, ``FNO_DATA_PATH=data/darcy.pt``. An optional
JSON config file can be passed via ``--config`` or ``FNO_CONFIG``; environment
variables take precedence over the file, which takes precedence over defaults.

Training always uses relative L2 loss and a fixed seed of 42. W&B logging uses
the standard environment configuration (``WANDB_API_KEY``, default project,
entity, and mode).

Run with Hugging Face Accelerate::

    accelerate launch --mixed_precision fp16 \
        -m fourier_neural_operator.train
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import set_seed

from fourier_neural_operator.model2d import FNO2d
from fourier_neural_operator.dataset import (
    MultiScaleDarcyDataset,
    load_dataset,
)

try:
    import wandb
except ImportError:  # pragma: no cover - checked when training starts
    wandb = None

SEED = 42


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"cannot parse boolean from {value!r}")


def _parse_env_value(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return _parse_bool(raw)
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class TrainConfig:
    data_path: str = "data/darcy.pt"
    output_dir: str = "outputs"
    run_name: str = "fno-darcy"

    # Model (must fit the smallest training scale: mode1 <= N//2, mode2 <= N//2+1)
    mode1: int = 8
    mode2: int = 9
    n_layers: int = 4
    hidden: int = 32
    in_channel: int = 1
    out_channel: int = 1
    padding: float = 0.0  # padding ratio in [0, 1), scaled per input resolution

    # Optimization
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # Data / multi-scale
    scales: str = ""  # comma-separated; empty uses scales from dataset meta
    eval_scales: str = "fine"  # "fine", "all", or comma-separated resolutions
    train_exclude_fine: bool = False
    augment_rotation: bool = True  # random 0/90/180/270-degree rotations
    augment_flip: bool = True  # random horizontal/vertical flips
    num_workers: int = 0

    # Evaluation / checkpointing
    eval_every: int = 10
    resume: str = ""  # path, or "auto" for <output_dir>/last.pt

    @classmethod
    def from_env(cls, prefix: str = "FNO_") -> "TrainConfig":
        defaults: dict[str, Any] = {
            field.name: field.default for field in fields(cls)
        }

        config_file = os.environ.get(f"{prefix}CONFIG")
        if config_file:
            with open(config_file, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            for key, value in loaded.items():
                name = key.lower()
                if name in defaults:
                    defaults[name] = value

        values: dict[str, Any] = {}
        for name, default in defaults.items():
            env_key = f"{prefix}{name.upper()}"
            if env_key in os.environ:
                values[name] = _parse_env_value(os.environ[env_key], default)
            else:
                values[name] = default

        return cls(**values)

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= self.padding < 1.0:
            raise ValueError("padding must be in [0, 1)")


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(
        (diff * diff).sum() / ((target * target).sum() + 1e-12) + 1e-12
    )


def _parse_resolutions(value: str) -> list[int]:
    return sorted({int(part) for part in value.split(",") if part.strip()})


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    accelerator: Accelerator,
) -> dict[str, float]:
    """Compute relative L2 error and MSE over ``loader`` across processes."""
    was_training = model.training
    model.eval()

    device = accelerator.device
    total_sq_err = torch.zeros((), device=device, dtype=torch.float64)
    total_sq_ref = torch.zeros((), device=device, dtype=torch.float64)
    total_numel = torch.zeros((), device=device, dtype=torch.float64)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with accelerator.autocast():
            pred = model(x)
        diff = pred.float() - y.float()
        total_sq_err += (diff * diff).sum(dtype=torch.float64)
        total_sq_ref += (y.float() * y.float()).sum(dtype=torch.float64)
        total_numel += float(y.numel())

    stats = accelerator.reduce(
        torch.stack([total_sq_err, total_sq_ref, total_numel]), reduction="sum"
    )
    sq_err, sq_ref, numel = stats.tolist()
    rel_l2 = math.sqrt(sq_err / max(sq_ref, 1e-12))
    mse = sq_err / max(numel, 1.0)

    if was_training:
        model.train()
    return {"rel_l2": rel_l2, "mse": mse}


def train(config: TrainConfig) -> dict[str, Any]:
    accelerator = Accelerator()
    set_seed(SEED)

    output_dir = Path(config.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
            json.dump(asdict(config), handle, indent=2)
        print(f"[config] {json.dumps(asdict(config), indent=2)}", flush=True)
    accelerator.wait_for_everyone()

    data = load_dataset(config.data_path)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    meta = data.get("meta", {})
    fine_resolution = int(meta.get("fine_resolution", x_train.shape[1]))

    if config.scales.strip():
        train_scales = _parse_resolutions(config.scales)
    elif meta.get("scales"):
        train_scales = sorted({int(s) for s in meta["scales"]})
    else:
        train_scales = sorted({16, 32, 64, fine_resolution})
    train_scales = sorted(set(train_scales) | {fine_resolution})

    eval_mode = config.eval_scales.strip().lower()
    if eval_mode == "fine":
        eval_resolutions = [fine_resolution]
    elif eval_mode == "all":
        eval_resolutions = sorted(set(train_scales) | {fine_resolution})
    else:
        eval_resolutions = sorted(
            set(_parse_resolutions(config.eval_scales)) | {fine_resolution}
        )

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)
    train_dataset = MultiScaleDarcyDataset(
        x_train,
        y_train,
        scales=train_scales,
        generator=train_generator,
        rotate=config.augment_rotation,
        flip=config.augment_flip,
    )
    test_dataset = MultiScaleDarcyDataset(
        x_test, y_test, scales=eval_resolutions, rotate=False, flip=False
    )

    pin_memory = accelerator.device.type == "cuda"
    train_loaders = {
        res: accelerator.prepare(
            DataLoader(
                train_dataset.at_resolution(res),
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                pin_memory=pin_memory,
            )
        )
        for res in train_scales
    }
    eval_loaders = {
        res: accelerator.prepare(
            DataLoader(
                test_dataset.at_resolution(res),
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=pin_memory,
            )
        )
        for res in eval_resolutions
    }

    model = FNO2d(
        mode1=config.mode1,
        mode2=config.mode2,
        n_layers=config.n_layers,
        in_channel=config.in_channel,
        out_channel=config.out_channel,
        hidden=config.hidden,
        padding=config.padding,
    )
    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        print(
            f"[model] parameters: {total_params:,} total, "
            f"{trainable_params:,} trainable",
            flush=True,
        )

    start_epoch = 0
    resume_checkpoint: dict[str, Any] | None = None
    resume_path = config.resume.strip()
    if resume_path == "auto":
        resume_path = str(output_dir / "last.pt")
    if resume_path:
        resume_checkpoint = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        state = resume_checkpoint.get("model", resume_checkpoint)
        model.load_state_dict(state)
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        if accelerator.is_main_process:
            print(f"[resume] loaded {resume_path} at epoch {start_epoch}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    # Create the scheduler on the prepared optimizer so PyTorch tracks the
    # optimizer.step() calls that actually run (including mixed precision).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs
    )
    if resume_checkpoint is not None and "scheduler" in resume_checkpoint:
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        for group in optimizer.param_groups:
            group["lr"] = scheduler.get_last_lr()[0]

    wandb_run = None
    if accelerator.is_main_process:
        if wandb is None:
            raise ImportError(
                "wandb is not installed; run `pip install wandb`"
            )
        wandb_run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "fno"),
            entity=os.environ.get("WANDB_ENTITY", "nthday-jpg-hcmus-vnu"),
            name=config.run_name,
            config={
                **asdict(config),
                "seed": SEED,
                "fine_resolution": fine_resolution,
                "train_scales": train_scales,
                "eval_resolutions": eval_resolutions,
            },
            dir=str(output_dir),
        )

    global_step = 0
    best_rel_l2 = float("inf")
    best_epoch = -1
    final_metrics: dict[str, Any] = {}

    epoch_bar = tqdm(
        total=max(config.epochs - start_epoch, 0),
        desc="Training",
        unit="epoch",
        mininterval=0.1,
        disable=not accelerator.is_main_process,
    )
    for epoch in range(start_epoch + 1, config.epochs + 1):
        resolution = train_dataset.sample_resolution(
            exclude_fine=config.train_exclude_fine
        )
        train_loader = train_loaders[resolution]

        model.train()
        running_loss = torch.zeros((), device=accelerator.device, dtype=torch.float64)
        running_count = torch.zeros((), device=accelerator.device, dtype=torch.float64)
        optimizer_steps = 0

        for x, y in train_loader:
            x = x.to(accelerator.device, non_blocking=True)
            y = y.to(accelerator.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with accelerator.autocast():
                pred = model(x)
            loss = relative_l2_loss(pred.float(), y.float())
            accelerator.backward(loss)
            optimizer.step()
            optimizer_steps += 1

            global_step += 1
            batch_size = x.shape[0]
            running_loss += loss.detach().double() * batch_size
            running_count += float(batch_size)

        # Scheduler must only advance after optimizer has stepped this epoch.
        if optimizer_steps > 0:
            scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])

        totals = accelerator.reduce(
            torch.stack([running_loss, running_count]), reduction="sum"
        )
        train_loss = float((totals[0] / totals[1].clamp_min(1.0)).item())
        if wandb_run is not None:
            wandb.log(
                {"train/loss": train_loss, "train/lr": current_lr},
                step=global_step,
            )
        epoch_bar.set_description(
            f"Training [epoch {epoch}/{config.epochs}] res={resolution} "
            f"loss={train_loss:.4e}",
            refresh=False,
        )
        epoch_bar.update(1)

        should_eval = epoch % config.eval_every == 0 or epoch == config.epochs
        if should_eval:
            eval_metrics: dict[str, float] = {}
            for res, loader in eval_loaders.items():
                metrics = evaluate(model, loader, accelerator)
                eval_metrics[f"eval@{res}/rel_l2"] = metrics["rel_l2"]
                eval_metrics[f"eval@{res}/mse"] = metrics["mse"]
                if res == fine_resolution:
                    eval_metrics["eval/rel_l2"] = metrics["rel_l2"]
                    eval_metrics["eval/mse"] = metrics["mse"]

            if wandb_run is not None:
                wandb_eval_metrics: dict[str, float] = {
                    "eval/loss": eval_metrics["eval/rel_l2"],
                }
                for res in eval_loaders:
                    wandb_eval_metrics[f"eval@{res}/loss"] = eval_metrics[
                        f"eval@{res}/rel_l2"
                    ]
                wandb.log(wandb_eval_metrics, step=global_step)
            fine_rel_l2 = eval_metrics["eval/rel_l2"]
            final_metrics = {"epoch": epoch, **eval_metrics}

            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                checkpoint_payload = {
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "config": asdict(config),
                    "epoch": epoch,
                    "global_step": global_step,
                    "metrics": eval_metrics,
                }
                if fine_rel_l2 < best_rel_l2:
                    best_rel_l2 = fine_rel_l2
                    best_epoch = epoch
                    accelerator.save(checkpoint_payload, output_dir / "best.pt")
                    print(
                        f"[checkpoint] new best rel_l2={best_rel_l2:.4e} "
                        f"at epoch {epoch}",
                        flush=True,
                    )
                accelerator.save(checkpoint_payload, output_dir / "last.pt")

        # Always keep last.pt up to date for resuming.
        if not should_eval:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                accelerator.save(
                    {
                        "model": accelerator.unwrap_model(model).state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "config": asdict(config),
                        "epoch": epoch,
                        "global_step": global_step,
                        "metrics": final_metrics,
                    },
                    output_dir / "last.pt",
                )

    epoch_bar.disable = True
    epoch_bar.close()
    accelerator.wait_for_everyone()
    if wandb_run is not None:
        wandb.finish()
    accelerator.end_training()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return {"best_rel_l2": best_rel_l2, "best_epoch": best_epoch, **final_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FNO on 2D Darcy flow.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a JSON config file (env vars override it).",
    )
    args = parser.parse_args()
    if args.config:
        os.environ["FNO_CONFIG"] = args.config

    config = TrainConfig.from_env()
    config.validate()
    train(config)


if __name__ == "__main__":
    main()
