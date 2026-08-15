"""Formal sharded cGAN training with AMP and resumable full checkpoints."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, Dataset, Subset

from . import __version__
from .data import ShardedPairedFieldDataset
from .models import (
    AblationDiscriminator,
    AblationGenerator,
)
from .utils import seed_everything


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _checkpoint_enforcement(
    checks: dict[str, Any],
    gate_config: dict[str, Any],
) -> dict[str, Any]:
    """Resolve which quality-control checks are fatal."""

    check_names = list(checks)
    configured_fatal = gate_config.get("fatal_checks")
    fatal_checks = (
        check_names
        if configured_fatal is None
        else [str(name) for name in configured_fatal]
    )
    if not fatal_checks:
        raise ValueError("checkpoint_gate.fatal_checks must not be empty")
    unknown_fatal = sorted(set(fatal_checks) - set(check_names))
    if unknown_fatal:
        raise ValueError(
            "Unknown checkpoint_gate.fatal_checks: "
            + ", ".join(unknown_fatal)
        )
    if len(fatal_checks) != len(set(fatal_checks)):
        raise ValueError("checkpoint_gate.fatal_checks contains duplicates")

    configured_monitoring = gate_config.get("monitoring_only_checks")
    monitoring_only_checks = (
        [name for name in check_names if name not in fatal_checks]
        if configured_monitoring is None
        else [str(name) for name in configured_monitoring]
    )
    unknown_monitoring = sorted(set(monitoring_only_checks) - set(check_names))
    if unknown_monitoring:
        raise ValueError(
            "Unknown checkpoint_gate.monitoring_only_checks: "
            + ", ".join(unknown_monitoring)
        )
    if len(monitoring_only_checks) != len(set(monitoring_only_checks)):
        raise ValueError(
            "checkpoint_gate.monitoring_only_checks contains duplicates"
        )
    overlap = sorted(set(fatal_checks) & set(monitoring_only_checks))
    if overlap:
        raise ValueError(
            "Fatal and monitoring-only checkpoint checks overlap: "
            + ", ".join(overlap)
        )
    uncovered = sorted(
        set(check_names) - set(fatal_checks) - set(monitoring_only_checks)
    )
    if uncovered:
        raise ValueError(
            "Checkpoint checks are not assigned to an enforcement class: "
            + ", ".join(uncovered)
        )

    failed_fatal = [name for name in fatal_checks if not bool(checks[name])]
    failed_monitoring = [
        name for name in monitoring_only_checks if not bool(checks[name])
    ]
    return {
        "policy_version": gate_config.get(
            "policy_version", "all_checks_fatal_v1"
        ),
        "mode": gate_config.get(
            "enforcement_mode",
            (
                "all_checks_fatal"
                if configured_fatal is None
                else "configured_fatal_checks"
            ),
        ),
        "fatal_checks": fatal_checks,
        "monitoring_only_checks": monitoring_only_checks,
        "failed_fatal_checks": failed_fatal,
        "failed_monitoring_only_checks": failed_monitoring,
        "quality_gate_status": (
            "pass" if all(bool(value) for value in checks.values()) else "fail"
        ),
        "training_gate_status": "pass" if not failed_fatal else "fail",
    }


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _requires_grad(model: nn.Module, enabled: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(enabled)


def _build_models(
    model_config: dict[str, Any], device: torch.device
) -> tuple[nn.Module, nn.Module]:
    generator_blocks = int(model_config["generator_blocks"])
    discriminator_blocks = int(model_config["discriminator_blocks"])
    dropout = float(model_config["dropout"])
    negative_slope = float(model_config["negative_slope"])
    discriminator_output = model_config.get("discriminator_output", "linear")
    weight_initialization = model_config.get(
        "weight_initialization", "pytorch_default"
    )
    if weight_initialization != "pytorch_default":
        raise ValueError(
            "The recovered baseline requires weight_initialization="
            "'pytorch_default'"
        )
    generator: nn.Module = AblationGenerator(
        num_blocks=generator_blocks,
        dropout=dropout,
        negative_slope=negative_slope,
    )
    discriminator: nn.Module = AblationDiscriminator(
        num_blocks=discriminator_blocks,
        dropout=dropout,
        negative_slope=negative_slope,
        output_activation=discriminator_output,
    )
    return generator.to(device), discriminator.to(device)


def _balanced_subset(
    dataset: ShardedPairedFieldDataset, sample_count: int
) -> Subset[Any]:
    if sample_count < 2 or sample_count % 2:
        raise ValueError("dry-run sample count must be a positive even integer")
    per_scenario = sample_count // 2
    indices: list[int] = []
    for scenario in ("fold", "fold_fault"):
        selected = [
            index
            for index, row in enumerate(dataset.rows)
            if row["scenario"] == scenario
        ][:per_scenario]
        if len(selected) != per_scenario:
            raise ValueError(f"Not enough {scenario} samples for the dry run")
        indices.extend(selected)
    return Subset(dataset, indices)


def _epoch_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    workers: int,
    pin_memory: bool,
    seed: int,
    epoch: int,
) -> DataLoader[Any]:
    generator = torch.Generator()
    generator.manual_seed(seed * 1_000_003 + epoch)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
        generator=generator,
    )


def _training_step(
    *,
    angle: torch.Tensor,
    real_field: torch.Tensor,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_generator: Adam,
    optimizer_discriminator: Adam,
    scaler_generator: torch.amp.GradScaler,
    scaler_discriminator: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
) -> tuple[float, float, bool, bool]:
    current_batch = angle.size(0)
    real_label = torch.ones(current_batch, 1, device=device)
    fake_label = torch.zeros(current_batch, 1, device=device)

    _requires_grad(discriminator, True)
    optimizer_discriminator.zero_grad(set_to_none=True)
    discriminator_scale_before = scaler_discriminator.get_scale()
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        fake_field = generator(angle)
        real_score = discriminator(angle, real_field)
        fake_score = discriminator(angle, fake_field.detach())
        discriminator_loss = 0.5 * (
            criterion(real_score, real_label) + criterion(fake_score, fake_label)
        )
    if not torch.isfinite(discriminator_loss):
        raise FloatingPointError("Non-finite discriminator loss")
    scaler_discriminator.scale(discriminator_loss).backward()
    scaler_discriminator.step(optimizer_discriminator)
    scaler_discriminator.update()
    discriminator_overflow = (
        scaler_discriminator.get_scale() < discriminator_scale_before
    )

    _requires_grad(discriminator, False)
    optimizer_generator.zero_grad(set_to_none=True)
    generator_scale_before = scaler_generator.get_scale()
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        fake_score_for_generator = discriminator(angle, fake_field)
        generator_loss = criterion(fake_score_for_generator, real_label)
    if not torch.isfinite(generator_loss):
        raise FloatingPointError("Non-finite generator loss")
    scaler_generator.scale(generator_loss).backward()
    scaler_generator.step(optimizer_generator)
    scaler_generator.update()
    generator_overflow = scaler_generator.get_scale() < generator_scale_before
    _requires_grad(discriminator, True)
    return (
        float(generator_loss.item()),
        float(discriminator_loss.item()),
        generator_overflow,
        discriminator_overflow,
    )


def _checkpoint_payload(
    *,
    epoch: int,
    global_step: int,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_generator: Adam,
    optimizer_discriminator: Adam,
    scheduler_generator: ExponentialLR,
    scheduler_discriminator: ExponentialLR,
    scaler_generator: torch.amp.GradScaler,
    scaler_discriminator: torch.amp.GradScaler,
    history: list[dict[str, Any]],
    run_identity: dict[str, Any],
    training_config: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "code_version": __version__,
        "saved_at_utc": _utc_now(),
        "epoch": epoch,
        "global_step": global_step,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_generator": optimizer_generator.state_dict(),
        "optimizer_discriminator": optimizer_discriminator.state_dict(),
        "scheduler_generator": scheduler_generator.state_dict(),
        "scheduler_discriminator": scheduler_discriminator.state_dict(),
        "scaler_generator": scaler_generator.state_dict(),
        "scaler_discriminator": scaler_discriminator.state_dict(),
        "rng_state": capture_rng_state(),
        "history": history,
        "run_identity": run_identity,
        "training_config": training_config,
        "environment": environment,
    }


def save_full_checkpoint(path: str | Path, payload: dict[str, Any]) -> str:
    target = Path(path)
    _atomic_torch_save(target, payload)
    return sha256_file(target)


def load_full_checkpoint(
    path: str | Path,
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_generator: Adam,
    optimizer_discriminator: Adam,
    scheduler_generator: ExponentialLR,
    scheduler_discriminator: ExponentialLR,
    scaler_generator: torch.amp.GradScaler,
    scaler_discriminator: torch.amp.GradScaler,
    expected_identity: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if checkpoint.get("run_identity") != expected_identity:
        raise ValueError("Checkpoint run identity does not match the requested run")
    generator.load_state_dict(checkpoint["generator"], strict=True)
    discriminator.load_state_dict(checkpoint["discriminator"], strict=True)
    optimizer_generator.load_state_dict(checkpoint["optimizer_generator"])
    optimizer_discriminator.load_state_dict(checkpoint["optimizer_discriminator"])
    scheduler_generator.load_state_dict(checkpoint["scheduler_generator"])
    scheduler_discriminator.load_state_dict(checkpoint["scheduler_discriminator"])
    scaler_generator.load_state_dict(checkpoint["scaler_generator"])
    scaler_discriminator.load_state_dict(checkpoint["scaler_discriminator"])
    restore_rng_state(checkpoint["rng_state"])
    return checkpoint


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def _latest_checkpoint(output: Path) -> Path:
    latest_path = output / "latest.json"
    if not latest_path.is_file():
        raise FileNotFoundError(f"No resume pointer: {latest_path}")
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    checkpoint = output / latest["checkpoint"]
    if sha256_file(checkpoint) != latest["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    return checkpoint


def run_formal_training(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    learning_curve: str,
    seed: int,
    resume: bool = False,
    dry_run: bool = False,
    dry_run_epochs: int = 2,
    dry_run_samples: int = 32,
) -> dict[str, Any]:
    config_file = Path(config_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if learning_curve not in {"5k", "10k", "20k"}:
        raise ValueError("learning_curve must be 5k, 10k, or 20k")
    formal_seeds = {int(value) for value in config["optimization"]["training_seeds"]}
    if not dry_run and seed not in formal_seeds:
        raise ValueError(f"Formal seed must be one of {sorted(formal_seeds)}")
    if dry_run and seed in formal_seeds:
        raise ValueError("Dry runs must not use a frozen formal training seed")
    runtime = config["runtime"]
    if not runtime["amp"] or runtime["gradient_accumulation"]:
        raise ValueError("Frozen training requires AMP without gradient accumulation")
    validated_batch_size = int(
        config["runtime_validation"]["selected_batch_size"]
    )
    if int(runtime["batch_size"]) != validated_batch_size:
        raise ValueError("Runtime batch size differs from the frozen configuration")
    if runtime["amp_dtype"] != "float16":
        raise ValueError("Frozen training requires float16 AMP")
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA")
    device = torch.device(runtime["device"])

    dataset_root = (
        config_file.parent / config["dataset"]["path_relative_to_config"]
    ).resolve()
    dataset_summary = json.loads(
        (dataset_root / "dataset_summary.json").read_text(encoding="utf-8")
    )
    if dataset_summary["config_hash"] != config["dataset"]["config_hash"]:
        raise ValueError("Dataset config hash differs from the formal training config")
    if dataset_summary["manifest_sha256"] != config["dataset"]["manifest_sha256"]:
        raise ValueError("Dataset manifest hash differs from the formal training config")

    run_kind = "dry_run" if dry_run else "formal"
    run_identity = {
        "run_kind": run_kind,
        "learning_curve": learning_curve,
        "seed": seed,
        "dataset_config_hash": dataset_summary["config_hash"],
        "dataset_manifest_sha256": dataset_summary["manifest_sha256"],
        "training_config_sha256": sha256_file(config_file),
        "model": config["main_model"],
        "batch_size": int(runtime["batch_size"]),
        "amp_dtype": runtime["amp_dtype"],
    }
    target_epochs = (
        int(dry_run_epochs) if dry_run else int(config["optimization"]["epochs"])
    )
    checkpoint_interval = 1 if dry_run else 10
    if target_epochs < 1:
        raise ValueError("target epochs must be positive")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Training output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "device_total_memory": torch.cuda.get_device_properties(device).total_memory,
        "platform": platform.platform(),
        "code_version": __version__,
    }
    run_path = output / "run.json"
    if resume:
        previous_run = json.loads(run_path.read_text(encoding="utf-8"))
        if previous_run["run_identity"] != run_identity:
            raise ValueError("Existing run identity does not match the requested run")
        generated_at = previous_run["generated_at_utc"]
    else:
        generated_at = _utc_now()
    run_record = {
        "status": "running",
        "generated_at_utc": generated_at,
        "updated_at_utc": _utc_now(),
        "target_epochs": target_epochs,
        "run_identity": run_identity,
        "environment": environment,
    }
    _atomic_json(run_path, run_record)

    dataset = ShardedPairedFieldDataset(
        dataset_root, splits="train", learning_curve=learning_curve
    )
    training_dataset: Dataset[Any] = (
        _balanced_subset(dataset, dry_run_samples) if dry_run else dataset
    )
    seed_everything(seed)
    generator, discriminator = _build_models(config["main_model"], device)
    learning_rate = float(config["optimization"]["learning_rate"])
    beta1, beta2 = [float(value) for value in config["optimization"]["betas"]]
    gamma = float(config["optimization"]["scheduler_gamma_per_epoch"])
    optimizer_generator = Adam(
        generator.parameters(), lr=learning_rate, betas=(beta1, beta2)
    )
    optimizer_discriminator = Adam(
        discriminator.parameters(), lr=learning_rate, betas=(beta1, beta2)
    )
    scheduler_generator = ExponentialLR(optimizer_generator, gamma=gamma)
    scheduler_discriminator = ExponentialLR(optimizer_discriminator, gamma=gamma)
    scaler_generator = torch.amp.GradScaler("cuda", enabled=True)
    scaler_discriminator = torch.amp.GradScaler("cuda", enabled=True)
    criterion = nn.MSELoss()
    if config["main_model"]["adversarial_loss"] != "mse":
        raise ValueError("Training currently requires MSE")
    history: list[dict[str, Any]] = []
    start_epoch = 1
    global_step = 0

    try:
        if resume:
            checkpoint_path = _latest_checkpoint(output)
            checkpoint = load_full_checkpoint(
                checkpoint_path,
                generator=generator,
                discriminator=discriminator,
                optimizer_generator=optimizer_generator,
                optimizer_discriminator=optimizer_discriminator,
                scheduler_generator=scheduler_generator,
                scheduler_discriminator=scheduler_discriminator,
                scaler_generator=scaler_generator,
                scaler_discriminator=scaler_discriminator,
                expected_identity=run_identity,
            )
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint["global_step"])
            history = list(checkpoint["history"])

        for epoch in range(start_epoch, target_epochs + 1):
            generator.train()
            discriminator.train()
            loader = _epoch_loader(
                training_dataset,
                batch_size=int(runtime["batch_size"]),
                workers=int(runtime["dataloader_workers"]),
                pin_memory=bool(runtime["pin_memory"]),
                seed=seed,
                epoch=epoch,
            )
            generator_total = 0.0
            discriminator_total = 0.0
            sample_count = 0
            generator_overflows = 0
            discriminator_overflows = 0
            started = time.perf_counter()
            for angle, real_field in loader:
                angle = angle.to(device, non_blocking=True)
                real_field = real_field.to(device, non_blocking=True)
                (
                    generator_loss,
                    discriminator_loss,
                    generator_overflow,
                    discriminator_overflow,
                ) = _training_step(
                    angle=angle,
                    real_field=real_field,
                    generator=generator,
                    discriminator=discriminator,
                    optimizer_generator=optimizer_generator,
                    optimizer_discriminator=optimizer_discriminator,
                    scaler_generator=scaler_generator,
                    scaler_discriminator=scaler_discriminator,
                    criterion=criterion,
                    device=device,
                    amp=True,
                )
                current_batch = angle.size(0)
                generator_total += generator_loss * current_batch
                discriminator_total += discriminator_loss * current_batch
                sample_count += current_batch
                generator_overflows += int(generator_overflow)
                discriminator_overflows += int(discriminator_overflow)
                global_step += 1
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            scheduler_generator.step()
            scheduler_discriminator.step()
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "samples": sample_count,
                "generator_loss": generator_total / sample_count,
                "discriminator_loss": discriminator_total / sample_count,
                "generator_learning_rate": scheduler_generator.get_last_lr()[0],
                "discriminator_learning_rate": scheduler_discriminator.get_last_lr()[0],
                "generator_amp_scale": scaler_generator.get_scale(),
                "discriminator_amp_scale": scaler_discriminator.get_scale(),
                "generator_amp_overflows": generator_overflows,
                "discriminator_amp_overflows": discriminator_overflows,
                "seconds": seconds,
                "samples_per_second": sample_count / seconds,
            }
            history.append(row)
            _write_history(output / "training_history.csv", history)
            _atomic_json(output / "progress.json", row)

            is_candidate = epoch % checkpoint_interval == 0 or epoch == target_epochs
            checkpoint_name = (
                f"checkpoint_epoch_{epoch:04d}.pt"
                if is_candidate
                else "recovery_latest.pt"
            )
            checkpoint_path = output / "checkpoints" / checkpoint_name
            payload = _checkpoint_payload(
                epoch=epoch,
                global_step=global_step,
                generator=generator,
                discriminator=discriminator,
                optimizer_generator=optimizer_generator,
                optimizer_discriminator=optimizer_discriminator,
                scheduler_generator=scheduler_generator,
                scheduler_discriminator=scheduler_discriminator,
                scaler_generator=scaler_generator,
                scaler_discriminator=scaler_discriminator,
                history=history,
                run_identity=run_identity,
                training_config=config,
                environment=environment,
            )
            checkpoint_hash = save_full_checkpoint(checkpoint_path, payload)
            _atomic_json(
                output / "latest.json",
                {
                    "checkpoint": str(checkpoint_path.relative_to(output)),
                    "sha256": checkpoint_hash,
                    "epoch": epoch,
                    "candidate": is_candidate,
                },
            )
            print(json.dumps({"event": "epoch_completed", **row}), flush=True)

            gate_config = config.get("checkpoint_gate", {})
            gate_due = (
                bool(gate_config.get("enabled"))
                and epoch >= int(gate_config["minimum_epoch"])
                and epoch % int(gate_config["interval_epochs"]) == 0
            )
            if gate_due:
                from .checkpoint_qc import run_checkpoint_qc

                qc_path = output / "qc" / f"checkpoint_epoch_{epoch:04d}_qc.json"
                qc_result = run_checkpoint_qc(
                    config_path=config_file,
                    checkpoint_path=checkpoint_path,
                    output_json=qc_path,
                    parent_count=int(gate_config["parent_count"]),
                    samples_per_parent=int(gate_config["samples_per_parent"]),
                    seed=int(gate_config["seed"]),
                )
                gate_result = qc_result["gate"]
                enforcement = _checkpoint_enforcement(
                    gate_result["checks"], gate_config
                )
                enforcement_path = (
                    output
                    / "qc"
                    / f"checkpoint_epoch_{epoch:04d}_enforcement.json"
                )
                _atomic_json(
                    enforcement_path,
                    {
                        "schema_version": 1,
                        "generated_at_utc": _utc_now(),
                        "epoch": epoch,
                        "checkpoint_qc": str(qc_path.relative_to(output)),
                        "checkpoint_qc_sha256": sha256_file(qc_path),
                        "checks": gate_result["checks"],
                        **enforcement,
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "checkpoint_qc_completed",
                            "epoch": epoch,
                            "status": enforcement["training_gate_status"],
                            "quality_status": gate_result["status"],
                            "summary": qc_result["summary"],
                            "checks": gate_result["checks"],
                            "failed_fatal_checks": enforcement[
                                "failed_fatal_checks"
                            ],
                            "failed_monitoring_only_checks": enforcement[
                                "failed_monitoring_only_checks"
                            ],
                        }
                    ),
                    flush=True,
                )
                if enforcement["training_gate_status"] != "pass":
                    run_record.update(
                        {
                            "status": "stopped_qc_failure",
                            "updated_at_utc": _utc_now(),
                            "completed_epochs": epoch,
                            "global_step": global_step,
                            "failed_qc": str(qc_path.relative_to(output)),
                            "failed_qc_enforcement": str(
                                enforcement_path.relative_to(output)
                            ),
                            "failed_fatal_checks": enforcement[
                                "failed_fatal_checks"
                            ],
                        }
                    )
                    _atomic_json(run_path, run_record)
                    return run_record

        run_record.update(
            {
                "status": "complete",
                "updated_at_utc": _utc_now(),
                "completed_at_utc": _utc_now(),
                "completed_epochs": history[-1]["epoch"] if history else 0,
                "global_step": global_step,
            }
        )
        _atomic_json(run_path, run_record)
        return run_record
    except BaseException as error:
        run_record.update(
            {
                "status": "failed",
                "updated_at_utc": _utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        _atomic_json(run_path, run_record)
        raise
    finally:
        dataset.close()
        del generator, discriminator
        gc.collect()
        torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--learning-curve", choices=["5k", "10k", "20k"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-epochs", type=int, default=2)
    parser.add_argument("--dry-run-samples", type=int, default=32)
    args = parser.parse_args(argv)
    result = run_formal_training(
        config_path=args.config,
        output_dir=args.output_dir,
        learning_curve=args.learning_curve,
        seed=args.seed,
        resume=args.resume,
        dry_run=args.dry_run,
        dry_run_epochs=args.dry_run_epochs,
        dry_run_samples=args.dry_run_samples,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
