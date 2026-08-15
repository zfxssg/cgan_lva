import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from cgan_lva.formal_training import (
    _build_models,
    _checkpoint_enforcement,
    _checkpoint_payload,
    capture_rng_state,
    load_full_checkpoint,
    restore_rng_state,
    save_full_checkpoint,
    sha256_file,
)
from cgan_lva.models import AblationDiscriminator, AblationGenerator, Generator


class FormalCheckpointTests(unittest.TestCase):
    def test_checkpoint_enforcement_defaults_to_all_checks_fatal(self) -> None:
        result = _checkpoint_enforcement(
            {"finite": True, "orientation_mae_degrees_max": False},
            {},
        )
        self.assertEqual(result["training_gate_status"], "fail")
        self.assertEqual(result["quality_gate_status"], "fail")
        self.assertEqual(
            result["failed_fatal_checks"],
            ["orientation_mae_degrees_max"],
        )

    def test_checkpoint_enforcement_can_monitor_quality_nonfatally(self) -> None:
        result = _checkpoint_enforcement(
            {
                "finite": True,
                "amplitude_ratio_mean_min": True,
                "orientation_mae_degrees_max": False,
                "diversity_ratio_mean_min": False,
            },
            {
                "policy_version": "ablation_v2_safety_only",
                "enforcement_mode": (
                    "safety_only_fatal_quality_monitored"
                ),
                "fatal_checks": ["finite", "amplitude_ratio_mean_min"],
                "monitoring_only_checks": [
                    "orientation_mae_degrees_max",
                    "diversity_ratio_mean_min",
                ],
            },
        )
        self.assertEqual(result["training_gate_status"], "pass")
        self.assertEqual(result["quality_gate_status"], "fail")
        self.assertEqual(result["failed_fatal_checks"], [])
        self.assertEqual(
            result["failed_monitoring_only_checks"],
            [
                "orientation_mae_degrees_max",
                "diversity_ratio_mean_min",
            ],
        )

    def test_formal_builder_preserves_pytorch_default_initialization(self) -> None:
        config = {
            "generator_blocks": 8,
            "discriminator_blocks": 3,
            "dropout": 0.5,
            "negative_slope": 0.2,
            "weight_initialization": "pytorch_default",
        }
        torch.manual_seed(42)
        expected = Generator(dropout=0.5, negative_slope=0.2)
        expected_state = {
            name: value.detach().clone()
            for name, value in expected.state_dict().items()
        }
        torch.manual_seed(42)
        actual, _ = _build_models(config, torch.device("cpu"))
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, expected_state[name]), name)

    def test_formal_builder_rejects_unfrozen_initialization(self) -> None:
        config = {
            "generator_blocks": 8,
            "discriminator_blocks": 3,
            "dropout": 0.5,
            "negative_slope": 0.2,
            "weight_initialization": "kaiming_normal",
        }
        with self.assertRaisesRegex(ValueError, "pytorch_default"):
            _build_models(config, torch.device("cpu"))

    def test_rng_state_round_trip(self) -> None:
        random.seed(12)
        np.random.seed(12)
        torch.manual_seed(12)
        state = capture_rng_state()
        expected = (random.random(), float(np.random.random()), float(torch.rand(1)))
        restore_rng_state(state)
        actual = (random.random(), float(np.random.random()), float(torch.rand(1)))
        self.assertEqual(expected, actual)

    def test_full_checkpoint_round_trip(self) -> None:
        generator = AblationGenerator(channels=4, num_blocks=1)
        discriminator = AblationDiscriminator(
            image_size=9, base_channels=4, maximum_channels=8, num_blocks=1
        )
        optimizer_generator = Adam(generator.parameters(), lr=2e-4)
        optimizer_discriminator = Adam(discriminator.parameters(), lr=2e-4)
        scheduler_generator = ExponentialLR(optimizer_generator, gamma=0.96)
        scheduler_discriminator = ExponentialLR(optimizer_discriminator, gamma=0.96)
        scaler_generator = torch.amp.GradScaler("cuda", enabled=False)
        scaler_discriminator = torch.amp.GradScaler("cuda", enabled=False)
        identity = {"seed": 42, "learning_curve": "5k"}
        payload = _checkpoint_payload(
            epoch=1,
            global_step=2,
            generator=generator,
            discriminator=discriminator,
            optimizer_generator=optimizer_generator,
            optimizer_discriminator=optimizer_discriminator,
            scheduler_generator=scheduler_generator,
            scheduler_discriminator=scheduler_discriminator,
            scaler_generator=scaler_generator,
            scaler_discriminator=scaler_discriminator,
            history=[{"epoch": 1}],
            run_identity=identity,
            training_config={"batch_size": 16},
            environment={"device": "cpu"},
        )
        expected = next(generator.parameters()).detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            digest = save_full_checkpoint(path, payload)
            self.assertEqual(digest, sha256_file(path))
            with torch.no_grad():
                next(generator.parameters()).add_(1.0)
            checkpoint = load_full_checkpoint(
                path,
                generator=generator,
                discriminator=discriminator,
                optimizer_generator=optimizer_generator,
                optimizer_discriminator=optimizer_discriminator,
                scheduler_generator=scheduler_generator,
                scheduler_discriminator=scheduler_discriminator,
                scaler_generator=scaler_generator,
                scaler_discriminator=scaler_discriminator,
                expected_identity=identity,
            )
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertTrue(torch.equal(next(generator.parameters()), expected))


if __name__ == "__main__":
    unittest.main()
