import unittest

import torch

from cgan_lva.models import (
    AblationDiscriminator,
    AblationGenerator,
    configure_generator_inference,
)


class ModelTests(unittest.TestCase):
    def test_main_architecture_runs_with_linear_discriminator(self) -> None:
        generator = AblationGenerator(channels=8, num_blocks=8)
        discriminator = AblationDiscriminator(
            image_size=17,
            base_channels=4,
            maximum_channels=16,
            num_blocks=3,
            output_activation="linear",
        )
        angle = torch.zeros(2, 1, 17, 17)
        field = generator(angle)
        self.assertEqual(tuple(field.shape), tuple(angle.shape))
        self.assertEqual(tuple(discriminator(angle, field).shape), (2, 1))

    def test_depth_sensitivity_architectures_run(self) -> None:
        for generator_blocks, discriminator_blocks in ((4, 3), (8, 3), (8, 5)):
            generator = AblationGenerator(
                channels=8,
                num_blocks=generator_blocks,
                negative_slope=0.2,
            )
            discriminator = AblationDiscriminator(
                image_size=17,
                base_channels=4,
                maximum_channels=16,
                num_blocks=discriminator_blocks,
                negative_slope=0.2,
                output_activation="linear",
            )
            angle = torch.zeros(1, 1, 17, 17)
            field = generator(angle)
            self.assertEqual(tuple(field.shape), tuple(angle.shape))
            self.assertEqual(tuple(discriminator(angle, field).shape), (1, 1))

    def test_stochastic_inference_keeps_batch_norm_fixed(self) -> None:
        generator = AblationGenerator(channels=8, num_blocks=4)
        configure_generator_inference(generator, stochastic=True)
        batch_norm_training = [
            module.training
            for module in generator.modules()
            if isinstance(module, torch.nn.BatchNorm2d)
        ]
        dropout_training = [
            module.training
            for module in generator.modules()
            if isinstance(module, torch.nn.Dropout2d)
        ]
        self.assertTrue(batch_norm_training)
        self.assertFalse(any(batch_norm_training))
        self.assertTrue(dropout_training)
        self.assertTrue(all(dropout_training))


if __name__ == "__main__":
    unittest.main()
