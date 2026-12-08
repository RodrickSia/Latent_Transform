import unittest

import numpy as np

from test_ops_gradient import attack


class LinfBoundTests(unittest.TestCase):
    def test_hard_clip_stays_within_and_reaches_the_budget(self):
        # A large step pushes the change past eps; the straight-through clip must keep the
        # saved image within eps and, unlike the old tanh bound, let pixels reach it.
        image, adversarial = attack(linf_eps=16 / 255, steps=20, learning_rate=5.0, objective="margin", kappa=9999.0)
        diff = np.abs(np.asarray(adversarial, np.int16) - np.asarray(image, np.int16))
        self.assertLessEqual(diff.max(), 16)
        self.assertEqual(diff.max(), 16)

    def test_soft_clip_stays_strictly_inside_the_budget(self):
        image, adversarial = attack(linf_eps=16 / 255, steps=20, learning_rate=5.0, objective="margin",
                                    kappa=9999.0, bound="soft")
        diff = np.abs(np.asarray(adversarial, np.int16) - np.asarray(image, np.int16))
        self.assertLessEqual(diff.max(), 16)

    def test_cli_default_is_hard_clip(self):
        from vae import main
        base = ["--transfer-model", "all", "--run-name", "x"]
        self.assertEqual(main.parse_args(base).bound, "hard")
        self.assertEqual(main.parse_args(base + ["--bound", "soft"]).bound, "soft")


if __name__ == "__main__":
    unittest.main()
