import unittest

import numpy as np

from test_ops_gradient import attack
from vae import main


class EarlyStopTests(unittest.TestCase):
    def test_stops_at_step_one_when_already_past_threshold(self):
        # A threshold below any reachable margin stops before the first update, so the bounded
        # image is the untouched clean image.
        image, adversarial = attack(linf_eps=16 / 255, early_stop_margin=-1e9)
        self.assertTrue(np.array_equal(np.asarray(adversarial), np.asarray(image)))

    def test_unreachable_threshold_matches_no_early_stop(self):
        _, never = attack(linf_eps=16 / 255, early_stop_margin=1e9)
        _, off = attack(linf_eps=16 / 255, early_stop_margin=None)
        self.assertTrue(np.array_equal(np.asarray(never), np.asarray(off)))

    def test_cli_default_is_off_and_can_be_enabled(self):
        base = ["--transfer-model", "all", "--run-name", "x"]
        self.assertIsNone(main.parse_args(base).early_stop_margin)
        self.assertEqual(main.parse_args(base + ["--early-stop-margin", "5"]).early_stop_margin, 5.0)


if __name__ == "__main__":
    unittest.main()
