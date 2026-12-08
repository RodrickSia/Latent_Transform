import unittest

import torch
from torch import nn

from vae.loss import margin_loss
from vlm.evaluate import recall, retrieval_metrics
from vlm.models import VLM, RetrievalHead, ZeroShotHead


class FakeVLM(VLM):
    """Linear 'image encoder' on a flattened 2x2 image: 12 -> 4 dims."""

    def __init__(self):
        super().__init__("fake", 2, (0.5,) * 3, (0.5,) * 3, logit_scale=10.0, weights="fake")
        self.proj = nn.Linear(12, 4, bias=False)

    def image_features(self, x):
        return self.proj(x.flatten(1))


class TestHeads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vlm = FakeVLM()
        self.x = torch.randn(3, 3, 2, 2)

    def test_zeroshot_logits_are_scaled_cosine(self):
        text = torch.randn(7, 4)
        logits = ZeroShotHead(self.vlm, text)(self.x)
        expected = 10.0 * nn.functional.cosine_similarity(
            self.vlm.image_features(self.x)[:, None], text[None], dim=-1)
        self.assertEqual(logits.shape, (3, 7))
        torch.testing.assert_close(logits, expected)

    def test_retrieval_margin_is_best_other_minus_best_own(self):
        captions = torch.randn(10, 4)
        positives = [2, 3, 4]
        head = RetrievalHead(self.vlm, captions, reduce="max")
        head.set_positives(positives)
        out = head(self.x)
        self.assertEqual(out.shape, (3, 1 + 7))
        scores = 10.0 * nn.functional.normalize(self.vlm.image_features(self.x), dim=-1) \
            @ nn.functional.normalize(captions, dim=-1).T
        others = [i for i in range(10) if i not in positives]
        expected = (scores[:, others].amax(1) - scores[:, positives].amax(1)).mean()
        torch.testing.assert_close(margin_loss(out, torch.zeros(3, dtype=torch.long), kappa=1e9), expected)

    def test_retrieval_ce_is_multi_positive(self):
        captions = torch.randn(10, 4)
        head = RetrievalHead(self.vlm, captions, reduce="logsumexp")
        head.set_positives([0, 5])
        out = head(self.x)
        scores = 10.0 * nn.functional.normalize(self.vlm.image_features(self.x), dim=-1) \
            @ nn.functional.normalize(captions, dim=-1).T
        expected = (scores.logsumexp(1) - scores[:, [0, 5]].logsumexp(1)).mean()
        torch.testing.assert_close(nn.functional.cross_entropy(out, torch.zeros(3, dtype=torch.long)), expected)

    def test_single_positive_matches_plain_margin(self):
        captions = torch.randn(6, 4)
        head = RetrievalHead(self.vlm, captions)
        head.set_positives([3])
        zero = ZeroShotHead(self.vlm, captions)
        label = torch.full((3,), 3)
        torch.testing.assert_close(margin_loss(head(self.x), torch.zeros(3, dtype=torch.long), 1e9),
                                   margin_loss(zero(self.x), label, 1e9))

    def test_forward_without_positives_raises(self):
        with self.assertRaises(RuntimeError):
            RetrievalHead(self.vlm, torch.randn(4, 4))(self.x)


class TestRecall(unittest.TestCase):
    def test_known_ranking(self):
        # 3 images, 2 captions each; captions 0-1 -> image 0, 2-3 -> image 1, 4-5 -> image 2
        owner = torch.tensor([0, 0, 1, 1, 2, 2])
        images = torch.eye(3)
        captions = torch.zeros(6, 3)
        captions[0, 0] = captions[1, 0] = 1     # image 0: both captions match
        captions[2, 1] = 1                      # image 1: caption 2 matches
        captions[3, 2] = 0.5                    # caption 3 points at image 2 (wrong)
        captions[4, 2] = 0.9                    # image 2: caption 4 matches
        captions[5, 0] = 0.1                    # caption 5 points at image 0 (wrong)
        hits = recall(images, captions, owner)
        self.assertEqual(hits["tr@1"].tolist(), [True, True, True])
        self.assertEqual(hits["ir@1"].tolist(), [True, True, True, False, True, False])
        self.assertTrue(hits["ir@5"].all())

    def test_chunked_matches_unchunked(self):
        torch.manual_seed(0)
        images = nn.functional.normalize(torch.randn(7, 4), dim=-1)
        captions = nn.functional.normalize(torch.randn(21, 4), dim=-1)
        owner = torch.arange(7).repeat_interleave(3)
        full, chunked = recall(images, captions, owner), recall(images, captions, owner, chunk=2)
        for key in full:
            self.assertEqual(full[key].tolist(), chunked[key].tolist())

    def test_asr_counts_only_clean_correct(self):
        clean = {f"{t}@{k}": torch.tensor([True, True, False, True]) for t in ("tr", "ir") for k in (1, 5, 10)}
        adv = {f"{t}@{k}": torch.tensor([False, True, False, False]) for t in ("tr", "ir") for k in (1, 5, 10)}
        m = retrieval_metrics(clean, adv)
        self.assertAlmostEqual(m["tr_asr_pct"], 100 * 2 / 3)
        self.assertAlmostEqual(m["tr@1_clean_pct"], 75.0)
        self.assertAlmostEqual(m["tr@1_drop_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
