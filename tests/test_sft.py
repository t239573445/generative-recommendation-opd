"""Validate click labels, catalog cross entropy and comparisons on paired users."""
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.opd_loss import supports_for_actions
from src.sft import supervised_loss, target_tokens
from src.train import read_args, run_config


class Tokenizer:
    def convert_tokens_to_ids(self, terms):
        return [int(t[5:-1]) + 10 * "abc".index(t[3]) for t in terms]

    def convert_ids_to_tokens(self, ids):
        return [f"<s_{'abc'[x // 10]}_{x % 10}>" for x in ids]


class SupervisedControl(unittest.TestCase):
    def test_click_selection_is_replayable_and_does_not_advance_opd_rng(self):
        row = {"sample_id": "p1", "target_sids": [[1, 2, 3], [2, 3, 1], [1, 2, 3]]}
        rng = random.getstate()
        target = target_tokens(row, Tokenizer(), 42)
        self.assertIn(target, [[1, 12, 23], [2, 13, 21]])
        row["target_sids"] = [[2, 3, 1], [1, 2, 3]]
        self.assertEqual(target, target_tokens(row, Tokenizer(), 42))
        self.assertEqual(rng, random.getstate())
        row["target_sids"] = []
        with self.assertRaises(ValueError):
            target_tokens(row, Tokenizer(), 42)

    def test_loss_ignores_illegal_logits_and_repeated_padding(self):
        choices = {(): [1, 2], (1,): [3], (2,): [3, 4], (1, 3): [5, 6], (2, 4): [6]}
        actions = torch.tensor([[1, 3, 5], [2, 4, 6]])
        supports = supports_for_actions(actions.tolist(), choices, "cpu")
        logits = torch.arange(42, dtype=torch.float32).reshape(2, 3, 7).requires_grad_()
        loss = supervised_loss(logits, actions, supports)
        terms = []
        for row, codes in enumerate(actions.tolist()):
            for position, target in enumerate(codes):
                valid = choices[tuple(codes[:position])]
                scores = logits[row, position, valid]
                terms.append(scores.logsumexp(0) - scores[valid.index(target)])
        torch.testing.assert_close(loss, torch.stack(terms).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[:, :, 0].abs().sum(), 0)
        with self.assertRaises(ValueError):
            supports_for_actions([[2, 3, 5]], choices, "cpu")

    def test_sft_never_fingerprints_teacher_or_reuses_opd_identity(self):
        with TemporaryDirectory() as tmp:
            student = Path(tmp, "student")
            student.mkdir()
            catalog = Path(tmp, "items.jsonl")
            catalog.write_text("[1,2,3]\n")
            cli = ["--output", tmp, "--student", str(student), "--teacher", str(Path(tmp, "missing")),
                   "--catalog", str(catalog)]
            sft = run_config(read_args(cli + ["--method", "sft"]), 115745, "data")
            self.assertEqual(sft["steps"], 3618)
            self.assertEqual(sft["warmup_steps"], 109)
            self.assertEqual(sft["method"], "sft")
            self.assertNotIn("teacher_id", sft)
            self.assertEqual(read_args(cli).method, "opd")
            with self.assertRaises(FileNotFoundError):
                run_config(read_args(cli), 115745, "data")


if __name__ == "__main__":
    unittest.main()
