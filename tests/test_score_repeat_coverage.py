"""Repeat-ceiling coverage should be visible without changing its calculation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import judgesense_score as scorer


class RepeatCoverageTests(unittest.TestCase):
    def check_output(self, repeats, count):
        rows = []
        bench = {}
        for i in range(4):
            pid = str(i)
            a, b = ("NO", "YES") if i % 2 else ("YES", "YES")
            bench[pid] = {"_task": "factuality", "item_id": pid}
            rows.append({"pair_id": pid, "decision_a": a, "decision_b": b,
                         **repeats.get(i, {})})
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / "preds.jsonl"
            output = Path(directory) / "output.json"
            predictions.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            args = ["judgesense_score.py", str(predictions), "--bootstrap", "20",
                    "--json", str(output)]
            stdout = io.StringIO()
            with patch.object(scorer, "_load_benchmark", return_value=bench), \
                 patch.object(sys, "argv", args), contextlib.redirect_stdout(stdout):
                self.assertEqual(scorer.main(), 0)
            e = json.loads(output.read_text(encoding="utf-8"))["tasks"]["factuality"]
        self.assertEqual(e["n_rows"], 4)
        self.assertEqual(e["n_repeat_rows"], count)
        self.assertIn(f"{count}/4", stdout.getvalue())
        if 0 < count < 4:
            self.assertIn("partial repeat coverage", e["repeat_warning"].lower())
            self.assertIn("partial repeat coverage", stdout.getvalue().lower())
        else:
            self.assertNotIn("repeat_warning", e)
            self.assertNotIn("partial repeat coverage", stdout.getvalue().lower())
        if count == 0:
            self.assertIsNone(e["delta_jss"])
            self.assertIn("No repeat arms", stdout.getvalue())
        return e

    def test_partial_counts_rows_not_arms(self):
        e = self.check_output({0: {"decision_a_repeat": "YES", "decision_b_repeat": "NO"},
                               1: {"decision_a_repeat": "NO"},
                               2: {"decision_a_repeat": None}}, 2)
        self.assertEqual(e["jss"], 0.5)
        self.assertEqual(e["jss_repeat"], 0.6667)
        self.assertEqual(e["delta_jss"], -0.1667)

    def test_malformed_repeat_is_still_supplied(self):
        self.check_output({0: {"decision_a_repeat": "invalid"}}, 1)

    def test_full_coverage(self):
        self.check_output({i: {"decision_a_repeat": "YES"} for i in range(4)}, 4)

    def test_no_repeats(self):
        self.check_output({}, 0)


if __name__ == "__main__":
    unittest.main()
