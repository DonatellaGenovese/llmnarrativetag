"""Offline checks for the staged human sample and Google Sheets round trip."""
import csv
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluation import ratings
from evaluation.annotation_plan import compact, read_plan
from evaluation.import_human_ratings import import_ratings
from narrative import make_annotation_set


class HumanRatingsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.initial = self.root / "initial"
        self.path = self.root / "Responses.csv"
        meta = {f"{m}-{j}": dict(model=m, jet_id=j, text=f'Jet τ₃₂, "quoted"\n{j}',
                                 decision="qcd", regime="full")
                for m in ("alpha", "beta", "gamma") for j in range(24)}
        args = ["make_annotation_set", "--block", "demo", "--out", str(self.root),
                "--per-model", "20", "--initial-jets", "10", "--annotators", "3"]
        with patch.object(make_annotation_set, "prepare_runs", return_value=(meta, "cohort")), \
                patch("sys.argv", args), redirect_stdout(io.StringIO()):
            make_annotation_set.main()
        _, self.count, self.orders, digest = read_plan(self.root)
        self.hash = ratings.text_digest(compact(["study", "test-v3", digest]))

    def save(self, rows):
        with self.path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def responses(self, count):
        return [dict(study_id="test-v3", dataset_hash=self.hash, rubric_version="judge-v3",
                     annotator_id=f"A00{i}", narrative_id=nid, order_index=str(pos),
                     **{d + "_score": "2" for d in ratings.DIMENSIONS})
                for i, order in enumerate(self.orders[:2], 1)
                for pos, nid in enumerate(order[:count], 1)]

    def test_staged_orders(self):
        key = ratings.read_key(self.root)
        first = ratings.read_key(self.initial)
        self.assertEqual(self.count, 30)
        self.assertEqual(len(key), 60)
        for order in self.orders:
            self.assertEqual(set(order[:30]), set(first))
            jets = [key[nid]["jet_id"] for nid in order]
            self.assertTrue(set(jets[:30]).isdisjoint(jets[30:]))
            self.assertTrue(all(a != b for a, b in zip(jets, jets[1:])))
            for start in (0, 30):
                phase_jets = set(jets[start:start + 30])
                self.assertEqual(len(phase_jets), 10)
                for i in range(start, start + 30, 10):
                    block = order[i:i + 10]
                    self.assertEqual({key[nid]["jet_id"] for nid in block}, phase_jets)
                    counts = Counter(key[nid]["model"] for nid in block)
                    self.assertEqual(sorted(counts.values()), [3, 3, 4])

    def test_initial_and_full_keep_separate_results(self):
        self.save(self.responses(30)[::-1])
        self.assertEqual(import_ratings(self.initial, self.path, "test-v3"), (2, 30))
        with self.assertRaisesRegex(ValueError, "expected 60"):
            import_ratings(self.root, self.path, "test-v3")
        with self.assertRaisesRegex(ValueError, "already contains"):
            import_ratings(self.initial, self.path, "test-v3")
        self.save(self.responses(60))
        self.assertEqual(import_ratings(self.root, self.path, "test-v3"), (2, 60))
        for folder in (self.initial, self.root):
            table = ratings.read_table(folder / "results/annotator_A001.csv")
            self.assertEqual(set(table), set(ratings.read_key(folder)))
            self.assertTrue(all(r["Physical-Soundness"] == "2" for r in table.values()))

    def test_reject_invalid_ratings_before_export(self):
        rows = self.responses(30)
        for change in [dict(order_index="2"), dict(narrative_id="unknown"),
                       dict(linguistic_realization_score="4"), dict(study_id="other"),
                       dict(dataset_hash="wrong"), dict(rubric_version="judge-v2")]:
            with self.subTest(change=change):
                self.save([dict(rows[0], **change), *rows[1:]])
                with self.assertRaises(ValueError):
                    import_ratings(self.initial, self.path, "test-v3")
        self.save(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            import_ratings(self.initial, self.path, "test-v3")
        self.save(rows[:-1])
        with self.assertRaisesRegex(ValueError, "expected 30"):
            import_ratings(self.initial, self.path, "test-v3")
        self.assertFalse((self.initial / "results").exists())
        self.assertEqual(import_ratings(self.initial, self.path, "test-v3", ["A001"]), (1, 30))

    @unittest.skipUnless(shutil.which("node"), "optional Apps Script test requires Node.js")
    def test_apps_script_round_trip(self):
        data = {}
        for name in ("Narratives", "Orders"):
            with (self.root / "app" / f"{name}.csv").open(newline="") as fh:
                data[name] = list(csv.DictReader(fh))
        result = subprocess.run(["node", "tests/google_app.cjs"], cwd=Path(__file__).resolve().parents[1],
                                input=json.dumps(data), text=True, stdout=subprocess.PIPE, check=True)
        self.save(json.loads(result.stdout))
        self.assertEqual(import_ratings(self.root, self.path, "test-v3"), (2, 60))
