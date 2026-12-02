"""Synthetic fixtures only. These are workflow checks, not evaluation labels."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from annotation_handoff import DECISION, INTAKE, SHEET, SPLIT, write
from benchmark_encoder import fingerprint

SCRIPT = Path(__file__).with_name("annotation_handoff.py")


class HandoffTest(unittest.TestCase):
    def test_blind_review_freeze_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intake = root / "intake.csv"
            rows = [
                dict(zip(INTAKE, ["fixture-01", "g1", "Hindi", "लेबल परीक्षण एक", "synthetic fixture", "test"])),
                dict(zip(INTAKE, ["fixture-02", "g2", "Bengali", "লেবেল পরীক্ষা দুই", "synthetic fixture", "test"])),
                dict(zip(INTAKE, ["fixture-03", "g3", "Hindi", "लेबल परीक्षण तीन", "synthetic fixture", "test"])),
                dict(zip(INTAKE, ["fixture-04", "g4", "Bengali", "লেবেল পরীক্ষা চার", "synthetic fixture", "test"])),
            ]
            write(intake, INTAKE, rows)
            sheets = root / "sheets"
            def run(*args):
                return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
            created = run("review-sheets", intake, "--out", sheets)
            self.assertEqual(created.returncode, 0, created.stderr)
            self.assertEqual((sheets / "reviewer_1.csv").read_bytes(), (sheets / "reviewer_2.csv").read_bytes())
            for i, labels in enumerate((("FAVOR", "AGAINST", "NONE", "AGAINST"), ("FAVOR", "NONE", "", "NONE")), 1):
                sheet = sheets / f"reviewer_{i}.csv"
                sheet.unlink()
                write(sheet, SHEET, (
                    {**{key: row[key] for key in SHEET[:-1]}, "label": value}
                    for row, value in zip(rows, labels, strict=True)
                ))
            training = root / "leakage_controlled_train.csv"
            header = ["ID", "Source_Tweet", "Translated_Tweet"]
            write(training, header, [dict(zip(header, ["known", "fixture English", "ज्ञात परीक्षण"]))])
            write(root / "train.csv", ["ID", "Tweet"], [])
            write(root / "validation_source.csv", ["ID", "Tweet"], [])
            write(root / "english_final_adjudicated.csv", ["comment_id", "text"], [])
            write(root / "hindi_translated.csv", header, [])
            splits = root / "splits.csv"
            write(splits, SPLIT, [
                {"source_group": row["source_group"], "split": "development" if i == 3 else "evaluation"}
                for i, row in enumerate(rows)
            ])
            decisions = root / "decisions.csv"
            write(decisions, DECISION, [{"id": "fixture-02", "adjudicated": "AGAINST", "rationale": "synthetic fixture"}])
            common = ["--reviewer-1", sheets / "reviewer_1.csv", "--reviewer-2", sheets / "reviewer_2.csv",
                      "--splits", splits, "--training", training, "--decisions", decisions]
            out = root / "frozen"
            result = run("freeze", intake, *common, "--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertTrue(manifest["pilot"])
            self.assertEqual(manifest["evaluation_groups"], 2)
            self.assertEqual(manifest["frozen_sha256"], fingerprint(out / "frozen.csv"))
            with (out / "unresolved.csv").open(newline="") as file:
                self.assertEqual({row["id"] for row in csv.DictReader(file)}, {"fixture-03", "fixture-04"})
            splits.unlink()
            write(splits, SPLIT, [{"source_group": "g1", "split": "evaluation"},
                                  {"source_group": "g1", "split": "development"}])
            overlap = run("freeze", intake, *common, "--out", root / "bad")
            self.assertNotEqual(overlap.returncode, 0)
            self.assertIn("exactly one valid split", overlap.stderr)
            splits.unlink()
            write(splits, SPLIT, [
                {"source_group": row["source_group"], "split": "development" if i == 3 else "evaluation"}
                for i, row in enumerate(rows)
            ])
            rows[3]["text"] = "  " + rows[0]["text"] + " "
            duplicative = root / "duplicate.csv"
            write(duplicative, INTAKE, rows)
            overlap = run("freeze", duplicative, *common, "--out", root / "bad-text")
            self.assertNotEqual(overlap.returncode, 0)
            self.assertIn("crosses development and evaluation", overlap.stderr)


if __name__ == "__main__":
    unittest.main()
