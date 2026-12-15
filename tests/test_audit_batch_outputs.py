from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from modules.utils.run_report import build_run_report
from scripts import audit_batch_outputs as tool
from scripts import validation_artifact_harness as harness


SHA = "a" * 40


class BatchAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.expected = []
        self.rows = []
        for i in range(2):
            source = self.root / f"{i}.png"
            output = self.out / source.name
            image = Image.new("RGB", (6, 4), (10 + i, 20, 30))
            image.save(source)
            if i == 0:
                image.putpixel((1, 2), (255, 0, 0))
            image.save(output)
            paths = dict(image_path=str(source), output_path=str(output))
            self.expected.append(dict(paths, preserve_original=i == 1))
            self.rows.append(dict(
                paths, image_name=source.name, source_unit_index=i, output_status="measured",
                quality_status="completed", source_unit_mapping_status="observed",
                source_units=[], fallback_kind=None,
            ))
        self.expected[0].update(required_unit_ids=["speech"], dialogue_boxes=[[1, 2, 2, 3]],
                                protected_boxes=[[3, 0, 6, 4]])
        self.rows[0]["source_units"] = [
            dict(source_unit_id="speech", status="translated", output_unit_ids=["a", "b"]),
            dict(source_unit_id="sign", status="preserved"),
        ]
        self.roster = dict(pages=self.expected, output_dirs=[str(self.out)])
        self.output = Path(self.expected[0]["output_path"])

    def report(self, rows=None):
        rows = self.rows if rows is None else rows
        return build_run_report(
            telemetry=None, total_wall_sec=1, page_outcomes=rows,
            processing_status="completed", terminal_status="completed", report_status="completed",
            output_summary=dict(input_count=len(rows), output_count=len(rows), fallbacks=[], missing=[]),
        )

    def check(self, *reports):
        result = tool.audit(self.roster, list(reports) or [self.report()], SHA, self.root)
        self.codes = {item["code"] for item in result["issues"]}
        return result

    def test_ordered_pairs_keep_pixels_and_do_not_approve_meaning(self):
        result = self.check()
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["candidate_sha"], SHA)
        self.assertEqual(result["storage"], "passed")
        self.assertEqual(result["quality"], "unassessed")
        self.assertEqual(result["d2"], "unassessed")
        self.assertEqual(self.codes, {"semantic_review"})
        self.assertEqual(result["pages"][1]["quality"], "passed")
        folder = self.root / result["run_id"]
        self.assertEqual(json.loads((folder / "audit.json").read_text()), result)
        with Image.open(folder / result["pages"][0]["comparison"]) as pair:
            self.assertEqual(pair.size, (12, 4))
            self.assertEqual(pair.getpixel((1, 2)), (10, 20, 30, 255))
            self.assertEqual(pair.getpixel((7, 2)), (255, 0, 0, 255))

    def test_completed_summary_can_hide_swapped_and_duplicate_paths(self):
        self.rows.reverse()
        self.rows[1]["output_path"] = self.rows[0]["output_path"]
        report = self.report()
        self.assertEqual(report["quality"]["status"], "completed")
        self.assertEqual(self.check(report)["storage"], "failed")
        self.assertTrue({"duplicate_report_path", "page_order", "output_mapping"} <= self.codes)

    def test_external_id_is_separate_and_directory_is_exclusive(self):
        report = self.report()
        report["run_id"] = "batch-123"
        root = self.root / "job" / "audits"
        run_id = "01ab" * 8
        result = tool.audit(self.roster, [report], SHA, root, run_id=run_id)
        self.assertEqual(result["run_id"], run_id)
        self.assertEqual(result["report_ids"], ["batch-123"])
        path = root / run_id / "audit.json"
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            tool.audit(self.roster, [report], SHA, root, run_id=run_id)
        self.assertEqual(path.read_bytes(), original)
        (root / ("b" * 32)).mkdir()
        with self.assertRaises(FileExistsError):
            tool.audit(self.roster, [report], SHA, root, run_id="b" * 32)

    def test_invalid_external_id_cannot_escape_or_create_directories(self):
        root = self.root / "audits"
        for invalid in ("", "../escape", "..\\escape", "a" * 31, "a" * 33,
                        "G" * 32, "A" * 32, 1, str(self.root / "other")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                tool.audit(self.roster, [self.report()], SHA, root, run_id=invalid)
        self.assertFalse(root.exists())

    def test_series_resets_indexes_and_checks_secondary_mapping(self):
        first = self.report(self.rows[:1])
        second = self.report([dict(self.rows[1], source_unit_index=0)])
        self.assertEqual(self.check(first, second)["storage"], "passed")
        second["quality"]["output_mapping"][0]["output_path"] = str(self.output)
        self.assertEqual(self.check(first, second)["storage"], "failed")
        self.assertIn("inconsistent_report", self.codes)

    def test_missing_row_file_and_extra_inventory(self):
        self.output.rename(self.out / "extra.png")
        self.assertEqual(self.check(self.report(self.rows[:1]))["storage"], "failed")
        self.assertTrue({"missing_report_page", "output_missing", "unexpected_output"} <= self.codes)

    def test_truncated_and_wrong_size_files(self):
        self.output.write_bytes(self.output.read_bytes()[:41])
        self.assertEqual(self.check()["storage"], "failed")
        self.assertIn("output_decode", self.codes)
        Image.new("RGB", (4, 6)).save(self.output)
        self.assertEqual(self.check()["storage"], "failed")
        self.assertIn("dimension_mismatch", self.codes)

    def test_resume_preserves_baseline_and_detects_reencoding(self):
        initial = self.check()
        prior = self.root / initial["run_id"] / "audit.json"
        original = prior.read_bytes()
        page = initial["pages"][0]
        self.expected[0].update(completed_sha256=page["output_sha256"], source_sha256=page["source_sha256"])
        self.assertEqual(self.check()["storage"], "passed")
        with Image.open(self.output) as image:
            pixels = image.copy()
        pixels.save(self.output, compress_level=0)
        current = self.output.read_bytes()
        result = self.check()
        self.assertEqual(result["storage"], "failed")
        self.assertIn("completed_sha256_mismatch", self.codes)
        self.assertNotEqual(initial["run_id"], result["run_id"])
        self.assertEqual(prior.read_bytes(), original)
        self.assertEqual(self.output.read_bytes(), current)
        self.assertEqual(result["pages"][0]["completed_sha256_expected"], page["output_sha256"])

    def test_source_alias_cannot_be_accepted_as_preservation(self):
        self.expected[1]["output_path"] = self.rows[1]["output_path"] = self.rows[1]["image_path"]
        self.assertEqual(self.check()["storage"], "failed")
        self.assertIn("source_output_alias", self.codes)

    def test_distinct_paths_to_the_same_source_are_not_separate_outputs(self):
        output = Path(self.expected[1]["output_path"])
        output.unlink()
        output.hardlink_to(self.expected[1]["image_path"])
        self.assertEqual(self.check()["storage"], "failed")
        self.assertIn("source_output_alias", self.codes)

    def test_missing_relation_is_unassessed(self):
        self.rows[0]["source_units"][0]["output_unit_ids"] = []
        self.assertEqual(self.check()["quality"], "unassessed")
        self.assertIn("translation_unlinked", self.codes)
        self.assertNotIn("required_dialogue_missing", self.codes)

    def test_missing_dialogue_and_unobserved_roster_are_distinct(self):
        self.rows[0]["source_units"] = []
        result = self.check()
        self.assertEqual(result["storage"], "passed")
        self.assertEqual(result["quality"], "failed")
        self.assertIn("required_dialogue_missing", self.codes)
        self.rows[0]["source_unit_mapping_status"] = "unavailable"
        self.assertEqual(self.check()["quality"], "unassessed")
        self.assertIn("dialogue_unverified", self.codes)

    def test_protection_and_unchanged_dialogue_are_independent(self):
        with Image.open(self.expected[0]["image_path"]) as image:
            image.putpixel((5, 1), (0, 0, 0))
            image.save(self.output)
        result = self.check()
        self.assertEqual(result["storage"], "passed")
        self.assertEqual(result["quality"], "failed")
        self.assertTrue({"protected_region_changed", "dialogue_unchanged"} <= self.codes)

    def test_reported_fallback_and_undocumented_copy(self):
        self.output.write_bytes(Path(self.expected[0]["image_path"]).read_bytes())
        self.assertEqual(self.check()["quality"], "unassessed")
        self.assertTrue({"possible_source_copy", "dialogue_unchanged"} <= self.codes)
        report = self.report()
        report["output"]["fallbacks"] = [dict(kind="source-reloaded", source_unit_index=0)]
        result = self.check(report)
        self.assertIn("source_fallback", self.codes)
        self.assertEqual(result["quality"], "failed")
        self.assertEqual(result["storage"], "passed")

    def test_cli_uses_managed_private_bundle(self):
        archive = self.root / "banchmark_result_log"
        roster = self.root / "roster.json"
        report = self.root / "report.json"
        roster.write_text(json.dumps(self.roster), encoding="utf-8")
        report.write_text(json.dumps(self.report()), encoding="utf-8")
        args = ["audit", "--roster", str(roster), "--candidate-sha", SHA, str(report)]
        with (patch.object(harness, "default_archive_root", return_value=archive),
              patch.object(harness, "_is_ignored_by_git", return_value=True),
              patch.dict("os.environ", {"CT_VALIDATION_OUTPUT_DIR": ""}),
              patch("sys.argv", args), patch("builtins.print")):
            self.assertEqual(tool.main(), 2)
            self.output.write_bytes(b"broken")
            self.assertEqual(tool.main(), 1)
            bundles = list(archive.glob("managed-runs/70-project-output/batch-output-audit/*"))
            self.assertEqual(len(bundles), 2)
            for bundle in bundles:
                self.assertEqual(harness.verify_run(bundle), [])
                self.assertEqual(len(list(bundle.rglob("audit.json"))), 1)


if __name__ == "__main__":
    unittest.main()
