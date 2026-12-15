"""Reconcile a private ordered roster with one or more app run reports.

Run python scripts/audit_batch_outputs.py --roster roster.json --candidate-sha SHA
followed by report JSON paths in series order. Paths inside JSON are absolute
or relative to the invocation directory. Use a dedicated output folder per
batch if supplying output_dirs (nonrecursive inventory of image files).

Roster example (boxes use half-open source pixel coordinates):
{"pages": [{"image_path": "in/a.png", "output_path": "out/a.png",
            "required_unit_ids": ["u1"], "dialogue_boxes": [[0,0,20,20]],
            "protected_boxes": [[20,0,30,10]]}], "output_dirs": ["out"]}

Before resuming, pin completed_sha256 on each completed roster row from the
previous audit's output_sha256. Optionally pin source_sha256 on any row.
Provide the complete ordered report set, including retained pages. Set
preserve_original=true only for independently confirmed no-edit pages.
Translated meaning and D2 always require review. Exit 0 requires passed storage
and quality, 1 indicates failure, 2 indicates unresolved evidence. Comparisons
are original left, output right, at 1:1.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from PIL import Image, ImageChops

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.utils.run_report import RUN_REPORT_SCHEMA_VERSION
from scripts.inpaint_eval_contract import GIT_SHA_RE, SHA256_RE, sha256_file
from scripts.validation_artifact_harness import select_managed_output_directory


def _path(value):
    if isinstance(value, str) and value.strip():
        return Path(value).resolve()
    return None


def _load(path, role, page, issue):
    if path is None or not path.is_file():
        issue("storage", role + "_missing")
        return None
    try:
        page[role + "_sha256"] = sha256_file(path)
        with Image.open(path) as image:
            image.load()
            page[role + "_size"] = list(image.size)
            return image.convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        issue("storage", role + "_decode")
        return None


def _compare(expected, source, output, page, directory, issue):
    if source.size != output.size:
        issue("storage", "dimension_mismatch")
        return
    width, height = source.size
    delta = ImageChops.difference(source, output)
    identical = delta.getbbox(alpha_only=False) is None
    page["identical_pixels"] = identical
    if expected.get("preserve_original") is True:
        if not identical:
            issue("quality", "protected_page_changed")
    elif identical:
        issue("quality", "possible_source_copy", "unassessed")
    for key, changed, code in (
        ("protected_boxes", True, "protected_region_changed"),
        ("dialogue_boxes", False, "dialogue_unchanged"),
    ):
        for index, box in enumerate(expected.get(key, [])):
            if not (isinstance(box, list) and len(box) == 4
                    and all(type(n) is int for n in box)
                    and 0 <= box[0] < box[2] <= width
                    and 0 <= box[1] < box[3] <= height):
                raise ValueError("invalid roster box")
            if bool(delta.crop(box).getbbox(alpha_only=False)) == changed:
                issue("quality", code, "failed" if changed else "unassessed", box=index)
    pair = Image.new("RGBA", (width * 2, height))
    pair.paste(source, (0, 0))
    pair.paste(output, (width, 0))
    name = f"{page['page']:06d}.png"
    with (directory / name).open("xb") as stream:
        pair.save(stream, format="PNG")
    page["comparison"] = name


def _quality(expected, row, units, fallback, issue):
    if row.get("failed_stage") or row.get("quality_status") == "failed":
        issue("quality", "page_failed")
    elif row.get("quality_status") != "completed":
        issue("quality", "page_unresolved", "unassessed")
    if fallback:
        code = "source_fallback" if fallback in ("source", "source-reloaded") else "fallback"
        issue("quality", code, "failed" if expected.get("required_unit_ids") else "unassessed")
    required = set(expected.get("required_unit_ids", []))
    translated = set()
    unresolved = set()
    for unit in units:
        status = unit.get("status")
        if status == "failed":
            issue("quality", "unit_failed")
        elif status == "translated":
            if unit.get("output_relation_status") == "observed" and unit.get("output_unit_ids"):
                translated.add(unit.get("source_unit_id"))
            else:
                unresolved.add(unit.get("source_unit_id"))
                issue("quality", "translation_unlinked", "unassessed")
        elif status not in ("preserved", "intentionally_skipped"):
            unresolved.add(unit.get("source_unit_id"))
            issue("quality", "unit_unresolved", "unassessed")
    missing = required - translated - unresolved
    if missing:
        observed = row.get("source_unit_mapping_status") == "observed"
        issue("quality", "required_dialogue_missing" if observed else "dialogue_unverified",
              "failed" if observed else "unassessed", count=len(missing))
    if expected.get("preserve_original") is not True or translated:
        issue("quality", "semantic_review", "unassessed")


def _report_rows(reports, issue):
    for report in reports:
        if report.get("schema_version") != RUN_REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported app report")
        rows = report["pages"]
        summary = report["output"]
        mappings = report["quality"]["output_mapping"]
        if (report.get("page_count") != len(rows) or len(mappings) != len(rows)
                or summary.get("input_count") != len(rows)
                or summary.get("output_count") not in (None, len(rows))
                or summary.get("missing") or summary.get("missing_source_unit_indices")):
            issue("storage", "report_counts")
        fallback = {f.get("source_unit_index"): f.get("kind")
                    for f in summary.get("fallbacks") or []}
        units = defaultdict(list)
        for unit in report["source_unit_mapping"].get("entries") or []:
            units[_path(unit.get("source_image_path"))].append(unit)
        for index, row in enumerate(rows):
            mapping = mappings[index] if index < len(mappings) else {}
            yield index, row, mapping, units[_path(row.get("image_path"))], fallback.get(index)


def audit(roster: dict, reports: list[dict], candidate_sha: str, root: Path,
          *, run_id: str | None = None) -> dict:
    """Write a fresh private bundle. Never modify a roster, output or prior audit."""
    if not GIT_SHA_RE.fullmatch(candidate_sha):
        raise ValueError("full candidate SHA required")
    expected_rows = roster["pages"]
    if not expected_rows:
        raise ValueError("empty roster")
    if run_id is None:
        run_id = uuid4().hex
    if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("expected a lowercase 32-digit hexadecimal run ID")
    directory = root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    issues = []
    pages = []

    def issue(area, code, status="failed", **details):
        issues.append(dict(area=area, code=code, status=status, **details))

    rows = list(_report_rows(reports, issue))
    if len(rows) != len(expected_rows):
        issue("storage", "page_count", expected=len(expected_rows), actual=len(rows))
    sources = {_path(e.get("image_path")) for e in expected_rows}
    outputs = {_path(e.get("output_path")) for e in expected_rows}
    if None in sources or None in outputs:
        raise ValueError("roster paths required")
    if len(sources) != len(expected_rows) or len(outputs) != len(expected_rows):
        issue("storage", "duplicate_roster_path")
    source_files = set()
    for source in sources:
        if source.is_file():
            stat = source.stat()
            source_files.add((stat.st_dev, stat.st_ino))
    for folder in roster.get("output_dirs", []):
        inventory = {p.resolve() for p in Path(folder).iterdir()
                     if p.is_file() and p.suffix.lower() in Image.registered_extensions()}
        if inventory - outputs:
            issue("storage", "unexpected_output", count=len(inventory - outputs))

    seen_sources, seen_outputs, seen_files = set(), set(), set()
    for number, expected in enumerate(expected_rows, 1):
        page = {"page": number}
        pages.append(page)
        start = len(issues)

        def record(area, code, status="failed", **details):
            issue(area, code, status, page=number, **details)

        source = _path(expected["image_path"])
        output = _path(expected["output_path"])
        page.update(image_path=str(source), output_path=str(output))
        if number > len(rows):
            record("storage", "missing_report_page")
        else:
            idx, row, mapping, units, fallback = rows[number - 1]
            actual_source = _path(row.get("image_path"))
            actual_output = _path(row.get("output_path"))
            if actual_source in seen_sources or actual_output in seen_outputs:
                record("storage", "duplicate_report_path")
            seen_sources.add(actual_source)
            seen_outputs.add(actual_output)
            if actual_source != source or row.get("source_unit_index") != idx:
                record("storage", "page_order")
            if actual_output != output or row.get("output_status") != "measured":
                record("storage", "output_mapping")
            if (mapping.get("source_unit_index") != idx
                    or _path(mapping.get("output_path")) != actual_output
                    or mapping.get("output_status") != row.get("output_status")
                    or mapping.get("status") != row.get("quality_status")
                    or mapping.get("fallback_kind") != (row.get("fallback_kind") or None)):
                record("storage", "inconsistent_report")
            if source == actual_source:
                _quality(expected, row, units, row.get("fallback_kind") or fallback, record)
        if output.is_file():
            stat = output.stat()
            identity = stat.st_dev, stat.st_ino
            if output in sources or identity in source_files:
                record("storage", "source_output_alias")
            if identity in seen_files:
                record("storage", "duplicate_output_file")
            seen_files.add(identity)
        before = _load(source, "source", page, record)
        after = _load(output, "output", page, record)
        for pin, field in (("source_sha256", "source_sha256"), ("completed_sha256", "output_sha256")):
            if pin in expected:
                digest = expected[pin]
                if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                    raise ValueError("invalid SHA-256 pin")
                page[pin + "_expected"] = digest
                if page.get(field) != digest:
                    record("storage", pin + "_mismatch")
        if before is not None and after is not None:
            _compare(expected, before, after, page, directory, record)
        findings = issues[start:]
        page["storage"] = "failed" if any(i["area"] == "storage" for i in findings) else "passed"
        if any(i["area"] == "quality" and i["status"] == "failed" for i in findings):
            page["quality"] = "failed"
        else:
            page["quality"] = "unassessed" if findings else "passed"

    result = {
        "schema_version": 1, "candidate_sha": candidate_sha, "run_id": run_id,
        "report_ids": [report.get("run_id") for report in reports],
        "storage": "failed" if any(i["area"] == "storage" for i in issues) else "passed",
        "quality": "failed" if any(p["quality"] == "failed" for p in pages)
                   else "unassessed" if issues else "passed",
        "d2": "unassessed", "issues": issues, "pages": pages,
    }
    with (directory / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    root, owner = select_managed_output_directory(family="batch-output-audit", category="70-project-output")
    try:
        roster = json.loads(args.roster.read_text(encoding="utf-8-sig"))
        reports = [json.loads(path.read_text(encoding="utf-8-sig")) for path in args.reports]
        result = audit(roster, reports, args.candidate_sha, root)
    except BaseException as exc:
        if owner:
            owner.fail(exc)
        raise
    statuses = {result["storage"], result["quality"]}
    exit_code = 1 if "failed" in statuses else 2 if "unassessed" in statuses else 0
    if owner:
        if exit_code:
            owner.fail("batch audit failed" if exit_code == 1 else "batch audit unassessed",
                       metadata={"exit_code": exit_code})
        else:
            owner.complete()
    print(json.dumps({key: result[key] for key in ("run_id", "storage", "quality", "d2")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
