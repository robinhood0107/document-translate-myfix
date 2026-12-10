from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.close_merged_pr_issues import main as close_merged_pr_issues
from scripts.validate_pr_report_contract import closing_issue_numbers, validate_pr_body


VALID_BODY = """## Issue references
Refs #315 — workflow reporting baseline

## Measurement denominator
Count source units that were confirmed as required before processing; N/A is allowed only with a reason.

## Validation commands and results
`python -m unittest tests.test_workflow_evidence` — passed.

## Failed / unjudged / unmeasured
- failed: 0
- unjudged: 0
- unmeasured: 1

## Evidence status
status: partial — one environment did not provide the optional measurement.

## Impact
This changes the CI evidence summary and PR metadata validation.

## Rollback
Revert the reporting workflow and restore the previous required check list.

## Not run
No model-backed runs were needed for this change.
"""


class PullRequestReportContractTests(unittest.TestCase):
    def test_complete_report_contract_passes(self) -> None:
        self.assertEqual(validate_pr_body(VALID_BODY), [])

    def test_missing_issue_reference_and_count_rows_fail(self) -> None:
        body = VALID_BODY.replace("Refs #315 — workflow reporting baseline", "No issue linked")
        body = body.replace("- unjudged: 0\n", "")

        errors = validate_pr_body(body)

        self.assertTrue(any("Issue references" in error for error in errors))
        self.assertTrue(any("unjudged" in error for error in errors))

    def test_placeholder_or_missing_validation_command_fails(self) -> None:
        body = VALID_BODY.replace("`python -m unittest tests.test_workflow_evidence` — passed.", "TBD")

        errors = validate_pr_body(body)

        self.assertTrue(any("Validation section" in error for error in errors))

    def test_empty_required_section_fails(self) -> None:
        body = VALID_BODY.replace("## Rollback\nRevert the reporting workflow and restore the previous required check list.", "## Rollback\n")

        errors = validate_pr_body(body)

        self.assertTrue(any("Required section is empty: Rollback" in error for error in errors))

    def test_closing_keywords_are_taken_only_from_issue_references(self) -> None:
        body = """<!--
## Issue references
Closes #9
-->
```
## Issue references
Closes #8
```
## Summary
Closes #7
## Issue references
Refs #6
Closes #42
Closes #42
Closes #43
> Closes #5
Closes owner/other#4
## Validation commands and results
Closes #3
"""
        self.assertEqual(closing_issue_numbers(body), {42, 43})

    def test_closes_must_be_on_its_own_line(self) -> None:
        body = VALID_BODY.replace("Refs #315 — workflow reporting baseline", "Closes #315, #316")
        self.assertIn(
            "Write each Closes #N on its own line in Issue references.",
            validate_pr_body(body),
        )

    def test_merge_closes_only_open_local_issues_on_the_matching_branch_and_commit(self) -> None:
        pr = {
            "merged_at": "2026-01-02T00:00:00Z",
            "merge_commit_sha": "merge-sha",
            "base": {"ref": "develop"},
            "body": "## Issue references\nCloses #1\nCloses #2\nCloses #3\nRefs #4",
        }
        pages = [[pr, {**pr, "merged_at": None, "body": "## Issue references\nCloses #5"}], [
            {**pr, "base": {"ref": "main"}, "body": "## Issue references\nCloses #6"},
            {**pr, "merge_commit_sha": "older-sha", "body": "## Issue references\nCloses #7"},
        ]]
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "push.json"
            event_path.write_text(json.dumps({"before": "before", "after": "merge-sha"}), encoding="utf-8")
            env = {
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_REPOSITORY": "owner/repo",
                "GITHUB_REF_NAME": "develop",
            }
            with (
                mock.patch.dict("os.environ", env),
                mock.patch("subprocess.check_output", side_effect=[
                    "merge-sha\n", json.dumps(pages), '{"state":"open"}', '{"state":"closed"}',
                    '{"state":"open","pull_request":{}}',
                ]) as read,
                mock.patch("subprocess.run") as write,
                redirect_stdout(StringIO()),
            ):
                close_merged_pr_issues()

        self.assertEqual(read.call_count, 5)
        write.assert_called_once_with(
            ["gh", "api", "--silent", "-X", "PATCH", "repos/owner/repo/issues/1",
             "-f", "state=closed", "-f", "state_reason=completed"],
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
