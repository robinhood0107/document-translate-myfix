#!/usr/bin/env python3
"""보호 브랜치에 병합된 PR의 해결 이슈를 닫는다."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from scripts.validate_pr_report_contract import closing_issue_numbers


def merged_pr_issues(pull_requests: list[dict], branch: str, commit: str) -> set[int]:
    numbers: set[int] = set()
    for pr in pull_requests:
        if pr["merged_at"] and pr["merge_commit_sha"] == commit and pr["base"]["ref"] == branch:
            numbers.update(closing_issue_numbers(pr.get("body") or ""))
    return numbers


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    repository = os.environ["GITHUB_REPOSITORY"]
    branch = os.environ["GITHUB_REF_NAME"]
    commits = subprocess.check_output(
        ["git", "rev-list", "--first-parent", f"{event['before']}..{event['after']}"],
        encoding="utf-8",
    ).splitlines()
    for commit in commits:
        pages = json.loads(subprocess.check_output(
            ["gh", "api", "--paginate", "--slurp", f"repos/{repository}/commits/{commit}/pulls"],
            encoding="utf-8",
        ))
        issues = merged_pr_issues([pr for page in pages for pr in page], branch, commit)
        for number in sorted(issues):
            endpoint = f"repos/{repository}/issues/{number}"
            issue = json.loads(subprocess.check_output(["gh", "api", endpoint], encoding="utf-8"))
            if issue["state"] == "open" and "pull_request" not in issue:
                subprocess.run(
                    ["gh", "api", "--silent", "-X", "PATCH", endpoint,
                     "-f", "state=closed", "-f", "state_reason=completed"],
                    check=True,
                )
                print(f"Closed issue #{number} after merge {commit}.")


if __name__ == "__main__":
    main()
