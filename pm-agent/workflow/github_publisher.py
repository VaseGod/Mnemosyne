"""
GitHub Publisher — Pushes PRDs to a GitHub repository.

Can create issues or commit PRD files directly to the repo.
Supports dry-run mode for testing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from config import GITHUB_TOKEN, GITHUB_REPO, GITHUB_PRD_LABEL

logger = logging.getLogger(__name__)


@dataclass
class PublishResult:
    """Result of a publish operation."""
    success: bool
    url: str = ""
    message: str = ""
    dry_run: bool = False


class GitHubPublisher:
    """Publishes PRDs to GitHub as issues or file commits."""

    def __init__(
        self,
        token: str = GITHUB_TOKEN,
        repo: str = GITHUB_REPO,
        label: str = GITHUB_PRD_LABEL,
        dry_run: bool = False,
    ):
        self.token = token
        self.repo_name = repo
        self.label = label
        self.dry_run = dry_run
        self._github = None
        self._repo = None

    def _connect(self):
        """Lazy connection to GitHub."""
        if self._github is None:
            if not self.token:
                raise RuntimeError("GITHUB_TOKEN not configured")
            from github import Github
            self._github = Github(self.token)
            self._repo = self._github.get_repo(self.repo_name)

    # ------------------------------------------------------------------
    # Publish as Issue
    # ------------------------------------------------------------------

    def publish_as_issue(
        self,
        title: str,
        body: str,
        labels: Optional[list[str]] = None,
        assignees: Optional[list[str]] = None,
    ) -> PublishResult:
        """Create a GitHub issue with the PRD content."""
        issue_labels = labels or [self.label]

        if self.dry_run:
            logger.info("[DRY RUN] Would create issue: %s", title)
            return PublishResult(
                success=True,
                url="https://github.com/dry-run/issue/1",
                message=f"DRY RUN: Would create issue '{title}' with labels {issue_labels}",
                dry_run=True,
            )

        try:
            self._connect()
            issue = self._repo.create_issue(
                title=title,
                body=body,
                labels=issue_labels,
                assignees=assignees or [],
            )
            logger.info("Created GitHub issue: %s", issue.html_url)
            return PublishResult(
                success=True,
                url=issue.html_url,
                message=f"Created issue #{issue.number}",
            )
        except Exception as exc:
            logger.error("GitHub publish failed: %s", exc)
            return PublishResult(
                success=False,
                message=f"Failed: {exc}",
            )

    # ------------------------------------------------------------------
    # Publish as file commit
    # ------------------------------------------------------------------

    def publish_as_file(
        self,
        file_path: str,
        content: str,
        commit_message: str = "Add PRD",
        branch: str = "main",
    ) -> PublishResult:
        """Commit a PRD file directly to the repository."""
        if self.dry_run:
            logger.info("[DRY RUN] Would commit file: %s", file_path)
            return PublishResult(
                success=True,
                url="https://github.com/dry-run/blob/main/" + file_path,
                message=f"DRY RUN: Would commit '{file_path}' to {branch}",
                dry_run=True,
            )

        try:
            self._connect()
            # Check if file already exists
            try:
                existing = self._repo.get_contents(file_path, ref=branch)
                self._repo.update_file(
                    path=file_path,
                    message=commit_message,
                    content=content,
                    sha=existing.sha,
                    branch=branch,
                )
            except Exception:
                self._repo.create_file(
                    path=file_path,
                    message=commit_message,
                    content=content,
                    branch=branch,
                )

            url = f"https://github.com/{self.repo_name}/blob/{branch}/{file_path}"
            logger.info("Committed PRD to: %s", url)
            return PublishResult(success=True, url=url, message=f"Committed to {file_path}")

        except Exception as exc:
            logger.error("GitHub file commit failed: %s", exc)
            return PublishResult(success=False, message=f"Failed: {exc}")
