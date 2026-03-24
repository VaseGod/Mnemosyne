"""
Jira Publisher — Creates stories/epics on a Jira board from PRDs.

Maps PRD sections to Jira fields. Supports dry-run mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from config import JIRA_SERVER, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY

logger = logging.getLogger(__name__)


@dataclass
class JiraPublishResult:
    """Result of a Jira publish operation."""
    success: bool
    issue_key: str = ""
    url: str = ""
    message: str = ""
    dry_run: bool = False


# Priority mapping: PRD P0-P4 → Jira priority names
PRIORITY_MAP = {
    "P0": "Highest",
    "P1": "High",
    "P2": "Medium",
    "P3": "Low",
    "P4": "Lowest",
}


class JiraPublisher:
    """Publishes PRDs to Jira as Stories or Epics."""

    def __init__(
        self,
        server: str = JIRA_SERVER,
        email: str = JIRA_EMAIL,
        api_token: str = JIRA_API_TOKEN,
        project_key: str = JIRA_PROJECT_KEY,
        dry_run: bool = False,
    ):
        self.server = server
        self.email = email
        self.api_token = api_token
        self.project_key = project_key
        self.dry_run = dry_run
        self._jira = None

    def _connect(self):
        """Lazy connection to Jira."""
        if self._jira is None:
            if not all([self.server, self.email, self.api_token]):
                raise RuntimeError(
                    "JIRA_SERVER, JIRA_EMAIL, and JIRA_API_TOKEN must be set"
                )
            from jira import JIRA
            self._jira = JIRA(
                server=self.server,
                basic_auth=(self.email, self.api_token),
            )

    def publish_story(
        self,
        title: str,
        description: str,
        priority: str = "P2",
        labels: Optional[list[str]] = None,
        acceptance_criteria: Optional[list[str]] = None,
    ) -> JiraPublishResult:
        """Create a Jira Story from PRD content."""
        jira_priority = PRIORITY_MAP.get(priority, "Medium")

        # Build description with acceptance criteria
        full_description = description
        if acceptance_criteria:
            full_description += "\n\n## Acceptance Criteria\n"
            for crit in acceptance_criteria:
                full_description += f"* {crit}\n"

        if self.dry_run:
            logger.info("[DRY RUN] Would create Jira story: %s", title)
            return JiraPublishResult(
                success=True,
                issue_key=f"{self.project_key}-DRY",
                url=f"{self.server}/browse/{self.project_key}-DRY",
                message=f"DRY RUN: Would create story '{title}' (priority: {jira_priority})",
                dry_run=True,
            )

        try:
            self._connect()
            issue_dict = {
                "project": {"key": self.project_key},
                "summary": title,
                "description": full_description,
                "issuetype": {"name": "Story"},
                "priority": {"name": jira_priority},
            }
            if labels:
                issue_dict["labels"] = labels

            issue = self._jira.create_issue(fields=issue_dict)
            url = f"{self.server}/browse/{issue.key}"
            logger.info("Created Jira story: %s", url)
            return JiraPublishResult(
                success=True,
                issue_key=issue.key,
                url=url,
                message=f"Created story {issue.key}",
            )
        except Exception as exc:
            logger.error("Jira publish failed: %s", exc)
            return JiraPublishResult(
                success=False,
                message=f"Failed: {exc}",
            )

    def publish_epic(
        self,
        title: str,
        description: str,
        stories: Optional[list[dict]] = None,
    ) -> JiraPublishResult:
        """Create a Jira Epic, optionally with child stories."""
        if self.dry_run:
            logger.info("[DRY RUN] Would create Jira epic: %s", title)
            return JiraPublishResult(
                success=True,
                issue_key=f"{self.project_key}-DRY",
                url=f"{self.server}/browse/{self.project_key}-DRY",
                message=f"DRY RUN: Would create epic '{title}' with {len(stories or [])} stories",
                dry_run=True,
            )

        try:
            self._connect()
            issue_dict = {
                "project": {"key": self.project_key},
                "summary": title,
                "description": description,
                "issuetype": {"name": "Epic"},
            }
            epic = self._jira.create_issue(fields=issue_dict)
            url = f"{self.server}/browse/{epic.key}"
            logger.info("Created Jira epic: %s", url)

            # Create child stories if provided
            if stories:
                for story in stories:
                    story_dict = {
                        "project": {"key": self.project_key},
                        "summary": story.get("title", "Untitled"),
                        "description": story.get("description", ""),
                        "issuetype": {"name": "Story"},
                        "parent": {"key": epic.key},
                    }
                    self._jira.create_issue(fields=story_dict)

            return JiraPublishResult(
                success=True,
                issue_key=epic.key,
                url=url,
                message=f"Created epic {epic.key} with {len(stories or [])} stories",
            )
        except Exception as exc:
            logger.error("Jira epic creation failed: %s", exc)
            return JiraPublishResult(success=False, message=f"Failed: {exc}")
