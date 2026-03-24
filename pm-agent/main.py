"""
PM Agent — Main entry point.

Usage:
    # Interactive mode (CLI)
    python main.py

    # Process a single feedback string
    python main.py --feedback "Users want dark mode support"

    # Start Slack listener
    python main.py --slack

    # Dry-run (no external API calls)
    python main.py --feedback "..." --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pm-agent")


def build_agent():
    """Initialise and return the PMAgent."""
    from orchestration.agent import PMAgent
    return PMAgent()


def run_cli(agent, dry_run: bool = False):
    """Interactive CLI loop."""
    from workflow.prd_generator import PRDGenerator
    from workflow.github_publisher import GitHubPublisher
    from workflow.jira_publisher import JiraPublisher

    prd_gen = PRDGenerator(
        inference_fn=lambda p: agent.inference.generate(p).text,
    )
    gh = GitHubPublisher(dry_run=dry_run)
    jira = JiraPublisher(dry_run=dry_run)

    print("\n╔══════════════════════════════════════════╗")
    print("║   🤖  PM Agent — Interactive Mode        ║")
    print("║   Type feedback or 'quit' to exit        ║")
    print("╚══════════════════════════════════════════╝\n")

    while True:
        try:
            feedback = input("📝 Feedback > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not feedback or feedback.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("\n⏳ Processing feedback…\n")
        result = agent.process_feedback(feedback)

        # Generate structured PRD
        prd = prd_gen.generate(
            agent_output=result.get("prd", ""),
            feedback_text=feedback,
        )

        print("=" * 60)
        print(prd.to_markdown())
        print("=" * 60)

        # Offer to publish
        publish = input("\n📤 Publish? [g]ithub / [j]ira / [n]o > ").strip().lower()
        if publish == "g":
            res = gh.publish_as_issue(title=prd.title, body=prd.to_markdown())
            print(f"  → {res.message} | {res.url}")
        elif publish == "j":
            res = jira.publish_story(
                title=prd.title,
                description=prd.to_markdown(),
                priority=prd.priority,
                acceptance_criteria=prd.acceptance_criteria,
            )
            print(f"  → {res.message} | {res.url}")
        else:
            print("  → Skipped publishing.\n")


def run_single(agent, feedback: str, dry_run: bool = False):
    """Process a single feedback string and print the PRD."""
    from workflow.prd_generator import PRDGenerator
    from workflow.github_publisher import GitHubPublisher

    prd_gen = PRDGenerator(
        inference_fn=lambda p: agent.inference.generate(p).text,
    )
    gh = GitHubPublisher(dry_run=dry_run)

    result = agent.process_feedback(feedback)
    prd = prd_gen.generate(
        agent_output=result.get("prd", ""),
        feedback_text=feedback,
    )
    print(prd.to_markdown())

    if not dry_run:
        res = gh.publish_as_issue(title=prd.title, body=prd.to_markdown())
        print(f"\n📤 Published: {res.message} | {res.url}")
    else:
        print("\n[DRY RUN] Skipped publishing.")


def run_slack(agent, dry_run: bool = False):
    """Start the Slack listener."""
    from workflow.slack_listener import SlackListener
    from workflow.prd_generator import PRDGenerator
    from workflow.github_publisher import GitHubPublisher

    prd_gen = PRDGenerator(
        inference_fn=lambda p: agent.inference.generate(p).text,
    )
    gh = GitHubPublisher(dry_run=dry_run)

    def on_feedback(text, user_id, channel):
        result = agent.process_feedback(text, user_id=user_id, channel=channel)
        prd = prd_gen.generate(
            agent_output=result.get("prd", ""),
            feedback_text=text,
            user_id=user_id,
            channel=channel,
        )
        # Auto-publish to GitHub
        pub = gh.publish_as_issue(title=prd.title, body=prd.to_markdown())
        logger.info("Published PRD: %s", pub.message)
        return {"prd": prd.to_markdown(), "publish": pub.message}

    listener = SlackListener(callback=on_feedback)
    logger.info("Starting Slack listener…")
    listener.start()


def main():
    parser = argparse.ArgumentParser(description="PM Agent — Autonomous Product Manager AI")
    parser.add_argument("--feedback", "-f", type=str, help="Single feedback string to process")
    parser.add_argument("--slack", action="store_true", help="Start Slack listener mode")
    parser.add_argument("--dry-run", action="store_true", help="No external API calls")
    args = parser.parse_args()

    agent = build_agent()

    if args.slack:
        run_slack(agent, dry_run=args.dry_run)
    elif args.feedback:
        run_single(agent, args.feedback, dry_run=args.dry_run)
    else:
        run_cli(agent, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
