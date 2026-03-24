"""
Slack Listener — Ingests raw feedback from a designated Slack channel.

Uses slack_bolt for production-grade Slack integration.
Includes a mock mode for local testing without Slack tokens.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from config import SLACK_BOT_TOKEN, SLACK_APP_TOKEN, SLACK_CHANNEL_ID

logger = logging.getLogger(__name__)

# Type for the callback the listener invokes on new feedback
FeedbackCallback = Callable[[str, str, str], Any]
# (feedback_text, user_id, channel_id) -> Any


class SlackListener:
    """
    Listens to a Slack channel for user feedback messages.

    In live mode, uses slack_bolt's SocketMode.
    In mock mode, accepts messages programmatically.
    """

    def __init__(
        self,
        callback: FeedbackCallback,
        channel_id: str = SLACK_CHANNEL_ID,
        mock_mode: bool = False,
    ):
        self.callback = callback
        self.channel_id = channel_id
        self.mock_mode = mock_mode
        self._app = None
        self._handler = None

    # ------------------------------------------------------------------
    # Live Slack integration
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start listening for Slack messages."""
        if self.mock_mode:
            logger.info("SlackListener running in MOCK mode")
            return

        if not SLACK_BOT_TOKEN or not SLACK_APP_TOKEN:
            raise RuntimeError(
                "SLACK_BOT_TOKEN and SLACK_APP_TOKEN must be set. "
                "Use mock_mode=True for local testing."
            )

        from slack_bolt import App
        from slack_bolt.adapter.socket_mode import SocketModeHandler

        self._app = App(token=SLACK_BOT_TOKEN)

        @self._app.message("")
        def handle_message(message, say):
            """Handle every message in the listened channel."""
            channel = message.get("channel", "")
            if self.channel_id and channel != self.channel_id:
                return  # ignore other channels

            text = message.get("text", "")
            user = message.get("user", "unknown")

            if not text.strip():
                return

            logger.info("Received feedback from %s: %s", user, text[:100])

            try:
                result = self.callback(text, user, channel)
                if result and isinstance(result, dict) and result.get("prd"):
                    prd_preview = result["prd"][:500]
                    say(f"✅ Feedback processed! Here's a preview of the generated PRD:\n\n```\n{prd_preview}\n```")
                else:
                    say("✅ Feedback received and processed. Thank you!")
            except Exception as exc:
                logger.error("Error processing feedback: %s", exc)
                say(f"⚠️ Error processing feedback: {exc}")

        self._handler = SocketModeHandler(self._app, SLACK_APP_TOKEN)
        logger.info("Starting Slack listener on channel %s", self.channel_id)
        self._handler.start()  # Blocks

    def stop(self) -> None:
        """Stop the Slack listener."""
        if self._handler:
            self._handler.close()
            logger.info("Slack listener stopped")

    # ------------------------------------------------------------------
    # Mock mode — for testing
    # ------------------------------------------------------------------

    def simulate_message(
        self,
        text: str,
        user_id: str = "mock_user_001",
        channel: str = "mock_channel",
    ) -> Any:
        """
        Simulate receiving a Slack message (for testing).
        Returns the callback result.
        """
        logger.info("Simulating Slack message: %s", text[:100])
        return self.callback(text, user_id, channel)
