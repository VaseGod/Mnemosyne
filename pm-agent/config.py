"""
Centralized configuration for the PM Agent.
Loads values from .env file with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).parent
load_dotenv(_PROJECT_ROOT / ".env")


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
OLLAMA_MAX_TOKENS: int = int(os.getenv("OLLAMA_MAX_TOKENS", "4096"))

FALLBACK_API_URL: str = os.getenv("FALLBACK_API_URL", "")
FALLBACK_API_KEY: str = os.getenv("FALLBACK_API_KEY", "")
FALLBACK_MODEL: str = os.getenv("FALLBACK_MODEL", "")

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR: str = os.getenv(
    "CHROMA_PERSIST_DIR", str(_PROJECT_ROOT / "data" / "chroma")
)
KNOWLEDGE_GRAPH_PATH: str = os.getenv(
    "KNOWLEDGE_GRAPH_PATH", str(_PROJECT_ROOT / "data" / "knowledge_graph.json")
)
WORKING_MEMORY_MAX_TOKENS: int = int(
    os.getenv("WORKING_MEMORY_MAX_TOKENS", "8000")
)

# Embedding model for episodic memory
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
)

# ---------------------------------------------------------------------------
# Slack
# ---------------------------------------------------------------------------
SLACK_BOT_TOKEN: str = os.getenv("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN: str = os.getenv("SLACK_APP_TOKEN", "")
SLACK_SIGNING_SECRET: str = os.getenv("SLACK_SIGNING_SECRET", "")
SLACK_CHANNEL_ID: str = os.getenv("SLACK_CHANNEL_ID", "")

# ---------------------------------------------------------------------------
# GitHub
# ---------------------------------------------------------------------------
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO: str = os.getenv("GITHUB_REPO", "")
GITHUB_PRD_LABEL: str = os.getenv("GITHUB_PRD_LABEL", "prd")

# ---------------------------------------------------------------------------
# Jira
# ---------------------------------------------------------------------------
JIRA_SERVER: str = os.getenv("JIRA_SERVER", "")
JIRA_EMAIL: str = os.getenv("JIRA_EMAIL", "")
JIRA_API_TOKEN: str = os.getenv("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY: str = os.getenv("JIRA_PROJECT_KEY", "")
