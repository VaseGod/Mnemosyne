# PM Agent — Autonomous Product Manager AI

An elite, local-first autonomous AI agent designed to securely process unstructured user feedback, maintain deep product memory, and generate structured Product Requirements Documents (PRDs).

Built with **Smolagents**, **Ollama (Qwen3)**, and a **Three-Tiered Memory Architecture**.

---

## 🚀 Overview

The PM Agent acts as a bridge between raw user sentiment and actionable engineering requirements. It listens to feedback (Slack/CLI), analyzes it against historical context and the product roadmap, and publishes formatted PRDs directly to GitHub or Jira.

### Key Features
- **Local Inference**: Runs entirely on your hardware via Ollama (qwen3:8b).
- **Three-Tiered Memory**:
  - **Working**: Rolling context window management with auto-summarization.
  - **Episodic**: ChromaDB vector store for semantic retrieval of past feedback.
  - **Semantic**: NetworkX Knowledge Graph for roadmap and entity relationships.
- **Agentic Orchestration**: Uses Smolagents for recursive tool-use and sandboxed Python execution.
- **Output Pipelines**: Automatic PRD generation with GitHub Issue and Jira Story integration.

---

## 🏗️ Architecture

```text
pm-agent/
├── inference/       # Ollama wrapper + <thought>/<output> reasoning parser
├── memory/          # Working, Episodic (ChromaDB), and Semantic (NetworkX) layers
├── orchestration/   # Smolagents core agent + sandboxed execution environment
└── workflow/        # Slack intake, PRD generation, and GitHub/Jira publishers
```

---

## 🛠️ Tech Stack

- **Local LLM**: Ollama (`qwen3:8b`)
- **Agent Framework**: [Smolagents](https://github.com/huggingface/smolagents)
- **Vector DB**: ChromaDB
- **Knowledge Graph**: NetworkX
- **Integrations**: Slack Bolt, PyGithub, Jira SDK
- **Testing**: Pytest

---

## 📋 Prerequisites

1. **Ollama**: [Install Ollama](https://ollama.com/) and pull the model:
   ```bash
   ollama pull qwen3:8b
   ```
2. **Python 3.10+**

---

## ⚙️ Installation

1. **Clone and Setup**:
   ```bash
   cd pm-agent
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your Slack/GitHub/Jira tokens
   ```

---

## ⌨️ Usage

### Interactive CLI
Process feedback and review PRDs before publishing:
```bash
python main.py
```

### Single Feedback (Dry Run)
Test the pipeline without making external API calls:
```bash
python main.py --feedback "Users are asking for dark mode support" --dry-run
```

### Slack Listener
Start the autonomous intake pipeline:
```bash
python main.py --slack
```

---

## 🧪 Testing

The agent includes a comprehensive test suite (51+ tests) covering all layers:
```bash
python -m pytest tests/ -v
```

---

## 📜 License
MIT
