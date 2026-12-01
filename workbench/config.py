"""Settings, read from environment variables (and an optional local .env file).

Secrets are only read from the environment; they are never written to disk,
the database, or the page.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)  # real env vars win


# A preset (presets/<name>.env, chosen with WORKBENCH_PRESET) picks the drafting model; it is read
# before .env so it wins over .env, while real environment variables win over both.
if os.environ.get("WORKBENCH_PRESET"):
    _load_dotenv(ROOT / "presets" / f"{os.environ['WORKBENCH_PRESET']}.env")
_load_dotenv(ROOT / ".env")


def _min_conf():
    """LAYA_MIN_CONFIDENCE: a number, a JSON per-bucket map ({"choice:2": 0.57, ...}), or
    "checkpoint" to use the abstention_thresholds fitted into LAYA_CHECKPOINT_DIR's config."""
    import json

    raw = os.environ.get("LAYA_MIN_CONFIDENCE", "0.5").strip()
    if raw == "checkpoint":
        cfg = Path(os.environ.get("LAYA_CHECKPOINT_DIR", "")) / "rl_agent_config.json"
        return json.loads(cfg.read_text(encoding="utf-8"))["training"]["abstention_thresholds"]
    if raw.startswith("{"):
        return json.loads(raw)
    return float(raw)


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Laya (examples/server.py from github.com/NandhaKishorM/laya)
    laya_url: str = field(default_factory=lambda: os.environ.get("LAYA_URL", "http://127.0.0.1:8000").rstrip("/"))
    laya_model: str = field(default_factory=lambda: os.environ.get("LAYA_MODEL", ""))  # "" = let Laya auto-route
    laya_questions_file: str = field(default_factory=lambda: os.environ.get("LAYA_QUESTIONS_FILE", ""))
    laya_min_confidence: float | dict = field(default_factory=_min_conf)
    laya_timeout: float = field(default_factory=lambda: _float("LAYA_TIMEOUT", 60))

    # Draft generation backend: "openai-responses" (default) or "chat-completions"
    # (any OpenAI-compatible server, e.g. vLLM serving Qwen2.5-32B on the DGX).
    draft_backend: str = field(default_factory=lambda: os.environ.get("DRAFT_BACKEND", "openai-responses"))
    draft_model: str = field(default_factory=lambda: os.environ.get("DRAFT_MODEL", "gpt-5-mini"))
    draft_reasoning_effort: str = field(default_factory=lambda: os.environ.get("DRAFT_REASONING_EFFORT", "low"))
    draft_base_url: str = field(default_factory=lambda: os.environ.get("DRAFT_BASE_URL", ""))
    dgx_queue_dir: str = field(default_factory=lambda: os.environ.get("DGX_QUEUE_DIR", "abi-laya-dgx/queue"))
    draft_prompt: str = field(default_factory=lambda: os.environ.get("DRAFT_PROMPT", ""))
    draft_rule_retry: bool = field(default_factory=lambda: os.environ.get("DRAFT_RULE_RETRY", "1") != "0")
    draft_timeout: float = field(default_factory=lambda: _float("DRAFT_TIMEOUT", 90))

    dataset_dir: str = field(default_factory=lambda: os.environ.get("DATASET_DIR", ""))
    heldout_csv: str = field(default_factory=lambda: os.environ.get("HELDOUT_CSV", ""))

    db_path: Path = field(default_factory=lambda: Path(os.environ.get("WORKBENCH_DB", ROOT / "data" / "workbench.sqlite3")))

    def draft_api_key(self) -> str | None:
        if self.draft_backend == "openai-responses":
            key = os.environ.get("OPENAI_API_KEY")
        elif self.draft_backend == "dgx-queue":
            key = os.environ.get("DRAFT_API_KEY")  # a JupyterHub token; never fall back to the OpenAI key
        else:
            key = os.environ.get("DRAFT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        # Tolerate a key pasted with the placeholder brackets or quotes from the setup instructions.
        return key.strip().strip('"\'').strip("<>").strip() if key else key

    def public(self) -> dict:
        """Config that is safe to show on the page and store with each run."""
        return {
            "laya_url": self.laya_url,
            "laya_model": self.laya_model or "(auto-route)",
            "laya_min_confidence": self.laya_min_confidence,
            "laya_questions_file": self.laya_questions_file or "(built-in v0)",
            "draft_backend": self.draft_backend,
            "draft_model": self.draft_model,
            "draft_reasoning_effort": self.draft_reasoning_effort if self._uses_reasoning() else None,
            "draft_base_url": "https://api.openai.com/v1" if self.draft_backend == "openai-responses" else self.draft_base_url,
            "draft_rule_retry": self.draft_rule_retry,
            "draft_prompt": self.draft_prompt,
            "draft_api_key_present": bool(self.draft_api_key()),
        }

    def _uses_reasoning(self) -> bool:
        m = self.draft_model.lower()
        return self.draft_backend == "openai-responses" and (m.startswith("gpt-5") or m.startswith("o"))


def load() -> Settings:
    return Settings()
