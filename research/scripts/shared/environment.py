"""Project environment loading shared by command-line entry points."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def load_project_environment(path: Path = DEFAULT_ENV_FILE) -> None:
    """Load project-local variables without overriding the shell environment."""
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            f"{path} exists, but python-dotenv is not installed. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc
    load_dotenv(dotenv_path=path, override=False)
