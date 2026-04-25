"""Runtime helpers for using the project virtual environment."""

from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).parent))


def ensure_project_venv() -> None:
    """Re-run the current script with the project venv Python when available."""
    project_root = Path(__file__).resolve().parents[1]
    venv_dir = project_root / "venv"
    venv_python = venv_dir / "bin" / "python"

    if not venv_python.exists():
        return

    if Path(sys.prefix).resolve() == venv_dir.resolve():
        return

    os.execv(str(venv_python), [str(venv_python), *sys.argv])
