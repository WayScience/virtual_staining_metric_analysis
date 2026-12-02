"""Small input helpers shared by command-line interfaces."""

from pathlib import Path


def read_nonempty_lines(path: str | Path) -> list[str]:
    """Read UTF-8 lines, stripping whitespace and skipping blanks; preserve order and duplicates."""
    return [
        line for raw in Path(path).read_text(encoding="utf-8").splitlines() if (line := raw.strip())
    ]
