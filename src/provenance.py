"""Portable command provenance for committed analysis artifacts."""
from pathlib import Path
import sys


def command(argv=None):
    root = Path(__file__).resolve().parents[1]
    result = []
    for arg in sys.argv if argv is None else argv:
        path = Path(arg)
        if path.is_absolute() and path.is_relative_to(root):
            arg = path.relative_to(root).as_posix() or '.'
        result.append(arg)
    return result


def require_unseal(split, root):
    """Authorize test-label access from the repository, not a symlinked data target."""
    if split != 'test':
        return
    decisions = Path(root)/'docs'/'DECISIONS.md'
    text = decisions.read_text() if decisions.exists() else ''
    if not any(line.startswith('TEST-UNSEAL:') for line in text.splitlines()):
        raise SystemExit(
            f'test labels sealed: add a TEST-UNSEAL: line to {decisions} after final config nomination'
        )
