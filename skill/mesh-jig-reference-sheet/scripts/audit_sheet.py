"""Command-line entry point for the reference-sheet audit."""
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))

from mesh_jig.reference_audit import aligned_outline, audit, inspect_sheet, main, opaque_outline, outline_overlay

__all__ = ['aligned_outline', 'audit', 'inspect_sheet', 'main', 'opaque_outline', 'outline_overlay']


if __name__ == '__main__':
    raise SystemExit(main())
