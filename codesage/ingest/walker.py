"""
Repo walker: finds every source file worth chunking under a root directory.

Kept deliberately dumb — this only does filesystem traversal plus
extension/size/directory filtering. Anything about what's *inside* a file
belongs in chunker.py, not here.
"""
from pathlib import Path
from typing import Iterator

from codesage.config import EXCLUDED_DIRS, MAX_FILE_SIZE_BYTES, SUPPORTED_EXTENSIONS


def walk_repo(root: Path) -> Iterator[Path]:
    """Yield every file under `root` that we know how to chunk."""
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in SUPPORTED_EXTENSIONS:
            continue
        if _is_excluded(path, root):
            continue
        if path.stat().st_size > MAX_FILE_SIZE_BYTES:
            continue
        yield path


def _is_excluded(path: Path, root: Path) -> bool:
    """True if any directory component between root and the file is excluded."""
    dir_parts = path.relative_to(root).parts[:-1]  # drop the filename itself
    return any(part in EXCLUDED_DIRS for part in dir_parts)
