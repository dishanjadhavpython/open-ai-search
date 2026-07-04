"""Small, dependency-free filesystem and logging helpers."""
from __future__ import annotations

import logging
import os


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging once, safely callable multiple times."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def ensure_output_dir(directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    return directory


def save_text(text: str, path: str) -> str:
    """Write `text` to `path`, creating parent directories as needed."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path
