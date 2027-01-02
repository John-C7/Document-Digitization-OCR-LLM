"""Keep real people's pages, writing and adapters out of git work trees, also through links (specs 024, 027)."""
from __future__ import annotations

import os
import re
from pathlib import Path

MAX_LINKS = 40


def _link_target(path: str) -> str | None:
    """Where a symbolic link or a Windows junction points, as an absolute path; None for anything else."""
    try:
        target = os.readlink(path)
    except (OSError, ValueError):
        return None
    if target.startswith("\\\\?\\UNC\\"):
        target = "\\\\" + target[8:]
    elif re.match(r"\\\\\?\\[A-Za-z]:", target):
        target = target[4:]
    return os.path.normpath(os.path.join(os.path.dirname(path), target))


def path_forms(path: Path) -> list[Path]:
    """The path as typed (made absolute), after each link on the way is followed once more, and fully resolved."""
    current = os.path.abspath(path)
    forms = [current]
    for _ in range(MAX_LINKS):
        parts = Path(current).parts
        for i in range(1, len(parts)):
            target = _link_target(str(Path(*parts[:i + 1])))
            if target is not None:
                current = os.path.normpath(os.path.join(target, *parts[i + 1:]))
                forms.append(current)
                break
        else:
            return [Path(form) for form in (*forms, os.path.realpath(current))]
    raise ValueError(f"{path}: too many links to follow")


def require_private(path: Path, what: str, root: Path) -> None:
    """Refuse ``path`` if git, in any work tree, could see it under any of its names.

    Every form from ``path_forms`` and all its parents must be free of ``.git``. The one exception is a form that
    lies under ``root``'s gitignored eval/data/ with no nested repository. ``root`` counts as a work tree with or
    without its ``.git``. ``..`` is refused: after a link it does not mean what it looks like.
    """
    if ".." in Path(path).parts:
        raise ValueError(f"{what} {path} contains '..'; give the path without it")
    roots = {Path(os.path.abspath(root)), Path(root).resolve()}
    for form in path_forms(path):
        own = next((r for r in roots if form.is_relative_to(r / "eval" / "data")), None)
        for folder in (form, *form.parents):
            if folder == own:
                break
            if folder in roots or (folder / ".git").exists():
                raise ValueError(f"{what} {form} is inside the git work tree {folder}; real people's data goes "
                                 f"outside any repository, or under eval/data/ of this one")
