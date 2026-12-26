"""Validate public JSON/CSV and Markdown relative file links (no network)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from urllib.parse import unquote


def validate(root: Path) -> list[str]:
    errors = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in {".git", "local", "__pycache__", ".venv"}
                                     for part in path.relative_to(root).parts):
            continue
        try:
            if path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            elif path.suffix == ".csv":
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.reader(stream, strict=True))
                if rows and any(len(row) != len(rows[0]) for row in rows):
                    errors.append(f"{path}: inconsistent CSV row width")
            elif path.suffix == ".md":
                text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
                for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
                    target = target.strip().split(' "', 1)[0].strip("<>")
                    if not target or re.match(r"(?:[a-zA-Z][\w+.-]*:|#)", target):
                        continue
                    target = unquote(target.split("#", 1)[0])
                    if target and not (path.parent / target).exists():
                        errors.append(f"{path}: missing relative target {target}")
        except (ValueError, UnicodeError, OSError, csv.Error) as exc:
            errors.append(f"{path}: {exc}")
    return errors


if __name__ == "__main__":
    failures = validate(Path(__file__).resolve().parents[1])
    if failures:
        raise SystemExit("\n".join(failures))
    print("JSON, CSV and relative file links passed (external URLs and anchors not checked)")
