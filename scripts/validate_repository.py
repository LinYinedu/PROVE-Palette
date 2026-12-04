from __future__ import annotations

import argparse
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
BLOCKED_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv"}
BLOCKED_SUFFIXES = {".pyc", ".pyo", ".pem", ".key", ".docx", ".xlsx", ".xls", ".zip", ".7z"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".jsonl", ".csv", ".cff", ".txt", ".yaml", ".yml"}
CONTENT_RULES = {
    "absolute Windows path": re.compile(r"\b[A-Za-z]:[\\/]"),
    "home-directory path": re.compile(r"/home/[A-Za-z0-9._-]+/"),
    "private IPv4 address": re.compile(
        r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.(?:\d{1,3}\.)\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.(?:\d{1,3}\.)\d{1,3})\b"
    ),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "secret assignment": re.compile(r"(?i)\b(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]+"),
}


def validate(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in BLOCKED_PARTS or part.endswith(".egg-info") for part in relative.parts):
            violations.append(f"blocked path: {relative.as_posix()}")
            continue
        if path.is_symlink():
            violations.append(f"symbolic link: {relative.as_posix()}")
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            violations.append(f"blocked extension: {relative.as_posix()}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {".gitignore"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in CONTENT_RULES.items():
            if pattern.search(text):
                violations.append(f"{label}: {relative.as_posix()}")
    return violations


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the public repository for unsafe artifacts.")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    violations = validate(args.root.resolve())
    if violations:
        print("\n".join(violations))
        raise SystemExit(1)
    print(f"PASS: public repository validation ({len(list(args.root.rglob('*')))} paths scanned)")


if __name__ == "__main__":
    main()
