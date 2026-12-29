"""Verify that Mel Python package, VS Code extension, and macOS desktop app share one version.

Used by both `.github/workflows/release.yml` (tag releases and manual practice runs)
and unit tests so a version mismatch stops the release before anything is published.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


def read_versions(repo_root: Path) -> dict[str, str]:
    pyproject = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    py_ver = str(pyproject["project"]["version"]).strip()

    vscode_pkg = json.loads(
        (repo_root / "editors" / "vscode" / "package.json").read_text(encoding="utf-8")
    )
    vscode_ver = str(vscode_pkg["version"]).strip()

    desktop_pkg = json.loads(
        (repo_root / "desktop" / "package.json").read_text(encoding="utf-8")
    )
    desktop_ver = str(desktop_pkg["version"]).strip()

    return {
        "pyproject.toml": py_ver,
        "editors/vscode/package.json": vscode_ver,
        "desktop/package.json": desktop_ver,
    }


def verify_versions(repo_root: Path, *, expected_tag: str | None = None) -> str:
    versions = read_versions(repo_root)
    for label, ver in versions.items():
        if not SEMVER_RE.match(ver):
            raise ValueError(f"Invalid version {ver!r} in {label}")

    unique = set(versions.values())
    if len(unique) != 1:
        summary = ", ".join(f"{k}={v}" for k, v in versions.items())
        raise ValueError(f"Version mismatch across packages: {summary}")

    version = next(iter(unique))
    if expected_tag is not None:
        tag_version = expected_tag.strip().removeprefix("v")
        if version != tag_version:
            raise ValueError(
                f"Tag {expected_tag!r} does not match package versions ({version})"
            )

    return version


def extract_changelog_notes(repo_root: Path, version: str) -> str | None:
    changelog_path = repo_root / "CHANGELOG.md"
    if not changelog_path.is_file():
        return None
    changelog = changelog_path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(changelog)
    if match and match.group(1).strip():
        return match.group(1).strip() + "\n"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional git tag (e.g. v0.13.0) that all three versions must match.",
    )
    parser.add_argument(
        "--extract-notes",
        type=Path,
        default=None,
        help="Optional output path to write extracted CHANGELOG.md release notes.",
    )
    args = parser.parse_args(argv)

    try:
        version = verify_versions(args.repo_root.resolve(), expected_tag=args.tag)
    except (OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Verified matching version across Mel, VS Code extension, and Mac app: {version}"
    )

    if args.extract_notes is not None:
        notes = extract_changelog_notes(args.repo_root.resolve(), version)
        if notes:
            args.extract_notes.write_text(notes, encoding="utf-8")
            print(f"Extracted CHANGELOG.md notes for {version} -> {args.extract_notes}")
        else:
            print(
                f"No CHANGELOG.md section found for {version}; release will use generated notes"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
