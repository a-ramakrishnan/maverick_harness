"""Tests for M46 PR 4B unified version enforcement, uv pin, licences, and release workflow."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_versions.py"


def _make_fake_repo(
    tmp_path: Path,
    *,
    py_ver: str = "0.13.0",
    vscode_ver: str = "0.13.0",
    desktop_ver: str = "0.13.0",
    changelog: str = "# Changelog\n\n## [Unreleased]\n\n## [0.13.0] - 2026-12-29\n\n### Added\n- Mac app\n",
) -> Path:
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "maverick-harness"\nversion = "{py_ver}"\n',
        encoding="utf-8",
    )
    (tmp_path / "editors" / "vscode").mkdir(parents=True)
    (tmp_path / "editors" / "vscode" / "package.json").write_text(
        json.dumps({"name": "mel-vscode", "version": vscode_ver}),
        encoding="utf-8",
    )
    (tmp_path / "desktop").mkdir(parents=True)
    (tmp_path / "desktop" / "package.json").write_text(
        json.dumps({"name": "mel-desktop", "version": desktop_ver}),
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    return tmp_path


def test_repo_versions_match_0_13_0_and_changelog_extracts(tmp_path: Path) -> None:
    notes_out = tmp_path / "notes.md"
    res = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--repo-root",
            str(REPO_ROOT),
            "--tag",
            "v0.13.0",
            "--extract-notes",
            str(notes_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "0.13.0" in res.stdout
    notes = notes_out.read_text(encoding="utf-8")
    assert "Mel macOS Desktop App" in notes
    assert "Smart Shell Permissions" in notes


@pytest.mark.parametrize(
    ("py_ver", "vscode_ver", "desktop_ver", "tag"),
    [
        ("0.12.0", "0.13.0", "0.13.0", None),
        ("0.13.0", "0.12.0", "0.13.0", None),
        ("0.13.0", "0.13.0", "0.12.0", None),
        ("0.13.0", "0.13.0", "0.13.0", "v0.14.0"),
    ],
)
def test_verify_versions_fails_on_any_mismatch(
    tmp_path: Path,
    py_ver: str,
    vscode_ver: str,
    desktop_ver: str,
    tag: str | None,
) -> None:
    fake_repo = _make_fake_repo(
        tmp_path,
        py_ver=py_ver,
        vscode_ver=vscode_ver,
        desktop_ver=desktop_ver,
    )
    cmd = [sys.executable, str(VERIFY_SCRIPT), "--repo-root", str(fake_repo)]
    if tag is not None:
        cmd.extend(["--tag", tag])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 1
    assert "ERROR:" in res.stderr


def test_uv_pin_and_licenses_present() -> None:
    pin_path = REPO_ROOT / "desktop" / "uv-pin.json"
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    assert pin["target"] == "aarch64-apple-darwin"
    assert re.fullmatch(r"\d+\.\d+\.\d+", pin["version"])
    assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"])
    assert pin["url"].startswith("https://github.com/astral-sh/uv/releases/download/")
    assert pin["version"] in pin["url"]

    for lic_name in ("UV-LICENSE-MIT", "UV-LICENSE-APACHE"):
        lic_path = REPO_ROOT / "desktop" / "assets" / "licenses" / lic_name
        assert lic_path.is_file()
        assert lic_path.stat().st_size > 200


def test_release_workflow_supports_practice_run_and_gates_publish() -> None:
    wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_dispatch:" in wf
    assert "scripts/verify_versions.py" in wf
    assert "build-mac-app:" in wf
    assert "macos-latest" in wf
    assert "electronWindow.e2e.test.ts" in wf
    assert "SHA256SUMS.txt" in wf
    assert "codesign --verify --deep --strict" in wf
    # Publish job must depend on assemble-and-checksum (which depends on Mac + Ubuntu builds)
    # and run ONLY on tag pushes, never on workflow_dispatch practice runs.
    assert "needs: [verify-versions, build-python-and-vscode, build-mac-app]" in wf
    assert "needs: [verify-versions, assemble-and-checksum]" in wf
    assert (
        "if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')" in wf
    )
    # Publish job does not run actions/checkout, so gh release create must pass --repo.
    assert wf.count('--repo "${GITHUB_REPOSITORY}"') == 2
    # F204: avoid Node 20 deprecated v4 artifact actions.
    assert "actions/upload-artifact@v4" not in wf
    assert "actions/download-artifact@v4" not in wf


def test_f205_release_bundle_artifact_names_match() -> None:
    wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "release-bundle-v" not in wf

    # Extract the assemble-and-checksum upload name and publish download name and verify they match.
    assemble_match = re.search(
        r"Upload complete release bundle[^\n]*\n\s+uses:\s+actions/upload-artifact@[^\n]+\n\s+with:\n\s+name:\s*([^\n]+)",
        wf,
    )
    publish_match = re.search(
        r"Download assembled release bundle[^\n]*\n\s+uses:\s+actions/download-artifact@[^\n]+\n\s+with:\n\s+name:\s*([^\n]+)",
        wf,
    )
    assert assemble_match is not None, "Missing assemble upload artifact step"
    assert publish_match is not None, "Missing publish download artifact step"
    uploaded_name = assemble_match.group(1).strip()
    downloaded_name = publish_match.group(1).strip()
    assert uploaded_name == "mel-release-v${{ needs.verify-versions.outputs.version }}"
    assert downloaded_name == uploaded_name


def test_m51_pr1_release_signing_workflow_and_setup_script() -> None:
    wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    # Signing & setup scripts and public key file must exist.
    assert (REPO_ROOT / "scripts" / "sign-release-manifest.mjs").is_file()
    assert (REPO_ROOT / "scripts" / "setup-release-signing.mjs").is_file()
    assert (REPO_ROOT / "desktop" / "update-public-key.pem").is_file()

    # Practice run must exercise signing with a throwaway key in assemble-and-checksum.
    assert "sign-release-manifest.mjs --practice" in wf
    assert "if: github.event_name == 'workflow_dispatch'" in wf

    # Real signing secret must ONLY appear inside the publish job (never earlier jobs).
    publish_idx = wf.index("\n  publish:\n")
    before_publish = wf[:publish_idx]
    publish_section = wf[publish_idx:]
    assert "MEL_RELEASE_SIGNING_KEY" not in before_publish
    assert (
        "MEL_RELEASE_SIGNING_KEY: ${{ secrets.MEL_RELEASE_SIGNING_KEY }}"
        in publish_section
    )
    assert "sign-release-manifest.mjs --sign" in publish_section
    assert "sign-release-manifest.mjs --verify" in publish_section
    assert "mel-update-macos-arm64.json" in publish_section
    # Signing and verification must happen BEFORE gh release create.
    assert publish_section.index(
        "sign-release-manifest.mjs --sign"
    ) < publish_section.index("gh release create")
    assert publish_section.index(
        "sign-release-manifest.mjs --verify"
    ) < publish_section.index("gh release create")

    # F212: Early check in verify-versions (before build-python-and-vscode / build-mac-app)
    # stops tag releases and warns on practice runs if update-public-key.pem isn't real.
    verify_section = wf[: wf.index("\n  build-python-and-vscode:\n")]
    assert "sign-release-manifest.mjs --check-public-key" in verify_section
    assert "--warn-only" in verify_section

    # Exercise --check-public-key directly against the placeholder key (fails on tag, warns on practice).
    sign_script = REPO_ROOT / "scripts" / "sign-release-manifest.mjs"
    pub_key = REPO_ROOT / "desktop" / "update-public-key.pem"
    if "UNCONFIGURED_MEL_UPDATE_PUBLIC_KEY" in pub_key.read_text(encoding="utf-8"):
        tag_res = subprocess.run(
            [
                "node",
                str(sign_script),
                "--check-public-key",
                "--public-key",
                str(pub_key),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert tag_res.returncode == 1
        assert "ERROR:" in tag_res.stderr

        practice_res = subprocess.run(
            [
                "node",
                str(sign_script),
                "--check-public-key",
                "--public-key",
                str(pub_key),
                "--warn-only",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert practice_res.returncode == 0
        assert "::warning::" in practice_res.stderr


def test_m51_pr2_release_refuses_rehearsal_builds_and_f217_macos_ci_split() -> None:
    wf = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    # Release workflow must build with --strict-release and reject any rehearsal marker/file.
    assert "node esbuild.mjs --strict-release" in wf
    assert "--strict-release" in wf
    assert "rehearsal-build.json" in wf
    assert "MEL_REHEARSAL_BUILD_MARKER" in wf
    assert "MEL_RELEASE_BUILD_MARKER" in wf
    assert "cmp -s desktop/update-public-key.pem" in wf
    # F223: never use `! grep` inside a `bash -e` step (negated pipelines suppress errexit).
    assert "! grep" not in wf
    assert (
        'if grep -Fq "MEL_REHEARSAL_BUILD_MARKER" "${APP}/Contents/Resources/app/dist/main.js"; then'
        in wf
    )

    # F217: backend-macos must live in its own workflow (ci-macos.yml), not ci.yml,
    # and must NOT use continue-on-error so real macOS test failures still fail clearly.
    ci_wf = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "backend-macos:" not in ci_wf

    macos_wf_path = REPO_ROOT / ".github" / "workflows" / "ci-macos.yml"
    assert macos_wf_path.is_file()
    macos_wf = macos_wf_path.read_text(encoding="utf-8")
    assert "backend-macos:" in macos_wf
    assert "runs-on: macos-latest" in macos_wf
    assert "branches: [main, maverick-2.0]" in macos_wf
    assert "workflow_dispatch:" in macos_wf
    assert "uv run pytest -q -n auto" in macos_wf
    assert "continue-on-error" not in macos_wf

    # F225: ci-macos.yml also runs the desktop test suite on a real Mac (with Electron).
    assert "desktop-macos:" in macos_wf
    desktop_section = macos_wf[macos_wf.index("desktop-macos:") :]
    assert "runs-on: macos-latest" in desktop_section
    assert "working-directory: desktop" in desktop_section
    assert "npm test" in desktop_section
    assert "MEL_TEST_BIN:" in desktop_section
    assert "ELECTRON_SKIP_BINARY_DOWNLOAD" not in desktop_section
