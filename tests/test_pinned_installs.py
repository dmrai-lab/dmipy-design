"""Tests for the installed-commit check."""

from importlib import metadata
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
PIN_CHECK = ROOT / "ci" / "check_pinned_installs.py"


@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [("pinned", 0), ("other_commit", 1), ("index", 1), ("malformed", 1)],
)
def test_installed_git_commit_is_required(origin, expected_status, tmp_path, monkeypatch, capsys):
    name = "example-dependency"
    commit = "a" * 40
    info = tmp_path / "example_dependency-1.0.dist-info"
    info.mkdir()
    direct_url = info / "direct_url.json"
    if origin == "malformed":
        direct_url.write_text("{")
    elif origin != "index":
        direct_url.write_text(json.dumps({
            "url": "https://example.invalid/dependency.git",
            "vcs_info": {
                "vcs": "git",
                "requested_revision": commit,
                "commit_id": commit if origin == "pinned" else "b" * 40,
            },
        }))

    def distribution(requested_name):
        assert requested_name == name
        return metadata.Distribution.at(info)

    monkeypatch.setattr(metadata, "distribution", distribution)
    check = runpy.run_path(str(PIN_CHECK))["main"]
    assert check([f"{name}={commit}"]) == expected_status
    stderr = capsys.readouterr().err
    if expected_status:
        assert f"pinned_install_mismatch: {name}:" in stderr
    else:
        assert stderr == ""


def test_pinned_workflow_checks_installed_commits_immediately():
    import re
    import shlex

    import yaml

    workflow = ROOT / ".github" / "workflows" / "tests.yml"
    doc = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
    checked = set()
    for job_name, job in doc["jobs"].items():
        steps = job["steps"]
        for index, step in enumerate(steps):
            installs = re.findall(
                r'"([\w-]+)(?:\[[^\]]+\])? @ git\+[^"\s]+@(\$\{(\w+)\}|[a-fA-F0-9]{40})"',
                step.get("run", ""),
            )
            if installs:
                checked.add(job_name)
                for _, _, var in installs:
                    if var:
                        assert re.fullmatch(r"[a-fA-F0-9]{40}", doc["env"][var])
                verify = steps[index + 1]
                assert "if" not in verify and "continue-on-error" not in verify, job_name
                assert shlex.split(verify.get("run", "")) == [
                    "python", "-I", "ci/check_pinned_installs.py",
                    *(f"{name}={ref}" for name, ref, _ in installs),
                ], job_name
    assert {"core", "pulseq", "interop"} <= checked
