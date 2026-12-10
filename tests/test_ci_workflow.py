"""Check the dependency lanes and the command used by the interop job."""

import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))


def _pytest_command(job):
    command, = (
        step["run"] for step in job["steps"] if step.get("run", "").startswith("pytest ")
    )
    return shlex.split(command)


def test_scheduled_core_runs_with_dependency_mains(workflow):
    assert workflow["on"]["schedule"]
    jobs = workflow["jobs"]
    main_job = jobs["core-mains"]
    assert main_job["if"] == "github.event_name == 'schedule'"
    install = next(step["run"] for step in main_job["steps"] if step.get("id") == "install-mains")
    for package in ("dmipy-analytic", "dmipy-sim", "dmipy-replay", "dmipy-fit"):
        assert f"/{package}@main" in install

    main_command = _pytest_command(main_job)
    pinned_command = _pytest_command(jobs["core"])
    assert main_command == [
        "pytest", "-v", "--ignore=tests/test_pulseq_export.py", "--ignore=tests/test_interop.py",
    ]
    assert pinned_command[pinned_command.index("-m") + 1] == "not bandwidth_invariance"


def test_interop_workflow_fails_with_no_tests(workflow, tmp_path):
    command = _pytest_command(workflow["jobs"]["interop"])
    assert command[-1] == "tests/test_interop.py"
    assert "-rs" in command

    # Select an empty suite without relying on the optional interop dependencies.
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    run = subprocess.run(
        [sys.executable, "-m", *command[:-1], "tests/test_ci_workflow.py",
         "-k", "no_matching_ci_test", "-p", "no:cacheprovider",
         f"--basetemp={tmp_path / 'pytest'}"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, run.stdout + run.stderr
    assert "no tests collected in the required suite" in run.stdout


def test_python_jobs_cache_pip(workflow):
    for job in workflow["jobs"].values():
        setup, = (step for step in job["steps"] if step.get("uses", "").startswith("actions/setup-python@"))
        assert setup["with"]["cache"] == "pip"
        assert "pyproject.toml" in setup["with"]["cache-dependency-path"].splitlines()
