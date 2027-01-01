import json
import subprocess
import sys

import pytest

from ml_failure_lab.cli import main
from ml_failure_lab.registry import CASES


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "ml_failure_lab", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_list_exposes_actual_runnable_cases():
    result = cli("list")
    assert result.returncode == 0
    assert result.stdout.splitlines() == list(CASES)


@pytest.mark.parametrize("name", CASES)
def test_json_runs_real_experiment_and_preserves_interpretation(name, capsys):
    assert main(["run", name, "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["case"] == name
    assert payload["measurements"]
    assert payload["requirement"]
    assert payload["interpretation"]
    assert payload["limitation"]


@pytest.mark.parametrize("name", CASES)
def test_verify_exit_code_exposes_failure_then_correction(name, capsys):
    assert main(["verify", name, "--approach", "bad"]) == 1
    bad_out = capsys.readouterr().out
    assert bad_out.startswith("FAIL:")
    assert main(["verify", name, "--approach", "fixed"]) == 0
    fixed_out = capsys.readouterr().out
    assert fixed_out.startswith("PASS:")


def test_unknown_case_reports_available_choices():
    result = cli("run", "does-not-exist")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
    assert "group-leakage" in result.stderr


@pytest.mark.parametrize("approach,status,exit_code", [("bad", "FAIL", 1), ("fixed", "PASS", 0)])
def test_verify_json_preserves_requirement_reason_and_exit_code(approach, status, exit_code):
    result = cli("verify", "training-as-test", "--approach", approach, "--json")
    text = cli("verify", "training-as-test", "--approach", approach)

    assert result.returncode == text.returncode == exit_code
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload == {
        "case": "training-as-test",
        "approach": approach,
        "status": status,
        "reason": text.stdout.removeprefix(status + ": ").strip(),
    }
    assert payload["reason"]
