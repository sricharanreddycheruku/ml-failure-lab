import re
import shlex
from pathlib import Path

import pytest

from ml_failure_lab.cli import main
from ml_failure_lab.registry import CASES

DOCS = Path(__file__).resolve().parents[1] / "docs" / "cases"
COMMAND = re.compile(r"^python -m ml_failure_lab (.+)$", re.M)
CLAIM = re.compile(r"(?<![\w.-])(?:\d+(?:\.\d+)?%|0\.\d+)")


def doc_text(name):
    return (DOCS / f"{name}.md").read_text(encoding="utf-8")


STATUS = re.compile(r"^((?:PASS|FAIL): .+)$", re.M)
WITH_STATUS = [name for name in CASES if STATUS.search(doc_text(name))]


def numbers(value, found):
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        found.update((float(value), float(value) * 100))
    elif isinstance(value, dict):
        for item in value.values():
            numbers(item, found)
    elif isinstance(value, list):
        for item in value:
            numbers(item, found)


@pytest.mark.parametrize("name", CASES)
def test_documented_commands_behave_as_described(name, capsys):
    commands = COMMAND.findall(doc_text(name))
    assert commands
    for command in commands:
        argv = shlex.split(command)
        expected = 1 if argv[0] == "verify" and argv[-1] == "bad" else 0
        assert main(argv) == expected, command
    capsys.readouterr()


def test_status_line_check_covers_at_least_one_case():
    assert WITH_STATUS


@pytest.mark.parametrize("name", WITH_STATUS)
def test_documented_status_lines_are_real_output(name, capsys):
    lines = STATUS.findall(doc_text(name))
    assert lines
    for line in lines:
        approach = "bad" if line.startswith("FAIL") else "fixed"
        main(["verify", name, "--approach", approach])
        assert line in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("name", CASES)
def test_documented_percentages_and_decimals_appear_in_measurements(name):
    text = re.sub(r"\]\([^)]*\)", "]", doc_text(name))
    found = set()
    numbers(CASES[name].run()["measurements"], found)
    for claim in CLAIM.findall(text):
        digits = claim.rstrip("%").partition(".")[2]
        value = float(claim.rstrip("%"))
        assert any(round(item, len(digits)) == value for item in found), claim


@pytest.mark.parametrize("name", CASES)
def test_output_section_matches_cli_output(name, capsys):
    section = re.search(r"^## Output\n(.*?)(?=^## |\Z)", doc_text(name), re.M | re.S)
    assert section, "missing Output heading"
    block = re.search(r"```text\n(.*?)\n```", section.group(1), re.S)
    assert block, "missing text block under Output"
    assert main(["run", name]) == 0
    real = capsys.readouterr().out
    strip = lambda text: [line.rstrip() for line in text.strip().splitlines()]  # noqa: E731
    assert strip(block.group(1)) == strip(real)
