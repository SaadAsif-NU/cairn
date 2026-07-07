"""Tests for the (Day 1) command line stub."""

from __future__ import annotations

import pytest

from cairn import __version__
from cairn.cli import main


def test_runs_and_reports_version(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main([]) == 0
    assert __version__ in capsys.readouterr().out


def test_version_flag(capsys) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
