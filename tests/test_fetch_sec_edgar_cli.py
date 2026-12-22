"""Offline tests for the SEC EDGAR 8-K download CLI."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from scripts import fetch_sec_edgar_8k


@pytest.fixture
def fetcher(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the production fetcher with a fake.

    Args:
        monkeypatch: Pytest patching fixture.

    Returns:
        Fake fetcher recording calls to ``run``.
    """
    fake_class = MagicMock()
    monkeypatch.setattr(fetch_sec_edgar_8k, "SecEdgarFetcher", fake_class)
    return fake_class.build_default.return_value


def _run_cli(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    """Run the CLI entry point for one ticker.

    Args:
        monkeypatch: Pytest patching fixture.
        *arguments: Extra command-line arguments.
    """
    argv = ["fetch_sec_edgar_8k.py", "--tickers", "AAPL", *arguments]
    monkeypatch.setattr("sys.argv", argv)
    fetch_sec_edgar_8k.main()


@pytest.mark.parametrize(
    ("start", "end", "expected_start", "expected_end"),
    [
        ("2024-01-05", "2024-02-29", "2024-01-05", "2024-02-29"),
        ("2024-1-5", "2024-2-9", "2024-01-05", "2024-02-09"),
        ("2024-9-1", "2024-10-1", "2024-09-01", "2024-10-01"),
        ("2024-01-05", "2024-01-05", "2024-01-05", "2024-01-05"),
    ],
)
def test_dates_reach_fetcher_normalised(
    monkeypatch: pytest.MonkeyPatch,
    fetcher: MagicMock,
    start: str,
    end: str,
    expected_start: str,
    expected_end: str,
) -> None:
    """Valid dates are passed on as zero-padded ``YYYY-MM-DD`` strings."""
    _run_cli(monkeypatch, "--start-date", start, "--end-date", end)

    fetcher.run.assert_called_once_with(
        ["AAPL"], start_date=expected_start, end_date=expected_end, output_dir=None
    )


def test_omitted_dates_stay_none(
    monkeypatch: pytest.MonkeyPatch, fetcher: MagicMock
) -> None:
    """Omitted dates leave the configured timeframe defaults to the fetcher."""
    _run_cli(monkeypatch)

    fetcher.run.assert_called_once_with(
        ["AAPL"], start_date=None, end_date=None, output_dir=None
    )


@pytest.mark.parametrize("option", ["--start-date", "--end-date"])
@pytest.mark.parametrize(
    "value",
    ["20240105", "2024-02-30", "2023-02-29", "2024-W01-5", "2024-01-05T00:00", "x", ""],
)
def test_invalid_date_is_an_argparse_error(
    monkeypatch: pytest.MonkeyPatch,
    fetcher: MagicMock,
    capsys: pytest.CaptureFixture[str],
    option: str,
    value: str,
) -> None:
    """Anything but a real year-month-day date exits before fetching."""
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, option, value)

    assert exit_info.value.code == 2
    assert f"argument {option}: invalid date {value!r}" in capsys.readouterr().err
    fetcher.run.assert_not_called()


def test_start_after_end_is_an_argparse_error(
    monkeypatch: pytest.MonkeyPatch,
    fetcher: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A reversed window is rejected, comparing normalised dates."""
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "--start-date", "2024-10-1", "--end-date", "2024-9-1")

    assert exit_info.value.code == 2
    assert "2024-10-01 is after --end-date 2024-09-01" in capsys.readouterr().err
    fetcher.run.assert_not_called()


def test_defaults_to_universe_and_passes_output_dir(
    monkeypatch: pytest.MonkeyPatch, fetcher: MagicMock, tmp_path: Path
) -> None:
    """Without tickers the sorted universe is used; the output directory is kept."""
    monkeypatch.setattr(
        fetch_sec_edgar_8k, "load_universe_tickers", lambda: {"MSFT", "AAPL"}
    )
    monkeypatch.setattr("sys.argv", ["fetch", "--output-dir", str(tmp_path)])

    fetch_sec_edgar_8k.main()

    fetcher.run.assert_called_once_with(
        ["AAPL", "MSFT"], start_date=None, end_date=None, output_dir=tmp_path
    )
