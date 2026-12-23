# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

from pathlib import Path

from dse_research_utils.console.summary import (
    pipeline_summary,
    run_summary_panel,
)


def test_run_summary_panel_with_artefacts_dir(captured_console, tmp_path: Path):
    panel = run_summary_panel("Complete", artefacts_dir=tmp_path)
    captured_console.print(panel)
    output = captured_console.export_text()
    assert "Complete" in output
    assert str(tmp_path.resolve()) in output


def test_run_summary_panel_accepts_string_path(captured_console, tmp_path: Path):
    panel = run_summary_panel(artefacts_dir=str(tmp_path))
    captured_console.print(panel)
    output = captured_console.export_text()
    assert str(tmp_path.resolve()) in output


def test_run_summary_panel_extra_fields(captured_console):
    panel = run_summary_panel("Done", extra={"artifacts": 7, "duration": "2m 15s"})
    captured_console.print(panel)
    output = captured_console.export_text()
    assert "artifacts" in output
    assert "duration" in output


def test_pipeline_summary_renders_stages_and_total(captured_console):
    timings = {"prepare": 1.0, "fit": 3.0, "evaluate": 1.0}
    table = pipeline_summary(timings)
    captured_console.print(table)
    output = captured_console.export_text()
    assert "prepare" in output
    assert "fit" in output
    assert "evaluate" in output
    assert "Total" in output


def test_pipeline_summary_empty_timings(captured_console):
    table = pipeline_summary({})
    captured_console.print(table)
    output = captured_console.export_text()
    assert "Stage" in output
