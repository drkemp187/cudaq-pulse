# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``viz.plot_schedule`` and ``viz.save_schedule`` draw what was scheduled."""

from __future__ import annotations

import re
import sys
from types import SimpleNamespace

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import InvalidValueError, viz

from tests._handles import Q
from tests._tools import import_module

matplotlib = import_module("matplotlib")
matplotlib.use("Agg")
plt = import_module("matplotlib.pyplot", "matplotlib")
_COLORS = {"drive": "#5b8c00", "readout": "#c2185b", "wait": "#b8bdc2"}


@pulse.kernel
def _two_lines(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    drive(d0, square(40, 0.1))
    wait(d1, 16)
    drive(d1, gaussian(40, 0.1, 10.0))
    sync(d0, r0)
    readout(r0, square(100, 0.05))


@pytest.fixture
def lowered():
    return _two_lines.lower(Q[0], Q[1])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _bars(ax):
    """(start, length, row, color) of each drawn event, sorted."""
    return sorted(
        (
            round(patch.get_x()),
            round(patch.get_width()),
            round(patch.get_y() + patch.get_height() / 2),
            matplotlib.colors.to_hex(patch.get_facecolor()),
        )
        for patch in ax.patches
    )


@pulse.kernel
def _back_to_back(q):
    d = get_drive_line(q)
    drive(d, gaussian(40, 0.1, 10.0))
    drive(d, gaussian(40, 0.1, 10.0))
    drive(d, gaussian(40, 0.1, 10.0))


def test_back_to_back_pulses_are_drawn_apart():
    lowered = _back_to_back.lower(Q[0])
    assert len(lowered.schedule) == 3
    end = max(e.start_cycles + e.duration_cycles for e in lowered.schedule)
    fig = viz.plot_schedule(lowered, figsize=(8, 2))
    fig.canvas.draw()
    (ax,) = fig.axes
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    (x0, y), (x1, _) = ax.transData.transform([(0, 0), (end, 0)])
    row = pixels[pixels.shape[0] - round(y), round(x0) + 2 : round(x1) - 2]
    green = (row[:, 1] > row[:, 0] + 20) & (row[:, 2] < 100)
    assert int(green[0]) + int(np.sum(green[1:] & ~green[:-1])) == 3


def test_each_line_is_a_row_and_each_event_a_bar(lowered):
    fig = viz.plot_schedule(lowered, title="two lines")
    (ax,) = fig.axes
    rows: dict[int, int] = {}
    for event in lowered.schedule:
        rows.setdefault(event.line, len(rows))
    assert len(rows) == 3
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "drive q0",
        "drive q1",
        "readout q0",
    ]
    expected = sorted(
        (e.start_cycles, e.duration_cycles, rows[e.line], _COLORS[e.kind]) for e in lowered.schedule
    )
    assert {kind for *_, kind in expected} == set(_COLORS.values())
    assert _bars(ax) == expected
    assert ax.get_title() == "two lines"
    assert ax.get_xlabel() == "Time (clock cycles)"
    end = max(e.start_cycles + e.duration_cycles for e in lowered.schedule)
    assert ax.get_xlim() == pytest.approx((-0.02 * end, 1.05 * end))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Drive", "Readout", "Wait"]


def test_a_schedule_list_plots_like_its_program(lowered):
    from_program = viz.plot_schedule(lowered).axes[0]
    from_list = viz.plot_schedule(list(lowered.schedule)).axes[0]
    assert _bars(from_list) == _bars(from_program)
    # A list of events carries no roles, so its labels stay "line N".
    assert [t.get_text() for t in from_list.get_yticklabels()] == [f"line {n}" for n in range(3)]
    assert [t.get_text() for t in from_program.get_yticklabels()] == [
        "drive q0",
        "drive q1",
        "readout q0",
    ]


def test_rows_are_in_line_order_even_when_the_later_line_plays_first():
    @pulse.kernel
    def k(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        drive(d1, square(40, 0.1))
        drive(d0, square(40, 0.1))

    (ax,) = viz.plot_schedule(k.lower(Q[0], Q[1])).axes
    assert [t.get_text() for t in ax.get_yticklabels()] == ["drive q0", "drive q1"]
    assert [row for _, _, row, _ in _bars(ax)] == [0, 1]


@pulse.kernel
def _ge_then_ef(q):
    ge = get_drive_line(q)
    ef = get_drive_line(q, line="ef")
    drive(ef, square(40, 0.1))
    drive(ge, square(40, 0.1))


@pulse.kernel
def _ef_then_ge(q):
    ef = get_drive_line(q, line="ef")
    ge = get_drive_line(q)
    drive(ge, square(40, 0.1))
    drive(ef, square(40, 0.1))


@pytest.mark.parametrize(
    ("kernel", "listed", "expected"),
    [
        (_ge_then_ef, "plain first", ["drive q0", "drive ef"]),
        (_ef_then_ge, "plain first", ["drive ef", "drive q0"]),
        (_ge_then_ef, "named first", ["drive q0", "drive ef"]),
        (_ef_then_ge, "named first", ["drive ef", "drive q0"]),
    ],
)
def test_each_line_of_a_qudit_with_a_named_line_is_labelled_by_its_own_line(
    kernel, listed, expected
):
    # Qudit 0 has a plain drive line and one named "ef": each row names its
    # own line, whichever the kernel takes first and the controller lists first.
    from cudaq_pulse.controller import DriveLine

    ef = DriveLine(0, name="ef", transition=(1, 2))
    lines = [0, ef] if listed == "plain first" else [ef, 0]
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=lines, readout_lines=[0])]
    )
    (ax,) = viz.plot_schedule(pulse.compile(kernel, control_system=control).lower(Q[0])).axes
    assert [t.get_text() for t in ax.get_yticklabels()] == expected


def test_an_empty_schedule_plots_an_empty_axis():
    (ax,) = viz.plot_schedule([]).axes
    assert len(ax.patches) == 0
    assert ax.get_xlim() == pytest.approx((-2.0, 105.0))


def test_an_unscheduled_event_is_an_error():
    event = SimpleNamespace(kind="wait", line=0, start_cycles=None, duration_cycles=None)
    with pytest.raises(InvalidValueError, match="not scheduled"):
        viz.plot_schedule([event])


def test_save_schedule_writes_the_image_and_closes_its_figure(lowered, tmp_path):
    before = plt.get_fignums()
    path = tmp_path / "schedule.png"
    viz.save_schedule(lowered, path, title="saved", figsize=(6, 2))
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert plt.get_fignums() == before
    svg = tmp_path / "schedule.svg"
    viz.save_schedule(lowered, str(svg))
    assert "<svg" in svg.read_text()
    with pytest.raises(TypeError):
        viz.save_schedule(lowered, path, dpi=300)  # type: ignore[call-arg]


def test_save_schedule_closes_its_figure_when_savefig_fails(lowered, tmp_path):
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        viz.save_schedule(lowered, tmp_path / "schedule.unknownext")
    assert plt.get_fignums() == before


def test_what_is_not_a_schedule_or_a_path_is_refused_before_matplotlib_loads(lowered, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(pulse.InvalidTypeError) as raised:
        viz.plot_schedule(3)  # type: ignore[arg-type]
    assert str(raised.value) == "plot_schedule() takes a scheduled kernel or its events, got int"
    with pytest.raises(pulse.InvalidTypeError) as raised:
        viz.save_schedule(lowered, 3)  # type: ignore[arg-type]
    assert str(raised.value) == "save_schedule(): path is a str or a path-like object, got int"


@pytest.mark.parametrize("figsize", [(0, 0), (-1, 4), (float("nan"), 4), "big", (14,)])
def test_a_figsize_that_is_not_two_positive_numbers_is_refused_before_matplotlib_loads(
    lowered, tmp_path, monkeypatch, figsize
):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    message = f"figsize is (width, height) in inches, two numbers greater than 0; got {figsize!r}"
    for plot in (
        lambda: viz.plot_schedule(lowered, figsize=figsize),
        lambda: viz.save_schedule(lowered, tmp_path / "schedule.png", figsize=figsize),
        lambda: lowered.timeline(figsize=figsize),
    ):
        with pytest.raises(InvalidValueError) as raised:
            plot()
        assert str(raised.value) == message


def test_timeline_takes_the_keywords_of_plot_schedule(lowered):
    fig = lowered.timeline(figsize=(6, 2), title="two lines")
    assert tuple(fig.get_size_inches()) == (6, 2)
    assert fig.axes[0].get_title() == "two lines"
    compiled = pulse.compile(_two_lines, quantum_system=Q[0].quantum_system)
    with pytest.raises(TypeError):
        lowered.timeline(dpi=100)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        compiled.timeline(dpi=100)  # type: ignore[call-arg]


@pytest.mark.parametrize("missing", ["matplotlib.patches", "matplotlib.pyplot"])
def test_plotting_without_matplotlib_names_the_viz_extra(lowered, monkeypatch, missing):
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match=re.escape("cudaq-pulse[viz]")) as raised:
        viz.plot_schedule(lowered)
    assert isinstance(raised.value.__cause__, ImportError)
