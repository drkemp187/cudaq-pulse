# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop that shifts a tone's frequency every round, its first rounds'
shifts held back to a drive before the loop: both walks move the frequency
and the phase on in closed form, so 1e8 rounds lower and export without
walking the rounds out."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES

from tests._handles import ladder_target

_NO_TONE_CHANGES = ["play", "readout", "wait", "sync", "branch", "loop"]
_SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]


def _source(rounds: int, tones: int, nested: bool) -> str:
    """*tones* detuned tones, the i-th driven for 12 + 65 i cycles before a
    kept loop of *rounds* rounds (inside a loop of 3 when *nested*) that
    waits 13 cycles on another line and shifts each tone by 1 kHz; after it
    each tone's phase is shifted and it drives once more."""
    lines = ["def kern(qs):", f"    d = [get_drive_line(qs[i]) for i in range({tones + 1})]"]
    lines += [f"    shift_frequency(d[{i}].tone, {1e5 + 1e3 * i!r})" for i in range(tones)]
    lines += [f"    drive(d[{i}], square({12 + 65 * i}, 0.05))" for i in range(tones)]
    pad = "    "
    if nested:
        lines.append("    for _ in range(3):")
        pad = "        "
    lines.append(f"{pad}for _ in range({rounds}):")
    lines.append(f"{pad}    wait(d[{tones}], 13)")
    lines += [f"{pad}    shift_frequency(d[{i}].tone, 1000.0)" for i in range(tones)]
    if nested:
        lines.append(f"{pad}drive(d[{tones}], square(4, 0.1))")
    lines.append("    sync(*d)")
    for i in range(tones):
        lines.append(f"    shift_phase(d[{i}].tone, 0.5)")
        lines.append(f"    wait(d[{i}], {5 + 3 * i})")
        lines.append(f"    drive(d[{i}], square(4, 0.1))")
    return "\n".join(lines) + "\n"


def _lowered(rounds, tones, nested=False, schedule="asap", supports=None):
    scope: dict = {}
    exec(_source(rounds, tones, nested), scope)  # noqa: S102
    target = ladder_target(tones + 1, clock_ghz=1.0)
    lines = list(range(tones + 1))
    return pulse.compile(
        pulse.kernel(scope["kern"], unroll_threshold=0),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=lines, supports=supports)]
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=schedule,
    ).lower(target.qudits[: tones + 1])


def _plays(events, out):
    for e in events:
        if e["kind"] == "loop":
            _plays(e["body"], out)
        elif e["kind"] == "play":
            out.append(e)
    return out


def _events(events):
    return sum(1 + (_events(e["body"]) if e["kind"] == "loop" else 0) for e in events)


def _finals(lowered, tones, version):
    """The frequency and phase of each tone's last drive."""
    if version == 1:
        drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
        return [
            (e.get("frequency_hz", e.get("frequency")), e["phase_rad"]) for e in drives[-tones:]
        ]
    plays = _plays(lowered.export_to_controller(version=2)["events"], [])
    tones_played = [p["tones"][0] for p in plays[-tones:]]
    return [(t.get("frequency_hz", t.get("frequency")), t["phase_rad"]) for t in tones_played]


def _same_phase(a, b):
    return math.remainder(a - b, 2 * math.pi) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize(("tones", "nested"), [(1, False), (8, False), (1, True), (2, True)])
def test_frequency_shifts_held_back_in_the_first_rounds_move_on_in_closed_form(
    tones, nested, schedule
):
    # The shifts of the first rounds take effect at the end of the drive
    # before the loop; from there each round retunes every tone by 1 kHz
    # one period after the one before. The final drives play at the
    # frequency and phase version=1 gives them, on both controllers.
    for rounds in (300, 2000):
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _lowered(rounds, tones, nested, schedule, supports)
            two = _finals(lowered, tones, 2)
            one = _finals(lowered, tones, 1)
            for (f2, p2), (f1, p1) in zip(two, one, strict=True):
                assert f2 == pytest.approx(f1, rel=1e-12)
                assert p2 is not None
                assert _same_phase(p2, p1)


@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize(("tones", "nested"), [(1, False), (8, False), (1, True)])
def test_a_loop_of_1e8_rounds_that_shifts_a_held_back_frequency_lowers_and_exports_at_once(
    tones, nested, schedule
):
    # lower() refused this past about 4 million events, and version=2 wrote
    # the rounds out: both now move the frequency on by 1 kHz a round and
    # the phase by a turn that grows by as much each round, so the export
    # has as many events at 1e7 and 1e8 rounds as at 2000.
    counts = {}
    for rounds in (2000, 10_000_000, 100_000_000):
        for supports in (None, _NO_TONE_CHANGES):
            lowered = _lowered(rounds, tones, nested, schedule, supports)
            counts[rounds] = _events(lowered.export_to_controller(version=2)["events"])
            finals = _finals(lowered, tones, 2)
            assert all(phase is not None for _, phase in finals)
            if rounds == 2000:
                start = [f for f, _ in finals]
            else:
                # Every round past 2000 shifts each tone by 1 kHz more.
                shifts = (3 if nested else 1) * (rounds - 2000)
                assert [f for f, _ in finals] == pytest.approx(
                    [f + 1000.0 * shifts for f in start], rel=1e-12
                )
    assert counts[100_000_000] == counts[10_000_000] == counts[2000]
