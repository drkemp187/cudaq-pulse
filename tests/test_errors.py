# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The error classes: what each is caught as, how it prints, and that it
survives pickling."""

import pickle
import re
import warnings

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.backends import BackendNotFoundError
from cudaq_pulse.kernel._bytecode_normalize import UnsupportedInterpreterError
from cudaq_pulse.kernel.ir_builder import SymbolicValueError
from cudaq_pulse.quantum_systems import UnknownQuantumSystemError
from cudaq_pulse.runtime import GpuRuntimeError

CAUGHT_AS = [
    (pulse.InvalidValueError, ValueError),
    (pulse.InvalidTypeError, TypeError),
    (pulse.NotFoundError, KeyError),
    (pulse.NotFoundError, LookupError),
    (pulse.IndexOutOfRangeError, IndexError),
    (pulse.IndexOutOfRangeError, LookupError),
    (pulse.UnsupportedError, NotImplementedError),
    (pulse.UnsupportedError, RuntimeError),
    (pulse.CompilationError, RuntimeError),
    (pulse.TimingError, pulse.CompilationError),
    (pulse.TimingError, RuntimeError),
    (pulse.ExecutionError, RuntimeError),
    (pulse.InternalError, RuntimeError),
    (pulse.QuantumSystemDefinitionError, ValueError),
    (UnknownQuantumSystemError, pulse.NotFoundError),
    (UnknownQuantumSystemError, LookupError),
    (BackendNotFoundError, pulse.NotFoundError),
    (UnsupportedInterpreterError, pulse.UnsupportedError),
    (UnsupportedInterpreterError, RuntimeError),
    (GpuRuntimeError, pulse.ExecutionError),
    (GpuRuntimeError, RuntimeError),
]


@pytest.mark.parametrize(("cls", "base"), CAUGHT_AS, ids=lambda c: c.__name__)
def test_each_error_is_caught_as_its_builtin_kind(cls, base):
    with pytest.raises(base):
        raise cls("message")
    assert issubclass(cls, pulse.PulseError)


def test_the_value_and_type_errors_are_separate():
    assert not issubclass(pulse.InvalidValueError, TypeError)
    assert not issubclass(pulse.InvalidTypeError, ValueError)


def test_a_not_found_error_prints_without_quotes():
    error = pulse.NotFoundError("no calibration value 'q0.freq'")
    assert str(error) == "no calibration value 'q0.freq'"
    assert (
        str(UnknownQuantumSystemError("no registered quantum system 'x'"))
        == "no registered quantum system 'x'"
    )


def test_problems_are_listed_after_the_message():
    error = pulse.InvalidValueError(
        "2 problems in the options",
        problems=[
            pulse.Problem("must be positive", path="shots_count", value=0),
            pulse.Problem("x"),
        ],
    )
    assert str(error) == "2 problems in the options:\n  shots_count: must be positive\n  x"
    assert error.problems[0].value == 0


def test_only_the_first_ten_problems_are_shown():
    problems = [pulse.Problem(f"problem {i}") for i in range(13)]
    error = pulse.CompilationError("13 problems", problems=problems)
    lines = str(error).splitlines()
    assert lines[1:] == [f"  problem {i}" for i in range(10)] + ["  ... and 3 more"]
    assert len(error.problems) == 13


def test_an_error_without_problems_has_an_empty_tuple_and_no_location():
    error = pulse.ExecutionError("failed")
    assert error.problems == ()
    assert error.location is None
    assert str(error) == "failed"


def test_a_problem_prints_its_location_path_and_fix():
    problem = pulse.Problem(
        "must be positive",
        path="shots_count",
        fix="pass shots_count=1000",
        file="run.json",
        line=3,
        column=7,
    )
    assert str(problem) == "run.json:3:7: shots_count: must be positive; pass shots_count=1000"
    assert str(pulse.Problem("bad", file="f.json")) == "f.json: bad"
    assert pulse.Problem("bad").value is pulse.Problem.UNSET


ALL = [
    pulse.InvalidValueError,
    pulse.InvalidTypeError,
    pulse.NotFoundError,
    pulse.IndexOutOfRangeError,
    pulse.UnsupportedError,
    pulse.CompilationError,
    pulse.TimingError,
    pulse.ExecutionError,
    pulse.InternalError,
    pulse.QuantumSystemDefinitionError,
    UnknownQuantumSystemError,
    BackendNotFoundError,
    UnsupportedInterpreterError,
    GpuRuntimeError,
]


@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.__name__)
def test_each_error_survives_pickling_with_its_problems(cls):
    problem = pulse.Problem("must be positive", path="shots_count", value=0, line=2)
    error = cls("1 problem", problems=[problem])
    copy = pickle.loads(pickle.dumps(error))
    assert type(copy) is cls
    assert str(copy) == str(error)
    assert copy.problems == (problem,)
    assert copy.problems[0].value == 0


def test_unset_survives_pickling_as_itself():
    problem = pickle.loads(pickle.dumps(pulse.Problem("x")))
    assert problem.value is pulse.Problem.UNSET


def test_a_symbolic_value_error_survives_pickling():
    error = SymbolicValueError("needs the value of 'theta'", ("theta",), "int()")
    copy = pickle.loads(pickle.dumps(error))
    assert (str(copy), copy.names, copy.operation) == (str(error), ("theta",), "int()")


def test_an_internal_error_asks_for_a_report():
    error = pulse.InternalError("the slot table is empty")
    text = str(error)
    assert text.startswith("the slot table is empty; this is a bug in cudaq-pulse ")
    assert text.endswith(
        "; please report it at https://github.com/NVIDIA/cudaq-pulse/issues "
        "with the kernel that raised it"
    )
    assert str(pickle.loads(pickle.dumps(error))) == text


def test_library_errors_are_pulse_errors_of_their_kind():
    from cudaq_pulse.classical import emulation
    from cudaq_pulse.quantum_systems import Calibration, transmon_lattice

    with pytest.raises(pulse.NotFoundError, match="no calibration 'missing'"):
        Calibration.load("missing")
    with pytest.raises(pulse.InvalidValueError, match="qudit_count must be >= 1"):
        transmon_lattice(0)
    with pytest.raises(pulse.InvalidTypeError, match="qudit_count must be an int"):
        transmon_lattice(True)
    with pytest.raises(pulse.UnsupportedError, match="not available yet"):
        emulation.device_call_text(None)
    with pytest.raises(pulse.CompilationError, match="inside a @cudaq_pulse.kernel"):
        pulse.ops.wait(None, 4)

    @pulse.kernel
    def empty():
        pass

    with pytest.raises(pulse.InvalidValueError, match="Did you mean 'fuse_pulses'"):
        pulse.compile(empty, passes=("fuse_pulse",))
    with pytest.raises(pulse.InvalidValueError, match="not the string 'verify'"):
        pulse.compile(empty, passes="verify")


@pytest.mark.parametrize("count", [True, 1.5, "3"], ids=["bool", "float", "str"])
def test_transmon_lattice_refuses_non_int_qudit_counts(count):
    from cudaq_pulse.quantum_systems import transmon_lattice

    with pytest.raises(pulse.InvalidTypeError) as caught:
        transmon_lattice(count)
    assert str(caught.value) == f"qudit_count must be an int, got {count!r}"


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("base_frequency_hz", "5e9"),
        ("frequency_range_hz", "100e6"),
        ("frequency_range_hz", None),
        ("base_frequency_hz", True),
        ("frequency_range_hz", [100e6]),
    ],
)
def test_transmon_lattice_refuses_frequencies_that_are_not_numbers(argument, value):
    from cudaq_pulse.quantum_systems import transmon_lattice

    with pytest.raises(pulse.InvalidTypeError) as caught:
        transmon_lattice(3, **{argument: value})
    assert str(caught.value) == f"{argument} must be a number of Hz, got {value!r}"


def test_transmon_lattice_accepts_int_float_and_numpy_frequencies():
    import numpy as np
    from cudaq_pulse.quantum_systems import transmon_lattice

    expected = transmon_lattice(3).frequencies
    for base, spread in (
        (5_000_000_000, 100_000_000),
        (5.0e9, 100e6),
        (np.float64(5e9), np.float64(1e8)),
    ):
        assert (
            transmon_lattice(3, base_frequency_hz=base, frequency_range_hz=spread).frequencies
            == expected
        )


def test_transmon_lattice_leaves_a_nan_frequency_to_the_system_checks():
    from cudaq_pulse.quantum_systems import transmon_lattice

    with pytest.raises(
        pulse.QuantumSystemDefinitionError,
        match=r"qudits\[0\]\.frequency_hz: nan is not a positive",
    ):
        transmon_lattice(3, base_frequency_hz=float("nan"))


def test_transmon_lattice_accepts_numpy_integers():
    import numpy as np
    from cudaq_pulse.quantum_systems import transmon_lattice

    assert transmon_lattice(np.int64(2)).name == transmon_lattice(2).name


def _plain(q):
    pass


@pulse.kernel
def takes_a_float(q, a: float):
    d = get_drive_line(q)
    drive(d, square(8, a))


@pulse.kernel
def on_a_qudit(qudit):
    drive(get_drive_line(qudit), square(20 * pulse.ns, 0.1))


@pulse.kernel
def on_any_qudit(qudit: pulse.Qudit):
    drive(get_drive_line(qudit), square(20 * pulse.ns, 0.1))


def _lower_with_a_str():
    takes_a_float.lower(pulse.quantum_system("transmon_lattice:1").qudits[0], "x")


@pytest.mark.parametrize(
    ("call", "cache_size_env", "error", "message"),
    [
        (
            lambda: pulse.compile(_plain),
            None,
            pulse.InvalidTypeError,
            "compile() expects a @cudaq_pulse.kernel, got function",
        ),
        (
            lambda: pulse.kernel(3),
            None,
            pulse.InvalidTypeError,
            "@kernel expects a function, got int",
        ),
        (
            lambda: pulse.kernel(cache_size=0)(_plain),
            None,
            pulse.InvalidValueError,
            "cache_size must be a positive integer, got 0",
        ),
        (
            lambda: pulse.kernel(_plain),
            "abc",
            pulse.InvalidValueError,
            "CUDAQ_PULSE_CACHE_SIZE must be a positive integer, got 'abc'",
        ),
        (
            _lower_with_a_str,
            None,
            pulse.InvalidTypeError,
            "takes_a_float(): argument 'a' must be a real number, not str",
        ),
        (
            lambda: pulse.compile(on_a_qudit).mlir(),
            None,
            pulse.InvalidTypeError,
            "on_a_qudit() is specialized on qudit; inspect one specialization with .lower(...)",
        ),
        (
            lambda: pulse.compile(
                on_any_qudit, quantum_system=pulse.quantum_system("transmon_lattice:1")
            ).mlir(),
            None,
            pulse.InvalidTypeError,
            "on_any_qudit() is built for the qudits and list lengths each call passes; "
            "inspect one specialization with .lower(...)",
        ),
    ],
    ids=[
        "compile-not-a-kernel",
        "kernel-not-a-function",
        "cache-size",
        "cache-size-env",
        "float",
        "compiled-view-specialized",
        "compiled-view-placed",
    ],
)
def test_the_kernel_api_raises_pulse_errors_of_the_built_in_class(
    call, cache_size_env, error, message, monkeypatch
):
    if cache_size_env is not None:
        monkeypatch.setenv("CUDAQ_PULSE_CACHE_SIZE", cache_size_env)
    with pytest.raises(error, match=f"^{re.escape(message)}$"):
        call()


# The modules that still raise built-in errors, and how many; every other
# module raises library errors only.
BUILTIN_RAISES = {
    "_loops.py": 1,
    "compiler.py": 12,
    "controller.py": 1,
}


def test_only_known_modules_raise_builtin_errors():
    import re
    from pathlib import Path

    raise_builtin = re.compile(
        r"\braise (ValueError|TypeError|KeyError|RuntimeError|FileNotFoundError|"
        r"NotImplementedError)\("
    )
    root = Path(pulse.__file__).parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        count = len(raise_builtin.findall(path.read_text()))
        if count:
            found[path.relative_to(root).as_posix()] = count
    assert found == BUILTIN_RAISES


def test_the_specialization_warning_is_a_pulse_warning_and_a_runtime_warning():
    from tests._handles import Q

    @pulse.kernel
    def k(q, x: float):
        d = get_drive_line(q)
        drive(d, square(int(x), 0.1))

    with pytest.warns(pulse.PulseWarning, match="float argument 'x'") as record:
        pulse.compile(k).lower(Q[0], 8.0)
    assert issubclass(record[0].category, RuntimeWarning)


def test_pulse_warnings_can_be_made_errors_at_once():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=pulse.PulseWarning)
        with pytest.raises(pulse.UpgradeNotice):
            warnings.warn("use the newer format", pulse.UpgradeNotice, stacklevel=1)


def test_threads_that_make_a_problem_first_each_make_one():
    # Problem (and its subclasses) become the dataclass when first used. A
    # thread that makes one while another makes the class the dataclass
    # waits for it, and never finds the class between the two (on a
    # free-threaded CPython, without the GIL, they run at once).
    import subprocess
    import sys

    code = (
        "import threading\n"
        "from cudaq_pulse._errors import Problem\n"
        "class Note(Problem):\n"
        "    pass\n"
        "start = threading.Barrier(16)\n"
        "failed = []\n"
        "def make(i):\n"
        "    start.wait()\n"
        "    try:\n"
        "        made = (Note if i % 2 else Problem)('wrong', path=f'p{i}')\n"
        "        assert made.path == f'p{i}' and str(made) == f'p{i}: wrong'\n"
        "    except Exception as error:\n"
        "        failed.append(repr(error))\n"
        "threads = [threading.Thread(target=make, args=(i,)) for i in range(16)]\n"
        "for t in threads: t.start()\n"
        "for t in threads: t.join()\n"
        "print(failed)\n"
    )
    for _ in range(8):
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"
