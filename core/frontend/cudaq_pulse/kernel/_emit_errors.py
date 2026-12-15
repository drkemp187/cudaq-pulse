# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tracer's errors that take more than a line to word, and the note
of kernel source lines an error carries, loaded only when one is raised.
"""

from __future__ import annotations

import linecache
import types
from typing import Any

from .._errors import _closest
from ._emitter import (
    _LINE_TYPES,
    _OPERAND_TYPES,
    _QUDIT,
    _TONE,
    _TYPE_WORDS,
    _WAVEFORM,
    _WAVEFORMS,
    _describe,
    _find_choice,
    _Loop,
    _parameter_names,
    _unrolled_loops,
    _widest,
)
from .ir_builder import KERNEL_OPS, OP_TABLE, CompilationError, IRValue, SymbolicValueError

# Names of operations in other pulse-programming tools, and the kernel
# operation each one is written as here. ``unknown`` is only reached when
# nothing in the kernel's scope defines the name.
_OTHER_TOOLS_OPS = {
    "play": "the kernel operation is drive(line, waveform)",
    "delay": "the kernel operation is wait(line, duration)",
    "barrier": "the kernel operation is sync(line, ...)",
    "measure": "the kernel operation is readout(line, waveform)",
}


def unknown(
    message: str, code: str, name: str, candidates: Any, call: bool = False
) -> CompilationError:
    """The error *message* for *name*, with ``did you mean`` the closest of
    *candidates* when one is close. A bare ``round_duration`` call is not one
    of those names: the fix says to write ``pulse.round_duration(...)``."""
    if name == "expectation" and call:
        # The statement is a name of cudaq_pulse.ops a kernel imports.
        return CompilationError(
            f"{message}: expectation() is imported, as in from cudaq_pulse.ops import expectation",
            code=code,
        )
    if call and name in _OTHER_TOOLS_OPS:
        return CompilationError(message, code=code, fix=_OTHER_TOOLS_OPS[name])
    if call and name == "round_duration":
        return CompilationError(
            message,
            code=code,
            fix="write pulse.round_duration(...); it is not a bare name in a kernel",
        )
    names = [c for c in dict.fromkeys(candidates) if isinstance(c, str) and not c.startswith("__")]
    close = _closest(name, names)
    if close is None:
        return CompilationError(message, code=code)
    fix = f"did you mean {close}()?" if call else f"did you mean {close!r}?"
    return CompilationError(message, code=code, fix=fix, did_you_mean=close, misspelled=name)


def attribute_error(obj: Any, attr: str) -> CompilationError:
    """The error for ``obj.attr`` when *obj* has no attribute *attr*."""
    code = "unknown_attribute"
    if isinstance(obj, types.ModuleType):
        module = obj.__name__
        if module.split(".")[0] == "cudaq_pulse" and attr in KERNEL_OPS:
            return CompilationError(
                f"module {module!r} has no attribute {attr!r}: the kernel language is in "
                "cudaq_pulse.ops",
                code=code,
                fix=f"write {attr}(...) or cudaq_pulse.ops.{attr}(...)",
            )
        return unknown(
            f"cannot resolve attribute {attr!r} on module {module!r}", code, attr, dir(obj)
        )
    if type(obj).__qualname__ == "_Choice":
        from ._chosen_numbers import no_attribute

        return no_attribute(obj, attr)
    try:
        names = dir(obj)
    except Exception:  # a broken __dir__ only loses the suggestion
        names = []
    return unknown(f"cannot resolve attribute {attr!r} on {type(obj).__name__}", code, attr, names)


def _qudit_name(local_vars: dict[str, Any], qudit: IRValue) -> str | None:
    """The name *local_vars* give *qudit*: ``"qs[1]"`` for an element of a
    list of qudits, else the first name bound to it."""
    for name, value in local_vars.items():
        if isinstance(value, list):
            for i, item in enumerate(value):
                if item is qudit:
                    return f"{name}[{i}]"
    for name, value in local_vars.items():
        if value is qudit and not name.startswith("."):
            return name
    return None


def qudit_attribute_error(
    local_vars: dict[str, Any], qudit: IRValue, attr: str
) -> CompilationError:
    """The error for reading attribute *attr* of *qudit* while tracing."""
    name = _qudit_name(local_vars, qudit)
    if name is None or "[" not in name:
        where = "a qudit" if name is None else f"qudit {name!r}"
        handle = "q" if name is None else name
        example = f"value: float, called with TABLE[{handle}.{attr}]"
    else:
        where = f"qudit {name!r}"
        register = name.split("[")[0]
        example = f"values: list[float], called with [TABLE[q.{attr}] for q in {register}]"
    return CompilationError(
        f"cannot read .{attr} of {where} while the kernel is traced: in a kernel a qudit "
        "is a value of the program, not a handle. Look the value up on the host and pass "
        f"it in as a parameter, e.g. {example}",
        code="unknown_attribute",
    )


def operand_error(fname: str, call_args: list[Any]) -> CompilationError:
    """The error for the first operand of *fname* that is not of its type."""
    index, want = 0, _OPERAND_TYPES[fname][0]
    for index, (v, want) in enumerate(zip(call_args, _OPERAND_TYPES[fname], strict=False)):  # noqa: B007
        if v.__class__ is not IRValue or v.vtype not in want:
            break
    value = call_args[index]
    # Once a kernel of the process has fetched a coupling line or a move
    # line, a wait takes one too; its message stays the one of the lines
    # every kernel has.
    if "coupling_line" in want or "move_line" in want:
        want = _LINE_TYPES
    wanted = " or ".join(_TYPE_WORDS[t] for t in want)
    message = f"{fname}(): argument {index + 1} must be a {wanted}, got {_describe(value)}"
    vtype = value.vtype if value.__class__ is IRValue else None
    line_op = fname in ("drive", "readout", "probe")
    fix = ""
    if line_op and index == 0 and vtype == "tone":
        fix = (
            f"the line comes first and the tone by keyword: {fname}(line, waveform) "
            f"or {fname}(line, waveform, tone=tone)"
        )
    elif line_op and index == 0 and vtype == "waveform":
        fix = f"the line comes first: {fname}(line, waveform)"
    elif line_op and index == 2 and vtype in _LINE_TYPES:
        fix = f"pass a tone, such as line.tone, not a line: {fname}(line, waveform, tone=tone)"
    elif line_op and vtype in _LINE_TYPES:
        fix = "drive() takes a drive line and readout() a readout line"
    elif vtype == "qref" and want in (
        ("drive_line",),
        ("readout_line",),
        _LINE_TYPES,
    ):
        getter = "get_readout_line" if want == ("readout_line",) else "get_drive_line"
        fix = f"pass a line of the qudit, such as {getter}(q)"
    elif want is _TONE and vtype in _LINE_TYPES:
        fix = f"pass the line's tone: {fname}(line.tone, ...)"
    elif fname == "wf_scale":
        fix = "call it as wf_scale(waveform, scalar)"
    elif want is _WAVEFORM and vtype is None:
        fix = "pass a waveform such as square(duration, amplitude)"
    elif want is _QUDIT and vtype is None:
        from .._device import Qudit

        if isinstance(value, Qudit):
            message = (
                f"{fname}(): argument {index + 1} is a qudit handle that reached the kernel "
                "inside a list"
            )
            fix = (
                "pass qudits as separate arguments, *qudits, or a Register "
                "(qs.qudits[0:4]), not a list or tuple"
            )
        else:
            fix = "pass one of the kernel's qudit arguments"
    return CompilationError(message, code="wrong_argument", fix=fix)


# The waveform constructors whose wrong arguments name their parameters.
_WAVEFORM_CONSTRUCTORS = _WAVEFORMS - {"custom"}


def arity_error(
    fname: str, value_count: int, params: tuple[str, ...], count: int
) -> CompilationError:
    """The error for op *fname*, which takes *value_count* values and the
    attributes *params*, given *count* positional arguments."""
    if fname in _WAVEFORM_CONSTRUCTORS:
        return waveform_arity_error(fname, params, count)
    return CompilationError(
        f"{fname}: expected {value_count + len(params)} args, got {count}",
        code="wrong_argument",
    )


def bind_error(fn: Any, kwargs: dict[str, Any], error: TypeError) -> CompilationError:
    """The error for a call of *fn* whose arguments Python does not bind
    (*error*): for a waveform constructor, its first unknown keyword, with
    the closest of its parameters."""
    name = getattr(fn, "__name__", fn)
    if name in _WAVEFORM_CONSTRUCTORS:
        from .. import ops

        if getattr(ops, name) is fn:
            unknown = unexpected_keyword(name, OP_TABLE[name][1], kwargs)
            if unknown is not None:
                return unknown
    return CompilationError(f"{name}: {error}", code="wrong_argument")


def waveform_arity_error(fname: str, params: tuple[str, ...], count: int) -> CompilationError:
    """The error for waveform *fname* given *count* positional arguments: its
    call form, and the parameters missing or how many are extra."""
    message = f"{fname}({', '.join(params)}) takes {len(params)} arguments, got {count}"
    missing = params[count:]
    if missing:
        names = " and ".join((", ".join(missing[:-1]), missing[-1])) if missing[1:] else missing[0]
        message += f": {names} {'are' if missing[1:] else 'is'} missing"
    return CompilationError(message, code="wrong_argument")


def unexpected_keyword(
    fname: str, params: tuple[str, ...], kwargs: dict[str, Any]
) -> CompilationError | None:
    """The error for the first keyword of *kwargs* that waveform *fname* does
    not take, with the closest of its *params*; None when it takes them all."""
    for key in kwargs:
        if key not in params:
            message = f"{fname}() got an unexpected keyword argument {key!r}"
            close = _closest(key, list(params))
            if close is None:
                return CompilationError(message, code="wrong_argument")
            return CompilationError(
                message,
                code="wrong_argument",
                fix=f"did you mean {close!r}?",
                did_you_mean=close,
                misspelled=key,
            )
    return None


def line_op_arity_error(fname: str, count: int) -> CompilationError:
    """The error for *fname* (drive or readout) given *count* positional arguments."""
    message = (
        f"{fname}() takes a line and a waveform, and a tone only by keyword: "
        f"{fname}(line, waveform) runs on the line's own tone, line.tone, and "
        f"{fname}(line, waveform, tone=tone) on another; got {count} positional "
        f"argument{'' if count == 1 else 's'}"
    )
    return CompilationError(message, code="wrong_argument")


def compiled_kernel_call(compiled: Any) -> CompilationError:
    """The error for calling *compiled*, what ``cudaq_pulse.compile`` returns,
    in a kernel."""
    name = compiled.kernel.__name__
    return CompilationError(
        f"a compiled kernel, cudaq_pulse.compile({name}), runs from Python and is not "
        f"called in a kernel; call the kernel itself, {name}(...)",
        code="unsupported_construct",
    )


def no_broadcast_line(count: int) -> CompilationError:
    """The error for ``get_drive_line`` given *count* qudits when the control
    system has no broadcast drive line."""
    return CompilationError(
        f"get_drive_line() got {count} qudits: several qudits name a broadcast drive "
        "line, which reaches all of them with one tone, and the control system this "
        "kernel is compiled for has none",
        code="control_system",
        fix="declare the line, as DriveLine([0, 1, 2], broadcast=True) in the "
        "controller's drive_lines, or get each qudit's own line with get_drive_line(q)",
    )


# The operators an operand error does not name: comparisons, bit
# operators and the in-place forms.
_OPERATORS = {
    "lt": "<",
    "le": "<=",
    "eq": "==",
    "ne": "!=",
    "gt": ">",
    "ge": ">=",
    "and_": "&",
    "or_": "|",
    "xor": "^",
    "iadd": "+=",
    "isub": "-=",
    "imul": "*=",
    "itruediv": "/=",
    "ifloordiv": "//=",
    "imod": "%=",
    "ipow": "**=",
    "ilshift": "<<=",
    "irshift": ">>=",
    "imatmul": "@=",
    "iand": "&=",
    "ior": "|=",
    "ixor": "^=",
}


def refused_operation(
    error: Exception, fn: Any, operands: tuple[Any, Any] | None
) -> CompilationError | None:
    """The error for the operator *fn* that the trace evaluated on values
    it knows and Python refused with *error*, an ArithmeticError or a
    ValueError (a division by zero, a result no float holds); None for
    any other error, and for one cudaq-pulse raised itself. *operands*
    are those of a binary operator or a comparison; a unary operator's
    is read from the call that raised."""
    from .._errors import PulseError
    from ._conditions import _SYMBOLS

    if not isinstance(error, (ArithmeticError, ValueError)) or isinstance(error, PulseError):
        return None
    name = getattr(fn, "__name__", "")
    symbol = _SYMBOLS.get(name) or _OPERATORS.get(name) or name or "an operator"
    if operands is not None:
        written = f"{_operand(operands[0])} {symbol} {_operand(operands[1])}"
    else:
        # The operand is the first argument of the method Python called.
        trace = error.__traceback__
        frame = None if trace is None or trace.tb_next is None else trace.tb_next.tb_frame
        if frame is not None and frame.f_code.co_argcount:
            written = f"{symbol}{_operand(frame.f_locals.get(frame.f_code.co_varnames[0]))}"
        else:
            written = f"`{symbol}` of a value"
    return CompilationError(f"failed to evaluate {written}: {error}", code="python_error")


_LONGEST_OPERAND = 60


# An operand in refused_operation's message, at most _LONGEST_OPERAND
# characters and a note of what was cut: an int of hundreds of digits, a
# long string. Naming it never raises: a value whose repr does is named
# by its type.
def _operand(value: Any) -> str:
    from ._conditions import _text

    try:
        text = _text(value)
    except Exception:
        return f"<{type(value).__name__}>"
    if len(text) <= _LONGEST_OPERAND:
        return text
    if value.__class__ is int:
        return f"{text[:8]}... ({len(text.lstrip('-'))} digits)"
    return f"{text[:40]}... ({len(text)} characters)"


def not_finite(description: str, value: Any) -> CompilationError:
    """The error for *value*, a number no float holds (an int above about
    1.8e308), where the pulse op argument *description* takes a float."""
    return CompilationError(
        f"{description} must be a number a float holds, got {_operand(value)}",
        code="wrong_argument",
    )


def range_error(args: list[Any]) -> CompilationError:
    choice = _find_choice(args)
    if choice is not None:
        return CompilationError(
            f"a range() bound is {choice.origin}, which is known only when the program runs",
            code="runtime_value",
            fix="loop inside each arm of the if instead",
        )
    names = sorted({n for a in args for n in _parameter_names(a)})
    if names:
        return SymbolicValueError(
            "range() bound depends on kernel parameter "
            + ", ".join(repr(n) for n in names)
            + "; a float parameter stays symbolic, so annotate it as int to "
            "specialize the kernel on its value",
            tuple(names),
            "a range() bound",
        )
    kinds = ", ".join(_kind(a) for a in args)
    return CompilationError(
        f"range() bounds must be integers known at compile time; got ({kinds})",
        code="wrong_argument",
    )


# What a range() bound is, for range_error: a pulse value by what it is.
def _kind(value: Any) -> str:
    from ._conditions import got, pulse_value

    return type(value).__name__ if pulse_value((value,)) is None else got(value)


# Python's functions of one number: given a pulse value alone, the
# TypeError they raise is about that value.
_OF_ONE_NUMBER = (int, float, complex, abs, round, len)


def call_error(
    fn: Any, fname: str, args: list[Any], kwargs: Any, error: Exception
) -> CompilationError:
    """The error for the Python call ``fname(*args)`` that raised *error*
    while the kernel traced. A pulse value among *args* is named by what it
    is. The message is Python's own unless the error is that value's: a
    measurement result passed as an argument, as before, or a pulse value
    passed alone to a function of one number, which says what it is not."""
    from ._conditions import _BRANCH_ON_IT, measured, measurement_operand_error, pulse_value, quoted

    if any(a.__class__ is IRValue and a.vtype == "measurement" for a in args):
        return measurement_operand_error(f"{fname}()")
    if (
        error.__class__ is TypeError
        and len(args) == 1
        and not kwargs
        and pulse_value(args) is args[0]
        and (any(fn is f for f in _OF_ONE_NUMBER) or getattr(fn, "__module__", None) == "math")
    ):
        if measured(args[0]):
            return CompilationError(
                f"cannot trace {fname}() of {quoted(args[0])}: a measurement result is known "
                "only when the program runs",
                code="python_error",
                fix=_BRANCH_ON_IT,
            )
        return CompilationError(
            f"cannot trace {fname}() of {_describe(args[0])}: {_describe(args[0])} is not a number",
            code="python_error",
        )
    # Python's message, with an argument it prints named as above.
    said = str(error)
    for a in args:
        if pulse_value((a,)) is not None:
            said = said.replace(repr(a), quoted(a))
    return CompilationError(
        f"failed to evaluate {fname}({quoted(args)}): {said}", code="python_error"
    )


def unknown_op(emitter: Any, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
    """What ``_emit_pulse_call`` does for a name the op table has not:
    ``"acquire"`` is traced by kernel/_acquire.py; ``"subscript"`` is the
    read the tracer's loop hands over when Python refused it (a dict keyed
    by qudit handles read with one of the kernel's qudits gives the handle
    and its entry, ``_qudit_handles``); any other name is an error."""
    if fname == "subscript":
        from ._qudit_handles import subscripted

        return subscripted(emitter, *call_args)
    if fname == "acquire":
        # Its arguments are not those of an op table row (kernel/_acquire.py).
        from ._acquire import traced_acquire

        return traced_acquire(emitter, call_args)
    raise CompilationError(f"unknown pulse op: {fname}", code="unknown_name")


def named_subscript(error: Exception, obj: Any, index: Any) -> CompilationError | None:
    """The error in place of *error*, the tracer's for ``obj[index]`` read,
    assigned or deleted that Python refused, when *index* is or holds a
    pulse value: it names the value by what it is. Indexing a list, tuple
    or string by one is refused for what the value is, and the message
    says so; any other failure keeps Python's message. None for an index
    of plain values, whose message stands."""
    from ._conditions import _BRANCH_ON_IT, measured, pulse_value, quoted

    cause = error.__cause__
    if error.__class__ is not CompilationError or cause is None:
        return None
    found = pulse_value((index,))
    if found is None:
        return None
    written = f"{type(obj).__name__}[{quoted(index)}]"
    if cause.__class__ is TypeError and obj.__class__ in (list, tuple, str):
        if measured(found):
            return CompilationError(
                f"cannot trace {written}: a measurement result is known only when the "
                "program runs, so it is not an index while the kernel traces",
                code="python_error",
                fix=_BRANCH_ON_IT,
            )
        return CompilationError(
            f"cannot trace {written}: {_describe(found)} is not an index", code="python_error"
        )
    form = str(error).partition(":")[0]
    assigned = " = ..." if form.startswith("assignment") else ""
    reason = quoted(index) if cause.__class__ is KeyError else str(cause)
    return CompilationError(f"{form}: {written}{assigned}: {reason}", code="python_error")


def trace_limit_error(
    op_count: int,
    limit: int,
    checks: dict[int, tuple[int, int]],
    estimated: tuple[Any, int, int] | None = None,
) -> CompilationError:
    """The error for a trace grown to *op_count* operations, past *limit*
    (compile's ``max_traced_operations``), noted at the ``for`` line of the
    widest loop being unrolled, with about how many operations the trace
    comes to in all once that loop's rounds are traced. With *estimated*,
    (loop, operations a round, that total), of the loop whose first rounds
    were counted (kernel/_watched.py)."""
    past = f"traces more than {limit:,} operations"
    raise_it = "raise compile(max_traced_operations=...)"
    loops = _unrolled_loops()
    if not loops:
        return CompilationError(f"the kernel {past}; {raise_it}", code="limit_exceeded")
    if estimated is not None:
        watched, per_round, projected = estimated
        found = [entry for entry in loops if entry[0] is watched]
        loop, trips, started, frames = found[0] if found else _widest(loops)
        per: float = per_round
    else:
        loop, trips, started, frames = _widest(loops)
        seen = checks.get(id(loop))
        if seen is not None and started > seen[0]:
            per = (op_count - seen[1]) / (started - seen[0])
        else:
            per = op_count / max(started, 1)
        if trips is not None:
            projected = op_count + round(per * max(trips - started, 0))
    each = f"{per:,.0f}" if per >= 10 or abs(per - round(per)) < 0.05 else f"{per:.1f}"
    if type(loop) is _Loop:
        what = f"loop over {loop.rng!r}"
        keep = (
            "keep it rolled (a range() loop stays rolled, held once, only when its body "
            "does not read the loop variable or change Python state)"
        )
    else:
        what = "loop over a Python iterable"
        keep = (
            "a loop over a Python iterable is always unrolled: a range() loop whose body "
            "does not read the loop variable stays rolled"
        )
    if trips is None:
        size = f"{started:,} iterations of about {each} so far"
    else:
        size = f"about {projected:,} in all: {trips:,} iterations of about {each}"
    error = CompilationError(
        f"the {what} {past} ({size}); {keep}, or {raise_it}", code="limit_exceeded"
    )
    error.pulse_source = frames[0]  # type: ignore[attr-defined]
    error.pulse_callers = frames[1:]  # type: ignore[attr-defined]
    add_source_note(error)
    return error


def add_source_note(e: BaseException, heading: str | None = None) -> None:
    """Add a note to *e* with the kernel source lines that raised it, as a
    traceback shows them: the kernel's own line first."""
    source = getattr(e, "pulse_source", None)
    if source is None or getattr(e, "pulse_noted", False):
        return
    frames = [source, *getattr(e, "pulse_callers", ())]
    lines = [heading or "while tracing the kernel:"]
    for prog, index in reversed(frames):
        filename, lineno, *_ = prog.location(index)
        lines.append(f'  File "{filename}", line {lineno}, in {prog.code.co_name}')
        text = linecache.getline(filename, lineno).strip() if lineno else ""
        if text:
            lines.append(f"    {text}")
    try:
        e.add_note("\n".join(lines))
        e.pulse_noted = True  # type: ignore[attr-defined]
        # The line that raised, innermost, for PulseError.location.
        e._traced_at = (filename, lineno, text, prog.code.co_name)  # type: ignore[attr-defined]
    except AttributeError:
        pass
