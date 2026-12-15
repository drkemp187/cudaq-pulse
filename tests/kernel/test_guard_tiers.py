# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cache guard runs as closures over its steps, then, once it has held
UPGRADE_AFTER times, as generated code compiled once per source. Both forms
give one verdict (every guard the suite builds is also checked in both forms
by tests/conftest.py)."""

import collections
import dataclasses
import decimal
import enum
import fractions
import gc
import importlib
import os
import subprocess
import sys
import sysconfig
import threading

import pytest

_guard = importlib.import_module("cudaq_pulse.kernel._guard")

SCALE = 2.0
LIMIT = 3


class _Config:
    amp = 0.5


CFG = _Config()


def _reads():
    return SCALE * CFG.amp * not_bound_here  # noqa: F821


def _reads_limit():
    return LIMIT


def _reads_both():
    return LIMIT + SCALE


def _only_unbound():
    return drive_alike(also_unbound)  # noqa: F821


def _is_generated(check):
    return check.__code__.co_filename == "<pulse guard>"


def test_a_guard_runs_as_closures_until_it_has_held_upgrade_after_times():
    guard = _guard.build_guard(_reads)
    first = guard.check
    assert not _is_generated(first)
    for _ in range(_guard.UPGRADE_AFTER - 1):
        assert guard.check()
        assert guard.check is first
    assert guard.check()
    assert _is_generated(guard.check)
    assert guard.check()


def _forms(guard):
    return (
        guard.check(),
        _guard._closures(guard.plan, guard.registers)(),
        _guard._generated(guard.plan)(),
    )


def test_both_forms_see_each_change_before_and_after_the_upgrade(monkeypatch):
    module = sys.modules[__name__]
    for upgraded in (False, True):
        guard = _guard.build_guard(_reads)
        if upgraded:
            for _ in range(_guard.UPGRADE_AFTER):
                guard.check()
            assert _is_generated(guard.check)
        assert _forms(guard) == (True, True, True)
        with monkeypatch.context() as m:
            m.setattr(module, "SCALE", 3.0)
            assert _forms(guard) == (False, False, False)
        with monkeypatch.context() as m:
            # Equal but of another type: 2 is not 2.0.
            m.setattr(module, "SCALE", 2)
            assert _forms(guard) == (False, False, False)
        with monkeypatch.context() as m:
            m.setattr(_Config, "amp", 0.25)
            assert _forms(guard) == (False, False, False)
        with monkeypatch.context() as m:
            m.setattr(module, "not_bound_here", 1, raising=False)
            assert _forms(guard) == (False, False, False)
        assert _forms(guard) == (True, True, True)


def test_guards_of_one_function_share_their_compiled_code():
    a, b = _guard.build_guard(_reads), _guard.build_guard(_reads)
    assert _guard._generated(a.plan).__code__ is _guard._generated(b.plan).__code__


def test_guards_of_one_source_share_its_globals_and_differ_in_their_closures(monkeypatch):
    # Guards that take turns at one code keep its global reads specialized.
    module = sys.modules[__name__]
    a = _guard._generated(_guard.build_guard(_reads).plan)
    with monkeypatch.context() as m:
        m.setattr(module, "SCALE", 3.0)
        b = _guard._generated(_guard.build_guard(_reads).plan)
        assert a.__globals__ is b.__globals__
        assert (a(), b()) == (False, True)
    assert (a(), b()) == (True, False)


def test_the_compiled_code_cache_is_bounded(monkeypatch):
    _guard.build_guard(_reads)  # makes the cache
    monkeypatch.setattr(_guard, "_CODE", {})
    monkeypatch.setattr(_guard, "_CODE_LIMIT", 2)
    for fn in (_reads, _reads_limit, _reads_both):
        guard = _guard.build_guard(fn)
        assert _guard._generated(guard.plan)()
        assert len(_guard._CODE) <= 2


def test_a_guard_of_unbound_names_only_upgrades_too(monkeypatch):
    module = sys.modules[__name__]
    guard = _guard.build_guard(_only_unbound)
    for _ in range(_guard.UPGRADE_AFTER):
        assert guard.check()
    assert _is_generated(guard.check)
    monkeypatch.setattr(module, "also_unbound", 1, raising=False)
    assert _forms(guard) == (False, False, False)


def test_threads_that_upgrade_one_guard_at_once_all_hold():
    guard = _guard.build_guard(_reads)
    start = threading.Barrier(8)
    results = []

    def run():
        start.wait()
        results.extend(guard.check() for _ in range(_guard.UPGRADE_AFTER + 2))

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 8 * (_guard.UPGRADE_AFTER + 2) and all(results)
    assert _is_generated(guard.check)


# A sign of zero is the one difference of equal floats that ``==`` misses:
# ``0.0 == -0.0``, yet ``math.copysign(1, x)`` tells them apart (#676).
_Z_FLOAT = 0.0
_Z_COMPLEX = complex(1.0, 0.0)
_Z_TUPLE = (1, (0.0, 2.0))
_Z_FROZENSET = frozenset({0.0, 1.0})
_Z_INTS = (0, 1)


def _reads_signed_values():
    return _Z_FLOAT, _Z_COMPLEX, _Z_TUPLE, _Z_FROZENSET, _Z_INTS


@pytest.mark.parametrize(
    ("name", "twin", "equal"),
    [
        ("_Z_FLOAT", -0.0, float("0")),
        ("_Z_COMPLEX", complex(1.0, -0.0), complex("1+0j")),
        ("_Z_TUPLE", (1, (-0.0, 2.0)), (1, (float("0"), 2.0))),
        ("_Z_FROZENSET", frozenset({-0.0, 1.0}), frozenset({float("0"), 1.0})),
        ("_Z_INTS", (-0.0, 1), (int("0"), 1)),
    ],
    ids=["float", "complex", "tuple", "frozenset", "int"],
)
def test_a_global_rebound_to_its_other_sign_of_zero_fails_every_form(
    monkeypatch, name, twin, equal
):
    module = sys.modules[__name__]
    for upgraded in (False, True):
        guard = _guard.build_guard(_reads_signed_values)
        if upgraded:
            for _ in range(_guard.UPGRADE_AFTER):
                guard.check()
            assert _is_generated(guard.check)
        with monkeypatch.context() as m:
            m.setattr(module, name, twin)
            assert _forms(guard) == (False, False, False)
        with monkeypatch.context() as m:
            # An equal value of the same signs, another object, still holds.
            m.setattr(module, name, equal)
            assert _forms(guard) == (True, True, True)
        assert _forms(guard) == (True, True, True)


_Z_LIST = [0.5, 0.0, 2.0]
_Z_ZEROS = [0.0] * 8
_Z_DICT = {"amp": 0.0, "phase": 1.0}
_Z_NESTED = [[0.5, 0.0], (0.0, 1.0)]
_Z_COMPLEXES = [1 + 0j, 2 + 0j]
_Z_SET = {0.0, 1.0}
_Z_KEYS = {0.0: "a", 1.0: "b"}


class _List(list):
    pass


class _EqList(list):
    def __eq__(self, other):
        return list.__eq__(self, other)

    __hash__ = None


class _LtList(list):
    def __lt__(self, other):
        return list.__lt__(self, other)


class _GeDict(dict):
    def __ge__(self, other):
        return NotImplemented


class _LtPoint(collections.namedtuple("_LtPoint", "x y")):
    __slots__ = ()

    def __lt__(self, other):
        return tuple.__lt__(self, other)


_Point = collections.namedtuple("_Point", "x y")
_Z_SUBCLASS = _List([0.0, 0.0])
_Z_MIXED = [0, 1.0, {1, 2}, b"x", decimal.Decimal("0")]
_Z_NAMED = {"p": _Point(0.0, 1.0)}
_Z_DEFAULT = collections.defaultdict(float, amp=0.0)
_Z_EQ = _EqList([0.5, 0.0])
# A set that shrank: its deep copy iterates its members in another order.
_Z_SHRUNK = {float(x) for x in range(64)}
for _x in range(64):
    if _x not in (0, 2, 9):
        _Z_SHRUNK.discard(float(_x))
# Containers that define only an ordering: their own rich comparison.
_Z_LT = _LtList([0.5, 0.0])
_Z_GE = _GeDict(amp=0.0)
_Z_LTPOINT = {"p": _LtPoint(0.0, 1.0)}
# A coupling map (an int 0 in one pair) and a set of pairs that each hold 0.0.
_Z_COUPLERS = {frozenset({i, i + 1}) for i in range(40)}
_Z_PAIRS = {frozenset({float(i), 0.0}) for i in range(1, 21)}
# A large one, shrunk too.
_Z_LARGE = {float(x) for x in range(400)}
for _x in range(400):
    if _x % 7:
        _Z_LARGE.discard(float(_x))


def _reads_signed_containers():
    return (
        _Z_LIST,
        _Z_ZEROS,
        _Z_DICT,
        _Z_NESTED,
        _Z_COMPLEXES,
        _Z_SET,
        _Z_KEYS,
        _Z_SUBCLASS,
        _Z_MIXED,
        _Z_NAMED,
        _Z_DEFAULT,
        _Z_EQ,
        _Z_SHRUNK,
        _Z_LARGE,
        _Z_LT,
        _Z_GE,
        _Z_LTPOINT,
        _Z_COUPLERS,
        _Z_PAIRS,
    )


def _set_item(container, key, value):
    container[key] = value


def _replace_member(container, old, new):
    container.discard(old)
    container.add(new)


def _replace_key(container, old, new):
    container[new] = container.pop(old)


@pytest.mark.parametrize(
    ("change", "undo"),
    [
        (lambda: _set_item(_Z_LIST, 1, -0.0), lambda: _set_item(_Z_LIST, 1, 0.0)),
        (lambda: _set_item(_Z_ZEROS, 5, -0.0), lambda: _set_item(_Z_ZEROS, 5, 0.0)),
        (lambda: _set_item(_Z_DICT, "amp", -0.0), lambda: _set_item(_Z_DICT, "amp", 0.0)),
        (lambda: _set_item(_Z_NESTED[0], 1, -0.0), lambda: _set_item(_Z_NESTED[0], 1, 0.0)),
        (
            lambda: _set_item(_Z_NESTED, 1, (-0.0, 1.0)),
            lambda: _set_item(_Z_NESTED, 1, (0.0, 1.0)),
        ),
        (
            lambda: _set_item(_Z_COMPLEXES, 1, complex(2, -0.0)),
            lambda: _set_item(_Z_COMPLEXES, 1, 2 + 0j),
        ),
        (lambda: _replace_member(_Z_SET, 0.0, -0.0), lambda: _replace_member(_Z_SET, 0.0, 0.0)),
        (lambda: _replace_key(_Z_KEYS, 0.0, -0.0), lambda: _replace_key(_Z_KEYS, 0.0, 0.0)),
        (lambda: _set_item(_Z_SUBCLASS, 0, -0.0), lambda: _set_item(_Z_SUBCLASS, 0, 0.0)),
        (lambda: _set_item(_Z_MIXED, 0, -0.0), lambda: _set_item(_Z_MIXED, 0, 0)),
        (lambda: _set_item(_Z_LIST, 1, 0), lambda: _set_item(_Z_LIST, 1, 0.0)),
        (
            lambda: _set_item(_Z_MIXED, 4, decimal.Decimal("-0")),
            lambda: _set_item(_Z_MIXED, 4, decimal.Decimal("0")),
        ),
        (
            lambda: _set_item(_Z_NAMED, "p", _Point(-0.0, 1.0)),
            lambda: _set_item(_Z_NAMED, "p", _Point(0.0, 1.0)),
        ),
        (lambda: _set_item(_Z_DEFAULT, "amp", -0.0), lambda: _set_item(_Z_DEFAULT, "amp", 0.0)),
        (lambda: _set_item(_Z_EQ, 1, -0.0), lambda: _set_item(_Z_EQ, 1, 0.0)),
        (
            lambda: _replace_member(_Z_SHRUNK, 0.0, -0.0),
            lambda: _replace_member(_Z_SHRUNK, -0.0, 0.0),
        ),
        (
            lambda: _replace_member(_Z_LARGE, 0.0, -0.0),
            lambda: _replace_member(_Z_LARGE, -0.0, 0.0),
        ),
        (
            lambda: _replace_member(_Z_LARGE, 7.0, 7.5),
            lambda: _replace_member(_Z_LARGE, 7.5, 7.0),
        ),
        (lambda: _set_item(_Z_LT, 1, -0.0), lambda: _set_item(_Z_LT, 1, 0.0)),
        (lambda: _set_item(_Z_GE, "amp", -0.0), lambda: _set_item(_Z_GE, "amp", 0.0)),
        (
            lambda: _set_item(_Z_LTPOINT, "p", _LtPoint(-0.0, 1.0)),
            lambda: _set_item(_Z_LTPOINT, "p", _LtPoint(0.0, 1.0)),
        ),
        (
            lambda: _replace_member(_Z_COUPLERS, frozenset({0, 1}), frozenset({0.0, 1})),
            lambda: _replace_member(_Z_COUPLERS, frozenset({0.0, 1}), frozenset({0, 1})),
        ),
        (
            lambda: _replace_member(_Z_PAIRS, frozenset({1.0, 0.0}), frozenset({1.0, -0.0})),
            lambda: _replace_member(_Z_PAIRS, frozenset({1.0, -0.0}), frozenset({1.0, 0.0})),
        ),
    ],
    ids=[
        "list",
        "zeros",
        "dict",
        "nested list",
        "nested tuple",
        "complex",
        "set",
        "key",
        "subclass",
        "int to float",
        "float to int",
        "decimal",
        "namedtuple",
        "defaultdict",
        "own eq",
        "shrunk set",
        "large set",
        "large set member",
        "list ordering",
        "dict ordering",
        "namedtuple ordering",
        "coupling map",
        "pairs",
    ],
)
def test_a_container_changed_to_its_other_sign_of_zero_fails_every_form(change, undo):
    for upgraded in (False, True):
        guard = _guard.build_guard(_reads_signed_containers)
        if upgraded:
            for _ in range(_guard.UPGRADE_AFTER):
                guard.check()
            assert _is_generated(guard.check)
        assert _forms(guard) == (True, True, True)
        try:
            change()
            assert _forms(guard) == (False, False, False)
        finally:
            undo()
        # A new zero of the same sign is the same contents.
        assert _forms(guard) == (True, True, True)


def test_unchanged_containers_that_keep_their_eq_are_told_natively():
    # The fast path: subclasses that keep ``==`` are walked, not compared
    # in Python; one with its own ``==`` cannot be (it may mean anything).
    for value, walked in [
        (_Z_LIST, True),
        (_Z_NAMED, True),
        (_Z_DEFAULT, True),
        (_Z_SUBCLASS, True),
        (_Z_EQ, False),
        (_Z_SHRUNK, True),
        (_Z_LT, False),
        (_Z_GE, False),
        (_Z_LTPOINT, False),
        (_Z_COUPLERS, True),
        (_Z_PAIRS, True),
        (_Z_LARGE, True),
    ]:
        snap = _guard._snapshot(value)
        assert snap.__class__ is _guard._Signed
        if value is _Z_SHRUNK:
            assert list(value) != list(snap.copy)
        assert _guard._same_objects(value, snap.copy, snap.compare, snap.tables) is walked
        assert _guard._same_contents(value, snap)
    snap = _guard._snapshot(_Z_LARGE)
    assert list(_Z_LARGE) != list(snap.copy)
    # Equal members that are other objects are the same; a zero by its bits.
    many = {float(repr(x)) for x in _Z_LARGE}
    assert _guard._same_objects(many, snap.copy, False, snap.tables)
    many.discard(0.0)
    many.add(-0.0)
    assert not _guard._same_objects(many, snap.copy, False, snap.tables)
    assert not _guard._same_contents(many, snap)
    # Without its split, a large set cannot be told natively.
    assert not _guard._same_objects(_Z_LARGE, snap.copy, False, None)
    assert _guard._same_contents(_Z_LARGE, snap)


def test_the_split_of_a_set_holds_its_members():
    # A copy whose __deepcopy__ shares the set: what the split compares
    # against stays alive and is compared by value, not by address.
    class Holder(list):
        def __deepcopy__(self, memo):
            return Holder(self)

    shared = {1.0625, *(100.125 + i for i in range(16))}
    holder = Holder([shared, 0.0])
    snap = _guard._snapshot(holder)
    shared.difference_update([100.125 + i for i in range(16)])
    shared.update(900.125 + i for i in range(16))
    holder[0] = {1.0625, *(700.125 + i for i in range(16))}
    assert holder != snap.copy
    assert not _guard._same_objects(holder, snap.copy, snap.compare, snap.tables)
    assert not _guard._same_contents(holder, snap)


def test_a_first_guard_of_arrays_in_containers_holds_in_a_fresh_process():
    # Arrays copied inside a tuple, list or dict bind the native comparison
    # themselves: no earlier guard of this process has.
    code = """
import numpy
from cudaq_pulse.kernel import _guard
T = (numpy.array([0.1, 0.2]),)
L = [numpy.array([0.1, 0.2]), numpy.array([0.3])]
D = {"w": numpy.array([0.0, 0.5])}
def reads():
    return T, L, D
guard = _guard.build_guard(reads)
for _ in range(_guard.UPGRADE_AFTER + 2):
    assert guard.check()
L[1][0] = -0.0
assert not guard.check()
print("ok")
"""
    pytest.importorskip("numpy")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "ok", done.stderr


def test_an_array_changed_to_its_other_sign_of_zero_fails_every_form(monkeypatch):
    numpy = pytest.importorskip("numpy")
    module = sys.modules[__name__]
    real = numpy.array([0.0, 1.0, numpy.nan])
    cplx = numpy.array([complex(1.0, 0.0)])
    scalars = [numpy.float64(0.0), numpy.float32(0.0), numpy.array([0.0])]
    monkeypatch.setattr(module, "_Z_ARRAY", real, raising=False)
    monkeypatch.setattr(module, "_Z_CARRAY", cplx, raising=False)
    monkeypatch.setattr(module, "_Z_SCALARS", scalars, raising=False)

    def reads_arrays():
        return _Z_ARRAY, _Z_CARRAY, _Z_SCALARS  # noqa: F821

    changes = [
        (real, 0, -0.0),
        (cplx, 0, complex(1.0, -0.0)),
        (scalars, 0, numpy.float64(-0.0)),
        (scalars, 1, numpy.float32(-0.0)),
        (scalars, 2, numpy.array([-0.0])),
    ]
    for upgraded in (False, True):
        guard = _guard.build_guard(reads_arrays)
        if upgraded:
            for _ in range(_guard.UPGRADE_AFTER):
                guard.check()
            assert _is_generated(guard.check)
        # NaN in the same place is the same contents.
        assert _forms(guard) == (True, True, True)
        for container, index, twin in changes:
            old = container[index]
            container[index] = twin
            assert _forms(guard) == (False, False, False)
            container[index] = old
            assert _forms(guard) == (True, True, True)


def test_arrays_of_every_layout_are_compared_by_their_bits(monkeypatch):
    numpy = pytest.importorskip("numpy")
    module = sys.modules[__name__]
    big = numpy.linspace(0.0, 1.0, 9000)
    strided = numpy.linspace(0.0, 1.0, 9000)[::3]
    fortran = numpy.asfortranarray(numpy.zeros((5, 7)))
    cstrided = (numpy.ones(64, dtype=complex) * 1j)[::2]
    single = numpy.zeros(300, dtype=numpy.float32)
    nan = numpy.array([numpy.nan, 1.0])
    arrays = [big, strided, fortran, cstrided, single, nan]
    for i, a in enumerate(arrays):
        monkeypatch.setattr(module, f"_Z_LAYOUT{i}", a, raising=False)

    def reads_layouts():
        return (
            _Z_LAYOUT0,  # noqa: F821
            _Z_LAYOUT1,  # noqa: F821
            _Z_LAYOUT2,  # noqa: F821
            _Z_LAYOUT3,  # noqa: F821
            _Z_LAYOUT4,  # noqa: F821
            _Z_LAYOUT5,  # noqa: F821
        )

    other_nan = numpy.frombuffer(
        (numpy.array([numpy.nan]).view(numpy.uint64) | 1).tobytes(), dtype=float
    )[0]
    changes = [
        (big, (0,), -0.0),
        (big, (8999,), numpy.nextafter(1.0, 0.0)),
        (strided, (0,), -0.0),
        (strided, (2999,), 0.5),
        (fortran, (4, 6), -0.0),
        (fortran, (1, 0), -0.0),
        (cstrided, (31,), complex(-0.0, 1.0)),
        (single, (299,), -0.0),
        (nan, (0,), other_nan),
    ]
    for upgraded in (False, True):
        guard = _guard.build_guard(reads_layouts)
        if upgraded:
            for _ in range(_guard.UPGRADE_AFTER):
                guard.check()
            assert _is_generated(guard.check)
        assert _forms(guard) == (True, True, True)
        for array, index, twin in changes:
            old = array[index].copy()
            array[index] = twin
            assert _forms(guard) == (False, False, False), (index, twin)
            array[index] = old
            assert _forms(guard) == (True, True, True)
        # The same bytes in another shape are a change.
        big.shape = (3000, 3)
        assert _forms(guard) == (False, False, False)
        big.shape = (9000,)
        assert _forms(guard) == (True, True, True)


class _Time(float):
    """A float whose ``==`` refuses a bare number, as a time does."""

    def __eq__(self, other):
        if type(other) is not _Time:
            raise TypeError("compare a time with a time")
        return float(self) == float(other)

    __hash__ = float.__hash__


def test_a_float_subclass_that_refuses_a_bare_number_is_still_guarded(monkeypatch):
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_Z_TIME", _Time(0.0), raising=False)

    def reads_a_time():
        return _Z_TIME  # noqa: F821

    guard = _guard.build_guard(reads_a_time)
    assert _forms(guard) == (True, True, True)
    monkeypatch.setattr(module, "_Z_TIME", _Time(-0.0))
    assert _forms(guard) == (False, False, False)


class _Handle:
    # A key hashed by identity, as a handle object is.
    def __init__(self, index):
        self.index = index


def test_a_guard_never_adds_to_a_defaultdict_it_reads():
    held = collections.defaultdict(float, {_Handle(0): 0.0, _Handle(1): 0.5})
    ns = {"X": held}
    exec("def reads():\n    return X\n", ns)
    for _ in range(3):
        _guard.build_guard(ns["reads"]).check()
    assert len(held) == 2


class _Tagged(float):
    # A float that holds state of its own, part of its ==.
    tag = 0

    def __eq__(self, other):
        return float(self) == float(other) and getattr(other, "tag", None) == self.tag

    __hash__ = float.__hash__


@pytest.mark.parametrize("zero", [1.0, 0.0])
def test_a_frozenset_of_a_float_subclass_is_copied_not_shared(zero):
    member = _Tagged(1.5)
    member.tag = 1
    ns = {"X": [frozenset({member, zero})]}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    for _ in range(_guard.UPGRADE_AFTER + 2):
        assert guard.check()
    member.tag = 2
    assert not guard.check()


_Pair = collections.namedtuple("_Pair", "a b")


def test_a_namedtuple_of_numbers_is_shared_and_a_new_zero_told():
    value = {"x": _Pair(1, 0.0), "y": _Pair(2, 0.5), "z": -0.0}
    snap = _guard._snapshot(value)
    assert snap.copy["x"] is value["x"]
    assert _guard._same_contents(value, snap)
    value["x"] = _Pair(1, -0.0)
    assert not _guard._same_contents(value, snap)


@pytest.mark.parametrize("kind", ["float32", "float16", "complex64"])
def test_a_numpy_zero_in_a_set_or_dict_key_is_told_by_its_sign(kind):
    numpy = pytest.importorskip("numpy")
    zero, negative = numpy.dtype(kind).type(0.0), numpy.dtype(kind).type(-0.0)
    assert _guard._holds_zero(zero)
    for make in (lambda z: {z, 1.5}, lambda z: {z: 1, 2.5: 2}):
        value = make(zero)
        snap = _guard._snapshot(value)
        assert _guard._same_contents(value, snap)
        assert not _guard._same_contents(make(negative), snap)


class _Hiding(tuple):
    # Empty __slots__ and no comparisons, but an __iter__ that hides what
    # it holds.
    __slots__ = ()

    def __iter__(self):
        return iter(())


def test_a_tuple_subclass_holding_a_list_is_copied_not_shared():
    inner = [1.0]
    value = [_Hiding((inner,)), 0.0]
    ns = {"X": value}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    for _ in range(_guard.UPGRADE_AFTER + 2):
        assert guard.check()
    inner[0] = 2.0
    assert not guard.check()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (complex(1, 0.0), "complex128(1-0j)"),
        (complex(1, -0.0), 1.0),
        ("complex128(1+0j)", complex(1, -0.0)),
        (complex(1, 0.0), "complex64(1-0j)"),
    ],
)
def test_a_complex_whose_zero_part_flips_sign_across_types_is_told(before, after):
    numpy = pytest.importorskip("numpy")

    def make(spec):
        if isinstance(spec, str):
            kind, sign = spec.split("(")[0], -0.0 if "-0j" in spec else 0.0
            return getattr(numpy, kind)(complex(1, sign))
        return spec

    value = [make(before), 0.0]
    ns = {"X": value}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    for _ in range(_guard.UPGRADE_AFTER + 2):
        assert guard.check()
    value[0] = make(after)
    assert not guard.check()


def test_what_is_kept_of_a_set_is_built_once_and_only_of_that_set():
    from cudaq_pulse._native import _cudaq_pulse_native as native

    copy = {0.0, 1.5}
    with pytest.raises(TypeError):
        native.kept_set(copy, [0.0, 1.5], frozenset({1.5}), {0.0: 0.0}, ())
    with pytest.raises(ValueError):
        native.kept_set(copy, (0.0,), frozenset({1.5}), {0.0: 0.0}, ())
    zero = next(member for member in copy if member == 0)
    other = {-0.0, 1.5}
    kept = native.kept_set(other, tuple(other), frozenset({1.5}), {zero: zero}, ())
    # Kept of another set: not read for this one.
    assert not native.same_objects({-0.0, 1.5}, copy, False, kept)
    assert not native.same_objects({-0.0, 1.5}, copy, False, native.kept_sets([kept]))
    for junk in (None, (), {}, [kept], 3):
        assert not native.same_objects({-0.0, 1.5}, copy, False, junk)


def test_a_sign_change_inside_nested_lists_is_told():
    value = [[0.0 if (i + j) % 3 else 0.5 for j in range(17)] for i in range(17)]
    ns = {"X": value}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    for _ in range(_guard.UPGRADE_AFTER + 2):
        assert guard.check()
    for i, j in ((0, 1), (16, 16), (8, 9)):
        before = value[i][j]
        value[i][j] = -0.0 if before == 0 else -before
        assert not guard.check()
        value[i][j] = before
        assert guard.check()
    value[3] = [*value[3]]  # an equal inner list, other object
    assert guard.check()
    value[3][1] = -0.0
    assert not guard.check()


def _warm_guard(value):
    ns = {"X": value}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    for _ in range(_guard.UPGRADE_AFTER + 2):
        assert guard.check()
    return guard


def _swap_member(old, new):
    def change(members):
        members.discard(old)
        members.add(new)

    return change


def _put(key, new):
    def change(container):
        container[key] = new

    return change


@pytest.mark.parametrize(
    "make, change",
    [
        (lambda np: [np.int64(0), 0.0], lambda np: _put(0, -0.0)),
        (lambda np: [np.int64(0), 0.0], lambda np: _put(0, np.float16(-0.0))),
        (lambda np: [np.int64(0), 0.0], lambda np: _put(0, complex(-0.0, 0))),
        (lambda np: {"a": np.int32(0), "b": 0.0}, lambda np: _put("a", -0.0)),
        (lambda np: [np.bool_(False), 0.0], lambda np: _put(0, -0.0)),
        (
            lambda np: {np.int64(0), 2.0, 1.5, (0.0, 1)},
            lambda np: _swap_member(np.int64(0), np.float16(-0.0)),
        ),
        (
            lambda np: [frozenset({np.int64(0), 1 + 0j})],
            lambda np: _put(0, frozenset({np.float16(-0.0), 1 + 0j})),
        ),
        # A NumPy scalar in place of a Python int or bool zero that a set
        # holds: it compares by the cached 0 or False it converts to.
        (lambda np: {0, 1.5, 1 + 0j}, lambda np: _swap_member(0, np.int64(0))),
        (lambda np: {0, 1.5, 1 + 0j}, lambda np: _swap_member(0, np.uint8(0))),
        (lambda np: {False, 2.5, 1 + 0j}, lambda np: _swap_member(False, np.False_)),
    ],
)
def test_numpy_integer_and_bool_zeros_are_zeros(make, change):
    numpy = pytest.importorskip("numpy")
    value = make(numpy)
    guard = _warm_guard(value)
    change(numpy)(value)
    assert not guard.check()


def test_an_identity_key_equals_its_member_alone():
    numpy = pytest.importorskip("numpy")
    from cudaq_pulse._native import _cudaq_pulse_native as native

    key = native.identity_key(0)
    assert key in {0, 1.5} and key == 0
    assert numpy.int64(0) != key and key not in {numpy.int64(0), 1.5}
    assert native.identity_key(False) not in {numpy.False_}


def test_what_is_kept_is_made_by_the_guard_alone():
    from cudaq_pulse._native import _cudaq_pulse_native as native

    copy = {0.0, 1.5}
    zero = next(member for member in copy if member == 0)
    kept = native.kept_set(copy, tuple(copy), frozenset({1.5}), {zero: zero}, ())
    for made in (kept, native.kept_sets([kept]), native.identity_key(0)):
        with pytest.raises(TypeError):
            type(made)()
    # An equal member that is not the copy's own is refused.
    with pytest.raises(ValueError):
        native.kept_set(copy, (-0.0, 1.5), frozenset({1.5}), {zero: zero}, ())
    with pytest.raises(ValueError):
        native.kept_set(copy, (zero, zero), frozenset({1.5}), {zero: zero}, ())


def test_a_guard_held_by_a_member_of_its_set_is_collected():
    import gc
    import weakref

    class Owner:
        def __deepcopy__(self, memo):
            return self

    def owner_of_a_guard():
        owner = Owner()
        value = {owner, 0.0, 1.5}
        guard = _warm_guard(value)
        owner.guard = guard  # the member holds the guard that keeps it
        return weakref.ref(owner)

    refs = [owner_of_a_guard() for _ in range(20)]
    gc.collect()
    assert not any(ref() is not None for ref in refs)


def _python_copy(value):
    import copy

    return _guard._signed(copy.deepcopy(value, _guard._shared(value)), value)


_Pair2 = collections.namedtuple("_Pair2", "a b")


@pytest.mark.parametrize(
    "value",
    [
        [float(i) for i in range(1, 50)],
        [0.0] + [float(i) for i in range(1, 50)],
        {f"k{i}": float(i) for i in range(30)},
        {float(i) for i in range(30)},
        {frozenset({i, i + 1}): 0.0 for i in range(10)},
        {frozenset({float(i), float(i + 1)}) for i in range(10)},
        {i: _Pair2(0.0, 1.0) for i in range(8)},
        [[0.0 if (i + j) % 3 else 1.0 for j in range(5)] for i in range(5)],
        [0, False, 0j, 1 + 0j, "s", None, b"b", range(3), (0.0, (1, -0.0))],
        {(0.0, 1): [0.0], "x": {0.0, 1.5, (0.0,)}, "y": ({-0.0},)},
        ([0.0], {1.5}, "s"),
    ],
)
def test_the_native_copy_is_the_python_copy(value):
    made = _guard._made(value)
    python = _python_copy(value)
    assert type(made) is type(python)
    if type(made) is _guard._Signed:
        assert made.copy == python.copy and made.compare == python.compare
        assert (made.kept is None) == (python.kept is None)
        if made.kept:
            assert sorted(len(keys) for keys, _ in made.kept.values()) == sorted(
                len(keys) for keys, _ in python.kept.values()
            )
        assert _guard._same_contents(value, made)
        assert made.zeros[-1] == python.zeros[-1]
    else:
        assert made == python and made is not value


def test_the_native_copy_keeps_what_deepcopy_keeps():
    inner = [0.0, 1.0]
    value = [inner, inner, {"a": inner}]
    value.append(value)
    made = _guard._made(value)
    copied = made.copy
    assert copied[0] is copied[1] is copied[2]["a"] and copied[0] is not inner
    assert copied[3] is copied
    assert _guard._snapshot(value) is not None


class _Kind(enum.IntEnum):
    A = 0
    B = 1


class _Items(list):
    pass


@dataclasses.dataclass
class _Spot:
    x: float
    y: float


def _deep(levels, inner):
    for _ in range(levels):
        inner = [inner]
    return inner


@pytest.mark.parametrize(
    "value",
    [
        [1.0, decimal.Decimal("0"), decimal.Decimal("-0"), fractions.Fraction(1, 3)],
        [_Tagged(0.0), _Tagged(1.5), _Kind.A, len, _Spot(0.0, 1.0)],
        {"a": collections.OrderedDict(x=0.0, y=[1.0]), "b": collections.OrderedDict()},
        [_Items([0.0, 1.0]), _Items(), collections.defaultdict(list, a=[0.0])],
        [_Pair2([0.0], 1.0), {(_Kind.A, 0): 1.0, (_Kind.B, 1): -0.0}, {_Kind.A, 0.0}],
        {frozenset({_Kind.A, 1.5}): 2.0, "deep": _deep(80, 0.0)},
        _Items([1.0, {0.0, 2.0}]),
        collections.OrderedDict(a=[0.0], b={1.5}),
        (_Spot(1.0, 2.0), [0.0]),
    ],
)
def test_the_native_copy_takes_other_objects_as_deepcopy_does(value):
    made = _guard._made(value)
    python = _python_copy(value)
    assert type(made) is type(python)
    if type(made) is _guard._Signed:
        assert made.copy == python.copy and made.compare == python.compare
        assert (made.kept is None) == (python.kept is None)
        assert _guard._same_contents(value, made)
        assert made.zeros[-1] == python.zeros[-1]
    else:
        assert made == python and made is not value


def test_the_native_copy_takes_numpy_objects_as_deepcopy_does():
    numpy = pytest.importorskip("numpy")
    scalars = [numpy.float64(0.0), numpy.float32(1.5), numpy.int64(0), numpy.bool_(True)]
    value = {"s": scalars, "a": [numpy.zeros(1), numpy.ones(8)], (numpy.float64(0.0), 1): 2.0}
    made = _guard._made(value)
    python = _python_copy(value)
    assert type(made) is type(python) is _guard._Signed
    assert made.compare == python.compare is False
    assert made.copy["s"] == scalars and made.copy["s"][0] is scalars[0]  # (kept)
    assert made.copy["a"][1] is not value["a"][1]
    assert (made.copy["a"][1] == value["a"][1]).all()
    assert _guard._same_contents(value, made)
    value["s"][0] = numpy.float64(-0.0)
    assert not _guard._same_contents(value, made)


def test_the_native_copy_keeps_a_tuple_held_twice_once():
    pair = ([0.0], 1.0)
    copied = _guard._made([pair, pair]).copy
    assert copied[0] is copied[1] and copied[0] is not pair


class _Refuses:
    def __reduce_ex__(self, protocol):
        raise TypeError("not copied")


@pytest.mark.parametrize("value", [[1.0, _Refuses()], {"lock": threading.Lock()}])
def test_what_deepcopy_cannot_copy_the_native_copy_cannot_either(value):
    with pytest.raises(TypeError):
        _guard._made(value)
    assert _guard._snapshot(value) is None


class _SeesItsParent:
    # Its __setstate__ reads the list that holds it, half copied then.
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.seen = list(state["parent"])


def test_a_list_reached_through_a_cycle_while_copied_holds_what_is_copied_so_far():
    node = _SeesItsParent()
    value = [node, 0.0, 1.0]
    node.parent = value
    copied = _guard._made(value).copy
    assert copied[0].parent is copied and copied[0].seen == []
    assert copied[1:] == [0.0, 1.0]


_ONE_STATE = {"a": [1.0, 2.0]}


class _SharesItsState:
    # Two of these give one state; each keeps a number of it only.
    def __eq__(self, other):
        return type(other) is _SharesItsState

    __hash__ = object.__hash__

    def __getstate__(self):
        [{"x": i, "y": [i]} for i in range(200)]  # (memory reused meanwhile)
        return _ONE_STATE

    def __setstate__(self, state):
        self.v = state["a"][1]


def test_a_state_two_objects_share_is_copied_once_and_kept_alive():
    ns = {"X": [_SharesItsState(), _SharesItsState(), 0.0, [5.0]]}
    exec("def reads():\n    return X\n", ns)
    guard = _guard.build_guard(ns["reads"])
    copied = _guard._made(ns["X"]).copy
    assert copied[0].v == copied[1].v == 2.0
    assert guard.check()
    ns["X"][3][0] = 6.0
    assert not guard.check()


class _Keyed:
    # Equal copies of unequal members: __getstate__ leaves out a field
    # that __eq__ reads.
    def __init__(self, x, tag):
        self.x, self.tag = x, tag

    def __getstate__(self):
        return {"x": self.x}

    def __hash__(self):
        return hash(self.x)

    def __eq__(self, other):
        return isinstance(other, _Keyed) and (self.x, getattr(self, "tag", None)) == (
            other.x,
            getattr(other, "tag", None),
        )


@pytest.mark.parametrize("kind", [frozenset, set])
def test_a_set_whose_copies_of_members_are_equal_keeps_nothing_of_it(kind):
    value = [kind({_Keyed(1, "a"), _Keyed(1, "b")}), 0.0]
    made = _guard._made(value)
    python = _python_copy(value)
    assert len(made.copy[0]) == len(python.copy[0]) == 1
    assert made.kept is None and python.kept is None
    gc.collect()
    assert not _guard._same_contents(value, made)


class _Hashed:
    def __init__(self, x):
        self.x = x

    def __hash__(self):
        return hash(self.x)

    def __eq__(self, other):
        return isinstance(other, _Hashed) and other.x == self.x


class _DropsItsCopy:
    # Its __setstate__ drops the copy of its frozenset, freed then.
    def __init__(self, xs):
        self.tags = frozenset(_Hashed(x) for x in xs)

    def __setstate__(self, state):
        self.tags = sorted(h.x for h in state["tags"])

    def __eq__(self, other):
        return type(other) is _DropsItsCopy

    __hash__ = object.__hash__


def test_what_a_dropped_copy_was_noted_as_is_not_taken_by_a_later_one():
    sets = [frozenset(_Hashed(x + 10 * k) for x in (4, 5, 6)) for k in range(50)]
    value = [_DropsItsCopy([1, 2, 3]), *sets, 0.0]
    made = _guard._made(value)
    python = _python_copy(value)
    assert type(made) is type(python) is _guard._Signed
    assert len(made.kept) == len(python.kept) == 50
    assert _guard._same_contents(value, made)


class _Registered:
    def __init__(self, values):
        self.values = values


def test_an_object_with_a_copyreg_entry_is_rebuilt_by_it():
    import copyreg

    calls = []

    def reduce(registered):
        calls.append(1)
        return _Registered, (list(registered.values),)

    copyreg.pickle(_Registered, reduce)
    try:
        value = [_Registered([0.0]), 0.0]
        made = _guard._made(value)
        assert calls and made.copy[0].values == [0.0]
        assert made.copy[0].values is not value[0].values
    finally:
        copyreg.dispatch_table.pop(_Registered, None)


class _Settings:
    def __init__(self, gain):
        self.gain = gain

    def __deepcopy__(self, memo):
        return _Settings(self.gain)

    def __eq__(self, other):
        return getattr(other, "gain", None) == self.gain


class _Forwards:
    # Its instances answer __deepcopy__ through __getattr__, its type does
    # not; it holds a lock, which __reduce_ex__ cannot copy.
    def __init__(self, settings):
        self._settings = settings
        self._lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self._settings, name)

    def __eq__(self, other):
        return getattr(other, "gain", None) == self.gain


class _Meta(type):
    def __deepcopy__(cls, memo):
        return cls


class _WithMeta(metaclass=_Meta):
    # Its type answers __deepcopy__ through the metaclass, its instances
    # do not.
    def __init__(self):
        self.v = [1.0]

    def __eq__(self, other):
        return type(other) is _WithMeta and other.v == self.v


HELD = []


def _reads_held():
    return HELD


@pytest.mark.parametrize("kind", ["instance_deepcopy", "metaclass_deepcopy"])
def test_an_object_copied_by_its_instance_s_deepcopy_is_guarded(kind):
    # copy.deepcopy asks the instance for __deepcopy__; where the native copy
    # cannot copy what it holds, the guard still copies it as copy.deepcopy does.
    first = _Forwards(_Settings(1.0)) if kind == "instance_deepcopy" else _WithMeta()
    HELD[:] = [first, 0.0, [0.5]]
    try:
        guard = _guard.build_guard(_reads_held)
        assert guard.check()
        HELD[2][0] = 0.7
        assert not guard.check()
    finally:
        HELD.clear()


class _Posing:
    # Answers isinstance as the object it wraps does (through __class__).
    def __init__(self, wrapped):
        self.wrapped = wrapped

    @property
    def __class__(self):
        return type(self.wrapped)


class _NoClass:
    @property
    def __class__(self):
        raise AttributeError("no __class__")


class _NoClassStr(str):
    @property
    def __class__(self):
        raise AttributeError("no __class__")


class _AlwaysInt(type):
    def __eq__(cls, other):
        return True

    def __hash__(cls):
        return hash(int)


class _ByName(type):
    def __eq__(cls, other):
        return isinstance(other, type) and cls.__name__ == other.__name__

    def __hash__(cls):
        return hash(cls.__name__)


class _EqOnly(type):
    def __eq__(cls, other):
        return cls is other


class _ListAlwaysInt(list, metaclass=_AlwaysInt):
    pass


class _ListEqOnly(list, metaclass=_EqOnly):
    pass


_StrBox = _ByName("Box", (str,), {})
_ListBox = _ByName("Box", (list,), {})


def _guard_of(value):
    ns = {"X": value}
    exec("def reads():\n    return X\n", ns)
    return _guard.build_guard(ns["reads"])


@pytest.mark.parametrize("kind", ["hashes_as_int", "equal_by_name", "unhashable"])
def test_a_class_whose_metaclass_compares_or_hashes_it_otherwise_is_guarded(kind):
    # A metaclass's own == and hash are never asked which kind of value a
    # class's instances are: a list subclass changed in place is a change.
    if kind == "equal_by_name":
        _guard_of(_StrBox("s")).check()  # a str subclass named the same, first
    value = {"hashes_as_int": _ListAlwaysInt, "equal_by_name": _ListBox, "unhashable": _ListEqOnly}[
        kind
    ]([1.0])
    guard = _guard_of(value)
    assert _forms(guard) == (True, True, True)
    value.append(2.0)
    # (An unhashable class's instances are compared by identity, as on main.)
    changed = kind == "unhashable"
    assert _forms(guard) == (changed, changed, changed)


@pytest.mark.parametrize("value", [_NoClassStr("a"), (_NoClass(),), _Posing(0.0)])
def test_an_object_whose_class_raises_or_poses_is_guarded_as_on_main(value):
    guard = _guard_of(value)
    assert _forms(guard) == (True, True, True)


def test_an_equal_value_of_the_other_sign_is_a_change_in_both_forms():
    ns = {"X": 0.0, "Y": (1, 0.0)}
    exec("def reads():\n    return X, Y\n", ns)
    guard = _guard.build_guard(ns["reads"])
    ns["X"], ns["Y"] = float("0.0"), (1, float("0.0"))  # equal, other objects
    assert _forms(guard) == (True, True, True)
    ns["X"] = -0.0
    assert _forms(guard) == (False, False, False)
    ns["X"], ns["Y"] = 0.0, (1, -0.0)
    assert _forms(guard) == (False, False, False)


def test_the_native_copy_of_containers_other_threads_change_holds():
    # Copies made while other threads change the very containers (on a
    # free-threaded build with the GIL off): no crash, and each copy of an
    # unchanged container is the same as it.
    code = """
import random, threading, time
from cudaq_pulse.kernel import _guard
D = {f"k{i}": {0.0, float(i), (0.0, i)} for i in range(40)}
L = [[0.0, float(i), {0.0, i}] for i in range(40)]
top = {"d": D, "l": L}
stop = time.time() + 1.5
def change(seed):
    r = random.Random(seed)
    while time.time() < stop:
        try:
            k = f"k{r.randrange(60)}"
            x = r.random()
            if x < 0.3:
                D[k] = {0.0, r.random(), (0.0, r.random())}
            elif x < 0.45:
                D.pop(k, None)
            elif x < 0.6 and L:
                L[r.randrange(len(L))] = [0.0, r.random(), {0.0, r.random()}]
            elif x < 0.7 and len(L) < 80:
                L.append([0.0, {0.0}])
            elif x < 0.8 and L:
                L.pop()
            elif isinstance(s := D.get(k), set):
                s.add(r.random()); s.discard(0.0); s.add(-0.0)
        except (IndexError, ValueError, RuntimeError):
            pass
def copy():
    while time.time() < stop:
        for value in (top, D, L):
            try:
                _guard._made(value)
            except RuntimeError:
                pass
threads = [threading.Thread(target=change, args=(i,)) for i in range(4)]
threads += [threading.Thread(target=copy) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
still = {"a": [0.0, {0.0, 1.5}], "b": (-0.0, [2.0])}
assert _guard._same_contents(still, _guard._made(still))
print("ok")
"""
    environment = (
        {**os.environ, "PYTHON_GIL": "0"} if sysconfig.get_config_var("Py_GIL_DISABLED") else None
    )
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]
