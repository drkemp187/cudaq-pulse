# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guards that keep a cached kernel compilation faithful to Python semantics.

A kernel reads module globals, closure cells and attribute chains of either
(``cfg.amp``, ``math.pi``) while it is traced, and the compiled IR bakes the
values in. The guard records those reads, found statically in the decoded
bytecode of the kernel and of every Python helper it can reach, as a list of
steps that re-read them, in order, and compare with the values seen at trace
time; one loop runs the steps, so building a guard compiles no code. A cache
entry is used only while its guard holds, so rebinding a global or mutating a
list a kernel reads is seen on the next call.

A mutable container is compared by its contents, copied when the guard is
built. A dict the kernel only subscripts (``TABLE[key]`` at every read, and
never iterated or tested with ``in``) is instead compared at the items the
trace read, so the cost of a guard does not grow with the dict's size.
"""

from __future__ import annotations

import builtins
import copy
import copyreg
import enum
import keyword
import marshal
import math
import struct
import sys
import types
import weakref
from collections import OrderedDict
from itertools import compress
from operator import itemgetter
from typing import TYPE_CHECKING

from . import _bytecode_normalize as bc

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
    from typing import Any

    _Read = tuple[str, str, tuple[str, ...], bool]
    _TraceReads = dict[
        tuple[int, Any] | types.FunctionType, tuple[Any, Any, Any] | types.FunctionType
    ]
    # Bound by _load (below).
    _generated: Callable[[tuple[tuple[Any, ...], ...]], Callable[[], bool]]
    _CODE: dict[str, Callable[..., Callable[[], bool]]]
    _CODE_LIMIT: int
    # Bound by the first copy that needs them (_native).
    _same_objects: Callable[[Any, Any, bool, Any], bool]
    _same_buffers: Callable[[Any, Any], bool]
    _identity_key: Callable[[Any], Any]
    _kept_set: Callable[..., Any]
    _kept_sets: Callable[[list[Any]], Any]
    _guard_copy: Callable[..., Any]
    _CODE_LOCK: threading.Lock

_IMMUTABLE = (int, float, complex, str, bytes, bool, types.NoneType, range)
_SNAPSHOT = (list, dict, set, bytearray)
_SNAPSHOT_OR_TUPLE = (*_SNAPSHOT, tuple)
_MAX_HELPER_DEPTH = 8


def _always_false() -> bool:
    return False


def _immutable(value: Any) -> bool:
    if isinstance(value, _IMMUTABLE):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_immutable(v) for v in value)
    return False


# A copy to compare a mutable container's contents against, or None.
def _snapshot(value: Any) -> Any | None:
    if isinstance(value, _SNAPSHOT_OR_TUPLE):
        if isinstance(value, tuple):
            return _tuple_snapshot(value)
        if type(value) is bytearray:
            return bytearray(value)  # (no zero: _zeros does not look into it)
        try:
            made = _made(value)
        except Exception:  # copied by copy.deepcopy, which may still copy it
            made = None
        if made is not None:
            return made
        try:
            return _signed(copy.deepcopy(value, _shared(value)), value)
        except Exception:
            return None
    if type(value).__module__ == "numpy" and type(value).__name__ == "ndarray":
        snap = value.copy()
        if snap.dtype.kind in "fc":
            _native()
        return snap
    return None


# A copy of the tuple *value* to compare its contents against, or None. It is
# copied only when it holds a mutable container, and its copy kept only if it
# compares equal, which one of objects without ``__eq__`` does not.
def _tuple_snapshot(value: tuple[Any, ...]) -> Any | None:
    if not _holds_snapshot(value):
        return None
    try:
        snap = _made(value)
    except Exception:  # copied by copy.deepcopy, which may still copy it
        snap = None
    try:
        if snap is None:
            snap = _signed(copy.deepcopy(value, _shared(value)), value)
    except Exception:
        return None
    return snap if _same_contents(value, snap) else None


# The copy of a list, dict, set, OrderedDict or tuple, made natively in one
# pass (_guard_copy): itself when it holds no zero, else a _Signed of it
# whose sets are kept as _keep_sets keeps them. An object in it of another
# type is a leaf (_leaf_kind), which copy.deepcopy copies under the same
# memo, and whose error is raised. None for a container of another type
# (a subclass), which copy.deepcopy copies whole, or one changed while it
# was copied.
def _made(value: Any) -> Any | None:
    if "_guard_copy" not in globals():
        _native()
    made = _guard_copy(value, _plain_tuple, _COPY_HOOKS)
    if made is None:
        return None
    if len(made) == 1:
        return made[0]
    return _Signed.made(*made)


# How _guard_copy takes an object of type *kind*, which is not an exact
# builtin, as copy.deepcopy would copy it and _zeros see it in the copy:
#
# 1. A NumPy float: kept (immutable); _zeros notes any as a value, a zero
#    as a key or member.
# 2. A NumPy integer or bool, a Decimal: kept; a zero noted.
# 3. Copied by copy.deepcopy; never noted.
# 4. Copied by copy.deepcopy; _leaf_zeros tells.
# 5. A float or complex subclass: copied; a zero noted.
# 6. A NumPy array: copied; one of one item told by _leaf_zeros.
# 7. An OrderedDict: copied natively, in its order.
# 8. A NumPy complex number: kept; _leaf_zeros tells.
# 9. An enum, a function, a class, a Fraction: kept (copy.deepcopy gives
#    it back).
# 10. A list, tuple or dict subclass that _same_objects walks: rebuilt
#     natively from its copyreg entry or its ``__reduce_ex__(4)``, as
#     copy.deepcopy rebuilds it; what it holds noted as in a list.
# 11. Another container subclass: rebuilt; what it holds not reached.
# 12. Any other object: rebuilt; nothing in it noted (_zeros does not look
#     into it).
#
# 3 to 6 plus 16 when the type has its own ``__deepcopy__``, which
# _guard_copy calls as copy.deepcopy would; a type with its own
# ``__deepcopy__`` is not rebuilt but copied by it.
def _leaf_kind(kind: type) -> int:
    known = _LEAF_KINDS.get(kind)
    if known is None:
        known = _find_leaf_kind(kind)
        if len(_LEAF_KINDS) < 1024:
            _LEAF_KINDS[kind] = known
    return known


_LEAF_KINDS: dict[type, int] = {}


def _find_leaf_kind(kind: type) -> int:
    if kind is OrderedDict:
        return 7
    if kind.__module__ == "numpy":
        numpy = sys.modules.get("numpy")
        if numpy is not None and issubclass(kind, (numpy.number, numpy.bool_)):
            code = numpy.dtype(kind).kind
            if code in "fiubc":
                return {"f": 1, "c": 8}.get(code, 2)
        copied = 6 if numpy is not None and issubclass(kind, numpy.ndarray) else 4
    elif _is_decimal_type(kind):
        return 2
    elif issubclass(kind, type) or kind in _KEPT:
        return 9
    elif kind.__module__ == "fractions" and kind.__name__ == "Fraction":
        return 9
    elif issubclass(kind, enum.Enum) and not issubclass(kind, (float, complex, tuple, frozenset)):
        return 9 if getattr(kind, "__deepcopy__", None) is enum.Enum.__deepcopy__ else 3 + 16
    elif issubclass(kind, (float, complex)):
        copied = 5
    elif issubclass(kind, (list, tuple, dict, set, frozenset)):
        copied = 4
        if not hasattr(kind, "__deepcopy__"):
            walked = not issubclass(kind, (set, frozenset)) and _walked(kind)
            return 10 if walked else 11
    elif kind.__module__ == "builtins" or kind is types.MethodType:
        copied = 3  # (copy.deepcopy's own)
    else:
        copied = 3
        if not hasattr(kind, "__deepcopy__"):
            return 12
    return copied + 16 if hasattr(kind, "__deepcopy__") else copied


_KEPT = {
    types.FunctionType,
    types.BuiltinFunctionType,
    types.CodeType,
    weakref.ref,
    property,
    type(Ellipsis),
    type(NotImplemented),
}


# How the leaf *value* holds a zero, as _zeros sees it: 0 not, 1 where
# _same_objects reaches it, 2 elsewhere; as a key or member (*member*) by
# _holds_zero alone.
def _leaf_zeros(value: Any, member: bool) -> int:
    if member:
        return 2 if _holds_zero(value) else 0
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        inner = _zeros(value)
        return 0 if inner is None else 1 if inner[-1] else 2
    return 2 if _holds_zero(value) or _numpy_number(value) else 0


# A deepcopy memo under which a copy of *value* shares its frozensets and
# plain tuple subclasses (namedtuples) of exact immutable members, which
# cannot change, as it shares its numbers and tuples of them: the guard
# tells them unchanged by identity.
def _shared(value: Any) -> dict[int, Any]:
    memo: dict[int, Any] = {}
    _share(value, memo, 0)
    return memo


def _share(value: Any, memo: dict[int, Any], depth: int) -> None:
    kind = type(value)
    if (kind is frozenset or (kind is not tuple and _plain_tuple(kind))) and _fixed(value, 0):
        memo[id(value)] = value
        return
    if kind is dict:
        items: Iterable[Any] = (*value, *value.values())
    elif kind in _WALKED:
        items = value
    else:
        return
    if depth < 32:
        for item in items:
            if type(item) in _WALKED or isinstance(item, tuple):
                _share(item, memo, depth + 1)


# Whether *value* is, at any depth, of exact immutable types only: numbers,
# strings, bytes, None, ranges, and tuples, frozensets and plain tuple
# subclasses of them (a subclass of float or str may hold state).
def _fixed(value: Any, depth: int) -> bool:
    kind = type(value)
    if kind in _EXACT:
        return True
    if depth > 32:
        return False
    if kind is frozenset:
        items: Iterator[Any] = frozenset.__iter__(value)
    elif kind is tuple or _plain_tuple(kind):
        items = tuple.__iter__(value)  # (not a subclass's own __iter__)
    else:
        return False
    return all(_fixed(item, depth + 1) for item in items)


_EXACT = {int, float, complex, str, bytes, bool, types.NoneType, range}


# Whether *kind* subclasses tuple with no state of its own (empty
# ``__slots__`` all the way, as a namedtuple) and no comparisons of its own.
def _plain_tuple(kind: type) -> bool:
    plain = _PLAIN_TUPLES.get(kind)
    if plain is None:
        mro = kind.__mro__
        plain = (
            tuple in mro
            and all(
                vars(c).get("__slots__", None) == ()
                and not any(name in vars(c) for name in _COMPARISONS)
                for c in mro[: mro.index(tuple)]
            )
            and not any("__dict__" in vars(c) for c in mro[:-1])
        )
        if len(_PLAIN_TUPLES) < 1024:
            _PLAIN_TUPLES[kind] = plain
    return plain


_PLAIN_TUPLES: dict[type, bool] = {}


_WALKED = {list, tuple, dict, set, frozenset}


# Whether the tuple *value* holds, at any depth, one of _SNAPSHOT or an array.
def _holds_snapshot(value: tuple[Any, ...]) -> bool:
    for item in value:
        if isinstance(item, _SNAPSHOT) or (
            type(item).__module__ == "numpy" and type(item).__name__ == "ndarray"
        ):
            return True
        if isinstance(item, tuple) and _holds_snapshot(item):
            return True
    return False


# A copy of a dict item to compare its contents against, or None when
# a copy does not compare equal to it (an object without ``__eq__``).
def _item_snapshot(value: Any) -> Any | None:
    snap = _snapshot(value)
    if snap is not None:
        return snap
    try:
        snap = copy.deepcopy(value)
    except Exception:
        return None
    return snap if _same_contents(value, snap) else None


def _same_contents(value: Any, snapshot: Any) -> bool:
    if type(value) is not type(snapshot):
        # A copy that holds a zero (_Signed): ``==`` takes 0.0 for -0.0.
        return snapshot.__class__ is _Signed and (
            _same_objects(value, snapshot.copy, snapshot.compare, snapshot.tables)
            or (_same_contents(value, snapshot.copy) and _same_zeros(value, snapshot.zeros))
        )
    if type(value).__name__ == "ndarray":
        if value.shape != snapshot.shape or value.dtype != snapshot.dtype:
            return False
        if value.dtype.kind in "fc":
            # The bits: -0.0 is not 0.0, and NaN in the same places is the same.
            # (An array held in a container was copied without binding them.)
            if "_same_buffers" not in globals():
                _native()
            return _same_buffers(value, snapshot) or _same_bits(value, snapshot)
        return bool((value == snapshot).all())
    try:
        return bool(value == snapshot)
    except Exception:
        return _same_items(value, snapshot)


# Whether the float or complex arrays *value* and *snapshot* (its copy, so
# C-contiguous), of one shape and dtype, hold the same bits. Up to 16 KiB a
# contiguous array's bytes are compared (a copy of each, faster there than
# an elementwise ``==``); else its numbers are read as unsigned integers of
# their size, without a copy, as fast as ``==``: a complex array's real and
# imaginary parts at once when its last axis is contiguous, else each part.
def _same_bits(value: Any, snapshot: Any) -> bool:
    size = value.real.dtype.itemsize
    contiguous = value.flags.c_contiguous
    if size not in (2, 4, 8) or (contiguous and value.nbytes <= 16384):
        return bool(value.tobytes() == snapshot.tobytes())
    bits = f"u{size}"
    if value.dtype.kind == "f":
        return bool((value.view(bits) == snapshot.view(bits)).all())
    try:
        return bool((value.view(bits) == snapshot.view(bits)).all())
    except ValueError:
        return bool(
            (value.real.view(bits) == snapshot.real.view(bits)).all()
            and (value.imag.view(bits) == snapshot.imag.view(bits)).all()
        )


# A sign of zero is the one difference of two equal numbers that ``==``
# does not see (and a zero's type: 0, 0.0 and -0.0 are equal). A container
# whose copy holds no zero is compared by ``==`` alone, as before. One that
# holds some is copied as a _Signed, which keeps where it holds them
# (_zeros). It is first compared natively, as fast as ``==``
# (_same_objects): lists, tuples and dicts walked, floats and complex
# numbers by their bits, other objects by identity, or by ``==`` when the
# zeros are all where that walk reaches (*compare*). When that cannot tell,
# ``==`` holds and the zeros have their signs and types.
class _Signed:
    __slots__ = ("_zeros", "compare", "copy", "kept", "tables")

    def __init__(self, copy: Any, zeros: tuple[Any, ...], value: Any) -> None:
        self.copy = copy
        self._zeros: tuple[Any, ...] | None = zeros
        self.compare = zeros[-1]
        # Each set kept once in its order and split into the members that
        # hold no zero and those that do: _same_objects walks it in step, or
        # takes the former away by ``==`` in any order and compares the
        # latter exactly.
        tables: dict[int, Any] = {}
        try:
            _keep_sets(value, copy, tables, 0)
        except Exception:
            pass  # (a set left out is walked in step, or by the slower path)
        self.kept = tables or None
        # For _same_objects: the native kept sets, found by the set each is
        # of (a binary search, nothing read again on a check).
        self.tables = _kept_sets([kept for _, kept in tables.values()]) if tables else None

    # A _Signed of the copy _guard_copy made: *reached* is its _zeros' last
    # item, and *kept* what _keep_sets keeps of its sets, or None. Its
    # _zeros, which only the slower comparison reads, are found then.
    @classmethod
    def made(cls, copy: Any, reached: bool, kept: dict[int, Any] | None) -> _Signed:
        signed = cls.__new__(cls)
        signed.copy = copy
        signed._zeros = None
        signed.compare = reached
        signed.kept = kept
        signed.tables = _kept_sets([k for _, k in kept.values()]) if kept else None
        return signed

    @property
    def zeros(self) -> tuple[Any, ...]:
        zeros = self._zeros
        if zeros is None:
            zeros = self._zeros = _zeros(self.copy) or (None, None, False, None, (), None, False)
        return zeros


# What _same_objects keeps of each set in the copy *snap* of *value* that
# it reaches, by the set's id: (identity keys of the members that hold a
# zero when a set of up to 64 has up to 2; the native kept set, built
# once: its members in the order of the set it was copied from, those that
# hold no zero, those that do). It holds the copy's members.
def _keep_sets(value: Any, snap: Any, tables: dict[int, Any], depth: int) -> None:
    kind = type(snap)
    if type(value) is not kind or depth > 32:
        return
    if kind is set or kind is frozenset:
        if len(value) != len(snap):
            return
        held = {member: member for member in snap}
        order = tuple(held[member] for member in value)
        zeros = {member: member for member in snap if _holds_zero(member)}
        plain = frozenset(member for member in snap if member not in zeros)
        few = len(snap) <= 64 and len(zeros) <= 2
        keys = tuple(map(_identity_key, zeros)) if few else ()
        tables[id(snap)] = (keys, _kept_set(snap, order, plain, zeros, keys))
        pairs: Iterable[tuple[Any, Any]] = zip(value, order, strict=True)
    elif isinstance(snap, dict):
        # By position (a copy keeps the order): a lookup by key could run a
        # subclass's __missing__ and change *value*.
        if len(value) != len(snap):
            return
        pairs = zip(dict.values(value), dict.values(snap), strict=True)
    elif isinstance(snap, (list, tuple)):
        walk: Callable[[Any], Iterator[Any]] = (
            list.__iter__ if isinstance(snap, list) else tuple.__iter__
        )
        pairs = zip(walk(value), walk(snap), strict=False)
    else:
        return
    for item, copied in pairs:
        if isinstance(copied, (list, tuple, dict, set, frozenset)):
            _keep_sets(item, copied, tables, depth + 1)


# What _guard_copy asks of Python (_made).
_COPY_HOOKS = (_leaf_kind, copy.deepcopy, _leaf_zeros, _keep_sets, copyreg.dispatch_table)


# *snap*, or a _Signed of it when it holds a float zero.
def _signed(snap: Any, value: Any) -> Any:
    try:
        zeros = _zeros(snap)
    except Exception:
        return snap
    if zeros is None:
        return snap
    _native()
    return _Signed(snap, zeros, value)


# Binds the native comparisons of copies, on the first copy that needs them.
def _native() -> None:
    global _same_objects, _same_buffers, _identity_key, _kept_set, _kept_sets, _guard_copy
    if "_guard_copy" not in globals():
        from .._native import _cudaq_pulse_native as native

        _same_objects, _identity_key = native.same_objects, native.identity_key
        _kept_set, _kept_sets = native.kept_set, native.kept_sets
        _same_buffers, _guard_copy = native.same_buffers, native.guard_copy


# Whether *value* is a zero number (a float, a complex number with a zero
# part, an int or a bool, Python's or NumPy's), or an immutable container
# that holds one: what an equal value may hold with the other sign or of
# another type. A subclass's own ``==`` is not asked (a time compares with
# a time only).
def _holds_zero(value: Any) -> bool:
    if isinstance(value, float):
        return float.__eq__(value, 0.0) is True
    if isinstance(value, complex):
        return bool(complex.real.__get__(value) == 0 or complex.imag.__get__(value) == 0)
    if type(value) in (int, bool):
        return not value
    if _is_decimal(value):
        return bool(value.is_zero())
    if isinstance(value, (tuple, frozenset)):
        return any(map(_holds_zero, value))
    if _numpy_number(value, "fciub"):
        if value.dtype.kind == "c":
            return bool(value.real == 0 or value.imag == 0)
        return bool(value == 0)
    return False


# Whether *value* is a decimal.Decimal (which has a signed zero too).
def _is_decimal(value: Any) -> bool:
    return _is_decimal_type(type(value))


def _is_decimal_type(kind: type) -> bool:
    return kind.__name__ == "Decimal" and kind.__module__ in ("decimal", "_decimal")


# Whether *value*, which equals *expected*, is of its type and has its sign
# of zero, at any depth of a tuple or frozenset: ``0.0 == -0.0`` and
# ``(0.0,) == (-0.0,)`` hold, but a kernel's ``math.copysign(1, x)`` tells
# them apart. A frozenset holds at most one member equal to a given one.
def _same_value(value: Any, expected: Any) -> bool:
    if value is expected:
        return True
    if type(value) is not type(expected):
        return False
    if isinstance(value, float):
        return math.copysign(1.0, value) == math.copysign(1.0, expected)
    if isinstance(value, complex):
        return _same_value(value.real, expected.real) and _same_value(value.imag, expected.imag)
    if isinstance(value, tuple):
        return all(map(_same_value, value, expected))
    if isinstance(value, frozenset):
        held = {member: member for member in expected}
        return all(_same_value(member, held.get(member)) for member in value)
    if _is_decimal(value):
        return bool(value.is_signed() == expected.is_signed())
    if type(value).__module__ == "numpy":
        if type(value).__name__ == "ndarray":
            return _same_contents(value, expected)
        return bool(value.tobytes() == expected.tobytes())
    return True


# Where the container copy *snap* holds a value that ``==`` does not tell
# from its other sign of zero or another type, or None when it holds none:
# ``(get, pack, star, bits, others, members, reached)``. *get* takes the
# exact floats that are zero, the exact complex numbers with a zero part and
# the int and bool zeros (None: every item of a list or tuple), and *pack*
# gives their bits, to compare with *bits*: a struct of doubles (called with
# the items as arguments, *star*) when they are all floats, else marshal
# (which writes a number by its bits and its type). *others* are ``(key,
# item, nested)`` of the rest, compared each by itself (_same_zeros of the
# _zeros of a nested container, else _same_value of the item); *members*
# the set members or dict keys that hold a zero, by themselves; *reached*
# whether _same_objects may compare the rest by ``==``.
def _zeros(snap: Any) -> tuple[Any, ...] | None:
    if isinstance(snap, dict):
        pairs: Iterable[tuple[Any, Any]] = snap.items()
        keys: Iterable[Any] = snap
    elif isinstance(snap, (list, tuple)):
        pairs, keys = enumerate(snap), ()
    elif isinstance(snap, (set, frozenset)):
        pairs, keys = (), snap
    else:
        return None
    packed: list[Any] = []
    floats = True
    others: list[tuple[Any, Any, bool]] = []
    for key, item in pairs:
        kind = type(item)
        if kind is float:
            if item == 0:
                packed.append(key)
        elif kind is complex or kind is int or kind is bool:
            if _holds_zero(item):
                packed.append(key)
                floats = False
        elif kind in (str, bytes, types.NoneType):
            continue
        elif isinstance(item, (list, tuple, dict, set, frozenset)):
            inner = _zeros(item)
            if inner is not None:
                others.append((key, inner, True))
        elif _holds_zero(item) or _numpy_number(item):
            others.append((key, item, False))
    members = {member: member for member in keys if _holds_zero(member)}
    if not packed and not others and not members:
        return None
    # Whether every zero is where _same_objects reaches: in lists, tuples
    # and dicts, as an exact float or complex number (an int or bool zero
    # that becomes a float is a change of type it sees).
    reached = (
        _walked(type(snap))
        and not members
        and all(nested and item[-1] for _, item, nested in others)
    )
    get: Any = None
    pack: Any = None
    bits = None
    star = floats
    if packed:
        # Every item of a list or tuple is packed as it is (marshal takes no
        # subclass of either); else itemgetter takes them, as a tuple: of
        # one key it gives the item, of two a tuple.
        whole = len(packed) == len(snap) and (
            type(snap) in (list, tuple) or (star and isinstance(snap, (list, tuple)))
        )
        if not whole:
            get = itemgetter(*packed) if len(packed) > 1 else itemgetter(packed[0], packed[0])
        items = snap if get is None else get(snap)
        pack = struct.Struct(f"{len(items)}d").pack if star else marshal.dumps
        bits = _pack(items, pack, star)
    return (get, pack, star, bits, tuple(others), members or None, reached)


# Whether _same_objects walks a container of type *kind*: a list, tuple or
# dict, or a subclass that keeps its comparisons (a namedtuple, a
# defaultdict). Any of the six makes the type's own rich comparison, which
# the native walk declines, so this declines it too.
def _walked(kind: type) -> bool:
    for base in (list, tuple, dict):
        if issubclass(kind, base):
            mro = kind.__mro__
            return not any(name in vars(c) for c in mro[: mro.index(base)] for name in _COMPARISONS)
    return False


_COMPARISONS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")


def _pack(items: Any, pack: Any, star: bool) -> bytes:
    packed: bytes = pack(*items) if star else pack(items, 2)
    return packed


# Whether *value* is a NumPy scalar, or an array of one item (which ``==``
# in a list reads as one truth value), of one of the dtype *kinds*: float
# or complex by default; with "iub" an integer or bool too (whose zero
# equals the other zeros).
def _numpy_number(value: Any, kinds: str = "fc") -> bool:
    if type(value).__module__ != "numpy":
        return False
    dtype = getattr(value, "dtype", None)
    return dtype is not None and dtype.kind in kinds and getattr(value, "size", 0) == 1


# Whether *value*, which ``==`` takes for the copy *zeros* was made of,
# holds the same signs of zero there.
def _same_zeros(value: Any, zeros: tuple[Any, ...]) -> bool:
    get, pack, star, bits, others, members, _ = zeros
    if pack is not None:
        items = value if get is None else get(value)
        if _pack(items, pack, star) != bits:
            return False
        # struct packs 0 as 0.0: a float zero that became an int is a change.
        if star and set(map(type, items)) != {float}:
            return False
    for key, item, nested in others:
        if not (_same_zeros if nested else _same_value)(value[key], item):
            return False
    if members is not None:
        for member in filter(members.__contains__, value):
            if not _same_value(member, members[member]):
                return False
    return True


# Whether the containers *value* and *snapshot*, which ``==`` cannot compare
# (a list of arrays), hold the same contents, compared item by item.
def _same_items(value: Any, snapshot: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return len(value) == len(snapshot) and all(map(_same_contents, value, snapshot))
    if isinstance(value, dict):
        return value.keys() == snapshot.keys() and all(
            _same_contents(item, snapshot[key]) for key, item in value.items()
        )
    return False


# What finding reads and generating checks use is made when the first guard
# is built, not at import: _reads is until then a stub that calls _load, which
# binds _reads, _generated and the code cache. A guard upgrades only after it
# was built, so _generated is always bound by then.
def _load() -> None:
    global _reads, _generated, _CODE, _CODE_LIMIT, _CODE_LOCK
    import threading

    # A code's canonical opcodes are read as bytes: 1 in is_read at a global
    # or closure read; end_mark follows the last instruction.
    is_read = bytearray(256)
    is_read[bc.LOAD_GLOBAL] = is_read[bc.LOAD_DEREF] = 1
    end_mark = b"\xff\xff"
    # Instructions that push one value and read nothing from the stack.
    push_one = frozenset({bc.LOAD_CONST, bc.LOAD_FAST, bc.LOAD_DEREF, bc.LOAD_GLOBAL})
    op_of = itemgetter(0)
    arg_of = itemgetter(1)
    # The reads of each code object; equal code objects read the same names.
    cache: dict[types.CodeType, list[_Read]] = {}
    limit = 4096

    def reads(code: types.CodeType) -> list[_Read]:
        """``(kind, name, attribute chain, indexed)`` for each global or closure
        read; *indexed* when the value read is subscripted at once with a key
        pushed by one instruction, so nothing else ever holds it."""
        if code in cache:
            return cache[code]
        try:
            prog = bc.decode(code)
        except Exception:
            return []
        instrs = prog.instrs
        ops = bytes(map(op_of, instrs)) + end_mark
        cellvars = code.co_cellvars
        found: list[_Read] = []
        for start in compress(range(len(instrs)), ops.translate(is_read)):
            op, arg = instrs[start]
            if op == bc.LOAD_GLOBAL:
                kind = "g"
            elif arg not in cellvars:
                kind = "c"
            else:
                continue
            end = start + 1
            while ops[end] == bc.LOAD_ATTR:
                end += 1
            chain = () if end == start + 1 else tuple(map(arg_of, instrs[start + 1 : end]))
            found.append((kind, arg, chain, ops[end] in push_one and ops[end + 1] == bc.SUBSCR))
        if len(cache) >= limit:
            cache.clear()
        cache[code] = found
        return found

    def generated(plan: tuple[tuple[Any, ...], ...]) -> Callable[[], bool]:
        """The guard's check as one generated function, its code compiled once
        per source (a bounded cache, safe to share between threads). The
        guards of one source share its globals too: what differs between them
        is in their closures, so a guard run after another of its source
        finds the code's global reads still specialized for it."""
        src, values = _source(plan)
        make = _CODE.get(src)
        if make is None:
            namespace: dict[str, Any] = {
                "_B": vars(builtins),
                "_same": _same_contents,
                "_so": globals().get("_same_objects"),
                "_sb": globals().get("_same_buffers"),
                "_exact": _same_value,
                "_cs": math.copysign,
            }
            exec(compile(src, "<pulse guard>", "exec"), namespace)
            with _CODE_LOCK:
                if len(_CODE) >= _CODE_LIMIT:
                    _CODE.clear()
                make = _CODE.setdefault(src, namespace["_make"])
        check: Callable[[], bool] = make(*values)
        return check

    _CODE, _CODE_LIMIT, _CODE_LOCK = {}, 256, threading.Lock()
    _reads, _generated = reads, generated


def _reads(code: types.CodeType) -> list[_Read]:
    _load()
    return _reads(code)


# Where a step reads its value from: a module global, a global that falls back
# to the builtins, a closure cell, an attribute or an item of an earlier
# step's value.
_GLOBAL, _OR_BUILTIN, _CELL, _ATTR, _ITEM = 0, 1, 2, 3, 4
# How a step compares the value it reads with the one seen at trace time.
# A plan compares an immutable value by _EQUAL_VALUE: an equal value that is
# another object also has to have its signs of zero and types (_same_value).
# The generated check splits that (_zero_how): _EQUAL_VALUE for a value that
# holds no zero, _EQUAL_SIGNED for one that does, _EQUAL_ZERO for a float
# zero, whose sign is compared in the step.
_SAME_OBJECT, _EQUAL_VALUE, _EQUAL_METHOD, _EQUAL_SIGNED, _EQUAL_ZERO = 0, 1, 2, 3, 4


# How the generated check compares the immutable *value* that a step
# compares by value: found once, as the check is generated, not each time a
# guard is built. A value whose zeros cannot be told (one that poses as a
# number) is compared by value only, as before signs of zero were.
def _zero_how(value: Any) -> int:
    try:
        if not _holds_zero(value):
            return _EQUAL_VALUE
    except Exception:
        return _EQUAL_VALUE
    return _EQUAL_ZERO if type(value) is float else _EQUAL_SIGNED


# A guard runs as closures over its steps until it holds this many times;
# then it runs as one generated function (as fast as the reads written out),
# whose compiled code is shared by every guard of the same source.
UPGRADE_AFTER = 2


# The guard's check as closures: runs *plan*, true while no step fails.
#
# A step is ``(None, keys, names, -1, 0, globals, None)``, failing when a
# name is bound in *globals* (whose ``keys()`` these are), or ``(source, a,
# b, register, how, expected, snapshot)``: it reads a value (``a[b]``,
# ``a[b]`` else the builtin ``b``, ``a.cell_contents``, or the attribute or
# item ``b`` of the value in register ``a``), compares it with *expected*
# (and its contents with *snapshot*) and keeps it in *register* (``-1``: no
# later step reads it). Registers live in the call, so threads may check
# one guard at once. With *upgrade*, the check counts its calls and, at
# UPGRADE_AFTER, runs (and from then on is) the check *upgrade* returns.
def _closures(
    plan: tuple[tuple[Any, ...], ...],
    registers: int,
    upgrade: Callable[[], Callable[[], bool]] | None = None,
) -> Callable[[], bool]:
    builtin = vars(builtins)
    same = _same_contents
    calls = 0
    upgraded: Callable[[], bool] | None = None

    def check() -> bool:
        nonlocal calls, upgraded
        if upgrade is not None:
            if upgraded is not None:
                # Called through a reference taken before the upgrade.
                return upgraded()
            calls += 1
            if calls >= UPGRADE_AFTER:
                upgraded = upgrade()
                return upgraded()
        values: list[Any] = [None] * registers
        try:
            for source, a, b, register, how, expected, snapshot in plan:
                if source is None:
                    if not a.isdisjoint(b):
                        return False
                    continue
                if source == _GLOBAL:
                    value = a[b]
                elif source == _ATTR:
                    value = getattr(values[a], b)
                elif source == _CELL:
                    value = a.cell_contents
                elif source == _ITEM:
                    value = values[a][b]
                else:
                    value = a[b] if b in a else builtin[b]
                if value is not expected:
                    if how == _SAME_OBJECT:
                        return False
                    if how == _EQUAL_VALUE:
                        # (Equal and of its type, it also has its signs of zero.)
                        if (
                            value.__class__ is not expected.__class__
                            or value != expected
                            or not _same_value(value, expected)
                        ):
                            return False
                    elif value != expected:
                        return False
                if snapshot is not None and not same(value, snapshot):
                    return False
                if register >= 0:
                    values[register] = value
        except Exception:
            return False
        return True

    return check


# The generated form of *plan*: the same reads, in the same order, with
# the same comparisons, as the source of ``_make`` and the values it takes.
# The source holds only the plan's shape and names, so guards of one kernel
# share it; each guard's values are its closure's.
def _source(plan: tuple[tuple[Any, ...], ...]) -> tuple[str, list[Any]]:
    names: list[str] = []
    values: list[Any] = []

    def take(name: str, value: Any) -> str:
        names.append(name)
        values.append(value)
        return name

    lines: list[str] = []
    for k, (source, a, b, register, how, expected, snapshot) in enumerate(plan):
        if source is None:
            g = take(f"_g{k}", expected)
            tests = " or ".join(f"{name!r} in {g}" for name in sorted(b))
            lines.append(f"if {tests}: return False")
            continue
        if source == _GLOBAL:
            expr = f"{take(f'_a{k}', a)}[{b!r}]"
        elif source == _OR_BUILTIN:
            m = take(f"_a{k}", a)
            expr = f"({m}[{b!r}] if {b!r} in {m} else _B[{b!r}])"
        elif source == _CELL:
            expr = f"{take(f'_a{k}', a)}.cell_contents"
        elif source == _ATTR:
            expr = f"r{a}.{b}"
        else:
            expr = f"r{a}[{take(f'_b{k}', b)}]"
        var = f"r{register}" if register >= 0 else "v"
        take(f"_e{k}", expected)
        lines.append(f"{var} = {expr}")
        if how == _EQUAL_VALUE:
            how = _zero_how(expected)
        if how == _EQUAL_VALUE:
            lines.append(
                f"if {var} is not _e{k} and ({var}.__class__ is not _e{k}.__class__"
                f" or {var} != _e{k}): return False"
            )
        elif how == _EQUAL_ZERO:
            lines.append(
                f"if {var} is not _e{k} and ({var}.__class__ is not float"
                f" or {var} != _e{k} or _cs(1.0, {var}) != _cs(1.0, _e{k})): return False"
            )
        elif how == _EQUAL_SIGNED:
            lines.append(
                f"if {var} is not _e{k} and ({var}.__class__ is not _e{k}.__class__"
                f" or {var} != _e{k} or not _exact({var}, _e{k})): return False"
            )
        elif how == _EQUAL_METHOD:
            lines.append(f"if {var} is not _e{k} and {var} != _e{k}: return False")
        else:
            lines.append(f"if {var} is not _e{k}: return False")
        if snapshot is None:
            continue
        # The typed fast path: a copy that holds a zero, or a float or
        # complex array, is compared natively first (_Signed, _same_buffers);
        # _same tells only when that cannot.
        s = take(f"_s{k}", snapshot)
        if snapshot.__class__ is _Signed:
            c = take(f"_c{k}", snapshot.copy)
            kept = None if snapshot.kept is None else snapshot.kept.get(id(snapshot.copy))
            if kept is not None and kept[0]:
                # A set with few members that hold a zero: ``==``, and the
                # set holds those very objects (identity keys), in bytecode.
                held = " and ".join(
                    f"{take(f'_k{k}_{i}', key)} in {var}" for i, key in enumerate(kept[0])
                )
                fast = f"({var}.__class__ is {c}.__class__ and {var} == {c} and {held})"
            else:
                # The outermost set's own kept tuple when it is the only set
                # kept: no lookup by its id.
                tables = (
                    kept[1]
                    if kept is not None and snapshot.kept is not None and len(snapshot.kept) == 1
                    else snapshot.tables
                )
                t = "None" if tables is None else take(f"_t{k}", tables)
                fast = f"_so({var}, {c}, {snapshot.compare!r}, {t})"
        elif type(snapshot).__name__ == "ndarray" and snapshot.dtype.kind in "fc":
            fast = f"_sb({var}, {s})"
        else:
            lines.append(f"if not _same({var}, {s}): return False")
            continue
        lines.append(f"if not ({fast} or _same({var}, {s})): return False")
    body = "".join(f"            {line}\n" for line in lines) or "            pass\n"
    src = (
        f"def _make({', '.join(names)}):\n"
        "    def _guard():\n"
        "        try:\n"
        f"{body}"
        "        except Exception:\n"
        "            return False\n"
        "        return True\n"
        "    return _guard\n"
    )
    return src, values


class Guard:
    """Re-reads a kernel's globals and closures; true while none changed.

    ``check`` starts as closures over the guard's steps and becomes generated
    code once the guard has held UPGRADE_AFTER times.
    """

    __slots__ = ("check", "reads", "impure", "plan", "registers", "__weakref__")

    def __init__(
        self,
        check: Callable[[], bool],
        reads: int,
        impure: bool,
        plan: tuple[tuple[Any, ...], ...],
        registers: int,
    ) -> None:
        self.check = check
        self.reads = reads
        self.impure = impure
        self.plan = plan
        self.registers = registers


# Append to *lines* a line for each attribute the trace read off an object
# that the guard compares only by identity (``c = cfg; c.amp``, or a
# helper's or method's read off its parameter or ``self``), and that the
# kernel does not read as a chain (``cfg.amp``). *items* holds the reads by
# the object's id; an attribute read off an attribute is followed in turn,
# in a register from *registers* on.
def _attribute_lines(
    lines: list[list[Any]],
    items: Mapping[int, list[tuple[Any, Any]]],
    parents: set[int],
    escaped: set[int],
    registers: int,
) -> None:
    chained = {(line[2], line[3]) for line in lines if line[0] is not None and line[1] == _ATTR}
    done: set[int] = set()
    for line in lines:
        register = line[0]
        if register is None:
            continue
        value = line[4]
        read = items.get(id(value))
        if (
            read is None
            or register < 0
            or id(value) in done
            or value.__class__ in _SNAPSHOT
            or type(value).__name__ == "ndarray"
            or _immutable(value)
        ):
            continue
        done.add(id(value))
        parents.add(register)
        for name, _ in read:
            if (register, name) in chained:
                continue
            try:
                attribute = getattr(value, name)
            except Exception:
                continue
            child = -1
            if id(attribute) in items:
                child = registers
                registers += 1
            # Not known to be only subscripted: a dict is compared whole.
            escaped.add(id(attribute))
            lines.append([child, _ATTR, register, name, attribute, False])


def _attributes(value: Any) -> list[str]:
    """The attributes to compare of an object a kernel was passed and is
    cached for by identity: a dataclass's fields, else what its ``__dict__``
    holds and its ``__slots__`` declare; none for a class, module or
    function, or cudaq_pulse's own."""
    cls = type(value)
    code = (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)
    if isinstance(value, code) or cls.__module__.partition(".")[0] == "cudaq_pulse":
        return []
    fields = getattr(cls, "__dataclass_fields__", None)
    if fields is None:
        held = getattr(value, "__dict__", None)
        fields = [*(held if isinstance(held, dict) else ()), *_slots(cls)]
    return [name for name in fields if name.isidentifier() and not keyword.iskeyword(name)]


def _slots(cls: type) -> list[str]:
    """The attributes the ``__slots__`` of *cls* and its bases declare, each
    by the name it is stored under (``__x`` of a class ``C`` as ``_C__x``)."""
    names: dict[str, None] = {}
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__", ())
        owner = base.__name__.lstrip("_")
        for name in [slots] if isinstance(slots, str) else slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if owner and name.startswith("__") and not name.endswith("__"):
                name = f"_{owner}{name}"
            names[name] = None
    return list(names)


def _argument_reads(code: types.CodeType, name: str) -> list[tuple[str, ...]] | None:
    """The attribute chains *code* reads off its parameter *name*
    (``p.amplitude``), or None when it uses the parameter otherwise: passes
    it on, stores it or keeps it in a closure."""
    if name in code.co_cellvars:
        return None
    try:
        instrs = bc.decode(code).instrs
    except Exception:
        return None
    other = (
        bc.STORE_FAST,
        bc.STORE_FAST_MAYBE,
        bc.DELETE_FAST,
        bc.LOAD_FAST_AND_CLEAR,
        bc.LOAD_DEREF,
        bc.STORE_DEREF,
    )
    chains: list[tuple[str, ...]] = []
    for start, (op, arg) in enumerate(instrs):
        if op == bc.LOAD_FAST and arg == name:
            end = start + 1
            while end < len(instrs) and instrs[end][0] == bc.LOAD_ATTR:
                end += 1
            if end == start + 1:
                return None
            chains.append(tuple(attr for _, attr in instrs[start + 1 : end]))
        elif op in other and arg == name:
            return None
    return chains


# Whether a read of *chain* off *value* meets a method, which may read any
# attribute of its object.
def _meets_method(value: Any, chain: tuple[str, ...]) -> bool:
    for attr in chain:
        try:
            value = getattr(value, attr)
        except Exception:
            return False
        if isinstance(value, (types.MethodType, types.BuiltinMethodType)):
            return True
    return False


def pin_arguments(
    guard: Guard, fn: types.FunctionType, pinned: Iterable[tuple[str | None, Any]]
) -> Guard:
    """*guard*, extended to compare the static arguments *pinned* that the
    cache keys by the object itself, so a change in place is seen:
    ``(parameter, value)``, or ``(None, value)`` for a value in a tuple, list
    or dict argument. An array or a container is compared by a copy of its
    contents, as a global is; an object by the attribute chains *fn* reads
    off its parameter (``p.amplitude``), or by all its attributes
    (``_attributes``) when *fn* uses it otherwise or calls a method of it.
    """
    if guard.impure:
        return guard
    plan = list(guard.plan)
    registers = guard.registers
    seen: set[int] = set()

    def whole(value: Any, source: int, a: Any, b: Any, depth: int) -> None:
        nonlocal registers
        if _immutable(value):
            plan.append((source, a, b, -1, _EQUAL_VALUE, value, None))
            return
        if isinstance(value, (types.MethodType, types.BuiltinMethodType)):
            plan.append((source, a, b, -1, _EQUAL_METHOD, value, None))
            return
        snap = _snapshot(value)
        names = (
            []
            if snap is not None or id(value) in seen or depth > _MAX_HELPER_DEPTH
            else _attributes(value)
        )
        if snap is None and not names and source == _GLOBAL:
            return  # Only its identity, which the cache key holds.
        register = -1
        if names:
            seen.add(id(value))
            register = registers
            registers += 1
        plan.append((source, a, b, register, _SAME_OBJECT, value, snap))
        for name in names:
            try:
                attribute = getattr(value, name)
            except Exception:
                continue
            whole(attribute, _ATTR, register, name, depth + 1)

    for name, value in pinned:
        reads = None
        if name is not None and _attributes(value):
            reads = _argument_reads(fn.__code__, name)
        if reads is None or any(_meets_method(value, chain) for chain in reads):
            whole(value, _GLOBAL, (value,), 0, 0)
            continue
        # The registers of the argument and of each attribute read off it
        # that a longer chain reads on from.
        parents: dict[tuple[str, ...], int] = {(): registers}
        plan.append((_GLOBAL, (value,), 0, registers, _SAME_OBJECT, value, None))
        registers += 1
        for chain in dict.fromkeys(reads):
            parent = value
            for n, attr in enumerate(chain, start=1):
                try:
                    child = getattr(parent, attr)
                except Exception:
                    break
                if n == len(chain):
                    whole(child, _ATTR, parents[chain[: n - 1]], attr, 1)
                elif chain[:n] not in parents:
                    parents[chain[:n]] = registers
                    registers += 1
                    step = (_ATTR, parents[chain[: n - 1]], attr, parents[chain[:n]])
                    plan.append((*step, _SAME_OBJECT, child, _snapshot(child)))
                parent = child
    pinned_guard = Guard(_always_false, guard.reads, False, tuple(plan), registers)
    steps = pinned_guard.plan
    ref = weakref.ref(pinned_guard)

    def upgrade() -> Callable[[], bool]:
        check = _generated(steps)
        held = ref()
        if held is not None:
            held.check = check
        return check

    pinned_guard.check = _closures(steps, registers, upgrade)
    return pinned_guard


def build_guard(
    fn: types.FunctionType,
    *,
    impure: bool = False,
    dict_items: _TraceReads | None = None,
    dict_whole: Collection[int] = (),
) -> Guard:
    """The guard for *fn*, from the values its reads have right now.

    *impure* marks a trace that evaluated a host call whose result may change
    between calls (``random.random()``); its guard never holds. *dict_items*
    records item and attribute reads as ``(id(obj), key) -> (obj, key, value)``
    and indirect helpers as ``function -> function``. *dict_whole* holds the
    ids of dicts iterated or tested with ``in``; without *dict_items* every
    dict is compared whole.
    """
    if impure:
        return Guard(_always_false, 0, True, (), 0)

    # [register, source, a, b, value, item] for each value to compare,
    # planned once every read is known; [None, globals, name] for a name
    # unbound at trace time.
    lines: list[list[Any]] = []
    slots: dict[tuple[Any, ...], int] = {}
    visited: set[int] = set()
    # Values some read uses other than by an immediate subscript.
    escaped: set[int] = set()
    # Registers a later step reads an attribute or item of.
    parents: set[int] = set()

    # *indexed* is false, or (visited, follow) for a value read by an
    # immediate subscript: what walking the functions of a list or tuple
    # takes. Given by the call, so that a guard with no such read makes no
    # closure, and runs no bytecode, that it did not before. Not (visited,
    # walk): walk would then hold itself, one more cell for every guard.
    def bind(
        value: Any, source: int, a: Any, b: Any, key: tuple[Any, ...], indexed: Any = False
    ) -> int:
        if indexed:
            if type(value) in (list, tuple) and key not in slots:
                # Walk a sequence once per read path; resolve specific
                # items if guarding large helper tables becomes costly.
                seen, follow_helper = indexed
                for item in value:
                    # Closures sharing a code object can hold different cells.
                    if isinstance(item, types.FunctionType) and id(item) not in seen:
                        seen.add(id(item))
                        seen.discard(id(item.__code__))
                        # walk(item, 0), whatever the module of *item*: follow
                        # walks the function a kernel holds at its depth + 1,
                        # and skips a function of the package given as itself.
                        follow_helper(types.SimpleNamespace(__pulse_kernel_fn__=item), -1)
        else:
            escaped.add(id(value))
        register = slots.get(key)
        if register is not None:
            return register
        register = len(slots)
        slots[key] = register
        if source in (_ATTR, _ITEM):
            parents.add(a)
        lines.append([register, source, a, b, value, False])
        return register

    def walk(func: types.FunctionType, depth: int) -> None:
        if id(func.__code__) in visited or depth > _MAX_HELPER_DEPTH:
            return
        visited.add(id(func.__code__))
        fn_globals = func.__globals__
        freevars = func.__code__.co_freevars
        cells = func.__closure__ or ()
        for kind, name, chain, indexed in _reads(func.__code__):
            if kind == "g":
                if name in fn_globals:
                    value = fn_globals[name]
                    source = _GLOBAL
                elif name in vars(builtins):
                    value = vars(builtins)[name]
                    source = _OR_BUILTIN
                else:
                    # Unresolved at trace time: a later binding must retrace.
                    lines.append([None, fn_globals, name])
                    continue
                key: tuple[Any, ...] = ("g", id(fn_globals), name)
                register = bind(
                    value,
                    source,
                    fn_globals,
                    name,
                    key,
                    indexed and not chain and (visited, follow),
                )
            else:
                if name not in freevars:
                    continue
                cell = cells[freevars.index(name)]
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                key = ("c", id(cell))
                register = bind(
                    value, _CELL, cell, None, key, indexed and not chain and (visited, follow)
                )
            follow(value, depth)
            for n, attr in enumerate(chain, start=1):
                try:
                    value = getattr(value, attr)
                except Exception:
                    break
                key = (*key, attr)
                register = bind(
                    value,
                    _ATTR,
                    register,
                    attr,
                    key,
                    indexed and n == len(chain) and (visited, follow),
                )
                follow(value, depth)

    def follow(value: Any, depth: int) -> None:
        if isinstance(value, types.FunctionType):
            module = getattr(value, "__module__", "") or ""
            if not module.startswith("cudaq_pulse."):
                walk(value, depth + 1)
        inner = getattr(value, "__pulse_kernel_fn__", None)
        if isinstance(inner, types.FunctionType):
            walk(inner, depth + 1)

    walk(fn, 0)
    items: dict[int, list[tuple[Any, Any]]] = {}
    if dict_items:

        def walk_indirect(helper: types.FunctionType) -> None:
            # Closures sharing a code object can hold different cells.
            if id(helper) not in visited:
                visited.add(id(helper))
                visited.discard(id(helper.__code__))
                walk(helper, 0)

        for record in dict_items.values():
            if isinstance(record, types.FunctionType):
                walk_indirect(record)
            else:
                container, index, value = record
                items.setdefault(id(container), []).append((index, value))
                if isinstance(value, types.FunctionType) and type(container) is dict:
                    walk_indirect(value)
        _attribute_lines(lines, items, parents, escaped, len(slots))
    plan: list[tuple[Any, ...]] = []
    # The globals of the step that tests unbound names, while it is the last.
    unbound_in: dict[str, Any] | None = None
    # The items of a dict compared at the items read are appended to *lines*
    # as it is planned, and so planned after it by this same loop.
    for line in lines:
        if line[0] is None:
            _, fn_globals, name = line
            # Unbound names in a row are tested together, each once.
            if unbound_in is fn_globals:
                _, keys, names, *rest = plan[-1]
                plan[-1] = (None, keys, names | {name}, *rest)
            else:
                plan.append((None, fn_globals.keys(), frozenset((name,)), -1, 0, fn_globals, None))
                unbound_in = fn_globals
            continue
        unbound_in = None
        register, source, a, b, value, item = line
        kept = register if register in parents else -1
        if _immutable(value):
            plan.append((source, a, b, kept, _EQUAL_VALUE, value, None))
        elif isinstance(value, (types.MethodType, types.BuiltinMethodType)):
            # A bound method is made anew on every attribute read; two are
            # equal when they bind the same function to the same object.
            plan.append((source, a, b, kept, _EQUAL_METHOD, value, None))
        elif (
            value.__class__ is dict
            and dict_items is not None
            and id(value) not in escaped
            and id(value) not in dict_whole
        ):
            # Only subscripted: the items read are all the trace used.
            read_items = items.get(id(value), ())
            if read_items:
                parents.add(register)
                kept = register
            plan.append((source, a, b, kept, _SAME_OBJECT, value, None))
            for index, read in read_items:
                # What the trace did with an item is not known: compare it whole.
                escaped.add(id(read))
                lines.append([-1, _ITEM, register, index, read, True])
        else:
            snap = _item_snapshot(value) if item else _snapshot(value)
            plan.append((source, a, b, kept, _SAME_OBJECT, value, snap))
    guard = Guard(_always_false, len(slots), False, tuple(plan), max(parents, default=-1) + 1)
    steps = guard.plan
    ref = weakref.ref(guard)

    def upgrade() -> Callable[[], bool]:
        # Threads that upgrade one guard at once each set an equal check.
        check = _generated(steps)
        held = ref()
        if held is not None:
            held.check = check
        return check

    guard.check = _closures(steps, guard.registers, upgrade)
    return guard
