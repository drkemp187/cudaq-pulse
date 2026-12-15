// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// nanobind Python bindings for cudaq-pulse MLIR dialects and passes.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"

#include <dlfcn.h>
#include <pthread.h>

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Dialect/Simulation/Simulation.h"

#include "BindingsCoupled.h"
#include "CalibrationDefinitions.h"
#include "ContextDialects.h"
#include "CoupledSites.h"
#include "DetectorLeases.h"
#include "DriveTones.h"
#include "HoldWaits.h"
#include "InPlacePool.h"
#include "LengthInference.h"
#include "Lines.h"
#include "ModuleLoader.h"
#include "SegmentBoundaries.h"
#include "TimingBreaks.h"
#include "WithoutCouplingLines.h"
#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/ToneChanges.h"
#include "cudaq-pulse/Analysis/Turns.h"

// This file is compiled twice (BindingsCoupled.h): as the extension's
// bindings, and, by bindingsCoupled.cpp, as the decoder and the event walks
// of a program that holds a coupling line.
#ifndef PULSE_BINDINGS_COUPLED
#define PULSE_BINDINGS_COUPLED 0
#endif

#if PULSE_BINDINGS_COUPLED
// The variant of the line trace and of the timing accessors that knows the
// ops of a coupling line, as pulse::coupled:: (see Variant.h).
#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"
#endif
#include "cudaq-pulse/Dialect/Classical/Answers.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "cudaq-pulse/Transforms/ProgramWindow.h"

#include "cudaq-pulse/Dialect/CuDensityMat/CuDensityMatDialect.h.inc"
#include "cudaq-pulse/Dialect/QOp/QOpDialect.h.inc"

namespace nb = nanobind;

// Generated at build time by cmake/write_build_stamp.cmake.
extern const char *const cudaqPulseBuildStamp;

namespace pulse {
/// One round of each scf.for of `module`, before line delays
/// (StatedPeriods.cpp).
void readLoopRounds(
    mlir::ModuleOp module,
    llvm::function_ref<void(mlir::scf::ForOp, int64_t, int64_t, int64_t)> each);
} // namespace pulse

namespace {

/// Item `index` of `list`, which has more items than that. Without the GIL
/// another thread could replace and free a borrowed item, so the item is
/// then a new reference; with it, the item is borrowed from `list`, which
/// the caller keeps alive. Under the limited API (Py_LIMITED_API), which
/// the sources still compile against (tools/check-limited-api.py),
/// NB_LIST_GET_ITEM is PyList_GetItem, which can fail.
#ifdef Py_GIL_DISABLED
nb::object listItem(nb::handle list, size_t index) {
  PyObject *item =
      PyList_GetItemRef(list.ptr(), static_cast<Py_ssize_t>(index));
  if (!item)
    throw nb::python_error();
  return nb::steal(item);
}
#else
nb::handle listItem(nb::handle list, size_t index) {
  PyObject *item = NB_LIST_GET_ITEM(list.ptr(), static_cast<Py_ssize_t>(index));
#ifdef Py_LIMITED_API
  if (!item)
    throw nb::python_error();
#endif
  return item;
}
#endif

/// The length of the list `list`: read in place where the API allows.
inline Py_ssize_t listSize(PyObject *list) {
#ifdef Py_LIMITED_API
  return PyList_Size(list);
#else
  return PyList_GET_SIZE(list);
#endif
}

/// The first index from `i` below `n` where `x` and `y` hold other
/// objects, or `n`: blocks of 8 by the bits of their addresses, or-ed,
/// then one by one.
inline Py_ssize_t firstDifferent(PyObject *const *x, PyObject *const *y,
                                 Py_ssize_t i, Py_ssize_t n) {
  for (; i + 8 <= n; i += 8) {
    uintptr_t differ = 0;
    for (int k = 0; k < 8; ++k)
      differ |= reinterpret_cast<uintptr_t>(x[i + k]) ^
                reinterpret_cast<uintptr_t>(y[i + k]);
    if (differ)
      break;
  }
  for (; i < n; ++i)
    if (x[i] != y[i])
      return i;
  return n;
}

/// Whether a float or complex number `a` and one `b` of its exact type
/// have the same bits: -0.0 is not 0.0, and a NaN is the same as itself.
bool sameNumberBits(PyObject *a, PyObject *b, PyTypeObject *type) {
  double x[2] = {0.0, 0.0}, y[2] = {0.0, 0.0};
  if (type == &PyFloat_Type) {
    x[0] = PyFloat_AsDouble(a);
    y[0] = PyFloat_AsDouble(b);
  } else {
    x[0] = PyComplex_RealAsDouble(a);
    x[1] = PyComplex_ImagAsDouble(a);
    y[0] = PyComplex_RealAsDouble(b);
    y[1] = PyComplex_ImagAsDouble(b);
  }
  return std::memcmp(x, y, sizeof x) == 0;
}

/// Whether `a` holds what its deep copy `b` was made from, for a kernel
/// guard's check of a container that holds a zero (kernel/_guard.py), whose
/// other sign `==` does not see. Lists, tuples and dicts (and subclasses
/// that keep their `==`, walkedBase) of one length are walked (a dict's keys in
/// order, by identity), and sets in step (their members by identity or bits);
/// the same object, or an exact float or complex number of the same bits, is
/// the same. Any other pair of objects is the same, with `compare`, when `==`
/// says so and it is not a zero that changed its type (whose sign may
/// differ); without it, never. False only says that it cannot tell. A
/// borrowed item is held while `==` may run Python code.
/// The list, tuple or dict that `type` is, or a subclass of that keeps its
/// `==` (a namedtuple, a defaultdict), whose items sameObjects walks; null
/// for any other type. kernel/_guard.py's _walked says the same.
PyTypeObject *walkedBase(PyObject *a, PyTypeObject *type) {
  if (type == &PyTuple_Type || type == &PyList_Type || type == &PyDict_Type)
    return type;
  PyTypeObject *base = PyTuple_Check(a)  ? &PyTuple_Type
                       : PyList_Check(a) ? &PyList_Type
                       : PyDict_Check(a) ? &PyDict_Type
                                         : nullptr;
  return base && PyType_GetSlot(type, Py_tp_richcompare) ==
                     PyType_GetSlot(base, Py_tp_richcompare)
             ? base
             : nullptr;
}

bool sameObjects(PyObject *a, PyObject *b, bool compare, int depth,
                 PyObject *tables);

/// Whether each member of the small set `a` (16 members, sameSets) is, by
/// identity or bits, one of its copy `b`'s (of one size), each matched
/// once. A deep copy is built in the set's order and holds the same
/// numbers, so a member is first tried in step by identity, then among the
/// copy's members by identity, then by bits (a set that shrank no longer
/// has its copy's order). An error (a set changed while it was read) is
/// left for the caller to clear.
bool sameMembers(PyObject *a, PyObject *b, int depth, PyObject *tables) {
  constexpr size_t kHeld = 16;
  PyObject *held[kHeld];
  bool used[kHeld] = {};
  size_t count = 0;
  PyObject *itA = PyObject_GetIter(a), *itB = PyObject_GetIter(b);
  bool same = itA && itB, ahead = false;
  // Matches `member` to a free member held, by identity, or with `bits`
  // by sameObjects too.
  auto match = [&](PyObject *member, bool bits) {
    for (size_t j = 0; j < count; ++j)
      if (!used[j] &&
          (member == held[j] ||
           (bits && sameObjects(member, held[j], false, depth + 1, tables))))
        return used[j] = true;
    return false;
  };
  while (same) {
    PyObject *member = PyIter_Next(itA);
    if (!member)
      break;
    bool found = false;
    if (ahead || count == kHeld) {
      // Past the members held, or read ahead: in step no more.
      found = !ahead && count == kHeld ? false : match(member, false);
      if (!found && count == kHeld && !ahead) {
        PyObject *next = PyIter_Next(itB);
        found = next && (member == next ||
                         sameObjects(member, next, false, depth + 1, tables));
        Py_XDECREF(next);
      } else if (!found) {
        found = match(member, true);
      }
    } else {
      // Its own place in the copy first: the same object, or the same bits
      // (a deep-copied frozenset member is another object).
      PyObject *next = PyIter_Next(itB);
      if (next) {
        held[count++] = next;
        found = member == next ||
                sameObjects(member, next, false, depth + 1, tables);
        if (found)
          used[count - 1] = true;
      }
      if (!found)
        found = match(member, false);
      if (!found) {
        // Read the copy's members still unread, then any of them.
        while (count < kHeld && (next = PyIter_Next(itB)))
          held[count++] = next;
        ahead = true;
        found = match(member, false) || match(member, true);
      }
    }
    Py_DECREF(member);
    same = found;
  }
  Py_XDECREF(itA);
  Py_XDECREF(itB);
  for (size_t j = 0; j < count; ++j)
    Py_DECREF(held[j]);
  return same && !PyErr_Occurred();
}

/// A key that a set's lookup finds only where the set holds `target`
/// itself: of its hash, and equal to that object alone. A member's own
/// `==` does not know it (NotImplemented), so the set asks the key's.
struct IdentityKey {
  PyObject_HEAD Py_hash_t hash;
  PyObject *target; // held
};

void identityKeyDealloc(PyObject *self) {
  PyTypeObject *type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  Py_CLEAR(reinterpret_cast<IdentityKey *>(self)->target);
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}

Py_hash_t identityKeyHash(PyObject *self) {
  return reinterpret_cast<IdentityKey *>(self)->hash;
}

int identityKeyTraverse(PyObject *self, visitproc visit, void *arg) {
  Py_VISIT(Py_TYPE(self));
  Py_VISIT(reinterpret_cast<IdentityKey *>(self)->target);
  return 0;
}

int identityKeyClear(PyObject *self) {
  Py_CLEAR(reinterpret_cast<IdentityKey *>(self)->target);
  return 0;
}

/// Equal to its target alone, and of its type: a member that answers for
/// the key by asking another object (NumPy's scalars ask the Python int or
/// bool they convert to, which is the cached 0 or False) is told apart
/// because the key's type has __array_ufunc__ = None, so NumPy leaves the
/// comparison to the key, which then sees the scalar itself.
PyObject *identityKeyCompare(PyObject *self, PyObject *other, int op) {
  if (op != Py_EQ && op != Py_NE)
    Py_RETURN_NOTIMPLEMENTED;
  PyObject *target = reinterpret_cast<IdentityKey *>(self)->target;
  bool same = target && other == target && Py_TYPE(other) == Py_TYPE(target);
  return PyBool_FromLong((op == Py_EQ) == same);
}

/// IdentityKey's type, made when the module is (makeIdentityKeyType).
PyTypeObject *gIdentityKeyType = nullptr;

/// The flags of the types made here: they hold objects that may hold them
/// back (a guarded set's member that holds the guard), so the collector
/// visits them; and only this module makes them.
constexpr unsigned kHeldFlags =
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION;

void makeIdentityKeyType() {
  static PyType_Slot slots[] = {
      {Py_tp_dealloc, reinterpret_cast<void *>(identityKeyDealloc)},
      {Py_tp_hash, reinterpret_cast<void *>(identityKeyHash)},
      {Py_tp_richcompare, reinterpret_cast<void *>(identityKeyCompare)},
      {Py_tp_traverse, reinterpret_cast<void *>(identityKeyTraverse)},
      {Py_tp_clear, reinterpret_cast<void *>(identityKeyClear)},
      {0, nullptr}};
  static PyType_Spec spec = {"cudaq_pulse._native._IdentityKey",
                             static_cast<int>(sizeof(IdentityKey)), 0,
                             kHeldFlags, slots};
  gIdentityKeyType = reinterpret_cast<PyTypeObject *>(PyType_FromSpec(&spec));
  if (!gIdentityKeyType ||
      PyObject_SetAttrString(reinterpret_cast<PyObject *>(gIdentityKeyType),
                             "__array_ufunc__", Py_None) < 0)
    throw nb::python_error();
}

/// An IdentityKey of `target` (identity_key).
nb::object identityKey(nb::handle target) {
  Py_hash_t hash = PyObject_Hash(target.ptr());
  if (hash == -1)
    throw nb::python_error();
  nb::object key = nb::steal(PyType_GenericAlloc(gIdentityKeyType, 0));
  if (!key.is_valid())
    throw nb::python_error();
  auto *made = reinterpret_cast<IdentityKey *>(key.ptr());
  made->hash = hash;
  made->target = nb::borrow(target).release().ptr();
  return key;
}

/// What kernel/_guard.py keeps of a set in a guarded copy, built once at
/// trace time (kept_set) so that a check reads it as it is: the copy
/// (held, so that this is of that set alone); its members in the order of
/// the set it was copied from, and their addresses; those that hold no
/// zero (a frozenset); those that do (a dict of each to itself); and
/// IdentityKeys of those, when a set of up to 64 has up to 2. The copy
/// shares its numbers and immutable members with the set, so an unchanged
/// set holds the very objects kept.
struct KeptSet {
  PyObject_HEAD PyObject *copy;
  PyObject *plain;
  PyObject *zeros;
  Py_ssize_t size;
  Py_ssize_t holding;
  Py_ssize_t keyCount;
  PyObject **order;     // size, held
  uintptr_t *addresses; // size
  PyObject **keys;      // keyCount, held
};

/// The KeptSets of a copy (kept_sets), sorted by the address of the set
/// each is of, for a binary search.
struct KeptSets {
  PyObject_HEAD Py_ssize_t count;
  uintptr_t *copies; // count
  PyObject **sets;   // count, held
};

PyTypeObject *gKeptSetType = nullptr;
PyTypeObject *gKeptSetsType = nullptr;

int keptSetTraverse(PyObject *self, visitproc visit, void *arg) {
  auto *kept = reinterpret_cast<KeptSet *>(self);
  Py_VISIT(Py_TYPE(self));
  Py_VISIT(kept->copy);
  Py_VISIT(kept->plain);
  Py_VISIT(kept->zeros);
  for (Py_ssize_t i = 0; kept->order && i < kept->size; ++i)
    Py_VISIT(kept->order[i]);
  for (Py_ssize_t i = 0; kept->keys && i < kept->keyCount; ++i)
    Py_VISIT(kept->keys[i]);
  return 0;
}

/// Lets go of what a KeptSet holds; a check that still reads it finds an
/// empty one, of no set (keptOf).
int keptSetClear(PyObject *self) {
  auto *kept = reinterpret_cast<KeptSet *>(self);
  PyObject **order = kept->order, **keys = kept->keys;
  Py_ssize_t size = kept->size, keyCount = kept->keyCount;
  kept->order = kept->keys = nullptr;
  kept->size = kept->keyCount = kept->holding = 0;
  PyMem_Free(kept->addresses);
  kept->addresses = nullptr;
  Py_CLEAR(kept->copy);
  Py_CLEAR(kept->plain);
  Py_CLEAR(kept->zeros);
  for (Py_ssize_t i = 0; order && i < size; ++i)
    Py_XDECREF(order[i]);
  for (Py_ssize_t i = 0; keys && i < keyCount; ++i)
    Py_XDECREF(keys[i]);
  PyMem_Free(order);
  PyMem_Free(keys);
  return 0;
}

void keptSetDealloc(PyObject *self) {
  PyTypeObject *type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  keptSetClear(self);
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}

int keptSetsTraverse(PyObject *self, visitproc visit, void *arg) {
  auto *kept = reinterpret_cast<KeptSets *>(self);
  Py_VISIT(Py_TYPE(self));
  for (Py_ssize_t i = 0; kept->sets && i < kept->count; ++i)
    Py_VISIT(kept->sets[i]);
  return 0;
}

int keptSetsClear(PyObject *self) {
  auto *kept = reinterpret_cast<KeptSets *>(self);
  PyObject **sets = kept->sets;
  Py_ssize_t count = kept->count;
  kept->sets = nullptr;
  kept->count = 0;
  PyMem_Free(kept->copies);
  kept->copies = nullptr;
  for (Py_ssize_t i = 0; sets && i < count; ++i)
    Py_XDECREF(sets[i]);
  PyMem_Free(sets);
  return 0;
}

void keptSetsDealloc(PyObject *self) {
  PyTypeObject *type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  keptSetsClear(self);
  reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free))(self);
  Py_DECREF(type);
}

void makeKeptSetTypes() {
  static PyType_Slot setSlots[] = {
      {Py_tp_dealloc, reinterpret_cast<void *>(keptSetDealloc)},
      {Py_tp_traverse, reinterpret_cast<void *>(keptSetTraverse)},
      {Py_tp_clear, reinterpret_cast<void *>(keptSetClear)},
      {0, nullptr}};
  static PyType_Spec setSpec = {"cudaq_pulse._native._KeptSet",
                                static_cast<int>(sizeof(KeptSet)), 0,
                                kHeldFlags, setSlots};
  static PyType_Slot setsSlots[] = {
      {Py_tp_dealloc, reinterpret_cast<void *>(keptSetsDealloc)},
      {Py_tp_traverse, reinterpret_cast<void *>(keptSetsTraverse)},
      {Py_tp_clear, reinterpret_cast<void *>(keptSetsClear)},
      {0, nullptr}};
  static PyType_Spec setsSpec = {"cudaq_pulse._native._KeptSets",
                                 static_cast<int>(sizeof(KeptSets)), 0,
                                 kHeldFlags, setsSlots};
  gKeptSetType = reinterpret_cast<PyTypeObject *>(PyType_FromSpec(&setSpec));
  gKeptSetsType = reinterpret_cast<PyTypeObject *>(PyType_FromSpec(&setsSpec));
  if (!gKeptSetType || !gKeptSetsType)
    throw nb::python_error();
}

/// A KeptSet of the set or frozenset `copy` (kept_set): `order` a tuple of
/// its members in the order of the set it was copied from, `plain` a
/// frozenset of those that hold no zero, `zeros` a dict of each that does
/// to itself, `keys` a tuple of IdentityKeys of those or ().
nb::object keptSet(nb::handle copy, nb::handle order, nb::handle plain,
                   nb::handle zeros, nb::handle keys) {
  if (!PyAnySet_Check(copy.ptr()) || !PyTuple_Check(order.ptr()) ||
      !PyFrozenSet_Check(plain.ptr()) || !PyDict_Check(zeros.ptr()) ||
      !PyTuple_Check(keys.ptr()))
    throw nb::type_error("kept_set(copy: set, order: tuple, plain: "
                         "frozenset, zeros: dict, keys: tuple)");
  Py_ssize_t size = PySet_Size(copy.ptr());
  if (PyTuple_Size(order.ptr()) != size ||
      PySet_Size(plain.ptr()) + PyDict_Size(zeros.ptr()) != size)
    throw nb::value_error("kept_set: order, plain and zeros must hold the "
                          "members of copy");
  {
    // order holds copy's members themselves, each once.
    std::vector<uintptr_t> held, ordered;
    nb::object it = nb::steal(PyObject_GetIter(copy.ptr()));
    if (!it.is_valid())
      throw nb::python_error();
    while (PyObject *member = PyIter_Next(it.ptr())) {
      held.push_back(reinterpret_cast<uintptr_t>(member));
      Py_DECREF(member);
    }
    if (PyErr_Occurred())
      throw nb::python_error();
    for (Py_ssize_t i = 0; i < size; ++i)
      ordered.push_back(
          reinterpret_cast<uintptr_t>(PyTuple_GetItem(order.ptr(), i)));
    std::sort(held.begin(), held.end());
    std::sort(ordered.begin(), ordered.end());
    if (held != ordered)
      throw nb::value_error("kept_set: order must hold the members of copy");
  }
  Py_ssize_t keyCount = PyTuple_Size(keys.ptr());
  for (Py_ssize_t i = 0; i < keyCount; ++i)
    if (Py_TYPE(PyTuple_GetItem(keys.ptr(), i)) != gIdentityKeyType)
      throw nb::type_error("kept_set: keys must be identity keys");
  nb::object made = nb::steal(PyType_GenericAlloc(gKeptSetType, 0));
  if (!made.is_valid())
    throw nb::python_error();
  auto *kept = reinterpret_cast<KeptSet *>(made.ptr());
  kept->copy = nb::borrow(copy).release().ptr();
  kept->plain = nb::borrow(plain).release().ptr();
  kept->zeros = nb::borrow(zeros).release().ptr();
  kept->holding = PyDict_Size(zeros.ptr());
  kept->order = static_cast<PyObject **>(
      PyMem_Calloc(static_cast<size_t>(size) + 1, sizeof(PyObject *)));
  kept->addresses = static_cast<uintptr_t *>(
      PyMem_Calloc(static_cast<size_t>(size) + 1, sizeof(uintptr_t)));
  kept->keys = static_cast<PyObject **>(
      PyMem_Calloc(static_cast<size_t>(keyCount) + 1, sizeof(PyObject *)));
  if (!kept->order || !kept->addresses || !kept->keys)
    throw std::bad_alloc();
  for (Py_ssize_t i = 0; i < size; ++i) {
    PyObject *member = PyTuple_GetItem(order.ptr(), i);
    kept->order[i] = nb::borrow(member).release().ptr();
    kept->addresses[i] = reinterpret_cast<uintptr_t>(member);
    kept->size = i + 1;
  }
  for (Py_ssize_t i = 0; i < keyCount; ++i) {
    kept->keys[i] = nb::borrow(PyTuple_GetItem(keys.ptr(), i)).release().ptr();
    kept->keyCount = i + 1;
  }
  return made;
}

/// The KeptSets of `sets`, a sequence of KeptSets (kept_sets).
nb::object keptSets(nb::handle sets) {
  nb::object items = nb::steal(PySequence_Tuple(sets.ptr()));
  if (!items.is_valid())
    throw nb::python_error();
  Py_ssize_t count = PyTuple_Size(items.ptr());
  std::vector<std::pair<uintptr_t, PyObject *>> sorted;
  for (Py_ssize_t i = 0; i < count; ++i) {
    PyObject *item = PyTuple_GetItem(items.ptr(), i);
    if (Py_TYPE(item) != gKeptSetType)
      throw nb::type_error("kept_sets: sets must be kept sets");
    sorted.emplace_back(
        reinterpret_cast<uintptr_t>(reinterpret_cast<KeptSet *>(item)->copy),
        item);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const auto &x, const auto &y) { return x.first < y.first; });
  nb::object made = nb::steal(PyType_GenericAlloc(gKeptSetsType, 0));
  if (!made.is_valid())
    throw nb::python_error();
  auto *kept = reinterpret_cast<KeptSets *>(made.ptr());
  kept->copies = static_cast<uintptr_t *>(
      PyMem_Calloc(static_cast<size_t>(count) + 1, sizeof(uintptr_t)));
  kept->sets = static_cast<PyObject **>(
      PyMem_Calloc(static_cast<size_t>(count) + 1, sizeof(PyObject *)));
  if (!kept->copies || !kept->sets)
    throw std::bad_alloc();
  for (Py_ssize_t i = 0; i < count; ++i) {
    kept->copies[i] = sorted[i].first;
    kept->sets[i] = nb::borrow(sorted[i].second).release().ptr();
    kept->count = i + 1;
  }
  return made;
}

/// The copy a kernel guard keeps of a container (guard_copy), made in one
/// pass as copy.deepcopy makes it: one copy of an object held twice, a
/// cycle kept. Lists, dicts, sets, OrderedDicts and tuples and frozensets
/// that hold them are copied here; numbers, strings, bytes, None, ranges
/// and tuples, frozensets and plain tuple subclasses (namedtuples) of them
/// are the very objects of the container, which cannot change, as are
/// NumPy scalars, enums, functions and classes. Any other object is
/// rebuilt here from its type's copyreg entry or its __reduce_ex__(4), as
/// copy.deepcopy rebuilds it, or, when its type has its own __deepcopy__,
/// copied by that under the same memo (kernel/_guard.py's _leaf_kind
/// tells which). Every original and every copy is held until the copy is
/// done, so no address noted on the way is freed or reused.
/// On the way it notes whether a zero is held where _zeros would see it,
/// and whether one is where _zeros calls it not reached (a set's member, a
/// dict's key, or in an OrderedDict or a container subclass that
/// _same_objects does not walk). A container changed while it is copied
/// is left to the caller (`failed`).
struct GuardCopier {
  /// How an object of a type other than the exact builtins is taken.
  enum Leaf : int {
    kKeep = 1,              // a NumPy float: kept; noted (a key: its zero)
    kKeepIfZero = 2,        // a NumPy integer or bool, a Decimal: a zero noted
    kCopy = 3,              // copy.deepcopy; never noted
    kCopyCheck = 4,         // copy.deepcopy; noted by _leaf_zeros
    kCopyNumber = 5,        // a float or complex subclass: a zero noted
    kCopyArray = 6,         // an array: one of one item noted by _leaf_zeros
    kOrdered = 7,           // an OrderedDict: copied in its order
    kKeepCheck = 8,         // a NumPy complex number: noted by _leaf_zeros
    kKeepNever = 9,         // an enum, a function, a class: kept
    kRebuild = 10,          // a list, tuple or dict subclass that is walked
    kRebuildUnreached = 11, // another container subclass
    kRebuildSilent = 12,    // any other object: nothing in it noted
    kDirect = 16,           // (with a copy) its type's own __deepcopy__
  };
  static constexpr int kDepth = 64;     // deeper: copy.deepcopy
  static constexpr int kKeptDepth = 32; // as _keep_sets

  PyObject *plainCheck; // _plain_tuple, asked once a call per tuple subclass
  PyObject *hooks;      // (_leaf_kind, deepcopy, _leaf_zeros, _keep_sets,
                        //  copyreg.dispatch_table)
  std::vector<std::pair<PyTypeObject *, bool>> plainTypes;
  std::vector<std::pair<PyTypeObject *, int>> leafKinds;
  std::unordered_map<PyObject *, PyObject *> memo; // copies, held by the copy
  std::vector<nb::object> held; // what was copied and its copies, until done
  nb::object deepMemo;          // copy.deepcopy's memo, from the first use
  // The members of each set or frozenset made, in the order of the one it
  // was copied from.
  std::unordered_map<PyObject *, std::vector<PyObject *>> orders;
  // What each container copy.deepcopy made was copied from (_keep_sets).
  std::unordered_map<PyObject *, PyObject *> leafOf;
  // Sets and frozensets made smaller than the ones they were copied from
  // (members whose copies are equal), which _keep_sets keeps nothing of.
  std::unordered_set<PyObject *> unkept;
  int silent = 0; // > 0: in an object whose contents _zeros does not see
  bool zero = false;
  bool unreached = false;
  bool sawSet = false;
  bool failed = false;
  bool leafFailed = false; // copying an object raised: so would deepcopy

  struct Silent {
    GuardCopier &copier;
    bool on;
    Silent(GuardCopier &c, bool on) : copier(c), on(on) { copier.silent += on; }
    ~Silent() { copier.silent -= on; }
  };

  bool plain(PyTypeObject *type) {
    for (auto &[known, isPlain] : plainTypes)
      if (known == type)
        return isPlain;
    PyObject *answer = PyObject_CallFunctionObjArgs(
        plainCheck, reinterpret_cast<PyObject *>(type), nullptr);
    int isPlain = answer ? PyObject_IsTrue(answer) : -1;
    Py_XDECREF(answer);
    if (isPlain < 0) {
      PyErr_Clear();
      isPlain = 0;
    }
    plainTypes.emplace_back(type, isPlain == 1);
    return isPlain == 1;
  }

  /// How an object of `type` is taken (Leaf), or 0 with no hooks, -1 on
  /// error.
  int leafKind(PyTypeObject *type) {
    if (!hooks)
      return 0;
    for (auto &[known, kind] : leafKinds)
      if (known == type)
        return kind;
    PyObject *answer = PyObject_CallFunctionObjArgs(
        PyTuple_GetItem(hooks, 0), reinterpret_cast<PyObject *>(type), nullptr);
    if (!answer)
      return -1;
    long kind = PyLong_AsLong(answer);
    Py_DECREF(answer);
    if (kind == -1 && PyErr_Occurred())
      return -1;
    leafKinds.emplace_back(type, static_cast<int>(kind));
    return static_cast<int>(kind);
  }

  /// _leaf_zeros(o, member): 0 no zero, 1 a zero reached, 2 one not.
  int leafZeros(PyObject *o, bool member) {
    if (silent)
      return 0;
    PyObject *answer = PyObject_CallFunctionObjArgs(
        PyTuple_GetItem(hooks, 2), o, member ? Py_True : Py_False, nullptr);
    long noted = answer ? PyLong_AsLong(answer) : -1;
    Py_XDECREF(answer);
    if (noted < 0) {
      PyErr_Clear();
      return 2; // (the slower comparison tells)
    }
    return static_cast<int>(noted);
  }

  void note(int noted, bool member) {
    if (noted && !silent) {
      zero = true;
      unreached = unreached || member || noted == 2;
    }
  }

  /// 1 if `o` is an exact number zero, 0 if another exact immutable
  /// scalar, -1 if neither.
  static int scalarZero(PyObject *o) {
    PyTypeObject *type = Py_TYPE(o);
    if (type == &PyFloat_Type)
      return PyFloat_AsDouble(o) == 0.0;
    if (type == &PyLong_Type || type == &PyBool_Type)
      return PyObject_IsTrue(o) == 0;
    if (type == &PyComplex_Type)
      return PyComplex_RealAsDouble(o) == 0.0 ||
             PyComplex_ImagAsDouble(o) == 0.0;
    if (type == &PyUnicode_Type || type == &PyBytes_Type || o == Py_None ||
        type == &PyRange_Type)
      return 0;
    return -1;
  }

  /// Whether the immutable `o` holds a zero (1) or not (0), or -1 when it
  /// is not of exact immutables only; `member`: `o` is (in) a set's member
  /// or a dict's key.
  int fixedZero(PyObject *o, int depth, bool member) {
    int scalar = scalarZero(o);
    if (scalar >= 0) {
      note(scalar, member);
      return scalar;
    }
    if (depth > kDepth)
      return -1;
    PyTypeObject *type = Py_TYPE(o);
    if (type == &PyTuple_Type || (PyTuple_Check(o) && plain(type))) {
      int any = 0;
      Py_ssize_t size = PyTuple_Size(o);
      for (Py_ssize_t i = 0; i < size; ++i) {
        int held = fixedZero(PyTuple_GetItem(o, i), depth + 1, member);
        if (held < 0)
          return -1;
        any |= held;
      }
      return any;
    }
    if (type == &PyFrozenSet_Type) {
      sawSet = true;
      nb::object it = nb::steal(PyObject_GetIter(o));
      if (!it.is_valid())
        return -1;
      int any = 0;
      while (PyObject *item = PyIter_Next(it.ptr())) {
        int held = fixedZero(item, depth + 1, true);
        Py_DECREF(item);
        if (held < 0)
          return -1;
        any |= held;
      }
      return PyErr_Occurred() ? -1 : any;
    }
    return -1;
  }

  PyObject *fail() {
    failed = true;
    return nullptr;
  }

  /// The copy of `v` made already (a new reference), or null.
  PyObject *copied(PyObject *v) {
    auto found = memo.find(v);
    if (found != memo.end())
      return Py_NewRef(found->second);
    if (deepMemo.is_valid()) {
      nb::object id = nb::steal(PyLong_FromVoidPtr(v));
      PyObject *made =
          id.is_valid() ? PyDict_GetItem(deepMemo.ptr(), id.ptr()) : nullptr;
      if (made)
        return Py_NewRef(made);
    }
    return nullptr;
  }

  /// Notes `copy` as the copy of `v`: both are held until done, so no
  /// address the memo, `orders` or `leafOf` keeps is freed or reused.
  bool remember(PyObject *v, PyObject *copy) {
    memo.emplace(v, copy);
    held.push_back(nb::borrow(v));
    held.push_back(nb::borrow(copy));
    if (!deepMemo.is_valid())
      return true;
    nb::object id = nb::steal(PyLong_FromVoidPtr(v));
    return id.is_valid() && PyDict_SetItem(deepMemo.ptr(), id.ptr(), copy) == 0;
  }

  /// copy.deepcopy's memo, with the copies made so far.
  bool memoMade() {
    if (deepMemo.is_valid())
      return true;
    deepMemo = nb::steal(PyDict_New());
    if (!deepMemo.is_valid())
      return false;
    for (auto &[from, made] : memo) {
      nb::object id = nb::steal(PyLong_FromVoidPtr(from));
      if (!id.is_valid() || PyDict_SetItem(deepMemo.ptr(), id.ptr(), made) < 0)
        return false;
    }
    return true;
  }

  /// copy.deepcopy(v, deepMemo) of a `v` whose type has its own
  /// __deepcopy__, as copy.deepcopy makes it, without its dispatch: the
  /// memo asked, the method called, the copy noted and `v` kept alive.
  PyObject *deepcopied(PyObject *v) {
    nb::object id = nb::steal(PyLong_FromVoidPtr(v));
    if (!id.is_valid())
      return nullptr;
    if (PyObject *found = PyDict_GetItem(deepMemo.ptr(), id.ptr()))
      return Py_NewRef(found);
    PyObject *made =
        PyObject_CallMethod(v, "__deepcopy__", "(O)", deepMemo.ptr());
    if (!made || made == v)
      return made;
    nb::object result = nb::steal(made);
    nb::object memoId = nb::steal(PyLong_FromVoidPtr(deepMemo.ptr()));
    if (!memoId.is_valid() ||
        PyDict_SetItem(deepMemo.ptr(), id.ptr(), made) < 0)
      return nullptr;
    PyObject *alive = PyDict_GetItem(deepMemo.ptr(), memoId.ptr());
    nb::object list;
    if (!alive) {
      list = nb::steal(PyList_New(0));
      if (!list.is_valid() ||
          PyDict_SetItem(deepMemo.ptr(), memoId.ptr(), list.ptr()) < 0)
        return nullptr;
      alive = list.ptr();
    }
    if (PyList_Append(alive, v) < 0)
      return nullptr;
    return result.release().ptr();
  }

  /// The object `v` of kind `kind` (a new reference), or null: kept,
  /// rebuilt, or copied by copy.deepcopy under the memo of the copies
  /// made so far.
  PyObject *leaf(PyObject *v, int kind, int depth, bool member) {
    if (kind <= 0)
      return kind < 0 ? nullptr : fail();
    bool direct = kind & kDirect;
    kind &= ~kDirect;
    if (kind == kOrdered)
      kind = kCopyCheck; // (a key, or one with attributes of its own)
    if (kind == kKeepNever)
      return Py_NewRef(v);
    if (kind == kKeep || kind == kKeepIfZero || kind == kKeepCheck) {
      int noted = 0;
      if (kind == kKeepCheck) {
        noted = leafZeros(v, member);
      } else if (kind == kKeepIfZero || member) {
        int isZero = PyObject_Not(v);
        if (isZero < 0)
          return nullptr;
        noted = isZero ? 2 : 0;
      } else {
        noted = 2;
      }
      note(noted, member);
      return Py_NewRef(v);
    }
    if (kind >= kRebuild && kind <= kRebuildSilent)
      return rebuild(v, kind, depth, member);
    if (!memoMade())
      return nullptr;
    PyObject *made =
        direct ? deepcopied(v)
               : PyObject_CallFunctionObjArgs(PyTuple_GetItem(hooks, 1), v,
                                              deepMemo.ptr(), nullptr);
    if (!made) {
      leafFailed = true;
      return nullptr;
    }
    int noted = 0;
    if (kind == kCopyNumber) {
      if (PyFloat_Check(made))
        noted = PyFloat_AsDouble(made) == 0.0 ? 2 : 0;
      else if (PyComplex_Check(made))
        noted = PyComplex_RealAsDouble(made) == 0.0 ||
                        PyComplex_ImagAsDouble(made) == 0.0
                    ? 2
                    : 0;
    } else if (kind == kCopyArray) {
      // Of one item only when its length (that of its first axis) is 1,
      // or it has none (no axis).
      Py_ssize_t length = PyObject_Size(made);
      if (length < 0)
        PyErr_Clear();
      if (length == 1 || length < 0) {
        nb::object size = nb::steal(PyObject_GetAttrString(made, "size"));
        if (!size.is_valid())
          PyErr_Clear();
        if (!size.is_valid() || PyLong_AsLong(size.ptr()) == 1)
          noted = leafZeros(made, member);
        if (PyErr_Occurred())
          PyErr_Clear();
      }
    } else if (kind == kCopyCheck) {
      noted = leafZeros(made, member);
      if (PyList_Check(made) || PyTuple_Check(made) || PyDict_Check(made) ||
          PyAnySet_Check(made)) {
        held.push_back(nb::borrow(v));
        held.push_back(nb::borrow(made));
        leafOf[made] = v;
      }
    }
    note(noted, member);
    return made;
  }

  /// `v` rebuilt from its __reduce_ex__(4) as copy.deepcopy's _reconstruct
  /// rebuilds it, its parts copied here (a new reference), or null. What
  /// a container subclass holds is noted (not reached when `kind` is
  /// kRebuildUnreached, or it is a key), what any other object holds not.
  PyObject *rebuild(PyObject *v, int kind, int depth, bool member) {
    if (PyObject *made = copied(v))
      return made;
    if (PyErr_Occurred())
      return nullptr;
    // copyreg's entry for its type first, as copy.deepcopy asks.
    PyObject *table = PyTuple_GetItem(hooks, 4);
    PyObject *type = reinterpret_cast<PyObject *>(Py_TYPE(v));
    nb::object reductor;
    // (PyDict_GetItemRef is in the limited API from 3.13 only.)
#if PY_VERSION_HEX >= 0x030D0000 &&                                            \
    (!defined(Py_LIMITED_API) || Py_LIMITED_API >= 0x030D0000)
    PyObject *found = nullptr;
    if (PyDict_GetItemRef(table, type, &found) < 0)
      return nullptr;
    reductor = nb::steal(found);
#else
    reductor = nb::borrow(PyDict_GetItem(table, type));
#endif
    nb::object reduced =
        nb::steal(reductor.is_valid()
                      ? PyObject_CallFunctionObjArgs(reductor.ptr(), v, nullptr)
                      : PyObject_CallMethod(v, "__reduce_ex__", "i", 4));
    if (!reduced.is_valid()) {
      leafFailed = true;
      return nullptr;
    }
    PyObject *rv = reduced.ptr();
    if (PyUnicode_Check(rv))
      return Py_NewRef(v);
    Py_ssize_t parts = PyTuple_Check(rv) ? PyTuple_Size(rv) : 0;
    if (parts < 2 || parts > 5)
      return leaf(v, kCopyCheck, depth, member); // (as deepcopy takes it)
    auto part = [&](Py_ssize_t i) {
      return i < parts ? PyTuple_GetItem(rv, i) : Py_None;
    };
    bool before = zero;
    zero = false;
    Silent quiet(*this, kind == kRebuildSilent);
    // y = func(*args), each argument copied.
    nb::object args = nb::steal(PySequence_Tuple(part(1)));
    if (!args.is_valid()) {
      leafFailed = true;
      return nullptr;
    }
    Py_ssize_t count = PyTuple_Size(args.ptr());
    nb::object copiedArgs = nb::steal(PyTuple_New(count));
    if (!copiedArgs.is_valid())
      return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
      PyObject *made = copyOf(PyTuple_GetItem(args.ptr(), i), depth + 1);
      if (!made)
        return nullptr;
      PyTuple_SetItem(copiedArgs.ptr(), i, made);
    }
    nb::object y = nb::steal(PyObject_CallObject(part(0), copiedArgs.ptr()));
    if (!y.is_valid()) {
      leafFailed = true;
      return nullptr;
    }
    if (!remember(v, y.ptr()))
      return nullptr;
    if (part(2) != Py_None && !setState(y.ptr(), part(2), depth))
      return nullptr;
    if (part(3) != Py_None) {
      nb::object it = nb::steal(PyObject_GetIter(part(3)));
      if (!it.is_valid()) {
        leafFailed = true;
        return nullptr;
      }
      while (PyObject *item = PyIter_Next(it.ptr())) {
        nb::object held = nb::steal(item);
        nb::object made = nb::steal(copyOf(item, depth + 1));
        if (!made.is_valid())
          return nullptr;
        nb::object done = nb::steal(
            PyObject_CallMethod(y.ptr(), "append", "(O)", made.ptr()));
        if (!done.is_valid()) {
          leafFailed = true;
          return nullptr;
        }
      }
      if (PyErr_Occurred()) {
        leafFailed = true;
        return nullptr;
      }
    }
    if (part(4) != Py_None) {
      nb::object it = nb::steal(PyObject_GetIter(part(4)));
      if (!it.is_valid()) {
        leafFailed = true;
        return nullptr;
      }
      while (PyObject *item = PyIter_Next(it.ptr())) {
        nb::object pair = nb::steal(PySequence_Tuple(item));
        Py_DECREF(item);
        if (!pair.is_valid() || PyTuple_Size(pair.ptr()) != 2) {
          if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "a dict item is not a pair");
          leafFailed = true;
          return nullptr;
        }
        nb::object key =
            nb::steal(this->member(PyTuple_GetItem(pair.ptr(), 0), depth + 1));
        if (!key.is_valid())
          return nullptr;
        nb::object made =
            nb::steal(copyOf(PyTuple_GetItem(pair.ptr(), 1), depth + 1));
        if (!made.is_valid())
          return nullptr;
        if (PyObject_SetItem(y.ptr(), key.ptr(), made.ptr()) < 0) {
          leafFailed = true;
          return nullptr;
        }
      }
      if (PyErr_Occurred()) {
        leafFailed = true;
        return nullptr;
      }
    }
    if (zero && (member || kind == kRebuildUnreached))
      unreached = true;
    zero = zero || before;
    return y.release().ptr();
  }

  /// _reconstruct's state: copied, then set by __setstate__, or into the
  /// __dict__ and the slots of `y`.
  bool setState(PyObject *y, PyObject *state, int depth) {
    Silent quiet(*this, true);
    nb::object made = nb::steal(copyOf(state, depth + 1));
    if (!made.is_valid())
      return false;
    int has = PyObject_HasAttrString(y, "__setstate__");
    if (has) {
      nb::object done =
          nb::steal(PyObject_CallMethod(y, "__setstate__", "(O)", made.ptr()));
      if (!done.is_valid())
        leafFailed = true;
      return done.is_valid();
    }
    PyObject *values = made.ptr(), *slots = Py_None;
    if (PyTuple_Check(values) && PyTuple_Size(values) == 2) {
      slots = PyTuple_GetItem(made.ptr(), 1);
      values = PyTuple_GetItem(made.ptr(), 0);
    }
    if (values != Py_None) {
      nb::object attributes = nb::steal(PyObject_GetAttrString(y, "__dict__"));
      nb::object done = nb::steal(
          attributes.is_valid()
              ? PyObject_CallMethod(attributes.ptr(), "update", "(O)", values)
              : nullptr);
      if (!done.is_valid()) {
        leafFailed = true;
        return false;
      }
    }
    if (slots != Py_None) {
      nb::object items =
          nb::steal(PyObject_CallMethod(slots, "items", nullptr));
      nb::object it =
          nb::steal(items.is_valid() ? PyObject_GetIter(items.ptr()) : nullptr);
      if (!it.is_valid()) {
        leafFailed = true;
        return false;
      }
      while (PyObject *item = PyIter_Next(it.ptr())) {
        nb::object pair = nb::steal(item);
        if (!PyTuple_Check(item) || PyTuple_Size(item) != 2 ||
            PyObject_SetAttr(y, PyTuple_GetItem(item, 0),
                             PyTuple_GetItem(item, 1)) < 0) {
          if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "a slot item is not a pair");
          leafFailed = true;
          return false;
        }
      }
      if (PyErr_Occurred()) {
        leafFailed = true;
        return false;
      }
    }
    return true;
  }

  /// The copy of a dict's key or a set's member (a new reference), or
  /// null.
  PyObject *member(PyObject *v, int depth) {
    int fixed = fixedZero(v, depth, true);
    if (fixed >= 0)
      return Py_NewRef(v);
    if (PyErr_Occurred())
      return nullptr;
    PyTypeObject *type = Py_TYPE(v);
    if (depth > kDepth)
      return leaf(v, hooks ? int(kCopyCheck) : 0, depth, true);
    if (type == &PyTuple_Type)
      return copyTuple(v, depth, true);
    if (type == &PyFrozenSet_Type)
      return copyFrozen(v, depth);
    return leaf(v, leafKind(type), depth, true);
  }

  /// The copy of `v` (a new reference), or null.
  PyObject *copyOf(PyObject *v, int depth) {
    int scalar = scalarZero(v);
    if (scalar >= 0) {
      note(scalar, false);
      return Py_NewRef(v);
    }
    PyTypeObject *type = Py_TYPE(v);
    if (depth > kDepth)
      return leaf(v, hooks ? int(kCopyCheck) : 0, depth, false);
    if (type == &PyList_Type || type == &PyDict_Type || type == &PySet_Type) {
      if (PyObject *made = copied(v))
        return made;
      if (PyErr_Occurred())
        return nullptr;
    }
    if (type == &PyList_Type)
      return copyList(v, depth);
    if (type == &PyDict_Type)
      return copyDict(v, depth);
    if (type == &PySet_Type)
      return copySet(v, depth);
    if (type == &PyTuple_Type || type == &PyFrozenSet_Type ||
        (PyTuple_Check(v) && plain(type))) {
      if (fixedZero(v, depth, false) >= 0)
        return Py_NewRef(v);
      if (PyErr_Occurred())
        PyErr_Clear();
      if (type == &PyTuple_Type)
        return copyTuple(v, depth, false);
      if (type == &PyFrozenSet_Type)
        return copyFrozen(v, depth);
    }
    int kind = leafKind(type);
    if (kind == kOrdered) {
      if (PyObject *made = copied(v))
        return made;
      if (PyErr_Occurred())
        return nullptr;
      return copyOrdered(v, depth);
    }
    return leaf(v, kind, depth, false);
  }

  /// A tuple that holds what is not immutable: copied, or itself when
  /// nothing in it was (as copy.deepcopy's); `member`: a key or a member.
  PyObject *copyTuple(PyObject *v, int depth, bool isMember) {
    if (PyObject *made = copied(v))
      return made;
    if (PyErr_Occurred())
      return nullptr;
    Py_ssize_t size = PyTuple_Size(v);
    nb::object out = nb::steal(PyTuple_New(size));
    if (!out.is_valid())
      return nullptr;
    bool same = true;
    for (Py_ssize_t i = 0; i < size; ++i) {
      PyObject *item = PyTuple_GetItem(v, i);
      PyObject *made =
          isMember ? member(item, depth + 1) : copyOf(item, depth + 1);
      if (!made)
        return nullptr;
      same = same && made == item;
      PyTuple_SetItem(out.ptr(), i, made);
    }
    if (same)
      return Py_NewRef(v);
    // (A cycle through the tuple made it already.)
    if (PyObject *made = copied(v))
      return made;
    if (PyErr_Occurred() || !remember(v, out.ptr()))
      return nullptr;
    return out.release().ptr();
  }

  /// A frozenset that holds what is not immutable: one of its members'
  /// copies, or itself when none was a copy.
  PyObject *copyFrozen(PyObject *v, int depth) {
    sawSet = true;
    if (PyObject *made = copied(v))
      return made;
    if (PyErr_Occurred())
      return nullptr;
    nb::list members;
    bool same = true;
    nb::object it = nb::steal(PyObject_GetIter(v));
    if (!it.is_valid())
      return nullptr;
    while (PyObject *item = PyIter_Next(it.ptr())) {
      nb::object held = nb::steal(item);
      nb::object made = nb::steal(member(item, depth + 1));
      if (!made.is_valid())
        return nullptr;
      same = same && made.ptr() == item;
      members.append(made);
    }
    if (PyErr_Occurred())
      return nullptr;
    if (same)
      return Py_NewRef(v);
    nb::object out = nb::steal(PyFrozenSet_New(members.ptr()));
    if (!out.is_valid() || !remember(v, out.ptr()))
      return nullptr;
    if (PySet_Size(out.ptr()) != PyList_Size(members.ptr())) {
      unkept.insert(out.ptr()); // (copies that are equal: as _keep_sets)
    } else {
      std::vector<PyObject *> &order = orders[out.ptr()];
      for (nb::handle made : members)
        order.push_back(made.ptr()); // (members of the copy)
    }
    return out.release().ptr();
  }

  PyObject *copyList(PyObject *v, int depth) {
    nb::ft_object_guard guard(v);
    Py_ssize_t size = PyList_Size(v);
    // Empty, then appended to, as copy.deepcopy's: what reaches it through
    // a cycle meanwhile sees the items copied so far.
    nb::object out = nb::steal(PyList_New(0));
    if (!out.is_valid() || !remember(v, out.ptr()))
      return nullptr;
    for (Py_ssize_t i = 0; i < size; ++i) {
      if (PyList_Size(v) != size)
        return fail();
#ifdef Py_GIL_DISABLED
      nb::object item = nb::steal(PyList_GetItemRef(v, i));
#else
      nb::object item = nb::borrow(PyList_GetItem(v, i));
#endif
      if (!item.is_valid())
        return nullptr;
      nb::object made = nb::steal(copyOf(item.ptr(), depth + 1));
      if (!made.is_valid() || PyList_Append(out.ptr(), made.ptr()) < 0)
        return nullptr;
    }
    return PyList_Size(v) == size ? out.release().ptr() : fail();
  }

  PyObject *copyDict(PyObject *v, int depth) {
    nb::ft_object_guard guard(v);
    nb::object out = nb::steal(PyDict_New());
    if (!out.is_valid() || !remember(v, out.ptr()))
      return nullptr;
    Py_ssize_t size = PyDict_Size(v), at = 0;
    PyObject *k, *item;
    while (PyDict_Next(v, &at, &k, &item)) {
      nb::object key = nb::borrow(k), value = nb::borrow(item);
      nb::object keyCopy = nb::steal(member(key.ptr(), depth + 1));
      if (!keyCopy.is_valid())
        return nullptr;
      nb::object made = nb::steal(copyOf(value.ptr(), depth + 1));
      if (!made.is_valid())
        return nullptr;
      if (PyDict_Size(v) != size)
        return fail();
      if (PyDict_SetItem(out.ptr(), keyCopy.ptr(), made.ptr()) < 0)
        return nullptr;
    }
    return PyDict_Size(out.ptr()) == size ? out.release().ptr() : fail();
  }

  /// An OrderedDict with no attributes of its own, copied in its order;
  /// a zero in it is not reached (_walked declines its own comparisons).
  PyObject *copyOrdered(PyObject *v, int depth) {
    nb::object attributes = nb::steal(PyObject_GetAttrString(v, "__dict__"));
    if (!attributes.is_valid())
      PyErr_Clear();
    else if (!PyDict_Check(attributes.ptr()) || PyDict_Size(attributes.ptr()))
      return rebuild(v, kRebuildUnreached, depth, false);
    nb::object out = nb::steal(PyObject_CallFunctionObjArgs(
        reinterpret_cast<PyObject *>(Py_TYPE(v)), nullptr));
    if (!out.is_valid() || !remember(v, out.ptr()))
      return nullptr;
    nb::object items = nb::steal(PyObject_CallMethod(v, "items", nullptr));
    nb::object it =
        nb::steal(items.is_valid() ? PyObject_GetIter(items.ptr()) : nullptr);
    if (!it.is_valid())
      return nullptr;
    bool before = zero;
    zero = false;
    while (PyObject *pair = PyIter_Next(it.ptr())) {
      nb::object held = nb::steal(pair);
      if (!PyTuple_Check(pair) || PyTuple_Size(pair) != 2)
        return fail();
      nb::object key = nb::steal(member(PyTuple_GetItem(pair, 0), depth + 1));
      if (!key.is_valid())
        return nullptr;
      nb::object made = nb::steal(copyOf(PyTuple_GetItem(pair, 1), depth + 1));
      if (!made.is_valid() ||
          PyObject_SetItem(out.ptr(), key.ptr(), made.ptr()) < 0)
        return nullptr;
    }
    if (PyErr_Occurred())
      return nullptr;
    unreached = unreached || zero;
    zero = zero || before;
    return PyObject_Size(out.ptr()) == PyObject_Size(v) ? out.release().ptr()
                                                        : fail();
  }

  PyObject *copySet(PyObject *v, int depth) {
    sawSet = true;
    nb::ft_object_guard guard(v);
    nb::object out = nb::steal(PySet_New(nullptr));
    if (!out.is_valid() || !remember(v, out.ptr()))
      return nullptr;
    std::vector<PyObject *> &order = orders[out.ptr()];
    Py_ssize_t seen = 0;
    nb::object it = nb::steal(PyObject_GetIter(v));
    if (!it.is_valid())
      return nullptr;
    while (PyObject *item = PyIter_Next(it.ptr())) {
      nb::object held = nb::steal(item);
      nb::object made = nb::steal(member(item, depth + 1));
      if (!made.is_valid())
        return nullptr;
      Py_ssize_t had = PySet_Size(out.ptr());
      if (PySet_Add(out.ptr(), made.ptr()) < 0)
        return nullptr;
      ++seen;
      if (PySet_Size(out.ptr()) == had)
        unkept.insert(out.ptr()); // (copies that are equal: as _keep_sets)
      else
        order.push_back(made.ptr()); // (a member of the copy)
    }
    if (PyErr_Occurred())
      return nullptr;
    return seen == PySet_Size(v) ? out.release().ptr() : fail();
  }

  /// Whether the member `m` of a set holds a zero (_holds_zero).
  bool memberZero(PyObject *m) {
    int fixed = fixedZero(m, 0, true);
    if (fixed >= 0)
      return fixed;
    PyErr_Clear();
    return hooks && leafZeros(m, true) != 0;
  }

  /// What kernel/_guard.py's _keep_sets keeps of each set that the copy
  /// `copy` reaches, into `kept` ({id of the set's copy: (keys, kept
  /// set)}). It walks the copy only, which nothing else holds (or which
  /// cannot change): a set's members in the order of the set it was
  /// copied from, as they were copied; what copy.deepcopy copied, by
  /// _keep_sets.
  void keepSets(PyObject *copy, int depth, nb::dict &kept) {
    if (depth > kKeptDepth)
      return;
    auto walk = [&](PyObject *item) {
      if (PyList_Check(item) || PyTuple_Check(item) || PyDict_Check(item) ||
          PyAnySet_Check(item))
        keepSets(item, depth + 1, kept);
    };
    if (unkept.count(copy))
      return;
    auto from = leafOf.find(copy);
    if (from != leafOf.end()) {
      nb::object depthNumber = nb::steal(PyLong_FromLong(depth));
      PyObject *done = PyObject_CallFunctionObjArgs(
          PyTuple_GetItem(hooks, 3), from->second, copy, kept.ptr(),
          depthNumber.ptr(), nullptr);
      if (!done)
        PyErr_Clear(); // (a set left out is walked in step, or slower)
      Py_XDECREF(done);
      return;
    }
    PyTypeObject *kind = Py_TYPE(copy);
    if (kind == &PySet_Type || kind == &PyFrozenSet_Type) {
      nb::list order;
      auto found = orders.find(copy);
      if (found != orders.end()) {
        for (PyObject *member : found->second)
          order.append(nb::handle(member));
      } else if (kind == &PyFrozenSet_Type) {
        for (nb::handle member : nb::handle(copy))
          order.append(member);
      } else {
        return;
      }
      nb::list plainMembers;
      nb::dict zeros;
      for (nb::handle member : nb::handle(copy)) { // (its own, or immutable)
        if (memberZero(member.ptr()))
          zeros[member] = member;
        else
          plainMembers.append(member);
      }
      Py_ssize_t size = PySet_Size(copy);
      nb::list keyList;
      if (size <= 64 && nb::len(zeros) <= 2)
        for (auto [member, _] : zeros)
          keyList.append(identityKey(member));
      nb::object keys = nb::steal(PyList_AsTuple(keyList.ptr()));
      nb::object orderTuple = nb::steal(PyList_AsTuple(order.ptr()));
      nb::object plainSet = nb::steal(PyFrozenSet_New(plainMembers.ptr()));
      if (!keys.is_valid() || !orderTuple.is_valid() || !plainSet.is_valid())
        throw nb::python_error();
      nb::object made =
          keptSet(nb::handle(copy), orderTuple, plainSet, zeros, keys);
      kept[nb::steal(PyLong_FromVoidPtr(copy))] = nb::make_tuple(keys, made);
      for (nb::handle member : orderTuple)
        walk(member.ptr());
    } else if (PyDict_Check(copy)) {
      Py_ssize_t at = 0;
      PyObject *key, *item;
      while (PyDict_Next(copy, &at, &key, &item))
        walk(item);
    } else if (PyList_Check(copy)) {
      for (Py_ssize_t i = 0; i < PyList_Size(copy); ++i)
        walk(PyList_GetItem(copy, i));
    } else if (PyTuple_Check(copy)) {
      for (Py_ssize_t i = 0; i < PyTuple_Size(copy); ++i)
        walk(PyTuple_GetItem(copy, i));
    }
  }
};

/// guard_copy(value, plain, hooks): (copy,) when `value` holds no zero,
/// (copy, reached, kept) when it does (kept: None, or what _keep_sets
/// keeps of its sets), or None when it changed while it was copied, or
/// (without hooks) holds anything but exact builtins. An error that
/// copying an object in it raises (as copy.deepcopy would) is raised.
nb::object guardCopy(nb::handle value, nb::handle plainCheck,
                     nb::handle hooks) {
  bool hooked = hooks.is_valid() && !hooks.is_none();
  if (hooked &&
      (!PyTuple_Check(hooks.ptr()) || PyTuple_Size(hooks.ptr()) != 5 ||
       !PyDict_Check(PyTuple_GetItem(hooks.ptr(), 4))))
    throw nb::type_error("guard_copy: hooks is a tuple of five");
  GuardCopier copier{plainCheck.ptr(), hooked ? hooks.ptr() : nullptr};
  PyObject *top = value.ptr();
  PyTypeObject *type = Py_TYPE(top);
  PyObject *copy = copier.copyOf(top, 0);
  if (!copy) {
    if (copier.leafFailed && PyErr_Occurred())
      throw nb::python_error();
    PyErr_Clear();
    return nb::none();
  }
  nb::object made = nb::steal(copy);
  if (!copier.zero)
    return nb::make_tuple(made);
  // What _walked takes (an OrderedDict, a subclass it does not walk and a
  // set are not reached by the note of where their zeros are).
  bool walked = type == &PyList_Type || type == &PyDict_Type ||
                type == &PyTuple_Type ||
                (PyTuple_Check(top) && copier.plain(type)) ||
                (hooked && (copier.leafKind(type) & ~GuardCopier::kDirect) ==
                               GuardCopier::kRebuild);
  if (PyErr_Occurred())
    PyErr_Clear();
  bool reached = walked && !copier.unreached;
  nb::object kept = nb::none();
  if (copier.sawSet || !copier.leafOf.empty()) {
    try {
      nb::dict tables;
      copier.keepSets(copy, 0, tables);
      if (nb::len(tables))
        kept = tables;
    } catch (const nb::python_error &) {
      return nb::none();
    } catch (const nb::builtin_exception &) {
      PyErr_Clear();
      return nb::none();
    }
  }
  return nb::make_tuple(made, reached, kept);
}

/// What was kept of the set `b` in `tables` (a KeptSets, or at depth 0 the
/// KeptSet of the outermost set itself), or null.
KeptSet *keptOf(PyObject *b, int depth, PyObject *tables) {
  if (!tables)
    return nullptr;
  PyTypeObject *type = Py_TYPE(tables);
  KeptSet *kept = nullptr;
  if (type == gKeptSetsType) {
    auto *all = reinterpret_cast<KeptSets *>(tables);
    uintptr_t id = reinterpret_cast<uintptr_t>(b);
    const uintptr_t *at =
        std::lower_bound(all->copies, all->copies + all->count, id);
    if (at != all->copies + all->count && *at == id)
      kept = reinterpret_cast<KeptSet *>(all->sets[at - all->copies]);
  } else if (type == gKeptSetType && depth == 0) {
    kept = reinterpret_cast<KeptSet *>(tables);
  }
  return kept && kept->copy == b ? kept : nullptr;
}

/// Whether the set `a` holds what its deep copy `b` was made from, by what
/// was kept of `b` (keptOf):
///
/// - With no member that holds a zero: `a == b`.
/// - With IdentityKeys: `a == b`, and `a` holds each of those objects.
/// - Where over an eighth hold a zero: `a` is walked once against the
///   members in order; the same objects, or the same bits, are the same.
/// - Else, or when those cannot tell (in another order, or other objects
///   that are equal): `a` less the members that hold no zero, as `==` takes
///   it (one pass, cheaper than `==`), must leave as many members as hold
///   one, each the same as its equal there (sameObjects).
///
/// Without what was kept, a small set is walked by sameMembers and a large
/// one cannot be told. An error is left for the caller to clear.
bool sameSets(PyObject *a, PyObject *b, Py_ssize_t size, int depth,
              PyObject *tables) {
  KeptSet *kept = keptOf(b, depth, tables);
  if (!kept)
    return size <= 16 && sameMembers(a, b, depth, tables);
  if (kept->size != size)
    return false;
  // Held: what was kept stays alive while `==` may run Python code.
  nb::object held = nb::borrow(reinterpret_cast<PyObject *>(kept));
  Py_ssize_t holding = kept->holding;
  if (holding == 0)
    // No member holds a zero: `==` tells it, as for a set with no zero.
    return PyObject_RichCompareBool(a, b, Py_EQ) == 1;
  if (kept->keyCount > 0) {
    int equal = PyObject_RichCompareBool(a, b, Py_EQ);
    if (equal != 1)
      return false;
    bool all = true;
    for (Py_ssize_t i = 0; all && i < kept->keyCount; ++i)
      all = PySet_Contains(a, kept->keys[i]) == 1;
    if (PyErr_Occurred())
      return false;
    if (all)
      return true;
  } else if (holding * 8 > size) {
    bool same = true;
    PyObject *it = PyObject_GetIter(a);
    // The set iterator's own next, called directly: an unchanged set is
    // walked to its end.
    auto next = it ? reinterpret_cast<iternextfunc>(
                         PyType_GetSlot(Py_TYPE(it), Py_tp_iternext))
                   : nullptr;
    for (Py_ssize_t i = 0; next && same; ++i) {
      PyObject *member = next(it);
      if (!member)
        break;
      same = i < size &&
             (reinterpret_cast<uintptr_t>(member) == kept->addresses[i] ||
              sameObjects(member, kept->order[i], false, depth + 1, tables));
      Py_DECREF(member);
    }
    Py_XDECREF(it);
    if (!it || PyErr_Occurred())
      return false;
    if (same)
      return true;
  }
  // In another order, or other objects. With no member that holds no zero,
  // the rest is `a`.
  nb::object rest = PySet_Size(kept->plain) == 0
                        ? nb::borrow(a)
                        : nb::steal(PyNumber_Subtract(a, kept->plain));
  if (!rest.is_valid() || !PyAnySet_Check(rest.ptr()) ||
      PySet_Size(rest.ptr()) != holding)
    return false;
  bool same = true;
  PyObject *it = PyObject_GetIter(rest.ptr());
  while (it && same) {
    PyObject *member = PyIter_Next(it);
    if (!member)
      break;
    PyObject *copied = PyDict_GetItemWithError(kept->zeros, member);
    same = copied && (member == copied ||
                      sameObjects(member, copied, false, depth + 1, tables));
    Py_DECREF(member);
  }
  Py_XDECREF(it);
  return it && same && !PyErr_Occurred();
}

/// Whether `o` is a complex number: Python's, or one whose type is named
/// for it (NumPy's complex64 and clongdouble are not subclasses of
/// complex).
bool complexNumber(PyObject *o) {
  if (PyComplex_Check(o))
    return true;
  PyObject *name = PyType_GetName(Py_TYPE(o));
  if (!name) {
    PyErr_Clear();
    return false;
  }
  Py_ssize_t size = 0;
  const char *text = PyUnicode_AsUTF8AndSize(name, &size);
  std::string_view named = text ? std::string_view(text, size) : "";
  bool found =
      named.find("complex") != std::string_view::npos || named == "clongdouble";
  if (!text)
    PyErr_Clear();
  Py_DECREF(name);
  return found;
}

/// Whether `o` is a number: an int, a float, or one that converts to them
/// (NumPy's scalars, Decimal, Fraction).
bool numberLike(PyObject *o) {
  if (PyFloat_Check(o) || PyLong_Check(o))
    return true;
  PyTypeObject *type = Py_TYPE(o);
  return PyType_GetSlot(type, Py_nb_float) || PyType_GetSlot(type, Py_nb_index);
}

/// Whether `a` and its copy `b`, equal and of two types, are the same: a
/// number of another type is so only when it is not zero (0 and -0.0, 0.0
/// and 0, are equal but differ in sign or type), and neither is complex
/// (1+0j and 1-0j are equal and nonzero, and equal to 1.0). Out of line,
/// off sameObjects' own path.
[[gnu::cold, gnu::noinline]] bool sameAcrossTypes(PyObject *a, PyObject *b) {
  if (complexNumber(a) || complexNumber(b))
    return false;
  bool number = numberLike(a) || numberLike(b);
  if (!number)
    return true;
  int nonzero = PyObject_IsTrue(b);
  if (nonzero < 0) {
    PyErr_Clear();
    return false;
  }
  return nonzero == 1;
}

/// Whether the list (or a list subclass that keeps `==`) `a` holds what
/// its copy `b` was made from (sameObjects); an exact list in it is walked
/// here too, without sameObjects' dispatch.
bool sameLists(PyObject *a, PyObject *b, bool compare, int depth,
               PyObject *tables) {
  nb::ft_object2_guard guard(a, b);
  Py_ssize_t size = listSize(a);
  if (size != listSize(b))
    return false;
#ifndef Py_LIMITED_API
  // The items in place (both lists are held, under a free-threaded
  // build too): those that are the same objects are passed over in
  // blocks; the items are read again after any comparison, which may
  // run Python code that changes the lists.
  for (Py_ssize_t i = 0;; ++i) {
    PyObject *const *itemsA = &PyList_GET_ITEM(a, 0);
    PyObject *const *itemsB = &PyList_GET_ITEM(b, 0);
    i = firstDifferent(itemsA, itemsB, i, size);
    if (i == size)
      return true;
    PyObject *itemA = itemsA[i], *itemB = itemsB[i];
    bool lists = Py_TYPE(itemA) == &PyList_Type &&
                 Py_TYPE(itemB) == &PyList_Type && depth < 32;
#ifndef Py_GIL_DISABLED
    // Two inner lists of the same objects (no Python code runs, and with
    // the GIL nothing else does): told here, without holding them or a
    // call.
    if (lists) {
      Py_ssize_t count = listSize(itemA);
      if (count == listSize(itemB) &&
          firstDifferent(&PyList_GET_ITEM(itemA, 0), &PyList_GET_ITEM(itemB, 0),
                         0, count) == count)
        continue;
    }
#endif
    nb::object heldA = nb::borrow(itemA), heldB = nb::borrow(itemB);
    if (!(lists ? sameLists(itemA, itemB, compare, depth + 1, tables)
                : sameObjects(itemA, itemB, compare, depth + 1, tables)) ||
        listSize(a) != size || listSize(b) != size)
      return false;
  }
#else
  for (size_t i = 0; i < static_cast<size_t>(size); ++i) {
    auto itemA = listItem(a, i), itemB = listItem(b, i);
    if (itemA.ptr() == itemB.ptr())
      continue;
    // Held: comparing them may run Python code that changes the lists.
    nb::object heldA = nb::borrow(itemA), heldB = nb::borrow(itemB);
    if (!sameObjects(heldA.ptr(), heldB.ptr(), compare, depth + 1, tables) ||
        listSize(a) != size || listSize(b) != size)
      return false;
  }
  return true;
#endif
}

bool sameObjects(PyObject *a, PyObject *b, bool compare, int depth,
                 PyObject *tables) {
  if (a == b)
    return true;
  PyTypeObject *type = Py_TYPE(a);
  if (depth > 32)
    return false;
  if (type == Py_TYPE(b)) {
    if (type == &PyFloat_Type || type == &PyComplex_Type)
      return sameNumberBits(a, b, type);
    PyTypeObject *base = walkedBase(a, type);
    if (base == &PyTuple_Type) {
      Py_ssize_t size = PyTuple_Size(a);
      if (size != PyTuple_Size(b))
        return false;
#ifndef Py_LIMITED_API
      // The items in place: those that are the same objects are passed
      // over in blocks.
      PyObject *const *itemsA = &PyTuple_GET_ITEM(a, 0);
      PyObject *const *itemsB = &PyTuple_GET_ITEM(b, 0);
      for (Py_ssize_t i = 0;; ++i) {
        i = firstDifferent(itemsA, itemsB, i, size);
        if (i == size)
          return true;
        nb::object heldA = nb::borrow(itemsA[i]), heldB = nb::borrow(itemsB[i]);
        if (!sameObjects(heldA.ptr(), heldB.ptr(), compare, depth + 1, tables))
          return false;
      }
#else
      for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject *itemA = PyTuple_GetItem(a, i), *itemB = PyTuple_GetItem(b, i);
        if (itemA == itemB)
          continue;
        nb::object heldA = nb::borrow(itemA), heldB = nb::borrow(itemB);
        if (!sameObjects(itemA, itemB, compare, depth + 1, tables))
          return false;
      }
      return true;
#endif
    }
    if (base == &PyList_Type)
      return sameLists(a, b, compare, depth, tables);
    if (base == &PyDict_Type) {
      nb::ft_object2_guard guard(a, b);
      if (PyDict_Size(a) != PyDict_Size(b))
        return false;
      Py_ssize_t i = 0, j = 0;
      PyObject *keyA, *valueA, *keyB, *valueB;
      while (PyDict_Next(a, &i, &keyA, &valueA)) {
        if (!PyDict_Next(b, &j, &keyB, &valueB) || keyA != keyB)
          return false;
        if (valueA == valueB)
          continue;
        nb::object heldA = nb::borrow(valueA), heldB = nb::borrow(valueB);
        if (!sameObjects(heldA.ptr(), heldB.ptr(), compare, depth + 1,
                         tables) ||
            PyDict_Size(a) != PyDict_Size(b))
          return false;
      }
      return true;
    }
    if (type == &PySet_Type || type == &PyFrozenSet_Type) {
      Py_ssize_t size = PySet_Size(a);
      if (size != PySet_Size(b))
        return false;
      bool same = sameSets(a, b, size, depth, tables);
      if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
      }
      return same;
    }
  }
  if (!compare)
    return false;
  int equal = PyObject_RichCompareBool(a, b, Py_EQ);
  if (equal < 0) {
    PyErr_Clear();
    return false;
  }
  if (!equal)
    return false;
  if (type == Py_TYPE(b))
    return true;
  return sameAcrossTypes(a, b);
}

/// Whether `n` items of `Size` bytes, from `p` and `q` with their strides,
/// have the same bytes: read as integers whose differences are or-ed, in
/// blocks, without a call or a branch per item.
template <size_t Size>
bool sameItems(const char *p, const char *q, Py_ssize_t n, Py_ssize_t sp,
               Py_ssize_t sq) {
  using Word =
      std::conditional_t<Size == 2, uint16_t,
                         std::conditional_t<Size == 4, uint32_t, uint64_t>>;
  constexpr size_t words = Size < 8 ? 1 : Size / 8;
  for (Py_ssize_t start = 0; start < n; start += 256) {
    Py_ssize_t end = std::min<Py_ssize_t>(n, start + 256);
    Word diff = 0;
    for (Py_ssize_t i = start; i < end; ++i) {
      const char *a = p + i * sp, *b = q + i * sq;
      for (size_t w = 0; w < words; ++w) {
        Word x, y;
        std::memcpy(&x, a + w * sizeof(Word), sizeof(Word));
        std::memcpy(&y, b + w * sizeof(Word), sizeof(Word));
        diff |= x ^ y;
      }
    }
    if (diff)
      return false;
  }
  return true;
}

bool sameAxes(const char *p, const char *q, const Py_buffer &x,
              const Py_buffer &y, int axis) {
  Py_ssize_t n = x.shape[axis], sp = x.strides[axis], sq = y.strides[axis];
  Py_ssize_t size = x.itemsize;
  if (axis + 1 < x.ndim) {
    for (Py_ssize_t i = 0; i < n; ++i, p += sp, q += sq)
      if (!sameAxes(p, q, x, y, axis + 1))
        return false;
    return true;
  }
  if (sp == size && sq == size)
    return std::memcmp(p, q, static_cast<size_t>(n * size)) == 0;
  switch (size) {
  case 2:
    return sameItems<2>(p, q, n, sp, sq);
  case 4:
    return sameItems<4>(p, q, n, sp, sq);
  case 8:
    return sameItems<8>(p, q, n, sp, sq);
  case 16:
    return sameItems<16>(p, q, n, sp, sq);
  default:
    for (Py_ssize_t i = 0; i < n; ++i, p += sp, q += sq)
      if (std::memcmp(p, q, static_cast<size_t>(size)) != 0)
        return false;
    return true;
  }
}

/// Whether `a` and its copy `b`, objects of one type that export buffers
/// (a kernel guard's check of a float or complex numpy array,
/// kernel/_guard.py), have the same shape, item format and bytes: a sign of
/// zero is a change, a NaN of the same bits is the same. Read in place, any
/// strides, no copy. False also when either exports none (it cannot tell).
bool sameBuffers(PyObject *a, PyObject *b) {
  if (Py_TYPE(a) != Py_TYPE(b))
    return false;
  Py_buffer x, y;
  if (PyObject_GetBuffer(a, &x, PyBUF_RECORDS_RO) != 0) {
    PyErr_Clear();
    return false;
  }
  if (PyObject_GetBuffer(b, &y, PyBUF_RECORDS_RO) != 0) {
    PyErr_Clear();
    PyBuffer_Release(&x);
    return false;
  }
  bool same = x.ndim == y.ndim && x.itemsize == y.itemsize && x.len == y.len &&
              x.format && y.format && std::strcmp(x.format, y.format) == 0;
  for (int i = 0; same && i < x.ndim; ++i)
    same = x.shape[i] == y.shape[i];
  if (same && x.len > 0) {
    const char *p = static_cast<const char *>(x.buf),
               *q = static_cast<const char *>(y.buf);
    same = x.ndim == 0 || !x.strides || !y.strides
               ? std::memcmp(p, q, static_cast<size_t>(x.len)) == 0
               : sameAxes(p, q, x, y, 0);
  }
  PyBuffer_Release(&y);
  PyBuffer_Release(&x);
  return same;
}

mlir::DialectRegistry makeRegistry() {
  mlir::DialectRegistry reg;
  reg.insert<pulse::PulseDialect>();
  reg.insert<classical::ClassicalDialect>();
  reg.insert<qop::QOpDialect>();
  reg.insert<cudm::CuDensityMatDialect>();
  reg.insert<mlir::arith::ArithDialect>();
  reg.insert<mlir::func::FuncDialect>();
  reg.insert<mlir::scf::SCFDialect>();
  reg.insert<mlir::ub::UBDialect>();
  reg.insert<mlir::LLVM::LLVMDialect>();
  return reg;
}

// Packed-buffer opcodes; they must match the opcodes in
// core/frontend/cudaq_pulse/kernel/packed_ir_builder.py.
constexpr int kOpAllocDrive = 0;
constexpr int kOpAllocReadout = 1;
constexpr int kOpAllocTone = 2;
constexpr int kOpWfGaussian = 3;
constexpr int kOpWfSquare = 4;
constexpr int kOpWfDrag = 5;
constexpr int kOpWfCosine = 6;
constexpr int kOpWfTanhRamp = 7;
constexpr int kOpWfGaussSquare = 8;
constexpr int kOpWfCustom = 9;
constexpr int kOpDrive = 10;
constexpr int kOpReadout = 11;
constexpr int kOpSync = 12;
constexpr int kOpWait = 13;
constexpr int kOpShiftPhase = 14;
constexpr int kOpSetPhase = 15;
constexpr int kOpShiftFreq = 16;
constexpr int kOpSetFreq = 17;
constexpr int kOpParam = 18;
constexpr int kOpNumConst = 19;
constexpr int kOpNumBinary = 20;
constexpr int kOpNumNeg = 21;
constexpr int kOpNumCast = 22;
constexpr int kOpWfCustomSamples = 23;
constexpr int kOpWfAdd = 24;
constexpr int kOpWfSub = 25;
constexpr int kOpWfMul = 26;
constexpr int kOpWfScale = 27;
constexpr int kOpWfNeg = 28;
constexpr int kOpForBegin = 29;
constexpr int kOpForEnd = 30;
constexpr int kOpIfBegin = 31;
constexpr int kOpElse = 32;
constexpr int kOpIfEnd = 33;
constexpr int kOpBlockBegin = 34;
constexpr int kOpBlockEnd = 35;
constexpr int kOpClassicalDeclare = 36;
constexpr int kOpClassicalSubmit = 37;
constexpr int kOpClassicalWait = 38;
constexpr int kOpClassicalCompare = 39;
constexpr int kOpVariableWait = 40;
constexpr int kOpSelect = 41;
constexpr int kOpMaxCycles = 42;
constexpr int kOpSite = 43;
constexpr int kOpAllocCoupling = 44;
constexpr int kOpDriveCoupling = 45;
constexpr int kOpStandIn = 46;
constexpr int kOpLeavePoint = 47;
constexpr int kOpLeaveValues = 48;
constexpr int kOpExpectation = 49;
constexpr int kOpCouplingTone = 50;
constexpr int kOpDriveCouplingToned = 51;
constexpr int kOpAllocMove = 52;
constexpr int kOpMove = 53;
constexpr int kOpLoopPeriod = 54;
constexpr int kOpWfDerivative = 55;
constexpr int kOpWfScaleComplex = 56;
constexpr int kOpProbe = 57;
constexpr int kOpAcquire = 58;
// The attribute on an scf.for that states its period (StatedPeriods.cpp).
constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";
// The payload of a line acquisition that carries the line's own number,
// frequency, Rabi scale and transition.
constexpr int64_t kNamedLinePayload = 7;
// A payload length of 0xFF means the length is in the next word.
constexpr int kExtendedPayload = 0xFF;

/// A record's header: its opcode, payload length, slot mask and how many
/// words the header takes. The decoder and holdsExpectationRecord read it
/// here, the one place the packed header's layout is written.
struct RecordHeader {
  int opcode;
  int64_t plen;
  int pmask;
  size_t headerWords;
};

/// The header of the record at word `cur` of the `len` words at `d`.
/// Always inlined: the decoder reads it as if written in its loop.
[[gnu::always_inline]] inline RecordHeader
readRecordHeader(const int64_t *d, size_t cur, size_t len) {
  int64_t hdr = d[cur];
  int opcode = static_cast<int>(hdr & 0xFF);
  int64_t plen = (hdr >> 8) & 0xFF;
  int pmask = static_cast<int>((hdr >> 16) & 0xFFFF);
  size_t headerWords = 1;
  if (plen == kExtendedPayload) {
    if (cur + 1 >= len || d[cur + 1] < 0)
      throw std::invalid_argument("packed: truncated record at word " +
                                  std::to_string(cur));
    plen = d[cur + 1];
    headerWords = 2;
  }
  return {opcode, plen, pmask, headerWords};
}

/// a + b and a * b, or nothing where they overflow. Each builtin is the
/// condition of its own if: a call's arguments run in no fixed order, so
/// one argument must not read what another writes.
template <typename T>
std::optional<T> checkedAdd(T a, T b) {
  T r{};
  if (__builtin_add_overflow(a, b, &r))
    return std::nullopt;
  return r;
}

template <typename T>
std::optional<T> checkedMul(T a, T b) {
  T r{};
  if (__builtin_mul_overflow(a, b, &r))
    return std::nullopt;
  return r;
}

/// A literal in a packed program that its op cannot take. `word` is the
/// offset of the record that holds it, which the frontend maps back to the
/// kernel line that wrote it.
struct PackedValueError : std::invalid_argument {
  PackedValueError(const std::string &what, size_t word)
      : std::invalid_argument(what), word(word) {}
  size_t word;
};

/// What the exports cannot say yet; NotImplementedError in Python.
struct NotSupportedYet : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program the walk along a measurement path cannot follow (simulation
/// and emulation); ExecutionError in Python.
struct WalkError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A value the simulation call gave that the program cannot run with (its
/// levels, its quantum system); InvalidValueError in Python.
struct InvalidValue : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program that takes expectations, met by a walk that does not take
/// them: the simulation takes such a program on a path of its own
/// (runtime/_expectations.py). `_ExpectationsHeldError` of the simulation
/// module in Python.
struct ExpectationsHeld : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// A program the compiler refuses as written; CompilationError in Python.
struct Refused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

CUDAQ_PULSE_MESSAGE_TEXT constexpr char kErrorsModule[] = "cudaq_pulse._errors";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kCompilationError[] =
    "CompilationError";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kExecutionError[] = "ExecutionError";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kInvalidValueError[] =
    "InvalidValueError";

/// Set `what` as the frontend's error `name` (ExecutionError, a RuntimeError
/// too; InvalidValueError, a ValueError too); as the built-in `fallback`
/// where the extension is loaded without the frontend.
[[gnu::cold]] inline void setFrontendError(const char *name, PyObject *fallback,
                                           const char *what) {
  PyObject *errors = PyImport_ImportModule(kErrorsModule);
  PyObject *type = errors ? PyObject_GetAttrString(errors, name) : nullptr;
  if (!type)
    PyErr_Clear();
  PyErr_SetString(type ? type : fallback, what);
  Py_XDECREF(type);
  Py_XDECREF(errors);
}

/// Raise `what`, which stopped a walk at `op`, with the place of the
/// operation where the module was read from text.
[[noreturn, gnu::cold, gnu::noinline]] void walkStopped(std::string what,
                                                        mlir::Operation *op) {
  throw WalkError(pulse::walkFailure(std::move(what), op));
}

/// Raise what stopped `walker`.
template <typename Walker>
[[noreturn, gnu::cold, gnu::noinline]] void walkFailed(const Walker &walker) {
  walkStopped(walker.error, walker.errorOp);
}

/// What a program asks that is not available yet; UnsupportedError
/// (cudaq_pulse) in Python.
struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// The module attribute of a program that holds a coupling line, set where
/// one is made (the packed decoder), so that asking costs nothing per op.
using pulse::kCouplingLinesAttr;
using pulse::kCouplingToneAttr;
using pulse::kFollowedAttr;

/// What a kernel asks that the compiler refuses; CompilationError
/// (cudaq_pulse) in Python.
struct KernelRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using pulse::holdsCouplingLine;

/// Refuse the op `op` a kernel made as `kernelName` where its verifier does,
/// with the verifier's reason in the kernel's names: what the decoder checks
/// of an op whose operands a kernel may give it unfit (a derivative of
/// samples, an acquisition of a probe chosen by an if).
[[gnu::cold, gnu::noinline]] void refuseUnfit(mlir::Operation *op,
                                              llvm::StringRef kernelName) {
  std::string why;
  {
    mlir::ScopedDiagnosticHandler capture(op->getContext(),
                                          [&](mlir::Diagnostic &diagnostic) {
                                            if (why.empty())
                                              why = diagnostic.str();
                                            return mlir::success();
                                          });
    if (mlir::succeeded(mlir::verify(op, /*verifyRecursively=*/false)))
      return;
  }
  std::string opName = "'" + op->getName().getStringRef().str() + "' op ";
  if (llvm::StringRef(why).starts_with(opName))
    why = kernelName.str() + "() " + why.substr(opName.size());
  static constexpr std::pair<llvm::StringLiteral, llvm::StringLiteral>
      kKernelNames[] = {{"'pulse.custom_samples'", "custom_samples()"},
                        {"'pulse.derivative'", "derivative()"},
                        {"'pulse.drag'", "drag()"},
                        {"'pulse.mul'", "wf_mul()"}};
  for (const auto &[mlirName, name] : kKernelNames) {
    size_t at = why.find(mlirName.str());
    if (at != std::string::npos)
      why.replace(at, mlirName.size(), name.str());
  }
  throw KernelRefused(why);
}

/// Refuse a program that holds a coupling line where a controller's program
/// is walked for an export. The check of a controller's limits takes this
/// refusal for its own walk of the program (coupled_controller_program,
/// cudaq_pulse._coupling_limits), which knows the text's start.
LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) inline void
refuseCouplingLines(mlir::ModuleOp module) {
  if (holdsCouplingLine(module)) [[unlikely]]
    throw Unsupported(
        "this program holds a coupling line, which is not exported: not in "
        "cudaq-pulse.controller/1, cudaq-pulse.controller/2 or "
        "cudaq-pulse.emulation/1, whose formats do not change. A backend is "
        "to read such a program through the typed walk of the scheduled "
        "program, which is not available yet. It compiles for a control "
        "system, which checks its controller's limits, and pulse.simulate "
        "simulates it");
}

/// Refuse a program that holds a coupling line where its operator program
/// is made (its qop, cudm and llvm forms, an emulation): the operator
/// dialect has no term for its pulses. pulse.simulate maps them with the
/// quantum system (runtime/_coupled.py), on this refusal.
LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) inline void
refuseSimulatedCouplingLines(mlir::ModuleOp module) {
  if (holdsCouplingLine(module)) [[unlikely]]
    throw Unsupported(pulse::kNoOperatorProgram);
}

/// refuseSimulatedCouplingLines unless the module was asked to lower its
/// pulses on coupling lines for whoever maps them (PulseToQOp.cpp).
LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) inline void
refuseUnaskedCouplingLines(mlir::ModuleOp module) {
  auto asked =
      module->getAttrOfType<mlir::BoolAttr>("pulse.simulate_coupling_lines");
  if (!asked || !asked.getValue())
    refuseSimulatedCouplingLines(module);
}

/// What differs between the two compilations of the walks below: of a
/// module without coupling lines (the bindings), and of one that holds some
/// (bindingsCoupled.cpp). With these names replaced by what they stand for,
/// the first is, past the test at the walks' entry, the code it was before
/// coupling lines existed.
#if PULSE_BINDINGS_COUPLED
using LineTracer = pulse::coupled::AllocationTracer;
namespace line_timing = pulse::coupled;
#define PULSE_LINE_FETCHES                                                     \
  pulse::GetDriveLineOp, pulse::GetReadoutLineOp, pulse::GetCouplingLineOp
#define PULSE_LINE_PULSES                                                      \
  pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp, pulse::WaitOp,             \
      pulse::DriveBasebandOp
/// A pulse on a coupling line is a drive, as the kernel wrote it.
inline std::string eventKind(mlir::Operation &op) {
  return mlir::isa<pulse::DriveBasebandOp>(op)
             ? std::string("drive")
             : op.getName().stripDialect().str();
}
/// Of a coupling line, the lowest of its qudits; -1 for one not bound.
inline int64_t eventQudit(mlir::Operation *allocation) {
  if (!mlir::isa<pulse::GetCouplingLineOp>(allocation))
    return pulse::coupled::quditOf(allocation);
  llvm::SmallVector<int64_t, 2> qudits =
      pulse::coupled::couplingQudits(allocation);
  return llvm::is_contained(qudits, -1) ? -1 : *llvm::min_element(qudits);
}
#else
using LineTracer = pulse::AllocationTracer;
namespace line_timing = pulse;
#define PULSE_LINE_FETCHES pulse::GetDriveLineOp, pulse::GetReadoutLineOp
#define PULSE_LINE_PULSES                                                      \
  pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp, pulse::WaitOp
#endif

/// Refuse a readout whose mode the exports do not support yet: only iq.
inline void requireExportedMode(mlir::Operation *op) {
  if (auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op);
      readout && readout.getMode() != pulse::ReadoutMode::IQ) [[unlikely]]
    throw NotSupportedYet("readout mode " +
                          pulse::stringifyReadoutMode(readout.getMode()).str() +
                          " is not supported by the exports yet; only iq is");
}

/// `value` as Python's repr() writes a float.
[[gnu::cold]] std::string pythonFloat(double value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return value > 0 ? "inf" : "-inf";
  char text[32];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(text, sizeof text, "%.*g", digits, value);
    if (std::strtod(text, nullptr) == value)
      break;
  }
  std::string result(text);
  if (result.find_first_of(".en") == std::string::npos)
    result += ".0";
  return result;
}

// Out of line, so that the decode loop builds no strings until one fails.
[[noreturn, gnu::cold, gnu::noinline]] void
rejectPacked(const std::string &what, const char *rule, const std::string &got,
             size_t word) {
  throw PackedValueError(what + " " + rule + ", got " + got, word);
}

/// The value of a line or tone as it enters `arm`, an arm of an if being
/// built: the version of it that no op of the arm made. `entered` holds,
/// for a result of an if that lies in an arm of another, the value that
/// entered that if, so that the enclosing if does not walk its arms again.
inline mlir::Value
enteringArm(mlir::Value value, mlir::Block *arm,
            const llvm::DenseMap<mlir::Value, mlir::Value> &entered) {
  while (value) {
    mlir::Operation *made = value.getDefiningOp();
    if (!made || !arm ||
        (made->getBlock() != arm && !arm->findAncestorOpInBlock(*made)))
      break;
    if (!entered.empty()) {
      auto inner = entered.find(value);
      if (inner != entered.end()) {
        value = inner->second;
        continue;
      }
    }
    mlir::Value before = pulse::linearPredecessor(value);
    if (!before)
      break;
    value = before;
  }
  return value;
}

/// What a line or tone value is a version of: its line (a line's own tone
/// stands for its line), or, for a tone of its own, the pulse.tone that made
/// it. Null when neither is found.
inline mlir::Operation *lineOrTone(LineTracer &trace, mlir::Value value) {
  if (mlir::Operation *line = trace(value))
    return line;
  while (mlir::Value before = pulse::linearPredecessor(value))
    value = before;
  mlir::Operation *made = value.getDefiningOp();
  return made && mlir::isa<pulse::ToneOp>(made) ? made : nullptr;
}

/// Whether `op` is in `block` or in a region of an op of it.
inline bool within(mlir::Operation *op, mlir::Block *block) {
  return block &&
         (op->getBlock() == block || block->findAncestorOpInBlock(*op));
}

/// Whether two operands are one number: one value, or equal constants.
inline bool sameNumber(mlir::Value a, mlir::Value b) {
  llvm::APFloat x(0.0), y(0.0);
  return a == b || (mlir::matchPattern(a, mlir::m_ConstantFloat(&x)) &&
                    mlir::matchPattern(b, mlir::m_ConstantFloat(&y)) &&
                    x.bitwiseIsEqual(y));
}

/// Whether `tone` is, on every path that reaches it, a frame made at the
/// frequency and phase `like` is made at and only played since: no op
/// changed its phase or frequency. An if's result is so when what each of
/// its arms yields there is; a loop's, when what the loop began with and
/// what its body gives back are; a schedule block's, when what its body
/// yields is. Every value is looked at once.
inline bool asMade(mlir::Value tone, mlir::Operation *like) {
  llvm::SmallVector<mlir::Value, 16> open{tone};
  llvm::DenseSet<mlir::Value> seen;
  while (!open.empty()) {
    mlir::Value value = open.pop_back_val();
    if (!value)
      return false;
    if (!seen.insert(value).second)
      continue;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *parent = argument.getOwner()->getParentOp();
      unsigned place = argument.getArgNumber();
      if (auto block = mlir::dyn_cast_or_null<pulse::ScheduleBlockOp>(parent)) {
        open.push_back(block.getInputs()[place]);
        continue;
      }
      // An iteration begins with what the loop began with, or with what
      // the iteration before it gave back.
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(parent);
      if (!loop || place == 0)
        return false;
      open.push_back(loop.getInitArgs()[place - 1]);
      open.push_back(loop.getBody()->getTerminator()->getOperand(place - 1));
      continue;
    }
    mlir::Operation *made = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (mlir::isa<pulse::ToneOp>(made)) {
      if (!sameNumber(made->getOperand(0), like->getOperand(0)) ||
          !sameNumber(made->getOperand(1), like->getOperand(1)) ||
          made->getAttr(pulse::kTransitionAttr) !=
              like->getAttr(pulse::kTransitionAttr))
        return false;
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(made)) {
      open.push_back(branch.thenYield().getOperand(index));
      open.push_back(branch.elseYield().getOperand(index));
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(made)) {
      open.push_back(loop.getInitArgs()[index]);
      open.push_back(loop.getBody()->getTerminator()->getOperand(index));
    } else if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(made)) {
      open.push_back(
          block.getBody().front().getTerminator()->getOperand(index));
    } else if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                              pulse::IQAcquireOp>(made)) {
      open.push_back(pulse::linearPredecessor(value));
    } else {
      return false;
    }
  }
  return true;
}

/// Whether `then` and `other`, which the two arms of an if yield in one
/// result, are versions of different lines, or of different tones. Looked
/// up only when the arms did not begin with one value there: both arms
/// begin with the same version of every line.
///
/// Whether an op in `arm` changes the tone `entered`, a version from
/// outside the arm, or a later version of it: any op given it there other
/// than a play. A play's tone result is followed, and so is what a loop,
/// an if or a schedule block inside the arm makes of it.
inline bool changedIn(mlir::Value entered, mlir::Block *arm) {
  if (!arm)
    return false;
  llvm::SmallVector<mlir::Value, 8> open{entered};
  llvm::DenseSet<mlir::Value> seen;
  while (!open.empty()) {
    mlir::Value value = open.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (!within(user, arm))
        continue;
      unsigned place = use.getOperandNumber();
      if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                         pulse::IQAcquireOp>(user)) {
        for (mlir::OpResult result : user->getResults())
          if (mlir::isa<pulse::ToneType>(result.getType()))
            open.push_back(result);
      } else if (mlir::isa<mlir::scf::YieldOp, pulse::YieldOp>(user)) {
        // What a region inside the arm yields is its op's result there,
        // and a loop's next iteration begins with it.
        mlir::Operation *parent = user->getParentOp();
        if (!parent || place >= parent->getNumResults())
          return true;
        open.push_back(parent->getResult(place));
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
          open.push_back(loop.getRegionIterArgs()[place]);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        for (auto [init, argument, result] :
             llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                       loop.getResults()))
          if (init == value) {
            open.push_back(argument);
            open.push_back(result);
          }
      } else if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(user)) {
        for (auto [input, argument] : llvm::zip(
                 block.getInputs(), block.getBody().front().getArguments()))
          if (input == value)
            open.push_back(argument);
      } else {
        return true;
      }
    }
  }
  return false;
}

/// The first read of a transition's tone inside an arm makes a pulse.tone
/// there, so two arms may yield frames of two ops for what the kernel
/// reads as one tone. A read still in view at the if (`kept` tells: made
/// in a block open around the if) is the one a read of the same tone
/// returns, in the arms too: such a frame and another such, or one that an
/// arm of this if made, are two tones of the kernel, also at one
/// frequency. Otherwise: what reads the result follows the frame the first
/// arm yields, as it is on each path. That is the other path's tone too
/// when the other arm's frame is made alike and only played, and the first
/// arm's is either its own (made in that arm, whatever the arm then does to
/// it) or made alike, only played, and not changed by the other arm
/// (`entered` is the version of it the if began with). A frame an op
/// changed on the other path is another tone.
inline bool differentLines(mlir::Value then, mlir::Block *thenArm,
                           mlir::Value entered, mlir::Value other,
                           mlir::Block *elseArm,
                           llvm::function_ref<bool(mlir::Operation *)> kept) {
  LineTracer trace;
  mlir::Operation *a = lineOrTone(trace, then);
  mlir::Operation *b = lineOrTone(trace, other);
  if (!a || !b || a == b)
    return false;
  if (!mlir::isa<pulse::ToneOp>(a) || !mlir::isa<pulse::ToneOp>(b))
    return true;
  bool ownA = within(a, thenArm), ownB = within(b, elseArm);
  bool keptA = kept(a), keptB = kept(b);
  if ((keptA && (keptB || ownB)) || (keptB && ownA))
    return true;
  return !(asMade(other, a) &&
           (ownA || (asMade(then, a) && !changedIn(entered, elseArm))));
}

/// A result of an if that is no value: its arms leave versions of
/// different lines there, or, when `tone`, of different tones. `word` is the
/// if's record and `place` the result's place among the record's results.
struct MixedResult {
  size_t word;
  int64_t place;
  bool tone;
};

// The frontend reads what follows "arms:" as the result, by place, that
// holds different lines after the if (compiler.py, _rejected_literal),
// ",tone" after it as the result being a tone, and ",loop" as a loop having
// to carry that result from one iteration to the next.
[[noreturn, gnu::cold, gnu::noinline]] void rejectArms(const MixedResult &from,
                                                       bool carried = false) {
  throw PackedValueError("arms:" + std::to_string(from.place) +
                             (from.tone ? ",tone" : "") +
                             (carried ? ",loop" : ""),
                         from.word);
}

// A record names a value no record made: a result of an if that is no
// value (the error is at that if), or a malformed buffer. Out of line, so
// that the lookup every operand goes through is a find and a compare.
[[noreturn, gnu::cold, gnu::noinline]] void
unknownValue(const llvm::DenseMap<int64_t, MixedResult> &mixed, int64_t vid) {
  auto lost = mixed.find(vid);
  if (lost != mixed.end())
    rejectArms(lost->second);
  throw std::runtime_error("packed: SSA value not found for vid=" +
                           std::to_string(vid));
}

#if PULSE_BINDINGS_COUPLED
/// What the passes do not do yet in a module that holds a coupling line:
/// the decoder refuses the record that asks for it.
[[noreturn]] inline void refuseBesideCouplingLine(const char *what) {
  throw Unsupported(std::string("a program that holds a coupling line cannot "
                                "hold ") +
                    what + " yet");
}

/// Whether the `len` packed words at `d` hold a record of a coupling line
/// (its fetch, a pulse on it, its tone). This compilation also decodes a
/// program that takes a move line and no coupling line (kOpAllocMove), which
/// the refusals beside a coupling line do not concern: its module goes to the
/// walks and passes of programs without one.
inline bool holdsCouplingRecord(const int64_t *d, size_t len) {
  for (size_t cur = 0; cur < len;) {
    const RecordHeader header = readRecordHeader(d, cur, len);
    if (header.opcode == kOpAllocCoupling ||
        header.opcode == kOpDriveCoupling || header.opcode == kOpCouplingTone ||
        header.opcode == kOpDriveCouplingToned)
      return true;
    cur += header.headerWords + static_cast<size_t>(header.plen);
  }
  return false;
}

/// madeFrom for a pulse on a coupling line.
inline bool madeOnCouplingLine(mlir::Value value, mlir::Value given) {
  auto drive = value.getDefiningOp<pulse::DriveBasebandOp>();
  return drive && drive.getLine() == given;
}
#else
/// What the second compilation refused, thrown as this unit's own type.
inline void throwCoupled(const cudaq_pulse::CoupledFailure &failure) {
  using cudaq_pulse::CoupledFailure;
  switch (failure.kind) {
  case CoupledFailure::None:
    return;
  case CoupledFailure::PackedValue:
    throw PackedValueError(failure.what, failure.word);
  case CoupledFailure::NotSupportedYet:
    throw NotSupportedYet(failure.what);
  case CoupledFailure::Unsupported:
    throw Unsupported(failure.what);
  case CoupledFailure::KernelRefused:
    throw KernelRefused(failure.what);
  case CoupledFailure::Refused:
    throw Refused(failure.what);
  }
}
#endif

/// Whether `value` is what an op that takes one line or one tone and gives
/// it back made of `given`: the op is given `given`, of `value`'s type.
/// Such an op has one operand of each of those types, so no other check is
/// needed; a sync, a loop, a block or an if is not asked here. A drive,
/// the op most arms hold, is asked first, by the places of its line and
/// its tone. True only for a line or a tone: these ops are given nothing
/// else that they give back.
inline bool madeFrom(mlir::Value value, mlir::Value given) {
  mlir::Operation *op = value.getDefiningOp();
  if (!op)
    return false;
  if (mlir::isa<pulse::DriveOp>(op))
    return (op->getOperand(0) == given || op->getOperand(2) == given) &&
           given.getType() == value.getType();
  if (!pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp, pulse::WaitOp,
                      pulse::ShiftPhaseOp, pulse::IQAcquireOp,
                      pulse::ShiftFrequencyOp, pulse::SetPhaseOp,
                      pulse::SetFrequencyOp>(op))
    return false;
  for (mlir::Value operand : op->getOperands())
    if (operand == given)
      return operand.getType() == value.getType();
  return false;
}

// A line passed to one sync twice: it would be consumed twice, and a line
// is in step with itself. `first` and `second` count from one, as the
// call's lines do once its lists are flattened.
[[noreturn, gnu::cold, gnu::noinline]] void
rejectRepeatedLine(int64_t first, int64_t second, size_t word) {
  throw PackedValueError("sync(): lines " + std::to_string(first) + " and " +
                             std::to_string(second) +
                             " are the same line; a line is in step with "
                             "itself, so pass it once",
                         word);
}

[[noreturn, gnu::cold, gnu::noinline]] void
rejectFloat(const char *what, const char *rule, double got, size_t word) {
  rejectPacked(what, rule, pythonFloat(got), word);
}

[[noreturn, gnu::cold, gnu::noinline]] void
rejectSample(int64_t index, double got, size_t word) {
  rejectPacked("custom_samples() sample " + std::to_string(index),
               "must be finite", pythonFloat(got), word);
}

/// Collects the error diagnostics emitted while it is alive, so that a
/// failure can report them in the Python exception instead of on stderr.
class DiagnosticCollector {
public:
  explicit DiagnosticCollector(mlir::MLIRContext *ctx)
      : owner_(std::this_thread::get_id()),
        handler_(ctx, [this](mlir::Diagnostic &diagnostic) {
          // Modules from specialize() share a context; another thread's
          // pipeline may be running on it too.
          if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error ||
              std::this_thread::get_id() != owner_)
            return mlir::failure();
          llvm::raw_string_ostream os(messages_);
          // An op numbered for idle replacement reads as one with no
          // location, as the same op compiled without the rule does.
          mlir::Location where = diagnostic.getLocation();
          if (auto site = mlir::dyn_cast<mlir::FileLineColLoc>(where);
              site && site.getFilename().getValue() == "pulse.site")
            where = mlir::UnknownLoc::get(where.getContext());
          os << "\n  " << where << ": " << diagnostic;
          for (mlir::Diagnostic &note : diagnostic.getNotes())
            os << "\n    note: " << note;
          return mlir::success();
        }) {}

  [[noreturn]] void fail(const std::string &what) const {
    // What a pass refused of the kernel, by the code it left, is the
    // kernel's to fix.
    switch (std::exchange(pulse::lastRefusal, pulse::Refusal::None)) {
    case pulse::Refusal::None:
      break;
    case pulse::Refusal::ComplexWaveform:
      throw KernelRefused(what + messages_);
    case pulse::Refusal::NotSimulated:
      throw Unsupported(pulse::kNoOperatorProgram);
    }
    throw std::runtime_error(what + messages_);
  }

private:
  std::string messages_;
  std::thread::id owner_;
  mlir::ScopedDiagnosticHandler handler_;
};

/// Parse `text`, raising with the parser diagnostics on failure.
mlir::OwningOpRef<mlir::ModuleOp> parseModule(const std::string &text,
                                              mlir::MLIRContext *ctx,
                                              const std::string &what) {
  DiagnosticCollector diagnostics(ctx);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, ctx);
  if (!module) {
    cudaq_pulse::requireSimulationDialect(text, ctx);
    diagnostics.fail(what);
  }
  return module;
}

/// Run `pm` on `op`, raising with the collected diagnostics on failure.
void runPipeline(mlir::PassManager &pm, mlir::Operation *op,
                 const std::string &what) {
  DiagnosticCollector diagnostics(pm.getContext());
  if (mlir::failed(pm.run(op)))
    diagnostics.fail(what);
}

/// Whether CUDAQ_PULSE_VERIFY=1 asks for the verifications that only catch a
/// bug of the compiler itself: of the module run_passes() leaves, which
/// scheduling verifies next anyway, and of a specialization rescheduled from
/// a verified module. The test suite sets it; read once per process.
bool verifyEverything() {
  static const bool on = [] {
    const char *text = std::getenv("CUDAQ_PULSE_VERIFY");
    if (!text || !*text || std::strcmp(text, "0") == 0)
      return false;
    if (std::strcmp(text, "1") == 0)
      return true;
    throw std::invalid_argument(
        std::string("CUDAQ_PULSE_VERIFY must be 0 or 1, not '") + text + "'");
  }();
  return on;
}

/// Run `pm` on `op` and, with `verify`, verify `op` once at the end, where
/// the pass manager would verify all of it after each pass that changed it.
void runPipelineVerifyingOnce(mlir::PassManager &pm, mlir::Operation *op,
                              const std::string &what, bool verify = true) {
  DiagnosticCollector diagnostics(pm.getContext());
  pm.enableVerifier(false);
  if (mlir::failed(pm.run(op)) || (verify && mlir::failed(mlir::verify(op))))
    diagnostics.fail(what);
}

/// The discardable attributes the walks over a module read, by their
/// interned names: reading an attribute by its interned name compares
/// pointers, where reading it by its spelling compares strings with each
/// inherent and discardable name of the op, and interning a name is a
/// lookup in the context's uniquer. None of them is inherent on any op.
struct AttrNames {
  explicit AttrNames(mlir::MLIRContext *context)
      : timeline(mlir::StringAttr::get(context, classical::kTimelineAttr)),
        variable(mlir::StringAttr::get(context, "classical.variable")),
        blocking(mlir::StringAttr::get(context, "classical.blocking")),
        device(mlir::StringAttr::get(context, "classical.device")),
        instance(mlir::StringAttr::get(context, classical::kInstanceAttr)),
        budget(mlir::StringAttr::get(context, "classical.budget_cycles")),
        variableWait(mlir::StringAttr::get(context, "pulse.variable_wait")),
        minCycles(mlir::StringAttr::get(context, "pulse.min_cycles")),
        maxCycles(mlir::StringAttr::get(context, "pulse.max_cycles")),
        framePhaseOffset(mlir::StringAttr::get(context, "frame_phase_offset")),
        phaseOffset(mlir::StringAttr::get(context, "phase_offset")) {}
  mlir::StringAttr timeline, variable, blocking, device, instance, budget,
      variableWait, minCycles, maxCycles, framePhaseOffset, phaseOffset;

  static bool has(mlir::Operation *op, mlir::StringAttr name) {
    return static_cast<bool>(op->getDiscardableAttr(name));
  }
};

/// The threads every context the bindings run passes in runs them on: one
/// pool for the process, of kMaxThreads threads, or fewer where the process
/// may run on fewer hardware threads. A pass manager's first run in a
/// context copies its nested passes once for each thread of the context's
/// pool; a context with a pool of its own would have one thread for each
/// hardware thread, so on a 128-thread machine every new context copied
/// each pass manager 128 times. Threads are started as work first needs
/// them and kept for the next contexts.
///
/// Never destroyed: a context may be freed during static destruction, and
/// destroying the pool would wait for its threads. A forked child has none
/// of the parent's threads, so it starts a pool of its own and moves the
/// contexts it kept onto it (ContextStore::handleForks); the parent's is
/// abandoned.
///
/// The contexts load() reads modules into run theirs on the thread that
/// asks for them (Pool::Load, InPlacePool.h): a loaded module holds its entry
/// and the functions its calls run, which MLIR verifies and schedules side by
/// side on a context's threads, and where those threads ran, and how long
/// the caller waited for them, decided what a load counted, which then
/// differed from run to run. Run where they are asked for, the tasks run in
/// order, and the context keeps its uniquers' locks, which a context made
/// without threading does not have, for the Python threads that share it.
class CompileThreads {
public:
  static constexpr unsigned kMaxThreads = 4;
  enum class Pool { Compile, Load };

  /// The pool, made on first use.
  static llvm::ThreadPoolInterface &pool(Pool which = Pool::Compile) {
    if (which == Pool::Load)
      return cudaq_pulse::inPlacePool();
    std::lock_guard<std::mutex> guard(lock());
    llvm::ThreadPoolInterface *&current = slot();
    if (!current) {
      llvm::ThreadPoolStrategy strategy;
      strategy.ThreadsRequested = kMaxThreads;
      strategy.Limit = true;
      current = new llvm::DefaultThreadPool(strategy);
    }
    return *current;
  }

  /// Run `context`'s passes on the pool. `context` has threading disabled.
  static void share(mlir::MLIRContext &context, Pool which = Pool::Compile) {
    context.setThreadPool(pool(which));
  }

  /// In a forked child, where nothing else runs: the next pool() is a new
  /// pool. The parent's is left as it is.
  static void forgetInChild() { slot() = nullptr; }

  /// The lock is held across fork, so that a child inherits it unlocked.
  static void handleForks() {
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] { lock().unlock(); });
  }

private:
  static std::mutex &lock() {
    static auto *mutex = new std::mutex();
    return *mutex;
  }
  static llvm::ThreadPoolInterface *&slot() {
    static llvm::ThreadPoolInterface *current = nullptr;
    return current;
  }
};

/// What each context made by makeContext keeps for its next modules.
///
/// Its scheduling pass managers, by the options that built them, for modules
/// scheduled alike, and its run_passes() pass managers, by their pipeline:
/// building one, and its first run on a multithreaded context, which copies
/// its nested passes for each thread, cost as much as scheduling a small
/// module. One being run is taken out, so that no two threads run it at
/// once.
///
/// Its AttrNames, interned once for the life of the context, and the latest
/// texts set_attributes() parsed in it.
class ContextStore {
public:
  /// (policy, rcp's four resource limits or zeros, whether the classical
  /// calls are checked, whether the frame-changes pass runs).
  using Options =
      std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, bool, bool>;

  /// `pool` is the pool `context` runs its passes on (CompileThreads).
  explicit ContextStore(
      mlir::MLIRContext *context,
      CompileThreads::Pool pool = CompileThreads::Pool::Compile)
      : context(context), pool(pool) {
    std::lock_guard<std::mutex> guard(lock());
    contexts()[context] = this;
  }
  ~ContextStore() {
    std::lock_guard<std::mutex> guard(lock());
    contexts().erase(context);
  }
  ContextStore(const ContextStore &) = delete;
  ContextStore &operator=(const ContextStore &) = delete;

  /// The frozen pattern set of `context` kept under `key`, made by `make`
  /// the first time (outside the lock: two threads may both make it, and
  /// the first kept is the one every caller gets). A context without a
  /// store keeps none: each call makes the set anew.
  static std::shared_ptr<const mlir::FrozenRewritePatternSet>
  frozen(mlir::MLIRContext *context, const std::string &key,
         llvm::function_ref<mlir::RewritePatternSet()> make) {
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &sets = found->second->patternSets;
        if (auto it = sets.find(key); it != sets.end())
          return it->second;
      }
    }
    auto made = std::make_shared<const mlir::FrozenRewritePatternSet>(make());
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return made;
    auto &sets = found->second->patternSets;
    if (sets.size() >= kMaxPatternSets && !sets.count(key))
      sets.clear();
    return sets.emplace(key, std::move(made)).first->second;
  }

  /// A kept pass manager of `context` built with `options`, or null.
  static std::unique_ptr<mlir::PassManager> take(mlir::MLIRContext *context,
                                                 const Options &options) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return nullptr;
    auto &kept = found->second->kept;
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->first == options) {
        std::unique_ptr<mlir::PassManager> passes = std::move(it->second);
        kept.erase(it);
        return passes;
      }
    return nullptr;
  }

  /// Keep `passes`, built with `options`, if `context` keeps pass managers:
  /// the latest few.
  static void keep(mlir::MLIRContext *context, Options options,
                   std::unique_ptr<mlir::PassManager> passes) {
    std::unique_ptr<mlir::PassManager> dropped; // destroyed unlocked
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end()) {
      dropped = std::move(passes);
      return;
    }
    auto &kept = found->second->kept;
    if (kept.size() == kMaxKept) {
      dropped = std::move(kept.front().second);
      kept.erase(kept.begin());
    }
    kept.emplace_back(std::move(options), std::move(passes));
  }

  /// A kept run_passes() pass manager of `context` for `pipeline`, or null.
  static std::unique_ptr<mlir::PassManager>
  takePipeline(mlir::MLIRContext *context,
               const std::vector<std::string> &pipeline) {
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end())
      return nullptr;
    auto &kept = found->second->pipelines;
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (it->first == pipeline) {
        std::unique_ptr<mlir::PassManager> passes = std::move(it->second);
        kept.erase(it);
        return passes;
      }
    return nullptr;
  }

  /// Keep `passes`, built for `pipeline`, if `context` keeps pass managers:
  /// the latest few.
  static void keepPipeline(mlir::MLIRContext *context,
                           std::vector<std::string> pipeline,
                           std::unique_ptr<mlir::PassManager> passes) {
    std::unique_ptr<mlir::PassManager> dropped; // destroyed unlocked
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found == contexts().end()) {
      dropped = std::move(passes);
      return;
    }
    auto &kept = found->second->pipelines;
    if (kept.size() == kMaxKept) {
      dropped = std::move(kept.front().second);
      kept.erase(kept.begin());
    }
    kept.emplace_back(std::move(pipeline), std::move(passes));
  }

  /// The AttrNames of `context`: those it keeps, or else interned in `own`.
  static const AttrNames &names(mlir::MLIRContext *context,
                                std::optional<AttrNames> &own) {
#if !PULSE_BINDINGS_COUPLED
    // The second compilation keeps no store: it interns the names in `own`.
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &kept = found->second->attrNames;
        if (!kept)
          kept = std::make_unique<AttrNames>(context);
        return *kept;
      }
    }
#endif
    return own.emplace(context);
  }

  /// `text` parsed as an attribute of `context`: one of the latest texts
  /// parsed in it, when it keeps them, is not parsed again. An attribute is
  /// immutable, so the same text is the same attribute for the life of the
  /// context.
  static mlir::Attribute parsed(mlir::MLIRContext *context,
                                const std::string &text) {
    {
      std::lock_guard<std::mutex> guard(lock());
      auto found = contexts().find(context);
      if (found != contexts().end()) {
        auto &texts = found->second->texts;
        if (auto it = texts.find(text); it != texts.end())
          return it->second;
      }
    }
    mlir::Attribute attr = mlir::parseAttribute(text, context);
    if (!attr)
      return attr;
    std::lock_guard<std::mutex> guard(lock());
    auto found = contexts().find(context);
    if (found != contexts().end()) {
      auto &texts = found->second->texts;
      if (texts.size() >= kMaxTexts)
        texts.clear();
      texts.emplace(text, attr);
    }
    return attr;
  }

  /// The lock is held across fork, so that a child inherits it unlocked.
  /// The child runs every context's passes on a pool of its own, of the
  /// same kind: the parent's threads are not in it.
  static void handleForks() {
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] {
                     CompileThreads::forgetInChild();
                     for (auto &entry : contexts()) {
                       entry.first->disableMultithreading();
                       CompileThreads::share(*entry.first, entry.second->pool);
                     }
                     lock().unlock();
                   });
  }

private:
  static constexpr size_t kMaxKept = 4;
  mlir::MLIRContext *context;
  CompileThreads::Pool pool;
  std::vector<std::pair<Options, std::unique_ptr<mlir::PassManager>>> kept;
  std::vector<
      std::pair<std::vector<std::string>, std::unique_ptr<mlir::PassManager>>>
      pipelines;
  std::unique_ptr<AttrNames> attrNames;
  static constexpr size_t kMaxTexts = 64;
  std::unordered_map<std::string, mlir::Attribute> texts;
  // Frozen pattern sets by key (canonicalPatternsFor, foldBinding).
  static constexpr size_t kMaxPatternSets = 64;
  std::unordered_map<std::string,
                     std::shared_ptr<const mlir::FrozenRewritePatternSet>>
      patternSets;

  // Never destroyed, as the shared pool's last context is not.
  static std::mutex &lock() {
    static auto *mutex = new std::mutex();
    return *mutex;
  }
  static llvm::DenseMap<mlir::MLIRContext *, ContextStore *> &contexts() {
    static auto *all =
        new llvm::DenseMap<mlir::MLIRContext *, ContextStore *>();
    return *all;
  }
};

// ---- The canonicalization patterns a binding's module can match ----
//
// Folding a binding's module (foldBinding) runs the canonicalizer's patterns
// on it. MLIR sorts every pattern of the set by benefit each time it applies
// them, so a module takes only the patterns rooted at an op it holds or can
// come to hold: its own op names, closed under the ops each kept pattern
// makes. A pattern declares those (RewritePattern::getGeneratedOps); the
// table below lists them for the patterns that declare none.

/// The ops a canonicalization pattern that declares none can make, by
/// "root|debug name" (an empty list: it makes none, only moving, inlining or
/// erasing ops). Read from the patterns' sources at the pinned MLIR
/// (llvmorg-22.1.8): RE-READ THIS TABLE WHEN THE TOOLCHAIN IS BUMPED. A
/// pattern that declares nothing and is not listed here makes every module
/// take the whole set; tests/test_canonical_patterns.py fails and names it.
const llvm::StringMap<llvm::SmallVector<llvm::StringRef, 4>> &
undeclaredMakes() {
  static const auto *table = [] {
    auto *t = new llvm::StringMap<llvm::SmallVector<llvm::StringRef, 4>>();
    auto add = [&](llvm::StringRef key,
                   std::initializer_list<llvm::StringRef> made) {
      (*t)[key] = llvm::SmallVector<llvm::StringRef, 4>(made);
    };
    add("arith.cmpf|CmpFIntToFPConst", {"arith.cmpi", "arith.constant"});
    add("arith.index_castui|{anonymous}::IndexCastUIOfIndexCastUI", {});
    add("arith.index_cast|{anonymous}::IndexCastOfIndexCast", {});
    add("arith.select|SelectToExtUI",
        {"arith.constant", "arith.extui", "arith.xori"});
    add("func.call_indirect|", {"func.call"});
    add("scf.execute_region|MultiBlockExecuteInliner", {"cf.br"});
    add("scf.execute_region|SingleBlockExecuteInliner", {});
    for (llvm::StringRef root : {"scf.execute_region", "scf.for", "scf.if",
                                 "scf.index_switch", "scf.while"})
      for (llvm::StringRef name :
           {"{anonymous}::MakeRegionBranchOpSuccessorInputsDead",
            "{anonymous}::RemoveDeadRegionBranchOpSuccessorInputs",
            "{anonymous}::RemoveDuplicateSuccessorInputUses"})
        add((root + "|" + name).str(), {});
    add("scf.forall|{anonymous}::FoldTensorCastOfOutputIntoForallOp",
        {"scf.forall", "tensor.cast"});
    add("scf.forall|{anonymous}::ForallOpControlOperandsFolder", {});
    add("scf.forall|{anonymous}::ForallOpIterArgsFolder", {});
    add("scf.forall|{anonymous}::ForallOpReplaceConstantInductionVar", {});
    add("scf.forall|{anonymous}::ForallOpSingleOrZeroIterationDimsFolder",
        {"scf.forall"});
    add("scf.for|{anonymous}::ForOpTensorCastFolder", {"tensor.cast"});
    add("scf.for|{anonymous}::SimplifyTrivialLoops", {});
    add("scf.if|{anonymous}::CombineIfs", {"scf.if", "scf.yield"});
    add("scf.if|{anonymous}::CombineNestedIfs",
        {"scf.if", "scf.yield", "arith.andi", "arith.select"});
    add("scf.if|{anonymous}::ConditionPropagation", {"arith.constant"});
    add("scf.if|{anonymous}::ConvertTrivialIfToSelect",
        {"scf.if", "scf.yield", "arith.select"});
    add("scf.if|{anonymous}::RemoveEmptyElseBranch", {});
    add("scf.if|{anonymous}::RemoveStaticCondition", {});
    add("scf.if|{anonymous}::ReplaceIfYieldWithConditionOrValue",
        {"arith.xori", "arith.constant"});
    add("scf.index_switch|FoldConstantCase", {});
    add("scf.parallel|{anonymous}::MergeNestedParallelLoops", {"scf.parallel"});
    add("scf.parallel|{anonymous}::ParallelOpSingleOrZeroIterationDimsFolder",
        {"scf.parallel"});
    add("scf.while|{anonymous}::WhileCmpCond", {"arith.constant"});
    add("scf.while|{anonymous}::WhileConditionTruth", {"arith.constant"});
    add("scf.while|{anonymous}::WhileMoveIfDown", {"scf.while"});
    add("scf.while|{anonymous}::WhileOpAlignBeforeArgs",
        {"scf.condition", "scf.while"});
    add("tensor.dim|{anonymous}::DimOfForallOp", {});
    return t;
  }();
  return *table;
}

/// "root|debug name" of `pattern`, "*" for a pattern rooted at any op. A
/// debug name is the pattern's type name as the compiler spells it: an
/// anonymous namespace is "{anonymous}" for GCC and "(anonymous namespace)"
/// for Clang, spelled the first way here.
std::string patternKey(const mlir::RewritePattern &pattern) {
  std::optional<mlir::OperationName> root = pattern.getRootKind();
  std::string name = pattern.getDebugName().str();
  for (size_t at;
       (at = name.find("(anonymous namespace)")) != std::string::npos;)
    name.replace(at, std::strlen("(anonymous namespace)"), "{anonymous}");
  return (root ? root->getStringRef().str() : std::string("*")) + "|" + name;
}

/// The canonicalization patterns of `context`'s loaded dialects and
/// registered ops, as the canonicalizer gathers them.
mlir::RewritePatternSet allCanonicalPatterns(mlir::MLIRContext *context) {
  mlir::RewritePatternSet set(context);
  for (mlir::Dialect *dialect : context->getLoadedDialects())
    dialect->getCanonicalizationPatterns(set);
  for (mlir::RegisteredOperationName op : context->getRegisteredOperations())
    op.getCanonicalizationPatterns(set, context);
  return set;
}

/// The patterns of `all` that declare no ops they make and are not in
/// undeclaredMakes(), by key.
std::vector<std::string> unlistedPatterns(mlir::RewritePatternSet &all) {
  std::vector<std::string> unlisted;
  for (const std::unique_ptr<mlir::RewritePattern> &pattern :
       all.getNativePatterns())
    if (pattern->getGeneratedOps().empty() &&
        !undeclaredMakes().count(patternKey(*pattern)))
      unlisted.push_back(patternKey(*pattern));
  return unlisted;
}

/// Of `all`, the patterns a module holding the ops `held` can match while it
/// is canonicalized: those rooted at any op, and those rooted at an op of
/// `held` closed under what each kept pattern makes. All of `all` if a
/// pattern on the way declares nothing and is not listed.
mlir::RewritePatternSet reachablePatterns(mlir::MLIRContext *context,
                                          mlir::RewritePatternSet all,
                                          const llvm::StringSet<> &held) {
#if MLIR_ENABLE_PDL_IN_PATTERNMATCH
  // Patterns in PDL are not sorted out here: all of them, then.
  if (all.getPDLPatterns().getModule())
    return all;
#endif
  llvm::StringSet<> roots = held;
  // What folding makes: the constants it materializes.
  roots.insert("arith.constant");
  roots.insert("ub.poison");
  auto &patterns = all.getNativePatterns();
  for (bool grew = true; grew;) {
    grew = false;
    for (const std::unique_ptr<mlir::RewritePattern> &pattern : patterns) {
      std::optional<mlir::OperationName> root = pattern->getRootKind();
      if (root && !roots.contains(root->getStringRef()))
        continue;
      llvm::ArrayRef<mlir::OperationName> declared = pattern->getGeneratedOps();
      if (!declared.empty()) {
        for (mlir::OperationName made : declared)
          grew |= roots.insert(made.getStringRef()).second;
        continue;
      }
      auto listed = undeclaredMakes().find(patternKey(*pattern));
      if (listed == undeclaredMakes().end())
        return all;
      for (llvm::StringRef made : listed->second)
        grew |= roots.insert(made).second;
    }
  }
  mlir::RewritePatternSet kept(context);
  for (std::unique_ptr<mlir::RewritePattern> &pattern : patterns) {
    std::optional<mlir::OperationName> root = pattern->getRootKind();
    if (!root || roots.contains(root->getStringRef()))
      kept.add(std::move(pattern));
  }
  return kept;
}

/// Whether CUDAQ_PULSE_FULL_CANONICAL=1 asks folding to take every
/// canonicalization pattern, as the canonicalizer does: the tests compare
/// what it makes with what the patterns a module can match make. Read once
/// per process.
bool fullCanonicalSet() {
  static const bool on = [] {
    const char *text = std::getenv("CUDAQ_PULSE_FULL_CANONICAL");
    return text && std::strcmp(text, "1") == 0;
  }();
  return on;
}

/// The canonicalization patterns `module` can match while it is folded,
/// frozen once per context for each set of op names.
std::shared_ptr<const mlir::FrozenRewritePatternSet>
canonicalPatternsFor(mlir::MLIRContext *context, mlir::ModuleOp module) {
  if (fullCanonicalSet())
    return ContextStore::frozen(
        context,
        "canonical:*:" + std::to_string(context->getLoadedDialects().size()),
        [&] { return allCanonicalPatterns(context); });
  std::set<std::string> names;
  module.walk([&](mlir::Operation *op) {
    names.insert(op->getName().getStringRef().str());
  });
  // Patterns of a dialect loaded since may be rooted at these ops too.
  std::string key =
      "canonical:" + std::to_string(context->getLoadedDialects().size()) + ":";
  llvm::StringSet<> held;
  for (const std::string &name : names) {
    key += name + ",";
    held.insert(name);
  }
  return ContextStore::frozen(context, key, [&] {
    return reachablePatterns(context, allCanonicalPatterns(context), held);
  });
}

/// A new context with `registry`'s dialects and its ContextStore, destroyed
/// before it, that runs its passes on CompileThreads' pool `pool`.
std::shared_ptr<mlir::MLIRContext>
makeContext(const mlir::DialectRegistry &registry,
            CompileThreads::Pool pool = CompileThreads::Pool::Compile) {
  struct Owner {
    Owner(const mlir::DialectRegistry &registry, CompileThreads::Pool pool)
        : context(registry, mlir::MLIRContext::Threading::DISABLED),
          store(&context, pool) {
      CompileThreads::share(context, pool);
    }
    mlir::MLIRContext context;
    ContextStore store;
  };
  auto owner = std::make_shared<Owner>(registry, pool);
  return std::shared_ptr<mlir::MLIRContext>(owner, &owner->context);
}

/// The pass registered as `name`, or null. The registry is filled once, on
/// first use from any thread.
const mlir::PassInfo *lookupPass(llvm::StringRef name) {
  static const bool registered = [] {
    pulse::registerPulsePasses();
    mlir::registerLoopInvariantCodeMotionPass();
    return true;
  }();
  (void)registered;
  return mlir::PassInfo::lookup(name);
}

/// The passes of `entry`, split at the commas outside option braces.
llvm::SmallVector<llvm::StringRef, 4> splitPipeline(llvm::StringRef entry) {
  llvm::SmallVector<llvm::StringRef, 4> passes;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < entry.size(); ++i) {
    if (entry[i] == '{')
      ++depth;
    else if (entry[i] == '}')
      --depth;
    else if (entry[i] == ',' && depth == 0) {
      passes.push_back(entry.slice(start, i).trim());
      start = i + 1;
    }
  }
  passes.push_back(entry.drop_front(start).trim());
  return passes;
}

inline double i2f(int64_t bits) {
  double d;
  std::memcpy(&d, &bits, sizeof(double));
  return d;
}

/// Whether a branch that yields a value of `type` can leave something known
/// only at run time: anything but a line, a tone or a link.
static bool yieldsValue(mlir::Type type) {
  return !mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::QuditType, classical::LinkType,
                    pulse::MoveLineType>(type);
}

/// The native frequency of a runtime qudit's line stands in the arguments
/// of `main` a controller program depends on as its qudit's qref argument
/// plus this: 0 for a drive line (the 0-1 frequency), the number of qref
/// arguments for a readout line (the readout frequency).
static int64_t nativeOffset(mlir::Operation *line) {
  if (!mlir::isa<pulse::GetReadoutLineOp>(line))
    return 0;
  auto function = line->getParentOfType<mlir::func::FuncOp>();
  return llvm::count_if(function.getArgumentTypes(), [](mlir::Type type) {
    return mlir::isa<pulse::QuditType>(type);
  });
}

/// The segments of a scheduled program, in program order. A variable wait or a
/// blocking wait ends the current segment of its timeline (the lines it holds
/// back) and opens the next one, which starts after it: segment k > 0 is
/// opened by the k-th such wait, and follows `after`, the segment its timeline
/// was in. Without timelines every segment follows the one before.
struct SegmentWalk {
  /// (kind, line or link, start, lowest, highest, after) per boundary: see
  /// PulseModule::segment_boundaries().
  using Boundary =
      std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t>;

  explicit SegmentWalk(mlir::ModuleOp module)
      : names(ContextStore::names(module.getContext(), ownNames)) {
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    });
  }

  std::optional<AttrNames> ownNames;
  const AttrNames &names;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  pulse::AllocationTracer trace;
  std::map<int64_t, int64_t> current;
  std::vector<Boundary> boundaries;
  /// Called where a boundary opens a segment, with its timeline and the
  /// segment's start (where the boundary ends at its lowest length): a walk
  /// that follows what each line has reached moves the timeline's lines on.
  std::function<void(int64_t, int64_t)> release;
  /// The line allocations of each timeline, found at the first boundary.
  std::map<int64_t, std::vector<mlir::Operation *>> heldLines;
  bool heldFound = false;

  /// The lines a boundary of `timeline` holds back.
  const std::vector<mlir::Operation *> &held(int64_t timeline) {
    if (!heldFound) {
      for (const auto &[allocation, index] : lineIndex)
        heldLines[classical::intAttr(allocation, names.timeline)].push_back(
            allocation);
      heldFound = true;
    }
    return heldLines[timeline];
  }
  /// The boundaries of the loop iterations a summarizing walk does not
  /// visit, which number the segments after them as if it did.
  int64_t skipped = 0;

  /// The segments opened so far.
  int64_t count() const {
    return static_cast<int64_t>(boundaries.size()) + skipped;
  }

  /// The segments opened and each timeline's segment at a point of the walk.
  struct Mark {
    int64_t opened = 0;
    std::map<int64_t, int64_t> current;
  };
  Mark mark() const { return {count(), current}; }

  /// Whether the iterations of a loop from each of `marks` to the next each
  /// open as many segments and move each timeline's segment as far: then, as
  /// iterations that play alike visit the same boundaries, every later one
  /// does too, and an event of copy j is in its first copy's segment moved j
  /// times as far.
  static bool steady(llvm::ArrayRef<Mark> marks) {
    auto at = [](const Mark &mark, int64_t timeline) {
      auto found = mark.current.find(timeline);
      return found == mark.current.end() ? int64_t{0} : found->second;
    };
    for (size_t k = 2; k < marks.size(); ++k) {
      const Mark &a = marks[k - 2], &b = marks[k - 1], &c = marks[k];
      if (c.opened - b.opened != b.opened - a.opened)
        return false;
      for (const Mark *mark : {&a, &b, &c})
        for (const auto &[timeline, segment] : mark->current)
          if (at(c, timeline) - at(b, timeline) !=
              at(b, timeline) - at(a, timeline))
            return false;
    }
    return true;
  }

  /// Count `times` more iterations of a loop as visited, each opening the
  /// segments and moving each timeline's segment as much as the iteration
  /// walked since `from` did; false past 2**63 segments.
  bool skip(int64_t times, const Mark &from) {
    std::optional<int64_t> more = checkedMul(times, count() - from.opened);
    if (!more || !checkedAdd(skipped, *more))
      return false;
    for (auto &[timeline, segment] : current) {
      auto found = from.current.find(timeline);
      int64_t was = found == from.current.end() ? 0 : found->second;
      std::optional<int64_t> moved = checkedMul(times, segment - was);
      if (!moved || !checkedAdd(segment, *moved))
        return false;
      segment += *moved;
    }
    skips.push_back({static_cast<int64_t>(boundaries.size()), count() + 1,
                     count() - from.opened, times});
    skipped += *more;
    return true;
  }

  /// Of each loop skip() counted iterations of: how many boundaries were
  /// visited before them, the first segment they open, how many each
  /// opens, and how many they are.
  std::vector<std::array<int64_t, 4>> skips;

  int64_t timelineOf(mlir::Operation *op) {
    if (AttrNames::has(op, names.timeline))
      return classical::intAttr(op, names.timeline);
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::MoveLineType>(operand.getType())) {
        mlir::Operation *allocation = trace(operand);
        return allocation ? classical::intAttr(allocation, names.timeline) : 0;
      }
    return 0;
  }

  /// The segment `op` runs in, in iteration `iteration`; a boundary opens the
  /// next. A variable wait runs in the segment it ends, a blocking wait's
  /// answer is taken in the one it opens.
  int64_t visit(mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
    int64_t timeline = timelineOf(op);
    int64_t &segment = current[timeline];
    if (!AttrNames::has(op, names.variable) &&
        !AttrNames::has(op, names.blocking))
      return segment;
    auto start = pulse::scheduledStart(op, iteration);
    if (!start)
      return segment;
    int64_t after = segment;
    if (mlir::isa<pulse::WaitOp>(op)) {
      mlir::Operation *allocation = trace(op->getOperand(0));
      boundaries.emplace_back(
          "wait", allocation ? lineIndex.lookup(allocation) : -1, *start,
          classical::intAttr(op, names.minCycles),
          classical::intAttr(op, names.maxCycles, -1), after);
    } else {
      boundaries.emplace_back("answer", classical::intAttr(op, names.device),
                              *start, 0, -1, after);
    }
    segment = count();
    if (release)
      release(timeline, *start + std::get<3>(boundaries.back()));
    return mlir::isa<pulse::WaitOp>(op) ? after : segment;
  }

  /// Visit every op of `block` once per loop iteration, both arms of each
  /// branch, as the event listings do; `fn(op, segment)` for each timed op,
  /// call and sync.
  template <typename Fn>
  void run(mlir::Block &block, Fn &&fn) {
    for (mlir::Operation &op : block) {
      if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                         pulse::WaitOp, pulse::SyncOp, classical::SubmitOp,
                         classical::WaitOp>(op)) {
        fn(&op, visit(&op, iteration));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        iteration.push_back(0);
        for (int64_t k = 0; k < trips; ++k) {
          iteration.back() = k;
          run(*loop.getBody(), fn);
        }
        iteration.pop_back();
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            run(nested, fn);
      }
    }
  }

  llvm::SmallVector<int64_t, 2> iteration;
};

#include "ControllerExpressions.h"

/// The kernel's numbers of the readouts and acquisitions `value` is computed
/// from (`numbers`, pulse::measurementNumbers of the module), sorted, and
/// the acquisitions among them appended to `acquisitions`: what a branch on
/// `value` reads, in a program that holds a probe (ScheduledKernel.detail()
/// names a window a branch tests by them).
[[gnu::cold, gnu::noinline]] std::vector<int64_t>
measurementsRead(mlir::Value value,
                 const llvm::DenseMap<mlir::Operation *, int64_t> &numbers,
                 llvm::SmallVectorImpl<mlir::Operation *> *acquisitions) {
  std::vector<int64_t> read;
  llvm::SmallVector<mlir::Value> work{value};
  llvm::DenseSet<mlir::Value> seen;
  while (!work.empty()) {
    mlir::Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    mlir::Operation *def = v.getDefiningOp();
    if (!def || mlir::isa<classical::SubmitOp, classical::WaitOp>(def))
      continue;
    if (pulse::isOneOf<pulse::ReadoutOp, pulse::AcquireOp>(def)) {
      auto found = numbers.find(def);
      if (found != numbers.end())
        read.push_back(found->second);
      if (acquisitions && pulse::isOneOf<pulse::AcquireOp>(def))
        acquisitions->push_back(def);
      continue;
    }
    if (def->getNumRegions() == 0)
      work.append(def->getOperands().begin(), def->getOperands().end());
  }
  llvm::sort(read);
  read.erase(std::unique(read.begin(), read.end()), read.end());
  return read;
}

/// The kernel's numbers of a module's readouts and acquisitions, made once.
inline const llvm::DenseMap<mlir::Operation *, int64_t> &
numbersOf(std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> &made,
          mlir::Value inside) {
  if (!made) {
    mlir::Operation *scope = inside.getParentRegion()->getParentOp();
    while (scope->getParentOp())
      scope = scope->getParentOp();
    made = pulse::measurementNumbers(scope);
  }
  return *made;
}

/// Refuse a waveform op's number `value` that is infinite: what a division
/// by a value bound to 0 gives (`w / x` with x 0), whose samples are not
/// numbers. ScheduledKernel's walks (the export, detail(), the controller
/// checks) raise it as an InvalidValueError.
[[noreturn, gnu::cold, gnu::noinline]] void
refuseInfiniteWaveform(mlir::Operation *op, double value) {
  throw std::invalid_argument(
      "a waveform's " + op->getName().stripDialect().str() + " is " +
      (value > 0 ? "inf" : "-inf") +
      ", so its samples are not finite: a value of the program makes it so "
      "(a division by a value bound to 0?); give values that keep every "
      "waveform finite");
}

/// The walk behind PulseModule::controller_events(), a check's walk of a
/// module that computes nothing at run time (its events are those of
/// ControllerWalk::Walk::Every): every timed op, sync and classical call once
/// per loop iteration, both arms of every branch, with the frame of its tone
/// and the branches it lies in; with `summarize`, a long rolled loop whose
/// iterations repeat walked three times. What it computes at run time is
/// in the export's vocabulary (ControllerExpressions).
struct ControllerEventWalk : ControllerExpressions {
  using WaveformNode =
      std::tuple<std::string, std::vector<double>, std::vector<int64_t>>;
  using Condition = std::tuple<int64_t, int64_t, std::vector<int64_t>,
                               std::vector<int64_t>, std::string>;
  using Event =
      std::tuple<std::string, int64_t, int64_t, std::optional<int64_t>,
                 std::optional<int64_t>, std::vector<int64_t>,
                 std::vector<WaveformNode>, double, double,
                 std::vector<Condition>, std::vector<int64_t>,
                 std::vector<int64_t>, std::string, std::string, double>;

  /// A tone's state as the simulator tracks it (pulse::ToneState): its
  /// `phase` in turns (Turns.h) at cycle `cycles`, the end of its latest
  /// drive or the place of a later change; a tone detuned from the
  /// frequency its phase is counted from gains phase from there on. The
  /// export walk (ControllerWalk) counts in the same turns on the same grid,
  /// so both list the same phases.
  struct Frame {
    double frequencyHz = 0.0;
    double frameFrequencyHz = 0.0;
    pulse::Turns phase;
    int64_t cycles = 0;
  };
  /// The module, and the arithmetic of its phases (turnGridOf), made when
  /// a phase is first changed or read: a walk that meets none never makes
  /// it.
  mlir::Operation *module;
  mutable std::unique_ptr<pulse::TurnGrid> made;
  const pulse::TurnGrid &turns() const {
    if (!made) [[unlikely]]
      made = std::make_unique<pulse::TurnGrid>(turnGridOf(module));
    return *made;
  }
  /// The phase of `tone` at cycle `at`. A tone at the frequency its phase
  /// is counted from holds its phase: that read is made in place, and only
  /// a detuned tone calls out.
  LLVM_ATTRIBUTE_ALWAYS_INLINE pulse::Turns phaseAt(const Frame &tone,
                                                    int64_t at) const {
    if (tone.frequencyHz == tone.frameFrequencyHz) [[likely]]
      return tone.phase;
    return detunedAt(tone, at);
  }
  LLVM_ATTRIBUTE_NOINLINE pulse::Turns detunedAt(const Frame &tone,
                                                 int64_t at) const {
    if (!tone.phase.known() || std::isnan(tone.frequencyHz) ||
        std::isnan(tone.frameFrequencyHz))
      return pulse::Turns::unknown();
    return turns().after(
        tone.phase, turns().perCycle(tone.frequencyHz, tone.frameFrequencyHz),
        at - tone.cycles);
  }
  /// The phase of `tone` at cycle `at` with a drive's own `offset`, in
  /// radians in (-pi, pi], rounded once. A tone nothing has changed, driven
  /// without a phase of its own, is at 0 without a call.
  LLVM_ATTRIBUTE_ALWAYS_INLINE double radiansAt(const Frame &tone, int64_t at,
                                                double offset) const {
    if (offset == 0.0 && tone.phase.zero() &&
        tone.frequencyHz == tone.frameFrequencyHz) [[likely]]
      return 0.0;
    return changedRadians(tone, at, offset);
  }
  LLVM_ATTRIBUTE_NOINLINE double changedRadians(const Frame &tone, int64_t at,
                                                double offset) const {
    pulse::Turns phase = phaseAt(tone, at);
    if (offset != 0.0)
      phase = turns().plus(phase, turns().value(offset));
    if (phase.zero()) [[likely]]
      return 0.0;
    return turns().radians(phase);
  }
  /// radiansAt's phase in turns, not rounded.
  LLVM_ATTRIBUTE_NOINLINE pulse::Turns turnsAt(const Frame &tone, int64_t at,
                                               double offset) const {
    pulse::Turns phase = phaseAt(tone, at);
    return offset != 0.0 ? turns().plus(phase, turns().value(offset)) : phase;
  }
  /// The phase of the carrier a drive of `tone` from `start` for `duration`
  /// cycles plays, at its start and where it ends, onto `exact`: the tone's
  /// phase (turnsAt, endOf) plus the turns of the frequency it is counted
  /// from since the start of the shot, so that two tones at one frequency
  /// compare. Unknown where either is.
  LLVM_ATTRIBUTE_NOINLINE void lineTurns(const Frame &tone, int64_t start,
                                         std::optional<int64_t> duration,
                                         double offset) {
    pulse::Turns at = turnsAt(tone, start, offset);
    if (!duration || std::isnan(tone.frameFrequencyHz) || !at.known()) {
      exact.emplace_back(result.size(), pulse::Turns::unknown(),
                         pulse::Turns::unknown());
      return;
    }
    pulse::Turns end = endOf(tone, at, *duration);
    // Kept apart from the grid's own last rate, which a detuned tone reads.
    if (tone.frameFrequencyHz != carrierHz) {
      carrierHz = tone.frameFrequencyHz;
      carrierRate = turns().perCycle(carrierHz, 0.0);
    }
    exact.emplace_back(result.size(), turns().after(at, carrierRate, start),
                       turns().after(end, carrierRate, start + *duration));
  }
  /// The frequency lineTurns last counted a carrier at, and its turns per
  /// cycle.
  double carrierHz = std::numeric_limits<double>::quiet_NaN();
  pulse::Turns::Wide carrierRate = 0;
  /// A drive's phase `at` its start moved on by its `duration`: where it
  /// ends, on its tone's own frame (a detuned tone gains phase at its
  /// detuning from the frequency its phase is counted from).
  pulse::Turns endOf(const Frame &tone, const pulse::Turns &at,
                     int64_t duration) const {
    if (tone.frequencyHz == tone.frameFrequencyHz)
      return at;
    if (!at.known() || std::isnan(tone.frequencyHz) ||
        std::isnan(tone.frameFrequencyHz))
      return pulse::Turns::unknown();
    return turns().after(
        at, turns().perCycle(tone.frequencyHz, tone.frameFrequencyHz),
        duration);
  }
  /// The tone at a change at `start` cycles, if that is later: it runs at
  /// its old frequency until then.
  void advanceTo(Frame &tone, std::optional<int64_t> start) const {
    if (start && *start > tone.cycles) {
      tone.phase = phaseAt(tone, *start);
      tone.cycles = *start;
    }
  }
  /// Whether two arms leave a tone the same: without a detuning, the time
  /// of the last drive does not matter.
  static bool sameTone(const Frame &a, const Frame &b) {
    return same(a.frequencyHz, b.frequencyHz) &&
           same(a.frameFrequencyHz, b.frameFrequencyHz) && a.phase == b.phase &&
           (a.cycles == b.cycles || a.frequencyHz == a.frameFrequencyHz);
  }

  ControllerEventWalk(mlir::MLIRContext *context, mlir::Operation *module,
                      bool track = false)
      : module(module), names(ContextStore::names(context, ownNames)),
        track(track) {}

  std::optional<AttrNames> ownNames;
  const AttrNames &names;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  std::vector<Event> result;
  /// The probe of each probe event, by the event's index: what its
  /// acquisitions (ScheduledKernel.detail) are read from.
  llvm::DenseMap<int64_t, mlir::Operation *> probes;
  /// With `exactPhases`, each drive's carrier phase in turns at its start
  /// and where it ends (lineTurns): (its event, the two), for a check that
  /// compares the phases of drives that touch and reads a kept loop's later
  /// rounds from the rounds it lists (PulseModule::controller_events).
  bool exactPhases = false;
  std::vector<std::tuple<size_t, pulse::Turns, pulse::Turns>> exact;

  /// With `track`, the arguments of `main` each event's tone frequency,
  /// frame phase and waveform depend on, parallel to `result`. A qref
  /// argument stands for its qudit's native frequency (see nativeOffset).
  bool track;
  using Dependencies = std::array<std::vector<int64_t>, 3>;
  std::vector<Dependencies> dependencies;
  /// With `track`, parallel to `result`: the qref argument (see
  /// nativeOffset) whose native frequency an event's tone plays (its line was
  /// never retuned), or -1.
  std::vector<int64_t> natives;
  /// What a tone's frequency, the frequency of its frame (where it
  /// started) and its phase depend on.
  struct FrameDependencies {
    std::vector<int64_t> frequency, frame, phase;
    bool retuned = false;
  };
  std::map<mlir::Operation *, FrameDependencies> frameDependencies;

  /// The arguments of `main` *value* is computed from.
  static void argumentsOf(mlir::Value value, std::vector<int64_t> &out) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(v)) {
        mlir::Block *owner = argument.getOwner();
        if (owner->isEntryBlock() &&
            mlir::isa_and_nonnull<mlir::func::FuncOp>(owner->getParentOp()))
          out.push_back(argument.getArgNumber());
        continue;
      }
      mlir::Operation *def = v.getDefiningOp();
      if (def && def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
    }
  }

  static void merge(std::vector<int64_t> &into,
                    const std::vector<int64_t> &from) {
    into.insert(into.end(), from.begin(), from.end());
    std::sort(into.begin(), into.end());
    into.erase(std::unique(into.begin(), into.end()), into.end());
  }

  FrameDependencies &frameDependenciesOf(mlir::Value tone) {
    mlir::Operation *root = toneRoots(tone);
    auto [it, inserted] = frameDependencies.try_emplace(root);
    if (inserted && root) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root) &&
          !root->hasAttr("frequency_hz")) {
        argumentsOf(root->getOperand(0), it->second.frequency);
        for (int64_t &argument : it->second.frequency)
          argument += nativeOffset(root);
      } else if (root->getName().getStringRef() == "pulse.tone" &&
                 root->getNumOperands() == 2) {
        argumentsOf(root->getOperand(0), it->second.frequency);
        argumentsOf(root->getOperand(1), it->second.phase);
      }
      merge(it->second.frequency, {});
      merge(it->second.phase, {});
      it->second.frame = it->second.frequency;
    }
    return it->second;
  }

#if PULSE_BINDINGS_COUPLED
  // A program that holds a coupling line, walked for the check of its
  // controller's limits (PulseModule::coupled_controller_events): its
  // coupling lines are traced as lines too.
  LineTracer trace;
#else
  pulse::AllocationTracer trace;
#endif
  pulse::ToneRoots toneRoots;
  llvm::SmallVector<int64_t, 2> iteration;
  std::vector<Condition> branches;
  int64_t nextBranch = 0;
  /// Whether the program holds a pulse.probe (PulseModule::holds_probes,
  /// which the caller sets): only then are the measurements each branch
  /// reads noted (measurementsOfBranch), every branch's.
  bool holdsProbe = false;
  /// The kernel's numbers of the measurements each branch's condition
  /// reads, by branch, in a program that holds a probe; empty otherwise.
  llvm::DenseMap<int64_t, std::vector<int64_t>> measurementsOfBranch;
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> kernelNumbers;
  llvm::DenseMap<mlir::Operation *, Frame> frames;
  // The time each line has reached (the end of its latest event), or none
  // when an event on it is not scheduled.
  llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> reached;
  // While the arms of scf.ifs are walked (ifDepth of them): each change to
  // frames and reached, with what it replaced, oldest first. A branch undoes
  // the changes of its then arm before its else arm, and merges after it
  // what either arm changed, instead of copying every tone's frame and every
  // line's reach at each branch.
  struct FrameUndo {
    mlir::Operation *root;
    bool had;
    Frame old;
  };
  struct ReachedUndo {
    mlir::Operation *allocation;
    bool had;
    std::optional<int64_t> old;
  };
  llvm::SmallVector<FrameUndo, 16> frameUndo;
  llvm::SmallVector<ReachedUndo, 16> reachedUndo;
  int ifDepth = 0;
  /// What an arm left of what it changed (or, of what only the other arm
  /// changed, what it had before), each root and allocation once, as notes
  /// whose `had` and `old` say whether it left one and what. An arm changes
  /// few as a rule, so these are lists, and small sets find a root or an
  /// allocation in them by a linear search until they hold many.
  struct ArmLeft {
    llvm::SmallVector<FrameUndo, 4> frames;
    llvm::SmallVector<ReachedUndo, 4> reached;
    llvm::SmallPtrSet<mlir::Operation *, 8> roots, allocations;
  };

  static Frame initialFrame(mlir::Operation *root) {
    if (!root)
      return {};
    if (auto frequency = root->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
      return {
          frequency.getValueAsDouble(), frequency.getValueAsDouble(), {}, 0};
    // A runtime qudit's line: its frequency is the carrier's.
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root))
      return {kUnknown, kUnknown, {}, 0};
    if (root->getName().getStringRef() == "pulse.tone" &&
        root->getNumOperands() == 2) {
      double frequency = numberOf(root->getOperand(0));
      return {frequency, frequency,
              pulse::Turns::ofRadians(numberOf(root->getOperand(1))), 0};
    }
    return {};
  }

  /// The frame of `tone`'s root, from its initial frame. A caller that
  /// changes it passes `change`, for an scf.if arm to undo.
  Frame &frameOf(mlir::Value tone, bool change = false) {
    mlir::Operation *root = toneRoots(tone);
    auto [it, inserted] = frames.try_emplace(root);
    if (inserted) {
      it->second = initialFrame(root);
      if (ifDepth > 0)
        frameUndo.push_back({root, false, {}});
    } else if (change && ifDepth > 0) {
      frameUndo.push_back({root, true, it->second});
    }
    return it->second;
  }

  /// Sets the frame of `root`, noting what it was within an scf.if arm.
  void setFrame(mlir::Operation *root, const Frame &frame) {
    auto [it, inserted] = frames.try_emplace(root, frame);
    if (ifDepth > 0)
      frameUndo.push_back({root, !inserted, inserted ? Frame() : it->second});
    if (!inserted)
      it->second = frame;
  }

  /// Sets the time `allocation`'s line has reached, noting what it was
  /// within an scf.if arm.
  void setReached(mlir::Operation *allocation, std::optional<int64_t> time) {
    auto [it, inserted] = reached.try_emplace(allocation, time);
    reachedTo(it, inserted, time);
  }

  /// Where the walk meets the opener of a segment, the lines it holds back
  /// have reached the segment's start: an answer waited for holds them
  /// through its link, which no operation on them shows. A sync after it,
  /// which is listed where its lines have reached, is then listed no
  /// earlier than its segment starts.
  void followSegments() {
    segmentWalk->release = [this](int64_t timeline, int64_t from) {
      for (mlir::Operation *allocation : segmentWalk->held(timeline)) {
        mlir::Operation *line = trace(allocation->getResult(0));
        auto found = reached.find(line);
        if (found != reached.end() &&
            (!found->second || *found->second >= from))
          continue;
        setReached(line, from);
      }
    };
  }

  /// Sets the time the line at `it` has reached, which `inserted` says was
  /// added just now, noting what it was within an scf.if arm.
  void reachedTo(
      llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>::iterator it,
      bool inserted, std::optional<int64_t> time) {
    if (!inserted && it->second == time)
      return;
    if (ifDepth > 0)
      reachedUndo.push_back(
          {it->first, !inserted, inserted ? std::nullopt : it->second});
    it->second = time;
  }

  /// Undoes the changes to frames and reached since the marks, newest
  /// first, and returns what they had come to.
  ArmLeft undoArm(size_t frameMark, size_t reachedMark) {
    ArmLeft left;
    while (frameUndo.size() > frameMark) {
      FrameUndo undo = frameUndo.pop_back_val();
      auto found = frames.find(undo.root);
      bool has = found != frames.end();
      if (left.roots.insert(undo.root).second)
        left.frames.push_back({undo.root, has, has ? found->second : Frame()});
      if (!undo.had) {
        if (has)
          frames.erase(found);
      } else if (has) {
        found->second = undo.old;
      } else {
        frames.try_emplace(undo.root, undo.old);
      }
    }
    while (reachedUndo.size() > reachedMark) {
      ReachedUndo undo = reachedUndo.pop_back_val();
      auto found = reached.find(undo.allocation);
      bool has = found != reached.end();
      if (left.allocations.insert(undo.allocation).second)
        left.reached.push_back(
            {undo.allocation, has, has ? found->second : std::nullopt});
      if (!undo.had) {
        if (has)
          reached.erase(found);
      } else if (has) {
        found->second = undo.old;
      } else {
        reached.try_emplace(undo.allocation, undo.old);
      }
    }
    return left;
  }

  /// After both arms of an scf.if: a frame both leave alike stays, and one
  /// they leave apart is unknown from here on, a frame an arm has none of
  /// being its initial frame; a line has reached the later of the two
  /// times, or none if either arm leaves it none. Only what either arm
  /// changed can differ: `then` is what the then arm left of its changes,
  /// and the else arm's changes are noted from the marks on.
  void mergeArms(const ArmLeft &then, size_t frameMark, size_t reachedMark) {
    // Where the then arm changed nothing, it left what the else arm's
    // oldest note of a change has from before the branch.
    ArmLeft before;
    for (size_t i = frameMark; i < frameUndo.size(); ++i)
      if (!then.roots.contains(frameUndo[i].root) &&
          before.roots.insert(frameUndo[i].root).second)
        before.frames.push_back(frameUndo[i]);
    for (size_t i = reachedMark; i < reachedUndo.size(); ++i)
      if (!then.allocations.contains(reachedUndo[i].allocation) &&
          before.allocations.insert(reachedUndo[i].allocation).second)
        before.reached.push_back(reachedUndo[i]);
    if (ifDepth == 0) {
      frameUndo.resize(frameMark);
      reachedUndo.resize(reachedMark);
    }
    auto mergeFrame = [&](const FrameUndo &theirs) {
      auto found = frames.find(theirs.root);
      bool has = found != frames.end();
      if (!has && !theirs.had)
        return;
      Frame ours = has ? found->second : initialFrame(theirs.root);
      Frame other = theirs.had ? theirs.old : initialFrame(theirs.root);
      if (!sameTone(other, ours))
        ours = {kUnknown, kUnknown, pulse::Turns::unknown(), ours.cycles};
      else
        ours.cycles = std::max(ours.cycles, other.cycles);
      if (!has)
        return setFrame(theirs.root, ours);
      if (ifDepth > 0)
        frameUndo.push_back({theirs.root, true, found->second});
      found->second = ours;
    };
    for (const FrameUndo &left : then.frames)
      mergeFrame(left);
    for (const FrameUndo &was : before.frames)
      mergeFrame(was);
    auto mergeReached = [&](const ReachedUndo &theirs) {
      if (!theirs.had)
        return;
      auto [it, inserted] = reached.try_emplace(theirs.allocation, theirs.old);
      if (inserted)
        return reachedTo(it, true, theirs.old);
      std::optional<int64_t> ours = it->second;
      reachedTo(it, false,
                ours && theirs.old
                    ? std::optional<int64_t>(std::max(*ours, *theirs.old))
                    : std::nullopt);
    };
    for (const ReachedUndo &left : then.reached)
      mergeReached(left);
    for (const ReachedUndo &was : before.reached)
      mergeReached(was);
  }

  /// Whether `value` depends on a readout or an answer.
  static bool fromRunTime(mlir::Value value) {
    mlir::Operation *first = value.getDefiningOp();
    if (!first || first->hasTrait<mlir::OpTrait::ConstantLike>())
      return false;
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp, classical::WaitOp,
                    mlir::scf::IfOp>(def))
        return true;
      work.append(def->getOperands().begin(), def->getOperands().end());
    }
    return false;
  }

  /// Whether a measurement reaches anything but branch conditions and
  /// submissions; true past a few ops, which only costs a slower walk.
  static bool measurementIsUsed(mlir::Value value, int depth = 0) {
    for (mlir::Operation *user : value.getUsers()) {
      if (mlir::isa<mlir::scf::IfOp, classical::SubmitOp>(user))
        continue;
      if (depth == 4 ||
          (!mlir::isa<pulse::IsSetOp, pulse::OutcomeOp>(user) &&
           !mlir::isa<mlir::arith::ArithDialect>(user->getDialect())))
        return true;
      for (mlir::Value next : user->getResults())
        if (measurementIsUsed(next, depth + 1))
          return true;
    }
    return false;
  }

  /// The tones whose frame a controller tracks at run time: those with a
  /// frame change computed from a readout or an answer, or made in a branch.
  llvm::DenseSet<mlir::Operation *> tracked;
  /// Whether to track them. A check reads none of their frame changes, and
  /// listing them can take memory cubic in the program's length: a change
  /// that a drive in one arm takes stays pending on the other arm's path,
  /// gaining a condition at every later branch.
  bool trackFrames = true;
  /// Whether any event can have something known only at run time: a tracked
  /// tone, a classical call, or a measurement used other than as a branch
  /// condition.
  bool detail = false;

  void scan(mlir::Operation *op) {
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
      if (trackFrames && (fromRunTime(op->getOperand(1)) ||
                          op->getParentOfType<mlir::scf::IfOp>())) {
        tracked.insert(toneRoots(op->getOperand(0)));
        detail = true;
      }
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      // A virtual Z folded into a drive in an arm is a frame change there.
      if (trackFrames)
        branch->walk([&](pulse::DriveOp drive) {
          if (drive->hasAttr("frame_phase_offset")) {
            tracked.insert(toneRoots(drive->getOperand(2)));
            detail = true;
          }
        });
    } else if (mlir::isa<classical::SubmitOp>(op)) {
      detail = true;
    } else if (mlir::isa<pulse::ReadoutOp>(op) && !detail) {
      detail = measurementIsUsed(op->getResult(2));
    } else if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(op);
               acquire && !detail) {
      detail = measurementIsUsed(acquire.getResult());
    }
  }

  // Each tracked tone's id, in the order tones are first played, and the
  // frame changes on it since its latest drive or readout.
  struct FrameUpdate {
    uint64_t seq;
    llvm::StringRef op;
    int32_t value; // an expression
    std::vector<Condition> conditions;
  };
  llvm::DenseMap<mlir::Operation *, int64_t> toneIds;
  std::map<mlir::Operation *, std::vector<FrameUpdate>> pending;
  uint64_t nextUpdate = 0;

  /// What an event has that is known only at run time: on a tracked tone
  /// (`tone` at least 0), the frame changes since its latest drive or readout
  /// and its own phase offset; the waveform operands computed from a readout
  /// or an answer, as (node, operand index, expression); a variable wait's
  /// length (at least 0) and bounds; a submission's operands.
  struct Known {
    int64_t event = 0;
    int64_t tone = -1;
    std::vector<FrameUpdate> updates;
    std::optional<double> offset;
    std::vector<std::tuple<int64_t, int64_t, int32_t>> waveform;
    int32_t length = -1;
    std::optional<int64_t> minCycles, maxCycles;
    std::optional<std::vector<int32_t>> operands;
  };
  /// In event order, only for the events that have any.
  std::vector<Known> known;

  /// A frame change's value: its number, else its expression.
  int32_t frameValue(mlir::Value value) {
    double constant = numberOf(value);
    return std::isnan(constant) ? expression(value)
                                : add(Expression::Number, constant);
  }

  void frameUpdate(mlir::Operation *root, llvm::StringRef op, int32_t value) {
    pending[root].push_back({nextUpdate++, op, value, branches});
  }

  // The run-time work of the walk stays out of line, so that the per-op
  // path of a walk without tracked tones or detail is unchanged.

  /// A frame change `op` (named `name`), on a tone that may be tracked.
  LLVM_ATTRIBUTE_NOINLINE void frameChange(mlir::Operation *op,
                                           llvm::StringRef name) {
    if (mlir::Operation *root = toneRoots(op->getOperand(0));
        tracked.contains(root))
      frameUpdate(root, name, frameValue(op->getOperand(1)));
  }

  // The frame changes pending before each open branch, and after its then
  // arm.
  std::vector<std::pair<decltype(pending), decltype(pending)>> pendingArms;

  LLVM_ATTRIBUTE_NOINLINE void enterBranch() {
    pendingArms.emplace_back(pending, decltype(pending){});
  }

  LLVM_ATTRIBUTE_NOINLINE void enterElse() {
    auto &[before, then] = pendingArms.back();
    then = std::move(pending);
    pending = before;
  }

  LLVM_ATTRIBUTE_NOINLINE void leaveBranch(const Condition &arms) {
    auto [before, then] = std::move(pendingArms.back());
    pendingArms.pop_back();
    mergePending(before, then, arms);
  }

  /// The frame changes pending after a branch: those of both arms, by
  /// program order. One pending before the branch that a drive or readout
  /// in one arm took is pending only on the other arm's path.
  void
  mergePending(std::map<mlir::Operation *, std::vector<FrameUpdate>> &before,
               std::map<mlir::Operation *, std::vector<FrameUpdate>> &then,
               const Condition &branch) {
    std::set<mlir::Operation *> roots;
    for (auto *side : {&before, &then, &pending})
      for (auto &entry : *side)
        roots.insert(entry.first);
    auto seqs = [](std::map<mlir::Operation *, std::vector<FrameUpdate>> &side,
                   mlir::Operation *root) {
      std::set<uint64_t> out;
      auto found = side.find(root);
      if (found != side.end())
        for (auto &update : found->second)
          out.insert(update.seq);
      return out;
    };
    for (mlir::Operation *root : roots) {
      std::set<uint64_t> old = seqs(before, root), inThen = seqs(then, root),
                         inElse = seqs(pending, root);
      std::map<uint64_t, FrameUpdate> merged;
      auto take =
          [&](std::map<mlir::Operation *, std::vector<FrameUpdate>> &side,
              bool arm, const std::set<uint64_t> &other) {
            auto found = side.find(root);
            if (found == side.end())
              return;
            for (auto &update : found->second) {
              if (merged.count(update.seq))
                continue;
              if (old.count(update.seq) && !other.count(update.seq)) {
                update.conditions.push_back(branch);
                std::get<1>(update.conditions.back()) = arm;
              }
              merged.emplace(update.seq, std::move(update));
            }
          };
      take(then, true, inElse);
      take(pending, false, inThen);
      std::vector<FrameUpdate> out;
      for (auto &[seq, update] : merged)
        out.push_back(std::move(update));
      if (out.empty())
        pending.erase(root);
      else
        pending[root] = std::move(out);
    }
  }

  static int64_t waveform(mlir::Value value, std::vector<WaveformNode> &nodes) {
    mlir::Operation *def = value.getDefiningOp();
    if (!def) {
      nodes.emplace_back("argument", std::vector<double>{},
                         std::vector<int64_t>{});
      return static_cast<int64_t>(nodes.size()) - 1;
    }
    if (auto scale = mlir::dyn_cast<pulse::PulseScaleOp>(def);
        scale && mlir::isa<mlir::ComplexType>(scale.getScale().getType())) {
      // A complex factor re + i im is exported as the product with a
      // square of re + i im, shapes the export has: the same samples.
      int64_t child = waveform(scale.getPulse(), nodes);
      auto parts = pulse::complexParts(scale.getScale());
      double real = kUnknown, imag = kUnknown;
      if (parts) {
        real = parts->real ? numberOf(parts->real) : parts->constantReal;
        imag = parts->imag ? numberOf(parts->imag) : parts->constantImag;
        if (std::isinf(real) || std::isinf(imag)) [[unlikely]]
          refuseInfiniteWaveform(def, std::isinf(real) ? real : imag);
      }
      double cycles = kUnknown;
      for (mlir::Value w = scale.getPulse();
           mlir::Operation *op = w.getDefiningOp(); w = op->getOperand(0)) {
        // The length of the scaled waveform: its first operand's, down to
        // a shape (its duration operand) or samples.
        if (auto samples = mlir::dyn_cast<pulse::CustomSamplesOp>(op)) {
          cycles = static_cast<double>(samples.getDurationCycles());
          break;
        }
        if (!mlir::isa<pulse::WaveformType>(op->getOperand(0).getType())) {
          cycles = numberOf(op->getOperand(0));
          break;
        }
      }
      nodes.emplace_back("square", std::vector<double>{cycles, real, imag},
                         std::vector<int64_t>{});
      int64_t square = static_cast<int64_t>(nodes.size()) - 1;
      nodes.emplace_back("mul", std::vector<double>{},
                         std::vector<int64_t>{child, square});
      return static_cast<int64_t>(nodes.size()) - 1;
    }
    std::vector<double> numbers;
    std::vector<int64_t> children;
    for (mlir::Value operand : def->getOperands()) {
      if (mlir::isa<pulse::WaveformType>(operand.getType())) {
        children.push_back(waveform(operand, nodes));
      } else {
        double value = numberOf(operand);
        if (std::isinf(value)) [[unlikely]]
          refuseInfiniteWaveform(def, value);
        numbers.push_back(value);
      }
    }
    if (auto samples = def->getAttrOfType<mlir::ArrayAttr>("samples"))
      for (mlir::Attribute sample : samples)
        if (auto number = mlir::dyn_cast<mlir::FloatAttr>(sample))
          numbers.push_back(number.getValueAsDouble());
    std::string name = def->getName().stripDialect().str();
    if (auto custom = def->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"))
      name += ":" + custom.getValue().str();
    nodes.emplace_back(name, std::move(numbers), std::move(children));
    return static_cast<int64_t>(nodes.size()) - 1;
  }

  /// The operands of `value`'s waveform nodes (numbered as `waveform` does,
  /// `nodes` its result) computed from a readout or an answer, as (node,
  /// operand index, operand).
  static void
  runTimeOperands(mlir::Value value, const std::vector<WaveformNode> &nodes,
                  int64_t &next,
                  std::vector<std::tuple<int64_t, int64_t, mlir::Value>> &out) {
    mlir::Operation *def = value.getDefiningOp();
    if (!def) {
      ++next;
      return;
    }
    if (auto scale = mlir::dyn_cast<pulse::PulseScaleOp>(def);
        scale && mlir::isa<mlir::ComplexType>(scale.getScale().getType())) {
      // As waveform() exports it: the waveform, a square, their product.
      runTimeOperands(scale.getPulse(), nodes, next, out);
      int64_t square = next++;
      ++next;
      const std::vector<double> &known = std::get<1>(nodes[square]);
      if (auto parts = pulse::complexParts(scale.getScale());
          parts && parts->real)
        for (auto [index, operand] :
             {std::pair<int64_t, mlir::Value>(1, parts->real),
              std::pair<int64_t, mlir::Value>(2, parts->imag)})
          if (std::isnan(known[index]) && fromRunTime(operand))
            out.emplace_back(square, index, operand);
      return;
    }
    llvm::SmallVector<std::pair<int64_t, mlir::Value>, 4> numbers;
    for (mlir::Value operand : def->getOperands()) {
      if (mlir::isa<pulse::WaveformType>(operand.getType()))
        runTimeOperands(operand, nodes, next, out);
      else
        numbers.emplace_back(static_cast<int64_t>(numbers.size()), operand);
    }
    int64_t node = next++;
    const std::vector<double> &known = std::get<1>(nodes[node]);
    for (auto &[index, operand] : numbers)
      if (std::isnan(known[index]) && fromRunTime(operand))
        out.emplace_back(node, index, operand);
  }

  /// The readout events and answer events `value` is computed from.
  void inputs(mlir::Value value, std::vector<int64_t> &readouts,
              std::vector<int64_t> &answers) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def || mlir::isa<classical::SubmitOp>(def))
        continue;
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp, classical::WaitOp>(
              def)) {
        // An acquisition's measurement is read with its probe's record.
        auto acquire = mlir::dyn_cast<pulse::AcquireOp>(def);
        auto found = latest.find(acquire ? acquire.getAnchor() : def);
        if (found != latest.end()) {
          auto &list = mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(def)
                           ? readouts
                           : answers;
          if (llvm::find(list, found->second) == list.end())
            list.push_back(found->second);
        }
        continue;
      }
      if (def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
    }
  }

  int64_t lineOf(mlir::Operation *allocation) const {
    return allocation ? lineIndex.lookup(allocation) : -1;
  }

  // The walk is compiled twice: RunTime is false for a module that computes
  // nothing at run time, so that its walk has none of the run-time work.

  template <bool RunTime>
  void block(mlir::Block &body) {
    for (mlir::Operation &op : body)
      step<RunTime>(&op);
  }

  template <bool RunTime>
  void timed(mlir::Operation *op) {
    requireExportedMode(op);
    mlir::Operation *allocation = trace(op->getOperand(0));
#if PULSE_BINDINGS_COUPLED
    int64_t qubit = allocation ? eventQudit(allocation) : -1;
    auto start = line_timing::scheduledStart(op, iteration);
    auto duration = line_timing::scheduledDuration(op);
#else
    int64_t qubit = allocation ? pulse::quditOf(allocation) : -1;
    auto start = pulse::scheduledStart(op, iteration);
    auto duration = pulse::scheduledDuration(op);
#endif
    std::vector<WaveformNode> nodes;
    double frequency = kUnknown, phase = kUnknown;
    if (!mlir::isa<pulse::WaitOp>(op)) {
      waveform(op->getOperand(1), nodes);
      bool drive = mlir::isa<pulse::DriveOp>(op);
      Frame &frame = frameOf(op->getOperand(2), drive);
      double offset = 0.0;
      if (drive) {
        if (auto shift = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.framePhaseOffset)))
          frame.phase = turns().plus(frame.phase,
                                     turns().value(shift.getValueAsDouble()));
        if (auto own = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.phaseOffset)))
          offset = own.getValueAsDouble();
      }
      frequency = frame.frequencyHz;
      if (start) {
        phase = radiansAt(frame, *start, offset);
        if (drive && exactPhases) [[unlikely]]
          lineTurns(frame, *start, duration, offset);
      }
      if (drive) {
        if (start && duration) {
          int64_t end = *start + *duration;
          if (frame.frequencyHz != frame.frameFrequencyHz) [[unlikely]]
            frame.phase = detunedAt(frame, end);
          frame.cycles = end;
        } else {
          frame = {kUnknown, kUnknown, pulse::Turns::unknown(), frame.cycles};
        }
      }
    }
    if (track) {
      Dependencies found;
      int64_t native = -1;
      if (!mlir::isa<pulse::WaitOp>(op)) {
        FrameDependencies &frame = frameDependenciesOf(op->getOperand(2));
        mlir::Operation *root = toneRoots(op->getOperand(2));
        if (!frame.retuned && root &&
            mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root) &&
            !root->hasAttr("frequency_hz"))
          if (auto argument =
                  mlir::dyn_cast<mlir::BlockArgument>(root->getOperand(0)))
            if (argument.getOwner()->isEntryBlock() &&
                mlir::isa_and_nonnull<mlir::func::FuncOp>(
                    argument.getOwner()->getParentOp()))
              native = argument.getArgNumber() + nativeOffset(root);
        found[0] = frame.frequency;
        found[1] = frame.phase;
        // A retuned tone gains phase at its detuning from the frame.
        if (frame.retuned) {
          merge(found[1], frame.frequency);
          merge(found[1], frame.frame);
        }
        argumentsOf(op->getOperand(1), found[2]);
        merge(found[2], {});
      }
      dependencies.push_back(std::move(found));
      natives.push_back(native);
    }
    if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
      latest[op] = static_cast<int64_t>(result.size());
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    if constexpr (RunTime)
      if (detail)
        runTime(op, nodes);
    segmentOf(op);
    if (pulse::isOneOf<pulse::ProbeOp>(op)) [[unlikely]]
      probes[static_cast<int64_t>(result.size())] = op;
    result.emplace_back(
        op->getName().stripDialect().str(), lineOf(allocation), qubit, start,
        duration, std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::move(nodes), frequency, phase, branches, std::vector<int64_t>{},
        std::vector<int64_t>{}, std::string(), std::string(), kUnknown);
  }

  /// What the next event, a drive, readout or wait, has that is known only
  /// at run time.
  LLVM_ATTRIBUTE_NOINLINE void runTime(mlir::Operation *op,
                                       const std::vector<WaveformNode> &nodes) {
    Known next;
    next.event = static_cast<int64_t>(result.size());
    if (mlir::isa<pulse::WaitOp>(op)) {
      if (!fromRunTime(op->getOperand(1)) ||
          !AttrNames::has(op, names.variableWait))
        return;
      next.length = expression(op->getOperand(1));
      if (auto bound = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
              op->getDiscardableAttr(names.maxCycles)))
        next.maxCycles = bound.getInt();
      if (auto bound = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
              op->getDiscardableAttr(names.minCycles)))
        next.minCycles = bound.getInt();
      known.push_back(std::move(next));
      return;
    }
    bool unknown = llvm::any_of(nodes, [](const WaveformNode &node) {
      return llvm::any_of(std::get<1>(node),
                          [](double v) { return std::isnan(v); });
    });
    if (unknown) {
      std::vector<std::tuple<int64_t, int64_t, mlir::Value>> operands;
      int64_t count = 0;
      runTimeOperands(op->getOperand(1), nodes, count, operands);
      for (auto &[node, index, operand] : operands)
        next.waveform.emplace_back(node, index, expression(operand));
    }
    mlir::Operation *root =
        tracked.empty() ? nullptr : toneRoots(op->getOperand(2));
    if (root && tracked.contains(root)) {
      next.tone =
          toneIds.try_emplace(root, static_cast<int64_t>(toneIds.size()))
              .first->second;
      if (mlir::isa<pulse::DriveOp>(op)) {
        if (auto shift = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.framePhaseOffset)))
          frameUpdate(root, "shift_phase",
                      add(Expression::Number, shift.getValueAsDouble()));
        if (auto own = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.phaseOffset)))
          next.offset = own.getValueAsDouble();
      }
      if (auto found = pending.find(root); found != pending.end()) {
        next.updates = std::move(found->second);
        pending.erase(found);
      }
    }
    if (next.tone >= 0 || !next.waveform.empty())
      known.push_back(std::move(next));
  }

  /// The operands of a submission, in argument order.
  LLVM_ATTRIBUTE_NOINLINE void submission(classical::SubmitOp request) {
    Known next;
    next.event = static_cast<int64_t>(result.size());
    next.operands.emplace();
    for (mlir::Value arg : request.getArgs())
      next.operands->push_back(expression(arg));
    known.push_back(std::move(next));
  }

  void sync(pulse::SyncOp op) {
    std::vector<int64_t> lines;
    // Each line's allocation, traced once for both passes over the lines.
    llvm::SmallVector<mlir::Operation *, 4> allocations;
    std::optional<int64_t> time = 0;
    for (mlir::Value value : op.getLines()) {
      mlir::Operation *allocation = trace(value);
      allocations.push_back(allocation);
      lines.push_back(lineOf(allocation));
      auto found = reached.find(allocation);
      if (found == reached.end())
        continue;
      if (!found->second || !time)
        time = std::nullopt;
      else
        time = std::max(*time, *found->second);
    }
    segmentOf(op);
    if (time)
      for (mlir::Operation *allocation : allocations)
        setReached(allocation, time);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    result.emplace_back(
        "sync", -1, -1, time,
        time ? std::optional<int64_t>(0) : std::optional<int64_t>(),
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::vector<WaveformNode>{}, kUnknown, kUnknown, branches,
        std::move(lines), std::vector<int64_t>{}, std::string(), std::string(),
        kUnknown);
  }

  /// A submission (with the readout events whose measurements it sends) or
  /// the wait for its answer, on its link.
  template <bool RunTime>
  void call(mlir::Operation *op) {
    bool submit = mlir::isa<classical::SubmitOp>(op);
    std::vector<int64_t> refs, answers;
    if (submit)
      for (mlir::Value operand : op->getOperands())
        inputs(operand, refs, answers);
    std::string callee;
    if (auto symbol = op->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"))
      callee = symbol.getValue().str();
    std::string mode;
    double timeoutNs = kUnknown;
    if (!submit) {
      latest[op] = static_cast<int64_t>(result.size());
      auto [wait, timeout] = waitMode(op);
      mode = wait;
      timeoutNs = timeout;
    }
    if constexpr (RunTime)
      if (auto request = mlir::dyn_cast<classical::SubmitOp>(op))
        submission(request);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    // A call has no qudit: its slot holds the controller whose instance of
    // a per-controller link runs it (-1: none).
    segmentOf(op);
    result.emplace_back(
        submit ? "submit" : "answer", classical::intAttr(op, names.device),
        classical::intAttr(op, names.instance, -1),
        pulse::scheduledStart(op, iteration), pulse::scheduledDuration(op),
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::vector<WaveformNode>{}, kUnknown, kUnknown, branches,
        std::vector<int64_t>{}, std::move(refs), std::move(callee),
        std::move(mode), timeoutNs);
  }

#if PULSE_BINDINGS_COUPLED
  /// A pulse on a coupling line: a drive event with no tone, on its line.
  void baseband(mlir::Operation *op) {
    mlir::Operation *allocation = trace(op->getOperand(0));
    auto start = line_timing::scheduledStart(op, iteration);
    auto duration = line_timing::scheduledDuration(op);
    std::vector<WaveformNode> nodes;
    waveform(op->getOperand(1), nodes);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    segmentOf(op);
    result.emplace_back(
        "drive", lineOf(allocation), allocation ? eventQudit(allocation) : -1,
        start, duration,
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::move(nodes), kUnknown, kUnknown, branches, std::vector<int64_t>{},
        std::vector<int64_t>{}, std::string(), std::string(), kUnknown);
  }
#endif

  template <bool RunTime>
  void step(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(op)) {
      timed<RunTime>(op);
      return;
    }
#if PULSE_BINDINGS_COUPLED
    if (mlir::isa<pulse::DriveBasebandOp>(op)) {
      baseband(op);
      return;
    }
#endif
    if (auto barrier = mlir::dyn_cast<pulse::SyncOp>(op)) {
      sync(barrier);
      return;
    }
    if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
      call<RunTime>(op);
      return;
    }
    if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
        name == "pulse.shift_frequency" || name == "pulse.set_frequency") {
      if (track) {
        FrameDependencies &frame = frameDependenciesOf(op->getOperand(0));
        std::vector<int64_t> found;
        argumentsOf(op->getOperand(1), found);
        bool phase = name == "pulse.shift_phase" || name == "pulse.set_phase";
        auto &field = phase ? frame.phase : frame.frequency;
        if (name.starts_with("pulse.set_"))
          field.clear();
        merge(field, found);
        frame.retuned |= !phase;
      }
      double value = numberOf(op->getOperand(1));
      Frame &frame = frameOf(op->getOperand(0), true);
      if constexpr (RunTime)
        if (!tracked.empty())
          frameChange(op, name.drop_front(6));
      std::optional<int64_t> start = pulse::scheduledStart(op, iteration);
      if (summarizing && name.ends_with("_frequency") && start &&
          *start < frame.cycles) [[unlikely]]
        heldRetune(*start, frame.cycles);
      advanceTo(frame, start);
      if (name == "pulse.shift_phase")
        frame.phase = turns().plus(frame.phase, turns().value(value));
      else if (name == "pulse.set_phase")
        frame.phase = turns().value(value);
      else if (name == "pulse.shift_frequency")
        frame.frequencyHz += value;
      else
        frame.frequencyHz = value;
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      iteration.push_back(0);
      if (summarize && trips > kSummarizeAfter &&
          (!RunTime || tracked.empty())) {
        summarizeLoop<RunTime>(*loop.getBody(), trips);
        iteration.pop_back();
        return;
      }
      for (int64_t k = 0; k < trips; ++k) {
        iteration.back() = k;
        block<RunTime>(*loop.getBody());
      }
      iteration.pop_back();
      return;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      mlir::Value condition = branch.getCondition();
      std::vector<int64_t> readouts, answers;
      inputs(condition, readouts, answers);
      std::string test = "expression";
      if (mlir::Operation *def = condition.getDefiningOp()) {
        if (mlir::isa<pulse::IsSetOp>(def) && readouts.size() == 1)
          test = "is_set";
        else if (mlir::isa<classical::WaitOp>(def) && answers.size() == 1)
          test = "answer";
      }
      int64_t id = nextBranch++;
      if (holdsProbe) [[unlikely]]
        measurementsOfBranch[id] = measurementsRead(
            condition, numbersOf(kernelNumbers, condition), nullptr);
      size_t frameMark = frameUndo.size(), reachedMark = reachedUndo.size();
      ++ifDepth;
      bool tracking = RunTime && !tracked.empty();
      if (tracking)
        enterBranch();
      auto dependenciesBefore = frameDependencies;
      branches.emplace_back(id, 1, std::move(readouts), std::move(answers),
                            std::move(test));
      block<RunTime>(*branch.thenBlock());
      ArmLeft thenLeft = undoArm(frameMark, reachedMark);
      auto dependenciesThen = std::move(frameDependencies);
      if (tracking)
        enterElse();
      frameDependencies = std::move(dependenciesBefore);
      std::get<1>(branches.back()) = 0;
      if (!branch.getElseRegion().empty())
        block<RunTime>(*branch.elseBlock());
      if (tracking)
        leaveBranch(branches.back());
      branches.pop_back();
      --ifDepth;
      mergeArms(thenLeft, frameMark, reachedMark);
      // After the branch, a frame depends on what either arm set.
      for (auto &[root, theirs] : dependenciesThen) {
        auto &ours = frameDependencies[root];
        merge(ours.frequency, theirs.frequency);
        merge(ours.frame, theirs.frame);
        merge(ours.phase, theirs.phase);
        ours.retuned |= theirs.retuned;
      }
      return;
    }
    for (mlir::Region &region : op->getRegions())
      for (mlir::Block &nested : region)
        block<RunTime>(nested);
  }

  /// With `segmentWalk` (a module with classical calls): the segment of each
  /// event, parallel to `result`.
  std::optional<SegmentWalk> segmentWalk;
  std::vector<int64_t> segments;

  void segmentOf(mlir::Operation *op) {
    if (segmentWalk)
      segments.push_back(segmentWalk->visit(op, iteration));
  }

  SegmentWalk::Mark segmentsNow() const {
    return segmentWalk ? segmentWalk->mark() : SegmentWalk::Mark{};
  }

  /// With `summarize`: a rolled loop of more than kSummarizeAfter iterations
  /// whose third iteration plays its second again one period later, computing
  /// at run time what it computes (sameRunTime), is walked three times, and
  /// `repeats` records that the third stands for every later one. Each tone
  /// leaves such a loop as if every iteration had been walked
  /// (advanceTones).
  bool summarize = false;
  static constexpr int64_t kSummarizeAfter = 64;
  /// The loops being summarized, and how many changes of a frequency in
  /// them took effect later than their start (held back to a pulse).
  int32_t summarizing = 0;
  struct HeldRetunes {
    uint64_t count = 0;
    // The latest start of one, and the earliest cycle one took effect at.
    int64_t latest = std::numeric_limits<int64_t>::min();
    int64_t reach = std::numeric_limits<int64_t>::max();
    // A loop inside moved one on unwalked: its starts are not all seen.
    bool unseen = false;
  } heldRetunes;
  void heldRetune(int64_t start, int64_t reach) {
    ++heldRetunes.count;
    heldRetunes.latest = std::max(heldRetunes.latest, start);
    heldRetunes.reach = std::min(heldRetunes.reach, reach);
  }
  /// The events a summarizing walk plays at most, loops that do not repeat
  /// played out.
  static constexpr size_t kMaxEvents = size_t(1) << 22;
  /// (begin, end, copies, period, depth, branch, branches): result[begin,
  /// end) is the first of `copies` copies. Copy j starts j * period cycles
  /// later, has entry `depth` of its iteration j higher and the ids of its
  /// branches from `branch` on j * branches higher; a readout or answer
  /// event it refers to in the iteration before it or in itself is j copies
  /// later, and an event after the loop refers to the last copy.
  using Repeat = std::array<int64_t, 7>;
  std::vector<Repeat> repeats;
  /// With `unsynced` too: a loop whose lines each play their events of
  /// iteration 1 again at a period of their own, which syncs only lines of
  /// one period, also repeats. Its Repeat has period -1, and each line's
  /// period is a (repeat index, line, period) here; a line with none moves
  /// no event. A classical call's submit or answer, i events into the body,
  /// is on a line of its own, kCallLine - i.
  bool unsynced = false;
  std::vector<std::array<int64_t, 3>> linePeriods;
  static constexpr int64_t kCallLine = std::numeric_limits<int64_t>::min() / 2;

  struct Mark {
    size_t event, repeat;
    int64_t branch;
    size_t known;
  };
  Mark mark() const {
    return {result.size(), repeats.size(), nextBranch, known.size()};
  }

  static std::length_error playsTooMany() {
    return std::length_error(
        "the controller check plays more than " + std::to_string(kMaxEvents) +
        " events of a rolled loop whose iterations do not repeat one period "
        "apart; give the loop fewer iterations, or sync its lines so that "
        "every iteration plays alike");
  }

  /// Whether a tone's frequency after the iteration just walked differs
  /// from `before`'s: a body that retunes a tone by a shift.
  bool retuned(const llvm::DenseMap<mlir::Operation *, Frame> &before) const {
    for (const auto &[root, frame] : frames) {
      auto found = before.find(root);
      if (found != before.end() &&
          frame.frequencyHz != found->second.frequencyHz)
        return true;
    }
    return false;
  }

  template <bool RunTime>
  LLVM_ATTRIBUTE_NOINLINE void summarizeLoop(mlir::Block &body, int64_t trips) {
    // The iterations before `base` are walked; base to base + 2 are walked
    // to compare. A body that shifts a tone's frequency moves it on by as
    // much every iteration: the tones after iteration base are kept to
    // check that (`ramp`), and where its changes take effect later than
    // their start in the first iterations (held back to a pulse before the
    // loop), the loop is walked further, to twice as many iterations each
    // time, and compared again there.
    int64_t base = 0;
    bool ramp = false;
    llvm::DenseMap<mlir::Operation *, Frame> framesZero;
    ++summarizing;
    HeldRetunes around = heldRetunes;
    auto done = llvm::make_scope_exit([&] {
      --summarizing;
      // The loop around sees these as held back in its iteration.
      if (heldRetunes.count != 0)
        around.count += heldRetunes.count, around.unseen = true;
      heldRetunes = around;
    });
  again:
    heldRetunes = HeldRetunes();
    Mark zero = mark();
    std::array<SegmentWalk::Mark, 4> segmentStates;
    segmentStates[0] = segmentsNow();
    iteration.back() = base;
    block<RunTime>(body);
    Mark one = mark();
    segmentStates[1] = segmentsNow();
    if (ramp)
      framesZero = frames;
    iteration.back() = base + 1;
    block<RunTime>(body);
    Mark two = mark();
    segmentStates[2] = segmentsNow();
    auto framesOne = frames;
    auto reachedOne = reached;
    auto latestOne = latest;
    iteration.back() = base + 2;
    block<RunTime>(body);
    Mark three = mark();
    segmentStates[3] = segmentsNow();
    std::map<int64_t, int64_t> periods;
    auto period = repeating(zero, one, two, three, framesOne, reachedOne,
                            latestOne, periods, ramp ? &framesZero : nullptr);
    // A change of a frequency held back to a pulse in the iterations
    // compared stays held back to it in every later one: the latest one,
    // moved on to the last iteration, still starts before that pulse ends.
    if (period && ramp && heldRetunes.count != 0) [[unlikely]] {
      std::optional<int64_t> last =
          checkedMul(trips - base - 3, std::max<int64_t>(*period, 0));
      if (*period < 0 || heldRetunes.unseen || !last ||
          heldRetunes.latest + *last > heldRetunes.reach)
        period.reset();
    }
    if constexpr (RunTime)
      if (period && !sameRunTime(zero, one, two, three))
        period.reset();
    if (period && segmentWalk && !SegmentWalk::steady(segmentStates))
      period.reset();
    if (!period && (ramp || retuned(framesOne))) [[unlikely]] {
      // The next iterations compared: base + 3 on at first, then the
      // iterations walked out to twice as many.
      int64_t next = ramp ? 2 * (base + 3) : base + 3;
      if (trips - next >= 3) {
        for (int64_t k = base + 3; k < next; ++k) {
          if (!RunTime && result.size() > kMaxEvents)
            throw playsTooMany();
          iteration.back() = k;
          block<RunTime>(body);
        }
        base = next;
        ramp = true;
        goto again;
      }
    }
    // The iterations after base + 2, as copies of it.
    int64_t later = trips - base - 3;
    // The segments the copies after the first open, as if visited.
    if (period && segmentWalk && !segmentWalk->skip(later, segmentStates[2]))
      throw std::overflow_error("a rolled loop opens more than 2**63 segments");
    if (period)
      advanceTones(framesOne, ramp ? &framesZero : nullptr, later);
    if (period && *period < 0) {
      summarizeUnsynced(two, three, trips - base, reachedOne, periods);
      return;
    }
    if (period) {
      int64_t copies = trips - base - 2;
      int64_t stride = three.branch - two.branch;
      auto overflowed = [] {
        return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                   "branches");
      };
      std::optional<int64_t> shift = checkedMul(copies - 1, *period);
      std::optional<int64_t> branches = checkedMul(copies - 1, stride);
      if (!shift || !branches)
        throw overflowed();
      std::optional<int64_t> next = checkedAdd(nextBranch, *branches);
      if (!next)
        throw overflowed();
      nextBranch = *next;
      for (auto &[allocation, time] : reached)
        if (time && *time != *reachedOne[allocation]) {
          std::optional<int64_t> later = checkedAdd(*time, *shift);
          if (!later)
            throw overflowed();
          time = *later;
        }
      repeats.push_back({static_cast<int64_t>(two.event),
                         static_cast<int64_t>(three.event), copies, *period,
                         static_cast<int64_t>(iteration.size() - 1), two.branch,
                         stride});
      return;
    }
    for (int64_t k = base + 3; k < trips; ++k) {
      // A walk at run time plays out a loop that does not repeat, as the
      // walk of every iteration does.
      if (!RunTime && result.size() > kMaxEvents)
        throw playsTooMany();
      iteration.back() = k;
      block<RunTime>(body);
    }
  }

  /// Whether iteration 2 (after `two`) computes at run time what iteration
  /// 1 (after `one`) does, as `repeating` compares their events: the same
  /// waveform operands, wait lengths and bounds and submitted values, term
  /// by term, each readout or answer they refer to in the iteration before
  /// or in their own one iteration later; and a phase known where the
  /// other's is.
  LLVM_ATTRIBUTE_NOINLINE bool sameRunTime(Mark zero, Mark one, Mark two,
                                           Mark three) const {
    if (three.known - two.known != two.known - one.known)
      return false;
    const auto len = static_cast<int64_t>(two.event - one.event);
    const auto low = static_cast<int64_t>(zero.event);
    const auto high = static_cast<int64_t>(two.event);
    auto alike = [&](int32_t a, int32_t b) {
      return sameExpression(a, b, low, high, len);
    };
    for (size_t i = 0; i < two.event - one.event; ++i)
      if (std::isnan(std::get<8>(result[one.event + i])) !=
          std::isnan(std::get<8>(result[two.event + i])))
        return false;
    for (size_t i = 0; i < two.known - one.known; ++i) {
      const Known &a = known[one.known + i];
      const Known &b = known[two.known + i];
      if (b.event != a.event + len || a.tone >= 0 || b.tone >= 0 ||
          a.minCycles != b.minCycles || a.maxCycles != b.maxCycles ||
          (a.length < 0) != (b.length < 0) ||
          (a.length >= 0 && !alike(a.length, b.length)) ||
          a.waveform.size() != b.waveform.size() ||
          a.operands.has_value() != b.operands.has_value())
        return false;
      for (size_t k = 0; k < a.waveform.size(); ++k) {
        const auto &[nodeA, indexA, valueA] = a.waveform[k];
        const auto &[nodeB, indexB, valueB] = b.waveform[k];
        if (nodeA != nodeB || indexA != indexB || !alike(valueA, valueB))
          return false;
      }
      if (a.operands) {
        if (a.operands->size() != b.operands->size())
          return false;
        for (size_t k = 0; k < a.operands->size(); ++k)
          if (!alike((*a.operands)[k], (*b.operands)[k]))
            return false;
      }
    }
    return true;
  }

  /// Each tone after `later` more iterations of a loop that repeats: its
  /// phase and the time it holds at move on by as much per iteration as from
  /// `before` (after iteration 1) to now (after iteration 2), the turns of an
  /// iteration and a detuned tone's turning over a period alike. A tone the
  /// loop retunes by a shift (`ramp`: the tones an iteration before
  /// `before`) moves its frequency on by as much per iteration, and its
  /// phase by a turn per iteration that grows by as much each time.
  void advanceTones(const llvm::DenseMap<mlir::Operation *, Frame> &before,
                    const llvm::DenseMap<mlir::Operation *, Frame> *ramp,
                    int64_t later) {
    std::vector<std::pair<mlir::Operation *, Frame>> moved;
    const pulse::TurnGrid &grid = turns();
    for (auto &[root, now] : frames) {
      const Frame &was = before.find(root)->second;
      bool retunes = now.frequencyHz != was.frequencyHz;
      if (now.phase == was.phase && now.cycles == was.cycles && !retunes)
        continue;
      Frame after = now;
      // A phase unknown after either iteration stays unknown.
      after.phase = was.phase.known()
                        ? extend(grid, was.phase, now.phase, later)
                        : pulse::Turns::unknown();
      auto first = ramp ? ramp->find(root) : decltype(ramp->find(root))();
      if (retunes && (!ramp || first == ramp->end())) [[unlikely]] {
        after.phase = pulse::Turns::unknown();
      } else if (retunes) [[unlikely]] {
        const Frame &earlier = first->second;
        after.frequencyHz =
            now.frequencyHz +
            static_cast<double>(later) * (now.frequencyHz - was.frequencyHz);
        if (after.phase.known() && earlier.phase.known()) {
          // The growth of an iteration's turn, later * (later + 1) / 2 times.
          pulse::Turns growth =
              grid.minus(grid.minus(now.phase, was.phase),
                         grid.minus(was.phase, earlier.phase));
          int64_t half = later % 2 == 0 ? later / 2 : (later + 1) / 2;
          int64_t whole = later % 2 == 0 ? later + 1 : later;
          after.phase = grid.plus(after.phase,
                                  grid.times(grid.times(growth, half), whole));
        } else {
          after.phase = pulse::Turns::unknown();
        }
      }
      std::optional<int64_t> shift = checkedMul(later, now.cycles - was.cycles);
      std::optional<int64_t> cycles =
          shift ? checkedAdd(now.cycles, *shift) : std::nullopt;
      if (!cycles)
        throw std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                  "branches");
      after.cycles = *cycles;
      moved.emplace_back(root, after);
    }
    for (auto &[root, after] : moved)
      setFrame(root, after);
  }

  /// The later copies of a loop whose lines repeat at `periods`, as
  /// summarizeLoop records those of one period: each line's reach moves by
  /// its own period, which iteration 2 moved it by.
  LLVM_ATTRIBUTE_NOINLINE void summarizeUnsynced(
      Mark two, Mark three, int64_t trips,
      const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
          &reachedOne,
      const std::map<int64_t, int64_t> &periods) {
    int64_t copies = trips - 2;
    int64_t stride = three.branch - two.branch;
    auto overflowed = [] {
      return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                 "branches");
    };
    std::optional<int64_t> branches = checkedMul(copies - 1, stride);
    if (!branches)
      throw overflowed();
    std::optional<int64_t> next = checkedAdd(nextBranch, *branches);
    if (!next)
      throw overflowed();
    nextBranch = *next;
    for (auto &[allocation, time] : reached) {
      const std::optional<int64_t> &before = reachedOne.at(allocation);
      if (!time || *time == *before)
        continue;
      std::optional<int64_t> shift = checkedMul(copies - 1, *time - *before);
      if (!shift)
        throw overflowed();
      std::optional<int64_t> later = checkedAdd(*time, *shift);
      if (!later)
        throw overflowed();
      time = *later;
    }
    const auto index = static_cast<int64_t>(repeats.size());
    for (auto [line, period] : periods) {
      if (!checkedMul(copies - 1, period))
        throw overflowed();
      linePeriods.push_back({index, line, period});
    }
    repeats.push_back({static_cast<int64_t>(two.event),
                       static_cast<int64_t>(three.event), copies, -1,
                       static_cast<int64_t>(iteration.size() - 1), two.branch,
                       stride});
  }

  /// Whether repeats `a` and `b`, of lines of their own periods, have the
  /// same lines at the same periods.
  bool samePeriods(int64_t a, int64_t b) const {
    std::vector<std::pair<int64_t, int64_t>> first, second;
    for (const auto &[index, line, period] : linePeriods) {
      if (index == a)
        first.emplace_back(line, period);
      else if (index == b)
        second.emplace_back(line, period);
    }
    return first == second;
  }

  /// The period of each line of the events [one, two), by how far iteration
  /// 2 moved their starts: those of a line by one period, a sync by that of
  /// each line it syncs. None when a line's events move by more than one
  /// period, or a sync syncs lines of two.
  LLVM_ATTRIBUTE_NOINLINE std::optional<std::map<int64_t, int64_t>>
  periodsOf(Mark one, Mark two) const {
    std::map<int64_t, int64_t> periods;
    auto agree = [&](int64_t line, int64_t shift) {
      auto [it, inserted] = periods.try_emplace(line, shift);
      return inserted || it->second == shift;
    };
    const size_t len = two.event - one.event;
    for (size_t i = 0; i < len; ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (!std::get<3>(a) || std::get<1>(a) < 0)
        continue;
      // A call's line is its link, which it shares with other calls: each
      // submit and answer has a period of its own, the line kCallLine - i
      // for the i-th event of the body.
      int64_t line = std::get<1>(a);
      if (std::get<0>(a) == "submit" || std::get<0>(a) == "answer")
        line = kCallLine - static_cast<int64_t>(i);
      if (!agree(line, *std::get<3>(b) - *std::get<3>(a)))
        return std::nullopt;
    }
    for (size_t i = 0; i < len; ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (!std::get<3>(a) || std::get<1>(a) >= 0)
        continue;
      const std::vector<int64_t> &synced = std::get<10>(a);
      if (synced.empty())
        return std::nullopt;
      for (int64_t line : synced)
        if (!agree(line, *std::get<3>(b) - *std::get<3>(a)))
          return std::nullopt;
    }
    return periods;
  }

  /// Whether iteration 2 of the loop being walked, after `two`, plays
  /// iteration 1 (after `one`) again and leaves the walk as iteration 1 did,
  /// shifted by one iteration; its period, or 0 with nothing scheduled.
  /// With `unsynced`, -1 when its lines repeat at the `periods` of their
  /// own (periodsOf).
  std::optional<int64_t>
  repeating(Mark zero, Mark one, Mark two, Mark three,
            const llvm::DenseMap<mlir::Operation *, Frame> &framesOne,
            const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
                &reachedOne,
            const llvm::DenseMap<mlir::Operation *, int64_t> &latestOne,
            std::map<int64_t, int64_t> &periods,
            const llvm::DenseMap<mlir::Operation *, Frame> *ramp) {
    const int64_t len = static_cast<int64_t>(two.event - one.event);
    const int64_t stride = two.branch - one.branch;
    if (three.event - two.event != two.event - one.event ||
        three.repeat - two.repeat != two.repeat - one.repeat ||
        three.branch - two.branch != stride)
      return std::nullopt;
    const size_t depth = iteration.size() - 1;
    auto same = [](double a, double b) {
      return a == b || (std::isnan(a) && std::isnan(b));
    };
    auto ref = [&](int64_t a, int64_t b) {
      bool moves = a >= static_cast<int64_t>(zero.event) &&
                   a < static_cast<int64_t>(two.event);
      return b == (moves ? a + len : a);
    };
    auto refs = [&](const std::vector<int64_t> &a,
                    const std::vector<int64_t> &b) {
      if (a.size() != b.size())
        return false;
      for (size_t k = 0; k < a.size(); ++k)
        if (!ref(a[k], b[k]))
          return false;
      return true;
    };
    auto branch = [&](int64_t a, int64_t b) {
      return b == (a >= zero.branch ? a + stride : a);
    };
    auto nodes = [&](const std::vector<WaveformNode> &a,
                     const std::vector<WaveformNode> &b) {
      if (a.size() != b.size())
        return false;
      for (size_t k = 0; k < a.size(); ++k) {
        auto &[nameA, numbersA, childrenA] = a[k];
        auto &[nameB, numbersB, childrenB] = b[k];
        if (nameA != nameB || childrenA != childrenB ||
            numbersA.size() != numbersB.size())
          return false;
        for (size_t n = 0; n < numbersA.size(); ++n)
          if (!same(numbersA[n], numbersB[n]))
            return false;
      }
      return true;
    };
    std::optional<int64_t> period;
    bool mixed = false;
    for (size_t i = 0; i < static_cast<size_t>(len); ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (std::get<0>(a) != std::get<0>(b) ||
          std::get<1>(a) != std::get<1>(b) ||
          std::get<2>(a) != std::get<2>(b) ||
          std::get<4>(a) != std::get<4>(b) ||
          std::get<10>(a) != std::get<10>(b) ||
          std::get<12>(a) != std::get<12>(b) ||
          std::get<13>(a) != std::get<13>(b) ||
          !same(std::get<7>(a), std::get<7>(b)) ||
          !same(std::get<14>(a), std::get<14>(b)) ||
          !nodes(std::get<6>(a), std::get<6>(b)) ||
          !refs(std::get<11>(a), std::get<11>(b)) ||
          (track && natives[one.event + i] != natives[two.event + i]))
        return std::nullopt;
      auto &startA = std::get<3>(a);
      auto &startB = std::get<3>(b);
      if (startA.has_value() != startB.has_value())
        return std::nullopt;
      if (startA) {
        int64_t shift = *startB - *startA;
        if (shift < 0)
          return std::nullopt;
        if (period && shift != *period) [[unlikely]] {
          if (!unsynced)
            return std::nullopt;
          mixed = true;
        }
        period = shift;
      }
      auto &iterationA = std::get<5>(a);
      auto &iterationB = std::get<5>(b);
      if (iterationA.size() != iterationB.size())
        return std::nullopt;
      for (size_t k = 0; k < iterationA.size(); ++k)
        if (iterationB[k] != iterationA[k] + (k == depth ? 1 : 0))
          return std::nullopt;
      auto &conditionsA = std::get<9>(a);
      auto &conditionsB = std::get<9>(b);
      if (conditionsA.size() != conditionsB.size())
        return std::nullopt;
      for (size_t k = 0; k < conditionsA.size(); ++k) {
        auto &[idA, armA, readoutsA, answersA, testA] = conditionsA[k];
        auto &[idB, armB, readoutsB, answersB, testB] = conditionsB[k];
        if (!branch(idA, idB) || armA != armB || testA != testB ||
            !refs(readoutsA, readoutsB) || !refs(answersA, answersB))
          return std::nullopt;
      }
    }
    for (size_t i = 0; i < two.repeat - one.repeat; ++i) {
      const Repeat &a = repeats[one.repeat + i];
      const Repeat &b = repeats[two.repeat + i];
      if (b[0] != a[0] + len || b[1] != a[1] + len || b[2] != a[2] ||
          b[3] != a[3] || b[4] != a[4] || !branch(a[5], b[5]) || b[6] != a[6])
        return std::nullopt;
      if (a[3] < 0 && !samePeriods(static_cast<int64_t>(one.repeat + i),
                                   static_cast<int64_t>(two.repeat + i)))
        return std::nullopt;
    }
    if (mixed) {
      auto found = periodsOf(one, two);
      if (!found)
        return std::nullopt;
      periods = std::move(*found);
    }
    int64_t shift = period.value_or(0);
    if (frames.size() != framesOne.size() ||
        reached.size() != reachedOne.size() ||
        latest.size() != latestOne.size())
      return std::nullopt;
    for (auto &[root, frame] : frames) {
      auto found = framesOne.find(root);
      if (found == framesOne.end() ||
          !same(frame.frameFrequencyHz, found->second.frameFrequencyHz))
        return std::nullopt;
      if (same(frame.frequencyHz, found->second.frequencyHz))
        continue;
      // A tone retuned by as much in each iteration, its changes taking
      // effect one period apart (`ramp`: the tones an iteration earlier).
      // Each takes effect as much later every iteration (held back to a
      // pulse: in none, summarizeLoop checks).
      if (!ramp || mixed)
        return std::nullopt;
      auto first = ramp->find(root);
      const Frame &was = found->second;
      if (first == ramp->end() ||
          frame.frequencyHz - was.frequencyHz !=
              was.frequencyHz - first->second.frequencyHz ||
          frame.cycles - was.cycles != was.cycles - first->second.cycles)
        return std::nullopt;
    }
    for (auto &[allocation, time] : reached) {
      auto found = reachedOne.find(allocation);
      if (found == reachedOne.end() ||
          time.has_value() != found->second.has_value())
        return std::nullopt;
      if (!time || *time == *found->second)
        continue;
      if (mixed) {
        auto line = periods.find(lineOf(allocation));
        if (line == periods.end() || *time != *found->second + line->second)
          return std::nullopt;
      } else if (*time != *found->second + shift) {
        return std::nullopt;
      }
    }
    for (auto &[op, index] : latest) {
      auto found = latestOne.find(op);
      if (found == latestOne.end() || !ref(found->second, index))
        return std::nullopt;
    }
    if (mixed)
      return -1;
    return shift;
  }
};

/// The lines and events of a ControllerEventWalk as controller.export() gives
/// them, built as Python objects in one pass; needs the GIL. A number the
/// format has always written as JSON text and read back (an expression's
/// constant, a frame change's value, a phase offset) is an int where that
/// text has no fraction or exponent.
class ControllerObjects {
public:
  /// `parameters`: the parameter names of each waveform shape, in operand
  /// order; `amplitudes`: the shapes with an overall amplitude.
  ControllerObjects(nb::handle parameters, nb::handle amplitudes)
      : keys(sharedKeys()) {
    for (nb::handle shape : parameters) {
      nb::object names = parameters[shape];
      Shape &info = shapes[nb::cast<std::string>(shape)];
      info.amplitude = PySequence_Contains(amplitudes.ptr(), shape.ptr()) == 1;
      for (nb::handle name : names) {
        auto text = nb::cast<std::string>(name);
        int index = static_cast<int>(info.names.size());
        if (text == "amplitude")
          info.real = index;
        else if (text == "amplitude_imag")
          info.imag = index;
        else if (text == "factor")
          info.factor = index;
        info.names.push_back(nb::borrow(name));
      }
    }
  }

  nb::list lines(const std::vector<std::tuple<std::string, int64_t>> &lines) {
    nb::list out = list(lines.size());
    for (size_t i = 0; i < lines.size(); ++i) {
      nb::object line = dict();
      put(line, keys.line, integer(static_cast<int64_t>(i)));
      put(line, keys.role, string(std::get<0>(lines[i])));
      put(line, keys.qudit, integer(std::get<1>(lines[i])));
      set(out, i, std::move(line));
    }
    return out;
  }

  nb::list events(const ControllerEventWalk &walk) {
    // Nothing built here is garbage until it is returned: a collection now
    // would only walk the heap.
    CollectorPause pause;
    this->walk = &walk;
    const std::vector<int64_t> *segments =
        walk.segmentWalk ? &walk.segments : nullptr;
    nb::list out = list(walk.result.size());
    auto known = walk.known.begin();
    for (size_t i = 0; i < walk.result.size(); ++i) {
      const ControllerEventWalk::Known *extra = nullptr;
      if (known != walk.known.end() && known->event == static_cast<int64_t>(i))
        extra = &*known++;
      set(out, i, event(i, walk.result[i], extra, segments));
    }
    return out;
  }

private:
  struct CollectorPause {
    int enabled = PyGC_Disable();
    ~CollectorPause() {
      if (enabled)
        PyGC_Enable();
    }
  };

  struct Shape {
    std::vector<nb::object> names;
    int real = -1, imag = -1, factor = -1;
    bool amplitude = false;
  };
  llvm::StringMap<Shape> shapes;
  llvm::StringMap<nb::object> strings;
  llvm::DenseMap<uint64_t, nb::object> floats;
  const ControllerEventWalk *walk = nullptr;
  /// The kernel's number of each readout and acquisition of the program
  /// (pulse::measurementNumbers), made at the first probe.
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> measured;

  static nb::object key(const char *text) {
    return check(PyUnicode_InternFromString(text));
  }
  struct Keys {
    nb::object amplitude = key("amplitude"), answer = key("answer"),
               answers = key("answers"), arm = key("arm"),
               branch = key("branch"), conditions = key("conditions"),
               constant = key("const"), controller = key("controller"),
               duration = key("duration_cycles"), end = key("end_cycles"),
               segment = key("segment"), frameUpdates = key("frame_updates"),
               frequency = key("frequency_hz"), function = key("function"),
               id = key("id"), im = key("im"), index = key("index"),
               iteration = key("iteration"), kind = key("kind"),
               length = key("length"), line = key("line"), lines = key("lines"),
               link = key("link"), maxCycles = key("max_cycles"),
               measurements = key("measurements"),
               minCycles = key("min_cycles"), name = key("name"),
               of = key("of"), op = key("op"), operands = key("operands"),
               params = key("params"), phase = key("phase_rad"),
               phaseOffset = key("phase_offset_rad"), qudit = key("qudit"),
               re = key("re"), readout = key("readout"),
               readouts = key("readouts"), result = key("result"),
               role = key("role"), runtime = key("runtime"),
               samples = key("samples"), shape = key("shape"),
               start = key("start_cycles"), term = key("term"),
               table = key("terms"), test = key("test"),
               timeout = key("timeout_ns"), tone = key("tone"),
               type = key("type"), unknown = key("unknown"),
               value = key("value"), values = key("values"), wait = key("wait"),
               waveform = key("waveform");
    using Expression = ControllerExpressions::Expression;
    std::array<nb::object, Expression::Terms> terms;
    std::array<nb::object, Expression::Types> types;

    Keys() {
      for (size_t i = 0; i < terms.size(); ++i)
        terms[i] = key(Expression::names[i]);
      for (size_t i = 0; i < types.size(); ++i)
        types[i] = key(Expression::typeNames[i]);
    }
  };
  /// Interned once, for the life of the process.
  static const Keys &sharedKeys() {
    static const Keys *keys = new Keys();
    return *keys;
  }
  const Keys &keys;

  static nb::object check(PyObject *object) {
    if (!object)
      throw nb::python_error();
    return nb::steal(object);
  }
  static nb::object dict() { return check(PyDict_New()); }
  static nb::list list(size_t size) {
    return nb::steal<nb::list>(
        check(PyList_New(static_cast<Py_ssize_t>(size))).release());
  }
  static void put(nb::handle dict, nb::handle key, nb::handle value) {
    if (PyDict_SetItem(dict.ptr(), key.ptr(), value.ptr()) != 0)
      throw nb::python_error();
  }
  static void set(nb::handle list, size_t index, nb::object value) {
    if (PyList_SetItem(list.ptr(), static_cast<Py_ssize_t>(index),
                       value.release().ptr()) != 0)
      throw nb::python_error();
  }
  static nb::object integer(int64_t value) {
    return check(PyLong_FromLongLong(value));
  }
  /// A float, one object per value: an export repeats few numbers many
  /// times.
  nb::object real(double value) {
    auto bits = std::bit_cast<uint64_t>(value);
    // Two NaNs are the map's own empty and erased keys.
    if (bits >= llvm::DenseMapInfo<uint64_t>::getTombstoneKey())
      return check(PyFloat_FromDouble(value));
    auto [it, inserted] = floats.try_emplace(bits);
    if (inserted)
      it->second = check(PyFloat_FromDouble(value));
    return it->second;
  }
  /// A number, None where it is NaN.
  nb::object number(double value) {
    return std::isnan(value) ? nb::none() : real(value);
  }
  /// A number as the JSON text "%.17g" of it reads back.
  nb::object textNumber(double value) {
    if (std::isfinite(value) && value == std::trunc(value) &&
        std::fabs(value) < 1e17)
      return integer(static_cast<int64_t>(value));
    return real(value);
  }
  static nb::object optional(std::optional<int64_t> value) {
    return value ? integer(*value) : nb::none();
  }
  static nb::object integers(const std::vector<int64_t> &values) {
    nb::list out = list(values.size());
    for (size_t i = 0; i < values.size(); ++i)
      set(out, i, integer(values[i]));
    return out;
  }
  nb::object string(llvm::StringRef text) {
    auto [it, inserted] = strings.try_emplace(text);
    if (inserted)
      it->second = check(PyUnicode_FromStringAndSize(
          text.data(), static_cast<Py_ssize_t>(text.size())));
    return it->second;
  }

  /// A branch an event lies in, keys in the order of the event's conditions,
  /// else (for a frame change's) sorted.
  nb::object condition(const ControllerEventWalk::Condition &condition,
                       bool sorted) {
    const auto &[id, arm, readouts, answers, test] = condition;
    nb::object out = dict();
    if (sorted) {
      put(out, keys.answers, integers(answers));
      put(out, keys.arm, nb::bool_(arm != 0));
      put(out, keys.branch, integer(id));
      put(out, keys.readouts, integers(readouts));
    } else {
      put(out, keys.branch, integer(id));
      put(out, keys.arm, nb::bool_(arm != 0));
      put(out, keys.readouts, integers(readouts));
      put(out, keys.answers, integers(answers));
    }
    put(out, keys.test, string(test));
    // In a program that holds a probe: the windows (and readouts) it reads,
    // by the kernel's numbers of them, as detail()'s conditions name them.
    if (!walk->measurementsOfBranch.empty()) [[unlikely]] {
      auto found = walk->measurementsOfBranch.find(id);
      if (found != walk->measurementsOfBranch.end())
        put(out, key("measurements"), integers(found->second));
    }
    return out;
  }

  nb::object conditions(const std::vector<ControllerEventWalk::Condition> &all,
                        bool sorted) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i)
      set(out, i, condition(all[i], sorted));
    return out;
  }

  nb::object expression(int32_t index) {
    using Expression = ControllerEventWalk::Expression;
    return walk->written(
        index, [&](int32_t at) { return leaf(at); },
        [&](int n) {
          nb::object out = dict();
          put(out, keys.term, integer(n));
          return out;
        },
        [&](const Expression &e, nb::handle of, nb::handle table) {
          nb::object out = dict();
          if (table.is_valid())
            put(out, keys.table, table);
          put(out, keys.op, keys.terms[e.term]);
          put(out, keys.type, keys.types[e.type]);
          put(out, keys.of, of);
          return out;
        });
  }

  /// What is no term of an expression.
  nb::object leaf(int32_t index) {
    using Expression = ControllerEventWalk::Expression;
    const Expression &e = walk->expressions[index];
    if (e.kind == Expression::Number)
      return textNumber(e.number);
    nb::object out = dict();
    switch (e.kind) {
    case Expression::Constant:
      if (e.type == Expression::Bool)
        put(out, keys.constant, nb::bool_(e.number != 0.0));
      else
        put(out, keys.constant, textNumber(e.number));
      break;
    case Expression::Unknown:
      put(out, keys.unknown, string(e.name));
      break;
    case Expression::Readout:
      put(out, keys.readout, integer(e.event));
      break;
    case Expression::Answer:
      put(out, keys.answer, integer(e.event));
      put(out, keys.result, integer(e.result));
      break;
    default:
      break;
    }
    return out;
  }

  /// The names of a node's numbers, if its shape names them all.
  const Shape *named(llvm::StringRef shape, size_t numbers) const {
    auto found = shapes.find(shape);
    if (found == shapes.end() || found->second.names.size() != numbers)
      return nullptr;
    return &found->second;
  }

  /// The waveform expression from node `index` down, with the operands
  /// computed at run time (`runtime`, sorted) on their nodes.
  nb::object
  tree(const std::vector<ControllerEventWalk::WaveformNode> &nodes,
       int64_t index,
       llvm::ArrayRef<std::tuple<int64_t, int64_t, int32_t>> runtime) {
    const auto &[name, numbers, children] = nodes[index];
    auto [shape, custom] = llvm::StringRef(name).split(':');
    nb::object node = dict();
    put(node, keys.shape, string(shape));
    if (!custom.empty())
      put(node, keys.name, string(custom));
    const Shape *names = named(shape, numbers.size());
    if (shape == "custom_samples") {
      nb::list samples = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(samples, i, real(numbers[i]));
      put(node, keys.samples, samples);
    } else if (names) {
      nb::object params = dict();
      for (size_t i = 0; i < numbers.size(); ++i)
        put(params, names->names[i], number(numbers[i]));
      put(node, keys.params, params);
    } else if (!numbers.empty()) {
      nb::list values = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(values, i, number(numbers[i]));
      put(node, keys.values, values);
    }
    if (!children.empty()) {
      nb::list of = list(children.size());
      for (size_t i = 0; i < children.size(); ++i)
        set(of, i, tree(nodes, children[i], runtime));
      put(node, keys.of, of);
    }
    nb::object computed;
    for (const auto &[at, operand, expr] : runtime) {
      if (at != index)
        continue;
      if (!computed)
        computed = dict();
      put(computed,
          names ? nb::handle(names->names[operand])
                : nb::handle(string(std::to_string(operand))),
          expression(expr));
    }
    if (computed)
      put(node, keys.runtime, computed);
    return node;
  }

  /// The overall complex amplitude of node `index`, through scale and neg,
  /// in Python's complex arithmetic; None where it is unknown.
  nb::object
  amplitude(const std::vector<ControllerEventWalk::WaveformNode> &nodes,
            int64_t index) {
    const auto &[name, numbers, children] = nodes[index];
    llvm::StringRef shape = llvm::StringRef(name).split(':').first;
    const Shape *names = named(shape, numbers.size());
    if (shape == "scale" || shape == "neg") {
      if (children.empty())
        return nb::none();
      nb::object inner = amplitude(nodes, children[0]);
      if (inner.is_none())
        return inner;
      if (shape == "neg")
        return check(PyNumber_Negative(inner.ptr()));
      if (!names || names->factor < 0 || std::isnan(numbers[names->factor]))
        return nb::none();
      return check(
          PyNumber_Multiply(inner.ptr(), real(numbers[names->factor]).ptr()));
    }
    if (shape == "custom_samples") {
      if (numbers.empty())
        return nb::none();
      double peak = numbers[0];
      for (double sample : numbers)
        if (std::fabs(sample) > std::fabs(peak))
          peak = sample;
      return check(PyComplex_FromDoubles(peak, 0.0));
    }
    if (!names || !names->amplitude || names->real < 0)
      return nb::none();
    double re = numbers[names->real];
    double im = names->imag < 0 ? 0.0 : numbers[names->imag];
    if (std::isnan(re) || std::isnan(im))
      return nb::none();
    return check(PyComplex_FromDoubles(re, im));
  }

  nb::object
  frameUpdates(const std::vector<ControllerEventWalk::FrameUpdate> &all) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
      const auto &update = all[i];
      nb::object item = dict();
      put(item, keys.conditions, conditions(update.conditions, true));
      put(item, keys.id, integer(static_cast<int64_t>(update.seq)));
      put(item, keys.op, string(update.op));
      put(item, keys.value, expression(update.value));
      set(out, i, std::move(item));
    }
    return out;
  }

  /// The acquisitions anchored to the probe of event `index`, in the order
  /// of the kernel's numbers of them: each that number (`index`, as
  /// SimulationResult.measurements names it), its offset and window length
  /// in cycles, its weights as a waveform tree, and its discriminator's rows
  /// (a, b, c) per level.
  nb::object acquisitions(size_t index) {
    nb::list out;
    auto found = walk->probes.find(static_cast<int64_t>(index));
    if (found == walk->probes.end())
      return out;
    auto probe = mlir::cast<pulse::ProbeOp>(found->second);
    if (!measured) {
      mlir::Operation *scope = probe;
      while (scope->getParentOp())
        scope = scope->getParentOp();
      measured = pulse::measurementNumbers(scope);
    }
    llvm::SmallVector<std::pair<int64_t, pulse::AcquireOp>, 2> anchored;
    for (mlir::Operation *user : probe.getProbe().getUsers())
      if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user))
        anchored.push_back({measured->lookup(acquire), acquire});
    llvm::sort(anchored,
               [](const auto &a, const auto &b) { return a.first < b.first; });
    for (auto [measurement, acquire] : anchored) {
      nb::object entry = dict();
      put(entry, key("index"), integer(measurement));
      std::optional<int64_t> from = acquire.getWindowStartCycles();
      std::optional<int64_t> to = acquire.getWindowEndCycles();
      put(entry, key("offset_cycles"), from ? integer(*from) : nb::none());
      put(entry, key("window_cycles"),
          from && to ? integer(*to - *from) : nb::none());
      std::vector<ControllerEventWalk::WaveformNode> nodes;
      ControllerEventWalk::waveform(acquire.getWeights(), nodes);
      put(entry, key("weights"),
          tree(nodes, static_cast<int64_t>(nodes.size()) - 1, {}));
      nb::list rows;
      mlir::OperandRange levels = acquire.getLevels();
      for (size_t row = 0; row + 2 < levels.size(); row += 3) {
        nb::list numbers;
        for (size_t k = 0; k < 3; ++k)
          numbers.append(
              number(ControllerExpressions::numberOf(levels[row + k])));
        rows.append(nb::tuple(numbers));
      }
      put(entry, key("levels"), rows);
      out.append(entry);
    }
    return out;
  }

  nb::object event(size_t index, const ControllerEventWalk::Event &item,
                   const ControllerEventWalk::Known *extra,
                   const std::vector<int64_t> *segments) {
    const auto &[kind, line, qudit, start, duration, iteration, nodes,
                 frequency, phase, branches, joined, refs, callee, mode,
                 timeout] = item;
    bool sync = kind == "sync";
    bool call = kind == "submit" || kind == "answer";
    nb::object event = dict();
    put(event, keys.index, integer(static_cast<int64_t>(index)));
    put(event, keys.kind, string(kind));
    put(event, keys.line, sync ? nb::none() : integer(line));
    put(event, keys.qudit, sync ? nb::none() : integer(call ? -1 : qudit));
    put(event, keys.start, optional(start));
    put(event, keys.duration, optional(duration));
    put(event, keys.end,
        start && duration ? integer(*start + *duration) : nb::none());
    put(event, keys.iteration, integers(iteration));
    put(event, keys.segment,
        integer(segments && start ? (*segments)[index] : 0));
    put(event, keys.conditions, conditions(branches, false));
    if (kind == "probe") [[unlikely]]
      put(event, key("acquisitions"), acquisitions(index));
    if (kind == "drive" || kind == "readout" || kind == "probe") {
      llvm::ArrayRef<std::tuple<int64_t, int64_t, int32_t>> runtime;
      std::vector<std::tuple<int64_t, int64_t, int32_t>> sortedRuntime;
      if (extra && !extra->waveform.empty()) {
        sortedRuntime = extra->waveform;
        llvm::stable_sort(sortedRuntime, [](const auto &a, const auto &b) {
          return std::make_pair(std::get<0>(a), std::get<1>(a)) <
                 std::make_pair(std::get<0>(b), std::get<1>(b));
        });
        runtime = sortedRuntime;
      }
      int64_t root = static_cast<int64_t>(nodes.size()) - 1;
      put(event, keys.waveform,
          nodes.empty() ? nb::none() : tree(nodes, root, runtime));
      nb::object overall = nodes.empty() ? nb::none() : amplitude(nodes, root);
      if (overall.is_none()) {
        put(event, keys.amplitude, overall);
      } else {
        nb::object parts = dict();
        put(parts, keys.re, real(PyComplex_RealAsDouble(overall.ptr())));
        put(parts, keys.im, real(PyComplex_ImagAsDouble(overall.ptr())));
        put(event, keys.amplitude, parts);
      }
      put(event, keys.frequency, number(frequency));
      put(event, keys.phase, number(phase));
    } else if (sync) {
      put(event, keys.lines, integers(joined));
    } else if (call) {
      put(event, keys.link, integer(line));
      if (qudit >= 0)
        put(event, keys.controller, integer(qudit));
      put(event, keys.function, string(callee));
      if (kind == "submit") {
        put(event, keys.measurements, integers(refs));
      } else {
        put(event, keys.wait, string(mode));
        put(event, keys.timeout, number(timeout));
      }
    }
    if (!extra)
      return event;
    if (extra->tone >= 0) {
      put(event, keys.tone, integer(extra->tone));
      put(event, keys.frameUpdates, frameUpdates(extra->updates));
      if (extra->offset)
        put(event, keys.phaseOffset, textNumber(*extra->offset));
    }
    if (extra->length >= 0) {
      put(event, keys.length, expression(extra->length));
      put(event, keys.minCycles, optional(extra->minCycles));
      put(event, keys.maxCycles, optional(extra->maxCycles));
    }
    if (extra->operands) {
      nb::list operands = list(extra->operands->size());
      for (size_t i = 0; i < extra->operands->size(); ++i)
        set(operands, i, expression((*extra->operands)[i]));
      put(event, keys.operands, operands);
    }
    return event;
  }
};

/// The carrier of each runtime-qudit slot of a specialization, and the
/// device's frequencies by carrier (0-1, and of readout lines' tones), which
/// the caller keeps alive.
struct Slots {
  std::vector<int64_t> carriers;
  const double *frequencies = nullptr;
  size_t count = 0;
  const double *readoutFrequencies = nullptr;
  size_t readoutCount = 0;
};
#include "ControllerProgram.h"

/// Raises UnsupportedError: a program that moves qudits has no export.
/// Formats /1 and /2 have no event for a move; a backend reads the moves
/// from the scheduled program's tree.
[[noreturn]] static void refuseMoves() {
  nb::object error =
      nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
  PyErr_SetString(error.ptr(),
                  "cannot export the program: it moves qudits (move() on a "
                  "move line), and the export formats /1 and /2 have no event "
                  "for a move; the program compiles, is scheduled and checked, "
                  "and a backend reads its moves from its scheduled tree");
  throw nb::python_error();
}

/// Raises UnsupportedError if `walk` played or changed a tone of a
/// transition of a qudit with a carrier per transition: an export gives a
/// tone its frequency alone, as an offset from its line's qudit's carrier,
/// and cannot say which transition's carrier such a tone is an offset from.
LLVM_ATTRIBUTE_NOINLINE static void
refuseTransitionTones(const ControllerWalk &walk) {
  for (const auto &entry : walk.frames) {
    mlir::Operation *root = entry.first;
    auto transition = root ? root->getAttrOfType<mlir::DenseI64ArrayAttr>(
                                 pulse::kTransitionAttr)
                           : mlir::DenseI64ArrayAttr();
    if (!transition || transition.size() != 2)
      continue;
    std::string pair = "(" + std::to_string(transition[0]) + ", " +
                       std::to_string(transition[1]) + ")";
    std::string message =
        "cannot export the program: it plays the tone of transition " + pair +
        " of a qudit with a carrier per transition (no frequency_hz and no "
        "anharmonicity_hz, three or more levels), and an exported tone has "
        "only its frequency, an offset from its line's carrier, which does "
        "not say which transition's carrier it is; a program that plays only "
        "line.tone, the (0, 1) transition's, exports, and simulate() runs "
        "this one";
    nb::object error =
        nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
    PyErr_SetString(error.ptr(), message.c_str());
    throw nb::python_error();
  }
}

// -----------------------------------------------------------------------
// Simulation windows
// -----------------------------------------------------------------------
// A path through a program with classical calls is simulated by binding
// each answer and scheduling the program again. In a program whose lines
// share one timeline, a run-time wait (a variable wait, or a blocking wait)
// holds back every line: nothing after it starts before it ends, nothing
// before it ends later, and it keeps the time the ops before it give it.
// So from such a wait on, the schedule is that of the rest of the program
// scheduled alone and moved to start where the wait ends, and up to the
// next one whose length is not bound yet it is that of the program cut
// there. A window is that part: the top-level ops of the unrolled program
// between two such waits, after the allocations, lines and links, with the
// answers it reads from before it as constants and each tone's frame where
// it starts. Binding an answer on a path schedules only its window, so a
// long loop of calls costs the same per answer at any length.

/// What windows are cut from: the unrolled simulation module, scheduled,
/// before any answer is bound, and where each window may start and end.
struct SimulationProgram {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  /// The top-level ops of main, its terminator excluded.
  llvm::SmallVector<mlir::Operation *> ops;
  /// The readouts and calls, in walk order, before each top-level op (one
  /// more entry than ops).
  std::vector<int64_t> readoutsBefore, submitsBefore;
  /// The top-level op each call is in, by call index.
  std::vector<int64_t> submitAt;
  /// The call each classical.wait takes the answer of.
  llvm::DenseMap<mlir::Operation *, int64_t> callOfWait;
  /// Allocations, lines and links: every window starts with them, in this
  /// order, so lines are numbered as in the program.
  llvm::SmallVector<int64_t> roots;
  /// The op each top-level line, tone or link value continues, and those ops.
  llvm::DenseMap<mlir::Value, mlir::Operation *> rootOf;
  llvm::DenseSet<mlir::Operation *> rootOps;
  /// Top-level run-time waits, with the calls whose answers their length
  /// depends on.
  std::map<int64_t, llvm::SmallVector<int64_t, 1>> barriers;
  /// Barriers a call is in flight across, and barriers some value a window
  /// cannot start with crosses.
  llvm::DenseSet<int64_t> crossedByCall, crossed;
  llvm::DenseMap<mlir::Operation *, int64_t> position;
  bool eligible = false;
};

static bool isThreadedType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, classical::LinkType, pulse::MoveLineType>(
      type);
}

static bool isReadoutOp(mlir::Operation *op) {
  return mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) ||
         op->getName().getStringRef() == "pulse.iq_acquire";
}

/// The windows of `source`, a simulation module before any answer is
/// bound; not eligible where a cut could change its schedule.
static std::shared_ptr<const SimulationProgram>
simulationProgram(mlir::ModuleOp source) {
  auto program = std::make_shared<SimulationProgram>();
  program->module = mlir::OwningOpRef<mlir::ModuleOp>(source.clone());
  mlir::ModuleOp module = *program->module;
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || !main.getBody().hasOneBlock() || main.getNumArguments() != 0 ||
      main.getBody().front().getTerminator()->getNumOperands() != 0 ||
      main->hasAttr("pulse.selected_values"))
    return program;
  // Grids, several controllers and line delays place lines apart from the
  // time a wait ends; a program budget is of the whole shot.
  pulse::ClockAttributes clocks(module);
  if (pulse::LineGrid(clocks).enabled() ||
      (clocks.system && clocks.system.getControllers().size() > 1) ||
      clocks.delayed() || pulse::programBudget(module) ||
      module->hasAttr("pulse.program_limits") ||
      pulse::persistentFrames(module) || pulse::blocksOnCalls(module))
    return program;
  mlir::WalkResult unsupported = main.walk([](mlir::Operation *op) {
    if (mlir::isa<pulse::ScheduleBlockOp>(op) ||
        op->hasAttr(classical::kTimelineAttr) ||
        op->hasAttr("classical.bound") || op->hasAttr("classical.answers"))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  if (unsupported.wasInterrupted())
    return program;

  mlir::Block &body = main.getBody().front();
  for (mlir::Operation &op : body.without_terminator()) {
    program->position[&op] = static_cast<int64_t>(program->ops.size());
    program->ops.push_back(&op);
  }
  const int64_t count = static_cast<int64_t>(program->ops.size());
  auto topOf = [&](mlir::Operation *op) -> int64_t {
    while (op && op->getBlock() != &body)
      op = op->getParentOp();
    return op ? program->position.lookup(op) : -1;
  };

  // Readouts and calls in the walk order the module's own numbering uses.
  llvm::DenseMap<mlir::Operation *, int64_t> callIndex;
  program->readoutsBefore.assign(count + 1, 0);
  program->submitsBefore.assign(count + 1, 0);
  for (int64_t i = 0; i < count; ++i) {
    int64_t readouts = 0;
    program->ops[i]->walk([&](mlir::Operation *op) {
      if (isReadoutOp(op))
        ++readouts;
      else if (mlir::isa<classical::SubmitOp>(op)) {
        callIndex[op] = static_cast<int64_t>(program->submitAt.size());
        program->submitAt.push_back(i);
      }
    });
    program->readoutsBefore[i + 1] = program->readoutsBefore[i] + readouts;
    program->submitsBefore[i + 1] =
        static_cast<int64_t>(program->submitAt.size());
  }
  bool unknownFuture = false;
  main.walk([&](classical::WaitOp wait) {
    auto submit = wait.getFuture().getDefiningOp<classical::SubmitOp>();
    if (!submit) {
      unknownFuture = true;
      return;
    }
    program->callOfWait[wait] = callIndex.lookup(submit);
  });
  if (unknownFuture)
    return program;

  // The op each line, tone and link continues.
  for (int64_t i = 0; i < count; ++i) {
    mlir::Operation *op = program->ops[i];
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::QuditAllocOp>(op) ||
        op->getName().getStringRef() == "classical.get_link")
      program->roots.push_back(i);
    for (mlir::Value result : op->getResults()) {
      if (!isThreadedType(result.getType()))
        continue;
      llvm::SmallVector<mlir::Value, 8> chain;
      mlir::Operation *root = nullptr;
      mlir::Value current = result;
      while (true) {
        auto known = program->rootOf.find(current);
        if (known != program->rootOf.end()) {
          root = known->second;
          break;
        }
        chain.push_back(current);
        mlir::Value previous = pulse::linearPredecessor(current);
        if (!previous) {
          root = current.getDefiningOp();
          break;
        }
        current = previous;
      }
      if (root && root->getBlock() != &body)
        root = nullptr;
      for (mlir::Value value : chain)
        program->rootOf[value] = root;
      if (root)
        program->rootOps.insert(root);
    }
  }

  // Run-time waits and the calls their length depends on.
  for (int64_t i = 0; i < count; ++i) {
    mlir::Operation *op = program->ops[i];
    llvm::SmallVector<int64_t, 1> calls;
    if (mlir::isa<classical::WaitOp>(op) && op->hasAttr("classical.blocking")) {
      calls.push_back(program->callOfWait.lookup(op));
    } else if (mlir::isa<pulse::WaitOp>(op) &&
               op->hasAttr("classical.variable")) {
      llvm::SmallVector<mlir::Value> work{op->getOperand(1)};
      llvm::DenseSet<mlir::Value> seen;
      bool known = true;
      while (!work.empty() && known) {
        mlir::Value value = work.pop_back_val();
        if (!seen.insert(value).second)
          continue;
        mlir::Operation *def = value.getDefiningOp();
        if (!def || def->getNumRegions() != 0) {
          known = false;
          break;
        }
        if (mlir::isa<classical::WaitOp>(def)) {
          calls.push_back(program->callOfWait.lookup(def));
          continue;
        }
        work.append(def->getOperands().begin(), def->getOperands().end());
      }
      if (!known)
        continue;
    } else {
      continue;
    }
    program->barriers[i] = std::move(calls);
  }

  // What crosses each top-level position: a call in flight, or a value a
  // window starting after it could not be given.
  std::vector<int64_t> calls(count + 1, 0), values(count + 1, 0);
  auto across = [&](std::vector<int64_t> &marks, int64_t from, int64_t to) {
    if (from < to) {
      ++marks[from];
      --marks[to];
    }
  };
  main.walk([&](classical::SubmitOp submit) {
    int64_t from = topOf(submit), to = from;
    for (classical::WaitOp wait : classical::waitsOf(submit))
      to = std::max(to, topOf(wait));
    across(calls, from, to);
  });
  llvm::DenseMap<mlir::Value, bool> importable;
  std::function<bool(mlir::Value)> canImport = [&](mlir::Value value) {
    auto known = importable.find(value);
    if (known != importable.end())
      return known->second;
    bool can = false;
    mlir::Operation *def = value.getDefiningOp();
    mlir::Type type = value.getType();
    if (!def) {
      can = false;
    } else if (isThreadedType(type)) {
      can = program->rootOf.lookup(value) != nullptr;
    } else if (mlir::isa<classical::WaitOp>(def)) {
      // Bound by the time a window starts after it, as a constant.
      can = type.isF64() || type.isSignlessInteger(64);
    } else if (def->getNumRegions() == 0 && !isReadoutOp(def) &&
               !mlir::isa<classical::SubmitOp>(def) &&
               !mlir::isa<pulse::MeasurementType>(type) &&
               !pulse::isClassicalType(type) &&
               llvm::none_of(def->getOperandTypes(), isThreadedType)) {
      // Computed from constants and answers alone (not from where a line
      // stands, as pulse.get_current_time is).
      can = llvm::all_of(def->getOperands(), canImport);
    }
    importable[value] = can;
    return can;
  };
  for (int64_t i = 0; i < count; ++i)
    for (mlir::Value result : program->ops[i]->getResults()) {
      int64_t last = i;
      for (mlir::Operation *user : result.getUsers())
        last = std::max(last, topOf(user));
      if (last > i && !canImport(result))
        across(values, i, last);
    }
  int64_t inFlight = 0, unimportable = 0;
  for (int64_t i = 0; i < count; ++i) {
    inFlight += calls[i];
    unimportable += values[i];
    if (inFlight > 0)
      program->crossedByCall.insert(i);
    if (unimportable > 0)
      program->crossed.insert(i);
  }
  program->eligible = true;
  return program;
}

/// Answers a window no longer holds the calls of, newest first: what a
/// later window reads from before it.
struct RetiredAnswer {
  int64_t call;
  std::vector<double> values;
  std::shared_ptr<const RetiredAnswer> next;
};

// -----------------------------------------------------------------------
// PulseModule: opaque handle around an in-memory mlir::ModuleOp
// -----------------------------------------------------------------------
// The wrapper owns the MLIRContext and the ModuleOp; run_passes() looks
// passes up by their cudaq-pulse-opt names.
class PulseModule {
public:
  PulseModule(std::shared_ptr<mlir::MLIRContext> ctx,
              mlir::OwningOpRef<mlir::ModuleOp> mod)
      : ctx_(std::move(ctx)), module_(std::move(mod)),
        lock_(std::make_shared<std::recursive_mutex>()) {}

  /// Whether the module says it holds a coupling line: asked of the module
  /// the first time, then kept (see saysCouplingLines_). The caller holds
  /// the module's lock.
  [[gnu::always_inline]] bool saysCouplingLines() {
    // No context of the process has registered coupling lines: no module
    // holds one, and nothing is asked (pulse::couplingLinesRegistered).
    if (!__atomic_load_n(&pulse::couplingLinesRegistered, __ATOMIC_RELAXED))
        [[likely]]
      return false;
    return askedCouplingLines();
  }

  /// Whether the module takes a move line (pulse.moves). Only a context
  /// that registers coupling lines registers move lines, so until one has,
  /// nothing is asked of the module.
  [[gnu::always_inline]] bool takesMoveLine() {
    if (!__atomic_load_n(&pulse::couplingLinesRegistered, __ATOMIC_RELAXED))
        [[likely]]
      return false;
    return (*module_)->hasAttr("pulse.moves");
  }

  [[gnu::noinline, gnu::cold]] bool askedCouplingLines() {
    if (saysCouplingLines_ < 0)
      __atomic_store_n(&saysCouplingLines_,
                       pulse::saysCouplingLines(*module_) ? 1 : 0,
                       __ATOMIC_RELAXED);
    return saysCouplingLines_ != 0;
  }

  std::string print() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (sortOnPrint_) [[unlikely]]
      sortedForText();
    std::string result;
    llvm::raw_string_ostream os(result);
    mlir::OpPrintingFlags flags;
    // The printer verifies a module first, to print an invalid one in the
    // generic form; one verified since it last changed is valid.
    if (verified_ == version_.load()) {
      if (verifyEverything() && mlir::failed(mlir::verify(*module_)))
        throw std::runtime_error(
            "print: a module noted as verified does not verify");
      flags.assumeVerified();
    }
    module_->print(os, flags);
    return result;
  }

  /// Run the passes named in `pipeline`, in order: each entry is a pass as
  /// cudaq-pulse-opt names it, with its options in braces, or several
  /// separated by commas. A pass that runs on functions runs on each
  /// function of the module. Pattern passes in a row (pulse-fold-constants,
  /// pulse-remove-unused, pulse-merge-waits, pulse-simplify-control-flow,
  /// pulse-fold-phases, pulse-fuse-pulses) run as one rewrite with all their
  /// patterns: one walk of the module, to where none of them applies.
  void run_passes(const std::vector<std::string> &pipeline) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    changed();
    std::unique_ptr<mlir::PassManager> passes =
        ContextStore::takePipeline(ctx_.get(), pipeline);
    bool build = !passes;
    if (build)
      passes = std::make_unique<mlir::PassManager>(
          ctx_.get(), mlir::ModuleOp::getOperationName(),
          mlir::OpPassManager::Nesting::Implicit);
    mlir::PassManager &pm = *passes;
    llvm::SmallVector<const pulse::RewriteStage *, 4> stages;
    auto flush = [&] {
      if (build && !stages.empty())
        pm.addNestedPass<mlir::func::FuncOp>(
            pulse::createPulseRewritePass(stages));
      stages.clear();
    };
    for (const std::string &entry : pipeline)
      for (llvm::StringRef pass : splitPipeline(entry)) {
        auto [name, options] = pass.split('{');
        if (const pulse::RewriteStage *stage = pulse::findRewriteStage(name);
            stage && options.empty()) {
          if (!llvm::is_contained(stages, stage))
            stages.push_back(stage);
          if (stage->onBinding && !llvm::is_contained(rewrites_, stage)) {
            rewrites_.push_back(stage);
            rewritePatterns_.reset();
          }
          continue;
        }
        flush();
        if (!build)
          continue;
        const mlir::PassInfo *info = lookupPass(name);
        if (!info)
          throw std::runtime_error("Unknown pass: " + name.str());
        if (mlir::failed(info->addToPipeline(
                pm, options.empty() ? options : options.drop_back(),
                [](const llvm::Twine &) { return mlir::failure(); })))
          throw std::runtime_error("Cannot add pass: " + pass.str());
      }
    flush();
    if (build)
      cudaq_pulse::requireLoadedDialects(pm, ctx_.get(), "run_passes");
    programs_.clear();
    bool verify = verifyEverything();
    runPipelineVerifyingOnce(pm, *module_, "MLIR pass pipeline failed", verify);
    if (verify)
      verified();
    ContextStore::keepPipeline(ctx_.get(), pipeline, std::move(passes));
    // A pass may have written the calls out.
    if (shape_.calls) [[unlikely]]
      noteCalls();
  }

  /// Notes whether the module holds pulse.call ops, for a module that was
  /// parsed or loaded: the compiler builds none. schedule() and
  /// event_tree() treat a module with calls apart, and read only this.
  void noteCalls() { shape_.calls = pulse::moduleHasCalls(*module_); }

  /// Whether the module plays a pulse.probe, whose pulse.acquire windows the
  /// controller exports do not carry: a backend reads it through the walk.
  /// Asked once per version of the module: an export asks it every time.
  bool holds_probes() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    uint64_t version = version_.load();
    if (probesVersion_ != version) {
      probes_ = module_
                    ->walk([](pulse::ProbeOp) {
                      return mlir::WalkResult::interrupt();
                    })
                    .wasInterrupted();
      probesVersion_ = version;
    }
    return probes_;
  }

  /// The acquisition windows of the module, read once each however many
  /// rounds its loops run: per pulse.acquire, (qudit, end, trips, shifts),
  /// the qudit of its probe's readout line, its window's end in cycles at
  /// the first round of the loops around its probe, those loops' trip
  /// counts, outermost first, and the probe's shift per round of each
  /// (None where it has none). shot_duration() counts and places windows
  /// from it.
  nb::list acquisition_windows() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    nb::list out;
    LineTracer trace;
    module_->walk([&](pulse::AcquireOp acquire) {
      mlir::Operation *probe = acquire.getAnchor();
      std::optional<int64_t> end = acquire.getWindowEndCycles();
      if (!probe || !end)
        return;
      llvm::SmallVector<int64_t, 2> trips;
      for (mlir::Operation *at = probe->getParentOp(); at;
           at = at->getParentOp())
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(at))
          trips.insert(
              trips.begin(),
              std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(0)));
      llvm::SmallVector<int64_t, 2> iteration(trips.size(), 0);
      std::optional<int64_t> start =
          line_timing::scheduledStart(probe, iteration);
      if (!start)
        return;
      nb::list shifts;
      for (int64_t &k : iteration) {
        k = 1;
        std::optional<int64_t> next =
            line_timing::scheduledStart(probe, iteration);
        k = 0;
        shifts.append(next ? nb::cast(*next - *start) : nb::none());
      }
      mlir::Operation *allocation = trace(probe->getOperand(0));
      int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
      std::optional<int64_t> at = checkedAdd(*start, *end);
      if (!at)
        throw std::overflow_error(
            "an acquisition window ends past the cycles a program can count");
      out.append(nb::make_tuple(
          qudit, *at,
          nb::cast(std::vector<int64_t>(trips.begin(), trips.end())), shifts));
    });
    return out;
  }

  /// Mark the frame changes of this scheduled module that some path leaves
  /// to no drive or readout, as pulse-frame-changes does, each change
  /// staying where it is: for a module another compiler scheduled, whose
  /// own marks are not read.
  void mark_frame_updates() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (pulse::markFrameUpdates(*module_)) {
      changed();
      programs_.clear();
    }
  }

  /// Apply the line delays of this module's control system to the schedule
  /// of a function the loader gave as scheduled (loader::applyLineDelays),
  /// then place its tone changes again as pulse-frame-changes places a
  /// compiled program's after the delays (`readoutLatency`: the schedule's).
  void apply_line_delays(int64_t readoutLatency) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!cudaq_pulse::loader::applyLineDelays(*module_))
      return;
    if (pulse::hasFrameChangeWork(*module_)) {
      mlir::PassManager pm(module_->getContext());
      pm.addPass(pulse::createPulseFrameChangesPass(readoutLatency));
      runPipeline(pm, *module_,
                  "load: placing the changes of the tones failed");
    }
    changed();
    programs_.clear();
  }

  /// The coupling lines of a loaded function bound to its qudits
  /// (loader::couplingLines): the qudits of each and whether a pulse on it
  /// is at its tone.
  std::vector<cudaq_pulse::loader::LoadedCouplingLine> coupling_lines() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto lines = cudaq_pulse::loader::couplingLines(*module_);
    // What the passes do not do beside a coupling line yet, refused as the
    // decoder refuses it beside one (loader::besideCouplingLines).
    if (!lines.empty())
      if (const char *why = cudaq_pulse::loader::besideCouplingLines(*module_))
        throw Unsupported(why);
    return lines;
  }

#if !PULSE_BINDINGS_COUPLED
  /// Give each coupling line of a loaded function bound to its qudits what
  /// the control system and the quantum system say of it, as compile writes
  /// it (loader::placeCouplingLines), then follow its tone as the decoder
  /// follows a kernel's: a change it cannot follow is refused as compile
  /// refuses it.
  void place_coupling_lines(
      const std::vector<cudaq_pulse::loader::CouplingLineFacts> &facts) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    cudaq_pulse::loader::placeCouplingLines(*module_, facts);
    cudaq_pulse::CoupledFailure failure;
    cudaq_pulse::followLoadedCouplingTones(*module_, failure);
    throwCoupled(failure);
    changed();
    programs_.clear();
  }
#endif

  /// Check the scheduled main function against the controllers' longest
  /// programs this module lists (pulse.program_limits), as the schedule
  /// passes check a program they schedule (pulse::checkScheduledLimits):
  /// for a function the loader gave as scheduled, or whose calls it wrote
  /// out once they were placed. `readoutLatency`: the schedule's.
  void check_program_limits(int64_t readoutLatency) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    DiagnosticCollector diagnostics(ctx_.get());
    if (mlir::failed(pulse::checkScheduledLimits(*module_, readoutLatency)))
      diagnostics.fail("pulse scheduling failed");
  }

  /// Keep the selects whose uses all set a parameter of a kind in
  /// `runtime`; run every other op that reads one in both arms of an if.
  /// Returns whether a select is kept.
  bool lower_selects(const std::vector<std::string> &runtime) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    mlir::PassManager pm(ctx_.get());
    pm.addNestedPass<mlir::func::FuncOp>(
        pulse::createPulseLowerSelectsPass(runtime));
    programs_.clear();
    calls_ = {};
    runPipeline(pm, *module_, "lowering selects failed");
    return keepsSelects();
  }

  /// This module, scheduled, with every op that reads a run-time select in
  /// both arms of an if on its condition at the time it was scheduled: each
  /// measurement path plays the values it selects. For simulation.
  PulseModule resolve_selects() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto resolve = [&](mlir::ModuleOp module) {
      auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
      mlir::PassManager pm(ctx_.get());
      pm.addNestedPass<mlir::func::FuncOp>(
          pulse::createPulseLowerSelectsPass({}));
      runPipeline(pm, *copy, "resolving selects failed");
      return copy;
    };
    PulseModule result(ctx_, resolve(*module_));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.rewrites_ = rewrites_;
    if (source_)
      result.source_ = resolve(*source_);
    return result;
  }

  /// The module and, if kept, its source before scheduling, as MLIR
  /// bytecode (the source empty if not kept), with what the builder and
  /// run_passes() noted of them: what PulseModuleBuilder::load() takes.
  std::tuple<std::string, std::string, bool, std::vector<std::string>>
  serialize() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    // A module that holds a coupling line or a move line says so in its
    // producer string, so that load() reads it into a context that
    // registers their ops.
    // So does one in a context that registers them, or loads the complex
    // dialect: it may hold a probe, an acquisition, a derivative or complex
    // numbers, which such a context registers.
    const char *producer = saysCouplingLines() || takesMoveLine() ||
                                   pulse::holdsCouplingLines(*ctx_) ||
                                   ctx_->getLoadedDialect("complex") != nullptr
                               ? cudaq_pulse::kCoupledBytecodeProducer
                               : cudaq_pulse::kBytecodeProducer;
    auto write = [producer](mlir::ModuleOp module) {
      std::string bytes;
      llvm::raw_string_ostream os(bytes);
      if (mlir::failed(mlir::writeBytecodeToFile(
              module, os, mlir::BytecodeWriterConfig(producer))))
        throw std::runtime_error("cannot write the module as bytecode");
      return bytes;
    };
    std::vector<std::string> rewrites;
    for (const pulse::RewriteStage *stage : rewrites_)
      rewrites.push_back(stage->argument.str());
    return {write(*module_), source_ ? write(*source_) : std::string(),
            runTime_, std::move(rewrites)};
  }

  std::string run_full_lowering() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (sortOnPrint_) [[unlikely]]
      sortedForText();
    if (saysCouplingLines()) [[unlikely]]
      refuseSimulatedCouplingLines(*module_);
    // Lower a copy so inspection does not consume the scheduled Pulse module;
    // callers may lower repeatedly and still execute the original artifact.
    // The copy is in a context this thread keeps for lowering: the module's
    // context is shared and has no LLVM dialect, and loading one there would
    // race with the threads working in it (ContextDialects.h).
    auto lowered = cudaq_pulse::copyForLowering(*module_, makeRegistry);
    mlir::PassManager pm(lowered->getContext());
    pm.addPass(pulse::createPulseToQOpPass());
    pm.addPass(qop::createQOpToCuDensityMatPass());
    pm.addPass(cudm::createCuDensityMatToLLVMPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createArithToLLVMConversionPass());
    pm.addPass(mlir::createConvertFuncToLLVMPass());
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());
    runPipeline(pm, *lowered, "MLIR full lowering pipeline failed");
    std::string result;
    llvm::raw_string_ostream os(result);
    lowered->print(os);
    return result;
  }

  /// Schedule the module. With `keepPlaced`, for a function the loader
  /// gave whose calls are written out: the module as the schedule passes
  /// left it, its calls placed and not yet written out (swap_placed), as a
  /// module of its own; the caller decides how long it is held.
  std::optional<PulseModule>
  schedule(const std::string &policy, int64_t maxDrives = 4,
           int64_t maxReadouts = 2, int64_t readoutLatency = 0,
           int64_t switchPenalty = 0, bool keepPlaced = false) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    changed();
    programs_.clear();
    keepSource();
    keepUnscheduled();
    std::optional<PulseModule> placed;
    if (shape_.calls) [[unlikely]] {
      // The schedule passes do not place a call under a controller's
      // longest program: in a function the loader gave, whose calls are
      // written out below, the program is checked against it once they are.
      mlir::Attribute limits;
      if (auto main = module_->lookupSymbol<mlir::func::FuncOp>("main");
          main && main->hasAttr("pulse.loaded_entry"))
        limits = (*module_)->removeAttr("pulse.program_limits");
      scheduleWithCalls(policy, maxDrives, maxReadouts, readoutLatency,
                        switchPenalty);
      verified();
      if (keepPlaced) {
        // With the limits on it, as the program this module becomes has
        // them: a module written out of it has them too.
        placed.emplace(ctx_,
                       mlir::OwningOpRef<mlir::ModuleOp>(module_->clone()));
        if (limits)
          (*placed->module_)->setAttr("pulse.program_limits", limits);
        placed->verified();
      }
      // A function the loader gave to be scheduled: its calls are written
      // out now that they are placed, and the functions they run taken
      // away (loader::writeCalls).
      if (cudaq_pulse::loader::writeCalls(ctx_.get(), *module_)) {
        changed();
        programs_.clear();
        noteCalls();
      }
      if (limits) {
        (*module_)->setAttr("pulse.program_limits", limits);
        check_program_limits(readoutLatency);
      }
      return placed;
    }
    runSchedule(*module_, true, policy, maxDrives, maxReadouts, readoutLatency,
                switchPenalty, "pulse scheduling failed");
    verified();
    noteScheduledAs(policy, maxDrives, maxReadouts, readoutLatency,
                    switchPenalty);
    return placed;
  }

  /// This module, as schedule() with keep_placed gave it (placed, its
  /// calls not yet written out), with the calls of each definition of `names`
  /// running the callee of that definition in `target`, a module read_module()
  /// read and swap_definitions() gave in the context of this one, and written
  /// out again; None where the swap could move an operation. The calls keep
  /// their places only where each callee swapped in has the timing of the
  /// one it replaces (timingOf) and no call runs a copy of that one (a copy
  /// for lengths, limits, grids or delays, named after it): the schedule
  /// passes then place every call where they placed it.
  nb::object swap_placed(PulseModule &target,
                         const std::vector<std::string> &names) {
    std::optional<PulseModule> out = [&] {
      nb::gil_scoped_release release;
      std::lock_guard<std::recursive_mutex> guard(*lock_);
      std::lock_guard<std::recursive_mutex> theirs(*target.lock_);
      return swappedPlaced(target, names);
    }();
    if (!out)
      return nb::none();
    return nb::cast(std::move(*out), nb::rv_policy::move);
  }

  std::optional<PulseModule>
  swappedPlaced(PulseModule &target, const std::vector<std::string> &names) {
    if (!target.module_ || target.ctx_ != ctx_)
      return std::nullopt;
    bool blocks = false;
    module_->walk([&](pulse::ScheduleBlockOp) {
      blocks = true;
      return mlir::WalkResult::interrupt();
    });
    if (blocks)
      return std::nullopt;
    // The callee of `name` a module holds: one function named
    // <name>.<8 hex digits>, and no copy of it.
    auto calleeIn = [](mlir::ModuleOp module, llvm::StringRef name,
                       bool copies) -> mlir::func::FuncOp {
      mlir::func::FuncOp found;
      for (auto function : module.getOps<mlir::func::FuncOp>()) {
        llvm::StringRef symbol = function.getSymName();
        if (!symbol.starts_with(name) || symbol.size() <= name.size() ||
            symbol[name.size()] != '.')
          continue;
        llvm::StringRef rest = symbol.drop_front(name.size() + 1);
        bool digest = rest.size() == 8 && llvm::all_of(rest, [](char c) {
                        return llvm::isDigit(c) || (c >= 'a' && c <= 'f');
                      });
        if (digest && !found && !function.isExternal()) {
          found = function;
          continue;
        }
        // Another callee of the name (other lines), or a copy of one.
        if (digest || copies || rest.size() > 8)
          return {};
      }
      return found;
    };
    llvm::SmallVector<std::pair<std::string, mlir::func::FuncOp>> swaps;
    for (const std::string &name : names) {
      mlir::func::FuncOp was = calleeIn(*module_, name, true);
      mlir::func::FuncOp now = calleeIn(*target.module_, name, false);
      if (!was || !now || timingOf(was) != timingOf(now))
        return std::nullopt;
      if (was.getSymName() != now.getSymName())
        swaps.push_back({was.getSymName().str(), now});
    }
    mlir::OwningOpRef<mlir::ModuleOp> module(module_->clone());
    mlir::SymbolTable symbols(*module);
    for (auto &swap : swaps) {
      // Named references, not a structured binding: clang before 16 refuses
      // a lambda that refers to a structured binding.
      const auto &was = swap.first;
      auto &now = swap.second;
      auto old = symbols.lookup<mlir::func::FuncOp>(was);
      auto fresh = mlir::cast<mlir::func::FuncOp>(now->clone());
      symbols.insert(fresh, mlir::Block::iterator(old));
      auto name = mlir::FlatSymbolRefAttr::get(ctx_.get(), fresh.getSymName());
      module->walk([&](pulse::CallOp call) {
        if (call.getCallee() == was)
          call.setCalleeAttr(name);
      });
      symbols.erase(old);
    }
    PulseModule swapped(ctx_, std::move(module));
    swapped.verified();
    // Off while the calls are written out and back on after, as schedule()
    // takes them off and puts them back.
    mlir::Attribute limits =
        (*swapped.module_)->removeAttr("pulse.program_limits");
    cudaq_pulse::loader::writeCalls(ctx_.get(), *swapped.module_);
    if (limits)
      (*swapped.module_)->setAttr("pulse.program_limits", limits);
    swapped.changed();
    swapped.noteCalls();
    return swapped;
  }

  /// What of `function` the schedule passes read to place a call of it:
  /// its type and recorded length, and each operation that takes or gives a
  /// value of the Pulse dialect other than a waveform (a line, a tone, a
  /// measurement), with its start and length and which of those values it
  /// takes and gives. What a drive plays, a tone's phase or frequency and
  /// the other values the operations read are left out.
  static std::string timingOf(mlir::func::FuncOp function) {
    std::string text;
    llvm::raw_string_ostream os(text);
    os << function.getFunctionType();
    if (auto length = function->getAttr("pulse.length_cycles"))
      os << ' ' << length;
    llvm::DenseMap<mlir::Value, int64_t> ids;
    auto timed = [](mlir::Type type) {
      return &type.getDialect() ==
                 type.getContext()->getLoadedDialect<pulse::PulseDialect>() &&
             !mlir::isa<pulse::WaveformType>(type);
    };
    for (mlir::BlockArgument argument : function.getArguments())
      ids[argument] = static_cast<int64_t>(ids.size());
    function.walk([&](mlir::Operation *op) {
      bool held = op->hasAttr("start_cycles") ||
                  llvm::any_of(op->getOperandTypes(), timed) ||
                  llvm::any_of(op->getResultTypes(), timed);
      if (!held)
        return;
      os << '\n' << op->getName();
      for (llvm::StringRef attribute :
           {"start_cycles", "duration_cycles", "pulse.min_cycles"})
        if (auto value = op->getAttr(attribute))
          os << ' ' << attribute << '=' << value;
      for (mlir::Value operand : op->getOperands())
        if (timed(operand.getType()))
          os << " %" << ids.lookup_or(operand, -1);
      for (mlir::Value result : op->getResults())
        ids[result] = static_cast<int64_t>(ids.size());
    });
    return text;
  }

  /// schedule() of a module that holds pulse.call ops: the schedule pass
  /// runs on the module, where it places each call by the function it
  /// runs; then the passes runSchedule() runs after it.
  void scheduleWithCalls(const std::string &policy, int64_t maxDrives,
                         int64_t maxReadouts, int64_t readoutLatency,
                         int64_t switchPenalty) {
    bool limits = policy == "rcp" || policy == "alap_rcp";
    if (!limits && policy != "asap" && policy != "alap")
      throw std::invalid_argument("unknown schedule policy: " + policy);
    mlir::PassManager pm(ctx_.get());
    pm.addPass(pulse::createPulseScheduleModulePass(
        limits, maxDrives, maxReadouts, readoutLatency, switchPenalty,
        policy == "alap" || policy == "alap_rcp"));
    if (classical::declaresClassicalCalls(*module_))
      pm.addPass(pulse::createPulseClassicalCheckPass(readoutLatency));
    addAfterSchedulePasses(pm, pulse::hasFrameChangeWork(*module_),
                           readoutLatency);
    runPipelineVerifyingOnce(pm, *module_, "pulse scheduling failed", true);
  }

  using Event = std::tuple<std::string, int64_t, int64_t,
                           std::optional<int64_t>, std::optional<int64_t>>;

  /// (kind, line, qubit, start_cycles, duration_cycles) for every drive,
  /// readout and wait, once per loop iteration and in program order. Both arms
  /// of a conditional are listed. Lines are numbered in allocation order. A
  /// classical call adds a "submit" and an "answer" event, whose line is the
  /// link id and whose qubit is -1. A move, and a wait on a move line, are
  /// no event of a line of a qudit: site_tree() lists them.
  std::vector<Event> events() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
#if !PULSE_BINDINGS_COUPLED
    // Asked once of the module (saysCouplingLines).
    if (saysCouplingLines()) [[unlikely]]
      return coupledEvents();
#endif
    llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<PULSE_LINE_FETCHES>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    });
    std::vector<Event> result;
    llvm::SmallVector<int64_t, 2> iteration;
    LineTracer trace;
    std::optional<AttrNames> ownNames;
    const AttrNames &names = ContextStore::names(ctx_.get(), ownNames);
    std::function<void(mlir::Block &)> collect = [&](mlir::Block &block) {
      for (mlir::Operation &op : block) {
        if (pulse::isOneOf<PULSE_LINE_PULSES>(op)) {
          requireExportedMode(&op);
          mlir::Operation *allocation = trace(op.getOperand(0));
          // A wait on a move line, which belongs to no qudit.
          if (!allocation && onMoveLine(op)) [[unlikely]]
            continue;
          int64_t line = allocation ? lineIndex.lookup(allocation) : -1;
#if PULSE_BINDINGS_COUPLED
          int64_t qubit = allocation ? eventQudit(allocation) : -1;
          result.emplace_back(eventKind(op), line, qubit,
                              line_timing::scheduledStart(&op, iteration),
                              line_timing::scheduledDuration(&op));
#else
          int64_t qubit = allocation ? pulse::quditOf(allocation) : -1;
          result.emplace_back(op.getName().stripDialect().str(), line, qubit,
                              line_timing::scheduledStart(&op, iteration),
                              line_timing::scheduledDuration(&op));
#endif
        } else if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
          // A classical call's events are on its link; they have no qudit.
          result.emplace_back(mlir::isa<classical::SubmitOp>(op) ? "submit"
                                                                 : "answer",
                              classical::intAttr(&op, names.device), -1,
                              line_timing::scheduledStart(&op, iteration),
                              line_timing::scheduledDuration(&op));
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          iteration.push_back(0);
          for (int64_t k = 0; k < trips; ++k) {
            iteration.back() = k;
            collect(*loop.getBody());
          }
          iteration.pop_back();
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              collect(nested);
        }
      }
    };
    collect(*module_->getBody());
    return result;
  }

  /// How many events event_tree(limit) lists or stands for, without making
  /// one: where event_tree(limit) is events(), the readout events() refuses
  /// is refused here, with its error. None for more events than an int64_t
  /// counts.
  /// Whether the module holds a pulse.call: what load asks of a module it
  /// reads as written, whose calls a rebind of a length times again.
  bool holds_call() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    return pulse::moduleHasCalls(*module_);
  }

  std::optional<int64_t> event_count(int64_t limit) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    // The first readout events() refuses, in the order it lists them: it
    // lists no op of a loop that runs no iteration.
    mlir::Operation *refused = nullptr;
    auto add = [](uint64_t a, uint64_t b) {
      return checkedAdd(a, b).value_or(UINT64_MAX);
    };
    std::function<uint64_t(mlir::Block &)> count =
        [&](mlir::Block &block) -> uint64_t {
      uint64_t n = 0;
      for (mlir::Operation &op : block) {
        if (auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op)) {
          if (!refused && readout.getMode() != pulse::ReadoutMode::IQ)
            refused = &op;
          n = add(n, 1);
        } else if (pulse::isOneOf<pulse::DriveOp, pulse::ProbeOp, pulse::WaitOp,
                                  classical::SubmitOp, classical::WaitOp>(op)) {
          n = add(n, 1);
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          if (trips > 0)
            n = add(n, checkedMul(static_cast<uint64_t>(trips),
                                  count(*loop.getBody()))
                           .value_or(UINT64_MAX));
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              n = add(n, count(nested));
        }
      }
      return n;
    };
    uint64_t events = count(*module_->getBody());
    if (refused && limit >= 0 &&
        (!shape_.loops || events <= static_cast<uint64_t>(limit)))
      requireExportedMode(refused);
    if (events > static_cast<uint64_t>(INT64_MAX))
      return std::nullopt;
    return static_cast<int64_t>(events);
  }

#if !PULSE_BINDINGS_COUPLED
  /// events() of a module that holds a coupling line: the second
  /// compilation's (BindingsCoupled.h).
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) std::vector<Event>
  coupledEvents() {
    cudaq_pulse::CoupledFailure failure;
    std::vector<Event> listed =
        cudaq_pulse::coupledEvents(ctx_, *module_, failure);
    throwCoupled(failure);
    return listed;
  }

  /// event_tree() of a module that holds a coupling line, likewise.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::object
  coupledEventTree(int64_t limit) {
    cudaq_pulse::CoupledFailure failure;
    PyObject *tree =
        cudaq_pulse::coupledEventTree(ctx_, *module_, limit, failure);
    throwCoupled(failure);
    return nb::steal<nb::object>(tree);
  }

  /// controller_program() of a module that holds a coupling line, for the
  /// check of its controller's limits: its coupling lines are lines of the
  /// walk (role "coupling", the lowest of their qudits), a pulse on one a
  /// "drive" event with no tone. Every execution is listed, in program
  /// cycles or, with `own`, as controller_program() gives them; a value
  /// the export has no term for is {"unknown": ...}. The exports never read
  /// this walk: they refuse such a program. With `rolled` (and, as there,
  /// `segments`), the walk that keeps loops rolled, as controller_program()
  /// gives it, for the count of the instructions a controller holds.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::object
  coupled_controller_program(
      nb::handle parameters, nb::handle amplitudes,
      std::optional<std::tuple<int64_t, int64_t, int64_t>> own, bool segments,
      bool rolled) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!saysCouplingLines())
      throw std::invalid_argument("coupled_controller_program: the module "
                                  "holds no coupling line");
    cudaq_pulse::CoupledFailure failure;
    PyObject *program = cudaq_pulse::coupledControllerProgram(
        ctx_, *module_, runTime_, parameters.ptr(), amplitudes.ptr(), own,
        segments, rolled, failure);
    throwCoupled(failure);
    if (!program)
      throw nb::python_error();
    return nb::steal<nb::object>(program);
  }

  /// controller_events() (or, with `own`, (num, den, grid),
  /// controller_events_on()) of a module that holds a coupling line, for the
  /// check of its controller's limits: its coupling lines are lines of the
  /// walk as in coupled_controller_program(). With a list `repeats` a long
  /// rolled loop whose iterations repeat has its events once, as
  /// controller_events() gives them; with a list `phases`, the phases of its
  /// drives (a pulse on a coupling line has none). The exports never read it.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::object
  coupled_controller_events(
      nb::handle parameters, nb::handle amplitudes, nb::object slots,
      nb::object repeats, nb::object periods, nb::object phases,
      std::optional<std::tuple<int64_t, int64_t, int64_t>> own) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!saysCouplingLines())
      throw std::invalid_argument("coupled_controller_events: the module "
                                  "holds no coupling line");
    if (own && !phases.is_none())
      throw std::invalid_argument("coupled_controller_events: phases are "
                                  "given in program cycles only");
    cudaq_pulse::CoupledFailure failure;
    PyObject *events = cudaq_pulse::coupledControllerEvents(
        ctx_, *module_, runTime_, parameters.ptr(), amplitudes.ptr(),
        slots.ptr(), repeats.ptr(), periods.ptr(), phases.ptr(), own, failure);
    throwCoupled(failure);
    if (!events)
      throw nb::python_error();
    return nb::steal<nb::object>(events);
  }

  /// How many records coupled_controller_program() makes of a module that
  /// holds a coupling line: its pulses (on any line, a coupling line's
  /// included), readouts, waits, syncs, tone changes and classical calls,
  /// each loop's body once per round, both arms of a branch; None past
  /// 2**63. Counted without walking the program, so that the check can
  /// refuse one too large to walk before it grows.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) std::optional<int64_t>
  coupled_executions() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    int64_t counted = cudaq_pulse::coupledExecutions(*module_);
    if (counted < 0)
      return std::nullopt;
    return counted;
  }
#else
  /// For one walk of a module this PulseModule does not own: borrow() takes
  /// it, giveBack() hands it back, so that this PulseModule never destroys
  /// it (BorrowedModule).
  void borrow(mlir::ModuleOp module, bool runTime = true) {
    module_ = mlir::OwningOpRef<mlir::ModuleOp>(module);
    runTime_ = runTime;
  }
  void giveBack() { (void)module_.release(); }

  /// What the builder made, for the unit that asked for it.
  cudaq_pulse::DecodedModule decoded() {
    cudaq_pulse::DecodedModule out;
    out.module = std::move(module_);
    out.runTime = runTime_;
    out.loops = shape_.loops;
    out.hasLength = !length_.repeats.empty();
    out.cycles = length_.cycles;
    out.most = length_.most;
    out.controller = length_.controller;
    out.repeats = std::move(length_.repeats);
    out.excess = std::move(length_.excess);
    return out;
  }
#endif

  /// Runs `read` on the module of `self` (a PulseModule), under its lock: how
  /// the unit that lists a module's lines reads it (Lines.cpp).
  static void readModule(void *self, cudaq_pulse::ModuleReader read,
                         void *state) {
    auto *held = static_cast<PulseModule *>(self);
    std::lock_guard<std::recursive_mutex> guard(*held->lock_);
    read(held->module_->getOperation(), state);
  }

  /// events(), or, when it lists more than `limit` events, a 1-tuple of
  /// their loops: a list of nodes in program order, each (kind, line, qubit,
  /// start_cycles, duration_cycles, shifts) for an op at the first iteration
  /// of its loops, `shifts` its start's shift per iteration of each loop
  /// around it, outermost first, or (trips, nodes) for a loop.
  nb::object event_tree(int64_t limit) {
    if (shape_.calls) [[unlikely]]
      return callEventTree();
    if (!shape_.loops && limit >= 0)
      return nb::cast(events());
    std::lock_guard<std::recursive_mutex> guard(*lock_);
#if !PULSE_BINDINGS_COUPLED
    // Asked once of the module (saysCouplingLines).
    if (saysCouplingLines()) [[unlikely]]
      return coupledEventTree(limit);
#endif
    auto timed = [](mlir::Operation &op) {
      return pulse::isOneOf<PULSE_LINE_PULSES, classical::SubmitOp,
                            classical::WaitOp>(op);
    };
    auto add = [](uint64_t a, uint64_t b) {
      return checkedAdd(a, b).value_or(UINT64_MAX);
    };
    std::function<uint64_t(mlir::Block &)> count =
        [&](mlir::Block &block) -> uint64_t {
      uint64_t n = 0;
      for (mlir::Operation &op : block) {
        if (timed(op)) {
          n = add(n, 1);
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          uint64_t trips = static_cast<uint64_t>(
              std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(0)));
          uint64_t body = count(*loop.getBody());
          n = add(n, checkedMul(trips, body).value_or(UINT64_MAX));
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              n = add(n, count(nested));
        }
      }
      return n;
    };
    if (limit >= 0 &&
        count(*module_->getBody()) <= static_cast<uint64_t>(limit))
      return nb::cast(events());
    llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<PULSE_LINE_FETCHES>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    });
    llvm::SmallVector<int64_t, 2> iteration;
    LineTracer trace;
    std::optional<AttrNames> ownNames;
    const AttrNames &names = ContextStore::names(ctx_.get(), ownNames);
    auto node = [&](mlir::Operation &op, std::string kind, int64_t line,
                    int64_t qubit) {
      std::optional<int64_t> start =
          line_timing::scheduledStart(&op, iteration);
      nb::list shifts;
      if (start)
        for (int64_t &k : iteration) {
          k = 1;
          std::optional<int64_t> next =
              line_timing::scheduledStart(&op, iteration);
          k = 0;
          shifts.append(next ? nb::cast(*next - *start) : nb::none());
        }
      return nb::make_tuple(std::move(kind), line, qubit, start,
                            line_timing::scheduledDuration(&op), shifts);
    };
    std::function<void(mlir::Block &, nb::list &)> build =
        [&](mlir::Block &block, nb::list &out) {
          for (mlir::Operation &op : block) {
            if (pulse::isOneOf<PULSE_LINE_PULSES>(op)) {
              mlir::Operation *allocation = trace(op.getOperand(0));
              if (!allocation && onMoveLine(op)) [[unlikely]]
                continue;
              int64_t line = allocation ? lineIndex.lookup(allocation) : -1;
#if PULSE_BINDINGS_COUPLED
              int64_t qubit = allocation ? eventQudit(allocation) : -1;
              out.append(node(op, eventKind(op), line, qubit));
#else
              int64_t qubit = allocation ? pulse::quditOf(allocation) : -1;
              out.append(
                  node(op, op.getName().stripDialect().str(), line, qubit));
#endif
            } else if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
              out.append(node(
                  op, mlir::isa<classical::SubmitOp>(op) ? "submit" : "answer",
                  classical::intAttr(&op, names.device), -1));
            } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
              int64_t trips = pulse::constantTripCount(loop).value_or(0);
              nb::list body;
              iteration.push_back(0);
              build(*loop.getBody(), body);
              iteration.pop_back();
              out.append(nb::make_tuple(std::max<int64_t>(trips, 0), body));
            } else {
              for (mlir::Region &region : op.getRegions())
                for (mlir::Block &nested : region)
                  build(nested, out);
            }
          }
        };
    nb::list root;
    build(*module_->getBody(), root);
    return nb::make_tuple(root);
  }

  /// event_tree() of a module with pulse.call ops: (nodes, definitions,
  /// qudits). `nodes` are the nodes of the functions no call runs, as
  /// event_tree() gives them, with one more kind: ("call", callee,
  /// start_cycles, shifts, lines) for a call, with the function it runs, its
  /// start at the first iteration of its loops, that start's shift per
  /// iteration of each loop around it, and for each line it takes the
  /// line's number where it is called. `definitions` gives each function a
  /// call runs once: its nodes, an op's line being the place of that line
  /// among the function's line arguments, its qudit None and its start in
  /// the function's own time. `qudits` is the qudit of each line number.
  /// The events of a call are its function's, each later by the call's
  /// start and on the call's lines: the tree holds a node per op of the
  /// module, whatever a called function holds and however often it runs.
  nb::object callEventTree() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    mlir::ModuleOp module = *module_;
    llvm::SmallPtrSet<mlir::Operation *, 8> called = definitionsOf(module);
    llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
    nb::list qudits;
    for (mlir::Operation &function : *module.getBody())
      if (!called.contains(&function))
        function.walk([&](mlir::Operation *op) {
          if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) &&
              lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()))
                  .second)
            qudits.append(pulse::quditOf(op));
        });
    pulse::AllocationTracer trace;
    std::optional<AttrNames> ownNames;
    const AttrNames &names = ContextStore::names(ctx_.get(), ownNames);
    llvm::SmallVector<int64_t, 2> iteration;
    auto isLine = [](mlir::Type type) {
      return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(type);
    };
    // The number of the line `value` is a version of: where it was
    // acquired, or, in `inside`, a function a call runs, the place of its
    // argument among the function's lines; -1 for neither.
    // Each version's answer is kept: the next op on the line asks for the
    // version after it, one step back, however many ops the line has. The
    // map is of a type of its own, so that it shares no code with the
    // maps from values to times of the schedule passes.
    struct Place {
      int64_t at;
    };
    llvm::DenseMap<mlir::Value, Place> placeOf;
    auto lineOf = [&](mlir::Value value, mlir::Operation *inside) -> int64_t {
      if (!inside) {
        mlir::Operation *allocation = trace(value);
        return allocation ? lineIndex.lookup(allocation) : -1;
      }
      llvm::SmallVector<mlir::Value, 4> versions;
      int64_t place = -1;
      while (true) {
        if (auto known = placeOf.find(value); known != placeOf.end()) {
          place = known->second.at;
          break;
        }
        versions.push_back(value);
        mlir::Value before = pulse::linearPredecessor(value);
        if (!before) {
          auto function = mlir::cast<mlir::func::FuncOp>(inside);
          auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
          if (argument && argument.getOwner() == &function.getBody().front()) {
            place = 0;
            for (mlir::BlockArgument earlier :
                 function.getArguments().take_front(argument.getArgNumber()))
              place += isLine(earlier.getType());
          }
          break;
        }
        value = before;
      }
      for (mlir::Value version : versions)
        placeOf[version] = Place{place};
      return place;
    };
    auto node = [&](mlir::Operation &op, std::string kind, int64_t line,
                    nb::object qudit) {
      std::optional<int64_t> start = pulse::scheduledStart(&op, iteration);
      nb::list shifts;
      if (start)
        for (int64_t &k : iteration) {
          k = 1;
          std::optional<int64_t> next = pulse::scheduledStart(&op, iteration);
          k = 0;
          shifts.append(next ? nb::cast(*next - *start) : nb::none());
        }
      return nb::make_tuple(std::move(kind), line, std::move(qudit), start,
                            pulse::scheduledDuration(&op), shifts);
    };
    std::function<void(mlir::Block &, nb::list &, mlir::Operation *)> build =
        [&](mlir::Block &block, nb::list &out, mlir::Operation *inside) {
          for (mlir::Operation &op : block) {
            if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                               pulse::WaitOp>(op)) {
              nb::object qudit = nb::none();
              if (!inside) {
                mlir::Operation *allocation = trace(op.getOperand(0));
                qudit = nb::cast(allocation ? pulse::quditOf(allocation)
                                            : int64_t(-1));
              }
              out.append(node(op, op.getName().stripDialect().str(),
                              lineOf(op.getOperand(0), inside),
                              std::move(qudit)));
            } else if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
              out.append(node(
                  op, mlir::isa<classical::SubmitOp>(op) ? "submit" : "answer",
                  classical::intAttr(&op, names.device),
                  nb::cast(int64_t(-1))));
            } else if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
              nb::list lines, shifts;
              for (mlir::Value argument : call.getArgs())
                if (isLine(argument.getType()))
                  lines.append(lineOf(argument, inside));
              llvm::ArrayRef<int64_t> periods = call.getPeriodCycles();
              for (size_t k = 0; k < iteration.size(); ++k)
                shifts.append(k < periods.size() ? nb::cast(periods[k])
                                                 : nb::none());
              out.append(nb::make_tuple("call", call.getCallee().str(),
                                        call.getStartCycles(), shifts,
                                        nb::tuple(lines)));
            } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
              int64_t trips = pulse::constantTripCount(loop).value_or(0);
              nb::list body;
              iteration.push_back(0);
              build(*loop.getBody(), body, inside);
              iteration.pop_back();
              out.append(nb::make_tuple(std::max<int64_t>(trips, 0), body));
            } else {
              for (mlir::Region &region : op.getRegions())
                for (mlir::Block &nested : region)
                  build(nested, out, inside);
            }
          }
        };
    nb::list root;
    nb::dict definitions;
    for (mlir::Operation &op : *module.getBody()) {
      auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
      if (!function || function.isExternal())
        continue;
      if (!called.contains(&op)) {
        for (mlir::Block &block : function.getBody())
          build(block, root, nullptr);
        continue;
      }
      nb::list nodes;
      for (mlir::Block &block : function.getBody())
        build(block, nodes, &op);
      definitions[nb::str(function.getSymName().str().c_str())] = nodes;
    }
    return nb::make_tuple(root, definitions, qudits);
  }

  /// The definitions of a module with calls: the functions its calls run,
  /// the copies the schedule passes made (pulse.scheduled_from), and the
  /// functions those were made of, also where no call runs them any more.
  /// Every other function is a program.
  static llvm::SmallPtrSet<mlir::Operation *, 8>
  definitionsOf(mlir::ModuleOp module) {
    llvm::SmallPtrSet<mlir::Operation *, 8> called;
    module.walk([&](pulse::CallOp call) {
      if (auto target =
              module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
        called.insert(target);
    });
    for (mlir::Operation &op : *module.getBody())
      if (auto from = op.getAttrOfType<mlir::FlatSymbolRefAttr>(
              pulse::kScheduledFromAttr)) [[unlikely]] {
        called.insert(&op);
        if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
          called.insert(source);
      }
    return called;
  }

  /// For each pulse.call of the programs of the module (definitionsOf), in
  /// the order event_tree() gives their call nodes: (the function it runs,
  /// the definition that function was made of, its operands), the two the
  /// same name where the call runs no copy. The operands are what the call
  /// gives for each parameter of the function, in their order: ("line", n)
  /// and ("tone", n) with the number of the line where it is called (a
  /// tone's: the line it was acquired with; -1 for one acquired elsewhere),
  /// and ("number", value) with the value of a constant, else None.
  nb::list call_operands() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    mlir::ModuleOp module = *module_;
    llvm::SmallPtrSet<mlir::Operation *, 8> called = definitionsOf(module);
    llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
    for (mlir::Operation &function : *module.getBody())
      if (!called.contains(&function))
        function.walk([&](mlir::Operation *op) {
          if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
            lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
        });
    pulse::AllocationTracer trace;
    auto nameOf = [](mlir::Operation *function) -> nb::object {
      if (!function)
        return nb::none();
      auto name = function->getAttrOfType<mlir::StringAttr>(
          mlir::SymbolTable::getSymbolAttrName());
      return name ? nb::object(nb::str(name.getValue().str().c_str()))
                  : nb::none();
    };
    nb::list calls;
    for (mlir::Operation &op : *module.getBody()) {
      auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
      if (!function || function.isExternal() || called.contains(&op))
        continue;
      function.walk<mlir::WalkOrder::PreOrder>([&](pulse::CallOp call) {
        nb::list operands;
        for (mlir::Value argument : call.getArgs()) {
          mlir::Type type = argument.getType();
          if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                        pulse::ToneType>(type)) {
            mlir::Operation *allocation = trace(argument);
            operands.append(nb::make_tuple(
                mlir::isa<pulse::ToneType>(type) ? "tone" : "line",
                allocation ? lineIndex.lookup(allocation) : int64_t(-1)));
            continue;
          }
          mlir::Attribute constant;
          nb::object value = nb::none();
          if (mlir::matchPattern(argument, mlir::m_Constant(&constant))) {
            if (auto real = mlir::dyn_cast<mlir::FloatAttr>(constant))
              value = nb::cast(real.getValueAsDouble());
            else if (auto whole = mlir::dyn_cast<mlir::IntegerAttr>(constant))
              value = nb::cast(whole.getInt());
          }
          operands.append(nb::make_tuple("number", std::move(value)));
        }
        calls.append(nb::make_tuple(nameOf(call.getCalledFunction()),
                                    nameOf(call.getDefinition()),
                                    nb::tuple(operands)));
      });
    }
    return calls;
  }

  /// The copies of definitions the schedule passes made in the module, by
  /// name: (the definition each was made of, {"lane_limits": (drives,
  /// readouts, switch penalty, feedback latency), "line_grids": (the grid
  /// of each line argument), "line_spreads": (how far apart the starts of
  /// the controllers of each two line arguments may be: each with itself
  /// and each later one), "line_delays": (the delay of the line of each
  /// line and tone argument)} with what it was scheduled under or moved by,
  /// each where it was; the latency is 0 for a definition that reads
  /// nothing out).
  nb::dict scheduled_definitions() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    nb::dict made;
    for (auto function : module_->getOps<mlir::func::FuncOp>()) {
      auto from = function->getAttrOfType<mlir::FlatSymbolRefAttr>(
          pulse::kScheduledFromAttr);
      if (!from)
        continue;
      nb::dict key;
      auto state = [&](llvm::StringRef attr, const char *field) {
        if (auto numbers =
                function->getAttrOfType<mlir::DenseI64ArrayAttr>(attr)) {
          nb::list each;
          for (int64_t number : numbers.asArrayRef())
            each.append(number);
          key[field] = nb::tuple(each);
        }
      };
      state(pulse::kLaneLimitsAttr, "lane_limits");
      state(pulse::kLineGridsAttr, "line_grids");
      state(pulse::kLineSpreadsAttr, "line_spreads");
      state(pulse::kLineDelaysAttr, "line_delays");
      made[nb::str(function.getSymName().str().c_str())] =
          nb::make_tuple(nb::str(from.getValue().str().c_str()), key);
    }
    return made;
  }

  /// The events the exposure of the module's classical calls asks about:
  /// event_tree(limit), `limit` the larger of `listed` and `perCall` events
  /// per call. Only a call with a first use asks about an event. Where
  /// classical_calls() found none, after event_tree(limit) has refused what
  /// it refuses, the list holds one readout, ("readout", -1, qudit, 0, 0),
  /// for each qudit read out in the events event_tree(limit) gives, in
  /// their order: all the exposure takes from events nothing asks about is
  /// the depletion time of each qudit read out.
  ///
  /// How many calls there are, and whether an op uses an answer, is what
  /// classical_calls() noted of the module as it is now (calls_); a module
  /// changed since, or never asked, is asked here.
  nb::object call_events(int64_t listed, int64_t perCall) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (calls_.version != version_.load()) {
      classical_calls();
      // A module that declares no call notes nothing: it has none.
      if (calls_.version != version_.load())
        calls_ = {version_.load(), 0, false};
    }
    int64_t limit =
        std::max(listed, checkedMul(perCall, calls_.count).value_or(INT64_MAX));
    if (calls_.used)
      return event_tree(limit);
    // event_tree() refuses only a readout whose mode the exports do not
    // support.
    bool refuses =
        module_
            ->walk([](mlir::Operation *op) {
              auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op);
              return readout && readout.getMode() != pulse::ReadoutMode::IQ
                         ? mlir::WalkResult::interrupt()
                         : mlir::WalkResult::advance();
            })
            .wasInterrupted();
    if (refuses)
      event_tree(limit);
    // The readouts with a start and a length, each with whether events()
    // lists it (it lists no op of a loop that runs no iteration; the tree
    // holds every op), and how many events there are.
    llvm::SmallVector<std::pair<mlir::Operation *, bool>> readouts;
    auto add = [](uint64_t a, uint64_t b) {
      return checkedAdd(a, b).value_or(UINT64_MAX);
    };
    std::function<uint64_t(mlir::Block &, bool)> count =
        [&](mlir::Block &block, bool runs) -> uint64_t {
      uint64_t n = 0;
      for (mlir::Operation &op : block) {
        if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                           pulse::WaitOp, classical::SubmitOp,
                           classical::WaitOp>(op)) {
          if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op) &&
              pulse::hasStart(&op) && pulse::scheduledDuration(&op))
            readouts.emplace_back(&op, runs);
          n = add(n, 1);
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          uint64_t trips = static_cast<uint64_t>(
              std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(0)));
          uint64_t body = count(*loop.getBody(), runs && trips > 0);
          n = add(n, checkedMul(trips, body).value_or(UINT64_MAX));
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              n = add(n, count(nested, runs));
        }
      }
      return n;
    };
    uint64_t events = count(*module_->getBody(), true);
    bool everyEvent =
        limit >= 0 && (!shape_.loops || events <= static_cast<uint64_t>(limit));
    nb::list result;
    llvm::SmallDenseSet<int64_t, 8> seen;
    pulse::AllocationTracer trace;
    for (auto [op, runs] : readouts) {
      if (everyEvent && !runs)
        continue;
      mlir::Operation *allocation = trace(op->getOperand(0));
      int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
      if (seen.insert(qudit).second)
        result.append(nb::make_tuple("readout", -1, qudit, 0, 0));
    }
    return result;
  }

  // ── Sites: the traced ops of a program, for idle replacement ────────
  //
  // The frontend numbers every drive, readout, wait, sync and frame change
  // it traces. A number is kept as the op's location, which no pass reads
  // and the printed module does not show, so a numbered module compiles as
  // the same module without numbers; a copy of an op (a peeled or unrolled
  // loop iteration) keeps its number, and so does the op a rewrite makes
  // of several (the first of them). An op written into an idle window has
  // a negative number and, until the numbers are removed, the attribute
  // `pulse.written`: the rewrites keep it apart from the kernel's own ops
  // (a written wait is not merged, a written drive not fused with one of
  // the kernel's).

  /// The site_tree node of `move`, numbered `site`, on line `line`, with
  /// its start in the first iteration of the loops around it (`iteration`,
  /// all 0) and its shift per iteration of each.
  LLVM_ATTRIBUTE_NOINLINE static nb::tuple
  moveNode(pulse::MoveOp move, nb::object site, int64_t line,
           llvm::SmallVectorImpl<int64_t> &iteration) {
    mlir::Operation *op = move.getOperation();
    std::optional<int64_t> start = pulse::scheduledStart(op, iteration);
    nb::list shifts;
    if (start)
      for (int64_t &k : iteration) {
        k = 1;
        std::optional<int64_t> next = pulse::scheduledStart(op, iteration);
        k = 0;
        shifts.append(next ? nb::cast(*next - *start) : nb::none());
      }
    nb::list qudits, from, to;
    for (mlir::Value qudit : move.getQudits()) {
      auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
      qudits.append(alloc ? alloc.getQuditAttr().getInt() : int64_t{-1});
    }
    for (int64_t s : move.getFromSites())
      from.append(s);
    for (int64_t s : move.getToSites())
      to.append(s);
    return nb::make_tuple("move", std::move(site), line, int64_t{-1}, start,
                          pulse::scheduledDuration(op), shifts, false, qudits,
                          from, to);
  }

  /// Whether `op` (a drive, readout or wait whose line traces to no
  /// acquisition) is on a move line.
  LLVM_ATTRIBUTE_NOINLINE static bool onMoveLine(mlir::Operation &op) {
    return mlir::isa<pulse::MoveLineType>(op.getOperand(0).getType());
  }

  /// The site number a packed site record gave `op`, if any.
  static std::optional<int64_t> siteOf(mlir::Operation *op) {
    auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op->getLoc());
    if (!loc || loc.getFilename().getValue() != "pulse.site")
      return std::nullopt;
    int64_t line = loc.getLine();
    return loc.getColumn() ? -line - 1 : line;
  }

  /// Remove the site numbers the packed site records gave, from the module and
  /// from its source before scheduling.
  void strip_sites() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    mlir::Location unknown = mlir::UnknownLoc::get(ctx_.get());
    auto strip = [&](mlir::ModuleOp module) {
      module.walk([&](mlir::Operation *op) {
        if (siteOf(op))
          op->setLoc(unknown);
        op->removeAttr("pulse.written");
      });
    };
    strip(*module_);
    if (source_)
      strip(*source_);
  }

  /// The lines, (role, qudit) in allocation order, and the scheduled
  /// program as a list of nodes in program order, linear in its ops:
  /// - (kind, site, line, tone, start_cycles, duration_cycles, shifts,
  ///   barrier) for a drive, readout, wait or frame change ("drive",
  ///   "readout", "wait", "shift_phase", "set_phase", "shift_frequency",
  ///   "set_frequency"): its number (None without one), its line (-1 for a
  ///   frame change), the line whose tone it plays or changes (-1 for a wait
  ///   and for a tone that is no line's own), its start at the first
  ///   iteration of the loops around it and that start's shift per iteration
  ///   of each, outermost first, and whether its length is known only when
  ///   the program runs;
  /// - ("sync", site, lines);
  /// - ("move", site, line, -1, start_cycles, duration_cycles, shifts,
  ///   False, qudits, from_sites, to_sites) for a move: the eight fields
  ///   above, then the qudits it carries (-1 for a runtime one), the sites
  ///   they leave (-1 where that depends on the path the program took) and
  ///   the sites they reach. Its line is a move line, which the lines list
  ///   as ("move", its index among the control system's move lines);
  /// - ("answer",) for a blocking wait on a classical answer;
  /// - ("for", trips, nodes) for a loop;
  /// - ("if", nodes, nodes) for the two arms of a branch.
  /// Whether the module takes a move line (the attribute pulse.moves).
  bool hasMoves() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    return takesMoveLine();
  }

  /// The frequency in Hz each line's acquisition states for its tone
  /// (`frequency_hz`), or None, by line in the order `site_tree` and the
  /// exports number lines: what a control system with named lines gives a
  /// line that states its own transition (_named_lines.py).
  nb::list line_frequencies() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    nb::list found;
    module_->walk([&](mlir::Operation *op) {
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return;
      if (auto hz = op->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
        found.append(hz.getValueAsDouble());
      else
        found.append(nb::none());
    });
    return found;
  }

  /// Each line's place among the lines of its role that reach its qudit
  /// (`line`, 0 where the acquisition has none), by line as
  /// `line_frequencies` numbers them: which of two named lines of a qudit
  /// it is (_line_limits.py).
  nb::list line_places() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    nb::list found;
    module_->walk([&](mlir::Operation *op) {
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return;
      auto place = op->getAttrOfType<mlir::IntegerAttr>("line");
      found.append(place ? place.getInt() : int64_t{0});
    });
    return found;
  }

  /// The drives whose tone is not their own line's, read where the module
  /// is (DriveTones.h), a module that holds a coupling line by the variant
  /// that knows its ops; None for a module that takes a move line, which
  /// is read through Program.tree() instead.
  nb::object drive_tones() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (takesMoveLine()) [[unlikely]]
      return nb::none();
    if (saysCouplingLines()) [[unlikely]]
      return cudaq_pulse::coupledDriveTones(*module_, shape_.calls);
    return cudaq_pulse::driveTones(*module_, shape_.calls);
  }

  /// The pulses on a coupling line with no tone, read where the module is
  /// (DriveTones.h, couplingPulses); None for a module that holds no
  /// coupling line or takes a move line.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::object coupling_pulses() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!saysCouplingLines() || takesMoveLine())
      return nb::none();
    return cudaq_pulse::couplingPulses(*module_, shape_.calls);
  }

  /// This module without its coupling lines (WithoutCouplingLines.h): a
  /// copy with every op on one erased and every other op where it is; None
  /// for a module that holds no coupling line, which is read as it is.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::object
  without_coupling_lines() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!saysCouplingLines())
      return nb::none();
    std::string why;
    auto copy = cudaq_pulse::withoutCouplingLines(*module_, why);
    if (!copy)
      throw Unsupported(why);
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.runTime_ = runTime_;
    result.saysCouplingLines_ = 0;
    result.verified();
    return nb::cast(std::move(result), nb::rv_policy::move);
  }

  nb::tuple site_tree() {
    // The tree has no node for a pulse.call: a module that holds calls is
    // read through event_tree(), or after its calls are written out.
    if (shape_.calls) [[unlikely]]
      throw std::runtime_error(
          "site_tree: the module holds pulse.call operations, which this "
          "reading does not follow; write the calls out first "
          "(pulse-expand-calls)");
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    // Asked once of the module (Variant.h, saysCouplingLines).
    if (saysCouplingLines()) [[unlikely]] {
      // The coupled walk has no move node: a program with both is refused
      // rather than read without its moves.
      if ((*module_)->hasAttr("pulse.moves")) {
        nb::object error = nb::module_::import_("cudaq_pulse._errors")
                               .attr("UnsupportedError");
        PyErr_SetString(error.ptr(),
                        "a program that moves qudits and holds a coupling "
                        "line is not supported yet");
        throw nb::python_error();
      }
      return coupledSiteTree();
    }
    llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
    nb::list lines;
    // A module that takes a move line lists it among its lines: one test
    // for the module, not one per op.
    bool moves = takesMoveLine();
    module_->walk([&](mlir::Operation *op) {
      if (moves) [[unlikely]]
        if (auto move = mlir::dyn_cast<pulse::GetMoveLineOp>(op)) {
          lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
          lines.append(nb::make_tuple("move", move.getLine()));
          return;
        }
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return;
      lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
      lines.append(nb::make_tuple(
          mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout",
          pulse::quditOf(op)));
    });
    llvm::SmallVector<int64_t, 2> iteration;
    pulse::AllocationTracer trace;
    std::optional<AttrNames> ownNames;
    const AttrNames &names = ContextStore::names(ctx_.get(), ownNames);
    auto indexOf = [&](mlir::Value value) -> int64_t {
      mlir::Operation *allocation = trace(value);
      // A move line belongs to no qudit: the tracer gives none.
      if (!allocation && moves) [[unlikely]]
        allocation = pulse::moveLineOf(value);
      if (!allocation)
        return -1;
      auto found = lineIndex.find(allocation);
      return found == lineIndex.end() ? -1 : found->second;
    };
    auto site = [](mlir::Operation &op) -> nb::object {
      std::optional<int64_t> number = siteOf(&op);
      return number ? nb::cast(*number) : nb::none();
    };
    std::function<void(mlir::Block &, nb::list &)> build = [&](mlir::Block
                                                                   &block,
                                                               nb::list &out) {
      for (mlir::Operation &op : block) {
        if (moves && mlir::isa<pulse::MoveOp>(op)) [[unlikely]] {
          out.append(moveNode(mlir::cast<pulse::MoveOp>(op), site(op),
                              indexOf(op.getOperand(0)), iteration));
          continue;
        }
        bool played =
            pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(
                op);
        bool wait = mlir::isa<pulse::WaitOp>(op);
        if (played || wait ||
            mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                      pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
          std::optional<int64_t> start = pulse::scheduledStart(&op, iteration);
          nb::list shifts;
          if (start)
            for (int64_t &k : iteration) {
              k = 1;
              std::optional<int64_t> next =
                  pulse::scheduledStart(&op, iteration);
              k = 0;
              shifts.append(next ? nb::cast(*next - *start) : nb::none());
            }
          out.append(nb::make_tuple(
              op.getName().stripDialect().str(), site(op),
              played || wait ? indexOf(op.getOperand(0)) : int64_t{-1},
              wait ? int64_t{-1} : indexOf(op.getOperand(played ? 2 : 0)),
              start, pulse::scheduledDuration(&op), shifts,
              AttrNames::has(&op, names.variable)));
        } else if (mlir::isa<pulse::SyncOp>(op)) {
          nb::list joined;
          for (mlir::Value line : op.getOperands())
            joined.append(indexOf(line));
          out.append(nb::make_tuple("sync", site(op), joined));
        } else if (mlir::isa<classical::WaitOp>(op)) {
          if (AttrNames::has(&op, names.blocking))
            out.append(nb::make_tuple("answer"));
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          nb::list body;
          iteration.push_back(0);
          build(*loop.getBody(), body);
          iteration.pop_back();
          out.append(nb::make_tuple("for", std::max<int64_t>(trips, 0), body));
        } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
          nb::list then, other;
          build(branch.getThenRegion().front(), then);
          if (!branch.getElseRegion().empty())
            build(branch.getElseRegion().front(), other);
          out.append(nb::make_tuple("if", then, other));
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              build(nested, out);
        }
      }
    };
    nb::list root;
    build(*module_->getBody(), root);
    return nb::make_tuple(lines, root);
  }

  /// site_tree() of a module that holds a coupling line: a walk of its
  /// own, in a unit of its own (CoupledSites.cpp).
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) nb::tuple coupledSiteTree() {
    PyObject *tree = cudaq_pulse::coupledSiteTree(module_->getOperation());
    if (!tree)
      throw nb::python_error();
    return nb::steal<nb::tuple>(tree);
  }

  /// (role, qudit): a runtime qudit's line has qudit -1.
  using ControllerLine = std::tuple<std::string, int64_t>;

  /// The lines, (role, qubit, slot) in allocation order, and the timed ops of
  /// `events()`, in the same order, every sync and every classical call,
  /// with what a controller needs to play them: (kind, line, qubit,
  /// start_cycles, duration_cycles, loop iteration, waveform, tone frequency in
  /// Hz and frame phase in radians at the op's start, the branches it lies in,
  /// the lines a sync joins, references, callee, wait mode, timeout). A
  /// waveform is its expression's nodes, children before their parent: (op name
  /// without the dialect, its numeric operands or the samples of
  /// `custom_samples`, NaN where one is not a number, the indices of its
  /// waveform operands). A branch is (branch id, 1 for the then arm and 0 for
  /// the else arm, the readout events and the answer events the condition is
  /// computed from, "is_set" when it is one readout's `pulse.is_set`, "answer"
  /// when it is one answer, else "expression"). The frame is tracked through
  /// both arms of a branch; where the arms leave it different, or a frame
  /// change is not a number, it is NaN from there on. A sync starts when the
  /// last of its lines is free and lasts 0 cycles. A classical call's line is
  /// its link: the references of a submission are the readout events whose
  /// measurements it sends, the callee is its function, and an answer's wait is
  /// "bounded", "blocking" or "timeout", with its timeout in ns (NaN for
  /// none). Then what is known only at run time: a drive or readout on a
  /// tone whose frame depends on run time (a frame change computed from a
  /// readout or an answer, or made in a branch) has its tone's id and the
  /// frame changes on the tone since its latest drive or readout; a drive or
  /// readout has the expression of each waveform operand computed from a
  /// readout or an answer; a variable wait has the expression of its length
  /// and its bounds; a submission has the expression of each argument.
  ///
  /// Returned as controller.export() gives them: (lines, events), lists of
  /// dicts, with `parameters` the parameter names of each waveform shape and
  /// `amplitudes` the shapes with an overall amplitude; each event has its
  /// segment (all 0 without classical calls). A list `slots` gets each line's
  /// runtime-qudit slot (-1 for none). With a list `repeats`, for a check, a
  /// long rolled loop whose iterations repeat (and that holds no segment
  /// boundary) has its events once, no event has a tone id or frame
  /// changes, and `repeats` gets each such loop's ControllerEventWalk::Repeat;
  /// with a list `periods` too, its lines may repeat at periods of their
  /// own, and `periods` gets them (ControllerEventWalk::linePeriods). A
  /// list `segments` gets, of a module with classical calls, the segment
  /// boundaries the walk visited (as segment_boundaries() gives them) and
  /// then SegmentWalk::skips, the iterations it did not visit.
  nb::tuple controller_events(nb::handle parameters, nb::handle amplitudes,
                              nb::object slots, nb::object repeats,
                              nb::object periods, nb::object segments,
                              nb::object phases) {
    ControllerObjects objects(parameters, amplitudes);
    std::unique_ptr<ControllerEventWalk> walk;
    std::vector<ControllerLine> lines;
    std::vector<int64_t> found;
    bool once = !repeats.is_none();
    {
      nb::gil_scoped_release release;
      // A check (which asks for phases) needs no frame changes.
      walk = controllerWalk(lines, slots.is_none() ? nullptr : &found, once,
                            once && !periods.is_none(),
                            repeats.is_none() && phases.is_none(),
                            !phases.is_none());
    }
    lineSlots(found, slots);
    appendRepeats(*walk, repeats, periods);
    if (!phases.is_none())
      appendPhases(*walk, phases);
    if (!segments.is_none() && walk->segmentWalk) {
      auto out = nb::borrow<nb::list>(segments);
      out.append(nb::cast(walk->segmentWalk->boundaries));
      out.append(nb::cast(walk->segmentWalk->skips));
    }
    return nb::make_tuple(objects.lines(lines), objects.events(*walk));
  }

  /// `walk`'s phases into the list `phases`, for the slew check: the b of
  /// the grid whose turns they count (Turns.h); by event, as the bytes of
  /// doubles (NaN for an event that is not a drive or whose phase is
  /// unknown), the phase of the carrier each drive plays at its start and
  /// where it ends (lineTurns), in radians in (-pi, pi] rounded once; and,
  /// for the drives of a loop the walk summarizes and of the copy before it,
  /// by event, those phases exactly, as (start time, start value, end time,
  /// end value), each as its high and low 64 bits, the turns being time / (b
  /// * 2^64) + value / 2^128.
  static void appendPhases(const ControllerEventWalk &walk, nb::handle phases) {
    auto out = nb::borrow<nb::list>(phases);
    const pulse::TurnGrid &grid = walk.turns();
    out.append(nb::cast(grid.b));
    std::vector<double> starts(walk.result.size(),
                               std::numeric_limits<double>::quiet_NaN());
    std::vector<double> ends(starts);
    nb::dict exact;
    auto high = [](pulse::Turns::Wide x) { return uint64_t(x >> 64); };
    auto low = [](pulse::Turns::Wide x) { return uint64_t(x); };
    for (const auto &[index, at, end] : walk.exact) {
      if (!at.known() || !end.known())
        continue;
      starts[index] = grid.radians(at);
      ends[index] = grid.radians(end);
      auto event = static_cast<int64_t>(index);
      for (const auto &repeat : walk.repeats)
        if (event >= 2 * repeat[0] - repeat[1] && event < repeat[1]) {
          exact[nb::cast(index)] = nb::make_tuple(
              high(at.time), low(at.time), high(at.value), low(at.value),
              high(end.time), low(end.time), high(end.value), low(end.value));
          break;
        }
    }
    out.append(nb::bytes(reinterpret_cast<const char *>(starts.data()),
                         starts.size() * sizeof(double)));
    out.append(nb::bytes(reinterpret_cast<const char *>(ends.data()),
                         ends.size() * sizeof(double)));
    out.append(exact);
  }

  /// `walk`'s repeats into the list `repeats` and its line periods into the
  /// list `periods`, where it has any.
  static void appendRepeats(const ControllerEventWalk &walk, nb::handle repeats,
                            nb::handle periods) {
    if (!walk.repeats.empty()) {
      auto out = nb::borrow<nb::list>(repeats);
      for (const auto &repeat : walk.repeats)
        out.append(nb::cast(repeat));
    }
    if (!walk.linePeriods.empty()) {
      auto out = nb::borrow<nb::list>(periods);
      for (const auto &linePeriod : walk.linePeriods)
        out.append(nb::cast(linePeriod));
    }
  }

  /// For waits whose length floats set: (cycles op after op with each at its
  /// lowest length, the most the program may last, 1 if that is the
  /// controller's longest program, how often each such wait runs), and when
  /// such a wait is in an if, the loops and ifs around them (`excess` in
  /// the decoder).
  nb::tuple program_length() const {
    if (!length_.excess.empty())
      return nb::make_tuple(length_.cycles, length_.most, length_.controller,
                            nb::cast(length_.repeats),
                            nb::cast(length_.excess));
    return nb::make_tuple(length_.cycles, length_.most, length_.controller,
                          nb::cast(length_.repeats));
  }

  /// `found`, each line's runtime-qudit slot, into the list `slots`, unless
  /// it is None.
  static void lineSlots(const std::vector<int64_t> &found, nb::handle slots) {
    if (slots.is_none())
      return;
    auto out = nb::borrow<nb::list>(slots);
    for (int64_t slot : found)
      out.append(slot);
  }

  /// A ControllerEventWalk of the module, its lines in `lines` and, unless
  /// `slots` is null, each one's runtime-qudit slot (-1 for none) in
  /// `slots`; without the GIL.
  std::unique_ptr<ControllerEventWalk>
  controllerWalk(std::vector<ControllerLine> &lines,
                 std::vector<int64_t> *slots, bool summarize = false,
                 bool unsynced = false, bool trackFrames = true,
                 bool exactPhases = false) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto walk = std::make_unique<ControllerEventWalk>(ctx_.get(), *module_);
    // Its conditions name the windows they read (measurements).
    walk->holdsProbe = holds_probes();
    walk->summarize = summarize;
    walk->exactPhases = exactPhases;
    walk->unsynced = unsynced;
    walk->trackFrames = trackFrames;
    if (classical::declaresClassicalCalls(*module_)) {
      walk->segmentWalk.emplace(*module_);
      walk->followSegments();
    }
    if (runTime_)
      controllerEvents<true>(*walk, lines, slots);
    else
      controllerEvents<false>(*walk, lines, slots);
    return walk;
  }

  /// The slot of a line `op` allocates: its own, or that of the argument of
  /// `main` it is on; -1 for none.
  static int64_t lineSlot(mlir::Operation *op) {
    if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("pulse.slot"))
      return attr.getInt();
    if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(op->getOperand(0)))
      if (auto func =
              mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))
        if (auto attr = func.getArgAttrOfType<mlir::IntegerAttr>(
                arg.getArgNumber(), "pulse.slot"))
          return attr.getInt();
    return -1;
  }

  template <bool RunTime>
  void controllerEvents(ControllerEventWalk &walk,
                        std::vector<ControllerLine> &lines,
                        std::vector<int64_t> *slots) {
#if PULSE_BINDINGS_COUPLED
    // The walk of coupled_controller_events(): a coupling line is a line
    // of the program, numbered in allocation order as lines() numbers it.
    module_->walk([&](mlir::Operation *op) {
      if constexpr (RunTime)
        walk.scan(op);
      if (!mlir::isa<PULSE_LINE_FETCHES>(op))
        return;
      if (!walk.lineIndex
               .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
               .second)
        return;
      lines.emplace_back(mlir::isa<pulse::GetDriveLineOp>(op)     ? "drive"
                         : mlir::isa<pulse::GetReadoutLineOp>(op) ? "readout"
                                                                  : "coupling",
                         eventQudit(op));
      if (slots)
        slots->push_back(lineSlot(op));
    });
#else
    if (saysCouplingLines()) [[unlikely]]
      refuseCouplingLines(*module_);
    module_->walk([&](mlir::Operation *op) {
      if constexpr (RunTime)
        walk.scan(op);
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return;
      if (!walk.lineIndex
               .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
               .second)
        return;
      int64_t qubit = pulse::quditOf(op);
      lines.emplace_back(
          mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout", qubit);
      if (slots)
        slots->push_back(lineSlot(op));
    });
#endif
    walk.block<RunTime>(*module_->getBody());
  }

  /// The walk of every execution with what each record depends on (see
  /// ControllerWalk::track).
  std::unique_ptr<ControllerWalk> trackedWalk() {
    auto walk =
        std::make_unique<ControllerWalk>(*module_, ControllerWalk::Walk::Every);
    walk->track = true;
    std::vector<ControllerLine> lines;
    walkController(*walk, lines, nullptr);
    return walk;
  }

  /// For each event of controller_program(), not rolled, in the same order,
  /// the arguments of `main` its tone frequency, frame phase and waveform
  /// are computed from; a qref argument stands for its qudit's native
  /// frequency (see nativeOffset).
  std::vector<ControllerWalk::Dependencies> controller_dependencies() {
    return std::move(trackedWalk()->dependencies);
  }

  /// For each event of controller_program(), not rolled, in the same order,
  /// the qref argument of `main` (see nativeOffset) whose native frequency
  /// its tone plays,
  /// because the tone is its line's and was never retuned; -1 for any other
  /// event. With `summarize` (and `unsynced`), for each event of
  /// controller_events()'s summarizing walk, which keeps a loop rolled only
  /// if each copy plays the natives of the first: (natives, repeats, line
  /// periods).
  nb::object controller_native_tones(bool summarize, bool unsynced) {
    if (!summarize)
      return nb::cast(std::move(trackedWalk()->natives));
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    ControllerEventWalk walk(ctx_.get(), *module_, /*track=*/true);
    walk.summarize = true;
    walk.unsynced = unsynced;
    if (saysCouplingLines()) [[unlikely]]
      refuseCouplingLines(*module_);
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        walk.lineIndex.try_emplace(op,
                                   static_cast<int64_t>(walk.lineIndex.size()));
    });
    walk.block<false>(*module_->getBody());
    return nb::make_tuple(nb::cast(walk.natives), nb::cast(walk.repeats),
                          nb::cast(walk.linePeriods));
  }

  /// For each event of controller_program() rolled, in the same order (a
  /// loop before its body): its kind, its trips for a loop (else -1), and
  /// what it depends on, as controller_dependencies() gives it; an event of
  /// a rolled loop's body depends on what any of its iterations does. On
  /// the module of a call's values, the events match where loops roll alike.
  std::vector<std::tuple<std::string, int64_t, ControllerWalk::Dependencies>>
  controller_rolled_dependencies() {
    ControllerWalk walk(*module_, ControllerWalk::Walk::Rolled);
    walk.runTime = runTime_;
    walk.track = true;
    std::vector<ControllerLine> lines;
    walkController(walk, lines, nullptr);
    std::vector<std::tuple<std::string, int64_t, ControllerWalk::Dependencies>>
        out;
    out.reserve(walk.result.size());
    for (size_t i = 0; i < walk.result.size(); ++i) {
      const ControllerRecord &r = walk.result[i];
      bool loop = isKind(r.kind, "loop");
      out.emplace_back(r.kind, loop ? r.trips : -1,
                       std::move(walk.dependencies[i]));
    }
    return out;
  }

  /// Walk the program for a controller (see ControllerProgram.h): its lines,
  /// (role, qubit) in allocation order, into `lines`, and its records into
  /// `walk`; with `waveforms`, the waveform of every drive and readout too.
  void walkController(ControllerWalk &walk, std::vector<ControllerLine> &lines,
                      ControllerWaveforms *waveforms,
                      std::vector<int64_t> *slots = nullptr) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
#if PULSE_BINDINGS_COUPLED
    // The walk of coupled_controller_program(): a coupling line is a line
    // of the program, numbered in allocation order as lines() numbers it.
    module_->walk([&](mlir::Operation *op) {
      if (walk.runTime)
        walk.scan(op);
      if (!mlir::isa<PULSE_LINE_FETCHES>(op))
        return;
      if (!walk.lineIndex
               .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
               .second)
        return;
      lines.emplace_back(mlir::isa<pulse::GetDriveLineOp>(op)     ? "drive"
                         : mlir::isa<pulse::GetReadoutLineOp>(op) ? "readout"
                                                                  : "coupling",
                         eventQudit(op));
      if (slots)
        slots->push_back(lineSlot(op));
    });
#else
    if (saysCouplingLines()) [[unlikely]]
      refuseCouplingLines(*module_);
    module_->walk([&](mlir::Operation *op) {
      if (walk.runTime)
        walk.scan(op);
      if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return;
      if (!walk.lineIndex
               .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
               .second)
        return;
      int64_t qubit = pulse::quditOf(op);
      lines.emplace_back(
          mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout", qubit);
      if (slots)
        slots->push_back(lineSlot(op));
    });
#endif
    walk.block(*module_->getBody());
    if (waveforms)
      for (const ControllerRecord &r : walk.result)
        if (r.played())
          waveforms->add(r.op, &walk.played);
  }

  /// The lines and the events of the program as the dictionaries of the
  /// controller export: every timed op, sync and
  /// classical call once per loop iteration, or, with `rolled`, with each
  /// loop whose iterations repeat kept as one "loop" event holding its body,
  /// in the compact encoding of format /2, its lines as (role, qubit). With
  /// `segments`, each event is in the segment of its timeline (see
  /// SegmentWalk), else in segment 0; `waveform`, when given, turns a
  /// waveform's nodes (op name without the dialect, its numbers with NaN where
  /// one is not a number, the indices of its waveform operands; children before
  /// their parent) into (expression, amplitude), once per distinct waveform;
  /// without it the expression is built here, its numbers named by
  /// `parameters`, and the amplitude is that of the shapes in `amplitudes`.
  /// What is known only at run time is an expression over readouts, answers
  /// and constants (see ControllerWalk), its operands named by `parameters`.
  /// Third, a dict, empty unless the program has either of: with frames that
  /// persist from shot to shot, "frame_state", the frame each tone ends the
  /// shot in; and "runtime_tones", each tone tracked at run time, by id, as
  /// (line, reset frequency, reset phase), -1 and None where not known
  /// (ControllerWalk::RuntimeTone).
  ///
  /// With `own`, (num, den, grid) and not `rolled`: the times in the cycles
  /// of a controller counting `num` of its cycles every `den` program
  /// cycles (see ownCycles; what an event computes at run time stays in
  /// program cycles, for the caller to convert), and fourth, the drives,
  /// readouts and waits off its grid of `grid` program cycles. A list
  /// `slots` gets each line's runtime-qudit slot (-1 for none), a list
  /// `ids` each event's `pulse.op_id` (see with_holds; -1 for none). Without
  /// `exportable`, for a check, a value the export's vocabulary has no term
  /// for is {"unknown": what it is computed from} rather than an error.
  nb::tuple
  controller_program(nb::handle parameters, nb::handle amplitudes,
                     bool segments, bool rolled, nb::object waveform,
                     std::optional<std::tuple<int64_t, int64_t, int64_t>> own,
                     nb::object slots, bool exportable, nb::object ids) {
    if (own && (rolled || std::get<0>(*own) < 1 || std::get<1>(*own) < 1 ||
                std::get<2>(*own) < 1))
      throw std::invalid_argument("controller_program: a controller's ratio "
                                  "and grid are positive, on a walk of every "
                                  "execution");
    if (exportable && takesMoveLine()) [[unlikely]]
      refuseMoves();
    ControllerWalk walk(*module_, rolled ? ControllerWalk::Walk::Rolled
                                         : ControllerWalk::Walk::Every);
    // detail() names the windows each branch reads (measurements).
    walk.holdsProbe = holds_probes();
    walk.runTime = runTime_;
    walk.persistent = pulse::persistentFrames(*module_);
    if (segments) {
      walk.segments.emplace(*module_);
      walk.followSegments();
    }
    std::vector<ControllerLine> lines;
    ControllerWaveforms waveforms;
    std::vector<OffGridEvent> offGrid;
    std::vector<int64_t> found;
    {
      nb::gil_scoped_release release;
      walkController(walk, lines, &waveforms,
                     slots.is_none() ? nullptr : &found);
      if (own) {
        offGrid = ownCycles(walk.result, std::get<0>(*own), std::get<1>(*own),
                            std::get<2>(*own));
        ownFrameUpdateCycles(walk, std::get<0>(*own), std::get<1>(*own));
      }
    }
    if (exportable && (*module_)->hasAttr(pulse::kTransitionTonesAttr))
      refuseTransitionTones(walk);
    if (!slots.is_none()) {
      auto out = nb::borrow<nb::list>(slots);
      for (int64_t slot : found)
        out.append(slot);
    }
    if (!ids.is_none()) {
      auto out = nb::borrow<nb::list>(ids);
      for (const ControllerRecord &r : walk.result)
        out.append(r.op ? classical::intAttr(r.op, "pulse.op_id", -1) : -1);
    }
    nb::list roles;
    if (rolled) {
      for (auto &[role, qubit] : lines)
        roles.append(nb::make_tuple(role, qubit));
    } else {
      nb::str lineKey("line"), roleKey("role"), quditKey("qudit");
      for (size_t i = 0; i < lines.size(); ++i) {
        nb::dict line;
        line[lineKey] = i;
        line[roleKey] = std::get<0>(lines[i]);
        line[quditKey] = std::get<1>(lines[i]);
        roles.append(line);
      }
    }
    std::vector<ControllerWalk::FinalFrame> finals;
    if (walk.persistent) {
      int64_t end = 0;
      for (const ControllerRecord &r : walk.result)
        if (auto stop = r.stop())
          end = std::max(end, *stop);
      finals = walk.finalFrames(end);
    }
    ControllerEvents program(walk, waveforms, std::move(waveform), parameters,
                             amplitudes, rolled, exportable);
    nb::list events = program.build();
    nb::dict frames;
    if (!finals.empty())
      frames["frame_state"] = program.frameState(finals);
    if (!walk.toneIds.empty()) {
      auto number = [](double x) -> nb::object {
        return std::isnan(x) ? nb::none() : nb::cast(x);
      };
      nb::list tones;
      for (const ControllerWalk::RuntimeTone &tone : walk.runtimeTones())
        tones.append(nb::make_tuple(tone.line, number(tone.frequencyHz),
                                    number(tone.phase)));
      frames["runtime_tones"] = tones;
    }
    if (own)
      return nb::make_tuple(roles, events, frames, nb::cast(offGrid));
    return nb::make_tuple(roles, events, frames);
  }

  /// `controller_events()` for a controller counting `num` of its cycles
  /// every `den` program cycles: start and duration in its cycles, rounded
  /// up (what an event computes at run time stays in program cycles, for
  /// the caller to convert), with the drives, readouts and waits off its grid
  /// of `grid` program cycles, and (index, end) for the events whose end,
  /// rounded up in its cycles, is not its start plus its duration: (lines,
  /// events, off grid, ends). A list `repeats` (and `periods`) gets the
  /// repeats (and line periods) of a summarizing walk as controller_events()
  /// gives them (and no event a tone id or frame changes), in its cycles: of
  /// the loops whose every period is whole
  /// steps of its grid, so that each copy is on or off it as the first is;
  /// with a loop of another period, every iteration is played.
  nb::tuple controller_events_on(nb::handle parameters, nb::handle amplitudes,
                                 int64_t num, int64_t den, int64_t grid,
                                 nb::object slots, nb::object repeats,
                                 nb::object periods) {
    if (num < 1 || den < 1 || grid < 1)
      throw std::invalid_argument("controller_events_on: the ratio and grid "
                                  "must be positive");
    ControllerObjects objects(parameters, amplitudes);
    std::unique_ptr<ControllerEventWalk> walk;
    std::vector<ControllerLine> lines;
    std::vector<int64_t> found;
    std::vector<OffGridEvent> offGrid;
    std::vector<std::tuple<int64_t, int64_t>> ends;
    bool once = !repeats.is_none();
    {
      nb::gil_scoped_release release;
      walk = controllerWalk(lines, slots.is_none() ? nullptr : &found, once,
                            once && !periods.is_none(), repeats.is_none());
      if (!ownRepeats(*walk, num, den, grid)) {
        lines.clear();
        found.clear();
        walk = controllerWalk(lines, slots.is_none() ? nullptr : &found, false,
                              false, repeats.is_none());
      }
      ownEventCycles(*walk, num, den, grid, offGrid, ends);
    }
    lineSlots(found, slots);
    appendRepeats(*walk, repeats, periods);
    return nb::make_tuple(objects.lines(lines), objects.events(*walk),
                          nb::cast(offGrid), nb::cast(ends));
  }

  /// Whether every period of `walk`'s repeats is whole steps of `grid`
  /// program cycles and whole cycles of a controller counting `num` of them
  /// every `den` program cycles; if so, they are converted to its cycles.
  static bool ownRepeats(ControllerEventWalk &walk, int64_t num, int64_t den,
                         int64_t grid) {
    auto own = [&](int64_t period) -> std::optional<int64_t> {
      if (period % grid)
        return std::nullopt;
      std::optional<int64_t> cycles = checkedMul(period, num);
      if (!cycles || *cycles % den)
        return std::nullopt;
      return *cycles / den;
    };
    for (const auto &repeat : walk.repeats)
      if (repeat[3] > 0 && !own(repeat[3]))
        return false;
    for (const auto &[index, line, period] : walk.linePeriods)
      if (!own(period))
        return false;
    for (auto &repeat : walk.repeats)
      if (repeat[3] > 0)
        repeat[3] = *own(repeat[3]);
    for (auto &linePeriod : walk.linePeriods)
      linePeriod[2] = *own(linePeriod[2]);
    return true;
  }

  static void ownEventCycles(ControllerEventWalk &walk, int64_t num,
                             int64_t den, int64_t grid,
                             std::vector<OffGridEvent> &offGrid,
                             std::vector<std::tuple<int64_t, int64_t>> &ends) {
    auto own = [&](std::optional<int64_t> &cycles) {
      if (cycles)
        *cycles = (*cycles * num + den - 1) / den;
    };
    auto &events = walk.result;
    for (size_t index = 0; index < events.size(); ++index) {
      auto &event = events[index];
      const std::string &kind = std::get<0>(event);
      auto &start = std::get<3>(event);
      auto &duration = std::get<4>(event);
      if (grid > 1 && start && duration &&
          (kind == "drive" || kind == "readout" || kind == "probe" ||
           kind == "wait") &&
          (*start % grid || *duration % grid))
        offGrid.emplace_back(static_cast<int64_t>(index), *start, *duration);
      if (num != den) {
        std::optional<int64_t> end;
        if (start && duration)
          end = *start + *duration;
        own(start);
        own(duration);
        own(end);
        if (end && *end != *start + *duration)
          ends.emplace_back(static_cast<int64_t>(index), *end);
      }
    }
  }

  /// The controller limits the schedule exceeds, as messages; -1 for a
  /// limit not set. A loop whose iterations repeat is checked at its first
  /// two iterations and its last. `memory` is (samples, granule, shared,
  /// scaling, synthesized shapes, hold). With `resolve`, a value not known
  /// counts only where every value exceeds the limit, and the second result
  /// says whether some value might; else it is false. A long loop whose
  /// iterations repeat out of step is left to the summarizing walk
  /// (ControllerWalk::declined): the messages are then one saying so.
  std::pair<std::vector<std::string>, bool> controller_check(
      int64_t issue, int64_t gap, int64_t samplesNum, int64_t samplesDen,
      const std::tuple<int64_t, int64_t, bool, bool, std::vector<std::string>,
                       bool> &memory,
      int64_t maxFrequenciesPerLine, int64_t maxEvents,
      const std::map<int64_t, int64_t> &detectors, int64_t detectorRecovery,
      int64_t feedbackLatency, bool answerTimeouts,
      const std::vector<std::string> &timeoutFunctions, bool resolve) {
    ControllerWalk walk(*module_, ControllerWalk::Walk::Sampled);
    // A branch on a window waits for the window it reads (holdsProbe notes
    // which).
    walk.holdsProbe = holds_probes();
    std::vector<ControllerLine> lines;
    walkController(walk, lines, nullptr);
    if (walk.declined)
      return {{"a long loop whose iterations repeat out of step is checked "
               "from its summarizing walk"},
              false};
    ControllerLimitSpec limits;
    limits.issue = issue;
    limits.gap = gap;
    limits.samplesNum = samplesNum;
    limits.samplesDen = samplesDen;
    const auto &[samples, granule, shared, scaling, synthesized, hold] = memory;
    limits.waveformSamples = samples;
    limits.granule = granule;
    limits.sharedMemory = shared;
    limits.scaling = scaling;
    limits.synthesized = {synthesized.begin(), synthesized.end()};
    limits.hold = hold;
    limits.maxFrequenciesPerLine = maxFrequenciesPerLine;
    limits.maxEvents = maxEvents;
    limits.detectors = detectors;
    limits.detectorRecovery = detectorRecovery;
    limits.feedbackLatency = feedbackLatency;
    limits.answerTimeouts = answerTimeouts;
    limits.timeoutFunctions = {timeoutFunctions.begin(),
                               timeoutFunctions.end()};
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    bool unresolved = false;
    auto found = checkControllerLimits(
        walk.result, limits, resolve ? &unresolved : nullptr,
        walk.acquisitionsOfBranch.empty() ? nullptr
                                          : &walk.acquisitionsOfBranch);
    return {std::move(found), unresolved};
  }

  /// What each float argument of `main` reaches, in argument order: a
  /// sorted subset of amplitude (an overall factor of a waveform), phase,
  /// frequency, shape (another waveform parameter), timing (a length) and
  /// other (anything else, such as a classical call or a branch).
  std::vector<std::vector<std::string>> parameter_roles() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<std::vector<std::string>> out;
    auto func = source().lookupSymbol<mlir::func::FuncOp>("main");
    if (!func || func.getBody().empty())
      return out;
    static const std::map<std::string, std::set<unsigned>> amplitudes = {
        {"pulse.square", {1, 2}},       {"pulse.gaussian", {1}},
        {"pulse.gaussian_square", {1}}, {"pulse.drag", {1}},
        {"pulse.cosine", {1}},          {"pulse.tanh_ramp", {1}},
        {"pulse.scale", {0}},
    };
    // Whether waveform `value` is an operand of a sum, whose operands'
    // amplitudes are no overall factor of what plays.
    // A waveform that only pulses take, as most are, is answered from its
    // users alone: the ones seen are kept only for what is built from it.
    auto summed = [](mlir::Value value) {
      llvm::SmallVector<mlir::Value, 4> work{value};
      llvm::SmallDenseSet<mlir::Value, 4> seen;
      while (!work.empty()) {
        mlir::Value waveform = work.pop_back_val();
        for (mlir::Operation *user : waveform.getUsers()) {
          if (mlir::isa<pulse::PulseAddOp, pulse::PulseSubOp>(user))
            return true;
          if (user->getNumResults() == 1 &&
              mlir::isa<pulse::WaveformType>(user->getResult(0).getType()) &&
              seen.insert(user->getResult(0)).second)
            work.push_back(user->getResult(0));
        }
      }
      return false;
    };
    for (mlir::BlockArgument arg : func.getBody().front().getArguments()) {
      if (!mlir::isa<mlir::FloatType>(arg.getType()))
        continue;
      std::set<std::string> roles;
      llvm::SmallVector<mlir::Value> work{arg};
      llvm::DenseSet<mlir::Value> seen;
      while (!work.empty()) {
        mlir::Value value = work.pop_back_val();
        if (!seen.insert(value).second)
          continue;
        for (mlir::OpOperand &use : value.getUses()) {
          mlir::Operation *user = use.getOwner();
          std::string name = user->getName().getStringRef().str();
          if (user->getNumResults() == 1 &&
              mlir::isa<pulse::WaveformType>(user->getResult(0).getType())) {
            // The index among the operands that are numbers.
            unsigned index = 0;
            for (unsigned i = 0; i < use.getOperandNumber(); ++i)
              if (!mlir::isa<pulse::WaveformType>(
                      user->getOperand(i).getType()))
                ++index;
            auto found = amplitudes.find(name);
            if (found != amplitudes.end() && found->second.count(index))
              roles.insert(summed(user->getResult(0)) ? "shape" : "amplitude");
            else
              roles.insert(index == 0 ? "timing" : "shape");
          } else if (name == "pulse.shift_phase" || name == "pulse.set_phase") {
            roles.insert("phase");
          } else if (name == "pulse.shift_frequency" ||
                     name == "pulse.set_frequency") {
            roles.insert("frequency");
          } else if (name == "pulse.tone") {
            roles.insert(use.getOperandNumber() == 0 ? "frequency" : "phase");
          } else if (name == "pulse.wait" ||
                     name == "pulse.duration_from_int") {
            roles.insert("timing");
          } else if (user->getNumRegions() == 0 &&
                     !user->hasTrait<mlir::OpTrait::IsTerminator>() &&
                     user->getNumResults() > 0 &&
                     llvm::all_of(user->getResultTypes(), [](mlir::Type t) {
                       return t.isIntOrIndexOrFloat();
                     })) {
            for (mlir::Value result : user->getResults())
              work.push_back(result);
          } else {
            roles.insert("other");
          }
        }
      }
      out.emplace_back(roles.begin(), roles.end());
    }
    return out;
  }

  /// (function, link, iteration, submit start, submit duration, due,
  /// taken, first use, deadline, segment) for every execution of a classical
  /// call, in program order; times in cycles. `taken` is the wait's start
  /// (absent for an answer never taken), `first use` the earliest start of a
  /// pulse computed from the answer, `deadline` the latest due time the
  /// function's deadline allows, and `segment` the segment it is submitted in.
  using ClassicalCall =
      std::tuple<std::string, int64_t, std::vector<int64_t>, int64_t, int64_t,
                 int64_t, std::optional<int64_t>, std::optional<int64_t>,
                 std::optional<int64_t>, int64_t, std::optional<int64_t>>;

  std::vector<ClassicalCall> classical_calls() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<ClassicalCall> calls;
    if (!classical::declaresClassicalCalls(*module_))
      return calls;
    double clock = classical::moduleClockGHz(*module_);
    mlir::SymbolTable symbols(*module_);
    // The timed ops computed from each wait's answer, found once.
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *>>
        consumers;
    auto consumersOf = [&](classical::WaitOp wait) {
      auto [it, inserted] = consumers.try_emplace(wait);
      if (!inserted)
        return it->second;
      llvm::SmallVector<mlir::Value> work(wait.getValues().begin(),
                                          wait.getValues().end());
      llvm::DenseSet<mlir::Operation *> seen;
      while (!work.empty()) {
        mlir::Value value = work.pop_back_val();
        for (mlir::Operation *user : value.getUsers()) {
          if (!seen.insert(user).second)
            continue;
          if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                             pulse::WaitOp, classical::SubmitOp>(user)) {
            it->second.push_back(user);
          } else if (user->getNumRegions() > 0) {
            user->walk([&it = it](mlir::Operation *inner) {
              if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                 pulse::ProbeOp, pulse::WaitOp,
                                 classical::SubmitOp>(inner))
                it->second.push_back(inner);
            });
          } else {
            work.append(user->getResults().begin(), user->getResults().end());
          }
        }
      }
      return it->second;
    };
    SegmentWalk segments(*module_);
    const AttrNames &names = segments.names;
    auto startOf = [&](mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
      llvm::SmallVector<int64_t, 2> at(iteration.begin(), iteration.end());
      at.resize(pulse::enclosingLoops(op).size(), 0);
      return pulse::scheduledStart(op, at);
    };
    llvm::SmallVector<int64_t, 2> iteration;
    llvm::DenseMap<mlir::Operation *, bool> busy;
    auto callsOrBoundaries = [&](mlir::scf::ForOp loop) {
      auto [it, inserted] = busy.try_emplace(loop, false);
      if (inserted)
        it->second =
            loop->walk([&](mlir::Operation *inner) {
                  return mlir::isa<classical::SubmitOp>(inner) ||
                                 AttrNames::has(inner, names.variable) ||
                                 AttrNames::has(inner, names.blocking)
                             ? mlir::WalkResult::interrupt()
                             : mlir::WalkResult::advance();
                })
                .wasInterrupted();
      return it->second;
    };
    std::function<void(mlir::Block &)> collect = [&](mlir::Block &block) {
      for (mlir::Operation &op : block) {
        if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op)) {
          int64_t segment = segments.visit(&op, iteration);
          auto start = pulse::scheduledStart(&op, iteration);
          if (!start)
            continue;
          auto callable =
              symbols.lookup<classical::CallableOp>(submit.getCallee());
          int64_t duration = pulse::scheduledDuration(&op).value_or(1);
          int64_t due =
              *start + duration + classical::intAttr(&op, names.budget);
          std::optional<int64_t> taken, firstUse, deadline;
          for (mlir::Operation *user : submit.getFuture().getUsers())
            if (auto wait = mlir::dyn_cast<classical::WaitOp>(user)) {
              taken = startOf(wait, iteration);
              for (mlir::Operation *consumer : consumersOf(wait))
                if (auto at = startOf(consumer, iteration))
                  firstUse = firstUse ? std::min(*firstUse, *at) : *at;
            }
          if (callable)
            if (auto limit = callable.getDeadlineNs())
              deadline = *start +
                         classical::ceilCycles(limit->convertToDouble(), clock);
          calls.emplace_back(
              submit.getCallee().str(), classical::intAttr(&op, names.device),
              std::vector<int64_t>(iteration.begin(), iteration.end()), *start,
              duration, due, taken, firstUse, deadline, segment,
              AttrNames::has(&op, names.instance)
                  ? std::optional<int64_t>(
                        classical::intAttr(&op, names.instance))
                  : std::nullopt);
        } else if (mlir::isa<classical::WaitOp, pulse::WaitOp>(op)) {
          segments.visit(&op, iteration);
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          // A loop without calls or segment boundaries adds nothing.
          if (!callsOrBoundaries(loop))
            continue;
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          iteration.push_back(0);
          for (int64_t k = 0; k < trips; ++k) {
            iteration.back() = k;
            collect(*loop.getBody());
          }
          iteration.pop_back();
        } else {
          for (mlir::Region &region : op.getRegions())
            for (mlir::Block &nested : region)
              collect(nested);
        }
      }
    };
    collect(*module_->getBody());
    // A call has a first use only if an op is computed from its answer: the
    // ops found for the waits of the calls listed. Without any, no call has.
    calls_ = {version_.load(), static_cast<int64_t>(calls.size()),
              llvm::any_of(consumers, [](const auto &found) {
                return !found.second.empty();
              })};
    return calls;
  }

  /// The boundaries between segments, in program order, once per loop
  /// iteration: (kind, line or link, start, lowest, highest, after). A "wait"
  /// is a variable wait on a line, whose length lies in [lowest, highest]
  /// cycles (highest -1 if unbounded); an "answer" is a blocking wait on a
  /// link, whose length is the answer's latency (lowest 0, highest -1). The
  /// k-th boundary starts segment k when it ends; `after` is the segment it
  /// ends, of the lines it holds back.
  std::vector<SegmentWalk::Boundary> segment_boundaries() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    // Every export reads the segments first, and a program that holds a
    // coupling line is refused its exports (saysCouplingLines): the
    // emulator export of such a program makes no other call that could
    // refuse it.
    if (saysCouplingLines()) [[unlikely]]
      refuseCouplingLines(*module_);
    if (!classical::declaresClassicalCalls(*module_))
      return {};
    SegmentWalk walk(*module_);
    // Only where segments open is asked for: the iterations of a loop that
    // opens none are not walked (SegmentBoundaries.h).
    cudaq_pulse::walkSegmentBoundaries(
        *module_->getBody(), walk.names.variable, walk.names.blocking,
        [&](mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
          walk.visit(op, iteration);
        });
    return std::move(walk.boundaries);
  }

  /// The lines, and the points where the timing of a scheduled program can
  /// move while it runs, one per kernel line (TimingBreaks.h).
  cudaq_pulse::TimingRead timing_breaks() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    return cudaq_pulse::timingBreaks(*module_);
  }

  /// One row per scf.for of the module, each before the loops in it: its
  /// trips (-1 when not a constant), the period it states (0: none), where
  /// its first round starts (-1: nothing in it runs), the cycles between
  /// the starts of its rounds as scheduled, the cycles one round spans, the
  /// row of the loop around it (-1: none), and the file and line of its
  /// place ("" and 0: none). Each op is read where the schedule passes
  /// shaped it, before line delays (pulse::readLoopRounds). Each loop's body
  /// is read once, in its first round, however often it runs.
  std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                         std::string, int64_t>>
  loop_timings() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           std::string, int64_t>>
        rows;
    llvm::DenseMap<mlir::Operation *, int64_t> rowOf;
    pulse::readLoopRounds(*module_, [&](mlir::scf::ForOp loop, int64_t first,
                                        int64_t span, int64_t repeat) {
      int64_t parent = -1;
      for (mlir::Operation *up = loop->getParentOp(); up;
           up = up->getParentOp())
        if (auto found = rowOf.find(up); found != rowOf.end()) {
          parent = found->second;
          break;
        }
      rowOf[loop] = static_cast<int64_t>(rows.size());
      int64_t stated = 0;
      if (auto attr = loop->getAttrOfType<mlir::IntegerAttr>(kStatedPeriodAttr))
        stated = attr.getInt();
      std::string file;
      int64_t line = 0;
      if (auto place = mlir::dyn_cast<mlir::FileLineColLoc>(loop.getLoc())) {
        file = place.getFilename().str();
        line = place.getLine();
      }
      rows.emplace_back(pulse::constantTripCount(loop).value_or(-1), stated,
                        first, repeat, span, parent, std::move(file), line);
    });
    return rows;
  }

  /// The segment of each event of `events()` (with `syncs`, of
  /// `controller_program()` not rolled), in the same order.
  std::vector<int64_t> event_segments(bool syncs) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<int64_t> segments;
    SegmentWalk walk(*module_);
    walk.run(*module_->getBody(), [&](mlir::Operation *op, int64_t segment) {
      if (syncs || !mlir::isa<pulse::SyncOp>(op))
        segments.push_back(segment);
    });
    return segments;
  }

  // ── Simulating classical calls ──────────────────────────────────────
  //
  // Simulation binds the answer of each call as a constant, one execution
  // at a time along a measurement path, and schedules again: the timeline
  // of a path is static once its answers are known.

  /// This module with loops that hold calls unrolled and scheduled again
  /// with `policy`, for simulation.
  PulseModule simulation_module(const std::string &policy, int64_t maxDrives,
                                int64_t maxReadouts, int64_t readoutLatency,
                                int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (saysCouplingLines()) [[unlikely]]
      refuseSimulatedCouplingLines(*module_);
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(source().clone());
    mlir::PassManager unroll(ctx_.get());
    unroll.addNestedPass<mlir::func::FuncOp>(
        pulse::createPulseUnrollClassicalLoopsPass());
    runPipeline(unroll, *copy, "simulation: unrolling classical loops failed");
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.rewrites_ = rewrites_;
    result.keepSource();
    runSchedule(*result.module_, false, policy, maxDrives, maxReadouts,
                readoutLatency, switchPenalty, "simulation: scheduling failed");
    result.verified();
    result.simulation_ = true;
    return result;
  }

  /// Keep the module before scheduling, when schedule() schedules it, for a
  /// compile for other line delays (with_line_delays) to schedule again.
  void keep_unscheduled() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    keepsUnscheduled_ = true;
  }

  /// This module with the lines of its control system replaced by `lines`
  /// (a list of `#pulse.line`, or empty for none), which carry the delays,
  /// and scheduled again with `policy` from the module before scheduling
  /// (keepUnscheduled): everything before scheduling is kept, and the
  /// result is what a fresh compile for those delays gives.
  PulseModule with_line_delays(const std::string &lines,
                               const std::string &policy, int64_t maxDrives,
                               int64_t maxReadouts, int64_t readoutLatency,
                               int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto copy = cloneInUseOrder(unscheduled_ ? *unscheduled_ : source());
    llvm::SmallVector<pulse::LineAttr> parsed;
    if (!lines.empty()) {
      auto list = mlir::dyn_cast_or_null<mlir::ArrayAttr>(
          mlir::parseAttribute(lines, ctx_.get()));
      if (!list)
        throw std::invalid_argument("with_line_delays: not a list of lines");
      for (mlir::Attribute line : list) {
        auto parsedLine = mlir::dyn_cast<pulse::LineAttr>(line);
        if (!parsedLine)
          throw std::invalid_argument("with_line_delays: not a #pulse.line");
        parsed.push_back(parsedLine);
      }
    }
    pulse::ControlSystemAttr system = pulse::controlSystemOf(*copy);
    if (!system)
      system = pulse::controlSystemAt(ctx_.get(), 1.0);
    copy->getOperation()->setAttr(
        pulse::kControlSystemAttr,
        pulse::ControlSystemAttr::get(ctx_.get(),
                                      system.getClockPeriodFsNumerator(),
                                      system.getClockPeriodFsDenominator(),
                                      parsed, system.getControllers()));
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    // Its calls' specialize() folds as this module's does: as a fresh
    // compile's.
    result.rewrites_ = rewrites_;
    result.runTime_ = runTime_;
    result.keepSource();
    result.keepsUnscheduled_ = true;
    result.keepUnscheduled();
    runSchedule(*result.module_, true, policy, maxDrives, maxReadouts,
                readoutLatency, switchPenalty, "pulse scheduling failed");
    result.verified();
    // As schedule() notes it: a call whose values set no length keeps this
    // schedule (specialize), as it keeps a fresh compile's.
    result.noteScheduledAs(policy, maxDrives, maxReadouts, readoutLatency,
                           switchPenalty);
    return result;
  }

  /// This module scheduled again from its module before scheduling, each
  /// drive, readout and frame change numbered in walk order
  /// (`pulse.op_id`, which controller_program() gives with `ids`) and held
  /// back as `holds` gives by number (`pulse.hold_cycles`: the cycles its
  /// line stays idle before it), every other hold removed. A negative
  /// number moves a drive or a readout ahead instead: a wait after it
  /// places it (waitAfterHeld) and is removed once the module is scheduled
  /// (dropSpacingWaits).
  PulseModule with_holds(const std::map<int64_t, int64_t> &holds,
                         const std::string &policy, int64_t maxDrives,
                         int64_t maxReadouts, int64_t readoutLatency,
                         int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(source().clone());
    auto i64 = mlir::IntegerType::get(ctx_.get(), 64);
    int64_t next = 0;
    copy->walk([&](mlir::Operation *op) {
      if (!pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                          pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                          pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op))
        return;
      int64_t id = next++;
      op->setAttr("pulse.op_id", mlir::IntegerAttr::get(i64, id));
      auto hold = holds.find(id);
      if (hold != holds.end() && hold->second > 0)
        op->setAttr("pulse.hold_cycles",
                    mlir::IntegerAttr::get(i64, hold->second));
      else
        op->removeAttr("pulse.hold_cycles");
    });
    bool ahead = cudaq_pulse::waitAfterHeld(*copy, holds);
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.rewrites_ = rewrites_;
    result.runTime_ = runTime_;
    result.keepSource();
    runSchedule(*result.module_, true, policy, maxDrives, maxReadouts,
                readoutLatency, switchPenalty, "pulse scheduling failed");
    if (ahead) {
      cudaq_pulse::dropSpacingWaits(*result.module_);
      if (result.source_)
        cudaq_pulse::dropSpacingWaits(*result.source_);
    }
    result.verified();
    return result;
  }

  /// The window [start, end) of this scheduled program as a program of its
  /// own (pulse::programWindow): its operations that start in it, moved to
  /// start at cycle 0, each tone it plays starting in the state the whole
  /// leaves it in at `start`, its phase `extraNs` further on. A ValueError
  /// says why a window cannot be cut there.
  PulseModule program_window(int64_t start, int64_t end,
                             const std::map<int64_t, double> &gapPhases,
                             double restartNs) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::string error;
    auto window = pulse::programWindow(*module_, start, end, gapPhases,
                                       restartNs, clock(), error);
    if (!window)
      throw std::invalid_argument(error);
    PulseModule result(ctx_, std::move(window));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.runTime_ = runTime_;
    result.verified();
    return result;
  }

  /// This module scheduled again from its module before scheduling, each
  /// drive, readout and tone change numbered as with_holds numbers them,
  /// and each readout `waits` gives by number held to its result's waits
  /// by line (`pulse.result_waits`: line kind, qudit and the cycles after
  /// the readout ends a branch's ops on that line start no earlier than;
  /// see ScheduleAlap), every other readout's removed. Holds stay as they
  /// are. The module is marked when any readout has waits, so a schedule
  /// without them looks for none.
  PulseModule
  with_result_waits(const std::map<int64_t, std::vector<int64_t>> &waits,
                    const std::string &policy, int64_t maxDrives,
                    int64_t maxReadouts, int64_t readoutLatency,
                    int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(source().clone());
    auto i64 = mlir::IntegerType::get(ctx_.get(), 64);
    int64_t next = 0;
    bool any = false;
    copy->walk([&](mlir::Operation *op) {
      if (!mlir::isa<pulse::DriveOp, pulse::ReadoutOp, pulse::ShiftPhaseOp,
                     pulse::SetPhaseOp, pulse::ShiftFrequencyOp,
                     pulse::SetFrequencyOp>(op))
        return;
      int64_t id = next++;
      op->setAttr("pulse.op_id", mlir::IntegerAttr::get(i64, id));
      if (!mlir::isa<pulse::ReadoutOp>(op))
        return;
      auto found = waits.find(id);
      if (found != waits.end() && !found->second.empty()) {
        if (found->second.size() % 3 != 0)
          throw std::invalid_argument(
              "with_result_waits: each readout's waits are (kind, qudit, "
              "cycles) triples");
        op->setAttr("pulse.result_waits",
                    mlir::DenseI64ArrayAttr::get(ctx_.get(), found->second));
        any = true;
      } else {
        op->removeAttr("pulse.result_waits");
      }
    });
    if (any) {
      pulse::noteResultWaits();
      (*copy)->setAttr("pulse.result_waits", mlir::UnitAttr::get(ctx_.get()));
    } else
      (*copy)->removeAttr("pulse.result_waits");
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.rewrites_ = rewrites_;
    result.runTime_ = runTime_;
    result.keepSource();
    runSchedule(*result.module_, true, policy, maxDrives, maxReadouts,
                readoutLatency, switchPenalty, "pulse scheduling failed");
    result.verified();
    return result;
  }

  /// Each tone's detuning where the program is cut at `start` and the last
  /// cycle before it a set_phase sets it at (-1: none), by the tone's number
  /// (pulse::toneStatesAt). A ValueError says why the state is not known.
  std::map<int64_t, std::pair<double, int64_t>> window_tones(int64_t start) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::string error;
    std::map<int64_t, std::pair<double, int64_t>> states;
    if (!pulse::toneStatesAt(*module_, start, clock(), states, error))
      throw std::invalid_argument(error);
    return states;
  }

  /// One argument of a call: (kind, readout index, iteration, value), kind 0
  /// for a measurement and 1 for a number.
  using CallArgument =
      std::tuple<int64_t, int64_t, std::vector<int64_t>, double>;
  /// (submit index, start ns, callee, arguments, answered, timeout ns or -1)
  using PendingCall = std::tuple<int64_t, double, std::string,
                                 std::vector<CallArgument>, bool, double>;

  /// The first call on `path` that has no answer bound yet, by start time.
  std::optional<PendingCall>
  next_call(const std::vector<std::vector<int64_t>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto readouts = readoutOps();
    pulse::Path chosen = toPath(path, readouts);
    llvm::DenseMap<mlir::Operation *, int64_t> indexOf;
    module_->walk([&](classical::SubmitOp submit) {
      indexOf.try_emplace(submit, static_cast<int64_t>(indexOf.size()));
    });
    double clockGHz = clock();
    std::optional<PendingCall> next;
    pulse::ExecutionWalker walker(clockGHz, chosen);
    walker.toneValues = false;
    walker.onSubmit = [&](const pulse::Occurrence &occurrence) {
      mlir::Operation *op = occurrence.op;
      if (op->hasAttr("classical.bound"))
        return false;
      double start = occurrence.startCycles / clockGHz;
      if (next && std::get<1>(*next) <= start)
        return false;
      auto submit = mlir::cast<classical::SubmitOp>(op);
      std::vector<CallArgument> args;
      for (mlir::Value operand : submit.getArgs()) {
        if (auto key = walker.measurementKeyOf(operand)) {
          int64_t index = std::distance(readouts.begin(),
                                        llvm::find(readouts, key->readout));
          args.emplace_back(0, index, key->iteration, 0.0);
        } else if (auto value = pulse::ExecutionWalker::number(operand)) {
          args.emplace_back(1, -1, std::vector<int64_t>{}, *value);
        } else if (walker.waitsForOutcome(operand)) {
          // Read from a branch the path has not decided, or the answer of a
          // call that has none yet: the call is made after the measurement
          // that decides it, or after that answer.
          return false;
        } else {
          walkStopped("simulation: an argument of a classical call is "
                      "neither a measurement nor a number known on this path",
                      op);
        }
      }
      bool answered = false;
      double timeout = -1.0;
      for (classical::WaitOp wait : classical::waitsOf(submit)) {
        answered = true;
        if (auto t = wait.getTimeoutNs())
          timeout = t->convertToDouble();
      }
      next = PendingCall{indexOf.lookup(op), start,    submit.getCallee().str(),
                         std::move(args),    answered, timeout};
      return false;
    };
    auto function = getFuncOp();
    if (!function)
      throw std::runtime_error("no 'main' func in module");
    if (!walker.run(function))
      walkFailed(walker);
    return next;
  }

  /// Per call, by the submit index `next_call` gives, the ns from its start
  /// until its answer is due.
  std::vector<double> call_due_ns() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    double clockGHz = clock();
    std::vector<double> due;
    module_->walk([&](classical::SubmitOp submit) {
      mlir::Operation *op = submit.getOperation();
      int64_t cycles = pulse::scheduledDuration(op).value_or(1) +
                       classical::intAttr(op, "classical.budget_cycles");
      due.push_back(static_cast<double>(cycles) / clockGHz);
    });
    return due;
  }

  /// This module with the answer `values` bound to execution `index` of a
  /// call (an empty `values` for a call whose answer is not taken), folded
  /// and scheduled again with `policy`. Given the measurement `path` taken
  /// to the call, a simulation module returns the window of the program
  /// that path plays next (see SimulationProgram); its readouts and calls
  /// are numbered from window_bases().
  PulseModule
  bind_call(int64_t index, const std::vector<double> &values,
            const std::string &policy, int64_t maxDrives, int64_t maxReadouts,
            int64_t readoutLatency, int64_t switchPenalty,
            const std::optional<std::vector<std::vector<int64_t>>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (window_ && !path)
      throw std::invalid_argument(
          "bind_call: a simulation window binds along its path");
    if (path &&
        (window_ || (simulation_ && (policy == "asap" || policy == "alap"))))
      if (auto window =
              bindInWindow(index, values, *path, policy, maxDrives, maxReadouts,
                           readoutLatency, switchPenalty))
        return std::move(*window);
    bool unscheduled = static_cast<bool>(source_);
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(source().clone());
    classical::SubmitOp found;
    int64_t seen = 0;
    copy->walk([&](classical::SubmitOp submit) {
      if (seen++ == index)
        found = submit;
    });
    if (!found)
      throw std::invalid_argument("bind_call: no call execution " +
                                  std::to_string(index));
    if (unscheduled) {
      int64_t scheduled = 0;
      module_->walk([&](classical::SubmitOp) { ++scheduled; });
      if (scheduled != seen)
        throw std::runtime_error(
            "bind_call: the module has " + std::to_string(scheduled) +
            " call executions and its source " + std::to_string(seen));
    }
    found->setAttr("classical.bound", mlir::UnitAttr::get(ctx_.get()));
    bool rebound = false;
    for (classical::WaitOp wait : classical::waitsOf(found)) {
      if (wait.getValues().size() != values.size())
        throw std::invalid_argument(
            "bind_call: " + found.getCallee().str() + " answers " +
            std::to_string(wait.getValues().size()) + " values, got " +
            std::to_string(values.size()));
      bindConstants(wait, values);
      rebound = true;
    }
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    if (rebound || unscheduled)
      result.schedule(policy, maxDrives, maxReadouts, readoutLatency,
                      switchPenalty);
    return result;
  }

  /// The readouts and calls of the program before this window: its own
  /// are numbered from there.
  std::pair<int64_t, int64_t> window_bases() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!window_)
      return {0, 0};
    return {program_->readoutsBefore[first_], program_->submitsBefore[first_]};
  }

  /// The number and loop iteration the kernel gave each readout execution
  /// [readout index, iteration...] of this module (in a window, numbered as
  /// in the program): what SimulationResult.measurements reports. Peeling
  /// and unrolling copy readouts; a copy keeps the kernel's.
  std::vector<std::pair<int64_t, std::vector<int64_t>>>
  readout_keys(const std::vector<std::vector<int64_t>> &entries) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto readouts = readoutOps();
    int64_t base = window_bases().first;
    std::vector<std::pair<int64_t, std::vector<int64_t>>> keys;
    for (const auto &entry : entries) {
      int64_t index = entry.empty() ? -1 : entry.front() - base;
      if (index < 0 || index >= static_cast<int64_t>(readouts.size()))
        throw std::invalid_argument(
            "readout_keys entries are [readout index, iteration...]");
      keys.push_back(pulse::kernelReadoutKey(
          readouts[index], llvm::ArrayRef(entry).drop_front(), entry.front()));
    }
    return keys;
  }

  /// This module with every answer not bound yet replaced by zeros, for
  /// evolving up to the next call: those answers only affect what follows.
  PulseModule placeholders() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module_->clone());
    llvm::SmallVector<classical::WaitOp> waits;
    copy->walk([&](classical::WaitOp wait) {
      if (!wait->hasAttr("classical.answers"))
        waits.push_back(wait);
    });
    for (classical::WaitOp wait : waits)
      bindConstants(wait, std::vector<double>(wait.getValues().size(), 0.0));
    PulseModule result(ctx_, std::move(copy));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    return result;
  }

  using Measurement =
      std::tuple<int64_t, std::vector<int64_t>, int64_t, double, double>;

  /// The first measurement to complete on `path` (entries [readout index,
  /// iteration..., outcome]) that the path gives no outcome for, as
  /// (readout index, iteration, qubit, start ns, end ns).
  std::optional<Measurement>
  next_measurement(const std::vector<std::vector<int64_t>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    // A program that takes expectations is simulated on a path of its own.
    if (simulation::loaded()) [[unlikely]]
      if (!expectations().empty())
        throw ExpectationsHeld("the program takes expectations");
    return measurement_after(path);
  }

  /// next_measurement, for the path that simulates a program that takes
  /// expectations (runtime/_expectations.py): the walk passes over them.
  std::optional<Measurement>
  measurement_after(const std::vector<std::vector<int64_t>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto readouts = readoutOps();
    pulse::Path chosen = toPath(path, readouts);
    double clockGHz = clock();
    std::optional<Measurement> next;
    pulse::ExecutionWalker walker(clockGHz, chosen);
    walker.toneValues = false;
    pulse::AllocationTracer trace;
    walker.onReadout = [&](const pulse::Occurrence &occurrence,
                           const pulse::MeasurementKey &key) {
      if (chosen.count(key))
        return false;
      double end =
          (occurrence.startCycles + occurrence.durationCycles) / clockGHz;
      if (next && std::get<4>(*next) <= end)
        return false;
      int64_t index =
          std::distance(readouts.begin(), llvm::find(readouts, occurrence.op));
      int64_t qubit = -1;
      // An acquisition's qudit is its probe's readout line's.
      auto made = mlir::dyn_cast<pulse::MeasurementProducer>(occurrence.op);
      mlir::Value line =
          made ? made.getReadoutLine() : occurrence.op->getOperand(0);
      if (auto *allocation = line ? trace(line) : nullptr)
        qubit = pulse::quditOf(allocation);
      next = Measurement{index, key.iteration, qubit,
                         occurrence.startCycles / clockGHz, end};
      return false;
    };
    auto function = getFuncOp();
    if (!function)
      throw std::runtime_error("no 'main' func in module");
    if (!walker.run(function))
      walkFailed(walker);
    return next;
  }

  /// (number, operator name, qudits, start cycles, readouts before) of each
  /// expectation the program takes, in program order: the qudits are those
  /// whose lines it takes, in the order it takes them (-1 for a qudit not
  /// bound yet); the start is -1 where it is not placed; the readouts before
  /// it are the readout ops that come before it in program order. Each one
  /// stands directly in the function: the schedule passes take no other yet.
  using ExpectationStop =
      std::tuple<int64_t, std::string, std::vector<int64_t>, int64_t, int64_t>;
  std::vector<ExpectationStop> expectations() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<ExpectationStop> found;
    pulse::AllocationTracer trace;
    int64_t readouts = 0;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) ||
          op->getName().getStringRef() == "pulse.iq_acquire") {
        ++readouts;
        return;
      }
      auto expectation = mlir::dyn_cast<simulation::ExpectationOp>(op);
      if (!expectation)
        return;
      std::vector<int64_t> qudits;
      if (auto named =
              op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
        qudits.assign(named.asArrayRef().begin(), named.asArrayRef().end());
      else
        for (mlir::Value line : op->getOperands()) {
          int64_t qudit = -1;
          if (auto *allocation = trace(line))
            qudit = pulse::quditOf(allocation);
          if (llvm::find(qudits, qudit) == qudits.end())
            qudits.push_back(qudit);
        }
      found.emplace_back(static_cast<int64_t>(expectation.getNumber()),
                         expectation.getOperatorName().str(), std::move(qudits),
                         expectation.getStartCycles().value_or(-1), readouts);
    });
    return found;
  }

  /// The loops that run out their budget (pulse.run_out), in program order.
  llvm::SmallVector<mlir::scf::ForOp> runOutLoops() {
    llvm::SmallVector<mlir::scf::ForOp> loops;
    module_->walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp loop) {
      if (loop->hasAttr(pulse::kRunOutAttr))
        loops.push_back(loop);
    });
    return loops;
  }

  /// The trip counts of the loops around `op`, outermost first.
  static std::vector<int64_t> tripsAround(mlir::Operation *op) {
    std::vector<int64_t> trips;
    for (mlir::Operation *up = op->getParentOp(); up; up = up->getParentOp())
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(up))
        trips.push_back(pulse::constantTripCount(loop).value_or(-1));
    std::reverse(trips.begin(), trips.end());
    return trips;
  }

  /// Each loop that is left at run time and runs out its budget, in program
  /// order: (budget, the trip counts of the loops around it).
  std::vector<std::pair<int64_t, std::vector<int64_t>>> left_loops() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<std::pair<int64_t, std::vector<int64_t>>> listed;
    for (mlir::scf::ForOp loop : runOutLoops())
      listed.emplace_back(pulse::constantTripCount(loop).value_or(-1),
                          tripsAround(loop));
    return listed;
  }

  using LeftRounds = std::tuple<int64_t, std::vector<int64_t>, int64_t, bool>;

  /// For the shot whose measurements gave `path` (entries [the kernel's
  /// readout number, the kernel's iteration..., level], as
  /// SimulationResult.measurements names them): every execution the shot
  /// began of a loop that is left at run time, as (the loop's number in
  /// program order, the iteration of the loops around it, the rounds the
  /// shot started, whether it left the loop). A round is started when the
  /// loop has not been left as the round begins.
  std::vector<LeftRounds>
  left_rounds(const std::vector<std::vector<int64_t>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    bool calls = false;
    module_->walk([&](classical::SubmitOp) { calls = true; });
    if (calls)
      throw std::invalid_argument(
          "left_rounds: the program calls classical functions");
    std::map<std::pair<int64_t, std::vector<int64_t>>, int64_t> levels;
    for (const auto &entry : path) {
      if (entry.size() < 2)
        throw std::invalid_argument(
            "left_rounds entries are [readout number, iteration..., level]");
      levels[{entry.front(), {entry.begin() + 1, entry.end() - 1}}] =
          entry.back();
    }
    llvm::DenseMap<mlir::Operation *, int64_t> position;
    for (mlir::Operation *readout : readoutOps())
      position.try_emplace(readout, static_cast<int64_t>(position.size()));
    int64_t base = window_bases().first;
    // Per loop: its number, the loops around it, and which of the values
    // it carries is its bit: the one its round's guard tests
    // (pulse-run-out-loops puts the round under `scf.if %left`), found by
    // what the guard tests rather than by its place among the values.
    struct Numbered {
      int64_t number;
      size_t depth;
      unsigned bit;
    };
    llvm::DenseMap<mlir::Operation *, Numbered> numbered;
    for (mlir::scf::ForOp loop : runOutLoops()) {
      std::optional<unsigned> bit;
      // The guard's condition is looked up among the values the loop
      // carries rather than cast to a block argument: a cast instantiated
      // here is the copy the whole module links, and GCC builds this one
      // without inlining the test, which slows every cast elsewhere.
      auto carriedValues = loop.getRegionIterArgs();
      for (mlir::Operation &op : loop.getBody()->without_terminator())
        if (auto guard = mlir::dyn_cast<mlir::scf::IfOp>(op))
          if (auto tested = llvm::find(carriedValues, guard.getCondition());
              tested != carriedValues.end()) {
            bit = static_cast<unsigned>(tested - carriedValues.begin());
            break;
          }
      if (!bit)
        throw std::runtime_error("left_rounds: a loop that runs out its "
                                 "budget has no round under its bit");
      numbered.try_emplace(loop, Numbered{static_cast<int64_t>(numbered.size()),
                                          tripsAround(loop).size(), *bit});
    }
    // The walk reads the path as it comes to each readout: the outcome the
    // kernel's number and iteration of that execution name.
    pulse::Path chosen;
    pulse::BitWalker walker(clock(), chosen);
    // Counting needs no tone: a change of a tone the walk cannot evaluate
    // moves no op in time.
    walker.toneValues = false;
    walker.onReadout = [&](const pulse::Occurrence &occurrence,
                           const pulse::MeasurementKey &key) {
      auto level = levels.find(pulse::kernelReadoutKey(
          occurrence.op, key.iteration, base + position.lookup(occurrence.op)));
      if (level != levels.end())
        chosen[key] = level->second;
      return false;
    };
    // (loop number, iteration around it) -> (rounds started, left).
    std::map<std::pair<int64_t, std::vector<int64_t>>, std::pair<int64_t, bool>>
        counted;
    walker.onBit = [&](mlir::Value target, double bit,
                       const std::vector<int64_t> &iteration) {
      mlir::Operation *owner = nullptr;
      unsigned carried = 0;
      bool entering = false;
      // No cast that tests for a block argument (see above): a value no
      // operation defines is one.
      if (mlir::Operation *def = target.getDefiningOp()) {
        owner = def;
        carried = mlir::cast<mlir::OpResult>(target).getResultNumber();
      } else {
        auto argument = mlir::cast<mlir::BlockArgument>(target);
        // A loop's region arguments: its counter, then what it carries.
        if (argument.getArgNumber() == 0)
          return;
        owner = argument.getOwner()->getParentOp();
        carried = argument.getArgNumber() - 1;
        entering = true;
      }
      auto loop = owner ? numbered.find(owner) : numbered.end();
      if (loop == numbered.end() || carried != loop->second.bit)
        return;
      int64_t number = loop->second.number;
      size_t depth = loop->second.depth;
      if (iteration.size() < depth)
        return;
      auto &[started, left] =
          counted[{number, {iteration.begin(), iteration.begin() + depth}}];
      if (entering)
        started += bit == 0.0;
      else
        left = bit == 1.0;
    };
    auto function = getFuncOp();
    if (!function)
      throw std::runtime_error("no 'main' func in module");
    if (!walker.run(function))
      throw std::runtime_error(walker.error);
    std::vector<LeftRounds> rounds;
    for (const auto &[key, count] : counted)
      rounds.emplace_back(key.first, key.second, count.first, count.second);
    return rounds;
  }

  using ReadoutDrive =
      std::tuple<int64_t, std::vector<int64_t>, double, double, double>;

  /// Every readout on `path` as (readout index, iteration, tone frequency in
  /// Hz, peak amplitude of its pulse, the frequency in Hz its line's tone
  /// started the program at); NaN where a value is not a number.
  std::vector<ReadoutDrive>
  readout_drives(const std::vector<std::vector<int64_t>> &path) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto readouts = readoutOps();
    pulse::Path chosen = toPath(path, readouts);
    std::vector<ReadoutDrive> result;
    pulse::ExecutionWalker walker(clock(), chosen);
    walker.readoutTones = true;
    walker.onReadout = [&](const pulse::Occurrence &occurrence,
                           const pulse::MeasurementKey &key) {
      int64_t index =
          std::distance(readouts.begin(), llvm::find(readouts, occurrence.op));
      auto number = [](const pulse::Affine &value) {
        return value.isConstant() ? value.evaluate({})
                                  : std::numeric_limits<double>::quiet_NaN();
      };
      result.emplace_back(index, key.iteration,
                          number(occurrence.tone.frequencyHz),
                          peakAmplitude(occurrence.op->getOperand(1)),
                          number(occurrence.tone.frameFrequencyHz));
      return false;
    };
    auto function = getFuncOp();
    if (!function)
      throw std::runtime_error("no 'main' func in module");
    if (!walker.run(function))
      walkFailed(walker);
    return result;
  }

  using DriveFrame =
      std::tuple<int64_t, std::vector<int64_t>, int64_t, double, double>;
  using FinalTone = std::tuple<int64_t, std::string, double, double, double>;

  /// Every drive on `path` as (drive index, iteration, start cycles, tone
  /// frequency in Hz, phase in radians it plays with: its tone's frame
  /// phase at its start plus its own phase offset), and the frame each line's
  /// tone ends the walk in as (qudit, "drive" or "readout", frequency in
  /// Hz, phase in radians at `time` ns, `time`); NaN where a value is not a
  /// number. With `outcome` at least 0, a measurement the path gives no
  /// outcome has that one. With `unknown_tones`, a tone is NaN from a change
  /// known only at run time on: an answer not bound yet, or any change on a
  /// branch that waits for one.
  std::pair<std::vector<DriveFrame>, std::vector<FinalTone>>
  drive_frames(const std::vector<std::vector<int64_t>> &path, int64_t outcome,
               bool unknownTones) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto readouts = readoutOps();
    pulse::Path chosen = toPath(path, readouts);
    llvm::DenseMap<mlir::Operation *, int64_t> indexOf;
    module_->walk([&](pulse::DriveOp drive) {
      indexOf.try_emplace(drive, static_cast<int64_t>(indexOf.size()));
    });
    double clockGHz = clock();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto value = [&](const pulse::Affine &a) {
      return a.isConstant() ? a.evaluate({}) : nan;
    };
    std::vector<DriveFrame> drives;
    pulse::ExecutionWalker walker(clockGHz, chosen);
    walker.unknownTones = unknownTones;
    walker.onDrive = [&](const pulse::Occurrence &occurrence) {
      const pulse::ToneState &tone = occurrence.tone;
      double startNs = static_cast<double>(occurrence.startCycles) / clockGHz;
      double offset = 0.0;
      for (llvm::StringRef name : {"phase_offset", "frame_phase_offset"})
        if (auto attr = occurrence.op->getAttrOfType<mlir::FloatAttr>(name))
          offset += attr.getValueAsDouble();
      pulse::Affine phase = tone.phase +
                            (tone.frequencyHz - tone.frameFrequencyHz) *
                                (2.0 * M_PI) * 1.0e-9 *
                                (startNs - tone.timeNs) +
                            pulse::Affine(offset);
      drives.emplace_back(indexOf.lookup(occurrence.op), occurrence.iteration,
                          occurrence.startCycles, value(tone.frequencyHz),
                          value(phase));
    };
    if (outcome >= 0)
      walker.onReadout = [&](const pulse::Occurrence &,
                             const pulse::MeasurementKey &key) {
        chosen.try_emplace(key, outcome);
        return false;
      };
    auto function = getFuncOp();
    if (!function)
      throw std::runtime_error("no 'main' func in module");
    if (!walker.run(function))
      walkFailed(walker);
    std::vector<FinalTone> finals;
    for (auto &[root, tone] : walker.toneStates()) {
      if (!mlir::isa_and_nonnull<pulse::GetDriveLineOp,
                                 pulse::GetReadoutLineOp>(root))
        continue;
      int64_t qudit = pulse::quditOf(root);
      if (qudit < 0)
        continue;
      finals.emplace_back(
          qudit, mlir::isa<pulse::GetDriveLineOp>(root) ? "drive" : "readout",
          value(tone.frequencyHz), value(tone.phase), tone.timeNs);
    }
    std::sort(finals.begin(), finals.end());
    return {std::move(drives), std::move(finals)};
  }

  /// Whether a tone change, or a drive that takes one, lies in the arms of
  /// a branch: then a tone may end one way on one path and another way on
  /// another.
  bool tones_on_branches() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    bool found = false;
    module_->walk([&](mlir::scf::IfOp branch) {
      branch->walk([&](mlir::Operation *inner) {
        llvm::StringRef name = inner->getName().getStringRef();
        if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
            name == "pulse.shift_frequency" || name == "pulse.set_frequency" ||
            inner->hasAttr("frame_phase_offset"))
          found = true;
      });
    });
    return found;
  }

  /// The peak amplitude of a built-in waveform (its operand 1), through
  /// `pulse.scale` by a real number and `pulse.neg`; the numbers may be
  /// computed from constants and bound answers.
  static double peakAmplitude(mlir::Value waveform) {
    double factor = 1.0;
    for (mlir::Operation *op = waveform.getDefiningOp(); op;) {
      llvm::StringRef name = op->getName().getStringRef();
      if (name == "pulse.neg") {
        op = op->getOperand(0).getDefiningOp();
        continue;
      }
      if (name == "pulse.scale") {
        auto scale = pulse::boundNumber(op->getOperand(1));
        if (!scale)
          break;
        factor *= *scale;
        op = op->getOperand(0).getDefiningOp();
        continue;
      }
      if (op->getNumOperands() < 2)
        break;
      if (auto amplitude = pulse::boundNumber(op->getOperand(1)))
        return std::abs(*amplitude * factor);
      break;
    }
    return std::numeric_limits<double>::quiet_NaN();
  }

  using Factor = std::tuple<int64_t, int64_t, std::vector<double>>;
  using Term = std::tuple<double, double, int32_t, std::vector<double>,
                          std::vector<Factor>>;
  using OperatorProgram =
      std::tuple<std::vector<int64_t>, std::vector<Term>, std::vector<Term>,
                 double, double, int64_t, std::string>;

  /// The Hamiltonian and collapse operators pulse-to-qop builds, as data:
  /// (mode extents, Hamiltonian terms, collapse terms, t_start, t_end,
  /// step_count, integrator). A term is (coefficient real, imaginary,
  /// callback kind or 0, callback parameters, factors), and a factor is
  /// (mode, dimension, column-major interleaved complex matrix). Callback
  /// parameters that depend on the program's float arguments are evaluated
  /// at `arguments`. The lowering is kept per set of module attributes, so
  /// evaluating it again at other arguments does not lower again. A module
  /// whose drives are not affine in its float arguments lowers only with
  /// their values in it: its lowering is kept per values.
  OperatorProgram operator_program(const std::vector<double> &arguments) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    const void *key =
        module_->getOperation()->getAttrDictionary().getAsOpaquePointer();
    auto found = programs_.templates.find(key);
    if (found == programs_.templates.end()) {
      if (!arguments.empty() && programs_.refused.count(key))
        return programWithValues(key, arguments);
      if (programs_.templates.size() >= kMaxPrograms)
        programs_.clear();
      try {
        found = programs_.templates.emplace(key, lowerOperatorProgram(*module_))
                    .first;
      } catch (const NeedsValues &) {
        // Refused with the float arguments left as parameters; a module
        // without any has nothing to put in.
        if (arguments.empty())
          throw;
        if (programs_.refused.size() >= kMaxPrograms)
          programs_.clear();
        programs_.refused.insert(key);
        return programWithValues(key, arguments);
      }
    }
    return programAt(found->second, arguments);
  }

  /// The program of the module with `arguments` in place of its float
  /// arguments, lowered once per values.
  OperatorProgram programWithValues(const void *key,
                                    const std::vector<double> &arguments) {
    // By their bits: 0.0 and -0.0 are two sets of values, and a NaN has
    // its place in the order.
    std::vector<uint64_t> bits(arguments.size());
    for (size_t i = 0; i < arguments.size(); ++i)
      bits[i] = llvm::bit_cast<uint64_t>(arguments[i]);
    auto at = std::make_pair(key, std::move(bits));
    auto found = programs_.bound.find(at);
    if (found == programs_.bound.end()) {
      if (programs_.bound.size() >= kMaxPrograms)
        programs_.bound.clear();
      auto bound = withFloatArguments(arguments);
      found = programs_.bound.emplace(at, lowerOperatorProgram(*bound)).first;
    }
    return programAt(found->second, {});
  }

  /// A copy of the module with the float arguments of `main` replaced by
  /// `values`; its schedule stands. The lowering reads a number through
  /// the arithmetic on constants, so nothing is folded.
  mlir::OwningOpRef<mlir::ModuleOp>
  withFloatArguments(const std::vector<double> &values) {
    auto bound = mlir::OwningOpRef<mlir::ModuleOp>(module_->clone());
    auto funcOp = bound->lookupSymbol<mlir::func::FuncOp>("main");
    if (!funcOp)
      throw std::runtime_error("operator_program: no 'main' func in module");
    auto &entryBlock = funcOp.getBody().front();
    mlir::OpBuilder builder(ctx_.get());
    builder.setInsertionPointToStart(&entryBlock);
    size_t next = 0;
    for (mlir::BlockArgument argument : entryBlock.getArguments()) {
      if (!mlir::isa<mlir::FloatType>(argument.getType()))
        continue;
      if (next >= values.size())
        throw std::invalid_argument(
            "operator_program: not enough float arguments");
      mlir::Value constant = mlir::arith::ConstantFloatOp::create(
          builder, funcOp.getLoc(), builder.getF64Type(),
          llvm::APFloat(values[next++]));
      argument.replaceAllUsesWith(constant);
    }
    return bound;
  }

  /// Merge a dictionary attribute, written in MLIR syntax, into the module
  /// attributes, then `then`, another, unless it is empty.
  void set_attributes(const std::string &dictionary,
                      const std::string &then = {}) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    changed();
    auto merge = [&](const std::string &text) {
      auto attr = ContextStore::parsed(ctx_.get(), text);
      auto entries = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(attr);
      if (!entries)
        throw std::invalid_argument("expected an MLIR dictionary attribute");
      // An attribute is uniqued: one the module holds already is not set
      // again, which would rebuild the module's attributes for nothing (a
      // simulation writes every attribute it may write at each interval).
      mlir::Operation *op = module_->getOperation();
      for (mlir::NamedAttribute entry : entries)
        if (op->getAttr(entry.getName()) != entry.getValue())
          op->setAttr(entry.getName(), entry.getValue());
    };
    // The attributes change: whether the module says it holds a coupling
    // line is asked of it again by the next walk.
    __atomic_store_n(&saysCouplingLines_, -1, __ATOMIC_RELAXED);
    merge(dictionary);
    if (!then.empty())
      merge(then);
  }

  std::vector<std::string> param_names() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    std::vector<std::string> names;
    if (auto attr = module_->getOperation()->getAttrOfType<mlir::ArrayAttr>(
            "pulse.param_names")) {
      for (auto a : attr)
        names.push_back(mlir::cast<mlir::StringAttr>(a).getValue().str());
    }
    return names;
  }

  /// specialize(), shared once its arguments recur: the latest few are
  /// kept, while neither this module nor the one kept has changed in place
  /// since. Called with the GIL held; it is released to build.
  nb::object specialize_shared(
      const std::vector<double> &f64_args, const std::vector<int64_t> &i64_args,
      const std::string &schedule, int64_t maxDrives, int64_t maxReadouts,
      int64_t readoutLatency, int64_t switchPenalty,
      const std::vector<int64_t> &carriers,
      std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
          frequencies,
      const std::string &device,
      std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
          readoutFrequencies = std::nullopt) {
    Slots slots{carriers};
    if (!carriers.empty()) {
      if (!frequencies)
        throw std::invalid_argument(
            "specialize: carriers need the device's frequencies");
      slots.frequencies = frequencies->data();
      slots.count = frequencies->shape(0);
      if (readoutFrequencies) {
        slots.readoutFrequencies = readoutFrequencies->data();
        slots.readoutCount = readoutFrequencies->shape(0);
      }
    }
    // By bits, so that -0.0 and 0.0, or two NaNs, are told apart. A device
    // stands for the frequencies its carriers are bound with.
    llvm::SmallString<192> key;
    auto put = [&key](const void *data, size_t size) {
      key.append(static_cast<const char *>(data),
                 static_cast<const char *>(data) + size);
    };
    size_t counts[3] = {f64_args.size(), i64_args.size(), carriers.size()};
    int64_t options[4] = {maxDrives, maxReadouts, readoutLatency,
                          switchPenalty};
    put(counts, sizeof counts);
    put(f64_args.data(), 8 * f64_args.size());
    put(i64_args.data(), 8 * i64_args.size());
    put(carriers.data(), 8 * carriers.size());
    put(options, sizeof options);
    key += schedule;
    if (!carriers.empty())
      key += device;

    uint64_t version = version_.load();
    // Released outside the lock, before building, so that their memory can
    // be reused.
    std::vector<nb::object> dropped;
    bool keep = false;
    {
      nb::ft_lock_guard guard(specialized_.mutex);
      auto &entries = specialized_.entries;
      for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (llvm::StringRef(it->key) != key.str())
          continue;
        if (it->version == version &&
            nb::inst_ptr<PulseModule>(it->module)->version_.load() ==
                it->moduleVersion) {
          std::rotate(it, it + 1, entries.end());
          return entries.back().module;
        }
        dropped.push_back(std::move(it->module));
        entries.erase(it);
        keep = true;
        break;
      }
      if (!keep) {
        size_t hash = llvm::hash_value(key.str()) | 1;
        auto &missed = specialized_.missed;
        auto seen = std::find(missed.begin(), missed.end(), hash);
        if (seen != missed.end()) {
          *seen = 0;
          keep = true;
        } else {
          missed[specialized_.nextMissed] = hash;
          specialized_.nextMissed =
              (specialized_.nextMissed + 1) % missed.size();
        }
      }
      size_t room = specialized_.maxEntries;
      int64_t ops = specialized_.ops.load();
      if (ops > 0)
        room = std::min<size_t>(
            room, std::max<int64_t>(specialized_.maxOps / ops, 1));
      if (keep && entries.size() >= room) {
        size_t drop = entries.size() + 1 - std::max<size_t>(room, 1);
        for (size_t i = 0; i < drop; ++i)
          dropped.push_back(std::move(entries[i].module));
        entries.erase(entries.begin(), entries.begin() + drop);
      }
    }
    dropped.clear();

    PulseModule built = [&] {
      nb::gil_scoped_release release;
      return specialize(f64_args, i64_args, schedule, maxDrives, maxReadouts,
                        readoutLatency, switchPenalty, slots);
    }();
    nb::object result = nb::cast(std::move(built), nb::rv_policy::move);
    if (!keep || specialized_.maxEntries == 0 || specialized_.maxOps == 0)
      return result;
    nb::ft_lock_guard guard(specialized_.mutex);
    auto &entries = specialized_.entries;
    for (auto &entry : entries)
      if (llvm::StringRef(entry.key) == key.str())
        return entry.module;
    entries.push_back({key.str().str(), version,
                       nb::inst_ptr<PulseModule>(result)->version_.load(),
                       result});
    return result;
  }

  /// (specialized modules kept, at most how many, at most how many ops in
  /// all); a non-negative argument sets that bound.
  std::tuple<size_t, size_t, int64_t> specialized_cache(int64_t entries,
                                                        int64_t ops) {
    std::vector<nb::object> dropped;
    nb::ft_lock_guard guard(specialized_.mutex);
    if (entries >= 0)
      specialized_.maxEntries = static_cast<size_t>(entries);
    if (ops >= 0)
      specialized_.maxOps = ops;
    if (entries >= 0 || ops >= 0) {
      for (auto &entry : specialized_.entries)
        dropped.push_back(std::move(entry.module));
      specialized_.entries.clear();
      specialized_.missed.fill(0);
    }
    return {specialized_.entries.size(), specialized_.maxEntries,
            specialized_.maxOps};
  }

  /// Count what specialize() keeps of this module until it changes: its
  /// ops, whether it has work for the pass that places changes of a tone's
  /// phase or frequency, which lines each runtime qudit takes and which
  /// lines the control system lists. Called with the module's lock held.
  void countSpecialized() {
    if (specialized_.ops.load() >= 0)
      return;
    int64_t ops = 0;
    source().walk([&](mlir::Operation *) { ++ops; });
    specialized_.frameChanges = pulse::hasFrameChangeWork(source());
    specialized_.slotLines.clear();
    specialized_.listedLines.clear();
    auto note = [](llvm::SmallVector<uint8_t> &table, int64_t at,
                   uint8_t lines) {
      if (at < 0)
        return;
      if (table.size() <= static_cast<size_t>(at))
        table.resize(at + 1, 0);
      table[at] |= lines;
    };
    pulse::ControlSystemAttr system = pulse::controlSystemOf(*module_);
    auto main = module_->lookupSymbol<mlir::func::FuncOp>("main");
    if (system && main && !system.getLines().empty()) {
      mlir::Block &entry = main.getBody().front();
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        auto slot = main.getArgAttrOfType<mlir::IntegerAttr>(i, "pulse.slot");
        if (!slot)
          continue;
        // A use that is not the drive or the readout line counts as both.
        for (mlir::Operation *user : entry.getArgument(i).getUsers())
          note(specialized_.slotLines, slot.getInt(),
               mlir::isa<pulse::GetDriveLineOp>(user)     ? kDriveLine
               : mlir::isa<pulse::GetReadoutLineOp>(user) ? kReadoutLine
                                                          : kBothLines);
      }
      if (!specialized_.slotLines.empty())
        for (pulse::LineAttr line : system.getLines())
          for (int64_t qudit : line.getQudits())
            note(specialized_.listedLines, qudit,
                 line.getKind() == pulse::LineKind::Drive ? kDriveLine
                                                          : kReadoutLine);
    }
    specialized_.ops.store(ops);
  }

  /// Whether the carriers of `slots` give a runtime qudit a line the
  /// module's control system lists: one with a delay, or one of several
  /// controllers, each with its grid and latencies. The schedule of a
  /// module placed on such a line counts them, which the schedule of the
  /// module without carriers could not. A few steps per slot, whatever the
  /// number of lines: what it reads is counted once per module
  /// (countSpecialized).
  bool placedOnListedLine(const Slots &slots) {
    countSpecialized();
    const auto &listed = specialized_.listedLines;
    if (listed.empty())
      return false;
    const auto &taken = specialized_.slotLines;
    size_t count = std::min(taken.size(), slots.carriers.size());
    for (size_t k = 0; k < count; ++k) {
      int64_t carrier = slots.carriers[k];
      if (carrier >= 0 && static_cast<size_t>(carrier) < listed.size() &&
          (taken[k] & listed[carrier]) != 0)
        return true;
    }
    return false;
  }

  /// Bind each qref argument of *module* to its slot's carrier, as a static
  /// qudit is allocated, and give its lines the carrier's frequencies.
  static void bindSlots(mlir::ModuleOp module, const Slots &slots) {
    auto funcOp = module.lookupSymbol<mlir::func::FuncOp>("main");
    if (!funcOp)
      throw std::runtime_error("specialize: no 'main' func in module");
    auto &entryBlock = funcOp.getBody().front();
    mlir::OpBuilder builder(module.getContext());
    builder.setInsertionPointToStart(&entryBlock);
    int64_t n = 0;
    if (auto attr =
            module->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count"))
      n = attr.getInt();
    for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i) {
      auto slot = funcOp.getArgAttrOfType<mlir::IntegerAttr>(i, "pulse.slot");
      if (!slot)
        continue;
      int64_t k = slot.getInt();
      if (k < 0 || k >= static_cast<int64_t>(slots.carriers.size()))
        throw std::invalid_argument("specialize: no carrier for slot " +
                                    std::to_string(k));
      int64_t carrier = slots.carriers[k];
      if (carrier < 0 || carrier >= static_cast<int64_t>(slots.count))
        throw std::invalid_argument("specialize: carrier " +
                                    std::to_string(carrier) +
                                    " has no frequency");
      n = std::max(n, carrier + 1);
      auto arg = entryBlock.getArgument(i);
      if (arg.use_empty())
        continue;
      auto qubit = builder.getI64IntegerAttr(carrier);
      auto frequency = builder.getF64FloatAttr(slots.frequencies[carrier]);
      auto readoutFrequency =
          static_cast<size_t>(carrier) < slots.readoutCount
              ? builder.getF64FloatAttr(slots.readoutFrequencies[carrier])
              : frequency;
      for (mlir::Operation *user : arg.getUsers())
        if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(user)) {
          user->setAttr("frequency_hz", mlir::isa<pulse::GetReadoutLineOp>(user)
                                            ? readoutFrequency
                                            : frequency);
          user->setAttr("pulse.slot", slot);
        }
      auto alloc = pulse::QuditAllocOp::create(
          builder, funcOp.getLoc(), pulse::QuditType::get(module.getContext()),
          qubit);
      arg.replaceAllUsesWith(alloc.getResult());
    }
    module->setAttr("pulse.qudit_count", builder.getI64IntegerAttr(n));
    module->setAttr(
        pulse::kQuantumSystemAttr,
        pulse::quantumSystemAt(
            module.getContext(),
            llvm::ArrayRef<double>(slots.frequencies, static_cast<size_t>(n))));
  }

  /// Make `main` take no arguments, once every use of them is replaced.
  static void dropArguments(mlir::ModuleOp module) {
    dropArguments(module.lookupSymbol<mlir::func::FuncOp>("main"));
  }

  static void dropArguments(mlir::func::FuncOp funcOp) {
    auto &entryBlock = funcOp.getBody().front();
    while (entryBlock.getNumArguments() > 0)
      entryBlock.eraseArgument(entryBlock.getNumArguments() - 1);
    funcOp.setType(mlir::FunctionType::get(funcOp.getContext(), {}, {}));
    if (funcOp.getArgAttrsAttr())
      funcOp.removeArgAttrsAttr();
  }

  static void dropQrefArguments(mlir::ModuleOp module) {
    auto funcOp = module.lookupSymbol<mlir::func::FuncOp>("main");
    llvm::BitVector qrefs(funcOp.getNumArguments());
    for (auto [i, type] : llvm::enumerate(funcOp.getArgumentTypes()))
      if (mlir::isa<pulse::QuditType>(type))
        qrefs.set(i);
    (void)funcOp.eraseArguments(qrefs);
  }

  /// This module with its runtime qudits bound to *carriers*, and its float
  /// arguments kept: a simulation evaluates it at each call's values.
  /// With `policy` (and the scheduler's limits), a module placed on a line
  /// its control system lists is scheduled again from its source, as
  /// specialize() does; without, the schedule stands as written.
  PulseModule place_carriers(
      const std::vector<int64_t> &carriers,
      nb::ndarray<const double, nb::ndim<1>, nb::c_contig> frequencies,
      std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
          readoutFrequencies,
      const std::string &policy = "", int64_t maxDrives = 4,
      int64_t maxReadouts = 2, int64_t readoutLatency = 0,
      int64_t switchPenalty = 0) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    Slots slots{carriers};
    slots.frequencies = frequencies.data();
    slots.count = frequencies.shape(0);
    if (readoutFrequencies) {
      slots.readoutFrequencies = readoutFrequencies->data();
      slots.readoutCount = readoutFrequencies->shape(0);
    }
    if (!policy.empty() && placedOnListedLine(slots)) {
      auto placed = mlir::OwningOpRef<mlir::ModuleOp>(source().clone());
      bindSlots(*placed, slots);
      dropQrefArguments(*placed);
      PulseModule result(ctx_, std::move(placed));
      result.shape_ = shape_;
      result.saysCouplingLines_ = saysCouplingLines_;
      result.runTime_ = runTime_;
      result.keepSource();
      try {
        runSchedule(*result.module_, true, policy, maxDrives, maxReadouts,
                    readoutLatency, switchPenalty, "pulse scheduling failed");
      } catch (const std::runtime_error &error) {
        pulse::rethrowPastProgramLimit(error);
      }
      result.verified();
      return result;
    }
    auto owning = mlir::OwningOpRef<mlir::ModuleOp>(module_->clone());
    bindSlots(*owning, slots);
    dropQrefArguments(*owning);
    PulseModule result(ctx_, std::move(owning));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    if (source_) {
      result.source_ = mlir::OwningOpRef<mlir::ModuleOp>(source_->clone());
      bindSlots(*result.source_, slots);
      dropQrefArguments(*result.source_);
    }
    return result;
  }

  /// Folds the float arithmetic (addf, subf, mulf, divf, negf) whose
  /// operands are constants, as values put in by with_values() leave it,
  /// in walk order (an op's operands are folded before it): no loop,
  /// branch or timed op changes, so the schedule stays as it is.
  void fold_arithmetic() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    llvm::SmallVector<mlir::Operation *> ops;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<mlir::arith::AddFOp, mlir::arith::SubFOp,
                    mlir::arith::MulFOp, mlir::arith::DivFOp,
                    mlir::arith::NegFOp>(op))
        ops.push_back(op);
    });
    mlir::OpBuilder builder(ctx_.get());
    bool folded = false;
    for (mlir::Operation *op : ops) {
      if (!op->getResult(0).getType().isF64())
        continue;
      llvm::APFloat x(0.0), y(0.0);
      if (!mlir::matchPattern(op->getOperand(0), mlir::m_ConstantFloat(&x)))
        continue;
      bool unary = mlir::isa<mlir::arith::NegFOp>(op);
      if (!unary &&
          !mlir::matchPattern(op->getOperand(1), mlir::m_ConstantFloat(&y)))
        continue;
      double a = x.convertToDouble(), b = unary ? 0.0 : y.convertToDouble();
      double value = a / b;
      if (unary)
        value = -a;
      else if (mlir::isa<mlir::arith::AddFOp>(op))
        value = a + b;
      else if (mlir::isa<mlir::arith::SubFOp>(op))
        value = a - b;
      else if (mlir::isa<mlir::arith::MulFOp>(op))
        value = a * b;
      builder.setInsertionPoint(op);
      op->getResult(0).replaceAllUsesWith(mlir::arith::ConstantFloatOp::create(
          builder, op->getLoc(), builder.getF64Type(), llvm::APFloat(value)));
      op->erase();
      folded = true;
    }
    if (!folded)
      return;
    // A fold keeps a verified module valid: it is not verified again.
    bool verified = verified_ == version_.load();
    changed();
    if (verified)
      this->verified();
  }

  /// This module with its float arguments replaced by `f64_args`, in order,
  /// and its schedule as it is: a loaded program's values, which set no
  /// length, put in without scheduling it again.
  [[gnu::cold, gnu::noinline]] PulseModule
  with_values(const std::vector<double> &f64_args,
              const std::map<int64_t, std::vector<double>> &samples = {}) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    auto owning = mlir::OwningOpRef<mlir::ModuleOp>(module_->clone());
    auto funcOp = owning->lookupSymbol<mlir::func::FuncOp>("main");
    if (!funcOp)
      throw std::runtime_error("with_values: no 'main' func in module");
    mlir::Block &entryBlock = funcOp.getBody().front();
    // One f64 per value, and for a waveform value its samples (`samples`,
    // by argument; its f64 is not read).
    if (entryBlock.getNumArguments() != f64_args.size() ||
        !llvm::all_of(llvm::enumerate(entryBlock.getArgumentTypes()),
                      [&](auto indexed) {
                        auto [index, type] = indexed;
                        return type.isF64() ||
                               (mlir::isa<pulse::WaveformType>(type) &&
                                samples.count(static_cast<int64_t>(index)));
                      }))
      throw std::invalid_argument(
          "with_values: main takes other arguments than one f64 or one "
          "waveform's samples per value");
    mlir::OpBuilder builder(ctx_.get());
    builder.setInsertionPointToStart(&entryBlock);
    for (auto [index, arg, value] :
         llvm::enumerate(entryBlock.getArguments(), f64_args)) {
      if (mlir::isa<pulse::WaveformType>(arg.getType())) {
        const std::vector<double> &given =
            samples.at(static_cast<int64_t>(index));
        llvm::SmallVector<mlir::Attribute> numbers;
        numbers.reserve(given.size());
        for (double sample : given)
          numbers.push_back(builder.getF64FloatAttr(sample));
        auto made = pulse::CustomSamplesOp::create(
            builder, funcOp.getLoc(), arg.getType(),
            builder.getArrayAttr(numbers), mlir::DenseI64ArrayAttr());
        arg.replaceAllUsesWith(made.getResult());
        continue;
      }
      arg.replaceAllUsesWith(mlir::arith::ConstantFloatOp::create(
          builder, funcOp.getLoc(), builder.getF64Type(),
          llvm::APFloat(value)));
    }
    dropArguments(funcOp);
    PulseModule result(ctx_, std::move(owning));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.runTime_ = runTime_;
    if (verified_ == version_.load())
      result.verified();
    return result;
  }

  PulseModule specialize(const std::vector<double> &f64_args,
                         const std::vector<int64_t> &i64_args,
                         const std::string &schedule = "alap",
                         int64_t maxDrives = 4, int64_t maxReadouts = 2,
                         int64_t readoutLatency = 0, int64_t switchPenalty = 0,
                         const Slots &slots = {}) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    countSpecialized();
    bool placed = !slots.carriers.empty();
    bool numeric = false;
    if (placed)
      if (auto main = module_->lookupSymbol<mlir::func::FuncOp>("main"))
        for (mlir::Type type : main.getArgumentTypes())
          numeric |= !mlir::isa<pulse::QuditType>(type);
    if (placed && !numeric) {
      // Nothing folds. Lines placed where the control system lists none
      // move no op, and the schedule stands; with one on a listed line, the
      // module is scheduled again from its source with its lines placed,
      // as the same kernel written for those qudits is.
      bool listed = placedOnListedLine(slots);
      auto owning = mlir::OwningOpRef<mlir::ModuleOp>(
          listed ? source().clone() : module_->clone());
      bindSlots(*owning, slots);
      dropArguments(*owning);
      PulseModule result(ctx_, std::move(owning));
      result.shape_ = shape_;
      result.saysCouplingLines_ = saysCouplingLines_;
      if (!listed) {
        if (source_) {
          result.source_ = mlir::OwningOpRef<mlir::ModuleOp>(source_->clone());
          bindSlots(*result.source_, slots);
          dropArguments(*result.source_);
        }
        return result;
      }
      result.runTime_ = runTime_;
      result.keepSource();
      try {
        runSchedule(*result.module_, true, schedule, maxDrives, maxReadouts,
                    readoutLatency, switchPenalty,
                    "specialize: pass pipeline failed",
                    specialized_.frameChanges, verifyEverything());
      } catch (const std::runtime_error &error) {
        pulse::rethrowPastProgramLimit(error);
      }
      result.verified();
      return result;
    }
    // A module that keeps its lengths (kept_module), or one kept for them:
    // the text of what it makes puts its constants in one order.
    ensureLengths();
    const LastLengths &last = *lastLengths_;
    bool lengths = isKept() || (!placed && last.reuses);
    // The float arguments that set no length (amplitudes, phases,
    // frequencies, waveform shapes) are put in once the module is
    // scheduled: what the schedule holds, its ops and its lines, depends on
    // the kernel's code and its lengths, never on these values.
    // Values that reach no op a constant could fold away are put in before,
    // as the program they give is the same either way.
    const bool values = last.values && last.fixed.size() == f64_args.size();
    // A module scheduled with these options, unchanged since, whose
    // lengths are all put in already (the module kept for them, or one
    // without any), is what scheduling it again gives: its values are put
    // into a copy.
    const bool scheduled = values && !placed &&
                           (isKept() || last.lengths == 0) &&
                           scheduledAs(schedule, maxDrives, maxReadouts,
                                       readoutLatency, switchPenalty);
    // The values are put in after the schedule when the module is scheduled
    // already, and when one could fold away an op.
    const bool split = values && (scheduled || last.folds);
    auto clonedModule = scheduled ? module_->clone() : source().clone();
    auto funcOp = clonedModule.lookupSymbol<mlir::func::FuncOp>("main");
    if (!funcOp)
      throw std::runtime_error("specialize: no 'main' func in module");
    if (placed)
      bindSlots(clonedModule, slots);

    auto &entryBlock = funcOp.getBody().front();
    auto loc = funcOp.getLoc();
    mlir::OpBuilder builder(ctx_.get());
    builder.setInsertionPointToStart(&entryBlock);

    size_t f64Idx = 0, i64Idx = 0;
    auto f64Ty = builder.getF64Type();
    llvm::SmallVector<mlir::Value> bound;
    // (argument number, value) of the values put in after the schedule.
    llvm::SmallVector<std::pair<unsigned, double>, 8> later;

    for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i) {
      auto arg = entryBlock.getArgument(i);
      mlir::Value replacement;
      if (mlir::isa<pulse::QuditType>(arg.getType())) {
        if (!arg.use_empty())
          throw std::invalid_argument(
              "specialize: runtime qudits need carriers");
        continue;
      }
      if (arg.getType().isInteger(64)) {
        if (i64Idx >= i64_args.size())
          throw std::runtime_error("specialize: not enough i64 arguments");
        replacement = mlir::arith::ConstantIntOp::create(
            builder, loc, i64_args[i64Idx++], 64);
      } else {
        if (f64Idx >= f64_args.size())
          throw std::runtime_error("specialize: not enough f64 arguments");
        if (split && !last.fixed[f64Idx]) {
          later.emplace_back(i, f64_args[f64Idx++]);
          continue;
        }
        replacement = mlir::arith::ConstantFloatOp::create(
            builder, loc, f64Ty, llvm::APFloat(f64_args[f64Idx++]));
        bound.push_back(replacement);
      }
      arg.replaceAllUsesWith(replacement);
    }

    if (later.empty())
      dropArguments(funcOp);

    auto owning = mlir::OwningOpRef<mlir::ModuleOp>(clonedModule);
    PulseModule result(ctx_, std::move(owning));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.runTime_ = runTime_;
    if (scheduled) {
      if (source_) {
        result.source_ = mlir::OwningOpRef<mlir::ModuleOp>(source_->clone());
        if (placed)
          bindSlots(*result.source_, slots);
      }
    } else {
      // Fold parameter expressions before deriving concrete durations.
      foldBinding(*result.module_, bound, placed);
      if (last.values && !split)
        positiveZeros(funcOp);
      result.keepSource();
      try {
        runSchedule(*result.module_, true, schedule, maxDrives, maxReadouts,
                    readoutLatency, switchPenalty,
                    "specialize: pass pipeline failed",
                    specialized_.frameChanges, verifyEverything());
      } catch (const std::runtime_error &error) {
        // Values that take the schedule past a controller's longest program
        // are what is wrong: an error of the values.
        pulse::rethrowPastProgramLimit(error);
      }
    }
    if (!later.empty()) {
      if (scheduled && result.source_) {
        // The module before scheduling takes the values put in before it.
        auto main = result.source_->lookupSymbol<mlir::func::FuncOp>("main");
        mlir::Block &entry = main.getBody().front();
        mlir::OpBuilder at(ctx_.get());
        at.setInsertionPointToStart(&entry);
        size_t f = 0, n = 0;
        for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
          mlir::BlockArgument arg = entry.getArgument(i);
          if (mlir::isa<pulse::QuditType>(arg.getType()))
            continue;
          if (arg.getType().isInteger(64)) {
            arg.replaceAllUsesWith(
                mlir::arith::ConstantIntOp::create(at, loc, i64_args[n++], 64));
            continue;
          }
          double value = f64_args[f++];
          if (!last.fixed[f - 1])
            continue;
          arg.replaceAllUsesWith(mlir::arith::ConstantFloatOp::create(
              at, loc, f64Ty, llvm::APFloat(value)));
        }
      }
      if (result.source_)
        putValues(*result.source_, later);
      putValues(*result.module_, later);
    } else if (scheduled && result.source_) {
      dropArguments(*result.source_);
    }
    // Its text has the constants in the order the module kept for its
    // lengths gives them too, once it is printed.
    if (lengths)
      result.sortOnPrint_ = true;
    // Verified, or trusted as the verified module it is rescheduled from.
    result.verified();
    return result;
  }

  /// Put `values` ((argument number, value) of main) into `module`, which
  /// is scheduled: each becomes a constant, the arithmetic computed from it
  /// is folded, and no op of the pulse dialect is folded or rewritten, so
  /// that the program keeps every op and line whatever the values. A zero
  /// is put in as +0.0. Then main takes no arguments.
  void putValues(mlir::ModuleOp module,
                 llvm::ArrayRef<std::pair<unsigned, double>> values) {
    auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
    mlir::Block &entry = main.getBody().front();
    mlir::OpBuilder builder(ctx_.get());
    builder.setInsertionPointToStart(&entry);
    llvm::SmallVector<mlir::Value, 16> open;
    for (auto [index, value] : values) {
      mlir::BlockArgument arg = entry.getArgument(index);
      if (arg.use_empty())
        continue;
      mlir::Value constant = mlir::arith::ConstantFloatOp::create(
          builder, main.getLoc(), builder.getF64Type(),
          llvm::APFloat(value == 0.0 ? 0.0 : value));
      arg.replaceAllUsesWith(constant);
      open.push_back(constant);
    }
    dropArguments(main);
    // Fold the ops outside the pulse dialect that compute from the values,
    // each once all its operands are constants; what they fold to is put
    // at the start of main, a zero as +0.0 (-x of x = 0 gives -0.0).
    mlir::Dialect *pulseDialect = ctx_->getLoadedDialect<pulse::PulseDialect>();
    llvm::SmallVector<mlir::Operation *, 32> work;
    auto reach = [&](mlir::Value value) {
      for (mlir::Operation *user : value.getUsers())
        if (user->getDialect() != pulseDialect && user->getNumRegions() == 0)
          work.push_back(user);
    };
    for (mlir::Value value : open)
      reach(value);
    llvm::SmallVector<mlir::Attribute, 4> operands;
    llvm::SmallVector<mlir::OpFoldResult, 2> folded;
    // Folded and erased: a stale entry of the work list is skipped.
    llvm::SmallPtrSet<mlir::Operation *, 16> erased;
    while (!work.empty()) {
      mlir::Operation *op = work.pop_back_val();
      if (erased.contains(op))
        continue;
      operands.clear();
      bool constant = true;
      for (mlir::Value operand : op->getOperands()) {
        mlir::Attribute attr;
        if (!mlir::matchPattern(operand, mlir::m_Constant(&attr))) {
          constant = false;
          break;
        }
        operands.push_back(attr);
      }
      folded.clear();
      if (!constant || mlir::failed(op->fold(operands, folded)) ||
          folded.size() != op->getNumResults())
        continue;
      llvm::SmallVector<mlir::Value, 2> made;
      for (auto [result, fold] : llvm::zip(op->getResults(), folded)) {
        if (auto value = llvm::dyn_cast<mlir::Value>(fold)) {
          if (value == result)
            break; // folded in place: kept as it is
          made.push_back(value);
          continue;
        }
        mlir::Attribute attr = llvm::cast<mlir::Attribute>(fold);
        if (auto real = mlir::dyn_cast<mlir::FloatAttr>(attr);
            real && real.getValue().isNegZero())
          attr = mlir::FloatAttr::get(real.getType(), 0.0);
        mlir::Operation *materialized = op->getDialect()->materializeConstant(
            builder, attr, result.getType(), op->getLoc());
        if (!materialized)
          break;
        made.push_back(materialized->getResult(0));
      }
      if (made.size() != op->getNumResults())
        continue;
      for (auto [result, value] : llvm::zip(op->getResults(), made)) {
        result.replaceAllUsesWith(value);
        reach(value);
      }
      erased.insert(op);
      op->erase();
    }
    positiveZeros(main);
  }

  /// The zeros that folding put at the start of main as -0.0 (of -x for
  /// x = 0), as +0.0: a value put in is exported as putValues() puts it.
  static void positiveZeros(mlir::func::FuncOp main) {
    // Attributes are unique: a -0.0 of f64 is one attribute of the context,
    // looked up once per context and thread.
    mlir::MLIRContext *context = main.getContext();
    thread_local mlir::MLIRContext *of = nullptr;
    thread_local mlir::Attribute negative;
    if (of != context) [[unlikely]] {
      negative = mlir::Builder(context).getF64FloatAttr(-0.0);
      of = context;
    }
    for (mlir::Operation &op : main.getBody().front()) {
      auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op);
      if (!constant)
        break;
      // The attribute as stored: no cast, no interface lookup.
      if (mlir::Attribute(constant.getProperties().value) != negative)
          [[likely]]
        continue;
      // A context made where an earlier one was may hold another
      // attribute where that one's -0.0 was: the value says.
      auto real = mlir::dyn_cast<mlir::FloatAttr>(constant.getValueAttr());
      if (real && real.getValue().isNegZero())
        constant.setValueAttr(mlir::Builder(context).getF64FloatAttr(0.0));
    }
  }

  /// Whether the module was scheduled with these options (by schedule(),
  /// with_line_delays() or as the module kept for a call's lengths) and is
  /// unchanged since.
  bool scheduledAs(const std::string &schedule, int64_t maxDrives,
                   int64_t maxReadouts, int64_t readoutLatency,
                   int64_t switchPenalty) const {
    if (!keptState_ || !keptState_->scheduledAs ||
        keptState_->scheduledAs->version != version_.load())
      return false;
    bool rcp = schedule == "rcp" || schedule == "alap_rcp";
    const ScheduledAs &as = *keptState_->scheduledAs;
    return as.schedule == schedule && as.readoutLatency == readoutLatency &&
           (!rcp ||
            (as.maxDrives == maxDrives && as.maxReadouts == maxReadouts &&
             as.switchPenalty == switchPenalty));
  }

  void noteScheduledAs(const std::string &schedule, int64_t maxDrives,
                       int64_t maxReadouts, int64_t readoutLatency,
                       int64_t switchPenalty) {
    keptState().scheduledAs =
        ScheduledAs{schedule,       maxDrives,     maxReadouts,
                    readoutLatency, switchPenalty, version_.load()};
  }

  /// Whether a call of this module may take the module kept for its
  /// lengths (kept_module): its schedule depends on some of its float
  /// arguments (lengths) and not on all of them.
  bool keeps_lengths() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    ensureLengths();
    return lastLengths_->reuses;
  }

  /// For a call with float arguments `f64_args`, of a module whose schedule
  /// depends on some of them (lengths) and not on the others (amplitudes,
  /// phases, frequencies and other waveform parameters): the module with
  /// the call's lengths put in and scheduled, its arguments kept, or None.
  /// The latest few are kept (kKeptModules): a call with the lengths of one
  /// needs no schedule. Its specialize() is the specialize() of this module
  /// with the call's values, as both put the other values in once the
  /// module is scheduled. None for a module whose schedule depends on none
  /// of its values or on all of them, and for values that are not finite.
  /// Called with the GIL held.
  nb::object kept_module(const std::vector<double> &f64_args,
                         const std::string &schedule, int64_t maxDrives,
                         int64_t maxReadouts, int64_t readoutLatency,
                         int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    return keptFor(f64_args, {schedule, maxDrives, maxReadouts, readoutLatency,
                              switchPenalty});
  }

  /// The module the last kept_call() took when this call's lengths are
  /// that call's, else None; it makes and keeps nothing. Called with the GIL
  /// held.
  nb::object kept_peek(const std::vector<double> &f64_args) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    ensureLengths();
    LastLengths &last = *lastLengths_;
    if (!last.callTaken || f64_args.size() != last.fixed.size())
      return nb::none();
    size_t j = 0;
    for (size_t k = 0; k < f64_args.size(); ++k)
      if (last.fixed[k] &&
          std::bit_cast<uint64_t>(f64_args[k]) != last.callLengths[j++])
        return nb::none();
    return last.callTimed;
  }

  /// kept_module() with the schedule options keep_schedule() gave: those
  /// of every call of a module compiled with one set of options.
  /// `recurred`: whether calls after the last one that made a module took
  /// it too (the frontend takes it for them without asking): a module made
  /// for new lengths is then kept with the latest few.
  nb::object kept_call(const std::vector<double> &f64_args, bool recurred) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    if (!keptState_ || !keptState_->keptSchedule) [[unlikely]]
      return nb::none();
    nb::object taken = kept_peek(f64_args);
    if (!taken.is_none())
      return taken;
    LastLengths &last = *lastLengths_;
    if (recurred && !last.fresh.key.empty() && last.callTimed.is_valid() &&
        last.callTimed.is(last.fresh.timed))
      keepFresh();
    // Not held for the last call any more: a module let go here frees its
    // memory before another is made.
    last.callTaken = false;
    last.callTimed = nb::object();
    nb::object timed = keptFor(f64_args, *keptState_->keptSchedule);
    last.callTaken = !timed.is_none();
    if (last.callTaken) {
      last.callTimed = timed;
      last.callLengths.clear();
      for (size_t k = 0; k < f64_args.size(); ++k)
        if (last.fixed[k])
          last.callLengths.push_back(std::bit_cast<uint64_t>(f64_args[k]));
    } else {
      last.callTimed = nb::object();
    }
    return timed;
  }

  /// Where the lengths are among a call's float arguments, for a module
  /// whose calls take the module kept for their lengths; else none.
  std::vector<size_t> length_positions() {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    ensureLengths();
    std::vector<size_t> positions;
    if (lastLengths_->reuses)
      for (size_t k = 0; k < lastLengths_->fixed.size(); ++k)
        if (lastLengths_->fixed[k])
          positions.push_back(k);
    return positions;
  }

  /// The schedule options kept_call() schedules with.
  void keep_schedule(const std::string &schedule, int64_t maxDrives,
                     int64_t maxReadouts, int64_t readoutLatency,
                     int64_t switchPenalty) {
    std::lock_guard<std::recursive_mutex> guard(*lock_);
    keptState().keptSchedule = KeptSchedule{schedule, maxDrives, maxReadouts,
                                            readoutLatency, switchPenalty};
  }

private:
  /// Into `key`, a call's lengths (the float arguments readLengths() marks)
  /// and its schedule options; false, and nothing, for a module whose calls
  /// cannot take a kept module. Called with the lock held, after
  /// ensureLengths().
  struct KeptSchedule {
    std::string schedule;
    int64_t maxDrives, maxReadouts, readoutLatency, switchPenalty;
  };

  bool lengthsKey(llvm::SmallString<128> &key,
                  const std::vector<double> &f64_args,
                  const KeptSchedule &options) const {
    const LastLengths &last = *lastLengths_;
    if (!last.reuses || f64_args.size() != last.fixed.size())
      return false;
    auto put = [&key](const void *data, size_t size) {
      key.append(static_cast<const char *>(data),
                 static_cast<const char *>(data) + size);
    };
    for (size_t k = 0; k < f64_args.size(); ++k)
      if (last.fixed[k])
        put(&f64_args[k], 8);
    int64_t numbers[4] = {options.maxDrives, options.maxReadouts,
                          options.readoutLatency, options.switchPenalty};
    put(numbers, sizeof numbers);
    key += options.schedule;
    return true;
  }

  /// kept_module() for `options`. Called with the lock and the GIL held.
  nb::object keptFor(const std::vector<double> &f64_args,
                     const KeptSchedule &options) {
    ensureLengths();
    for (double value : f64_args)
      if (!std::isfinite(value)) [[unlikely]]
        return nb::none();
    llvm::SmallString<128> key;
    if (!lengthsKey(key, f64_args, options))
      return nb::none();
    // The latest few, by their lengths and options: a call whose lengths
    // and options one of them has takes it, and a call with others makes
    // its own, so that lengths that alternate each keep theirs.
    LastLengths &last = *lastLengths_;
    auto &kept = last.kept;
    for (auto it = kept.begin(); it != kept.end(); ++it)
      if (llvm::StringRef(it->key) == key.str()) {
        std::rotate(it, it + 1, kept.end());
        return kept.back().timed;
      }
    // Whether a call came with these lengths lately, by the key's hash
    // among the latest lengths seen.
    size_t hash = llvm::hash_value(key.str()) | 1;
    auto &seen = last.seen;
    auto found = std::find(seen.begin(), seen.end(), hash);
    bool before = found != seen.end();
    if (!before) {
      seen[last.nextSeen] = hash;
      last.nextSeen = (last.nextSeen + 1) % seen.size();
    }
    LastLengths::Kept &fresh = last.fresh;
    if (!fresh.key.empty() && llvm::StringRef(fresh.key) == key.str()) {
      // Lengths a call had before: kept with the latest few.
      nb::object timed = fresh.timed;
      keepFresh();
      return timed;
    }
    // Lengths no call had lately: the module made for them is held in one
    // place until a call with other new lengths comes, and kept with the
    // others if a call comes with them again. The one held before is let
    // go first. Lengths a call had lately are kept with the others now.
    fresh.timed = nb::object();
    fresh.key.clear();
    nb::object timed =
        nb::cast(withLengths(f64_args, options.schedule, options.maxDrives,
                             options.maxReadouts, options.readoutLatency,
                             options.switchPenalty),
                 nb::rv_policy::move);
    fresh.key.assign(key.data(), key.size());
    fresh.timed = timed;
    if (before) {
      *found = 0;
      keepFresh();
    }
    return timed;
  }

  // As many as a sweep that repeats its lengths has, past the
  // specializations a module keeps (CUDAQ_PULSE_CACHE_SIZE).
  static constexpr size_t kKeptModules = 64;

  /// Keep the module made for the latest new lengths with the latest few,
  /// at most kKeptModules and as many as the ops specialize() keeps.
  /// Called with the lock and the GIL held.
  void keepFresh() {
    auto &last = *lastLengths_;
    countSpecialized();
    size_t room = kKeptModules;
    int64_t ops = specialized_.ops.load();
    if (ops > 0)
      room = std::min<size_t>(room,
                              std::max<int64_t>(specialized_.maxOps / ops, 1));
    auto &kept = last.kept;
    while (!kept.empty() && kept.size() >= room)
      kept.erase(kept.begin());
    kept.push_back({std::move(last.fresh.key), std::move(last.fresh.timed)});
    last.fresh.key.clear();
    last.fresh.timed = nb::object();
  }

  /// readLengths(), unless this module has not changed since. Called with
  /// the lock held.
  void ensureLengths() {
    if (!lastLengths_) [[unlikely]]
      lastLengths_ = std::make_unique<LastLengths>();
    if (lastLengths_->version != version_.load()) [[unlikely]]
      readLengths();
  }

  /// Put the constants of main's body at its start in one order, by type
  /// and then by value, one of each and none that no op uses. Where they
  /// stand, and whether a fold left a second of one, depends on the order
  /// the values were folded in, which differs between a module specialized
  /// in one step and one specialized from the module kept for its lengths
  /// (kept_module()). Constants
  /// are pure: they may stand anywhere before their uses.
  /// Put the constants in their one order before the text is made
  /// (sortOnPrint_). Only where they stand changes, as print() and
  /// lowering read the module: no op's meaning, so the module stays verified
  /// and its version stays. Called with the lock held.
  [[gnu::cold]] void sortedForText() {
    sortConstants(*module_);
    sortOnPrint_ = false;
  }

  static void sortConstants(mlir::ModuleOp module) {
    // main, found without making its name an attribute.
    mlir::func::FuncOp main;
    for (auto function : module.getOps<mlir::func::FuncOp>())
      if (function.getSymName() == "main") {
        main = function;
        break;
      }
    if (!main || main.getBody().empty())
      return;
    mlir::Block &entry = main.getBody().front();
    // A constant's place in the order: its kind (index, integer, float or
    // another, printed in `printed`), its width and its bits.
    struct Key {
      unsigned kind, width;
      uint64_t bits;
      size_t printed; // in `printed`, for another kind
      mlir::Operation *op;
    };
    llvm::SmallVector<Key, 32> constants;
    llvm::SmallVector<std::string, 0> printed;
    for (mlir::Operation &op : llvm::make_early_inc_range(entry)) {
      auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op);
      if (!constant)
        continue;
      if (op.use_empty()) {
        op.erase();
        continue;
      }
      mlir::Attribute value = constant.getValue();
      if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(value);
          integer && integer.getValue().getBitWidth() <= 64) {
        const llvm::APInt &bits = integer.getValue();
        constants.push_back(
            {mlir::isa<mlir::IndexType>(integer.getType()) ? 0u : 1u,
             bits.getBitWidth(), bits.getZExtValue(), 0, &op});
      } else if (auto real = mlir::dyn_cast<mlir::FloatAttr>(value);
                 real && llvm::APFloat::getSizeInBits(
                             real.getValue().getSemantics()) <= 64) {
        // By the bits, so that -0.0 and 0.0 are told apart.
        llvm::APInt bits = real.getValue().bitcastToAPInt();
        constants.push_back(
            {2, bits.getBitWidth(), bits.getZExtValue(), 0, &op});
      } else {
        std::string text;
        llvm::raw_string_ostream os(text);
        op.getResult(0).getType().print(os);
        os << ' ';
        value.print(os);
        printed.push_back(std::move(text));
        constants.push_back({3, 0, 0, printed.size() - 1, &op});
      }
    }
    auto less = [&printed](const Key &a, const Key &b) {
      if (a.kind != b.kind)
        return a.kind < b.kind;
      if (a.kind == 3)
        return printed[a.printed] < printed[b.printed];
      return std::tie(a.width, a.bits) < std::tie(b.width, b.bits);
    };
    // Equal keys keep their order: the first of them is the one kept.
    if (!std::is_sorted(constants.begin(), constants.end(), less))
      std::stable_sort(constants.begin(), constants.end(), less);
    // One of each, in that order at the start of the body.
    mlir::Operation *previous = nullptr;
    const Key *kept = nullptr;
    for (const Key &key : constants) {
      mlir::Operation *op = key.op;
      if (kept && !less(*kept, key)) {
        op->getResult(0).replaceAllUsesWith(previous->getResult(0));
        op->erase();
        continue;
      }
      if (previous ? op->getPrevNode() != previous : op != &entry.front()) {
        if (previous)
          op->moveAfter(previous);
        else
          op->moveBefore(&entry.front());
      }
      previous = op;
      kept = &key;
    }
  }

  /// Which float arguments of main set something the schedule depends on:
  /// all but those that reach only amplitudes, phases, frequencies and
  /// other waveform parameters (parameter_roles()), and are never made an
  /// integer (as gaussian_square's flat top is, in its edge, which each
  /// call checks), and those that reach nothing at all. They are put into
  /// the module kept_module() keeps. No argument of another type is taken.
  ///
  /// An argument that reaches nothing sets nothing: a call with one keeps
  /// the module's schedule (specialize), as `rescheduled` says it does.
  /// Scheduled again, its copy, whose branches and loops lose the results
  /// nothing reads when it is folded (foldBinding), could be placed
  /// otherwise under rcp and alap_rcp than the module is.
  [[gnu::cold]] void readLengths() {
    LastLengths &last = *lastLengths_;
    last.version = version_.load();
    last.fixed.clear();
    last.reuses = false;
    // Its kept modules are let go by the next kept_module() (which holds
    // the GIL): no key it makes is empty.
    for (LastLengths::Kept &kept : last.kept)
      kept.key.clear();
    last.fresh.key.clear();
    last.lengths = 0;
    last.values = false;
    last.folds = false;
    last.callTaken = false;
    auto main = source().lookupSymbol<mlir::func::FuncOp>("main");
    if (!main || main.getBody().empty())
      return;
    for (mlir::Type type : main.getArgumentTypes())
      if (!mlir::isa<mlir::FloatType, pulse::QuditType>(type))
        return;
    static const std::set<std::string> values = {"amplitude", "phase",
                                                 "frequency", "shape"};
    // Whether a value computed from `arg` is an integer: a length (a
    // waveform's duration, gaussian_square's edge), which each call checks.
    auto integer = [](mlir::Value arg) {
      llvm::SmallVector<mlir::Value> work{arg};
      llvm::DenseSet<mlir::Value> seen;
      while (!work.empty()) {
        mlir::Value value = work.pop_back_val();
        if (!seen.insert(value).second)
          continue;
        for (mlir::Operation *user : value.getUsers())
          for (mlir::Value result : user->getResults()) {
            if (mlir::isa<mlir::IntegerType, mlir::IndexType>(result.getType()))
              return true;
            if (mlir::isa<mlir::FloatType>(result.getType()))
              work.push_back(result);
          }
      }
      return false;
    };
    llvm::SmallVector<mlir::Value> floats;
    for (mlir::BlockArgument arg : main.getBody().front().getArguments())
      if (mlir::isa<mlir::FloatType>(arg.getType()))
        floats.push_back(arg);
    bool fixed = false, kept = false, folded = false;
    size_t index = 0;
    for (const std::vector<std::string> &roles : parameter_roles()) {
      bool value = floats[index].use_empty() ||
                   (!roles.empty() &&
                    llvm::all_of(roles,
                                 [](const std::string &role) {
                                   return values.count(role) != 0;
                                 }) &&
                    !integer(floats[index]));
      folded |= value && foldsAway(floats[index]);
      ++index;
      last.fixed.push_back(!value);
      last.lengths += !value;
      fixed |= !value;
      kept |= value;
    }
    last.values = kept;
    last.folds = folded;
    // A module kept for its lengths keeps no other.
    last.reuses = fixed && kept && !isKept();
  }

  /// Whether a value computed from `arg` reaches an op a constant could
  /// fold or rewrite away (a change of a tone by 0, a scale by 1, a square
  /// pulse that fuses with another), or an op outside the pulse, arith and
  /// math dialects, whose use this does not follow.
  [[gnu::cold, gnu::noinline]] static bool foldsAway(mlir::Value arg) {
    mlir::MLIRContext *context = arg.getContext();
    mlir::Dialect *pulseDialect = context->getLoadedDialect("pulse");
    mlir::Dialect *arith = context->getLoadedDialect("arith");
    mlir::Dialect *math = context->getLoadedDialect("math");
    llvm::SmallVector<mlir::Value> work{arg};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (mlir::Operation *user : value.getUsers()) {
        mlir::Dialect *dialect = user->getDialect();
        if (dialect == pulseDialect) {
          if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                        pulse::ShiftFrequencyOp, pulse::SetFrequencyOp,
                        pulse::PulseScaleOp, pulse::SquarePulseOp>(user))
            return true;
          continue;
        }
        if ((dialect != arith && dialect != math) || user->getNumRegions())
          return true;
        for (mlir::Value result : user->getResults())
          if (mlir::isa<mlir::FloatType>(result.getType()))
            work.push_back(result);
      }
    }
    return false;
  }

  /// This module with the float arguments readLengths() marks put in as
  /// constants and scheduled, its arguments kept (those put in unused), so
  /// that it takes every value a call of this module takes.
  [[gnu::cold]] PulseModule withLengths(const std::vector<double> &f64_args,
                                        const std::string &schedule,
                                        int64_t maxDrives, int64_t maxReadouts,
                                        int64_t readoutLatency,
                                        int64_t switchPenalty) {
    auto cloned = source().clone();
    auto funcOp = cloned.lookupSymbol<mlir::func::FuncOp>("main");
    mlir::Block &entry = funcOp.getBody().front();
    mlir::OpBuilder builder(ctx_.get());
    builder.setInsertionPointToStart(&entry);
    llvm::SmallVector<mlir::Value> bound;
    size_t k = 0;
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      mlir::BlockArgument arg = entry.getArgument(i);
      if (mlir::isa<pulse::QuditType>(arg.getType()))
        continue;
      if (!lastLengths_->fixed[k++])
        continue;
      mlir::Value constant = mlir::arith::ConstantFloatOp::create(
          builder, funcOp.getLoc(), builder.getF64Type(),
          llvm::APFloat(f64_args[k - 1]));
      arg.replaceAllUsesWith(constant);
      bound.push_back(constant);
    }
    foldBinding(cloned, bound, false);
    PulseModule result(ctx_, mlir::OwningOpRef<mlir::ModuleOp>(cloned));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.runTime_ = runTime_;
    // Its specialize() folds as this module's does.
    result.rewrites_ = rewrites_;
    result.keptState().kept = true;
    result.keepSource();
    try {
      runSchedule(*result.module_, true, schedule, maxDrives, maxReadouts,
                  readoutLatency, switchPenalty,
                  "specialize: pass pipeline failed", specialized_.frameChanges,
                  verifyEverything());
    } catch (const std::runtime_error &error) {
      pulse::rethrowPastProgramLimit(error);
    }
    result.verified();
    result.noteScheduledAs(schedule, maxDrives, maxReadouts, readoutLatency,
                           switchPenalty);
    return result;
  }

  struct LastLengths {
    uint64_t version =
        UINT64_MAX; // of this module when its arguments were read
    // By float argument of main: whether it sets something the schedule
    // depends on; whether some do and some do not.
    llvm::SmallVector<bool, 8> fixed;
    bool reuses = false;
    // Whether some set none (they are put in after the schedule).
    bool values = false;
    // Whether one of those reaches an op a constant could fold away: only
    // then are they put in after the schedule (specialize()).
    bool folds = false;
    // How many of them there are.
    size_t lengths = 0;
    // The modules kept for the latest calls' lengths, least recently used
    // first: the call's values of those arguments with the schedule
    // options (`key`), and the module scheduled with them. Held with the
    // GIL.
    struct Kept {
      std::string key;
      nb::object timed;
    };
    std::vector<Kept> kept;
    // The module made for the latest lengths no call had before.
    Kept fresh;
    // The hashes of the latest lengths not kept yet (0: none).
    std::array<size_t, 2 * kKeptModules> seen{};
    size_t nextSeen = 0;
    // For kept_call(): whether the last call took a kept module, that
    // module and the bits of that call's lengths.
    bool callTaken = false;
    nb::object callTimed;
    llvm::SmallVector<uint64_t, 4> callLengths;
  };
  // Made by the first specialize() of the module: a module that is never
  // specialized, such as each one specialize() makes, holds none.
  std::unique_ptr<LastLengths> lastLengths_;
  // The options the module was last scheduled with, and its version then
  // (scheduledAs).
  struct ScheduledAs {
    std::string schedule;
    int64_t maxDrives, maxReadouts, readoutLatency, switchPenalty;
    uint64_t version;
  };
  // What a module keeps for calls that take the module kept for their
  // lengths, and for specialize(): made when one of them is first set, so
  // that a module that sets none stays as small as it was.
  struct KeptState {
    // The schedule options kept_call() schedules with (keep_schedule()).
    std::optional<KeptSchedule> keptSchedule;
    // Whether this is the module kept for a call's lengths (kept_module).
    bool kept = false;
    // Set by the frontend on a module kept for a call's lengths once the
    // limits of its control system hold for every call with them,
    // whatever their other values (_kept_lengths).
    bool limitsHold = false;
    // The options the module was last scheduled with (scheduledAs).
    std::optional<ScheduledAs> scheduledAs;
    // What the frontend keeps of a kept module's events for its calls.
    nb::object events;
  };
  std::unique_ptr<KeptState> keptState_;
  // Whether specialize() made this module from a module that keeps its last
  // lengths: its text puts its constants in one order (sortConstants), so
  // that the text does not depend on which way made it. Done when it is
  // first printed or lowered, not per call: where constants stand changes no
  // schedule, export, op number or simulation.
  bool sortOnPrint_ = false;
  KeptState &keptState() {
    if (!keptState_) [[unlikely]]
      keptState_ = std::make_unique<KeptState>();
    return *keptState_;
  }
  // Whether this is the module kept for a call's lengths (kept_module).
  bool isKept() const { return keptState_ && keptState_->kept; }

public:
  bool limitsHold() const { return keptState_ && keptState_->limitsHold; }
  void setLimitsHold(bool hold) { keptState().limitsHold = hold; }
  nb::object keptEvents() const {
    return keptState_ && keptState_->events.is_valid() ? keptState_->events
                                                       : nb::none();
  }
  void setKeptEvents(nb::object events) {
    keptState().events = std::move(events);
  }

private:
  struct SymbolicParameter {
    size_t slot;
    size_t argument;
    double coefficient;
  };
  struct TermTemplate {
    Term term;
    std::vector<SymbolicParameter> symbolic;
  };
  struct ProgramTemplate {
    std::vector<int64_t> extents;
    std::vector<TermTemplate> hamiltonian, collapse;
    double tStart, tEnd;
    int64_t steps;
    std::string integrator;
    size_t arguments = 0;
  };
  static constexpr size_t kMaxPrograms = 64;

  /// The lowering was refused at something that is a number once the float
  /// arguments have their values (pulse::kNeedsValuesAttr).
  struct NeedsValues : std::runtime_error {
    using std::runtime_error::runtime_error;
  };

  /// The lowerings kept per set of module attributes: with the float
  /// arguments left as parameters; and, for the sets whose lowering refused
  /// that, per values of them.
  struct Programs {
    std::map<const void *, ProgramTemplate> templates;
    std::set<const void *> refused;
    std::map<std::pair<const void *, std::vector<uint64_t>>, ProgramTemplate>
        bound;
    void clear() {
      templates.clear();
      refused.clear();
      bound.clear();
    }
  };

  /// `program` evaluated at `arguments`.
  OperatorProgram programAt(const ProgramTemplate &program,
                            const std::vector<double> &arguments) {
    if (program.arguments > arguments.size())
      throw std::invalid_argument("operator_program: the drives depend on " +
                                  std::to_string(program.arguments) +
                                  " float arguments, got " +
                                  std::to_string(arguments.size()));
    auto bind = [&](const std::vector<TermTemplate> &terms) {
      std::vector<Term> bound;
      bound.reserve(terms.size());
      for (const TermTemplate &term : terms) {
        bound.push_back(term.term);
        auto &parameters = std::get<3>(bound.back());
        for (const SymbolicParameter &symbolic : term.symbolic)
          parameters[symbolic.slot] +=
              symbolic.coefficient * arguments[symbolic.argument];
      }
      return bound;
    };
    return {program.extents,        bind(program.hamiltonian),
            bind(program.collapse), program.tStart,
            program.tEnd,           program.steps,
            program.integrator};
  }

  ProgramTemplate lowerOperatorProgram(mlir::ModuleOp module) {
    // The conversion maps no pulse on a coupling line itself: it lowers
    // one for whoever asked with pulse.simulate_coupling_lines.
    if (saysCouplingLines()) [[unlikely]]
      refuseUnaskedCouplingLines(module);
    auto lowered = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
    mlir::PassManager pm(ctx_.get());
    pm.addPass(pulse::createPulseToQOpPass());
    try {
      runPipeline(pm, *lowered, "pulse-to-qop failed");
    } catch (const std::runtime_error &error) {
      if (lowered->getOperation()->hasAttr(pulse::kNeedsValuesAttr))
        throw NeedsValues(error.what());
      // Where the walk along the path stopped the lowering, it left what
      // stopped it on the module.
      if (auto failure =
              lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
                  pulse::kWalkFailureAttr))
        throw WalkError(failure.getValue().str());
      if (auto refused =
              lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
                  pulse::kInvalidValueAttr))
        throw InvalidValue(refused.getValue().str());
      // The program as written (a change that a drive at a coupling line's
      // tone follows, made while it plays).
      if (auto refused =
              lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
                  pulse::kRefusalAttr))
        throw Refused(refused.getValue().str());
      throw;
    }

    size_t arguments = 0;
    auto constantI64 = [](mlir::Value value) -> int64_t {
      mlir::Attribute attr;
      if (mlir::matchPattern(value, mlir::m_Constant(&attr)))
        if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attr))
          return integer.getInt();
      throw std::runtime_error("qop operator target is not a constant");
    };
    auto spinData = [](llvm::StringRef kind) -> std::vector<double> {
      if (kind == "spin_x")
        return {0, 0, 1, 0, 1, 0, 0, 0};
      if (kind == "spin_y")
        return {0, 0, 0, 1, 0, -1, 0, 0};
      if (kind == "spin_z")
        return {1, 0, 0, 0, 0, 0, -1, 0};
      if (kind == "spin_i")
        return {1, 0, 0, 0, 0, 0, 1, 0};
      if (kind == "spin_lowering")
        return {0, 0, 0, 0, 1, 0, 0, 0};
      if (kind == "spin_raising")
        return {0, 0, 1, 0, 0, 0, 0, 0};
      throw std::runtime_error("unsupported qop spin kind " + kind.str());
    };
    auto term = [&](mlir::Value productValue) -> TermTemplate {
      mlir::Operation *product = productValue.getDefiningOp();
      if (!product || product->getName().getStringRef() != "qop.make_product")
        throw std::runtime_error("qop sum term is not a qop.make_product");
      TermTemplate result{{1.0, 0.0, 0, {}, {}}, {}};
      Term &data = result.term;
      mlir::Operation *scalar = product->getOperand(0).getDefiningOp();
      if (scalar->getName().getStringRef() == "qop.const_scalar") {
        std::get<0>(data) = mlir::cast<mlir::FloatAttr>(scalar->getAttr("real"))
                                .getValueAsDouble();
        std::get<1>(data) = mlir::cast<mlir::FloatAttr>(scalar->getAttr("imag"))
                                .getValueAsDouble();
      } else {
        std::get<2>(data) =
            mlir::cast<mlir::IntegerAttr>(scalar->getAttr("cudm.callback_kind"))
                .getInt();
        auto params = mlir::cast<mlir::DenseF64ArrayAttr>(
            scalar->getAttr("cudm.callback_params"));
        std::get<3>(data).assign(params.asArrayRef().begin(),
                                 params.asArrayRef().end());
        if (auto slots = scalar->getAttrOfType<mlir::DenseI64ArrayAttr>(
                "cudm.callback_param_arguments")) {
          auto coefficients = scalar->getAttrOfType<mlir::DenseF64ArrayAttr>(
              "cudm.callback_param_coefficients");
          for (size_t i = 0; i < coefficients.size(); ++i) {
            auto argument = static_cast<size_t>(slots[2 * i + 1]);
            result.symbolic.push_back(
                {static_cast<size_t>(slots[2 * i]), argument, coefficients[i]});
            arguments = std::max(arguments, argument + 1);
          }
        }
      }
      for (mlir::Value factor : product->getOperands().drop_front()) {
        mlir::Operation *leaf = factor.getDefiningOp();
        if (leaf->getName().getStringRef() == "qop.spin") {
          std::string kind;
          llvm::raw_string_ostream os(kind);
          leaf->getAttr("kind").print(os);
          llvm::StringRef name(kind);
          name = name.substr(name.rfind(' ') + 1).rtrim('>');
          std::get<4>(data).emplace_back(constantI64(leaf->getOperand(0)), 2,
                                         spinData(name));
        } else {
          auto targets =
              mlir::cast<mlir::DenseI64ArrayAttr>(leaf->getAttr("targets"));
          auto dims =
              mlir::cast<mlir::DenseI64ArrayAttr>(leaf->getAttr("dimensions"));
          mlir::Attribute matrix;
          if (!mlir::matchPattern(leaf->getOperand(0),
                                  mlir::m_Constant(&matrix)))
            throw std::runtime_error("qop matrix leaf data is not a constant");
          auto values = mlir::cast<mlir::DenseFPElementsAttr>(matrix);
          std::get<4>(data).emplace_back(
              targets[0], dims[0],
              std::vector<double>(values.getValues<double>().begin(),
                                  values.getValues<double>().end()));
        }
      }
      return result;
    };

    mlir::Operation *lindblad = nullptr;
    lowered->walk([&](mlir::Operation *op) {
      if (op->getName().getStringRef() == "qop.evolve")
        lindblad = op->getOperand(0).getDefiningOp();
    });
    if (!lindblad || lindblad->getName().getStringRef() != "qop.lindblad")
      throw std::runtime_error("pulse-to-qop produced no qop.evolve of a "
                               "qop.lindblad");
    auto sumTerms = [&](mlir::Value sum, std::vector<TermTemplate> &terms) {
      for (mlir::Value product : sum.getDefiningOp()->getOperands())
        terms.push_back(term(product));
    };
    ProgramTemplate program;
    sumTerms(lindblad->getOperand(0), program.hamiltonian);
    for (mlir::Value op : lindblad->getOperands().drop_front())
      sumTerms(op, program.collapse);

    mlir::Operation *top = lowered->getOperation();
    if (auto attr =
            top->getAttrOfType<mlir::DenseI64ArrayAttr>("qop.mode_extents"))
      program.extents.assign(attr.asArrayRef().begin(),
                             attr.asArrayRef().end());
    else {
      int64_t modes = 1;
      if (auto attr = top->getAttrOfType<mlir::IntegerAttr>("qop.qudit_count"))
        modes = attr.getInt();
      else if (auto attr =
                   top->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count"))
        modes = attr.getInt();
      for (const TermTemplate &t : program.hamiltonian)
        for (const Factor &f : std::get<4>(t.term))
          modes = std::max(modes, std::get<0>(f) + 1);
      program.extents.assign(static_cast<size_t>(modes), 2);
    }
    auto number = [&](llvm::StringRef name, double fallback) {
      if (auto attr = top->getAttrOfType<mlir::FloatAttr>(name))
        return attr.getValueAsDouble();
      return fallback;
    };
    program.tStart = number("qop.t_start", 0.0);
    program.tEnd = number("qop.t_end", 0.0);
    program.steps = 100;
    if (auto attr = top->getAttrOfType<mlir::IntegerAttr>("qop.step_count"))
      program.steps = attr.getInt();
    program.integrator = "rk4";
    if (auto attr = top->getAttrOfType<mlir::StringAttr>("qop.integrator"))
      program.integrator = attr.getValue().str();
    program.arguments = arguments;
    return program;
  }

  /// Schedule `module` with the schedule pass of `policy` and these
  /// resource limits, check its classical calls if `checkCalls` and it
  /// declares any, then run the passes that run on a scheduled module,
  /// raising with `what` on failure. `frameChanges`, when known, says
  /// whether the module has frame-change work; otherwise a walk finds out.
  /// The module is verified at the end, unless not `verify`.
  void runSchedule(mlir::ModuleOp module, bool checkCalls,
                   const std::string &policy, int64_t maxDrives,
                   int64_t maxReadouts, int64_t readoutLatency,
                   int64_t switchPenalty, const std::string &what,
                   std::optional<bool> frameChanges = std::nullopt,
                   bool verify = true) {
    bool rcp = policy == "rcp" || policy == "alap_rcp";
    ContextStore::Options options{
        policy,
        rcp ? maxDrives : 0,
        rcp ? maxReadouts : 0,
        readoutLatency,
        rcp ? switchPenalty : 0,
        checkCalls && classical::declaresClassicalCalls(module),
        frameChanges ? *frameChanges : pulse::hasFrameChangeWork(module)};
    auto passes = ContextStore::take(ctx_.get(), options);
    if (!passes) {
      passes = std::make_unique<mlir::PassManager>(ctx_.get());
      addSchedule(*passes, options);
    }
    runPipelineVerifyingOnce(*passes, module, what, verify);
    ContextStore::keep(ctx_.get(), std::move(options), std::move(passes));
  }

  /// Add to `pm` the passes runSchedule runs with `options`.
  static void addSchedule(mlir::PassManager &pm,
                          const ContextStore::Options &options) {
    auto &[policy, maxDrives, maxReadouts, readoutLatency, switchPenalty,
           checkCalls, frameChanges] = options;
    if (policy == "asap")
      pm.addNestedPass<mlir::func::FuncOp>(
          pulse::createPulseScheduleAsapPass(readoutLatency));
    else if (policy == "alap")
      pm.addNestedPass<mlir::func::FuncOp>(
          pulse::createPulseScheduleAlapPass(readoutLatency));
    else if (policy == "rcp" || policy == "alap_rcp")
      pm.addNestedPass<mlir::func::FuncOp>(pulse::createPulseScheduleRcpPass(
          maxDrives, maxReadouts, readoutLatency, switchPenalty,
          policy == "alap_rcp"));
    else
      throw std::invalid_argument("unknown schedule policy: " + policy);
    if (checkCalls)
      pm.addPass(pulse::createPulseClassicalCheckPass(readoutLatency));
    addAfterSchedulePasses(pm, frameChanges, readoutLatency);
  }

  /// Passes that run on every module once it is scheduled and checked, by
  /// schedule(), for a call's values (specialize) and for simulation: a
  /// pass that needs the times of the ops, or that must see each binding,
  /// goes here. A pass that would leave the module as it is is not added:
  /// a pass manager's run of one costs more than the walk that finds out.
  /// `readoutLatency`: the schedule's, which a change in a branch on a
  /// readout waits as an op in the branch does.
  static void addAfterSchedulePasses(mlir::PassManager &pm, bool frameChanges,
                                     int64_t readoutLatency) {
    if (frameChanges)
      pm.addPass(pulse::createPulseFrameChangesPass(readoutLatency));
  }

  using ToneSeeds = llvm::DenseMap<mlir::Operation *, std::array<double, 4>>;

  /// bind_call() along `path` on a simulation module or window: the window
  /// that starts after the latest run-time wait the path is past and ends
  /// at the first whose length is not bound, or the whole program where no
  /// such wait is. None for a module the program has no windows of.
  std::optional<PulseModule>
  bindInWindow(int64_t index, const std::vector<double> &values,
               const std::vector<std::vector<int64_t>> &path,
               const std::string &policy, int64_t maxDrives,
               int64_t maxReadouts, int64_t readoutLatency,
               int64_t switchPenalty) {
    if (!program_) {
      if (saysCouplingLines()) [[unlikely]]
        refuseSimulatedCouplingLines(*module_);
      program_ = simulationProgram(*module_);
      if (program_->eligible) {
        first_ = 0;
        last_ = static_cast<int64_t>(program_->ops.size()) - 1;
        for (mlir::Operation &op :
             getFuncOp().getBody().front().without_terminator())
          windowOps_.push_back(&op);
        for (auto [own, theirs] : llvm::zip(windowOps_, program_->ops))
          if (program_->rootOps.contains(theirs))
            windowRoots_[own] = theirs;
      }
    }
    // Without a run-time wait the window is the whole program.
    if (!program_->eligible || (!window_ && program_->barriers.empty()))
      return std::nullopt;
    const SimulationProgram &program = *program_;
    const int64_t count = static_cast<int64_t>(program.ops.size());
    const int64_t base = program.submitsBefore[first_];
    const int64_t call = base + index;
    if (index < 0 || call >= program.submitsBefore[last_ + 1])
      throw std::invalid_argument("bind_call: no call execution " +
                                  std::to_string(index));
    std::map<int64_t, std::vector<double>> answers = answers_;
    answers[call] = values;
    auto bound = [&](int64_t c) { return c < base || answers.count(c) != 0; };
    auto unbound = [&](int64_t at) {
      return !llvm::all_of(program.barriers.at(at), bound);
    };
    auto whole = [&]() -> std::optional<PulseModule> {
      std::map<int64_t, std::vector<double>> all = answers;
      for (const RetiredAnswer *r = retired_.get(); r; r = r->next.get())
        all.try_emplace(r->call, r->values);
      auto result = makeWindow(0, count - 1, 0, std::move(all), nullptr,
                               ToneSeeds(), policy, maxDrives, maxReadouts,
                               readoutLatency, switchPenalty);
      if (!result && window_)
        throw std::runtime_error(
            "bind_call: the program a window was cut from does not schedule "
            "whole");
      return result;
    };

    // The latest run-time wait that holds every line, is bound, ends by the
    // time the call starts and that only lines, constants and answers
    // cross: the window starts after it.
    const int64_t held = last_ - first_ + 1;
    mlir::func::FuncOp function = getFuncOp();
    std::vector<int64_t> lowest(held, std::numeric_limits<int64_t>::max()),
        highest(held, std::numeric_limits<int64_t>::min());
    classical::SubmitOp submit;
    int64_t seenCalls = 0;
    for (int64_t i = 0; i < held; ++i)
      windowOps_[i]->walk([&](mlir::Operation *op) {
        if (auto found = mlir::dyn_cast<classical::SubmitOp>(op);
            found && seenCalls++ == index)
          submit = found;
        if (!pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                            pulse::WaitOp, classical::SubmitOp,
                            classical::WaitOp>(op))
          return;
        auto start = pulse::startCycles(op);
        auto duration = pulse::scheduledDuration(op);
        if (!start || !duration)
          return;
        int64_t end = *start + *duration;
        for (auto [loop, period] :
             llvm::zip(pulse::enclosingLoops(op, function),
                       pulse::periodCycles(op))) {
          int64_t trips = pulse::constantTripCount(loop).value_or(1);
          end += std::max<int64_t>(0, trips - 1) * std::max<int64_t>(0, period);
        }
        lowest[i] = std::min(lowest[i], *start);
        highest[i] = std::max(highest[i], end);
      });
    if (!submit)
      throw std::invalid_argument("bind_call: no call execution " +
                                  std::to_string(index));
    for (classical::WaitOp wait : classical::waitsOf(submit))
      if (wait.getValues().size() != values.size())
        throw std::invalid_argument(
            "bind_call: " + submit.getCallee().str() + " answers " +
            std::to_string(wait.getValues().size()) + " values, got " +
            std::to_string(values.size()));
    std::optional<int64_t> callStart = pulse::startCycles(submit);
    if (!callStart)
      return whole();
    std::vector<int64_t> before(held + 1, std::numeric_limits<int64_t>::min()),
        after(held + 1, std::numeric_limits<int64_t>::max());
    for (int64_t i = 0; i < held; ++i)
      before[i + 1] = std::max(before[i], highest[i]);
    for (int64_t i = held - 1; i >= 0; --i)
      after[i] = std::min(after[i + 1], lowest[i]);

    int64_t head = first_, offset = offsetCycles_;
    ToneSeeds seeds = *seedsOf(nullptr);
    const int64_t callAt = program.submitAt[call];
    auto from = program.barriers.lower_bound(first_);
    for (auto it = program.barriers.upper_bound(callAt - 1);
         it != from && head == first_;) {
      --it;
      int64_t at = it->first, local = at - first_;
      if (at >= callAt || program.crossed.contains(at) ||
          program.crossedByCall.contains(at) || unbound(at))
        continue;
      auto start = pulse::startCycles(windowOps_[local]);
      auto duration = pulse::scheduledDuration(windowOps_[local]);
      if (!start || !duration)
        continue;
      int64_t end = *start + *duration;
      if (end > *callStart || before[local] > end || after[local + 1] < end)
        continue;
      std::optional<ToneSeeds> found = seedsOf(windowOps_[local + 1], &path);
      if (!found)
        continue;
      head = at + 1;
      offset = end;
      seeds = std::move(*found);
    }

    // The first wait after it whose length is not bound yet, that no call
    // is in flight across: the window ends with it.
    int64_t tail = count - 1;
    for (auto it = program.barriers.lower_bound(std::max(head, callAt));
         it != program.barriers.end(); ++it)
      if (!program.crossedByCall.contains(it->first) && unbound(it->first)) {
        tail = it->first;
        break;
      }

    std::shared_ptr<const RetiredAnswer> retired = retired_;
    const int64_t newBase = program.submitsBefore[head];
    while (!answers.empty() && answers.begin()->first < newBase) {
      auto node = std::make_shared<RetiredAnswer>();
      node->call = answers.begin()->first;
      node->values = std::move(answers.begin()->second);
      node->next = std::move(retired);
      retired = std::move(node);
      answers.erase(answers.begin());
    }
    if (auto window = makeWindow(head, tail, offset, std::move(answers),
                                 std::move(retired), seeds, policy, maxDrives,
                                 maxReadouts, readoutLatency, switchPenalty))
      return window;
    return whole();
  }

  /// The frame of each tone this module's own starting frame or its ops
  /// before `stop` leave it in, by the program's op the tone descends from:
  /// none if a measurement before `stop` has no outcome on `path`, a call
  /// before it no answer, or a frame is not a number. Without `stop`, the
  /// frames the module starts with.
  std::optional<ToneSeeds>
  seedsOf(mlir::Operation *stop,
          const std::vector<std::vector<int64_t>> *path = nullptr) {
    ToneSeeds seeds;
    for (auto [own, theirs] : windowRoots_)
      if (auto seed = own->getAttrOfType<mlir::DenseF64ArrayAttr>(
              pulse::kToneStateAttr))
        seeds[theirs] = {seed[0], seed[1], seed[2], seed[3]};
    if (!stop)
      return seeds;
    pulse::Path chosen = toPath(*path, readoutOps());
    pulse::ExecutionWalker walker(clock(), chosen);
    walker.stopBefore = stop;
    bool unanswered = false;
    walker.onSubmit = [&](const pulse::Occurrence &occurrence) {
      unanswered |= !occurrence.op->hasAttr("classical.bound");
      return false;
    };
    if (!walker.run(getFuncOp()) || unanswered || !walker.undecided.empty())
      return std::nullopt;
    for (auto &[root, tone] : walker.toneStates()) {
      auto theirs = windowRoots_.find(root);
      if (theirs == windowRoots_.end() || !tone.frequencyHz.isConstant() ||
          !tone.frameFrequencyHz.isConstant() || !tone.phase.isConstant())
        return std::nullopt;
      seeds[theirs->second] = {tone.frequencyHz.constant,
                               tone.frameFrequencyHz.constant,
                               tone.phase.constant, tone.timeNs};
    }
    return seeds;
  }

  /// The window of top-level ops [head, tail] of the program, after its
  /// allocations, lines and links and what the window reads from before
  /// it, with `answers` bound (and `retired`, for what it reads), the tones
  /// starting in `seeds`, scheduled and moved `offset` cycles later. None
  /// if it reads a value from before it that it cannot be given, or if its
  /// lines do not share one timeline.
  std::optional<PulseModule>
  makeWindow(int64_t head, int64_t tail, int64_t offset,
             std::map<int64_t, std::vector<double>> answers,
             std::shared_ptr<const RetiredAnswer> retired,
             const ToneSeeds &seeds, const std::string &policy,
             int64_t maxDrives, int64_t maxReadouts, int64_t readoutLatency,
             int64_t switchPenalty) {
    const SimulationProgram &program = *program_;
    mlir::ModuleOp source = *program.module;
    auto sourceMain = source.lookupSymbol<mlir::func::FuncOp>("main");
    mlir::Block &sourceBody = sourceMain.getBody().front();
    mlir::OpBuilder b(ctx_.get());
    auto module = mlir::OwningOpRef<mlir::ModuleOp>(
        mlir::ModuleOp::create(source.getLoc()));
    (*module)->setAttrs(source->getAttrDictionary());
    b.setInsertionPointToEnd(module->getBody());
    mlir::func::FuncOp main;
    for (mlir::Operation &op : *source.getBody()) {
      if (&op != sourceMain.getOperation()) {
        b.clone(op);
        continue;
      }
      main = mlir::cast<mlir::func::FuncOp>(b.cloneWithoutRegions(op));
    }
    mlir::Block *body = main.addEntryBlock();
    b.setInsertionPointToEnd(body);

    mlir::IRMapping map;
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> roots;
    auto answerOf = [&](int64_t call) -> const std::vector<double> * {
      auto found = answers.find(call);
      if (found != answers.end())
        return &found->second;
      for (const RetiredAnswer *r = retired.get(); r; r = r->next.get())
        if (r->call == call)
          return &r->values;
      return nullptr;
    };
    std::function<bool(mlir::Operation *)> importOp;
    std::function<bool(mlir::Value)> importValue = [&](mlir::Value value) {
      if (map.contains(value))
        return true;
      mlir::Operation *def = value.getDefiningOp();
      if (!def)
        return false;
      if (isThreadedType(value.getType())) {
        mlir::Operation *root = program.rootOf.lookup(value);
        if (!root || !importOp(root))
          return false;
        for (mlir::Value result : root->getResults())
          if (result.getType() == value.getType()) {
            map.map(value, map.lookup(result));
            return true;
          }
        return false;
      }
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(def)) {
        const std::vector<double> *values =
            answerOf(program.callOfWait.lookup(def));
        unsigned n = mlir::cast<mlir::OpResult>(value).getResultNumber();
        if (!values || n >= values->size())
          return false;
        mlir::Type type = value.getType();
        mlir::TypedAttr attr;
        if (type.isF64())
          attr = b.getF64FloatAttr((*values)[n]);
        else if (type.isSignlessInteger(64))
          attr = b.getI64IntegerAttr(
              static_cast<int64_t>(std::round((*values)[n])));
        else
          return false;
        map.map(value, mlir::arith::ConstantOp::create(b, wait.getLoc(), attr));
        return true;
      }
      return importOp(def);
    };
    importOp = [&](mlir::Operation *op) {
      if (op->getNumResults() && map.contains(op->getResult(0)))
        return true;
      if (op->getNumRegions() != 0)
        return false;
      for (mlir::Value operand : op->getOperands())
        if (!importValue(operand))
          return false;
      mlir::Operation *copy = b.clone(*op, map);
      if (program.rootOps.contains(op)) {
        roots[copy] = op;
        if (auto seed = seeds.find(op); seed != seeds.end())
          copy->setAttr(pulse::kToneStateAttr,
                        mlir::DenseF64ArrayAttr::get(ctx_.get(), seed->second));
      }
      return true;
    };
    for (int64_t root : program.roots)
      if (root < head && !importOp(program.ops[root]))
        return std::nullopt;
    for (int64_t i = head; i <= tail; ++i) {
      mlir::WalkResult result = program.ops[i]->walk([&](mlir::Operation *op) {
        for (mlir::Value operand : op->getOperands()) {
          mlir::Operation *def = operand.getDefiningOp();
          bool outside =
              def ? def->getBlock() == &sourceBody &&
                        program.position.lookup(def) < head
                  : mlir::cast<mlir::BlockArgument>(operand).getOwner() ==
                        &sourceBody;
          if (outside && !importValue(operand))
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
      if (result.wasInterrupted())
        return std::nullopt;
    }
    llvm::SmallVector<mlir::Operation *> ops;
    for (int64_t i = head; i <= tail; ++i) {
      mlir::Operation *copy = b.clone(*program.ops[i], map);
      ops.push_back(copy);
      if (program.rootOps.contains(program.ops[i]))
        roots[copy] = program.ops[i];
    }
    b.clone(*sourceBody.getTerminator(), map);

    // The answers bound so far, on the calls in the window.
    int64_t call = program.submitsBefore[head];
    bool fits = true;
    main.walk([&](classical::SubmitOp submit) {
      auto found = answers.find(call++);
      if (found == answers.end())
        return;
      submit->setAttr("classical.bound", mlir::UnitAttr::get(ctx_.get()));
      for (classical::WaitOp wait : classical::waitsOf(submit)) {
        if (wait.getValues().size() != found->second.size())
          fits = false;
        else
          bindConstants(wait, found->second);
      }
    });
    if (!fits)
      throw std::invalid_argument("bind_call: an answer does not fit its call");
    // A program built from a kernel numbered its readouts; one that was not
    // is numbered here as in the program, before scheduling the window can
    // copy a readout (pulse::numberReadouts does nothing to numbered ones).
    pulse::numberReadouts(*module, program.readoutsBefore[head]);

    PulseModule result(ctx_, std::move(module));
    result.shape_ = shape_;
    result.saysCouplingLines_ = saysCouplingLines_;
    result.runTime_ = runTime_;
    result.schedule(policy, maxDrives, maxReadouts, readoutLatency,
                    switchPenalty);
    mlir::WalkResult split = result.module_->walk([](mlir::Operation *op) {
      return op->hasAttr(classical::kTimelineAttr)
                 ? mlir::WalkResult::interrupt()
                 : mlir::WalkResult::advance();
    });
    if (split.wasInterrupted())
      return std::nullopt;
    if (offset != 0)
      result.module_->walk([&](mlir::Operation *op) {
        if (auto start = pulse::startCycles(op))
          pulse::setStartCycles(op, *start + offset);
      });
    result.program_ = program_;
    result.window_ = true;
    result.first_ = head;
    result.last_ = tail;
    result.offsetCycles_ = offset;
    result.answers_ = std::move(answers);
    result.retired_ = std::move(retired);
    result.windowOps_ = std::move(ops);
    result.windowRoots_ = std::move(roots);
    return result;
  }

  /// Bind `values` to the results of `wait`: the wait stays, so what it
  /// feeds keeps waiting for it, and its results read as the values.
  void bindConstants(classical::WaitOp wait,
                     const std::vector<double> &values) {
    std::vector<double> rounded(values);
    for (auto [value, type] : llvm::zip(rounded, wait.getValues().getTypes()))
      if (!mlir::isa<mlir::FloatType>(type))
        value = std::round(value);
    wait->setAttr("classical.answers",
                  mlir::DenseF64ArrayAttr::get(ctx_.get(), rounded));
  }

  llvm::SmallVector<mlir::Operation *> readoutOps() {
    llvm::SmallVector<mlir::Operation *> readouts;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) ||
          op->getName().getStringRef() == "pulse.iq_acquire")
        readouts.push_back(op);
    });
    return readouts;
  }

  static pulse::Path toPath(const std::vector<std::vector<int64_t>> &entries,
                            llvm::ArrayRef<mlir::Operation *> readouts) {
    pulse::Path path;
    for (const auto &entry : entries) {
      if (entry.size() < 2 || entry.front() < 0 ||
          entry.front() >= static_cast<int64_t>(readouts.size()))
        throw std::invalid_argument("path entries are [readout index, "
                                    "iteration..., outcome]");
      path[{readouts[entry.front()],
            std::vector<int64_t>(entry.begin() + 1, entry.end() - 1)}] =
          entry.back();
    }
    return path;
  }

  double clock() { return pulse::clockGHz(*module_); }

  mlir::func::FuncOp getFuncOp() {
    return module_->lookupSymbol<mlir::func::FuncOp>("main");
  }

  /// `module` cloned with each value's uses in the order of the original's.
  /// A clone lists them in the order it makes them, where the original lists
  /// them in the order the trace and the passes before scheduling gave them,
  /// and pulse-frame-changes reads a tone's uses in their order
  /// (firstOnward) to find the pulse that plays with a change first:
  /// scheduled from a plain clone, a change can land elsewhere than in a
  /// fresh compile.
  static mlir::OwningOpRef<mlir::ModuleOp>
  cloneInUseOrder(mlir::ModuleOp module) {
    mlir::IRMapping map;
    auto copy = mlir::cast<mlir::ModuleOp>(module->clone(map));
    auto reorder = [&](mlir::Value from) {
      if (from.use_empty() || from.hasOneUse())
        return;
      mlir::Value to = map.lookupOrNull(from);
      // A clone maps every value and use: anything else is a bug, and in a
      // build without asserts the value keeps the clone's order.
      assert(to && "cloneInUseOrder: a value the clone does not map");
      if (!to)
        return;
      // The place of each use of `from`, by its owner's copy and operand.
      llvm::SmallDenseMap<std::pair<mlir::Operation *, unsigned>, unsigned, 8>
          place;
      unsigned count = 0;
      for (mlir::OpOperand &use : from.getUses())
        place[{map.lookupOrNull(use.getOwner()), use.getOperandNumber()}] =
            count++;
      llvm::SmallVector<unsigned, 8> indices;
      for (mlir::OpOperand &use : to.getUses()) {
        auto found = place.find({use.getOwner(), use.getOperandNumber()});
        assert(found != place.end() &&
               "cloneInUseOrder: a use the original does not have");
        if (found == place.end())
          return;
        indices.push_back(found->second);
      }
      assert(indices.size() == count &&
             "cloneInUseOrder: the clone has other uses than the original");
      if (indices.size() == count)
        to.shuffleUseList(indices);
    };
    module->walk([&](mlir::Operation *op) {
      for (mlir::Value result : op->getResults())
        reorder(result);
      for (mlir::Region &region : op->getRegions())
        for (mlir::Block &block : region)
          for (mlir::BlockArgument argument : block.getArguments())
            reorder(argument);
    });
    return mlir::OwningOpRef<mlir::ModuleOp>(copy);
  }

  /// Keep a copy of the module before it is scheduled if it has schedule
  /// blocks: scheduling inlines them, and a module scheduled again (with
  /// values or answers bound) must place each block whole again.
  void keepSource() {
    bool blocks = false;
    module_->walk([&](pulse::ScheduleBlockOp) {
      blocks = true;
      return mlir::WalkResult::interrupt();
    });
    if (blocks)
      source_ = mlir::OwningOpRef<mlir::ModuleOp>(module_->clone());
  }

  /// What a module scheduled again starts from: the module before it was
  /// scheduled, if it had blocks, else the module.
  mlir::ModuleOp source() { return source_ ? *source_ : *module_; }

  /// Keep a copy of the module before it is scheduled, its uses in their
  /// order, when it is compiled for line delays (keep_unscheduled): a
  /// compile for other delays (with_line_delays) schedules that copy again,
  /// as a fresh compile schedules the module. The module once scheduled is no
  /// input to schedule again (its loops may be peeled or regrouped, its
  /// zero-length ops placed), nor is a plain clone (cloneInUseOrder): either
  /// places a tone change elsewhere than a fresh compile on some programs.
  void keepUnscheduled() {
    unscheduled_ = mlir::OwningOpRef<mlir::ModuleOp>();
    if (keepsUnscheduled_)
      unscheduled_ = cloneInUseOrder(*module_);
  }

  /// Whether the module keeps a select; notes (in runTime_) whether it
  /// computes something at run time or changes a frame in a branch.
  bool keepsSelects() {
    bool kept = false, runTime = false;
    module_->walk([&](mlir::Operation *op) {
      if (mlir::isa<mlir::arith::SelectOp>(op)) {
        kept = true;
        return mlir::WalkResult::interrupt();
      }
      if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                    pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op))
        runTime |= op->getParentOfType<mlir::scf::IfOp>() != nullptr;
      else if (mlir::isa<classical::SubmitOp>(op))
        runTime = true;
      else if (mlir::isa<mlir::scf::IfOp>(op))
        runTime |= llvm::any_of(op->getResultTypes(), yieldsValue);
      return mlir::WalkResult::advance();
    });
    runTime_ = kept || runTime;
    return kept;
  }

  friend class PulseModuleBuilder;

  /// The module changed in place: a specialized module kept from before, or
  /// this one kept as another's, is not reused.
  void changed() {
    ++version_;
    specialized_.ops.store(-1);
    // The canonicalization patterns were chosen for the ops the module held.
    canonicalPatterns_[0].reset();
    canonicalPatterns_[1].reset();
  }

  /// Note that the module, as it is now, has been verified.
  void verified() { verified_ = version_.load(); }

  struct Specialized {
    std::string key;
    uint64_t version;       // of this module when it was built
    uint64_t moduleVersion; // of the module built
    nb::object module;
  };
  /// Used with the GIL held (attached, when free-threaded), so its mutex
  /// locks only when free-threaded.
  struct SpecializedCache {
    nb::ft_mutex mutex;
    std::vector<Specialized> entries; // least recently used first
    size_t maxEntries = 16;
    int64_t maxOps = int64_t(1) << 16;
    std::atomic<int64_t> ops{-1}; // of this module, once counted
    // Whether the frame-changes pass has work in this module, counted with
    // `ops`: binding values removes frame changes at most.
    bool frameChanges = true;
    // Counted with `ops` too, for placedOnListedLine(): by slot, the lines
    // its runtime qudit takes, and by qudit, the lines the control system
    // lists (kDriveLine, kReadoutLine or both); the second is empty when no
    // slot takes a line or no line is listed.
    llvm::SmallVector<uint8_t> slotLines, listedLines;
    // Hashes of the keys last built and not kept: a module is kept only
    // once its key recurs, so that values seen once hold no memory.
    std::array<size_t, 32> missed{};
    size_t nextMissed = 0;
    SpecializedCache() = default;
    SpecializedCache(SpecializedCache &&other) noexcept
        : entries(std::move(other.entries)), maxEntries(other.maxEntries),
          maxOps(other.maxOps), ops(other.ops.load()),
          frameChanges(other.frameChanges),
          slotLines(std::move(other.slotLines)),
          listedLines(std::move(other.listedLines)), missed(other.missed),
          nextMissed(other.nextMissed) {}
  };
  static constexpr uint8_t kDriveLine = 1, kReadoutLine = 2, kBothLines = 3;
  struct Version {
    std::atomic<uint64_t> value{0};
    Version() = default;
    Version(Version &&other) noexcept : value(other.value.load()) {}
    uint64_t load() const { return value.load(); }
    void operator++() { ++value; }
  };

  std::shared_ptr<mlir::MLIRContext> ctx_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  // For a module read_module() read: the bytes of its text, which a load of
  // it charges its context's budget.
  Py_ssize_t readBytes_ = 0;
  // The version_ at which the module was last verified (verified()): none
  // yet for a module just built or copied.
  uint64_t verified_ = UINT64_MAX;
  // Whether the program can compute something at run time or change a frame
  // in a branch: false only where the builder saw neither, so that
  // controller_program() looks for them only where there can be any.
  bool runTime_ = true;
  // What the readers ask of the module before they walk it, copied with
  // it. `loops`: false only for a module built from a program with no
  // loop, whose event_tree() is its events(). `calls`: whether it holds
  // pulse.call ops (noteCalls()).
  struct Shape {
    bool loops = true;
    bool calls = false;
  };
  Shape shape_;
  /// Whether the module says it holds a coupling line (-1: not asked yet).
  /// The attribute is set when the module is built, so the walks of one
  /// PulseModule ask the module once between them; a module the decoder of
  /// programs without a coupling line built is not asked at all, and a copy
  /// of a module takes what its source knows. set_attributes(), the
  /// one way to set it later, has them ask again. Every write after
  /// construction is an atomic store (relaxed: the byte orders nothing
  /// else) under the module's lock, and it is read under the lock. After
  /// the shape's two flags, in the space before the next field: no field
  /// moves for it.
  int8_t saysCouplingLines_ = -1;
  /// For a module with waits whose length floats set: what it lasts op after
  /// op with each at its lowest length, the most it may last, whether that
  /// is the controller's, and how often each such wait runs.
  struct Length {
    int64_t cycles = 0, most = 0, controller = 0;
    std::vector<int64_t> repeats, excess;
  };
  Length length_;
  // The module before scheduling, while it has schedule blocks (see
  // keepSource).
  mlir::OwningOpRef<mlir::ModuleOp> source_;
  // The module before scheduling, its uses in their order, for a module
  // compiled for line delays (see keepUnscheduled): what with_line_delays
  // schedules again.
  mlir::OwningOpRef<mlir::ModuleOp> unscheduled_;
  bool keepsUnscheduled_ = false;
  /// Fold `module`, whose float arguments were replaced by the constants
  /// `values`: as the canonicalizer does, then with the pattern passes this
  /// module ran, on the only ops the values can open to them, frame changes
  /// by a constant phase and drives of a square pulse, if the values reach
  /// one. Both pattern sets are gathered once per module, the canonical one
  /// for its bindings placed on slots (which allocate qudits) and once for
  /// the others.
  void foldBinding(mlir::ModuleOp module, llvm::ArrayRef<mlir::Value> values,
                   bool placed) {
    bool phases = false, amplitudes = false;
    if (!rewrites_.empty()) {
      // What the values reach, as mlir::getForwardSlice gathers it (the
      // users of a value, the ops in a user's regions, and the users of
      // all their results), with each op looked at once and without
      // recursion: the ops of one line follow one another, as many deep
      // as the line has ops, and the slice is taken a call deep for each.
      // A user with regions is in `reached` once it and all it holds have
      // been walked, so a loop that many of the values reach is walked once.
      llvm::SmallVector<mlir::Value, 16> open(values.begin(), values.end());
      llvm::DenseSet<mlir::Operation *> reached;
      auto reach = [&](mlir::Operation *op) {
        if (!reached.insert(op).second)
          return;
        phases |= mlir::isa<pulse::ShiftPhaseOp>(op);
        amplitudes |= mlir::isa<pulse::SquarePulseOp>(op);
        for (mlir::Value result : op->getResults())
          open.push_back(result);
      };
      while (!open.empty() && !(phases && amplitudes)) {
        mlir::Value value = open.pop_back_val();
        for (mlir::Operation *user : value.getUsers()) {
          if (user->getNumRegions() == 0)
            reach(user);
          else if (!reached.contains(user))
            user->walk(reach);
        }
      }
    }

    std::shared_ptr<const mlir::FrozenRewritePatternSet> &canonical =
        canonicalPatterns_[placed];
    if (!canonical)
      canonical = canonicalPatternsFor(ctx_.get(), module);
    // The canonicalizer pass's defaults.
    mlir::GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Normal);
    (void)mlir::applyPatternsGreedily(module, *canonical, config);
    if (!phases && !amplitudes)
      return;

    llvm::SmallVector<mlir::Operation *> ops;
    module.walk([&](mlir::Operation *op) {
      if (auto shift = mlir::dyn_cast<pulse::ShiftPhaseOp>(op); shift && phases)
        if (mlir::Operation *phase = shift.getPhaseRad().getDefiningOp();
            phase && mlir::isa<mlir::arith::ConstantFloatOp>(phase)) {
          ops.push_back(phase);
          ops.push_back(op);
        }
      if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op); drive && amplitudes)
        if (drive.getPulse().getDefiningOp<pulse::SquarePulseOp>())
          ops.push_back(op);
    });
    if (ops.empty())
      return;
    if (!rewritePatterns_) {
      // One frozen set per context for each list of stages.
      std::string key = "rewrite:";
      for (const pulse::RewriteStage *stage : rewrites_)
        key += stage->argument.str() + ",";
      rewritePatterns_ = ContextStore::frozen(ctx_.get(), key, [&] {
        mlir::RewritePatternSet set(ctx_.get());
        for (const pulse::RewriteStage *stage : rewrites_)
          stage->populate(set);
        return set;
      });
    }
    mlir::GreedyRewriteConfig opConfig;
    opConfig.enableFolding(false).enableConstantCSE(false);
    opConfig.setStrictness(mlir::GreedyRewriteStrictness::ExistingOps);
    (void)mlir::applyOpPatternsGreedily(ops, *rewritePatterns_, opConfig);
  }

  // The pattern passes run_passes ran that rerun on a binding
  // (pulse-fold-phases, pulse-fuse-pulses), in the order first run.
  llvm::SmallVector<const pulse::RewriteStage *, 4> rewrites_;
  // What foldBinding rewrites with, once gathered: the canonical patterns
  // of the bindings not placed on slots, then of those placed.
  std::shared_ptr<const mlir::FrozenRewritePatternSet> canonicalPatterns_[2];
  std::shared_ptr<const mlir::FrozenRewritePatternSet> rewritePatterns_;
  // Lowered operator programs by module attribute dictionary.
  Programs programs_;
  Version version_;
  // Whether the module plays a pulse.probe (holds_probes), at the version_
  // it was asked at; none before it is first asked.
  uint64_t probesVersion_ = UINT64_MAX;
  bool probes_ = false;
  // What classical_calls() last found in a module that declares calls, for
  // call_events(): the version_ it was found at, how many calls it listed,
  // and whether an op is computed from an answer of one. There is none
  // (UINT64_MAX) before the calls are first listed, and after
  // lower_selects(), which rewrites the ops in place without a new
  // version. strip_sites() rewrites without one too, but only locations
  // and `pulse.written`, which the calls do not depend on. It is of this
  // module alone: a module made from it (a copy, a binding, a
  // specialization) starts without one.
  struct Calls {
    uint64_t version = UINT64_MAX;
    int64_t count = 0;
    bool used = false;
  };
  Calls calls_;
  // Its specialized modules by their arguments (specialize_shared).
  SpecializedCache specialized_;
  // Made by simulation_module(): bind_call() along a path cuts windows of
  // it (see SimulationProgram).
  bool simulation_ = false;
  // A window: top-level ops [first_, last_] of program_, the first moved
  // offsetCycles_ later, with answers_ of its calls bound and retired_ of
  // calls before it; windowOps_ are its ops for those, windowRoots_ the
  // program's op each of its allocations, lines, links and tones is.
  bool window_ = false;
  std::shared_ptr<const SimulationProgram> program_;
  int64_t first_ = 0, last_ = -1, offsetCycles_ = 0;
  std::map<int64_t, std::vector<double>> answers_;
  std::shared_ptr<const RetiredAnswer> retired_;
  llvm::SmallVector<mlir::Operation *> windowOps_;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> windowRoots_;
  // Python threads may call into one module concurrently once the GIL is
  // released; MLIR does not allow concurrent mutation of one module.
  std::shared_ptr<std::recursive_mutex> lock_;
};

// -----------------------------------------------------------------------
// PulseModuleBuilder: decode a packed int64 buffer into in-memory Pulse IR
// -----------------------------------------------------------------------
/// Loading the dialects into a new context takes a fraction of a millisecond,
/// so builders share a context, made with the dialects its modules can hold
/// (ContextDialects.h). A context keeps every attribute it ever uniqued (each
/// compile with new qubit frequencies, for instance, adds a few hundred bytes
/// per qubit), so it is retired after a number of builders or once the
/// programs built in it reach a number of packed words, whichever comes
/// first, and freed with its last module. Both limits can be set with
/// environment variables, read whenever a builder takes a context.
class SharedContextPool {
public:
  struct Budget {
    int64_t modules;
    int64_t words;
  };

  static constexpr const char *kModulesVariable =
      "CUDAQ_PULSE_CONTEXT_MAX_MODULES";
  static constexpr const char *kWordsVariable = "CUDAQ_PULSE_CONTEXT_MAX_WORDS";

  /// The limits in effect; throws std::invalid_argument for a malformed
  /// environment variable.
  static Budget budget() {
    return {limit(kModulesVariable, 256), limit(kWordsVariable, 1 << 20)};
  }

  static std::shared_ptr<mlir::MLIRContext> acquire() {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = state();
    if (!pool.current || ++pool.uses > limits.modules ||
        pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects());
      pool.current->loadAllAvailableDialects();
      if (pool.coupled)
        pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// acquire() for a program that holds a coupling line: a context that
  /// registers their ops (pulse/CouplingLines.h). A context is given them
  /// as it is made, before another thread can reach it, so the first such
  /// program makes a new one, and so does every context made after it.
  static std::shared_ptr<mlir::MLIRContext> acquireCoupled() {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = state();
    pool.coupled = true;
    if (!pool.current || !pulse::holdsCouplingLines(*pool.current) ||
        ++pool.uses > limits.modules || pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects());
      pool.current->loadAllAvailableDialects();
      pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// acquire() for a module load() reads: a context that runs its work on
  /// the thread that asks for it (CompileThreads::Pool::Load), retired at
  /// the same limits, with the ops of coupling lines for a module that holds
  /// one (as acquireCoupled gives them).
  static std::shared_ptr<mlir::MLIRContext> acquireForLoad(bool coupled) {
    const Budget limits = budget();
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = loadState();
    pool.coupled |= coupled;
    if (!pool.current ||
        (pool.coupled && !pulse::holdsCouplingLines(*pool.current)) ||
        ++pool.uses > limits.modules || pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::sharedContextDialects(),
                                 CompileThreads::Pool::Load);
      pool.current->loadAllAvailableDialects();
      if (pool.coupled)
        pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
      ++pool.created;
    }
    return pool.current;
  }

  /// Count a program of `words` packed words against `context`'s budget.
  static void charge(const mlir::MLIRContext *context, int64_t words) {
    std::lock_guard<std::mutex> guard(lock());
    for (State *pool : {&state(), &loadState()})
      if (pool->current.get() == context)
        pool->words += words;
  }

  /// The current context, or null before the first; not counted as a use.
  static std::shared_ptr<mlir::MLIRContext> current() {
    std::lock_guard<std::mutex> guard(lock());
    return state().current;
  }

  /// (contexts created, builders on the current one, its packed words).
  static std::tuple<int64_t, int64_t, int64_t> stats() {
    std::lock_guard<std::mutex> guard(lock());
    auto &pool = state();
    return {pool.created, pool.current ? pool.uses : 0, pool.words};
  }

  /// A forked child has only the forking thread. The pool's lock is held
  /// across fork so the child inherits it unlocked, and the child starts a
  /// new context: another thread of the parent may have been using the
  /// current one when it forked. That context is abandoned rather than
  /// destroyed, for the same reason.
  static void handleForks() {
    pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                   [] {
                     for (State *pool : {&state(), &loadState()}) {
                       if (pool->current)
                         new std::shared_ptr<mlir::MLIRContext>(
                             std::move(pool->current));
                       pool->uses = 0;
                       pool->words = 0;
                     }
                     lock().unlock();
                   });
  }

private:
  struct State {
    std::shared_ptr<mlir::MLIRContext> current;
    int64_t uses = 0;
    int64_t words = 0;
    int64_t created = 0;
    // Whether a program with a coupling line asked for a context.
    bool coupled = false;
  };

  static int64_t limit(const char *variable, int64_t fallback) {
    constexpr int64_t kMaximum = int64_t{1} << 40;
    const char *text = std::getenv(variable);
    if (!text || !*text)
      return fallback;
    int64_t value = 0;
    const char *end = text + std::strlen(text);
    auto [stop, error] = std::from_chars(text, end, value);
    if (error != std::errc() || stop != end || value < 1 || value > kMaximum)
      throw std::invalid_argument(
          std::string(variable) + "=" + text +
          " is not valid; it must be a whole number from 1 to " +
          std::to_string(kMaximum) + " (default " + std::to_string(fallback) +
          ")");
    return value;
  }

  static std::mutex &lock() {
    static std::mutex mutex;
    return mutex;
  }
  // Never destroyed: the last context must not be torn down during static
  // destruction, after LLVM's own statics.
  static State &state() {
    static auto *pool = new State();
    return *pool;
  }
  // acquireForLoad's.
  static State &loadState() {
    static auto *pool = new State();
    return *pool;
  }
};

/// The shared contexts of the programs that take expectations: made as
/// SharedContextPool's, with the simulation dialect loaded as well, and
/// retired at the same limits. A builder takes one when the program it
/// builds or reads turns out to hold an expectation; no other program
/// reaches one, so the contexts every other program is built in never load
/// the dialect. Made on first use, as is its handling of forks (that of
/// SharedContextPool::handleForks).
class SimulationContextPool {
public:
  /// A context with the simulation dialect, charged `words` packed words.
  static std::shared_ptr<mlir::MLIRContext> acquire(int64_t words) {
    const SharedContextPool::Budget limits = SharedContextPool::budget();
    static std::once_flag forks;
    std::call_once(forks, [] {
      pthread_atfork([] { lock().lock(); }, [] { lock().unlock(); },
                     [] {
                       State &pool = state();
                       if (pool.current)
                         new std::shared_ptr<mlir::MLIRContext>(
                             std::move(pool.current));
                       pool.uses = 0;
                       pool.words = 0;
                       lock().unlock();
                     });
    });
    std::lock_guard<std::mutex> guard(lock());
    State &pool = state();
    if (!pool.current || ++pool.uses > limits.modules ||
        pool.words >= limits.words) {
      pool.current = makeContext(cudaq_pulse::simulationContextDialects());
      pool.current->loadAllAvailableDialects();
      // A program may hold a coupling line beside its statements.
      pulse::registerCouplingLines(*pool.current);
      pool.uses = 1;
      pool.words = 0;
    }
    pool.words += words;
    return pool.current;
  }

  /// The current context, or null before the first; not counted as a use.
  static std::shared_ptr<mlir::MLIRContext> current() {
    std::lock_guard<std::mutex> guard(lock());
    return state().current;
  }

private:
  struct State {
    std::shared_ptr<mlir::MLIRContext> current;
    int64_t uses = 0;
    int64_t words = 0;
  };
  static std::mutex &lock() {
    static std::mutex mutex;
    return mutex;
  }
  // Never destroyed, as SharedContextPool's.
  static State &state() {
    static auto *pool = new State();
    return *pool;
  }
};

bool isTimedPulseType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, pulse::MeasurementType,
                   pulse::MoveLineType>(type) ||
         pulse::isClassicalType(type);
}

/// Whether `value` is defined in `body` or in a region nested in it.
bool definedIn(mlir::Value value, mlir::Block *body) {
  for (mlir::Block *block = value.getParentBlock(); block;) {
    if (block == body)
      return true;
    mlir::Operation *parent = block->getParentOp();
    if (!parent)
      return false;
    block = parent->getBlock();
  }
  return false;
}

/// Wrap the ops traced into `body` in a `pulse.schedule_block` at the
/// builder's insertion point. The lines, tones and measurements the body
/// uses from outside become its operands; the latest version of every line
/// and tone it holds, and every measurement it takes, become its results.
pulse::ScheduleBlockOp buildScheduleBlock(mlir::OpBuilder &builder,
                                          mlir::Location loc,
                                          std::unique_ptr<mlir::Block> body,
                                          llvm::StringRef policy,
                                          llvm::StringRef callee) {
  // Untimed values (waveforms, constants) may be used after the block, so
  // they are defined before it.
  mlir::Block *parent = builder.getInsertionBlock();
  for (mlir::Operation &op : llvm::make_early_inc_range(*body)) {
    bool untimed = op.getNumRegions() == 0 &&
                   llvm::none_of(op.getOperandTypes(), isTimedPulseType) &&
                   llvm::none_of(op.getResultTypes(), isTimedPulseType) &&
                   llvm::none_of(op.getOperands(), [&](mlir::Value operand) {
                     return operand.getParentBlock() == body.get();
                   });
    if (untimed)
      op.moveBefore(parent, parent->end());
  }

  llvm::SmallVector<mlir::Value> inputs;
  llvm::DenseSet<mlir::Value> seen;
  body->walk([&](mlir::Operation *op) {
    for (mlir::Value operand : op->getOperands())
      if (isTimedPulseType(operand.getType()) &&
          !definedIn(operand, body.get()) && seen.insert(operand).second)
        inputs.push_back(operand);
  });
  llvm::SmallVector<mlir::Value> outputs;
  for (mlir::Operation &op : *body)
    for (mlir::Value result : op.getResults())
      if (mlir::isa<pulse::MeasurementType>(result.getType()) ||
          (pulse::isLinearPulseType(result.getType()) && result.use_empty()))
        outputs.push_back(result);

  llvm::SmallVector<mlir::Type> types;
  for (mlir::Value output : outputs)
    types.push_back(output.getType());
  auto block = pulse::ScheduleBlockOp::create(
      builder, loc, types,
      policy == "alap" ? pulse::SchedulePolicy::ALAP
                       : pulse::SchedulePolicy::ASAP,
      inputs,
      callee.empty() ? mlir::StringAttr() : builder.getStringAttr(callee),
      /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
  block.getBody().push_back(body.release());
  mlir::Block *inner = &block.getBody().front();
  for (mlir::Value input : inputs) {
    mlir::BlockArgument arg = inner->addArgument(input.getType(), loc);
    input.replaceUsesWithIf(arg, [&](mlir::OpOperand &use) {
      return block->isProperAncestor(use.getOwner());
    });
  }
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(inner);
  pulse::YieldOp::create(builder, loc, outputs);
  return block;
}

/// The cycles a waveform lasts, from constants; 0 when they do not say. The
/// op's class is read once and compared with each waveform op's.
static int64_t waveformCycles(mlir::Value waveform) {
  mlir::Operation *def = waveform.getDefiningOp();
  if (!def)
    return 0;
  mlir::TypeID id = def->getName().getTypeID();
  if (id == mlir::TypeID::get<pulse::CustomSamplesOp>())
    return pulse::CustomSamplesOp(def).getDurationCycles();
  if (id == mlir::TypeID::get<pulse::PulseAddOp>() ||
      id == mlir::TypeID::get<pulse::PulseSubOp>() ||
      id == mlir::TypeID::get<pulse::PulseMulOp>() ||
      id == mlir::TypeID::get<pulse::PulseScaleOp>() ||
      id == mlir::TypeID::get<pulse::PulseNegOp>() ||
      id == mlir::TypeID::get<pulse::PulseDerivativeOp>())
    return waveformCycles(def->getOperand(0));
  // Every shape takes its duration as its first operand.
  if (id == mlir::TypeID::get<pulse::GaussianPulseOp>() ||
      id == mlir::TypeID::get<pulse::SquarePulseOp>() ||
      id == mlir::TypeID::get<pulse::DRAGPulseOp>() ||
      id == mlir::TypeID::get<pulse::CosinePulseOp>() ||
      id == mlir::TypeID::get<pulse::TanhRampOp>() ||
      id == mlir::TypeID::get<pulse::GaussianSquarePulseOp>() ||
      id == mlir::TypeID::get<pulse::CustomOp>())
    return pulse::constantIndex(def->getOperand(0)).value_or(0);
  return 0;
}

// What stands for measurement results while build_from_packed builds a
// program. The kernel builder gives a name a value of its own as a loop
// begins where the result the name holds has another holder (a second name,
// a list) and the loop's body may rebind the name: the body's uses of the
// name must become the iteration's value, and the other holder's must not.
// It records that in a record of its own (kOpStandIn) before the loop: the
// result of the record is the shared value under another value (a cast,
// where the loop is about to begin), so the loop that carries the result
// begins on the shared value and gives the iteration's value to the body's
// uses of the cast alone, and a loop around both that carries the shared
// value reaches the cast as any use in its body. A second record, written
// once the loop has been traced, takes the cast out again: every use left
// of it is of what it stood for, and no later record names it (the kernel
// builder names what it stood for). No other record asks about stand-ins,
// and build_from_packed keeps nothing for them.
[[gnu::cold, gnu::noinline]] mlir::Value
makeStandIn(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value held) {
  mlir::Type type = held.getType();
  return mlir::UnrealizedConversionCastOp::create(
             builder, loc, mlir::TypeRange(llvm::ArrayRef<mlir::Type>(type)),
             mlir::ValueRange(held))
      .getResult(0);
}

// The stand-in `held` has served: its loop is over, or was written out.
// `twin`, if any, is the stand-in of another name that began on the same
// shared value and leaves the loop on the same value: the loop was recorded
// as carrying the twin under both names, so the body's uses of this one
// are the iteration's value of the twin.
[[gnu::cold, gnu::noinline]] void serveStandIn(mlir::Value held,
                                               mlir::Value twin) {
  auto standIn = [](mlir::Value value) -> mlir::Operation * {
    mlir::Operation *op = value.getDefiningOp();
    return op && mlir::isa<mlir::UnrealizedConversionCastOp>(op) ? op : nullptr;
  };
  mlir::Operation *cast = standIn(held);
  if (!cast)
    throw std::invalid_argument("packed: malformed stand-in");
  // What every use of it becomes: the value it stood for, or, for a twin
  // (whose uses are all in the loop's body), the iteration's value.
  mlir::Value stood = cast->getOperand(0);
  if (twin) {
    mlir::Operation *first = standIn(twin);
    mlir::scf::ForOp carries;
    unsigned place = 0;
    if (first && first != cast && first->getBlock() == cast->getBlock())
      for (mlir::OpOperand &use : twin.getUses()) {
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
        if (loop && loop->getBlock() == cast->getBlock() &&
            use.getOperandNumber() >= loop.getNumControlOperands()) {
          carries = loop;
          place = use.getOperandNumber() - loop.getNumControlOperands();
          break;
        }
      }
    if (!carries)
      throw std::invalid_argument("packed: malformed stand-in");
    stood = carries.getRegionIterArg(place);
  }
  held.replaceAllUsesWith(stood);
  cast->erase();
}

/// Marks `tone` as the tone of transition (`lower`, `upper`) of a qudit with
/// a carrier per transition, and `module` as holding one.
LLVM_ATTRIBUTE_NOINLINE static void markTransitionTone(mlir::ModuleOp module,
                                                       pulse::ToneOp tone,
                                                       int64_t lower,
                                                       int64_t upper) {
  if (lower < 0 || upper <= lower)
    throw std::invalid_argument("packed: a tone's transition is (lower, upper) "
                                "with 0 <= lower < upper");
  mlir::Builder builder(module.getContext());
  tone->setAttr(pulse::kTransitionAttr,
                builder.getDenseI64ArrayAttr({lower, upper}));
  module->setAttr(pulse::kTransitionTonesAttr, builder.getUnitAttr());
}

/// A period a loop of a packed program states (pulse.round_period): the
/// depth of its loop among the open regions, the period, and the kernel line
/// that states it (0: none known).
struct StatedPeriod {
  size_t depth;
  int64_t period, line;
  std::string file;
};

/// The periods the open loops of the program this thread reads state,
/// innermost last; made where a program first states one.
std::vector<StatedPeriod> &statedPeriods() {
  thread_local std::vector<StatedPeriod> stated;
  return stated;
}

/// Notes the period that a kOpLoopPeriod record (`plen` words at `p`) states
/// for the loop at `depth`: [period, kernel line, the length of the kernel's
/// file name in bytes, the name eight bytes to a word]; `first` where it is
/// the program's first, which drops what a program that failed left.
[[gnu::cold, gnu::noinline]] void
noteLoopPeriod(bool first, size_t depth, const int64_t *p, int64_t plen) {
  if (plen < 3 || p[0] <= 0 || p[2] < 0 || plen != 3 + (p[2] + 7) / 8)
    throw std::invalid_argument("packed: malformed loop period");
  std::vector<StatedPeriod> &stated = statedPeriods();
  if (first)
    stated.clear();
  stated.push_back({depth, p[0], p[1],
                    std::string(reinterpret_cast<const char *>(p + 3),
                                static_cast<size_t>(p[2]))});
}

/// Gives `loop`, the loop at `depth` made where it closed, the period stated
/// for it, if one is, and the kernel line that states it as its place.
[[gnu::cold, gnu::noinline]] void applyLoopPeriod(size_t depth,
                                                  mlir::scf::ForOp loop) {
  std::vector<StatedPeriod> &stated = statedPeriods();
  if (stated.empty() || stated.back().depth != depth)
    return;
  const StatedPeriod &found = stated.back();
  mlir::MLIRContext *context = loop.getContext();
  loop->setAttr(kStatedPeriodAttr,
                mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64),
                                       found.period));
  if (found.line > 0)
    loop->setLoc(mlir::FileLineColLoc::get(
        context, found.file, static_cast<unsigned>(found.line), 0));
  stated.pop_back();
}

class PulseModuleBuilder {
public:
  PulseModuleBuilder() : ctx_(SharedContextPool::acquire()) {
    builder_ = std::make_unique<mlir::OpBuilder>(ctx_.get());
  }

  /// The ids of the lines and tones that the failing operation of a trace
  /// was given: build_from_packed then rejects one that is a result of an
  /// if whose arms leave different lines there, where the if is.
  void expectLost(std::vector<int64_t> results) {
    std::lock_guard<std::mutex> guard(lock_);
    lostLines_ = std::move(results);
  }

#if PULSE_BINDINGS_COUPLED
  /// A builder in the context of the builder that asked (BindingsCoupled.h).
  explicit PulseModuleBuilder(std::shared_ptr<mlir::MLIRContext> context)
      : ctx_(std::move(context)) {
    builder_ = std::make_unique<mlir::OpBuilder>(ctx_.get());
  }
#else
  /// Whether the packed `stream` holds an expectation's record.
  static bool holdsExpectationRecord(
      const nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> &stream) {
    const int64_t *d = stream.data();
    const size_t len = stream.shape(0);
    // A truncated record throws here as it would in the decoder.
    for (size_t cur = 0; cur < len;) {
      const RecordHeader header = readRecordHeader(d, cur, len);
      if (header.opcode == kOpExpectation)
        return true;
      cur += header.headerWords + static_cast<size_t>(header.plen);
    }
    return false;
  }

  /// build_from_packed of a program that holds a coupling line: the second
  /// compilation's, in this builder's context and under its lock.
  LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) PulseModule decodeCoupled(
      const nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> &stream,
      double clock_ghz, int64_t qudit_count,
      const nb::ndarray<double, nb::ndim<1>, nb::c_contig> &qubit_freqs,
      const std::vector<std::string> &param_names,
      const std::vector<std::string> &param_types, const std::string &name,
      int64_t slot_count,
      const std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
          &readout_freqs) {
    // In a context that registers the ops of coupling lines; this builder
    // keeps its own for what else it builds.
    std::shared_ptr<mlir::MLIRContext> context =
        pulse::holdsCouplingLines(*ctx_) ? ctx_
                                         : SharedContextPool::acquireCoupled();
    // A program that also takes an expectation: in a context with the
    // simulation dialect, which registers coupling lines too.
    if (!context->getLoadedDialect<simulation::SimulationDialect>() &&
        holdsExpectationRecord(stream)) [[unlikely]]
      context =
          SimulationContextPool::acquire(static_cast<int64_t>(stream.shape(0)));
    cudaq_pulse::CoupledFailure failure;
    cudaq_pulse::DecodedModule decoded = cudaq_pulse::decodeCoupled(
        context, lostLines_, stream, clock_ghz, qudit_count, qubit_freqs,
        param_names, param_types, name, slot_count, readout_freqs, failure);
    throwCoupled(failure);
    PulseModule result(context, std::move(decoded.module));
    result.runTime_ = decoded.runTime;
    result.shape_.loops = decoded.loops;
    if (decoded.hasLength)
      result.length_ = {decoded.cycles, decoded.most, decoded.controller,
                        std::move(decoded.repeats), std::move(decoded.excess)};
    return result;
  }
#endif

  // ─── Packed-buffer decoder (zero-copy path) ──────────────────────────
  PulseModule build_from_packed(
      nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> stream, double clock_ghz,
      int64_t qudit_count,
      nb::ndarray<double, nb::ndim<1>, nb::c_contig> qubit_freqs,
      std::vector<std::string> param_names = {},
      std::vector<std::string> param_types = {},
      const std::string &name = "main", int64_t slot_count = 0,
      std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
          readout_freqs = std::nullopt) {
    std::lock_guard<std::mutex> guard(lock_);

    const int64_t *d = stream.data();
    const size_t len = stream.shape(0);
#if !PULSE_BINDINGS_COUPLED
    SharedContextPool::charge(ctx_.get(), static_cast<int64_t>(len));
#else
    const bool coupling = holdsCouplingRecord(d, len);
#endif
  // Where the decoding starts again in a context with the simulation dialect
  // (kOpExpectation): everything below is made anew.
  decode:
    auto loc = builder_->getUnknownLoc();

    if (clock_ghz <= 0.0)
      throw std::invalid_argument("packed: clock_ghz must be positive");
    if (qudit_count < 0)
      throw std::invalid_argument("packed: qudit_count cannot be negative");
    if (slot_count < 0)
      throw std::invalid_argument("packed: slot_count cannot be negative");
    if (qubit_freqs.shape(0) < static_cast<size_t>(qudit_count))
      throw std::invalid_argument(
          "packed: fewer qubit frequencies than qudit_count");
    if (param_names.size() != param_types.size())
      throw std::invalid_argument(
          "packed: parameter names and types have different lengths");

    auto module = mlir::ModuleOp::create(loc, mlir::StringRef(name));
    // Owned from the start, so a record that fails frees what was built.
    mlir::OwningOpRef<mlir::ModuleOp> owningModule(module);
    module->setAttr("pulse.qudit_count",
                    builder_->getI64IntegerAttr(qudit_count));
    auto controlSystem =
        pulse::controlSystemAt(builder_->getContext(), clock_ghz);
    if (!controlSystem)
      throw std::invalid_argument("packed: clock_ghz " +
                                  std::to_string(clock_ghz) +
                                  " has no exact period in femtoseconds");
    module->setAttr(pulse::kControlSystemAttr, controlSystem);

    // The frequencies of qudits 0 to qudit_count - 1, in the module's
    // quantum system.
    const double *fdata = qubit_freqs.data();
    size_t flen = static_cast<size_t>(qudit_count);
    llvm::SmallVector<double> freqVec(fdata, fdata + flen);
    module->setAttr(pulse::kQuantumSystemAttr,
                    pulse::quantumSystemAt(builder_->getContext(), freqVec));
    // A readout line's tone, by qudit: the readout frequency where given.
    const double *readoutData = readout_freqs ? readout_freqs->data() : fdata;
    size_t readoutLen = readout_freqs ? readout_freqs->shape(0) : flen;

    // Build func.func type: parameters become block arguments
    llvm::SmallVector<mlir::Type> argTypes;
    auto f64Ty = builder_->getF64Type();
    auto i64Ty = builder_->getIntegerType(64);
    for (auto &pt : param_types) {
      if (pt == "i64")
        argTypes.push_back(i64Ty);
      else if (pt == "f64")
        argTypes.push_back(f64Ty);
      else
        throw std::invalid_argument("packed: unsupported parameter type '" +
                                    pt + "'");
    }

    // Runtime qudits follow the numeric parameters: qref arguments with
    // their slot, bound to carriers by specialize().
    auto qrefTy = pulse::QuditType::get(ctx_.get());
    const unsigned firstSlot = argTypes.size();
    argTypes.append(static_cast<size_t>(slot_count), qrefTy);
    auto funcType = builder_->getFunctionType(argTypes, {});
    auto funcOp = mlir::func::FuncOp::create(loc, "main", funcType);
    for (int64_t k = 0; k < slot_count; ++k)
      funcOp.setArgAttr(firstSlot + k, "pulse.slot",
                        builder_->getI64IntegerAttr(k));
    module.push_back(funcOp);
    auto *entryBlock = funcOp.addEntryBlock();
    builder_->setInsertionPointToStart(entryBlock);

    // Store parameter name metadata on the module for later use
    if (!param_names.empty()) {
      llvm::SmallVector<mlir::Attribute> nameAttrs;
      for (auto &n : param_names)
        nameAttrs.push_back(builder_->getStringAttr(n));
      module->setAttr("pulse.param_names", builder_->getArrayAttr(nameAttrs));
    }

    auto driveTy = pulse::DriveLineType::get(ctx_.get());
    auto readoutTy = pulse::ReadoutLineType::get(ctx_.get());
    // Whether a move line was taken (kOpAllocMove).
    bool tookMoveLine = false;
    auto toneTy = pulse::ToneType::get(ctx_.get());
    auto wfTy = pulse::WaveformType::get(ctx_.get());
    auto durTy = pulse::DurationType::get(ctx_.get());
    auto measTy = pulse::MeasurementType::get(ctx_.get());

    llvm::DenseMap<int64_t, mlir::Value> ssa;
    llvm::DenseMap<int64_t, mlir::Value> qubitSSA;
    // The open schedule blocks as (policy, callee), innermost last, and the
    // ids of the values bound inside them, so that a block's results can
    // take them over when it closes.
    // (policy, callee, max_duration_cycles or -1) of each open block.
    std::vector<std::tuple<std::string, std::string, int64_t>> blocks;
    llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t, 1>> blockVids;
    // Whether the program computes something at run time (a select, a
    // classical call, a value an if yields) or changes a frame in a branch;
    // `openIfs` counts the ifs being built.
    bool runTime = false;
    int64_t openIfs = 0;
    // The readouts in the kernel's order, whether an if or a select has
    // begun, and whether a pass can copy a readout: one in a loop (peeled
    // or unrolled) or after an if or a select begins (run in both arms of
    // an if on a selected value). Only then are the readouts numbered.
    llvm::SmallVector<mlir::Operation *> kernelReadouts;
    bool branched = false;
    bool copyable = false;
    bool tookExpectation = false;

    auto bind = [&](int64_t vid, mlir::Value v) {
      ssa[vid] = v;
      if (!blocks.empty())
        blockVids[v].push_back(vid);
    };
    // The results of ifs that are no value: one whose arms leave versions
    // of different lines (or of different lines' tones) there, as two names
    // swapped in one arm do. By result id, the word of the if's record and
    // the result's place. Such a result is not made, so the if yields each
    // line once; what reads it is the error, at its if.
    llvm::DenseMap<int64_t, MixedResult> mixed;
    // For the results of an if in an arm of another: what entered it.
    llvm::DenseMap<mlir::Value, mlir::Value> entered;
    auto look = [&](int64_t vid) -> mlir::Value {
      auto it = ssa.find(vid);
      if (it == ssa.end()) [[unlikely]]
        unknownValue(mixed, vid);
      return it->second;
    };
    // Region bodies are built in detached blocks and moved into their scf op
    // when the region closes; values they use from outside stay in scope.
    struct Region {
      bool isLoop;
      int64_t lb = 0, ub = 0, step = 1;
      mlir::Value condition;
      mlir::Block *parent;
      std::unique_ptr<mlir::Block> body;
      std::unique_ptr<mlir::Block> elseBody;
      // The links of classical calls as the region began, and as its then
      // arm ended: a link a region sends on is carried out of it.
      std::map<int64_t, mlir::Value> linksBefore = {}, linksThen = {};
      // What the region lasts serially (its else arm in `elseCycles`), and
      // the word of its first record.
      int64_t cycles = 0, elseCycles = 0;
      size_t word = 0;
      // Where its record in `excess` begins, once a wait whose length floats
      // set is in it.
      size_t excessAt = 0;
    };
    std::vector<Region> regions;
    // The loops left at run time whose pulse.leave_if is made and not yet
    // given its values: the op, where its round's trace reached it, and the
    // links of classical calls as they were there.
    std::vector<std::pair<mlir::Operation *, std::map<int64_t, mlir::Value>>>
        leaves;
    // Of those, the ones whose loop runs out its budget instead (the op is
    // marked while it waits for its values), and the ops to make such loops
    // of once every record is read.
    llvm::SmallPtrSet<mlir::Operation *, 2> runsOut;
    llvm::SmallVector<mlir::Operation *, 2> runOut;
    // Whether a loop of the program states its period (pulse.round_period).
    bool periodsStated = false;
    // A record that fails leaves regions open, whose blocks use values of
    // the blocks around them, and a vector frees its elements in no set
    // order: every open block drops its uses before any is freed.
    auto dropOpenRegions = llvm::make_scope_exit([&regions] {
      for (Region &region : regions)
        for (mlir::Block *block : {region.body.get(), region.elseBody.get()})
          if (block)
            for (mlir::Operation &op : *block)
              op.dropAllReferences();
    });
    // A schedule block is a region with neither loop bounds nor a condition.
    auto isBlock = [](const Region &region) {
      return !region.isLoop && !region.condition;
    };

    // A negative index -1 - k is slot k.
    auto getQubit = [&](int64_t q) -> mlir::Value {
      if (q < 0 && -1 - q < slot_count)
        return entryBlock->getArgument(firstSlot + (-1 - q));
      if (q < 0 || q >= qudit_count)
        throw std::invalid_argument("packed: qubit index out of range: " +
                                    std::to_string(q));
      auto it = qubitSSA.find(q);
      if (it != qubitSSA.end())
        return it->second;
      // Allocate outside any region, so every later use is dominated.
      mlir::OpBuilder::InsertionGuard guard(*builder_);
      if (!regions.empty())
        builder_->setInsertionPointToEnd(regions.front().parent);
      auto alloc = pulse::QuditAllocOp::create(*builder_, loc, qrefTy,
                                               builder_->getI64IntegerAttr(q));
      auto v = alloc.getResult();
      qubitSSA[q] = v;
      return v;
    };

    // Classical calls: the declared functions by index, and the current
    // version of each link, created at function entry when first used.
    std::vector<classical::CallableOp> callables;
    std::map<int64_t, mlir::Value> links;
    auto linkOf = [&](int64_t device) -> mlir::Value {
      auto it = links.find(device);
      if (it != links.end())
        return it->second;
      mlir::OpBuilder::InsertionGuard guard(*builder_);
      if (!regions.empty())
        builder_->setInsertionPointToEnd(regions.front().parent);
      auto get = classical::GetLinkOp::create(
          *builder_, loc, classical::LinkType::get(ctx_.get()),
          builder_->getI64IntegerAttr(device));
      for (Region &open : regions)
        open.linksBefore.try_emplace(device, get.getLink());
      links[device] = get.getLink();
      return get.getLink();
    };
    auto callableAt = [&](int64_t index) -> classical::CallableOp {
      if (index < 0 || static_cast<size_t>(index) >= callables.size())
        throw std::invalid_argument("packed: unknown classical function " +
                                    std::to_string(index));
      return callables[static_cast<size_t>(index)];
    };
    // The links one arm or body changed, as (device, before, after).
    auto changedLinks = [](const std::map<int64_t, mlir::Value> &before,
                           const std::map<int64_t, mlir::Value> &a,
                           const std::map<int64_t, mlir::Value> &b) {
      llvm::SmallVector<std::tuple<int64_t, mlir::Value, mlir::Value>> out;
      for (auto &[device, value] : before) {
        auto ia = a.find(device), ib = b.find(device);
        mlir::Value va = ia == a.end() ? value : ia->second;
        mlir::Value vb = ib == b.end() ? value : ib->second;
        if (va != value || vb != value)
          out.push_back({device, va, vb});
      }
      return out;
    };

    size_t cur = 0;
    // What the program lasts played op after op, in cycles, which no
    // schedule of it exceeds: a loop's body times its trip count, the longer
    // arm of an if. Past `maxCycles` (2**60) it is an error at the record
    // that crosses it. Past `mostCycles` (the controller's longest program
    // times the lines the program takes, else 2**60) the schedule refuses
    // it, naming the length it lasts; a call's wait lengths are checked
    // against it (length_).
    int64_t maxCycles = int64_t(1) << 60;
    int64_t mostCycles = maxCycles;
    bool controllerLimit = false;
    bool loops = false;
    int64_t serialCycles = 0;
    std::vector<int64_t> waitRepeats;
    // The waits whose length is an answer of a classical call, counted as
    // the kernel writes them.
    int64_t answerWaits = 0;
    // The loops and ifs around those waits, from the first: wait k is
    // [0, k], a loop [1, trips] ... [3], an if [2, then cycles, else
    // cycles] ... [4] ... [3] (its arms at their waits' lowest lengths).
    // Kept only when such a wait is in an if, whose longer arm can depend on
    // the lengths.
    std::vector<int64_t> excess;
    bool waitInIf = false;
    auto tooLong = [&](size_t word) {
      throw PackedValueError(
          controllerLimit
              ? std::string("the program lasts more than 2**60 cycles, more "
                            "than a schedule counts and than the longest "
                            "program of the controller "
                            "(Controller.max_program_duration)")
              : std::string("the program lasts more than 2**60 cycles, more "
                            "than a schedule counts"),
          word);
    };
    auto lengthen = [&](int64_t cycles, size_t word) {
      int64_t &into = regions.empty()           ? serialCycles
                      : regions.back().elseBody ? regions.back().elseCycles
                                                : regions.back().cycles;
      std::optional<int64_t> sum = checkedAdd(into, cycles);
      if (!sum || *sum > maxCycles) [[unlikely]]
        tooLong(word);
      into = *sum;
    };
    auto trips = [](const Region &loop) -> uint64_t {
      return loop.ub > loop.lb
                 ? (static_cast<uint64_t>(loop.ub) -
                    static_cast<uint64_t>(loop.lb) + loop.step - 1) /
                       static_cast<uint64_t>(loop.step)
                 : 0;
    };
    while (cur < len) {
      const RecordHeader header = readRecordHeader(d, cur, len);
      const int opcode = header.opcode;
      const int64_t plen = header.plen;
      const int pmask = header.pmask;
      const size_t headerWords = header.headerWords;
      if (cur + headerWords + static_cast<size_t>(plen) > len)
        throw std::invalid_argument("packed: truncated record at word " +
                                    std::to_string(cur));
      const int64_t *p = d + cur + headerWords;

      // A line of a control system that names its lines, or whose line
      // states a transition or a Rabi scale (_named_lines.py): payload
      // qudit, line, tone, then its place among its qudit's lines of the
      // role (`line`, 0: none), its tone's frequency (NaN: the qudit's),
      // its Rabi scale (NaN: the qudit's) and its transition (lower << 16 |
      // upper, or -1).
      auto namedLine = [&](mlir::Operation *op, const int64_t *q) {
        if (q[3] > 0)
          op->setAttr("line", builder_->getI64IntegerAttr(q[3]));
        double hz = i2f(q[4]);
        if (!std::isnan(hz))
          op->setAttr("frequency_hz", builder_->getF64FloatAttr(hz));
        double scale = i2f(q[5]);
        if (!std::isnan(scale))
          op->setAttr("drive_scale_rad_per_ns",
                      builder_->getF64FloatAttr(scale));
        if (q[6] >= 0) {
          op->setAttr("transition",
                      builder_->getDenseI64ArrayAttr(
                          {(q[6] >> 16) & 0x3FFF, q[6] & 0xFFFF}));
          // Bit 30: the target's model drives that transition alone.
          if (q[6] & (int64_t{1} << 30))
            op->setAttr("drives_one_transition", builder_->getUnitAttr());
        }
      };
      auto requirePayload = [&](int64_t expected) {
        if (plen != expected)
          throw std::invalid_argument(
              "packed: opcode " + std::to_string(opcode) + " expects " +
              std::to_string(expected) + " payload words, got " +
              std::to_string(plen));
      };

      // Helper: get SSA value for a waveform arg slot. If the param_mask
      // bit is set, the slot holds a vid (block arg ref); otherwise it's
      // a literal that needs an arith.constant.
      //
      // Each of these helpers may create a constant or reject a literal, and
      // C++ leaves the order in which a call's arguments are evaluated
      // unspecified: the Linux x86_64 build took them right to left, the
      // others left to right. A case that uses more than one of them calls
      // each in a statement of its own, in the order of the operation's
      // operands, so that every build creates the same constants in the same
      // order and names the same literal when two are rejected.
      auto getI64Arg = [&](int slot) -> mlir::Value {
        if (pmask & (1 << slot))
          return look(p[slot]);
        return mlir::arith::ConstantIntOp::create(*builder_, loc, p[slot], 64)
            .getResult();
      };
      auto getF64Arg = [&](int slot) -> mlir::Value {
        if (pmask & (1 << slot))
          return look(p[slot]);
        return mlir::arith::ConstantFloatOp::create(*builder_, loc, f64Ty,
                                                    llvm::APFloat(i2f(p[slot])))
            .getResult();
      };
      // The literals an op cannot take, named as the kernel wrote them.
      auto literal = [&](int slot) { return !(pmask & (1 << slot)); };
      auto finite = [&](int slot, const char *what) {
        if (literal(slot) && !std::isfinite(i2f(p[slot]))) [[unlikely]]
          rejectFloat(what, "must be finite", i2f(p[slot]), cur);
        return getF64Arg(slot);
      };
      auto positive = [&](int slot, const char *what) {
        if (literal(slot) && !(i2f(p[slot]) > 0.0)) [[unlikely]]
          rejectFloat(what, "must be positive", i2f(p[slot]), cur);
        return finite(slot, what);
      };

      switch (opcode) {

      case kOpForBegin: {
        requirePayload(3);
        Region region{true,
                      p[0],
                      p[1],
                      p[2],
                      {},
                      builder_->getBlock(),
                      std::make_unique<mlir::Block>(),
                      nullptr};
        if (region.step <= 0)
          throw std::invalid_argument("packed: loop step must be positive");
        region.word = cur;
        region.linksBefore = links;
        builder_->setInsertionPointToEnd(region.body.get());
        regions.push_back(std::move(region));
        loops = true;
        break;
      }
      case kOpForEnd: {
        if (regions.empty() || !regions.back().isLoop || plen < 1 || p[0] < 0 ||
            plen != 1 + 3 * p[0])
          throw std::invalid_argument("packed: malformed loop end");
        Region region = std::move(regions.back());
        regions.pop_back();
        {
          std::optional<uint64_t> total =
              checkedMul(trips(region), static_cast<uint64_t>(region.cycles));
          if (!total || *total > static_cast<uint64_t>(maxCycles)) [[unlikely]]
            tooLong(region.word);
          lengthen(static_cast<int64_t>(*total), region.word);
        }
        if (region.excessAt)
          excess.push_back(3);
        builder_->setInsertionPointToEnd(region.parent);
        const int64_t n = p[0];
        // A value carried under two names is one iteration argument.
        llvm::SmallVector<mlir::Value> inits, yields;
        llvm::SmallVector<size_t> argOf;
        llvm::DenseMap<int64_t, size_t> argOfInit;
        // A name an if in the body leaves as no one line (the if binds it
        // to different lines) is no value to carry. One the body itself
        // made is bound in every iteration before it is read, as it was in
        // the first, so it is left out, and is no value after the loop.
        // One from before the loop may be read by the next iteration, which
        // the records do not tell; so may one that was no one line when the
        // loop began.
        const size_t notCarried = std::numeric_limits<size_t>::max();
        for (int64_t i = 0; i < n; ++i) {
          int64_t init = p[1 + i];
          if (!mixed.empty()) [[unlikely]] {
            auto lost = mixed.find(p[1 + n + i]);
            if (lost != mixed.end()) {
              MixedResult from = lost->second;
              if (init >= 0)
                rejectArms(from, /*carried=*/true);
              mixed.insert_or_assign(p[1 + 2 * n + i], from);
              if (llvm::is_contained(lostLines_, p[1 + 2 * n + i]))
                rejectArms(from);
              argOf.push_back(notCarried);
              continue;
            }
            if (init >= 0) {
              auto began = mixed.find(init);
              if (began != mixed.end())
                rejectArms(began->second, /*carried=*/true);
            }
          }
          mlir::Value next = look(p[1 + n + i]);
          if (init >= 0) {
            auto [it, inserted] = argOfInit.try_emplace(init, inits.size());
            if (!inserted) {
              if (yields[it->second] != next)
                throw std::invalid_argument(
                    "packed: one loop value carried to two different values");
              argOf.push_back(it->second);
              continue;
            }
          }
          argOf.push_back(inits.size());
          inits.push_back(init >= 0 ? look(init)
                                    : mlir::ub::PoisonOp::create(
                                          *builder_, loc, next.getType()));
          yields.push_back(next);
        }
        // Links the body sent on are carried by the loop.
        llvm::SmallVector<std::pair<int64_t, size_t>> carriedLinks;
        for (auto [device, after, unused] :
             changedLinks(region.linksBefore, links, links)) {
          (void)unused;
          carriedLinks.push_back({device, inits.size()});
          inits.push_back(region.linksBefore.at(device));
          yields.push_back(after);
        }
        auto index = [&](int64_t v) -> mlir::Value {
          return mlir::arith::ConstantIndexOp::create(*builder_, loc, v);
        };
        // One statement for each bound: the order in which a call's
        // arguments are evaluated is unspecified, and each creates a constant.
        mlir::Value lowerBound = index(region.lb);
        mlir::Value upperBound = index(region.ub);
        mlir::Value step = index(region.step);
        auto loop = mlir::scf::ForOp::create(*builder_, loc, lowerBound,
                                             upperBound, step, inits);
        mlir::Block *body = loop.getBody();
        if (!body->empty())
          body->getTerminator()->erase();
        body->getOperations().splice(body->end(), region.body->getOperations());
        {
          mlir::OpBuilder::InsertionGuard guard(*builder_);
          builder_->setInsertionPointToEnd(body);
          mlir::scf::YieldOp::create(*builder_, loc, yields);
        }
        for (auto [init, arg] : llvm::zip(inits, loop.getRegionIterArgs()))
          init.replaceUsesWithIf(arg, [&](mlir::OpOperand &use) {
            return loop->isProperAncestor(use.getOwner());
          });
        for (int64_t i = 0; i < n; ++i)
          if (argOf[i] != notCarried)
            bind(p[1 + 2 * n + i], loop.getResult(argOf[i]));
        for (auto [device, index] : carriedLinks)
          links[device] = loop.getResult(index);
        if (periodsStated) [[unlikely]]
          applyLoopPeriod(regions.size() + 1, loop);
        break;
      }
      case kOpIfBegin: {
        requirePayload(1);
        Region region{false,
                      0,
                      0,
                      1,
                      look(p[0]),
                      builder_->getBlock(),
                      std::make_unique<mlir::Block>(),
                      nullptr};
        region.word = cur;
        region.linksBefore = links;
        builder_->setInsertionPointToEnd(region.body.get());
        regions.push_back(std::move(region));
        ++openIfs;
        branched = true;
        break;
      }
      case kOpElse: {
        requirePayload(0);
        if (regions.empty() || regions.back().isLoop ||
            isBlock(regions.back()) || regions.back().elseBody)
          throw std::invalid_argument("packed: else outside an if");
        regions.back().elseBody = std::make_unique<mlir::Block>();
        if (regions.back().excessAt)
          excess.push_back(4);
        regions.back().linksThen = links;
        links = regions.back().linksBefore;
        builder_->setInsertionPointToEnd(regions.back().elseBody.get());
        break;
      }
      case kOpIfEnd: {
        if (regions.empty() || regions.back().isLoop ||
            isBlock(regions.back()) || plen < 1 || p[0] < 0 ||
            plen != 1 + 3 * p[0])
          throw std::invalid_argument("packed: malformed if end");
        Region region = std::move(regions.back());
        regions.pop_back();
        lengthen(std::max(region.cycles, region.elseCycles), region.word);
        if (region.excessAt) {
          excess[region.excessAt + 1] = region.cycles;
          excess[region.excessAt + 2] = region.elseCycles;
          excess.push_back(3);
        }
        --openIfs;
        builder_->setInsertionPointToEnd(region.parent);
        const int64_t n = p[0];
        llvm::SmallVector<mlir::Value> thenValues, elseValues;
        llvm::SmallVector<mlir::Type> types;
        // Whether a tone's op is still in view at this if: made in a block
        // that is open around it. A read made there is the one a later
        // read of the same tone returns, in the arms of this if too.
        auto kept = [&](mlir::Operation *op) {
          mlir::Block *block = op->getBlock();
          return block == region.parent ||
                 llvm::any_of(regions, [&](const Region &around) {
                   return block == around.parent;
                 });
        };
        // The record's results that the if has, by place in the record,
        // and, in an arm of another if, what entered this one for each.
        // `made` is filled only once a result is left out: until then the
        // results are the record's, place for place.
        llvm::SmallVector<int64_t> made;
        bool dropped = false;
        auto drop = [&](int64_t place) {
          if (!dropped)
            for (int64_t before = 0; before < place; ++before)
              made.push_back(before);
          dropped = true;
        };
        llvm::SmallVector<std::pair<size_t, mlir::Value>, 4> began;
        // The arms' values were made before this record: whether any is no
        // value is known before its results are looked at.
        const bool someMixed = !mixed.empty();
        for (int64_t i = 0; i < n; ++i) {
          // A result either arm takes from an if that left different lines
          // there is none either.
          if (someMixed) [[unlikely]] {
            auto lost = mixed.find(p[1 + i]);
            if (lost == mixed.end())
              lost = mixed.find(p[1 + n + i]);
            if (lost != mixed.end()) {
              MixedResult from = lost->second;
              drop(i);
              mixed.insert_or_assign(p[1 + 2 * n + i], from);
              if (llvm::is_contained(lostLines_, p[1 + 2 * n + i]))
                rejectArms(from);
              continue;
            }
          }
          mlir::Value then = look(p[1 + i]), other = look(p[1 + n + i]);
          // A result is one line, or one tone, on either path: an arm that
          // leaves another line there (two names swapped in one arm) would
          // make every later op on it play one path's line on both. An arm
          // that operated once on what the other arm left alone began with
          // it: one line or tone, with no walk and no look at its type.
          mlir::Value entry;
          if (madeFrom(then, other)) [[likely]] {
            entry = other;
          } else if (madeFrom(other, then)) {
            entry = then;
#if PULSE_BINDINGS_COUPLED
          } else if (madeOnCouplingLine(then, other)) {
            entry = other;
          } else if (madeOnCouplingLine(other, then)) {
            entry = then;
          } else if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                               pulse::ToneType, pulse::CouplingLineType,
                               pulse::MoveLineType>(then.getType())) {
#else
          } else if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                               pulse::ToneType, pulse::MoveLineType>(
                         then.getType())) {
#endif
            mlir::Value a = enteringArm(then, region.body.get(), entered);
            mlir::Value b = enteringArm(other, region.elseBody.get(), entered);
            if (a != b && differentLines(then, region.body.get(), a, other,
                                         region.elseBody.get(), kept))
                [[unlikely]] {
              MixedResult from{cur, i,
                               mlir::isa<pulse::ToneType>(then.getType())};
              drop(i);
              mixed.insert_or_assign(p[1 + 2 * n + i], from);
              if (llvm::is_contained(lostLines_, p[1 + 2 * n + i]))
                rejectArms(from);
              continue;
            }
            if (a == b)
              entry = a;
          }
          if (openIfs > 0 && entry)
            began.push_back({thenValues.size(), entry});
          if (dropped) [[unlikely]]
            made.push_back(i);
          thenValues.push_back(then);
          elseValues.push_back(other);
          types.push_back(then.getType());
#if PULSE_BINDINGS_COUPLED
          runTime |= yieldsValue(types.back()) &&
                     !mlir::isa<pulse::CouplingLineType>(types.back());
#else
          runTime |= yieldsValue(types.back());
#endif
        }
        // A link either arm sent on leaves the branch as a result.
        const auto &thenLinks = region.elseBody ? region.linksThen : links;
        const auto &elseLinks = region.elseBody ? links : region.linksBefore;
        llvm::SmallVector<std::pair<int64_t, unsigned>> branchLinks;
        for (auto [device, a, b] :
             changedLinks(region.linksBefore, thenLinks, elseLinks)) {
          branchLinks.push_back({device, static_cast<unsigned>(types.size())});
          thenValues.push_back(a);
          elseValues.push_back(b);
          types.push_back(a.getType());
        }
        // A measurement is tested with pulse.is_set; an answer of a
        // classical call is already a boolean.
        mlir::Value condition = region.condition;
        if (mlir::isa<pulse::MeasurementType>(condition.getType()))
          condition = pulse::IsSetOp::create(*builder_, loc,
                                             builder_->getI1Type(), condition);
        auto branch = mlir::scf::IfOp::create(*builder_, loc, types, condition,
                                              /*withElseRegion=*/true);
        auto fill = [&](mlir::Block *arm, mlir::Block *source,
                        llvm::ArrayRef<mlir::Value> values) {
          if (!arm->empty())
            arm->getTerminator()->erase();
          if (source)
            arm->getOperations().splice(arm->end(), source->getOperations());
          mlir::OpBuilder::InsertionGuard guard(*builder_);
          builder_->setInsertionPointToEnd(arm);
          mlir::scf::YieldOp::create(*builder_, loc, values);
        };
        fill(branch.thenBlock(), region.body.get(), thenValues);
        fill(branch.elseBlock(), region.elseBody.get(), elseValues);
        if (!dropped) [[likely]] {
          for (int64_t i = 0; i < n; ++i)
            bind(p[1 + 2 * n + i], branch.getResult(i));
        } else {
          for (size_t k = 0; k < made.size(); ++k)
            bind(p[1 + 2 * n + made[k]], branch.getResult(k));
        }
        for (auto [k, value] : began)
          entered[branch.getResult(k)] = value;
        for (auto [device, index] : branchLinks)
          links[device] = branch.getResult(index);
        break;
      }
      case kOpBlockBegin: {
#if PULSE_BINDINGS_COUPLED
        if (coupling)
          refuseBesideCouplingLine(
              "a kernel with its own schedule (schedule=); compile with "
              "flatten_schedules=True");
#endif
        // [policy (0 = asap, 1 = alap), callee name bytes, name words...,
        //  max_duration_cycles (optional)]
        if (plen < 2 || p[0] < 0 || p[0] > 1 || p[1] < 0)
          throw std::invalid_argument("packed: malformed schedule block");
        int64_t nameWords = (p[1] + 7) / 8;
        if (plen != 2 + nameWords && plen != 3 + nameWords)
          throw std::invalid_argument("packed: malformed schedule block");
        int64_t budget = plen == 3 + nameWords ? p[2 + nameWords] : -1;
        if (plen == 3 + nameWords && budget <= 0)
          throw std::invalid_argument("packed: malformed schedule block");
        Region region{false,
                      0,
                      0,
                      1,
                      {},
                      builder_->getBlock(),
                      std::make_unique<mlir::Block>(),
                      nullptr};
        blocks.emplace_back(p[0] == 0 ? "asap" : "alap",
                            std::string(reinterpret_cast<const char *>(p + 2),
                                        static_cast<size_t>(p[1])),
                            budget);
        region.linksBefore = links;
        builder_->setInsertionPointToEnd(region.body.get());
        regions.push_back(std::move(region));
        break;
      }
      case kOpBlockEnd: {
        requirePayload(0);
        if (regions.empty() || !isBlock(regions.back()))
          throw std::invalid_argument(
              "packed: schedule block end without a begin");
        Region region = std::move(regions.back());
        regions.pop_back();
        lengthen(region.cycles, cur);
        auto [policy, callee, budget] = std::move(blocks.back());
        blocks.pop_back();
        builder_->setInsertionPointToEnd(region.parent);
        auto block = buildScheduleBlock(*builder_, loc, std::move(region.body),
                                        policy, callee);
        if (budget > 0)
          block->setAttr("max_duration_cycles",
                         builder_->getI64IntegerAttr(budget));
        auto yielded = block.getBody().front().getTerminator()->getOperands();
        // The last version of a link the block sent on is a block result.
        for (auto &[device, value] : links)
          for (auto [inner, result] : llvm::zip(yielded, block.getResults()))
            if (inner == value) {
              value = result;
              break;
            }
        for (auto [inner, result] : llvm::zip(yielded, block.getResults())) {
          auto it = blockVids.find(inner);
          if (it == blockVids.end())
            continue;
          for (int64_t vid : it->second)
            bind(vid, result);
        }
        if (blocks.empty())
          blockVids.clear();
        break;
      }

      case kOpAllocDrive: {
        if (plen != kNamedLinePayload)
          requirePayload(3);
        auto qref = getQubit(p[0]);
        auto gdl = pulse::GetDriveLineOp::create(*builder_, loc, driveTy,
                                                 toneTy, qref);
        if (p[0] >= 0)
          gdl->setAttr("frequency_hz",
                       builder_->getF64FloatAttr(freqVec[p[0]]));
        if (plen == kNamedLinePayload)
          namedLine(gdl, p);
        bind(p[1], gdl.getLine());
        bind(p[2], gdl.getTone());
        break;
      }

      case kOpAllocReadout: {
        if (plen != kNamedLinePayload)
          requirePayload(3);
        auto qref = getQubit(p[0]);
        auto grl = pulse::GetReadoutLineOp::create(*builder_, loc, readoutTy,
                                                   toneTy, qref);
        if (p[0] >= 0) {
          grl->setAttr(
              "frequency_hz",
              builder_->getF64FloatAttr(static_cast<size_t>(p[0]) < readoutLen
                                            ? readoutData[p[0]]
                                            : freqVec[p[0]]));
        }
        if (plen == kNamedLinePayload)
          namedLine(grl, p);
        bind(p[1], grl.getLine());
        bind(p[2], grl.getTone());
        break;
      }

      // The records of a coupling line. The file's second compilation
      // builds them; the first hands the program to it, to be decoded
      // again from its start (BindingsCoupled.h).
      case kOpAllocCoupling:
#if PULSE_BINDINGS_COUPLED
      {
        // (count, result, qudits...[, controller, delay_cycles
        // [, grid_cycles]]): the line of the control of the qudits, and
        // what the control system says of it (the controller that drives
        // it among several, -1 for none; its delay in program cycles; its
        // own timestep in program cycles, where it states one).
        bool grid = plen >= 6 && p[0] + 5 == plen;
        bool facts = grid || (plen >= 5 && p[0] + 4 == plen);
        if (plen < 3 || p[0] < 1 || !(p[0] + 2 == plen || facts))
          throw std::invalid_argument("packed: malformed coupling line");
        if (grid && p[4 + p[0]] < 1)
          throw std::invalid_argument("packed: malformed coupling line");
        llvm::SmallVector<mlir::Value, 2> qudits;
        for (int64_t j = 0; j < p[0]; ++j)
          qudits.push_back(getQubit(p[2 + j]));
        // Said first: the op verifies only in a module that says so.
        module->setAttr(kCouplingLinesAttr, builder_->getUnitAttr());
        auto line = pulse::GetCouplingLineOp::create(
            *builder_, loc, pulse::CouplingLineType::get(ctx_.get()), qudits);
        if (facts) {
          mlir::Type i64 = builder_->getI64Type();
          if (int64_t controller = p[2 + p[0]]; controller >= 0)
            line->setAttr("controller",
                          mlir::IntegerAttr::get(i64, controller));
          if (int64_t delay = p[3 + p[0]]; delay != 0)
            line->setAttr("delay_cycles", mlir::IntegerAttr::get(i64, delay));
          if (grid)
            line->setAttr("grid_cycles",
                          mlir::IntegerAttr::get(i64, p[4 + p[0]]));
        }
        bind(p[1], line.getLine());
        break;
      }
#endif

      case kOpDriveCouplingToned:
#if PULSE_BINDINGS_COUPLED
      {
        // (line, waveform, tone, result line, result tone, start,
        // duration): a pulse on a coupling line at the line's tone, the
        // regular pulse.drive.
        requirePayload(7);
        if (!mlir::isa<pulse::CouplingLineType>(look(p[0]).getType()))
          throw std::invalid_argument("packed: a drive at a coupling line's "
                                      "tone plays on a coupling line");
        // -1: not scheduled yet.
        std::optional<int64_t> start, duration;
        if (p[5] != -1)
          start = p[5];
        if (p[6] != -1)
          duration = p[6];
        auto pumped = pulse::DriveOp::create(
            *builder_, loc, look(p[0]).getType(), toneTy, look(p[0]),
            look(p[1]), look(p[2]), start, duration, /*period_cycles=*/{});
        bind(p[3], pumped.getUpdatedLine());
        bind(p[4], pumped.getUpdatedTone());
        lengthen(waveformCycles(pumped.getPulse()), cur);
        break;
      }
#endif

      case kOpDriveCoupling:
#if PULSE_BINDINGS_COUPLED
      {
        // (line, waveform, result, start, duration): a pulse on a coupling
        // line, which comes after the record that fetched the line.
        requirePayload(5);
        if (!mlir::isa<pulse::CouplingLineType>(look(p[0]).getType()))
          throw std::invalid_argument("packed: a drive with no tone plays on "
                                      "a coupling line");
        auto driveOp = pulse::DriveBasebandOp::create(
            *builder_, loc, look(p[0]).getType(), look(p[0]), look(p[1]),
            p[3] != -1 ? std::optional<int64_t>(p[3]) : std::nullopt,
            p[4] != -1 ? std::optional<int64_t>(p[4]) : std::nullopt,
            /*period_cycles=*/{});
        bind(p[2], driveOp.getUpdatedLine());
        lengthen(waveformCycles(driveOp.getPulse()), cur);
        break;
      }
#endif

      case kOpCouplingTone:
#if PULSE_BINDINGS_COUPLED
      {
        // (result, frequency, phase, qudit a, scale a, qudit b, scale b):
        // the tone of the coupling line of qudits a and b, at the frequency
        // their coupling's operator turns at, which follows each qudit's
        // drive tone scaled by the level change the operator makes of it.
        requirePayload(7);
        auto fc = mlir::arith::ConstantFloatOp::create(
            *builder_, loc, builder_->getF64Type(), llvm::APFloat(i2f(p[1])));
        auto pc = mlir::arith::ConstantFloatOp::create(
            *builder_, loc, builder_->getF64Type(), llvm::APFloat(i2f(p[2])));
        auto t = pulse::ToneOp::create(*builder_, loc, toneTy, fc.getResult(),
                                       pc.getResult());
        t->setAttr(kCouplingToneAttr,
                   builder_->getDenseI64ArrayAttr({p[3], p[4], p[5], p[6]}));
        bind(p[0], t.getResult());
        break;
      }
#else
        return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                             param_names, param_types, name, slot_count,
                             readout_freqs);
#endif

      case kOpAllocMove: {
#if !PULSE_BINDINGS_COUPLED
        // A context registers move lines beside coupling lines: a program
        // that takes one, in a context that does not, is decoded again from
        // its start by the file's second compilation, in one that does.
        if (!pulse::holdsCouplingLines(*ctx_)) [[unlikely]]
          return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                               param_names, param_types, name, slot_count,
                               readout_freqs);
#endif
        // [move line index, result]: made before the regions around it, as
        // a qudit is, so that every later use is dominated.
        requirePayload(2);
        if (p[0] < 0)
          throw std::invalid_argument("packed: negative move line index");
        mlir::OpBuilder::InsertionGuard guard(*builder_);
        if (!regions.empty())
          builder_->setInsertionPointToEnd(regions.front().parent);
        auto line = pulse::GetMoveLineOp::create(
            *builder_, loc, pulse::MoveLineType::get(ctx_.get()),
            builder_->getI64IntegerAttr(p[0]));
        bind(p[1], line.getResult());
        module->setAttr("pulse.moves", builder_->getUnitAttr());
        tookMoveLine = true;
        break;
      }

      case kOpMove: {
        // [line, result line, cycles, n, n qudits, n from-sites, n to-sites]
        if (plen < 4 || p[3] < 1 || plen != 4 + 3 * p[3] || p[2] < 1)
          throw std::invalid_argument("packed: malformed move payload");
        int64_t n = p[3];
        mlir::Value line = look(p[0]);
        if (!mlir::isa<pulse::MoveLineType>(line.getType()))
          throw std::invalid_argument("packed: a move on a line that is not a "
                                      "move line");
        llvm::SmallVector<mlir::Value> qudits;
        for (int64_t j = 0; j < n; ++j)
          qudits.push_back(getQubit(p[4 + j]));
        auto cycles =
            mlir::arith::ConstantIntOp::create(*builder_, loc, p[2], 64);
        auto duration = pulse::DurationFromIntOp::create(*builder_, loc, durTy,
                                                         cycles.getResult());
        auto move = pulse::MoveOp::create(
            *builder_, loc, line.getType(), line, duration.getResult(), qudits,
            builder_->getDenseI64ArrayAttr(llvm::ArrayRef(p + 4 + n, n)),
            builder_->getDenseI64ArrayAttr(llvm::ArrayRef(p + 4 + 2 * n, n)),
            /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], move.getUpdatedLine());
        lengthen(p[2], cur);
        break;
      }

      case kOpAllocTone: {
        if (plen != 5)
          requirePayload(3);
        double freq = i2f(p[1]);
        double phase = i2f(p[2]);
        auto fc = mlir::arith::ConstantFloatOp::create(
            *builder_, loc, builder_->getF64Type(), llvm::APFloat(freq));
        auto pc = mlir::arith::ConstantFloatOp::create(
            *builder_, loc, builder_->getF64Type(), llvm::APFloat(phase));
        auto t = pulse::ToneOp::create(*builder_, loc, toneTy, fc.getResult(),
                                       pc.getResult());
        if (plen == 5)
          markTransitionTone(module, t, p[3], p[4]);
        bind(p[0], t.getResult());
        break;
      }

      case kOpWfGaussian: {
        requirePayload(4);
        mlir::Value duration = getI64Arg(1);
        mlir::Value amplitude = finite(2, "gaussian amplitude");
        mlir::Value sigma = positive(3, "gaussian sigma");
        auto op = pulse::GaussianPulseOp::create(*builder_, loc, wfTy, duration,
                                                 amplitude, sigma);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfSquare: {
        requirePayload(4);
        mlir::Value duration = getI64Arg(1);
        mlir::Value ampReal = finite(2, "square amplitude");
        mlir::Value ampImag = finite(3, "square amplitude's imaginary part");
        auto op = pulse::SquarePulseOp::create(*builder_, loc, wfTy, duration,
                                               ampReal, ampImag);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfDrag: {
        requirePayload(5);
        mlir::Value duration = getI64Arg(1);
        mlir::Value amplitude = finite(2, "drag amplitude");
        mlir::Value sigma = positive(3, "drag sigma");
        mlir::Value beta = finite(4, "drag beta");
        auto op = pulse::DRAGPulseOp::create(*builder_, loc, wfTy, duration,
                                             amplitude, sigma, beta);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfCosine: {
        requirePayload(3);
        mlir::Value duration = getI64Arg(1);
        mlir::Value amplitude = finite(2, "cosine amplitude");
        auto op = pulse::CosinePulseOp::create(*builder_, loc, wfTy, duration,
                                               amplitude);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfTanhRamp: {
        requirePayload(4);
        mlir::Value duration = getI64Arg(1);
        mlir::Value amplitude = finite(2, "tanh_ramp amplitude");
        mlir::Value sigma = positive(3, "tanh_ramp sigma");
        auto op = pulse::TanhRampOp::create(*builder_, loc, wfTy, duration,
                                            amplitude, sigma);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfGaussSquare: {
        requirePayload(5);
        mlir::Value duration = getI64Arg(1);
        mlir::Value amplitude = finite(2, "gaussian_square amplitude");
        mlir::Value sigma = positive(3, "gaussian_square sigma");
        mlir::Value risefall = getI64Arg(4);
        auto op = pulse::GaussianSquarePulseOp::create(
            *builder_, loc, wfTy, duration, amplitude, sigma, risefall);
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfCustom: {
        if (plen < 4)
          throw std::invalid_argument(
              "packed: custom waveform record is too short");
        int64_t byteCount = p[2];
        if (byteCount <= 0)
          throw std::invalid_argument(
              "packed: custom waveform callback name is empty");
        size_t wordCount = (static_cast<size_t>(byteCount) + 7) / 8;
        if (3 + wordCount != static_cast<size_t>(plen))
          throw std::invalid_argument(
              "packed: custom waveform callback payload is malformed");
        std::string callbackName(reinterpret_cast<const char *>(p + 3),
                                 static_cast<size_t>(byteCount));
        auto callee = mlir::FlatSymbolRefAttr::get(ctx_.get(), callbackName);
        auto op =
            pulse::CustomOp::create(*builder_, loc, wfTy, callee, getI64Arg(1));
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfCustomSamples: {
        // (result, count, samples...[, n, d]): n samples every d cycles.
        if (plen < 2 || p[1] < 0 || (p[1] + 2 != plen && p[1] + 4 != plen))
          throw std::invalid_argument(
              "packed: custom sample payload is malformed");
        llvm::SmallVector<double> samples;
        samples.reserve(static_cast<size_t>(p[1]));
        for (int64_t i = 0; i < p[1]; ++i) {
          samples.push_back(i2f(p[2 + i]));
          if (!std::isfinite(samples.back())) [[unlikely]]
            rejectSample(i, samples.back(), cur);
        }
        mlir::DenseI64ArrayAttr rate;
        if (p[1] + 4 == plen)
          rate = builder_->getDenseI64ArrayAttr({p[2 + p[1]], p[3 + p[1]]});
        auto op = pulse::CustomSamplesOp::create(
            *builder_, loc, wfTy,
            builder_->getF64ArrayAttr(llvm::ArrayRef<double>(samples)), rate);
        bind(p[0], op.getResult());
        break;
      }

      case kOpParam: {
        requirePayload(2);
        // Parameter reference: p[0] = vid, p[1] = param_index
        // The value comes from the func.func block argument
        int64_t paramIdx = p[1];
        if (paramIdx < 0 || paramIdx >= static_cast<int64_t>(firstSlot))
          throw std::invalid_argument("packed: parameter index out of range: " +
                                      std::to_string(paramIdx));
        bind(p[0], entryBlock->getArgument(paramIdx));
        break;
      }

      case kOpSelect: {
#if PULSE_BINDINGS_COUPLED
        if (coupling)
          refuseBesideCouplingLine(
              "a value a measurement selects while the program runs");
#endif
        // [result id, condition (a measurement or i1), then id, else id]
        requirePayload(4);
        mlir::Value condition = look(p[1]);
        if (mlir::isa<pulse::MeasurementType>(condition.getType()))
          condition = pulse::IsSetOp::create(*builder_, loc,
                                             builder_->getI1Type(), condition);
        else if (!condition.getType().isInteger(1))
          throw std::invalid_argument(
              "packed: a select's condition must be a measurement or i1");
        mlir::Value then = look(p[2]), other = look(p[3]);
        if (then.getType() != other.getType())
          throw std::invalid_argument(
              "packed: a select's values must have one type");
        bind(p[0], mlir::arith::SelectOp::create(*builder_, loc, condition,
                                                 then, other));
        runTime = true;
        branched = true;
        break;
      }

      case kOpNumConst: {
        requirePayload(3);
        if (p[1] == 0) {
          bind(p[0],
               mlir::arith::ConstantIntOp::create(*builder_, loc, p[2], 64));
        } else if (p[1] == 1) {
          bind(p[0], mlir::arith::ConstantFloatOp::create(
                         *builder_, loc, f64Ty, llvm::APFloat(i2f(p[2]))));
        } else {
          throw std::invalid_argument("packed: invalid numeric constant type");
        }
        break;
      }

      case kOpNumBinary: {
        requirePayload(5);
        auto lhs = look(p[3]);
        auto rhs = look(p[4]);
        mlir::Value result;
        if (p[1] == 0) {
          switch (p[2]) {
          case 0:
            result = mlir::arith::AddIOp::create(*builder_, loc, lhs, rhs);
            break;
          case 1:
            result = mlir::arith::SubIOp::create(*builder_, loc, lhs, rhs);
            break;
          case 2:
            result = mlir::arith::MulIOp::create(*builder_, loc, lhs, rhs);
            break;
          case 3:
            result = mlir::arith::DivSIOp::create(*builder_, loc, lhs, rhs);
            break;
          case 4:
            result =
                mlir::arith::FloorDivSIOp::create(*builder_, loc, lhs, rhs);
            break;
          case 5:
            result = mlir::arith::RemSIOp::create(*builder_, loc, lhs, rhs);
            break;
          default:
            throw std::invalid_argument("packed: invalid integer binary op");
          }
        } else if (p[1] == 1) {
          switch (p[2]) {
          case 0:
            result = mlir::arith::AddFOp::create(*builder_, loc, lhs, rhs);
            break;
          case 1:
            result = mlir::arith::SubFOp::create(*builder_, loc, lhs, rhs);
            break;
          case 2:
            result = mlir::arith::MulFOp::create(*builder_, loc, lhs, rhs);
            break;
          case 3:
            result = mlir::arith::DivFOp::create(*builder_, loc, lhs, rhs);
            break;
          default:
            throw std::invalid_argument("packed: invalid float binary op");
          }
        } else {
          throw std::invalid_argument("packed: invalid binary numeric type");
        }
        bind(p[0], result);
        break;
      }

      case kOpNumNeg: {
        requirePayload(3);
        auto operand = look(p[2]);
        if (p[1] == 0) {
          auto zero = mlir::arith::ConstantIntOp::create(*builder_, loc, 0, 64);
          bind(p[0],
               mlir::arith::SubIOp::create(*builder_, loc, zero, operand));
        } else if (p[1] == 1) {
          bind(p[0], mlir::arith::NegFOp::create(*builder_, loc, operand));
        } else {
          throw std::invalid_argument("packed: invalid negation type");
        }
        break;
      }

      case kOpNumCast: {
        requirePayload(4);
        auto operand = look(p[3]);
        if (p[1] == 0 && p[2] == 1)
          bind(p[0],
               mlir::arith::SIToFPOp::create(*builder_, loc, f64Ty, operand));
        else if (p[1] == 1 && p[2] == 0)
          bind(p[0],
               mlir::arith::FPToSIOp::create(*builder_, loc, i64Ty, operand));
        else
          throw std::invalid_argument("packed: invalid numeric cast");
        break;
      }

      case kOpWfAdd:
      case kOpWfSub:
      case kOpWfMul: {
        requirePayload(3);
        mlir::Value result;
        if (opcode == kOpWfAdd)
          result = pulse::PulseAddOp::create(*builder_, loc, wfTy, look(p[1]),
                                             look(p[2]));
        else if (opcode == kOpWfSub)
          result = pulse::PulseSubOp::create(*builder_, loc, wfTy, look(p[1]),
                                             look(p[2]));
        else
          result = pulse::PulseMulOp::create(*builder_, loc, wfTy, look(p[1]),
                                             look(p[2]));
        bind(p[0], result);
        break;
      }

      case kOpWfScale: {
        requirePayload(3);
        auto op = pulse::PulseScaleOp::create(*builder_, loc, wfTy, look(p[1]),
                                              look(p[2]));
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfNeg: {
        requirePayload(2);
        auto op = pulse::PulseNegOp::create(*builder_, loc, wfTy, look(p[1]));
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfDerivative: {
        // [result, waveform]: an op a context registers beside the ops of
        // coupling lines (pulse::registerCouplingLines), so a program that
        // takes one, in a context that does not, is decoded again from its
        // start by the file's second compilation, in one that does; so are
        // probes and acquisitions.
#if !PULSE_BINDINGS_COUPLED
        if (!pulse::holdsCouplingLines(*ctx_)) [[unlikely]]
          return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                               param_names, param_types, name, slot_count,
                               readout_freqs);
#endif
        requirePayload(2);
        auto op =
            pulse::PulseDerivativeOp::create(*builder_, loc, wfTy, look(p[1]));
        refuseUnfit(op, "derivative");
        bind(p[0], op.getResult());
        break;
      }

      case kOpWfScaleComplex: {
        // [result, waveform, real part, imaginary part]: a complex factor,
        // which a context loads the complex dialect for beside coupling
        // lines (pulse::registerCouplingLines).
#if !PULSE_BINDINGS_COUPLED
        if (!pulse::holdsCouplingLines(*ctx_)) [[unlikely]]
          return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                               param_names, param_types, name, slot_count,
                               readout_freqs);
#endif
        requirePayload(4);
        auto factor = mlir::complex::CreateOp::create(
            *builder_, loc, mlir::ComplexType::get(f64Ty), look(p[2]),
            look(p[3]));
        auto op = pulse::PulseScaleOp::create(*builder_, loc, wfTy, look(p[1]),
                                              factor.getResult());
        bind(p[0], op.getResult());
        break;
      }

      case kOpDrive: {
        requirePayload(7);
        auto driveOp = pulse::DriveOp::create(
            *builder_, loc, driveTy, toneTy, look(p[0]), look(p[1]), look(p[2]),
            p[5] != -1 ? std::optional<int64_t>(p[5]) : std::nullopt,
            p[6] != -1 ? std::optional<int64_t>(p[6]) : std::nullopt,
            /*period_cycles=*/{});
        bind(p[3], driveOp.getUpdatedLine());
        bind(p[4], driveOp.getUpdatedTone());
        lengthen(waveformCycles(driveOp.getPulse()), cur);
        break;
      }

      case kOpReadout: {
        requirePayload(6);
        auto roOp = pulse::ReadoutOp::create(
            *builder_, loc, readoutTy, toneTy, measTy, look(p[0]), look(p[1]),
            look(p[2]), pulse::ReadoutMode::IQ, /*start_cycles=*/{},
            /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[3], roOp.getUpdatedLine());
        bind(p[4], roOp.getUpdatedTone());
        bind(p[5], roOp.getResult());
        lengthen(waveformCycles(roOp.getPulse()), cur);
        kernelReadouts.push_back(roOp);
        copyable =
            copyable || branched ||
            llvm::any_of(regions, [](const Region &r) { return r.isLoop; });
        break;
      }

      case kOpProbe: {
        // [line, waveform, tone, result line, result tone, probe]
#if !PULSE_BINDINGS_COUPLED
        if (!pulse::holdsCouplingLines(*ctx_)) [[unlikely]]
          return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                               param_names, param_types, name, slot_count,
                               readout_freqs);
#endif
        requirePayload(6);
        auto probe = pulse::ProbeOp::create(
            *builder_, loc, readoutTy, toneTy,
            pulse::ProbeType::get(ctx_.get()), look(p[0]), look(p[1]),
            look(p[2]), /*start_cycles=*/{}, /*duration_cycles=*/{},
            /*period_cycles=*/{});
        bind(p[3], probe.getUpdatedLine());
        bind(p[4], probe.getUpdatedTone());
        bind(p[5], probe.getProbe());
        lengthen(waveformCycles(probe.getPulse()), cur);
        break;
      }

      case kOpAcquire: {
        // [result, probe, weights, offset, n, n x (a, b, c)]
#if !PULSE_BINDINGS_COUPLED
        if (!pulse::holdsCouplingLines(*ctx_)) [[unlikely]]
          return decodeCoupled(stream, clock_ghz, qudit_count, qubit_freqs,
                               param_names, param_types, name, slot_count,
                               readout_freqs);
#endif
        if (plen < 5 || p[4] < 2 || plen != 5 + 3 * p[4])
          throw std::invalid_argument("packed: malformed acquire payload");
        llvm::SmallVector<mlir::Value> levels;
        for (int64_t j = 0; j < 3 * p[4]; ++j)
          levels.push_back(look(p[5 + j]));
        auto acquire = pulse::AcquireOp::create(
            *builder_, loc, measTy, look(p[1]), look(p[3]), look(p[2]), levels);
        refuseUnfit(acquire, "acquire");
        bind(p[0], acquire.getResult());
        kernelReadouts.push_back(acquire);
        copyable =
            copyable || branched ||
            llvm::any_of(regions, [](const Region &r) { return r.isLoop; });
        break;
      }

      case kOpSync: {
        if (plen < 1 || p[0] < 0 || 1 + 3 * p[0] != plen)
          throw std::invalid_argument("packed: malformed sync payload");
        int64_t n = p[0];
        llvm::SmallVector<mlir::Value> inVals;
        llvm::SmallVector<mlir::Type> outTypes;
        for (int64_t j = 0; j < n; ++j) {
          inVals.push_back(look(p[1 + 3 * j]));
          int64_t vtype = p[3 + 3 * j];
#if PULSE_BINDINGS_COUPLED
          outTypes.push_back(
              vtype == 1 ? mlir::Type(readoutTy)
              : vtype == 2
                  ? mlir::Type(pulse::CouplingLineType::get(ctx_.get()))
                  : mlir::Type(driveTy));
#else
          outTypes.push_back(vtype == 1 ? mlir::Type(readoutTy)
                                        : mlir::Type(driveTy));
#endif
        }
        // A move line is written as a drive line: its value says it is not.
        // Only a program that took one has one.
        if (tookMoveLine) [[unlikely]]
          for (int64_t j = 0; j < n; ++j)
            if (mlir::isa<pulse::MoveLineType>(inVals[j].getType()))
              outTypes[j] = inVals[j].getType();
        if (n == 2) {
          if (inVals[0] == inVals[1]) [[unlikely]]
            rejectRepeatedLine(1, 2, cur);
        } else if (n > 2) {
          llvm::SmallDenseMap<mlir::Value, int64_t, 16> places;
          for (int64_t j = 0; j < n; ++j) {
            auto [seen, added] = places.try_emplace(inVals[j], j);
            if (!added) [[unlikely]]
              rejectRepeatedLine(seen->second + 1, j + 1, cur);
          }
        }
        auto syncOp = pulse::SyncOp::create(*builder_, loc, outTypes, inVals);
        for (int64_t j = 0; j < n; ++j)
          bind(p[2 + 3 * j], syncOp.getResult(j));
        break;
      }

      case kOpExpectation: {
        // [n, (in, out, line type) per line, number, name bytes, name words,
        // and, where a qudit it names has no line yet: k, the k qudits it
        // names in order]
        if (plen < 3 || p[0] < 0 || 3 + 3 * p[0] > plen)
          throw std::invalid_argument("packed: malformed expectation");
        int64_t n = p[0];
        int64_t number = p[1 + 3 * n], bytes = p[2 + 3 * n];
        int64_t named = 3 + 3 * n + (bytes + 7) / 8;
        if (number < 0 || bytes < 0 || plen < named ||
            (plen > named && plen != named + 1 + p[named]) ||
            (n == 0 && plen == named))
          throw std::invalid_argument("packed: malformed expectation");
        // Only a context of a program that takes expectations has the
        // simulation dialect: the program is built again from its first
        // record in one (SimulationContextPool).
        if (!ctx_->getLoadedDialect<simulation::SimulationDialect>()) {
          takeSimulationContext(static_cast<int64_t>(len));
          goto decode;
        }
        llvm::SmallVector<mlir::Value> lines;
        llvm::SmallVector<mlir::Type> types;
        for (int64_t j = 0; j < n; ++j) {
          lines.push_back(look(p[1 + 3 * j]));
          types.push_back(p[3 + 3 * j] == 1 ? mlir::Type(readoutTy)
                                            : mlir::Type(driveTy));
        }
        auto expectation = simulation::ExpectationOp::create(
            *builder_, loc, types, lines, static_cast<uint64_t>(number),
            llvm::StringRef(reinterpret_cast<const char *>(p + 3 + 3 * n),
                            static_cast<size_t>(bytes)),
            /*start_cycles=*/{}, /*duration_cycles=*/{},
            /*period_cycles=*/{});
        if (plen > named)
          expectation->setAttr(
              simulation::kQudits,
              builder_->getDenseI64ArrayAttr(
                  llvm::ArrayRef<int64_t>(p + named + 1, p[named])));
        for (int64_t j = 0; j < n; ++j)
          bind(p[2 + 3 * j], expectation.getResult(j));
        tookExpectation = true;
        break;
      }

      case kOpWait: {
        requirePayload(3);
        mlir::Value lineVal = look(p[0]);
        mlir::Value durCycles;
        if (pmask & (1 << 2))
          durCycles = look(p[2]);
        else
          durCycles =
              mlir::arith::ConstantIntOp::create(*builder_, loc, p[2], 64)
                  .getResult();
        auto durOp =
            pulse::DurationFromIntOp::create(*builder_, loc, durTy, durCycles);
        auto waitOp = pulse::WaitOp::create(
            *builder_, loc, lineVal.getType(), lineVal, durOp.getResult(),
            /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], waitOp.getResult());
        lengthen((pmask & (1 << 2))
                     ? pulse::constantIndex(durCycles).value_or(0)
                     : p[2],
                 cur);
        break;
      }

      case kOpVariableWait: {
        // [line, result line, cycles id, lowest, highest (-1: none),
        //  0 for a length from floats; for one that is an answer of a
        //  classical call 1, or 2 + the index of its kernel line in the
        //  table the trace keeps]
        // What follows a wait whose length is an answer moves with its
        // length. Such waits are numbered in the order the kernel writes
        // them, kept on the op as pulse.break_site: what is said of one
        // later finds its kernel line by that number.
        requirePayload(6);
        auto dur =
            pulse::DurationFromIntOp::create(*builder_, loc, durTy, look(p[2]));
        mlir::Value line = look(p[0]);
        auto waitOp = pulse::WaitOp::create(
            *builder_, loc, line.getType(), line, dur.getResult(),
            /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
        // Its marks, as one dictionary in the order of their names: each
        // set alone would build the op's dictionary again, and a list in
        // another order would be sorted first.
        llvm::SmallVector<mlir::NamedAttribute, 6> marks;
        if (p[5]) {
          marks.push_back(builder_->getNamedAttr("classical.variable",
                                                 builder_->getUnitAttr()));
          // The kernel line it was traced at, as its index in the table
          // the trace kept (the record's last word less 2), when it has one.
          if (p[5] > 1)
            marks.push_back(builder_->getNamedAttr(
                "pulse.break_line", builder_->getI64IntegerAttr(p[5] - 2)));
          marks.push_back(builder_->getNamedAttr(
              "pulse.break_site", builder_->getI64IntegerAttr(answerWaits++)));
        }
        if (p[4] >= 0)
          marks.push_back(builder_->getNamedAttr(
              "pulse.max_cycles", builder_->getI64IntegerAttr(p[4])));
        marks.push_back(builder_->getNamedAttr(
            "pulse.min_cycles", builder_->getI64IntegerAttr(p[3])));
        marks.push_back(builder_->getNamedAttr("pulse.variable_wait",
                                               builder_->getUnitAttr()));
        waitOp->setDiscardableAttrs(
            mlir::DictionaryAttr::getWithSorted(builder_->getContext(), marks));
        bind(p[1], waitOp.getResult());
        // A length from floats is checked again with each call's values; one
        // that waits for an answer is clamped to its highest length.
        if (p[5]) {
          lengthen(p[4] >= 0 ? p[4] : p[3], cur);
        } else {
          uint64_t repeats = 1;
          for (const Region &region : regions)
            if (region.isLoop)
              repeats = checkedMul(repeats, trips(region))
                            .value_or(std::numeric_limits<int64_t>::max());
          if (excess.empty())
            excess.push_back(0);
          for (Region &region : regions) {
            if (region.excessAt || isBlock(region))
              continue;
            region.excessAt = excess.size();
            if (region.isLoop) {
              excess.insert(excess.end(),
                            {1, static_cast<int64_t>(std::min<uint64_t>(
                                    trips(region),
                                    std::numeric_limits<int64_t>::max()))});
            } else {
              excess.insert(excess.end(), {2, 0, 0});
              if (region.elseBody)
                excess.push_back(4);
            }
          }
          waitInIf |= openIfs > 0;
          excess.insert(excess.end(),
                        {0, static_cast<int64_t>(waitRepeats.size())});
          waitRepeats.push_back(static_cast<int64_t>(std::min<uint64_t>(
              repeats, std::numeric_limits<int64_t>::max())));
          lengthen(p[3], cur);
        }
        break;
      }

      case kOpShiftPhase: {
        requirePayload(3);
        mlir::Value phaseVal = finite(2, "shift_phase phase");
        auto spOp = pulse::ShiftPhaseOp::create(
            *builder_, loc, toneTy, look(p[0]), phaseVal, /*start_cycles=*/{},
            /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], spOp.getResult());
        runTime |= openIfs > 0;
        break;
      }

      case kOpSetPhase: {
        requirePayload(3);
        mlir::Value phaseVal = finite(2, "set_phase phase");
        auto spOp = pulse::SetPhaseOp::create(
            *builder_, loc, toneTy, look(p[0]), phaseVal, /*start_cycles=*/{},
            /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], spOp.getResult());
        runTime |= openIfs > 0;
        break;
      }

      case kOpShiftFreq: {
        requirePayload(3);
        mlir::Value fVal = finite(2, "shift_frequency frequency");
        auto sfOp = pulse::ShiftFrequencyOp::create(
            *builder_, loc, toneTy, look(p[0]), fVal, /*start_cycles=*/{},
            /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], sfOp.getResult());
        runTime |= openIfs > 0;
        break;
      }

      case kOpSetFreq: {
        requirePayload(3);
        mlir::Value fVal = finite(2, "set_frequency frequency");
        auto sfOp = pulse::SetFrequencyOp::create(
            *builder_, loc, toneTy, look(p[0]), fVal, /*start_cycles=*/{},
            /*duration_cycles=*/{}, /*period_cycles=*/{});
        bind(p[1], sfOp.getResult());
        runTime |= openIfs > 0;
        break;
      }

      case kOpClassicalDeclare: {
#if PULSE_BINDINGS_COUPLED
        if (coupling)
          refuseBesideCouplingLine("a classical call");
#endif
        // [index, id, link, flags, min, nominal, max, timeout, deadline,
        //  name length, args length, results length, text words...,
        //  reaction (with flag 64)]
        if (plen < 12)
          throw std::invalid_argument("packed: malformed classical function");
        int64_t lengths = p[9] + p[10] + p[11];
        int64_t textWords = (lengths + 7) / 8;
        bool reaction = p[3] & 64;
        if (p[0] != static_cast<int64_t>(callables.size()) || p[9] <= 0 ||
            p[10] < 0 || p[11] < 0 || plen != 12 + textWords + reaction)
          throw std::invalid_argument("packed: malformed classical function");
        std::string text(reinterpret_cast<const char *>(p + 12),
                         static_cast<size_t>(lengths));
        std::string symbol = text.substr(0, static_cast<size_t>(p[9]));
        auto split = [&](llvm::StringRef list) {
          llvm::SmallVector<llvm::StringRef> items;
          if (!list.empty())
            list.split(items, ',');
          return builder_->getStrArrayAttr(items);
        };
        llvm::StringRef args = llvm::StringRef(text).substr(
            static_cast<size_t>(p[9]), static_cast<size_t>(p[10]));
        llvm::StringRef results = llvm::StringRef(text).substr(
            static_cast<size_t>(p[9] + p[10]), static_cast<size_t>(p[11]));
        int64_t flags = p[3];
        static const char *modes[] = {"bounded", "timeout", "blocking"};
        if ((flags & 3) > 2)
          throw std::invalid_argument("packed: unknown latency mode");
        mlir::OpBuilder::InsertionGuard guard(*builder_);
        builder_->setInsertionPoint(funcOp);
        auto callable = classical::CallableOp::create(
            *builder_, loc, builder_->getStringAttr(symbol),
            builder_->getI64IntegerAttr(p[1]),
            builder_->getI64IntegerAttr(p[2]), split(args), split(results),
            builder_->getF64FloatAttr(i2f(p[4])),
            builder_->getF64FloatAttr(i2f(p[5])),
            builder_->getF64FloatAttr(i2f(p[6])),
            builder_->getStringAttr(modes[flags & 3]),
            builder_->getStringAttr(flags & 4 ? "lazy" : "eager"),
            flags & 16 ? builder_->getF64FloatAttr(i2f(p[7]))
                       : mlir::FloatAttr(),
            flags & 32 ? builder_->getF64FloatAttr(i2f(p[8]))
                       : mlir::FloatAttr(),
            flags & 8 ? builder_->getUnitAttr() : mlir::UnitAttr(),
            reaction ? builder_->getF64FloatAttr(i2f(p[12 + textWords]))
                     : mlir::FloatAttr());
        callables.push_back(callable);
        break;
      }
      case kOpClassicalSubmit: {
        // [function index, future id, n, argument ids...]
        if (plen < 3 || p[2] < 0 || plen != 3 + p[2])
          throw std::invalid_argument("packed: malformed classical submit");
        auto callable = callableAt(p[0]);
        llvm::SmallVector<mlir::Value> args;
        for (int64_t i = 0; i < p[2]; ++i)
          args.push_back(look(p[3 + i]));
        int64_t device = callable.getDevice();
        auto submit = classical::SubmitOp::create(
            *builder_, loc, classical::LinkType::get(ctx_.get()),
            classical::FutureType::get(ctx_.get()), linkOf(device),
            mlir::FlatSymbolRefAttr::get(callable.getSymNameAttr()), args,
            /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
        links[device] = submit.getUpdatedLink();
        bind(p[1], submit.getFuture());
        runTime = true;
        break;
      }
      case kOpClassicalWait: {
        // [function index, future id, has timeout, timeout, n, result ids...]
        if (plen < 5 || p[4] < 0 || plen != 5 + p[4])
          throw std::invalid_argument("packed: malformed classical wait");
        auto callable = callableAt(p[0]);
        llvm::SmallVector<mlir::Type> types =
            classical::answerTypes(callable, p[2] != 0);
        if (static_cast<int64_t>(types.size()) != p[4])
          throw std::invalid_argument("packed: classical wait expects " +
                                      std::to_string(types.size()) +
                                      " results");
        auto wait = classical::WaitOp::create(
            *builder_, loc, types, look(p[1]),
            mlir::FlatSymbolRefAttr::get(callable.getSymNameAttr()),
            p[2] ? builder_->getF64FloatAttr(i2f(p[3])) : mlir::FloatAttr(),
            /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
        for (int64_t i = 0; i < p[4]; ++i)
          bind(p[5 + i], wait.getValues()[i]);
        break;
      }
      case kOpClassicalCompare: {
        // [result id, predicate (eq ne lt le gt ge, and or of two i1),
        //  type (0 i64, 1 f64), lhs, rhs]
        requirePayload(5);
        if (p[1] < 0 || p[1] > 7 || p[2] < 0 || p[2] > 1 ||
            (p[1] > 5 && p[2] != 0))
          throw std::invalid_argument("packed: malformed classical compare");
        mlir::Value lhs = look(p[3]), rhs = look(p[4]);
        mlir::Value result;
        if (p[1] > 5) {
          if (!lhs.getType().isInteger(1) || !rhs.getType().isInteger(1))
            throw std::invalid_argument(
                "packed: and/or of values that are not i1");
          if (p[1] == 6)
            result = mlir::arith::AndIOp::create(*builder_, loc, lhs, rhs);
          else
            result = mlir::arith::OrIOp::create(*builder_, loc, lhs, rhs);
        } else if (p[2] == 1) {
          static const mlir::arith::CmpFPredicate fp[] = {
              mlir::arith::CmpFPredicate::OEQ, mlir::arith::CmpFPredicate::UNE,
              mlir::arith::CmpFPredicate::OLT, mlir::arith::CmpFPredicate::OLE,
              mlir::arith::CmpFPredicate::OGT, mlir::arith::CmpFPredicate::OGE};
          result =
              mlir::arith::CmpFOp::create(*builder_, loc, fp[p[1]], lhs, rhs);
        } else {
          static const mlir::arith::CmpIPredicate ip[] = {
              mlir::arith::CmpIPredicate::eq,  mlir::arith::CmpIPredicate::ne,
              mlir::arith::CmpIPredicate::slt, mlir::arith::CmpIPredicate::sle,
              mlir::arith::CmpIPredicate::sgt, mlir::arith::CmpIPredicate::sge};
          result =
              mlir::arith::CmpIOp::create(*builder_, loc, ip[p[1]], lhs, rhs);
        }
        bind(p[0], result);
        break;
      }

      case kOpMaxCycles: {
        // [the controller's longest program, in cycles]
        requirePayload(1);
        if (p[0] < 1)
          throw std::invalid_argument(
              "packed: longest program must be positive");
        controllerLimit = p[0] < mostCycles;
        mostCycles = std::min(mostCycles, p[0]);
        break;
      }

      case kOpSite: {
        // [site number, kind: 0 drive, 1 readout, 2 wait, 3 sync, 4 frame
        // change] of the op just built, written by idle replacement's trace
        // only: the op's location is pulse.site:<number>, and an op written
        // into an idle window (a negative number) is marked pulse.written.
        requirePayload(2);
        mlir::Block *block = builder_->getInsertionBlock();
        auto at = builder_->getInsertionPoint();
        if (!block || at == block->begin())
          throw std::invalid_argument("packed: a site record follows no op");
        mlir::Operation *op = &*std::prev(at);
        int64_t kind =
            mlir::isa<pulse::DriveOp>(op)     ? 0
            : mlir::isa<pulse::ReadoutOp>(op) ? 1
            : mlir::isa<pulse::WaitOp>(op)    ? 2
            : mlir::isa<pulse::SyncOp>(op)    ? 3
            : mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                        pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)
                ? 4
                : -1;
        if (kind != p[1])
          throw std::invalid_argument(
              "packed: a site record names another kind of op");
        int64_t site = p[0];
        if (site < INT32_MIN || site > INT32_MAX)
          throw std::invalid_argument("packed: a site is out of range");
        op->setLoc(mlir::FileLineColLoc::get(
            builder_->getContext(), "pulse.site",
            static_cast<unsigned>(site < 0 ? -site - 1 : site),
            site < 0 ? 1 : 0));
        if (site < 0)
          op->setAttr("pulse.written",
                      mlir::UnitAttr::get(builder_->getContext()));
        break;
      }

      case kOpLeavePoint: {
        // [condition, 1 if the loop is left when it does not hold, 1 if the
        // loop runs out its budget instead]: the place in a round where the
        // loop around it is left at run time. The pulse.leave_if is made
        // here, with the flag; the values the loop carries are known when
        // the loop closes (kOpLeaveValues).
        requirePayload(3);
        if (regions.empty() || !regions.back().isLoop)
          throw std::invalid_argument(
              "packed: a loop is left outside the body of a loop");
        mlir::Value flag = look(p[0]);
        if (mlir::isa<pulse::MeasurementType>(flag.getType()))
          flag = pulse::IsSetOp::create(*builder_, loc, builder_->getI1Type(),
                                        flag);
        if (!flag.getType().isInteger(1))
          throw std::invalid_argument(
              "packed: a loop is left on a value that is no condition");
        if (p[1]) {
          mlir::Value holds =
              mlir::arith::ConstantIntOp::create(*builder_, loc, 1, 1);
          flag = mlir::arith::XOrIOp::create(*builder_, loc, flag, holds);
        }
        auto leave = pulse::LeaveIfOp::create(*builder_, loc, mlir::TypeRange(),
                                              flag, mlir::ValueRange());
        leaves.emplace_back(leave.getOperation(), links);
        if (p[2])
          runsOut.insert(leave.getOperation());
        // The module is not parsed, so nothing verifies the op before a
        // pass sees it: the passes that do not take one look for it from
        // here on.
        pulse::detail::leaveIfVerified.store(true, std::memory_order_relaxed);
        break;
      }

      case kOpLeaveValues: {
        // [n, the value each of the loop's n carried values had where the
        // loop is left (-1: none yet), the loop's n results]: follows the
        // end of a loop that holds a kOpLeavePoint. The op takes, for each
        // value the loop carries, what it was there, and gives it back for
        // the rest of the round.
        if (leaves.empty() || plen < 1 || p[0] < 0 || plen != 1 + 2 * p[0])
          throw std::invalid_argument("packed: malformed loop leave");
        auto [placed, linksThere] = std::move(leaves.back());
        leaves.pop_back();
        auto loop =
            mlir::dyn_cast_or_null<mlir::scf::ForOp>(placed->getParentOp());
        if (!loop)
          throw std::invalid_argument(
              "packed: a loop is left in a round that is not its loop's");
        const int64_t n = p[0];
        const unsigned carried = loop.getNumResults();
        // Inside the loop, a value that enters it is the loop's argument.
        auto inside = [&](mlir::Value value) {
          for (auto [init, argument] :
               llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs()))
            if (init == value)
              return mlir::Value(argument);
          return value;
        };
        llvm::SmallVector<mlir::Value> there(carried);
        for (int64_t i = 0; i < n; ++i) {
          auto result = mlir::dyn_cast<mlir::OpResult>(look(p[1 + n + i]));
          if (!result || result.getOwner() != loop.getOperation())
            throw std::invalid_argument(
                "packed: a loop is left with a value it does not carry");
          unsigned at = result.getResultNumber();
          mlir::Value value = p[1 + i] < 0
                                  ? mlir::Value(loop.getRegionIterArgs()[at])
                                  : inside(look(p[1 + i]));
          if (value.getType() != result.getType())
            throw std::invalid_argument(
                "packed: a loop is left with a value of another type than "
                "the loop carries");
          if (!there[at])
            there[at] = value;
        }
        // A link the round sends on is carried too: as it was there.
        for (auto &[device, after] : links) {
          auto result = mlir::dyn_cast<mlir::OpResult>(after);
          if (!result || result.getOwner() != loop.getOperation())
            continue;
          auto was = linksThere.find(device);
          if (was != linksThere.end())
            there[result.getResultNumber()] = inside(was->second);
        }
        for (unsigned at = 0; at < carried; ++at)
          if (!there[at])
            there[at] = loop.getRegionIterArgs()[at];
        mlir::OpBuilder::InsertionGuard guard(*builder_);
        builder_->setInsertionPoint(placed);
        auto leave = pulse::LeaveIfOp::create(*builder_, placed->getLoc(),
                                              loop.getResultTypes(),
                                              placed->getOperand(0), there);
        if (runsOut.erase(placed))
          runOut.push_back(leave.getOperation());
        placed->erase();
        // What follows it in the round goes on with what it gives back.
        mlir::Block *round = loop.getBody();
        for (unsigned at = 0; at < carried; ++at)
          there[at].replaceUsesWithIf(
              leave.getResult(at), [&](mlir::OpOperand &use) {
                mlir::Operation *user = use.getOwner();
                if (user == leave.getOperation())
                  return false;
                while (user && user->getBlock() != round)
                  user = user->getParentOp();
                return user && leave->isBeforeInBlock(user);
              });
        break;
      }

      case kOpStandIn: {
        // [0, the id of a result, a new id]: the new id names what stands
        // for the result. [1, that id, that id or the id of its twin]: it
        // has served, and no record after this one names it. See
        // makeStandIn and serveStandIn.
        requirePayload(3);
        mlir::Value held = look(p[1]);
        if (p[0] == 0)
          bind(p[2], makeStandIn(*builder_, loc, held));
        else if (p[0] == 1)
          serveStandIn(held, p[2] == p[1] ? mlir::Value() : look(p[2]));
        else
          throw std::invalid_argument("packed: malformed stand-in");
        break;
      }

      case kOpLoopPeriod: {
        // The period the loop whose body holds the record states
        // (pulse.round_period); the loop gets it where it closes.
        if (regions.empty() || !regions.back().isLoop)
          throw std::invalid_argument(
              "packed: a loop's period is stated outside the body of a loop");
        noteLoopPeriod(!periodsStated, regions.size(), p, plen);
        periodsStated = true;
        break;
      }

      default:
        throw std::invalid_argument("packed: unknown opcode " +
                                    std::to_string(opcode));
      }

      cur += headerWords + plen;
    }
    if (!regions.empty())
      throw std::invalid_argument("packed: region left open");
    if (!leaves.empty())
      throw std::invalid_argument(
          "packed: a loop is left without the values it carries");
    // Now that no record names a value of theirs: the loops that run out
    // their budget, the innermost first as they closed.
    for (mlir::Operation *leave : runOut)
      pulse::runOutLeaveIf(leave);

    mlir::func::ReturnOp::create(*builder_, loc);
    if (tookExpectation) [[unlikely]]
      dropUntouchedLines(owningModule.get());
    // The kernel's numbers of its readouts, before any pass can copy one:
    // a copy (in both arms of an if, out of a peeled or unrolled loop)
    // reports as the readout the kernel made. Where no pass can copy one, a
    // readout's place among them is its number (pulse::kernelReadoutKey).
    if (copyable) {
      auto name = builder_->getStringAttr(pulse::kReadoutNumberAttr);
      for (auto [number, op] : llvm::enumerate(kernelReadouts))
        op->setAttr(name, builder_->getI64IntegerAttr(number));
    }
    PulseModule result(ctx_, std::move(owningModule));
    result.runTime_ = runTime;
    result.shape_.loops = loops;
#if !PULSE_BINDINGS_COUPLED
    // Built by the decoder of programs without a coupling line: the module
    // does not say it holds one, so its first walk need not ask it.
    result.saysCouplingLines_ = 0;
#endif
    if (!waitRepeats.empty())
      result.length_ = {serialCycles, mostCycles, controllerLimit ? 1 : 0,
                        std::move(waitRepeats),
                        waitInIf ? std::move(excess) : std::vector<int64_t>{}};
    return result;
  }

  /// A module PulseModule::serialize() wrote, read into this builder's
  /// context; counted against its budget as bytes / 8 packed words.
  PulseModule load(const std::string &module, const std::string &source,
                   bool runTime, const std::vector<std::string> &rewrites) {
    std::lock_guard<std::mutex> guard(lock_);
    const auto words =
        static_cast<int64_t>((module.size() + source.size()) / 8);
    SharedContextPool::charge(ctx_.get(), words);
    // A module that holds a coupling line is read into a context that
    // registers their ops: its bytecode says so (serialize()).
    std::shared_ptr<mlir::MLIRContext> context = ctx_;
    if (cudaq_pulse::writtenWithCouplingLines(module)) [[unlikely]]
      context = SharedContextPool::acquireCoupled();
    try {
      return read(context, module, source, runTime, rewrites);
    } catch (const cudaq_pulse::NeedsSimulationDialect &) {
      // One that holds an expectation, into a context with the simulation
      // dialect (which registers coupling lines too).
      context = SimulationContextPool::acquire(words);
    }
    return read(context, module, source, runTime, rewrites);
  }

  /// The module of load(), read into `context`.
  PulseModule read(const std::shared_ptr<mlir::MLIRContext> &context,
                   const std::string &module, const std::string &source,
                   bool runTime, const std::vector<std::string> &rewrites) {
    PulseModule result(context, parseModule(module, context.get(),
                                            "cannot read a pickled module"));
    // Its readouts may hold result waits, which its schedule reads.
    if ((*result.module_)->hasAttr("pulse.result_waits")) [[unlikely]]
      pulse::noteResultWaits();
    if (!source.empty())
      result.source_ =
          parseModule(source, context.get(), "cannot read a pickled module");
    result.runTime_ = runTime;
    for (const std::string &name : rewrites) {
      const pulse::RewriteStage *stage = pulse::findRewriteStage(name);
      if (!stage)
        throw std::runtime_error("a pickled module names an unknown rewrite: " +
                                 name);
      result.rewrites_.push_back(stage);
    }
    return result;
  }

  /// What load() reads from another compiler's module and the module it
  /// writes from it (ModuleLoader.h), on this builder's context. The
  /// arguments go on as Python gives them: what reads them is built apart
  /// from the code that compiles a kernel.
  static nb::object loaded(PyObject *made) {
    if (!made)
      throw nb::python_error();
    return nb::steal(made);
  }
  /// The context another compiler's module is read into: one that runs its
  /// work on the thread that asks for it (SharedContextPool::acquireForLoad),
  /// which for a module that names a coupling line or a move line registers
  /// their ops (pulse/CouplingLines.h). One that names another op a context
  /// registers only for a program that holds it (a probe, an acquisition, a
  /// derivative, a complex number) is read again in such a context when it
  /// fails to parse (reading, NeedsRegisteredApart): a module that names
  /// none is not searched for them.
  static std::shared_ptr<mlir::MLIRContext> foreignContext(nb::handle module) {
    char *data = nullptr;
    Py_ssize_t size = 0;
    bool coupled = PyBytes_Check(module.ptr()) &&
                   PyBytes_AsStringAndSize(module.ptr(), &data, &size) == 0 &&
                   (llvm::StringRef(data, size).contains("coupling_line") ||
                    llvm::StringRef(data, size).contains("move_line"));
    return SharedContextPool::acquireForLoad(coupled);
  }
  /// `read(context)`, again in a context with the simulation dialect (which
  /// registers coupling lines too) where the module holds an expectation and
  /// `context` does not have the dialect, or in one that registers the ops a
  /// context registers apart where the module names one `context` does not
  /// register.
  template <typename Read>
  static auto reading(std::shared_ptr<mlir::MLIRContext> context, Read read) {
    try {
      return read(context);
    } catch (const cudaq_pulse::NeedsSimulationDialect &) {
      context = SimulationContextPool::acquire(0);
    } catch (const cudaq_pulse::NeedsRegisteredApart &) {
      context = SharedContextPool::acquireForLoad(true);
    }
    try {
      return read(context);
    } catch (const cudaq_pulse::NeedsSimulationDialect &) {
      // A module with a probe, say, that also holds an expectation.
      context = SimulationContextPool::acquire(0);
    }
    return read(context);
  }
  /// The module load() is given, read once (`held`) for load_callables,
  /// load_link_names, load_function and load_function_from: parsed in the
  /// context foreignContext picks and verified, with each call of a
  /// definition of `definitions` that it does not hold resolved in place
  /// (resolveDefinitionsIn; `lines` as it takes them). A rebind of a length
  /// keeps it and loads copies of it (load_function_from).
  PulseModule read_module(nb::handle module,
                          const std::map<std::string, std::string> &definitions,
                          const std::string &entry,
                          const std::vector<std::pair<bool, bool>> &lines) {
    // A call of a definition names a function the module does not hold
    // until it is resolved: the module is verified after that.
    const bool resolve = !definitions.empty();
    auto load = [&](std::shared_ptr<mlir::MLIRContext> context) {
      PulseModule held = reading(std::move(context), [&](const auto &in) {
        return PulseModule(
            in, cudaq_pulse::loader::read(in.get(), module.ptr(), !resolve));
      });
      held.readBytes_ =
          PyBytes_Check(module.ptr()) ? PyBytes_Size(module.ptr()) : 0;
      if (resolve) {
        nb::gil_scoped_release release;
        if (!cudaq_pulse::resolveDefinitionsIn(*held.module_, definitions,
                                               entry, lines))
          cudaq_pulse::loader::verify(*held.module_);
      }
      return held;
    };
    try {
      return load(foreignContext(module));
    } catch (const cudaq_pulse::NeedsRegisteredApart &) {
      // A definition it calls names a probe, say, which the module's
      // context does not register: the module is read again in one that
      // does, and its calls resolved there.
    }
    return load(SharedContextPool::acquireForLoad(true));
  }
  /// A copy of `held`, a module read_module() read, with the calls of each
  /// definition of `changed` running the callee of its new text
  /// (swapDefinitionsIn); `held` is kept.
  PulseModule swap_definitions(
      PulseModule &held, const std::map<std::string, std::string> &changed,
      const std::string &entry, const std::vector<std::pair<bool, bool>> &lines,
      double clock_ghz) {
    heldModule(held);
    nb::gil_scoped_release release;
    mlir::OwningOpRef<mlir::ModuleOp> copy;
    {
      std::lock_guard<std::recursive_mutex> guard(*held.lock_);
      copy = mlir::OwningOpRef<mlir::ModuleOp>(held.module_->clone());
    }
    cudaq_pulse::swapDefinitionsIn(*copy, changed, entry, lines, clock_ghz);
    PulseModule swapped(held.ctx_, std::move(copy));
    swapped.readBytes_ = held.readBytes_;
    return swapped;
  }
  /// The functions the pulse.call ops of `held`, a module read_module()
  /// read, run, each once, in the order the calls come.
  std::vector<std::string> held_calls(PulseModule &held) {
    heldModule(held);
    std::vector<std::string> names;
    llvm::StringSet<> seen;
    std::lock_guard<std::recursive_mutex> guard(*held.lock_);
    held.module_->walk([&](pulse::CallOp call) {
      if (seen.insert(call.getCallee()).second)
        names.push_back(call.getCallee().str());
    });
    return names;
  }
  /// Whether `held`, a module read_module() read, is in the context a load
  /// of `module` would read it into now: one the pool has retired is read
  /// again, so that loads use contexts the pool retires.
  bool held_here(PulseModule &held, nb::handle module) {
    return held.ctx_ == foreignContext(module);
  }
  nb::object load_callables(PulseModule &held) {
    return loaded(cudaq_pulse::loader::callables(*heldModule(held)));
  }
  nb::object load_link_names(PulseModule &held) {
    return loaded(cudaq_pulse::loader::linkNames(*heldModule(held)));
  }
  nb::object load_submissions(nb::handle module) {
    return reading(foreignContext(module), [&](const auto &context) {
      return loaded(
          cudaq_pulse::loader::submissions(context.get(), module.ptr()));
    });
  }
  /// The scheduled function `entry` of `held`, which it takes
  /// (ModuleLoader.h, function).
  PulseModule load_function(PulseModule &held, nb::handle entry,
                            double clock_ghz, int64_t qudits,
                            nb::handle latencies, nb::handle keys,
                            nb::handle devices) {
    heldModule(held);
    return loadFunction(held, std::move(held.module_), entry, clock_ghz, qudits,
                        latencies, keys, devices);
  }
  /// load_function() of a copy of `held`, which it keeps.
  PulseModule load_function_from(PulseModule &held, nb::handle entry,
                                 double clock_ghz, int64_t qudits,
                                 nb::handle latencies, nb::handle keys,
                                 nb::handle devices) {
    heldModule(held);
    mlir::OwningOpRef<mlir::ModuleOp> copy;
    {
      // Without the GIL while it waits for the module's lock, as every
      // other use of the lock does.
      nb::gil_scoped_release release;
      std::lock_guard<std::recursive_mutex> guard(*held.lock_);
      copy = mlir::OwningOpRef<mlir::ModuleOp>(held.module_->clone());
    }
    return loadFunction(held, std::move(copy), entry, clock_ghz, qudits,
                        latencies, keys, devices);
  }

private:
  /// The module of `held`, which read_module() read; refused once
  /// load_function() took it.
  static mlir::OwningOpRef<mlir::ModuleOp> &heldModule(PulseModule &held) {
    if (!held.module_)
      throw std::invalid_argument("load: the module read was loaded already");
    return held.module_;
  }
  static PulseModule loadFunction(PulseModule &held,
                                  mlir::OwningOpRef<mlir::ModuleOp> module,
                                  nb::handle entry, double clock_ghz,
                                  int64_t qudits, nb::handle latencies,
                                  nb::handle keys, nb::handle devices) {
    SharedContextPool::charge(held.ctx_.get(),
                              static_cast<int64_t>(held.readBytes_ / 8));
    PulseModule loaded(held.ctx_,
                       cudaq_pulse::loader::function(
                           std::move(module), entry.ptr(), clock_ghz, qudits,
                           latencies.ptr(), keys.ptr(), devices.ptr()));
    loaded.noteCalls();
    return loaded;
  }

  /// Each expectation of `module` lets go of the lines that nothing but
  /// statements touch (fetched, and used by nothing after them): the program
  /// then holds the lines it would hold without them, which the passes drop
  /// as they drop any line nothing uses. A statement of a qudit that
  /// nothing but statements touches is refused.
  /// Whether the program holds `qudit` (its qref): whether an op other than
  /// a statement takes one of its lines or tones anywhere, before or after
  /// any statement (a drive, a readout, a wait, a sync, a phase change, an
  /// arm of a branch). Every use of each value is followed, through the
  /// statements, which give each line back.
  static bool heldAnywhere(mlir::Value qudit) {
    llvm::SmallVector<mlir::Operation *> fetches;
    for (mlir::Operation *fetch : qudit.getUsers())
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(fetch))
        fetches.push_back(fetch);
#if PULSE_BINDINGS_COUPLED
    // A coupling line counts for each of its qudits. Only this unit sees
    // a program that holds one.
    for (mlir::Operation *fetch : qudit.getUsers())
      if (mlir::isa<pulse::GetCouplingLineOp>(fetch))
        fetches.push_back(fetch);
#endif
    return heldBy(fetches);
  }

  /// heldAnywhere() of the qudit numbered `index` in `module`, which a
  /// statement names without taking a line of it.
  static bool heldAnywhere(mlir::ModuleOp module, int64_t index) {
    llvm::SmallVector<mlir::Operation *> fetches;
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) &&
          pulse::quditOf(op) == index)
        fetches.push_back(op);
#if PULSE_BINDINGS_COUPLED
      else if (mlir::isa<pulse::GetCouplingLineOp>(op) &&
               llvm::any_of(op->getOperands(), [&](mlir::Value qudit) {
                 auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
                 return alloc && alloc.getQuditAttr().getInt() == index;
               }))
        fetches.push_back(op);
#endif
    });
    return heldBy(fetches);
  }

  /// Whether an op other than a statement takes a result of `fetches`, the
  /// line acquisitions of one qudit, through the statements.
  static bool heldBy(llvm::ArrayRef<mlir::Operation *> fetches) {
    llvm::SmallVector<mlir::Value> work;
    for (mlir::Operation *fetch : fetches)
      llvm::append_range(work, fetch->getResults());
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (mlir::OpOperand &use : value.getUses()) {
        auto statement =
            mlir::dyn_cast<simulation::ExpectationOp>(use.getOwner());
        if (!statement)
          return true;
        work.push_back(statement->getResult(use.getOperandNumber()));
      }
    }
    return false;
  }

  [[gnu::cold, gnu::noinline]] static void
  dropUntouchedLines(mlir::ModuleOp module) {
    llvm::SmallVector<simulation::ExpectationOp> found;
    module.walk([&](simulation::ExpectationOp op) { found.push_back(op); });
    // The last first: a line it lets go of may leave an earlier one's
    // result unused.
    for (simulation::ExpectationOp op : llvm::reverse(found)) {
      unsigned count = op->getNumOperands();
      auto untouched = [&](unsigned i) {
        if (!op->getResult(i).use_empty())
          return false;
        // Back through the statements before it to where the line came from.
        mlir::Value line = op->getOperand(i);
        mlir::Operation *from = line.getDefiningOp();
        while (from && mlir::isa<simulation::ExpectationOp>(from)) {
          unsigned at = mlir::cast<mlir::OpResult>(line).getResultNumber();
          line = from->getOperand(at);
          from = line.getDefiningOp();
        }
        return from &&
               mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(from);
      };
      pulse::AllocationTracer trace;
      // The qudit (its qref) whose line operand `i` is.
      auto quditOf = [&](unsigned i) -> mlir::Value {
        mlir::Operation *fetch = trace(op->getOperand(i));
        return fetch && fetch->getNumOperands() ? fetch->getOperand(0)
                                                : mlir::Value();
      };
      // A qudit whose lines only statements take is refused: the program
      // without them does not have it.
      for (unsigned i = 0; i < count; ++i) {
        mlir::Operation *fetch = trace(op->getOperand(i));
        if (!fetch || heldAnywhere(fetch->getOperand(0)))
          continue;
        int64_t index = pulse::quditOf(fetch);
        std::string which =
            index >= 0 ? "qudit " + std::to_string(index) : "a qudit";
        throw Refused("expectation of " + which +
                      ", on which the program does nothing: use one of its "
                      "lines (drive it, read it out, wait on it), or take "
                      "the expectation of a qudit the program uses");
      }
      // So is a qudit it names without a line of it (its lines fetched after
      // it, or none) that nothing but statements takes a line of.
      if (auto names =
              op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
        for (int64_t index : names.asArrayRef()) {
          bool lined = false;
          for (unsigned i = 0; i < count; ++i)
            if (mlir::Operation *fetch = trace(op->getOperand(i)))
              lined |= pulse::quditOf(fetch) == index;
          if (lined || heldAnywhere(module, index))
            continue;
          throw Refused("expectation of qudit " + std::to_string(index) +
                        ", on which the program does nothing: use one of its "
                        "lines (drive it, read it out, wait on it), or take "
                        "the expectation of a qudit the program uses");
        }
      llvm::SmallVector<bool> drop(count, false);
      bool any = false;
      for (unsigned i = 0; i < count; ++i)
        drop[i] = untouched(i);
      // The qudits the statement names, in order, where a qudit may come to
      // take no line of its own (simulation::kQudits).
      llvm::SmallVector<int64_t> named;
      if (auto held =
              op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
        named.assign(held.asArrayRef().begin(), held.asArrayRef().end());
      else
        for (unsigned i = 0; i < count; ++i) {
          mlir::Operation *fetch = trace(op->getOperand(i));
          int64_t index = fetch ? pulse::quditOf(fetch) : -1;
          if (llvm::find(named, index) == named.end())
            named.push_back(index);
        }
      bool keepNames = op->hasAttr(simulation::kQudits);
      // A qudit all of whose lines would go is driven by nothing: the
      // program without the statement does not have it.
      for (unsigned i = 0; i < count; ++i) {
        if (!drop[i])
          continue;
        mlir::Value qudit = quditOf(i);
        bool kept = false;
        for (unsigned j = 0; j < count; ++j)
          kept |= !drop[j] && quditOf(j) && quditOf(j) == qudit;
        if (!kept) {
          mlir::Operation *fetch = trace(op->getOperand(i));
          if (fetch && heldAnywhere(fetch->getOperand(0))) {
            // Driven only through lines fetched after the statement: the
            // statement lets go of the lines it took of the qudit, as the
            // program without it drops them, and names the qudit itself.
            // A qudit not bound yet keeps its lines.
            if (llvm::is_contained(named, int64_t{-1})) {
              for (unsigned j = 0; j < count; ++j)
                if (quditOf(j) == qudit)
                  drop[j] = false;
              continue;
            }
            keepNames = true;
            any = true;
            continue;
          }
          int64_t index = fetch ? pulse::quditOf(fetch) : -1;
          std::string which =
              index >= 0 ? "qudit " + std::to_string(index) : "a qudit";
          throw Refused("expectation of " + which +
                        ", on which the program does nothing: use one of its "
                        "lines (drive it, read it out, wait on it), or take "
                        "the expectation of a qudit the program uses");
        }
        any = true;
      }
      if (!any)
        continue;
      llvm::SmallVector<mlir::Value> lines;
      llvm::SmallVector<mlir::Type> types;
      for (unsigned i = 0; i < count; ++i)
        if (!drop[i]) {
          lines.push_back(op->getOperand(i));
          types.push_back(op->getResult(i).getType());
        }
      mlir::OpBuilder builder(op);
      auto kept = simulation::ExpectationOp::create(
          builder, op.getLoc(), types, lines, op.getNumber(),
          op.getOperatorName(),
          // Read as built: not placed yet.
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      if (keepNames)
        kept->setAttr(simulation::kQudits, builder.getDenseI64ArrayAttr(named));
      for (unsigned i = 0, k = 0; i < count; ++i)
        if (!drop[i])
          op->getResult(i).replaceAllUsesWith(kept->getResult(k++));
      op->erase();
    }
  }

  /// Builds and reads from now on in a context of SimulationContextPool,
  /// charged `words` packed words: the program holds an expectation.
  [[gnu::cold, gnu::noinline]] void takeSimulationContext(int64_t words) {
    ctx_ = SimulationContextPool::acquire(words);
    builder_ = std::make_unique<mlir::OpBuilder>(ctx_.get());
  }

  std::shared_ptr<mlir::MLIRContext> ctx_;
  std::unique_ptr<mlir::OpBuilder> builder_;
  std::mutex lock_;
  // See expectLost.
  std::vector<int64_t> lostLines_;
};

// -----------------------------------------------------------------------
// JITModule: an LLVM-dialect module compiled in-process by ORC
// -----------------------------------------------------------------------
// Shared libraries a JIT module calls into, opened RTLD_LOCAL. MLIR's
// sharedLibPaths opens them through llvm::sys::DynamicLibrary, which uses
// RTLD_GLOBAL and so would add the GPU runtime and its CUDA dependencies to
// the process's global symbol scope.
class RuntimeLibraries {
public:
  explicit RuntimeLibraries(const std::vector<std::string> &paths) {
    for (const auto &path : paths) {
      void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!handle) {
        const char *reason = dlerror();
        close();
        throw std::runtime_error("JIT could not load " + path + ": " +
                                 (reason ? reason : "unknown error"));
      }
      handles_.push_back(handle);
    }
  }
  ~RuntimeLibraries() { close(); }
  RuntimeLibraries(const RuntimeLibraries &) = delete;
  RuntimeLibraries &operator=(const RuntimeLibraries &) = delete;

  void *lookup(const std::string &name) const {
    for (void *handle : handles_)
      if (void *symbol = dlsym(handle, name.c_str()))
        return symbol;
    return nullptr;
  }

private:
  void close() {
    for (void *handle : handles_)
      dlclose(handle);
    handles_.clear();
  }

  std::vector<void *> handles_;
};

class JITModule {
public:
  JITModule(std::unique_ptr<RuntimeLibraries> libraries,
            std::unique_ptr<mlir::ExecutionEngine> engine,
            std::vector<std::string> unresolved)
      : libraries_(std::move(libraries)), engine_(std::move(engine)),
        unresolved_(std::move(unresolved)) {}

  uintptr_t lookup(const std::string &name) {
    auto symbol = engine_->lookup(name);
    if (!symbol) {
      std::string message;
      llvm::raw_string_ostream os(message);
      os << symbol.takeError();
      // The missing symbols themselves go to the session's error reporter;
      // name the external functions no given library defines.
      if (!unresolved_.empty()) {
        os << "; external functions in none of the given libraries:";
        for (const std::string &external : unresolved_)
          os << " " << external;
      }
      throw std::runtime_error("JIT symbol lookup failed for '" + name +
                               "': " + message);
    }
    return reinterpret_cast<uintptr_t>(*symbol);
  }

private:
  // Declared first so the engine, whose code points into them, goes first.
  std::unique_ptr<RuntimeLibraries> libraries_;
  std::unique_ptr<mlir::ExecutionEngine> engine_;
  std::vector<std::string> unresolved_;
};

void addPulseLoweringPasses(mlir::PassManager &pm) {
  pm.addPass(pulse::createPulseToQOpPass());
  pm.addPass(qop::createQOpToCuDensityMatPass());
  pm.addPass(cudm::createCuDensityMatToLLVMPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}

JITModule createJITModule(mlir::ModuleOp module,
                          const std::vector<std::string> &shared_libs) {
  static const bool nativeTargetReady = [] {
    return !llvm::InitializeNativeTarget() &&
           !llvm::InitializeNativeTargetAsmPrinter();
  }();
  if (!nativeTargetReady)
    throw std::runtime_error("LLVM native target initialization failed");

  auto libraries = std::make_unique<RuntimeLibraries>(shared_libs);
  std::vector<std::pair<std::string, void *>> resolved;
  std::vector<std::string> unresolved;
  module.walk([&](mlir::LLVM::LLVMFuncOp function) {
    if (!function.isExternal())
      return;
    std::string name = function.getName().str();
    if (void *address = libraries->lookup(name))
      resolved.emplace_back(std::move(name), address);
    else
      unresolved.push_back(std::move(name));
  });

  // ExecutionEngineOptions::transformer is a function_ref: the
  // std::function it refers to must outlive ExecutionEngine::create.
  auto transformer = mlir::makeOptimizingTransformer(
      /*optLevel=*/2, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
  mlir::ExecutionEngineOptions options;
  options.transformer = transformer;
  auto engine = mlir::ExecutionEngine::create(module, options);
  if (!engine) {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << engine.takeError();
    throw std::runtime_error("JIT compilation failed: " + message);
  }
  (*engine)->registerSymbols([&](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap symbols;
    for (const auto &[name, address] : resolved)
      symbols[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(address),
                                 llvm::JITSymbolFlags::Exported};
    return symbols;
  });
  return JITModule(std::move(libraries), std::move(*engine),
                   std::move(unresolved));
}

// -----------------------------------------------------------------------
// MLIRPipeline: the text-in, text-out lowerings and the JIT entry points of
// the Python runtime
// -----------------------------------------------------------------------
class MLIRPipeline {
  /// The context of one call: made, used and destroyed by the calling
  /// thread. It lives on that thread's stack (it cannot be copied, moved
  /// or allocated elsewhere), and the call hands it, its modules and its
  /// pass managers to nothing that outlives the call, so no other thread
  /// can reach it. So it runs without threads: its attribute and type
  /// tables need no locks. Every pass these calls run works on the whole
  /// module on one thread, so a pool would only add cost, whatever the
  /// number of functions.
  struct CallContext {
    CallContext() : context(mlir::MLIRContext::Threading::DISABLED) {}
    CallContext(const CallContext &) = delete;
    CallContext &operator=(const CallContext &) = delete;
    static void *operator new(size_t) = delete;
    static void *operator new[](size_t) = delete;
    mlir::MLIRContext context;
  };

  /// The ops of coupling lines, move lines, probes, acquisitions and
  /// derivatives registered in `ctx`, a context of this pipeline's own that
  /// no other thread reaches, when `text` names one, so that it parses and
  /// the passes refuse it in their own words.
  static void registerCouplingLinesFor(const std::string &text,
                                       mlir::MLIRContext &ctx) {
    if (pulse::namesRegisteredApart(text)) [[unlikely]]
      pulse::registerCouplingLines(ctx);
  }

public:
  MLIRPipeline() : registry_(makeRegistry()) {}

  JITModule jit_pulse(const std::string &pulse_mlir,
                      const std::vector<std::string> &shared_libs) {
    CallContext call;
    mlir::MLIRContext &ctx = call.context;
    ctx.appendDialectRegistry(registry_);
    ctx.loadAllAvailableDialects();
    mlir::registerBuiltinDialectTranslation(ctx);
    mlir::registerLLVMDialectTranslation(ctx);
    registerCouplingLinesFor(pulse_mlir, ctx);
    auto module =
        parseModule(pulse_mlir, &ctx, "Failed to parse pulse MLIR text");
    mlir::PassManager pm(&ctx);
    addPulseLoweringPasses(pm);
    runPipeline(pm, *module, "MLIR pass pipeline failed");
    return createJITModule(*module, shared_libs);
  }

  JITModule jit_llvm_dialect(const std::string &mlir_text,
                             const std::vector<std::string> &shared_libs) {
    CallContext call;
    mlir::MLIRContext &ctx = call.context;
    ctx.appendDialectRegistry(registry_);
    ctx.loadAllAvailableDialects();
    mlir::registerBuiltinDialectTranslation(ctx);
    mlir::registerLLVMDialectTranslation(ctx);
    auto module =
        parseModule(mlir_text, &ctx, "Failed to parse LLVM-dialect MLIR text");
    return createJITModule(*module, shared_libs);
  }

  std::string run_pulse_to_qop(const std::string &pulse_mlir) {
    CallContext call;
    mlir::MLIRContext &ctx = call.context;
    ctx.appendDialectRegistry(registry_);
    ctx.loadAllAvailableDialects();
    registerCouplingLinesFor(pulse_mlir, ctx);
    auto module =
        parseModule(pulse_mlir, &ctx, "Failed to parse pulse MLIR text");
    mlir::PassManager pm(&ctx);
    pm.addPass(pulse::createPulseToQOpPass());
    runPipeline(pm, *module, "pulse-to-qop pass failed");
    std::string result;
    llvm::raw_string_ostream os(result);
    module->print(os);
    return result;
  }

  std::string run_qop_to_cudm(const std::string &qop_mlir) {
    CallContext call;
    mlir::MLIRContext &ctx = call.context;
    ctx.appendDialectRegistry(registry_);
    ctx.loadAllAvailableDialects();
    auto module = parseModule(qop_mlir, &ctx, "Failed to parse qop MLIR text");
    mlir::PassManager pm(&ctx);
    pm.addPass(qop::createQOpToCuDensityMatPass());
    runPipeline(pm, *module, "qop-to-cudm pass failed");
    std::string result;
    llvm::raw_string_ostream os(result);
    module->print(os);
    return result;
  }

  PulseModule parse_to_module(const std::string &mlir_text) {
    auto ctx = makeContext(registry_);
    ctx->loadAllAvailableDialects();
    registerCouplingLinesFor(mlir_text, *ctx);
    mlir::OwningOpRef<mlir::ModuleOp> module;
    try {
      module = parseModule(mlir_text, ctx.get(), "Failed to parse MLIR text");
    } catch (const cudaq_pulse::NeedsSimulationDialect &) {
      // A text that takes expectations: the context is this call's own, so
      // it loads the dialect before any other thread can reach it.
      ctx->getOrLoadDialect<simulation::SimulationDialect>();
      module = parseModule(mlir_text, ctx.get(), "Failed to parse MLIR text");
    }
    PulseModule parsed(ctx, std::move(module));
    parsed.noteCalls();
    return parsed;
  }

private:
  mlir::DialectRegistry registry_;
};

#if PULSE_BINDINGS_COUPLED
/// A PulseModule of this unit around a module the other unit owns, for one
/// walk. The module is handed back when this goes out of scope, also when
/// the walk throws, and is not held before the PulseModule exists: whatever
/// fails, the owner's module is not destroyed here.
struct BorrowedModule {
  PulseModule held;
  BorrowedModule(const std::shared_ptr<mlir::MLIRContext> &context,
                 mlir::ModuleOp module, bool runTime = true)
      : held(context, mlir::OwningOpRef<mlir::ModuleOp>()) {
    held.borrow(module, runTime);
  }
  ~BorrowedModule() { held.giveBack(); }
  BorrowedModule(const BorrowedModule &) = delete;
  BorrowedModule &operator=(const BorrowedModule &) = delete;
};

/// Runs `run`; what it throws of this unit's own types is written to
/// `failure` for the unit that asked (BindingsCoupled.h).
template <typename Run>
void runCoupled(cudaq_pulse::CoupledFailure &failure, Run &&run) {
  using cudaq_pulse::CoupledFailure;
  try {
    run();
  } catch (const PackedValueError &e) {
    failure = {CoupledFailure::PackedValue, e.what(), e.word};
  } catch (const NotSupportedYet &e) {
    failure = {CoupledFailure::NotSupportedYet, e.what(), 0};
  } catch (const Unsupported &e) {
    failure = {CoupledFailure::Unsupported, e.what(), 0};
  } catch (const KernelRefused &e) {
    failure = {CoupledFailure::KernelRefused, e.what(), 0};
  } catch (const Refused &e) {
    failure = {CoupledFailure::Refused, e.what(), 0};
  }
}
#endif

} // namespace

#if PULSE_BINDINGS_COUPLED

namespace {

/// The automatic following of a coupling line's tone: the lowering takes the
/// pump tone's phase and frequency at each pump pulse relative to the drive
/// tones of the qudits its coupling's operator moves, each change of those
/// counted from the time it is made (`pulse.coupling_tone`, PulseToQOp.cpp).
/// What it cannot follow is refused here, by name: an absolute set_phase or
/// set_frequency on a followed drive tone, and a followed drive tone handed
/// to a pulse.call.
class ToneFollowing {
public:
  /// Empty, or why the program is refused.
  std::string run(mlir::func::FuncOp main) {
    main.walk([&](pulse::ToneOp tone) {
      auto said = tone->getAttrOfType<mlir::DenseI64ArrayAttr>(
          pulse::kCouplingToneAttr);
      if (said && said.size() == 4)
        pumps.push_back({{said[0], said[2]}, {said[1], said[3]}});
    });
    if (pumps.empty())
      return {};
    std::string refused;
    main.walk([&](mlir::Operation *op) {
      if (!refused.empty())
        return;
      if (op->getName().getStringRef() == "pulse.call") {
        for (mlir::Value operand : op->getOperands())
          if (mlir::isa<pulse::ToneType>(operand.getType()) &&
              follower(operand) >= 0)
            refused = "a pulse.call is handed the drive tone of a qudit the "
                      "tone of a coupling line follows, which the call's "
                      "changes would not turn: write the call's ops in the "
                      "kernel";
        return;
      }
      if (mlir::isa<pulse::ShiftPhaseOp, pulse::ShiftFrequencyOp>(op)) {
        // Marked for the passes that place it (pulse-fold-phases leaves it,
        // the tone changes pass places it where its line is): one lookup
        // each, not a walk of the module.
        if (follower(op->getOperand(0)) >= 0)
          op->setAttr(kFollowedAttr, mlir::UnitAttr::get(op->getContext()));
        return;
      }
      bool phase = mlir::isa<pulse::SetPhaseOp>(op);
      if (!phase && !mlir::isa<pulse::SetFrequencyOp>(op))
        return;
      int pump = follower(op->getOperand(0));
      if (pump < 0)
        return;
      refused = std::string(phase ? "set_phase()" : "set_frequency()") +
                " on the drive tone of qudit " + std::to_string(qudit) +
                ", which the tone of the coupling line of qudits " +
                std::to_string(pumps[pump].qudits[0]) + " and " +
                std::to_string(pumps[pump].qudits[1]) +
                " follows; write it as " +
                (phase ? "shift_phase(tone, phase - current)"
                       : "shift_frequency(tone, frequency - current)");
    });
    return refused;
  }

private:
  struct Pump {
    int64_t qudits[2];
    int64_t scales[2];
  };
  llvm::SmallVector<Pump, 2> pumps;
  /// The qudit of the last followed drive tone found (for a message).
  int64_t qudit = -1;
  /// The root each tone value descends from, as found so far.
  llvm::DenseMap<mlir::Value, mlir::Value> roots;

  /// The first pump that follows the tone `tone` descends from, or -1:
  /// none unless it is the tone of a drive line of a qudit a pump follows.
  int follower(mlir::Value tone) {
    // The root of each value on the way, remembered: a tone threads through
    // every change on it, so walking back from each would be quadratic.
    llvm::SmallVector<mlir::Value, 16> chain;
    mlir::Value root = tone;
    while (true) {
      if (auto known = roots.find(root); known != roots.end()) {
        root = known->second;
        break;
      }
      chain.push_back(root);
      mlir::Value previous = pulse::coupled::linearPredecessor(root);
      if (!previous)
        break;
      root = previous;
    }
    for (mlir::Value value : chain)
      roots[value] = root;
    auto line = root.getDefiningOp<pulse::GetDriveLineOp>();
    if (!line || root != line.getTone())
      return -1;
    for (auto [index, pump] : llvm::enumerate(pumps)) {
      int64_t scale = 0;
      for (mlir::Value operand : line->getOperands())
        if (auto alloc = operand.getDefiningOp<pulse::QuditAllocOp>())
          for (unsigned k = 0; k < 2; ++k)
            if (pump.qudits[k] == alloc.getQuditAttr().getInt()) {
              scale += pump.scales[k];
              qudit = pump.qudits[k];
            }
      if (scale != 0)
        return static_cast<int>(index);
    }
    return -1;
  }
};

} // namespace

/// The following of the coupling lines' tones in `module`, which the
/// decoder made (ToneFollowing); a refusal is a KernelRefused.
static void followCouplingTones(mlir::ModuleOp module) {
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.getBody().empty())
    return;
  ToneFollowing following;
  std::string why = following.run(main);
  if (!why.empty())
    throw KernelRefused(why);
}

cudaq_pulse::DecodedModule cudaq_pulse::decodeCoupled(
    const std::shared_ptr<mlir::MLIRContext> &context,
    const std::vector<int64_t> &lost,
    const nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> &stream,
    double clockGHz, int64_t quditCount,
    const nb::ndarray<double, nb::ndim<1>, nb::c_contig> &qubitFreqs,
    const std::vector<std::string> &paramNames,
    const std::vector<std::string> &paramTypes, const std::string &name,
    int64_t slotCount,
    const std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
        &readoutFreqs,
    CoupledFailure &failure) {
  DecodedModule decoded;
  PulseModuleBuilder builder(context);
  builder.expectLost(lost);
  runCoupled(failure, [&] {
    decoded = builder
                  .build_from_packed(stream, clockGHz, quditCount, qubitFreqs,
                                     paramNames, paramTypes, name, slotCount,
                                     readoutFreqs)
                  .decoded();
    if (decoded.module)
      followCouplingTones(*decoded.module);
  });
  return decoded;
}

void cudaq_pulse::followLoadedCouplingTones(mlir::ModuleOp module,
                                            CoupledFailure &failure) {
  runCoupled(failure, [&] { followCouplingTones(module); });
}

std::vector<cudaq_pulse::CoupledEvent>
cudaq_pulse::coupledEvents(const std::shared_ptr<mlir::MLIRContext> &context,
                           mlir::ModuleOp module, CoupledFailure &failure) {
  std::vector<CoupledEvent> events;
  BorrowedModule borrowed(context, module);
  runCoupled(failure, [&] { events = borrowed.held.events(); });
  return events;
}

PyObject *
cudaq_pulse::coupledEventTree(const std::shared_ptr<mlir::MLIRContext> &context,
                              mlir::ModuleOp module, int64_t limit,
                              CoupledFailure &failure) {
  nb::object tree;
  BorrowedModule borrowed(context, module);
  runCoupled(failure, [&] { tree = borrowed.held.event_tree(limit); });
  return tree.release().ptr();
}

PyObject *cudaq_pulse::coupledControllerEvents(
    const std::shared_ptr<mlir::MLIRContext> &context, mlir::ModuleOp module,
    bool runTime, PyObject *parameters, PyObject *amplitudes, PyObject *slots,
    PyObject *repeats, PyObject *periods, PyObject *phases,
    const std::optional<std::tuple<int64_t, int64_t, int64_t>> &own,
    CoupledFailure &failure) {
  nb::object events;
  BorrowedModule borrowed(context, module, runTime);
  runCoupled(failure, [&] {
    nb::object slotList = nb::borrow(slots), repeatList = nb::borrow(repeats),
               periodList = nb::borrow(periods);
    if (own) {
      auto [num, den, grid] = *own;
      events = borrowed.held.controller_events_on(
          nb::handle(parameters), nb::handle(amplitudes), num, den, grid,
          slotList, repeatList, periodList);
    } else {
      events = borrowed.held.controller_events(
          nb::handle(parameters), nb::handle(amplitudes), slotList, repeatList,
          periodList, nb::none(), nb::borrow(phases));
    }
  });
  return events.release().ptr();
}

int64_t cudaq_pulse::coupledExecutions(mlir::ModuleOp module) {
  auto add = [](uint64_t a, uint64_t b) {
    return checkedAdd(a, b).value_or(UINT64_MAX);
  };
  std::function<uint64_t(mlir::Block &)> count =
      [&](mlir::Block &block) -> uint64_t {
    uint64_t n = 0;
    for (mlir::Operation &op : block) {
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        if (trips > 0)
          n = add(n, checkedMul(static_cast<uint64_t>(trips),
                                count(*loop.getBody()))
                         .value_or(UINT64_MAX));
        continue;
      }
      llvm::StringRef name = op.getName().getStringRef();
      if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                         pulse::WaitOp, pulse::DriveBasebandOp, pulse::SyncOp,
                         classical::SubmitOp, classical::WaitOp>(op) ||
          name == "pulse.shift_phase" || name == "pulse.set_phase" ||
          name == "pulse.shift_frequency" || name == "pulse.set_frequency")
        n = add(n, 1);
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &nested : region)
          n = add(n, count(nested));
    }
    return n;
  };
  uint64_t counted = count(*module.getBody());
  return counted > static_cast<uint64_t>(INT64_MAX)
             ? -1
             : static_cast<int64_t>(counted);
}

PyObject *cudaq_pulse::coupledControllerProgram(
    const std::shared_ptr<mlir::MLIRContext> &context, mlir::ModuleOp module,
    bool runTime, PyObject *parameters, PyObject *amplitudes,
    const std::optional<std::tuple<int64_t, int64_t, int64_t>> &own,
    bool segments, bool rolled, CoupledFailure &failure) {
  nb::object program;
  BorrowedModule borrowed(context, module, runTime);
  runCoupled(failure, [&] {
    program = borrowed.held.controller_program(
        nb::handle(parameters), nb::handle(amplitudes), segments, rolled,
        nb::none(), own, nb::none(), /*exportable=*/false, nb::none());
  });
  return program.release().ptr();
}

void cudaq_pulse::raiseUnsupported(const char *what) {
  nb::object raised =
      nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
  PyErr_SetString(raised.ptr(), what);
}

void cudaq_pulse::raiseKernelRefused(const char *what) {
  nb::object raised =
      nb::module_::import_("cudaq_pulse._errors").attr("CompilationError");
  PyErr_SetString(raised.ptr(), what);
}

#else // The extension's Python module: of the bindings only.

namespace {

/// Make `type` immutable, whose bases are immutable already.
void freezeOne(PyTypeObject *type) {
#if !defined(Py_LIMITED_API) && PY_VERSION_HEX >= 0x030E0000
  if (PyType_Freeze(type) < 0)
    throw nb::python_error();
#else
#if defined(Py_LIMITED_API)
  // Built against an older stable ABI: PyType_Freeze is the running
  // Python's own where it has one (3.14).
  using Freeze = int (*)(PyTypeObject *);
  static const Freeze freeze =
      Py_Version >= 0x030E0000
          ? reinterpret_cast<Freeze>(dlsym(RTLD_DEFAULT, "PyType_Freeze"))
          : nullptr;
  if (freeze) {
    if (freeze(type) < 0)
      throw nb::python_error();
    return;
  }
#endif
#if defined(Py_LIMITED_API)
  // The stable ABI hides PyTypeObject. tp_flags follows the object header
  // and 18 pointer-sized slots in every CPython 3.12 and 3.13 (no stable
  // ABI build runs free-threaded); checked against PyType_GetFlags.
  auto *flags = reinterpret_cast<unsigned long *>(
      reinterpret_cast<char *>(type) + 21 * sizeof(void *));
  if (*flags != PyType_GetFlags(type))
    throw std::runtime_error("freeze_type: unknown PyTypeObject layout");
  *flags |= Py_TPFLAGS_IMMUTABLETYPE;
#else
  type->tp_flags |= Py_TPFLAGS_IMMUTABLETYPE;
#endif
  // No PyType_Modified: what the interpreter has cached of the class holds
  // whether or not it is mutable, and keeping its version tag keeps the
  // method cache as it was. Invalidating it would retag the class from the
  // built-in types' counter.
#endif
}

/// Make `cls` immutable, as built-in types are: setting or deleting an
/// attribute of the class raises TypeError. Its mutable bases are made
/// immutable first, the most basic first (the reverse of its MRO, in which
/// every class comes before its bases); its subclasses are not.
void freezeType(nb::handle cls) {
  if (!PyType_Check(cls.ptr()))
    throw nb::type_error("freeze_type takes a class");
  nb::tuple mro = nb::borrow<nb::tuple>(cls.attr("__mro__"));
  for (size_t i = mro.size(); i-- > 1;) {
    auto *base = reinterpret_cast<PyTypeObject *>(mro[i].ptr());
    if (!(PyType_GetFlags(base) & Py_TPFLAGS_IMMUTABLETYPE))
      freezeOne(base);
  }
  freezeOne(reinterpret_cast<PyTypeObject *>(cls.ptr()));
}

// Controller(..., coupling_lines=lines) (_system.Controller). Controller's
// __init__ is the function below (installed once the class is made the
// dataclass): it calls the dataclass's own __init__ without the keyword, on
// a copy of the keywords, then gives the controller its lines
// (_coupling_lines.given_lines). A subclass's own __new__ or __init__ that
// hands the keywords on reaches it. A dataclass subclass has an __init__ of
// its own, which takes no such keyword: its __new__ (below) makes it of the
// class with_coupling_lines makes for it, whose __init__ takes the lines as
// its field. Any other construction is object.__new__'s and the dataclass's
// __init__: no Python step more. Not a metaclass, so a subclass may mix in
// an ABC or a Protocol.
PyObject *gCouplingLinesKey = nullptr;
PyObject *gPlainKey = nullptr;
PyObject *gNoArgs = nullptr;
PyObject *gMroKey = nullptr;
PyObject *gNewKey = nullptr;
newfunc gObjectNew = nullptr;
// Controller, its dataclass __init__, and the __init__ below.
PyObject *gControllerType = nullptr;
PyObject *gDataclassInit = nullptr;
PyObject *gControllerInit = nullptr;

/// _coupling_lines.<name>(arguments...).
template <typename... Args>
PyObject *callCouplingLines(const char *name, const char *format,
                            Args... arguments) {
  PyObject *module = PyImport_ImportModule("cudaq_pulse._coupling_lines");
  PyObject *result =
      module ? PyObject_CallMethod(module, name, format, arguments...)
             : nullptr;
  Py_XDECREF(module);
  return result;
}

/// Whether `init` is an __init__ the dataclasses module wrote: its code
/// is the function it defines inside __create_fn__ (3.12 to 3.14). -1 with
/// an error set.
int madeByDataclass(PyObject *init) {
  nb::object code = nb::steal(PyObject_GetAttrString(init, "__code__"));
  if (!code) {
    if (!PyErr_ExceptionMatches(PyExc_AttributeError))
      return -1;
    PyErr_Clear();
    return 0;
  }
  nb::object name =
      nb::steal(PyObject_GetAttrString(code.ptr(), "co_qualname"));
  if (!name)
    return -1;
  if (!PyUnicode_Check(name.ptr()))
    return 0;
  int equal = PyUnicode_CompareWithASCIIString(
      name.ptr(), "__create_fn__.<locals>.__init__");
  return equal == 0 ? 1 : 0;
}

/// Whether `cls`'s own __init__ is a dataclass's that takes no
/// coupling_lines: the first class of its MRO that defines __init__ is a
/// dataclass, it is not Controller (whose __init__ takes it), and `cls` is
/// not a class with_coupling_lines made. -1 with an error set.
int routedByNew(PyObject *cls) {
  nb::object mro = nb::steal(PyObject_GetAttrString(cls, "__mro__"));
  if (!mro)
    return -1;
  Py_ssize_t count = PyTuple_Size(mro.ptr());
  for (Py_ssize_t i = 0; i < count; ++i) {
    PyObject *base = PyTuple_GetItem(mro.ptr(), i);
    nb::object own = nb::steal(PyObject_GetAttrString(base, "__dict__"));
    if (!own)
      return -1;
    if (i == 0) {
      int holds = PySequence_Contains(own.ptr(), gPlainKey);
      if (holds != 0)
        return holds < 0 ? -1 : 0;
    }
    nb::object key = nb::steal(PyUnicode_FromString("__init__"));
    int defines = PySequence_Contains(own.ptr(), key.ptr());
    if (defines < 0)
      return -1;
    if (!defines)
      continue;
    if (base == gControllerType)
      return 0;
    nb::object fields = nb::steal(PyUnicode_FromString("__dataclass_fields__"));
    int dataclass = PySequence_Contains(own.ptr(), fields.ptr());
    if (dataclass <= 0)
      return dataclass;
    // The dataclass's own __init__, not one its class body wrote (which
    // the dataclass keeps, and which is called with the keyword as any
    // other __init__ override is).
    nb::object init = nb::steal(PyObject_GetItem(own.ptr(), key.ptr()));
    if (!init)
      return -1;
    return madeByDataclass(init.ptr());
  }
  return 0;
}

/// An instance of `cls` as super(Controller, cls).__new__ makes it: the
/// __new__ of the first class after Controller in cls's MRO that defines
/// one, given the call's arguments without coupling_lines. object's (most
/// subclasses) takes none here, as before: Controller's __init__ takes
/// them. A built-in's (dict, deque, an exception, ...) is given the
/// keywords that are not the class's fields: its __new__ is not
/// Controller's to give fields to (an OSError's refuses keywords once its
/// class has another __new__), but str's encoding or int's base are its.
PyObject *newOfLayout(PyTypeObject *cls, PyObject *args, PyObject *kwds) {
  nb::object mro =
      nb::steal(PyObject_GetAttr(reinterpret_cast<PyObject *>(cls), gMroKey));
  if (!mro)
    return nullptr;
  Py_ssize_t count = PyTuple_Size(mro.ptr());
  Py_ssize_t at = 0;
  while (at < count && PyTuple_GetItem(mro.ptr(), at) != gControllerType)
    ++at;
  PyObject *owner = nullptr;
  for (Py_ssize_t i = at + 1; i < count; ++i) {
    PyObject *base = PyTuple_GetItem(mro.ptr(), i);
    if (base == reinterpret_cast<PyObject *>(&PyBaseObject_Type))
      break;
    nb::object own = nb::steal(PyObject_GetAttrString(base, "__dict__"));
    if (!own)
      return nullptr;
    int defines = PySequence_Contains(own.ptr(), gNewKey);
    if (defines < 0)
      return nullptr;
    if (defines) {
      owner = base;
      break;
    }
  }
  if (!owner)
    return gObjectNew(cls, gNoArgs, nullptr);
  nb::object make = nb::steal(PyObject_GetAttr(owner, gNewKey));
  if (!make)
    return nullptr;
  Py_ssize_t given = PyTuple_Size(args);
  nb::object all = nb::steal(PyTuple_New(given));
  if (!all)
    return nullptr;
  PyTuple_SetItem(
      all.ptr(), 0,
      nb::handle(reinterpret_cast<PyObject *>(cls)).inc_ref().ptr());
  for (Py_ssize_t i = 1; i < given; ++i)
    PyTuple_SetItem(all.ptr(), i,
                    nb::handle(PyTuple_GetItem(args, i)).inc_ref().ptr());
  nb::object named;
  if (kwds && PyDict_Size(kwds) && PyCFunction_Check(make.ptr())) {
    // A built-in's __new__ is given its own keywords (str's encoding,
    // int's base, ...): those that are not the class's fields.
    named = nb::steal(callCouplingLines(
        "builtin_keywords", "(OO)", reinterpret_cast<PyObject *>(cls), kwds));
    if (!named)
      return nullptr;
  } else if (kwds) {
    named = nb::steal(PyDict_Copy(kwds));
    if (!named)
      return nullptr;
    int holds = PyDict_Contains(named.ptr(), gCouplingLinesKey);
    if (holds < 0 ||
        (holds && PyDict_DelItem(named.ptr(), gCouplingLinesKey) < 0))
      return nullptr;
  }
  return PyObject_Call(make.ptr(), all.ptr(), named ? named.ptr() : nullptr);
}

PyObject *controllerNew(PyObject *, PyObject *args, PyObject *kwds) {
  if (PyTuple_Size(args) < 1) {
    PyErr_SetString(PyExc_TypeError,
                    "Controller.__new__(): not enough arguments");
    return nullptr;
  }
  PyObject *cls = PyTuple_GetItem(args, 0);
  if (!PyType_Check(cls) || !gControllerType ||
      !PyType_IsSubtype(reinterpret_cast<PyTypeObject *>(cls),
                        reinterpret_cast<PyTypeObject *>(gControllerType))) {
    PyErr_Format(PyExc_TypeError,
                 "Controller.__new__(X): X is not a subtype of Controller");
    return nullptr;
  }
  if (kwds) {
    PyObject *lines = PyDict_GetItemWithError(kwds, gCouplingLinesKey);
    if (lines) {
      // Made of the class with_coupling_lines makes when the __init__ the
      // class runs is a dataclass's own, not Controller's (a dataclass
      // subclass), and the class is not one with_coupling_lines made.
      int route = routedByNew(cls);
      if (route < 0)
        return nullptr;
      if (route) {
        PyObject *made = callCouplingLines("made_class", "(O)", cls);
        if (!made)
          return nullptr;
        PyObject *obj =
            newOfLayout(reinterpret_cast<PyTypeObject *>(made), args, kwds);
        Py_DECREF(made);
        return obj;
      }
    } else if (PyErr_Occurred()) {
      return nullptr;
    }
  }
  return newOfLayout(reinterpret_cast<PyTypeObject *>(cls), args, kwds);
}

/// At import: Controller, the class whose __new__ is controller_new (its
/// class body names it), which __new__ holds a class to.
void takeCouplingLines(nb::handle cls) {
  gControllerType = nb::handle(cls).inc_ref().ptr();
}

void controllerInit(nb::handle self, nb::args args, nb::kwargs kwargs);

/// Once Controller is the dataclass: its __init__ becomes the one that
/// takes the keyword, around the dataclass's own.
void takeCouplingLinesInit(nb::handle cls) {
  nb::object made = nb::getattr(cls, "__dict__")["__init__"];
  gDataclassInit = made.inc_ref().ptr();
  // Made here, in the class's scope, so it has the class's __qualname__ and
  // __module__ (Sphinx reads them).
  nb::object init = nb::cpp_function(
      &controllerInit, nb::scope(cls), nb::is_method(), nb::name("__init__"),
      nb::sig("def __init__(self, *args, **kwargs) -> None"));
  gControllerInit = init.inc_ref().ptr();
  nb::setattr(cls, "__init__", init);
}

/// Controller.__init__: the dataclass's, then the lines given.
void controllerInit(nb::handle self, nb::args args, nb::kwargs kwargs) {
  PyObject *kwds = kwargs.ptr();
  PyObject *lines = PyDict_GetItemWithError(kwds, gCouplingLinesKey);
  if (!lines && PyErr_Occurred())
    throw nb::python_error();
  Py_ssize_t count = PyTuple_Size(args.ptr());
  nb::object all = nb::steal(PyTuple_New(count + 1));
  if (!all)
    throw nb::python_error();
  PyTuple_SetItem(all.ptr(), 0, nb::handle(self).inc_ref().ptr());
  for (Py_ssize_t i = 0; i < count; ++i)
    PyTuple_SetItem(all.ptr(), i + 1,
                    nb::handle(PyTuple_GetItem(args.ptr(), i)).inc_ref().ptr());
  if (!lines) {
    nb::object done = nb::steal(PyObject_Call(gDataclassInit, all.ptr(), kwds));
    if (!done)
      throw nb::python_error();
    return;
  }
  nb::object given = nb::borrow(lines);
  nb::object rest = nb::steal(PyDict_Copy(kwds));
  if (!rest || PyDict_DelItem(rest.ptr(), gCouplingLinesKey) < 0)
    throw nb::python_error();
  nb::object done =
      nb::steal(PyObject_Call(gDataclassInit, all.ptr(), rest.ptr()));
  if (!done)
    throw nb::python_error();
  nb::object kept = nb::steal(
      callCouplingLines("given_lines", "(OO)", self.ptr(), given.ptr()));
  if (!kept)
    throw nb::python_error();
}

/// same_objects(a, b, compare, tables): sameObjects called the CPython
/// way (vectorcall, no binding dispatch), as each guard check of a
/// container holding a zero calls it once.
PyObject *sameObjectsCall(PyObject *, PyObject *const *args, Py_ssize_t count) {
  if (count != 4) {
    PyErr_SetString(PyExc_TypeError,
                    "same_objects takes a, b, compare and tables");
    return nullptr;
  }
  int compare = PyObject_IsTrue(args[2]);
  if (compare < 0)
    return nullptr;
  PyObject *tables = args[3];
  PyObject *held =
      Py_TYPE(tables) == gKeptSetsType || Py_TYPE(tables) == gKeptSetType
          ? tables
          : nullptr;
  bool same = sameObjects(args[0], args[1], compare == 1, 0, held);
  if (PyErr_Occurred())
    PyErr_Clear();
  return PyBool_FromLong(same);
}

PyMethodDef gSameObjectsDef = {
    "same_objects",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(sameObjectsCall)),
    METH_FASTCALL,
    "same_objects(a, b, compare, tables, /)\n--\n\n"
    "whether a holds what its deep copy b was made from: lists, tuples and "
    "dicts walked, floats and complex numbers by their bits, other objects "
    "by identity, or with compare by ==; a kernel guard's check of a "
    "container that holds a zero (false: it cannot tell); tables: what was "
    "kept of the sets in b (kept_sets), or of b itself (kept_set), or None"};

PyMethodDef gControllerNewDef = {
    "controller_new",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(controllerNew)),
    METH_VARARGS | METH_KEYWORDS,
    "Controller.__new__: takes Controller(..., coupling_lines=...)."};

// The span CUDA-Q passes a std::vector<bool> to a device function as.
struct DecoderBits {
  std::uint8_t *buffer;
  std::uint64_t length;
};

template <typename Call>
void guardedDecoderCall(Call &&call) {
  std::string message;
  try {
    call();
    return;
  } catch (const std::exception &error) {
    message = error.what();
  } catch (...) {
    message = "the decoder raised an unknown C++ exception";
  }
  throw std::runtime_error(message);
}

} // namespace

NB_MODULE(_cudaq_pulse_native, m) {
  m.doc() = "cudaq-pulse native MLIR pipeline bindings";
  // Fork takes the locks in the reverse order of these: the pool's is held
  // while a context, and its ContextStore, is made or destroyed. A child
  // runs them in this order: the threads' lock is free again when
  // ContextStore moves the child's contexts onto a new pool.
  CompileThreads::handleForks();
  ContextStore::handleForks();
  SharedContextPool::handleForks();

  // Kept for the life of the process, like the module that holds it.
  static const std::string packedValueErrorName =
      nb::cast<std::string>(m.attr("__name__")) + ".PackedValueError";
  static PyObject *packedValueError = PyErr_NewExceptionWithDoc(
      packedValueErrorName.c_str(),
      "A literal of a packed program that its op cannot take; args are the "
      "message and the word offset of the record that holds it.",
      PyExc_ValueError, nullptr);
  m.attr("PackedValueError") = nb::handle(packedValueError);
  nb::register_exception_translator(
      [](const std::exception_ptr &error, void *) {
        try {
          std::rethrow_exception(error);
        } catch (const PackedValueError &e) {
          nb::object args = nb::make_tuple(e.what(), e.word);
          PyErr_SetObject(packedValueError, args.ptr());
        } catch (const NotSupportedYet &e) {
          PyErr_SetString(PyExc_NotImplementedError, e.what());
        } catch (const WalkError &e) {
          setFrontendError(kExecutionError, PyExc_RuntimeError, e.what());
        } catch (const InvalidValue &e) {
          setFrontendError(kInvalidValueError, PyExc_ValueError, e.what());
        } catch (const pulse::ValuesPastProgramLimit &e) {
          setFrontendError(kInvalidValueError, PyExc_ValueError, e.what());
        } catch (const Unsupported &e) {
          cudaq_pulse::raiseUnsupported(e.what());
        } catch (const KernelRefused &e) {
          cudaq_pulse::raiseKernelRefused(e.what());
        } catch (const Refused &e) {
          setFrontendError(kCompilationError, PyExc_RuntimeError, e.what());
        } catch (const ExpectationsHeld &e) {
          PyObject *simulation =
              PyImport_ImportModule("cudaq_pulse.runtime.simulate");
          PyObject *type =
              simulation
                  ? PyObject_GetAttrString(simulation, "_ExpectationsHeldError")
                  : nullptr;
          if (!type)
            PyErr_Clear();
          PyErr_SetString(type ? type : PyExc_RuntimeError, e.what());
          Py_XDECREF(type);
          Py_XDECREF(simulation);
        }
      });

  cudaq_pulse::registerCalibrationDefinitions(m);

  nb::class_<PulseModule>(m, "PulseModule")
      .def("print", &PulseModule::print,
           nb::call_guard<nb::gil_scoped_release>(),
           "Print MLIR text representation")
      .def("run_passes", &PulseModule::run_passes,
           nb::call_guard<nb::gil_scoped_release>(),
           "Run named MLIR passes on this module")
      .def("mark_frame_updates", &PulseModule::mark_frame_updates,
           nb::call_guard<nb::gil_scoped_release>(),
           "Mark the frame changes no drive or readout takes on some path, "
           "each where the module places it")
      .def("apply_line_delays", &PulseModule::apply_line_delays,
           nb::call_guard<nb::gil_scoped_release>(),
           nb::arg("readout_latency") = 0,
           "Start each operation of a loaded function's schedule its line's "
           "delay later, as the schedule passes do after scheduling, and "
           "place its tone changes again as pulse-frame-changes does")
      .def("coupling_lines", &PulseModule::coupling_lines,
           nb::call_guard<nb::gil_scoped_release>(),
           "The coupling lines of a loaded function bound to its qudits: "
           "(qudits, whether a pulse on it is at its tone) for each")
      .def("place_coupling_lines", &PulseModule::place_coupling_lines,
           nb::call_guard<nb::gil_scoped_release>(), nb::arg("facts"),
           "Give each coupling line of a loaded function what the control "
           "system and the quantum system say of it, as compile writes it, "
           "and follow its tone")
      .def("check_program_limits", &PulseModule::check_program_limits,
           nb::call_guard<nb::gil_scoped_release>(),
           nb::arg("readout_latency") = 0,
           "Check the scheduled program against the controllers' longest "
           "programs (pulse.program_limits), as the schedule passes do")
      .def("lower_selects", &PulseModule::lower_selects,
           nb::call_guard<nb::gil_scoped_release>(), nb::arg("runtime"),
           "Keep the selects of the run-time parameter kinds given; run "
           "every other op that reads one in both arms of an if")
      .def("resolve_selects", &PulseModule::resolve_selects,
           nb::call_guard<nb::gil_scoped_release>(),
           "This module with every op that reads a run-time select in both "
           "arms of an if on its condition, for simulation")
      .def("run_full_lowering", &PulseModule::run_full_lowering,
           nb::call_guard<nb::gil_scoped_release>(),
           "Run full lowering: pulse -> qop -> cudm -> llvm")
      .def(
          "schedule",
          [](PulseModule &self, const std::string &policy, int64_t maxDrives,
             int64_t maxReadouts, int64_t readoutLatency, int64_t switchPenalty,
             bool keepPlaced) -> nb::object {
            std::optional<PulseModule> placed = [&] {
              nb::gil_scoped_release release;
              return self.schedule(policy, maxDrives, maxReadouts,
                                   readoutLatency, switchPenalty, keepPlaced);
            }();
            if (!placed)
              return nb::none();
            return nb::cast(std::move(*placed), nb::rv_policy::move);
          },
          "Schedule pulse operations; with keep_placed, for a loaded "
          "function whose calls are written out, the module as the schedule "
          "passes left it (for swap_placed), else None",
          nb::arg("policy"), nb::arg("max_drives") = 4,
          nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
          nb::arg("switch_penalty") = 0, nb::arg("keep_placed") = false)
      .def("holds_call", &PulseModule::holds_call,
           nb::call_guard<nb::gil_scoped_release>(),
           "Whether the module holds a pulse.call")
      .def("swap_placed", &PulseModule::swap_placed,
           "This module, as schedule(keep_placed=True) gave it, with the "
           "calls of the named definitions running their callees in a module "
           "swap_definitions gave, written out again; None where a call "
           "could move",
           nb::arg("target"), nb::arg("names"))
      .def("event_count", &PulseModule::event_count, nb::arg("limit"),
           "The number of events event_tree(limit) lists or stands for, "
           "refusing what it refuses")
      .def(
          "events", &PulseModule::events,
          nb::call_guard<nb::gil_scoped_release>(),
          "(kind, line, qubit, start_cycles, duration_cycles) of each timed op")
      .def("event_tree", &PulseModule::event_tree, nb::arg("limit"),
           "events(), or past `limit` events the ops once each with the "
           "loops they repeat in")
      .def("call_operands", &PulseModule::call_operands,
           "Per pulse.call, in the order of event_tree()'s call nodes: the "
           "function it runs, the definition that was made of, and its "
           "lines, tones and numbers in the function's parameter order")
      .def("scheduled_definitions", &PulseModule::scheduled_definitions,
           "By name, the copies of definitions the schedule passes made: "
           "(the definition each was made of, what it was scheduled under)")
      .def("call_events", &PulseModule::call_events, nb::arg("listed"),
           nb::arg("per_call"),
           "event_tree() for the exposure of the module's classical calls: "
           "one readout per qudit read out when no op uses an answer")
      .def("strip_sites", &PulseModule::strip_sites,
           "Remove the site numbers the packed site records gave")
      .def("line_frequencies", &PulseModule::line_frequencies,
           "The frequency each line's acquisition states for its tone, or "
           "None, by line")
      .def("line_places", &PulseModule::line_places,
           "Each line's place among the lines of its role on its qudit, by "
           "line")
      .def("drive_tones", &PulseModule::drive_tones,
           "(lines, drives): the drives whose tone is not their own line's, "
           "as Program.tree() nodes with the rounds and branch arms around "
           "them; None for a module with a move line")
      .def("coupling_pulses", &PulseModule::coupling_pulses,
           "(lines, pulses): each pulse on a coupling line with no tone, as "
           "(line, start, duration, waveform nodes, trips, arms, call); None "
           "for a module with no coupling line or with a move line")
      .def("without_coupling_lines", &PulseModule::without_coupling_lines,
           "A copy of the module with every op on a coupling line erased and "
           "every other op where it is; None for a module with no coupling "
           "line")
      .def("site_tree", &PulseModule::site_tree,
           "The lines and the scheduled ops with their numbers, times and "
           "the loops and branches they lie in")
      .def_prop_ro(
          "moves", [](PulseModule &self) { return self.hasMoves(); },
          "Whether the module takes a move line (pulse.moves): its moves are "
          "read from site_tree(), as no event lists them")
      .def("controller_dependencies", &PulseModule::controller_dependencies,
           "For each event of controller_program(), not rolled: the "
           "arguments its tone frequency, frame phase and waveform depend on")
      .def("place_carriers", &PulseModule::place_carriers, nb::arg("carriers"),
           nb::arg("frequencies"),
           nb::arg("readout_frequencies").none() = nb::none(),
           nb::arg("schedule") = "", nb::arg("max_drives") = 4,
           nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
           nb::arg("switch_penalty") = 0,
           "This module with its runtime qudits bound to carriers and its "
           "float arguments kept; with schedule, scheduled again when its "
           "control system lists a line of a carrier")
      .def("fold_arithmetic", &PulseModule::fold_arithmetic,
           nb::call_guard<nb::gil_scoped_release>(),
           "Fold the arithmetic of constants in place; the schedule stays")
      .def("keeps_lengths", &PulseModule::keeps_lengths,
           "Whether a call may take the module kept for its lengths: the "
           "schedule depends on some float arguments and not on all")
      .def("kept_module", &PulseModule::kept_module, nb::arg("f64_args"),
           nb::arg("schedule"), nb::arg("max_drives") = 4,
           nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
           nb::arg("switch_penalty") = 0,
           "The module kept for the call's lengths, scheduled, or None")
      .def_prop_rw("limits_hold", &PulseModule::limitsHold,
                   &PulseModule::setLimitsHold,
                   "Whether the limits hold for every call of this kept module")
      .def_prop_rw("kept_events", &PulseModule::keptEvents,
                   &PulseModule::setKeptEvents,
                   "What the frontend keeps of this kept module's events")
      .def("kept_peek", &PulseModule::kept_peek, nb::arg("f64_args"),
           "The module the last kept_call() took, for a call with its "
           "lengths; else None")
      .def("length_positions", &PulseModule::length_positions,
           "Where the lengths are among a call's float arguments")
      .def("kept_call", &PulseModule::kept_call, nb::arg("f64_args"),
           nb::arg("recurred") = false,
           "kept_module() with the options keep_schedule() gave")
      .def("keep_schedule", &PulseModule::keep_schedule, nb::arg("schedule"),
           nb::arg("max_drives") = 4, nb::arg("max_readouts") = 2,
           nb::arg("readout_latency") = 0, nb::arg("switch_penalty") = 0,
           "The schedule options kept_call() schedules with")
      .def("with_values", &PulseModule::with_values, nb::arg("f64_args"),
           nb::arg("samples") = std::map<int64_t, std::vector<double>>{},
           "This module with its float arguments replaced by these values, "
           "its schedule as it is")
      .def("controller_native_tones", &PulseModule::controller_native_tones,
           nb::arg("summarize") = false, nb::arg("unsynced") = false,
           "For each event of controller_program(), not rolled: the qref "
           "argument whose native frequency its tone plays, or -1; with "
           "summarize, of controller_events()'s summarizing walk, with its "
           "repeats and line periods")
      .def("controller_rolled_dependencies",
           &PulseModule::controller_rolled_dependencies,
           "For each event of controller_program() rolled: its kind, its "
           "trips for a loop (else -1), and what it depends on")
      .def("holds_probes", &PulseModule::holds_probes,
           "Whether the module plays a pulse.probe (the controller exports "
           "do not carry its acquisitions)")
      .def("acquisition_windows", &PulseModule::acquisition_windows,
           "Per pulse.acquire: (qudit, window end at the first round, trips, "
           "shifts), its loops read once")
      .def("controller_events", &PulseModule::controller_events,
           nb::arg("parameters"), nb::arg("amplitudes"),
           nb::arg("slots").none() = nb::none(),
           nb::arg("repeats").none() = nb::none(),
           nb::arg("periods").none() = nb::none(),
           nb::arg("segments").none() = nb::none(),
           nb::arg("phases").none() = nb::none(),
           "The lines and events of the export for a controller, as "
           "controller.export() gives them; a list `slots` gets each line's "
           "runtime-qudit slot, a list `phases` each drive's phase in turns")
      .def("controller_events_on", &PulseModule::controller_events_on,
           nb::arg("parameters"), nb::arg("amplitudes"), nb::arg("num"),
           nb::arg("den"), nb::arg("grid"),
           nb::arg("slots").none() = nb::none(),
           nb::arg("repeats").none() = nb::none(),
           nb::arg("periods").none() = nb::none(),
           "controller_events() in a controller's own cycles, num of them "
           "every den program cycles, with the line events off its grid of "
           "grid program cycles")
      .def("program_length", &PulseModule::program_length,
           "For waits whose length floats set: (serial cycles at their "
           "lowest lengths, the longest program, whether that is the "
           "controller's, the runs of each such wait)")
      .def("controller_program", &PulseModule::controller_program,
           nb::arg("parameters"), nb::arg("amplitudes"), nb::arg("segments"),
           nb::arg("rolled") = false, nb::arg("waveform").none() = nb::none(),
           nb::arg("own") = nb::none(), nb::arg("slots").none() = nb::none(),
           nb::arg("exportable") = true, nb::arg("ids").none() = nb::none(),
           "The lines and the events of the program, for a controller; a "
           "list `slots` gets each line's runtime-qudit slot, a list `ids` "
           "each event's op number (with_holds)")
      .def("coupled_controller_events", &PulseModule::coupled_controller_events,
           nb::arg("parameters"), nb::arg("amplitudes"),
           nb::arg("slots").none() = nb::none(),
           nb::arg("repeats").none() = nb::none(),
           nb::arg("periods").none() = nb::none(),
           nb::arg("phases").none() = nb::none(),
           nb::arg("own").none() = nb::none(),
           "controller_events() of a program that holds a coupling line, for "
           "the check of its controller's limits: summarized with `repeats`, "
           "with the phases of its drives with `phases`, and with `own`, "
           "controller_events_on()")
      .def("coupled_executions", &PulseModule::coupled_executions,
           "How many records coupled_controller_program() makes, counted "
           "without walking the program; None past 2**63")
      .def("coupled_controller_program",
           &PulseModule::coupled_controller_program, nb::arg("parameters"),
           nb::arg("amplitudes"), nb::arg("own").none() = nb::none(),
           nb::arg("segments") = false, nb::arg("rolled") = false,
           "controller_program() of a program that holds a coupling line, "
           "for the check of its controller's limits")
      .def("controller_check", &PulseModule::controller_check,
           nb::call_guard<nb::gil_scoped_release>(), nb::arg("issue"),
           nb::arg("gap"), nb::arg("samples_num"), nb::arg("samples_den"),
           nb::arg("memory"), nb::arg("max_frequencies_per_line"),
           nb::arg("max_pulses"), nb::arg("detectors"),
           nb::arg("detector_recovery"), nb::arg("feedback_latency"),
           nb::arg("supports_timeouts"), nb::arg("timeout_functions"),
           nb::arg("resolve"), "The controller limits the schedule exceeds")
      .def("parameter_roles", &PulseModule::parameter_roles,
           "What each float argument of main reaches")
      .def("keep_unscheduled", &PulseModule::keep_unscheduled,
           "Keep the module before schedule() schedules it, for "
           "with_line_delays to schedule again")
      .def("with_line_delays", &PulseModule::with_line_delays,
           nb::call_guard<nb::gil_scoped_release>(),
           "This module with other line delays, scheduled again",
           nb::arg("lines"), nb::arg("policy"), nb::arg("max_drives") = 4,
           nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
           nb::arg("switch_penalty") = 0)
      .def("with_result_waits", &PulseModule::with_result_waits,
           nb::call_guard<nb::gil_scoped_release>(),
           "This module with each readout `waits` gives by op number held to "
           "its result's waits by line, scheduled again",
           nb::arg("waits"), nb::arg("policy"), nb::arg("max_drives") = 4,
           nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
           nb::arg("switch_penalty") = 0)
      .def("with_holds", &PulseModule::with_holds,
           nb::call_guard<nb::gil_scoped_release>(),
           "This module with its ops held back, or moved ahead, as `holds` "
           "gives by op number, scheduled again",
           nb::arg("holds"), nb::arg("policy"), nb::arg("max_drives") = 4,
           nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
           nb::arg("switch_penalty") = 0)
      .def("program_window", &PulseModule::program_window,
           nb::call_guard<nb::gil_scoped_release>(),
           "The window [start, end) of this scheduled program as a program "
           "of its own, its tones starting where the whole leaves them, each "
           "in gap_phases that much further on; with restart_ns, on "
           "oscillators that restart at phase 0 that long into the shot",
           nb::arg("start"), nb::arg("end"), nb::arg("gap_phases"),
           nb::arg("restart_ns"))
      .def("window_tones", &PulseModule::window_tones,
           nb::call_guard<nb::gil_scoped_release>(),
           "Each tone's detuning where the program is cut at start, and the "
           "last cycle before it a set_phase sets it at (-1: none)",
           nb::arg("start"))
      .def("simulation_module", &PulseModule::simulation_module,
           "This module with loops holding calls unrolled, for simulation")
      .def("next_call", &PulseModule::next_call, nb::arg("path"),
           "The first call on a path whose answer is not bound yet")
      .def("call_due_ns", &PulseModule::call_due_ns,
           "Per call, by its submit index, the ns from its start until its "
           "answer is due")
      .def("bind_call", &PulseModule::bind_call,
           "This module with one call's answer bound, scheduled again; "
           "along a path, the window of the program it plays next",
           nb::arg("index"), nb::arg("values"), nb::arg("policy"),
           nb::arg("max_drives"), nb::arg("max_readouts"),
           nb::arg("readout_latency"), nb::arg("switch_penalty"),
           nb::arg("path") = nb::none())
      .def("window_bases", &PulseModule::window_bases,
           "The readouts and calls of the program before this window")
      .def("readout_keys", &PulseModule::readout_keys, nb::arg("entries"),
           "The kernel's number and iteration of each readout execution")
      .def("placeholders", &PulseModule::placeholders,
           "This module with unbound answers set to zero")
      .def("left_loops", &PulseModule::left_loops,
           "Each loop that is left at run time and runs out its budget: "
           "(budget, the trip counts of the loops around it)")
      .def("left_rounds", &PulseModule::left_rounds, nb::arg("path"),
           nb::call_guard<nb::gil_scoped_release>(),
           "On a path, by the kernel's readout numbers: (loop number, the "
           "iteration around it, rounds started, whether the loop was left)")
      .def("segment_boundaries", &PulseModule::segment_boundaries,
           "The variable and blocking waits that start new segments")
      .def("loop_timings", &PulseModule::loop_timings,
           "(trips, stated period or 0, first start, cycles between round "
           "starts, cycles a round spans, enclosing row or -1, file, line) "
           "of each scf.for, outer loops first")
      .def("timing_breaks", &PulseModule::timing_breaks,
           "The lines, the points where timing can move, one per kernel "
           "line, and the time reserved for each function's answers")
      .def("event_segments", &PulseModule::event_segments, nb::arg("syncs"),
           "The segment of each event, in the order the events are listed")
      .def("classical_calls", &PulseModule::classical_calls,
           "Every execution of a classical call, with its timing")
      .def("readout_drives", &PulseModule::readout_drives, nb::arg("path"),
           nb::call_guard<nb::gil_scoped_release>(),
           "Every readout on a path: (index, iteration, frequency Hz, "
           "amplitude, the frequency Hz its line's tone started at)")
      .def("drive_frames", &PulseModule::drive_frames, nb::arg("path"),
           nb::arg("outcome") = -1, nb::arg("unknown_tones") = false,
           nb::call_guard<nb::gil_scoped_release>(),
           "Every drive on a path with the frame it plays with, and the "
           "frame each line's tone ends in")
      .def(
          "expectation_stops",
          [](PulseModule &self, nb::object path) -> nb::object {
            if (path.is_none()) {
              std::vector<PulseModule::ExpectationStop> found;
              {
                nb::gil_scoped_release released;
                found = self.expectations();
              }
              return nb::cast(std::move(found));
            }
            auto entries = nb::cast<std::vector<std::vector<int64_t>>>(path);
            std::optional<PulseModule::Measurement> next;
            {
              nb::gil_scoped_release released;
              next = self.measurement_after(entries);
            }
            return nb::cast(std::move(next));
          },
          nb::arg("path").none(),
          "Of a program that takes expectations: with path None, (number, "
          "operator name, qudits, start cycles, readouts before) of each; "
          "else next_measurement on path, passing over them")
      .def("tones_on_branches", &PulseModule::tones_on_branches,
           nb::call_guard<nb::gil_scoped_release>(),
           "Whether a tone change lies in the arms of a branch")
      .def("next_measurement", &PulseModule::next_measurement,
           nb::call_guard<nb::gil_scoped_release>(),
           "The next measurement without an outcome on a path", nb::arg("path"))
      .def("operator_program", &PulseModule::operator_program,
           nb::call_guard<nb::gil_scoped_release>(),
           "The lowered Hamiltonian and collapse operators as data, with the "
           "drives evaluated at the given float arguments",
           nb::arg("arguments") = std::vector<double>{})
      .def("set_attributes", &PulseModule::set_attributes,
           nb::call_guard<nb::gil_scoped_release>(),
           "Merge an MLIR dictionary attribute into the module attributes, "
           "then another unless it is empty",
           nb::arg("dictionary"), nb::arg("then") = "")
      .def("param_names", &PulseModule::param_names,
           nb::call_guard<nb::gil_scoped_release>(), "Get parameter names")
      .def(
          "specialize",
          [](PulseModule &self, const std::vector<double> &f64,
             const std::vector<int64_t> &i64, const std::string &schedule,
             int64_t maxDrives, int64_t maxReadouts, int64_t readoutLatency,
             int64_t switchPenalty) {
            return self.specialize_shared(f64, i64, schedule, maxDrives,
                                          maxReadouts, readoutLatency,
                                          switchPenalty, {}, std::nullopt, "");
          },
          "Clone module, substitute parameters with constants, fold, "
          "schedule; shared once its arguments recur, while neither module "
          "changes in place",
          nb::arg("f64_args"), nb::arg("i64_args"),
          nb::arg("schedule") = "alap", nb::arg("max_drives") = 4,
          nb::arg("max_readouts") = 2, nb::arg("readout_latency") = 0,
          nb::arg("switch_penalty") = 0)
      // Separate from specialize, whose calls do not convert these.
      .def("specialize_placed", &PulseModule::specialize_shared,
           "specialize, with each runtime qudit (slot k) bound to carrier "
           "carriers[k] of a device with the given 0-1 frequency of every "
           "carrier (and readout frequency, else the 0-1 one); device (its "
           "fingerprint) is part of the key",
           nb::arg("f64_args"), nb::arg("i64_args"), nb::arg("schedule"),
           nb::arg("max_drives"), nb::arg("max_readouts"),
           nb::arg("readout_latency"), nb::arg("switch_penalty"),
           nb::arg("carriers"), nb::arg("frequencies").none(),
           nb::arg("device"),
           nb::arg("readout_frequencies").none() = nb::none())
      .def(
          "serialize",
          [](PulseModule &self) {
            std::tuple<std::string, std::string, bool, std::vector<std::string>>
                state;
            {
              nb::gil_scoped_release release;
              state = self.serialize();
            }
            auto &[module, source, runTime, rewrites] = state;
            return nb::make_tuple(nb::bytes(module.data(), module.size()),
                                  nb::bytes(source.data(), source.size()),
                                  runTime, rewrites);
          },
          "(module bytecode, source bytecode or b'', computes at run time, "
          "rewrites rerun on a binding): what PulseModuleBuilder.load takes")
      .def("specialized_cache", &PulseModule::specialized_cache,
           "(specialized modules kept, at most how many, at most how many "
           "ops in all); a non-negative argument sets that bound and empties "
           "the cache",
           nb::arg("entries") = -1, nb::arg("ops") = -1);

  nb::class_<PulseModuleBuilder>(m, "PulseModuleBuilder")
      .def(nb::init<>())
      .def("build_from_packed", &PulseModuleBuilder::build_from_packed,
           nb::call_guard<nb::gil_scoped_release>(),
           "Build an in-memory PulseModule from a packed int64 numpy buffer; "
           "qubit_freqs and readout_freqs give each qudit's 0-1 frequency "
           "and readout tone by index (the first qudit_count are recorded)",
           nb::arg("stream"), nb::arg("clock_ghz"), nb::arg("qudit_count"),
           nb::arg("qubit_freqs"),
           nb::arg("param_names") = std::vector<std::string>{},
           nb::arg("param_types") = std::vector<std::string>{},
           nb::arg("name") = "main", nb::arg("slot_count") = 0,
           nb::arg("readout_freqs").none() = nb::none())
      .def(
          "build_from_packed",
          [](PulseModuleBuilder &self,
             nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> stream,
             double clock_ghz, int64_t qudit_count,
             nb::ndarray<double, nb::ndim<1>, nb::c_contig> qubit_freqs,
             std::vector<std::string> param_names,
             std::vector<std::string> param_types, const std::string &name,
             int64_t slot_count,
             std::optional<nb::ndarray<const double, nb::ndim<1>, nb::c_contig>>
                 readout_freqs,
             std::vector<int64_t> lost_lines) {
            self.expectLost(std::move(lost_lines));
            nb::gil_scoped_release release;
            return self.build_from_packed(stream, clock_ghz, qudit_count,
                                          qubit_freqs, std::move(param_names),
                                          std::move(param_types), name,
                                          slot_count, readout_freqs);
          },
          "The same for a trace that failed: lost_lines are the ids of the "
          "lines and tones its failing operation was given. One that is an "
          "if's result whose arms leave different lines there is an error "
          "at that if, also when no record reads it",
          nb::arg("stream"), nb::arg("clock_ghz"), nb::arg("qudit_count"),
          nb::arg("qubit_freqs"), nb::arg("param_names"),
          nb::arg("param_types"), nb::arg("name"), nb::arg("slot_count"),
          nb::arg("readout_freqs").none(), nb::arg("lost_lines"))
      .def(
          "load",
          [](PulseModuleBuilder &self, nb::bytes module, nb::bytes source,
             bool runTime, const std::vector<std::string> &rewrites) {
            std::string moduleBytes(module.c_str(), module.size());
            std::string sourceBytes(source.c_str(), source.size());
            nb::gil_scoped_release release;
            return self.load(moduleBytes, sourceBytes, runTime, rewrites);
          },
          "Read a PulseModule from what PulseModule.serialize returned",
          nb::arg("module"), nb::arg("source"), nb::arg("run_time"),
          nb::arg("rewrites"))
      .def("read_module", &PulseModuleBuilder::read_module,
           "A module (assembly or bytecode) read once for load_callables, "
           "load_link_names, load_function and load_function_from, with each "
           "call of a definition it does not hold resolved",
           nb::arg("module"), nb::arg("definitions"), nb::arg("entry"),
           nb::arg("lines"))
      .def("swap_definitions", &PulseModuleBuilder::swap_definitions,
           "A copy of a module read_module read, with the calls of each "
           "definition of `changed` running the callee of its new text",
           nb::arg("held"), nb::arg("changed"), nb::arg("entry"),
           nb::arg("lines"), nb::arg("clock_ghz"))
      .def("held_calls", &PulseModuleBuilder::held_calls,
           "The functions the calls of a module read_module read run",
           nb::arg("held"))
      .def("held_here", &PulseModuleBuilder::held_here,
           "Whether a module read_module read is in the context a load of "
           "`module` reads into now",
           nb::arg("held"), nb::arg("module"))
      .def("load_link_names", &PulseModuleBuilder::load_link_names,
           "The names a module read_module read gives its links, by id",
           nb::arg("held"))
      .def("load_submissions", &PulseModuleBuilder::load_submissions,
           "Every submission of a module (assembly or bytecode): its function, "
           "the cycles its schedule gives it and the cycles its link takes",
           nb::arg("module"))
      .def("load_callables", &PulseModuleBuilder::load_callables,
           "The classical functions a module read_module read declares",
           nb::arg("held"))
      .def("load_function", &PulseModuleBuilder::load_function,
           "The scheduled function `entry` of a module read_module read, which "
           "it takes, as a module whose main takes the function's qudits as "
           "slots",
           nb::arg("held"), nb::arg("entry"), nb::arg("clock_ghz"),
           nb::arg("qudits"), nb::arg("latencies"), nb::arg("keys"),
           nb::arg("devices"))
      .def("load_function_from", &PulseModuleBuilder::load_function_from,
           "load_function of a copy of a module read_module read, which it "
           "keeps",
           nb::arg("held"), nb::arg("entry"), nb::arg("clock_ghz"),
           nb::arg("qudits"), nb::arg("latencies"), nb::arg("keys"),
           nb::arg("devices"));

  m.def(
      "build_stamp", [] { return std::string(cudaqPulseBuildStamp); },
      "A hash of the sources and LLVM this extension was built from");

  m.def(
      "shared_context_budget",
      [] {
        auto limits = SharedContextPool::budget();
        return std::make_tuple(limits.modules, limits.words);
      },
      "(modules, packed words) a shared MLIR context serves before it is "
      "retired, from CUDAQ_PULSE_CONTEXT_MAX_MODULES and "
      "CUDAQ_PULSE_CONTEXT_MAX_WORDS");
  m.def("shared_context_stats", &SharedContextPool::stats,
        "(contexts created, builders on the current context, its packed "
        "words)");
  m.def(
      "_compile_threads",
      [] {
        llvm::ThreadPoolInterface &pool = CompileThreads::pool();
        // (its threads, whether it runs on the pool) of a current context,
        // or (0, false) before the first.
        auto onPool = [&](const std::shared_ptr<mlir::MLIRContext> &context) {
          if (!context)
            return std::make_tuple(0u, false);
          return std::make_tuple(context->getNumThreads(),
                                 context->isMultithreadingEnabled() &&
                                     &context->getThreadPool() == &pool);
        };
        return std::make_tuple(pool.getMaxConcurrency(),
                               onPool(SharedContextPool::current()),
                               onPool(SimulationContextPool::current()));
      },
      "(threads of the process's compile pool, then for the current shared "
      "context and the current context of the programs that take "
      "expectations: (its threads, whether it runs on the pool), (0, False) "
      "before the first), for the tests");
  m.def(
      "_tone_pulses",
      [](int64_t clock_period_fs, double native_hz,
         const std::vector<std::tuple<std::string, double, int64_t>> &steps) {
        // The tone-state core of cudaq-pulse/Analysis/ToneChanges.h on one
        // tone, for its tests: (op, value, count) steps, where a change op
        // adds its change `count` times to the pending ones, "power" raises
        // the pending changes to `count`, and "pulse" starts a pulse at
        // cycle `count` and lists (frequency_hz, phase_rad) there.
        pulse::TurnGrid grid(clock_period_fs, 1);
        pulse::ToneFrequency native = pulse::ToneFrequency::ofHertz(native_hz);
        pulse::ToneAtPulse state = pulse::ToneAtPulse::reset(native);
        pulse::ToneChange pending;
        int64_t previous = 0;
        std::vector<std::tuple<double, double>> pulses;
        for (const auto &[op, value, count] : steps) {
          pulse::ToneChange change;
          if (op == "pulse") {
            state = state.atPulse(count - previous, pending, native, grid);
            previous = count;
            pending = {};
            pulses.emplace_back(state.frequency.hertz(),
                                grid.radians(state.phase));
            continue;
          }
          if (op == "power") {
            pending = pending.power(count);
            continue;
          }
          if (op == "shift_phase")
            change = pulse::ToneChange::shiftPhase(grid.value(value));
          else if (op == "set_phase")
            change = pulse::ToneChange::setPhase(grid.value(value));
          else if (op == "shift_frequency")
            change = pulse::ToneChange::shiftFrequency(value);
          else if (op == "set_frequency")
            change = pulse::ToneChange::setFrequency(value);
          else
            throw nb::value_error(("no tone step " + op).c_str());
          pending.then(change.power(count));
        }
        return pulses;
      },
      nb::arg("clock_period_fs"), nb::arg("native_hz"), nb::arg("steps"),
      "(frequency_hz, phase_rad) of one tone at each pulse of `steps`");
  m.def(
      "_canonical_pattern_audit",
      [](std::vector<std::string> held) {
        // Every dialect of the registry loaded, so that every pattern a
        // module can meet is in the set.
        mlir::MLIRContext context(makeRegistry(),
                                  mlir::MLIRContext::Threading::DISABLED);
        context.loadAllAvailableDialects();
        mlir::RewritePatternSet all = allCanonicalPatterns(&context);
        llvm::StringSet<> keys;
        for (const std::unique_ptr<mlir::RewritePattern> &pattern :
             all.getNativePatterns())
          keys.insert(patternKey(*pattern));
        std::vector<std::string> unused;
        for (const auto &entry : undeclaredMakes())
          if (!keys.contains(entry.getKey()))
            unused.push_back(entry.getKey().str());
        std::sort(unused.begin(), unused.end());
        nb::dict audit;
        audit["patterns"] = all.getNativePatterns().size();
        audit["unlisted"] = unlistedPatterns(all);
        audit["unused_entries"] = unused;
        llvm::StringSet<> names;
        for (const std::string &name : held)
          names.insert(name);
        mlir::RewritePatternSet reached =
            reachablePatterns(&context, std::move(all), names);
        std::vector<std::string> kept;
        for (const std::unique_ptr<mlir::RewritePattern> &pattern :
             reached.getNativePatterns())
          kept.push_back(patternKey(*pattern));
        audit["kept"] = kept;
        return audit;
      },
      nb::arg("held") = std::vector<std::string>(),
      "For tests: the canonicalization patterns of every dialect (count), "
      "those that declare no ops they make and are not listed in "
      "bindings.cpp's undeclaredMakes() (unlisted), the entries there that "
      "match no pattern (unused_entries), and how many patterns a module "
      "holding the ops `held` keeps (kept, as root|name).");
  m.def("verifies_everything", &verifyEverything,
        "Whether CUDAQ_PULSE_VERIFY=1 asks for the verifications that only "
        "catch a bug of the compiler itself");

  // CUDA-Q QEC's simulation decoder functions (those a CUDA-Q kernel on a
  // simulator calls, from cudaq-qec 0.6.0) throw C++ exceptions for an
  // unconfigured decoder or a wrong size, which must not unwind through
  // ctypes: they are called here, by address, and raised as RuntimeError.
  m.def(
      "decoder_reset",
      [](std::uintptr_t address, std::uint64_t decoder_id) {
        auto fn = reinterpret_cast<void (*)(std::uint64_t)>(address);
        guardedDecoderCall([&] { fn(decoder_id); });
      },
      nb::arg("address"), nb::arg("decoder_id"),
      "Call cudaq::qec::decoding::simulation::reset_decoder at address");
  m.def(
      "decoder_enqueue",
      [](std::uintptr_t address, std::uint64_t decoder_id,
         const nb::bytes &syndromes, std::uint64_t tag) {
        auto fn = reinterpret_cast<void (*)(std::uint64_t, DecoderBits,
                                            std::uint64_t)>(address);
        std::vector<std::uint8_t> bits(
            reinterpret_cast<const std::uint8_t *>(syndromes.c_str()),
            reinterpret_cast<const std::uint8_t *>(syndromes.c_str()) +
                syndromes.size());
        guardedDecoderCall(
            [&] { fn(decoder_id, {bits.data(), bits.size()}, tag); });
      },
      nb::arg("address"), nb::arg("decoder_id"), nb::arg("syndromes"),
      nb::arg("tag"),
      "Call simulation_enqueue_syndromes at address, one byte per syndrome "
      "bit");
  m.def(
      "decoder_get",
      [](std::uintptr_t address, std::uint64_t decoder_id, std::uint64_t count,
         bool reset) {
        auto fn = reinterpret_cast<void (*)(std::uint64_t, DecoderBits, bool)>(
            address);
        std::vector<std::uint8_t> bits(count, 0);
        guardedDecoderCall(
            [&] { fn(decoder_id, {bits.data(), bits.size()}, reset); });
        return nb::bytes(reinterpret_cast<const char *>(bits.data()),
                         bits.size());
      },
      nb::arg("address"), nb::arg("decoder_id"), nb::arg("count"),
      nb::arg("reset"),
      "Call simulation_get_corrections at address; the corrections, one byte "
      "per bit");
  // The two cudaq-qec 0.9.0 added.
  m.def(
      "decoder_enqueue_mapped",
      [](std::uintptr_t address, std::uint64_t decoder_id,
         const nb::bytes &syndromes, std::uint64_t tag, std::uint64_t mapping) {
        auto fn = reinterpret_cast<void (*)(
            std::uint64_t, DecoderBits, std::uint64_t, std::uint64_t)>(address);
        std::vector<std::uint8_t> bits(
            reinterpret_cast<const std::uint8_t *>(syndromes.c_str()),
            reinterpret_cast<const std::uint8_t *>(syndromes.c_str()) +
                syndromes.size());
        guardedDecoderCall(
            [&] { fn(decoder_id, {bits.data(), bits.size()}, tag, mapping); });
      },
      nb::arg("address"), nb::arg("decoder_id"), nb::arg("syndromes"),
      nb::arg("tag"), nb::arg("mapping"),
      "Call simulation_enqueue_syndromes_mapped at address, one byte per "
      "syndrome bit");
  m.def(
      "decoder_get_logical",
      [](std::uintptr_t address, std::uint64_t decoder_id, std::uint64_t first,
         std::uint64_t count, bool reset) {
        auto fn = reinterpret_cast<void (*)(std::uint64_t, std::uint64_t,
                                            DecoderBits, bool)>(address);
        std::vector<std::uint8_t> bits(count, 0);
        guardedDecoderCall(
            [&] { fn(decoder_id, first, {bits.data(), bits.size()}, reset); });
        return nb::bytes(reinterpret_cast<const char *>(bits.data()),
                         bits.size());
      },
      nb::arg("address"), nb::arg("decoder_id"), nb::arg("first"),
      nb::arg("count"), nb::arg("reset"),
      "Call simulation_get_logical_measurements at address; the logical "
      "measurements, one byte per bit");

  cudaq_pulse::loadLengthInference();
  if (!cudaq_pulse::bindLineTable(m.ptr(), &PulseModule::readModule))
    throw nb::python_error();
  m.def(
      "infer_list_lengths",
      [](nb::handle function, nb::handle names, nb::handle lengths,
         nb::handle positions, Py_ssize_t result_count) {
        PyObject *found = cudaq_pulse::inferListLengths(
            function.ptr(), names.ptr(), lengths.ptr(), positions.ptr(),
            result_count);
        if (!found)
          throw nb::python_error();
        return nb::steal(found);
      },
      nb::arg("function"), nb::arg("names"), nb::arg("lengths"),
      nb::arg("positions"), nb::arg("result_count"),
      nb::sig(
          "def infer_list_lengths(function: object, names: tuple[str, ...], "
          "lengths: dict[str, int], positions: tuple[int, ...], "
          "result_count: int) -> tuple[int, ...] | None"),
      "The lengths of the list results at positions, for list inputs of the "
      "given lengths, read from the body's bytecode; None for a body outside "
      "what this follows (classical._infer then decides)");

  m.def(
      "evaluate_callback",
      [](int32_t kind, const std::vector<double> &params,
         const std::vector<double> &times) {
        std::vector<double> values;
        values.reserve(times.size());
        for (double time : times) {
          double value = 0.0;
          if (cudaq_pulse::evaluateCallback(kind, params.data(), params.size(),
                                            time, value))
            throw std::invalid_argument("invalid waveform callback");
          values.push_back(value);
        }
        return values;
      },
      nb::call_guard<nb::gil_scoped_release>(),
      "Evaluate a drive-envelope callback at the given times (ns)",
      nb::arg("kind"), nb::arg("params"), nb::arg("times"));

  m.def(
      "sample_envelope",
      [](int32_t kind, const std::vector<double> &params, size_t count,
         double rate, double at) {
        if (params.size() < cudaq_pulse::kWaveformHeader)
          throw std::invalid_argument("too few envelope parameters");
        std::pair<std::vector<double>, std::vector<double>> parts;
        auto &[real, imaginary] = parts;
        real.resize(count);
        imaginary.resize(count);
        for (size_t k = 0; k < count; ++k)
          if (cudaq_pulse::evaluateEnvelope(
                  kind, params.data(), cudaq_pulse::kWaveformHeader,
                  params.size(), (static_cast<double>(k) + at) / rate, real[k],
                  imaginary[k]))
            throw std::invalid_argument("unknown envelope kind");
        return parts;
      },
      nb::call_guard<nb::gil_scoped_release>(),
      "The real and imaginary parts of an envelope (a callback's kind and "
      "parameters) at count times (k + at) / rate from its start: at 0, "
      "each sample's start; at 0.5, its middle",
      nb::arg("kind"), nb::arg("params"), nb::arg("count"), nb::arg("rate"),
      nb::arg("at") = 0.0,
      nb::sig("def sample_envelope(kind: int, params: Sequence[float], count: "
              "int, rate: float, at: float = 0.0) -> tuple[list[float], "
              "list[float]]"));

  m.def(
      "identity_keys",
      [](nb::dict mapping, nb::handle first, nb::handle second) {
        PyObject *key = nullptr;
        PyObject *value = nullptr;
        PyObject *firstKey = nullptr;
        PyObject *secondKey = nullptr;
        Py_ssize_t pos = 0;
        while (PyDict_Next(mapping.ptr(), &pos, &key, &value)) {
          if (!firstKey && value == first.ptr()) {
            firstKey = key;
            if (secondKey)
              break;
          } else if (!secondKey && value == second.ptr()) {
            secondKey = key;
            if (firstKey)
              break;
          }
        }
        auto keyOrNone = [](PyObject *found) -> nb::object {
          return found ? nb::borrow(found) : nb::none();
        };
        return nb::make_tuple(keyOrNone(firstKey), keyOrNone(secondKey));
      },
      "(the first key whose value is first, the first other key whose value "
      "is second), by identity, None where there is none; the tracer's scan "
      "of a kernel's locals",
      nb::arg("mapping"), nb::arg("first"), nb::arg("second"));

  m.def("identity_key", &identityKey,
        "a key a set's lookup finds only where the set holds target itself; "
        "a kernel guard's check of a set's members that hold a zero",
        nb::arg("target"));

  m.def(
      "same_buffers",
      [](nb::handle a, nb::handle b) { return sameBuffers(a.ptr(), b.ptr()); },
      "whether a and its copy b, of one type, export buffers of the same "
      "shape, item format and bytes, read in place; a kernel guard's check "
      "of a float or complex numpy array (false: it cannot tell)",
      nb::arg("a"), nb::arg("b"));

  makeIdentityKeyType();
  makeKeptSetTypes();
  m.def("kept_set", &keptSet,
        "what a kernel guard keeps of the set or frozenset copy, built once: "
        "order, its members in the order of the set it was copied from; "
        "plain, a frozenset of those that hold no zero; zeros, a dict of "
        "each that does to itself; keys, identity keys of those or ()",
        nb::arg("copy"), nb::arg("order"), nb::arg("plain"), nb::arg("zeros"),
        nb::arg("keys"));
  m.def("guard_copy", &guardCopy,
        "what a kernel guard keeps of a container, made in one pass: "
        "(copy,) when it holds no zero, (copy, reached, kept) when it does, "
        "None for a container of another type; plain tells a tuple "
        "subclass that is a plain one (a namedtuple); hooks, (leaf_kind, "
        "deepcopy, leaf_zeros, keep_sets, dispatch_table), takes any other "
        "object, or "
        "without them it is None too",
        nb::arg("value"), nb::arg("plain"), nb::arg("hooks") = nb::none());
  m.def("kept_sets", &keptSets,
        "the kept sets of a copy, found by the set each is of; same_objects' "
        "tables",
        nb::arg("sets"));

  gObjectNew =
      reinterpret_cast<newfunc>(PyType_GetSlot(&PyBaseObject_Type, Py_tp_new));
  gCouplingLinesKey = PyUnicode_InternFromString("coupling_lines");
  gPlainKey = PyUnicode_InternFromString("_plain");
  gNoArgs = PyTuple_New(0);
  gMroKey = PyUnicode_InternFromString("__mro__");
  gNewKey = PyUnicode_InternFromString("__new__");
  // Named by the module's name, which __module__ is (stubgen reads it).
  nb::object moduleName = nb::steal(PyModule_GetNameObject(m.ptr()));
  if (!moduleName)
    throw nb::python_error();
  PyObject *controllerNewFunction =
      PyCFunction_NewEx(&gControllerNewDef, nullptr, moduleName.ptr());
  if (!gObjectNew || !gCouplingLinesKey || !gPlainKey || !gNoArgs || !gMroKey ||
      !gNewKey || !controllerNewFunction)
    throw nb::python_error();
  m.attr("controller_new") = nb::steal(controllerNewFunction);
  PyObject *sameObjectsFunction =
      PyCFunction_NewEx(&gSameObjectsDef, nullptr, moduleName.ptr());
  if (!sameObjectsFunction)
    throw nb::python_error();
  m.attr("same_objects") = nb::steal(sameObjectsFunction);
  m.def("take_coupling_lines", &takeCouplingLines,
        nb::sig("def take_coupling_lines(cls: type) -> None"),
        "Record Controller, whose __new__ (controller_new) takes "
        "coupling_lines=.",
        nb::arg("cls"));
  m.def("take_coupling_lines_init", &takeCouplingLinesInit,
        nb::sig("def take_coupling_lines_init(cls: type) -> None"),
        "Give Controller the __init__ that takes coupling_lines=.",
        nb::arg("cls"));

  m.def("freeze_type", &freezeType,
        nb::sig("def freeze_type(cls: type) -> None"),
        "Make cls immutable, as built-in types are: setting or deleting its "
        "attributes raises TypeError. Its mutable bases are made immutable "
        "first",
        nb::arg("cls"));

  nb::class_<JITModule>(m, "JITModule")
      .def("lookup", &JITModule::lookup,
           nb::call_guard<nb::gil_scoped_release>(),
           "Return the address of a JIT-compiled symbol", nb::arg("name"));

  nb::class_<MLIRPipeline>(m, "MLIRPipeline")
      .def(nb::init<>())
      .def("jit_pulse", &MLIRPipeline::jit_pulse,
           nb::call_guard<nb::gil_scoped_release>(),
           "Lower pulse MLIR and JIT-compile it in-process",
           nb::arg("pulse_mlir"), nb::arg("shared_libs"))
      .def("jit_llvm_dialect", &MLIRPipeline::jit_llvm_dialect,
           nb::call_guard<nb::gil_scoped_release>(),
           "JIT-compile an LLVM-dialect MLIR module in-process",
           nb::arg("mlir_text"), nb::arg("shared_libs"))
      .def("run_pulse_to_qop", &MLIRPipeline::run_pulse_to_qop,
           nb::call_guard<nb::gil_scoped_release>(),
           "Run pulse-to-qop pass only")
      .def("run_qop_to_cudm", &MLIRPipeline::run_qop_to_cudm,
           nb::call_guard<nb::gil_scoped_release>(),
           "Run qop-to-cudm pass only")
      .def("parse_to_module", &MLIRPipeline::parse_to_module,
           nb::call_guard<nb::gil_scoped_release>(),
           "Parse MLIR text into a PulseModule");
}

#endif // PULSE_BINDINGS_COUPLED
