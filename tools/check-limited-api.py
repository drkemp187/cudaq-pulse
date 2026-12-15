#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the native extension compiles against the limited Python API.

Usage:
    python tools/check-limited-api.py BUILD_DIR

The wheels build the extension against the full C API, one per CPython,
but its sources keep a form for the limited API (``Py_LIMITED_API``, which
hides the C API's macros and internals, such as ``PyList_SET_ITEM``), so
that a stable-ABI build of it stays possible. Nothing else builds that
form, so code that breaks it passes every other job. This
compiles the extension's own sources (``core/mlir/bindings``) with the
commands BUILD_DIR's ninja build runs, plus ``-fsyntax-only`` and
``Py_LIMITED_API`` set to the oldest CPython of pyproject.toml's
``requires-python`` (``>=3.12`` is ``0x030C0000``), and exits 1 if one
fails; the same for the walk's extension (``core/walk``). BUILD_DIR must
be a GIL build: a free-threaded CPython has no limited API before 3.15.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (sources, target): each extension's own sources.
EXTENSIONS = (
    (ROOT / "core" / "mlir" / "bindings", "_cudaq_pulse_native.dir"),
    (ROOT / "core" / "walk", "_walk_native.dir"),
)
# Flags that write files: a syntax check writes none.
_WITH_VALUE = {"-o", "-MF", "-MT", "-MQ"}
_ALONE = {"-c", "-MD", "-MMD"}


def limited_api() -> str:
    """``Py_LIMITED_API`` for pyproject.toml's oldest CPython (``requires-python``)."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        floor = tomllib.load(f)["project"]["requires-python"]
    match = re.fullmatch(r">=\s*3\.(\d+)", floor.strip())
    if not match:
        raise SystemExit(f"error: requires-python {floor!r} is not >=3.X")
    return f"0x03{int(match[1]):02X}0000"


def syntax_check(command: list[str], define: str) -> list[str]:
    """*command*, which compiles one source, as a syntax check with *define*."""
    out: list[str] = []
    skip = False
    for arg in command:
        if skip:
            skip = False
        elif arg in _WITH_VALUE:
            skip = True
        elif arg not in _ALONE and not arg.startswith(("-o", "-MF", "-MT", "-MQ")):
            out.append(arg)
    return [*out, "-fsyntax-only", f"-DPy_LIMITED_API={define}"]


def commands(build: Path, sources: Path, target: str) -> list[tuple[str, list[str]]]:
    """(source, command) for each of an extension's own sources."""
    compdb = subprocess.run(
        ["ninja", "-C", str(build), "-t", "compdb"], capture_output=True, text=True, check=True
    ).stdout
    found = []
    for entry in json.loads(compdb):
        source = Path(entry["directory"], entry["file"]).resolve()
        if source.parent != sources or target not in entry.get("output", entry["command"]):
            continue
        command = entry.get("arguments") or shlex.split(entry["command"])
        found.append((source.name, command))
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build", type=Path, help="a configured CMake build directory (ninja)")
    args = parser.parse_args()
    cache_file = args.build / "CMakeCache.txt"
    if not cache_file.is_file():
        print(
            f"error: {args.build} is not a configured CMake build directory "
            "(no CMakeCache.txt); run cmake --preset dev first",
            file=sys.stderr,
        )
        return 2
    cache = cache_file.read_text()
    if re.search(r"^CUDAQ_PULSE_FREE_THREADED:BOOL=ON$", cache, re.MULTILINE):
        print(f"error: {args.build} is a free-threaded build", file=sys.stderr)
        return 1
    define = limited_api()
    found = []
    for sources, target in EXTENSIONS:
        own = commands(args.build, sources, target)
        if not own:
            print(f"error: {args.build} compiles no source of {sources}", file=sys.stderr)
            return 1
        found += own

    def run(item: tuple[str, list[str]]) -> tuple[str, subprocess.CompletedProcess[str]]:
        name, command = item
        return name, subprocess.run(
            syntax_check(command, define), capture_output=True, text=True, cwd=args.build
        )

    with ThreadPoolExecutor() as pool:
        results = list(pool.map(run, found))
    failed = [name for name, result in results if result.returncode != 0]
    for name, result in results:
        if result.returncode != 0:
            print(f"error: {name} does not compile with Py_LIMITED_API={define}:", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
    if failed:
        return 1
    print(f"{len(found)} sources compile with Py_LIMITED_API={define}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
