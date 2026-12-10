#!/usr/bin/env python3
"""drynet.py — Python handoff layer for the multi-layer drying-net scan.

The compute side is the native Rust kernel in `artifacts/libdrynet.so`
(built from `src/lib.rs`). This module provides, without any third-party
dependency:

  * an exact ctypes ABI binding to the kernel, with struct-size checks;
  * a pure-Python *reference interpreter* that iterates every cell of
  every layer (it is both the correctness oracle and the benchmark
  baseline);
  * packing of the two real caller layouts (row-major / contiguous and
  strided / leading-dimension with padding) into the single kernel
  descriptor ABI;
  * the shift-handoff policy: release (放行) / retain (留置) / retest
  (待重测) driven by the kernel's effective findings and each layer's
  current calibration authority, with a per-run audit of *which*
  calibration version each result was derived from.

Cell model (shared with the kernel)
-----------------------------------
`flags[idx]` bit0 = structurally working cell, bit1 = a reading is
present. A cell is a *valid measurement* iff `flags & 3 == 3`. Temperatures
are i32 and may be negative; `i32::MIN` is real data, not a sentinel.

Adjacency is the unified 4-neighbourhood evaluated once per undirected
pair, with the guards:
  * right  neighbour only if `c + 1 < cols`   (a row-end hole can never
    wrap into the next row or the next layer);
  * down   neighbour only if `r + 1 < rows`;
and only between two valid measurements, within the *same* layer.
Differences are i64 so i32 extremes never overflow.

Result selection: maximum |ΔT| across valid pairs; ties broken by the
lexicographically smallest geometry-ordinal pair `(a, b)` with `a < b`;
the selected grid cell is `a`. Geometry ordinals (`base + r*cols + c`)
are identical for both physical layouts, so results are layout
independent.
"""

from __future__ import annotations

import ctypes
import os
from array import array
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------- ABI

NONE: int = 0xFFFFFFFFFFFFFFFF  # u64 sentinel for "no selected cell"

FLAG_WORKING = 0x01
FLAG_READING = 0x02
FLAG_VALID = FLAG_WORKING | FLAG_READING

I32_MIN = -(2 ** 31)
I32_MAX = 2 ** 31 - 1

I32 = ctypes.c_int32
U8 = ctypes.c_uint8


class DryLayerC(ctypes.Structure):
    _fields_ = [
        ("temps", ctypes.POINTER(I32)),
        ("flags", ctypes.POINTER(U8)),
        ("offset", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("stride", ctypes.c_uint32),
        ("cal_version", ctypes.c_uint64),
    ]


class LayerOutC(ctypes.Structure):
    _fields_ = [
        ("max_absdiff", ctypes.c_int64),
        ("sel_cell", ctypes.c_uint64),
        ("sel_a", ctypes.c_uint64),
        ("sel_b", ctypes.c_uint64),
        ("valid_count", ctypes.c_uint64),
        ("has_pair", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("cal_version", ctypes.c_uint64),
    ]


class GlobalOutC(ctypes.Structure):
    _fields_ = [
        ("max_absdiff", ctypes.c_int64),
        ("sel_cell", ctypes.c_uint64),
        ("sel_a", ctypes.c_uint64),
        ("sel_b", ctypes.c_uint64),
        ("valid_count", ctypes.c_uint64),
        ("has_pair", ctypes.c_int32),
        ("layers", ctypes.c_uint32),
    ]


def _default_lib_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "artifacts", "libdrynet.so"),
        os.path.join(here, "libdrynet.so"),
    ):
        if os.path.exists(cand):
            return cand
    return os.path.join(here, "artifacts", "libdrynet.so")


class Kernel:
    """Bound native kernel. Verifies the struct ABI against the library."""

    def __init__(self, path: Optional[str] = None):
        self.path = os.path.abspath(path or _default_lib_path())
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"native kernel not found at {self.path!r}; build it with "
                f"`rustc --crate-type cdylib ... src/lib.rs -o artifacts/libdrynet.so`"
            )
        self.lib = ctypes.CDLL(self.path)

        self.lib.drynet_kernel_version.restype = ctypes.c_uint32
        self.lib.drynet_kernel_version.argtypes = []
        self.version = int(self.lib.drynet_kernel_version())

        self.lib.drynet_sizes.restype = None
        self.lib.drynet_sizes.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        sizes = (ctypes.c_uint64 * 6)()
        self.lib.drynet_sizes(sizes)
        # (sizeof DryLayerC, LayerOutC, GlobalOutC, aligns...)
        expect = (
            ctypes.sizeof(DryLayerC),
            ctypes.sizeof(LayerOutC),
            ctypes.sizeof(GlobalOutC),
            ctypes.alignment(DryLayerC),
            ctypes.alignment(LayerOutC),
            ctypes.alignment(GlobalOutC),
        )
        got = tuple(int(x) for x in sizes)
        if got != expect:
            raise RuntimeError(f"ABI mismatch: python sizes {expect} != kernel {got}")

        self.lib.drynet_scan.restype = ctypes.c_uint64
        self.lib.drynet_scan.argtypes = [
            ctypes.POINTER(DryLayerC),
            ctypes.c_uint32,
            ctypes.POINTER(LayerOutC),
            ctypes.POINTER(GlobalOutC),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]


# -------------------------------------------------------------- layer spec


@dataclass
class LayerSpec:
    """One drying-net layer, in *physical* (possibly padded) form.

    `temps` and `flags` have length `rows * stride`. Padding cells may hold
    any value; they are skipped by both the kernel and the reference.
    """

    rows: int
    cols: int
    stride: int
    temps: Sequence[int]
    flags: Sequence[int]
    cal_version: int = 0
    layer_id: int = 0

    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if self.stride < self.cols:
            raise ValueError("stride must be >= cols")
        need = self.rows * self.stride
        if len(self.temps) < need:
            raise ValueError(f"temps needs {need} elements, got {len(self.temps)}")
        if len(self.flags) < need:
            raise ValueError(f"flags needs {need} elements, got {len(self.flags)}")

    @property
    def logical_cells(self) -> int:
        return self.rows * self.cols

    @property
    def physical_cells(self) -> int:
        return self.rows * self.stride

    @property
    def is_contiguous(self) -> bool:
        return self.stride == self.cols


def make_layer(
    rows: int,
    cols: int,
    logical_temps: Sequence[int],
    working: Sequence[bool | int],
    reading: Sequence[bool | int],
    cal_version: int = 0,
    layer_id: int = 0,
    pad: int = 0,
) -> LayerSpec:
    """Build a LayerSpec from *logical* (rows x cols) data.

    `pad` extra columns of physical padding are inserted after each logical
    row; padding cells get temp 0 / flags 0 (never read). With `pad == 0`
    the layer is the row-major/contiguous layout.
    """
    if len(logical_temps) != rows * cols:
        raise ValueError("logical_temps length must be rows*cols")
    if len(working) != rows * cols or len(reading) != rows * cols:
        raise ValueError("working/reading length must be rows*cols")
    stride = cols + pad
    temps = array("i", bytes(4 * rows * stride))  # zero padding
    flags = bytearray(rows * stride)
    for r in range(rows):
        for c in range(cols):
            src = r * cols + c
            dst = r * stride + c
            temps[dst] = int(logical_temps[src])
            flags[dst] = (
                (FLAG_WORKING if working[src] else 0)
                | (FLAG_READING if reading[src] else 0)
            )
    return LayerSpec(
        rows=rows,
        cols=cols,
        stride=stride,
        temps=temps,
        flags=flags,
        cal_version=cal_version,
        layer_id=layer_id,
    )


# ----------------------------------------------------------- reference scan


def reference_scan(specs: Sequence[LayerSpec], want_valid: bool = True) -> dict:
    """Pure-Python oracle: iterate every cell of every layer.

    Deliberately a flat per-cell interpreter loop; it is the baseline the
    native kernel is measured against, and the source of truth for the
    valid-measurement list, the maximum |ΔT| and the tie-selected cell.
    """
    out_layers = []
    base = 0
    valid: List[int] = []

    g = {"max": 0, "a": NONE, "b": NONE, "has": False, "valid": 0}

    for spec in specs:
        rows, cols, stride = spec.rows, spec.cols, spec.stride
        temps, flags = spec.temps, spec.flags
        lmax, lsa, lsb, lhas, lvalid = 0, NONE, NONE, False, 0

        for r in range(rows):
            row_base = r * stride
            for c in range(cols):
                idx = row_base + c
                if (flags[idx] & FLAG_VALID) != FLAG_VALID:
                    continue
                ord_ = base + r * cols + c
                lvalid += 1
                if want_valid:
                    valid.append(ord_)
                t = int(temps[idx])

                # right neighbour: c+1<cols guard blocks row/layer wrap
                if c + 1 < cols:
                    j = idx + 1
                    if (flags[j] & FLAG_VALID) == FLAG_VALID:
                        t2 = int(temps[j])
                        d = t - t2 if t >= t2 else t2 - t
                        a, b = ord_, ord_ + 1
                        if not lhas or d > lmax or (d == lmax and (a, b) < (lsa, lsb)):
                            lmax, lsa, lsb, lhas = d, a, b, True

                # down neighbour: r+1<rows guard
                if r + 1 < rows:
                    j = idx + stride
                    if (flags[j] & FLAG_VALID) == FLAG_VALID:
                        t2 = int(temps[j])
                        d = t - t2 if t >= t2 else t2 - t
                        a, b = ord_, ord_ + cols
                        if not lhas or d > lmax or (d == lmax and (a, b) < (lsa, lsb)):
                            lmax, lsa, lsb, lhas = d, a, b, True

        out_layers.append(
            {
                "max_absdiff": lmax,
                "sel_cell": lsa if lhas else NONE,
                "sel_a": lsa,
                "sel_b": lsb,
                "valid_count": lvalid,
                "has_pair": 1 if lhas else 0,
                "cal_version": spec.cal_version,
            }
        )
        g["valid"] += lvalid
        if lhas and (
            not g["has"]
            or lmax > g["max"]
            or (lmax == g["max"] and (lsa, lsb) < (g["a"], g["b"]))
        ):
            g["max"], g["a"], g["b"], g["has"] = lmax, lsa, lsb, True
        base += rows * cols

    glob = {
        "max_absdiff": g["max"],
        "sel_cell": g["a"] if g["has"] else NONE,
        "sel_a": g["a"],
        "sel_b": g["b"],
        "valid_count": g["valid"],
        "has_pair": 1 if g["has"] else 0,
        "layers": len(specs),
    }
    res = {"layers": out_layers, "global": glob, "layout": _layout_of(specs)}
    if want_valid:
        res["valid"] = valid
    return res


# --------------------------------------------------------------- packing


def _layout_of(specs: Sequence[LayerSpec]) -> str:
    contig = sum(1 for s in specs if s.is_contiguous)
    if contig == len(specs):
        return "row_major"
    if contig == 0:
        return "strided"
    return "mixed"


def pack_and_scan(
    kernel: Kernel,
    specs: Sequence[LayerSpec],
    want_valid: bool = True,
    return_kept_alive: bool = False,
) -> dict:
    """Regularise the caller buffers and call the native kernel once.

    This is the *whole* native call path: concatenating the per-layer
    physical arrays into shared contiguous buffers, building the layer
    descriptor array, invoking the kernel, and reading outputs back. The
    concatenation + descriptor build is what "regularising the call
    buffer" means and is included in benchmark timing.

    The shared temp/flag buffers are a single allocation each; per-layer
    `offset` is the element index of that layer's physical start.
    """
    assert array("i").itemsize == 4, "array('i') must be 32-bit on this platform"

    n = len(specs)
    total = sum(s.physical_cells for s in specs)
    if total > 0xFFFFFFFF:
        raise ValueError("total physical cells exceeds u32 offset range")

    temps_big = array("i")
    flags_big = bytearray()
    for s in specs:
        temps_big.extend(s.temps[: s.physical_cells])
        flags_big.extend(s.flags[: s.physical_cells])
    # guarantee at least one element so from_buffer/pointers are valid
    if total == 0:
        temps_big = array("i", [0])
        flags_big = bytearray(1)

    temps_c = (I32 * len(temps_big)).from_buffer(temps_big)
    flags_c = (U8 * len(flags_big)).from_buffer(flags_big)

    descs = (DryLayerC * n)()
    off = 0
    for i, s in enumerate(specs):
        d = descs[i]
        d.temps = ctypes.cast(temps_c, ctypes.POINTER(I32))
        d.flags = ctypes.cast(flags_c, ctypes.POINTER(U8))
        d.offset = off
        d.rows = s.rows
        d.cols = s.cols
        d.stride = s.stride
        d.cal_version = s.cal_version & 0xFFFFFFFFFFFFFFFF
        off += s.physical_cells

    lo = (LayerOutC * n)()
    go = GlobalOutC()

    if want_valid:
        cap = sum(s.logical_cells for s in specs)
        vo = (ctypes.c_uint64 * max(cap, 1))()
        vptr = vo
        vcap = cap
    else:
        vo = None
        vptr = ctypes.cast(None, ctypes.POINTER(ctypes.c_uint64))
        vcap = 0

    total_valid = int(kernel.lib.drynet_scan(descs, n, lo, ctypes.byref(go), vptr, vcap))

    out_layers = []
    for i in range(n):
        o = lo[i]
        out_layers.append(
            {
                "max_absdiff": int(o.max_absdiff),
                "sel_cell": int(o.sel_cell),
                "sel_a": int(o.sel_a),
                "sel_b": int(o.sel_b),
                "valid_count": int(o.valid_count),
                "has_pair": int(o.has_pair),
                "cal_version": int(o.cal_version),
            }
        )
    glob = {
        "max_absdiff": int(go.max_absdiff),
        "sel_cell": int(go.sel_cell),
        "sel_a": int(go.sel_a),
        "sel_b": int(go.sel_b),
        "valid_count": int(go.valid_count),
        "has_pair": int(go.has_pair),
        "layers": int(go.layers),
    }
    res = {
        "layers": out_layers,
        "global": glob,
        "layout": _layout_of(specs),
        "kernel_version": kernel.version,
        "total_valid_returned": total_valid,
    }
    if want_valid:
        if total_valid > cap:
            # Should not happen: cap is the upper bound (logical cell count).
            raise RuntimeError(f"valid count {total_valid} exceeded capacity {cap}")
        # Fast extraction: one bulk copy of the u64 ordinals into a typed
        # array (avoids a per-element Python int object for every cell).
        varr = array("Q")
        if total_valid:
            varr.frombytes(ctypes.string_at(vo, total_valid * 8))
        res["valid"] = varr
    if return_kept_alive:
        # keep buffer references alive alongside the result
        res["_alive"] = (temps_big, flags_big, temps_c, flags_c, descs, lo, go, vo)
    return res


def native_scan(kernel: Kernel, specs: Sequence[LayerSpec], want_valid: bool = True) -> dict:
    return pack_and_scan(kernel, specs, want_valid=want_valid)


# ------------------------------------------------------- compare / verify


def compare_results(native: dict, ref: dict) -> List[str]:
    """Return a list of human-readable differences (empty == identical)."""
    diffs: List[str] = []

    def cmp(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in b:
                if k not in a:
                    diffs.append(f"{path}.{k}: missing in native")
                else:
                    cmp(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, (list, tuple, array)) and isinstance(b, (list, tuple, array)):
            if len(a) != len(b):
                diffs.append(f"{path}: length {len(a)} != {len(b)}")
            for i, (x, y) in enumerate(zip(a, b)):
                cmp(x, y, f"{path}[{i}]")
                if len(diffs) > 50:
                    return
        else:
            if a != b:
                diffs.append(f"{path}: native={a!r} ref={b!r}")

    # compare the fields both share
    cmp(native["layers"], ref["layers"], "layers")
    cmp(native["global"], ref["global"], "global")
    if "valid" in ref:
        cmp(native.get("valid"), ref["valid"], "valid")
    if "layout" in ref:
        cmp(native.get("layout"), ref["layout"], "layout")
    return diffs


def assert_equiv(kernel: Kernel, specs: Sequence[LayerSpec], label: str = "") -> dict:
    native = native_scan(kernel, specs, want_valid=True)
    ref = reference_scan(specs, want_valid=True)
    diffs = compare_results(native, ref)
    if diffs:
        raise AssertionError(
            f"native/reference mismatch [{label}]:\n  " + "\n  ".join(diffs[:20])
        )
    return native


# ------------------------------------------------------------- handoff


RELEASE = "RELEASE"   # 放行
RETAIN = "RETAIN"     # 留置 (critical delta)
RETEST = "RETEST"     # 待重测 (finding came from a withdrawn calibration)

R_RELEASE = "WITHIN_LIMITS"
R_CRITICAL = "CRITICAL_DELTA"
R_WITHDRAWN = "CALIBRATION_WITHDRAWN"


def handoff(
    kernel: Kernel,
    specs: Sequence[LayerSpec],
    authority: Dict[int, int],
    probe_registry: Dict[int, int],
    critical_delta: int,
    run_id: str = "",
) -> dict:
    """Shift-handoff decision for one batch query.

    Parameters
    ----------
    specs : layers as scanned (each carries the calibration version the
            scan was produced under, in `cal_version`).
    authority : layer_id -> *current authorised* calibration version.
    probe_registry : layer_id -> original probe number (stable identity).
    critical_delta : max |ΔT| at/above which a layer is retained.

    Decision per layer:
      1. scan cal_version != authorised version  -> RETEST (the finding
         came from a withdrawn/older calibration; flag the probe and keep
         the layer's *neighbours'* records untouched);
      2. else max_absdiff >= critical_delta       -> RETAIN (hot anomaly);
      3. else                                     -> RELEASE.

    The batch is retained if any layer is RETEST or RETAIN. Every layer's
    decision is independent, so a neighbour's normal record survives a
    retest/hold elsewhere.
    """
    native = native_scan(kernel, specs, want_valid=True)

    per_layer: List[dict] = []
    retest_probes: List[dict] = []
    retained_layers: List[int] = []

    for spec, lo in zip(specs, native["layers"]):
        lid = spec.layer_id
        used = int(lo["cal_version"])
        auth = int(authority.get(lid, used))
        probe_id = int(probe_registry.get(lid, -1))
        if used != auth:
            status, reason = RETEST, R_WITHDRAWN
            retest_probes.append(
                {
                    "layer_id": lid,
                    "probe_id": probe_id,
                    "used_cal_version": used,
                    "authorized_cal_version": auth,
                }
            )
        elif int(lo["max_absdiff"]) >= critical_delta:
            status, reason = RETAIN, R_CRITICAL
        else:
            status, reason = RELEASE, R_RELEASE

        if status != RELEASE:
            retained_layers.append(lid)

        per_layer.append(
            {
                "layer_id": lid,
                "status": status,
                "reason": reason,
                "probe_id": probe_id,
                "used_cal_version": used,
                "authorized_cal_version": auth,
                "max_absdiff": int(lo["max_absdiff"]),
                "sel_cell": int(lo["sel_cell"]),
                "sel_a": int(lo["sel_a"]),
                "sel_b": int(lo["sel_b"]),
                "valid_count": int(lo["valid_count"]),
                "has_pair": int(lo["has_pair"]),
            }
        )

    batch_status = RETAIN if retained_layers else RELEASE
    return {
        "run_id": run_id,
        "kernel_version": native["kernel_version"],
        "batch_status": batch_status,  # 留置 if any layer held, else 放行
        "retained_layers": retained_layers,
        "retest_probes": retest_probes,          # 待重测 list
        "per_layer": per_layer,                  # per-layer normal/retest records
        "global": native["global"],
        # audit: which calibration version each result was derived from
        "audit": [
            {
                "layer_id": e["layer_id"],
                "derived_from_cal_version": e["used_cal_version"],
                "authorized_cal_version": e["authorized_cal_version"],
                "kernel_version": native["kernel_version"],
                "run_id": run_id,
                "status": e["status"],
            }
            for e in per_layer
        ],
    }


__all__ = [
    "Kernel", "LayerSpec", "make_layer", "reference_scan", "native_scan",
    "pack_and_scan", "compare_results", "assert_equiv", "handoff",
    "FLAG_WORKING", "FLAG_READING", "FLAG_VALID", "NONE", "I32_MIN", "I32_MAX",
    "RELEASE", "RETAIN", "RETEST",
]
