#!/usr/bin/env python3
"""golden_compare.py — produce auditable native-vs-interpreter result artifacts.

For both caller layouts (row-major and strided), run the native kernel and
the pure-Python per-cell interpreter on a fixed, seeded 64-layer / 200k-cell
batch, assert they agree, and save both results (plus the diff status) to
artifacts/compare_<layout>.json. The valid-measurement lists are hashed to
keep the files small while remaining byte-for-byte checkable.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import drynet as D
import bench

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def sha_of_valid(v) -> dict:
    from array import array
    a = v if isinstance(v, array) else array("Q", v)
    b = a.tobytes()
    return {
        "count": len(a),
        "first": int(a[0]) if len(a) else None,
        "last": int(a[-1]) if len(a) else None,
        "sha256": hashlib.sha256(b).hexdigest(),
    }


def main() -> int:
    kernel = D.Kernel()
    os.makedirs(ART, exist_ok=True)
    ok = True
    for layout_name, pad in (("row_major", 0), ("strided", 3)):
        specs = bench.build_scenario(pad)
        native = D.native_scan(kernel, specs, want_valid=True)
        ref = D.reference_scan(specs, want_valid=True)
        diffs = D.compare_results(native, ref)

        doc = {
            "layout": layout_name,
            "pad_columns": pad,
            "kernel_version": kernel.version,
            "n_layers": len(specs),
            "total_logical_cells": sum(s.logical_cells for s in specs),
            "native": {
                "global": native["global"],
                "layers": native["layers"],
                "valid": sha_of_valid(native["valid"]),
            },
            "reference": {
                "global": ref["global"],
                "layers": ref["layers"],
                "valid": sha_of_valid(ref["valid"]),
            },
            "identical": not diffs,
            "differences": diffs[:20],
        }
        path = os.path.join(ART, f"compare_{layout_name}.json")
        with open(path, "w") as f:
            json.dump(doc, f, indent=2)
        print(f"[{layout_name}] identical={not diffs} "
              f"valid={native['global']['valid_count']} "
              f"max={native['global']['max_absdiff']} "
              f"sel_cell={native['global']['sel_cell']} -> {path}")
        if diffs:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
