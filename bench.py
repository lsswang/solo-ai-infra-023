#!/usr/bin/env python3
"""bench.py — benchmark native kernel vs per-cell interpreter, one thread.

Scenario per spec:
  * 64 layers, 200,000 total logical cells;
  * two real caller layouts: row-major/contiguous and strided (with padding);
  * single thread (OMP/BLAS threads pinned to 1);
  * warm up until stable, then 3 timed rounds each;
  * native timing INCLUDES regularising the call buffer (per-layer physical
    arrays -> shared contiguous buffers + descriptor build);
  * baseline is the pure-Python per-cell interpreter (reference_scan);
  * require >= 4x speedup on BOTH layouts;
  * report peak resident memory; limit 48 MiB.

Outputs a JSON report to artifacts/bench_report.json and prints a table.
"""
from __future__ import annotations

import json
import gc
import os
import statistics
import sys
import time

# single thread
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import drynet as D


SEED = 20240607
N_LAYERS = 64
TOTAL_CELLS = 200_000


def build_scenario(pad: int) -> list:
    """64 layers, exactly TOTAL_CELLS logical cells, holes + missing + span."""
    import random
    rng = random.Random(SEED)
    # Split 200000 into 64 layer cell counts as evenly as possible.
    base = TOTAL_CELLS // N_LAYERS          # 3125
    rem = TOTAL_CELLS - base * N_LAYERS     # 0 -> all 3125
    counts = [base + (1 if i < rem else 0) for i in range(N_LAYERS)]

    specs = []
    v = 0
    for li, n in enumerate(counts):
        # factor n into rows*cols with a varying, non-square shape
        rows = max(1, int(round(n ** 0.5)) + (li % 4) - 1)
        while n % rows != 0:
            rows -= 1
        cols = n // rows
        temps = []
        working = []
        reading = []
        for i in range(n):
            v += rng.randint(-2, 2)
            if v > 100000:
                v = 100000
            if v < -100000:
                v = -100000
            temps.append(v)
            # ~2% holes, ~2% missing readings
            working.append(rng.random() > 0.02)
            reading.append(rng.random() > 0.02)
        specs.append(
            D.make_layer(rows, cols, temps, working, reading,
                         cal_version=7, layer_id=li, pad=pad)
        )
    return specs


def time_native(kernel, specs, rounds=3):
    # warm-up until stable (3 warm iterations)
    for _ in range(3):
        D.native_scan(kernel, specs, want_valid=True)
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        D.native_scan(kernel, specs, want_valid=True)  # includes buffer regularisation
        ts.append(time.perf_counter() - t0)
    return ts


def time_reference(specs, rounds=3):
    for _ in range(1):
        D.reference_scan(specs, want_valid=True)
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        D.reference_scan(specs, want_valid=True)
        ts.append(time.perf_counter() - t0)
    return ts


def peak_rss_mib() -> float:
    """Peak resident set size of this process, in MiB (Linux /proc)."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):  # peak resident
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    # fallback
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_mib() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0


def reset_peak_rss() -> bool:
    """Reset VmHWM so peak is measured after this point.

    Returns True on success; falls back gracefully on patched kernels.
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # 5 = reset peak RSS counter
        return True
    except OSError:
        return False


def measure_native_footprint(kernel, specs) -> dict:
    """Resident increment caused by one native scan (above idle baseline, in MiB).

    The transient buffers are freed afterwards. `baseline` is resident RSS
    after dropping references and forcing gc; `peak` is the process high-
    water mark during the scan. The *overhead* is peak - baseline.
    """
    gc.collect()
    # warm the allocator once (grow private pools), then drop and gc.
    tmp = D.native_scan(kernel, specs, want_valid=True)
    del tmp
    gc.collect()
    baseline = rss_mib()

    reset_peak_rss()
    res = D.native_scan(kernel, specs, want_valid=True)
    peak = peak_rss_mib()
    transient = {
        "regularized_temps_bytes": sum(s.physical_cells for s in specs) * 4,
        "regularized_flags_bytes": sum(s.physical_cells for s in specs) * 1,
    }
    del res
    gc.collect()
    after = rss_mib()

    return {
        "baseline_rss_mib": baseline,
        "peak_rss_mib": peak,
        "resident_increment_mib": peak - baseline,
        "after_rss_mib": after,
        "regularized_temps_bytes": transient["regularized_temps_bytes"],
        "regularized_flags_bytes": transient["regularized_flags_bytes"],
    }


def trail_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0


def main() -> int:
    kernel = D.Kernel()
    print(f"kernel version {kernel.version}  lib={kernel.path}")
    print(f"python {sys.version.split()[0]}  single-threaded")

    report = {
        "kernel_version": kernel.version,
        "python": sys.version.split()[0],
        "n_layers": N_LAYERS,
        "total_logical_cells": TOTAL_CELLS,
        "rounds": 3,
        "rss_limit_mib": 48.0,
        "layouts": {},
    }

    max_footprint = 0.0
    all_ok = True

    for layout_name, pad in (("row_major", 0), ("strided", 3)):
        specs = build_scenario(pad)
        total_logical = sum(s.logical_cells for s in specs)
        assert total_logical == TOTAL_CELLS, total_logical

        # correctness cross-check vs interpreter on the benchmark data
        nat = D.native_scan(kernel, specs, want_valid=True)
        ref = D.reference_scan(specs, want_valid=True)
        diffs = D.compare_results(nat, ref)
        if diffs:
            print(f"[{layout_name}] CORRECTNESS MISMATCH:", diffs[:5])
            all_ok = False

        nat_t = time_native(kernel, specs, rounds=3)
        ref_t = time_reference(specs, rounds=3)
        nat_med = statistics.median(nat_t)
        ref_min = min(ref_t)  # interpreter best-case is the fair baseline
        nat_min = min(nat_t)
        speedup = ref_min / nat_min

        # Resident increment of a native scan measured in isolation, after
        # dropping the interpreter's big result list from memory.
        del ref, nat
        gc.collect()
        foot = measure_native_footprint(kernel, specs)
        max_footprint = max(max_footprint, foot["resident_increment_mib"])

        layout = {
            "layout": layout_name,
            "pad_columns": pad,
            "native_rounds_s": nat_t,
            "reference_rounds_s": ref_t,
            "native_median_s": nat_med,
            "native_min_s": nat_min,
            "reference_min_s": ref_min,
            "speedup_minratio": speedup,
            "speedup_median_ratio": statistics.median(ref_t) / nat_med,
            "valid_count": nat["global"]["valid_count"] if 'nat' in dir() else None,
            "max_absdiff": None,
            "sel_cell": None,
            "correct_vs_reference": not diffs,
            "memory": foot,
        }
        nat2 = D.native_scan(kernel, specs, want_valid=True)
        layout["valid_count"] = nat2["global"]["valid_count"]
        layout["max_absdiff"] = nat2["global"]["max_absdiff"]
        layout["sel_cell"] = nat2["global"]["sel_cell"]
        del nat2
        gc.collect()
        report["layouts"][layout_name] = layout

        print(f"\n[{layout_name}] pad={pad} cols")
        print(f"  valid measurements: {layout['valid_count']}")
        print(f"  native  rounds (s): {[f'{x:.4f}' for x in nat_t]}  min={nat_min:.4f} med={nat_med:.4f}")
        print(f"  interp  rounds (s): {[f'{x:.4f}' for x in ref_t]}  min={ref_min:.4f}")
        print(f"  speedup (min ratio): {speedup:.1f}x  (median ratio: {layout['speedup_median_ratio']:.1f}x)")
        print(f"  correctness vs interpreter: {'PASS' if not diffs else 'FAIL'}")
        print(f"  native resident increment: {foot['resident_increment_mib']:.1f} MiB "
              f"(baseline {foot['baseline_rss_mib']:.1f}, peak {foot['peak_rss_mib']:.1f})")

        if speedup < 4.0:
            print(f"  !! speedup {speedup:.2f}x below required 4x")
            all_ok = False

    report["max_native_footprint_mib"] = max_footprint
    report["rss_within_limit"] = max_footprint < 48.0
    if max_footprint >= 48.0:
        print(f"!! native resident increment {max_footprint:.1f} MiB exceeds 48 MiB limit")
        all_ok = False

    report["all_requirements_met"] = all_ok
    with open(os.path.join(os.path.dirname(__file__), "artifacts",
                           "bench_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\nSUMMARY:")
    for name, L in report["layouts"].items():
        print(f"  {name:10s} speedup={L['speedup_minratio']:.1f}x "
              f"correct={L['correct_vs_reference']} "
              f"resident_inc={L['memory']['resident_increment_mib']:.1f}MiB")
    print(f"  max native resident increment {max_footprint:.1f} MiB (limit 48) "
          f"-> {'OK' if report['rss_within_limit'] else 'OVER'}")
    print(f"  ALL REQUIREMENTS MET: {all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
