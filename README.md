# drynet — multi-layer drying-net thermal scan

A native (Rust) batch kernel with a Python shift-handoff layer, for the
pottery workshop's stacked drying nets. A hole in one net must never be
treated as a normal cell of the net below, and a probe that reports under
a withdrawn calibration must be flagged for re-measurement without
disturbing its neighbours' records.

## Layout

```
src/lib.rs            native Rust kernel (C ABI, no crates, offline build)
drynet.py             Python handoff: ctypes ABI, per-cell interpreter,
                      layout packing, release/retain/retest policy
test_drynet.py        correctness suite (16 cases) native vs interpreter
test_handoff.py       handoff policy suite (5 cases)
bench.py              64-layer/200k-cell benchmark, both layouts, 1 thread
golden_compare.py     saves side-by-side native/interpreter results
c_probe.c             C ABI consumer proving the kernel is C-callable
build.sh / run_all.sh build and run everything
artifacts/            build products, comparison JSON, benchmark report
```

## Data model

Each *layer* is a `rows x cols` integer grid in a caller-supplied buffer.
Two physical layouts share one descriptor ABI:

* **row-major / contiguous**: `stride == cols`, layer starts at cumulative
  `rows*cols`.
* **strided / leading-dimension**: `stride >= cols`; each row may carry
  padding that is *not* a cell. The geometry ordinal of a cell is
  `base + r*cols + c`, identical for both layouts, so results never depend
  on the physical layout.

`flags[idx]` bit0 = structurally working cell, bit1 = a reading is present.
A cell is a **valid measurement** iff `flags & 3 == 3`. Temperatures are
i32 and may be negative; `i32::MIN` is real data, never a "missing"
sentinel.

## Unified adjacency (the hole rule)

4-neighbourhood, evaluated once per undirected pair, within one layer:

* right neighbour only if `c + 1 < cols` — **this is what stops a row-end
  hole from wrapping into the next row or the next layer**;
* down neighbour only if `r + 1 < rows`.

Only pairs where *both* endpoints are valid measurements count. Differences
are computed in **i64**, so i32 extremes (overflow) cannot corrupt the
result.

## Result selection

`max_absdiff` = largest |ΔT| over valid pairs. Ties are broken
deterministically by the lexicographically smallest pair of geometry
ordinals `(a,b)` with `a<b`; the selected grid cell is `a`, reported with
the full pair so the choice is auditable. Each layer also reports its own
max / selected cell / valid count and echoes its `cal_version`.

## Shift handoff (`drynet.handoff`)

For each layer, from the kernel's effective findings and the layer's
**current calibration authority** (`authority[layer_id]`):

| condition | decision |
|---|---|
| scan `cal_version` != authorised version | **RETEST** (待重测): flag the probe by its **original probe number**, keep the layer's neighbours' normal records |
| `max_absdiff >= critical_delta` | **RETAIN** (留置) |
| otherwise | **RELEASE** (放行) |

The batch is held if *any* layer is RETEST or RETAIN. Every layer's
decision is independent, so a normal neighbour survives a retest or hold
elsewhere. Each result carries an `audit` entry recording **which
calibration version it was derived from** (`derived_from_cal_version`),
the authorised version, the kernel version, and the run id — so every
run's result is traceable to its calibration.

The three required behaviours are asserted in `test_handoff.py`:

1. a fixed per-shift query is stable, while changing one **adjacent valid
   measurement** flips RELEASE → RETAIN;
2. a local anomaly with only that probe's calibration reverted yields
   one RETEST probe (original probe number kept) and leaves neighbours at
   RELEASE with their current-cal records;
3. the audit trail recovers the derivation version per result.

## Correctness coverage (`test_drynet.py`)

Multi-layer varied shapes; cross-row holes and row-end/layer-boundary
wrap guards; single cell (incl. padded); all-missing (single and
multi-layer, working-without-reading and reading-without-working);
negative temperatures; i32::MIN/MAX and differences near both ends of the
i32 range; deterministic tie selection; mixed holes/missing readings;
layout parity (row-major == strided == interpreter); and the full
64-layer / 200k-cell batch.

## Benchmark (`bench.py`)

64 layers, exactly 200,000 logical cells, both layouts, **single thread**
(verified CPU/wall = 1.000). Warm-up until stable, then **3 timed rounds**
per layout. The native timing **includes regularising the call buffer**
(per-layer physical arrays → shared contiguous temp/flag buffers +
descriptor build). The baseline is the pure-Python per-cell interpreter
(`reference_scan`). Requirement: **≥ 4× speedup on both layouts**;
achieved ~32×. Peak *native* resident increment is measured against the
idle baseline (not the interpreter's result list) and must stay under
**48 MiB**; achieved ~4.3 MiB.

## Reproduce

```bash
./run_all.sh            # build, test, cross-check, benchmark
# or individually:
./build.sh
python3 -m unittest -v test_drynet.py test_handoff.py
python3 golden_compare.py
python3 bench.py
```

Outputs left in `artifacts/`: `libdrynet.so`, `c_probe`,
`compare_row_major.json`, `compare_strided.json`, `bench_report.json`.
