#!/usr/bin/env python3
"""test_drynet.py — correctness suite for native kernel vs pure-Python oracle.

Run:  python3 -m unittest -v test_drynet.py
Covers: varied layer shapes, cross-row holes, single cell, all-missing,
negative temperatures (incl. i32::MIN/MAX), differences near both ends of
the legal i32 range, both physical layouts (row-major and strided), the
valid-measurement list, max |ΔT| and deterministic tie-selection.
"""
import random
import unittest

import drynet as D

K = D.Kernel()


def build(shape_temps, pad=0, cal=0, lid=0):
    """shape_temps: list of (rows, cols, temps, working, reading)."""
    specs = []
    for i, (rows, cols, temps, working, reading) in enumerate(shape_temps):
        specs.append(
            D.make_layer(rows, cols, temps, working, reading,
                         cal_version=cal + i, layer_id=lid + i, pad=pad)
        )
    return specs


class TestCorrectness(unittest.TestCase):
    def check(self, specs, label=""):
        return D.assert_equiv(K, specs, label)

    def test_varied_shapes(self):
        rng = random.Random(1)
        shapes = [(3, 4), (4, 3), (1, 7), (6, 2), (5, 5), (2, 9)]
        layers = []
        for (r, c) in shapes:
            n = r * c
            temps = [rng.randint(-100, 100) for _ in range(n)]
            working = [rng.random() > 0.15 for _ in range(n)]
            reading = [rng.random() > 0.15 for _ in range(n)]
            layers.append((r, c, temps, working, reading))
        for pad in (0, 1, 3):
            self.check(build(layers, pad=pad), f"varied pad={pad}")

    def test_cross_row_hole_not_wrapped(self):
        # A row-end *hole* must never be paired into the next row/layer.
        # 3x3, hole at (0,2) holding a huge value. Real neighbours give at
        # most 999; a wrap (0,2)->(1,0) would give |100000-(-100000)| and
        # win. The c+1<cols guard + hole exclusion must prevent that.
        rows, cols = 3, 3
        temps = [10, 20, 100000,
                 -100000, 0, 0,
                 0, 0, 0]
        working = [1, 1, 0,
                   1, 1, 1,
                   1, 1, 1]
        reading = [1, 1, 0,
                   1, 1, 1,
                   1, 1, 1]
        specs = build([(rows, cols, temps, working, reading)])
        res = self.check(specs, "cross-row hole")
        # Real neighbours: (0,0)-(1,0)=|10-(-100000)|=100010. If the hole at
        # (0,2)=100000 wrapped to (1,0)=-100000 it would be 200000 and win;
        # the guard prevents that, so the true max is 100010.
        self.assertEqual(res["global"]["max_absdiff"], 100010)

    def test_row_end_wrap_delta(self):
        # No hole here: prove the plain row-end -> next-row-start pair is
        # NOT adjacent. 2x3: (0,2)=1000 and (1,0)=-1000 would give 2000 if
        # wrapped; real max is 1001.
        rows, cols = 2, 3
        temps = [1, 1, 1000,
                 -1000, 1, 1]
        specs = build([(rows, cols, temps, [1] * 6, [1] * 6)])
        res = self.check(specs, "row-end wrap")
        self.assertEqual(res["global"]["max_absdiff"], 1001)
        # tie between (0,0)-(1,0) [ord 0,3] and (1,0)-(1,1) [ord 3,4] -> lex (0,3)
        self.assertEqual((res["global"]["sel_a"], res["global"]["sel_b"]), (0, 3))

    def test_layer_boundary_not_joined(self):
        # Last cell of layer L and first cell of layer L+1 must never pair.
        # Two identical 1x4 layers with huge delta across the boundary.
        l1 = (1, 4, [0, 0, 0, 0], [1] * 4, [1] * 4)
        l2 = (1, 4, [0, 0, 0, 1000], [1] * 4, [1] * 4)
        specs = build([l1, l2])
        res = self.check(specs, "layer boundary")
        self.assertEqual(res["layers"][0]["max_absdiff"], 0)
        self.assertEqual(res["layers"][1]["max_absdiff"], 1000)

    def test_single_cell(self):
        specs = build([(1, 1, [42], [1], [1])])
        res = self.check(specs, "single cell")
        self.assertEqual(res["global"]["valid_count"], 1)
        self.assertEqual(res["global"]["has_pair"], 0)
        self.assertEqual(res["global"]["sel_cell"], D.NONE)

    def test_single_cell_with_pad(self):
        specs = build([(1, 1, [-7], [1], [1])], pad=5)
        self.check(specs, "single cell padded")

    def test_all_missing(self):
        specs = build([(3, 3, [0] * 9, [0] * 9, [0] * 9)])
        res = self.check(specs, "all missing")
        self.assertEqual(res["global"]["valid_count"], 0)
        self.assertEqual(res["global"]["has_pair"], 0)
        self.assertEqual(res["global"]["sel_cell"], D.NONE)

    def test_all_missing_multilayer(self):
        specs = build([
            (2, 3, [0] * 6, [0] * 6, [0] * 6),
            (4, 2, [0] * 8, [1] * 8, [0] * 8),  # working but no reading
            (1, 5, [0] * 5, [0] * 5, [1] * 5),  # reading but not working
        ])
        self.check(specs, "all missing multilayer")

    def test_negative_temps(self):
        temps = [-5, -50, -1, -100, -2, -3]
        specs = build([(2, 3, temps, [1] * 6, [1] * 6)])
        res = self.check(specs, "negative")
        # max |ΔT| among neighbours
        self.assertGreater(res["global"]["max_absdiff"], 0)

    def test_i32_extremes(self):
        lo, hi = D.I32_MIN, D.I32_MAX
        # adjacent MIN/MAX -> diff = 2**32-1, must not overflow
        specs = build([(1, 2, [lo, hi], [1, 1], [1, 1])])
        res = self.check(specs, "i32 extremes MIN/MAX")
        self.assertEqual(res["global"]["max_absdiff"], hi - lo)  # 4294967295
        self.assertEqual(res["global"]["sel_a"], 0)
        self.assertEqual(res["global"]["sel_b"], 1)

    def test_diff_near_both_range_ends(self):
        # near MAX: 2**31-1 vs 0 ; near MIN: -(2**31) vs -1
        cases = [
            [D.I32_MAX, 0],
            [D.I32_MIN, -1],
            [D.I32_MAX, -1],
            [D.I32_MIN, 0],
        ]
        for temps in cases:
            specs = build([(1, 2, temps, [1, 1], [1, 1])])
            self.check(specs, f"range-end {temps}")

    def test_tie_selection(self):
        # Two disjoint pairs with equal |ΔT| = 5: which is chosen?
        # (0,0)-(0,1) diff 5 ordinal pair (0,1); (1,0)-(1,1) diff 5 pair (3,4)?
        # grid 2x2: ord 0,1 / 2,3
        temps = [0, 5, 10, 5]  # pairs: (0,1)=5, (1,2)=5, (0,2)=10? down no.
        # 2x2: neighbours (0,0)-(0,1)=5, (0,0)-(1,0)=10, (0,1)-(1,1)=0,
        #      (1,0)-(1,1)=5
        specs = build([(2, 2, temps, [1] * 4, [1] * 4)])
        res = self.check(specs, "tie")
        # max is 10 from (0,0)-(1,0) -> sel_a=0, sel_b=2
        self.assertEqual(res["global"]["max_absdiff"], 10)
        self.assertEqual((res["global"]["sel_a"], res["global"]["sel_b"]), (0, 2))

    def test_exact_tie_lexicographic(self):
        # Make a genuine tie for the max: 1x4 [0,5,5,10] -> pairs 5,0,5 all 5
        # Actually [0, 5, 5, 10]: (0,1)=5,(1,2)=0,(2,3)=5 -> max 5 tie
        # pairs (0,1) and (2,3); lex smallest -> (0,1), sel_a=0
        temps = [0, 5, 5, 10]
        specs = build([(1, 4, temps, [1] * 4, [1] * 4)])
        res = self.check(specs, "exact tie lex")
        self.assertEqual(res["global"]["max_absdiff"], 5)
        self.assertEqual((res["global"]["sel_a"], res["global"]["sel_b"]), (0, 1))

    def test_mixed_working_reading(self):
        # combine holes, missing readings, different shapes, padding
        layers = []
        rng = random.Random(7)
        for (r, c) in [(4, 5), (3, 2), (1, 1), (5, 3)]:
            n = r * c
            temps = [rng.randint(-1000, 1000) for _ in range(n)]
            working = [rng.random() > 0.2 for _ in range(n)]
            reading = [rng.random() > 0.2 for _ in range(n)]
            layers.append((r, c, temps, working, reading))
        for pad in (0, 2, 4):
            self.check(build(layers, pad=pad), f"mixed pad={pad}")

    def test_layout_parity(self):
        rng = random.Random(11)
        layers = []
        for (r, c) in [(5, 4), (2, 7), (3, 3)]:
            n = r * c
            temps = [rng.randint(-500, 500) for _ in range(n)]
            working = [rng.random() > 0.1 for _ in range(n)]
            reading = [rng.random() > 0.1 for _ in range(n)]
            layers.append((r, c, temps, working, reading))
        contig = D.native_scan(K, build(layers, pad=0))
        strided = D.native_scan(K, build(layers, pad=3))
        self.assertEqual(contig["global"], strided["global"])
        self.assertEqual(contig["valid"], strided["valid"])
        self.assertEqual(contig["layout"], "row_major")
        self.assertEqual(strided["layout"], "strided")

    def test_64_layers_200k(self):
        # 64 layers, ~200k total cells, holes + missing + extremes, both layouts
        rng = random.Random(3)
        n_layers = 64
        per = 3125  # 3125 * 64 = 200000
        rows, cols = 25, 125  # 3125 cells
        layers = []
        v = rng.randint(-1000, 1000)
        for li in range(n_layers):
            n = rows * cols
            temps = []
            working = []
            reading = []
            for i in range(n):
                v += rng.randint(-3, 3)
                if v < -100000:
                    v = -100000
                if v > 100000:
                    v = 100000
                temps.append(v)
                working.append(rng.random() > 0.02)
                reading.append(rng.random() > 0.02)
            layers.append((rows, cols, temps, working, reading))
        for pad in (0, 2):
            specs = build(layers, pad=pad)
            nat = D.native_scan(K, specs, want_valid=True)
            ref = D.reference_scan(specs, want_valid=True)
            diffs = D.compare_results(nat, ref)
            self.assertEqual(diffs, [], f"64x200k pad={pad}: {diffs[:5]}")
            self.assertEqual(nat["global"]["layers"], 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
