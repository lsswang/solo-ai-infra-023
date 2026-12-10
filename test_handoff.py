#!/usr/bin/env python3
"""test_handoff.py — shift-handoff policy tests.

Three required behaviours:
  1. A fixed per-shift query is stable (same inputs -> same decision), while
     changing an adjacent *valid* measurement can flip retain -> release.
  2. A local anomaly, with only that probe's calibration reverted to the
     withdrawn/previous version, must yield RETEST (待重测) for that probe
     while neighbouring normal layers keep their records.
  3. Every result carries an auditable "derived from which calibration
     version" trail.
"""
import copy
import unittest

import drynet as D

K = D.Kernel()


def layer_with_probe(rows, cols, temps, working, reading, cal, lid, probe):
    spec = D.make_layer(rows, cols, temps, working, reading,
                        cal_version=cal, layer_id=lid)
    return spec, probe


class TestHandoff(unittest.TestCase):
    def setUp(self):
        # Three layers, each 4x4, adjacent valid measurements, one anomaly.
        self.authority = {10: 5, 11: 5, 12: 5}
        self.probes = {10: 1000, 11: 1001, 12: 1002}
        self.critical = 50

    def _specs(self, hot=False):
        # layer 10: normal (max delta 2)
        t10 = [0, 1, 2, 3,
               1, 2, 3, 4,
               2, 3, 4, 5,
               3, 4, 5, 6]
        # layer 11: hot pair if hot else normal
        t11 = [0, 1, 2, 3,
               1, 2, 3, 4,
               2, 3, 4, 5,
               3, 4, 5, 6]
        if hot:
            # make adjacent (0,0)-(0,1) jump 100 (> critical 50)
            t11[1] = 100
        # layer 12: normal
        t12 = [5, 5, 5, 5,
               5, 5, 5, 5,
               5, 5, 5, 5,
               5, 5, 5, 5]
        specs = []
        for lid, temps in [(10, t10), (11, t11), (12, t12)]:
            s, _ = layer_with_probe(4, 4, temps, [1] * 16, [1] * 16,
                                    cal=self.authority[lid], lid=lid,
                                    probe=self.probes[lid])
            specs.append(s)
        return specs

    def test_fixed_query_stable(self):
        specs = self._specs(hot=False)
        h1 = D.handoff(K, specs, self.authority, self.probes, self.critical,
                       run_id="shiftA")
        h2 = D.handoff(K, specs, self.authority, self.probes, self.critical,
                       run_id="shiftA")
        self.assertEqual(h1["batch_status"], D.RELEASE)
        self.assertEqual(h1["per_layer"], h2["per_layer"])
        self.assertEqual(h1["audit"], h2["audit"])
        self.assertEqual(h1["retest_probes"], [])

    def test_adjacent_valid_measurement_flips_retain(self):
        cold = D.handoff(K, self._specs(hot=False), self.authority,
                         self.probes, self.critical, run_id="r1")
        hot = D.handoff(K, self._specs(hot=True), self.authority,
                        self.probes, self.critical, run_id="r1")
        self.assertEqual(cold["batch_status"], D.RELEASE)
        self.assertEqual(hot["batch_status"], D.RETAIN)
        # only layer 11 held; neighbours 10 and 12 released
        self.assertEqual(hot["retained_layers"], [11])
        self.assertEqual(hot["retest_probes"], [])
        stat = {e["layer_id"]: e["status"] for e in hot["per_layer"]}
        self.assertEqual(stat[10], D.RELEASE)
        self.assertEqual(stat[11], D.RETAIN)
        self.assertEqual(stat[12], D.RELEASE)

    def test_local_anomaly_withdrawn_calibration_is_retest(self):
        # Hot anomaly on layer 11, and only that probe's calibration is
        # reverted to the withdrawn previous version (5 -> current 6).
        specs = self._specs(hot=True)
        # layer 11 scan was produced under cal 5 but current authority is 6
        authority = {10: 6, 11: 6, 12: 6}
        # neighbours 10 and 12 are scanned under the *current* cal 6
        specs[0] = D.make_layer(4, 4, specs[0].temps, [1] * 16, [1] * 16,
                                cal_version=6, layer_id=10)
        specs[2] = D.make_layer(4, 4, specs[2].temps, [1] * 16, [1] * 16,
                                cal_version=6, layer_id=12)
        # only probe 1001 (layer 11) was produced under withdrawn cal 5
        t11 = [0, 100, 2, 3,
               1, 2, 3, 4,
               2, 3, 4, 5,
               3, 4, 5, 6]
        specs[1] = D.make_layer(4, 4, t11, [1] * 16, [1] * 16,
                                cal_version=5, layer_id=11)

        h = D.handoff(K, specs, authority, self.probes, self.critical,
                      run_id="shiftB")
        self.assertEqual(h["batch_status"], D.RETAIN)
        stat = {e["layer_id"]: e["status"] for e in h["per_layer"]}
        self.assertEqual(stat[10], D.RELEASE)
        self.assertEqual(stat[11], D.RETEST)
        self.assertEqual(stat[12], D.RELEASE)
        # exactly one probe needs retest, identified by original probe id
        self.assertEqual(len(h["retest_probes"]), 1)
        rp = h["retest_probes"][0]
        self.assertEqual(rp["probe_id"], 1001)          # original probe number kept
        self.assertEqual(rp["layer_id"], 11)
        self.assertEqual(rp["used_cal_version"], 5)     # withdrawn/previous
        self.assertEqual(rp["authorized_cal_version"], 6)
        # neighbouring layers keep normal records
        neighbours = [e for e in h["per_layer"] if e["layer_id"] in (10, 12)]
        for e in neighbours:
            self.assertEqual(e["status"], D.RELEASE)
            self.assertEqual(e["used_cal_version"], 6)  # derived from current cal
            self.assertEqual(e["probe_id"], self.probes[e["layer_id"]])
        # the local anomaly itself is preserved in the finding
        e11 = next(e for e in h["per_layer"] if e["layer_id"] == 11)
        self.assertEqual(e11["max_absdiff"], 100)
        self.assertEqual(e11["probe_id"], 1001)

    def test_audit_trail_per_run(self):
        h = D.handoff(K, self._specs(hot=False), self.authority,
                      self.probes, self.critical, run_id="shiftC")
        self.assertEqual(len(h["audit"]), 3)
        for a in h["audit"]:
            self.assertEqual(a["run_id"], "shiftC")
            self.assertEqual(a["kernel_version"], K.version)
            self.assertEqual(a["derived_from_cal_version"], 5)
            self.assertEqual(a["authorized_cal_version"], 5)
        # each result's per-layer cal_version is independently recoverable
        for e in h["per_layer"]:
            self.assertEqual(e["used_cal_version"], e["authorized_cal_version"])

    def test_all_release_then_retain_on_one_measurement(self):
        # Changing ONE adjacent valid reading is the only difference.
        a_specs = self._specs(hot=False)
        b_specs = self._specs(hot=True)
        a = D.handoff(K, a_specs, self.authority, self.probes, self.critical)
        b = D.handoff(K, b_specs, self.authority, self.probes, self.critical)
        self.assertEqual(a["batch_status"], D.RELEASE)
        self.assertEqual(b["batch_status"], D.RETAIN)
        # verify only one cell's temperature actually differs
        # (logical layer 11 index 1)
        self.assertEqual(a_specs[1].temps[1], 1)
        self.assertEqual(b_specs[1].temps[1], 100)
        # and it is a valid measurement
        self.assertEqual(b_specs[1].flags[1], D.FLAG_VALID)


if __name__ == "__main__":
    unittest.main(verbosity=2)
