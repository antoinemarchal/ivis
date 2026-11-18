"""Briggs weighting of the visibilities (ivis.utils.weighting): a pure transformation of sigma_I."""
import unittest
from unittest import mock

import numpy as np

from ivis.utils import weighting
from ivis.types import VisIData
from ivis.utils.weighting import apply_briggs, briggs_sigma, local_cell_lambda

FREQ = 1.42e9
LAM = 299792458.0 / FREQ
CELL = 20.0


def make(nbeam=3, nvis=400, seed=0, nchan=1, flag_frac=0.1, clustered=True):
    """Random visibilities: a dense core and a sparse halo, different sigma per visibility."""
    rng = np.random.default_rng(seed)
    r = np.where(rng.random((nbeam, nvis)) < (0.7 if clustered else 0.0), rng.normal(0, 40, (nbeam, nvis)), rng.normal(0, 1500, (nbeam, nvis)))
    th = rng.random((nbeam, nvis)) * 2 * np.pi
    uu, vv = (r * np.cos(th)).astype(np.float32), (r * np.sin(th)).astype(np.float32)
    sigma = rng.uniform(0.5, 2.0, (nchan, nbeam, nvis)).astype(np.float32)
    flag = rng.random((nchan, nbeam, nvis)) < flag_frac
    return sigma, uu, vv, flag, np.full(nbeam, nvis, np.int32), np.full(nchan, FREQ)


def reference(sigma, uu, vv, flag, nvis, freq, robust, cell, mode):
    """Independent implementation with np.unique (the logic of the validated scratch version), one channel."""
    out = sigma.copy()
    k = (5.0 * 10.0 ** (-robust)) ** 2
    groups = [[b] for b in range(sigma.shape[1])] if mode == "block" else [list(range(sigma.shape[1]))]
    lam = 299792458.0 / freq[0]
    for g in groups:
        keys, ws, idx = [], [], []
        for b in g:
            n = int(nvis[b]); use = ~flag[0, b, :n]
            w = 1.0 / sigma[0, b, :n].astype(np.float64) ** 2
            u = uu[b, :n].astype(np.float64) / lam; v = vv[b, :n].astype(np.float64) / lam
            neg = v < 0; u = np.where(neg, -u, u); v = np.where(neg, -v, v)
            key = np.floor(u / cell).astype(np.int64) * 1000003 + np.floor(v / cell).astype(np.int64)
            keys.append(key); ws.append(w); idx.append(use)
        allkey = np.concatenate([x[i] for x, i in zip(keys, idx)]); allw = np.concatenate([x[i] for x, i in zip(ws, idx)])
        uk, inv = np.unique(allkey, return_inverse=True); W = np.bincount(inv, weights=allw)
        f2 = k * allw.sum() / np.sum(W ** 2)
        wps = []
        for key, w, use in zip(keys, ws, idx):
            rho = np.zeros(len(w)); pos = np.searchsorted(uk, key[use]); rho[use] = W[pos]; wps.append(w / (1 + rho * f2))
        fac = allw.sum() / sum(wp[u].sum() for wp, u in zip(wps, idx))
        for b, wp in zip(g, wps): out[0, b, :int(nvis[b])] = (1 / np.sqrt(wp * fac)).astype(sigma.dtype)
    return out


class BriggsTests(unittest.TestCase):
    def test_matches_an_independent_implementation_in_both_modes(self):
        for mode in ("global", "block"):
            for robust in (-1.0, 0.5, 2.0):
                s, uu, vv, fl, nv, fr = make(seed=3)
                new, _ = briggs_sigma(s, uu, vv, fl, nv, fr, robust, CELL, mode=mode)
                np.testing.assert_allclose(new, reference(s, uu, vv, fl, nv, fr, robust, CELL, mode), rtol=2e-6)

    def test_the_unique_fallback_gives_the_same_result_as_the_dense_grid(self):
        s, uu, vv, fl, nv, fr = make(seed=4)
        dense, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL)
        with mock.patch.object(weighting, "_DENSE_CELLS", 10):
            sparse, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL)
        np.testing.assert_allclose(dense, sparse, rtol=1e-6)

    def test_the_total_weight_is_preserved(self):
        for mode in ("global", "block"):
            s, uu, vv, fl, nv, fr = make(seed=5)
            new, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, mode=mode)
            use = ~fl
            if mode == "global":
                self.assertAlmostEqual((1 / new[use].astype(np.float64) ** 2).sum() / (1 / s[use].astype(np.float64) ** 2).sum(), 1.0, places=5)
            else:
                for b in range(s.shape[1]):
                    self.assertAlmostEqual((1 / new[0, b][use[0, b]].astype(np.float64) ** 2).sum() / (1 / s[0, b][use[0, b]].astype(np.float64) ** 2).sum(), 1.0, places=5)

    def test_without_renormalisation_the_total_weight_falls(self):
        s, uu, vv, fl, nv, fr = make(seed=6)
        new, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, renormalise=False)
        use = ~fl
        self.assertLess((1 / new[use].astype(np.float64) ** 2).sum(), 0.9 * (1 / s[use].astype(np.float64) ** 2).sum())

    def test_large_robustness_is_natural_weighting(self):
        s, uu, vv, fl, nv, fr = make(seed=7)
        new, _ = briggs_sigma(s, uu, vv, fl, nv, fr, 12.0, CELL)
        np.testing.assert_allclose(new, s, rtol=1e-5)

    def test_dense_cells_are_down_weighted_more_as_the_robustness_decreases(self):
        s, uu, vv, fl, nv, fr = make(seed=8, nbeam=1, nvis=600, flag_frac=0.0)
        r = np.hypot(uu[0], vv[0]); core, halo = r < 20.0, r > 2500.0
        ratio = []
        for robust in (2.0, 0.0, -2.0):
            new, _ = briggs_sigma(s, uu, vv, fl, nv, fr, robust, CELL)
            w = (s[0, 0] / new[0, 0]) ** 2                              # w' / w
            ratio.append(w[core].mean() / w[halo].mean())
        self.assertGreater(ratio[0], ratio[1]); self.assertGreater(ratio[1], ratio[2]); self.assertLess(ratio[2], 0.5)

    def test_the_conjugate_partner_falls_in_the_same_cell(self):
        # (u, v) and (-u, -v) are the same uv cell; a lone visibility elsewhere is not
        uu = np.array([[50.0 * LAM, -50.0 * LAM, 500.0 * LAM, 900.0 * LAM]], np.float32); vv = np.array([[80.0 * LAM, -80.0 * LAM, 300.0 * LAM, -700.0 * LAM]], np.float32)
        sig = np.ones((1, 1, 4), np.float32); fl = np.zeros((1, 1, 4), bool); nv = np.array([4], np.int32)
        new, _ = briggs_sigma(sig, uu, vv, fl, nv, np.array([FREQ]), -1.0, CELL)
        w = 1 / new[0, 0] ** 2
        self.assertAlmostEqual(float(w[0]), float(w[1]), places=5)
        self.assertGreater(float(w[2]), float(w[0]))                     # the pair shares one cell: each of them weighs less than a lone visibility

    def test_flagged_visibilities_do_not_count_and_padding_is_untouched(self):
        s, uu, vv, fl, nv, fr = make(seed=9, nbeam=2, nvis=100)
        nv = np.array([60, 80], np.int32)
        s2 = s.copy(); s2[0, 0, 60:] = 7.0; s2[0, 1, 80:] = 7.0
        new, _ = briggs_sigma(s2, uu, vv, fl, nv, fr, -1.0, CELL)
        self.assertTrue(np.all(new[0, 0, 60:] == 7.0) and np.all(new[0, 1, 80:] == 7.0))
        fl2 = fl.copy(); fl2[0, 0, :30] = True
        flagged_changed, _ = briggs_sigma(s2, uu, vv, fl2, nv, fr, -1.0, CELL)
        self.assertFalse(np.allclose(new, flagged_changed))

    def test_duplicating_the_data_does_not_change_the_weights(self):
        # the normalisation f^2 makes the scheme invariant under duplication: global mode of two identical blocks = block mode of one
        s, uu, vv, fl, nv, fr = make(seed=10, nbeam=1, nvis=300)
        one, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, mode="global")
        two, _ = briggs_sigma(np.repeat(s, 2, axis=1), np.repeat(uu, 2, axis=0), np.repeat(vv, 2, axis=0), np.repeat(fl, 2, axis=1), np.repeat(nv, 2), fr, -1.0, CELL, mode="global")
        np.testing.assert_allclose(two[:, 0], one[:, 0], rtol=1e-5); np.testing.assert_allclose(two[:, 1], one[:, 0], rtol=1e-5)

    def test_the_input_is_not_modified_and_dtype_and_shape_are_kept(self):
        s, uu, vv, fl, nv, fr = make(seed=11, nchan=2)
        s0 = s.copy(); fr = np.array([FREQ, FREQ * 1.001])
        new, info = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL)
        np.testing.assert_array_equal(s, s0); self.assertEqual(new.dtype, s.dtype); self.assertEqual(new.shape, s.shape)
        self.assertGreater(info["noise_ratio"], 1.0)                    # weighting away from natural costs sensitivity

    def test_the_local_cell_comes_from_the_local_beam_image(self):
        hdr = {"NAXIS1": 7714, "NAXIS2": 7714, "CDELT2": 7.0 / 3600.0}
        self.assertAlmostEqual(local_cell_lambda(np.zeros((4, 1792, 1792)), hdr), 16.44, places=2)
        self.assertAlmostEqual(local_cell_lambda(np.zeros((4, 1700, 1792)), hdr), 16.44, places=2)      # the larger side
        self.assertGreater(local_cell_lambda(np.zeros((4, 800, 800)), hdr), local_cell_lambda(np.zeros((4, 1792, 1792)), hdr))

    def test_the_default_mode_is_the_density_of_each_block(self):
        s, uu, vv, fl, nv, fr = make(seed=14, nbeam=3)
        default, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL)
        block, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, mode="block")
        glob, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, mode="global")
        np.testing.assert_array_equal(default, block)
        self.assertFalse(np.allclose(default, glob))

    def test_apply_briggs_returns_a_copy_that_shares_the_other_arrays(self):
        s, uu, vv, fl, nv, fr = make(seed=12)
        vis = VisIData(frequency=fr, velocity=np.zeros(1), centers=np.array(["a", "b", "c"], dtype=object), nvis=nv, uu=uu, vv=vv, ww=np.zeros_like(uu),
                       data_I=np.ones(s.shape, np.complex64), sigma_I=s, flag_I=fl)
        out = apply_briggs(vis, -1.0, CELL)
        self.assertIsNot(out, vis); self.assertIs(out.uu, vis.uu); self.assertFalse(np.array_equal(out.sigma_I, vis.sigma_I)); np.testing.assert_array_equal(vis.sigma_I, s)

    def test_imager3d_applies_the_weighting_only_when_asked(self):
        from ivis.imager import Imager3D
        s, uu, vv, fl, nv, fr = make(seed=15)
        vis = VisIData(frequency=fr, velocity=np.zeros(1), centers=np.array(["a", "b", "c"], dtype=object), nvis=nv, uu=uu, vv=vv, ww=np.zeros_like(uu),
                       data_I=np.ones(s.shape, np.complex64), sigma_I=s, flag_I=fl)
        hdr = {"NAXIS1": 64, "NAXIS2": 64, "CDELT2": 7.0 / 3600.0}
        common = dict(pb=np.ones((3, 64, 64), np.float32), grid=np.zeros((3, 1, 64, 64, 2), np.float32), sd=np.zeros((64, 64), np.float32), beam_sd=None, hdr=hdr,
                      init_params=np.zeros((1, 64, 64), np.float32), max_its=1, lambda_sd=0.0, positivity=False, cost_device="cpu", optim_device="cpu")
        natural = Imager3D(vis_data=vis, **common)
        self.assertIs(natural.vis_data, vis)                                  # default: the same object, unchanged
        for mode in ("block", "global"):
            weighted = Imager3D(vis_data=vis, briggs_robust=-1.0, briggs_mode=mode, **common)
            self.assertIsNot(weighted.vis_data, vis)
            self.assertFalse(np.array_equal(weighted.vis_data.sigma_I, vis.sigma_I))
            expected, _ = briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, local_cell_lambda(common["pb"], hdr), mode=mode)      # the cell of the local beam image
            np.testing.assert_array_equal(weighted.vis_data.sigma_I, expected)
        np.testing.assert_array_equal(vis.sigma_I, s)                         # the input data are not modified

    def test_bad_arguments_are_refused(self):
        s, uu, vv, fl, nv, fr = make(seed=13)
        with self.assertRaises(ValueError): briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, CELL, mode="nonsense")
        with self.assertRaises(ValueError): briggs_sigma(s, uu, vv, fl, nv, fr, float("nan"), CELL)
        with self.assertRaises(ValueError): briggs_sigma(s, uu, vv, fl, nv, fr, -1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
