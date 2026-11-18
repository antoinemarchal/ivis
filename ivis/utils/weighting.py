"""Briggs (robust) visibility weighting for the regularised maximum-likelihood estimators.

The estimators use the visibility weights only through ``sigma_I`` (weight = 1 / sigma^2: the gram models in the PSF kernel and the dirty image, the other
models in the residual), so the weighting is a pure transformation of ``sigma_I`` applied before the model sees the data:

    w'_i = w_i / (1 + rho_i f^2),      f^2 = (5 * 10^-R)^2 * sum(w) / sum_k W_k^2

where rho_i = W_k is the summed natural weight of the uv cell k that holds visibility i and R is the robustness (R = -2 about uniform, R = +2 about natural
weighting). The scheme has one free parameter, R. The uv cell is not a parameter: it is that of the local NUFFT image, 1 / (N * pixel) wavelengths
(``local_cell_lambda``), N being the size of the local primary-beam image that the models transform (the same for the classic, optimized and gram models); the
Hermitian partner is folded onto v >= 0. The normalisation of f follows Briggs (1995). By default the weights are renormalised to keep the total weight: the
regulariser and the single-dish term of the cost keep their meaning relative to the data term (weighting then only redistributes the weight among the visibilities).

``mode`` (which data a uv cell counts), the second parameter:
    "block"   (default) the density of each beam block (one pointing/beam, one row of ``uu``) on its own: each block is a field of the mosaic with its own
              primary beam, so visibilities of different blocks at the same (u, v) are not redundant. This is the convention for mosaics (per-field weight
              density, e.g. CASA tclean mosweight=True);
    "global"  the density of all the blocks of the channel together (the single-field definition).
The channels are weighted one at a time, each with its own wavelength (per-channel density).
"""
from __future__ import annotations

import dataclasses

import numpy as np
from astropy.constants import c as c_light

from ivis.logger import logger

BINS_M = np.array([0.0, 30.0, 110.0, 200.0, 500.0, 1000.0, 2500.0])      # projected (u, v) length bins of the diagnostics [m]
_DENSE_CELLS = 40_000_000                                               # largest dense uv grid; above it the cells are found with np.unique


def _cells(u, v, cell):
    """Integer uv-cell indices of the visibilities; the conjugate partner is folded onto v >= 0."""
    neg = v < 0
    u = np.where(neg, -u, u)
    v = np.where(neg, -v, v)
    return np.floor(u / cell).astype(np.int64), np.floor(v / cell).astype(np.int64)


class _Density:
    """Summed natural weight per uv cell. add() then lookup(); dense grid when it is small, otherwise sorted unique keys."""

    def __init__(self, iu_min, iu_max, iv_max):
        self.iu_min = iu_min
        self.nv = iv_max + 1
        size = (iu_max - iu_min + 1) * self.nv
        self.dense = size <= _DENSE_CELLS
        self.grid = np.zeros(size, dtype=np.float64) if self.dense else {}

    def _key(self, iu, iv):
        return (iu - self.iu_min) * self.nv + iv

    def add(self, iu, iv, w):
        key = self._key(iu, iv)
        if self.dense:
            self.grid += np.bincount(key, weights=w, minlength=self.grid.size)
        else:
            uk, inv = np.unique(key, return_inverse=True)
            for k, s in zip(uk, np.bincount(inv, weights=w)):
                self.grid[int(k)] = self.grid.get(int(k), 0.0) + s

    def lookup(self, iu, iv):
        key = self._key(iu, iv)
        if self.dense:
            return self.grid[key]
        return np.fromiter((self.grid[int(k)] for k in key), dtype=np.float64, count=len(key))

    def sum_squares(self):
        return float(np.sum(self.grid ** 2)) if self.dense else float(sum(s * s for s in self.grid.values()))


def local_cell_lambda(pb, header):
    """uv cell of the local NUFFT image [wavelengths]: 1 / (N * |CDELT2|) with N the larger side of the local primary-beam images ``pb`` (nbeam, H, W),
    the grid on which the models transform the visibilities of each beam block."""
    n = max(int(x) for x in np.shape(pb)[-2:])
    return 1.0 / (n * np.radians(abs(float(header["CDELT2"]))))


def briggs_sigma(sigma_I, uu, vv, flag_I, nvis, frequency, robust, cell_lambda, mode="block", renormalise=True):
    """Briggs-weighted ``sigma_I`` (same shape and dtype as the input; the input is not modified).

    Parameters: sigma_I (nchan, nbeam, nvis_max) [Jy]; uu, vv (nbeam, nvis_max) [m]; flag_I (nchan, nbeam, nvis_max);
    nvis (nbeam,); frequency (nchan,) [Hz]; robust: R; cell_lambda: uv cell [wavelengths] (see local_cell_lambda); mode: "block" (default) or "global".
    Returns (new_sigma_I, info) with info = {"noise_ratio", "mean_multiplier_by_uv_bin"} (the noise of the dirty image relative to natural weighting,
    and the mean weight multiplier w'/w in the projected-length bins BINS_M, both over all the channels).
    """
    if mode not in ("block", "global"):
        raise ValueError(f"mode must be 'block' or 'global', got {mode!r}")
    if not np.isfinite(robust):
        raise ValueError("robust must be finite")
    if not cell_lambda > 0:
        raise ValueError("cell_lambda must be positive")
    sigma_I = np.asarray(sigma_I)
    out = np.array(sigma_I, copy=True)
    nchan, nbeam, _ = sigma_I.shape
    frequency = np.asarray(frequency, dtype=np.float64).reshape(-1)
    k = (5.0 * 10.0 ** (-float(robust))) ** 2
    sum_w = sum_wp = sum_wp2_over_w = 0.0
    bin_sum = np.zeros(len(BINS_M) - 1)
    bin_cnt = np.zeros(len(BINS_M) - 1)
    for c in range(nchan):
        lam = float(c_light.value) / float(frequency[c])
        blocks = []                                           # (b, n, use, w, iu, iv, r_m)
        for b in range(nbeam):
            n = int(nvis[b])
            if n <= 0:
                continue
            use = ~np.asarray(flag_I[c, b, :n], dtype=bool)
            if not use.any():
                continue
            sig = np.asarray(sigma_I[c, b, :n], dtype=np.float64)
            w = 1.0 / sig ** 2
            u = np.asarray(uu[b, :n], dtype=np.float64)
            v = np.asarray(vv[b, :n], dtype=np.float64)
            iu, iv = _cells(u / lam, v / lam, cell_lambda)
            blocks.append((b, n, use, w, iu, iv, np.hypot(u, v)))
        if not blocks:
            continue
        if mode == "global":
            iu_all = np.concatenate([x[4][x[2]] for x in blocks])
            iv_all = np.concatenate([x[5][x[2]] for x in blocks])
            dens = _Density(int(iu_all.min()), int(iu_all.max()), int(iv_all.max()))
            for (_, _, use, w, iu, iv, _) in blocks:
                dens.add(iu[use], iv[use], w[use])
            total_w = sum(float(x[3][x[2]].sum()) for x in blocks)
            f2 = k * total_w / dens.sum_squares()
            wps = []
            for (_, _, use, w, iu, iv, _) in blocks:
                rho = np.zeros(len(w))
                rho[use] = dens.lookup(iu[use], iv[use])
                wps.append(w / (1.0 + rho * f2))
            factor = total_w / sum(float(wp[x[2]].sum()) for wp, x in zip(wps, blocks)) if renormalise else 1.0
            wps = [wp * factor for wp in wps]
        else:
            wps = []
            for (_, _, use, w, iu, iv, _) in blocks:
                dens = _Density(int(iu[use].min()), int(iu[use].max()), int(iv[use].max()))
                dens.add(iu[use], iv[use], w[use])
                f2 = k * float(w[use].sum()) / dens.sum_squares()
                rho = np.zeros(len(w))
                rho[use] = dens.lookup(iu[use], iv[use])
                wp = w / (1.0 + rho * f2)
                if renormalise:
                    wp = wp * (float(w[use].sum()) / float(wp[use].sum()))
                wps.append(wp)
        for (b, n, use, w, iu, iv, r_m), wp in zip(blocks, wps):
            out[c, b, :n] = (1.0 / np.sqrt(wp)).astype(out.dtype)
            sum_w += float(w[use].sum())
            sum_wp += float(wp[use].sum())
            sum_wp2_over_w += float((wp[use] ** 2 / w[use]).sum())
            idx = np.digitize(r_m[use], BINS_M) - 1
            ratio = (wp / w)[use]
            for j in range(len(BINS_M) - 1):
                sel = idx == j
                bin_sum[j] += float(ratio[sel].sum())
                bin_cnt[j] += int(sel.sum())
    noise_ratio = float(np.sqrt(sum_wp2_over_w) / sum_wp * np.sqrt(sum_w)) if sum_wp > 0 else 1.0
    return out, {"noise_ratio": noise_ratio, "mean_multiplier_by_uv_bin": bin_sum / np.maximum(bin_cnt, 1)}


def apply_briggs(vis, robust, cell_lambda, mode="block", renormalise=True):
    """A copy of the VisIData with the Briggs-weighted ``sigma_I`` (the other arrays are shared, not copied)."""
    sigma, info = briggs_sigma(vis.sigma_I, vis.uu, vis.vv, vis.flag_I, vis.nvis, vis.frequency, robust,
                               cell_lambda=cell_lambda, mode=mode, renormalise=renormalise)
    mult = " ".join(f"{int(a)}-{int(b)}:{m:.3f}" for a, b, m in zip(BINS_M[:-1], BINS_M[1:], info["mean_multiplier_by_uv_bin"]))
    logger.info(f"[briggs] R={robust:g} cell={cell_lambda:g} lambda mode={mode}: noise vs natural x{info['noise_ratio']:.3f}; "
                f"mean weight multiplier by projected |uv| bin (m) {mult}")
    return dataclasses.replace(vis, sigma_I=sigma)
