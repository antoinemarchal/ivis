"""The padded SD term inside Classic3D, Classic3D_optimized and Classic3D_gram: same numbers, legacy unchanged, normal operator consistent."""
import numpy as np
import pytest
import torch

from ivis.models import Classic3D
from ivis.models.classic3D_gram import Classic3D_gram
from ivis.models.classic3D_optimized import Classic3D_optimized

from test_classic3d_gram import case, evaluate

torch.set_num_threads(1)

SHAPE = (24, 28)
BEAMS = ((16, 18), (16, 18), (18, 16))


def smooth_inputs(x, params):
    """Physical-looking SD inputs: a smooth SD image and a Gaussian beam spectrum (the random ones of case() would not be a beam)."""
    ny, nx = SHAPE
    yy, xx = np.mgrid[:ny, :nx]
    dy, dx = np.minimum(yy, ny - yy), np.minimum(xx, nx - xx)
    g = np.exp(-(dy ** 2 + dx ** 2) / (2 * 1.2 ** 2))
    fftbeam = abs(np.fft.fft2(g / g.sum())).astype('float32')
    rng = np.random.default_rng(5)
    sd = rng.uniform(0.5, 1.5, SHAPE).astype('float32')
    scale = params['cell_size'] ** 2
    fftsd = (scale * np.fft.fft2(np.broadcast_to(sd, x.shape), axes=(-2, -1))).astype('complex64')
    params = dict(params, fftbeam=np.broadcast_to(fftbeam, x.shape).copy(), fftsd=fftsd)
    return params


def make(cls, lam_r):
    if cls is Classic3D:
        return Classic3D(lambda_r=lam_r)
    return cls(lambda_r=lam_r, nufft_eps=1e-6)


def contribution(cls, x, params, extra, dtype=torch.float64):
    """SD + (unchanged) regulariser part of the objective and gradient: full objective minus the visibility-only one of the same class."""
    full = make(cls, 0.02)
    vis = make(cls, 0.0)
    f1, g1 = evaluate(full, x, dict(params, **extra), dtype)
    f0, g0 = evaluate(vis, x, dict(params, lambda_sd=0.0), dtype)
    return f1 - f0, g1 - g0


MODES = [dict(sd_padding_fraction=0.2)]


@pytest.mark.parametrize("mode", MODES)
def test_three_models_give_the_same_sd_term(mode):
    x, params = case(shape=SHAPE, beam_shapes=BEAMS)
    params = smooth_inputs(x, params)
    params["lambda_sd"] = 0.03
    ref_f, ref_g = contribution(Classic3D_gram, x, params, mode)
    for cls in (Classic3D, Classic3D_optimized):
        f, g = contribution(cls, x, params, mode)
        torch.testing.assert_close(f, ref_f, rtol=2e-4, atol=1e-6)
        torch.testing.assert_close(g, ref_g, rtol=2e-4, atol=2e-4 * float(ref_g.abs().max()))


@pytest.mark.parametrize("cls", [Classic3D, Classic3D_optimized, Classic3D_gram])
def test_legacy_defaults_are_untouched(cls):
    """sd_padding_fraction 0 (the default) gives exactly the objective of the call without the new keys."""
    x, params = case(shape=SHAPE, beam_shapes=BEAMS)
    params = smooth_inputs(x, params)
    model = make(cls, 0.02)
    f0, g0 = evaluate(model, x, params, torch.float64)
    f1, g1 = evaluate(model, x, dict(params, sd_padding_fraction=0.0), torch.float64)
    # two identical float32 NUFFT calls already differ by ~1e-8 of the largest gradient entry: the legacy path must not do worse than that
    assert float(f0) == pytest.approx(float(f1), rel=1e-9)
    assert float((g0 - g1).abs().max()) <= 1e-6 * float(g0.abs().max())


def test_padded_term_equals_the_circular_one_for_an_interior_image():
    """x supported far from the border, no taper (ones): the padded SD term and the legacy circular one give the same loss.
    (The 24 px test image needs a large padding fraction: 0.8 leaves 9 px per side, more than 8 sigma of the 1.2 px beam.)"""
    x, params = case(shape=SHAPE, beam_shapes=BEAMS)
    x = np.zeros_like(x)
    x[:, 8:16, 9:19] = 1.0
    params = smooth_inputs(x, params)
    params["tapper"] = np.ones(SHAPE, dtype="float32")
    mask = np.zeros(SHAPE)
    mask[8:16, 9:19] = 1
    sd = np.fft.ifft2(np.fft.fft2(mask) * params["fftbeam"][0]).real * 0.9
    scale = params["cell_size"] ** 2
    params["fftsd"] = (scale * np.fft.fft2(np.broadcast_to(sd, x.shape), axes=(-2, -1))).astype("complex64")
    params["lambda_sd"] = 1.0
    fa, ga = contribution(Classic3D_gram, x, params, dict(sd_padding_fraction=0.8))
    fb, gb = contribution(Classic3D_gram, x, params, dict(sd_padding_fraction=0.0))
    assert float(fa) == pytest.approx(float(fb), rel=1e-4)
    torch.testing.assert_close(ga, gb, rtol=1e-3, atol=1e-3 * float(gb.abs().max()))


@pytest.mark.parametrize("mode", MODES)
def test_gram_normal_operator_is_consistent_with_the_padded_terms(mode):
    x, params = case(shape=SHAPE, beam_shapes=BEAMS)
    params = smooth_inputs(x, params)
    params["lambda_sd"] = 0.03
    params.update(mode)
    model = Classic3D_gram(lambda_r=0.02, nufft_eps=1e-12, gram_dtype=torch.float64, reprojection_batch_size=2)
    tensor = torch.tensor(x).double()
    f, gradient = evaluate(model, x, params, torch.float64)
    rhs = model.quadratic_rhs(x_shape=x.shape, device="cpu", **params)
    Hx = model.apply_normal_operator(tensor, device="cpu", **params)
    torch.testing.assert_close(Hx - rhs, gradient, rtol=1e-8, atol=1e-8 * float(gradient.abs().max()))
    other = torch.flip(tensor, dims=(1,))
    Hy = model.apply_normal_operator(other, device="cpu", **params)
    torch.testing.assert_close((tensor * Hy).sum(), (other * Hx).sum(), rtol=1e-9, atol=0.0)
    assert float((tensor * Hx).sum()) >= 0


@pytest.mark.parametrize("cls", [Classic3D, Classic3D_optimized, Classic3D_gram])
def test_padded_terms_finite_difference(cls):
    x, params = case(shape=SHAPE, beam_shapes=BEAMS)
    params = smooth_inputs(x, params)
    params["lambda_sd"] = 0.03
    params.update(MODES[0])
    model = make(cls, 0.02)
    f, g = evaluate(model, x, params, torch.float64)
    other = np.random.default_rng(9).normal(size=x.shape)
    h = 1e-4
    fp, _ = evaluate(model, x.astype("float64") + h * other, params, torch.float64)
    fm, _ = evaluate(model, x.astype("float64") - h * other, params, torch.float64)
    assert float((g * torch.tensor(other)).sum()) == pytest.approx(float((fp - fm) / (2 * h)), rel=2e-4)
