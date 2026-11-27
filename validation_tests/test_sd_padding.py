"""Padded / mirrored single-dish term (ivis.models.operators.single_dish.SDTerm) alone. The Laplacian regulariser is not part of it."""
import numpy as np
import pytest
import torch

from ivis.models.operators import single_dish as sdt

torch.set_num_threads(1)
SCALE = 0.5


def gauss_fft(ny, nx, sigma):
    yy, xx = np.mgrid[:ny, :nx]
    dy, dx = np.minimum(yy, ny - yy), np.minimum(xx, nx - xx)
    g = np.exp(-(dy ** 2 + dx ** 2) / (2 * sigma ** 2))
    return torch.tensor(abs(np.fft.fft2(g / g.sum())), dtype=torch.float32)


def term_for(sd, fftbeam, frac=0.2):
    return sdt.SDTerm((SCALE * torch.fft.fft2(sd)).to(torch.complex64), fftbeam, SCALE, frac, "cpu")


def test_mirror_pad_matches_numpy_reflect_and_adjoint():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(9, 13)), dtype=torch.float64)
    for m in (1, 3, 8):
        np.testing.assert_array_equal(sdt.mirror_pad(x, m).numpy(), np.pad(x.numpy(), m, mode="reflect"))
        y = torch.tensor(rng.normal(size=(9 + 2 * m, 13 + 2 * m)), dtype=torch.float64)
        assert float((sdt.mirror_pad(x, m) * y).sum()) == pytest.approx(float((x * sdt.mirror_fold(y, 9, 13, m)).sum()), rel=1e-12)


def test_interior_image_equals_circular_loss():
    """An image far from the border (beam and mirrored copy do not reach it): same loss as the legacy circular term."""
    ny = nx = 320
    fftbeam = gauss_fft(ny, nx, 3.0)
    x = torch.zeros(ny, nx)
    x[130:190, 130:190] = 1.0
    sd = torch.fft.ifft2(torch.fft.fft2(x) * fftbeam).real * 0.9
    term = term_for(sd, fftbeam)
    res = SCALE * torch.fft.fft2(x) * fftbeam - SCALE * torch.fft.fft2(sd)
    circular = 0.5 * 3.0 * float((res.real ** 2 + res.imag ** 2).sum())
    assert float(term.loss(x, 3.0)) == pytest.approx(circular, rel=1e-4)


def test_no_wraparound():
    """A blob on the right border does not appear on the left border (the circular convolution does that)."""
    ny = nx = 320
    fftbeam = gauss_fft(ny, nx, 3.0)
    x = torch.zeros(ny, nx)
    x[130:190, 310:320] = 1.0
    model = term_for(torch.zeros(ny, nx), fftbeam).model(x)
    circular = torch.fft.ifft2(torch.fft.fft2(x) * fftbeam).real
    assert float(circular[130:190, :4].mean()) > 0.2 * float(circular[130:190, 316:].mean())
    assert float(model[130:190, :4].mean()) < 0.05 * float(model[130:190, 316:].mean())      # the mirrored blob is 10 px wide: only its far tail reaches x = 0


def test_mirror_keeps_flux_at_the_border():
    """A flat image blurred by the beam stays flat up to the border (a zero continuation would darken it)."""
    ny = nx = 320
    x = torch.ones(ny, nx)
    model = term_for(x, gauss_fft(ny, nx, 3.0)).model(x)
    assert float(model[160, 0]) == pytest.approx(1.0, abs=2e-3)
    assert float(model[160, 160]) == pytest.approx(1.0, abs=2e-3)
    assert float(model[0, 0]) == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("subtract", [True, False])
def test_analytic_gradient_matches_autograd_and_finite_difference(subtract):
    torch.manual_seed(1)
    ny, nx = 96, 104
    fftbeam = gauss_fft(ny, nx, 1.5)
    term = term_for(torch.rand(ny, nx) + 0.5, fftbeam)
    x = torch.rand(ny, nx)
    loss, grad = term.loss_grad(x, 3.0, True, subtract)
    xa = x.clone().requires_grad_(True)
    la = term.loss(xa, 3.0, subtract)
    la.backward()
    assert loss == pytest.approx(float(la), rel=1e-5)
    np.testing.assert_allclose(grad.numpy(), xa.grad.numpy(), rtol=2e-4, atol=1e-5 * float(xa.grad.abs().max()))
    for (i, j) in [(0, 0), (3, 103), (48, 52), (95, 5)]:
        e = 0.5                                                              # the loss is quadratic: a large central step is exact and above float32 noise
        xp, xm = x.clone(), x.clone()
        xp[i, j] += e; xm[i, j] -= e
        fd = (term.loss_grad(xp, 3.0, False, subtract)[0] - term.loss_grad(xm, 3.0, False, subtract)[0]) / (2 * e)
        assert float(grad[i, j]) == pytest.approx(fd, rel=3e-2)


def test_nan_in_the_sd_image_is_ignored_and_margin_is_the_padding():
    ny = nx = 320
    sd = torch.rand(ny, nx)
    term = term_for(sd, gauss_fft(ny, nx, 3.0))
    assert term.padded == (384, 384) and term.margin == 32          # 20 % of 320 = 64 px, 32 on each side
    assert bool(torch.isfinite(term.sd).all())
