"""Single-dish (SD) data term with a padded, mirrored image boundary.

The legacy SD term of Classic3D / Classic3D_optimized / Classic3D_gram is ``fft2(x * taper) * beam`` on the image grid itself: a circular
convolution (emission at one edge leaks to the opposite one) of a tapered model compared with an untapered SD image. The visibility term has no
such problem, the primary beam falls to ~0 before the image edge; the SD data are not attenuated, they are cut off sharply at the border.

Here (``sd_padding_fraction`` f > 0): the model is continued outside the image by mirroring it (numpy "reflect", the border pixel is not repeated),
put on a grid (1 + f) times larger, convolved with the SD beam by FFT without wrap-around, cropped to the image and compared with the SD image.
No taper. The normalisation is that of the circular term, 0.5 * lambda_sd * cell^4 * N_pix * sum(r^2), so lambda_sd keeps its meaning.
The Laplacian regulariser is not part of this module.

``SDTerm.loss`` is differentiable (Classic3D, Classic3D_optimized: autograd); ``SDTerm.loss_grad`` has the analytic gradient (Classic3D_gram: the
adjoint of the mirror is a fold-back). Both give the same numbers.
"""
import numpy as np
import torch
from scipy.fft import next_fast_len

from ivis.logger import logger


def mirror_index(n, margin, device):
    """Source index of each pixel of the padded axis [-margin, n + margin): -k -> k and n - 1 + k -> n - 1 - k."""
    index = torch.arange(-margin, n + margin, device=device).abs()
    return torch.where(index > n - 1, 2 * (n - 1) - index, index)


def mirror_pad(image, margin):
    rows = mirror_index(image.shape[0], margin, image.device)
    cols = mirror_index(image.shape[1], margin, image.device)
    return image[rows[:, None], cols[None, :]]


def mirror_fold(padded, ny, nx, margin):
    """Adjoint of ``mirror_pad``: every padded pixel is added back to its source pixel."""
    rows = mirror_index(ny, margin, padded.device)
    cols = mirror_index(nx, margin, padded.device)
    out = padded.new_zeros((ny, nx))
    out.index_put_((rows[:, None], cols[None, :]), padded, accumulate=True)
    return out


class SDTerm:
    """The SD term of one channel. Built from the FFT inputs the imager provides: fftsd = cell^2 fft2(sd) and fftbeam = |fft2(beam)|."""

    def __init__(self, fftsd, fftbeam, scale, padding_fraction, device):
        fftsd = torch.as_tensor(fftsd).to(device).to(torch.complex64)
        fftbeam = torch.as_tensor(fftbeam).to(device).to(torch.complex64)
        ny, nx = fftsd.shape
        self.shape, self.scale, self.npix = (ny, nx), scale, ny * nx
        self.padded = tuple(next_fast_len(min(2 * n - 1, int(np.ceil((1.0 + padding_fraction) * n)))) for n in (ny, nx))
        self.oy, self.ox = (self.padded[0] - ny) // 2, (self.padded[1] - nx) // 2
        self.margin = min(self.oy, self.ox, ny - 1, nx - 1)      # mirror margin = largest lag of the beam kernel = free padding on each side
        self.sd = torch.nan_to_num(torch.fft.ifft2(fftsd).real / scale)
        # beam kernel (zero phase, peak at [0, 0], periodic on the image grid) for the lags -margin..margin, on the padded grid
        kernel = torch.fft.ifft2(fftbeam).real
        lag = torch.arange(-self.margin, self.margin + 1, device=device)
        embedded = torch.zeros(self.padded, device=device)
        embedded[(lag % self.padded[0])[:, None], (lag % self.padded[1])[None, :]] = kernel[(lag % ny)[:, None], (lag % nx)[None, :]]
        self.spectrum = torch.fft.rfft2(embedded).real
        logger.info(f"SD term: padded grid {self.padded}, mirror margin {self.margin} px, beam kernel sum {float(embedded.sum()):.4f}, no taper")

    def _convolve(self, padded_image):
        return torch.fft.irfft2(torch.fft.rfft2(padded_image) * self.spectrum, s=self.padded)

    def model(self, x):
        """Model seen by the SD beam, on the image area."""
        (ny, nx), m = self.shape, self.margin
        padded = x.new_zeros(self.padded)
        padded[self.oy - m:self.oy + ny + m, self.ox - m:self.ox + nx + m] = mirror_pad(x, m)
        return self._convolve(padded)[self.oy:self.oy + ny, self.ox:self.ox + nx]

    def loss(self, x, lam, subtract_target=True):
        """Differentiable loss of the channel image x (ny, nx). subtract_target=False: the quadratic part only (normal operator)."""
        r = self.model(x) - (self.sd if subtract_target else 0.0)
        return 0.5 * lam * self.scale ** 2 * self.npix * (r * r).sum()

    def loss_grad(self, x, lam, want_grad, subtract_target=True):
        """Loss (float) and analytic gradient (tensor like x, or None)."""
        (ny, nx), m = self.shape, self.margin
        r = self.model(x) - (self.sd if subtract_target else 0.0)
        k = lam * self.scale ** 2 * self.npix
        loss = 0.5 * k * float((r.double() ** 2).sum())
        if not want_grad:
            return loss, None
        padded = x.new_zeros(self.padded)
        padded[self.oy:self.oy + ny, self.ox:self.ox + nx] = r
        full = self._convolve(padded)                                         # the beam is even: it is its own adjoint
        return loss, mirror_fold(full[self.oy - m:self.oy + ny + m, self.ox - m:self.ox + nx + m], ny, nx, m) * k


def sd_term(owner, fftsd, fftbeam, scale, padding_fraction, device):
    """The SDTerm of this SD plane, built once and kept on ``owner`` (the model instance, task-local)."""
    cache = owner.__dict__.setdefault("_sd_terms", {})
    ids = [(a.data_ptr() if isinstance(a, torch.Tensor) else a.__array_interface__["data"][0]) for a in (fftsd, fftbeam)]
    key = (*ids, tuple(fftsd.shape), float(padding_fraction), str(device))
    if key not in cache:
        cache[key] = SDTerm(fftsd, fftbeam, scale, padding_fraction, device)
    return cache[key]
