import numpy as np
import pytest

casacore_tables = pytest.importorskip("casacore.tables")

from ivis.readers.ms_casacore import (
    iter_blocks_chan_beam_via_slabs,
    iter_blocks_channel_slabs,
    read_ms_blocks_I,
)

REST = 1.42040575177e9
FREQS = 1.4190e9 + 2.3148e3 * np.arange(6)
NROW, NPOL = 4, 2


def write_ms(path, ra_deg, dec_deg, scale):
    """Minimal MS: one SPW, one field, NROW cross-correlation rows, DATA = scale * (channel index + 1)."""
    td = casacore_tables.maketabdesc([casacore_tables.makearrcoldesc("DATA", 0j, ndim=2, valuetype="complex")])
    t = casacore_tables.default_ms(str(path), td)
    t.addrows(NROW)
    t.putcol("UVW", np.tile([[100.0, 50.0, 0.0]], (NROW, 1)) * np.arange(1, NROW + 1)[:, None])
    t.putcol("ANTENNA1", np.zeros(NROW, int))
    t.putcol("ANTENNA2", np.arange(1, NROW + 1))
    data = scale * np.broadcast_to((np.arange(FREQS.size) + 1.0)[None, :, None], (NROW, FREQS.size, NPOL))
    t.putcol("DATA", data.astype(complex))
    t.putcol("FLAG", np.zeros((NROW, FREQS.size, NPOL), bool))
    t.putcol("SIGMA", np.ones((NROW, NPOL)))
    t.putcol("WEIGHT", np.ones((NROW, NPOL)))
    t.close()
    with casacore_tables.table(str(path) + "/SPECTRAL_WINDOW", readonly=False, ack=False) as s:
        s.addrows(1)
        s.putcell("NUM_CHAN", 0, FREQS.size)
        s.putcell("CHAN_FREQ", 0, FREQS)
        s.putcell("CHAN_WIDTH", 0, np.full(FREQS.size, FREQS[1] - FREQS[0]))
    with casacore_tables.table(str(path) + "/DATA_DESCRIPTION", readonly=False, ack=False) as d:
        d.addrows(1)
        d.putcell("SPECTRAL_WINDOW_ID", 0, 0)
    with casacore_tables.table(str(path) + "/FIELD", readonly=False, ack=False) as f:
        f.addrows(1)
        f.putcell("PHASE_DIR", 0, np.radians([[ra_deg, dec_deg]]))


@pytest.fixture
def ms_root(tmp_path):
    for bi, scale in enumerate((1.0, 10.0)):
        block = tmp_path / f"block{bi}"
        block.mkdir()
        write_ms(block / "beam00.ms", 80.0, -69.0, scale)
    return str(tmp_path)


def test_iter_blocks_channel_slabs_matches_full_read(ms_root):
    ref = read_ms_blocks_I(ms_root, chan_sel=slice(0, 6), mode="stack")
    got = list(iter_blocks_channel_slabs(ms_root, chan_sel=slice(0, 6), slab=4))
    assert [(bi, c0, c1) for bi, _, c0, c1, _ in got] == [(0, 0, 4), (0, 4, 6), (1, 0, 4), (1, 4, 6)]
    for bi, _, c0, c1, vis in got:
        np.testing.assert_allclose(vis.velocity, ref.velocity[c0:c1])
        np.testing.assert_allclose(vis.data_I[:, 0], ref.data_I[c0:c1, bi])

    concat = list(iter_blocks_channel_slabs(ms_root, chan_sel=slice(0, 6), slab=4, concat=True))
    assert [(c0, c1) for c0, c1, _ in concat] == [(0, 4), (4, 6)]
    for c0, c1, vis in concat:
        np.testing.assert_allclose(vis.data_I, ref.data_I[c0:c1])


def test_iter_blocks_chan_beam_via_slabs_matches_full_read(ms_root):
    ref = read_ms_blocks_I(ms_root, chan_sel=slice(0, 6), mode="stack")
    n = 0
    for bi, c, b, I, sI, uu, vv, ww in iter_blocks_chan_beam_via_slabs(ms_root, chan_sel=slice(0, 6), slab=4):
        np.testing.assert_allclose(I, ref.data_I[c, bi])
        n += 1
    assert n == 2 * FREQS.size


def test_rest_freq_reaches_the_velocity_axis(ms_root):
    shifted = REST * (1 + 1e-4)
    ref = read_ms_blocks_I(ms_root, chan_sel=slice(0, 6), mode="stack", rest_freq=shifted)
    for _, _, c0, c1, vis in iter_blocks_channel_slabs(ms_root, chan_sel=slice(0, 6), slab=4, rest_freq=shifted):
        np.testing.assert_allclose(vis.velocity, ref.velocity[c0:c1])
