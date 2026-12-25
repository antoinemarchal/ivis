import shutil

import numpy as np
import pytest

casacore_tables = pytest.importorskip("casacore.tables")

from ivis.readers import CasacoreReader, CasacoreReaderSPW

FREQS = 1.4190e9 + 2.3148e3 * np.arange(3)
NROW = 4
XX, YY = 1.0 + 2.0j, 3.0 - 1.0j
SIGMA_XX, SIGMA_YY = 3.0, 4.0


def write_ms(path, telescope, correlations=(XX, YY)):
    """Minimal MS: one SPW, one field, constant correlations."""
    npol = len(correlations)
    td = casacore_tables.maketabdesc([casacore_tables.makearrcoldesc("DATA", 0j, ndim=2, valuetype="complex")])
    t = casacore_tables.default_ms(str(path), td)
    t.addrows(NROW)
    t.putcol("UVW", np.array([[100.0, 50.0, 0.0]]) * np.arange(1, NROW + 1)[:, None])
    t.putcol("ANTENNA1", np.zeros(NROW, int))
    t.putcol("ANTENNA2", np.arange(1, NROW + 1))
    t.putcol("DATA", np.tile(np.array(correlations), (NROW, FREQS.size, 1)))
    t.putcol("FLAG", np.zeros((NROW, FREQS.size, npol), bool))
    t.putcol("SIGMA", np.tile([SIGMA_XX, SIGMA_YY][:npol], (NROW, 1)))
    t.close()
    for name, cells in {
        "SPECTRAL_WINDOW": {"NUM_CHAN": FREQS.size, "CHAN_FREQ": FREQS},
        "DATA_DESCRIPTION": {"SPECTRAL_WINDOW_ID": 0},
        "FIELD": {"PHASE_DIR": np.radians([[80.0, -69.0]])},
        "OBSERVATION": {"TELESCOPE_NAME": telescope},
    }.items():
        with casacore_tables.table(f"{path}/{name}", readonly=False, ack=False) as sub:
            sub.addrows(1)
            for column, value in cells.items():
                sub.putcell(column, 0, value)


@pytest.fixture(params=[CasacoreReader, CasacoreReaderSPW])
def reader_class(request):
    return request.param


@pytest.fixture
def warnings_seen(monkeypatch):
    seen = []
    monkeypatch.setattr("ivis.readers.ms_casacore.logger.warning", seen.append)
    return seen


@pytest.mark.parametrize("n_workers", [0, 2])
@pytest.mark.parametrize("stokes_i, factor", [("mean", 0.5), ("sum", 1.0)])
def test_visibilities_and_noise_follow_the_convention(tmp_path, reader_class, stokes_i, factor, n_workers):
    write_ms(tmp_path / "beam00.ms", "ASKAP")
    reader = reader_class(prefer_weight_spectrum=False, stokes_i=stokes_i, n_workers=n_workers)
    slabs = [vis for _, _, vis in reader.iter_channel_slabs(str(tmp_path), slab=2)]
    for vis in [reader.read_blocks_I(str(tmp_path))] + slabs:
        np.testing.assert_allclose(vis.data_I, factor * (XX + YY))
        np.testing.assert_allclose(vis.sigma_I, factor * np.hypot(SIGMA_XX, SIGMA_YY))


def test_default_is_the_mean(tmp_path, reader_class):
    write_ms(tmp_path / "beam00.ms", "MeerKAT")
    vis = reader_class(prefer_weight_spectrum=False).read_blocks_I(str(tmp_path))
    np.testing.assert_allclose(vis.data_I, (XX + YY) / 2)


@pytest.mark.parametrize("telescope, stokes_i, count", [("ASKAP", "mean", 1), ("ASKAP", "sum", 0), ("MeerKAT", "mean", 0)])
def test_warns_once_for_askap_read_as_the_mean(tmp_path, reader_class, warnings_seen, telescope, stokes_i, count):
    write_ms(tmp_path / "beam00.ms", telescope)
    reader = reader_class(prefer_weight_spectrum=False, stokes_i=stokes_i)
    for _ in reader.iter_channel_slabs(str(tmp_path), slab=1):
        pass
    assert len(warnings_seen) == count


def test_unknown_convention_is_refused(tmp_path, reader_class):
    write_ms(tmp_path / "beam00.ms", "ASKAP")
    with pytest.raises(ValueError, match="stokes_i"):
        reader_class(stokes_i="half").read_blocks_I(str(tmp_path))


def test_one_correlation_is_read_as_it_is_without_a_warning(tmp_path, reader_class, warnings_seen):
    write_ms(tmp_path / "beam00.ms", "ASKAP", correlations=(XX,))
    for stokes_i in ("mean", "sum"):
        vis = reader_class(prefer_weight_spectrum=False, stokes_i=stokes_i).read_blocks_I(str(tmp_path))
        np.testing.assert_allclose(vis.data_I, XX)
    assert not warnings_seen


def test_missing_observation_table_does_not_stop_the_read(tmp_path, reader_class, warnings_seen):
    write_ms(tmp_path / "beam00.ms", "ASKAP")
    shutil.rmtree(tmp_path / "beam00.ms" / "OBSERVATION")
    vis = reader_class(prefer_weight_spectrum=False).read_blocks_I(str(tmp_path))
    np.testing.assert_allclose(vis.data_I, (XX + YY) / 2)
    assert not warnings_seen
