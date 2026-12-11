"""Tests for Frequency Band Energy transform."""

from __future__ import annotations

import numpy as np
import pytest
from numpy import timedelta64

import dascore as dc
import dascore.units as ureg
from dascore.exceptions import UnitError
from dascore.transform.fbe import Fbe


class TestFBE:
    """Tests for Frequency-Band Energy transform."""

    def test_runs_time_filter(self, random_patch):
        """Ensure FBE runs along the time dimension."""
        out = random_patch.fbe(time=(10, 100), window=0.01, step=0.01, db=False)

        assert out.dims == random_patch.dims
        assert out.attrs.data_type == "frequency_band_energy"

    def test_runs_distance_filter(self, random_patch):
        """Ensure FBE runs along the distance dimension."""
        out = random_patch.fbe(distance=(0.01, 0.05), window=5, step=1, db=False)

        assert out.dims == random_patch.dims
        assert out.attrs.data_type == "frequency_band_energy"

    def test_db_false_matches_expected_rms(self, random_patch):
        """Ensure db=False returns filtered rolling RMS."""
        kwargs = {"time": (10, 100)}

        out = random_patch.fbe(**kwargs, window=0.01, step=0.01, db=False)

        filtered = random_patch.pass_filter(**kwargs)
        expected = (filtered**2).rolling(time=0.01, step=0.01).mean() ** 0.5

        assert np.allclose(out.data, expected.data, equal_nan=True)

    def test_single_squared_in_double(self):
        """Single samples whose square single cannot hold keep a finite energy."""
        time = np.arange(0, 4, 1 / 250)
        data = 1e20 * np.sin(2 * np.pi * 15 * time)
        patch = dc.Patch(data=data, coords={"time": time}, dims=("time",))
        out, expected = (
            patch.new(data=data.astype(x)).fbe(time=(10, 20), window=0.1, db=False)
            for x in (np.float32, np.float64)
        )
        assert out.dtype == np.float32
        np.testing.assert_allclose(out.data, expected.data, rtol=1e-5)

    def test_db_true_matches_expected_db(self, random_patch):
        """Ensure db=True converts filtered rolling RMS to dB."""
        kwargs = {"time": (10, 100)}

        out = random_patch.fbe(**kwargs, window=0.01, step=0.01, db=True)

        filtered = random_patch.pass_filter(**kwargs)
        rms = (filtered**2).rolling(time=0.01, step=0.01).mean() ** 0.5
        expected = 20 * rms.log10()

        assert np.allclose(out.data, expected.data, equal_nan=True)

    def test_attrs_when_not_db(self, random_patch):
        """Ensure non-db output metadata are set."""
        out = random_patch.fbe(time=(10, 100), window=0.01, step=0.01, db=False)

        assert out.attrs.data_type == "frequency_band_energy"

    def test_attrs_when_db(self, random_patch):
        """Ensure db output metadata are set."""
        out = random_patch.fbe(time=(10, 100), window=0.01, step=0.01, db=True)

        assert out.attrs.data_type == "frequency_band_energy"
        assert out.attrs.data_units == ureg.dB

    def test_step_defaults_to_inverse_sampling_rate(self, random_patch):
        """Ensure step defaults to the coordinate sampling interval."""
        sample_rate = 1.0 / (random_patch.get_coord("time").step / timedelta64(1, "s"))
        step = 1.0 / sample_rate

        out = random_patch.fbe(time=(10, 100), window=0.01, step=None, db=False)
        filtered = random_patch.pass_filter(time=(10, 100))
        expected = (filtered**2).rolling(time=0.01, step=step).mean() ** 0.5

        assert np.allclose(out.data, expected.data, equal_nan=True)

    def test_open_ended_lowpass_filter(self, random_patch):
        """Ensure open-ended lowpass filters are accepted."""
        out = random_patch.fbe(time=(None, 100), window=0.01, step=0.01, db=False)

        assert out.attrs.data_type == "frequency_band_energy"

    def test_open_ended_highpass_filter(self, random_patch):
        """Ensure open-ended highpass filters are accepted."""
        out = random_patch.fbe(time=(10, None), window=0.01, step=0.01, db=False)

        assert out.attrs.data_type == "frequency_band_energy"

    def test_invalid_frequency_range_raises(self, random_patch):
        """Ensure invalid filter ranges raise."""
        with pytest.raises(ValueError):
            random_patch.fbe(time=(100, 10), window=0.01, step=0.01)

    def test_missing_filter_kwargs_raise(self, random_patch):
        """Ensure a filter dimension must be supplied."""
        with pytest.raises(ValueError):
            random_patch.fbe(window=0.01, step=0.01)

    def test_multiple_filter_kwargs_raise(self, random_patch):
        """Ensure only one filter dimension can be supplied."""
        with pytest.raises(ValueError):
            random_patch.fbe(
                time=(10, 100),
                distance=(0.01, 0.05),
                window=0.01,
                step=0.01,
            )


class TestFbeMetadata:
    """fbe works out its result from metadata alone."""

    def test_step_shortens_the_axis(self, random_patch):
        """A step of five samples keeps every fifth window."""
        fbe = Fbe(window=0.1, step=0.02, time=(10, 50))
        out, _ = fbe.get_metadata(random_patch.drop_data())
        assert out.shape == (300, 400)
        assert out.attrs.data_type == "frequency_band_energy"
        assert out.dtype == fbe(random_patch).dtype == np.float64

    def test_single_row_rolls_with_pandas(self, random_patch):
        """A patch with one row rolls as `rolling` rolls it, through pandas."""
        row = random_patch.isel(distance=slice(0, 1))
        filtered = row.pass_filter(time=(10, 50))
        mean = (filtered**2).rolling(time=0.1, step=0.004).mean()
        expected = 20 * np.log10(np.asarray((mean**0.5).data))
        out = row.fbe(time=(10, 50), window=0.1)
        assert np.array_equal(out.data, expected, equal_nan=True)

    def test_offset_units_refused(self, random_patch):
        """Temperatures cannot be squared, as the energy squares the data."""
        with pytest.raises(UnitError, match="offset units"):
            random_patch.set_units("degC").fbe(time=(10, 50), window=0.1)

    @pytest.mark.parametrize("step", (None, 0.008, 0.02, 0.1, 0.3))
    @pytest.mark.parametrize("rows", (1, 3), ids=("pandas", "numpy"))
    def test_halo_is_the_empty_start(self, random_patch, step, rows):
        """A sample is NaN where what `halo` says it reads lies before the patch."""
        patch = random_patch.isel(distance=slice(0, rows))
        fbe = Fbe(window=0.1, step=step, time=(10, 50))
        _, plan = fbe.get_metadata(patch.drop_data())
        (axis, (before, after)), *others = fbe.halo(plan).items()
        # A rolling window of 25 samples reads 24 before the one it fills.
        assert (axis, before, after, others) == (patch.get_axis("time"), 24, 0, [])
        empty = np.isnan(fbe(patch).data).all(axis=0)
        # Each sample kept is `step` samples of the patch on from the last.
        reaches_past = np.arange(empty.size) * plan["step"] < before
        assert reaches_past.any() and np.array_equal(empty, reaches_past)
