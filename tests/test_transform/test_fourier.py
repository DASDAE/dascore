"""Tests for Fourier transforms."""

from __future__ import annotations

import copy
import gc
import pickle
import tracemalloc
import weakref
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from scipy.fft import next_fast_len
from scipy.signal import detrend, get_window, windows
from scipy.signal import stft as scipy_stft

import dascore as dc
import dascore.proc.coords
from dascore.compat import random_state
from dascore.exceptions import CoordError, ParameterError, PatchError
from dascore.transform.fourier import Dft, Idft, Istft, Stft, dft, idft
from dascore.transform.spectral_descriptors import SpectralCentroid
from dascore.units import get_quantity, get_quantity_str, percent, second
from dascore.utils.misc import iterate
from dascore.warnings import NumpyFallbackWarning

F_0 = 2
seconds = get_quantity("seconds")
# Every dtype a patch may hold numbers in, wider ones where the platform has them.
DTYPES = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "longdouble",
    "clongdouble",
)


@pytest.fixture(scope="session")
def sin_patch():
    """Get the sine wave patch, set units for testing."""
    patch = (
        dc.get_example_patch("sin_wav", sample_rate=100, duration=3, frequency=F_0)
        .set_units(get_quantity("1.0 V"), time="s", distance="m")
        .update_attrs(data_type="strain_rate")
    )
    return patch


@pytest.fixture(scope="session")
def sin_patch_trimmed(sin_patch):
    """Get the sine wave patch trimmed to a non-fast len along time dim."""
    return sin_patch.select(time=(0, -2), samples=True)


@pytest.fixture(scope="session")
def fft_sin_patch_time(sin_patch):
    """Get the sine wave patch, set units for testing."""
    return dft(sin_patch, dim="time")


@pytest.fixture(scope="session")
def fft_sin_patch_all(sin_patch):
    """Get the sine wave patch, set units for testing."""
    return dft(sin_patch, dim=None)


@pytest.fixture(scope="session")
def ifft_sin_patch_time(fft_sin_patch_time):
    """Get the sine wave patch, set units for testing."""
    return idft(fft_sin_patch_time, dim="ft_time")


@pytest.fixture(scope="session")
def ifft_sin_patch_all(fft_sin_patch_all):
    """Get the sine wave patch, set units for testing."""
    return idft(fft_sin_patch_all, dim=None)


@pytest.fixture(scope="session")
def chirp_patch():
    """Get a patch with a linear chirp."""
    patch = dc.examples.chirp(channel_count=2)
    return patch


@pytest.fixture(scope="session")
def chirp_stft_patch(chirp_patch):
    """Perform sensible stft on patch."""
    out = chirp_patch.stft(time=0.5 * seconds)
    return out.update_attrs(history=[])


@pytest.fixture(scope="session")
def chirp_stft_detrend_patch(chirp_patch):
    """Perform stft with detrend on chirp patch."""
    return chirp_patch.stft(time=100, overlap=10, samples=True, detrend=True)


class TestDiscreteFourierTransform:
    """Forward DFT suite."""

    def _assert_spectral_power_matches_patch(self, patch, out, dims, output):
        """Ensure spectral outputs recover the time-domain mean square."""
        dims = patch.dims if dims is None else tuple(iterate(dims))
        old_axes = tuple(patch.get_axis(dim) for dim in dims)
        ft_axes = tuple(out.get_axis(f"ft_{dim}") for dim in dims)
        expected = np.mean(patch.data**2, axis=old_axes)
        spectral_power = np.sum(out.data, axis=ft_axes)
        if output == "PSD":
            bin_volume = np.prod([abs(out.get_coord(f"ft_{dim}").step) for dim in dims])
            spectral_power = spectral_power * bin_volume

        assert np.allclose(spectral_power, expected)

    def _assert_real_output_matches_full_dft(self, patch, out, dims, output, real):
        """Ensure real spectral outputs are not converted to one-sided spectra."""
        dims = patch.dims if dims is None else tuple(iterate(dims))
        real = dims[-1] if real is True else real
        full = patch.dft(dim=dims, real=False, pad=False, output=output)
        real_axis = full.get_axis(f"ft_{real}")
        nonnegative = full.get_coord(f"ft_{real}").values >= 0
        full_ft_axes = tuple(full.get_axis(f"ft_{dim}") for dim in dims)
        out_ft_axes = tuple(out.get_axis(f"ft_{dim}") for dim in dims)
        expected = np.sum(
            np.compress(nonnegative, full.data, axis=real_axis),
            axis=full_ft_axes,
        )
        spectral_power = np.sum(out.data, axis=out_ft_axes)

        assert np.allclose(spectral_power, expected)

    def test_max_frequency(self, fft_sin_patch_time):
        """Ensure when sin wave is input max freq is correct."""
        assert "ft_time" in fft_sin_patch_time.dims
        patch = fft_sin_patch_time
        freq_dim = patch.get_axis("ft_time")
        ar = np.argmax(np.abs(patch.data), freq_dim)
        assert np.allclose(ar, ar[0])
        freqs = patch.get_coord("ft_time").values
        max_freq = np.abs(freqs[ar[0]])
        assert np.isclose(max_freq, F_0, rtol=0.01)

    def test_units(self, fft_sin_patch_time, sin_patch):
        """Ensure units were transformed as expected."""
        time_units = get_quantity(fft_sin_patch_time.get_coord("time").units)
        ft_time_units = get_quantity(fft_sin_patch_time.get_coord("ft_time").units)
        assert 1 / time_units == ft_time_units
        old_data_units = get_quantity(sin_patch.attrs.data_units)
        new_data_units = get_quantity(fft_sin_patch_time.attrs.data_units)
        assert old_data_units * time_units == new_data_units

    def test_drop_non_dimensional_coordinates(self, random_patch_many_coords):
        """
        Non-dimensional coordinates associated with transformed axis should
        be dropped, but those associated with non-transformed axis should remain.

        A dropped one is parked under a private name for idft to restore;
        it is not a coordinate of the transformed patch either way.
        """
        patch = random_patch_many_coords
        # every coord associated with time should be dropped in output.
        # but time itself should be kept as non-dimensional coord.
        coord_to_drop = set(patch.coords.dim_to_coord_map["time"]) - {"time"}
        coords_to_keep = set(patch.coords.coord_map) - coord_to_drop
        # do dft
        out = dft(patch, "time")
        # ensure kept coords are kept and dropped are dropped.
        new_coords = set(out.coords.coord_map)
        assert coord_to_drop.isdisjoint(new_coords)
        assert coords_to_keep.issubset(new_coords)
        # make sure time has no dimensions
        assert out.coords.dim_map["time"] == ()

    def test_real_fft(self, sin_patch):
        """Ensure real fft works."""
        out = sin_patch.dft("time", real=True)
        coord = out.get_coord("ft_time")
        freq_ax = out.get_axis("ft_time")
        assert coord.min() == 0
        ar = np.argmax(np.abs(out.data), axis=freq_ax)
        assert np.allclose(ar, ar[0])
        max_freq = np.abs(coord.values[ar[0]])
        assert np.isclose(max_freq, F_0, rtol=0.01)
        # data shape should be less than before (since real fft)
        ft_shape = out.coord_shapes["ft_time"][0]
        time_shape = sin_patch.coord_shapes["time"][0]
        assert ft_shape == time_shape // 2 or ft_shape == (time_shape // 2 + 1)

    def test_all_dims(self, fft_sin_patch_all):
        """Ensure fft can be done on all axis."""
        patch = fft_sin_patch_all
        assert all(x.startswith("ft_") for x in patch.dims)

    def test_real_multiple_dims(self, sin_patch):
        """Ensure the real axis can be specified."""
        patch = sin_patch
        out = patch.dft(dim=("distance", "time"), real="distance")
        assert all(x.startswith("ft_") for x in out.dims)
        real_coord = out.get_coord("ft_distance")
        assert real_coord.min() == 0

    def test_parseval(self, sin_patch, fft_sin_patch_time):
        """
        Ensure parseval's theorem holds. This means we have scaled the
        transforms correctly.
        """
        pa1, pa2 = sin_patch, fft_sin_patch_time
        vals1 = (pa1**2).integrate("time", definite=True)
        vals2 = (pa2.abs() ** 2).integrate("ft_time", definite=True)
        assert np.allclose(vals1.data, vals2.data)

    def test_idempotent_single_dim(self, fft_sin_patch_time):
        """
        Ensure dft is idempotent for a single dimension.
        """
        out = fft_sin_patch_time.dft("time")
        assert out.equals(fft_sin_patch_time)

    def test_idempotent_does_not_convert_output(self, fft_sin_patch_time):
        """Ensure output is ignored when no new dimensions are transformed."""
        out = fft_sin_patch_time.dft("time", output="AS")

        assert out.equals(fft_sin_patch_time)
        assert out.attrs["_dft_output"] == "FFT"

    def test_idempotent_all_dims(self, fft_sin_patch_all):
        """
        Ensure dft is idempotent for transforms applied to all dims.
        """
        out = fft_sin_patch_all.dft(dim=("time", "distance"))
        assert out.equals(fft_sin_patch_all)

    def test_transform_single_dim(
        self, sin_patch, fft_sin_patch_time, fft_sin_patch_all
    ):
        """
        Ensure dft is idempotent for time, but untransformed axis still gets
        transformed.
        """
        out = fft_sin_patch_time.dft(dim=("time", "distance"))
        assert not out.equals(fft_sin_patch_time)
        assert np.allclose(out.data, fft_sin_patch_all.data)

    def test_datatype_changed(self, fft_sin_patch_time, sin_patch):
        """Ensure the data_type attr is changed after transform."""
        assert sin_patch.attrs.data_type == "strain_rate"
        assert fft_sin_patch_time.attrs.data_type == "fourier_transform"

    def test_dft_output_attr_set(self, fft_sin_patch_time):
        """Ensure the DFT output type is tracked."""
        assert fft_sin_patch_time.attrs["_dft_output"] == "FFT"

    def test_pad(self, sin_patch_trimmed):
        """Ensure patch is padded when requested and not otherwise."""
        trimmed = sin_patch_trimmed
        old_time_len = trimmed.coord_shapes["time"][0]
        dft_pad = trimmed.dft("time")
        dft_no_pad = trimmed.dft("time", pad=False)
        assert dft_pad.shape != dft_no_pad.shape
        assert dft_pad.coord_shapes["ft_time"][0] == next_fast_len(old_time_len)
        assert dft_no_pad.coord_shapes["ft_time"] == trimmed.coord_shapes["time"]

    def test_display(self, fft_sin_patch_time):
        """Ensure a transformed patch returns a str rep."""
        out = str(fft_sin_patch_time)
        assert isinstance(out, str)
        assert out

    @pytest.mark.parametrize(
        ("output", "data_type"),
        [
            ("FFT", "fourier_transform"),
            ("AS", "amplitude_spectrum"),
            ("PS", "power_spectrum"),
            ("PSD", "power_spectral_density"),
        ],
    )
    def test_output_spectral_representations(self, sin_patch, output, data_type):
        """Ensure supported spectral outputs are returned."""
        fft = sin_patch.dft("time", output="FFT")
        out = sin_patch.dft("time", output=output)

        assert out.attrs.data_type == data_type
        assert out.attrs["_dft_output"] == output
        assert out.data.shape == fft.data.shape

    @pytest.mark.parametrize("real", [False, True])
    def test_amplitude_spectrum_scaling(self, sin_patch, real):
        """Ensure AS recovers harmonic amplitudes."""
        out = sin_patch.dft("time", real=real, pad=False, output="AS")
        time_axis = sin_patch.get_axis("time")
        ft_axis = out.get_axis("ft_time")
        sine_amp = np.ptp(sin_patch.data, axis=time_axis) / 2
        expected = sine_amp / 2

        assert np.allclose(np.max(out.data, axis=ft_axis), expected, rtol=0.005)

    @pytest.mark.parametrize("output", ["PS", "PSD"])
    def test_spectral_power_scaling(self, sin_patch, output):
        """Ensure PS and PSD integrate/sum to time-domain mean square."""
        dims = ("time",)
        out = sin_patch.dft("time", pad=False, output=output)

        self._assert_spectral_power_matches_patch(sin_patch, out, dims, output)

    @pytest.mark.parametrize(
        "dims",
        [
            None,
            ("time", "distance"),
        ],
    )
    @pytest.mark.parametrize("output", ["PS", "PSD"])
    def test_spectral_power_scaling_multiple_dims(self, sin_patch, dims, output):
        """Ensure multi-axis spectral outputs recover mean square."""
        out = sin_patch.dft(dim=dims, pad=False, output=output)

        self._assert_spectral_power_matches_patch(sin_patch, out, dims, output)

    @pytest.mark.parametrize(
        ("dims", "real"),
        [
            (("time",), True),
            (("time", "distance"), "time"),
            (("distance", "time"), "distance"),
        ],
    )
    @pytest.mark.parametrize("output", ["PS", "PSD"])
    def test_real_spectral_outputs_match_full_dft_bins(
        self, sin_patch, dims, real, output
    ):
        """Ensure real spectral outputs keep raw nonnegative-frequency bins."""
        out = sin_patch.dft(dim=dims, real=real, pad=False, output=output)

        self._assert_real_output_matches_full_dft(sin_patch, out, dims, output, real)

    @pytest.mark.parametrize("output", ["PS", "PSD"])
    def test_spectral_power_scaling_padded(self, sin_patch_trimmed, output):
        """Ensure default padded spectral outputs use the padded extent."""
        padded = sin_patch_trimmed.pad(time="fft")
        out = sin_patch_trimmed.dft("time", output=output)

        self._assert_spectral_power_matches_patch(padded, out, ("time",), output)

    def test_spectral_output_units(self, sin_patch):
        """Ensure spectral output units are scaled according to output type."""
        data_units = get_quantity(sin_patch.attrs.data_units)
        time_units = get_quantity(sin_patch.get_coord("time").units)

        as_ = sin_patch.dft("time", pad=False, output="AS")
        ps = sin_patch.dft("time", pad=False, output="PS")
        psd = sin_patch.dft("time", pad=False, output="PSD")

        assert get_quantity(as_.attrs.data_units) == data_units
        assert get_quantity(ps.attrs.data_units) == data_units * data_units
        expected_psd_units = data_units * data_units * time_units
        assert get_quantity(psd.attrs.data_units) == expected_psd_units

    def test_time_dft_coord_uses_hz(self, sin_patch):
        """Ensure transformed time coords use Hz rather than reduced 1/s."""
        out = sin_patch.dft("time", pad=False)

        assert get_quantity(out.get_coord("ft_time").units) == get_quantity("Hz")
        assert get_quantity_str(out.get_coord("ft_time").units) == "Hz"

    def test_strain_rate_psd_units_use_hz(self, sin_patch):
        """Ensure strain-rate PSD units use conventional per-Hz units."""
        patch = sin_patch.set_units("strain/s")

        out = patch.dft("time", real=True, pad=False, output="PSD")

        assert get_quantity(out.attrs.data_units) == get_quantity("(strain/s)**2/Hz")
        assert "Hz" in get_quantity_str(out.attrs.data_units)

    @pytest.mark.parametrize("output", ["AS", "PS", "PSD"])
    def test_spectral_output_without_data_units(self, sin_patch, output):
        """Ensure spectral outputs don't invent units without data units."""
        patch = sin_patch.update_attrs(data_units=None)

        out = patch.dft("time", pad=False, output=output)

        assert out.attrs.data_units is None

    def test_output_is_case_insensitive(self, sin_patch):
        """Ensure output names are normalized before conversion."""
        lower = sin_patch.dft("time", output="as")
        upper = sin_patch.dft("time", output="AS")
        assert lower.equals(upper)

    def test_invalid_output_raises(self, sin_patch):
        """Ensure invalid output types raise."""
        with pytest.raises(ValueError, match="Unknown output"):
            sin_patch.dft("time", output="bad")

    def test_uneven_dim_names_dft(self, wacky_dim_patch):
        """An uneven dimension is refused in dft's name, not its padding's."""
        with pytest.raises(CoordError, match=r"not evenly sampled as required by dft"):
            wacky_dim_patch.dft("time")

    def test_empty_dim_raises(self, random_patch):
        """An empty dimension is refused as empty."""
        empty = random_patch.select(time=(0, 0), samples=True)
        with pytest.raises(CoordError, match=r"dft cannot transform time; .* empty"):
            empty.dft("time")

    def test_db_true_with_fft_raises(self, sin_patch):
        """Ensure dB conversion is only accepted for spectral outputs."""
        with pytest.raises(ParameterError, match="db=True is only supported"):
            sin_patch.dft("time", output="FFT", db=True)

    @pytest.mark.parametrize(("output", "scale"), [("AS", 20), ("PS", 10), ("PSD", 10)])
    def test_db_output(self, sin_patch, output, scale):
        """Ensure spectral outputs use DASCore's no-reference dB scaling."""
        linear = sin_patch.dft("time", output=output)
        out = sin_patch.dft("time", output=output, db=True)
        eps = np.finfo(linear.data.dtype).eps
        expected = scale * np.log10(linear.data + eps)

        assert get_quantity(out.attrs.data_units) == get_quantity("dB")
        assert out.attrs.data_type == linear.attrs.data_type
        assert np.allclose(out.data, expected)

    def test_distance_dft_frees_its_output(self, random_patch):
        """A dft over distance leaves nothing pinned for the cycle collector."""
        enabled = gc.isenabled()
        gc.disable()
        try:
            out = random_patch.dft("distance")
            ref = weakref.ref(out.data)
            del out
            assert ref() is None
        finally:
            if enabled:
                gc.enable()

    @pytest.mark.parametrize("size", [20, 999])
    def test_zero_frequency_is_zero(self, size):
        """The middle label is zero, not a rounding error off it. See #1849."""
        time = dc.get_coord(start=0.0, step=1 / 1024, shape=(size,))
        patch = dc.Patch(np.ones(size) + 0j, {"time": time}, ("time",))
        window = patch.stft(time=size, overlap=None, samples=True)
        for out in (patch.dft("time", pad=False), window):
            coord = out.get_coord("ft_time")
            assert coord.evenly_sampled and coord[size // 2] == 0
            expected = np.fft.fftshift(np.fft.fftfreq(size, 1 / 1024))
            assert np.allclose(coord.values, expected)

    @pytest.mark.parametrize("transform", ["dft", "stft"])
    def test_falling_labels_keep_the_sign(self, transform):
        """The zero frequency is the integral, however it is listed. See #1848."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        options = {"dim": "time", "pad": False}
        if transform == "stft":  # one window, so its spectrum is the patch's
            options = {"time": 50, "samples": True, "taper_window": "boxcar"}
            options["overlap"] = None
        integral = patch.data.sum(axis=1) * dc.to_float(patch.get_coord("time").step)
        for made in (patch, patch.sort_coords("time", reverse=True)):
            out = getattr(made, transform)(**options)
            zero = out.select(ft_time=(0, 0)).data.reshape(4)
            assert np.allclose(zero, integral)


class TestInverseDiscreteFourierTransform:
    """Inverse DFT suite."""

    def _patches_about_equal(self, patch1, patch2):
        """Ensure patches are about equal in coord manager and data."""
        assert patch1.data.shape == patch2.data.shape
        assert np.allclose(patch1.data, patch2.data)
        cm1 = patch1.coords.drop_disassociated_coords()
        cm2 = patch2.coords.drop_disassociated_coords()
        assert cm1 == cm2

    def test_invertible_1d(self, sin_patch, ifft_sin_patch_time):
        """Ensure pre dft and idft(dft(patch)) are equal."""
        patch1 = sin_patch
        patch2 = ifft_sin_patch_time.real()
        self._patches_about_equal(patch1, patch2)

    def test_invertible_2d(self, sin_patch, ifft_sin_patch_all):
        """Ensure 2d patches are invertible."""
        patch1 = sin_patch
        patch2 = ifft_sin_patch_all.real()
        self._patches_about_equal(patch1, patch2)

    def test_undo_real_dft(self, sin_patch):
        """Ensure real dft is properly handled."""
        pa1 = sin_patch.dft(dim="time", real=True)
        pa2 = pa1.idft().real()
        self._patches_about_equal(sin_patch, pa2)

    def test_raises_on_untransformed_patch(self, sin_patch):
        """Only patches which have been first transformed can be idft'ed."""
        with pytest.raises(NotImplementedError):
            sin_patch.idft("time")

    def test_name_already_taken(self):
        """Neither way makes a second dimension of one name. See #1850."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        windows = patch.stft(time=10, samples=True)
        with pytest.raises(ParameterError, match=r"become time.*already\. Use istft"):
            windows.idft()
        spectrum = patch.dft("time").update_coords(time=("distance", np.arange(4)))
        with pytest.raises(ParameterError, match=r"become time.*already\. Rename"):
            spectrum.idft()
        with pytest.raises(ParameterError, match=r"time would become ft_time.*Rename"):
            windows.dft("time")
        out = windows.rename_coords(ft_time="frequency").dft("time")
        assert out.dims == ("distance", "frequency", "ft_time")
        labelled = patch.update_coords(ft_time=("distance", np.arange(4)))
        for taken in (labelled.dft, windows.dft):
            with pytest.raises(ParameterError, match="time would become ft_time"):
                taken(None)
        # The label left by picking one frequency is along no dimension.
        assert windows.isel(ft_time=1).dft("time").dims == ("distance", "ft_time")

    def test_partial_inverse(self, fft_sin_patch_all, sin_patch):
        """Ensure inverse works on only a single axis."""
        # since we only reverse time it should be the same as forward distance.
        ift = fft_sin_patch_all.idft("time")
        dft = sin_patch.dft("distance")
        self._patches_about_equal(ift, dft)
        # and then if we reverse distance it should be the same as original
        full_inverse = ift.idft("distance")
        self._patches_about_equal(full_inverse, sin_patch)

    def test_one_sided_dimension_is_inverted_last(self):
        """The half `real` keeps gives back real samples only. See #1847."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        at_once = patch.dft(None, real="time")
        one_by_one = patch.dft("time", real=True).dft("distance")
        for spectrum in (at_once, one_by_one):
            for made in (spectrum, spectrum * spectrum.conj()):
                with pytest.raises(ParameterError, match="Invert ft_distance first"):
                    made.idft("time")
            self._patches_about_equal(spectrum.idft(), patch)
            self._patches_about_equal(spectrum.idft("distance").idft("time"), patch)

    def test_one_sided_dimension_beside_real_samples(self):
        """A dimension transformed before the samples were real is no obstacle."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        amplitude = patch.dft("distance").abs()
        out = amplitude.dft("time", real=True).idft("time")
        self._patches_about_equal(out, amplitude)

    @pytest.mark.parametrize(
        "size, step, options",
        [
            (1, 1.0, {"real": True}),
            (3, 1.0, {"real": True}),
            (2, -1.0, {}),
            (3, -1.0, {"real": True}),
            (50, -1.0, {"real": True}),
        ],
    )
    def test_round_trip_either_way(self, size, step, options):
        """The samples come back along falling labels too. See #1846."""
        time = dc.get_coord(start=0.0, step=step, shape=(size,))
        coords = {"distance": [0.0, 1.0], "time": time}
        data = random_state.random((2, size))
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = patch.dft("time", **options).idft()
        self._patches_about_equal(out, patch)

    def test_one_sample_is_a_whole_spectrum(self):
        """The frequencies of one channel are not half of a spectrum. See #1846."""
        patch = dc.get_example_patch("random_das", shape=(1, 50))
        out = patch.dft(None, real="time")
        self._patches_about_equal(out.idft(), patch)
        self._patches_about_equal(out.idft("distance"), patch.dft("time", real=True))
        analytic = patch.hilbert("time")
        self._patches_about_equal(analytic.dft("distance").idft(), analytic)
        windows = patch.stft(time=16, samples=True)
        out = windows.dft("distance").idft("distance")
        self._patches_about_equal(out, windows)
        # Also where joined patches no longer say what the samples were.
        moment = analytic.transpose().append_dims(shot=2)
        spectra = moment.dft("distance")
        halves = [spectra.select(shot=x, samples=True) for x in (0, 1)]
        joined = dc.spool(halves).concatenate(shot=None)[0]
        assert np.allclose(joined.idft().data, moment.data)

    def test_real_data_of_one_sample(self):
        """What transforms real data and back gives real data."""
        patch = dc.get_example_patch("random_das", shape=(4, 1))
        filt = [0.1, 0.2, 3, 4]
        for out in (
            patch.correlate(distance=0, samples=True),
            patch.whiten(time=None),
            patch.slope_filter(filt=filt),
        ):
            assert out.dtype == patch.dtype

    def test_half_the_spectrum_of_complex_samples(self):
        """Complex samples need every frequency, real ones half of them."""
        patch = dc.get_example_patch("random_das", shape=(4, 51))
        analytic = patch.hilbert("time")
        half = analytic.dft("time", pad=False).select(ft_time=(0, None))
        with pytest.raises(ParameterError, match="were complex"):
            half.idft()
        half = patch.dft("time", pad=False).select(ft_time=(0, None))
        self._patches_about_equal(half.idft(), patch)
        # The zero frequency alone gives back the mean.
        zero = half.select(ft_time=0, samples=True)
        mean = patch.data.mean(axis=1, keepdims=True)
        assert np.allclose(zero.idft().data, np.broadcast_to(mean, patch.shape))

    def test_data_type_restored(self, fft_sin_patch_time, sin_patch):
        """Ensure data_type attr is restored."""
        out = fft_sin_patch_time.idft("time")
        assert out.attrs.data_type == sin_patch.attrs.data_type

    @pytest.mark.parametrize("dims", [("time", "distance"), ("distance", "time")])
    def test_data_type_restored_by_the_last(self, sin_patch, dims):
        """Dimensions transformed in turn restore the data_type too. See #1851."""
        first, second = dims
        for patch in (sin_patch.dft(dims), sin_patch.dft(first).dft(second)):
            assert patch.idft().attrs.data_type == "strain_rate"
            part = patch.idft(second)
            assert part.attrs.data_type == "fourier_transform"
            assert part.idft(first).attrs.data_type == "strain_rate"
        # What was a spectrum of another kind before stays one.
        patch = sin_patch.dft(first, output="AS")
        back = patch.dft(second).idft(second)
        assert back.attrs.data_type == patch.attrs.data_type

    @pytest.mark.parametrize(
        "dim, source", [("time", "distance"), ("distance", "ft_distance")]
    )
    def test_data_type_set_since_stays(self, sin_patch, dim, source):
        """Correlated spectra, inverted, are a correlation and no strain rate."""
        out = sin_patch.dft(dim).correlate(**{source: 0}, samples=True).idft()
        assert out.attrs.data_type == "correlation"

    def test_dft_output_attr_removed_after_idft(self, fft_sin_patch_time):
        """Ensure inverse DFT removes private DFT output metadata."""
        out = fft_sin_patch_time.idft("time")

        assert "_dft_output" not in out.attrs

    @pytest.mark.parametrize("windows", [False, True])
    def test_partial_inverse_leaves_a_spectrum(self, windows):
        """What is still transformed goes on being read as a spectrum."""
        patch = dc.get_example_patch("random_das", shape=(4, 20))
        patch = patch.new(data=patch.data + 0j)
        patch = patch.stft(time=6, samples=True) if windows else patch.dft("time")
        back = patch.dft("distance").idft("distance")
        centroid, expected = back.spectral_centroid(), patch.spectral_centroid()
        assert np.allclose(centroid.data, expected.data)

    @pytest.mark.parametrize("output", ["AS", "PS", "PSD"])
    def test_non_fft_output_cannot_be_inverted(self, sin_patch, output):
        """Ensure non-FFT spectral representations cannot be inverted."""
        out = sin_patch.dft("time", output=output)

        with pytest.raises(ValueError, match="Only dft\\(output='FFT'\\)"):
            out.idft("time")

    def test_undo_padding(self, sin_patch_trimmed):
        """Ensure the padding is undone in idft."""
        dft_patch = sin_patch_trimmed.dft("time")
        idft = dft_patch.idft()
        assert idft.shape == sin_patch_trimmed.shape
        assert np.allclose(np.real(idft.data), sin_patch_trimmed.data)

    def test_undo_padding_rft(self, sin_patch_trimmed):
        """Ensure padded rft still works."""
        dft_patch = sin_patch_trimmed.dft("time", real=True)
        idft = dft_patch.idft()
        assert idft.shape == sin_patch_trimmed.shape
        assert np.allclose(np.real(idft.data), sin_patch_trimmed.data)

    @pytest.fixture(scope="class")
    def odd_patch(self):
        """A 3D patch whose source and time lengths both need padding."""
        coords = {
            "source": np.arange(17),
            "distance": np.arange(3.0),
            "time": np.arange(53) * 0.01,
        }
        data = random_state.random((17, 3, 53))
        return dc.Patch(data=data, coords=coords, dims=tuple(coords))

    def _assert_round_trip(self, out, patch):
        """Ensure out is patch again, with no private dft leftovers."""
        self._patches_about_equal(out.real(), patch)
        assert out.coords == patch.coords
        assert set(dict(out.attrs)) == set(dict(patch.attrs))

    @pytest.mark.parametrize("order", [("time", "source"), ("source", "time")])
    def test_undo_padding_one_dim_at_a_time(self, odd_patch, order):
        """Inverting the dims one at a time removes each one's padding."""
        out = odd_patch.dft(("source", "time")).idft(order[0]).idft(order[1])
        self._assert_round_trip(out, odd_patch)

    @pytest.mark.parametrize("order", [("time", "source"), ("source", "time")])
    @pytest.mark.parametrize("pads", [(True, False), (False, True)])
    def test_undo_padding_mixed_forward_calls(self, odd_patch, order, pads):
        """Separate dft calls, only one padding, still invert one at a time."""
        dft = odd_patch.dft("source", pad=pads[0]).dft("time", pad=pads[1])
        out = dft.idft(order[0]).idft(order[1])
        self._assert_round_trip(out, odd_patch)

    def test_two_coords_wanting_one_parking_space(self):
        """A pair of names which park in the same place is refused."""
        patch = dc.Patch(
            data=random_state.random((4, 5)),
            coords={"a": np.arange(4), "a_associated_b": np.arange(5)},
            dims=("a", "a_associated_b"),
        )
        patch = patch.update_coords(
            b_associated_c=("a", np.arange(4) * 1.0),
            c=("a_associated_b", np.arange(5) * 1.0),
        )
        with pytest.raises(PatchError, match="is where it would go"):
            patch.dft(("a", "a_associated_b"))

    def test_associated_coords_restored(self, random_patch_many_coords):
        """Coordinates on a transformed dim come back with it. See #1041."""
        patch = random_patch_many_coords
        out = patch.dft(dim=None).idft()
        # time2 rides time and lat rides distance; quality spans both, which
        # no single name can park, so it is dropped as it always was.
        for name in ("time2", "lat"):
            assert out.coords.dim_map[name] == patch.coords.dim_map[name]
            assert np.allclose(out.get_array(name), patch.get_array(name))
        assert "quality" not in out.coords.coord_map

    def test_associated_coords_wait_for_their_dim(self, random_patch_many_coords):
        """A dim still in the frequency domain keeps its coords parked."""
        patch = random_patch_many_coords
        out = patch.dft(dim=None).idft("ft_time")
        assert "time2" in out.coords.coord_map
        assert "lat" not in out.coords.coord_map
        assert "lat" in out.idft().coords.coord_map

    def test_padded_round_trip_restores_associated_coords(self, event_patch_1):
        """A transform which pads restores what padding said nothing about."""
        count = event_patch_1.coord_shapes["distance"][0]
        labels = np.array([f"c{x}" for x in range(count)])
        patch = event_patch_1.update_coords(
            label=("distance", labels), idx=("distance", np.arange(count))
        )
        out = patch.dft(("time", "distance")).idft().real()
        assert np.array_equal(out.get_array("label"), labels)
        # Padding widened the integers to hold the NaN it added, and the
        # trim which follows cannot narrow them again.
        assert np.allclose(out.get_array("idx"), np.arange(count))

    def test_real_transform_restores_associated_coords(self, sin_patch):
        """A real transform is a different length, but restores its coords."""
        depth = np.arange(len(sin_patch.get_coord("distance"))) * 2.0
        patch = sin_patch.update_coords(depth=("distance", depth))
        out = patch.dft(("time", "distance"), real="time").idft()
        assert np.allclose(out.get_array("depth"), depth)

    def test_no_extra_attrs_or_coords(self, sin_patch):
        """Ensure no extra attrs or coords remain after round trip."""
        dft = sin_patch.dft(dim=None)
        idft = dft.idft()
        old_attrs = set(dict(sin_patch.attrs).keys())
        new_attrs = set(dict(idft.attrs).keys())
        # Before, there were a lot of ft_* keys added from extra coords.
        diff = new_attrs - old_attrs
        assert not diff, "attr keys shouldn't change"
        # Test no extra coords
        assert set(sin_patch.coords.coord_map) == set(idft.coords.coord_map)


class TestCombinedSpectra:
    """Spectra combined by an operator keep how they were made."""

    @pytest.fixture(scope="class")
    def shots(self, random_patch):
        """Two patches that differ in an attribute."""
        patch = random_patch.update_attrs(data_type="velocity", shot=1)
        return patch, patch.update_attrs(shot=2)

    @pytest.mark.parametrize("real", [True, False])
    def test_sum_is_inverted(self, shots, real):
        """The sum of two spectra gives the sum of the patches back."""
        first, second = (x.dft("time", real=real) for x in shots)
        out = (first + second).idft()
        assert out.attrs.data_type == "velocity"
        assert np.allclose(out.data, 2 * shots[0].data)

    def test_power_is_refused(self, shots):
        """The sum of two power spectra has no phase to invert."""
        first, second = (x.dft("time", output="PS") for x in shots)
        with pytest.raises(ValueError, match="Only dft"):
            (first + second).idft()

    def test_unequal_notes_are_dropped(self, shots):
        """Where the two were made differently, nothing is said of either."""
        out = shots[0].dft("time") + shots[1].update_attrs(data_type="").dft("time")
        back = out.idft()
        assert np.allclose(back.data, 2 * shots[0].data)
        assert not [x for x in back.attrs.model_dump() if "dft" in x]


class TestJoinedSpectra:
    """A join keeps how dft made its spectra, where all agree."""

    @pytest.mark.parametrize("method", ["concatenate", "chunk"])
    @pytest.mark.parametrize("dim", ["ft_time", "distance"])
    @pytest.mark.parametrize(
        ("output", "error", "match"),
        [
            ("FFT", ParameterError, "transformed were complex"),
            ("PSD", ValueError, "Only dft"),
        ],
    )
    def test_no_wrong_inverse(self, random_patch, method, dim, output, error, match):
        """Half a complex spectrum, or a density, is refused after a join too."""
        patch = random_patch.select(distance=(0, 4), time=(0, 20), samples=True)
        spectrum = patch.new(data=patch.data * (1 + 1j)).dft("time", output=output)
        half = spectrum.select(ft_time=(0, None))
        parts = [half.select(**{dim: x}, samples=True) for x in ((0, 2), (2, None))]
        # What the samples were called before plays no part in it.
        parts[1] = parts[1].update_attrs(_pre_dft_data_type="velocity")
        joined = getattr(dc.spool(parts), method)(**{dim: None})[0]
        assert joined.shape == half.shape
        with pytest.raises(error, match=match):
            joined.idft()

    def test_whole_spectrum_inverts(self, random_patch):
        """The parts of a whole spectrum still give the samples back."""
        spectrum = random_patch.dft("time", pad=False)
        parts = [spectrum.select(ft_time=x) for x in ((None, -0.1), (0, None))]
        out = dc.spool(parts).concatenate(ft_time=None)[0].idft()
        assert np.allclose(out.data, random_patch.data)


class TestSTFT:
    """Tests for the short-time Fourier transform."""

    def test_single_precision_peak_memory(self):
        """float32 data are transformed in single precision, without a double copy."""
        data = np.zeros((100, 50_000), dtype=np.float32)
        time = dc.to_datetime64(0) + np.arange(50_000) * np.timedelta64(1, "ms")
        coords = {"distance": np.arange(100.0), "time": time}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        # Measured from here, leaving any tracing already running as it was.
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        try:
            out = patch.stft(time=256, samples=True)
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not was_tracing:
                tracemalloc.stop()
        assert peak < 3 * out.data.nbytes

    @pytest.mark.parametrize("detrend", [False, True])
    def test_single_precision_stays_single(self, random_patch, detrend):
        """float32 data give complex64 spectra, detrended or not."""
        patch = random_patch.new(data=random_patch.data.astype(np.float32))
        out = patch.stft(time=0.5, detrend=detrend)
        assert out.data.dtype == np.complex64

    def test_odd_window_phase_is_exact(self, random_patch):
        """An odd window's centre phase is computed at full precision."""
        n = 255
        step = dc.to_float(random_patch.get_coord("time").step)
        out = random_patch.stft(
            time=n, overlap=None, samples=True, taper_window="boxcar"
        )
        spectrum = out.data[0, :, 0]
        k = np.arange(n // 2 + 1)
        trace = random_patch.data[0, :n]
        ref = np.fft.rfft(trace) * step * np.exp(2j * np.pi * k / n * (n // 2))
        assert np.abs(spectrum - ref).max() / np.abs(ref).max() < 1e-12

    @pytest.mark.parametrize(
        "n, overlap", [(256, 128), (256, 0), (256, 192), (255, 100)]
    )
    def test_scipy_equivalence(self, n, overlap):
        """One channel matches the scipy.signal.stft call the Notes give."""
        patch = dc.get_example_patch()
        x = patch.data[0]
        fs = 1 / dc.to_float(patch.get_coord("time").step)
        out = patch.stft(time=n, overlap=overlap, samples=True)
        # The recipe from the Stft docstring.
        hop = n - overlap
        margin = (-(-n // hop) - 1) * hop
        w = get_window("hann", n, fftbins=False)
        f, _, z = scipy_stft(
            np.pad(x, (margin, n)),
            fs,
            window=w,
            nperseg=n,
            noverlap=overlap,
            boundary=None,
            padded=False,
        )
        count = (margin + len(x) - 1) // hop + 1
        phase = np.exp(2j * np.pi * f / fs * (n // 2))
        expected = z[:, :count] * w.sum() / fs * phase[:, None]
        assert out.data[0].shape == expected.shape
        assert np.allclose(out.get_array("ft_time"), f)
        err = np.abs(out.data[0] - expected).max() / np.abs(expected).max()
        assert err < 1e-8

    def test_numeric_window_with_timedelta_coord(self):
        """
        Stft with a numeric window length should work when the time
        coordinate is timedelta64 (not just datetime64); see #604.
        """
        patch = dc.get_example_patch()
        time = patch.get_coord("time")
        # Convert the time coordinate to timedelta64 (relative to the end).
        new = patch.update_coords(time=time.values - time.values[-1])
        # A numeric window length previously raised a ufunc type error here.
        out_numeric = new.stft(time=0.1)
        out_timedelta = new.stft(time=dc.to_timedelta64(0.1))
        # The numeric form must match the explicit-duration form exactly.
        assert out_numeric.equals(out_timedelta)

    def test_history_is_stft_alone(self):
        """The tiling step inside stft records nothing of its own."""
        patch = dc.get_example_patch()
        history = patch.stft(time=64, samples=True).attrs.history
        assert history[-1].startswith("stft(")
        assert not any(x.startswith("window(") for x in history)

    def test_type(self, chirp_stft_patch, chirp_patch):
        """Return the expected type."""
        patch = chirp_stft_patch
        assert isinstance(patch, dc.Patch)
        assert len(patch.dims) == (len(chirp_patch.dims) + 1)

    def test_coord_units(self, chirp_stft_patch):
        """Ensure the units on the new coord are correct."""
        second = dc.get_quantity("second")
        hz = dc.get_quantity("Hz")
        freq_coord = chirp_stft_patch.get_coord("ft_time")
        time_coord = chirp_stft_patch.get_coord("time")
        assert dc.get_quantity(time_coord.units) == second
        assert dc.get_quantity(freq_coord.units) == hz

    def test_array_window(self, random_patch):
        """Ensure an array can be used as a window function."""
        win = np.ones(100)
        out = random_patch.stft(time=100, taper_window=win, overlap=10, samples=True)
        assert len(out.dims) == (len(random_patch.dims) + 1)

    def test_dft_equiv(self, random_patch):
        """
        Ensure using a boxcar window produces the same as the dft for an equal slice.
        """
        patch = random_patch.select(distance=1, samples=True)
        stft = (
            patch.stft(time=101, overlap=0, taper_window="boxcar", samples=True)
            .select(time=0, samples=True)
            .squeeze()
        )
        # With no overlap the first window is the first 101 samples; the stft
        # refers phase to the window's centre, so magnitudes are compared.
        first = patch.select(time=(0, 101), samples=True)
        first_fft = first.dft("time", real=True, pad=False).squeeze()
        ar1 = stft.data
        ar2 = first_fft.data

        factor = np.abs(ar1) / np.abs(ar2)
        assert np.allclose(factor, 1.0)

    def test_data_units(self, random_patch):
        """Ensure data units match those of dft."""
        patch = random_patch.update_attrs(data_units="m")
        pa1 = patch.dft("time", real=True)
        pa2 = patch.stft(time=1)
        assert pa1.attrs.data_units == pa2.attrs.data_units
        ipa1 = pa1.idft()
        ipa2 = pa2.istft()
        assert ipa1.attrs.data_units == ipa2.attrs.data_units

    def test_none_for_overlap(self, random_patch):
        """Using None for overlap should be supported."""
        out = random_patch.stft(time=1, overlap=None)
        assert isinstance(out, dc.Patch)

    def test_nfft_adds_bins(self, random_patch):
        """A longer FFT samples the spectrum at more, closer frequencies."""
        plain = random_patch.stft(time=100, samples=True)
        padded = random_patch.stft(time=100, samples=True, nfft=256)
        assert len(padded.get_coord("ft_time")) == 256 // 2 + 1
        rate = 1 / dc.to_float(random_patch.get_coord("time").step)
        assert float(padded.get_coord("ft_time").step) == pytest.approx(rate / 256)
        # The window and hop are untouched; only the FFT of each window grew.
        assert padded.attrs["_tile_stride_time"] == plain.attrs["_tile_stride_time"]
        assert padded.get_coord("time") == plain.get_coord("time")
        assert padded.attrs["_stft_mfft_time"] == 256

    def test_nfft_default_is_the_window(self, random_patch):
        """None means the window length, which is what stft always did."""
        plain = random_patch.stft(time=100, samples=True)
        explicit = random_patch.stft(time=100, samples=True, nfft=None)
        assert plain.attrs["_stft_mfft_time"] == 100
        assert explicit.equals(plain)

    def test_nfft_in_units(self, random_patch):
        """A quantity is read through the coordinate, whatever samples says."""
        by_count = random_patch.stft(time=100, samples=True, nfft=256)
        by_units = random_patch.stft(time=100, samples=True, nfft=1.024 * second)
        assert by_units.attrs["_stft_mfft_time"] == 256
        assert by_units.equals(by_count)

    def test_nfft_as_a_timedelta(self, random_patch):
        """A native duration is read through the coordinate like a quantity."""
        out = random_patch.stft(time=100, samples=True, nfft=np.timedelta64(1024, "ms"))
        assert out.attrs["_stft_mfft_time"] == 256

    def test_fractional_nfft_refused(self, random_patch):
        """256.9 points is not an FFT length; it is not rounded quietly."""
        with pytest.raises(ParameterError, match="whole number of samples"):
            random_patch.stft(time=100, samples=True, nfft=256.9)

    def test_nfft_below_window_refused(self, random_patch):
        """A shorter FFT would drop data, which is not a transform."""
        with pytest.raises(ParameterError, match="at least the window length"):
            random_patch.stft(time=100, samples=True, nfft=50)

    def test_nfft_is_interpolation(self, random_patch):
        """Padding adds bins between the old ones; the old ones are unchanged."""
        plain = random_patch.stft(time=100, samples=True)
        padded = random_patch.stft(time=100, samples=True, nfft=200)
        axis = padded.get_axis("ft_time")
        every_other = np.take(padded.data, np.arange(0, 101, 2), axis=axis)
        assert np.allclose(every_other, plain.data)

    def test_complex_input_round_trips(self, random_patch):
        """Complex data is transformed two-sided, centred, and comes back."""
        patch = random_patch.new(data=random_patch.data * (1 + 1j))
        out = patch.stft(time=16, samples=True)
        freqs = out.get_coord("ft_time").values
        assert len(freqs) == 16
        assert freqs[0] < 0 < freqs[-1]
        assert out.attrs["_stft_real"] is None
        back = out.istft()
        assert back.equals(patch, close=True)

    def test_non_dim_coord_associated_with_transform(self):
        """See #611."""
        patch = dc.get_example_patch("random_das", shape=(10, 200))
        aux_time = np.arange(len(patch.get_coord("time")), dtype=float)
        aux_dist = np.arange(len(patch.get_coord("distance")), dtype=float)
        patch = patch.update_coords(
            aux_time=("time", aux_time),
            aux_dist=("distance", aux_dist),
        )
        out = patch.stft(time=0.1)
        assert "aux_time" not in out.coords.coord_map
        assert "aux_dist" in out.coords.coord_map


class TestSTFTManyDims:
    """A short-time transform over more than one dimension: local f-k spectra."""

    @pytest.fixture(scope="class")
    def plane_wave(self):
        """A plane wave of 20 Hz moving at 500 m/s: one (f, k) in every window."""
        return dc.get_example_patch("plane_wave")

    def test_dims_and_coords(self, plane_wave):
        """Frequencies where the dimensions were, then the window centres."""
        out = plane_wave.stft(distance=32, time=64, samples=True)
        assert out.dims == ("ft_distance", "ft_time", "distance", "time")
        # Real data: one-sided along the last windowed dimension, centred
        # along the others, as dft does.
        ft_time = out.get_coord("ft_time").values
        ft_distance = out.get_coord("ft_distance").values
        assert ft_time[0] == 0 and len(ft_time) == 33
        assert ft_distance[0] < 0 < ft_distance[-1] and len(ft_distance) == 32
        assert dc.get_quantity(out.get_coord("ft_distance").units) == dc.get_quantity(
            "1/m"
        )

    def test_plane_wave_peaks_at_its_frequency_and_wavenumber(self, plane_wave):
        """Every window's spectrum peaks at (20 Hz, 20 / 500 cycles per metre)."""
        out = plane_wave.stft(distance=32, time=64, samples=True)
        power = np.abs(out.data)
        # The peak of every window, as an (ft_distance, ft_time) index.
        peaks = np.array(
            [
                np.unravel_index(np.argmax(power[:, :, i, j]), power.shape[:2])
                for i in range(power.shape[2])
                for j in range(power.shape[3])
            ]
        )
        ft_distance = out.get_coord("ft_distance").values
        ft_time = out.get_coord("ft_time").values
        expected_k, expected_f = -20 / 500, 20.0
        assert np.allclose(ft_time[peaks[:, 1]], expected_f, atol=ft_time[1])
        assert np.allclose(
            ft_distance[peaks[:, 0]], expected_k, atol=ft_distance[1] - ft_distance[0]
        )

    def test_round_trip(self, plane_wave):
        """The inverse runs along every dimension and restores the coordinates."""
        out = plane_wave.stft(distance=32, time=64, samples=True)
        back = out.istft()
        assert back.equals(plane_wave, close=True)
        assert not any(k.startswith("_") for k in dict(back.attrs))

    def test_round_trip_transposed(self, plane_wave):
        """The inverse finds its axes by name, whatever order they are in."""
        out = plane_wave.stft(distance=32, time=64, samples=True)
        shuffled = out.transpose("time", "ft_time", "distance", "ft_distance")
        back = shuffled.istft()
        assert back.equals(plane_wave.transpose("time", "distance"), close=True)

    def test_argument_order_does_not_matter(self, plane_wave):
        """Dimensions are windowed in the patch's order however they are named."""
        by_axis = plane_wave.stft(distance=32, time=64, samples=True)
        by_name = plane_wave.stft(time=64, distance=32, samples=True)
        assert by_name.equals(by_axis)
        assert by_name.istft().equals(plane_wave, close=True)

    def test_nfft_per_dimension(self, plane_wave):
        """A mapping gives each dimension its own FFT length."""
        out = plane_wave.stft(
            distance=32, time=64, samples=True, nfft={"distance": 64, "time": 64}
        )
        assert len(out.get_coord("ft_distance")) == 64
        assert out.attrs["_stft_mfft_distance"] == 64
        assert out.istft().equals(plane_wave, close=True)

    def test_nfft_for_an_unwindowed_dimension_refused(self, plane_wave):
        """A misspelt or unwindowed dimension in the mapping is not ignored."""
        with pytest.raises(ParameterError, match="not windowed"):
            plane_wave.stft(distance=32, time=64, samples=True, nfft={"tiem": 128})

    def test_window_per_dimension(self, plane_wave):
        """A list gives each dimension its own taper, in dimension order."""
        out = plane_wave.stft(
            distance=32, time=64, samples=True, taper_window=["boxcar", "hann"]
        )
        assert np.all(out.get_coord("_tile_analysis_distance").values == 1)
        assert out.istft().equals(plane_wave, close=True)

    def test_detrend_and_complex(self, plane_wave):
        """Detrending runs along each dimension; complex data is centred on all."""
        detrended = plane_wave.stft(distance=32, time=64, samples=True, detrend=True)
        assert (
            detrended.shape == plane_wave.stft(distance=32, time=64, samples=True).shape
        )
        complex_patch = plane_wave.new(data=plane_wave.data * (1 + 1j))
        out = complex_patch.stft(distance=32, time=64, samples=True)
        assert len(out.get_coord("ft_time")) == 64
        assert out.istft().equals(complex_patch, close=True)


class TestInverseSTFT:
    """Tests for the inverse short-time Fourier transform."""

    @pytest.fixture(scope="session")
    def chirp_round_tripped(self, chirp_stft_patch):
        """Round trip patch through stft."""
        return chirp_stft_patch.istft()

    def test_near_round_trip_1(self, chirp_round_tripped, chirp_patch):
        """Test how well the patch round-tripped through the stft."""
        patch1, patch2 = chirp_round_tripped, chirp_patch
        assert patch1.ndim == patch2.ndim
        assert patch1.dims == patch2.dims
        assert patch1.shape == patch2.shape
        assert patch1.equals(chirp_patch, close=True)

    def test_round_trip_2(self):
        """Another round trip test from the doctests."""
        patch = dc.get_example_patch("chirp")
        # Simple stft with 10 second window and 4 seconds overlap
        pa1 = patch.stft(time=10 * second, overlap=4 * second)
        pa2 = pa1.istft()
        assert pa2.equals(patch, close=True)
        # Ensure stft attrs and coords were cleaned up
        assert not any(k.startswith("_stft") for k in dict(pa2.attrs))
        assert not any(k.startswith("_stft") for k in dict(pa2.coords.coord_map))

    def test_roundtrip_3(self, random_patch):
        """Simple round trip with near default params."""
        patch = random_patch
        stft = patch.stft(time=1)
        istft = stft.istft()
        assert patch.equals(istft, close=True)

    def test_round_trip_with_nfft(self, random_patch):
        """A padded FFT inverts to the same data; the padding is dropped."""
        pa1 = random_patch.stft(time=100, samples=True, nfft=256)
        pa2 = pa1.istft()
        assert pa2.equals(random_patch, close=True)
        assert not any(k.startswith("_stft") for k in dict(pa2.attrs))

    @pytest.mark.parametrize("kept", [[0, 1, 3, 4], [0, 2, 4], [1, 2, 3, 4]])
    def test_missing_frequency_raises(self, kept):
        """Frequencies are not taken for those next to them."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        windows = patch.stft(time=8, samples=True)
        gap = windows.select(ft_time=np.array(kept), samples=True)
        with pytest.raises(CoordError, match="ft_time lacks some"):
            gap.istft()

    @pytest.mark.parametrize("count", [1, 3])
    def test_highest_frequencies_missing(self, count):
        """The highest frequencies of real windows count as zero when cut off."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        windows = patch.stft(time=8, samples=True)
        low = windows.select(ft_time=np.arange(count), samples=True)
        kept = np.arange(windows.shape[1])[None, :, None] < count
        expected = windows.new(data=windows.data * kept).istft()
        assert np.allclose(low.istft().data, expected.data)

    def test_transformed_dimension_is_inverted_first(self):
        """Windows transformed along another dimension are complex. See #1847."""
        patch = dc.get_example_patch("random_das", shape=(4, 50))
        spectrum = patch.stft(time=16, samples=True).dft("distance")
        with pytest.raises(PatchError, match="Invert ft_distance first"):
            spectrum.istft()
        assert spectrum.idft("distance").istft().equals(patch, close=True)
        # One transformed before the windows were cut is no obstacle.
        amplitude = patch.dft("distance").abs()
        out = amplitude.stft(time=16, samples=True).istft()
        assert out.equals(amplitude, close=True)

    def test_non_transformed_raises(self, random_patch):
        """Test that a patch that hasn't undergone stft can't be used."""
        msg = "undergone stft"
        with pytest.raises(PatchError, match=msg):
            random_patch.istft()

    def test_uninvertible_window_raises(self, random_patch):
        """Abutting hann windows leave gaps: the stft is not invertible."""
        out = random_patch.stft(time=16, samples=True, overlap=None)
        with pytest.raises(ParameterError, match="cannot be inverted"):
            out.istft()

    def test_detrended_raise(self, chirp_stft_detrend_patch):
        """Since detrended stft can't be inverted it should raise."""
        msg = "Inverse stft not possible"
        with pytest.raises(PatchError, match=msg):
            chirp_stft_detrend_patch.istft()

    @pytest.mark.parametrize("size, nfft", [(4, 5), (5, None)])
    def test_real_spectra(self, size, nfft):
        """Magnitudes come back as the same numbers held as complex. See #1852."""
        patch = dc.get_example_patch("random_das", shape=(2, 30))
        magnitudes = patch.stft(time=size, samples=True, nfft=nfft).abs()
        held = magnitudes.new(data=magnitudes.data.astype(np.complex128))
        assert np.allclose(magnitudes.istft().data, held.istft().data)

    @pytest.mark.parametrize("unit", ["kHz", "1/minute", None])
    def test_frequencies_in_other_units(self, random_patch, unit):
        """Frequencies converted to another unit, or without one, still invert."""
        patch = random_patch.select(distance=(0, 3), samples=True)
        spectra = patch.stft(
            time=64, distance=2, overlap=0, taper_window="boxcar", samples=True
        )
        change = spectra.convert_units if unit else spectra.set_units
        out = change(ft_time=unit).istft()
        assert np.allclose(out.data, patch.data)
        assert out.coords == patch.coords

    def test_missing_frequency_of_a_long_window(self):
        """One frequency too few is seen however many there are."""
        n = 2**18
        patch = dc.Patch((-1.0) ** np.arange(n), {"t": np.arange(n)}, ("t",))
        spectra = patch.stft(t=n, overlap=0, taper_window="boxcar", samples=True)
        some = np.delete(np.arange(n // 2 + 1), -2)
        with pytest.raises(CoordError, match="lacks some"):
            spectra.select(ft_t=some, samples=True).istft()

    def test_rounded_frequencies(self):
        """Labels rounded in single precision don't reach the samples."""
        patch = dc.get_example_patch(shape=(1, 6000))
        spectra = patch.stft(time=3000, samples=True).convert_units(ft_time="kHz")
        labels = spectra.get_array("ft_time").astype("float32")
        spectra = spectra.update_coords(ft_time=labels).set_units(ft_time="kHz")
        assert np.allclose(spectra.istft().data, patch.data, rtol=0, atol=1e-12)

    def test_missing_label(self):
        """A frequency without a label is refused."""
        patch = dc.Patch(np.arange(16.0), {"t": np.arange(16)}, ("t",))
        spectra = patch.stft(t=8, samples=True)
        spectra = spectra.update_coords(ft_t=np.array([0, 0.125, np.nan, 0.375, 0.5]))
        with pytest.raises(CoordError, match="lacks some"):
            spectra.istft()

    def test_long_window_with_little_overlap(self):
        """The phase is taken off as it was put on, or the edges show it."""
        data = np.random.default_rng(0).normal(size=10_000)
        patch = dc.Patch(data, {"t": np.arange(10_000) * 0.004}, ("t",))
        out = patch.stft(t=10_000, overlap=2, samples=True).istft()
        assert np.allclose(out.data, data, rtol=0, atol=1e-7)

    @pytest.mark.parametrize("labels", ["shifted", "uneven"])
    def test_other_frequencies(self, labels):
        """Labels which aren't the transform's are refused."""
        patch = dc.Patch(np.ones(8), {"t": np.arange(8)}, ("t",))
        spectra = patch.stft(t=8, samples=True)
        freqs = spectra.get_array("ft_t") + 0.05
        if labels == "uneven":
            freqs = np.array([0, 0.125, 0.265, 0.375, 0.5])
        with pytest.raises(CoordError, match="lacks some"):
            spectra.update_coords(ft_t=freqs).istft()

    def test_wrong_unit(self, random_patch):
        """A unit set without converting the labels is refused."""
        spectra = random_patch.stft(time=64, samples=True)
        with pytest.raises(CoordError, match="states another unit"):
            spectra.set_units(ft_time="kHz").istft()


class TestInverseSTFTAssociatedCoords:
    """Tests that istft round-trips patches with associated coordinates."""

    @pytest.fixture(scope="class")
    def patch_with_coords(self):
        """A patch with coords on each dimension and one on no dimension."""
        patch = dc.get_example_patch("random_das", shape=(10, 200))
        dist_len = len(patch.get_coord("distance"))
        time_len = len(patch.get_coord("time"))
        return patch.update_coords(
            depth=("distance", np.arange(dist_len, dtype=float) * 2.0),
            tlabel=("time", np.arange(time_len, dtype=float)),
            note=(None, np.array(["a", "b"])),
        )

    def test_coord_on_untransformed_dim(self, patch_with_coords):
        """A coord on an untransformed dim survives the round trip. See #1039."""
        patch = patch_with_coords.drop_coords("tlabel", "note")
        out = patch.stft(time=0.1).istft()
        assert out.dims == patch.dims
        assert out.coords == patch.coords
        assert np.allclose(out.data, patch.data)

    def test_coord_on_transformed_dim(self, patch_with_coords):
        """A coord on the transformed dim rides with the windows and comes back."""
        patch = patch_with_coords.drop_coords("depth", "note")
        stft_patch = patch.stft(time=0.1)
        assert "tlabel" not in stft_patch.coords.coord_map
        assert "_tile_source_time__tlabel" in stft_patch.coords.coord_map
        out = stft_patch.istft()
        assert out.dims == patch.dims
        assert out.coords == patch.coords
        assert np.allclose(out.data, patch.data)

    def test_multiple_associated_coords(self, patch_with_coords):
        """Several associated coords round trip, the transformed one included."""
        patch = patch_with_coords
        out = patch.stft(time=0.1).istft()
        assert out.dims == patch.dims
        assert out.coords == patch.coords
        assert np.allclose(out.data, patch.data)

    def test_coord_on_untransformed_time(self, patch_with_coords):
        """Transforming distance leaves the time-associated coord intact."""
        patch = patch_with_coords
        out = patch.stft(distance=4).istft()
        assert out.dims == patch.dims
        assert out.coords == patch.coords
        assert np.allclose(out.data, patch.data)

    def test_coords_on_stft_dims_dropped(self, patch_with_coords):
        """Coords on the frequency or window dims cannot survive the inverse."""
        stft_patch = patch_with_coords.drop_coords("tlabel", "note").stft(time=0.1)
        freq_len = len(stft_patch.get_coord("ft_time"))
        win_len = len(stft_patch.get_coord("time"))
        marked = stft_patch.update_coords(
            snr=("ft_time", np.arange(freq_len, dtype=float)),
            wlabel=("time", np.arange(win_len, dtype=float)),
        )
        out = marked.istft()
        assert {"snr", "wlabel"}.isdisjoint(out.coords.coord_map)
        assert out.coords == stft_patch.istft().coords


class TestFourierProcessors:
    """What the Fourier classes guarantee beyond what the framework checks."""

    def test_dft_options_are_keyword_only(self):
        """Only the dimension is given by position, as it always was."""
        with pytest.raises(TypeError):
            Dft("time", True)

    def test_dft_metadata_without_data(self, random_patch):
        """The padded, transformed shape and the kernel's numbers need no data."""
        meta = random_patch.isel(time=slice(0, 1999)).drop_data()
        out, plan = Dft(dim="time", real=True).get_metadata(meta)
        assert out.dims == ("distance", "ft_time")
        assert out.shape == (300, 1001)
        assert plan["pad_width"] == ((0, 0), (0, 1))
        assert plan["axes"] == (1,) and plan["real"]
        assert plan["step"] == 0.004

    def test_idft_metadata_without_data(self, random_patch):
        """The inverse trims the padding from metadata alone."""
        meta = random_patch.isel(time=slice(0, 1999)).dft("time").drop_data()
        out, plan = Idft().get_metadata(meta)
        assert out.dims == ("distance", "time") and out.shape == (300, 1999)
        assert plan["indexer"] == (slice(None), slice(0, 1999, 1))

    def test_stft_metadata_without_data(self, random_patch):
        """The windows and their spectra are known before any data are read."""
        meta = random_patch.drop_data()
        out, plan = Stft(time=64, samples=True, nfft=100).get_metadata(meta)
        assert out.dims == ("distance", "ft_time", "time")
        assert out.shape == (300, 51, 64)
        assert plan["size"] == (64,) and plan["stride"] == (32,)
        assert plan["nffts"] == (100,)

    def test_istft_metadata_without_data(self, random_patch):
        """The reassembled patch is known from the stack's metadata."""
        meta = random_patch.stft(time=64, samples=True).drop_data()
        out, plan = Istft().get_metadata(meta)
        assert out.dims == ("distance", "time") and out.shape == (300, 2000)
        assert plan["sizes"] == [64] and plan["nffts"] == [64]

    def test_scaled_data_units(self, random_patch):
        """A scale in the data units goes into the spectrum, as quantities do."""
        plain = random_patch.set_units("m/s")
        scaled = random_patch.set_units("10 m/s")
        for output, factor in (("AS", 10), ("PS", 100), ("PSD", 100)):
            expected = plain.dft("time", real=True, output=output).data * factor
            out = scaled.dft("time", real=True, output=output).data
            assert np.allclose(out, expected)

    def test_stft_detrend(self, random_patch):
        """A linear trend in each window is removed before the transform."""
        ramp = np.broadcast_to(np.arange(2000.0), random_patch.shape)
        patch = random_patch.new(data=ramp)
        kwargs = dict(time=64, samples=True, taper_window="boxcar")
        # The windows at the ends reach past the data, into zeros.
        inner = (..., slice(1, -2))
        out = patch.stft(detrend=True, **kwargs)
        assert np.allclose(out.data[inner], 0, atol=1e-9)
        assert not np.allclose(patch.stft(**kwargs).data[inner], 0, atol=1e-9)

    def test_stft_detrend_then_taper(self):
        """A detrended window is tapered after the trend is taken out."""
        patch = dc.get_example_patch("random_das", shape=(3, 500))
        out = patch.stft(time=64, samples=True, detrend=True)
        # The fourth window, cut 32 samples before the data start, is 64:128.
        bare = detrend(np.asarray(patch.data)[:, 64:128], axis=-1)
        step = dc.to_float(patch.get_coord("time").step)
        expected = np.abs(np.fft.rfft(windows.hann(64) * bare, axis=-1)) * step
        assert np.allclose(np.abs(out.data[..., 3]), expected)

    def test_dft_of_float16(self, random_patch):
        """Half precision is transformed as numpy transforms it, in single."""
        patch = random_patch.new(data=np.asarray(random_patch.data, np.float16))
        out = patch.dft("time", pad=False)
        step = float(dc.to_float(patch.get_coord("time").step))
        expected = np.fft.fftshift(np.fft.fftn(patch.data, axes=(1,)) * step, axes=1)
        assert out.data.dtype == expected.dtype == np.complex64
        assert np.allclose(out.data, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(
        "steps",
        [
            ((Dft, dict(dim="time")),),
            ((Dft, dict(dim="time", real=True, pad=False)),),
            ((Dft, dict(dim=None, output="AS")),),
            ((Dft, dict(dim="time", real=True, output="PSD", db=True)),),
            ((Dft, dict(dim="time")), (Idft, {})),
            ((Dft, dict(dim="time", real=True)), (Idft, {})),
            ((Idft, {}),),
            ("spectrum", (Idft, {})),
            ((Stft, dict(time=64, samples=True)),),
            ((Stft, dict(time=64, distance=16, samples=True, detrend=True)),),
            ((Stft, dict(time=64, samples=True)), (Istft, {})),
        ],
    )
    def test_metadata_dtype_is_the_kernels(self, random_patch, dtype, steps):
        """Metadata states the dtype the transform's data come out in."""
        patch = random_patch.isel(distance=slice(0, 20), time=slice(0, 256))
        if steps[0] == "spectrum":  # A spectrum held in dtype.
            patch, steps = patch.dft("time"), steps[1:]
        data = np.asarray(patch.data)
        data = data if np.dtype(dtype).kind == "c" else data.real
        patch = patch.new(data=data.astype(dtype))
        meta = patch.drop_data()
        for cls, kwargs in steps:
            if kwargs.get("real") and np.dtype(dtype).kind == "c":
                pytest.skip("A real FFT refuses complex data.")
            processor = cls(**kwargs)
            patch, meta = processor.run(patch), processor.get_metadata(meta)[0]
        assert meta.dtype == patch.dtype

    @pytest.mark.parametrize("dtype", ("float16", "float32"))
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(dim="time"),
            dict(dim="time", real=True),
            dict(dim=None, output="AS"),
            dict(dim="time", real=True, output="PSD", db=True),
        ],
    )
    def test_metadata_dtype_on_dask(self, random_patch, dtype, kwargs):
        """Narrow floats on dask come out in the dtype their metadata state."""
        da = pytest.importorskip("dask.array")
        data = da.from_array(np.asarray(random_patch.data, dtype))
        patch, meta = random_patch.new(data=data), random_patch.drop_data()
        meta = meta.new(dtype=np.dtype(dtype))
        # Spectra other than FFT do not invert.
        steps = (Dft(**kwargs),) if "output" in kwargs else (Dft(**kwargs), Idft())
        for processor in steps:
            patch, meta = processor.run(patch), processor.get_metadata(meta)[0]
            assert meta.dtype == patch.dtype

    def test_metadata_dtype_on_another_backend(self, random_patch):
        """Another backend's metadata states its own dtype, as its data have it."""
        xps = pytest.importorskip("array_api_strict")
        data = xps.asarray(np.asarray(random_patch.data, np.float32))
        patch = random_patch.new(data=data)
        amplitude = Dft("time", output="AS")
        meta = amplitude.get_metadata(patch.drop_data())[0]
        assert meta.dtype == amplitude.run(patch).dtype
        stft = Stft(time=64, samples=True)
        with pytest.warns(NumpyFallbackWarning, match="stft"):
            out = stft.run(patch)
        assert stft.get_metadata(patch.drop_data())[0].dtype == out.dtype

    def test_dft_metadata_composes(self, random_patch):
        """A descriptor reads the spectrum dft would make from metadata alone."""
        meta = Dft("time").get_metadata(random_patch.drop_data())[0]
        out = SpectralCentroid("time").get_metadata(meta)[0]
        expected = random_patch.dft("time").spectral_centroid("time").drop_data()
        assert out.equals(expected)

    def test_amplitude_on_bare_coords(self):
        """Without coordinate units, AS does not fold in a data unit scale."""
        coords = {"time": np.arange(4.0)}
        patch = dc.Patch(
            data=np.ones(4), coords=coords, dims=("time",), attrs={"data_units": "10 m"}
        )
        out = patch.dft("time", real=True, output="AS", pad=False)
        assert np.allclose(out.data, [1.0, 0.0, 0.0])


class TestDftPrecision:
    """Transforms keep single precision, and other dtypes as numpy gives them."""

    @pytest.fixture()
    def single(self, random_patch):
        """The random patch in single precision."""
        return random_patch.new(data=random_patch.data.astype(np.float32))

    @pytest.mark.parametrize("real", (None, True))
    def test_single_stays_single(self, single, real):
        """float32 data give complex64 spectra which invert to float32."""
        spectrum = single.dft("time", real=real)
        assert spectrum.dtype == np.complex64
        out = spectrum.idft()
        assert out.dtype == (np.float32 if real else np.complex64)
        assert np.allclose(out.data, single.data, atol=1e-4)

    def test_float64_real_transform_unchanged(self, random_patch):
        """A float64 real transform is numpy's, scaled by the step."""
        out = random_patch.dft("time", real=True, pad=False)
        step = dc.to_float(random_patch.get_coord("time").step)
        expected = np.fft.rfftn(random_patch.data, axes=(1,)) * step
        assert out.dtype == np.complex128
        # Bit-equal on some platforms; within round-off on all.
        assert np.allclose(out.data, expected, rtol=1e-12, atol=1e-12 * step)

    def test_integer_spectrum_inverts_in_double(self, random_patch):
        """An integer spectrum is scaled and inverted in double precision."""
        spectrum = random_patch.dft("time")
        ints = spectrum.new(data=np.ones(spectrum.shape, dtype=np.int16))
        out = ints.idft()
        assert out.dtype == np.complex128
        expected = np.fft.ifftn(np.fft.ifftshift(ints.data / 0.004, axes=1), axes=(1,))
        assert np.allclose(out.data, expected[:, : out.shape[1]])

    def test_single_db_floor_is_doubles(self, random_patch):
        """A faint single precision spectrum in dB reads as the double one does."""
        faint = random_patch.new(data=random_patch.data * 1e-9)
        single = faint.new(data=faint.data.astype(np.float32))
        kwargs = dict(dim="time", output="PSD", db=True)
        expected = np.median(faint.dft(**kwargs).data)
        assert np.isclose(np.median(single.dft(**kwargs).data), expected, atol=0.1)

    def test_half_precision_spectrum_inverts(self):
        """A half precision spectrum of fine spacing inverts without overflow."""
        coords = {"time": np.arange(8) * 1e-5}
        patch = dc.Patch(data=np.ones(8), coords=coords, dims=("time",))
        spectrum = patch.dft("time", pad=False)
        out = spectrum.new(data=np.ones(8, np.float16)).idft()
        assert out.dtype == np.complex64
        assert np.all(np.isfinite(out.data))

    def test_lazy_array_stays_lazy(self, single):
        """A dask array is transformed on its own backend, so stays lazy."""
        da = pytest.importorskip("dask.array")
        lazy = single.new(data=da.from_array(single.data))
        out = lazy.dft("time", pad=False)
        assert isinstance(out.data, da.Array) and out.dtype == np.complex64
        assert isinstance(out.idft().data, da.Array)


class TestStftIdentity:
    """A default stft keeps the id it had as a patch function, however it travels."""

    @pytest.fixture()
    def chirp(self):
        """A chirp patch with ids fixed, so the derived ids can be pinned."""
        patch = dc.get_example_patch("chirp", channel_count=2)
        return patch.update_attrs(data_id="cd" * 16, origin_id="cd" * 16)

    def test_copies_keep_the_id(self):
        """A pickled or copied processor names the same operation."""
        processor = Stft(time=1 * second)
        expected = processor.operation_id
        assert pickle.loads(pickle.dumps(processor)).operation_id == expected
        assert copy.deepcopy(processor).operation_id == expected

    def test_ids_match_the_patch_function(self, chirp):
        """The default and an explicit half overlap keep their own ids."""
        default = chirp.stft(time=10 * second).attrs.data_id
        explicit = chirp.stft(time=10 * second, overlap=50 * percent).attrs.data_id
        assert default == "b0be90b79592c81ab7b44e2942e91966"
        assert explicit == "4191743427d6a11b95a16e943cb9baaf"

    @pytest.mark.concurrency
    def test_process_pool_stamps_the_serial_id(self, chirp):
        """A processor sent to a worker stamps the id a serial run does."""
        processor = Stft(time=1 * second)
        spool = dc.spool([chirp])
        serial = spool.map(processor)[0].attrs.data_id
        with ProcessPoolExecutor(1) as client:
            pooled = spool.map(processor, client=client)[0].attrs.data_id
        assert pooled == serial == chirp.stft(time=1 * second).attrs.data_id


class TestExactStep:
    """Spectra are scaled by the exact sampling interval (#1845)."""

    @pytest.fixture(params=[1024, 44_100, 48_000])
    def patch(self, request):
        """Samples at a rate whose step is no whole number of nanoseconds."""
        start = np.datetime64("2026-01-01", "ns")
        time = dc.get_coord(start=start, step=(1, request.param), shape=(499,))
        data = np.random.default_rng(1).normal(size=499) + 1
        return dc.Patch(data, {"time": time}, ("time",)).set_units(time="s")

    @staticmethod
    def _saved(patch, transform):
        """The transform as 1.0.0b1 made it, which took the rounded step."""
        time = patch.get_coord("time")
        rounded = dc.get_coord(start=time.min(), step=time.step, shape=time.shape)
        old = transform(patch.update_coords(time=rounded))
        freqs = old.get_coord("ft_time")
        return transform(patch).new(data=old.data).update_coords(ft_time=freqs)

    def test_scale_and_labels(self, patch):
        """The zero frequency is the integral, and the labels follow the rate."""
        rate = 1 / float(patch.get_coord("time").step_exact)
        spectrum = patch.dft("time", real=True, pad=False)
        assert np.isclose(spectrum.data[0] * rate, patch.data.sum(), rtol=1e-12)
        freqs = np.arange(250) * rate / 499
        assert np.allclose(spectrum.get_array("ft_time"), freqs, rtol=1e-12)
        windows = patch.stft(time=100, taper_window="boxcar", samples=True)
        assert np.isclose(windows.get_array("ft_time")[-1], rate / 2, rtol=1e-12)
        total = patch.data[:100].sum()
        zero = windows.data[0, windows.get_array("time") == patch.get_array("time")[50]]
        assert np.isclose(zero.item() * rate, total, rtol=1e-12)

    @pytest.mark.parametrize("saved", [False, True])
    @pytest.mark.parametrize("units", ["Hz", "kHz"])
    @pytest.mark.parametrize("kwargs", [{}, {"real": True}, {"pad": False}])
    def test_idft(self, patch, saved, units, kwargs):
        """New spectra invert, and ones saved with the rounded step."""

        def transform(patch):
            return patch.dft("time", **kwargs)

        spectrum = self._saved(patch, transform) if saved else transform(patch)
        out = spectrum.convert_units(ft_time=units).idft()
        assert np.allclose(out.data, patch.data, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("saved", [False, True])
    def test_istft(self, patch, saved):
        """So do the windows of stft."""

        def transform(patch):
            return patch.stft(time=100, overlap=50, nfft=128, samples=True)

        windows = self._saved(patch, transform) if saved else transform(patch)
        assert np.allclose(windows.istft().data, patch.data, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("saved", [False, True])
    @pytest.mark.parametrize("lone", [slice(0, 1), slice(None, None, 8)])
    def test_istft_of_one_frequency(self, patch, saved, lone):
        """A single frequency tells its step, also where a stride left it."""
        ones = patch.new(data=np.ones(patch.shape))

        def transform(patch):
            window = dict(time=8, overlap=0, taper_window="boxcar")
            return patch.stft(samples=True, **window)

        windows = self._saved(ones, transform) if saved else transform(ones)
        out = windows.select(ft_time=lone, samples=True).istft()
        assert np.allclose(out.data[:400], 1, rtol=1e-12)

    def test_saved_single_sample(self, patch):
        """The one frequency of one sample tells its step too."""
        one = patch.select(time=(0, 1), samples=True)
        saved = self._saved(one, lambda x: x.dft("time", real=True, pad=False))
        assert np.allclose(saved.idft().data, one.data, rtol=1e-10)

    @pytest.mark.parametrize("stride", [1, 3, 100_001])
    @pytest.mark.parametrize("step", [(8, 5), (1, 48_000)])
    def test_saved_and_strided(self, step, stride):
        """A stride which leaves one frequency doesn't hide its step."""
        start = 0 if step == (8, 5) else np.datetime64("2026-01-01", "ns")
        time = dc.get_coord(start=start, step=step, shape=(4,))
        patch = dc.Patch(np.ones(4), {"time": time}, ("time",))

        def transform(patch):
            return patch.dft("time", real=True, pad=False)

        for spectrum in (transform(patch), self._saved(patch, transform)):
            some = spectrum.select(ft_time=slice(None, None, stride), samples=True)
            assert np.allclose(some.idft().data, 1, rtol=1e-12)

    def test_istft_missing_frequencies(self, patch):
        """Frequencies picked unevenly, or none, are refused with the reason."""
        windows = patch.stft(time=8, samples=True)
        for kept in (np.array([0, 2, 3]), (0, 0)):
            some = windows.select(ft_time=kept, samples=True)
            with pytest.raises(CoordError, match="lacks some"):
                some.istft()

    def test_saved_spectrum_lacks_one(self):
        """The rounded step doesn't make up for a missing frequency."""
        time = dc.get_coord(start=0, step=(8, 5), shape=(8,), units="s")
        patch = dc.Patch(np.ones(8), {"time": time}, ("time",))

        def transform(patch):
            window = dict(time=8, overlap=0, taper_window="boxcar")
            return patch.stft(samples=True, **window)

        saved = self._saved(patch, transform)
        assert np.allclose(saved.istft().data, 1)
        some = saved.select(ft_time=np.array([0, 1, 3]), samples=True)
        with pytest.raises(CoordError, match="lacks some"):
            some.istft()

    def test_correlate_shift(self, patch):
        """Undoing the weight of a product leaves the sum of squares."""
        spectrum = patch.dft("time", pad=False)
        out = (spectrum * spectrum.conj()).idft().correlate_shift("time")
        assert np.isclose(out.data.max(), (patch.data**2).sum(), rtol=1e-12)
