"""Benchmarks for patch functions using pytest-codspeed."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

import dascore as dc
from dascore.config import config_context
from dascore.proc.basic import Normalize
from dascore.utils.patch import get_start_stop_step
from dascore.utils.patch_registry import _OPERATION_IDS


@pytest.fixture(scope="module")
def example_patch():
    """Get the example patch for benchmarks."""
    return dc.get_example_patch()


@pytest.fixture(scope="module")
def patch_uneven_time():
    """Get a patch with uneven time coord."""
    patch = dc.get_example_patch()
    time = patch.get_coord("time")
    rand = np.random.RandomState(39)
    new_vales = rand.random(len(time))
    return patch.update_coords(time=new_vales)


@pytest.fixture()
def cleanup_mpl():
    """Close all open matplotlib figures after test."""
    yield
    plt.close("all")


class TestProcessingBenchmarks:
    """Benchmarks for patch processing operations."""

    @pytest.fixture(scope="module")
    def interp_time(self, example_patch):
        """Get an array for interpolation."""
        # This is a fixture as to not affect the timing.
        patch = example_patch
        # upsample time
        start, stop, step = get_start_stop_step(patch, "time")
        step = dc.to_timedelta64(dc.to_float(step) / 2)
        return np.arange(start, stop, step)

    @pytest.mark.benchmark
    @pytest.mark.smoke
    def test_pass_filter(self, example_patch):
        """Time the pass filter."""
        patch = example_patch
        patch.pass_filter(distance=(0.1, 0.2))
        patch.pass_filter(time=(10.2, None))
        patch.pass_filter(time=(None, 100.22))
        patch.pass_filter(time=(10, 100))

    @pytest.mark.benchmark
    def test_median_filter(self, example_patch):
        """Time the median filter."""
        patch = example_patch
        patch.median_filter(distance=5, time=5, samples=True)
        patch.median_filter(time=5, samples=True)

    @pytest.mark.benchmark
    def test_interpolate(self, example_patch, interp_time):
        """Time interpolate operations."""
        patch = example_patch
        patch.interpolate(time=interp_time)

    @pytest.mark.benchmark
    def test_decimate(self, example_patch):
        """Time decimation."""
        patch = example_patch
        patch.decimate(time=2)
        patch.decimate(time=10, filter_type="iir")
        patch.decimate(time=10, filter_type="fir")
        patch.decimate(time=10, filter_type=None)

    @pytest.mark.benchmark
    @pytest.mark.smoke
    def test_select(self, example_patch):
        """Selecting on time/distance dimension"""
        patch = example_patch
        patch.select(distance=(100, 200))
        t1 = patch.get_coord("time").min() + np.timedelta64(1, "s")
        t2 = t1 + np.timedelta64(3, "s")
        patch.select(time=(None, t1))
        patch.select(time=(t1, None))
        patch.select(time=(t1, t2))

    @pytest.mark.benchmark
    def test_update_existing_coords(self, example_patch):
        """Time update_coords re-passing already-validated BaseCoords."""
        patch = example_patch
        coords = patch.coords
        patch.update_coords(
            time=coords.coord_map["time"],
            distance=coords.coord_map["distance"],
        )

    @pytest.mark.benchmark
    def test_sobel_filter(self, example_patch):
        """Time the Sobel filter."""
        patch = example_patch
        patch.sobel_filter(dim="time")

    @pytest.mark.benchmark
    def test_standardize(self, example_patch):
        """Time standardization operation."""
        patch = example_patch
        patch.standardize(dim="time")

    @pytest.mark.benchmark
    def test_taper(self, example_patch):
        """Time tapering operations."""
        patch = example_patch
        patch.taper(time=0.1)

    @pytest.mark.benchmark
    def test_transpose(self, example_patch):
        """Time transpose operations."""
        patch = example_patch
        dims = patch.dims[::-1]
        patch.transpose(*dims)

    @pytest.mark.benchmark
    def test_transpose_noop(self, example_patch):
        """Time a no-op transpose (same dimension order)."""
        patch = example_patch
        patch.transpose(*patch.dims)

    @pytest.mark.benchmark
    def test_squeeze_noop(self, example_patch):
        """Time a no-op squeeze (no length-1 dimensions)."""
        patch = example_patch
        patch.squeeze()

    @pytest.mark.benchmark
    def test_roll(self, example_patch):
        """Time roll/shift operations."""
        patch = example_patch
        patch.roll(time=10, samples=True)

    @pytest.mark.benchmark
    def test_snap_coords(self, patch_uneven_time):
        """Time coordinate snapping."""
        patch = patch_uneven_time
        patch.snap_coords("time")

    @pytest.mark.benchmark
    def test_snap_coords_already_even(self, example_patch):
        """Time snapping an already even/sorted patch (no-op fast path)."""
        patch = example_patch
        patch.snap_coords("time", "distance")

    @pytest.mark.benchmark
    def test_hampel_filter_non_approximate(self, example_patch):
        """Time the Hampel filter."""
        example_patch.hampel_filter(
            threshold=3.0, distance=3, time=5, samples=True, approximate=False
        )

    @pytest.mark.benchmark
    def test_hampel_filter(self, example_patch):
        """Time the Hampel filter."""
        example_patch.hampel_filter(
            threshold=3.0, distance=3, time=5, samples=True, approximate=True
        )

    @pytest.mark.benchmark
    def test_wiener_filter(self, example_patch):
        """Time the Wiener filter."""
        patch = example_patch
        patch.wiener_filter(time=3, samples=True)

    @pytest.mark.benchmark
    def test_line_mute(self, example_patch):
        """Time 2D line mute with velocity lines."""
        patch = example_patch
        patch.line_mute(
            time=(0, [0, 0.3]),
            distance=(None, [0, 300]),
            smooth=0.02,
        )

    @pytest.mark.benchmark
    def test_slope_mute(self, example_patch):
        """Time slope mute between velocities."""
        patch = example_patch
        patch.slope_mute(slopes=(1000, 3000))


class TestPatchConstructionBenchmarks:
    """Benchmarks for the patch construction paths."""

    @pytest.fixture(scope="module")
    def new_data(self, example_patch):
        """Data for constructing new patches; built outside the timed call."""
        return np.asarray(example_patch.data) * 2

    @pytest.fixture(scope="module")
    def decimated(self, example_patch):
        """A coord manager with one dimension shortened."""
        coord = example_patch.get_coord("time")[::2]
        return example_patch.coords.update(time=coord)

    @pytest.mark.benchmark
    def test_new_data_only(self, example_patch, new_data):
        """Time new when only data changes; coords and attrs are reused."""
        example_patch.new(data=new_data)

    @pytest.mark.benchmark
    def test_new_with_coords(self, example_patch, decimated):
        """Time new when the coords change, so attrs must be rebuilt."""
        example_patch.new(data=example_patch.data[:, ::2], coords=decimated)

    @pytest.mark.benchmark
    def test_new_with_coords_and_attrs(self, example_patch, new_data):
        """Time new when both coords and attrs are passed."""
        patch = example_patch
        patch.new(data=new_data, coords=patch.coords, attrs=patch.attrs)

    @pytest.mark.benchmark
    def test_patch_init(self, example_patch, new_data):
        """
        Time the normal constructor.

        This is a control; it should not move, since the strict path is
        deliberately left alone.
        """
        patch = example_patch
        dc.Patch(data=new_data, coords=patch.coords, dims=patch.dims, attrs=patch.attrs)


class TestTransformBenchmarks:
    """Benchmarks for patch transform operations."""

    @pytest.fixture
    def dft_patch(self, example_patch):
        """Get DFT patch for benchmarks."""
        return example_patch.dft("time")

    @pytest.mark.benchmark
    def test_indefinite_integrate(self, example_patch):
        """Integrate along time axis."""
        example_patch.integrate(dim="time", definite=False)

    @pytest.mark.benchmark
    def test_definite_integrate(self, example_patch):
        """Integrate along time axis."""
        example_patch.integrate(dim="time", definite=True)

    @pytest.mark.benchmark
    def test_differentiate(self, example_patch):
        """Differentiate along time axis."""
        example_patch.differentiate(dim="time")

    @pytest.mark.benchmark
    def test_dft(self, example_patch):
        """The discrete fourier transform."""
        example_patch.dft(dim="time")

    @pytest.mark.benchmark
    def test_idft(self, dft_patch):
        """The inverse of the fourier transform."""
        dft_patch.idft()

    @pytest.mark.benchmark
    def test_stft(self, example_patch):
        """Time short time fourier transform transform."""
        patch = example_patch
        patch.stft(time=1, overlap=0.25)

    @pytest.mark.benchmark
    def test_hilbert(self, example_patch):
        """Time Hilbert transform."""
        patch = example_patch
        patch.hilbert(dim="time")

    @pytest.mark.benchmark
    def test_envelope(self, example_patch):
        """Time envelope calculation."""
        patch = example_patch
        patch.envelope(dim="time")

    @pytest.mark.benchmark
    def test_dispersion_phase_shift(self, example_patch):
        """A dispersion image of 100 velocities and 360 frequencies."""
        velocities = np.linspace(150, 1500, 100)
        example_patch.dispersion_phase_shift(velocities, approx_freq=(5, 50))


class TestVisualizationBenchmarks:
    """Benchmarks for patch visualization operations (or str repr)."""

    @pytest.mark.benchmark
    @pytest.mark.usefixtures("cleanup_mpl")
    def test_waterfall(self, example_patch):
        """Timing for waterfall patch."""
        example_patch.viz.waterfall()

    @pytest.mark.benchmark
    def test_str(self, example_patch):
        """Timing for getting str rep."""
        str(example_patch)

    @pytest.mark.benchmark
    def test_repr(self, example_patch):
        """Time representation generation."""
        repr(example_patch)

    @pytest.mark.usefixtures("cleanup_mpl")
    @pytest.mark.benchmark
    def test_wiggle(self, example_patch):
        """Time wiggle plot visualization."""
        patch = example_patch.select(distance=(0, 100))  # Subset for performance
        patch.viz.wiggle()

    @pytest.mark.usefixtures("cleanup_mpl")
    @pytest.mark.benchmark
    def test_wiggle_shade(self, example_patch):
        """Time a shaded wiggle plot of every trace in the patch."""
        example_patch.viz.wiggle(shade=True)


class TestAggregationBenchmarks:
    """Benchmarks for patch aggregation operations."""

    @pytest.mark.benchmark
    def test_mean(self, example_patch):
        """Time mean aggregation."""
        patch = example_patch
        patch.mean(dim="time")
        patch.mean(dim="distance")

    @pytest.mark.benchmark
    def test_max(self, example_patch):
        """Time max aggregation."""
        patch = example_patch
        patch.max(dim="time")
        patch.max(dim="distance")

    @pytest.mark.benchmark
    def test_min(self, example_patch):
        """Time min aggregation."""
        patch = example_patch
        patch.min(dim="time")
        patch.min(dim="distance")

    @pytest.mark.benchmark
    def test_std(self, example_patch):
        """Time standard deviation aggregation."""
        patch = example_patch
        patch.std(dim="time")
        patch.std(dim="distance")

    @pytest.mark.benchmark
    def test_sum(self, example_patch):
        """Time sum aggregation."""
        patch = example_patch
        patch.sum(dim="time")
        patch.sum(dim="distance")

    @pytest.mark.benchmark
    def test_median(self, example_patch):
        """Time median aggregation."""
        patch = example_patch
        patch.median(dim="time")
        patch.median(dim="distance")

    @pytest.mark.benchmark
    def test_first(self, example_patch):
        """Time first aggregation."""
        patch = example_patch
        patch.first(dim="time")

    @pytest.mark.benchmark
    def test_last(self, example_patch):
        """Time last aggregation."""
        patch = example_patch
        patch.last(dim="distance")


class TestRollingBenchmarks:
    """Benchmarks for rolling window operations."""

    @pytest.fixture(scope="module")
    def small_roller(self, example_patch):
        """Get a rolling object"""
        return example_patch.window(time=5, samples=True, align="right")

    @pytest.fixture(scope="module")
    def big_roller(self, example_patch):
        """Get a large rolling object"""
        patch = example_patch
        time = patch.get_coord("time")
        roll_time = dc.to_float(time.coord_range()) / 4
        return example_patch.window(time=roll_time, align="right")

    @pytest.mark.benchmark
    def test_rolling_small_roller_mean(self, small_roller):
        """Time rolling mean calculation for small roller."""
        small_roller.mean()

    @pytest.mark.benchmark
    def test_rolling_large_roller_mean(self, big_roller):
        """Time rolling mean calculation."""
        big_roller.mean()

    @pytest.mark.benchmark
    def test_rolling_mean_full_call(self, example_patch):
        """Time a complete rolling mean, including roller construction."""
        example_patch.window(time=5, samples=True).mean()


class TestAlignBenchmarks:
    """Benchmarks for align_to_coord operation."""

    @pytest.fixture(scope="module")
    def patch_2d_with_1d_shift(self):
        """Create a 2D patch with 1D shift coordinate."""
        patch = dc.get_example_patch()
        time = patch.get_array("time")
        distance = patch.get_array("distance")
        shift_time_samples = np.arange(len(distance))
        shift_time_absolute = time[shift_time_samples]
        shift_relative = shift_time_absolute - shift_time_absolute.min()
        return patch.update_coords(
            shift_time=("distance", shift_relative),
        )

    @pytest.mark.benchmark
    def test_align_1d_shift_full(self, patch_2d_with_1d_shift):
        """Benchmark 2D patch with 1D shift coordinate (300 shifts), full mode."""
        patch = patch_2d_with_1d_shift
        patch.align_to_coord(time="shift_time", mode="full")

    @pytest.mark.benchmark
    def test_align_1d_shift_valid(self, patch_2d_with_1d_shift):
        """Benchmark 2D patch with 1D shift coordinate (300 shifts), valid mode."""
        patch = patch_2d_with_1d_shift
        patch.align_to_coord(time="shift_time", mode="valid")


class TestIdentityOverhead:
    """
    What maintaining the lineage ids costs.

    The charge is per operation -- canonicalizing the call and digesting
    it -- so it is invisible next to real signal processing and plain
    next to an operation which barely touches the data. Both ends are
    timed, because it is the cheap end which decides whether the
    `patch_provenance` knob is worth keeping.

    Repeating one call is the cheap case: `call_operation_id` memoizes, so
    the second identical call pays the lookup and not the digest. Real
    loops vary their arguments, so the uncached case is timed too.
    """

    @pytest.fixture(scope="class")
    def tiny_patch(self):
        """The smallest patch worth having: all overhead, no work."""
        return dc.Patch(
            data=np.ones((2, 2)),
            coords={"distance": np.arange(2), "time": np.arange(2)},
            dims=("distance", "time"),
        )

    @pytest.fixture(scope="class")
    def big_mask(self, example_patch):
        """A mask the operation id has to hash, being an array parameter."""
        return np.asarray(example_patch.data) > 0.5

    @pytest.fixture()
    def ids_disabled(self):
        """
        Turn the ids off around a benchmark, not inside it.

        Entering the context builds and validates a whole config, which
        is not what the control is supposed to be measuring.
        """
        with config_context(patch_provenance="disabled"):
            yield

    @pytest.mark.benchmark
    def test_identity_overhead_tiny_patch(self, tiny_patch):
        """The charge on a call which does nothing else, memoized."""
        tiny_patch.transpose()

    @pytest.mark.benchmark
    def test_identity_overhead_tiny_patch_disabled(self, tiny_patch, ids_disabled):
        """The same call with the ids off, as the control."""
        tiny_patch.transpose()

    @pytest.mark.benchmark
    def test_identity_overhead_uncached(self, tiny_patch):
        """
        The charge with the memo missed, which is what a real loop pays.

        The cache is cleared rather than the arguments varied, so this
        times the same call as the memoized benchmark above and the two
        differ by the digest alone.
        """
        _OPERATION_IDS.clear()
        tiny_patch.transpose()

    @pytest.mark.benchmark
    def test_identity_overhead_uncached_disabled(self, tiny_patch, ids_disabled):
        """The control for the uncached charge, clearing included."""
        _OPERATION_IDS.clear()
        tiny_patch.transpose()

    @pytest.mark.benchmark
    def test_identity_overhead_array_argument(self, example_patch, big_mask):
        """An array parameter is hashed, which is the one unflat cost."""
        example_patch.where(big_mask)

    @pytest.mark.benchmark
    def test_identity_overhead_array_argument_disabled(
        self, example_patch, big_mask, ids_disabled
    ):
        """The control: the same call without hashing the mask."""
        example_patch.where(big_mask)

    @pytest.mark.benchmark
    def test_identity_overhead_real_work(self, example_patch):
        """Next to actual filtering the charge should not be findable."""
        example_patch.pass_filter(time=(10, 100))

    @pytest.mark.benchmark
    def test_identity_overhead_real_work_disabled(self, example_patch, ids_disabled):
        """The control for real work."""
        example_patch.pass_filter(time=(10, 100))

    @pytest.mark.benchmark
    def test_processor_operation_id(self, example_patch):
        """Building an operation and asking it what it is."""
        Normalize(dim="time").operation_id
