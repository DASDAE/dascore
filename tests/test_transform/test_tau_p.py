"""Tests for Dispersion transforms."""

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import ParameterError
from dascore.transform._taup_kernels import _jit_taup_general, _jit_taup_uniform
from dascore.transform.taup import TauP, tau_p
from dascore.utils.misc import suppress_warnings
from dascore.utils.time import to_timedelta64


def linear_slope_patch(nch, nt, vel, t0, dist=[]):
    """Return a patch with a linear slope event."""
    # Create attributes, or metadata
    attrs = dict(category="DAS", id="linear_slope", data_units="um/(m * s)")

    dt = 1 / 1000

    if np.size(dist) != nch:
        distance_start = 0
        dx = 1.0
        distance_step = dx
        distance = distance_start + np.arange(nch) * distance_step
    else:
        distance = dist

    # Create coordinates, labels for each axis in the array.
    time_start = dc.to_datetime64("2017-09-18")
    time_step = to_timedelta64(dt)
    time = time_start + np.arange(nt) * time_step

    coords = dict(time=time, distance=distance)

    # Define dimensions (first label corresponds to data axis 0)
    dims = ("distance", "time")

    array = np.zeros(shape=(nch, nt))

    if vel > 0:
        for i in range(nch):
            t = int((t0 + distance[i] / vel) / dt)
            array[i, t] += 1.0
    else:
        for i in range(nch):
            t = int((t0 + np.abs((distance[-1] - distance[i]) / vel)) / dt)
            array[i, t] += 1.0

    pa = dc.Patch(data=array, coords=coords, attrs=attrs, dims=dims)
    return pa


class TestTauP:
    """Tests for the tau-p module."""

    @pytest.fixture(scope="class")
    def tau_p_patch(self, random_patch):
        """Returns the random patched transformed to tau-p."""
        pytest.importorskip("numba")
        test_vels = np.linspace(1500, 5000, 100)

        with suppress_warnings(DeprecationWarning):
            out = tau_p(random_patch, test_vels)
        return out

    def test_tau_p_consistency(self, tau_p_patch):
        """Checks consistency of tau_p module."""
        pytest.importorskip("numba")
        # assert time dimension
        assert "time" in tau_p_patch.dims
        # assert slowness dimension
        assert "slowness" in tau_p_patch.dims

        p_vals = tau_p_patch.coords.get_array("slowness")
        n_p_vals = len(p_vals)

        assert n_p_vals % 2 == 0
        n_p_vals = int(n_p_vals / 2)

        assert np.array_equal(
            p_vals[0:n_p_vals], -1.0 / np.flip(np.linspace(1500, 5000, 100))
        )
        assert np.array_equal(
            p_vals[n_p_vals : 2 * n_p_vals], 1.0 / np.linspace(1500, 5000, 100)
        )

    def test_negative_vel_raises(self, random_patch):
        """Ensures negative velocities raise an error"""
        msg = "Input velocities must be positive."
        velocities = np.array([1000, 1100, -200, 1000])
        with pytest.raises(ParameterError, match=msg):
            random_patch.tau_p(velocities=velocities)

    def test_non_monotonic_vel_raises(self, random_patch):
        """Ensures non monotonic velocities raise an error"""
        msg = "Input velocities must be monotonically increasing."
        velocities = np.array([1000, 1100, 300, 1200])
        with pytest.raises(ParameterError, match=msg):
            random_patch.tau_p(velocities=velocities)

        velocities = np.array([1000, 1100, 1100, 1200])
        with pytest.raises(ParameterError, match=msg):
            random_patch.tau_p(velocities=velocities)

    def test_slowness_vals(self):
        """Ensures correct slowness and tau values are computed"""
        pytest.importorskip("numba")
        test_vels = np.linspace(1000, 3000, 101)
        # The assertions below allow 20 m/s, which is exactly one step of
        # test_vels, so argmax has to land on the right bin outright. At this
        # aperture the runner-up peaks at 0.73 of the winner across the four
        # cases; at 200x600 it reaches 0.996, close enough to tie.
        nch = 400
        nt = 1000

        # positive slope
        vel = 1500
        t0 = 0.3
        linear_patch = linear_slope_patch(nch, nt, vel, t0)
        tau_p_patch = linear_patch.tau_p(test_vels)
        p_vals = tau_p_patch.get_coord("slowness")
        t_vals = tau_p_patch.get_coord("time")
        a = tau_p_patch.data
        (p_ind, t_ind) = np.unravel_index(a.argmax(), a.shape)
        assert np.abs(1.0 / p_vals[p_ind] - vel) < 20
        assert np.abs((t_vals[t_ind] - t_vals[0]) / np.timedelta64(1, "s") - t0) < 0.02

        # negative slope
        vel = -2000
        t0 = 0.5
        linear_patch = linear_slope_patch(nch, nt, vel, t0)
        tau_p_patch = linear_patch.tau_p(test_vels)
        p_vals = tau_p_patch.get_coord("slowness")
        t_vals = tau_p_patch.get_coord("time")
        a = tau_p_patch.data
        (p_ind, t_ind) = np.unravel_index(a.argmax(), a.shape)
        assert np.abs(1.0 / p_vals[p_ind] - vel) < 20
        assert np.abs((t_vals[t_ind] - t_vals[0]) / np.timedelta64(1, "s") - t0) < 0.02

        # Random spacing so the increments are not their own reverse; the
        # symmetry test below is the direct guard for the negative half.
        rng = np.random.default_rng(0)
        dist = np.concatenate([[0.0], np.cumsum(rng.uniform(0.5, 2.5, nch - 1))])

        # positive slope, non-equal distance
        vel = 1800
        t0 = 0.4
        linear_patch = linear_slope_patch(nch, nt, vel, t0, dist)
        tau_p_patch = linear_patch.tau_p(test_vels)
        p_vals = tau_p_patch.get_coord("slowness")
        t_vals = tau_p_patch.get_coord("time")
        a = tau_p_patch.data
        (p_ind, t_ind) = np.unravel_index(a.argmax(), a.shape)
        assert np.abs(1.0 / p_vals[p_ind] - vel) < 20
        assert np.abs((t_vals[t_ind] - t_vals[0]) / np.timedelta64(1, "s") - t0) < 0.02

        # negative slope, non-equal distance
        vel = -1700
        t0 = 0.1
        linear_patch = linear_slope_patch(nch, nt, vel, t0, dist)
        tau_p_patch = linear_patch.tau_p(test_vels)
        p_vals = tau_p_patch.get_coord("slowness")
        t_vals = tau_p_patch.get_coord("time")
        a = tau_p_patch.data
        (p_ind, t_ind) = np.unravel_index(a.argmax(), a.shape)
        assert np.abs(1.0 / p_vals[p_ind] - vel) < 20
        assert np.abs((t_vals[t_ind] - t_vals[0]) / np.timedelta64(1, "s") - t0) < 0.02

    def test_coverage(self):
        """
        A small test of the jit'ed functions in python mode for coverage reasons.
        """
        pytest.importorskip("numba")
        data = np.zeros((10, 10))
        dx = 1
        dt = 1
        p_vals = np.array([1])
        _jit_taup_uniform.func(data, dx, dt, p_vals)
        distance = np.arange(10) * dt
        _jit_taup_general.func(data, distance, dt, p_vals)

    def test_general_kernel_negative_half_symmetry(self):
        """
        The negative-slowness half of the general kernel equals the positive
        half of the reversed problem. Non-palindromic spacing makes the two
        halves sample different time positions.
        """
        rng = np.random.default_rng(0)
        data = rng.standard_normal((12, 40))
        dist = np.cumsum(rng.uniform(1.0, 9.0, 12))
        p_vals = np.array([1 / 3000, 1 / 1500, 1 / 800])
        _, fwd = _jit_taup_general.func(data, dist, 0.01, p_vals)
        _, rev = _jit_taup_general.func(
            data[::-1].copy(), dist[-1] - dist[::-1], 0.01, p_vals
        )
        n_slo = p_vals.size
        assert np.allclose(fwd[:n_slo], rev[n_slo:][::-1])

    @pytest.mark.parametrize("distance", ([0.0, 10, 20, 30], [0.0, 7, 20, 31]))
    @pytest.mark.parametrize("order", ([3, 2, 1, 0], [2, 0, 3, 1]))
    def test_channel_order(self, distance, order):
        """Reordering channels, with their distances, changes nothing (#1804)."""
        pytest.importorskip("numba")
        rng = np.random.default_rng(0)
        data, velocities = rng.normal(size=(4, 64)), np.array([100.0, 200.0])
        for dt in (0.01, 0.001):
            patch = dc.Patch(
                data=data,
                coords={"distance": np.array(distance), "time": np.arange(64) * dt},
                dims=("distance", "time"),
            )
            expected = patch.tau_p(velocities).data
            out = patch.isel(distance=order).tau_p(velocities).data
            assert np.allclose(out, expected)

    def test_reversed_grid(self):
        """A reversed even gather gives the same sums, at the last sample too."""
        pytest.importorskip("numba")
        coords = {"distance": np.arange(4) * 0.3, "time": np.arange(16) * 0.01}
        patch = dc.Patch(data=np.ones((4, 16)), coords=coords, dims=tuple(coords))
        expected = patch.tau_p(np.array([1.0, 2.0])).data
        out = patch.isel(distance=[3, 2, 1, 0]).tau_p(np.array([1.0, 2.0])).data
        assert np.array_equal(out, expected)

    @pytest.mark.parametrize("distance", ([0.0, 10, 20, 30], [0.0, 7, 20, 31]))
    def test_falling_times(self, distance):
        """Falling times give the rising result, turned round."""
        pytest.importorskip("numba")
        data = np.random.default_rng(0).normal(size=(4, 64))
        coords = {"distance": np.array(distance), "time": np.arange(64) * 0.01}
        patch = dc.Patch(data=data, coords=coords, dims=tuple(coords))
        falling = patch.sort_coords("time", reverse=True)
        velocities = np.array([100.0, 200.0])
        out = falling.tau_p(velocities)
        assert np.array_equal(out.get_array("time"), falling.get_array("time"))
        assert np.array_equal(out.data[:, ::-1], patch.tau_p(velocities).data)

    def test_increasing_offsets_unchanged(self):
        """Uneven increasing distances round as before, at the last sample too."""
        pytest.importorskip("numba")
        coords = {"distance": np.array([0.1, 0.2, 0.5]), "time": np.arange(4) * 0.1}
        patch = dc.Patch(data=np.ones((3, 4)), coords=coords, dims=tuple(coords))
        assert patch.tau_p(np.array([1.0])).data[0, 0] == 1.0

    def test_time_distance_dim_order(self):
        """Patches ordered (time, distance) transform like their transpose."""
        pytest.importorskip("numba")
        test_vels = np.linspace(1000, 3000, 21)
        patch = linear_slope_patch(20, 100, 1500, 0.03)

        expected = patch.tau_p(test_vels)
        out = patch.transpose("time", "distance").tau_p(test_vels)

        assert out.dims == expected.dims
        assert np.array_equal(out.data, expected.data)


class TestTauPMetadata:
    """tau_p works out its result from metadata alone."""

    def test_two_sided_slownesses(self, random_patch):
        """Each velocity gives a negative and a positive slowness."""
        patch = random_patch.isel(time=slice(0, 50))
        taup = TauP(velocities=np.arange(1e3, 3e3, 5e2))
        out, _ = taup.get_metadata(patch.drop_data())
        assert out.dims == ("slowness", "time")
        assert out.shape == (8, 50)
        slowness = out.coords.get_array("slowness")[[0, 3, 4, -1]]
        assert np.allclose(slowness, [-4e-4, -1e-3, 1e-3, 4e-4])
        assert out.dtype == taup(patch).dtype == np.float64
