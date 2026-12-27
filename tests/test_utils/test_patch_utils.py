"""Test patch utilities."""

from __future__ import annotations

import pickle
import warnings
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal, get_type_hints

import numpy as np
import pandas as pd
import pydantic
import pytest
from pydantic import Field

import dascore as dc
from dascore.config import config_context
from dascore.constants import PatchType
from dascore.exceptions import (
    CoordMergeError,
    IncompatiblePatchError,
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    UnitError,
)
from dascore.models import ArrayLike
from dascore.utils.misc import suppress_warnings
from dascore.utils.patch import (
    _force_patch_merge,
    _unique_patch_names,
    align_patch_coords,
    check_data_units,
    check_dims,
    check_kind,
    concatenate_planned,
    get_dim_axis_value,
    get_patch_kind,
    get_patch_names,
    patch_function,
    stack_patches,
    swap_kwargs_dim_to_axis,
)
from dascore.warnings import DASCoreWarning


@dc.patch_function(required_dims=("time", "distance"))
def time_dist_dims(patch):
    """A dummy function to test time, distance dim requirement."""
    return patch


@dc.patch_function()
def add_one(patch):
    """A simple function which modifies the patch."""
    return patch.new(data=patch.data + 1)


@dc.patch_function(required_coords=("time", "distance"))
def time_dist_coord(patch):
    """A dummy function to test time, distance coord requirement."""
    return patch


@dc.patch_function(required_attrs=("bob",))
def require_bob(patch):
    """Require bob attribute."""
    return patch


@dc.patch_function(required_attrs={"bob": "what about?"})
def require_bob_value(patch):
    """Require bob attribute with specific value."""
    return patch


class TestPatchFunction:
    """Tests for patch function decorator."""

    def test_no_call(self, random_patch):
        """Ensure the decorator can be used with or without parens."""

        @dc.patch_function
        def func1(patch):
            """First test func."""
            return patch

        @dc.patch_function()
        def func2(patch):
            """Second test func."""
            return patch

        pa1 = func1(random_patch)
        pa2 = func2(random_patch)
        assert pa1.equals(pa2)

    def test_has_required_dims(self, random_patch):
        """Test that the required dimension check works."""
        # passes if this doesn't raise
        time_dist_dims(random_patch)

    def test_doesnt_have_required_dims(self, random_patch):
        """Raises if patch doesn't have required dimensions."""
        pa = random_patch.rename_coords(time="for_a_hug")

        with pytest.raises(PatchCoordinateError):
            time_dist_dims(pa)

    def test_has_required_coords(self, random_patch, random_dft_patch):
        """Test that the required coord check works."""
        # if the coords are dimensions it should work
        time_dist_coord(random_patch)
        # or if they are only coordinates it should work
        time_dist_coord(random_dft_patch)

    def test_doesnt_have_required_coords(self, random_patch):
        """Raises if patch doesn't have required coords."""
        pa = random_patch.rename_coords(time="for_a_hug")
        with pytest.raises(PatchCoordinateError):
            time_dist_coord(pa)

    def test_required_attrs(self, random_patch):
        """Tests for requiring certain attrs."""
        with pytest.raises(PatchAttributeError):
            require_bob(random_patch)

    def test_require_attr_exists(self, random_patch):
        """Test for requiring an attr exists but not checking value."""
        pa1 = random_patch.update_attrs(bob=1)
        pa2 = pa1.update_attrs(bob=2)
        # both these should not raise
        require_bob(pa1)
        require_bob(pa2)

    def test_require_attr_and_value(self, random_patch):
        """Tests for requiring attribute and specific value."""
        pa1 = random_patch.update_attrs(bob="what about?")
        pa2 = random_patch.update_attrs(bob="lightening")
        require_bob_value(pa1)  # should not raise
        with pytest.raises(PatchAttributeError, match="lightening"):
            require_bob_value(pa2)

    def test_access_original_function(self, random_patch):
        """Ensure the original function is still accessible."""
        hist1 = ",".join(random_patch.attrs["history"])
        # this calls the original function so it should bypass history logging
        out = require_bob.func(random_patch)
        hist2 = ",".join(out.attrs["history"])
        assert hist1 == hist2

    def test_type_checking(self, random_patch):
        """Ensure the type-checking for validate_call works."""

        @patch_function(validate_call=True)
        def some_func(
            patch: PatchType,
            some_int: int,
            specific_float: Annotated[float, Field(ge=0, le=1)],
            lit_str: Literal["bob", "bill", "marely"] = "bill",
        ):
            """A test function for type checking"""
            return patch

        patch = dc.get_example_patch()
        ok = some_func(patch, some_int=23, specific_float=0.2, lit_str="bob")
        assert isinstance(ok, dc.Patch)
        assert ok is patch

        with pytest.raises(pydantic.ValidationError):
            some_func(patch, some_int=10, specific_float=20.0)

    def test_data_type(self, random_patch):
        """Ensure the decorator can set the output data_type."""

        @patch_function(data_type="strain_rate")
        def some_func(patch):
            """A test function for setting the output data_type."""
            return patch.new(data=patch.data + 1)

        out = some_func(random_patch)

        assert out.attrs.data_type == "strain_rate"

    def test_data_type_overwrites_returned_patch_attr(self, random_patch):
        """Ensure the decorator data_type takes precedence."""

        @patch_function(data_type="strain_rate")
        def some_func(patch):
            """A test function with a conflicting output data_type."""
            return patch.new(data=patch.data + 1, attrs={"data_type": "velocity"})

        out = some_func(random_patch)

        assert out.attrs.data_type == "strain_rate"

    def test_data_type_none_preserves_existing_behavior(self, random_patch):
        """Ensure the default data_type argument leaves attrs unchanged."""

        @patch_function()
        def some_func(patch):
            """A test function without decorator-managed data_type."""
            return patch.new(data=patch.data + 1, attrs={"data_type": "velocity"})

        out = some_func(random_patch)

        assert out.attrs.data_type == "velocity"

    def test_data_type_none_preserves_inherited_data_type(self, random_patch):
        """Ensure the default data_type argument preserves inherited attrs."""

        @patch_function()
        def some_func(patch):
            """A test function without decorator-managed data_type."""
            return patch.new(data=patch.data + 1)

        patch = random_patch.update_attrs(data_type="velocity")
        out = some_func(patch)

        assert out.attrs.data_type == "velocity"

    def test_empty_data_type_clears_returned_patch_attr(self, random_patch):
        """Ensure the decorator can clear the output data_type."""

        @patch_function(data_type="")
        def some_func(patch):
            """A test function for clearing data_type."""
            return patch.new(data=patch.data + 1, attrs={"data_type": "velocity"})

        out = some_func(random_patch)

        assert out.attrs.data_type == ""

    def test_data_type_and_history_use_one_attr_update(self, random_patch, monkeypatch):
        """
        Ensure decorator-managed attrs are updated together.

        A performance guard that keeps its spy: a second attrs update gives
        the same attrs, only slower, so the count of updates is its only
        witness.
        """
        update_count = 0
        original_update_attrs = dc.Patch.update_attrs

        def update_attrs(self, **attrs):
            nonlocal update_count
            update_count += 1
            return original_update_attrs(self, **attrs)

        @patch_function(data_type="strain_rate")
        def some_func(patch):
            """A test function for setting data_type and history."""
            return patch.new(data=patch.data + 1)

        monkeypatch.setattr(dc.Patch, "update_attrs", update_attrs)
        out = some_func(random_patch)

        assert out.attrs.data_type == "strain_rate"
        assert len(out.attrs.history) == len(random_patch.attrs.history) + 1
        assert update_count == 1


class TestHistory:
    """Tests for tracking patch processing history."""

    def test_simple_history(self, random_patch):
        """Just make sure function is logged."""
        out = add_one(random_patch)
        history = out.attrs["history"]
        assert len(history) == 1
        assert "add_one" in history[0]

    def test_history_by_method_name(self, random_patch):
        """`history="method_name"` records the name without the arguments."""

        @dc.patch_function(history="method_name")
        def named_only(patch, value=1):
            """Return a new patch, so the call is recorded."""
            return patch.update_attrs(station=str(value))

        history = named_only(random_patch, value=2).attrs["history"]
        assert history[-1] == "named_only"

    def test_original_history_unchanged(self, random_patch):
        """Ensure logging history only occurs on new Patch."""
        first_history = list(random_patch.attrs["history"])
        _ = add_one(random_patch)
        last_history = list(random_patch.attrs["history"])
        assert first_history == last_history

    def test_no_history_unchanged_patch(self, random_patch):
        """
        Ensure no new history is created by a function that returns the same patch.
        """
        out = time_dist_dims(random_patch)
        assert out.attrs.history == random_patch.attrs.history
        # No new patch should have been created.
        assert out is random_patch

    def test_patch_argument_truncated(self, random_patch):
        """
        Ensure patch arguments are truncated in history (issue #529).
        """

        @patch_function()
        def func_with_patch_arg(patch, other_patch):
            """Test function with patch argument."""
            return patch.new(data=patch.data + 1)

        other = random_patch.mean("time")
        result = func_with_patch_arg(random_patch, other_patch=other)
        history_str = result.attrs.history[0]

        # History should contain truncated representation, not full patch string
        assert "Patch..." in history_str
        # Should not contain the full multi-line patch representation
        assert "\n➤ Coordinates" not in history_str
        assert "\n➤ Data" not in history_str
        # Check it's reasonably short (less than 100 chars)
        assert len(history_str) < 100

    def test_history_disabled_for_patch_function(self, random_patch):
        """Decorator-based history should respect disabled config."""
        with config_context(patch_history="disabled"):
            out = add_one(random_patch)
        assert out.attrs.history == random_patch.attrs.history

    def test_disabled_preserves_existing_history(self, random_patch):
        """Disabling history should stop new entries without clearing old ones."""
        patch = random_patch.pass_filter(time=(10, 20))
        original_history = patch.attrs.history
        with config_context(patch_history="disabled"):
            out = add_one(patch)
        assert out.attrs.history == original_history

    def test_concatenate_history_disabled(self, random_patch):
        """Concatenate should use the shared history helper."""
        with config_context(patch_history="disabled"):
            out = dc.spool([random_patch, random_patch.new()]).concatenate(time=None)
            assert len(out) == 1
            assert out[0].attrs.history == random_patch.attrs.history

    def test_stack_history_disabled(self, random_patch):
        """Stack should use the shared history helper."""
        with config_context(patch_history="disabled"):
            out = stack_patches([random_patch, random_patch])
        assert out.attrs.history == random_patch.attrs.history


class TestPatchMergeWorkflow:
    """Tests for the supported patch merge workflow."""

    def test_binary_ops_ignore_private_attrs(self, random_patch):
        """Binary ops should work on patches with different private ids."""
        patch_1 = random_patch.update_attrs(_source_patch_key="one")
        patch_2 = random_patch.update_attrs(_source_patch_key="two")
        out = patch_1 + patch_2
        assert isinstance(out, dc.Patch)
        assert out.attrs["_source_patch_key"] == "one"

    def test_binary_ops_carry_what_either_operand_states(self, random_patch):
        """A value only one operand states is carried, whichever it is."""
        keyed = random_patch.update_attrs(acquisition_key="TA.R2D1..RAW")
        for first, second in [(random_patch, keyed), (keyed, random_patch)]:
            assert (first + second).attrs.acquisition_key == "TA.R2D1..RAW"

    def test_binary_ops_keep_the_first_operands_attrs(self, random_patch):
        """Attrs outside the kind never refuse an operation; the first wins."""
        first = random_patch.update_attrs(foo="a")
        second = random_patch.update_attrs(foo="b", bar="b")
        attrs = (first + second).attrs
        assert attrs.foo == "a"
        assert attrs.bar == "b"


class TestGetDimAxisValue:
    """Tests for getting the dimension name, axis, and value."""

    def test_raises_no_overlap(self, random_patch):
        """Test that an exception is raised when key doesn't exist."""
        kwargs = {}
        msg = "You must specify"
        with pytest.raises(ParameterError, match=msg):
            get_dim_axis_value(random_patch, kwargs=kwargs)

    def test_raises_extra(self, random_patch):
        """Ensure extra args/kwargs raise."""
        msg = "not found in the patch"
        with pytest.raises(PatchCoordinateError, match=msg):
            get_dim_axis_value(random_patch, kwargs={"bob": 10, "time": None})
        with pytest.raises(PatchCoordinateError, match=msg):
            get_dim_axis_value(random_patch, args=("bob", "distance"))

    def test_get_single(self, random_patch):
        """Ensure a single kwarg works."""
        value = 10
        for axis, dim in enumerate(random_patch.dims):
            # test kwargs
            out = get_dim_axis_value(random_patch, kwargs={dim: value})
            assert len(out) == 1
            assert out[0] == (dim, axis, value)
            # test args
            out = get_dim_axis_value(random_patch, args=(dim,))
            assert len(out) == 1
            assert out[0] == (dim, axis, None)

    def test_multiple(self, random_patch):
        """Ensure multiple kwargs works."""
        kwargs = {x: 10 for x in random_patch.dims}
        # Allow multiple should return a tuple.
        out = get_dim_axis_value(random_patch, kwargs=kwargs, allow_multiple=True)
        assert len(out) == len(random_patch.dims)
        # But if not it should raise
        msg = "You must specify"
        with pytest.raises(ParameterError, match=msg):
            get_dim_axis_value(random_patch, kwargs=kwargs, allow_multiple=False)


class TestAlignPatches:
    """Tests for aligning patches."""

    def test_align_self(self, random_patch):
        """A patch should align with itself."""
        out1, out2 = align_patch_coords(random_patch, random_patch)
        assert out1 == out2 == random_patch

    def test_different_dims(self, random_patch):
        """Ensure alignment works for different dimensions."""
        no_time = random_patch.select(time=0, samples=True).squeeze()
        out1, out2 = align_patch_coords(no_time, random_patch)
        assert out1.dims == out2.dims
        assert out1.ndim == out2.ndim
        eq_or_q = [x == y or 1 in {x, y} for x, y in zip(out1.shape, out2.shape)]
        assert all(eq_or_q)

    def test_subset(self, random_patch):
        """Ensure a subset of a patch slices output."""
        sub = random_patch.select(time=(1, 15), samples=True)
        out1, out2 = align_patch_coords(sub, random_patch)
        assert out1.shape == out2.shape
        assert out1.coords == out2.coords
        # The data should all be the same since this is a sub-patch.
        assert np.all(out1.data == out2.data)

    def test_align_no_overlap_raises(self, random_patch):
        """Sharing a dimension but none of its values is a conflict."""
        dist = random_patch.get_coord("distance")
        new = random_patch.update_coords(distance_min=dist.max() + 10)
        with pytest.raises(PatchCoordinateError, match="share no values"):
            align_patch_coords(new, random_patch)

    def test_no_common_dims_raises(self, random_patch):
        """Patches with no common dims should not be align-able."""
        new = random_patch.rename_coords(time="money", distance="gold")
        msg = "align patches with no shared dimensions."
        with pytest.raises(PatchCoordinateError, match=msg):
            align_patch_coords(new, random_patch)

    def test_new_dims_each_patch(self, random_patch):
        """Tests for when there are new dimensions on each patch."""
        small = random_patch.select(time=(0, 10), distance=(0, 12), samples=True)
        p1 = small.rename_coords(time="money")
        p2 = small.rename_coords(time="about")
        out1, out2 = align_patch_coords(p1, p2)
        assert out1.dims == out2.dims
        assert out1.ndim == out2.ndim

    def test_transposed(self, random_patch):
        """Equal coords in another dimension order are transposed to match."""
        flipped = random_patch.transpose()
        _, out2 = align_patch_coords(random_patch, flipped)
        assert out2.dims == random_patch.dims
        assert np.array_equal(out2.data, random_patch.data)
        added = random_patch + flipped
        assert np.array_equal(added.data, random_patch.data * 2)

    def test_len_1_non_coord_patch(self, random_patch):
        """Tests for when there are non-coordinate dimensions of len 1."""
        non_patch = random_patch.first("time")
        # Coords should be expanded in out2.
        out1, out2 = align_patch_coords(non_patch, random_patch)
        desired_shape = tuple(max(x, y) for x, y in zip(out1.shape, out2.shape))
        # This will raise if the shapes aren't broadcastable
        np.broadcast_shapes(out1.shape, out2.shape, desired_shape)

    def test_later_window_in_epoch_seconds(self):
        """Windows share the times both have, however large. See #1963."""
        times = 1_700_000_000.0 + np.arange(40) * 0.1
        patch = dc.Patch(np.arange(40.0), {"time": times}, ("time",))
        first, second = (patch.select(time=x, samples=True) for x in ((0, 20), (5, 25)))
        assert first != second.new(data=first.data)
        assert (first - second).shape == (15,)
        assert np.all((first - second).data == 0)
        # The same labels, written down after a detour through other units.
        second = second.set_units(time="s").convert_units(time="min")
        assert (first - second.convert_units(time="s")).shape == (15,)
        with pytest.raises(PatchCoordinateError, match="share no values"):
            first + patch.select(time=(20, 40), samples=True)

    def test_labels_in_two_units(self):
        """Labels are matched in the units of the first patch. See #1962."""
        patch = dc.Patch(np.arange(5.0), {"distance": np.arange(5.0)}, ("distance",))
        patch = patch.set_units(distance="m")
        feet = patch.convert_units(distance="ft")
        for out in (patch - feet, patch.where(patch >= 0, feet) - patch):
            assert out.get_coord("distance") == patch.get_coord("distance")
            assert np.all(out.data == 0)
        out = patch.where(patch < 0, feet + 10)
        assert np.array_equal(out.data, patch.data + 10)
        # Zero is the one place which the same numbers mean in both units.
        assert (patch + patch.set_units(distance="ft")).shape == (1,)
        with pytest.raises(UnitError, match="Cannot convert"):
            patch + patch.set_units(distance="s")
        assert (patch + patch.set_units(distance=None)).shape == (5,)


class TestCheckKind:
    """Tests for deciding whether two patches are the same kind."""

    def test_kind_is_the_configured_attrs(self, random_patch):
        """The kind holds exactly the config's attrs, in order."""
        kind = get_patch_kind(random_patch)
        names = dc.get_config().patch_kind_attrs
        assert tuple(kind) == names
        assert kind["tag"] == random_patch.attrs.tag
        # Attrs work as well as patches.
        assert get_patch_kind(random_patch.attrs) == kind

    def test_processing_keeps_kind(self, random_patch):
        """Coordinates, history, units, and ids never enter the kind."""
        changed = (
            random_patch.pass_filter(time=(None, 10))
            .select(time=(1, 20), samples=True)
            .set_units("m/s")
        )
        assert check_kind(random_patch, changed)

    @pytest.mark.parametrize(
        "update",
        [
            {"acquisition_key": "TA.R2D1..RAW"},
            {"data_category": "DTS"},
            {"tag": "other"},
        ],
    )
    def test_kind_attr_conflicts(self, random_patch, update):
        """A conflicting kind attr raises, warns, or quietly reports False."""
        random_patch = random_patch.update_attrs(
            acquisition_key="DAS.R2D1..RAW", data_category="DAS", tag="a"
        )
        other = random_patch.update_attrs(**update)
        msg = "not the same kind"
        with pytest.raises(IncompatiblePatchError, match=msg):
            check_kind(random_patch, other)
        with pytest.warns(UserWarning, match=msg):
            assert not check_kind(random_patch, other, check_behavior="warn")
        with suppress_warnings(action="error"):
            assert not check_kind(random_patch, other, check_behavior="ignore")

    def test_message_names_the_attr(self, random_patch):
        """The error says which attribute differs and how."""
        other = random_patch.update_attrs(tag="other")
        with pytest.raises(IncompatiblePatchError, match="'tag'") as info:
            check_kind(random_patch, other)
        assert "patch_kind_attrs" in str(info.value)

    def test_custom_attr_is_not_kind_unless_configured(self, random_patch):
        """Only the configured names count; config can add to them."""
        pa1 = random_patch.update_attrs(foo="a")
        pa2 = random_patch.update_attrs(foo="b")
        assert check_kind(pa1, pa2)
        with config_context(patch_kind_attrs=("foo",)):
            with pytest.raises(IncompatiblePatchError, match="'foo'"):
                check_kind(pa1, pa2)
            # and the default names no longer matter
            assert check_kind(pa1, pa1.update_attrs(tag="other"))

    def test_missing_attr_matches_anything(self, random_patch):
        """For two operands a missing value is a wildcard; known ones can clash."""
        with config_context(patch_kind_attrs=("foo",)):
            assert get_patch_kind(random_patch)["foo"] is None
            assert check_kind(random_patch, random_patch.new())
            assert check_kind(random_patch, random_patch.update_attrs(foo="a"))
            with pytest.raises(IncompatiblePatchError, match="'foo'"):
                check_kind(
                    random_patch.update_attrs(foo="a"),
                    random_patch.update_attrs(foo="b"),
                )

    def test_strict_makes_missing_a_value(self, random_patch):
        """Where patches are partitioned a missing value equals only a missing one."""
        with config_context(patch_kind_attrs=("foo",)):
            known = random_patch.update_attrs(foo="a")
            # Two patches which never recorded it are still the same kind.
            assert check_kind(random_patch, random_patch.new(), strict=True)
            assert not check_kind(
                random_patch, known, check_behavior="ignore", strict=True
            )
            with pytest.raises(IncompatiblePatchError, match="'foo'"):
                check_kind(random_patch, known, strict=True)

    def test_data_type_is_not_kind(self, random_patch):
        """Processing changes data_type, so it must not gate arithmetic."""
        vel = random_patch.update_attrs(data_type="velocity")
        env = vel.envelope("time")
        assert env.attrs.data_type == "envelope"
        assert check_kind(vel, env)
        assert (vel / env).attrs.data_type == "velocity"

    def test_empty_string_is_absent(self, random_patch):
        """An empty attr (a legacy reader's network="") is the same as none."""
        legacy = random_patch.update_attrs(network="", station="")
        assert get_patch_kind(legacy)["network"] is None
        assert check_kind(legacy, random_patch)
        # The two spell one missing value, so they match even strictly.
        assert check_kind(legacy, random_patch, strict=True)

    def test_array_valued_kind_attr(self, random_patch):
        """A declared field may hold an array, which compares as a whole."""

        class _Attrs(dc.PatchAttrs):
            """Attrs whose kind attr is declared as an array."""

            foo: ArrayLike = ()

        def _kinded(values):
            dumped = random_patch.attrs.model_dump(exclude_unset=True)
            return random_patch.new(attrs=_Attrs(**{**dumped, "foo": values}))

        pa1, pa2, pa3 = (_kinded(x) for x in ([1, 2], [1, 2], [1, 3]))
        with config_context(patch_kind_attrs=("foo",)):
            assert check_kind(pa1, pa2)
            assert not check_kind(pa1, pa3, check_behavior="ignore")

    def test_retired_check_behavior_raises(self, random_patch):
        """The behavior argument is validated up front."""
        with pytest.raises(ParameterError, match="check_behavior must be one of"):
            check_kind(random_patch, random_patch, check_behavior=None)


class TestCheckDims:
    """Tests for checking two patches have compatible dimensions."""

    def test_dims_which_only_intersect(self, random_patch):
        """With intersection, patches sharing some dimensions are compatible."""
        other = random_patch.rename_coords(time="money")
        assert check_dims(random_patch, other, intersection=True)
        with pytest.raises(IncompatiblePatchError, match="not compatible for merging"):
            check_dims(random_patch, other)


class TestCheckDataUnits:
    """Tests for the data-units gate shared by concatenate and stack."""

    def test_only_equal_units_agree(self, random_patch):
        """Units must be equal; no units is a unit like any other."""
        bare, metres, km = (random_patch.set_units(x) for x in (None, "m", "km"))
        assert check_data_units(bare, bare.new())
        assert check_data_units(metres, metres.set_units("meter"))
        for other in (bare, km):
            with pytest.raises(IncompatiblePatchError, match="data units differ"):
                check_data_units(metres, other)
        with pytest.warns(UserWarning, match="convert_units"):
            assert not check_data_units(metres, km, check_behavior="warn")


class TestConcatenate:
    """Tests for concatenating patches with Spool.concatenate."""

    def test_aggregated_patches_keep_their_dim_kind(self, random_spool):
        """
        Joining patches which state no values leaves the kind behind.

        An aggregation with the default dim_reduce leaves a coordinate
        holding no values but still knowing its dtype. Concatenating such
        patches must not turn missing datetimes into untyped NaN.
        """
        means = [patch.mean("time") for patch in random_spool]
        assert all(x.get_coord("time").dtype.kind == "M" for x in means)

        out = dc.spool(means).concatenate(time=None)[0]
        coord = out.get_coord("time")
        assert coord.dtype.kind == "M", "the axis is still made of times"
        assert coord.values.dtype.kind == "M"

    @pytest.mark.parametrize(("other", "expected"), [("datetime", "M"), ("float", "f")])
    def test_blank_member_takes_the_stated_kind(self, random_patch, other, expected):
        """A patch stating no times joins one that does, as its own null."""
        size = len(random_patch.get_array("time"))
        blank = random_patch.update_coords(
            time=np.full(size, "NaT", dtype="datetime64[ns]")
        )
        values = (
            random_patch.get_array("time")
            if other == "datetime"
            else np.arange(size, dtype=float)
        )
        stated = random_patch.update_coords(time=values)
        out = dc.spool([blank, stated]).concatenate(time=None)[0]
        assert out.get_coord("time").values.dtype.kind == expected

    def test_every_member_blank_with_clashing_kinds(self, random_patch):
        """
        Members which all state nothing fall back to the floating null.

        No kind is the right one when a blank datetime axis meets a blank
        floating axis, and no values are lost by degrading to NaN; handing
        numpy the two arrays as they stand only raises.
        """
        size = len(random_patch.get_array("time"))
        nat = random_patch.update_coords(
            time=np.full(size, "NaT", dtype="datetime64[ns]")
        )
        nan = random_patch.update_coords(time=np.full(size, np.nan))
        out = dc.spool([nat, nan]).concatenate(time=None)[0]
        values = out.get_coord("time").values
        assert values.dtype.kind == "f"
        assert len(values) == 2 * size
        assert np.all(pd.isnull(values))

    @pytest.mark.parametrize(("other", "expected"), [("datetime", "M"), ("float", "f")])
    def test_blank_rider_takes_the_stated_kind(self, random_patch, other, expected):
        """A coordinate riding the dimension is joined as the dimension is."""
        size = len(random_patch.get_array("time"))
        blank = random_patch.update_coords(
            rider=("time", np.full(size, "NaT", dtype="datetime64[ns]"))
        )
        values = (
            random_patch.get_array("time")
            if other == "datetime"
            else np.arange(size, dtype=float)
        )
        stated = random_patch.update_coords(rider=("time", values))
        out = dc.spool([blank, stated]).concatenate(time=None)[0]
        joined = out.get_array("rider")
        assert joined.dtype.kind == expected
        assert np.all(pd.isnull(joined[:size]))
        assert np.all(joined[size:] == values)

    def test_duplicate_patches_existing_dim(self, random_patch):
        """Ensure equal (but distinct) patches are concatenated together.

        Note: the same patch *instance* twice would collapse to one entry
        (spools have set semantics by patch identity); patch.new() mints
        a distinct instance with equal contents.
        """
        spool = dc.spool([random_patch, random_patch.new()])
        out = dc.spool(spool).concatenate(time=None)
        assert len(out) == 1
        patch = out[0]
        time_coord = patch.get_coord("time")
        old_coord = random_patch.get_coord("time")
        assert len(time_coord) == 2 * len(old_coord)
        # Also ensure the new coord is just the old one repeated twice.
        val1, val2 = patch.get_array("time"), random_patch.get_array("time")
        assert np.all(val1[: len(val2)] == val2)
        assert np.all(val1[len(val2) :] == val2)

    def test_different_lens(self, random_patch):
        """Ensure different lengths can be chunked on same dim."""
        patches = [random_patch] * 6
        out = dc.spool([x.new() for x in patches]).concatenate(time=2)
        assert len(out) == 3

    def test_new_dim(self, random_patch):
        """Ensure we create a new dimension."""
        patches = [random_patch, random_patch]
        out = dc.spool([x.new() for x in patches]).concatenate(zoolou=None)
        assert len(out) == 1
        patch = out[0]
        assert "zoolou" in patch.dims
        coord = patch.get_coord("zoolou")
        assert len(coord) == len(patches)

    def test_concat_chunk_to_new_dimension(self, random_patch):
        """Ensure the new dimension can be chunked by an int value."""
        # When new_dim = 1 it should only add a new dimension to each patch
        # and not change the original shape.
        # Distinct instances: identical instances would dedup to one.
        spool = dc.spool([random_patch] + [random_patch.new() for _ in range(5)])
        # Test for single values along new dimension
        new = spool.concatenate(new_dim=1)
        assert len(new) == len(spool)
        for patch in new:
            coord = patch.get_coord("new_dim")
            assert len(coord) == 1
        # Test for concatenating two patches together
        new = spool.concatenate(new_dim=2)
        assert len(new) == len(spool) // 2
        for patch in new:
            coord = patch.get_coord("new_dim")
            assert len(coord) == 2

    def test_patch_with_gap(self, random_patch):
        """Ensure a patch with a time gap still concats."""
        # Create a spool with patches that have a large gap
        time = random_patch.get_coord("time")
        one_hour = dc.to_timedelta64(3600)
        patch2 = random_patch.update_coords(time_min=time.max() + one_hour)
        spool = dc.spool([random_patch, patch2])
        # chunk rightfully wouldn't merge these patches, but concatenate will.
        merged = spool.concatenate(time=None)
        assert len(merged) == 1
        assert isinstance(merged[0], dc.Patch)

    def test_bad_kwargs(self, random_patch):
        """Ensure bad number of keywords raise."""
        msg = "exactly one dimension keyword"
        with pytest.raises(ParameterError, match=msg):
            dc.spool([random_patch]).concatenate()
        with pytest.raises(ParameterError, match=msg):
            dc.spool([random_patch]).concatenate(time=None, distance=None)

    def test_concat_along_non_dim(self, random_patch):
        """Ensure we can concat along non dims."""
        patches = [random_patch.mean("time") for _ in range(10)]
        out = dc.spool(patches).concatenate(time=None)
        assert len(out) == 1
        patch = out[0]
        coord = patch.get_coord("time")
        assert len(coord) == 10

    def test_concat_different_sizes(self, random_patch):
        """Ensure coordinates with different sizes (along concat axis) work."""
        p1 = random_patch.select(time=(0, 10), samples=True)
        p2 = random_patch.select(time=(15, 20), samples=True)
        out = dc.spool([p1, p2]).concatenate(time=None)
        assert len(out) == 1
        patch = out[0]
        new_time = patch.get_array("time")
        old_times = np.concatenate([p1.get_array("time"), p2.get_array("time")])
        assert np.all(new_time == old_times)

    def test_concat_normal_with_non_dim(self, spool_with_non_coords):
        """Ensure normal and non-dim patches can be concatenated together."""
        old_arrays = [x.get_array("time") for x in spool_with_non_coords]
        old_array = np.concatenate(old_arrays)
        out = spool_with_non_coords.concatenate(time=None)
        assert len(out) == 1
        patch = out[0]
        new_array = patch.get_array("time")
        # The coordinates should be the same length
        assert sum([len(x) for x in old_arrays]) == len(new_array)
        # The array values should either both be NaN or nearly equal
        both_nan = pd.isnull(old_array) & pd.isnull(new_array)
        try:
            nearly_eq = np.isclose(old_array, new_array)
        except TypeError:
            nearly_eq = old_array == new_array
        assert np.all(both_nan | nearly_eq)

    def test_planned_concatenation_rechecks_dimensions(self, random_patch):
        """A plan's identity keys may be summaries, so dimensions are rechecked."""
        other = random_patch.update_coords(distance_min=5)
        with pytest.raises(CoordMergeError, match="distance"):
            concatenate_planned([random_patch, other], "time")
        # a coordinate whose values differ is refused under every policy:
        # `conflict` polices attrs, never coordinates
        n = random_patch.shape[random_patch.get_axis("distance")]
        lat_a = random_patch.update_coords(
            latitude=("distance", np.arange(n, dtype=float))
        )
        lat_b = random_patch.update_coords(latitude=("distance", np.ones(n)))
        for conflict in ("raise", "drop", "keep_first"):
            with pytest.raises(CoordMergeError, match="latitude"):
                concatenate_planned([lat_a, lat_b], "time", conflict=conflict)
        agree = random_patch.update_coords(
            latitude=("distance", np.arange(n, dtype=float))
        )
        out = concatenate_planned([lat_a, agree], "time")
        assert "latitude" in out.coords.coord_map

    def test_private_coords_dropped(self, random_patch):
        """Ensure private coords don't interfere with concat along new dim."""
        pa1 = random_patch.update_coords(_private_1=(None, np.array([1, 2, 3])))
        pa2 = random_patch.update_coords(_private_1=(None, np.array([2, 2, 2])))
        spool = dc.spool([pa1, pa2])
        out = spool.concatenate(time_new=None)
        assert len(out) == 1
        assert out[0].shape[-1] == 2

    def test_concat_dropped_coord(self, random_spool):
        """Ensure patches after dropping a coordinate can be concatenated together
        and the concatenated patch can have a new dimension.
        """
        sp = random_spool
        pa_list = []
        for pa in sp:
            pa_dft = pa.dft("time")
            cm = pa_dft.coords
            pa_dft_dropped_time = pa_dft.update(coords=cm.update(time=None))
            pa_list.append(pa_dft_dropped_time)
        sp_dft = dc.spool(pa_list)
        sp_concat = sp_dft.concatenate(time_min=None)
        pa_concat = sp_concat[0]
        assert pa_concat.shape[-1] == len(sp)
        assert "time_min" in pa_concat.dims

    @pytest.mark.parametrize("unit", ["us", "ms"])
    def test_blank_coord_keeps_the_others_resolution(self, unit):
        """
        Joining across a patch which states no values holds resolution.

        The blank patch contributes the null that stands in for its
        missing values; if that null is of a fixed resolution it wins the
        dtype promotion and quietly rewrites the coordinate.
        """
        time = np.arange(4).astype(f"datetime64[{unit}]")
        patch = dc.Patch(
            data=np.random.default_rng(0).random((4, 3)),
            coords={"time": time, "distance": np.arange(3)},
            dims=("time", "distance"),
        )
        blank = patch.max("time")
        with suppress_warnings(UserWarning):
            out = dc.spool([blank, patch]).concatenate(time=None)[0]
        assert out.get_coord("time").dtype == time.dtype


class TestStackPatches:
    """Tests for stacking (adding) spool content."""

    def test_stack_data(self):
        """
        Try the stack method on an example spool that has repeated
        copies of the same patch with different times. Check data.
        """
        # Grab the example spool which has repeats of the same patch
        # but with different time dimensions. Stack the patches.
        spool = dc.get_example_spool()
        stack_patch = stack_patches(spool, dim_vary="time")
        # We expect the sum/stack to be same as a multiple of
        # the first patch's data.
        baseline = float(len(spool)) * spool[0].data
        assert np.allclose(baseline, stack_patch.data)

    def test_same_dim_different_shape(self, random_spool):
        """Ensure when stack dimensions have different shape an error is raised."""
        # Create a spool with two patches, each with time dim but with different
        # lengths.
        patch1, patch2 = random_spool[:2]
        patch2 = patch2.select(time=(1, 30), samples=True)
        spool = dc.spool([patch1, patch2])
        # Check that warnings/exceptions are raised.
        msg = "Patches are not compatible"
        with pytest.raises(IncompatiblePatchError, match=msg):
            stack_patches(spool, dim_vary="time", check_behavior="raise")
        # Or a warning issued.
        with pytest.warns(UserWarning, match=msg):
            stack_patches(spool, dim_vary="time", check_behavior="warn")
        # Or the incompatible patch skipped without a word -- skipped
        # being the point: a quiet policy must not stack it anyway.
        with suppress_warnings(UserWarning, action="error"):
            quiet = stack_patches(spool, dim_vary="time", check_behavior="ignore")
        assert np.allclose(quiet.data, patch1.data)

    def test_retired_check_behavior_raises(self, random_spool):
        """None used to mean "ignore"; one spelling of it survives."""
        patch1, patch2 = random_spool[0], random_spool[1]
        patch2 = patch2.select(time=(1, 30), samples=True)
        spool = dc.spool([patch1, patch2])
        with pytest.raises(ParameterError, match="check_behavior must be one of"):
            stack_patches(spool, dim_vary="time", check_behavior=None)

    def test_retired_check_behavior_raises_on_compatible_patches(self, random_patch):
        """Acceptance must not wait for data which happens to disagree."""
        with pytest.raises(ParameterError, match="check_behavior must be one of"):
            check_dims(random_patch, random_patch, check_behavior=None)

    def test_different_dimensions(self, random_spool):
        """Tests for when the spool has patches with different dimensions."""
        first = random_spool[1]
        new_patch = random_spool[0].rename_coords(time="money")
        spool = dc.spool([first, new_patch])
        msg = "not compatible for merging"
        with pytest.warns(UserWarning, match=msg):
            out = stack_patches(spool, dim_vary="time", check_behavior="warn")
        # The mismatched patch is left out rather than summed in.
        assert np.allclose(out.data, first.data)

    def test_bad_dim_vary(self, random_spool):
        """Ensure when dim_vary is not in patch an error is raised."""
        with pytest.raises(PatchCoordinateError):
            stack_patches(random_spool, dim_vary="money")

    def test_different_kind_skipped(self, random_patch):
        """A patch of another kind is not summed in."""
        other = random_patch.update_attrs(tag="other")
        msg = "not the same kind"
        with pytest.warns(UserWarning, match=msg):
            out = stack_patches([random_patch, other], check_behavior="warn")
        assert np.allclose(out.data, random_patch.data)
        with pytest.raises(IncompatiblePatchError, match=msg):
            stack_patches([random_patch, other], check_behavior="raise")

    def test_different_units_are_not_summed(self, random_patch):
        """Only patches whose units are equal are summed; no units is a unit."""
        metres = random_patch.set_units("m")
        km = random_patch.set_units("km")
        bare = random_patch.set_units(None)
        for others in ([km], [bare], [bare, km]):
            with pytest.warns(UserWarning, match="data units differ"):
                out = stack_patches([metres, *others])
            assert np.allclose(out.data, metres.data)
        out = stack_patches([metres, metres.set_units("meter")])
        assert np.allclose(out.data, 2 * metres.data)
        assert dc.get_quantity(out.attrs.data_units) == dc.get_quantity("m")

    def test_missing_kind_value_is_another_kind(self, random_patch):
        """A patch which never stated a kind attr is not summed into one which did."""
        blank = random_patch.update_attrs(tag="")
        tagged = random_patch.update_attrs(tag="a")
        with pytest.warns(UserWarning, match="not the same kind"):
            out = stack_patches([blank, tagged])
        assert np.allclose(out.data, random_patch.data)
        assert out.attrs.tag == ""

    def test_stack_coords(self):
        """
        Try the stack method on an example spool that has repeated
        copies of the same patch with different times. Check coords.
        """
        # Grab the example spool which has repeats of the same patch
        # but with different time dimensions. Stack the patches.
        spool = dc.get_example_spool()
        stack_patch = stack_patches(spool, dim_vary="time")
        # check that 'time' coordinates has same step as original patch
        time_coords = stack_patch.coords.coord_map["time"]
        orig_time_coords = spool[0].coords.coord_map["time"]
        assert time_coords.step == orig_time_coords.step
        # check that distance coordinates are the same
        dist_coords = stack_patch.coords.coord_map["distance"]
        orig_dist_coords = spool[0].coords.coord_map["distance"]
        assert dist_coords.min() == orig_dist_coords.min()
        assert dist_coords.max() == orig_dist_coords.max()
        assert dist_coords.step == orig_dist_coords.step
        assert dist_coords.units == orig_dist_coords.units

    def test_dim_vary_keeps_first_labels(self):
        """dim_vary keeps the first patch's labels rather than starting at zero."""
        spool = dc.get_example_spool()
        out = stack_patches(spool, dim_vary="time")
        assert out.get_coord("time") == spool[0].get_coord("time")


class TestGetPatchName:
    """Tests for getting the default name from patch sources."""

    def test_single_patch(self, random_patch):
        """Ensure the random patch can have a name."""
        out = get_patch_names(random_patch)
        assert isinstance(out, pd.Series)
        assert len(out) == 1

    def test_spool(self, random_spool):
        """Ensure names can be generated from a spool as well."""
        out = get_patch_names(random_spool)
        assert len(out) == len(random_spool)

    def test_absent_fields_no_warning(self, random_patch, tmp_path):
        """Naming a written patch whose fields are absent raises no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            random_patch.io.write(tmp_path / "patch.h5", "dasdae")

    def test_float32_bounds(self):
        """Single-precision bounds keep their short form; absent ones are blank."""
        df = pd.DataFrame(
            {
                "tag": ["survey"],
                "distance_min": np.array([0.1], dtype="float32"),
                "distance_max": [np.nan],
            }
        )
        out = get_patch_names(df, attrs=("tag",), coords=("distance",))
        assert out.iloc[0].endswith("survey__0.1__")

    def test_empty(self):
        """Ensure an empty thing returns a series of the right type."""
        out = get_patch_names([])
        assert isinstance(out, pd.Series)

    def test_annotations_resolve(self):
        """
        The docs renderer resolves annotations at runtime and falls back to
        raw strings for the whole signature if any name is undefined.
        """
        assert get_type_hints(get_patch_names)

    def test_name_column_exists(self, random_spool):
        """If the name or path field already exist this should be used."""
        df = random_spool.get_contents().assign(name=lambda x: np.arange(len(x)))
        # This should convert to string type and return.
        names = get_patch_names(df)
        assert np.all(names.values == np.arange(len(df)).astype(str))

    def test_path_column(self, random_directory_spool):
        """Ensure the path column works."""
        names = get_patch_names(random_directory_spool)
        df = random_directory_spool.get_contents()
        paths = df["source_path"].str.split("/")
        expected = pd.Series([x[-1].split(".")[0] for x in paths])
        assert np.all(names == expected)

    def test_path_column_leave_extension(self, random_directory_spool):
        """If extension is false the file extension should remain."""
        names = get_patch_names(random_directory_spool, strip_extension=False)
        assert "." in names.iloc[0]

    def test_mixed_path_sources_use_metadata(self, random_spool):
        """Mixed real and memory paths consistently use metadata names."""
        df = random_spool.get_contents().iloc[:2].copy()
        df["source_path"] = ["/data/real_file.h5", "memorypatch://registry/patch"]
        names = get_patch_names(df)
        assert names.iloc[0] != "real_file"
        assert names.iloc[1] != "patch"

    def test_multiple_coord_fields(self, random_spool):
        """Naming on more than one coordinate flattens the min/max fields."""
        # drop path so the coordinate-based naming branch is exercised
        df = random_spool.get_contents().drop(columns=["source_path"], errors="ignore")
        names = get_patch_names(df, coords=("time", "distance"))
        assert len(names) == len(df)
        assert names.str.len().gt(0).all()

    @pytest.mark.parametrize(
        ("flavour", "path"),
        [
            (PureWindowsPath, r"C:\data\some.file.h5"),
            (PureWindowsPath, "C:/data/some.file.h5"),
            (PureWindowsPath, "s3://bucket/data/some.file.h5"),
            (PurePosixPath, "/data/some.file.h5"),
            (PurePosixPath, "s3://bucket/data/some.file.h5"),
        ],
    )
    def test_name_from_path(self, random_patch, monkeypatch, flavour, path):
        """A patch is named for its file alone, however the system spells paths."""
        monkeypatch.setattr("dascore.utils.patch.PurePath", flavour)
        df = dc.scan_to_df(random_patch, exclude=()).assign(source_path=path)
        assert get_patch_names(df).tolist() == ["some.file"]
        assert get_patch_names(df, strip_extension=False).tolist() == ["some.file.h5"]

    @pytest.mark.parametrize(
        ("file_name", "expected"),
        [
            ("XX.AAA.00.BHE.D.2026.060", "XX.AAA.00.BHE.D.2026.060"),
            ("XX.AAA.00.BHE.D.2026.061", "XX.AAA.00.BHE.D.2026.061"),
            ("a.b.hdf5", "a.b"),
            ("a.h5", "a"),
        ],
    )
    def test_day_is_no_extension(self, random_patch, tmp_path, file_name, expected):
        """The day which ends a name of an SDS archive stays in the name."""
        random_patch.io.write(tmp_path / file_name, "dasdae")
        spool = dc.spool(tmp_path)
        assert spool.get_patch_names().tolist() == [expected]
        assert spool[0].get_patch_name() == expected

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_planned_patches_are_named_by_content(self, tmp_path, on_disk):
        """Patches which a plan makes have the names of the same ones in memory."""
        spool = dc.get_example_spool("random_das")
        if on_disk:
            for num, patch in enumerate(spool):
                patch.io.write(tmp_path / f"file_{num}.h5", "dasdae")
            spool = dc.spool(tmp_path).update(progress=None)
            # The rows of the folder keep the names of their files.
            assert spool.get_patch_names().tolist() == ["file_0", "file_1", "file_2"]
        merged = spool.chunk(time=None)
        start = merged[0].get_coord("time").min()
        cut = merged.select(time=(start + dc.to_timedelta64(4), None))
        for planned in (spool.chunk(time=4), merged, spool.concatenate(time=None), cut):
            in_memory = dc.spool([x.new(data=x.data) for x in planned])
            names = planned.get_patch_names().tolist()
            assert names == in_memory.get_patch_names().tolist()
            assert names == [x.get_patch_name() for x in planned]
            assert all(x.startswith("DAS__") for x in names)
            assert len(set(names)) == len(names)

    def test_windows_of_one_file(self, random_patch, tmp_path):
        """A window of a file is not named by it, also processed or pickled."""
        path = tmp_path / "one_file.h5"
        random_patch.io.write(path, "dasdae")
        spool = dc.spool(path)
        windows = spool.chunk(time=2)
        names = windows.get_patch_names().tolist()
        assert len(set(names)) == len(windows) == 4
        for func in (
            lambda x: x,
            lambda x: x.pass_filter(time=(None, 10)),
            lambda x: pickle.loads(pickle.dumps(x)),
        ):
            assert [func(x).get_patch_name() for x in windows] == names
        # The whole file has its name, and keeps it beside its windows.
        assert spool[0].get_patch_name() == "one_file"
        assert (spool + windows).get_patch_names().tolist() == ["one_file", *names]

    def test_files_in_another_order(self, random_patch, tmp_path):
        """Whole files keep their names when sorted and joined."""
        folder = tmp_path / "in"
        folder.mkdir()
        for num, name in enumerate("ab"):
            (random_patch * (num + 1)).io.write(folder / f"{name}.h5", "dasdae")
        joined = dc.spool(folder).update(progress=None)[::-1] + dc.spool([])
        assert [x.get_patch_name() for x in joined] == ["b", "a"]
        out = dc.examples.spool_to_directory(joined, tmp_path)
        assert {x.name for x in out.glob("*.hdf5")} == {"a.hdf5", "b.hdf5"}

    def test_naming_changes_no_window(self, random_patch, tmp_path):
        """A window of a loaded file is the one of its data, and of no path."""
        path = tmp_path / "one.h5"
        random_patch.pass_filter(time=(None, 10)).io.write(path, "dasdae")
        whole = dc.spool(path)[0]
        out = dc.spool(whole).chunk(time=None)[0]
        assert whole.summary.source_path and not out.summary.source_path
        assert out.attrs == whole.attrs and out.data is whole.data
        assert len(dc.spool([whole, out])) == 2

    def test_midnight_has_its_time(self, random_patch):
        """Midnight is spelled alike whatever stands beside it."""
        patch = random_patch.update_coords(time_min="2024-01-01")
        name = "DAS_____random__2024_01_01T00_00_00__2024_01_01T00_00_07"
        assert patch.get_patch_name() == name
        later = patch.update_coords(time_min="2024-01-01T10:00:00")
        assert dc.spool([patch, later]).get_patch_names().iloc[0] == name

    @pytest.mark.parametrize("planned", [False, True])
    def test_slash_in_tag(self, random_patch, tmp_path, planned):
        """A slash is quoted, so files can have the name and hold the patch."""
        patch = random_patch.update_attrs(tag="raw/filtered")
        spool = dc.spool(patch)
        spool = spool.chunk(time=2) if planned else spool
        assert spool.get_patch_names().str.contains("raw%2Ffiltered").all()
        dc.write(spool, tmp_path / "slash.h5", "dasdae")
        read = dc.spool(tmp_path / "slash.h5")
        assert all(x.equals(y) for x, y in zip(read, spool, strict=True))

    def test_path_without_a_file_name(self, random_patch):
        """A path which names no file, as a lone zarr store's, gives no name."""
        df = dc.scan_to_df(random_patch, exclude=()).assign(source_path=".")
        assert get_patch_names(df).tolist() == [random_patch.get_patch_name()]


class TestTextDimNames:
    """Names of patches with a dimension of text."""

    _ENDS = "2024_01_01T00_00_00__2024_01_01T00_00_02"
    # Text which a name could lose, or which a file system refuses.
    _LABELS = (
        *("a", "A", "", " ", "a.", "a_", "_a", "a__b", "a~b", "a,b", "a%2Fb", "a/b"),
        *("a\\b", 'a:*?"<>|', "a\x01", "\xe9", "e\u0301", "x" * 300, "x" * 299 + "y"),
    )

    def _patch(self, *dims, **attrs):
        """Return a patch of three seconds with a text dimension per argument."""
        coords = {f"dim_{num}": np.array(x) for num, x in enumerate(dims)}
        start, second = np.datetime64("2024-01-01", "ns"), np.timedelta64(1, "s")
        coords["time"] = start + np.arange(3) * second
        shape = tuple(len(x) for x in coords.values())
        return dc.Patch(np.zeros(shape), coords=coords, dims=tuple(coords), attrs=attrs)

    @pytest.mark.parametrize(
        ("dims", "attrs", "expected"),
        [
            ([["UU.AR.01.HHZ"]], {}, "UU.AR.01.HHZ"),
            ([["c", "a", "b"]], {}, "a~c"),
            ([["s1", "s2"], ["HHZ"]], {}, "s1~s2,HHZ"),
            ([["a"]], {"tag": "raw"}, "raw__a"),
            ([["a/b"]], {}, "a%2Fb"),
        ],
    )
    def test_name(self, dims, attrs, expected):
        """The first and last label in the order of text join the name."""
        name = self._patch(*dims, **attrs).get_patch_name()
        assert name == f"DAS__{expected}__{self._ENDS}"

    def test_names_are_distinct_file_names(self):
        """Every label, and pair of labels, has a name any file system takes."""
        groups = [[x] for x in self._LABELS]
        groups += [[x, y] for x in self._LABELS for y in self._LABELS if x < y]
        names = [self._patch(x).get_patch_name() for x in groups]
        assert len(set(names)) == len(groups)
        assert all(x.isascii() and x.isprintable() for x in names)
        assert not any(set(x) & set('<>:"/\\|?*') for x in names)

    def test_long_names_are_files(self, tmp_path):
        """Long attributes and labels give distinct names which files can have."""
        patches = [
            self._patch([label], acquisition_key="A.B..C", tag=tag)
            for label in ("L" * 100, "L" * 99 + "M", "a")
            for tag in ("r" * 100, "\xe9" * 100, "\xe9" * 99 + "e")
        ]
        names = [x.get_patch_name() for x in patches]
        assert max(len(x.encode()) for x in names) <= 200
        assert all(x.startswith("DAS__A.B..C__") for x in names)
        assert all(x.endswith(f"__{self._ENDS}") for x in names)
        dc.examples.spool_to_directory(dc.spool(patches), tmp_path / "files")
        assert len(list((tmp_path / "files").iterdir())) == len(patches)
        # An ordinary name is not cut, and one without labels never is.
        assert "!" not in names[-3]
        long = self._patch(["a"], tag="\xe9" * 100).rename_coords(dim_0="distance")
        plain = long.update_coords(distance=np.array([1.0])).get_patch_name()
        assert len(plain.encode()) > 200

    def test_without_times(self):
        """A patch with no time leaves the times of its name blank."""
        coords = {"station": ["a", "b"], "distance": np.arange(3.0)}
        patch = dc.Patch(np.ones((2, 3)), coords=coords, dims=tuple(coords))
        assert patch.get_patch_name() == "DAS__a~b____"
        assert get_patch_names(dc.spool(patch)).tolist() == ["DAS__a~b____"]

    def test_spool_and_patch_agree(self, tmp_path):
        """An index, a planned spool and the patches they load name alike."""
        second = np.timedelta64(1, "s")
        labels = [x for x in self._LABELS if x]  # a planned row holds no "" label
        for num, label in enumerate(labels):
            for part in (0, 1):
                patch = self._patch([label])
                times = patch.get_array("time") + part * 3 * second
                patch = patch.update_coords(time=times)
                patch.io.write(tmp_path / f"{num}_{part}.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        merged = spool.chunk(time=None)
        assert len(merged) == len(labels)
        loaded = dc.spool(list(merged))
        cut = merged.select(time=(None, np.datetime64("2024-01-01T00:00:04")))
        for this in (spool, merged, loaded, cut):
            names = get_patch_names(this).tolist()
            assert names == [x.get_patch_name() for x in this]
        assert len(set(names)) == len(labels)

    def test_other_patches_keep_their_names(self, random_patch):
        """A patch without a text dimension is named as before beside one with."""
        text = self._patch(["a"])
        before, _ = get_patch_names([random_patch, random_patch])
        beside, _ = get_patch_names([random_patch, text])
        assert beside == before
        coded = random_patch.update_coords(
            code=("distance", np.full(random_patch.shape[0], "HHZ"))
        )
        assert coded.get_patch_name() == random_patch.get_patch_name()


class TestUniquePatchNames:
    """Repeated patch names are suffixed so no two are equal."""

    def test_repeats(self):
        """Each repeat takes the next suffix; unique names are unchanged."""
        assert _unique_patch_names(["a", "a", "b", "a"]) == ["a", "a__1", "b", "a__2"]

    def test_suffix_taken(self):
        """A suffix another patch is already named is skipped."""
        assert _unique_patch_names(["a", "a", "a__1"]) == ["a", "a__2", "a__1"]


class TestSwapKwargsDimToAxis:
    """Tests for swap_kwargs_dim_to_axis function."""

    def test_with_multiple_dims(self, random_patch):
        """Test swap_kwargs_dim_to_axis function with multiple dimensions."""
        # Test with list of dimensions
        kwargs = {"dim": ["time", "distance"]}
        new_kwargs = swap_kwargs_dim_to_axis(random_patch, kwargs)

        expected_axes = [
            random_patch.get_axis("time"),
            random_patch.get_axis("distance"),
        ]
        assert new_kwargs["axis"] == expected_axes
        assert "dim" not in new_kwargs

    def test_no_dim(self, random_patch):
        """Test swap_kwargs_dim_to_axis function with no dim parameter."""
        # Test with no dim parameter
        kwargs = {"other": "value"}
        new_kwargs = swap_kwargs_dim_to_axis(random_patch, kwargs)

        # Should be unchanged
        assert new_kwargs == kwargs

    def test_with_none_dim(self, random_patch):
        """Test swap_kwargs_dim_to_axis function with dim=None."""
        # Test with None dim parameter
        kwargs = {"dim": None}
        new_kwargs = swap_kwargs_dim_to_axis(random_patch, kwargs)

        # Should remove dim and not add axis
        assert "dim" not in new_kwargs
        assert "axis" not in new_kwargs

    def test_single_string_dim(self, random_patch):
        """Test swap_kwargs_dim_to_axis with single string dimension."""
        kwargs = {"dim": "time", "dtype": None}
        new_kwargs = swap_kwargs_dim_to_axis(random_patch, kwargs)

        expected_axis = random_patch.get_axis("time")
        assert new_kwargs["axis"] == expected_axis
        assert "dim" not in new_kwargs
        assert new_kwargs["dtype"] is None

    def test_unknown_dim_raises(self, random_patch):
        """Bad dimension should raise ParameterError."""
        # Patch has no dimension foo.
        kwargs = {"dim": "foo"}

        with pytest.raises(ParameterError, match="Dimension 'foo' not found"):
            swap_kwargs_dim_to_axis(random_patch, kwargs)

    def test_unknown_dim_in_list_raises(self, random_patch):
        """Bad dimension in list should raise ParameterError."""
        # One valid, one invalid dimension
        kwargs = {"dim": ["time", "invalid_dim"]}

        with pytest.raises(ParameterError, match="Dimension 'invalid_dim' not found"):
            swap_kwargs_dim_to_axis(random_patch, kwargs)


class TestForcePatchMergeOverlap:
    """_force_patch_merge tolerates complete-envelope overlap (keep first)."""

    def test_complete_overlap_keeps_first(self, random_patch):
        """Identical envelopes merge to the first patch."""
        infos = self._infos(random_patch, random_patch.new())
        out = _force_patch_merge(infos, merge_kwargs={})
        assert len(out) == 1
        assert out[0]["patch"] is random_patch

    @staticmethod
    def _infos(*patches):
        """The patch dicts _force_patch_merge takes."""
        out = []
        for patch in patches:
            info = patch.coords._get_dim_summary()
            info["patch"] = patch
            info["dims"] = ",".join(patch.dims)
            out.append(info)
        return out

    def test_conflict_policy_reaches_coordinates(self, channel_conflict_pair):
        """Differing non-dimensional coords follow the conflict policy."""
        first, _ = channel_conflict_pair
        infos = self._infos(*channel_conflict_pair)
        with pytest.raises(CoordMergeError, match="channel"):
            _force_patch_merge(infos, merge_kwargs={})
        with pytest.raises(CoordMergeError, match="channel"):
            _force_patch_merge(infos, merge_kwargs={"conflict": "bogus"})
        with pytest.warns(DASCoreWarning, match="kept"):
            out = _force_patch_merge(infos, merge_kwargs={"conflict": "keep_first"})
        channel = out[0]["patch"].get_array("channel")
        assert np.array_equal(channel, first.get_array("channel"))


class TestDottedPatchNames:
    """A acquisition_key puts dots in the name it generates."""

    def test_name_round_trips_through_a_file(self, tmp_path, random_patch):
        """Writing a patch under its own name and re-reading keeps the name."""
        patch = random_patch.update_attrs(acquisition_key="DAS.R2D1..RAW")
        name = patch.get_patch_name()
        assert "DAS.R2D1..RAW" in name
        patch.io.write(tmp_path / f"{name}.h5", "dasdae")
        assert get_patch_names(dc.spool(tmp_path).update()).iloc[0] == name
