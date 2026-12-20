"""
Tests for PatchProcessor: the seam, the generated function, and kernels.
"""

from __future__ import annotations

import inspect
import pickle
import runpy
import subprocess
import sys
import warnings
from contextlib import suppress
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any, ClassVar, Self

import numpy as np
import pytest
from pydantic import ConfigDict, Field, ValidationError
from scipy import ndimage

import dascore as dc
from dascore._lazy.array import LazyArray
from dascore._lazy.chain import Node
from dascore._lazy.contract import ChunkContract, Pointwise, Unchanged
from dascore._lazy.kernels import lazy_kernel
from dascore._lazy.recipe import Recipe
from dascore.backends import ArrayAPIBackend
from dascore.config import config_context
from dascore.constants import PatchMetaType, PatchType
from dascore.core import processor as processor_module
from dascore.core.processor import (
    PatchProcessor,
    captured_operation,
    register_kernel,
)
from dascore.core.source import ArraySource
from dascore.exceptions import (
    LazyOperationError,
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchDataError,
    PatchError,
)
from dascore.proc.basic import Abs, Normalize, Real, _known_real
from dascore.proc.window import Windowed
from dascore.utils import plugins as plugins_module
from dascore.utils.array_api import (
    _as_numpy_dtype,
    _float_dtype,
    _is_single,
    _same_dtype,
    _scaled_dtype,
    backend_name,
)
from dascore.utils.docs import compose_docstring
from dascore.utils.identity import encode
from dascore.utils.patch_registry import (
    _call_name,
    patch_function_tag,
    resolve_patch_function,
)
from dascore.warnings import NumpyFallbackWarning


class _Elsewhere(ArrayAPIBackend):
    """A registered backend these tests register kernels for, and never run."""

    name = "elsewhere"
    array_type = "elsewhere_library.Array"


class SeamScale(PatchProcessor):
    """Multiply the data by a factor."""

    factor: float = 2.0

    @staticmethod
    def seam_scale(patch: PatchType, /, factor: float = 2.0) -> PatchType:
        """Scale the patch."""
        return SeamScale(factor=factor).run(patch)

    def kernel(self, data):
        """Scale every sample."""
        return data * self.factor


class SeamSum(PatchProcessor):
    """Sum along a dimension, keeping it with length one."""

    dim: str = "time"

    @staticmethod
    def seam_sum(patch: PatchType, /, dim: str = "time") -> PatchType:
        """Sum along a dimension."""
        return SeamSum(dim=dim).run(patch)

    def get_metadata(self, meta):
        """The summed dimension keeps one sample; say which axis."""
        coord = meta.get_coord(self.dim)
        out = meta.new(coords=meta.coords.update(**{self.dim: coord[:1]}))
        return out, {"axis": meta.get_axis(self.dim)}

    def kernel(self, data, *, axis):
        """Sum along it."""
        return data.sum(axis=axis, keepdims=True)


class SeamExtras(PatchProcessor):
    """Take a positional group and keyword extras."""

    flag: bool = False
    model_config = ConfigDict(extra="allow", frozen=True)

    @staticmethod
    def seam_extras(
        patch: PatchMetaType, /, *names: str, flag: bool = False, **kwargs
    ) -> PatchMetaType:
        """Take the names positionally and anything else as an extra."""
        named = {**dict.fromkeys(names, True), **kwargs}
        return SeamExtras(flag=flag, **named).run(patch)


def _seam_aliased_impl(patch, /, factor: float = 2.0):
    """Scale, under a name the class does not register."""
    return SeamAliased(factor=factor).run(patch)


class SeamAliased(SeamScale):
    """Declare a doorway whose function is named something else."""

    seam_aliased = staticmethod(_seam_aliased_impl)


class SeamHidden(PatchProcessor):
    """A processor with no patch function."""

    name = None


class SeamNeedsVelocity(PatchProcessor):
    """Declare requirements, and change the data_type."""

    required_dims = ("time",)
    required_attrs: ClassVar = {"data_type": "velocity"}
    data_type = "acceleration"

    @staticmethod
    def seam_needs_velocity(patch: PatchType, /) -> PatchType:
        """Copy the data of a velocity patch."""
        return SeamNeedsVelocity().run(patch)

    def kernel(self, data):
        """Return a copy."""
        return data + 0


class SeamKernelNamed(PatchProcessor):
    """Reached by its tag; only `register_kernel` tests touch it."""

    @staticmethod
    def seam_kernel_named(patch: PatchType, /) -> PatchType:
        """Hand the data back."""
        return SeamKernelNamed().run(patch)

    def kernel(self, data):
        """Hand the data back."""
        return data


class SeamLazyScale(SeamScale):
    """Scale, stating that each sample needs only itself."""

    name = "seam_lazy_scale"

    @staticmethod
    def seam_lazy_scale(patch: PatchType, /, factor: float = 2.0) -> PatchType:
        """Scale the patch."""
        return SeamLazyScale(factor=factor).run(patch)

    def chunk_contract(self, dtype, plan):
        """Pointwise for every dtype, a no-op for a factor of one."""
        return Unchanged() if self.factor == 1 else Pointwise()

    def kernel(self, data):
        """Scale every sample; a factor of one hands the data back."""
        return data if self.factor == 1 else data * self.factor


def _host_method(host, name, monkeypatch, run=None):
    """Write a real patch method into a host, as its class body would."""

    def method(self) -> Self:
        """Run the operation, or hand back what it was given."""
        return self if run is None else run(self)

    method.__name__ = name
    method.__qualname__ = f"{host.__name__}.{name}"
    monkeypatch.setattr(host, name, method, raising=False)
    return method


@pytest.fixture(scope="module")
def patch():
    """A patch whose every cell differs, so a wrong axis cannot pass."""
    base = dc.get_example_patch()
    values = np.arange(base.size, dtype=np.float64).reshape(base.shape)
    return base.new(data=values * values[::-1])


class TestTheSeam:
    """What `run` does for a subclass which writes only a kernel."""

    def test_it_is_callable(self, patch):
        """The processor and its generated function give the same patch."""
        out = SeamScale(3)(patch)
        assert np.allclose(out.data, patch.data * 3)
        assert out.equals(SeamScale.patch_function(patch, factor=3))

    def test_it_writes_history(self, patch):
        """The call is spelled from the validated fields."""
        out = SeamScale(3)(patch)
        assert out.attrs.history[-1] == "seam_scale(factor='3.0')"

    def test_history_by_method_name(self, patch):
        """`history = "method_name"` records the name alone."""

        class Named(SeamScale):
            """Record only the name."""

            history = "method_name"

            @staticmethod
            def named(patch: PatchType, /, factor: float = 2.0) -> PatchType:
                """Scale, recording the name alone."""
                return Named(factor=factor).run(patch)

        assert Named()(patch).attrs.history[-1] == "named"

    def test_it_advances_the_ids(self, patch):
        """Which data stays; what was done moves."""
        out = SeamScale(3)(patch)
        assert out.attrs.origin_id == patch.attrs.origin_id
        assert out.attrs.data_id != patch.attrs.data_id

    def test_the_method_and_the_class_stamp_alike(self, patch):
        """One route, so one history and one id."""
        by_method = patch.normalize("time")
        by_class = Normalize(dim="time")(patch)
        assert by_method.attrs.history == by_class.attrs.history
        assert by_method.attrs.data_id == by_class.attrs.data_id

    def test_get_metadata(self, patch):
        """A shape change comes back with the axis the kernel gets."""
        out = SeamSum("time")(patch)
        axis = patch.get_axis("time")
        assert out.shape[axis] == 1
        assert np.allclose(out.data, patch.data.sum(axis=axis, keepdims=True))

    def test_reconcile_sees_the_result(self, patch):
        """The one hook after the kernel; not reached on a no-op."""

        class Tagged(SeamScale):
            """Tag the result with its dtype."""

            name = None

            def reconcile(self, data, out, meta):
                """Record what the kernel produced."""
                return out.update_attrs(station=str(data.dtype))

        assert Tagged()(patch).attrs.station == "float64"
        assert Tagged(factor=1)(patch).attrs.station == "float64"

        class Untouched(SeamHidden):
            """A no-op which would tag the result."""

            name = None

            def reconcile(self, data, out, meta):
                """Would fail the test if reached."""
                raise AssertionError

        assert Untouched()(patch) is patch

    def test_reconcile_runs_without_a_kernel(self, patch):
        """Metadata changed, so the hook which sees both halves still runs."""

        class Tagging(PatchProcessor):
            """Rename a coordinate and tag what the data turned out to be."""

            name = None

            def get_metadata(self, meta):
                """Rename the distance coordinate, so something changed."""
                return meta.rename_coords(distance="depth"), {}

            def reconcile(self, data, out, meta):
                """Record what the data were, which only this hook sees."""
                seen = "none" if data is None else str(data.dtype)
                return out.update_attrs(station=seen)

        assert Tagging()(patch).attrs.station == str(patch.data.dtype)
        # Metadata has no data to show it, and says so rather than lying.
        assert Tagging()(patch.drop_data()).attrs.station == "none"

    def test_a_no_op_hands_back_the_patch(self, patch):
        """Nothing changed, so nothing is recorded."""
        assert dc.proc.transpose(patch, *patch.dims) is patch
        assert SeamHidden()(patch) is patch

    def test_a_patch_subclass_survives(self, patch):
        """An operation on a subclass gives back that subclass."""

        class _Sub(dc.Patch):
            """A patch which is more than a patch."""

        sub = _Sub(data=patch.data, coords=patch.coords)
        assert type(sub.abs()) is _Sub
        assert type(sub.transpose()) is _Sub
        assert type(sub.rename_coords(distance="depth")) is _Sub


class TestReviewFindings:
    """Edges the counterpart review found."""

    def test_two_classes_one_name_collide(self):
        """A second class taking a DASCore name is refused, not swapped in."""
        with pytest.raises(ParameterError, match="claim the tag"):

            class Other(PatchProcessor):
                """Claim `normalize` from another class."""

                name = "normalize"
                __module__ = "dascore.proc.basic"
                __qualname__ = "Other"

                def kernel(self, data):
                    """Stand in for the operation whose name this claims."""
                    return data

        # Refused before anything was stamped, so the method is untouched.
        assert dc.Patch.normalize.__processor__ is Normalize
        assert resolve_patch_function("normalize") is Normalize.patch_function

    @pytest.mark.parametrize("name", ["patch", "self"])
    def test_a_coordinate_named_for_the_receiver(self, name):
        """`self` is positional-only, so a coordinate may be named for it."""
        patch = dc.Patch(data=np.arange(3.0), coords={name: np.arange(3)}, dims=(name,))
        assert patch.rename_coords(**{name: "renamed"}).dims == ("renamed",)
        assert patch.select(**{name: (0, 1), "samples": True}).shape == (1,)
        assert patch.drop_data().update_coords(**{name: [3, 4, 5]}).dims == (name,)

    def test_a_narrow_subclass(self, patch):
        """A subclass whose `__init__` takes no dtype still transposes."""

        class _Sub(dc.Patch):
            def __init__(self, data=None, coords=None, dims=None, attrs=None):
                super().__init__(data=data, coords=coords, dims=dims, attrs=attrs)

        sub = _Sub(patch.data, coords=patch.coords)
        assert type(sub.transpose("time", "distance")) is _Sub
        assert type(sub.rename_coords(distance="depth")) is _Sub

    def test_a_required_field_after_a_default(self, patch):
        """A subclass may add a required field beside an inherited default."""

        class Offset(SeamScale):
            """Scale, then add."""

            name = None
            offset: float

            def kernel(self, data):
                """Scale and add."""
                return data * self.factor + self.offset

        assert np.allclose(Offset(offset=1)(patch).data, patch.data * 2 + 1)
        with pytest.raises(ValidationError):
            Offset()

    def test_a_no_op_still_sets_data_type(self, patch):
        """As a decorated function does, and without recording the call."""

        class Clear(PatchProcessor):
            """Change nothing but the data_type."""

            name = None
            data_type = ""

        tagged = patch.update_attrs(data_type="velocity")
        out = Clear()(tagged)
        assert out.attrs.data_type == ""
        assert out.attrs.history == tagged.attrs.history

    def test_func_skips_the_record(self, patch):
        """`.func` and `raw_function` run the operation without history or ids."""
        for bypass in (dc.proc.normalize.func, dc.proc.normalize.raw_function):
            out = bypass(patch, "time")
            assert out.equals(patch.normalize("time"))
            assert out.attrs.history == patch.attrs.history
            # Nothing was recorded, so nothing names the array it made.
            assert out.attrs.origin_id == patch.attrs.origin_id
            assert out.attrs.data_id not in ("", patch.attrs.data_id)

    def test_signature_carries_annotations(self):
        """The method's own annotations, which static tooling can read."""
        sig = inspect.signature(dc.proc.normalize)
        assert sig.parameters["dim"].annotation == "str"
        assert sig.return_annotation == "Self"
        assert "__signature__" not in vars(dc.proc.normalize)

    def test_bypasses_are_distinct(self):
        """Two bypasses given as arguments are two callables."""
        abs_raw, imag_raw = dc.proc.abs.raw_function, dc.proc.imag.raw_function
        assert encode(abs_raw) != encode(imag_raw)

    def test_the_old_seam_is_refused(self):
        """`derive`/`plan` became `get_metadata`; a stale override must fail."""
        with pytest.raises(ParameterError, match="get_metadata"):

            class Derived(PatchProcessor):
                """A subclass written against the seam before the rename."""

                name = None

                def derive(self, patch):
                    """What `get_metadata` now returns half of."""
                    return patch

        with pytest.raises(ParameterError, match="get_metadata"):

            class Planned(PatchProcessor):
                """The other half of the old seam."""

                name = None

                def plan(self, patch, out):
                    """What `get_metadata` now returns the other half of."""
                    return {}

    def test_a_class_without_its_method_is_refused(self):
        """A named class declares the method; it never borrows a parent's."""
        with pytest.raises(ParameterError, match="must declare"):

            class Borrower(SeamScale):
                """Registered, with no method of its own."""

    def test_the_operation_is_an_ordinary_method(self, patch):
        """Written in the class body, so it binds and takes the patch.

        Nothing is attached at import: `Patch.abs` is the function the
        class body defines, and the framework only checks it and stamps
        what the docs and the registry read.
        """
        assert isinstance(vars(dc.Patch)["abs"], FunctionType)
        assert Abs.patch_function is vars(dc.Patch)["abs"]
        assert patch.abs().equals(dc.Patch.abs(patch))

    def test_a_name_must_be_an_identifier(self):
        """A name the registry cannot tag is refused, not silently skipped."""
        with pytest.raises(ParameterError, match="identifier"):

            class Hyphen(PatchProcessor):
                """Claim a name no function can have."""

                name = "scale-op"

    def test_the_tag_is_the_registered_name(self, patch):
        """A doorway named otherwise still registers under `name`."""
        tag = patch_function_tag(SeamAliased.patch_function)
        assert tag.endswith(":seam_aliased")
        assert resolve_patch_function(tag) is SeamAliased.patch_function

    @pytest.mark.concurrency
    def test_a_module_reloaded_replaces_its_own_entry(self):
        """`%autoreload` redefines a class; that is not two claiming one."""
        # In a process of its own: a reload rebinds what every later test
        # in this one would go on using. Marked so the WebAssembly suite,
        # which has no processes to spawn, deselects it.
        script = (
            "import importlib, dascore as dc\n"
            "importlib.reload(importlib.import_module('dascore.proc.basic'))\n"
            "assert dc.get_example_patch().abs() is not None\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr

    def test_generated_functions_pickle(self, patch):
        """So a process pool can run them."""
        assert pickle.loads(pickle.dumps(dc.proc.demean)) is dc.proc.demean
        func = SeamScale.patch_function
        assert pickle.loads(pickle.dumps(func)) is func

    def test_bypasses_pickle(self):
        """The bypass is an attribute of the method, which names it."""
        raw = dc.proc.demean.raw_function
        assert pickle.loads(pickle.dumps(raw)) is raw

    def test_a_bad_call_is_a_type_error(self, patch):
        """As it was for a plain function: bound against the signature."""
        with pytest.raises(TypeError, match="dimm"):
            patch.demean(dimm="time")
        with pytest.raises(TypeError, match="dim"):
            patch.standardize()

    def test_a_field_may_not_shadow_the_base(self):
        """A field named for a base setting would corrupt it silently."""
        with pytest.raises(ParameterError, match="shadow"):

            class Shadow(PatchProcessor):
                """Name a field `history`."""

                history: str = "x"

    def test_a_factory_default_must_match_the_method(self):
        """The guard reads what the factory makes, not pydantic's marker."""

        class Factory(PatchProcessor):
            """Default a field through a factory the method spells out."""

            values: tuple = Field(default_factory=lambda: (1, 2))

            @staticmethod
            def factory(
                patch: PatchMetaType, /, values: tuple = (1, 2)
            ) -> PatchMetaType:
                """Forward the values the factory would have made."""
                return Factory(values=values).run(patch)

        try:
            assert Factory().values == (1, 2)
        finally:
            for host in (dc.Patch, dc.PatchMeta):
                if "factory" in vars(host):
                    delattr(host, "factory")

    def test_a_processor_as_a_parameter(self, patch):
        """It is its operation id, unless it holds a patch."""
        from dascore.utils.identity import encode as _encode  # noqa: PLC0415

        first, other = SeamScale(factor=2.0), SeamScale(factor=3.0)
        assert _encode(first) == {"$id": ["operation", first.operation_id]}
        assert _encode(first) != _encode(other)

        class Holder(SeamScale):
            """Hold a patch as a field."""

            name = None
            held: Any = None

        with pytest.raises(ParameterError, match="holds a patch"):
            _encode(Holder(held=patch))

    def test_equality_with_a_field_nothing_spells(self):
        """It compares and hashes, but only as itself."""

        class Odd(SeamScale):
            """Hold a value the encoder refuses."""

            name = None
            thing: Any = None

        first, second = Odd(thing=object()), Odd(thing=object())
        assert first == first and first != second
        assert len({first, second}) == 2

    def test_a_refused_operation_keeps_nested_origins(self, patch):
        """A patch held in a list still says where the data came from."""
        from dascore.utils.identity import fold_origin_ids  # noqa: PLC0415

        class Holding(SeamScale):
            """Hold patches in a list, and something nothing spells."""

            name = None
            items: Any = None
            odd: Any = None

        other = dc.get_example_patch()
        with pytest.warns(dc.warnings.DASCoreWarning, match="random data_id"):
            out = Holding(items=[other], odd=object())(patch)
        expected = fold_origin_ids([patch.attrs.origin_id, other.attrs.origin_id])
        assert out.attrs.origin_id == expected

    def test_a_class_with_no_source(self, patch):
        """Made from text, it is named by which class object it is."""
        made = type("Made", (SeamScale,), {"name": None, "__doc__": "Made up."})
        assert "#" in made().tag
        assert made()(patch).attrs.data_id == made()(patch).attrs.data_id

    def test_an_unencodable_field_gets_a_random_id(self, patch):
        """A field the encoder refuses costs a derived id, not the call."""

        class Dated(SeamScale):
            """Carry a time outside the nanosecond range."""

            name = None
            when: Any = np.datetime64("3000-01-01")

        # Not the default, which is left out of the id unread.
        late = np.datetime64("3000-01-02")
        out = Dated(when=late)(patch)
        assert np.allclose(out.data, patch.data * 2)
        # New data never keeps its input's id, and no two runs share one.
        assert out.attrs.data_id not in ("", patch.attrs.data_id)
        assert out.attrs.data_id != Dated(when=late)(patch).attrs.data_id
        assert out.attrs.origin_id == patch.attrs.origin_id

    def test_a_numpy_bool_in_a_plan(self, patch):
        """Numpy scalars are numbers too."""

        class Flag(SeamScale):
            """Plan a numpy bool."""

            name = None

            def get_metadata(self, meta):
                """Return one."""
                return meta, {"flag": np.bool_(True)}

            def kernel(self, data, *, flag):
                """Use it."""
                return data * self.factor if flag else data

        assert np.allclose(Flag()(patch).data, patch.data * 2)


class TestCheck:
    """`run` refuses what the class declares it cannot take."""

    def test_required_dims(self, patch):
        """A missing dimension is refused."""
        with pytest.raises(PatchCoordinateError):
            SeamNeedsVelocity()(patch.rename_coords(time="t"))

    def test_required_attrs(self, patch):
        """A missing attr value is refused; a present one sets data_type."""
        with pytest.raises(PatchAttributeError):
            SeamNeedsVelocity()(patch)
        out = SeamNeedsVelocity()(patch.update_attrs(data_type="velocity"))
        assert out.attrs.data_type == "acceleration"

    def test_a_backend_only_kernel_still_needs_data(self, patch):
        """`check` asks the class, not this patch's backend."""

        class Elsewhere(PatchProcessor):
            """Its only kernel is for a backend nothing here runs."""

            name = None

        @register_kernel(Elsewhere, "elsewhere")
        def _elsewhere(processor, data):
            """Never called from these tests."""
            raise AssertionError

        with pytest.raises(PatchDataError):
            Elsewhere()(patch.drop_data())

    def test_no_data(self, patch):
        """An operation which computes data cannot run on metadata alone."""
        with pytest.raises(PatchDataError):
            SeamScale()(patch.drop_data())

    def test_a_kernel_less_operation_runs_on_metadata(self, patch):
        """It never asks for data, so metadata is all it needs."""
        meta = patch.drop_data()
        out = dc.proc.rename_coords(meta, distance="depth")
        assert isinstance(out, dc.PatchMeta) and not isinstance(out, dc.Patch)
        assert out.dims == tuple("depth" if x == "distance" else x for x in patch.dims)

    def test_a_kernel_less_operation_keeps_the_data(self, patch):
        """Applied to a patch it changes the metadata, not the array."""
        out = patch.rename_coords(distance="depth")
        assert out.data is patch.data


class TestSignatureDrift:
    """The method's parameters and the class's fields are one declaration."""

    def test_a_field_the_method_cannot_take_is_refused(self):
        """A field no call can reach is drift worth refusing."""
        with pytest.raises(ParameterError, match="which the class declares"):

            class Missing(PatchProcessor):
                """Declare a field the method leaves out."""

                factor: float = 2.0

                @staticmethod
                def missing(patch: PatchMetaType, /) -> PatchMetaType:
                    """Take nothing, though the class stores a factor."""
                    return patch

    def test_a_parameter_which_is_no_field_is_allowed(self, patch):
        """A body may resolve something before the instance is built."""

        class Resolving(PatchProcessor):
            """Take a spelling of the factor which it does not store."""

            name = None
            factor: float = 2.0

            @staticmethod
            def resolving(patch, /, factor: float = 2.0, double: bool = False):
                """Double the factor before building the instance."""
                return Resolving(factor=factor * (2 if double else 1)).run(patch)

        assert Resolving.resolving(patch, 3, double=True) is not None

    def test_a_field_a_var_parameter_collects(self, patch):
        """`*args` and `**kwargs` gather rather than default, so no default
        of theirs is compared against the field's.
        """

        class Collected(PatchProcessor):
            """Hold the positional group in a field of its own."""

            names: tuple[str, ...] = ()

            @staticmethod
            def collected(patch: PatchMetaType, /, *names: str) -> PatchMetaType:
                """Take the names positionally."""
                return Collected(names=names).run(patch)

        assert Collected.collected(patch, "a", "b") is patch

    def test_a_method_naming_a_class_is_refused(self, monkeypatch):
        """`run` gives back the kind it was given, which only `Self` says."""
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        def seam_flattening(self) -> dc.Patch:
            """Name a class, which a subclass would come back as."""
            return self

        monkeypatch.setattr(dc.Patch, "seam_flattening", seam_flattening, raising=False)

        class SeamFlattening(PatchProcessor):
            """One of DASCore's own, whose method names a class."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamFlattening"

            def kernel(self, data):
                """Compute something, so the method belongs to Patch."""
                return data

        monkeypatch.setattr(processor_module, "_HOSTS", [dc.Patch, dc.PatchMeta])
        with pytest.raises(ParameterError, match="only `-> Self` says"):
            processor_module._check_patch_listing(SeamFlattening)

    def test_extras_a_method_cannot_take_are_refused(self):
        """A class which allows extras needs somewhere to spell them."""
        with pytest.raises(ParameterError, match="takes no `\\*\\*kwargs`"):

            class Extraneous(PatchProcessor):
                """Allow extras the method gives no way to pass."""

                model_config = ConfigDict(extra="allow", frozen=True)

                @staticmethod
                def extraneous(patch, /):
                    """Take nothing, though the class takes anything."""
                    return patch

    def test_a_field_the_class_refuses_by_position_is_refused(self):
        """`_positional_fields` is part of the same one declaration."""
        with pytest.raises(ParameterError, match="`_positional_fields`"):

            class Placed(PatchProcessor):
                """Refuse the factor by position, and take it that way."""

                factor: float = 2.0
                _positional_fields = ()

                @staticmethod
                def placed(patch, /, factor: float = 2.0):
                    """Take positionally what the class takes by name only."""
                    return Placed(factor=factor).run(patch)

    def test_a_field_the_body_drops_is_refused(self):
        """A parameter which never reaches the class is silently ignored."""
        with pytest.raises(ParameterError, match="does not pass them to"):

            class Dropping(PatchProcessor):
                """Take the factor and forget to forward it."""

                factor: float = 2.0

                @staticmethod
                def dropping(patch, /, factor: float = 2.0):
                    """Build the class without the value it was given."""
                    return Dropping().run(patch)

    def test_a_body_with_no_source_is_taken_on_trust(self, patch):
        """A function built at runtime has nothing to read."""
        namespace = {"PatchProcessor": PatchProcessor, "__name__": "seamless"}
        exec(
            "class Sourceless(PatchProcessor):\n"
            "    'Built where no source can be read.'\n"
            "    factor: float = 2.0\n"
            "    @staticmethod\n"
            "    def sourceless(patch, /, factor=2.0):\n"
            "        'Forward nothing, unreadably.'\n"
            "        return patch\n",
            namespace,
        )
        assert namespace["Sourceless"].patch_function is not None

    def test_a_differing_default_is_refused(self):
        """Unset must mean the same on both sides."""
        with pytest.raises(ParameterError, match="must agree on what unset"):

            class Disagreeing(PatchProcessor):
                """Default the same name two ways."""

                factor: float = 2.0

                @staticmethod
                def disagreeing(
                    patch: PatchMetaType, /, factor: float = 3.0
                ) -> PatchMetaType:
                    """Default the factor to something else."""
                    return Disagreeing(factor=factor).run(patch)


class TestPlan:
    """A plan holds numbers, indices, plans, or non-object arrays only."""

    @pytest.mark.parametrize(
        "value",
        [
            "time",
            {1: 2},
            {"a": "time"},
            np.array([None]),
            np.zeros(1, dtype=[("a", [("b", object)])]),
            object(),
        ],
        ids=[
            "string",
            "int_keyed_dict",
            "dict_of_string",
            "object_array",
            "nested_object_field",
            "object",
        ],
    )
    def test_refused(self, patch, value):
        """Anything else is refused before the kernel runs."""

        class Bad(SeamScale):
            """Plan something a kernel may not take."""

            name = None

            def get_metadata(self, meta):
                """Return the value under test."""
                return meta, {"value": value}

        with pytest.raises(ParameterError, match="plan may hold only"):
            Bad()(patch)

    def test_a_patch_or_coords_are_refused(self, patch):
        """The kernel never sees a patch or a coord manager."""
        for value in (patch, patch.coords):

            class Bad(SeamScale):
                """Plan a patch."""

                name = None

                def get_metadata(self, meta, value=value):
                    """Return the value under test."""
                    return meta, {"value": value}

            with pytest.raises(ParameterError, match="plan may hold only"):
                Bad()(patch)

    def test_allowed(self, patch):
        """Numbers, indices, nested sequences, plans and arrays pass."""

        class Good(PatchProcessor):
            """Plan every allowed kind."""

            name = None

            def get_metadata(self, meta):
                """Return one of each."""
                return meta, {
                    "a": 1,
                    "b": 2.0,
                    "c": True,
                    "d": ((1, 2), 3.0),
                    "e": np.arange(3),
                    "f": slice(1, None, 2),
                    "g": (slice(None), Ellipsis, [1, 2]),
                    "h": None,
                    "i": np.array(["a"]),
                    "j": {"k": 1, "m": np.arange(2)},
                }

            def kernel(self, data, **plan):
                """Ignore the plan, keep the data."""
                return data + 0

        assert Good()(patch).equals(patch)


class TestTransposeMetadata:
    """Transpose works out a new shape from metadata alone."""

    def test_metadata_without_data(self, patch):
        """Coords with another shape, and no data read."""
        processor = dc.proc.Transpose(dims=("time", "distance"))
        out, _ = processor.get_metadata(patch.drop_data())
        assert out.dims == ("time", "distance")
        assert out.shape == patch.shape[::-1]

    def test_the_kernel_permutes(self, patch):
        """The data follow the coords."""
        out = patch.transpose("time", "distance")
        assert np.array_equal(out.data, np.asarray(patch.data).T)


class TestOperationId:
    """The identity of an operation is its validated fields."""

    def test_validated_fields(self):
        """An int and the float it validates to are one operation."""
        assert SeamScale(4).operation_id == SeamScale(4.0).operation_id
        assert SeamScale(4).operation_id == SeamScale(factor=4).operation_id
        assert SeamScale(4).operation_id != SeamScale(5).operation_id

    def test_equal_by_operation(self):
        """Positional and keyword spellings are one processor."""
        assert Normalize("x") == Normalize(dim="x")
        assert hash(Normalize("x")) == hash(Normalize(dim="x"))
        assert hash(Normalize("x")) != hash(Normalize("y"))
        assert Normalize("x") != Normalize("y")
        # A default spelled out is the same operation.
        assert Normalize("x") == Normalize("x", norm="l2")
        assert Normalize("x") != "normalize"

    def test_held_patches_are_compared(self, patch):
        """Holding other patches, processors differ; one without an id is itself."""
        first = dc.proc.Correlate(other=patch)
        assert first == dc.proc.Correlate(other=patch)
        assert hash(first) == hash(dc.proc.Correlate(other=patch))
        assert first != dc.proc.Correlate(other=patch * 2)
        assert hash(first) != hash(dc.proc.Correlate(other=patch * 2))
        with config_context(patch_provenance="disabled"):
            unnamed = dc.proc.Correlate(other=patch.abs())
        assert unnamed == unnamed
        assert unnamed != dc.proc.Correlate(other=unnamed.other)

    def test_another_class_is_another_operation(self):
        """Even one with the same fields."""

        class Other(SeamScale):
            """A subclass."""

            name = None

        assert Other() != SeamScale()
        assert Other().operation_id != SeamScale().operation_id

    def test_a_script_tag_is_not_its_name(self, monkeypatch):
        """One whose method a script defines is named by its source instead."""

        def clean(patch):
            """Stand in for a method a script defined."""
            return patch

        clean.__module__ = "__main__"
        clean.__qualname__ = "clean"

        class Scripted(SeamScale):
            """A processor whose method lives in `__main__`."""

            name = None

        monkeypatch.setattr(Scripted, "patch_function", clean)
        assert patch_function_tag(clean) == "__main__:clean"
        assert "@" in Scripted().tag
        # Called through its method, it is the same operation.
        monkeypatch.setattr(clean, "__processor__", Scripted, raising=False)
        assert _call_name(clean) == Scripted().tag

    def test_the_version_counts(self, monkeypatch):
        """A bump makes a new operation."""
        before = SeamScale().operation_id
        monkeypatch.setattr(SeamScale, "__version__", "2.0")
        assert SeamScale().operation_id != before


class TestGeneratedFunction:
    """What subclassing generates."""

    def test_signature_and_defaults(self):
        """The fields in declaration order, with their defaults."""
        sig = inspect.signature(dc.proc.normalize)
        assert list(sig.parameters) == ["self", "dim", "norm", "window", "samples"]
        assert sig.parameters["norm"].default == "l2"
        assert sig.parameters["dim"].default is inspect.Parameter.empty

    def test_star_args_and_extras(self, patch):
        """A real `*args` and `**kwargs`, which the method itself declares."""
        sig = inspect.signature(SeamExtras.patch_function)
        kinds = [x.kind for x in sig.parameters.values()]
        assert kinds[1] == inspect.Parameter.VAR_POSITIONAL
        assert kinds[-1] == inspect.Parameter.VAR_KEYWORD

    def test_a_positional_group_and_a_keyword_of_its_name(self, patch):
        """Python never fills `*args` by keyword, so the real signature parts
        what a synthesized one merged.
        """
        seen = []

        class Grouped(SeamExtras):
            """Record what each spelling was built with."""

            name = None

            def get_metadata(self, meta):
                """Record the extras this call was built with."""
                seen.append(dict(self.model_extra or {}))
                return meta, {}

            @staticmethod
            def grouped(
                patch: PatchMetaType, /, *names: str, **kwargs
            ) -> PatchMetaType:
                """Take the names positionally and anything else as an extra."""
                return Grouped(**{**dict.fromkeys(names, True), **kwargs}).run(patch)

        Grouped.grouped(patch, "a", "b")
        assert seen[-1] == {"a": True, "b": True}
        # A caller naming a coordinate after the group reaches the extras,
        # which no field can intercept.
        Grouped.grouped(patch, names=[1, 2])
        assert seen[-1] == {"names": [1, 2]}

    def test_a_field_given_twice_is_a_type_error(self):
        """Positionally and by name is the same mistake a function makes."""
        with pytest.raises(TypeError, match="repeated argument"):
            SeamScale(3, factor=4)

    def test_too_many_positional_arguments(self):
        """More values than there are fields to take them."""
        with pytest.raises(TypeError, match="positional argument"):
            SeamScale(3, 4)

    def test_positional_fields(self):
        """Fields outside `_positional_fields` can only be given by name."""

        class Named(SeamScale):
            """Take the factor by name only."""

            name = None
            _positional_fields = ()

        with pytest.raises(TypeError):
            Named(3)
        assert Named(factor=3).factor == 3

    def test_names_and_docs(self):
        """Named for the operation, documented by the class."""
        func = Normalize.patch_function
        assert func.__name__ == "normalize"
        # Where the method is written, which is the class it is a method of.
        assert func.__module__ == "dascore.core.patch"
        assert func.__doc__ == Normalize.__doc__
        assert "{sample_explanation}" not in func.__doc__
        assert func.__processor__ is Normalize
        assert dc.proc.normalize is func is dc.Patch.normalize

    def test_a_late_class_composes_its_docstring(self):
        """A class made after `Patch` exists has its method stamped first.

        `compose_docstring` substitutes the class's placeholders, but by
        then the method already holds the copy made at class creation, so
        the copy is made again. In-tree classes are all created while
        `Patch` is still being built, which is why nothing in DASCore's own
        import reaches this; a plugin's class does.
        """

        @compose_docstring(note="substituted")
        class SeamDocumented(PatchProcessor):
            """Hand the patch back.

            {note}
            """

            @staticmethod
            def seam_documented(patch, /):
                """Hand the patch back."""
                return patch

        assert SeamDocumented.patch_function.__doc__ == SeamDocumented.__doc__
        assert "{note}" not in SeamDocumented.patch_function.__doc__

    def test_registered_by_tag(self):
        """DASCore's own are bare; a test module's are namespaced."""
        assert resolve_patch_function("normalize") is Normalize.patch_function
        tag = patch_function_tag(SeamScale.patch_function)
        assert tag.endswith(":seam_scale")
        assert resolve_patch_function(tag) is SeamScale.patch_function

    def test_unnamed_is_not_registered(self):
        """`name = None` gets no function and no tag."""
        assert SeamHidden.patch_function is None
        tag = patch_function_tag(SeamScale.patch_function).replace("scale", "hidden")
        with pytest.raises(ParameterError):
            resolve_patch_function(tag)

    def test_snake_case_name(self):
        """The default name is the class name in snake case."""
        assert dc.proc.RenameCoords.name == "rename_coords"


class TestKernelFor:
    """Which kernel runs, and for which backend."""

    def test_a_registered_kernel_wins_for_its_backend(self, patch):
        """And `run` uses it."""

        class Doubling(PatchProcessor):
            """A processor whose generic kernel does nothing."""

            name = None

            def kernel(self, data):
                """Hand the data back unchanged."""
                return data

        @register_kernel(Doubling, "numpy")
        def _double(processor, data):
            """Double it, so the two can be told apart."""
            return data * 2

        assert Doubling.kernel_for("numpy") is _double
        assert np.array_equal(Doubling()(patch).data, np.asarray(patch.data) * 2)

    def test_another_backend_falls_back_to_the_generic(self):
        """A kernel written to the standard runs wherever it is asked to."""

        class Local(SeamScale):
            """A class to register against, so nothing leaks."""

            name = None

        @register_kernel(Local, "elsewhere")
        def _never(processor, data):
            """Registered for a backend nothing here uses."""
            raise AssertionError

        assert Local.kernel_for("numpy") is SeamScale.__dict__["kernel"]

    def test_registering_on_a_child_leaves_the_parent(self):
        """A child's kernel is the child's alone."""

        class Parent(SeamScale):
            """The parent."""

            name = None

        class Child(Parent):
            """The child."""

            name = None

        @register_kernel(Child, "elsewhere")
        def _child(processor, data):
            """The child's kernel for another backend."""
            return data

        assert Child.kernel_for("elsewhere") is _child
        assert Parent.kernel_for("elsewhere") is SeamScale.__dict__["kernel"]

    def test_a_subclass_kernel_beats_a_parents_backend_kernel(self):
        """A parent's backend kernel must not answer for a subclass."""

        class Parent(PatchProcessor):
            """The class the kernel is registered against."""

            name = None

        @register_kernel(Parent, "numpy")
        def _parent_kernel(processor, data):
            """What the parent does on numpy."""
            return data

        class Child(Parent):
            """A subclass which computes something else entirely."""

            name = None

            def kernel(self, data):
                """The child's own arithmetic."""
                return data

        assert Parent.kernel_for("numpy") is _parent_kernel
        assert Child.kernel_for("numpy") is Child.__dict__["kernel"]

    def test_no_kernel_at_all_is_metadata_only(self):
        """A processor which touches no data says so by defining none."""
        assert SeamHidden.kernel_for("numpy") is None


class TestRegisterKernelForms:
    """What `register_kernel` accepts besides a class and one backend."""

    def test_a_tuple_registers_every_backend(self):
        """Each backend named gets the one kernel."""

        class Local(SeamScale):
            """A class to register against, so nothing leaks."""

            name = None

        @register_kernel(Local, ("tuple_one", "tuple_two"))
        def _both(processor, data):
            """Registered for two made-up backends."""
            return data

        assert Local.kernel_for("tuple_one") is _both
        assert Local.kernel_for("tuple_two") is _both

    def test_a_tag_names_the_class(self):
        """The registry tag resolves to the processor it belongs to."""
        tag = patch_function_tag(SeamKernelNamed.patch_function)

        @register_kernel(tag, "named_backend")
        def _named(processor, data):
            """Registered by tag."""
            return data

        assert SeamKernelNamed.kernel_for("named_backend") is _named

    @pytest.mark.parametrize("name", ["no_such_operation_here", "waterfall"])
    def test_a_name_with_no_processor_is_refused(self, name):
        """An unknown tag, or a patch function with no class, has no kernels."""
        with pytest.raises(ParameterError, match=name):
            register_kernel(name, "numpy")


class TestDeclinedKernels:
    """A kernel registered with `accepts` runs only for the processors it takes."""

    class Shift(PatchProcessor):
        """Add an offset, with a NumPy kernel alone."""

        name = None
        offset: int = 1

        def numpy_kernel(self, data):
            """Add the offset."""
            return data + self.offset

    @pytest.fixture()
    def local(self):
        """Return a subclass with a kernel for offset one, as a plugin registers."""

        class Local(self.Shift):
            """A class to register against, so nothing leaks."""

            name = None

        @register_kernel(Local, "array_api_strict", accepts=lambda x: x.offset == 1)
        def _hundred(processor, data):
            """Add 100, so it can be told apart."""
            return data + 100

        return Local

    @pytest.fixture(scope="class")
    def strict_patch(self, patch):
        """The patch on the array_api_strict backend."""
        xp = pytest.importorskip("array_api_strict")
        return patch.new(data=xp.asarray(np.asarray(patch.data)))

    def test_accepted(self, local, strict_patch):
        """A processor it accepts runs the registered kernel, silently."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = local(offset=1)(strict_patch)
        assert np.allclose(np.asarray(out.data), np.asarray(strict_patch.data) + 100)

    def test_declined(self, local, strict_patch):
        """One it declines falls back to its parent's NumPy kernel, warning."""
        with pytest.warns(NumpyFallbackWarning, match="Local"):
            out = local(offset=2)(strict_patch)
        assert np.allclose(np.asarray(out.data), np.asarray(strict_patch.data) + 2)

    def test_the_class_alone_still_has_it(self, local):
        """Asked without a processor, as whether a class computes, it counts."""
        kernel = local.kernel_for("array_api_strict")
        taken, declined = local(offset=1), local(offset=2)
        assert local.kernel_for("array_api_strict", processor=taken) is kernel
        assert local.kernel_for("array_api_strict", processor=declined) is not kernel

    def test_declined_lazy_kernel_passes_to_parent(self):
        """A subclass's declined lazy kernel leaves its parent's in force."""

        class Parent(self.Shift):
            """A class with its own lazy kernel."""

            name = None

        class Child(Parent):
            """A class whose lazy kernel takes an offset of one."""

            name = None

        parent = register_kernel(Parent, "lazy")(lambda processor, data: data)
        register_kernel(Child, "lazy", accepts=lambda x: x.offset == 1)(
            lambda processor, data: data
        )
        assert Child.kernel_for("lazy", processor=Child(offset=2)) is parent

    def test_registering_again_without_accepts_takes_all(self, local, strict_patch):
        """No `accepts` takes every processor, replacing an earlier one."""
        register_kernel(local, "array_api_strict")(lambda processor, data: data * 0)
        assert not np.asarray(local(offset=2)(strict_patch).data).any()


@pytest.fixture()
def kernel_plugins(monkeypatch):
    """Serve the kernel entry points from a dict of loaders per backend."""
    loaders: dict[str, list] = {}

    def _entry_points(group, name):
        assert group == "dascore.kernels"
        found = loaders.get(name, [])
        return [SimpleNamespace(value="fake.module", load=x) for x in found]

    plugins_module.load_backend_plugins.cache_clear()
    monkeypatch.setattr(plugins_module, "entry_points", _entry_points)
    yield loaders
    plugins_module.load_backend_plugins.cache_clear()


class TestKernelPlugins:
    """A backend package's kernels load the first time its data appear."""

    @pytest.fixture()
    def local(self):
        """Return a class to register against, so nothing leaks."""

        class Local(SeamScale):
            """A class to register against."""

            name = None

        return Local

    def test_a_plugin_supplies_the_kernel(self, kernel_plugins, local):
        """Loading the entry point is what registers the kernel."""

        def _kernel(processor, data):
            """The plugin's kernel."""
            return data

        kernel_plugins["plug_backend"] = [
            lambda: register_kernel(local, "plug_backend")(_kernel)
        ]
        assert local.kernel_for("plug_backend") is _kernel

    def test_plugins_load_once(self, kernel_plugins, local):
        """Every plugin for a backend loads, and repeated lookups reload none."""
        calls = []
        kernel_plugins["once_backend"] = [
            lambda: calls.append("first"),
            lambda: calls.append("second"),
        ]
        for _ in range(3):
            local.kernel_for("once_backend")
            SeamSum.kernel_for("once_backend")
        assert calls == ["first", "second"]

    def test_a_broken_plugin_warns_once(self, kernel_plugins, local):
        """The error is reported, the generic kernel runs, nothing retries."""
        calls = []

        def _broken():
            calls.append(1)
            raise RuntimeError("plugin exploded")

        kernel_plugins["broken_backend"] = [_broken, lambda: calls.append(2)]
        generic = SeamScale.__dict__["kernel"]
        with pytest.warns(UserWarning, match="broken_backend.*plugin exploded") as w:
            assert local.kernel_for("broken_backend") is generic
        # Pointed at the caller, not at DASCore's own frames.
        assert w[0].filename == __file__
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert local.kernel_for("broken_backend") is generic
        # The plugin after the broken one still loaded.
        assert calls == [1, 2]

    def test_numpy_never_consults_entry_points(self, kernel_plugins, local):
        """The hot path asks nothing of the install."""
        kernel_plugins["numpy"] = [lambda: pytest.fail("numpy loaded a plugin")]
        local.kernel_for("numpy")
        local()(dc.get_example_patch())

    def test_a_plugin_kernel_still_refuses_metadata(self, kernel_plugins):
        """A class whose only kernel is a plugin's needs data from the first call."""

        class Local(PatchProcessor):
            """Metadata-only until a plugin gives it a kernel."""

            name = None

        kernel_plugins["meta_backend"] = [
            lambda: register_kernel(Local, "meta_backend")(lambda processor, data: data)
        ]
        patch = dc.get_example_patch()
        meta = dc.PatchMeta(patch.coords, attrs=patch.attrs, dtype=patch.dtype)
        # As the description of data on that backend says, once dropped.
        meta._kernel_key = "meta_backend"
        with pytest.raises(PatchDataError):
            Local().run(meta)


class TestWhereOperationsAreListed:
    """Both classes write their operations down; the framework checks."""

    def test_metadata_only_is_listed_on_patch_meta(self):
        """Kernel-less, so metadata carries it and `Patch` inherits it."""
        func = dc.proc.RenameCoords.patch_function
        assert vars(dc.PatchMeta)["rename_coords"] is func
        assert "rename_coords" not in vars(dc.Patch)
        assert dc.Patch.rename_coords is func

    def test_a_kernel_is_listed_on_patch(self):
        """Written down, so a reader and a type checker see the whole class."""
        assert vars(dc.Patch)["abs"] is Abs.patch_function
        assert "abs" not in vars(dc.PatchMeta)

    def test_an_unlisted_operation_is_refused(self, monkeypatch):
        """The line nobody can forget silently: import fails and says which."""
        # What the tree looks like mid-import, which is when the check runs.
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamForgotten(PatchProcessor):
            """One of DASCore's own, with a kernel and no method."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamForgotten"

            def kernel(self, data):
                """Compute something, so Patch has to define it."""
                return data

        assert processor_module._UNCHECKED == [SeamForgotten]
        with pytest.raises(ParameterError, match=r"no 'seam_forgotten' method"):
            processor_module.check_patch_listings(dc.Patch, dc.PatchMeta)

    def test_an_operation_listed_on_the_wrong_class_is_refused(self, monkeypatch):
        """Both directions: the listing says which class, and it must agree."""
        hosts = list(processor_module._HOSTS)
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamMisplaced(PatchProcessor):
            """Kernel-less, so metadata's, written into Patch instead."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamMisplaced"

        class SeamComputing(PatchProcessor):
            """Kerneled, so Patch's, written into PatchMeta instead."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamComputing"

            def kernel(self, data):
                """Compute something."""
                return data

        _host_method(dc.Patch, "seam_misplaced", monkeypatch)
        _host_method(dc.PatchMeta, "seam_computing", monkeypatch)
        monkeypatch.setattr(processor_module, "_HOSTS", hosts)
        with pytest.raises(ParameterError, match="Patch defines 'seam_misplaced'"):
            processor_module._check_patch_listing(SeamMisplaced)
        with pytest.raises(ParameterError, match="PatchMeta defines 'seam_computing'"):
            processor_module._check_patch_listing(SeamComputing)

    def test_an_out_of_tree_class_is_listed_nowhere(self):
        """A plugin reaches its operation through `dc.proc` and the registry."""
        assert SeamExtras.kernel_for("numpy") is None
        assert "seam_extras" not in vars(dc.Patch)
        assert "seam_extras" not in vars(dc.PatchMeta)
        assert SeamScale.kernel_for("numpy") is not None
        assert "seam_scale" not in vars(dc.Patch)

    def test_a_kernel_registered_before_the_hosts_exist(self, monkeypatch):
        """Mid-import there is nothing to check against; the drain settles it."""
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamEarly(PatchProcessor):
            """Created before `Patch` exists, as DASCore's own are."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamEarly"

        assert processor_module._UNCHECKED == [SeamEarly]

        @register_kernel(SeamEarly, "numpy")
        def _early(processor, data):
            """Registered while nothing is listed, so nothing is checked."""
            return data

        assert processor_module._UNCHECKED == [SeamEarly]

    def test_a_kernel_registered_later_is_refused(self, patch, monkeypatch):
        """A listing must move between class bodies, which a process cannot do."""
        hosts = list(processor_module._HOSTS)
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamLate(PatchProcessor):
            """One of DASCore's own, whose method metadata holds."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamLate"

        # What PatchMeta's class body would say, were this real.
        _host_method(dc.PatchMeta, "seam_late", monkeypatch, run=SeamLate().run)
        monkeypatch.setattr(processor_module, "_HOSTS", hosts)
        with pytest.raises(ParameterError, match="must move from"):

            @register_kernel(SeamLate, "numpy")
            def _late(processor, data):
                """Never reached; the check refuses the registration."""
                return data * 2

        # Refused before anything moved, so it still answers.
        assert patch.drop_data().seam_late() is not None
        assert SeamLate.kernel_for("numpy") is None

    def test_a_refused_registration_leaves_the_kernels_alone(self, monkeypatch):
        """A class which already had one keeps exactly the ones it had."""
        hosts = list(processor_module._HOSTS)
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamPartial(PatchProcessor):
            """One of DASCore's own, whose method metadata holds."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamPartial"

        @register_kernel(SeamPartial, "elsewhere")
        def _elsewhere_kernel(processor, data):
            """Registered while nothing is listed, so nothing is checked."""
            return data

        before = dict(SeamPartial.__dict__["_kernels"])
        _host_method(dc.PatchMeta, "seam_partial", monkeypatch)
        monkeypatch.setattr(processor_module, "_HOSTS", hosts)
        with pytest.raises(ParameterError, match="must move from"):

            @register_kernel(SeamPartial, "numpy")
            def _numpy(processor, data):
                """Never reached; the check refuses the registration."""
                return data

        assert SeamPartial.__dict__["_kernels"] == before

    def test_a_kernel_registered_later_names_descendants_too(self, monkeypatch):
        """`kernel_for` walks the MRO, so a subclass inherits that kernel."""
        hosts = list(processor_module._HOSTS)
        monkeypatch.setattr(processor_module, "_HOSTS", [])
        monkeypatch.setattr(processor_module, "_UNCHECKED", [])

        class SeamRoot(PatchProcessor):
            """Metadata's, until its kernel is registered."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamRoot"

        class SeamLeaf(SeamRoot):
            """A named subclass, metadata's when it is created."""

            __module__ = "dascore.proc.basic"
            __qualname__ = "SeamLeaf"

        class SeamAnon(SeamRoot):
            """An unnamed subclass, which has no method anywhere."""

            name = None

        for name in ("seam_root", "seam_leaf"):
            _host_method(dc.PatchMeta, name, monkeypatch)
        assert SeamAnon.patch_function is None
        monkeypatch.setattr(processor_module, "_HOSTS", hosts)
        with pytest.raises(ParameterError, match=r"seam_root.*seam_leaf"):

            @register_kernel(SeamRoot, "numpy")
            def _root(processor, data):
                """Never reached; the check names every listing which moves."""
                return data * 2


class TestConversionsKeepTheirAxes:
    """The planned axis is the dimension asked for, not another."""

    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("name", ["normalize", "standardize", "demean"])
    def test_along_each_dim(self, patch, name, dim):
        """Every cell differs, so the other axis gives other numbers."""
        other = "distance" if dim == "time" else "time"
        out = getattr(patch, name)(dim)
        assert not np.allclose(out.data, getattr(patch, name)(other).data)
        data = np.asarray(patch.data)
        axis = patch.get_axis(dim)
        mean = data.mean(axis=axis, keepdims=True)
        expected = {
            "demean": data - mean,
            "standardize": (data - mean) / data.std(axis=axis, keepdims=True),
            "normalize": data / np.sqrt((data**2).sum(axis=axis, keepdims=True)),
        }[name]
        assert np.allclose(out.data, expected)

    @pytest.mark.parametrize("name", ["normalize", "standardize"])
    def test_data_type_cleared(self, patch, name):
        """Both declare `data_type = ""`."""
        tagged = patch.update_attrs(data_type="velocity")
        assert getattr(tagged, name)("time").attrs.data_type == ""

    def test_transpose_writes_no_history(self, patch):
        """`history = None`, on the class and on its function."""
        out = patch.transpose("time", "distance")
        assert out.attrs.history == patch.attrs.history
        assert dc.proc.transpose._history is None


class TestKnownReal:
    """Detect real dtypes even on array backends without NumPy dtype.kind."""

    def test_something_which_is_not_an_array(self):
        """No dtype at all says nothing, so the operation runs."""
        assert _known_real(object()) is False

    def test_a_dtype_no_namespace_will_answer_for(self):
        """A dtype with no `kind` from nothing which can be asked is not real."""

        class _Dtype:
            """A dtype which says nothing about what it holds."""

        class _Array:
            """An array-like whose namespace cannot be found."""

            dtype = _Dtype()

        assert _known_real(_Array()) is False


class TestNumpyKernel:
    """Which kernel runs: numpy's own for numpy data, the array API otherwise."""

    class Both(PatchProcessor):
        """A processor with a numpy kernel and an array API one."""

        name = None

        def numpy_kernel(self, data):
            """Double, the numpy way."""
            return data * 2

        def kernel(self, data):
            """Triple, the array API way."""
            return data * 3

    class NumpyOnly(PatchProcessor):
        """A processor with only a numpy kernel."""

        name = None

        def numpy_kernel(self, data):
            """Check the kernel is given numpy, then double."""
            assert isinstance(data, np.ndarray)
            return data * 2

    @pytest.fixture(scope="class")
    @classmethod
    def strict_patch(cls, patch):
        """The patch on the array_api_strict backend."""
        xp = pytest.importorskip("array_api_strict")
        return patch.new(data=xp.asarray(np.asarray(patch.data)))

    def test_numpy_kernel_requires_data(self, patch):
        """A numpy-only computation is still an operation on data."""
        with pytest.raises(PatchDataError, match="holds no data"):
            self.NumpyOnly()(patch.drop_data())

    @pytest.mark.parametrize("noop", [False, True])
    def test_bypass_keeps_data_type(self, patch, noop):
        """Bypassing provenance retains the operation's result metadata."""

        class Tagged(PatchProcessor):
            """A NumPy operation with a declared result type."""

            name = None
            data_type = "tagged"

            def numpy_kernel(self, data):
                """Either return the array or double it."""
                return data if noop else data * 2

        out = Tagged()._run(patch, record=False)
        assert out.attrs.data_type == "tagged"
        assert out.attrs.history == patch.attrs.history

    def test_numpy_prefers_the_numpy_kernel(self, patch):
        """Numpy data run the numpy kernel, so numpy results stay as they were."""
        assert np.allclose(self.Both()(patch).data, patch.data * 2)

    def test_other_backends_use_the_array_api_kernel(self, strict_patch):
        """Silently, and on their own backend."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = self.Both()(strict_patch)
        assert np.allclose(np.asarray(out.data), np.asarray(strict_patch.data) * 3)

    def test_fallback_converts_tuples_and_keeps_no_ops(self, strict_patch):
        """Arrays inside a tuple come back too; the input handed back is a no-op."""

        class Pair(PatchProcessor):
            """Return the data and a mask, then rebuild from both."""

            name = None

            def numpy_kernel(self, data):
                """Return the data, where it is positive, and a count."""
                return data * 1, data > 0, 3

            def reconcile(self, result, out, meta):
                """Check both came back on the input's backend."""
                data, mask, count = result
                assert backend_name(mask) == backend_name(data)
                assert count == 3
                return out.to_patch(data)

        class Same(PatchProcessor):
            """Hand the data back unchanged."""

            name = None

            def numpy_kernel(self, data):
                """Nothing to do."""
                return data

        with pytest.warns(NumpyFallbackWarning):
            out = Pair()(strict_patch)
        assert backend_name(out.data) == backend_name(strict_patch.data)
        with pytest.warns(NumpyFallbackWarning):
            assert Same()(strict_patch) is strict_patch

    def test_a_numpy_kernel_alone_falls_back(self, strict_patch):
        """Run on numpy copies, with a warning, handing back the backend."""
        with pytest.warns(NumpyFallbackWarning, match="NumpyOnly"):
            out = self.NumpyOnly()(strict_patch)
        assert backend_name(out.data) == backend_name(strict_patch.data)
        assert np.allclose(np.asarray(out.data), np.asarray(strict_patch.data) * 2)


class TestKernelLookupOrder:
    """Which of several kernels up the MRO answers."""

    class Parent(PatchProcessor):
        """Only a numpy kernel."""

        name = None

        def numpy_kernel(self, data):
            """Double."""
            return data * 2

    class Child(Parent):
        """Its own array API kernel: it means it, on numpy too."""

        name = None

        def kernel(self, data):
            """Triple."""
            return data * 3

    class NumpyChild(PatchProcessor):
        """A parent kernel of its own, and a numpy kernel below it."""

        name = None

        def kernel(self, data):
            """Triple."""
            return data * 3

    class NumpyGrandchild(NumpyChild):
        """Its own numpy kernel: it means it, falling back if it must."""

        name = None

        def numpy_kernel(self, data):
            """Double."""
            return data * 2

    def test_a_subclass_kernel_beats_a_parents_numpy_kernel(self, patch):
        """On numpy data the subclass's own array API kernel runs."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = self.Child()(patch)
        assert np.allclose(out.data, patch.data * 3)

    def test_a_subclass_numpy_kernel_beats_a_parents_kernel(self, patch):
        """On another backend the subclass's numpy kernel runs, by fallback."""
        xp = pytest.importorskip("array_api_strict")
        strict = patch.new(data=xp.asarray(np.asarray(patch.data)))
        with pytest.warns(NumpyFallbackWarning):
            out = self.NumpyGrandchild()(strict)
        assert np.allclose(np.asarray(out.data), np.asarray(patch.data) * 2)

    def test_numpy_data_never_warn(self, patch):
        """The numpy kernel is simply run on numpy data."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = self.Parent()(patch)
        assert np.allclose(out.data, patch.data * 2)


class TestBatchOneParameters:
    """Parameters of converted operations which change the answer."""

    def test_detrend_type(self, patch):
        """A constant detrend removes the mean; a linear one does more."""
        data = np.asarray(patch.data)
        constant = patch.detrend("time", type="constant").data
        assert np.allclose(constant, data - data.mean(axis=1, keepdims=True))
        assert not np.allclose(patch.detrend("time").data, constant)

    def test_sobel_mode(self, patch):
        """The edge mode reaches scipy."""
        axis = patch.get_axis("time")
        out = patch.sobel_filter("time", mode="constant", cval=1.0).data
        expected = ndimage.sobel(patch.data, axis=axis, mode="constant", cval=1.0)
        assert np.allclose(out, expected)

    @pytest.mark.wasm_skip
    def test_kurtosis_along_either_axis(self, patch):
        """The answer does not depend on where the dimension sits."""
        out = patch.kurtosis(time=16, samples=True)
        flipped = patch.transpose("time", "distance").kurtosis(time=16, samples=True)
        assert np.allclose(out.data, flipped.transpose(*patch.dims).data)

    def test_star_args_are_not_given_by_name(self, patch):
        """`transpose(dims=...)` is refused, as a function's `*dims` would be."""
        with pytest.raises(TypeError):
            patch.transpose(dims=("time", "distance"))

    def test_a_slice_of_strings_is_refused(self, patch):
        """A plan's slice must hold what a slice of an array can."""

        class BadSlice(SeamScale):
            """Plan a slice by label."""

            name = None

            def get_metadata(self, meta):
                """Return it."""
                return meta, {"index": slice("a", "b")}

        with pytest.raises(ParameterError, match="plan may hold only"):
            BadSlice()(patch)


class TestReconcileWithData:
    """`reconcile` may return the result itself, for value-dependent output."""

    class DropFirstNegativeRows(PatchProcessor):
        """Keep the distance rows whose first sample is not negative."""

        name = None

        def kernel(self, data):
            """Return the kept rows and which they were."""
            keep = np.asarray(data)[:, 0] >= 0
            return data[keep], keep

        def reconcile(self, result, out, meta):
            """Build the result from the rows the kernel kept."""
            data, keep = result
            distance = out.get_coord("distance")
            coords = out.coords.update(distance=distance.values[keep])
            return out.new(coords=coords).to_patch(data)

    def test_the_patch_returned_is_the_result(self, patch):
        """Its coords follow the data, and history and ids are recorded."""
        signs = np.where(np.arange(patch.shape[0]) % 2, -1.0, 1.0)[:, None]
        source = patch.new(data=(np.asarray(patch.data) + 1) * signs)
        out = self.DropFirstNegativeRows()(source)
        kept = source.get_array("distance")[::2]
        assert out.shape == (len(kept), patch.shape[1])
        assert np.array_equal(out.get_array("distance"), kept)
        assert out.attrs.data_id != source.attrs.data_id


class TestWindowAndPassFilters:
    """The pass, notch and window filters run as processors."""

    @pytest.mark.parametrize("cls", ["WienerFilter", "HampelFilter"])
    def test_keyword_only(self, cls):
        """The options of these two are refused positionally."""
        with pytest.raises(TypeError):
            getattr(dc.proc, cls)(True, time=3)


class TestAggregations:
    """The aggregations run as processors."""

    @pytest.mark.parametrize("name", ["mean", "idxmax"])
    def test_metadata_is_reduced_without_data(self, random_patch, name):
        """The reduced shape and units are known before the data are read."""
        cls = getattr(dc.Patch, name).__processor__
        meta, _ = cls(dim="distance").get_metadata(random_patch.drop_data())
        expected = getattr(random_patch, name)("distance")
        assert meta.shape == expected.shape
        assert meta.attrs.data_units == expected.attrs.data_units

    def test_package_does_not_shadow_builtins(self):
        """A star import of `dascore.proc` leaves `sum` and the like alone."""
        assert not {"min", "max", "sum", "any", "all"} & set(vars(dc.proc))
        assert dc.proc.agg.sum is dc.Patch.sum

    def test_aggregate_submodule_survives(self):
        """`dascore.proc.aggregate` stays the module, not the function."""
        assert isinstance(dc.proc.aggregate, ModuleType)
        assert dc.proc.agg.aggregate is dc.Patch.aggregate


@pytest.fixture()
def lazy_patch():
    """A patch whose data are a recipe of a constant, not read yet."""
    recipe = Recipe.from_source(ArraySource.full((4, 3), -2.0))
    coords = {"distance": np.arange(4), "time": np.arange(3)}
    return dc.Patch(data=recipe, coords=coords, dims=("distance", "time"))


@pytest.fixture()
def unwritten(tmp_path):
    """A lazy patch like `lazy_patch` of a file never written: reading it raises."""
    path = tmp_path / "never_written.h5"
    source = ArraySource(path=str(path), format="DASDAE", version="1")
    recipe = Recipe.from_source(source.describe((4, 3), np.float64))
    coords = {"distance": np.arange(4), "time": np.arange(3)}
    return dc.Patch(data=recipe, coords=coords, dims=("distance", "time"))


class TestLazyKernelFor:
    """Which kernel the lazy backend runs; it never falls back."""

    def test_a_kernel_is_answered_by_the_lazy_kernel(self):
        """The array api kernel is never reached."""
        assert SeamScale.kernel_for("lazy") is lazy_kernel
        assert Abs.kernel_for("lazy") is lazy_kernel

    def test_a_numpy_kernel_is_answered_by_the_lazy_kernel(self):
        """Neither is the numpy fallback."""

        class NumpyOnly(PatchProcessor):
            """A processor with only a numpy kernel."""

            name = None

            def numpy_kernel(self, data):
                """Hand the data back."""
                return data

        assert NumpyOnly.kernel_for("lazy") is lazy_kernel

    def test_no_kernel_is_metadata_only(self):
        """A processor with no kernel has none for the lazy backend either."""
        assert SeamHidden.kernel_for("lazy") is None
        assert not processor_module._has_kernel(SeamHidden)

    def test_own_registered_kernel_wins(self):
        """A class's own lazy kernel answers for it."""

        class Local(SeamScale):
            """A class to register against."""

            name = None

        @register_kernel(Local, "lazy")
        def _own(processor, data):
            """The class's own lazy kernel."""
            return data

        assert Local.kernel_for("lazy") is _own

    def test_subclass_kernel_beats_parents_lazy_kernel(self):
        """A parent's registered lazy kernel must not answer for a subclass."""

        class Parent(SeamScale):
            """The parent."""

            name = None

        @register_kernel(Parent, "lazy")
        def _parent(processor, data):
            """The parent's lazy kernel."""
            return data

        class Child(Parent):
            """A subclass computing something else."""

            name = None

            def kernel(self, data):
                """The child's own arithmetic."""
                return data + 1

        assert Parent.kernel_for("lazy") is _parent
        assert Child.kernel_for("lazy") is lazy_kernel

    def test_registered_kernel_only_is_not_metadata_only(self, unwritten):
        """A class whose kernel is registered for numpy alone still computes."""

        class Triple(PatchProcessor):
            """An operation whose only kernel is registered for numpy."""

            name = None

        @register_kernel(Triple, "numpy")
        def _triple(processor, data):
            """Triple it."""
            return data * 3

        assert Triple.kernel_for("lazy") is lazy_kernel
        # No contract, so refused rather than handed back untouched.
        with pytest.raises(LazyOperationError, match="Triple cannot run"):
            Triple()(unwritten)

    def test_dask_is_unchanged(self):
        """Dask keeps the array api kernel and the numpy fallback."""
        assert SeamScale.kernel_for("dask") is SeamScale.__dict__["kernel"]


class TestLazyRefusal:
    """An operation with no chunk contract reads nothing and raises."""

    @pytest.mark.parametrize(
        "run",
        (
            lambda x: SeamScale()(x),
            lambda x: x.normalize("time"),
            lambda x: x.detrend("time"),
            lambda x: x.sobel_filter("time"),
            # A bad method is never probed, so the lazy refusal comes first.
            lambda x: x.aggregate("time", method="bogus"),
        ),
        ids=("seam", "array_api_kernel", "numpy_kernel", "filter", "aggregate"),
    )
    def test_refused(self, unwritten, run):
        """The error is the lazy one, and names a way out."""
        with pytest.raises(LazyOperationError, match=r"patch\.load\(\)"):
            run(unwritten)

    def test_names_the_operation(self, lazy_patch):
        """The message says which operation was refused."""
        with pytest.raises(LazyOperationError, match=r"^normalize cannot run"):
            lazy_patch.normalize("time")

    def test_any_contract_is_chained(self, unwritten):
        """A contract of the operation's own kind is chained like any other."""

        class Shifted(ChunkContract):
            """A contract written outside DASCore."""

        class Own(SeamScale):
            """States a contract of its own."""

            name = None

            def chunk_contract(self, dtype, plan):
                """A contract nothing in DASCore defines."""
                return Shifted()

        out = Own()(unwritten)
        assert isinstance(out.data.chain.last.contract, Shifted)

    def test_reconcile_refused_before_it_runs(self, unwritten):
        """A reconcile is given the kernel's result, so it never sees lazy data."""

        class Reading(SeamLazyScale):
            """Reads the result in its reconcile."""

            name = None

            def reconcile(self, data, out, meta):
                """Look at the values."""
                np.asarray(data)
                return out

        with pytest.raises(LazyOperationError, match="Reading cannot run"):
            Reading(factor=3)(unwritten)

    def test_reconciled_patch_refused(self, unwritten):
        """With a lazy kernel of its own, a reconcile returning a patch is refused."""

        class Reconciled(SeamLazyScale):
            """Reconciles to a patch of its own."""

            name = None

            def reconcile(self, data, out, meta):
                """A patch, not metadata."""
                return out.to_patch(np.zeros(out.shape))

        @register_kernel(Reconciled, "lazy")
        def _append(processor, data, **plan):
            """Chain the step, as the generic kernel would."""
            return data._appended(Node(processor, plan))

        with pytest.raises(LazyOperationError, match="reconcile returns a patch"):
            Reconciled()(unwritten)


class TestInheritedContract:
    """A contract holds only for the kernel it was written beside, or below."""

    @staticmethod
    def _doubled_real():
        """A subclass of Real whose own kernel doubles real data."""

        class DoubledReal(Real):
            """The real part, doubled."""

            name = None

            def kernel(self, data):
                """Double it."""
                return data * 2

        return DoubledReal

    @staticmethod
    def _running_abs():
        """A subclass of Abs whose own kernel is cumulative, not pointwise."""

        class RunningAbs(Abs):
            """Cumulative magnitude along the first axis."""

            name = None

            def kernel(self, data):
                """Sum the magnitudes along the first axis."""
                return np.cumsum(np.abs(data), axis=0)

        return RunningAbs

    @pytest.mark.parametrize("make", ("_doubled_real", "_running_abs"))
    def test_overriding_kernel_drops_parents_contract(
        self, lazy_patch, unwritten, make
    ):
        """The parent's contract describes the parent's kernel, so it is refused."""
        cls = getattr(self, make)()
        # The eager result is not the input: a lazy no-op would be wrong.
        eager = lazy_patch.load()
        assert not np.array_equal(cls()(eager).data, eager.data)
        with pytest.raises(LazyOperationError, match=cls.__name__):
            cls()(unwritten)

    def test_inherited_kernel_and_contract_kept(self, lazy_patch):
        """A subclass which changes neither keeps both."""

        class Renamed(SeamLazyScale):
            """The same operation under no name of its own."""

            name = None

        out = Renamed(factor=3)(lazy_patch)
        assert len(out.data.chain) == 1

    def test_contract_written_over_a_parents_kernel(self, lazy_patch):
        """A contract a subclass states for the kernel it inherits holds."""

        class PointwiseScale(SeamScale):
            """States what its parent's kernel does."""

            name = None

            def chunk_contract(self, dtype, plan):
                """Each sample needs only itself."""
                return Pointwise()

        out = PointwiseScale(factor=3)(lazy_patch)
        assert np.array_equal(out.load().data, np.full((4, 3), -6.0))


class TestLazyStep:
    """An operation with a contract appends a step and reads nothing."""

    def test_pointwise_appends(self, unwritten):
        """The step is settled with what the patch says it holds."""
        out = SeamLazyScale(factor=3)(unwritten)
        assert backend_name(out.data) == "lazy"
        assert out.data.recipe is unwritten.data.recipe
        node = out.data.chain.last
        assert len(out.data.chain) == 1 and not node.pending
        assert node.processor == SeamLazyScale(factor=3)
        assert node.contract == Pointwise()
        assert node.shape == out.shape
        assert node.dtype == out.dtype
        assert node.data_id == out.attrs.data_id

    def test_matches_eager(self, lazy_patch):
        """Loaded, the result and its id are the eager ones."""
        out = SeamLazyScale(factor=3)(lazy_patch)
        eager = SeamLazyScale(factor=3)(lazy_patch.load())
        loaded = out.load()
        assert np.array_equal(loaded.data, eager.data)
        assert loaded.attrs == eager.attrs
        assert loaded.attrs.data_id == eager.attrs.data_id

    def test_unchanged_is_a_no_op(self, lazy_patch, unwritten):
        """The patch itself comes back, as it does eagerly."""
        assert SeamLazyScale(factor=1)(unwritten) is unwritten
        eager = lazy_patch.load()
        assert SeamLazyScale(factor=1)(eager) is eager

    def test_unchanged_data_new_metadata(self, lazy_patch, unwritten):
        """Data handed back under new metadata keep the array, as eagerly."""

        class Relabel(PatchProcessor):
            """Changes an attr, and hands the data back."""

            name = None

            def get_metadata(self, meta):
                """A new tag."""
                return meta.new(attrs=meta.attrs.update(tag="relabelled")), {}

            def chunk_contract(self, dtype, plan):
                """Nothing to do to the data."""
                return Unchanged()

            def kernel(self, data):
                """Hand the data back."""
                return data

        unread = Relabel()(unwritten)
        assert unread.data is unwritten.data
        assert unread.attrs.tag == "relabelled"
        out = Relabel()(lazy_patch)
        assert out.data is lazy_patch.data
        eager = Relabel()(lazy_patch.load())
        assert out.attrs.data_id == eager.attrs.data_id != lazy_patch.attrs.data_id

    def test_metadata_only_keeps_the_data(self, unwritten):
        """An operation with no kernel leaves the lazy array as it was."""
        out = unwritten.update_attrs(station="here").rename_coords(time="t")
        assert out.data is unwritten.data
        assert out.attrs.station == "here"
        assert "t" in out.dims

    def test_undeclared_dtype_raises_at_load(self, lazy_patch):
        """A kernel whose result differs from its metadata is caught."""

        class Halving(SeamLazyScale):
            """Computes float32 while its metadata keeps the input's dtype."""

            name = None

            def chunk_contract(self, dtype, plan):
                """Pointwise, for the kernel written here."""
                return Pointwise()

            def kernel(self, data):
                """Scale, in single precision."""
                return (data * self.factor).astype(np.float32)

        out = Halving()(lazy_patch)
        assert out.dtype == np.float64
        with pytest.raises(PatchError, match=r"Halving computed .* float32"):
            out.load()

    def test_bypass_settles_the_final_id(self, lazy_patch):
        """The bypass gives the patch a new id after `_run`; the step takes it."""
        bypass = SeamLazyScale.patch_function.raw_function
        out = bypass(lazy_patch, factor=3)
        assert out.attrs.data_id != lazy_patch.attrs.data_id
        assert out.data.chain.last.data_id == out.attrs.data_id
        # A metadata-only bypass after it leaves the step's id alone.
        renamed = dc.proc.rename_coords.raw_function(out, time="t")
        assert renamed.data is out.data
        assert renamed.data.chain.last.data_id == out.attrs.data_id

    def test_bypass_leaves_earlier_steps(self, lazy_patch):
        """A bypass never changes the id of a step it did not add."""

        class Moved(PatchProcessor):
            """Changes an attr; its lazy kernel copies the array, chain and all."""

            name = None

            def get_metadata(self, meta):
                """A new tag."""
                return meta.new(attrs=meta.attrs.update(tag="moved")), {}

            def kernel(self, data):
                """Hand the data back."""
                return data

        @register_kernel(Moved, "lazy")
        def _copy(processor, data):
            """A new lazy array holding the same steps."""
            return LazyArray(data.recipe, data.chain)

        scaled = SeamLazyScale(factor=3)(lazy_patch)
        before = [x.data_id for x in scaled.data.chain]
        token = processor_module._RECORD.set(False)
        try:
            out = Moved()(scaled)
        finally:
            processor_module._RECORD.reset(token)
        assert out.attrs.data_id != scaled.attrs.data_id
        assert [x.data_id for x in out.data.chain] == before

    def test_ids_disabled(self, lazy_patch):
        """With ids disabled, the step's id is the patch's: empty."""
        with config_context(patch_provenance="disabled"):
            out = SeamLazyScale(factor=3)(lazy_patch)
            raw = SeamLazyScale.patch_function.raw_function(lazy_patch, factor=3)
        assert out.data.chain.last.data_id == out.attrs.data_id == ""
        assert raw.data.chain.last.data_id == raw.attrs.data_id == ""


class TestCapturedOperation:
    """A patch method's operation can be had without running it."""

    def test_returns_the_operation(self):
        """The method's arguments are resolved into its processor."""
        patch = dc.get_example_patch()
        found = captured_operation(dc.Patch.detrend, patch, "time", type="constant")
        assert found == dc.proc.Detrend(dim="time", type="constant")
        # Nothing is left behind: the next call runs.
        assert patch.abs() is not patch

    def test_a_failed_call_leaves_nothing_behind(self):
        """A method which raises still hands operations back to being run."""
        patch = dc.get_example_patch()
        with pytest.raises(TypeError):
            captured_operation(dc.Patch.detrend, patch, not_an_argument=1)
        assert patch.abs() is not patch

    @pytest.mark.parametrize(
        "method", (lambda x: x, lambda x: x.abs().real()), ids=("none", "two")
    )
    def test_refuses_what_is_not_one_operation(self, method):
        """A function which runs no operation, or several, is not one."""
        with pytest.raises(ParameterError, match="not a single patch operation"):
            captured_operation(method, dc.get_example_patch())


class Halved(PatchProcessor):
    """Halve the data, which makes floats of integers."""

    name = None

    def get_dtype(self, dtype):
        """Return the dtype of the data divided by a float."""
        return np.result_type(dtype, 1.0)

    def chunk_contract(self, dtype, plan):
        """Each sample needs only itself."""
        return Pointwise()

    def kernel(self, data):
        """Return half the data."""
        return data / 2


class TestGetDtype:
    """`get_dtype` states the result's dtype where `get_metadata` does not."""

    def test_unnamed_dtype_kept(self):
        """A dtype NumPy cannot name, as torch's bfloat16, is kept; a regression."""
        unnamed = object()
        meta = dc.get_example_patch().drop_data().new(dtype=unnamed)
        assert Halved()._resolved(meta)[0].dtype is unnamed
        # Eager runs state these too, and must not fail on such data.
        assert _float_dtype(unnamed, np.float32) is unnamed
        assert _scaled_dtype(unnamed, 2.0) is unnamed
        assert not _is_single(unnamed)

    def test_scaled_in_kernel_order(self):
        """Factors promote one at a time, as the kernel multiplies them."""
        made = (np.ones(1, "int8") * 1.0 * np.float32(2)).dtype
        assert _scaled_dtype(np.dtype("int8"), 1.0, np.float32(2)) == made

    def test_a_lazy_step_is_stated_in_it(self):
        """A lazy step is settled in the dtype its kernel computes, so it loads."""
        recipe = Recipe.from_source(ArraySource.full((4, 3), 3, np.int32))
        coords = {"distance": np.arange(4), "time": np.arange(3)}
        patch = dc.Patch(data=recipe, coords=coords, dims=("distance", "time"))
        out = Halved()(patch)
        assert out.dtype == np.float64
        assert out.load().data.dtype == np.float64

    def test_an_eager_run_never_asks(self, monkeypatch):
        """An eager result takes the dtype its kernel computes."""
        monkeypatch.setattr(Halved, "get_dtype", None)
        assert Halved()(dc.get_example_patch()).dtype == np.float64

    @pytest.mark.parametrize("backend", ("numpy", "array_api_strict"))
    def test_get_metadata_wins(self, backend, monkeypatch):
        """A dtype `get_metadata` changes stands; the engine's own interface."""
        xp = pytest.importorskip(backend)
        data = xp.ones((2, 2), dtype=xp.int32)
        meta = dc.get_example_patch(shape=(2, 2)).new(data=data).drop_data()
        # `get_dtype` is handed NumPy's dtypes, so nothing compares across libraries.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert Halved()._resolved(meta)[0].dtype == xp.float64
            stated = (meta.new(dtype=np.float32), {})
            monkeypatch.setattr(Halved, "get_metadata", lambda self, meta: stated)
            assert Halved()._resolved(meta)[0].dtype == np.float32


# The dtypes every operation is swept with; big-endian ones as files give.
_DTYPES = (
    "int32 uint8 bool float16 >f2 float32 >f4 float64 complex64 complex128".split()
)

# The operations MATRIX_CALLS does not reach, called on a longer patch.
_MORE_CALLS = (
    lambda p: p.adaptive_spectral_filter(time=32, distance=4, samples=True),
    lambda p: p.aggregate("time", method=np.nanmean),
    lambda p: p.append_dims(new=2),
    lambda p: p.update_attrs(data_units="m").convert_units("ft"),
    lambda p: p.correlate(distance=0, samples=True, normalize=True),
    lambda p: p.correlate(other=p, lag_dim="time"),
    lambda p: p.decimate(time=2),
    lambda p: p.decimate(time=2, filter_type="fir"),
    lambda p: p.detrend("time"),
    lambda p: p.detrend("time", type="constant"),
    lambda p: p.envelope("time"),
    lambda p: p.fbe(time=(10, 20), window=0.1),
    lambda p: p.hilbert("time"),
    lambda p: p.impulse_window(time=1e-6).pass_filter(time=(1, 20)),
    # Along datetimes, whose spacing is a float64 scalar.
    lambda p: p.differentiate("time", order=4),
    lambda p: p.integrate("time", definite=True),
    # Linear interpolation computes in float32 positions and int16 coordinates.
    lambda p: p.update_coords(time=np.int16(range(p.shape[1]))).interpolate(
        time=np.float32([1.5, 3])
    ),
    lambda p: p.isel(time=slice(0, 10)),
    lambda p: p.kurtosis(time=10, samples=True),
    lambda p: p.mean("distance").make_broadcastable_to((3, p.shape[1])),
    lambda p: p.normalize("time", window=5, samples=True),
    lambda p: p.notch_filter(time=60, q=30),
    lambda p: p.order(distance=[2, 1]),
    lambda p: p.update_attrs(data_units="rad", gauge_length=10).radians_to_strain(),
    lambda p: (
        p.window(time=16, samples=True).apply(np.positive, mode="stack").reassemble()
    ),
    lambda p: p.window(time=16, samples=True).detrend("time"),
    lambda p: p.window(time=16, samples=True).mean(),
    lambda p: p.resample(time=0.0071),
    lambda p: p.resample(time=0.0071, interp_kind="nearest"),
    lambda p: p.sel(distance=[1, 2]),
    lambda p: p.select(distance=0, samples=True).squeeze(),
    lambda p: p.update_attrs(data_units="m/mm").simplify_units(),
    lambda p: p.snap_coords("time", reverse=True),
    lambda p: p.sobel_filter("time"),
    lambda p: p.sort_coords("distance", reverse=True),
    lambda p: p.tau_p(np.array([1e3, 2e3])),
    lambda p: p.dispersion_phase_shift(np.arange(100, 200, 50), approx_resolution=10),
    lambda p: p.unselect(time=(0, 10), samples=True),
    lambda p: p.update_coords(
        line=("distance", np.arange(p.shape[0]) % 2),
        position=("distance", np.arange(p.shape[0]) // 2),
    ).unstack(distance=("line", "position")),
)


# What these give is not computed from the data alone, so it keeps its own
# precision: a coordinate's values or a statistic of them, or a fill value.
_NOT_FROM_DATA = {
    "Idxmax",
    "Idxmin",
    "MedianFrequency",
    "SpectralCentroid",
    "SpectralKurtosis",
    "SpectralPeakFrequency",
    "Full",
    # A follow-up: these widen with their NaN fill, an array, not a weak scalar.
    "AlignToCoord",
    "Where",
}


def _arrays(plan):
    """Yield every array a plan holds, however nested."""
    if isinstance(plan, np.ndarray):
        yield plan
    elif isinstance(plan, dict | list | tuple):
        for value in plan.values() if isinstance(plan, dict) else plan:
            yield from _arrays(value)


def _fourth_order(patch):
    """Return the fourth-order derivative along time, which needs findiff."""
    pytest.importorskip("findiff")
    return patch.differentiate("time", order=4)


def _edgeless(patch):
    """Return the edgeless strain rate along a float distance, of step 0.5."""
    distance = patch.get_array("distance") * 0.5
    velocity = patch.update_coords(distance=distance).update_attrs(data_type="velocity")
    return velocity.velocity_to_strain_rate_edgeless()


# Half-precision data a float64 spacing widens to double, as it did.
_HALF_WIDENED = (_fourth_order, lambda p: p.integrate("time", definite=True), _edgeless)


def _midpoints(patch, dim):
    """Return the points halfway between a dimension's samples."""
    values = patch.get_array(dim)
    return values[:-1] + (values[1:] - values[:-1]) / 2


# A call of each operation now keeping single precision, and a dtype it widened;
# those computing in double and casting once are left out, as they cannot differ.
_KEPT_SINGLE = {
    "differentiate": (_fourth_order, "float32"),
    "fbe": (lambda p: p.fbe(time=(10, 20), window=0.1), "float32"),
    "interpolate": (lambda p: p.interpolate(time=_midpoints(p, "time")), "float32"),
    "notch_filter": (lambda p: p.notch_filter(time=60, q=30), "float32"),
    "pass_filter": (lambda p: p.pass_filter(time=(None, 20)), "complex64"),
    "slope_filter": (lambda p: p.slope_filter(filt=[1e3, 2e3, 8e3, 2e4]), "float32"),
    "spectral_entropy": (lambda p: p.dft("time").spectral_entropy(), "float32"),
    "spectral_peak_amplitude": (
        lambda p: p.dft("time", output="AS").spectral_peak_amplitude(),
        "float32",
    ),
    "stalta": (lambda p: p.stalta(time=(2, 4), samples=True), "float32"),
    "wiener_filter": (lambda p: p.wiener_filter(time=3, samples=True), "float32"),
    "window_mean": (lambda p: p.window(time=16, samples=True).mean(), "float32"),
}


def _as_dtype(data, dtype: str):
    """Return float data in a dtype, keeping some of what they vary by."""
    if dtype == "bool":
        return data > np.median(data)
    if np.dtype(dtype).kind == "c":
        return (data + 1j * data[::-1]).astype(dtype)
    return (np.abs(data) * 100).astype(dtype)


# scripts/ is not a package, nor in the sdist, so its files are read by path.
_SCRIPTS = Path(__file__).absolute().parents[2] / "scripts"


def sweep():
    """Run every call on every dtype; return each run's dtypes and plan."""
    found = []
    run = PatchProcessor.run

    def recorded(self, patch):
        """Run the operation, noting the dtypes it stated and made, and its plan."""
        out = run(self, patch)
        # A window takes its operation by a capture, which runs nothing.
        if isinstance(out, dc.Patch) and processor_module._CAPTURE.get() is None:
            stated, plan = self._resolved(patch.drop_data())
            found.append((self, patch.dtype, stated.dtype, out.dtype, plan))
        return out

    script = _SCRIPTS / "differential_check.py"
    if not script.exists():
        pytest.skip("scripts/differential_check.py is not in this distribution")
    check = runpy.run_path(str(script))
    square = check["make_arrays"]()["float64"]
    longer = dc.get_example_patch(shape=(10, 200))
    with pytest.MonkeyPatch.context() as context, warnings.catch_warnings():
        # Observed, not steered: each run is the one the call makes.
        context.setattr(PatchProcessor, "run", recorded)
        warnings.simplefilter("ignore")
        for dtype in _DTYPES:
            matrix = check["_matrix_patch"](_as_dtype(square, dtype))
            other = longer.new(data=_as_dtype(np.asarray(longer.data), dtype))
            calls = [(matrix, x) for x in check["MATRIX_CALLS"].values()]
            for patch, call in calls + [(other, x) for x in _MORE_CALLS]:
                # Some refuse a dtype, as a Hilbert transform refuses complex.
                with suppress(Exception):
                    call(patch)
    return found


@pytest.fixture(scope="module")
def swept():
    """Each run of the sweep, which `scripts/extensions_api.py` runs too."""
    return sweep()


@pytest.mark.wasm_skip
class TestStatedDtype:
    """Every operation states the dtype it makes, whatever the data's."""

    def test_stated_is_made(self, swept):
        """The dtype the metadata states is the one the kernel computes."""
        wrong = {
            (type(op).__name__, str(given), str(stated), str(made))
            for op, given, stated, made, _ in swept
            # Windowed states no dtype of its own for data in memory, so the
            # input's stands where blending int, bool or float16 makes float64.
            if not isinstance(op, Windowed) and not _same_dtype(stated, made)
        }
        assert not wrong

    def test_every_operation_is_swept(self, swept):
        """Every patch method which computes data runs in the sweep."""
        methods = (getattr(dc.Patch, x) for x in dir(dc.Patch))
        owners = {getattr(x, "__processor__", None) for x in methods}
        computing = {x.name for x in owners - {None} if x.kernel_for("numpy")}
        assert computing <= {x.name for x, *_ in swept}

    def test_get_dtype_answers_every_dtype(self, swept):
        """A `get_dtype` which raised would drop that dtype from the sweep."""
        for op, *_ in swept:
            for dtype in _DTYPES:
                op.get_dtype(np.dtype(dtype))

    def test_single_stays_single(self, swept):
        """Floats made of single-precision data are single, real or complex."""
        double = {
            type(op).__name__
            for op, given, _, made, _ in swept
            if _is_single(given) and _as_numpy_dtype(made).kind in "fc"
            if not _is_single(made) and type(op).__name__ not in _NOT_FROM_DATA
        }
        assert not double

    def test_double_stays_double(self, swept):
        """Float64 data give doubles, from double coefficients, as they did."""
        single = {
            type(op).__name__
            for op, given, _, made, plan in swept
            if _as_numpy_dtype(given) == np.float64
            for x in (made, *(y.dtype for y in _arrays(plan)))
            if _is_single(x)
        }
        # The sweep gives interpolate its positions in float32.
        assert single == {"Interpolate"}

    @pytest.mark.parametrize("call", _HALF_WIDENED)
    def test_half_widened(self, call):
        """Widened by a float64 spacing, as before, half precision cannot overflow."""
        longer = dc.get_example_patch(shape=(10, 200))
        out = call(longer.new(data=_as_dtype(np.asarray(longer.data), "float16")))
        assert out.dtype == np.float64 and np.isfinite(out.data).all()

    @pytest.mark.parametrize(("call", "dtype"), _KEPT_SINGLE.values(), ids=_KEPT_SINGLE)
    def test_single_close_to_double(self, call, dtype):
        """Kept single, a result is the double one's, to single precision."""
        longer = dc.get_example_patch(shape=(10, 200))
        single = longer.new(data=_as_dtype(np.asarray(longer.data), dtype))
        wide = np.promote_types(dtype, np.float64)
        out, expected = (
            call(single.new(data=single.data.astype(x))) for x in (dtype, wide)
        )
        assert _is_single(out.dtype) and out.dtype.kind == expected.dtype.kind
        scale = np.nanmax(np.abs(expected.data))
        np.testing.assert_allclose(
            out.data, expected.data, rtol=1e-4, atol=1e-4 * scale
        )


@pytest.mark.wasm_skip
class TestPlanKeys:
    """The keys of each class's plan are frozen, as kernels for it take them."""

    def test_baseline(self, swept):
        """A key added, renamed or dropped needs the baseline regenerated."""
        api = runpy.run_path(str(_SCRIPTS / "extensions_api.py"))
        live = api["render_plans"](swept)
        frozen = api["PLANS"].read_text("utf-8")
        was, now = ({x.split("\t")[0] for x in y.splitlines()} for y in (frozen, live))
        gone = sorted(was - now)
        assert not gone, (
            f"{gone} no longer run in the sweep, likely from a broken call; "
            "check that before regenerating the baseline."
        )
        assert live == frozen, api["FIX"]
