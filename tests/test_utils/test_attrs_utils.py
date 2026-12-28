"""Tests for attr utilities."""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pytest
from pydantic import Field

from dascore import PatchAttrs
from dascore.exceptions import ParameterError
from dascore.utils.attrs import combine_patch_attrs


class TestMergeAttrs:
    """Tests for merging patch attrs."""

    def test_drop_a_note_of_dft(self):
        """The notes of dft are kept where all agree, unless dropped by name."""
        members = [PatchAttrs(_dft_output="PSD")] * 2
        assert combine_patch_attrs(members)["_dft_output"] == "PSD"
        out = combine_patch_attrs(members, drop_attrs="_dft_output")
        assert "_dft_output" not in dict(out)

    def test_empty(self):
        """Empty PatchAttrs should work in all cases."""
        pa1, pa2 = PatchAttrs(), PatchAttrs()
        assert isinstance(combine_patch_attrs([pa1, pa2]), PatchAttrs)
        out = combine_patch_attrs([pa1, pa2], drop_attrs="history")
        assert isinstance(out, PatchAttrs)

    def test_drop(self):
        """Ensure drop_attrs does its job."""
        pa1 = PatchAttrs(history=["a", "b"])
        pa2 = PatchAttrs()
        out = combine_patch_attrs([pa1, pa2], drop_attrs="history")
        assert isinstance(out, PatchAttrs)

    def test_invalid_conflicts_raises(self):
        """An unsupported conflicts value should raise. See #804."""
        pa1, pa2 = PatchAttrs(tag="bob"), PatchAttrs(tag="bill")
        with pytest.raises(ParameterError, match="conflict must be one of"):
            combine_patch_attrs([pa1, pa2], conflict="banana")

    def test_conflicts(self):
        """Ensure when non-dim fields aren't equal merge raises."""
        pa1 = PatchAttrs(tag="bob", another=2, same=42)
        pa2 = PatchAttrs(tag="bob", another=2, same=42)
        pa3 = PatchAttrs(another=1, same=42, different=10)
        with pytest.raises(Exception, match="hold conflicting values"):
            combine_patch_attrs([pa1, pa2, pa3])

    def test_missing_is_a_value(self):
        """An attr one member never recorded conflicts with one which did."""
        pa1 = PatchAttrs(data_type="velocity", gauge=10.0)
        pa2 = PatchAttrs(data_type="", gauge=np.nan)
        for order in ([pa1, pa2], [pa2, pa1]):
            with pytest.raises(Exception, match="hold conflicting values"):
                combine_patch_attrs(order)

    def test_missing_spellings_are_one_value(self):
        """None, NaN, and "" are the same value, so they never conflict."""
        attrs = [PatchAttrs(foo=""), PatchAttrs(foo=None), PatchAttrs(foo=np.nan)]
        assert combine_patch_attrs(attrs).get("foo") is None

    def test_all_missing_is_omitted(self):
        """An attr nobody knows is left out rather than carried as ""."""
        out = combine_patch_attrs([PatchAttrs(foo=""), PatchAttrs(foo="")])
        assert out.get("foo") is None

    def test_drop_omits_missing_beside_known(self):
        """Drop omits an attr one member left empty, like any other conflict."""
        pa1 = PatchAttrs(data_type="velocity", foo="a")
        pa2 = PatchAttrs(data_type="", foo="b")
        out = combine_patch_attrs([pa1, pa2], conflict="drop")
        # data_type is a declared field, so dropping it leaves its default.
        assert out.get("data_type") == ""
        assert out.get("foo") is None

    def test_keep_first_means_the_first_member(self):
        """keep_first keeps the first member's value, empty or not."""
        pa1 = PatchAttrs(foo="", bar=None)
        pa2 = PatchAttrs(foo="x", bar=1)
        out = combine_patch_attrs([pa1, pa2], conflict="keep_first")
        assert out.get("foo") is None
        assert out.get("bar") is None
        out = combine_patch_attrs([pa2, pa1], conflict="keep_first")
        assert out.foo == "x"
        assert out.bar == 1

    def test_history_never_compared(self):
        """Histories differing is not a conflict; the first member's carries."""
        pa1 = PatchAttrs(history=("pass_filter",))
        pa2 = PatchAttrs(history=())
        assert combine_patch_attrs([pa1, pa2]).history == ("pass_filter",)
        assert combine_patch_attrs([pa2, pa1]).history == ()

    def test_segy_text_header_never_compared(self):
        """Differing SEG-Y text headers are not a conflict; the first carries."""
        pa1 = PatchAttrs(segy_text_header="a")
        pa2 = PatchAttrs(segy_text_header="b")
        assert combine_patch_attrs([pa1, pa2]).segy_text_header == "a"

    def test_drop_conflicts(self, random_patch):
        """Ensure unequal non-coordinate attrs can be dropped."""
        attrs = PatchAttrs.from_dict(random_patch.attrs)
        pa1 = attrs.update(tag="bill", acquisition_key="UU.R2D1..RAW")
        pa2 = attrs.update(tag="bob", acquisition_key="TA.R2D1..RAW")
        out = combine_patch_attrs([pa1, pa2], conflict="drop")
        defaults = PatchAttrs()
        assert out.tag == defaults.tag
        assert out.acquisition_key == defaults.acquisition_key

    def test_drop_required_subclass_field(self, random_patch):
        """
        Dropping a conflicting field a subclass requires falls back to the
        base class rather than failing validation.
        """

        class _Attrs(PatchAttrs):
            start_channel: int
            vendor: str = "acme"
            data_type: str = "velocity"

        base = {i: v for i, v in dict(random_patch.attrs).items() if i != "data_type"}
        pa1 = _Attrs(**base, start_channel=0)
        pa2 = _Attrs(**base, start_channel=1000)
        out = combine_patch_attrs([pa1, pa2], conflict="drop")
        assert type(out) is PatchAttrs
        assert "start_channel" not in dict(out)
        assert out["vendor"] == "acme"
        # A base field's default the subclass overrides is kept too.
        assert out.data_type == "velocity"
        # A field the merge was asked to drop is not restored as a default.
        dropped = combine_patch_attrs([pa1, pa2], conflict="drop", drop_attrs="vendor")
        assert "vendor" not in dict(dropped)
        # Nor is one dropped for conflicting.
        pa3 = _Attrs(**base, start_channel=5, vendor="other")
        conflicted = combine_patch_attrs([pa1, pa3], conflict="drop")
        assert "vendor" not in dict(conflicted)
        # Agreeing required fields keep the subclass.
        agree = combine_patch_attrs([pa1, pa1], conflict="drop")
        assert isinstance(agree, _Attrs)
        assert agree.start_channel == 0

    def test_drop_required_keeps_only_what_extras_hold(self, random_patch):
        """
        A subclass field no extra attr holds, such as a tuple or a dict, is
        left out of the fallback rather than warning or failing.
        """

        class _Attrs(PatchAttrs):
            start_channel: int
            flags: tuple[int, ...] = (1, 2)
            meta: dict = Field(default_factory=lambda: {"a": 1})
            # PatchAttrs refuses a coords payload outright.
            coords: dict = Field(default_factory=lambda: {"time": 1})

        pa1 = _Attrs(**dict(random_patch.attrs), start_channel=0)
        pa2 = _Attrs(**dict(random_patch.attrs), start_channel=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = combine_patch_attrs([pa1, pa2], conflict="drop")
        assert type(out) is PatchAttrs
        assert "flags" not in dict(out) and "coords" not in dict(out)
        # Kept only where PatchAttrs holds a dict as an extra.
        assert out.get("meta", {"a": 1}) == {"a": 1}

    def test_keep_disjoint_values(self, random_patch):
        """Ensure disjoint values can be kept."""
        random_attrs = PatchAttrs.from_dict(random_patch.attrs)
        attrs1 = random_attrs.update(jazz_hands=1984)
        out = combine_patch_attrs([attrs1, random_attrs], conflict="keep_first")
        assert out.jazz_hands == 1984

    def test_patch_input(self, random_patch):
        """Patch objects should normalize through their attrs."""
        out = combine_patch_attrs([random_patch, random_patch])
        assert isinstance(out, PatchAttrs)

    def test_mapping_input(self, random_patch):
        """Plain mapping inputs should normalize through PatchAttrs."""
        out = combine_patch_attrs(
            [random_patch.attrs.model_dump(), random_patch.attrs],
            conflict="keep_first",
        )
        assert isinstance(out, PatchAttrs)

    def test_mapping_like_input(self, random_patch):
        """Non-dict mapping inputs should normalize through from_dict."""

        class MappingLike(Mapping):
            def __init__(self, data):
                self._data = data

            def __getitem__(self, key):
                return self._data[key]

            def __iter__(self):
                return iter(self._data)

            def __len__(self):
                return len(self._data)

        mapping = MappingLike(random_patch.attrs.model_dump())
        out = combine_patch_attrs([mapping, random_patch.attrs], conflict="keep_first")
        assert isinstance(out, PatchAttrs)

    def test_private_attrs_are_ignored_for_merge_conflicts(self, random_patch):
        """Private attrs should not block attr merging."""
        attrs1 = random_patch.attrs.update(_source_patch_key="one")
        attrs2 = random_patch.attrs.update(_source_patch_key="two")
        out = combine_patch_attrs([attrs1, attrs2])
        assert "_source_patch_key" not in out.model_dump()
