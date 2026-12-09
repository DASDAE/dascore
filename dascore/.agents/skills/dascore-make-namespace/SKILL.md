---
name: dascore-make-namespace
description: Add methods to DASCore's Patch, Spool, Inventory, or AnnotationSet from a local namespace or a plugin package, and define patch processors and backend kernels.
---

Namespaces let external packages expose methods such as `patch.my_plugin.method()` without subclassing DASCore objects or adding optional dependencies to core. File formats use [`FiberIO`](new_format.qmd), not namespaces.

| Host | Base class | Entry-point group | Registry |
|---|---|---|---|
| `Patch` | `PatchNameSpace` | `dascore.patch_namespace` | `patch.csv` |
| `Spool` | `SpoolNameSpace` | `dascore.spool_namespace` | `spool.csv` |
| `Inventory` | `InventoryNameSpace` | `dascore.inventory_namespace` | `inventory.csv` |
| `AnnotationSet` | `AnnotationNameSpace` | `dascore.annotation_namespace` | `annotation.csv` |

The base classes live in `dascore.utils.namespace`. A method receives the host object, so it behaves like a normal host method.

## Local namespaces

For notebooks, tests, or private code, define a named subclass and import it before access:

```{python}
import dascore as dc
from dascore.constants import PatchType
from dascore.utils.namespace import PatchNameSpace


class MyPatchNamespace(PatchNameSpace):
    name = "my_ext"

    @dc.patch_function()
    def peak_to_peak(patch: PatchType) -> float:
        return patch.data.max() - patch.data.min()


patch = dc.get_example_patch()
value = patch.my_ext.peak_to_peak()
```

The name must be a public Python identifier. Defining a duplicate host/name pair warns and replaces the earlier class.

## Plugin packages

Reusable extensions should register an entry point. Given the class above in `dascore_extra.patch_namespace`:

```default
[project.entry-points."dascore.patch_namespace"]
my_ext = "dascore_extra.patch_namespace:MyPatchNamespace"
```

DASCore loads it on first access. `Spool`, `Inventory`, and `AnnotationSet` use the same pattern with the base class and group from the table.

After publishing the package, add it to the matching file under `dascore/plugin_registry/` so missing-plugin errors can tell users what to install:

```text
package_name,package_url,namespace
dascore-extra,https://github.com/yourorg/dascore-extra,my_ext
```

DASCore's own `patch.io`, `inventory.io`, and `annotation_set.io` follow this model.

## Patch processors

A [`PatchProcessor`](`dascore.PatchProcessor`) subclass is a whole operation, and its fields are the parameters:

```{python}
import dascore as dc
from dascore.constants import PatchType


class Scale(dc.PatchProcessor):
    """Multiply the data by a factor."""

    factor: float = 2.0

    @staticmethod
    def scale(patch: PatchType, /, factor: float = 2.0) -> PatchType:
        """Multiply the data by a factor."""
        return Scale(factor=factor).run(patch)

    def kernel(self, data):
        return data * self.factor


patch = dc.get_example_patch()
assert Scale.scale(patch, factor=3).equals(Scale(3)(patch))
```

The staticmethod is the patch function: what the registry holds and what a stored history resolves to. A class outside DASCore declares it on the class itself, since nothing outside DASCore can write into `Patch`. One of DASCore's own instead writes a real method in the body of [`Patch`](`dascore.Patch`) -- so that a type checker, an IDE and `help` read the whole class, which a synthesized signature does not allow:

```python
class Patch(NamespaceOwner, PatchMeta):
    def scale(self, factor: float = 2.0) -> Self:
        """Multiply the data by a factor."""
        return Scale(factor=factor).run(self)
```

Either way, every field must appear among the method's parameters, with the same default, and a field the class refuses by position must be keyword-only, or the class is refused: the two are one declaration of the same parameters. The method may take more than the class stores, since a body may resolve something before building the instance. `-> Self` is what `run` promises for one of DASCore's own: metadata comes back metadata, and a `Patch` subclass comes back that subclass. The operation is documented once, with the class, and the method carries that docstring.

Calling a processor checks the patch, runs it, and records history and lineage ids, exactly as a decorated patch function does. Its operation id digests the name, `__version__` and validated fields, so `Scale(3)` and `Scale(3.0)` are one operation.

An operation whose metadata changes, or whose kernel needs numbers read from the metadata, splits the work so that no array is touched until the kernel runs:

- `get_metadata(meta)` gets a [`PatchMeta`](`dascore.PatchMeta`) -- the coords, attrs and dtype of the data, without the data -- and returns two things: the result's metadata, built through the coord manager and `meta.new`, and what the kernel needs as ints, floats, bools, slices, `None`, `Ellipsis`, sequences or string-keyed dicts of those, or arrays of any dtype but object. Deriving the one usually computes the other, so they come back together.
- `get_dtype(dtype)` returns the result's NumPy dtype given the data's -- a detrend makes floats of integers -- where `get_metadata` leaves the dtype as the data's, even if it states that dtype outright. It is asked only where the dtype is needed before the data are read, as on a lazy patch or in a pipeline, so it reads only the dtype and the operation's fields. It returns None where the data's dtype alone does not decide the result's, and a pipeline then runs the step by itself, uncompiled, as it does a plugin's step which computes data and keeps the default `get_dtype`, and any step with no `chunk_contract`.
- `kernel(data, **plan)` computes the array; it never sees a patch.
- `numpy_kernel(data, **plan)` may be supplied alongside or instead of `kernel` for NumPy, SciPy or Numba implementations. NumPy inputs prefer it. Other backends use `kernel` if available, otherwise run on NumPy copies and convert the result back to the input backend, as the `numpy_fallback` setting says: with a `NumpyFallbackWarning` unless it is changed.
- `reconcile(result, out, meta)` can use the kernel result, and the input metadata `meta`, to finalize metadata. Return a `PatchMeta` to attach the result array, or call `out.to_patch(data)` to return a patch with value-dependent data and coordinates.
- `chunk_contract(dtype, plan)` says what a chunk of the output needs of the input, which lets the operation run on a patch whose data are lazy. It returns a contract from `dascore._lazy.contract` -- `Pointwise()` when each output sample needs only the input sample at its place, `Halo({axis: (before, after)})` when it needs a fixed number of samples around it, `WholeAxis(axes)` when it needs all of some axes, `Window(index)` when the output is a contiguous slice of the input, `Unchanged()` for a dtype or plan where the kernel hands the data back -- or `None`, the default, and the operation is refused on lazy data rather than loaded for, unless the `numpy_fallback` setting allows the read. An operation which states one must also state its result's dtype, in `get_metadata` or `get_dtype`. A contract describes the kernel it is written beside: a subclass which writes its own kernel does not inherit its parent's contract, and must state one of its own. An operation which overrides `reconcile` is refused on lazy data whatever its contract, since `reconcile` would be handed the lazy array. See [Lazy Operations](../notes/lazy_operations.qmd).

```{python}
class RemoveMean(dc.PatchProcessor):
    """Remove the mean along a dimension."""

    dim: str = "time"

    @staticmethod
    def remove_mean(patch: PatchType, /, dim: str = "time") -> PatchType:
        """Remove the mean along a dimension."""
        return RemoveMean(dim=dim).run(patch)

    def get_metadata(self, meta):
        return meta, {"axis": meta.get_axis(self.dim)}

    def kernel(self, data, *, axis):
        return data - data.mean(axis=axis, keepdims=True)


out = RemoveMean(dim="distance")(patch)
```

A class which writes no kernel changes metadata alone: applied to a patch it hands the data straight through, and it runs on a patch's metadata as readily as on the patch, so its patch function is annotated `PatchMetaType` rather than `PatchType`. One of DASCore's own has its method written in [`PatchMeta`](`dascore.PatchMeta`) so that metadata carries it, and `Patch` inherits it; the data-less contract is one DASCore holds only itself to, so a class defined outside DASCore is a method of neither.

Class variables declare the rest: `required_dims`, `required_coords`, and `required_attrs` for what a patch must hold, `data_type` for the result's, `history` for how a call is recorded, and `__version__`, bumped when the same fields mean a different result. `name` is the method's name and the registry's, and `name = None` registers nothing and expects no method. `position_free = True`, written beside `get_metadata`, says the plan is the same wherever a patch's coordinates start, as one made of axes, lengths and steps is; a class which writes `get_metadata` runs in the windows of [`Patch.window`](`dascore.Patch.window`) only if it says so, so `RemoveMean` above would set it, and `Scale`, which plans nothing, need not. `linear = True` says the operation is linear as well, as a recursive filter is, so its response to one impulse says what it does to any data; [`Patch.impulse_window`](`dascore.Patch.impulse_window`) runs only such operations, and `linear` is then a name no field may take. It also promises the response spreads from the impulse along each axis on its own and decays away from it, as a filter's does; a subclass which writes its own kernel says `linear` again. An operation which leaves samples at the ends of its result empty, as a rolling mean leaves its first, says by `halo(plan)` how many samples of the input its kernel reads before and after the sample it fills, and a window discards from each window's result the samples which read beyond the window. A class outside DASCore is run there as `Windowed(RemoveMean(), time=1)(patch)`, since `patch.window(...)` reaches only the methods of `Patch`. [`Transpose`](`dascore.proc.coords.Transpose`) and [`TileApply`](`dascore.proc.tile_apply.TileApply`) show `get_metadata` changing a patch's shape.

## Array backends

Patch functions receive the original data backend. Use its [array API](https://data-apis.org/array-api/latest/) namespace instead of NumPy when the function should support multiple backends:

```{python}
import dascore as dc
from dascore.constants import PatchType
from dascore.utils.array_api import array_namespace


@dc.patch_function()
def double(patch: PatchType) -> PatchType:
    xp = array_namespace(patch.data)
    return patch.new(data=xp.multiply(patch.data, 2))
```

Plain NumPy-based functions may raise or return a NumPy-backed patch for other arrays. Operators and ufuncs stay in the array namespace when possible; otherwise they convert through NumPy and emit `NumpyFallbackWarning`, or as the `numpy_fallback` setting says.

NumPy functions such as `np.mean(patch)` and reductions over excluded dtypes use this fallback. NumPy functions which map to a patch method, such as `np.transpose`, run that method instead and stay in the array namespace. `__array__`-only objects report `numpy` as their backend.

A backend package can give a processor its own kernel without changing the operation. The kernel takes the processor, the data, and whatever the class's `get_metadata` plans (`abs` plans nothing; `normalize` plans `axis`, and `window` when one is given):

```{python}
import numpy as np

from dascore.proc.basic import Abs
from dascore.core.processor import register_kernel


@register_kernel(Abs, "mybackend")
def _abs_mybackend(processor, data):
    return np.abs(data)
```

The kernel is selected by the name of the backend the patch is of, if it has one and a kernel is registered under it, and otherwise by the data's array library. A registered kernel takes precedence over the same class's `numpy_kernel` and `kernel`; a subclass's own implementation takes precedence over its parent's registrations.

The operation may also be named by its registry tag -- bare for one of DASCore's own, `package:name` otherwise -- and one kernel may serve several backends:

```python
@register_kernel("abs", ("mybackend", "otherbackend"))
def _abs_shared(processor, data):
    return np.abs(data)
```

Kernels are registered when their module is imported. To have DASCore import it, rather than asking users to, declare the module as a `dascore.kernels` entry point for each backend it serves, named for it: the `name` of an [`ArrayBackend`](`dascore.backends.ArrayBackend`), or, for an array library with no backend of its own, exactly as [`backend_name`](`dascore.utils.array_api.backend_name`) spells it. DASCore imports it the first time data of that backend meet a processor, or the first time a spool is set to a backend of that name, so the same module can define the package's [`ArrayBackend`](`dascore.backends.ArrayBackend`) subclass. A package of other kernels for arrays DASCore already has a backend for, such as Numba kernels for NumPy arrays, subclasses that backend under a `name` of its own and registers its kernels under it; an operation it has no kernel for runs what the array would anyway:

```toml
[project.entry-points."dascore.kernels"]
mybackend = "mypackage.kernels"
otherbackend = "mypackage.kernels"
```

See [Contributing](contributing.qmd), [Testing](testing.qmd), and [Documentation](documentation.qmd) for package conventions.
