"""
Read the waveforms of seismic ASDF files.

The Adaptable Seismic Data Format (https://asdf-definition.readthedocs.io)
is HDF5 holding one dataset per trace under ``Waveforms/<NET.STA>/``, named
``NET.STA.LOC.CHA__<start>__<end>__<tag>``. It is not the astronomy
Advanced Scientific Data Format. Only version 1.0 waveforms are read;
StationXML, events, provenance and auxiliary data are ignored.

Traces map to patches as in the MiniSEED reader: 2D ``("seed_id", "time")``
patches labelled ``NET.STA.LOC.CHA``, with ``network``, ``station``,
``location``, ``channel`` (the channel code) and ``source_id`` coords along
``seed_id``. Traces join one patch only when they share network, location,
channel, start time, sample rate, sample count and waveform tag. The ``tag``
attr is the waveform tag, such as ``raw_data``, so ``chunk`` and
``concatenate`` never join traces whose waveform tags differ.

Some DAS archives give every fiber point its own location code, which
reads as one single-trace patch per point. ``concatenate`` joins them:

```python
import dascore as dc
spool = dc.spool("path/to/file.h5")
patch = spool.concatenate(seed_id=None)[0]
```
"""

from __future__ import annotations

from .core import ASDFV1 as ASDFV1
