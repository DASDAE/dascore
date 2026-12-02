"""
Support for Aragon Photonics HDAS strain files exported to netCDF-4.

These files hold the HDAS header as root attrs (``das_type = "aragon"``)
beside a ``strain`` (time, position) array in nanostrain.
"""

from .core import AragonNetCDFV1
