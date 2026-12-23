"""Event detection: eddies, thermal fronts, and an upwelling signature.

    from oceanembed.events import eddy, fronts, upwelling
    from oceanembed.events import _realdata            # "is this a real ocean" -- by structure

Every module takes one snapshot at a time and refuses a time axis, because a caller passing the
whole record is usually about to try tracking.
"""
from . import _metric, _realdata, eddy, fronts, upwelling  # noqa: F401

__all__ = ["eddy", "fronts", "upwelling", "_realdata", "_metric"]
