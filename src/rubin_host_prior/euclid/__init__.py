"""Euclid DR1 extraction: VIS stamps cut from MER mosaics.

A second way to make the same shards as ``rubin``, which is left as it was.
Nothing here needs the LSST stack or a token: the catalogue is ESA's public TAP
service and the pixels are plain HTTPS from IRSA's public bucket.
"""

from .quality import VIS_FLAGS, gate

__all__ = ["VIS_FLAGS", "gate"]
