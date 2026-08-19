# -*- coding: utf-8 -*-

"""BioIO reader plugin for PerkinElmer/Akoya QPTIFF images.

Reads Vectra / Polaris / Fusion QPTIFF files with tifffile alone (no Bio-Formats),
parsing the PerkinElmer QPI XML into richly annotated xarray dims, coords and
attrs, and exporting OME-Zarr.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bioio-qptiff")
except PackageNotFoundError:
    __version__ = "uninstalled"

__author__ = "Rafael Tubelleza"
__email__ = "rafaelrtubelleza@gmail.com"

from .multiscale import (
    build_datatree_from_levels,
    compute_scale_attrs,
    squeeze_to_cyx,
)
from .qptiff_metadata import (
    FORMAT_BRIGHTFIELD,
    FORMAT_FUSION_PAGED,
    FORMAT_POLARIS_SCANBAND,
    FORMAT_UNKNOWN,
    LOCUS_PER_PAGE_ROOT,
    LOCUS_RGB_SAMPLES,
    LOCUS_SHARED_SCANBANDS,
    LOCUS_UNKNOWN,
    SPATIAL_UNIT,
    ChannelInfo,
    QptiffMetadata,
    ScanResolutionInfo,
)

# Reader and ReaderMetadata are imported eagerly: bioio plugin discovery imports
# this package and looks ReaderMetadata up as an attribute, so it must not be
# hidden behind the lazy __getattr__ below.
from .reader import Reader
from .reader_metadata import ReaderMetadata

#: Names served lazily from the OME transport layer. Importing
#: ``bioio_qptiff.ome`` pulls in ome_zarr_models and the zarr codecs, so the
#: parse and xarray paths should not pay for it just by importing the package.
_OME_LAZY = {
    "ome_metadata_from_qptiff": "model",
    "qptiff_to_ome_zarr": "convert",
    "qptiff_to_ome_tiff": "tiff_writer",
    "write_ome_zarr": "zarr_writer",
}


def __getattr__(name: str) -> object:
    """PEP 562 lazy access to the OME transport layer."""
    module = _OME_LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f".ome.{module}", __name__), name)


def __dir__() -> list:
    return sorted(set(globals()) | set(_OME_LAZY))


__all__ = [
    "Reader",
    "ReaderMetadata",
    "QptiffMetadata",
    "ChannelInfo",
    "ScanResolutionInfo",
    "ome_metadata_from_qptiff",
    "qptiff_to_ome_tiff",
    "qptiff_to_ome_zarr",
    "write_ome_zarr",
    "build_datatree_from_levels",
    "compute_scale_attrs",
    "squeeze_to_cyx",
    "SPATIAL_UNIT",
    "FORMAT_BRIGHTFIELD",
    "FORMAT_FUSION_PAGED",
    "FORMAT_POLARIS_SCANBAND",
    "FORMAT_UNKNOWN",
    "LOCUS_PER_PAGE_ROOT",
    "LOCUS_RGB_SAMPLES",
    "LOCUS_SHARED_SCANBANDS",
    "LOCUS_UNKNOWN",
]
