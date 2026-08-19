#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""QPTIFF -> OME-TIFF, pyramid preserved.

Takes the same OME object as the zarr writer, so both outputs carry the same
metadata. Uses tifffile directly because OmeTiffWriter has no SubIFD support
and can only emit a single resolution; levels go in as SubIFDs of the
full-resolution IFD.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator, List, Optional, Union

import numpy as np

log = logging.getLogger(__name__)

#: Written per plane, so memory stays at one 2D plane regardless of image size.
_TCZYX = ("t", "c", "z", "y", "x")


def _to_tczyx(arr: Any) -> Any:
    """Transpose/expand an xarray DataArray to full TCZYX order."""
    axis_of = {str(d): i for i, d in enumerate(arr.dims)}
    order = [axis_of[d] for d in _TCZYX if d in axis_of]
    out = arr.data.transpose(*order)
    for i, d in enumerate(_TCZYX):
        if d not in axis_of:
            out = out.reshape(out.shape[:i] + (1,) + out.shape[i:])
    return out


def _planes(data: Any) -> Iterator[np.ndarray]:
    """Yield each 2D plane of a TCZYX array, so peak memory is one plane."""
    nt, nc, nz = data.shape[:3]
    for t in range(nt):
        for c in range(nc):
            for z in range(nz):
                yield np.asarray(data[t, c, z])


def qptiff_to_ome_tiff(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    scene: Optional[str] = None,
    pyramid: bool = True,
    include_raw_xml: bool = False,
    compression: Optional[str] = "adobe_deflate",
    **write_kwargs: Any,
) -> None:
    """
    Convert a QPTIFF to a pyramidal OME-TIFF carrying the full typed metadata.

    Parameters
    ----------
    src:
        Path to the .qptiff.
    dst:
        Destination .ome.tiff path.
    scene:
        Scene to convert; defaults to the reader's first scene.
    pyramid:
        Write every pyramid level as SubIFDs of the full-resolution IFD.
        Set False to write level 0 only.
    include_raw_xml:
        Also attach the original vendor XML as an ``XMLAnnotation``.
    compression:
        tifffile compression name; None writes uncompressed.
    **write_kwargs:
        Forwarded to ``tifffile.TiffWriter.write`` (``tile``, ``predictor``, ...).
    """
    from ..reader import Reader
    from .model import ome_metadata_from_qptiff

    reader = Reader(str(src))
    if scene is not None:
        reader.set_scene(scene)

    datatree = reader.xarray_dask_datatree_data
    meta = reader.qpi_metadata

    level_names: List[str] = sorted(
        (k for k in datatree.children if k.startswith("scale")),
        key=lambda s: int(s[5:]),
    )
    if not pyramid:
        level_names = level_names[:1]

    arrays = []
    for name in level_names:
        arr = datatree[name].ds["image"]
        # tifffile cannot always resolve the channel axis: a CYX file written
        # as QYX is guessed as ZYX, so a 3-channel image arrives as a 3-plane Z
        # stack. The QPI XML is authoritative about the channel count, so when
        # the counts line up, relabel rather than writing channels as Z.
        n_channels = len(meta.channels)
        if "c" not in arr.dims and n_channels > 1:
            for candidate in ("z", "t"):
                if candidate in arr.dims and arr.sizes[candidate] == n_channels:
                    arr = arr.rename({candidate: "c"})
                    break
        arrays.append(arr)

    base = arrays[0]
    dims = {str(d): s for d, s in zip(base.dims, base.shape)}
    ome = ome_metadata_from_qptiff(
        meta,
        scene_name=reader.current_scene,
        size_x=dims.get("x"),
        size_y=dims.get("y"),
        size_c=dims.get("c"),
        dtype_name=str(base.dtype),
        include_raw_xml=include_raw_xml,
    )

    log.info(
        "converting %s -> %s (%d channels, %d pyramid level(s))",
        src,
        dst,
        len(meta.channels),
        len(arrays),
    )
    write_ome_tiff(arrays, ome, dst, compression=compression, **write_kwargs)


def write_ome_tiff(
    arrays: List[Any],
    ome: Any,
    dst: Union[str, Path],
    *,
    compression: Optional[str] = "adobe_deflate",
    **write_kwargs: Any,
) -> None:
    """Write pyramid levels to one OME-TIFF, levels 1..n as SubIFDs of level 0.

    ``arrays`` are xarray DataArrays ordered coarsest-last (scale0 first).
    Separated from :func:`qptiff_to_ome_tiff` so the pyramid structure can be
    tested without converting a multi-gigabyte source.
    """
    from tifffile import TiffWriter

    # bigtiff: QPTIFF sources routinely exceed the 4 GB classic-TIFF ceiling.
    with TiffWriter(str(dst), bigtiff=True, ome=False) as tif:
        for i, arr in enumerate(arrays):
            data = _to_tczyx(arr)
            kwargs = dict(
                shape=data.shape,
                dtype=data.dtype,
                compression=compression,
                # tifffile would otherwise synthesise its own ImageJ/OME
                # description and clobber the OME-XML we build.
                metadata=None,
                **write_kwargs,
            )
            if i == 0:
                # Full-resolution IFD owns the OME-XML and declares how many
                # reduced-resolution SubIFDs follow it.
                tif.write(
                    _planes(data),
                    # UTF-8 bytes, not str: tifffile encodes a str description
                    # as ASCII, and the OME-XML carries "\u00b5m" unit strings.
                    description=ome.to_xml().encode("utf-8"),
                    subifds=len(arrays) - 1 if len(arrays) > 1 else None,
                    **kwargs,
                )
            else:
                # subfiletype=1 marks a reduced-resolution image
                tif.write(_planes(data), subfiletype=1, **kwargs)
