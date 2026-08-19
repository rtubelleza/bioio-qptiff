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
from typing import Any, Iterator, List, Optional, Sequence, Union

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


def _add_tiff_data(ome: Any) -> None:
    """Map each Image's planes onto the IFDs they will occupy.

    Without <TiffData>, a reader cannot tell which IFD belongs to which Image
    and falls back to grouping pages by shape. That misgroups a multi-series
    pyramid whenever two scenes share a level size (a 128px scene's reduced
    level and a 64px scene's full level both being 64px, say).

    Only the full-resolution IFDs are counted: reduced levels live in SubIFDs,
    which are not part of the top-level IFD sequence.
    """
    from ome_types.model import TiffData

    ifd = 0
    for img in ome.images:
        px = img.pixels
        n = (px.size_c or 1) * (px.size_z or 1) * (px.size_t or 1)
        px.tiff_data_blocks = [TiffData(ifd=ifd, plane_count=n)]
        ifd += n


def qptiff_to_ome_tiff(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    scenes: Optional[Union[str, Sequence[str]]] = None,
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
    scenes:
        Which scenes to write. None (default) writes the current scene only;
        ``"all"`` writes every scene the QPTIFF exposes; or pass an explicit
        list of names. Several scenes become consecutive OME-TIFF series.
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
    from .convert import _resolve_scenes
    from .model import ome_metadata_for_scenes

    reader = Reader(str(src))
    names = _resolve_scenes(reader, scenes)

    per_scene: List[List[Any]] = []
    specs = []
    for name in names:
        reader.set_scene(name)
        datatree = reader.xarray_dask_datatree_data
        meta = reader.qpi_metadata

        level_names: List[str] = sorted(
            (k for k in datatree.children if k.startswith("scale")),
            key=lambda s: int(s[5:]),
        )
        if not pyramid:
            level_names = level_names[:1]

        arrays = []
        for lname in level_names:
            arr = datatree[lname].ds["image"]
            # tifffile guesses a CYX file written as QYX to be ZYX; the QPI XML
            # is authoritative on the channel count, so relabel rather than
            # writing channels as a Z stack.
            n_channels = len(meta.channels)
            if "c" not in arr.dims and n_channels > 1:
                for candidate in ("z", "t"):
                    if candidate in arr.dims and arr.sizes[candidate] == n_channels:
                        arr = arr.rename({candidate: "c"})
                        break
            arrays.append(arr)
        per_scene.append(arrays)

        base = arrays[0]
        dims = {str(d): sz for d, sz in zip(base.dims, base.shape)}
        from .model import SceneSpec

        specs.append(
            SceneSpec(
                qpi=meta,
                name=name,
                size_x=dims.get("x"),
                size_y=dims.get("y"),
                size_c=dims.get("c"),
                dtype_name=str(base.dtype),
            )
        )

    ome = ome_metadata_for_scenes(specs, include_raw_xml=include_raw_xml)
    _add_tiff_data(ome)
    log.info(
        "converting %s -> %s (scenes: %s, %d level(s) each)",
        src,
        dst,
        names,
        len(per_scene[0]),
    )
    write_ome_tiff(per_scene, ome, dst, compression=compression, **write_kwargs)


def write_ome_tiff(
    arrays: Union[List[Any], List[List[Any]]],
    ome: Any,
    dst: Union[str, Path],
    *,
    compression: Optional[str] = "adobe_deflate",
    **write_kwargs: Any,
) -> None:
    """Write one OME-TIFF, levels 1..n as SubIFDs of level 0.

    ``arrays`` is either one scene's pyramid levels (scale0 first) or a list of
    such lists, one per scene. Several scenes become consecutive series, in the
    same order as the Image elements of ``ome``.

    Separated from :func:`qptiff_to_ome_tiff` so the pyramid structure can be
    tested without converting a multi-gigabyte source.
    """
    from tifffile import TiffWriter

    scenes: List[List[Any]] = (
        arrays  # type: ignore[list-item]
        if arrays and isinstance(arrays[0], list)
        else [arrays]  # type: ignore[list-item]
    )

    # bigtiff: QPTIFF sources routinely exceed the 4 GB classic-TIFF ceiling.
    with TiffWriter(str(dst), bigtiff=True, ome=False) as tif:
        for idx, scene_arrays in enumerate(scenes):
            # Only the first IFD of the file carries the OME-XML; it
            # already describes every series, so repeating it is invalid.
            _write_series(
                tif,
                scene_arrays,
                ome if idx == 0 else None,
                compression,
                write_kwargs,
            )


def _write_series(
    tif: Any,
    arrays: List[Any],
    ome: Any,
    compression: Optional[str],
    write_kwargs: Any,
) -> None:
    """One series: full-resolution IFD plus its reduced-resolution SubIFDs.

    ``ome`` is None for every series after the first.
    """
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
            extra = {}
            if ome is not None:
                # UTF-8 bytes, not str: tifffile encodes a str description as
                # ASCII, and the OME-XML carries micron-sign unit strings.
                extra["description"] = ome.to_xml().encode("utf-8")
            tif.write(
                _planes(data),
                subifds=len(arrays) - 1 if len(arrays) > 1 else None,
                **extra,
                **kwargs,
            )
        else:
            # subfiletype=1 marks a reduced-resolution image
            tif.write(_planes(data), subfiletype=1, **kwargs)
