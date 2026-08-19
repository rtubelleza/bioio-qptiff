#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Direct QPTIFF -> OME-Zarr conversion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, MutableMapping, Optional, Sequence, Union

log = logging.getLogger(__name__)


def qptiff_to_ome_zarr(
    src: Union[str, Path],
    dst: Union[str, Path, MutableMapping[str, Any]],
    *,
    overwrite: bool = False,
    ome_only: bool = False,
    layout: str = "single",
    scenes: Optional[Union[str, Sequence[str]]] = None,
    **write_kwargs: Any,
) -> Any:
    """
    Convert a QPTIFF straight to a bioformats2raw-layout OME-Zarr store.

    Parameters
    ----------
    src:
        Path to the .qptiff.
    dst:
        Destination store (path or zarr-compatible mapping).
    overwrite:
        Replace an existing store.
    ome_only:
        Omit the vendor ``qpi`` attribute block, keeping only spec metadata.
    layout:
        ``"single"`` (default) writes multiscales at the store root, which is
        what OME-Zarr readers including bioio-ome-zarr expect.
        ``"bioformats2raw"`` writes the multi-series fileset layout instead;
        bioio cannot read that one.
    scenes:
        Which scenes to write. None (default) writes the current scene only;
        ``"all"`` writes every scene the QPTIFF exposes; or pass an explicit
        list of names. More than one scene forces the bioformats2raw layout,
        the only way NGFF lets a reader discover multiple images.
    **write_kwargs:
        Forwarded to :func:`~bioio_qptiff.ome.zarr_writer.write_ome_zarr`
        (``chunk_shape``, ``shard_shape``, ``compressor``, ``validate``, ...).

    Returns
    -------
    zarr.Group
        The written fileset root.

    Examples
    --------
    Worker-script shape, with dask sized from the SLURM allocation::

        import os, dask
        from bioio_qptiff.ome import qptiff_to_ome_zarr

        dask.config.set(
            scheduler="threads",
            num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)),
        )
        qptiff_to_ome_zarr(src, dst, overwrite=True)
    """
    # imported here so the module stays cheap and the dependency direction
    # stays one-way: reader -> ome, never ome -> reader at import time.
    from ..reader import Reader
    from .model import ome_metadata_for_scenes
    from .zarr_writer import write_ome_zarr

    reader = Reader(str(src))
    names = _resolve_scenes(reader, scenes)
    trees, specs = _scene_arrays_and_specs(reader, names)
    ome = ome_metadata_for_scenes(specs)

    log.info("converting %s -> %s (scenes: %s)", src, dst, names)
    return write_ome_zarr(
        trees,
        ome,
        dst,
        overwrite=overwrite,
        ome_only=ome_only,
        meta=[sp.qpi for sp in specs],
        layout=layout,
        **write_kwargs,
    )


def _resolve_scenes(reader: Any, scenes: Any) -> List[str]:
    """Turn the ``scenes`` argument into a concrete list of scene names.

    ``None`` keeps the reader's current scene (one image), ``"all"`` takes
    every scene the file exposes, or pass an explicit list of names.
    """
    available = list(reader.scenes)
    if scenes is None:
        return [reader.current_scene]
    if scenes == "all":
        return available
    requested = [scenes] if isinstance(scenes, str) else list(scenes)
    unknown = [s for s in requested if s not in available]
    if unknown:
        raise ValueError(f"unknown scene(s) {unknown}; file has {available}")
    return requested


def _scene_arrays_and_specs(
    reader: Any, names: List[str], include_raw_xml: bool = False
) -> Any:
    """Collect one datatree + SceneSpec per scene, in the given order."""
    from .model import SceneSpec

    trees, specs = [], []
    for name in names:
        reader.set_scene(name)
        tree = reader.xarray_dask_datatree_data
        meta = reader.qpi_metadata
        base = tree["scale0"].ds["image"]

        # tifffile cannot always resolve the channel axis: a CYX file written
        # as QYX is guessed as ZYX. The QPI XML is authoritative on the count.
        n_channels = len(meta.channels)
        dims = {str(d): s for d, s in zip(base.dims, base.shape)}
        size_c = dims.get("c")
        if size_c is None and n_channels > 1:
            for cand in ("z", "t"):
                if dims.get(cand) == n_channels:
                    size_c = n_channels
                    break

        trees.append(tree)
        specs.append(
            SceneSpec(
                qpi=meta,
                name=name,
                size_x=dims.get("x"),
                size_y=dims.get("y"),
                size_c=size_c,
                dtype_name=str(base.dtype),
            )
        )
    return trees, specs
