# bioio-qptiff

A [BioIO](https://github.com/bioio-devs/bioio) reader plugin for PerkinElmer / Akoya
**QPTIFF** images (Vectra, Polaris, PhenoCycler, Fusion).

Reads QPTIFFs with `tifffile` alone - no Bio-Formats - and parses the PerkinElmer QPI
XML into richly annotated xarray dims, coords and attrs: per-channel biomarker,
fluorophore, filter passbands, exposure, camera settings; plus multiscale pyramid
support and OME-Zarr export.

```python
from bioio import BioImage

img = BioImage("slide.qptiff")
img.channel_names                      # biomarkers
img.xarray_dask_data.coords["fluorophore"]

# export
from bioio_qptiff.ome import qptiff_to_ome_zarr, qptiff_to_ome_tiff
qptiff_to_ome_zarr("slide.qptiff", "slide.zarr", overwrite=True)   # OME-NGFF 0.5
qptiff_to_ome_tiff("slide.qptiff", "slide.ome.tiff")               # pyramidal
```

Split out of [bioio-tifffile#50](https://github.com/bioio-devs/bioio-tifffile/issues/50).

[![Build Status](https://github.com/rtubelleza/bioio-qptiff/actions/workflows/ci.yml/badge.svg)](https://github.com/rtubelleza/bioio-qptiff/actions)
[![Documentation](https://github.com/rtubelleza/bioio-qptiff/actions/workflows/docs.yml/badge.svg)](https://rtubelleza.github.io/bioio-qptiff)

A BioIO reader plugin for PerkinElmer/Akoya QPTIFF (Vectra/Polaris/Fusion) images.

This plugin is intended to be used in conjunction with [bioio](https://github.com/bioio-devs/bioio)
---

## Installation

**Stable Release:** `pip install bioio-qptiff`<br>
**Development Head:** `pip install git+https://github.com/rtubelleza/bioio-qptiff.git`

## Quickstart

```python
from bioio_qptiff import Reader 

r = Reader("my-image.ext")
r.dims
```

## Documentation

For full package documentation please visit [rtubelleza.github.io/bioio-qptiff](https://rtubelleza.github.io/bioio-qptiff).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for information related to developing the code.

**MIT License**
