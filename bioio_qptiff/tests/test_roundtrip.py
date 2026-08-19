#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Export round-trips: QPTIFF -> OME-Zarr / OME-TIFF -> read back.

For each format: the output opens in the corresponding bioio reader, OME-Zarr
validates against OME-NGFF 0.5, and no metadata field is dropped - including
the QPTIFF-specific ones, which travel in the qpi://vectra MapAnnotation and
(for zarr) the qpi attribute block.
"""

import pathlib
import warnings
import xml.etree.ElementTree as ET
from typing import Any

import ome_types
import pytest
import tifffile
import zarr
from bioio import BioImage
from ome_types.model import MapAnnotation
from ome_zarr_models import open_ome_zarr

from bioio_qptiff import Reader
from bioio_qptiff.ome import qptiff_to_ome_tiff, qptiff_to_ome_zarr

from .conftest import LOCAL_RESOURCES_DIR

#: The NGFF revision this plugin targets. Pinned: 0.4 and 0.5 differ in where
#: multiscales live, so an unpinned check would silently accept the wrong one.
NGFF_VERSION = "0.5"

SOURCES = ["s_1_bf_yx3.qptiff", "s_1_fluor_cyx.qptiff"]


def _src(name: str) -> str:
    return str(LOCAL_RESOURCES_DIR / name)


def _vendor_map(ome: Any) -> dict:
    for ann in getattr(ome, "structured_annotations", []):
        if isinstance(ann, MapAnnotation) and ann.namespace == "qpi://vectra":
            return {kv.k: kv.value for kv in ann.value.ms}
    return {}


def _tiff_ome_xml(path: pathlib.Path) -> str:
    """Pull the OME-XML straight out of the TIFF ImageDescription tag.

    Deliberately plain tifffile plus our own extraction rather than a reader
    library: reader libraries flatten OME into a partial dict of their own
    choosing (bioio-ome-tiff exposes no SubIFDs, pyometiff drops
    Detector/Objective), so testing through one would assert their coverage
    rather than ours.
    """
    with tifffile.TiffFile(str(path)) as tif:
        desc = tif.pages[0].tags[270].value
    return desc.decode("utf-8") if isinstance(desc, bytes) else desc


def _tiff_ome(path: pathlib.Path) -> Any:
    """The embedded OME-XML as a typed ome_types object."""
    return ome_types.from_xml(_tiff_ome_xml(path))


def _xml_counts(path: pathlib.Path, *tags: str) -> dict:
    """Count OME elements by local name, parsed independently of ome_types."""
    root = ET.fromstring(_tiff_ome_xml(path))
    ns = {"o": root.tag.split("}")[0].strip("{")}
    return {t: len(root.findall(f".//o:{t}", ns)) for t in tags}


@pytest.fixture(scope="module", params=SOURCES)
def source(request: pytest.FixtureRequest) -> str:
    return _src(request.param)


@pytest.fixture(scope="module")
def zarr_store(source: str, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("z") / "out.zarr"
    qptiff_to_ome_zarr(source, str(out), overwrite=True)
    return out


class TestOmeZarrRoundTrip:
    def test_validates_against_ngff_05(self, zarr_store: pathlib.Path) -> None:
        group = zarr.open_group(str(zarr_store), mode="r")
        image = open_ome_zarr(group, version=NGFF_VERSION)
        assert type(image).__name__ == "Image"

    def test_declares_the_pinned_version(self, zarr_store: pathlib.Path) -> None:
        attrs = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()
        assert attrs["ome"]["version"] == NGFF_VERSION

    def test_readable_by_bioio_ome_zarr(self, zarr_store: pathlib.Path) -> None:
        """The store must open through bioio's own OME-Zarr reader."""
        img = BioImage(str(zarr_store))
        assert "ome_zarr" in type(img.reader).__module__
        assert img.dask_data.size > 0

    def test_does_not_claim_bioformats2raw(self, zarr_store: pathlib.Path) -> None:
        # bioio rejects a single-image store that declares the fileset layout
        attrs = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()
        assert "bioformats2raw.layout" not in attrs
        assert (zarr_store / "OME" / "METADATA.ome.xml").exists()

    def test_pixels_and_channels_survive(
        self, source: str, zarr_store: pathlib.Path
    ) -> None:
        src_img = Reader(source)
        out = BioImage(str(zarr_store))
        src_arr = src_img.xarray_dask_datatree_data["scale0"].ds["image"]
        assert out.dask_data.shape[-2:] == src_arr.shape[-2:]
        assert out.physical_pixel_sizes.X == pytest.approx(
            src_img.physical_pixel_sizes.X
        )

    def test_vendor_block_present(self, zarr_store: pathlib.Path) -> None:
        attrs = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()
        assert "qpi" in attrs, "QPTIFF-specific metadata block missing"
        assert "image" in attrs["qpi"] and "channels" in attrs["qpi"]

    def test_every_channel_field_survives(
        self, source: str, zarr_store: pathlib.Path
    ) -> None:
        """Each populated ChannelInfo field must appear in the qpi block."""
        from dataclasses import asdict

        channels = Reader(source).qpi_metadata.channels
        attrs = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()
        out_channels = attrs["qpi"]["channels"]
        assert len(out_channels) == len(channels)

        for src_ch, out_ch in zip(channels, out_channels):
            populated = {k for k, v in asdict(src_ch).items() if v is not None}
            missing = populated - set(out_ch)
            assert not missing, f"channel {src_ch.name}: fields dropped {missing}"

    def test_every_slide_and_image_field_survives(
        self, source: str, zarr_store: pathlib.Path
    ) -> None:
        from dataclasses import asdict

        meta = Reader(source).qpi_metadata
        block = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()["qpi"][
            "image"
        ]
        for scope in (meta.slide, meta._primary.image_info):
            populated = {
                k
                for k, v in asdict(scope).items()
                if v is not None and not isinstance(v, dict) and k != "raw_xml"
            }
            missing = populated - set(block)
            assert not missing, f"dropped from qpi.image: {missing}"

    def test_embedded_ome_xml_parses_and_keeps_vendor_fields(
        self, zarr_store: pathlib.Path
    ) -> None:
        # explicit encoding: Windows would otherwise decode the
        # UTF-8 micron sign with the locale codec
        xml = (zarr_store / "OME" / "METADATA.ome.xml").read_text(encoding="utf-8")
        ome = ome_types.from_xml(xml)
        assert ome.images and ome.images[0].pixels.channels
        assert _vendor_map(ome), "qpi://vectra annotation missing from OME-XML"


class TestOmeTiffRoundTrip:
    @pytest.fixture(scope="class")
    @staticmethod
    def tiff_path(
        source: str, tmp_path_factory: pytest.TempPathFactory
    ) -> pathlib.Path:
        out = tmp_path_factory.mktemp("t") / "out.ome.tiff"
        qptiff_to_ome_tiff(source, str(out))
        return out

    def test_readable_by_tifffile(self, tiff_path: pathlib.Path) -> None:
        """Opens as a valid OME-TIFF and the pixels come back."""
        with tifffile.TiffFile(str(tiff_path)) as tif:
            assert tif.is_ome
            series = tif.series[0]
            assert series.size > 0
            assert series.dtype is not None

    def test_readable_by_bioio_ome_tiff(self, tiff_path: pathlib.Path) -> None:
        """Interop gate: whatever we emit must also open through bioio."""
        img = BioImage(str(tiff_path))
        assert "ome_tiff" in type(img.reader).__module__
        assert img.dask_data.size > 0

    def test_ome_xml_embedded_and_parses(self, tiff_path: pathlib.Path) -> None:
        ome = _tiff_ome(tiff_path)
        assert ome.images and ome.images[0].pixels.channels

    def test_physical_size_and_unit_survive(self, tiff_path: pathlib.Path) -> None:
        """The unit is written as UTF-8 bytes; an ASCII-encoded description
        would have raised on the 'µm' string, so assert it round-trips."""
        px = _tiff_ome(tiff_path).images[0].pixels
        assert px.physical_size_x is not None
        assert "m" in px.physical_size_x_unit.value

    def test_channel_names_and_fluors_survive(
        self, source: str, tiff_path: pathlib.Path
    ) -> None:
        src_channels = Reader(source).qpi_metadata.channels
        out = _tiff_ome(tiff_path).images[0].pixels.channels
        assert [c.name for c in out] == [c.name for c in src_channels]
        assert [c.fluor for c in out] == [c.fluorophore for c in src_channels]

    def test_channel_wavelengths_survive(
        self, source: str, tiff_path: pathlib.Path
    ) -> None:
        """Emission in particular: it is derived from the active filter band,
        and got the wrong band for every non-first channel until fixed."""
        src_channels = Reader(source).qpi_metadata.channels
        out = _tiff_ome(tiff_path).images[0].pixels.channels
        for src_ch, out_ch in zip(src_channels, out):
            if src_ch.emission_wavelength_nm is not None:
                assert out_ch.emission_wavelength == pytest.approx(
                    src_ch.emission_wavelength_nm
                )

    def test_vendor_fields_survive(self, source: str, tiff_path: pathlib.Path) -> None:
        """The QPTIFF-specific residue must ride along in the MapAnnotation."""
        vendor = _vendor_map(_tiff_ome(tiff_path))
        assert vendor, "qpi://vectra annotation lost in the OME-TIFF"
        meta = Reader(source).qpi_metadata
        if meta.channel_locus:
            assert vendor.get("channel_locus") == meta.channel_locus

    def test_core_ome_structure_survives(self, tiff_path: pathlib.Path) -> None:
        """Counted straight off the XML so this does not depend on any reader's
        idea of which OME elements are worth surfacing."""
        counts = _xml_counts(tiff_path, "Pixels", "Channel", "MapAnnotation")
        assert counts["Pixels"] == 1
        assert counts["Channel"] >= 1
        assert counts["MapAnnotation"] == 1

    def test_instrument_emitted_only_when_populated(
        self, source: str, tiff_path: pathlib.Path
    ) -> None:
        """An empty <Instrument> would leave Image.instrument_ref dangling
        ("Reference to unknown ID"), so it is emitted only when the QPTIFF
        actually carries instrument metadata. The shipped fixtures carry none;
        real files do."""
        ii = Reader(source).qpi_metadata._primary.image_info
        sl = Reader(source).qpi_metadata.slide
        populated = any(
            [
                sl.instrument_type,
                ii.objective,
                ii.lamp_type,
                ii.bf_lamp_type,
                ii.camera.camera_type,
                ii.camera.camera_name,
                ii.scan_resolution.objective_name,
                ii.scan_resolution.magnification,
            ]
        )
        n = _xml_counts(tiff_path, "Instrument")["Instrument"]
        assert n == (
            1 if populated else 0
        ), f"instrument metadata populated={populated} but <Instrument> count={n}"

    def test_contrast_method_is_typed(self, tiff_path: pathlib.Path) -> None:
        ch = _tiff_ome(tiff_path).images[0].pixels.channels[0]
        assert ch.contrast_method is not None


class TestOmeTiffPyramid:
    """OME-TIFF pyramids, written as SubIFDs of the full-resolution IFD.

    Driven through write_ome_tiff with synthetic levels: the shipped fixtures
    are single-level (levels=1), and a real pyramidal QPTIFF is multi-gigabyte,
    so neither can exercise this.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def pyramid_tiff(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
        import dask.array as da
        import xarray as xr

        from bioio_qptiff.ome import write_ome_tiff
        from bioio_qptiff.ome.model import ome_metadata_from_qptiff
        from bioio_qptiff.qptiff_types import (
            ChannelInfo,
            ImageInfo,
            QptiffImageSceneMetadata,
            QptiffMetadata,
            SlideInfo,
        )

        channels = [
            ChannelInfo(index=i, name=n, fluorophore=f)
            for i, (n, f) in enumerate([("DAPI", "DAPI"), ("CD3", "ATTO 550")])
        ]
        meta = QptiffMetadata(
            slide=SlideInfo(acquisition_software="Fusion 2.3.1"),
            images=[
                QptiffImageSceneMetadata(
                    image_info=ImageInfo(scan_mode="im_Fluorescence"),
                    channels=channels,
                )
            ],
        )
        levels = [
            xr.DataArray(
                da.zeros((2, s, s), dtype="uint16", chunks=(1, 32, 32)),
                dims=("c", "y", "x"),
            )
            for s in (128, 64, 32)
        ]
        ome = ome_metadata_from_qptiff(
            meta, scene_name="FullResolution", size_x=128, size_y=128, size_c=2
        )
        out = tmp_path_factory.mktemp("pyr") / "pyramid.ome.tiff"
        write_ome_tiff(levels, ome, str(out))
        return out

    def test_all_levels_written_as_subifds(self, pyramid_tiff: pathlib.Path) -> None:
        import tifffile

        with tifffile.TiffFile(str(pyramid_tiff)) as tif:
            levels = tif.series[0].levels
            assert len(levels) == 3, "pyramid levels lost"
            assert [lv.shape[-1] for lv in levels] == [128, 64, 32]

    def test_reduced_levels_are_flagged(self, pyramid_tiff: pathlib.Path) -> None:
        """Levels 1..n must be marked reduced-resolution, else readers treat
        them as separate images rather than a pyramid."""
        import tifffile

        with tifffile.TiffFile(str(pyramid_tiff)) as tif:
            for lv in tif.series[0].levels[1:]:
                assert lv.keyframe.is_reduced

    def test_still_a_valid_ome_tiff(self, pyramid_tiff: pathlib.Path) -> None:
        import tifffile

        with tifffile.TiffFile(str(pyramid_tiff)) as tif:
            assert tif.is_ome
        ome = BioImage(str(pyramid_tiff)).ome_metadata
        assert [c.fluor for c in ome.images[0].pixels.channels] == ["DAPI", "ATTO 550"]

    def test_pyramid_can_be_disabled(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        import tifffile

        out = tmp_path_factory.mktemp("flat") / "flat.ome.tiff"
        qptiff_to_ome_tiff(_src(SOURCES[0]), str(out), pyramid=False)
        with tifffile.TiffFile(str(out)) as tif:
            assert len(tif.series[0].levels) == 1


def _synthetic_scene(name: str, n_channels: int, size: int) -> Any:
    """A SceneSpec plus matching pyramid levels, for multi-image tests."""
    import dask.array as da
    import xarray as xr

    from bioio_qptiff.ome.model import SceneSpec
    from bioio_qptiff.qptiff_types import (
        ChannelInfo,
        ImageInfo,
        QptiffImageSceneMetadata,
        QptiffMetadata,
        SlideInfo,
    )

    channels = [ChannelInfo(index=i, name=f"{name}_c{i}") for i in range(n_channels)]
    meta = QptiffMetadata(
        slide=SlideInfo(acquisition_software="Fusion 2.3.1"),
        images=[
            QptiffImageSceneMetadata(
                image_info=ImageInfo(scan_mode="im_Fluorescence"), channels=channels
            )
        ],
    )
    levels = [
        xr.DataArray(
            da.zeros((n_channels, s, s), dtype="uint16", chunks=(1, 32, 32)),
            dims=("c", "y", "x"),
        )
        for s in (size, size // 2)
    ]
    spec = SceneSpec(
        qpi=meta,
        name=name,
        size_x=size,
        size_y=size,
        size_c=n_channels,
        dtype_name="uint16",
    )
    return spec, levels


class TestMultiSceneExport:
    """Every source scene can be written, not just the full-resolution one."""

    @pytest.fixture(scope="class")
    @staticmethod
    def scenes() -> Any:
        a = _synthetic_scene("FullResolution", 2, 128)
        b = _synthetic_scene("Thumbnail", 3, 64)
        return [a, b]

    def test_ome_holds_one_image_per_scene(self, scenes: Any) -> None:
        from bioio_qptiff.ome.model import ome_metadata_for_scenes

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        assert [i.name for i in ome.images] == ["FullResolution", "Thumbnail"]
        assert [i.pixels.size_c for i in ome.images] == [2, 3]

    def test_image_scoped_ids_do_not_collide(self, scenes: Any) -> None:
        """Two images in one OME must not reuse Image/Pixels/Channel ids."""
        from bioio_qptiff.ome.model import ome_metadata_for_scenes

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        ids = [i.id for i in ome.images] + [i.pixels.id for i in ome.images]
        for img in ome.images:
            ids += [c.id for c in img.pixels.channels]
        assert len(ids) == len(set(ids)), f"duplicate OME ids: {ids}"

    def test_multi_image_ome_has_no_dangling_refs(self, scenes: Any) -> None:
        import ome_types

        from bioio_qptiff.ome.model import ome_metadata_for_scenes

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ome_types.from_xml(ome.to_xml())
        assert not [w for w in caught if "unknown ID" in str(w.message)]

    def test_tiff_data_maps_planes_to_ifds(self, scenes: Any) -> None:
        """Without TiffData a reader groups pages by shape, which merges two
        scenes whose level sizes coincide."""
        from bioio_qptiff.ome.model import ome_metadata_for_scenes
        from bioio_qptiff.ome.tiff_writer import _add_tiff_data

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        _add_tiff_data(ome)
        blocks = [i.pixels.tiff_data_blocks[0] for i in ome.images]
        assert [(b.ifd, b.plane_count) for b in blocks] == [(0, 2), (2, 3)]

    def test_tiff_writes_one_series_per_scene(
        self, scenes: Any, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        from bioio_qptiff.ome import write_ome_tiff
        from bioio_qptiff.ome.model import ome_metadata_for_scenes
        from bioio_qptiff.ome.tiff_writer import _add_tiff_data

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        _add_tiff_data(ome)
        out = tmp_path_factory.mktemp("multi") / "multi.ome.tiff"
        write_ome_tiff([lv for _, lv in scenes], ome, str(out))

        with tifffile.TiffFile(str(out)) as tif:
            assert len(tif.series) == 2
            assert [len(s.levels) for s in tif.series] == [2, 2]
            assert [s.name for s in tif.series] == ["FullResolution", "Thumbnail"]
        # the OME-XML is written once, on the first IFD, and covers both
        assert len(_tiff_ome(out).images) == 2

    def test_zarr_writes_numbered_groups(
        self, scenes: Any, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        from bioio_qptiff.ome import write_ome_zarr
        from bioio_qptiff.ome.model import ome_metadata_for_scenes

        ome = ome_metadata_for_scenes([s for s, _ in scenes])
        out = tmp_path_factory.mktemp("multi") / "multi.zarr"
        write_ome_zarr(
            [lv for _, lv in scenes] and [_tree(lv) for _, lv in scenes],
            ome,
            str(out),
            overwrite=True,
            meta=[s.qpi for s, _ in scenes],
        )
        root = zarr.open_group(str(out), mode="r").attrs.asdict()
        # NGFF 0.5 nests these inside the "ome" key, unlike 0.4
        assert root["ome"]["bioformats2raw.layout"] == 3
        series = zarr.open_group(str(out) + "/OME", mode="r").attrs.asdict()
        assert series["ome"]["series"] == ["0", "1"]
        for i, name in enumerate(["FullResolution", "Thumbnail"]):
            attrs = zarr.open_group(f"{out}/{i}", mode="r").attrs.asdict()
            assert attrs["ome"]["multiscales"][0]["name"] == name
            open_ome_zarr(zarr.open_group(f"{out}/{i}", mode="r"), version="0.5")


def _tree(levels: Any) -> Any:
    from bioio_qptiff.multiscale import build_datatree_from_levels

    return build_datatree_from_levels(levels, (0.5, 0.5), {})


#: UDUNITS-2 spellings the NGFF 0.5 spec lists for space axes.
NGFF_SPACE_UNITS = {
    "angstrom",
    "attometer",
    "centimeter",
    "decimeter",
    "exameter",
    "femtometer",
    "foot",
    "gigameter",
    "hectometer",
    "inch",
    "kilometer",
    "megameter",
    "meter",
    "micrometer",
    "mile",
    "millimeter",
    "nanometer",
    "parsec",
    "petameter",
    "picometer",
    "terameter",
    "yard",
    "yoctometer",
    "yottameter",
    "zeptometer",
    "zettameter",
}
NGFF_TIME_UNITS = {
    "attosecond",
    "centisecond",
    "day",
    "decisecond",
    "exasecond",
    "femtosecond",
    "gigasecond",
    "hectosecond",
    "hour",
    "kilosecond",
    "megasecond",
    "microsecond",
    "millisecond",
    "minute",
    "nanosecond",
    "petasecond",
    "picosecond",
    "second",
    "terasecond",
    "yoctosecond",
    "yottasecond",
    "zeptosecond",
    "zettasecond",
}


class TestNgffAxesUnits:
    """NGFF axes use UDUNITS-2 spellings, not symbols.

    "um" or the micron sign are valid OME-XML UnitsLength values but are NOT
    valid NGFF axis units, so the two vocabularies must not be mixed up.
    """

    def test_space_axis_units_are_udunits2(self, zarr_store: pathlib.Path) -> None:
        attrs = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()
        axes = attrs["ome"]["multiscales"][0]["axes"]
        for ax in axes:
            if ax.get("type") == "space":
                assert ax["unit"] in NGFF_SPACE_UNITS, ax
            elif ax.get("type") == "time":
                assert ax["unit"] in NGFF_TIME_UNITS, ax

    def test_axis_names_unique_and_typed(self, zarr_store: pathlib.Path) -> None:
        axes = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()["ome"][
            "multiscales"
        ][0]["axes"]
        names = [a["name"] for a in axes]
        assert len(names) == len(set(names))
        assert all(a.get("type") in ("space", "time", "channel") for a in axes)

    def test_channel_axis_carries_no_unit(self, zarr_store: pathlib.Path) -> None:
        """A channel axis has no physical unit, so it must not claim one."""
        axes = zarr.open_group(str(zarr_store), mode="r").attrs.asdict()["ome"][
            "multiscales"
        ][0]["axes"]
        for ax in axes:
            if ax.get("type") == "channel":
                assert ax.get("unit") is None, ax

    def test_our_constant_is_a_valid_ngff_unit(self) -> None:
        from bioio_qptiff import SPATIAL_UNIT

        assert SPATIAL_UNIT in NGFF_SPACE_UNITS
