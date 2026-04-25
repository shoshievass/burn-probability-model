"""Tests for the LANDFIRE LF2016 Remap download wiring.

The pipeline uses a single fuels vintage (LF2016 Remap, code 200) so the
landscape matches the era of the historical-weather hindcasts. These tests
pin the URL/products and verify the nested-zip extraction layout.
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDownloadConstants:
    """Tests that the bulk-download constants point at LF2016 Remap and
    cover the full canopy stack."""

    def test_base_url_matches_memo(self):
        from scripts.download_landfire_bulk import LANDFIRE_BASE

        assert LANDFIRE_BASE == "https://landfire.gov/data-downloads/CONUS_LF2016"

    def test_fbfm40_zip_url_matches_memo(self):
        from scripts.download_landfire_bulk import LANDFIRE_BASE, ZIP_TEMPLATE

        url = f"{LANDFIRE_BASE}/{ZIP_TEMPLATE.format(product='FBFM40')}"
        assert url == (
            "https://landfire.gov/data-downloads/CONUS_LF2016/"
            "LF2016_FBFM40_CONUS.zip"
        )

    def test_products_include_full_canopy_stack(self):
        """FBFM40 plus the four canopy layers needed for crown fire."""
        from scripts.download_landfire_bulk import PRODUCTS

        assert set(PRODUCTS) == {"FBFM40", "CC", "CH", "CBH", "CBD"}

    def test_landfire_version_is_200(self):
        from src.data_acquisition.landfire import LANDFIRE_VERSION

        assert LANDFIRE_VERSION == "200"


class TestExtractTifNestedLayout:
    """The LF2016 Remap zip nests the .tif inside a per-product directory.
    The extractor must pick the deepest .tif, not the README at the root."""

    def _make_zip(self, tmp_path, members):
        zip_path = tmp_path / "test.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name in members:
                zf.writestr(name, b"\x00" * 16)
        return zip_path

    def test_lf2016_nested_layout(self, tmp_path):
        """Real LF2016 archives nest the .tif at depth 2 inside a per-product
        directory and a ``Tif/`` subdir, with README_LF.txt at the root."""
        from scripts.download_landfire_bulk import extract_tif

        zip_path = self._make_zip(
            tmp_path,
            [
                "LF2016_FBFM40_CONUS/README_LF.txt",
                "LF2016_FBFM40_CONUS/Tif/LF2016_FBFM40_CONUS.tif",
            ],
        )
        out = extract_tif(zip_path, tmp_path / "out")
        assert out.name == "LF2016_FBFM40_CONUS.tif"
        assert out.parent.name == "Tif"
        assert out.exists()

    def test_flat_layout_still_works(self, tmp_path):
        """Flat archives (one .tif at the root) still extract correctly,
        so this code keeps working if LANDFIRE changes the layout later."""
        from scripts.download_landfire_bulk import extract_tif

        zip_path = self._make_zip(
            tmp_path, ["LF2016_FBFM40_CONUS.tif", "README_LF.txt"],
        )
        out = extract_tif(zip_path, tmp_path / "out")
        assert out.name == "LF2016_FBFM40_CONUS.tif"
        assert out.exists()


class TestNodataRepair:
    """The bulk-download script (pre-fix) wrote outputs whose nodata header
    said 32767 but whose data also contained -9999 (LANDFIRE's actual
    internal nodata). And the canopy layers picked up bilinear-interpolation
    artifacts (negative values where reproject smoothed across nodata
    boundaries). repair_landfire_nodata.py canonicalizes both."""

    def _write(self, path: Path, data: np.ndarray, nodata: float):
        """Write a small synthetic raster for testing."""
        h, w = data.shape
        with rasterio.open(
            path, "w", driver="GTiff",
            height=h, width=w, count=1,
            dtype=data.dtype, crs="EPSG:3310",
            transform=from_bounds(0, 0, w * 30, h * 30, w, h),
            nodata=nodata,
        ) as dst:
            dst.write(data, 1)

    def test_repair_collapses_32767_to_negative_9999(self, tmp_path):
        from scripts.repair_landfire_nodata import repair, CANONICAL_NODATA

        # FBFM40-style raster (categorical fuel codes), declared nodata=32767,
        # data contains both 32767 cells and the real LANDFIRE -9999 cells.
        path = tmp_path / "FBFM40.tif"
        data = np.array(
            [[102, 122, 32767], [-9999, 145, 99], [32767, -9999, 121]],
            dtype=np.int16,
        )
        self._write(path, data, nodata=32767.0)

        stats = repair(path)

        with rasterio.open(path) as src:
            out = src.read(1)
            assert src.nodata == CANONICAL_NODATA
            assert (out == 32767).sum() == 0, "32767 cells should be gone"
            # Both pre-existing -9999 and rewritten 32767 cells become nodata
            assert (out == -9999).sum() == 4
        assert stats["n_32767_rewritten"] == 2
        assert stats["n_neg9999_already"] == 2

    def test_repair_clamps_interpolation_artifacts_in_canopy_layers(self, tmp_path):
        """Bilinear-resampled canopy layers (CC, CH, CBH, CBD) can pick up
        slightly-negative values where reproject smoothed across a nodata
        boundary. None of these are physically meaningful (canopy values
        are non-negative). The repair must clamp them to nodata."""
        from scripts.repair_landfire_nodata import repair, CANONICAL_NODATA

        path = tmp_path / "CC.tif"
        data = np.array(
            [[50, 30, -9998], [-9999, -1, 0], [70, 95, 100]],
            dtype=np.int16,
        )
        self._write(path, data, nodata=-9999.0)

        stats = repair(path)

        with rasterio.open(path) as src:
            out = src.read(1)
            assert src.nodata == CANONICAL_NODATA
            # Both -9998 and -1 are interpolation artifacts -> rewritten
            assert ((out < 0) & (out != CANONICAL_NODATA)).sum() == 0
            # The original valid cells are preserved
            assert out[0, 0] == 50
            assert out[2, 2] == 100
        assert stats["n_neg_artifact_rewritten"] == 2

    def test_repair_does_not_clamp_negatives_in_categorical_layer(self, tmp_path):
        """FBFM40 uses nearest-neighbor resampling so it never has negative
        artifacts — and we shouldn't accidentally drop legitimate values."""
        from scripts.repair_landfire_nodata import repair

        path = tmp_path / "FBFM40.tif"
        # Note: we synthesize a value of -1 here just to verify the categorical
        # branch leaves it alone. Real FBFM40 codes are positive (1-204), so
        # this value won't actually occur in production data.
        data = np.array([[102, -1], [-9999, 99]], dtype=np.int16)
        self._write(path, data, nodata=-9999.0)

        stats = repair(path)

        with rasterio.open(path) as src:
            out = src.read(1)
            # -1 should be preserved (no clamping for categorical FBFM40)
            assert out[0, 1] == -1
        assert stats["n_neg_artifact_rewritten"] == 0

    def test_repair_idempotent_on_clean_file(self, tmp_path):
        """A file that's already canonical should be skipped, not rewritten."""
        from scripts.repair_landfire_nodata import needs_repair

        path = tmp_path / "FBFM40.tif"
        data = np.array([[102, 122], [-9999, 145]], dtype=np.int16)
        self._write(path, data, nodata=-9999.0)

        assert not needs_repair(path)
