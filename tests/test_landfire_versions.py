"""Tests for the LANDFIRE LF2016 Remap download wiring.

The pipeline uses a single fuels vintage (LF2016 Remap, code 200) so the
landscape matches the era of the historical-weather hindcasts. These tests
pin the URL/products and verify the nested-zip extraction layout.
"""

import sys
import zipfile
from pathlib import Path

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
