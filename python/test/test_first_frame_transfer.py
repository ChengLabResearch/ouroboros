"""Decode the volume server's single-page output with the host TIFF library."""

from pathlib import Path
import shutil
import subprocess
import struct

import numpy as np
import pytest
import tifffile


PROCESSES = Path(__file__).resolve().parents[2] / "resources" / "processes"


@pytest.mark.skipif(shutil.which("node") is None, reason="desktop volume server requires Node")
@pytest.mark.parametrize("byteorder,bigtiff,tiled", [("<", False, False), (">", True, True)])
def test_first_page_transfer(tmp_path, byteorder, bigtiff, tiled):
    source, output = tmp_path / "stack.tif", tmp_path / "page.tif"
    pixels = np.arange(3 * 32 * 32 * 3, dtype=np.uint16).reshape(3, 32, 32, 3)
    layout = {"tile": (16, 16)} if tiled else {"rowsperstrip": 4}
    tifffile.imwrite(source, pixels, photometric="rgb", byteorder=byteorder,
                     bigtiff=bigtiff, compression="deflate", **layout)
    if not bigtiff:
        # A valid classic TIFF may put its first directory after all the pixels.
        # Copying a prefix through this directory would transfer the entire stack.
        with source.open("r+b") as file:
            file.seek(4)
            original = struct.unpack("<I", file.read(4))[0]
            file.seek(original)
            count = struct.unpack("<H", file.read(2))[0]
            file.seek(original)
            directory = file.read(2 + 12 * count + 4)
            end = file.seek(0, 2)
            file.write(directory)
            file.seek(4)
            file.write(struct.pack("<I", end))
    subprocess.run([
        "node", "--input-type=module", "-e",
        "import {copyFirstTiffPage} from './first-tiff-page.mjs'; "
        "await copyFirstTiffPage(process.argv[1], process.argv[2])",
        str(source), str(output),
    ], cwd=PROCESSES, check=True)
    with tifffile.TiffFile(output) as frame, tifffile.TiffFile(source) as stack:
        assert len(frame.pages) == 1
        assert len(stack.pages) == len(pixels)
        assert frame.pages[0].compression == stack.pages[0].compression
        np.testing.assert_array_equal(frame.pages[0].asarray(), stack.pages[0].asarray())
    assert output.stat().st_size < source.stat().st_size
