#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
#

import os

import pytest

from ...util.io import open_image_cucim


def test_load_non_existing_image():
    with pytest.raises(ValueError, match=r"Cannot open .*"):
        _ = open_image_cucim("/tmp/non_existing_image.tif")


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="requires /proc/self/fd"
)
@pytest.mark.parametrize("content", [b"", b"hello, not a tiff" * 100])
def test_load_invalid_tiff_does_not_leak_file_descriptor(tmp_path, content):
    path = tmp_path / "invalid.tif"
    path.write_bytes(content)

    before = len(os.listdir("/proc/self/fd"))
    for _ in range(10):
        with pytest.raises(ValueError, match=r"Cannot load .*"):
            _ = open_image_cucim(str(path))
    after = len(os.listdir("/proc/self/fd"))

    assert after == before
