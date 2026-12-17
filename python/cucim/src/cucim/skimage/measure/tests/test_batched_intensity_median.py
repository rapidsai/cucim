# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pytest

from cucim.skimage.measure import regionprops_table


@pytest.mark.parametrize("batch_processing", [False, True])
def test_intensity_median_public_api(batch_processing):
    # Label 1 has three pixels; label 2 has four. Label 0 is ignored.
    labels = cp.array([[1, 1, 0, 2], [1, 2, 2, 2]], dtype=cp.int32)
    image = cp.array([[8, 2, 90, 2], [9, 6, 10, 20]], dtype=cp.uint8)
    table = regionprops_table(
        labels,
        intensity_image=image,
        properties=("label", "intensity_median"),
        batch_processing=batch_processing,
        copy_output_to_host=True,
    )
    np.testing.assert_array_equal(table["label"], [1, 2])
    np.testing.assert_array_equal(table["intensity_median"], [8, 8])


def test_batched_intensity_median_rgb_sparse_and_nan():
    labels = cp.array([[1, 0, 3], [1, 3, 3]], dtype=cp.int32)
    image = cp.array([[8, 90, 10], [2, 20, 30]], dtype=cp.float32)
    rgb = cp.stack((image, image + 1, image + 2), axis=-1)
    rgb[0, 0, 1] = cp.nan
    table = regionprops_table(
        labels.T,
        intensity_image=rgb.transpose(1, 0, 2),
        properties=("label", "intensity_median"),
        batch_processing=True,
        copy_output_to_host=True,
    )
    np.testing.assert_array_equal(table["label"], [1, 2, 3])
    np.testing.assert_allclose(
        table["intensity_median-0"], [5, np.nan, 20], equal_nan=True
    )
    np.testing.assert_allclose(
        table["intensity_median-1"], [np.nan, np.nan, 21], equal_nan=True
    )
    np.testing.assert_allclose(
        table["intensity_median-2"], [7, np.nan, 22], equal_nan=True
    )
