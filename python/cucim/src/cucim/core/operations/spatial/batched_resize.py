# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import cupy
import numpy as np

from .._batched_images import ImageBatch, host_array, launch, upload
from .kernel.batched_resize_source import batched_resize_code


@cupy.memoize(for_each_device=True)
def _get_kernel(name):
    module = cupy.RawModule(
        code=batched_resize_code, options=("--std=c++11", "--fmad=false")
    )
    return module.get_function(name)


def _taps(in_sizes, out_size):
    """Pillow's bicubic kernel length for the largest scale factor."""
    scale = max(float(in_sizes.max()) / out_size, 1.0)
    return math.ceil(2.0 * scale) * 2 + 1


def batched_resized_crop(
    images, boxes, size, *, image_index=None, channel_axis=-1
):
    """Crops boxes from a batch of images and resizes each with bicubic.

    Each crop has its own box and source image, and the whole batch takes
    four kernel launches. The resize reproduces Pillow's 8-bit bicubic
    ``Image.resize``, including its antialiasing when downscaling and its
    rounding to uint8 between the horizontal and vertical passes, so the
    result equals torchvision's ``resized_crop`` with bicubic interpolation
    on PIL images, as used by ``RandomResizedCrop``.

    Parameters
    ----------
    images : cupy.ndarray, numpy.ndarray or sequence of them
        uint8 RGB source images. An array must be a batch of shape
        (N, H, W, 3), or (N, 3, H, W) with ``channel_axis=1``. A sequence may
        mix single images and batches of the same image shape; it is read in
        place without concatenation.
    boxes : array-like of int, shape (M, 4)
        ``(top, left, height, width)`` of each crop, which must lie inside its
        source image.
    size : int or tuple of 2 ints
        Output size, as ``side`` or ``(height, width)``.
    image_index : array-like of int, shape (M,), optional
        Source image of each crop. Defaults to crop ``m`` from image ``m``,
        which requires ``M == N``.
    channel_axis : {-1, 1}, optional
        Position of the channel axis in the input batch.

    Returns
    -------
    out : cupy.ndarray or numpy.ndarray
        uint8 crops of shape (M, height, width, 3). A numpy.ndarray is
        returned only when ``images`` is one.

    Notes
    -----
    The kernels run on the current CuPy stream.

    Examples
    --------
    >>> import cupy as cp
    >>> import numpy as np
    >>> from cucim.core.operations.spatial import batched_resized_crop
    >>> images = cp.random.randint(0, 256, (4, 256, 256, 3), dtype=cp.uint8)
    >>> # two crops from each image, e.g. RandomResizedCrop boxes
    >>> boxes = np.array(
    ...     [[0, 0, 256, 256], [10, 20, 100, 150]] * 4, dtype=np.int32
    ... )
    >>> crops = batched_resized_crop(
    ...     images, boxes, 112, image_index=np.repeat(np.arange(4), 2)
    ... )
    >>> crops.shape
    (8, 112, 112, 3)
    """
    batch = ImageBatch(images, channel_axis)
    if isinstance(size, (int, np.integer)):
        out_height = out_width = int(size)
    else:
        out_height, out_width = (int(s) for s in size)
    if out_height <= 0 or out_width <= 0:
        raise ValueError(f"`size` must be positive, got {size}")

    boxes = host_array(boxes, None)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"`boxes` must have shape (M, 4), got {boxes.shape}")
    if boxes.size and not np.issubdtype(boxes.dtype, np.integer):
        raise TypeError(f"`boxes` must be integer, got {boxes.dtype}")
    boxes = np.ascontiguousarray(boxes, dtype=np.int32)
    count = len(boxes)
    if image_index is None:
        if count != batch.count:
            raise ValueError(
                f"{count} boxes for {batch.count} images; pass `image_index`"
            )
        index = np.arange(count, dtype=np.int32)
    else:
        index = host_array(image_index, None)
        if index.shape != (count,):
            raise ValueError(
                f"`image_index` must have shape ({count},), got {index.shape}"
            )
        if count and not np.issubdtype(index.dtype, np.integer):
            raise TypeError(f"`image_index` must be integer, got {index.dtype}")
        if count and (index.min() < 0 or index.max() >= batch.count):
            raise ValueError("`image_index` refers to a missing image")
        index = np.ascontiguousarray(index, dtype=np.int32)

    out = cupy.empty((count, out_height, out_width, 3), dtype=cupy.uint8)
    if count == 0:
        return cupy.asnumpy(out) if batch.to_numpy else out
    top, left, heights, widths = boxes.T
    if (
        np.any(heights < 1)
        or np.any(widths < 1)
        or np.any(top < 0)
        or np.any(left < 0)
        or np.any(top + heights > batch.height)
        or np.any(left + widths > batch.width)
    ):
        raise ValueError(
            "`boxes` must have positive sizes and lie inside the "
            f"{batch.height}x{batch.width} images"
        )

    taps_horizontal = _taps(widths, out_width)
    taps_vertical = _taps(heights, out_height)
    pointers, boxes_gpu, index_gpu = upload(batch.pointers, boxes, index)
    bounds_h = cupy.empty((count, out_width, 2), cupy.int32)
    coeffs_h = cupy.empty((count, out_width, taps_horizontal), cupy.int32)
    bounds_v = cupy.empty((count, out_height, 2), cupy.int32)
    coeffs_v = cupy.empty((count, out_height, taps_vertical), cupy.int32)
    coefficients = _get_kernel("resize_coefficients")
    for axis, out_size, taps, bounds, coeffs in (
        (0, out_width, taps_horizontal, bounds_h, coeffs_h),
        (1, out_height, taps_vertical, bounds_v, coeffs_v),
    ):
        total = count * out_size
        launch(
            coefficients,
            total,
            (
                boxes_gpu,
                np.int32(axis),
                np.int32(out_size),
                np.int32(taps),
                bounds,
                coeffs,
                np.int64(total),
            ),
        )

    max_height = int(heights.max())
    rows = cupy.empty((count, max_height, out_width, 3), cupy.uint8)
    total = count * max_height * out_width
    launch(
        _get_kernel("resize_horizontal"),
        total,
        (
            pointers,
            index_gpu,
            boxes_gpu,
            np.int64(batch.pixel_stride),
            np.int64(batch.channel_stride),
            np.int32(batch.width),
            bounds_h,
            coeffs_h,
            np.int32(taps_horizontal),
            rows,
            np.int32(max_height),
            np.int32(out_width),
            np.int64(total),
        ),
    )
    total = count * out_height * out_width
    launch(
        _get_kernel("resize_vertical"),
        total,
        (
            rows,
            bounds_v,
            coeffs_v,
            np.int32(taps_vertical),
            out,
            np.int32(max_height),
            np.int32(out_height),
            np.int32(out_width),
            np.int64(total),
        ),
    )
    return cupy.asnumpy(out) if batch.to_numpy else out
