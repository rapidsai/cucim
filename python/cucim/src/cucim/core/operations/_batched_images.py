# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the batched kernels in color and spatial."""

from collections.abc import Sequence

import cupy
import numpy as np

BLOCK_SIZE = 256
NULL = np.uint64(0)


def launch(kernel, total, args):
    """Launches one thread per work item."""
    if total == 0:
        return
    blocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
    kernel((blocks,), (BLOCK_SIZE,), args)


def upload(*arrays):
    """Copies small host arrays to the device in a single transfer."""
    offsets, size = [], 0
    for array in arrays:
        size = -(-size // 8) * 8
        offsets.append(size)
        size += array.nbytes
    buffer = np.empty(size, dtype=np.uint8)
    for offset, array in zip(offsets, arrays):
        buffer[offset : offset + array.nbytes] = array.reshape(-1).view(
            np.uint8
        )
    device = cupy.asarray(buffer)
    return [
        device[offset : offset + array.nbytes]
        .view(array.dtype)
        .reshape(array.shape)
        for offset, array in zip(offsets, arrays)
    ]


def host_array(value, dtype):
    if isinstance(value, cupy.ndarray):
        value = value.get()
    return np.asarray(value, dtype=dtype)


def per_image(value, count, name, dtype):
    array = host_array(value, dtype)
    if array.ndim == 0:
        return np.full(count, array, dtype=dtype)
    if array.shape != (count,):
        raise ValueError(
            f"`{name}` must be a scalar or have shape ({count},), "
            f"got shape {array.shape}"
        )
    return array


class ImageBatch:
    """Device pointers to N equally shaped uint8 RGB images."""

    def __init__(self, images, channel_axis):
        if channel_axis in (-1, 3):
            channels_last = True
        elif channel_axis == 1:
            channels_last = False
        else:
            raise ValueError(
                f"channel_axis must be -1, 3 or 1, got {channel_axis}"
            )
        self.to_numpy = isinstance(images, np.ndarray)
        if isinstance(images, (np.ndarray, cupy.ndarray)):
            if images.ndim != 4:
                raise ValueError(
                    "Expected a 4-dimensional image batch, got "
                    f"{images.ndim} dimensions"
                )
            groups = [images]
        elif isinstance(images, Sequence) and len(images) > 0:
            groups = list(images)
        else:
            raise TypeError(
                "images must be a cupy.ndarray, numpy.ndarray or a non-empty "
                "sequence of them"
            )

        # Keep the contiguous arrays referenced until the kernels are queued.
        self.arrays = []
        for group in groups:
            if isinstance(group, np.ndarray):
                group = cupy.asarray(group)
            elif not isinstance(group, cupy.ndarray):
                raise TypeError(
                    "images must be cupy.ndarray or numpy.ndarray, got "
                    f"{type(group).__name__}"
                )
            if group.dtype != cupy.uint8:
                raise TypeError(f"images must be uint8, got {group.dtype}")
            if group.ndim == 3:
                group = group[cupy.newaxis]
            if group.ndim != 4:
                raise ValueError(
                    "Expected images of 3 (one image) or 4 (a batch) "
                    f"dimensions, got {group.ndim}"
                )
            self.arrays.append(cupy.ascontiguousarray(group))

        self.image_shape = self.arrays[0].shape[1:]
        if any(a.shape[1:] != self.image_shape for a in self.arrays):
            raise ValueError("All images must have the same shape")
        if channels_last:
            self.height, self.width, channels = self.image_shape
        else:
            channels, self.height, self.width = self.image_shape
        if channels != 3:
            raise ValueError(f"Expected 3 color channels, got {channels}")
        self.count = sum(len(a) for a in self.arrays)
        self.area = self.height * self.width
        if channels_last:
            self.pixel_stride, self.channel_stride = 3, 1
        else:
            self.pixel_stride, self.channel_stride = 1, self.area
        image_bytes = np.uint64(3 * self.area)
        pointers = [
            np.uint64(a.data.ptr)
            + np.arange(len(a), dtype=np.uint64) * image_bytes
            for a in self.arrays
        ]
        self.pointers = np.concatenate(pointers)
