# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy
import numpy as np
import pytest
from PIL import Image

from cucim.core.operations.spatial import batched_resized_crop


def make_images(count, height=64, width=80, seed=0):
    """Noise alternating with smooth images, whose edges show resize errors."""
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, (count, height, width, 3), dtype=np.uint8)
    steps = rng.integers(-20, 21, (count // 2, height, width, 3))
    images[1::2] = np.clip(np.cumsum(steps, axis=2), 0, 255)
    return images


def random_boxes(count, height, width, seed):
    rng = np.random.default_rng(seed)
    h = rng.integers(1, height + 1, count)
    w = rng.integers(1, width + 1, count)
    top = rng.integers(0, height - h + 1)
    left = rng.integers(0, width - w + 1)
    edge_cases = [
        (0, 0, height, width),
        (0, 0, 1, 1),
        (0, width - 1, height, 1),
        (height - 5, 3, 5, 40),
    ]
    boxes = np.concatenate([np.stack([top, left, h, w], axis=1), edge_cases])
    return boxes.astype(np.int32)


def pillow_resized_crop(image, box, out_height, out_width):
    top, left, h, w = (int(v) for v in box)
    crop = Image.fromarray(image).crop((left, top, left + w, top + h))
    return np.asarray(crop.resize((out_width, out_height), Image.BICUBIC))


@pytest.mark.parametrize("size", [16, 40, 80, (33, 57), (64, 80)])
def test_matches_pillow(size):
    images = make_images(6)
    boxes = random_boxes(60, 64, 80, seed=1)
    index = np.arange(len(boxes)) % len(images)
    out = batched_resized_crop(
        cupy.asarray(images), boxes, size, image_index=index
    )
    out_height, out_width = (size, size) if isinstance(size, int) else size
    expected = [
        pillow_resized_crop(images[n], box, out_height, out_width)
        for n, box in zip(index, boxes)
    ]
    np.testing.assert_array_equal(out.get(), np.stack(expected))


def test_matches_torchvision_resized_crop():
    tf = pytest.importorskip("torchvision.transforms.functional")
    from torchvision.transforms import InterpolationMode

    images = make_images(4, seed=2)
    boxes = random_boxes(20, 64, 80, seed=3)
    index = np.arange(len(boxes)) % len(images)
    out = batched_resized_crop(images, boxes, 32, image_index=index)
    expected = [
        np.asarray(
            tf.resized_crop(
                Image.fromarray(images[n]),
                *(int(v) for v in box),
                [32, 32],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
        for n, box in zip(index, boxes)
    ]
    np.testing.assert_array_equal(out, np.stack(expected))


def test_layouts_and_inputs_agree():
    images = make_images(4, seed=4)
    boxes = random_boxes(0, 64, 80, seed=5)
    expected = batched_resized_crop(cupy.asarray(images), boxes, 24).get()

    channels_first = np.ascontiguousarray(images.transpose(0, 3, 1, 2))
    out = batched_resized_crop(channels_first, boxes, 24, channel_axis=1)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, expected)

    pieces = [
        cupy.asarray(images[:1]),
        cupy.asarray(images[1]),
        cupy.asarray(images[2:]),
    ]
    out = batched_resized_crop(pieces, boxes, 24)
    np.testing.assert_array_equal(out.get(), expected)


def test_nondefault_stream():
    images = cupy.asarray(make_images(4, seed=6))
    boxes = random_boxes(12, 64, 80, seed=7)
    index = np.arange(len(boxes)) % 4
    expected = batched_resized_crop(images, boxes, 48, image_index=index)
    with cupy.cuda.Stream(non_blocking=True) as stream:
        out = batched_resized_crop(images, boxes, 48, image_index=index)
        stream.synchronize()
    cupy.testing.assert_array_equal(out, expected)


def test_empty_boxes():
    images = cupy.zeros((2, 8, 8, 3), cupy.uint8)
    boxes = np.empty((0, 4), np.int32)
    out = batched_resized_crop(images, boxes, 4, image_index=[])
    assert out.shape == (0, 4, 4, 3)


@pytest.mark.parametrize(
    "boxes, kwargs, error",
    [
        ([[0, 0, 9, 8]], {}, ValueError),
        ([[0, 0, 8, 0]], {}, ValueError),
        ([[-1, 0, 4, 4]], {}, ValueError),
        ([[0, 5, 4, 4]], {}, ValueError),
        ([[0, 0, 4, 4]] * 2, {}, ValueError),
        ([[0, 0, 4, 4]], dict(image_index=[1]), ValueError),
        ([[0.0, 0.0, 4.0, 4.0]], {}, TypeError),
        ([0, 0, 4, 4], {}, ValueError),
        ([[0, 0, 4, 4]], dict(size=0), ValueError),
    ],
)
def test_rejects_invalid_parameters(boxes, kwargs, error):
    images = cupy.zeros((1, 8, 8, 3), cupy.uint8)
    size = kwargs.pop("size", 4)
    with pytest.raises(error):
        batched_resized_crop(images, boxes, size, **kwargs)
