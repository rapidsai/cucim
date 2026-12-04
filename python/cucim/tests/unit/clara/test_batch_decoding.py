#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
#
"""
Tests for batch ROI decoding using nvImageCodec v0.7.0+ API.

These tests verify that the ThreadBatchDataLoader + NvImageCodecProcessor
correctly batch-decodes multiple ROI regions from TIFF files.
"""

import numpy as np
import pytest

from ...util.io import open_image_cucim

# Skip if imagecodecs package not available (needed by ImageGenerator utility)
pytest.importorskip("imagecodecs")


class TestBatchDecoding:
    """Test batch decoding functionality."""

    def test_batch_read_multiple_locations(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """Test reading multiple locations in a single call.

        This test verifies that batch decoding produces correct pixel values
        by comparing against single-image decoding results.

        Note on batch decoding path:
        - num_workers >= 1 triggers ThreadBatchDataLoader
        - Internally, NvImageCodecProcessor batches up to 64 ROIs per
          nvimgcodecDecoderDecode() call, regardless of batch_size
        - batch_size controls how many images are yielded per Python iteration
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            # Define multiple locations
            locations = [
                (0, 0),
                (256, 256),
                (512, 512),
                (768, 768),
            ]
            size = (256, 256)
            level = 0

            # First, get reference results using single-image decoding (no batching)
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, level)
                reference_results.append(np.asarray(ref, copy=True))

            # Read with multiple workers (triggers batch decoding path internally)
            # batch_size defaults to 1, so each yielded item is a single 3D image
            # with shape (H, W, C), but internally ROIs are still batch-decoded.
            gen = img.read_region(locations, size, level, num_workers=2)

            # Note: Must copy each result before collecting because the iterator
            # reuses the same underlying buffer for each batch
            results = [np.asarray(r, copy=True) for r in gen]
            assert len(results) == len(locations)

            for i, arr in enumerate(results):
                assert arr.shape == (256, 256, 3), f"Region {i} has wrong shape"
                # Verify batch result matches single-image decoding
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Region {i} batch result differs from single decode",
                )

    def test_batch_read_with_batch_size(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """Test batch reading with explicit batch_size parameter.

        This test verifies:
        1. batch_size controls how many images are yielded per iteration
        2. Pixel values from batch decoding match single-image decoding
        3. batch_size works independently from num_workers
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            locations = [
                (0, 0),
                (128, 128),
                (256, 256),
                (384, 384),
                (512, 512),
                (640, 640),
            ]
            size = (128, 128)
            level = 0
            # Use batch_size=3 (different from num_workers=2) to verify
            # that batch_size parameter works independently
            batch_size = 3

            # Get reference results using single-image decoding (no batching)
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, level)
                reference_results.append(np.asarray(ref, copy=True))

            # When batch_size > 1, each yielded item is a 4D array containing
            # multiple images: shape (batch_size, H, W, C).
            gen = img.read_region(
                locations, size, level, batch_size=batch_size, num_workers=2
            )

            batch_count = 0
            all_results = []
            for batch in gen:
                arr = np.asarray(batch, copy=True)
                # Batch should have shape [batch_size, H, W, C] (4D)
                if batch_count < len(locations) // batch_size:
                    assert arr.shape[0] == batch_size
                # Collect individual images from this batch
                for i in range(arr.shape[0]):
                    all_results.append(arr[i])
                batch_count += 1

            expected_batches = (len(locations) + batch_size - 1) // batch_size
            assert batch_count == expected_batches

            # Verify pixel values match single-image decoding
            assert len(all_results) == len(reference_results)
            for i, arr in enumerate(all_results):
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Region {i} batch result differs from single decode",
                )

    def test_batch_read_with_prefetch(self, testimg_tiff_stripe_4096x4096_256):
        """Test batch reading with prefetch_factor.

        Verifies that prefetch_factor parameter works correctly and
        produces pixel-accurate results matching single-image decoding.
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            locations = [(i * 64, i * 64) for i in range(16)]
            size = (64, 64)
            level = 0

            # Get reference results using single-image decoding
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, level)
                reference_results.append(np.asarray(ref, copy=True))

            gen = img.read_region(
                locations, size, level, num_workers=4, prefetch_factor=4
            )

            results = [np.asarray(r, copy=True) for r in gen]
            assert len(results) == len(locations)

            # Verify pixel values match single-image decoding
            for i, arr in enumerate(results):
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Region {i} with prefetch differs from single decode",
                )

    def test_batch_read_shuffle(self, testimg_tiff_stripe_4096x4096_256):
        """Test batch reading with shuffle enabled."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            locations = [(i * 100, i * 100) for i in range(10)]
            size = (100, 100)
            level = 0

            # Read without shuffle
            gen1 = img.read_region(
                locations.copy(), size, level, num_workers=2, shuffle=False
            )
            results1 = [np.asarray(r, copy=True) for r in gen1]

            # Read with shuffle
            gen2 = img.read_region(
                locations.copy(),
                size,
                level,
                num_workers=2,
                shuffle=True,
                seed=42,
            )
            results2 = [np.asarray(r, copy=True) for r in gen2]

            assert len(results1) == len(results2)

            # Verify shuffle changed the order (at least one element differs)
            has_different_order = False
            for i in range(len(results1)):
                if not np.array_equal(results1[i], results2[i]):
                    has_different_order = True
                    break
            assert has_different_order, "Shuffle should change element order"

            # Verify all elements are preserved (valid permutation)
            # Each element from results1 should exist in results2
            for r1 in results1:
                found = any(np.array_equal(r1, r2) for r2 in results2)
                assert found, "Shuffle should preserve all elements"

    def test_batch_read_shuffle_seed_reproducibility(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """Test that same seed produces same shuffle order."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            locations = [(i * 100, i * 100) for i in range(10)]
            size = (100, 100)
            level = 0
            seed = 12345

            # First shuffle with seed
            gen1 = img.read_region(
                locations.copy(),
                size,
                level,
                num_workers=2,
                shuffle=True,
                seed=seed,
            )
            results1 = [np.asarray(r, copy=True) for r in gen1]

            # Second shuffle with same seed
            gen2 = img.read_region(
                locations.copy(),
                size,
                level,
                num_workers=2,
                shuffle=True,
                seed=seed,
            )
            results2 = [np.asarray(r, copy=True) for r in gen2]

            # Same seed should produce identical order
            assert len(results1) == len(results2)
            for i in range(len(results1)):
                np.testing.assert_array_equal(
                    results1[i],
                    results2[i],
                    err_msg=f"Same seed should produce same order at index {i}",
                )

    def test_batch_read_drop_last(self, testimg_tiff_stripe_4096x4096_256):
        """Test batch reading with drop_last=True.

        Verifies that drop_last correctly excludes incomplete batches
        and that the included batches have correct pixel values.
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            # 5 locations with batch_size=2 should give 2 batches (drop last 1)
            locations = [(i * 100, i * 100) for i in range(5)]
            size = (100, 100)
            level = 0
            batch_size = 2

            # Get reference results using single-image decoding
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, level)
                reference_results.append(np.asarray(ref, copy=True))

            # With drop_last=True
            gen = img.read_region(
                locations,
                size,
                level,
                batch_size=batch_size,
                num_workers=2,
                drop_last=True,
            )

            all_results = []
            for batch in gen:
                arr = np.asarray(batch, copy=True)
                for i in range(arr.shape[0]):
                    all_results.append(arr[i])

            # With drop_last, we should have floor(5/2) * 2 = 4 images
            assert len(all_results) == 4

            # Verify pixel values match single-image decoding for included images
            for i, arr in enumerate(all_results):
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Region {i} with drop_last differs from single decode",
                )

    def test_batch_read_boundary_regions(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """Test batch reading regions at image boundaries."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            width, height = img.size("XY")

            # Regions at corners and edges
            locations = [
                (0, 0),  # top-left
                (width - 256, 0),  # top-right
                (0, height - 256),  # bottom-left
                (width - 256, height - 256),  # bottom-right
            ]
            size = (256, 256)
            level = 0

            gen = img.read_region(locations, size, level, num_workers=2)
            results = list(gen)

            assert len(results) == len(locations)
            for r in results:
                arr = np.asarray(r)
                assert arr.shape == (256, 256, 3)

    @pytest.mark.parametrize("batch_size", [1, 3])
    def test_batch_read_regions_outside_image(
        self, testimg_tiff_stripe_4096x4096_256, batch_size
    ):
        """Regions partially or fully outside the image decode in a batch.

        The batch result must match single-region reads, and pixels outside
        the image must hold the background value (0 for generic TIFF).
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            width, height = img.size("XY")
            size = (256, 256)
            locations = [
                (100, 100),  # inside
                (-128, -64),  # partial, negative origin
                (width - 128, 100),  # partial, right edge
                (100, height - 32),  # partial, bottom edge
                (-1000, -1000),  # fully outside, negative origin
                (width + 10, height + 10),  # fully outside, past the end
            ]
            reference_results = [
                np.asarray(img.read_region(loc, size, 0), copy=True)
                for loc in locations
            ]

            gen = img.read_region(
                locations, size, 0, batch_size=batch_size, num_workers=2
            )
            results = []
            for batch in gen:
                arr = np.asarray(batch, copy=True)
                results.extend(arr if batch_size > 1 else [arr])

            assert len(results) == len(locations)
            for i, (arr, ref) in enumerate(zip(results, reference_results)):
                np.testing.assert_array_equal(
                    arr,
                    ref,
                    err_msg=f"Region {i} batch result differs from single decode",
                )
            np.testing.assert_array_equal(results[1][:64], 0)
            np.testing.assert_array_equal(results[1][:, :128], 0)
            np.testing.assert_array_equal(results[2][:, 128:], 0)
            np.testing.assert_array_equal(results[3][32:], 0)
            np.testing.assert_array_equal(results[4], 0)
            np.testing.assert_array_equal(results[5], 0)

    def test_batch_read_all_regions_outside_image(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """A batch whose regions are all outside the image is background."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            width, height = img.size("XY")
            locations = [(-500, -500), (width, 0), (0, height)]
            gen = img.read_region(
                locations, (64, 64), 0, batch_size=3, num_workers=2
            )
            results = [np.asarray(b, copy=True) for b in gen]
            assert len(results) == 1
            assert results[0].shape == (3, 64, 64, 3)
            np.testing.assert_array_equal(results[0], 0)

    def test_batch_read_multiresolution(
        self, testimg_tiff_stripe_4096x4096_256
    ):
        """Test batch reading at different resolution levels.

        Verifies that batch decoding produces correct pixel values
        at each resolution level by comparing with single-image decoding.
        """
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            level_count = img.resolutions["level_count"]

            for level in range(min(3, level_count)):
                locations = [(i * 50, i * 50) for i in range(4)]
                size = (128, 128)

                # Get reference results using single-image decoding
                reference_results = []
                for loc in locations:
                    ref = img.read_region(loc, size, level)
                    reference_results.append(np.asarray(ref, copy=True))

                gen = img.read_region(locations, size, level, num_workers=2)
                results = [np.asarray(r, copy=True) for r in gen]

                assert len(results) == len(locations), (
                    f"Failed at level {level}"
                )

                # Verify pixel values match single-image decoding
                for i, arr in enumerate(results):
                    np.testing.assert_array_equal(
                        arr,
                        reference_results[i],
                        err_msg=f"Level {level} region {i} differs from single decode",
                    )


class TestBatchDecodingCUDA:
    """Test batch decoding with CUDA output.

    Note: nvImageCodec (via nvTIFF/nvJPEG) supports GPU-accelerated decoding
    for multiple compression types including JPEG, Deflate, LZW, and JPEG2000.
    These tests use JPEG-compressed TIFFs as a representative example.
    """

    @pytest.fixture(autouse=True)
    def check_cuda(self):
        """Skip if CUDA not available."""
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("No CUDA device available")
        except ImportError:
            pytest.skip("CuPy not installed")

    def test_batch_read_cuda_output(
        self, testimg_tiff_stripe_4096x4096_256_jpeg
    ):
        """Test batch reading with CUDA output device.

        Uses JPEG-compressed TIFF for testing GPU-accelerated decoding.
        """
        import cupy as cp

        with open_image_cucim(testimg_tiff_stripe_4096x4096_256_jpeg) as img:
            locations = [
                (0, 0),
                (256, 256),
                (512, 512),
            ]
            size = (256, 256)
            level = 0

            gen = img.read_region(
                locations, size, level, num_workers=2, device="cuda"
            )

            for result in gen:
                # Should have CUDA array interface
                assert hasattr(result, "__cuda_array_interface__")
                arr = cp.asarray(result)
                assert arr.shape == (256, 256, 3)
                # Verify data on GPU
                assert arr.device.id >= 0

    def test_batch_read_cuda_memory_cleanup(
        self, testimg_tiff_stripe_4096x4096_256_jpeg
    ):
        """Test that CUDA memory is properly cleaned up after batch read.

        Uses JPEG-compressed TIFF for testing GPU memory management.
        """
        import cupy as cp

        # Get initial memory usage
        mempool = cp.get_default_memory_pool()
        mempool.free_all_blocks()
        initial_used = mempool.used_bytes()

        with open_image_cucim(testimg_tiff_stripe_4096x4096_256_jpeg) as img:
            locations = [(i * 100, i * 100) for i in range(10)]
            size = (256, 256)

            for _ in range(5):
                gen = img.read_region(
                    locations, size, 0, num_workers=2, device="cuda"
                )
                for result in gen:
                    _ = cp.asarray(result)

                # Free memory after each iteration
                mempool.free_all_blocks()

        # Memory should be back to initial level (within tolerance)
        mempool.free_all_blocks()
        final_used = mempool.used_bytes()
        # Allow some overhead (1MB)
        assert final_used - initial_used < 1024 * 1024


class TestBatchDecodingScaling:
    """Scalability tests for batch decoding with varying parameters.

    Note: These are correctness tests that verify batch decoding works
    with different configurations, not performance benchmarks.
    """

    @pytest.mark.parametrize("num_locations", [1, 4, 16, 64])
    def test_scaling_with_locations(
        self, testimg_tiff_stripe_4096x4096_256, num_locations
    ):
        """Test that batch decoding works with varying number of locations."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            width, height = img.size("XY")

            # Generate random locations within bounds
            np.random.seed(42)
            locations = [
                (
                    np.random.randint(0, max(1, width - 128)),
                    np.random.randint(0, max(1, height - 128)),
                )
                for _ in range(num_locations)
            ]
            size = (128, 128)

            # Get reference results using single-image decoding
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, 0)
                reference_results.append(np.asarray(ref).copy())

            gen = img.read_region(
                locations, size, 0, num_workers=min(4, num_locations)
            )
            results = [np.asarray(r, copy=True) for r in gen]

            assert len(results) == num_locations

            # Verify batch results match single-image decoding
            for i, arr in enumerate(results):
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Location {i} batch result differs from single decode",
                )

    @pytest.mark.parametrize("num_workers", [1, 2, 4, 8])
    def test_scaling_with_workers(
        self, testimg_tiff_stripe_4096x4096_256, num_workers
    ):
        """Test batch decoding with different worker counts."""
        with open_image_cucim(testimg_tiff_stripe_4096x4096_256) as img:
            locations = [(i * 64, i * 64) for i in range(32)]
            size = (64, 64)

            # Get reference results using single-image decoding
            reference_results = []
            for loc in locations:
                ref = img.read_region(loc, size, 0)
                reference_results.append(np.asarray(ref).copy())

            gen = img.read_region(locations, size, 0, num_workers=num_workers)
            results = [np.asarray(r).copy() for r in gen]

            assert len(results) == len(locations)

            # Verify batch results match single-image decoding
            for i, arr in enumerate(results):
                np.testing.assert_array_equal(
                    arr,
                    reference_results[i],
                    err_msg=f"Location {i} batch result differs from single decode",
                )


APERIO_LIKE_WIDTH = 1000
APERIO_LIKE_HEIGHT = 700


@pytest.fixture(scope="module")
def aperio_like_tiff(tmp_path_factory):
    import tifffile

    path = tmp_path_factory.mktemp("aperio") / "aperio_like.svs"
    image = np.full(
        (APERIO_LIKE_HEIGHT, APERIO_LIKE_WIDTH, 3), 64, dtype=np.uint8
    )
    tifffile.imwrite(
        path,
        image,
        tile=(256, 256),
        photometric="rgb",
        compression="zlib",
        description=(
            "Aperio Image Library v12.0.0\n"
            f"{APERIO_LIKE_WIDTH}x{APERIO_LIKE_HEIGHT} -> "
            f"{APERIO_LIKE_WIDTH}x{APERIO_LIKE_HEIGHT} - |AppMag = 20|MPP = 0.5"
        ),
        metadata=None,
    )
    return str(path)


class TestOutOfImageBackground:
    """Pixels outside the image use the format's background value.

    Aperio SVS uses white (255) as background, unlike generic TIFF (0).
    """

    WIDTH = APERIO_LIKE_WIDTH
    HEIGHT = APERIO_LIKE_HEIGHT

    def _to_numpy(self, arr, device):
        if device == "cuda":
            import cupy as cp

            return cp.asnumpy(cp.asarray(arr))
        return np.asarray(arr, copy=True)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_out_of_image_pixels_are_background(
        self, aperio_like_tiff, device, num_workers
    ):
        if device == "cuda":
            cp = pytest.importorskip("cupy")
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("No CUDA device available")

        size = (128, 128)
        locations = [
            (-64, -32),  # partial, negative origin
            (self.WIDTH - 64, 0),  # partial, right edge
            (0, self.HEIGHT - 16),  # partial, bottom edge
            (-500, -500),  # fully outside, negative origin
            (self.WIDTH + 1, self.HEIGHT + 1),  # fully outside, past the end
        ]
        with open_image_cucim(aperio_like_tiff) as img:
            assert img.size("XY") == [self.WIDTH, self.HEIGHT]
            if num_workers == 0:
                results = [
                    self._to_numpy(
                        img.read_region(loc, size, 0, device=device), device
                    )
                    for loc in locations
                ]
            else:
                gen = img.read_region(
                    locations,
                    size,
                    0,
                    num_workers=num_workers,
                    device=device,
                )
                results = [self._to_numpy(r, device) for r in gen]

        assert len(results) == len(locations)
        neg, right, bottom, outside_neg, outside_pos = results

        np.testing.assert_array_equal(neg[:32], 255)
        np.testing.assert_array_equal(neg[:, :64], 255)
        np.testing.assert_array_equal(neg[32:, 64:], 64)
        np.testing.assert_array_equal(right[:, 64:], 255)
        np.testing.assert_array_equal(right[:, :64], 64)
        np.testing.assert_array_equal(bottom[16:], 255)
        np.testing.assert_array_equal(bottom[:16], 64)
        np.testing.assert_array_equal(outside_neg, 255)
        np.testing.assert_array_equal(outside_pos, 255)
