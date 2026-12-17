"""Experimental batched median for real-valued intensity images."""

import cupy as cp

_fill = cp.ElementwiseKernel(
    "raw L labels, raw T image, raw int64 offsets, int64 channels",
    "raw uint64 tickets, raw T packed",
    r"""
    const L label = labels[i];
    if (label > 0) {
        const auto group = static_cast<long long>(label) - 1;
        const auto ticket = atomicAdd(
            reinterpret_cast<unsigned long long*>(&tickets[group]), 1ULL
        );
        const auto slot = offsets[group] + ticket;
        for (long long c = 0; c < channels; ++c) {
            packed[slot * channels + c] = image[i * channels + c];
        }
    }
    """,
    "cucim_experimental_fill_median",
)


def regionprops_intensity_median(labels, image, counts):
    """Return a dense per-label array, using NaN for absent label IDs."""
    spatial_ndim = labels.ndim
    multichannel = image.ndim == spatial_ndim + 1
    if not (
        image.shape == labels.shape
        or (multichannel and image.shape[:-1] == labels.shape)
    ):
        raise ValueError("Intensity image and label map must match spatially")
    if image.dtype.kind not in "buif":
        raise NotImplementedError(
            "Experimental median needs real-valued pixels"
        )
    channels = image.shape[-1] if multichannel else 1
    dtype = image.dtype if image.dtype.kind == "f" else cp.float64
    output = cp.full((counts.size, channels), cp.nan, dtype=dtype)

    counts = counts.astype(cp.int64, copy=False)
    offsets = cp.empty(counts.size + 1, dtype=cp.int64)
    offsets[0] = 0
    cp.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1].item())

    if total and channels:
        tickets = cp.zeros(counts.size, dtype=cp.uint64)
        packed = cp.empty((total, channels), dtype=image.dtype)
        _fill(
            cp.ascontiguousarray(labels).ravel(),
            cp.ascontiguousarray(image).ravel(),
            offsets,
            cp.int64(channels),
            tickets,
            packed.ravel(),
            size=labels.size,
        )
        positions = cp.arange(total, dtype=cp.int64)
        groups = cp.searchsorted(offsets[1:], positions, side="right")

        present = cp.flatnonzero(counts)
        starts = offsets[present]
        sizes = counts[present]
        lo = starts + (sizes - 1) // 2
        hi = starts + sizes // 2
        ends = starts + sizes - 1

        for c in range(channels):
            values = packed[:, c]
            # Promote half precision for sorting without changing its order.
            keys = (
                values.astype(cp.float32)
                if values.dtype == cp.float16
                else values
            )
            by_value = cp.argsort(keys)
            by_group = cp.argsort(groups[by_value])
            ordered = values[by_value[by_group]]
            lower, upper = ordered[lo], ordered[hi]
            midpoint = cp.stack((lower, upper)).mean(axis=0)
            medians = cp.where(lo == hi, lower, midpoint)
            if image.dtype.kind == "f":
                # NaNs sort last. A NaN anywhere in a group makes its median NaN.
                medians = cp.where(cp.isnan(ordered[ends]), cp.nan, medians)
            output[present, c] = medians
    return output if multichannel else output[:, 0]
