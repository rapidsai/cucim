# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import cupy as cp

from ._regionprops_gpu_utils import (
    _check_intensity_image_shape,
    _get_count_dtype,
    _get_label_run_loop,
    _includes,
    _warp_includes,
)

__all__ = [
    "regionprops_intensity_mean",
    "regionprops_intensity_min_max",
    "regionprops_intensity_std",
]

# Store information on which other properties a given property depends on
# This information will be used by `regionprops_dict` to make sure that when
# a particular property is requested any dependent properties are computed
# first.
intensity_deps = dict()
intensity_deps["intensity_min"] = []
intensity_deps["intensity_max"] = []
intensity_deps["intensity_mean"] = ["num_pixels"]
intensity_deps["intensity_std"] = ["num_pixels"]


def _image_value(num_channels):
    """Expression of channel c of the intensity at pixel ii.

    A single-channel image is read through `img_value`, set by
    get_intensity_measure_kernel.
    """
    if num_channels == 1:
        return lambda c: "img_value"
    return lambda c: f"img[{num_channels}*ii + {c}]"


def _get_img_sums_code(
    c_sum_type,
    num_channels=1,
    compute_num_pixels=True,
    compute_sum=True,
    compute_sum_sq=False,
    check_extreme=False,
):
    """
    Notes
    -----
    Variables created (per run of a label):

        - num_pixels : the number of pixels in the run
        - img_sum{c}, img_sum_sq{c} : sums of the intensities of channel c
            and of their squares
        - extreme_seen : (if `check_extreme`) whether a finite value of
            magnitude above 2**480 or nonzero below 2**-480 was seen; such a
            value sets the output flag ``extreme[0]`` with an atomic (see
            `_STD_SCALE_EXPONENT`)

    Output variables written to:

        - counts : shape (max_label,)
        - sums : shape (max_label, num_channels)
        - sumsqs : shape (max_label, num_channels)
    """
    source_pre = ""
    source_start = ""
    source_operation = ""
    source_flush = ""
    reduce = []
    if compute_num_pixels:
        reduce.append(("num_pixels", "sum"))
        source_pre += """
    uint32_t num_pixels;"""
        source_start += """
          num_pixels = 0;"""
        source_operation += """
          num_pixels += 1;"""
        source_flush += """
          atomicAdd(&counts[lab - 1], num_pixels);"""
    if compute_sum or compute_sum_sq:
        source_pre += f"""
    {c_sum_type} v;"""
    # op uses external variables:
    #     ii : index into labels array
    # flush uses external variables:
    #     lab : label value of the run
    image_value = _image_value(num_channels)
    nc = f"{num_channels}*" if num_channels > 1 else ""
    for c in range(num_channels):
        if compute_sum or compute_sum_sq:
            source_operation += f"""
          v = static_cast<{c_sum_type}>({image_value(c)});"""
        if compute_sum:
            reduce.append((f"img_sum{c}", "sum"))
            source_pre += f"""
    {c_sum_type} img_sum{c};"""
            source_start += f"""
          img_sum{c} = 0;"""
            source_operation += f"""
          img_sum{c} += v;"""
            source_flush += f"""
          atomicAdd(&sums[{nc}(lab - 1) + {c}], img_sum{c});"""
        if check_extreme:
            e = _STD_SCALE_EXPONENT
            # integer test of the exponent field (FP64 instructions are slow
            # on many GPUs): biased exponent outside [1023 - e, 1023 + e],
            # excluding zero (all bits 0 but the sign) and inf/NaN (0x7ff)
            source_operation += f"""
          {{
            unsigned long long bits = __double_as_longlong(
                static_cast<double>(v));
            unsigned int ex = static_cast<unsigned int>(bits >> 52) & 0x7ffu;
            if (ex - {1023 - e}u > {2 * e}u && ex != 0x7ffu
                && (bits << 1) != 0ull) {{
              extreme_seen = 1u;
            }}
          }}"""
        if compute_sum_sq:
            reduce.append((f"img_sum_sq{c}", "sum"))
            source_pre += f"""
    {c_sum_type} img_sum_sq{c};"""
            source_start += f"""
          img_sum_sq{c} = 0;"""
            source_operation += f"""
          img_sum_sq{c} += v * v;"""
            source_flush += f"""
          atomicAdd(&sumsqs[{nc}(lab - 1) + {c}], img_sum_sq{c});"""
    if check_extreme:
        # combined across the warp like the sums, so that the flags of lanes
        # that do not flush their last run are kept
        reduce.append(("extreme_seen", "max"))
        source_pre += """
    unsigned int extreme_seen;"""
        source_start += """
          extreme_seen = 0u;"""
        source_flush += """
          if (extreme_seen) atomicOr(&extreme[0], 1u);"""
    return source_pre, source_start, source_operation, source_flush, reduce


def _get_centered_sums_code(num_channels=1, integer_anchor=False, scaled=False):
    """Code of the second pass of the standard deviation.

    Accumulates, per run of a label, the sum of the deviations from the
    region's anchor (a value near its mean) and the sum of their squares (in
    double precision).

    For integer images (`integer_anchor`), the anchor is an integer of the
    image's 64-bit type and each deviation is computed exactly as an unsigned
    difference before the conversion to double, so differences of large
    integers keep their low digits. For floating-point images, if `scaled`,
    each value is multiplied by the region's power of two `inv` (1 unless its
    values could overflow or underflow when squared), which is exact.

    Output variables written to:

        - dsums : shape (max_label, num_channels)
        - dsqs : shape (max_label, num_channels)
    """
    source_pre = """
    double dv;"""
    source_start = ""
    source_operation = ""
    source_flush = ""
    reduce = []
    image_value = _image_value(num_channels)
    nc = f"{num_channels}*" if num_channels > 1 else ""
    for c in range(num_channels):
        reduce.append((f"d_sum{c}", "sum"))
        reduce.append((f"d_sq{c}", "sum"))
        if integer_anchor:
            source_pre += f"""
    A m{c};
    double d_sum{c}, d_sq{c};"""
            # the first run of a warp can be background (lab == 0)
            source_start += f"""
          m{c} = lab != 0 ? anchors[{nc}(lab - 1) + {c}] : A(0);
          d_sum{c} = 0;
          d_sq{c} = 0;"""
            source_operation += f"""
          {{
            A xv = static_cast<A>({image_value(c)});
            dv = xv >= m{c}
                ? static_cast<double>(static_cast<unsigned long long>(xv)
                                      - static_cast<unsigned long long>(m{c}))
                : -static_cast<double>(static_cast<unsigned long long>(m{c})
                                       - static_cast<unsigned long long>(xv));
          }}
          d_sum{c} += dv;
          d_sq{c} += dv * dv;"""
        elif scaled:
            source_pre += f"""
    double m{c}, s{c}, d_sum{c}, d_sq{c};"""
            source_start += f"""
          m{c} = lab != 0 ? anchors[{nc}(lab - 1) + {c}] : 0.0;
          s{c} = lab != 0 ? inv_scales[{nc}(lab - 1) + {c}] : 1.0;
          d_sum{c} = 0;
          d_sq{c} = 0;"""
            source_operation += f"""
          dv = static_cast<double>({image_value(c)}) * s{c} - m{c};
          d_sum{c} += dv;
          d_sq{c} += dv * dv;"""
        else:
            source_pre += f"""
    double m{c}, d_sum{c}, d_sq{c};"""
            source_start += f"""
          m{c} = lab != 0 ? anchors[{nc}(lab - 1) + {c}] : 0.0;
          d_sum{c} = 0;
          d_sq{c} = 0;"""
            source_operation += f"""
          dv = static_cast<double>({image_value(c)}) - m{c};
          d_sum{c} += dv;
          d_sq{c} += dv * dv;"""
        source_flush += f"""
          atomicAdd(&dsums[{nc}(lab - 1) + {c}], d_sum{c});
          atomicAdd(&dsqs[{nc}(lab - 1) + {c}], d_sq{c});"""
    return source_pre, source_start, source_operation, source_flush, reduce


@cp.memoize(for_each_device=True)
def get_intensity_centered_kernel(
    image_dtype, num_channels=1, pixels_per_thread=8, scaled=False
):
    """Second pass of the standard deviation: sums about the region anchors.

    The kernel has the inputs ``labels``, ``labels_size``, ``img`` and
    ``anchors`` (shape (max_label, num_channels): int64 or uint64 for integer
    images, else float64, with ``inv_scales`` of the same shape if `scaled`) and the
    outputs ``dsums`` and ``dsqs`` (float64, the same shape, initialized to
    zero). See `_get_centered_sums_code`.
    """
    integer_anchor = _has_integer_anchor(image_dtype)
    scaled = scaled and not integer_anchor
    pre, start, op, flush, reduce = _get_centered_sums_code(
        num_channels, integer_anchor=integer_anchor, scaled=scaled
    )
    if num_channels == 1:
        pre += f"""
      cucim_sequential_reader<Y> img_reader(
          &img[start_index], {pixels_per_thread}, full_thread);"""
        op = (
            """
          Y img_value = img_reader.get(ii - start_index);"""
            + op
        )
    source = _get_label_run_loop(
        pixels_per_thread, pre, start, op, flush, warp_reduce=reduce
    )
    if integer_anchor:
        inputs = (
            "raw X labels, raw uint64 labels_size, raw Y img, raw A anchors"
        )
        kind = "int"
    elif scaled:
        inputs = (
            "raw X labels, raw uint64 labels_size, raw Y img, "
            "raw float64 anchors, raw float64 inv_scales"
        )
        kind = "scaled"
    else:
        inputs = (
            "raw X labels, raw uint64 labels_size, raw Y img, "
            "raw float64 anchors"
        )
        kind = "float"
    return cp.ElementwiseKernel(
        inputs,
        "raw float64 dsums, raw float64 dsqs",
        source,
        preamble=_warp_includes,
        name=f"cucim_intensity_centered_sums_{kind}_batch{pixels_per_thread}",
    )


@cp.memoize(for_each_device=True)
def _get_integer_anchor_kernel():
    """Integer anchor of each region: its rounded first-pass mean, clamped to
    [minimum, maximum] (the minimum for empty regions, whose mean is NaN)."""
    return cp.ElementwiseKernel(
        "float64 m0, X mn, X mx",
        "A a",
        """
        if (!(m0 > static_cast<double>(mn))) {
          a = static_cast<A>(mn);
        } else if (!(m0 < static_cast<double>(mx))) {
          a = static_cast<A>(mx);
        } else {
          a = static_cast<A>(rint(m0));
        }""",
        name="cucim_intensity_integer_anchor",
    )


# Regions whose largest magnitude is above 2**480 (or below 2**-480) are
# scaled by a power of two before squaring, so that the sums of the squared
# deviations of up to 2**40 pixels neither overflow nor underflow.
_STD_SCALE_EXPONENT = 480


@cp.memoize(for_each_device=True)
def _get_float_anchor_kernel():
    """Anchor and power-of-two scale of each region (floating-point images).

    Regions whose values could overflow (or underflow) when squared get the
    scale 2**-k, k = the exponent of their largest magnitude, and the
    scaled first-pass mean as anchor (the scaled midrange if the first-pass
    sum overflowed). Other regions keep the first-pass mean and the scale 1,
    so their arithmetic is unchanged. Non-finite values are not scaled.
    """
    e = _STD_SCALE_EXPONENT
    return cp.ElementwiseKernel(
        "float64 sum, C count, X mn, X mx",
        "float64 a, float64 inv, int32 k",
        f"""
        double n = static_cast<double>(count);
        double m0 = sum / n;
        double lo = static_cast<double>(mn), hi = static_cast<double>(mx);
        double big = fmax(fabs(lo), fabs(hi));
        int e = 0;
        if (isfinite(big) && (big > {2.0**e!r} || (big > 0.0 && big < {2.0**-e!r}))) {{
          frexp(big, &e);
          // (for subnormal magnitudes, 2**1000 is the largest safe factor)
          if (e < -1000) e = -1000;
        }}
        k = e;
        inv = ldexp(1.0, -e);
        if (e == 0) {{
          a = m0;
        }} else if (isfinite(m0)) {{
          a = m0 * inv;
        }} else {{
          a = 0.5 * (lo * inv) + 0.5 * (hi * inv);
        }}""",
        name="cucim_intensity_float_anchor",
    )


def _get_intensity_min_max_code(
    c_min_max_type,
    initial_min_val,
    initial_max_val,
    compute_min=True,
    compute_max=True,
    num_channels=1,
):
    """
    Notes
    -----
    Variables created (per run of a label):

        - min_val{c}, max_val{c} : minimum and maximum intensity of channel c

    Output variables written to:

        - minimums : shape (max_label, num_channels)
        - maximums : shape (max_label, num_channels)
    """
    c_type = c_min_max_type

    # Note: CuPy provides atomicMin and atomicMax for float and double in
    #       cupy/_core/include/atomics.cuh
    #       The integer variants are part of CUDA itself.
    #       The kernels call cucim_atomic_min and cucim_atomic_max (see
    #       _includes), because CuPy's double overloads round to float.

    source_pre = f"""
    {c_type} v_mm;"""
    source_start = ""
    source_operation = ""
    source_flush = ""
    reduce = []
    # op uses external variables:
    #     ii : index into labels array
    # flush uses external variables:
    #     lab : label value of the run
    image_value = _image_value(num_channels)
    nc = f"{num_channels}*" if num_channels > 1 else ""
    for c in range(num_channels):
        source_operation += f"""
          v_mm = static_cast<{c_type}>({image_value(c)});"""
        if compute_min:
            reduce.append((f"min_val{c}", "min"))
            source_pre += f"""
    {c_type} min_val{c};"""
            source_start += f"""
          min_val{c} = {initial_min_val};"""
            source_operation += f"""
          min_val{c} = min(v_mm, min_val{c});"""
            source_flush += f"""
          cucim_atomic_min(&minimums[{nc}(lab - 1) + {c}], min_val{c});"""
        if compute_max:
            reduce.append((f"max_val{c}", "max"))
            source_pre += f"""
    {c_type} max_val{c};"""
            source_start += f"""
          max_val{c} = {initial_max_val};"""
            source_operation += f"""
          max_val{c} = max(v_mm, max_val{c});"""
            source_flush += f"""
          cucim_atomic_max(&maximums[{nc}(lab - 1) + {c}], max_val{c});"""
    return source_pre, source_start, source_operation, source_flush, reduce


@cp.memoize()
def _get_intensity_img_kernel_dtypes(image_dtype):
    """Determine CuPy dtype and C++ type for image sum operations."""
    image_dtype = cp.dtype(image_dtype)
    if image_dtype.kind == "f":
        # use double for accuracy of mean/std computations
        c_sum_type = "double"
        dtype = cp.float64
        # atomicMin, atomicMax support 32 and 64-bit float
        if image_dtype.itemsize > 4:
            min_max_dtype = cp.float64
            c_min_max_type = "double"
        else:
            min_max_dtype = cp.float32
            c_min_max_type = "float"
    elif image_dtype.kind in "bu":
        c_sum_type = "uint64_t"
        dtype = cp.uint64
        if image_dtype.itemsize > 4:
            # sums of 64-bit values would wrap in 64 bits: sum in double
            c_sum_type = "double"
            dtype = cp.float64
            min_max_dtype = cp.uint64
            c_min_max_type = "uint64_t"
        else:
            min_max_dtype = cp.uint32
            c_min_max_type = "uint32_t"
    elif image_dtype.kind in "i":
        c_sum_type = "int64_t"
        dtype = cp.int64
        if image_dtype.itemsize > 4:
            c_sum_type = "double"
            dtype = cp.float64
            min_max_dtype = cp.int64
            c_min_max_type = "int64_t"
        else:
            min_max_dtype = cp.int32
            c_min_max_type = "int32_t"
    else:
        raise ValueError(
            f"Invalid intensity image dtype {image_dtype.name}. "
            "Must be an unsigned, integer or floating point type."
        )
    return cp.dtype(dtype), c_sum_type, cp.dtype(min_max_dtype), c_min_max_type


@cp.memoize()
def _get_intensity_range(image_dtype):
    """Determine the valid intensity range for the given image dtype."""
    image_dtype = cp.dtype(image_dtype)
    if image_dtype.kind == "f":
        # use double for accuracy of mean/std computations
        info = cp.finfo(image_dtype)
    elif image_dtype.kind in "bui":
        info = cp.iinfo(image_dtype)
    else:
        raise ValueError(
            f"Invalid intensity image dtype {image_dtype.name}. "
            "Must be an unsigned, integer or floating point type."
        )
    return (info.min, info.max)


def _has_exact_sums(image_dtype):
    """Whether the dtype permits exact 64-bit integer sums and squared sums.

    Callers must additionally require fewer than 2**32 pixels.
    """
    image_dtype = cp.dtype(image_dtype)
    return image_dtype.kind in "biu" and image_dtype.itemsize <= 2


@cp.memoize(for_each_device=True)
def get_intensity_measure_kernel(
    image_dtype=None,
    int32_count=True,
    num_channels=1,
    compute_num_pixels=True,
    compute_sum=True,
    compute_sum_sq=False,
    compute_min=False,
    compute_max=False,
    pixels_per_thread=8,
    check_extreme=False,
):
    if compute_num_pixels:
        count_dtype = cp.dtype(cp.uint32 if int32_count else cp.uint64)

    (
        sum_dtype,
        c_sum_type,
        min_max_dtype,
        c_min_max_type,
    ) = _get_intensity_img_kernel_dtypes(image_dtype)
    any_sums = compute_num_pixels or compute_sum or compute_sum_sq
    any_min_max = compute_min or compute_max
    if not (any_min_max or any_sums):
        raise ValueError("no output values requested")

    fragments = []
    if any_sums:
        fragments.append(
            _get_img_sums_code(
                c_sum_type=c_sum_type,
                num_channels=num_channels,
                compute_num_pixels=compute_num_pixels,
                compute_sum=compute_sum,
                compute_sum_sq=compute_sum_sq,
                check_extreme=check_extreme,
            )
        )
    if any_min_max:
        if min_max_dtype is None:
            raise ValueError("min_max_dtype must be specified")
        range_min, range_max = _get_intensity_range(min_max_dtype)
        if min_max_dtype.kind == "f":
            inf = (
                "CUDART_INF" if min_max_dtype == cp.float64 else "CUDART_INF_F"
            )
            range_min, range_max = "-" + inf, inf
        fragments.append(
            _get_intensity_min_max_code(
                c_min_max_type=c_min_max_type,
                num_channels=num_channels,
                initial_max_val=range_min,
                initial_min_val=range_max,
                compute_min=compute_min,
                compute_max=compute_max,
            )
        )
    pre, start, op, flush = ("".join(f[i] for f in fragments) for i in range(4))
    reduce = [r for f in fragments for r in f[4]]

    if num_channels == 1 and (compute_sum or compute_sum_sq or any_min_max):
        # read the image with 16-byte loads (see _get_label_run_loop)
        pre += f"""
      cucim_sequential_reader<Y> img_reader(
          &img[start_index], {pixels_per_thread}, full_thread);"""
        op = (
            """
          Y img_value = img_reader.get(ii - start_index);"""
            + op
        )

    # store only counts for label > 0  (label = 0 is the background)
    source = _get_label_run_loop(
        pixels_per_thread, pre, start, op, flush, warp_reduce=reduce
    )

    inputs = "raw X labels, raw uint64 labels_size, raw Y img"
    outputs = []
    name = "cucim_"
    if compute_num_pixels:
        outputs.append(f"raw {count_dtype.name} counts")
        name += f"_numpix_{count_dtype.char}"
    if compute_sum:
        outputs.append(f"raw {sum_dtype.name} sums")
        name += "_sum"
    if compute_sum_sq:
        outputs.append(f"raw {sum_dtype.name} sumsqs")
        name += "_sumsq"
    if compute_sum or compute_sum_sq:
        name += f"_{sum_dtype.char}"
    if compute_min:
        outputs.append(f"raw {min_max_dtype.name} minimums")
        name += "_min"
    if compute_max:
        outputs.append(f"raw {min_max_dtype.name} maximums")
        name += "_max"
    if compute_min or compute_max:
        name += f"{min_max_dtype.char}"
    if check_extreme:
        outputs.append("raw uint32 extreme")
        name += "_ext"
    outputs = ", ".join(outputs)
    name += f"_batch{pixels_per_thread}"
    return cp.ElementwiseKernel(
        inputs, outputs, source, preamble=_warp_includes, name=name
    )


def _regionprops_intensity(
    label_image,
    intensity_image,
    max_label=None,
    *,
    compute_mean=False,
    compute_std=False,
    compute_min=False,
    compute_max=False,
    mean_dtype=cp.float32,
    std_dtype=cp.float64,
    sample_std=False,
    pixels_per_thread=16,
    props_dict=None,
):
    """Compute the requested intensity statistics in one pass over the image.

    reuses "num_pixels" from `props_dict` if it exists

    writes "intensity_mean" to `props_dict` if `compute_mean` or `compute_std`
    writes "intensity_std" to `props_dict` if `compute_std`
    writes "intensity_min" to `props_dict` if `compute_min`
    writes "intensity_max" to `props_dict` if `compute_max`
    writes "num_pixels" to `props_dict` if it was not already present and the
    mean or standard deviation was computed

    When `compute_std` is True, the mean is returned with dtype `std_dtype`
    rather than `mean_dtype`.
    """
    if not (compute_mean or compute_std or compute_min or compute_max):
        raise ValueError("Nothing to compute")
    if props_dict is None:
        props_dict = {}
    if max_label is None:
        max_label = int(label_image.max())
    num_counts = max_label

    num_channels = _check_intensity_image_shape(label_image, intensity_image)

    image_dtype = intensity_image.dtype
    sum_dtype, _, min_max_dtype, _ = _get_intensity_img_kernel_dtypes(
        image_dtype
    )
    count_dtype, int32_count = _get_count_dtype(label_image.size)
    out_shape = (
        (num_counts,) if num_channels == 1 else (num_counts, num_channels)
    )

    # the outputs are passed in the order of the kernel's parameters
    compute_sums = compute_mean or compute_std
    compute_num_pixels = False
    # Squared sums are exact for narrow integer inputs below the size bound.
    # For other images, take a second pass to compute the standard deviation.
    exact_std = compute_std and int32_count and _has_exact_sums(image_dtype)
    two_pass_std = compute_std and not exact_std
    # 64-bit integer images: the second pass needs each region's range for
    # its integer anchor
    integer_anchor = two_pass_std and _has_integer_anchor(image_dtype)
    # float64 images: flag values that could overflow or underflow when
    # squared (float32 values cannot)
    check_extreme = two_pass_std and image_dtype == cp.float64
    kernel_min = compute_min or integer_anchor
    kernel_max = compute_max or integer_anchor
    outputs = []
    if compute_sums:
        if "num_pixels" in props_dict:
            counts = props_dict["num_pixels"]
            if counts.dtype != count_dtype:
                counts = counts.astype(count_dtype, copy=False)
        else:
            counts = cp.zeros(num_counts, dtype=count_dtype)
            compute_num_pixels = True
            outputs.append(counts)
        sums = cp.zeros(out_shape, dtype=sum_dtype)
        outputs.append(sums)
        if exact_std:
            sumsqs = cp.zeros(out_shape, dtype=sum_dtype)
            outputs.append(sumsqs)
    if kernel_min or kernel_max:
        # use an appropriate data type supported by atomicMin and atomicMax
        range_min, range_max = _get_intensity_range(image_dtype)
        if min_max_dtype.kind == "f":
            # Empty rows retain the natural min/max reduction identities.
            range_min, range_max = -math.inf, math.inf
        if kernel_min:
            minimums = cp.full(out_shape, range_max, dtype=min_max_dtype)
            outputs.append(minimums)
        if kernel_max:
            maximums = cp.full(out_shape, range_min, dtype=min_max_dtype)
            outputs.append(maximums)
    if check_extreme:
        extreme = cp.zeros((1,), dtype=cp.uint32)
        outputs.append(extreme)

    kernel = get_intensity_measure_kernel(
        int32_count=int32_count,
        image_dtype=image_dtype,
        num_channels=num_channels,
        compute_num_pixels=compute_num_pixels,
        compute_sum=compute_sums,
        compute_sum_sq=exact_std,
        compute_min=kernel_min,
        compute_max=kernel_max,
        pixels_per_thread=pixels_per_thread,
        check_extreme=check_extreme,
    )

    # make a copy if the inputs are not already C-contiguous
    if not label_image.flags.c_contiguous:
        label_image = cp.ascontiguousarray(label_image)
    if not intensity_image.flags.c_contiguous:
        intensity_image = cp.ascontiguousarray(intensity_image)

    kernel(
        label_image,
        label_image.size,
        intensity_image,
        *outputs,
        size=math.ceil(label_image.size / pixels_per_thread),
    )

    if compute_std:
        if cp.dtype(std_dtype).kind != "f":
            raise ValueError("std_dtype must be a floating point type")

        counts_b = counts[..., cp.newaxis] if num_channels > 1 else counts
        means = cp.empty(out_shape, dtype=cp.float64)
        stds = cp.empty(out_shape, dtype=cp.float64)
        if exact_std:
            # the sums are exact, so are the squared deviations
            get_exact_mean_std_kernel(sample_std)(
                counts_b,
                sums.view(cp.int64),
                sumsqs.view(cp.uint64),
                means,
                stds,
            )
        else:
            # The sum of squares minus the squared mean loses all accuracy
            # when the mean is large compared to the standard deviation
            # (relative error about eps * (mean / std)**2). Instead, sum the
            # deviations from an anchor near the mean of each region in a
            # second pass (see _get_centered_sums_code).
            first_means = sums / counts_b
            # (one host read, only for float64 images)
            scaled = check_extreme and bool(extreme[0])
            if integer_anchor:
                anchor_dtype = (
                    cp.int64 if image_dtype.kind == "i" else cp.uint64
                )
                anchors = cp.empty(out_shape, dtype=anchor_dtype)
                _get_integer_anchor_kernel()(
                    first_means, minimums, maximums, anchors
                )
                anchor_args = (anchors,)
                anchor_values = anchors.astype(cp.float64)
            elif scaled:
                # some values could overflow or underflow when squared: get
                # each region's range, then its anchor and power-of-two scale
                range_min, range_max = _get_intensity_range(image_dtype)
                mins = cp.full(out_shape, range_max, dtype=min_max_dtype)
                maxs = cp.full(out_shape, range_min, dtype=min_max_dtype)
                get_intensity_measure_kernel(
                    image_dtype=image_dtype,
                    num_channels=num_channels,
                    compute_num_pixels=False,
                    compute_sum=False,
                    compute_min=True,
                    compute_max=True,
                    pixels_per_thread=pixels_per_thread,
                )(
                    label_image,
                    label_image.size,
                    intensity_image,
                    mins,
                    maxs,
                    size=math.ceil(label_image.size / pixels_per_thread),
                )
                anchor_values, inv_scales, exponents = (
                    _get_float_anchor_kernel()(sums, counts_b, mins, maxs)
                )
                anchor_args = (anchor_values, inv_scales)
            else:
                anchor_values = first_means
                anchor_args = (anchor_values,)
            dsums = cp.zeros(out_shape, dtype=cp.float64)
            dsqs = cp.zeros(out_shape, dtype=cp.float64)
            centered_kernel = get_intensity_centered_kernel(
                image_dtype=image_dtype,
                num_channels=num_channels,
                pixels_per_thread=pixels_per_thread,
                scaled=scaled,
            )
            centered_kernel(
                label_image,
                label_image.size,
                intensity_image,
                *anchor_args,
                dsums,
                dsqs,
                size=math.ceil(label_image.size / pixels_per_thread),
            )
            scale_args = (exponents,) if scaled else ()
            get_mean_std_kernel(sample_std, scaled)(
                counts_b,
                sums,
                anchor_values,
                *scale_args,
                dsums,
                dsqs,
                means,
                stds,
            )

        means = means.astype(std_dtype, copy=False)
        stds = stds.astype(std_dtype, copy=False)
        props_dict["intensity_std"] = stds
        props_dict["intensity_mean"] = means
    elif compute_mean:
        if num_channels > 1:
            means = sums / counts[:, cp.newaxis]
        else:
            means = sums / counts
        means = means.astype(mean_dtype, copy=False)
        props_dict["intensity_mean"] = means
    if compute_sums and "num_pixels" not in props_dict:
        props_dict["num_pixels"] = counts
    if compute_min:
        props_dict["intensity_min"] = minimums
    if compute_max:
        props_dict["intensity_max"] = maximums
    return props_dict


def regionprops_intensity_mean(
    label_image,
    intensity_image,
    max_label=None,
    mean_dtype=cp.float32,
    pixels_per_thread=16,
    props_dict=None,
):
    """Compute the mean intensity of each region.

    reuses "num_pixels" from `props_dict` if it exists

    writes "intensity_mean" to `props_dict`
    writes "num_pixels" to `props_dict` if it was not already present
    """
    return _regionprops_intensity(
        label_image,
        intensity_image,
        max_label=max_label,
        compute_mean=True,
        mean_dtype=mean_dtype,
        pixels_per_thread=pixels_per_thread,
        props_dict=props_dict,
    )


def _std_finalize_source(mean_code, ssd_code, sample_std, scaled=False):
    """Code that turns per-region sums into a mean and standard deviation.

    `mean_code` and `ssd_code` assign the double variables `mean` and `ssd`,
    the sum of the squared deviations from the mean, for a region with at
    least two pixels. The variance is clipped at 0 before the square root,
    because rounding can leave a small negative `ssd` for constant regions;
    the clip is a comparison rather than max(), which is fmax in CUDA and
    would also replace a NaN (from NaN or inf values) by 0.

    If `scaled`, `mean` and the standard deviation are in units of 2**k and
    are multiplied by 2**k (the int32 input `k`).

    The population standard deviation of a single pixel is 0, or NaN if its
    value is not finite (as numpy.std).
    """
    if sample_std:
        few = """
            if (count == 1) {
              m = static_cast<double>(sum);
              s = CUDART_NAN;
            } else {"""
        divisor = "(static_cast<double>(count) - 1.0)"
    else:
        few = """
            if (count == 0) {
              m = static_cast<double>(sum);
              s = CUDART_NAN;
            } else if (count == 1) {
              m = static_cast<double>(sum);
              s = isfinite(m) ? 0.0 : CUDART_NAN;
            } else {"""
        divisor = "static_cast<double>(count)"
    rescale = (
        """
              m = ldexp(m, k);
              s = ldexp(s, k);"""
        if scaled
        else ""
    )
    return f"""{few}
              double mean, ssd;
              {mean_code}
              {ssd_code}
              double v = ssd / {divisor};
              m = mean;
              s = sqrt(v < 0.0 ? 0.0 : v);{rescale}
            }}\n"""


@cp.memoize(for_each_device=True)
def get_mean_std_kernel(sample_std=False, scaled=False):
    """Mean and standard deviation from the sums about the region anchors.

    With d = x - a for the anchor a (near the mean: the first-pass mean, or
    for integer images the nearest integer in the region's range), the mean
    is a + Σd / n and the sum of squared deviations is Σd² - (Σd)² / n.
    Because Σd is nearly zero, the result is accurate however large the mean
    is relative to the standard deviation (the "corrected two-pass
    algorithm"). If `scaled`, `anchor` and the sums are in units of 2**k
    (the int32 input `k`).
    """
    source = _std_finalize_source(
        mean_code="""
              double n = static_cast<double>(count);
              mean = anchor + dsum / n;""",
        ssd_code="ssd = dsq - dsum * dsum / n;",
        sample_std=sample_std,
        scaled=scaled,
    )
    k_input = "int32 k, " if scaled else ""
    return cp.ElementwiseKernel(
        f"X count, Y sum, float64 anchor, {k_input}float64 dsum, float64 dsq",
        "float64 m, float64 s",
        source,
        preamble=_includes,
        name=f"cucim_mean_std_twopass_{'scaled_' if scaled else ''}{'sample' if sample_std else 'pop'}",
    )


@cp.memoize(for_each_device=True)
def get_exact_mean_std_kernel(sample_std=False):
    """Mean and standard deviation from the exact integer sums.

    For the sums Σx and Σx² of integer pixels, n Σx² - (Σx)² is exactly
    n² times the variance, and is evaluated in 128-bit integer arithmetic,
    so the cancellation does not lose accuracy. It uses the 64-bit
    multiply-high instruction rather than the `__int128` type, so it also
    compiles where NVRTC does not have that type (Windows).
    """
    source = _std_finalize_source(
        mean_code="mean = static_cast<double>(sum) / count;",
        ssd_code="""
              // |sum| as unsigned, n * sumsq and sum**2 as (hi, lo) pairs
              unsigned long long n = count;
              unsigned long long a = sum < 0 ? 0ULL - (unsigned long long)sum
                                             : (unsigned long long)sum;
              unsigned long long nq_lo = n * sumsq;
              unsigned long long nq_hi = __umul64hi(n, sumsq);
              unsigned long long aa_lo = a * a;
              unsigned long long aa_hi = __umul64hi(a, a);
              // n * sumsq >= sum**2 (Cauchy-Schwarz), so there is no borrow
              // out of the high word
              unsigned long long lo = nq_lo - aa_lo;
              unsigned long long hi = nq_hi - aa_hi - (nq_lo < aa_lo ? 1 : 0);
              double num = static_cast<double>(hi) * 18446744073709551616.0
                           + static_cast<double>(lo);
              ssd = num / count;""",
        sample_std=sample_std,
    )
    return cp.ElementwiseKernel(
        "X count, int64 sum, uint64 sumsq",
        "float64 m, float64 s",
        source,
        preamble=_includes,
        name=f"cucim_mean_std_exact_{'sample' if sample_std else 'pop'}",
    )


def _has_integer_anchor(image_dtype):
    """Whether the second pass of the standard deviation uses integer anchors
    and exact differences: 64-bit integer images, whose values do not all
    convert exactly to double (32-bit integers do)."""
    image_dtype = cp.dtype(image_dtype)
    return image_dtype.kind in "biu" and image_dtype.itemsize == 8


def regionprops_intensity_std(
    label_image,
    intensity_image,
    sample_std=False,
    max_label=None,
    std_dtype=cp.float64,
    pixels_per_thread=4,
    props_dict=None,
):
    """Compute the mean and standard deviation of the intensity of each region.

    reuses "num_pixels" from `props_dict` if it exists

    writes "intensity_mean" to `props_dict`
    writes "intensity_std" to `props_dict`
    writes "num_pixels" to `props_dict` if it was not already present
    """
    return _regionprops_intensity(
        label_image,
        intensity_image,
        max_label=max_label,
        compute_std=True,
        std_dtype=std_dtype,
        sample_std=sample_std,
        pixels_per_thread=pixels_per_thread,
        props_dict=props_dict,
    )


def regionprops_intensity_min_max(
    label_image,
    intensity_image,
    max_label=None,
    compute_min=True,
    compute_max=False,
    pixels_per_thread=8,
    props_dict=None,
):
    """Compute the minimum and maximum intensity of each region.

    writes "intensity_min" to `props_dict` if `compute_min` is True
    writes "intensity_max" to `props_dict` if `compute_max` is True
    """
    return _regionprops_intensity(
        label_image,
        intensity_image,
        max_label=max_label,
        compute_min=compute_min,
        compute_max=compute_max,
        pixels_per_thread=pixels_per_thread,
        props_dict=props_dict,
    )
