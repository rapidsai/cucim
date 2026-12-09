# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os

import cupy as cp
import numpy as np
import pandas as pd
import skimage
import skimage.filters
from _image_bench import ImageBench

import cucim.skimage
import cucim.skimage.filters


class ThresholdLiBench(ImageBench):
    def set_args(self, dtype):
        super().set_args(dtype)
        if dtype == np.dtype("uint16"):
            # Expand the camera image across the native 16-bit intensity range.
            image = self.args_cpu[0] * 257
            self.args_cpu = (image,)
            self.args_gpu = (cp.asarray(image),)


def main(args):
    cfile = "cucim_filters_results.csv"
    if getattr(args, "no_resume", False) or not os.path.exists(cfile):
        all_results = pd.DataFrame()
    else:
        all_results = pd.read_csv(cfile, index_col=0)
    dtypes = [np.dtype(args.dtype)]

    for function_name, fixed_kwargs, var_kwargs, allow_color, allow_nd in [
        # _gabor.py
        (
            "gabor",
            dict(n_stds=3),
            dict(frequency=[0.075, 0.1, 0.2, 0.3]),
            False,
            False,
        ),
        # _gaussian.py
        (
            "gaussian",
            dict(truncate=4.0, preserve_range=True),
            dict(sigma=[0.25, 1, 4]),
            True,
            True,
        ),
        # _median.py
        ("median", dict(mode="nearest"), dict(), False, True),
        # _rank_order.py
        ("rank_order", dict(), dict(), False, True),
        # _unsharp_mask.py
        (
            "unsharp_mask",
            dict(),
            dict(radius=[0.5, 1.0, 2.0, 3.0]),
            True,
            True,
        ),
        # edges.py
        ("sobel", dict(), dict(axis=[None, 0, -1]), False, True),
        ("prewitt", dict(), dict(axis=[None, 0, -1]), False, True),
        ("scharr", dict(), dict(axis=[None, 0, -1]), False, True),
        ("roberts", dict(), dict(), False, False),
        ("roberts_pos_diag", dict(), dict(), False, False),
        ("roberts_neg_diag", dict(), dict(), False, False),
        ("farid", dict(), dict(), False, False),
        ("laplace", dict(ksize=3), dict(), False, True),
        # lpi_filter.py
        # TODO: benchmark wiener
        # ridges.py
        # TODO: Had to set meijering, etc allow_nd to False just due to
        #       insufficient GPU memory
        (
            "meijering",
            dict(sigmas=range(1, 10, 2), alpha=None),
            dict(black_ridges=[True, False], mode=["reflect"]),
            False,
            False,
        ),
        (
            "sato",
            dict(sigmas=range(1, 10, 2)),
            dict(black_ridges=[True, False], mode=["reflect"]),
            False,
            False,
        ),
        (
            "frangi",
            dict(sigmas=range(1, 10, 2)),
            dict(black_ridges=[True, False], mode=["reflect"]),
            False,
            False,
        ),
        (
            "hessian",
            dict(sigmas=range(1, 10, 2)),
            dict(black_ridges=[True, False], mode=["reflect"]),
            False,
            False,
        ),
        # thresholding.py
        ("threshold_isodata", dict(), dict(nbins=[64, 256]), False, True),
        ("threshold_otsu", dict(), dict(nbins=[64, 256]), False, True),
        ("threshold_yen", dict(), dict(nbins=[64, 256]), False, True),
        # TODO: threshold_local should support n-dimensional data
        (
            "threshold_local",
            dict(),
            dict(block_size=[5, 15], method=["gaussian", "mean", "median"]),
            False,
            False,
        ),
        ("threshold_li", dict(), dict(), False, True),
        ("threshold_minimum", dict(), dict(nbins=[64, 256]), False, True),
        ("threshold_mean", dict(), dict(), False, True),
        ("threshold_triangle", dict(), dict(nbins=[64, 256]), False, True),
        (
            "threshold_niblack",
            dict(),
            dict(window_size=[7, 15, 65]),
            False,
            True,
        ),
        (
            "threshold_sauvola",
            dict(),
            dict(window_size=[7, 15, 65]),
            False,
            True,
        ),
        (
            "apply_hysteresis_threshold",
            dict(low=0.15, high=0.6),
            dict(),
            False,
            True,
        ),
        (
            "threshold_multiotsu",
            dict(),
            dict(nbins=[64, 256], classes=[3]),
            False,
            True,
        ),
    ]:
        if function_name != args.func_name:
            continue
        else:
            # image sizes/shapes
            shape = tuple(list(map(int, (args.img_size.split(",")))))

        if function_name in ["gaussian", "unsharp_mask"]:
            fixed_kwargs["channel_axis"] = -1 if shape[-1] == 3 else None

        ndim = len(shape)
        if not allow_nd:
            if not allow_color:
                if ndim > 2:
                    continue
            else:
                if ndim > 3 or (ndim == 3 and shape[-1] not in [3, 4]):
                    continue
        if shape[-1] == 3 and not allow_color:
            continue

        if function_name == "gabor" and np.prod(shape) > 1000000:
            # avoid cases that are too slow on the CPU
            var_kwargs["frequency"] = [f for f in var_kwargs["frequency"] if f >= 0.1]

        if function_name == "median":
            footprints = []
            ndim = len(shape)
            footprint_sizes = [3, 5, 7, 9] if ndim == 2 else [3, 5, 7]
            for footprint_size in footprint_sizes:
                footprints.append(np.ones((footprint_size,) * ndim, dtype=bool))
            var_kwargs["footprint"] = footprints

        if function_name in ["gaussian", "unsharp_mask"]:
            fixed_kwargs["channel_axis"] = -1 if shape[-1] == 3 else None

        bench_class = (
            ThresholdLiBench if function_name == "threshold_li" else ImageBench
        )
        B = bench_class(
            function_name=function_name,
            shape=shape,
            dtypes=dtypes,
            fixed_kwargs=fixed_kwargs,
            var_kwargs=var_kwargs,
            module_cpu=skimage.filters,
            module_gpu=cucim.skimage.filters,
            run_cpu=not args.no_cpu,
        )
        results = B.run_benchmark(duration=args.duration)
        all_results = pd.concat([all_results, results["full"]])

    fbase = os.path.splitext(cfile)[0]
    all_results.to_csv(cfile, index=True)
    with open(fbase + ".md", "w") as f:
        f.write(all_results.to_markdown())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarking cuCIM Filters")
    func_name_choices = [
        "gabor",
        "gaussian",
        "median",
        "rank_order",
        "unsharp_mask",
        "sobel",
        "prewitt",
        "scharr",
        "roberts",
        "roberts_pos_diag",
        "roberts_neg_diag",
        "farid",
        "laplace",
        "meijering",
        "sato",
        "frangi",
        "hessian",
        "threshold_isodata",
        "threshold_otsu",
        "threshold_yen",
        "threshold_local",
        "threshold_li",
        "threshold_minimum",
        "threshold_mean",
        "threshold_triangle",
        "threshold_niblack",
        "threshold_sauvola",
        "apply_hysteresis_threshold",
        "threshold_multiotsu",
    ]
    dtype_choices = [
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    ]
    parser.add_argument(
        "-i", "--img_size", type=str, help="Size of input image", required=True
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        help="Dtype of input image",
        choices=dtype_choices,
        required=True,
    )
    parser.add_argument(
        "-f",
        "--func_name",
        type=str,
        help="function to benchmark",
        choices=func_name_choices,
        required=True,
    )
    parser.add_argument(
        "-t",
        "--duration",
        type=int,
        help="time to run benchmark",
        required=True,
    )
    parser.add_argument(
        "--no_cpu",
        action="store_true",
        help="disable cpu measurements",
        default=False,
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="do not load existing results CSV; save only this run's results (overwrite)",
        default=False,
    )

    args = parser.parse_args()
    main(args)
