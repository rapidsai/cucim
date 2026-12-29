#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

wheel_dir_relative_path=$1

rapids-logger "validate packages with 'pydistcheck'"

# shellcheck disable=SC2116
pydistcheck \
    --inspect \
    --expected-files '!*/tests/*' \
    --expected-files 'cucim/skimage/morphology/ball_decompositions.npy' \
    --expected-files 'cucim/skimage/morphology/disk_decompositions.npy' \
    "$(echo "${wheel_dir_relative_path}"/*.whl)"

rapids-logger "check for an auditwheel-vendored copy of libcucim"

vendored_libcucim=$(unzip -Z1 "${wheel_dir_relative_path}"/*.whl |
    awk '/\.libs\/libcucim-[^/]+\.so(\.[^/]+)?$/')
if [[ -n "$vendored_libcucim" ]]; then
    printf 'Unexpected auditwheel-vendored libcucim in the wheel\n%s\n' "$vendored_libcucim" >&2
    exit 1
fi

rapids-logger "validate packages with 'twine'"

# shellcheck disable=SC2116
twine check \
    --strict \
    "$(echo "${wheel_dir_relative_path}"/*.whl)"

rapids-logger "validate the stable ABI with 'abi3audit'"

# 'abi3audit' fails on wheels with DSOs that lack an ABI tag (e.g. 'lib*' wheels).
# Filtering by '*abi*' avoids those.
find \
    "${wheel_dir_relative_path}" \
    -type f \
    -name '*abi*' \
    -exec abi3audit --strict --summary --verbose '{}' \+
