#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eou pipefail

source rapids-init-pip

PYTHON_WHEELHOUSE=$(rapids-download-from-github "$(rapids-artifact-name wheel_python cucim cucim --stable --cuda "$RAPIDS_CUDA_VERSION")")

# generate constraints (possibly pinning to oldest support versions of dependencies)
rapids-generate-pip-constraints test_python "${PIP_CONSTRAINT}"

# notes:
#
#   * echo to expand wildcard before adding `[test]` requires for pip
#   * just providing --constraint="${PIP_CONSTRAINT}" to be explicit, and because
#     that environment variable is ignored if any other --constraint are passed via the CLI
#
rapids-pip-retry install \
    --prefer-binary \
    --constraint "${PIP_CONSTRAINT}" \
    "$(echo ${PYTHON_WHEELHOUSE}/cucim*.whl)[test]"

if type -f dnf > /dev/null 2>&1; then
    dnf update -y
    dnf install -y --setopt=install_weak_deps=False --setopt=best=False openslide
else
    DEBIAN_FRONTEND=noninteractive apt update
    DEBIAN_FRONTEND=noninteractive apt install -y --no-install-recommends libopenslide0
fi

# CI provides CUPY_CACHE_DIR through the reusable workflow's cache-environment input.
# Resolve a workspace-relative value so it remains valid if tests change working directories.
if [[ -n "${CUPY_CACHE_DIR:-}" ]]; then
  if [[ "${CUPY_CACHE_DIR}" != /* ]]; then
    CUPY_CACHE_DIR="$(realpath -m "${CUPY_CACHE_DIR}")"
  fi
  export CUPY_CACHE_DIR
  mkdir -p "${CUPY_CACHE_DIR}"
  rapids-logger "CuPy kernel cache ${CUPY_CACHE_DIR}: $(find "${CUPY_CACHE_DIR}" -type f | wc -l) files before the tests"
fi

EXITCODE=0
trap "EXITCODE=1" ERR
set +e

python -m pytest \
  --junitxml="${RAPIDS_TESTS_DIR}/junit-cucim.xml" \
  --numprocesses=8 \
  --dist=worksteal \
  ./python/cucim

if [[ -n "${CUPY_CACHE_DIR:-}" ]]; then
  rapids-logger "CuPy kernel cache ${CUPY_CACHE_DIR}: $(find "${CUPY_CACHE_DIR}" -type f | wc -l) files ($(du -sh "${CUPY_CACHE_DIR}" | cut -f1)) after the tests"
fi

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
