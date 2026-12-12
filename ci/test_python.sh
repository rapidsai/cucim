#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Common setup steps shared by Python test jobs

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Downloading artifacts from previous jobs"
CPP_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_cpp libcucim cucim --cuda "$RAPIDS_CUDA_VERSION")")
PYTHON_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_python cucim cucim --stable --cuda "$RAPIDS_CUDA_VERSION")")

rapids-logger "Generate Python testing dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_python \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch);py=${RAPIDS_PY_VERSION}" \
  --prepend-channel "${CPP_CHANNEL}" \
  --prepend-channel "${PYTHON_CHANNEL}" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${PWD}/test-results"}
RAPIDS_COVERAGE_DIR=${RAPIDS_COVERAGE_DIR:-"${PWD}/coverage-results"}
mkdir -p "${RAPIDS_TESTS_DIR}" "${RAPIDS_COVERAGE_DIR}"

# CI provides CUPY_CACHE_DIR through the reusable workflow's cache-environment input.
# Resolve a workspace-relative value before changing working directories.
if [[ -n "${CUPY_CACHE_DIR:-}" ]]; then
  if [[ "${CUPY_CACHE_DIR}" != /* ]]; then
    CUPY_CACHE_DIR="$(realpath -m "${CUPY_CACHE_DIR}")"
  fi
  export CUPY_CACHE_DIR
  mkdir -p "${CUPY_CACHE_DIR}"
  rapids-logger "CuPy kernel cache ${CUPY_CACHE_DIR}: $(find "${CUPY_CACHE_DIR}" -type f | wc -l) files before the tests"
fi

rapids-print-env

rapids-logger "Check GPU usage"
nvidia-smi

EXITCODE=0
trap "EXITCODE=1" ERR
set +e

rapids-logger "pytest cucim"
pushd python/cucim
timeout --verbose 40m pytest \
  --cache-clear \
  --junitxml="${RAPIDS_TESTS_DIR}/junit-cucim.xml" \
  --numprocesses=8 \
  --dist=worksteal \
  --cov-config=.coveragerc \
  --cov=cucim \
  --cov-report=xml:"${RAPIDS_COVERAGE_DIR}/cucim-coverage.xml" \
  --cov-report=term \
  -v \
  src \
  tests/unit \
  tests/performance
popd

if [[ -n "${CUPY_CACHE_DIR:-}" ]]; then
  rapids-logger "CuPy kernel cache ${CUPY_CACHE_DIR}: $(find "${CUPY_CACHE_DIR}" -type f | wc -l) files ($(du -sh "${CUPY_CACHE_DIR}" | cut -f1)) after the tests"
fi

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
