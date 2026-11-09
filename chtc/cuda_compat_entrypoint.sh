#!/bin/bash
# Use the image's CUDA forward-compatibility libcuda only when the host did not mount its
# own driver libraries into the container. Hosts that do mount them keep their driver.
set -euo pipefail

compat_dir=/usr/local/cuda-13.2/compat

if ! ldconfig -p | grep 'libcuda\.so\.1 ' >/dev/null; then
    echo "cuda_compat_entrypoint: no host libcuda; using ${compat_dir}" >&2
    export LD_LIBRARY_PATH="${compat_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

exec "$@"
