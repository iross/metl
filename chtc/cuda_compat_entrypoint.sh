#!/bin/bash
# Fill in NVIDIA driver libraries the host did not mount into the container (dgx-spark1 passes
# GPU devices without them). Hosts that do mount them keep their own driver libraries.
#   libcuda: CUDA forward-compatibility build, works over older kernel drivers.
#   NVML:    must match the kernel driver exactly, so it is used only on a matching host.
set -euo pipefail

compat_dir=/usr/local/cuda-13.2/compat
nvml_dir=/usr/local/nvidia-ml
driver_version_file=/proc/driver/nvidia/version

log() {
    echo "cuda_compat_entrypoint: $*" >&2
}

prepend_library_path() {
    export LD_LIBRARY_PATH="$1${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
}

host_has_library() {
    ldconfig -p | grep "$1 " >/dev/null
}

if ! host_has_library 'libcuda\.so\.1'; then
    log "no host libcuda; using ${compat_dir}"
    prepend_library_path "${compat_dir}"
fi

if ! host_has_library 'libnvidia-ml\.so\.1' && [ -e "${nvml_dir}/libnvidia-ml.so.1" ]; then
    if [ -r "${driver_version_file}" ] &&
        ! grep -q " ${METL_NVML_VERSION} " "${driver_version_file}"; then
        log "no host NVML, and the kernel driver is not ${METL_NVML_VERSION}; NCCL will fail:"
        log "$(head -1 "${driver_version_file}")"
    else
        log "no host NVML; using ${nvml_dir} (${METL_NVML_VERSION})"
        prepend_library_path "${nvml_dir}"
    fi
fi

exec "$@"
