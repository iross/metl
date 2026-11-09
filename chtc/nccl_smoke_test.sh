#!/bin/bash
# Run nccl_smoke_test.py as one node of a two-node torchrun job.
# Node 0 hosts the rendezvous on <master_port> and waits up to RDZV_JOIN_TIMEOUT seconds for
# node 1. Node 1 needs node 0's address, which node 0 prints at startup.
# nccl_smoke_test.py must sit next to this script. Extra arguments are passed to it.
set -euo pipefail

usage() {
    echo "usage: $0 <node_rank 0|1> <master_port> [<master_addr> (required for node 1)] [args...]" >&2
    exit 1
}

[ $# -ge 2 ] || usage
node_rank=$1
master_port=$2
shift 2

case "${node_rank}" in
0)
    master_addr=$(hostname)
    # Accept and ignore a placeholder master_addr so one submit file serves both nodes.
    if [ $# -ge 1 ] && [ "$1" = "none" ]; then shift; fi
    ;;
1)
    [ $# -ge 1 ] && [ "$1" != "none" ] || usage
    master_addr=$1
    shift
    ;;
*) usage ;;
esac

smoke_test="$(dirname "$(readlink -f "$0")")/nccl_smoke_test.py"

echo "METL image revision: ${METL_GIT_SHA:-unknown}"
echo "node_rank=${node_rank} host=$(hostname) arch=$(uname -m)"
printf 'addresses: '
python -c 'import socket; print(sorted({a[4][0] for a in socket.getaddrinfo(socket.gethostname(), 0)}))'
echo "interfaces: $(cd /sys/class/net && echo *)"
if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
if [ "${node_rank}" = 0 ]; then
    echo "Start node 1 with: master_addr=${master_addr} master_port=${master_port}"
fi

export NCCL_DEBUG=${NCCL_DEBUG:-INFO}

# Static rendezvous: node 0 is always rank 0 and hosts the store at master_addr:master_port.
torchrun \
    --nnodes 2 \
    --node-rank "${node_rank}" \
    --nproc-per-node "${NPROC_PER_NODE:-1}" \
    --master-addr "${master_addr}" \
    --master-port "${master_port}" \
    --rdzv-conf "timeout=${RDZV_JOIN_TIMEOUT:-3600}" \
    "${smoke_test}" "$@"
