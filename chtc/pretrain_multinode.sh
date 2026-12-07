#!/bin/bash
# Run one node of a two-node METL source-model pretraining job under torchrun.
# Node 0 hosts the rendezvous on <master_port> and waits up to RDZV_JOIN_TIMEOUT seconds for
# node 1. Node 1 needs node 0's address, which node 0 prints at startup.
# processed-<dataset>.tar.gz must be in the job sandbox on both nodes. dataset=global uses
# args/pretrain_global.txt; any other dataset uses args/pretrain_local.txt.
# Training uses the first <dataset>/splits/standard_* directory in sorted order, so both nodes
# pick the same split.
# Extra arguments are passed to train_source_model.py.
set -euo pipefail

usage() {
    echo "usage: $0 <node_rank 0|1> <master_port> <master_addr|none> <dataset> <epochs>" \
        "<run_uuid> <random_seed> [train_source_model.py args...]" >&2
    echo "master_addr is required for node 1; node 0 uses its own hostname" >&2
    exit 1
}

[ $# -ge 7 ] || usage
node_rank=$1
master_port=$2
master_addr=$3
dataset=$4
epochs=$5
run_uuid=$6
random_seed=$7
shift 7

case "${node_rank}" in
0) master_addr=$(hostname) ;;
1) [ "${master_addr}" != "none" ] || usage ;;
*) usage ;;
esac

# The image's checkout; override to run a different checkout (e.g. for local testing).
metl_dir=${METL_DIR:-/workspace/metl}

echo "METL image revision: ${METL_GIT_SHA:-unknown}"
echo "node_rank=${node_rank} host=$(hostname) arch=$(uname -m) run_uuid=${run_uuid}"
if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
if [ "${node_rank}" = 0 ]; then
    # SUBMIT_DATA_DIR and SUBMIT_IMAGE are set by pretrain_multinode.sub
    echo "Start node 1 with:"
    echo "  condor_submit pretrain_multinode.sub node_rank=1 master_addr=${master_addr}" \
        "master_port=${master_port} run_uuid=${run_uuid} dataset=${dataset} epochs=${epochs}" \
        "random_seed=${random_seed} data_dir=${SUBMIT_DATA_DIR:-.} image=${SUBMIT_IMAGE:-unknown}"
fi

mkdir -p "${dataset}"
tar -xzf "processed-${dataset}.tar.gz" -C "${dataset}" --strip-components=1
rm "processed-${dataset}.tar.gz"

shopt -s nullglob
split_dirs=("${dataset}"/splits/standard_*/)
if [ ${#split_dirs[@]} -eq 0 ]; then
    echo "no standard_* split directory in ${dataset}/splits" >&2
    exit 1
fi
split_dir=${split_dirs[0]%/}
echo "Using split ${split_dir}"

if [ "${dataset}" = global ]; then
    args_file="${metl_dir}/args/pretrain_global.txt"
else
    args_file="${metl_dir}/args/pretrain_local.txt"
fi

# train_source_model.py resolves PDB files under ./data
ln -sfn "${metl_dir}/data" data

export NCCL_DEBUG=${NCCL_DEBUG:-INFO}

# Static rendezvous: node 0 is always rank 0 and hosts the store at master_addr:master_port.
# Each node logs under its own directory so both can transfer output/ back without clobbering.
torchrun \
    --nnodes 2 \
    --node-rank "${node_rank}" \
    --nproc-per-node "${NPROC_PER_NODE:-1}" \
    --master-addr "${master_addr}" \
    --master-port "${master_port}" \
    --rdzv-conf "timeout=${RDZV_JOIN_TIMEOUT:-3600}" \
    "${metl_dir}/code/train_source_model.py" "@${args_file}" \
    --ds_fn "${PWD}/${dataset}/${dataset}.db" \
    --split_dir "${PWD}/${split_dir}" \
    --max_epochs "${epochs}" \
    --uuid "${run_uuid}" \
    --random_seed "${random_seed}" \
    --log_dir_base "output/node${node_rank}/training_logs" \
    --enable_progress_bar false \
    "$@"
