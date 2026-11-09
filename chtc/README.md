# Running METL on CHTC

This directory holds the container image and job scripts for training METL on
[CHTC](https://chtc.cs.wisc.edu/) and the OSPool. The image is built from this repository's
checkout, so each image corresponds to one git commit.

| file | purpose |
|---|---|
| `Dockerfile` | image with the `uv.lock` environment, METL's code, data and the full PDB set from metl-pub |
| `Dockerfile.dockerignore` | build context exclusions for that Dockerfile |
| `pretrain_local.sh` | pretrain METL-Local on `processed-<dataset>.tar.gz` |
| `pretrain_global.sh` | pretrain METL-Global on `processed-global.tar.gz` |
| `finetune.sh` | finetune the bundled avGFP model on the bundled avGFP DMS data |
| `pretrain_local.sub` | example HTCondor submit file for `pretrain_local.sh` |
| `nccl_smoke_test.py` | checks that torchrun workers on two machines can all_reduce, and measures bandwidth |
| `nccl_smoke_test.sh` | runs `nccl_smoke_test.py` as one node of a two-node torchrun job |
| `nccl_smoke_test.sub` | submit file for the two-node smoke test on DGX Sparks (aarch64) |

The image ships the repository at `/workspace/metl`. The scripts run in the job sandbox, link
`data/` from the image, and write logs and checkpoints to `./output`, which HTCondor transfers
back. Arguments after the required ones are passed through to the training script.

## Dependencies

The image runs `uv sync --frozen`, so it has the same packages as local development and CI.
On Linux, torch comes from the PyTorch CUDA 13.0 wheel index for both amd64 and arm64
(e.g. DGX Spark). Those wheels bundle the CUDA libraries, so the image has no CUDA base;
execute nodes need an NVIDIA driver that supports CUDA 13.0.

## Building the image

Build from the repository root, tagged with the commit SHA. Commit first so the tag and the
image contents match.

```bash
sha=$(git rev-parse --short HEAD)
docker buildx build \
    --platform linux/amd64,linux/arm64 \
    -f chtc/Dockerfile \
    --build-arg GIT_SHA="$(git rev-parse HEAD)" \
    -t <registry>/metl:"${sha}" \
    --push .
```

Inside a container, `$METL_GIT_SHA` holds the commit, and the job scripts print it at startup.

To update the PDB files, change `METL_PUB_REF` in the Dockerfile to a metl-pub commit.

## Producing the .sif

On an access point, convert the pushed image and copy it to OSDF:

```bash
apptainer build metl-"${sha}".sif docker://<registry>/metl:"${sha}"
```

`apptainer build` fetches the image for the access point's architecture. For DGX Sparks
(aarch64) on an x86_64 access point, ask for the arm64 image explicitly:

```bash
apptainer build --arch arm64 metl-"${sha}"-arm64.sif docker://<registry>/metl:"${sha}"
```

Set `container_image` in the submit file to the uploaded `.sif`.

## Submitting

```bash
condor_submit chtc/pretrain_local.sub dataset=gb1 epochs=30 run_uuid=myrun01 data_dir=/path/to/tarballs
```

## Two-node smoke test

`nccl_smoke_test.sub` checks that two DGX Sparks can form a NCCL process group before running
multi-node training. It uses a `docker://` image directly, so no `.sif` is needed; the execute
node pulls the image's aarch64 variant. The scripts are sent with the job, so an image built
before they existed works too. Submit from the directory holding the scripts.

The two jobs are scheduled independently: node 0 hosts the torchrun rendezvous and waits up to
an hour (`RDZV_JOIN_TIMEOUT` seconds) for node 1.

```bash
cd chtc
condor_submit nccl_smoke_test.sub node_rank=0
# once node 0 runs, its .out file prints "Start node 1 with: master_addr=<host> master_port=<port>"
condor_submit nccl_smoke_test.sub node_rank=1 master_addr=<host>
```

If the hostname does not resolve from node 1, pass one of the addresses node 0 prints instead.
Both nodes print their host, IPs, network interfaces and architecture, and run with
`NCCL_DEBUG=INFO`. Node 0 reports the all_reduce bandwidth for a METL-Global-sized gradient
(19.2M float32 values, 77 MB).

To try it without a GPU, run two local processes with the gloo backend:

```bash
uv run torchrun --nproc-per-node 2 chtc/nccl_smoke_test.py --backend gloo
```

## Linting

```bash
shellcheck chtc/*.sh
shfmt -i 4 -d chtc/*.sh
```
