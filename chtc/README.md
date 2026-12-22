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

### Watching progress from the access point

`--chirp_interval <seconds>` makes pretraining report its progress as job attributes through
[Chirp](https://htcondor.readthedocs.io/en/latest/man-pages/condor_chirp.html):

```bash
condor_submit chtc/pretrain_local.sub dataset=gb1 epochs=30 run_uuid=myrun01 \
    data_dir=/path/to/tarballs 'extra_args=--chirp_interval 60'
condor_q <cluster> -af:h ChirpEpoch ChirpMaxEpochs ChirpBatch ChirpBatchesPerEpoch \
    ChirpTrainLoss ChirpValLoss
```

`ChirpEpoch` counts from 0. `ChirpTrainLoss` is the loss of the latest reported batch, and
`ChirpValLoss` appears after the first validation. HTCondor forwards the values with its own
periodic job updates, so `condor_q` can lag the job by several minutes. The start and end of
training are also written to the job's event log.

If Chirp cannot be reached, the job warns once in `.err` and trains normally. Containers that
HTCondor runs with Docker can only reach it with `docker_network_type = host`.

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

## Multi-node pretraining

`pretrain_multinode.sub` runs source-model pretraining on two DGX Sparks with one GPU each,
using the same two-job procedure as the smoke test. The training code comes from the image,
so build and push an image from the commit you want to run and pass it as `image=`. The
wrapper `pretrain_multinode.sh` is sent with the job.

Submit node 0 with a new run UUID. Once it runs, its `.out` file prints the full
`condor_submit` command for node 1 (same UUID, dataset, epochs, seed, data_dir and image, plus
node 0's address); run that command from the same directory:

```bash
cd chtc
uuid=$(uuidgen | cut -c1-8)
condor_submit pretrain_multinode.sub node_rank=0 dataset=gb1 epochs=1 run_uuid=$uuid \
    data_dir=<dir with processed-gb1.tar.gz>
grep -A1 "Start node 1" pretrain_multinode_${uuid}_node0_*.out
```

`dataset=global` uses `args/pretrain_global.txt`; other datasets use
`args/pretrain_local.txt`. Training uses the first `splits/standard_*` directory in sorted
order, so both nodes pick the same split; the `.out` file names it. Extra
`train_source_model.py` arguments can be appended to `arguments` in the submit file.

Each node writes under `output/node<rank>/training_logs/<uuid>/`. Only node 0 writes
checkpoints, `metrics.csv`, `args.txt` and test metrics; node 1's directory stays empty.
Check that the run trained one model:

- both `.out` files report `World size 2 across 2 node(s), using DDP` and each rank's host;
- each rank's `train batches` is about half a single-process run's;
- the `parameter checksum` lines at the end of fit are identical on both nodes.

Resuming a multi-node run from a checkpoint is not supported yet: node 1 has no local
checkpoint and would restart from scratch.

To try the wrapper locally on CPU, run it twice from separate directories, each holding
`processed-<dataset>.tar.gz`, with `METL_DIR` pointing at a checkout and
`GLOO_SOCKET_IFNAME` set to the loopback interface (`lo0` on macOS, `lo` on Linux):

```bash
METL_DIR=~/metl uv run --project ~/metl bash ~/metl/chtc/pretrain_multinode.sh \
    0 29500 none avgfp 1 test01 1 --limit_train_batches 5
METL_DIR=~/metl uv run --project ~/metl bash ~/metl/chtc/pretrain_multinode.sh \
    1 29500 127.0.0.1 avgfp 1 test01 1 --limit_train_batches 5
```

## Linting

```bash
shellcheck chtc/*.sh
shfmt -i 4 -d chtc/*.sh
```
