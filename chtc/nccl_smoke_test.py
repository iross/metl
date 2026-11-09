"""Check that torchrun workers on separate machines can form a process group and talk.

Run under torchrun. Each rank prints where it is running, the ranks all_reduce a
rank-valued tensor and check the sum, then time an all_reduce of a METL-Global-sized
gradient buffer and report the bandwidth they achieved.
"""

import argparse
import datetime
import os
import platform
import socket
import time

import torch
import torch.cuda.nccl
import torch.distributed as dist

# Trainable parameters of METL-Global as configured in args/pretrain_global.txt.
METL_GLOBAL_PARAMS = 19_221_047


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["nccl", "gloo"],
        default="nccl",
        help="nccl for GPUs; gloo to test on CPU-only machines",
    )
    parser.add_argument(
        "--numel",
        type=int,
        default=METL_GLOBAL_PARAMS,
        help="float32 elements in the bandwidth test tensor",
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="untimed all_reduce iterations before timing"
    )
    parser.add_argument("--iters", type=int, default=20, help="timed all_reduce iterations")
    parser.add_argument(
        "--timeout_minutes",
        type=float,
        default=10,
        help="process group timeout for each collective",
    )
    args = parser.parse_args()
    if args.numel < 1 or args.iters < 1 or args.warmup < 0:
        parser.error("--numel and --iters must be at least 1, --warmup at least 0")
    return args


def outgoing_ip(master_addr: str, master_port: int) -> str:
    """Returns the local IP this machine uses to reach the master.

    Connecting a UDP socket sends no packets; it only selects the route.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((master_addr, master_port))
        return sock.getsockname()[0]


def select_device(backend: str) -> torch.device:
    if backend == "gloo":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "--backend nccl needs a CUDA GPU; use --backend gloo on CPU-only machines"
        )
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    return device


def describe(device: torch.device) -> str:
    master_addr = os.environ["MASTER_ADDR"]
    master_port = int(os.environ["MASTER_PORT"])
    fields = {
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "local_rank": os.environ["LOCAL_RANK"],
        "host": socket.gethostname(),
        "ip": outgoing_ip(master_addr, master_port),
        "arch": platform.machine(),
        "master": f"{master_addr}:{master_port}",
        "NCCL_SOCKET_IFNAME": os.environ.get("NCCL_SOCKET_IFNAME", "<unset>"),
        "GLOO_SOCKET_IFNAME": os.environ.get("GLOO_SOCKET_IFNAME", "<unset>"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    if device.type == "cuda":
        fields["nccl"] = ".".join(str(v) for v in torch.cuda.nccl.version())
    return " ".join(f"{key}={value}" for key, value in fields.items())


def check_all_reduce(device: torch.device) -> None:
    world_size = dist.get_world_size()
    tensor = torch.tensor([float(dist.get_rank())], device=device)
    dist.all_reduce(tensor)
    expected = world_size * (world_size - 1) / 2
    if tensor.item() != expected:
        raise RuntimeError(
            f"all_reduce of ranks 0..{world_size - 1} gave {tensor.item()}, expected {expected}"
        )
    print(f"rank {dist.get_rank()}: all_reduce check passed (sum={tensor.item():g})", flush=True)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_bandwidth(device: torch.device, numel: int, warmup: int, iters: int) -> None:
    """Times all_reduce of a float32 tensor and prints bandwidth from rank 0.

    Bus bandwidth scales algorithm bandwidth by 2(n-1)/n, the fraction of the buffer each
    rank sends in a ring all_reduce, so it is comparable to the link speed.
    """
    tensor = torch.ones(numel, dtype=torch.float32, device=device)
    for _ in range(warmup):
        dist.all_reduce(tensor)
    synchronize(device)
    dist.barrier()

    start = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(tensor)
    synchronize(device)
    elapsed = time.perf_counter() - start

    elapsed_t = torch.tensor([elapsed], dtype=torch.float64, device=device)
    dist.all_reduce(elapsed_t, op=dist.ReduceOp.MAX)
    if dist.get_rank() != 0:
        return

    world_size = dist.get_world_size()
    size_bytes = numel * tensor.element_size()
    seconds_per_iter = elapsed_t.item() / iters
    alg_gbps = size_bytes / seconds_per_iter / 1e9
    bus_gbps = alg_gbps * 2 * (world_size - 1) / world_size
    print(
        f"all_reduce bandwidth: size={size_bytes / 1e6:.1f}MB iters={iters} "
        f"time/iter={seconds_per_iter * 1e3:.2f}ms "
        f"algbw={alg_gbps:.2f}GB/s busbw={bus_gbps:.2f}GB/s ({bus_gbps * 8:.1f}Gbit/s)",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    device = select_device(args.backend)
    dist.init_process_group(
        backend=args.backend,
        timeout=datetime.timedelta(minutes=args.timeout_minutes),
        device_id=device if device.type == "cuda" else None,
    )
    try:
        print(describe(device), flush=True)
        check_all_reduce(device)
        measure_bandwidth(device, args.numel, args.warmup, args.iters)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
