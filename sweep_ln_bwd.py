# Tile-config sweep for the cuTile layer_norm backward kernels. Not part of the PR.
# Prints GB/s (read x + dy, write dx) for each config so per-GPU settings can be picked.
import sys

import cuda.tile as ct
import torch
import triton

from tilegym.ops.cutile import layer_norm as ln
from tilegym.ops.cutile.utils import next_power_of_2

dev = torch.device("cuda")
dt = torch.bfloat16
sms = torch.cuda.get_device_properties(dev).multi_processor_count
cap = torch.cuda.get_device_capability(dev)
print("GPU", torch.cuda.get_device_name(dev), "cap", cap, "sms", sms, flush=True)
stream = torch.cuda.current_stream()


def bench(fn):
    try:
        fn()
        torch.cuda.synchronize()
        return triton.testing.do_bench(fn, warmup=10, rep=50)
    except Exception as e:
        print("   failed:", type(e).__name__, str(e)[:120], flush=True)
        return None


def gbps(x, ms):
    return 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)


def stats(x2):
    xf = x2.float()
    mean = xf.mean(1)
    rstd = torch.rsqrt(xf.var(1, unbiased=False) + 1e-5)
    return mean.contiguous(), rstd.contiguous()


def sweep_2d(M, C):
    x = torch.randn(M, C, dtype=dt, device=dev)
    dy = torch.randn(M, C, dtype=dt, device=dev)
    w = torch.randn(C, dtype=dt, device=dev)
    dx = torch.empty_like(x)
    mean, rstd = stats(x)
    res = []

    xt = x.clone().requires_grad_(True)
    wt = w.clone().requires_grad_(True)
    bt = torch.zeros(C, dtype=dt, device=dev, requires_grad=True)
    yt = torch.nn.functional.layer_norm(xt, (C,), wt, bt, 1e-5)
    ms = bench(lambda: torch.autograd.grad(yt, (xt, wt, bt), dy, retain_graph=True))
    if ms:
        print(f"2d C={C} torch {gbps(x, ms):.0f}", flush=True)

    tn = next_power_of_2(C)
    if tn <= 8192:
        for tm in (1, 2, 4, 8):
            if tm > 1 and tm * tn > 2048:
                continue
            for gm in (1, 2, 4):
                g = min(gm * sms, (M + tm - 1) // tm)

                def f():
                    dw = torch.zeros(tn, dtype=torch.float32, device=dev)
                    db = torch.zeros(tn, dtype=torch.float32, device=dev)
                    ct.launch(stream, (g,), ln._layer_norm_bwd_rows_kernel,
                              (dx, dy, x, w, mean, rstd, dw, db, C, 0.0, tm, tn))

                ms = bench(f)
                if ms:
                    print(f"2d C={C} rows tm={tm} grid={gm}xSM {gbps(x, ms):.0f}", flush=True)
                    res.append((gbps(x, ms), f"rows tm={tm} grid={gm}xSM"))

    best_dx = None
    for bc in (1024, 2048, 4096):
        if bc > tn:
            continue
        ms = bench(lambda: ct.launch(stream, (M,), ln._layer_norm_bwd_long_rows_dx_kernel,
                                     (dx, dy, x, w, mean, rstd, C, 0.0, bc)))
        if ms:
            print(f"2d C={C} long dx bc={bc} {ms*1000:.1f}us", flush=True)
            if best_dx is None or ms < best_dx[0]:
                best_dx = (ms, bc)
    best_dw = None
    for tm, tnn in ((32, 256), (16, 512), (64, 128), (8, 1024)):
        nct = (C + tnn - 1) // tnn
        for sm in (2, 4, 8):
            splits = max(1, min((M + tm - 1) // tm, (sm * sms) // nct))

            def f():
                dw = torch.zeros(nct * tnn, dtype=torch.float32, device=dev)
                db = torch.zeros(nct * tnn, dtype=torch.float32, device=dev)
                ct.launch(stream, (nct, splits), ln._layer_norm_bwd_long_rows_dwdb_kernel,
                          (dy, x, mean, rstd, dw, db, tm, tnn))

            ms = bench(f)
            if ms:
                print(f"2d C={C} long dwdb tile={tm}x{tnn} splits={sm}xSM {ms*1000:.1f}us", flush=True)
                if best_dw is None or ms < best_dw[0]:
                    best_dw = (ms, f"{tm}x{tnn} splits={sm}xSM")
    if best_dx and best_dw:
        total = best_dx[0] + best_dw[0]
        print(f"2d C={C} long best dx bc={best_dx[1]} + dwdb {best_dw[1]} {gbps(x, total):.0f}", flush=True)
        res.append((gbps(x, total), f"long dx bc={best_dx[1]} dwdb {best_dw[1]}"))
    if res:
        best = max(res)
        print(f"BEST 2d C={C}: {best[1]} {best[0]:.0f} GB/s", flush=True)


def sweep_3d(B, C, W):
    x = torch.randn(B, C, W, dtype=dt, device=dev)
    dy = torch.randn(B, C, W, dtype=dt, device=dev)
    w = torch.randn(C, dtype=dt, device=dev)
    dx = torch.empty_like(x)
    xf = x.float()
    mean = xf.mean(1).contiguous()
    rstd = torch.rsqrt(xf.var(1, unbiased=False) + 1e-5).contiguous()

    xt = x.clone().requires_grad_(True)
    wt = w.clone().requires_grad_(True)
    bt = torch.zeros(C, dtype=dt, device=dev, requires_grad=True)
    yt = torch.nn.functional.layer_norm(xt.transpose(1, 2), (C,), wt, bt, 1e-5).transpose(1, 2)
    ms = bench(lambda: torch.autograd.grad(yt, (xt, wt, bt), dy, retain_graph=True))
    if ms:
        print(f"3d W={W} torch {gbps(x, ms):.0f}", flush=True)

    best_dx = None
    for bc, bw in ((32, 128), (64, 64), (16, 128), (128, 32), (16, 64), (32, 64), (8, 128)):
        if bw > next_power_of_2(W):
            continue
        ms = bench(lambda: ct.launch(stream, (B, (W + bw - 1) // bw), ln._layer_norm_bwd_dx_kernel,
                                     (dx, dy, x, w, mean, rstd, C, 0.0, bc, bw)))
        if ms:
            print(f"3d W={W} dx bc={bc} bw={bw} {ms*1000:.1f}us", flush=True)
            if best_dx is None or ms < best_dx[0]:
                best_dx = (ms, f"bc={bc} bw={bw}")
    best_dw = None
    for bc, bw in ((32, 128), (64, 64), (16, 128), (128, 32), (16, 64)):
        if bw > next_power_of_2(W):
            continue
        nct = (C + bc - 1) // bc
        for sm in (2, 4, 8):
            splits = max(1, min(B, (sm * sms) // nct))

            def f():
                dw = torch.zeros(nct * bc, dtype=torch.float32, device=dev)
                db = torch.zeros(nct * bc, dtype=torch.float32, device=dev)
                ct.launch(stream, (nct, splits), ln._layer_norm_bwd_dwdb_kernel,
                          (dy, x, mean, rstd, dw, db, W, bc, bw))

            ms = bench(f)
            if ms:
                print(f"3d W={W} dwdb bc={bc} bw={bw} splits={sm}xSM {ms*1000:.1f}us", flush=True)
                if best_dw is None or ms < best_dw[0]:
                    best_dw = (ms, f"bc={bc} bw={bw} splits={sm}xSM")
    if best_dx and best_dw:
        total = best_dx[0] + best_dw[0]
        print(f"BEST 3d W={W}: dx {best_dx[1]} + dwdb {best_dw[1]} {gbps(x, total):.0f} GB/s", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "2d"):
        for C in (512, 1024, 2048, 4096, 8192, 12288, 16384):
            sweep_2d(4096, C)
    if which in ("all", "3d"):
        for W in (256, 1024, 4096):
            sweep_3d(32, 256, W)
