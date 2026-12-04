# Second sweep: long rows on A100. Rows kernel with occupancy hints vs the long-rows path.
import cuda.tile as ct
import torch
import triton

from tilegym.ops.cutile import layer_norm as ln
from tilegym.ops.cutile.utils import next_power_of_2

dev = torch.device("cuda")
sms = torch.cuda.get_device_properties(dev).multi_processor_count
print("GPU", torch.cuda.get_device_name(dev), torch.cuda.get_device_capability(dev), "sms", sms, flush=True)
stream = torch.cuda.current_stream()
variants = {
    "none": ln._layer_norm_bwd_rows_kernel,
    "occ1": ln._layer_norm_bwd_rows_kernel.replace_hints(occupancy=1),
    "occ2": ln._layer_norm_bwd_rows_kernel.replace_hints(occupancy=2),
}


def bench(fn):
    try:
        fn()
        torch.cuda.synchronize()
        return triton.testing.do_bench(fn, warmup=10, rep=50)
    except Exception as e:
        print("   failed:", type(e).__name__, str(e)[:150], flush=True)
        return None


for dt in (torch.bfloat16, torch.float16):
    for C in (4096, 8192, 12288, 16384):
        M = 4096
        x = torch.randn(M, C, dtype=dt, device=dev)
        dy = torch.randn(M, C, dtype=dt, device=dev)
        w = torch.randn(C, dtype=dt, device=dev)
        dx = torch.empty_like(x)
        xf = x.float()
        mean = xf.mean(1).contiguous()
        rstd = torch.rsqrt(xf.var(1, unbiased=False) + 1e-5).contiguous()
        nbytes = 3 * x.numel() * x.element_size()
        tag = f"{str(dt)[6:]} C={C}"

        xt = x.clone().requires_grad_(True)
        wt = w.clone().requires_grad_(True)
        bt = torch.zeros(C, dtype=dt, device=dev, requires_grad=True)
        yt = torch.nn.functional.layer_norm(xt, (C,), wt, bt, 1e-5)
        ms = bench(lambda: torch.autograd.grad(yt, (xt, wt, bt), dy, retain_graph=True))
        print(f"{tag} torch {nbytes * 1e-6 / ms:.0f}", flush=True)

        yc = ln.layer_norm(xt, 1, 2, wt, bt, 1e-5)
        ms = bench(lambda: torch.autograd.grad(yc, (xt, wt, bt), dy, retain_graph=True))
        print(f"{tag} current-default {nbytes * 1e-6 / ms:.0f}", flush=True)

        tn = next_power_of_2(C)
        for vname, kern in variants.items():
            for gm in (1, 2):
                g = min(gm * sms, M)

                def f():
                    dw = torch.zeros(tn, dtype=torch.float32, device=dev)
                    db = torch.zeros(tn, dtype=torch.float32, device=dev)
                    ct.launch(stream, (g,), kern, (dx, dy, x, w, mean, rstd, dw, db, C, 0.0, 1, tn))

                ms = bench(f)
                if ms:
                    print(f"{tag} rows tm=1 {vname} grid={gm}xSM {nbytes * 1e-6 / ms:.0f}", flush=True)

        for bc in (1024, 2048):
            for vname, hint in (("none", None), ("occ1", 1), ("occ2", 2)):
                kern = ln._layer_norm_bwd_long_rows_dx_kernel
                if hint:
                    kern = kern.replace_hints(occupancy=hint)
                ms = bench(lambda: ct.launch(stream, (M,), kern, (dx, dy, x, w, mean, rstd, C, 0.0, bc)))
                if ms:
                    print(f"{tag} long dx bc={bc} {vname} {ms * 1000:.1f}us", flush=True)
