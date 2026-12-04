# Where does CPU time go in one cuTile layer_norm backward call? Not part of the PR.
import cProfile
import pstats
import time

import torch

import tilegym

from tilegym.ops.cutile import layer_norm as ln

dev = torch.device("cuda")
M, C = 4096, 4096
x = torch.randn(M, C, dtype=torch.bfloat16, device=dev, requires_grad=True)
w = torch.randn(C, dtype=torch.bfloat16, device=dev, requires_grad=True)
b = torch.zeros(C, dtype=torch.bfloat16, device=dev, requires_grad=True)
dy = torch.randn(M, C, dtype=torch.bfloat16, device=dev)

import tilegym.suites.liger  # noqa: F401

y = ln.layer_norm(x, 1, 2, w, b, 1e-5)
yt = torch.nn.functional.layer_norm(x, (C,), w, b, 1e-5)
yl = tilegym.suites.liger.layer_norm(x, w, b, 1e-5, backend="cutile")
for _ in range(5):
    torch.autograd.grad(y, (x, w, b), dy, retain_graph=True)
    torch.autograd.grad(yt, (x, w, b), dy, retain_graph=True)
    torch.autograd.grad(yl, (x, w, b), dy, retain_graph=True)
torch.cuda.synchronize()

for name, out in (("cutile", y), ("torch", yt), ("liger-cutile", yl)):
    n = 50
    t = time.perf_counter()
    for _ in range(n):
        torch.autograd.grad(out, (x, w, b), dy, retain_graph=True)
    cpu = (time.perf_counter() - t) / n * 1e6
    torch.cuda.synchronize()
    tot = (time.perf_counter() - t) / n * 1e6
    print(f"{name}: cpu launch time per call {cpu:.0f}us, wall per call {tot:.0f}us", flush=True)

pr = cProfile.Profile()
pr.enable()
for _ in range(50):
    torch.autograd.grad(y, (x, w, b), dy, retain_graph=True)
pr.disable()
torch.cuda.synchronize()
pstats.Stats(pr).sort_stats("tottime").print_stats(20)
