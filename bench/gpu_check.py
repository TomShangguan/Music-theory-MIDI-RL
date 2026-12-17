"""Check that ROCm PyTorch on this machine returns correct results.

Guards against ROCm/TheRock#8379, where GPU tensors silently come back
as zeros on Windows RX 9070 XT. Every GPU result is compared to CPU.
"""

import sys

import torch

print("torch", torch.__version__, "hip", torch.version.hip)
print("device_count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GiB {getattr(p, 'gcnArchName', '')}")
idx = next((i for i in range(torch.cuda.device_count()) if "9070" in torch.cuda.get_device_name(i)), None)
if idx is None:
    sys.exit("RX 9070 XT not visible")
dev = torch.device(f"cuda:{idx}")
ok = True


def check(name, gpu, cpu, tol):
    global ok
    err = (gpu.float().cpu() - cpu.float()).abs().max().item()
    good = err <= tol and gpu.float().abs().sum().item() > 0
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: max err {err:.3g}")


check("ones+1", torch.ones(1000, device=dev) + 1, torch.full((1000,), 2.0), 0)
check("arange", torch.arange(1000, device=dev), torch.arange(1000), 0)
x = torch.randn(512, 512)
check("h2d copy", x.to(dev) * 1.0, x, 0)
a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
check("fp32 matmul", a.to(dev) @ b.to(dev), a @ b, 1e-2)
check("bf16 matmul", a.to(dev).bfloat16() @ b.to(dev).bfloat16(), a.bfloat16().float() @ b.bfloat16().float(), 2.0)
check("softmax", torch.softmax(a.to(dev), -1), torch.softmax(a, -1), 1e-5)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
