import torch

@torch.compile
def f(x):
    return x + 1.0

x = torch.randn((4, 8), device="cuda")
y = f(x)

torch.testing.assert_close(y, x + 1.0)