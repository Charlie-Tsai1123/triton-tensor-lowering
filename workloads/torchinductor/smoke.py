import torch


@torch.compile(
    backend="inductor",
    fullgraph=True,
)
def compiled_fn(x, y):
    a = x + y
    b = a * 2.0
    return b


def main():
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.randn(
        1024 * 1024,
        device="cuda",
        dtype=torch.float32,
    )

    y = torch.randn_like(x)

    z = compiled_fn(x, y)

    # Ensure first time compile/launch complete
    torch.cuda.synchronize()

    print("Output shape:", z.shape)
    print("Done")


if __name__ == "__main__":
    main()
