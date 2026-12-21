from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
M, N, K = map(int, sys.argv[2:])

out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

A = rng.integers(-8, 8, (M, K), dtype=np.int8)
B = rng.integers(-8, 8, (K, N), dtype=np.int8)

SA = rng.uniform(0.01, 0.11, M).astype(np.float32)
SB = rng.uniform(0.01, 0.11, N).astype(np.float32)
Bias = rng.standard_normal(N).astype(np.float32)

# High-precision reference, followed by FP32 epilogue.
Ref = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
Ref = SA[:, None] * Ref
Ref = SB[None, :] * Ref
Ref = Ref + Bias

for name, value in [
    ("A", A),
    ("B", B),
    ("SA", SA),
    ("SB", SB),
    ("Bias", Bias),
    ("Ref", Ref),
]:
    np.save(out / f"i8_{name}.npy", value)

print("M, N, K:", M, N, K)
print("A:", A.shape, A.dtype)
print("B:", B.shape, B.dtype)
print("C:", Ref.shape, Ref.dtype)
print("Wrote:", out)
