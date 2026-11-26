# CUDA Moments Lab

Compute count, mean, and variance in parallel without subtracting two large raw moments. The CUDA implementation uses a grid-stride first pass with one partial per block, then reduces those partials in a second pass. Both passes use the same pairwise Welford/Chan merge as the portable C++ implementation.

For groups A and B, let `d = mean_B - mean_A` and `n = n_A + n_B`. The combined mean is `mean_A + d * n_B / n`; the combined sum of squared deviations is `M2_A + M2_B + d² * n_A * n_B / n`. Population variance is `M2/n` for nonempty input; sample variance is `M2/(n-1)` for at least two samples. Empty input returns an identity record, not a variance of zero.

## Run the checks

Portable CPU check (C++17):

```sh
bash check-cpu.sh
```

CUDA check (NVIDIA GPU, compatible driver and CUDA Toolkit):

```sh
nvcc -O2 -std=c++17 -arch=sm_75 cuda_check.cu -o cuda_check
./cuda_check
compute-sanitizer --tool memcheck ./cuda_check
```

The shifted two-pass oracle is independent of the merge formula and is checked against a known analytic result. Both executables cover identity, singleton, constant data, ordinary inputs and values offset by 10¹². Sizes 255–257 straddle one block; 300,011 exceeds the grid-size cap, covering grid-stride processing when run on CUDA. The tolerance is specific to these fixtures; it is not a general error bound. Floating-point results can vary with reduction order and hardware.

## Boundaries

Finite inputs with representable intermediate results are assumed. This is an in-memory demonstration, not a streaming or multiprecision library. Each block uses a shared-memory tree and synchronization at every tree level; it does not attempt warp-specialized optimization. The CPU checks passed locally. The CUDA executable was compiled and linked with NVIDIA CUDA 13.0.2 (nvcc 13.0.88), targeting sm_75. Change the architecture flag to match your GPU when needed. No CUDA device was available to validate kernel execution, memory safety, or performance.

The tests use synthetic data; GPU execution is not yet verified.
