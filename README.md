# Cold-Boot RSA-2048 & RSA-4096 Incomplete-Information Decryption on NVIDIA A100 (`coldboot-rsa-cuda`)

**Authors:** John Voorhees and Google Neon (November 29, 2026)  
**Colab A100 Benchmark Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atonalfreerider/coldboot-rsa-cuda/blob/main/colab/ColdBoot_RSA_A100_SOTA_Benchmark.ipynb)

## Overview

An open-source, apples-to-apples benchmark and CUDA A100 decryption suite for **RSA-2048 and RSA-4096 (`e = 65537`) private-key reconstruction from incomplete cold-boot memory dumps** (Heninger & Shacham, CRYPTO 2009 — reconstructing $(p, q, d, d_p, d_q)$ when only a random fraction $\delta$ of bits survive and $1 - \delta$ of the private key is erased).

### Algorithmic & GPU Innovations (`hs_cuda_decrypt.cu`)

1. **Exact `int32_t` Residual Lifting for $(d, d_p, d_q)$:** Replaces three $O(K^2)$ multi-precision modular multiplications per bit with three single-register `int32_t` updates (3–4 integer instructions each; $|r| < 2 \times 10^5$ for $e = 65537$).
2. **Zero-Multiply Incremental $R_{pq}$ Lifting:** Maintains the shifted unsigned residual $R_{pq} = (N - pq) \gg i \pmod{2^{h-i}}$, deducing $q_i$ in 1 XOR and updating $R_{pq}$ with at most 2 linear subtractions + 1 bit shift (**zero multiplications**).
3. **Zero-OOM Hybrid GPU Wavefront Stack:** Expands multi-bit (`step = 4`) subtrees inside GPU threads with zero global-memory traffic during local DFS, spilling excess frontier waves to a bounded host stack so memory never overflows even at $\delta \le 20\%$ (`80%` of the private key erased).

### Apples-to-Apples Baselines Included

All three solvers run on the **exact same Colab A100 High-RAM VM** on identical `e = 65537` RSA-2048 / RSA-4096 cold-boot instances (with zero-cheating $(k, k_p, k_q)$ recovery strictly from the incomplete dump):

- `hs_cpu_classic_gmp.cpp` — Classic Heninger–Shacham (CRYPTO 2009 / `rsabits`-style) GMP multi-precision Hensel lifting (1-core & OpenMP multi-core CPU).
- `hs_cuda_decrypt.cu` (`-DCPU_MODE`) — Our zero-multiply `int32_t` residual algorithm on OpenMP multi-core CPU (isolating pure algorithmic speedup).
- `hs_cuda_decrypt.cu` (CUDA) — Our zero-multiply incremental wavefront engine on NVIDIA A100.

## License

MIT License — see `LICENSE`.
