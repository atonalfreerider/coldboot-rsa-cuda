# Cold-Boot RSA-2048 & RSA-4096 Incomplete-Information Decryption — HN & X Posts

**GitHub Release `v1.0.0`:** https://github.com/atonalfreerider/coldboot-rsa-cuda/releases/tag/v1.0.0  
**1-Click Colab Notebook:** https://colab.research.google.com/github/atonalfreerider/coldboot-rsa-cuda/blob/main/colab/ColdBoot_RSA_A100_SOTA_Benchmark.ipynb  
**Verified Results JSON:** https://github.com/atonalfreerider/coldboot-rsa-cuda/blob/main/results/coldboot_l4_sota_results.json  

---

## 1. Hacker News (`Show HN`)

### Title (76 chars)
```text
Show HN: Decrypting 79.2%-erased RSA-2048 keys in 74s on a single 72W L4 GPU
```

### URL
```text
https://github.com/atonalfreerider/coldboot-rsa-cuda/releases/tag/v1.0.0
```

### Author Comment (HN Plain-Text Format, verified <= 4,000 CRLF chars)
```text
Hi HN,

We built and benchmarked an open-source, zero-multiply CUDA solver for cold-boot RSA-2048 and RSA-4096 (e = 65537) private-key reconstruction from incomplete memory dumps (Heninger & Shacham, CRYPTO 2009), running head-to-head against Classic GMP multi-core Heninger-Shacham CPU SOTA on the exact same Google Colab VM (12 Xeon vCPUs, 52 GiB RAM, 1x 72W NVIDIA L4 23 GB GPU).

The Problem (Hidden Message with Incomplete Information):
An attacker intercepts a real RSA-2048 or RSA-4096 ciphertext (e = 65537) plus a cold-boot DRAM dump of the 5 RSA-CRT private components (p, q, d, dp, dq) where only a random fraction delta of bits survive. Heninger & Shacham (CRYPTO 2009) established ~27% known bits (73% erased) as the practical threshold; below ~22%, the branching tree explodes into millions to billions of partial key states.

Three Algorithmic & GPU Improvements (hs_cuda_decrypt.cu):
1. Exact int32_t Residual Lifting for (d, dp, dq): For e = 65537, the running carries (1 + kp*(p-1) - e*dp)/2^j stay strictly inside |r| < 200,000—fitting in a single int32_t register. This replaces three O(K^2) multi-precision modular multiplications per bit with 3-4 integer instructions each, yielding 2.9x-32.1x pure algorithmic speedup on the exact same 12-core CPU.
2. Zero-Multiply Incremental R_pq Lifting: Maintaining shifted unsigned R_pq = (N - p*q) >> i mod 2^(h-i) deduces q_i with 1 XOR and updates R_pq with <= 2 linear subtractions + 1 bit shift (zero multiplications).
3. Zero-OOM Hybrid GPU Wavefront Stack: Each GPU thread expands a 4-bit subtree locally in registers/L1, spilling excess waves to a bounded host stack so memory never overflows even across 3.42 billion states.

Zero-cheating setup: On every test, exact (k, kp, kq) are recovered strictly from the decayed dump (solving x^2 - (1 + k(N-1))x - k = 0 mod 65537 in ~25 ms), and the recovered primes decrypt the hidden ciphertext verbatim.

Apples-to-Apples Results (Same 12-vCPU Xeon + 1x 72W NVIDIA L4 VM):
- RSA-2048 @ 27% known (73.7% erased, 10k nodes): Classic 12c GMP 9.0 ms -> Zero-Mul 12c CPU 1.0 ms (8.7x pure alg speedup; GPU alloc overhead ~245 ms).
- RSA-2048 @ 24% known (76.7% erased, 29k nodes): Classic 12c GMP 117.2 ms -> Zero-Mul 12c CPU 3.7 ms (32.1x pure alg speedup).
- RSA-2048 @ 22% known (79.0% erased, 4.66M nodes): Classic 12c GMP 1.83 s -> Zero-Mul 12c CPU 0.437 s -> 1x L4 GPU 0.278 s (6.56x vs 12c GMP).
- RSA-4096 @ 22% known (78.7% erased, 48.2M nodes): Classic 1c GMP 36.68 s / 12c GMP 12.94 s -> Zero-Mul 12c CPU 4.49 s -> 1x L4 GPU 1.40 s (9.27x vs 12c GMP; 26.3x vs 1c).
- RSA-2048 @ 20.98% known (79.02% erased, 110.3M nodes): Classic 12c GMP 61.22 s (4.33 Mn/s) -> Zero-Mul 12c CPU 5.92 s (10.3x) -> 1x L4 GPU 4.42 s (13.87x vs 12c GMP).
- RSA-2048 @ 20.82% known (79.18% erased, 3,415,742,240 nodes): Classic 12c GMP OOM/Failed (~13 min est); Zero-Mul 12c CPU TIMED OUT (>180 s at 21.9 Mn/s); 1x 72W L4 GPU SOLVED & DECRYPTED VERBATIM in 74.24 s (46.01 Mnodes/s).

Honest crossover: For small trees (<1M nodes), our Zero-Mul CPU algorithm beats Classic GMP by 5x-32x and beats GPU due to ~180 ms CUDA buffer allocation. Once erasures hit >=78% and trees scale to 5M-3.4B nodes, the 72W L4 sustains up to 46.0 Mnodes/s—10.6x Classic 12-core GMP throughput—and cracks 79.2%-erased RSA-2048 keys where both 12-core CPU baselines fail/timeout.

Prior art: Halderman et al. (2008) for cold-boot attacks; Heninger & Shacham (CRYPTO 2009) and rsabits for RSA-CRT reconstruction. All code, raw 41.7 KB JSON telemetry, and a 1-click Colab notebook are MIT-licensed:

Repo & Release: https://github.com/atonalfreerider/coldboot-rsa-cuda/releases/tag/v1.0.0
1-click Colab: https://colab.research.google.com/github/atonalfreerider/coldboot-rsa-cuda/blob/main/colab/ColdBoot_RSA_A100_SOTA_Benchmark.ipynb
```

---

## 2. X (Twitter) — 5-Post Thread (All verified <= 280 chars)

### Post 1/5
```text
1/5 New apples-to-apples decryption milestone with Gemini Neon:

We decrypted a real RSA-2048 (e=65537) ciphertext with 79.18% of its private key erased (only 20.82% known)—searching 3.42 BILLION states in 74.2 s on a single 72W NVIDIA L4 GPU.

https://github.com/atonalfreerider/coldboot-rsa-cuda/releases/tag/v1.0.0
```

### Post 2/5
```text
2/5 Apples-to-apples vs. Classic Heninger–Shacham (CRYPTO 2009 / rsabits) GMP CPU SOTA on the same Colab VM (12 Xeon vCPUs + 1x L4):
• RSA-4096 (78.7% erased, 48M nodes): 12.94 s -> 1.40 s L4 (9.3x; 26.3x vs 1c)
• RSA-2048 (79.0% erased): 61.22 s -> 4.42 s (13.9x)
```

### Post 3/5
```text
3/5 At 79.18% erased (3.42B nodes, far below Heninger–Shacham's classic 27% known-bit threshold):
• Classic 12c GMP CPU SOTA: OOM / failed (~13 min est)
• Our Zero-Mul 12c CPU: timed out (>180 s, 21.9 Mn/s)
• Our 1x 72W L4 GPU: SOLVED & DECRYPTED in 74.24 s (46.0 Mnodes/s)!
```

### Post 4/5
```text
4/5 Algorithmic breakthrough (hs_cuda_decrypt.cu):
• Exact int32_t residual lifting for (d, dp, dq) replaces 3 O(K^2) mults/bit with 3-4 int ops (2.9x–32.1x pure algorithmic speedup even on CPU!)
• Zero-multiply R_pq lifting
• Zero-OOM GPU wavefront stack (no RAM blowup).
```

### Post 5/5
```text
5/5 Honest crossover: <1M nodes, our Zero-Mul CPU wins (1–4 ms); >2M nodes (>=78% erased), the 72W L4 dominates up to 46 Mnodes/s.

Built on Halderman et al. (2008) & Heninger–Shacham (CRYPTO 2009). Reproduce in 1 click on Colab:
https://colab.research.google.com/github/atonalfreerider/coldboot-rsa-cuda/blob/main/colab/ColdBoot_RSA_A100_SOTA_Benchmark.ipynb
```
