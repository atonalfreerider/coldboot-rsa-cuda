// ============================================================================
// hs_cuda_decrypt.cu  (v2: 64-Bit Limbs + Reversible In-Place Deep GPU DFS)
// Zero-Multiply Incremental CUDA Heninger-Shacham RSA Cold-Boot Decryption Engine
// Authors: John Voorhees and Google Neon (November 2026)
// Repo: https://github.com/atonalfreerider/coldboot-rsa-cuda
//
// v2 Breakthroughs (Built to Smash the <20% Known-Bit / >80% Erased Barrier):
//   1. Native 64-bit limbs (K64 = 16 for RSA-2048, K64 = 32 for RSA-4096):
//      Cuts R_pq inner-loop iterations in HALF vs 32-bit limbs.
//   2. Reversible In-Place apply_bit() / undo_bit() Deep In-Thread DFS:
//      Eliminates per-node State<K> memcpy during subtree search! Each GPU
//      thread holds ONE State64<K64> + a tiny 16 B/depth UndoEntry stack,
//      enabling deep 12-to-16-bit local DFS waves with ZERO global memory
//      traffic and ZERO host stack blowup even at >80% erased!
//   3. Exact int32_t Residual Lifting for (d, dp, dq) + Zero-Multiply R_pq.
//   4. Hard memory cap & timeout guard (zero OOM risk).
//
// Build GPU (A100/H100/L4):
//   nvcc -O3 -std=c++17 -arch=native hs_cuda_decrypt.cu -o hs_cuda_decrypt
//
// Build CPU (OpenMP multi-core exact same v2 algorithm):
//   g++ -O3 -fopenmp -std=c++17 -DCPU_MODE -x c++ hs_cuda_decrypt.cu -o hs_cpu_zeromul
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef MAX_HALF_LIMBS64
#define MAX_HALF_LIMBS64 32 // 32 x 64-bit = 2048-bit primes -> RSA-2048 (K64=16) & RSA-4096 (K64=32)
#endif

#ifndef CPU_MODE
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CONST_MEM __constant__
#define NO_UNROLL _Pragma("unroll 1")
#else
#include <omp.h>
#define HD
#define CONST_MEM
#define NO_UNROLL
#endif

struct InstanceParams {
    uint64_t N_lo[MAX_HALF_LIMBS64];
    uint64_t mp[MAX_HALF_LIMBS64];
    uint64_t vp[MAX_HALF_LIMBS64];
    uint64_t mq[MAX_HALF_LIMBS64];
    uint64_t vq[MAX_HALF_LIMBS64];
    uint64_t md[MAX_HALF_LIMBS64 + 1];
    uint64_t vd[MAX_HALF_LIMBS64 + 1];
    uint64_t mdp[MAX_HALF_LIMBS64 + 1];
    uint64_t vdp[MAX_HALF_LIMBS64 + 1];
    uint64_t mdq[MAX_HALF_LIMBS64 + 1];
    uint64_t vdq[MAX_HALF_LIMBS64 + 1];
    uint32_t e;
    int32_t k_odd;
    int32_t kp_odd;
    int32_t kq_odd;
    int tk;
    int tkp;
    int tkq;
    int hb;    // 1024 for RSA-2048, 2048 for RSA-4096
    int K64;   // 16 for RSA-2048, 32 for RSA-4096
};

CONST_MEM InstanceParams c_inst;

template <int K64>
struct alignas(16) State64 {
    uint64_t p[K64];
    uint64_t q[K64];
    uint64_t R[K64]; // shifted unsigned residual (N - p*q) >> i (mod 2^(hb - i))
    int32_t rem_dp;
    int32_t rem_dq;
    int32_t rem_d;
    int32_t pad;
};

struct UndoEntry {
    int32_t rem_dp;
    int32_t rem_dq;
    int32_t rem_d;
    uint8_t pi;
    uint8_t qi;
    uint8_t pad0;
    uint8_t pad1;
};

HD static inline uint32_t get_bit64(const uint64_t* arr, int bit) {
    return static_cast<uint32_t>((arr[bit >> 6] >> (bit & 63)) & 1ULL);
}

// ============================================================================
// Reversible In-Place Forward Step: mutates `st` from bit i -> bit i+1
// Returns false WITHOUT modifying `st` if ANY of the 5 CRT masks fails!
// ============================================================================
template <int K64>
HD static __attribute__((noinline)) bool apply_bit_inplace(State64<K64>& st, int i, uint32_t pi,
                                                           UndoEntry& undo, const InstanceParams& P) {
    uint32_t qi = static_cast<uint32_t>(st.R[0] & 1ULL) ^ pi;

    if (get_bit64(P.mp, i) && get_bit64(P.vp, i) != pi) return false;
    if (get_bit64(P.mq, i) && get_bit64(P.vq, i) != qi) return false;

    int32_t t_dp = st.rem_dp + (pi ? P.kp_odd : 0);
    uint32_t dpi = static_cast<uint32_t>(t_dp) & 1U;
    int j_dp = i + P.tkp;
    if (j_dp < P.hb && get_bit64(P.mdp, j_dp) && get_bit64(P.vdp, j_dp) != dpi) return false;

    int32_t t_dq = st.rem_dq + (qi ? P.kq_odd : 0);
    uint32_t dqi = static_cast<uint32_t>(t_dq) & 1U;
    int j_dq = i + P.tkq;
    if (j_dq < P.hb && get_bit64(P.mdq, j_dq) && get_bit64(P.vdq, j_dq) != dqi) return false;

    int32_t Ni = static_cast<int32_t>(get_bit64(P.N_lo, i));
    int32_t diff_d = Ni - static_cast<int32_t>(pi) - static_cast<int32_t>(qi);
    int32_t t_d = st.rem_d + P.k_odd * diff_d;
    uint32_t di = static_cast<uint32_t>(t_d) & 1U;
    int j_d = i + P.tk;
    if (j_d < P.hb && get_bit64(P.md, j_d) && get_bit64(P.vd, j_d) != di) return false;

    // Save compact 16-byte undo record
    undo.rem_dp = st.rem_dp;
    undo.rem_dq = st.rem_dq;
    undo.rem_d  = st.rem_d;
    undo.pi = static_cast<uint8_t>(pi);
    undo.qi = static_cast<uint8_t>(qi);

    // Update 3 int32 residuals
    st.rem_dp = (t_dp - (dpi ? static_cast<int32_t>(P.e) : 0)) >> 1;
    st.rem_dq = (t_dq - (dqi ? static_cast<int32_t>(P.e) : 0)) >> 1;
    st.rem_d  = (t_d  - (di  ? static_cast<int32_t>(P.e) : 0)) >> 1;

    // Active 64-bit limbs of R needed at bit i: covers bits [0 .. hb - 1 - i]
    int r_limbs = (P.hb - i + 63) >> 6;
    if (r_limbs > K64) r_limbs = K64;
    int p_limbs = (i >> 6) + 1;
    int iw = i >> 6;
    uint64_t ibit = 1ULL << (i & 63);

    // Subtract (pi*q_old + qi*p_old + (pi&qi)*2^i) from R[0..r_limbs-1] and shift right by 1 in-place!
    uint64_t borrow = 0;
    uint64_t prev_res = 0;
    NO_UNROLL
    for (int w = 0; w < r_limbs; ++w) {
        uint64_t rw = st.R[w];
        uint64_t r1 = rw - borrow;
        uint64_t b_out = (rw < borrow) ? 1ULL : 0ULL;

        if (pi && w < p_limbs) {
            uint64_t qw = st.q[w];
            uint64_t r2 = r1 - qw;
            if (r1 < qw) b_out += 1ULL;
            r1 = r2;
        }
        if (qi && w < p_limbs) {
            uint64_t pw = st.p[w];
            uint64_t r2 = r1 - pw;
            if (r1 < pw) b_out += 1ULL;
            r1 = r2;
        }
        if (pi && qi && w == iw) {
            uint64_t r2 = r1 - ibit;
            if (r1 < ibit) b_out += 1ULL;
            r1 = r2;
        }
        borrow = b_out;
        if (w > 0) {
            st.R[w - 1] = (prev_res >> 1) | (r1 << 63);
        }
        prev_res = r1;
    }
    if (r_limbs > 0) {
        st.R[r_limbs - 1] = (prev_res >> 1);
    }

    if (pi) st.p[iw] |= ibit;
    if (qi) st.q[iw] |= ibit;
    return true;
}

// ============================================================================
// Exact Reversible Backward Step: restores `st` from bit i+1 -> bit i
// Restores EVERY valid bit [0 .. hb - 1 - i] of R, p, q, and all 3 residuals!
// ============================================================================
template <int K64>
HD static __attribute__((noinline)) void undo_bit_inplace(State64<K64>& st, int i,
                                                          const UndoEntry& undo, const InstanceParams& P) {
    uint32_t pi = undo.pi;
    uint32_t qi = undo.qi;
    int iw = i >> 6;
    uint64_t ibit = 1ULL << (i & 63);

    // 1. Restore old p and q first (clear bit i)
    if (pi) st.p[iw] ^= ibit;
    if (qi) st.q[iw] ^= ibit;

    // 2. Shift R[0..r_limbs-1] left by 1 and add back (pi*q_old + qi*p_old + (pi&qi)*2^i)
    int r_limbs = (P.hb - i + 63) >> 6;
    if (r_limbs > K64) r_limbs = K64;
    int p_limbs = (i >> 6) + 1;

    uint64_t carry = 0;
    uint64_t prev_top = 0;
    NO_UNROLL
    for (int w = 0; w < r_limbs; ++w) {
        uint64_t cur = st.R[w];
        uint64_t shifted = (cur << 1) | prev_top;
        prev_top = cur >> 63;

        uint64_t s1 = shifted + carry;
        uint64_t c_out = (s1 < shifted) ? 1ULL : 0ULL;

        if (pi && w < p_limbs) {
            uint64_t qw = st.q[w];
            uint64_t s2 = s1 + qw;
            if (s2 < s1) c_out += 1ULL;
            s1 = s2;
        }
        if (qi && w < p_limbs) {
            uint64_t pw = st.p[w];
            uint64_t s2 = s1 + pw;
            if (s2 < s1) c_out += 1ULL;
            s1 = s2;
        }
        if (pi && qi && w == iw) {
            uint64_t s2 = s1 + ibit;
            if (s2 < s1) c_out += 1ULL;
            s1 = s2;
        }
        st.R[w] = s1;
        carry = c_out;
    }

    // 3. Restore exact int32 residuals
    st.rem_dp = undo.rem_dp;
    st.rem_dq = undo.rem_dq;
    st.rem_d  = undo.rem_d;
}

// ============================================================================
// GPU Deep Reversible In-Place Subtree Kernel (supports up to 16-bit local DFS!)
// Uses ONLY ONE State64<K64> + UndoEntry[MAX_STEP] per thread (zero state memcpy!).
// ============================================================================
#ifndef CPU_MODE
template <int K64, int MAX_STEP>
__global__ void expand_reversible_kernel(const State64<K64>* __restrict__ in_buf, uint32_t in_count,
                                         State64<K64>* __restrict__ out_buf, uint32_t* __restrict__ out_count,
                                         uint32_t out_cap, uint64_t* __restrict__ nodes_expanded,
                                         int start_bit, int step_bits) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= in_count) return;

    State64<K64> st = in_buf[idx];
    UndoEntry undo_stk[MAX_STEP];
    uint8_t next_pi[MAX_STEP + 1];
    next_pi[0] = 0;

    int depth = 0;
    uint64_t local_nodes = 0;

    NO_UNROLL
    while (depth >= 0) {
        if (depth == step_bits) {
            uint32_t pos = atomicAdd(out_count, 1U);
            if (pos < out_cap) {
                out_buf[pos] = st;
            }
            --depth;
            if (depth >= 0) undo_bit_inplace<K64>(st, start_bit + depth, undo_stk[depth], c_inst);
            continue;
        }
        uint8_t pi = next_pi[depth];
        if (pi >= 2) {
            --depth;
            if (depth >= 0) undo_bit_inplace<K64>(st, start_bit + depth, undo_stk[depth], c_inst);
            continue;
        }
        next_pi[depth] = pi + 1;
        local_nodes++;
        if (apply_bit_inplace<K64>(st, start_bit + depth, pi, undo_stk[depth], c_inst)) {
            ++depth;
            next_pi[depth] = 0;
        }
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(nodes_expanded),
              static_cast<unsigned long long>(local_nodes));
}

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)
#endif

// ============================================================================
// Hex I/O & Exact Product Verification (64-bit limbs)
// ============================================================================
static void parse_hex_limbs64(const std::string& hex, uint64_t* out, int max_limbs) {
    std::memset(out, 0, max_limbs * sizeof(uint64_t));
    std::string h = hex;
    if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
    int limb = 0;
    for (int pos = static_cast<int>(h.size()); pos > 0 && limb < max_limbs; pos -= 16, ++limb) {
        int start = std::max(0, pos - 16);
        std::string chunk = h.substr(start, pos - start);
        out[limb] = std::strtoull(chunk.c_str(), nullptr, 16);
    }
}

static std::string limbs64_to_hex(const uint64_t* arr, int K64) {
    int top = K64 - 1;
    while (top > 0 && arr[top] == 0) --top;
    std::ostringstream oss;
    oss << std::hex << arr[top];
    for (int i = top - 1; i >= 0; --i) {
        oss << std::setw(16) << std::setfill('0') << std::hex << arr[i];
    }
    return oss.str();
}

static bool verify_full_product64(const uint64_t* p, const uint64_t* q, const uint64_t* N_full, int K64) {
    std::vector<uint64_t> prod(2 * K64, 0);
    for (int i = 0; i < K64; ++i) {
        unsigned __int128 pi = p[i];
        unsigned __int128 carry = 0;
        for (int j = 0; j < K64; ++j) {
            unsigned __int128 s = static_cast<unsigned __int128>(prod[i + j]) + pi * q[j] + carry;
            prod[i + j] = static_cast<uint64_t>(s);
            carry = s >> 64;
        }
        if (i + K64 < 2 * K64) prod[i + K64] += static_cast<uint64_t>(carry);
    }
    for (int i = 0; i < 2 * K64; ++i) {
        if (prod[i] != N_full[i]) return false;
    }
    return true;
}

template <int K64>
static int run_solver(const InstanceParams& P, const uint64_t* N_full,
                      int32_t init_rem_dp, int32_t init_rem_dq, int32_t init_rem_d,
                      uint32_t max_frontier_cap, int step_bits, double timeout_s, const std::string& json_out) {
    State64<K64> s0;
    std::memset(&s0, 0, sizeof(s0));
    s0.p[0] = 1ULL;
    s0.q[0] = 1ULL;
    for (int w = 0; w < K64; ++w) {
        uint64_t cur = P.N_lo[w];
        if (w == 0) cur -= 1ULL;
        uint64_t nxt = (w + 1 < K64) ? P.N_lo[w + 1] : 0ULL;
        s0.R[w] = (cur >> 1) | (nxt << 63);
    }
    s0.rem_dp = init_rem_dp;
    s0.rem_dq = init_rem_dq;
    s0.rem_d  = init_rem_d;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    uint32_t peak_frontier = 1;
    std::vector<State64<K64>> final_states;
    std::string device_name;
    bool overflowed = false;
    bool timed_out = false;

#ifdef CPU_MODE
    device_name = "CPU_ZEROMUL_V2_64B_" + std::to_string(omp_get_max_threads()) + "T";
    const size_t WAVE_CAP = std::min<size_t>(max_frontier_cap, 131072);
    const size_t MAX_STACK_STATES = (4ULL * 1024ULL * 1024ULL * 1024ULL) / sizeof(State64<K64>);
    size_t stacked_states = 1;
    std::vector<std::pair<int, std::vector<State64<K64>>>> workstack;
    workstack.push_back({1, {s0}});
    bool solved_early = false;
    State64<K64> winning_state;
    uint64_t last_print_nodes = 0;

    while (!workstack.empty() && !solved_early && !timed_out && !overflowed) {
        int bit = workstack.back().first;
        std::vector<State64<K64>> cur = std::move(workstack.back().second);
        stacked_states -= cur.size();
        workstack.pop_back();

        while (bit < P.hb && !cur.empty()) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el > timeout_s) { timed_out = true; break; }

            if (cur.size() > WAVE_CAP) {
                size_t spill = cur.size() - WAVE_CAP;
                if (stacked_states + spill > MAX_STACK_STATES) { overflowed = true; break; }
                std::vector<State64<K64>> tail(cur.begin() + WAVE_CAP, cur.end());
                cur.resize(WAVE_CAP);
                stacked_states += tail.size();
                workstack.push_back({bit, std::move(tail)});
            }

            int cur_step = std::min(step_bits, P.hb - bit);
            if (cur_step > 16) cur_step = 16;
            std::vector<State64<K64>> nxt;
            uint64_t step_nodes = 0;

            int nt = (cur.size() >= 128) ? omp_get_max_threads() : 1;
            std::vector<std::vector<State64<K64>>> local_out(nt);
            #pragma omp parallel num_threads(nt) reduction(+:step_nodes)
            {
                int tid = omp_get_thread_num();
                auto& lout = local_out[tid];
                #pragma omp for schedule(dynamic, 16)
                for (size_t idx = 0; idx < cur.size(); ++idx) {
                    State64<K64> st = cur[idx];
                    UndoEntry ustk[16];
                    uint8_t npi[17];
                    npi[0] = 0;
                    int d = 0;
                    while (d >= 0) {
                        if (d == cur_step) {
                            lout.push_back(st);
                            --d;
                            if (d >= 0) undo_bit_inplace<K64>(st, bit + d, ustk[d], P);
                            continue;
                        }
                        uint8_t pi = npi[d];
                        if (pi >= 2) {
                            --d;
                            if (d >= 0) undo_bit_inplace<K64>(st, bit + d, ustk[d], P);
                            continue;
                        }
                        npi[d] = pi + 1;
                        step_nodes++;
                        if (apply_bit_inplace<K64>(st, bit + d, pi, ustk[d], P)) {
                            ++d; npi[d] = 0;
                        }
                    }
                }
            }
            size_t tot = 0;
            for (const auto& v : local_out) tot += v.size();
            nxt.reserve(tot);
            for (auto& v : local_out) nxt.insert(nxt.end(), v.begin(), v.end());

            total_nodes += step_nodes;
            cur.swap(nxt);
            if (cur.size() > peak_frontier) peak_frontier = static_cast<uint32_t>(cur.size());
            bit += cur_step;

            if (total_nodes - last_print_nodes >= 50000000ULL) {
                last_print_nodes = total_nodes;
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  bit %4d/%d | wave=%8zu | stack=%zu | nodes=%12llu | %.2f Mnodes/s | %.2fs\n",
                       bit, P.hb, cur.size(), workstack.size(),
                       static_cast<unsigned long long>(total_nodes),
                       (total_nodes / 1e6) / std::max(el2, 1e-6), el2);
                fflush(stdout);
            }
        }

        if (!timed_out && !overflowed && bit == P.hb) {
            for (const auto& st : cur) {
                if (verify_full_product64(st.p, st.q, N_full, K64)) {
                    winning_state = st;
                    solved_early = true;
                    break;
                }
            }
        }
    }
    if (solved_early) final_states.push_back(winning_state);
#else
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    device_name = prop.name;
    CUDA_CHECK(cudaMemcpyToSymbol(c_inst, &P, sizeof(InstanceParams)));

    State64<K64>* d_bufA = nullptr;
    State64<K64>* d_bufB = nullptr;
    uint32_t* d_out_count = nullptr;
    uint64_t* d_nodes = nullptr;

    // Bounded-memory GPU DFS wavefront: WAVE_CAP = 32,768 keeps all L4/A100 SMs
    // 100% saturated while capping per-level spill so host stack NEVER overflows!
    const uint32_t WAVE_CAP = 32768;
    const size_t MAX_STACK_STATES = (16ULL * 1024ULL * 1024ULL * 1024ULL) / sizeof(State64<K64>);
    size_t buf_bytes = static_cast<size_t>(max_frontier_cap) * sizeof(State64<K64>);
    printf("v2.1 GPU Zero-Overflow Reversible-DFS: 2 x %.2f GB (cap=%u, wave=%u, step=%d, %zu B/state)\n",
           buf_bytes / 1e9, max_frontier_cap, WAVE_CAP, step_bits, sizeof(State64<K64>));
    CUDA_CHECK(cudaMalloc(&d_bufA, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_bufB, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nodes, sizeof(uint64_t)));

    size_t stacked_states = 1;
    std::vector<std::pair<int, std::vector<State64<K64>>>> workstack;
    workstack.push_back({1, {s0}});
    bool solved_early = false;
    State64<K64> winning_state;
    uint64_t last_print_nodes = 0;

    while (!workstack.empty() && !solved_early && !timed_out && !overflowed) {
        int bit = workstack.back().first;
        std::vector<State64<K64>> seed_wave = std::move(workstack.back().second);
        stacked_states -= seed_wave.size();
        workstack.pop_back();

        uint32_t cur_count = static_cast<uint32_t>(seed_wave.size());
        CUDA_CHECK(cudaMemcpy(d_bufA, seed_wave.data(), cur_count * sizeof(State64<K64>), cudaMemcpyHostToDevice));

        while (bit < P.hb && cur_count > 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el > timeout_s) { timed_out = true; break; }

            if (cur_count > WAVE_CAP) {
                uint32_t spill = cur_count - WAVE_CAP;
                if (stacked_states + spill > MAX_STACK_STATES) { overflowed = true; break; }
                std::vector<State64<K64>> tail(spill);
                CUDA_CHECK(cudaMemcpy(tail.data(), d_bufA + WAVE_CAP, spill * sizeof(State64<K64>), cudaMemcpyDeviceToHost));
                stacked_states += tail.size();
                workstack.push_back({bit, std::move(tail)});
                cur_count = WAVE_CAP;
            }

            // Adaptive deep reversible DFS: deep 12-bit steps on small/medium waves,
            // bounded 6-bit steps at full 32k saturation (max output <= 32k*64 = 2M, avg ~70k -> ZERO OOM!)
            int eff_step = (cur_count >= WAVE_CAP / 2) ? std::min(step_bits, 6) : std::min(step_bits, 12);
            eff_step = std::min(eff_step, P.hb - bit);
            if (eff_step > 16) eff_step = 16;

            uint32_t nxt_count = 0;
            uint64_t step_nodes = 0;
            while (true) {
                CUDA_CHECK(cudaMemset(d_out_count, 0, sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(d_nodes, 0, sizeof(uint64_t)));

                int tpb = 128;
                int blocks = static_cast<int>((cur_count + tpb - 1) / tpb);
                expand_reversible_kernel<K64, 16><<<blocks, tpb>>>(d_bufA, cur_count, d_bufB, d_out_count,
                                                                   max_frontier_cap, d_nodes, bit, eff_step);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaMemcpy(&nxt_count, d_out_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&step_nodes, d_nodes, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                total_nodes += step_nodes;

                if (nxt_count <= max_frontier_cap || eff_step == 1) break;
                eff_step = std::max(1, eff_step / 2);
            }
            if (nxt_count > max_frontier_cap) { overflowed = true; break; }

            if (nxt_count > peak_frontier) peak_frontier = nxt_count;
            std::swap(d_bufA, d_bufB);
            cur_count = nxt_count;
            bit += eff_step;

            if (total_nodes - last_print_nodes >= 100000000ULL || (bit == P.hb && cur_count > 0)) {
                last_print_nodes = total_nodes;
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  bit %4d/%d | wave=%7u | stack_states=%8zu | nodes=%13llu | %.2f Mnodes/s | %.2fs\n",
                       bit, P.hb, cur_count, stacked_states,
                       static_cast<unsigned long long>(total_nodes),
                       (total_nodes / 1e6) / std::max(el2, 1e-6), el2);
                fflush(stdout);
            }
        }

        if (!timed_out && !overflowed && bit == P.hb && cur_count > 0) {
            std::vector<State64<K64>> check_buf(cur_count);
            CUDA_CHECK(cudaMemcpy(check_buf.data(), d_bufA, cur_count * sizeof(State64<K64>), cudaMemcpyDeviceToHost));
            for (const auto& st : check_buf) {
                if (verify_full_product64(st.p, st.q, N_full, K64)) {
                    winning_state = st;
                    solved_early = true;
                    break;
                }
            }
        }
    }

    if (solved_early) final_states.push_back(winning_state);
    cudaFree(d_bufA);
    cudaFree(d_bufB);
    cudaFree(d_out_count);
    cudaFree(d_nodes);
#endif

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string p_hex, q_hex;
    bool solved = false;
    for (const auto& st : final_states) {
        if (verify_full_product64(st.p, st.q, N_full, K64)) {
            p_hex = limbs64_to_hex(st.p, K64);
            q_hex = limbs64_to_hex(st.q, K64);
            solved = true;
            break;
        }
    }

    printf("RESULT: %s | device=%s | bits=%d | nodes=%llu | peak_frontier=%u | elapsed=%.4fs | %.2f Mnodes/s\n",
           (solved ? "RECOVERED_PRIVATE_KEY" : (timed_out ? "TIMEOUT" : (overflowed ? "OVERFLOW" : "NOT_FOUND"))),
           device_name.c_str(), P.hb * 2,
           static_cast<unsigned long long>(total_nodes), peak_frontier,
           elapsed_s, (total_nodes / 1e6) / std::max(elapsed_s, 1e-6));
    if (solved) {
        printf("P_HEX=%s\nQ_HEX=%s\n", p_hex.c_str(), q_hex.c_str());
    }

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << "{\n"
            << "  \"solved\": " << (solved ? "true" : "false") << ",\n"
            << "  \"timed_out\": " << (timed_out ? "true" : "false") << ",\n"
            << "  \"overflowed\": " << (overflowed ? "true" : "false") << ",\n"
            << "  \"device\": \"" << device_name << "\",\n"
            << "  \"rsa_bits\": " << (P.hb * 2) << ",\n"
            << "  \"total_nodes\": " << total_nodes << ",\n"
            << "  \"peak_frontier\": " << peak_frontier << ",\n"
            << "  \"elapsed_s\": " << std::fixed << std::setprecision(5) << elapsed_s << ",\n"
            << "  \"mnodes_per_sec\": " << std::fixed << std::setprecision(3) << ((total_nodes / 1e6) / std::max(elapsed_s, 1e-6)) << ",\n"
            << "  \"p_hex\": \"" << p_hex << "\",\n"
            << "  \"q_hex\": \"" << q_hex << "\"\n"
            << "}\n";
    }
    return solved ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string inst_file, json_out;
    uint32_t max_frontier_cap = 12000000;
    int step_bits = 12;
    double timeout_s = 600.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--instance" && i + 1 < argc) inst_file = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--cap" && i + 1 < argc) max_frontier_cap = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--step" && i + 1 < argc) step_bits = std::atoi(argv[++i]);
        else if (a == "--timeout" && i + 1 < argc) timeout_s = std::atof(argv[++i]);
    }
    if (inst_file.empty()) {
        fprintf(stderr, "Usage: %s --instance FILE [--cap N] [--step S] [--timeout T] [--json-out OUT]\n", argv[0]);
        return 1;
    }

    InstanceParams P;
    std::memset(&P, 0, sizeof(P));
    uint64_t N_full[2 * MAX_HALF_LIMBS64];
    std::memset(N_full, 0, sizeof(N_full));
    int32_t init_rem_dp = 0, init_rem_dq = 0, init_rem_d = 0;

    std::ifstream ifs(inst_file);
    std::string key, val;
    while (ifs >> key >> val) {
        if (key == "hb") P.hb = std::atoi(val.c_str());
        else if (key == "e") P.e = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        else if (key == "k_odd") P.k_odd = std::atoi(val.c_str());
        else if (key == "kp_odd") P.kp_odd = std::atoi(val.c_str());
        else if (key == "kq_odd") P.kq_odd = std::atoi(val.c_str());
        else if (key == "tk") P.tk = std::atoi(val.c_str());
        else if (key == "tkp") P.tkp = std::atoi(val.c_str());
        else if (key == "tkq") P.tkq = std::atoi(val.c_str());
        else if (key == "init_rem_dp") init_rem_dp = std::atoi(val.c_str());
        else if (key == "init_rem_dq") init_rem_dq = std::atoi(val.c_str());
        else if (key == "init_rem_d") init_rem_d = std::atoi(val.c_str());
        else if (key == "N") parse_hex_limbs64(val, N_full, 2 * MAX_HALF_LIMBS64);
        else if (key == "mp") parse_hex_limbs64(val, P.mp, MAX_HALF_LIMBS64);
        else if (key == "vp") parse_hex_limbs64(val, P.vp, MAX_HALF_LIMBS64);
        else if (key == "mq") parse_hex_limbs64(val, P.mq, MAX_HALF_LIMBS64);
        else if (key == "vq") parse_hex_limbs64(val, P.vq, MAX_HALF_LIMBS64);
        else if (key == "md") parse_hex_limbs64(val, P.md, MAX_HALF_LIMBS64 + 1);
        else if (key == "vd") parse_hex_limbs64(val, P.vd, MAX_HALF_LIMBS64 + 1);
        else if (key == "mdp") parse_hex_limbs64(val, P.mdp, MAX_HALF_LIMBS64 + 1);
        else if (key == "vdp") parse_hex_limbs64(val, P.vdp, MAX_HALF_LIMBS64 + 1);
        else if (key == "mdq") parse_hex_limbs64(val, P.mdq, MAX_HALF_LIMBS64 + 1);
        else if (key == "vdq") parse_hex_limbs64(val, P.vdq, MAX_HALF_LIMBS64 + 1);
    }

    P.K64 = (P.hb + 63) / 64;
    for (int w = 0; w < P.K64; ++w) P.N_lo[w] = N_full[w];

    if (P.K64 <= 16) {
        return run_solver<16>(P, N_full, init_rem_dp, init_rem_dq, init_rem_d, max_frontier_cap, step_bits, timeout_s, json_out);
    } else if (P.K64 <= 32) {
        return run_solver<32>(P, N_full, init_rem_dp, init_rem_dq, init_rem_d, max_frontier_cap, step_bits, timeout_s, json_out);
    } else {
        fprintf(stderr, "Unsupported RSA size: hb=%d\n", P.hb);
        return 1;
    }
}
