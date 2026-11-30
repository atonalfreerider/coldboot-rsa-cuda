// ============================================================================
// hs_cpu_classic_gmp.cpp
// Classic Heninger-Shacham (CRYPTO 2009 / rsabits) C++ GMP CPU Baseline
// Exact bit-by-bit Hensel lifting using GMP mpz arithmetic (1-core or OpenMP).
//
// Build on Colab / Linux with GMP:
//   g++ -O3 -fopenmp -std=c++17 hs_cpu_classic_gmp.cpp -lgmp -o hs_cpu_classic_gmp
// ============================================================================

#include <gmp.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Cand {
    mpz_t p, q, dp, dq, d;
    Cand() { mpz_inits(p, q, dp, dq, d, nullptr); }
    Cand(const Cand& o) {
        mpz_init_set(p, o.p); mpz_init_set(q, o.q);
        mpz_init_set(dp, o.dp); mpz_init_set(dq, o.dq);
        mpz_init_set(d, o.d);
    }
    Cand(Cand&& o) noexcept {
        mpz_inits(p, q, dp, dq, d, nullptr);
        mpz_swap(p, o.p); mpz_swap(q, o.q);
        mpz_swap(dp, o.dp); mpz_swap(dq, o.dq);
        mpz_swap(d, o.d);
    }
    Cand& operator=(const Cand& o) {
        if (this != &o) {
            mpz_set(p, o.p); mpz_set(q, o.q);
            mpz_set(dp, o.dp); mpz_set(dq, o.dq);
            mpz_set(d, o.d);
        }
        return *this;
    }
    ~Cand() { mpz_clears(p, q, dp, dq, d, nullptr); }
};

static inline int tst(const mpz_t x, int bit) { return mpz_tstbit(x, bit); }

int main(int argc, char** argv) {
    std::string inst_file, json_out;
    int threads = omp_get_max_threads();
    double timeout_s = 180.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--instance" && i + 1 < argc) inst_file = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--timeout" && i + 1 < argc) timeout_s = std::atof(argv[++i]);
    }
    if (inst_file.empty()) {
        fprintf(stderr, "Usage: %s --instance FILE [--threads T] [--timeout S] [--json-out OUT]\n", argv[0]);
        return 1;
    }
    omp_set_num_threads(threads);

    mpz_t N, mp, vp, mq, vq, md, vd, mdp, vdp, mdq, vdq;
    mpz_inits(N, mp, vp, mq, vq, md, vd, mdp, vdp, mdq, vdq, nullptr);
    int hb = 1024, tk = 0, tkp = 0, tkq = 0;
    unsigned long e = 65537, k_val = 0, kp_val = 0, kq_val = 0;

    std::ifstream ifs(inst_file);
    std::string key, val;
    while (ifs >> key >> val) {
        if (key == "hb") hb = std::atoi(val.c_str());
        else if (key == "e") e = std::strtoul(val.c_str(), nullptr, 10);
        else if (key == "k_odd") k_val = std::strtoul(val.c_str(), nullptr, 10);
        else if (key == "kp_odd") kp_val = std::strtoul(val.c_str(), nullptr, 10);
        else if (key == "kq_odd") kq_val = std::strtoul(val.c_str(), nullptr, 10);
        else if (key == "tk") tk = std::atoi(val.c_str());
        else if (key == "tkp") tkp = std::atoi(val.c_str());
        else if (key == "tkq") tkq = std::atoi(val.c_str());
        else if (key == "N") mpz_set_str(N, val.c_str(), 16);
        else if (key == "mp") mpz_set_str(mp, val.c_str(), 16);
        else if (key == "vp") mpz_set_str(vp, val.c_str(), 16);
        else if (key == "mq") mpz_set_str(mq, val.c_str(), 16);
        else if (key == "vq") mpz_set_str(vq, val.c_str(), 16);
        else if (key == "md") mpz_set_str(md, val.c_str(), 16);
        else if (key == "vd") mpz_set_str(vd, val.c_str(), 16);
        else if (key == "mdp") mpz_set_str(mdp, val.c_str(), 16);
        else if (key == "vdp") mpz_set_str(vdp, val.c_str(), 16);
        else if (key == "mdq") mpz_set_str(mdq, val.c_str(), 16);
        else if (key == "vdq") mpz_set_str(vdq, val.c_str(), 16);
    }

    unsigned long k_full = k_val << tk;
    unsigned long kp_full = kp_val << tkp;
    unsigned long kq_full = kq_val << tkq;

    // Initial state at bit 1: p=1, q=1, dp = e^(-1) mod 2^(1+tkp), etc.
    Cand c0;
    mpz_set_ui(c0.p, 1);
    mpz_set_ui(c0.q, 1);
    mpz_t e_mpz, mod_t;
    mpz_init_set_ui(e_mpz, e);
    mpz_init(mod_t);
    mpz_ui_pow_ui(mod_t, 2, 1 + tkp); mpz_invert(c0.dp, e_mpz, mod_t);
    mpz_ui_pow_ui(mod_t, 2, 1 + tkq); mpz_invert(c0.dq, e_mpz, mod_t);
    mpz_ui_pow_ui(mod_t, 2, 1 + tk);  mpz_invert(c0.d,  e_mpz, mod_t);
    mpz_clears(e_mpz, mod_t, nullptr);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<Cand> cur;
    cur.push_back(c0);
    uint64_t total_nodes = 0;
    uint32_t peak_frontier = 1;
    bool timed_out = false;

    for (int i = 1; i < hb && !cur.empty(); ++i) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > timeout_s) { timed_out = true; break; }

        int mp_i = tst(mp, i), vp_i = tst(vp, i);
        int mq_i = tst(mq, i), vq_i = tst(vq, i);
        int j_dp = i + tkp, mdp_j = (j_dp < hb) ? tst(mdp, j_dp) : 0, vdp_j = (j_dp < hb) ? tst(vdp, j_dp) : 0;
        int j_dq = i + tkq, mdq_j = (j_dq < hb) ? tst(mdq, j_dq) : 0, vdq_j = (j_dq < hb) ? tst(vdq, j_dq) : 0;
        int j_d  = i + tk,  md_j  = (j_d  < hb) ? tst(md,  j_d ) : 0, vd_j  = (j_d  < hb) ? tst(vd,  j_d ) : 0;

        int nt = (cur.size() >= 64) ? threads : 1;
        std::vector<std::vector<Cand>> local_out(nt);
        uint64_t step_nodes = 0;

        #pragma omp parallel num_threads(nt) reduction(+:step_nodes)
        {
            int tid = omp_get_thread_num();
            auto& lout = local_out[tid];
            mpz_t prod, rhs, lhs, tmp;
            mpz_inits(prod, rhs, lhs, tmp, nullptr);

            #pragma omp for schedule(dynamic, 16)
            for (size_t idx = 0; idx < cur.size(); ++idx) {
                const Cand& st = cur[idx];
                // Classic Heninger-Shacham CRYPTO 2009: compute (N - p*q) bit i via GMP mpz_mul
                mpz_mul(prod, st.p, st.q);
                mpz_sub(tmp, N, prod);
                int rem_bit = tst(tmp, i);

                for (int pi = 0; pi < 2; ++pi) {
                    step_nodes++;
                    int qi = rem_bit ^ pi;
                    if (mp_i && vp_i != pi) continue;
                    if (mq_i && vq_i != qi) continue;

                    Cand nx = st;
                    if (pi) mpz_setbit(nx.p, i);
                    if (qi) mpz_setbit(nx.q, i);

                    // Classic GMP equation check for dp: e*dp = 1 + kp*(p - 1) mod 2^(j_dp + 1)
                    mpz_sub_ui(tmp, nx.p, 1);
                    mpz_mul_ui(rhs, tmp, kp_full);
                    mpz_add_ui(rhs, rhs, 1);
                    mpz_mul_ui(lhs, nx.dp, e);
                    mpz_sub(tmp, rhs, lhs);
                    int dpi = tst(tmp, j_dp);
                    if (mdp_j && vdp_j != dpi) continue;
                    if (dpi) mpz_setbit(nx.dp, j_dp);

                    // Classic GMP equation check for dq: e*dq = 1 + kq*(q - 1) mod 2^(j_dq + 1)
                    mpz_sub_ui(tmp, nx.q, 1);
                    mpz_mul_ui(rhs, tmp, kq_full);
                    mpz_add_ui(rhs, rhs, 1);
                    mpz_mul_ui(lhs, nx.dq, e);
                    mpz_sub(tmp, rhs, lhs);
                    int dqi = tst(tmp, j_dq);
                    if (mdq_j && vdq_j != dqi) continue;
                    if (dqi) mpz_setbit(nx.dq, j_dq);

                    // Classic GMP equation check for d: e*d = 1 + k*(N - p - q + 1) mod 2^(j_d + 1)
                    mpz_sub(tmp, N, nx.p);
                    mpz_sub(tmp, tmp, nx.q);
                    mpz_add_ui(tmp, tmp, 1);
                    mpz_mul_ui(rhs, tmp, k_full);
                    mpz_add_ui(rhs, rhs, 1);
                    mpz_mul_ui(lhs, nx.d, e);
                    mpz_sub(tmp, rhs, lhs);
                    int di = tst(tmp, j_d);
                    if (md_j && vd_j != di) continue;
                    if (di) mpz_setbit(nx.d, j_d);

                    lout.push_back(std::move(nx));
                }
            }
            mpz_clears(prod, rhs, lhs, tmp, nullptr);
        }

        total_nodes += step_nodes;
        cur.clear();
        for (auto& v : local_out) {
            for (auto& c : v) cur.push_back(std::move(c));
        }
        if (cur.size() > peak_frontier) peak_frontier = static_cast<uint32_t>(cur.size());
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool solved = false;
    std::string p_hex, q_hex;
    mpz_t chk;
    mpz_init(chk);
    if (!timed_out) {
        for (const auto& c : cur) {
            mpz_mul(chk, c.p, c.q);
            if (mpz_cmp(chk, N) == 0) {
                char* ps = mpz_get_str(nullptr, 16, c.p);
                char* qs = mpz_get_str(nullptr, 16, c.q);
                p_hex = ps; q_hex = qs;
                free(ps); free(qs);
                solved = true;
                break;
            }
        }
    }
    mpz_clear(chk);

    printf("RESULT: %s | device=CLASSIC_HS_GMP_%dT | bits=%d | nodes=%llu | peak_frontier=%u | elapsed=%.4fs | %.2f Mnodes/s\n",
           (solved ? "RECOVERED_PRIVATE_KEY" : (timed_out ? "TIMEOUT" : "NOT_FOUND")),
           threads, hb * 2, static_cast<unsigned long long>(total_nodes), peak_frontier,
           elapsed_s, (total_nodes / 1e6) / std::max(elapsed_s, 1e-6));

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << "{\n"
            << "  \"solved\": " << (solved ? "true" : "false") << ",\n"
            << "  \"timed_out\": " << (timed_out ? "true" : "false") << ",\n"
            << "  \"device\": \"CLASSIC_HS_GMP_" << threads << "T\",\n"
            << "  \"rsa_bits\": " << (hb * 2) << ",\n"
            << "  \"total_nodes\": " << total_nodes << ",\n"
            << "  \"peak_frontier\": " << peak_frontier << ",\n"
            << "  \"elapsed_s\": " << std::fixed << std::setprecision(5) << elapsed_s << ",\n"
            << "  \"mnodes_per_sec\": " << std::fixed << std::setprecision(3) << ((total_nodes / 1e6) / std::max(elapsed_s, 1e-6)) << ",\n"
            << "  \"p_hex\": \"" << p_hex << "\",\n"
            << "  \"q_hex\": \"" << q_hex << "\"\n"
            << "}\n";
    }
    mpz_clears(N, mp, vp, mq, vq, md, vd, mdp, vdp, mdq, vdq, nullptr);
    return solved ? 0 : 1;
}
