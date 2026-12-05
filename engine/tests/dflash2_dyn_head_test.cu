#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)

static bool better(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }

static void reference(const float* sv, const int32_t* ids, int count, const float* base_v, const int32_t* base_i,
                      float* out_v, int32_t* out_i) {
    std::vector<std::pair<float, int32_t>> all;
    for (int j = 0; j < 16; ++j) all.emplace_back(base_v[j], base_i[j]);
    for (int j = 0; j < std::min(count, 512); ++j) all.emplace_back(sv[j], ids[j]);
    std::sort(all.begin(), all.end(), [](auto a, auto b) { return better(a.first, a.second, b.first, b.second); });
    for (int j = 0; j < 16; ++j) { out_v[j] = all[j].first; out_i[j] = all[j].second; }
}

int main() {
    constexpr int rows = 1, cap = 512;
    std::vector<float> base_v(16), supp((size_t) rows * cap);
    std::vector<int32_t> base_i(16), ids(cap);
    for (int i = 0; i < 16; ++i) { base_v[i] = 20.f - i; base_i[i] = 1000000 + i; }
    for (int i = 0; i < cap; ++i) { supp[i] = (float) ((i * 37) % 53) - 26.f; ids[i] = 100000 + i; }

    float *dv = nullptr, *ds = nullptr;
    int32_t *di = nullptr, *dc = nullptr;
    CK(cudaMalloc(&dv, 16 * sizeof(float)));
    CK(cudaMalloc(&ds, supp.size() * sizeof(float)));
    CK(cudaMalloc(&di, 16 * sizeof(int32_t)));
    CK(cudaMalloc(&dc, sizeof(int32_t)));
    int32_t* dsi = nullptr;
    CK(cudaMalloc(&dsi, ids.size() * sizeof(int32_t)));
    CK(cudaMemcpy(ds, supp.data(), supp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsi, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<float> got_v(16), ref_v(16);
    std::vector<int32_t> got_i(16), ref_i(16);
    auto run = [&](int count) {
        if (cudaMemcpy(dv, base_v.data(), 16 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(di, base_i.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dc, &count, sizeof(count), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        strata::kernels::df2_merge_topk_supp(ds, dsi, dc, cap, rows, dv, di, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(got_v.data(), dv, 16 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(got_i.data(), di, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        reference(supp.data(), ids.data(), count, base_v.data(), base_i.data(), ref_v.data(), ref_i.data());
        return got_i == ref_i && got_v == ref_v;
    };
    if (!run(0) || !run(512) || !run(700)) { std::fprintf(stderr, "empty/full/clamped supplement mismatch\n"); return 1; }
    for (int i = 0; i < cap; ++i) supp[i] = 20.f;
    CK(cudaMemcpy(ds, supp.data(), supp.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!run(512)) { std::fprintf(stderr, "deterministic tie mismatch\n"); return 1; }

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));
    CK(cudaMemcpyAsync(dv, base_v.data(), 16 * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(di, base_i.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    strata::kernels::df2_merge_topk_supp(ds, dsi, dc, cap, rows, dv, di, stream);
    cudaGraph_t graph = nullptr;
    CK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int count : {0, 7, 512, 3}) {
        CK(cudaMemcpyAsync(dv, base_v.data(), 16 * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(di, base_i.data(), 16 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < cap; ++j) ids[j] = 120000 + ((j + count * 11) % cap);
        CK(cudaMemcpyAsync(dsi, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dc, &count, sizeof(count), cudaMemcpyHostToDevice, stream));
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(got_v.data(), dv, 16 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_i.data(), di, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        reference(supp.data(), ids.data(), count, base_v.data(), base_i.data(), ref_v.data(), ref_i.data());
        if (got_i != ref_i || got_v != ref_v) { std::fprintf(stderr, "graph replay mismatch at count=%d\n", count); return 1; }
    }
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(dsi); cudaFree(dc); cudaFree(di); cudaFree(ds); cudaFree(dv);
    std::puts("dflash2_dyn_head_test passed (empty, 512, ties, graph replay count/ID changes)");
    return 0;
}
