#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "../src/llama-wsp.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    ggml_context * packed = nullptr, * ref = nullptr;
    auto * a = gguf_init_from_file(argv[1], {false, &packed});
    auto * b = gguf_init_from_file(argv[2], {false, &ref});
    auto gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    GGML_ASSERT(a && b && gpu);
    std::mt19937 gen(42);
    int count = 0;
    for (auto * src = ggml_get_first_tensor(packed); src; src = ggml_get_next_tensor(packed, src)) {
        if (src->type != GGML_TYPE_I8 || src->ne[1] == 1) continue;
        auto * r = ggml_get_tensor(ref, src->name);
        GGML_ASSERT(r && r->type == GGML_TYPE_F32 && r->ne[1] == src->ne[1]);
        const int k = r->ne[0], m = r->ne[1];
        for (int n : {1, 4, 15, 17, 32}) {
            ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
            auto * w = ggml_dup_tensor(ctx, src);
            auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
            auto * y = llama_wsp_mm(ctx, w, x);
            auto * graph = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(graph, y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            GGML_ASSERT(buf && ggml_backend_supports_op(gpu, y));
            std::vector<float> input(k*n), output(m*n);
            for (float & f : input) f = ((int)(gen()%2049)-1024)/1024.f;
            ggml_backend_tensor_set(w, src->data, 0, ggml_nbytes(src));
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
            double err = 0, norm = 0;
            for (int i = 0; i < m*n; ++i) {
                if (i >= m && i%193 != 0) continue;
                double dot = 0;
                const float * row = (const float *)r->data+(i%m)*k;
                for (int j = 0; j < k; ++j) dot += double(row[j])*input[(i/m)*k+j];
                norm += dot*dot;
                err += (dot-output[i])*(dot-output[i]);
            }
            const double rel = sqrt(err/norm);
            printf("%s %d %.9g\n", src->name, n, rel);
            if (!(rel < (n <= 16 ? 2e-5 : 1e-3))) return 1;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            count++;
        }
    }
    ggml_backend_free(gpu);
    ggml_free(packed);
    ggml_free(ref);
    gguf_free(a);
    gguf_free(b);
    return count == 125 ? 0 : 1;
}
