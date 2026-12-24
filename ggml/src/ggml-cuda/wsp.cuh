#pragma once
#include "common.cuh"

inline bool wsp_supported(const ggml_tensor * t) {
    auto w = t->src[0], x = t->src[1];
    if (t->op_params[GGML_MAX_OP_PARAMS/4-1] != 0x57535031 || !w || !x ||
        w->type != GGML_TYPE_I8 || x->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(t) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(t) ||
        x->ne[1] <= 0 || x->ne[1] > 65536 || t->ne[0] != w->ne[1] || t->ne[1] != x->ne[1]) return false;
    const int64_t s = w->ne[0], k = x->ne[0], m = w->ne[1];
    if (k == 20480) return s == 5936 && m == 2560;
    if (k == 4096) return (s == 1152 || s == 1664) && m == 2560;
    return k == 2560 && ((m == 4096 && s == 728) || (m == 1024 && (s == 728 || s == 1048 || s == 1368)));
}

void ggml_cuda_wsp(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
