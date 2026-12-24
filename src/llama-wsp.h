#pragma once
#include "ggml.h"
#include <stdexcept>

inline ggml_tensor * llama_wsp_mm(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x)) {
        throw std::runtime_error("WSP requires a contiguous F32 matrix");
    }
    ggml_tensor * args[] = {w, x};
    auto * y = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2,
        [](ggml_tensor *, int, int, void *) { GGML_ABORT("WSP requires CUDA offload"); }, 1, nullptr);
    y->op_params[GGML_MAX_OP_PARAMS/4-1] = 0x57535031;
    return y;
}
