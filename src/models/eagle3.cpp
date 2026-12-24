#include "models.h"

#include <algorithm>
#include <cstdlib>
#include <set>

void llama_model_eagle3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("EAGLE3 model requires 'extract_layers' in GGUF metadata");
    }
    if (target_layer_ids.size() != 3) {
        throw std::runtime_error("EAGLE3 requires exactly 3 entries in 'extract_layers'");
    }
    LLAMA_LOG_INFO("%s: EAGLE3 extract_layers = [%d, %d, %d]\n", __func__,
            target_layer_ids[0],
            target_layer_ids[1],
            target_layer_ids[2]);

    uint32_t n_embd_tgt = 0;

    ml.get_key(LLM_KV_TARGET_HIDDEN_SIZE, n_embd_tgt);
    LLAMA_LOG_INFO("%s: EAGLE3 n_embd_tgt = %u (draft n_embd = %u)\n", __func__, n_embd_tgt, hparams.n_embd);

    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * n_embd_tgt;

    // eagle3 norm_before_residual (optional, default false)
    // compatible with Readhat eagle3 speculator model
    ml.get_key(LLM_KV_NORM_BEFORE_RESIDUAL, hparams.norm_before_residual, false);
    if (hparams.norm_before_residual) {
        LLAMA_LOG_INFO("%s: EAGLE3gnorm_before_residual = true\n", __func__);
    }

    // eagle3 norm_before_fc (optional, default false)
    // compatible with eagle3.1 (e.g. nvidia/gpt-oss-120b-Eagle3-v3)
    ml.get_key(LLM_KV_NORM_BEFORE_FC, hparams.norm_before_fc, false);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_eagle3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t n_embd_attn_input = 2 * n_embd;

    uint32_t packed_version = 0;
    eagle_w1a8 = ml->get_key("eagle3.w1a1.version", packed_version, false);
    const std::set<std::string> expected_weights = {
        "fc.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
        "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
    };
    std::set<std::string> allowed_keys;
    std::set<std::string> expected_packed;
    if (eagle_w1a8) {
        uint32_t group_size = 0, bits = 0;
        std::vector<std::string> groups, weights;
        std::string bit_order, sign_rule, scale_rule, arithmetic;
        ml->get_key("eagle3.w1a1.scale_group_size", group_size);
        ml->get_key("eagle3.w1a1.activation_bits", bits);
        ml->get_arr("eagle3.w1a1.groups", groups);
        ml->get_arr("eagle3.w1a1.tensors", weights);
        ml->get_key("eagle3.w1a1.bit_order", bit_order);
        ml->get_key("eagle3.w1a1.sign_rule", sign_rule);
        ml->get_key("eagle3.w1a1.scale_rule", scale_rule);
        ml->get_key("eagle3.w1a1.arithmetic", arithmetic);
        const std::set<std::string> expected_groups = {"fusion", "attention", "ffn", "head"};
        const char * ambient_bits = std::getenv("GGML_W1AX_ACT_BITS");
        if (packed_version != 2 || group_size != 0 || bits != 8 || n_layer != 1 ||
                groups.size() != 4 || std::set<std::string>(groups.begin(), groups.end()) != expected_groups ||
                weights.size() != 9 || std::set<std::string>(weights.begin(), weights.end()) != expected_weights ||
                bit_order != "little" || sign_rule != "nonnegative_is_one" ||
                (scale_rule != "f32_mean_abs" && scale_rule != "f32_nonnegative_least_squares" &&
                 scale_rule != "f32_learned_nonnegative") || arithmetic != "f32" ||
                (ambient_bits && std::string(ambient_bits) != "8")) {
            throw std::runtime_error("EAGLE3 packed model requires complete fixed row W1A8 v2 metadata");
        }
        for (const char * name : {"version", "scale_group_size", "activation_bits", "groups", "tensors",
                                  "bit_order", "sign_rule", "scale_rule", "arithmetic"}) {
            allowed_keys.insert(std::string("eagle3.w1a1.") + name);
        }
        for (const auto & weight : expected_weights) {
            std::string audit = weight;
            std::replace(audit.begin(), audit.end(), '.', '_');
            for (const char * name : {"logical_k", "packed", "scale"}) {
                allowed_keys.insert("eagle3.w1a1.tensor." + audit + "." + name);
            }
            expected_packed.insert(weight.substr(0, weight.size() - 7) + ".w1a1_packed");
            expected_packed.insert(weight.substr(0, weight.size() - 7) + ".w1a1_scale");
        }
        LLAMA_LOG_INFO("%s: complete nine-linear fixed row W1A8, native packed signs/A8\n", __func__);
    }
    for (int64_t i = 0; i < gguf_get_n_kv(ml->metadata); ++i) {
        const std::string key = gguf_get_key(ml->metadata, i);
        if ((key.find("eagle3.w1a1.") == 0 && !allowed_keys.count(key)) ||
                key.find("eagle3.w1a1_head.") == 0 ||
                (eagle_w1a8 && (key.find("eagle3.affine_weights.") == 0 || key.find("eagle3.fusion_correction.") == 0))) {
            throw std::runtime_error("unsupported EAGLE3 binary metadata: " + key);
        }
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(ml->metadata); ++i) {
        const std::string name = gguf_get_tensor_name(ml->metadata, i);
        if ((name.find(".w1a1_") != std::string::npos || name.find(".w1ax_") != std::string::npos) &&
                !expected_packed.count(name)) {
            throw std::runtime_error("unadmitted EAGLE3 binary tensor: " + name);
        }
    }
    auto load_linear = [&](llm_tensor tensor, int bid, int64_t k, int64_t rows,
                           ggml_tensor *& dense, llama_w1a8_linear & binary, int flags = 0) {
        if (!eagle_w1a8) {
            dense = create_tensor(tn(tensor, "weight", bid), {k, rows}, flags);
            return;
        }
        if (k <= 0 || k % 32 || k > INT32_MAX / 127 || rows <= 0) {
            throw std::runtime_error("EAGLE3 fixed W1A8 requires positive K divisible by32 and bounded integer dots");
        }
        const std::string weight = tn(tensor, "weight", bid).str();
        const std::string base = weight.substr(0, weight.size() - 7);
        const auto * packed = ml->get_tensor_meta((base + ".w1a1_packed").c_str());
        const auto * scales = ml->get_tensor_meta((base + ".w1a1_scale").c_str());
        std::string audit = weight;
        std::replace(audit.begin(), audit.end(), '.', '_');
        uint32_t audited_k = 0;
        std::string packed_name, scale_name;
        ml->get_key("eagle3.w1a1.tensor." + audit + ".logical_k", audited_k);
        ml->get_key("eagle3.w1a1.tensor." + audit + ".packed", packed_name);
        ml->get_key("eagle3.w1a1.tensor." + audit + ".scale", scale_name);
        if (ml->get_tensor_meta(weight.c_str()) || !packed || !scales ||
                packed->type != GGML_TYPE_I32 || scales->type != GGML_TYPE_F32 ||
                packed->ne[0] != (k + 31) / 32 || packed->ne[1] != rows ||
                packed->ne[2] != 1 || packed->ne[3] != 1 ||
                scales->ne[0] != rows || scales->ne[1] != 1 || scales->ne[2] != 1 || scales->ne[3] != 1 ||
                audited_k != k || packed_name != base + ".w1a1_packed" || scale_name != base + ".w1a1_scale") {
            throw std::runtime_error("EAGLE3 W1A8 tensor type/shape/audit or dense-shadow mismatch: " + weight);
        }
        binary.packed = create_tensor(LLM_TN_IMPL(LLM_ARCH_EAGLE3, tensor, "w1a1_packed", bid, -1), {(k + 31) / 32, rows}, 0);
        binary.scales = create_tensor(LLM_TN_IMPL(LLM_ARCH_EAGLE3, tensor, "w1a1_scale", bid, -1), {rows}, 0);
        binary.logical_k = k;
        dense = nullptr;
        LLAMA_LOG_INFO("%s: W1A8 packed %s K=%lld rows=%lld bytes=%zu\n", __func__, weight.c_str(),
                       (long long) k, (long long) rows, ggml_nbytes(binary.packed) + ggml_nbytes(binary.scales));
    };

    // Get vocab size from the d2t tensor in the GGUF file (optional - only needed if eagle3 has different vocab_size than target)
    // d2t: draft to target vocabulary mapping
    int64_t n_draft_vocab = n_vocab;  // Default: same as target vocab
    const struct ggml_tensor * d2t_meta = ml->get_tensor_meta("d2t");
    if (d2t_meta) {
        n_draft_vocab = d2t_meta->ne[0]; // update draft vocab size
        d2t = create_tensor(tn(LLM_TENSOR_D2T), {n_draft_vocab}, 0);
        LLAMA_LOG_INFO("%s: EAGLE3 using d2t mapping (draft_vocab_size = %lld)\n", __func__, (long long)n_draft_vocab);
    } else {
        d2t = nullptr; // no d2t, use default vocab size
        LLAMA_LOG_INFO("%s: EAGLE3 without d2t - sharing same vocab_size with target (vocab_size = %lld)\n", __func__, (long long)n_draft_vocab);
    }

    // Feature fusion layer: projects 3 target layers to draft hidden size
    load_linear(LLM_TENSOR_FC, -1, n_embd_inp, n_embd, fc, fc_w1a8);

    // RMSNorm on the fused target features (input to fc), only when norm_before_fc is set.
    if (hparams.norm_before_fc) {
        output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), {n_embd_inp}, 0);
    }

    // Output layer (uses draft vocab size)
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    load_linear(LLM_TENSOR_OUTPUT, -1, n_embd, n_draft_vocab, output, output_w1a8, TENSOR_NOT_REQUIRED);

    // Token embeddings (optional - Llama 3.3 70B EAGLE3 has its own)
    const struct ggml_tensor * tok_embd_meta = ml->get_tensor_meta(tn(LLM_TENSOR_TOKEN_EMBD, "weight").str().c_str());
    if (tok_embd_meta) {
        if (eagle_w1a8) {
            throw std::runtime_error("W1A8 EAGLE must borrow exact target embeddings; private embedding rejected");
        }
        const int64_t n_target_vocab = tok_embd_meta->ne[1];
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_target_vocab}, 0);
        LLAMA_LOG_INFO("%s: EAGLE3 using its own token_embd (vocab = %lld)\n", __func__, (long long)n_target_vocab);
    }

    // Single decoder layer
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // input_layernorm: applied to token embeddings
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // eagle3 specific: hidden_norm applied to fused target features
        layer.attn_norm_2 = create_tensor(tn(LLM_TENSOR_ATTN_NORM_2, "weight", i), {n_embd}, 0);

        // Attention takes input_embeds_normed + fused_target_normed as input
        load_linear(LLM_TENSOR_ATTN_Q, i, n_embd_attn_input, n_embd_head_k * n_head, layer.wq, layer.wq_w1a8);
        load_linear(LLM_TENSOR_ATTN_K, i, n_embd_attn_input, n_embd_k_gqa, layer.wk, layer.wk_w1a8);
        load_linear(LLM_TENSOR_ATTN_V, i, n_embd_attn_input, n_embd_v_gqa, layer.wv, layer.wv_w1a8);
        load_linear(LLM_TENSOR_ATTN_OUT, i, n_embd_head_k * n_head, n_embd, layer.wo, layer.wo_w1a8);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        load_linear(LLM_TENSOR_FFN_GATE, i, n_embd, n_ff, layer.ffn_gate, layer.ffn_gate_w1a8);
        load_linear(LLM_TENSOR_FFN_DOWN, i, n_ff, n_embd, layer.ffn_down, layer.ffn_down_w1a8);
        load_linear(LLM_TENSOR_FFN_UP, i, n_embd, n_ff, layer.ffn_up, layer.ffn_up_w1a8);

        // rope_freqs for llama3 rope scaling (optional - only if eagle3 config has rope_scaling)
        layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_rot/2}, TENSOR_NOT_REQUIRED);
    }
}

template <>
ggml_tensor * llama_model_eagle3::graph<true>::build_inp_embd_enc() const {
    ggml_tensor * cur = nullptr;

    // Input: Target model features (3 layers concatenated: low, mid, high)
    // Data will be provided via ubatch->embd in encode_eagle3_features()
    auto inp_target = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());
    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_tokens);
    ggml_set_input(inp_target->embd);

    cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// eagle3 Encoder: processes target model features through feature fusion layer
// Input: target_features e.g. [12288, n_tokens] from target model layers low, middle, high
// Output: g_embeddings e.g. [4096, n_tokens] stored in context
template <>
llama_model_eagle3::graph<true>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = nullptr;

    cur = build_inp_embd_enc();

    // RMSNorm on the fused target features before fc
    if (hparams.norm_before_fc) {
        cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
        cb(cur, "enc_input_norm", -1);
    }

    // Feature fusion layer
    cur = model.fc_w1a8.packed
        ? ggml_w1ax_mul_mat(ctx0, model.fc_w1a8.packed, model.fc_w1a8.scales,
                           cur, model.fc_w1a8.logical_k, 8)
        : build_lora_mm(model.fc, cur);
    cb(cur, "fc_out", -1);

    // Output: g_embeddings e.g. [4096, n_tokens]
    // store in t_h_nextn (same as MTP) so can be read via llama_get_embeddings_nextn(ctx_dft)
    ggml_set_output(cur);
    res->t_h_nextn = cur;

    ggml_build_forward_expand(gf, cur);
}

// eagle3 Decoder: processes draft tokens using g_embeddings from encoder
// Input: draft tokens + g_embeddings from encoder
// Output: draft logits
template <>
llama_model_eagle3::graph<false>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_layer == 1);  // eagle3 has only one decoder layer

    auto project = [&](ggml_tensor * dense, const llama_w1a8_linear & binary,
                       ggml_tensor * acts, ggml_tensor * shared = nullptr) {
        if (!binary.packed) {
            return build_lora_mm(dense, acts);
        }
        if (!ggml_is_contiguous(acts)) {
            acts = ggml_cont(ctx0, acts);
        }
        return shared
            ? ggml_w1ax_mul_mat_shared(ctx0, binary.packed, binary.scales, shared, binary.logical_k, 8)
            : ggml_w1ax_mul_mat(ctx0, binary.packed, binary.scales, acts, binary.logical_k, 8);
    };

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // eagle3 Decoder receives:
    // 1. Token embeddings (e.g.from eagle3's own tok_embd for Llama 3.3 70B, or target model for Llama 3.1 8B)
    // 2. g_embeddings from encoder
    auto * tok_embd = model.tok_embd;
    if (model.tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "EAGLE3 decoder requires token embeddings (own or from target model)");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * inp_embd = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inp_embd, "inp_embd", -1);

    ggml_tensor * inp_g = inp->embd;
    cb(inp_g, "inp_g_embeddings", -1);

    res->add_input(std::move(inp));

    inpL = inp_g;

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    // Single decoder layer (il = 0)
    const int il = 0;
    {
        // Apply input_layernorm to the token embeddings
        ggml_tensor * embd_norm = build_norm(inp_embd,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(embd_norm, "embd_norm", il);

        // Apply hidden_norm to inp_g
        ggml_tensor * g_norm = build_norm(inp_g,
                model.layers[il].attn_norm_2, NULL,
                LLM_NORM_RMS, -1);
        cb(g_norm, "g_norm", il);

        // norm_before_residual: determines what goes into the residual connection (compatible with Readhat eagle3 speculator model)
        // - false (default): use raw inp_g for residual
        // - true: use normalized g_norm for residual
        // inpL is the concatenated input (normalized inp_embd + normalized inp_g)
        ggml_tensor * inpSA = hparams.norm_before_residual ? g_norm : inpL;

        // Concatenate normalized inp_embd and normalized inp_g
        cur = ggml_concat(ctx0, embd_norm, g_norm, il);
        cb(cur, "concat_embd", il);

        // Self-attention with concatenated input
        ggml_tensor * qkv_pack = model.eagle_w1a8 ? ggml_w1ax_pack(ctx0, cur, 8) : nullptr;
        ggml_tensor * Qcur = project(model.layers[il].wq, model.layers[il].wq_w1a8, cur, qkv_pack);
        cb(Qcur, "Qcur", il);

        ggml_tensor * Kcur = project(model.layers[il].wk, model.layers[il].wk_w1a8, cur, qkv_pack);
        cb(Kcur, "Kcur", il);

        ggml_tensor * Vcur = project(model.layers[il].wv, model.layers[il].wv_w1a8, cur, qkv_pack);
        cb(Vcur, "Vcur", il);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        // rope freq factors, returns nullptr if not available
        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        // RoPE
        Qcur = ggml_rope_ext(
                ctx0, Qcur, inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );
        Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow
                );

        cb(Qcur, "Qcur_rope", il);
        cb(Kcur, "Kcur_rope", il);

        cur = build_attn(inp_attn,
                model.layers[il].wo_w1a8.packed ? nullptr : model.layers[il].wo, NULL, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        if (model.layers[il].wo_w1a8.packed) {
            cur = project(nullptr, model.layers[il].wo_w1a8, cur);
        }

        // Add residual and update it
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // Apply FFN norm to the sum
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "post_attn_norm", il);

        if (model.eagle_w1a8) {
            ggml_tensor * gate_up = ggml_w1ax_pack(ctx0, cur, 8);
            ggml_tensor * up = project(nullptr, model.layers[il].ffn_up_w1a8, cur, gate_up);
            ggml_tensor * gate = project(nullptr, model.layers[il].ffn_gate_w1a8, cur, gate_up);
            cur = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
            cur = project(nullptr, model.layers[il].ffn_down_w1a8, cur);
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        // Output norm with residual
        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "eagle3_prenorm", il);

        inpL = cur;
    }

    cur = inpL;

    // Output prenorm state (for next token's g_embeddings in autoregressive generation)
    ggml_set_output(cur);
    res->t_h_nextn = cur;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // lm_head - projects to draft vocabulary
    // if the draft has no own output projection, inherit the target model's lm_head
    auto * output = model.output;
    if (output == nullptr && !model.output_w1a8.packed) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->output != nullptr && "EAGLE3 decoder requires an output projection (own or from target model)");
        output = model_other->output;
    }
    cur = project(output, model.output_w1a8, cur);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_eagle3::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(*this, params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            return std::make_unique<graph<false>>(*this, params);
        default:
            GGML_ABORT("invalid graph type");
    };
}
