#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct synthetic_gguf {
    gguf_context * gf = nullptr;
    ggml_context * ctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    synthetic_gguf(size_t max_tensors) {
        gf = gguf_init_empty();
        ggml_init_params params = { max_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
        ctx = ggml_init(params);
        require(gf != nullptr && ctx != nullptr, "failed to init gguf/ggml context");
    }

    ~synthetic_gguf() {
        if (gf) {
            gguf_free(gf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }

    void add_f32_1d(const char * name, int64_t ne0, float value) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        storage.emplace_back(ggml_nbytes(t));
        float * p = (float *) storage.back().data();
        for (int64_t i = 0; i < ne0; ++i) {
            p[i] = value;
        }
        t->data = storage.back().data();
        gguf_add_tensor(gf, t);
    }

    void add_f32_2d(const char * name, int64_t ne0, int64_t ne1, const std::vector<float> & data) {
        require((int64_t) data.size() == ne0 * ne1, "unexpected f32 tensor size");
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        storage.emplace_back(ggml_nbytes(t));
        std::memcpy(storage.back().data(), data.data(), ggml_nbytes(t));
        t->data = storage.back().data();
        gguf_add_tensor(gf, t);
    }

    void add_quant_2d(const char * name, ggml_type type, int64_t ne0, int64_t ne1, const std::vector<float> & data) {
        require((int64_t) data.size() == ne0 * ne1, "unexpected quant tensor size");
        ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
        ggml_set_name(t, name);
        storage.emplace_back(ggml_nbytes(t));
        const size_t nbytes = ggml_quantize_chunk(type, data.data(), storage.back().data(), 0, ne1, ne0, nullptr);
        require(nbytes == ggml_nbytes(t), "quantize chunk size mismatch");
        t->data = storage.back().data();
        gguf_add_tensor(gf, t);
    }

    void write(const std::string & path) {
        require(gguf_write_to_file(gf, path.c_str(), false), "failed to write synthetic gguf");
    }
};

static std::vector<float> det_matrix(int64_t ne0, int64_t ne1, uint32_t seed) {
    std::vector<float> out((size_t) (ne0 * ne1));
    uint32_t s = seed;
    for (size_t i = 0; i < out.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        out[i] = u * 0.25f;
    }
    return out;
}

static void set_common_vocab(gguf_context * gf, int32_t n_vocab, int32_t mask_id) {
    std::vector<std::string> tokens((size_t) n_vocab);
    std::vector<const char *> ptrs((size_t) n_vocab);
    std::vector<float> scores((size_t) n_vocab, 0.0f);
    std::vector<int32_t> types((size_t) n_vocab, 1);
    for (int32_t i = 0; i < n_vocab; ++i) {
        tokens[(size_t) i] = "tok" + std::to_string(i);
        ptrs[(size_t) i] = tokens[(size_t) i].c_str();
    }
    gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", ptrs.data(), (size_t) n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), (size_t) n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), (size_t) n_vocab);
    gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2);
    if (mask_id >= 0) {
        gguf_set_val_u32(gf, "tokenizer.ggml.mask_token_id", (uint32_t) mask_id);
    }
}

static void write_target_model(const std::string & path, int32_t n_vocab, int32_t n_embd, int32_t n_ff,
        const std::vector<float> & embd_f32) {
    synthetic_gguf g(16);
    gguf_set_val_str(g.gf, "general.architecture", "llama");
    gguf_set_val_str(g.gf, "general.name", "synthetic-target");
    gguf_set_val_u32(g.gf, "llama.context_length", 64);
    gguf_set_val_u32(g.gf, "llama.embedding_length", (uint32_t) n_embd);
    gguf_set_val_u32(g.gf, "llama.block_count", 1);
    gguf_set_val_u32(g.gf, "llama.feed_forward_length", (uint32_t) n_ff);
    gguf_set_val_u32(g.gf, "llama.attention.head_count", 2);
    gguf_set_val_u32(g.gf, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(g.gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(g.gf, "llama.rope.freq_base", 10000.0f);
    set_common_vocab(g.gf, n_vocab, -1);

    g.add_quant_2d("token_embd.weight", GGML_TYPE_Q8_0, n_embd, n_vocab, embd_f32);
    g.add_f32_1d("output_norm.weight", n_embd, 1.0f);
    g.add_f32_1d("blk.0.attn_norm.weight", n_embd, 1.0f);
    g.add_f32_2d("blk.0.attn_q.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 11));
    g.add_f32_2d("blk.0.attn_k.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 12));
    g.add_f32_2d("blk.0.attn_v.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 13));
    g.add_f32_2d("blk.0.attn_output.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 14));
    g.add_f32_1d("blk.0.ffn_norm.weight", n_embd, 1.0f);
    g.add_f32_2d("blk.0.ffn_gate.weight", n_embd, n_ff, det_matrix(n_embd, n_ff, 15));
    g.add_f32_2d("blk.0.ffn_up.weight", n_embd, n_ff, det_matrix(n_embd, n_ff, 16));
    g.add_f32_2d("blk.0.ffn_down.weight", n_ff, n_embd, det_matrix(n_ff, n_embd, 17));
    g.write(path);
}

enum dflash_vocab_mode {
    DFLASH_VOCAB_SHARED_TARGET,
    DFLASH_VOCAB_FULL_Q4_0,
    DFLASH_VOCAB_SHORTLIST_Q4_0,
};

static void write_dflash_model(const std::string & path, int32_t n_vocab, int32_t n_embd, int32_t n_ff,
        int32_t mask_id, const std::vector<float> & target_embd_f32,
        dflash_vocab_mode mode, const std::vector<int32_t> & shortlist_ids) {
    synthetic_gguf g(24);
    gguf_set_val_str(g.gf, "general.architecture", "dflash");
    gguf_set_val_str(g.gf, "general.name", "synthetic-dflash");
    gguf_set_val_u32(g.gf, "dflash.context_length", 64);
    gguf_set_val_u32(g.gf, "dflash.embedding_length", (uint32_t) n_embd);
    gguf_set_val_u32(g.gf, "dflash.block_count", 1);
    gguf_set_val_u32(g.gf, "dflash.feed_forward_length", (uint32_t) n_ff);
    gguf_set_val_u32(g.gf, "dflash.attention.head_count", 2);
    gguf_set_val_u32(g.gf, "dflash.attention.head_count_kv", 2);
    gguf_set_val_f32(g.gf, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(g.gf, "dflash.rope.freq_base", 10000.0f);
    gguf_set_val_u32(g.gf, "dflash.block_size", 4);
    const int32_t target_layers[1] = { 0 };
    gguf_set_arr_data(g.gf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);
    set_common_vocab(g.gf, n_vocab, mask_id);

    // Derive dequantized Q8_0 target rows so Q4_0 tables match runtime conversion from target tok_embd.
    std::vector<uint8_t> q8_buf(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * (size_t) n_vocab);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, target_embd_f32.data(), q8_buf.data(), 0, n_vocab, n_embd, nullptr);
    std::vector<float> q8_deq((size_t) (n_embd * n_vocab));
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
    for (int32_t tok = 0; tok < n_vocab; ++tok) {
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(
                q8_buf.data() + (size_t) tok * q8_row,
                q8_deq.data() + (size_t) tok * n_embd,
                n_embd);
    }

    if (mode == DFLASH_VOCAB_FULL_Q4_0) {
        g.add_quant_2d("token_embd.weight", GGML_TYPE_Q4_0, n_embd, n_vocab, q8_deq);
        g.add_quant_2d("output.weight", GGML_TYPE_Q4_0, n_embd, n_vocab, q8_deq);
    } else if (mode == DFLASH_VOCAB_SHORTLIST_Q4_0) {
        gguf_set_arr_data(g.gf, "dflash.vocab_shortlist", GGUF_TYPE_INT32, shortlist_ids.data(), shortlist_ids.size());
        gguf_set_val_bool(g.gf, "dflash.vocab_shortlist.rows_only", true);
        std::vector<float> sl_rows((size_t) n_embd * shortlist_ids.size());
        for (size_t i = 0; i < shortlist_ids.size(); ++i) {
            std::memcpy(
                    sl_rows.data() + i * (size_t) n_embd,
                    q8_deq.data() + (size_t) shortlist_ids[i] * (size_t) n_embd,
                    (size_t) n_embd * sizeof(float));
        }
        g.add_quant_2d("token_embd.shortlist", GGML_TYPE_Q4_0, n_embd, (int64_t) shortlist_ids.size(), sl_rows);
    }

    g.add_f32_2d("fc.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 21));
    g.add_f32_1d("enc.output_norm.weight", n_embd, 1.0f);
    g.add_f32_1d("output_norm.weight", n_embd, 1.0f);
    g.add_f32_1d("blk.0.attn_norm.weight", n_embd, 1.0f);
    g.add_f32_2d("blk.0.attn_q.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 22));
    g.add_f32_2d("blk.0.attn_k.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 23));
    g.add_f32_2d("blk.0.attn_v.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 24));
    g.add_f32_2d("blk.0.attn_output.weight", n_embd, n_embd, det_matrix(n_embd, n_embd, 25));
    g.add_f32_1d("blk.0.ffn_norm.weight", n_embd, 1.0f);
    g.add_f32_2d("blk.0.ffn_gate.weight", n_embd, n_ff, det_matrix(n_embd, n_ff, 26));
    g.add_f32_2d("blk.0.ffn_up.weight", n_embd, n_ff, det_matrix(n_embd, n_ff, 27));
    g.add_f32_2d("blk.0.ffn_down.weight", n_ff, n_embd, det_matrix(n_ff, n_embd, 28));
    g.write(path);
}

static void inject_features(llama_context * ctx_dft, const std::vector<float> & feat, llama_seq_id seq_id) {
    common_batch batch_inj(ctx_dft);
    const llama_pos pos[4] = { 0, 0, 0, 0 };
    batch_inj.add_embd({ feat.data(), 1, feat.size() }, pos, seq_id, false);
    require(llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inj.get()) == 0, "feature injection failed");
}

static std::vector<float> decode_block(llama_context * ctx_dft, int32_t n_vocab,
        const std::vector<std::pair<llama_seq_id, std::vector<llama_token>>> & seq_blocks) {
    common_batch batch(ctx_dft);
    int32_t n_out = 0;
    for (const auto & entry : seq_blocks) {
        const llama_seq_id sid = entry.first;
        llama_memory_seq_rm(llama_get_memory(ctx_dft), sid, 1, -1);
        const auto & toks = entry.second;
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.add(toks[i], (llama_pos) (1 + i), sid, true);
            ++n_out;
        }
    }
    require(llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "block decode failed");
    std::vector<float> out((size_t) n_out * (size_t) n_vocab);
    for (int32_t i = 0; i < n_out; ++i) {
        const float * logits = llama_get_logits_ith(ctx_dft, i);
        require(logits != nullptr, "missing logits");
        std::memcpy(out.data() + (size_t) i * (size_t) n_vocab, logits, (size_t) n_vocab * sizeof(float));
    }
    return out;
}

static void check_logits_subset(const std::vector<float> & got, const std::vector<float> & ref,
        int32_t n_vocab, int32_t row, const std::vector<bool> & allowed, const char * label) {
    const float * g = got.data() + (size_t) row * (size_t) n_vocab;
    const float * r = ref.data() + (size_t) row * (size_t) n_vocab;
    for (int32_t tok = 0; tok < n_vocab; ++tok) {
        if (allowed[(size_t) tok]) {
            if (!std::isfinite(g[tok]) || std::fabs(g[tok] - r[tok]) > 1e-3f) {
                std::fprintf(stderr, "FAIL (%s): row %d tok %d got=%f ref=%f\n", label, row, tok, g[tok], r[tok]);
                std::exit(1);
            }
        } else {
            if (!(std::isinf(g[tok]) && g[tok] < 0.0f)) {
                std::fprintf(stderr, "FAIL (%s): row %d tok %d expected -inf, got=%f\n", label, row, tok, g[tok]);
                std::exit(1);
            }
        }
    }
}

static llama_context_ptr make_draft_ctx(llama_model * model_dft, llama_context * ctx_tgt, uint32_t n_seq_max) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_seq_max = n_seq_max;
    cp.ctx_other = ctx_tgt;
    llama_context_ptr ctx(llama_init_from_model(model_dft, cp));
    require(ctx != nullptr, "failed to create draft context");
    llama_set_causal_attn(ctx.get(), false);
    return ctx;
}

int main() {
    llama_backend_init();

    const int32_t n_vocab = 64;
    const int32_t n_embd = 32;
    const int32_t n_ff = 32;
    const int32_t mask_id = 55; // deliberately outside the fixed shortlist
    const std::vector<int32_t> shortlist_ids = { 0, 1, 2, 5, 7, 10, 13, 17, 20, 25, 30, 35 };

    const std::filesystem::path tmpdir = std::filesystem::temp_directory_path() / "llama-test-dflash-shortlist";
    std::filesystem::create_directories(tmpdir);

    const std::string p_tgt = (tmpdir / "target.gguf").string();
    const std::string p_dft_shared = (tmpdir / "dflash-shared.gguf").string();
    const std::string p_dft_full_q4 = (tmpdir / "dflash-full-q4.gguf").string();
    const std::string p_dft_sl_q4 = (tmpdir / "dflash-shortlist-q4.gguf").string();

    const std::vector<float> embd_f32 = det_matrix(n_embd, n_vocab, 1);
    write_target_model(p_tgt, n_vocab, n_embd, n_ff, embd_f32);
    write_dflash_model(p_dft_shared, n_vocab, n_embd, n_ff, mask_id, embd_f32, DFLASH_VOCAB_SHARED_TARGET, {});
    write_dflash_model(p_dft_full_q4, n_vocab, n_embd, n_ff, mask_id, embd_f32, DFLASH_VOCAB_FULL_Q4_0, {});
    write_dflash_model(p_dft_sl_q4, n_vocab, n_embd, n_ff, mask_id, embd_f32, DFLASH_VOCAB_SHORTLIST_Q4_0, shortlist_ids);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;

    llama_model_ptr m_tgt(llama_model_load_from_file(p_tgt.c_str(), mp));
    llama_model_ptr m_dft_shared(llama_model_load_from_file(p_dft_shared.c_str(), mp));
    llama_model_ptr m_dft_full_q4(llama_model_load_from_file(p_dft_full_q4.c_str(), mp));
    llama_model_ptr m_dft_sl_q4(llama_model_load_from_file(p_dft_sl_q4.c_str(), mp));
    require(m_tgt && m_dft_shared && m_dft_full_q4 && m_dft_sl_q4, "failed to load synthetic models");

    size_t n_emb = 99;
    require(llama_model_dflash_vocab_shortlist(m_dft_shared.get(), &n_emb) == nullptr && n_emb == 0,
            "plain drafter should report no embedded shortlist");

    const int32_t * emb_sl = llama_model_dflash_vocab_shortlist(m_dft_sl_q4.get(), &n_emb);
    require(emb_sl != nullptr && n_emb == shortlist_ids.size(), "shortlist drafter should report embedded shortlist");
    require(std::equal(emb_sl, emb_sl + n_emb, shortlist_ids.begin()), "embedded shortlist ids mismatch");

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx = 64;
    cp_tgt.n_batch = 16;
    cp_tgt.n_ubatch = 16;
    cp_tgt.n_seq_max = 2;
    llama_context_ptr ctx_tgt(llama_init_from_model(m_tgt.get(), cp_tgt));
    require(ctx_tgt != nullptr, "failed to create target context");

    const std::vector<float> feat0 = det_matrix(n_embd, 1, 101);
    const std::vector<float> feat1 = det_matrix(n_embd, 1, 102);

    // 1. Non-shortlisted baseline (shared target output table)
    std::vector<float> ref_shared_s0;
    std::vector<float> ref_shared_s1;
    {
        auto ctx_dft = make_draft_ctx(m_dft_shared.get(), ctx_tgt.get(), 2);
        inject_features(ctx_dft.get(), feat0, 0);
        inject_features(ctx_dft.get(), feat1, 1);
        auto logits = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 5, mask_id, mask_id } },
            { 1, { 10, mask_id, mask_id } },
        });
        ref_shared_s0.assign(logits.begin(), logits.begin() + 3 * n_vocab);
        ref_shared_s1.assign(logits.begin() + 3 * n_vocab, logits.end());
    }

    // 2. Mode A: Full-table shortlist with per-sequence request rows, overflow, and reset/eviction
    {
        auto ctx_dft = make_draft_ctx(m_dft_shared.get(), ctx_tgt.get(), 2);

        const int32_t bad_dup[2] = { 1, 1 };
        require(!llama_vocab_shortlist_init(ctx_dft.get(), bad_dup, 2, 2), "duplicate shortlist token must fail");
        const int32_t bad_oor[1] = { n_vocab };
        require(!llama_vocab_shortlist_init(ctx_dft.get(), bad_oor, 1, 2), "out-of-range shortlist token must fail");

        require(llama_vocab_shortlist_init(ctx_dft.get(), shortlist_ids.data(), shortlist_ids.size(), 2),
                "mode A shortlist init failed");
        require(!llama_vocab_shortlist_init(ctx_dft.get(), shortlist_ids.data(), shortlist_ids.size(), 2),
                "double shortlist init must fail");

        inject_features(ctx_dft.get(), feat0, 0);
        inject_features(ctx_dft.get(), feat1, 1);

        std::vector<bool> base_allowed((size_t) n_vocab, false);
        for (int32_t id : shortlist_ids) {
            base_allowed[(size_t) id] = true;
        }

        // Before adding request tokens, only fixed shortlist ids are scored
        auto logits_init = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 5, mask_id, mask_id } },
            { 1, { 10, mask_id, mask_id } },
        });
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_init, ref_shared_s0, n_vocab, r, base_allowed, "modeA-fixed-s0");
        }
        std::vector<float> logits_init_s1(logits_init.begin() + 3 * n_vocab, logits_init.end());
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_init_s1, ref_shared_s1, n_vocab, r, base_allowed, "modeA-fixed-s1");
        }

        // Add disjoint out-of-shortlist tokens per sequence and test capacity limit (rows_per_seq = 2)
        const llama_token s0_toks[3] = { 41, 42, 43 };
        const llama_token s1_toks[1] = { 50 };
        require(llama_vocab_shortlist_add(ctx_dft.get(), 0, s0_toks, 3) == 1, "expected 1 refused token on seq 0");
        require(llama_vocab_shortlist_add(ctx_dft.get(), 1, s1_toks, 1) == 0, "expected 0 refused tokens on seq 1");
        // Adding fixed tokens or duplicates must not consume capacity or be refused
        const llama_token dup_and_fixed[2] = { 5, 41 };
        require(llama_vocab_shortlist_add(ctx_dft.get(), 0, dup_and_fixed, 2) == 0, "fixed/dup add should refuse 0");

        auto logits_req = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 5, mask_id, mask_id } },
            { 1, { 10, mask_id, mask_id } },
        });
        auto allowed_s0 = base_allowed;
        allowed_s0[41] = true;
        allowed_s0[42] = true;
        auto allowed_s1 = base_allowed;
        allowed_s1[50] = true;
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_req, ref_shared_s0, n_vocab, r, allowed_s0, "modeA-req-s0");
        }
        std::vector<float> logits_req_s1(logits_req.begin() + 3 * n_vocab, logits_req.end());
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_req_s1, ref_shared_s1, n_vocab, r, allowed_s1, "modeA-req-s1");
        }

        // Reset seq 0 and add previously-refused token 43 + 44 (must evict freed slots without affecting seq 1)
        llama_vocab_shortlist_reset(ctx_dft.get(), 0);
        const llama_token s0_new[2] = { 43, 44 };
        require(llama_vocab_shortlist_add(ctx_dft.get(), 0, s0_new, 2) == 0, "post-reset add should refuse 0");

        auto logits_reset = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 5, mask_id, mask_id } },
            { 1, { 10, mask_id, mask_id } },
        });
        auto allowed_s0_new = base_allowed;
        allowed_s0_new[43] = true;
        allowed_s0_new[44] = true;
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_reset, ref_shared_s0, n_vocab, r, allowed_s0_new, "modeA-reset-s0");
        }
        std::vector<float> logits_reset_s1(logits_reset.begin() + 3 * n_vocab, logits_reset.end());
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_reset_s1, ref_shared_s1, n_vocab, r, allowed_s1, "modeA-reset-s1");
        }
    }

    // 3. Mode B: Shortlist-only GGUF (Q4_0 token_embd.shortlist) vs full Q4_0 reference
    // Use an out-of-shortlist anchor token (47) AND out-of-shortlist mask token (55) to exercise dynamic input+output conversion.
    std::vector<float> ref_q4_s0;
    {
        auto ctx_dft = make_draft_ctx(m_dft_full_q4.get(), ctx_tgt.get(), 1);
        inject_features(ctx_dft.get(), feat0, 0);
        ref_q4_s0 = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 47, mask_id, mask_id } },
        });
    }

    // 3a. Mode B with rows_per_seq = 2
    {
        auto ctx_dft = make_draft_ctx(m_dft_sl_q4.get(), ctx_tgt.get(), 1);
        // Must fail decode before attaching shortlist
        common_batch bad_batch(ctx_dft.get());
        bad_batch.add(47, 1, 0, true);
        require(llama_process(ctx_dft.get(), LLAMA_PROCESS_TYPE_DECODE, bad_batch.get()) != 0,
                "shortlist-only drafter must reject decode before shortlist init");

        require(llama_vocab_shortlist_init(ctx_dft.get(), emb_sl, n_emb, 2), "mode B shortlist init failed");
        inject_features(ctx_dft.get(), feat0, 0);

        const llama_token req_toks[2] = { 47, 60 };
        require(llama_vocab_shortlist_add(ctx_dft.get(), 0, req_toks, 2) == 0, "mode B add failed");

        auto logits_sl = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 47, mask_id, mask_id } },
        });
        std::vector<bool> allowed((size_t) n_vocab, false);
        for (int32_t id : shortlist_ids) {
            allowed[(size_t) id] = true;
        }
        allowed[47] = true;
        allowed[60] = true;
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_sl, ref_q4_s0, n_vocab, r, allowed, "modeB-req");
        }
    }

    // 3b. Mode B with rows_per_seq = 0 (forces both anchor 47 and mask 55 through the input-row cache)
    {
        auto ctx_dft = make_draft_ctx(m_dft_sl_q4.get(), ctx_tgt.get(), 1);
        require(llama_vocab_shortlist_init(ctx_dft.get(), emb_sl, n_emb, 0), "mode B zero-req init failed");
        inject_features(ctx_dft.get(), feat0, 0);

        const llama_token oot = 47;
        require(llama_vocab_shortlist_add(ctx_dft.get(), 0, &oot, 1) == 1, "zero-req add must refuse out-of-shortlist");

        auto logits_sl = decode_block(ctx_dft.get(), n_vocab, {
            { 0, { 47, mask_id, mask_id } },
        });
        std::vector<bool> allowed((size_t) n_vocab, false);
        for (int32_t id : shortlist_ids) {
            allowed[(size_t) id] = true;
        }
        for (int32_t r = 0; r < 3; ++r) {
            check_logits_subset(logits_sl, ref_q4_s0, n_vocab, r, allowed, "modeB-zero-req");
        }
    }

    std::filesystem::remove_all(tmpdir);
    llama_backend_free();
    std::printf("OK: test-dflash-shortlist\n");
    return 0;
}
