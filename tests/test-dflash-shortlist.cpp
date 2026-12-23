#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static constexpr int32_t n_vocab = 64;
static constexpr int32_t n_embd = 32;
static constexpr int32_t mask_id = 55;
static const std::vector<int32_t> shortlist_ids = { 0, 1, 2, 5, 7, 10, 13, 17, 20, 25, 30, 35 };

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

static void set_common_vocab(gguf_context * gf, bool draft) {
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
    if (draft) {
        gguf_set_val_u32(gf, "tokenizer.ggml.mask_token_id", (uint32_t) mask_id);
    }
}

enum class vocab_mode { tied, untied, shared, full, shortlist };

static llama_model_ptr make_model(const std::string & path, vocab_mode mode) {
    gguf_context_ptr file(gguf_init_empty());
    ggml_context_ptr ctx(ggml_init({ 256*1024, nullptr, false }));
    auto * gf = file.get();
    const bool draft = mode != vocab_mode::tied && mode != vocab_mode::untied;
    const std::string arch = draft ? "dflash" : "llama";
    gguf_set_val_str(gf, "general.architecture", arch.c_str());
    gguf_set_val_u32(gf, (arch + ".context_length").c_str(), 64);
    gguf_set_val_u32(gf, (arch + ".embedding_length").c_str(), n_embd);
    gguf_set_val_u32(gf, (arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(gf, (arch + ".feed_forward_length").c_str(), n_embd);
    gguf_set_val_u32(gf, (arch + ".attention.head_count").c_str(), 2);
    gguf_set_val_f32(gf, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    set_common_vocab(gf, draft);

    auto add = [&](const char * name, ggml_type type, const std::vector<float> & data) {
        auto * t = ggml_new_tensor_2d(ctx.get(), type, n_embd, data.size()/n_embd);
        ggml_set_name(t, name);
        ggml_quantize_chunk(type, data.data(), t->data, 0, t->ne[1], n_embd, nullptr);
        gguf_add_tensor(gf, t);
    };
    const std::vector<float> norm(n_embd, 1.0f);
    if (draft) {
        gguf_set_val_u32(gf, "dflash.block_size", 4);
        const int32_t layer = 0;
        gguf_set_arr_data(gf, "dflash.target_layers", GGUF_TYPE_INT32, &layer, 1);
        add("fc.weight", GGML_TYPE_F32, det_matrix(n_embd, n_embd, 21));
        add("enc.output_norm.weight", GGML_TYPE_F32, norm);
    }
    auto table = det_matrix(n_embd, n_vocab, 1);
    if (!draft) {
        add("token_embd.weight", GGML_TYPE_Q8_0, table);
        if (mode == vocab_mode::untied) {
            add("output.weight", GGML_TYPE_Q8_0, det_matrix(n_embd, n_vocab, 2));
        }
    } else if (mode != vocab_mode::shared) {
        // Match the target's Q8_0 round trip before converting the reference to Q4_0.
        std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_0, n_embd) * n_vocab);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, table.data(), q8.data(), 0, n_vocab, n_embd, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q8.data(), table.data(), table.size());
        if (mode == vocab_mode::full) {
            add("token_embd.weight", GGML_TYPE_Q4_0, table);
            add("output.weight", GGML_TYPE_Q4_0, table);
        } else {
            gguf_set_arr_data(gf, "dflash.vocab_shortlist", GGUF_TYPE_INT32, shortlist_ids.data(), shortlist_ids.size());
            gguf_set_val_bool(gf, "dflash.vocab_shortlist.rows_only", true);
            std::vector<float> rows;
            for (int id : shortlist_ids) {
                rows.insert(rows.end(), table.begin() + id*n_embd, table.begin() + (id + 1)*n_embd);
            }
            add("token_embd.shortlist", GGML_TYPE_Q4_0, rows);
        }
    }
    add("output_norm.weight", GGML_TYPE_F32, norm);
    add("blk.0.attn_norm.weight", GGML_TYPE_F32, norm);
    add("blk.0.ffn_norm.weight", GGML_TYPE_F32, norm);
    uint32_t seed = 22;
    for (const char * name : { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" }) {
        add(("blk.0." + std::string(name) + ".weight").c_str(), GGML_TYPE_F32, det_matrix(n_embd, n_embd, seed++));
    }

    require(gguf_write_to_file(gf, path.c_str(), false), "failed to write synthetic GGUF");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    std::filesystem::remove(path);
    require(model != nullptr, "failed to load synthetic GGUF");
    return model;
}

static void inject_features(llama_context * ctx_dft, const std::vector<float> & feat, llama_seq_id seq_id) {
    common_batch batch_inj(ctx_dft);
    const llama_pos pos[4] = { 0, 0, 0, 0 };
    batch_inj.add_embd({ feat.data(), 1, feat.size() }, pos, seq_id, false);
    require(llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inj.get()) == 0, "feature injection failed");
}

static std::vector<float> decode(llama_context * ctx, const std::vector<llama_token> & anchors, bool last_only = false) {
    common_batch batch(ctx);
    for (llama_seq_id sid = 0; sid < (llama_seq_id) anchors.size(); ++sid) {
        llama_memory_seq_rm(llama_get_memory(ctx), sid, 1, -1);
        batch.add(anchors[sid], 1, sid, !last_only);
        batch.add(mask_id, 2, sid, !last_only);
        batch.add(mask_id, 3, sid, true);
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "block decode failed");
    std::vector<float> out;
    for (size_t i = 0; i < anchors.size() * (last_only ? 1 : 3); ++i) {
        const float * logits = llama_get_logits_ith(ctx, last_only ? 3*i + 2 : i);
        require(logits != nullptr, "missing logits");
        out.insert(out.end(), logits, logits + n_vocab);
    }
    return out;
}

static void check(const std::vector<float> & got, const std::vector<float> & ref,
        const std::vector<std::vector<llama_token>> & extra) {
    require(got.size() == ref.size(), "wrong logit count");
    const size_t stride = got.size()/extra.size();
    for (size_t i = 0; i < got.size(); ++i) {
        const auto & request = extra[i/stride];
        const llama_token id = i % n_vocab;
        const bool allowed = std::find(shortlist_ids.begin(), shortlist_ids.end(), id) != shortlist_ids.end() ||
                             std::find(request.begin(), request.end(), id) != request.end();
        if (allowed ? !(std::fabs(got[i] - ref[i]) <= 1e-3f) : got[i] != -INFINITY) {
            std::fprintf(stderr, "logit %zu: got %f, expected %f\n", i, got[i], allowed ? ref[i] : -INFINITY);
            std::exit(1);
        }
    }
}

static llama_context_ptr make_ctx(llama_model * model, llama_context * ctx_tgt, uint32_t n_seq_max) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_seq_max = n_seq_max;
    cp.ctx_other = ctx_tgt;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    require(ctx != nullptr, "failed to create context");
    if (ctx_tgt) {
        llama_set_causal_attn(ctx.get(), false);
    }
    return ctx;
}

static void run() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = (std::filesystem::temp_directory_path() / ("dflash-" + std::to_string(stamp) + ".gguf")).string();
    auto target = make_model(path, vocab_mode::tied);
    auto shared = make_model(path, vocab_mode::shared);
    auto full = make_model(path, vocab_mode::full);
    auto compact = make_model(path, vocab_mode::shortlist);
    auto tgt = make_ctx(target.get(), nullptr, 2);
    const std::vector<llama_token> anchors = { 5, 10 };
    size_t n = 0;
    require(!llama_model_dflash_vocab_shortlist(shared.get(), &n) && n == 0, "unexpected embedded ids");
    const auto * ids = llama_model_dflash_vocab_shortlist(compact.get(), &n);
    require(ids && n == shortlist_ids.size() && std::equal(ids, ids + n, shortlist_ids.begin()), "wrong embedded ids");

    auto inject = [](llama_context * ctx, int count) {
        for (int i = 0; i < count; ++i) {
            inject_features(ctx, det_matrix(n_embd, 1, 101 + i), i);
        }
    };
    {
        auto ref = make_ctx(shared.get(), tgt.get(), 2);
        auto ctx = make_ctx(shared.get(), tgt.get(), 2);
        const int32_t dup[] = { 1, 1 };
        require(!llama_vocab_shortlist_init(ctx.get(), dup, 2, 2), "accepted duplicate id");
        require(!llama_vocab_shortlist_init(ctx.get(), &n_vocab, 1, 2), "accepted invalid id");
        require(llama_vocab_shortlist_init(ctx.get(), ids, n, 2), "shared init failed");
        require(!llama_vocab_shortlist_init(ctx.get(), ids, n, 2), "accepted double init");
        inject(ref.get(), 2);
        inject(ctx.get(), 2);
        const auto baseline = decode(ref.get(), anchors);
        check(decode(ctx.get(), anchors), baseline, {{}, {}});

        const llama_token a[] = { 41, 42, 43 };
        const llama_token b[] = { 50, 41 };
        const llama_token repeat[] = { 5, 41 };
        require(llama_vocab_shortlist_add(ctx.get(), 0, a, 3) == 1, "wrong overflow");
        require(llama_vocab_shortlist_add(ctx.get(), 1, b, 1) == 0, "second sequence failed");
        require(llama_vocab_shortlist_add(ctx.get(), 0, repeat, 2) == 0, "fixed or duplicate counted");
        check(decode(ctx.get(), anchors), baseline, {{41, 42}, {50}});
        require(llama_vocab_shortlist_add(ctx.get(), 1, b, 2) == 0, "shared request row failed");
        std::vector<float> last(baseline.begin() + 2*n_vocab, baseline.begin() + 3*n_vocab);
        last.insert(last.end(), baseline.begin() + 5*n_vocab, baseline.end());
        check(decode(ctx.get(), anchors, true), last, {{41, 42}, {50, 41}});
        llama_vocab_shortlist_reset(ctx.get(), 0);
        const llama_token next[] = { 43, 44 };
        require(llama_vocab_shortlist_add(ctx.get(), 0, next, 2) == 0, "reset failed");
        check(decode(ctx.get(), anchors), baseline, {{43, 44}, {50, 41}});
    }
    {
        auto untied = make_model(path, vocab_mode::untied);
        auto other = make_ctx(untied.get(), nullptr, 1);
        auto ctx = make_ctx(compact.get(), other.get(), 1);
        require(!llama_vocab_shortlist_init(ctx.get(), ids, n, 2), "accepted untied target");
    }
    auto ref = make_ctx(full.get(), tgt.get(), 1);
    inject(ref.get(), 1);
    const auto baseline = decode(ref.get(), {47});
    for (uint32_t capacity : { 0, 2 }) {
        auto ctx = make_ctx(compact.get(), tgt.get(), 1);
        common_batch bad(ctx.get());
        bad.add(47, 1, 0, true);
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, bad.get()) != 0, "decoded without shortlist");
        require(!llama_vocab_shortlist_init(ctx.get(), ids, n - 1, capacity), "accepted mismatched embedded ids");
        require(llama_vocab_shortlist_init(ctx.get(), ids, n, capacity), "compact init failed");
        inject(ctx.get(), 1);
        check(decode(ctx.get(), {47}), baseline, {{}});
        const llama_token request[] = { 47, 60 };
        require(llama_vocab_shortlist_add(ctx.get(), 0, request, 2) == 2 - capacity, "wrong compact overflow");
        check(decode(ctx.get(), {47}), baseline, {std::vector<llama_token>(request, request + capacity)});
    }
}

int main() {
    llama_backend_init();
    run();
    llama_backend_free();
    std::printf("OK: test-dflash-shortlist\n");
    return 0;
}
