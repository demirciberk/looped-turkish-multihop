// Change of the hidden state between loop passes, read from llama.cpp while it runs.
//
// The server only returns output probabilities. This program runs the same GGUF file with the
// maximum pass count and copies one column per pass: the last token's state after the last
// looped layer ("l_out-<slot>"). Passes do not depend on later passes, so one run gives all.
//
// stdin:  for each prompt its length in bytes, a newline, then the prompt itself
// stdout: for each prompt one line of JSON: n_tokens, norm (per pass), rel (passes 2..T),
//         logits of the option letters after the last pass, coda_gap
// coda_gap compares the last captured state with what the first coda layer receives; it must be 0.
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

struct Capture {
    std::map<std::string, int> pass_of;        // tensor name -> pass
    std::vector<std::vector<float>> last;      // per pass: state of the last token
    std::vector<int> seen;
};

static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    auto & c = *static_cast<Capture *>(user);
    const auto it = c.pass_of.find(t->name);
    if (it == c.pass_of.end()) {
        return !ask;                           // not ours: do not stop the scheduler here
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || t->ne[2] != 1 || t->ne[3] != 1) {
        fprintf(stderr, "unexpected shape or type of %s\n", t->name);
        exit(1);
    }
    auto & v = c.last[it->second];             // later micro-batches overwrite earlier ones
    v.resize(t->ne[0]);
    ggml_backend_tensor_get(t, v.data(), (t->ne[1] - 1) * t->nb[1], t->ne[0] * sizeof(float));
    c.seen[it->second]++;
    return true;
}

static int meta_int(const llama_model * model, const char * key) {
    char buf[64];
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) < 0) {
        fprintf(stderr, "the model has no %s\n", key);
        exit(1);
    }
    return atoi(buf);
}

static double norm(const std::vector<float> & a) {
    double s = 0;
    for (float x : a) s += (double) x * x;
    return std::sqrt(s);
}

static double distance(const std::vector<float> & a, const float * b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
    return std::sqrt(s);
}

static void print_list(const char * name, const std::vector<double> & v) {
    printf("\"%s\": [", name);
    for (size_t i = 0; i < v.size(); ++i) printf("%s%.8g", i ? ", " : "", v[i]);
    printf("], ");
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.gguf passes folder-with-ggml-backends\n", argv[0]);
        return 1;
    }
    const int passes = atoi(argv[2]);
    ggml_backend_load_all_from_path(argv[3]);
    llama_backend_init();

    llama_model_kv_override over[2] = {};
    over[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    snprintf(over[0].key, sizeof(over[0].key), "inkling2_loop.loop.count");
    over[0].val_i64 = passes;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.kv_overrides = over;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    const int start  = meta_int(model, "inkling2_loop.loop.start");
    const int end    = meta_int(model, "inkling2_loop.loop.end");
    const int layers = meta_int(model, "inkling2_loop.block_count");
    Capture cap;
    cap.last.resize(passes);
    for (int p = 0; p < passes; ++p) {
        // the first pass uses the model's own slots, later passes the slots appended after them
        const int slot = p == 0 ? end - 1 : layers + p * (end - start) - 1;
        cap.pass_of["l_out-" + std::to_string(slot)] = p;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 8192;
    cp.n_seq_max = 1;
    cp.cb_eval = on_tensor;
    cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int coda = start + passes * (end - start);      // layer inputs are indexed by layer visit
    llama_set_embeddings_layer_inp(ctx, coda, true);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> letters;
    for (const char * s : {" A", " B", " C", " D", " E"}) {
        llama_token t[4];
        if (llama_tokenize(vocab, s, 2, t, 4, false, false) != 1) {
            fprintf(stderr, "'%s' is not one token\n", s);
            return 1;
        }
        letters.push_back(t[0]);
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::string header;
    while (std::getline(std::cin, header)) {
        std::string prompt(std::stoul(header), '\0');
        if (!std::cin.read(&prompt[0], prompt.size())) return 1;
        std::vector<llama_token> tok(prompt.size() + 8);
        const int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tok.data(), tok.size(), true, true);
        if (n <= 0 || n > 8192) {
            fprintf(stderr, "bad prompt length: %d tokens\n", n);
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tok[i]);
            const llama_pos pos = i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, i == n - 1);
        }
        cap.seen.assign(passes, 0);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;

        std::vector<double> norms, rel, logits;
        for (int p = 0; p < passes; ++p) {
            if (!cap.seen[p]) {
                fprintf(stderr, "pass %d was not captured\n", p + 1);
                return 1;
            }
            norms.push_back(norm(cap.last[p]));
            if (p) rel.push_back(distance(cap.last[p], cap.last[p - 1].data()) / norms[p]);
        }
        const float * lg = llama_get_logits_ith(ctx, -1);
        for (llama_token t : letters) logits.push_back(lg[t]);
        const float * inp = llama_get_embeddings_layer_inp(ctx, coda) + (size_t) (n - 1) * cap.last[0].size();
        printf("{\"n_tokens\": %d, ", n);
        print_list("norm", norms);
        print_list("rel", rel);
        print_list("logits", logits);
        printf("\"coda_gap\": %.8g}\n", distance(cap.last[passes - 1], inp) / norms[passes - 1]);
        fflush(stdout);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
