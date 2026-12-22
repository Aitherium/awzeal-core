/* awzeal_nemochonk_cli.c — standalone batch=1 inference CLI for `nemochonk` (Mistral 5 MoE / AitherGale-95B) */
#define _POSIX_C_SOURCE 200809L

#include "cpu/awzeal_nemochonk.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int32_t argmax_f32(const float *v, int n, float *best_val) {
    int32_t best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    if (best_val) *best_val = bv;
    return best;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s -m <model.gguf> [options]\n"
            "  --selftest                  Run kernel parity self-test and exit\n"
            "  --info                      Print model metadata / LB2_BIN summary and exit\n"
            "  -p, --prompt <text>         Prompt text\n"
            "  --system <text>             Optional system prompt (chat mode)\n"
            "  --reasoning-effort <lvl>    low|high|max (default: low)\n"
            "  --no-think                  Prefill empty [THINK][/THINK] for direct answers\n"
            "  --raw                       Raw completion (no Mistral [INST] chat template)\n"
            "  --ids <id,id,...>           Evaluate explicit comma-separated token IDs\n"
            "  -n, --max-tokens <N>        Max tokens to generate (default: 128)\n"
            "  -t, --threads <N>           OpenMP threads (default: 12)\n"
            "  -c, --ctx <N>               KV context length (default: 2048)\n"
            "  --dump-logits <path>        Write FP32 prefill logits to binary file\n"
            "  --topk-logits <K>           Print top-K logits after prefill\n",
            prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *sys_prompt = NULL;
    const char *effort = "low";
    const char *ids_str = NULL;
    const char *dump_logits = NULL;
    int raw_mode = 0;
    int no_think = 0;
    int info_only = 0;
    int max_tokens = 128;
    int n_threads = 12;
    int n_ctx = 2048;
    int topk_logits = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--selftest") == 0) {
            char rep[512];
            int rc = awzeal_nc_selftest(rep, (int)sizeof(rep));
            printf("selftest: %s (%s)\n", rc == 0 ? "PASS" : "FAIL", rep);
            return rc;
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            sys_prompt = argv[++i];
        } else if (strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) {
            effort = argv[++i];
        } else if (strcmp(argv[i], "--no-think") == 0) {
            no_think = 1;
        } else if (strcmp(argv[i], "--raw") == 0) {
            raw_mode = 1;
        } else if (strcmp(argv[i], "--info") == 0) {
            info_only = 1;
        } else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) {
            ids_str = argv[++i];
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--max-tokens") == 0) && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) {
            n_ctx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits = argv[++i];
        } else if (strcmp(argv[i], "--topk-logits") == 0 && i + 1 < argc) {
            topk_logits = atoi(argv[++i]);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    char err[512] = {0};
    double t_load0 = wall_ms();
    awzeal_nc *m = awzeal_nc_load(model_path, n_ctx, n_threads, err, (int)sizeof(err));
    double t_load = wall_ms() - t_load0;
    if (!m) {
        fprintf(stderr, "error: awzeal_nc_load failed: %s\n", err);
        return 2;
    }

    fprintf(stderr,
            "[awzeal-nemochonk] loaded %s (%.3f GiB, %lld bytes) in %.1f ms\n"
            "[awzeal-nemochonk] layers: block_count=%lld - nextn_predict_layers=%lld => active=%lld "
            "(GDP=%lld MQA=%lld MoE=%lld DenseFFN=%lld) embd=%lld vocab=%lld experts=%lld/%lld threads=%lld\n"
            "[awzeal-nemochonk] LB2_BIN v3: trunk_tensors=%lld (all_tensors=%lld) hadamard_128=%lld "
            "all_experts={ptq1=%lld ptq2=%lld ptq2_a32=%lld mxfp4=%lld}\n",
            model_path,
            (double)awzeal_nc_info(m, AWZEAL_NC_INFO_FILE_BYTES) / (1024.0 * 1024.0 * 1024.0),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_FILE_BYTES),
            t_load,
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER_ALL),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER_NEXTN),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_GDP),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_MQA),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_MOE),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_DENSE_FFN),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_EMBD),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_VOCAB),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_EXPERT_USED),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_N_EXPERT),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_THREADS),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_TENSORS),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_ALL_TENSORS),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_HADAMARD),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_ALL_PTQ1),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_ALL_PTQ2),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_ALL_PTQ2_A32),
            (long long)awzeal_nc_info(m, AWZEAL_NC_INFO_LB2_ALL_MXFP4));

    if (info_only) {
        awzeal_nc_free(m);
        return 0;
    }

    int32_t ids[8192];
    int n_prompt = 0;
    if (ids_str) {
        const char *p = ids_str;
        while (*p && n_prompt < 8192) {
            char *end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            ids[n_prompt++] = (int32_t)v;
            p = end;
            while (*p == ',' || *p == ' ') p++;
        }
    } else if (prompt) {
        if (raw_mode) {
            n_prompt = awzeal_nc_tokenize(m, prompt, -1, 1, 1, ids, 8192);
        } else {
            n_prompt = awzeal_nc_format_chat(m, sys_prompt, prompt, effort, ids, 8192);
            if (no_think && n_prompt > 0 && n_prompt + 2 <= 8192) {
                int t_open  = awzeal_nc_token_id(m, "[THINK]");
                int t_close = awzeal_nc_token_id(m, "[/THINK]");
                if (t_open >= 0 && t_close >= 0) {
                    ids[n_prompt++] = (int32_t)t_open;
                    ids[n_prompt++] = (int32_t)t_close;
                }
            }
        }
    } else {
        fprintf(stderr, "error: pass -p <prompt>, --ids <...>, or --info\n");
        awzeal_nc_free(m);
        return 1;
    }

    if (n_prompt <= 0) {
        fprintf(stderr, "error: tokenization produced %d tokens\n", n_prompt);
        awzeal_nc_free(m);
        return 3;
    }

    fprintf(stderr, "[awzeal-nemochonk] prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt && i < 32; i++) fprintf(stderr, " %d", ids[i]);
    if (n_prompt > 32) fprintf(stderr, " ...");
    fprintf(stderr, "\n");

    const int n_vocab = (int)awzeal_nc_info(m, AWZEAL_NC_INFO_N_VOCAB);
    const int32_t eos_id = (int32_t)awzeal_nc_info(m, AWZEAL_NC_INFO_EOS);
    float *logits = (float *)malloc((size_t)n_vocab * sizeof(float));
    if (!logits) { fprintf(stderr, "oom logits\n"); awzeal_nc_free(m); return 4; }

    /* Prefill */
    double t_pf0 = wall_ms();
    int rc = awzeal_nc_eval(m, ids, n_prompt, logits);
    double t_pf = wall_ms() - t_pf0;
    if (rc != 0) {
        fprintf(stderr, "error: prefill eval failed (%d)\n", rc);
        free(logits);
        awzeal_nc_free(m);
        return 5;
    }

    if (dump_logits) {
        FILE *fp = fopen(dump_logits, "wb");
        if (fp) {
            fwrite(logits, sizeof(float), (size_t)n_vocab, fp);
            fclose(fp);
            fprintf(stderr, "[awzeal-nemochonk] dumped %d logits to %s\n", n_vocab, dump_logits);
        }
    }

    if (topk_logits > 0) {
        int K = topk_logits > 20 ? 20 : topk_logits;
        int32_t top_i[20];
        float top_v[20];
        for (int j = 0; j < K; j++) { top_i[j] = -1; top_v[j] = -1e30f; }
        for (int i = 0; i < n_vocab; i++) {
            float v = logits[i];
            if (v > top_v[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && v > top_v[pos - 1]) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    pos--;
                }
                top_v[pos] = v;
                top_i[pos] = i;
            }
        }
        fprintf(stderr, "[awzeal-nemochonk] top-%d prefill logits:\n", K);
        for (int j = 0; j < K; j++) {
            char piece[128];
            awzeal_nc_piece(m, top_i[j], piece, (int)sizeof(piece));
            fprintf(stderr, "  #%d id=%d logit=%.6f piece=%s\n", j + 1, top_i[j], top_v[j], piece);
        }
    }

    /* Single-stream batch=1 greedy decode */
    int n_gen = 0;
    double t_dec_total = 0.0;
    float best_v = 0.0f;
    int32_t next_id = argmax_f32(logits, n_vocab, &best_v);

    for (int step = 0; step < max_tokens; step++) {
        if (next_id == eos_id) break;
        char piece[256];
        int plen = awzeal_nc_piece(m, next_id, piece, (int)sizeof(piece));
        if (plen > 0) {
            fwrite(piece, 1, (size_t)plen, stdout);
            fflush(stdout);
        }
        n_gen++;
        if (step + 1 >= max_tokens) break;

        double td0 = wall_ms();
        rc = awzeal_nc_eval(m, &next_id, 1, logits);
        t_dec_total += wall_ms() - td0;
        if (rc != 0) {
            fprintf(stderr, "\nerror: decode eval failed at step %d (%d)\n", step, rc);
            break;
        }
        next_id = argmax_f32(logits, n_vocab, &best_v);
    }
    fputc('\n', stdout);
    fflush(stdout);

    int n_dec_evals = (n_gen > 1) ? (n_gen - 1) : 0;
    double dec_tps = (n_dec_evals > 0 && t_dec_total > 0.0) ? ((double)n_dec_evals * 1000.0 / t_dec_total) : 0.0;
    double pf_tps  = (t_pf > 0.0) ? ((double)n_prompt * 1000.0 / t_pf) : 0.0;
    fprintf(stderr,
            "[awzeal-nemochonk] batch=1 metrics: prompt_toks=%d TTFT=%.1f ms (prefill=%.2f tok/s) "
            "gen_toks=%d decode_steps=%d decode_ms=%.1f decode_tps=%.3f tok/s\n"
            "[awzeal-nemochonk] profile_ms: total=%.1f gdp=%.1f mqa=%.1f moe=%.1f dense_ffn=%.1f lm_head=%.1f\n",
            n_prompt, t_pf, pf_tps, n_gen, n_dec_evals, t_dec_total, dec_tps,
            awzeal_nc_prof(m, 0), awzeal_nc_prof(m, 1), awzeal_nc_prof(m, 2),
            awzeal_nc_prof(m, 3), awzeal_nc_prof(m, 4), awzeal_nc_prof(m, 5));

    free(logits);
    awzeal_nc_free(m);
    return 0;
}
