/* test_arm64_ptq1_parity.c — Parity & Fused-Barrier Roofline CLI for libawzeal_deepseek_v4_arm64.so */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cpu/awzeal_dsv4_arm64.h"

int main(int argc, char **argv) {
    awzeal_arm64_parity_t p;
    if (awzeal_arm64_verify_parity(&p) != 0) {
        fprintf(stderr, "PARITY_FAIL isa=%s ptq1_cos=%.6f q8_cos=%.6f lb2_ok=%d\n",
                p.isa, p.ptq1_cos, p.q8_cos, p.lb2_ok);
        return 1;
    }
    printf("INFO isa=%s threads=%d\n", p.isa, p.threads);
    printf("PARITY ptq1_cos=%.6f q8_cos=%.6f lb2_ok=%d\n", p.ptq1_cos, p.q8_cos, p.lb2_ok);
    if (argc > 1 && strcmp(argv[1], "--parity-only") == 0) {
        return 0;
    }
    int stream_gib = (argc > 1) ? atoi(argv[1]) : 16;
    int pool_gib   = (argc > 2) ? atoi(argv[2]) : 16;
    int t552       = (argc > 3) ? atoi(argv[3]) : 10;
    int t35        = (argc > 4) ? atoi(argv[4]) : 40;
    awzeal_arm64_bench_t b;
    awzeal_arm64_run_bench(stream_gib, pool_gib, t552, t35, &b);
    printf("STREAM_READ buf_gib=%d bw_gbps=%.2f\n", stream_gib, b.stream_gbps);
    printf("APEX_552B_FUSED_B1 pool_gib=%d tokens=%d tok_s=%.2f ms_per_tok=%.2f eff_gbps=%.2f engram_ms=%.4f\n",
           pool_gib, t552, b.apex_552b_tok_s, b.apex_552b_ms_tok, b.apex_552b_eff_gbps, b.apex_552b_engram_ms);
    printf("ZEAL_35B_FUSED_B1 tokens=%d tok_s=%.2f ms_per_tok=%.2f eff_gbps=%.2f\n",
           t35, b.zeal_35b_tok_s, b.zeal_35b_ms_tok, b.zeal_35b_eff_gbps);
    return 0;
}
