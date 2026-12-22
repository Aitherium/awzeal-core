/* test_nemochonk.c — C self-test for awzeal nemochonk kernels & GGUF metadata/LB2_BIN loader */
#include "cpu/awzeal_nemochonk.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    char rep[512] = {0};
    int rc = awzeal_nc_selftest(rep, (int)sizeof(rep));
    printf("kernel_selftest: %s (%s)\n", rc == 0 ? "PASS" : "FAIL", rep);
    if (rc != 0) return 1;

    if (argc > 1) {
        char err[512] = {0};
        awzeal_nc *m = awzeal_nc_load(argv[1], 512, 4, err, (int)sizeof(err));
        if (!m) {
            fprintf(stderr, "FAIL load(%s): %s\n", argv[1], err);
            return 2;
        }
        int64_t n_all   = awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER_ALL);
        int64_t n_nextn = awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER_NEXTN);
        int64_t n_act   = awzeal_nc_info(m, AWZEAL_NC_INFO_N_LAYER);
        int64_t n_gdp   = awzeal_nc_info(m, AWZEAL_NC_INFO_N_GDP);
        int64_t n_mqa   = awzeal_nc_info(m, AWZEAL_NC_INFO_N_MQA);
        int64_t n_moe   = awzeal_nc_info(m, AWZEAL_NC_INFO_N_MOE);
        printf("model_check: block_count=%lld nextn=%lld active=%lld gdp=%lld mqa=%lld moe=%lld\n",
               (long long)n_all, (long long)n_nextn, (long long)n_act,
               (long long)n_gdp, (long long)n_mqa, (long long)n_moe);
        if (n_act != n_all - n_nextn || n_act != 40 || n_gdp != 32 || n_mqa != 8 || n_moe != 28) {
            fprintf(stderr, "FAIL unexpected layer topology\n");
            awzeal_nc_free(m);
            return 3;
        }
        awzeal_nc_free(m);
    }
    return 0;
}
