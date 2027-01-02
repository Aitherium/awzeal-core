/* Canonical versioned C ABI header for libawzeal_qwen4_v2 (#044). */
#ifndef AWZEAL_QWEN4_V2_H
#define AWZEAL_QWEN4_V2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ABI_VERSION 2
#define Q4_UNIFIED_ABI_VERSION 1

int q4_abi_version(void);
int q4_unified_abi(void);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_QWEN4_V2_H */
