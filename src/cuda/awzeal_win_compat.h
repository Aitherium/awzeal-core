/*
 * awzeal_win_compat.h — Minimal MSVC / Windows compatibility shims for nvcc CUDA builds.
 *
 * Included via `-include awzeal_win_compat.h` when compiling `src/cuda/awzeal_cuda_hooks.cu`
 * on Windows with MSVC cl.exe as the nvcc host compiler to produce `libawzeal_cuda.dll`.
 */
#ifndef AWZEAL_WIN_COMPAT_H
#define AWZEAL_WIN_COMPAT_H

#if defined(_WIN32) && defined(_MSC_VER)
#include <stdio.h>
#include <sys/types.h>
#include <intrin.h>

/* 64-bit stdio file positioning (POSIX fseeko / ftello / off_t for >2 GiB GGUF files) */
#ifndef fseeko
#define fseeko _fseeki64
#endif
#ifndef ftello
#define ftello _ftelli64
#endif
#ifndef AWZEAL_WIN_OFF_T_DEFINED
#define AWZEAL_WIN_OFF_T_DEFINED
/* <sys/types.h> is already included above; map subsequent off_t uses to 64-bit __int64. */
#define off_t __int64
#endif

/* GCC/Clang __atomic_{load,store}_n memory-order constants */
#ifndef __ATOMIC_RELAXED
#define __ATOMIC_RELAXED 0
#endif
#ifndef __ATOMIC_CONSUME
#define __ATOMIC_CONSUME 1
#endif
#ifndef __ATOMIC_ACQUIRE
#define __ATOMIC_ACQUIRE 2
#endif
#ifndef __ATOMIC_RELEASE
#define __ATOMIC_RELEASE 3
#endif
#ifndef __ATOMIC_ACQ_REL
#define __ATOMIC_ACQ_REL 4
#endif
#ifndef __ATOMIC_SEQ_CST
#define __ATOMIC_SEQ_CST 5
#endif

/* Compiler-barrier host atomic load/store shims (x86-64 TSO has acquire/release on loads/stores).
 * NOTE: Keep these declarations visible during nvcc's device front-end pass (__CUDA_ARCH__ defined),
 * because cudafe++ still type-checks host function bodies before separating host/device code. */
#if defined(__cplusplus)
template <typename T>
static inline T awzeal_win_atomic_load_n(const T *ptr, int /*memorder*/) {
    T v = *static_cast<const volatile T *>(ptr);
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
    return v;
}

template <typename T>
static inline T awzeal_win_atomic_load_n(const volatile T *ptr, int /*memorder*/) {
    T v = *ptr;
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
    return v;
}

template <typename T, typename V>
static inline void awzeal_win_atomic_store_n(T *ptr, V val, int /*memorder*/) {
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
    *static_cast<volatile T *>(ptr) = static_cast<T>(val);
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
}

template <typename T, typename V>
static inline void awzeal_win_atomic_store_n(volatile T *ptr, V val, int /*memorder*/) {
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
    *ptr = static_cast<T>(val);
#if !defined(__CUDA_ARCH__)
    _ReadWriteBarrier();
#endif
}

#ifndef __atomic_load_n
#define __atomic_load_n(ptr, memorder) awzeal_win_atomic_load_n((ptr), (memorder))
#endif
#ifndef __atomic_store_n
#define __atomic_store_n(ptr, val, memorder) awzeal_win_atomic_store_n((ptr), (val), (memorder))
#endif
#else /* plain C */
#ifndef __atomic_load_n
#define __atomic_load_n(ptr, memorder) \
    ((void)(memorder), _ReadWriteBarrier(), (*(ptr)))
#endif
#ifndef __atomic_store_n
#define __atomic_store_n(ptr, val, memorder) \
    do { (void)(memorder); _ReadWriteBarrier(); (*(ptr)) = (val); _ReadWriteBarrier(); } while (0)
#endif
#endif /* __cplusplus */

#endif /* _WIN32 && _MSC_VER */
#endif /* AWZEAL_WIN_COMPAT_H */
