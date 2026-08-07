#pragma once

// Clang exposes the RDNA4 family macro as uppercase __GFX12__.  Keep the
// concrete target macros as fallbacks for toolchains that only expose a
// per-architecture define.  In particular, lowercase __gfx12__ is not a
// compiler-provided macro and must not be used for feature selection.
#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
#define AITER_CUSTOM_AR_GFX12 1
#else
#define AITER_CUSTOM_AR_GFX12 0
#endif

// Experimental RDNA4 synchronization optimization.  Keep this disabled by
// default: the production path executes the system fence from every thread in
// the CTA.  JIT builds can opt in with
// AITER_GFX1201_CUSTOM_AR_SIGNAL_LANE_FENCE=1, which injects the matching
// compiler definition for module_custom_all_reduce only.
#ifndef AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE
#define AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE 0
#endif

#if AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE != 0 && \
    AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE != 1
#error "AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE must be 0 or 1"
#endif

// Experimental TP2-only handshake.  Each rank already owns its local input
// and therefore only needs to publish to, and wait for, the other rank.  The
// generic protocol also exchanges a redundant self signal.  Keep the
// specialization opt-in until changing-input graph replay and end-to-end TP2
// validation have completed.
#ifndef AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC
#define AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC 0
#endif

#if AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC != 0 && \
    AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC != 1
#error "AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC must be 0 or 1"
#endif

// Experimental TP2 graph-decode specialization.  A kernel boundary on the
// same stream already completes the producer before start_sync executes.  On
// gfx1201, test whether the system-scope release/acquire signal is sufficient
// without the additional thread-0 system fence.  This is deliberately a
// separate, default-off switch: it is valid only together with peer-only sync
// and must pass changing-input graph-replay stress before production use.
#ifndef AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE
#define AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE 0
#endif

#if AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE != 0 && \
    AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE != 1
#error "AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE must be 0 or 1"
#endif

#if AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE && \
    !AITER_CUSTOM_AR_GFX12_TP2_PEER_ONLY_SYNC
#error "AITER_CUSTOM_AR_GFX12_TP2_SKIP_START_FENCE requires peer-only sync"
#endif

// Experimental exact-shape Qwen decode epilogue.  Two 16-byte packs per
// thread reduce the 5120-wide TP2 block from 640 to 320 threads while keeping
// the old 20-wave RMS summation tree.  This flag affects only the independent
// weight-bias-1 entry point.
#ifndef AITER_CUSTOM_AR_GFX12_WEIGHT_BIAS_1_X2_PACK
#define AITER_CUSTOM_AR_GFX12_WEIGHT_BIAS_1_X2_PACK 0
#endif

#if AITER_CUSTOM_AR_GFX12_WEIGHT_BIAS_1_X2_PACK != 0 && \
    AITER_CUSTOM_AR_GFX12_WEIGHT_BIAS_1_X2_PACK != 1
#error "AITER_CUSTOM_AR_GFX12_WEIGHT_BIAS_1_X2_PACK must be 0 or 1"
#endif
