#pragma once

// Clang exposes the RDNA4 family macro as uppercase __GFX12__. Keep the
// concrete target macros as fallbacks for toolchains that only expose a
// per-architecture define.
#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
#define AITER_CUSTOM_AR_GFX12 1
#else
#define AITER_CUSTOM_AR_GFX12 0
#endif

// Conservative production default: every thread establishes visibility of
// the registered input buffer before a peer can consume it. A narrower
// signal-lane-only fence can be tested later, after graph-replay stress.
#ifndef AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE
#define AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE 0
#endif

#if AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE != 0 && \
    AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE != 1
#error "AITER_CUSTOM_AR_GFX12_SIGNAL_LANE_FENCE must be 0 or 1"
#endif
