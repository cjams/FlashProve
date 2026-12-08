// Copyright 2026 Legilimen / FlashProve MI Extension
// SPDX-License-Identifier: Apache-2.0

// Shared Mechanistic-Interpretability (MI) sub-proof definitions for prover and verifier.
// Lives under prover/mi/plan_rounds.h so both verifier/build.sh and prover/build.sh automatically
// include it in VF_SOURCE_DIGEST without touching blocks/ or build scripts.
//
// Supports two policy modes (both optional, mutually exclusive):
//   1. Legacy single-layer mode (`mi_layer <ell>` in policy.txt, mi_g = ell / Lam, mi_lam = ell % Lam):
//        Link order: ... -> A_{mi_g - 1} -> [ MI_{mi_g} ] -> G_{mi_g} -> ... -> H
//        Commits to B (T x 64 bytes, Class B, life = 1) for 1 direction on fixed layer ell.
//   2. Multi-layer bank fanout mode (`mi_bank <P>` in policy.txt, P in {1, 2, 4, 8, 16}):
//        Link order: [ MI_BANK ] -> G_0 -> A_0 -> G_1 -> A_1 -> ... -> G_{NGr-1} -> A_{NGr-1} -> H
//        Commits at Link 0 to B ((P * T) x 64 bytes, Class B, life = 2 * NGr - 1) for up to P
//        request-time directions targeting ANY layers 0 .. L-1 across the model.
//        Runs ONE ZK PSC booleanity sumcheck over all P * T * 64 bits + P batched mean-slack claims.
//        Every layer group G_g adds P fixed linear-claim slots (0 extra bytes in G_g's proof):
//          - active slot p with layer/Lam == g binds G_g's U3[ad@zt_g] at layer%Lam to slice p of B;
//          - inactive slot or slot targeting another group emits a trivial 0 = 0 claim.
//   3. Verifiable low-rank J++ Lens projection (`mi_jspace <J>` in policy.txt, J in 1..8):
//        Composable with `mi_layer <ell>`, `mi_bank <P>`, OR standalone (no Link-0 MI_BANK sub-proof
//        when used alone). Commits public integer coordinates C = a^(ell) V_tilde^T in requestH via
//        canonical FPJS/FPJC digests, derives Fiat-Shamir gamma_s in E per slot from finalized
//        requestH digest, and appends J fixed linear-claim slots to every layer group G_g (0 extra
//        bytes and 0 foreign array terms in G_g's proof).
//   4. Model-agnostic unified linear tap (`mi_linear_tap <S>` in policy.txt, S in 1..256):
//        Composable with any of the above or standalone. Supports DENSE (stacked probes + J++ SVD +
//        custom linear projections) and SPARSE_INDICES (Goodfire-style sparse neuron taps) across
//        logical activation sites (0: a in UD|z, 1: m in UD|z, 2: o in Uq|z; 3/4: s/u reserved for
//        future short-table MLP sites). Commits canonical FPLT/FPLC digests into requestH via
//        "FPLINTAP" || u32(S) || S * 108B, derives gamma_s via "FPLTGAMMA", and appends S fixed
//        linear-claim slots to every layer group G_g (0 extra bytes and 0 foreign array terms).
//   5. Verifiable closed-loop activation steering (`mi_steer <W>` in policy.txt, W in 1..256,
//        requires `non_zk 1`):
//        Supports DENSE and SPARSE_INDICES rank-1 residual writes at post_attn ("O", write_site 0)
//        and post_ffn ("D", write_site 1), gated by CONST, COND_GT, COND_LT, COND_SPAN_MAX, or
//        PROPORTIONAL functions of strictly causal MI_LINEAR_TAP coordinates. Commits canonical
//        FPLS digests into requestH via "FPMISTEER" || u32(W) || W * 48B and subtracts the exact
//        public rank-1 evaluation W_time(zt) * U_feat(ew) from SQ in G_g's LINE("O"/"D") check.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "base.h"
#include "field/field.h"
#include "hash/hash.h"
#include "iop/hp.h"
#include "iop/req_rows.h"
#include "numbers/blocks.h"
#include "numbers/round_names.h"

namespace mi {

using blk::DIGEST_BYTES;
using blk::Digest;
using blk::Domain;
using blk::E;
using blk::Hasher;
using blk::HidingPolynomial;
using blk::IndexWeights;
using blk::P;
using blk::Plan;
using blk::PscSize;
using blk::ReqEquation;
using blk::ReqTerm;
using blk::R_BAT_SIGMA;
using blk::R_PSC_EPSILON;
using blk::R_PSC_ROUND;
using blk::R_PSC_VALUES;
using blk::R_PSC_Y;
using blk::R_ZERO;
using blk::Tag;
using blk::Weight;
using blk::digest_to_bytes;
using blk::from_u64;
using blk::hp_entries;
using blk::hp_form;
using blk::plan_bat_sigma;
using blk::plan_psc;
using blk::plan_zero;
using blk::poly_at;
using blk::u8;
using blk::u64;

static constexpr unsigned MI_LOG_COLS = 6;
static constexpr size_t MI_COLS = size_t(1) << MI_LOG_COLS;  // 64
static constexpr unsigned MI_TOK_BITS = 37;                  // reply slack bits when check_max (max 2^37 - 1)
static constexpr unsigned MI_PROMPT_BITS = 38;               // prompt / unchecked-max bits (max 2^38 - 1)
static constexpr int64_t MI_OFF = int64_t(1) << 37;          // offset 2^37 for unchecked tokens
static constexpr unsigned MI_MEAN_COL0 = 38;                 // row 0 & row 1, cols 38..60 (23 + 23 = 46 bits)
static constexpr unsigned MI_MEAN_HALF_BITS = 23;
static constexpr unsigned MI_MEAN_BITS = 2 * MI_MEAN_HALF_BITS;  // 46 bits
static constexpr int64_t MI_MAX_ABS_TAU = int64_t(1) << 35;      // |tau| <= 2^35 (~3.43e10)
static constexpr int32_t MI_MAX_ABS_V = 4095;                    // 12-bit signed direction weights [-4095, 4095]
static constexpr unsigned MI_MAX_BANK = 16;                      // max slots P in mi_bank <P>
static constexpr unsigned MI_MAX_LT = 8;                         // max log2(T) so T <= 256
static constexpr uint32_t MI_MAX_T = 256;                        // max sequence length T so mean slack <= 256 * 2^36 = 2^44 < 2^46

// MI_JSPACE (verifiable low-rank J++ Lens projection) constants and no-wrap invariants:
static constexpr unsigned MI_JSPACE_MAX_SLOTS = 8;               // max slots J in mi_jspace <J>
static constexpr uint32_t MI_JSPACE_MAX_RANK = 512;              // max projection rank r
static constexpr uint32_t MI_JSPACE_MAX_ABS_V = 32767;           // max |V_tilde_{m,j}| (16-bit signed)
static constexpr uint64_t MI_JSPACE_MAX_BMAX = (1ull << 40);     // max B_max = d * max_abs_v * 2047
static constexpr uint64_t MI_JSPACE_MAX_FPJS_BYTES =
    24ull + 4ull * (uint64_t)MI_JSPACE_MAX_RANK + 4ull * (uint64_t)MI_JSPACE_MAX_RANK * 16393ull;  // 33,574,936 B
static constexpr uint64_t MI_JSPACE_MAX_FPJC_BYTES =
    12ull + (uint64_t)MI_JSPACE_MAX_SLOTS * (52ull + 8ull * (uint64_t)MI_MAX_T * (uint64_t)MI_JSPACE_MAX_RANK);  // 8,389,036 B

// Domain-separated BLAKE2b hash indices under blk::Domain::STATEMENT (all < 2^63):
static constexpr u64 MI_JSPACE_BASIS_HASH_IDX = 0x46504a530001ull;   // "FPJS\0\1"
static constexpr u64 MI_JSPACE_COORDS_HASH_IDX = 0x46504a430001ull;  // "FPJC\0\1"
static constexpr u64 MI_JSPACE_REQ_HASH_IDX = 0x46504a520001ull;     // "FPJR\0\1"
static constexpr u64 MI_JSPACE_GAMMA_HASH_IDX = 0x46504a470001ull;   // "FPJG\0\1"

// MI_LINEAR_TAP (model-agnostic unified linear tap: dense stacked probes+J++ & sparse neuron taps):
static constexpr unsigned MI_TAP_MAX_SLOTS = 256;                    // max slots S in mi_linear_tap <S>
static constexpr uint32_t MI_TAP_MAX_ROWS = 1024;                    // max rows R per slot
static constexpr unsigned MI_TAP_MAX_LT = 12;                        // max log2(T) -> T <= 4096
static constexpr uint32_t MI_TAP_MAX_T = 4096;                       // max sequence length T
static constexpr uint32_t MI_TAP_MAX_DIM = 32768;                    // max site_dim D
static constexpr uint32_t MI_TAP_MAX_ABS_V = 32767;                  // max |V_tilde_{m,j}| (16-bit signed)
static constexpr uint32_t MI_TAP_MAX_ABS_WIRE = 32767;               // max |wire_{t,j}|
static constexpr uint64_t MI_TAP_MAX_BMAX = (1ull << 48);            // max B_max = site_dim * max_abs_v * max_abs_wire
static constexpr uint64_t MI_TAP_MAX_FPLT_BYTES =
    36ull + 5ull * (uint64_t)MI_TAP_MAX_ROWS + 4ull * (uint64_t)MI_TAP_MAX_ROWS * (uint64_t)MI_TAP_MAX_DIM;
static constexpr uint64_t MI_TAP_MAX_FPLC_BYTES =
    12ull + (uint64_t)MI_TAP_MAX_SLOTS * (76ull + 8ull * (uint64_t)MI_TAP_MAX_T * (uint64_t)MI_TAP_MAX_ROWS);

// Domain-separated BLAKE2b hash indices for MI_LINEAR_TAP under blk::Domain::STATEMENT (all < 2^63):
static constexpr u64 MI_TAP_BASIS_HASH_IDX = 0x46504c540001ull;      // "FPLT\0\1"
static constexpr u64 MI_TAP_COORDS_HASH_IDX = 0x46504c430001ull;     // "FPLC\0\1"
static constexpr u64 MI_TAP_GAMMA_HASH_IDX = 0x46504c470001ull;      // "FPLG\0\1"

// MI_STEER (verifiable closed-loop activation steering: FPLS, non_zk 1 only):
static constexpr unsigned MI_STEER_MAX_SLOTS = 256;                  // max slots W in mi_steer <W>
static constexpr uint32_t MI_STEER_MAX_DIM = 32768;                  // max model dimension d
static constexpr uint32_t MI_STEER_MAX_SPARSE = 1024;                // max nnz for SPARSE_INDICES
static constexpr uint32_t MI_STEER_MAX_ABS_W = 65536;                // max |w_t| and |alpha|
static constexpr uint32_t MI_STEER_MAX_ABS_U = 32767;                // max |u_j| (16-bit signed)
static constexpr uint64_t MI_STEER_MAX_DELTA = (1ull << 28);         // max |w_t * u_j| = 268435456
static constexpr uint32_t MI_STEER_MAX_SHIFT = 48;                   // max right-shift for PROPORTIONAL
static constexpr uint32_t MI_STEER_FLAG_REPLY_SPAN = 1u;             // bit 0: active on [req_r, req_e)
static constexpr size_t MI_STEER_HEADER_BYTES = 76;                  // fixed FPLS little-endian header size
static constexpr uint64_t MI_STEER_MAX_FPLS_BYTES =
    (uint64_t)MI_STEER_HEADER_BYTES + 2ull * (uint64_t)MI_STEER_MAX_DIM;
static constexpr u64 MI_STEER_HASH_SPEC = 0x5354455200000001ull;     // "STER\0\0\0\1" (< 2^63)

enum MISteerWriteSite : uint32_t {
  MI_STEER_SITE_POST_ATTN = 0,  // post_attn ("O"): x_mid = x_in + rq(Wo * o, ko) + Delta_O
  MI_STEER_SITE_POST_FFN = 1,   // post_ffn  ("D"): x_out = x_mid + rq(Wd * (s*u), kd) + Delta_D
};
static constexpr uint32_t MI_STEER_SITE_COUNT = 2;

enum MISteerRepr : uint32_t {
  MI_STEER_REPR_DENSE = 0,
  MI_STEER_REPR_SPARSE_INDICES = 1,
};

enum MISteerGateMode : uint32_t {
  MI_STEER_GATE_CONST = 0,
  MI_STEER_GATE_COND_GT = 1,
  MI_STEER_GATE_COND_LT = 2,
  MI_STEER_GATE_COND_SPAN_MAX = 3,
  MI_STEER_GATE_PROPORTIONAL = 4,
};
static constexpr uint32_t MI_STEER_GATE_COUNT = 5;

enum MITapSite : uint32_t {
  MI_SITE_RESID_ATTN_IN = 0,  // a in UD|z (ad@zt), dim = d, max_abs_wire = 2047
  MI_SITE_RESID_MLP_IN = 1,   // m in UD|z (ad@zt), dim = d, max_abs_wire = 2047
  MI_SITE_ATTN_OUT = 2,       // o in Uq|z (qa@zt), dim = d, max_abs_wire = 2047
  MI_SITE_MLP_GATE_SILU = 3,  // s in UF (long table only), dim = f, max_abs_wire = 4095
  MI_SITE_MLP_UP = 4,         // u in UF (long table only), dim = f, max_abs_wire = 4095
};
static constexpr uint32_t MI_SITE_COUNT = 5;

enum MITapRepr : uint32_t {
  MI_TAP_REPR_DENSE = 0,
  MI_TAP_REPR_SPARSE_INDICES = 1,
};

enum MITapRowKind : uint8_t {
  MI_TAP_ROW_PROBE = 0,
  MI_TAP_ROW_JPP_SVD = 1,
  MI_TAP_ROW_NEURON = 2,
  MI_TAP_ROW_CUSTOM = 3,
};

struct MITapSiteInfo {
  uint32_t site_id = 0;
  const char *name = "";
  uint32_t site_dim = 0;
  uint32_t default_max_abs_wire = 0;
  bool wired_in_g = false;
};

// Resolves a logical site_id against model dimensions (d, f, dq = H*dh) and short-table availability.
// Sites 0 (a), 1 (m) live in UD|z (ad@zt, dim=d); site 2 (o) lives in Uq|z (qa@zt, dim=dq) when has_qa_short is true.
// When model_dq == 0, defaults to model_d for callers with d == dq.
// Sites 3 (s) and 4 (u) live in UF (long-point only, not at short point zt_g), so wired_in_g == false.
inline bool mi_resolve_site(uint32_t site_id, uint32_t model_d, uint32_t model_f, bool has_qa_short,
                            MITapSiteInfo &out, std::string &err, uint32_t model_dq = 0) {
  out = MITapSiteInfo{};
  switch (site_id) {
    case MI_SITE_RESID_ATTN_IN:
      out = {MI_SITE_RESID_ATTN_IN, "a", model_d, 2047u, true};
      return true;
    case MI_SITE_RESID_MLP_IN:
      out = {MI_SITE_RESID_MLP_IN, "m", model_d, 2047u, true};
      return true;
    case MI_SITE_ATTN_OUT: {
      const uint32_t dq = (model_dq != 0) ? model_dq : model_d;
      out = {MI_SITE_ATTN_OUT, "o", dq, 2047u, has_qa_short};
      return true;
    }
    case MI_SITE_MLP_GATE_SILU:
      out = {MI_SITE_MLP_GATE_SILU, "s", model_f, 4095u, false};
      return true;
    case MI_SITE_MLP_UP:
      out = {MI_SITE_MLP_UP, "u", model_f, 4095u, false};
      return true;
    default:
      err = "MI_LINEAR_TAP: unknown site_id (" + std::to_string(site_id) + ", valid range 0..4)";
      return false;
  }
}

inline bool mi_resolve_site(uint32_t site_id, uint32_t model_d, uint32_t model_f, MITapSiteInfo &out,
                            std::string &err, uint32_t model_dq = 0) {
  return mi_resolve_site(site_id, model_d, model_f, true, out, err, model_dq);
}

// Compile-time invariants backing the integer no-overflow / no-wrap proof:
//   - |s_t| <= 2^35 (checked at runtime via d * MI_MAX_ABS_V * 2047 <= 2^35)
//   - |tau| <= MI_MAX_ABS_TAU <= 2^35
//   - reply slack C_t - s_t in [0, 2^36] < 2^37 = 2^MI_TOK_BITS
//   - prompt slack MI_OFF - s_t in [2^37 - 2^35, 2^37 + 2^35] = [3*2^35, 5*2^35] < 2^38 = 2^MI_PROMPT_BITS
//   - mean slack (e - r)*tau_mean - sum s_t in [0, T * 2^36] <= 256 * 2^36 = 2^44 < 2^46 = 2^MI_MEAN_BITS << P
static_assert((1ull << MI_MAX_LT) == MI_MAX_T, "MI_MAX_T must equal 2^MI_MAX_LT");
static_assert(MI_MAX_ABS_TAU <= (int64_t(1) << 35), "MI_MAX_ABS_TAU must be <= 2^35");
static_assert(MI_OFF == (int64_t(1) << 37), "MI_OFF must be 2^37");
static_assert(MI_TOK_BITS == 37 && MI_PROMPT_BITS == 38 && MI_MEAN_BITS == 46, "MI bit widths mismatch");
static_assert((uint64_t(MI_MAX_T) * ((1ull << 35) + (uint64_t)MI_MAX_ABS_TAU)) < (1ull << MI_MEAN_BITS),
              "MI mean slack worst case must fit in MI_MEAN_BITS");
static_assert((1ull << MI_MEAN_BITS) < P, "2^MI_MEAN_BITS must be strictly less than field modulus P");
static_assert(MI_JSPACE_MAX_BMAX <= (UINT64_MAX / 2ull), "2 * MI_JSPACE_MAX_BMAX must not overflow uint64_t");
static_assert(2ull * MI_JSPACE_MAX_BMAX < P, "2 * MI_JSPACE_MAX_BMAX must be strictly less than blk::P");
static_assert((1ull << MI_TAP_MAX_LT) == MI_TAP_MAX_T, "MI_TAP_MAX_T must equal 2^MI_TAP_MAX_LT");
static_assert(MI_TAP_MAX_BMAX <= (UINT64_MAX / 2ull), "2 * MI_TAP_MAX_BMAX must not overflow uint64_t");
static_assert(2ull * MI_TAP_MAX_BMAX < P, "2 * MI_TAP_MAX_BMAX must be strictly less than blk::P");
static_assert(MI_STEER_HASH_SPEC < (1ull << 63), "MI_STEER_HASH_SPEC must be < 2^63");
static_assert((uint64_t)MI_STEER_MAX_SLOTS * MI_STEER_MAX_DELTA <= (1ull << 36),
              "MI_STEER total worst-case delta must fit in 2^36");
static_assert(2ull * (uint64_t)MI_STEER_MAX_SLOTS * MI_STEER_MAX_DELTA < P,
              "2 * MI_STEER total worst-case delta must be strictly less than blk::P");

// Overflow-safe runtime no-wrap guard for MI_LINEAR_TAP.
inline bool mi_tap_check_no_overflow(uint32_t site_dim, uint32_t T, uint32_t rows, uint32_t max_abs_v,
                                     uint32_t max_abs_wire, std::string &err) {
  if (site_dim < 1 || site_dim > MI_TAP_MAX_DIM) {
    err = "MI_LINEAR_TAP overflow guard: site_dim = " + std::to_string(site_dim) + " out of supported range [1, " +
          std::to_string(MI_TAP_MAX_DIM) + "]";
    return false;
  }
  if (T < 2 || T > MI_TAP_MAX_T) {
    err = "MI_LINEAR_TAP overflow guard: sequence length T = " + std::to_string(T) + " out of supported range [2, " +
          std::to_string(MI_TAP_MAX_T) + "]";
    return false;
  }
  if (rows < 1 || rows > MI_TAP_MAX_ROWS) {
    err = "MI_LINEAR_TAP overflow guard: rows = " + std::to_string(rows) + " out of supported range [1, " +
          std::to_string(MI_TAP_MAX_ROWS) + "]";
    return false;
  }
  if (max_abs_v < 1 || max_abs_v > MI_TAP_MAX_ABS_V) {
    err = "MI_LINEAR_TAP overflow guard: max_abs_v = " + std::to_string(max_abs_v) + " out of supported range [1, " +
          std::to_string(MI_TAP_MAX_ABS_V) + "]";
    return false;
  }
  if (max_abs_wire < 1 || max_abs_wire > MI_TAP_MAX_ABS_WIRE) {
    err = "MI_LINEAR_TAP overflow guard: max_abs_wire = " + std::to_string(max_abs_wire) +
          " out of supported range [1, " + std::to_string(MI_TAP_MAX_ABS_WIRE) + "]";
    return false;
  }
  const unsigned __int128 bmax =
      (unsigned __int128)site_dim * (unsigned __int128)max_abs_v * (unsigned __int128)max_abs_wire;
  if (bmax > (unsigned __int128)MI_TAP_MAX_BMAX) {
    err = "MI_LINEAR_TAP overflow guard: B_max = site_dim * max_abs_v * max_abs_wire exceeds MI_TAP_MAX_BMAX (" +
          std::to_string(MI_TAP_MAX_BMAX) + ")";
    return false;
  }
  return true;
}

inline uint64_t mi_tap_bmax(uint32_t site_dim, uint32_t max_abs_v, uint32_t max_abs_wire) {
  return (uint64_t)site_dim * (uint64_t)max_abs_v * (uint64_t)max_abs_wire;
}

inline bool mi_is_valid_tap_slots(unsigned s) {
  return s >= 1 && s <= MI_TAP_MAX_SLOTS;
}

inline bool mi_is_valid_steer_slots(unsigned w) {
  return w >= 1 && w <= MI_STEER_MAX_SLOTS;
}

// Explicit runtime no-overflow guard for MI_JSPACE.
inline bool mi_jspace_check_no_overflow(uint32_t d, uint32_t T, uint32_t rank, uint32_t max_abs_v, std::string &err) {
  if (d == 0) {
    err = "MI_JSPACE overflow guard: model dimension d must be > 0";
    return false;
  }
  if (T < 2 || T > MI_MAX_T) {
    err = "MI_JSPACE overflow guard: sequence length T = " + std::to_string(T) + " out of supported range [2, " +
          std::to_string(MI_MAX_T) + "]";
    return false;
  }
  if (rank < 1 || rank > MI_JSPACE_MAX_RANK) {
    err = "MI_JSPACE overflow guard: rank = " + std::to_string(rank) + " out of supported range [1, " +
          std::to_string(MI_JSPACE_MAX_RANK) + "]";
    return false;
  }
  if (max_abs_v < 1 || max_abs_v > MI_JSPACE_MAX_ABS_V) {
    err = "MI_JSPACE overflow guard: max_abs_v = " + std::to_string(max_abs_v) + " out of supported range [1, " +
          std::to_string(MI_JSPACE_MAX_ABS_V) + "]";
    return false;
  }
  const uint64_t B_max = (uint64_t)d * (uint64_t)max_abs_v * 2047ull;
  if (B_max > MI_JSPACE_MAX_BMAX) {
    err = "MI_JSPACE overflow guard: B_max = d * max_abs_v * 2047 = " + std::to_string(B_max) +
          " exceeds MI_JSPACE_MAX_BMAX (" + std::to_string(MI_JSPACE_MAX_BMAX) + ")";
    return false;
  }
  return true;
}

inline bool mi_is_valid_jspace_slots(unsigned j) {
  return j >= 1 && j <= MI_JSPACE_MAX_SLOTS;
}

// Explicit runtime no-overflow guard for MI / MI_BANK.
// Called by both prover (inputs.cuh) and verifier (cp_verify.cpp) before proving/verifying.
inline bool mi_check_no_overflow(uint32_t d, uint32_t T, std::string &err) {
  if (d == 0) {
    err = "MI overflow guard: model dimension d must be > 0";
    return false;
  }
  const uint64_t max_abs_s = (uint64_t)d * (uint64_t)MI_MAX_ABS_V * 2047ull;
  if (max_abs_s > (1ull << 35)) {
    err = "MI overflow guard: worst-case |s_t| = d * " + std::to_string(MI_MAX_ABS_V) + " * 2047 = " +
          std::to_string(max_abs_s) + " exceeds 2^35 (" + std::to_string(1ull << 35) + ")";
    return false;
  }
  if (MI_MAX_ABS_TAU > (int64_t(1) << 35)) {
    err = "MI overflow guard: MI_MAX_ABS_TAU exceeds 2^35";
    return false;
  }
  if (T < 2 || T > MI_MAX_T) {
    err = "MI overflow guard: sequence length T = " + std::to_string(T) + " out of supported range [2, " +
          std::to_string(MI_MAX_T) + "]";
    return false;
  }
  return true;
}

inline bool mi_is_valid_bank_size(unsigned p) {
  return p >= 1 && p <= MI_MAX_BANK && (p & (p - 1)) == 0;
}

inline unsigned mi_log2_pow2(unsigned p) {
  unsigned r = 0;
  while ((1u << r) < p) r++;
  return r;
}

inline unsigned mi_nv(unsigned lt, unsigned log_slots = 0) { return log_slots + lt + MI_LOG_COLS; }

inline PscSize mi_psc_size(unsigned lt, unsigned log_slots = 0) {
  PscSize x;
  x.degree.assign(mi_nv(lt, log_slots), 3);  // degree <= 2 in each variable (eq is in Weight::equality)
  x.with_Y = true;
  x.degree_Y = 2;
  x.values = 1;
  return x;
}

// Total mask entries consumed by MI's PSC: 1 (hiding sum) + 2*nv (rounds) + 2 (Y round) + 1 (end value).
inline size_t mi_mask_count(unsigned lt, unsigned log_slots = 0) {
  return 2 * size_t(mi_nv(lt, log_slots)) + 4;
}

inline void plan_mi(Plan &p, unsigned lt, unsigned moment, unsigned bank_size = 1) {
  if (moment != 0) return;
  const unsigned log_slots = mi_log2_pow2(bank_size);
  const std::string where = "MI";
  plan_zero(p, where + ", booleanity point", mi_nv(lt, log_slots));
  plan_psc(p, where + ", booleanity", mi_psc_size(lt, log_slots));
  plan_bat_sigma(p, where + ", claims", 2 + bank_size);
}

// ---- Direction representation, file I/O, and Fiat-Shamir request binding ----

struct MIDirection {
  uint32_t layer = 0;
  uint32_t d = 0;
  std::vector<int32_t> v;
  Digest digest{};  // BLAKE2b(Domain::STATEMENT, "MI\0\1", raw v bytes)
};

struct MISlot {
  bool active = false;
  bool check_max = false;
  bool check_mean = false;
  int64_t tau_max = 0;
  int64_t tau_mean = 0;
  MIDirection dir;
};

struct MIJSpaceBasis {
  uint32_t layer = 0;
  uint32_t d = 0;
  uint32_t rank = 0;
  uint32_t max_abs_v = 0;
  std::vector<float> scales;     // length rank
  std::vector<int32_t> V_tilde;  // length rank * d, row-major m*d + j
  Digest digest{};               // Hasher(Domain::STATEMENT, MI_JSPACE_BASIS_HASH_IDX) over exact canonical FPJS bytes
};

struct MIJSpaceCoordsSlot {
  bool active = false;
  uint32_t layer = 0;
  uint32_t rank = 0;
  uint32_t T = 0;
  uint32_t max_abs_v = 0;
  Digest basis_digest{};
  std::vector<int64_t> C;  // length T * rank when active (row-major t*rank + m)
  Digest C_digest{};       // Hasher(Domain::STATEMENT, MI_JSPACE_COORDS_HASH_IDX) over exact 8*T*rank LE bytes (0 if inactive)
};

struct MIJSpaceSlot {
  bool active = false;
  uint32_t T = 0;
  MIJSpaceBasis basis;
  std::vector<int64_t> C;  // length T * rank when active (row-major t*rank + m)
  Digest C_digest{};       // Hasher(Domain::STATEMENT, MI_JSPACE_COORDS_HASH_IDX) over exact 8*T*rank LE bytes (0 if inactive)
};

struct MITapBasis {
  uint32_t layer = 0;
  uint32_t site_id = 0;        // MITapSite (0..4)
  uint32_t repr_kind = 0;      // MITapRepr (0 = DENSE, 1 = SPARSE_INDICES)
  uint32_t site_dim = 0;       // D (1..32768)
  uint32_t rows = 0;           // R (1..1024)
  uint32_t max_abs_v = 0;      // 1..32767 (== 1 for SPARSE_INDICES)
  uint32_t max_abs_wire = 0;   // 1..32767
  std::vector<uint8_t> row_kinds;   // length R, each in 0..3 (MITapRowKind)
  std::vector<float> row_scales;    // length R
  std::vector<int32_t> V_tilde;     // length R * site_dim when DENSE, empty when SPARSE_INDICES
  std::vector<uint32_t> indices;    // length R strictly increasing (< site_dim) when SPARSE_INDICES, empty when DENSE
  Digest digest{};                  // Hasher(Domain::STATEMENT, MI_TAP_BASIS_HASH_IDX) over exact canonical FPLT bytes
};

struct MITapCoordsSlot {
  bool active = false;
  uint32_t layer = 0;
  uint32_t site_id = 0;
  uint32_t repr_kind = 0;
  uint32_t site_dim = 0;
  uint32_t rows = 0;
  uint32_t T = 0;
  uint32_t t_start = 0;
  uint32_t t_end = 0;
  uint32_t max_abs_v = 0;
  uint32_t max_abs_wire = 0;
  Digest basis_digest{};
  std::vector<int64_t> C;  // length T * rows when active (row-major t*rows + m)
  Digest C_digest{};       // Hasher(Domain::STATEMENT, MI_TAP_COORDS_HASH_IDX) over exact 8*T*rows LE bytes (0 if inactive)
};

struct MITapSlot {
  bool active = false;
  uint32_t T = 0;
  uint32_t t_start = 0;
  uint32_t t_end = 0;
  MITapBasis basis;
  std::vector<int64_t> C;  // length T * rows when active (row-major t*rows + m)
  Digest C_digest{};       // Hasher(Domain::STATEMENT, MI_TAP_COORDS_HASH_IDX) over exact 8*T*rows LE bytes (0 if inactive)
};

struct MISteerSpec {
  uint32_t layer = 0;
  uint32_t write_site_id = 0;     // MISteerWriteSite (0 = post_attn/"O", 1 = post_ffn/"D")
  uint32_t dim = 0;               // model d (1..32768)
  uint32_t repr_kind = 0;         // MISteerRepr (0 = DENSE, 1 = SPARSE_INDICES)
  uint32_t nnz = 0;               // == dim for DENSE; 1..1024 (and <= dim) for SPARSE_INDICES
  uint32_t gate_mode = 0;         // MISteerGateMode (0..4)
  uint32_t flags = 0;             // bit 0 = MI_STEER_FLAG_REPLY_SPAN, bits 1..31 must be 0
  uint32_t src_tap_slot = 0;      // must be 0 if gate_mode == CONST
  uint32_t src_row_idx = 0;       // must be 0 if gate_mode == CONST
  uint32_t t_start = 0;           // must be 0 if flags & REPLY_SPAN
  uint32_t t_end = 0;             // must be 0 if flags & REPLY_SPAN; else t_start <= t_end <= T
  int32_t alpha = 0;              // |alpha| <= max_abs_w
  uint32_t shift = 0;             // 0 unless PROPORTIONAL; if PROPORTIONAL, 0..48
  uint32_t max_abs_w = 0;         // 1..65536
  uint32_t max_abs_u = 0;         // 1..32767, max_abs_w * max_abs_u <= 2^28
  int64_t threshold = 0;          // 0 unless COND_GT / COND_LT / COND_SPAN_MAX
  std::vector<int16_t> u;         // length dim when DENSE, empty when SPARSE_INDICES
  std::vector<uint32_t> indices;  // length nnz strictly increasing (< dim) when SPARSE_INDICES
  std::vector<int16_t> values;    // length nnz when SPARSE_INDICES
  Digest digest{};                // Hasher(Domain::STATEMENT, MI_STEER_HASH_SPEC) over canonical FPLS bytes
};

struct MISteerSlot {
  bool active = false;
  MISteerSpec spec;
};

struct MIRequestConfig {
  bool enabled = false;    // true when policy.txt sets mi_layer or mi_bank
  bool bank_mode = false;  // true when policy.txt sets mi_bank <P>
  int mi_layer = -1;       // from policy.txt in legacy mi_layer mode (-1 otherwise)
  unsigned bank_size = 1;  // 1 for mi_layer, P for mi_bank <P>
  unsigned log_slots = 0;  // log2(bank_size)
  bool force_prove = false;  // test-only: bypass prover early refusal to test verifier soundness
  std::vector<MISlot> slots;
  unsigned jspace_slots_policy = 0;        // 0..MI_JSPACE_MAX_SLOTS from policy.txt mi_jspace <J>
  std::vector<MIJSpaceSlot> jspace_slots;  // length jspace_slots_policy
  unsigned tap_slots_policy = 0;           // 0..MI_TAP_MAX_SLOTS from policy.txt mi_linear_tap <S>
  std::vector<MITapSlot> tap_slots;        // length tap_slots_policy
  unsigned steer_slots_policy = 0;         // 0..MI_STEER_MAX_SLOTS from policy.txt mi_steer <W>
  std::vector<MISteerSlot> steer_slots;    // length steer_slots_policy
};

inline Digest mi_compute_direction_digest(const std::vector<int32_t> &v) {
  Hasher h(Tag(Domain::STATEMENT), 0x4d490001ull);
  std::vector<u8> buf(4 * v.size());
  for (size_t i = 0; i < v.size(); i++) {
    const uint32_t w = (uint32_t)v[i];
    buf[4 * i + 0] = (u8)(w & 0xffu);
    buf[4 * i + 1] = (u8)((w >> 8) & 0xffu);
    buf[4 * i + 2] = (u8)((w >> 16) & 0xffu);
    buf[4 * i + 3] = (u8)((w >> 24) & 0xffu);
  }
  h.push(buf.data(), buf.size());
  return h.finish();
}

inline std::string mi_digest_hex(const Digest &d) {
  u8 b[DIGEST_BYTES];
  digest_to_bytes(d, b);
  static const char *hex = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < DIGEST_BYTES; i++) {
    out[2 * i] = hex[b[i] >> 4];
    out[2 * i + 1] = hex[b[i] & 15];
  }
  return out;
}

// Reads either:
//  (1) FPMI container: "FPMI" (4B) | u32 ver==1 | u32 layer | u32 d | i32 v[d]
//  (2) Raw int32[expected_d] vector (allowed only when expected_layer >= 0)
// When expected_layer < 0 (mi_bank mode), FPMI container is required and layer must be < num_layers.
inline bool mi_direction_read(const std::string &path, int expected_layer, uint32_t num_layers, uint32_t expected_d,
                              MIDirection &out, std::string &err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    err = "cannot open MI direction file: " + path;
    return false;
  }
  const std::streamoff sz = f.tellg();
  if (sz <= 0) {
    err = "empty MI direction file: " + path;
    return false;
  }
  f.seekg(0, std::ios::beg);
  std::vector<u8> raw((size_t)sz);
  if (!f.read(reinterpret_cast<char *>(raw.data()), sz)) {
    err = "failed reading MI direction file: " + path;
    return false;
  }
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) | ((uint32_t)raw[off + 3] << 24);
  };
  size_t vec_off = 0;
  if (raw.size() >= 16 && raw[0] == 'F' && raw[1] == 'P' && raw[2] == 'M' && raw[3] == 'I') {
    const uint32_t ver = rd32(4), layer = rd32(8), d = rd32(12);
    if (ver != 1) {
      err = "unsupported FPMI direction version";
      return false;
    }
    if (expected_layer >= 0 && layer != (uint32_t)expected_layer) {
      err = "direction layer (" + std::to_string(layer) + ") != policy mi_layer (" + std::to_string(expected_layer) + ")";
      return false;
    }
    if (layer >= num_layers) {
      err = "direction layer (" + std::to_string(layer) + ") >= model layers (" + std::to_string(num_layers) + ")";
      return false;
    }
    if (d != expected_d) {
      err = "direction dimension (" + std::to_string(d) + ") != model d (" + std::to_string(expected_d) + ")";
      return false;
    }
    if (raw.size() != 16 + 4 * (size_t)d) {
      err = "truncated FPMI direction file";
      return false;
    }
    out.layer = layer;
    out.d = d;
    vec_off = 16;
  } else if (expected_layer >= 0 && raw.size() == 4 * (size_t)expected_d) {
    out.layer = (uint32_t)expected_layer;
    out.d = expected_d;
    vec_off = 0;
  } else {
    err = expected_layer < 0
              ? "mi_bank requires FPMI container file (16 + 4*d bytes with layer header): " + path
              : "direction file size mismatch (expected " + std::to_string(4 * (size_t)expected_d) + " or " +
                    std::to_string(16 + 4 * (size_t)expected_d) + " bytes)";
    return false;
  }
  out.v.resize(expected_d);
  for (uint32_t j = 0; j < expected_d; j++) {
    const int32_t x = (int32_t)rd32(vec_off + 4 * (size_t)j);
    if (x < -MI_MAX_ABS_V || x > MI_MAX_ABS_V) {
      err = "direction entry out of 12-bit signed range [-4095, 4095]";
      return false;
    }
    out.v[j] = x;
  }
  out.digest = mi_compute_direction_digest(out.v);
  return true;
}

// Parses "<path>:<tau_max|off>:<tau_mean|off>" (splits on last two colons).
inline bool mi_parse_direction_spec(const std::string &spec, std::string &path_out, bool &check_max, int64_t &tau_max,
                                    bool &check_mean, int64_t &tau_mean, std::string &err) {
  const size_t c2 = spec.rfind(':');
  if (c2 == std::string::npos || c2 == 0) {
    err = "expected <file.bin>:<tau_max|off>:<tau_mean|off>";
    return false;
  }
  const size_t c1 = spec.rfind(':', c2 - 1);
  if (c1 == std::string::npos || c1 == 0) {
    err = "expected <file.bin>:<tau_max|off>:<tau_mean|off>";
    return false;
  }
  path_out = spec.substr(0, c1);
  const std::string s_max = spec.substr(c1 + 1, c2 - c1 - 1);
  const std::string s_mean = spec.substr(c2 + 1);
  auto parse_tau = [&](const std::string &s, bool &on, int64_t &val, const char *name) -> bool {
    if (s == "off" || s == "-" || s == "none") {
      on = false;
      val = 0;
      return true;
    }
    if (s.empty()) {
      err = std::string("empty ") + name;
      return false;
    }
    char *end = nullptr;
    errno = 0;
    const long long x = strtoll(s.c_str(), &end, 10);
    if (errno || !end || *end != '\0' || x < -MI_MAX_ABS_TAU || x > MI_MAX_ABS_TAU) {
      err = std::string("invalid ") + name + ": " + s;
      return false;
    }
    on = true;
    val = (int64_t)x;
    return true;
  };
  if (!parse_tau(s_max, check_max, tau_max, "tau_max")) return false;
  if (!parse_tau(s_mean, check_mean, tau_mean, "tau_mean")) return false;
  if (!check_max && !check_mean) {
    err = "at least one of tau_max or tau_mean must be enabled in " + spec;
    return false;
  }
  return true;
}

// ---- MI_JSPACE digests, FPJS/FPJC binary I/O, and Fiat-Shamir gamma derivation ----

inline Digest mi_compute_jspace_basis_digest(const u8 *raw, size_t len) {
  Hasher h(Tag(Domain::STATEMENT), MI_JSPACE_BASIS_HASH_IDX);
  if (len > 0) h.push(raw, len);
  return h.finish();
}

inline std::vector<u8> mi_jspace_basis_serialize(const MIJSpaceBasis &b) {
  BLK_REQUIRE(b.d > 0 && b.rank >= 1 && b.rank <= MI_JSPACE_MAX_RANK, "MI_JSPACE: invalid basis shape");
  BLK_REQUIRE(b.max_abs_v >= 1 && b.max_abs_v <= MI_JSPACE_MAX_ABS_V, "MI_JSPACE: invalid max_abs_v");
  BLK_REQUIRE(b.scales.size() == (size_t)b.rank, "MI_JSPACE: scales length mismatch");
  BLK_REQUIRE(b.V_tilde.size() == (size_t)b.rank * (size_t)b.d, "MI_JSPACE: V_tilde length mismatch");
  const size_t total = 24 + 4 * (size_t)b.rank + 4 * (size_t)b.rank * (size_t)b.d;
  std::vector<u8> out(total, 0);
  auto put32 = [&](size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  out[0] = 'F';
  out[1] = 'P';
  out[2] = 'J';
  out[3] = 'S';
  put32(4, 1u);
  put32(8, b.layer);
  put32(12, b.d);
  put32(16, b.rank);
  put32(20, b.max_abs_v);
  size_t pos = 24;
  for (uint32_t m = 0; m < b.rank; m++) {
    uint32_t bits = 0;
    std::memcpy(&bits, &b.scales[m], 4);
    put32(pos, bits);
    pos += 4;
  }
  for (size_t k = 0; k < b.V_tilde.size(); k++) {
    const int64_t v = (int64_t)b.V_tilde[k];
    BLK_REQUIRE(v >= -(int64_t)b.max_abs_v && v <= (int64_t)b.max_abs_v, "MI_JSPACE: V_tilde entry exceeds max_abs_v");
    put32(pos, (uint32_t)b.V_tilde[k]);
    pos += 4;
  }
  return out;
}

inline Digest mi_compute_jspace_basis_digest(const MIJSpaceBasis &b) {
  const std::vector<u8> raw = mi_jspace_basis_serialize(b);
  return mi_compute_jspace_basis_digest(raw.data(), raw.size());
}

inline Digest mi_compute_jspace_coords_digest(const std::vector<int64_t> &C) {
  if (C.empty()) return Digest{};
  Hasher h(Tag(Domain::STATEMENT), MI_JSPACE_COORDS_HASH_IDX);
  for (int64_t c : C) h.push_u64((u64)c);
  return h.finish();
}

inline Digest mi_compute_request_digest(const u8 *request_bytes, size_t len) {
  Hasher h(Tag(Domain::STATEMENT), MI_JSPACE_REQ_HASH_IDX);
  if (len > 0) h.push(request_bytes, len);
  return h.finish();
}

inline Digest mi_compute_request_digest(const std::string &requestH) {
  return mi_compute_request_digest(reinterpret_cast<const u8 *>(requestH.data()), requestH.size());
}

inline Digest mi_compute_request_digest(const std::vector<u8> &request_bytes) {
  return mi_compute_request_digest(request_bytes.data(), request_bytes.size());
}

// Parses Binary Format 1 (FPJS / .jbasis):
//   "FPJS" (4B) | u32 ver==1 | u32 layer (< num_layers) | u32 d (== expected_d) |
//   u32 rank (1..512) | u32 max_abs_v (1..32767) | float32 scales[rank] | i32 V_tilde[rank * d]
inline bool mi_jspace_basis_parse(const u8 *raw, size_t len, uint32_t num_layers, uint32_t expected_d,
                                  MIJSpaceBasis &out, std::string &err) {
  if (len < 24) {
    err = "truncated FPJS basis header";
    return false;
  }
  if (raw[0] != 'F' || raw[1] != 'P' || raw[2] != 'J' || raw[3] != 'S') {
    err = "invalid FPJS magic (expected 'FPJS')";
    return false;
  }
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) |
           ((uint32_t)raw[off + 3] << 24);
  };
  const uint32_t ver = rd32(4);
  const uint32_t layer = rd32(8);
  const uint32_t d = rd32(12);
  const uint32_t rank = rd32(16);
  const uint32_t max_abs_v = rd32(20);
  if (ver != 1) {
    err = "unsupported FPJS version: " + std::to_string(ver);
    return false;
  }
  if (layer >= num_layers) {
    err = "FPJS layer (" + std::to_string(layer) + ") >= model layers (" + std::to_string(num_layers) + ")";
    return false;
  }
  if (d != expected_d) {
    err = "FPJS dimension (" + std::to_string(d) + ") != model d (" + std::to_string(expected_d) + ")";
    return false;
  }
  if (!mi_jspace_check_no_overflow(d, 2u, rank, max_abs_v, err)) return false;
  const uint64_t expected_bytes = 24ull + 4ull * (uint64_t)rank + 4ull * (uint64_t)rank * (uint64_t)d;
  if ((uint64_t)len != expected_bytes) {
    err = "FPJS file size mismatch: got " + std::to_string(len) + ", expected " + std::to_string(expected_bytes);
    return false;
  }
  out.layer = layer;
  out.d = d;
  out.rank = rank;
  out.max_abs_v = max_abs_v;
  out.scales.resize(rank);
  size_t pos = 24;
  for (uint32_t m = 0; m < rank; m++) {
    const uint32_t bits = rd32(pos);
    std::memcpy(&out.scales[m], &bits, 4);
    pos += 4;
  }
  const size_t n_v = (size_t)rank * (size_t)d;
  out.V_tilde.resize(n_v);
  for (size_t k = 0; k < n_v; k++) {
    const int32_t x = (int32_t)rd32(pos);
    const int64_t x64 = (int64_t)x;
    if (x64 < -(int64_t)max_abs_v || x64 > (int64_t)max_abs_v) {
      err = "FPJS V_tilde entry (" + std::to_string(x64) + ") exceeds max_abs_v (" + std::to_string(max_abs_v) + ")";
      return false;
    }
    out.V_tilde[k] = x;
    pos += 4;
  }
  out.digest = mi_compute_jspace_basis_digest(raw, len);
  return true;
}

inline bool mi_jspace_basis_read(const std::string &path, uint32_t num_layers, uint32_t expected_d,
                                 MIJSpaceBasis &out, std::string &err) {
  if (expected_d == 0) {
    err = "invalid expected_d == 0 for FPJS basis file: " + path;
    return false;
  }
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    err = "cannot open FPJS basis file: " + path;
    return false;
  }
  const std::streamoff sz = f.tellg();
  if (!f || sz <= 0) {
    err = "empty or unreadable FPJS basis file: " + path;
    return false;
  }
  const uint64_t max_for_d =
      24ull + 4ull * (uint64_t)MI_JSPACE_MAX_RANK + 4ull * (uint64_t)MI_JSPACE_MAX_RANK * (uint64_t)expected_d;
  const uint64_t max_bytes = max_for_d < MI_JSPACE_MAX_FPJS_BYTES ? max_for_d : MI_JSPACE_MAX_FPJS_BYTES;
  if ((uint64_t)sz > max_bytes) {
    err = "FPJS basis file exceeds maximum legal size (" + std::to_string(max_bytes) + " bytes): " + path;
    return false;
  }
  f.seekg(0, std::ios::beg);
  std::vector<u8> raw((size_t)sz);
  if (!f.read(reinterpret_cast<char *>(raw.data()), sz) || f.gcount() != sz) {
    err = "failed reading FPJS basis file: " + path;
    return false;
  }
  return mi_jspace_basis_parse(raw.data(), raw.size(), num_layers, expected_d, out, err);
}

inline bool mi_jspace_basis_write(const std::string &path, const MIJSpaceBasis &b, std::string &err) {
  const std::vector<u8> raw = mi_jspace_basis_serialize(b);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    err = "cannot open FPJS basis file for writing: " + path;
    return false;
  }
  f.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize)raw.size());
  if (!f) {
    err = "failed writing FPJS basis file: " + path;
    return false;
  }
  return true;
}

// Serializes Binary Format 2 (FPJC / <req>.jspace):
//   "FPJC" (4B) | u32 ver==1 | u32 n_slots
//   Per slot s = 0..n_slots-1:
//     u32 active (0|1) | u32 layer | u32 rank | u32 T | u32 max_abs_v | u8 basis_digest[32] |
//     (if active==1: i64 C[T * rank] LE row-major t*rank+m; if active==0: 0 bytes, all header fields 0)
inline std::vector<u8> mi_jspace_coords_serialize(const std::vector<MIJSpaceSlot> &slots) {
  BLK_REQUIRE(mi_is_valid_jspace_slots((unsigned)slots.size()), "MI_JSPACE: invalid FPJC slot count");
  size_t total = 12;
  for (const MIJSpaceSlot &s : slots) {
    total += 52;
    if (s.active) {
      BLK_REQUIRE(s.T >= 2 && s.T <= MI_MAX_T, "MI_JSPACE: invalid slot T");
      BLK_REQUIRE(s.basis.rank >= 1 && s.basis.rank <= MI_JSPACE_MAX_RANK, "MI_JSPACE: invalid slot rank");
      BLK_REQUIRE(s.C.size() == (size_t)s.T * (size_t)s.basis.rank, "MI_JSPACE: slot C size mismatch");
      total += 8 * s.C.size();
    }
  }
  std::vector<u8> out(total, 0);
  auto put32 = [&](size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  auto put64 = [&](size_t off, uint64_t x) {
    for (int i = 0; i < 8; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  out[0] = 'F';
  out[1] = 'P';
  out[2] = 'J';
  out[3] = 'C';
  put32(4, 1u);
  put32(8, (uint32_t)slots.size());
  size_t pos = 12;
  for (const MIJSpaceSlot &s : slots) {
    if (!s.active) {
      pos += 52;
      continue;
    }
    put32(pos + 0, 1u);
    put32(pos + 4, s.basis.layer);
    put32(pos + 8, s.basis.rank);
    put32(pos + 12, s.T);
    put32(pos + 16, s.basis.max_abs_v);
    digest_to_bytes(s.basis.digest, out.data() + pos + 20);
    pos += 52;
    for (int64_t c : s.C) {
      put64(pos, (uint64_t)c);
      pos += 8;
    }
  }
  return out;
}

inline bool mi_jspace_coords_parse(const u8 *raw, size_t len, uint32_t expected_n_slots, uint32_t num_layers,
                                   uint32_t expected_d, uint32_t expected_T, std::vector<MIJSpaceCoordsSlot> &out,
                                   std::string &err) {
  if (!mi_is_valid_jspace_slots(expected_n_slots)) {
    err = "invalid expected FPJC slot count: " + std::to_string(expected_n_slots);
    return false;
  }
  if (len < 12) {
    err = "truncated FPJC header";
    return false;
  }
  if (raw[0] != 'F' || raw[1] != 'P' || raw[2] != 'J' || raw[3] != 'C') {
    err = "invalid FPJC magic (expected 'FPJC')";
    return false;
  }
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) |
           ((uint32_t)raw[off + 3] << 24);
  };
  auto rd64 = [&](size_t off) -> uint64_t {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)raw[off + (size_t)i] << (8 * i);
    return x;
  };
  const uint32_t ver = rd32(4);
  const uint32_t n_slots = rd32(8);
  if (ver != 1) {
    err = "unsupported FPJC version: " + std::to_string(ver);
    return false;
  }
  if (n_slots != expected_n_slots) {
    err = "FPJC n_slots (" + std::to_string(n_slots) + ") != policy mi_jspace (" + std::to_string(expected_n_slots) +
          ")";
    return false;
  }
  out.assign(n_slots, MIJSpaceCoordsSlot{});
  size_t pos = 12;
  for (uint32_t s = 0; s < n_slots; s++) {
    if (pos + 52 > len) {
      err = "truncated FPJC slot " + std::to_string(s) + " header";
      return false;
    }
    const uint32_t active_u = rd32(pos + 0);
    const uint32_t layer = rd32(pos + 4);
    const uint32_t rank = rd32(pos + 8);
    const uint32_t T = rd32(pos + 12);
    const uint32_t max_abs_v = rd32(pos + 16);
    Digest bdig{};
    blk::digest_from_bytes(raw + pos + 20, bdig);
    pos += 52;
    if (active_u == 0) {
      if (layer != 0 || rank != 0 || T != 0 || max_abs_v != 0 || bdig != Digest{}) {
        err = "dirty inactive FPJC slot " + std::to_string(s) + " (all header fields must be 0)";
        return false;
      }
      out[s] = MIJSpaceCoordsSlot{};
      continue;
    }
    if (active_u != 1) {
      err = "invalid FPJC active flag (" + std::to_string(active_u) + ") in slot " + std::to_string(s);
      return false;
    }
    if (layer >= num_layers) {
      err = "FPJC slot " + std::to_string(s) + " layer (" + std::to_string(layer) + ") >= model layers (" +
            std::to_string(num_layers) + ")";
      return false;
    }
    if (T != expected_T) {
      err = "FPJC slot " + std::to_string(s) + " T (" + std::to_string(T) + ") != model T (" +
            std::to_string(expected_T) + ")";
      return false;
    }
    if (!mi_jspace_check_no_overflow(expected_d, T, rank, max_abs_v, err)) return false;
    const size_t n_elems = (size_t)T * (size_t)rank;
    const size_t payload_bytes = 8 * n_elems;
    if (payload_bytes > len - pos) {
      err = "truncated FPJC slot " + std::to_string(s) + " coordinate payload";
      return false;
    }
    const uint64_t B_max = (uint64_t)expected_d * (uint64_t)max_abs_v * 2047ull;
    MIJSpaceCoordsSlot &cs = out[s];
    cs.active = true;
    cs.layer = layer;
    cs.rank = rank;
    cs.T = T;
    cs.max_abs_v = max_abs_v;
    cs.basis_digest = bdig;
    cs.C.resize(n_elems);
    for (size_t k = 0; k < n_elems; k++) {
      const int64_t c = (int64_t)rd64(pos + 8 * k);
      if (c < -(int64_t)B_max || c > (int64_t)B_max) {
        err = "FPJC slot " + std::to_string(s) + " coordinate " + std::to_string(c) + " exceeds B_max (" +
              std::to_string(B_max) + ")";
        return false;
      }
      cs.C[k] = c;
    }
    pos += payload_bytes;
    cs.C_digest = mi_compute_jspace_coords_digest(cs.C);
  }
  if (pos != len) {
    err = "FPJC file has unexpected trailing bytes (" + std::to_string(len - pos) + " extra bytes)";
    return false;
  }
  return true;
}

inline bool mi_jspace_coords_read(const std::string &path, uint32_t expected_n_slots, uint32_t num_layers,
                                  uint32_t expected_d, uint32_t expected_T, std::vector<MIJSpaceCoordsSlot> &out,
                                  std::string &err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    err = "cannot open FPJC coordinates file: " + path;
    return false;
  }
  const std::streamoff sz = f.tellg();
  if (!f || sz <= 0) {
    err = "empty or unreadable FPJC coordinates file: " + path;
    return false;
  }
  if ((uint64_t)sz > MI_JSPACE_MAX_FPJC_BYTES) {
    err = "FPJC coordinates file exceeds maximum legal size (" + std::to_string(MI_JSPACE_MAX_FPJC_BYTES) +
          " bytes): " + path;
    return false;
  }
  f.seekg(0, std::ios::beg);
  std::vector<u8> raw((size_t)sz);
  if (!f.read(reinterpret_cast<char *>(raw.data()), sz) || f.gcount() != sz) {
    err = "failed reading FPJC coordinates file: " + path;
    return false;
  }
  return mi_jspace_coords_parse(raw.data(), raw.size(), expected_n_slots, num_layers, expected_d, expected_T, out, err);
}

inline bool mi_jspace_coords_write(const std::string &path, const std::vector<MIJSpaceSlot> &slots, std::string &err) {
  const std::vector<u8> raw = mi_jspace_coords_serialize(slots);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    err = "cannot open FPJC coordinates file for writing: " + path;
    return false;
  }
  f.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize)raw.size());
  if (!f) {
    err = "failed writing FPJC coordinates file: " + path;
    return false;
  }
  return true;
}

// Cross-checks loaded FPJS bases against parsed FPJC coordinate slots and builds MIJSpaceSlot vector.
inline bool mi_jspace_attach_coords(const std::vector<MIJSpaceBasis> &bases,
                                    const std::vector<MIJSpaceCoordsSlot> &coords, uint32_t policy_slots,
                                    uint32_t expected_T, std::vector<MIJSpaceSlot> &out_slots, std::string &err) {
  if (!mi_is_valid_jspace_slots(policy_slots)) {
    err = "invalid policy mi_jspace slot count";
    return false;
  }
  if (bases.size() > (size_t)policy_slots) {
    err = "more -mi-jspace bases (" + std::to_string(bases.size()) + ") than policy mi_jspace slots (" +
          std::to_string(policy_slots) + ")";
    return false;
  }
  if (coords.size() != (size_t)policy_slots) {
    err = "FPJC slot count (" + std::to_string(coords.size()) + ") != policy mi_jspace (" +
          std::to_string(policy_slots) + ")";
    return false;
  }
  out_slots.assign(policy_slots, MIJSpaceSlot{});
  for (uint32_t s = 0; s < policy_slots; s++) {
    const MIJSpaceCoordsSlot &cs = coords[s];
    if (s < bases.size()) {
      const MIJSpaceBasis &b = bases[s];
      if (!cs.active) {
        err = "FPJC slot " + std::to_string(s) + " is inactive, but -mi-jspace basis was provided";
        return false;
      }
      if (cs.layer != b.layer || cs.rank != b.rank || cs.T != expected_T || cs.max_abs_v != b.max_abs_v ||
          cs.basis_digest != b.digest) {
        err = "FPJC slot " + std::to_string(s) + " header/digest does not match -mi-jspace basis";
        return false;
      }
      MIJSpaceSlot &dst = out_slots[s];
      dst.active = true;
      dst.T = expected_T;
      dst.basis = b;
      dst.C = cs.C;
      dst.C_digest = cs.C_digest;
    } else {
      if (cs.active) {
        err = "FPJC slot " + std::to_string(s) + " is active, but no matching -mi-jspace basis was provided";
        return false;
      }
      out_slots[s] = MIJSpaceSlot{};
    }
  }
  return true;
}

// ---- MI_LINEAR_TAP digests, FPLT/FPLC binary I/O, and Fiat-Shamir gamma derivation ----

inline Digest mi_compute_tap_basis_digest(const u8 *raw, size_t len) {
  Hasher h(Tag(Domain::STATEMENT), MI_TAP_BASIS_HASH_IDX);
  if (len > 0) h.push(raw, len);
  return h.finish();
}

inline std::vector<u8> mi_tap_basis_serialize(const MITapBasis &b) {
  BLK_REQUIRE(b.site_id < MI_SITE_COUNT, "MI_LINEAR_TAP: invalid site_id");
  BLK_REQUIRE(b.repr_kind == MI_TAP_REPR_DENSE || b.repr_kind == MI_TAP_REPR_SPARSE_INDICES,
              "MI_LINEAR_TAP: invalid repr_kind");
  BLK_REQUIRE(b.repr_kind != MI_TAP_REPR_SPARSE_INDICES || b.max_abs_v == 1u,
              "MI_LINEAR_TAP: SPARSE_INDICES requires max_abs_v == 1");
  std::string ov_err;
  BLK_REQUIRE(mi_tap_check_no_overflow(b.site_dim, 2u, b.rows, b.max_abs_v, b.max_abs_wire, ov_err),
              "MI_LINEAR_TAP: invalid basis bounds");
  BLK_REQUIRE(b.row_kinds.size() == (size_t)b.rows, "MI_LINEAR_TAP: row_kinds size mismatch");
  BLK_REQUIRE(b.row_scales.size() == (size_t)b.rows, "MI_LINEAR_TAP: row_scales size mismatch");
  for (uint8_t rk : b.row_kinds) BLK_REQUIRE(rk <= MI_TAP_ROW_CUSTOM, "MI_LINEAR_TAP: invalid row_kind");
  const size_t payload_bytes =
      b.repr_kind == MI_TAP_REPR_DENSE ? 4 * (size_t)b.rows * (size_t)b.site_dim : 4 * (size_t)b.rows;
  if (b.repr_kind == MI_TAP_REPR_DENSE) {
    BLK_REQUIRE(b.V_tilde.size() == (size_t)b.rows * (size_t)b.site_dim, "MI_LINEAR_TAP: V_tilde size mismatch");
  } else {
    BLK_REQUIRE(b.indices.size() == (size_t)b.rows, "MI_LINEAR_TAP: indices size mismatch");
  }
  const size_t total = 36 + 5 * (size_t)b.rows + payload_bytes;
  std::vector<u8> out(total, 0);
  auto put32 = [&](size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  out[0] = 'F';
  out[1] = 'P';
  out[2] = 'L';
  out[3] = 'T';
  put32(4, 1u);
  put32(8, b.layer);
  put32(12, b.site_id);
  put32(16, b.repr_kind);
  put32(20, b.site_dim);
  put32(24, b.rows);
  put32(28, b.max_abs_v);
  put32(32, b.max_abs_wire);
  size_t pos = 36;
  for (uint32_t m = 0; m < b.rows; m++) out[pos++] = b.row_kinds[m];
  for (uint32_t m = 0; m < b.rows; m++) {
    uint32_t bits = 0;
    std::memcpy(&bits, &b.row_scales[m], 4);
    put32(pos, bits);
    pos += 4;
  }
  if (b.repr_kind == MI_TAP_REPR_DENSE) {
    for (size_t k = 0; k < b.V_tilde.size(); k++) {
      const int64_t v = (int64_t)b.V_tilde[k];
      BLK_REQUIRE(v >= -(int64_t)b.max_abs_v && v <= (int64_t)b.max_abs_v,
                  "MI_LINEAR_TAP: V_tilde entry exceeds max_abs_v");
      put32(pos, (uint32_t)b.V_tilde[k]);
      pos += 4;
    }
  } else {
    for (uint32_t m = 0; m < b.rows; m++) {
      BLK_REQUIRE(b.indices[m] < b.site_dim, "MI_LINEAR_TAP: sparse index >= site_dim");
      BLK_REQUIRE(m == 0 || b.indices[m] > b.indices[m - 1],
                  "MI_LINEAR_TAP: sparse indices must be strictly increasing");
      put32(pos, b.indices[m]);
      pos += 4;
    }
  }
  return out;
}

inline Digest mi_compute_tap_basis_digest(const MITapBasis &b) {
  const std::vector<u8> raw = mi_tap_basis_serialize(b);
  return mi_compute_tap_basis_digest(raw.data(), raw.size());
}

inline Digest mi_compute_tap_coords_digest(const std::vector<int64_t> &C) {
  if (C.empty()) return Digest{};
  Hasher h(Tag(Domain::STATEMENT), MI_TAP_COORDS_HASH_IDX);
  for (int64_t c : C) h.push_u64((u64)c);
  return h.finish();
}

// Parses FPLT (.tapbasis):
//   "FPLT" (4B) | u32 ver==1 | u32 layer | u32 site_id | u32 repr_kind | u32 site_dim |
//   u32 rows R | u32 max_abs_v | u32 max_abs_wire | u8 row_kinds[R] | f32 row_scales[R] |
//   payload (i32[R * site_dim] if DENSE, u32[R] strictly increasing if SPARSE_INDICES).
// If expected_site_dim > 0, enforces site_dim == expected_site_dim.
// If num_layers > 0, enforces layer < num_layers.
inline bool mi_tap_basis_parse(const u8 *raw, size_t len, uint32_t num_layers, uint32_t expected_site_dim,
                               MITapBasis &out, std::string &err) {
  if (len < 36) {
    err = "truncated FPLT tap basis header";
    return false;
  }
  if (raw[0] != 'F' || raw[1] != 'P' || raw[2] != 'L' || raw[3] != 'T') {
    err = "invalid FPLT magic (expected 'FPLT')";
    return false;
  }
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) |
           ((uint32_t)raw[off + 3] << 24);
  };
  const uint32_t ver = rd32(4);
  const uint32_t layer = rd32(8);
  const uint32_t site_id = rd32(12);
  const uint32_t repr_kind = rd32(16);
  const uint32_t site_dim = rd32(20);
  const uint32_t rows = rd32(24);
  const uint32_t max_abs_v = rd32(28);
  const uint32_t max_abs_wire = rd32(32);
  if (ver != 1) {
    err = "unsupported FPLT version: " + std::to_string(ver);
    return false;
  }
  if (num_layers > 0 && layer >= num_layers) {
    err = "FPLT layer (" + std::to_string(layer) + ") >= model layers (" + std::to_string(num_layers) + ")";
    return false;
  }
  if (site_id >= MI_SITE_COUNT) {
    err = "FPLT invalid site_id (" + std::to_string(site_id) + ", valid range 0..4)";
    return false;
  }
  if (repr_kind != MI_TAP_REPR_DENSE && repr_kind != MI_TAP_REPR_SPARSE_INDICES) {
    err = "FPLT invalid repr_kind (" + std::to_string(repr_kind) + ")";
    return false;
  }
  if (repr_kind == MI_TAP_REPR_SPARSE_INDICES && max_abs_v != 1u) {
    err = "FPLT SPARSE_INDICES requires max_abs_v == 1 (got " + std::to_string(max_abs_v) + ")";
    return false;
  }
  if (expected_site_dim > 0 && site_dim != expected_site_dim) {
    err = "FPLT site_dim (" + std::to_string(site_dim) + ") != expected (" + std::to_string(expected_site_dim) + ")";
    return false;
  }
  if (!mi_tap_check_no_overflow(site_dim, 2u, rows, max_abs_v, max_abs_wire, err)) return false;
  const uint64_t payload_bytes =
      repr_kind == MI_TAP_REPR_DENSE ? 4ull * (uint64_t)rows * (uint64_t)site_dim : 4ull * (uint64_t)rows;
  const uint64_t expected_bytes = 36ull + 5ull * (uint64_t)rows + payload_bytes;
  if ((uint64_t)len != expected_bytes) {
    err = "FPLT file size mismatch: got " + std::to_string(len) + ", expected " + std::to_string(expected_bytes);
    return false;
  }
  out = MITapBasis{};
  out.layer = layer;
  out.site_id = site_id;
  out.repr_kind = repr_kind;
  out.site_dim = site_dim;
  out.rows = rows;
  out.max_abs_v = max_abs_v;
  out.max_abs_wire = max_abs_wire;
  out.row_kinds.resize(rows);
  size_t pos = 36;
  for (uint32_t m = 0; m < rows; m++) {
    const uint8_t rk = raw[pos++];
    if (rk > MI_TAP_ROW_CUSTOM) {
      err = "FPLT invalid row_kind (" + std::to_string(rk) + ") at row " + std::to_string(m);
      return false;
    }
    out.row_kinds[m] = rk;
  }
  out.row_scales.resize(rows);
  for (uint32_t m = 0; m < rows; m++) {
    const uint32_t bits = rd32(pos);
    std::memcpy(&out.row_scales[m], &bits, 4);
    pos += 4;
  }
  if (repr_kind == MI_TAP_REPR_DENSE) {
    const size_t n_v = (size_t)rows * (size_t)site_dim;
    out.V_tilde.resize(n_v);
    for (size_t k = 0; k < n_v; k++) {
      const int32_t x = (int32_t)rd32(pos);
      const int64_t x64 = (int64_t)x;
      if (x64 < -(int64_t)max_abs_v || x64 > (int64_t)max_abs_v) {
        err = "FPLT V_tilde entry (" + std::to_string(x64) + ") exceeds max_abs_v (" + std::to_string(max_abs_v) + ")";
        return false;
      }
      out.V_tilde[k] = x;
      pos += 4;
    }
  } else {
    out.indices.resize(rows);
    for (uint32_t m = 0; m < rows; m++) {
      const uint32_t idx = rd32(pos);
      if (idx >= site_dim) {
        err = "FPLT sparse index (" + std::to_string(idx) + ") >= site_dim (" + std::to_string(site_dim) + ")";
        return false;
      }
      if (m > 0 && idx <= out.indices[m - 1]) {
        err = "FPLT sparse indices must be strictly increasing (at row " + std::to_string(m) + ")";
        return false;
      }
      out.indices[m] = idx;
      pos += 4;
    }
  }
  out.digest = mi_compute_tap_basis_digest(raw, len);
  return true;
}

inline bool mi_read_regular_file_capped(const std::string &path, uint64_t max_bytes, const char *label,
                                        std::vector<u8> &out, std::string &err) {
  out.clear();
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    err = std::string("cannot stat ") + label + ": " + path;
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    err = std::string(label) + " is not a regular file: " + path;
    return false;
  }
  if (st.st_size <= 0) {
    err = std::string("empty ") + label + ": " + path;
    return false;
  }
  if ((uint64_t)st.st_size > max_bytes) {
    err = std::string(label) + " exceeds maximum legal size (" + std::to_string(max_bytes) + " bytes): " + path;
    return false;
  }
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = std::string("cannot open ") + label + ": " + path;
    return false;
  }
  struct stat fst;
  if (fstat(fileno(f), &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size <= 0 || (uint64_t)fst.st_size > max_bytes) {
    std::fclose(f);
    err = std::string(label) + " changed or exceeds legal size: " + path;
    return false;
  }
  const size_t sz = (size_t)fst.st_size;
  out.resize(sz);
  const size_t nread = std::fread(out.data(), 1, sz, f);
  const int eof_extra = std::fgetc(f);
  std::fclose(f);
  if (nread != sz || eof_extra != EOF) {
    out.clear();
    err = std::string("failed reading ") + label + ": " + path;
    return false;
  }
  return true;
}

inline bool mi_tap_basis_read(const std::string &path, uint32_t num_layers, uint32_t expected_site_dim,
                              MITapBasis &out, std::string &err) {
  uint64_t max_bytes = MI_TAP_MAX_FPLT_BYTES;
  if (expected_site_dim > 0 && expected_site_dim <= MI_TAP_MAX_DIM) {
    const uint64_t for_dim = 36ull + 5ull * (uint64_t)MI_TAP_MAX_ROWS +
                             4ull * (uint64_t)MI_TAP_MAX_ROWS * (uint64_t)expected_site_dim;
    if (for_dim < max_bytes) max_bytes = for_dim;
  }
  std::vector<u8> raw;
  if (!mi_read_regular_file_capped(path, max_bytes, "FPLT tap basis file", raw, err)) return false;
  return mi_tap_basis_parse(raw.data(), raw.size(), num_layers, expected_site_dim, out, err);
}

inline bool mi_tap_basis_write(const std::string &path, const MITapBasis &b, std::string &err) {
  const std::vector<u8> raw = mi_tap_basis_serialize(b);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    err = "cannot open FPLT tap basis file for writing: " + path;
    return false;
  }
  f.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize)raw.size());
  if (!f) {
    err = "failed writing FPLT tap basis file: " + path;
    return false;
  }
  return true;
}

// Serializes FPLC (<req>.tap):
//   "FPLC" (4B) | u32 ver==1 | u32 n_slots
//   Per slot s = 0..n_slots-1 (76B header):
//     u32 active | u32 layer | u32 site_id | u32 repr_kind | u32 site_dim | u32 rows R |
//     u32 T | u32 t_start (==0) | u32 t_end (==T) | u32 max_abs_v | u32 max_abs_wire |
//     u8 basis_digest[32] | (if active==1: i64 C[T * R] LE row-major t*R+m; else 0B and all header 0).
inline std::vector<u8> mi_tap_coords_serialize(const std::vector<MITapSlot> &slots) {
  BLK_REQUIRE(mi_is_valid_tap_slots((unsigned)slots.size()), "MI_LINEAR_TAP: invalid FPLC slot count");
  size_t total = 12;
  for (const MITapSlot &s : slots) {
    total += 76;
    if (s.active) {
      std::string ov_err;
      BLK_REQUIRE(mi_tap_check_no_overflow(s.basis.site_dim, s.T, s.basis.rows, s.basis.max_abs_v,
                                           s.basis.max_abs_wire, ov_err),
                  "MI_LINEAR_TAP: invalid FPLC slot bounds");
      BLK_REQUIRE(s.t_start == 0 && s.t_end == s.T, "MI_LINEAR_TAP: FPLC requires t_start==0 && t_end==T");
      BLK_REQUIRE(s.C.size() == (size_t)s.T * (size_t)s.basis.rows, "MI_LINEAR_TAP: FPLC slot C size mismatch");
      total += 8 * s.C.size();
    }
  }
  std::vector<u8> out(total, 0);
  auto put32 = [&](size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  auto put64 = [&](size_t off, uint64_t x) {
    for (int i = 0; i < 8; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  out[0] = 'F';
  out[1] = 'P';
  out[2] = 'L';
  out[3] = 'C';
  put32(4, 1u);
  put32(8, (uint32_t)slots.size());
  size_t pos = 12;
  for (const MITapSlot &s : slots) {
    if (!s.active) {
      pos += 76;
      continue;
    }
    put32(pos + 0, 1u);
    put32(pos + 4, s.basis.layer);
    put32(pos + 8, s.basis.site_id);
    put32(pos + 12, s.basis.repr_kind);
    put32(pos + 16, s.basis.site_dim);
    put32(pos + 20, s.basis.rows);
    put32(pos + 24, s.T);
    put32(pos + 28, s.t_start);
    put32(pos + 32, s.t_end);
    put32(pos + 36, s.basis.max_abs_v);
    put32(pos + 40, s.basis.max_abs_wire);
    digest_to_bytes(s.basis.digest, out.data() + pos + 44);
    pos += 76;
    for (int64_t c : s.C) {
      put64(pos, (uint64_t)c);
      pos += 8;
    }
  }
  return out;
}

inline bool mi_tap_coords_parse(const u8 *raw, size_t len, uint32_t expected_n_slots, uint32_t num_layers,
                                uint32_t expected_T, std::vector<MITapCoordsSlot> &out, std::string &err) {
  if (!mi_is_valid_tap_slots(expected_n_slots)) {
    err = "invalid expected FPLC slot count: " + std::to_string(expected_n_slots);
    return false;
  }
  if (len < 12) {
    err = "truncated FPLC header";
    return false;
  }
  if (raw[0] != 'F' || raw[1] != 'P' || raw[2] != 'L' || raw[3] != 'C') {
    err = "invalid FPLC magic (expected 'FPLC')";
    return false;
  }
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) |
           ((uint32_t)raw[off + 3] << 24);
  };
  auto rd64 = [&](size_t off) -> uint64_t {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)raw[off + (size_t)i] << (8 * i);
    return x;
  };
  const uint32_t ver = rd32(4);
  const uint32_t n_slots = rd32(8);
  if (ver != 1) {
    err = "unsupported FPLC version: " + std::to_string(ver);
    return false;
  }
  if (n_slots != expected_n_slots) {
    err = "FPLC n_slots (" + std::to_string(n_slots) + ") != policy mi_linear_tap (" +
          std::to_string(expected_n_slots) + ")";
    return false;
  }
  out.assign(n_slots, MITapCoordsSlot{});
  size_t pos = 12;
  for (uint32_t s = 0; s < n_slots; s++) {
    if (pos + 76 > len) {
      err = "truncated FPLC slot " + std::to_string(s) + " header";
      return false;
    }
    const uint32_t active_u = rd32(pos + 0);
    const uint32_t layer = rd32(pos + 4);
    const uint32_t site_id = rd32(pos + 8);
    const uint32_t repr_kind = rd32(pos + 12);
    const uint32_t site_dim = rd32(pos + 16);
    const uint32_t rows = rd32(pos + 20);
    const uint32_t T = rd32(pos + 24);
    const uint32_t t_start = rd32(pos + 28);
    const uint32_t t_end = rd32(pos + 32);
    const uint32_t max_abs_v = rd32(pos + 36);
    const uint32_t max_abs_wire = rd32(pos + 40);
    Digest bdig{};
    blk::digest_from_bytes(raw + pos + 44, bdig);
    pos += 76;
    if (active_u == 0) {
      if (layer != 0 || site_id != 0 || repr_kind != 0 || site_dim != 0 || rows != 0 || T != 0 || t_start != 0 ||
          t_end != 0 || max_abs_v != 0 || max_abs_wire != 0 || bdig != Digest{}) {
        err = "dirty inactive FPLC slot " + std::to_string(s) + " (all header fields must be 0)";
        return false;
      }
      out[s] = MITapCoordsSlot{};
      continue;
    }
    if (active_u != 1) {
      err = "invalid FPLC active flag (" + std::to_string(active_u) + ") in slot " + std::to_string(s);
      return false;
    }
    if (num_layers > 0 && layer >= num_layers) {
      err = "FPLC slot " + std::to_string(s) + " layer (" + std::to_string(layer) + ") >= model layers (" +
            std::to_string(num_layers) + ")";
      return false;
    }
    if (site_id >= MI_SITE_COUNT) {
      err = "FPLC slot " + std::to_string(s) + " invalid site_id (" + std::to_string(site_id) + ")";
      return false;
    }
    if (repr_kind != MI_TAP_REPR_DENSE && repr_kind != MI_TAP_REPR_SPARSE_INDICES) {
      err = "FPLC slot " + std::to_string(s) + " invalid repr_kind (" + std::to_string(repr_kind) + ")";
      return false;
    }
    if (repr_kind == MI_TAP_REPR_SPARSE_INDICES && max_abs_v != 1u) {
      err = "FPLC slot " + std::to_string(s) + " SPARSE_INDICES requires max_abs_v == 1";
      return false;
    }
    if (T != expected_T) {
      err = "FPLC slot " + std::to_string(s) + " T (" + std::to_string(T) + ") != model T (" +
            std::to_string(expected_T) + ")";
      return false;
    }
    if (t_start != 0 || t_end != T) {
      err = "FPLC slot " + std::to_string(s) + " requires t_start == 0 and t_end == T";
      return false;
    }
    if (!mi_tap_check_no_overflow(site_dim, T, rows, max_abs_v, max_abs_wire, err)) return false;
    const size_t n_elems = (size_t)T * (size_t)rows;
    const size_t payload_bytes = 8 * n_elems;
    if (payload_bytes > len - pos) {
      err = "truncated FPLC slot " + std::to_string(s) + " coordinate payload";
      return false;
    }
    const uint64_t B_max = mi_tap_bmax(site_dim, max_abs_v, max_abs_wire);
    MITapCoordsSlot &cs = out[s];
    cs.active = true;
    cs.layer = layer;
    cs.site_id = site_id;
    cs.repr_kind = repr_kind;
    cs.site_dim = site_dim;
    cs.rows = rows;
    cs.T = T;
    cs.t_start = t_start;
    cs.t_end = t_end;
    cs.max_abs_v = max_abs_v;
    cs.max_abs_wire = max_abs_wire;
    cs.basis_digest = bdig;
    cs.C.resize(n_elems);
    for (size_t k = 0; k < n_elems; k++) {
      const int64_t c = (int64_t)rd64(pos + 8 * k);
      if (c < -(int64_t)B_max || c > (int64_t)B_max) {
        err = "FPLC slot " + std::to_string(s) + " coordinate " + std::to_string(c) + " exceeds B_max (" +
              std::to_string(B_max) + ")";
        return false;
      }
      cs.C[k] = c;
    }
    pos += payload_bytes;
    cs.C_digest = mi_compute_tap_coords_digest(cs.C);
  }
  if (pos != len) {
    err = "FPLC file has unexpected trailing bytes (" + std::to_string(len - pos) + " extra bytes)";
    return false;
  }
  return true;
}

inline bool mi_tap_coords_read(const std::string &path, uint32_t expected_n_slots, uint32_t num_layers,
                               uint32_t expected_T, std::vector<MITapCoordsSlot> &out, std::string &err) {
  uint64_t max_bytes = MI_TAP_MAX_FPLC_BYTES;
  if (mi_is_valid_tap_slots(expected_n_slots) && expected_T >= 2 && expected_T <= MI_TAP_MAX_T) {
    const uint64_t tightened =
        12ull + (uint64_t)expected_n_slots * (76ull + 8ull * (uint64_t)expected_T * (uint64_t)MI_TAP_MAX_ROWS);
    if (tightened < max_bytes) max_bytes = tightened;
  }
  std::vector<u8> raw;
  if (!mi_read_regular_file_capped(path, max_bytes, "FPLC tap coordinates file", raw, err)) return false;
  return mi_tap_coords_parse(raw.data(), raw.size(), expected_n_slots, num_layers, expected_T, out, err);
}

inline bool mi_tap_coords_write(const std::string &path, const std::vector<MITapSlot> &slots, std::string &err) {
  const std::vector<u8> raw = mi_tap_coords_serialize(slots);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    err = "cannot open FPLC tap coordinates file for writing: " + path;
    return false;
  }
  f.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize)raw.size());
  if (!f) {
    err = "failed writing FPLC tap coordinates file: " + path;
    return false;
  }
  return true;
}

// Cross-checks loaded FPLT bases against parsed FPLC coordinate slots and builds MITapSlot vector.
inline bool mi_tap_attach_coords(const std::vector<MITapBasis> &bases, const std::vector<MITapCoordsSlot> &coords,
                                 uint32_t policy_slots, uint32_t expected_T, std::vector<MITapSlot> &out_slots,
                                 std::string &err) {
  if (!mi_is_valid_tap_slots(policy_slots)) {
    err = "invalid policy mi_linear_tap slot count";
    return false;
  }
  if (bases.size() > (size_t)policy_slots) {
    err = "more -mi-tap bases (" + std::to_string(bases.size()) + ") than policy mi_linear_tap slots (" +
          std::to_string(policy_slots) + ")";
    return false;
  }
  if (coords.size() != (size_t)policy_slots) {
    err = "FPLC slot count (" + std::to_string(coords.size()) + ") != policy mi_linear_tap (" +
          std::to_string(policy_slots) + ")";
    return false;
  }
  out_slots.assign(policy_slots, MITapSlot{});
  for (uint32_t s = 0; s < policy_slots; s++) {
    const MITapCoordsSlot &cs = coords[s];
    if (s < bases.size()) {
      const MITapBasis &b = bases[s];
      if (!cs.active) {
        err = "FPLC slot " + std::to_string(s) + " is inactive, but -mi-tap basis was provided";
        return false;
      }
      if (cs.layer != b.layer || cs.site_id != b.site_id || cs.repr_kind != b.repr_kind ||
          cs.site_dim != b.site_dim || cs.rows != b.rows || cs.T != expected_T || cs.t_start != 0 ||
          cs.t_end != expected_T || cs.max_abs_v != b.max_abs_v || cs.max_abs_wire != b.max_abs_wire ||
          cs.basis_digest != b.digest) {
        err = "FPLC slot " + std::to_string(s) + " header/digest does not match -mi-tap basis";
        return false;
      }
      MITapSlot &dst = out_slots[s];
      dst.active = true;
      dst.T = expected_T;
      dst.t_start = 0;
      dst.t_end = expected_T;
      dst.basis = b;
      dst.C = cs.C;
      dst.C_digest = cs.C_digest;
    } else {
      if (cs.active) {
        err = "FPLC slot " + std::to_string(s) + " is active, but no matching -mi-tap basis was provided";
        return false;
      }
      out_slots[s] = MITapSlot{};
    }
  }
  return true;
}

// ---- MI_STEER (FPLS) digests, binary I/O, causality, deterministic gates, and GoldilocksE eval ----

inline bool mi_steer_check_caps(uint32_t dim, uint32_t repr_kind, uint32_t nnz, uint32_t gate_mode, int32_t alpha,
                                uint32_t shift, uint32_t max_abs_w, uint32_t max_abs_u, std::string &err) {
  if (dim < 1 || dim > MI_STEER_MAX_DIM) {
    err = "FPLS dim (" + std::to_string(dim) + ") out of range [1, " + std::to_string(MI_STEER_MAX_DIM) + "]";
    return false;
  }
  if (repr_kind != MI_STEER_REPR_DENSE && repr_kind != MI_STEER_REPR_SPARSE_INDICES) {
    err = "FPLS invalid repr_kind (" + std::to_string(repr_kind) + ")";
    return false;
  }
  if (repr_kind == MI_STEER_REPR_DENSE) {
    if (nnz != dim) {
      err = "FPLS DENSE requires nnz (" + std::to_string(nnz) + ") == dim (" + std::to_string(dim) + ")";
      return false;
    }
  } else {
    if (nnz < 1 || nnz > MI_STEER_MAX_SPARSE || nnz > dim) {
      err = "FPLS SPARSE_INDICES nnz (" + std::to_string(nnz) + ") out of range [1, min(" +
            std::to_string(MI_STEER_MAX_SPARSE) + ", dim)]";
      return false;
    }
  }
  if (gate_mode >= MI_STEER_GATE_COUNT) {
    err = "FPLS invalid gate_mode (" + std::to_string(gate_mode) + ", valid range 0..4)";
    return false;
  }
  if (max_abs_w < 1 || max_abs_w > MI_STEER_MAX_ABS_W) {
    err = "FPLS max_abs_w (" + std::to_string(max_abs_w) + ") out of range [1, " +
          std::to_string(MI_STEER_MAX_ABS_W) + "]";
    return false;
  }
  if (max_abs_u < 1 || max_abs_u > MI_STEER_MAX_ABS_U) {
    err = "FPLS max_abs_u (" + std::to_string(max_abs_u) + ") out of range [1, " +
          std::to_string(MI_STEER_MAX_ABS_U) + "]";
    return false;
  }
  if ((uint64_t)max_abs_w * (uint64_t)max_abs_u > MI_STEER_MAX_DELTA) {
    err = "FPLS max_abs_w * max_abs_u exceeds MI_STEER_MAX_DELTA (" + std::to_string(MI_STEER_MAX_DELTA) + ")";
    return false;
  }
  const int64_t alpha64 = (int64_t)alpha;
  if (alpha64 < -(int64_t)max_abs_w || alpha64 > (int64_t)max_abs_w) {
    err = "FPLS |alpha| (" + std::to_string(alpha64) + ") exceeds max_abs_w (" + std::to_string(max_abs_w) + ")";
    return false;
  }
  if (gate_mode == MI_STEER_GATE_PROPORTIONAL) {
    if (shift > MI_STEER_MAX_SHIFT) {
      err = "FPLS PROPORTIONAL shift (" + std::to_string(shift) + ") exceeds " + std::to_string(MI_STEER_MAX_SHIFT);
      return false;
    }
  } else {
    if (shift != 0) {
      err = "FPLS shift must be 0 unless gate_mode == PROPORTIONAL (got " + std::to_string(shift) + ")";
      return false;
    }
  }
  return true;
}

inline bool mi_steer_check_header(const MISteerSpec &s, uint32_t num_layers, uint32_t expected_dim,
                                  uint32_t expected_T, std::string &err) {
  if (num_layers > 0 && s.layer >= num_layers) {
    err = "FPLS layer (" + std::to_string(s.layer) + ") >= model layers (" + std::to_string(num_layers) + ")";
    return false;
  }
  if (s.write_site_id >= MI_STEER_SITE_COUNT) {
    err = "FPLS invalid write_site_id (" + std::to_string(s.write_site_id) + ", valid range 0..1)";
    return false;
  }
  if (expected_dim > 0 && s.dim != expected_dim) {
    err = "FPLS dim (" + std::to_string(s.dim) + ") != expected (" + std::to_string(expected_dim) + ")";
    return false;
  }
  if ((s.flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0) {
    err = "FPLS reserved flag bits set (" + std::to_string(s.flags) + ")";
    return false;
  }
  if (!mi_steer_check_caps(s.dim, s.repr_kind, s.nnz, s.gate_mode, s.alpha, s.shift, s.max_abs_w, s.max_abs_u, err))
    return false;
  if (s.gate_mode == MI_STEER_GATE_CONST) {
    if (s.src_tap_slot != 0 || s.src_row_idx != 0) {
      err = "FPLS CONST gate requires src_tap_slot == 0 and src_row_idx == 0";
      return false;
    }
  }
  const bool uses_threshold = (s.gate_mode == MI_STEER_GATE_COND_GT || s.gate_mode == MI_STEER_GATE_COND_LT ||
                               s.gate_mode == MI_STEER_GATE_COND_SPAN_MAX);
  if (!uses_threshold && s.threshold != 0) {
    err = "FPLS threshold must be 0 unless gate_mode in {COND_GT, COND_LT, COND_SPAN_MAX}";
    return false;
  }
  if ((s.flags & MI_STEER_FLAG_REPLY_SPAN) != 0) {
    if (s.t_start != 0 || s.t_end != 0) {
      err = "FPLS REPLY_SPAN requires t_start == 0 and t_end == 0";
      return false;
    }
  } else {
    if (s.t_start > s.t_end) {
      err = "FPLS t_start (" + std::to_string(s.t_start) + ") > t_end (" + std::to_string(s.t_end) + ")";
      return false;
    }
    if (expected_T > 0 && s.t_end > expected_T) {
      err = "FPLS t_end (" + std::to_string(s.t_end) + ") > T (" + std::to_string(expected_T) + ")";
      return false;
    }
  }
  return true;
}

inline Digest mi_compute_steer_digest(const u8 *raw, size_t len) {
  Hasher h(Tag(Domain::STATEMENT), MI_STEER_HASH_SPEC);
  if (len > 0) h.push(raw, len);
  return h.finish();
}

inline std::vector<u8> mi_steer_spec_serialize(const MISteerSpec &s) {
  std::string err;
  BLK_REQUIRE(mi_steer_check_header(s, 0u, 0u, 0u, err), "MI_STEER: invalid FPLS header");
  const size_t payload_bytes =
      s.repr_kind == MI_STEER_REPR_DENSE ? 2 * (size_t)s.dim : 6 * (size_t)s.nnz;
  if (s.repr_kind == MI_STEER_REPR_DENSE) {
    BLK_REQUIRE(s.u.size() == (size_t)s.dim, "MI_STEER: DENSE u size mismatch");
    BLK_REQUIRE(s.indices.empty() && s.values.empty(), "MI_STEER: DENSE must not carry sparse payload");
  } else {
    BLK_REQUIRE(s.u.empty(), "MI_STEER: SPARSE_INDICES must not carry dense payload");
    BLK_REQUIRE(s.indices.size() == (size_t)s.nnz && s.values.size() == (size_t)s.nnz,
                "MI_STEER: SPARSE_INDICES payload size mismatch");
  }
  std::vector<u8> out(MI_STEER_HEADER_BYTES + payload_bytes, 0);
  auto put16 = [&](size_t off, uint16_t x) {
    out[off + 0] = (u8)(x & 0xffu);
    out[off + 1] = (u8)((x >> 8) & 0xffu);
  };
  auto put32 = [&](size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  auto put64 = [&](size_t off, uint64_t x) {
    for (int i = 0; i < 8; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  out[0] = 'F';
  out[1] = 'P';
  out[2] = 'L';
  out[3] = 'S';
  put32(4, 1u);
  put32(8, s.layer);
  put32(12, s.write_site_id);
  put32(16, s.dim);
  put32(20, s.repr_kind);
  put32(24, s.nnz);
  put32(28, s.gate_mode);
  put32(32, s.flags);
  put32(36, s.src_tap_slot);
  put32(40, s.src_row_idx);
  put32(44, s.t_start);
  put32(48, s.t_end);
  put32(52, (uint32_t)s.alpha);
  put32(56, s.shift);
  put32(60, s.max_abs_w);
  put32(64, s.max_abs_u);
  put64(68, (uint64_t)s.threshold);
  size_t pos = MI_STEER_HEADER_BYTES;
  if (s.repr_kind == MI_STEER_REPR_DENSE) {
    for (uint32_t j = 0; j < s.dim; j++) {
      const int32_t v = (int32_t)s.u[j];
      BLK_REQUIRE(v >= -(int32_t)s.max_abs_u && v <= (int32_t)s.max_abs_u, "MI_STEER: u entry exceeds max_abs_u");
      put16(pos, (uint16_t)s.u[j]);
      pos += 2;
    }
  } else {
    for (uint32_t i = 0; i < s.nnz; i++) {
      BLK_REQUIRE(s.indices[i] < s.dim, "MI_STEER: sparse index >= dim");
      BLK_REQUIRE(i == 0 || s.indices[i] > s.indices[i - 1], "MI_STEER: sparse indices must be strictly increasing");
      put32(pos, s.indices[i]);
      pos += 4;
    }
    for (uint32_t i = 0; i < s.nnz; i++) {
      const int32_t v = (int32_t)s.values[i];
      BLK_REQUIRE(v >= -(int32_t)s.max_abs_u && v <= (int32_t)s.max_abs_u, "MI_STEER: sparse value exceeds max_abs_u");
      put16(pos, (uint16_t)s.values[i]);
      pos += 2;
    }
  }
  return out;
}

inline Digest mi_compute_steer_digest(const MISteerSpec &s) {
  const std::vector<u8> raw = mi_steer_spec_serialize(s);
  return mi_compute_steer_digest(raw.data(), raw.size());
}

// Parses FPLS (.steer): 76-byte LE header + dense i16[dim] or sparse (u32[nnz] + i16[nnz]).
// If num_layers > 0, enforces layer < num_layers.
// If expected_dim > 0, enforces dim == expected_dim.
// If expected_T > 0, enforces t_end <= expected_T when REPLY_SPAN is clear.
inline bool mi_steer_spec_parse(const u8 *raw, size_t len, uint32_t num_layers, uint32_t expected_dim,
                                uint32_t expected_T, MISteerSpec &out, std::string &err) {
  if (len < MI_STEER_HEADER_BYTES) {
    err = "truncated FPLS steer spec header";
    return false;
  }
  if (raw[0] != 'F' || raw[1] != 'P' || raw[2] != 'L' || raw[3] != 'S') {
    err = "invalid FPLS magic (expected 'FPLS')";
    return false;
  }
  auto rd16 = [&](size_t off) -> uint16_t {
    return (uint16_t)((uint16_t)raw[off] | ((uint16_t)raw[off + 1] << 8));
  };
  auto rd32 = [&](size_t off) -> uint32_t {
    return (uint32_t)raw[off] | ((uint32_t)raw[off + 1] << 8) | ((uint32_t)raw[off + 2] << 16) |
           ((uint32_t)raw[off + 3] << 24);
  };
  auto rd64 = [&](size_t off) -> uint64_t {
    uint64_t x = 0;
    for (int i = 0; i < 8; i++) x |= (uint64_t)raw[off + (size_t)i] << (8 * i);
    return x;
  };
  const uint32_t ver = rd32(4);
  if (ver != 1u) {
    err = "unsupported FPLS version: " + std::to_string(ver);
    return false;
  }
  MISteerSpec s;
  s.layer = rd32(8);
  s.write_site_id = rd32(12);
  s.dim = rd32(16);
  s.repr_kind = rd32(20);
  s.nnz = rd32(24);
  s.gate_mode = rd32(28);
  s.flags = rd32(32);
  s.src_tap_slot = rd32(36);
  s.src_row_idx = rd32(40);
  s.t_start = rd32(44);
  s.t_end = rd32(48);
  s.alpha = (int32_t)rd32(52);
  s.shift = rd32(56);
  s.max_abs_w = rd32(60);
  s.max_abs_u = rd32(64);
  s.threshold = (int64_t)rd64(68);
  if (!mi_steer_check_header(s, num_layers, expected_dim, expected_T, err)) return false;
  const uint64_t payload_bytes =
      s.repr_kind == MI_STEER_REPR_DENSE ? 2ull * (uint64_t)s.dim : 6ull * (uint64_t)s.nnz;
  const uint64_t expected_bytes = (uint64_t)MI_STEER_HEADER_BYTES + payload_bytes;
  if ((uint64_t)len != expected_bytes) {
    err = "FPLS file size mismatch: got " + std::to_string(len) + ", expected " + std::to_string(expected_bytes);
    return false;
  }
  size_t pos = MI_STEER_HEADER_BYTES;
  if (s.repr_kind == MI_STEER_REPR_DENSE) {
    s.u.resize(s.dim);
    for (uint32_t j = 0; j < s.dim; j++) {
      const int16_t v = (int16_t)rd16(pos);
      const int32_t v32 = (int32_t)v;
      if (v32 < -(int32_t)s.max_abs_u || v32 > (int32_t)s.max_abs_u) {
        err = "FPLS dense u[" + std::to_string(j) + "] (" + std::to_string(v32) + ") exceeds max_abs_u (" +
              std::to_string(s.max_abs_u) + ")";
        return false;
      }
      s.u[j] = v;
      pos += 2;
    }
  } else {
    s.indices.resize(s.nnz);
    for (uint32_t i = 0; i < s.nnz; i++) {
      const uint32_t idx = rd32(pos);
      if (idx >= s.dim) {
        err = "FPLS sparse index (" + std::to_string(idx) + ") >= dim (" + std::to_string(s.dim) + ")";
        return false;
      }
      if (i > 0 && idx <= s.indices[i - 1]) {
        err = "FPLS sparse indices must be strictly increasing (at entry " + std::to_string(i) + ")";
        return false;
      }
      s.indices[i] = idx;
      pos += 4;
    }
    s.values.resize(s.nnz);
    for (uint32_t i = 0; i < s.nnz; i++) {
      const int16_t v = (int16_t)rd16(pos);
      const int32_t v32 = (int32_t)v;
      if (v32 < -(int32_t)s.max_abs_u || v32 > (int32_t)s.max_abs_u) {
        err = "FPLS sparse value[" + std::to_string(i) + "] (" + std::to_string(v32) + ") exceeds max_abs_u (" +
              std::to_string(s.max_abs_u) + ")";
        return false;
      }
      s.values[i] = v;
      pos += 2;
    }
  }
  s.digest = mi_compute_steer_digest(raw, len);
  out = std::move(s);
  return true;
}

inline bool mi_steer_spec_read(const std::string &path, uint32_t num_layers, uint32_t expected_dim,
                               uint32_t expected_T, MISteerSpec &out, std::string &err) {
  std::vector<u8> raw;
  if (!mi_read_regular_file_capped(path, MI_STEER_MAX_FPLS_BYTES, "FPLS steer spec file", raw, err)) return false;
  return mi_steer_spec_parse(raw.data(), raw.size(), num_layers, expected_dim, expected_T, out, err);
}

inline bool mi_steer_spec_write(const std::string &path, const MISteerSpec &s, std::string &err) {
  const std::vector<u8> raw = mi_steer_spec_serialize(s);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    err = "cannot open FPLS steer spec file for writing: " + path;
    return false;
  }
  f.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize)raw.size());
  if (!f) {
    err = "failed writing FPLS steer spec file: " + path;
    return false;
  }
  return true;
}

// Strict causal partial order between a wired MI_LINEAR_TAP site (0=a, 1=m, 2=o)
// and an MI_STEER write site (0=post_attn/"O", 1=post_ffn/"D").
inline bool mi_steer_is_causal_stage(uint32_t tap_layer, uint32_t tap_site_id, uint32_t steer_layer,
                                     uint32_t write_site_id) {
  if (tap_site_id > MI_SITE_ATTN_OUT || write_site_id >= MI_STEER_SITE_COUNT) return false;
  if (tap_layer < steer_layer) return true;
  if (tap_layer == steer_layer) {
    if (tap_site_id == MI_SITE_RESID_ATTN_IN || tap_site_id == MI_SITE_ATTN_OUT) return true;
    if (tap_site_id == MI_SITE_RESID_MLP_IN && write_site_id == MI_STEER_SITE_POST_FFN) return true;
  }
  return false;
}

inline bool mi_steer_check_causal(const MISteerSpec &steer, const std::vector<MITapSlot> &tap_slots,
                                  std::string &err) {
  if (steer.gate_mode == MI_STEER_GATE_CONST) return true;
  if (steer.src_tap_slot >= tap_slots.size() || !tap_slots[steer.src_tap_slot].active) {
    err = "MI_STEER non-causal: src_tap_slot " + std::to_string(steer.src_tap_slot) + " is inactive or out of range";
    return false;
  }
  const MITapBasis &tap = tap_slots[steer.src_tap_slot].basis;
  if (steer.src_row_idx >= tap.rows) {
    err = "MI_STEER non-causal: src_row_idx (" + std::to_string(steer.src_row_idx) + ") >= tap.rows (" +
          std::to_string(tap.rows) + ")";
    return false;
  }
  if (!mi_steer_is_causal_stage(tap.layer, tap.site_id, steer.layer, steer.write_site_id)) {
    err = "MI_STEER non-causal: tap(layer=" + std::to_string(tap.layer) + ", site=" + std::to_string(tap.site_id) +
          ") cannot gate steer(layer=" + std::to_string(steer.layer) + ", write_site=" +
          std::to_string(steer.write_site_id) + ")";
    return false;
  }
  return true;
}

inline bool mi_steer_check_causal(const MISteerSpec &steer, const std::vector<MITapBasis> &tap_bases,
                                  std::string &err) {
  if (steer.gate_mode == MI_STEER_GATE_CONST) return true;
  if (steer.src_tap_slot >= tap_bases.size()) {
    err = "MI_STEER non-causal: src_tap_slot " + std::to_string(steer.src_tap_slot) +
          " >= active tap count (" + std::to_string(tap_bases.size()) + ")";
    return false;
  }
  const MITapBasis &tap = tap_bases[steer.src_tap_slot];
  if (steer.src_row_idx >= tap.rows) {
    err = "MI_STEER non-causal: src_row_idx (" + std::to_string(steer.src_row_idx) + ") >= tap.rows (" +
          std::to_string(tap.rows) + ")";
    return false;
  }
  if (!mi_steer_is_causal_stage(tap.layer, tap.site_id, steer.layer, steer.write_site_id)) {
    err = "MI_STEER non-causal: tap(layer=" + std::to_string(tap.layer) + ", site=" + std::to_string(tap.site_id) +
          ") cannot gate steer(layer=" + std::to_string(steer.layer) + ", write_site=" +
          std::to_string(steer.write_site_id) + ")";
    return false;
  }
  return true;
}

// Exact symmetric round-half-away-from-zero of raw / 2^shift for shift in [0, 48].
inline __int128 mi_steer_round_half_away_from_zero(__int128 raw, uint32_t shift) {
  BLK_REQUIRE(shift <= MI_STEER_MAX_SHIFT, "MI_STEER: shift out of range");
  if (shift == 0) return raw;
  const unsigned __int128 half = ((unsigned __int128)1) << (shift - 1);
  if (raw >= 0) {
    const unsigned __int128 q = ((unsigned __int128)raw + half) >> shift;
    return (__int128)q;
  }
  const unsigned __int128 mag = (unsigned __int128)(-(raw + 1)) + 1u;
  const unsigned __int128 qmag = (mag + half) >> shift;
  return -((__int128)qmag);
}

// Deterministic exact integer gate evaluation w[0..T-1] (identical in prover, verifier, and IntegerModel).
// tap_C is row-major [T * tap_rows] (may be nullptr when spec.gate_mode == CONST).
inline std::vector<int64_t> mi_steer_eval_gates(const MISteerSpec &spec, const int64_t *tap_C, uint32_t tap_rows,
                                                uint32_t T, uint32_t req_r, uint32_t req_e) {
  BLK_REQUIRE(T >= 2 && T <= MI_TAP_MAX_T, "MI_STEER: invalid T");
  uint32_t t_lo = 0, t_hi = 0;
  if ((spec.flags & MI_STEER_FLAG_REPLY_SPAN) != 0) {
    BLK_REQUIRE(req_r <= req_e && req_e <= T, "MI_STEER: invalid request span [req_r, req_e)");
    t_lo = req_r;
    t_hi = req_e;
  } else {
    BLK_REQUIRE(spec.t_start <= spec.t_end && spec.t_end <= T, "MI_STEER: invalid spec span [t_start, t_end)");
    t_lo = spec.t_start;
    t_hi = spec.t_end;
  }
  auto is_active = [&](uint32_t t) { return t >= t_lo && t < t_hi; };
  std::vector<int64_t> w(T, 0);
  if (spec.gate_mode == MI_STEER_GATE_CONST) {
    for (uint32_t t = t_lo; t < t_hi; t++) w[t] = (int64_t)spec.alpha;
    return w;
  }
  BLK_REQUIRE(tap_C != nullptr && spec.src_row_idx < tap_rows, "MI_STEER: missing source tap coordinates");
  const uint32_t row = spec.src_row_idx;
  if (spec.gate_mode == MI_STEER_GATE_COND_GT) {
    for (uint32_t t = t_lo; t < t_hi; t++) {
      const int64_t c = tap_C[(size_t)t * (size_t)tap_rows + (size_t)row];
      if (c > spec.threshold) w[t] = (int64_t)spec.alpha;
    }
  } else if (spec.gate_mode == MI_STEER_GATE_COND_LT) {
    for (uint32_t t = t_lo; t < t_hi; t++) {
      const int64_t c = tap_C[(size_t)t * (size_t)tap_rows + (size_t)row];
      if (c < spec.threshold) w[t] = (int64_t)spec.alpha;
    }
  } else if (spec.gate_mode == MI_STEER_GATE_COND_SPAN_MAX) {
    bool trig = false;
    for (uint32_t t = 0; t < T; t++) {
      const int64_t c = tap_C[(size_t)t * (size_t)tap_rows + (size_t)row];
      if (c > spec.threshold) trig = true;
      if (is_active(t) && trig) w[t] = (int64_t)spec.alpha;
    }
  } else if (spec.gate_mode == MI_STEER_GATE_PROPORTIONAL) {
    const __int128 lo = -((__int128)spec.max_abs_w);
    const __int128 hi = (__int128)spec.max_abs_w;
    for (uint32_t t = t_lo; t < t_hi; t++) {
      const int64_t c = tap_C[(size_t)t * (size_t)tap_rows + (size_t)row];
      const __int128 raw = (__int128)spec.alpha * (__int128)c;
      __int128 q = mi_steer_round_half_away_from_zero(raw, spec.shift);
      if (q < lo) q = lo;
      if (q > hi) q = hi;
      w[t] = (int64_t)q;
    }
  } else {
    BLK_REQUIRE(false, "MI_STEER: unknown gate_mode");
  }
  return w;
}

inline std::vector<int64_t> mi_steer_eval_gates(const MISteerSpec &spec, const std::vector<MITapSlot> &tap_slots,
                                                uint32_t T, uint32_t req_r, uint32_t req_e) {
  if (spec.gate_mode == MI_STEER_GATE_CONST) {
    return mi_steer_eval_gates(spec, nullptr, 0u, T, req_r, req_e);
  }
  BLK_REQUIRE(spec.src_tap_slot < tap_slots.size() && tap_slots[spec.src_tap_slot].active,
              "MI_STEER: inactive source tap slot");
  const MITapSlot &ts = tap_slots[spec.src_tap_slot];
  BLK_REQUIRE(ts.T == T && ts.C.size() == (size_t)T * (size_t)ts.basis.rows, "MI_STEER: source tap C shape mismatch");
  return mi_steer_eval_gates(spec, ts.C.data(), ts.basis.rows, T, req_r, req_e);
}

// Canonical request binding bytes appended to requestH before Fiat-Shamir first query:
//   - Legacy mi_layer mode: 52 bytes: digest[32] || flags[4] || tau_max[8] || tau_mean[8]
//   - mi_bank <P> mode:     56 * P bytes: for each slot p in 0..P-1:
//                           digest[32] || layer[4] || flags[4] || tau_max[8] || tau_mean[8]
//   - mi_jspace <J> (>0):   appends "FPJSPACE" (8B) || u32(J) || for each slot s in 0..J-1:
//                           canonical 84 bytes (u32 active || u32 layer || u32 rank || u32 T ||
//                           u32 max_abs_v || basis_digest[32] || C_digest[32], all 0s if inactive).
//   When jspace_slots_policy == 0, output is bit-for-bit identical to legacy mi_layer / mi_bank!
inline std::vector<u8> mi_binding_bytes(const MIRequestConfig &cfg) {
  auto put32 = [](std::vector<u8> &out, size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  auto put64 = [](std::vector<u8> &out, size_t off, uint64_t x) {
    for (int i = 0; i < 8; i++) out[off + (size_t)i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  std::vector<u8> out;
  if (cfg.enabled) {
    if (!cfg.bank_mode) {
      out.assign(52, 0);
      if (!cfg.slots.empty() && cfg.slots[0].active) {
        const MISlot &s = cfg.slots[0];
        digest_to_bytes(s.dir.digest, out.data());
        const uint32_t flags = (s.check_max ? 1u : 0u) | (s.check_mean ? 2u : 0u);
        put32(out, 32, flags);
        put64(out, 36, s.check_max ? (uint64_t)s.tau_max : 0ull);
        put64(out, 44, s.check_mean ? (uint64_t)s.tau_mean : 0ull);
      }
    } else {
      out.assign(56 * (size_t)cfg.bank_size, 0);
      for (unsigned p = 0; p < cfg.bank_size; p++) {
        if (p >= cfg.slots.size() || !cfg.slots[p].active) continue;
        const MISlot &s = cfg.slots[p];
        const size_t base = 56 * (size_t)p;
        digest_to_bytes(s.dir.digest, out.data() + base);
        const uint32_t flags = 4u | (s.check_max ? 1u : 0u) | (s.check_mean ? 2u : 0u);
        put32(out, base + 32, s.dir.layer);
        put32(out, base + 36, flags);
        put64(out, base + 40, s.check_max ? (uint64_t)s.tau_max : 0ull);
        put64(out, base + 48, s.check_mean ? (uint64_t)s.tau_mean : 0ull);
      }
    }
  }
  if (cfg.jspace_slots_policy > 0) {
    const size_t js_off = out.size();
    const size_t js_bytes = 12 + 84 * (size_t)cfg.jspace_slots_policy;
    out.resize(js_off + js_bytes, 0);
    static constexpr char TAG8[8] = {'F', 'P', 'J', 'S', 'P', 'A', 'C', 'E'};
    std::memcpy(out.data() + js_off, TAG8, 8);
    put32(out, js_off + 8, (uint32_t)cfg.jspace_slots_policy);
    for (unsigned s = 0; s < cfg.jspace_slots_policy; s++) {
      if (s >= cfg.jspace_slots.size() || !cfg.jspace_slots[s].active) continue;
      const MIJSpaceSlot &js = cfg.jspace_slots[s];
      const size_t base = js_off + 12 + 84 * (size_t)s;
      put32(out, base + 0, 1u);
      put32(out, base + 4, js.basis.layer);
      put32(out, base + 8, js.basis.rank);
      put32(out, base + 12, js.T);
      put32(out, base + 16, js.basis.max_abs_v);
      digest_to_bytes(js.basis.digest, out.data() + base + 20);
      digest_to_bytes(js.C_digest, out.data() + base + 52);
    }
  }
  if (cfg.tap_slots_policy > 0) {
    const size_t tap_off = out.size();
    const size_t tap_bytes = 12 + 108 * (size_t)cfg.tap_slots_policy;
    out.resize(tap_off + tap_bytes, 0);
    static constexpr char TAG8[8] = {'F', 'P', 'L', 'I', 'N', 'T', 'A', 'P'};
    std::memcpy(out.data() + tap_off, TAG8, 8);
    put32(out, tap_off + 8, (uint32_t)cfg.tap_slots_policy);
    for (unsigned s = 0; s < cfg.tap_slots_policy; s++) {
      if (s >= cfg.tap_slots.size() || !cfg.tap_slots[s].active) continue;
      const MITapSlot &ts = cfg.tap_slots[s];
      const size_t base = tap_off + 12 + 108 * (size_t)s;
      put32(out, base + 0, 1u);
      put32(out, base + 4, ts.basis.layer);
      put32(out, base + 8, ts.basis.site_id);
      put32(out, base + 12, ts.basis.repr_kind);
      put32(out, base + 16, ts.basis.site_dim);
      put32(out, base + 20, ts.basis.rows);
      put32(out, base + 24, ts.T);
      put32(out, base + 28, ts.t_start);
      put32(out, base + 32, ts.t_end);
      put32(out, base + 36, ts.basis.max_abs_v);
      put32(out, base + 40, ts.basis.max_abs_wire);
      digest_to_bytes(ts.basis.digest, out.data() + base + 44);
      digest_to_bytes(ts.C_digest, out.data() + base + 76);
    }
  }
  if (cfg.steer_slots_policy > 0) {
    const size_t st_off = out.size();
    const size_t st_bytes = 13 + 48 * (size_t)cfg.steer_slots_policy;
    out.resize(st_off + st_bytes, 0);
    static constexpr char TAG9[9] = {'F', 'P', 'M', 'I', 'S', 'T', 'E', 'E', 'R'};
    std::memcpy(out.data() + st_off, TAG9, 9);
    put32(out, st_off + 9, (uint32_t)cfg.steer_slots_policy);
    for (unsigned s = 0; s < cfg.steer_slots_policy; s++) {
      if (s >= cfg.steer_slots.size() || !cfg.steer_slots[s].active) continue;
      const MISteerSpec &sp = cfg.steer_slots[s].spec;
      const size_t base = st_off + 13 + 48 * (size_t)s;
      put32(out, base + 0, 1u);
      put32(out, base + 4, sp.layer);
      put32(out, base + 8, sp.write_site_id);
      put32(out, base + 12, sp.gate_mode);
      digest_to_bytes(sp.digest, out.data() + base + 16);
    }
  }
  return out;
}

// Compile-time-enforced first-query binding envelope for MI / MI_JSPACE request configuration
// (mirrors SealedCallInputs in cp_verify.cpp). Cannot be default-constructed or constructed
// directly from an unbound MIRequestConfig; its ONLY factory is bind_mi_request(), which validates
// & canonicalizes cfg, appends mi_binding_bytes(cfg) to requestH, computes req_digest over the
// finalized requestH, and records both for live-Binder cross-checking via is_bound_in(V.ch.get(x.request)).
class BoundMIRequest {
public:
  BoundMIRequest() = delete;
  BoundMIRequest(const BoundMIRequest &) = delete;
  BoundMIRequest &operator=(const BoundMIRequest &) = delete;
  BoundMIRequest(BoundMIRequest &&) = default;
  BoundMIRequest &operator=(BoundMIRequest &&) = delete;

  const MIRequestConfig &cfg() const { return cfg_; }
  const std::vector<u8> &binding_bytes() const { return binding_bytes_; }
  const Digest &req_digest() const { return req_digest_; }

  // Verifies that the live Binder-authenticated request statement bytes end with the exact
  // canonical MI binding bytes AND match the finalized requestH digest computed when bound.
  bool is_bound_in(const std::vector<u8> &bound_request) const {
    if (binding_bytes_.empty() || bound_request.size() < binding_bytes_.size()) return false;
    const size_t off = bound_request.size() - binding_bytes_.size();
    if (std::memcmp(bound_request.data() + off, binding_bytes_.data(), binding_bytes_.size()) != 0) return false;
    return mi_compute_request_digest(bound_request) == req_digest_;
  }

private:
  BoundMIRequest(MIRequestConfig cfg, std::vector<u8> binding_bytes, Digest req_digest)
      : cfg_(std::move(cfg)), binding_bytes_(std::move(binding_bytes)), req_digest_(req_digest) {}
  friend BoundMIRequest bind_mi_request(MIRequestConfig cfg, std::string &requestH);
  MIRequestConfig cfg_;
  std::vector<u8> binding_bytes_;
  Digest req_digest_{};
};

// Validates and canonicalizes cfg (zeroing inactive slots and unused thresholds, and checking
// no-overflow bounds on all active MI and MI_JSPACE slots), appends mi_binding_bytes(cfg) to
// requestH, and returns a BoundMIRequest proving that first-query Fiat-Shamir binding has occurred.
inline BoundMIRequest bind_mi_request(MIRequestConfig cfg, std::string &requestH) {
  BLK_REQUIRE(cfg.enabled || cfg.jspace_slots_policy > 0 || cfg.tap_slots_policy > 0 || cfg.steer_slots_policy > 0,
              "MI: bind_mi_request requires enabled MI, MI_JSPACE, MI_LINEAR_TAP, or MI_STEER config");
  if (cfg.enabled) {
    BLK_REQUIRE(mi_is_valid_bank_size(cfg.bank_size), "MI: invalid bank_size");
    BLK_REQUIRE(cfg.log_slots == mi_log2_pow2(cfg.bank_size), "MI: log_slots mismatch");
    BLK_REQUIRE(cfg.slots.size() == (size_t)cfg.bank_size, "MI: slots size mismatch");
    if (!cfg.bank_mode) {
      BLK_REQUIRE(cfg.bank_size == 1 && cfg.log_slots == 0, "MI: legacy mi_layer requires bank_size == 1");
      BLK_REQUIRE(cfg.mi_layer >= 0, "MI: legacy mi_layer must be >= 0");
      BLK_REQUIRE(cfg.slots[0].active, "MI: legacy mi_layer requires active slot 0");
      BLK_REQUIRE(cfg.slots[0].dir.layer == (uint32_t)cfg.mi_layer, "MI: legacy mi_layer slot layer mismatch");
    }
    for (unsigned p = 0; p < cfg.bank_size; p++) {
      MISlot &s = cfg.slots[p];
      if (!s.active) {
        s = MISlot{};
        continue;
      }
      BLK_REQUIRE(s.check_max || s.check_mean, "MI: active slot must enable tau_max or tau_mean");
      if (!s.check_max) s.tau_max = 0;
      if (!s.check_mean) s.tau_mean = 0;
      BLK_REQUIRE(!s.check_max || (s.tau_max >= -MI_MAX_ABS_TAU && s.tau_max <= MI_MAX_ABS_TAU),
                  "MI: tau_max out of range");
      BLK_REQUIRE(!s.check_mean || (s.tau_mean >= -MI_MAX_ABS_TAU && s.tau_mean <= MI_MAX_ABS_TAU),
                  "MI: tau_mean out of range");
      BLK_REQUIRE(s.dir.d > 0 && s.dir.v.size() == (size_t)s.dir.d, "MI: direction vector size mismatch");
      const uint64_t max_abs_s = (uint64_t)s.dir.d * (uint64_t)MI_MAX_ABS_V * 2047ull;
      BLK_REQUIRE(max_abs_s <= (1ull << 35), "MI: direction dimension exceeds 2^35 no-overflow bound");
      for (int32_t x : s.dir.v)
        BLK_REQUIRE(x >= -MI_MAX_ABS_V && x <= MI_MAX_ABS_V, "MI: direction entry out of 12-bit signed range");
      BLK_REQUIRE(s.dir.digest == mi_compute_direction_digest(s.dir.v), "MI: direction digest mismatch");
    }
  } else {
    cfg.bank_mode = false;
    cfg.mi_layer = -1;
    cfg.bank_size = 1;
    cfg.log_slots = 0;
    cfg.slots.clear();
  }
  if (cfg.jspace_slots_policy > 0) {
    BLK_REQUIRE(mi_is_valid_jspace_slots(cfg.jspace_slots_policy), "MI_JSPACE: invalid jspace_slots_policy");
    BLK_REQUIRE(cfg.jspace_slots.size() == (size_t)cfg.jspace_slots_policy, "MI_JSPACE: jspace_slots size mismatch");
    for (unsigned s = 0; s < cfg.jspace_slots_policy; s++) {
      MIJSpaceSlot &js = cfg.jspace_slots[s];
      if (!js.active) {
        js = MIJSpaceSlot{};
        continue;
      }
      std::string ov_err;
      BLK_REQUIRE(mi_jspace_check_no_overflow(js.basis.d, js.T, js.basis.rank, js.basis.max_abs_v, ov_err),
                  "MI_JSPACE: overflow guard failed");
      BLK_REQUIRE(js.basis.scales.size() == (size_t)js.basis.rank, "MI_JSPACE: scales size mismatch");
      BLK_REQUIRE(js.basis.V_tilde.size() == (size_t)js.basis.rank * (size_t)js.basis.d,
                  "MI_JSPACE: V_tilde size mismatch");
      for (int32_t x : js.basis.V_tilde) {
        const int64_t x64 = (int64_t)x;
        BLK_REQUIRE(x64 >= -(int64_t)js.basis.max_abs_v && x64 <= (int64_t)js.basis.max_abs_v,
                    "MI_JSPACE: V_tilde entry exceeds max_abs_v");
      }
      BLK_REQUIRE(js.basis.digest == mi_compute_jspace_basis_digest(js.basis), "MI_JSPACE: basis digest mismatch");
      BLK_REQUIRE(js.C.size() == (size_t)js.T * (size_t)js.basis.rank, "MI_JSPACE: C size mismatch");
      const uint64_t B_max = (uint64_t)js.basis.d * (uint64_t)js.basis.max_abs_v * 2047ull;
      for (int64_t c : js.C)
        BLK_REQUIRE(c >= -(int64_t)B_max && c <= (int64_t)B_max, "MI_JSPACE: coordinate exceeds B_max");
      BLK_REQUIRE(js.C_digest == mi_compute_jspace_coords_digest(js.C), "MI_JSPACE: C_digest mismatch");
    }
  } else {
    cfg.jspace_slots.clear();
  }
  if (cfg.tap_slots_policy > 0) {
    BLK_REQUIRE(mi_is_valid_tap_slots(cfg.tap_slots_policy), "MI_LINEAR_TAP: invalid tap_slots_policy");
    BLK_REQUIRE(cfg.tap_slots.size() == (size_t)cfg.tap_slots_policy, "MI_LINEAR_TAP: tap_slots size mismatch");
    for (unsigned s = 0; s < cfg.tap_slots_policy; s++) {
      MITapSlot &ts = cfg.tap_slots[s];
      if (!ts.active) {
        ts = MITapSlot{};
        continue;
      }
      BLK_REQUIRE(ts.basis.site_id < MI_SITE_COUNT, "MI_LINEAR_TAP: invalid site_id");
      BLK_REQUIRE(ts.basis.repr_kind == MI_TAP_REPR_DENSE || ts.basis.repr_kind == MI_TAP_REPR_SPARSE_INDICES,
                  "MI_LINEAR_TAP: invalid repr_kind");
      BLK_REQUIRE(ts.basis.repr_kind != MI_TAP_REPR_SPARSE_INDICES || ts.basis.max_abs_v == 1u,
                  "MI_LINEAR_TAP: SPARSE_INDICES requires max_abs_v == 1");
      BLK_REQUIRE(ts.t_start == 0 && ts.t_end == ts.T, "MI_LINEAR_TAP: requires t_start == 0 && t_end == T");
      std::string ov_err;
      BLK_REQUIRE(mi_tap_check_no_overflow(ts.basis.site_dim, ts.T, ts.basis.rows, ts.basis.max_abs_v,
                                           ts.basis.max_abs_wire, ov_err),
                  "MI_LINEAR_TAP: overflow guard failed");
      BLK_REQUIRE(ts.basis.row_kinds.size() == (size_t)ts.basis.rows, "MI_LINEAR_TAP: row_kinds size mismatch");
      BLK_REQUIRE(ts.basis.row_scales.size() == (size_t)ts.basis.rows, "MI_LINEAR_TAP: row_scales size mismatch");
      for (uint8_t rk : ts.basis.row_kinds) BLK_REQUIRE(rk <= MI_TAP_ROW_CUSTOM, "MI_LINEAR_TAP: invalid row_kind");
      if (ts.basis.repr_kind == MI_TAP_REPR_DENSE) {
        BLK_REQUIRE(ts.basis.V_tilde.size() == (size_t)ts.basis.rows * (size_t)ts.basis.site_dim,
                    "MI_LINEAR_TAP: V_tilde size mismatch");
        for (int32_t x : ts.basis.V_tilde) {
          const int64_t x64 = (int64_t)x;
          BLK_REQUIRE(x64 >= -(int64_t)ts.basis.max_abs_v && x64 <= (int64_t)ts.basis.max_abs_v,
                      "MI_LINEAR_TAP: V_tilde entry exceeds max_abs_v");
        }
      } else {
        BLK_REQUIRE(ts.basis.indices.size() == (size_t)ts.basis.rows, "MI_LINEAR_TAP: indices size mismatch");
        for (uint32_t m = 0; m < ts.basis.rows; m++) {
          BLK_REQUIRE(ts.basis.indices[m] < ts.basis.site_dim, "MI_LINEAR_TAP: sparse index >= site_dim");
          BLK_REQUIRE(m == 0 || ts.basis.indices[m] > ts.basis.indices[m - 1],
                      "MI_LINEAR_TAP: sparse indices must be strictly increasing");
        }
      }
      BLK_REQUIRE(ts.basis.digest == mi_compute_tap_basis_digest(ts.basis), "MI_LINEAR_TAP: basis digest mismatch");
      BLK_REQUIRE(ts.C.size() == (size_t)ts.T * (size_t)ts.basis.rows, "MI_LINEAR_TAP: C size mismatch");
      const uint64_t B_max = mi_tap_bmax(ts.basis.site_dim, ts.basis.max_abs_v, ts.basis.max_abs_wire);
      for (int64_t c : ts.C)
        BLK_REQUIRE(c >= -(int64_t)B_max && c <= (int64_t)B_max, "MI_LINEAR_TAP: coordinate exceeds B_max");
      BLK_REQUIRE(ts.C_digest == mi_compute_tap_coords_digest(ts.C), "MI_LINEAR_TAP: C_digest mismatch");
    }
  } else {
    cfg.tap_slots.clear();
  }
  if (cfg.steer_slots_policy > 0) {
    BLK_REQUIRE(mi_is_valid_steer_slots(cfg.steer_slots_policy), "MI_STEER: invalid steer_slots_policy");
    BLK_REQUIRE(cfg.steer_slots.size() == (size_t)cfg.steer_slots_policy, "MI_STEER: steer_slots size mismatch");
    for (unsigned s = 0; s < cfg.steer_slots_policy; s++) {
      MISteerSlot &st = cfg.steer_slots[s];
      if (!st.active) {
        st = MISteerSlot{};
        continue;
      }
      std::string st_err;
      BLK_REQUIRE(mi_steer_check_header(st.spec, 0u, 0u, 0u, st_err), "MI_STEER: invalid FPLS header");
      if (st.spec.repr_kind == MI_STEER_REPR_DENSE) {
        BLK_REQUIRE(st.spec.u.size() == (size_t)st.spec.dim, "MI_STEER: DENSE u size mismatch");
        for (int16_t v : st.spec.u)
          BLK_REQUIRE((int32_t)v >= -(int32_t)st.spec.max_abs_u && (int32_t)v <= (int32_t)st.spec.max_abs_u,
                      "MI_STEER: u entry exceeds max_abs_u");
      } else {
        BLK_REQUIRE(st.spec.indices.size() == (size_t)st.spec.nnz && st.spec.values.size() == (size_t)st.spec.nnz,
                    "MI_STEER: SPARSE_INDICES payload size mismatch");
        for (uint32_t i = 0; i < st.spec.nnz; i++) {
          BLK_REQUIRE(st.spec.indices[i] < st.spec.dim, "MI_STEER: sparse index >= dim");
          BLK_REQUIRE(i == 0 || st.spec.indices[i] > st.spec.indices[i - 1],
                      "MI_STEER: sparse indices must be strictly increasing");
          const int32_t v = (int32_t)st.spec.values[i];
          BLK_REQUIRE(v >= -(int32_t)st.spec.max_abs_u && v <= (int32_t)st.spec.max_abs_u,
                      "MI_STEER: sparse value exceeds max_abs_u");
        }
      }
      BLK_REQUIRE(st.spec.digest == mi_compute_steer_digest(st.spec), "MI_STEER: spec digest mismatch");
      BLK_REQUIRE(mi_steer_check_causal(st.spec, cfg.tap_slots, st_err), "MI_STEER: non-causal tap reference");
    }
  } else {
    cfg.steer_slots.clear();
  }
  std::vector<u8> mb = mi_binding_bytes(cfg);
  requestH.append(reinterpret_cast<const char *>(mb.data()), mb.size());
  const Digest req_dig = mi_compute_request_digest(requestH);
  return BoundMIRequest(std::move(cfg), std::move(mb), req_dig);
}

// ---- Field & weight helpers (identical for prover and verifier) ----

inline E mi_from_i64(int64_t x) {
  if (x >= 0) return E::from(from_u64((u64)x));
  const u64 mag = (u64)(-(x + 1)) + 1ull;
  return E::from(from_u64(P - (mag % P)));
}

inline E mi_from_u64(u64 x) { return E::from(from_u64(x % P)); }

// Fiat-Shamir challenge gamma_s in E derived from finalized requestH digest and slot index slot_s.
// Domain tag: "FPJSGAMMA" (9B) || req_digest[32] || u32(slot_s) || u32(ctr) under
// Hasher(Tag(Domain::STATEMENT), MI_JSPACE_GAMMA_HASH_IDX), with canonical rejection sampling (< blk::P)
// over 4 little-endian u64 words per 32-byte BLAKE2b digest to produce (c0, c1, c2) -> blk::E.
inline E mi_derive_jspace_gamma(const Digest &req_digest, uint32_t slot_s) {
  static constexpr u8 DOMAIN_TAG[9] = {'F', 'P', 'J', 'S', 'G', 'A', 'M', 'M', 'A'};
  u8 req_bytes[DIGEST_BYTES];
  digest_to_bytes(req_digest, req_bytes);
  u64 limbs[3] = {0, 0, 0};
  unsigned got = 0;
  for (uint32_t ctr = 0; got < 3; ctr++) {
    Hasher h(Tag(Domain::STATEMENT), MI_JSPACE_GAMMA_HASH_IDX);
    h.push(DOMAIN_TAG, sizeof(DOMAIN_TAG));
    h.push(req_bytes, DIGEST_BYTES);
    h.push_u32(slot_s);
    h.push_u32(ctr);
    const Digest d = h.finish();
    for (int k = 0; k < 4 && got < 3; k++) {
      const u64 cand = (u64)d.w[2 * k] | ((u64)d.w[2 * k + 1] << 32);
      if (cand < P) limbs[got++] = cand;
    }
  }
  return E::from(blk::F{limbs[0]}, blk::F{limbs[1]}, blk::F{limbs[2]});
}

// Computes folded weight vector w[0..d-1] in E:
//   w[j] = sum_{m=0}^{rank-1} gamma^m * mi_from_i64(V_tilde[m * d + j]).
inline std::vector<E> mi_jspace_fold_weights(const MIJSpaceBasis &basis, const E &gamma) {
  const uint32_t d = basis.d;
  const uint32_t rank = basis.rank;
  BLK_REQUIRE(d > 0 && rank >= 1 && rank <= MI_JSPACE_MAX_RANK, "MI_JSPACE: invalid basis shape");
  BLK_REQUIRE(basis.V_tilde.size() == (size_t)rank * (size_t)d, "MI_JSPACE: V_tilde size mismatch");
  std::vector<E> gamma_pow(rank, E::one());
  for (uint32_t m = 1; m < rank; m++) gamma_pow[m] = gamma_pow[m - 1] * gamma;
  std::vector<E> w(d, E::zero());
  for (uint32_t m = 0; m < rank; m++) {
    const E &gm = gamma_pow[m];
    const int32_t *row = basis.V_tilde.data() + (size_t)m * (size_t)d;
    for (uint32_t j = 0; j < d; j++) {
      const int32_t v = row[j];
      if (v) w[j] = w[j] + gm * blk::from_i64((int64_t)v);
    }
  }
  return w;
}

// Computes exact integer coordinates C[t * rank + m] = sum_{j=0}^{d-1} V_tilde[m * d + j] * a_td[t * d + j].
inline std::vector<int64_t> mi_jspace_compute_coords(const MIJSpaceBasis &basis, const int32_t *a_td, uint32_t T) {
  const uint32_t d = basis.d;
  const uint32_t rank = basis.rank;
  BLK_REQUIRE(d > 0 && T >= 2 && T <= MI_MAX_T && rank >= 1 && rank <= MI_JSPACE_MAX_RANK,
              "MI_JSPACE: invalid compute_coords shape");
  BLK_REQUIRE(basis.V_tilde.size() == (size_t)rank * (size_t)d, "MI_JSPACE: V_tilde size mismatch");
  std::vector<int64_t> C((size_t)T * (size_t)rank, 0);
  for (uint32_t t = 0; t < T; t++) {
    const int32_t *at = a_td + (size_t)t * (size_t)d;
    int64_t *ct = C.data() + (size_t)t * (size_t)rank;
    for (uint32_t m = 0; m < rank; m++) {
      const int32_t *vm = basis.V_tilde.data() + (size_t)m * (size_t)d;
      int64_t acc = 0;
      for (uint32_t j = 0; j < d; j++) acc += (int64_t)vm[j] * (int64_t)at[j];
      ct[m] = acc;
    }
  }
  return C;
}

// Product-form IndexWeights selecting a single index `idx` in [0, 2^bits).
inline IndexWeights mi_point_weights(u64 idx, unsigned bits) {
  IndexWeights w;
  w.lo.resize(bits);
  w.hi.resize(bits);
  for (unsigned b = 0; b < bits; b++) {
    const bool one = ((idx >> b) & 1ull) != 0;
    w.lo[b] = one ? E::zero() : E::one();
    w.hi[b] = one ? E::one() : E::zero();
  }
  return w;
}

// Product-form eq(point_msb, .) where point_msb[0] is the TOP bit (matches vf_common.h eqTab).
inline IndexWeights mi_eq_msb_weights(const std::vector<E> &point_msb) {
  std::vector<E> rev(point_msb.rbegin(), point_msb.rend());
  return IndexWeights::eq(rev);
}

// Product-form weights on rows [0, P*T) selecting slice `slot_p` (top log_slots bits)
// and weighting token t (low lt bits) by eq(zt_msb, t).
inline IndexWeights mi_slice_eq_msb_weights(unsigned log_slots, unsigned slot_p, const std::vector<E> &zt_msb) {
  IndexWeights w = mi_eq_msb_weights(zt_msb);
  for (unsigned b = 0; b < log_slots; b++) {
    const bool one = ((slot_p >> b) & 1u) != 0;
    w.lo.push_back(one ? E::zero() : E::one());
    w.hi.push_back(one ? E::one() : E::zero());
  }
  return w;
}

// Evaluates eqTab(point_msb, len): table of length 2^len where point_msb[0] is the MSB.
inline std::vector<E> mi_eq_table_msb(const std::vector<E> &point_msb) {
  std::vector<E> t(1, E::one());
  for (const E &z : point_msb) {
    std::vector<E> next(2 * t.size());
    for (size_t i = 0; i < t.size(); i++) {
      const E hi = t[i] * z;
      next[2 * i + 1] = hi;
      next[2 * i] = t[i] - hi;
    }
    t = std::move(next);
  }
  return t;
}

// Computes folded public RHS y_pub in E at random token challenge point zt_msb:
//   y_pub = sum_{m=0}^{rank-1} gamma^m * sum_{t=0}^{T-1} eq(zt_msb, t) * mi_from_i64(C[t * rank + m]).
inline E mi_jspace_fold_rhs(const MIJSpaceSlot &slot, const E &gamma, const std::vector<E> &zt_msb) {
  BLK_REQUIRE(slot.active, "MI_JSPACE: fold_rhs requires active slot");
  const uint32_t T = slot.T;
  const uint32_t rank = slot.basis.rank;
  BLK_REQUIRE(T >= 2 && T <= MI_MAX_T && rank >= 1 && rank <= MI_JSPACE_MAX_RANK, "MI_JSPACE: invalid fold_rhs shape");
  BLK_REQUIRE(slot.C.size() == (size_t)T * (size_t)rank, "MI_JSPACE: slot C size mismatch");
  const std::vector<E> eq_t = mi_eq_table_msb(zt_msb);
  BLK_REQUIRE(eq_t.size() == (size_t)T, "MI_JSPACE: eq_t size != slot T");
  std::vector<E> gamma_pow(rank, E::one());
  for (uint32_t m = 1; m < rank; m++) gamma_pow[m] = gamma_pow[m - 1] * gamma;
  E y_pub = E::zero();
  for (uint32_t m = 0; m < rank; m++) {
    E c_at_zt = E::zero();
    for (uint32_t t = 0; t < T; t++) {
      const int64_t c = slot.C[(size_t)t * (size_t)rank + (size_t)m];
      if (c) c_at_zt = c_at_zt + eq_t[t] * blk::from_i64(c);
    }
    y_pub = y_pub + gamma_pow[m] * c_at_zt;
  }
  return y_pub;
}

// Verifier-safe MI_JSPACE claim builder: requires BoundMIRequest so the verifier cannot derive
// gamma_s, folded weights w, or folded RHS y_pub without having bound the MI_JSPACE config and
// coordinates into requestH first.
inline void mi_jspace_build_slot_claim(const BoundMIRequest &bound, uint32_t slot_s, const std::vector<E> &zt_msb,
                                       E &out_gamma, std::vector<E> &out_w, E &out_y_pub) {
  const MIRequestConfig &cfg = bound.cfg();
  BLK_REQUIRE(slot_s < cfg.jspace_slots_policy && slot_s < cfg.jspace_slots.size(),
              "MI_JSPACE: slot index out of range");
  const MIJSpaceSlot &slot = cfg.jspace_slots[slot_s];
  BLK_REQUIRE(slot.active, "MI_JSPACE: build_slot_claim requested for inactive slot");
  out_gamma = mi_derive_jspace_gamma(bound.req_digest(), slot_s);
  out_w = mi_jspace_fold_weights(slot.basis, out_gamma);
  out_y_pub = mi_jspace_fold_rhs(slot, out_gamma, zt_msb);
}

// ---- MI_LINEAR_TAP Fiat-Shamir gamma derivation, folding, coordinates, and claim builder ----

// Fiat-Shamir challenge gamma_s in E derived from finalized requestH digest and slot index slot_s.
// Domain tag: "FPLTGAMMA" (9B) || req_digest[32] || u32(slot_s) || u32(ctr) under
// Hasher(Tag(Domain::STATEMENT), MI_TAP_GAMMA_HASH_IDX = 0x46504c470001ull), with canonical
// rejection sampling (< blk::P) over 4 little-endian u64 words per 32-byte BLAKE2b digest.
inline E mi_derive_tap_gamma(const Digest &req_digest, uint32_t slot_s) {
  static constexpr u8 DOMAIN_TAG[9] = {'F', 'P', 'L', 'T', 'G', 'A', 'M', 'M', 'A'};
  u8 req_bytes[DIGEST_BYTES];
  digest_to_bytes(req_digest, req_bytes);
  u64 limbs[3] = {0, 0, 0};
  unsigned got = 0;
  for (uint32_t ctr = 0; got < 3; ctr++) {
    Hasher h(Tag(Domain::STATEMENT), MI_TAP_GAMMA_HASH_IDX);
    h.push(DOMAIN_TAG, sizeof(DOMAIN_TAG));
    h.push(req_bytes, DIGEST_BYTES);
    h.push_u32(slot_s);
    h.push_u32(ctr);
    const Digest d = h.finish();
    for (int k = 0; k < 4 && got < 3; k++) {
      const u64 cand = (u64)d.w[2 * k] | ((u64)d.w[2 * k + 1] << 32);
      if (cand < P) limbs[got++] = cand;
    }
  }
  return E::from(blk::F{limbs[0]}, blk::F{limbs[1]}, blk::F{limbs[2]});
}

// Computes folded weight vector w[0..site_dim-1] in E:
//   - DENSE:          w[j] = sum_{m=0}^{rows-1} gamma^m * V_tilde[m * site_dim + j]
//   - SPARSE_INDICES: w[indices[m]] = gamma^m (0 elsewhere; indices are strictly increasing)
inline std::vector<E> mi_tap_fold_weights(const MITapBasis &basis, const E &gamma) {
  const uint32_t D = basis.site_dim;
  const uint32_t R = basis.rows;
  BLK_REQUIRE(D >= 1 && D <= MI_TAP_MAX_DIM && R >= 1 && R <= MI_TAP_MAX_ROWS, "MI_LINEAR_TAP: invalid basis shape");
  std::vector<E> gamma_pow(R, E::one());
  for (uint32_t m = 1; m < R; m++) gamma_pow[m] = gamma_pow[m - 1] * gamma;
  std::vector<E> w(D, E::zero());
  if (basis.repr_kind == MI_TAP_REPR_DENSE) {
    BLK_REQUIRE(basis.V_tilde.size() == (size_t)R * (size_t)D, "MI_LINEAR_TAP: V_tilde size mismatch");
    for (uint32_t m = 0; m < R; m++) {
      const E &gm = gamma_pow[m];
      const int32_t *row = basis.V_tilde.data() + (size_t)m * (size_t)D;
      for (uint32_t j = 0; j < D; j++) {
        const int32_t v = row[j];
        if (v) w[j] = w[j] + gm * blk::from_i64((int64_t)v);
      }
    }
  } else {
    BLK_REQUIRE(basis.repr_kind == MI_TAP_REPR_SPARSE_INDICES, "MI_LINEAR_TAP: invalid repr_kind");
    BLK_REQUIRE(basis.indices.size() == (size_t)R, "MI_LINEAR_TAP: indices size mismatch");
    for (uint32_t m = 0; m < R; m++) {
      const uint32_t idx = basis.indices[m];
      BLK_REQUIRE(idx < D, "MI_LINEAR_TAP: sparse index >= site_dim");
      BLK_REQUIRE(m == 0 || idx > basis.indices[m - 1], "MI_LINEAR_TAP: sparse indices must be strictly increasing");
      w[idx] = gamma_pow[m];
    }
  }
  return w;
}

// Computes exact integer coordinates C[t * rows + m] from wire_td[t * site_dim + j]:
//   - DENSE:          C[t * R + m] = sum_{j=0}^{D-1} V_tilde[m * D + j] * wire_td[t * D + j]
//   - SPARSE_INDICES: C[t * R + m] = wire_td[t * D + indices[m]]
inline std::vector<int64_t> mi_tap_compute_coords(const MITapBasis &basis, const int32_t *wire_td, uint32_t T) {
  const uint32_t D = basis.site_dim;
  const uint32_t R = basis.rows;
  BLK_REQUIRE(D >= 1 && D <= MI_TAP_MAX_DIM && T >= 2 && T <= MI_TAP_MAX_T && R >= 1 && R <= MI_TAP_MAX_ROWS,
              "MI_LINEAR_TAP: invalid compute_coords shape");
  std::vector<int64_t> C((size_t)T * (size_t)R, 0);
  if (basis.repr_kind == MI_TAP_REPR_DENSE) {
    BLK_REQUIRE(basis.V_tilde.size() == (size_t)R * (size_t)D, "MI_LINEAR_TAP: V_tilde size mismatch");
    for (uint32_t t = 0; t < T; t++) {
      const int32_t *wt = wire_td + (size_t)t * (size_t)D;
      int64_t *ct = C.data() + (size_t)t * (size_t)R;
      for (uint32_t m = 0; m < R; m++) {
        const int32_t *vm = basis.V_tilde.data() + (size_t)m * (size_t)D;
        int64_t acc = 0;
        for (uint32_t j = 0; j < D; j++) acc += (int64_t)vm[j] * (int64_t)wt[j];
        ct[m] = acc;
      }
    }
  } else {
    BLK_REQUIRE(basis.repr_kind == MI_TAP_REPR_SPARSE_INDICES, "MI_LINEAR_TAP: invalid repr_kind");
    BLK_REQUIRE(basis.indices.size() == (size_t)R, "MI_LINEAR_TAP: indices size mismatch");
    for (uint32_t t = 0; t < T; t++) {
      const int32_t *wt = wire_td + (size_t)t * (size_t)D;
      int64_t *ct = C.data() + (size_t)t * (size_t)R;
      for (uint32_t m = 0; m < R; m++) {
        const uint32_t idx = basis.indices[m];
        BLK_REQUIRE(idx < D, "MI_LINEAR_TAP: sparse index >= site_dim");
        ct[m] = (int64_t)wt[idx];
      }
    }
  }
  return C;
}

// Computes folded public RHS y_pub in E at random token challenge point zt_msb:
//   y_pub = sum_{m=0}^{rows-1} gamma^m * sum_{t=0}^{T-1} eq(zt_msb, t) * blk::from_i64(C[t * rows + m]).
inline E mi_tap_fold_rhs(const MITapSlot &slot, const E &gamma, const std::vector<E> &zt_msb) {
  BLK_REQUIRE(slot.active, "MI_LINEAR_TAP: fold_rhs requires active slot");
  const uint32_t T = slot.T;
  const uint32_t R = slot.basis.rows;
  BLK_REQUIRE(T >= 2 && T <= MI_TAP_MAX_T && R >= 1 && R <= MI_TAP_MAX_ROWS, "MI_LINEAR_TAP: invalid fold_rhs shape");
  BLK_REQUIRE(slot.C.size() == (size_t)T * (size_t)R, "MI_LINEAR_TAP: slot C size mismatch");
  const std::vector<E> eq_t = mi_eq_table_msb(zt_msb);
  BLK_REQUIRE(eq_t.size() == (size_t)T, "MI_LINEAR_TAP: eq_t size != slot T");
  std::vector<E> gamma_pow(R, E::one());
  for (uint32_t m = 1; m < R; m++) gamma_pow[m] = gamma_pow[m - 1] * gamma;
  E y_pub = E::zero();
  for (uint32_t m = 0; m < R; m++) {
    E c_at_zt = E::zero();
    for (uint32_t t = 0; t < T; t++) {
      const int64_t c = slot.C[(size_t)t * (size_t)R + (size_t)m];
      if (c) c_at_zt = c_at_zt + eq_t[t] * blk::from_i64(c);
    }
    y_pub = y_pub + gamma_pow[m] * c_at_zt;
  }
  return y_pub;
}

// Verifier-safe MI_LINEAR_TAP claim builder: requires BoundMIRequest so the verifier cannot derive
// gamma_s, folded weights w, or folded RHS y_pub without having bound the MI_LINEAR_TAP config
// and coordinates into requestH first.
inline void mi_tap_build_slot_claim(const BoundMIRequest &bound, uint32_t slot_s, const std::vector<E> &zt_msb,
                                    E &out_gamma, std::vector<E> &out_w, E &out_y_pub) {
  const MIRequestConfig &cfg = bound.cfg();
  BLK_REQUIRE(slot_s < cfg.tap_slots_policy && slot_s < cfg.tap_slots.size(),
              "MI_LINEAR_TAP: slot index out of range");
  const MITapSlot &slot = cfg.tap_slots[slot_s];
  BLK_REQUIRE(slot.active, "MI_LINEAR_TAP: build_slot_claim requested for inactive slot");
  out_gamma = mi_derive_tap_gamma(bound.req_digest(), slot_s);
  out_w = mi_tap_fold_weights(slot.basis, out_gamma);
  out_y_pub = mi_tap_fold_rhs(slot, out_gamma, zt_msb);
}

// ---- MI_STEER GoldilocksE rank-1 residual delta evaluation ----

// Evaluates rank-1 steering delta Delta[t, j] = w[t] * u[j] at (zt_msb, ew):
//   Delta_eval = (sum_{t=0}^{T-1} eq(zt_msb, t) * w[t]) * (sum_j ew[j] * u[j]).
inline E mi_steer_eval_delta_E(const MISteerSpec &spec, const std::vector<int64_t> &w, const std::vector<E> &zt_msb,
                               const std::vector<E> &ew) {
  const std::vector<E> eq_t = mi_eq_table_msb(zt_msb);
  BLK_REQUIRE(eq_t.size() == w.size(), "MI_STEER: eq_t size != w size");
  BLK_REQUIRE(ew.size() == (size_t)spec.dim, "MI_STEER: ew size != spec.dim");
  E w_time = E::zero();
  for (size_t t = 0; t < w.size(); t++) {
    if (w[t] != 0) w_time = w_time + eq_t[t] * blk::from_i64(w[t]);
  }
  if (w_time == E::zero()) return E::zero();
  E u_feat = E::zero();
  if (spec.repr_kind == MI_STEER_REPR_DENSE) {
    BLK_REQUIRE(spec.u.size() == (size_t)spec.dim, "MI_STEER: DENSE u size mismatch");
    for (uint32_t j = 0; j < spec.dim; j++) {
      if (spec.u[j] != 0) u_feat = u_feat + ew[j] * blk::from_i64((int64_t)spec.u[j]);
    }
  } else {
    BLK_REQUIRE(spec.repr_kind == MI_STEER_REPR_SPARSE_INDICES, "MI_STEER: invalid repr_kind");
    BLK_REQUIRE(spec.indices.size() == (size_t)spec.nnz && spec.values.size() == (size_t)spec.nnz,
                "MI_STEER: SPARSE_INDICES payload size mismatch");
    for (uint32_t i = 0; i < spec.nnz; i++) {
      const uint32_t idx = spec.indices[i];
      BLK_REQUIRE(idx < spec.dim, "MI_STEER: sparse index >= dim");
      if (spec.values[i] != 0) u_feat = u_feat + ew[idx] * blk::from_i64((int64_t)spec.values[i]);
    }
  }
  return w_time * u_feat;
}

// Verifier-safe total MI_STEER delta evaluation across all active steer slots matching (layer, write_site_id).
inline E mi_steer_eval_site_delta_E(const BoundMIRequest &bound, uint32_t layer, uint32_t write_site_id, uint32_t T,
                                    uint32_t req_r, uint32_t req_e, const std::vector<E> &zt_msb,
                                    const std::vector<E> &ew) {
  const MIRequestConfig &cfg = bound.cfg();
  if (cfg.steer_slots_policy == 0) return E::zero();
  E total = E::zero();
  for (unsigned s = 0; s < cfg.steer_slots_policy; s++) {
    if (s >= cfg.steer_slots.size() || !cfg.steer_slots[s].active) continue;
    const MISteerSpec &sp = cfg.steer_slots[s].spec;
    if (sp.layer != layer || sp.write_site_id != write_site_id) continue;
    const std::vector<int64_t> w = mi_steer_eval_gates(sp, cfg.tap_slots, T, req_r, req_e);
    total = total + mi_steer_eval_delta_E(sp, w, zt_msb, ew);
  }
  return total;
}

// Builds MI's single closing ReqEquation (used identically by prover and verifier).
//   psc_point: nv = log_slots + lt + 6 challenges (MSB-first: first log_slots+lt are row bits, last 6 are col bits)
//   psc_beta:  challenge of Y round (nonzero)
//   psc_form:  hp_form(vars, challenges) of length 2*nv + 3 (weights on masks[0 .. 2*nv + 2])
//   psc_row_target: last - eps * (end_val * (end_val - 1))
//   psc_end_val: shown masked value B(psc_point) + psc_beta * mask[2*nv + 3]
//   theta: batching challenge from R_BAT_SIGMA (2 + bank_size claims)
inline ReqEquation mi_build_link_equation(size_t mi_link, unsigned lt, u64 r, u64 e, const MIRequestConfig &cfg,
                                          const std::vector<E> &psc_point, const E &psc_beta,
                                          const std::vector<E> &psc_form, const E &psc_row_target,
                                          const E &psc_end_val, const E &theta) {
  const unsigned log_slots = cfg.log_slots;
  const unsigned row_bits = log_slots + lt;
  const size_t n_masks = mi_mask_count(lt, log_slots);
  BLK_REQUIRE(lt >= 1 && lt <= MI_MAX_LT, "MI: invalid lt (T must be in [2, 256])");
  const size_t T = size_t(1) << lt;
  const size_t total_rows = size_t(cfg.bank_size) * T;
  BLK_REQUIRE(r < e && e <= (u64)T, "MI: invalid reply range r < e <= T");
  BLK_REQUIRE(psc_point.size() == size_t(mi_nv(lt, log_slots)), "MI: psc_point length");
  BLK_REQUIRE(psc_form.size() + 1 == n_masks, "MI: psc_form length");

  ReqEquation eq;
  eq.on_masks.assign(n_masks, E::zero());

  // Claim 0 (weight 1): (U)  <psc_form, masks[0..n_masks-2]> = psc_row_target
  for (size_t i = 0; i < psc_form.size(); i++) eq.on_masks[i] = psc_form[i];
  eq.target = psc_row_target;

  // Claim 1 (weight theta): (E_0)  B(psc_point) + psc_beta * mask[n_masks-1] = psc_end_val
  {
    std::vector<E> pt_r(psc_point.begin(), psc_point.begin() + row_bits);
    std::vector<E> pt_c(psc_point.begin() + row_bits, psc_point.end());
    ReqTerm t;
    t.born = mi_link;
    t.array = "B";
    t.scale = theta;
    t.on_rows = mi_eq_msb_weights(pt_r);
    t.on_columns = mi_eq_msb_weights(pt_c);
    eq.terms.push_back(std::move(t));
    eq.on_masks[n_masks - 1] = eq.on_masks[n_masks - 1] + theta * psc_beta;
    eq.target = eq.target + theta * psc_end_val;
  }

  // Claims 2 + p (weight theta^(2 + p), p = 0 .. bank_size - 1):
  // If slot p is active and check_mean:
  //   sum_{k=0}^{45} 2^k B_mean_p(k) - sum_{t=r}^{e-1} sum_{k=0}^{K_reply-1} 2^k B(p*T + t, k)
  //     = (e - r) * (tau_mean_p - C_tok_p)
  E th_pow = theta * theta;
  for (unsigned p = 0; p < cfg.bank_size; p++) {
    if (p < cfg.slots.size() && cfg.slots[p].active && cfg.slots[p].check_mean) {
      const MISlot &slot = cfg.slots[p];
      const u64 row0 = (u64)p * (u64)T;
      const unsigned K_reply = slot.check_max ? MI_TOK_BITS : MI_PROMPT_BITS;
      const int64_t C_tok = slot.check_max ? slot.tau_max : MI_OFF;

      // Mean slack low 23 bits: row p*T + 0, cols 38..60
      {
        auto col_w = std::make_shared<std::vector<E>>(MI_COLS, E::zero());
        for (unsigned k = 0; k < MI_MEAN_HALF_BITS; k++) (*col_w)[MI_MEAN_COL0 + k] = mi_from_u64(1ull << k);
        ReqTerm t;
        t.born = mi_link;
        t.array = "B";
        t.scale = th_pow;
        t.on_rows = mi_point_weights(row0, row_bits);
        t.on_columns = IndexWeights::written(std::move(col_w));
        eq.terms.push_back(std::move(t));
      }
      // Mean slack high 23 bits: row p*T + 1, cols 38..60
      {
        auto col_w = std::make_shared<std::vector<E>>(MI_COLS, E::zero());
        for (unsigned k = 0; k < MI_MEAN_HALF_BITS; k++)
          (*col_w)[MI_MEAN_COL0 + k] = mi_from_u64(1ull << (MI_MEAN_HALF_BITS + k));
        ReqTerm t;
        t.born = mi_link;
        t.array = "B";
        t.scale = th_pow;
        t.on_rows = mi_point_weights(row0 + 1, row_bits);
        t.on_columns = IndexWeights::written(std::move(col_w));
        eq.terms.push_back(std::move(t));
      }
      // - sum_{t=r}^{e-1} sum_{k=0}^{K_reply-1} 2^k B(p*T + t, k)
      {
        auto reply_rows = std::make_shared<std::vector<E>>(total_rows, E::zero());
        for (u64 t = r; t < e && t < T; t++) (*reply_rows)[(size_t)(row0 + t)] = E::one();
        const E neg_th = E::zero() - th_pow;
        for (unsigned k = 0; k < K_reply; k++) {
          ReqTerm t;
          t.born = mi_link;
          t.array = "B";
          t.scale = neg_th * mi_from_u64(1ull << k);
          t.on_rows = IndexWeights::written(reply_rows);
          t.on_columns = mi_point_weights(k, MI_LOG_COLS);
          eq.terms.push_back(std::move(t));
        }
      }
      // RHS: (e - r) * (tau_mean - C_tok)
      const int64_t diff = slot.tau_mean - C_tok;
      const E rhs = mi_from_u64(e - r) * mi_from_i64(diff);
      eq.target = eq.target + th_pow * rhs;
    }
    th_pow = th_pow * theta;
  }

  return eq;
}

namespace prover_detail {

// Builds the 1 or 2 ReqTerms on foreign array MI:B (and RHS sum_t eq(zt, t) C_t)
// for a single active slot `slot_p` in G_g's linear claim tying U3[ad@zt] to slice `slot_p` of MI:B.
// Prover-only helper (called from layer_prove.cuh after chain_begin_request has bound mi_cfg).
inline void mi_build_g_tie_terms_slot_prover(size_t mi_link, unsigned lt, unsigned log_slots, unsigned slot_p, u64 r,
                                             u64 e, const MISlot &slot, const std::vector<E> &zt_msb,
                                             const E &kappa_mi, std::vector<ReqTerm> &out_terms, E &out_rhs) {
  BLK_REQUIRE(lt >= 1 && lt <= MI_MAX_LT, "MI: invalid lt (T must be in [2, 256])");
  const size_t T = size_t(1) << lt;
  BLK_REQUIRE(r < e && e <= (u64)T, "MI: invalid reply range r < e <= T");
  const size_t total_rows = (size_t(1) << log_slots) * T;
  const size_t row0 = (size_t)slot_p * T;
  const std::vector<E> eq_t = mi_eq_table_msb(zt_msb);
  const unsigned K_common = slot.check_max ? MI_TOK_BITS : MI_PROMPT_BITS;

  // Term 1: slice slot_p, all tokens t, cols 0 .. K_common - 1, weight kappa_mi * eq(zt, t) * 2^k
  {
    auto col_w = std::make_shared<std::vector<E>>(MI_COLS, E::zero());
    for (unsigned k = 0; k < K_common; k++) (*col_w)[k] = mi_from_u64(1ull << k);
    ReqTerm t;
    t.born = mi_link;
    t.array = "B";
    t.scale = kappa_mi;
    t.on_rows = mi_slice_eq_msb_weights(log_slots, slot_p, zt_msb);
    t.on_columns = IndexWeights::written(std::move(col_w));
    out_terms.push_back(std::move(t));
  }

  // Term 2 (only when check_max): prompt/non-reply rows t not in [r, e), col 37, weight kappa_mi * eq(zt, t) * 2^37
  if (slot.check_max) {
    auto prompt_rows = std::make_shared<std::vector<E>>(total_rows, E::zero());
    for (size_t t = 0; t < T; t++)
      if (t < r || t >= e) (*prompt_rows)[row0 + t] = eq_t[t];
    ReqTerm t;
    t.born = mi_link;
    t.array = "B";
    t.scale = kappa_mi * mi_from_u64(1ull << MI_TOK_BITS);
    t.on_rows = IndexWeights::written(std::move(prompt_rows));
    t.on_columns = mi_point_weights(MI_TOK_BITS, MI_LOG_COLS);
    out_terms.push_back(std::move(t));
  }

  // RHS = sum_{t=0}^{T-1} eq(zt, t) * C_t
  E rhs = E::zero();
  const E c_reply = mi_from_i64(slot.check_max ? slot.tau_max : MI_OFF);
  const E c_other = mi_from_i64(MI_OFF);
  for (size_t t = 0; t < T; t++) {
    const bool in_reply = (t >= r && t < e);
    rhs = rhs + eq_t[t] * (in_reply ? c_reply : c_other);
  }
  out_rhs = rhs;
}

}  // namespace prover_detail

// Verifier-safe entry point: requires a BoundMIRequest so the verifier cannot even compile a call
// that reads MI directions/layers/thresholds into G_g's tie equation without binding them first.
inline void mi_build_g_tie_terms_slot(size_t mi_link, unsigned lt, unsigned slot_p, u64 r, u64 e,
                                      const BoundMIRequest &bound, const std::vector<E> &zt_msb, const E &kappa_mi,
                                      std::vector<ReqTerm> &out_terms, E &out_rhs) {
  const MIRequestConfig &cfg = bound.cfg();
  BLK_REQUIRE(slot_p < cfg.bank_size && slot_p < cfg.slots.size(), "MI: slot index out of range");
  BLK_REQUIRE(cfg.slots[slot_p].active, "MI: tie terms requested for inactive slot");
  prover_detail::mi_build_g_tie_terms_slot_prover(mi_link, lt, cfg.log_slots, slot_p, r, e, cfg.slots[slot_p], zt_msb,
                                                  kappa_mi, out_terms, out_rhs);
}

// ---- Host verifier for link MI / MI_BANK (runs on blk::VerifierRounds directly) ----

template <class Ch>
bool mi_verify_link(Ch &ch, size_t mi_link, unsigned lt, u64 r, u64 e, const BoundMIRequest &bound,
                    ReqEquation &out_eq) {
  if (lt < 1 || lt > MI_MAX_LT) return false;
  const u64 T = u64(1) << lt;
  if (r >= e || e > T) return false;
  const MIRequestConfig &cfg = bound.cfg();
  const unsigned log_slots = cfg.log_slots;
  const unsigned nv = mi_nv(lt, log_slots);
  // 1. Draw booleanity zero-check point z[0..nv-1]
  std::vector<E> z(nv);
  {
    auto draw = ch.close_algebraic(R_ZERO);
    for (unsigned j = 0; j < nv; j++) z[j] = draw.draw();
  }
  // 2. PSC variables: nv equality weights (d = 3) + 1 Y weight (at_zero, d = 3)
  std::vector<Weight<E>> vars;
  vars.reserve(nv + 1);
  for (unsigned j = 0; j < nv; j++) vars.push_back(Weight<E>::equality(z[j], 3));
  vars.push_back(Weight<E>::at_zero(3));

  E mu;
  if (!ch.recv_hiding_sum(mu)) return false;
  const E eps = ch.close_epsilon(R_PSC_EPSILON);
  E running = mu;  // target is 0, so mu + eps * 0 = mu

  std::vector<E> challenges;
  challenges.reserve(nv + 1);
  for (size_t j = 0; j < vars.size(); j++) {
    std::vector<E> q(vars[j].d, E::zero());
    for (unsigned t = 0; t < vars[j].d; t++)
      if (t != vars[j].fixed && !ch.recv(q[t])) return false;
    vars[j].complete(q, running);
    auto draw = ch.close_algebraic(j < nv ? R_PSC_ROUND : R_PSC_Y);
    challenges.push_back(j < nv ? draw.draw() : draw.draw_nonzero());
    running = poly_at(q, challenges.back());
  }
  E end_val;
  if (!ch.recv(end_val)) return false;
  ch.close_empty(R_PSC_VALUES);

  const std::vector<E> psc_point(challenges.begin(), challenges.begin() + nv);
  const E psc_beta = challenges[nv];
  const std::vector<E> psc_form = hp_form(vars, challenges);
  const E s0 = end_val * (end_val - E::one());
  const E psc_row_target = running - eps * s0;

  // 3. Batching challenge theta for the (2 + bank_size) claims
  E theta;
  {
    auto draw = ch.close_algebraic(R_BAT_SIGMA);
    draw.require_rows(2 + cfg.bank_size);
    theta = draw.draw();
  }
  if (!ch.ok()) return false;

  out_eq = mi_build_link_equation(mi_link, lt, r, e, cfg, psc_point, psc_beta, psc_form, psc_row_target, end_val, theta);
  return true;
}

// ---- Host prover for link MI / MI_BANK (runs on blk::ProverRounds directly, ~2-8 ms on CPU) ----

// Fills one slot's T * 64 byte slice of B from per-token scores s_t[0..T-1] and checks thresholds.
// Returns true if honest (all enabled thresholds pass), false if a threshold was exceeded.
inline bool mi_fill_slot_witness(unsigned lt, u64 r, u64 e, const MISlot &slot, const std::vector<int64_t> &s_t,
                                 u8 *B_slice, int64_t &out_max_score, int64_t &out_sum_score) {
  if (lt < 1 || lt > MI_MAX_LT) return false;
  const size_t T = size_t(1) << lt;
  std::memset(B_slice, 0, T * MI_COLS);
  out_max_score = 0;
  out_sum_score = 0;
  if (r >= e || e > (u64)T) return false;
  if (!slot.active) return true;
  if (s_t.size() < T) return false;

  bool ok = true;
  int64_t max_s = INT64_MIN;
  int64_t sum_s = 0;
  for (size_t t = 0; t < T; t++) {
    const bool in_reply = (t >= r && t < e);
    if (in_reply) {
      if (s_t[t] > max_s) max_s = s_t[t];
      sum_s += s_t[t];
    }
    const bool tight = slot.check_max && in_reply;
    const int64_t C_t = tight ? slot.tau_max : MI_OFF;
    const unsigned nbits = tight ? MI_TOK_BITS : MI_PROMPT_BITS;
    const int64_t d_t = C_t - s_t[t];
    if (d_t < 0 || (uint64_t)d_t >= (1ull << nbits)) {
      ok = false;
      // Leave zeros in row t (used only when force_prove tests soundness)
    } else {
      const uint64_t u = (uint64_t)d_t;
      for (unsigned k = 0; k < nbits; k++) B_slice[t * MI_COLS + k] = (u8)((u >> k) & 1ull);
    }
  }
  out_max_score = max_s;
  out_sum_score = sum_s;

  if (slot.check_mean) {
    const int64_t delta = (int64_t)(e - r) * slot.tau_mean - sum_s;
    if (delta < 0 || (uint64_t)delta >= (1ull << MI_MEAN_BITS)) {
      ok = false;
    } else {
      const uint64_t u = (uint64_t)delta;
      for (unsigned k = 0; k < MI_MEAN_HALF_BITS; k++) {
        B_slice[0 * MI_COLS + MI_MEAN_COL0 + k] = (u8)((u >> k) & 1ull);
        B_slice[1 * MI_COLS + MI_MEAN_COL0 + k] = (u8)((u >> (MI_MEAN_HALF_BITS + k)) & 1ull);
      }
    }
  }
  return ok;
}

template <class Ch>
ReqEquation mi_prove_link(Ch &ch, size_t mi_link, unsigned lt, u64 r, u64 e, const MIRequestConfig &cfg,
                          const std::vector<u8> &B_bytes, const std::vector<E> &masks) {
  const unsigned log_slots = cfg.log_slots;
  const unsigned nv = mi_nv(lt, log_slots);
  const size_t n_masks = mi_mask_count(lt, log_slots);
  const size_t N = size_t(1) << nv;
  BLK_REQUIRE(B_bytes.size() == N && masks.size() == n_masks, "MI: prover witness/mask size");

  // 1. Draw booleanity zero-check point z[0..nv-1]
  std::vector<E> z(nv);
  {
    auto draw = ch.close_algebraic(R_ZERO);
    for (unsigned j = 0; j < nv; j++) z[j] = draw.draw();
  }

  // 2. Set up PSC weights & hiding polynomial U
  std::vector<Weight<E>> vars;
  vars.reserve(nv + 1);
  for (unsigned j = 0; j < nv; j++) vars.push_back(Weight<E>::equality(z[j], 3));
  vars.push_back(Weight<E>::at_zero(3));

  const size_t hp_n = hp_entries(vars);  // n_masks - 1
  std::vector<E> w(masks.begin(), masks.begin() + hp_n);
  const E c_end = masks[hp_n];

  HidingPolynomial<E> U(vars, w);
  const E mu = U.sum();
  ch.send_hiding_sum(mu);
  const E eps = ch.close_epsilon(R_PSC_EPSILON);

  // Precompute suffix eq tables: eq_suf[j] has size 2^(nv - 1 - j) = eq(z[j+1..nv-1], .)
  std::vector<E> cur_B(N);
  for (size_t i = 0; i < N; i++) cur_B[i] = E::from(from_u64(B_bytes[i]));

  std::vector<std::vector<E>> eq_suf(nv);
  {
    std::vector<E> t(1, E::one());
    for (int j = (int)nv - 1; j >= 0; j--) {
      eq_suf[(size_t)j] = t;
      if (j > 0) {
        const size_t half_t = t.size();
        std::vector<E> next(2 * half_t);
        const E zj = z[(size_t)j];
        for (size_t i = 0; i < half_t; i++) {
          const E hi = t[i] * zj;
          next[i] = t[i] - hi;
          next[half_t + i] = hi;
        }
        t = std::move(next);
      }
    }
  }

  E running = mu;
  std::vector<E> challenges;
  challenges.reserve(nv + 1);
  E b_gamma = E::zero();

  for (size_t j = 0; j < vars.size(); j++) {
    std::vector<E> s;
    if (j < nv) {
      const size_t half = cur_B.size() / 2;
      const std::vector<E> &ew = eq_suf[j];
      E c0 = E::zero(), c1 = E::zero(), c2 = E::zero();
      for (size_t i = 0; i < half; i++) {
        const E b0 = cur_B[i];
        const E b1 = cur_B[half + i];
        const E diff = b1 - b0;
        const E w_i = ew[i];
        c0 = c0 + w_i * (b0 * (b0 - E::one()));
        c1 = c1 + w_i * (diff * (b0 + b0 - E::one()));
        c2 = c2 + w_i * (diff * diff);
      }
      s = {c0, c1, c2};
    } else {
      b_gamma = cur_B[0];
      s = {b_gamma * (b_gamma - E::one()), c_end * (b_gamma + b_gamma - E::one()), c_end * c_end};
    }

    std::vector<E> q = U.round();
    for (size_t t = 0; t < s.size(); t++) q[t] = q[t] + eps * s[t];
    for (size_t t = 0; t < q.size(); t++)
      if (t != vars[j].fixed) ch.send(q[t]);
    auto draw = ch.close_algebraic(j < nv ? R_PSC_ROUND : R_PSC_Y);
    const E g = (j < nv ? draw.draw() : draw.draw_nonzero());
    challenges.push_back(g);
    vars[j].complete(q, running);
    running = poly_at(q, g);
    U.bind(g);
    if (j < nv) {
      const size_t half = cur_B.size() / 2;
      std::vector<E> next(half);
      for (size_t i = 0; i < half; i++) next[i] = cur_B[i] + g * (cur_B[half + i] - cur_B[i]);
      cur_B = std::move(next);
    }
  }

  const E end_val = b_gamma + challenges[nv] * c_end;
  ch.send(end_val);
  ch.close_empty(R_PSC_VALUES);

  const std::vector<E> psc_point(challenges.begin(), challenges.begin() + nv);
  const E psc_beta = challenges[nv];
  const std::vector<E> psc_form = hp_form(vars, challenges);
  const E s0 = end_val * (end_val - E::one());
  const E psc_row_target = running - eps * s0;

  // 3. Batching challenge theta
  E theta;
  {
    auto draw = ch.close_algebraic(R_BAT_SIGMA);
    draw.require_rows(2 + cfg.bank_size);
    theta = draw.draw();
  }

  return mi_build_link_equation(mi_link, lt, r, e, cfg, psc_point, psc_beta, psc_form, psc_row_target, end_val, theta);
}

}  // namespace mi
