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
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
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

struct MIRequestConfig {
  bool enabled = false;    // true when policy.txt sets mi_layer or mi_bank
  bool bank_mode = false;  // true when policy.txt sets mi_bank <P>
  int mi_layer = -1;       // from policy.txt in legacy mi_layer mode (-1 otherwise)
  unsigned bank_size = 1;  // 1 for mi_layer, P for mi_bank <P>
  unsigned log_slots = 0;  // log2(bank_size)
  bool force_prove = false;  // test-only: bypass prover early refusal to test verifier soundness
  std::vector<MISlot> slots;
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

// Canonical request binding bytes appended to requestH before Fiat-Shamir first query:
//   - Legacy mi_layer mode: 52 bytes: digest[32] || flags[4] || tau_max[8] || tau_mean[8]
//   - mi_bank <P> mode:     56 * P bytes: for each slot p in 0..P-1:
//                           digest[32] || layer[4] || flags[4] || tau_max[8] || tau_mean[8]
inline std::vector<u8> mi_binding_bytes(const MIRequestConfig &cfg) {
  auto put32 = [](std::vector<u8> &out, size_t off, uint32_t x) {
    for (int i = 0; i < 4; i++) out[off + i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  auto put64 = [](std::vector<u8> &out, size_t off, uint64_t x) {
    for (int i = 0; i < 8; i++) out[off + i] = (u8)((x >> (8 * i)) & 0xffu);
  };
  if (!cfg.bank_mode) {
    std::vector<u8> out(52, 0);
    if (!cfg.slots.empty() && cfg.slots[0].active) {
      const MISlot &s = cfg.slots[0];
      digest_to_bytes(s.dir.digest, out.data());
      const uint32_t flags = (s.check_max ? 1u : 0u) | (s.check_mean ? 2u : 0u);
      put32(out, 32, flags);
      put64(out, 36, s.check_max ? (uint64_t)s.tau_max : 0ull);
      put64(out, 44, s.check_mean ? (uint64_t)s.tau_mean : 0ull);
    }
    return out;
  }
  std::vector<u8> out(56 * (size_t)cfg.bank_size, 0);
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
  return out;
}

// Compile-time-enforced first-query binding envelope for MI request configuration (mirrors
// SealedCallInputs in cp_verify.cpp). Cannot be default-constructed or constructed directly from
// an unbound MIRequestConfig; its ONLY factory is bind_mi_request(), which validates & canonicalizes
// cfg, appends mi_binding_bytes(cfg) to requestH, and records those binding bytes for live-Binder
// cross-checking via is_bound_in(V.ch.get(x.request)).
class BoundMIRequest {
public:
  BoundMIRequest() = delete;
  BoundMIRequest(const BoundMIRequest &) = delete;
  BoundMIRequest &operator=(const BoundMIRequest &) = delete;
  BoundMIRequest(BoundMIRequest &&) = default;
  BoundMIRequest &operator=(BoundMIRequest &&) = delete;

  const MIRequestConfig &cfg() const { return cfg_; }
  const std::vector<u8> &binding_bytes() const { return binding_bytes_; }

  // Verifies that the live Binder-authenticated request statement bytes end with the exact
  // canonical MI binding bytes produced when this handle was bound.
  bool is_bound_in(const std::vector<u8> &bound_request) const {
    if (binding_bytes_.empty() || bound_request.size() < binding_bytes_.size()) return false;
    const size_t off = bound_request.size() - binding_bytes_.size();
    return std::memcmp(bound_request.data() + off, binding_bytes_.data(), binding_bytes_.size()) == 0;
  }

private:
  BoundMIRequest(MIRequestConfig cfg, std::vector<u8> binding_bytes)
      : cfg_(std::move(cfg)), binding_bytes_(std::move(binding_bytes)) {}
  friend BoundMIRequest bind_mi_request(MIRequestConfig cfg, std::string &requestH);
  MIRequestConfig cfg_;
  std::vector<u8> binding_bytes_;
};

// Validates and canonicalizes cfg (zeroing inactive slots and unused thresholds, and checking the
// 2^35 no-overflow bound on each active direction's dimension), appends mi_binding_bytes(cfg) to
// requestH, and returns a BoundMIRequest proving that first-query Fiat-Shamir binding has occurred.
inline BoundMIRequest bind_mi_request(MIRequestConfig cfg, std::string &requestH) {
  BLK_REQUIRE(cfg.enabled, "MI: bind_mi_request requires enabled config");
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
  std::vector<u8> mb = mi_binding_bytes(cfg);
  requestH.append(reinterpret_cast<const char *>(mb.data()), mb.size());
  return BoundMIRequest(std::move(cfg), std::move(mb));
}

// ---- Field & weight helpers (identical for prover and verifier) ----

inline E mi_from_i64(int64_t x) {
  if (x >= 0) return E::from(from_u64((u64)x));
  const u64 mag = (u64)(-(x + 1)) + 1ull;
  return E::from(from_u64(P - (mag % P)));
}

inline E mi_from_u64(u64 x) { return E::from(from_u64(x % P)); }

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
