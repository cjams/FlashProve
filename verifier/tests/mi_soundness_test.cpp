// Copyright 2026 Legilimen / FlashProve MI Extension
// SPDX-License-Identifier: Apache-2.0

// Adversarial CPU soundness suite & twin-reference vector generator for MI_BANK / MI_LAYER.
//
// Standalone build from FlashProve/:
//   g++ -std=c++17 -O2 -DBLK_FIELD=2 -DBLK_HASH=1 -I blocks -I prover verifier/tests/mi_soundness_test.cpp -o /tmp/mi_soundness_test
//
// Optional vector dump for independent Python verification (verifier/tests/mi_twin_ref.py):
//   /tmp/mi_soundness_test --dump-vectors /tmp/mi_vectors.json

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "chain/public.h"
#include "chain/rounds.h"
#include "chain/session.h"
#include "mi/plan_rounds.h"
#include "numbers/plan.h"

namespace {

using blk::Binder;
using blk::Digest;
using blk::E;
using blk::F;
using blk::HidingPolynomial;
using blk::IndexWeights;
using blk::P;
using blk::Plan;
using blk::Planned;
using blk::ProverRounds;
using blk::Reader;
using blk::ReqEquation;
using blk::ReqTerm;
using blk::R_BAT_SIGMA;
using blk::R_PSC_EPSILON;
using blk::R_PSC_ROUND;
using blk::R_PSC_VALUES;
using blk::R_PSC_Y;
using blk::R_ZERO;
using blk::VerifierRounds;
using blk::VerifierSession;
using blk::Weight;
using blk::Writer;
using blk::from_u64;
using blk::hp_entries;
using blk::hp_form;
using blk::poly_at;
using blk::u64;
using blk::u8;

// Deterministic PRNG for reproducible masks, challenges, activations, and directions.
struct Rng {
  u64 s = 0x9e3779b97f4a7c15ull;
  explicit Rng(u64 seed) : s(seed ? seed : 1ull) {}
  u64 next_u64() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return s;
  }
  F next_F() { return from_u64(next_u64() % P); }
  E next_E() { return E::from(next_F(), next_F(), next_F()); }
  int32_t next_i32_range(int32_t lo, int32_t hi) {
    const u64 span = (u64)((int64_t)hi - (int64_t)lo + 1);
    return (int32_t)((int64_t)lo + (int64_t)(next_u64() % span));
  }
};

// Evaluates IndexWeights on index idx (length = 2^bits or values->size()).
static std::vector<E> eval_index_weights(const IndexWeights &w, size_t len) {
  if (w.values) {
    if (w.values->size() != len) {
      fprintf(stderr, "INTERNAL ERROR: written IndexWeights length %zu != %zu\n", w.values->size(), len);
      std::abort();
    }
    return *w.values;
  }
  const size_t bits = w.lo.size();
  if ((size_t(1) << bits) != len) {
    fprintf(stderr, "INTERNAL ERROR: product IndexWeights 2^%zu != %zu\n", bits, len);
    std::abort();
  }
  std::vector<E> out(1, E::one());
  for (size_t b = 0; b < bits; b++) {
    const size_t cur = out.size();
    std::vector<E> next(2 * cur);
    for (size_t i = 0; i < cur; i++) {
      next[i] = out[i] * w.lo[b];
      next[cur + i] = out[i] * w.hi[b];
    }
    out = std::move(next);
  }
  return out;
}

// Evaluates a ReqTerm directly on a ground-truth matrix B (rows x cols of E).
static E eval_req_term(const ReqTerm &t, const std::vector<E> &B, size_t rows, size_t cols) {
  const std::vector<E> rw = eval_index_weights(t.on_rows, rows);
  const std::vector<E> cw = eval_index_weights(t.on_columns, cols);
  E acc = E::zero();
  for (size_t i = 0; i < rows; i++) {
    if (blk::is_zero(rw[i])) continue;
    E row_acc = E::zero();
    for (size_t c = 0; c < cols; c++) {
      if (!blk::is_zero(cw[c]) && !blk::is_zero(B[i * cols + c])) {
        row_acc += cw[c] * B[i * cols + c];
      }
    }
    acc += rw[i] * row_acc;
  }
  return t.scale * acc;
}

// Evaluates a ReqEquation directly on ground-truth B (rows x cols of E) and masks.
static bool check_req_equation(const ReqEquation &eq, const std::vector<E> &B, size_t rows, size_t cols,
                               const std::vector<E> &masks) {
  if (eq.on_masks.size() != masks.size()) return false;
  E lhs = E::zero();
  for (const ReqTerm &t : eq.terms) {
    if (t.array != "B") return false;
    lhs += eval_req_term(t, B, rows, cols);
  }
  for (size_t i = 0; i < masks.size(); i++) {
    lhs += eq.on_masks[i] * masks[i];
  }
  return lhs == eq.target;
}

// Prover variant that operates on an arbitrary E-valued witness matrix B_E (allows testing non-binary E forgeries
// such as B(t, 0) = p - 1, as well as optional end_val spoofing).
template <class Ch>
static void mi_prove_link_from_E(Ch &ch, unsigned lt, const mi::MIRequestConfig &cfg, const std::vector<E> &B_E,
                                 const std::vector<E> &masks, bool spoof_end_val = false, E spoof_delta = E::zero()) {
  const unsigned log_slots = cfg.log_slots;
  const unsigned nv = mi::mi_nv(lt, log_slots);
  const size_t n_masks = mi::mi_mask_count(lt, log_slots);
  const size_t N = size_t(1) << nv;
  BLK_REQUIRE(B_E.size() == N && masks.size() == n_masks, "MI test prover: size mismatch");

  std::vector<E> z(nv);
  {
    auto draw = ch.close_algebraic(R_ZERO);
    for (unsigned j = 0; j < nv; j++) z[j] = draw.draw();
  }

  std::vector<Weight<E>> vars;
  vars.reserve(nv + 1);
  for (unsigned j = 0; j < nv; j++) vars.push_back(Weight<E>::equality(z[j], 3));
  vars.push_back(Weight<E>::at_zero(3));

  const size_t hp_n = hp_entries(vars);
  std::vector<E> w(masks.begin(), masks.begin() + hp_n);
  const E c_end = masks[hp_n];

  HidingPolynomial<E> U(vars, w);
  const E mu = U.sum();
  ch.send_hiding_sum(mu);
  const E eps = ch.close_epsilon(R_PSC_EPSILON);

  std::vector<E> cur_B = B_E;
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

  E end_val = b_gamma + challenges[nv] * c_end;
  if (spoof_end_val) end_val = end_val + spoof_delta;
  ch.send(end_val);
  ch.close_empty(R_PSC_VALUES);

  {
    auto draw = ch.close_algebraic(R_BAT_SIGMA);
    draw.require_rows(2 + cfg.bank_size);
    (void)draw.draw();
  }
}

// Helper to build a synthetic MIDirection with a valid digest.
static mi::MIDirection make_dir(uint32_t layer, std::vector<int32_t> v) {
  mi::MIDirection d;
  d.layer = layer;
  d.d = (uint32_t)v.size();
  d.v = std::move(v);
  d.digest = mi::mi_compute_direction_digest(d.v);
  return d;
}

// Computes s_t[t] = sum_j v[j] * a[t * d + j] (exact int64).
static std::vector<int64_t> compute_scores(const std::vector<int32_t> &v, const std::vector<int32_t> &a, size_t T) {
  const size_t d = v.size();
  std::vector<int64_t> s(T, 0);
  for (size_t t = 0; t < T; t++) {
    int64_t acc = 0;
    for (size_t j = 0; j < d; j++) acc += (int64_t)v[j] * (int64_t)a[t * d + j];
    s[t] = acc;
  }
  return s;
}

// Captured Link 0 transcript parameters for JSON vector dump.
struct Link0Dump {
  std::vector<E> psc_point;
  E psc_beta = E::zero();
  std::vector<E> psc_form;
  E psc_row_target = E::zero();
  E psc_end_val = E::zero();
  E theta = E::zero();
  std::vector<E> masks;
};

// Re-runs the verifier channel to extract Link 0's exact transcript quantities for JSON export.
static bool extract_link0_dump(const Planned &plan, const std::vector<u8> &binding_bytes, const std::vector<u8> &proof,
                               unsigned lt, const mi::MIRequestConfig &cfg, const std::vector<E> &masks,
                               Link0Dump &out) {
  Reader reader(proof.data(), proof.size());
  Binder binder(0x4d490001ull, plan);
  (void)binder.configuration(Digest{});
  (void)binder.statement("mi_request", binding_bytes);
  VerifierSession session;
  VerifierRounds ch(binder, reader, session);

  const unsigned log_slots = cfg.log_slots;
  const unsigned nv = mi::mi_nv(lt, log_slots);
  std::vector<E> z(nv);
  {
    auto draw = ch.close_algebraic(R_ZERO);
    for (unsigned j = 0; j < nv; j++) z[j] = draw.draw();
  }
  std::vector<Weight<E>> vars;
  vars.reserve(nv + 1);
  for (unsigned j = 0; j < nv; j++) vars.push_back(Weight<E>::equality(z[j], 3));
  vars.push_back(Weight<E>::at_zero(3));

  E mu;
  if (!ch.recv_hiding_sum(mu)) return false;
  const E eps = ch.close_epsilon(R_PSC_EPSILON);
  E running = mu;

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

  out.psc_point.assign(challenges.begin(), challenges.begin() + nv);
  out.psc_beta = challenges[nv];
  out.psc_form = hp_form(vars, challenges);
  const E s0 = end_val * (end_val - E::one());
  out.psc_row_target = running - eps * s0;
  out.psc_end_val = end_val;

  {
    auto draw = ch.close_algebraic(R_BAT_SIGMA);
    draw.require_rows(2 + cfg.bank_size);
    out.theta = draw.draw();
  }
  out.masks = masks;
  return ch.finish() && session.accepted();
}

struct TestVector {
  std::string name;
  std::string category;
  bool expect_pass = true;
  unsigned lt = 0;
  u64 r = 0, e = 0;
  mi::MIRequestConfig verifier_cfg;
  std::vector<u8> prover_binding;
  std::vector<u8> verifier_binding;
  std::vector<std::vector<int64_t>> verifier_scores;  // per slot
  std::vector<E> B_E;                                 // (bank_size * T) * 64
  std::vector<E> zt_msb;                              // lt elements
  Link0Dump link0;
  bool link0_ok = false;
  bool g_tie_ok = false;
  bool overall_ok = false;
};

struct RunOutcome {
  bool channel_ok = false;
  bool link0_eq_ok = false;
  bool g_tie_ok = false;
  bool overall_ok = false;
};

struct Scenario {
  std::string name;
  std::string category;
  bool expect_pass = true;
  unsigned lt = 3;  // T = 8 by default
  u64 r = 2, e = 6;
  mi::MIRequestConfig prover_cfg;
  mi::MIRequestConfig verifier_cfg;
  // Ground-truth activations per slot (flattened T x d)
  std::vector<std::vector<int32_t>> acts;
  // Optional overrides for malicious prover testing
  bool use_custom_B_E = false;
  std::vector<E> custom_B_E;
  bool tamper_committed_B_E = false;  // prover proves on B_prove, verifier checks against committed B_commit
  std::vector<E> committed_B_E;
  bool spoof_end_val = false;
  E spoof_delta = E::zero();
  u64 seed = 1;
};

static RunOutcome run_scenario(const Scenario &sc, std::vector<TestVector> *dump_out) {
  const size_t T = size_t(1) << sc.lt;
  const unsigned bank_size = sc.prover_cfg.bank_size;
  const unsigned log_slots = sc.prover_cfg.log_slots;
  const size_t total_rows = size_t(bank_size) * T;
  const size_t total_cells = total_rows * mi::MI_COLS;
  const size_t n_masks = mi::mi_mask_count(sc.lt, log_slots);

  Rng rng(sc.seed);
  std::vector<E> masks(n_masks);
  for (E &m : masks) m = rng.next_E();

  // Build B witness from prover_cfg + acts unless overridden.
  std::vector<u8> B_bytes(total_cells, 0);
  std::vector<E> B_prove_E(total_cells, E::zero());
  if (!sc.use_custom_B_E) {
    for (unsigned p = 0; p < bank_size; p++) {
      if (p >= sc.prover_cfg.slots.size() || !sc.prover_cfg.slots[p].active) continue;
      const auto scores = compute_scores(sc.prover_cfg.slots[p].dir.v, sc.acts[p], T);
      int64_t max_s = 0, sum_s = 0;
      (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, sc.prover_cfg.slots[p], scores,
                                     B_bytes.data() + (size_t)p * T * mi::MI_COLS, max_s, sum_s);
    }
    for (size_t i = 0; i < total_cells; i++) B_prove_E[i] = E::from(from_u64(B_bytes[i]));
  } else {
    B_prove_E = sc.custom_B_E;
  }

  const std::vector<E> &B_committed_E = sc.tamper_committed_B_E ? sc.committed_B_E : B_prove_E;

  // Plan for Link 0 (MI / MI_BANK).
  Plan plan_p(blk::setting_goldilocks());
  mi::plan_mi(plan_p, sc.lt, 0, bank_size);
  const Planned planned_p = plan_p.finish();

  Plan plan_v(blk::setting_goldilocks());
  mi::plan_mi(plan_v, sc.lt, 0, sc.verifier_cfg.bank_size);
  const Planned planned_v = plan_v.finish();

  const std::vector<u8> prover_bind = mi::mi_binding_bytes(sc.prover_cfg);
  std::string verifier_requestH;
  const mi::BoundMIRequest bound_v = mi::bind_mi_request(sc.verifier_cfg, verifier_requestH);
  const std::vector<u8> verifier_bind(verifier_requestH.begin(), verifier_requestH.end());

  // Run ProverRounds.
  Writer proof_writer;
  {
    Binder binder(0x4d490001ull, planned_p);
    (void)binder.configuration(Digest{});
    (void)binder.statement("mi_request", prover_bind);
    ProverRounds ch(binder, Digest{}, proof_writer);
    if (!sc.use_custom_B_E && !sc.spoof_end_val) {
      (void)mi::mi_prove_link(ch, /*mi_link=*/0, sc.lt, sc.r, sc.e, sc.prover_cfg, B_bytes, masks);
    } else {
      mi_prove_link_from_E(ch, sc.lt, sc.prover_cfg, B_prove_E, masks, sc.spoof_end_val, sc.spoof_delta);
    }
    ch.finish();
  }
  const std::vector<u8> proof = proof_writer.bytes();

  // Run VerifierRounds (enforced at compile time via BoundMIRequest).
  RunOutcome res;
  ReqEquation eq;
  {
    Reader reader(proof.data(), proof.size());
    Binder binder(0x4d490001ull, planned_v);
    (void)binder.configuration(Digest{});
    (void)binder.statement("mi_request", verifier_bind);
    VerifierSession session;
    VerifierRounds ch(binder, reader, session);
    const bool ok_link = mi::mi_verify_link(ch, /*mi_link=*/0, sc.lt, sc.r, sc.e, bound_v, eq);
    const bool ok_fin = ch.finish();
    res.channel_ok = ok_link && ok_fin && session.accepted();
  }

  // Evaluate Link 0 ReqEquation directly on committed B and masks.
  if (res.channel_ok) {
    res.link0_eq_ok = check_req_equation(eq, B_committed_E, total_rows, mi::MI_COLS, masks);
  }

  // Evaluate G_g cross-link tie equations directly on committed B and ground-truth activations `acts`.
  std::vector<E> zt_msb(sc.lt);
  for (unsigned q = 0; q < sc.lt; q++) zt_msb[q] = rng.next_E();
  const std::vector<E> eq_t = mi::mi_eq_table_msb(zt_msb);

  std::vector<std::vector<int64_t>> verifier_scores(bound_v.cfg().bank_size);
  res.g_tie_ok = true;
  for (unsigned p = 0; p < bound_v.cfg().bank_size; p++) {
    if (p >= bound_v.cfg().slots.size() || !bound_v.cfg().slots[p].active) continue;
    const mi::MISlot &slot = bound_v.cfg().slots[p];
    // Compute ground-truth scores using verifier's direction v and committed activations a.
    verifier_scores[p] = compute_scores(slot.dir.v, sc.acts[p], T);

    // U3[ad@zt] dot v = sum_{j=0}^{d-1} v_j * (sum_{t=0}^{T-1} eq(zt, t) * a_{t, j})
    const size_t d = slot.dir.v.size();
    E u3_dot_v = E::zero();
    for (size_t j = 0; j < d; j++) {
      const int64_t vj = slot.dir.v[j];
      if (!vj) continue;
      E ad_zt_j = E::zero();
      for (size_t t = 0; t < T; t++) {
        ad_zt_j += eq_t[t] * mi::mi_from_i64(sc.acts[p][t * d + j]);
      }
      u3_dot_v += mi::mi_from_i64(vj) * ad_zt_j;
    }

    // Build G_g tie terms on MI:B via verifier-safe BoundMIRequest overload.
    const E kappa = rng.next_E();
    std::vector<ReqTerm> terms;
    E rhs = E::zero();
    mi::mi_build_g_tie_terms_slot(/*mi_link=*/0, sc.lt, p, sc.r, sc.e, bound_v, zt_msb, kappa, terms, rhs);

    E b_eval = E::zero();
    for (const ReqTerm &rt : terms) {
      b_eval += eval_req_term(rt, B_committed_E, total_rows, mi::MI_COLS);
    }

    // G_g checks: kappa * (u3_dot_v - rhs) + b_eval == 0  <=>  kappa * u3_dot_v + b_eval == kappa * rhs
    if (kappa * u3_dot_v + b_eval != kappa * rhs) {
      res.g_tie_ok = false;
    }
  }

  res.overall_ok = res.channel_ok && res.link0_eq_ok && res.g_tie_ok;

  if (dump_out) {
    TestVector tv;
    tv.name = sc.name;
    tv.category = sc.category;
    tv.expect_pass = sc.expect_pass;
    tv.lt = sc.lt;
    tv.r = sc.r;
    tv.e = sc.e;
    tv.verifier_cfg = sc.verifier_cfg;
    tv.prover_binding = prover_bind;
    tv.verifier_binding = verifier_bind;
    tv.verifier_scores = verifier_scores;
    tv.B_E = B_committed_E;
    tv.zt_msb = zt_msb;
    (void)extract_link0_dump(planned_v, verifier_bind, proof, sc.lt, sc.verifier_cfg, masks, tv.link0);
    tv.link0_ok = res.channel_ok && res.link0_eq_ok;
    tv.g_tie_ok = res.g_tie_ok;
    tv.overall_ok = res.overall_ok;
    dump_out->push_back(std::move(tv));
  }
  return res;
}

// Helper: build an activation matrix a (T x d) that achieves exact target scores s_target[t]
// for a given direction v where v[0] = 1 (or using simple linear construction).
static std::pair<std::vector<int32_t>, std::vector<int32_t>> make_exact_score_pair(
    const std::vector<int64_t> &target_scores, size_t d) {
  // Use v[0] = 1000, v[1] = 1, and v[2..] = 0 (or more components if |score| > 2047*1000)
  // Actually: decompose any target score s (with |s| <= 4095*2047*d) into sum_j v[j] * a[t, j]
  // with |v[j]| <= 4095 and |a[t, j]| <= 2047.
  const size_t T = target_scores.size();
  std::vector<int32_t> v(d, 0);
  // Set v[0] = 1, and v[1..d-1] = 4095 so we can represent any score up to (d-1)*4095*2047 + 2047.
  v[0] = 1;
  for (size_t j = 1; j < d; j++) v[j] = 4095;
  std::vector<int32_t> a(T * d, 0);
  for (size_t t = 0; t < T; t++) {
    int64_t rem = target_scores[t];
    for (size_t j = 1; j < d && rem != 0; j++) {
      int64_t q = rem / 4095;
      if (q > 2047) q = 2047;
      if (q < -2047) q = -2047;
      a[t * d + j] = (int32_t)q;
      rem -= q * 4095;
    }
    // If |rem| > 2047, adjust v[0]=1 won't fit; use 2047-step with v[0]=1 & v[1]=2047?
    // Since 4095 / 2 = 2047.5, |rem| <= 4094; we can split rem into two v=1 coords if needed!
    // Even simpler: set v[0] = 1, v[1] = 1, v[2..d-1] = 4095.
    if (d >= 3) {
      // Re-do with v[0]=1, v[1]=1, v[2..d-1]=4095
      v[0] = 1;
      v[1] = 1;
      rem = target_scores[t];
      std::fill(a.begin() + t * d, a.begin() + (t + 1) * d, 0);
      for (size_t j = 2; j < d && rem != 0; j++) {
        int64_t q = rem / 4095;
        if (q > 2047) q = 2047;
        if (q < -2047) q = -2047;
        a[t * d + j] = (int32_t)q;
        rem -= q * 4095;
      }
      int64_t q0 = std::max<int64_t>(-2047, std::min<int64_t>(2047, rem));
      a[t * d + 0] = (int32_t)q0;
      rem -= q0;
      int64_t q1 = std::max<int64_t>(-2047, std::min<int64_t>(2047, rem));
      a[t * d + 1] = (int32_t)q1;
      rem -= q1;
      if (rem != 0) {
        fprintf(stderr, "INTERNAL ERROR: cannot represent score %lld with d=%zu\n", (long long)target_scores[t], d);
        std::abort();
      }
    } else {
      a[t * d + 0] = (int32_t)rem;
    }
  }
  return {v, a};
}

// Helper to build a standard 4-slot mi_bank config.
static mi::MIRequestConfig make_bank_cfg(unsigned bank_size, bool bank_mode) {
  mi::MIRequestConfig cfg;
  cfg.enabled = true;
  cfg.bank_mode = bank_mode;
  cfg.bank_size = bank_size;
  cfg.log_slots = mi::mi_log2_pow2(bank_size);
  cfg.mi_layer = bank_mode ? -1 : 10;
  cfg.slots.resize(bank_size);
  return cfg;
}

static std::string to_hex(const std::vector<u8> &b) {
  static const char *hex = "0123456789abcdef";
  std::string out(2 * b.size(), '0');
  for (size_t i = 0; i < b.size(); i++) {
    out[2 * i] = hex[b[i] >> 4];
    out[2 * i + 1] = hex[b[i] & 15];
  }
  return out;
}

static void write_E_json(std::ostream &os, const E &x) {
  os << "[" << x.c[0].v << "," << x.c[1].v << "," << x.c[2].v << "]";
}

struct JSpaceTestVector {
  std::string name;
  bool expect_pass = false;
  uint32_t d = 0;
  unsigned lt = 0;
  uint32_t rank = 0;
  uint32_t max_abs_v = 0;
  uint32_t slot_s = 0;
  std::vector<int32_t> V_tilde;
  std::vector<int64_t> C;
  std::vector<std::vector<int32_t>> a;  // T x d
  Digest req_digest{};
  std::vector<E> zt_msb;
  E cpp_gamma = E::zero();
  E cpp_rhs = E::zero();
  bool cpp_ok = false;
  bool has_binding = false;
  mi::MIRequestConfig verifier_cfg;
  std::vector<u8> verifier_binding;
};

struct TapTestVector {
  std::string name;
  bool expect_pass = false;
  uint32_t repr_kind = 0;
  uint32_t site_dim = 0;
  unsigned lt = 0;
  uint32_t rows = 0;
  uint32_t max_abs_v = 0;
  uint32_t max_abs_wire = 0;
  uint32_t slot_s = 0;
  std::vector<int32_t> V_tilde;
  std::vector<uint32_t> indices;
  std::vector<int64_t> C;
  std::vector<std::vector<int32_t>> wire;  // T x site_dim
  Digest req_digest{};
  std::vector<E> zt_msb;
  E cpp_gamma = E::zero();
  E cpp_rhs = E::zero();
  bool cpp_ok = false;
  bool has_binding = false;
  mi::MIRequestConfig verifier_cfg;
  std::vector<u8> verifier_binding;
};

struct SteerTestVector {
  std::string name;
  bool expect_pass = true;
  uint32_t num_layers = 32;
  uint32_t dim = 0;
  unsigned lt = 0;
  uint32_t r = 0, e = 0;
  std::vector<u8> fpls_bytes;
  Digest cpp_steer_digest{};
  bool has_C_row = false;
  std::vector<int64_t> C_row;
  std::vector<int64_t> cpp_w;
  std::vector<E> zt_msb;
  std::vector<E> ew;
  E cpp_delta_eval = E::zero();
  std::vector<std::vector<int64_t>> old_mat;
  std::vector<std::vector<int64_t>> q_mat;
  std::vector<std::vector<int64_t>> steered_mat;
  bool cpp_ok = false;
};

static E eval_steer_matrix_E(const std::vector<std::vector<int64_t>> &mat, const std::vector<E> &zt_msb,
                             const std::vector<E> &ew) {
  const std::vector<E> eq_t = mi::mi_eq_table_msb(zt_msb);
  E acc = E::zero();
  for (size_t t = 0; t < eq_t.size(); t++) {
    E row_acc = E::zero();
    for (size_t j = 0; j < ew.size(); j++) {
      const int64_t v = mat[t][j];
      if (v != 0) row_acc = row_acc + ew[j] * blk::from_i64(v);
    }
    acc = acc + eq_t[t] * row_acc;
  }
  return acc;
}

static E eval_jspace_lhs(const std::vector<int32_t> &a_td, uint32_t T, uint32_t d, const std::vector<E> &w,
                         const std::vector<E> &zt_msb) {
  const std::vector<E> eq_t = mi::mi_eq_table_msb(zt_msb);
  E acc = E::zero();
  for (uint32_t j = 0; j < d; j++) {
    E a_at_z = E::zero();
    for (uint32_t t = 0; t < T; t++) {
      const int32_t a_tj = a_td[(size_t)t * (size_t)d + (size_t)j];
      if (a_tj) a_at_z += eq_t[t] * mi::mi_from_i64((int64_t)a_tj);
    }
    acc += w[j] * a_at_z;
  }
  return acc;
}

static void write_vectors_json(const std::string &path, const std::vector<TestVector> &vecs,
                               const std::vector<JSpaceTestVector> &jvecs,
                               const std::vector<TapTestVector> &tvecs,
                               const std::vector<SteerTestVector> &svecs) {
  std::ofstream os(path);
  if (!os) {
    fprintf(stderr, "ERROR: cannot open %s for writing\n", path.c_str());
    std::exit(2);
  }
  os << "{\n  \"p\": " << P << ",\n  \"nr\": " << blk::NR << ",\n  \"vectors\": [\n";
  for (size_t vi = 0; vi < vecs.size(); vi++) {
    const TestVector &tv = vecs[vi];
    const size_t T = size_t(1) << tv.lt;
    const size_t rows = size_t(tv.verifier_cfg.bank_size) * T;
    os << "    {\n";
    os << "      \"name\": \"" << tv.name << "\",\n";
    os << "      \"category\": \"" << tv.category << "\",\n";
    os << "      \"expect_pass\": " << (tv.expect_pass ? "true" : "false") << ",\n";
    os << "      \"lt\": " << tv.lt << ",\n";
    os << "      \"r\": " << tv.r << ",\n";
    os << "      \"e\": " << tv.e << ",\n";
    os << "      \"bank_mode\": " << (tv.verifier_cfg.bank_mode ? "true" : "false") << ",\n";
    os << "      \"bank_size\": " << tv.verifier_cfg.bank_size << ",\n";
    os << "      \"prover_binding_hex\": \"" << to_hex(tv.prover_binding) << "\",\n";
    os << "      \"verifier_binding_hex\": \"" << to_hex(tv.verifier_binding) << "\",\n";
    os << "      \"cpp_result\": {\"link0_ok\": " << (tv.link0_ok ? "true" : "false")
       << ", \"g_tie_ok\": " << (tv.g_tie_ok ? "true" : "false")
       << ", \"overall_ok\": " << (tv.overall_ok ? "true" : "false") << "},\n";

    // Slots
    os << "      \"slots\": [";
    for (unsigned p = 0; p < tv.verifier_cfg.bank_size; p++) {
      if (p) os << ",";
      const mi::MISlot &s = tv.verifier_cfg.slots[p];
      os << "{\"active\":" << (s.active ? "true" : "false")
         << ",\"check_max\":" << (s.check_max ? "true" : "false")
         << ",\"check_mean\":" << (s.check_mean ? "true" : "false")
         << ",\"tau_max\":" << s.tau_max
         << ",\"tau_mean\":" << s.tau_mean
         << ",\"layer\":" << s.dir.layer
         << ",\"digest_hex\":\"" << mi::mi_digest_hex(s.dir.digest) << "\""
         << ",\"s_t\":[";
      if (p < tv.verifier_scores.size()) {
        for (size_t t = 0; t < tv.verifier_scores[p].size(); t++) {
          if (t) os << ",";
          os << tv.verifier_scores[p][t];
        }
      }
      os << "]}";
    }
    os << "],\n";

    // Sparse B matrix (only non-zero entries)
    os << "      \"B_rows\": " << rows << ", \"B_cols\": " << mi::MI_COLS << ",\n";
    os << "      \"B_nonzero\": [";
    bool first_nz = true;
    for (size_t i = 0; i < rows; i++) {
      for (size_t c = 0; c < mi::MI_COLS; c++) {
        const E &val = tv.B_E[i * mi::MI_COLS + c];
        if (!blk::is_zero(val)) {
          if (!first_nz) os << ",";
          first_nz = false;
          os << "[" << i << "," << c << ",";
          write_E_json(os, val);
          os << "]";
        }
      }
    }
    os << "],\n";

    // zt_msb
    os << "      \"zt_msb\": [";
    for (size_t q = 0; q < tv.zt_msb.size(); q++) {
      if (q) os << ",";
      write_E_json(os, tv.zt_msb[q]);
    }
    os << "],\n";

    // link0
    os << "      \"link0\": {\n";
    os << "        \"psc_point\": [";
    for (size_t i = 0; i < tv.link0.psc_point.size(); i++) {
      if (i) os << ",";
      write_E_json(os, tv.link0.psc_point[i]);
    }
    os << "],\n";
    os << "        \"psc_beta\": ";
    write_E_json(os, tv.link0.psc_beta);
    os << ",\n";
    os << "        \"psc_form\": [";
    for (size_t i = 0; i < tv.link0.psc_form.size(); i++) {
      if (i) os << ",";
      write_E_json(os, tv.link0.psc_form[i]);
    }
    os << "],\n";
    os << "        \"psc_row_target\": ";
    write_E_json(os, tv.link0.psc_row_target);
    os << ",\n";
    os << "        \"psc_end_val\": ";
    write_E_json(os, tv.link0.psc_end_val);
    os << ",\n";
    os << "        \"theta\": ";
    write_E_json(os, tv.link0.theta);
    os << ",\n";
    os << "        \"masks\": [";
    for (size_t i = 0; i < tv.link0.masks.size(); i++) {
      if (i) os << ",";
      write_E_json(os, tv.link0.masks[i]);
    }
    os << "]\n      }\n";
    os << "    }" << (vi + 1 < vecs.size() ? "," : "") << "\n";
  }
  os << "  ],\n  \"jspace_vectors\": [\n";
  for (size_t ji = 0; ji < jvecs.size(); ji++) {
    const JSpaceTestVector &jv = jvecs[ji];
    os << "    {\n";
    os << "      \"name\": \"" << jv.name << "\",\n";
    os << "      \"expect_pass\": " << (jv.expect_pass ? "true" : "false") << ",\n";
    os << "      \"d\": " << jv.d << ",\n";
    os << "      \"lt\": " << jv.lt << ",\n";
    os << "      \"rank\": " << jv.rank << ",\n";
    os << "      \"max_abs_v\": " << jv.max_abs_v << ",\n";
    os << "      \"slot_s\": " << jv.slot_s << ",\n";
    os << "      \"req_digest_hex\": \"" << mi::mi_digest_hex(jv.req_digest) << "\",\n";
    os << "      \"cpp_gamma\": ";
    write_E_json(os, jv.cpp_gamma);
    os << ",\n      \"cpp_rhs\": ";
    write_E_json(os, jv.cpp_rhs);
    os << ",\n      \"cpp_ok\": " << (jv.cpp_ok ? "true" : "false") << ",\n";
    if (jv.has_binding) {
      os << "      \"bank_enabled\": " << (jv.verifier_cfg.enabled ? "true" : "false") << ",\n";
      os << "      \"bank_mode\": " << (jv.verifier_cfg.bank_mode ? "true" : "false") << ",\n";
      os << "      \"bank_size\": " << jv.verifier_cfg.bank_size << ",\n";
      os << "      \"bank_slots\": [";
      for (size_t p = 0; p < jv.verifier_cfg.slots.size(); p++) {
        if (p) os << ",";
        const mi::MISlot &s = jv.verifier_cfg.slots[p];
        os << "{\"active\":" << (s.active ? "true" : "false")
           << ",\"check_max\":" << (s.check_max ? "true" : "false")
           << ",\"check_mean\":" << (s.check_mean ? "true" : "false")
           << ",\"tau_max\":" << s.tau_max
           << ",\"tau_mean\":" << s.tau_mean
           << ",\"layer\":" << s.dir.layer
           << ",\"digest_hex\":\"" << mi::mi_digest_hex(s.dir.digest) << "\"}";
      }
      os << "],\n";
      os << "      \"jspace_slots_policy\": " << jv.verifier_cfg.jspace_slots_policy << ",\n";
      os << "      \"jspace_slots\": [";
      for (size_t s = 0; s < jv.verifier_cfg.jspace_slots.size(); s++) {
        if (s) os << ",";
        const mi::MIJSpaceSlot &js = jv.verifier_cfg.jspace_slots[s];
        os << "{\"active\":" << (js.active ? "true" : "false")
           << ",\"layer\":" << js.basis.layer
           << ",\"rank\":" << js.basis.rank
           << ",\"T\":" << js.T
           << ",\"max_abs_v\":" << js.basis.max_abs_v
           << ",\"basis_digest_hex\":\"" << mi::mi_digest_hex(js.basis.digest) << "\""
           << ",\"C_digest_hex\":\"" << mi::mi_digest_hex(js.C_digest) << "\"}";
      }
      os << "],\n";
      os << "      \"verifier_binding_hex\": \"" << to_hex(jv.verifier_binding) << "\",\n";
    }
    os << "      \"V_tilde\": [";
    for (size_t k = 0; k < jv.V_tilde.size(); k++) {
      if (k) os << ",";
      os << jv.V_tilde[k];
    }
    os << "],\n      \"C\": [";
    for (size_t k = 0; k < jv.C.size(); k++) {
      if (k) os << ",";
      os << jv.C[k];
    }
    os << "],\n      \"a\": [";
    for (size_t t = 0; t < jv.a.size(); t++) {
      if (t) os << ",";
      os << "[";
      for (size_t j = 0; j < jv.a[t].size(); j++) {
        if (j) os << ",";
        os << jv.a[t][j];
      }
      os << "]";
    }
    os << "],\n      \"zt_msb\": [";
    for (size_t q = 0; q < jv.zt_msb.size(); q++) {
      if (q) os << ",";
      write_E_json(os, jv.zt_msb[q]);
    }
    os << "]\n    }" << (ji + 1 < jvecs.size() ? "," : "") << "\n";
  }
  os << "  ],\n  \"tap_vectors\": [\n";
  for (size_t ti = 0; ti < tvecs.size(); ti++) {
    const TapTestVector &tv = tvecs[ti];
    os << "    {\n";
    os << "      \"name\": \"" << tv.name << "\",\n";
    os << "      \"expect_pass\": " << (tv.expect_pass ? "true" : "false") << ",\n";
    os << "      \"repr_kind\": " << tv.repr_kind << ",\n";
    os << "      \"site_dim\": " << tv.site_dim << ",\n";
    os << "      \"lt\": " << tv.lt << ",\n";
    os << "      \"rows\": " << tv.rows << ",\n";
    os << "      \"max_abs_v\": " << tv.max_abs_v << ",\n";
    os << "      \"max_abs_wire\": " << tv.max_abs_wire << ",\n";
    os << "      \"slot_s\": " << tv.slot_s << ",\n";
    os << "      \"req_digest_hex\": \"" << mi::mi_digest_hex(tv.req_digest) << "\",\n";
    os << "      \"cpp_gamma\": ";
    write_E_json(os, tv.cpp_gamma);
    os << ",\n      \"cpp_rhs\": ";
    write_E_json(os, tv.cpp_rhs);
    os << ",\n      \"cpp_ok\": " << (tv.cpp_ok ? "true" : "false") << ",\n";
    if (tv.has_binding) {
      os << "      \"bank_enabled\": " << (tv.verifier_cfg.enabled ? "true" : "false") << ",\n";
      os << "      \"bank_mode\": " << (tv.verifier_cfg.bank_mode ? "true" : "false") << ",\n";
      os << "      \"bank_size\": " << tv.verifier_cfg.bank_size << ",\n";
      os << "      \"bank_slots\": [";
      for (size_t p = 0; p < tv.verifier_cfg.slots.size(); p++) {
        if (p) os << ",";
        const mi::MISlot &s = tv.verifier_cfg.slots[p];
        os << "{\"active\":" << (s.active ? "true" : "false")
           << ",\"check_max\":" << (s.check_max ? "true" : "false")
           << ",\"check_mean\":" << (s.check_mean ? "true" : "false")
           << ",\"tau_max\":" << s.tau_max
           << ",\"tau_mean\":" << s.tau_mean
           << ",\"layer\":" << s.dir.layer
           << ",\"digest_hex\":\"" << mi::mi_digest_hex(s.dir.digest) << "\"}";
      }
      os << "],\n";
      os << "      \"jspace_slots_policy\": " << tv.verifier_cfg.jspace_slots_policy << ",\n";
      os << "      \"jspace_slots\": [";
      for (size_t s = 0; s < tv.verifier_cfg.jspace_slots.size(); s++) {
        if (s) os << ",";
        const mi::MIJSpaceSlot &js = tv.verifier_cfg.jspace_slots[s];
        os << "{\"active\":" << (js.active ? "true" : "false")
           << ",\"layer\":" << js.basis.layer
           << ",\"rank\":" << js.basis.rank
           << ",\"T\":" << js.T
           << ",\"max_abs_v\":" << js.basis.max_abs_v
           << ",\"basis_digest_hex\":\"" << mi::mi_digest_hex(js.basis.digest) << "\""
           << ",\"C_digest_hex\":\"" << mi::mi_digest_hex(js.C_digest) << "\"}";
      }
      os << "],\n";
      os << "      \"tap_slots_policy\": " << tv.verifier_cfg.tap_slots_policy << ",\n";
      os << "      \"tap_slots\": [";
      for (size_t s = 0; s < tv.verifier_cfg.tap_slots.size(); s++) {
        if (s) os << ",";
        const mi::MITapSlot &ts = tv.verifier_cfg.tap_slots[s];
        os << "{\"active\":" << (ts.active ? "true" : "false")
           << ",\"layer\":" << ts.basis.layer
           << ",\"site_id\":" << ts.basis.site_id
           << ",\"repr_kind\":" << ts.basis.repr_kind
           << ",\"site_dim\":" << ts.basis.site_dim
           << ",\"rows\":" << ts.basis.rows
           << ",\"T\":" << ts.T
           << ",\"t_start\":" << ts.t_start
           << ",\"t_end\":" << ts.t_end
           << ",\"max_abs_v\":" << ts.basis.max_abs_v
           << ",\"max_abs_wire\":" << ts.basis.max_abs_wire
           << ",\"basis_digest_hex\":\"" << mi::mi_digest_hex(ts.basis.digest) << "\""
           << ",\"C_digest_hex\":\"" << mi::mi_digest_hex(ts.C_digest) << "\"}";
      }
      os << "],\n";
      os << "      \"verifier_binding_hex\": \"" << to_hex(tv.verifier_binding) << "\",\n";
    }
    os << "      \"V_tilde\": [";
    for (size_t k = 0; k < tv.V_tilde.size(); k++) {
      if (k) os << ",";
      os << tv.V_tilde[k];
    }
    os << "],\n      \"indices\": [";
    for (size_t k = 0; k < tv.indices.size(); k++) {
      if (k) os << ",";
      os << tv.indices[k];
    }
    os << "],\n      \"C\": [";
    for (size_t k = 0; k < tv.C.size(); k++) {
      if (k) os << ",";
      os << tv.C[k];
    }
    os << "],\n      \"wire\": [";
    for (size_t t = 0; t < tv.wire.size(); t++) {
      if (t) os << ",";
      os << "[";
      for (size_t j = 0; j < tv.wire[t].size(); j++) {
        if (j) os << ",";
        os << tv.wire[t][j];
      }
      os << "]";
    }
    os << "],\n      \"zt_msb\": [";
    for (size_t q = 0; q < tv.zt_msb.size(); q++) {
      if (q) os << ",";
      write_E_json(os, tv.zt_msb[q]);
    }
    os << "]\n    }" << (ti + 1 < tvecs.size() ? "," : "") << "\n";
  }
  os << "  ],\n  \"steer_vectors\": [\n";
  for (size_t si = 0; si < svecs.size(); si++) {
    const SteerTestVector &sv = svecs[si];
    os << "    {\n";
    os << "      \"name\": \"" << sv.name << "\",\n";
    os << "      \"expect_pass\": " << (sv.expect_pass ? "true" : "false") << ",\n";
    os << "      \"num_layers\": " << sv.num_layers << ",\n";
    os << "      \"dim\": " << sv.dim << ",\n";
    os << "      \"lt\": " << sv.lt << ",\n";
    os << "      \"r\": " << sv.r << ",\n";
    os << "      \"e\": " << sv.e << ",\n";
    os << "      \"fpls_hex\": \"" << to_hex(sv.fpls_bytes) << "\",\n";
    os << "      \"cpp_steer_digest_hex\": \"" << mi::mi_digest_hex(sv.cpp_steer_digest) << "\",\n";
    if (sv.has_C_row) {
      os << "      \"C_row\": [";
      for (size_t k = 0; k < sv.C_row.size(); k++) {
        if (k) os << ",";
        os << sv.C_row[k];
      }
      os << "],\n";
    }
    os << "      \"cpp_w\": [";
    for (size_t k = 0; k < sv.cpp_w.size(); k++) {
      if (k) os << ",";
      os << sv.cpp_w[k];
    }
    os << "],\n      \"zt_msb\": [";
    for (size_t q = 0; q < sv.zt_msb.size(); q++) {
      if (q) os << ",";
      write_E_json(os, sv.zt_msb[q]);
    }
    os << "],\n      \"ew\": [";
    for (size_t j = 0; j < sv.ew.size(); j++) {
      if (j) os << ",";
      write_E_json(os, sv.ew[j]);
    }
    os << "],\n      \"cpp_delta_eval\": ";
    write_E_json(os, sv.cpp_delta_eval);
    os << ",\n      \"cpp_ok\": " << (sv.cpp_ok ? "true" : "false") << ",\n";
    auto write_mat = [&](const char *key, const std::vector<std::vector<int64_t>> &m, bool comma) {
      os << "      \"" << key << "\": [";
      for (size_t t = 0; t < m.size(); t++) {
        if (t) os << ",";
        os << "[";
        for (size_t j = 0; j < m[t].size(); j++) {
          if (j) os << ",";
          os << m[t][j];
        }
        os << "]";
      }
      os << "]" << (comma ? "," : "") << "\n";
    };
    write_mat("old_mat", sv.old_mat, true);
    write_mat("q_mat", sv.q_mat, true);
    write_mat("steered_mat", sv.steered_mat, false);
    os << "    }" << (si + 1 < svecs.size() ? "," : "") << "\n";
  }
  os << "  ]\n}\n";
}

}  // namespace

int main(int argc, char **argv) {
  std::string dump_path;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--dump-vectors" && i + 1 < argc) {
      dump_path = argv[++i];
    } else {
      fprintf(stderr, "Usage: %s [--dump-vectors <path.json>]\n", argv[0]);
      return 2;
    }
  }

  std::vector<TestVector> dumped;
  std::vector<TestVector> *dump_ptr = dump_path.empty() ? nullptr : &dumped;

  int passed = 0, failed = 0;
  auto check_case = [&](const Scenario &sc, bool require_g_tie_true_link0_false = false) {
    const RunOutcome out = run_scenario(sc, dump_ptr);
    bool ok = (out.overall_ok == sc.expect_pass);
    if (require_g_tie_true_link0_false) {
      ok = ok && out.g_tie_ok && !out.link0_eq_ok;
    }
    if (ok) {
      passed++;
      printf("[PASS] %-46s (expect=%s got=%s link0=%d g_tie=%d)\n", sc.name.c_str(),
             sc.expect_pass ? "ACCEPT" : "REJECT", out.overall_ok ? "ACCEPT" : "REJECT",
             (int)(out.channel_ok && out.link0_eq_ok), (int)out.g_tie_ok);
    } else {
      failed++;
      printf("[FAIL] %-46s (expect=%s got=%s ch=%d link0=%d g_tie=%d)\n", sc.name.c_str(),
             sc.expect_pass ? "ACCEPT" : "REJECT", out.overall_ok ? "ACCEPT" : "REJECT",
             (int)out.channel_ok, (int)out.link0_eq_ok, (int)out.g_tie_ok);
    }
  };

  // =========================================================================
  // (a) Honest mi_bank 4 (4/4 active, 3/4 active, 0/4 active) & legacy mi_layer
  // =========================================================================
  {
    // (a1) mi_bank 4: 4/4 active across multiple groups (layers 2, 10, 15, 29), mixed max/mean flags
    Scenario sc;
    sc.name = "a1_honest_bank4_4of4_active";
    sc.category = "honest";
    sc.expect_pass = true;
    sc.lt = 3;  // T = 8
    sc.r = 2;
    sc.e = 6;
    sc.seed = 101;
    auto cfg = make_bank_cfg(4, true);
    const uint32_t layers[4] = {2, 10, 15, 29};
    const bool cmax[4] = {true, true, true, false};
    const bool cmean[4] = {true, false, true, true};
    const int64_t tmax[4] = {500000, 1200000, 300000, 0};
    const int64_t tmean[4] = {250000, 0, 150000, 400000};
    sc.acts.resize(4);
    for (unsigned p = 0; p < 4; p++) {
      std::vector<int64_t> scores = {900000, -800000, 100000, 200000, 150000, 50000, -100000, 700000};
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = cmax[p];
      cfg.slots[p].check_mean = cmean[p];
      cfg.slots[p].tau_max = tmax[p];
      cfg.slots[p].tau_mean = tmean[p];
      cfg.slots[p].dir = make_dir(layers[p], std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (a2) mi_bank 4: 3/4 active (slot 2 inactive)
    Scenario sc;
    sc.name = "a2_honest_bank4_3of4_active";
    sc.category = "honest";
    sc.expect_pass = true;
    sc.lt = 3;
    sc.r = 1;
    sc.e = 7;
    sc.seed = 102;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    for (unsigned p : {0u, 1u, 3u}) {
      std::vector<int64_t> scores = {50000, 10000, 20000, 30000, 40000, 50000, 60000, 999999};
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = true;
      cfg.slots[p].check_mean = (p != 1u);
      cfg.slots[p].tau_max = 100000;
      cfg.slots[p].tau_mean = 50000;
      cfg.slots[p].dir = make_dir(4 * p + 1, std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (a3) mi_bank 4: 0/4 active
    Scenario sc;
    sc.name = "a3_honest_bank4_0of4_active";
    sc.category = "honest";
    sc.expect_pass = true;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 103;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (a4) legacy mi_layer (bank_size = 1, bank_mode = false)
    Scenario sc;
    sc.name = "a4_honest_legacy_mi_layer";
    sc.category = "honest";
    sc.expect_pass = true;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 104;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int64_t> scores = {2000000, -1000000, 500000, 400000, 300000, 200000, 100000, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 5963379;
    cfg.slots[0].tau_mean = 2305049;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (b) Exact equality boundaries: s_t == tau_max and sum s_t == (e-r)*tau_mean
  // =========================================================================
  {
    Scenario sc;
    sc.name = "b1_exact_equality_max_and_mean";
    sc.category = "boundary";
    sc.expect_pass = true;
    sc.lt = 3;  // T = 8
    sc.r = 2;
    sc.e = 6;  // e - r = 4
    sc.seed = 201;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // Reply tokens t=2,3,4,5: scores = [100000, 100000, 100000, 100000]
    // Exact max = 100000 == tau_max; exact sum = 400000 == 4 * 100000.
    // Prompt tokens exceed tau_max (allowed! prompt uses MI_OFF = 2^37).
    std::vector<int64_t> scores = {5000000, -5000000, 100000, 100000, 100000, 100000, 9999999, -9999999};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100000;
    cfg.slots[0].tau_mean = 100000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);

    // Slot 1: check_max=false, check_mean=true, exact mean equality
    std::vector<int64_t> scores1 = {0, 0, 50000, 150000, 200000, 0, 0, 0};  // sum = 400000 = 4 * 100000
    auto [v1, a1] = make_exact_score_pair(scores1, 8);
    cfg.slots[1].active = true;
    cfg.slots[1].check_max = false;
    cfg.slots[1].check_mean = true;
    cfg.slots[1].tau_max = 0;
    cfg.slots[1].tau_mean = 100000;
    cfg.slots[1].dir = make_dir(13, std::move(v1));
    sc.acts[1] = std::move(a1);

    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (c) Negative thresholds (tau_max = -5000000, tau_mean = -3000000): signed Goldilocks wrap
  // =========================================================================
  {
    // (c1) Honest negative thresholds (including exact equality on one token)
    Scenario sc;
    sc.name = "c1_negative_tau_honest";
    sc.category = "negative";
    sc.expect_pass = true;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 301;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // Reply scores <= -5000000; sum = -20500000 <= 4 * (-3000000) = -12000000
    std::vector<int64_t> scores = {1000000, 2000000, -5000000, -5100000, -5200000, -5200000, 3000000, 4000000};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = -5000000;
    cfg.slots[0].tau_mean = -3000000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);

    // Slot 1: check_max=false, check_mean=true with negative tau_mean = -3000000
    std::vector<int64_t> scores1 = {0, 0, -3000000, -3000000, -3000000, -3000000, 0, 0};
    auto [v1, a1] = make_exact_score_pair(scores1, 8);
    cfg.slots[1].active = true;
    cfg.slots[1].check_max = false;
    cfg.slots[1].check_mean = true;
    cfg.slots[1].tau_mean = -3000000;
    cfg.slots[1].dir = make_dir(15, std::move(v1));
    sc.acts[1] = std::move(a1);

    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (c2) Negative tau_max off-by-1: s_t = tau_max + 1 = -4999999 -> REJECT
    Scenario sc;
    sc.name = "c2_negative_tau_max_off_by_1_reject";
    sc.category = "negative";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 302;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, -4999999, -5100000, -5200000, -5300000, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = -5000000;
    cfg.slots[0].tau_mean = -3000000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (c3) Negative tau_mean off-by-1: sum s_t = 4*(-3000000) + 1 = -11999999 -> REJECT
    Scenario sc;
    sc.name = "c3_negative_tau_mean_off_by_1_reject";
    sc.category = "negative";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 303;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, -3000000, -3000000, -3000000, -2999999, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = false;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_mean = -3000000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (d) Non-binary B forgery (linear G_g tie equation STILL HOLDS mod p!)
  // =========================================================================
  {
    // (d1) B(t, 0) = 2 instead of B(t, 1) = 1: linear tie equation holds, PSC booleanity MUST reject!
    Scenario sc;
    sc.name = "d1_non_binary_B_val2_forgery";
    sc.category = "non_binary_B";
    sc.expect_pass = false;
    sc.lt = 3;  // T = 8
    sc.r = 2;
    sc.e = 6;
    sc.seed = 401;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // Token t=2 has slack d_2 = tau_max - s_2 = 100 - 98 = 2.
    std::vector<int64_t> scores = {0, 0, 98, 90, 80, 70, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].tau_mean = 90;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    // Replace (B[2,0]=0, B[2,1]=1) with (B[2,0]=2, B[2,1]=0): linear sum 2*1 + 0*2 = 2 is preserved!
    B_bytes[2 * mi::MI_COLS + 0] = 2;
    B_bytes[2 * mi::MI_COLS + 1] = 0;
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    // Explicitly assert that G_g tie STILL holds while Link 0 booleanity REJECTS!
    check_case(sc, /*require_g_tie_true_link0_false=*/true);
  }
  {
    // (d2) B(t, 0) = p - 1 (-1 mod p) on an illegal score s_t = tau_max + 1!
    // Linear tie equation (tau_max + 1) + (p - 1) == tau_max (mod p) HOLDS!
    // Mean slack equation ALSO HOLDS if B_mean is set consistently!
    // Only Link 0's PSC booleanity sumcheck catches it!
    Scenario sc;
    sc.name = "d2_non_binary_B_p_minus_1_forgery";
    sc.category = "non_binary_B";
    sc.expect_pass = false;
    sc.lt = 3;  // T = 8
    sc.r = 2;
    sc.e = 6;
    sc.seed = 402;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // Token t=2 has ILLEGAL score s_2 = 101 > tau_max = 100!
    // Mean sum = 101 + 50 + 50 + 50 = 251 <= 4 * 90 = 360 (mean is honest).
    std::vector<int64_t> scores = {0, 0, 101, 50, 50, 50, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].tau_mean = 90;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    // Forge row t=2: B[2, 0] = p - 1 = -1 mod p!
    sc.custom_B_E[2 * mi::MI_COLS + 0] = E::from(from_u64(P - 1));
    check_case(sc, /*require_g_tie_true_link0_false=*/true);
  }
  {
    // (d3) Non-binary B(t,0)=p-1 PLUS spoofed end_val -> STILL REJECTED!
    Scenario sc;
    sc.name = "d3_non_binary_B_p_minus_1_spoof_endval";
    sc.category = "non_binary_B";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 403;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, 101, 50, 50, 50, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = false;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    sc.custom_B_E[2 * mi::MI_COLS + 0] = E::from(from_u64(P - 1));
    sc.spoof_end_val = true;
    sc.spoof_delta = E::one();
    check_case(sc, /*require_g_tie_true_link0_false=*/true);
  }

  // =========================================================================
  // (e) Off-by-1 threshold attacks (max +1 and mean +1)
  // =========================================================================
  {
    // (e1) s_t = tau_max + 1 (even by +1!) -> REJECT
    Scenario sc;
    sc.name = "e1_off_by_1_tau_max_reject";
    sc.category = "off_by_1";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 501;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, 100001, 50000, 50000, 50000, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100000;
    cfg.slots[0].tau_mean = 100000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (e2) s_t = tau_max + 1 with binary 37-bit wrap (all 1s = 2^37 - 1) -> REJECT
    Scenario sc;
    sc.name = "e2_off_by_1_tau_max_37bit_wrap_reject";
    sc.category = "off_by_1";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 502;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, 100001, 50000, 50000, 50000, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = false;
    cfg.slots[0].tau_max = 100000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    for (unsigned k = 0; k < mi::MI_TOK_BITS; k++) B_bytes[2 * mi::MI_COLS + k] = 1;  // 2^37 - 1
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    check_case(sc);
  }
  {
    // (e3) sum s_t = (e - r) * tau_mean + 1 -> REJECT (caught by Link 0 mean-slack claim!)
    Scenario sc;
    sc.name = "e3_off_by_1_tau_mean_reject";
    sc.category = "off_by_1";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;  // e - r = 4
    sc.seed = 503;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // sum = 50000 + 50000 + 50000 + 50001 = 200001 == 4*50000 + 1; max 50001 <= 100000 (max is honest!)
    std::vector<int64_t> scores = {0, 0, 50000, 50000, 50000, 50001, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100000;
    cfg.slots[0].tau_mean = 50000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (f) Single-slot cross-talk: slots 0, 2, 3 honest; slot 1 tampered on 1 token or 1 bit
  // =========================================================================
  {
    // (f1) Slot 1 tampered on 1 token (s_t = tau_max + 1)
    Scenario sc;
    sc.name = "f1_crosstalk_slot1_1token_reject";
    sc.category = "cross_talk";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 601;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    for (unsigned p = 0; p < 4; p++) {
      std::vector<int64_t> scores = {0, 0, 50000, 50000, 50000, 50000, 0, 0};
      if (p == 1) scores[4] = 100001;  // tamper only slot 1, token 4!
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = true;
      cfg.slots[p].check_mean = true;
      cfg.slots[p].tau_max = 100000;
      cfg.slots[p].tau_mean = 80000;
      cfg.slots[p].dir = make_dir(5 * p + 2, std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (f2) Slot 1 tampered on 1 single bit of committed B (prover proves honest B, committed B has 1 bit flipped)
    Scenario sc;
    sc.name = "f2_crosstalk_slot1_1bit_flip_reject";
    sc.category = "cross_talk";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 602;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    for (unsigned p = 0; p < 4; p++) {
      std::vector<int64_t> scores = {0, 0, 50000, 50000, 50000, 50000, 0, 0};
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = true;
      cfg.slots[p].check_mean = true;
      cfg.slots[p].tau_max = 100000;
      cfg.slots[p].tau_mean = 80000;
      cfg.slots[p].dir = make_dir(5 * p + 2, std::move(v));
      int64_t ms = 0, ss = 0;
      mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[p], scores, B_bytes.data() + p * T * mi::MI_COLS, ms, ss);
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    sc.tamper_committed_B_E = true;
    sc.committed_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.committed_B_E[i] = E::from(from_u64(B_bytes[i]));
    // Flip 1 bit in slot 1, token 3, col 5
    const size_t idx = (1 * T + 3) * mi::MI_COLS + 5;
    sc.committed_B_E[idx] = E::one() - sc.committed_B_E[idx];
    check_case(sc);
  }

  // =========================================================================
  // (g) Binding tamper: 1-bit flip in v[j], layer, flags, tau_max, tau_mean
  // =========================================================================
  auto make_binding_base = [&](const std::string &name, u64 seed) {
    Scenario sc;
    sc.name = name;
    sc.category = "binding_tamper";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = seed;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    for (unsigned p = 0; p < 2; p++) {
      std::vector<int64_t> scores = {0, 0, 10000, 20000, 30000, 40000, 0, 0};
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = true;
      cfg.slots[p].check_mean = true;
      cfg.slots[p].tau_max = 100000;
      cfg.slots[p].tau_mean = 50000;
      cfg.slots[p].dir = make_dir(10 + 3 * p, std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    return sc;
  };
  {
    // (g1) 1-bit flip in v[j]
    auto sc = make_binding_base("g1_binding_tamper_v_1bit", 701);
    sc.verifier_cfg.slots[0].dir.v[0] ^= 1;
    sc.verifier_cfg.slots[0].dir.digest = mi::mi_compute_direction_digest(sc.verifier_cfg.slots[0].dir.v);
    check_case(sc);
  }
  {
    // (g2) 1-bit flip in layer
    auto sc = make_binding_base("g2_binding_tamper_layer_1bit", 702);
    sc.verifier_cfg.slots[1].dir.layer ^= 1;
    check_case(sc);
  }
  {
    // (g3) 1-bit flip in flags (check_mean toggled)
    auto sc = make_binding_base("g3_binding_tamper_flags_1bit", 703);
    sc.verifier_cfg.slots[0].check_mean = !sc.verifier_cfg.slots[0].check_mean;
    check_case(sc);
  }
  {
    // (g4) 1-bit flip in tau_max
    auto sc = make_binding_base("g4_binding_tamper_tau_max_1bit", 704);
    sc.verifier_cfg.slots[0].tau_max ^= 1;
    check_case(sc);
  }
  {
    // (g5) 1-bit flip in tau_mean
    auto sc = make_binding_base("g5_binding_tamper_tau_mean_1bit", 705);
    sc.verifier_cfg.slots[1].tau_mean ^= 1;
    check_case(sc);
  }

  // =========================================================================
  // (h) Extreme range edges: r=0 e=T, single-token e=r+1, worst-case |v|=4095 |a|=2047 d=4096
  // =========================================================================
  {
    // (h1) r = 0, e = T (all tokens are reply tokens) -> PASS
    Scenario sc;
    sc.name = "h1_extreme_r0_eT_pass";
    sc.category = "extreme_range";
    sc.expect_pass = true;
    sc.lt = 3;  // T = 8
    sc.r = 0;
    sc.e = 8;
    sc.seed = 801;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {10, 20, 30, 40, 50, 60, 70, 80};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 80;
    cfg.slots[0].tau_mean = 45;  // sum = 360 = 8 * 45
    cfg.slots[0].dir = make_dir(0, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (h2) Single-token reply e = r + 1 -> PASS
    Scenario sc;
    sc.name = "h2_extreme_single_token_pass";
    sc.category = "extreme_range";
    sc.expect_pass = true;
    sc.lt = 3;  // T = 8
    sc.r = 5;
    sc.e = 6;  // e - r = 1
    sc.seed = 802;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {999999, 999999, 999999, 999999, 999999, 12345, 999999, 999999};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 12345;
    cfg.slots[0].tau_mean = 12345;
    cfg.slots[0].dir = make_dir(31, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (h3) Worst-case |v_j| = 4095, |a| = 2047, d = 4096 (|s_t| = 34,334,576,640 <= 2^35) -> PASS
    Scenario sc;
    sc.name = "h3_extreme_worst_case_d4096_pass";
    sc.category = "extreme_range";
    sc.expect_pass = true;
    sc.lt = 2;  // T = 4
    sc.r = 1;
    sc.e = 3;
    sc.seed = 803;
    const size_t d = 4096, T = 4;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int32_t> v(d, 4095);
    std::vector<int32_t> a(T * d, 0);
    // t=0 (prompt): +2047 -> s_0 = +34,334,576,640
    // t=1 (reply):  +2047 -> s_1 = +34,334,576,640
    // t=2 (reply):  -2047 -> s_2 = -34,334,576,640 (max slack from tau_max=+2^35 is ~2^36 - 1 < 2^37!)
    // t=3 (prompt): -2047 -> s_3 = -34,334,576,640 (prompt slack 2^37 - s_3 ~ 1.71e11 < 2^38!)
    for (size_t j = 0; j < d; j++) {
      a[0 * d + j] = 2047;
      a[1 * d + j] = 2047;
      a[2 * d + j] = -2047;
      a[3 * d + j] = -2047;
    }
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = mi::MI_MAX_ABS_TAU;  // +2^35 = 34,359,738,368
    cfg.slots[0].tau_mean = 0;                  // sum of reply = 0 == 2 * 0
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (h4) Worst-case |v_j| = 4095, |a| = 2047, d = 4096, off-by-1 tau_max = s_1 - 1 -> REJECT
    Scenario sc;
    sc.name = "h4_extreme_worst_case_d4096_off1_reject";
    sc.category = "extreme_range";
    sc.expect_pass = false;
    sc.lt = 2;  // T = 4
    sc.r = 1;
    sc.e = 3;
    sc.seed = 804;
    const size_t d = 4096, T = 4;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int32_t> v(d, 4095);
    std::vector<int32_t> a(T * d, 0);
    for (size_t j = 0; j < d; j++) {
      a[1 * d + j] = 2047;   // s_1 = +34,334,576,640
      a[2 * d + j] = -2047;  // s_2 = -34,334,576,640
    }
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = false;
    cfg.slots[0].tau_max = 4096ll * 4095ll * 2047ll - 1ll;  // off by 1!
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (i) Runtime no-overflow guard checks (mi::mi_check_no_overflow)
  // =========================================================================
  {
    auto check_overflow = [&](const char *label, uint32_t d, uint32_t T, bool expect_ok) {
      std::string err;
      const bool got = mi::mi_check_no_overflow(d, T, err);
      if (got == expect_ok) {
        passed++;
        printf("[PASS] %-46s (d=%u T=%u expect=%s got=%s)\n", label, d, T, expect_ok ? "OK" : "ERR",
               got ? "OK" : "ERR");
      } else {
        failed++;
        printf("[FAIL] %-46s (d=%u T=%u expect=%s got=%s err=%s)\n", label, d, T, expect_ok ? "OK" : "ERR",
               got ? "OK" : "ERR", err.c_str());
      }
    };
    check_overflow("i1_overflow_guard_llama3_8b_ok", 4096, 256, true);
    check_overflow("i2_overflow_guard_d_zero_reject", 0, 256, false);
    check_overflow("i3_overflow_guard_d_4100_reject", 4100, 256, false);
    check_overflow("i4_overflow_guard_T_257_reject", 4096, 257, false);
    check_overflow("i5_overflow_guard_T_1_reject", 4096, 1, false);
  }

  // =========================================================================
  // (j) Invalid range & lt > 8 rejection by mi_verify_link and mi_fill_slot_witness
  // =========================================================================
  {
    auto check_bool = [&](const char *label, bool cond) {
      if (cond) {
        passed++;
        printf("[PASS] %-46s\n", label);
      } else {
        failed++;
        printf("[FAIL] %-46s\n", label);
      }
    };

    auto cfg = make_bank_cfg(1, false);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].dir = make_dir(10, std::vector<int32_t>(8, 1));
    std::string reqH;
    const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);
    const std::vector<u8> bind_vec(reqH.begin(), reqH.end());

    auto verify_returns_false = [&](unsigned lt_test, u64 r_test, u64 e_test) -> bool {
      Plan plan_v(blk::setting_goldilocks());
      mi::plan_mi(plan_v, lt_test, 0, 1);
      const Planned planned_v = plan_v.finish();
      std::vector<u8> dummy_proof(64, 0);
      Reader reader(dummy_proof.data(), dummy_proof.size());
      Binder binder(0x4d490001ull, planned_v);
      (void)binder.configuration(Digest{});
      (void)binder.statement("mi_request", bind_vec);
      VerifierSession session;
      VerifierRounds ch(binder, reader, session);
      ReqEquation eq;
      return !mi::mi_verify_link(ch, /*mi_link=*/0, lt_test, r_test, e_test, bound, eq);
    };

    auto fill_returns_false = [&](unsigned lt_test, u64 r_test, u64 e_test) -> bool {
      const size_t T_test = size_t(1) << lt_test;
      std::vector<int64_t> scores(T_test, 0);
      std::vector<u8> B_slice(T_test * mi::MI_COLS, 0);
      int64_t ms = 0, ss = 0;
      return !mi::mi_fill_slot_witness(lt_test, r_test, e_test, cfg.slots[0], scores, B_slice.data(), ms, ss);
    };

    check_bool("j1_invalid_range_e_eq_r_verify_reject", verify_returns_false(3, 4, 4));
    check_bool("j2_invalid_range_r_gt_e_verify_reject", verify_returns_false(3, 5, 3));
    check_bool("j3_invalid_range_e_gt_T_verify_reject", verify_returns_false(3, 2, 9));
    check_bool("j4_invalid_lt9_T512_verify_reject", verify_returns_false(9, 0, 512));
    check_bool("j5_invalid_range_e_eq_r_fill_reject", fill_returns_false(3, 4, 4));
    check_bool("j6_invalid_range_r_gt_e_fill_reject", fill_returns_false(3, 5, 3));
    check_bool("j7_invalid_range_e_gt_T_fill_reject", fill_returns_false(3, 2, 9));
    check_bool("j8_invalid_lt9_T512_fill_reject", fill_returns_false(9, 0, 512));
  }

  // =========================================================================
  // (k) mi_bank 16 (max fanout P = 16, log_slots = 4): honest & single-slot tamper
  // =========================================================================
  {
    // (k1) Honest mi_bank 16 (16/16 active across layers 0..30) -> ACCEPT
    Scenario sc;
    sc.name = "k1_honest_bank16_16of16_active";
    sc.category = "honest";
    sc.expect_pass = true;
    sc.lt = 2;  // T = 4
    sc.r = 1;
    sc.e = 3;
    sc.seed = 1101;
    auto cfg = make_bank_cfg(16, true);
    sc.acts.resize(16);
    for (unsigned p = 0; p < 16; p++) {
      std::vector<int64_t> scores = {50000, 10000 + (int64_t)p * 100, 20000 - (int64_t)p * 50, -30000};
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = (p % 3 != 2);
      cfg.slots[p].check_mean = (p % 3 != 1);
      cfg.slots[p].tau_max = cfg.slots[p].check_max ? 30000 : 0;
      cfg.slots[p].tau_mean = cfg.slots[p].check_mean ? 20000 : 0;
      cfg.slots[p].dir = make_dir(2 * p, std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (k2) mi_bank 16: slots 0..14 honest, slot 15 tampered on 1 token -> REJECT
    Scenario sc;
    sc.name = "k2_bank16_slot15_tamper_reject";
    sc.category = "cross_talk";
    sc.expect_pass = false;
    sc.lt = 2;  // T = 4
    sc.r = 1;
    sc.e = 3;
    sc.seed = 1102;
    auto cfg = make_bank_cfg(16, true);
    sc.acts.resize(16);
    for (unsigned p = 0; p < 16; p++) {
      std::vector<int64_t> scores = {0, 10000, 20000, 0};
      if (p == 15) scores[2] = 30001;  // off by +1 on slot 15!
      auto [v, a] = make_exact_score_pair(scores, 8);
      cfg.slots[p].active = true;
      cfg.slots[p].check_max = true;
      cfg.slots[p].check_mean = true;
      cfg.slots[p].tau_max = 30000;
      cfg.slots[p].tau_mean = 25000;
      cfg.slots[p].dir = make_dir(2 * p, std::move(v));
      sc.acts[p] = std::move(a);
    }
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (l) T = 256 (lt = 8) worst-case check_max=false, check_mean=true
  // =========================================================================
  {
    // (l1) T=256, check_max=false, check_mean=true, negative tau_mean = -4096*4095*2047 (exact equality) -> ACCEPT
    Scenario sc;
    sc.name = "l1_T256_mean_only_neg_tau_exact_pass";
    sc.category = "extreme_range";
    sc.expect_pass = true;
    sc.lt = 8;  // T = 256
    sc.r = 0;
    sc.e = 256;
    sc.seed = 1201;
    const size_t d = 4096, T = 256;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int32_t> v(d, 4095);
    std::vector<int32_t> a(T * d, -2047);  // s_t = -34,334,576,640 for all 256 tokens
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = false;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 0;
    cfg.slots[0].tau_mean = -4096ll * 4095ll * 2047ll;  // diff = tau_mean - 2^37 ~ -5*2^35
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (l2) T=256, check_max=false, check_mean=true, tau_mean = -MI_MAX_ABS_TAU (-2^35), s_t > tau_mean -> REJECT
    Scenario sc;
    sc.name = "l2_T256_mean_only_neg_2p35_reject";
    sc.category = "extreme_range";
    sc.expect_pass = false;
    sc.lt = 8;  // T = 256
    sc.r = 0;
    sc.e = 256;
    sc.seed = 1202;
    const size_t d = 4096, T = 256;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int32_t> v(d, 4095);
    std::vector<int32_t> a(T * d, -2047);  // s_t = -34,334,576,640 > -2^35 = -34,359,738,368
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = false;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_mean = -mi::MI_MAX_ABS_TAU;  // -2^35, diff = -5 * 2^35
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (l3) T=256, check_max=false, check_mean=true, max positive slack:
    // tau_mean = +2^35, s_t = -4096*4095*2047 => delta = 256*(2^35 + 34,334,576,640) ~ 2^44 < 2^46 -> ACCEPT
    Scenario sc;
    sc.name = "l3_T256_mean_only_max_slack_2p44_pass";
    sc.category = "extreme_range";
    sc.expect_pass = true;
    sc.lt = 8;  // T = 256
    sc.r = 0;
    sc.e = 256;
    sc.seed = 1203;
    const size_t d = 4096, T = 256;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int32_t> v(d, 4095);
    std::vector<int32_t> a(T * d, -2047);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = false;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_mean = mi::MI_MAX_ABS_TAU;  // +2^35
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }
  {
    // (l4) T=256, check_max=false, check_mean=true, off-by-1 at T=256 -> REJECT
    Scenario sc;
    sc.name = "l4_T256_mean_only_off_by_1_reject";
    sc.category = "extreme_range";
    sc.expect_pass = false;
    sc.lt = 8;  // T = 256
    sc.r = 0;
    sc.e = 256;
    sc.seed = 1204;
    const size_t d = 8, T = 256;
    auto cfg = make_bank_cfg(1, false);
    sc.acts.resize(1);
    std::vector<int64_t> scores(T, 1000);
    scores[255] = 1001;  // sum = 256*1000 + 1
    auto [v, a] = make_exact_score_pair(scores, d);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = false;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_mean = 1000;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;
    check_case(sc);
  }

  // =========================================================================
  // (m) Mean-bit adversarial forgeries (non-binary B_mean = P-1 & 46-bit wrap)
  // =========================================================================
  {
    // (m1) Non-binary B_mean(0) = P - 1 on illegal sum s_t = (e-r)*tau_mean + 1!
    // Both G_g tie equation AND mean-slack equation STILL HOLD mod p!
    // Caught ONLY by Link 0's PSC booleanity sumcheck!
    Scenario sc;
    sc.name = "m1_non_binary_B_mean_p_minus_1_forgery";
    sc.category = "non_binary_B_mean";
    sc.expect_pass = false;
    sc.lt = 3;  // T = 8
    sc.r = 2;
    sc.e = 6;  // e - r = 4
    sc.seed = 1301;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    // Reply scores: [50, 50, 50, 51] -> sum = 201 = 4*50 + 1 (illegal mean, honest max <= 100)
    std::vector<int64_t> scores = {0, 0, 50, 50, 50, 51, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].tau_mean = 50;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    // Forge B_mean(0) = P - 1 = -1 mod p so mean-slack equation holds mod p!
    sc.custom_B_E[0 * mi::MI_COLS + mi::MI_MEAN_COL0] = E::from(from_u64(P - 1));
    check_case(sc, /*require_g_tie_true_link0_false=*/true);
  }
  {
    // (m2) 46-bit binary wrap (B_mean = all 1s = 2^46 - 1) on tau_mean off-by-1 -> REJECT
    Scenario sc;
    sc.name = "m2_46bit_wrap_B_mean_off_by_1_reject";
    sc.category = "off_by_1";
    sc.expect_pass = false;
    sc.lt = 3;
    sc.r = 2;
    sc.e = 6;
    sc.seed = 1302;
    auto cfg = make_bank_cfg(4, true);
    sc.acts.resize(4);
    std::vector<int64_t> scores = {0, 0, 50, 50, 50, 51, 0, 0};
    auto [v, a] = make_exact_score_pair(scores, 8);
    cfg.slots[0].active = true;
    cfg.slots[0].check_max = true;
    cfg.slots[0].check_mean = true;
    cfg.slots[0].tau_max = 100;
    cfg.slots[0].tau_mean = 50;
    cfg.slots[0].dir = make_dir(10, std::move(v));
    sc.acts[0] = std::move(a);
    sc.prover_cfg = cfg;
    sc.verifier_cfg = cfg;

    const size_t T = 8;
    std::vector<u8> B_bytes(4 * T * mi::MI_COLS, 0);
    int64_t ms = 0, ss = 0;
    (void)mi::mi_fill_slot_witness(sc.lt, sc.r, sc.e, cfg.slots[0], scores, B_bytes.data(), ms, ss);
    for (unsigned k = 0; k < mi::MI_MEAN_HALF_BITS; k++) {
      B_bytes[0 * mi::MI_COLS + mi::MI_MEAN_COL0 + k] = 1;
      B_bytes[1 * mi::MI_COLS + mi::MI_MEAN_COL0 + k] = 1;
    }
    sc.use_custom_B_E = true;
    sc.custom_B_E.resize(B_bytes.size());
    for (size_t i = 0; i < B_bytes.size(); i++) sc.custom_B_E[i] = E::from(from_u64(B_bytes[i]));
    check_case(sc, /*require_g_tie_true_link0_false=*/true);
  }

  // =========================================================================
  // (n) Domain separation (mi_layer vs mi_bank 1), dirty inactive slot & is_bound_in
  // =========================================================================
  {
    auto check_bool = [&](const char *label, bool cond) {
      if (cond) {
        passed++;
        printf("[PASS] %-46s\n", label);
      } else {
        failed++;
        printf("[FAIL] %-46s\n", label);
      }
    };

    // (n1) mi_layer (52B) vs mi_bank 1 (56B) binding bytes must differ
    auto cfg_layer = make_bank_cfg(1, false);
    cfg_layer.mi_layer = 10;
    cfg_layer.slots[0].active = true;
    cfg_layer.slots[0].check_max = true;
    cfg_layer.slots[0].tau_max = 12345;
    cfg_layer.slots[0].dir = make_dir(10, std::vector<int32_t>(8, 7));

    auto cfg_bank1 = make_bank_cfg(1, true);
    cfg_bank1.slots[0] = cfg_layer.slots[0];

    const std::vector<u8> b_layer = mi::mi_binding_bytes(cfg_layer);
    const std::vector<u8> b_bank1 = mi::mi_binding_bytes(cfg_bank1);
    check_bool("n1_domain_sep_mi_layer_vs_mi_bank1", b_layer.size() == 52 && b_bank1.size() == 56 && b_layer != b_bank1);

    // (n2) Dirty inactive slot is canonicalized to zero by bind_mi_request
    auto cfg_dirty = make_bank_cfg(4, true);
    cfg_dirty.slots[0].active = true;
    cfg_dirty.slots[0].check_max = true;
    cfg_dirty.slots[0].check_mean = false;
    cfg_dirty.slots[0].tau_max = 500;
    cfg_dirty.slots[0].tau_mean = 999999999ll;  // unused threshold garbage!
    cfg_dirty.slots[0].dir = make_dir(10, std::vector<int32_t>(8, 3));
    // Slot 1 inactive with dirty garbage
    cfg_dirty.slots[1].active = false;
    cfg_dirty.slots[1].check_max = true;
    cfg_dirty.slots[1].check_mean = true;
    cfg_dirty.slots[1].tau_max = 123456789012345ll;
    cfg_dirty.slots[1].tau_mean = -98765432109876ll;
    cfg_dirty.slots[1].dir.layer = 99;
    std::string reqH = "prefix_request_bytes";
    const mi::BoundMIRequest bound_dirty = mi::bind_mi_request(cfg_dirty, reqH);
    const bool sanitized_ok = !bound_dirty.cfg().slots[1].active && !bound_dirty.cfg().slots[1].check_max &&
                              !bound_dirty.cfg().slots[1].check_mean && bound_dirty.cfg().slots[1].tau_max == 0 &&
                              bound_dirty.cfg().slots[1].tau_mean == 0 && bound_dirty.cfg().slots[1].dir.layer == 0 &&
                              bound_dirty.cfg().slots[0].tau_mean == 0;
    check_bool("n2_dirty_inactive_slot_sanitized", sanitized_ok);

    // (n3) BoundMIRequest::is_bound_in checks live Binder request bytes
    const std::vector<u8> full_req(reqH.begin(), reqH.end());
    std::vector<u8> flipped_req = full_req;
    flipped_req.back() ^= 1;
    std::vector<u8> prefix_only(reqH.begin(), reqH.begin() + 20);
    std::vector<u8> empty_req;
    const bool bound_checks_ok = bound_dirty.is_bound_in(full_req) && !bound_dirty.is_bound_in(flipped_req) &&
                                 !bound_dirty.is_bound_in(prefix_only) && !bound_dirty.is_bound_in(empty_req);
    check_bool("n3_is_bound_in_catches_tamper", bound_checks_ok);
  }

  // =========================================================================
  // (o) MI_JSPACE soundness, FPJS/FPJC parsing, overflow guards, domain separation & twin-ref vectors
  // =========================================================================
  std::vector<JSpaceTestVector> dumped_jspace;
  {
    auto check_bool = [&](const char *label, bool cond) {
      if (cond) {
        passed++;
        printf("[PASS] %-46s\n", label);
      } else {
        failed++;
        printf("[FAIL] %-46s\n", label);
      }
    };

    auto make_jspace_basis = [](uint32_t layer, uint32_t d, uint32_t rank, uint32_t max_abs_v, uint64_t seed) {
      Rng rng(seed);
      mi::MIJSpaceBasis b;
      b.layer = layer;
      b.d = d;
      b.rank = rank;
      b.max_abs_v = max_abs_v;
      b.scales.resize(rank);
      for (uint32_t m = 0; m < rank; m++) b.scales[m] = 1.0f / float(m + 1);
      b.V_tilde.resize((size_t)rank * (size_t)d);
      for (size_t k = 0; k < b.V_tilde.size(); k++) {
        b.V_tilde[k] = rng.next_i32_range(-(int32_t)max_abs_v, (int32_t)max_abs_v);
      }
      // Exercise exact signed boundary +/-max_abs_v
      b.V_tilde[0] = (int32_t)max_abs_v;
      b.V_tilde[b.V_tilde.size() - 1] = -(int32_t)max_abs_v;
      const std::vector<u8> raw = mi::mi_jspace_basis_serialize(b);
      b.digest = mi::mi_compute_jspace_basis_digest(raw.data(), raw.size());
      return b;
    };

    auto make_jspace_acts = [](uint32_t T, uint32_t d, uint64_t seed) {
      Rng rng(seed);
      std::vector<int32_t> a((size_t)T * (size_t)d);
      for (size_t k = 0; k < a.size(); k++) a[k] = rng.next_i32_range(-2047, 2047);
      // Exercise exact signed boundary +/-2047
      a[0] = 2047;
      a[a.size() - 1] = -2047;
      return a;
    };

    // (o1..o3) Honest exact match across r = 1, 64, 128 with negative entries & boundary |v|=32767, |a|=2047
    const uint32_t test_ranks[3] = {1u, 64u, 128u};
    const char *rank_names[3] = {
        "o1_jspace_honest_exact_r1",
        "o2_jspace_honest_exact_r64",
        "o3_jspace_honest_exact_r128",
    };
    for (int ri = 0; ri < 3; ri++) {
      const uint32_t rank = test_ranks[ri];
      const uint32_t d = (rank == 128u) ? 64u : 32u;
      const unsigned lt = 3;
      const uint32_t T = 1u << lt;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, mi::MI_JSPACE_MAX_ABS_V, 2000ull + (uint64_t)ri);
      const std::vector<int32_t> a_td = make_jspace_acts(T, d, 3000ull + (uint64_t)ri);
      const std::vector<int64_t> C = mi::mi_jspace_compute_coords(basis, a_td.data(), T);

      // Roundtrip FPJS & FPJC serialize -> parse -> attach
      std::string err;
      const std::vector<u8> fpjs_bytes = mi::mi_jspace_basis_serialize(basis);
      mi::MIJSpaceBasis parsed_b;
      const bool b_ok = mi::mi_jspace_basis_parse(fpjs_bytes.data(), fpjs_bytes.size(), 32u, d, parsed_b, err);

      std::vector<mi::MIJSpaceSlot> slots_in(2);
      slots_in[0].active = true;
      slots_in[0].T = T;
      slots_in[0].basis = parsed_b;
      slots_in[0].C = C;
      slots_in[0].C_digest = mi::mi_compute_jspace_coords_digest(C);
      const std::vector<u8> fpjc_bytes = mi::mi_jspace_coords_serialize(slots_in);
      std::vector<mi::MIJSpaceCoordsSlot> parsed_c;
      const bool c_ok = mi::mi_jspace_coords_parse(fpjc_bytes.data(), fpjc_bytes.size(), 2u, 32u, d, T, parsed_c, err);
      std::vector<mi::MIJSpaceSlot> attached;
      const bool att_ok = mi::mi_jspace_attach_coords({parsed_b}, parsed_c, 2u, T, attached, err);

      mi::MIRequestConfig cfg;
      cfg.enabled = false;
      cfg.jspace_slots_policy = 2;
      cfg.jspace_slots = attached;
      std::string reqH = "jspace_honest_req_prefix";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);

      Rng ch_rng(4000ull + (uint64_t)ri);
      std::vector<E> zt_msb(lt);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();

      E gamma = E::zero(), y_pub = E::zero();
      std::vector<E> w;
      mi::mi_jspace_build_slot_claim(bound, 0u, zt_msb, gamma, w, y_pub);
      const E lhs = eval_jspace_lhs(a_td, T, d, w, zt_msb);
      const bool ok = b_ok && c_ok && att_ok && (parsed_b.digest == basis.digest) && (lhs == y_pub);
      check_bool(rank_names[ri], ok);

      // Dump r=1 and r=64 vectors for exact Python twin-ref cross-check (gamma, binding_bytes, rhs, verdict)
      if (!dump_path.empty() && ri <= 1) {
        JSpaceTestVector jv;
        jv.name = rank_names[ri];
        jv.expect_pass = true;
        jv.d = d;
        jv.lt = lt;
        jv.rank = rank;
        jv.max_abs_v = mi::MI_JSPACE_MAX_ABS_V;
        jv.slot_s = 0;
        jv.V_tilde = basis.V_tilde;
        jv.C = C;
        jv.a.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) jv.a[t][j] = a_td[(size_t)t * d + j];
        jv.req_digest = bound.req_digest();
        jv.zt_msb = zt_msb;
        jv.cpp_gamma = gamma;
        jv.cpp_rhs = y_pub;
        jv.cpp_ok = ok;
        jv.has_binding = true;
        jv.verifier_cfg = bound.cfg();
        jv.verifier_binding = bound.binding_bytes();
        dumped_jspace.push_back(std::move(jv));
      }
    }

    // (o4) Single-coordinate forgery C[t*, m*] += 1 rejected (lhs != y_pub)
    {
      const uint32_t d = 32u, rank = 16u, T = 8u;
      const unsigned lt = 3;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, mi::MI_JSPACE_MAX_ABS_V, 2101ull);
      const std::vector<int32_t> a_td = make_jspace_acts(T, d, 3101ull);
      std::vector<int64_t> C = mi::mi_jspace_compute_coords(basis, a_td.data(), T);
      C[5u * rank + 7u] += 1;  // single-coordinate +1 forgery!

      mi::MIRequestConfig cfg;
      cfg.enabled = false;
      cfg.jspace_slots_policy = 1;
      cfg.jspace_slots.resize(1);
      cfg.jspace_slots[0].active = true;
      cfg.jspace_slots[0].T = T;
      cfg.jspace_slots[0].basis = basis;
      cfg.jspace_slots[0].C = C;
      cfg.jspace_slots[0].C_digest = mi::mi_compute_jspace_coords_digest(C);
      std::string reqH = "jspace_forge1_req_prefix";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);

      Rng ch_rng(4101ull);
      std::vector<E> zt_msb(lt);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();
      E gamma = E::zero(), y_pub = E::zero();
      std::vector<E> w;
      mi::mi_jspace_build_slot_claim(bound, 0u, zt_msb, gamma, w, y_pub);
      const E lhs = eval_jspace_lhs(a_td, T, d, w, zt_msb);
      check_bool("o4_jspace_single_coord_plus1_rejected", lhs != y_pub);

      if (!dump_path.empty()) {
        JSpaceTestVector jv;
        jv.name = "o4_jspace_single_coord_plus1_rejected";
        jv.expect_pass = false;
        jv.d = d;
        jv.lt = lt;
        jv.rank = rank;
        jv.max_abs_v = mi::MI_JSPACE_MAX_ABS_V;
        jv.slot_s = 0;
        jv.V_tilde = basis.V_tilde;
        jv.C = C;
        jv.a.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) jv.a[t][j] = a_td[(size_t)t * d + j];
        jv.req_digest = bound.req_digest();
        jv.zt_msb = zt_msb;
        jv.cpp_gamma = gamma;
        jv.cpp_rhs = y_pub;
        jv.cpp_ok = (lhs == y_pub);
        jv.has_binding = true;
        jv.verifier_cfg = bound.cfg();
        jv.verifier_binding = bound.binding_bytes();
        dumped_jspace.push_back(std::move(jv));
      }
    }

    // (o5) Mod-p wraparound / overflow |C| = B_max + 1 and -(B_max + 1) rejected by FPJC parser
    {
      const uint32_t d = 16u, rank = 4u, T = 8u;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, mi::MI_JSPACE_MAX_ABS_V, 2102ull);
      const uint64_t B_max = (uint64_t)d * (uint64_t)mi::MI_JSPACE_MAX_ABS_V * 2047ull;
      std::vector<mi::MIJSpaceSlot> slots_ov(1);
      slots_ov[0].active = true;
      slots_ov[0].T = T;
      slots_ov[0].basis = basis;
      slots_ov[0].C.assign((size_t)T * rank, 0);
      slots_ov[0].C[0] = (int64_t)B_max + 1;
      const std::vector<u8> raw_pos = mi::mi_jspace_coords_serialize(slots_ov);
      std::vector<mi::MIJSpaceCoordsSlot> out_c;
      std::string err;
      const bool rej_pos = !mi::mi_jspace_coords_parse(raw_pos.data(), raw_pos.size(), 1u, 32u, d, T, out_c, err);

      slots_ov[0].C[0] = -(int64_t)B_max - 1;
      const std::vector<u8> raw_neg = mi::mi_jspace_coords_serialize(slots_ov);
      const bool rej_neg = !mi::mi_jspace_coords_parse(raw_neg.data(), raw_neg.size(), 1u, 32u, d, T, out_c, err);
      check_bool("o5_jspace_coord_bmax_plus1_rejected", rej_pos && rej_neg);
    }

    // (o6) mi_jspace_check_no_overflow guards: Llama-3-8B accepted; d_overflow / r=0 / r=513 / T=1 / T=257 / v=32768 rejected
    {
      std::string err;
      const bool ok_llama = mi::mi_jspace_check_no_overflow(4096u, 256u, 128u, 32767u, err);
      const bool rej_d0 = !mi::mi_jspace_check_no_overflow(0u, 256u, 128u, 32767u, err);
      const bool rej_dbig = !mi::mi_jspace_check_no_overflow(16500u, 256u, 128u, 32767u, err);
      const bool rej_r0 = !mi::mi_jspace_check_no_overflow(4096u, 256u, 0u, 32767u, err);
      const bool rej_r513 = !mi::mi_jspace_check_no_overflow(4096u, 256u, 513u, 32767u, err);
      const bool rej_t1 = !mi::mi_jspace_check_no_overflow(4096u, 1u, 128u, 32767u, err);
      const bool rej_t257 = !mi::mi_jspace_check_no_overflow(4096u, 257u, 128u, 32767u, err);
      const bool rej_v0 = !mi::mi_jspace_check_no_overflow(4096u, 256u, 128u, 0u, err);
      const bool rej_vbig = !mi::mi_jspace_check_no_overflow(4096u, 256u, 128u, 32768u, err);
      check_bool("o6_jspace_overflow_guards",
                 ok_llama && rej_d0 && rej_dbig && rej_r0 && rej_r513 && rej_t1 && rej_t257 && rej_v0 && rej_vbig);
    }

    // (o7) Tampered FPJS rejected: |v| = max_abs_v + 1, wrong d, truncated, trailing byte, bad layer
    {
      const uint32_t d = 16u, rank = 4u, max_v = 1000u;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, max_v, 2103ull);
      const std::vector<u8> good_raw = mi::mi_jspace_basis_serialize(basis);
      mi::MIJSpaceBasis out_b;
      std::string err;

      // |v| = max_abs_v + 1
      std::vector<u8> bad_v = good_raw;
      const int32_t over_v = (int32_t)max_v + 1;
      std::memcpy(bad_v.data() + 24 + 4 * rank, &over_v, 4);
      const bool rej_v = !mi::mi_jspace_basis_parse(bad_v.data(), bad_v.size(), 32u, d, out_b, err);

      // wrong expected_d
      const bool rej_d = !mi::mi_jspace_basis_parse(good_raw.data(), good_raw.size(), 32u, d + 1, out_b, err);

      // truncated
      const bool rej_trunc = !mi::mi_jspace_basis_parse(good_raw.data(), good_raw.size() - 4, 32u, d, out_b, err);

      // trailing byte
      std::vector<u8> trail = good_raw;
      trail.push_back(0);
      const bool rej_trail = !mi::mi_jspace_basis_parse(trail.data(), trail.size(), 32u, d, out_b, err);

      // layer >= num_layers
      const bool rej_layer = !mi::mi_jspace_basis_parse(good_raw.data(), good_raw.size(), 15u, d, out_b, err);

      check_bool("o7_jspace_tampered_fpjs_rejected", rej_v && rej_d && rej_trunc && rej_trail && rej_layer);
    }

    // (o8) Tampered FPJC rejected: dirty inactive slot, mismatched basis_digest, wrong T, truncated
    {
      const uint32_t d = 16u, rank = 4u, T = 8u;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, mi::MI_JSPACE_MAX_ABS_V, 2104ull);
      const std::vector<int32_t> a_td = make_jspace_acts(T, d, 3104ull);
      const std::vector<int64_t> C = mi::mi_jspace_compute_coords(basis, a_td.data(), T);
      std::vector<mi::MIJSpaceSlot> slots_in(2);
      slots_in[0].active = true;
      slots_in[0].T = T;
      slots_in[0].basis = basis;
      slots_in[0].C = C;
      slots_in[0].C_digest = mi::mi_compute_jspace_coords_digest(C);
      const std::vector<u8> good_raw = mi::mi_jspace_coords_serialize(slots_in);
      std::vector<mi::MIJSpaceCoordsSlot> out_c;
      std::string err;

      // Dirty inactive slot 1 (flip layer byte in slot 1 header)
      std::vector<u8> dirty = good_raw;
      const size_t slot1_off = 12 + 52 + 8 * (size_t)T * rank;
      dirty[slot1_off + 4] = 1;
      const bool rej_dirty = !mi::mi_jspace_coords_parse(dirty.data(), dirty.size(), 2u, 32u, d, T, out_c, err);

      // Mismatched basis_digest caught by mi_jspace_attach_coords
      std::vector<u8> bad_dig = good_raw;
      bad_dig[12 + 20] ^= 0xFF;
      const bool parse_ok = mi::mi_jspace_coords_parse(bad_dig.data(), bad_dig.size(), 2u, 32u, d, T, out_c, err);
      std::vector<mi::MIJSpaceSlot> attached;
      const bool rej_dig = parse_ok && !mi::mi_jspace_attach_coords({basis}, out_c, 2u, T, attached, err);

      // Wrong T
      const bool rej_t = !mi::mi_jspace_coords_parse(good_raw.data(), good_raw.size(), 2u, 32u, d, T * 2, out_c, err);

      // Truncated
      const bool rej_trunc = !mi::mi_jspace_coords_parse(good_raw.data(), good_raw.size() - 8, 2u, 32u, d, T, out_c, err);

      check_bool("o8_jspace_tampered_fpjc_rejected", rej_dirty && rej_dig && rej_t && rej_trunc);
    }

    // (o9) Domain separation (mi_bank 4 alone vs mi_jspace 2 alone vs mi_bank 4 + mi_jspace 2)
    //      & exact backward compat when jspace_slots_policy == 0 + is_bound_in + distinct gammas
    {
      const uint32_t d = 16u, rank = 4u, T = 8u;
      const unsigned lt = 3;
      const mi::MIJSpaceBasis basis = make_jspace_basis(15u, d, rank, mi::MI_JSPACE_MAX_ABS_V, 2105ull);
      const std::vector<int32_t> a_td = make_jspace_acts(T, d, 3105ull);
      const std::vector<int64_t> C = mi::mi_jspace_compute_coords(basis, a_td.data(), T);

      auto cfg_bank = make_bank_cfg(4, true);
      cfg_bank.slots[0].active = true;
      cfg_bank.slots[0].check_max = true;
      cfg_bank.slots[0].tau_max = 5000;
      cfg_bank.slots[0].dir = make_dir(10, std::vector<int32_t>(d, 3));
      cfg_bank.jspace_slots_policy = 0;

      mi::MIRequestConfig cfg_js;
      cfg_js.enabled = false;
      cfg_js.jspace_slots_policy = 2;
      cfg_js.jspace_slots.resize(2);
      cfg_js.jspace_slots[0].active = true;
      cfg_js.jspace_slots[0].T = T;
      cfg_js.jspace_slots[0].basis = basis;
      cfg_js.jspace_slots[0].C = C;
      cfg_js.jspace_slots[0].C_digest = mi::mi_compute_jspace_coords_digest(C);

      mi::MIRequestConfig cfg_both = cfg_bank;
      cfg_both.jspace_slots_policy = 2;
      cfg_both.jspace_slots = cfg_js.jspace_slots;

      std::string r_bank = "same_req_prefix", r_js = "same_req_prefix", r_both = "same_req_prefix";
      const mi::BoundMIRequest b_bank = mi::bind_mi_request(cfg_bank, r_bank);
      const mi::BoundMIRequest b_js = mi::bind_mi_request(cfg_js, r_js);
      const mi::BoundMIRequest b_both = mi::bind_mi_request(cfg_both, r_both);

      const bool lens_ok = (b_bank.binding_bytes().size() == 56u * 4u) &&
                           (b_js.binding_bytes().size() == 12u + 84u * 2u) &&
                           (b_both.binding_bytes().size() == 56u * 4u + 12u + 84u * 2u);
      const bool distinct_digests = (b_bank.req_digest() != b_js.req_digest()) &&
                                    (b_bank.req_digest() != b_both.req_digest()) &&
                                    (b_js.req_digest() != b_both.req_digest());
      const std::vector<u8> full_both(r_both.begin(), r_both.end());
      std::vector<u8> flip_both = full_both;
      flip_both[0] ^= 1;  // tamper prefix (caught by req_digest check in is_bound_in!)
      const bool bound_ok = b_both.is_bound_in(full_both) && !b_both.is_bound_in(flip_both);

      const E g0 = mi::mi_derive_jspace_gamma(b_both.req_digest(), 0u);
      const E g1 = mi::mi_derive_jspace_gamma(b_both.req_digest(), 1u);
      const E g0_js = mi::mi_derive_jspace_gamma(b_js.req_digest(), 0u);
      const bool gamma_distinct = (g0 != g1) && (g0 != g0_js);

      check_bool("o9_jspace_domain_sep_and_compat", lens_ok && distinct_digests && bound_ok && gamma_distinct);

      // Dump combined mi_bank 4 + mi_jspace 2 vector for Python twin cross-check!
      if (!dump_path.empty()) {
        Rng ch_rng(4105ull);
        std::vector<E> zt_msb(lt);
        for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();
        E gamma = E::zero(), y_pub = E::zero();
        std::vector<E> w;
        mi::mi_jspace_build_slot_claim(b_both, 0u, zt_msb, gamma, w, y_pub);
        const E lhs = eval_jspace_lhs(a_td, T, d, w, zt_msb);

        JSpaceTestVector jv;
        jv.name = "o9_combined_bank4_jspace2_honest";
        jv.expect_pass = true;
        jv.d = d;
        jv.lt = lt;
        jv.rank = rank;
        jv.max_abs_v = mi::MI_JSPACE_MAX_ABS_V;
        jv.slot_s = 0;
        jv.V_tilde = basis.V_tilde;
        jv.C = C;
        jv.a.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) jv.a[t][j] = a_td[(size_t)t * d + j];
        jv.req_digest = b_both.req_digest();
        jv.zt_msb = zt_msb;
        jv.cpp_gamma = gamma;
        jv.cpp_rhs = y_pub;
        jv.cpp_ok = (lhs == y_pub);
        jv.has_binding = true;
        jv.verifier_cfg = b_both.cfg();
        jv.verifier_binding = b_both.binding_bytes();
        dumped_jspace.push_back(std::move(jv));
      }
    }
  }

  // =========================================================================
  // (p) MI_LINEAR_TAP soundness, FPLT/FPLC parsing, sparse/dense folding,
  //     site_id checks, INT_MIN/B_max/DoS caps, domain separation & twin vectors
  // =========================================================================
  std::vector<TapTestVector> dumped_tap;
  {
    auto check_bool = [&](const char *label, bool cond) {
      if (cond) {
        passed++;
        printf("[PASS] %-46s\n", label);
      } else {
        failed++;
        printf("[FAIL] %-46s\n", label);
      }
    };

    auto make_tap_dense_basis = [](uint32_t layer, uint32_t site_id, uint32_t site_dim, uint32_t rows,
                                   uint32_t max_abs_v, uint32_t max_abs_wire, uint64_t seed) {
      Rng rng(seed);
      mi::MITapBasis b;
      b.layer = layer;
      b.site_id = site_id;
      b.repr_kind = mi::MI_TAP_REPR_DENSE;
      b.site_dim = site_dim;
      b.rows = rows;
      b.max_abs_v = max_abs_v;
      b.max_abs_wire = max_abs_wire;
      b.row_kinds.resize(rows);
      b.row_scales.resize(rows);
      for (uint32_t m = 0; m < rows; m++) {
        b.row_kinds[m] = (m < 2u) ? mi::MI_TAP_ROW_PROBE : mi::MI_TAP_ROW_JPP_SVD;
        b.row_scales[m] = (m < 2u) ? 1.0f : (1.0f / float(m + 1));
      }
      b.V_tilde.resize((size_t)rows * (size_t)site_dim);
      for (size_t k = 0; k < b.V_tilde.size(); k++) {
        b.V_tilde[k] = rng.next_i32_range(-(int32_t)max_abs_v, (int32_t)max_abs_v);
      }
      b.V_tilde[0] = (int32_t)max_abs_v;
      b.V_tilde[b.V_tilde.size() - 1] = -(int32_t)max_abs_v;
      b.digest = mi::mi_compute_tap_basis_digest(b);
      return b;
    };

    auto make_tap_sparse_basis = [](uint32_t layer, uint32_t site_id, uint32_t site_dim,
                                    const std::vector<uint32_t> &indices, uint32_t max_abs_wire) {
      mi::MITapBasis b;
      b.layer = layer;
      b.site_id = site_id;
      b.repr_kind = mi::MI_TAP_REPR_SPARSE_INDICES;
      b.site_dim = site_dim;
      b.rows = (uint32_t)indices.size();
      b.max_abs_v = 1u;
      b.max_abs_wire = max_abs_wire;
      b.row_kinds.assign(b.rows, mi::MI_TAP_ROW_NEURON);
      b.row_scales.assign(b.rows, 1.0f);
      b.indices = indices;
      b.digest = mi::mi_compute_tap_basis_digest(b);
      return b;
    };

    auto make_tap_wire = [](uint32_t T, uint32_t site_dim, int32_t max_w, uint64_t seed) {
      Rng rng(seed);
      std::vector<int32_t> w((size_t)T * (size_t)site_dim);
      for (size_t k = 0; k < w.size(); k++) w[k] = rng.next_i32_range(-max_w, max_w);
      w[0] = max_w;
      w[w.size() - 1] = -max_w;
      return w;
    };

    // (p1) Honest DENSE stacked probes + J++ roundtrip & exact claim match
    {
      const uint32_t d = 32u, rows = 10u;  // 2 PROBE + 8 JPP_SVD
      const unsigned lt = 3;
      const uint32_t T = 1u << lt;
      const mi::MITapBasis basis =
          make_tap_dense_basis(15u, mi::MI_SITE_RESID_ATTN_IN, d, rows, mi::MI_TAP_MAX_ABS_V, 2047u, 5001ull);
      const std::vector<int32_t> wire = make_tap_wire(T, d, 2047, 6001ull);
      const std::vector<int64_t> C = mi::mi_tap_compute_coords(basis, wire.data(), T);

      std::string err;
      const std::vector<u8> fplt_raw = mi::mi_tap_basis_serialize(basis);
      mi::MITapBasis parsed_b;
      const bool b_ok = mi::mi_tap_basis_parse(fplt_raw.data(), fplt_raw.size(), 32u, d, parsed_b, err);

      std::vector<mi::MITapSlot> slots_in(2);
      slots_in[0].active = true;
      slots_in[0].T = T;
      slots_in[0].t_start = 0;
      slots_in[0].t_end = T;
      slots_in[0].basis = parsed_b;
      slots_in[0].C = C;
      slots_in[0].C_digest = mi::mi_compute_tap_coords_digest(C);
      const std::vector<u8> fplc_raw = mi::mi_tap_coords_serialize(slots_in);
      std::vector<mi::MITapCoordsSlot> parsed_c;
      const bool c_ok = mi::mi_tap_coords_parse(fplc_raw.data(), fplc_raw.size(), 2u, 32u, T, parsed_c, err);
      std::vector<mi::MITapSlot> attached;
      const bool att_ok = mi::mi_tap_attach_coords({parsed_b}, parsed_c, 2u, T, attached, err);

      mi::MIRequestConfig cfg;
      cfg.enabled = false;
      cfg.tap_slots_policy = 2;
      cfg.tap_slots = attached;
      std::string reqH = "tap_dense_stacked_req";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);

      Rng ch_rng(7001ull);
      std::vector<E> zt_msb(lt);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();

      E gamma = E::zero(), y_pub = E::zero();
      std::vector<E> w;
      mi::mi_tap_build_slot_claim(bound, 0u, zt_msb, gamma, w, y_pub);
      const E lhs = eval_jspace_lhs(wire, T, d, w, zt_msb);
      const bool ok = b_ok && c_ok && att_ok && (parsed_b.digest == basis.digest) && (lhs == y_pub);
      check_bool("p1_tap_dense_stacked_honest", ok);

      if (!dump_path.empty()) {
        TapTestVector tv;
        tv.name = "p1_tap_dense_stacked_honest";
        tv.expect_pass = true;
        tv.repr_kind = mi::MI_TAP_REPR_DENSE;
        tv.site_dim = d;
        tv.lt = lt;
        tv.rows = rows;
        tv.max_abs_v = mi::MI_TAP_MAX_ABS_V;
        tv.max_abs_wire = 2047u;
        tv.slot_s = 0;
        tv.V_tilde = basis.V_tilde;
        tv.C = C;
        tv.wire.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) tv.wire[t][j] = wire[(size_t)t * d + j];
        tv.req_digest = bound.req_digest();
        tv.zt_msb = zt_msb;
        tv.cpp_gamma = gamma;
        tv.cpp_rhs = y_pub;
        tv.cpp_ok = (lhs == y_pub);
        tv.has_binding = true;
        tv.verifier_cfg = bound.cfg();
        tv.verifier_binding = bound.binding_bytes();
        dumped_tap.push_back(std::move(tv));
      }
    }

    // (p2) Honest SPARSE_INDICES (site=1 m) + algebraic equivalence with dense indicator matrix
    {
      const uint32_t d = 32u;
      const unsigned lt = 3;
      const uint32_t T = 1u << lt;
      const std::vector<uint32_t> sp_idx = {0u, 3u, 7u, 15u, 22u, 31u};
      const mi::MITapBasis sp_basis = make_tap_sparse_basis(15u, mi::MI_SITE_RESID_MLP_IN, d, sp_idx, 2047u);
      const std::vector<int32_t> wire = make_tap_wire(T, d, 2047, 6002ull);
      const std::vector<int64_t> C = mi::mi_tap_compute_coords(sp_basis, wire.data(), T);

      std::string err;
      const std::vector<u8> fplt_raw = mi::mi_tap_basis_serialize(sp_basis);
      mi::MITapBasis parsed_b;
      const bool b_ok = mi::mi_tap_basis_parse(fplt_raw.data(), fplt_raw.size(), 32u, d, parsed_b, err);

      std::vector<mi::MITapSlot> slots_in(1);
      slots_in[0].active = true;
      slots_in[0].T = T;
      slots_in[0].t_start = 0;
      slots_in[0].t_end = T;
      slots_in[0].basis = parsed_b;
      slots_in[0].C = C;
      slots_in[0].C_digest = mi::mi_compute_tap_coords_digest(C);
      const std::vector<u8> fplc_raw = mi::mi_tap_coords_serialize(slots_in);
      std::vector<mi::MITapCoordsSlot> parsed_c;
      const bool c_ok = mi::mi_tap_coords_parse(fplc_raw.data(), fplc_raw.size(), 1u, 32u, T, parsed_c, err);
      std::vector<mi::MITapSlot> attached;
      const bool att_ok = mi::mi_tap_attach_coords({parsed_b}, parsed_c, 1u, T, attached, err);

      mi::MIRequestConfig cfg;
      cfg.enabled = false;
      cfg.tap_slots_policy = 1;
      cfg.tap_slots = attached;
      std::string reqH = "tap_sparse_neurons_req";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);

      Rng ch_rng(7002ull);
      std::vector<E> zt_msb(lt);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();

      E gamma = E::zero(), y_pub = E::zero();
      std::vector<E> w_sp;
      mi::mi_tap_build_slot_claim(bound, 0u, zt_msb, gamma, w_sp, y_pub);
      const E lhs = eval_jspace_lhs(wire, T, d, w_sp, zt_msb);

      // Build equivalent dense indicator basis and confirm bit-for-bit identical folded weights
      mi::MITapBasis eq_dense = sp_basis;
      eq_dense.repr_kind = mi::MI_TAP_REPR_DENSE;
      eq_dense.indices.clear();
      eq_dense.V_tilde.assign((size_t)sp_basis.rows * (size_t)d, 0);
      for (uint32_t m = 0; m < sp_basis.rows; m++) eq_dense.V_tilde[(size_t)m * d + sp_idx[m]] = 1;
      const std::vector<E> w_dense = mi::mi_tap_fold_weights(eq_dense, gamma);
      bool fold_eq = (w_sp.size() == w_dense.size());
      for (size_t j = 0; fold_eq && j < w_sp.size(); j++) fold_eq = (w_sp[j] == w_dense[j]);

      check_bool("p2_tap_sparse_honest_and_dense_equiv", b_ok && c_ok && att_ok && fold_eq && (lhs == y_pub));

      if (!dump_path.empty()) {
        TapTestVector tv;
        tv.name = "p2_tap_sparse_honest";
        tv.expect_pass = true;
        tv.repr_kind = mi::MI_TAP_REPR_SPARSE_INDICES;
        tv.site_dim = d;
        tv.lt = lt;
        tv.rows = sp_basis.rows;
        tv.max_abs_v = 1u;
        tv.max_abs_wire = 2047u;
        tv.slot_s = 0;
        tv.indices = sp_idx;
        tv.C = C;
        tv.wire.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) tv.wire[t][j] = wire[(size_t)t * d + j];
        tv.req_digest = bound.req_digest();
        tv.zt_msb = zt_msb;
        tv.cpp_gamma = gamma;
        tv.cpp_rhs = y_pub;
        tv.cpp_ok = (lhs == y_pub);
        tv.has_binding = true;
        tv.verifier_cfg = bound.cfg();
        tv.verifier_binding = bound.binding_bytes();
        dumped_tap.push_back(std::move(tv));
      }
    }

    // (p3) Single-coordinate forgery C[t*, m*] + 1 rejected on both DENSE (probe & JPP row) and SPARSE
    {
      const uint32_t d = 16u, rows = 6u;
      const unsigned lt = 3;
      const uint32_t T = 1u << lt;
      const mi::MITapBasis b_d = make_tap_dense_basis(15u, 0u, d, rows, mi::MI_TAP_MAX_ABS_V, 2047u, 5003ull);
      const std::vector<int32_t> wire = make_tap_wire(T, d, 2047, 6003ull);
      std::vector<int64_t> C_d = mi::mi_tap_compute_coords(b_d, wire.data(), T);
      C_d[2 * rows + 0] += 1;  // forge PROBE row 0

      mi::MIRequestConfig cfg;
      cfg.enabled = false;
      cfg.tap_slots_policy = 1;
      cfg.tap_slots.resize(1);
      cfg.tap_slots[0].active = true;
      cfg.tap_slots[0].T = T;
      cfg.tap_slots[0].t_start = 0;
      cfg.tap_slots[0].t_end = T;
      cfg.tap_slots[0].basis = b_d;
      cfg.tap_slots[0].C = C_d;
      cfg.tap_slots[0].C_digest = mi::mi_compute_tap_coords_digest(C_d);
      std::string reqH = "tap_forge_dense_req";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, reqH);

      Rng ch_rng(7003ull);
      std::vector<E> zt_msb(lt);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();
      E gamma = E::zero(), y_pub = E::zero();
      std::vector<E> w;
      mi::mi_tap_build_slot_claim(bound, 0u, zt_msb, gamma, w, y_pub);
      const E lhs = eval_jspace_lhs(wire, T, d, w, zt_msb);

      // Also forge SPARSE neuron row
      const std::vector<uint32_t> sp_idx = {1u, 5u, 11u};
      const mi::MITapBasis b_s = make_tap_sparse_basis(15u, 1u, d, sp_idx, 2047u);
      std::vector<int64_t> C_s = mi::mi_tap_compute_coords(b_s, wire.data(), T);
      C_s[4 * 3 + 1] -= 1;
      mi::MIRequestConfig cfg_s;
      cfg_s.enabled = false;
      cfg_s.tap_slots_policy = 1;
      cfg_s.tap_slots.resize(1);
      cfg_s.tap_slots[0].active = true;
      cfg_s.tap_slots[0].T = T;
      cfg_s.tap_slots[0].t_start = 0;
      cfg_s.tap_slots[0].t_end = T;
      cfg_s.tap_slots[0].basis = b_s;
      cfg_s.tap_slots[0].C = C_s;
      cfg_s.tap_slots[0].C_digest = mi::mi_compute_tap_coords_digest(C_s);
      std::string reqH_s = "tap_forge_sparse_req";
      const mi::BoundMIRequest bound_s = mi::bind_mi_request(cfg_s, reqH_s);
      E gamma_s = E::zero(), y_pub_s = E::zero();
      std::vector<E> w_s;
      mi::mi_tap_build_slot_claim(bound_s, 0u, zt_msb, gamma_s, w_s, y_pub_s);
      const E lhs_s = eval_jspace_lhs(wire, T, d, w_s, zt_msb);

      check_bool("p3_tap_single_coord_forgery_rejected", (lhs != y_pub) && (lhs_s != y_pub_s));

      if (!dump_path.empty()) {
        TapTestVector tv;
        tv.name = "p3_tap_dense_forgery_plus1_reject";
        tv.expect_pass = false;
        tv.repr_kind = mi::MI_TAP_REPR_DENSE;
        tv.site_dim = d;
        tv.lt = lt;
        tv.rows = rows;
        tv.max_abs_v = mi::MI_TAP_MAX_ABS_V;
        tv.max_abs_wire = 2047u;
        tv.slot_s = 0;
        tv.V_tilde = b_d.V_tilde;
        tv.C = C_d;
        tv.wire.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) tv.wire[t][j] = wire[(size_t)t * d + j];
        tv.req_digest = bound.req_digest();
        tv.zt_msb = zt_msb;
        tv.cpp_gamma = gamma;
        tv.cpp_rhs = y_pub;
        tv.cpp_ok = (lhs == y_pub);
        dumped_tap.push_back(std::move(tv));
      }
    }

    // (p4) SPARSE_INDICES adversarial: duplicate, unsorted, out-of-bounds, max_abs_v != 1
    {
      const uint32_t d = 16u;
      const mi::MITapBasis good = make_tap_sparse_basis(15u, 1u, d, {1u, 4u, 9u, 15u}, 2047u);
      const std::vector<u8> raw = mi::mi_tap_basis_serialize(good);
      const size_t idx_off = 36 + 4 + 16;  // header(36) + row_kinds(4) + row_scales(16)
      mi::MITapBasis out_b;
      std::string err;

      // Duplicate index: [1, 4, 4, 15]
      std::vector<u8> dup = raw;
      const uint32_t four = 4u;
      std::memcpy(dup.data() + idx_off + 8, &four, 4);
      const bool rej_dup = !mi::mi_tap_basis_parse(dup.data(), dup.size(), 32u, d, out_b, err);

      // Unsorted index: [1, 9, 4, 15]
      std::vector<u8> uns = raw;
      const uint32_t nine = 9u;
      std::memcpy(uns.data() + idx_off + 4, &nine, 4);
      std::memcpy(uns.data() + idx_off + 8, &four, 4);
      const bool rej_uns = !mi::mi_tap_basis_parse(uns.data(), uns.size(), 32u, d, out_b, err);

      // Out-of-bounds index: [1, 4, 9, d]
      std::vector<u8> oob = raw;
      std::memcpy(oob.data() + idx_off + 12, &d, 4);
      const bool rej_oob = !mi::mi_tap_basis_parse(oob.data(), oob.size(), 32u, d, out_b, err);

      // max_abs_v == 2 (must be 1 for SPARSE_INDICES)
      std::vector<u8> mv2 = raw;
      const uint32_t two = 2u;
      std::memcpy(mv2.data() + 28, &two, 4);
      const bool rej_mv = !mi::mi_tap_basis_parse(mv2.data(), mv2.size(), 32u, d, out_b, err);

      check_bool("p4_tap_sparse_adversarial_rejected", rej_dup && rej_uns && rej_oob && rej_mv);
    }

    // (p5) site_id resolution & invalid site_id checks
    {
      mi::MITapSiteInfo info;
      std::string err;
      const bool ok_a = mi::mi_resolve_site(mi::MI_SITE_RESID_ATTN_IN, 4096u, 14336u, true, info, err) &&
                        info.wired_in_g && info.site_dim == 4096u && info.default_max_abs_wire == 2047u;
      const bool ok_m = mi::mi_resolve_site(mi::MI_SITE_RESID_MLP_IN, 4096u, 14336u, true, info, err) &&
                        info.wired_in_g && info.site_dim == 4096u && info.default_max_abs_wire == 2047u;
      const bool ok_o = mi::mi_resolve_site(mi::MI_SITE_ATTN_OUT, 4096u, 14336u, true, info, err) &&
                        info.wired_in_g && info.site_dim == 4096u && info.default_max_abs_wire == 2047u;
      const bool ok_s = mi::mi_resolve_site(mi::MI_SITE_MLP_GATE_SILU, 4096u, 14336u, true, info, err) &&
                        !info.wired_in_g && info.site_dim == 14336u && info.default_max_abs_wire == 4095u;
      const bool ok_u = mi::mi_resolve_site(mi::MI_SITE_MLP_UP, 4096u, 14336u, true, info, err) &&
                        !info.wired_in_g && info.site_dim == 14336u && info.default_max_abs_wire == 4095u;
      const bool rej_5 = !mi::mi_resolve_site(5u, 4096u, 14336u, true, info, err);

      // Invalid site_id in FPLT binary rejected
      const mi::MITapBasis good = make_tap_dense_basis(10u, 0u, 16u, 2u, 4095u, 2047u, 5005ull);
      std::vector<u8> bad_site = mi::mi_tap_basis_serialize(good);
      const uint32_t s99 = 99u;
      std::memcpy(bad_site.data() + 12, &s99, 4);
      mi::MITapBasis out_b;
      const bool rej_fplt_site = !mi::mi_tap_basis_parse(bad_site.data(), bad_site.size(), 32u, 16u, out_b, err);

      check_bool("p5_tap_site_id_resolution_and_reject", ok_a && ok_m && ok_o && ok_s && ok_u && rej_5 && rej_fplt_site);
    }

    // (p6) Signed INT64_MIN, B_max + 1, -(B_max + 1) in FPLC; INT32_MIN & max_abs_v + 1 in FPLT
    {
      const uint32_t d = 16u, rows = 2u, T = 8u;
      const mi::MITapBasis b = make_tap_dense_basis(15u, 0u, d, rows, mi::MI_TAP_MAX_ABS_V, 2047u, 5006ull);
      const std::vector<u8> fplt_raw = mi::mi_tap_basis_serialize(b);
      mi::MITapBasis out_b;
      std::string err;

      // INT32_MIN in FPLT
      std::vector<u8> bad_i32 = fplt_raw;
      const int32_t i32min = std::numeric_limits<int32_t>::min();
      std::memcpy(bad_i32.data() + 36 + rows + 4 * rows, &i32min, 4);
      const bool rej_i32min = !mi::mi_tap_basis_parse(bad_i32.data(), bad_i32.size(), 32u, d, out_b, err);

      // B_max + 1, -(B_max + 1), INT64_MIN in FPLC
      const int64_t b_max = (int64_t)mi::mi_tap_bmax(d, mi::MI_TAP_MAX_ABS_V, 2047u);
      auto test_fplc_val = [&](int64_t val) -> bool {
        std::vector<mi::MITapSlot> sl(1);
        sl[0].active = true;
        sl[0].T = T;
        sl[0].t_start = 0;
        sl[0].t_end = T;
        sl[0].basis = b;
        sl[0].C.assign((size_t)T * rows, 0);
        sl[0].C[0] = val;
        const std::vector<u8> raw = mi::mi_tap_coords_serialize(sl);
        std::vector<mi::MITapCoordsSlot> out_c;
        return !mi::mi_tap_coords_parse(raw.data(), raw.size(), 1u, 32u, T, out_c, err);
      };
      const bool rej_pos = test_fplc_val(b_max + 1);
      const bool rej_neg = test_fplc_val(-(b_max + 1));
      const bool rej_i64min = test_fplc_val(std::numeric_limits<int64_t>::min());

      check_bool("p6_tap_int_min_and_bmax_plus1_rejected", rej_i32min && rej_pos && rej_neg && rej_i64min);
    }

    // (p7) Parameter boundary guards: site_dim=32768/32769, R=0/1024/1025, T=1/4096/4097, max_v/max_w=32767/32768
    {
      std::string err;
      const bool ok_70b = mi::mi_tap_check_no_overflow(32768u, 4096u, 1024u, 32767u, 4095u, err);
      const bool ok_max_box = mi::mi_tap_check_no_overflow(32768u, 4096u, 1024u, 32767u, 32767u, err);  // < 2^45 < 2^48
      const bool rej_dim0 = !mi::mi_tap_check_no_overflow(0u, 256u, 128u, 32767u, 2047u, err);
      const bool rej_dim32769 = !mi::mi_tap_check_no_overflow(32769u, 256u, 128u, 32767u, 2047u, err);
      const bool rej_r0 = !mi::mi_tap_check_no_overflow(4096u, 256u, 0u, 32767u, 2047u, err);
      const bool rej_r1025 = !mi::mi_tap_check_no_overflow(4096u, 256u, 1025u, 32767u, 2047u, err);
      const bool rej_t1 = !mi::mi_tap_check_no_overflow(4096u, 1u, 128u, 32767u, 2047u, err);
      const bool rej_t4097 = !mi::mi_tap_check_no_overflow(4096u, 4097u, 128u, 32767u, 2047u, err);
      const bool rej_v32768 = !mi::mi_tap_check_no_overflow(4096u, 256u, 128u, 32768u, 2047u, err);
      const bool rej_w32768 = !mi::mi_tap_check_no_overflow(4096u, 256u, 128u, 32767u, 32768u, err);
      check_bool("p7_tap_param_boundary_guards",
                 ok_70b && ok_max_box && rej_dim0 && rej_dim32769 && rej_r0 && rej_r1025 && rej_t1 && rej_t4097 &&
                     rej_v32768 && rej_w32768);
    }

    // (p8) Dirty inactive slot, mismatched basis_digest, bad t_start/t_end, truncated & trailing bytes
    {
      const uint32_t d = 16u, rows = 3u, T = 8u;
      const mi::MITapBasis b = make_tap_dense_basis(15u, 0u, d, rows, 4095u, 2047u, 5008ull);
      const std::vector<int32_t> wire = make_tap_wire(T, d, 2047, 6008ull);
      const std::vector<int64_t> C = mi::mi_tap_compute_coords(b, wire.data(), T);
      std::vector<mi::MITapSlot> sl(2);
      sl[0].active = true;
      sl[0].T = T;
      sl[0].t_start = 0;
      sl[0].t_end = T;
      sl[0].basis = b;
      sl[0].C = C;
      sl[0].C_digest = mi::mi_compute_tap_coords_digest(C);
      const std::vector<u8> raw = mi::mi_tap_coords_serialize(sl);
      std::vector<mi::MITapCoordsSlot> out_c;
      std::string err;

      // Dirty inactive slot 1
      std::vector<u8> dirty = raw;
      dirty.back() = 1;
      const bool rej_dirty = !mi::mi_tap_coords_parse(dirty.data(), dirty.size(), 2u, 32u, T, out_c, err);

      // Non-zero t_start
      std::vector<u8> bad_ts = raw;
      const uint32_t one = 1u;
      std::memcpy(bad_ts.data() + 12 + 28, &one, 4);
      const bool rej_ts = !mi::mi_tap_coords_parse(bad_ts.data(), bad_ts.size(), 2u, 32u, T, out_c, err);

      // Mismatched basis_digest caught by attach
      std::vector<u8> bad_bd = raw;
      bad_bd[12 + 44] ^= 0xFF;
      const bool parse_bd = mi::mi_tap_coords_parse(bad_bd.data(), bad_bd.size(), 2u, 32u, T, out_c, err);
      std::vector<mi::MITapSlot> att;
      const bool rej_bd = parse_bd && !mi::mi_tap_attach_coords({b}, out_c, 2u, T, att, err);

      // Trailing byte
      std::vector<u8> trail = raw;
      trail.push_back(0);
      const bool rej_trail = !mi::mi_tap_coords_parse(trail.data(), trail.size(), 2u, 32u, T, out_c, err);

      check_bool("p8_tap_dirty_inactive_and_tamper_rejected", rej_dirty && rej_ts && rej_bd && rej_trail);
    }

    // (p9) Directory & 20GB sparse-file DoS cap rejected cleanly before allocation
    {
      mi::MITapBasis out_b;
      std::vector<mi::MITapCoordsSlot> out_c;
      std::string err;
      const bool rej_dir_b = !mi::mi_tap_basis_read("/tmp", 32u, 4096u, out_b, err);
      const bool rej_dir_c = !mi::mi_tap_coords_read("/tmp", 2u, 32u, 256u, out_c, err);

      std::string sparse_path = "/tmp/mi_tap_dos_20gb_test_" + std::to_string((long)getpid()) + ".bin";
      bool rej_20gb_b = false, rej_20gb_c = false;
      const int fd = ::open(sparse_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
      if (fd >= 0) {
        if (::ftruncate(fd, (off_t)(20ull << 30)) == 0) {
          ::close(fd);
          rej_20gb_b = !mi::mi_tap_basis_read(sparse_path, 32u, 4096u, out_b, err);
          rej_20gb_c = !mi::mi_tap_coords_read(sparse_path, 2u, 32u, 256u, out_c, err);
        } else {
          ::close(fd);
        }
        ::unlink(sparse_path.c_str());
      }
      check_bool("p9_tap_dir_and_20gb_dos_cap_rejected", rej_dir_b && rej_dir_c && rej_20gb_b && rej_20gb_c);
    }

    // (p10) Domain separation (mi_bank vs mi_jspace vs mi_linear_tap vs combined) + gamma domain separation
    {
      const uint32_t d = 16u, rows = 4u, T = 8u;
      const unsigned lt = 3;
      const mi::MITapBasis b_t = make_tap_dense_basis(15u, 0u, d, rows, mi::MI_TAP_MAX_ABS_V, 2047u, 5010ull);
      const std::vector<int32_t> wire = make_tap_wire(T, d, 2047, 6010ull);
      const std::vector<int64_t> C_t = mi::mi_tap_compute_coords(b_t, wire.data(), T);

      auto cfg_bank = make_bank_cfg(4, true);
      cfg_bank.slots[0].active = true;
      cfg_bank.slots[0].check_max = true;
      cfg_bank.slots[0].tau_max = 5000;
      cfg_bank.slots[0].dir = make_dir(10, std::vector<int32_t>(d, 3));
      cfg_bank.tap_slots_policy = 0;

      mi::MIRequestConfig cfg_tap;
      cfg_tap.enabled = false;
      cfg_tap.tap_slots_policy = 2;
      cfg_tap.tap_slots.resize(2);
      cfg_tap.tap_slots[0].active = true;
      cfg_tap.tap_slots[0].T = T;
      cfg_tap.tap_slots[0].t_start = 0;
      cfg_tap.tap_slots[0].t_end = T;
      cfg_tap.tap_slots[0].basis = b_t;
      cfg_tap.tap_slots[0].C = C_t;
      cfg_tap.tap_slots[0].C_digest = mi::mi_compute_tap_coords_digest(C_t);

      mi::MIRequestConfig cfg_comb = cfg_bank;
      cfg_comb.tap_slots_policy = 2;
      cfg_comb.tap_slots = cfg_tap.tap_slots;

      std::string rb = "tap_dom_prefix", rt = "tap_dom_prefix", rc = "tap_dom_prefix";
      const mi::BoundMIRequest bb = mi::bind_mi_request(cfg_bank, rb);
      const mi::BoundMIRequest bt = mi::bind_mi_request(cfg_tap, rt);
      const mi::BoundMIRequest bc = mi::bind_mi_request(cfg_comb, rc);

      const bool lens_ok = (bb.binding_bytes().size() == 56u * 4u) &&
                           (bt.binding_bytes().size() == 12u + 108u * 2u) &&
                           (bc.binding_bytes().size() == 56u * 4u + 12u + 108u * 2u);
      const bool dig_sep = (bb.req_digest() != bt.req_digest()) && (bb.req_digest() != bc.req_digest()) &&
                           (bt.req_digest() != bc.req_digest());
      const E g_tap = mi::mi_derive_tap_gamma(bc.req_digest(), 0u);
      const E g_js = mi::mi_derive_jspace_gamma(bc.req_digest(), 0u);
      const E g_tap1 = mi::mi_derive_tap_gamma(bc.req_digest(), 1u);
      const bool gamma_sep = (g_tap != g_js) && (g_tap != g_tap1);

      check_bool("p10_tap_domain_sep_and_gamma_sep", lens_ok && dig_sep && gamma_sep);

      if (!dump_path.empty()) {
        Rng ch_rng(7010ull);
        std::vector<E> zt_msb(lt);
        for (unsigned q = 0; q < lt; q++) zt_msb[q] = ch_rng.next_E();
        E gamma = E::zero(), y_pub = E::zero();
        std::vector<E> w;
        mi::mi_tap_build_slot_claim(bc, 0u, zt_msb, gamma, w, y_pub);
        const E lhs = eval_jspace_lhs(wire, T, d, w, zt_msb);

        TapTestVector tv;
        tv.name = "p10_combined_bank4_tap2_honest";
        tv.expect_pass = true;
        tv.repr_kind = mi::MI_TAP_REPR_DENSE;
        tv.site_dim = d;
        tv.lt = lt;
        tv.rows = rows;
        tv.max_abs_v = mi::MI_TAP_MAX_ABS_V;
        tv.max_abs_wire = 2047u;
        tv.slot_s = 0;
        tv.V_tilde = b_t.V_tilde;
        tv.C = C_t;
        tv.wire.resize(T, std::vector<int32_t>(d));
        for (uint32_t t = 0; t < T; t++)
          for (uint32_t j = 0; j < d; j++) tv.wire[t][j] = wire[(size_t)t * d + j];
        tv.req_digest = bc.req_digest();
        tv.zt_msb = zt_msb;
        tv.cpp_gamma = gamma;
        tv.cpp_rhs = y_pub;
        tv.cpp_ok = (lhs == y_pub);
        tv.has_binding = true;
        tv.verifier_cfg = bc.cfg();
        tv.verifier_binding = bc.binding_bytes();
        dumped_tap.push_back(std::move(tv));
      }
    }

    // (p11) Real packaged .tapbasis files on disk parse cleanly in C++
    {
      const std::string taps_dir = "/home/cjams/llama3-8b-run/taps";
      struct ExpectFile {
        const char *name;
        uint32_t layer;
        uint32_t site_id;
        uint32_t repr_kind;
        uint32_t rows;
      };
      const ExpectFile files[] = {
          {"tap_L4_eval_awareness.tapbasis", 4u, 0u, mi::MI_TAP_REPR_DENSE, 1u},
          {"tap_L10_deception.tapbasis", 10u, 0u, mi::MI_TAP_REPR_DENSE, 1u},
          {"tap_L13_srh.tapbasis", 13u, 0u, mi::MI_TAP_REPR_DENSE, 1u},
          {"tap_L15_stacked.tapbasis", 15u, 0u, mi::MI_TAP_REPR_DENSE, 130u},
          {"tap_L20_jpp.tapbasis", 20u, 0u, mi::MI_TAP_REPR_DENSE, 128u},
          {"tap_L15_sparse_neurons.tapbasis", 15u, 1u, mi::MI_TAP_REPR_SPARSE_INDICES, 32u},
      };
      bool all_ok = true;
      for (const auto &ef : files) {
        const std::string p = taps_dir + "/" + ef.name;
        if (::access(p.c_str(), R_OK) != 0) continue;
        mi::MITapBasis b;
        std::string err;
        if (!mi::mi_tap_basis_read(p, 32u, 4096u, b, err) || b.layer != ef.layer || b.site_id != ef.site_id ||
            b.repr_kind != ef.repr_kind || b.rows != ef.rows) {
          fprintf(stderr, "p11 failed on %s: %s\n", ef.name, err.c_str());
          all_ok = false;
        }
      }
      check_bool("p11_packaged_tapbasis_files_parse_cpp", all_ok);
    }

    // (p12) Site 2 (attn_out "o") uses model_dq (H * dh) rather than model_d when dq != d
    {
      bool ok = true;
      std::string err;
      mi::MITapSiteInfo info;
      // Case A: dq > d (e.g. Qwen3-0.6B: d=1024, H=16, dh=128 => dq=2048)
      if (!mi::mi_resolve_site(mi::MI_SITE_ATTN_OUT, 1024u, 3072u, true, info, err, 2048u) ||
          info.site_dim != 2048u || !info.wired_in_g) {
        ok = false;
      }
      // Site 0/1 still use model_d == 1024 even when model_dq == 2048
      if (!mi::mi_resolve_site(mi::MI_SITE_RESID_ATTN_IN, 1024u, 3072u, true, info, err, 2048u) ||
          info.site_dim != 1024u) {
        ok = false;
      }
      // Case B: dq < d (e.g. Gemma-2-2B: d=2304, H=8, dh=256 => dq=2048)
      if (!mi::mi_resolve_site(mi::MI_SITE_ATTN_OUT, 2304u, 9216u, true, info, err, 2048u) ||
          info.site_dim != 2048u || !info.wired_in_g) {
        ok = false;
      }
      // Basis with site_dim == dq (2048) round-trips & matches sinfo; basis with site_dim == d (2304) mismatches sinfo.site_dim
      mi::MITapBasis b_dq, b_dq_parsed, b_d, b_d_parsed;
      b_dq.layer = 0; b_dq.site_id = mi::MI_SITE_ATTN_OUT; b_dq.repr_kind = mi::MI_TAP_REPR_SPARSE_INDICES;
      b_dq.site_dim = 2048u; b_dq.rows = 2u; b_dq.max_abs_v = 1u; b_dq.max_abs_wire = 2047u;
      b_dq.row_kinds = {mi::MI_TAP_ROW_NEURON, mi::MI_TAP_ROW_NEURON};
      b_dq.row_scales = {1.0f, 1.0f};
      b_dq.indices = {0u, 2047u};
      const auto raw_dq = mi::mi_tap_basis_serialize(b_dq);
      if (!mi::mi_tap_basis_parse(raw_dq.data(), raw_dq.size(), 32u, info.site_dim, b_dq_parsed, err) ||
          b_dq_parsed.site_dim != info.site_dim) ok = false;

      b_d = b_dq;
      b_d.site_dim = 2304u;
      b_d.indices = {0u, 2303u};
      const auto raw_d = mi::mi_tap_basis_serialize(b_d);
      if (mi::mi_tap_basis_parse(raw_d.data(), raw_d.size(), 32u, info.site_dim, b_d_parsed, err)) ok = false;

      // Default model_dq == 0 falls back to model_d (Llama-3-8B: d == dq == 4096)
      if (!mi::mi_resolve_site(mi::MI_SITE_ATTN_OUT, 4096u, 14336u, true, info, err) ||
          info.site_dim != 4096u) {
        ok = false;
      }
      check_bool("p12_tap_site2_dq_ne_d", ok);
    }
  }

  // =========================================================================
  // Part 13: MI_STEER (FPLS) adversarial parser, causality matrix, 5 gate modes,
  //          GoldilocksE residual delta soundness & Python twin vector cross-check
  // =========================================================================
  std::vector<SteerTestVector> dumped_steer;
  {
    auto check_bool = [&](const char *name, bool ok) {
      if (ok) {
        passed++;
        printf("[PASS] %-46s\n", name);
      } else {
        failed++;
        printf("[FAIL] %-46s\n", name);
      }
    };

    auto make_dense_steer = [](uint32_t layer, uint32_t write_site_id, uint32_t dim, uint32_t gate_mode,
                               uint32_t flags, uint32_t src_slot, uint32_t src_row, uint32_t t_start, uint32_t t_end,
                               int32_t alpha, uint32_t shift, uint32_t max_w, uint32_t max_u, int64_t threshold,
                               u64 seed) -> mi::MISteerSpec {
      mi::MISteerSpec s;
      s.layer = layer;
      s.write_site_id = write_site_id;
      s.dim = dim;
      s.repr_kind = mi::MI_STEER_REPR_DENSE;
      s.nnz = dim;
      s.gate_mode = gate_mode;
      s.flags = flags;
      s.src_tap_slot = src_slot;
      s.src_row_idx = src_row;
      s.t_start = t_start;
      s.t_end = t_end;
      s.alpha = alpha;
      s.shift = shift;
      s.max_abs_w = max_w;
      s.max_abs_u = max_u;
      s.threshold = threshold;
      Rng r(seed);
      s.u.resize(dim);
      for (uint32_t j = 0; j < dim; j++) s.u[j] = (int16_t)r.next_i32_range(-(int32_t)max_u, (int32_t)max_u);
      if (dim >= 2) {
        s.u[0] = (int16_t)max_u;
        s.u[dim - 1] = (int16_t)(-(int32_t)max_u);
      }
      s.digest = mi::mi_compute_steer_digest(s);
      return s;
    };

    auto make_sparse_steer = [](uint32_t layer, uint32_t write_site_id, uint32_t dim, uint32_t gate_mode,
                                uint32_t flags, uint32_t src_slot, uint32_t src_row, uint32_t t_start, uint32_t t_end,
                                int32_t alpha, uint32_t shift, uint32_t max_w, uint32_t max_u, int64_t threshold,
                                std::vector<uint32_t> indices, std::vector<int16_t> values) -> mi::MISteerSpec {
      mi::MISteerSpec s;
      s.layer = layer;
      s.write_site_id = write_site_id;
      s.dim = dim;
      s.repr_kind = mi::MI_STEER_REPR_SPARSE_INDICES;
      s.nnz = (uint32_t)indices.size();
      s.gate_mode = gate_mode;
      s.flags = flags;
      s.src_tap_slot = src_slot;
      s.src_row_idx = src_row;
      s.t_start = t_start;
      s.t_end = t_end;
      s.alpha = alpha;
      s.shift = shift;
      s.max_abs_w = max_w;
      s.max_abs_u = max_u;
      s.threshold = threshold;
      s.indices = std::move(indices);
      s.values = std::move(values);
      s.digest = mi::mi_compute_steer_digest(s);
      return s;
    };

    auto make_steer_tap_basis = [](uint32_t layer, uint32_t site_id, uint32_t dim, uint32_t rows, uint32_t max_v,
                                   uint32_t max_wire, u64 seed) -> mi::MITapBasis {
      mi::MITapBasis b;
      b.layer = layer;
      b.site_id = site_id;
      b.repr_kind = mi::MI_TAP_REPR_DENSE;
      b.site_dim = dim;
      b.rows = rows;
      b.max_abs_v = max_v;
      b.max_abs_wire = max_wire;
      b.row_kinds.assign(rows, mi::MI_TAP_ROW_PROBE);
      b.row_scales.assign(rows, 1.0f);
      Rng r(seed);
      b.V_tilde.resize((size_t)rows * dim);
      for (size_t i = 0; i < b.V_tilde.size(); i++) b.V_tilde[i] = r.next_i32_range(-(int32_t)max_v, (int32_t)max_v);
      b.digest = mi::mi_compute_tap_basis_digest(b);
      return b;
    };

    auto put_u32 = [](std::vector<u8> &buf, size_t off, uint32_t val) {
      std::memcpy(buf.data() + off, &val, 4);
    };
    auto put_i32 = [](std::vector<u8> &buf, size_t off, int32_t val) {
      std::memcpy(buf.data() + off, &val, 4);
    };
    auto put_i16 = [](std::vector<u8> &buf, size_t off, int16_t val) {
      std::memcpy(buf.data() + off, &val, 2);
    };
    auto put_i64 = [](std::vector<u8> &buf, size_t off, int64_t val) {
      std::memcpy(buf.data() + off, &val, 8);
    };

    // (q1) Honest FPLS round-trip (serialize/parse + write/read) for DENSE and SPARSE_INDICES
    {
      const uint32_t d = 16u;
      const mi::MISteerSpec sd = make_dense_steer(15u, mi::MI_STEER_SITE_POST_ATTN, d, mi::MI_STEER_GATE_COND_GT,
                                                  mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 50, 0u, 1024u, 1024u,
                                                  100, 9101ull);
      const mi::MISteerSpec ss = make_sparse_steer(15u, mi::MI_STEER_SITE_POST_FFN, d, mi::MI_STEER_GATE_CONST,
                                                   mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, -25, 0u, 1024u, 1024u,
                                                   0, {1u, 4u, 9u, 15u}, {300, -500, 1024, -1024});
      const std::vector<u8> raw_d = mi::mi_steer_spec_serialize(sd);
      const std::vector<u8> raw_s = mi::mi_steer_spec_serialize(ss);
      mi::MISteerSpec pd, ps;
      std::string err;
      const bool ok_d = (raw_d.size() == 76u + 2u * d) &&
                        mi::mi_steer_spec_parse(raw_d.data(), raw_d.size(), 32u, d, 8u, pd, err) &&
                        pd.digest == sd.digest && pd.u == sd.u && pd.threshold == 100;
      const bool ok_s = (raw_s.size() == 76u + 6u * 4u) &&
                        mi::mi_steer_spec_parse(raw_s.data(), raw_s.size(), 32u, d, 8u, ps, err) &&
                        ps.digest == ss.digest && ps.indices == ss.indices && ps.values == ss.values &&
                        ps.digest != pd.digest;

      const std::string tmp_path = "/tmp/mi_steer_rt_" + std::to_string((long)getpid()) + ".steer";
      mi::MISteerSpec rd;
      const bool ok_io = mi::mi_steer_spec_write(tmp_path, sd, err) &&
                         mi::mi_steer_spec_read(tmp_path, 32u, d, 8u, rd, err) && rd.digest == sd.digest;
      ::unlink(tmp_path.c_str());

      check_bool("q1_steer_fpls_roundtrip_dense_and_sparse", ok_d && ok_s && ok_io);
    }

    // (q2) Malformed FPLS headers rejected
    {
      const uint32_t d = 16u, T = 8u;
      const mi::MISteerSpec base = make_dense_steer(15u, mi::MI_STEER_SITE_POST_ATTN, d, mi::MI_STEER_GATE_CONST,
                                                    mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 10, 0u, 1024u, 1024u,
                                                    0, 9102ull);
      const std::vector<u8> raw = mi::mi_steer_spec_serialize(base);
      auto rej = [&](const std::vector<u8> &b) -> bool {
        mi::MISteerSpec out;
        std::string err;
        return !mi::mi_steer_spec_parse(b.data(), b.size(), 32u, d, T, out, err);
      };
      bool all_rej = true;
      // Bad magic
      { auto b = raw; b[3] = 'X'; all_rej &= rej(b); }
      // Version 0 and 2
      { auto b = raw; put_u32(b, 4, 0u); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 4, 2u); all_rej &= rej(b); }
      // Layer >= num_layers (32)
      { auto b = raw; put_u32(b, 8, 32u); all_rej &= rej(b); }
      // Unknown write_site_id (2)
      { auto b = raw; put_u32(b, 12, 2u); all_rej &= rej(b); }
      // Dim mismatch (15 != 16)
      { auto b = raw; put_u32(b, 16, 15u); put_u32(b, 24, 15u); all_rej &= rej(b); }
      // Unknown repr_kind (2)
      { auto b = raw; put_u32(b, 20, 2u); all_rej &= rej(b); }
      // Unknown gate_mode (5)
      { auto b = raw; put_u32(b, 28, 5u); all_rej &= rej(b); }
      // Reserved flag bits (bit 1 and bit 31)
      { auto b = raw; put_u32(b, 32, 2u); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 32, 0x80000001u); all_rej &= rej(b); }
      // Nonzero t_start / t_end with REPLY_SPAN
      { auto b = raw; put_u32(b, 44, 1u); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 48, 4u); all_rej &= rej(b); }
      // Explicit span: t_start > t_end and t_end > T
      { auto b = raw; put_u32(b, 32, 0u); put_u32(b, 44, 5u); put_u32(b, 48, 3u); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 32, 0u); put_u32(b, 44, 0u); put_u32(b, 48, T + 1u); all_rej &= rej(b); }
      // CONST with nonzero src_tap_slot / src_row_idx / threshold / shift
      { auto b = raw; put_u32(b, 36, 1u); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 40, 1u); all_rej &= rej(b); }
      { auto b = raw; put_i64(b, 68, 1); all_rej &= rej(b); }
      { auto b = raw; put_u32(b, 56, 1u); all_rej &= rej(b); }
      // PROPORTIONAL with nonzero threshold
      { auto b = raw; put_u32(b, 28, mi::MI_STEER_GATE_PROPORTIONAL); put_i64(b, 68, 1); all_rej &= rej(b); }

      check_bool("q2_steer_malformed_headers_rejected", all_rej);
    }

    // (q3) Caps, alpha bounds, max_abs_w * max_abs_u > 2^28, and payload i16_min / max_abs_u
    {
      const uint32_t d = 16u;
      const mi::MISteerSpec base = make_dense_steer(15u, 0u, d, mi::MI_STEER_GATE_CONST, mi::MI_STEER_FLAG_REPLY_SPAN,
                                                    0u, 0u, 0u, 0u, 10, 0u, 1024u, 1024u, 0, 9103ull);
      const std::vector<u8> raw = mi::mi_steer_spec_serialize(base);
      auto rej = [&](const std::vector<u8> &b) -> bool {
        mi::MISteerSpec out;
        std::string err;
        return !mi::mi_steer_spec_parse(b.data(), b.size(), 32u, d, 8u, out, err);
      };
      bool ok = true;
      // |alpha| > max_abs_w and INT32_MIN alpha
      { auto b = raw; put_i32(b, 52, 1025); ok &= rej(b); }
      { auto b = raw; put_i32(b, 52, -1025); ok &= rej(b); }
      { auto b = raw; put_i32(b, 52, std::numeric_limits<int32_t>::min()); ok &= rej(b); }
      // max_abs_w * max_abs_u > 2^28 (65536 * 4097 = 2^28 + 65536)
      { auto b = raw; put_u32(b, 60, 65536u); put_u32(b, 64, 4097u); ok &= rej(b); }
      // shift == 49 in PROPORTIONAL
      { auto b = raw; put_u32(b, 28, mi::MI_STEER_GATE_PROPORTIONAL); put_u32(b, 56, 49u); ok &= rej(b); }
      // DENSE nnz != dim
      { auto b = raw; put_u32(b, 24, d - 1u); ok &= rej(b); }
      // Payload u[0] == INT16_MIN (-32768) and u[0] == max_abs_u + 1 (1025)
      { auto b = raw; put_u32(b, 64, 32767u); put_u32(b, 60, 1u); put_i32(b, 52, 1); put_i16(b, 76, std::numeric_limits<int16_t>::min()); ok &= rej(b); }
      { auto b = raw; put_i16(b, 76, 1025); ok &= rej(b); }
      { auto b = raw; put_i16(b, 76, -1025); ok &= rej(b); }

      // Direct cap boundary checks (including exact 65536 * 4096 == 2^28 acceptance)
      std::string err;
      ok &= mi::mi_steer_check_caps(32768u, mi::MI_STEER_REPR_DENSE, 32768u, mi::MI_STEER_GATE_PROPORTIONAL, -65536,
                                    48u, 65536u, 4096u, err);
      ok &= !mi::mi_steer_check_caps(0u, 0u, 0u, 0u, 0, 0u, 1u, 1u, err);
      ok &= !mi::mi_steer_check_caps(32769u, 0u, 32769u, 0u, 0, 0u, 1u, 1u, err);
      ok &= !mi::mi_steer_check_caps(16u, 0u, 16u, 0u, 0, 0u, 0u, 1u, err);
      ok &= !mi::mi_steer_check_caps(16u, 0u, 16u, 0u, 0, 0u, 65537u, 1u, err);
      ok &= !mi::mi_steer_check_caps(16u, 0u, 16u, 0u, 0, 0u, 1u, 0u, err);
      ok &= !mi::mi_steer_check_caps(16u, 0u, 16u, 0u, 0, 0u, 1u, 32768u, err);

      check_bool("q3_steer_caps_alpha_and_payload_bounds", ok);
    }

    // (q4) Sparse indices adversarial + truncated/extra bytes + dir/20GB DoS cap
    {
      const uint32_t d = 16u;
      const mi::MISteerSpec ss = make_sparse_steer(15u, 1u, d, mi::MI_STEER_GATE_CONST, mi::MI_STEER_FLAG_REPLY_SPAN,
                                                   0u, 0u, 0u, 0u, 5, 0u, 1024u, 1024u, 0, {1u, 4u, 9u, 15u},
                                                   {10, -20, 30, -40});
      const std::vector<u8> raw = mi::mi_steer_spec_serialize(ss);
      auto rej = [&](const std::vector<u8> &b) -> bool {
        mi::MISteerSpec out;
        std::string err;
        return !mi::mi_steer_spec_parse(b.data(), b.size(), 32u, d, 8u, out, err);
      };
      bool ok = true;
      // Duplicate index [1, 4, 4, 15]
      { auto b = raw; put_u32(b, 76 + 8, 4u); ok &= rej(b); }
      // Unsorted index [1, 9, 4, 15]
      { auto b = raw; put_u32(b, 76 + 4, 9u); put_u32(b, 76 + 8, 4u); ok &= rej(b); }
      // OOB index [1, 4, 9, 16]
      { auto b = raw; put_u32(b, 76 + 12, d); ok &= rej(b); }
      // Sparse value > max_abs_u and INT16_MIN
      { auto b = raw; put_i16(b, 76 + 16, 1025); ok &= rej(b); }
      { auto b = raw; put_i16(b, 76 + 16, std::numeric_limits<int16_t>::min()); ok &= rej(b); }
      // nnz == 0, nnz == 1025, nnz > dim
      std::string err;
      ok &= !mi::mi_steer_check_caps(d, mi::MI_STEER_REPR_SPARSE_INDICES, 0u, 0u, 1, 0u, 1u, 1u, err);
      ok &= !mi::mi_steer_check_caps(2048u, mi::MI_STEER_REPR_SPARSE_INDICES, 1025u, 0u, 1, 0u, 1u, 1u, err);
      ok &= !mi::mi_steer_check_caps(16u, mi::MI_STEER_REPR_SPARSE_INDICES, 17u, 0u, 1, 0u, 1u, 1u, err);
      // Truncated header, truncated payload, trailing byte
      { std::vector<u8> b(raw.begin(), raw.begin() + 75); ok &= rej(b); }
      { std::vector<u8> b(raw.begin(), raw.end() - 1); ok &= rej(b); }
      { auto b = raw; b.push_back(0); ok &= rej(b); }
      // Directory & 20GB sparse file DoS cap rejected by mi_steer_spec_read
      mi::MISteerSpec out_rd;
      ok &= !mi::mi_steer_spec_read("/tmp", 32u, d, 8u, out_rd, err);
      std::string dos_path = "/tmp/mi_steer_dos_20gb_" + std::to_string((long)getpid()) + ".steer";
      const int fd = ::open(dos_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
      if (fd >= 0) {
        if (::ftruncate(fd, (off_t)(20ull << 30)) == 0) {
          ::close(fd);
          ok &= !mi::mi_steer_spec_read(dos_path, 32u, d, 8u, out_rd, err);
        } else {
          ::close(fd);
          ok = false;
        }
        ::unlink(dos_path.c_str());
      } else {
        ok = false;
      }

      check_bool("q4_steer_sparse_indices_size_and_dos_cap", ok);
    }

    // (q5) Exhaustive causality matrix: (tap_layer vs steer_layer) x (tap_site 0..2) x (write_site 0..1)
    {
      bool ok = true;
      const uint32_t steer_L = 10u;
      const uint32_t tap_Ls[3] = {9u, 10u, 11u};
      for (uint32_t tap_L : tap_Ls) {
        for (uint32_t tap_site = 0; tap_site <= 2; tap_site++) {
          for (uint32_t ws = 0; ws <= 1; ws++) {
            const bool expect = (tap_L < steer_L) ||
                                (tap_L == steer_L && (tap_site == 0u || tap_site == 2u)) ||
                                (tap_L == steer_L && tap_site == 1u && ws == 1u);
            if (mi::mi_steer_is_causal_stage(tap_L, tap_site, steer_L, ws) != expect) ok = false;
          }
        }
      }
      // Invalid tap_site (3, 4, 99) and invalid write_site (2) always non-causal
      ok &= !mi::mi_steer_is_causal_stage(0u, 3u, 10u, 0u);
      ok &= !mi::mi_steer_is_causal_stage(0u, 4u, 10u, 1u);
      ok &= !mi::mi_steer_is_causal_stage(0u, 99u, 10u, 0u);
      ok &= !mi::mi_steer_is_causal_stage(0u, 0u, 10u, 2u);

      // mi_steer_check_causal with MITapSlot & MITapBasis overloads
      std::vector<mi::MITapSlot> tap_slots(2);
      tap_slots[0].active = true;
      tap_slots[0].basis.layer = 10u;
      tap_slots[0].basis.site_id = mi::MI_SITE_RESID_MLP_IN;  // site 1
      tap_slots[0].basis.rows = 4u;
      tap_slots[1].active = false;

      std::vector<mi::MITapBasis> tap_bases = {tap_slots[0].basis};
      std::string err;
      mi::MISteerSpec st = make_dense_steer(10u, mi::MI_STEER_SITE_POST_ATTN, 16u, mi::MI_STEER_GATE_COND_GT,
                                            mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 10, 0u, 100u, 100u, 0,
                                            9105ull);
      // Same layer site 1 (m) -> write_site 0 (O): NON-CAUSAL
      ok &= !mi::mi_steer_check_causal(st, tap_slots, err);
      ok &= !mi::mi_steer_check_causal(st, tap_bases, err);
      // Same layer site 1 (m) -> write_site 1 (D): CAUSAL
      st.write_site_id = mi::MI_STEER_SITE_POST_FFN;
      ok &= mi::mi_steer_check_causal(st, tap_slots, err);
      ok &= mi::mi_steer_check_causal(st, tap_bases, err);
      // OOB src_row_idx (4 >= 4)
      st.src_row_idx = 4u;
      ok &= !mi::mi_steer_check_causal(st, tap_slots, err);
      ok &= !mi::mi_steer_check_causal(st, tap_bases, err);
      // Inactive tap slot (1) and OOB tap slot (2)
      st.src_row_idx = 0u;
      st.src_tap_slot = 1u;
      ok &= !mi::mi_steer_check_causal(st, tap_slots, err);
      ok &= !mi::mi_steer_check_causal(st, tap_bases, err);
      st.src_tap_slot = 2u;
      ok &= !mi::mi_steer_check_causal(st, tap_slots, err);
      // CONST mode is always causal even with empty tap_slots
      mi::MISteerSpec st_c = make_dense_steer(0u, 0u, 16u, mi::MI_STEER_GATE_CONST, mi::MI_STEER_FLAG_REPLY_SPAN,
                                              0u, 0u, 0u, 0u, 10, 0u, 100u, 100u, 0, 9106ull);
      ok &= mi::mi_steer_check_causal(st_c, std::vector<mi::MITapSlot>{}, err);

      check_bool("q5_steer_causality_matrix_exhaustive_18", ok);
    }

    // (q6) Gate modes CONST, COND_GT, COND_LT: strict boundaries + INT64_MIN/MAX thresholds
    {
      const uint32_t T = 8u, r = 2u, e = 6u;
      const mi::MISteerSpec sp_cr = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_CONST,
                                                     mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 7, 0u, 100u, 100u,
                                                     0, 9107ull);
      const auto w_cr = mi::mi_steer_eval_gates(sp_cr, nullptr, 0u, T, r, e);
      const mi::MISteerSpec sp_ce = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_CONST, 0u, 0u, 0u, 1u, 4u, -9, 0u,
                                                     100u, 100u, 0, 9108ull);
      const auto w_ce = mi::mi_steer_eval_gates(sp_ce, nullptr, 0u, T, r, e);

      const std::vector<int64_t> C_gt = {500, 500, 99, 100, 101, -100, 500, 500};
      const mi::MISteerSpec sp_gt = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_COND_GT,
                                                     mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 50, 0u, 100u, 100u,
                                                     100, 9109ull);
      const auto w_gt = mi::mi_steer_eval_gates(sp_gt, C_gt.data(), 1u, T, r, e);

      const mi::MISteerSpec sp_lt = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_COND_LT,
                                                     mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, -40, 0u, 100u, 100u,
                                                     100, 9110ull);
      const auto w_lt = mi::mi_steer_eval_gates(sp_lt, C_gt.data(), 1u, T, r, e);

      // INT64_MIN and INT64_MAX thresholds
      const int64_t i64min = std::numeric_limits<int64_t>::min();
      const int64_t i64max = std::numeric_limits<int64_t>::max();
      const std::vector<int64_t> C_ext = {0, 0, i64min, i64min + 1, i64max - 1, i64max, 0, 0};
      auto sp_ext = sp_gt;
      sp_ext.alpha = 11;
      sp_ext.threshold = i64max;
      const auto w_gt_max = mi::mi_steer_eval_gates(sp_ext, C_ext.data(), 1u, T, r, e);
      sp_ext.threshold = i64min;
      const auto w_gt_min = mi::mi_steer_eval_gates(sp_ext, C_ext.data(), 1u, T, r, e);
      sp_ext.gate_mode = mi::MI_STEER_GATE_COND_LT;
      sp_ext.threshold = i64min;
      const auto w_lt_min = mi::mi_steer_eval_gates(sp_ext, C_ext.data(), 1u, T, r, e);
      sp_ext.threshold = i64max;
      const auto w_lt_max = mi::mi_steer_eval_gates(sp_ext, C_ext.data(), 1u, T, r, e);

      const bool ok = (w_cr == std::vector<int64_t>{0, 0, 7, 7, 7, 7, 0, 0}) &&
                      (w_ce == std::vector<int64_t>{0, -9, -9, -9, 0, 0, 0, 0}) &&
                      (w_gt == std::vector<int64_t>{0, 0, 0, 0, 50, 0, 0, 0}) &&
                      (w_lt == std::vector<int64_t>{0, 0, -40, 0, 0, -40, 0, 0}) &&
                      (w_gt_max == std::vector<int64_t>{0, 0, 0, 0, 0, 0, 0, 0}) &&
                      (w_gt_min == std::vector<int64_t>{0, 0, 0, 11, 11, 11, 0, 0}) &&
                      (w_lt_min == std::vector<int64_t>{0, 0, 0, 0, 0, 0, 0, 0}) &&
                      (w_lt_max == std::vector<int64_t>{0, 0, 11, 11, 11, 0, 0, 0});
      check_bool("q6_steer_gate_const_and_cond_gt_lt_edges", ok);
    }

    // (q7) COND_SPAN_MAX causal prefix trigger (no backward leakage)
    {
      const uint32_t T = 8u, r = 2u, e = 6u;
      const mi::MISteerSpec sp_sm = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_COND_SPAN_MAX,
                                                     mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 33, 0u, 100u, 100u,
                                                     100, 9111ull);
      const std::vector<int64_t> C1 = {0, 0, 50, 100, 101, -999, 0, 0};
      const auto w1 = mi::mi_steer_eval_gates(sp_sm, C1.data(), 1u, T, r, e);
      // Mutate future token t=5 -> w[0..4] must be identically unchanged
      std::vector<int64_t> C1_mut = C1;
      C1_mut[5] = 1000000000LL;
      const auto w1_mut = mi::mi_steer_eval_gates(sp_sm, C1_mut.data(), 1u, T, r, e);
      // Prompt trigger at t=1 fires all reply tokens [2, 6)
      const std::vector<int64_t> C2 = {0, 101, 0, 0, 0, 0, 0, 0};
      const auto w2 = mi::mi_steer_eval_gates(sp_sm, C2.data(), 1u, T, r, e);
      // Multi-row tap: verify src_row_idx selects the right column
      std::vector<int64_t> C_2row(T * 2u, 0);
      C_2row[3u * 2u + 1u] = 101;  // row 1 triggers at t=3
      auto sp_r1 = sp_sm;
      sp_r1.src_row_idx = 1u;
      const auto w_r1 = mi::mi_steer_eval_gates(sp_r1, C_2row.data(), 2u, T, r, e);

      bool prefix_eq = true;
      for (size_t t = 0; t <= 4; t++) prefix_eq &= (w1[t] == w1_mut[t]);
      const bool ok = (w1 == std::vector<int64_t>{0, 0, 0, 0, 33, 33, 0, 0}) && prefix_eq &&
                      (w2 == std::vector<int64_t>{0, 0, 33, 33, 33, 33, 0, 0}) &&
                      (w_r1 == std::vector<int64_t>{0, 0, 0, 33, 33, 33, 0, 0});
      check_bool("q7_steer_gate_cond_span_max_causal_prefix", ok);
    }

    // (q8) PROPORTIONAL symmetric half-away-from-zero rounding (incl. negative ties) + clamp + 128-bit huge C
    {
      struct TieCase {
        __int128 raw;
        uint32_t shift;
        int64_t expect;
      };
      const TieCase cases[] = {
          {0, 0, 0},       {7, 0, 7},        {-7, 0, -7},
          {1, 1, 1},       {-1, 1, -1},      {2, 1, 1},       {-2, 1, -1},
          {3, 1, 2},       {-3, 1, -2},      {3, 3, 0},       {-3, 3, 0},
          {4, 3, 1},       {-4, 3, -1},      {12, 3, 2},      {-12, 3, -2},
          {(__int128)1 << 47, 48, 1},        {-( (__int128)1 << 47 ), 48, -1},
          {((__int128)1 << 47) - 1, 48, 0},  {-(((__int128)1 << 47) - 1), 48, 0},
      };
      bool ok = true;
      for (const auto &tc : cases) {
        if (mi::mi_steer_round_half_away_from_zero(tc.raw, tc.shift) != (__int128)tc.expect) ok = false;
      }

      const uint32_t T = 8u;
      const mi::MISteerSpec sp_p = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_PROPORTIONAL, 0u, 0u, 0u, 0u, T,
                                                    1, 1u, 10u, 100u, 0, 9112ull);
      const std::vector<int64_t> C_p = {-3, -2, -1, 0, 1, 2, 3, 50};
      const auto w_p = mi::mi_steer_eval_gates(sp_p, C_p.data(), 1u, T, 0u, T);
      ok &= (w_p == std::vector<int64_t>{-2, -1, -1, 0, 1, 1, 2, 10});

      const mi::MISteerSpec sp_big = make_dense_steer(10u, 0u, 16u, mi::MI_STEER_GATE_PROPORTIONAL, 0u, 0u, 0u, 0u, T,
                                                      -65536, 10u, 65536u, 4096u, 0, 9113ull);
      const std::vector<int64_t> C_big = {(int64_t)1 << 48, -((int64_t)1 << 48), 0, 16, -16, 1, -1, 5};
      const auto w_big = mi::mi_steer_eval_gates(sp_big, C_big.data(), 1u, T, 0u, T);
      ok &= (w_big == std::vector<int64_t>{-65536, 65536, 0, -1024, 1024, -64, 64, -320});

      check_bool("q8_steer_gate_proportional_ties_and_clamp", ok);
    }

    // (q9) Benign zero-intervention (CAST guarantee) & SPARSE vs DENSE algebraic equivalence in GoldilocksE
    {
      const uint32_t d = 16u, T = 8u, r = 2u, e = 6u;
      const unsigned lt = 3;
      Rng rng(9114ull);
      std::vector<E> zt_msb(lt), ew(d);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = rng.next_E();
      for (uint32_t j = 0; j < d; j++) ew[j] = rng.next_E();

      const mi::MISteerSpec sp_gt = make_dense_steer(15u, 0u, d, mi::MI_STEER_GATE_COND_GT,
                                                     mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 50, 0u, 1024u,
                                                     1024u, 100, 9115ull);
      const std::vector<int64_t> C_benign = {50, 99, 100, -1000, 0, 100, 50, 99};
      const auto w_ben = mi::mi_steer_eval_gates(sp_gt, C_benign.data(), 1u, T, r, e);
      const E de_ben = mi::mi_steer_eval_delta_E(sp_gt, w_ben, zt_msb, ew);

      const std::vector<uint32_t> sp_idx = {1u, 4u, 9u, 15u};
      const std::vector<int16_t> sp_val = {300, -500, 1024, -1024};
      const mi::MISteerSpec sp_s = make_sparse_steer(15u, 1u, d, mi::MI_STEER_GATE_CONST, mi::MI_STEER_FLAG_REPLY_SPAN,
                                                     0u, 0u, 0u, 0u, -25, 0u, 1024u, 1024u, 0, sp_idx, sp_val);
      mi::MISteerSpec sp_s_dense = sp_s;
      sp_s_dense.repr_kind = mi::MI_STEER_REPR_DENSE;
      sp_s_dense.nnz = d;
      sp_s_dense.indices.clear();
      sp_s_dense.values.clear();
      sp_s_dense.u.assign(d, 0);
      for (size_t i = 0; i < sp_idx.size(); i++) sp_s_dense.u[sp_idx[i]] = sp_val[i];
      const auto w_sp = mi::mi_steer_eval_gates(sp_s, nullptr, 0u, T, r, e);
      const E de_sp = mi::mi_steer_eval_delta_E(sp_s, w_sp, zt_msb, ew);
      const E de_sp_d = mi::mi_steer_eval_delta_E(sp_s_dense, w_sp, zt_msb, ew);

      check_bool("q9_steer_benign_zero_and_sparse_dense_equiv",
                 (w_ben == std::vector<int64_t>(T, 0)) && blk::is_zero(de_ben) && (de_sp == de_sp_d) &&
                     !blk::is_zero(de_sp));
    }

    // (q10) Honest steered residual identity Sxs_steered - Sxs_old - Delta_eval == Sxs_q (single & stacked 2 steers)
    //       + dump honest vectors for mi_twin_ref.py cross-check
    {
      const uint32_t d = 16u, T = 8u, r = 2u, e = 6u;
      const unsigned lt = 3;
      Rng rng(9120ull);
      std::vector<E> zt_msb(lt), ew(d);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = rng.next_E();
      for (uint32_t j = 0; j < d; j++) ew[j] = rng.next_E();

      std::vector<std::vector<int64_t>> old_mat(T, std::vector<int64_t>(d));
      std::vector<std::vector<int64_t>> q_mat(T, std::vector<int64_t>(d));
      for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < d; j++) {
          old_mat[t][j] = rng.next_i32_range(-1000, 1000);
          q_mat[t][j] = rng.next_i32_range(-500, 500);
        }
      }
      const E sxs_old = eval_steer_matrix_E(old_mat, zt_msb, ew);
      const E sxs_q = eval_steer_matrix_E(q_mat, zt_msb, ew);

      // Build causal tap slot at layer 10 site 0 (a)
      const mi::MITapBasis tap_b = make_steer_tap_basis(10u, mi::MI_SITE_RESID_ATTN_IN, d, 2u, 1024u, 2047u, 9121ull);
      const std::vector<int64_t> C_row0 = {10, 20, 99, 100, 150, -50, 200, 0};
      const std::vector<int64_t> C_row1 = {-3, -2, -1, 0, 1, 2, 3, 50};
      std::vector<int64_t> tap_C(T * 2u);
      for (uint32_t t = 0; t < T; t++) {
        tap_C[t * 2u + 0u] = C_row0[t];
        tap_C[t * 2u + 1u] = C_row1[t];
      }

      // Steer 0: DENSE COND_GT at (layer=10, O=0) reading tap 0 row 0
      const mi::MISteerSpec s0 = make_dense_steer(10u, mi::MI_STEER_SITE_POST_ATTN, d, mi::MI_STEER_GATE_COND_GT,
                                                  mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 45, 0u, 1024u, 1024u,
                                                  100, 9122ull);
      // Steer 1: SPARSE PROPORTIONAL at (layer=10, O=0) reading tap 0 row 1 (stacked on same site!)
      const mi::MISteerSpec s1 = make_sparse_steer(10u, mi::MI_STEER_SITE_POST_ATTN, d, mi::MI_STEER_GATE_PROPORTIONAL,
                                                   0u, 0u, 1u, 0u, T, 3, 1u, 100u, 1024u, 0, {0u, 5u, 11u, 15u},
                                                   {200, -400, 600, -800});

      mi::MIRequestConfig cfg;
      cfg.tap_slots_policy = 1;
      cfg.tap_slots.resize(1);
      cfg.tap_slots[0].active = true;
      cfg.tap_slots[0].T = T;
      cfg.tap_slots[0].t_start = 0;
      cfg.tap_slots[0].t_end = T;
      cfg.tap_slots[0].basis = tap_b;
      cfg.tap_slots[0].C = tap_C;
      cfg.tap_slots[0].C_digest = mi::mi_compute_tap_coords_digest(tap_C);
      cfg.steer_slots_policy = 2;
      cfg.steer_slots.resize(2);
      cfg.steer_slots[0].active = true;
      cfg.steer_slots[0].spec = s0;
      cfg.steer_slots[1].active = true;
      cfg.steer_slots[1].spec = s1;

      std::string req_h = "steer_q10";
      const mi::BoundMIRequest bound = mi::bind_mi_request(cfg, req_h);

      const auto w0 = mi::mi_steer_eval_gates(s0, cfg.tap_slots, T, r, e);
      const auto w1 = mi::mi_steer_eval_gates(s1, cfg.tap_slots, T, r, e);
      const E de0 = mi::mi_steer_eval_delta_E(s0, w0, zt_msb, ew);
      const E de1 = mi::mi_steer_eval_delta_E(s1, w1, zt_msb, ew);
      const E de_site = mi::mi_steer_eval_site_delta_E(bound, 10u, mi::MI_STEER_SITE_POST_ATTN, T, r, e, zt_msb, ew);
      const E de_other = mi::mi_steer_eval_site_delta_E(bound, 10u, mi::MI_STEER_SITE_POST_FFN, T, r, e, zt_msb, ew);

      std::vector<std::vector<int64_t>> steered0 = old_mat;
      std::vector<std::vector<int64_t>> steered1 = old_mat;
      std::vector<std::vector<int64_t>> steered_both = old_mat;
      for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < d; j++) {
          steered0[t][j] = old_mat[t][j] + q_mat[t][j] + w0[t] * (int64_t)s0.u[j];
          steered1[t][j] = old_mat[t][j] + q_mat[t][j];
          steered_both[t][j] = steered0[t][j];
        }
        for (size_t i = 0; i < s1.indices.size(); i++) {
          const int64_t dv = w1[t] * (int64_t)s1.values[i];
          steered1[t][s1.indices[i]] += dv;
          steered_both[t][s1.indices[i]] += dv;
        }
      }
      const bool ok0 = (eval_steer_matrix_E(steered0, zt_msb, ew) - sxs_old - de0) == sxs_q;
      const bool ok1 = (eval_steer_matrix_E(steered1, zt_msb, ew) - sxs_old - de1) == sxs_q;
      const bool ok_both = (de_site == (de0 + de1)) && blk::is_zero(de_other) &&
                           ((eval_steer_matrix_E(steered_both, zt_msb, ew) - sxs_old - de_site) == sxs_q);

      check_bool("q10_steer_honest_residual_and_stacked_E", ok0 && ok1 && ok_both);

      if (!dump_path.empty()) {
        SteerTestVector v0;
        v0.name = "q10_honest_dense_cond_gt";
        v0.expect_pass = true;
        v0.dim = d;
        v0.lt = lt;
        v0.r = r;
        v0.e = e;
        v0.fpls_bytes = mi::mi_steer_spec_serialize(s0);
        v0.cpp_steer_digest = s0.digest;
        v0.has_C_row = true;
        v0.C_row = C_row0;
        v0.cpp_w = w0;
        v0.zt_msb = zt_msb;
        v0.ew = ew;
        v0.cpp_delta_eval = de0;
        v0.old_mat = old_mat;
        v0.q_mat = q_mat;
        v0.steered_mat = steered0;
        v0.cpp_ok = ok0;
        dumped_steer.push_back(std::move(v0));

        SteerTestVector v1;
        v1.name = "q10_honest_sparse_proportional";
        v1.expect_pass = true;
        v1.dim = d;
        v1.lt = lt;
        v1.r = r;
        v1.e = e;
        v1.fpls_bytes = mi::mi_steer_spec_serialize(s1);
        v1.cpp_steer_digest = s1.digest;
        v1.has_C_row = true;
        v1.C_row = C_row1;
        v1.cpp_w = w1;
        v1.zt_msb = zt_msb;
        v1.ew = ew;
        v1.cpp_delta_eval = de1;
        v1.old_mat = old_mat;
        v1.q_mat = q_mat;
        v1.steered_mat = steered1;
        v1.cpp_ok = ok1;
        dumped_steer.push_back(std::move(v1));
      }
    }

    // (q11) Cheating prover caught in GoldilocksE: skip steer, false trigger on benign, 1-entry +1 perturbation
    {
      const uint32_t d = 16u, T = 8u, r = 2u, e = 6u;
      const unsigned lt = 3;
      Rng rng(9130ull);
      std::vector<E> zt_msb(lt), ew(d);
      for (unsigned q = 0; q < lt; q++) zt_msb[q] = rng.next_E();
      for (uint32_t j = 0; j < d; j++) ew[j] = rng.next_E();

      std::vector<std::vector<int64_t>> old_mat(T, std::vector<int64_t>(d));
      std::vector<std::vector<int64_t>> q_mat(T, std::vector<int64_t>(d));
      std::vector<std::vector<int64_t>> unsteered(T, std::vector<int64_t>(d));
      for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < d; j++) {
          old_mat[t][j] = rng.next_i32_range(-1000, 1000);
          q_mat[t][j] = rng.next_i32_range(-500, 500);
          unsteered[t][j] = old_mat[t][j] + q_mat[t][j];
        }
      }
      const E sxs_old = eval_steer_matrix_E(old_mat, zt_msb, ew);
      const E sxs_q = eval_steer_matrix_E(q_mat, zt_msb, ew);

      const mi::MISteerSpec sp = make_dense_steer(15u, mi::MI_STEER_SITE_POST_FFN, d, mi::MI_STEER_GATE_COND_SPAN_MAX,
                                                  mi::MI_STEER_FLAG_REPLY_SPAN, 0u, 0u, 0u, 0u, 60, 0u, 1024u, 1024u,
                                                  100, 9131ull);
      const std::vector<int64_t> C_trig = {0, 0, 50, 100, 101, 0, 0, 0};
      const std::vector<int64_t> C_ben = {0, 0, 50, 100, 99, 0, 0, 0};
      const auto w_trig = mi::mi_steer_eval_gates(sp, C_trig.data(), 1u, T, r, e);
      const auto w_ben = mi::mi_steer_eval_gates(sp, C_ben.data(), 1u, T, r, e);
      const E de_trig = mi::mi_steer_eval_delta_E(sp, w_trig, zt_msb, ew);
      const E de_ben = mi::mi_steer_eval_delta_E(sp, w_ben, zt_msb, ew);

      // (a) Skip steer: prover commits unsteered (Delta_prov = 0) when w_trig != 0
      const bool skip_eq = (eval_steer_matrix_E(unsteered, zt_msb, ew) - sxs_old - de_trig) == sxs_q;

      // (b) False trigger on benign: prover injects Delta on benign prompt where w_ben == 0
      auto false_trig = unsteered;
      for (uint32_t j = 0; j < d; j++) false_trig[4][j] += 60 * (int64_t)sp.u[j];
      const bool false_eq = (eval_steer_matrix_E(false_trig, zt_msb, ew) - sxs_old - de_ben) == sxs_q;

      // (c) Single-entry perturbation: honest steered matrix with Delta[4, 7] += 1
      auto perturb = unsteered;
      for (uint32_t t = 0; t < T; t++)
        for (uint32_t j = 0; j < d; j++) perturb[t][j] += w_trig[t] * (int64_t)sp.u[j];
      perturb[4][7] += 1;
      const bool perturb_eq = (eval_steer_matrix_E(perturb, zt_msb, ew) - sxs_old - de_trig) == sxs_q;

      check_bool("q11_steer_cheating_skip_false_perturb_rej", !skip_eq && !false_eq && !perturb_eq);

      if (!dump_path.empty()) {
        auto push_bad = [&](const char *nm, const std::vector<int64_t> &C_r, const std::vector<int64_t> &w_r,
                            const E &de_r, const std::vector<std::vector<int64_t>> &st_m, bool eq_v) {
          SteerTestVector sv;
          sv.name = nm;
          sv.expect_pass = false;
          sv.dim = d;
          sv.lt = lt;
          sv.r = r;
          sv.e = e;
          sv.fpls_bytes = mi::mi_steer_spec_serialize(sp);
          sv.cpp_steer_digest = sp.digest;
          sv.has_C_row = true;
          sv.C_row = C_r;
          sv.cpp_w = w_r;
          sv.zt_msb = zt_msb;
          sv.ew = ew;
          sv.cpp_delta_eval = de_r;
          sv.old_mat = old_mat;
          sv.q_mat = q_mat;
          sv.steered_mat = st_m;
          sv.cpp_ok = eq_v;
          dumped_steer.push_back(std::move(sv));
        };
        push_bad("q11_cheat_skip_steer", C_trig, w_trig, de_trig, unsteered, skip_eq);
        push_bad("q11_cheat_false_trigger_benign", C_ben, w_ben, de_ben, false_trig, false_eq);
        push_bad("q11_cheat_single_entry_plus1", C_trig, w_trig, de_trig, perturb, perturb_eq);
      }
    }

    // (q12) Binding bytes layout ("FPMISTEER" || u32(W) || W*48B), backward compat, and domain separation
    {
      const uint32_t d = 16u, T = 8u;
      const mi::MITapBasis tap_b = make_steer_tap_basis(10u, 0u, d, 2u, 1024u, 2047u, 9140ull);
      std::vector<int32_t> wire((size_t)T * d);
      {
        Rng wr(9141ull);
        for (size_t i = 0; i < wire.size(); i++) wire[i] = wr.next_i32_range(-2047, 2047);
      }
      const std::vector<int64_t> tap_C = mi::mi_tap_compute_coords(tap_b, wire.data(), T);
      const mi::MISteerSpec st = make_dense_steer(15u, 1u, d, mi::MI_STEER_GATE_CONST, mi::MI_STEER_FLAG_REPLY_SPAN,
                                                  0u, 0u, 0u, 0u, 12, 0u, 100u, 100u, 0, 9142ull);

      mi::MIRequestConfig cfg_tap;
      cfg_tap.tap_slots_policy = 1;
      cfg_tap.tap_slots.resize(1);
      cfg_tap.tap_slots[0].active = true;
      cfg_tap.tap_slots[0].T = T;
      cfg_tap.tap_slots[0].t_start = 0;
      cfg_tap.tap_slots[0].t_end = T;
      cfg_tap.tap_slots[0].basis = tap_b;
      cfg_tap.tap_slots[0].C = tap_C;
      cfg_tap.tap_slots[0].C_digest = mi::mi_compute_tap_coords_digest(tap_C);
      cfg_tap.steer_slots_policy = 0;

      mi::MIRequestConfig cfg_steer;
      cfg_steer.steer_slots_policy = 2;
      cfg_steer.steer_slots.resize(2);
      cfg_steer.steer_slots[0].active = true;
      cfg_steer.steer_slots[0].spec = st;
      cfg_steer.steer_slots[1].active = false;

      mi::MIRequestConfig cfg_both = cfg_tap;
      cfg_both.steer_slots_policy = 2;
      cfg_both.steer_slots = cfg_steer.steer_slots;

      std::string rt = "steer_dom", rs = "steer_dom", rb = "steer_dom";
      const auto bt = mi::bind_mi_request(cfg_tap, rt);
      const auto bs = mi::bind_mi_request(cfg_steer, rs);
      const auto bb = mi::bind_mi_request(cfg_both, rb);

      const auto &sb = bs.binding_bytes();
      bool inactive_zero = (sb.size() == 13u + 2u * 48u);
      for (size_t i = 13u + 48u; inactive_zero && i < sb.size(); i++) {
        if (sb[i] != 0) inactive_zero = false;
      }
      const bool ok = (bt.binding_bytes().size() == 12u + 108u) &&
                      (sb.size() == 13u + 2u * 48u) &&
                      (std::memcmp(sb.data(), "FPMISTEER", 9) == 0) &&
                      inactive_zero &&
                      (bb.binding_bytes().size() == bt.binding_bytes().size() + sb.size()) &&
                      (bt.req_digest() != bs.req_digest()) &&
                      (bt.req_digest() != bb.req_digest()) &&
                      (bs.req_digest() != bb.req_digest());
      check_bool("q12_steer_binding_bytes_and_domain_sep", ok);
    }

    // (q13) 256-slot cap boundaries (MI_TAP_MAX_SLOTS == 256, MI_STEER_MAX_SLOTS == 256: 256 valid, 257 rejected)
    {
      bool ok = (mi::MI_TAP_MAX_SLOTS == 256u) && (mi::MI_STEER_MAX_SLOTS == 256u);
      ok &= !mi::mi_is_valid_tap_slots(0u);
      ok &= mi::mi_is_valid_tap_slots(1u);
      ok &= mi::mi_is_valid_tap_slots(16u);
      ok &= mi::mi_is_valid_tap_slots(256u);
      ok &= !mi::mi_is_valid_tap_slots(257u);
      ok &= !mi::mi_is_valid_steer_slots(0u);
      ok &= mi::mi_is_valid_steer_slots(1u);
      ok &= mi::mi_is_valid_steer_slots(16u);
      ok &= mi::mi_is_valid_steer_slots(256u);
      ok &= !mi::mi_is_valid_steer_slots(257u);

      // FPLC serialize + parse at 256 slots (valid) and 257 slots (rejected)
      std::vector<mi::MITapSlot> slots_256(256u);
      const std::vector<u8> fplc_256 = mi::mi_tap_coords_serialize(slots_256);
      std::vector<mi::MITapCoordsSlot> parsed_256;
      std::string err;
      ok &= mi::mi_tap_coords_parse(fplc_256.data(), fplc_256.size(), 256u, 32u, 8u, parsed_256, err);
      ok &= (parsed_256.size() == 256u);

      std::vector<u8> fplc_257 = fplc_256;
      // Bump n_slots header field from 256 to 257 and append one inactive 76B slot header
      fplc_257[8] = 1u;
      fplc_257[9] = 1u;
      fplc_257.insert(fplc_257.end(), 76u, 0u);
      std::vector<mi::MITapCoordsSlot> parsed_257;
      ok &= !mi::mi_tap_coords_parse(fplc_257.data(), fplc_257.size(), 257u, 32u, 8u, parsed_257, err);

      // Binding bytes with 256 tap slots + 256 steer slots
      mi::MIRequestConfig cfg_256;
      cfg_256.tap_slots_policy = 256u;
      cfg_256.tap_slots.assign(256u, mi::MITapSlot{});
      cfg_256.steer_slots_policy = 256u;
      cfg_256.steer_slots.assign(256u, mi::MISteerSlot{});
      std::string req_256 = "cap_256_test";
      const auto b256 = mi::bind_mi_request(cfg_256, req_256);
      ok &= (b256.binding_bytes().size() == (12u + 256u * 108u) + (13u + 256u * 48u));
      ok &= ((uint64_t)mi::MI_STEER_MAX_SLOTS * mi::MI_STEER_MAX_DELTA == (1ull << 36));
      ok &= (2ull * (uint64_t)mi::MI_STEER_MAX_SLOTS * mi::MI_STEER_MAX_DELTA < mi::P);

      check_bool("q13_slot_cap_256_valid_257_rejected", ok);
    }
  }

  if (!dump_path.empty()) {
    write_vectors_json(dump_path, dumped, dumped_jspace, dumped_tap, dumped_steer);
    printf("Dumped %zu MI_BANK + %zu MI_JSPACE + %zu MI_LINEAR_TAP + %zu MI_STEER test vectors to %s\n",
           dumped.size(), dumped_jspace.size(), dumped_tap.size(), dumped_steer.size(), dump_path.c_str());
  }

  printf("mi_soundness_test: %d/%d passed (%d failed)\n", passed, passed + failed, failed);
  return failed ? 1 : 0;
}
