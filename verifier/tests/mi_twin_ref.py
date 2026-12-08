#!/usr/bin/env python3
# Copyright 2026 Legilimen / FlashProve MI Extension
# SPDX-License-Identifier: Apache-2.0

"""Independent pure-Python twin reference verifier for FlashProve MI_BANK / MI_LAYER.

Built completely from scratch from the mathematical specification:
  - Base field F_p with Goldilocks prime p = 2^64 - 2^32 + 1
  - Cubic extension E = F_p[X] / (X^3 - 2)
  - Independent verification of:
      1. Canonical Fiat-Shamir binding agreement
      2. Entry-wise booleanity B(x) * (B(x) - 1) == 0 in E
      3. Exact bit decompositions of slack C_t - s_t for every active slot & token
      4. Mean-slack algebraic identity (both as exact integers and in E)
      5. Link 0 closing ReqEquation (Claims 0, 1, and 2..2+P-1 batched by theta)
      6. Cross-link G_g tie equation at random challenge point zt in E
  - Cross-checks every honest and adversarial vector dumped by mi_soundness_test.

Usage:
  python3 verifier/tests/mi_twin_ref.py /tmp/mi_vectors.json
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from typing import Dict, List, Optional, Tuple

# Mathematical spec constants
P = (1 << 64) - (1 << 32) + 1  # Goldilocks prime: 18446744069414584321
NR = 2                          # X^3 - 2 irreducible over F_p
MI_COLS = 64
MI_TOK_BITS = 37
MI_PROMPT_BITS = 38
MI_OFF = 1 << 37
MI_MEAN_COL0 = 38
MI_MEAN_HALF_BITS = 23
MI_MEAN_BITS = 46

# MI_JSPACE spec constants (must match prover/mi/plan_rounds.h)
MI_MAX_T = 256
MI_MAX_ABS_A = 2047
MI_JSPACE_MAX_SLOTS = 8
MI_JSPACE_MAX_RANK = 512
MI_JSPACE_MAX_ABS_V = 32767
MI_JSPACE_MAX_BMAX = 1 << 40
BLK_DOMAIN_STATEMENT = 168
JSPACE_BASIS_HASH_IDX = 0x46504A530001
JSPACE_C_HASH_IDX = 0x46504A430001
JSPACE_REQ_HASH_IDX = 0x46504A520001
JSPACE_GAMMA_HASH_IDX = 0x46504A470001

# MI_LINEAR_TAP spec constants (must match prover/mi/plan_rounds.h)
MI_TAP_MAX_SLOTS = 256
MI_TAP_MAX_ROWS = 1024
MI_TAP_MAX_T = 4096
MI_TAP_MAX_DIM = 32768
MI_TAP_MAX_ABS_V = 32767
MI_TAP_MAX_BMAX = 1 << 48
MI_TAP_REPR_DENSE = 0
MI_TAP_REPR_SPARSE_INDICES = 1
TAP_BASIS_HASH_IDX = 0x46504C540001
TAP_C_HASH_IDX = 0x46504C430001
TAP_GAMMA_HASH_IDX = 0x46504C470001

# MI_STEER spec constants (must match prover/mi/plan_rounds.h)
MI_STEER_MAX_SLOTS = 256
MI_STEER_MAX_DIM = 32768
MI_STEER_MAX_SPARSE = 1024
MI_STEER_MAX_ABS_W = 65536
MI_STEER_MAX_ABS_U = 32767
MI_STEER_MAX_DELTA = 1 << 28
MI_STEER_MAX_SHIFT = 48
MI_STEER_SITE_POST_ATTN = 0
MI_STEER_SITE_POST_FFN = 1
MI_STEER_REPR_DENSE = 0
MI_STEER_REPR_SPARSE_INDICES = 1
MI_STEER_GATE_CONST = 0
MI_STEER_GATE_COND_GT = 1
MI_STEER_GATE_COND_LT = 2
MI_STEER_GATE_COND_SPAN_MAX = 3
MI_STEER_GATE_PROPORTIONAL = 4
MI_STEER_FLAG_REPLY_SPAN = 1
MI_STEER_HASH_SPEC = 0x5354455200000001


class E:
    """Element of E = F_p[X] / (X^3 - 2), represented as (c0, c1, c2) with ci in [0, P)."""

    __slots__ = ("c0", "c1", "c2")

    def __init__(self, c0: int = 0, c1: int = 0, c2: int = 0):
        self.c0 = c0 % P
        self.c1 = c1 % P
        self.c2 = c2 % P

    @staticmethod
    def from_int(x: int) -> "E":
        return E(x % P, 0, 0)

    @staticmethod
    def from_list(lst: List[int]) -> "E":
        assert len(lst) == 3
        for v in lst:
            assert 0 <= v < P, f"Non-canonical F_p coordinate: {v}"
        return E(lst[0], lst[1], lst[2])

    def __add__(self, other: "E") -> "E":
        return E(self.c0 + other.c0, self.c1 + other.c1, self.c2 + other.c2)

    def __sub__(self, other: "E") -> "E":
        return E(self.c0 - other.c0, self.c1 - other.c1, self.c2 - other.c2)

    def __neg__(self) -> "E":
        return E(-self.c0, -self.c1, -self.c2)

    def __mul__(self, other: "E") -> "E":
        a0, a1, a2 = self.c0, self.c1, self.c2
        b0, b1, b2 = other.c0, other.c1, other.c2
        r0 = (a0 * b0 + NR * (a1 * b2 + a2 * b1)) % P
        r1 = (a0 * b1 + a1 * b0 + NR * (a2 * b2)) % P
        r2 = (a0 * b2 + a1 * b1 + a2 * b0) % P
        return E(r0, r1, r2)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, E):
            return False
        return self.c0 == other.c0 and self.c1 == other.c1 and self.c2 == other.c2

    def is_zero(self) -> bool:
        return self.c0 == 0 and self.c1 == 0 and self.c2 == 0

    def __repr__(self) -> str:
        return f"E({self.c0}, {self.c1}, {self.c2})"


ZERO = E(0, 0, 0)
ONE = E(1, 0, 0)


def eq_table_msb(point_msb: List[E]) -> List[E]:
    """Computes eq(point_msb, i) for i in 0..2^k-1 where point_msb[0] is the MSB."""
    t = [ONE]
    for z in point_msb:
        nxt = []
        one_minus_z = ONE - z
        for v in t:
            nxt.append(v * one_minus_z)
            nxt.append(v * z)
        t = nxt
    return t


def mle_eval_msb(B: Dict[Tuple[int, int], E], psc_point: List[E], row_bits: int, col_bits: int) -> E:
    """Evaluates multilinear extension B(psc_point) where psc_point = row_bits(MSB) || col_bits(MSB)."""
    assert len(psc_point) == row_bits + col_bits
    row_eq = eq_table_msb(psc_point[:row_bits])
    col_eq = eq_table_msb(psc_point[row_bits:])
    acc = ZERO
    for (r, c), val in B.items():
        acc = acc + row_eq[r] * col_eq[c] * val
    return acc


def compute_canonical_binding_hex(bank_mode: bool, bank_size: int, slots: List[dict]) -> str:
    """Independently recomputes canonical mi_binding_bytes from the mathematical spec."""
    if not bank_mode:
        assert bank_size == 1 and len(slots) == 1
        s = slots[0]
        if not s["active"]:
            return (b"\x00" * 52).hex()
        digest = bytes.fromhex(s["digest_hex"])
        assert len(digest) == 32
        flags = (1 if s["check_max"] else 0) | (2 if s["check_mean"] else 0)
        tmax = (s["tau_max"] & 0xFFFFFFFFFFFFFFFF) if s["check_max"] else 0
        tmean = (s["tau_mean"] & 0xFFFFFFFFFFFFFFFF) if s["check_mean"] else 0
        out = digest + struct.pack("<IQQ", flags, tmax, tmean)
        assert len(out) == 52
        return out.hex()

    assert len(slots) == bank_size
    parts = []
    for s in slots:
        if not s["active"]:
            parts.append(b"\x00" * 56)
            continue
        digest = bytes.fromhex(s["digest_hex"])
        assert len(digest) == 32
        flags = 4 | (1 if s["check_max"] else 0) | (2 if s["check_mean"] else 0)
        tmax = (s["tau_max"] & 0xFFFFFFFFFFFFFFFF) if s["check_max"] else 0
        tmean = (s["tau_mean"] & 0xFFFFFFFFFFFFFFFF) if s["check_mean"] else 0
        part = digest + struct.pack("<IIQQ", s["layer"], flags, tmax, tmean)
        assert len(part) == 56
        parts.append(part)
    out = b"".join(parts)
    assert len(out) == 56 * bank_size
    return out.hex()


def verify_vector(vec: dict) -> Tuple[bool, str]:
    """Independently verifies one dumped test vector from scratch."""
    name = vec["name"]
    category = vec["category"]
    expect_pass = vec["expect_pass"]
    lt = vec["lt"]
    T = 1 << lt
    r = vec["r"]
    e = vec["e"]
    bank_size = vec["bank_size"]
    log_slots = (bank_size - 1).bit_length()
    row_bits = log_slots + lt
    col_bits = 6
    rows = vec["B_rows"]
    cols = vec["B_cols"]
    assert rows == bank_size * T and cols == MI_COLS

    # Reconstruct sparse B matrix over E
    B: Dict[Tuple[int, int], E] = {}
    for row_i, col_c, val_list in vec["B_nonzero"]:
        B[(row_i, col_c)] = E.from_list(val_list)

    # 1. Check Fiat-Shamir binding agreement AND independently recompute canonical verifier binding bytes
    expected_verifier_binding_hex = compute_canonical_binding_hex(vec["bank_mode"], bank_size, vec["slots"])
    if expected_verifier_binding_hex != vec["verifier_binding_hex"]:
        return (
            False,
            f"{name}: canonical binding mismatch: python={expected_verifier_binding_hex[:32]}... "
            f"!= cpp={vec['verifier_binding_hex'][:32]}...",
        )
    binding_ok = vec["prover_binding_hex"] == vec["verifier_binding_hex"]

    # 2. Check exact booleanity of every entry in B
    boolean_ok = True
    for val in B.values():
        if not (val * (val - ONE)).is_zero():
            boolean_ok = False
            break

    # 3. Independently evaluate Link 0 closing ReqEquation in E
    l0 = vec["link0"]
    psc_point = [E.from_list(x) for x in l0["psc_point"]]
    psc_beta = E.from_list(l0["psc_beta"])
    psc_form = [E.from_list(x) for x in l0["psc_form"]]
    psc_row_target = E.from_list(l0["psc_row_target"])
    psc_end_val = E.from_list(l0["psc_end_val"])
    theta = E.from_list(l0["theta"])
    masks = [E.from_list(x) for x in l0["masks"]]

    # Claim 0: <psc_form, masks[0..n_masks-2]> == psc_row_target
    claim0_lhs = ZERO
    for f_i, m_i in zip(psc_form, masks[:-1]):
        claim0_lhs = claim0_lhs + f_i * m_i
    claim0_rhs = psc_row_target

    # Claim 1: B(psc_point) + psc_beta * masks[-1] == psc_end_val
    b_at_pt = mle_eval_msb(B, psc_point, row_bits, col_bits)
    claim1_lhs = b_at_pt + psc_beta * masks[-1]
    claim1_rhs = psc_end_val

    # Claims 2 + p: mean slack equation in E
    batched_lhs = claim0_lhs + theta * claim1_lhs
    batched_rhs = claim0_rhs + theta * claim1_rhs
    th_pow = theta * theta

    mean_eq_E_ok = True
    exact_decomp_ok = True
    exact_mean_ok = True

    slots = vec["slots"]
    for p_idx, slot in enumerate(slots):
        if slot["active"]:
            row0 = p_idx * T
            s_t = slot["s_t"]
            assert len(s_t) == T
            check_max = slot["check_max"]
            check_mean = slot["check_mean"]
            tau_max = slot["tau_max"]
            tau_mean = slot["tau_mean"]

            # Exact integer bit decomposition check for every token t
            for t in range(T):
                in_reply = r <= t < e
                tight = check_max and in_reply
                C_t = tau_max if tight else MI_OFF
                nbits = MI_TOK_BITS if tight else MI_PROMPT_BITS
                expected_slack = C_t - s_t[t]
                if expected_slack < 0 or expected_slack >= (1 << nbits):
                    exact_decomp_ok = False
                else:
                    # Check B[row0 + t, 0..nbits-1] encodes expected_slack in binary
                    recon = 0
                    for k in range(nbits):
                        v = B.get((row0 + t, k), ZERO)
                        if v == ONE:
                            recon += 1 << k
                        elif v != ZERO:
                            exact_decomp_ok = False
                    if recon != expected_slack:
                        exact_decomp_ok = False

            if check_mean:
                K_reply = MI_TOK_BITS if check_max else MI_PROMPT_BITS
                C_tok = tau_max if check_max else MI_OFF

                # LHS in E: sum_{k=0}^{45} 2^k B_mean(k) - sum_{t=r}^{e-1} sum_{k=0}^{K_reply-1} 2^k B(row0+t, k)
                mean_lhs = ZERO
                for k in range(MI_MEAN_HALF_BITS):
                    b_lo = B.get((row0, MI_MEAN_COL0 + k), ZERO)
                    b_hi = B.get((row0 + 1, MI_MEAN_COL0 + k), ZERO)
                    mean_lhs = mean_lhs + E.from_int(1 << k) * b_lo
                    mean_lhs = mean_lhs + E.from_int(1 << (MI_MEAN_HALF_BITS + k)) * b_hi

                for t in range(r, e):
                    for k in range(K_reply):
                        b_tk = B.get((row0 + t, k), ZERO)
                        if not b_tk.is_zero():
                            mean_lhs = mean_lhs - E.from_int(1 << k) * b_tk

                mean_rhs = E.from_int(e - r) * E.from_int(tau_mean - C_tok)
                if mean_lhs != mean_rhs:
                    mean_eq_E_ok = False
                batched_lhs = batched_lhs + th_pow * mean_lhs
                batched_rhs = batched_rhs + th_pow * mean_rhs

                # Exact integer mean-slack check
                sum_s = sum(s_t[t] for t in range(r, e))
                delta = (e - r) * tau_mean - sum_s
                if delta < 0 or delta >= (1 << MI_MEAN_BITS):
                    exact_mean_ok = False
                else:
                    recon_mean = 0
                    for k in range(MI_MEAN_HALF_BITS):
                        v_lo = B.get((row0, MI_MEAN_COL0 + k), ZERO)
                        v_hi = B.get((row0 + 1, MI_MEAN_COL0 + k), ZERO)
                        if v_lo == ONE:
                            recon_mean += 1 << k
                        elif v_lo != ZERO:
                            exact_mean_ok = False
                        if v_hi == ONE:
                            recon_mean += 1 << (MI_MEAN_HALF_BITS + k)
                        elif v_hi != ZERO:
                            exact_mean_ok = False
                    if recon_mean != delta:
                        exact_mean_ok = False

        th_pow = th_pow * theta

    link0_eq_ok = (batched_lhs == batched_rhs)

    # 4. Independently evaluate cross-link G_g tie equation at zt_msb in E
    zt_msb = [E.from_list(x) for x in vec["zt_msb"]]
    eq_t = eq_table_msb(zt_msb)
    g_tie_ok = True
    for p_idx, slot in enumerate(slots):
        if not slot["active"]:
            continue
        row0 = p_idx * T
        s_t = slot["s_t"]
        check_max = slot["check_max"]
        tau_max = slot["tau_max"]
        K_common = MI_TOK_BITS if check_max else MI_PROMPT_BITS

        # sum_t eq(zt, t) * s_t
        score_eval = ZERO
        for t in range(T):
            score_eval = score_eval + eq_t[t] * E.from_int(s_t[t])

        # sum_t eq(zt, t) * sum_{k=0}^{K_t-1} 2^k B(row0 + t, k)
        b_eval = ZERO
        for t in range(T):
            in_reply = r <= t < e
            K_t = K_common if (in_reply or not check_max) else MI_PROMPT_BITS
            row_sum = ZERO
            for k in range(K_t):
                v = B.get((row0 + t, k), ZERO)
                if not v.is_zero():
                    row_sum = row_sum + E.from_int(1 << k) * v
            b_eval = b_eval + eq_t[t] * row_sum

        # RHS = sum_t eq(zt, t) * C_t
        rhs_eval = ZERO
        for t in range(T):
            in_reply = r <= t < e
            C_t = tau_max if (check_max and in_reply) else MI_OFF
            rhs_eval = rhs_eval + eq_t[t] * E.from_int(C_t)

        if score_eval + b_eval != rhs_eval:
            g_tie_ok = False

    overall_verifier_ok = link0_eq_ok and g_tie_ok
    cpp = vec["cpp_result"]

    # Cross-check Python twin against C++ verifier AND expected verdict!
    if link0_eq_ok != cpp["link0_ok"]:
        return False, f"{name}: Python link0_eq_ok={link0_eq_ok} != C++ link0_ok={cpp['link0_ok']}"
    if g_tie_ok != cpp["g_tie_ok"]:
        return False, f"{name}: Python g_tie_ok={g_tie_ok} != C++ g_tie_ok={cpp['g_tie_ok']}"
    if overall_verifier_ok != expect_pass:
        return False, f"{name}: overall_verifier_ok={overall_verifier_ok} != expect_pass={expect_pass}"

    if expect_pass:
        if not (binding_ok and boolean_ok and exact_decomp_ok and exact_mean_ok and mean_eq_E_ok):
            return (
                False,
                f"{name}: honest vector failed invariant check "
                f"(bind={binding_ok} bool={boolean_ok} decomp={exact_decomp_ok} "
                f"mean={exact_mean_ok} meanE={mean_eq_E_ok})",
            )
    else:
        if category == "non_binary_B":
            if boolean_ok:
                return False, f"{name}: non_binary_B vector unexpectedly passed booleanity!"
            if not g_tie_ok:
                return False, f"{name}: non_binary_B vector should have fooled G_g tie equation!"
            if link0_eq_ok:
                return False, f"{name}: non_binary_B vector was NOT caught by Link 0 PSC booleanity!"
        elif category == "non_binary_B_mean":
            if boolean_ok:
                return False, f"{name}: non_binary_B_mean vector unexpectedly passed booleanity!"
            if not g_tie_ok or not mean_eq_E_ok:
                return False, f"{name}: non_binary_B_mean should have fooled BOTH G_g tie and mean_eq_E mod p!"
            if link0_eq_ok:
                return False, f"{name}: non_binary_B_mean was NOT caught by Link 0 PSC booleanity!"
        elif category == "binding_tamper":
            if binding_ok:
                return False, f"{name}: binding_tamper vector had identical binding bytes!"

    detail = (
        f"expect={'ACCEPT' if expect_pass else 'REJECT'} "
        f"link0={int(link0_eq_ok)} g_tie={int(g_tie_ok)} "
        f"bool={int(boolean_ok)} decomp={int(exact_decomp_ok)} mean={int(exact_mean_ok)}"
    )
    return True, detail


def self_test_field() -> None:
    """Quick algebraic sanity check of F_p and E = F_p[X]/(X^3 - 2) arithmetic."""
    # Verify Goldilocks prime p = 2^64 - 2^32 + 1
    assert P == 0xFFFFFFFF00000001
    assert 2 * MI_JSPACE_MAX_BMAX < P
    assert 2 * MI_TAP_MAX_BMAX < P
    assert 2 * MI_STEER_MAX_SLOTS * MI_STEER_MAX_DELTA < P
    # Verify X^3 = 2 in E
    X = E(0, 1, 0)
    assert X * X * X == E(NR, 0, 0)
    # Verify distributivity and signed wrap (-1) * (-1) == 1
    a = E(1234567890123456789, 9876543210987654321, P - 42)
    b = E(P - 1, 7, 13)
    c = E(42, P - 99, 1000000007)
    assert a * (b + c) == a * b + a * c
    assert E.from_int(-1) * E.from_int(-1) == ONE
    assert E.from_int(-5000000) + E.from_int(5000000) == ZERO


# ---- Independent Pure-Python MI_JSPACE Twin Verifier ----


def blk_blake2b(domain: int, index: int, data: bytes, tree: int = 0) -> bytes:
    """Exact Python equivalent of blk::Hasher(Tag(domain, tree), index) with BLK_HASH=1 (BLAKE2b)."""
    label = struct.pack("<QQ", domain + 65536 * tree, index)
    return hashlib.blake2b(label + data, digest_size=32).digest()


def jspace_check_no_overflow(d: int, T: int, rank: int, max_abs_v: int) -> Tuple[bool, str]:
    if d <= 0:
        return False, f"d={d} must be > 0"
    if not (2 <= T <= MI_MAX_T):
        return False, f"T={T} out of [2, {MI_MAX_T}]"
    if not (1 <= rank <= MI_JSPACE_MAX_RANK):
        return False, f"rank={rank} out of [1, {MI_JSPACE_MAX_RANK}]"
    if not (1 <= max_abs_v <= MI_JSPACE_MAX_ABS_V):
        return False, f"max_abs_v={max_abs_v} out of [1, {MI_JSPACE_MAX_ABS_V}]"
    b_max = d * max_abs_v * MI_MAX_ABS_A
    if b_max > MI_JSPACE_MAX_BMAX:
        return False, f"B_max={b_max} > MI_JSPACE_MAX_BMAX={MI_JSPACE_MAX_BMAX}"
    return True, ""


def build_fpjs_bytes(
    layer: int, d: int, rank: int, max_abs_v: int, scales: List[float], V_tilde: List[int]
) -> bytes:
    assert len(scales) == rank
    assert len(V_tilde) == rank * d
    hdr = b"FPJS" + struct.pack("<5I", 1, layer, d, rank, max_abs_v)
    sc_bytes = struct.pack(f"<{rank}f", *scales)
    v_bytes = struct.pack(f"<{rank * d}i", *V_tilde)
    return hdr + sc_bytes + v_bytes


def parse_fpjs_bytes(
    raw: bytes, expected_d: Optional[int] = None, num_layers: Optional[int] = None
) -> Tuple[bool, Optional[dict], str]:
    if len(raw) < 24:
        return False, None, f"FPJS too small ({len(raw)} bytes)"
    if raw[:4] != b"FPJS":
        return False, None, f"bad FPJS magic {raw[:4]!r}"
    ver, layer, d, rank, max_abs_v = struct.unpack_from("<5I", raw, 4)
    if ver != 1:
        return False, None, f"unsupported FPJS version {ver}"
    if num_layers is not None and layer >= num_layers:
        return False, None, f"FPJS layer {layer} >= num_layers {num_layers}"
    if expected_d is not None and d != expected_d:
        return False, None, f"FPJS d={d} != expected_d={expected_d}"
    ok, err = jspace_check_no_overflow(d, 2, rank, max_abs_v)
    if not ok:
        return False, None, f"FPJS overflow guard: {err}"
    expected_len = 24 + 4 * rank + 4 * rank * d
    if len(raw) != expected_len:
        return False, None, f"FPJS size mismatch: {len(raw)} != {expected_len}"
    scales = list(struct.unpack_from(f"<{rank}f", raw, 24))
    for s in scales:
        if not math.isfinite(s) or s < 0.0:
            return False, None, f"FPJS invalid scale {s}"
    V_tilde = list(struct.unpack_from(f"<{rank * d}i", raw, 24 + 4 * rank))
    for idx, v in enumerate(V_tilde):
        if abs(v) > max_abs_v:
            return False, None, f"FPJS |V_tilde[{idx}]|={abs(v)} > max_abs_v={max_abs_v}"
    basis_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, JSPACE_BASIS_HASH_IDX, raw)
    return (
        True,
        {
            "version": ver,
            "layer": layer,
            "d": d,
            "rank": rank,
            "max_abs_v": max_abs_v,
            "scales": scales,
            "V_tilde": V_tilde,
            "basis_digest": basis_digest,
        },
        "",
    )


def build_fpjc_bytes(slots: List[dict]) -> bytes:
    parts = [b"FPJC", struct.pack("<2I", 1, len(slots))]
    for s in slots:
        if not s["active"]:
            parts.append(struct.pack("<5I", 0, 0, 0, 0, 0) + (b"\x00" * 32))
            continue
        bd = s["basis_digest"]
        assert len(bd) == 32
        T = s["T"]
        rank = s["rank"]
        C = s["C"]
        assert len(C) == T * rank
        parts.append(struct.pack("<5I", 1, s["layer"], rank, T, s["max_abs_v"]) + bd)
        parts.append(struct.pack(f"<{T * rank}q", *C))
    return b"".join(parts)


def parse_fpjc_bytes(
    raw: bytes,
    expected_n_slots: Optional[int] = None,
    expected_d: int = 4096,
    expected_T: Optional[int] = None,
) -> Tuple[bool, Optional[List[dict]], str]:
    if len(raw) < 12:
        return False, None, f"FPJC too small ({len(raw)} bytes)"
    if raw[:4] != b"FPJC":
        return False, None, f"bad FPJC magic {raw[:4]!r}"
    ver, n_slots = struct.unpack_from("<2I", raw, 4)
    if ver != 1:
        return False, None, f"unsupported FPJC version {ver}"
    if not (1 <= n_slots <= MI_JSPACE_MAX_SLOTS):
        return False, None, f"FPJC n_slots={n_slots} out of [1, {MI_JSPACE_MAX_SLOTS}]"
    if expected_n_slots is not None and n_slots != expected_n_slots:
        return False, None, f"FPJC n_slots={n_slots} != expected {expected_n_slots}"

    off = 12
    out: List[dict] = []
    for s in range(n_slots):
        if off + 52 > len(raw):
            return False, None, f"FPJC truncated at slot {s} header"
        active, layer, rank, T, max_abs_v = struct.unpack_from("<5I", raw, off)
        basis_digest = raw[off + 20 : off + 52]
        off += 52
        if active == 0:
            if layer != 0 or rank != 0 or T != 0 or max_abs_v != 0 or basis_digest != (b"\x00" * 32):
                return False, None, f"FPJC inactive slot {s} has non-zero header fields"
            out.append(
                {
                    "active": False,
                    "layer": 0,
                    "rank": 0,
                    "T": 0,
                    "max_abs_v": 0,
                    "basis_digest": b"\x00" * 32,
                    "C_digest": b"\x00" * 32,
                    "C": [],
                }
            )
            continue
        if active != 1:
            return False, None, f"FPJC slot {s} invalid active={active}"
        ok, err = jspace_check_no_overflow(expected_d, T, rank, max_abs_v)
        if not ok:
            return False, None, f"FPJC slot {s} overflow guard: {err}"
        if expected_T is not None and T != expected_T:
            return False, None, f"FPJC slot {s} T={T} != expected_T={expected_T}"
        n_bytes = 8 * T * rank
        if off + n_bytes > len(raw):
            return False, None, f"FPJC slot {s} truncated payload"
        c_bytes = raw[off : off + n_bytes]
        off += n_bytes
        C = list(struct.unpack(f"<{T * rank}q", c_bytes))
        b_max = expected_d * max_abs_v * MI_MAX_ABS_A
        for idx, val in enumerate(C):
            if abs(val) > b_max:
                return False, None, f"FPJC slot {s} |C[{idx}]|={abs(val)} > B_max={b_max}"
        c_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, JSPACE_C_HASH_IDX, c_bytes)
        out.append(
            {
                "active": True,
                "layer": layer,
                "rank": rank,
                "T": T,
                "max_abs_v": max_abs_v,
                "basis_digest": basis_digest,
                "C_digest": c_digest,
                "C": C,
            }
        )
    if off != len(raw):
        return False, None, f"FPJC trailing bytes: {len(raw) - off}"
    return True, out, ""


def compute_jspace_binding_bytes(jspace_slots_policy: int, jspace_slots: List[dict]) -> bytes:
    """Canonical MI_JSPACE binding bytes appended to mi_binding_bytes when jspace_slots_policy > 0."""
    if jspace_slots_policy == 0:
        return b""
    assert len(jspace_slots) == jspace_slots_policy
    parts = [b"FPJSPACE", struct.pack("<I", jspace_slots_policy)]
    for s in jspace_slots:
        if not s["active"]:
            parts.append(b"\x00" * 84)
            continue
        bd = bytes.fromhex(s["basis_digest_hex"]) if "basis_digest_hex" in s else s["basis_digest"]
        cd = bytes.fromhex(s["C_digest_hex"]) if "C_digest_hex" in s else s["C_digest"]
        assert len(bd) == 32 and len(cd) == 32
        part = struct.pack("<5I", 1, s["layer"], s["rank"], s["T"], s["max_abs_v"]) + bd + cd
        assert len(part) == 84
        parts.append(part)
    out = b"".join(parts)
    assert len(out) == 12 + 84 * jspace_slots_policy
    return out


def compute_combined_binding_hex(
    bank_enabled: bool,
    bank_mode: bool,
    bank_size: int,
    bank_slots: List[dict],
    jspace_slots_policy: int,
    jspace_slots: List[dict],
) -> str:
    prefix = bytes.fromhex(compute_canonical_binding_hex(bank_mode, bank_size, bank_slots)) if bank_enabled else b""
    suffix = compute_jspace_binding_bytes(jspace_slots_policy, jspace_slots)
    return (prefix + suffix).hex()


def mi_derive_jspace_gamma(req_digest: bytes, slot_s: int) -> E:
    """Independent pure-Python twin of mi::mi_derive_jspace_gamma(req_digest, slot_s)."""
    assert len(req_digest) == 32
    limbs: List[int] = []
    ctr = 0
    while len(limbs) < 3:
        msg = b"FPJSGAMMA" + req_digest + struct.pack("<II", slot_s, ctr)
        digest = blk_blake2b(BLK_DOMAIN_STATEMENT, JSPACE_GAMMA_HASH_IDX, msg)
        for i in range(4):
            w = struct.unpack_from("<Q", digest, 8 * i)[0]
            if w < P:
                limbs.append(w)
                if len(limbs) == 3:
                    break
        ctr += 1
    return E(limbs[0], limbs[1], limbs[2])


def jspace_fold_basis(V_tilde: List[int], d: int, rank: int, gamma: E) -> List[E]:
    """Compute w_j = sum_{m=0}^{rank-1} gamma^m * V_tilde[m * d + j] in E."""
    assert len(V_tilde) == rank * d
    w = [ZERO] * d
    g_pow = ONE
    for m in range(rank):
        base = m * d
        for j in range(d):
            v = V_tilde[base + j]
            if v != 0:
                w[j] = w[j] + g_pow * E.from_int(v)
        g_pow = g_pow * gamma
    return w


def jspace_eval_lhs(a_matrix: List[List[int]], w: List[E], zt_msb: List[E]) -> E:
    """Compute sum_{j=0}^{d-1} w_j * (sum_{t=0}^{T-1} eq(zt_msb, t) * a[t][j]) in E."""
    eq_t = eq_table_msb(zt_msb)
    T = len(eq_t)
    d = len(w)
    assert len(a_matrix) == T
    acc = ZERO
    for j in range(d):
        a_at_z = ZERO
        for t in range(T):
            a_tj = a_matrix[t][j]
            if a_tj != 0:
                a_at_z = a_at_z + eq_t[t] * E.from_int(a_tj)
        acc = acc + w[j] * a_at_z
    return acc


def jspace_eval_rhs(C: List[int], T: int, rank: int, gamma: E, zt_msb: List[E]) -> E:
    """Compute sum_{m=0}^{rank-1} gamma^m * (sum_{t=0}^{T-1} eq(zt_msb, t) * C[t * rank + m]) in E."""
    eq_t = eq_table_msb(zt_msb)
    assert len(eq_t) == T and len(C) == T * rank
    acc = ZERO
    g_pow = ONE
    for m in range(rank):
        c_at_z = ZERO
        for t in range(T):
            c_tm = C[t * rank + m]
            if c_tm != 0:
                c_at_z = c_at_z + eq_t[t] * E.from_int(c_tm)
        acc = acc + g_pow * c_at_z
        g_pow = g_pow * gamma
    return acc


def verify_jspace_vector(vec: dict) -> Tuple[bool, str]:
    """Cross-check one dumped MI_JSPACE vector from mi_soundness_test against independent Python twin."""
    name = vec["name"]
    expect_pass = vec["expect_pass"]
    d = vec["d"]
    lt = vec["lt"]
    T = 1 << lt
    rank = vec["rank"]
    max_abs_v = vec["max_abs_v"]
    V_tilde = vec["V_tilde"]
    C = vec["C"]
    a_matrix = vec["a"]
    req_digest = bytes.fromhex(vec["req_digest_hex"])
    slot_s = vec["slot_s"]
    zt_msb = [E.from_list(x) for x in vec["zt_msb"]]

    # 1. Cross-check gamma derivation if provided
    gamma = mi_derive_jspace_gamma(req_digest, slot_s)
    if "cpp_gamma" in vec:
        cpp_gamma = E.from_list(vec["cpp_gamma"])
        if gamma != cpp_gamma:
            return False, f"{name}: gamma mismatch python={gamma} != cpp={cpp_gamma}"

    # 2. Cross-check canonical binding bytes if provided
    if "verifier_binding_hex" in vec:
        expected_bind = compute_combined_binding_hex(
            bank_enabled=vec.get("bank_enabled", False),
            bank_mode=vec.get("bank_mode", False),
            bank_size=vec.get("bank_size", 1),
            bank_slots=vec.get("bank_slots", []),
            jspace_slots_policy=vec["jspace_slots_policy"],
            jspace_slots=vec["jspace_slots"],
        )
        if expected_bind != vec["verifier_binding_hex"]:
            return False, f"{name}: jspace binding mismatch python={expected_bind[:32]}... != cpp={vec['verifier_binding_hex'][:32]}..."

    # 3. Check integer bounds
    ok_ov, err_ov = jspace_check_no_overflow(d, T, rank, max_abs_v)
    b_max = d * max_abs_v * MI_MAX_ABS_A
    bounds_ok = ok_ov and all(abs(c) <= b_max for c in C)

    # 4. Evaluate gamma-folded linear claim in E
    w = jspace_fold_basis(V_tilde, d, rank, gamma)
    lhs = jspace_eval_lhs(a_matrix, w, zt_msb)
    rhs = jspace_eval_rhs(C, T, rank, gamma, zt_msb)
    claim_ok = bounds_ok and (lhs == rhs)

    if "cpp_rhs" in vec:
        cpp_rhs = E.from_list(vec["cpp_rhs"])
        if rhs != cpp_rhs:
            return False, f"{name}: rhs mismatch python={rhs} != cpp={cpp_rhs}"
    if "cpp_ok" in vec and claim_ok != vec["cpp_ok"]:
        return False, f"{name}: Python claim_ok={claim_ok} != C++ cpp_ok={vec['cpp_ok']}"
    if claim_ok != expect_pass:
        return False, f"{name}: claim_ok={claim_ok} != expect_pass={expect_pass} (bounds_ok={bounds_ok}, lhs==rhs:{lhs==rhs})"

    return True, f"expect={'ACCEPT' if expect_pass else 'REJECT'} bounds={int(bounds_ok)} claim={int(lhs == rhs)}"


def self_test_jspace() -> Tuple[int, int]:
    """Run independent pure-Python MI_JSPACE soundness & parser adversarial self-tests."""
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] jspace_py/{name:<42s} {detail}")
        else:
            failed += 1
            print(f"[FAIL] jspace_py/{name:<42s} {detail}")

    # Deterministic small parameters for fast pure-Python exact tests
    d = 16
    lt = 3
    T = 1 << lt  # 8
    rank = 4
    max_abs_v = MI_JSPACE_MAX_ABS_V

    # Build activations a[t][j] including boundary +/-2047
    a_mat = [
        [(((t * 131 + j * 977) % 4095) - 2047) for j in range(d)]
        for t in range(T)
    ]
    a_mat[0][0] = 2047
    a_mat[T - 1][d - 1] = -2047

    # Build V_tilde[m*d + j] including boundary +/-32767
    V_tilde = [
        (((m * 4093 + j * 1237) % (2 * max_abs_v + 1)) - max_abs_v)
        for m in range(rank)
        for j in range(d)
    ]
    V_tilde[0] = max_abs_v
    V_tilde[-1] = -max_abs_v
    scales = [1.0 / (m + 1) for m in range(rank)]

    # Exact integer C_true[t*rank + m] = sum_j V_tilde[m, j] * a[t, j]
    C_true = [
        sum(V_tilde[m * d + j] * a_mat[t][j] for j in range(d))
        for t in range(T)
        for m in range(rank)
    ]

    fpjs_raw = build_fpjs_bytes(layer=15, d=d, rank=rank, max_abs_v=max_abs_v, scales=scales, V_tilde=V_tilde)
    ok_b, basis, err_b = parse_fpjs_bytes(fpjs_raw, expected_d=d, num_layers=32)
    check("fpjs_honest_parse", ok_b and basis is not None, err_b)
    assert basis is not None

    fpjc_raw = build_fpjc_bytes(
        [
            {
                "active": True,
                "layer": 15,
                "rank": rank,
                "T": T,
                "max_abs_v": max_abs_v,
                "basis_digest": basis["basis_digest"],
                "C": C_true,
            },
            {"active": False},
        ]
    )
    ok_c, slots, err_c = parse_fpjc_bytes(fpjc_raw, expected_n_slots=2, expected_d=d, expected_T=T)
    check("fpjc_honest_parse", ok_c and slots is not None and len(slots) == 2, err_c)
    assert slots is not None

    req_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, 0x1234, b"test_req_digest")
    gamma = mi_derive_jspace_gamma(req_digest, 0)
    zt_msb = [E(17, 29, 43), E(101, 211, 307), E(997, 1009, 1013)]
    w = jspace_fold_basis(V_tilde, d, rank, gamma)
    lhs = jspace_eval_lhs(a_mat, w, zt_msb)
    rhs = jspace_eval_rhs(C_true, T, rank, gamma, zt_msb)
    check("honest_exact_match", lhs == rhs, f"T={T} d={d} r={rank}")

    # 2. Single-coordinate forgery C[t*, m*] + 1
    C_forge1 = list(C_true)
    C_forge1[3 * rank + 2] += 1
    rhs_f1 = jspace_eval_rhs(C_forge1, T, rank, gamma, zt_msb)
    check("single_coord_forgery_plus1_rejected", lhs != rhs_f1)

    # 3. Mod-p wraparound forgery C[t*, m*] + p (would fool E equality if unbounded, caught by |C| <= B_max!)
    b_max = d * max_abs_v * MI_MAX_ABS_A
    C_forge_p = list(C_true)
    C_forge_p[1 * rank + 1] += P
    rhs_fp = jspace_eval_rhs(C_forge_p, T, rank, gamma, zt_msb)
    bounds_fp = all(abs(c) <= b_max for c in C_forge_p)
    check("mod_p_wraparound_caught_by_bound", (lhs == rhs_fp) and (not bounds_fp))

    # 4. Overflow |C| = B_max + 1 rejected by FPJC parser
    C_ov = list(C_true)
    C_ov[0] = b_max + 1
    fpjc_ov = build_fpjc_bytes(
        [
            {
                "active": True,
                "layer": 15,
                "rank": rank,
                "T": T,
                "max_abs_v": max_abs_v,
                "basis_digest": basis["basis_digest"],
                "C": C_ov,
            }
        ]
    )
    ok_ov, _, err_ov = parse_fpjc_bytes(fpjc_ov, expected_n_slots=1, expected_d=d, expected_T=T)
    check("overflow_bmax_plus1_rejected", not ok_ov, err_ov)

    # 5. Wrong basis_digest detected
    bad_bd = bytes([basis["basis_digest"][0] ^ 0xFF]) + basis["basis_digest"][1:]
    fpjc_bad_bd = build_fpjc_bytes(
        [
            {
                "active": True,
                "layer": 15,
                "rank": rank,
                "T": T,
                "max_abs_v": max_abs_v,
                "basis_digest": bad_bd,
                "C": C_true,
            }
        ]
    )
    ok_bd, slots_bd, _ = parse_fpjc_bytes(fpjc_bad_bd, expected_n_slots=1, expected_d=d, expected_T=T)
    check("wrong_basis_digest_detected", ok_bd and slots_bd is not None and slots_bd[0]["basis_digest"] != basis["basis_digest"])

    # 6. Inactive-slot garbage rejected
    bad_inactive = bytearray(fpjc_raw)
    # Slot 1 header starts at 12 + 52 + 8*T*rank; flip layer byte in inactive slot 1
    bad_inactive[12 + 52 + 8 * T * rank + 4] = 1
    ok_inact, _, err_inact = parse_fpjc_bytes(bytes(bad_inactive), expected_n_slots=2, expected_d=d, expected_T=T)
    check("inactive_slot_garbage_rejected", not ok_inact, err_inact)

    # 7. Rank 0 and rank 513 rejected
    fpjs_r0 = b"FPJS" + struct.pack("<5I", 1, 15, d, 0, max_abs_v)
    ok_r0, _, err_r0 = parse_fpjs_bytes(fpjs_r0, expected_d=d, num_layers=32)
    check("rank_0_rejected", not ok_r0, err_r0)
    fpjs_r513 = b"FPJS" + struct.pack("<5I", 1, 15, d, 513, max_abs_v)
    ok_r513, _, err_r513 = parse_fpjs_bytes(fpjs_r513, expected_d=d, num_layers=32)
    check("rank_513_rejected", not ok_r513, err_r513)

    # 8. Overflow guard d=5000, max_abs_v=32767 rejected (5000*32767*2047 > 2^40? No, check exact!)
    # 4096 * 32767 * 2047 = 274,735,448,064 <= 2^40 = 1,099,511,627,776; d=17000 exceeds 2^40
    ok_llama, _ = jspace_check_no_overflow(4096, 256, 128, 32767)
    ok_big_d, err_big_d = jspace_check_no_overflow(17000, 256, 128, 32767)
    ok_t257, err_t257 = jspace_check_no_overflow(4096, 257, 128, 32767)
    check("overflow_guard_bounds", ok_llama and (not ok_big_d) and (not ok_t257), f"{err_big_d}; {err_t257}")

    # 9. Combined mi_bank + mi_jspace domain separation & backward compat when jspace_slots_policy == 0
    bank_slots = [
        {
            "active": True,
            "layer": 10,
            "check_max": True,
            "check_mean": False,
            "tau_max": 5000000,
            "tau_mean": 0,
            "digest_hex": ("ab" * 32),
        },
        {"active": False},
        {"active": False},
        {"active": False},
    ]
    b_bank_only_old = compute_canonical_binding_hex(True, 4, bank_slots)
    b_bank_only_new = compute_combined_binding_hex(True, True, 4, bank_slots, 0, [])
    b_jspace_only = compute_combined_binding_hex(False, False, 1, [], 2, slots)
    b_combined = compute_combined_binding_hex(True, True, 4, bank_slots, 2, slots)
    check(
        "domain_separation_and_compat",
        (b_bank_only_old == b_bank_only_new)
        and (len({b_bank_only_new, b_jspace_only, b_combined}) == 3),
        f"lens=({len(b_bank_only_new)//2},{len(b_jspace_only)//2},{len(b_combined)//2}B)",
    )

    return passed, failed


# ---- Independent Pure-Python MI_LINEAR_TAP Twin Verifier ----


def tap_check_no_overflow(
    site_dim: int, T: int, rows: int, max_abs_v: int, max_abs_wire: int
) -> Tuple[bool, str]:
    if not (1 <= site_dim <= MI_TAP_MAX_DIM):
        return False, f"site_dim={site_dim} out of [1, {MI_TAP_MAX_DIM}]"
    if not (2 <= T <= MI_TAP_MAX_T):
        return False, f"T={T} out of [2, {MI_TAP_MAX_T}]"
    if not (1 <= rows <= MI_TAP_MAX_ROWS):
        return False, f"rows={rows} out of [1, {MI_TAP_MAX_ROWS}]"
    if not (1 <= max_abs_v <= MI_TAP_MAX_ABS_V):
        return False, f"max_abs_v={max_abs_v} out of [1, {MI_TAP_MAX_ABS_V}]"
    if not (1 <= max_abs_wire <= MI_TAP_MAX_ABS_V):
        return False, f"max_abs_wire={max_abs_wire} out of [1, {MI_TAP_MAX_ABS_V}]"
    b_max = site_dim * max_abs_v * max_abs_wire
    if b_max > MI_TAP_MAX_BMAX:
        return False, f"B_max={b_max} > MI_TAP_MAX_BMAX={MI_TAP_MAX_BMAX}"
    return True, ""


def build_fplt_bytes(
    *,
    layer: int,
    site_id: int,
    repr_kind: int,
    site_dim: int,
    rows: int,
    max_abs_v: int,
    max_abs_wire: int,
    row_kinds: List[int],
    row_scales: List[float],
    V_tilde: Optional[List[int]] = None,
    indices: Optional[List[int]] = None,
) -> bytes:
    assert len(row_kinds) == rows and len(row_scales) == rows
    hdr = b"FPLT" + struct.pack(
        "<8I", 1, layer, site_id, repr_kind, site_dim, rows, max_abs_v, max_abs_wire
    )
    rk = bytes(row_kinds)
    sc = struct.pack(f"<{rows}f", *row_scales)
    if repr_kind == MI_TAP_REPR_DENSE:
        assert V_tilde is not None and len(V_tilde) == rows * site_dim
        payload = struct.pack(f"<{rows * site_dim}i", *V_tilde)
    else:
        assert indices is not None and len(indices) == rows
        payload = struct.pack(f"<{rows}I", *indices)
    return hdr + rk + sc + payload


def parse_fplt_bytes(
    raw: bytes, num_layers: Optional[int] = None
) -> Tuple[bool, Optional[dict], str]:
    if len(raw) < 36:
        return False, None, f"FPLT too small ({len(raw)} bytes)"
    if raw[:4] != b"FPLT":
        return False, None, f"bad FPLT magic {raw[:4]!r}"
    ver, layer, site_id, repr_kind, site_dim, rows, max_abs_v, max_abs_wire = struct.unpack_from(
        "<8I", raw, 4
    )
    if ver != 1:
        return False, None, f"unsupported FPLT version {ver}"
    if num_layers is not None and layer >= num_layers:
        return False, None, f"FPLT layer {layer} >= num_layers {num_layers}"
    if site_id > 4:
        return False, None, f"FPLT unknown site_id {site_id}"
    if repr_kind not in (MI_TAP_REPR_DENSE, MI_TAP_REPR_SPARSE_INDICES):
        return False, None, f"FPLT unknown repr_kind {repr_kind}"
    ok, err = tap_check_no_overflow(site_dim, 2, rows, max_abs_v, max_abs_wire)
    if not ok:
        return False, None, f"FPLT overflow guard: {err}"
    if repr_kind == MI_TAP_REPR_SPARSE_INDICES and max_abs_v != 1:
        return False, None, f"FPLT SPARSE_INDICES requires max_abs_v == 1, got {max_abs_v}"

    payload_len = (4 * rows * site_dim) if repr_kind == MI_TAP_REPR_DENSE else (4 * rows)
    expected_len = 36 + rows + 4 * rows + payload_len
    if len(raw) != expected_len:
        return False, None, f"FPLT size mismatch: {len(raw)} != {expected_len}"

    off = 36
    row_kinds = list(raw[off : off + rows])
    if any(k > 3 for k in row_kinds):
        return False, None, "FPLT invalid row_kind > 3"
    off += rows

    row_scales = list(struct.unpack_from(f"<{rows}f", raw, off))
    for s in row_scales:
        if not math.isfinite(s) or s < 0.0:
            return False, None, f"FPLT invalid scale {s}"
    off += 4 * rows

    V_tilde: List[int] = []
    indices: List[int] = []
    if repr_kind == MI_TAP_REPR_DENSE:
        V_tilde = list(struct.unpack_from(f"<{rows * site_dim}i", raw, off))
        for idx, v in enumerate(V_tilde):
            if v < -max_abs_v or v > max_abs_v:
                return False, None, f"FPLT V_tilde[{idx}]={v} out of [-{max_abs_v}, {max_abs_v}]"
    else:
        indices = list(struct.unpack_from(f"<{rows}I", raw, off))
        for i, v in enumerate(indices):
            if v >= site_dim:
                return False, None, f"FPLT indices[{i}]={v} >= site_dim={site_dim}"
            if i > 0 and v <= indices[i - 1]:
                return False, None, f"FPLT indices not strictly increasing at {i}: {indices[i-1]} >= {v}"

    basis_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, TAP_BASIS_HASH_IDX, raw)
    return (
        True,
        {
            "version": ver,
            "layer": layer,
            "site_id": site_id,
            "repr_kind": repr_kind,
            "site_dim": site_dim,
            "rows": rows,
            "max_abs_v": max_abs_v,
            "max_abs_wire": max_abs_wire,
            "row_kinds": row_kinds,
            "row_scales": row_scales,
            "V_tilde": V_tilde,
            "indices": indices,
            "basis_digest": basis_digest,
        },
        "",
    )


def build_fplc_bytes(slots: List[dict]) -> bytes:
    parts = [b"FPLC", struct.pack("<2I", 1, len(slots))]
    for s in slots:
        if not s["active"]:
            parts.append(b"\x00" * 76)
            continue
        bd = s["basis_digest"]
        assert len(bd) == 32
        T = s["T"]
        rows = s["rows"]
        C = s["C"]
        assert len(C) == T * rows
        parts.append(
            struct.pack(
                "<11I",
                1,
                s["layer"],
                s["site_id"],
                s["repr_kind"],
                s["site_dim"],
                rows,
                T,
                s.get("t_start", 0),
                s.get("t_end", T),
                s["max_abs_v"],
                s["max_abs_wire"],
            )
            + bd
        )
        parts.append(struct.pack(f"<{T * rows}q", *C))
    return b"".join(parts)


def parse_fplc_bytes(
    raw: bytes,
    expected_n_slots: Optional[int] = None,
    expected_T: Optional[int] = None,
) -> Tuple[bool, Optional[List[dict]], str]:
    if len(raw) < 12:
        return False, None, f"FPLC too small ({len(raw)} bytes)"
    if raw[:4] != b"FPLC":
        return False, None, f"bad FPLC magic {raw[:4]!r}"
    ver, n_slots = struct.unpack_from("<2I", raw, 4)
    if ver != 1:
        return False, None, f"unsupported FPLC version {ver}"
    if not (1 <= n_slots <= MI_TAP_MAX_SLOTS):
        return False, None, f"FPLC n_slots={n_slots} out of [1, {MI_TAP_MAX_SLOTS}]"
    if expected_n_slots is not None and n_slots != expected_n_slots:
        return False, None, f"FPLC n_slots={n_slots} != expected {expected_n_slots}"

    off = 12
    out: List[dict] = []
    for s in range(n_slots):
        if off + 76 > len(raw):
            return False, None, f"FPLC truncated at slot {s} header"
        (
            active,
            layer,
            site_id,
            repr_kind,
            site_dim,
            rows,
            T,
            t_start,
            t_end,
            max_abs_v,
            max_abs_wire,
        ) = struct.unpack_from("<11I", raw, off)
        basis_digest = raw[off + 44 : off + 76]
        off += 76
        if active == 0:
            if (
                layer != 0
                or site_id != 0
                or repr_kind != 0
                or site_dim != 0
                or rows != 0
                or T != 0
                or t_start != 0
                or t_end != 0
                or max_abs_v != 0
                or max_abs_wire != 0
                or basis_digest != (b"\x00" * 32)
            ):
                return False, None, f"FPLC inactive slot {s} has non-zero header fields"
            out.append(
                {
                    "active": False,
                    "layer": 0,
                    "site_id": 0,
                    "repr_kind": 0,
                    "site_dim": 0,
                    "rows": 0,
                    "T": 0,
                    "t_start": 0,
                    "t_end": 0,
                    "max_abs_v": 0,
                    "max_abs_wire": 0,
                    "basis_digest": b"\x00" * 32,
                    "C_digest": b"\x00" * 32,
                    "C": [],
                }
            )
            continue
        if active != 1:
            return False, None, f"FPLC slot {s} invalid active={active}"
        if site_id > 4:
            return False, None, f"FPLC slot {s} unknown site_id={site_id}"
        if repr_kind not in (MI_TAP_REPR_DENSE, MI_TAP_REPR_SPARSE_INDICES):
            return False, None, f"FPLC slot {s} unknown repr_kind={repr_kind}"
        if repr_kind == MI_TAP_REPR_SPARSE_INDICES and max_abs_v != 1:
            return False, None, f"FPLC slot {s} SPARSE_INDICES max_abs_v={max_abs_v} != 1"
        ok, err = tap_check_no_overflow(site_dim, T, rows, max_abs_v, max_abs_wire)
        if not ok:
            return False, None, f"FPLC slot {s} overflow guard: {err}"
        if t_start != 0 or t_end != T:
            return False, None, f"FPLC slot {s} invalid span [{t_start}, {t_end}) for T={T}"
        if expected_T is not None and T != expected_T:
            return False, None, f"FPLC slot {s} T={T} != expected_T={expected_T}"
        n_bytes = 8 * T * rows
        if off + n_bytes > len(raw):
            return False, None, f"FPLC slot {s} truncated payload"
        c_bytes = raw[off : off + n_bytes]
        off += n_bytes
        C = list(struct.unpack(f"<{T * rows}q", c_bytes))
        b_max = site_dim * max_abs_v * max_abs_wire
        for idx, val in enumerate(C):
            if val < -b_max or val > b_max:
                return False, None, f"FPLC slot {s} C[{idx}]={val} out of [-{b_max}, {b_max}]"
        c_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, TAP_C_HASH_IDX, c_bytes)
        out.append(
            {
                "active": True,
                "layer": layer,
                "site_id": site_id,
                "repr_kind": repr_kind,
                "site_dim": site_dim,
                "rows": rows,
                "T": T,
                "t_start": t_start,
                "t_end": t_end,
                "max_abs_v": max_abs_v,
                "max_abs_wire": max_abs_wire,
                "basis_digest": basis_digest,
                "C_digest": c_digest,
                "C": C,
            }
        )
    if off != len(raw):
        return False, None, f"FPLC trailing bytes: {len(raw) - off}"
    return True, out, ""


def compute_tap_binding_bytes(tap_slots_policy: int, tap_slots: List[dict]) -> bytes:
    """Canonical MI_LINEAR_TAP binding bytes appended to mi_binding_bytes when tap_slots_policy > 0."""
    if tap_slots_policy == 0:
        return b""
    assert len(tap_slots) == tap_slots_policy
    parts = [b"FPLINTAP", struct.pack("<I", tap_slots_policy)]
    for s in tap_slots:
        if not s["active"]:
            parts.append(b"\x00" * 108)
            continue
        bd = bytes.fromhex(s["basis_digest_hex"]) if "basis_digest_hex" in s else s["basis_digest"]
        cd = bytes.fromhex(s["C_digest_hex"]) if "C_digest_hex" in s else s["C_digest"]
        assert len(bd) == 32 and len(cd) == 32
        part = (
            struct.pack(
                "<11I",
                1,
                s["layer"],
                s["site_id"],
                s["repr_kind"],
                s["site_dim"],
                s["rows"],
                s["T"],
                s.get("t_start", 0),
                s.get("t_end", s["T"]),
                s["max_abs_v"],
                s["max_abs_wire"],
            )
            + bd
            + cd
        )
        assert len(part) == 108
        parts.append(part)
    out = b"".join(parts)
    assert len(out) == 12 + 108 * tap_slots_policy
    return out


def compute_full_binding_hex(
    bank_enabled: bool,
    bank_mode: bool,
    bank_size: int,
    bank_slots: List[dict],
    jspace_slots_policy: int,
    jspace_slots: List[dict],
    tap_slots_policy: int,
    tap_slots: List[dict],
) -> str:
    prefix = bytes.fromhex(compute_canonical_binding_hex(bank_mode, bank_size, bank_slots)) if bank_enabled else b""
    mid = compute_jspace_binding_bytes(jspace_slots_policy, jspace_slots)
    suffix = compute_tap_binding_bytes(tap_slots_policy, tap_slots)
    return (prefix + mid + suffix).hex()


def mi_derive_tap_gamma(req_digest: bytes, slot_s: int) -> E:
    """Independent pure-Python twin of mi::mi_derive_tap_gamma(req_digest, slot_s)."""
    assert len(req_digest) == 32
    limbs: List[int] = []
    ctr = 0
    while len(limbs) < 3:
        msg = b"FPLTGAMMA" + req_digest + struct.pack("<II", slot_s, ctr)
        digest = blk_blake2b(BLK_DOMAIN_STATEMENT, TAP_GAMMA_HASH_IDX, msg)
        for i in range(4):
            w = struct.unpack_from("<Q", digest, 8 * i)[0]
            if w < P:
                limbs.append(w)
                if len(limbs) == 3:
                    break
        ctr += 1
    return E(limbs[0], limbs[1], limbs[2])


def tap_fold_dense(V_tilde: List[int], site_dim: int, rows: int, gamma: E) -> List[E]:
    return jspace_fold_basis(V_tilde, site_dim, rows, gamma)


def tap_fold_sparse(indices: List[int], site_dim: int, rows: int, gamma: E) -> List[E]:
    assert len(indices) == rows
    w = [ZERO] * site_dim
    g_pow = ONE
    for m in range(rows):
        idx = indices[m]
        assert 0 <= idx < site_dim
        w[idx] = w[idx] + g_pow
        g_pow = g_pow * gamma
    return w


def verify_tap_vector(vec: dict) -> Tuple[bool, str]:
    """Cross-check one dumped MI_LINEAR_TAP vector from mi_soundness_test against independent Python twin."""
    name = vec["name"]
    expect_pass = vec["expect_pass"]
    repr_kind = vec["repr_kind"]
    site_dim = vec["site_dim"]
    lt = vec["lt"]
    T = 1 << lt
    rows = vec["rows"]
    max_abs_v = vec["max_abs_v"]
    max_abs_wire = vec["max_abs_wire"]
    C = vec["C"]
    wire_matrix = vec["wire"]
    req_digest = bytes.fromhex(vec["req_digest_hex"])
    slot_s = vec["slot_s"]
    zt_msb = [E.from_list(x) for x in vec["zt_msb"]]

    gamma = mi_derive_tap_gamma(req_digest, slot_s)
    if "cpp_gamma" in vec:
        cpp_gamma = E.from_list(vec["cpp_gamma"])
        if gamma != cpp_gamma:
            return False, f"{name}: tap gamma mismatch python={gamma} != cpp={cpp_gamma}"

    if "verifier_binding_hex" in vec:
        expected_bind = compute_full_binding_hex(
            bank_enabled=vec.get("bank_enabled", False),
            bank_mode=vec.get("bank_mode", False),
            bank_size=vec.get("bank_size", 1),
            bank_slots=vec.get("bank_slots", []),
            jspace_slots_policy=vec.get("jspace_slots_policy", 0),
            jspace_slots=vec.get("jspace_slots", []),
            tap_slots_policy=vec["tap_slots_policy"],
            tap_slots=vec["tap_slots"],
        )
        if expected_bind != vec["verifier_binding_hex"]:
            return (
                False,
                f"{name}: tap binding mismatch python={expected_bind[:32]}... != cpp={vec['verifier_binding_hex'][:32]}...",
            )

    ok_ov, _ = tap_check_no_overflow(site_dim, T, rows, max_abs_v, max_abs_wire)
    b_max = site_dim * max_abs_v * max_abs_wire
    bounds_ok = ok_ov and all(-b_max <= c <= b_max for c in C)

    if repr_kind == MI_TAP_REPR_DENSE:
        w = tap_fold_dense(vec["V_tilde"], site_dim, rows, gamma)
    else:
        w = tap_fold_sparse(vec["indices"], site_dim, rows, gamma)

    lhs = jspace_eval_lhs(wire_matrix, w, zt_msb)
    rhs = jspace_eval_rhs(C, T, rows, gamma, zt_msb)
    claim_ok = bounds_ok and (lhs == rhs)

    if "cpp_rhs" in vec:
        cpp_rhs = E.from_list(vec["cpp_rhs"])
        if rhs != cpp_rhs:
            return False, f"{name}: tap rhs mismatch python={rhs} != cpp={cpp_rhs}"
    if "cpp_ok" in vec and claim_ok != vec["cpp_ok"]:
        return False, f"{name}: Python claim_ok={claim_ok} != C++ cpp_ok={vec['cpp_ok']}"
    if claim_ok != expect_pass:
        return False, f"{name}: claim_ok={claim_ok} != expect_pass={expect_pass}"

    return True, f"expect={'ACCEPT' if expect_pass else 'REJECT'} bounds={int(bounds_ok)} claim={int(lhs == rhs)}"


def self_test_tap() -> Tuple[int, int]:
    """Run independent pure-Python MI_LINEAR_TAP soundness & adversarial parser self-tests."""
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] tap_py/{name:<44s} {detail}")
        else:
            failed += 1
            print(f"[FAIL] tap_py/{name:<44s} {detail}")

    d = 16
    lt = 3
    T = 1 << lt
    rows_dense = 5  # 2 PROBE + 3 JPP_SVD (stacked)
    max_abs_v = MI_TAP_MAX_ABS_V
    max_abs_wire = 2047

    wire_mat = [[(((t * 173 + j * 881) % 4095) - 2047) for j in range(d)] for t in range(T)]
    wire_mat[0][0] = 2047
    wire_mat[T - 1][d - 1] = -2047

    V_dense = [
        (((m * 3571 + j * 1499) % (2 * max_abs_v + 1)) - max_abs_v)
        for m in range(rows_dense)
        for j in range(d)
    ]
    V_dense[0] = max_abs_v
    V_dense[-1] = -max_abs_v
    C_dense = [
        sum(V_dense[m * d + j] * wire_mat[t][j] for j in range(d))
        for t in range(T)
        for m in range(rows_dense)
    ]

    fplt_dense = build_fplt_bytes(
        layer=15,
        site_id=0,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=d,
        rows=rows_dense,
        max_abs_v=max_abs_v,
        max_abs_wire=max_abs_wire,
        row_kinds=[0, 0, 1, 1, 1],
        row_scales=[1.0, 1.0, 0.5, 0.25, 0.125],
        V_tilde=V_dense,
    )
    ok_d, bd_obj, err_d = parse_fplt_bytes(fplt_dense, num_layers=32)
    check("fplt_dense_stacked_honest_parse", ok_d and bd_obj is not None, err_d)
    assert bd_obj is not None

    # Sparse neuron tap on site=1 (m)
    sp_indices = [1, 4, 9, 15]
    rows_sp = len(sp_indices)
    C_sp = [wire_mat[t][idx] for t in range(T) for idx in sp_indices]
    fplt_sp = build_fplt_bytes(
        layer=15,
        site_id=1,
        repr_kind=MI_TAP_REPR_SPARSE_INDICES,
        site_dim=d,
        rows=rows_sp,
        max_abs_v=1,
        max_abs_wire=max_abs_wire,
        row_kinds=[2] * rows_sp,
        row_scales=[1.0] * rows_sp,
        indices=sp_indices,
    )
    ok_s, bs_obj, err_s = parse_fplt_bytes(fplt_sp, num_layers=32)
    check("fplt_sparse_honest_parse", ok_s and bs_obj is not None, err_s)
    assert bs_obj is not None

    fplc_raw = build_fplc_bytes(
        [
            {
                "active": True,
                "layer": 15,
                "site_id": 0,
                "repr_kind": MI_TAP_REPR_DENSE,
                "site_dim": d,
                "rows": rows_dense,
                "T": T,
                "max_abs_v": max_abs_v,
                "max_abs_wire": max_abs_wire,
                "basis_digest": bd_obj["basis_digest"],
                "C": C_dense,
            },
            {
                "active": True,
                "layer": 15,
                "site_id": 1,
                "repr_kind": MI_TAP_REPR_SPARSE_INDICES,
                "site_dim": d,
                "rows": rows_sp,
                "T": T,
                "max_abs_v": 1,
                "max_abs_wire": max_abs_wire,
                "basis_digest": bs_obj["basis_digest"],
                "C": C_sp,
            },
            {"active": False},
        ]
    )
    ok_c, slots, err_c = parse_fplc_bytes(fplc_raw, expected_n_slots=3, expected_T=T)
    check("fplc_honest_mixed_parse", ok_c and slots is not None and len(slots) == 3, err_c)
    assert slots is not None

    # Exact gamma-folded claim checks (DENSE & SPARSE + algebraic equivalence)
    req_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, 0x5678, b"tap_test_req_digest")
    gamma0 = mi_derive_tap_gamma(req_digest, 0)
    gamma1 = mi_derive_tap_gamma(req_digest, 1)
    zt_msb = [E(19, 31, 47), E(103, 223, 311), E(991, 1019, 1031)]

    w_dense = tap_fold_dense(V_dense, d, rows_dense, gamma0)
    lhs_d = jspace_eval_lhs(wire_mat, w_dense, zt_msb)
    rhs_d = jspace_eval_rhs(C_dense, T, rows_dense, gamma0, zt_msb)
    check("dense_stacked_honest_claim", lhs_d == rhs_d)

    w_sp = tap_fold_sparse(sp_indices, d, rows_sp, gamma1)
    V_sp_as_dense = [1 if j == sp_indices[m] else 0 for m in range(rows_sp) for j in range(d)]
    w_sp_via_dense = tap_fold_dense(V_sp_as_dense, d, rows_sp, gamma1)
    lhs_s = jspace_eval_lhs(wire_mat, w_sp, zt_msb)
    rhs_s = jspace_eval_rhs(C_sp, T, rows_sp, gamma1, zt_msb)
    check("sparse_honest_claim_and_dense_equiv", (lhs_s == rhs_s) and (w_sp == w_sp_via_dense))

    # Forgery +1 on PROBE row 0 and JPP row 4 in stacked DENSE, and on SPARSE neuron row 2
    C_d_f = list(C_dense)
    C_d_f[2 * rows_dense + 0] += 1
    check("dense_probe_row_forgery_rejected", lhs_d != jspace_eval_rhs(C_d_f, T, rows_dense, gamma0, zt_msb))
    C_s_f = list(C_sp)
    C_s_f[5 * rows_sp + 2] -= 1
    check("sparse_neuron_forgery_rejected", lhs_s != jspace_eval_rhs(C_s_f, T, rows_sp, gamma1, zt_msb))

    # Mod-p wraparound caught by B_max
    b_max = d * max_abs_v * max_abs_wire
    C_p = list(C_dense)
    C_p[0] += P
    check(
        "mod_p_wraparound_caught_by_bmax",
        (lhs_d == jspace_eval_rhs(C_p, T, rows_dense, gamma0, zt_msb))
        and not all(-b_max <= c <= b_max for c in C_p),
    )

    # INT64_MIN and B_max + 1 rejected by FPLC parser
    for lbl, bad_val in (("fplc_bmax_plus1_rejected", b_max + 1), ("fplc_int64_min_rejected", -(1 << 63))):
        C_bad = list(C_dense)
        C_bad[0] = bad_val
        raw_bad = build_fplc_bytes(
            [
                {
                    "active": True,
                    "layer": 15,
                    "site_id": 0,
                    "repr_kind": MI_TAP_REPR_DENSE,
                    "site_dim": d,
                    "rows": rows_dense,
                    "T": T,
                    "max_abs_v": max_abs_v,
                    "max_abs_wire": max_abs_wire,
                    "basis_digest": bd_obj["basis_digest"],
                    "C": C_bad,
                }
            ]
        )
        ok_b, _, err_b = parse_fplc_bytes(raw_bad, expected_n_slots=1, expected_T=T)
        check(lbl, not ok_b, err_b)

    # INT32_MIN rejected by FPLT parser
    V_i32min = list(V_dense)
    V_i32min[0] = -(1 << 31)
    raw_i32 = build_fplt_bytes(
        layer=15,
        site_id=0,
        repr_kind=MI_TAP_REPR_DENSE,
        site_dim=d,
        rows=rows_dense,
        max_abs_v=max_abs_v,
        max_abs_wire=max_abs_wire,
        row_kinds=[0, 0, 1, 1, 1],
        row_scales=[1.0] * rows_dense,
        V_tilde=V_i32min,
    )
    ok_i32, _, err_i32 = parse_fplt_bytes(raw_i32, num_layers=32)
    check("fplt_int32_min_rejected", not ok_i32, err_i32)

    # SPARSE_INDICES adversarial: duplicate, unsorted, out-of-bounds, max_abs_v != 1
    for lbl, bad_idx, bad_mv in (
        ("sparse_duplicate_index_rejected", [1, 4, 4, 15], 1),
        ("sparse_unsorted_index_rejected", [1, 9, 4, 15], 1),
        ("sparse_oob_index_rejected", [1, 4, 9, d], 1),
        ("sparse_max_v_ne1_rejected", [1, 4, 9, 15], 2),
    ):
        raw_sp_bad = build_fplt_bytes(
            layer=15,
            site_id=1,
            repr_kind=MI_TAP_REPR_SPARSE_INDICES,
            site_dim=d,
            rows=4,
            max_abs_v=bad_mv,
            max_abs_wire=max_abs_wire,
            row_kinds=[2] * 4,
            row_scales=[1.0] * 4,
            indices=bad_idx,
        )
        ok_sb, _, err_sb = parse_fplt_bytes(raw_sp_bad, num_layers=32)
        check(lbl, not ok_sb, err_sb)

    # Parameter boundary guards: site_dim=32768/32769, R=0/1025, T=4096/4097
    check(
        "param_bounds_dim_R_T",
        tap_check_no_overflow(32768, 4096, 1024, 32767, 4095)[0]
        and (not tap_check_no_overflow(32769, 4096, 1024, 32767, 4095)[0])
        and (not tap_check_no_overflow(4096, 4096, 0, 32767, 2047)[0])
        and (not tap_check_no_overflow(4096, 4096, 1025, 32767, 2047)[0])
        and (not tap_check_no_overflow(4096, 4097, 128, 32767, 2047)[0]),
    )

    # Dirty inactive slot rejected
    bad_inact = bytearray(fplc_raw)
    bad_inact[-1] = 1
    ok_di, _, err_di = parse_fplc_bytes(bytes(bad_inact), expected_n_slots=3, expected_T=T)
    check("fplc_dirty_inactive_slot_rejected", not ok_di, err_di)

    # Domain separation: tap_gamma != jspace_gamma, and tap binding != jspace binding
    g_js = mi_derive_jspace_gamma(req_digest, 0)
    b_tap_only = compute_full_binding_hex(False, False, 1, [], 0, [], 3, slots)
    b_none = compute_full_binding_hex(False, False, 1, [], 0, [], 0, [])
    check(
        "domain_separation_gamma_and_binding",
        (gamma0 != g_js) and (len(b_tap_only) == 2 * (12 + 3 * 108)) and (b_none == ""),
    )

    # 256-slot boundary test: 256 slots accepted, 257 slots rejected
    raw_256 = build_fplc_bytes([{"active": False}] * MI_TAP_MAX_SLOTS)
    ok_256, slots_256, err_256 = parse_fplc_bytes(raw_256, expected_n_slots=MI_TAP_MAX_SLOTS, expected_T=T)
    raw_257 = build_fplc_bytes([{"active": False}] * (MI_TAP_MAX_SLOTS + 1))
    ok_257, _, _ = parse_fplc_bytes(raw_257, expected_n_slots=MI_TAP_MAX_SLOTS + 1, expected_T=T)
    b_tap_256 = compute_tap_binding_bytes(MI_TAP_MAX_SLOTS, slots_256 or [])
    check(
        "tap_slot_cap_256_valid_257_rejected",
        (MI_TAP_MAX_SLOTS == 256)
        and ok_256
        and (slots_256 is not None)
        and (len(slots_256) == 256)
        and (len(b_tap_256) == 12 + 256 * 108)
        and (not ok_257),
        err_256,
    )

    return passed, failed


# ---- Independent Pure-Python MI_STEER Twin Verifier ----


def steer_check_caps(
    dim: int,
    repr_kind: int,
    nnz: int,
    gate_mode: int,
    alpha: int,
    shift: int,
    max_abs_w: int,
    max_abs_u: int,
) -> Tuple[bool, str]:
    if not (1 <= dim <= MI_STEER_MAX_DIM):
        return False, f"dim={dim} out of [1, {MI_STEER_MAX_DIM}]"
    if repr_kind == MI_STEER_REPR_DENSE:
        if nnz != dim:
            return False, f"DENSE nnz={nnz} != dim={dim}"
    elif repr_kind == MI_STEER_REPR_SPARSE_INDICES:
        if not (1 <= nnz <= MI_STEER_MAX_SPARSE and nnz <= dim):
            return False, f"SPARSE nnz={nnz} out of [1, min({MI_STEER_MAX_SPARSE}, {dim})]"
    else:
        return False, f"unknown repr_kind={repr_kind}"
    if gate_mode not in (
        MI_STEER_GATE_CONST,
        MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_COND_LT,
        MI_STEER_GATE_COND_SPAN_MAX,
        MI_STEER_GATE_PROPORTIONAL,
    ):
        return False, f"unknown gate_mode={gate_mode}"
    if not (1 <= max_abs_w <= MI_STEER_MAX_ABS_W):
        return False, f"max_abs_w={max_abs_w} out of [1, {MI_STEER_MAX_ABS_W}]"
    if not (1 <= max_abs_u <= MI_STEER_MAX_ABS_U):
        return False, f"max_abs_u={max_abs_u} out of [1, {MI_STEER_MAX_ABS_U}]"
    if max_abs_w * max_abs_u > MI_STEER_MAX_DELTA:
        return False, f"max_abs_w*max_abs_u={max_abs_w * max_abs_u} > {MI_STEER_MAX_DELTA}"
    if alpha < -max_abs_w or alpha > max_abs_w:
        return False, f"alpha={alpha} out of [-{max_abs_w}, {max_abs_w}]"
    if gate_mode == MI_STEER_GATE_PROPORTIONAL:
        if shift > MI_STEER_MAX_SHIFT:
            return False, f"PROPORTIONAL shift={shift} > {MI_STEER_MAX_SHIFT}"
    else:
        if shift != 0:
            return False, f"non-PROPORTIONAL shift={shift} must be 0"
    return True, ""


def build_fpls_bytes(
    *,
    layer: int,
    write_site_id: int,
    dim: int,
    repr_kind: int,
    gate_mode: int,
    flags: int = MI_STEER_FLAG_REPLY_SPAN,
    src_tap_slot: int = 0,
    src_row_idx: int = 0,
    t_start: int = 0,
    t_end: int = 0,
    alpha: int = 1,
    shift: int = 0,
    max_abs_w: int = 1024,
    max_abs_u: int = 1024,
    threshold: int = 0,
    u_dense: Optional[List[int]] = None,
    indices: Optional[List[int]] = None,
    values: Optional[List[int]] = None,
    nnz_override: Optional[int] = None,
    version: int = 1,
    magic: bytes = b"FPLS",
) -> bytes:
    if repr_kind == MI_STEER_REPR_DENSE:
        assert u_dense is not None
        nnz = dim if nnz_override is None else nnz_override
        payload = struct.pack(f"<{len(u_dense)}h", *u_dense)
    else:
        assert indices is not None and values is not None
        nnz = len(indices) if nnz_override is None else nnz_override
        payload = struct.pack(f"<{len(indices)}I", *indices) + struct.pack(f"<{len(values)}h", *values)
    hdr = magic + struct.pack(
        "<12Ii3Iq",
        version,
        layer,
        write_site_id,
        dim,
        repr_kind,
        nnz,
        gate_mode,
        flags,
        src_tap_slot,
        src_row_idx,
        t_start,
        t_end,
        alpha,
        shift,
        max_abs_w,
        max_abs_u,
        threshold,
    )
    assert len(hdr) == 76
    return hdr + payload


def parse_fpls_bytes(
    raw: bytes,
    num_layers: Optional[int] = None,
    expected_dim: Optional[int] = None,
    expected_T: Optional[int] = None,
) -> Tuple[bool, Optional[dict], str]:
    if len(raw) < 76:
        return False, None, f"FPLS too small ({len(raw)} bytes)"
    if raw[:4] != b"FPLS":
        return False, None, f"bad FPLS magic {raw[:4]!r}"
    (
        ver,
        layer,
        write_site_id,
        dim,
        repr_kind,
        nnz,
        gate_mode,
        flags,
        src_tap_slot,
        src_row_idx,
        t_start,
        t_end,
        alpha,
        shift,
        max_abs_w,
        max_abs_u,
        threshold,
    ) = struct.unpack_from("<12Ii3Iq", raw, 4)
    if ver != 1:
        return False, None, f"unsupported FPLS version {ver}"
    if num_layers is not None and layer >= num_layers:
        return False, None, f"FPLS layer {layer} >= num_layers {num_layers}"
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        return False, None, f"FPLS unknown write_site_id {write_site_id}"
    if expected_dim is not None and dim != expected_dim:
        return False, None, f"FPLS dim={dim} != expected_dim={expected_dim}"
    if (flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0:
        return False, None, f"FPLS reserved flag bits set: 0x{flags:x}"
    ok_caps, err_caps = steer_check_caps(dim, repr_kind, nnz, gate_mode, alpha, shift, max_abs_w, max_abs_u)
    if not ok_caps:
        return False, None, f"FPLS cap violation: {err_caps}"
    if gate_mode == MI_STEER_GATE_CONST:
        if src_tap_slot != 0 or src_row_idx != 0:
            return False, None, f"FPLS CONST requires src_tap_slot=0, src_row_idx=0"
    if gate_mode not in (MI_STEER_GATE_COND_GT, MI_STEER_GATE_COND_LT, MI_STEER_GATE_COND_SPAN_MAX):
        if threshold != 0:
            return False, None, f"FPLS gate_mode={gate_mode} requires threshold=0, got {threshold}"
    if flags & MI_STEER_FLAG_REPLY_SPAN:
        if t_start != 0 or t_end != 0:
            return False, None, f"FPLS REPLY_SPAN requires t_start=0, t_end=0"
    else:
        if t_start > t_end:
            return False, None, f"FPLS t_start={t_start} > t_end={t_end}"
        if expected_T is not None and t_end > expected_T:
            return False, None, f"FPLS t_end={t_end} > expected_T={expected_T}"

    payload_len = (2 * dim) if repr_kind == MI_STEER_REPR_DENSE else (4 * nnz + 2 * nnz)
    expected_len = 76 + payload_len
    if len(raw) != expected_len:
        return False, None, f"FPLS size mismatch: {len(raw)} != {expected_len}"

    u_dense: List[int] = []
    indices: List[int] = []
    values: List[int] = []
    if repr_kind == MI_STEER_REPR_DENSE:
        u_dense = list(struct.unpack_from(f"<{dim}h", raw, 76))
        for j, v in enumerate(u_dense):
            if v < -max_abs_u or v > max_abs_u:
                return False, None, f"FPLS dense u[{j}]={v} out of [-{max_abs_u}, {max_abs_u}]"
    else:
        indices = list(struct.unpack_from(f"<{nnz}I", raw, 76))
        for i, idx in enumerate(indices):
            if idx >= dim:
                return False, None, f"FPLS sparse indices[{i}]={idx} >= dim={dim}"
            if i > 0 and idx <= indices[i - 1]:
                return False, None, f"FPLS sparse indices not strictly increasing at {i}: {indices[i-1]} >= {idx}"
        values = list(struct.unpack_from(f"<{nnz}h", raw, 76 + 4 * nnz))
        for i, v in enumerate(values):
            if v < -max_abs_u or v > max_abs_u:
                return False, None, f"FPLS sparse values[{i}]={v} out of [-{max_abs_u}, {max_abs_u}]"

    steer_digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_STEER_HASH_SPEC, raw)
    return (
        True,
        {
            "version": ver,
            "layer": layer,
            "write_site_id": write_site_id,
            "dim": dim,
            "repr_kind": repr_kind,
            "nnz": nnz,
            "gate_mode": gate_mode,
            "flags": flags,
            "src_tap_slot": src_tap_slot,
            "src_row_idx": src_row_idx,
            "t_start": t_start,
            "t_end": t_end,
            "alpha": alpha,
            "shift": shift,
            "max_abs_w": max_abs_w,
            "max_abs_u": max_abs_u,
            "threshold": threshold,
            "u_dense": u_dense,
            "indices": indices,
            "values": values,
            "steer_digest": steer_digest,
        },
        "",
    )


def steer_is_causal_pair(tap_layer: int, tap_site_id: int, steer_layer: int, write_site_id: int) -> bool:
    """Strict causal partial order between MI_LINEAR_TAP read site and MI_STEER write site."""
    if tap_site_id not in (0, 1, 2):
        return False
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        return False
    if tap_layer < steer_layer:
        return True
    if tap_layer == steer_layer:
        if tap_site_id in (0, 2):
            return True
        if tap_site_id == 1 and write_site_id == MI_STEER_SITE_POST_FFN:
            return True
    return False


def steer_check_causal(spec: dict, tap_slots: List[dict]) -> Tuple[bool, str]:
    """Validate causality and source tap reference for a parsed FPLS steer spec."""
    if spec["gate_mode"] == MI_STEER_GATE_CONST:
        return True, ""
    slot_idx = spec["src_tap_slot"]
    row_idx = spec["src_row_idx"]
    if slot_idx >= len(tap_slots):
        return False, f"src_tap_slot={slot_idx} >= len(tap_slots)={len(tap_slots)}"
    tap = tap_slots[slot_idx]
    if not tap.get("active", False):
        return False, f"src_tap_slot={slot_idx} is inactive"
    if row_idx >= tap["rows"]:
        return False, f"src_row_idx={row_idx} >= tap.rows={tap['rows']}"
    if not steer_is_causal_pair(tap["layer"], tap["site_id"], spec["layer"], spec["write_site_id"]):
        return (
            False,
            f"non-causal: tap(L={tap['layer']}, site={tap['site_id']}) -> "
            f"steer(L={spec['layer']}, write_site={spec['write_site_id']})",
        )
    return True, ""


def steer_round_half_away_from_zero(raw: int, shift: int) -> int:
    """Exact symmetric round-half-away-from-zero of raw / 2^shift."""
    assert 0 <= shift <= MI_STEER_MAX_SHIFT
    if shift == 0:
        return raw
    half = 1 << (shift - 1)
    if raw >= 0:
        return (raw + half) >> shift
    return -((-raw + half) >> shift)


def steer_eval_gates(
    spec: dict,
    T: int,
    req_r: int,
    req_e: int,
    C_row: Optional[List[int]] = None,
) -> List[int]:
    """Deterministic exact integer gate computation w[0..T-1]."""
    flags = spec["flags"]
    t_lo, t_hi = (req_r, req_e) if (flags & MI_STEER_FLAG_REPLY_SPAN) else (spec["t_start"], spec["t_end"])
    mode = spec["gate_mode"]
    alpha = spec["alpha"]
    threshold = spec["threshold"]
    shift = spec["shift"]
    max_abs_w = spec["max_abs_w"]

    w = [0] * T
    if mode == MI_STEER_GATE_CONST:
        for t in range(T):
            if t_lo <= t < t_hi:
                w[t] = alpha
        return w

    assert C_row is not None and len(C_row) == T
    if mode == MI_STEER_GATE_COND_GT:
        for t in range(T):
            if t_lo <= t < t_hi and C_row[t] > threshold:
                w[t] = alpha
    elif mode == MI_STEER_GATE_COND_LT:
        for t in range(T):
            if t_lo <= t < t_hi and C_row[t] < threshold:
                w[t] = alpha
    elif mode == MI_STEER_GATE_COND_SPAN_MAX:
        trig = False
        for t in range(T):
            if C_row[t] > threshold:
                trig = True
            if t_lo <= t < t_hi and trig:
                w[t] = alpha
    elif mode == MI_STEER_GATE_PROPORTIONAL:
        for t in range(T):
            if t_lo <= t < t_hi:
                raw = alpha * C_row[t]
                q = steer_round_half_away_from_zero(raw, shift)
                if q > max_abs_w:
                    q = max_abs_w
                elif q < -max_abs_w:
                    q = -max_abs_w
                w[t] = q
    else:
        raise ValueError(f"Unknown gate_mode {mode}")
    return w


def steer_eval_delta_E(spec: dict, w: List[int], zt_msb: List[E], ew: List[E]) -> E:
    """Exact GoldilocksE rank-1 residual delta evaluation W_time(zt) * U_feat(ew)."""
    eq_t = eq_table_msb(zt_msb)
    assert len(eq_t) == len(w)
    assert len(ew) == spec["dim"]

    w_time = ZERO
    for t, wt in enumerate(w):
        if wt != 0:
            w_time = w_time + eq_t[t] * E.from_int(wt)

    u_feat = ZERO
    if spec["repr_kind"] == MI_STEER_REPR_DENSE:
        for j, uj in enumerate(spec["u_dense"]):
            if uj != 0:
                u_feat = u_feat + ew[j] * E.from_int(uj)
    else:
        for idx, val in zip(spec["indices"], spec["values"]):
            if val != 0:
                u_feat = u_feat + ew[idx] * E.from_int(val)

    return w_time * u_feat


def steer_eval_matrix_E(mat: List[List[int]], zt_msb: List[E], ew: List[E]) -> E:
    """Direct multilinear evaluation sum_{t,j} eq(zt_msb, t) * ew[j] * mat[t][j] in E."""
    eq_t = eq_table_msb(zt_msb)
    T = len(eq_t)
    d = len(ew)
    assert len(mat) == T
    acc = ZERO
    for t in range(T):
        row_acc = ZERO
        row = mat[t]
        assert len(row) == d
        for j in range(d):
            v = row[j]
            if v != 0:
                row_acc = row_acc + ew[j] * E.from_int(v)
        acc = acc + eq_t[t] * row_acc
    return acc


def compute_steer_binding_bytes(steer_slots_policy: int, steer_slots: List[dict]) -> bytes:
    """Canonical MI_STEER binding bytes appended after FPLINTAP when steer_slots_policy > 0."""
    if steer_slots_policy == 0:
        return b""
    assert len(steer_slots) == steer_slots_policy
    parts = [b"FPMISTEER", struct.pack("<I", steer_slots_policy)]
    for s in steer_slots:
        if not s.get("active", False):
            parts.append(b"\x00" * 48)
            continue
        sd = bytes.fromhex(s["steer_digest_hex"]) if "steer_digest_hex" in s else s["steer_digest"]
        assert len(sd) == 32
        part = struct.pack("<4I", 1, s["layer"], s["write_site_id"], s["gate_mode"]) + sd
        assert len(part) == 48
        parts.append(part)
    out = b"".join(parts)
    assert len(out) == 13 + 48 * steer_slots_policy
    return out


def verify_steer_vector(vec: dict) -> Tuple[bool, str]:
    """Cross-check one dumped MI_STEER vector from mi_soundness_test against independent Python twin."""
    name = vec["name"]
    expect_pass = vec["expect_pass"]
    fpls_raw = bytes.fromhex(vec["fpls_hex"])
    ok_p, spec, err_p = parse_fpls_bytes(
        fpls_raw,
        num_layers=vec.get("num_layers", 32),
        expected_dim=vec["dim"],
        expected_T=1 << vec["lt"],
    )
    if not ok_p or spec is None:
        return False, f"{name}: failed to parse dumped FPLS: {err_p}"

    if "cpp_steer_digest_hex" in vec:
        if spec["steer_digest"].hex() != vec["cpp_steer_digest_hex"]:
            return (
                False,
                f"{name}: steer_digest mismatch python={spec['steer_digest'].hex()} != cpp={vec['cpp_steer_digest_hex']}",
            )

    T = 1 << vec["lt"]
    req_r = vec["r"]
    req_e = vec["e"]
    C_row = vec.get("C_row")
    w = steer_eval_gates(spec, T, req_r, req_e, C_row)
    if "cpp_w" in vec and w != vec["cpp_w"]:
        return False, f"{name}: gate vector w mismatch python={w} != cpp={vec['cpp_w']}"

    zt_msb = [E.from_list(x) for x in vec["zt_msb"]]
    ew = [E.from_list(x) for x in vec["ew"]]
    delta_eval = steer_eval_delta_E(spec, w, zt_msb, ew)
    if "cpp_delta_eval" in vec:
        cpp_de = E.from_list(vec["cpp_delta_eval"])
        if delta_eval != cpp_de:
            return False, f"{name}: delta_eval mismatch python={delta_eval} != cpp={cpp_de}"

    sxs_old = steer_eval_matrix_E(vec["old_mat"], zt_msb, ew)
    sxs_q = steer_eval_matrix_E(vec["q_mat"], zt_msb, ew)
    sxs_steered = steer_eval_matrix_E(vec["steered_mat"], zt_msb, ew)
    eq_ok = (sxs_steered - sxs_old - delta_eval) == sxs_q

    if "cpp_ok" in vec and eq_ok != vec["cpp_ok"]:
        return False, f"{name}: Python eq_ok={eq_ok} != C++ cpp_ok={vec['cpp_ok']}"
    if eq_ok != expect_pass:
        return False, f"{name}: eq_ok={eq_ok} != expect_pass={expect_pass}"

    return True, f"expect={'ACCEPT' if expect_pass else 'REJECT'} eq={int(eq_ok)} mode={spec['gate_mode']}"


def self_test_steer() -> Tuple[int, int]:
    """Run independent pure-Python MI_STEER soundness & adversarial parser self-tests (>= 25 cases)."""
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] steer_py/{name:<44s} {detail}")
        else:
            failed += 1
            print(f"[FAIL] steer_py/{name:<44s} {detail}")

    d = 16
    lt = 3
    T = 1 << lt  # 8
    r, e = 2, 6

    u_dense = [((j * 197 + 13) % 2001) - 1000 for j in range(d)]
    u_dense[0] = 1024
    u_dense[-1] = -1024

    # 1. Honest DENSE FPLS parse & digest
    raw_dense = build_fpls_bytes(
        layer=15,
        write_site_id=MI_STEER_SITE_POST_ATTN,
        dim=d,
        repr_kind=MI_STEER_REPR_DENSE,
        gate_mode=MI_STEER_GATE_COND_GT,
        flags=MI_STEER_FLAG_REPLY_SPAN,
        src_tap_slot=0,
        src_row_idx=0,
        alpha=50,
        max_abs_w=1024,
        max_abs_u=1024,
        threshold=100,
        u_dense=u_dense,
    )
    ok_d, spec_d, err_d = parse_fpls_bytes(raw_dense, num_layers=32, expected_dim=d, expected_T=T)
    check("fpls_dense_honest_parse", ok_d and spec_d is not None and len(spec_d["steer_digest"]) == 32, err_d)
    assert spec_d is not None

    # 2. Honest SPARSE_INDICES FPLS parse & digest
    sp_idx = [1, 4, 9, 15]
    sp_val = [300, -500, 1024, -1024]
    raw_sp = build_fpls_bytes(
        layer=15,
        write_site_id=MI_STEER_SITE_POST_FFN,
        dim=d,
        repr_kind=MI_STEER_REPR_SPARSE_INDICES,
        gate_mode=MI_STEER_GATE_CONST,
        flags=MI_STEER_FLAG_REPLY_SPAN,
        alpha=-25,
        max_abs_w=1024,
        max_abs_u=1024,
        indices=sp_idx,
        values=sp_val,
    )
    ok_s, spec_s, err_s = parse_fpls_bytes(raw_sp, num_layers=32, expected_dim=d, expected_T=T)
    check("fpls_sparse_honest_parse", ok_s and spec_s is not None and spec_s["steer_digest"] != spec_d["steer_digest"], err_s)
    assert spec_s is not None

    # 3. Bad magic & unsupported versions rejected
    bad_magic = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, u_dense=u_dense, magic=b"FPLX")
    bad_v0 = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, u_dense=u_dense, version=0)
    bad_v2 = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, u_dense=u_dense, version=2)
    check(
        "fpls_bad_magic_and_version_rejected",
        (not parse_fpls_bytes(bad_magic)[0]) and (not parse_fpls_bytes(bad_v0)[0]) and (not parse_fpls_bytes(bad_v2)[0]),
    )

    # 4. Unknown write_site_id / repr_kind / gate_mode rejected
    bad_site = build_fpls_bytes(layer=15, write_site_id=2, dim=d, repr_kind=0, gate_mode=0, u_dense=u_dense)
    bad_repr = bytearray(raw_dense)
    struct.pack_into("<I", bad_repr, 20, 2)
    bad_gate = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=5, u_dense=u_dense)
    check(
        "fpls_unknown_site_repr_gate_rejected",
        (not parse_fpls_bytes(bad_site)[0])
        and (not parse_fpls_bytes(bytes(bad_repr))[0])
        and (not parse_fpls_bytes(bad_gate)[0]),
    )

    # 5. Reserved flags & span rules rejected
    bad_flg = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, flags=2, u_dense=u_dense)
    bad_rs_ts = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, flags=1, t_start=1, u_dense=u_dense)
    bad_rs_te = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, flags=1, t_end=4, u_dense=u_dense)
    bad_span_inv = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, flags=0, t_start=5, t_end=3, u_dense=u_dense)
    bad_span_oob = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, flags=0, t_start=0, t_end=T + 1, u_dense=u_dense)
    check(
        "fpls_flags_and_span_rules_rejected",
        all(not parse_fpls_bytes(b, expected_T=T)[0] for b in (bad_flg, bad_rs_ts, bad_rs_te, bad_span_inv, bad_span_oob)),
    )

    # 6. CONST with nonzero src_tap_slot / src_row_idx / threshold / shift rejected
    c_slot = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, src_tap_slot=1, u_dense=u_dense)
    c_row = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, src_row_idx=1, u_dense=u_dense)
    c_thr = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, threshold=1, u_dense=u_dense)
    c_sh = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, shift=1, u_dense=u_dense)
    check(
        "fpls_const_nonzero_fields_rejected",
        all(not parse_fpls_bytes(b)[0] for b in (c_slot, c_row, c_thr, c_sh)),
    )

    # 7. Caps: |alpha| > max_abs_w, INT32_MIN alpha, max_abs_w * max_abs_u > 2^28, shift=49, dim=32769
    a_big = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, alpha=1025, max_abs_w=1024, max_abs_u=1024, u_dense=u_dense)
    a_i32min = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, alpha=-(1 << 31), max_abs_w=1024, max_abs_u=1024, u_dense=u_dense)
    prod_ov = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, alpha=1, max_abs_w=65536, max_abs_u=4097, u_dense=u_dense)
    sh_ov = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=4, alpha=1, shift=49, max_abs_w=1024, max_abs_u=1024, u_dense=u_dense)
    cap_ok_edge = steer_check_caps(32768, 0, 32768, 4, -65536, 48, 65536, 4096)[0]  # 65536 * 4096 == 2^28 exact!
    cap_rej_dim = not steer_check_caps(32769, 0, 32769, 0, 1, 0, 1, 1)[0]
    cap_rej_w = not steer_check_caps(16, 0, 16, 0, 1, 0, 65537, 1)[0]
    cap_rej_u = not steer_check_caps(16, 0, 16, 0, 1, 0, 1, 32768)[0]
    check(
        "fpls_caps_and_alpha_bounds",
        (not parse_fpls_bytes(a_big)[0])
        and (not parse_fpls_bytes(a_i32min)[0])
        and (not parse_fpls_bytes(prod_ov)[0])
        and (not parse_fpls_bytes(sh_ov)[0])
        and cap_ok_edge
        and cap_rej_dim
        and cap_rej_w
        and cap_rej_u,
    )

    # 8. Payload i16 min (-32768) and |u| > max_abs_u rejected
    u_i16min = list(u_dense)
    u_i16min[0] = -32768
    raw_i16min = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, max_abs_w=1024, max_abs_u=32767, u_dense=u_i16min)
    u_oob = list(u_dense)
    u_oob[3] = 1025
    raw_u_oob = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=0, gate_mode=0, max_abs_w=1024, max_abs_u=1024, u_dense=u_oob)
    raw_sp_val_oob = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=1, gate_mode=0, max_abs_w=1024, max_abs_u=1024, indices=sp_idx, values=[1025, 0, 0, 0])
    check(
        "fpls_payload_i16min_and_max_u_rejected",
        (not parse_fpls_bytes(raw_i16min)[0])
        and (not parse_fpls_bytes(raw_u_oob)[0])
        and (not parse_fpls_bytes(raw_sp_val_oob)[0]),
    )

    # 9. Sparse indices adversarial: duplicate, unsorted, OOB, nnz=0, nnz=1025
    sp_dup = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=1, gate_mode=0, indices=[1, 4, 4, 9], values=sp_val)
    sp_uns = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=1, gate_mode=0, indices=[1, 9, 4, 15], values=sp_val)
    sp_oob = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=1, gate_mode=0, indices=[1, 4, 9, d], values=sp_val)
    sp_n0 = build_fpls_bytes(layer=15, write_site_id=0, dim=d, repr_kind=1, gate_mode=0, indices=[], values=[])
    cap_n1025 = not steer_check_caps(2048, 1, 1025, 0, 1, 0, 1, 1)[0]
    check(
        "fpls_sparse_indices_adversarial_rejected",
        all(not parse_fpls_bytes(b)[0] for b in (sp_dup, sp_uns, sp_oob, sp_n0)) and cap_n1025,
    )

    # 10. Truncated & extra trailing bytes rejected
    check(
        "fpls_truncated_and_trailing_rejected",
        (not parse_fpls_bytes(raw_dense[:75])[0])
        and (not parse_fpls_bytes(raw_dense[:-1])[0])
        and (not parse_fpls_bytes(raw_dense + b"\x00")[0])
        and (not parse_fpls_bytes(raw_sp[:-1])[0])
        and (not parse_fpls_bytes(raw_sp + b"\x00")[0]),
    )

    # 11. Exhaustive causality matrix: (tap_L vs steer_L) x (tap_site 0..2) x (write_site 0..1) = 18 pairs
    causal_ok = True
    steer_L = 10
    for rel, tap_L in (("lt", 9), ("eq", 10), ("gt", 11)):
        for tap_site in (0, 1, 2):
            for write_site in (0, 1):
                expected = (
                    (rel == "lt")
                    or (rel == "eq" and tap_site in (0, 2))
                    or (rel == "eq" and tap_site == 1 and write_site == 1)
                )
                got = steer_is_causal_pair(tap_L, tap_site, steer_L, write_site)
                if got != expected:
                    causal_ok = False
    # Also verify out-of-range tap slot / row / inactive slot rejected
    tap_slots_mock = [
        {"active": True, "layer": 10, "site_id": 1, "rows": 4},
        {"active": False, "layer": 0, "site_id": 0, "rows": 0},
    ]
    spec_noncausal = dict(spec_d, layer=10, write_site_id=0, src_tap_slot=0, src_row_idx=0)  # site 1 -> O (0) non-causal
    spec_causal = dict(spec_d, layer=10, write_site_id=1, src_tap_slot=0, src_row_idx=3)     # site 1 -> D (1) causal
    spec_bad_row = dict(spec_d, layer=10, write_site_id=1, src_tap_slot=0, src_row_idx=4)
    spec_inact = dict(spec_d, layer=10, write_site_id=1, src_tap_slot=1, src_row_idx=0)
    spec_oob_slot = dict(spec_d, layer=10, write_site_id=1, src_tap_slot=2, src_row_idx=0)
    check(
        "causality_matrix_18_pairs_and_refs",
        causal_ok
        and (not steer_check_causal(spec_noncausal, tap_slots_mock)[0])
        and steer_check_causal(spec_causal, tap_slots_mock)[0]
        and (not steer_check_causal(spec_bad_row, tap_slots_mock)[0])
        and (not steer_check_causal(spec_inact, tap_slots_mock)[0])
        and (not steer_check_causal(spec_oob_slot, tap_slots_mock)[0]),
    )

    # 12. Gate CONST (REPLY_SPAN and explicit span)
    spec_c_reply = dict(spec_s, gate_mode=MI_STEER_GATE_CONST, flags=MI_STEER_FLAG_REPLY_SPAN, alpha=7)
    w_cr = steer_eval_gates(spec_c_reply, T, r, e)
    spec_c_exp = dict(spec_s, gate_mode=MI_STEER_GATE_CONST, flags=0, t_start=1, t_end=4, alpha=-9)
    w_ce = steer_eval_gates(spec_c_exp, T, r, e)
    check("gate_const_reply_and_explicit", w_cr == [0, 0, 7, 7, 7, 7, 0, 0] and w_ce == [0, -9, -9, -9, 0, 0, 0, 0])

    # 13. Gate COND_GT strict boundary (C == threshold does NOT fire)
    C_gt = [500, 500, 99, 100, 101, -100, 500, 500]
    w_gt = steer_eval_gates(spec_d, T, r, e, C_gt)  # alpha=50, threshold=100, reply=[2,6)
    check("gate_cond_gt_strict_boundary", w_gt == [0, 0, 0, 0, 50, 0, 0, 0])

    # 14. Gate COND_LT strict boundary (C == threshold does NOT fire)
    spec_lt = dict(spec_d, gate_mode=MI_STEER_GATE_COND_LT, alpha=-40, threshold=100)
    w_lt = steer_eval_gates(spec_lt, T, r, e, C_gt)
    check("gate_cond_lt_strict_boundary", w_lt == [0, 0, -40, 0, 0, -40, 0, 0])

    # 15. INT64_MIN and INT64_MAX thresholds for COND_GT and COND_LT
    I64_MIN = -(1 << 63)
    I64_MAX = (1 << 63) - 1
    C_ext = [0, 0, I64_MIN, I64_MIN + 1, I64_MAX - 1, I64_MAX, 0, 0]
    w_gt_max = steer_eval_gates(dict(spec_d, gate_mode=MI_STEER_GATE_COND_GT, alpha=11, threshold=I64_MAX), T, r, e, C_ext)
    w_gt_min = steer_eval_gates(dict(spec_d, gate_mode=MI_STEER_GATE_COND_GT, alpha=11, threshold=I64_MIN), T, r, e, C_ext)
    w_lt_min = steer_eval_gates(dict(spec_d, gate_mode=MI_STEER_GATE_COND_LT, alpha=11, threshold=I64_MIN), T, r, e, C_ext)
    w_lt_max = steer_eval_gates(dict(spec_d, gate_mode=MI_STEER_GATE_COND_LT, alpha=11, threshold=I64_MAX), T, r, e, C_ext)
    check(
        "gate_int64_min_max_thresholds",
        (w_gt_max == [0, 0, 0, 0, 0, 0, 0, 0])
        and (w_gt_min == [0, 0, 0, 11, 11, 11, 0, 0])
        and (w_lt_min == [0, 0, 0, 0, 0, 0, 0, 0])
        and (w_lt_max == [0, 0, 11, 11, 11, 0, 0, 0]),
    )

    # 16. COND_SPAN_MAX causal prefix (trigger at t=4 does NOT leak backwards to t=2,3; prompt trigger at t=1 fires all reply)
    spec_sm = dict(spec_d, gate_mode=MI_STEER_GATE_COND_SPAN_MAX, alpha=33, threshold=100)
    C_sm1 = [0, 0, 50, 100, 101, -999, 0, 0]
    w_sm1 = steer_eval_gates(spec_sm, T, r, e, C_sm1)
    # Mutate future token t=5 to huge value -> w[0..4] unchanged
    C_sm1_mut = list(C_sm1)
    C_sm1_mut[5] = 10**9
    w_sm1_mut = steer_eval_gates(spec_sm, T, r, e, C_sm1_mut)
    # Trigger during prompt at t=1 -> fires entire reply [2,6)
    C_sm2 = [0, 101, 0, 0, 0, 0, 0, 0]
    w_sm2 = steer_eval_gates(spec_sm, T, r, e, C_sm2)
    check(
        "gate_cond_span_max_causal_prefix",
        (w_sm1 == [0, 0, 0, 0, 33, 33, 0, 0])
        and (w_sm1[:5] == w_sm1_mut[:5])
        and (w_sm2 == [0, 0, 33, 33, 33, 33, 0, 0]),
    )

    # 17. PROPORTIONAL symmetric half-away-from-zero (positive & negative ties)
    tie_cases = [
        # (raw, shift, expected)
        (0, 0, 0),
        (7, 0, 7),
        (-7, 0, -7),
        (1, 1, 1),    # +0.5 -> +1
        (-1, 1, -1),  # -0.5 -> -1
        (2, 1, 1),    # +1.0 -> +1
        (-2, 1, -1),  # -1.0 -> -1
        (3, 1, 2),    # +1.5 -> +2
        (-3, 1, -2),  # -1.5 -> -2
        (3, 3, 0),    # +3/8 -> 0
        (-3, 3, 0),   # -3/8 -> 0
        (4, 3, 1),    # +4/8 -> +1
        (-4, 3, -1),  # -4/8 -> -1
        (12, 3, 2),   # +1.5 -> +2
        (-12, 3, -2), # -1.5 -> -2
        (1 << 47, 48, 1),
        (-(1 << 47), 48, -1),
        ((1 << 47) - 1, 48, 0),
        (-((1 << 47) - 1), 48, 0),
    ]
    ties_ok = all(steer_round_half_away_from_zero(raw, sh) == exp for raw, sh, exp in tie_cases)
    spec_prop = dict(spec_d, gate_mode=MI_STEER_GATE_PROPORTIONAL, flags=0, t_start=0, t_end=T, alpha=1, shift=1, max_abs_w=10, threshold=0)
    C_prop = [-3, -2, -1, 0, 1, 2, 3, 50]
    w_prop = steer_eval_gates(spec_prop, T, r, e, C_prop)
    check("gate_proportional_half_ties_and_clamp", ties_ok and (w_prop == [-2, -1, -1, 0, 1, 1, 2, 10]))

    # 18. PROPORTIONAL huge 128-bit intermediate & negative clamp
    spec_prop_big = dict(spec_d, gate_mode=MI_STEER_GATE_PROPORTIONAL, flags=0, t_start=0, t_end=T, alpha=-65536, shift=10, max_abs_w=65536, threshold=0)
    C_big = [1 << 48, -(1 << 48), 0, 16, -16, 1, -1, 5]
    w_big = steer_eval_gates(spec_prop_big, T, r, e, C_big)
    check("gate_proportional_i128_and_neg_clamp", w_big == [-65536, 65536, 0, -1024, 1024, -64, 64, -320])

    # 19. Benign zero-intervention (CAST guarantee)
    zt_msb = [E(17, 29, 43), E(101, 211, 307), E(997, 1009, 1013)]
    ew = [E((j * 37 + 5) % P, (j * 71 + 11) % P, (j * 113 + 19) % P) for j in range(d)]
    C_benign = [50, 99, 100, -1000, 0, 100, 50, 99]
    w_ben_gt = steer_eval_gates(spec_d, T, r, e, C_benign)
    w_ben_sm = steer_eval_gates(spec_sm, T, r, e, C_benign)
    de_ben = steer_eval_delta_E(spec_d, w_ben_gt, zt_msb, ew)
    check(
        "benign_zero_intervention_cast_guarantee",
        all(x == 0 for x in w_ben_gt) and all(x == 0 for x in w_ben_sm) and de_ben.is_zero(),
    )

    # 20. Sparse vs Dense algebraic equivalence in GoldilocksE
    u_sp_expanded = [0] * d
    for idx, val in zip(sp_idx, sp_val):
        u_sp_expanded[idx] = val
    spec_sp_as_dense = dict(spec_s, repr_kind=MI_STEER_REPR_DENSE, nnz=d, u_dense=u_sp_expanded, indices=[], values=[])
    w_sp = steer_eval_gates(spec_s, T, r, e)
    de_sp = steer_eval_delta_E(spec_s, w_sp, zt_msb, ew)
    de_sp_dense = steer_eval_delta_E(spec_sp_as_dense, w_sp, zt_msb, ew)
    check("sparse_vs_dense_algebraic_equiv_E", (de_sp == de_sp_dense) and (not de_sp.is_zero()))

    # 21. Honest steered residual identity Sxs_steered - Sxs_old - Delta_eval == Sxs_q (single & stacked 2 steers)
    old_mat = [[((t * 131 + j * 97) % 2001) - 1000 for j in range(d)] for t in range(T)]
    q_mat = [[((t * 53 + j * 179) % 1001) - 500 for j in range(d)] for t in range(T)]
    steered_mat = [
        [old_mat[t][j] + q_mat[t][j] + w_gt[t] * u_dense[j] for j in range(d)]
        for t in range(T)
    ]
    sxs_old = steer_eval_matrix_E(old_mat, zt_msb, ew)
    sxs_q = steer_eval_matrix_E(q_mat, zt_msb, ew)
    sxs_steered = steer_eval_matrix_E(steered_mat, zt_msb, ew)
    de_gt = steer_eval_delta_E(spec_d, w_gt, zt_msb, ew)
    ok_single = (sxs_steered - sxs_old - de_gt) == sxs_q

    steered_mat2 = [
        [steered_mat[t][j] + w_sp[t] * u_sp_expanded[j] for j in range(d)]
        for t in range(T)
    ]
    sxs_steered2 = steer_eval_matrix_E(steered_mat2, zt_msb, ew)
    ok_stacked = (sxs_steered2 - sxs_old - de_gt - de_sp) == sxs_q
    check("honest_steered_residual_identity_E", ok_single and ok_stacked)

    # 22. Cheating prover skips steer (Delta_prov = 0) when triggered -> REJECTED
    skipped_mat = [[old_mat[t][j] + q_mat[t][j] for j in range(d)] for t in range(T)]
    sxs_skip = steer_eval_matrix_E(skipped_mat, zt_msb, ew)
    check("cheating_skip_steer_rejected_E", (sxs_skip - sxs_old - de_gt) != sxs_q)

    # 23. Cheating prover falsely steers on benign prompt (w_true = 0, Delta_prov != 0) -> REJECTED
    false_trig_mat = [[old_mat[t][j] + q_mat[t][j] + (50 * u_dense[j] if t == 4 else 0) for j in range(d)] for t in range(T)]
    sxs_ft = steer_eval_matrix_E(false_trig_mat, zt_msb, ew)
    check("cheating_false_trigger_benign_rejected_E", (sxs_ft - sxs_old - de_ben) != sxs_q)

    # 24. Cheating prover perturbs 1 single entry Delta[t*, j*] += 1 -> REJECTED
    perturb_mat = [list(row) for row in steered_mat]
    perturb_mat[4][7] += 1
    sxs_pert = steer_eval_matrix_E(perturb_mat, zt_msb, ew)
    check("cheating_single_entry_perturb_rejected_E", (sxs_pert - sxs_old - de_gt) != sxs_q)

    # 25. Binding bytes layout & domain separation
    b_steer_0 = compute_steer_binding_bytes(0, [])
    b_steer_2 = compute_steer_binding_bytes(
        2,
        [
            {
                "active": True,
                "layer": spec_d["layer"],
                "write_site_id": spec_d["write_site_id"],
                "gate_mode": spec_d["gate_mode"],
                "steer_digest": spec_d["steer_digest"],
            },
            {"active": False},
        ],
    )
    check(
        "steer_binding_bytes_and_domain_sep",
        (b_steer_0 == b"")
        and (len(b_steer_2) == 13 + 2 * 48)
        and (b_steer_2[:9] == b"FPMISTEER")
        and (b_steer_2[-48:] == b"\x00" * 48),
    )

    # 26. 256-slot cap & 5-limb / Goldilocks no-wrap check
    five_limb_bound = 547599908735
    total_delta_256 = MI_STEER_MAX_SLOTS * MI_STEER_MAX_DELTA
    b_steer_256 = compute_steer_binding_bytes(MI_STEER_MAX_SLOTS, [{"active": False}] * MI_STEER_MAX_SLOTS)
    check(
        "steer_256_slot_cap_and_nowrap",
        (MI_STEER_MAX_SLOTS == 256)
        and (total_delta_256 == (1 << 36))
        and (total_delta_256 < five_limb_bound)
        and (2 * total_delta_256 < P)
        and (len(b_steer_256) == 13 + 256 * 48),
    )

    return passed, failed


def main() -> int:
    self_test_field()
    if len(sys.argv) == 2 and sys.argv[1] == "--jspace-selftest":
        jp, jf = self_test_jspace()
        print(f"mi_twin_ref.py --jspace-selftest: {jp}/{jp + jf} passed ({jf} failed)")
        return 1 if jf else 0
    if len(sys.argv) == 2 and sys.argv[1] == "--tap-selftest":
        tp, tf = self_test_tap()
        print(f"mi_twin_ref.py --tap-selftest: {tp}/{tp + tf} passed ({tf} failed)")
        return 1 if tf else 0
    if len(sys.argv) == 2 and sys.argv[1] == "--steer-selftest":
        sp, sf = self_test_steer()
        print(f"mi_twin_ref.py --steer-selftest: {sp}/{sp + sf} passed ({sf} failed)")
        return 1 if sf else 0

    if len(sys.argv) != 2:
        print(
            f"Usage: {sys.argv[0]} [--jspace-selftest | --tap-selftest | --steer-selftest | <mi_vectors.json>]",
            file=sys.stderr,
        )
        return 2

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["p"] == P, f"Prime mismatch: {data['p']} != {P}"
    assert data["nr"] == NR, f"NR mismatch: {data['nr']} != {NR}"

    jp, jf = self_test_jspace()
    tp, tf = self_test_tap()
    sp, sf = self_test_steer()
    passed, failed = jp + tp + sp, jf + tf + sf
    for vec in data.get("vectors", []):
        ok, msg = verify_vector(vec)
        if ok:
            passed += 1
            print(f"[PASS] {vec['name']:<46s} ({msg})")
        else:
            failed += 1
            print(f"[FAIL] {msg}")

    for jvec in data.get("jspace_vectors", []):
        ok, msg = verify_jspace_vector(jvec)
        if ok:
            passed += 1
            print(f"[PASS] {jvec['name']:<46s} ({msg})")
        else:
            failed += 1
            print(f"[FAIL] {msg}")

    for tvec in data.get("tap_vectors", []):
        ok, msg = verify_tap_vector(tvec)
        if ok:
            passed += 1
            print(f"[PASS] {tvec['name']:<46s} ({msg})")
        else:
            failed += 1
            print(f"[FAIL] {msg}")

    for svec in data.get("steer_vectors", []):
        ok, msg = verify_steer_vector(svec)
        if ok:
            passed += 1
            print(f"[PASS] {svec['name']:<46s} ({msg})")
        else:
            failed += 1
            print(f"[FAIL] {msg}")

    print(f"mi_twin_ref.py: {passed}/{passed + failed} checks verified independently ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
