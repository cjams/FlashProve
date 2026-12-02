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
MI_TAP_MAX_SLOTS = 16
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

    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} [--jspace-selftest | --tap-selftest | <mi_vectors.json>]", file=sys.stderr)
        return 2

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["p"] == P, f"Prime mismatch: {data['p']} != {P}"
    assert data["nr"] == NR, f"NR mismatch: {data['nr']} != {NR}"

    jp, jf = self_test_jspace()
    tp, tf = self_test_tap()
    passed, failed = jp + tp, jf + tf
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

    print(f"mi_twin_ref.py: {passed}/{passed + failed} checks verified independently ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
