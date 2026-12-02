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

import json
import struct
import sys
from typing import Dict, List, Tuple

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


def main() -> int:
    self_test_field()
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <mi_vectors.json>", file=sys.stderr)
        return 2

    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["p"] == P, f"Prime mismatch: {data['p']} != {P}"
    assert data["nr"] == NR, f"NR mismatch: {data['nr']} != {NR}"

    vectors = data["vectors"]
    passed = 0
    failed = 0
    for vec in vectors:
        ok, msg = verify_vector(vec)
        if ok:
            passed += 1
            print(f"[PASS] {vec['name']:<46s} ({msg})")
        else:
            failed += 1
            print(f"[FAIL] {msg}")

    print(f"mi_twin_ref.py: {passed}/{passed + failed} vectors verified independently ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
