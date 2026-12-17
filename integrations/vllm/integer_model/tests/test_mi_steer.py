# Copyright 2026 Legilimen / FlashProve MI_STEER Extension
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `MI_STEER` (`SLST`) parser, causality, exact gates, and `IntegerModel` hooks."""

from __future__ import annotations

import json
import os
import struct
import unittest
from pathlib import Path

import numpy as np
import torch

from integer_model import (
    IntegerModel,
    MiSteerConfig,
    MiSteerError,
    MiSteerTrace,
    Parameters,
    SyntheticWeights,
    build_steer_spec_bytes,
    mi_steer_check_causal,
    mi_steer_eval_gates,
    mi_steer_is_causal,
    parse_steer_spec,
    parse_tap_basis,
)
from integer_model._mi_steer import (
    BLK_DOMAIN_STATEMENT,
    MI_SITE_ATTN_OUT,
    MI_SITE_MLP_GATE_SILU,
    MI_SITE_MLP_UP,
    MI_SITE_RESID_ATTN_IN,
    MI_SITE_RESID_MLP_IN,
    MI_STEER_FLAG_REPLY_SPAN,
    MI_STEER_GATE_COND_GT,
    MI_STEER_GATE_COND_LT,
    MI_STEER_GATE_COND_SPAN_MAX,
    MI_STEER_GATE_CONST,
    MI_STEER_GATE_PROPORTIONAL,
    MI_STEER_HASH_SPEC,
    MI_STEER_HEADER_BYTES,
    MI_STEER_MAX_SLOTS,
    MI_STEER_REPR_DENSE,
    MI_STEER_REPR_SPARSE,
    MI_STEER_SITE_POST_ATTN,
    MI_STEER_SITE_POST_FFN,
    MI_TAP_MAX_SLOTS,
    MI_TAP_REPR_DENSE,
    blk_blake2b,
)
from integer_model.arithmetic import get_exact_product_backend, set_exact_product_backend


def _build_sltp_dense(layer: int, site_id: int, v_tilde: np.ndarray, max_abs_v: int = 100) -> bytes:
    R, dim = v_tilde.shape
    max_abs_wire = 2047 if site_id <= 2 else 4095
    hdr = b"SLTP" + struct.pack(
        "<8I", 1, layer, site_id, MI_TAP_REPR_DENSE, dim, R, max_abs_v, max_abs_wire
    )
    rk = bytes([0] * R)
    sc = struct.pack(f"<{R}f", *([1.0] * R))
    return hdr + rk + sc + np.ascontiguousarray(v_tilde, dtype="<i4").tobytes()


def test_slst_dense_and_sparse_roundtrip() -> None:
    u = np.array([10, -20, 0, 30, -1, 2, 3, -4], dtype=np.int16)
    raw = build_steer_spec_bytes(
        layer=2,
        write_site_id=MI_STEER_SITE_POST_ATTN,
        dim=8,
        repr_kind=MI_STEER_REPR_DENSE,
        gate_mode=MI_STEER_GATE_CONST,
        flags=MI_STEER_FLAG_REPLY_SPAN,
        alpha=-5,
        max_abs_w=16,
        max_abs_u=30,
        u_dense=u,
    )
    assert len(raw) == MI_STEER_HEADER_BYTES + 2 * 8
    sp = parse_steer_spec(raw, num_layers=4, model_d=8, T=32)
    assert sp.layer == 2
    assert sp.write_site_id == 0
    assert sp.dim == 8
    assert sp.nnz == 8
    assert sp.alpha == -5
    assert sp.reply_span is True
    assert np.array_equal(sp.u_dense, u)
    assert sp.steer_digest == blk_blake2b(BLK_DOMAIN_STATEMENT, MI_STEER_HASH_SPEC, raw)

    raw_sp = build_steer_spec_bytes(
        layer=1,
        write_site_id=MI_STEER_SITE_POST_FFN,
        dim=8,
        repr_kind=MI_STEER_REPR_SPARSE,
        gate_mode=MI_STEER_GATE_COND_GT,
        t_start=2,
        t_end=6,
        src_tap_slot=0,
        src_row_idx=0,
        alpha=7,
        max_abs_w=10,
        max_abs_u=100,
        threshold=-1234567890123,
        indices=[1, 4, 7],
        values=[-50, 100, 12],
    )
    assert len(raw_sp) == MI_STEER_HEADER_BYTES + 4 * 3 + 2 * 3
    sp2 = parse_steer_spec(raw_sp, num_layers=4, model_d=8, T=32)
    assert sp2.nnz == 3
    assert sp2.threshold == -1234567890123
    assert list(sp2.indices) == [1, 4, 7]
    assert list(sp2.values) == [-50, 100, 12]


def test_slst_rejects_malformed() -> None:
    def assert_raises_steer(fn) -> None:
        try:
            fn()
        except MiSteerError:
            return
        raise AssertionError("Expected MiSteerError")

    # Bad magic
    assert_raises_steer(lambda: parse_steer_spec(b"NOPE" + b"\x00" * 80))

    # Reserved flags
    assert_raises_steer(
        lambda: build_steer_spec_bytes(
            layer=0,
            write_site_id=0,
            dim=4,
            repr_kind=0,
            gate_mode=0,
            flags=2,
            alpha=1,
            max_abs_w=1,
            max_abs_u=1,
            u_dense=[0, 0, 0, 0],
        )
    )

    # Nonzero t_start with REPLY_SPAN
    assert_raises_steer(
        lambda: build_steer_spec_bytes(
            layer=0,
            write_site_id=0,
            dim=4,
            repr_kind=0,
            gate_mode=0,
            flags=1,
            t_start=1,
            alpha=1,
            max_abs_w=1,
            max_abs_u=1,
            u_dense=[0, 0, 0, 0],
        )
    )

    # max_abs_w * max_abs_u > 2^28
    assert_raises_steer(
        lambda: build_steer_spec_bytes(
            layer=0,
            write_site_id=0,
            dim=4,
            repr_kind=0,
            gate_mode=0,
            flags=1,
            alpha=1,
            max_abs_w=65536,
            max_abs_u=32767,
            u_dense=[0, 0, 0, 0],
        )
    )

    # Non-increasing sparse indices
    assert_raises_steer(
        lambda: build_steer_spec_bytes(
            layer=0,
            write_site_id=0,
            dim=8,
            repr_kind=1,
            gate_mode=0,
            flags=1,
            alpha=1,
            max_abs_w=1,
            max_abs_u=10,
            indices=[2, 2],
            values=[1, 1],
        )
    )

    # Sparse nnz > dim (header-level check matching plan_rounds.h)
    assert_raises_steer(
        lambda: build_steer_spec_bytes(
            layer=0,
            write_site_id=0,
            dim=4,
            repr_kind=1,
            gate_mode=0,
            flags=1,
            alpha=1,
            max_abs_w=1,
            max_abs_u=10,
            indices=[0, 1, 2, 3, 4],
            values=[1, 1, 1, 1, 1],
        )
    )


def test_causality_matrix() -> None:
    for tap_l in range(3):
        for steer_l in range(3):
            for tap_site in (
                MI_SITE_RESID_ATTN_IN,
                MI_SITE_RESID_MLP_IN,
                MI_SITE_ATTN_OUT,
                MI_SITE_MLP_GATE_SILU,
                MI_SITE_MLP_UP,
                99,
            ):
                for w_site in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN, 99):
                    valid_sites = tap_site in (0, 1, 2) and w_site in (0, 1)
                    expected = valid_sites and (
                        (tap_l < steer_l)
                        or (tap_l == steer_l and tap_site in (0, 2))
                        or (tap_l == steer_l and tap_site == 1 and w_site == 1)
                    )
                    assert mi_steer_is_causal(tap_l, tap_site, steer_l, w_site) == expected


def test_gate_modes_exact() -> None:
    # PROPORTIONAL symmetric round-half-away-from-zero & clamp
    raw = build_steer_spec_bytes(
        layer=0,
        write_site_id=0,
        dim=4,
        repr_kind=0,
        gate_mode=MI_STEER_GATE_PROPORTIONAL,
        t_start=0,
        t_end=8,
        alpha=-1,
        shift=2,
        max_abs_w=3,
        max_abs_u=10,
        u_dense=[1, 0, 0, 0],
    )
    sp = parse_steer_spec(raw)
    # raw = -1 * c; shift=2 => denom=4, half=2:
    # c= 2 -> raw=-2 -> -((2+2)//4) = -1
    # c=-2 -> raw=+2 ->  (2+2)//4  = +1
    # c= 1 -> raw=-1 -> -((1+2)//4) =  0
    # c=-1 -> raw=+1 ->  (1+2)//4  =  0
    # c= 6 -> raw=-6 -> -((6+2)//4) = -2
    # c=-6 -> raw=+6 ->  (6+2)//4  = +2
    # c=20 -> raw=-20 -> -5 clamped to -3
    # c=-20 -> raw=+20 -> +5 clamped to +3
    c = np.array([2, -2, 1, -1, 6, -6, 20, -20], dtype=np.int64)
    w, _ = mi_steer_eval_gates(sp, c, len(c))
    assert list(w) == [-1, 1, 0, 0, -2, 2, -3, 3]

    # COND_SPAN_MAX causal prefix (and chunked equivalence)
    raw_sm = build_steer_spec_bytes(
        layer=0,
        write_site_id=0,
        dim=4,
        repr_kind=0,
        gate_mode=MI_STEER_GATE_COND_SPAN_MAX,
        flags=MI_STEER_FLAG_REPLY_SPAN,
        alpha=5,
        max_abs_w=10,
        max_abs_u=10,
        threshold=100,
        u_dense=[1, 0, 0, 0],
    )
    sp_sm = parse_steer_spec(raw_sm)
    c_sm = np.array([50, 100, 101, 10, 0, 0], dtype=np.int64)
    w_full, trig_full = mi_steer_eval_gates(sp_sm, c_sm, 6, req_r=1, req_e=5)
    # t=0: C=50 (not trig) -> 0
    # t=1: C=100 (strict >100 fails!) -> 0
    # t=2: C=101 (trig=True), active -> 5
    # t=3: C=10 (trig persists), active -> 5
    # t=4: C=0 (trig persists), active -> 5
    # t=5: outside [1, 5) -> 0
    assert list(w_full) == [0, 0, 5, 5, 5, 0]
    assert trig_full is True

    # Chunked token-by-token must match full pass identically
    trig = False
    w_chunks = []
    for t in range(6):
        wt, trig = mi_steer_eval_gates(
            sp_sm, c_sm[t : t + 1], 1, req_r=1, req_e=5, start_pos=t, prev_triggered=trig
        )
        w_chunks.append(int(wt[0]))
    assert w_chunks == list(w_full)


def test_real_tap_manifest_digests() -> None:
    probes_dir = Path(os.environ.get("SNARKLENS_PROBES_DIR", str(Path(__file__).resolve().parents[5] / "probes")))
    manifest_path = probes_dir / "taps_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, info in manifest["taps"].items():
        tap_path = Path(info["path"])
        if not tap_path.is_absolute():
            tap_path = probes_dir.parent / tap_path
        spec = parse_tap_basis(tap_path, num_layers=32, model_d=4096, model_dq=4096, model_f=14336)
        assert spec.digest_hex == info["basis_digest"], f"Digest mismatch for {fname}"


def test_integer_model_steer_synthetic_parity() -> None:
    policy = Path(__file__).resolve().parents[4] / "prover" / "examples" / "target_small_f2" / "policy.txt"
    if not policy.exists():
        return
    p = Parameters.read(policy)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = IntegerModel(p, SyntheticWeights(p, device), device)

    # Build a dense tap at (layer=0, site=0 a) and 2 steers:
    # 1) COND_SPAN_MAX at (layer=0, O)
    # 2) SPARSE PROPORTIONAL at (layer=0, D)
    rng = np.random.default_rng(42)
    v_tap = rng.integers(-50, 51, size=(1, p.d), dtype=np.int32)
    tap_spec = parse_tap_basis(_build_sltp_dense(0, MI_SITE_RESID_ATTN_IN, v_tap, max_abs_v=50))

    u_dense = rng.integers(-20, 21, size=(p.d,), dtype=np.int16)
    s1 = parse_steer_spec(
        build_steer_spec_bytes(
            layer=0,
            write_site_id=MI_STEER_SITE_POST_ATTN,
            dim=p.d,
            repr_kind=MI_STEER_REPR_DENSE,
            gate_mode=MI_STEER_GATE_COND_SPAN_MAX,
            flags=MI_STEER_FLAG_REPLY_SPAN,
            src_tap_slot=0,
            src_row_idx=0,
            alpha=3,
            max_abs_w=10,
            max_abs_u=20,
            threshold=-10**12,  # guaranteed to trigger
            u_dense=u_dense,
        )
    )

    sparse_idx = np.arange(0, min(8, p.d), dtype=np.uint32)
    sparse_val = np.array([10, -10, 5, -5, 3, -3, 1, -1][: len(sparse_idx)], dtype=np.int16)
    s2_sparse = parse_steer_spec(
        build_steer_spec_bytes(
            layer=0,
            write_site_id=MI_STEER_SITE_POST_FFN,
            dim=p.d,
            repr_kind=MI_STEER_REPR_SPARSE,
            gate_mode=MI_STEER_GATE_PROPORTIONAL,
            t_start=0,
            t_end=8,
            src_tap_slot=0,
            src_row_idx=0,
            alpha=-1,
            shift=12,
            max_abs_w=16,
            max_abs_u=20,
            indices=sparse_idx,
            values=sparse_val,
        )
    )
    # Dense equivalent of s2_sparse
    u_s2_dense = np.zeros(p.d, dtype=np.int16)
    u_s2_dense[sparse_idx] = sparse_val
    s2_dense = parse_steer_spec(
        build_steer_spec_bytes(
            layer=0,
            write_site_id=MI_STEER_SITE_POST_FFN,
            dim=p.d,
            repr_kind=MI_STEER_REPR_DENSE,
            gate_mode=MI_STEER_GATE_PROPORTIONAL,
            t_start=0,
            t_end=8,
            src_tap_slot=0,
            src_row_idx=0,
            alpha=-1,
            shift=12,
            max_abs_w=16,
            max_abs_u=20,
            u_dense=u_s2_dense,
        )
    )

    tokens = [1, 2, 3, 4, 5, 6]
    cfg_sparse = MiSteerConfig([tap_spec], [s1, s2_sparse])
    cfg_dense = MiSteerConfig([tap_spec], [s1, s2_dense])

    def run_once(cfg: MiSteerConfig | None, chunked: bool = False) -> tuple[torch.Tensor, MiSteerTrace]:
        trace = MiSteerTrace()
        logits_chunks = []

        def rec(name: str, layer: int | None, tensor: torch.Tensor) -> None:
            if name == "lam":
                logits_chunks.append(tensor.detach().cpu())

        seq = model.new_sequence()
        try:
            if not chunked:
                model.extend(seq, tokens, record=rec, steer=cfg, steer_span=(2, 6), steer_trace=trace)
            else:
                model.extend(seq, tokens[:3], record=rec, steer=cfg, steer_span=(2, 6), steer_trace=trace)
                for tok in tokens[3:]:
                    model.extend(seq, [tok], record=rec, steer=cfg, steer_span=(2, 6), steer_trace=trace)
        finally:
            model.free(seq)
        return torch.cat(logits_chunks, dim=0), trace

    lam_sparse, tr_sparse = run_once(cfg_sparse, chunked=False)
    lam_dense, _ = run_once(cfg_dense, chunked=False)
    lam_chunked, tr_chunked = run_once(cfg_sparse, chunked=True)

    # Sparse vs Dense exact equivalence
    assert int((lam_sparse - lam_dense).abs().max()) == 0
    # Full-window vs chunked exact equivalence
    assert int((lam_sparse - lam_chunked).abs().max()) == 0
    assert np.array_equal(tr_sparse.full_steer_gates(0), tr_chunked.full_steer_gates(0))
    assert np.array_equal(tr_sparse.full_steer_gates(1), tr_chunked.full_steer_gates(1))

    # INT8 vs FP64 parity on CUDA
    if device == "cuda":
        old_backend = get_exact_product_backend()
        try:
            set_exact_product_backend("int8")
            lam_int8, _ = run_once(cfg_sparse, chunked=False)
            set_exact_product_backend("fp64")
            lam_fp64, _ = run_once(cfg_sparse, chunked=False)
            assert int((lam_int8 - lam_fp64).abs().max()) == 0
        finally:
            set_exact_product_backend(old_backend)


def test_slot_caps_256() -> None:
    assert MI_TAP_MAX_SLOTS == 256
    assert MI_STEER_MAX_SLOTS == 256

    tap = parse_tap_basis(_build_sltp_dense(0, MI_SITE_RESID_ATTN_IN, np.ones((1, 8), dtype=np.int32)))
    steer = parse_steer_spec(
        build_steer_spec_bytes(
            layer=1,
            write_site_id=MI_STEER_SITE_POST_FFN,
            dim=8,
            repr_kind=MI_STEER_REPR_DENSE,
            gate_mode=MI_STEER_GATE_CONST,
            flags=MI_STEER_FLAG_REPLY_SPAN,
            alpha=1,
            max_abs_w=16,
            max_abs_u=16,
            u_dense=np.ones(8, dtype=np.int16),
        )
    )

    # 256 tap slots and 256 steer slots accepted
    mi_steer_check_causal([tap] * 256, [steer] * 256)

    # 257 tap slots rejected
    try:
        mi_steer_check_causal([tap] * 257, [steer])
    except MiSteerError:
        pass
    else:
        raise AssertionError("Expected MiSteerError for 257 tap slots")

    # 257 steer slots rejected
    try:
        mi_steer_check_causal([tap], [steer] * 257)
    except MiSteerError:
        pass
    else:
        raise AssertionError("Expected MiSteerError for 257 steer slots")
