# Copyright 2026 Legilimen / FlashProve MI_STEER Extension
# SPDX-License-Identifier: Apache-2.0

"""Exact integer `MI_LINEAR_TAP` (`FPLT`) and `MI_STEER` (`FPLS`) support for `IntegerModel`.

Matches the locked FlashProve C++/CUDA `MI_LINEAR_TAP` and `MI_STEER` protocol specs
byte-for-byte:
  - `FPLT` (`.tapbasis`) binary parser & exact integer coordinate readout (`a`, `m`, `o`, `s`, `u`).
  - `FPLS` (`.steer`) 76-byte binary parser & serializer, BLAKE2b-256 `steer_digest`
    (`domain=168`, `index=0x5354455200000001`).
  - Strict causality validation (`mi_steer_check_causal`).
  - Exact integer deterministic gate evaluation (`mi_steer_eval_gates`) across all 5 gate modes:
    `CONST`, `COND_GT`, `COND_LT`, `COND_SPAN_MAX`, and `PROPORTIONAL` (symmetric
    round-half-away-from-zero with clamping to `[-max_abs_w, max_abs_w]`).
  - Exact int64 residual delta application (`Delta_O` after attention, `Delta_D` after FFN),
    producing bit-identical (`max_abs_diff == 0`) results on both the fast INT8->INT32 CUDA
    kernel and the FP64 reference backend.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .arithmetic import exact_product_fp64

# ---------------------------------------------------------------------------
# Protocol constants (locked byte-for-byte with prover/mi/plan_rounds.h)
# ---------------------------------------------------------------------------

# BLAKE2b statement domain (blk::Domain::STATEMENT = 168)
BLK_DOMAIN_STATEMENT = 168
MI_TAP_BASIS_HASH_IDX = 0x46504C540001
MI_STEER_HASH_SPEC = 0x5354455200000001

# MI_LINEAR_TAP (FPLT) constants
MI_TAP_MAX_SLOTS = 256
MI_TAP_MAX_ROWS = 1024
MI_TAP_MAX_T = 4096
MI_TAP_MAX_DIM = 32768
MI_TAP_MAX_ABS_V = 32767
MI_TAP_MAX_BMAX = 1 << 48

MI_SITE_RESID_ATTN_IN = 0  # a, dim = d
MI_SITE_RESID_MLP_IN = 1   # m, dim = d
MI_SITE_ATTN_OUT = 2       # o, dim = dq
MI_SITE_MLP_GATE_SILU = 3  # s, dim = f
MI_SITE_MLP_UP = 4         # u, dim = f

MI_TAP_REPR_DENSE = 0
MI_TAP_REPR_SPARSE_INDICES = 1

# MI_STEER (FPLS) constants
MI_STEER_HEADER_BYTES = 76
MI_STEER_MAX_SLOTS = 256
MI_STEER_MAX_DIM = 32768
MI_STEER_MAX_SPARSE = 1024
MI_STEER_MAX_ABS_W = 65536
MI_STEER_MAX_ABS_U = 32767
MI_STEER_MAX_DELTA = 268435456  # 2^28
MI_STEER_MAX_SHIFT = 48

MI_STEER_SITE_POST_ATTN = 0  # "O"
MI_STEER_SITE_POST_FFN = 1   # "D"

MI_STEER_REPR_DENSE = 0
MI_STEER_REPR_SPARSE_INDICES = 1

MI_STEER_GATE_CONST = 0
MI_STEER_GATE_COND_GT = 1
MI_STEER_GATE_COND_LT = 2
MI_STEER_GATE_COND_SPAN_MAX = 3
MI_STEER_GATE_PROPORTIONAL = 4

MI_STEER_FLAG_REPLY_SPAN = 1

GATE_MODE_NAMES = {
    MI_STEER_GATE_CONST: "CONST",
    MI_STEER_GATE_COND_GT: "COND_GT",
    MI_STEER_GATE_COND_LT: "COND_LT",
    MI_STEER_GATE_COND_SPAN_MAX: "COND_SPAN_MAX",
    MI_STEER_GATE_PROPORTIONAL: "PROPORTIONAL",
}

WRITE_SITE_NAMES = {
    MI_STEER_SITE_POST_ATTN: "post_attn (O)",
    MI_STEER_SITE_POST_FFN: "post_ffn (D)",
}


class MiSteerError(ValueError):
    """Raised when an FPLT or FPLS binary, causality rule, or bound check fails."""


def blk_blake2b(domain: int, index: int, data: bytes, tree: int = 0) -> bytes:
    """Exact Python equivalent of blk::Hasher(Tag(domain, tree), index) with BLAKE2b-256."""
    label = struct.pack("<QQ", domain + 65536 * tree, index)
    return hashlib.blake2b(label + data, digest_size=32).digest()


# ---------------------------------------------------------------------------
# FPLT (.tapbasis) parser & exact evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TapBasisSpec:
    """Parsed `FPLT` (`.tapbasis`) specification."""

    layer: int
    site_id: int
    repr_kind: int
    site_dim: int
    rows: int
    max_abs_v: int
    max_abs_wire: int
    row_kinds: np.ndarray        # uint8[rows]
    row_scales: np.ndarray       # float32[rows]
    v_tilde: np.ndarray | None   # int32[rows, site_dim] if DENSE else None
    indices: np.ndarray | None   # uint32[rows] if SPARSE_INDICES else None
    basis_digest: bytes          # 32-byte BLAKE2b digest
    source_path: str | None = None

    @property
    def digest_hex(self) -> str:
        return self.basis_digest.hex()


def parse_tap_basis(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    num_layers: int | None = None,
    model_d: int | None = None,
    model_dq: int | None = None,
    model_f: int | None = None,
) -> TapBasisSpec:
    """Parse and strictly validate a canonical `FPLT` (`.tapbasis`) file or bytes."""
    source_path: str | None = None
    if isinstance(source, (str, Path)):
        p = Path(source)
        source_path = str(p)
        raw = p.read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < 36 or raw[:4] != b"FPLT":
        raise MiSteerError("Invalid FPLT header: bad magic or truncated.")

    ver, layer, site_id, repr_kind, site_dim, rows, max_abs_v, max_abs_wire = struct.unpack_from(
        "<8I", raw, 4
    )
    if ver != 1:
        raise MiSteerError(f"Unsupported FPLT version {ver} (expected 1).")
    if num_layers is not None and layer >= num_layers:
        raise MiSteerError(f"FPLT layer {layer} >= num_layers {num_layers}.")
    if site_id not in (
        MI_SITE_RESID_ATTN_IN,
        MI_SITE_RESID_MLP_IN,
        MI_SITE_ATTN_OUT,
        MI_SITE_MLP_GATE_SILU,
        MI_SITE_MLP_UP,
    ):
        raise MiSteerError(f"Unknown FPLT site_id {site_id}.")
    if not (1 <= site_dim <= MI_TAP_MAX_DIM):
        raise MiSteerError(f"FPLT site_dim {site_dim} out of [1, {MI_TAP_MAX_DIM}].")
    if site_id in (MI_SITE_RESID_ATTN_IN, MI_SITE_RESID_MLP_IN) and model_d is not None:
        if site_dim != model_d:
            raise MiSteerError(f"FPLT site_dim {site_dim} != model d {model_d} for site {site_id}.")
    elif site_id == MI_SITE_ATTN_OUT and model_dq is not None:
        if site_dim != model_dq:
            raise MiSteerError(f"FPLT site_dim {site_dim} != model dq {model_dq} for site 2 (o).")
    elif site_id in (MI_SITE_MLP_GATE_SILU, MI_SITE_MLP_UP) and model_f is not None:
        if site_dim != model_f:
            raise MiSteerError(f"FPLT site_dim {site_dim} != model f {model_f} for site {site_id}.")

    if not (1 <= rows <= MI_TAP_MAX_ROWS):
        raise MiSteerError(f"FPLT rows {rows} out of [1, {MI_TAP_MAX_ROWS}].")
    if not (1 <= max_abs_v <= MI_TAP_MAX_ABS_V):
        raise MiSteerError(f"FPLT max_abs_v {max_abs_v} out of [1, {MI_TAP_MAX_ABS_V}].")
    if not (1 <= max_abs_wire <= MI_TAP_MAX_ABS_V):
        raise MiSteerError(f"FPLT max_abs_wire {max_abs_wire} out of [1, {MI_TAP_MAX_ABS_V}].")
    if site_dim * max_abs_v * max_abs_wire > MI_TAP_MAX_BMAX:
        raise MiSteerError("FPLT B_max exceeds MI_TAP_MAX_BMAX (2^48).")

    off = 36
    meta_bytes = rows + 4 * rows
    if repr_kind == MI_TAP_REPR_DENSE:
        payload_bytes = 4 * rows * site_dim
    elif repr_kind == MI_TAP_REPR_SPARSE_INDICES:
        if max_abs_v != 1:
            raise MiSteerError(f"FPLT SPARSE_INDICES requires max_abs_v == 1, got {max_abs_v}.")
        payload_bytes = 4 * rows
    else:
        raise MiSteerError(f"Unknown FPLT repr_kind {repr_kind}.")

    expected_len = off + meta_bytes + payload_bytes
    if len(raw) != expected_len:
        raise MiSteerError(f"FPLT size mismatch: got {len(raw)}, expected {expected_len}.")

    row_kinds = np.frombuffer(raw, dtype=np.uint8, count=rows, offset=off).copy()
    off += rows
    if np.any(row_kinds > 3):
        raise MiSteerError("FPLT contains invalid row_kind > 3.")

    row_scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=off).copy()
    off += 4 * rows
    if not np.all(np.isfinite(row_scales)) or np.any(row_scales < 0):
        raise MiSteerError("FPLT row_scales must be finite and non-negative.")

    v_tilde: np.ndarray | None = None
    indices: np.ndarray | None = None
    if repr_kind == MI_TAP_REPR_DENSE:
        v_tilde = (
            np.frombuffer(raw, dtype="<i4", count=rows * site_dim, offset=off)
            .copy()
            .reshape(rows, site_dim)
        )
        if np.any(v_tilde < -int(max_abs_v)) or np.any(v_tilde > int(max_abs_v)):
            raise MiSteerError(f"FPLT V_tilde entry exceeds max_abs_v={max_abs_v}.")
    else:
        indices = np.frombuffer(raw, dtype="<u4", count=rows, offset=off).copy()
        if np.any(indices >= site_dim):
            raise MiSteerError(f"FPLT sparse index out of range [0, {site_dim}).")
        if rows > 1 and np.any(indices[1:] <= indices[:-1]):
            raise MiSteerError("FPLT sparse indices must be strictly increasing.")

    digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_TAP_BASIS_HASH_IDX, raw)
    return TapBasisSpec(
        layer=int(layer),
        site_id=int(site_id),
        repr_kind=int(repr_kind),
        site_dim=int(site_dim),
        rows=int(rows),
        max_abs_v=int(max_abs_v),
        max_abs_wire=int(max_abs_wire),
        row_kinds=row_kinds,
        row_scales=row_scales,
        v_tilde=v_tilde,
        indices=indices,
        basis_digest=digest,
        source_path=source_path,
    )


def eval_tap_basis(
    spec: TapBasisSpec,
    wire: torch.Tensor,
    *,
    cached_v_dev: torch.Tensor | None = None,
    cached_idx_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact int64 tap coordinates `C` of shape `(n, R)` from `wire` of shape `(n, site_dim)`.

    Because `site_dim * max_abs_v * max_abs_wire <= 2^48 < 2^53`, `exact_product_fp64` is 100%
    bit-exact on both CPU and CUDA.
    """
    if wire.dim() != 2 or wire.shape[1] != spec.site_dim:
        raise MiSteerError(
            f"Tap wire shape {tuple(wire.shape)} does not match site_dim={spec.site_dim}."
        )
    if spec.repr_kind == MI_TAP_REPR_DENSE:
        assert spec.v_tilde is not None
        v_t = (
            cached_v_dev
            if cached_v_dev is not None
            else torch.from_numpy(spec.v_tilde).to(device=wire.device, dtype=torch.int64)
        )
        return exact_product_fp64(wire, v_t)
    assert spec.indices is not None
    idx_t = (
        cached_idx_dev
        if cached_idx_dev is not None
        else torch.from_numpy(spec.indices.astype(np.int64)).to(device=wire.device, dtype=torch.long)
    )
    return wire.index_select(1, idx_t).to(torch.int64)


# ---------------------------------------------------------------------------
# FPLS (.steer) parser, serializer & digest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteerSpec:
    """Parsed `FPLS` (`.steer`) specification."""

    layer: int
    write_site_id: int
    dim: int
    repr_kind: int
    nnz: int
    gate_mode: int
    flags: int
    src_tap_slot: int
    src_row_idx: int
    t_start: int
    t_end: int
    alpha: int
    shift: int
    max_abs_w: int
    max_abs_u: int
    threshold: int
    u_dense: np.ndarray | None   # int16[dim] if DENSE else None
    indices: np.ndarray | None   # uint32[nnz] if SPARSE_INDICES else None
    values: np.ndarray | None    # int16[nnz] if SPARSE_INDICES else None
    steer_digest: bytes          # 32-byte BLAKE2b digest
    source_path: str | None = None

    @property
    def digest_hex(self) -> str:
        return self.steer_digest.hex()

    @property
    def reply_span(self) -> bool:
        return bool(self.flags & MI_STEER_FLAG_REPLY_SPAN)


def build_steer_spec_bytes(
    *,
    layer: int,
    write_site_id: int,
    dim: int,
    repr_kind: int,
    gate_mode: int,
    flags: int = 0,
    src_tap_slot: int = 0,
    src_row_idx: int = 0,
    t_start: int = 0,
    t_end: int = 0,
    alpha: int = 0,
    shift: int = 0,
    max_abs_w: int = 1,
    max_abs_u: int = 1,
    threshold: int = 0,
    u_dense: np.ndarray | Sequence[int] | None = None,
    indices: np.ndarray | Sequence[int] | None = None,
    values: np.ndarray | Sequence[int] | None = None,
) -> bytes:
    """Serialize a canonical `FPLS` (`.steer`) binary payload and validate all invariants."""
    if layer < 0:
        raise MiSteerError(f"layer must be >= 0, got {layer}.")
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        raise MiSteerError(f"Invalid write_site_id {write_site_id} (expected 0 or 1).")
    if not (1 <= dim <= MI_STEER_MAX_DIM):
        raise MiSteerError(f"dim {dim} out of [1, {MI_STEER_MAX_DIM}].")
    if gate_mode not in GATE_MODE_NAMES:
        raise MiSteerError(f"Invalid gate_mode {gate_mode} (expected 0..4).")
    if (flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0:
        raise MiSteerError(f"Reserved flag bits set in flags=0x{flags:x}.")
    if gate_mode == MI_STEER_GATE_CONST:
        if src_tap_slot != 0 or src_row_idx != 0:
            raise MiSteerError("CONST gate_mode requires src_tap_slot == 0 and src_row_idx == 0.")
    if flags & MI_STEER_FLAG_REPLY_SPAN:
        if t_start != 0 or t_end != 0:
            raise MiSteerError("MI_STEER_FLAG_REPLY_SPAN requires t_start == 0 and t_end == 0.")
    else:
        if t_start < 0 or t_end < t_start:
            raise MiSteerError(f"Invalid token span [{t_start}, {t_end}).")

    if not (1 <= max_abs_w <= MI_STEER_MAX_ABS_W):
        raise MiSteerError(f"max_abs_w {max_abs_w} out of [1, {MI_STEER_MAX_ABS_W}].")
    if not (1 <= max_abs_u <= MI_STEER_MAX_ABS_U):
        raise MiSteerError(f"max_abs_u {max_abs_u} out of [1, {MI_STEER_MAX_ABS_U}].")
    if int(max_abs_w) * int(max_abs_u) > MI_STEER_MAX_DELTA:
        raise MiSteerError(
            f"max_abs_w * max_abs_u = {max_abs_w * max_abs_u} exceeds {MI_STEER_MAX_DELTA}."
        )
    if abs(int(alpha)) > int(max_abs_w):
        raise MiSteerError(f"|alpha|={abs(alpha)} exceeds max_abs_w={max_abs_w}.")
    if gate_mode == MI_STEER_GATE_PROPORTIONAL:
        if not (0 <= shift <= MI_STEER_MAX_SHIFT):
            raise MiSteerError(f"PROPORTIONAL shift {shift} out of [0, {MI_STEER_MAX_SHIFT}].")
    else:
        if shift != 0:
            raise MiSteerError(f"shift must be 0 for gate_mode={gate_mode}, got {shift}.")
    if gate_mode not in (
        MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_COND_LT,
        MI_STEER_GATE_COND_SPAN_MAX,
    ):
        if threshold != 0:
            raise MiSteerError(f"threshold must be 0 for gate_mode={gate_mode}, got {threshold}.")

    if repr_kind == MI_STEER_REPR_DENSE:
        if u_dense is None or indices is not None or values is not None:
            raise MiSteerError("DENSE requires u_dense and forbids indices/values.")
        u_arr = np.asarray(u_dense, dtype=np.int64)
        if u_arr.shape != (dim,):
            raise MiSteerError(f"u_dense shape {u_arr.shape} != ({dim},).")
        if np.any(u_arr < -int(max_abs_u)) or np.any(u_arr > int(max_abs_u)):
            raise MiSteerError(
                f"u_dense entry out of [-{max_abs_u}, {max_abs_u}] "
                f"(min={int(u_arr.min())}, max={int(u_arr.max())})."
            )
        nnz = dim
        payload = np.ascontiguousarray(u_arr, dtype="<i2").tobytes()
    elif repr_kind == MI_STEER_REPR_SPARSE_INDICES:
        if indices is None or values is None or u_dense is not None:
            raise MiSteerError("SPARSE_INDICES requires indices and values, forbids u_dense.")
        idx_arr = np.asarray(indices, dtype=np.int64)
        val_arr = np.asarray(values, dtype=np.int64)
        if idx_arr.ndim != 1 or val_arr.ndim != 1 or idx_arr.shape != val_arr.shape:
            raise MiSteerError("SPARSE_INDICES indices and values must be 1D with equal length.")
        nnz = int(idx_arr.shape[0])
        if not (1 <= nnz <= MI_STEER_MAX_SPARSE) or nnz > dim:
            raise MiSteerError(
                f"SPARSE_INDICES nnz={nnz} out of [1, min({MI_STEER_MAX_SPARSE}, dim={dim})]."
            )
        if np.any(idx_arr < 0) or np.any(idx_arr >= dim):
            raise MiSteerError(f"SPARSE_INDICES index out of [0, {dim}).")
        if nnz > 1 and np.any(idx_arr[1:] <= idx_arr[:-1]):
            raise MiSteerError("SPARSE_INDICES indices must be strictly increasing.")
        if np.any(val_arr < -int(max_abs_u)) or np.any(val_arr > int(max_abs_u)):
            raise MiSteerError(f"SPARSE_INDICES value out of [-{max_abs_u}, {max_abs_u}].")
        payload = (
            np.ascontiguousarray(idx_arr, dtype="<u4").tobytes()
            + np.ascontiguousarray(val_arr, dtype="<i2").tobytes()
        )
    else:
        raise MiSteerError(f"Unknown repr_kind {repr_kind}.")

    hdr = b"FPLS" + struct.pack(
        "<12Ii3Iq",
        1,
        int(layer),
        int(write_site_id),
        int(dim),
        int(repr_kind),
        int(nnz),
        int(gate_mode),
        int(flags),
        int(src_tap_slot),
        int(src_row_idx),
        int(t_start),
        int(t_end),
        int(alpha),
        int(shift),
        int(max_abs_w),
        int(max_abs_u),
        int(threshold),
    )
    assert len(hdr) == MI_STEER_HEADER_BYTES
    return hdr + payload


def parse_steer_spec(
    source: bytes | bytearray | memoryview | str | Path,
    *,
    num_layers: int | None = None,
    model_d: int | None = None,
    T: int | None = None,
) -> SteerSpec:
    """Parse and strictly validate a canonical `FPLS` (`.steer`) file or bytes."""
    source_path: str | None = None
    if isinstance(source, (str, Path)):
        p = Path(source)
        source_path = str(p)
        raw = p.read_bytes()
    else:
        raw = bytes(source)

    if len(raw) < MI_STEER_HEADER_BYTES or raw[:4] != b"FPLS":
        raise MiSteerError("Invalid FPLS header: bad magic or truncated.")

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
        raise MiSteerError(f"Unsupported FPLS version {ver} (expected 1).")
    if num_layers is not None and layer >= num_layers:
        raise MiSteerError(f"FPLS layer {layer} >= num_layers {num_layers}.")
    if write_site_id not in (MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN):
        raise MiSteerError(f"Unknown FPLS write_site_id {write_site_id}.")
    if not (1 <= dim <= MI_STEER_MAX_DIM):
        raise MiSteerError(f"FPLS dim {dim} out of [1, {MI_STEER_MAX_DIM}].")
    if model_d is not None and dim != model_d:
        raise MiSteerError(f"FPLS dim {dim} != model d {model_d}.")
    if gate_mode not in GATE_MODE_NAMES:
        raise MiSteerError(f"Unknown FPLS gate_mode {gate_mode}.")
    if (flags & ~MI_STEER_FLAG_REPLY_SPAN) != 0:
        raise MiSteerError(f"FPLS reserved flag bits set: 0x{flags:x}.")
    if gate_mode == MI_STEER_GATE_CONST and (src_tap_slot != 0 or src_row_idx != 0):
        raise MiSteerError("FPLS CONST gate requires src_tap_slot == 0 and src_row_idx == 0.")
    if flags & MI_STEER_FLAG_REPLY_SPAN:
        if t_start != 0 or t_end != 0:
            raise MiSteerError("FPLS REPLY_SPAN requires t_start == 0 and t_end == 0.")
    else:
        if t_start > t_end:
            raise MiSteerError(f"FPLS t_start ({t_start}) > t_end ({t_end}).")
        if T is not None and t_end > T:
            raise MiSteerError(f"FPLS t_end ({t_end}) > T ({T}).")

    if not (1 <= max_abs_w <= MI_STEER_MAX_ABS_W):
        raise MiSteerError(f"FPLS max_abs_w {max_abs_w} out of [1, {MI_STEER_MAX_ABS_W}].")
    if not (1 <= max_abs_u <= MI_STEER_MAX_ABS_U):
        raise MiSteerError(f"FPLS max_abs_u {max_abs_u} out of [1, {MI_STEER_MAX_ABS_U}].")
    if int(max_abs_w) * int(max_abs_u) > MI_STEER_MAX_DELTA:
        raise MiSteerError(
            f"FPLS max_abs_w * max_abs_u = {max_abs_w * max_abs_u} > {MI_STEER_MAX_DELTA}."
        )
    if abs(int(alpha)) > int(max_abs_w):
        raise MiSteerError(f"FPLS |alpha|={abs(alpha)} > max_abs_w={max_abs_w}.")
    if gate_mode == MI_STEER_GATE_PROPORTIONAL:
        if shift > MI_STEER_MAX_SHIFT:
            raise MiSteerError(f"FPLS PROPORTIONAL shift {shift} > {MI_STEER_MAX_SHIFT}.")
    else:
        if shift != 0:
            raise MiSteerError(f"FPLS shift must be 0 unless PROPORTIONAL, got {shift}.")
    if gate_mode not in (
        MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_COND_LT,
        MI_STEER_GATE_COND_SPAN_MAX,
    ):
        if threshold != 0:
            raise MiSteerError(f"FPLS threshold must be 0 for gate_mode={gate_mode}.")

    u_dense: np.ndarray | None = None
    indices: np.ndarray | None = None
    values: np.ndarray | None = None
    off = MI_STEER_HEADER_BYTES

    if repr_kind == MI_STEER_REPR_DENSE:
        if nnz != dim:
            raise MiSteerError(f"FPLS DENSE requires nnz == dim ({dim}), got {nnz}.")
        expected_len = off + 2 * dim
        if len(raw) != expected_len:
            raise MiSteerError(f"FPLS DENSE size mismatch: got {len(raw)}, expected {expected_len}.")
        u_dense = np.frombuffer(raw, dtype="<i2", count=dim, offset=off).copy()
        if np.any(u_dense.astype(np.int64) < -int(max_abs_u)) or np.any(
            u_dense.astype(np.int64) > int(max_abs_u)
        ):
            raise MiSteerError(f"FPLS DENSE u entry exceeds max_abs_u={max_abs_u}.")
    elif repr_kind == MI_STEER_REPR_SPARSE_INDICES:
        if not (1 <= nnz <= MI_STEER_MAX_SPARSE) or nnz > dim:
            raise MiSteerError(
                f"FPLS SPARSE_INDICES nnz={nnz} out of [1, min({MI_STEER_MAX_SPARSE}, dim={dim})]."
            )
        expected_len = off + 4 * nnz + 2 * nnz
        if len(raw) != expected_len:
            raise MiSteerError(
                f"FPLS SPARSE_INDICES size mismatch: got {len(raw)}, expected {expected_len}."
            )
        indices = np.frombuffer(raw, dtype="<u4", count=nnz, offset=off).copy()
        values = np.frombuffer(raw, dtype="<i2", count=nnz, offset=off + 4 * nnz).copy()
        if np.any(indices >= dim):
            raise MiSteerError(f"FPLS sparse index >= dim ({dim}).")
        if nnz > 1 and np.any(indices[1:] <= indices[:-1]):
            raise MiSteerError("FPLS sparse indices must be strictly increasing.")
        if np.any(values.astype(np.int64) < -int(max_abs_u)) or np.any(
            values.astype(np.int64) > int(max_abs_u)
        ):
            raise MiSteerError(f"FPLS sparse value exceeds max_abs_u={max_abs_u}.")
    else:
        raise MiSteerError(f"Unknown FPLS repr_kind {repr_kind}.")

    digest = blk_blake2b(BLK_DOMAIN_STATEMENT, MI_STEER_HASH_SPEC, raw)
    return SteerSpec(
        layer=int(layer),
        write_site_id=int(write_site_id),
        dim=int(dim),
        repr_kind=int(repr_kind),
        nnz=int(nnz),
        gate_mode=int(gate_mode),
        flags=int(flags),
        src_tap_slot=int(src_tap_slot),
        src_row_idx=int(src_row_idx),
        t_start=int(t_start),
        t_end=int(t_end),
        alpha=int(alpha),
        shift=int(shift),
        max_abs_w=int(max_abs_w),
        max_abs_u=int(max_abs_u),
        threshold=int(threshold),
        u_dense=u_dense,
        indices=indices,
        values=values,
        steer_digest=digest,
        source_path=source_path,
    )


# ---------------------------------------------------------------------------
# Strict Causality Validation & Exact Integer Gate Evaluation
# ---------------------------------------------------------------------------


def mi_steer_is_causal(
    tap_layer: int, tap_site_id: int, steer_layer: int, write_site_id: int
) -> bool:
    """Strict causal ordering between a tap readout and a steer write site.

    Matches `mi_steer_is_causal_stage` in FlashProve C++ (`plan_rounds.h`),
    `steer_is_causal_pair` in `mi_twin_ref.py`, and `isCausal` in Lean 4:
      - `tap_site_id` must be a wired site in `{0 (a), 1 (m), 2 (o)}`, and
        `write_site_id` must be in `{0 (O), 1 (D)}`.
      - `tap.layer < steer.layer`, OR
      - `tap.layer == steer.layer and tap.site_id in (0, 2)` (`a` or `o` before `O` or `D`), OR
      - `tap.layer == steer.layer and tap.site_id == 1 and write_site_id == 1` (`m` before `D`).
    """
    if tap_site_id not in (
        MI_SITE_RESID_ATTN_IN,
        MI_SITE_RESID_MLP_IN,
        MI_SITE_ATTN_OUT,
    ) or write_site_id not in (
        MI_STEER_SITE_POST_ATTN,
        MI_STEER_SITE_POST_FFN,
    ):
        return False
    if tap_layer < steer_layer:
        return True
    if tap_layer == steer_layer:
        if tap_site_id in (MI_SITE_RESID_ATTN_IN, MI_SITE_ATTN_OUT):
            return True
        if tap_site_id == MI_SITE_RESID_MLP_IN and write_site_id == MI_STEER_SITE_POST_FFN:
            return True
    return False


def mi_steer_check_causal(
    tap_specs: Sequence[TapBasisSpec],
    steer_specs: Sequence[SteerSpec],
) -> None:
    """Validate slot bounds and strict causality for every steer spec (fail-closed)."""
    if len(tap_specs) > MI_TAP_MAX_SLOTS:
        raise MiSteerError(f"Too many tap slots: {len(tap_specs)} > {MI_TAP_MAX_SLOTS}.")
    if len(steer_specs) > MI_STEER_MAX_SLOTS:
        raise MiSteerError(f"Too many steer slots: {len(steer_specs)} > {MI_STEER_MAX_SLOTS}.")
    for idx, sp in enumerate(steer_specs):
        if sp.gate_mode == MI_STEER_GATE_CONST:
            continue
        if sp.src_tap_slot >= len(tap_specs):
            raise MiSteerError(
                f"mi-steer-noncausal: steer[{idx}] references tap slot {sp.src_tap_slot}, "
                f"but only {len(tap_specs)} taps are active."
            )
        tap = tap_specs[sp.src_tap_slot]
        if sp.src_row_idx >= tap.rows:
            raise MiSteerError(
                f"mi-steer-noncausal: steer[{idx}] references row {sp.src_row_idx} >= "
                f"tap[{sp.src_tap_slot}].rows ({tap.rows})."
            )
        if not mi_steer_is_causal(tap.layer, tap.site_id, sp.layer, sp.write_site_id):
            raise MiSteerError(
                f"mi-steer-noncausal: steer[{idx}] at (layer={sp.layer}, "
                f"write_site={sp.write_site_id}) cannot depend on tap[{sp.src_tap_slot}] at "
                f"(layer={tap.layer}, site_id={tap.site_id})."
            )


def _proportional_gate_scalar(alpha: int, c_val: int, shift: int, max_abs_w: int) -> int:
    """Exact symmetric round-half-away-from-zero of `(alpha * c_val) / 2^shift`, clamped to
    `[-max_abs_w, +max_abs_w]`."""
    raw = int(alpha) * int(c_val)
    if shift == 0:
        q = raw
    else:
        half = 1 << (shift - 1)
        denom = 1 << shift
        if raw >= 0:
            q = (raw + half) // denom
        else:
            q = -((-raw + half) // denom)
    if q > max_abs_w:
        return max_abs_w
    if q < -max_abs_w:
        return -max_abs_w
    return q


def mi_steer_eval_gates(
    spec: SteerSpec,
    c_col: Sequence[int] | np.ndarray | None,
    n_tokens: int,
    *,
    req_r: int = 0,
    req_e: int | None = None,
    start_pos: int = 0,
    prev_triggered: bool = False,
) -> tuple[np.ndarray, bool]:
    """Deterministically evaluate exact int64 gate weights `w[0..n_tokens-1]` for global positions
    `start_pos .. start_pos + n_tokens - 1`.

    Returns `(w, triggered_after)` where `w` is an `int64` numpy array of shape `(n_tokens,)` and
    `triggered_after` is the causal prefix trigger state after position `start_pos + n_tokens - 1`
    (used by `COND_SPAN_MAX` across incremental decode calls).
    """
    if spec.reply_span:
        span_lo = int(req_r)
        span_hi = int(req_e) if req_e is not None else (start_pos + n_tokens)
    else:
        span_lo = spec.t_start
        span_hi = spec.t_end

    w = np.zeros(n_tokens, dtype=np.int64)
    trig = bool(prev_triggered)
    mode = spec.gate_mode
    alpha = int(spec.alpha)

    if mode == MI_STEER_GATE_CONST:
        for i in range(n_tokens):
            t = start_pos + i
            if span_lo <= t < span_hi:
                w[i] = alpha
        return w, trig

    if c_col is None:
        raise MiSteerError(f"gate_mode={GATE_MODE_NAMES[mode]} requires source tap coordinates.")
    if len(c_col) != n_tokens:
        raise MiSteerError(f"c_col length {len(c_col)} != n_tokens {n_tokens}.")

    thresh = int(spec.threshold)
    if mode == MI_STEER_GATE_COND_GT:
        for i in range(n_tokens):
            t = start_pos + i
            if span_lo <= t < span_hi and int(c_col[i]) > thresh:
                w[i] = alpha
    elif mode == MI_STEER_GATE_COND_LT:
        for i in range(n_tokens):
            t = start_pos + i
            if span_lo <= t < span_hi and int(c_col[i]) < thresh:
                w[i] = alpha
    elif mode == MI_STEER_GATE_COND_SPAN_MAX:
        for i in range(n_tokens):
            t = start_pos + i
            if int(c_col[i]) > thresh:
                trig = True
            if span_lo <= t < span_hi and trig:
                w[i] = alpha
    elif mode == MI_STEER_GATE_PROPORTIONAL:
        shift = int(spec.shift)
        max_w = int(spec.max_abs_w)
        for i in range(n_tokens):
            t = start_pos + i
            if span_lo <= t < span_hi:
                w[i] = _proportional_gate_scalar(alpha, int(c_col[i]), shift, max_w)
    else:
        raise MiSteerError(f"Unknown gate_mode {mode}.")

    return w, trig


# ---------------------------------------------------------------------------
# Runtime Plan & Trace for IntegerModel.extend()
# ---------------------------------------------------------------------------


@dataclass
class MiSteerTrace:
    """Recorded tap coordinates and gate weights from one or more `extend()` calls."""

    tap_coords: dict[int, list[np.ndarray]] = field(default_factory=dict)
    steer_gates: dict[int, list[np.ndarray]] = field(default_factory=dict)
    triggered: dict[int, bool] = field(default_factory=dict)

    def full_tap_coords(self, slot: int) -> np.ndarray:
        chunks = self.tap_coords.get(slot, [])
        if not chunks:
            return np.zeros((0, 0), dtype=np.int64)
        return np.concatenate(chunks, axis=0)

    def full_steer_gates(self, steer_idx: int) -> np.ndarray:
        chunks = self.steer_gates.get(steer_idx, [])
        if not chunks:
            return np.zeros((0,), dtype=np.int64)
        return np.concatenate(chunks, axis=0)


class MiSteerConfig:
    """Validated bundle of `MI_LINEAR_TAP` (`FPLT`) and `MI_STEER` (`FPLS`) specs for
    `IntegerModel.extend()`.

    Caches device tensors for tap bases and steer vectors on first use so repeated decode steps
    have minimal overhead.
    """

    def __init__(
        self,
        taps: Sequence[TapBasisSpec | str | Path] = (),
        steers: Sequence[SteerSpec | str | Path] = (),
        *,
        num_layers: int | None = None,
        model_d: int | None = None,
        model_dq: int | None = None,
        model_f: int | None = None,
        T: int | None = None,
    ):
        self.taps: list[TapBasisSpec] = [
            t
            if isinstance(t, TapBasisSpec)
            else parse_tap_basis(
                t, num_layers=num_layers, model_d=model_d, model_dq=model_dq, model_f=model_f
            )
            for t in taps
        ]
        self.steers: list[SteerSpec] = [
            s
            if isinstance(s, SteerSpec)
            else parse_steer_spec(s, num_layers=num_layers, model_d=model_d, T=T)
            for s in steers
        ]
        mi_steer_check_causal(self.taps, self.steers)

        # Index taps by (layer, site_id) -> list of slot indices
        self._taps_by_site: dict[tuple[int, int], list[int]] = {}
        for slot, tap in enumerate(self.taps):
            self._taps_by_site.setdefault((tap.layer, tap.site_id), []).append(slot)

        # Index steers by (layer, write_site_id) -> list of steer indices
        self._steers_by_site: dict[tuple[int, int], list[int]] = {}
        for idx, sp in enumerate(self.steers):
            self._steers_by_site.setdefault((sp.layer, sp.write_site_id), []).append(idx)

        # Per-device tensor caches: device -> dict
        self._dev_tap_cache: dict[torch.device, dict[int, tuple[torch.Tensor | None, torch.Tensor | None]]] = {}
        self._dev_steer_cache: dict[
            torch.device,
            dict[int, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]],
        ] = {}

    def _get_tap_tensors(
        self, slot: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        by_dev = self._dev_tap_cache.setdefault(device, {})
        if slot not in by_dev:
            tap = self.taps[slot]
            if tap.repr_kind == MI_TAP_REPR_DENSE:
                assert tap.v_tilde is not None
                by_dev[slot] = (
                    torch.from_numpy(tap.v_tilde).to(device=device, dtype=torch.int64),
                    None,
                )
            else:
                assert tap.indices is not None
                by_dev[slot] = (
                    None,
                    torch.from_numpy(tap.indices.astype(np.int64)).to(
                        device=device, dtype=torch.long
                    ),
                )
        return by_dev[slot]

    def _get_steer_tensors(
        self, idx: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        by_dev = self._dev_steer_cache.setdefault(device, {})
        if idx not in by_dev:
            sp = self.steers[idx]
            if sp.repr_kind == MI_STEER_REPR_DENSE:
                assert sp.u_dense is not None
                by_dev[idx] = (
                    torch.from_numpy(sp.u_dense.astype(np.int64)).to(
                        device=device, dtype=torch.int64
                    ),
                    None,
                    None,
                )
            else:
                assert sp.indices is not None and sp.values is not None
                by_dev[idx] = (
                    None,
                    torch.from_numpy(sp.indices.astype(np.int64)).to(
                        device=device, dtype=torch.long
                    ),
                    torch.from_numpy(sp.values.astype(np.int64)).to(
                        device=device, dtype=torch.int64
                    ),
                )
        return by_dev[idx]

    def record_taps(
        self,
        layer: int,
        site_id: int,
        wire: torch.Tensor,
        step_taps: dict[int, np.ndarray],
        trace: MiSteerTrace | None,
    ) -> None:
        """Evaluate all active taps at `(layer, site_id)` and store exact int64 coordinates."""
        slots = self._taps_by_site.get((layer, site_id))
        if not slots:
            return
        for slot in slots:
            v_dev, idx_dev = self._get_tap_tensors(slot, wire.device)
            c_tensor = eval_tap_basis(
                self.taps[slot], wire, cached_v_dev=v_dev, cached_idx_dev=idx_dev
            )
            c_np = c_tensor.detach().cpu().numpy()
            step_taps[slot] = c_np
            if trace is not None:
                trace.tap_coords.setdefault(slot, []).append(c_np)

    def apply_steers(
        self,
        layer: int,
        write_site_id: int,
        x: torch.Tensor,
        *,
        start_pos: int,
        req_r: int,
        req_e: int | None,
        step_taps: dict[int, np.ndarray],
        triggered_state: dict[int, bool],
        trace: MiSteerTrace | None,
    ) -> torch.Tensor:
        """Evaluate gates and add exact int64 `Delta` for all steers at `(layer, write_site_id)`."""
        idxs = self._steers_by_site.get((layer, write_site_id))
        if not idxs:
            return x
        n_tokens = int(x.shape[0])
        out = x
        for idx in idxs:
            sp = self.steers[idx]
            if sp.gate_mode == MI_STEER_GATE_CONST:
                c_col = None
            else:
                if sp.src_tap_slot not in step_taps:
                    raise MiSteerError(
                        f"Internal causality error: tap slot {sp.src_tap_slot} not yet computed "
                        f"before steer[{idx}] at (layer={layer}, write_site={write_site_id})."
                    )
                c_col = step_taps[sp.src_tap_slot][:, sp.src_row_idx]

            prev_trig = triggered_state.get(idx, False)
            w_np, new_trig = mi_steer_eval_gates(
                sp,
                c_col,
                n_tokens,
                req_r=req_r,
                req_e=req_e,
                start_pos=start_pos,
                prev_triggered=prev_trig,
            )
            triggered_state[idx] = new_trig
            if trace is not None:
                trace.steer_gates.setdefault(idx, []).append(w_np)
                trace.triggered[idx] = new_trig

            if not np.any(w_np):
                continue

            if out is x:
                out = x.clone()
            w_dev = torch.from_numpy(w_np).to(device=x.device, dtype=torch.int64)
            u_dev, idx_dev, val_dev = self._get_steer_tensors(idx, x.device)
            if sp.repr_kind == MI_STEER_REPR_DENSE:
                assert u_dev is not None
                out = out + w_dev[:, None] * u_dev[None, :]
            else:
                assert idx_dev is not None and val_dev is not None
                # Sparse rank-1 update: out[:, indices] += w[:, None] * values[None, :]
                out.index_add_(1, idx_dev, w_dev[:, None] * val_dev[None, :])
        return out
