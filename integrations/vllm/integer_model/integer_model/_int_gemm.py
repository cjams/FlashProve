# Copyright 2026 Legilimen / FlashProve Exact INT8->INT32 CUDA Kernel
# SPDX-License-Identifier: Apache-2.0

"""Loader and Python interface for the exact 2-limb (and 4-limb x 2-limb) INT8->INT32 CUDA kernel.

Compiles `integer_model/_csrc/int_gemm_cuda.cu` once into a cached pure C-ABI shared library
(`libfp_int_gemm_<arch>.so`) using `nvcc` + `libcublasLt` and loads it via `ctypes`.

All temporary scratch tensors (x_limbs, cublasLt outputs c0/c1, padded weights, cublasLt
workspace) are allocated via PyTorch's stream-ordered CUDA caching allocator (zero process-global
cudaMalloc scratch), making every call safe across concurrent streams, host threads, and CUDA
graph capture, and guaranteeing >=256-byte pointer alignment for cublasLtMatmul.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# Exact balanced base-256 signed-byte bounds:
# 2-limb: b0 in [-128, 127], b1 in [-128, 127] -> [-32768, 32639]
TWO_LIMB_MIN = -32768
TWO_LIMB_MAX = 32639
# 4-limb: b0,b1,b2 in [-128, 127], b3 in [-127, 127] -> covers all down_proj su = s * u (<= 1.34e8)
# and guarantees no int64 overflow when multiplied by 2-limb w with K <= 65536.
FOUR_LIMB_MIN = -2139062144
FOUR_LIMB_MAX = 2139062143
MAX_EXACT_K = 65536

# cublasLt workspace size (32 MiB) & chunk scratch cap (33.5M int32s per buffer = 128 MiB)
_LT_WORKSPACE_BYTES = 32 * 1024 * 1024
_MAX_C_ELEMS = 1 << 25

_DEBUG_CHECKS = os.environ.get("INTEGER_MODEL_DEBUG_CHECKS", "0").strip() in ("1", "true", "yes")

_DTYPE_CODE = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int16: 2,
    torch.int32: 3,
    torch.int64: 4,
}

_LIB: ctypes.CDLL | None = None
_LIB_LOAD_ATTEMPTED = False
_LIB_LOAD_ERROR: str | None = None


def _find_cuda_home() -> Path | None:
    """Locate the CUDA toolkit matching PyTorch's CUDA version."""
    import shutil

    candidates: list[Path] = []
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home:
        candidates.append(Path(env_home))
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        candidates.append(Path(nvcc_bin).resolve().parent.parent)
    candidates.append(Path("/usr/local/cuda"))
    for path in candidates:
        if (path / "bin" / "nvcc").is_file() and (path / "include" / "cublasLt.h").is_file():
            return path
    return None


def _arch_tag() -> str:
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _build_library_nvcc(src: Path, so_path: Path, cuda_home: Path) -> None:
    """Compile int_gemm_cuda.cu directly into a pure C-ABI shared library with nvcc."""
    major, minor = torch.cuda.get_device_capability()
    arch = f"compute_{major}{minor}"
    code = f"sm_{major}{minor}"

    nvcc = str(cuda_home / "bin" / "nvcc")
    cuda_inc = str(cuda_home / "include")
    cuda_lib = str(cuda_home / "lib")
    if not Path(cuda_lib).is_dir():
        cuda_lib = str(cuda_home / "lib64")

    so_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")

    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "-Xcompiler", "-fPIC",
        "-shared",
        f"-gencode=arch={arch},code={code}",
        f"-I{cuda_inc}",
        str(src),
        "-o", str(tmp_so),
        f"-L{cuda_lib}",
        "-Xlinker", f"-rpath,{cuda_lib}",
        "-lcublasLt",
    ]
    logger.info("Building exact INT8 CUDA library %s for %s...", so_path.name, code)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
        raise RuntimeError(
            f"nvcc build failed (exit {res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    os.replace(tmp_so, so_path)


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_sz = ctypes.c_size_t
    c_vp = ctypes.c_void_p

    lib.fp_split_2limb.argtypes = [c_i32, c_vp, c_i32, c_vp, c_vp, c_i64, c_vp]
    lib.fp_split_2limb.restype = c_i32

    lib.fp_dp4a_matmul_presplit.argtypes = [
        c_i32,  # device
        c_vp,   # x_ptr
        c_i32,  # x_dtype_code
        c_vp,   # x_limbs_buf
        c_vp,   # w_lo
        c_vp,   # w_hi
        c_vp,   # bias_ptr
        c_vp,   # out_ptr
        c_i64,  # M
        c_i64,  # N
        c_i64,  # K
        c_i32,  # x_limbs_n
        c_vp,   # stream
    ]
    lib.fp_dp4a_matmul_presplit.restype = c_i32

    lib.fp_cublaslt_matmul_presplit.argtypes = [
        c_i32,  # device
        c_vp,   # x_ptr
        c_i32,  # x_dtype_code
        c_vp,   # x_limbs_buf
        c_vp,   # w_lo
        c_vp,   # w_hi
        c_vp,   # w0_pad_buf (nullable)
        c_vp,   # w1_pad_buf (nullable)
        c_vp,   # c0_buf
        c_vp,   # c1_buf
        c_vp,   # lt_ws
        c_sz,   # lt_ws_bytes
        c_vp,   # bias_ptr (nullable)
        c_vp,   # out_ptr
        c_i64,  # M
        c_i64,  # N
        c_i64,  # K
        c_i64,  # K_pad
        c_i64,  # n_chunk_size
        c_i32,  # x_limbs_n
        c_vp,   # stream
    ]
    lib.fp_cublaslt_matmul_presplit.restype = c_i32


def get_library() -> ctypes.CDLL | None:
    """Load (and build if missing/stale) the compiled CUDA shared library. Returns None if unavailable."""
    global _LIB, _LIB_LOAD_ATTEMPTED, _LIB_LOAD_ERROR
    if _LIB is not None:
        return _LIB
    if _LIB_LOAD_ATTEMPTED:
        return None
    _LIB_LOAD_ATTEMPTED = True

    if not torch.cuda.is_available():
        _LIB_LOAD_ERROR = "CUDA not available"
        return None

    here = Path(__file__).resolve().parent
    src = here / "_csrc" / "int_gemm_cuda.cu"
    if not src.is_file():
        _LIB_LOAD_ERROR = f"Missing CUDA source: {src}"
        return None

    arch = _arch_tag()
    so_path = here / "_csrc" / f"libfp_int_gemm_{arch}.so"

    need_build = (not so_path.is_file()) or (so_path.stat().st_mtime < src.stat().st_mtime)
    if need_build:
        cuda_home = _find_cuda_home()
        if cuda_home is None:
            _LIB_LOAD_ERROR = "No CUDA toolkit with nvcc and cublasLt.h found"
            logger.warning("Exact INT8 CUDA library unavailable: %s", _LIB_LOAD_ERROR)
            return None
        try:
            _build_library_nvcc(src, so_path, cuda_home)
        except Exception as exc:
            _LIB_LOAD_ERROR = str(exc)
            logger.warning("Failed to build exact INT8 CUDA library: %s", exc)
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        _configure_signatures(lib)
        _LIB = lib
        return _LIB
    except Exception as exc:
        _LIB_LOAD_ERROR = str(exc)
        logger.warning("Failed to load exact INT8 CUDA library %s: %s", so_path, exc)
        return None


def release_scratch() -> None:
    """Compatibility no-op: all scratch buffers are stream-owned PyTorch caching-allocator tensors."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def split_to_2limb(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a 2D integer tensor [N, K] (entries in [-32768, 32639]) into two separate contiguous
    int8 tensors (w_lo, w_hi) of shape [N, K] (each >=256B aligned on CUDA)."""
    if w.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(w.shape)}")
    w = w.contiguous()
    N, K = w.shape
    lib = get_library()
    if lib is not None and w.is_cuda and w.dtype in _DTYPE_CODE:
        # Separate allocations guarantee >=256B alignment for both w_lo and w_hi (even for odd N*K).
        w_lo = torch.empty((N, K), dtype=torch.int8, device=w.device)
        w_hi = torch.empty((N, K), dtype=torch.int8, device=w.device)
        if N > 0 and K > 0:
            dev_idx = w.device.index if w.device.index is not None else torch.cuda.current_device()
            stream = torch.cuda.current_stream(w.device).cuda_stream
            rc = lib.fp_split_2limb(
                dev_idx,
                w.data_ptr(),
                _DTYPE_CODE[w.dtype],
                w_lo.data_ptr(),
                w_hi.data_ptr(),
                N * K,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"fp_split_2limb failed with code {rc}")
        return w_lo, w_hi

    w64 = w.to(torch.int64)
    w_lo = (((w64 + 128) & 255) - 128).to(torch.int8).contiguous()
    w_hi = ((w64 - w_lo.to(torch.int64)) >> 8).to(torch.int8).contiguous()
    return w_lo, w_hi


def exact_matmul_presplit(
    x: torch.Tensor,
    w_lo: torch.Tensor,
    w_hi: torch.Tensor,
    bias: torch.Tensor | None = None,
    x_limbs: int = 2,
    force_path: int = 0,
) -> torch.Tensor:
    """Exact int64 matmul x @ w.T (+ bias) using pre-split int8 limbs (w_lo, w_hi).

    Caller guarantees:
      - x.shape == (M, K) with K <= 65536
      - if x_limbs == 2: x entries in [-32768, 32639]
      - if x_limbs == 4: x entries in [-2139062144, 2139062143]
      - w_lo, w_hi are int8 [N, K] on the same CUDA device representing w = w_lo + 256 * w_hi
    """
    lib = get_library()
    if lib is None:
        raise RuntimeError(f"Exact INT8 CUDA library not loaded: {_LIB_LOAD_ERROR}")

    if not (x.is_cuda and w_lo.is_cuda and w_hi.is_cuda):
        raise ValueError("x, w_lo, and w_hi must all be CUDA tensors")
    if w_lo.device != x.device or w_hi.device != x.device:
        raise ValueError(f"Device mismatch: x={x.device}, w_lo={w_lo.device}, w_hi={w_hi.device}")
    if w_lo.dtype != torch.int8 or w_hi.dtype != torch.int8:
        raise ValueError(f"w_lo and w_hi must be int8, got {w_lo.dtype} and {w_hi.dtype}")
    if x.dim() != 2 or w_lo.dim() != 2 or w_hi.dim() != 2:
        raise ValueError("x, w_lo, and w_hi must be 2D tensors")
    if x.dtype not in _DTYPE_CODE:
        raise ValueError(f"Unsupported integer dtype for x: {x.dtype}")
    if x_limbs not in (2, 4):
        raise ValueError(f"x_limbs must be 2 or 4, got {x_limbs}")

    x = x.contiguous()
    w_lo = w_lo.contiguous()
    w_hi = w_hi.contiguous()
    M, K = x.shape
    N, Kw = w_lo.shape
    if Kw != K or w_hi.shape != (N, K):
        raise ValueError(
            f"Shape mismatch: x={tuple(x.shape)}, w_lo={tuple(w_lo.shape)}, w_hi={tuple(w_hi.shape)}"
        )
    if K > MAX_EXACT_K:
        raise ValueError(f"K={K} exceeds exact int32 accumulation cap {MAX_EXACT_K}")

    if _DEBUG_CHECKS and M > 0 and K > 0:
        x_min, x_max = torch.aminmax(x)
        lo_lim = TWO_LIMB_MIN if x_limbs == 2 else FOUR_LIMB_MIN
        hi_lim = TWO_LIMB_MAX if x_limbs == 2 else FOUR_LIMB_MAX
        if int(x_min) < lo_lim or int(x_max) > hi_lim:
            raise ValueError(
                f"INTEGER_MODEL_DEBUG_CHECKS: x range [{int(x_min)}, {int(x_max)}] "
                f"violates {x_limbs}-limb contract [{lo_lim}, {hi_lim}]"
            )

    out = torch.empty((M, N), dtype=torch.int64, device=x.device)
    if M == 0 or N == 0:
        return out
    if K == 0:
        if bias is not None:
            out.copy_(bias.to(dtype=torch.int64, device=x.device).unsqueeze(0).expand(M, N))
        else:
            out.zero_()
        return out

    bias_ptr = 0
    bias_contig: torch.Tensor | None = None
    if bias is not None:
        if bias.dim() != 1 or bias.shape[0] != N:
            raise ValueError(f"bias must have shape ({N},), got {tuple(bias.shape)}")
        bias_contig = bias.to(dtype=torch.int64, device=x.device).contiguous()
        bias_ptr = bias_contig.data_ptr()

    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    x_dtype_code = _DTYPE_CODE[x.dtype]

    use_cublaslt = (force_path == 2) or (force_path == 0 and M >= 16 and N >= 16 and K >= 16)
    if use_cublaslt:
        K_pad = (K + 15) & ~15
        M_s = x_limbs * M
        # Align n_chunk_size to 16 so (n_chunk_size * K_pad) is always a multiple of 256 bytes!
        max_n_chunk = max(16, (_MAX_C_ELEMS // M_s) & ~15)
        n_chunk_size = min(N, max_n_chunk)
        max_nc_pad = (min(N, n_chunk_size) + 3) & ~3

        # All scratch buffers come from PyTorch's stream-ordered caching allocator (each >=512B aligned)
        x_limbs_buf = torch.empty((x_limbs, M, K_pad), dtype=torch.int8, device=x.device)
        c0_buf = torch.empty((M_s, max_nc_pad), dtype=torch.int32, device=x.device)
        c1_buf = torch.empty((M_s, max_nc_pad), dtype=torch.int32, device=x.device)
        lt_ws = torch.empty((_LT_WORKSPACE_BYTES,), dtype=torch.uint8, device=x.device)

        # Only allocate weight pad/alignment buffers if any chunk needs padding or re-alignment
        need_w_pad = (
            (K != K_pad)
            or ((N & 3) != 0)
            or ((w_lo.data_ptr() & 255) != 0)
            or ((w_hi.data_ptr() & 255) != 0)
            or (((n_chunk_size * K) & 255) != 0 and n_chunk_size < N)
        )
        w0_pad_ptr = 0
        w1_pad_ptr = 0
        w0_pad_buf: torch.Tensor | None = None
        w1_pad_buf: torch.Tensor | None = None
        if need_w_pad:
            w0_pad_buf = torch.empty((max_nc_pad, K_pad), dtype=torch.int8, device=x.device)
            w1_pad_buf = torch.empty((max_nc_pad, K_pad), dtype=torch.int8, device=x.device)
            w0_pad_ptr = w0_pad_buf.data_ptr()
            w1_pad_ptr = w1_pad_buf.data_ptr()

        rc = lib.fp_cublaslt_matmul_presplit(
            dev_idx,
            x.data_ptr(),
            x_dtype_code,
            x_limbs_buf.data_ptr(),
            w_lo.data_ptr(),
            w_hi.data_ptr(),
            w0_pad_ptr,
            w1_pad_ptr,
            c0_buf.data_ptr(),
            c1_buf.data_ptr(),
            lt_ws.data_ptr(),
            _LT_WORKSPACE_BYTES,
            bias_ptr,
            out.data_ptr(),
            M,
            N,
            K,
            K_pad,
            n_chunk_size,
            x_limbs,
            stream,
        )
        if rc == 0:
            return out
        if rc < 0:
            raise RuntimeError(f"fp_cublaslt_matmul_presplit failed with code {rc}")
        # rc == 1: cublasLt returned no algorithm for this shape -> fall through to exact dp4a path

    # Path 1: Decode / small-M (or cublasLt fallback) coalesced __dp4a path
    x_limbs_buf = torch.empty((x_limbs, M, K), dtype=torch.int8, device=x.device)
    rc = lib.fp_dp4a_matmul_presplit(
        dev_idx,
        x.data_ptr(),
        x_dtype_code,
        x_limbs_buf.data_ptr(),
        w_lo.data_ptr(),
        w_hi.data_ptr(),
        bias_ptr,
        out.data_ptr(),
        M,
        N,
        K,
        x_limbs,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"fp_dp4a_matmul_presplit failed with code {rc}")
    return out


def exact_matmul_cuda(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    x_limbs: int = 0,
    w_is_2limb: bool = False,
    force_path: int = 0,
) -> torch.Tensor | None:
    """Exact int64 matmul x @ w.T (+ bias) on CUDA via INT8->INT32.

    Returns None if the library is unavailable, if K > 65536, if values exceed exact limb bounds,
    or if a CUDA runtime error occurs (signalling the caller to fall back cleanly to FP64).

    When x_limbs in {2, 4} and w_is_2limb=True, skips device-to-host range checks for zero sync.
    """
    if not x.is_cuda or not w.is_cuda or x.device != w.device:
        return None
    if x.dim() != 2 or w.dim() != 2:
        return None
    if x.dtype not in _DTYPE_CODE or w.dtype not in _DTYPE_CODE:
        return None
    M, K = x.shape
    N, Kw = w.shape
    if K != Kw or K > MAX_EXACT_K:
        return None

    lib = get_library()
    if lib is None:
        return None

    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=torch.int64, device=x.device)
    if K == 0:
        if bias is not None:
            return bias.to(dtype=torch.int64, device=x.device).unsqueeze(0).expand(M, N).clone()
        return torch.zeros((M, N), dtype=torch.int64, device=x.device)

    if not w_is_2limb and w.dtype != torch.int8:
        w_min, w_max = torch.aminmax(w)
        if int(w_min) < TWO_LIMB_MIN or int(w_max) > TWO_LIMB_MAX:
            return None

    if x_limbs not in (2, 4):
        if x.dtype == torch.int8:
            x_limbs = 2
        else:
            x_min, x_max = torch.aminmax(x)
            xmin_i, xmax_i = int(x_min), int(x_max)
            if TWO_LIMB_MIN <= xmin_i and xmax_i <= TWO_LIMB_MAX:
                x_limbs = 2
            elif FOUR_LIMB_MIN <= xmin_i and xmax_i <= FOUR_LIMB_MAX:
                x_limbs = 4
            else:
                return None

    try:
        w_lo, w_hi = split_to_2limb(w)
        return exact_matmul_presplit(x, w_lo, w_hi, bias=bias, x_limbs=x_limbs, force_path=force_path)
    except RuntimeError as exc:
        logger.warning("INT8 CUDA matmul failed (%s); falling back to FP64.", exc)
        return None
