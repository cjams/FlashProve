//! Deterministic IEEE-754 `f64` public lookup table generator matching C++ `cp_verify.cpp`
//! and `vf_attention_shape.h` bit-for-bit.
//!
//! Kept outside `fp-core` so `fp-core` stays 100% `#![no_std]` integer-only and Aeneas-lifted
//! with zero floating-point operations. Inside `fp-core`, `compute_public_table_digests`
//! hashes all generated tables and verifies them against `policy.txt`'s `table_digests`!

#![forbid(unsafe_code)]

use fp_core::layers::model::{ModelHdr, PublicTables};
use fp_core::params::{parse_model_policy, parse_parameters, ModelPolicy};

const SMAXTOP: i32 = 4095;

fn sigmoid_table_entry(t: i32) -> i32 {
    let z = ((t - 32768) as f64) / 256.0;
    16 * (4096.0 / (1.0 + (-z).exp())).round() as i32
}

fn gate_table_entry(t: i32, eg: u32, smax: i32) -> i32 {
    let top: i32 = 64i32 << eg;
    let mut c = t - 32768;
    if c < -top {
        c = -top;
    }
    if c > top - 1 {
        c = top - 1;
    }
    let scale = (1u32 << eg) as f64;
    let z = (c as f64) / scale;
    let v = (64.0 * (z / (1.0 + (-z).exp()))).round();
    if v < -(smax as f64) {
        -smax
    } else if v > (smax as f64) {
        smax
    } else {
        v as i32
    }
}

fn sigmoid_clamp_table_entry(t: i32, gcl: bool) -> i32 {
    if !gcl {
        return sigmoid_table_entry(t);
    }
    if t < 32768 {
        return sigmoid_table_entry(t + 16384);
    }
    let c = t - 49152;
    let clamped = if c < -127 {
        -127
    } else if c > 127 {
        127
    } else {
        c
    };
    clamped + 128
}

/// Build the 4 public arithmetic lookup tables (`silu`, `sig`, `rope_cos`/`rope_sin`, `texp`)
/// directly from `policy.txt`.
pub fn build_public_tables_from_policy(policy_bytes: &[u8]) -> Result<PublicTables, String> {
    let params = parse_parameters(policy_bytes)
        .map_err(|e| format!("failed to parse parameters: {:?}", e))?;
    let mp = parse_model_policy(policy_bytes, &params)
        .map_err(|e| format!("failed to parse model policy: {:?}", e))?;
    let h = ModelHdr::from_policy(&params, &mp)
        .ok_or_else(|| "invalid model header in policy.txt".to_string())?;
    build_public_tables(&h, &mp)
}

pub fn build_public_tables(h: &ModelHdr, mp: &ModelPolicy) -> Result<PublicTables, String> {
    let eg = if mp.eg_seen { mp.eg } else { 8 };
    let smax = if mp.smax_seen { mp.smax as i32 } else { SMAXTOP };
    if eg > 16 {
        return Err("eg out of range".to_string());
    }
    if h.lt > 16
        || h.dh < 2
        || h.dh > (1u64 << 16)
        || (h.dh & (h.dh - 1)) != 0
        || h.h_heads == 0
        || h.h_heads.checked_mul(h.dh) != Some(h.d)
        || h.theta0 == 0
        || h.cs > 30
    {
        return Err("invalid RoPE parameters".to_string());
    }
    if h.sx < 1 || h.sx > 14 || h.rx < 1 || h.rx > 12 {
        return Err("invalid softmax parameters".to_string());
    }

    let mut silu = Vec::with_capacity(65536);
    for t in 0..65536i32 {
        silu.push(gate_table_entry(t, eg, smax));
    }

    let mut sig = Vec::new();
    if h.ne > 0 {
        sig.reserve(65536);
        for t in 0..65536i32 {
            sig.push(sigmoid_clamp_table_entry(t, mp.gcl));
        }
    }

    let t_len = 1u64 << h.lt;
    let half_dh = h.dh / 2;
    let rope_scale = (1u64 << h.cs) as f64;
    let theta0_f = h.theta0 as f64;
    let dh_f = h.dh as f64;
    let total_rope = (t_len as usize)
        .checked_mul(half_dh as usize)
        .ok_or_else(|| "RoPE table size overflow".to_string())?;
    if total_rope > 64 * 1024 * 1024 {
        return Err("RoPE table exceeds maximum allowed size".to_string());
    }
    let mut rope_cos = Vec::with_capacity(total_rope);
    let mut rope_sin = Vec::with_capacity(total_rope);
    for t in 0..t_len {
        let tf = t as f64;
        for i in 0..half_dh {
            let ang = tf * theta0_f.powf(-2.0 * (i as f64) / dh_f);
            rope_cos.push((rope_scale * ang.cos()).round() as i64);
            rope_sin.push((rope_scale * ang.sin()).round() as i64);
        }
    }

    let s_scale = (1u64 << h.sx) as f64;
    let rx_scale = (1u64 << h.rx) as f64;
    let mut texp = Vec::new();
    for u in 0u64..=((1u64 << 20) + 1) {
        if u > (1u64 << 20) {
            return Err("texp table exceeded 2^20 entries".to_string());
        }
        let v = (s_scale * (-(u as f64) / rx_scale).exp()).round_ties_even();
        if v == 0.0 {
            break;
        }
        texp.push(v as u64);
    }

    Ok(PublicTables {
        silu,
        sig,
        rope_cos,
        rope_sin,
        texp,
    })
}
