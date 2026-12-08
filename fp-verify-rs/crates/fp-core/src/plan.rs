//! Plan, key/entry/table sizing, proof-of-work, and hash-call accounting (`fp-core` Slice 4b).
//!
//! Aligned with:
//! - `FlashProve/blocks/numbers/setting.h` (`RoundKind`, `ErrorKind`, `CountSource`, `Scope`)
//! - `FlashProve/blocks/numbers/accounting.h` (exact round/query/planned-call/closeness/work counters)
//! - `FlashProve/blocks/frame/configure.h` (`ProofVerdict`, `TableColumns`)
//! - `FlashProve/blocks/iop/foldeq.h` (`IfTested`)
//! - `FlashProve/verifier/src/cp_verify.cpp` (`-plan id`, work-bit accounting, anchor-only `non_zk`)
//!
//! **Scope boundary (Slice 4b vs. Slice 4c):**
//! - **Slice 4b (here):** Pure integer, `#![no_std]`, zero-axiom Aeneas-lifted sizing and accounting
//!   for the committed weight table, key file (`ivk/key.bin`), leaf file (`ivk/leaf/<k>.bin`),
//!   proof-of-work bit schedules, exact planned BLAKE2b compression counts (`planned_round_hash_calls`),
//!   anchor-only (`non_zk 1`) vs. ZK leaf mode selection, and `ProofVerdict` / `IfTested` verdicts.
//! - **Transfers to Slice 4c:** Full multi-precision Johnson-radius / proximity-slack solver
//!   (`blocks/numbers/{real,codes,blocks}.h`) and the full per-layer / attention / head / MI IOP
//!   round schedules (`vf_layers_plan.inc`, `vf_attention_plan.inc`, `vf_head_plan.inc`,
//!   `prover/mi/plan_rounds.h::plan_mi`).

use crate::field::ceil_log2;
use crate::hash::{leaf_bytes, mode_calls, DIGEST_BYTES};
use crate::params::{Configured, Setting};

// ---- Protocol classification enums (blocks/numbers/setting.h) ----

/// Verifier message kind in a planned round (matches `blk::RoundKind`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum RoundKind {
    Empty,
    Algebraic,
    Epsilon,
    Seed,
    Positions,
    Bits,
    Seal,
    Record,
}

/// Soundness error kind of a planned round (matches `blk::ErrorKind`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ErrorKind {
    Field,
    Sample,
    Closeness,
    Query,
    Small,
    Zero,
}

/// Mutual-correlated-agreement bound source (matches `blk::CountSource`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum CountSource {
    Third,
    Johnson,
}

/// Scope at which a round's proof of work is paid (matches `blk::Scope`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Scope {
    Request,
    Shared,
    Once,
}

/// Verdict of verifying a key, entry, or proof file (matches `blk::ProofVerdict`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ProofVerdict {
    No,
    Yes,
    YesWithWork,
}

/// Conditional verdict when the anchor or leaf table was read without re-checking its proof
/// (matches `blk::IfTested`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum IfTested {
    No,
    YesIfTableTested,
    YesWithWorkIfTableTested,
}

#[inline(always)]
pub fn error_kind_index(k: ErrorKind) -> usize {
    match k {
        ErrorKind::Field => 0,
        ErrorKind::Sample => 1,
        ErrorKind::Closeness => 2,
        ErrorKind::Query => 3,
        ErrorKind::Small => 4,
        ErrorKind::Zero => 5,
    }
}

#[inline(always)]
pub fn scope_index(s: Scope) -> usize {
    match s {
        Scope::Request => 0,
        Scope::Shared => 1,
        Scope::Once => 2,
    }
}

#[inline(always)]
fn sat_mul_u32(a: u32, b: u32) -> u32 {
    match a.checked_mul(b) {
        Some(v) => v,
        None => u32::MAX,
    }
}

#[inline(always)]
fn sat_mul_u64(a: u64, b: u64) -> u64 {
    match a.checked_mul(b) {
        Some(v) => v,
        None => u64::MAX,
    }
}

/// Proof-of-work bits configured for `(error_kind, scope)` (`Setting::work_of`).
pub fn work_bits_for(setting: &Setting, kind: ErrorKind, scope: Scope) -> u32 {
    let row: [u32; 3] = match kind {
        ErrorKind::Field => setting.work[0],
        ErrorKind::Sample => setting.work[1],
        ErrorKind::Closeness => setting.work[2],
        ErrorKind::Query => setting.work[3],
        ErrorKind::Small => setting.work[4],
        ErrorKind::Zero => return 0,
    };
    match scope {
        Scope::Request => row[0],
        Scope::Shared => row[1],
        Scope::Once => row[2],
    }
}

/// Combine a boolean pass/fail with whether any round required proof-of-work to reach `sec`.
#[inline(always)]
pub fn verdict_from_check(passed: bool, needs_work: bool) -> ProofVerdict {
    if !passed {
        ProofVerdict::No
    } else if needs_work {
        ProofVerdict::YesWithWork
    } else {
        ProofVerdict::Yes
    }
}

/// Conditional verdict helper mirroring `check_entry_if_tested` / `check_proof_if_tested`.
#[inline(always)]
pub fn if_tested_from_verdict(v: ProofVerdict) -> IfTested {
    match v {
        ProofVerdict::No => IfTested::No,
        ProofVerdict::Yes => IfTested::YesIfTableTested,
        ProofVerdict::YesWithWork => IfTested::YesWithWorkIfTableTested,
    }
}

// ---- Exact integer round & hash-call accounting (blocks/numbers/accounting.h) ----

/// Integer descriptor of one planned round (or merged round group of `count` identical rounds).
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct PlanRoundSummary {
    pub kind: RoundKind,
    pub error_kind: ErrorKind,
    pub rests_on: CountSource,
    pub work_bits: u32,
    pub count: u64,
    pub message_bytes: u64,
    pub draw_e: u64,
    pub draw_positions: u64,
    pub draw_trits: u64,
    /// True iff this round meets `target` only with its `work_bits` counted.
    pub needs_work: bool,
    /// True iff this round meets `target` with its `work_bits` counted.
    pub holds: bool,
}

/// Exact planned BLAKE2b compression calls for one round descriptor
/// (mirrors `blocks/numbers/accounting.h` lines 161-162).
pub fn planned_round_hash_calls(setting: &Setting, r: &PlanRoundSummary) -> u64 {
    let block = setting.hash_block_bytes as u64;
    if block == 0 {
        return 0;
    }
    let words = sat_mul_u64(r.draw_e, setting.degree as u64)
        .saturating_add(r.draw_positions)
        .saturating_add(r.draw_trits.saturating_add(31) / 32);
    let free = if r.work_bits > 0 {
        0u64
    } else {
        setting.chain_free_words as u64
    };
    let msg_calls = r
        .message_bytes
        .saturating_add(setting.chain_extra_bytes as u64)
        .saturating_add(block - 1)
        / block;
    let draw_calls = if words > free {
        (words - free).saturating_add(7) / 8
    } else {
        0
    };
    sat_mul_u64(r.count, msg_calls.saturating_add(draw_calls))
}

/// Exact integer soundness & hash-call accounting summary (mirrors `blk::Accounting`).
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct AccountingSummary {
    pub target_bits: u32,
    pub digest_bits: u32,
    pub holds: bool,
    pub needs_work: bool,
    pub any_work: bool,
    pub rounds: u64,
    pub queries: u64,
    pub by_work: u64,
    pub closeness_third: u64,
    pub closeness_johnson: u64,
    pub max_work_bits: u32,
    pub planned_calls: u64,
}

/// Aggregate an exact integer `AccountingSummary` across a slice of planned rounds
/// plus `opening_hash_calls` for planned Merkle openings.
pub fn summarize_accounting(
    setting: &Setting,
    rounds: &[PlanRoundSummary],
    opening_hash_calls: u64,
) -> AccountingSummary {
    let mut out = AccountingSummary {
        target_bits: setting.target,
        digest_bits: sat_mul_u32(setting.digest_bytes, 8),
        holds: true,
        needs_work: false,
        any_work: setting.any_work(),
        rounds: 0,
        queries: 0,
        by_work: 0,
        closeness_third: 0,
        closeness_johnson: 0,
        max_work_bits: 0,
        planned_calls: opening_hash_calls,
    };
    let mut i: usize = 0;
    while i < rounds.len() {
        let r = &rounds[i];
        out.rounds = out.rounds.saturating_add(r.count);
        let is_empty = match r.kind {
            RoundKind::Empty => true,
            _ => false,
        };
        if !is_empty {
            out.queries = out.queries.saturating_add(r.count);
        }
        if !r.holds {
            out.holds = false;
        }
        if r.needs_work {
            out.needs_work = true;
            out.by_work = out.by_work.saturating_add(r.count);
        }
        if r.work_bits > out.max_work_bits {
            out.max_work_bits = r.work_bits;
        }
        let is_closeness = match r.error_kind {
            ErrorKind::Closeness => true,
            _ => false,
        };
        if is_closeness {
            match r.rests_on {
                CountSource::Third => {
                    out.closeness_third = out.closeness_third.saturating_add(r.count);
                }
                CountSource::Johnson => {
                    out.closeness_johnson = out.closeness_johnson.saturating_add(r.count);
                }
            }
        }
        out.planned_calls = out
            .planned_calls
            .saturating_add(planned_round_hash_calls(setting, r));
        i += 1;
    }
    out
}

// ---- Key, Entry, and Committed Table Plan Summary (Slice 4b) ----

/// Derived geometric & accounting plan for the committed table, key file, and leaf file.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct KeyTablePlan {
    pub sec_bits: u32,
    pub digest_bits: u32,
    pub non_zk: bool,
    /// `true` when `non_zk == true` and proof uses anchor-only mode (`entry == 0`, no leaf file).
    pub anchor_only_supported: bool,
    pub table_rows: u64,
    pub table_code_len: u64,
    pub table_data_entries: u64,
    pub table_random_tail: u64,
    pub table_hiding_positions: u64,
    pub table_plain_entries: u64,
    pub table_pad_entries: u64,
    pub table_cube_bits: u32,
    pub table_salt_bytes: u64,
    /// Number of field elements (`E`) in the table's stored record (`2^v * answers`).
    pub record_answers_count: u64,
    /// Exact byte length of `header (8B) | root (32B) | record (24 * 2^v * answers B)` in `key.bin` and `leaf/<k>.bin`.
    pub table_prefix_bytes: u64,
    /// Payload bytes of one column leaf in the table's Merkle tree (`8 * 2^v`).
    pub table_leaf_payload_bytes: u64,
    /// Total hashed bytes per leaf including 16-byte label, alignment padding, and salt.
    pub table_leaf_hashed_bytes: u64,
    /// BLAKE2b compression calls to hash one table column leaf.
    pub table_leaf_hash_calls: u64,
    /// Number of chains in `key.bin` (3: one-time, shared, second) and `leaf/<k>.bin` (1: LINK).
    pub key_chain_count: u32,
    pub entry_chain_count: u32,
    pub key_head_words: u32,
    pub entry_head_words: u32,
    pub proof_head_words: u32,
    pub key_binding_depth: u32,
    pub proof_binding_depth: u32,
    /// Proof-of-work bits for position draws: `[request (POW), shared (POWS), committer (POWC)]`.
    pub work_positions: [u32; 3],
    /// Conservative lower bound on soundness bits without work (`sec - max(work)`).
    pub min_bits_without_work: u32,
    pub any_work: bool,
    pub two_codes_split: bool,
}

/// Compute the deterministic `KeyTablePlan` from a validated `Configured`.
pub fn build_key_table_plan(cfg: &Configured) -> KeyTablePlan {
    let t = &cfg.table;
    let s = &cfg.setting;
    let rows = t.rows();
    let rec_answers = sat_mul_u64(rows, t.answers as u64);
    let prefix_bytes = 8u64
        .saturating_add(DIGEST_BYTES as u64)
        .saturating_add(sat_mul_u64(rec_answers, s.e_bytes as u64));
    let leaf_payload = sat_mul_u64(rows, s.f_bytes as u64);
    let leaf_hashed = leaf_bytes(rows, t.salt_bytes);
    let leaf_calls = mode_calls(leaf_hashed.saturating_sub(s.label_bytes as u64));

    let mut max_work: u32 = 0;
    let mut k: usize = 0;
    while k < 5 {
        let mut sc: usize = 0;
        while sc < 3 {
            if s.work[k][sc] > max_work {
                max_work = s.work[k][sc];
            }
            sc += 1;
        }
        k += 1;
    }

    KeyTablePlan {
        sec_bits: s.target,
        digest_bits: sat_mul_u32(s.digest_bytes, 8),
        non_zk: s.non_zk,
        anchor_only_supported: s.non_zk,
        table_rows: rows,
        table_code_len: t.code.n(),
        table_data_entries: t.code.ell,
        table_random_tail: t.code.r,
        table_hiding_positions: if s.non_zk { 0 } else { t.code.r },
        table_plain_entries: t.plain(),
        table_pad_entries: t.pads(),
        table_cube_bits: t.cube_bits(),
        table_salt_bytes: t.salt_bytes,
        record_answers_count: rec_answers,
        table_prefix_bytes: prefix_bytes,
        table_leaf_payload_bytes: leaf_payload,
        table_leaf_hashed_bytes: leaf_hashed,
        table_leaf_hash_calls: leaf_calls,
        key_chain_count: 3,
        entry_chain_count: 1,
        key_head_words: 2,
        entry_head_words: 2,
        proof_head_words: 3,
        key_binding_depth: 0,
        proof_binding_depth: ceil_log2(cfg.parameters.slots),
        work_positions: s.work[3],
        min_bits_without_work: s.target.saturating_sub(max_work),
        any_work: s.any_work(),
        two_codes_split: cfg.two_codes_split,
    }
}

/// Check whether `asked_bits` is satisfied by the configuration's security target (`sec >= asked_bits`)
/// and within the 128-bit half-digest cap (`DIGEST_HALF_BITS`).
pub fn check_requested_security_bits(cfg: &Configured, asked_bits: u32) -> bool {
    let half_digest = sat_mul_u32(cfg.setting.digest_bytes, 4);
    asked_bits <= half_digest && cfg.setting.target >= asked_bits
}
