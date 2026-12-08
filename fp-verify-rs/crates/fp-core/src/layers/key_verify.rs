//! Full cryptographic verification of `ivk/key.bin` (`verify_key_file`) and
//! `ivk/leaf/<k>.bin` (`verify_entry_file`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/frame/check_key.h` (`check_key_under`)
//! - `FlashProve/blocks/frame/check_entry.h` (`check_entry_under`)
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::VerifierSession;
use crate::configure::{
    bind_key_one_time_chain, bind_lin_second_chain, bind_lin_shared_chain, KeyAndEntryConfigured,
    OracleNotice,
};
use crate::hash::Digest;
use crate::iop::context::{send_verify, AnswersRound, PlannedChannel, VerifierContext};
use crate::iop::table_verify::{
    lin_second_tests_verify, lin_second_verify, lin_shared_tests_verify, lin_shared_verify,
    link_verify, member_first_verify, wf_verify, LinFirst, LinShared,
};
use crate::key_stage::{
    compute_commitment_id, read_entry_table_unproved, read_key_table_unproved,
    verify_key_binding_place, IndexKey, LIN_LABEL_SECOND, LIN_LABEL_SHARED,
};
use crate::reader::SliceReader;

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum KeyVerifyError {
    InvalidConfig,
    NonZkNotAllowed,
    HeaderOrRecordFailed,
    CommitmentIdMismatch,
    OneTimeChainFailed,
    BindingPlaceFailed,
    SharedChainFailed,
    SecondChainFailed,
    SessionRefused,
    EntryLinkFailed,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct VerifiedKey {
    pub anchor: IndexKey,
    pub commitment_id: Digest,
}

fn verify_key_one_time_chain(
    cfg: &KeyAndEntryConfigured,
    anchor: &IndexKey,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(VerifierContext, LinFirst, Digest)> {
    let binder = bind_key_one_time_chain(&cfg.key_one_time, &cfg.key_fixed, anchor);
    let fq = try_opt!(binder.to_first_query());
    let ch = try_opt!(PlannedChannel::start(
        cfg.key_one_time.clone(),
        fq,
        cfg.key_fixed.configuration,
        r,
        session,
    ));
    let mut v = try_opt!(VerifierContext::new(cfg.key_fixed.codes.clone(), ch));
    let mut notices: Vec<OracleNotice> = Vec::new();
    notices.push(cfg.key_fixed.index_masks);
    let ids = try_opt!(send_verify(&mut v, &notices, AnswersRound::Own, r));
    let pending = try_opt!(wf_verify(
        &mut v,
        &cfg.key_fixed.ranges,
        &cfg.key_fixed.lin,
        ids[0],
        r,
        session,
    ));
    let first = try_opt!(member_first_verify(
        &mut v,
        &cfg.key_fixed.lin,
        ids[0],
        &pending,
        r,
    ));
    let seal = try_opt!(v.ch.seal(r));
    if !v.ch.finish(r, session, false) {
        return None;
    }
    Some((v, first, seal))
}

fn verify_key_shared_chain(
    cfg: &KeyAndEntryConfigured,
    anchor: &IndexKey,
    binding_root: Digest,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(VerifierContext, LinShared, Digest)> {
    let binder = bind_lin_shared_chain(
        LIN_LABEL_SHARED,
        &cfg.key_shared,
        cfg.key_fixed.configuration,
        &cfg.key_fixed.codes,
        &cfg.key_fixed.lin,
        anchor,
        binding_root,
    );
    let fq = try_opt!(binder.to_first_query());
    let ch = try_opt!(PlannedChannel::start(
        cfg.key_shared.clone(),
        fq,
        cfg.key_fixed.configuration,
        r,
        session,
    ));
    let mut v = try_opt!(VerifierContext::new(cfg.key_fixed.codes.clone(), ch));
    let shared = try_opt!(lin_shared_verify(&mut v, &cfg.key_fixed.lin, anchor, r, session));
    if !lin_shared_tests_verify(&mut v, &cfg.key_fixed.lin, &shared, r, session) {
        return None;
    }
    let seal = try_opt!(v.ch.seal(r));
    if !v.ch.finish(r, session, false) || !v.st.require_all_tested() {
        return None;
    }
    Some((v, shared, seal))
}

fn verify_key_second_chain(
    cfg: &KeyAndEntryConfigured,
    first_v: VerifierContext,
    first: &LinFirst,
    first_seal: Digest,
    shared_v: &VerifierContext,
    shared: &LinShared,
    shared_seal: Digest,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    let binder = bind_lin_second_chain(
        LIN_LABEL_SECOND,
        &cfg.key_second,
        cfg.key_fixed.configuration,
        first_seal,
        shared_seal,
    );
    let fq = match binder.to_first_query() {
        Some(q) => q,
        None => {
            r.refuse();
            return false;
        }
    };
    let ch = match PlannedChannel::start(
        cfg.key_second.clone(),
        fq,
        cfg.key_fixed.configuration,
        r,
        session,
    ) {
        Some(c) => c,
        None => return false,
    };
    let mut v = match VerifierContext::go_on(first_v, ch) {
        Some(vc) => vc,
        None => {
            r.refuse();
            return false;
        }
    };
    let second = match lin_second_verify(&mut v, &cfg.key_fixed.lin, first, shared_v, shared, r) {
        Some(s) => s,
        None => return false,
    };
    if !lin_second_tests_verify(&mut v, &cfg.key_fixed.lin, first, second, r, session) {
        return false;
    }
    if !v.ch.finish(r, session, true) {
        return false;
    }
    v.st.require_all_tested()
}

/// Full cryptographic verification of `ivk/key.bin` (one-time WF+BATT+LIN_first chain,
/// 1-leaf binding place, LIN_shared chain, LIN_second chain, exact EOF & session check).
pub fn verify_key_file(
    cfg: &KeyAndEntryConfigured,
    key_bytes: &[u8],
    expected_id: Option<Digest>,
    allow_non_zk: bool,
) -> Result<VerifiedKey, KeyVerifyError> {
    if cfg.key_fixed.lin.fold.index.non_zk && !allow_non_zk {
        return Err(KeyVerifyError::NonZkNotAllowed);
    }
    let mut r = SliceReader::new(key_bytes);
    let anchor = match read_key_table_unproved(
        &cfg.key_fixed.lin.fold.index,
        cfg.key_fixed.configuration,
        &mut r,
    ) {
        Ok(k) => k,
        Err(_) => return Err(KeyVerifyError::HeaderOrRecordFailed),
    };
    let commitment_id = match compute_commitment_id(&anchor) {
        Ok(d) => d,
        Err(_) => return Err(KeyVerifyError::HeaderOrRecordFailed),
    };
    if let Some(exp) = expected_id {
        if !commitment_id.eq_digest(&exp) {
            return Err(KeyVerifyError::CommitmentIdMismatch);
        }
    }
    let mut session = VerifierSession::new();
    let (first_v, first, first_seal) = match verify_key_one_time_chain(cfg, &anchor, &mut r, &mut session) {
        Some(t) => t,
        None => return Err(KeyVerifyError::OneTimeChainFailed),
    };
    let binding_root = match verify_key_binding_place(
        &mut r,
        &cfg.key_fixed.binding,
        cfg.key_fixed.configuration,
        first_seal,
    ) {
        Ok(br) => br,
        Err(_) => return Err(KeyVerifyError::BindingPlaceFailed),
    };
    let (shared_v, shared, shared_seal) =
        match verify_key_shared_chain(cfg, &anchor, binding_root.digest, &mut r, &mut session) {
            Some(t) => t,
            None => return Err(KeyVerifyError::SharedChainFailed),
        };
    if !verify_key_second_chain(
        cfg,
        first_v,
        &first,
        first_seal,
        &shared_v,
        &shared,
        shared_seal,
        &mut r,
        &mut session,
    ) {
        return Err(KeyVerifyError::SecondChainFailed);
    }
    if !session.accepted() {
        return Err(KeyVerifyError::SessionRefused);
    }
    Ok(VerifiedKey {
        anchor,
        commitment_id,
    })
}

/// Full cryptographic verification of `ivk/leaf/<k>.bin` (`CPEN` header + `LINK` proof against `anchor`).
pub fn verify_entry_file(
    cfg: &KeyAndEntryConfigured,
    anchor: &IndexKey,
    entry_bytes: &[u8],
    allow_non_zk: bool,
) -> Result<IndexKey, KeyVerifyError> {
    if cfg.entry_fixed.link.table.non_zk && !allow_non_zk {
        return Err(KeyVerifyError::NonZkNotAllowed);
    }
    let mut r = SliceReader::new(entry_bytes);
    let further = match read_entry_table_unproved(
        &cfg.entry_fixed.link.table,
        cfg.entry_fixed.configuration,
        &mut r,
    ) {
        Ok(k) => k,
        Err(_) => return Err(KeyVerifyError::HeaderOrRecordFailed),
    };
    let mut session = VerifierSession::new();
    if !link_verify(
        &cfg.entry_plan,
        &cfg.entry_fixed,
        anchor,
        &further,
        &mut r,
        &mut session,
    ) {
        return Err(KeyVerifyError::EntryLinkFailed);
    }
    if !session.accepted() {
        return Err(KeyVerifyError::SessionRefused);
    }
    Ok(further)
}
