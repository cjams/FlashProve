//! Fiat-Shamir hash chain (`Chain`), challenge derivation (`draw_f`, `draw_e`,
//! `draw_e_nonzero`, `draw_position`, `draw_trits`), proof-of-work grinding check,
//! `record_seeds`, `PublicWriter` / `parameters_digest`, `VerifierTranscript`, and `VerifierSession`.
//!
//! Bit-for-bit aligned with `FlashProve/blocks/chain/{chain.h,public.h,rounds.h,session.h}`.

use alloc::vec::Vec;
use crate::field::{one_e, zero_e, GoldilocksE, GoldilocksF};
use crate::hash::{
    chain_block, chain_call, run_value, work_test, ChainCall, ChainPrefix, Digest, Domain, Hasher,
    Tag, CHAIN_WORK_WORD,
};
use crate::reader::SliceReader;
use crate::tree::{PositionList, TreeValues};

/// Rejection-sampling caps (matches `blk::DRAW_TRIES`, `blk::NONZERO_TRIES` in `blocks/base.h`).
pub const DRAW_TRIES: u32 = 6;
pub const NONZERO_TRIES: u32 = 2;

/// Reserved label for committed-table record seeds (`blk::LABEL_RECORD`).
pub const LABEL_RECORD: u64 = 1u64 << 32;

/// Format version word `"H821"` (`blk::SERVED_VERSION`: format 8, Goldilocks = 2, BLAKE2b = 1).
pub const SERVED_VERSION: u32 =
    (b'H' as u32) | ((b'8' as u32) << 8) | ((b'2' as u32) << 16) | ((b'1' as u32) << 24);

/// Kind of verifier message in a Fiat-Shamir round (matches `blk::ChainKind`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ChainKind {
    Algebraic,
    Epsilon,
    Seed,
    Positions,
    Bits,
    Seal,
    Empty,
}

#[inline(always)]
pub fn chain_kind_to_u64(k: ChainKind) -> u64 {
    match k {
        ChainKind::Algebraic => 1,
        ChainKind::Epsilon => 2,
        ChainKind::Seed => 3,
        ChainKind::Positions => 4,
        ChainKind::Bits => 5,
        ChainKind::Seal => 6,
        ChainKind::Empty => 7,
    }
}

/// First query initializing a Fiat-Shamir chain (matches `blk::FirstQuery`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FirstQuery {
    pub label: u64,
    pub parameters: Digest,
    pub statement: Vec<u8>,
    pub record: Vec<u8>,
    pub salted: bool,
    pub salt_in_proof: bool,
    pub salt: Digest,
}

/// Run value `H(RUN, label; parameters, salt)` of a salted first query (`blk::first_query_run`).
pub fn first_query_run(q: &FirstQuery) -> Option<Digest> {
    run_value(q.label, q.parameters, q.salt)
}

/// Fiat-Shamir hash chain state (matches `blk::ChainT<Blake2bF>`).
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Chain {
    pub rho: Digest,
    pub rounds: u64,
    pub label: u64,
    pub query: ChainPrefix,
    pub nonce: u64,
    pub call: u64,
    pub word: [u64; 8],
    pub next: usize,
    pub have: usize,
    pub shut: bool,
}

impl Chain {
    /// Initialize a chain from its `FirstQuery` (matches `ChainT::ChainT(const FirstQuery &)`).
    pub fn from_first_query(q: &FirstQuery) -> Option<Self> {
        if (q.label >> 48) != 0 {
            return None;
        }
        let tag = try_opt!(Tag::plain(Domain::ChainStart, 0));
        let mut h = try_opt!(Hasher::new(tag, q.label));
        if !h.push_digest(q.parameters) {
            return None;
        }
        if !h.push_u64(q.statement.len() as u64) {
            return None;
        }
        if !h.push_bytes(&q.statement) {
            return None;
        }
        if !h.push_u64(q.record.len() as u64) {
            return None;
        }
        if !h.push_bytes(&q.record) {
            return None;
        }
        let salted_word: u64 = if q.salted { 1 } else { 0 };
        if !h.push_u64(salted_word) {
            return None;
        }
        if q.salted {
            let rv = try_opt!(first_query_run(q));
            if !h.push_digest(rv) {
                return None;
            }
        }
        let rho = try_opt!(h.finish());
        Some(Chain {
            rho,
            rounds: 0,
            label: q.label,
            query: ChainPrefix::zero(),
            nonce: 0,
            call: 0,
            word: [0u64; 8],
            next: 0,
            have: 0,
            shut: false,
        })
    }

    /// Begin absorbing the next round's prover message (matches `ChainT::message`).
    pub fn start_message(&self) -> Option<Hasher> {
        let tag = try_opt!(Tag::plain(Domain::ChainQuery, self.label));
        Hasher::with_start(tag, self.rounds.wrapping_add(1), self.rho)
    }

    /// Append `(kind | work_bits << 8)` and hand over `ChainPrefix` (matches `ChainT::prefix`).
    pub fn finish_prefix(
        msg: &mut Hasher,
        kind: ChainKind,
        work_bits: u32,
    ) -> Option<ChainPrefix> {
        if work_bits >= 256 {
            return None;
        }
        let last_word = chain_kind_to_u64(kind) | ((work_bits as u64) << 8);
        if !msg.push_u64(last_word) {
            return None;
        }
        msg.before_nonce()
    }

    /// Check proof of work on call 0 of a query (matches `ChainT::has_work`).
    pub fn has_work(first: &ChainCall, work_bits: u32) -> Option<bool> {
        work_test(first.w[CHAIN_WORK_WORD], work_bits)
    }

    /// Execute one round step with `nonce` and `work_bits` (matches `ChainT::step`).
    /// Returns `Some(false)` (leaving chain unchanged) if the PoW test fails; `None` on invalid args.
    pub fn step(&mut self, prefix: ChainPrefix, nonce: u64, work_bits: u32) -> Option<bool> {
        if work_bits > 64 {
            return None;
        }
        if work_bits == 0 && nonce != 0 {
            return None;
        }
        let first = try_opt!(chain_call(&prefix, nonce, 0));
        let ok = try_opt!(Self::has_work(&first, work_bits));
        if !ok {
            return Some(false);
        }
        let rho_half: usize = if work_bits > 0 { 1 } else { 0 };
        self.rho = chain_block(&first, rho_half);
        self.rounds = self.rounds.wrapping_add(1);
        self.query = prefix;
        self.nonce = nonce;
        self.call = 1;
        self.next = 0;
        self.shut = false;
        if work_bits == 0 {
            self.word[0] = first.w[4];
            self.word[1] = first.w[5];
            self.word[2] = first.w[6];
            self.word[3] = first.w[7];
            self.have = 4;
        } else {
            self.have = 0;
        }
        Some(true)
    }

    /// Close a round with `work_bits = 0, nonce = 0` (matches `ChainT::close`).
    pub fn close(&mut self, msg: &mut Hasher, kind: ChainKind) -> Option<()> {
        let p = try_opt!(Self::finish_prefix(msg, kind, 0));
        let ok = try_opt!(self.step(p, 0, 0));
        if ok {
            Some(())
        } else {
            None
        }
    }

    /// Run a complete round with payload `bytes` (length must be a multiple of 8), `kind`, `nonce`, and `work_bits`.
    pub fn round_bytes(
        &mut self,
        payload: &[u8],
        kind: ChainKind,
        nonce: u64,
        work_bits: u32,
    ) -> Option<bool> {
        let mut msg = try_opt!(self.start_message());
        if !msg.push_bytes(payload) {
            return None;
        }
        let prefix = try_opt!(Self::finish_prefix(&mut msg, kind, work_bits));
        self.step(prefix, nonce, work_bits)
    }

    /// Run an empty-message round with no proof of work.
    pub fn round_empty(&mut self, kind: ChainKind) -> Option<()> {
        let mut msg = try_opt!(self.start_message());
        self.close(&mut msg, kind)
    }

    /// End the current verifier message (matches `ChainT::shut`).
    pub fn shut_draws(&mut self) {
        self.next = 0;
        self.have = 0;
        self.shut = true;
    }

    /// Draw the next 64-bit word from the current round's answer stream (matches `ChainT::next_word`).
    pub fn next_word(&mut self) -> Option<u64> {
        if self.rounds == 0 || self.shut {
            return None;
        }
        if self.next == self.have {
            let c = try_opt!(chain_call(&self.query, self.nonce, self.call));
            self.call = self.call.wrapping_add(1);
            let mut i: usize = 0;
            while i < 8 {
                self.word[i] = c.w[i];
                i += 1;
            }
            self.next = 0;
            self.have = 8;
        }
        let w = self.word[self.next];
        self.next += 1;
        Some(w)
    }

    /// Rejection-sample an element of `F` with cap `DRAW_TRIES = 6` (matches `ChainT::draw_F`).
    pub fn draw_f(&mut self) -> Option<GoldilocksF> {
        let mut t: u32 = 0;
        while t < DRAW_TRIES {
            let w = try_opt!(self.next_word());
            match GoldilocksF::from_word(w) {
                Some(x) => return Some(x),
                None => {}
            }
            t += 1;
        }
        Some(GoldilocksF::zero())
    }

    /// Draw an element of `E` as three draws of `F` (matches `ChainT::draw_E`).
    pub fn draw_e(&mut self) -> Option<GoldilocksE> {
        let c0 = try_opt!(self.draw_f());
        let c1 = try_opt!(self.draw_f());
        let c2 = try_opt!(self.draw_f());
        Some(GoldilocksE([c0.0, c1.0, c2.0]))
    }

    /// Draw a nonzero element of `E` with cap `NONZERO_TRIES = 2` (matches `ChainT::draw_E_nonzero`).
    pub fn draw_e_nonzero(&mut self) -> Option<GoldilocksE> {
        let mut t: u32 = 0;
        while t < NONZERO_TRIES {
            let x = try_opt!(self.draw_e());
            if !x.is_zero() {
                return Some(x);
            }
            t += 1;
        }
        Some(one_e())
    }

    /// Draw one position in `[0, 2^log_n)` (matches `ChainT::draw_position`).
    pub fn draw_position(&mut self, log_n: u32) -> Option<u64> {
        if log_n >= 64 {
            return None;
        }
        let w = try_opt!(self.next_word());
        Some(w & ((1u64 << log_n) - 1))
    }

    /// Draw `count` positions in `[0, 2^log_n)` and build a sorted unique `PositionList`.
    pub fn draw_positions(&mut self, count: usize, log_n: u32) -> Option<PositionList> {
        if count == 0 || log_n >= 64 {
            return None;
        }
        let mut draws: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < count {
            let p = try_opt!(self.draw_position(log_n));
            draws.push(p);
            i += 1;
        }
        PositionList::from_draws(draws, log_n)
    }

    /// Draw `n` trits in `{-1, 0, 1}` with `Pr[0]=1/2, Pr[1]=Pr[-1]=1/4` (matches `BitsDraw::trits`).
    pub fn draw_trits(&mut self, n: usize) -> Option<Vec<i8>> {
        let mut out: Vec<i8> = Vec::new();
        let mut i: usize = 0;
        while i < n {
            let mut w = try_opt!(self.next_word());
            let mut j: usize = 0;
            while j < 32 && i + j < n {
                let b0 = (w & 1) as i8;
                let neg = ((w & (w << 1)) & 2) as i8;
                out.push(b0 - neg);
                w >>= 2;
                j += 1;
            }
            i += j;
        }
        Some(out)
    }

    /// Draw a 32-byte seal digest from the current round's answer stream (matches `Rounds::seal`).
    pub fn draw_seal(&mut self) -> Option<Digest> {
        let mut dw: [u32; 8] = [0u32; 8];
        let mut i: usize = 0;
        while i < 4 {
            let w = try_opt!(self.next_word());
            dw[2 * i] = w as u32;
            dw[2 * i + 1] = (w >> 32) as u32;
            i += 1;
        }
        Some(Digest { w: dw })
    }
}

/// Out-of-domain sample seed `(z, beta)` with `beta != 0` (matches `blk::SampleSeed`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct SampleSeed {
    pub z: Vec<GoldilocksE>,
    pub beta: GoldilocksE,
}

fn draw_sample_seed(c: &mut Chain, variables: usize) -> Option<SampleSeed> {
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut v: usize = 0;
    let mut ok = true;
    while v < variables && ok {
        match c.draw_e() {
            Some(elem) => z.push(elem),
            None => ok = false,
        }
        v += 1;
    }
    if !ok {
        return None;
    }
    let beta = try_opt!(c.draw_e_nonzero());
    Some(SampleSeed { z, beta })
}

/// Deterministic record seeds for a committed table (matches `blk::record_seeds`).
pub fn record_seeds(
    commitment: &[u8],
    variables: usize,
    answers: usize,
) -> Option<Vec<SampleSeed>> {
    let mut stmt: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < commitment.len() {
        stmt.push(commitment[i]);
        i += 1;
    }
    let fq = FirstQuery {
        label: LABEL_RECORD,
        parameters: Digest::zero(),
        statement: stmt,
        record: Vec::new(),
        salted: false,
        salt_in_proof: false,
        salt: Digest::zero(),
    };
    let mut c = try_opt!(Chain::from_first_query(&fq));
    try_opt!(c.round_empty(ChainKind::Seed));
    let mut seeds: Vec<SampleSeed> = Vec::new();
    let mut a: usize = 0;
    let mut ok = true;
    while a < answers && ok {
        match draw_sample_seed(&mut c, variables) {
            Some(s) => seeds.push(s),
            None => ok = false,
        }
        a += 1;
    }
    if ok {
        Some(seeds)
    } else {
        None
    }
}

// ---- Public-input serializer & parameters digest (blocks/chain/public.h) ----

/// Pure byte writer for canonical `public_bytes` serialization (matches `blk::Writer`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct PublicWriter {
    pub buf: Vec<u8>,
}

impl PublicWriter {
    pub fn new() -> Self {
        PublicWriter { buf: Vec::new() }
    }

    pub fn put_bytes(&mut self, data: &[u8]) {
        let mut i: usize = 0;
        while i < data.len() {
            self.buf.push(data[i]);
            i += 1;
        }
    }

    pub fn put_u64(&mut self, x: u64) {
        let b: [u8; 8] = [
            (x & 0xFF) as u8,
            ((x >> 8) & 0xFF) as u8,
            ((x >> 16) & 0xFF) as u8,
            ((x >> 24) & 0xFF) as u8,
            ((x >> 32) & 0xFF) as u8,
            ((x >> 40) & 0xFF) as u8,
            ((x >> 48) & 0xFF) as u8,
            ((x >> 56) & 0xFF) as u8,
        ];
        self.put_bytes(&b);
    }

    pub fn put_f(&mut self, x: GoldilocksF) {
        let b = x.to_bytes();
        self.put_bytes(&b);
    }

    pub fn put_e(&mut self, x: GoldilocksE) {
        let b = x.to_bytes();
        self.put_bytes(&b);
    }

    pub fn put_digest(&mut self, d: Digest) {
        let b = d.to_bytes();
        self.put_bytes(&b);
    }

    pub fn put_len_prefixed_bytes(&mut self, data: &[u8]) {
        self.put_u64(data.len() as u64);
        self.put_bytes(data);
    }

    /// Append a named item `(len(name) || name || len(value_bytes) || value_bytes)` (matches `Binder::item`).
    pub fn put_named_item(&mut self, name: &[u8], value_bytes: &[u8]) {
        self.put_len_prefixed_bytes(name);
        self.put_len_prefixed_bytes(value_bytes);
    }
}

/// Parameters digest `H(PARAMETERS, index = 1; param_bytes)` (matches `Binder::parameters_digest`).
pub fn parameters_digest(param_bytes: &[u8]) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Parameters, 0));
    let mut h = try_opt!(Hasher::new(tag, 1));
    if !h.push_bytes(param_bytes) {
        return None;
    }
    h.finish()
}

// ---- VerifierSession & VerifierTranscript (blocks/chain/session.h & rounds.h) ----

/// Per-root `TreeValues` entry inside a `VerifierSession`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct SessionRootRecord {
    pub root: Digest,
    pub values: TreeValues,
}

/// Session state shared across all chains of a single file verification (matches `blk::VerifierSession`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct VerifierSession {
    pub records: Vec<SessionRootRecord>,
    pub chains_started: usize,
    pub chains_ended: usize,
    pub refused: bool,
}

impl VerifierSession {
    pub fn new() -> Self {
        VerifierSession {
            records: Vec::new(),
            chains_started: 0,
            chains_ended: 0,
            refused: false,
        }
    }

    /// Find or create the index of `root`'s `TreeValues` record in `self.records`.
    pub fn record_index(&mut self, root: Digest) -> usize {
        let mut i: usize = 0;
        while i < self.records.len() {
            if self.records[i].root.eq_digest(&root) {
                return i;
            }
            i += 1;
        }
        let idx = self.records.len();
        self.records.push(SessionRootRecord {
            root,
            values: TreeValues::new(),
        });
        idx
    }

    pub fn note_chain_start(&mut self) {
        self.chains_started = self.chains_started.saturating_add(1);
    }

    pub fn note_chain_end(&mut self, chain_ok: bool) {
        if !chain_ok {
            self.refused = true;
        }
        self.chains_ended = self.chains_ended.saturating_add(1);
    }

    /// Verdict of the session (`VerifierSession::accepted`): true iff at least one chain ran,
    /// none refused, and every started chain reached its end.
    pub fn accepted(&self) -> bool {
        self.chains_started > 0 && !self.refused && self.chains_ended == self.chains_started
    }
}

/// Verifier-side Fiat-Shamir transcript channel (pure Aeneas-friendly counterpart of `VerifierRounds`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct VerifierTranscript {
    pub chain: Chain,
    pub message: Vec<u8>,
    pub configuration: Digest,
    pub has_run: bool,
    pub run: Digest,
    pub nonce_bytes: usize,
    pub rejected: bool,
    pub sealed: bool,
}

fn read_chain_salt(
    r: &mut SliceReader<'_>,
    from_proof: bool,
    fallback: Digest,
) -> (Digest, bool) {
    if !from_proof {
        return (fallback, false);
    }
    match r.read_digest_words() {
        Some(w) => (Digest { w }, false),
        None => (Digest::zero(), true),
    }
}

impl VerifierTranscript {
    /// Start a verifier transcript from a `FirstQuery` template, reading the 32-byte chain salt
    /// from `r` when `q.salted && q.salt_in_proof`. Propagates any pre-existing failure on `r`
    /// even when `salt_in_proof == false` (e.g. LIN's shared chain).
    pub fn start(
        mut q: FirstQuery,
        configuration: Digest,
        nonce_bytes: usize,
        r: &mut SliceReader<'_>,
    ) -> Option<Self> {
        if nonce_bytes < 1 || nonce_bytes > 8 || (q.label >> 32) != 0 {
            return None;
        }
        let pre_failed = !r.is_ok();
        let need_salt = q.salted && q.salt_in_proof;
        let (salt_val, salt_failed) = read_chain_salt(r, need_salt, q.salt);
        let mut rejected = pre_failed || salt_failed;
        q.salt = salt_val;
        let chain = try_opt!(Chain::from_first_query(&q));
        let mut run = Digest::zero();
        if q.salted {
            run = try_opt!(first_query_run(&q));
            if run.is_zero() {
                rejected = true;
                run.w[0] = 1;
            }
        }
        if rejected {
            r.refuse();
        }
        Some(VerifierTranscript {
            chain,
            message: Vec::new(),
            configuration,
            has_run: q.salted,
            run,
            nonce_bytes,
            rejected,
            sealed: false,
        })
    }

    #[inline(always)]
    pub fn is_ok(&self) -> bool {
        !self.rejected
    }

    #[inline(always)]
    pub fn is_ok_with(&self, r: &SliceReader<'_>) -> bool {
        !self.rejected && r.is_ok()
    }

    pub fn refuse(&mut self, r: &mut SliceReader<'_>) {
        self.rejected = true;
        r.refuse();
    }

    fn absorb_bytes(&mut self, b: &[u8]) {
        let mut i: usize = 0;
        while i < b.len() {
            self.message.push(b[i]);
            i += 1;
        }
    }

    pub fn recv_u64(&mut self, r: &mut SliceReader<'_>) -> Option<u64> {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return None;
        }
        match r.read_u64_le() {
            Some(x) => {
                let b: [u8; 8] = [
                    (x & 0xFF) as u8,
                    ((x >> 8) & 0xFF) as u8,
                    ((x >> 16) & 0xFF) as u8,
                    ((x >> 24) & 0xFF) as u8,
                    ((x >> 32) & 0xFF) as u8,
                    ((x >> 40) & 0xFF) as u8,
                    ((x >> 48) & 0xFF) as u8,
                    ((x >> 56) & 0xFF) as u8,
                ];
                self.absorb_bytes(&b);
                Some(x)
            }
            None => {
                self.refuse(r);
                None
            }
        }
    }

    pub fn recv_f(&mut self, r: &mut SliceReader<'_>) -> Option<GoldilocksF> {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return None;
        }
        match r.read_f() {
            Some(x) => {
                let b = x.to_bytes();
                self.absorb_bytes(&b);
                Some(x)
            }
            None => {
                self.refuse(r);
                None
            }
        }
    }

    pub fn recv_e(&mut self, r: &mut SliceReader<'_>) -> Option<GoldilocksE> {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return None;
        }
        match r.read_e() {
            Some(x) => {
                let b = x.to_bytes();
                self.absorb_bytes(&b);
                Some(x)
            }
            None => {
                self.refuse(r);
                None
            }
        }
    }

    pub fn recv_digest(&mut self, r: &mut SliceReader<'_>) -> Option<Digest> {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return None;
        }
        match r.read_digest_words() {
            Some(w) => {
                let d = Digest { w };
                let b = d.to_bytes();
                self.absorb_bytes(&b);
                Some(d)
            }
            None => {
                self.refuse(r);
                None
            }
        }
    }

    /// Close the current prover message, read and verify the PoW nonce if `work_bits > 0`, and advance the chain.
    pub fn close_round(
        &mut self,
        r: &mut SliceReader<'_>,
        kind: ChainKind,
        work_bits: u32,
    ) -> bool {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return false;
        }
        let nonce: u64 = if work_bits > 0 {
            match r.read_u64_le_n(self.nonce_bytes) {
                Some(n) => n,
                None => {
                    self.refuse(r);
                    return false;
                }
            }
        } else {
            0
        };
        let step_res = self.chain.round_bytes(&self.message, kind, nonce, work_bits);
        self.message = Vec::new();
        match step_res {
            Some(true) => true,
            _ => {
                self.refuse(r);
                false
            }
        }
    }

    /// Seal the transcript (matches `Rounds::seal`) and shut all further draws.
    pub fn seal(&mut self, r: &mut SliceReader<'_>, work_bits: u32) -> Option<Digest> {
        if !self.close_round(r, ChainKind::Seal, work_bits) {
            return None;
        }
        self.sealed = true;
        let out = self.chain.draw_seal();
        self.chain.shut_draws();
        match out {
            Some(d) => Some(d),
            None => {
                self.refuse(r);
                None
            }
        }
    }

    pub fn draw_e(&mut self, r: &mut SliceReader<'_>) -> GoldilocksE {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return zero_e();
        }
        match self.chain.draw_e() {
            Some(x) => x,
            None => {
                self.refuse(r);
                zero_e()
            }
        }
    }

    pub fn draw_e_nonzero(&mut self, r: &mut SliceReader<'_>) -> GoldilocksE {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return one_e();
        }
        match self.chain.draw_e_nonzero() {
            Some(x) => x,
            None => {
                self.refuse(r);
                one_e()
            }
        }
    }

    pub fn draw_positions(&mut self, r: &mut SliceReader<'_>, count: usize, log_n: u32) -> Option<PositionList> {
        if self.rejected || self.sealed || !r.is_ok() {
            self.refuse(r);
            return None;
        }
        match self.chain.draw_positions(count, log_n) {
            Some(l) => Some(l),
            None => {
                self.refuse(r);
                None
            }
        }
    }

    /// Finish the transcript (mirrors `VerifierRounds::finish` / `finish_inside_a_file`).
    pub fn finish(&mut self, r: &mut SliceReader<'_>, require_at_end: bool) -> bool {
        if self.rejected || !r.is_ok() || self.message.len() != 0 {
            self.refuse(r);
            return false;
        }
        if require_at_end && !r.at_end() {
            self.refuse(r);
            return false;
        }
        self.chain.shut_draws();
        true
    }
}
