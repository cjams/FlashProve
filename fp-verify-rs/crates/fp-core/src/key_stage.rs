//! Key (`ivk/key.bin`) and Leaf (`ivk/leaf/<k>.bin`) commitment parsing, Commitment ID
//! (`published_id`) derivation, and key/leaf stage verification framing (`fp-core` Slice 4b).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/frame/heads.h` (`TAG_KEY`, `TAG_ENTRY`, `TAG_PROOF`, `read_head`, `published_id`)
//! - `FlashProve/blocks/iop/foldeq.h` (`IndexShape`, `IndexKey`, `index_name`, `index_tree`, `index_key_fault`)
//! - `FlashProve/blocks/frame/check_key.h` (`read_key_table_unproved`, key binding place)
//! - `FlashProve/blocks/frame/check_entry.h` (`read_entry_table_unproved`, leaf framing)
//! - `FlashProve/verifier/src/cp_verify.cpp` (`-plan id`, `non_zk 1` anchor-only `tableH = first` vs. ZK `leaf`)
//!
//! Pure-safe `#![no_std]` + `alloc`, zero external dependencies, zero panics on arbitrary bytes,
//! and strictly Aeneas-liftable with zero external axioms.

use alloc::vec::Vec;
use crate::chain::{record_seeds, PublicWriter, SampleSeed, VerifierSession, SERVED_VERSION};
use crate::field::{GoldilocksE, GoldilocksF};
use crate::hash::{Digest, Domain, Hasher, Tag};
use crate::params::{digest_hex_bytes, Configured, TableShape};
use crate::reader::SliceReader;
use crate::tree::{
    check_opening_recorded, lin_binding_root, read_opening, LinBindingRoot, LinBindingShape,
    OracleTreeShape, PositionList,
};

// ---- File header tags & Fiat-Shamir chain labels (blocks/frame/heads.h, iop/{lin,link}.h) ----

/// Pack four ASCII tag bytes into a little-endian `u32` (`blk::tag_of`).
#[inline(always)]
pub const fn tag_of(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

/// `"CPIK"` — key file (`ivk/key.bin`).
pub const TAG_KEY: u32 = tag_of(b'C', b'P', b'I', b'K');
/// `"CPEN"` — leaf entry file (`ivk/leaf/<k>.bin`).
pub const TAG_ENTRY: u32 = tag_of(b'C', b'P', b'E', b'N');
/// `"CPPF"` — request proof file.
pub const TAG_PROOF: u32 = tag_of(b'C', b'P', b'P', b'F');

/// Rising chain labels (strictly distinct from each other and `< LABEL_RECORD = 2^32`).
pub const LABEL_FIRST_CHAIN: u64 = 0x4652_4D01;
pub const LABEL_ONE_TIME_CHAIN: u64 = 0x4652_4D02;
pub const LABEL_PROOF_SHARED_CHAIN: u64 = 0x4652_4D03;
pub const LABEL_PROOF_SECOND_CHAIN: u64 = 0x4652_4D04;
pub const LIN_LABEL_SHARED: u64 = 0x4C49_4E01;
pub const LIN_LABEL_SECOND: u64 = 0x4C49_4E02;
pub const LINK_LABEL: u64 = 0x4C4E_4B01;

/// Allocation cap for stored record answers (`2^20` elements of `E` = 24 MiB; Llama-3-8B uses 1024).
pub const MAX_RECORD_ANSWERS: usize = 1 << 20;

// ---- Structured error codes ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum KeyStageError {
    FileTooShort,
    WrongFileTag,
    VersionUnknown,
    InvalidTableShape,
    ZeroConfigurationDigest,
    RecordTooLarge,
    RecordTruncatedOrNonCanonical,
    RootTruncated,
    SeedDerivationFailed,
    HashFailed,
    CommitmentIdMismatch,
    NonZkNotAllowed,
    MissingLeafFile,
    AnchorOnlyRequiresEntryZero,
    ConfigurationMismatch,
    TableShapeMismatch,
    BindingPlaceInvalid,
    OpeningReadFailed,
    OpeningCheckFailed,
}

// ---- Header readers (blocks/frame/heads.h) ----

/// Read and validate an 8-byte file header `(tag, SERVED_VERSION)` (`blk::read_head`).
pub fn read_file_head(r: &mut SliceReader<'_>, expected_tag: u32) -> Result<(), KeyStageError> {
    let tag = match r.read_u32_le() {
        Some(t) => t,
        None => {
            r.refuse();
            return Err(KeyStageError::FileTooShort);
        }
    };
    let ver = match r.read_u32_le() {
        Some(v) => v,
        None => {
            r.refuse();
            return Err(KeyStageError::FileTooShort);
        }
    };
    if tag != expected_tag {
        r.refuse();
        return Err(KeyStageError::WrongFileTag);
    }
    if ver != SERVED_VERSION {
        r.refuse();
        return Err(KeyStageError::VersionUnknown);
    }
    Ok(())
}

/// Read and validate a 12-byte proof header `(TAG_PROOF, SERVED_VERSION, entry_index)`.
pub fn read_proof_head(r: &mut SliceReader<'_>) -> Result<u32, KeyStageError> {
    try_res!(read_file_head(r, TAG_PROOF));
    match r.read_u32_le() {
        Some(entry_idx) => Ok(entry_idx),
        None => {
            r.refuse();
            Err(KeyStageError::FileTooShort)
        }
    }
}

// ---- Committed Table Key (`IndexKey`) & Name (`index_name`) ----

/// Parsed table key from `key.bin` (anchor) or `leaf/<k>.bin` (leaf copy), matching `blk::IndexKey`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct IndexKey {
    pub shape: TableShape,
    pub configuration: Digest,
    pub root: Digest,
    pub record: Vec<GoldilocksE>,
}

impl IndexKey {
    /// Validate invariants matching `blk::index_key_fault`.
    pub fn validate(&self) -> Result<(), KeyStageError> {
        match self.shape.validate() {
            Ok(()) => {}
            Err(_) => return Err(KeyStageError::InvalidTableShape),
        }
        if self.configuration.is_zero() {
            return Err(KeyStageError::ZeroConfigurationDigest);
        }
        let expected = match self.shape.rows().checked_mul(self.shape.answers as u64) {
            Some(n) => n,
            None => return Err(KeyStageError::RecordTooLarge),
        };
        if (self.record.len() as u64) != expected {
            return Err(KeyStageError::RecordTruncatedOrNonCanonical);
        }
        let mut i: usize = 0;
        let mut all_canon = true;
        while i < self.record.len() && all_canon {
            if !self.record[i].is_canonical() {
                all_canon = false;
            }
            i += 1;
        }
        if !all_canon {
            return Err(KeyStageError::RecordTruncatedOrNonCanonical);
        }
        Ok(())
    }

    /// Canonical table name (`blk::index_name`, 112 bytes):
    /// `root (32B) || configuration (32B) || log_n || ell || r || v || answers || salt_bytes`.
    pub fn name_bytes(&self) -> Vec<u8> {
        index_name(self.root, &self.shape, self.configuration)
    }

    /// Merkle tree shape over the table's columns (`blk::index_tree`).
    pub fn tree_shape(&self) -> OracleTreeShape {
        index_tree(&self.shape, self.configuration)
    }
}

/// Canonical 112-byte table name (`blk::index_name` in `blocks/iop/foldeq.h`).
pub fn index_name(root: Digest, shape: &TableShape, configuration: Digest) -> Vec<u8> {
    let mut w = PublicWriter::new();
    w.put_digest(root);
    w.put_digest(configuration);
    w.put_u64(shape.code.log_n as u64);
    w.put_u64(shape.code.ell);
    w.put_u64(shape.code.r);
    w.put_u64(shape.v as u64);
    w.put_u64(shape.answers as u64);
    w.put_u64(shape.salt_bytes);
    w.buf
}

/// Merkle tree shape for a stored committed table (`blk::index_tree` in `blocks/iop/foldeq.h`).
pub fn index_tree(shape: &TableShape, configuration: Digest) -> OracleTreeShape {
    let mut main_symbols: Vec<usize> = Vec::new();
    let mut mask_symbols: Vec<usize> = Vec::new();
    main_symbols.push(shape.rows() as usize);
    mask_symbols.push(0);
    OracleTreeShape {
        log_n: shape.code.log_n,
        log_n_zk: 0,
        main_symbols,
        mask_symbols,
        tree_number: 0,
        salt_bytes: shape.salt_bytes,
        stored: true,
        allow_zero_salt: shape.non_zk,
        run: Digest::zero(),
        parameters: configuration,
    }
}

/// Deterministic record sample seeds for a committed table (`blk::record_seeds(shape, name)`).
pub fn table_record_seeds(shape: &TableShape, name: &[u8]) -> Option<Vec<SampleSeed>> {
    record_seeds(name, shape.cube_bits() as usize, shape.answers as usize)
}

fn hash_sample_seed(h: &mut Hasher, seed: &SampleSeed) -> bool {
    let mut z_idx: usize = 0;
    let mut ok_flag = true;
    while z_idx < seed.z.len() && ok_flag {
        if !h.push_e(seed.z[z_idx]) {
            ok_flag = false;
        }
        z_idx += 1;
    }
    if !ok_flag {
        return false;
    }
    h.push_e(seed.beta)
}

/// Canonical commitment ID (`blk::published_id` in `blocks/frame/heads.h`):
/// `H(Domain::PublishedId, 0; configuration, len(name)||name, count||[z..., beta]..., len(y)||y..., 0)`.
pub fn published_id(
    configuration: Digest,
    first_table_name: &[u8],
    seeds: &[SampleSeed],
    record_answers: &[GoldilocksE],
) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::PublishedId, 0));
    let mut h = try_opt!(Hasher::new(tag, 0));
    if !h.push_digest(configuration)
        || !h.push_u64(first_table_name.len() as u64)
        || !h.push_bytes(first_table_name)
    {
        return None;
    }
    let mut elements: u64 = 0;
    let mut i: usize = 0;
    while i < seeds.len() {
        elements = elements.saturating_add((seeds[i].z.len() as u64).saturating_add(1));
        i += 1;
    }
    if !h.push_u64(elements) {
        return None;
    }
    let mut s_idx: usize = 0;
    let mut push_ok = true;
    while s_idx < seeds.len() && push_ok {
        if !hash_sample_seed(&mut h, &seeds[s_idx]) {
            push_ok = false;
        }
        s_idx += 1;
    }
    if !push_ok || !h.push_u64(record_answers.len() as u64) {
        return None;
    }
    let mut y_idx: usize = 0;
    while y_idx < record_answers.len() && push_ok {
        if !h.push_e(record_answers[y_idx]) {
            push_ok = false;
        }
        y_idx += 1;
    }
    if !push_ok || !h.push_u64(0) {
        return None;
    }
    h.finish()
}

// ---- Unproved table readers (`read_key_table_unproved`, `read_entry_table_unproved`) ----

fn read_table_unproved_with_tag(
    expected_tag: u32,
    shape: &TableShape,
    configuration: Digest,
    r: &mut SliceReader<'_>,
) -> Result<IndexKey, KeyStageError> {
    match shape.validate() {
        Ok(()) => {}
        Err(_) => {
            r.refuse();
            return Err(KeyStageError::InvalidTableShape);
        }
    }
    if configuration.is_zero() {
        r.refuse();
        return Err(KeyStageError::ZeroConfigurationDigest);
    }
    try_res!(read_file_head(r, expected_tag));
    let root_words = match r.read_digest_words() {
        Some(w) => w,
        None => {
            r.refuse();
            return Err(KeyStageError::RootTruncated);
        }
    };
    let root = Digest { w: root_words };
    let total_answers = match shape.rows().checked_mul(shape.answers as u64) {
        Some(n) => n,
        None => {
            r.refuse();
            return Err(KeyStageError::RecordTooLarge);
        }
    };
    if total_answers > (MAX_RECORD_ANSWERS as u64) {
        r.refuse();
        return Err(KeyStageError::RecordTooLarge);
    }
    let count = total_answers as usize;
    let mut record: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    let mut ok_flag = true;
    while i < count && ok_flag {
        match r.read_e() {
            Some(y) => record.push(y),
            None => ok_flag = false,
        }
        i += 1;
    }
    if !ok_flag {
        r.refuse();
        return Err(KeyStageError::RecordTruncatedOrNonCanonical);
    }
    let key = IndexKey {
        shape: *shape,
        configuration,
        root,
        record,
    };
    try_res!(key.validate());
    Ok(key)
}

/// Read `header (CPIK) | root | record` from `key.bin` without checking the trailing proofs
/// (`blk::read_key_table_unproved`). Leaves `r` positioned at the first byte of the one-time chain.
pub fn read_key_table_unproved(
    shape: &TableShape,
    configuration: Digest,
    r: &mut SliceReader<'_>,
) -> Result<IndexKey, KeyStageError> {
    read_table_unproved_with_tag(TAG_KEY, shape, configuration, r)
}

/// Read `header (CPEN) | root | record` from `leaf/<k>.bin` without checking the trailing LINK proof
/// (`blk::read_entry_table_unproved`). Leaves `r` positioned at the first byte of the LINK chain.
pub fn read_entry_table_unproved(
    shape: &TableShape,
    configuration: Digest,
    r: &mut SliceReader<'_>,
) -> Result<IndexKey, KeyStageError> {
    read_table_unproved_with_tag(TAG_ENTRY, shape, configuration, r)
}

/// Compute the canonical commitment ID (`published_id`) from a parsed anchor `IndexKey`.
pub fn compute_commitment_id(anchor: &IndexKey) -> Result<Digest, KeyStageError> {
    try_res!(anchor.validate());
    let name = anchor.name_bytes();
    let seeds = match table_record_seeds(&anchor.shape, &name) {
        Some(s) => s,
        None => return Err(KeyStageError::SeedDerivationFailed),
    };
    match published_id(anchor.configuration, &name, &seeds, &anchor.record) {
        Some(id) => Ok(id),
        None => Err(KeyStageError::HashFailed),
    }
}

/// Compute the commitment ID of `anchor` and verify equality with `expected_id` (`-id`).
pub fn verify_commitment_id(
    anchor: &IndexKey,
    expected_id: Digest,
) -> Result<Digest, KeyStageError> {
    let actual = try_res!(compute_commitment_id(anchor));
    if !actual.eq_digest(&expected_id) {
        return Err(KeyStageError::CommitmentIdMismatch);
    }
    Ok(actual)
}

// ---- Table column opening & key binding place verification ----

/// Read and verify a batch column opening against `key.root`, recording vertices in `session`
/// (`IndexKey::read` in `blocks/iop/foldeq.h`).
pub fn read_table_columns(
    key: &IndexKey,
    r: &mut SliceReader<'_>,
    at: &PositionList,
    session: &mut VerifierSession,
) -> Result<Vec<GoldilocksF>, KeyStageError> {
    match key.validate() {
        Ok(()) => {}
        Err(e) => {
            r.refuse();
            return Err(e);
        }
    }
    let oracle_shape = key.tree_shape();
    let opening = match read_opening(r, &oracle_shape, at) {
        Some(o) => o,
        None => {
            r.refuse();
            return Err(KeyStageError::OpeningReadFailed);
        }
    };
    let rec_idx = session.record_index(key.root);
    let res = check_opening_recorded(
        key.root,
        &oracle_shape,
        at,
        &opening,
        &mut session.records[rec_idx].values,
    );
    if !res.passed || res.clashed {
        r.refuse();
        return Err(KeyStageError::OpeningCheckFailed);
    }
    Ok(opening.columns)
}

/// Verify the one-leaf binding tree place between the key's one-time chain and shared chain
/// (`lin_binding_root` in `check_key.h` line 203).
pub fn verify_key_binding_place(
    r: &mut SliceReader<'_>,
    binding: &LinBindingShape,
    configuration: Digest,
    one_time_seal: Digest,
) -> Result<LinBindingRoot, KeyStageError> {
    if binding.log_leaves != 0 || !binding.valid() {
        r.refuse();
        return Err(KeyStageError::BindingPlaceInvalid);
    }
    match lin_binding_root(r, *binding, configuration, one_time_seal) {
        Some(root) => Ok(root),
        None => {
            r.refuse();
            Err(KeyStageError::BindingPlaceInvalid)
        }
    }
}

// ---- Key & Leaf Stage Framing (`-plan id`, ZK `leaf/<k>.bin`, non_zk anchor-only `tableH = first`) ----

/// Result of parsing `key.bin`'s unproved anchor table and deriving its commitment ID.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct KeyStageFrame {
    pub anchor: IndexKey,
    pub commitment_id: Digest,
    pub one_time_chain_offset: usize,
    pub remaining_proof_bytes: usize,
}

impl KeyStageFrame {
    /// Commitment ID formatted as 64 lowercase hex bytes (`commitment ID: ...`).
    pub fn commitment_id_hex(&self) -> [u8; 64] {
        digest_hex_bytes(self.commitment_id)
    }
}

/// Active committed table resolved for request verification (`cp_verify.cpp` lines 2446-2596):
/// - `Leaf`: standard ZK mode (or `non_zk` with explicit leaf file): `tableH = further`, LINK proof required.
/// - `AnchorOnly`: `non_zk 1` with `entry_index == 0` and no leaf file: `tableH = first`, leaf stage skipped.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub enum ActiveTable {
    AnchorOnly {
        anchor: IndexKey,
        commitment_id: Digest,
    },
    Leaf {
        anchor: IndexKey,
        leaf: IndexKey,
        commitment_id: Digest,
        link_chain_offset: usize,
        remaining_link_bytes: usize,
    },
}

impl ActiveTable {
    /// Returns the active table `tableH` against which request proofs are checked.
    pub fn table_h(&self) -> &IndexKey {
        match self {
            ActiveTable::AnchorOnly { anchor, .. } => anchor,
            ActiveTable::Leaf { leaf, .. } => leaf,
        }
    }

    pub fn commitment_id(&self) -> Digest {
        match self {
            ActiveTable::AnchorOnly { commitment_id, .. } => *commitment_id,
            ActiveTable::Leaf { commitment_id, .. } => *commitment_id,
        }
    }

    pub fn is_anchor_only(&self) -> bool {
        match self {
            ActiveTable::AnchorOnly { .. } => true,
            ActiveTable::Leaf { .. } => false,
        }
    }
}

/// Parse `key.bin`'s prefix (`CPIK` + version + anchor root + record), compute `published_id`,
/// optionally check `-id`, and enforce the `-allow-non-zk` policy gate when `enforce_non_zk_gate` is true
/// (false for `-plan id`, true for checking stages — matching `cp_verify.cpp` line 1392).
pub fn parse_key_stage_frame(
    cfg: &Configured,
    key_bytes: &[u8],
    expected_id: Option<Digest>,
    allow_non_zk: bool,
    enforce_non_zk_gate: bool,
) -> Result<KeyStageFrame, KeyStageError> {
    if enforce_non_zk_gate && cfg.parameters.non_zk && !allow_non_zk {
        return Err(KeyStageError::NonZkNotAllowed);
    }
    let mut r = SliceReader::new(key_bytes);
    let anchor = try_res!(read_key_table_unproved(
        &cfg.table,
        cfg.configuration_digest,
        &mut r,
    ));
    let commitment_id = match expected_id {
        Some(exp) => try_res!(verify_commitment_id(&anchor, exp)),
        None => try_res!(compute_commitment_id(&anchor)),
    };
    let offset = r.pos;
    let remaining = r.remaining();
    Ok(KeyStageFrame {
        anchor,
        commitment_id,
        one_time_chain_offset: offset,
        remaining_proof_bytes: remaining,
    })
}

/// Resolve the active table (`tableH`) for request/leaf verification:
/// - In ZK mode (`non_zk == false`), `entry_bytes` MUST be `Some(...)` (leaf file required).
/// - In `non_zk == true` mode with `entry_bytes == None`, requires `entry_index == 0` and binds `tableH = first` (anchor-only).
/// - Whenever `entry_bytes` is `Some(...)`, parses and validates `leaf/<k>.bin` (`CPEN` + version + root + record)
///   and verifies configuration + table-shape agreement with the anchor.
pub fn resolve_active_table(
    cfg: &Configured,
    key_bytes: &[u8],
    entry_bytes: Option<&[u8]>,
    entry_index: u32,
    expected_id: Option<Digest>,
    allow_non_zk: bool,
    enforce_non_zk_gate: bool,
) -> Result<ActiveTable, KeyStageError> {
    let key_frame = try_res!(parse_key_stage_frame(
        cfg,
        key_bytes,
        expected_id,
        allow_non_zk,
        enforce_non_zk_gate,
    ));
    match entry_bytes {
        Some(eb) => {
            let mut r = SliceReader::new(eb);
            let leaf = try_res!(read_entry_table_unproved(
                &cfg.table,
                cfg.configuration_digest,
                &mut r,
            ));
            if !leaf.configuration.eq_digest(&key_frame.anchor.configuration) {
                return Err(KeyStageError::ConfigurationMismatch);
            }
            if !leaf.shape.eq_shape(&key_frame.anchor.shape) {
                return Err(KeyStageError::TableShapeMismatch);
            }
            let offset = r.pos;
            let remaining = r.remaining();
            Ok(ActiveTable::Leaf {
                anchor: key_frame.anchor,
                leaf,
                commitment_id: key_frame.commitment_id,
                link_chain_offset: offset,
                remaining_link_bytes: remaining,
            })
        }
        None => {
            if !cfg.parameters.non_zk {
                return Err(KeyStageError::MissingLeafFile);
            }
            if entry_index != 0 {
                return Err(KeyStageError::AnchorOnlyRequiresEntryZero);
            }
            Ok(ActiveTable::AnchorOnly {
                anchor: key_frame.anchor,
                commitment_id: key_frame.commitment_id,
            })
        }
    }
}
