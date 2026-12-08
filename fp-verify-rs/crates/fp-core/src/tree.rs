//! Merkle tree batch-opening verification (deduplicated sibling format),
//! `PositionList` validation, `OracleTreeShape` (`allow_zero_salt`), `LeafHash`,
//! cross-opening `TreeValues` consistency record, and `LinBinding` root verification.
//!
//! Bit-for-bit aligned with `FlashProve/blocks/tree/{positions.h,tree.h,opening.h}`
//! and `FlashProve/blocks/iop/lin.h` (`LinBindingShape`, `lin_binding_root`).

use alloc::vec::Vec;
use crate::code::short_position;
use crate::field::{GoldilocksF, F_BYTES};
use crate::hash::{
    leaf_hash_digest, leaf_hash_f, salt_length_valid, vertex_hash, Digest, Domain, Tag,
    DIGEST_BYTES,
};
use crate::reader::SliceReader;

// ---- PositionList (blocks/tree/positions.h) ----

/// Pure-safe insertion sort + deduplication of `u64` positions (zero external axioms in Aeneas).
pub fn sort_and_dedup_u64(xs: &[u64]) -> Vec<u64> {
    let mut tmp: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len() {
        tmp.push(xs[i]);
        let mut j = i;
        while j > 0 && tmp[j - 1] > tmp[j] {
            let a = tmp[j - 1];
            let b = tmp[j];
            tmp[j - 1] = b;
            tmp[j] = a;
            j -= 1;
        }
        i += 1;
    }
    let mut out: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < tmp.len() {
        if out.len() == 0 || out[out.len() - 1] != tmp[k] {
            out.push(tmp[k]);
        }
        k += 1;
    }
    out
}

/// True iff `xs` is non-empty, strictly increasing, and every entry is `< 2^log_n`.
pub fn validate_sorted_unique_positions(xs: &[u64], log_n: u32) -> bool {
    if log_n >= 64 || xs.is_empty() {
        return false;
    }
    let mut i: usize = 0;
    while i < xs.len() {
        if (xs[i] >> log_n) != 0 {
            return false;
        }
        if i > 0 && xs[i - 1] >= xs[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Binary search for `target` in a strictly increasing `sorted` slice (matches `PositionList::index_in`).
pub fn index_in_sorted(sorted: &[u64], target: u64) -> Option<usize> {
    let mut lo: usize = 0;
    let mut hi: usize = sorted.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if sorted[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < sorted.len() && sorted[lo] == target {
        Some(lo)
    } else {
        None
    }
}

/// Sorted unique codeword positions plus original draw sequence (matches `blk::PositionList`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct PositionList {
    pub x: Vec<u64>,
    pub draws: Vec<u64>,
    pub log_n: u32,
}

impl PositionList {
    /// Construct from raw draws (sorts and deduplicates, checking bounds `< 2^log_n`).
    pub fn from_draws(draws: Vec<u64>, log_n: u32) -> Option<Self> {
        if log_n >= 64 || draws.len() == 0 {
            return None;
        }
        let x = sort_and_dedup_u64(&draws);
        if x.len() == 0 || (x[x.len() - 1] >> log_n) != 0 {
            return None;
        }
        Some(PositionList { x, draws, log_n })
    }

    /// Construct from a slice that must ALREADY be non-empty, strictly increasing, and `< 2^log_n`.
    pub fn from_sorted_unique(x: Vec<u64>, log_n: u32) -> Option<Self> {
        if !validate_sorted_unique_positions(&x, log_n) {
            return None;
        }
        let mut draws: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < x.len() {
            draws.push(x[i]);
            i += 1;
        }
        Some(PositionList { x, draws, log_n })
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.x.len() == 0
    }

    pub fn index_of(&self, target: u64) -> Option<usize> {
        index_in_sorted(&self.x, target)
    }

    /// Sorted unique short positions `x mod 2^log_short` (matches `PositionList::short_positions`).
    pub fn short_positions(&self, log_short: u32) -> Option<Vec<u64>> {
        if log_short > self.log_n || log_short >= 64 {
            return None;
        }
        let mut y: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.x.len() {
            let sp = try_opt!(short_position(self.log_n, log_short, self.x[i]));
            y.push(sp);
            i += 1;
        }
        Some(sort_and_dedup_u64(&y))
    }

    /// Shortened `PositionList` preserving draw order (matches `PositionList::short_list`).
    pub fn short_list(&self, log_short: u32) -> Option<PositionList> {
        if log_short > self.log_n || log_short >= 64 {
            return None;
        }
        let mut y: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.draws.len() {
            let sp = try_opt!(short_position(self.log_n, log_short, self.draws[i]));
            y.push(sp);
            i += 1;
        }
        PositionList::from_draws(y, log_short)
    }

    /// Sub-range of draws `first .. first + count` (matches `PositionList::part`).
    pub fn part(&self, first: usize, count: usize) -> Option<PositionList> {
        if count == 0 || first > self.draws.len() || count > self.draws.len() - first {
            return None;
        }
        let mut sub: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < count {
            sub.push(self.draws[first + i]);
            i += 1;
        }
        PositionList::from_draws(sub, self.log_n)
    }
}

// ---- TreeShape & TreeValues (blocks/tree/tree.h) ----

/// Merkle tree depth and inner-vertex hash configuration (matches `blk::TreeShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TreeShape {
    pub log_n: u32,
    pub start: Digest,
    pub binding: bool,
}

impl TreeShape {
    pub fn plain(log_n: u32, start: Digest, binding: bool) -> Self {
        TreeShape {
            log_n,
            start,
            binding,
        }
    }

    #[inline(always)]
    pub fn valid(&self) -> bool {
        self.log_n <= 48 && !self.start.is_zero()
    }

    pub fn vertex_tag(&self) -> Option<Tag> {
        let d = if self.binding {
            Domain::BindingNode
        } else {
            Domain::TreeNode
        };
        Tag::vertex(d, 0, self.start)
    }
}

/// Vertex `(depth, place)` encoded as `2^depth + place` (matches `blk::tree_index`).
#[inline(always)]
pub fn tree_index(depth: u32, place: u64) -> Option<u64> {
    if depth > 48 {
        return None;
    }
    Some((1u64 << depth).wrapping_add(place))
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TreeValueEntry {
    pub vertex: u64,
    pub value: Digest,
}

/// Cross-opening vertex consistency record for one Merkle root (matches `blk::TreeValues`,
/// using a pure `Vec` instead of `std::map` for Aeneas compatibility).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TreeValues {
    pub entries: Vec<TreeValueEntry>,
    pub saved_len: usize,
    pub entered: u64,
    pub clashed: bool,
    pub clashed_before: bool,
    pub on_trial: bool,
}

impl TreeValues {
    pub fn new() -> Self {
        TreeValues {
            entries: Vec::new(),
            saved_len: 0,
            entered: 0,
            clashed: false,
            clashed_before: false,
            on_trial: false,
        }
    }

    pub fn vertices(&self) -> usize {
        self.entries.len()
    }

    /// Begin a transactional check (`TreeValues::begin`).
    pub fn begin(&mut self) -> bool {
        if self.on_trial {
            return false;
        }
        self.on_trial = true;
        self.clashed_before = self.clashed;
        self.saved_len = self.entries.len();
        true
    }

    /// Commit entries added since `begin()` (`TreeValues::keep`).
    pub fn keep(&mut self) {
        self.on_trial = false;
        self.saved_len = self.entries.len();
    }

    /// Roll back entries and clash state added since `begin()` (`TreeValues::take_back`).
    pub fn take_back(&mut self) {
        let keep_n = self.saved_len;
        let mut restored: Vec<TreeValueEntry> = Vec::new();
        let mut i: usize = 0;
        while i < keep_n && i < self.entries.len() {
            restored.push(self.entries[i]);
            i += 1;
        }
        self.entries = restored;
        self.clashed = self.clashed_before;
        self.on_trial = false;
    }

    /// Record `(depth, place) -> value`; sets `clashed = true` if a different value was already recorded.
    pub fn put(&mut self, depth: u32, place: u64, value: Digest) -> bool {
        self.entered = self.entered.wrapping_add(1);
        let idx = match tree_index(depth, place) {
            Some(v) => v,
            None => {
                self.clashed = true;
                return false;
            }
        };
        let mut i: usize = 0;
        while i < self.entries.len() {
            if self.entries[i].vertex == idx {
                if !self.entries[i].value.eq_digest(&value) {
                    self.clashed = true;
                }
                return !self.clashed;
            }
            i += 1;
        }
        self.entries.push(TreeValueEntry { vertex: idx, value });
        !self.clashed
    }
}

/// Number of deduplicated sibling digests required by `tree_walk` (matches `blk::tree_given_count`).
pub fn tree_given_count(s: TreeShape, list: &PositionList) -> Option<usize> {
    if !s.valid() || list.is_empty() || list.log_n != s.log_n {
        return None;
    }
    if !validate_sorted_unique_positions(&list.x, s.log_n) {
        return None;
    }
    let mut now: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < list.x.len() {
        now.push(list.x[i]);
        i += 1;
    }
    let mut count: usize = 0;
    let mut d = s.log_n;
    while d > 0 {
        let mut next: Vec<u64> = Vec::new();
        let mut v: usize = 0;
        while v < now.len() {
            let place = now[v];
            let parent = place >> 1;
            if (place & 1) == 0 && v + 1 < now.len() && now[v + 1] == place + 1 {
                next.push(parent);
                v += 2;
            } else {
                count += 1;
                next.push(parent);
                v += 1;
            }
        }
        now = next;
        d -= 1;
    }
    if now.len() != 1 {
        return None;
    }
    Some(count)
}

#[derive(Clone, Copy)]
struct WalkNode {
    place: u64,
    value: Digest,
}

/// Outcome of a Merkle batch-opening verification (distinguishing root mismatch vs cross-opening clash).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TreeCheckResult {
    pub passed: bool,
    pub clashed: bool,
}

/// Stateless verification of a deduplicated Merkle batch opening (matches `blk::tree_check` with `seen = nullptr`).
pub fn tree_check(
    root: Digest,
    s: TreeShape,
    list: &PositionList,
    leaves: &[Digest],
    given: &[Digest],
) -> bool {
    if !s.valid() || list.is_empty() || list.log_n != s.log_n || leaves.len() != list.x.len() {
        return false;
    }
    if !validate_sorted_unique_positions(&list.x, s.log_n) {
        return false;
    }
    let tag = match s.vertex_tag() {
        Some(t) => t,
        None => return false,
    };
    let mut now: Vec<WalkNode> = Vec::new();
    let mut i: usize = 0;
    while i < list.x.len() {
        now.push(WalkNode {
            place: list.x[i],
            value: leaves[i],
        });
        i += 1;
    }
    let mut used: usize = 0;
    let mut walk_ok = true;
    let mut d = s.log_n;
    while d > 0 && walk_ok {
        let mut next: Vec<WalkNode> = Vec::new();
        let mut v: usize = 0;
        while v < now.len() && walk_ok {
            let place = now[v].place;
            let parent = place >> 1;
            if (place & 1) == 0 && v + 1 < now.len() && now[v + 1].place == place + 1 {
                match vertex_hash(tag, now[v].value, now[v + 1].value) {
                    Some(h) => {
                        next.push(WalkNode {
                            place: parent,
                            value: h,
                        });
                    }
                    None => {
                        walk_ok = false;
                    }
                }
                v += 2;
            } else if used >= given.len() {
                walk_ok = false;
            } else {
                let other = given[used];
                used += 1;
                let hashed = if (place & 1) == 1 {
                    vertex_hash(tag, other, now[v].value)
                } else {
                    vertex_hash(tag, now[v].value, other)
                };
                match hashed {
                    Some(h) => {
                        next.push(WalkNode {
                            place: parent,
                            value: h,
                        });
                    }
                    None => {
                        walk_ok = false;
                    }
                }
                v += 1;
            }
        }
        now = next;
        d -= 1;
    }
    walk_ok && now.len() == 1 && used == given.len() && now[0].value.eq_digest(&root)
}

/// Stateful verification of a deduplicated Merkle batch opening against `TreeValues` (matches `blk::tree_check` with `seen != nullptr`).
pub fn tree_check_recorded(
    root: Digest,
    s: TreeShape,
    list: &PositionList,
    leaves: &[Digest],
    given: &[Digest],
    seen: &mut TreeValues,
) -> TreeCheckResult {
    if !s.valid() || list.is_empty() || list.log_n != s.log_n || leaves.len() != list.x.len() {
        return TreeCheckResult {
            passed: false,
            clashed: false,
        };
    }
    if !validate_sorted_unique_positions(&list.x, s.log_n) {
        return TreeCheckResult {
            passed: false,
            clashed: false,
        };
    }
    let tag = match s.vertex_tag() {
        Some(t) => t,
        None => {
            return TreeCheckResult {
                passed: false,
                clashed: false,
            }
        }
    };
    if !seen.begin() {
        return TreeCheckResult {
            passed: false,
            clashed: false,
        };
    }
    let mut now: Vec<WalkNode> = Vec::new();
    let mut i: usize = 0;
    while i < list.x.len() {
        if s.log_n > 0 {
            let _ = seen.put(s.log_n, list.x[i], leaves[i]);
        }
        now.push(WalkNode {
            place: list.x[i],
            value: leaves[i],
        });
        i += 1;
    }
    let mut used: usize = 0;
    let mut walk_ok = true;
    let mut d = s.log_n;
    while d > 0 && walk_ok {
        let mut next: Vec<WalkNode> = Vec::new();
        let mut v: usize = 0;
        while v < now.len() && walk_ok {
            let place = now[v].place;
            let parent = place >> 1;
            if (place & 1) == 0 && v + 1 < now.len() && now[v + 1].place == place + 1 {
                match vertex_hash(tag, now[v].value, now[v + 1].value) {
                    Some(h) => {
                        if d - 1 > 0 {
                            let _ = seen.put(d - 1, parent, h);
                        }
                        next.push(WalkNode {
                            place: parent,
                            value: h,
                        });
                    }
                    None => {
                        walk_ok = false;
                    }
                }
                v += 2;
            } else if used >= given.len() {
                walk_ok = false;
            } else {
                let other = given[used];
                used += 1;
                let _ = seen.put(d, place ^ 1, other);
                let hashed = if (place & 1) == 1 {
                    vertex_hash(tag, other, now[v].value)
                } else {
                    vertex_hash(tag, now[v].value, other)
                };
                match hashed {
                    Some(h) => {
                        if d - 1 > 0 {
                            let _ = seen.put(d - 1, parent, h);
                        }
                        next.push(WalkNode {
                            place: parent,
                            value: h,
                        });
                    }
                    None => {
                        walk_ok = false;
                    }
                }
                v += 1;
            }
        }
        now = next;
        d -= 1;
    }
    let led = walk_ok && now.len() == 1 && used == given.len() && now[0].value.eq_digest(&root);
    let clashed = seen.clashed;
    if led && !clashed {
        seen.keep();
        TreeCheckResult {
            passed: true,
            clashed: false,
        }
    } else {
        seen.take_back();
        TreeCheckResult {
            passed: false,
            clashed,
        }
    }
}

// ---- OracleTreeShape, LeafHash, Opening (blocks/tree/opening.h) ----

/// Shape of an oracle Merkle tree (supports both ZK salted and `non_zk` `allow_zero_salt = true`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct OracleTreeShape {
    pub log_n: u32,
    pub log_n_zk: u32,
    pub main_symbols: Vec<usize>,
    pub mask_symbols: Vec<usize>,
    pub tree_number: u32,
    pub salt_bytes: u64,
    pub stored: bool,
    pub allow_zero_salt: bool,
    pub run: Digest,
    pub parameters: Digest,
}

fn sum_usize(v: &[usize]) -> usize {
    let mut s: usize = 0;
    let mut i: usize = 0;
    while i < v.len() {
        s = s.saturating_add(v[i]);
        i += 1;
    }
    s
}

impl OracleTreeShape {
    pub fn main_width(&self) -> usize {
        sum_usize(&self.main_symbols)
    }

    pub fn mask_width(&self) -> usize {
        sum_usize(&self.mask_symbols)
    }

    pub fn has_main(&self) -> bool {
        self.main_width() > 0
    }

    pub fn has_mask(&self) -> bool {
        self.mask_width() > 0
    }

    pub fn width(&self) -> usize {
        self.main_width().saturating_add(self.mask_width())
    }

    pub fn tree_shape(&self) -> TreeShape {
        TreeShape::plain(self.log_n, self.parameters, false)
    }

    /// Mirrors `OracleTreeShape::valid()`.
    pub fn valid(&self) -> bool {
        if self.main_symbols.len() != self.mask_symbols.len() {
            return false;
        }
        if !self.has_main() && !self.has_mask() {
            return false;
        }
        if self.has_mask() && self.log_n_zk > self.log_n {
            return false;
        }
        if !self.has_main() && self.log_n != self.log_n_zk {
            return false;
        }
        if !salt_length_valid(self.salt_bytes, self.allow_zero_salt) {
            return false;
        }
        if ((self.width() as u64) >> 24) != 0 {
            return false;
        }
        if self.parameters.is_zero() || (!self.stored && self.run.is_zero()) {
            return false;
        }
        self.tree_number < (1u32 << 16) && self.tree_shape().valid()
    }
}

/// Oracle tree leaf hasher (matches `blk::LeafHash`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LeafHash {
    pub tag: Tag,
    pub log_n: u32,
    pub salt_bytes: u64,
}

impl LeafHash {
    pub fn from_shape(s: &OracleTreeShape) -> Option<Self> {
        if !s.valid() {
            return None;
        }
        let d = if s.stored {
            Domain::LeafStoredMain
        } else {
            Domain::LeafMain
        };
        let from = if s.stored { s.parameters } else { s.run };
        let tag = try_opt!(Tag::leaf(
            d,
            s.tree_number,
            from,
            s.width() as u64,
            s.salt_bytes,
            s.allow_zero_salt
        ));
        Some(LeafHash {
            tag,
            log_n: s.log_n,
            salt_bytes: s.salt_bytes,
        })
    }

    pub fn hash_column(&self, x: u64, column: &[GoldilocksF], salt: &[u8]) -> Option<Digest> {
        if (salt.len() as u64) != self.salt_bytes {
            return None;
        }
        let idx = try_opt!(tree_index(self.log_n, x));
        leaf_hash_f(self.tag, idx, column, salt)
    }
}

/// Decoded Merkle batch opening (matches `blk::Opening`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Opening {
    pub columns: Vec<GoldilocksF>,
    pub salts: Vec<u8>,
    pub given: Vec<Digest>,
    pub main_width: usize,
    pub mask_width: usize,
}

pub fn opening_given(s: &OracleTreeShape, list: &PositionList) -> Option<usize> {
    if !s.valid() || list.is_empty() || list.log_n != s.log_n {
        return None;
    }
    tree_given_count(s.tree_shape(), list)
}

pub fn opening_bytes(s: &OracleTreeShape, list: &PositionList) -> Option<usize> {
    let given_n = try_opt!(opening_given(s, list));
    let sym_bytes = try_opt!(s.width().checked_mul(F_BYTES));
    let per_leaf = try_opt!(sym_bytes.checked_add(s.salt_bytes as usize));
    let leaves_bytes = try_opt!(list.len().checked_mul(per_leaf));
    let given_bytes = try_opt!(given_n.checked_mul(DIGEST_BYTES));
    leaves_bytes.checked_add(given_bytes)
}

fn read_opening_leaf(
    r: &mut SliceReader<'_>,
    width: usize,
    salt_len: usize,
    columns: &mut Vec<GoldilocksF>,
    salts: &mut Vec<u8>,
) -> bool {
    let mut ok = true;
    let mut j: usize = 0;
    while j < width && ok {
        match r.read_f() {
            Some(sym) => columns.push(sym),
            None => ok = false,
        }
        j += 1;
    }
    let mut k: usize = 0;
    while k < salt_len && ok {
        match r.read_u8() {
            Some(b) => salts.push(b),
            None => ok = false,
        }
        k += 1;
    }
    ok
}

/// Parse an `Opening` from `SliceReader` with canonical `< P_W` field checks (matches `blk::read_opening`).
pub fn read_opening(
    r: &mut SliceReader<'_>,
    s: &OracleTreeShape,
    list: &PositionList,
) -> Option<Opening> {
    let given_n = try_opt!(opening_given(s, list));
    if !r.is_ok() {
        return None;
    }
    let width = s.width();
    let salt_len = s.salt_bytes as usize;
    let mut columns: Vec<GoldilocksF> = Vec::new();
    let mut salts: Vec<u8> = Vec::new();
    let mut ok = true;
    let mut i: usize = 0;
    while i < list.len() && ok {
        ok = read_opening_leaf(r, width, salt_len, &mut columns, &mut salts);
        i += 1;
    }
    if !ok {
        return None;
    }
    let mut given: Vec<Digest> = Vec::new();
    let mut g: usize = 0;
    while g < given_n && ok {
        match r.read_digest_words() {
            Some(w) => given.push(Digest { w }),
            None => ok = false,
        }
        g += 1;
    }
    if !ok {
        return None;
    }
    Some(Opening {
        columns,
        salts,
        given,
        main_width: s.main_width(),
        mask_width: s.mask_width(),
    })
}

fn compute_opening_leaves(
    s: &OracleTreeShape,
    list: &PositionList,
    o: &Opening,
) -> Option<Vec<Digest>> {
    let width = s.width();
    let salt_len = s.salt_bytes as usize;
    let expected_cols = try_opt!(list.len().checked_mul(width));
    let expected_salts = try_opt!(list.len().checked_mul(salt_len));
    if o.columns.len() != expected_cols || o.salts.len() != expected_salts {
        return None;
    }
    let lh = try_opt!(LeafHash::from_shape(s));
    let mut leaves: Vec<Digest> = Vec::new();
    let mut i: usize = 0;
    while i < list.len() {
        let mut col: Vec<GoldilocksF> = Vec::new();
        let col_base = i * width;
        let mut j: usize = 0;
        while j < width {
            col.push(o.columns[col_base + j]);
            j += 1;
        }
        let mut salt: Vec<u8> = Vec::new();
        let salt_base = i * salt_len;
        let mut k: usize = 0;
        while k < salt_len {
            salt.push(o.salts[salt_base + k]);
            k += 1;
        }
        let d = try_opt!(lh.hash_column(list.x[i], &col, &salt));
        leaves.push(d);
        i += 1;
    }
    Some(leaves)
}

/// Stateless verification of an oracle Merkle opening (matches `blk::check_opening` without `seen`).
pub fn check_opening(
    root: Digest,
    s: &OracleTreeShape,
    list: &PositionList,
    o: &Opening,
) -> bool {
    let leaves = match compute_opening_leaves(s, list, o) {
        Some(v) => v,
        None => return false,
    };
    tree_check(root, s.tree_shape(), list, &leaves, &o.given)
}

/// Stateful verification of an oracle Merkle opening against `TreeValues` (matches `blk::check_opening` with `seen`).
pub fn check_opening_recorded(
    root: Digest,
    s: &OracleTreeShape,
    list: &PositionList,
    o: &Opening,
    seen: &mut TreeValues,
) -> TreeCheckResult {
    let leaves = match compute_opening_leaves(s, list, o) {
        Some(v) => v,
        None => {
            return TreeCheckResult {
                passed: false,
                clashed: false,
            }
        }
    };
    tree_check_recorded(root, s.tree_shape(), list, &leaves, &o.given, seen)
}

// ---- LinBinding root verification (blocks/iop/lin.h lines 802-888) ----

/// Shape of the batch request binding tree (matches `blk::LinBindingShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinBindingShape {
    pub log_leaves: u32,
    pub salt_bytes: u64,
    pub non_zk: bool,
}

impl LinBindingShape {
    pub fn valid(&self) -> bool {
        self.log_leaves <= 48 && salt_length_valid(self.salt_bytes, self.non_zk)
    }
}

/// Verified binding tree root with its leaf capacity `2^log_leaves` (matches `blk::LinBindingRoot`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinBindingRoot {
    pub digest: Digest,
    pub places: u64,
}

/// Inner vertex hash of the binding tree under `Domain::BindingNode` (matches `blk::lin_binding_vertex`).
pub fn lin_binding_vertex(configuration: Digest, left: Digest, right: Digest) -> Option<Digest> {
    let tag = try_opt!(Tag::vertex(Domain::BindingNode, 0, configuration));
    vertex_hash(tag, left, right)
}

/// Leaf hash of the binding tree under `Domain::LeafBinding` (matches `blk::lin_binding_leaf`).
pub fn lin_binding_leaf(
    s: LinBindingShape,
    configuration: Digest,
    place: u64,
    seal: Digest,
    salt: &[u8],
) -> Option<Digest> {
    if !s.valid() || (salt.len() as u64) != s.salt_bytes {
        return None;
    }
    let tag = try_opt!(Tag::leaf(
        Domain::LeafBinding,
        0,
        configuration,
        4,
        s.salt_bytes,
        s.non_zk
    ));
    let idx = try_opt!(tree_index(s.log_leaves, place));
    leaf_hash_digest(tag, idx, seal, salt)
}

/// Parse a request's binding path from `r` and compute its `LinBindingRoot` (matches `blk::lin_binding_root`).
pub fn lin_binding_root(
    r: &mut SliceReader<'_>,
    s: LinBindingShape,
    configuration: Digest,
    seal: Digest,
) -> Option<LinBindingRoot> {
    if !s.valid() || configuration.is_zero() {
        r.refuse();
        return None;
    }
    let mut place = try_opt!(r.read_u64_le());
    if (place >> s.log_leaves) != 0 {
        r.refuse();
        return None;
    }
    let salt: Vec<u8> = if s.salt_bytes > 0 {
        try_opt!(r.read_bytes(s.salt_bytes as usize))
    } else {
        Vec::new()
    };
    let mut root = try_opt!(lin_binding_leaf(s, configuration, place, seal, &salt));
    let mut d = s.log_leaves;
    let mut ok = true;
    while d > 0 && ok {
        match r.read_digest_words() {
            Some(sib_w) => {
                let sibling = Digest { w: sib_w };
                let next = if (place & 1) == 1 {
                    lin_binding_vertex(configuration, sibling, root)
                } else {
                    lin_binding_vertex(configuration, root, sibling)
                };
                match next {
                    Some(v) => {
                        root = v;
                    }
                    None => {
                        ok = false;
                    }
                }
            }
            None => {
                ok = false;
            }
        }
        place >>= 1;
        d -= 1;
    }
    if !ok {
        return None;
    }
    Some(LinBindingRoot {
        digest: root,
        places: 1u64 << s.log_leaves,
    })
}
