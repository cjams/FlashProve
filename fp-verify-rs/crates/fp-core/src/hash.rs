//! BLAKE2b-512 compression `F`, `Tweak`, `Digest`, `Domain`, `Tag`, streaming `Hasher`,
//! `LeafHash`, `ChainAbsorb`/`ChainPrefix`/`ChainCall`, PoW `work_test`, and `EarlierHash` (`Older`).
//!
//! Bit-for-bit aligned with `FlashProve/blocks/hash/{blake2b_f.h,domains.h,tweak.h,hash.h,older.h}`
//! and `FlashProve/verifier/src/vf_earlier_hash.h`.

use alloc::vec::Vec;
use crate::field::{GoldilocksE, GoldilocksF};

// ---- Constants ----

pub const DIGEST_BYTES: usize = 32;
pub const LABEL_BYTES: usize = 16;
pub const LABEL_WORDS: usize = 2;
pub const HASH_BLOCK_BYTES: usize = 128;
pub const SLAB_SYMBOLS: usize = 16;
pub const SALT_FLOOR_BYTES: u64 = 40;
pub const SALT_MOST_BYTES: u64 = 64;
pub const CHAIN_WORK_WORD: usize = 0;

/// Longest message accepted by `Hasher` including the 16-byte label (`2^32 - 128`).
pub const HASHER_MOST_BYTES: u64 = (1u64 << 32) - (HASH_BLOCK_BYTES as u64);

/// RFC 7693 Section 2.6 initialization vector.
pub const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// RFC 7693 Section 2.7 message schedule SIGMA (12 rounds x 16 indices).
pub const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

// ---- BLAKE2b-512 compression function F (blocks/hash/blake2b_f.h) ----

/// RFC 7693 Section 3.1 mixing function G on four words of the work vector.
#[inline(always)]
pub fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    let mut va = v[a];
    let mut vb = v[b];
    let mut vc = v[c];
    let mut vd = v[d];

    va = va.wrapping_add(vb).wrapping_add(x);
    vd = (vd ^ va).rotate_right(32);
    vc = vc.wrapping_add(vd);
    vb = (vb ^ vc).rotate_right(24);
    va = va.wrapping_add(vb).wrapping_add(y);
    vd = (vd ^ va).rotate_right(16);
    vc = vc.wrapping_add(vd);
    vb = (vb ^ vc).rotate_right(63);

    v[a] = va;
    v[b] = vb;
    v[c] = vc;
    v[d] = vd;
}

/// One BLAKE2b round (8 calls to G) using schedule row `s`.
#[inline(always)]
pub fn blake2b_round(v: &mut [u64; 16], m: &[u64; 16], s: &[usize; 16]) {
    blake2b_g(v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
    blake2b_g(v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
    blake2b_g(v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
    blake2b_g(v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
    blake2b_g(v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
    blake2b_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
    blake2b_g(v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
    blake2b_g(v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
}

/// BLAKE2b compression function `h := F(h, m, t_low, t_high, last)` (matches `blk::Blake2bF::F`).
pub fn blake2b_f(h: &mut [u64; 8], m: &[u64; 16], t_low: u64, t_high: u64, last: bool) {
    let mut v: [u64; 16] = [0u64; 16];
    let mut i: usize = 0;
    while i < 8 {
        v[i] = h[i];
        i += 1;
    }
    v[8] = BLAKE2B_IV[0];
    v[9] = BLAKE2B_IV[1];
    v[10] = BLAKE2B_IV[2];
    v[11] = BLAKE2B_IV[3];
    v[12] = BLAKE2B_IV[4] ^ t_low;
    v[13] = BLAKE2B_IV[5] ^ t_high;
    let f0: u64 = if last { 0xFFFF_FFFF_FFFF_FFFF } else { 0 };
    v[14] = BLAKE2B_IV[6] ^ f0;
    v[15] = BLAKE2B_IV[7];

    let mut r: usize = 0;
    while r < 12 {
        blake2b_round(&mut v, m, &BLAKE2B_SIGMA[r]);
        r += 1;
    }

    let mut j: usize = 0;
    while j < 8 {
        h[j] = h[j] ^ v[j] ^ v[j + 8];
        j += 1;
    }
}

/// Tweak passed to `Blake2bF::compress64` (matches `blk::Tweak`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Tweak {
    pub c0: u32,
    pub c1: u32,
    pub l: u32,
    pub num: u32,
    pub last: bool,
}

#[inline(always)]
pub fn tweak_step(s: u32) -> Tweak {
    Tweak {
        c0: 128u32.wrapping_mul(s.wrapping_add(1)),
        c1: 0,
        l: 0,
        num: 0,
        last: false,
    }
}

#[inline(always)]
pub fn tweak_last(bytes: u32) -> Tweak {
    Tweak {
        c0: bytes,
        c1: 0,
        l: 0,
        num: 0,
        last: true,
    }
}

#[inline(always)]
pub fn blake2b_compress64(h: &mut [u64; 8], m: &[u64; 16], t: Tweak) {
    let t_low = (t.c0 as u64) | ((t.c1 as u64) << 32);
    let t_high = (t.num as u64) | ((t.l as u64) << 32);
    blake2b_f(h, m, t_low, t_high, t.last);
}

pub fn blake2b_compress32(cv: &mut [u32; 16], block: &[u32; 32], t: Tweak) {
    let mut h: [u64; 8] = [0u64; 8];
    let mut m: [u64; 16] = [0u64; 16];
    let mut i: usize = 0;
    while i < 8 {
        h[i] = (cv[2 * i] as u64) | ((cv[2 * i + 1] as u64) << 32);
        i += 1;
    }
    let mut k: usize = 0;
    while k < 16 {
        m[k] = (block[2 * k] as u64) | ((block[2 * k + 1] as u64) << 32);
        k += 1;
    }
    blake2b_compress64(&mut h, &m, t);
    let mut j: usize = 0;
    while j < 8 {
        cv[2 * j] = h[j] as u32;
        cv[2 * j + 1] = (h[j] >> 32) as u32;
        j += 1;
    }
}

#[inline(always)]
pub fn blake2b_param_word0(digest_bytes: u32) -> u64 {
    (digest_bytes as u64) | (1u64 << 16) | (1u64 << 24)
}

pub fn blake2b_begin64(start: &[u32; 8], digest_bytes: u32) -> [u64; 8] {
    [
        BLAKE2B_IV[0] ^ blake2b_param_word0(digest_bytes),
        BLAKE2B_IV[1],
        BLAKE2B_IV[2],
        BLAKE2B_IV[3],
        BLAKE2B_IV[4] ^ ((start[0] as u64) | ((start[1] as u64) << 32)),
        BLAKE2B_IV[5] ^ ((start[2] as u64) | ((start[3] as u64) << 32)),
        BLAKE2B_IV[6] ^ ((start[4] as u64) | ((start[5] as u64) << 32)),
        BLAKE2B_IV[7] ^ ((start[6] as u64) | ((start[7] as u64) << 32)),
    ]
}

pub fn blake2b_begin32(start: &[u32; 8], digest_bytes: u32) -> [u32; 16] {
    let h = blake2b_begin64(start, digest_bytes);
    let mut cv: [u32; 16] = [0u32; 16];
    let mut i: usize = 0;
    while i < 8 {
        cv[2 * i] = h[i] as u32;
        cv[2 * i + 1] = (h[i] >> 32) as u32;
        i += 1;
    }
    cv
}

pub fn blake2b_first64() -> [u64; 8] {
    [
        BLAKE2B_IV[0] ^ blake2b_param_word0(64),
        BLAKE2B_IV[1],
        BLAKE2B_IV[2],
        BLAKE2B_IV[3],
        BLAKE2B_IV[4],
        BLAKE2B_IV[5],
        BLAKE2B_IV[6],
        BLAKE2B_IV[7],
    ]
}

pub fn blake2b_first32() -> [u32; 16] {
    let h = blake2b_first64();
    let mut cv: [u32; 16] = [0u32; 16];
    let mut i: usize = 0;
    while i < 8 {
        cv[2 * i] = h[i] as u32;
        cv[2 * i + 1] = (h[i] >> 32) as u32;
        i += 1;
    }
    cv
}

// ---- Digest (256-bit, eight u32 words in LE order) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Digest {
    pub w: [u32; 8],
}

impl Digest {
    #[inline(always)]
    pub fn zero() -> Self {
        Digest { w: [0u32; 8] }
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        let mut d: u32 = 0;
        let mut i: usize = 0;
        while i < 8 {
            d |= self.w[i];
            i += 1;
        }
        d == 0
    }

    #[inline(always)]
    pub fn eq_digest(&self, other: &Digest) -> bool {
        let mut d: u32 = 0;
        let mut i: usize = 0;
        while i < 8 {
            d |= self.w[i] ^ other.w[i];
            i += 1;
        }
        d == 0
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out: [u8; 32] = [0u8; 32];
        let mut i: usize = 0;
        while i < 8 {
            let word = self.w[i];
            let base = 4 * i;
            out[base] = (word & 0xFF) as u8;
            out[base + 1] = ((word >> 8) & 0xFF) as u8;
            out[base + 2] = ((word >> 16) & 0xFF) as u8;
            out[base + 3] = ((word >> 24) & 0xFF) as u8;
            i += 1;
        }
        out
    }

    pub fn from_bytes(bytes: &[u8; 32]) -> Self {
        let mut w: [u32; 8] = [0u32; 8];
        let mut i: usize = 0;
        while i < 8 {
            let base = 4 * i;
            w[i] = (bytes[base] as u32)
                | ((bytes[base + 1] as u32) << 8)
                | ((bytes[base + 2] as u32) << 16)
                | ((bytes[base + 3] as u32) << 24);
            i += 1;
        }
        Digest { w }
    }
}

// ---- Domain separation numbers (blocks/hash/domains.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Domain {
    ChainStart,
    ChainQuery,
    LeafMain,
    TreeNode,
    Statement,
    Parameters,
    TestCoins,
    Run,
    LeafBinding,
    LeafStoredMain,
    CoinInputs,
    Reserved,
    BindingNode,
    PublishedId,
}

pub fn domain_to_u32(d: Domain) -> u32 {
    match d {
        Domain::ChainStart => 160,
        Domain::ChainQuery => 162,
        Domain::LeafMain => 164,
        Domain::TreeNode => 166,
        Domain::Statement => 168,
        Domain::Parameters => 169,
        Domain::TestCoins => 171,
        Domain::Run => 172,
        Domain::LeafBinding => 173,
        Domain::LeafStoredMain => 174,
        Domain::CoinInputs => 176,
        Domain::Reserved => 177,
        Domain::BindingNode => 178,
        Domain::PublishedId => 179,
    }
}

pub fn domain_from_u32(v: u32) -> Option<Domain> {
    if v == 160 {
        Some(Domain::ChainStart)
    } else if v == 162 {
        Some(Domain::ChainQuery)
    } else if v == 164 {
        Some(Domain::LeafMain)
    } else if v == 166 {
        Some(Domain::TreeNode)
    } else if v == 168 {
        Some(Domain::Statement)
    } else if v == 169 {
        Some(Domain::Parameters)
    } else if v == 171 {
        Some(Domain::TestCoins)
    } else if v == 172 {
        Some(Domain::Run)
    } else if v == 173 {
        Some(Domain::LeafBinding)
    } else if v == 174 {
        Some(Domain::LeafStoredMain)
    } else if v == 176 {
        Some(Domain::CoinInputs)
    } else if v == 177 {
        Some(Domain::Reserved)
    } else if v == 178 {
        Some(Domain::BindingNode)
    } else if v == 179 {
        Some(Domain::PublishedId)
    } else {
        None
    }
}

pub fn domain_is_given_out(d: Domain) -> bool {
    match d {
        Domain::Reserved => false,
        _ => true,
    }
}

pub fn domain_start_in_tag(d: Domain) -> bool {
    match d {
        Domain::LeafMain
        | Domain::TreeNode
        | Domain::LeafBinding
        | Domain::LeafStoredMain
        | Domain::BindingNode => true,
        _ => false,
    }
}

pub fn domain_is_leaf(d: Domain) -> bool {
    match d {
        Domain::LeafMain | Domain::LeafBinding | Domain::LeafStoredMain => true,
        _ => false,
    }
}

pub fn domain_is_vertex(d: Domain) -> bool {
    match d {
        Domain::TreeNode | Domain::BindingNode => true,
        _ => false,
    }
}

pub fn domain_has_start(d: Domain) -> bool {
    if domain_start_in_tag(d) {
        return true;
    }
    match d {
        Domain::ChainQuery | Domain::TestCoins => true,
        _ => false,
    }
}

// ---- Salt & leaf geometry helpers ----

#[inline(always)]
pub fn salt_length_fits(salt_bytes: u64) -> bool {
    salt_bytes >= SALT_FLOOR_BYTES && salt_bytes <= SALT_MOST_BYTES && (salt_bytes % 8) == 0
}

#[inline(always)]
pub fn salt_length_fits_non_zk(salt_bytes: u64) -> bool {
    salt_bytes == 0 || salt_length_fits(salt_bytes)
}

#[inline(always)]
pub fn salt_length_valid(salt_bytes: u64, allow_zero_salt: bool) -> bool {
    if allow_zero_salt {
        salt_length_fits_non_zk(salt_bytes)
    } else {
        salt_length_fits(salt_bytes)
    }
}

/// Offset of a leaf's salt in the hashed string, counting the 16-byte label (matches `blk::leaf_salt_at`).
#[inline(always)]
pub fn leaf_salt_at(symbols: u64, salt_bytes: u64) -> u64 {
    let base = (LABEL_BYTES as u64).wrapping_add(8u64.wrapping_mul(symbols));
    let blk_sz = HASH_BLOCK_BYTES as u64;
    if (base % blk_sz).wrapping_add(salt_bytes) <= blk_sz {
        base
    } else {
        ((base / blk_sz).wrapping_add(1)).wrapping_mul(blk_sz)
    }
}

/// Total length of a leaf's hashed string, counting the 16-byte label (matches `blk::leaf_bytes`).
#[inline(always)]
pub fn leaf_bytes(symbols: u64, salt_bytes: u64) -> u64 {
    leaf_salt_at(symbols, salt_bytes).wrapping_add(salt_bytes)
}

/// Number of BLAKE2b compressions for `bytes` of payload plus 16-byte label (matches `blk::mode_calls`).
#[inline(always)]
pub fn mode_calls(bytes: u64) -> u64 {
    let blk_sz = HASH_BLOCK_BYTES as u64;
    ((LABEL_BYTES as u64)
        .wrapping_add(bytes)
        .wrapping_add(blk_sz - 1))
        / blk_sz
}

// ---- TagT (blocks/hash/hash.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Tag {
    pub word: u64,
    pub start: [u32; 8],
}

impl Tag {
    /// Non-tree tag (or `CHAIN_QUERY` with chain label in `tree`).
    pub fn plain(d: Domain, tree: u64) -> Option<Self> {
        if !domain_is_given_out(d) {
            return None;
        }
        let limit: u64 = match d {
            Domain::ChainQuery => 1u64 << 48,
            _ => 1u64 << 16,
        };
        if tree >= limit {
            return None;
        }
        if domain_start_in_tag(d) {
            return None;
        }
        Some(Tag {
            word: (domain_to_u32(d) as u64) | (tree << 16),
            start: [0u32; 8],
        })
    }

    /// Leaf tag encoding `(domain, tree, symbols, salt_bytes / 8)` and starting digest `from`.
    pub fn leaf(
        d: Domain,
        tree: u32,
        from: Digest,
        symbols: u64,
        salt_bytes: u64,
        allow_zero_salt: bool,
    ) -> Option<Self> {
        if !domain_is_leaf(d) || tree >= (1u32 << 16) {
            return None;
        }
        if symbols >= (1u64 << 24) {
            return None;
        }
        if !salt_length_valid(salt_bytes, allow_zero_salt) {
            return None;
        }
        if from.is_zero() {
            return None;
        }
        let word = (domain_to_u32(d) as u64)
            | ((tree as u64) << 16)
            | (symbols << 32)
            | ((salt_bytes / 8) << 56);
        Some(Tag {
            word,
            start: from.w,
        })
    }

    /// Inner-vertex tag encoding `(domain, tree = 0)` and starting digest `from`.
    pub fn vertex(d: Domain, tree: u32, from: Digest) -> Option<Self> {
        if !domain_start_in_tag(d) || domain_is_leaf(d) || tree >= (1u32 << 16) {
            return None;
        }
        if domain_is_vertex(d) && tree != 0 {
            return None;
        }
        if from.is_zero() {
            return None;
        }
        Some(Tag {
            word: (domain_to_u32(d) as u64) | ((tree as u64) << 16),
            start: from.w,
        })
    }

    #[inline(always)]
    pub fn symbols(&self) -> u64 {
        (self.word >> 32) & 0xFF_FFFF
    }

    #[inline(always)]
    pub fn salt_bytes(&self) -> u64 {
        8u64.wrapping_mul(self.word >> 56)
    }

    #[inline(always)]
    pub fn domain(&self) -> Option<Domain> {
        domain_from_u32((self.word & 0xFFFF) as u32)
    }
}

// ---- ChainPrefix & ChainCall ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ChainPrefix {
    pub cv: [u32; 16],
    pub block: [u32; 32],
    pub fill: u32,
    pub steps: u32,
}

impl ChainPrefix {
    pub fn zero() -> Self {
        ChainPrefix {
            cv: [0u32; 16],
            block: [0u32; 32],
            fill: 0,
            steps: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ChainCall {
    pub w: [u64; 8],
}

/// Half 0 or half 1 (32-byte `Digest`) of a 64-byte `ChainCall` (matches `blk::chain_block`).
pub fn chain_block(c: &ChainCall, half: usize) -> Digest {
    let base = if half == 0 { 0usize } else { 4usize };
    let mut w: [u32; 8] = [0u32; 8];
    let mut i: usize = 0;
    while i < 4 {
        let word = c.w[base + i];
        w[2 * i] = word as u32;
        w[2 * i + 1] = (word >> 32) as u32;
        i += 1;
    }
    Digest { w }
}

// ---- Streaming Hasher (blocks/hash/hash.h: HasherT<Blake2bF>) ----

#[inline(always)]
fn load_le64(buf: &[u8], off: usize) -> u64 {
    (buf[off] as u64)
        | ((buf[off + 1] as u64) << 8)
        | ((buf[off + 2] as u64) << 16)
        | ((buf[off + 3] as u64) << 24)
        | ((buf[off + 4] as u64) << 32)
        | ((buf[off + 5] as u64) << 40)
        | ((buf[off + 6] as u64) << 48)
        | ((buf[off + 7] as u64) << 56)
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Hasher {
    h: [u64; 8],
    t: u64,
    leaf: u64,
    buf: [u8; 128],
    buflen: u32,
    finished: bool,
    is_chain_query: bool,
}

impl Hasher {
    fn init(tag: Tag, index: u64, start: &[u32; 8], digest_bytes: u32) -> Option<Self> {
        if (index >> 63) != 0 {
            return None;
        }
        let d = try_opt!(tag.domain());
        let leaf = if domain_is_leaf(d) {
            leaf_bytes(tag.symbols(), tag.salt_bytes())
        } else {
            0
        };
        let is_chain_query = match d {
            Domain::ChainQuery => true,
            _ => false,
        };
        let mut h = Hasher {
            h: blake2b_begin64(start, digest_bytes),
            t: 0,
            leaf,
            buf: [0u8; 128],
            buflen: 0,
            finished: false,
            is_chain_query,
        };
        if !h.push_u64(tag.word) {
            return None;
        }
        if !h.push_u64(index) {
            return None;
        }
        Some(h)
    }

    /// Begins `H(tag, index, tag.start; bytes)` (32-byte digest).
    pub fn new(tag: Tag, index: u64) -> Option<Self> {
        let d = try_opt!(tag.domain());
        if domain_has_start(d) && !domain_start_in_tag(d) {
            return None;
        }
        Self::init(tag, index, &tag.start, DIGEST_BYTES as u32)
    }

    /// Begins `H(tag, index, start; bytes)` for `CHAIN_QUERY` (64-byte digest) or `TEST_COINS` (32-byte digest).
    pub fn with_start(tag: Tag, index: u64, start: Digest) -> Option<Self> {
        let d = try_opt!(tag.domain());
        if !domain_has_start(d) || domain_start_in_tag(d) {
            return None;
        }
        let digest_bytes: u32 = match d {
            Domain::ChainQuery => 64,
            _ => DIGEST_BYTES as u32,
        };
        Self::init(tag, index, &start.w, digest_bytes)
    }

    fn clear_buf(&mut self) {
        let mut i: usize = 0;
        while i < HASH_BLOCK_BYTES {
            self.buf[i] = 0;
            i += 1;
        }
    }

    fn compress_buf(&mut self, tweak: Tweak) {
        let mut m: [u64; 16] = [0u64; 16];
        let mut i: usize = 0;
        while i < 16 {
            m[i] = load_le64(&self.buf, i * 8);
            i += 1;
        }
        blake2b_compress64(&mut self.h, &m, tweak);
    }

    fn compress_slice_block(&mut self, data: &[u8], off: usize, tweak: Tweak) {
        let mut m: [u64; 16] = [0u64; 16];
        let mut i: usize = 0;
        while i < 16 {
            m[i] = load_le64(data, off + i * 8);
            i += 1;
        }
        blake2b_compress64(&mut self.h, &m, tweak);
    }

    /// Append bytes (matches `HasherT::push`). Keeps full buffer uncompressed until more bytes arrive.
    pub fn push_bytes(&mut self, data: &[u8]) -> bool {
        let mut inlen = data.len();
        if inlen == 0 {
            return true;
        }
        if self.finished {
            return false;
        }
        let used = self.t.wrapping_add(self.buflen as u64);
        if used > HASHER_MOST_BYTES || (inlen as u64) > (HASHER_MOST_BYTES - used) {
            return false;
        }
        let mut in_off: usize = 0;
        let left = self.buflen as usize;
        let fill = HASH_BLOCK_BYTES - left;
        if inlen > fill {
            self.buflen = 0;
            let mut k: usize = 0;
            while k < fill {
                self.buf[left + k] = data[in_off + k];
                k += 1;
            }
            self.t = self.t.wrapping_add(HASH_BLOCK_BYTES as u64);
            let step_idx = ((self.t / (HASH_BLOCK_BYTES as u64)) - 1) as u32;
            self.compress_buf(tweak_step(step_idx));
            self.clear_buf();
            in_off += fill;
            inlen -= fill;
            while inlen > HASH_BLOCK_BYTES {
                self.t = self.t.wrapping_add(HASH_BLOCK_BYTES as u64);
                let s_idx = ((self.t / (HASH_BLOCK_BYTES as u64)) - 1) as u32;
                self.compress_slice_block(data, in_off, tweak_step(s_idx));
                in_off += HASH_BLOCK_BYTES;
                inlen -= HASH_BLOCK_BYTES;
            }
        }
        let dst_off = self.buflen as usize;
        let mut j: usize = 0;
        while j < inlen {
            self.buf[dst_off + j] = data[in_off + j];
            j += 1;
        }
        self.buflen += inlen as u32;
        true
    }

    pub fn push_u32(&mut self, x: u32) -> bool {
        let b: [u8; 4] = [
            (x & 0xFF) as u8,
            ((x >> 8) & 0xFF) as u8,
            ((x >> 16) & 0xFF) as u8,
            ((x >> 24) & 0xFF) as u8,
        ];
        self.push_bytes(&b)
    }

    pub fn push_u64(&mut self, x: u64) -> bool {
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
        self.push_bytes(&b)
    }

    pub fn push_f(&mut self, x: GoldilocksF) -> bool {
        self.push_u64(x.0)
    }

    pub fn push_e(&mut self, x: GoldilocksE) -> bool {
        if !self.push_u64(x.0[0]) {
            return false;
        }
        if !self.push_u64(x.0[1]) {
            return false;
        }
        self.push_u64(x.0[2])
    }

    pub fn push_digest(&mut self, d: Digest) -> bool {
        let mut i: usize = 0;
        while i < 8 {
            if !self.push_u32(d.w[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Number of payload bytes pushed so far (excluding the 16-byte label).
    #[inline(always)]
    pub fn bytes(&self) -> u64 {
        self.t.wrapping_add(self.buflen as u64).wrapping_sub(LABEL_BYTES as u64)
    }

    /// Finalize and return the 32-byte digest (matches `HasherT::finish`; refuses `Domain::ChainQuery`).
    pub fn finish(&mut self) -> Option<Digest> {
        if self.finished || self.is_chain_query {
            return None;
        }
        let total = self.t.wrapping_add(self.buflen as u64);
        if self.leaf != 0 && total != self.leaf {
            return None;
        }
        self.t = total;
        self.finished = true;
        self.compress_buf(tweak_last(self.t as u32));
        self.clear_buf();
        self.buflen = 0;
        let mut w: [u32; 8] = [0u32; 8];
        let mut i: usize = 0;
        while i < 4 {
            w[2 * i] = self.h[i] as u32;
            w[2 * i + 1] = (self.h[i] >> 32) as u32;
            i += 1;
        }
        Some(Digest { w })
    }

    /// Hand over chaining state before appending the call number and nonce
    /// (matches `HasherT::before_nonce`; requires `Domain::ChainQuery`).
    pub fn before_nonce(&mut self) -> Option<ChainPrefix> {
        if self.finished || !self.is_chain_query {
            return None;
        }
        self.finished = true;
        let payload_bytes = self.bytes();
        if payload_bytes == 0 || (self.buflen % 8) != 0 || self.buflen < 8 {
            return None;
        }
        let last_word = load_le64(&self.buf, (self.buflen as usize) - 8);
        if (last_word >> 16) != 0 {
            return None;
        }
        let mut out = ChainPrefix::zero();
        out.steps = (self.t / (HASH_BLOCK_BYTES as u64)) as u32;
        out.fill = self.buflen;
        let mut i: usize = 0;
        while i < 16 {
            let w = load_le64(&self.buf, i * 8);
            out.block[2 * i] = w as u32;
            out.block[2 * i + 1] = (w >> 32) as u32;
            i += 1;
        }
        let mut j: usize = 0;
        while j < 8 {
            out.cv[2 * j] = self.h[j] as u32;
            out.cv[2 * j + 1] = (self.h[j] >> 32) as u32;
            j += 1;
        }
        self.t = self.t.wrapping_add(self.buflen as u64);
        self.clear_buf();
        self.buflen = 0;
        Some(out)
    }
}

// ---- Two-digest hashes, vertices, run_value, leaves ----

/// Single-block compression of `(tag, index, left, right)` (matches `blk::two_digests`).
pub fn two_digests(tag: Tag, index: u64, left: Digest, right: Digest) -> Option<Digest> {
    let d = try_opt!(tag.domain());
    if domain_has_start(d) && !domain_start_in_tag(d) {
        return None;
    }
    if (index >> 63) != 0 {
        return None;
    }
    let mut cv = blake2b_begin32(&tag.start, DIGEST_BYTES as u32);
    let mut m: [u32; 32] = [0u32; 32];
    m[0] = tag.word as u32;
    m[1] = (tag.word >> 32) as u32;
    m[2] = index as u32;
    m[3] = (index >> 32) as u32;
    let mut i: usize = 0;
    while i < 8 {
        m[4 + i] = left.w[i];
        m[12 + i] = right.w[i];
        i += 1;
    }
    blake2b_compress32(&mut cv, &m, tweak_last((LABEL_BYTES + 64) as u32));
    let mut w: [u32; 8] = [0u32; 8];
    let mut j: usize = 0;
    while j < 8 {
        w[j] = cv[j];
        j += 1;
    }
    Some(Digest { w })
}

/// Non-vertex two-digest hash (matches `blk::node`).
pub fn node_hash(tag: Tag, index: u64, left: Digest, right: Digest) -> Option<Digest> {
    let d = try_opt!(tag.domain());
    if domain_is_vertex(d) {
        return None;
    }
    two_digests(tag, index, left, right)
}

/// Merkle inner vertex hash under `TREE_NODE` or `BINDING_NODE` (matches `blk::vertex`).
pub fn vertex_hash(tag: Tag, left: Digest, right: Digest) -> Option<Digest> {
    let d = try_opt!(tag.domain());
    if !domain_is_vertex(d) {
        return None;
    }
    two_digests(tag, 0, left, right)
}

/// Convenience wrapper for `TREE_NODE` vertex hash with starting digest `start`.
pub fn vertex_with_start(left: Digest, right: Digest, start: Digest) -> Option<Digest> {
    let tag = try_opt!(Tag::vertex(Domain::TreeNode, 0, start));
    two_digests(tag, 0, left, right)
}

/// Run value `H(RUN, label; parameters, random_bytes)` (matches `blk::run_value`).
pub fn run_value(label: u64, parameters: Digest, random_bytes: Digest) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Run, 0));
    node_hash(tag, label, parameters, random_bytes)
}

fn leaf_end(h: &mut Hasher, tag: Tag, count: usize, salt: &[u8]) -> Option<Digest> {
    let d = try_opt!(tag.domain());
    let salt_bytes = salt.len() as u64;
    if !domain_is_leaf(d) || (count as u64) != tag.symbols() || salt_bytes != tag.salt_bytes() {
        return None;
    }
    let target = leaf_salt_at(count as u64, salt_bytes);
    let mut at = (LABEL_BYTES as u64).wrapping_add(8u64.wrapping_mul(count as u64));
    let mut ok = true;
    while at < target && ok {
        ok = h.push_u64(0);
        at = at.wrapping_add(8);
    }
    if !ok {
        return None;
    }
    if !salt.is_empty() {
        if !h.push_bytes(salt) {
            return None;
        }
    }
    h.finish()
}

/// Hash a leaf of field-element symbols and optional salt (supports both ZK salted and `non_zk` `salt = []`).
pub fn leaf_hash_f(tag: Tag, index: u64, symbols: &[GoldilocksF], salt: &[u8]) -> Option<Digest> {
    let mut h = try_opt!(Hasher::new(tag, index));
    let mut i: usize = 0;
    while i < symbols.len() {
        if !h.push_f(symbols[i]) {
            return None;
        }
        i += 1;
    }
    leaf_end(&mut h, tag, symbols.len(), salt)
}

/// Hash a leaf whose content is one 32-byte digest (4 symbols) and optional salt (matches `blk::leaf(..., Digest, ...)`).
pub fn leaf_hash_digest(tag: Tag, index: u64, content: Digest, salt: &[u8]) -> Option<Digest> {
    let mut h = try_opt!(Hasher::new(tag, index));
    if !h.push_digest(content) {
        return None;
    }
    leaf_end(&mut h, tag, 4, salt)
}

/// Test/toy PRNG helper `H(TEST_COINS, counter, start = seed; "")` (matches `blk::test_coins`).
pub fn test_coins(seed: Digest, counter: u64) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::TestCoins, 0));
    let mut h = try_opt!(Hasher::with_start(tag, counter, seed));
    h.finish()
}

// ---- Fiat-Shamir round call & proof-of-work test ----

/// Call `j` of a Fiat-Shamir round from `ChainPrefix` and `nonce` (matches `blk::chain_call`).
pub fn chain_call(p: &ChainPrefix, nonce: u64, j: u64) -> Option<ChainCall> {
    if (j >> 48) != 0 {
        return None;
    }
    if (p.fill % 8) != 0 || p.fill < 8 || p.fill > (HASH_BLOCK_BYTES as u32) {
        return None;
    }
    let at: usize = (p.fill / 4) as usize;
    let mut cv: [u32; 16] = p.cv;
    let mut m: [u32; 32] = p.block;
    m[at - 2] |= (j << 16) as u32;
    m[at - 1] |= (j >> 16) as u32;
    if at < 32 {
        m[at] = nonce as u32;
        m[at + 1] = (nonce >> 32) as u32;
    }
    let bytes = p
        .steps
        .wrapping_mul(HASH_BLOCK_BYTES as u32)
        .wrapping_add(p.fill)
        .wrapping_add(8);
    if at == 32 {
        blake2b_compress32(&mut cv, &m, tweak_step(p.steps));
        let mut next_m: [u32; 32] = [0u32; 32];
        next_m[0] = nonce as u32;
        next_m[1] = (nonce >> 32) as u32;
        blake2b_compress32(&mut cv, &next_m, tweak_last(bytes));
    } else {
        blake2b_compress32(&mut cv, &m, tweak_last(bytes));
    }
    let mut w: [u64; 8] = [0u64; 8];
    let mut i: usize = 0;
    while i < 8 {
        w[i] = (cv[2 * i] as u64) | ((cv[2 * i + 1] as u64) << 32);
        i += 1;
    }
    Some(ChainCall { w })
}

/// True iff the low `bits` bits of `word` are zero (`bits <= 64`, matches `blk::work_test`).
pub fn work_test(word: u64, bits: u32) -> Option<bool> {
    if bits > 64 {
        return None;
    }
    if bits == 0 {
        return Some(true);
    }
    Some((word << (64 - bits)) == 0)
}

/// Work test on call 0 of a round query (matches `blk::chain_work_passes`).
pub fn chain_work_passes(p: &ChainPrefix, nonce: u64, bits: u32) -> Option<bool> {
    let c = try_opt!(chain_call(p, nonce, 0));
    work_test(c.w[CHAIN_WORK_WORD], bits)
}

// ---- EarlierHash / Older format hash modes (blocks/hash/older.h & vf_earlier_hash.h) ----

pub const EARLIER_TH_LIST: u32 = 10;
pub const EARLIER_TH_UPPER: u32 = 11;
pub const EARLIER_TABLE_STEP: u32 = 130;
pub const EARLIER_TABLE_END: u32 = 131;
pub const EARLIER_TABLE_NODE: u32 = 132;
pub const EARLIER_PIECE: usize = 128; // 16 * 8 u32 words
pub const EARLIER_SLAB: usize = 16;

/// Bare call `C(cv; block; c0, c1; num)` (`Older::bare`).
pub fn earlier_bare(cv: &mut [u32; 16], m: &[u32; 32], c0: u32, c1: u32, num: u32) -> bool {
    if (num & 0xFFFF) >= 160 {
        return false;
    }
    blake2b_compress32(
        cv,
        m,
        Tweak {
            c0,
            c1,
            l: 0,
            num,
            last: false,
        },
    );
    true
}

/// Full 16-word state of `H(num; w[0..L))` (`Older::list_state` / `earlier_hash_h_state`).
pub fn earlier_list_state(num: u32, w: &[u32]) -> Option<[u32; 16]> {
    let len = w.len() as u64;
    if (len >> 32) != 0 || (num & 0xFFFF) >= 160 {
        return None;
    }
    let mut state = blake2b_first32();
    let blocks: u64 = if len == 0 { 1 } else { (len + 31) / 32 };
    let mut b: u64 = 0;
    while b < blocks {
        let mut m: [u32; 32] = [0u32; 32];
        let mut i: usize = 0;
        while i < 32 {
            let idx = (b * 32) + (i as u64);
            if idx < len {
                m[i] = w[idx as usize];
            }
            i += 1;
        }
        let is_last = b + 1 == blocks;
        let fed: u64 = if is_last {
            4u64.wrapping_mul(len)
        } else {
            128u64.wrapping_mul(b + 1)
        };
        blake2b_compress32(
            &mut state,
            &m,
            Tweak {
                c0: fed as u32,
                c1: (fed >> 32) as u32,
                l: len as u32,
                num,
                last: is_last,
            },
        );
        b += 1;
    }
    Some(state)
}

/// First 8 words (`Digest`) of `H(num; w)` (`Older::list_digest` / `earlier_hash_h_digest`).
pub fn earlier_list_digest(num: u32, w: &[u32]) -> Option<Digest> {
    let s = try_opt!(earlier_list_state(num, w));
    let mut out: [u32; 8] = [0u32; 8];
    let mut i: usize = 0;
    while i < 8 {
        out[i] = s[i];
        i += 1;
    }
    Some(Digest { w: out })
}

fn earlier_tree_hash_level(num: u32, src: &[u32]) -> Option<Vec<u32>> {
    let have = src.len();
    let pieces = if have == 0 {
        0
    } else {
        ((have - 1) / EARLIER_PIECE) + 1
    };
    let mut next: Vec<u32> = Vec::new();
    let mut c: usize = 0;
    let mut ok = true;
    while c < pieces && ok {
        let start = c * EARLIER_PIECE;
        let rem = have - start;
        let chunk_len = if rem < EARLIER_PIECE {
            rem
        } else {
            EARLIER_PIECE
        };
        let mut chunk: Vec<u32> = Vec::new();
        let mut k: usize = 0;
        while k < chunk_len {
            chunk.push(src[start + k]);
            k += 1;
        }
        match earlier_list_digest(num, &chunk) {
            Some(d) => {
                let mut j: usize = 0;
                while j < 8 {
                    next.push(d.w[j]);
                    j += 1;
                }
            }
            None => {
                ok = false;
            }
        }
        c += 1;
    }
    if ok {
        Some(next)
    } else {
        None
    }
}

/// Tree hash `TH(w)` over 32-bit words (`Older::tree_hash` / `vf_common.h::TH`).
pub fn earlier_tree_hash(w: &[u32]) -> Option<Digest> {
    if w.len() < 8 {
        return None;
    }
    let mut now = try_opt!(earlier_tree_hash_level(EARLIER_TH_LIST, w));
    let mut ok = true;
    while now.len() > 8 && ok {
        match earlier_tree_hash_level(EARLIER_TH_UPPER, &now) {
            Some(next) => {
                now = next;
            }
            None => {
                ok = false;
            }
        }
    }
    if !ok || now.len() < 8 {
        return None;
    }
    let mut out: [u32; 8] = [0u32; 8];
    let mut i: usize = 0;
    while i < 8 {
        out[i] = now[i];
        i += 1;
    }
    Some(Digest { w: out })
}

/// Older format leaf hash (`Older::leaf`), supporting arbitrary `salt: [u64; 5]` (or all zeros for non-ZK).
pub fn earlier_leaf(
    sym: &[u64],
    salt: &[u64; 5],
    ln: u32,
    tree: u32,
    index: u64,
    step_num: u32,
    end_num: u32,
) -> Option<Digest> {
    if sym.len() > 0xFFFF_FFE0 {
        return None;
    }
    let rows = sym.len() as u32;
    let mut s = blake2b_first32();
    let slabs = (rows + 15) / 16;
    let mut b: u32 = 0;
    while b < slabs {
        let mut m: [u32; 32] = [0u32; 32];
        let mut q: usize = 0;
        while q < EARLIER_SLAB {
            let idx = (b as usize) * EARLIER_SLAB + q;
            let val = if idx < sym.len() { sym[idx] } else { 0u64 };
            m[2 * q] = val as u32;
            m[2 * q + 1] = (val >> 32) as u32;
            q += 1;
        }
        if !earlier_bare(&mut s, &m, b, 0, step_num) {
            return None;
        }
        b += 1;
    }
    let mut end_m: [u32; 32] = [0u32; 32];
    let mut x: usize = 0;
    while x < 5 {
        end_m[2 * x] = salt[x] as u32;
        end_m[2 * x + 1] = (salt[x] >> 32) as u32;
        x += 1;
    }
    end_m[10] = rows;
    end_m[11] = ln;
    end_m[12] = tree;
    end_m[13] = index as u32;
    end_m[14] = (index >> 32) as u32;
    if !earlier_bare(&mut s, &end_m, slabs, 0, end_num) {
        return None;
    }
    let mut out: [u32; 8] = [0u32; 8];
    let mut i: usize = 0;
    while i < 8 {
        out[i] = s[i];
        i += 1;
    }
    Some(Digest { w: out })
}

/// Older format inner node hash (`Older::node`).
pub fn earlier_node(left: Digest, right: Digest, level: u32, place: u64, num: u32) -> Option<Digest> {
    if level < 1 || (place >> 32) != 0 {
        return None;
    }
    let mut s = blake2b_first32();
    let mut m: [u32; 32] = [0u32; 32];
    let mut i: usize = 0;
    while i < 8 {
        m[i] = left.w[i];
        m[8 + i] = right.w[i];
        i += 1;
    }
    if !earlier_bare(&mut s, &m, place as u32, level, num) {
        return None;
    }
    let mut out: [u32; 8] = [0u32; 8];
    let mut j: usize = 0;
    while j < 8 {
        out[j] = s[j];
        j += 1;
    }
    Some(Digest { w: out })
}
