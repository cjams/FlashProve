//! Bounds-checked little-endian byte-slice reader (`SliceReader`) with sticky failure state.
//!
//! Zero panics on arbitrary malformed `&[u8]` slices. Mirrors `blk::Reader` in
//! `FlashProve/blocks/iop/message.h` plus signed/narrow LE helpers (`u8`, `u16`, `u32`,
//! `u64`, `i16`, `i32`, `i64`, `bytes`, `expect_magic`, canonical `F`, canonical `E`, `Digest`).

use alloc::vec::Vec;
use crate::field::{GoldilocksE, GoldilocksF};

/// Bounds-checked cursor over an immutable byte slice with sticky refusal flag.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct SliceReader<'a> {
    pub buf: &'a [u8],
    pub pos: usize,
    pub failed: bool,
}

impl<'a> SliceReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        SliceReader {
            buf,
            pos: 0,
            failed: false,
        }
    }

    /// True iff no read has failed and `refuse()` has not been called.
    #[inline(always)]
    pub fn is_ok(&self) -> bool {
        !self.failed
    }

    /// Remaining unread bytes (0 if `pos >= buf.len()`).
    #[inline(always)]
    pub fn remaining(&self) -> usize {
        if self.pos <= self.buf.len() {
            self.buf.len() - self.pos
        } else {
            0
        }
    }

    /// True iff `ok()` and every byte of `buf` has been consumed (`blk::Reader::at_end`).
    #[inline(always)]
    pub fn at_end(&self) -> bool {
        !self.failed && self.pos == self.buf.len()
    }

    /// Permanently mark this reader as failed (`blk::Reader::refuse`).
    #[inline(always)]
    pub fn refuse(&mut self) {
        self.failed = true;
    }

    pub fn read_u8(&mut self) -> Option<u8> {
        if self.failed || self.remaining() < 1 {
            self.failed = true;
            return None;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Some(b)
    }

    pub fn read_u16_le(&mut self) -> Option<u16> {
        if self.failed || self.remaining() < 2 {
            self.failed = true;
            return None;
        }
        let p = self.pos;
        let b0 = self.buf[p] as u16;
        let b1 = self.buf[p + 1] as u16;
        self.pos = p + 2;
        Some(b0 | (b1 << 8))
    }

    pub fn read_i16_le(&mut self) -> Option<i16> {
        let v = try_opt!(self.read_u16_le());
        Some(v as i16)
    }

    pub fn read_u32_le(&mut self) -> Option<u32> {
        if self.failed || self.remaining() < 4 {
            self.failed = true;
            return None;
        }
        let p = self.pos;
        let b0 = self.buf[p] as u32;
        let b1 = self.buf[p + 1] as u32;
        let b2 = self.buf[p + 2] as u32;
        let b3 = self.buf[p + 3] as u32;
        self.pos = p + 4;
        Some(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }

    pub fn read_i32_le(&mut self) -> Option<i32> {
        let v = try_opt!(self.read_u32_le());
        Some(v as i32)
    }

    pub fn read_u64_le(&mut self) -> Option<u64> {
        if self.failed || self.remaining() < 8 {
            self.failed = true;
            return None;
        }
        let lo = try_opt!(self.read_u32_le()) as u64;
        let hi = try_opt!(self.read_u32_le()) as u64;
        Some(lo | (hi << 32))
    }

    pub fn read_i64_le(&mut self) -> Option<i64> {
        let v = try_opt!(self.read_u64_le());
        Some(v as i64)
    }

    /// Read a `1..=8`-byte little-endian unsigned integer (used for proof-of-work nonces).
    pub fn read_u64_le_n(&mut self, n_bytes: usize) -> Option<u64> {
        if self.failed || n_bytes == 0 || n_bytes > 8 || self.remaining() < n_bytes {
            self.failed = true;
            return None;
        }
        let p = self.pos;
        let mut out: u64 = 0;
        let mut i: usize = 0;
        while i < n_bytes {
            out |= (self.buf[p + i] as u64) << ((8 * i) as u32);
            i += 1;
        }
        self.pos = p + n_bytes;
        Some(out)
    }

    /// Copy `n` bytes into a newly allocated `Vec<u8>`.
    pub fn read_bytes(&mut self, n: usize) -> Option<Vec<u8>> {
        if self.failed || self.remaining() < n {
            self.failed = true;
            return None;
        }
        let p = self.pos;
        let mut out: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < n {
            out.push(self.buf[p + i]);
            i += 1;
        }
        self.pos = p + n;
        Some(out)
    }

    /// Copy `dst.len()` bytes directly into `dst`.
    pub fn read_bytes_into(&mut self, dst: &mut [u8]) -> bool {
        let n = dst.len();
        if self.failed || self.remaining() < n {
            self.failed = true;
            return false;
        }
        let p = self.pos;
        let mut i: usize = 0;
        while i < n {
            dst[i] = self.buf[p + i];
            i += 1;
        }
        self.pos = p + n;
        true
    }

    /// Verify and consume an exact byte-string magic prefix.
    pub fn expect_magic(&mut self, magic: &[u8]) -> bool {
        let n = magic.len();
        if self.failed || self.remaining() < n {
            self.failed = true;
            return false;
        }
        let p = self.pos;
        let mut i: usize = 0;
        while i < n {
            if self.buf[p + i] != magic[i] {
                self.failed = true;
                return false;
            }
            i += 1;
        }
        self.pos = p + n;
        true
    }

    /// Verify and consume a 4-byte magic prefix.
    pub fn expect_magic4(&mut self, m0: u8, m1: u8, m2: u8, m3: u8) -> bool {
        if self.failed || self.remaining() < 4 {
            self.failed = true;
            return false;
        }
        let p = self.pos;
        if self.buf[p] != m0
            || self.buf[p + 1] != m1
            || self.buf[p + 2] != m2
            || self.buf[p + 3] != m3
        {
            self.failed = true;
            return false;
        }
        self.pos = p + 4;
        true
    }

    /// Read a canonical Goldilocks base field element (`< P_W`), failing if non-canonical.
    pub fn read_f(&mut self) -> Option<GoldilocksF> {
        let w = try_opt!(self.read_u64_le());
        match GoldilocksF::from_word(w) {
            Some(f) => Some(f),
            None => {
                self.failed = true;
                None
            }
        }
    }

    /// Read a canonical cubic extension field element (all 3 limbs `< P_W`), failing if any limb is non-canonical.
    pub fn read_e(&mut self) -> Option<GoldilocksE> {
        let c0 = try_opt!(self.read_f());
        let c1 = try_opt!(self.read_f());
        let c2 = try_opt!(self.read_f());
        Some(GoldilocksE([c0.0, c1.0, c2.0]))
    }

    /// Read a 32-byte digest as `[u32; 8]` (little-endian words).
    pub fn read_digest_words(&mut self) -> Option<[u32; 8]> {
        if self.failed || self.remaining() < 32 {
            self.failed = true;
            return None;
        }
        let mut w: [u32; 8] = [0u32; 8];
        let mut i: usize = 0;
        while i < 8 {
            w[i] = try_opt!(self.read_u32_le());
            i += 1;
        }
        Some(w)
    }
}
