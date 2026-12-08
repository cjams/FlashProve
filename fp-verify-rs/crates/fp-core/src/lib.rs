//! `fp-core`: Pure-safe, `#![no_std]` + `alloc`, Aeneas-lifted FlashProve verifier core.
//!
//! Slice 4a modules:
//! - `macros`: Aeneas-safe `try_opt!` / `try_res!` (no `?` / `Try` external axioms)
//! - `reader`: Bounds-checked LE `SliceReader` with canonical Goldilocks field checks
//! - `field`: Goldilocks `F_p` (`p = 2^64 - 2^32 + 1`), `E = F_p[X]/(X^3 - 2)`, batch inversion, MLE/eq tables
//! - `hash`: BLAKE2b-512 `F`, `Tweak`, `Digest`, `Domain`, `Tag`, streaming `Hasher`, `LeafHash`, `EarlierHash`
//! - `code`: Reed-Solomon coset evaluation domains, short positions, generator rows, coset FFT, RS fold
//! - `tree`: Deduplicated Merkle batch-opening verification, `PositionList`, `OracleTreeShape`, `LinBinding`
//! - `chain`: Fiat-Shamir `Chain`, PoW verification, `record_seeds`, `VerifierTranscript`, `VerifierSession`
//!
//! Slice 4b modules:
//! - `params`: Strict `StrictLines` / `policy.txt` (ZK + StarkLens `non_zk`/`mi_*`) / `KL.bin` / `layout.txt` parsers, `Setting`, `Configured`, `h_par`
//! - `plan`: Key/entry/table sizing, work-bit & hash-call accounting, `ProofVerdict`, `IfTested`
//! - `key_stage`: `key.bin` / `leaf/<k>.bin` header + record parsing, `published_id` (Commitment ID), anchor-only vs. ZK leaf table resolution
//!
//! Slice 4c modules:
//! - `iop`: Core FlashProve IOP verifier primitives (`sumcheck`, `psc`, `lookup`, `smallness`, `iopp`, `lin`)
//! - `mi`: StarkLens white-box MI wire parsers & verifiers (`tap` `SLTP`/`SLTC`/`SLTAP`/`SLTGAMMA`, `steer` `SLST`/`SLSTEER` + 5 gate modes + strict causal order + rank-1 MLE eval)

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

#[macro_use]
pub mod macros;
pub mod reader;
pub mod field;
pub mod hash;
pub mod code;
pub mod tree;
pub mod chain;
pub mod params;
pub mod plan;
pub mod numbers;
pub mod configure;
pub mod key_stage;
pub mod iop;
pub mod mi;
pub mod layers;
