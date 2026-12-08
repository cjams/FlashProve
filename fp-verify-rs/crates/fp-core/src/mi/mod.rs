//! StarkLens white-box Mechanistic Interpretability (`MI_TAP` & `MI_STEER`) wire parsers,
//! cryptographic bindings, causal-order validators, deterministic integer gates, and
//! Goldilocks extension-field evaluators.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/prover/mi/plan_rounds.h` (`SLTP`, `SLTC`, `SLST`, `SLTAP`, `SLSTEER`, `SLTGAMMA`)
//! - `FlashProve/lean_mi/StarkLens/Tap.lean`
//! - `FlashProve/lean_mi/StarkLens/Steer.lean`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

pub mod tap;
pub mod steer;

pub use tap::*;
pub use steer::*;
