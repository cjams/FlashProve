//! Transformer verifier layers and end-to-end proof verification stages (`fp-core` Slice 4d).
//!
//! - `weights`: Weight-matrix layout (`WsLay`), `WfShape` derivation, and pending weight claims.
//! - `key_verify`: Full cryptographic verification of `ivk/key.bin` and `ivk/leaf/<k>.bin`.
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

pub mod weights;
pub mod key_verify;
pub mod req_frame;
pub mod subproof;
pub mod lookup_small;
pub mod model;
pub mod group;
pub mod attention;
pub mod head;
pub mod verify;
