//! Differential test harness and adversarial tamper test suite comparing
//! `fp-core` bit-for-bit against C++ `FlashProve/blocks/` reference vectors.

#![forbid(unsafe_code)]

pub mod vectors;
pub mod cpp_vectors;
