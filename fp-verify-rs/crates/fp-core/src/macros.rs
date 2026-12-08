//! Aeneas-friendly control-flow macros avoiding `core::ops::Try` (`?`).
//!
//! Per Phase 0 Spike Rule 2, `?` generates `Try::branch` / `FromResidual::from_residual`
//! external axioms in Aeneas. Expanding directly to plain `match` expressions lifts
//! transparently with zero external axioms.

#[macro_export]
macro_rules! try_opt {
    ($expr:expr) => {
        match $expr {
            Some(v) => v,
            None => return None,
        }
    };
}

#[macro_export]
macro_rules! try_res {
    ($expr:expr) => {
        match $expr {
            Ok(v) => v,
            Err(e) => return Err(e),
        }
    };
}
