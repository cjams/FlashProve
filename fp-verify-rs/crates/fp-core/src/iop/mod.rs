//! Core FlashProve IOP verifier primitives:
//! - `sumcheck`: Univariate polynomial evaluation, `Weight` functionals, hiding polynomial (`hp_*`),
//!   and plain/batched sumcheck verification (`blocks/iop/hp.h`, `vf_sumcheck_receive.h`).
//! - `psc`: Masked sumcheck (`PSC`), `MaskSlot`/`MaskLedger`, `LINE`, `AffForm` linear claim
//!   accumulator, and layered binary product-tree verification (`blocks/iop/{psc,line,mask}.h`,
//!   `vf_sumcheck_psc.h`, `vf_subproof_engine.h`).
//! - `lookup`: Multiset lookup-forest argument verifier with `< 2^32` `forest-keys` and
//!   `no-wrap-pin-forest` guards (`verifier/src/vf_lookup_argument.h`, `blocks/iop/lkp.h`).
//! - `smallness`: Approximate range check / smallness test primitives (`vf_smallness_test.h`,
//!   `vf_lookup_helpers.h`, `blocks/iop/rng.h`).
//! - `iopp`: Constrained interleaved-code RS-IOPP verifier (`SEND`, `FOLD`, `CS`, `BASE`)
//!   supporting both ZK (`r > 0`) and `non_zk` (`r == 0`) (`blocks/iop/{send,fold*,cs,base_case,iopp}.h`).
//! - `lin`: `BAT`, `SPLIT`, `FOLDEQ`, `LIN`, and `LINK` batching & cross-segment verification
//!   (`blocks/iop/{bat,split,foldeq,lin,link}.h`).
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

pub mod sumcheck;
pub mod psc;
pub mod lookup;
pub mod smallness;
pub mod iopp;
pub mod lin;
pub mod tensor;
pub mod context;
pub mod table_verify;

/// Unified pure-Copy error enum for `fp_core::iop`.
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum IopError {
    InvalidDegree,
    InvalidWeight,
    InvalidShape,
    InvalidRounds,
    ClaimMismatch,
    TranscriptRefused,
    InvalidCode,
    MaskCodeTooLong,
    StageCountInvalid,
    StageMismatch,
    OpeningFailed,
    OpeningClashed,
    SymbolMismatch,
    LinearCheckFailed,
    ForestCallsInvalid,
    ForestDepthInvalid,
    ForestTreesExceeded,
    ForestKeysExceeded,
    ForestNoWrapViolated,
    ForestBadCallShape,
    ForestBadRowValue,
    ForestBadPlanes,
    ForestOnlyPadding,
    ForestPubOverflow,
    SmallnessBoundsInvalid,
    SmallnessDigitMismatch,
    SmallnessTieMismatch,
    AllocationCapExceeded,
    LinkShapeInvalid,
    LinkPositionsInvalid,
    LinShapeInvalid,
}

pub use sumcheck::*;
pub use psc::*;
pub use lookup::*;
pub use smallness::*;
pub use iopp::*;
pub use lin::*;
