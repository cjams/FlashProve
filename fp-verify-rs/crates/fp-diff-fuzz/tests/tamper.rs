//! Adversarial negative & tamper tests for `fp-core` (Slice 4a):
//! - Non-canonical field encodings (`>= p`)
//! - Truncation at every byte offset & trailing garbage
//! - Single-bit flips in every byte of ZK and non-ZK Merkle openings
//! - Flipped siblings, cross-opening `TreeValues` clashes + clean rollback
//! - Duplicate / unsorted / out-of-range / empty `PositionList`s
//! - Invalid `LinBinding` paths & forbidden zero-salt when `non_zk = false`
//! - Bad PoW nonces, nonzero nonce with `work_bits = 0`, invalid `Code` parameters

use fp_core::chain::{Chain, ChainKind, FirstQuery, VerifierTranscript};
use fp_core::code::{generator_row_message, generator_row_tail, rs_fold_pair, Code, MAX_MATERIALIZE_LOG_N};
use fp_core::field::{product_table, GoldilocksE, GoldilocksF, MAX_PRODUCT_TABLE_LEN, P_W};
use fp_core::hash::{Digest, Domain, Hasher, Tag};
use fp_core::reader::SliceReader;
use fp_core::tree::{
    check_opening, check_opening_recorded, lin_binding_root, read_opening, tree_check,
    validate_sorted_unique_positions, LinBindingShape, OracleTreeShape, PositionList, TreeShape,
    TreeValues,
};
use fp_diff_fuzz::cpp_vectors as V;
use fp_diff_fuzz::vectors::hex_to_bytes;

#[test]
fn tamper_non_canonical_field_elements_rejected() {
    let bad_words = [P_W, P_W + 1, P_W + 42, u64::MAX - 1, u64::MAX];
    for &w in &bad_words {
        assert_eq!(GoldilocksF::from_word(w), None);
        let le = w.to_le_bytes();
        assert_eq!(GoldilocksF::from_bytes(&le), None);
        let mut r = SliceReader::new(&le);
        assert_eq!(r.read_f(), None);
        assert!(!r.is_ok());

        // Inject non-canonical limb in each of the 3 positions of E
        for limb in 0..3 {
            let mut buf = [0u8; 24];
            buf[8 * limb..8 * (limb + 1)].copy_from_slice(&w.to_le_bytes());
            assert_eq!(GoldilocksE::from_bytes(&buf), None);
            let mut re = SliceReader::new(&buf);
            assert_eq!(re.read_e(), None);
            assert!(!re.is_ok());
        }
    }
}

#[test]
fn tamper_slice_reader_truncation_magic_and_bounds() {
    // Empty and short slices never panic
    for len in 0..32 {
        let buf = vec![0x5Au8; len];
        let mut r = SliceReader::new(&buf);
        if len < 32 {
            assert_eq!(r.read_digest_words(), None);
            assert!(!r.is_ok());
            // Sticky failure: subsequent reads fail even if enough bytes remain
            assert_eq!(r.read_u8(), None);
        }
    }
    let mut r_bad_n = SliceReader::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(r_bad_n.read_u64_le_n(0), None);
    let mut r_bad_n2 = SliceReader::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(r_bad_n2.read_u64_le_n(9), None);

    let mut r_magic = SliceReader::new(b"H820");
    assert!(!r_magic.expect_magic(b"H821"));
    assert!(!r_magic.is_ok());

    let mut r_trail = SliceReader::new(&[1, 0, 0, 0, 0xFF]);
    assert_eq!(r_trail.read_u32_le(), Some(1));
    assert!(r_trail.is_ok());
    assert!(!r_trail.at_end());
}

#[test]
fn tamper_zk_opening_every_truncation_and_every_byte_bitflip() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };
    let shape = OracleTreeShape {
        log_n: 5,
        log_n_zk: 3,
        main_symbols: vec![3, 2],
        mask_symbols: vec![1, 0],
        tree_number: 7,
        salt_bytes: 40,
        stored: false,
        allow_zero_salt: false,
        run,
        parameters: cfg,
    };
    let root = Digest { w: V::TREE_ZK_ROOT };
    let list = PositionList::from_draws(V::TREE_ZK_LIST1_DRAWS.to_vec(), 5).unwrap();
    let raw = hex_to_bytes(V::TREE_ZK_OPENING1_HEX);

    // 1. Truncate at EVERY byte offset 0..raw.len()
    for cut in 0..raw.len() {
        let mut r = SliceReader::new(&raw[..cut]);
        assert!(read_opening(&mut r, &shape, &list).is_none(), "cut={}", cut);
    }

    // 2. Append 1 trailing byte -> at_end() must be false
    let mut extended = raw.clone();
    extended.push(0x00);
    let mut r_ext = SliceReader::new(&extended);
    let o_ext = read_opening(&mut r_ext, &shape, &list).unwrap();
    assert!(check_opening(root, &shape, &list, &o_ext));
    assert!(!r_ext.at_end());

    // 3. Flip bit 0 in EVERY byte of the opening -> 100% must fail read or check
    for pos in 0..raw.len() {
        let mut bad = raw.clone();
        bad[pos] ^= 0x01;
        let mut r = SliceReader::new(&bad);
        if let Some(o) = read_opening(&mut r, &shape, &list) {
            assert!(!check_opening(root, &shape, &list, &o), "bitflip at byte {} was NOT rejected!", pos);
        }
    }

    // 4. Inject non-canonical symbol (>= P) into first column -> read_opening must reject
    let mut non_canon = raw.clone();
    non_canon[0..8].copy_from_slice(&P_W.to_le_bytes());
    let mut r_nc = SliceReader::new(&non_canon);
    assert!(read_opening(&mut r_nc, &shape, &list).is_none());

    // 5. Wrong tree_number must fail verification
    let mut wrong_tree = shape.clone();
    wrong_tree.tree_number = 8;
    let mut r_wt = SliceReader::new(&raw);
    let o_wt = read_opening(&mut r_wt, &wrong_tree, &list).unwrap();
    assert!(!check_opening(root, &wrong_tree, &list, &o_wt));
}

#[test]
fn tamper_non_zk_opening_and_zero_salt_guard() {
    let cfg = Digest { w: V::HASH_CFG };
    let shape_nzk = OracleTreeShape {
        log_n: 4,
        log_n_zk: 4,
        main_symbols: vec![4],
        mask_symbols: vec![0],
        tree_number: 2,
        salt_bytes: 0,
        stored: true,
        allow_zero_salt: true,
        run: Digest::zero(),
        parameters: cfg,
    };
    // Disabling allow_zero_salt with salt_bytes == 0 MUST be invalid!
    let mut forbidden = shape_nzk.clone();
    forbidden.allow_zero_salt = false;
    assert!(!forbidden.valid());
    assert!(Tag::leaf(Domain::LeafStoredMain, 2, cfg, 4, 0, false).is_none());

    let root = Digest { w: V::TREE_NONZK_ROOT };
    let list = PositionList::from_draws(V::TREE_NONZK_DRAWS.to_vec(), 4).unwrap();
    let raw = hex_to_bytes(V::TREE_NONZK_OPENING_HEX);

    for pos in 0..raw.len() {
        let mut bad = raw.clone();
        bad[pos] ^= 0x80;
        let mut r = SliceReader::new(&bad);
        if let Some(o) = read_opening(&mut r, &shape_nzk, &list) {
            assert!(!check_opening(root, &shape_nzk, &list, &o), "non_zk bitflip at {} passed", pos);
        }
    }
}

#[test]
fn tamper_tree_values_clash_and_rollback() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };
    let shape = OracleTreeShape {
        log_n: 5,
        log_n_zk: 3,
        main_symbols: vec![3, 2],
        mask_symbols: vec![1, 0],
        tree_number: 7,
        salt_bytes: 40,
        stored: false,
        allow_zero_salt: false,
        run,
        parameters: cfg,
    };
    let root = Digest { w: V::TREE_ZK_ROOT };
    let list1 = PositionList::from_draws(V::TREE_ZK_LIST1_DRAWS.to_vec(), 5).unwrap();
    let list2 = PositionList::from_draws(V::TREE_ZK_LIST2_DRAWS.to_vec(), 5).unwrap();
    let raw1 = hex_to_bytes(V::TREE_ZK_OPENING1_HEX);
    let raw2 = hex_to_bytes(V::TREE_ZK_OPENING2_HEX);

    let o1 = read_opening(&mut SliceReader::new(&raw1), &shape, &list1).unwrap();
    let o2 = read_opening(&mut SliceReader::new(&raw2), &shape, &list2).unwrap();

    let mut seen = TreeValues::new();
    let r1 = check_opening_recorded(root, &shape, &list1, &o1, &mut seen);
    assert!(r1.passed && !r1.clashed);
    let vertices_after_1 = seen.vertices();

    // Tamper o2 sibling -> must fail AND roll back `seen` cleanly!
    let mut bad_o2 = o2.clone();
    bad_o2.given[0].w[0] ^= 1;
    let r_bad = check_opening_recorded(root, &shape, &list2, &bad_o2, &mut seen);
    assert!(!r_bad.passed);
    assert_eq!(seen.vertices(), vertices_after_1);

    // Corrupt a recorded vertex in `seen` (leaf at position 4) -> checking o2 (which shares leaf 4)
    // MUST detect clash (`clashed == true`, `passed == false`) AND roll back!
    let mut forged_seen = seen.clone();
    forged_seen.entries[1].value.w[0] ^= 0xDEAD;
    let r_clash = check_opening_recorded(root, &shape, &list2, &o2, &mut forged_seen);
    assert!(!r_clash.passed && r_clash.clashed);
    assert!(!forged_seen.clashed); // rolled back!

    // Honest o2 still passes on uncorrupted `seen`
    let r2 = check_opening_recorded(root, &shape, &list2, &o2, &mut seen);
    assert!(r2.passed && !r2.clashed);
}

#[test]
fn tamper_duplicate_unsorted_and_oob_position_lists() {
    assert!(!validate_sorted_unique_positions(&[], 5));
    assert!(!validate_sorted_unique_positions(&[1, 2, 2, 5], 5));
    assert!(!validate_sorted_unique_positions(&[1, 5, 3], 5));
    assert!(!validate_sorted_unique_positions(&[0, 32], 5));
    assert!(PositionList::from_sorted_unique(vec![], 5).is_none());
    assert!(PositionList::from_sorted_unique(vec![1, 2, 2], 5).is_none());
    assert!(PositionList::from_sorted_unique(vec![4, 2], 5).is_none());
    assert!(PositionList::from_sorted_unique(vec![32], 5).is_none());
    assert!(PositionList::from_draws(vec![], 5).is_none());
    assert!(PositionList::from_draws(vec![32], 5).is_none());

    // Even if a malicious caller manually constructs an invalid PositionList, tree_check rejects it!
    let cfg = Digest { w: V::HASH_CFG };
    let bad_list = PositionList {
        x: vec![4, 4],
        draws: vec![4, 4],
        log_n: 5,
    };
    let leaves = vec![Digest { w: V::HASH_LEFT }, Digest { w: V::HASH_RIGHT }];
    assert!(!tree_check(
        Digest { w: V::TREE_ZK_ROOT },
        TreeShape::plain(5, cfg, false),
        &bad_list,
        &leaves,
        &[],
    ));
}

#[test]
fn tamper_lin_binding_paths() {
    let cfg = Digest { w: V::HASH_CFG };
    let seal = Digest { w: V::LIN_BINDING_SEAL };
    let s_zk = LinBindingShape { log_leaves: 4, salt_bytes: 40, non_zk: false };
    let raw = hex_to_bytes(V::LIN_BINDING_ZK_PATH_HEX);

    // Zero salt disallowed when non_zk == false
    assert!(lin_binding_root(
        &mut SliceReader::new(&raw),
        LinBindingShape { log_leaves: 4, salt_bytes: 0, non_zk: false },
        cfg,
        seal,
    )
    .is_none());

    // Out-of-range place (>= 16) rejected
    let mut oob = raw.clone();
    oob[0..8].copy_from_slice(&16u64.to_le_bytes());
    assert!(lin_binding_root(&mut SliceReader::new(&oob), s_zk, cfg, seal).is_none());

    // Truncation at every byte offset rejected
    for cut in 0..raw.len() {
        assert!(lin_binding_root(&mut SliceReader::new(&raw[..cut]), s_zk, cfg, seal).is_none());
    }

    // Flipping any byte in place/salt/siblings must change the derived root (or reject oob place)
    for pos in 0..raw.len() {
        let mut flipped = raw.clone();
        flipped[pos] ^= 0x01;
        if let Some(root) = lin_binding_root(&mut SliceReader::new(&flipped), s_zk, cfg, seal) {
            assert_ne!(root.digest.w, V::LIN_BINDING_ZK_ROOT, "flip at {} kept root!", pos);
        }
    }
}

#[test]
fn tamper_bad_pow_nonces_and_invalid_codes() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };
    let left = Digest { w: V::HASH_LEFT };

    let fq = FirstQuery {
        label: 0x123456,
        parameters: cfg,
        statement: vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
        record: vec![10, 20, 30],
        salted: true,
        salt_in_proof: true,
        salt: run,
    };
    let mut ch = Chain::from_first_query(&fq).unwrap();
    let mut msg1 = ch.start_message().unwrap();
    assert!(msg1.push_u64(0x1122334455667788));
    assert!(msg1.push_u64(0x99aabbccddeeff00));
    // Nonzero nonce with work_bits == 0 must return None
    let p1 = Chain::finish_prefix(&mut msg1, ChainKind::Algebraic, 0).unwrap();
    assert_eq!(ch.step(p1, 1, 0), None);
    // work_bits == 65 must return None
    assert_eq!(ch.step(p1, 0, 65), None);
    assert_eq!(ch.step(p1, 0, 0), Some(true));

    // Round 2 PoW (work_bits = 10): bad nonce must fail AND leave chain state untouched!
    let mut msg2 = ch.start_message().unwrap();
    assert!(msg2.push_digest(left));
    let p2 = Chain::finish_prefix(&mut msg2, ChainKind::Positions, 10).unwrap();
    let rho_before = ch.rho;
    let rounds_before = ch.rounds;
    let bad_nonce = V::CHAIN_R2_NONCE ^ 1;
    assert_eq!(ch.step(p2, bad_nonce, 10), Some(false));
    assert_eq!(ch.rho, rho_before);
    assert_eq!(ch.rounds, rounds_before);
    // Now real nonce succeeds!
    assert_eq!(ch.step(p2, V::CHAIN_R2_NONCE, 10), Some(true));

    // VerifierTranscript with truncated nonce must reject permanently
    let mut short_buf = Vec::new();
    short_buf.extend_from_slice(&run.to_bytes());
    short_buf.extend_from_slice(&[0xAA, 0xBB]); // only 2 bytes instead of 4-byte nonce
    let mut sr = SliceReader::new(&short_buf);
    let mut fq_v = fq.clone();
    fq_v.salt = Digest::zero();
    let mut vt = VerifierTranscript::start(fq_v, cfg, 4, &mut sr).unwrap();
    assert!(!vt.close_round(&mut sr, ChainKind::Algebraic, 8));
    assert!(!vt.is_ok());

    // Invalid Reed-Solomon codes rejected
    assert!(!(Code { log_n: 0, ell: 1, r: 0 }).is_valid());
    assert!(!(Code { log_n: 61, ell: 1, r: 0 }).is_valid());
    assert!(!(Code { log_n: 5, ell: 0, r: 4 }).is_valid());
    assert!(!(Code { log_n: 5, ell: 20, r: 13 }).is_valid()); // ell + r = 33 > 32
    assert!(!(Code { log_n: 33, ell: (1u64 << 32) + 1, r: 0 }).is_valid()); // dim > 2^32 subgroup
}

#[test]
fn tamper_m1_verifier_transcript_sticky_refusal_and_post_seal() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };

    // 1. Pre-failed SliceReader + salt_in_proof = false (LIN shared chain scenario):
    //    must immediately mark transcript rejected even with empty rounds!
    let buf = [0u8; 64];
    let mut r_failed = SliceReader::new(&buf);
    r_failed.refuse();
    let fq_shared = FirstQuery {
        label: 0x4c494e01,
        parameters: cfg,
        statement: vec![1, 2, 3],
        record: Vec::new(),
        salted: true,
        salt_in_proof: false,
        salt: run,
    };
    let mut vt_bad = VerifierTranscript::start(fq_shared.clone(), cfg, 4, &mut r_failed).unwrap();
    assert!(!vt_bad.is_ok());
    assert!(!vt_bad.is_ok_with(&r_failed));
    assert!(!vt_bad.close_round(&mut r_failed, ChainKind::Empty, 0));
    assert!(!vt_bad.finish(&mut r_failed, false));

    // 2. Post-seal rejection: after seal(), recv_*, close_round, draw_*, and chain.next_word() MUST fail!
    let mut r_ok = SliceReader::new(&buf);
    let mut vt = VerifierTranscript::start(fq_shared, cfg, 4, &mut r_ok).unwrap();
    assert!(vt.is_ok());
    let seal = vt.seal(&mut r_ok, 0).expect("honest seal");
    assert!(!seal.is_zero());
    assert!(vt.chain.next_word().is_none()); // shut_draws() called inside seal()
    assert!(vt.finish(&mut r_ok, false)); // inside-file finish succeeds before trailing bytes
    assert!(!vt.finish(&mut r_ok, true)); // require_at_end fails due to 64 leftover bytes -> refuses!
    assert!(!vt.is_ok());
    assert!(!r_ok.is_ok());

    // Post-seal recv / draw on a fresh sealed transcript also refuse & fail
    let mut r_post = SliceReader::new(&buf);
    let fq_post = FirstQuery {
        label: 7,
        parameters: cfg,
        statement: vec![9],
        record: Vec::new(),
        salted: false,
        salt_in_proof: false,
        salt: Digest::zero(),
    };
    let mut vt2 = VerifierTranscript::start(fq_post, cfg, 4, &mut r_post).unwrap();
    assert!(vt2.seal(&mut r_post, 0).is_some());
    assert_eq!(vt2.recv_u64(&mut r_post), None);
    assert!(!vt2.is_ok() && !r_post.is_ok());
    assert!(vt2.draw_positions(&mut r_post, 2, 4).is_none());
}

#[test]
fn tamper_m2_l1_l2_l3_hardening_guards() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };

    // M-2: product_table and generator_row_* reject oversized allocations without OOM
    let f32 = [GoldilocksF(7); 32];
    assert!(product_table(&f32, MAX_PRODUCT_TABLE_LEN + 1).is_none());
    let huge_code = Code {
        log_n: 32,
        ell: (1u64 << MAX_MATERIALIZE_LOG_N) + 1,
        r: 0,
    };
    assert!(huge_code.is_valid());
    assert!(generator_row_message(huge_code, 0).is_none());
    let huge_tail_code = Code {
        log_n: 32,
        ell: 1,
        r: (1u64 << MAX_MATERIALIZE_LOG_N) + 1,
    };
    assert!(huge_tail_code.is_valid());
    assert!(generator_row_tail(huge_tail_code, 0).is_none());

    // L-1: OracleTreeShape saturating width prevents wrapping_add bypass
    let overflow_shape = OracleTreeShape {
        log_n: 4,
        log_n_zk: 4,
        main_symbols: vec![usize::MAX, 2],
        mask_symbols: vec![0, 0],
        tree_number: 1,
        salt_bytes: 40,
        stored: false,
        allow_zero_salt: false,
        run,
        parameters: cfg,
    };
    assert_eq!(overflow_shape.main_width(), usize::MAX);
    assert!(!overflow_shape.valid());

    // L-2: rs_fold_pair rejects non-canonical zero P_W
    assert!(rs_fold_pair(GoldilocksE::one(), GoldilocksE::one(), GoldilocksF(P_W), GoldilocksE::one()).is_none());

    // L-3: Hasher::finish() refuses ChainQuery; before_nonce() refuses non-ChainQuery
    let cq_tag = Tag::plain(Domain::ChainQuery, 0).unwrap();
    let mut h_cq = Hasher::with_start(cq_tag, 1, cfg).unwrap();
    assert!(h_cq.push_u64(1));
    assert!(h_cq.finish().is_none());

    let st_tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h_st = Hasher::new(st_tag, 1).unwrap();
    assert!(h_st.push_u64(1));
    assert!(h_st.before_nonce().is_none());
}

// ---- Slice 4b Adversarial Negative & Tamper Tests (params, KL.bin, layout.txt, key.bin, leaf) ----

use fp_core::key_stage::{
    parse_key_stage_frame, read_entry_table_unproved, read_file_head, read_key_table_unproved,
    read_proof_head, resolve_active_table, verify_key_binding_place, KeyStageError, TAG_ENTRY,
    TAG_KEY,
};
use fp_core::params::{
    digest_from_hex_bytes, parse_kl_scales, parse_layout, parse_model_policy, parse_parameters,
    Configured, ParamsError,
};

fn load_starklens_v1_files() -> (String, Vec<u8>, Vec<u8>, Vec<u8>) {
    let base = "/home/cjams/llama3-8b-run/starklens_v1";
    let pol = std::fs::read_to_string(format!("{}/config/policy.txt", base)).unwrap();
    let lay = std::fs::read(format!("{}/config/layout.txt", base)).unwrap();
    let kl = std::fs::read(format!("{}/config/KL.bin", base)).unwrap();
    let key = std::fs::read(format!("{}/ivk/key.bin", base)).unwrap();
    (pol, lay, kl, key)
}

fn load_zk_config3_files() -> (String, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let base = "/home/cjams/llama3-8b-run";
    let pol = std::fs::read_to_string(format!("{}/config3/policy.txt", base)).unwrap();
    let lay = std::fs::read(format!("{}/config3/layout.txt", base)).unwrap();
    let kl = std::fs::read(format!("{}/config3/KL.bin", base)).unwrap();
    let key = std::fs::read(format!("{}/ivk3/key.bin", base)).unwrap();
    let leaf = std::fs::read(format!("{}/ivk3/leaf/0.bin", base)).unwrap();
    (pol, lay, kl, key, leaf)
}

#[test]
fn tamper_policy_syntax_unknown_duplicate_mi_and_non_zk_invariants() {
    let (pol_nz, lay_nz, kl_nz, _) = load_starklens_v1_files();
    let (pol_zk, lay_zk, kl_zk, _, _) = load_zk_config3_files();

    // Baseline both pass
    assert!(Configured::from_files(pol_nz.as_bytes(), &lay_nz, &kl_nz).is_ok());
    assert!(Configured::from_files(pol_zk.as_bytes(), &lay_zk, &kl_zk).is_ok());

    // 1. Empty, wrong version, CRLF, NUL byte, blank line, comment, double space, leading zero, sign
    assert_eq!(parse_parameters(b""), Err(ParamsError::EmptyInput));
    assert_eq!(
        parse_parameters(pol_nz.replacen("version H821", "version H820", 1).as_bytes()),
        Err(ParamsError::VersionUnknown)
    );
    assert!(parse_parameters(pol_nz.replace('\n', "\r\n").as_bytes()).is_err());
    let mut with_nul = pol_nz.as_bytes().to_vec();
    with_nul[15] = 0;
    assert!(parse_parameters(&with_nul).is_err());
    assert!(parse_parameters(format!("\n{}", pol_nz).as_bytes()).is_err());
    assert!(parse_parameters(format!("# comment\n{}", pol_nz).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("sec 128", "sec  128", 1).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("sec 128", "sec 0128", 1).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("sec 128", "sec +128", 1).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("slots 16", "slots 15", 1).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("salt 0", "salt 32", 1).as_bytes()).is_err());
    assert!(parse_parameters(pol_nz.replacen("salt 0", "salt 44", 1).as_bytes()).is_err());

    // 2. salt 0 with non_zk 0 (or omitted non_zk) MUST be rejected!
    let bad_salt_zk = pol_zk.replacen("salt 40", "salt 0", 1);
    assert_eq!(
        parse_parameters(bad_salt_zk.as_bytes()),
        Err(ParamsError::SaltRangeViolation)
    );
    let bad_salt_nz0 = pol_nz.replacen("non_zk 1", "non_zk 0", 1);
    assert_eq!(
        parse_parameters(bad_salt_nz0.as_bytes()),
        Err(ParamsError::SaltRangeViolation)
    );

    // 3. mi_steer 1 with non_zk 0 MUST be rejected!
    let steer_in_zk = pol_zk.replacen("xl 5\n", "xl 5\nmi_steer 1\n", 1);
    assert_eq!(
        parse_parameters(steer_in_zk.as_bytes()),
        Err(ParamsError::MiSteerRequiresNonZk)
    );
    let steer_with_nz0 = pol_nz
        .replacen("salt 0", "salt 40", 1)
        .replacen("non_zk 1", "non_zk 0", 1);
    assert_eq!(
        parse_parameters(steer_with_nz0.as_bytes()),
        Err(ParamsError::MiSteerRequiresNonZk)
    );

    // 4. mi_tap / mi_steer / mi_bank / mi_jspace out-of-range
    let tap_257 = pol_nz.replacen("mi_tap 6", "mi_tap 257", 1);
    assert_eq!(
        Configured::from_files(tap_257.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelRangeViolation)
    );
    let tap_0 = pol_nz.replacen("mi_tap 6", "mi_tap 0", 1);
    assert_eq!(
        Configured::from_files(tap_0.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelRangeViolation)
    );
    let steer_257 = pol_nz.replacen("mi_steer 4", "mi_steer 257", 1);
    assert_eq!(
        Configured::from_files(steer_257.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelRangeViolation)
    );
    let steer_0 = pol_nz.replacen("mi_steer 4", "mi_steer 0", 1);
    assert_eq!(
        Configured::from_files(steer_0.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelRangeViolation)
    );
    let bank_3 = pol_zk.replacen("xl 5\n", "xl 5\nmi_bank 3\n", 1);
    assert_eq!(
        Configured::from_files(bank_3.as_bytes(), &lay_zk, &kl_zk),
        Err(ParamsError::ModelRangeViolation)
    );
    let jspace_9 = pol_zk.replacen("xl 5\n", "xl 5\nmi_jspace 9\n", 1);
    assert_eq!(
        Configured::from_files(jspace_9.as_bytes(), &lay_zk, &kl_zk),
        Err(ParamsError::ModelRangeViolation)
    );

    // 5. Unknown key, duplicate key, out-of-order optional keys, work > 32, missing final '\n'
    let unknown_key = pol_nz.replacen("xl 5\n", "xl 5\nunknown_opt 1\n", 1);
    assert_eq!(
        Configured::from_files(unknown_key.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelUnknownKey)
    );
    let dup_tap = pol_nz.replacen("mi_tap 6\n", "mi_tap 6\nmi_tap 6\n", 1);
    assert_eq!(
        Configured::from_files(dup_tap.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelDuplicateKey)
    );
    let dup_lidb = pol_nz.replacen("lidb 28\n", "lidb 28\nlidb 28\n", 1);
    assert_eq!(
        Configured::from_files(dup_lidb.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelDuplicateKey)
    );
    let swapped_mi = pol_nz.replacen("mi_tap 6\nmi_steer 4\n", "mi_steer 4\nmi_tap 6\n", 1);
    assert_eq!(
        Configured::from_files(swapped_mi.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::ModelDuplicateKey)
    );
    let both_layer_bank = pol_zk.replacen("xl 5\n", "xl 5\nmi_layer 0\nmi_bank 4\n", 1);
    assert_eq!(
        Configured::from_files(both_layer_bank.as_bytes(), &lay_zk, &kl_zk),
        Err(ParamsError::ModelDuplicateKey)
    );
    let work_33 = pol_nz.replacen("work positions 20 28 32", "work positions 20 28 33", 1);
    assert_eq!(
        Configured::from_files(work_33.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::WorkExceedsCap)
    );
    let no_final_nl = pol_nz.trim_end_matches('\n');
    let p_ok = parse_parameters(no_final_nl.as_bytes()).unwrap();
    assert!(parse_model_policy(no_final_nl.as_bytes(), &p_ok).is_err());
}

#[test]
fn tamper_kl_bin_and_layout_txt_malformed() {
    let (pol, lay, kl, _) = load_starklens_v1_files();
    let cfg = Configured::from_files(pol.as_bytes(), &lay, &kl).unwrap();
    let forms = cfg.model.digit_forms;
    let l = cfg.model.num_layers;

    // Truncated / odd / oversized KL.bin
    assert_eq!(parse_kl_scales(&[], l, false, &forms), Err(ParamsError::KlLengthInvalid));
    assert_eq!(
        parse_kl_scales(&kl[..kl.len() - 1], l, false, &forms),
        Err(ParamsError::KlLengthInvalid)
    );
    assert_eq!(
        parse_kl_scales(&kl[..kl.len() - 4], l, false, &forms),
        Err(ParamsError::KlLengthInvalid)
    );
    let mut kl_extra = kl.clone();
    kl_extra.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        parse_kl_scales(&kl_extra, l, false, &forms),
        Err(ParamsError::KlLengthInvalid)
    );

    // Out-of-range shift (kq = 0)
    let mut kl_bad_shift = kl.clone();
    kl_bad_shift[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        parse_kl_scales(&kl_bad_shift, l, false, &forms),
        Err(ParamsError::KlShiftRange)
    );

    // kq != kk with one < 16
    let mut kl_bad_kqkk = kl.clone();
    kl_bad_kqkk[0..4].copy_from_slice(&10u32.to_le_bytes());
    kl_bad_kqkk[4..8].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        parse_kl_scales(&kl_bad_kqkk, l, false, &forms),
        Err(ParamsError::KlKqKkMismatch)
    );

    // Bad norm M1 (< 24)
    let mut kl_bad_norm = kl.clone();
    kl_bad_norm[7 * 4..8 * 4].copy_from_slice(&23u32.to_le_bytes());
    assert_eq!(
        parse_kl_scales(&kl_bad_norm, l, false, &forms),
        Err(ParamsError::KlNormRange)
    );

    // Bad RoPE flag (> 1)
    let mut kl_bad_rp = kl.clone();
    kl_bad_rp[12 * 4..13 * 4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        parse_kl_scales(&kl_bad_rp, l, false, &forms),
        Err(ParamsError::KlRopeFlag)
    );

    // Corrupted layout.txt cases
    assert_eq!(parse_layout(b"0 1 1 N 4 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 X 4 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 N 4 1\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 B 4 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 N 0 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 N 4\n"), Err(ParamsError::LayoutSyntaxError));
    assert_eq!(parse_layout(b"1 1 1 0 0 1 0 1 x 0 0 1 1 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 0 0 1 0 1 r 0 0 1 1 1\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 0 0 48 0 1 r 0 0 1 1 0\n"), Err(ParamsError::LayoutRangeError));
    assert_eq!(parse_layout(b"1 1 1 N\0 4 0\n"), Err(ParamsError::ZeroByte));
    assert_eq!(
        parse_layout(b"1 1 1 N 999999999999999999999 0\n"),
        Err(ParamsError::LayoutSyntaxError)
    );
}

#[test]
fn tamper_key_bin_leaf_headers_truncations_bitflips_and_wrong_id() {
    let (pol, lay, kl, key_bytes) = load_starklens_v1_files();
    let cfg = Configured::from_files(pol.as_bytes(), &lay, &kl).unwrap();
    let good = parse_key_stage_frame(&cfg, &key_bytes, None, true, false).unwrap();
    let good_id = good.commitment_id;

    // 1. Wrong tag / version / proof header truncation
    let mut bad_tag = key_bytes.clone();
    bad_tag[0..4].copy_from_slice(b"CPEN");
    assert_eq!(
        parse_key_stage_frame(&cfg, &bad_tag, None, true, false),
        Err(KeyStageError::WrongFileTag)
    );
    let mut bad_ver = key_bytes.clone();
    bad_ver[4..8].copy_from_slice(b"H820");
    assert_eq!(
        parse_key_stage_frame(&cfg, &bad_ver, None, true, false),
        Err(KeyStageError::VersionUnknown)
    );
    let mut r_short_proof = SliceReader::new(b"CPPFH821\x00\x00");
    assert_eq!(read_proof_head(&mut r_short_proof), Err(KeyStageError::FileTooShort));
    let mut r_key_as_entry = SliceReader::new(&key_bytes);
    assert_eq!(read_file_head(&mut r_key_as_entry, TAG_ENTRY), Err(KeyStageError::WrongFileTag));
    let mut r_entry_on_key = SliceReader::new(&key_bytes);
    assert_eq!(
        read_entry_table_unproved(&cfg.table, cfg.configuration_digest, &mut r_entry_on_key),
        Err(KeyStageError::WrongFileTag)
    );

    // 2. Truncate key.bin at key offsets across header (0..8), root (8..40), and record prefix
    for cut in [0usize, 1, 4, 7, 8, 9, 39, 40, 41, 63, 64, 100, good.one_time_chain_offset - 1] {
        let mut r = SliceReader::new(&key_bytes[..cut]);
        assert!(
            read_key_table_unproved(&cfg.table, cfg.configuration_digest, &mut r).is_err(),
            "truncated key at {} should fail",
            cut
        );
    }

    // 3. Inject non-canonical Goldilocks limb (>= P_W) in record -> rejected
    let mut non_canon_key = key_bytes.clone();
    non_canon_key[40..48].copy_from_slice(&P_W.to_le_bytes());
    assert_eq!(
        parse_key_stage_frame(&cfg, &non_canon_key, None, true, false),
        Err(KeyStageError::RecordTruncatedOrNonCanonical)
    );

    // 4. Bit-flip in root (byte 8) and bit-flip in record (byte 40) -> CommitmentIdMismatch against good_id
    let mut flip_root = key_bytes.clone();
    flip_root[8] ^= 0x01;
    assert_eq!(
        parse_key_stage_frame(&cfg, &flip_root, Some(good_id), true, false),
        Err(KeyStageError::CommitmentIdMismatch)
    );
    let mut flip_rec = key_bytes.clone();
    flip_rec[40] ^= 0x01;
    assert_eq!(
        parse_key_stage_frame(&cfg, &flip_rec, Some(good_id), true, false),
        Err(KeyStageError::CommitmentIdMismatch)
    );

    // 5. Wrong commitment ID supplied explicitly; uppercase/mixed-case hex accepted like cp_verify
    let mut wrong_id = good_id;
    wrong_id.w[7] ^= 1;
    assert_eq!(
        parse_key_stage_frame(&cfg, &key_bytes, Some(wrong_id), true, false),
        Err(KeyStageError::CommitmentIdMismatch)
    );
    assert!(digest_from_hex_bytes(b"not-64-hex").is_none());
    assert!(digest_from_hex_bytes(&[b'G'; 64]).is_none());
    let good_hex_lower = good.commitment_id_hex();
    let good_hex_upper: Vec<u8> = good_hex_lower
        .iter()
        .map(|&b| b.to_ascii_uppercase())
        .collect();
    assert_eq!(digest_from_hex_bytes(&good_hex_upper), Some(good_id));

    // 6. Malformed key binding place (log_leaves != 0 or truncated place)
    let mut r_bind = SliceReader::new(&[0u8; 4]);
    assert_eq!(
        verify_key_binding_place(&mut r_bind, &cfg.key_binding, cfg.configuration_digest, good_id),
        Err(KeyStageError::BindingPlaceInvalid)
    );
    let mut r_bind_bad_shape = SliceReader::new(&[0u8; 64]);
    assert_eq!(
        verify_key_binding_place(
            &mut r_bind_bad_shape,
            &cfg.request_binding, // log_leaves == 4 != 0
            cfg.configuration_digest,
            good_id
        ),
        Err(KeyStageError::BindingPlaceInvalid)
    );

    // 7. ZK leaf file tampering: truncated leaf, wrong tag (key passed as leaf)
    let (pol_zk, lay_zk, kl_zk, key_zk, leaf_zk) = load_zk_config3_files();
    let cfg_zk = Configured::from_files(pol_zk.as_bytes(), &lay_zk, &kl_zk).unwrap();
    assert_eq!(
        resolve_active_table(&cfg_zk, &key_zk, Some(&key_zk), 0, None, false, true),
        Err(KeyStageError::WrongFileTag)
    );
    assert_eq!(
        resolve_active_table(&cfg_zk, &key_zk, Some(&leaf_zk[..39]), 0, None, false, true),
        Err(KeyStageError::RootTruncated)
    );
    assert_eq!(
        resolve_active_table(&cfg_zk, &key_zk, None, 0, None, false, true),
        Err(KeyStageError::MissingLeafFile)
    );
    // Swapping key header tag check
    let mut r_bad_k = SliceReader::new(&leaf_zk);
    assert_eq!(read_file_head(&mut r_bad_k, TAG_KEY), Err(KeyStageError::WrongFileTag));
}

#[test]
fn tamper_fuzz_arbitrary_malformed_bytes_zero_panics() {
    // Deterministic PRNG byte buffers fed to all Slice 4b parsers: 0 panics, 100% rejected.
    let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u8
    };
    let (pol, lay, kl, _) = load_starklens_v1_files();
    let cfg = Configured::from_files(pol.as_bytes(), &lay, &kl).unwrap();

    for trial in 0..128usize {
        let len = (trial * 37) % 512;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push(next_u8());
        }
        assert!(parse_parameters(&buf).is_err());
        let _ = parse_layout(&buf); // either Err or empty/valid comment, never panics
        assert!(parse_kl_scales(&buf, 32, false, &cfg.model.digit_forms).is_err());
        let mut r = SliceReader::new(&buf);
        assert!(read_key_table_unproved(&cfg.table, cfg.configuration_digest, &mut r).is_err());
    }
}

#[test]
fn tamper_audit_regression_high1_med3_med4_low3_low4() {
    use fp_core::chain::VerifierSession;
    use fp_core::key_stage::{compute_commitment_id, read_table_columns};

    let (pol_nz, lay_nz, kl_nz, key_nz) = load_starklens_v1_files();
    let cfg = Configured::from_files(pol_nz.as_bytes(), &lay_nz, &kl_nz).unwrap();
    let forms = cfg.model.digit_forms;
    let l = cfg.model.num_layers;

    // HIGH-1: KL.bin with valid shifts + k1 / k2 near u32::MAX must NOT overflow/panic!
    for &bad_k in &[0xFFFF_FFF2u32, 0xFFFF_FFFEu32, u32::MAX] {
        let mut kl_k1 = kl_nz.clone();
        kl_k1[8 * 4..9 * 4].copy_from_slice(&bad_k.to_le_bytes());
        assert_eq!(
            parse_kl_scales(&kl_k1, l, false, &forms),
            Err(ParamsError::KlNormRange)
        );
        let mut kl_k2 = kl_nz.clone();
        kl_k2[10 * 4..11 * 4].copy_from_slice(&bad_k.to_le_bytes());
        assert_eq!(
            parse_kl_scales(&kl_k2, l, false, &forms),
            Err(ParamsError::KlNormRange)
        );
    }

    // MEDIUM-3: policy line of 1023 bytes + '\n' (1024 total) must be rejected as LineTooLong
    let mut long_call = String::from("callH X R8");
    while long_call.len() < 1023 {
        long_call.push_str(" A");
    }
    long_call.truncate(1023);
    let pol_long = format!("{}{}\n", pol_nz, long_call);
    assert_eq!(
        Configured::from_files(pol_long.as_bytes(), &lay_nz, &kl_nz),
        Err(ParamsError::LineTooLong)
    );

    // MEDIUM-4: digit_forms > 2, hr != 0 when NE == 0, NGr > 28, rcl/gcl when NE == 0, d/f > 2^20
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("hq 2\n", "hq 3\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("hr 0\n", "hr 1\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("L 32\n", "L 116\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("xl 5\n", "rcl 1\nxl 5\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("xl 5\n", "gcl 1\nxl 5\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    assert_eq!(
        Configured::from_files(
            pol_nz.replacen("d 4096\n", "d 1048577\n", 1).as_bytes(),
            &lay_nz,
            &kl_nz
        ),
        Err(ParamsError::ModelRangeViolation)
    );
    // Direct parse_kl_scales with invalid digit form 3 rejects cleanly
    let bad_forms = [3u32, 1, 1, 1, 1, 1, 0];
    assert_eq!(
        parse_kl_scales(&kl_nz, l, false, &bad_forms),
        Err(ParamsError::KlShiftRange)
    );

    // LOW-3 & LOW-4: IndexKey::validate re-checks record canonicality & read_table_columns / verify_key_binding_place set r.refuse()
    let mut frame = parse_key_stage_frame(&cfg, &key_nz, None, true, false).unwrap();
    frame.anchor.record[0] = GoldilocksE([P_W, 0, 0]);
    assert_eq!(
        frame.anchor.validate(),
        Err(KeyStageError::RecordTruncatedOrNonCanonical)
    );
    assert_eq!(
        compute_commitment_id(&frame.anchor),
        Err(KeyStageError::RecordTruncatedOrNonCanonical)
    );
    let mut r_col = SliceReader::new(&[0u8; 64]);
    let mut sess = VerifierSession::new();
    let plist = PositionList::from_draws(vec![0], cfg.table.code.log_n).unwrap();
    assert_eq!(
        read_table_columns(&frame.anchor, &mut r_col, &plist, &mut sess),
        Err(KeyStageError::RecordTruncatedOrNonCanonical)
    );
    assert!(!r_col.is_ok(), "read_table_columns must call r.refuse() on error");

    let mut r_bind = SliceReader::new(&[0u8; 64]);
    assert_eq!(
        verify_key_binding_place(
            &mut r_bind,
            &cfg.request_binding,
            cfg.configuration_digest,
            frame.commitment_id
        ),
        Err(KeyStageError::BindingPlaceInvalid)
    );
    assert!(!r_bind.is_ok(), "verify_key_binding_place must call r.refuse() on error");
}

#[test]
fn tamper_audit_regression_cli_high2_med1_med2_med5_low1() {
    use std::os::unix::fs::symlink;
    use std::process::Command;

    let test_exe = std::env::current_exe().expect("current_exe");
    let target_profile_dir = test_exe.parent().and_then(|p| p.parent()).unwrap();
    let fp_cli = target_profile_dir.join("fp-cli");
    let profile_flag = if target_profile_dir
        .file_name()
        .map(|n| n == "release")
        .unwrap_or(false)
    {
        vec!["build", "-p", "fp-cli", "--release"]
    } else {
        vec!["build", "-p", "fp-cli"]
    };
    assert!(Command::new("cargo").args(&profile_flag).status().unwrap().success());

    let base_cfg = "/home/cjams/llama3-8b-run/starklens_v1/config";
    let base_key = "/home/cjams/llama3-8b-run/starklens_v1/ivk/key.bin";
    let good_cid_upper = "12B5B2D2D237BB2D7F93123BFC372A31511FDC6E0957D295E2F00A6B2E4D6EC9";
    let bad_cid = "0000000000000000000000000000000000000000000000000000000000000000";

    // MEDIUM-5: uppercase -id accepted on -plan id and -plan key
    let out_up = Command::new(&fp_cli)
        .args(["-plan", "id", base_cfg, base_key, "-id", good_cid_upper])
        .output()
        .unwrap();
    assert_eq!(out_up.status.code(), Some(4));

    // MEDIUM-1: -plan key enforces -id mismatch (exit 1) & rejects duplicate flags (exit 2)
    let out_key_bad = Command::new(&fp_cli)
        .args(["-plan", "key", base_cfg, base_key, "-id", bad_cid])
        .output()
        .unwrap();
    assert_eq!(out_key_bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_key_bad.stdout).contains("CommitmentIdMismatch"));

    let out_dup = Command::new(&fp_cli)
        .args(["-plan", "id", base_cfg, base_key, "-id", bad_cid, "-id", good_cid_upper])
        .output()
        .unwrap();
    assert_eq!(out_dup.status.code(), Some(2));

    // LOW-1: invalid -id exits 2, prints to stderr, NO `NO:` on stdout
    let out_bad_hex = Command::new(&fp_cli)
        .args(["-plan", "id", base_cfg, base_key, "-id", "not-hex"])
        .output()
        .unwrap();
    assert_eq!(out_bad_hex.status.code(), Some(2));
    assert!(out_bad_hex.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out_bad_hex.stderr).contains("64 hex digits"));

    // MEDIUM-2 & LOW-1: missing layout.txt -> exit 1 (`NO: plan-layout`), empty layout.txt -> exit 1,
    // broken symlink layout.txt -> exit 2 without echoing untrusted path!
    let scratch_root = std::path::Path::new(
        "/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/fp_verify_rs/cli_audit_tmp",
    );
    let _ = std::fs::remove_dir_all(scratch_root);
    let missing_dir = scratch_root.join("missing_layout_SECRET_TOKEN");
    let empty_dir = scratch_root.join("empty_layout");
    let broken_dir = scratch_root.join("broken_symlink_SECRET_PATH");
    std::fs::create_dir_all(&missing_dir).unwrap();
    std::fs::create_dir_all(&empty_dir).unwrap();
    std::fs::create_dir_all(&broken_dir).unwrap();
    for d in [&missing_dir, &empty_dir, &broken_dir] {
        std::fs::copy(format!("{}/policy.txt", base_cfg), d.join("policy.txt")).unwrap();
        std::fs::copy(format!("{}/KL.bin", base_cfg), d.join("KL.bin")).unwrap();
    }
    std::fs::write(empty_dir.join("layout.txt"), b"").unwrap();
    symlink(broken_dir.join("does_not_exist"), broken_dir.join("layout.txt")).unwrap();

    let out_miss = Command::new(&fp_cli)
        .args(["-plan", "id", missing_dir.to_str().unwrap(), base_key])
        .output()
        .unwrap();
    assert_eq!(out_miss.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_miss.stdout).contains("NO: plan-layout"));

    let out_empty = Command::new(&fp_cli)
        .args(["-plan", "id", empty_dir.to_str().unwrap(), base_key])
        .output()
        .unwrap();
    assert_eq!(out_empty.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_empty.stdout).contains("NO: plan-layout"));

    let out_broken = Command::new(&fp_cli)
        .args(["-plan", "id", broken_dir.to_str().unwrap(), base_key])
        .output()
        .unwrap();
    assert_eq!(out_broken.status.code(), Some(2));
    let broken_stdout = String::from_utf8_lossy(&out_broken.stdout);
    assert!(broken_stdout.contains("input-unreadable-layout"));
    assert!(!broken_stdout.contains("SECRET_PATH"), "stdout must not echo argv path!");

    let _ = std::fs::remove_dir_all(scratch_root);
}


// =========================================================================
// Slice 4c: IOP + StarkLens MI Adversarial Negative Tamper Tests
// =========================================================================

#[allow(dead_code)]
mod iop_vecs_tamper {
    include!("iop_vectors.inc");
}

#[test]
fn tamper_mi_forged_tap_coord_rejected() {
    use fp_core::field::{add_e, mul_e, neg_f, zero_e, GoldilocksE, GoldilocksF};
    use fp_core::hash::Digest;
    use fp_core::mi::tap::{
        eq_table_msb, tap_compute_coords, tap_coords_digest, tap_verify_slot, TapBasis, TapSlot,
        MI_TAP_REPR_DENSE,
    };

    let d = 8u32;
    let r = 2u32;
    let t_len = 4u32;
    let v_tilde: Vec<i32> = (0..(r * d) as i32).map(|x| (x % 7) - 3).collect();
    let basis = TapBasis {
        layer: 0,
        site_id: 0,
        repr_kind: MI_TAP_REPR_DENSE,
        site_dim: d,
        rows: r,
        max_abs_v: 4,
        max_abs_wire: 100,
        row_kinds: vec![0; r as usize],
        row_scale_bits: vec![0; r as usize],
        v_tilde,
        indices: vec![],
        digest: Digest::zero(),
    };
    let wire_td: Vec<i32> = (0..(t_len * d) as i32).map(|x| ((x * 13) % 41) - 20).collect();
    let coords = tap_compute_coords(&basis, &wire_td, t_len).unwrap();
    let orig_digest = tap_coords_digest(&coords).unwrap();

    let zt = [
        GoldilocksE::from_f3(GoldilocksF::from_u64(17), GoldilocksF::from_u64(19), GoldilocksF::from_u64(23)),
        GoldilocksE::from_f3(GoldilocksF::from_u64(29), GoldilocksF::from_u64(31), GoldilocksF::from_u64(37)),
    ];
    let gamma = GoldilocksE::from_f3(GoldilocksF::from_u64(41), GoldilocksF::from_u64(43), GoldilocksF::from_u64(47));
    let eq_t = eq_table_msb(&zt).unwrap();
    let mut wire_at_zt = vec![zero_e(); d as usize];
    for t in 0..(t_len as usize) {
        for j in 0..(d as usize) {
            let v = wire_td[t * (d as usize) + j] as i64;
            let vf = if v >= 0 {
                GoldilocksF::from_u64(v as u64)
            } else {
                GoldilocksF(neg_f(GoldilocksF::from_u64(v.unsigned_abs()).0))
            };
            wire_at_zt[j] = add_e(wire_at_zt[j], mul_e(eq_t[t], GoldilocksE::from_f(vf)));
        }
    }

    // Honest slot passes
    let honest = TapSlot {
        active: true,
        seq_len: t_len,
        t_start: 0,
        t_end: t_len,
        basis: basis.clone(),
        coords: coords.clone(),
        coords_digest: orig_digest,
    };
    assert!(tap_verify_slot(&honest, &wire_at_zt, gamma, &zt).unwrap());

    // Forge every single coordinate by +1 and -1 -> MUST fail BOTH tap_verify_slot AND digest!
    for idx in 0..coords.len() {
        for delta in [-1i64, 1i64] {
            let mut forged = coords.clone();
            forged[idx] += delta;
            assert_ne!(tap_coords_digest(&forged).unwrap(), orig_digest);
            let bad_slot = TapSlot {
                active: true,
                seq_len: t_len,
                t_start: 0,
                t_end: t_len,
                basis: basis.clone(),
                coords: forged,
                coords_digest: orig_digest,
            };
            assert!(
                !tap_verify_slot(&bad_slot, &wire_at_zt, gamma, &zt).unwrap(),
                "forged coord[{idx}] += {delta} was NOT caught!"
            );
        }
    }
}

fn build_valid_sltp_sparse(layer: u32, site_id: u32, dim: u32, indices: &[u32], max_abs_wire: u32) -> Vec<u8> {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"SLTP");
    raw.extend_from_slice(&1u32.to_le_bytes()); // version
    raw.extend_from_slice(&layer.to_le_bytes());
    raw.extend_from_slice(&site_id.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes()); // SPARSE
    raw.extend_from_slice(&dim.to_le_bytes());
    raw.extend_from_slice(&(indices.len() as u32).to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes()); // max_abs_v = 1 for SPARSE
    raw.extend_from_slice(&max_abs_wire.to_le_bytes());
    for _ in indices {
        raw.push(0u8); // row_kind = 0
    }
    for _ in indices {
        raw.extend_from_slice(&0u32.to_le_bytes()); // row_scale_bits = 0
    }
    for &idx in indices {
        raw.extend_from_slice(&idx.to_le_bytes());
    }
    raw
}

fn build_valid_slst_sparse(
    layer: u32,
    write_site_id: u32,
    dim: u32,
    gate_mode: u32,
    flags: u32,
    src_tap_slot: u32,
    src_row_idx: u32,
    t_start: u32,
    t_end: u32,
    alpha: i32,
    shift: u32,
    max_abs_w: u32,
    max_abs_u: u32,
    threshold: i64,
    indices: &[u32],
    values: &[i16],
) -> Vec<u8> {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"SLST");
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&layer.to_le_bytes());
    raw.extend_from_slice(&write_site_id.to_le_bytes());
    raw.extend_from_slice(&dim.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes()); // SPARSE
    raw.extend_from_slice(&(indices.len() as u32).to_le_bytes());
    raw.extend_from_slice(&gate_mode.to_le_bytes());
    raw.extend_from_slice(&flags.to_le_bytes());
    raw.extend_from_slice(&src_tap_slot.to_le_bytes());
    raw.extend_from_slice(&src_row_idx.to_le_bytes());
    raw.extend_from_slice(&t_start.to_le_bytes());
    raw.extend_from_slice(&t_end.to_le_bytes());
    raw.extend_from_slice(&alpha.to_le_bytes());
    raw.extend_from_slice(&shift.to_le_bytes());
    raw.extend_from_slice(&max_abs_w.to_le_bytes());
    raw.extend_from_slice(&max_abs_u.to_le_bytes());
    raw.extend_from_slice(&threshold.to_le_bytes());
    for &idx in indices {
        raw.extend_from_slice(&idx.to_le_bytes());
    }
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

#[test]
fn tamper_mi_sltp_and_sltc_edge_cases_rejected() {
    use fp_core::mi::tap::{parse_tap_basis, parse_tap_coords, tap_check_no_overflow};

    // Valid SPARSE SLTP baseline
    let valid = build_valid_sltp_sparse(2, 0, 64, &[1, 5, 19, 63], 2047);
    let parsed = parse_tap_basis(&valid, 32, 64).expect("valid SLTP");
    assert_eq!(parsed.indices, vec![1, 5, 19, 63]);

    // Every truncation must fail cleanly without panic
    for len in 0..valid.len() {
        assert!(parse_tap_basis(&valid[..len], 32, 64).is_err(), "truncated SLTP len={len}");
    }
    // Trailing byte must fail
    let mut with_tail = valid.clone();
    with_tail.push(0);
    assert!(parse_tap_basis(&with_tail, 32, 64).is_err());

    // Bad magic & bad version
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0x01;
    assert!(parse_tap_basis(&bad_magic, 32, 64).is_err());
    let mut bad_ver = valid.clone();
    bad_ver[4] = 2;
    assert!(parse_tap_basis(&bad_ver, 32, 64).is_err());

    // Unsorted, duplicate, and OOB sparse indices MUST be rejected
    assert!(parse_tap_basis(&build_valid_sltp_sparse(2, 0, 64, &[5, 1, 19], 2047), 32, 64).is_err());
    assert!(parse_tap_basis(&build_valid_sltp_sparse(2, 0, 64, &[5, 5, 19], 2047), 32, 64).is_err());
    assert!(parse_tap_basis(&build_valid_sltp_sparse(2, 0, 64, &[1, 5, 64], 2047), 32, 64).is_err());

    // Out-of-range site_id >= 5 rejected; unwired MLP sites 3 & 4 rejected by resolve_tap_site; layer >= num_layers rejected
    assert!(parse_tap_basis(&build_valid_sltp_sparse(2, 5, 64, &[1], 2047), 32, 64).is_err());
    assert!(!fp_core::mi::tap::resolve_tap_site(3, 64, 64, false, 256).unwrap().wired_in_g);
    assert!(!fp_core::mi::tap::resolve_tap_site(4, 64, 64, false, 256).unwrap().wired_in_g);
    assert!(fp_core::mi::tap::resolve_tap_site(5, 64, 64, false, 256).is_err());
    assert!(parse_tap_basis(&build_valid_sltp_sparse(32, 0, 64, &[1], 2047), 32, 64).is_err());

    // B_max overflow (> 2^48) rejected
    assert!(tap_check_no_overflow(32768, 256, 1, 1u32 << 20, 1u32 << 20).is_err());
    let huge_sltp = build_valid_sltp_sparse(0, 0, 64, &[0], u32::MAX);
    assert!(parse_tap_basis(&huge_sltp, 32, 64).is_err());

    // SLTC readout tamper: build minimal 1-slot SLTC with T=2, rows=1, B_max=100
    let make_sltc = |coord0: i64, coord1: i64| {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"SLTC");
        buf.extend_from_slice(&1u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_slots
        // Slot header (48 B)
        buf.extend_from_slice(&1u32.to_le_bytes()); // active
        buf.extend_from_slice(&0u32.to_le_bytes()); // layer
        buf.extend_from_slice(&0u32.to_le_bytes()); // site_id
        buf.extend_from_slice(&1u32.to_le_bytes()); // repr_kind = SPARSE
        buf.extend_from_slice(&64u32.to_le_bytes()); // site_dim
        buf.extend_from_slice(&1u32.to_le_bytes()); // rows
        buf.extend_from_slice(&2u32.to_le_bytes()); // T
        buf.extend_from_slice(&0u32.to_le_bytes()); // t_start
        buf.extend_from_slice(&2u32.to_le_bytes()); // t_end
        buf.extend_from_slice(&1u32.to_le_bytes()); // max_abs_v
        buf.extend_from_slice(&100u32.to_le_bytes()); // max_abs_wire (B_max = 64 * 1 * 100 = 6400)
        buf.extend_from_slice(&[0x55u8; 32]); // basis_digest (32 B)
        // 2 coordinates (i64 LE)
        buf.extend_from_slice(&coord0.to_le_bytes());
        buf.extend_from_slice(&coord1.to_le_bytes());
        buf
    };
    let ok_sltc = make_sltc(6400, -6400);
    assert!(parse_tap_coords(&ok_sltc, 1, 32, 2).is_ok());

    // Every truncation fails cleanly
    for len in 0..ok_sltc.len() {
        assert!(parse_tap_coords(&ok_sltc[..len], 1, 32, 2).is_err());
    }
    // B_max + 1, -(B_max + 1), i64::MIN, i64::MAX MUST ALL be rejected!
    assert!(parse_tap_coords(&make_sltc(6401, 0), 1, 32, 2).is_err());
    assert!(parse_tap_coords(&make_sltc(-6401, 0), 1, 32, 2).is_err());
    assert!(parse_tap_coords(&make_sltc(i64::MIN, 0), 1, 32, 2).is_err());
    assert!(parse_tap_coords(&make_sltc(i64::MAX, 0), 1, 32, 2).is_err());
    // Wrong slot count
    assert!(parse_tap_coords(&ok_sltc, 2, 32, 2).is_err());
    // Trailing byte
    let mut tail_sltc = ok_sltc.clone();
    tail_sltc.push(0xFF);
    assert!(parse_tap_coords(&tail_sltc, 1, 32, 2).is_err());
}

#[test]
fn tamper_mi_slst_causal_cycles_and_proportional_i64_min() {
    use fp_core::hash::Digest;
    use fp_core::mi::steer::{
        is_causal, parse_steer_spec, steer_check_causal_bases, steer_eval_gates,
        steer_round_half_away_from_zero, MI_STEER_FLAG_REPLY_SPAN, MI_STEER_GATE_COND_GT,
        MI_STEER_GATE_CONST, MI_STEER_GATE_PROPORTIONAL,
    };
    use fp_core::mi::tap::{TapBasis, MI_TAP_REPR_SPARSE};

    // Valid SPARSE CONST steer baseline
    let valid = build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[2, 10, 63], &[50, -100, 25],
    );
    assert!(parse_steer_spec(&valid, 32, 64, 256).is_ok());

    // Every truncation & trailing byte fails
    for len in 0..valid.len() {
        assert!(parse_steer_spec(&valid[..len], 32, 64, 256).is_err());
    }
    let mut tail = valid.clone();
    tail.push(1);
    assert!(parse_steer_spec(&tail, 32, 64, 256).is_err());

    // Unsorted / duplicate / OOB sparse indices
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[10, 2], &[1, 2],
    ), 32, 64, 256).is_err());
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[10, 10], &[1, 2],
    ), 32, 64, 256).is_err());
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[64], &[1],
    ), 32, 64, 256).is_err());
    // Value exceeds max_abs_u
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[1], &[101],
    ), 32, 64, 256).is_err());
    // Reserved flag bits, CONST with nonzero src_tap_slot, CONST with nonzero threshold, REPLY_SPAN with nonzero t_end
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, 0x02,
        0, 0, 0, 0, 4, 0, 32, 100, 0, &[1], &[1],
    ), 32, 64, 256).is_err());
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        1, 0, 0, 0, 4, 0, 32, 100, 0, &[1], &[1],
    ), 32, 64, 256).is_err());
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 99, &[1], &[1],
    ), 32, 64, 256).is_err());
    assert!(parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_CONST, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 10, 4, 0, 32, 100, 0, &[1], &[1],
    ), 32, 64, 256).is_err());

    // Strict causal ordering tests:
    // Legal: tap_layer < steer_layer (any valid site 0..=2)
    assert!(is_causal(4, 2, 5, 0));
    // Legal same-layer: a(0) -> O(0), a(0) -> D(1), o(2) -> O(0), o(2) -> D(1), m(1) -> D(1)
    assert!(is_causal(5, 0, 5, 0));
    assert!(is_causal(5, 0, 5, 1));
    assert!(is_causal(5, 2, 5, 0));
    assert!(is_causal(5, 2, 5, 1));
    assert!(is_causal(5, 1, 5, 1));
    // ILLEGAL causal cycles:
    assert!(!is_causal(5, 1, 5, 0), "m -> O same layer MUST be rejected!");
    assert!(!is_causal(6, 0, 5, 0), "tap_layer > steer_layer MUST be rejected!");
    assert!(!is_causal(6, 0, 5, 1), "tap_layer > steer_layer MUST be rejected!");
    assert!(!is_causal(6, 2, 5, 0), "tap_layer > steer_layer (o -> O) MUST be rejected!");
    assert!(!is_causal(0, 3, 5, 0), "unwired site 3 MUST be rejected!");
    assert!(!is_causal(0, 4, 5, 1), "unwired site 4 MUST be rejected!");

    // steer_check_causal_bases rejects same-layer m -> O cycle
    let tap_m_l5 = TapBasis {
        layer: 5,
        site_id: 1, // m (post-attn)
        repr_kind: MI_TAP_REPR_SPARSE,
        site_dim: 64,
        rows: 1,
        max_abs_v: 1,
        max_abs_wire: 2047,
        row_kinds: vec![0],
        row_scale_bits: vec![0],
        v_tilde: vec![],
        indices: vec![0],
        digest: Digest::zero(),
    };
    let steer_o_l5 = parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_COND_GT, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, 4, 0, 32, 100, 1000, &[1], &[10],
    ), 32, 64, 256).unwrap();
    assert!(steer_check_causal_bases(&steer_o_l5, &[tap_m_l5]).is_err());

    // PROPORTIONAL i64::MIN & i128::MIN edge cases — zero panics, exact rounding + clamping!
    assert_eq!(steer_round_half_away_from_zero(3, 1), Some(2));
    assert_eq!(steer_round_half_away_from_zero(-3, 1), Some(-2));
    assert_eq!(steer_round_half_away_from_zero(i128::MIN, 0), Some(i128::MIN));
    assert_eq!(steer_round_half_away_from_zero(i128::MIN, 1), Some(i128::MIN / 2));
    assert_eq!(steer_round_half_away_from_zero(i128::MAX, 48), Some((i128::MAX >> 48) + 1));
    assert!(steer_round_half_away_from_zero(0, 49).is_none());

    let prop_spec = parse_steer_spec(&build_valid_slst_sparse(
        5, 0, 64, MI_STEER_GATE_PROPORTIONAL, MI_STEER_FLAG_REPLY_SPAN,
        0, 0, 0, 0, -32, 20, 32, 100, 0, &[1], &[10],
    ), 32, 64, 256).unwrap();
    let extreme_coords = [i64::MIN, i64::MAX, 0, -1, 1, -(1i64 << 19), 1i64 << 19];
    let w = steer_eval_gates(&prop_spec, Some(&extreme_coords), 1, 7, 0, 7).expect("PROPORTIONAL extreme");
    assert_eq!(w[0], 32, "alpha=-32 * i64::MIN must clamp to +max_abs_w=32");
    assert_eq!(w[1], -32, "alpha=-32 * i64::MAX must clamp to -max_abs_w=-32");
    assert_eq!(w[2], 0);
    assert_eq!(w[5], 16, "alpha=-32 * -2^19 >> 20 = +16");
    assert_eq!(w[6], -16, "alpha=-32 * +2^19 >> 20 = -16");
}

#[test]
fn tamper_iop_sumcheck_psc_base_lookup_smallness_rejected() {
    use fp_core::chain::{FirstQuery, VerifierTranscript};
    use fp_core::code::Code;
    use fp_core::field::{add_e, mul_e, one_e, zero_e, GoldilocksE, GoldilocksF};
    use fp_core::hash::Digest;
    use fp_core::iop::iopp::verify_base_case;
    use fp_core::iop::lin::{
        lin_check_eval, verify_foldeq_columns, verify_link_equality_before_cut, IndexShape,
    };
    use fp_core::iop::lookup::{forest_shape, LkpPublicBounds, LookupCallSpec};
    use fp_core::iop::smallness::{verify_smallness_digit_decomp, verify_smallness_tie_e};
    use fp_core::iop::sumcheck::{poly_at, verify_plain_sumcheck};
    use fp_core::reader::SliceReader;
    use fp_core::tree::{OracleTreeShape, PositionList};

    let f_of = |v: u64| GoldilocksF::from_u64(v);
    let e_of = |a: [u64; 3]| GoldilocksE::from_f3(f_of(a[0]), f_of(a[1]), f_of(a[2]));
    let d_of = |w: [u32; 8]| Digest { w };
    let make_tr = |label: u64, cfg: Digest, r: &mut SliceReader<'_>| {
        let fq = FirstQuery {
            label,
            parameters: cfg,
            statement: vec![0x01, 0x02],
            record: vec![],
            salted: false,
            salt_in_proof: false,
            salt: Digest::zero(),
        };
        VerifierTranscript::start(fq, cfg, 8, r).unwrap()
    };

    // 1. Tampered plain sumcheck round coefficient -> MUST be rejected!
    {
        let cfg = Digest { w: [0x22222222; 8] };
        let g0 = [e_of([10, 0, 0]), e_of([20, 0, 0]), e_of([10, 0, 0])];
        let claim0 = add_e(poly_at(&g0, zero_e()), poly_at(&g0, one_e()));
        let mut proof = Vec::new();
        for x in &g0 {
            for j in 0..3 {
                proof.extend_from_slice(&x.0[j].to_le_bytes());
            }
        }
        // Perturb g0[0] by +1 -> g0(0) + g0(1) != claim0
        proof[0] ^= 0x01;
        let mut sr = SliceReader::new(&proof);
        let mut tr = make_tr(0x53430002u64, cfg, &mut sr);
        assert!(verify_plain_sumcheck(&mut tr, &mut sr, &[2], claim0, 0).is_err());
        // Truncated sumcheck proof
        let mut sr_t = SliceReader::new(&proof[..10]);
        let mut tr_t = make_tr(0x53430002u64, cfg, &mut sr_t);
        assert!(verify_plain_sumcheck(&mut tr_t, &mut sr_t, &[2], claim0, 0).is_err());
    }

    // 2. Tampered ZK & non_zk BASE proofs: bad target, flipped M' coeff, flipped R' tail, flipped Merkle opening!
    for is_zk in [true, false] {
        let (label, cfg_w, in_root_w, target_a, c_form_a, orig_proof, r_tail, salt_b, n_masks) =
            if is_zk {
                (
                    iop_vecs_tamper::BASE_ZK_LABEL,
                    iop_vecs_tamper::BASE_ZK_CFG,
                    iop_vecs_tamper::BASE_ZK_IN_ROOT,
                    iop_vecs_tamper::BASE_ZK_TARGET,
                    iop_vecs_tamper::BASE_ZK_C_FORM,
                    iop_vecs_tamper::BASE_ZK_PROOF,
                    2u64,
                    40usize,
                    1usize,
                )
            } else {
                (
                    iop_vecs_tamper::BASE_NZK_LABEL,
                    iop_vecs_tamper::BASE_NZK_CFG,
                    iop_vecs_tamper::BASE_NZK_IN_ROOT,
                    iop_vecs_tamper::BASE_NZK_TARGET,
                    iop_vecs_tamper::BASE_NZK_C_FORM,
                    iop_vecs_tamper::BASE_NZK_PROOF,
                    0u64,
                    0usize,
                    0usize,
                )
            };
        let cfg = d_of(cfg_w);
        let code = Code {
            log_n: 5,
            ell: 8,
            r: r_tail,
        };
        let c_form: Vec<GoldilocksE> = c_form_a.iter().copied().map(e_of).collect();
        let mask_forms: Vec<Vec<GoldilocksE>> = if is_zk {
            vec![iop_vecs_tamper::BASE_ZK_D_FORM.iter().copied().map(e_of).collect()]
        } else {
            vec![]
        };

        let run_base = |proof_bytes: &[u8], target: GoldilocksE| {
            let mut sr = SliceReader::new(proof_bytes);
            let mut tr = make_tr(label, cfg, &mut sr);
            let run_d = tr.chain.rho;
            let star_root = match tr.recv_digest(&mut sr) {
                Some(d) => d,
                None => return false,
            };
            let make_ts = |tree_no: u32| OracleTreeShape {
                log_n: 5,
                log_n_zk: 5,
                main_symbols: vec![3],
                mask_symbols: vec![if is_zk { 3 } else { 0 }],
                tree_number: tree_no,
                salt_bytes: salt_b as u64,
                stored: false,
                allow_zero_salt: !is_zk,
                run: run_d,
                parameters: cfg,
            };
            let ts_in = make_ts(1);
            let ts_star = make_ts(2);
            verify_base_case(
                &mut tr,
                &mut sr,
                code,
                code,
                n_masks,
                &c_form,
                &mask_forms,
                target,
                d_of(in_root_w),
                &ts_in,
                star_root,
                &ts_star,
                4,
                0,
                0,
            )
            .is_ok()
        };

        // Sanity: untampered passes
        assert!(run_base(orig_proof, e_of(target_a)));
        // Bad target (+1) -> rejected
        let bad_target = add_e(e_of(target_a), one_e());
        assert!(!run_base(orig_proof, bad_target));
        // Bitflip in star_root (byte 0), target* (byte 32), M' (byte 60), opening (last byte) -> ALL rejected!
        for &pos in &[0usize, 32, 60, orig_proof.len() - 1] {
            let mut tampered = orig_proof.to_vec();
            tampered[pos] ^= 0x01;
            assert!(!run_base(&tampered, e_of(target_a)), "BASE is_zk={is_zk} byte {pos} tamper NOT caught!");
        }
        // Truncated BASE proof
        assert!(!run_base(&orig_proof[..orig_proof.len() - 1], e_of(target_a)));
    }

    // 3. Tampered FOLDEQ opening (ZK & non_zk) -> MUST fail Merkle check!
    {
        let tc = Code { log_n: 5, ell: 8, r: 0 };
        let pos = PositionList::from_draws(vec![3, 11, 25], 5).unwrap();
        let idx_nzk = IndexShape { code: tc, v: 2, answers: 1, salt_bytes: 0, non_zk: true };
        let cfg = d_of(iop_vecs_tamper::FOLDEQ_NZK_CFG);
        let ts = OracleTreeShape {
            log_n: 5, log_n_zk: 5, main_symbols: vec![4], mask_symbols: vec![0],
            tree_number: 0, salt_bytes: 0, stored: true, allow_zero_salt: true,
            run: Digest::zero(), parameters: cfg,
        };
        let gamma = [e_of(iop_vecs_tamper::FOLDEQ_NZK_GAMMA[0]), e_of(iop_vecs_tamper::FOLDEQ_NZK_GAMMA[1])];
        let mut bad_op = iop_vecs_tamper::FOLDEQ_NZK_OPENING.to_vec();
        bad_op[0] ^= 0x01;
        let mut sr = SliceReader::new(&bad_op);
        assert!(verify_foldeq_columns(&mut sr, d_of(iop_vecs_tamper::FOLDEQ_NZK_ROOT), &ts, &idx_nzk, &gamma, &pos).is_err());
    }

    // 4. Lookup Forest `< 2^32` forest-keys guard, bad depth, bad planes, LkpPublicBounds overflow
    {
        // d_t + r_k >= 32 -> MUST reject! (2 calls with n = 31 => d_t = 31, nt = 2, r_k = 1 => 31 + 1 = 32 >= 32!)
        let over_32 = vec![
            LookupCallSpec { k: 8, n: 31, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: vec![] },
            LookupCallSpec { k: 8, n: 31, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: vec![] },
        ];
        assert!(forest_shape(&over_32, 31).is_err(), "< 2^32 forest-keys guard MUST reject d_t+r_k=32!");

        // Depth < 10 -> rejected
        let shallow = vec![
            LookupCallSpec { k: 8, n: 9, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: vec![] },
        ];
        assert!(forest_shape(&shallow, 12).is_err());

        // Bad planes kappa != 5 -> rejected
        let bad_planes = vec![
            LookupCallSpec { k: 8, n: 12, kappa: 4, fn_kind: 0, t0: 0, has_tau: false, tau: vec![] },
        ];
        assert!(forest_shape(&bad_planes, 12).is_err());

        // LkpPublicBounds overflow: sum 2^{v_i} >= 2^planes -> rejected
        let bad_bounds = LkpPublicBounds {
            part_bits: vec![32],
            d: 8,
            mu: 5,
            live: 32,
        };
        assert!(bad_bounds.validate().is_err());
    }

    // 5. Smallness & Lin/Link tamper
    {
        assert!(verify_smallness_digit_decomp(100, 100, 128).is_ok());
        assert!(verify_smallness_digit_decomp(100, 101, 128).is_err());
        assert!(verify_smallness_digit_decomp(100, 1024, 128).is_err());
        assert!(verify_smallness_tie_e(&[one_e()], &[2], one_e()).is_err());
        assert!(verify_smallness_tie_e(&[one_e()], &[1], zero_e()).is_err());

        let row0 = vec![one_e(), one_e(), one_e(), one_e()];
        let mut bad_further = row0.clone();
        bad_further[1] = zero_e(); // differs BEFORE cut=2!
        assert!(verify_link_equality_before_cut(&row0, &bad_further, &[e_of([7, 8, 9])], 2).is_err());

        let w = [one_e(), one_e()];
        let psi = [e_of([3, 4, 5])];
        assert!(lin_check_eval(&w, &psi, zero_e(), mul_e(one_e(), e_of([2, 0, 0]))).is_err());
    }
}


#[test]
fn tamper_phase4c_audit_regressions_high1_to_low4() {
    use fp_core::chain::{FirstQuery, VerifierTranscript};
    use fp_core::code::Code;
    use fp_core::field::{one_e, zero_e, GoldilocksE, GoldilocksF};
    use fp_core::hash::Digest;
    use fp_core::iop::iopp::{
        opening_e_symbol, opening_f_as_e_symbol, verify_base_case, verify_cs_round, IoppStage,
        MAX_CS_FOLD_K,
    };
    use fp_core::iop::lin::{
        link_check_shape, verify_foldeq_columns, verify_link_equality_before_cut, IndexShape,
        LinkShape,
    };
    use fp_core::iop::lookup::{
        forest_join_claim, forest_phi_b, forest_phi_p, forest_plane_cols, forest_shape,
        verify_lookup_forest, ForestTranscriptOut, ForestWorkBits, LookupCallSpec,
    };
    use fp_core::iop::psc::{
        verify_product_level, AffForm, MaskLedger, SlotBank, SlotPsc,
    };
    use fp_core::iop::smallness::{
        place_z_pieces, verify_smallness_digit_decomp, SmallnessPiece,
    };
    use fp_core::iop::sumcheck::verify_plain_sumcheck;
    use fp_core::reader::SliceReader;
    use fp_core::tree::{Opening, OracleTreeShape, PositionList};

    let f_of = |v: u64| GoldilocksF::from_u64(v);
    let e_of = |a: [u64; 3]| GoldilocksE::from_f3(f_of(a[0]), f_of(a[1]), f_of(a[2]));
    let d_of = |w: [u32; 8]| Digest { w };
    let make_tr = |label: u64, cfg: Digest, r: &mut SliceReader<'_>| {
        let fq = FirstQuery {
            label,
            parameters: cfg,
            statement: vec![0x01, 0x02],
            record: vec![],
            salted: false,
            salt_in_proof: false,
            salt: Digest::zero(),
        };
        VerifierTranscript::start(fq, cfg, 8, r).unwrap()
    };

    // ---- HIGH-1: IndexShape answers == 0 rejected; FOLDEQ table_shape mismatch & sticky r.refuse() ----
    {
        let tc = Code { log_n: 5, ell: 8, r: 0 };
        let bad_ans0 = IndexShape {
            code: tc,
            v: 2,
            answers: 0,
            salt_bytes: 40,
            non_zk: false,
        };
        assert!(!bad_ans0.is_valid(), "HIGH-1: answers == 0 MUST be rejected");

        let zk_idx = IndexShape {
            code: tc,
            v: 2,
            answers: 1,
            salt_bytes: 40,
            non_zk: false,
        };
        assert!(zk_idx.is_valid());
        let pos = PositionList::from_draws(vec![3, 11, 25], 5).unwrap();
        let gamma = [
            e_of(iop_vecs_tamper::FOLDEQ_ZK_GAMMA[0]),
            e_of(iop_vecs_tamper::FOLDEQ_ZK_GAMMA[1]),
        ];
        // Mismatched non_zk/salt_bytes table_shape (unsalted table paired with ZK IndexShape)
        let bad_ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![4],
            mask_symbols: vec![0],
            tree_number: 0,
            salt_bytes: 0,
            stored: true,
            allow_zero_salt: true,
            run: Digest::zero(),
            parameters: d_of(iop_vecs_tamper::FOLDEQ_ZK_CFG),
        };
        let mut sr = SliceReader::new(iop_vecs_tamper::FOLDEQ_ZK_OPENING);
        assert!(verify_foldeq_columns(
            &mut sr,
            d_of(iop_vecs_tamper::FOLDEQ_ZK_ROOT),
            &bad_ts,
            &zk_idx,
            &gamma,
            &pos
        )
        .is_err());
        assert!(!sr.is_ok(), "HIGH-1: FOLDEQ shape mismatch MUST refuse reader");

        // Non-zero mask_width rejected
        let bad_mask_ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![4],
            mask_symbols: vec![3],
            tree_number: 0,
            salt_bytes: 40,
            stored: true,
            allow_zero_salt: false,
            run: Digest::zero(),
            parameters: d_of(iop_vecs_tamper::FOLDEQ_ZK_CFG),
        };
        let mut sr2 = SliceReader::new(iop_vecs_tamper::FOLDEQ_ZK_OPENING);
        assert!(verify_foldeq_columns(
            &mut sr2,
            d_of(iop_vecs_tamper::FOLDEQ_ZK_ROOT),
            &bad_mask_ts,
            &zk_idx,
            &gamma,
            &pos
        )
        .is_err());
        assert!(!sr2.is_ok());

        // Bad root -> check_opening fails AND sets sticky refusal on SliceReader!
        let ok_ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![4],
            mask_symbols: vec![0],
            tree_number: 0,
            salt_bytes: 40,
            stored: true,
            allow_zero_salt: false,
            run: Digest::zero(),
            parameters: d_of(iop_vecs_tamper::FOLDEQ_ZK_CFG),
        };
        let mut sr3 = SliceReader::new(iop_vecs_tamper::FOLDEQ_ZK_OPENING);
        assert!(verify_foldeq_columns(
            &mut sr3,
            Digest { w: [0xDEADBEEF; 8] },
            &ok_ts,
            &zk_idx,
            &gamma,
            &pos
        )
        .is_err());
        assert!(!sr3.is_ok(), "HIGH-1: FOLDEQ opening failure MUST refuse reader");
    }

    // ---- HIGH-2: opening_e_symbol cross-column spill, BASE input_root == star_root & shape checks, CS k > MAX_CS_FOLD_K ----
    {
        // Cross-column spill prevented: width = 2 (2 columns => 4 symbols total), row_offset_f = 0 needs 3 > 2 -> None!
        let op = Opening {
            columns: vec![f_of(1), f_of(2), f_of(3), f_of(4)],
            main_width: 2,
            mask_width: 0,
            salts: vec![],
            given: vec![],
        };
        assert!(opening_e_symbol(&op, 0, 0).is_none(), "HIGH-2: cross-column spill MUST return None");
        assert!(opening_f_as_e_symbol(&op, 0, 2).is_none(), "HIGH-2: cross-column f read MUST return None");
        assert!(opening_f_as_e_symbol(&op, 0, 1).is_some());

        // BASE: input_root == star_root MUST be rejected, and ZK code with allow_zero_salt MUST be rejected
        let cfg = d_of(iop_vecs_tamper::BASE_ZK_CFG);
        let code = Code { log_n: 5, ell: 8, r: 2 };
        let c_form: Vec<GoldilocksE> = iop_vecs_tamper::BASE_ZK_C_FORM.iter().copied().map(e_of).collect();
        let d_form: Vec<GoldilocksE> = iop_vecs_tamper::BASE_ZK_D_FORM.iter().copied().map(e_of).collect();
        let mask_forms = vec![d_form];
        let in_root = d_of(iop_vecs_tamper::BASE_ZK_IN_ROOT);
        let mut sr = SliceReader::new(iop_vecs_tamper::BASE_ZK_PROOF);
        let mut tr = make_tr(iop_vecs_tamper::BASE_ZK_LABEL, cfg, &mut sr);
        let run_d = tr.chain.rho;
        let _star_root = tr.recv_digest(&mut sr).unwrap();
        let ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![3],
            mask_symbols: vec![3],
            tree_number: 1,
            salt_bytes: 40,
            stored: false,
            allow_zero_salt: false,
            run: run_d,
            parameters: cfg,
        };
        assert!(verify_base_case(
            &mut tr,
            &mut sr,
            code,
            code,
            1,
            &c_form,
            &mask_forms,
            e_of(iop_vecs_tamper::BASE_ZK_TARGET),
            in_root,
            &ts,
            in_root, // same root as input_root!
            &ts,
            4,
            0,
            0
        )
        .is_err());
        assert!(!tr.is_ok_with(&sr), "HIGH-2: BASE input_root == star_root MUST refuse");

        // ZK code (r=2) with allow_zero_salt=true MUST be rejected
        let mut sr_z = SliceReader::new(iop_vecs_tamper::BASE_ZK_PROOF);
        let mut tr_z = make_tr(iop_vecs_tamper::BASE_ZK_LABEL, cfg, &mut sr_z);
        let star_r = tr_z.recv_digest(&mut sr_z).unwrap();
        let bad_ts_z = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![3],
            mask_symbols: vec![3],
            tree_number: 1,
            salt_bytes: 0,
            stored: false,
            allow_zero_salt: true,
            run: tr_z.chain.rho,
            parameters: cfg,
        };
        assert!(verify_base_case(
            &mut tr_z,
            &mut sr_z,
            code,
            code,
            1,
            &c_form,
            &mask_forms,
            e_of(iop_vecs_tamper::BASE_ZK_TARGET),
            in_root,
            &bad_ts_z,
            star_r,
            &bad_ts_z,
            4,
            0,
            0
        )
        .is_err());
        assert!(!tr_z.is_ok_with(&sr_z));

        // CS: k > MAX_CS_FOLD_K (e.g., k = 24 DoS) MUST be rejected immediately with 0 allocation!
        let mut sr_cs = SliceReader::new(&[]);
        let mut tr_cs = make_tr(0x43530001u64, cfg, &mut sr_cs);
        let cs_shape = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![3],
            mask_symbols: vec![0],
            tree_number: 1,
            salt_bytes: 0,
            stored: false,
            allow_zero_salt: true,
            run: tr_cs.chain.rho,
            parameters: cfg,
        };
        let bad_k = MAX_CS_FOLD_K + 1;
        let big_gamma = vec![one_e(); bad_k as usize];
        assert!(verify_cs_round(
            &mut tr_cs,
            &mut sr_cs,
            Code { log_n: 5, ell: 8, r: 0 },
            in_root,
            &cs_shape,
            bad_k,
            &big_gamma,
            4,
            false,
            0
        )
        .is_err());
        assert!(!tr_cs.is_ok_with(&sr_cs));
    }

    // ---- HIGH-3: forest_join_claim with empty or mismatched calls MUST return Err, NEVER panic ----
    {
        let calls = vec![LookupCallSpec {
            k: 8,
            n: 10,
            kappa: 5,
            fn_kind: 0,
            t0: 0,
            has_tau: false,
            tau: vec![],
        }];
        let h = forest_shape(&calls, 12).unwrap();
        let dummy_psc = SlotPsc {
            start: AffForm::zero(),
            target: zero_e(),
            eps: one_e(),
            claim: zero_e(),
            first: 0,
            vars: vec![],
            challenges: vec![],
            ended: false,
            row_made: false,
        };
        let out = ForestTranscriptOut {
            shape: h,
            theta: zero_e(),
            alpha: one_e(),
            pad_factor: one_e(),
            rows: vec![],
            leaves_psc: dummy_psc,
            leaves_a: zero_e(),
            s_bit: 0,
            zx: vec![],
            zy: vec![],
            e_weights: vec![one_e()],
            c_end: AffForm::zero(),
            zb0: vec![],
            zb1: vec![],
            t_t: vec![],
        };
        let kf = vec![AffForm::zero()];
        assert!(forest_join_claim(&out, &[], &kf).is_err(), "HIGH-3: empty calls MUST return Err, not panic");
    }

    // ---- MEDIUM-1: verify_lookup_forest sticky refusal on bad setup ----
    {
        let cfg = Digest { w: [0x33333333; 8] };
        let mut sr = SliceReader::new(&[]);
        let mut tr = make_tr(0x4c4b5001u64, cfg, &mut sr);
        let mut bank = SlotBank::new(64).unwrap();
        let mut slot = 0u32;
        assert!(verify_lookup_forest(
            &mut bank,
            &mut tr,
            &mut sr,
            &[], // invalid empty calls
            &[],
            &mut slot,
            12,
            ForestWorkBits::zero()
        )
        .is_err());
        assert!(!tr.is_ok_with(&sr), "MEDIUM-1: verify_lookup_forest MUST refuse transcript on setup error");
    }

    // ---- MEDIUM-2: link_check_shape rejects non-pow2 rows when !rows_high & cut == 0 rejected ----
    {
        let base_codes = vec![
            Code { log_n: 6, ell: 16, r: 0 },
            Code { log_n: 6, ell: 16, r: 0 },
        ];
        let mask_codes = vec![
            Code { log_n: 5, ell: 8, r: 0 },
            Code { log_n: 6, ell: 32, r: 0 },
        ];
        let bad_non_pow2 = LinkShape {
            table: IndexShape {
                code: base_codes[0],
                v: 2,
                answers: 1,
                salt_bytes: 0,
                non_zk: true,
            },
            columns_first: 2,
            columns_further: 4,
            code_idx: 0,
            mask_code_idx: 0,
            rows: 3, // non-power-of-two with rows_high = false -> vector_room == 0!
            rows_high: false,
            later: vec![IoppStage {
                code_idx: 1,
                mask_code_idx: 1,
                k: 0,
                h: 0,
            }],
        };
        assert!(link_check_shape(&base_codes, &mask_codes, &bad_non_pow2, 1).is_err());

        // cut == 0 MUST be rejected even if rows differ!
        let r0 = vec![one_e(), one_e()];
        let r1 = vec![zero_e(), zero_e()];
        assert!(verify_link_equality_before_cut(&r0, &r1, &[], 0).is_err());
    }

    // ---- MEDIUM-3: verify_product_level rejects duplicate indices in `order` ----
    {
        let cfg = Digest { w: [0x44444444; 8] };
        let mut sr = SliceReader::new(&[]);
        let mut tr = make_tr(0x50524f44u64, cfg, &mut sr);
        let mut bank = SlotBank::new(64).unwrap();
        let mut slot = 0u32;
        let rho = [one_e(), one_e()];
        // Duplicate variable index [0, 0] instead of permutation of 0..2
        assert!(verify_product_level(
            &mut bank,
            &mut tr,
            &mut sr,
            &mut slot,
            2,
            &rho,
            &AffForm::constant(one_e()),
            &[0, 0],
            0,
            0,
            0,
            0
        )
        .is_err());
        assert!(!tr.is_ok_with(&sr), "MEDIUM-3: duplicate order MUST reject and refuse");
    }

    // ---- MEDIUM-4: forest_phi_p / forest_phi_b aligned up to lm = 17..=21 (test lm = 17) ----
    {
        let calls = vec![LookupCallSpec {
            k: 12,
            n: 12,
            kappa: 5,
            fn_kind: 0,
            t0: 0,
            has_tau: false,
            tau: vec![],
        }];
        let h = forest_shape(&calls, 12).unwrap();
        assert_eq!(forest_plane_cols(&h, 17), Some(1));
        assert_eq!(forest_phi_p(17).unwrap().len(), 1 << 17);
        let zb = vec![one_e(); (5 + h.d()) as usize];
        assert_eq!(forest_phi_b(&h, &zb, 17).unwrap().len(), 1 << 17);
    }

    // ---- LOW-1, LOW-2, LOW-3, LOW-4 ----
    {
        // LOW-1: MaskLedger::take_one near u32::MAX must not wrap to 0
        let mut ledger = MaskLedger::new(0, u32::MAX, 2, 1, 0).unwrap();
        assert!(ledger.take_one().is_none(), "LOW-1: MaskLedger near u32::MAX MUST NOT wrap");

        // LOW-2: verify_plain_sumcheck with empty degrees checks tr.is_ok_with(r)
        let cfg = Digest { w: [0x55555555; 8] };
        let mut sr = SliceReader::new(&[]);
        let mut tr = make_tr(0x53430099u64, cfg, &mut sr);
        tr.refuse(&mut sr);
        assert!(verify_plain_sumcheck(&mut tr, &mut sr, &[], one_e(), 0).is_err());

        // LOW-3: place_z_pieces rejects non-pow2 r_p; verify_smallness_digit_decomp rejects i64::MAX overflow
        let bad_piece = SmallnessPiece {
            tree: 0,
            row: 0,
            r0: 0,
            r_p: 3, // non-power-of-two!
            c0: 0,
            c_p: 4,
            cp_pow2: 4,
            off: 0,
            a: 0,
            b: 0,
        };
        assert!(place_z_pieces(&[bad_piece]).is_err());
        assert!(verify_smallness_digit_decomp(i64::MAX, 0, 0).is_err());

        // LOW-4: steer_eval_gates rejects tap_rows > MI_TAP_MAX_ROWS cleanly without overflow
        let mut steer_spec = fp_core::mi::steer::SteerSpec::empty();
        steer_spec.gate_mode = fp_core::mi::steer::MI_STEER_GATE_COND_GT;
        steer_spec.t_start = 0;
        steer_spec.t_end = 2;
        steer_spec.alpha = 1;
        let coords = vec![0i64; 16];
        assert!(fp_core::mi::steer::steer_eval_gates(
            &steer_spec,
            Some(&coords),
            fp_core::mi::tap::MI_TAP_MAX_ROWS + 1,
            2,
            0,
            0,
        )
        .is_err());
    }
}

#[test]
fn phase4d_remediation_unit_regressions() {
    use fp_core::code::Code;
    use fp_core::configure::{
        iopp_sized_fault, lin_fault, lin_rows_of, lkp_live_blocks, req_fault, req_layout_valid,
        wf_covers_all_rows, wf_fault, ArrayName, Codes, FoldeqShape, IoppChoice, IoppStageSpec,
        LaidMatrix, LinShape, OracleNotice, OracleSpec, ReqArray, ReqLayout, ReqLink, ReqMessage,
        ReqShape, WfLookup, WfMatrix, WfPart, WfPublic, WfRun, NONE_ID, REQ_MOST_ROWS,
    };
    use fp_core::field::GoldilocksF;
    use fp_core::iop::psc::AffForm;
    use fp_core::layers::group::rope_pair_for_layer;
    use fp_core::layers::lookup_small::{HTailF2, PlaceF};
    use fp_core::layers::model::{validate_model_weight_policy, Lay, ModelHdr, PublicTables};
    use fp_core::layers::subproof::{build_row4, e_i64, led_lines4};
    use fp_core::layers::weights::{WsLay, WsShape};
    use fp_core::numbers::{
        plan_lookup_wf, pow2_at_least, Big, Bound, CodeSize, Dir, GroupSize, Plan, Real, Stage,
        TableDistances, Word,
    };
    use fp_core::params::{
        parse_model_policy, parse_parameters, KlLayerRecord, KlScales, LaidBlock, Setting,
        TableShape,
    };
    use fp_core::plan::Scope;

    // ---- CRIT-2: wf_fault catches d + planes >= 64, live >= (1<<mu), (keys>>planes) != 0, uncovered rows ----
    {
        let mut codes = Codes::empty();
        let c_base = codes.place_base(Code { log_n: 10, ell: 128, r: 0 });
        let c_mask = codes.place_mask(Code { log_n: 10, ell: 64, r: 0 });
        let c_last = codes.place_base(Code { log_n: 10, ell: 64, r: 0 });
        let lkp_overflow = WfLookup {
            d: 13,
            mu: 6,
            live: 52, // d + planes = 13 + 52 = 65 >= 64!
            digit_weight: vec![GoldilocksF::one()],
            offset: GoldilocksF::from_u64(4096),
            padding_key: GoldilocksF::zero(),
            parts: vec![WfPart {
                log_places: 11,
                runs: vec![WfRun { first_place: 0, first_row: 0, places: 1, stride: 0 }],
            }],
            first_bound: vec![],
        };
        let wf_pub = WfPublic {
            lookups: vec![lkp_overflow],
            message: OracleNotice {
                shape: OracleSpec {
                    code: c_base,
                    mask_code: c_mask,
                    main_rows: 1,
                    main_deg: 1,
                    mask_rows: 4,
                    answers: 1,
                },
                leaf_class: 0,
            },
            message_id: 1,
            stages: vec![
                IoppStageSpec { code: c_base, mask_code: c_mask, k: 1, h: 0 },
                IoppStageSpec { code: c_last, mask_code: c_mask, k: 0, h: 0 },
            ],
            choice: IoppChoice { masks_ride: true },
        };
        let mat = WfMatrix { k_col: 40, rows: 1 };
        assert!(wf_fault(&codes, &wf_pub, &mat), "CRIT-2: d + planes = 65 >= 64 MUST fault");

        // live == (1 << mu) MUST fault
        let mut wf_live = wf_pub.clone();
        wf_live.lookups[0].d = 8;
        wf_live.lookups[0].mu = 3;
        wf_live.lookups[0].live = 8; // == 1 << 3!
        assert!(wf_fault(&codes, &wf_live, &WfMatrix { k_col: 2, rows: 1 }));

        // Uncovered rows MUST fail wf_covers_all_rows
        let mut wf_uncov = wf_pub.clone();
        wf_uncov.lookups[0].d = 8;
        wf_uncov.lookups[0].mu = 3;
        wf_uncov.lookups[0].live = 6;
        wf_uncov.lookups[0].parts[0].log_places = 2;
        assert!(!wf_covers_all_rows(&wf_uncov, 0, &WfMatrix { k_col: 2, rows: 2 }));
        assert!(wf_fault(&codes, &wf_uncov, &WfMatrix { k_col: 2, rows: 2 }));
    }

    // ---- CRIT-1 & HIGH-6: lin_fault, req_fault, iopp_sized_fault ----
    {
        let mut codes = Codes::empty();
        let c0 = codes.place_base(Code { log_n: 8, ell: 64, r: 0 });
        let m0 = codes.place_mask(Code { log_n: 8, ell: 32, r: 0 });
        let c1 = codes.place_base(Code { log_n: 8, ell: 32, r: 0 });
        let tbl = TableShape {
            code: Code { log_n: 8, ell: 16, r: 0 },
            v: 2,
            answers: 1,
            salt_bytes: 0,
            non_zk: true,
        };
        let bad_lin = LinShape {
            fold: FoldeqShape {
                index: tbl,
                distances: TableDistances::zero(),
                u: OracleSpec { code: c0, mask_code: NONE_ID, main_rows: 1, main_deg: 3, mask_rows: 0, answers: 1 },
                rows_high: true,
                leaf_class: 0,
                columns: 1,
            },
            k_lo: 2,
            matrix_rows: 100, // 100 << 2 = 400 > table.plain() = 13!
            omega: OracleSpec { code: c0, mask_code: NONE_ID, main_rows: 2, main_deg: 3, mask_rows: 0, answers: 1 },
            w: OracleSpec { code: c0, mask_code: NONE_ID, main_rows: 1, main_deg: 3, mask_rows: 0, answers: 1 },
            omega_rows_high: true,
            w_rows_high: true,
            shared_split: OracleSpec::empty(),
            own_split: OracleSpec::empty(),
            omega_leaf_class: 1,
            shared_split_leaf_class: 2,
            w_leaf_class: 0,
            own_split_leaf_class: 3,
            shared_mask_code: m0,
            own_mask_code: m0,
            masks_ahead: true,
            test_u: vec![
                IoppStageSpec { code: c0, mask_code: m0, k: 1, h: 0 },
                IoppStageSpec { code: c1, mask_code: m0, k: 0, h: 0 },
            ],
            test_omega: vec![],
            test_own: vec![
                IoppStageSpec { code: c0, mask_code: m0, k: 1, h: 0 },
                IoppStageSpec { code: c1, mask_code: m0, k: 0, h: 0 },
            ],
            test_own_omega: vec![],
            choice: IoppChoice { masks_ride: true },
        };
        assert!(lin_fault(&codes, &bad_lin), "CRIT-1: matrix_rows << k_lo > plain MUST fault");

        // iopp_sized_fault catches mismatched r
        let bad_solved = vec![
            Stage { g: GroupSize { main: CodeSize { log_n: 8, ell: 64, r: 1, over_e: true }, mask: CodeSize { log_n: 8, ell: 32, r: 0, over_e: true }, k: 1, h: 0, slots: 1, rule: fp_core::numbers::Radius::Johnson, m: 3 }, t: 1, r_ood: 0 },
            Stage { g: GroupSize { main: CodeSize { log_n: 8, ell: 32, r: 0, over_e: true }, mask: CodeSize { log_n: 8, ell: 32, r: 0, over_e: true }, k: 0, h: 0, slots: 1, rule: fp_core::numbers::Radius::Johnson, m: 3 }, t: 1, r_ood: 0 },
        ];
        assert!(iopp_sized_fault(&codes, &bad_lin.test_u, &bad_solved));

        // req_fault catches life >= link.len() and rows > REQ_MOST_ROWS
        let bad_req = ReqShape {
            code: c0,
            mask_code: m0,
            link: vec![ReqLink {
                messages: vec![ReqMessage {
                    shape: OracleSpec { code: c0, mask_code: m0, main_rows: REQ_MOST_ROWS + 1, main_deg: 1, mask_rows: 1, answers: 1 },
                    leaf_class: 0,
                    moment: 0,
                    life: 5,
                }],
                plain: 0,
            }],
            at_start: vec![],
            answers: 1,
            last: bad_lin.test_u.clone(),
            choice: IoppChoice { masks_ride: true },
        };
        assert!(req_fault(&codes, &bad_req));
    }

    // ---- CRIT-3: Direct 4-limb Row4Aff + build_row4 + led_lines4 verification (all 74 cells!) ----
    {
        // Construct an exact honest 4-limb norm witness with nonzero p1, rr, rq spanning cells 63..73!
        let sig_val: u64 = 1_000_001; // odd -> s0 = 1
        let eps_val: u64 = 500;
        let mf: u32 = 45; // 2^45 / 1_000_001 = 35_184_337 -> Rhi = 2, p1 = 2_000_002 < 2^24!
        let two_val: u64 = 1u64 << (mf + 1);
        // 2^MF + floor(sig/2) = R * sig + rr, 0 <= rr < sig
        let numer = (1u64 << mf) + (sig_val / 2);
        let r_val = numer / sig_val;
        let rr_val = numer % sig_val;
        let rq_val = sig_val - 1 - rr_val;
        let r_lo_val = r_val & ((1u64 << 24) - 1);
        let r_hi_val = r_val >> 24;
        assert!(r_hi_val > 0, "choose parameters with nonzero Rhi so p1 is nonzero!");
        let p0_val: u128 = (sig_val as u128) * (sig_val as u128);
        let p1_prod: u128 = (r_lo_val as u128) * (sig_val as u128);
        let p2_prod: u128 = (r_hi_val as u128) * (sig_val as u128);
        assert!(p2_prod < (1u128 << 24), "p1 fits in 3 base-256 digits");
        let p1_val = p2_prod as u64;
        // V + eps = sig^2 + l1, l1 + h1 = 2*sig
        let l1_val: u64 = 12_345;
        let h1_val: u64 = 2 * sig_val - l1_val;
        let v_val: u64 = (p0_val as u64) + l1_val - eps_val;

        let mut dg = [0u64; 74];
        let put_dig = |arr: &mut [u64; 74], start: usize, n: usize, mut x: u64| {
            for j in 0..n {
                arr[start + j] = x & 0xff;
                x >>= 8;
            }
            assert_eq!(x, 0, "value overflowed {n} base-256 digits at {start}");
        };
        put_dig(&mut dg, 0, 8, v_val);
        // sig = dg[44]*2 + dg[45] + dg[46]*256 + dg[47]*65536 + dg[48]*2^24
        dg[45] = sig_val & 1;
        dg[44] = (sig_val >> 1) & 0x7f;
        dg[46] = (sig_val >> 8) & 0xff;
        dg[47] = (sig_val >> 16) & 0xff;
        dg[48] = (sig_val >> 24) & 0xff;
        put_dig(&mut dg, 49, 4, l1_val);
        put_dig(&mut dg, 53, 4, h1_val);
        put_dig(&mut dg, 57, 3, r_lo_val);
        put_dig(&mut dg, 60, 3, r_hi_val);
        put_dig(&mut dg, 63, 3, p1_val);
        put_dig(&mut dg, 66, 4, rr_val);
        put_dig(&mut dg, 70, 4, rq_val);

        let make_cells = |d: &[u64; 74]| -> Vec<AffForm> {
            d.iter().map(|&v| AffForm::constant(e_i64((v as i64) - 128))).collect()
        };
        let p_forms = [
            AffForm::constant(e_i64(p0_val as i64)),
            AffForm::constant(e_i64(p1_prod as i64)),
            AffForm::constant(e_i64(p2_prod as i64)),
        ];
        let two_form = AffForm::constant(e_i64(two_val as i64));

        let row = build_row4(&make_cells(&dg)).expect("build_row4");
        let lines = led_lines4(&row, &p_forms, e_i64(eps_val as i64), &two_form).expect("led_lines4");
        assert_eq!(lines.len(), 5);
        for (idx, line) in lines.iter().enumerate() {
            assert!(line.c.is_zero(), "honest 4-limb line {idx} must vanish, got {:?}", line.c);
        }

        // Flip EVERY digit cell in 63..74 (p1=63..65, rr=66..69, rq=70..73 — especially 71, 72, 73!)
        for cell in 63..74 {
            let mut bad_dg = dg;
            bad_dg[cell] ^= 1;
            let bad_row = build_row4(&make_cells(&bad_dg)).unwrap();
            let bad_lines = led_lines4(&bad_row, &p_forms, e_i64(eps_val as i64), &two_form).unwrap();
            let any_nonzero = bad_lines.iter().any(|l| !l.c.is_zero());
            assert!(
                any_nonzero,
                "CRIT-3: mutating 4-limb cell {cell} MUST break at least one led_lines4 equation!"
            );
        }
    }

    // ---- HIGH-4: Per-layer kl.layers[l].rp == 0 NoPE override ----
    {
        let tables = PublicTables {
            silu: vec![],
            sig: vec![],
            rope_cos: vec![1234, 5678],
            rope_sin: vec![-99, 42],
            texp: vec![],
        };
        let kl = KlScales {
            layers: vec![
                KlLayerRecord { kq: 0, kk: 0, kv: 0, ko: 0, kg: 0, ku: 0, kd: 0, m1: 0, k1: 0, m2: 0, k2: 0, sh: 0, rp: 0 },
                KlLayerRecord { kq: 0, kk: 0, kv: 0, ko: 0, kg: 0, ku: 0, kd: 0, m1: 0, k1: 0, m2: 0, k2: 0, sh: 0, rp: 1 },
            ],
            moe: vec![],
            h_kv: fp_core::hash::Digest::zero(),
        };
        let pol_bytes = std::fs::read("/home/cjams/llama3-8b-run/starklens_v1/config/policy.txt")
            .expect("read starklens_v1 policy.txt");
        let par = parse_parameters(&pol_bytes).expect("parse params");
        let mp = parse_model_policy(&pol_bytes, &par).expect("parse model policy");
        let mut h = ModelHdr::from_policy(&par, &mp).expect("ModelHdr");
        h.cs = 12;
        assert_eq!(rope_pair_for_layer(&tables, &kl, &h, 0, 0, 0, 4), Some((4096, 0)));
        assert_eq!(rope_pair_for_layer(&tables, &kl, &h, 1, 0, 0, 4), Some((1234, -99)));
        assert_eq!(rope_pair_for_layer(&tables, &kl, &h, 2, 0, 0, 4), None);

        // HIGH-3: validate_model_weight_policy catches bad wb, wb_h, vocab, theta0
        let dummy_lay = Lay {
            t_len: 16, lam: 2, n_gr: 1, pd: 4, pf: 4, s2: 4, nw: 1, nn: 2, ni: 4,
            dq: 4, dkv: 4, nqk: 8, l_pf: 2, l_fe: 0, l_pd: 2, ls: 2, l_dh: 2,
            ten: vec![], feat: [0; 4], filled: [0; 4], kcol: [0; 4], mrow: [0; 4], parts: [0; 4],
            xb_filled: 0, kxb: 0, mxb: 0, xb: fp_core::layers::model::TenAt::empty(),
            calls: vec![], tau_fc: vec![], tau_fl: vec![], tau_fs: vec![], lam_m: 0, l_ne: 0,
            kbm: 0,
            fo_shape: fp_core::iop::lookup::ForestShape { nc: 0, nt: 0, d_t: 0, k_t: 0, r_k: 0, c_k: 0, iota: vec![], first: vec![], call_of: vec![] },
            fo_pub: vec![], h_calls: fp_core::hash::Digest::zero(),
            kind_present: [true, true, true, true, true, true, true, false, false, false, false, false],
        };
        let ws_shape = WsShape {
            d_round: 32, n_layers: 2, d_model: 4, dh: 4, dkv: 4, dq: 4, f_dense: 4, fe: 0, ne: 0,
            vocab: 1024, eh: 1, is_moe: 0, moe: vec![0, 0],
        };
        let ws_lay = WsLay::build(&ws_shape, 12).expect("ws_lay");
        h.vocab = 1024;
        h.wb = [13, 13, 13, 13, 13, 13, 13, 0, 0, 0, 0, 0];
        h.wb_h = [21, 13];
        assert!(validate_model_weight_policy(&h, &dummy_lay, &ws_lay, 12));
        h.wb[0] = 14;
        assert!(!validate_model_weight_policy(&h, &dummy_lay, &ws_lay, 12));
        h.wb[0] = 13;
        h.wb[7] = 13; // absent kind nonzero -> header-absent-kind
        assert!(!validate_model_weight_policy(&h, &dummy_lay, &ws_lay, 12));
        h.wb[7] = 0;
        h.wb_h[0] = 20;
        assert!(!validate_model_weight_policy(&h, &dummy_lay, &ws_lay, 12));
        h.wb_h[0] = 21;
        h.theta0 = 0;
        assert!(!validate_model_weight_policy(&h, &dummy_lay, &ws_lay, 12));
    }

    // ---- HIGH-7, MED-2, MED-3: Big overflow, Real::add/Bound::sub precision, 256-limb divmod ----
    {
        // Big::two_to(8192) overflows cleanly (never silent 0!)
        let huge = Big::two_to(8192);
        assert!(huge.overflow, "HIGH-7: Big::two_to(8192) must set overflow=true, never zero");

        // Real::add(1, 2^-8200, Dir::Up) MUST be strictly > 1 (never 1!)
        let one = Real::from_u64(1);
        let tiny = Real::two_to(-8200);
        let sum_up = Real::add(&one, &tiny, Dir::Up);
        assert!(!sum_up.is_overflow() && Real::lt(&one, &sum_up), "HIGH-7: 1 + 2^-8200 rounded up MUST exceed 1");

        // Bound::sub(1, 2^-8200) MUST NOT invert lo > hi or wrap to 0
        let b_sub = Bound::sub(&Bound::from_u64(1), &Bound::from_real(tiny));
        assert!(!b_sub.bad && Real::le(&b_sub.lo, &b_sub.hi) && Real::lt(&b_sub.lo, &one));

        // 256-limb Big::divmod with leading zero bits in top limb MUST NOT panic!
        let mut div_w = vec![0u32; 256];
        div_w[0] = 7;
        div_w[255] = 1; // 31 leading zero bits in top limb!
        let divisor = Big { w: div_w, overflow: false };
        let dividend = Big::add(&divisor, &Big::from_u64(42));
        let (q, rem) = Big::divmod(&dividend, &divisor);
        assert!(!q.overflow && !rem.overflow);
        assert_eq!(q, Big::from_u64(1));
        assert_eq!(rem, Big::from_u64(42));

        // plan_lookup_wf with huge d = 8200 refuses cleanly
        let pol_bytes = std::fs::read("/home/cjams/llama3-8b-run/starklens_v1/config/policy.txt").unwrap();
        let par = parse_parameters(&pol_bytes).unwrap();
        let mut p = Plan::new(Setting::from_parameters(&par), Scope::Once);
        plan_lookup_wf(&mut p, 8200, 1, 0, &[4]);
        assert!(p.refused, "HIGH-7: plan_lookup_wf(d=8200) must refuse cleanly");

        // MED-3: extreme shift/edge guards never panic
        assert_eq!(CodeSize::empty().k_deg(), u64::MAX);
        assert_eq!(Word { log_n: 64, k: 1 }.n(), 0);
        let _ = Word::repeated(&CodeSize { log_n: 8, ell: 4, r: 0, over_e: false }, 64);
        assert_eq!(pow2_at_least(u64::MAX), u64::MAX);
    }

    // ---- MED-1, MED-4, MED-6, LOW-3: laid matrix, PlaceF, border_means, ArrayName, lin_rows_of, lkp_live_blocks ----
    {
        // MED-1: check_one_laid_matrix / req_layout_valid rejects empty matrix & huge bits without panic
        let mut codes = Codes::empty();
        let c0 = codes.place_base(Code { log_n: 8, ell: 64, r: 0 });
        let m0 = codes.place_mask(Code { log_n: 8, ell: 32, r: 0 });
        let rs = ReqShape {
            code: c0,
            mask_code: m0,
            link: vec![ReqLink {
                messages: vec![ReqMessage {
                    shape: OracleSpec { code: c0, mask_code: m0, main_rows: 1, main_deg: 1, mask_rows: 1, answers: 1 },
                    leaf_class: 0,
                    moment: 0,
                    life: 0,
                }],
                plain: 0,
            }],
            at_start: vec![],
            answers: 1,
            last: vec![],
            choice: IoppChoice { masks_ride: true },
        };
        let bad_layout = ReqLayout {
            link: vec![vec![ReqArray {
                name: ArrayName::from_bytes(b"A"),
                message: 0,
                laid: LaidMatrix {
                    size_i: 1,
                    size_c: 1,
                    blocks: vec![LaidBlock {
                        first_i: 0, first_c: 0, first_row: 0, first_place: 0,
                        bits_i: 64, bits_c: 64, row_bits: 0, place_bits: 128, i_is_low: false,
                    }],
                },
            }]],
        };
        assert!(!req_layout_valid(&codes, &rs, &bad_layout));

        // MED-4: PlaceF::empty does not wrap u64::MAX + k
        let mut pe = PlaceF::empty();
        pe.k = 1;
        assert!(!pe.matches(&pe));
        let mut tl = HTailF2::empty();
        tl.pl_for.push(PlaceF::empty());
        assert!(tl.border_means(0, 0, 0));
        assert!(!tl.border_means(0, 1, 1), "MED-4: double border_means must fail");

        // MED-6 & LOW-3
        assert_eq!(lin_rows_of(10, 0, true), 0);
        let bad_name = ArrayName { buf: [b'X'; 8], len: 255 };
        assert_eq!(bad_name.as_bytes().len(), 8);
        assert!(lkp_live_blocks(u32::MAX).len() <= 32);
    }
}
