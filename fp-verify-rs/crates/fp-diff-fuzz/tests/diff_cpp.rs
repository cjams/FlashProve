//! Bit-for-bit differential tests comparing `fp-core` against C++ `FlashProve/blocks/` vectors.

use fp_core::chain::{
    parameters_digest, record_seeds, Chain, ChainKind, FirstQuery, PublicWriter, VerifierSession,
    VerifierTranscript,
};
use fp_core::code::{
    encode_e, encode_f, generator_row_message, generator_row_tail, gl64_point, gl64_subgroup_log,
    gl64_table, rs_fold_pair, short_position, symbol_at_e, symbol_at_f, Code,
};
use fp_core::field::{
    add_e, add_f, batch_inv_e, batch_inv_f, eq_eval, eq_index, eq_table, eval_mle_e, eval_mle_f,
    fold_pair_e, fold_pair_f, inv_e, inv_f, mul_e, mul_f, neg_f, poly_eval, pow_e, pow_f,
    product_dot_e, product_dot_f, product_index, product_mle, product_table, sub_e, sub_f,
    GoldilocksE, GoldilocksF, P_W,
};
use fp_core::hash::{
    blake2b_f, blake2b_first64, earlier_bare, earlier_leaf, earlier_list_digest, earlier_node,
    earlier_tree_hash, leaf_hash_f, run_value, test_coins, vertex_hash, vertex_with_start,
    work_test, Digest, Domain, Hasher, Tag, EARLIER_TABLE_END, EARLIER_TABLE_NODE,
    EARLIER_TABLE_STEP,
};
use fp_core::reader::SliceReader;
use fp_core::tree::{
    check_opening, check_opening_recorded, lin_binding_root, opening_given, read_opening,
    LinBindingShape, OracleTreeShape, PositionList, TreeValues,
};
use fp_diff_fuzz::cpp_vectors as V;
use fp_diff_fuzz::vectors::{bytes_to_hex, hex_to_bytes};

#[test]
fn diff_field_f_i64_and_batch_inv() {
    let mut xs = Vec::new();
    for &(a, b, exp_add, exp_sub, exp_neg, exp_mul, exp_pow, exp_inv) in V::FIELD_F_CASES {
        assert_eq!(add_f(a, b), exp_add);
        assert_eq!(sub_f(a, b), exp_sub);
        assert_eq!(neg_f(a), exp_neg);
        assert_eq!(mul_f(a, b), exp_mul);
        assert_eq!(pow_f(a, b & 0xFF), exp_pow);
        assert_eq!(inv_f(a), exp_inv);
        let fa = GoldilocksF(a);
        let bytes = fa.to_bytes();
        assert_eq!(GoldilocksF::from_bytes(&bytes), Some(fa));
        xs.push(fa);
    }
    for &(v, exp) in V::FIELD_I64_CASES {
        assert_eq!(GoldilocksF::from_i64(v).0, exp);
    }
    let binv = batch_inv_f(&xs);
    assert_eq!(binv.len(), xs.len());
    for (i, &x) in xs.iter().enumerate() {
        assert_eq!(binv[i].0, inv_f(x.0));
        if !x.is_zero() {
            assert_eq!(x.mul(binv[i]), GoldilocksF::one());
        } else {
            assert!(binv[i].is_zero());
        }
    }
}

#[test]
fn diff_field_e_fold_and_batch_inv() {
    let mut xs = Vec::new();
    for &(a, b, exp_add, exp_sub, exp_mul, exp_inv, exp_pow19, exp_fold) in V::FIELD_E_CASES {
        let ea = GoldilocksE(a);
        let eb = GoldilocksE(b);
        let eg = add_e(ea, eb);
        assert_eq!(add_e(ea, eb).0, exp_add);
        assert_eq!(sub_e(ea, eb).0, exp_sub);
        assert_eq!(mul_e(ea, eb).0, exp_mul);
        assert_eq!(inv_e(ea).0, exp_inv);
        assert_eq!(pow_e(ea, 19).0, exp_pow19);
        assert_eq!(fold_pair_e(ea, eb, eg).0, exp_fold);
        let bytes = ea.to_bytes();
        assert_eq!(GoldilocksE::from_bytes(&bytes), Some(ea));
        xs.push(ea);
    }
    let binv = batch_inv_e(&xs);
    assert_eq!(binv.len(), xs.len());
    for (i, &x) in xs.iter().enumerate() {
        assert_eq!(binv[i], inv_e(x));
        if !x.is_zero() {
            assert_eq!(mul_e(x, binv[i]), GoldilocksE::one());
        }
    }
}

#[test]
fn diff_mle_and_product_forms() {
    let z4: Vec<GoldilocksE> = V::MLE_Z4.iter().map(|&c| GoldilocksE(c)).collect();
    let z4b: Vec<GoldilocksE> = V::MLE_Z4B.iter().map(|&c| GoldilocksE(c)).collect();
    let eqt = eq_table(&z4).expect("eq_table");
    assert_eq!(eqt.len(), 16);
    for i in 0..16 {
        assert_eq!(eqt[i].0, V::MLE_EQ_TABLE[i]);
        assert_eq!(eq_index(i as u64, &z4).0, V::MLE_EQ_TABLE[i]);
    }
    assert_eq!(eq_eval(&z4, &z4b).unwrap().0, V::MLE_EQ_EVAL);
    assert_eq!(poly_eval(&z4, z4b[0]).0, V::MLE_POLY_EVAL);

    let vf: Vec<GoldilocksF> = V::MLE_VF.iter().map(|&v| GoldilocksF(v)).collect();
    let ve: Vec<GoldilocksE> = V::MLE_VE.iter().map(|&c| GoldilocksE(c)).collect();
    assert_eq!(eval_mle_f(&vf, &z4).unwrap().0, V::MLE_EVAL_F);
    assert_eq!(eval_mle_e(&ve, &z4).unwrap().0, V::MLE_EVAL_E);

    let pf4: Vec<GoldilocksF> = V::PROD_F4.iter().map(|&v| GoldilocksF(v)).collect();
    let pt = product_table(&pf4, 11).unwrap();
    for i in 0..11 {
        assert_eq!(pt[i].0, V::PROD_TABLE_11[i]);
        assert_eq!(product_index(&pf4, i as u64).0, V::PROD_TABLE_11[i]);
    }
    assert_eq!(product_mle(&pf4, &z4).unwrap().0, V::PROD_MLE);
    assert_eq!(product_dot_f(&vf, &pf4).unwrap().0, V::PROD_DOT_F);
    assert_eq!(product_dot_e(&ve, &pf4).unwrap().0, V::PROD_DOT_E);
}

#[test]
fn diff_hash_rfc7693_streaming_and_domains() {
    // RFC 7693 BLAKE2b-512("abc")
    let mut h = blake2b_first64();
    let mut m = [0u64; 16];
    m[0] = 0x0063_6261;
    blake2b_f(&mut h, &m, 3, 0, true);
    let mut bytes = [0u8; 64];
    for i in 0..8 {
        bytes[8 * i..8 * (i + 1)].copy_from_slice(&h[i].to_le_bytes());
    }
    assert_eq!(
        bytes_to_hex(&bytes),
        "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1\
         7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
    );

    // Streaming Hasher over odd chunk sizes at block boundaries
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    for &(len, exp_w) in V::HASHER_STMT_CASES {
        let mut buf = Vec::with_capacity(len);
        for i in 0..len {
            buf.push(((i * 37 + 13) & 0xFF) as u8);
        }
        let mut hasher = Hasher::new(tag, (77 + len) as u64).unwrap();
        let mut pos = 0usize;
        while pos < len {
            let step = ((pos % 19) + 1).min(len - pos);
            assert!(hasher.push_bytes(&buf[pos..pos + step]));
            pos += step;
        }
        assert_eq!(hasher.bytes(), len as u64);
        assert_eq!(hasher.finish().unwrap().w, exp_w);
    }

    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };
    let left = Digest { w: V::HASH_LEFT };
    let right = Digest { w: V::HASH_RIGHT };
    assert_eq!(vertex_with_start(left, right, cfg).unwrap().w, V::HASH_VERTEX_TREE);
    let btag = Tag::vertex(Domain::BindingNode, 0, cfg).unwrap();
    assert_eq!(vertex_hash(btag, left, right).unwrap().w, V::HASH_VERTEX_BINDING);
    assert_eq!(run_value(99, cfg, run).unwrap().w, V::HASH_RUN_VALUE);
    assert_eq!(test_coins(cfg, 12345).unwrap().w, V::HASH_TEST_COINS);
}

#[test]
fn diff_leaf_hash_zk_and_non_zk() {
    let f_vals: [u64; 16] = [
        0, 1, 2, 7, 0xFFFFFFFF, 0x100000000,
        fp_core::field::P_W - 2, fp_core::field::P_W - 1,
        0x123456789abcdef0, 0xfedcba9876543210,
        0x8000000000000000, 0x7fffffffffffffff,
        0xdeadbeefcafebabe, 0x0123456701234567,
        0xFFFFFFFF00000000, 0x00000000FFFFFFFF,
    ];
    let syms16: Vec<GoldilocksF> = f_vals.iter().map(|&v| GoldilocksF(v)).collect();
    let mut salt64 = [0u8; 64];
    for i in 0..64 {
        salt64[i] = (0xA0 + i) as u8;
    }
    let run = Digest { w: V::HASH_RUN };
    for &(count, salt_b, allow_zero, tree, idx, exp_w) in V::LEAF_HASH_CASES {
        let tag = Tag::leaf(Domain::LeafMain, tree, run, count as u64, salt_b, allow_zero).unwrap();
        let d = leaf_hash_f(tag, idx, &syms16[..count], &salt64[..salt_b as usize]).unwrap();
        assert_eq!(d.w, exp_w, "leaf mismatch count={} salt={}", count, salt_b);
    }
}

#[test]
fn diff_earlier_hash_older() {
    // Known bare call from verifier/HASHES.md & blocks/hash/tests/older_test.cpp
    let mut s = fp_core::hash::blake2b_first32();
    let mut m = [0u32; 32];
    for i in 0..32u32 {
        m[i as usize] = i;
    }
    assert!(earlier_bare(&mut s, &m, 1, 2, 3));
    let mut hex = String::new();
    for w in s {
        hex.push_str(&format!("{:08x}", w));
    }
    assert_eq!(
        hex,
        "f5727365c6b1178ebb489e21a739d5edde6eb7157ce3c623ac9f86185c77d0d7\
         24e40b1b5c884aceaea66bf5a7d65570f06c1b009e7a6b62ada026b4cbb7ec9d"
    );

    for &(num, len, exp_w) in V::OLDER_LIST_CASES {
        let w: Vec<u32> = (0..len).map(|k| ((k + 1) as u32).wrapping_mul(0x89ABCDEF)).collect();
        assert_eq!(earlier_list_digest(num, &w).unwrap().w, exp_w);
    }
    for &(len, exp_w) in V::OLDER_TH_CASES {
        let w: Vec<u32> = (0..len).map(|k| ((k + 1) as u32).wrapping_mul(0x89ABCDEF)).collect();
        assert_eq!(earlier_tree_hash(&w).unwrap().w, exp_w);
    }
    let f_vals: [u64; 16] = [
        0, 1, 2, 7, 0xFFFFFFFF, 0x100000000,
        fp_core::field::P_W - 2, fp_core::field::P_W - 1,
        0x123456789abcdef0, 0xfedcba9876543210,
        0x8000000000000000, 0x7fffffffffffffff,
        0xdeadbeefcafebabe, 0x0123456701234567,
        0xFFFFFFFF00000000, 0x00000000FFFFFFFF,
    ];
    let old_syms: Vec<u64> = (0..20).map(|i| f_vals[i % 16]).collect();
    assert_eq!(
        earlier_leaf(&old_syms, &[11, 22, 33, 44, 55], 10, 16384, 77, EARLIER_TABLE_STEP, EARLIER_TABLE_END)
            .unwrap()
            .w,
        V::OLDER_TABLE_LEAF_ZK
    );
    assert_eq!(
        earlier_leaf(&old_syms, &[0, 0, 0, 0, 0], 10, 16384, 77, EARLIER_TABLE_STEP, EARLIER_TABLE_END)
            .unwrap()
            .w,
        V::OLDER_TABLE_LEAF_NONZK
    );
    assert_eq!(
        earlier_node(Digest { w: V::HASH_LEFT }, Digest { w: V::HASH_RIGHT }, 3, 19, EARLIER_TABLE_NODE)
            .unwrap()
            .w,
        V::OLDER_TABLE_NODE
    );
}

#[test]
fn diff_code_cosets_encode_and_rs_fold() {
    for &(log_n, pos, exp_pt) in V::CODE_POINT_CASES {
        assert_eq!(gl64_point(log_n, pos), exp_pt);
    }
    assert_eq!(short_position(10, 4, 0x12345).unwrap(), 5);

    let c_zk = Code { log_n: 5, ell: 12, r: 4 };
    let c_nonzk = Code { log_n: 5, ell: 12, r: 0 };
    assert!(c_zk.is_valid() && c_nonzk.is_valid());
    let tw = gl64_table(5, gl64_subgroup_log(5)).unwrap();

    let msg_f: Vec<GoldilocksF> = V::CODE_MSG_F.iter().map(|&v| GoldilocksF(v)).collect();
    let tail_f: Vec<GoldilocksF> = V::CODE_TAIL_F.iter().map(|&v| GoldilocksF(v)).collect();
    let cw_zk = encode_f(c_zk, &tw, &msg_f, &tail_f).unwrap();
    let cw_nonzk = encode_f(c_nonzk, &tw, &msg_f, &[]).unwrap();
    for i in 0..32 {
        assert_eq!(cw_zk[i].0, V::CODE_CW_ZK_F[i]);
        assert_eq!(cw_nonzk[i].0, V::CODE_CW_NONZK_F[i]);
        assert_eq!(symbol_at_f(c_zk, i as u64, &msg_f, &tail_f).unwrap().0, V::CODE_CW_ZK_F[i]);
        assert_eq!(symbol_at_f(c_nonzk, i as u64, &msg_f, &[]).unwrap().0, V::CODE_CW_NONZK_F[i]);
    }

    let msg_e: Vec<GoldilocksE> = V::CODE_MSG_E.iter().map(|&c| GoldilocksE(c)).collect();
    let tail_e: Vec<GoldilocksE> = V::CODE_TAIL_E.iter().map(|&c| GoldilocksE(c)).collect();
    let cw_zk_e = encode_e(c_zk, &tw, &msg_e, &tail_e).unwrap();
    for i in 0..32 {
        assert_eq!(cw_zk_e[i].0, V::CODE_CW_ZK_E[i]);
        assert_eq!(symbol_at_e(c_zk, i as u64, &msg_e, &tail_e).unwrap().0, V::CODE_CW_ZK_E[i]);
    }

    // Verify RS fold property: folding paired evaluations (2m, 2m+1) of P(z) at alpha
    // matches P_even(z^2) + alpha * P_odd(z^2) computed directly from coefficients!
    let alpha = GoldilocksE([17, 29, 43]);
    let mut coeffs = Vec::new();
    coeffs.extend_from_slice(&tail_e);
    coeffs.extend_from_slice(&msg_e);
    for m in 0..16u64 {
        let z = GoldilocksF(gl64_point(5, 2 * m));
        let folded = rs_fold_pair(cw_zk_e[(2 * m) as usize], cw_zk_e[(2 * m + 1) as usize], z, alpha).unwrap();
        let z2 = GoldilocksE::from_f(z.mul(z));
        let mut folded_coeffs = Vec::new();
        for k in 0..8 {
            folded_coeffs.push(add_e(coeffs[2 * k], mul_e(alpha, coeffs[2 * k + 1])));
        }
        assert_eq!(folded, poly_eval(&folded_coeffs, z2));
    }
}

#[test]
fn diff_tree_openings_and_lin_binding_zk_and_non_zk() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };

    // ZK OracleTree (salt=40) with 2 overlapping openings checked against shared TreeValues
    let shape_zk = OracleTreeShape {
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
    assert!(shape_zk.valid());
    let root_zk = Digest { w: V::TREE_ZK_ROOT };

    let list1 = PositionList::from_draws(V::TREE_ZK_LIST1_DRAWS.to_vec(), 5).unwrap();
    assert_eq!(list1.x, vec![0, 4, 5, 12, 19, 31]);
    assert_eq!(opening_given(&shape_zk, &list1).unwrap(), V::TREE_ZK_OPENING1_GIVEN);
    let raw1 = hex_to_bytes(V::TREE_ZK_OPENING1_HEX);
    let mut r1 = SliceReader::new(&raw1);
    let o1 = read_opening(&mut r1, &shape_zk, &list1).expect("read o1");
    assert!(r1.at_end());
    assert!(check_opening(root_zk, &shape_zk, &list1, &o1));

    let list2 = PositionList::from_draws(V::TREE_ZK_LIST2_DRAWS.to_vec(), 5).unwrap();
    assert_eq!(opening_given(&shape_zk, &list2).unwrap(), V::TREE_ZK_OPENING2_GIVEN);
    let raw2 = hex_to_bytes(V::TREE_ZK_OPENING2_HEX);
    let mut r2 = SliceReader::new(&raw2);
    let o2 = read_opening(&mut r2, &shape_zk, &list2).expect("read o2");
    assert!(r2.at_end());

    let mut seen = TreeValues::new();
    let res1 = check_opening_recorded(root_zk, &shape_zk, &list1, &o1, &mut seen);
    assert!(res1.passed && !res1.clashed);
    let res2 = check_opening_recorded(root_zk, &shape_zk, &list2, &o2, &mut seen);
    assert!(res2.passed && !res2.clashed);

    // Non-ZK Stored OracleTree (salt=0, allow_zero_salt=true)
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
    assert!(shape_nzk.valid());
    let root_nzk = Digest { w: V::TREE_NONZK_ROOT };
    let list_nzk = PositionList::from_draws(V::TREE_NONZK_DRAWS.to_vec(), 4).unwrap();
    assert_eq!(opening_given(&shape_nzk, &list_nzk).unwrap(), V::TREE_NONZK_GIVEN);
    let raw_nzk = hex_to_bytes(V::TREE_NONZK_OPENING_HEX);
    let mut r_nzk = SliceReader::new(&raw_nzk);
    let o_nzk = read_opening(&mut r_nzk, &shape_nzk, &list_nzk).expect("read o_nzk");
    assert!(r_nzk.at_end());
    assert!(check_opening(root_nzk, &shape_nzk, &list_nzk, &o_nzk));

    // LinBinding ZK (salt=40) & non_zk (salt=0)
    let seal = Digest { w: V::LIN_BINDING_SEAL };
    let path_zk = hex_to_bytes(V::LIN_BINDING_ZK_PATH_HEX);
    let mut r_bzk = SliceReader::new(&path_zk);
    let lb_zk = lin_binding_root(
        &mut r_bzk,
        LinBindingShape { log_leaves: 4, salt_bytes: 40, non_zk: false },
        cfg,
        seal,
    )
    .expect("lin_binding_root zk");
    assert!(r_bzk.at_end());
    assert_eq!(lb_zk.places, 16);
    assert_eq!(lb_zk.digest.w, V::LIN_BINDING_ZK_ROOT);

    let path_nzk = hex_to_bytes(V::LIN_BINDING_NONZK_PATH_HEX);
    let mut r_bnzk = SliceReader::new(&path_nzk);
    let lb_nzk = lin_binding_root(
        &mut r_bnzk,
        LinBindingShape { log_leaves: 4, salt_bytes: 0, non_zk: true },
        cfg,
        seal,
    )
    .expect("lin_binding_root nonzk");
    assert!(r_bnzk.at_end());
    assert_eq!(lb_nzk.places, 16);
    assert_eq!(lb_nzk.digest.w, V::LIN_BINDING_NONZK_ROOT);
}

#[test]
fn diff_chain_fiat_shamir_pow_trits_seal_and_seeds() {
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
    assert_eq!(ch.rho.w, V::CHAIN_RHO_0);

    // Round 1: ALGEBRAIC
    let mut msg1 = ch.start_message().unwrap();
    assert!(msg1.push_u64(0x1122334455667788));
    assert!(msg1.push_u64(0x99aabbccddeeff00));
    ch.close(&mut msg1, ChainKind::Algebraic).unwrap();
    assert_eq!(ch.rho.w, V::CHAIN_RHO_1);
    let e1 = ch.draw_e().unwrap();
    let e2 = ch.draw_e().unwrap();
    let enz = ch.draw_e_nonzero().unwrap();
    assert_eq!(e1.0, V::CHAIN_R1_E1);
    assert_eq!(e2.0, V::CHAIN_R1_E2);
    assert_eq!(enz.0, V::CHAIN_R1_ENZ);

    // Round 2: POSITIONS with PoW work_bits = 10
    let mut msg2 = ch.start_message().unwrap();
    assert!(msg2.push_digest(left));
    let p2 = Chain::finish_prefix(&mut msg2, ChainKind::Positions, 10).unwrap();
    assert_eq!(ch.step(p2, V::CHAIN_R2_NONCE, 10), Some(true));
    assert_eq!(ch.rho.w, V::CHAIN_RHO_2);
    for i in 0..8 {
        assert_eq!(ch.draw_position(12).unwrap(), V::CHAIN_R2_POS[i]);
    }
    assert_eq!(ch.draw_e().unwrap().0, V::CHAIN_R2_BATCH);

    // Round 3: BITS (70 trits)
    ch.round_empty(ChainKind::Bits).unwrap();
    assert_eq!(ch.rho.w, V::CHAIN_RHO_3);
    assert_eq!(ch.draw_trits(70).unwrap(), V::CHAIN_R3_TRITS.to_vec());

    // Round 4: SEAL with PoW work_bits = 8
    let mut msg4 = ch.start_message().unwrap();
    assert!(msg4.push_e(e1));
    let p4 = Chain::finish_prefix(&mut msg4, ChainKind::Seal, 8).unwrap();
    assert_eq!(ch.step(p4, V::CHAIN_R4_NONCE, 8), Some(true));
    assert_eq!(ch.rho.w, V::CHAIN_RHO_4);
    assert_eq!(ch.draw_seal().unwrap().w, V::CHAIN_R4_SEAL);

    // Also replay the exact same 4 rounds via VerifierTranscript + VerifierSession!
    let mut proof = PublicWriter::new();
    proof.put_digest(run); // salt in proof
    proof.put_u64(0x1122334455667788);
    proof.put_u64(0x99aabbccddeeff00);
    proof.put_digest(left);
    proof.put_bytes(&V::CHAIN_R2_NONCE.to_le_bytes()[..4]);
    proof.put_e(e1);
    proof.put_bytes(&V::CHAIN_R4_NONCE.to_le_bytes()[..4]);

    let mut pr = SliceReader::new(&proof.buf);
    let mut fq_v = fq.clone();
    fq_v.salt = Digest::zero();
    let mut session = VerifierSession::new();
    session.note_chain_start();
    let mut vt = VerifierTranscript::start(fq_v, cfg, 4, &mut pr).unwrap();
    assert_eq!(vt.recv_u64(&mut pr), Some(0x1122334455667788));
    assert_eq!(vt.recv_u64(&mut pr), Some(0x99aabbccddeeff00));
    assert!(vt.close_round(&mut pr, ChainKind::Algebraic, 0));
    assert_eq!(vt.draw_e(&mut pr).0, V::CHAIN_R1_E1);
    assert_eq!(vt.draw_e(&mut pr).0, V::CHAIN_R1_E2);
    assert_eq!(vt.draw_e_nonzero(&mut pr).0, V::CHAIN_R1_ENZ);
    assert_eq!(vt.recv_digest(&mut pr), Some(left));
    assert!(vt.close_round(&mut pr, ChainKind::Positions, 10));
    let pos_list = vt.draw_positions(&mut pr, 8, 12).unwrap();
    assert_eq!(pos_list.draws, V::CHAIN_R2_POS.to_vec());
    assert_eq!(vt.draw_e(&mut pr).0, V::CHAIN_R2_BATCH);
    assert!(vt.close_round(&mut pr, ChainKind::Bits, 0));
    assert_eq!(vt.chain.draw_trits(70).unwrap(), V::CHAIN_R3_TRITS.to_vec());
    assert_eq!(vt.recv_e(&mut pr), Some(e1));
    let seal = vt.seal(&mut pr, 8).unwrap();
    assert_eq!(seal.w, V::CHAIN_R4_SEAL);
    assert!(vt.finish(&mut pr, true));
    session.note_chain_end(vt.is_ok_with(&pr));
    assert!(session.accepted());

    // record_seeds
    let comm = cfg.to_bytes();
    let seeds = record_seeds(&comm, 4, 3).unwrap();
    assert_eq!(seeds.len(), 3);
    for (idx, seed) in seeds.iter().enumerate() {
        let (exp_z, exp_beta) = V::RECORD_SEEDS[idx];
        assert_eq!(seed.z.len(), 4);
        for j in 0..4 {
            assert_eq!(seed.z[j].0, exp_z[j]);
        }
        assert_eq!(seed.beta.0, exp_beta);
    }

    // PublicWriter + parameters_digest
    let mut pw = PublicWriter::new();
    let mut val = PublicWriter::new();
    val.put_digest(cfg);
    pw.put_named_item(b"configuration", &val.buf);
    assert_eq!(parameters_digest(&pw.buf).unwrap().w, V::PARAMS_DIGEST_CFG);
}

#[test]
fn diff_chain_2block_nonce_spillover_and_unsalted() {
    let cfg = Digest { w: V::HASH_CFG };
    let fq = FirstQuery {
        label: 0x5555,
        parameters: cfg,
        statement: vec![0x42, 0x43],
        record: Vec::new(),
        salted: false,
        salt_in_proof: false,
        salt: Digest::zero(),
    };
    let mut ch = Chain::from_first_query(&fq).unwrap();
    assert_eq!(ch.rho.w, V::SPILL_UNSALTED_RHO_0);

    let p104: Vec<u8> = (0..104usize).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
    // Round 1: 104B payload, work=0 -> fill == 128, steps == 0, at == 32 (2-block spillover!)
    let mut m1 = ch.start_message().unwrap();
    assert!(m1.push_bytes(&p104));
    let pref1 = Chain::finish_prefix(&mut m1, ChainKind::Algebraic, 0).unwrap();
    assert_eq!(pref1.fill, 128);
    assert_eq!(pref1.steps, 0);
    assert_eq!(ch.step(pref1, 0, 0), Some(true));
    assert_eq!(ch.rho.w, V::SPILL_R1_RHO);
    for i in 0..4 {
        assert_eq!(ch.draw_e().unwrap().0, V::SPILL_R1_ES[i]);
    }

    // Round 2: 104B payload, work=8 (PoW + 2-block spillover + calls j=0, 1, 2!)
    let mut m2 = ch.start_message().unwrap();
    assert!(m2.push_bytes(&p104));
    let pref2 = Chain::finish_prefix(&mut m2, ChainKind::Algebraic, 8).unwrap();
    assert_eq!(pref2.fill, 128);
    assert_eq!(pref2.steps, 0);
    assert_eq!(ch.step(pref2, V::SPILL_R2_NONCE, 8), Some(true));
    assert_eq!(ch.rho.w, V::SPILL_R2_RHO);
    for i in 0..3 {
        assert_eq!(ch.draw_e().unwrap().0, V::SPILL_R2_ES[i]);
    }

    // Round 3: 232B payload (steps == 1, fill == 128, at == 32)
    let p232: Vec<u8> = (0..232usize).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
    let mut m3 = ch.start_message().unwrap();
    assert!(m3.push_bytes(&p232));
    let pref3 = Chain::finish_prefix(&mut m3, ChainKind::Algebraic, 0).unwrap();
    assert_eq!(pref3.fill, 128);
    assert_eq!(pref3.steps, 1);
    assert_eq!(ch.step(pref3, 0, 0), Some(true));
    assert_eq!(ch.rho.w, V::SPILL_R3_RHO);
    assert_eq!(ch.draw_e().unwrap().0, V::SPILL_R3_E0);
}

#[test]
fn diff_fold_pair_f_generator_row_and_position_list_ops() {
    for &(a, b, g, exp) in V::FOLD_PAIR_F_CASES {
        assert_eq!(fold_pair_f(GoldilocksF(a), GoldilocksF(b), GoldilocksE(g)).0, exp);
    }

    let c_zk = Code { log_n: 5, ell: 12, r: 4 };
    let gm = generator_row_message(c_zk, 17).unwrap();
    let gt = generator_row_tail(c_zk, 17).unwrap();
    assert_eq!(gm.len(), 12);
    assert_eq!(gt.len(), 4);
    for i in 0..12 {
        assert_eq!(gm[i].0, V::GEN_ROW_ZK_17_MSG[i]);
    }
    for i in 0..4 {
        assert_eq!(gt[i].0, V::GEN_ROW_ZK_17_TAIL[i]);
    }

    let pl = PositionList::from_draws(V::TREE_ZK_LIST1_DRAWS.to_vec(), 5).unwrap();
    assert_eq!(pl.short_positions(3).unwrap(), V::PL_SHORT_POS_3.to_vec());
    let sl = pl.short_list(3).unwrap();
    assert_eq!(sl.draws, V::PL_SHORT_LIST_DRAWS_3.to_vec());
    assert_eq!(sl.x, V::PL_SHORT_POS_3.to_vec());
    let pt_l = pl.part(2, 4).unwrap();
    assert_eq!(pt_l.x, V::PL_PART_2_4_X.to_vec());
}

#[test]
fn diff_degenerate_log0_tree_and_lin_binding() {
    let cfg = Digest { w: V::HASH_CFG };
    let run = Digest { w: V::HASH_RUN };
    let s0 = OracleTreeShape {
        log_n: 0,
        log_n_zk: 0,
        main_symbols: vec![3],
        mask_symbols: vec![0],
        tree_number: 1,
        salt_bytes: 40,
        stored: false,
        allow_zero_salt: false,
        run,
        parameters: cfg,
    };
    assert!(s0.valid());
    let list0 = PositionList::from_draws(vec![0], 0).unwrap();
    assert_eq!(opening_given(&s0, &list0), Some(0));
    let raw0 = hex_to_bytes(V::TREE_LOG0_OPENING_HEX);
    let mut r0 = SliceReader::new(&raw0);
    let o0 = read_opening(&mut r0, &s0, &list0).unwrap();
    assert!(r0.at_end());
    let root0 = Digest { w: V::TREE_LOG0_ROOT };
    assert!(check_opening(root0, &s0, &list0, &o0));
    let mut seen = TreeValues::new();
    let res = check_opening_recorded(root0, &s0, &list0, &o0, &mut seen);
    assert!(res.passed && !res.clashed);
    assert_eq!(seen.vertices(), 0); // d == 0 root is compared, not entered in seen

    // LinBinding with log_leaves = 0
    let seal0 = Digest { w: V::LIN_BINDING_LOG0_SEAL };
    let path0 = hex_to_bytes(V::LIN_BINDING_LOG0_PATH_HEX);
    let mut rb0 = SliceReader::new(&path0);
    let lb0 = lin_binding_root(
        &mut rb0,
        LinBindingShape { log_leaves: 0, salt_bytes: 40, non_zk: false },
        cfg,
        seal0,
    )
    .unwrap();
    assert!(rb0.at_end());
    assert_eq!(lb0.places, 1);
    assert_eq!(lb0.digest.w, V::LIN_BINDING_LOG0_ROOT);
}

#[test]
fn diff_work_test_and_batch_inv_edge_cases() {
    // work_test extremes: bits in {0, 1, 63, 64, 65}
    assert_eq!(work_test(u64::MAX, 0), Some(true));
    assert_eq!(work_test(0, 0), Some(true));
    assert_eq!(work_test(0, 1), Some(true));
    assert_eq!(work_test(2, 1), Some(true));
    assert_eq!(work_test(1, 1), Some(false));
    assert_eq!(work_test(u64::MAX, 1), Some(false));
    assert_eq!(work_test(0, 63), Some(true));
    assert_eq!(work_test(1u64 << 63, 63), Some(true));
    assert_eq!(work_test(1u64 << 62, 63), Some(false));
    assert_eq!(work_test(0, 64), Some(true));
    assert_eq!(work_test(1u64 << 63, 64), Some(false));
    assert_eq!(work_test(1, 64), Some(false));
    assert_eq!(work_test(0, 65), None);

    // batch_inv_f and batch_inv_e on empty, all-zero, and mixed with non-canonical zero P_W
    assert_eq!(batch_inv_f(&[]), vec![]);
    assert_eq!(batch_inv_e(&[]), vec![]);
    assert_eq!(batch_inv_f(&[GoldilocksF::zero(), GoldilocksF(P_W)]), vec![GoldilocksF::zero(), GoldilocksF::zero()]);
    assert_eq!(
        batch_inv_e(&[GoldilocksE::zero(), GoldilocksE([P_W, 0, 0])]),
        vec![GoldilocksE::zero(), GoldilocksE::zero()]
    );
    let e_a = GoldilocksE([5, 7, 11]);
    let e_b = GoldilocksE([13, 17, 19]);
    let mixed = vec![GoldilocksE::zero(), e_a, GoldilocksE([P_W, P_W, 0]), e_b];
    let invs = batch_inv_e(&mixed);
    assert!(invs[0].is_zero());
    assert_eq!(mul_e(e_a, invs[1]), GoldilocksE::one());
    assert!(invs[2].is_zero());
    assert_eq!(mul_e(e_b, invs[3]), GoldilocksE::one());
}
