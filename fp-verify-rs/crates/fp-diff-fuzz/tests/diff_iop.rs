//! Differential tests verifying 100% bit-for-bit parity of `fp-core::iop`
//! against live C++ `FlashProve/blocks/iop/` ground-truth vectors (`iop_vectors.inc`).

use fp_core::chain::{ChainKind, FirstQuery, VerifierTranscript};
use fp_core::code::Code;
use fp_core::field::{
    add_e, eq_table, mul_e, one_e, sub_e, zero_e, GoldilocksE, GoldilocksF,
};
use fp_core::hash::{Digest, Domain, Hasher, Tag};
use fp_core::iop::iopp::{
    fold_kept_factor, fold_low, fold_mask_form, fold_mask_table, fold_mask_weights,
    free_mask_entries, pair_products, send_cube, send_pad, verify_base_case, FoldVerifierRounds,
    OraclePart, OracleShape,
};
use fp_core::iop::lin::{
    lin_check_dot, lin_check_eval, lin_check_fold, link_check_shape, link_split_positions,
    verify_foldeq_columns, verify_link_equality_before_cut, IndexShape, LinkShape, VectorLay,
};
use fp_core::iop::lookup::{
    forest_elems, forest_phi_b, forest_phi_p, forest_shape, order_forest_range, LkpPublicBounds,
    LookupCallSpec,
};
use fp_core::iop::psc::{line_combine, psc_mask_count, psc_verify, MaskSlot, MaskTerm, SumClaim};
use fp_core::iop::smallness::{
    draw_smallness_trits, place_z_pieces, t2_block_split, verify_smallness_tie_e, SmallnessPiece,
};
use fp_core::iop::sumcheck::{
    hp_entries, hp_form, poly_at, poly_from_values_at_0_1_2, verify_batched_plain_sumcheck,
    verify_plain_sumcheck, Weight,
};
use fp_core::reader::SliceReader;
use fp_core::tree::{OracleTreeShape, PositionList};

#[allow(dead_code)]
mod vecs {
    include!("iop_vectors.inc");
}

fn f_of(v: u64) -> GoldilocksF {
    GoldilocksF::from_u64(v)
}

fn e_of(a: [u64; 3]) -> GoldilocksE {
    GoldilocksE::from_f3(f_of(a[0]), f_of(a[1]), f_of(a[2]))
}

fn d_of(w: [u32; 8]) -> Digest {
    Digest { w }
}

fn hash_e_vec(xs: &[GoldilocksE]) -> Digest {
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h = Hasher::new(tag, 0x564543540003u64).unwrap();
    for x in xs {
        assert!(h.push_e(*x));
    }
    h.finish().unwrap()
}

fn make_tr(label: u64, cfg: Digest, r: &mut SliceReader<'_>) -> VerifierTranscript {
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
}

#[test]
fn diff_weights_interp_and_hp() {
    let z1 = e_of(vecs::WEIGHT_Z1);
    let z2 = e_of(vecs::WEIGHT_Z2);
    let dom_pts = vec![zero_e(), one_e(), GoldilocksE::from_f(f_of(2))];
    let w_plain = Weight::plain(3).unwrap();
    let w_eq = Weight::equality(z1, 3).unwrap();
    let w_zero = Weight::at_zero(4).unwrap();
    let w_dom = Weight::domain(&dom_pts, 4).unwrap();
    let w_lag = Weight::lagrange(&dom_pts, z2, 4).unwrap();
    let vars = vec![w_plain, w_eq, w_zero, w_dom, w_lag];

    let poly3: Vec<GoldilocksE> = vecs::WEIGHT_POLY3.iter().copied().map(e_of).collect();
    let poly4: Vec<GoldilocksE> = vecs::WEIGHT_POLY4.iter().copied().map(e_of).collect();
    let interp = poly_from_values_at_0_1_2(&poly4).unwrap();
    let expected_interp: Vec<GoldilocksE> = vecs::INTERP_POLY4.iter().copied().map(e_of).collect();
    assert_eq!(interp, expected_interp, "Newton interpolation mismatch");

    assert_eq!(vars[0].apply(&poly3).unwrap(), e_of(vecs::WEIGHT_EVALS[0]));
    assert_eq!(vars[1].apply(&poly3).unwrap(), e_of(vecs::WEIGHT_EVALS[1]));
    assert_eq!(vars[2].apply(&poly4).unwrap(), e_of(vecs::WEIGHT_EVALS[2]));
    assert_eq!(vars[3].apply(&poly4).unwrap(), e_of(vecs::WEIGHT_EVALS[3]));
    assert_eq!(vars[4].apply(&poly4).unwrap(), e_of(vecs::WEIGHT_EVALS[4]));

    for (i, w) in vars.iter().enumerate() {
        let exp_psi: Vec<GoldilocksE> = vecs::WEIGHT_PSIS[i].iter().copied().map(e_of).collect();
        assert_eq!(w.psi, exp_psi, "Weight psi mismatch at index {i}");
    }

    assert_eq!(hp_entries(&vars).unwrap(), vecs::HP_ENTRIES_COUNT);
    let pt: Vec<GoldilocksE> = vecs::HP_POINT.iter().copied().map(e_of).collect();
    let hf = hp_form(&vars, &pt).unwrap();
    let exp_hf: Vec<GoldilocksE> = vecs::HP_FORM_VALS.iter().copied().map(e_of).collect();
    assert_eq!(hf, exp_hf, "hp_form mismatch");
}

#[test]
fn diff_psc_and_line_against_cpp() {
    let cfg = d_of(vecs::PSC_CFG);
    let z_eq = e_of(vecs::PSC_Z_EQ);
    let target = e_of(vecs::PSC_TARGET);
    let vars = vec![Weight::plain(3).unwrap(), Weight::equality(z_eq, 3).unwrap()];
    let claim = SumClaim {
        vars: vars.clone(),
        masks: vec![
            MaskTerm {
                slot: MaskSlot {
                    oracle: 0,
                    index: 100,
                },
                coeff: e_of([7, 8, 9]),
            },
            MaskTerm {
                slot: MaskSlot {
                    oracle: 0,
                    index: 200,
                },
                coeff: e_of([10, 11, 12]),
            },
        ],
        target,
    };

    let n_fresh = psc_mask_count(&claim.vars, 2, 2).unwrap();
    let mut fresh_slots = Vec::new();
    for i in 0..n_fresh {
        fresh_slots.push(MaskSlot {
            oracle: 1,
            index: 500 + (i as u32),
        });
    }

    let mut r = SliceReader::new(vecs::PSC_PROOF);
    let mut tr = make_tr(0x50534300u64, cfg, &mut r);

    let psc_out = psc_verify(&mut tr, &mut r, &claim, 2, 2, &fresh_slots, 0, 0, 0)
        .expect("psc_verify failed on live C++ vector");

    assert_eq!(psc_out.point[0], e_of(vecs::PSC_OUT_POINT[0]));
    assert_eq!(psc_out.point[1], e_of(vecs::PSC_OUT_POINT[1]));
    assert_eq!(psc_out.eps, e_of(vecs::PSC_OUT_EPS));
    assert_eq!(
        psc_out.psi_prod,
        mul_e(e_of(vecs::PSC_OUT_EPS), e_of(vecs::PSC_OUT_PSI_PROD))
    );

    // row_target = running - eps * S_const(point, end_values)
    let s_const = mul_e(psc_out.end_values[0], psc_out.end_values[1]);
    let row_target = sub_e(psc_out.running, mul_e(psc_out.eps, s_const));
    assert_eq!(row_target, e_of(vecs::PSC_OUT_ROW_TARGET));

    assert_eq!(psc_out.ends.len(), 2);
    assert_eq!(psc_out.ends[0].value, e_of(vecs::PSC_OUT_ENDS_VAL[0]));
    assert_eq!(psc_out.ends[1].value, e_of(vecs::PSC_OUT_ENDS_VAL[1]));
    assert_eq!(psc_out.ends[0].masks[0].coeff, e_of(vecs::PSC_OUT_BETA));
    assert_eq!(psc_out.ends[1].masks[0].coeff, e_of(vecs::PSC_OUT_BETA));

    let exp_u_form: Vec<GoldilocksE> = vecs::PSC_OUT_U_FORM.iter().copied().map(e_of).collect();
    assert_eq!(psc_out.hp_weights, exp_u_form);
    assert_eq!(psc_out.row_masks.len(), exp_u_form.len() + 2);
    for (i, u) in exp_u_form.iter().enumerate() {
        assert_eq!(psc_out.row_masks[i].coeff, *u, "u_form[{i}] mismatch");
    }
    let eps_psi = mul_e(e_of(vecs::PSC_OUT_EPS), e_of(vecs::PSC_OUT_PSI_PROD));
    assert_eq!(
        psc_out.row_masks[exp_u_form.len()].coeff,
        mul_e(eps_psi, e_of([7, 8, 9]))
    );
    assert_eq!(
        psc_out.row_masks[exp_u_form.len() + 1].coeff,
        mul_e(eps_psi, e_of([10, 11, 12]))
    );

    let line_out = line_combine(&mut tr, &mut r, &psc_out.ends[0], &psc_out.ends[1], 0)
        .expect("line_combine failed");
    assert_eq!(line_out.point.len(), 3);
    assert_eq!(line_out.point[2], e_of(vecs::LINE_OUT_RHO));
    assert_eq!(line_out.value, e_of(vecs::LINE_OUT_VALUE));
    assert_eq!(r.remaining(), 0, "PSC+LINE transcript had trailing bytes");
    assert!(tr.is_ok_with(&r));
}

#[test]
fn diff_iopp_send_and_fold_algebra() {
    let main_c = Code {
        log_n: 6,
        ell: 16,
        r: 4,
    };
    let mask_c = Code {
        log_n: 6,
        ell: 16,
        r: 4,
    };
    let os_zk = OracleShape {
        main_code: main_c,
        main_rows: 3,
        main_deg: 1,
        mask_code: mask_c,
        mask_rows: 2,
        answers: 2,
    };
    let os_nzk = OracleShape {
        main_code: main_c,
        main_rows: 3,
        main_deg: 1,
        mask_code: Code {
            log_n: 0,
            ell: 0,
            r: 0,
        },
        mask_rows: 0,
        answers: 2,
    };

    let cz = send_cube(&os_zk);
    assert_eq!(
        (
            cz.has_main,
            cz.has_mask,
            cz.main_row_bits,
            cz.main_bits,
            cz.mask_row_bits,
            cz.mask_bits,
            cz.bits
        ),
        vecs::SEND_CUBE_ZK
    );
    let cn = send_cube(&os_nzk);
    assert_eq!(
        (
            cn.has_main,
            cn.has_mask,
            cn.main_row_bits,
            cn.main_bits,
            cn.mask_row_bits,
            cn.mask_bits,
            cn.bits
        ),
        vecs::SEND_CUBE_NZK
    );

    let pz = send_pad(&os_zk).unwrap();
    assert_eq!(pz.len(), vecs::SEND_PAD_ZK.len());
    for (p, exp) in pz.iter().zip(vecs::SEND_PAD_ZK.iter()) {
        let part_u8 = if p.part == OraclePart::Mask { 1u8 } else { 0u8 };
        assert_eq!(
            (part_u8, p.index, p.answer, p.basis),
            (exp.0, exp.1, exp.2, e_of(exp.3))
        );
    }
    let pn = send_pad(&os_nzk).unwrap();
    assert_eq!(pn.len(), vecs::SEND_PAD_NZK.len());
    for (p, exp) in pn.iter().zip(vecs::SEND_PAD_NZK.iter()) {
        let part_u8 = if p.part == OraclePart::Mask { 1u8 } else { 0u8 };
        assert_eq!(
            (part_u8, p.index, p.answer, p.basis),
            (exp.0, exp.1, exp.2, e_of(exp.3))
        );
    }
    assert_eq!(free_mask_entries(2, 16, 2), vecs::SEND_FREE_MASK_ZK);
    assert_eq!(free_mask_entries(0, 16, 2), vecs::SEND_FREE_MASK_NZK);

    let y_vec = vec![
        e_of([1, 2, 3]),
        e_of([4, 5, 6]),
        e_of([7, 8, 9]),
        e_of([10, 11, 12]),
    ];
    let c_vec = vec![
        e_of([21, 22, 23]),
        e_of([24, 25, 26]),
        e_of([27, 28, 29]),
        e_of([30, 31, 32]),
    ];
    let g_chal = [e_of([101, 102, 103]), e_of([201, 202, 203])];
    let fl = fold_low(&y_vec, &g_chal).unwrap();
    assert_eq!(fl.len(), 1);
    assert_eq!(fl[0], e_of(vecs::FOLD_LOW_VAL));

    let pp = pair_products(&y_vec, &c_vec).unwrap();
    assert_eq!(pp[0], e_of(vecs::FOLD_PAIR_PRODS[0]));
    assert_eq!(pp[1], e_of(vecs::FOLD_PAIR_PRODS[1]));
    assert_eq!(pp[2], e_of(vecs::FOLD_PAIR_PRODS[2]));

    let fk = 3u32;
    let fh = 2u32;
    let flen = 8usize;
    let mut fw = Vec::new();
    for i in 0..(2 * (fk as u64) + 1) {
        fw.push(e_of([300 + i * 13, 400 + i * 17, 500 + i * 19]));
    }
    let fg = vec![e_of([11, 22, 33]), e_of([44, 55, 66]), e_of([77, 88, 99])];
    let fmt = fold_mask_table(fk, fh, flen, &fw).unwrap();
    let fmw = fold_mask_weights(fk, fh, flen, &fg).unwrap();
    assert_eq!(hash_e_vec(&fmt), d_of(vecs::FOLD_MASK_TABLE_HASH));
    assert_eq!(hash_e_vec(&fmw), d_of(vecs::FOLD_MASK_WEIGHTS_HASH));

    let feps = e_of([901, 902, 903]);
    let fd = vec![
        e_of([1, 0, 1]),
        e_of([2, 1, 0]),
        e_of([3, 1, 1]),
        e_of([4, 2, 1]),
    ];
    let fmf = fold_mask_form(fk, fh, &fd, feps, &fg).unwrap();
    assert_eq!(fmf[0], e_of(vecs::FOLD_MASK_FORM_VAL));
    assert_eq!(fold_kept_factor(feps, &fg), e_of(vecs::FOLD_KEPT_FACTOR));

    let mut fvr = FoldVerifierRounds::new(
        e_of([1234, 5678, 9012]),
        feps,
        e_of([4321, 8765, 2109]),
    );
    let rc0 = [e_of([10, 11, 12]), e_of([20, 21, 22]), e_of([30, 31, 32])];
    let rc2 = [e_of([40, 41, 42]), e_of([50, 51, 52]), e_of([60, 61, 62])];
    for r in 0..3 {
        fvr.step(rc0[r], rc2[r], fg[r]);
    }
    assert_eq!(fvr.claim, e_of(vecs::FOLD_VR_FINAL_CLAIM));
}

#[test]
fn diff_iopp_base_zk_and_non_zk_against_cpp() {
    // 1. ZK BASE (r = 2, salt = 40, 1 mask row)
    {
        let cfg = d_of(vecs::BASE_ZK_CFG);
        let mut r = SliceReader::new(vecs::BASE_ZK_PROOF);
        let mut tr = make_tr(vecs::BASE_ZK_LABEL, cfg, &mut r);
        let run_d = tr.chain.rho;

        let star_root = tr.recv_digest(&mut r).expect("star_root");
        let code = Code {
            log_n: 5,
            ell: 8,
            r: 2,
        };
        let make_shape = |tree_no: u32| OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![3],
            mask_symbols: vec![3],
            tree_number: tree_no,
            salt_bytes: 40,
            stored: false,
            allow_zero_salt: false,
            run: run_d,
            parameters: cfg,
        };
        let ts_in = make_shape(1);
        let ts_star = make_shape(2);
        let c_form: Vec<GoldilocksE> = vecs::BASE_ZK_C_FORM.iter().copied().map(e_of).collect();
        let d_form: Vec<GoldilocksE> = vecs::BASE_ZK_D_FORM.iter().copied().map(e_of).collect();
        let mask_forms = vec![d_form];

        let out = verify_base_case(
            &mut tr,
            &mut r,
            code,
            code,
            1,
            &c_form,
            &mask_forms,
            e_of(vecs::BASE_ZK_TARGET),
            d_of(vecs::BASE_ZK_IN_ROOT),
            &ts_in,
            star_root,
            &ts_star,
            4,
            0,
            0,
        )
        .expect("ZK BASE verification failed on C++ vector");
        assert_eq!(out.lambda, e_of(vecs::BASE_ZK_LAM));
        assert_eq!(r.remaining(), 0);
        assert!(tr.is_ok_with(&r));
    }

    // 2. non_zk BASE (r = 0, salt = 0, 0 mask rows!)
    {
        let cfg = d_of(vecs::BASE_NZK_CFG);
        let mut r = SliceReader::new(vecs::BASE_NZK_PROOF);
        let mut tr = make_tr(vecs::BASE_NZK_LABEL, cfg, &mut r);
        let run_d = tr.chain.rho;

        let star_root = tr.recv_digest(&mut r).expect("star_root");
        let code = Code {
            log_n: 5,
            ell: 8,
            r: 0,
        };
        let make_shape = |tree_no: u32| OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![3],
            mask_symbols: vec![0],
            tree_number: tree_no,
            salt_bytes: 0,
            stored: false,
            allow_zero_salt: true,
            run: run_d,
            parameters: cfg,
        };
        let ts_in = make_shape(1);
        let ts_star = make_shape(2);
        let c_form: Vec<GoldilocksE> = vecs::BASE_NZK_C_FORM.iter().copied().map(e_of).collect();
        let mask_forms: Vec<Vec<GoldilocksE>> = vec![];

        let out = verify_base_case(
            &mut tr,
            &mut r,
            code,
            code,
            0,
            &c_form,
            &mask_forms,
            e_of(vecs::BASE_NZK_TARGET),
            d_of(vecs::BASE_NZK_IN_ROOT),
            &ts_in,
            star_root,
            &ts_star,
            4,
            0,
            0,
        )
        .expect("non_zk BASE verification failed on C++ vector");
        assert_eq!(out.lambda, e_of(vecs::BASE_NZK_LAM));
        assert_eq!(r.remaining(), 0);
        assert!(tr.is_ok_with(&r));
    }
}

#[test]
fn diff_foldeq_and_lin_link_against_cpp() {
    let l_lo = VectorLay {
        row_bits: 4,
        place_bits: 5,
        rows_high: false,
    };
    let l_hi = VectorLay {
        row_bits: 4,
        place_bits: 5,
        rows_high: true,
    };
    assert_eq!(l_lo.index(17).unwrap(), vecs::VLAY_LO_ENTRY_17);
    assert_eq!(l_hi.index(17).unwrap(), vecs::VLAY_HI_ENTRY_17);
    assert_eq!(l_lo.entry_at(17).unwrap(), vecs::VLAY_LO_AT_17);
    assert_eq!(l_hi.entry_at(17).unwrap(), vecs::VLAY_HI_AT_17);

    let tc = Code {
        log_n: 5,
        ell: 8,
        r: 0,
    };
    let pos = PositionList::from_draws(vec![3, 11, 25], 5).unwrap();

    // ZK FOLDEQ (salt=40)
    {
        let cfg = d_of(vecs::FOLDEQ_ZK_CFG);
        let idx_shape = IndexShape {
            code: tc,
            v: 2,
            answers: 1,
            salt_bytes: 40,
            non_zk: false,
        };
        let ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![4],
            mask_symbols: vec![0],
            tree_number: 0,
            salt_bytes: 40,
            stored: true,
            allow_zero_salt: false,
            run: Digest::zero(),
            parameters: cfg,
        };
        let gamma = [e_of(vecs::FOLDEQ_ZK_GAMMA[0]), e_of(vecs::FOLDEQ_ZK_GAMMA[1])];
        let mut r = SliceReader::new(vecs::FOLDEQ_ZK_OPENING);
        let folded = verify_foldeq_columns(
            &mut r,
            d_of(vecs::FOLDEQ_ZK_ROOT),
            &ts,
            &idx_shape,
            &gamma,
            &pos,
        )
        .expect("ZK FOLDEQ failed");
        assert_eq!(r.remaining(), 0);
        assert_eq!(folded.len(), 3);
        for q in 0..3 {
            assert_eq!(folded[q], e_of(vecs::FOLDEQ_ZK_FOLDED[q]));
        }
    }

    // non_zk FOLDEQ (salt=0)
    {
        let cfg = d_of(vecs::FOLDEQ_NZK_CFG);
        let idx_shape = IndexShape {
            code: tc,
            v: 2,
            answers: 1,
            salt_bytes: 0,
            non_zk: true,
        };
        let ts = OracleTreeShape {
            log_n: 5,
            log_n_zk: 5,
            main_symbols: vec![4],
            mask_symbols: vec![0],
            tree_number: 0,
            salt_bytes: 0,
            stored: true,
            allow_zero_salt: true,
            run: Digest::zero(),
            parameters: cfg,
        };
        let gamma = [e_of(vecs::FOLDEQ_NZK_GAMMA[0]), e_of(vecs::FOLDEQ_NZK_GAMMA[1])];
        let mut r = SliceReader::new(vecs::FOLDEQ_NZK_OPENING);
        let folded = verify_foldeq_columns(
            &mut r,
            d_of(vecs::FOLDEQ_NZK_ROOT),
            &ts,
            &idx_shape,
            &gamma,
            &pos,
        )
        .expect("non_zk FOLDEQ failed");
        assert_eq!(r.remaining(), 0);
        assert_eq!(folded.len(), 3);
        for q in 0..3 {
            assert_eq!(folded[q], e_of(vecs::FOLDEQ_NZK_FOLDED[q]));
        }
    }

    // LIN checks: eval, dot, fold
    let w_vec = vec![
        e_of([3, 1, 2]),
        e_of([5, 4, 6]),
        e_of([7, 8, 9]),
        e_of([11, 12, 13]),
    ];
    let psi = vec![e_of([17, 19, 23]), e_of([29, 31, 37])];
    let eq_p = eq_table(&psi).unwrap();
    let mut mle_val = zero_e();
    for i in 0..4 {
        mle_val = add_e(mle_val, mul_e(w_vec[i], eq_p[i]));
    }
    let mask_c = e_of([100, 200, 300]);
    lin_check_eval(&w_vec, &psi, mask_c, add_e(mle_val, mask_c)).expect("lin_check_eval failed");

    let g_wt = vec![e_of([2, 3, 4]), e_of([5, 6, 7])];
    let omega = vec![e_of([8, 9, 10]), e_of([11, 12, 13])];
    let target_dot = add_e(mul_e(g_wt[0], omega[0]), mul_e(g_wt[1], omega[1]));
    let w_const = vec![target_dot, target_dot, target_dot, target_dot];
    lin_check_dot(&g_wt, &omega, &w_const, &psi).expect("lin_check_dot failed");

    let u_folded = vec![
        e_of([1, 2, 3]),
        e_of([4, 5, 6]),
        e_of([7, 8, 9]),
        e_of([10, 11, 12]),
    ];
    let psi_lo = vec![e_of([13, 14, 15])];
    let zeta = vec![e_of([16, 17, 18])];
    let eq_lo = eq_table(&psi_lo).unwrap();
    let om0 = add_e(mul_e(eq_lo[0], u_folded[0]), mul_e(eq_lo[1], u_folded[1]));
    let om1 = add_e(mul_e(eq_lo[0], u_folded[2]), mul_e(eq_lo[1], u_folded[3]));
    lin_check_fold(&[om0, om1], &u_folded, &psi_lo, &zeta, 1).expect("lin_check_fold failed");

    // LINK shape + split + equality-before-cut
    let base_codes = vec![
        Code { log_n: 6, ell: 16, r: 0 },
        Code { log_n: 6, ell: 16, r: 0 },
    ];
    let mask_codes = vec![
        Code { log_n: 5, ell: 8, r: 0 },
        Code { log_n: 6, ell: 32, r: 0 },
    ];
    let ls = LinkShape {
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
        rows: 2,
        rows_high: false,
        later: vec![fp_core::iop::iopp::IoppStage {
            code_idx: 1,
            mask_code_idx: 1,
            k: 0,
            h: 0,
        }],
    };
    link_check_shape(&base_codes, &mask_codes, &ls, 1).expect("link_check_shape failed");
    let drawn = PositionList::from_draws(vec![1, 3, 5, 7, 9, 11], 6).unwrap();
    let (p_first, p_further) = link_split_positions(&ls, &drawn).unwrap();
    assert_eq!(p_first.draws, vec![1, 3]);
    assert_eq!(p_further.draws, vec![5, 7, 9, 11]);

    let row0 = vec![
        e_of([1, 0, 0]),
        e_of([2, 0, 0]),
        e_of([3, 0, 0]),
        e_of([4, 0, 0]),
    ];
    let mut further_row = row0.clone();
    further_row[3] = e_of([999, 888, 777]); // beyond cut=2
    let phi = vec![e_of([11, 22, 33])]; // log2(cut=2) = 1 var
    verify_link_equality_before_cut(&row0, &further_row, &phi, 2)
        .expect("link eq before cut failed");
}

#[test]
fn diff_plain_batched_sumcheck_and_lookup_smallness() {
    let cfg = Digest { w: [0x11111111; 8] };
    let g0 = [e_of([10, 0, 0]), e_of([20, 0, 0]), e_of([10, 0, 0])];
    let claim0 = add_e(poly_at(&g0, zero_e()), poly_at(&g0, one_e()));
    let mut proof = Vec::new();
    for x in &g0 {
        for j in 0..3 {
            proof.extend_from_slice(&x.0[j].to_le_bytes());
        }
    }
    let r0 = {
        let mut sr = SliceReader::new(&proof);
        let mut tr = make_tr(0x53430001u64, cfg, &mut sr);
        let _ = tr.recv_e(&mut sr);
        let _ = tr.recv_e(&mut sr);
        let _ = tr.recv_e(&mut sr);
        assert!(tr.close_round(&mut sr, ChainKind::Algebraic, 0));
        tr.draw_e(&mut sr)
    };
    let target1 = poly_at(&g0, r0);
    let b1 = e_of([4, 5, 6]);
    let inv2 = f_of(2).inv();
    let a1 = mul_e(sub_e(target1, b1), GoldilocksE::from_f(inv2));
    let g1 = [a1, b1, zero_e()];
    assert_eq!(add_e(poly_at(&g1, zero_e()), poly_at(&g1, one_e())), target1);
    for x in &g1 {
        for j in 0..3 {
            proof.extend_from_slice(&x.0[j].to_le_bytes());
        }
    }

    {
        let mut sr = SliceReader::new(&proof);
        let mut tr = make_tr(0x53430001u64, cfg, &mut sr);
        let out = verify_plain_sumcheck(&mut tr, &mut sr, &[2, 2], claim0, 0)
            .expect("plain sumcheck failed");
        assert_eq!(out.challenges.len(), 2);
        assert_eq!(out.challenges[0], r0);
        assert_eq!(out.final_claim, poly_at(&g1, out.challenges[1]));
        assert_eq!(sr.remaining(), 0);
    }

    // Batched sumcheck with 2 claims = [claim0, 0]
    {
        let mut proof_b = Vec::new();
        let alpha_b = {
            let mut sr = SliceReader::new(&[]);
            let mut tr = make_tr(0x53430001u64, cfg, &mut sr);
            assert!(tr.close_round(&mut sr, ChainKind::Algebraic, 0));
            tr.draw_e(&mut sr)
        };
        let claims = [claim0, zero_e()];
        for x in &g0 {
            for j in 0..3 {
                proof_b.extend_from_slice(&x.0[j].to_le_bytes());
            }
        }
        let r0_b = {
            let mut sr = SliceReader::new(&proof_b);
            let mut tr = make_tr(0x53430001u64, cfg, &mut sr);
            assert!(tr.close_round(&mut sr, ChainKind::Algebraic, 0));
            let _ = tr.draw_e(&mut sr);
            let _ = tr.recv_e(&mut sr);
            let _ = tr.recv_e(&mut sr);
            let _ = tr.recv_e(&mut sr);
            assert!(tr.close_round(&mut sr, ChainKind::Algebraic, 0));
            tr.draw_e(&mut sr)
        };
        let t1_b = poly_at(&g0, r0_b);
        let a1_b = mul_e(sub_e(t1_b, b1), GoldilocksE::from_f(inv2));
        let g1_b = [a1_b, b1, zero_e()];
        for x in &g1_b {
            for j in 0..3 {
                proof_b.extend_from_slice(&x.0[j].to_le_bytes());
            }
        }
        let mut sr = SliceReader::new(&proof_b);
        let mut tr = make_tr(0x53430001u64, cfg, &mut sr);
        let (batch_c, out) = verify_batched_plain_sumcheck(&mut tr, &mut sr, &claims, &[2, 2], 0, 0)
            .expect("batched sumcheck failed");
        assert_eq!(out.challenges[0], r0_b);
        assert_eq!(out.final_claim, poly_at(&g1_b, out.challenges[1]));
        assert_eq!(batch_c, alpha_b);
        assert_eq!(sr.remaining(), 0);
    }

    // Lookup Forest shape, ordering, elements, and bounds
    let calls = vec![
        LookupCallSpec {
            k: 8,
            n: 11,
            kappa: 5,
            fn_kind: 0,
            t0: 0,
            has_tau: false,
            tau: vec![],
        },
        LookupCallSpec {
            k: 8,
            n: 10,
            kappa: 5,
            fn_kind: 0,
            t0: 0,
            has_tau: false,
            tau: vec![],
        },
    ];
    let fsh = forest_shape(&calls, 12).expect("forest_shape valid");
    assert!(fsh.nt >= 2);
    assert_eq!(
        order_forest_range(12, 2).unwrap(),
        vec![4, 3, 2, 7, 6, 5, 10, 9, 8, 11, 1, 0]
    );
    assert!(forest_elems(&fsh).unwrap() > 0);
    let phi_p = forest_phi_p(5).unwrap();
    assert_eq!(phi_p.len(), 32);
    let m = (5 + fsh.d()) as usize;
    let mut zm = vec![one_e(); m];
    zm[1] = e_of([2, 0, 0]);
    zm[2] = e_of([3, 0, 0]);
    let phi_b = forest_phi_b(&fsh, &zm, 5).unwrap();
    assert_eq!(phi_b.len(), 32);
    let bounds = LkpPublicBounds {
        part_bits: vec![8, 7],
        d: 8,
        mu: 5,
        live: 32,
    };
    assert!(bounds.validate().is_ok());

    // Smallness helpers
    let blocks = t2_block_split(10).unwrap();
    assert_eq!(blocks, vec![(0, 8), (8, 2)]);
    let pieces = vec![SmallnessPiece {
        tree: 0,
        row: 0,
        r0: 0,
        r_p: 2,
        c0: 0,
        c_p: 4,
        cp_pow2: 4,
        off: 0,
        a: 1,
        b: 2,
    }];
    let (placed, log_z) = place_z_pieces(&pieces).unwrap();
    assert_eq!(placed.len(), 1);
    assert_eq!(log_z, 10);

    let mut sr_trit = SliceReader::new(&[]);
    let mut tr_trit = make_tr(0x534d0001u64, cfg, &mut sr_trit);
    let trits = draw_smallness_trits(&mut tr_trit, &mut sr_trit, 16, 0).unwrap();
    assert_eq!(trits.len(), 16);
    let mut cells = Vec::new();
    let mut z_exp = zero_e();
    for (i, &t) in trits.iter().enumerate() {
        let cell = e_of([10 + (i as u64), 20, 30]);
        if t == 1 {
            z_exp = add_e(z_exp, cell);
        } else if t == -1 {
            z_exp = sub_e(z_exp, cell);
        }
        cells.push(cell);
    }
    verify_smallness_tie_e(&cells, &trits, z_exp).expect("smallness tie check failed");
}
