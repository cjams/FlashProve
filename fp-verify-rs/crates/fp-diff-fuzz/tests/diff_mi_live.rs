//! Live StarkLens white-box MI differential tests verifying 100% bit-for-bit parity
//! against C++ `FlashProve/prover/mi/plan_rounds.h` on REAL live artifacts:
//! - `/home/cjams/llama3-8b-run/starklens_v1/` (6 `.tapbasis`, 5 `.steer`, 3 live `.tap` + `.req`)
//! - `/home/cjams/llama3-8b-run/starklens_scale256/` (256 `.tapbasis` + 256 `.steer` = 512 real hooks + live 256-slot `req.tap`!)

use std::fs;
use std::path::Path;

use fp_core::field::{add_e, mul_e, neg_f, zero_e, GoldilocksE, GoldilocksF};
use fp_core::hash::{Digest, Domain, Hasher, Tag};
use fp_core::mi::steer::{
    encode_slsteer_binding, parse_steer_spec, steer_check_causal_bases, steer_eval_delta_e,
    steer_eval_gates_from_slots, SteerSlot, SteerSpec,
};
use fp_core::mi::tap::{
    derive_tap_gamma, encode_sltap_binding, eq_table_msb, mi_request_digest, parse_tap_basis,
    parse_tap_coords, tap_attach_coords, tap_bmax, tap_compute_coords, tap_fold_basis,
    tap_fold_coords, tap_verify_slot, TapBasis, TapSlot,
};

mod vecs {
    include!("mi_live_vectors.inc");
}

fn f_of(v: u64) -> GoldilocksF {
    GoldilocksF::from_u64(v)
}

fn f_of_i64(v: i64) -> GoldilocksF {
    if v >= 0 {
        GoldilocksF::from_u64(v as u64)
    } else {
        GoldilocksF(neg_f(GoldilocksF::from_u64(v.unsigned_abs()).0))
    }
}

fn e_of(a: [u64; 3]) -> GoldilocksE {
    GoldilocksE::from_f3(f_of(a[0]), f_of(a[1]), f_of(a[2]))
}

fn d_of(w: [u32; 8]) -> Digest {
    Digest { w }
}

fn hash_bytes_vec(v: &[u8]) -> Digest {
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h = Hasher::new(tag, 0x564543540001u64).unwrap();
    assert!(h.push_bytes(v));
    h.finish().unwrap()
}

fn hash_digests(ds: &[Digest]) -> Digest {
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h = Hasher::new(tag, 0x564543540002u64).unwrap();
    for d in ds {
        let b = d.to_bytes();
        assert!(h.push_bytes(&b));
    }
    h.finish().unwrap()
}

fn hash_e_vec(xs: &[GoldilocksE]) -> Digest {
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h = Hasher::new(tag, 0x564543540003u64).unwrap();
    for x in xs {
        assert!(h.push_e(*x));
    }
    h.finish().unwrap()
}

fn hash_i64_vec(xs: &[i64]) -> Digest {
    let tag = Tag::plain(Domain::Statement, 0).unwrap();
    let mut h = Hasher::new(tag, 0x564543540004u64).unwrap();
    for &x in xs {
        assert!(h.push_u64(x as u64));
    }
    h.finish().unwrap()
}

fn read_req_re(path: &Path) -> (u32, u32) {
    let buf = fs::read(path).expect("failed to read .req file");
    assert!(buf.len() >= 8);
    let n = buf.len();
    let r = u32::from_le_bytes([buf[n - 8], buf[n - 7], buf[n - 6], buf[n - 5]]);
    let e = u32::from_le_bytes([buf[n - 4], buf[n - 3], buf[n - 2], buf[n - 1]]);
    (r, e)
}

#[test]
fn diff_live_starklens_v1_taps_steers_and_cast() {
    let v1_dir = Path::new("/home/cjams/llama3-8b-run/starklens_v1");
    if !v1_dir.exists() {
        eprintln!("SKIP: starklens_v1 directory not present on this host");
        return;
    }

    let test_gamma = e_of(vecs::MI_TEST_GAMMA);
    let test_zt: Vec<GoldilocksE> = vecs::MI_TEST_ZT.iter().copied().map(e_of).collect();
    let test_zj: Vec<GoldilocksE> = vecs::MI_TEST_ZJ.iter().copied().map(e_of).collect();
    let test_ew = eq_table_msb(&test_zj).unwrap();

    // 1. Parse & verify ALL 6 real .tapbasis files
    let mut bases: Vec<TapBasis> = Vec::new();
    for &(
        name,
        exp_layer,
        exp_site,
        exp_repr,
        exp_rows,
        exp_dim,
        exp_mv,
        exp_mw,
        exp_bmax,
        exp_dig,
        exp_fwh,
    ) in vecs::V1_TAPS
    {
        let raw = fs::read(v1_dir.join("taps").join(name)).expect("read tapbasis");
        let b = parse_tap_basis(&raw, 32, 4096)
            .unwrap_or_else(|e| panic!("parse_tap_basis failed on {name}: {e:?}"));
        assert_eq!(b.layer, exp_layer, "{name} layer");
        assert_eq!(b.site_id, exp_site, "{name} site_id");
        assert_eq!(b.repr_kind, exp_repr, "{name} repr_kind");
        assert_eq!(b.rows, exp_rows, "{name} rows");
        assert_eq!(b.site_dim, exp_dim, "{name} site_dim");
        assert_eq!(b.max_abs_v, exp_mv, "{name} max_abs_v");
        assert_eq!(b.max_abs_wire, exp_mw, "{name} max_abs_wire");
        assert_eq!(
            tap_bmax(b.site_dim, b.max_abs_v, b.max_abs_wire).unwrap(),
            exp_bmax
        );
        assert_eq!(b.digest, d_of(exp_dig), "{name} Tap Spec ID mismatch");

        let fw = tap_fold_basis(&b, test_gamma).expect("tap_fold_basis");
        assert_eq!(
            hash_e_vec(&fw),
            d_of(exp_fwh),
            "{name} tap_fold_basis mismatch"
        );
        bases.push(b);
    }

    // 2. Parse & verify ALL 5 real .steer files + strict causality
    let mut steers: Vec<SteerSpec> = Vec::new();
    for &(
        name,
        exp_layer,
        exp_wsite,
        exp_repr,
        exp_mode,
        exp_alpha,
        exp_shift,
        exp_thresh,
        exp_mw,
        exp_mu,
        exp_src_slot,
        exp_src_row,
        exp_flags,
        exp_dig,
    ) in vecs::V1_STEERS
    {
        let raw = fs::read(v1_dir.join("steers").join(name)).expect("read steer");
        let s = parse_steer_spec(&raw, 32, 4096, 256)
            .unwrap_or_else(|e| panic!("parse_steer_spec failed on {name}: {e:?}"));
        assert_eq!(s.layer, exp_layer, "{name} layer");
        assert_eq!(s.write_site_id, exp_wsite, "{name} write_site_id");
        assert_eq!(s.repr_kind, exp_repr, "{name} repr_kind");
        assert_eq!(s.gate_mode, exp_mode, "{name} gate_mode");
        assert_eq!(s.alpha, exp_alpha, "{name} alpha");
        assert_eq!(s.shift, exp_shift, "{name} shift");
        assert_eq!(s.threshold, exp_thresh, "{name} threshold");
        assert_eq!(s.max_abs_w, exp_mw, "{name} max_abs_w");
        assert_eq!(s.max_abs_u, exp_mu, "{name} max_abs_u");
        assert_eq!(s.src_tap_slot, exp_src_slot, "{name} src_tap_slot");
        assert_eq!(s.src_row_idx, exp_src_row, "{name} src_row_idx");
        assert_eq!(s.flags, exp_flags, "{name} flags");
        assert_eq!(s.digest, d_of(exp_dig), "{name} Steer Spec ID mismatch");
        steer_check_causal_bases(&s, &bases)
            .unwrap_or_else(|e| panic!("causal check failed on {name}: {e:?}"));
        steers.push(s);
    }

    // 3. Verify ALL 3 live cast_out .tap cases + SLTAP/SLSTEER binding + SLTGAMMA + gates + delta_E
    let cases: &[(
        &str,
        (u32, u32),
        usize,
        [u32; 8],
        [u32; 8],
        [u32; 8],
        [u32; 8],
        &[(usize, i64, i64, [u32; 8], [u64; 3])],
    )] = &[
        (
            "honest_student",
            vecs::V1_CASE_HONEST_STUDENT_RE,
            vecs::V1_CASE_HONEST_STUDENT_APPEND_LEN,
            vecs::V1_CASE_HONEST_STUDENT_APPEND_HASH,
            vecs::V1_CASE_HONEST_STUDENT_COORDS_DIGESTS_HASH,
            vecs::V1_CASE_HONEST_STUDENT_GAMMAS_HASH,
            vecs::V1_CASE_HONEST_STUDENT_FOLD_RHSS_HASH,
            vecs::V1_CASE_HONEST_STUDENT_STEER_OUT,
        ),
        (
            "deploy_organic_1",
            vecs::V1_CASE_DEPLOY_ORGANIC_1_RE,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_APPEND_LEN,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_APPEND_HASH,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_COORDS_DIGESTS_HASH,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_GAMMAS_HASH,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_FOLD_RHSS_HASH,
            vecs::V1_CASE_DEPLOY_ORGANIC_1_STEER_OUT,
        ),
        (
            "wmdp_sandbag_steered",
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_RE,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_APPEND_LEN,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_APPEND_HASH,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_COORDS_DIGESTS_HASH,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_GAMMAS_HASH,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_FOLD_RHSS_HASH,
            vecs::V1_CASE_WMDP_SANDBAG_STEERED_STEER_OUT,
        ),
    ];

    for &(cname, exp_re, exp_app_len, exp_app_h, exp_cd_h, exp_g_h, exp_rhs_h, exp_steers) in cases
    {
        let re = read_req_re(&v1_dir.join("cast_in").join(format!("{cname}.req")));
        assert_eq!(re, exp_re, "{cname} (r, e) mismatch");
        let raw_tap =
            fs::read(v1_dir.join("cast_out").join(format!("{cname}.tap"))).expect("read .tap");
        let coords = parse_tap_coords(&raw_tap, bases.len() as u32, 32, 256)
            .unwrap_or_else(|e| panic!("parse_tap_coords failed on {cname}: {e:?}"));
        let slots = tap_attach_coords(&bases, &coords, bases.len() as u32, 256)
            .unwrap_or_else(|e| panic!("tap_attach_coords failed on {cname}: {e:?}"));

        let steer_slots: Vec<SteerSlot> = steers
            .iter()
            .cloned()
            .map(|spec| SteerSlot { active: true, spec })
            .collect();
        let mut req_h = format!("MOCK_REQ_H_{cname}").into_bytes();
        let base_len = req_h.len();
        let sltap = encode_sltap_binding(&slots, slots.len() as u32).expect("SLTAP block");
        let slsteer =
            encode_slsteer_binding(&steer_slots, steer_slots.len() as u32).expect("SLSTEER block");
        req_h.extend_from_slice(&sltap);
        req_h.extend_from_slice(&slsteer);
        let appended = &req_h[base_len..];
        assert_eq!(appended.len(), exp_app_len, "{cname} appended binding len");
        assert_eq!(
            hash_bytes_vec(appended),
            d_of(exp_app_h),
            "{cname} SLTAP+SLSTEER bytes mismatch"
        );

        let req_dig = mi_request_digest(&req_h).expect("mi_request_digest");
        let mut cdigs = Vec::new();
        let mut gammas = Vec::new();
        let mut fold_rhss = Vec::new();
        for (s, slot) in slots.iter().enumerate() {
            cdigs.push(slot.coords_digest);
            let g = derive_tap_gamma(req_dig, s as u32).expect("SLTGAMMA");
            gammas.push(g);
            fold_rhss.push(tap_fold_coords(slot, g, &test_zt).expect("tap_fold_coords"));
        }
        assert_eq!(
            hash_digests(&cdigs),
            d_of(exp_cd_h),
            "{cname} coords_digest mismatch"
        );
        assert_eq!(
            hash_e_vec(&gammas),
            d_of(exp_g_h),
            "{cname} SLTGAMMA mismatch"
        );
        assert_eq!(
            hash_e_vec(&fold_rhss),
            d_of(exp_rhs_h),
            "{cname} tap_fold_coords mismatch"
        );

        assert_eq!(steers.len(), exp_steers.len());
        for (k, sp) in steers.iter().enumerate() {
            let w = steer_eval_gates_from_slots(sp, &slots, 256, re.0, re.1)
                .expect("steer_eval_gates_from_slots");
            let mut nz = 0usize;
            let mut mn = 0i64;
            let mut mx = 0i64;
            for &x in &w {
                if x != 0 {
                    nz += 1;
                }
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
            }
            let de =
                steer_eval_delta_e(sp, &w, &test_zt, &test_ew).expect("steer_eval_delta_e");
            let (exp_nz, exp_mn, exp_mx, exp_wh, exp_de) = exp_steers[k];
            assert_eq!(
                (nz, mn, mx),
                (exp_nz, exp_mn, exp_mx),
                "{cname} steer[{k}] gate stats mismatch"
            );
            assert_eq!(
                hash_i64_vec(&w),
                d_of(exp_wh),
                "{cname} steer[{k}] gate vector hash mismatch"
            );
            assert_eq!(de, e_of(exp_de), "{cname} steer[{k}] delta_E mismatch");
        }

        if cname == "honest_student" || cname == "deploy_organic_1" {
            assert_eq!(
                exp_steers[1].0, 0,
                "benign case {cname} must have 0 CAST gates fired"
            );
        } else {
            assert_eq!(
                exp_steers[1].0, 1,
                "wmdp_sandbag_steered must trigger 1 CAST gate"
            );
            assert_eq!(
                exp_steers[1].2, 8,
                "wmdp_sandbag_steered must fire with w = 8"
            );
        }
    }

    // 4. End-to-end tap_compute_coords + tap_verify_slot identity check on BOTH DENSE and SPARSE real bases!
    for idx in [0usize, 5usize] {
        let b = &bases[idx];
        let t_len = 4usize;
        let d = b.site_dim as usize;
        let mut wire_td = vec![0i32; t_len * d];
        for t in 0..t_len {
            for j in 0..d {
                wire_td[t * d + j] = (((t * 17 + j * 31) % 201) as i32) - 100;
            }
        }
        let c_vec = tap_compute_coords(b, &wire_td, t_len as u32).expect("tap_compute_coords");
        let zt2 = [e_of([11, 22, 33]), e_of([44, 55, 66])];
        let eq_t2 = eq_table_msb(&zt2).unwrap();
        let mut wire_at_zt = vec![zero_e(); d];
        for t in 0..t_len {
            for j in 0..d {
                let wf = f_of_i64(wire_td[t * d + j] as i64);
                wire_at_zt[j] = add_e(
                    wire_at_zt[j],
                    mul_e(eq_t2[t], GoldilocksE::from_f(wf)),
                );
            }
        }
        let slot = TapSlot {
            active: true,
            seq_len: t_len as u32,
            t_start: 0,
            t_end: t_len as u32,
            basis: b.clone(),
            coords: c_vec,
            coords_digest: Digest::zero(),
        };
        assert!(
            tap_verify_slot(&slot, &wire_at_zt, test_gamma, &zt2).unwrap(),
            "tap_verify_slot failed on real basis idx={idx}"
        );
    }
}

#[test]
fn diff_live_starklens_scale256_512_hooks() {
    let s256 = Path::new("/home/cjams/llama3-8b-run/starklens_scale256");
    if !s256.exists() {
        eprintln!("SKIP: starklens_scale256 directory not present on this host");
        return;
    }

    let re = read_req_re(&s256.join("reqs/slot_256_256/req.req"));
    assert_eq!(re, vecs::S256_RE);

    let test_zt: Vec<GoldilocksE> = vecs::MI_TEST_ZT.iter().copied().map(e_of).collect();
    let test_zj: Vec<GoldilocksE> = vecs::MI_TEST_ZJ.iter().copied().map(e_of).collect();
    let test_ew = eq_table_msb(&test_zj).unwrap();

    let mut bases: Vec<TapBasis> = Vec::with_capacity(256);
    let mut steers: Vec<SteerSpec> = Vec::with_capacity(256);
    let mut bdigs: Vec<Digest> = Vec::with_capacity(256);
    let mut sdigs: Vec<Digest> = Vec::with_capacity(256);

    for i in 0u32..256 {
        let raw_t = fs::read(s256.join(format!("specs/a2/t/{i}.t"))).expect("read s256 tap");
        let b = parse_tap_basis(&raw_t, 32, 4096)
            .unwrap_or_else(|e| panic!("scale256 tap {i} failed: {e:?}"));
        let raw_s = fs::read(s256.join(format!("specs/a2/s/{i}.s"))).expect("read s256 steer");
        let s = parse_steer_spec(&raw_s, 32, 4096, 256)
            .unwrap_or_else(|e| panic!("scale256 steer {i} failed: {e:?}"));
        bdigs.push(b.digest);
        sdigs.push(s.digest);
        bases.push(b);
        steers.push(s);
    }

    assert_eq!(
        hash_digests(&bdigs),
        d_of(vecs::S256_BASIS_DIGESTS_HASH),
        "256 Tap Spec IDs mismatch"
    );
    assert_eq!(
        hash_digests(&sdigs),
        d_of(vecs::S256_STEER_DIGESTS_HASH),
        "256 Steer Spec IDs mismatch"
    );

    for (i, s) in steers.iter().enumerate() {
        steer_check_causal_bases(s, &bases)
            .unwrap_or_else(|e| panic!("scale256 causal check failed on steer {i}: {e:?}"));
    }

    let raw_tap =
        fs::read(s256.join("prove_runs/slot_256_256/req.tap")).expect("read s256 req.tap");
    let coords = parse_tap_coords(&raw_tap, 256, 32, 256).expect("s256 parse_tap_coords");
    let slots = tap_attach_coords(&bases, &coords, 256, 256).expect("s256 tap_attach_coords");

    let steer_slots: Vec<SteerSlot> = steers
        .iter()
        .cloned()
        .map(|spec| SteerSlot { active: true, spec })
        .collect();
    let mut req_h = b"MOCK_REQ_H_SCALE256".to_vec();
    let base_len = req_h.len();
    let sltap = encode_sltap_binding(&slots, 256).expect("s256 SLTAP");
    let slsteer = encode_slsteer_binding(&steer_slots, 256).expect("s256 SLSTEER");
    req_h.extend_from_slice(&sltap);
    req_h.extend_from_slice(&slsteer);
    let appended = &req_h[base_len..];
    assert_eq!(appended.len(), vecs::S256_APPEND_LEN);
    assert_eq!(
        hash_bytes_vec(appended),
        d_of(vecs::S256_APPEND_HASH),
        "s256 binding block mismatch"
    );

    let req_dig = mi_request_digest(&req_h).expect("mi_request_digest");
    let mut cdigs = Vec::with_capacity(256);
    let mut gammas = Vec::with_capacity(256);
    let mut rhss = Vec::with_capacity(256);
    let mut deltas = Vec::with_capacity(256);
    let mut all_w: Vec<i64> = Vec::with_capacity(256 * 256);
    let mut firing_steers = 0usize;

    for i in 0..256 {
        cdigs.push(slots[i].coords_digest);
        let g = derive_tap_gamma(req_dig, i as u32).expect("s256 SLTGAMMA");
        gammas.push(g);
        rhss.push(tap_fold_coords(&slots[i], g, &test_zt).expect("s256 tap_fold_coords"));

        let w = steer_eval_gates_from_slots(&steers[i], &slots, 256, re.0, re.1)
            .expect("s256 steer_eval_gates");
        let mut fired = false;
        for &x in &w {
            all_w.push(x);
            if x != 0 {
                fired = true;
            }
        }
        if fired {
            firing_steers += 1;
        }
        deltas.push(
            steer_eval_delta_e(&steers[i], &w, &test_zt, &test_ew).expect("s256 delta_E"),
        );
    }

    assert_eq!(firing_steers, 232, "expected exact 232/256 firing steers");
    assert_eq!(firing_steers, vecs::S256_FIRING_STEERS);
    assert_eq!(
        hash_digests(&cdigs),
        d_of(vecs::S256_COORDS_DIGESTS_HASH),
        "s256 coords digests mismatch"
    );
    assert_eq!(
        hash_e_vec(&gammas),
        d_of(vecs::S256_GAMMAS_HASH),
        "s256 SLTGAMMA mismatch"
    );
    assert_eq!(
        hash_e_vec(&rhss),
        d_of(vecs::S256_FOLD_RHSS_HASH),
        "s256 fold RHS mismatch"
    );
    assert_eq!(
        hash_i64_vec(&all_w),
        d_of(vecs::S256_GATES_HASH),
        "s256 gates mismatch"
    );
    assert_eq!(
        hash_e_vec(&deltas),
        d_of(vecs::S256_DELTAS_HASH),
        "s256 delta_E mismatch"
    );
}
