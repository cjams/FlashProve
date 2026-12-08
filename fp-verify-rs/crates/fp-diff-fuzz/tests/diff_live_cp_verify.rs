//! Live differential verification of `fp-core` and `fp-cli` against the real compiled C++
//! `FlashProve/bin/cp_verify` binary across ALL archived Llama-3-8B configurations:
//! - Non-ZK StarkLens configs (`starklens_v1`, `starklens_scale256`, `starklens_seq_sweep/T128..T1024`)
//! - Stock ZK & MI configs (`config3`, `config4` `mi_layer`, `config5` `mi_bank`, `config6` `mi_bank`+`mi_jspace`)
//! - Rejected legacy configs (`config7`, `config8` with `mi_linear_tap`)
//! - ZK `leaf/0.bin` vs. Non-ZK anchor-only (`tableH = first`) active-table resolution
//! - `KeyTablePlan` & `AccountingSummary` consistency checks

use std::fs;
use std::path::Path;
use std::process::Command;

use fp_core::hash::Digest;
use fp_core::key_stage::{
    parse_key_stage_frame, resolve_active_table, verify_commitment_id, ActiveTable, KeyStageError,
};
use fp_core::params::{
    digest_from_hex_bytes, h_par_hex_words, parse_kl_scales, parse_layout, Configured,
};
use fp_core::plan::{
    build_key_table_plan, check_requested_security_bits, planned_round_hash_calls,
    summarize_accounting, CountSource, ErrorKind, PlanRoundSummary, RoundKind,
};

const CP_VERIFY_BIN: &str = "/home/cjams/dev/legilimen/FlashProve/bin/cp_verify";
const RUN_ROOT: &str = "/home/cjams/llama3-8b-run";

fn run_cpp_plan_id(config_dir: &str, key_path: &str) -> (i32, String) {
    let out = Command::new(CP_VERIFY_BIN)
        .args(["-plan", "id", config_dir, key_path])
        .output()
        .expect("failed to execute FlashProve/bin/cp_verify");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (code, stdout)
}

fn parse_cpp_plan_id_output(stdout: &str) -> (String, String) {
    let mut h_par = String::new();
    let mut cid = String::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("h_par=") {
            h_par = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("commitment ID: ") {
            cid = rest.trim().to_string();
        }
    }
    assert_eq!(h_par.len(), 64, "missing h_par in cp_verify output: {}", stdout);
    assert_eq!(cid.len(), 64, "missing commitment ID in cp_verify output: {}", stdout);
    (h_par, cid)
}

fn load_cfg_files(config_dir: &str) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let base = Path::new(config_dir);
    let pol = fs::read(base.join("policy.txt")).expect("read policy.txt");
    let kl = fs::read(base.join("KL.bin")).expect("read KL.bin");
    let lay_path = base.join("layout.txt");
    let lay = if lay_path.exists() {
        fs::read(&lay_path).expect("read layout.txt")
    } else {
        Vec::new()
    };
    (pol, lay, kl)
}

struct LiveCase {
    name: &'static str,
    config_rel: &'static str,
    key_rel: &'static str,
    leaf_rel: Option<&'static str>,
    expect_non_zk: bool,
    expect_lt: u32,
    expect_mi_tap: u32,
    expect_mi_steer: u32,
    expect_mi_bank: u32,
    expect_mi_jspace: u32,
}

const LIVE_CASES: &[LiveCase] = &[
    LiveCase {
        name: "starklens_v1",
        config_rel: "starklens_v1/config",
        key_rel: "starklens_v1/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 8,
        expect_mi_tap: 6,
        expect_mi_steer: 4,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "starklens_scale256",
        config_rel: "starklens_scale256/config",
        key_rel: "starklens_scale256/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 8,
        expect_mi_tap: 256,
        expect_mi_steer: 256,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "seq_sweep_T128",
        config_rel: "starklens_seq_sweep/T128/config",
        key_rel: "starklens_seq_sweep/T128/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 7,
        expect_mi_tap: 16,
        expect_mi_steer: 16,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "seq_sweep_T256",
        config_rel: "starklens_seq_sweep/T256/config",
        key_rel: "starklens_seq_sweep/T256/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 8,
        expect_mi_tap: 16,
        expect_mi_steer: 16,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "seq_sweep_T512",
        config_rel: "starklens_seq_sweep/T512/config",
        key_rel: "starklens_seq_sweep/T512/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 9,
        expect_mi_tap: 16,
        expect_mi_steer: 16,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "seq_sweep_T1024",
        config_rel: "starklens_seq_sweep/T1024/config",
        key_rel: "starklens_seq_sweep/T1024/ivk/key.bin",
        leaf_rel: None,
        expect_non_zk: true,
        expect_lt: 10,
        expect_mi_tap: 16,
        expect_mi_steer: 16,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "stock_zk_config3",
        config_rel: "config3",
        key_rel: "ivk3/key.bin",
        leaf_rel: Some("ivk3/leaf/0.bin"),
        expect_non_zk: false,
        expect_lt: 8,
        expect_mi_tap: 0,
        expect_mi_steer: 0,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "zk_mi_layer_config4",
        config_rel: "config4",
        key_rel: "ivk4/key.bin",
        leaf_rel: Some("ivk4/leaf/0.bin"),
        expect_non_zk: false,
        expect_lt: 8,
        expect_mi_tap: 0,
        expect_mi_steer: 0,
        expect_mi_bank: 0,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "zk_mi_bank_config5",
        config_rel: "config5",
        key_rel: "ivk5/key.bin",
        leaf_rel: Some("ivk5/leaf/0.bin"),
        expect_non_zk: false,
        expect_lt: 8,
        expect_mi_tap: 0,
        expect_mi_steer: 0,
        expect_mi_bank: 4,
        expect_mi_jspace: 0,
    },
    LiveCase {
        name: "zk_mi_jspace_config6",
        config_rel: "config6",
        key_rel: "ivk6/key.bin",
        leaf_rel: Some("ivk6/leaf/0.bin"),
        expect_non_zk: false,
        expect_lt: 8,
        expect_mi_tap: 0,
        expect_mi_steer: 0,
        expect_mi_bank: 4,
        expect_mi_jspace: 2,
    },
];

#[test]
fn diff_live_cp_verify_plan_id_all_archived_configs() {
    assert!(
        Path::new(CP_VERIFY_BIN).is_file(),
        "C++ cp_verify binary missing at {}",
        CP_VERIFY_BIN
    );
    for case in LIVE_CASES {
        let cfg_dir = format!("{}/{}", RUN_ROOT, case.config_rel);
        let key_path = format!("{}/{}", RUN_ROOT, case.key_rel);

        // 1. Live C++ cp_verify -plan id
        let (cpp_code, cpp_out) = run_cpp_plan_id(&cfg_dir, &key_path);
        assert_eq!(
            cpp_code, 4,
            "{}: cp_verify -plan id exited {}:\n{}",
            case.name, cpp_code, cpp_out
        );
        let (cpp_h_par, cpp_cid) = parse_cpp_plan_id_output(&cpp_out);

        // 2. Pure lifted fp-core Configured + KeyStageFrame
        let (pol, lay, kl) = load_cfg_files(&cfg_dir);
        let key_bytes = fs::read(&key_path).expect("read key.bin");

        let cfg = Configured::from_files(&pol, &lay, &kl)
            .unwrap_or_else(|e| panic!("{}: Configured::from_files failed: {:?}", case.name, e));
        assert_eq!(cfg.parameters.non_zk, case.expect_non_zk, "{}", case.name);
        assert_eq!(cfg.model.lt, case.expect_lt, "{}", case.name);
        assert_eq!(cfg.model.mi_tap, case.expect_mi_tap, "{}", case.name);
        assert_eq!(cfg.model.mi_steer, case.expect_mi_steer, "{}", case.name);
        assert_eq!(cfg.model.mi_bank, case.expect_mi_bank, "{}", case.name);
        assert_eq!(cfg.model.mi_jspace, case.expect_mi_jspace, "{}", case.name);
        assert!(cfg.has_layout, "{}: expected layout.txt", case.name);
        assert!(cfg.layout_groups > 0 && cfg.layout_blocks > 0);
        assert!(check_requested_security_bits(&cfg, 128));
        assert!(!check_requested_security_bits(&cfg, 129));

        // Direct KL & layout parser consistency
        let kl_parsed = parse_kl_scales(
            &kl,
            cfg.model.num_layers,
            cfg.model.num_experts > 0,
            &cfg.model.digit_forms,
        )
        .expect("parse_kl_scales");
        assert_eq!(kl_parsed.layers.len(), cfg.model.num_layers as usize);
        assert_eq!(kl_parsed.h_kv, cfg.h_kv);
        let lay_parsed = parse_layout(&lay).expect("parse_layout");
        assert_eq!(lay_parsed.groups.len() as u32, cfg.layout_groups);
        assert_eq!(lay_parsed.blocks.len() as u32, cfg.layout_blocks);

        // Bit-exact h_par comparison
        let rs_h_par_bytes = cfg.h_par_hex();
        let rs_h_par = std::str::from_utf8(&rs_h_par_bytes).unwrap();
        assert_eq!(
            rs_h_par, cpp_h_par,
            "{}: h_par mismatch vs live C++ cp_verify!",
            case.name
        );
        assert_eq!(rs_h_par_bytes, h_par_hex_words(cfg.configuration_digest));

        // Bit-exact Commitment ID comparison
        let expected_digest = digest_from_hex_bytes(cpp_cid.as_bytes()).expect("valid cid hex");
        let frame = parse_key_stage_frame(&cfg, &key_bytes, Some(expected_digest), true, false)
            .unwrap_or_else(|e| panic!("{}: parse_key_stage_frame failed: {:?}", case.name, e));
        let rs_cid_bytes = frame.commitment_id_hex();
        let rs_cid = std::str::from_utf8(&rs_cid_bytes).unwrap();
        assert_eq!(
            rs_cid, cpp_cid,
            "{}: commitment ID mismatch vs live C++ cp_verify!",
            case.name
        );
        assert_eq!(
            verify_commitment_id(&frame.anchor, expected_digest).unwrap(),
            expected_digest
        );

        // Plan & key-prefix geometry check
        let plan = build_key_table_plan(&cfg);
        assert_eq!(plan.table_prefix_bytes as usize, frame.one_time_chain_offset);
        assert_eq!(plan.non_zk, case.expect_non_zk);
        assert_eq!(plan.anchor_only_supported, case.expect_non_zk);
        if case.expect_non_zk {
            assert_eq!(plan.table_salt_bytes, 0);
            assert_eq!(plan.table_random_tail, 0);
            assert_eq!(plan.table_hiding_positions, 0);
            assert_eq!(cfg.setting.tail_for(128), 0);
        } else {
            assert!(plan.table_salt_bytes >= 40);
            assert_eq!(cfg.setting.tail_for(128), 128);
        }
        assert!(frame.remaining_proof_bytes > 0);

        // Active-table resolution (ZK leaf vs. Non-ZK anchor-only)
        if let Some(leaf_rel) = case.leaf_rel {
            let leaf_bytes = fs::read(format!("{}/{}", RUN_ROOT, leaf_rel)).expect("read leaf/0.bin");
            let active = resolve_active_table(
                &cfg,
                &key_bytes,
                Some(&leaf_bytes),
                0,
                Some(expected_digest),
                false,
                true,
            )
            .unwrap_or_else(|e| panic!("{}: resolve_active_table(Leaf) failed: {:?}", case.name, e));
            assert!(!active.is_anchor_only());
            assert_eq!(active.commitment_id(), expected_digest);
            match active {
                ActiveTable::Leaf {
                    anchor,
                    leaf,
                    link_chain_offset,
                    remaining_link_bytes,
                    ..
                } => {
                    assert_eq!(link_chain_offset, plan.table_prefix_bytes as usize);
                    assert!(remaining_link_bytes > 0);
                    assert_ne!(anchor.root, leaf.root, "leaf table should have distinct root");
                }
                _ => panic!("expected ActiveTable::Leaf"),
            }
            // ZK mode without leaf file MUST reject
            assert_eq!(
                resolve_active_table(&cfg, &key_bytes, None, 0, Some(expected_digest), false, true),
                Err(KeyStageError::MissingLeafFile)
            );
        } else {
            // Non-ZK without --allow-non-zk MUST reject when gate enforced
            assert_eq!(
                resolve_active_table(&cfg, &key_bytes, None, 0, Some(expected_digest), false, true),
                Err(KeyStageError::NonZkNotAllowed)
            );
            // Non-ZK anchor-only with entry_index == 0 binds tableH = first
            let active = resolve_active_table(
                &cfg,
                &key_bytes,
                None,
                0,
                Some(expected_digest),
                true,
                true,
            )
            .unwrap_or_else(|e| panic!("{}: resolve_active_table(AnchorOnly) failed: {:?}", case.name, e));
            assert!(active.is_anchor_only());
            assert_eq!(active.table_h().root, frame.anchor.root);
            assert_eq!(active.commitment_id(), expected_digest);
            // Non-ZK anchor-only with entry_index != 0 MUST reject
            assert_eq!(
                resolve_active_table(&cfg, &key_bytes, None, 1, Some(expected_digest), true, true),
                Err(KeyStageError::AnchorOnlyRequiresEntryZero)
            );
        }
    }
}

#[test]
fn diff_live_cp_verify_rejects_legacy_config7_and_config8() {
    for name in ["config7", "config8"] {
        let cfg_dir = format!("{}/{}", RUN_ROOT, name);
        let key_path = format!("{}/ivk{}/key.bin", RUN_ROOT, &name[6..]);
        let (cpp_code, cpp_out) = run_cpp_plan_id(&cfg_dir, &key_path);
        assert_eq!(cpp_code, 1, "{}: expected C++ rejection, got:\n{}", name, cpp_out);
        assert!(cpp_out.contains("NO:"), "{}: {}", name, cpp_out);

        let (pol, lay, kl) = load_cfg_files(&cfg_dir);
        let rs_res = Configured::from_files(&pol, &lay, &kl);
        assert!(rs_res.is_err(), "{}: fp-core must also reject legacy mi_linear_tap", name);
    }
}

#[test]
fn diff_accounting_hash_call_formulas() {
    let cfg_dir = format!("{}/starklens_v1/config", RUN_ROOT);
    let (pol, lay, kl) = load_cfg_files(&cfg_dir);
    let cfg = Configured::from_files(&pol, &lay, &kl).unwrap();

    // Check planned_round_hash_calls against blocks/numbers/accounting.h formula:
    // words = draw_e * 3 + draw_positions + (draw_trits + 31) / 32
    // free = if work_bits > 0 { 0 } else { 4 }
    // msg_calls = (message_bytes + 32 + 127) / 128
    // draw_calls = if words > free { (words - free + 7) / 8 } else { 0 }
    let r1 = PlanRoundSummary {
        kind: RoundKind::Positions,
        error_kind: ErrorKind::Query,
        rests_on: CountSource::Johnson,
        work_bits: 32,
        count: 2,
        message_bytes: 96, // 96 + 32 = 128 -> 1 msg call
        draw_e: 0,
        draw_positions: 24, // free = 0 -> (24 + 7)/8 = 3 draw calls
        draw_trits: 0,
        needs_work: true,
        holds: true,
    };
    assert_eq!(planned_round_hash_calls(&cfg.setting, &r1), 2 * (1 + 3));

    let r2 = PlanRoundSummary {
        kind: RoundKind::Algebraic,
        error_kind: ErrorKind::Closeness,
        rests_on: CountSource::Third,
        work_bits: 0,
        count: 5,
        message_bytes: 100, // 100 + 32 = 132 -> 2 msg calls
        draw_e: 1,          // 3 words <= free (4) -> 0 draw calls
        draw_positions: 0,
        draw_trits: 0,
        needs_work: false,
        holds: true,
    };
    assert_eq!(planned_round_hash_calls(&cfg.setting, &r2), 5 * 2);

    let r3 = PlanRoundSummary {
        kind: RoundKind::Empty,
        error_kind: ErrorKind::Zero,
        rests_on: CountSource::Third,
        work_bits: 0,
        count: 1,
        message_bytes: 0, // 32 -> 1 msg call
        draw_e: 0,
        draw_positions: 0,
        draw_trits: 0,
        needs_work: false,
        holds: true,
    };
    let acc = summarize_accounting(&cfg.setting, &[r1, r2, r3], 1000);
    assert!(acc.holds);
    assert!(acc.needs_work);
    assert!(acc.any_work);
    assert_eq!(acc.rounds, 8);
    assert_eq!(acc.queries, 7);
    assert_eq!(acc.by_work, 2);
    assert_eq!(acc.closeness_third, 5);
    assert_eq!(acc.closeness_johnson, 0);
    assert_eq!(acc.max_work_bits, 32);
    assert_eq!(acc.planned_calls, 1000 + 8 + 10 + 1);

    // Silence unused import warning if Digest not referenced directly
    let _ = Digest::zero();
}

#[test]
fn diff_fp_cli_binary_matches_cpp_cp_verify_plan_id_byte_for_byte() {
    // Locate sibling fp-cli binary built in target/{debug,release}
    let test_exe = std::env::current_exe().expect("current_exe");
    let target_profile_dir = test_exe
        .parent()
        .and_then(|p| p.parent())
        .expect("target profile dir");
    let fp_cli = target_profile_dir.join("fp-cli");
    // Always ensure fp-cli is freshly built for the active cargo profile
    let profile_flag = if target_profile_dir
        .file_name()
        .map(|n| n == "release")
        .unwrap_or(false)
    {
        vec!["build", "-p", "fp-cli", "--release"]
    } else {
        vec!["build", "-p", "fp-cli"]
    };
    let status = Command::new("cargo")
        .args(&profile_flag)
        .status()
        .expect("cargo build fp-cli");
    assert!(status.success(), "building fp-cli failed");
    assert!(fp_cli.is_file(), "fp-cli binary missing at {:?}", fp_cli);

    for &(cfg_rel, key_rel) in &[
        ("starklens_v1/config", "starklens_v1/ivk/key.bin"),
        ("starklens_scale256/config", "starklens_scale256/ivk/key.bin"),
        ("config3", "ivk3/key.bin"),
        ("config6", "ivk6/key.bin"),
    ] {
        let cfg_dir = format!("{}/{}", RUN_ROOT, cfg_rel);
        let key_path = format!("{}/{}", RUN_ROOT, key_rel);
        let (cpp_code, cpp_out) = run_cpp_plan_id(&cfg_dir, &key_path);
        let rs_out = Command::new(&fp_cli)
            .args(["-plan", "id", &cfg_dir, &key_path])
            .output()
            .expect("run fp-cli -plan id");
        assert_eq!(rs_out.status.code(), Some(cpp_code));
        assert_eq!(
            String::from_utf8_lossy(&rs_out.stdout),
            cpp_out,
            "fp-cli -plan id stdout differed from C++ cp_verify on {}",
            cfg_rel
        );
    }
}
