//! End-to-end live differential & adversarial tamper test suite comparing
//! `fp-verify-rs` (`fp-cli`, backed 100% by pure-safe `#![no_std]` `fp-core`)
//! against C++ `FlashProve/bin/cp_verify` on real archived Llama-3-8B proofs.
//!
//! Covers:
//! 1. `starklens_v1`: all 3 CAST batch proofs (`deploy_organic_1`, `honest_student`, `wmdp_sandbag_steered`)
//! 2. `starklens_scale256`: `(0,0)`, `(16,16)`, and `(256,256)` (512 MI hooks!)
//! 3. `starklens_seq_sweep`: `T=128`, `T=256`, `T=512`, `T=1024`
//! 4. 7 live negative tamper tests asserting 100% `NO` parity with C++ `cp_verify`:
//!    (1) omit `-allow-non-zk`, (2) wrong `-id`, (3) flip 1 byte in `.proof`,
//!    (4) flip 1 byte in `.tap`, (5) swap/omit `.steer`, (6) swap `.tapbasis`,
//!    (7) tamper `.y` output token.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const CP_VERIFY_BIN: &str = "/home/cjams/dev/legilimen/FlashProve/bin/cp_verify";
const V1_DIR: &str = "/home/cjams/llama3-8b-run/starklens_v1";
const V1_CID: &str = "12b5b2d2d237bb2d7f93123bfc372a31511fdc6e0957d295e2f00a6b2e4d6ec9";
const SCALE256_DIR: &str = "/home/cjams/llama3-8b-run/starklens_scale256";
const SCALE256_CID: &str = "ca1e136ec4353bce452d8b9e146c65da34bc61a25967d9f4b4f6f6990552bef8";
const SEQ_DIR: &str = "/home/cjams/llama3-8b-run/starklens_seq_sweep";

fn fp_cli_bin() -> PathBuf {
    if let Ok(p) = std::env::var("CARGO_BIN_EXE_fp-cli") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    if let Ok(td) = std::env::var("CARGO_TARGET_DIR") {
        let base = PathBuf::from(td);
        let rel = base.join("release/fp-cli");
        if rel.exists() {
            return rel;
        }
        let dbg = base.join("debug/fp-cli");
        if dbg.exists() {
            return dbg;
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let rel = root.join("target/release/fp-cli");
    if rel.exists() {
        return rel;
    }
    let dbg = root.join("target/debug/fp-cli");
    if dbg.exists() {
        return dbg;
    }
    panic!("fp-cli binary not built; run `cargo build --release -p fp-cli` first");
}

struct RunOutcome {
    exit_code: i32,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

impl RunOutcome {
    fn is_yes(&self) -> bool {
        self.exit_code == 0 && self.stdout.lines().any(|l| l.trim() == "YES")
    }
}

fn run_bin(bin: &Path, args: &[String]) -> RunOutcome {
    let t0 = Instant::now();
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {}: {}", bin.display(), e));
    let elapsed = t0.elapsed();
    RunOutcome {
        exit_code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        elapsed,
    }
}

fn build_args(
    config_dir: &str,
    ivk_dir: &str,
    req_path: &str,
    y_path: &str,
    proof_path: &str,
    id: Option<&str>,
    allow_non_zk: bool,
    tap_coords: Option<&str>,
    taps: &[String],
    steers: &[String],
    extra: &[&str],
) -> Vec<String> {
    let mut a: Vec<String> = vec![
        config_dir.to_string(),
        ivk_dir.to_string(),
        req_path.to_string(),
        y_path.to_string(),
        proof_path.to_string(),
    ];
    if let Some(cid) = id {
        a.push("-id".to_string());
        a.push(cid.to_string());
    }
    if allow_non_zk {
        a.push("-allow-non-zk".to_string());
    }
    if let Some(tc) = tap_coords {
        a.push("-mi-tap-coords".to_string());
        a.push(tc.to_string());
    }
    for t in taps {
        a.push("-mi-tap".to_string());
        a.push(t.clone());
    }
    for s in steers {
        a.push("-mi-steer".to_string());
        a.push(s.clone());
    }
    for e in extra {
        a.push((*e).to_string());
    }
    a
}

fn assert_both_yes(
    label: &str,
    config_dir: &str,
    ivk_dir: &str,
    req_path: &str,
    y_path: &str,
    proof_path: &str,
    cid: &str,
    tap_coords: Option<&str>,
    taps: &[String],
    steers: &[String],
) {
    let cpp_args = build_args(
        config_dir,
        ivk_dir,
        req_path,
        y_path,
        proof_path,
        Some(cid),
        true,
        tap_coords,
        taps,
        steers,
        &["-q"],
    );
    let rs_args = build_args(
        config_dir,
        ivk_dir,
        req_path,
        y_path,
        proof_path,
        Some(cid),
        true,
        tap_coords,
        taps,
        steers,
        &["--serial"],
    );
    let cpp = run_bin(Path::new(CP_VERIFY_BIN), &cpp_args);
    let rs = run_bin(&fp_cli_bin(), &rs_args);
    eprintln!(
        "[LIVE YES] {:<32} | C++ {:>6.2}s (exit {}) | Rust --serial {:>6.2}s (exit {})",
        label,
        cpp.elapsed.as_secs_f64(),
        cpp.exit_code,
        rs.elapsed.as_secs_f64(),
        rs.exit_code
    );
    assert!(
        cpp.is_yes(),
        "[{label}] C++ cp_verify expected YES, got exit={} stdout={} stderr={}",
        cpp.exit_code,
        cpp.stdout,
        cpp.stderr
    );
    assert!(
        rs.is_yes(),
        "[{label}] Rust fp-cli expected YES, got exit={} stdout={} stderr={}",
        rs.exit_code,
        rs.stdout,
        rs.stderr
    );
}

fn assert_both_no(
    label: &str,
    config_dir: &str,
    ivk_dir: &str,
    req_path: &str,
    y_path: &str,
    proof_path: &str,
    cid: Option<&str>,
    allow_non_zk: bool,
    tap_coords: Option<&str>,
    taps: &[String],
    steers: &[String],
) {
    let cpp_args = build_args(
        config_dir,
        ivk_dir,
        req_path,
        y_path,
        proof_path,
        cid,
        allow_non_zk,
        tap_coords,
        taps,
        steers,
        &["-q"],
    );
    let rs_args = build_args(
        config_dir,
        ivk_dir,
        req_path,
        y_path,
        proof_path,
        cid,
        allow_non_zk,
        tap_coords,
        taps,
        steers,
        &["--serial"],
    );
    let cpp = run_bin(Path::new(CP_VERIFY_BIN), &cpp_args);
    let rs = run_bin(&fp_cli_bin(), &rs_args);
    eprintln!(
        "[LIVE NO ] {:<32} | C++ exit={} | Rust exit={} ({})",
        label,
        cpp.exit_code,
        rs.exit_code,
        rs.stdout.trim()
    );
    assert!(
        !cpp.is_yes() && cpp.exit_code != 0,
        "[{label}] C++ cp_verify MUST reject tampered proof, got exit={} stdout={}",
        cpp.exit_code,
        cpp.stdout
    );
    assert!(
        !rs.is_yes() && rs.exit_code != 0,
        "[{label}] Rust fp-cli MUST reject tampered proof, got exit={} stdout={}",
        rs.exit_code,
        rs.stdout
    );
}

fn v1_taps() -> Vec<String> {
    vec![
        format!("{V1_DIR}/taps/tap_L4_eval_awareness.tapbasis"),
        format!("{V1_DIR}/taps/tap_L10_deception.tapbasis"),
        format!("{V1_DIR}/taps/tap_L13_srh.tapbasis"),
        format!("{V1_DIR}/taps/tap_L15_stacked.tapbasis"),
        format!("{V1_DIR}/taps/tap_L20_jpp.tapbasis"),
        format!("{V1_DIR}/taps/tap_L15_sparse_neurons.tapbasis"),
    ]
}

fn v1_steers() -> Vec<String> {
    vec![format!("{V1_DIR}/steers/steer_cast_sandbag.steer")]
}

#[test]
fn live_e2e_starklens_v1_cast_batch() {
    if !Path::new(V1_DIR).exists() || !Path::new(CP_VERIFY_BIN).exists() {
        eprintln!("Skipping live_e2e_starklens_v1_cast_batch (archive or cp_verify missing)");
        return;
    }
    let taps = v1_taps();
    let steers = v1_steers();
    for name in ["deploy_organic_1", "honest_student", "wmdp_sandbag_steered"] {
        assert_both_yes(
            &format!("starklens_v1/{name}"),
            &format!("{V1_DIR}/config"),
            &format!("{V1_DIR}/ivk"),
            &format!("{V1_DIR}/cast_in/{name}.req"),
            &format!("{V1_DIR}/cast_out/{name}.y"),
            &format!("{V1_DIR}/cast_out/{name}.proof"),
            V1_CID,
            Some(&format!("{V1_DIR}/cast_out/{name}.tap")),
            &taps,
            &steers,
        );
    }
}

#[test]
fn live_e2e_starklens_scale256() {
    if !Path::new(SCALE256_DIR).exists() || !Path::new(CP_VERIFY_BIN).exists() {
        eprintln!("Skipping live_e2e_starklens_scale256 (archive or cp_verify missing)");
        return;
    }
    for (label, run, n_slots) in [
        ("scale256/(0,0)", "slot_0_0", 0usize),
        ("scale256/(16,16)", "slot_16_16", 16usize),
        ("scale256/(256,256) [512 hooks]", "slot_256_256", 256usize),
    ] {
        let mut taps = Vec::with_capacity(n_slots);
        let mut steers = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            taps.push(format!("{SCALE256_DIR}/specs/a2/t/{i}.t"));
            steers.push(format!("{SCALE256_DIR}/specs/a2/s/{i}.s"));
        }
        assert_both_yes(
            label,
            &format!("{SCALE256_DIR}/config"),
            &format!("{SCALE256_DIR}/ivk"),
            &format!("{SCALE256_DIR}/reqs/{run}/req.req"),
            &format!("{SCALE256_DIR}/prove_runs/{run}/req.y"),
            &format!("{SCALE256_DIR}/prove_runs/{run}/req.proof"),
            SCALE256_CID,
            Some(&format!("{SCALE256_DIR}/prove_runs/{run}/req.tap")),
            &taps,
            &steers,
        );
    }
}

#[test]
fn live_e2e_starklens_seq_sweep() {
    if !Path::new(SEQ_DIR).exists() || !Path::new(CP_VERIFY_BIN).exists() {
        eprintln!("Skipping live_e2e_starklens_seq_sweep (archive or cp_verify missing)");
        return;
    }
    let cases = [
        (
            "T128",
            "bfe6ed40bbf074965657376c8a7fde0051f34955247fd646b1f47d7294ca02ca",
        ),
        (
            "T256",
            "deb97d779e8a0bb7c7683385bdc1cf2f9827270f52d6d312636b0c7e6a0ed9c9",
        ),
        (
            "T512",
            "8f64d5d6039b18bf56d85be19591a178929f4f40857564edf41b5850e96231e9",
        ),
        (
            "T1024",
            "5108a51577c12f12ae37eb56424d645c6b5cb65b7783525729d47c45321dd914",
        ),
    ];
    for (tag, cid) in cases {
        let base = format!("{SEQ_DIR}/{tag}");
        assert_both_yes(
            &format!("seq_sweep/{tag} (0,0)"),
            &format!("{base}/config"),
            &format!("{base}/ivk"),
            &format!("{base}/reqs/0_0/req.req"),
            &format!("{base}/prove_runs/0_0/req.y"),
            &format!("{base}/prove_runs/0_0/req.proof"),
            cid,
            Some(&format!("{base}/prove_runs/0_0/req.tap")),
            &[],
            &[],
        );
    }
}

#[test]
fn live_e2e_adversarial_tamper_parity() {
    if !Path::new(V1_DIR).exists() || !Path::new(CP_VERIFY_BIN).exists() {
        eprintln!("Skipping live_e2e_adversarial_tamper_parity (archive or cp_verify missing)");
        return;
    }
    let tmp_dir = PathBuf::from(
        "/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/fp_verify_rs/tamper_live",
    );
    fs::create_dir_all(&tmp_dir).expect("create tamper scratch dir");

    let cfg = format!("{V1_DIR}/config");
    let ivk = format!("{V1_DIR}/ivk");
    let req = format!("{V1_DIR}/cast_in/wmdp_sandbag_steered.req");
    let y_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.y");
    let proof_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.proof");
    let tap_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.tap");
    let taps = v1_taps();
    let steers = v1_steers();

    // (1) Omit -allow-non-zk -> NO (both)
    assert_both_no(
        "tamper 1: omit -allow-non-zk",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(V1_CID),
        false,
        Some(&tap_orig),
        &taps,
        &steers,
    );

    // (2) Wrong -id -> NO (both)
    let bad_cid = "0000000000000000000000000000000000000000000000000000000000000000";
    assert_both_no(
        "tamper 2: wrong -id",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(bad_cid),
        true,
        Some(&tap_orig),
        &taps,
        &steers,
    );

    // (3) Flip 1 byte in .proof -> NO (both)
    let proof_bad = tmp_dir.join("bad.proof");
    let mut pb = fs::read(&proof_orig).expect("read proof");
    let mid = pb.len() / 2;
    pb[mid] ^= 0x01;
    fs::write(&proof_bad, &pb).expect("write bad proof");
    assert_both_no(
        "tamper 3: 1-byte flip .proof",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        proof_bad.to_str().unwrap(),
        Some(V1_CID),
        true,
        Some(&tap_orig),
        &taps,
        &steers,
    );

    // (4) Flip 1 byte in .tap -> NO (both)
    let tap_bad = tmp_dir.join("bad.tap");
    let mut tb = fs::read(&tap_orig).expect("read tap");
    let tmid = tb.len() / 2;
    tb[tmid] ^= 0x01;
    fs::write(&tap_bad, &tb).expect("write bad tap");
    assert_both_no(
        "tamper 4: 1-byte flip .tap",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(V1_CID),
        true,
        Some(tap_bad.to_str().unwrap()),
        &taps,
        &steers,
    );

    // (5a) Omit .steer spec -> NO (both)
    assert_both_no(
        "tamper 5a: omit .steer",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(V1_CID),
        true,
        Some(&tap_orig),
        &taps,
        &[],
    );

    // (5b) Swap .steer spec -> NO (both)
    let swapped_steers = vec![format!("{V1_DIR}/steers/steer_caa_honesty.steer")];
    assert_both_no(
        "tamper 5b: swap .steer",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(V1_CID),
        true,
        Some(&tap_orig),
        &taps,
        &swapped_steers,
    );

    // (6) Swap a .tapbasis spec -> NO (both)
    let mut swapped_taps = taps.clone();
    swapped_taps.swap(0, 1);
    assert_both_no(
        "tamper 6: swap .tapbasis",
        &cfg,
        &ivk,
        &req,
        &y_orig,
        &proof_orig,
        Some(V1_CID),
        true,
        Some(&tap_orig),
        &swapped_taps,
        &steers,
    );

    // (7) Tamper .y output token -> NO (both)
    let y_bad = tmp_dir.join("bad.y");
    let mut yb = fs::read(&y_orig).expect("read y");
    assert_eq!(yb.len(), 4);
    let y_val = u32::from_le_bytes([yb[0], yb[1], yb[2], yb[3]]);
    let y_tampered = if y_val == 0 { 1u32 } else { y_val - 1 };
    yb.copy_from_slice(&y_tampered.to_le_bytes());
    fs::write(&y_bad, &yb).expect("write bad y");
    assert_both_no(
        "tamper 7: tamper .y token",
        &cfg,
        &ivk,
        &req,
        y_bad.to_str().unwrap(),
        &proof_orig,
        Some(V1_CID),
        true,
        Some(&tap_orig),
        &taps,
        &steers,
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

fn copy_config_dir(src: &str, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir cfg");
    for name in ["policy.txt", "layout.txt", "KL.bin"] {
        let s = Path::new(src).join(name);
        if s.exists() {
            fs::copy(&s, dst.join(name)).expect("copy cfg file");
        }
    }
}

#[test]
fn live_e2e_phase4d_audit_poc_parity() {
    let cfg = format!("{V1_DIR}/config");
    let ivk = format!("{V1_DIR}/ivk");
    let req = format!("{V1_DIR}/cast_in/wmdp_sandbag_steered.req");
    let y_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.y");
    let proof_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.proof");
    let tap_orig = format!("{V1_DIR}/cast_out/wmdp_sandbag_steered.tap");
    let taps = v1_taps();
    let steers = v1_steers();

    let tmp_dir = std::env::temp_dir().join(format!(
        "fp_verify_rs_phase4d_poc_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    // 1. CRIT-1 live PoC: mutate table_data 18874368 -> 1048576 -> rejected at ConfigureFailed (NOT KeyVerifyFailed!)
    {
        let cdir = tmp_dir.join("cfg_crit1");
        copy_config_dir(&cfg, &cdir);
        let pol = fs::read_to_string(cdir.join("policy.txt")).unwrap();
        let mutated = pol.replace("18874368", "1048576");
        assert_ne!(pol, mutated);
        fs::write(cdir.join("policy.txt"), mutated).unwrap();
        let rs_args = build_args(
            cdir.to_str().unwrap(),
            &ivk,
            &req,
            &y_orig,
            &proof_orig,
            Some(V1_CID),
            true,
            Some(&tap_orig),
            &taps,
            &steers,
            &["--serial"],
        );
        let cpp_args = build_args(
            cdir.to_str().unwrap(),
            &ivk,
            &req,
            &y_orig,
            &proof_orig,
            Some(V1_CID),
            true,
            Some(&tap_orig),
            &taps,
            &steers,
            &["-q"],
        );
        let rs = run_bin(&fp_cli_bin(), &rs_args);
        let cpp = run_bin(Path::new(CP_VERIFY_BIN), &cpp_args);
        assert_eq!(cpp.exit_code, 1);
        assert_eq!(rs.exit_code, 1);
        assert!(
            rs.stdout.contains("ConfigureFailed"),
            "CRIT-1 PoC MUST fail at ConfigureFailed (lin_fault), got: {}",
            rs.stdout
        );
    }

    // 2. HIGH-1 live PoC: dh 128 -> dh 2000000000 -> clean rc=1 (NEVER SIGABRT / OOM!)
    {
        let cdir = tmp_dir.join("cfg_high1");
        copy_config_dir(&cfg, &cdir);
        let pol = fs::read_to_string(cdir.join("policy.txt")).unwrap();
        let mutated = pol.replace("\ndh 128\n", "\ndh 2000000000\n");
        assert_ne!(pol, mutated);
        fs::write(cdir.join("policy.txt"), mutated).unwrap();
        let rs_args = build_args(
            cdir.to_str().unwrap(),
            &ivk,
            &req,
            &y_orig,
            &proof_orig,
            Some(V1_CID),
            true,
            Some(&tap_orig),
            &taps,
            &steers,
            &["--serial"],
        );
        let cpp_args = build_args(
            cdir.to_str().unwrap(),
            &ivk,
            &req,
            &y_orig,
            &proof_orig,
            Some(V1_CID),
            true,
            Some(&tap_orig),
            &taps,
            &steers,
            &["-q"],
        );
        let rs = run_bin(&fp_cli_bin(), &rs_args);
        let cpp = run_bin(Path::new(CP_VERIFY_BIN), &cpp_args);
        assert_eq!(cpp.exit_code, 1);
        assert_eq!(rs.exit_code, 1, "HIGH-1 PoC must exit cleanly with 1, got {}", rs.exit_code);
        assert!(rs.stdout.contains("NO:"));
    }

    // 3. HIGH-2 live PoC: omitting -id OR -bits 64 -> NOT-A-VERIFICATION (exit 14) matching C++; -bits 256 -> NO (exit 1)
    {
        let rs_no_id = run_bin(
            &fp_cli_bin(),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                None,
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["--serial"],
            ),
        );
        let cpp_no_id = run_bin(
            Path::new(CP_VERIFY_BIN),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                None,
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["-q"],
            ),
        );
        assert_eq!(cpp_no_id.exit_code, 14);
        assert_eq!(rs_no_id.exit_code, 14, "omitted -id must exit 14, got stdout={}", rs_no_id.stdout);
        assert!(rs_no_id.stdout.contains("NOT-A-VERIFICATION"));

        let rs_bits64 = run_bin(
            &fp_cli_bin(),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["--serial", "-bits", "64"],
            ),
        );
        let cpp_bits64 = run_bin(
            Path::new(CP_VERIFY_BIN),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["-q", "-bits", "64"],
            ),
        );
        assert_eq!(cpp_bits64.exit_code, 14);
        assert_eq!(rs_bits64.exit_code, 14);
        assert!(rs_bits64.stdout.contains("NOT-A-VERIFICATION"));

        let rs_bits256 = run_bin(
            &fp_cli_bin(),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["--serial", "-bits", "256"],
            ),
        );
        let cpp_bits256 = run_bin(
            Path::new(CP_VERIFY_BIN),
            &build_args(
                &cfg,
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["-q", "-bits", "256"],
            ),
        );
        assert_eq!(cpp_bits256.exit_code, 1);
        assert_eq!(rs_bits256.exit_code, 1);
        assert!(rs_bits256.stdout.contains("security-bits"));
    }

    // 4. HIGH-3 live PoC: wb_qk 13 -> 14 -> rejected at InvalidConfig (before key verify)
    {
        let cdir = tmp_dir.join("cfg_high3");
        copy_config_dir(&cfg, &cdir);
        let pol = fs::read_to_string(cdir.join("policy.txt")).unwrap();
        let mutated = pol.replace("\nwb_qk 13\n", "\nwb_qk 14\n");
        assert_ne!(pol, mutated);
        fs::write(cdir.join("policy.txt"), mutated).unwrap();
        let rs = run_bin(
            &fp_cli_bin(),
            &build_args(
                cdir.to_str().unwrap(),
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["--serial"],
            ),
        );
        let cpp = run_bin(
            Path::new(CP_VERIFY_BIN),
            &build_args(
                cdir.to_str().unwrap(),
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["-q"],
            ),
        );
        assert_eq!(cpp.exit_code, 1);
        assert_eq!(rs.exit_code, 1);
        assert!(
            rs.stdout.contains("InvalidConfig"),
            "HIGH-3 PoC MUST fail at InvalidConfig, got: {}",
            rs.stdout
        );
    }

    // 5. HIGH-6 live PoC: layout.txt life = 99 -> rejected at ConfigureFailed (before key verify)
    {
        let cdir = tmp_dir.join("cfg_high6");
        copy_config_dir(&cfg, &cdir);
        let lay = fs::read_to_string(cdir.join("layout.txt")).unwrap();
        let mutated = lay.replacen("\n1 1 2 B 4 1\n", "\n1 1 2 B 4 99\n", 1);
        assert_ne!(lay, mutated, "expected `1 1 2 B 4 1` in layout.txt");
        fs::write(cdir.join("layout.txt"), mutated).unwrap();
        let rs = run_bin(
            &fp_cli_bin(),
            &build_args(
                cdir.to_str().unwrap(),
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["--serial"],
            ),
        );
        let cpp = run_bin(
            Path::new(CP_VERIFY_BIN),
            &build_args(
                cdir.to_str().unwrap(),
                &ivk,
                &req,
                &y_orig,
                &proof_orig,
                Some(V1_CID),
                true,
                Some(&tap_orig),
                &taps,
                &steers,
                &["-q"],
            ),
        );
        assert_eq!(cpp.exit_code, 1);
        assert_eq!(rs.exit_code, 1);
        assert!(
            rs.stdout.contains("ConfigureFailed") || rs.stdout.contains("SegmentPlanFailed"),
            "HIGH-6 PoC MUST fail at configure, got: {}",
            rs.stdout
        );
    }

    // 6. Live trailing bytes, truncations, and in-range LSB mutations across all file types
    {
        // 6a. Proof +1 trailing byte & -1 truncated byte
        let p_trail = tmp_dir.join("proof_trail.proof");
        let mut pb = fs::read(&proof_orig).unwrap();
        pb.push(0x00);
        fs::write(&p_trail, &pb).unwrap();
        assert_both_no(
            "poc 6a: proof +1 trailing byte",
            &cfg, &ivk, &req, &y_orig, p_trail.to_str().unwrap(),
            Some(V1_CID), true, Some(&tap_orig), &taps, &steers,
        );

        let p_trunc = tmp_dir.join("proof_trunc.proof");
        let pb2 = fs::read(&proof_orig).unwrap();
        fs::write(&p_trunc, &pb2[..pb2.len() - 1]).unwrap();
        assert_both_no(
            "poc 6b: proof -1 byte",
            &cfg, &ivk, &req, &y_orig, p_trunc.to_str().unwrap(),
            Some(V1_CID), true, Some(&tap_orig), &taps, &steers,
        );

        // 6c. .tap +1 trailing byte & in-range LSB flip
        let tap_trail = tmp_dir.join("tap_trail.tap");
        let mut tb = fs::read(&tap_orig).unwrap();
        tb.push(0x00);
        fs::write(&tap_trail, &tb).unwrap();
        assert_both_no(
            "poc 6c: tap +1 trailing byte",
            &cfg, &ivk, &req, &y_orig, &proof_orig,
            Some(V1_CID), true, Some(tap_trail.to_str().unwrap()), &taps, &steers,
        );

        let tap_lsb = tmp_dir.join("tap_lsb.tap");
        let mut tb2 = fs::read(&tap_orig).unwrap();
        let last = tb2.len() - 8;
        tb2[last] ^= 0x01;
        fs::write(&tap_lsb, &tb2).unwrap();
        assert_both_no(
            "poc 6d: tap LSB flip",
            &cfg, &ivk, &req, &y_orig, &proof_orig,
            Some(V1_CID), true, Some(tap_lsb.to_str().unwrap()), &taps, &steers,
        );

        // 6e. .steer alpha LSB flip (offset 20..24) & last u coord LSB flip
        let steer_lsb = tmp_dir.join("steer_lsb.steer");
        let mut sb = fs::read(&steers[0]).unwrap();
        let slen = sb.len();
        sb[slen - 4] ^= 0x01;
        fs::write(&steer_lsb, &sb).unwrap();
        let mut s_mut = steers.clone();
        s_mut[0] = steer_lsb.to_str().unwrap().to_string();
        assert_both_no(
            "poc 6e: steer u LSB flip",
            &cfg, &ivk, &req, &y_orig, &proof_orig,
            Some(V1_CID), true, Some(&tap_orig), &taps, &s_mut,
        );

        // 6f. .req +4 trailing bytes & .y +4 trailing bytes
        let req_trail = tmp_dir.join("req_trail.req");
        let mut rb = fs::read(&req).unwrap();
        rb.extend_from_slice(&[0u8; 4]);
        fs::write(&req_trail, &rb).unwrap();
        assert_both_no(
            "poc 6f: req +4 trailing bytes",
            &cfg, &ivk, req_trail.to_str().unwrap(), &y_orig, &proof_orig,
            Some(V1_CID), true, Some(&tap_orig), &taps, &steers,
        );

        let y_trail = tmp_dir.join("y_trail.y");
        let mut yb = fs::read(&y_orig).unwrap();
        yb.extend_from_slice(&[0u8; 4]);
        fs::write(&y_trail, &yb).unwrap();
        assert_both_no(
            "poc 6g: y +4 trailing bytes",
            &cfg, &ivk, &req, y_trail.to_str().unwrap(), &proof_orig,
            Some(V1_CID), true, Some(&tap_orig), &taps, &steers,
        );

        // 6h. key.bin +1 trailing byte
        let ivk_trail = tmp_dir.join("ivk_trail");
        fs::create_dir_all(&ivk_trail).unwrap();
        let mut kb = fs::read(Path::new(&ivk).join("key.bin")).unwrap();
        kb.push(0x00);
        fs::write(ivk_trail.join("key.bin"), &kb).unwrap();
        assert_both_no(
            "poc 6h: key.bin +1 trailing byte",
            &cfg, ivk_trail.to_str().unwrap(), &req, &y_orig, &proof_orig,
            Some(V1_CID), true, Some(&tap_orig), &taps, &steers,
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}
