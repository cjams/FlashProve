//! Minimal auditable CLI shim for `fp-verify-rs` (full end-to-end verifier).
//!
//! All parsing, cryptographic hashing, parameter validation, commitment-ID derivation,
//! and end-to-end proof verification are performed inside the pure-safe, `#![no_std]`,
//! Aeneas-lifted `fp-core` crate.
//! This binary only handles CLI flag parsing, bounded TOCTOU-safe regular-file reading,
//! and deterministic IEEE-754 `PublicTables` construction (whose digests are checked inside `fp-core`).
//!
//! Supported invocations:
//! - `fp-cli <config_dir> <ivk_dir> <req> <y> <proof> [-id <hex64>] [-allow-non-zk] [-mi-tap-coords <tap>] [-mi-tap <spec>]... [-mi-steer <spec>]... [--serial] [--threads <N>]`
//! - `fp-cli -plan id <config_dir> <key.bin> [-id <hex64>]`
//! - `fp-cli -plan key <config_dir> <key.bin> [-id <hex64>]`
//! - `fp-cli [--serial] [--threads N] [--allow-non-zk] [--version]`

#![forbid(unsafe_code)]

mod tables;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::process;

use fp_core::chain::SERVED_VERSION;
use fp_core::key_stage::{parse_key_stage_frame, read_proof_head};
use fp_core::layers::model::MiRawInputs;
use fp_core::layers::verify::{verify_proof_pure, ProofInputs};
use fp_core::params::{
    digest_from_hex_bytes, parse_parameters, Configured, MAX_KL_BYTES, MAX_LAYOUT_BYTES,
    MAX_POLICY_BYTES,
};
use fp_core::plan::build_key_table_plan;
use fp_core::reader::SliceReader;

/// Hard caps on untrusted file reads (protects against OOM DoS).
pub const MAX_KEY_PLAN_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_PROOF_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_REQ_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_Y_BYTES: u64 = 1024;
pub const MAX_MI_FILE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Status,
    PlanId {
        config_dir: String,
        key_path: String,
        expected_id: Option<String>,
    },
    PlanKey {
        config_dir: String,
        key_path: String,
        expected_id: Option<String>,
    },
    Verify {
        config_dir: String,
        ivk_dir: String,
        req_path: String,
        y_path: String,
        proof_path: String,
        expected_id: Option<String>,
        mi_tap_coords: Option<String>,
        mi_tap_specs: Vec<String>,
        mi_steer_specs: Vec<String>,
    },
}

/// Minimum cryptographic security target for a full `YES` verification (`BAR` in `vf_common.h`).
pub const SECURITY_BAR_BITS: u32 = 128;
pub const MAX_ASKED_BITS: u32 = 1_000_000;
/// Exit code matching C++ `cp_verify.cpp` (`NOT_A_VERIFICATION_STATUS = 14`).
pub const EXIT_NOT_A_VERIFICATION: i32 = 14;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOpts {
    pub serial: bool,
    pub threads: usize,
    pub allow_non_zk: bool,
    pub quiet: bool,
    pub min_bits: u32,
    pub show_version: bool,
    pub command: Command,
}

impl Default for CliOpts {
    fn default() -> Self {
        CliOpts {
            serial: false,
            threads: 1,
            allow_non_zk: false,
            quiet: false,
            min_bits: SECURITY_BAR_BITS,
            show_version: false,
            command: Command::Status,
        }
    }
}

pub fn parse_args(args: &[String]) -> Result<CliOpts, String> {
    let mut opts = CliOpts::default();
    let mut expected_id: Option<String> = None;
    let mut mi_tap_coords: Option<String> = None;
    let mut mi_tap_specs: Vec<String> = Vec::new();
    let mut mi_steer_specs: Vec<String> = Vec::new();
    let mut positionals: Vec<String> = Vec::new();
    let mut command_seen = false;
    let mut threads_seen = false;
    let mut id_seen = false;
    let mut bits_seen = false;
    let mut tap_coords_seen = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--serial" => {
                opts.serial = true;
                opts.threads = 1;
            }
            "--threads" | "-j" => {
                if threads_seen {
                    return Err("duplicate --threads/-j option".to_string());
                }
                i += 1;
                if i >= args.len() {
                    return Err("missing value for --threads/-j".to_string());
                }
                let n: usize = args[i]
                    .parse()
                    .map_err(|_| "invalid --threads/-j value".to_string())?;
                if n == 0 || n > 256 {
                    return Err("--threads/-j must be between 1 and 256".to_string());
                }
                threads_seen = true;
                opts.threads = n;
                if n > 1 {
                    opts.serial = false;
                }
            }
            "--allow-non-zk" | "-allow-non-zk" => {
                opts.allow_non_zk = true;
            }
            "-q" | "--quiet" => {
                opts.quiet = true;
            }
            "-bits" | "--bits" => {
                if bits_seen {
                    return Err("duplicate -bits option".to_string());
                }
                i += 1;
                if i >= args.len() {
                    return Err("missing value for -bits".to_string());
                }
                let b: u32 = args[i]
                    .parse()
                    .map_err(|_| "invalid -bits value".to_string())?;
                if b > MAX_ASKED_BITS {
                    return Err("-bits must be between 0 and 1000000".to_string());
                }
                bits_seen = true;
                opts.min_bits = b;
            }
            "-id" | "--id" => {
                if id_seen {
                    return Err("duplicate -id option".to_string());
                }
                i += 1;
                if i >= args.len() {
                    return Err("missing value for -id".to_string());
                }
                id_seen = true;
                expected_id = Some(args[i].clone());
            }
            "-mi-tap-coords" | "--mi-tap-coords" => {
                if tap_coords_seen {
                    return Err("duplicate -mi-tap-coords option".to_string());
                }
                i += 1;
                if i >= args.len() {
                    return Err("missing value for -mi-tap-coords".to_string());
                }
                tap_coords_seen = true;
                mi_tap_coords = Some(args[i].clone());
            }
            "-mi-tap" | "--mi-tap" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value for -mi-tap".to_string());
                }
                mi_tap_specs.push(args[i].clone());
            }
            "-mi-steer" | "--mi-steer" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing value for -mi-steer".to_string());
                }
                mi_steer_specs.push(args[i].clone());
            }
            "--version" | "-V" => {
                opts.show_version = true;
            }
            "-plan" | "--plan" => {
                if command_seen || !positionals.is_empty() {
                    return Err("duplicate or conflicting -plan option".to_string());
                }
                i += 1;
                if i >= args.len() {
                    return Err("-plan requires a subcommand (id or key)".to_string());
                }
                let sub = args[i].as_str();
                if sub == "id" {
                    if i + 2 >= args.len() {
                        return Err("-plan id requires <config_dir> <key.bin>".to_string());
                    }
                    let config_dir = args[i + 1].clone();
                    let key_path = args[i + 2].clone();
                    i += 2;
                    command_seen = true;
                    opts.command = Command::PlanId {
                        config_dir,
                        key_path,
                        expected_id: None,
                    };
                } else if sub == "key" {
                    if i + 2 >= args.len() {
                        return Err("-plan key requires <config_dir> <key.bin>".to_string());
                    }
                    let config_dir = args[i + 1].clone();
                    let key_path = args[i + 2].clone();
                    i += 2;
                    command_seen = true;
                    opts.command = Command::PlanKey {
                        config_dir,
                        key_path,
                        expected_id: None,
                    };
                } else {
                    return Err("unsupported -plan mode (expected id or key)".to_string());
                }
            }
            "--help" | "-h" => {
                println!(
                    "fp-cli (format version 0x{:08x})\n\
                     Usage:\n\
                       fp-cli <config_dir> <ivk_dir> <req> <y> <proof> [-id <hex64>] [-allow-non-zk]\n\
                              [-mi-tap-coords <tap>] [-mi-tap <spec>]... [-mi-steer <spec>]... [--serial] [--threads N]\n\
                       fp-cli -plan id <config_dir> <key.bin> [-id <hex64>]\n\
                       fp-cli -plan key <config_dir> <key.bin> [-id <hex64>]\n\
                       fp-cli [--serial] [--threads N] [--allow-non-zk] [--version]",
                    SERVED_VERSION
                );
                process::exit(0);
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unrecognized option at position {}", i));
            }
            arg => {
                if command_seen {
                    return Err(format!("unexpected positional argument at position {}", i));
                }
                positionals.push(arg.to_string());
            }
        }
        i += 1;
    }

    if !command_seen && !positionals.is_empty() {
        if positionals.len() != 5 {
            return Err(format!(
                "verification requires 5 positional arguments (<config_dir> <ivk_dir> <req> <y> <proof>), got {}",
                positionals.len()
            ));
        }
        opts.command = Command::Verify {
            config_dir: positionals[0].clone(),
            ivk_dir: positionals[1].clone(),
            req_path: positionals[2].clone(),
            y_path: positionals[3].clone(),
            proof_path: positionals[4].clone(),
            expected_id: None,
            mi_tap_coords: None,
            mi_tap_specs: Vec::new(),
            mi_steer_specs: Vec::new(),
        };
    }

    match opts.command {
        Command::PlanId {
            expected_id: ref mut slot,
            ..
        }
        | Command::PlanKey {
            expected_id: ref mut slot,
            ..
        } => {
            if mi_tap_coords.is_some() || !mi_tap_specs.is_empty() || !mi_steer_specs.is_empty() {
                return Err("MI flags are only valid in full verification mode".to_string());
            }
            *slot = expected_id;
        }
        Command::Verify {
            expected_id: ref mut id_slot,
            mi_tap_coords: ref mut tc_slot,
            mi_tap_specs: ref mut ts_slot,
            mi_steer_specs: ref mut ss_slot,
            ..
        } => {
            *id_slot = expected_id;
            *tc_slot = mi_tap_coords;
            *ts_slot = mi_tap_specs;
            *ss_slot = mi_steer_specs;
        }
        Command::Status => {
            if expected_id.is_some()
                || mi_tap_coords.is_some()
                || !mi_tap_specs.is_empty()
                || !mi_steer_specs.is_empty()
            {
                return Err("-id / MI flags require a verification or -plan command".to_string());
            }
        }
    }
    Ok(opts)
}

/// Pre-open `stat` + post-open `fstat` (`file.metadata()`) + bounded `take(max_bytes + 1)` read.
/// Never echoes untrusted filesystem paths to stdout (matching `vf_common.h:301`).
fn read_regular_file_capped(
    path: &Path,
    role: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, (i32, String)> {
    let pre = fs::metadata(path)
        .map_err(|_| (2, format!("input-unreadable-{}: cannot be read", role)))?;
    if !pre.is_file() {
        return Err((
            2,
            format!("input-unreadable-{}: not a regular file", role),
        ));
    }
    let file = fs::File::open(path)
        .map_err(|_| (2, format!("input-unreadable-{}: cannot be read", role)))?;
    let meta = file
        .metadata()
        .map_err(|_| (2, format!("input-unreadable-{}: cannot be read", role)))?;
    if !meta.is_file() {
        return Err((
            2,
            format!("input-unreadable-{}: not a regular file", role),
        ));
    }
    if meta.len() > max_bytes {
        return Err((1, format!("NO: FileTooLarge ({})", role)));
    }
    let mut buf = Vec::new();
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .map_err(|_| (2, format!("input-unreadable-{}: read failed", role)))?;
    if (buf.len() as u64) > max_bytes {
        return Err((1, format!("NO: FileTooLarge ({})", role)));
    }
    Ok(buf)
}

/// Read `policy.txt`, `KL.bin`, and `layout.txt` using `symlink_metadata` (`lstat`) so broken
/// symlinks for `layout.txt` fail closed with exit 2 (matching `vf_input_files.h:44`).
fn load_config_dir(dir: &str) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), (i32, String)> {
    let base = Path::new(dir);
    let pol = read_regular_file_capped(&base.join("policy.txt"), "policy", MAX_POLICY_BYTES as u64)?;
    let kl = read_regular_file_capped(&base.join("KL.bin"), "KL", MAX_KL_BYTES as u64)?;
    let lay_path = base.join("layout.txt");
    let layout = match fs::symlink_metadata(&lay_path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(_) => {
            return Err((
                2,
                "input-unreadable-layout: cannot be read".to_string(),
            ));
        }
        Ok(_) => read_regular_file_capped(&lay_path, "layout", MAX_LAYOUT_BYTES as u64)?,
    };
    Ok((pol, layout, kl))
}

fn hex_bytes_to_string(hex: &[u8; 64]) -> String {
    String::from_utf8_lossy(hex).into_owned()
}

pub fn run_plan_id(
    config_dir: &str,
    key_path: &str,
    expected_id: Option<&str>,
    allow_non_zk: bool,
    print_summary: bool,
    quiet: bool,
) -> i32 {
    let exp_digest = match expected_id {
        Some(hex) => match digest_from_hex_bytes(hex.as_bytes()) {
            Some(d) => Some(d),
            None => {
                eprintln!("-id requires 64 hex digits");
                return 2;
            }
        },
        None => None,
    };
    let (pol, layout, kl) = match load_config_dir(config_dir) {
        Ok(files) => files,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };
    let key_bytes = match read_regular_file_capped(Path::new(key_path), "key", MAX_KEY_PLAN_BYTES) {
        Ok(b) => b,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };
    let cfg = match Configured::from_files(&pol, &layout, &kl) {
        Ok(c) => c,
        Err(e) => {
            println!("NO: {:?}", e);
            return 1;
        }
    };
    if !cfg.has_layout || cfg.layout_groups == 0 || cfg.layout_blocks == 0 {
        println!("NO: plan-layout");
        return 1;
    }
    let frame = match parse_key_stage_frame(&cfg, &key_bytes, exp_digest, allow_non_zk, false) {
        Ok(f) => f,
        Err(e) => {
            println!("NO: {:?}", e);
            return 1;
        }
    };
    let h_par = hex_bytes_to_string(&cfg.h_par_hex());
    let cid = hex_bytes_to_string(&frame.commitment_id_hex());
    if !quiet {
        println!("h_par={}", h_par);
    }
    println!("commitment ID: {}", cid);
    if print_summary && !quiet {
        let plan = build_key_table_plan(&cfg);
        println!(
            "plan: sec={} non_zk={} anchor_only={} table_rows={} table_prefix_bytes={} work_pos={}/{}/{} mi_tap={} mi_steer={} mi_bank={} mi_jspace={}",
            plan.sec_bits,
            plan.non_zk,
            plan.anchor_only_supported,
            plan.table_rows,
            plan.table_prefix_bytes,
            plan.work_positions[0],
            plan.work_positions[1],
            plan.work_positions[2],
            cfg.model.mi_tap,
            cfg.model.mi_steer,
            cfg.model.mi_bank,
            cfg.model.mi_jspace,
        );
    }
    println!("PLAN ONLY: no proof was checked");
    4
}

#[allow(clippy::too_many_arguments)]
pub fn run_verify(
    config_dir: &str,
    ivk_dir: &str,
    req_path: &str,
    y_path: &str,
    proof_path: &str,
    expected_id: Option<&str>,
    allow_non_zk: bool,
    min_bits: u32,
    mi_tap_coords: Option<&str>,
    mi_tap_specs: &[String],
    mi_steer_specs: &[String],
) -> i32 {
    let exp_digest = match expected_id {
        Some(hex) => match digest_from_hex_bytes(hex.as_bytes()) {
            Some(d) => Some(d),
            None => {
                eprintln!("-id requires 64 hex digits");
                return 2;
            }
        },
        None => None,
    };

    let (pol, layout, kl) = match load_config_dir(config_dir) {
        Ok(files) => files,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };

    let params = match parse_parameters(&pol) {
        Ok(p) => p,
        Err(e) => {
            println!("NO: InvalidConfig ({:?})", e);
            return 1;
        }
    };
    if params.sec < min_bits {
        println!("NO: security-bits");
        return 1;
    }
    if params.non_zk && !allow_non_zk {
        println!("NO: NonZkNotAllowed");
        return 1;
    }

    let ivk_base = Path::new(ivk_dir);
    let key_bytes = match read_regular_file_capped(
        &ivk_base.join("key.bin"),
        "key",
        MAX_KEY_PLAN_BYTES,
    ) {
        Ok(b) => b,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };
    let req_bytes = match read_regular_file_capped(Path::new(req_path), "request", MAX_REQ_BYTES) {
        Ok(b) => b,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };
    let y_bytes = match read_regular_file_capped(Path::new(y_path), "y", MAX_Y_BYTES) {
        Ok(b) => b,
        Err((code, msg)) => {
            println!("{}", msg);
            return code;
        }
    };
    let proof_bytes =
        match read_regular_file_capped(Path::new(proof_path), "proof", MAX_PROOF_BYTES) {
            Ok(b) => b,
            Err((code, msg)) => {
                println!("{}", msg);
                return code;
            }
        };

    // Read entry number from proof header (cp_verify.cpp:3747)
    let entry = {
        let mut pr = SliceReader::new(&proof_bytes);
        match read_proof_head(&mut pr) {
            Ok(k) => k,
            Err(e) => {
                println!("NO: ProofHeaderFailed ({:?})", e);
                return 1;
            }
        }
    };

    // Load ivk/leaf/<entry>.bin or fall back to anchor-only when non_zk && entry == 0
    let leaf_path = ivk_base.join("leaf").join(format!("{}.bin", entry));
    let entry_bytes: Option<Vec<u8>> = match fs::symlink_metadata(&leaf_path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if params.non_zk && entry == 0 {
                None
            } else {
                println!("NO: cp-entry-missing");
                return 1;
            }
        }
        Err(_) => {
            println!("NO: cp-entry-missing");
            return 1;
        }
        Ok(_) => match read_regular_file_capped(&leaf_path, "entry", MAX_KEY_PLAN_BYTES) {
            Ok(b) => Some(b),
            Err((code, msg)) => {
                println!("{}", msg);
                return code;
            }
        },
    };

    // Load optional MI files (TOCTOU-safe capped reads)
    let mut mi_in = MiRawInputs::empty();
    if let Some(tc_path) = mi_tap_coords {
        match read_regular_file_capped(Path::new(tc_path), "mi-tap-coords", MAX_MI_FILE_BYTES) {
            Ok(b) => {
                mi_in.tap_coords_bytes = b;
                mi_in.has_tap_coords = true;
            }
            Err((code, msg)) => {
                println!("{}", msg);
                return code;
            }
        }
    }
    for sp in mi_tap_specs {
        match read_regular_file_capped(Path::new(sp), "mi-tap", MAX_MI_FILE_BYTES) {
            Ok(b) => mi_in.tap_basis_bytes.push(b),
            Err((code, msg)) => {
                println!("{}", msg);
                return code;
            }
        }
    }
    for sp in mi_steer_specs {
        match read_regular_file_capped(Path::new(sp), "mi-steer", MAX_MI_FILE_BYTES) {
            Ok(b) => mi_in.steer_spec_bytes.push(b),
            Err((code, msg)) => {
                println!("{}", msg);
                return code;
            }
        }
    }

    let pub_tables = match tables::build_public_tables_from_policy(&pol) {
        Ok(t) => t,
        Err(msg) => {
            println!("NO: PublicTablesFailed ({})", msg);
            return 1;
        }
    };

    let inputs = ProofInputs {
        policy_bytes: &pol,
        layout_bytes: &layout,
        kl_bytes: &kl,
        key_bytes: &key_bytes,
        entry_bytes: entry_bytes.as_deref(),
        req_bytes: &req_bytes,
        y_bytes: &y_bytes,
        proof_bytes: &proof_bytes,
        tables: &pub_tables,
        mi_in: &mi_in,
        expected_id: exp_digest,
        allow_non_zk,
        entry,
    };

    let full_verification = exp_digest.is_some() && min_bits >= SECURITY_BAR_BITS;
    match verify_proof_pure(inputs) {
        Ok(_res) => {
            if full_verification {
                println!("YES");
                0
            } else {
                println!("NOT-A-VERIFICATION");
                EXIT_NOT_A_VERIFICATION
            }
        }
        Err(e) => {
            println!("NO: {:?}", e);
            1
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("fp-cli error: {}", msg);
            process::exit(2);
        }
    };
    let ver_bytes = SERVED_VERSION.to_le_bytes();
    let ver_str = std::str::from_utf8(&ver_bytes).unwrap_or("????");
    if opts.show_version {
        println!("fp-cli 0.1.0 (format {})", ver_str);
        return;
    }
    match opts.command {
        Command::Status => {
            if !opts.quiet {
                println!(
                    "fp-cli ready (format {}, serial={}, threads={}, allow_non_zk={}, min_bits={})",
                    ver_str, opts.serial, opts.threads, opts.allow_non_zk, opts.min_bits
                );
            }
        }
        Command::PlanId {
            ref config_dir,
            ref key_path,
            ref expected_id,
        } => {
            let code = run_plan_id(
                config_dir,
                key_path,
                expected_id.as_deref(),
                opts.allow_non_zk,
                false,
                opts.quiet,
            );
            process::exit(code);
        }
        Command::PlanKey {
            ref config_dir,
            ref key_path,
            ref expected_id,
        } => {
            let code = run_plan_id(
                config_dir,
                key_path,
                expected_id.as_deref(),
                opts.allow_non_zk,
                true,
                opts.quiet,
            );
            process::exit(code);
        }
        Command::Verify {
            ref config_dir,
            ref ivk_dir,
            ref req_path,
            ref y_path,
            ref proof_path,
            ref expected_id,
            ref mi_tap_coords,
            ref mi_tap_specs,
            ref mi_steer_specs,
        } => {
            let code = run_verify(
                config_dir,
                ivk_dir,
                req_path,
                y_path,
                proof_path,
                expected_id.as_deref(),
                opts.allow_non_zk,
                opts.min_bits,
                mi_tap_coords.as_deref(),
                mi_tap_specs,
                mi_steer_specs,
            );
            process::exit(code);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn cli_flag_parsing() {
        let o1 = parse_args(&svec(&["fp-cli", "--serial", "--allow-non-zk"])).unwrap();
        assert!(o1.serial && o1.threads == 1 && o1.allow_non_zk);
        let o2 = parse_args(&svec(&["fp-cli", "--threads", "8"])).unwrap();
        assert!(!o2.serial && o2.threads == 8 && !o2.allow_non_zk);
        let o3 = parse_args(&svec(&["fp-cli", "-plan", "id", "/tmp/cfg", "/tmp/key.bin"])).unwrap();
        assert_eq!(
            o3.command,
            Command::PlanId {
                config_dir: "/tmp/cfg".to_string(),
                key_path: "/tmp/key.bin".to_string(),
                expected_id: None,
            }
        );
        let o4 = parse_args(&svec(&[
            "fp-cli",
            "-plan",
            "key",
            "/tmp/cfg",
            "/tmp/key.bin",
            "-id",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ]))
        .unwrap();
        assert_eq!(
            o4.command,
            Command::PlanKey {
                config_dir: "/tmp/cfg".to_string(),
                key_path: "/tmp/key.bin".to_string(),
                expected_id: Some(
                    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string()
                ),
            }
        );
        let o5 = parse_args(&svec(&[
            "fp-cli",
            "cfg",
            "ivk",
            "req.req",
            "req.y",
            "req.proof",
            "-allow-non-zk",
            "-mi-tap-coords",
            "req.tap",
            "-mi-tap",
            "a.tapbasis",
            "-mi-steer",
            "s.steer",
            "--serial",
        ]))
        .unwrap();
        assert!(o5.allow_non_zk && o5.serial);
        assert_eq!(
            o5.command,
            Command::Verify {
                config_dir: "cfg".to_string(),
                ivk_dir: "ivk".to_string(),
                req_path: "req.req".to_string(),
                y_path: "req.y".to_string(),
                proof_path: "req.proof".to_string(),
                expected_id: None,
                mi_tap_coords: Some("req.tap".to_string()),
                mi_tap_specs: vec!["a.tapbasis".to_string()],
                mi_steer_specs: vec!["s.steer".to_string()],
            }
        );
        // Reject invalid / duplicate flags & stray -id on status
        assert!(parse_args(&svec(&["fp-cli", "--threads", "0"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "--threads", "2", "--threads", "4"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "--unknown"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "-plan", "id", "/tmp/cfg"])).is_err());
        assert!(parse_args(&svec(&[
            "fp-cli", "-plan", "id", "a", "b", "-plan", "key", "c", "d"
        ]))
        .is_err());
        assert!(parse_args(&svec(&[
            "fp-cli", "-plan", "id", "a", "b", "-id", "aa", "-id", "bb"
        ]))
        .is_err());
        assert!(parse_args(&svec(&["fp-cli", "-id", "aa"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "cfg", "ivk", "req"])).is_err());
        // HIGH-2: -bits flag parsing & bounds
        let ob1 = parse_args(&svec(&["fp-cli", "-bits", "64"])).unwrap();
        assert_eq!(ob1.min_bits, 64);
        let ob2 = parse_args(&svec(&["fp-cli", "-bits", "256", "-q"])).unwrap();
        assert_eq!(ob2.min_bits, 256);
        assert!(ob2.quiet);
        assert!(parse_args(&svec(&["fp-cli", "-bits", "1000001"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "-bits", "128", "-bits", "128"])).is_err());
        assert!(parse_args(&svec(&["fp-cli", "-bits"])).is_err());
    }
}
