//! Live cryptographic verification test of real Llama-3-8B `ivk/key.bin` files
//! against `fp-core`'s pure-safe `configure_key_and_entry` + `verify_key_file`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use fp_core::configure::configure_key_and_entry;
use fp_core::layers::key_verify::{verify_key_file, KeyVerifyError};
use fp_core::layers::weights::{WsLay, WsShape};
use fp_core::params::{
    configuration_digest, digest_hex_bytes, parse_model_policy, parse_parameters,
};

fn verify_live_key_dir(dir: &str) {
    let base = Path::new(dir);
    if !base.exists() {
        eprintln!("Skipping missing archive {dir}");
        return;
    }
    let pol = fs::read(base.join("config/policy.txt")).expect("read policy.txt");
    let lay = fs::read(base.join("config/layout.txt")).expect("read layout.txt");
    let kl = fs::read(base.join("config/KL.bin")).expect("read KL.bin");
    let key_bytes = fs::read(base.join("ivk/key.bin")).expect("read key.bin");

    let par = parse_parameters(&pol).expect("parse_parameters");
    let mp = parse_model_policy(&pol, &par).expect("parse_model_policy");
    let conf_dig = configuration_digest(&pol, &lay, &kl).expect("configuration_digest");

    let ws_shape = WsShape::from_model_policy(&mp);
    let ws_lay = WsLay::build(&ws_shape, par.block_log).expect("WsLay::build");
    let wf_shape = ws_lay.to_wf_shape(par.block_log).expect("to_wf_shape");

    let t0 = Instant::now();
    let cfg = configure_key_and_entry(&par, conf_dig, wf_shape).expect("configure_key_and_entry");
    let t_cfg = t0.elapsed();
    let total_rounds = cfg.key_one_time.rounds.len()
        + cfg.key_shared.rounds.len()
        + cfg.key_second.rounds.len();
    assert_eq!(total_rounds, 3948);

    // 1. Fail-closed gate: omitting allow_non_zk must fail on non_zk key
    if par.non_zk {
        let err = verify_key_file(&cfg, &key_bytes, None, false)
            .expect_err("non_zk key must fail without allow_non_zk");
        assert_eq!(err, KeyVerifyError::NonZkNotAllowed);
    }

    // 2. Full cryptographic verification of all 3 chains + LinBinding + Merkle openings
    let t1 = Instant::now();
    let verified = verify_key_file(&cfg, &key_bytes, None, true).expect("verify_key_file YES");
    let t_ver = t1.elapsed();
    let id_hex = std::str::from_utf8(&digest_hex_bytes(verified.commitment_id))
        .unwrap()
        .to_string();
    eprintln!(
        "[{dir}] key.bin VERIFIED YES! id={id_hex} cfg={:.3}s verify={:.3}s",
        t_cfg.as_secs_f64(),
        t_ver.as_secs_f64()
    );

    // 3. Re-verify with matching expected_id -> YES
    let verified2 = verify_key_file(&cfg, &key_bytes, Some(verified.commitment_id), true)
        .expect("matching expected_id YES");
    assert!(verified2.commitment_id.eq_digest(&verified.commitment_id));

    // 4. Wrong expected_id -> CommitmentIdMismatch
    let mut bad_id = verified.commitment_id;
    bad_id.w[0] ^= 1;
    let err_id = verify_key_file(&cfg, &key_bytes, Some(bad_id), true)
        .expect_err("wrong id must fail");
    assert_eq!(err_id, KeyVerifyError::CommitmentIdMismatch);

    // 5. Flip 1 byte near the middle of key.bin -> must reject
    let mut tampered = key_bytes.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    assert!(
        verify_key_file(&cfg, &tampered, None, true).is_err(),
        "1-byte tampered key.bin must fail"
    );

    // 6. Trailing garbage byte -> must reject
    let mut extra = key_bytes.clone();
    extra.push(0x00);
    assert!(
        verify_key_file(&cfg, &extra, None, true).is_err(),
        "trailing byte on key.bin must fail"
    );
}

#[test]
fn live_verify_llama3_key_files() {
    verify_live_key_dir("/home/cjams/llama3-8b-run/starklens_scale256");
    verify_live_key_dir("/home/cjams/llama3-8b-run/starklens_v1");
}
