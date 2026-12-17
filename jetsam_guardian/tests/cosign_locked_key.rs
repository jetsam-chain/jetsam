// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4 (cosign_only, the operator's decision (c)): a co-signer locks its key and its signing thread's stack alone,
//! never the whole process (`mlockall`): `VmLck` at least one page, below 1 MiB. Its own process (this file), so that
//! no other test's lock is counted.

use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};

use jetsam_guardian::cosign::{self, Cosigner, LockedSigner};
use jetsam_guardian::harden;

const SECRET: &str = "ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";

fn key_file(dir: &std::path::Path) -> std::path::PathBuf {
    let p = dir.join("cosign.key");
    std::fs::write(&p, SECRET).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
    p
}

#[test]
fn a_cosigner_locks_its_key_and_its_signing_stack_alone() {
    let h = harden::harden_key_pages_only();
    assert!(h.dumpable_off && h.core_off, "core dumps and ptrace off as E-2: {h:?}");
    assert!(h.memory_locked.is_err(), "no mlockall");
    assert_eq!(harden::locked_bytes(), Some(0), "nothing locked before the key");
    let dir = tempfile::tempdir().unwrap();
    let signer = LockedSigner::spawn(&key_file(dir.path())).unwrap();
    let locked = harden::locked_bytes().unwrap();
    assert!(locked >= cosign::SIGNER_STACK_BYTES as u64 + 4096, "the stack and the key's page: {locked}");
    assert!(locked < 1 << 20, "no mlockall: {locked} bytes locked");
    let d = [0x5au8; 32];
    let sig = signer.sign_digest(&d).unwrap();
    assert_eq!(cosign::signer_of(&d, &sig).unwrap(), signer.address());
    drop(signer);
}

fn relay_toml(dir: &std::path::Path, cosign: bool) -> std::path::PathBuf {
    let mainnet = hex::encode(jetsam_guardian::MAINNET_NETWORK);
    let key = key_file(dir);
    let tail = if cosign {
        // F3: off the rehearsal a co-signer holds its collector's token
        let token = dir.join("collector.token");
        std::fs::write(&token, "0123456789abcdef0123456789abcdef-test-token\n").unwrap();
        std::fs::set_permissions(&token, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        format!(
            "[prover]\nmode = \"none\"\n[cosign]\nonly = true\nlisten = \"127.0.0.1:0\"\nkey_file = {:?}\nauth_token_file = {:?}\n",
            key.display().to_string(),
            token.display().to_string()
        )
    } else {
        "[prover]\nmode = \"command\"\ncommand = [\"/bin/false\"]\n".to_string()
    };
    let text = format!(
        "network = \"{mainnet}\"\nl1_chain_id = 8453\nl1_bridge = \"0x1111111111111111111111111111111111111111\"\n\
         l1_rpc = \"http://127.0.0.1:1\"\nl1_from_block = 1\ndeposits_from_height = 62880\nstate_dir = {:?}\n\
         publish_dir = {:?}\nmin_nodes = {}\nalert_command = [\"/bin/true\"]\n{tail}\
         [[nodes]]\nname = \"own\"\nrpc = \"http://127.0.0.1:1\"\n{}",
        dir.join("state").display().to_string(),
        dir.join("pub").display().to_string(),
        if cosign { 1 } else { 2 },
        if cosign { "" } else { "[[nodes]]\nname = \"b\"\nrpc = \"http://127.0.0.1:2\"\n" }
    );
    let p = dir.join("relay.toml");
    std::fs::write(&p, text).unwrap();
    p
}

fn run(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_jg-relay")).args(args).stdin(Stdio::null()).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The binary: `jg-relay cosign` hardens without mlockall, reads its key into locked pages before any socket (then
/// stops here at the unreachable L1), takes no flag around the lock, and the two modes never cross.
#[test]
fn jg_relay_cosign_locks_only_its_key_before_any_socket_and_takes_no_way_around_it() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = relay_toml(dir.path(), true);
    let cfg = cfg.to_str().unwrap();
    let (code, log) = run(&["cosign", "--config", cfg]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("memory NOT locked (not requested: cosign_only locks its key's pages only)"), "{log}");
    let n: u64 = log
        .split("COSIGN_ONLY: key and signing stack locked alone, VmLck ")
        .nth(1)
        .and_then(|r| r.split(' ').next())
        .and_then(|x| x.parse().ok())
        .unwrap_or_else(|| panic!("no VmLck line: {log}"));
    assert!((4096..1 << 20).contains(&n), "VmLck {n}: {log}");
    // no way around the lock
    let (code, log) = run(&["cosign", "--config", cfg, harden::ALLOW_UNLOCKED_MEMORY]);
    assert_ne!(code, Some(0));
    assert!(log.contains("is refused"), "{log}");
    // a [cosign] configuration never runs as a relayer that submits, and `cosign` needs one
    let (code, log) = run(&["--config", cfg]);
    assert_ne!(code, Some(0));
    assert!(log.contains("runs as `jg-relay cosign"), "{log}");
    let other = tempfile::tempdir().unwrap();
    let plain = relay_toml(other.path(), false);
    let (code, log) = run(&["cosign", "--config", plain.to_str().unwrap()]);
    assert_ne!(code, Some(0));
    assert!(log.contains("needs a [cosign] section"), "{log}");
}
