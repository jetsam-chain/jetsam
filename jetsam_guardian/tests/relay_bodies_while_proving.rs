// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! BODYFIX (the public network, 2026-12-06: blocks 64145, 64148 and 64172): a node serves the body of a block for the
//! last 8 blocks only (`RECENT_BLOCK_RETENTION_DEPTH`; a deposit block's for 14 days, `getDepositBlock`). While
//! `jg-relay` waited for a proof (up to `[prover] timeout_secs`, a point's or a claim's) it read nothing: a block that
//! came meanwhile and left that window was MISSING at the step after the proof (`ALERT MISSING_DEPOSIT_BODY`), then
//! every point stopped below it (`NO_SUBMISSION MissingBody`) until an operator stopped the relayer to settle it.
//!
//! The real `jg-relay` against fake nodes that serve the last 8 bodies only (blocks above F of a coinbase whose
//! header counts three outputs created: no header proves them free of deposits) and a fake L1 on the loopback (the
//! private rehearsal's domain, its clearnet), its prover a command whose first proof takes 15 s while a block comes
//! every second: every block that came during the proof is read and archived while the proof runs (the prover finds
//! it in the archive index before it answers), none is missing after it, and no MISSING_DEPOSIT_BODY is alerted.

#[path = "common/quorum_fake.rs"]
mod quorum_fake;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use jetsam_chain::block::{compute_tx_root, Block};
use jetsam_chain::block_header::BlockHeader;
use jetsam_guardian::chain::{Chain, HeaderInfo};
use jetsam_guardian::checkpoint::{genesis_checkpoint, Checkpoint};
use jetsam_guardian::l1::{selector, TOPIC_CHECKPOINT_ACCEPTED};
use jetsam_guardian::{relayer, testkit, u256};
use jetsam_poseidon2b::primitives::Address;
use jetsam_tx::{output_bitmap_bit, Transaction, TxBody, TxInput, TxOutput, TX_INPUTS, TX_OUTPUTS};

const BRIDGE: &str = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
/// The endpoint's account (anvil's published TEST account 1, never a real key).
const FROM: &str = "0x70997970C51812dc3A010C7d01b50e0d17dc79C8";
/// A node serves a body for the last this many blocks (the nodes' own constant).
const SERVED: u64 = jetsam_chain::consensus::params::RECENT_BLOCK_RETENTION_DEPTH;
/// The first proof takes this long; a block comes every second meanwhile.
const PROOF_SECS: u64 = 15;

type Answer = Arc<dyn Fn(&str, &Value) -> Value + Send + Sync>;

/// One HTTP JSON-RPC request read from `s`.
fn read_rpc<S: Read>(s: &mut S) -> Option<Value> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = s.read(&mut buf).ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&raw[..i]).to_ascii_lowercase();
            let len: usize = head.lines().find_map(|l| l.strip_prefix("content-length:"))?.trim().parse().ok()?;
            while raw.len() < i + 4 + len {
                let n = s.read(&mut buf).ok()?;
                if n == 0 {
                    return None;
                }
                raw.extend_from_slice(&buf[..n]);
            }
            return serde_json::from_slice(&raw[i + 4..i + 4 + len]).ok();
        }
    }
}

/// `answer` is `{"result": …}` or `{"error": …}`.
fn write_rpc<S: Write>(s: &mut S, answer: Value) {
    let body = match answer.get("error") {
        Some(e) => json!({"jsonrpc": "2.0", "id": 1, "error": e}),
        None => json!({"jsonrpc": "2.0", "id": 1, "result": answer["result"]}),
    }
    .to_string();
    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
}

/// A fake JSON-RPC endpoint on 127.0.0.1: its port.
fn serve(answer: Answer) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut s) = conn else { continue };
            let answer = answer.clone();
            std::thread::spawn(move || {
                let Some(req) = read_rpc(&mut s) else { return };
                let method = req["method"].as_str().unwrap_or_default().to_string();
                write_rpc(&mut s, answer(&method, &req["params"]));
            });
        }
    });
    port
}

/// The nodes' chain and the bytes of its blocks above F, shared: it grows while the relayer runs.
struct World {
    chain: Chain,
    bodies: HashMap<u64, Vec<u8>>,
}

/// A block on the tip of `w` dated `ts`: one coinbase, its header counting three outputs created (no header proves it
/// free of deposits: unread, it is MISSING, as the public network's blocks that carry other outputs), its bytes kept.
fn add_block(w: &mut World, ts: u64) {
    let (prev, height) = (w.chain.tip_id(), w.chain.tip_height() + 1);
    let alloc_counter = w.chain.header_at(height - 1).unwrap().alloc_counter + 3;
    let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
    outputs[0] = TxOutput { slot_index: 15_000_000, amount: 1, owner: Address([9u8; 32]) };
    let coinbase = Transaction::new(TxBody {
        epoch_anchor: prev,
        fee: 0,
        input_owner: Address([0u8; 32]),
        inputs: [TxInput::dummy(); TX_INPUTS],
        outputs,
        validity_bitmap: output_bitmap_bit(0),
        is_coinbase: true,
    });
    let transactions = vec![coinbase];
    let header = BlockHeader {
        prev_block_hash: prev,
        state_root: [3u8; 32],
        tx_root: compute_tx_root(&transactions),
        timestamp: ts,
        height,
        miner_address: Address([7u8; 32]),
        nonce: 0,
        difficulty_target: testkit::target_bits(20),
        log_slots: 16,
        active_slot_count: height,
        alloc_counter,
    };
    let block = Block { header, transactions, client_objects: Vec::new(), destination: None };
    w.chain.extend(HeaderInfo::from_header(&block.header)).unwrap();
    w.bodies.insert(height, block.to_bytes());
}

/// A fake node of `w`: its chain, and the body of a block of its last [`SERVED`] only (none of these blocks holds a
/// deposit: the long retention keeps none of them).
fn node(w: Arc<Mutex<World>>) -> u16 {
    serve(Arc::new(move |method, params| {
        let w = w.lock().unwrap();
        let h = params[0].as_u64().unwrap_or(u64::MAX);
        let tip = w.chain.tip_height();
        match method {
            // D171, D176: a node of this build
            "jetsam_getActivations" => json!({"result": jetsam_guardian::activations::this_build()}),
            "jetsam_blockCount" => json!({"result": tip}),
            "jetsam_getBlockHash" => json!({"result": w.chain.id_at(h).map(hex::encode)}),
            "jetsam_getHeaderByHeight" => json!({"result": w.chain.header_at(h).map(|x| x.raw_hex())}),
            "jetsam_getBlock" | "jetsam_getDepositBlock" => json!({"result": w.bodies.get(&h).filter(|_| h + SERVED > tip).map(hex::encode)}),
            _ => json!({"error": {"code": -32601, "message": "not in this fake"}}),
        }
    }))
}

fn w64(x: u64) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[24..].copy_from_slice(&x.to_be_bytes());
    out
}

fn word_hex(words: &[[u8; 32]]) -> String {
    format!("0x{}", hex::encode(words.concat()))
}

fn hexsel(sig: &str) -> String {
    format!("0x{}", hex::encode(selector(sig)))
}

/// The fake L1 of a contract whose tip and final point are its genesis `g` (accepted at `accepted_at`, in L1 block 1):
/// L1 block n dated `t_base + n`, up to the host's clock. Nothing is sent: the relayer's transaction is refused at its
/// estimate (its step then ends in an error, as a send that fails).
fn l1(g: Checkpoint, accepted_at: u64, t_base: u64) -> u16 {
    let (genesis_id, anchor_base, tip, tip_block, tip_locked, final_id, node_of) =
        (hexsel("genesisId()"), hexsel("anchorBase()"), hexsel("tip()"), hexsel("tipBlockId()"), hexsel("tipLockedBlockId()"), hexsel("finalId()"), hexsel("nodeOf(bytes32)"));
    let mn5_max_elapsed = hexsel("MN5_MAX_ELAPSED()");
    let mut data: Vec<[u8; 32]> = g.words().to_vec();
    data.extend_from_slice(&[w64(0), w64(12 * 32), w64(0)]);
    let id = format!("0x{}", hex::encode(g.id()));
    let log = json!({"address": BRIDGE, "blockNumber": "0x1", "topics": [TOPIC_CHECKPOINT_ACCEPTED, id.clone(), format!("0x{}", "00".repeat(32))], "data": word_hex(&data)});
    serve(Arc::new(move |method, params| {
        let head = jetsam_guardian::now_unix() - t_base;
        match method {
            "eth_chainId" => json!({"result": "0x7a69"}),
            "eth_blockNumber" => json!({"result": format!("0x{head:x}")}),
            "eth_getBlockByNumber" => {
                let n = match params[0].as_str() {
                    Some("latest") | Some("pending") => Some(head),
                    Some(x) => u64::from_str_radix(x.trim_start_matches("0x"), 16).ok(),
                    None => None,
                };
                match n.filter(|n| *n <= head) {
                    Some(n) => json!({"result": {"number": format!("0x{n:x}"), "timestamp": format!("0x{:x}", t_base + n), "baseFeePerGas": "0x1"}}),
                    None => json!({"result": null}),
                }
            }
            "eth_getLogs" => {
                let f = &params[0];
                let num = |k: &str| f[k].as_str().and_then(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
                let ids: Vec<String> = match &f["topics"][1] {
                    Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_lowercase)).collect(),
                    Value::String(s) => vec![s.to_lowercase()],
                    _ => Vec::new(),
                };
                let ours = num("fromBlock") <= 1 && 1 <= num("toBlock") && (ids.is_empty() || ids.contains(&id));
                json!({"result": if ours { vec![log.clone()] } else { Vec::new() }})
            }
            "eth_call" => {
                let data = params[0]["data"].as_str().unwrap_or_default().to_lowercase();
                // BRIDGE2: a bridge of before (MN-5 by the rule of before); the relayer's transaction refused at its estimate
                if params[1] == json!("pending") || data.starts_with(&mn5_max_elapsed) {
                    return json!({"error": {"code": 3, "message": "execution reverted: not in this fake"}});
                }
                let out = if data.starts_with(&genesis_id) || data.starts_with(&final_id) {
                    word_hex(&[g.id()])
                } else if data.starts_with(&anchor_base) {
                    word_hex(&[w64(g.locked_height + 1)])
                } else if data.starts_with(&tip) {
                    word_hex(&[g.id(), w64(g.height), g.cum_work, w64(g.deposit_count)])
                } else if data.starts_with(&tip_block) {
                    word_hex(&[g.tip_block_id])
                } else if data.starts_with(&tip_locked) {
                    word_hex(&[g.locked_block_id])
                } else if data.starts_with(&node_of) {
                    word_hex(&[w64(g.height), w64(g.deposit_count), w64(1), w64(accepted_at), w64(1), w64(g.locked_height)])
                } else if data.starts_with(&quorum_fake::signers_selector()) {
                    quorum_fake::signers_answer()
                } else {
                    word_hex(&[[0; 32]; 8])
                };
                json!({"result": out})
            }
            "eth_getTransactionReceipt" => json!({"result": null}),
            _ => json!({"error": {"code": -32601, "message": "not in this fake"}}),
        }
    }))
}

/// E-10: the deposit height F of this build (`VaultRules::current`), the only one jg-relay starts with.
fn built_f() -> Option<u64> {
    jetsam_chain::consensus::vault::VaultRules::current().deposits_from_height
}

/// E-10: a build without a v1.7 clock starts no jg-relay: the test returns at once there.
fn no_v1_7_clock() -> bool {
    let none = built_f().is_none();
    if none {
        eprintln!("SKIPPED: this build has no v1.7 clock, jg-relay does not start (E-10)");
    }
    none
}

/// The prover command: its first proof takes [`PROOF_SECS`], and before it answers it copies the archive index the
/// relayer kept meanwhile (`index-at-proof-end.json`); the next ones take a second.
fn prover(dir: &Path) -> String {
    let p = dir.join("prover");
    let (d, index) = (dir.display(), dir.join("state/archive/index.json"));
    let body = format!(
        "#!/bin/sh\nif [ ! -e {d}/started ]; then\n  date +%s > {d}/started\n  sleep {PROOF_SECS}\n  cp {} {d}/index-at-proof-end.json\n  date +%s > {d}/ended\nelse\n  sleep 1\nfi\nprintf PROOF > \"$2\"\n",
        index.display()
    );
    std::fs::write(&p, body).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
    p.to_string_lossy().into_owned()
}

/// A `relay.toml` of the private rehearsal (its clearnet: the loopback), the endpoint's account, the prover command
/// [`prover`], under a fresh directory.
fn relay_dir(l1_port: u16, nodes: &[u16], f: u64) -> (tempfile::TempDir, PathBuf) {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().to_path_buf();
    let nodes: String = nodes.iter().enumerate().map(|(i, p)| format!("[[nodes]]\nname = \"n{i}\"\nrpc = \"http://127.0.0.1:{p}\"\n")).collect();
    let text = format!(
        "network = \"{}\"\nl1_chain_id = 31337\nl1_bridge = \"{BRIDGE}\"\nl1_rpc = \"http://127.0.0.1:{l1_port}\"\ndeposits_from_height = {f}\n\
         state_dir = \"{}\"\npublish_dir = \"{}\"\npoll_secs = 1\ncadence_secs = 2\nmin_nodes = 2\nfrom_address = \"{FROM}\"\n{nodes}\
         [egress]\nmode = \"clearnet\"\n[prover]\nmode = \"command\"\ncommand = [\"{}\", \"{{input}}\", \"{{proof}}\", \"{{public_values}}\"]\n\
         timeout_secs = 120\nnative_check = false\n",
        hex::encode(testkit::genesis().id),
        dir.join("state").display(),
        dir.join("publish").display(),
        prover(&dir),
    );
    // v1.7.4 G2: five fake co-signers, the bridge's signers()
    let text = format!("{text}{}", quorum_fake::spawn_cosigners());
    std::fs::write(dir.join("relay.toml"), text).unwrap();
    (root, dir)
}

fn spawn(dir: &Path) -> Child {
    let log = std::fs::File::create(dir.join("relay.log")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_jg-relay")).arg("--config").arg(dir.join("relay.toml")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(log).spawn().unwrap()
}

/// SIGTERM to this child's PID, then wait (SIGKILL to the same PID after 30 s).
fn stop(mut child: Child) {
    // SAFETY: a signal to the PID of a child we spawned and have not reaped.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
    let end = Instant::now() + Duration::from_secs(30);
    while Instant::now() < end {
        if child.try_wait().unwrap().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn wait_for(secs: u64, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < end {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

/// An archive index (`index.json`): height → what is known of its body (`Read`, `Missing`, …).
fn index(path: &Path) -> Option<HashMap<u64, String>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    Some(v.as_object()?.iter().filter_map(|(h, b)| Some((h.parse().ok()?, b.as_object()?.keys().next()?.clone()))).collect())
}

/// The heights of `range` whose body `idx` does not hold as read.
fn not_read(idx: &HashMap<u64, String>, range: std::ops::RangeInclusive<u64>) -> Vec<(u64, String)> {
    range.filter_map(|h| match idx.get(&h).map(String::as_str) {
        Some("Read") => None,
        other => Some((h, other.unwrap_or("absent").to_string())),
    })
    .collect()
}

#[test]
fn bodyfix_every_block_that_comes_during_a_slow_proof_is_archived_while_it_runs() {
    if no_v1_7_clock() {
        return;
    }
    let f = built_f().unwrap();
    let now = jetsam_guardian::now_unix();
    // the chain: synthetic headers up to F, 2 s apart, then 6 blocks with bytes, the newest dated now; the bridge
    // genesis locked 10 blocks below F
    let tip0 = f + 6;
    let mut chain = Chain::from_genesis(testkit::genesis());
    for h in 1..=f {
        let id = chain.tip_id();
        chain.extend(testkit::header(id, h, now - 2 * (tip0 - h), testkit::target_bits(20), 1)).unwrap();
    }
    let mut w = World { chain, bodies: HashMap::new() };
    for h in f + 1..=tip0 {
        add_block(&mut w, now - 2 * (tip0 - h));
    }
    let gl = f - 10;
    let g = genesis_checkpoint(gl, w.chain.id_at(gl).unwrap(), u256::to_be(&w.chain.work_at(gl).unwrap()), w.chain.headers_digest(gl).unwrap());
    // M-13: the relayer starts from this chain as kept at a last run (not F headers read one by one)
    let kept = relayer::chain_to_bytes(&w.chain);
    let world = Arc::new(Mutex::new(w));
    let (n0, n1) = (node(world.clone()), node(world.clone()));
    let (_root, dir) = relay_dir(l1(g, now - 9, now - 100), &[n0, n1], f);
    std::fs::DirBuilder::new().mode(0o700).create(dir.join("state")).unwrap();
    std::fs::write(dir.join("state/chain.bin"), kept).unwrap();
    let relay = spawn(&dir);
    // a block every second from the first proof's start on
    let started = wait_for(300, || dir.join("started").exists());
    let h_start = world.lock().unwrap().chain.tip_height();
    let run = Arc::new(AtomicBool::new(true));
    {
        let (world, run) = (world.clone(), run.clone());
        std::thread::spawn(move || {
            while run.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(1));
                let mut w = world.lock().unwrap();
                let ts = jetsam_guardian::now_unix().max(w.chain.header_at(w.chain.tip_height()).unwrap().timestamp + 1);
                add_block(&mut w, ts);
            }
        });
    }
    let ended = started && wait_for(PROOF_SECS + 60, || dir.join("ended").exists());
    let h_end = world.lock().unwrap().chain.tip_height();
    // the steps after the proof: every block that came during it has left the nodes' window by now
    std::thread::sleep(Duration::from_secs(SERVED + 4));
    run.store(false, Ordering::SeqCst);
    let tip = world.lock().unwrap().chain.tip_height();
    stop(relay);
    let log = std::fs::read_to_string(dir.join("relay.log")).unwrap_or_default();
    assert!(started && ended, "the first proof never started or never ended; log:\n{log}");
    assert!(h_end >= h_start + PROOF_SECS / 2, "blocks during the proof: {h_start} → {h_end}");
    // while the proof ran: the blocks that came during it, read and archived (the prover saw them)
    let during = index(&dir.join("index-at-proof-end.json"));
    let upto = h_start + PROOF_SECS / 3;
    let unread_during = during.as_ref().map(|i| not_read(i, f + 1..=upto));
    assert_eq!(
        unread_during,
        Some(Vec::new()),
        "the blocks {} ..= {upto} (the proof ran from {h_start} to {h_end}) were not in the archive index while the proof ran; log:\n{log}",
        f + 1
    );
    // after it: every block up to the proof's end read, none missing, nothing alerted
    let after = index(&dir.join("state/archive/index.json")).unwrap_or_default();
    assert!(tip >= h_end + SERVED, "the blocks of the proof have left the nodes' window: tip {tip}, proof's end {h_end}");
    assert_eq!(not_read(&after, f + 1..=h_end), Vec::new(), "blocks of the proof not read; log:\n{log}");
    assert!(!log.contains("MISSING_DEPOSIT_BODY"), "{log}");
}
