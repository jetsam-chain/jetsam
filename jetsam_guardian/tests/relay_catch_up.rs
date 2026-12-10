// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! C1-a, C1-b (the 41 h outage of the public network, 07-08/12/2026: after hours without a point, every point asked
//! for every block since the last one, 798 and more, a proof longer than the relayer waits, given up and asked again
//! larger, for ever). The real `jg-relay` (`JG_RELAY_BIN`, else this build's) against two fake nodes and the REAL
//! contract on a local L1: `CATCHUP_L1` (anvil, chain 31 337, a block every second) and `CATCHUP_BRIDGE` (the bridge
//! deployed by `RehearsalDeploy` from the public network's contract source, its TEST mock verifier, not initialized
//! yet); without them: SKIPPED.
//!
//! The genesis is installed by the genesis key (anvil's TEST account 3); then an outage: the L1 clock moves 40 h and
//! the chain 800 blocks (a deposit among them). Without `max_new_headers` the relayer asks one proof of the 800 blocks.
//! The L1 state put back as it was, with `max_new_headers = 120` it catches up alone: at most 120 new blocks a point,
//! a point as soon as the last one is accepted (its cadence, 6 600 s of the L1 clock, never comes by itself during the
//! test), every point accepted by the contract, the deposit block listed by the point that locks it, and no point once
//! it is back within 120 blocks of the chain's tip, until the L1 clock is moved by a cadence: the last blocks then.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use jetsam_chain::block::{compute_tx_root, Block};
use jetsam_chain::block_header::BlockHeader;
use jetsam_guardian::chain::{Chain, HeaderInfo};
use jetsam_guardian::checkpoint::genesis_checkpoint;
use jetsam_guardian::l1::{self, L1};
use jetsam_guardian::l1tx::{FeePolicy, HotKey, Sender};
use jetsam_guardian::{relayer, testkit, u256};
use jetsam_poseidon2b::primitives::Address;
use jetsam_tx::{output_bitmap_bit, Transaction, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT, PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS};

/// The relayer's account: anvil's published TEST account 1, unlocked by the endpoint (never a real key).
const RELAYER: &str = "0x70997970C51812dc3A010C7d01b50e0d17dc79C8";
/// The genesis key: anvil's published TEST account 3 (`RehearsalDeploy`'s `REH_GENESIS_KEY` 0x90F7…b906).
const GENESIS_KEY: &str = "0x7c852118294e51e653712a81e05800f419141751be58f605c371e15141b007a6";
/// The outage: this many new blocks, 180 s apart, while no point is accepted.
const BEHIND: u64 = 800;
/// `[prover] max_new_headers` of the study (≈ 39 min of proof on the home RTX 3060).
const N_MAX: u64 = 120;
/// The deposit block, above the genesis's L (read at the relayer's first step: the first 64 blocks above F).
const DEPOSIT_ABOVE_GL: u64 = 50;
const DEPOSIT: u64 = 7_000_000;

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

/// The nodes' chain and the bytes of its deposit block.
struct World {
    chain: Chain,
    bodies: HashMap<u64, Vec<u8>>,
}

/// A fake node of `w`: its chain, the body of its deposit block (long retention), no other body (the other blocks above
/// F created one output each, their coinbase's: their headers prove them free of deposits).
fn node(w: Arc<Mutex<World>>) -> u16 {
    serve(Arc::new(move |method, params| {
        let w = w.lock().unwrap();
        let h = params[0].as_u64().unwrap_or(u64::MAX);
        match method {
            "jetsam_getActivations" => json!({"result": jetsam_guardian::activations::this_build()}),
            "jetsam_blockCount" => json!({"result": w.chain.tip_height()}),
            "jetsam_getBlockHash" => json!({"result": w.chain.id_at(h).map(hex::encode)}),
            "jetsam_getHeaderByHeight" => json!({"result": w.chain.header_at(h).map(|x| x.raw_hex())}),
            "jetsam_getBlock" | "jetsam_getDepositBlock" => json!({"result": w.bodies.get(&h).map(hex::encode)}),
            _ => json!({"error": {"code": -32601, "message": "not in this fake"}}),
        }
    }))
}

/// The header of the block on the tip of `c` dated `ts`, committing to `tx_root`, `outputs` outputs created.
fn next_header(c: &Chain, ts: u64, tx_root: [u8; 32], outputs: u64) -> BlockHeader {
    let h = c.tip_height() + 1;
    BlockHeader {
        prev_block_hash: c.tip_id(),
        state_root: [1; 32],
        tx_root,
        timestamp: ts,
        height: h,
        miner_address: Address([7; 32]),
        nonce: 0,
        difficulty_target: testkit::target_bits(20),
        log_slots: 16,
        active_slot_count: h,
        alloc_counter: c.header_at(h - 1).unwrap().alloc_counter + outputs,
    }
}

/// A true deposit block on the tip of `c` dated `ts`: its coinbase, then one page from a payer of `amount` µJTM to the
/// vault with the marker naming the recipient 0xa1…a1 (three outputs created); its bytes.
fn deposit_block(c: &Chain, ts: u64, amount: u64) -> Block {
    use jetsam_chain::consensus::vault::{deposit_marker, VAULT_ADDRESS};
    let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
    outputs[0] = TxOutput { slot_index: 15_000_000, amount: 1, owner: Address([9; 32]) };
    let coinbase = Transaction::new(TxBody {
        epoch_anchor: c.tip_id(),
        fee: 0,
        input_owner: Address([0; 32]),
        inputs: [TxInput::dummy(); TX_INPUTS],
        outputs,
        validity_bitmap: output_bitmap_bit(0),
        is_coinbase: true,
    });
    let mut inputs = [TxInput::dummy(); TX_INPUTS];
    inputs[0] = TxInput { slot_index: 100, amount: amount + 47_200, creation_id: 1 };
    let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
    outputs[0] = TxOutput { slot_index: 101, amount, owner: VAULT_ADDRESS };
    outputs[1] = TxOutput { slot_index: 102, amount: 0, owner: deposit_marker(&[0xa1; 20]) };
    let page = Transaction::new(TxBody {
        epoch_anchor: [7; 32],
        fee: 47_200,
        input_owner: Address([0x51; 32]),
        inputs,
        outputs,
        validity_bitmap: 1 | PAGED_SPEND_START_BIT | output_bitmap_bit(0) | output_bitmap_bit(1) | PAGED_SPEND_END_BIT,
        is_coinbase: false,
    });
    let transactions = vec![coinbase, page];
    let header = next_header(c, ts, compute_tx_root(&transactions), 3);
    Block { header, transactions, client_objects: Vec::new(), destination: None }
}

/// E-10: the deposit height F of this build (`VaultRules::current`), the only one jg-relay starts with.
fn built_f() -> Option<u64> {
    jetsam_chain::consensus::vault::VaultRules::current().deposits_from_height
}

fn word(data: &[u8], i: usize) -> [u8; 32] {
    data[32 * i..32 * i + 32].try_into().unwrap()
}

fn word_u64(data: &[u8], i: usize) -> u64 {
    u64::from_be_bytes(word(data, i)[24..].try_into().unwrap())
}

fn view(l1: &L1, to: &str, sig: &str) -> Vec<u8> {
    l1.call(to, &l1::selector(sig)).unwrap()
}

/// The contract's tip: (id, height, deposit count).
fn tip(l1: &L1, bridge: &str) -> ([u8; 32], u64, u64) {
    let t = view(l1, bridge, "tip()");
    (word(&t, 0), word_u64(&t, 1), word_u64(&t, 3))
}

fn hex_u64(v: &Value) -> u64 {
    u64::from_str_radix(v.as_str().unwrap_or_default().trim_start_matches("0x"), 16).unwrap()
}

/// The relayer's directory: a `relay.toml` of the private rehearsal (its clearnet: the loopback), the endpoint's
/// account, simulated proofs, the cadence at its longest (6 600 s of the L1 clock), and the chain kept as at a last run.
fn relay_dir(root: &Path, name: &str, l1: &str, bridge: &str, nodes: &[u16], f: u64, chain: &Chain, extra: &str) -> PathBuf {
    let dir = root.join(name);
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir.join("state")).unwrap();
    let nodes: String = nodes.iter().enumerate().map(|(i, p)| format!("[[nodes]]\nname = \"n{i}\"\nrpc = \"http://127.0.0.1:{p}\"\n")).collect();
    let text = format!(
        "network = \"{}\"\nl1_chain_id = 31337\nl1_bridge = \"{bridge}\"\nl1_rpc = \"{l1}\"\ndeposits_from_height = {f}\n\
         state_dir = \"{}\"\npublish_dir = \"{}\"\npoll_secs = 1\ncadence_secs = 6600\nmin_nodes = 2\nfrom_address = \"{RELAYER}\"\n{nodes}\
         [egress]\nmode = \"clearnet\"\n[prover]\nmode = \"mock\"\nnative_check = false\n{extra}",
        hex::encode(testkit::genesis().id),
        dir.join("state").display(),
        dir.join("publish").display(),
    );
    std::fs::write(dir.join("relay.toml"), text).unwrap();
    // M-13: the relayer starts from this chain as kept at a last run (not 63 000 headers read one by one)
    std::fs::write(dir.join("state/chain.bin"), relayer::chain_to_bytes(chain)).unwrap();
    dir
}

/// The relayer under test: `JG_RELAY_BIN` (a release build), else this build's.
fn spawn(dir: &Path) -> Child {
    let bin = std::env::var("JG_RELAY_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_jg-relay").to_string());
    let log = std::fs::File::create(dir.join("relay.log")).unwrap();
    Command::new(bin).arg("--config").arg(dir.join("relay.toml")).stdin(Stdio::null()).stdout(Stdio::null()).stderr(log).spawn().unwrap()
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
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

/// The relayer's `submitCheckpoint` events: (T, L, fork depth, deposits, status, L1 time).
fn submits(dir: &Path) -> Vec<(u64, u64, u64, u64, bool, u64)> {
    std::fs::read_to_string(dir.join("state/events.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|e| e["event"] == "submitCheckpoint")
        .map(|e| {
            let n = |k: &str| e[k].as_u64().unwrap_or(u64::MAX);
            (n("height"), n("locked_height"), n("fork_depth"), n("deposit_count"), e["status"] == true, n("l1_ts"))
        })
        .collect()
}

/// The contract's `CheckpointAccepted` since L1 block `from`: (T, L, fork depth, deposit blocks listed).
fn accepted(l1: &L1, bridge: &str, from: u64) -> Vec<(u64, u64, u8, Vec<u64>)> {
    let to = hex_u64(&l1.rpc("eth_blockNumber", json!([])).unwrap());
    l1.logs(bridge, json!([l1::TOPIC_CHECKPOINT_ACCEPTED]), from, to)
        .unwrap()
        .iter()
        .map(|lg| {
            let data = hex::decode(lg["data"].as_str().unwrap().trim_start_matches("0x")).unwrap();
            let (cp, depth, blocks) = l1::checkpoint_accepted(&data).unwrap();
            (cp.height, cp.locked_height, depth, blocks)
        })
        .collect()
}

#[test]
fn c1_after_an_outage_of_800_blocks_the_relayer_catches_up_alone_every_point_accepted_by_the_contract() {
    let Some(f) = built_f() else {
        eprintln!("SKIPPED: this build has no v1.7 clock, jg-relay does not start (E-10)");
        return;
    };
    let (Ok(url), Ok(bridge)) = (std::env::var("CATCHUP_L1"), std::env::var("CATCHUP_BRIDGE")) else {
        eprintln!("SKIPPED: no local L1 (CATCHUP_L1, CATCHUP_BRIDGE); deploy with REH_NETWORK=0x{} REH_F={f} REH_J ≤ {}", hex::encode(testkit::genesis().id), f - 10);
        return;
    };
    let l1 = L1::new(&url);
    assert_eq!(hex_u64(&l1.rpc("eth_chainId", json!([])).unwrap()), 31_337, "a local anvil only");
    assert_eq!(word(&view(&l1, &bridge, "genesisId()"), 0), [0u8; 32], "a bridge not initialized yet");
    assert_eq!(word_u64(&view(&l1, &bridge, "depositsFromHeight()"), 0), f, "the bridge's F is this build's");
    assert_eq!(word_u64(&view(&l1, &bridge, "MN5_MAX_ELAPSED()"), 0), relayer::MN5_MAX_ELAPSED, "the deployed bridge's MN-5 (v3-mn5)");

    // the chain up to the genesis's L, 180 s apart, its newest a minute old on the L1 clock
    let a0 = l1.now().unwrap();
    let gl = f - 10;
    let mut chain = Chain::from_genesis(testkit::genesis());
    for h in 1..=gl {
        chain.extend(testkit::header(chain.tip_id(), h, a0 - 60 - 180 * (gl - h), testkit::target_bits(20), 1)).unwrap();
    }
    // the genesis, once, by the genesis key (D73)
    let keys = tempfile::tempdir().unwrap();
    let key = HotKey::from_bytes(&jetsam_guardian::parse32(GENESIS_KEY).unwrap()).unwrap();
    let policy = FeePolicy { gas_margin_pct: 25, max_gas: 3_000_000, max_fee_per_gas: 100_000_000_000, priority_fee: None, max_priority_fee_per_gas: 100_000_000_000 };
    let g = genesis_checkpoint(gl, chain.id_at(gl).unwrap(), u256::to_be(&chain.work_at(gl).unwrap()), chain.headers_digest(gl).unwrap());
    let r = Sender::new(key, 31_337, policy, keys.path()).unwrap().send(&l1, &bridge, &l1::init_genesis_by_key(&g), "initGenesis").unwrap();
    assert!(r.status, "initGenesis");
    assert_eq!(word(&view(&l1, &bridge, "genesisId()"), 0), g.id());
    let genesis_block = r.block_number;

    // the outage: 40 h of the L1 clock and 800 blocks of the chain, the deposit block among them
    l1.rpc("evm_increaseTime", json!([BEHIND * 180])).unwrap();
    l1.rpc("evm_mine", json!([])).unwrap();
    let mut bodies = HashMap::new();
    for i in 1..=BEHIND {
        let ts = a0 - 60 + 180 * i;
        let header = if i == DEPOSIT_ABOVE_GL {
            let b = deposit_block(&chain, ts, DEPOSIT);
            bodies.insert(gl + i, b.to_bytes());
            b.header
        } else {
            let mut root = [0u8; 32];
            root[..8].copy_from_slice(&(gl + i).to_le_bytes());
            next_header(&chain, ts, root, 1)
        };
        chain.extend(HeaderInfo::from_header(&header)).unwrap();
    }
    assert_eq!(chain.tip_height(), gl + BEHIND);
    let world = Arc::new(Mutex::new(World { chain: chain.clone(), bodies }));
    let nodes = [node(world.clone()), node(world.clone())];
    // (MN-3 never stalls a bridge without a point yet: its tipBlockWork is set by the first point; the first point here
    // comes from the cadence, the genesis being 40 h old)
    eprintln!("after the outage: stalled() = {}", view(&l1, &bridge, "stalled()")[31] == 1);
    let snapshot = l1.rpc("evm_snapshot", json!([])).unwrap();
    let root = tempfile::tempdir().unwrap();

    // without max_new_headers, as before: one point of every block since the genesis
    let before = relay_dir(root.path(), "before", &url, &bridge, &nodes, f, &chain, "");
    let relay = spawn(&before);
    let one = wait_for(240, || !submits(&before).is_empty());
    stop(relay);
    let log_before = std::fs::read_to_string(before.join("relay.log")).unwrap_or_default();
    assert!(one, "no point without the bound; log:\n{log_before}");
    let first = submits(&before)[0];
    eprintln!("WITHOUT max_new_headers: the first point T={} L={} ({} new blocks in one proof), status {}", first.0, first.1, first.0 - gl, first.4);
    assert_eq!((first.0, first.4), (gl + BEHIND, true), "one point of the 800 blocks; log:\n{log_before}");

    // the L1 put back before that point; the outage's clock kept
    assert_eq!(l1.rpc("evm_revert", json!([snapshot])).unwrap(), json!(true));
    let behind_l1 = a0 + BEHIND * 180;
    let now = l1.now().unwrap();
    if now < behind_l1 {
        l1.rpc("evm_increaseTime", json!([behind_l1 - now])).unwrap();
        l1.rpc("evm_mine", json!([])).unwrap();
    }
    assert_eq!(tip(&l1, &bridge).0, g.id(), "the genesis is the contract's tip again");

    // with max_new_headers = 120: the relayer catches up alone, 120 blocks a point at most, one point as soon as the
    // last is accepted while the chain is more than 120 blocks above the contract's tip (C1-b)
    let catching: Vec<u64> = (1..).map(|k| k * N_MAX).take_while(|d| BEHIND - (d - N_MAX) > N_MAX).map(|d| gl + d).collect();
    let started = Instant::now();
    let after = relay_dir(root.path(), "after", &url, &bridge, &nodes, f, &chain, &format!("max_new_headers = {N_MAX}\n"));
    let relay = spawn(&after);
    let caught_up = wait_for(300, || tip(&l1, &bridge).1 == *catching.last().unwrap());
    let secs = started.elapsed().as_secs();
    // then within 120 blocks of the chain's tip: no point before the cadence (5 700 s of the L1 clock, never here)
    std::thread::sleep(Duration::from_secs(8));
    let during_catch_up = submits(&after);
    let tip_after_catch_up = tip(&l1, &bridge).1;
    // the cadence: the L1 clock moved by it, the last blocks (fewer than 120) come in one point
    l1.rpc("evm_increaseTime", json!([6_600])).unwrap();
    l1.rpc("evm_mine", json!([])).unwrap();
    let at_the_cadence = wait_for(120, || tip(&l1, &bridge).1 == gl + BEHIND);
    stop(relay);
    let log = std::fs::read_to_string(after.join("relay.log")).unwrap_or_default();
    let points = submits(&after);
    let (tip_id, tip_h, tip_deposits) = tip(&l1, &bridge);
    for p in &points {
        eprintln!("WITH max_new_headers = {N_MAX}: submitCheckpoint T={} L={} forkDepth={} deposits={} status {} at L1 {}", p.0, p.1, p.2, p.3, p.4, p.5);
    }
    eprintln!("caught up to T={tip_after_catch_up} in {secs} s of host time ({} points); then at the cadence: the contract's tip T={tip_h}, {tip_deposits} deposit(s), id {}", during_catch_up.len(), hex::encode(tip_id));
    assert!(caught_up, "the contract's tip is at {tip_after_catch_up}, {} expected; log:\n{log}", catching.last().unwrap());
    assert!(log.contains(&format!("max_new_headers {N_MAX}:")), "{log}");
    assert!(log.contains("CATCH_UP on") && log.contains("CATCH_UP off"), "{log}");
    assert_eq!(during_catch_up.iter().map(|p| p.0).collect::<Vec<u64>>(), catching, "120 new blocks a point while catching up; log:\n{log}");
    // a point as soon as the last one is accepted, never a cadence apart (5 700 s of the L1 clock)
    assert!(during_catch_up.windows(2).all(|w| w[1].5 - w[0].5 < 600), "{during_catch_up:?}");
    assert!(at_the_cadence, "the last blocks never came at the cadence: the contract's tip is at {tip_h}; log:\n{log}");
    let heights: Vec<u64> = points.iter().map(|p| p.0).collect();
    assert_eq!(heights, catching.iter().copied().chain([gl + BEHIND]).collect::<Vec<u64>>(), "the rest at the cadence; log:\n{log}");
    assert!(points.iter().all(|p| p.2 == 0 && p.4), "every point an extension, accepted: {points:?}");
    // the contract: every point accepted on its parent, the deposit block listed by the first one, which locks it
    let on_l1 = accepted(&l1, &bridge, genesis_block + 1);
    assert_eq!(on_l1.iter().map(|x| x.0).collect::<Vec<_>>(), heights, "{on_l1:?}");
    assert_eq!(on_l1[0].3, vec![gl + DEPOSIT_ABOVE_GL], "{on_l1:?}");
    assert!(on_l1[1..].iter().all(|x| x.3.is_empty() && x.2 == 0), "{on_l1:?}");
    assert_eq!((tip_h, tip_deposits), (gl + BEHIND, 1));
    assert!(!log.contains("ALERT NO_SUBMISSION") && !log.contains("MISSING_DEPOSIT_BODY"), "{log}");
}
