use super::*;
use crate::l1tx::HotKey;
use crate::snapshot::{leaf, verify, BRIDGE_GENESIS_TOPIC, DEADLINE_MAX_SECS, GENESIS_SUPPLY_RECORDED_TOPIC, TRANSFER_TOPIC};
use serde_json::Value;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::Mutex;

// ---------------------------------------------------------------- a Base of the old wJTM (fixtures, test keys only)

const TOKEN: [u8; 20] = [0x70; 20];
const OLD_BRIDGE: [u8; 20] = [0x52; 20];
const MINTER: [u8; 20] = [0x5d; 20];
const BRIDGE: [u8; 20] = [0x2b; 20];
const FROM: u64 = 1_000;
const G0: u64 = 2_000;
const RECORDED: u64 = 3_000;
const B: u64 = 4_000;
const FINAL: u64 = 5_000;
const PAUSED_UNTIL: u64 = 1_800_172_800;
const N_G: u64 = 7;
const TIME_B: u64 = 1_800_000_000;
const CHAIN: u64 = 8453;

/// 0x1111…11, 0x2222…22, … (40 times the same digit), as the tree rule's vectors (§16.7).
fn holder(d: u8) -> [u8; 20] {
    [d * 0x11; 20]
}

/// §16.7's amounts, in the order of its holders.
const AMOUNTS: [u128; 7] = [1_000_000_000, 2_632_393_019, 4_998_000_000, 7_000_000, 1, 123_456_789, 500_000_000];

fn hex0x(a: &[u8]) -> String {
    format!("0x{}", hex::encode(a))
}

fn word(x: u128) -> String {
    format!("0x{x:064x}")
}

fn topic(a: &[u8; 20]) -> String {
    format!("0x{}{}", "00".repeat(12), hex::encode(a))
}

fn transfer_log(block: u64, index: u64, from: [u8; 20], to: [u8; 20], value: u128) -> Value {
    json!({"address": hex0x(&TOKEN), "topics": [TRANSFER_TOPIC, topic(&from), topic(&to)], "data": word(value),
           "blockNumber": format!("0x{block:x}"), "logIndex": format!("0x{index:x}"), "removed": false})
}

fn record_log(block: u64, supply: u128, paused_until: u64) -> Value {
    json!({"address": hex0x(&MINTER), "topics": [GENESIS_SUPPLY_RECORDED_TOPIC], "data": format!("{}{:064x}", word(supply), paused_until),
           "blockNumber": format!("0x{block:x}"), "logIndex": "0x0", "removed": false})
}

fn genesis_log(block: u64) -> Value {
    json!({"address": hex0x(&BRIDGE), "topics": [BRIDGE_GENESIS_TOPIC, format!("0x{}", "ab".repeat(32))], "data": format!("0x{}", "00".repeat(96)),
           "blockNumber": format!("0x{block:x}"), "logIndex": "0x1", "removed": false})
}

/// One Base endpoint: its logs, its finalized block, the state at B, the code of some holders, the minter's
/// `claimed`; every method asked kept.
struct Base {
    finalized: u64,
    logs: Vec<(u64, Value)>,
    total_supply: u128,
    paused_until: u64,
    code: BTreeMap<[u8; 20], &'static str>,
    claimed: BTreeSet<[u8; 20]>,
    /// eth_call answered with this revert (a custom error's selector), as an endpoint says it.
    revert: Option<&'static str>,
    /// The new bridge's `signers()` and `QUORUM()` (read at B).
    bridge_signers: Vec<[u8; 20]>,
    quorum: u128,
    /// N-13: the new bridge's `snapshotter()`, its minter; every eth_call's target and selector kept.
    snapshotter: [u8; 20],
    calls: Mutex<Vec<String>>,
    asked: Mutex<Vec<String>>,
    /// The most blocks one eth_getLogs may span (more: refused as https://sepolia.base.org refused on 19/12, HTTP 413
    /// "eth_getLogs is limited to a 200 range", V174SEP2/batch-check-25.txt).
    max_logs_range: Option<u64>,
    /// Every eth_getLogs asked (fromBlock, toBlock), refused or not.
    ranges: Mutex<Vec<(u64, u64)>>,
    /// The block the new minter and bridge have code from (eth_getCode of them answered at any block).
    contracts_at: u64,
    /// The next eth_getLogs that fail as Tor fails (not a refusal of the range).
    fail_logs: Mutex<u32>,
    /// The next eth_getCode of the new minter or bridge that fail (a 429).
    fail_code: Mutex<u32>,
    /// Every second eth_getLogs fails as Tor fails (a flaky endpoint that still reads on).
    flaky: bool,
}

/// The first `n` holders of §16.7, each minted its amount before initGenesis; initGenesis at G0, the supply
/// recorded at RECORDED during the pause in force at B.
fn base(n: usize) -> Base {
    let mut logs: Vec<(u64, Value)> = (1..=n).map(|d| (1_100 + d as u64, transfer_log(1_100 + d as u64, 0, [0; 20], holder(d as u8), AMOUNTS[d - 1]))).collect();
    let supply: u128 = AMOUNTS[..n].iter().sum();
    logs.push((G0, genesis_log(G0)));
    logs.push((RECORDED, record_log(RECORDED, supply, PAUSED_UNTIL)));
    Base {
        finalized: FINAL,
        logs,
        total_supply: supply,
        paused_until: PAUSED_UNTIL,
        code: BTreeMap::new(),
        claimed: BTreeSet::new(),
        revert: None,
        bridge_signers: listed(),
        quorum: 3,
        snapshotter: MINTER,
        calls: Mutex::new(Vec::new()),
        asked: Mutex::new(Vec::new()),
        max_logs_range: None,
        ranges: Mutex::new(Vec::new()),
        contracts_at: 0,
        fail_logs: Mutex::new(0),
        fail_code: Mutex::new(0),
        flaky: false,
    }
}

impl BaseRpc for Base {
    fn rpc(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.asked.lock().unwrap().push(method.to_string());
        match method {
            "eth_chainId" => Ok(json!(format!("0x{CHAIN:x}"))),
            "eth_getBlockByNumber" => {
                let tag = params[0].as_str().unwrap_or_default().to_string();
                let n = if tag == "finalized" || tag == "latest" { self.finalized } else { crate::l1::hex_u64(&params[0])? };
                Ok(json!({"number": format!("0x{n:x}"), "hash": format!("0x{:064x}", 0xbbu128 << 64 | n as u128), "timestamp": format!("0x{:x}", TIME_B + n - B.min(n))}))
            }
            "eth_getCode" => {
                let a = crate::fill::parse20(params[0].as_str().unwrap_or_default())?;
                if a == MINTER || a == BRIDGE {
                    {
                        let mut f = self.fail_code.lock().unwrap();
                        if *f > 0 {
                            *f -= 1;
                            anyhow::bail!("HTTP error from https://base.example.org: http/1.1 429 too many requests");
                        }
                    }
                    let at = crate::l1::hex_u64(&params[1])?;
                    return Ok(json!(if at >= self.contracts_at { "0x6080" } else { "0x" }));
                }
                assert_eq!(params[1], json!(format!("0x{B:x}")), "the code read at B");
                Ok(json!(self.code.get(&a).copied().unwrap_or("0x")))
            }
            "eth_call" => {
                let to = crate::fill::parse20(params[0]["to"].as_str().unwrap_or_default())?;
                let data = hex::decode(params[0]["data"].as_str().unwrap_or_default().trim_start_matches("0x"))?;
                let sel: [u8; 4] = data[..4].try_into()?;
                let is = |s: &str| sel == crate::l1::selector(s);
                self.calls.lock().unwrap().push(format!("eth_call to {} 0x{}", hex0x(&to), hex::encode(sel)));
                if to == MINTER && is("claimed(address)") {
                    let h: [u8; 20] = data[16..36].try_into()?;
                    return Ok(json!(word(u128::from(self.claimed.contains(&h)))));
                }
                if let Some(r) = self.revert {
                    anyhow::bail!("eth_call: execution reverted (data {r})");
                }
                if to == BRIDGE && (is("signers()") || is("QUORUM()")) {
                    assert_eq!(params[1], json!(format!("0x{B:x}")), "the bridge's co-signers read at B");
                }
                let v: u128 = match () {
                    _ if to == BRIDGE && is("signers()") => return Ok(json!(format!("0x{}", self.bridge_signers.iter().map(|a| topic(a)[2..].to_string()).collect::<String>()))),
                    _ if to == BRIDGE && is("QUORUM()") => self.quorum,
                    _ if to == BRIDGE && is("snapshotter()") => return Ok(json!(topic(&self.snapshotter))),
                    _ if to == MINTER && is("oldToken()") => return Ok(json!(topic(&TOKEN))),
                    _ if to == MINTER && is("oldBridge()") => return Ok(json!(topic(&OLD_BRIDGE))),
                    _ if to == MINTER && is("snapshotBurnIndex()") => 0,
                    _ if to == OLD_BRIDGE && is("paused()") => 1,
                    _ if to == OLD_BRIDGE && is("pausedUntil()") => self.paused_until as u128,
                    _ if to == OLD_BRIDGE && is("nextBurnIndex()") => N_G as u128,
                    _ if to == TOKEN && is("totalSupply()") => self.total_supply,
                    // depositRoot / claimMany simulated: they would pass
                    _ if to == MINTER => return Ok(json!("0x")),
                    _ => anyhow::bail!("eth_call not served: 0x{} {}", hex::encode(to), hex::encode(sel)),
                };
                Ok(json!(word(v)))
            }
            "eth_getLogs" => {
                let from = crate::l1::hex_u64(&params[0]["fromBlock"])?;
                let to = crate::l1::hex_u64(&params[0]["toBlock"])?;
                self.ranges.lock().unwrap().push((from, to));
                if self.flaky && self.ranges.lock().unwrap().len() % 2 == 0 {
                    anyhow::bail!("HTTP error from https://base.drpc.org: http/1.1 429 too many requests");
                }
                {
                    let mut f = self.fail_logs.lock().unwrap();
                    if *f > 0 {
                        *f -= 1;
                        anyhow::bail!("Tor refused base.example.org:443: general SOCKS server failure (0x01)");
                    }
                }
                if self.max_logs_range.is_some_and(|m| to - from + 1 > m) {
                    return Err(crate::rpc::HttpRefusal { url: "https://sepolia.base.org".into(), status_line: "http/1.1 413 request entity too large".into(), body: vec![] }.into());
                }
                // the logs of the contracts asked only, as an endpoint answers
                let asked: Vec<String> = params[0]["address"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).map(str::to_lowercase).collect()).unwrap_or_default();
                Ok(Value::Array(
                    self.logs
                        .iter()
                        .filter(|(b, l)| (from..=to).contains(b) && asked.contains(&l["address"].as_str().unwrap_or_default().to_lowercase()))
                        .map(|(_, l)| l.clone())
                        .collect(),
                ))
            }
            other => anyhow::bail!("{other} not served"),
        }
    }

    /// N-03: a JSON-RPC batch, each call answered as alone (kept as `batch of n` in `asked`).
    fn rpc_batch(&self, calls: &[(&str, Value)]) -> anyhow::Result<Vec<Value>> {
        self.asked.lock().unwrap().push(format!("batch of {}", calls.len()));
        calls.iter().map(|(m, p)| self.rpc(m, p.clone())).collect()
    }
}

/// A Base endpoint that never answers.
struct Down;

impl BaseRpc for Down {
    fn rpc(&self, method: &str, _: Value) -> anyhow::Result<Value> {
        anyhow::bail!("{method}: connection refused")
    }
}

fn wanted() -> Wanted {
    Wanted { chain_id: CHAIN, old_wjtm: TOKEN, old_bridge: OLD_BRIDGE, minter: MINTER, bridge: BRIDGE, from_block: FROM, block: B, deadline: None, code_batch: CODE_BATCH, log_window: 10_000, scan_state: None, until_block: None, now: Some(TIME_B), pause: Some(std::time::Duration::ZERO), parallel: 1 }
}

fn build_on(endpoints: &[&dyn BaseRpc]) -> anyhow::Result<SnapshotFile> {
    let named: Vec<(String, &dyn BaseRpc)> = endpoints.iter().enumerate().map(|(i, e)| (format!("--base[{i}]"), *e)).collect();
    build(&named, &wanted(), &mut |_| {})
}

fn refusal(r: anyhow::Result<SnapshotFile>) -> String {
    match r {
        Ok(f) => panic!("built: root {}", hex::encode(f.request.root)),
        Err(e) => format!("{e:#}"),
    }
}

// ---------------------------------------------------------------- build

/// §16.7: the file's root and proofs are the tree rule's vectors for the first 1, 2, 3, 5 and 7 holders (the same
/// vectors as snapshot_tests.rs and the forge test test_p2_the_tree_rule_vectors_1_2_3_5_7): leaves by holder
/// ascending, every proof verifies against the root, the request is what Base says at B.
#[test]
fn the_file_holds_the_tree_rules_vectors_of_1_2_3_5_7_holders() {
    let vectors: [(usize, &str, &[usize]); 5] = [
        (1, "aea1ef8f718b5a7158d5af18c0568238846d8b99e7a5557919f8e0e1ae153eec", &[0]),
        (2, "f913cf0f6f9955eab74e6cd623dcec1c1b17713d96d3d5c81c356f8d034fd67b", &[1, 1]),
        (3, "256cc26760d5b1bee0fabd6a1a1bd9ec7e4950a23568435858f55a9b17b4ff76", &[2, 2, 1]),
        (5, "8c183b9863ca213e3bf43bd1b4dc74ecb14c36d68361fb5114c9a391fbe2b9e6", &[3, 3, 3, 3, 1]),
        (7, "cf975793c0305dccb19c27ddfdc8c3cebbcc302435b4a4993fcaa32099070098", &[3, 3, 3, 3, 3, 3, 2]),
    ];
    for (n, root, lengths) in vectors {
        let (e0, e1) = (base(n), base(n));
        let built = build_on(&[&e0, &e1]);
        assert!(built.is_ok(), "{n} holders: {built:?}");
        let f = built.unwrap();
        assert_eq!(hex::encode(f.request.root), root, "the root of {n} holders");
        let total: u128 = AMOUNTS[..n].iter().sum();
        let want = SnapshotRootRequest {
            bridge: hex0x(&BRIDGE),
            chain_id: CHAIN,
            root: f.request.root,
            base_block: B,
            total: total.to_string(),
            next_burn_index: N_G,
            paused_until: PAUSED_UNTIL,
            deadline: TIME_B + DEADLINE_MAX_SECS,
        };
        assert_eq!(f.request, want);
        assert_eq!(f.digest, crate::snapshot::root_snapshot_digest(CHAIN, &BRIDGE, &want.snapshot().unwrap()));
        assert_eq!((f.minter, f.old_wjtm, f.old_bridge, f.base_block_time), (MINTER, TOKEN, OLD_BRIDGE, TIME_B));
        assert_eq!(f.leaves.len(), n);
        let got: Vec<usize> = f.leaves.iter().map(|l| l.proof.len()).collect();
        assert_eq!(got, lengths, "the proofs' lengths of {n} holders");
        for (k, l) in f.leaves.iter().enumerate() {
            assert_eq!(l.holder, holder(k as u8 + 1), "leaf {k}: by holder ascending");
            assert_eq!(l.amount, AMOUNTS[k].to_string());
            let proof: Vec<[u8; 32]> = l.proof.iter().map(|p| crate::parse32(p).unwrap()).collect();
            assert!(verify(&proof, &f.request.root, &leaf(&l.holder, AMOUNTS[k])), "leaf {k} of {n}");
            assert!(!l.contract);
        }
        assert!(f.contract_holders.is_empty() && f.signatures.is_empty());
        assert_eq!(f.endpoints, vec!["--base[0]".to_string(), "--base[1]".to_string()]);
        assert_eq!(f, file_of(n), "the whole file of {n} holders");
    }
}

/// §11 (2): B at or below the finalized block of every endpoint read: one whose finalized block is below B, refused.
#[test]
fn b_above_the_finalized_block_of_an_endpoint_is_refused() {
    let e0 = base(3);
    let e1 = Base { finalized: B - 1, ..base(3) };
    let why = refusal(build_on(&[&e0, &e1]));
    assert!(why.contains("above the finalized block") && why.contains("--base[1]"), "{why}");
    let e1 = Base { finalized: B, ..base(3) };
    assert!(build_on(&[&e0, &e1]).is_ok(), "B = finalized");
}

/// F-04: two endpoints whose logs differ (one more Transfer before B): refused, nothing written.
#[test]
fn endpoints_that_disagree_are_refused() {
    let e0 = base(3);
    let mut e1 = base(3);
    e1.logs.push((1_500, transfer_log(1_500, 0, holder(1), holder(2), 5)));
    e1.logs.sort_by_key(|(b, _)| *b);
    let why = refusal(build_on(&[&e0, &e1]));
    assert!(why.contains("disagree") && why.contains("--base[0]") && why.contains("--base[1]"), "{why}");
    // one endpoint alone is no second reading; one down of two neither
    assert!(refusal(build_on(&[&e0])).contains("two independent"));
    assert!(refusal(build_on(&[&e0, &Down])).contains("two independent"));
    // one down of three: set aside, the two others read and agree
    let e2 = base(3);
    let f = build_on(&[&e0, &Down, &e2]).expect("two agree");
    assert_eq!(f.endpoints, vec!["--base[0]".to_string(), "--base[2]".to_string()]);
    assert!(f.set_aside.len() == 1 && f.set_aside[0].contains("--base[1]"), "{:?}", f.set_aside);
}

/// The lead's decision 2 (19/12): the last GenesisSupplyRecorded's pausedUntil must be the old bridge's at B
/// (depositRoot reverts PauseChanged otherwise): a record made under an earlier pause, refused.
#[test]
fn a_record_whose_paused_until_is_not_the_one_at_b_is_refused() {
    let earlier = || {
        let mut e = base(3);
        let supply: u128 = AMOUNTS[..3].iter().sum();
        e.logs.retain(|(b, _)| *b != RECORDED);
        e.logs.push((RECORDED, record_log(RECORDED, supply, PAUSED_UNTIL - 46 * 3600)));
        e.logs.sort_by_key(|(b, _)| *b);
        e
    };
    let (e0, e1) = (earlier(), earlier());
    let why = refusal(build_on(&[&e0, &e1]));
    assert!(why.contains("PauseChanged"), "{why}");
}

/// F-10.4: a holder that is a contract at B (its code not empty) is flagged in the file and said, never dropped: its
/// leaf stays, and the root with it.
#[test]
fn a_contract_holder_is_flagged_and_kept() {
    let mut e0 = base(3);
    let mut e1 = base(3);
    e0.code.insert(holder(2), "0x6080604052");
    e1.code.insert(holder(2), "0x6080604052");
    let named: Vec<(String, &dyn BaseRpc)> = vec![("--base[0]".into(), &e0), ("--base[1]".into(), &e1)];
    let mut said = Vec::new();
    let f = build(&named, &wanted(), &mut |l| said.push(l.to_string()));
    assert!(f.is_ok(), "{f:?}");
    let f = f.unwrap();
    assert_eq!(hex::encode(f.request.root), "256cc26760d5b1bee0fabd6a1a1bd9ec7e4950a23568435858f55a9b17b4ff76", "the same root");
    assert_eq!(f.leaves.len(), 3);
    assert_eq!(f.leaves.iter().map(|l| l.contract).collect::<Vec<_>>(), vec![false, true, false]);
    assert_eq!(f.contract_holders, vec![hex0x(&holder(2))]);
    assert!(said.iter().any(|l| l.contains("F-10.4") && l.contains(&hex::encode(holder(2)))), "{said:?}");
}

/// N-03: an endpoint that serves `eth_getCode` alone or in batches, counting the requests (a batch is one) and the
/// code reads; `contracts` have code; `refuse_batches`: every batch is answered an error.
struct CodeCounter {
    contracts: BTreeSet<[u8; 20]>,
    refuse_batches: bool,
    /// The most calls of a batch it answers (the rest dropped), as https://sepolia.base.org answered 25 of a batch of
    /// 100 on 19/12 (V174SEP2/batch-check.txt).
    cap: Option<usize>,
    requests: Cell<usize>,
    reads: Cell<usize>,
}

impl CodeCounter {
    fn new(contracts: &[[u8; 20]], refuse_batches: bool) -> Self {
        CodeCounter { contracts: contracts.iter().copied().collect(), refuse_batches, cap: None, requests: Cell::new(0), reads: Cell::new(0) }
    }

    fn capped(contracts: &[[u8; 20]], cap: usize) -> Self {
        CodeCounter { cap: Some(cap), ..CodeCounter::new(contracts, false) }
    }

    fn code(&self, params: &Value) -> anyhow::Result<Value> {
        assert_eq!(params[1], json!(format!("0x{B:x}")), "the code read at B");
        self.reads.set(self.reads.get() + 1);
        let a = crate::fill::parse20(params[0].as_str().unwrap_or_default())?;
        Ok(json!(if self.contracts.contains(&a) { "0x6080604052" } else { "0x" }))
    }
}

impl BaseRpc for CodeCounter {
    fn rpc(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.requests.set(self.requests.get() + 1);
        anyhow::ensure!(method == "eth_getCode", "{method} not served");
        self.code(&params)
    }

    fn rpc_batch(&self, calls: &[(&str, Value)]) -> anyhow::Result<Vec<Value>> {
        self.requests.set(self.requests.get() + 1);
        anyhow::ensure!(!self.refuse_batches, "no JSON-RPC batch here ({} calls)", calls.len());
        calls.iter().take(self.cap.unwrap_or(usize::MAX)).map(|(m, p)| if *m == "eth_getCode" { self.code(p) } else { anyhow::bail!("{m} not served") }).collect()
    }
}

/// N-03 (the lead's decision): the code of 50 000 holders on two endpoints is read in batches of CODE_BATCH (100): at
/// most 2 × ⌈50 000 / 100⌉ = 1 000 requests (500 an endpoint), instead of one request per holder and per endpoint
/// (100 000); every holder still asked on every endpoint, and the contracts found.
#[test]
fn the_code_of_fifty_thousand_holders_is_read_in_bounded_batches() {
    const H: usize = 50_000;
    let holders: Vec<[u8; 20]> = (0..H as u32).map(|i| {
        let mut a = [0u8; 20];
        a[16..].copy_from_slice(&(i + 1).to_be_bytes());
        a
    }).collect();
    let contracts = [holders[7], holders[31_337], holders[H - 1]];
    let (e0, e1) = (CodeCounter::new(&contracts, false), CodeCounter::new(&contracts, false));
    let found = contracts_at(&[("--base[0]", &e0 as &dyn BaseRpc), ("--base[1]", &e1)], &holders, B, CODE_BATCH).unwrap();
    assert_eq!(found, contracts.iter().copied().collect::<BTreeSet<_>>());
    let bound = H.div_ceil(CODE_BATCH);
    // the lead (19/12): batches of 25 by default, the bound recomputed: 2 000 an endpoint, 4 000 in all
    assert_eq!((CODE_BATCH, bound), (25, 2_000));
    assert!(e0.requests.get() <= bound && e1.requests.get() <= bound, "requests: {} and {}, bound {bound} an endpoint", e0.requests.get(), e1.requests.get());
    assert!(e0.requests.get() + e1.requests.get() <= 4_000, "{} requests in all", e0.requests.get() + e1.requests.get());
    assert_eq!((e0.reads.get(), e1.reads.get()), (H, H), "every holder asked on every endpoint");
}

/// N-03: a batch an endpoint refuses is not asked again holder by holder (the bound holds); the other endpoint's
/// answer is enough; refused on every endpoint, the build stops and says why.
#[test]
fn a_code_batch_refused_everywhere_stops_and_is_never_asked_holder_by_holder() {
    let holders: Vec<[u8; 20]> = (1..=250u8).map(|d| [d; 20]).collect();
    let (refuses, serves) = (CodeCounter::new(&[[9; 20]], true), CodeCounter::new(&[[9; 20]], false));
    let found = contracts_at(&[("--base[0]", &refuses as &dyn BaseRpc), ("--base[1]", &serves)], &holders, B, CODE_BATCH_MAX).unwrap();
    assert_eq!(found, [[9u8; 20]].into_iter().collect::<BTreeSet<_>>());
    assert_eq!((refuses.requests.get(), serves.requests.get()), (3, 3), "three batches of at most 100 on each");
    let (r0, r1) = (CodeCounter::new(&[], true), CodeCounter::new(&[], true));
    let why = format!("{:#}", contracts_at(&[("--base[0]", &r0 as &dyn BaseRpc), ("--base[1]", &r1)], &holders, B, CODE_BATCH_MAX).unwrap_err());
    assert!(why.contains("no endpoint answered") && why.contains("--base[0]") && why.contains("--base[1]"), "{why}");
    assert_eq!((r0.requests.get(), r1.requests.get()), (1, 1), "stopped at the first batch no endpoint answered");
}

// ---------------------------------------------------------------- collect

fn keys() -> Vec<HotKey> {
    [[0x11u8; 32], [0x22; 32], [0x33; 32]].iter().map(|k| HotKey::from_bytes(k).unwrap()).collect()
}

/// The new bridge's five signers (`signers()`, ascending): the three co-signers of `keys()` and two others.
fn listed() -> Vec<[u8; 20]> {
    let mut s: Vec<[u8; 20]> = [[0x11u8; 32], [0x22; 32], [0x33; 32], [0x44; 32], [0x55; 32]].iter().map(|k| HotKey::from_bytes(k).unwrap().address()).collect();
    s.sort();
    s
}

/// `base` served over HTTP on 127.0.0.1 (every JSON-RPC request through its `rpc`, an error as a JSON-RPC error):
/// its URL, and `base` (its `asked`).
fn served(base: Base) -> (String, std::sync::Arc<Base>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let base = std::sync::Arc::new(base);
    let serving = base.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut s) = conn else { continue };
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let req: Value = loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break Value::Null;
                }
                raw.extend_from_slice(&buf[..n]);
                let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                let head = String::from_utf8_lossy(&raw[..i]).to_ascii_lowercase();
                let len: usize = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|l| l.trim().parse().ok()).unwrap_or(0);
                if raw.len() >= i + 4 + len {
                    break serde_json::from_slice(&raw[i + 4..i + 4 + len]).unwrap_or(Value::Null);
                }
            };
            let answer = |req: &Value| match serving.rpc(req["method"].as_str().unwrap_or_default(), req["params"].clone()) {
                Ok(v) => json!({"jsonrpc": "2.0", "id": req["id"], "result": v}),
                Err(e) => json!({"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32000, "message": format!("{e:#}")}}),
            };
            // N-03: a JSON-RPC batch (build reads the holders' code in batches) is answered call by call
            let body = match &req {
                Value::Array(calls) => Value::Array(calls.iter().map(answer).collect()),
                one => answer(one),
            }
            .to_string();
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    (url, base)
}

/// The file `build` writes for the first `n` holders of §16.7 on two endpoints that agree, made here by hand from
/// the tree rule (so that collect, deposit and claim are tested apart from build).
fn file_of(n: usize) -> SnapshotFile {
    let balances: BTreeMap<[u8; 20], u128> = (1..=n).map(|d| (holder(d as u8), AMOUNTS[d - 1])).collect();
    let leaves = crate::snapshot::leaves_of(&balances);
    let root = crate::snapshot::root_of(&leaves).unwrap();
    let request = SnapshotRootRequest {
        bridge: hex0x(&BRIDGE),
        chain_id: CHAIN,
        root,
        base_block: B,
        total: AMOUNTS[..n].iter().sum::<u128>().to_string(),
        next_burn_index: N_G,
        paused_until: PAUSED_UNTIL,
        deadline: TIME_B + DEADLINE_MAX_SECS,
    };
    SnapshotFile {
        digest: crate::snapshot::root_snapshot_digest(CHAIN, &BRIDGE, &request.snapshot().unwrap()),
        request,
        minter: MINTER,
        old_wjtm: TOKEN,
        old_bridge: OLD_BRIDGE,
        base_block_time: TIME_B,
        endpoints: vec!["--base[0]".into(), "--base[1]".into()],
        set_aside: Vec::new(),
        leaves: balances
            .iter()
            .enumerate()
            .map(|(k, (h, a))| Leaf {
                holder: *h,
                amount: a.to_string(),
                proof: crate::snapshot::proof_of(&leaves, k).iter().map(|p| hex0x(p)).collect(),
                contract: false,
            })
            .collect(),
        contract_holders: Vec::new(),
        signatures: Vec::new(),
    }
}

fn signed_by(key: &HotKey, digest: &[u8; 32]) -> Response {
    Response { signer: Some(hex0x(&key.address())), signature: Some(hex0x(&crate::cosign::sign(key, digest))), refusal: None }
}

fn refused(code: &str) -> Response {
    Response { signer: None, signature: None, refusal: Some(code.into()) }
}

/// What a collection did: the asks of each co-signer, the waits, its result.
struct Collected {
    asked: Vec<usize>,
    waits: usize,
    result: anyhow::Result<()>,
}

fn collect_with(f: &mut SnapshotFile, answer: &mut dyn FnMut(usize, usize) -> anyhow::Result<Response>) -> Collected {
    collect_on(f, &keys(), &listed(), 3, answer)
}

/// A collection from the co-signers of `keys` (`c0`, `c1`, …) for a bridge whose `signers()` at B are `bridge` and
/// `QUORUM()` is `quorum`.
fn collect_on(f: &mut SnapshotFile, keys: &[HotKey], bridge: &[[u8; 20]], quorum: usize, answer: &mut dyn FnMut(usize, usize) -> anyhow::Result<Response>) -> Collected {
    let names: Vec<String> = (0..keys.len()).map(|i| format!("c{i}")).collect();
    let signers: Vec<[u8; 20]> = keys.iter().map(|k| k.address()).collect();
    let clock = Cell::new(TIME_B + 600);
    let mut asked = vec![0usize; keys.len()];
    let mut waits = 0;
    let result = collect(
        f,
        &names,
        &signers,
        bridge,
        quorum,
        &mut |i| {
            asked[i] += 1;
            answer(i, asked[i])
        },
        &mut |d| {
            waits += 1;
            clock.set(clock.get() + d.as_secs());
        },
        &|| clock.get(),
        &mut |_| {},
    );
    Collected { asked, waits, result }
}

/// Collect: two co-signers sign at once, the third is NOT_READY then signs at the next round: done, the three
/// signatures written, by signer ascending, each its signer's over the file's digest.
#[test]
fn collect_two_signatures_and_one_not_ready_then_signed() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let c = collect_with(&mut f, &mut |i, n| match (i, n) {
        (1, 1) => Ok(refused("NOT_READY before R: this node's tip 73000 is below the switch height 73920")),
        _ => Ok(signed_by(&k[i], &digest)),
    });
    assert!(c.result.is_ok(), "{:?}", c.result);
    assert_eq!(c.asked, vec![1, 2, 1]);
    assert_eq!(c.waits, 1);
    let mut want: Vec<[u8; 20]> = k.iter().map(|k| k.address()).collect();
    want.sort();
    assert_eq!(f.signatures.iter().map(|s| s.signer).collect::<Vec<_>>(), want, "by signer ascending (the contract's rule)");
    for s in &f.signatures {
        let sig: [u8; 65] = hex::decode(s.signature.trim_start_matches("0x")).unwrap().try_into().unwrap();
        assert_eq!(crate::cosign::signer_of(&digest, &sig).unwrap(), s.signer);
    }
    // the file then gives depositRoot's call data
    let data = deposit_calldata(&f, 3, TIME_B).expect("three signatures");
    assert_eq!(data[..4], crate::l1::selector(DEPOSIT_ROOT_SIGNATURE));
}

/// Collect: a co-signer NOT_READY round after round is asked again after 15 s, then twice as long each round, 300 s at
/// most, never later than 600 s before the deadline: then the collection fails, its refusal said, nothing written.
#[test]
fn collect_asks_again_with_a_bounded_backoff_until_near_the_deadline() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let names: Vec<String> = (0..3).map(|i| format!("c{i}")).collect();
    let signers: Vec<[u8; 20]> = k.iter().map(|k| k.address()).collect();
    let clock = Cell::new(TIME_B + 600);
    let mut asked = vec![0usize; 3];
    let mut waits = Vec::new();
    let result = collect(
        &mut f,
        &names,
        &signers,
        &listed(),
        3,
        &mut |i| {
            asked[i] += 1;
            Ok(if i == 1 { refused("NOT_READY Base endpoint base_rpcs[0]: the scan read up to block 3990") } else { signed_by(&k[i], &digest) })
        },
        &mut |d| {
            waits.push(d.as_secs());
            clock.set(clock.get() + d.as_secs());
        },
        &|| clock.get(),
        &mut |_| {},
    );
    let e = match result {
        Ok(()) => panic!("collected"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("deadline") && e.contains("c1 refused: NOT_READY"), "{e}");
    assert_eq!(waits[..6], [15, 30, 60, 120, 240, 300]);
    assert!(waits.iter().all(|w| *w <= COLLECT_BACKOFF_MAX_SECS));
    let stop_at = f.request.deadline - COLLECT_DEADLINE_MARGIN_SECS;
    assert!(clock.get() <= stop_at && clock.get() + COLLECT_BACKOFF_MAX_SECS > stop_at, "asked again up to near the deadline");
    assert_eq!(asked, vec![1, waits.len() + 1, 1]);
    assert!(f.signatures.is_empty());
}

/// Collect: a signature that recovers to another key than the co-signer's: refused, never written; short of three
/// valid ones, the collection fails (and says why).
#[test]
fn a_signature_of_an_unexpected_key_is_refused() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let other = HotKey::from_bytes(&[0x44; 32]).unwrap();
    let c = collect_with(&mut f, &mut |i, _| Ok(if i == 1 { signed_by(&other, &digest) } else { signed_by(&k[i], &digest) }));
    let e = match c.result {
        Ok(()) => panic!("collected: {:?}", f.signatures),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("not its signer") && e.contains(&hex::encode(other.address())), "{e}");
    assert!(f.signatures.is_empty(), "nothing written short of the quorum");
    // a signature over another digest is refused alike
    let mut g = file_of(3);
    let c = collect_with(&mut g, &mut |i, _| Ok(if i == 1 { signed_by(&k[1], &[0x99; 32]) } else { signed_by(&k[i], &digest) }));
    assert!(c.result.is_err() && g.signatures.is_empty());
}

/// The audit U-06 (the lead, 20/12): a co-signer whose clock says the deadline is near (EXPIRED) stops only its own
/// signature: it is set aside, never asked again, and the others sign (four co-signers, QUORUM() 3).
#[test]
fn a_cosigner_whose_clock_says_the_deadline_is_near_is_set_aside_and_the_others_sign() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k: Vec<HotKey> = [[0x11u8; 32], [0x22; 32], [0x33; 32], [0x44; 32]].iter().map(|k| HotKey::from_bytes(k).unwrap()).collect();
    let c = collect_on(&mut f, &k, &listed(), 3, &mut |i, n| match (i, n) {
        (1, _) => Ok(refused("EXPIRED deadline: passed or less than 600 s away at this co-signer's clock")),
        (2, 1) => Ok(refused("NOT_READY before R: this node's tip 73000 is below the switch height 73920")),
        _ => Ok(signed_by(&k[i], &digest)),
    });
    assert!(c.result.is_ok(), "{:?}", c.result);
    assert_eq!(c.asked, vec![1, 1, 2, 1], "the EXPIRED co-signer asked once");
    assert_eq!(f.signatures.len(), 3);
}

/// Collect: a MISMATCH (the request is not what that co-signer's Base says at B) stops the collection at once: the
/// field said, no other co-signer asked after it, no wait, nothing written.
#[test]
fn a_mismatch_stops_the_collection() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let c = collect_with(&mut f, &mut |i, _| Ok(if i == 1 { refused("MISMATCH root: not the tree of the holders at baseBlock") } else { signed_by(&k[i], &digest) }));
    let e = match c.result {
        Ok(()) => panic!("collected"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e.contains("MISMATCH root: not the tree of the holders at baseBlock") && e.contains("c1"), "{e}");
    assert_eq!(c.asked, vec![1, 1, 0], "no co-signer asked after the MISMATCH");
    assert_eq!(c.waits, 0);
    assert!(f.signatures.is_empty());
}

/// Collect reads the new bridge's co-signers at B (the team lead, 19/12): `signers()` (JetsamBridge.sol:637, the five,
/// ascending) and `QUORUM()` (JetsamBridge.sol:304; the minter's `_checkQuorum` asks it, SnapshotMinter.sol:215), by
/// eth_call at B; a quorum that is not 1 to 5 is refused.
#[test]
fn the_bridge_signers_and_quorum_are_read_at_b() {
    let e = base(3);
    let read = bridge_signers_at(&e, &BRIDGE, B);
    assert!(matches!(&read, Ok((s, 3)) if *s == listed()), "{read:?}");
    assert!(e.asked.lock().unwrap().iter().all(|m| m == "eth_call"));
    let e = Base { quorum: 4, ..base(3) };
    assert!(matches!(bridge_signers_at(&e, &BRIDGE, B), Ok((_, 4))));
    for q in [0, 6] {
        let e = Base { quorum: q, ..base(3) };
        assert!(bridge_signers_at(&e, &BRIDGE, B).is_err(), "QUORUM() {q}");
    }
}

/// Collect: a co-signer of the config whose key is not in the bridge's `signers()` at B: stopped before anyone is
/// asked, that co-signer named, nothing written.
#[test]
fn collect_stops_before_asking_anyone_when_a_cosigner_is_not_a_signer_of_the_bridge() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let bridge: Vec<[u8; 20]> = listed().into_iter().filter(|a| *a != k[2].address()).chain([[0x66; 20]]).collect();
    let c = collect_on(&mut f, &k, &bridge, 3, &mut |i, _| Ok(signed_by(&k[i], &digest)));
    let e = c.result.as_ref().err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("c2") && e.contains(&hex::encode(k[2].address())) && e.contains("signers()")), "{e:?}");
    assert_eq!(c.asked, vec![0, 0, 0], "no co-signer asked");
    assert!(f.signatures.is_empty());
}

/// Collect: the quorum is the bridge's `QUORUM()` at B, not three: valid signatures short of it stop the collection,
/// nothing written (three co-signers for a quorum of four; four co-signers, one of them set aside).
#[test]
fn collect_stops_short_of_the_bridges_quorum() {
    let mut f = file_of(3);
    let digest = f.digest;
    let k = keys();
    let c = collect_on(&mut f, &k, &listed(), 4, &mut |i, _| Ok(signed_by(&k[i], &digest)));
    let e = c.result.as_ref().err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("QUORUM() of 4")), "three co-signers for a quorum of 4: {e:?}");
    assert_eq!(c.asked, vec![0, 0, 0], "no co-signer asked: the quorum cannot be reached");
    assert!(f.signatures.is_empty(), "nothing written short of the quorum");
    // four co-signers, the fourth's signature over another digest: three valid ones, short of 4
    let mut four = keys();
    four.push(HotKey::from_bytes(&[0x44; 32]).unwrap());
    let mut g = file_of(3);
    let c = collect_on(&mut g, &four, &listed(), 4, &mut |i, _| Ok(if i == 3 { signed_by(&four[3], &[0x99; 32]) } else { signed_by(&four[i], &digest) }));
    let e = c.result.as_ref().err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("3 signature(s) of 4") && e.contains("c3")), "{e:?}");
    assert_eq!(c.asked, vec![1, 1, 1, 1]);
    assert!(g.signatures.is_empty(), "nothing written short of the quorum");
}

/// F-04 (the team lead, 19/12): `build` checks its --base endpoints as fast-run does (check_base_rpcs): two paths of
/// one host are refused before any request to Base, no file written; two hosts: the file is built.
#[test]
fn build_refuses_two_base_endpoints_on_one_host_before_any_scan() {
    let dir = tempfile::tempdir().unwrap();
    let args = |first: &str, second: &str, out: &std::path::Path| -> Vec<String> {
        let (token, old_bridge, minter, bridge) = (hex0x(&TOKEN), hex0x(&OLD_BRIDGE), hex0x(&MINTER), hex0x(&BRIDGE));
        let (from, b, out) = (FROM.to_string(), B.to_string(), out.display().to_string());
        ["build", "--base", first, "--base", second, "--chain-id", "8453", "--old-wjtm", &token, "--old-bridge", &old_bridge, "--minter", &minter]
            .into_iter()
            .chain(["--bridge", &bridge, "--from-block", &from, "--block", &b, "--out", &out])
            .map(str::to_string)
            .collect()
    };
    let (url, one) = served(base(3));
    let out = dir.path().join("one-host.json");
    let e = cli(&args(&format!("{url}/a"), &format!("{url}/b"), &out)).err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("one host")), "two paths of one host: {e:?} (file written: {})", out.exists());
    assert!(one.asked.lock().unwrap().is_empty(), "no request reached Base");
    assert!(!out.exists(), "no file written");
    // two hosts (two loopback ports): built
    let ((first, _), (second, _)) = (served(base(3)), served(base(3)));
    let out = dir.path().join("two-hosts.json");
    let built = cli(&args(&first, &second, &out));
    assert!(built.is_ok() && out.exists(), "{built:?}");
}

// ---------------------------------------------------------------- deposit and claim

/// `cast sig "depositRoot(bytes32,uint64,uint256,uint64,uint48,uint64,bytes[])"` (foundry 1.4.4, 19/12) = 0x9debc1b6,
/// the exact signature of SnapshotMinter.sol:124 (contracts 20c1759); `cast calldata` of root 0x11…11, B 4000, total
/// 2500, N_G 7, pausedUntil 1800172800, deadline 1800003600 and the signatures 0xaa…aa, 0xbb…bb, 0xcc…cc (65 bytes
/// each): 740 bytes, `| cast keccak` = 0x267293644c76114a3c3457425f6b6bd168ea5e854cd1ecbbcb876f6f9a2ee896.
#[test]
fn deposit_root_call_data_is_casts() {
    assert_eq!(hex::encode(crate::l1::selector(DEPOSIT_ROOT_SIGNATURE)), "9debc1b6");
    let s = RootSnapshot { root: [0x11; 32], base_block: 4_000, total: 2_500, next_burn_index: 7, paused_until: 1_800_172_800, deadline: 1_800_003_600 };
    let data = deposit_root_call(&s, &[vec![0xaa; 65], vec![0xbb; 65], vec![0xcc; 65]]);
    assert_eq!(data.len(), 740);
    assert_eq!(hex::encode(crate::keccak256(&data)), "267293644c76114a3c3457425f6b6bd168ea5e854cd1ecbbcb876f6f9a2ee896");
    // a file short of three signatures gives no call data
    assert!(deposit_calldata(&file_of(3), 3, TIME_B).is_err());
}

/// The file `file_of(3)` with the three signatures of `keys()`, by signer ascending.
fn signed_file() -> SnapshotFile {
    let mut f = file_of(3);
    f.signatures = keys().iter().map(|k| CoSignature { signer: k.address(), signature: hex0x(&crate::cosign::sign(k, &f.digest)) }).collect();
    f.signatures.sort_by_key(|s| s.signer);
    f
}

/// deposit: the signatures needed are the new bridge's `QUORUM()` read at B (as collect reads it), not three: a file of
/// three signatures for a `QUORUM()` of 4 read on two endpoints that agree gives no call data, and the command refuses
/// it before any simulation.
#[test]
fn deposit_needs_the_bridges_quorum_read_at_b_not_three() {
    let f = signed_file();
    let (q4a, q4b) = (Base { quorum: 4, ..base(3) }, Base { quorum: 4, ..base(3) });
    let (_, quorum) = bridge_signers_agreed(&[("--base[0]".into(), &q4a as &dyn BaseRpc), ("--base[1]".into(), &q4b)], CHAIN, &BRIDGE, B).expect("read");
    assert_eq!(quorum, 4);
    let e = deposit_calldata(&f, quorum, TIME_B).err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("QUORUM() of 4")), "three signatures for a QUORUM() of 4: {e:?}");
    assert!(deposit_calldata(&f, 3, TIME_B).is_ok(), "three signatures for a QUORUM() of 3");
    // the command: QUORUM() read at B on its --base endpoints
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("snapshot.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&f).unwrap()).unwrap();
    let ((first, _), (second, _)) = (served(Base { quorum: 4, ..base(3) }), served(Base { quorum: 4, ..base(3) }));
    let args: Vec<String> = ["deposit", "--snapshot", &file.display().to_string(), "--base", &first, "--base", &second].iter().map(|a| a.to_string()).collect();
    let e = cli(&args).err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("QUORUM() of 4")), "deposit with three signatures for a QUORUM() of 4: {e:?}");
}

/// F-04: the bridge's `signers()` and `QUORUM()` at B are taken only from two endpoints that agree: two that disagree
/// (on the signers, or on the quorum) stop the reading, both named.
#[test]
fn signers_and_quorum_of_two_endpoints_that_disagree_stop() {
    let a = base(3);
    let mut others = listed();
    others[4] = [0x66; 20];
    others.sort();
    let other_signers = Base { bridge_signers: others, ..base(3) };
    let other_quorum = Base { quorum: 4, ..base(3) };
    for (what, b2) in [("signers()", &other_signers), ("QUORUM()", &other_quorum)] {
        let r = bridge_signers_agreed(&[("--base[0]".into(), &a as &dyn BaseRpc), ("--base[1]".into(), b2)], CHAIN, &BRIDGE, B);
        let e = r.err().map(|e| format!("{e:#}"));
        assert!(e.as_deref().is_some_and(|e| e.contains("disagree") && e.contains("--base[0]") && e.contains("--base[1]")), "{what}: {e:?}");
    }
}

/// F-04: one endpoint that does not answer is set aside; two others that agree are enough.
#[test]
fn one_dead_endpoint_is_set_aside_when_two_others_agree() {
    let (a, b2) = (base(3), base(3));
    let r = bridge_signers_agreed(&[("--base[0]".into(), &Down as &dyn BaseRpc), ("--base[1]".into(), &a), ("--base[2]".into(), &b2)], CHAIN, &BRIDGE, B);
    assert!(matches!(&r, Ok((s, 3)) if *s == listed()), "{r:?}");
}

/// F-04: one endpoint that answers alone (the other one dead) is not two that agree: stopped.
#[test]
fn one_endpoint_answering_alone_is_not_enough() {
    let a = base(3);
    let r = bridge_signers_agreed(&[("--base[0]".into(), &Down as &dyn BaseRpc), ("--base[1]".into(), &a)], CHAIN, &BRIDGE, B);
    let e = r.err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("two independent ones are needed") && e.contains("--base[0]")), "{e:?}");
}

/// The dry run of depositRoot: its call data (the selector of cast above) simulated by eth_call on Base; a revert is
/// said by its error's name.
#[test]
fn the_deposit_dry_run_says_the_revert_by_its_name() {
    let f = file_of(3);
    let e = Base { revert: Some("0xe1966bdb"), ..base(3) };
    let s = simulate(&e, &MINTER, &deposit_root_call(&f.request.snapshot().unwrap(), &[]));
    assert!(matches!(&s, Err(why) if why.contains("SnapshotExpired()")), "{s:?}");
    let ok = base(3);
    assert_eq!(simulate(&ok, &MINTER, &deposit_root_call(&f.request.snapshot().unwrap(), &[])), Ok(()));
}

/// `RecordedThisPause()` (contracts 9650f8c, SnapshotMinter.sol:95) is said by its name in a dry run's revert;
/// `cast sig "RecordedThisPause()"` (foundry 1.4.4, 19/12) = 0x17251b3a.
#[test]
fn a_recorded_this_pause_revert_is_said_by_its_name() {
    assert_eq!(hex::encode(crate::l1::selector("RecordedThisPause()")), "17251b3a");
    let f = file_of(3);
    let e = Base { revert: Some("0x17251b3a"), ..base(3) };
    let s = simulate(&e, &MINTER, &deposit_root_call(&f.request.snapshot().unwrap(), &[]));
    assert!(matches!(&s, Err(why) if why.ends_with(": RecordedThisPause()")), "{s:?}");
}

/// `cast calldata "claimMany(address[],uint256[],bytes32[][])" "[0x11…11,0x22…22,0x33…33]" "[1,2,3]"
/// "[[],[0xaa…aa],[0xbb…bb,0xcc…cc]]"` (foundry 1.4.4, 19/12): selector 0xbc4d5467, 676 bytes, `| cast keccak` =
/// 0x38c5b9126a2147ddff153aabdf66506ffa6da54d9025d614b4516391eac84247.
#[test]
fn claim_many_call_data_is_casts() {
    assert_eq!(hex::encode(crate::l1::selector(CLAIM_MANY_SIGNATURE)), "bc4d5467");
    let data = claim_many_call(&[(holder(1), 1, vec![]), (holder(2), 2, vec![[0xaa; 32]]), (holder(3), 3, vec![[0xbb; 32], [0xcc; 32]])]);
    assert_eq!(data.len(), 676);
    assert_eq!(hex::encode(crate::keccak256(&data)), "38c5b9126a2147ddff153aabdf66506ffa6da54d9025d614b4516391eac84247");
}

/// claim: a holder already claimed (`claimed(holder)` true) is skipped; the others go in batches of the size asked.
#[test]
fn claim_skips_the_holders_already_claimed() {
    let f = file_of(3);
    let mut e = base(3);
    e.claimed.insert(holder(2));
    let (batches, skipped) = claim_batches(&f, &e, 1).expect("read");
    assert_eq!(skipped, vec![holder(2)]);
    assert_eq!(batches.iter().map(|b| b.holders.clone()).collect::<Vec<_>>(), vec![vec![holder(1)], vec![holder(3)]]);
    let proof_of = |k: usize| f.leaves[k].proof.iter().map(|p| crate::parse32(p).unwrap()).collect::<Vec<_>>();
    assert_eq!(batches[1].data, claim_many_call(&[(holder(3), AMOUNTS[2], proof_of(2))]));
    let (batches, _) = claim_batches(&f, &e, 20).expect("read");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].data, claim_many_call(&[(holder(1), AMOUNTS[0], proof_of(0)), (holder(3), AMOUNTS[2], proof_of(2))]));
    // everyone claimed: nothing to send
    e.claimed.extend([holder(1), holder(3)]);
    let (batches, skipped) = claim_batches(&f, &e, 20).expect("read");
    assert!(batches.is_empty() && skipped.len() == 3);
}

/// The runbook ties a send on Base mainnet to the user's GO: `--send` on chain 8453 needs `--mainnet` too; elsewhere
/// `--send` sends; without `--send`, a dry run.
#[test]
fn send_on_base_mainnet_needs_mainnet_too() {
    let refused = may_send(8453, true, false);
    assert!(matches!(&refused, Err(e) if e.to_string().contains("--mainnet")), "{refused:?}");
    assert!(matches!(may_send(8453, true, true), Ok(true)));
    assert!(matches!(may_send(84532, true, false), Ok(true)));
    assert!(matches!(may_send(8453, false, false), Ok(false)));
}

/// `deposit --send` and `claim --send` on a file of chain 8453 without `--mainnet`: refused before any key is read
/// (the key file named does not exist) and before any request to Base (the endpoint counts them: none).
#[test]
fn deposit_and_claim_send_on_8453_without_mainnet_are_refused_before_any_signing() {
    use std::io::Read;
    let dir = tempfile::tempdir().unwrap();
    let mut f = file_of(3);
    f.signatures = keys().iter().map(|k| CoSignature { signer: k.address(), signature: hex0x(&crate::cosign::sign(k, &f.digest)) }).collect();
    f.signatures.sort_by_key(|s| s.signer);
    let file = dir.path().join("snapshot.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&f).unwrap()).unwrap();
    let config = dir.path().join("snapshot.toml");
    std::fs::write(&config, format!("[signer]\nkey_file = \"{}\"\npriority_fee_wei = 1000000\n", dir.path().join("missing.key").display())).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    for cmd in ["deposit", "claim"] {
        let args: Vec<String> = [cmd, "--snapshot", &file.display().to_string(), "--base", &url, "--send", "--config", &config.display().to_string(), "--state-dir", &dir.path().join("state").display().to_string()]
            .iter()
            .map(|a| a.to_string())
            .collect();
        let e = match cli(&args) {
            Ok(()) => panic!("{cmd} --send ran on chain 8453 without --mainnet"),
            Err(e) => format!("{e:#}"),
        };
        assert!(e.contains("--mainnet") && !e.contains("missing.key"), "{cmd}: {e}");
    }
    let mut connections = 0;
    while let Ok((mut s, _)) = listener.accept() {
        let mut buf = [0u8; 16];
        let _ = s.read(&mut buf);
        connections += 1;
    }
    assert_eq!(connections, 0, "no request reached Base");
    assert!(!dir.path().join("state").exists(), "nothing written for a send");
}

// ---------------------------------------------------------------- N-13: the minter the file sends to

/// `deposit` or `claim` (`cmd`, a dry run) of the signed file of three holders on the endpoints `bases` (served on
/// loopback ports): its error, and whether any of them was asked an eth_call to the file's minter (a simulation, a
/// `claimed` read).
fn dry_run_on(cmd: &str, bases: Vec<Base>) -> (Option<String>, bool) {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("snapshot.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&signed_file()).unwrap()).unwrap();
    let served: Vec<(String, std::sync::Arc<Base>)> = bases.into_iter().map(served).collect();
    let mut args: Vec<String> = [cmd, "--snapshot", &file.display().to_string()].iter().map(|a| a.to_string()).collect();
    for (url, _) in &served {
        args.extend(["--base".to_string(), url.clone()]);
    }
    let e = cli(&args).err().map(|e| format!("{e:#}"));
    let to_minter = format!("eth_call to {}", hex0x(&MINTER));
    let minter_asked = served.iter().any(|(_, b)| b.calls.lock().unwrap().iter().any(|a| a.starts_with(&to_minter)));
    (e, minter_asked)
}

/// N-13 (the lead's decision): deposit and claim send to the file's minter only once the new bridge's `snapshotter()`,
/// read on two Base endpoints that agree, is that minter: another one stops the command before any simulation or send,
/// the dry run included, both named.
#[test]
fn deposit_and_claim_stop_when_the_files_minter_is_not_the_bridges_snapshotter() {
    let other = [0x5e; 20];
    for cmd in ["deposit", "claim"] {
        let (e, minter_asked) = dry_run_on(cmd, vec![Base { snapshotter: other, ..base(3) }, Base { snapshotter: other, ..base(3) }]);
        assert!(
            e.as_deref().is_some_and(|e| e.contains("snapshotter()") && e.contains(&hex::encode(MINTER)) && e.contains(&hex::encode(other))),
            "{cmd}: {e:?}"
        );
        assert!(!minter_asked, "{cmd}: the file's minter was asked before the check");
        // the bridge's snapshotter() is the file's minter: the dry run goes on to the minter
        let (e, minter_asked) = dry_run_on(cmd, vec![base(3), base(3)]);
        assert!(e.is_none() && minter_asked, "{cmd}: {e:?}");
    }
}

/// N-13: two Base endpoints that disagree on the bridge's `snapshotter()` stop deposit and claim (F-04), both named;
/// one endpoint alone is not two that agree: stopped too (deposit already stopped there on QUORUM(), a lock; claim
/// did not read Base twice).
#[test]
fn deposit_and_claim_stop_when_the_snapshotter_is_not_read_on_two_endpoints_that_agree() {
    for cmd in ["deposit", "claim"] {
        let (e, minter_asked) = dry_run_on(cmd, vec![base(3), Base { snapshotter: [0x5e; 20], ..base(3) }]);
        assert!(e.as_deref().is_some_and(|e| e.contains("snapshotter()") && e.contains("disagree")), "{cmd}: {e:?}");
        assert!(!minter_asked, "{cmd}: the file's minter was asked");
        let (e, minter_asked) = dry_run_on(cmd, vec![base(3)]);
        // T-07: one --base is now refused first, with fast-run's rule (before any request); still stopped
        assert!(e.as_deref().is_some_and(|e| e.contains("2 Base RPCs at least") && e.contains("--base")), "{cmd}, one endpoint: {e:?}");
        assert!(!minter_asked, "{cmd}, one endpoint: the file's minter was asked");
    }
}

/// A Base whose old wJTM has `n` holders (0x00…01, 0x00…02, …), each minted i + 1 µJTM before initGenesis.
fn base_of_many(n: usize) -> Base {
    let mut b = base(1);
    let mut logs: Vec<(u64, Value)> = (0..n as u32)
        .map(|i| {
            let mut h = [0u8; 20];
            h[16..].copy_from_slice(&(i + 1).to_be_bytes());
            // 64 mints a block: up to 63 935 holders before initGenesis (G0)
            let block = FROM + 1 + u64::from(i) / 64;
            (block, transfer_log(block, u64::from(i % 64), [0; 20], h, u128::from(i) + 1))
        })
        .collect();
    let supply: u128 = (1..=n as u128).sum();
    logs.push((G0, genesis_log(G0)));
    logs.push((RECORDED, record_log(RECORDED, supply, PAUSED_UNTIL)));
    b.logs = logs;
    b.total_supply = supply;
    b
}

/// The lead's decision (19/12, after the second review): `build` writes every holder's proof at the cost of the tree,
/// not of a tree a holder (O(n²): at 50 000 dust holders, billions of hashes inside the root's window). Bound for n
/// holders: the root's check and the proofs (2 (n − 1)), each proof verified (n ⌈log2 n⌉), and room for the scan's
/// own root on this thread (2 (n − 1)): n (⌈log2 n⌉ + 4).
#[test]
fn build_hashes_the_tree_a_bounded_number_of_times_for_a_thousand_holders() {
    const N: usize = 1_000;
    let (e0, e1) = (base_of_many(N), base_of_many(N));
    crate::snapshot::PAIRS_HASHED.with(|c| c.set(0));
    let f = build_on(&[&e0, &e1]).unwrap();
    let hashed = crate::snapshot::PAIRS_HASHED.with(|c| c.get());
    assert_eq!(f.leaves.len(), N);
    let bound = (N * (N.next_power_of_two().trailing_zeros() as usize + 4)) as u64;
    assert!(hashed <= bound, "{hashed} pairs hashed for {N} holders, bound {bound}");
}

/// T-07 (third Fable review): collect, deposit and claim take their `--base` endpoints as build does (fast-run's rule,
/// F-04): the same endpoint given twice, or two on one host, is not two readings; refused before any request to Base.
#[test]
fn collect_deposit_and_claim_refuse_one_endpoint_given_twice_before_any_request() {
    use std::io::Read;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("snapshot.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&signed_file()).unwrap()).unwrap();
    let config = dir.path().join("snapshot.toml");
    std::fs::write(&config, "").unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    for (cmd, second, why) in [
        ("collect", url.clone(), "given twice"),
        ("deposit", url.clone(), "given twice"),
        ("claim", url.clone(), "given twice"),
        ("claim", format!("{url}/"), "given twice"),
        ("deposit", "http://a.example.com/k1".to_string(), "--base"),
    ] {
        let first = if why == "--base" { "http://a.example.com/k2".to_string() } else { url.clone() };
        let mut args: Vec<String> = [cmd, "--snapshot", &file.display().to_string(), "--base", &first, "--base", &second].iter().map(|a| a.to_string()).collect();
        if cmd == "collect" {
            args.extend(["--config".to_string(), config.display().to_string()]);
        }
        let e = match cli(&args) {
            Ok(()) => panic!("{cmd} ran on one endpoint given twice"),
            Err(e) => format!("{e:#}"),
        };
        assert!(e.contains("--base") && (e.contains(why) || e.contains("one host")), "{cmd} {first} {second}: {e}");
    }
    let mut connections = 0;
    while let Ok((mut s, _)) = listener.accept() {
        let mut buf = [0u8; 16];
        let _ = s.read(&mut buf);
        connections += 1;
    }
    assert_eq!(connections, 0, "no request reached Base");
}

/// The lead's decision (19/12, after the Sepolia rehearsal: https://sepolia.base.org answers 25 calls of a batch of
/// 100): build's code reads go through two endpoints that answer at most 25 calls a batch, in batches of the default
/// size; the bound per endpoint stays ⌈holders / batch⌉.
#[test]
fn the_code_reads_go_through_endpoints_that_answer_25_calls_a_batch() {
    let holders: Vec<[u8; 20]> = (1..=250u8).map(|d| [d; 20]).collect();
    let (e0, e1) = (CodeCounter::capped(&[[9; 20]], 25), CodeCounter::capped(&[[9; 20]], 25));
    let found = contracts_at(&[("--base[0]", &e0 as &dyn BaseRpc), ("--base[1]", &e1)], &holders, B, CODE_BATCH).unwrap();
    assert_eq!(found, [[9u8; 20]].into_iter().collect::<BTreeSet<_>>());
    assert_eq!((e0.requests.get(), e1.requests.get()), (10, 10), "⌈250 / 25⌉ batches on each");
}

/// `--code-batch <n>`: 1 to CODE_BATCH_MAX (100); absent: CODE_BATCH (25); anything else refused, as a batch size
/// contracts_at is given out of that range.
#[test]
fn code_batch_takes_1_to_100_and_defaults_to_25() {
    let of = |v: &[&str]| {
        let args: Vec<String> = v.iter().map(|a| a.to_string()).collect();
        code_batch(&Args(&args)).map_err(|e| format!("{e:#}"))
    };
    assert_eq!(of(&["build"]), Ok(25));
    assert_eq!(of(&["build", "--code-batch", "1"]), Ok(1));
    assert_eq!(of(&["build", "--code-batch", "100"]), Ok(100));
    for bad in ["0", "101", "x", "-1"] {
        assert!(of(&["build", "--code-batch", bad]).is_err_and(|e| e.contains("--code-batch")), "{bad}");
    }
    let e = CodeCounter::new(&[], false);
    for bad in [0, 101] {
        assert!(contracts_at(&[("--base[0]", &e as &dyn BaseRpc)], &[[1; 20]], B, bad).is_err(), "{bad}");
    }
    assert_eq!(e.requests.get(), 0, "refused before any request");
}

/// The lead's decision (19/12, after the Sepolia rehearsal): an endpoint that refuses eth_getLogs over more than 200
/// blocks (HTTP 413, as https://sepolia.base.org) still serves build: a "range too large" refusal halves the window
/// without counting as a failure, so the window reaches 156 blocks instead of the endpoint being set aside after six.
#[test]
fn build_reads_through_endpoints_that_refuse_logs_over_200_blocks() {
    let (e0, e1) = (Base { max_logs_range: Some(200), ..base(3) }, Base { max_logs_range: Some(200), ..base(3) });
    let mut said = Vec::new();
    let named: Vec<(String, &dyn BaseRpc)> = vec![("--base[0]".into(), &e0), ("--base[1]".into(), &e1)];
    let f = build(&named, &wanted(), &mut |l| said.push(l.to_string()));
    assert!(f.is_ok(), "{:?} {said:?}", f.err().map(|e| format!("{e:#}")));
    assert!(f.unwrap().set_aside.is_empty(), "{said:?}");
}

/// A "range too large" refusal at the smallest window (LOGS_WINDOW_FLOOR) is a real failure: an endpoint that serves
/// no window build may ask is set aside after PRESCAN_TRIES failures in a row (the audit U-02), never asked forever.
#[test]
fn a_range_refusal_at_the_smallest_window_is_a_failure() {
    let (e0, e1) = (Base { max_logs_range: Some(50), ..base(3) }, Base { max_logs_range: Some(50), ..base(3) });
    let e = refusal(build_on(&[&e0, &e1]));
    assert!(!e.is_empty(), "build stopped");
    let asked = |b: &Base| b.asked.lock().unwrap().iter().filter(|m| *m == "eth_getLogs").count();
    assert!(asked(&e0) < 2 * PRESCAN_TRIES && asked(&e1) < 2 * PRESCAN_TRIES, "{} and {} eth_getLogs", asked(&e0), asked(&e1));
}

/// `--log-window <n>`: the blocks of build's first eth_getLogs, 100 (LOGS_WINDOW_FLOOR) to 10 000; absent: 10 000. With
/// 200 on endpoints that refuse more, no window is refused.
#[test]
fn log_window_takes_100_to_10000_and_a_fitting_one_is_never_refused() {
    let of = |v: &[&str]| {
        let args: Vec<String> = v.iter().map(|a| a.to_string()).collect();
        log_window(&Args(&args)).map_err(|e| format!("{e:#}"))
    };
    assert_eq!(of(&["build"]), Ok(10_000));
    assert_eq!(of(&["build", "--log-window", "100"]), Ok(100));
    assert_eq!(of(&["build", "--log-window", "200"]), Ok(200));
    for bad in ["99", "10001", "x", "0"] {
        assert!(of(&["build", "--log-window", bad]).is_err_and(|e| e.contains("--log-window")), "{bad}");
    }
    let (e0, e1) = (Base { max_logs_range: Some(200), ..base(3) }, Base { max_logs_range: Some(200), ..base(3) });
    let mut said = Vec::new();
    let named: Vec<(String, &dyn BaseRpc)> = vec![("--base[0]".into(), &e0), ("--base[1]".into(), &e1)];
    let f = build(&named, &Wanted { log_window: 200, ..wanted() }, &mut |l| said.push(l.to_string()));
    assert!(f.is_ok(), "{said:?}");
    assert!(!said.iter().any(|l| l.contains("413")), "a refused window: {said:?}");
}

/// What build takes for a "range too large" refusal (counted as no failure above the smallest window): the answers the
/// Sepolia rehearsal saw (V174SEP2/batch-check-25.txt), never a rate limit.
#[test]
fn range_too_large_is_read_on_the_refusal_not_its_block_numbers() {
    let ctx = "eth_getLogs 1413..=1612: read again at the next pass, 100 blocks a window now";
    let http = |url: &str, status: &str, body: &str| {
        anyhow::Error::new(crate::rpc::HttpRefusal { url: url.into(), status_line: status.into(), body: body.as_bytes().to_vec() }).context(ctx)
    };
    let answer = |m: &str| anyhow::Error::new(crate::rpc::RpcErrorAnswer { said: format!("eth_getLogs: {m}"), message: m.into() }).context(ctx);
    let limited = |m: &str| anyhow::Error::new(crate::rpc::RateLimited { said: format!("eth_getLogs: {m}"), message: m.into() }).context(ctx);
    assert!(range_too_large(&http("https://sepolia.base.org", "http/1.1 413 request entity too large", "")));
    assert!(range_too_large(&answer("eth_getLogs is limited to a 200 range")));
    assert!(range_too_large(&limited("Log response size exceeded. Maximum allowed number of requested blocks is 1000")));
    assert!(range_too_large(&answer("query returned more than 10000 results")));
    assert!(!range_too_large(&http("https://x.example.com", "http/1.1 429 too many requests", "")));
    assert!(!range_too_large(&answer("rate limit exceeded, block range of 100")));
    assert!(!range_too_large(&anyhow::anyhow!("connection refused").context(ctx)), "the context's 1413 is not a 413");
}

/// The lead's decision (19/12): with the body's excerpt in a non-200 error (rpc.rs), drpc's HTTP 400 "ranges over 100
/// blocks" and base.org's 413 are read as a range too large (halved, not counted); a 429 "request limit reached"
/// (mainnet.base.org over Tor) stays a failure. (20/12, the audits U-05 and U-07: typed, as rpc.rs returns them.)
#[test]
fn the_non_200_refusals_measured_over_tor_are_classified() {
    let http = |url: &str, status: &str, body: &str| {
        anyhow::Error::new(crate::rpc::HttpRefusal { url: url.into(), status_line: status.into(), body: body.as_bytes().to_vec() })
            .context("eth_getLogs 72628608..=72638607: read again at the next pass, 5000 blocks a window now")
    };
    assert!(range_too_large(&http(
        "https://base.drpc.org",
        "http/1.1 400 bad request",
        r#"{"message":"ranges over 100 blocks are not supported on free plan","code":35}"#
    )));
    assert!(range_too_large(&http(
        "https://sepolia.base.org",
        "http/1.1 413 request entity too large",
        r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32614,"message":"eth_getLogs is limited to a 200 range"}}"#
    )));
    assert!(!range_too_large(&http(
        "https://mainnet.base.org",
        "http/1.1 429 too many requests",
        r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32011,"message":"request limit reached"}}"#
    )));
}

/// The audits U-05 and U-07 (the lead, 20/12): a range refusal is read on the endpoint's HTTP status and on the
/// message of its JSON-RPC error, never on its URL, a block number or a text that quotes them: a 503 from a host named
/// "…orange…" and an HTML page about an IP range are none; drpc's refusal behind a URL holding "429" and a message naming
/// block 73429000 are; a 429 status never is.
#[test]
fn range_too_large_reads_the_status_and_the_endpoints_message_never_its_url() {
    let ctx = "eth_getLogs 73429000..=73438999: read again at the next pass, 100 blocks a window now";
    let http = |url: &str, status: &str, body: &str| {
        anyhow::Error::new(crate::rpc::HttpRefusal { url: url.into(), status_line: status.into(), body: body.as_bytes().to_vec() }).context(ctx)
    };
    let answer = |m: &str| anyhow::Error::new(crate::rpc::RpcErrorAnswer { said: format!("eth_getLogs: {m}"), message: m.into() }).context(ctx);
    assert!(!range_too_large(&http("https://base.orange-rpc.example", "http/1.1 503 service unavailable", "")));
    assert!(!range_too_large(&http("https://x.example", "http/1.1 403 forbidden", "<html>your IP range is blocked</html>")));
    assert!(range_too_large(&http(
        "https://lb.drpc.org/ogrpc?network=base&dkey=k429x",
        "http/1.1 400 bad request",
        r#"{"message":"ranges over 100 blocks are not supported on free plan","code":35}"#
    )));
    assert!(range_too_large(&answer("block range too large: 73429000 to 73438999")));
    assert!(!range_too_large(&http("https://x.example", "http/1.1 429 too many requests", r#"{"error":{"message":"block range limit"}}"#)));
}

// ---------------------------------------------------------------- --scan-state (the lead, 19/12)

/// `build` on two endpoints named --base[0] and --base[1], as asked by `w`: its result and what it said.
fn build_said(e0: &Base, e1: &Base, w: &Wanted) -> (anyhow::Result<SnapshotFile>, Vec<String>) {
    let named: Vec<(String, &dyn BaseRpc)> = vec![("--base[0]".into(), e0), ("--base[1]".into(), e1)];
    let mut said = Vec::new();
    let r = build(&named, w, &mut |l| said.push(l.to_string()));
    (r, said)
}

/// The eth_getLogs an endpoint was asked (fromBlock, toBlock), in order.
fn logs_asked(b: &Base) -> Vec<(u64, u64)> {
    b.ranges.lock().unwrap().clone()
}

/// The state build kept for endpoint `name` in `dir`.
fn kept_state(dir: &std::path::Path, name: &str) -> (std::path::PathBuf, crate::snapshot::ScanStateFile) {
    let path = crate::snapshot::state_path(dir, name);
    let f = serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).expect("a state");
    (path, f)
}

/// Two endpoints final up to 3 900 scanned with `w` and a B already final there (2 500: refused, the record of 3 000
/// read after it): the run of the days before the pause, which leaves each endpoint's state (next 3 901).
fn scan_early(e0: &mut Base, e1: &mut Base, w: &Wanted) {
    e0.finalized = 3_900;
    e1.finalized = 3_900;
    let (early, said) = build_said(e0, e1, &Wanted { block: 2_500, ..w.clone() });
    assert!(early.is_err(), "B 2 500 is refused (a record read after it)");
    let dir = w.scan_state.as_deref().expect("a state dir");
    for name in ["--base[0]", "--base[1]"] {
        let (_, s) = kept_state(dir, name);
        assert_eq!((s.state.next, s.state.finalized), (3_901, 3_900), "{name}: {said:?}");
    }
    for e in [&*e0, &*e1] {
        e.ranges.lock().unwrap().clear();
    }
    e0.finalized = FINAL;
    e1.finalized = FINAL;
}

/// The full build's file on fresh endpoints (`make`) and 100 blocks a window, no state kept: 41 eth_getLogs an
/// endpoint (blocks 1 000 to 5 000).
fn full_build(make: &dyn Fn() -> Base) -> SnapshotFile {
    let (f0, f1) = (make(), make());
    let (full, said) = build_said(&f0, &f1, &Wanted { log_window: 100, ..wanted() });
    assert_eq!((logs_asked(&f0).len(), logs_asked(&f1).len()), (41, 41), "{said:?}");
    full.expect("built")
}

/// The lead's decision (19/12): through Tor, https://sepolia.base.org serves eth_getLogs over 200 blocks at most, at
/// ~1.7 s a call: a scan from the old wJTM's first block outlasts the 6 h deadline. With `--scan-state` the bulk is
/// read days before the pause (a run on endpoints final up to 3 900, its B refused, leaves each endpoint's state) and
/// the run at B on the same endpoints reads again only the OVERLAP (1 000 blocks) before the state's next and the
/// tail: 21 eth_getLogs of 100 blocks an endpoint instead of 41, from block 2 901; and it writes the same file, byte
/// for byte, as a build that read every block. The state directory it created is 0700, each state 0600.
#[test]
fn a_resumed_build_writes_the_same_file_and_reads_only_the_overlap_and_the_tail() {
    use std::os::unix::fs::PermissionsExt;
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("scan");
    let kept = Wanted { log_window: 100, scan_state: Some(state.clone()), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    scan_early(&mut e0, &mut e1, &kept);
    assert_eq!(std::fs::metadata(&state).unwrap().permissions().mode() & 0o777, 0o700, "the state directory created 0700");
    let (resumed, said) = build_said(&e0, &e1, &kept);
    let resumed = resumed.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    for (name, e) in [("--base[0]", &e0), ("--base[1]", &e1)] {
        let asked = logs_asked(e);
        assert_eq!(asked.len(), 21, "{name}: the overlap (10 windows) and the tail (11 windows): {asked:?}");
        assert_eq!(asked.first(), Some(&(3_901 - crate::snapshot::OVERLAP, 3_000)), "{name}: from the state's next − OVERLAP");
        assert_eq!(asked.last().map(|r| r.1), Some(FINAL), "{name}");
        assert!(said.iter().any(|l| l.contains(name) && l.contains("resumed")), "{name}: {said:?}");
        let (path, s) = kept_state(&state, name);
        assert_eq!((s.state.next, s.state.finalized), (FINAL + 1, FINAL), "{name}: kept at the end");
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600, "{name}: the state 0600");
    }
    assert_eq!(serde_json::to_vec_pretty(&resumed).unwrap(), serde_json::to_vec_pretty(&full).unwrap(), "the resumed file is the full build's, byte for byte");
}

/// The lead's decision (19/12): a state changed after it was written (one Transfer removed, its sha256 NOT
/// recomputed) is refused (said: its sha256), and the scan reads every block again from the first one (41
/// eth_getLogs an endpoint): the file is the full build's.
#[test]
fn a_state_whose_sha256_is_not_its_content_is_refused_and_every_block_read_again() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    scan_early(&mut e0, &mut e1, &kept);
    let (path, mut s) = kept_state(dir.path().join("scan").as_path(), "--base[0]");
    assert_eq!(s.state.transfers.len(), 3);
    s.state.transfers.remove(1);
    std::fs::write(&path, serde_json::to_vec(&s).unwrap()).unwrap();
    let (f, said) = build_said(&e0, &e1, &kept);
    let f = f.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(said.iter().any(|l| l.contains("--base[0]") && l.contains("REFUSED") && l.contains("sha256")), "{said:?}");
    assert_eq!(logs_asked(&e0).len(), 41, "--base[0]: every block read again");
    assert_eq!(logs_asked(&e0).first(), Some(&(FROM, FROM + 99)));
    assert_eq!(logs_asked(&e1).len(), 21, "--base[1]: its state resumed");
    assert_eq!(serde_json::to_vec_pretty(&f).unwrap(), serde_json::to_vec_pretty(&full).unwrap());
}

/// The first `n` holders of §16.7 with a Transfer of 5 µJTM from the first to the second at block 3 200 (inside the
/// overlap of a state read up to 3 900).
fn base_moving_at_3200(n: usize) -> Base {
    let mut b = base(n);
    b.logs.push((3_200, transfer_log(3_200, 4, holder(1), holder(2), 5)));
    b.logs.sort_by_key(|(blk, _)| *blk);
    b
}

/// The lead's decision (19/12): a state whose sha256 was recomputed after a Transfer inside its overlap was changed
/// (5 µJTM made 6) is refused by the overlap read again (the same logs or nothing kept): said, the state discarded,
/// the scan starts again from the first block (the overlap's 10 eth_getLogs, then 41), and the file is the full
/// build's; the state kept at the end is the one read again.
#[test]
fn a_state_whose_overlap_is_not_read_again_the_same_is_refused_and_every_block_read_again() {
    let full = full_build(&|| base_moving_at_3200(3));
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("scan");
    let kept = Wanted { log_window: 100, scan_state: Some(state.clone()), ..wanted() };
    let (mut e0, mut e1) = (base_moving_at_3200(3), base_moving_at_3200(3));
    scan_early(&mut e0, &mut e1, &kept);
    let (path, mut s) = kept_state(&state, "--base[0]");
    let moved = s.state.transfers.iter_mut().find(|t| t.block == 3_200).expect("the Transfer of block 3 200 kept");
    assert_eq!(moved.value, "5");
    moved.value = "6".into();
    s.sha256 = s.state.sha256();
    std::fs::write(&path, serde_json::to_vec(&s).unwrap()).unwrap();
    let (f, said) = build_said(&e0, &e1, &kept);
    let f = f.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(said.iter().any(|l| l.contains("--base[0]") && l.contains("REFUSED") && l.contains("read again")), "{said:?}");
    let asked = logs_asked(&e0);
    assert_eq!(asked.len(), 10 + 41, "--base[0]: the overlap, then every block from the first: {asked:?}");
    assert_eq!((asked[0], asked[10]), ((2_901, 3_000), (FROM, FROM + 99)));
    assert_eq!(logs_asked(&e1).len(), 21, "--base[1]: its state resumed");
    assert_eq!(serde_json::to_vec_pretty(&f).unwrap(), serde_json::to_vec_pretty(&full).unwrap());
    let (_, s) = kept_state(&state, "--base[0]");
    assert_eq!(s.state.transfers.iter().find(|t| t.block == 3_200).map(|t| t.value.as_str()), Some("5"), "the state kept is the one read again");
}

/// The audit U-02 (the lead, 20/12): build reads an endpoint with prescan's policy. At B one endpoint refuses every
/// second eth_getLogs (a Tor exit refused by spells): each failure waits retry_wait, the count starts again when the
/// scan read on, the endpoint is given up only after PRESCAN_TRIES failures in a row; the build reads to the end in
/// one run and writes the full build's file, its state kept.
#[test]
fn build_reads_a_flaky_endpoint_to_the_end_with_the_prescan_policy() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    scan_early(&mut e0, &mut e1, &kept);
    e0.flaky = true;
    let (f, said) = build_said(&e0, &e1, &kept);
    let f = f.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(said.iter().any(|l| l.contains("--base[0]") && l.contains("failure 1 in a row")), "{said:?}");
    assert_eq!(serde_json::to_vec_pretty(&f).unwrap(), serde_json::to_vec_pretty(&full).unwrap(), "the full build's file");
    let s = kept_state(&dir.path().join("scan"), "--base[0]").1.state;
    assert_eq!(s.next, FINAL + 1, "its state kept to the end");
}

/// The audits U-01 and U-02 (the lead, 20/12): one eth_getCode answered 429 while build links a prescan's state (rule
/// (iii)) is asked again in the same run: linked, no REFUSED, the full build's file.
#[test]
fn build_asks_again_a_link_read_that_failed_once() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert, e.contracts_at) = (1_900, Some("0x"), 1_950);
    }
    let (r, said) = prescan_said(&e0, &e1, &Wanted { minter: [0x01; 20], bridge: [0x02; 20], ..kept.clone() });
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![1_900, 1_900]);
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert) = (FINAL, None);
        e.ranges.lock().unwrap().clear();
    }
    *e0.fail_code.lock().unwrap() = 1;
    let (f, said) = build_said(&e0, &e1, &kept);
    let f = f.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(!said.iter().any(|l| l.contains("REFUSED")), "{said:?}");
    for name in ["--base[0]", "--base[1]"] {
        assert!(said.iter().any(|l| l.contains(name) && l.contains("linked to the deployed minter and bridge")), "{name}: {said:?}");
    }
    assert_eq!(serde_json::to_vec_pretty(&f).unwrap(), serde_json::to_vec_pretty(&full).unwrap());
}

// ---------------------------------------------------------------- prescan (the lead, 20/12)

/// `prescan` on two endpoints named --base[0] and --base[1] (no pause between tries): its result and what it said.
fn prescan_said(e0: &Base, e1: &Base, w: &Wanted) -> (anyhow::Result<Vec<u64>>, Vec<String>) {
    let named: Vec<(String, &(dyn BaseRpc + Sync))> = vec![("--base[0]".into(), e0), ("--base[1]".into(), e1)];
    let said = Mutex::new(Vec::new());
    let r = prescan(&named, w, std::time::Duration::ZERO, &|l: &str| said.lock().unwrap().push(l.to_string()));
    (r, said.into_inner().unwrap())
}

/// The lead's decision (20/12): the bulk of the old wJTM's logs is read days before the pause, while the new minter
/// and bridge are not deployed yet (every eth_call refused here). `prescan` reads only eth_chainId, the finalized
/// block and eth_getLogs, bound to the contracts given (as build's state is: the minter names the same old wJTM and
/// old bridge), and leaves each endpoint's state at its finalized block. Once the contracts are deployed, the build at
/// B resumes it (the overlap and the tail: 21 eth_getLogs an endpoint) and writes the full build's file, byte for byte.
#[test]
fn a_prescan_before_the_minter_exists_leaves_the_state_build_resumes() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("scan");
    let kept = Wanted { log_window: 100, scan_state: Some(state.clone()), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
        e.revert = Some("0x");
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900], "{said:?}");
    for (name, e) in [("--base[0]", &e0), ("--base[1]", &e1)] {
        let (_, s) = kept_state(&state, name);
        assert_eq!((s.state.next, s.state.finalized), (3_901, 3_900), "{name}: {said:?}");
        let methods: BTreeSet<String> = e.asked.lock().unwrap().iter().cloned().collect();
        let read_only: BTreeSet<String> = ["eth_chainId", "eth_getBlockByNumber", "eth_getLogs"].map(String::from).into();
        assert!(methods.is_subset(&read_only), "{name}: only reads of the chain, its finalized block and the logs: {methods:?}");
        assert!(e.calls.lock().unwrap().is_empty(), "{name}: no eth_call");
        e.ranges.lock().unwrap().clear();
    }
    for e in [&mut e0, &mut e1] {
        e.finalized = FINAL;
        e.revert = None;
    }
    let (resumed, said) = build_said(&e0, &e1, &kept);
    let resumed = resumed.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    for e in [&e0, &e1] {
        assert_eq!(logs_asked(e).len(), 21, "the overlap and the tail");
    }
    assert_eq!(serde_json::to_vec_pretty(&resumed).unwrap(), serde_json::to_vec_pretty(&full).unwrap(), "the full build's file, byte for byte");
}

/// The lead's decision (20/12): a prescan runs for days through Tor; an endpoint's failure is retried (the window a
/// refusal of the range halves, as build), its state kept up to what was read; `--scan-state` is needed (a prescan
/// that keeps nothing reads for nothing); an endpoint that never answers is given up after PRESCAN_TRIES failures in a
/// row, said, while the other one is read to its finalized block.
#[test]
fn a_prescan_retries_halves_a_refused_range_and_needs_a_state_dir() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 10_000, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    e0.max_logs_range = Some(200);
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900]);
    assert!(logs_asked(&e0).iter().filter(|(f, t)| t - f + 1 > 200).count() > 0, "refused above 200 blocks first");
    assert_eq!(kept_state(dir.path().join("scan").as_path(), "--base[0]").1.state.next, 3_901);
    let (r, _) = prescan_said(&e0, &e1, &Wanted { scan_state: None, ..kept.clone() });
    assert!(format!("{:#}", r.unwrap_err()).contains("--scan-state"));
    // an endpoint that never answers: given up after PRESCAN_TRIES failures in a row, the other one read through
    let named: Vec<(String, &(dyn BaseRpc + Sync))> = vec![("--base[0]".into(), &e1), ("down".into(), &Down)];
    let said = Mutex::new(Vec::new());
    let r = prescan(&named, &kept, std::time::Duration::ZERO, &|l: &str| said.lock().unwrap().push(l.to_string()));
    let said = said.into_inner().unwrap();
    let e = format!("{:#}", r.unwrap_err());
    assert!(e.contains("down") && e.contains(&format!("{PRESCAN_TRIES} failures in a row")), "{e}");
    assert!(said.iter().any(|l| l.contains("--base[0]") && l.contains("3900")), "{said:?}");
}

/// The lead's rule (iii) (20/12): the prescan of the days before the pause runs before the new minter and bridge are
/// deployed, with addresses to be linked (0x01…, 0x02…): its state holds the old wJTM's Transfer logs only. The build
/// at B, the contracts deployed after the state's finalized block, links it (their code absent there, asked on each
/// endpoint) and resumes it: the full build's file, byte for byte.
#[test]
fn a_prescan_with_addresses_to_be_linked_is_resumed_by_the_build_with_the_deployed_ones() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert, e.contracts_at) = (1_900, Some("0x"), 1_950);
    }
    let (r, said) = prescan_said(&e0, &e1, &Wanted { minter: [0x01; 20], bridge: [0x02; 20], ..kept.clone() });
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![1_900, 1_900]);
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert) = (FINAL, None);
        e.ranges.lock().unwrap().clear();
    }
    let (resumed, said) = build_said(&e0, &e1, &kept);
    let resumed = resumed.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    for name in ["--base[0]", "--base[1]"] {
        assert!(said.iter().any(|l| l.contains(name) && l.contains("linked to the deployed minter and bridge")), "{name}: {said:?}");
        assert_eq!(kept_state(&dir.path().join("scan"), name).1.state.minter, MINTER, "{name}: kept with the deployed minter");
    }
    assert_eq!(serde_json::to_vec_pretty(&resumed).unwrap(), serde_json::to_vec_pretty(&full).unwrap(), "the full build's file, byte for byte");
}

/// The lead's rule (iii) (20/12): a prescan with addresses to be linked that read past the new contracts' deployment
/// (their code present at its finalized block) is never linked: refused, every block read again, the same file.
#[test]
fn a_prescan_read_past_the_deployment_is_not_linked() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert, e.contracts_at) = (1_900, Some("0x"), 1_800);
    }
    let (r, said) = prescan_said(&e0, &e1, &Wanted { minter: [0x01; 20], bridge: [0x02; 20], ..kept.clone() });
    assert!(r.is_ok(), "{said:?}");
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert) = (FINAL, None);
        e.ranges.lock().unwrap().clear();
    }
    let (resumed, said) = build_said(&e0, &e1, &kept);
    let resumed = resumed.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(said.iter().any(|l| l.contains("REFUSED") && l.contains("has code at block 1900")), "{said:?}");
    assert_eq!((logs_asked(&e0).len(), logs_asked(&e1).len()), (41, 41), "every block read again");
    assert_eq!(serde_json::to_vec_pretty(&resumed).unwrap(), serde_json::to_vec_pretty(&full).unwrap());
}

/// The lead's question (21/12): the five signers fixed, the deployed addresses are known before (a). A prescan with
/// addresses to be linked, run again with the deployed ones BEFORE (a), is linked by rule (iii); from then on it is
/// bound to the deployed ones, so it reads on past (a) (the genesis and the record kept in its state, never linked
/// again) and the build at B resumes it: the overlap and the tail only, the full build's file byte for byte.
#[test]
fn a_prescan_linked_before_the_deployment_reads_on_past_it_and_the_build_resumes_it() {
    let full = full_build(&|| base(3));
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert, e.contracts_at) = (1_900, Some("0x"), 1_950);
    }
    let (r, said) = prescan_said(&e0, &e1, &Wanted { minter: [0x01; 20], bridge: [0x02; 20], ..kept.clone() });
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![1_900, 1_900]);
    // before (a): the same state, the deployed addresses given, linked
    for e in [&mut e0, &mut e1] {
        e.finalized = 1_920;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![1_920, 1_920]);
    for name in ["--base[0]", "--base[1]"] {
        assert!(said.iter().any(|l| l.contains(name) && l.contains("linked")), "{name}: {said:?}");
        assert_eq!(kept_state(&dir.path().join("scan"), name).1.state.minter, MINTER, "{name}: bound to the deployed minter");
    }
    // after (a) (code from 1 950), past the genesis (2 000) and the record (3 000): read on, never linked again
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900]);
    assert!(!said.iter().any(|l| l.contains("REFUSED") || l.contains("linked")), "{said:?}");
    for name in ["--base[0]", "--base[1]"] {
        let s = kept_state(&dir.path().join("scan"), name).1.state;
        assert_eq!((s.next, s.genesis.len(), s.records.len()), (3_901, 1, 1), "{name}: the genesis and the record kept");
    }
    for e in [&mut e0, &mut e1] {
        (e.finalized, e.revert) = (FINAL, None);
        e.ranges.lock().unwrap().clear();
    }
    let (resumed, said) = build_said(&e0, &e1, &kept);
    let resumed = resumed.unwrap_or_else(|e| panic!("{e:#} {said:?}"));
    assert!(!said.iter().any(|l| l.contains("REFUSED")), "{said:?}");
    for e in [&e0, &e1] {
        assert_eq!(logs_asked(e).len(), 21, "the overlap (2 901..3 900) and the tail (3 901..5 000) only");
    }
    assert_eq!(serde_json::to_vec_pretty(&resumed).unwrap(), serde_json::to_vec_pretty(&full).unwrap(), "the full build's file, byte for byte");
}

/// The lead's decision (20/12; measured on the Sepolia prescan: one Tor failure took its window from 200 blocks to 100
/// for good, twice the time): a prescan halves its window only when the endpoint says the range is too large; any other
/// failure (Tor, 403, 429, a timeout) leaves the window as it was.
#[test]
fn a_prescan_keeps_its_window_through_a_failure_that_is_not_a_range_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 200, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    *e0.fail_logs.lock().unwrap() = 3;
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900]);
    let asked = logs_asked(&e0);
    assert!(asked.iter().all(|(f, t)| t - f + 1 == 200 || *t == 3_900), "every window 200 blocks (the last one to 3 900): {asked:?}");
    assert_eq!(asked.len(), 3 + 15, "3 failed, then 15 windows of 200 blocks (1 000 to 3 900)");
}

/// The lead's decision (20/12; measured: sepolia.base.org answered 403 and drpc 429 through one Tor exit for minutes,
/// and Tor keeps a circuit about 10 min): a prescan endpoint waits longer after each failure in a row (PRESCAN_PAUSE
/// times n, at most 10 times), so that the PRESCAN_TRIES failures before it is given up span more than an hour.
#[test]
fn a_prescan_waits_longer_after_each_failure_and_gives_up_after_an_hour_at_least() {
    let d = std::time::Duration::from_secs;
    assert_eq!(prescan_wait(PRESCAN_PAUSE, 1), d(30));
    assert_eq!(prescan_wait(PRESCAN_PAUSE, 4), d(120));
    assert_eq!(prescan_wait(PRESCAN_PAUSE, 10), d(300));
    assert_eq!(prescan_wait(PRESCAN_PAUSE, 19), d(300));
    let before_given_up: std::time::Duration = (1..PRESCAN_TRIES).map(|n| prescan_wait(PRESCAN_PAUSE, n)).sum();
    assert!(before_given_up >= d(3_600), "{before_given_up:?}");
    assert_eq!(prescan_wait(std::time::Duration::ZERO, 7), std::time::Duration::ZERO);
}

/// The lead's decision (20/12; measured on drpc: its failures counted "in a row" while windows were read between them):
/// a failure after a batch that read on starts the count again; an endpoint is given up only after PRESCAN_TRIES
/// failures with nothing read between them. A flaky endpoint (every second eth_getLogs refused, 29 windows to read) is
/// read to its finalized block.
#[test]
fn a_prescan_counts_only_the_failures_with_nothing_read_between_them() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    e0.flaky = true;
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {:?}", said.iter().rev().take(3).collect::<Vec<_>>())), vec![3_900, 3_900]);
    assert!(logs_asked(&e0).iter().filter(|(f, t)| t - f + 1 == 100).count() > PRESCAN_TRIES, "more failures than PRESCAN_TRIES in all");
}

/// The lead's priority (20/12; measured over one hour: publicnode serves 10 000 blocks a request but read at the
/// shared --log-window of 100 behind drpc, which serves 100): each prescan endpoint finds its own window. After a batch
/// of windows read, its window doubles (at most BUILD_WINDOW); a refusal of the range halves it. An endpoint that
/// serves any range reads at 10 000 blocks; one that serves 200 at most reads at 200 (and a refusal now and then).
#[test]
fn a_prescan_endpoint_grows_its_window_up_to_what_it_serves() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 800_000;
    }
    e1.max_logs_range = Some(200);
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![800_000, 800_000]);
    let widest = |e: &Base| logs_asked(e).iter().map(|(f, t)| t - f + 1).max().unwrap_or(0);
    assert_eq!(widest(&e0), BUILD_WINDOW, "the endpoint that serves any range grew to 10 000 blocks");
    // 7 batches of 50 windows to grow from 100 to 10 000 blocks (635 000 blocks), then windows of 10 000: 367 requests
    // instead of 7 990 at 100 blocks
    assert!(logs_asked(&e0).len() < 400, "{} requests for 799 000 blocks", logs_asked(&e0).len());
    let served: Vec<u64> = logs_asked(&e1).iter().map(|(f, t)| t - f + 1).filter(|n| *n <= 200).collect();
    assert!(served.iter().filter(|n| **n == 200).count() * 2 > served.len(), "the 200-block endpoint reads at 200 mostly");
    assert_eq!(kept_state(&dir.path().join("scan"), "--base[1]").1.state.next, 800_001);
}

/// The lead (20/12, for the rehearsal of rule (iii) on Sepolia and for G0's last pass before (a)): `--until-block U`
/// stops each endpoint's prescan at U, its state bound to U as its finalized block (the block (iii) reads eth_getCode
/// at), not one eth_getLogs above U; refused when U is not below an endpoint's finalized block, and refused on a state
/// already read past U.
#[test]
fn a_prescan_until_a_block_stops_there_and_refuses_a_block_not_final_or_already_read_past() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), until_block: Some(500_000), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 800_000;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![500_000, 500_000]);
    for e in [&e0, &e1] {
        assert_eq!(logs_asked(e).iter().map(|(_, t)| *t).max(), Some(500_000), "not one eth_getLogs above U");
    }
    let s = kept_state(&dir.path().join("scan"), "--base[0]").1.state;
    assert_eq!((s.next, s.finalized), (500_001, 500_000));
    // U not below the finalized block: refused, nothing read
    let (f0, f1) = (base(3), base(3));
    let fin = f0.finalized;
    let (r, _) = prescan_said(&f0, &f1, &Wanted { until_block: Some(fin), scan_state: Some(dir.path().join("other")), ..kept.clone() });
    let e = format!("{:#}", r.unwrap_err());
    assert!(e.contains("--until-block") && e.contains("not below"), "{e}");
    assert!(logs_asked(&f0).is_empty());
    // a state already read past U: refused (its bound would be false)
    let (r, _) = prescan_said(&e0, &e1, &Wanted { until_block: Some(400_000), ..kept.clone() });
    let e = format!("{:#}", r.unwrap_err());
    assert!(e.contains("--until-block") && e.contains("already read"), "{e}");
}

/// The audit U-03 (the lead, 20/12): a prescan compares, at its end, the logs each endpoint kept on the blocks they
/// all read. One endpoint answered a window without one Transfer (HTTP 200): the prescan ends in an error that names
/// both endpoints and the first window of 10 000 blocks where they differ, never "read up to its finalized block" for
/// both without a word; the states are kept as they are.
#[test]
fn a_prescan_whose_endpoints_kept_different_logs_ends_in_an_error_naming_them_and_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    e1.logs.retain(|(b, _)| *b != 1_102);
    let (r, said) = prescan_said(&e0, &e1, &kept);
    let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("no error: {said:?}")));
    assert!(e.contains("--base[0]") && e.contains("--base[1]") && e.contains("blocks 1000..=3900") && e.contains("different logs"), "{e}");
    for name in ["--base[0]", "--base[1]"] {
        assert_eq!(kept_state(&dir.path().join("scan"), name).1.state.next, 3_901, "{name}: its state kept");
    }
}

/// The audit U-03 (the lead, 20/12): the comparison covers the blocks every endpoint read (from the first block to the
/// lowest end), never more: an endpoint behind (2 000) and a Transfer the other one alone read above it (3 500) agree on
/// 1 000..=2 000 and its 3 Transfer.
#[test]
fn compare_states_covers_the_blocks_every_endpoint_read() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    (e0.finalized, e1.finalized) = (3_900, 2_000);
    e0.logs.push((3_500, transfer_log(3_500, 0, holder(1), holder(2), 5)));
    e0.logs.sort_by_key(|(b, _)| *b);
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 2_000]);
    let names = vec!["--base[0]".to_string(), "--base[1]".to_string()];
    assert_eq!(compare_states(&dir.path().join("scan"), &names, &kept).unwrap(), (FROM, 2_000, 3));
    assert!(said.iter().any(|l| l.contains("agree on blocks 1000..=2000")), "{said:?}");
}

/// The audit U-01 (the lead, 20/12): an endpoint that says a finalized block below the end of its state (one server
/// behind another under one URL) refuses nothing: the prescan asks again, gives up after PRESCAN_TRIES failures in a
/// row, its state byte for byte as it was, not one eth_getLogs asked.
#[test]
fn a_prescan_whose_endpoint_says_a_finalized_block_below_its_state_keeps_the_state_as_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 3_900;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900]);
    let (path, _) = kept_state(&dir.path().join("scan"), "--base[0]");
    let bytes = std::fs::read(&path).unwrap();
    e0.finalized = 3_890;
    e0.ranges.lock().unwrap().clear();
    let (r, said) = prescan_said(&e0, &e1, &kept);
    let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("{said:?}")));
    assert!(e.contains("--base[0]") && e.contains("given up") && e.contains("3890"), "{e}");
    assert!(!said.iter().any(|l| l.contains("REFUSED")), "{said:?}");
    assert_eq!(std::fs::read(&path).unwrap(), bytes, "the state byte for byte as it was");
    assert!(logs_asked(&e0).is_empty(), "{:?}", logs_asked(&e0));
}

/// The audit U-04 (the lead, 20/12): `--until-block U` is compared with the state's own end, not with the block its
/// scan restarts from (1 000 blocks before it): a state read up to 500 000 is refused for U = 499 500, its file as it
/// was, never "read up to its finalized block 499500, its state kept".
#[test]
fn a_prescan_until_a_block_refuses_a_state_read_past_it_by_less_than_the_overlap() {
    let dir = tempfile::tempdir().unwrap();
    let kept = Wanted { log_window: 100, scan_state: Some(dir.path().join("scan")), until_block: Some(500_000), ..wanted() };
    let (mut e0, mut e1) = (base(3), base(3));
    for e in [&mut e0, &mut e1] {
        e.finalized = 800_000;
    }
    let (r, said) = prescan_said(&e0, &e1, &kept);
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![500_000, 500_000]);
    let (path, _) = kept_state(&dir.path().join("scan"), "--base[0]");
    let bytes = std::fs::read(&path).unwrap();
    let (r, said) = prescan_said(&e0, &e1, &Wanted { until_block: Some(499_500), ..kept.clone() });
    let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("accepted: {said:?}")));
    assert!(e.contains("--until-block 499500") && e.contains("already read up to block 500000"), "{e}");
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

/// The lead (20/12, after the Sepolia rehearsal: build sets the deadline at B's time + 6 h, and nothing compared it
/// with the time): build writes no file and deposit gives no call data when the deadline is passed or less than
/// DEADLINE_MARGIN_SECS (600 s) away; depositRoot would revert SnapshotExpired (SnapshotMinter.sol:137).
#[test]
fn build_and_deposit_refuse_a_deadline_passed_or_less_than_600_s_away() {
    let deadline = TIME_B + DEADLINE_MAX_SECS;
    let late = deadline - crate::snapshot::DEADLINE_MARGIN_SECS;
    let (e0, e1) = (base(3), base(3));
    let (r, said) = build_said(&e0, &e1, &Wanted { now: Some(late), ..wanted() });
    let e = format!("{:#}", r.err().unwrap_or_else(|| panic!("a file at {late}, its deadline {deadline}: {said:?}")));
    assert!(e.contains("deadline"), "{e}");
    let (r, said) = build_said(&e0, &e1, &Wanted { now: Some(late - 1), ..wanted() });
    assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")).request.deadline, deadline);
    let f = signed_file();
    let d = f.request.deadline;
    let e = deposit_calldata(&f, 3, d - crate::snapshot::DEADLINE_MARGIN_SECS).err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("deadline")), "{e:?}");
    assert!(deposit_calldata(&f, 3, d + 1).is_err());
    assert!(deposit_calldata(&f, 3, d - crate::snapshot::DEADLINE_MARGIN_SECS - 1).is_ok());
}

/// 22/12 (the lead): `--parallel N`: each endpoint's windows asked N at once (each on its own Tor circuit), applied
/// in block order: the same state as a prescan of one window after the other, a refusal of the range halving as
/// before; N is 1 to 16.
#[test]
fn a_prescan_in_parallel_keeps_the_same_state_as_one_window_after_the_other() {
    let (serial, parallel) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let one = Wanted { log_window: 100, scan_state: Some(serial.path().join("scan")), ..wanted() };
    let eight = Wanted { log_window: 100, scan_state: Some(parallel.path().join("scan")), parallel: 8, ..wanted() };
    let mut seen = vec![];
    for w in [&one, &eight] {
        let (mut e0, mut e1) = (base(3), base(3));
        e0.max_logs_range = Some(200);
        for e in [&mut e0, &mut e1] {
            e.finalized = 3_900;
            e.revert = Some("0x");
        }
        let (r, said) = prescan_said(&e0, &e1, w);
        assert_eq!(r.unwrap_or_else(|e| panic!("{e:#} {said:?}")), vec![3_900, 3_900], "{said:?}");
        let s = kept_state(w.scan_state.as_deref().unwrap(), "--base[0]").1.state;
        seen.push((s.next, serde_json::to_string(&s.transfers).unwrap()));
    }
    assert_eq!(seen[0], seen[1]);
    assert_eq!(seen[1].0, 3_901);
}
