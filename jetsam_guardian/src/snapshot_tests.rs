use super::*;
use std::sync::Condvar;

// ---------------------------------------------------------------- the tree rule and the digest (§16, contracts 20c1759)

/// 0x1111…11, 0x2222…22, … (40 times the same digit), as the rule's vectors.
fn holder(d: u8) -> [u8; 20] {
    [d * 0x11; 20]
}

/// The rule's amounts, in the order of its holders.
const AMOUNTS: [u128; 7] = [1_000_000_000, 2_632_393_019, 4_998_000_000, 7_000_000, 1, 123_456_789, 500_000_000];

/// The vectors of p2-tree-vectors.txt (python, pycryptodome, from the rule's text) and of the forge test
/// test_p2_the_tree_rule_vectors_1_2_3_5_7: the roots of the first 1, 2, 3, 5, 7 holders and their proofs' lengths;
/// the holders are given in reverse order (the rule's order is the address's, a BTreeMap's), every proof verifies.
#[test]
fn the_tree_rule_gives_the_vectors_of_1_2_3_5_7_leaves() {
    assert_eq!(hex::encode(leaf(&holder(1), 1_000_000_000)), "aea1ef8f718b5a7158d5af18c0568238846d8b99e7a5557919f8e0e1ae153eec");
    let vectors: [(usize, &str, &[usize]); 5] = [
        (1, "aea1ef8f718b5a7158d5af18c0568238846d8b99e7a5557919f8e0e1ae153eec", &[0]),
        (2, "f913cf0f6f9955eab74e6cd623dcec1c1b17713d96d3d5c81c356f8d034fd67b", &[1, 1]),
        (3, "256cc26760d5b1bee0fabd6a1a1bd9ec7e4950a23568435858f55a9b17b4ff76", &[2, 2, 1]),
        (5, "8c183b9863ca213e3bf43bd1b4dc74ecb14c36d68361fb5114c9a391fbe2b9e6", &[3, 3, 3, 3, 1]),
        (7, "cf975793c0305dccb19c27ddfdc8c3cebbcc302435b4a4993fcaa32099070098", &[3, 3, 3, 3, 3, 3, 2]),
    ];
    for (n, root, lengths) in vectors {
        let balances: BTreeMap<[u8; 20], u128> = (1..=n).rev().map(|d| (holder(d as u8), AMOUNTS[d - 1])).collect();
        let leaves = leaves_of(&balances);
        assert_eq!(leaves.len(), n);
        assert_eq!(root_of(&leaves).map(hex::encode).as_deref(), Some(root), "the root of {n} leaves");
        let got: Vec<usize> = (0..n).map(|k| proof_of(&leaves, k).len()).collect();
        assert_eq!(got, lengths, "the proofs' lengths of {n} leaves");
        let r = root_of(&leaves).unwrap();
        for (k, l) in leaves.iter().enumerate() {
            assert!(verify(&proof_of(&leaves, k), &r, l), "leaf {k} of {n}");
        }
        assert!(!verify(&proof_of(&leaves, 0), &r, &leaf(&holder(1), AMOUNTS[0] + 1)), "another amount");
    }
    // the last node of an odd level goes up as it is: duplicated, the root of 3 would be python's other one
    let l: Vec<[u8; 32]> = (1..=3u8).map(|d| leaf(&holder(d), AMOUNTS[d as usize - 1])).collect();
    assert_eq!(hex::encode(pair(&pair(&l[0], &l[1]), &pair(&l[2], &l[2]))), "a8caa78687eef7ba3578943afb9406925533452e61780faf7c9d6388997d5ff8");
    assert_ne!(root_of(&l), Some(pair(&pair(&l[0], &l[1]), &pair(&l[2], &l[2]))));
    // no leaf: no root; 0x0 and a zero balance have no leaf
    assert_eq!(root_of(&[]), None);
    let b: BTreeMap<[u8; 20], u128> = [([0u8; 20], 5), (holder(1), 0), (holder(2), 3)].into();
    assert_eq!(leaves_of(&b), vec![leaf(&holder(2), 3)]);
}

/// test_p2_the_typehash_digest_and_leaf_vectors (SnapshotMint.t.sol, contracts 20c1759): the typehash, the leaves of
/// 0x11…/1 000 wJTM and 0x22…/2 632.393019 wJTM, their pair, and `rootSnapshotDigest` of the forge bridge
/// 0xa0Cb…7598 on chain 31337 (forge's).
#[test]
fn the_digest_the_typehash_and_the_leaves_are_the_contracts_vectors() {
    assert_eq!(hex::encode(keccak256(ROOT_SNAPSHOT_TYPE.as_bytes())), "89ea48c7462875da789f3b71d2db0f871106ce13c975b0e427e5b6997ca99dd9");
    let (l1, l2) = (leaf(&holder(1), 1_000_000_000), leaf(&holder(2), 2_632_393_019));
    assert_eq!(hex::encode(l1), "aea1ef8f718b5a7158d5af18c0568238846d8b99e7a5557919f8e0e1ae153eec");
    assert_eq!(hex::encode(l2), "e0366ff9010c4391454a8dbd8c26d7b989f6ef2d75ad12299731aa79a0a1c0b4");
    assert_eq!(hex::encode(pair(&l1, &l2)), "f913cf0f6f9955eab74e6cd623dcec1c1b17713d96d3d5c81c356f8d034fd67b");
    let bridge = crate::fill::parse20("0xa0Cb889707d426A7A386870A03bc70d1b0697598").unwrap();
    let s = RootSnapshot {
        root: pair(&l1, &l2),
        base_block: 30_000_900,
        total: 3_632_393_019,
        next_burn_index: 1_000_000,
        paused_until: 1_800_172_800,
        deadline: 1_800_021_600,
    };
    assert_eq!(hex::encode(root_snapshot_digest(31337, &bridge, &s)), "a85c315d08c5955951f1d5709dad2f6a02aac5009336e50fea1902a25bdcde41");
    assert_ne!(root_snapshot_digest(31337, &bridge, &RootSnapshot { paused_until: s.paused_until + 1, ..s }), root_snapshot_digest(31337, &bridge, &s));
}

// ---------------------------------------------------------------- the signing rule (§6 1-6, §11), on fixtures

const TOKEN: [u8; 20] = [0x70; 20];
const OLD_BRIDGE: [u8; 20] = [0x52; 20];
const MINTER: [u8; 20] = [0x5d; 20];
const BRIDGE: [u8; 20] = [0x2b; 20];
const A: [u8; 20] = [0x0a; 20];
const H: [u8; 20] = [0x0b; 20];
const C: [u8; 20] = [0x0c; 20];
const D: [u8; 20] = [0x0d; 20];
const FROM: u64 = 1_000;
const G0: u64 = 2_000;
const RECORDED: u64 = 3_000;
const B: u64 = 4_000;
const FINAL: u64 = 5_000;
const PAUSED_UNTIL: u64 = 1_800_172_800;
const N_G: u64 = 7;
const TIME_B: u64 = 1_800_000_000;

fn watched() -> Watched {
    Watched { token: TOKEN, old_bridge: OLD_BRIDGE, minter: MINTER, bridge: BRIDGE }
}

fn t(block: u64, from: [u8; 20], to: [u8; 20], value: u128) -> Event {
    Event::Transfer(Transfer { block, index: 0, from, to, value })
}

fn rec(block: u64, supply: u128) -> Event {
    Event::Record(Record { block, supply, paused_until: PAUSED_UNTIL }, 1)
}

/// The old wJTM's honest history: mints to A and H before G0, A pays C, H burns; the new bridge's initGenesis at G0,
/// the supply recorded at RECORDED; at B: A 700, H 1 500, C 300 (2 500).
fn honest_events() -> Vec<Event> {
    vec![
        t(1_100, [0; 20], A, 1_000),
        t(1_200, [0; 20], H, 2_000),
        t(1_300, A, C, 300),
        t(1_400, H, [0; 20], 500),
        Event::Genesis(G0, 2),
        rec(RECORDED, 2_500),
    ]
}

/// A scan that read `events` in blocks `FROM..=to`.
fn scan_of(mut events: Vec<Event>, to: u64) -> LogScan {
    let mut s = LogScan::new(watched(), FROM, DEFAULT_LOGS_WINDOW);
    events.sort_by_key(Event::key);
    s.apply(FROM, to, events);
    s
}

fn at_b(total_supply: u128) -> AtB {
    AtB { hash: [0xbb; 32], time: TIME_B, paused: true, paused_until: PAUSED_UNTIL, next_burn_index: N_G, total_supply }
}

fn endpoint(name: &str, events: Vec<Event>, at: AtB) -> EndpointAtB {
    EndpointAtB { name: name.into(), finalized: FINAL, scan: scan_of(events, FINAL).at(B).expect("read through B"), at }
}

fn honest_eps() -> Vec<EndpointAtB> {
    vec![endpoint("base_rpcs[0]", honest_events(), at_b(2_500)), endpoint("base_rpcs[1]", honest_events(), at_b(2_500))]
}

fn root_of_balances(b: &[([u8; 20], u128)]) -> [u8; 32] {
    root_of(&leaves_of(&b.iter().copied().collect())).unwrap()
}

fn honest_request() -> RootSnapshot {
    RootSnapshot {
        root: root_of_balances(&[(A, 700), (H, 1_500), (C, 300)]),
        base_block: B,
        total: 2_500,
        next_burn_index: N_G,
        paused_until: PAUSED_UNTIL,
        deadline: TIME_B + 3_600,
    }
}

fn mismatch(r: Result<(), Refusal>) -> &'static str {
    match r {
        Err(Refusal::Mismatch(m)) => m,
        other => panic!("not a MISMATCH: {other:?}"),
    }
}

fn not_ready(r: Result<(), Refusal>) -> String {
    match r {
        Err(Refusal::NotReady(m)) => m,
        other => panic!("not a NOT_READY: {other:?}"),
    }
}

#[test]
fn the_honest_root_at_b_is_signed() {
    let eps = honest_eps();
    assert_eq!(eps[0].scan.holders, 3);
    assert_eq!(eps[0].scan.sum, 2_500);
    assert_eq!(verdict(&honest_request(), &eps), Ok(()));
}

/// F-03 (§5, §13): a mint of old wJTM (a Transfer from 0x0) in [initGenesis ; B] is refused, even when the root, the
/// total and the supply at B all include it; a mint in [the last GenesisSupplyRecorded ; B] too (here a record made
/// before initGenesis, so that only that window holds the mint); the mints before both are the old bridge's own.
#[test]
fn a_mint_of_old_wjtm_since_init_genesis_or_since_the_last_record_is_refused() {
    let minted = |at: u64, genesis: u64, recorded: u64| {
        let mut ev: Vec<Event> = honest_events().into_iter().filter(|e| !matches!(e, Event::Genesis(..) | Event::Record(..))).collect();
        ev.extend([t(at, [0; 20], D, 10), Event::Genesis(genesis, 2), rec(recorded, 2_510)]);
        let req = RootSnapshot { root: root_of_balances(&[(A, 700), (H, 1_500), (C, 300), (D, 10)]), total: 2_510, ..honest_request() };
        verdict(&req, &[endpoint("e0", ev.clone(), at_b(2_510)), endpoint("e1", ev, at_b(2_510))])
    };
    assert_eq!(minted(1_500, G0, RECORDED), Ok(()), "a mint before initGenesis and before the record: the old bridge's");
    assert_eq!(mismatch(minted(2_500, G0, RECORDED)), "F-03: a mint of old wJTM between initGenesis and baseBlock");
    assert_eq!(mismatch(minted(G0, G0, RECORDED)), "F-03: a mint of old wJTM between initGenesis and baseBlock", "in initGenesis's block");
    assert_eq!(mismatch(minted(B, G0, RECORDED)), "F-03: a mint of old wJTM between initGenesis and baseBlock", "in block B");
    assert_eq!(
        mismatch(minted(3_200, 3_500, RECORDED)),
        "F-03: a mint of old wJTM between the last GenesisSupplyRecorded and baseBlock",
        "after the record, before initGenesis"
    );
    // no initGenesis read at or before B: refused
    let mut ev = honest_events();
    ev.retain(|e| !matches!(e, Event::Genesis(..)));
    let eps = [endpoint("e0", ev.clone(), at_b(2_500)), endpoint("e1", ev, at_b(2_500))];
    assert_eq!(mismatch(verdict(&honest_request(), &eps)), "no BridgeGenesis of the new bridge at or before baseBlock");
}

/// F-04: two endpoints that disagree (their logs, or what they say at B) are refused; one endpoint is not enough.
#[test]
fn two_endpoints_that_disagree_are_refused() {
    let req = honest_request();
    let mut more = honest_events();
    more.push(t(1_350, C, D, 1));
    let logs = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", more, at_b(2_500))];
    let why = not_ready(verdict(&req, &logs));
    assert!(why.contains("disagree") && why.contains("Transfer logs"), "{why}");
    let mut mint = honest_events();
    mint.push(t(1_600, [0; 20], D, 0));
    let mints = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", mint, at_b(2_500))];
    assert!(not_ready(verdict(&req, &mints)).contains("mints"));
    let supply = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", honest_events(), at_b(2_501))];
    assert!(not_ready(verdict(&req, &supply)).contains("state at baseBlock"));
    let pause = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", honest_events(), AtB { paused_until: PAUSED_UNTIL + 1, ..at_b(2_500) })];
    assert!(not_ready(verdict(&req, &pause)).contains("disagree"));
    let block = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", honest_events(), AtB { hash: [0xcc; 32], ..at_b(2_500) })];
    assert!(not_ready(verdict(&req, &block)).contains("block baseBlock itself"));
    let one = [endpoint("e0", honest_events(), at_b(2_500))];
    assert!(not_ready(verdict(&req, &one)).contains("two independent"));
    assert!(not_ready(verdict(&req, &[])).contains("two independent"));
}

/// §11: B at or below the finalized block of BOTH endpoints; §6 (1): B at or after the last GenesisSupplyRecorded.
#[test]
fn b_above_finalized_or_before_the_last_record_is_refused() {
    let req = honest_request();
    for i in 0..2 {
        let mut eps = honest_eps();
        eps[i].finalized = B - 1;
        assert!(not_ready(verdict(&req, &eps)).contains("above the finalized block"), "endpoint {i}");
        eps[i].finalized = B;
        assert_eq!(verdict(&req, &eps), Ok(()), "B = finalized");
    }
    // a record after B (one endpoint read it): B is before the last record
    let mut later = honest_events();
    later.push(rec(4_500, 2_500));
    let eps = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", later.clone(), at_b(2_500))];
    assert_eq!(mismatch(verdict(&req, &eps)), "baseBlock: before the last GenesisSupplyRecorded");
    // no record at or before B
    let mut none = honest_events();
    none.retain(|e| !matches!(e, Event::Record(..)));
    let eps = [endpoint("e0", none.clone(), at_b(2_500)), endpoint("e1", none, at_b(2_500))];
    assert_eq!(mismatch(verdict(&req, &eps)), "baseBlock: no GenesisSupplyRecorded at or before it");
    // B in the record's block: taken
    let eps = [endpoint("e0", honest_events(), at_b(2_500)), endpoint("e1", honest_events(), at_b(2_500))];
    assert_eq!(verdict(&req, &eps), Ok(()));
    // a scan that has not read through B: not ready
    assert!(matches!(scan_of(honest_events(), B - 1).at(B), Err(Refusal::NotReady(_))));
}

/// §6 (2), (3): each thing read at B, and the scan's own leaves, against the request.
#[test]
fn each_mismatch_at_b_is_refused() {
    let req = honest_request();
    let both = |at: AtB| [endpoint("e0", honest_events(), at), endpoint("e1", honest_events(), at)];
    assert_eq!(mismatch(verdict(&req, &both(AtB { paused: false, ..at_b(2_500) }))), "the old bridge is not paused at baseBlock");
    assert_eq!(mismatch(verdict(&req, &both(AtB { paused_until: PAUSED_UNTIL - 1, ..at_b(2_500) }))), "pausedUntil: not the old bridge's at baseBlock");
    assert_eq!(mismatch(verdict(&req, &both(AtB { next_burn_index: N_G + 1, ..at_b(2_500) }))), "nextBurnIndex: not the old bridge's at baseBlock");
    assert_eq!(mismatch(verdict(&req, &both(at_b(2_501)))), "total: not the old wJTM's totalSupply at baseBlock");
    assert_eq!(mismatch(verdict(&RootSnapshot { paused_until: PAUSED_UNTIL + 1, ..req }, &honest_eps())), "pausedUntil: not the old bridge's at baseBlock");
    assert_eq!(mismatch(verdict(&RootSnapshot { next_burn_index: N_G - 1, ..req }, &honest_eps())), "nextBurnIndex: not the old bridge's at baseBlock");
    assert_eq!(mismatch(verdict(&RootSnapshot { total: 2_499, ..req }, &honest_eps())), "total: not the old wJTM's totalSupply at baseBlock");
    // the logs read give another sum than the supply (the burn not read on either endpoint)
    let mut no_burn = honest_events();
    no_burn.retain(|e| !matches!(e, Event::Transfer(x) if x.to == [0; 20]));
    let eps = [endpoint("e0", no_burn.clone(), at_b(2_500)), endpoint("e1", no_burn, at_b(2_500))];
    assert_eq!(mismatch(verdict(&req, &eps)), "total: not the sum of the leaves at baseBlock");
    // another root
    assert_eq!(mismatch(verdict(&RootSnapshot { root: [9; 32], ..req }, &honest_eps())), "root: not the tree of the holders at baseBlock");
    let dup = RootSnapshot { root: root_of(&{
        let mut l = leaves_of(&[(A, 700), (H, 1_500), (C, 300)].into());
        l.push(*l.last().unwrap());
        l
    }).unwrap(), ..req };
    assert_eq!(mismatch(verdict(&dup, &honest_eps())), "root: not the tree of the holders at baseBlock");
}

/// §6 (2), the lead's decision 2 (19/12): depositRoot reverts PauseChanged unless the old bridge's pausedUntil is both
/// the last record's (recordedPausedUntil) and the signed one: a root is signed only when the last
/// GenesisSupplyRecorded's pausedUntil is the old bridge's at B, which is the request's.
#[test]
fn a_record_made_under_another_pause_than_the_one_at_b_is_refused() {
    let req = honest_request();
    let mut earlier = honest_events();
    for e in &mut earlier {
        if let Event::Record(r, _) = e {
            r.paused_until = PAUSED_UNTIL - 46 * 3600;
        }
    }
    let eps = [endpoint("e0", earlier.clone(), at_b(2_500)), endpoint("e1", earlier, at_b(2_500))];
    assert_eq!(mismatch(verdict(&req, &eps)), "pausedUntil: not the last GenesisSupplyRecorded's (depositRoot would revert PauseChanged)");
    // the record made again under the pause in force: signed
    assert_eq!(verdict(&req, &honest_eps()), Ok(()));
    // the request's pausedUntil is still the old bridge's at B
    assert_eq!(mismatch(verdict(&RootSnapshot { paused_until: PAUSED_UNTIL + 1, ..req }, &honest_eps())), "pausedUntil: not the old bridge's at baseBlock");
}

/// §6 (6): the deadline at most 6 h after the time of block B.
#[test]
fn the_deadline_is_at_most_6_hours_after_block_b() {
    let req = honest_request();
    assert_eq!(verdict(&RootSnapshot { deadline: TIME_B + DEADLINE_MAX_SECS, ..req }, &honest_eps()), Ok(()));
    assert_eq!(mismatch(verdict(&RootSnapshot { deadline: TIME_B + DEADLINE_MAX_SECS + 1, ..req }, &honest_eps())), "deadline: more than 6 h after baseBlock's time");
}

/// §5: the old bridge's fast lane checks no mint in [initGenesis ; snapshotBlock] with the same scan.
#[test]
fn no_mint_since_genesis_reads_the_same_scan() {
    assert_eq!(no_mint_since_genesis(&scan_of(honest_events(), FINAL), B), Ok(()));
    let mut ev = honest_events();
    ev.push(t(2_100, [0; 20], D, 10));
    let e = no_mint_since_genesis(&scan_of(ev.clone(), FINAL), B).unwrap_err();
    assert!(e.starts_with("F-03") && e.contains(&hex::encode(D)), "{e}");
    assert_eq!(no_mint_since_genesis(&scan_of(ev, FINAL), 2_099), Ok(()), "a mint after snapshotBlock is not in the window");
    assert!(no_mint_since_genesis(&scan_of(honest_events(), B - 1), B).unwrap_err().starts_with("NOT_READY"));
    let mut no_genesis = honest_events();
    no_genesis.retain(|e| !matches!(e, Event::Genesis(..)));
    assert!(no_mint_since_genesis(&scan_of(no_genesis, FINAL), B).unwrap_err().contains("BridgeGenesis"));
}

// ---------------------------------------------------------------- the scan on a Base endpoint (a mock)

fn word(x: u128) -> String {
    format!("0x{:064x}", x)
}

fn topic(a: &[u8; 20]) -> String {
    format!("0x{}{}", "00".repeat(12), hex::encode(a))
}

fn transfer_log(block: u64, index: u64, from: [u8; 20], to: [u8; 20], value: u128) -> Value {
    json!({"address": hex0x(&TOKEN), "topics": [TRANSFER_TOPIC, topic(&from), topic(&to)], "data": word(value),
           "blockNumber": format!("0x{block:x}"), "logIndex": format!("0x{index:x}"), "removed": false})
}

fn record_log(block: u64, supply: u128) -> Value {
    json!({"address": hex0x(&MINTER), "topics": [GENESIS_SUPPLY_RECORDED_TOPIC], "data": format!("{}{:064x}", word(supply), PAUSED_UNTIL),
           "blockNumber": format!("0x{block:x}"), "logIndex": "0x0", "removed": false})
}

fn genesis_log(block: u64) -> Value {
    json!({"address": hex0x(&BRIDGE), "topics": [BRIDGE_GENESIS_TOPIC, format!("0x{}", "ab".repeat(32))], "data": format!("0x{}", "00".repeat(96)),
           "blockNumber": format!("0x{block:x}"), "logIndex": "0x1", "removed": false})
}

/// One Base endpoint: its logs, its finalized block, the minter's N_G, the state at B; every request counted.
struct World {
    finalized: u64,
    n_g: u64,
    logs: Arc<Vec<(u64, Value)>>,
    total_supply: u128,
    /// The next eth_getLogs that fail.
    fail_logs: u32,
    /// Every eth_getLogs asked (from, to), failed or not.
    windows: Vec<(u64, u64)>,
    /// Every eth_call: (to, selector).
    calls: Vec<([u8; 20], [u8; 4])>,
    /// eth_getLogs from above this block wait for `release` (the scan is then running, inside a request).
    hold_above: Option<u64>,
    /// The new minter and bridge have code from this block (eth_getCode, rule (iii)).
    contracts_at: u64,
    /// The next eth_getCode that fail (a 429).
    fail_code: u32,
    held: u32,
}

struct Mock {
    w: Mutex<World>,
    released: Mutex<bool>,
    wake: Condvar,
}

impl Mock {
    fn new(logs: Arc<Vec<(u64, Value)>>, finalized: u64, total_supply: u128) -> Self {
        Mock {
            w: Mutex::new(World { finalized, n_g: 0, logs, total_supply, fail_logs: 0, windows: vec![], calls: vec![], hold_above: None, held: 0, contracts_at: 0, fail_code: 0 }),
            released: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn release(&self) {
        *lock(&self.released) = true;
        self.wake.notify_all();
    }
}

impl BaseRpc for Mock {
    fn rpc(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        match method {
            "eth_chainId" => Ok(json!("0x2105")),
            "eth_getBlockByNumber" => {
                let tag = params[0].as_str().unwrap_or_default().to_string();
                let n = if tag == "finalized" { lock(&self.w).finalized } else { crate::l1::hex_u64(&params[0])? };
                Ok(json!({"number": format!("0x{n:x}"), "hash": format!("0x{:064x}", 0xbbu128 << 64 | n as u128), "timestamp": format!("0x{:x}", TIME_B + (n - B.min(n)))}))
            }
            "eth_call" => {
                let to = crate::fill::parse20(params[0]["to"].as_str().unwrap_or_default())?;
                let data = hex::decode(params[0]["data"].as_str().unwrap_or_default().trim_start_matches("0x"))?;
                let sel: [u8; 4] = data[..4].try_into()?;
                let mut w = lock(&self.w);
                w.calls.push((to, sel));
                let is = |s: &str| sel == crate::l1::selector(s);
                let v: u128 = match () {
                    _ if to == MINTER && is("snapshotBurnIndex()") => w.n_g as u128,
                    _ if to == MINTER && is("oldToken()") => return Ok(json!(topic(&TOKEN))),
                    _ if to == MINTER && is("oldBridge()") => return Ok(json!(topic(&OLD_BRIDGE))),
                    _ if to == OLD_BRIDGE && is("paused()") => 1,
                    _ if to == OLD_BRIDGE && is("pausedUntil()") => PAUSED_UNTIL as u128,
                    _ if to == OLD_BRIDGE && is("nextBurnIndex()") => N_G as u128,
                    _ if to == TOKEN && is("totalSupply()") => w.total_supply,
                    _ => anyhow::bail!("eth_call not served: 0x{} {}", hex::encode(to), hex::encode(sel)),
                };
                Ok(json!(word(v)))
            }
            "eth_getCode" => {
                // the new minter and bridge have code from block `contracts_at` (rule (iii))
                let at = crate::l1::hex_u64(&params[1])?;
                let mut w = lock(&self.w);
                if w.fail_code > 0 {
                    w.fail_code -= 1;
                    anyhow::bail!("HTTP error from https://a.example.org/k: http/1.1 429 too many requests");
                }
                Ok(json!(if at >= w.contracts_at { "0x6080" } else { "0x" }))
            }
            "eth_getLogs" => {
                let from = crate::l1::hex_u64(&params[0]["fromBlock"])?;
                let to = crate::l1::hex_u64(&params[0]["toBlock"])?;
                let hold = {
                    let mut w = lock(&self.w);
                    w.windows.push((from, to));
                    if w.fail_logs > 0 {
                        w.fail_logs -= 1;
                        anyhow::bail!("429 Too Many Requests");
                    }
                    let hold = w.hold_above.is_some_and(|h| from > h);
                    if hold {
                        w.held += 1;
                    }
                    hold
                };
                if hold {
                    let mut released = lock(&self.released);
                    while !*released {
                        released = self.wake.wait(released).unwrap_or_else(|p| p.into_inner());
                    }
                }
                let logs = lock(&self.w).logs.clone();
                Ok(Value::Array(logs.iter().filter(|(b, _)| (from..=to).contains(b)).map(|(_, l)| l.clone()).collect()))
            }
            other => anyhow::bail!("{other} not served"),
        }
    }
}

fn honest_logs() -> Arc<Vec<(u64, Value)>> {
    Arc::new(vec![
        (1_100, transfer_log(1_100, 0, [0; 20], A, 1_000)),
        (1_200, transfer_log(1_200, 0, [0; 20], H, 2_000)),
        (1_300, transfer_log(1_300, 0, A, C, 300)),
        (1_400, transfer_log(1_400, 0, H, [0; 20], 500)),
        (G0, genesis_log(G0)),
        (RECORDED, record_log(RECORDED, 2_500)),
        (12_000, transfer_log(12_000, 3, C, D, 100)),
        (26_000, transfer_log(26_000, 0, A, D, 7)),
    ])
}

/// §6: the eth_getLogs window is halved on each error, never below 100; nothing is skipped, and a window read after the
/// errors is read at the size reached (the scan does not grow it back by itself).
#[test]
fn the_logs_window_halves_on_each_error_down_to_100() {
    let mock = Mock::new(honest_logs(), 25_000, 2_500);
    lock(&mock.w).fail_logs = 9;
    let scan = Mutex::new(LogScan::new(watched(), FROM, 10_000));
    for _ in 0..9 {
        assert!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).is_err());
    }
    assert_eq!(lock(&scan).window, LOGS_WINDOW_FLOOR);
    assert_eq!(lock(&scan).next, FROM, "nothing skipped");
    assert_eq!(cosigner_pass(&scan, &mock, 1).unwrap(), Pass::Behind);
    let sizes: Vec<u64> = lock(&mock.w).windows.iter().map(|(f, t)| t - f + 1).collect();
    assert_eq!(sizes, vec![10_000, 5_000, 2_500, 1_250, 625, 312, 156, 100, 100, 100]);
    assert!(lock(&mock.w).windows.iter().all(|(f, _)| *f == FROM), "the same blocks asked again");
    assert_eq!(lock(&scan).next, FROM + 100);
}

/// §6: the scan is incremental: a second pass reads only the blocks above the first's, the logs read are kept.
#[test]
fn a_second_pass_reads_only_the_new_blocks() {
    let mock = Mock::new(honest_logs(), 25_000, 2_500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 10_000));
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Caught);
    assert_eq!(lock(&mock.w).windows, vec![(1_000, 10_999), (11_000, 20_999), (21_000, 25_000)]);
    {
        let s = lock(&scan);
        assert_eq!((s.transfers.len(), s.records.len(), s.genesis.clone()), (5, 1, vec![G0]));
    }
    lock(&mock.w).windows.clear();
    lock(&mock.w).finalized = 32_000;
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Caught);
    assert_eq!(lock(&mock.w).windows, vec![(25_001, 32_000)], "only the new blocks");
    assert_eq!(lock(&scan).transfers.len(), 6, "the first pass's logs kept, the new one added");
    // nothing new: no window asked
    lock(&mock.w).windows.clear();
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Caught);
    assert!(lock(&mock.w).windows.is_empty());
    // a pass bounded to one window is behind
    let mock = Mock::new(honest_logs(), 25_000, 2_500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 10_000));
    assert_eq!(cosigner_pass(&scan, &mock, 1).unwrap(), Pass::Behind);
}

/// §6: the scan stops once the minter's snapshotBurnIndex is not 0 (the root is deposited): no log is read any more,
/// and a request is then refused.
#[test]
fn the_scan_stops_once_the_root_is_deposited() {
    let mock = Mock::new(honest_logs(), 25_000, 2_500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 10_000));
    assert_eq!(cosigner_pass(&scan, &mock, 1).unwrap(), Pass::Behind);
    lock(&mock.w).n_g = N_G;
    lock(&mock.w).windows.clear();
    lock(&mock.w).finalized = 40_000;
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Stopped);
    assert!(lock(&scan).stopped);
    assert!(lock(&mock.w).windows.is_empty(), "no log read once the root is deposited");
    let calls = lock(&mock.w).calls.len();
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Stopped);
    assert_eq!(lock(&mock.w).calls.len(), calls, "stopped for good: nothing asked");
    // the scanner refuses a request once an endpoint found the root deposited
    let m = Arc::new(Mock::new(honest_logs(), 25_000, 2_500));
    lock(&m.w).n_g = N_G;
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(20) };
    let rpcs: Vec<(String, Arc<dyn BaseRpc + Send + Sync>)> = vec![("e0".into(), m.clone()), ("e1".into(), m.clone())];
    let scanner = Scanner::spawn(rpcs, cfg).unwrap();
    let t0 = std::time::Instant::now();
    while !scanner.stopped() && t0.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(scanner.stopped(), "{}", scanner.status());
    assert_eq!(scanner.reads_at(B).unwrap_err(), Refusal::Mismatch("the root is already deposited (the minter's snapshotBurnIndex is not 0)"));
    assert!(lock(&m.w).windows.is_empty());
}

/// §6, §8 (Gardien): 300 dust holders and 50 000 receivers: the root is computed from the logs with NO eth_call per
/// address (every eth_call counted: none is a balanceOf, their number does not grow with the addresses), and the
/// request is answered while both scan threads are still running (each held inside an eth_getLogs past B).
#[test]
fn three_hundred_dust_and_fifty_thousand_receivers_need_no_eth_call_per_address_and_a_request_is_answered_during_the_scan() {
    const WHALE: [u8; 20] = [0xee; 20];
    let addr = |k: u32| -> [u8; 20] {
        let mut a = [0x31u8; 20];
        a[16..].copy_from_slice(&k.to_be_bytes());
        a
    };
    let supply: u128 = 1_000_000_000_000;
    let mut logs = vec![(1_000u64, transfer_log(1_000, 0, [0; 20], WHALE, supply))];
    let mut expected: BTreeMap<[u8; 20], u128> = BTreeMap::new();
    let mut whale = supply;
    for k in 0..50_300u32 {
        let (block, index) = (1_001 + u64::from(k / 100), u64::from(k % 100));
        let value = if k < 300 { 1 } else { 1_000 };
        logs.push((block, transfer_log(block, index, WHALE, addr(k), value)));
        expected.insert(addr(k), value);
        whale -= value;
    }
    expected.insert(WHALE, whale);
    logs.push((G0 + 4_000, genesis_log(G0 + 4_000)));
    logs.push((RECORDED + 4_000, record_log(RECORDED + 4_000, supply)));
    let b = 9_000;
    let logs = Arc::new(logs);
    let mocks: Vec<Arc<Mock>> = (0..2).map(|_| Arc::new(Mock::new(logs.clone(), 50_000, supply))).collect();
    for m in &mocks {
        lock(&m.w).hold_above = Some(10_999);
    }
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: 1_000, window: 10_000, pause: Duration::from_millis(20) };
    let rpcs: Vec<(String, Arc<dyn BaseRpc + Send + Sync>)> = mocks.iter().enumerate().map(|(i, m)| (format!("base_rpcs[{i}]"), m.clone() as Arc<dyn BaseRpc + Send + Sync>)).collect();
    let scanner = Scanner::spawn(rpcs, cfg).unwrap();
    let t0 = std::time::Instant::now();
    while !(scanner.read_to().iter().all(|r| r.is_some_and(|r| r >= b)) && mocks.iter().all(|m| lock(&m.w).held > 0)) && t0.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(mocks.iter().all(|m| lock(&m.w).held > 0), "both scans held in an eth_getLogs past B: {}", scanner.status());
    let key = crate::l1tx::HotKey::from_bytes(&[0x42; 32]).unwrap();
    let req = crate::cosign::SnapshotRootRequest {
        bridge: hex0x(&BRIDGE),
        chain_id: 8453,
        root: root_of(&leaves_of(&expected)).unwrap(),
        base_block: b,
        total: supply.to_string(),
        next_burn_index: N_G,
        paused_until: PAUSED_UNTIL,
        deadline: TIME_B + 3_600,
    };
    let r = 73_920;
    let answer = crate::cosign::answer_root(&key, 8453, &BRIDGE, r, Some(r), true, &req, &mut || Ok(crate::g_gates::Gate { name: "A", ..Default::default() }), &mut |at| scanner.reads_at(at), TIME_B);
    assert!(answer.signature.is_some(), "{answer:?} — {}", scanner.status());
    let sig: [u8; 65] = hex::decode(answer.signature.unwrap().trim_start_matches("0x")).unwrap().try_into().unwrap();
    let signed = req.snapshot().unwrap();
    assert_eq!(crate::cosign::signer_of(&root_snapshot_digest(8453, &BRIDGE, &signed), &sig).unwrap(), key.address());
    assert!(mocks.iter().all(|m| lock(&m.w).held > 0), "the scans were still running");
    for m in &mocks {
        let w = lock(&m.w);
        assert!(!w.calls.iter().any(|(_, s)| *s == crate::l1::selector("balanceOf(address)")), "no balanceOf");
        assert!(w.calls.len() <= 12, "{} eth_call for {} addresses: {:?}", w.calls.len(), expected.len(), w.calls);
        assert!(w.calls.iter().all(|(to, _)| [MINTER, OLD_BRIDGE, TOKEN].contains(to)), "only the contracts are asked");
    }
    for m in &mocks {
        m.release();
    }
}

// ---------------------------------------------------------------- F-04: the balances at B, for jg-snapshot

/// F-04 (jg-snapshot builds its leaves with the co-signer's own functions): the balances at the end of block B are
/// the scan's (the map [`LogScan::at`] builds its leaves from): the same leaves, root and sum; a scan not read through
/// B is NOT_READY.
#[test]
fn the_balances_at_b_are_the_scans_own_and_give_its_root() {
    let scan = scan_of(honest_events(), FINAL);
    let at = scan.at(B).expect("read through B");
    let balances = scan.balances_at(B);
    assert_eq!(balances, Ok(BTreeMap::from([(A, 700), (H, 1_500), (C, 300)])));
    let balances = balances.unwrap();
    assert_eq!(root_of(&leaves_of(&balances)), at.root);
    assert_eq!(balances.values().sum::<u128>(), at.sum);
    // after the two mints, before the payment and the burn
    assert_eq!(scan.balances_at(1_250), Ok(BTreeMap::from([(A, 1_000), (H, 2_000)])));
    assert!(matches!(scan_of(honest_events(), B - 1).balances_at(B), Err(Refusal::NotReady(_))));
}

// ---------------------------------------------------------------- the lead's item 4 (19/12): the co-signer's endpoints

/// A Base endpoint that never answers (down): its scan never starts.
struct Down;

impl BaseRpc for Down {
    fn rpc(&self, method: &str, _: Value) -> anyhow::Result<Value> {
        anyhow::bail!("{method}: connection refused")
    }
}

fn rpc_of<T: BaseRpc + Send + Sync + 'static>(r: Arc<T>) -> Arc<dyn BaseRpc + Send + Sync> {
    r
}

fn scanner_on(rpcs: Vec<(&str, Arc<dyn BaseRpc + Send + Sync>)>) -> Scanner {
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(20) };
    Scanner::spawn(rpcs.into_iter().map(|(n, r)| (n.to_string(), r)).collect(), cfg).unwrap()
}

/// Until the endpoints `live` (their indices) read through B.
fn wait_through_b(scanner: &Scanner, live: &[usize]) {
    let t0 = std::time::Instant::now();
    while !live.iter().all(|i| scanner.read_to()[*i].is_some_and(|r| r >= B)) && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(live.iter().all(|i| scanner.read_to()[*i].is_some_and(|r| r >= B)), "{}", scanner.status());
}

/// The co-signer's answer to the honest root at B (its node past R, gate A GREEN), on `scanner`'s reading.
fn answer_on(scanner: &Scanner) -> crate::cosign::Response {
    let key = crate::l1tx::HotKey::from_bytes(&[0x42; 32]).unwrap();
    let s = honest_request();
    let req = crate::cosign::SnapshotRootRequest {
        bridge: hex0x(&BRIDGE),
        chain_id: 8453,
        root: s.root,
        base_block: s.base_block,
        total: s.total.to_string(),
        next_burn_index: s.next_burn_index,
        paused_until: s.paused_until,
        deadline: s.deadline,
    };
    let r = 73_920;
    crate::cosign::answer_root(&key, 8453, &BRIDGE, r, Some(r), true, &req, &mut || Ok(crate::g_gates::Gate { name: "A", ..Default::default() }), &mut |at| scanner.reads_at(at), TIME_B)
}

/// Item 4 (the lead, 19/12): the co-signer takes Base as fast-run does: two endpoints at least read through B and
/// agree, none disagrees; one down (its scan never started) is set aside: 3 endpoints, 1 down, 2 that agree: signed.
/// With exactly 2 endpoints both are still needed: 1 down of 2, not signed (NOT_READY).
#[test]
fn three_endpoints_one_down_and_two_that_agree_sign() {
    let live: Vec<Arc<Mock>> = (0..2).map(|_| Arc::new(Mock::new(honest_logs(), 25_000, 2_500))).collect();
    let scanner = scanner_on(vec![("base_rpcs[0]", rpc_of(live[0].clone())), ("base_rpcs[1]", rpc_of(Arc::new(Down))), ("base_rpcs[2]", rpc_of(live[1].clone()))]);
    wait_through_b(&scanner, &[0, 2]);
    let a = answer_on(&scanner);
    assert!(a.signature.is_some(), "{a:?} — {}", scanner.status());
    let two = scanner_on(vec![("base_rpcs[0]", rpc_of(live[0].clone())), ("base_rpcs[1]", rpc_of(Arc::new(Down)))]);
    wait_through_b(&two, &[0]);
    let a = answer_on(&two);
    assert!(a.signature.is_none(), "{a:?}");
    let why = a.refusal.unwrap_or_default();
    assert!(why.starts_with("NOT_READY") && why.contains("two independent") && why.contains("base_rpcs[1]"), "{why}");
}

/// Item 4: 3 endpoints, 1 that disagrees (another Transfer before B): nothing signed (NOT_READY, the two named).
#[test]
fn three_endpoints_one_that_disagrees_sign_nothing() {
    let live: Vec<Arc<Mock>> = (0..2).map(|_| Arc::new(Mock::new(honest_logs(), 25_000, 2_500))).collect();
    let mut other = (*honest_logs()).clone();
    other.push((1_350, transfer_log(1_350, 0, C, D, 1)));
    other.sort_by_key(|(b, _)| *b);
    let other = Arc::new(Mock::new(Arc::new(other), 25_000, 2_500));
    let scanner = scanner_on(vec![("base_rpcs[0]", rpc_of(live[0].clone())), ("base_rpcs[1]", rpc_of(other)), ("base_rpcs[2]", rpc_of(live[1].clone()))]);
    wait_through_b(&scanner, &[0, 1, 2]);
    let a = answer_on(&scanner);
    assert!(a.signature.is_none(), "{a:?}");
    let why = a.refusal.unwrap_or_default();
    assert!(why.starts_with("MISMATCH") || (why.starts_with("NOT_READY") && why.contains("disagree") && why.contains("base_rpcs[1]")), "{why}");
}

/// n distinct leaves (the leaf of holder i + 1, amount i + 1).
fn many_leaves(n: usize) -> Vec<[u8; 32]> {
    (0..n as u32)
        .map(|i| {
            let mut h = [0u8; 20];
            h[16..].copy_from_slice(&(i + 1).to_be_bytes());
            leaf(&h, u128::from(i) + 1)
        })
        .collect()
}

/// The lead's decision (19/12, after the second review): every leaf's proof costs the tree once, not once a leaf
/// (`proof_of` rebuilt every level for each holder: n × (n − 1) pairs, O(n²) for `jg-snapshot build`). A tree of n
/// leaves has exactly n − 1 pairs (a promoted node hashes nothing).
#[test]
fn every_proof_of_a_tree_hashes_each_pair_once() {
    for n in [1usize, 2, 3, 7, 100, 1_000, 4_097] {
        let leaves = many_leaves(n);
        PAIRS_HASHED.with(|c| c.set(0));
        let proofs = proofs_of(&leaves);
        let hashed = PAIRS_HASHED.with(|c| c.get());
        assert_eq!(proofs.len(), n);
        assert_eq!(hashed, n as u64 - 1, "{n} leaves: {hashed} pairs hashed for every proof, the tree has {}", n - 1);
    }
}

/// Lock: `proofs_of` gives `proof_of` on trees of 1 to 1 000 leaves (every leaf up to 64 leaves; above, the first, the
/// middle and the last), and every proof of every tree of 1 to 1 000 leaves verifies against its root.
#[test]
fn proofs_of_is_proof_of_on_trees_of_1_to_1000_leaves() {
    let all = many_leaves(1_000);
    for n in 1..=1_000usize {
        let leaves = &all[..n];
        let root = root_of(leaves).expect("a root");
        let proofs = proofs_of(leaves);
        assert_eq!(proofs.len(), n);
        for (k, p) in proofs.iter().enumerate() {
            assert!(verify(p, &root, &leaves[k]), "{n} leaves: the proof of {k} does not verify");
        }
        let ks: Vec<usize> = if n <= 64 { (0..n).collect() } else { vec![0, n / 2, n - 1] };
        for k in ks {
            assert_eq!(proofs[k], proof_of(leaves, k), "{n} leaves, leaf {k}");
        }
    }
}

// ---------------------------------------------------------------- the scan kept between runs (the lead, 19/12)

/// The binding of the co-signer's fixtures: Base mainnet's chain, the four contracts, FROM, an endpoint's URL.
fn binding(endpoint: &str) -> ScanBinding {
    ScanBinding { chain_id: 8453, watched: watched(), from: FROM, endpoint: endpoint.to_string() }
}

/// The honest scan read through FINAL, its reads bounded by `finalized`.
fn honest_scan(finalized: u64) -> Mutex<LogScan> {
    Mutex::new(LogScan { finalized: Some(finalized), ..scan_of(honest_events(), FINAL) })
}

fn state_in(path: &std::path::Path) -> ScanStateFile {
    serde_json::from_slice(&std::fs::read(path).expect("a state file")).expect("a state")
}

/// The lead's decision (19/12): a scan state is bound to Base's chain, the four contracts watched, the scan's first
/// block and the endpoint (its URL as given), and read back only whole: a state bound to another chain, another old
/// wJTM, old bridge, minter or bridge, another first block or another endpoint, an unknown version or an unreadable
/// file is refused, said, set aside (the audit U-01), and the scan starts again from its first block. The state of the right binding
/// is resumed OVERLAP blocks before its next.
#[test]
fn a_state_bound_to_another_endpoint_chain_contracts_or_first_block_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let url = "https://a.example.org/k";
    let write = || {
        let mut f = StateFile::new(dir.path(), binding(url));
        f.keep(&honest_scan(FINAL), &mut |_| {}).expect("written");
        f.path
    };
    let path = write();
    assert!(path.exists(), "the state written");
    let start = |b: ScanBinding| {
        let mut said = Vec::new();
        let scan = StateFile::new(dir.path(), b).start(10_000, None, &mut |l| said.push(l.to_string())).expect("resumed or from its first block");
        (scan, said.join(" | "))
    };
    // the same binding: resumed
    let (scan, said) = start(binding(url));
    assert_eq!(scan.next, FINAL + 1 - OVERLAP, "{said}");
    assert!(scan.overlap.is_some() && said.contains("resumed"), "{said}");
    // never read at B before its overlap is read again
    assert!(matches!(scan.at(B), Err(Refusal::NotReady(m)) if m.contains("again first")), "{:?}", scan.at(B));
    let other = |name: &str, b: ScanBinding, why: &str| {
        let path = write();
        if b.endpoint != url {
            std::fs::copy(&path, state_path(dir.path(), &b.endpoint)).unwrap();
        }
        let (refused_path, first) = (state_path(dir.path(), &b.endpoint), b.from);
        let (scan, said) = start(b);
        assert!(said.contains("REFUSED") && said.contains(why), "{name}: {said}");
        assert_eq!((scan.next, scan.transfers.len(), scan.overlap.is_none()), (first, 0, true), "{name}: from its first block");
        assert!(!refused_path.exists(), "{name}: the refused state set aside");
    };
    other("chain", ScanBinding { chain_id: 84532, ..binding(url) }, "chain 8453, not 84532");
    for (k, w) in [
        Watched { token: [0x71; 20], ..watched() },
        Watched { old_bridge: [0x53; 20], ..watched() },
        Watched { minter: [0x5e; 20], ..watched() },
        Watched { bridge: [0x2c; 20], ..watched() },
    ]
    .into_iter()
    .enumerate()
    {
        other(&format!("contract {k}"), ScanBinding { watched: w, ..binding(url) }, "bound to the old wJTM");
    }
    other("first block", ScanBinding { from: FROM - 1, ..binding(url) }, "first block 1000, not 999");
    other("endpoint", binding("https://b.example.net/k"), "another Base endpoint");
    // an unknown version, an unreadable file
    let version_2 = String::from_utf8(std::fs::read(write()).unwrap()).unwrap().replacen("\"version\":1", "\"version\":2", 1);
    for (name, bytes, why) in [("version", version_2.into_bytes(), "version 2"), ("unreadable", b"{\"state\": {\"version\": 1".to_vec(), "unreadable")] {
        std::fs::write(&path, bytes).unwrap();
        let (scan, said) = start(binding(url));
        assert!(said.contains("REFUSED") && said.contains(why), "{name}: {said}");
        assert_eq!(scan.next, FROM, "{name}");
        assert!(!path.exists(), "{name}: set aside");
    }
}

/// The lead's decision (19/12): a state covers finalized blocks only. It is never written with `next` above the
/// finalized block its reads were bounded by (an error, no file), the co-signer's pass records the finalized block it
/// read, and a file whose `next` is above its `finalized` (its sha256 recomputed) is refused when read back.
#[test]
fn a_state_never_holds_next_above_the_finalized_block() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = StateFile::new(dir.path(), binding("https://a.example.org/k"));
    // read through FINAL, its reads bounded by B: refused, nothing written
    let e = f.keep(&honest_scan(B), &mut |_| {}).err().map(|e| format!("{e:#}"));
    assert!(e.as_deref().is_some_and(|e| e.contains("above the finalized block")), "{e:?}");
    assert!(!f.path.exists(), "nothing written");
    // no finalized block read: nothing written either
    let unbounded = Mutex::new(scan_of(honest_events(), FINAL));
    assert!(f.keep(&unbounded, &mut |_| {}).is_err() && !f.path.exists());
    // at its finalized block: written, next = finalized + 1
    f.keep(&honest_scan(FINAL), &mut |_| {}).expect("written");
    let s = state_in(&f.path);
    assert_eq!((s.state.next, s.state.finalized), (FINAL + 1, FINAL));
    // a file above its finalized block, its sha256 recomputed: refused
    let mut above = s.clone();
    above.state.finalized = B;
    above.sha256 = above.state.sha256();
    std::fs::write(&f.path, serde_json::to_vec(&above).unwrap()).unwrap();
    let mut said = Vec::new();
    let scan = StateFile::new(dir.path(), binding("https://a.example.org/k")).start(10_000, None, &mut |l| said.push(l.to_string())).expect("resumed or from its first block");
    assert_eq!(scan.next, FROM, "{said:?}");
    assert!(said.iter().any(|l| l.contains("REFUSED") && l.contains("finalized")), "{said:?}");
    // the co-signer's pass: its reads bounded by the endpoint's finalized block, recorded; the state written there
    let mock = Mock::new(honest_logs(), 25_000, 2_500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 10_000));
    assert_eq!(cosigner_pass(&scan, &mock, WINDOWS_PER_PASS).unwrap(), Pass::Caught);
    assert_eq!(lock(&scan).finalized, Some(25_000));
    let mut f = StateFile::new(dir.path(), binding("https://b.example.net/k"));
    f.keep(&scan, &mut |_| {}).expect("written");
    let s = state_in(&f.path).state;
    assert_eq!((s.next, s.finalized), (25_001, 25_000));
}

static RESTARTED_SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn restarted_log(line: &str) {
    lock(&RESTARTED_SAID).push(line.to_string());
}

/// The lead's decision (19/12): `[cosign] scan_state_dir` keeps the co-signer's scans across a restart of jg-relay.
/// A second Scanner on the same directory reads again only the OVERLAP before each state's next and the tail (never
/// the old wJTM's logs from its first block), and its readings at B are a fresh scan's; the states are 0600.
#[test]
fn a_restarted_scanner_resumes_from_its_state_and_reads_only_the_overlap_and_the_tail() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let urls = vec!["https://a.example.org/k".to_string(), "https://b.example.net/k".to_string()];
    let keep = || Some(ScanKeep { dir: dir.path().to_path_buf(), urls: urls.clone(), log: restarted_log });
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(20) };
    let rpcs = |m: &[Arc<Mock>]| -> Vec<(String, Arc<dyn BaseRpc + Send + Sync>)> {
        m.iter().enumerate().map(|(i, m)| (format!("base_rpcs[{i}]"), m.clone() as Arc<dyn BaseRpc + Send + Sync>)).collect()
    };
    let mocks = |finalized: u64| -> Vec<Arc<Mock>> { (0..2).map(|_| Arc::new(Mock::new(honest_logs(), finalized, 2_500))).collect() };
    // the first run: both endpoints read up to their finalized block 25 000, their states written
    let first = mocks(25_000);
    let scanner = Scanner::spawn_kept(rpcs(&first), cfg, keep()).unwrap();
    let paths: Vec<std::path::PathBuf> = urls.iter().map(|u| state_path(dir.path(), u)).collect();
    let saved = || paths.iter().all(|p| std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<ScanStateFile>(&b).ok()).is_some_and(|f| f.state.next == 25_001));
    let t0 = std::time::Instant::now();
    while !saved() && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(saved(), "{}", scanner.status());
    for p in &paths {
        assert_eq!(std::fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600, "{}", p.display());
    }
    drop(scanner);
    // the restart: Base final up to 32 000; a fresh scanner without state beside it
    let (second, fresh_mocks) = (mocks(32_000), mocks(32_000));
    let resumed = Scanner::spawn_kept(rpcs(&second), cfg, keep()).unwrap();
    let fresh = Scanner::spawn(rpcs(&fresh_mocks), cfg).unwrap();
    let t0 = std::time::Instant::now();
    while !(resumed.reads_at(B).is_ok() && fresh.reads_at(B).is_ok()) && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let r = resumed.reads_at(B);
    assert!(r.is_ok(), "{r:?} — {}", resumed.status());
    assert_eq!(r, fresh.reads_at(B), "the resumed readings at B are a fresh scan's");
    for m in &second {
        let w = lock(&m.w).windows.clone();
        assert_eq!(w, vec![(25_001 - OVERLAP, 32_000)], "only the overlap and the tail read");
    }
    for m in &fresh_mocks {
        assert_eq!(lock(&m.w).windows.first().map(|w| w.0), Some(FROM), "a fresh scan reads from the first block");
    }
    assert!(lock(&RESTARTED_SAID).iter().any(|l| l.contains("base_rpcs[0]") && l.contains("resumed")), "{:?}", lock(&RESTARTED_SAID));
}

/// The lead's decision (20/12, rule (iii)): a state read before the new minter and bridge were deployed (a prescan
/// with addresses to be linked) is linked to the deployed ones by `start_relinking` only if (i) it holds no log of a
/// minter or bridge (no GenesisSupplyRecorded, no BridgeGenesis), (ii) its old wJTM and old bridge are the binding's
/// (the minter's own, read by watched_of), (iii) the endpoint says the new minter and bridge had no code at the
/// state's finalized block. Else refused and every block read again. `start` never links.
#[test]
fn a_state_read_before_the_new_contracts_is_linked_to_them_only_without_their_logs_and_code() {
    let dir = tempfile::tempdir().unwrap();
    let url = "https://a.example.org/k";
    let early = Watched { minter: [0x01; 20], bridge: [0x02; 20], ..watched() };
    let write = |w: Watched, scan: LogScan| {
        let mut f = StateFile::new(dir.path(), ScanBinding { watched: w, ..binding(url) });
        f.keep(&Mutex::new(scan), &mut |_| {}).expect("written");
    };
    let before_g0 = || {
        let mut s = LogScan { watched: early, ..scan_of(honest_events().into_iter().filter(|e| matches!(e, Event::Transfer(_))).collect(), 1_900) };
        s.finalized = Some(1_900);
        s
    };
    let start = |b: ScanBinding, code_at: &dyn Fn(u64) -> Result<(), Unresumed>, relink: bool| {
        let mut said = Vec::new();
        let mut f = StateFile::new(dir.path(), b);
        let scan = if relink { f.start_relinking(10_000, None, code_at, &mut |l| said.push(l.to_string())) } else { f.start(10_000, None, &mut |l| said.push(l.to_string())) }.expect("resumed or from its first block");
        (scan, said.join(" | "))
    };
    let none = |_: u64| -> Result<(), Unresumed> { Ok(()) };
    // linked: resumed with the deployed contracts, its overlap read again with them
    write(early, before_g0());
    let asked = std::cell::Cell::new(None);
    let (scan, said) = start(binding(url), &|at| { asked.set(Some(at)); Ok(()) }, true);
    assert_eq!(asked.get(), Some(1_900), "the new contracts' code asked at the state's finalized block");
    assert!(said.contains("linked") && scan.overlap.is_some() && scan.watched == watched(), "{said}");
    assert_eq!(scan.next, FROM, "{said}");
    // `start` never links
    write(early, before_g0());
    let (scan, said) = start(binding(url), &none, false);
    assert!(said.contains("REFUSED") && scan.next == FROM && scan.overlap.is_none(), "{said}");
    // (iii) code at the state's finalized block: refused
    write(early, before_g0());
    let (scan, said) = start(binding(url), &|at| Err(Unresumed::Refused(format!("the new bridge has code at block {at}"))), true);
    assert!(said.contains("REFUSED") && said.contains("has code at block 1900") && scan.overlap.is_none(), "{said}");
    // (i) a state that holds a GenesisSupplyRecorded or a BridgeGenesis: refused
    write(early, LogScan { watched: early, finalized: Some(FINAL), ..scan_of(honest_events(), FINAL) });
    let (scan, said) = start(binding(url), &none, true);
    assert!(said.contains("REFUSED") && said.contains("holds logs of its minter or bridge") && scan.overlap.is_none(), "{said}");
    // (ii) another old wJTM or old bridge: refused
    for w in [Watched { token: [0x71; 20], ..early }, Watched { old_bridge: [0x53; 20], ..early }] {
        write(w, LogScan { watched: w, ..before_g0() });
        let (scan, said) = start(binding(url), &none, true);
        assert!(said.contains("REFUSED") && said.contains("bound to the old wJTM") && scan.overlap.is_none(), "{said}");
    }
}


static LINKED_SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn linked_log(line: &str) {
    lock(&LINKED_SAID).push(line.to_string());
}

/// The lead's decision (20/12): the co-signer's path on the day — each co-signer prescans on its own machine with
/// addresses to be linked (0x01…, 0x02…), then starts jg-relay with `[cosign] scan_state_dir`. Its Scanner links
/// each state to the deployed minter and bridge by rule (iii) (their code absent at the state's finalized block, asked
/// on that endpoint) and reads at B what a fresh scan reads; a state read past the deployment (code present there) is
/// refused and every block read again.
#[test]
fn a_restarted_scanner_links_a_prescan_state_to_the_deployed_contracts_by_rule_iii() {
    let urls = vec!["https://a.example.org/k".to_string(), "https://b.example.net/k".to_string()];
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(20) };
    let rpcs = |m: &[Arc<Mock>]| -> Vec<(String, Arc<dyn BaseRpc + Send + Sync>)> {
        m.iter().enumerate().map(|(i, m)| (format!("base_rpcs[{i}]"), m.clone() as Arc<dyn BaseRpc + Send + Sync>)).collect()
    };
    let mocks = |contracts_at: u64| -> Vec<Arc<Mock>> {
        (0..2)
            .map(|_| {
                let m = Arc::new(Mock::new(honest_logs(), 32_000, 2_500));
                lock(&m.w).contracts_at = contracts_at;
                m
            })
            .collect()
    };
    let early = Watched { minter: [0x01; 20], bridge: [0x02; 20], ..watched() };
    let fresh_mocks = mocks(1_950);
    let fresh = Scanner::spawn(rpcs(&fresh_mocks), cfg).unwrap();
    for (contracts_at, linked) in [(1_950, true), (1_800, false)] {
        let dir = tempfile::tempdir().unwrap();
        for u in &urls {
            let mut s = LogScan { watched: early, ..scan_of(honest_events().into_iter().filter(|e| matches!(e, Event::Transfer(_))).collect(), 1_900) };
            s.finalized = Some(1_900);
            StateFile::new(dir.path(), ScanBinding { watched: early, ..binding(u) }).keep(&Mutex::new(s), &mut |_| {}).expect("written");
        }
        lock(&LINKED_SAID).clear();
        let second = mocks(contracts_at);
        let resumed = Scanner::spawn_kept(rpcs(&second), cfg, Some(ScanKeep { dir: dir.path().to_path_buf(), urls: urls.clone(), log: linked_log })).unwrap();
        let t0 = std::time::Instant::now();
        while !(resumed.reads_at(B).is_ok() && fresh.reads_at(B).is_ok()) && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let r = resumed.reads_at(B);
        assert!(r.is_ok(), "{r:?} — {}", resumed.status());
        assert_eq!(r, fresh.reads_at(B), "contracts at {contracts_at}: the readings at B are a fresh scan's");
        let said = lock(&LINKED_SAID).clone();
        for i in 0..2 {
            let name = format!("base_rpcs[{i}]");
            if linked {
                assert!(said.iter().any(|l| l.contains(&name) && l.contains("linked to the deployed minter and bridge")), "{name}: {said:?}");
            } else {
                assert!(said.iter().any(|l| l.contains(&name) && l.contains("REFUSED") && l.contains("has code at block 1900")), "{name}: {said:?}");
            }
        }
        drop(resumed);
    }
}

/// The files set aside beside `path` (`<its name>.refused-…`), their bytes, in the order of their names.
fn set_aside(path: &std::path::Path) -> Vec<Vec<u8>> {
    let prefix = format!("{}.refused-", path.file_name().unwrap().to_str().unwrap());
    let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)))
        .map(|e| e.path())
        .collect();
    names.sort();
    names.iter().map(|p| std::fs::read(p).unwrap()).collect()
}

/// The audit U-01 (the lead, 20/12): a refused state is never deleted. It is set aside beside it, byte for byte
/// (`scan-….json.refused-<unix time>`; a second one in the same second under another name), said, and the scan starts
/// again from its first block; a state discarded by its overlap read again is set aside the same way.
#[test]
fn a_refused_or_discarded_state_is_set_aside_byte_for_byte_never_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let url = "https://a.example.org/k";
    let path = state_path(dir.path(), url);
    let write = || {
        StateFile::new(dir.path(), binding(url)).keep(&honest_scan(FINAL), &mut |_| {}).expect("written");
        std::fs::read(&path).unwrap()
    };
    let mut said = Vec::new();
    // refused (another first block): set aside, the scan from its first block
    let bytes = write();
    let scan = StateFile::new(dir.path(), ScanBinding { from: FROM - 1, ..binding(url) }).start(10_000, None, &mut |l| said.push(l.to_string())).expect("resumed or from its first block");
    assert_eq!(scan.next, FROM - 1, "{said:?}");
    assert!(!path.exists(), "{said:?}");
    assert_eq!(set_aside(&path), vec![bytes.clone()], "set aside byte for byte: {said:?}");
    assert!(said.iter().any(|l| l.contains("REFUSED") && l.contains("set aside")), "{said:?}");
    // a second refusal at once: another name, the first one kept
    write();
    let _ = StateFile::new(dir.path(), ScanBinding { from: FROM - 1, ..binding(url) }).start(10_000, None, &mut |l| said.push(l.to_string())).expect("resumed or from its first block");
    assert_eq!(set_aside(&path), vec![bytes.clone(), bytes.clone()], "{said:?}");
    // discarded by its overlap read again: set aside, nothing written in its place
    write();
    let discarded = Mutex::new(LogScan { discarded: Some("the overlap read again differs".into()), finalized: Some(FINAL), ..LogScan::new(watched(), FROM, 10_000) });
    StateFile::new(dir.path(), binding(url)).keep(&discarded, &mut |l| said.push(l.to_string())).expect("nothing to write");
    assert!(!path.exists(), "{said:?}");
    assert_eq!(set_aside(&path).len(), 3, "{said:?}");
}

static LINK_RETRY_SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn link_retry_log(line: &str) {
    lock(&LINK_RETRY_SAID).push(line.to_string());
}

/// The audit U-01 (the lead, 20/12): a read that fails while a co-signer links its prescan state (one eth_getCode
/// answered 429) is no refusal: the pass fails, the state is left as it is, and the next pass links it (no REFUSED, no
/// file set aside), the readings at B a fresh scan's.
#[test]
fn a_scanner_whose_link_read_fails_once_asks_again_and_links_its_state() {
    let urls = vec!["https://a.example.org/k".to_string(), "https://b.example.net/k".to_string()];
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(5) };
    let rpcs = |m: &[Arc<Mock>]| -> Vec<(String, Arc<dyn BaseRpc + Send + Sync>)> {
        m.iter().enumerate().map(|(i, m)| (format!("base_rpcs[{i}]"), m.clone() as Arc<dyn BaseRpc + Send + Sync>)).collect()
    };
    let mocks = |fail_code: u32| -> Vec<Arc<Mock>> {
        (0..2)
            .map(|_| {
                let m = Arc::new(Mock::new(honest_logs(), 32_000, 2_500));
                (lock(&m.w).contracts_at, lock(&m.w).fail_code) = (1_950, fail_code);
                m
            })
            .collect()
    };
    let early = Watched { minter: [0x01; 20], bridge: [0x02; 20], ..watched() };
    let dir = tempfile::tempdir().unwrap();
    for u in &urls {
        let mut s = LogScan { watched: early, ..scan_of(honest_events().into_iter().filter(|e| matches!(e, Event::Transfer(_))).collect(), 1_900) };
        s.finalized = Some(1_900);
        StateFile::new(dir.path(), ScanBinding { watched: early, ..binding(u) }).keep(&Mutex::new(s), &mut |_| {}).expect("written");
    }
    let fresh_mocks = mocks(0);
    let fresh = Scanner::spawn(rpcs(&fresh_mocks), cfg).unwrap();
    let second = mocks(1);
    let resumed = Scanner::spawn_kept(rpcs(&second), cfg, Some(ScanKeep { dir: dir.path().to_path_buf(), urls: urls.clone(), log: link_retry_log })).unwrap();
    let t0 = std::time::Instant::now();
    while !(resumed.reads_at(B).is_ok() && fresh.reads_at(B).is_ok()) && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let r = resumed.reads_at(B);
    assert!(r.is_ok(), "{r:?} — {}", resumed.status());
    assert_eq!(r, fresh.reads_at(B));
    let said = lock(&LINK_RETRY_SAID).clone();
    assert!(!said.iter().any(|l| l.contains("REFUSED")), "{said:?}");
    for (i, u) in urls.iter().enumerate() {
        let name = format!("base_rpcs[{i}]");
        assert!(said.iter().any(|l| l.contains(&name) && l.contains("linked to the deployed minter and bridge")), "{name}: {said:?}");
        assert!(set_aside(&state_path(dir.path(), u)).is_empty(), "{name}: {said:?}");
    }
}

/// The lead's decision (20/12): the state the Sepolia prescan wrote on 20/12 at 00:53 (binary 312af40,
/// V174SEP2/prescan/state/scan-6dbd0deb51a5f497.json, copied byte for byte) is resumed as it is by this build: the same
/// format, the same sha256, the same binding. 35 h of scan are never refused for a format change.
#[test]
fn a_state_written_by_the_sepolia_prescan_of_312af40_is_resumed_as_it_is() {
    const WRITTEN: &str = r#"{"state":{"version":1,"chain_id":84532,"token":"0x485eaa805398a076f0cc27dfc51dd27f1cf71315","old_bridge":"0x3b1c5c35c52a8daba3c6f8b7481d2ee25e27a4ce","minter":"0x5c4277dbc537ac4aa5ae7281d7cbb54b9c76c882","bridge":"0xae5952212001469156b823ca6844816be1d6492f","from":60843869,"endpoint":"https://sepolia.base.org","next":60929869,"finalized":74001086,"transfers":[],"records":[],"genesis":[]},"sha256":"0xae0b074557bb4800cbb378c027135b8678437cba077cdd68fefe10256119e08c"}"#;
    let dir = tempfile::tempdir().unwrap();
    let url = "https://sepolia.base.org";
    assert_eq!(state_path(dir.path(), url).file_name().unwrap(), "scan-6dbd0deb51a5f497.json", "the same file name for the same URL");
    std::fs::write(state_path(dir.path(), url), WRITTEN).unwrap();
    let a = |h: &str| crate::fill::parse20(h).unwrap();
    let w = Watched {
        token: a("0x485eaA805398A076F0CC27DfC51dd27f1cf71315"),
        old_bridge: a("0x3B1c5C35C52a8dabA3C6f8B7481D2ee25e27a4cE"),
        minter: a("0x5C4277DbC537ac4aa5AE7281D7Cbb54B9c76c882"),
        bridge: a("0xaE5952212001469156B823ca6844816BE1d6492f"),
    };
    let mut said = Vec::new();
    let b = ScanBinding { chain_id: 84532, watched: w, from: 60_843_869, endpoint: url.to_string() };
    let scan = StateFile::new(dir.path(), b).start_relinking(200, Some(74_100_000), &|_| Err(Unresumed::Refused("never asked: the same contracts".into())), &mut |l| said.push(l.to_string())).expect("resumed");
    assert!(said.iter().any(|l| l.contains("resumed")) && !said.iter().any(|l| l.contains("REFUSED")), "{said:?}");
    assert_eq!((scan.next, scan.window), (60_929_869 - OVERLAP, 200), "{said:?}");
}

/// The lead's decision (20/12; measured on the prescans: advance halves the window on any error, for good): the
/// co-signer's Scanner, which runs between the deployment and B, puts its window back after a failure that is not a
/// refusal of the range (here three 429), so it reads on at the window it was given; it waits `pause` times the
/// failures in a row (at most 10 times), and a pass that read on starts that count again.
#[test]
fn a_scanner_keeps_its_window_through_failures_that_are_not_range_refusals() {
    let cfg = ScanConfig { chain_id: 8453, minter: MINTER, bridge: BRIDGE, from: FROM, window: 10_000, pause: Duration::from_millis(5) };
    let m = Arc::new(Mock::new(honest_logs(), 32_000, 2_500));
    lock(&m.w).fail_logs = 3;
    let scanner = Scanner::spawn(vec![("base_rpcs[0]".to_string(), m.clone() as Arc<dyn BaseRpc + Send + Sync>)], cfg).unwrap();
    let t0 = std::time::Instant::now();
    while scanner.read_to() != vec![Some(32_000)] && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(scanner.read_to(), vec![Some(32_000)], "{}", scanner.status());
    let windows = lock(&m.w).windows.clone();
    let read: Vec<(u64, u64)> = windows[3..].to_vec();
    assert_eq!(read, vec![(1_000, 10_999), (11_000, 20_999), (21_000, 30_999), (31_000, 32_000)], "the window of 10 000 blocks kept: {windows:?}");
    assert_eq!(crate::snapshot::retry_wait(Duration::from_secs(30), 3), Duration::from_secs(90));
    assert_eq!(crate::snapshot::retry_wait(Duration::from_secs(30), 25), Duration::from_secs(300));
}

// ---- 22/12 (the lead): N windows asked at once, each on its own Tor circuit ----

/// [`Mock`] asked on circuits: each circuit an `eth_getLogs` came on kept; the windows from `limited` answered drpc's
/// "Public endpoint rate limit" once each; a window holding `broken` fails every time; a range over `max_range` refused
/// as drpc refuses it (typed).
struct Circuits {
    inner: Mock,
    circuits: Mutex<Vec<usize>>,
    limited: Mutex<Vec<u64>>,
    broken: Option<u64>,
    max_range: Option<u64>,
}

impl Circuits {
    fn new(inner: Mock) -> Self {
        Circuits { inner, circuits: Mutex::new(vec![]), limited: Mutex::new(vec![]), broken: None, max_range: None }
    }
}

impl BaseRpc for Circuits {
    fn rpc(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.inner.rpc(method, params)
    }

    fn rpc_on(&self, circuit: usize, method: &str, params: Value) -> anyhow::Result<Value> {
        if method == "eth_getLogs" {
            let from = crate::l1::hex_u64(&params[0]["fromBlock"])?;
            let to = crate::l1::hex_u64(&params[0]["toBlock"])?;
            lock(&self.circuits).push(circuit);
            if self.max_range.is_some_and(|m| to - from + 1 > m) {
                lock(&self.inner.w).windows.push((from, to));
                return Err(anyhow::Error::new(crate::rpc::RpcErrorAnswer {
                    said: "eth_getLogs: ranges over 100 blocks are not supported on free plan".into(),
                    message: "ranges over 100 blocks are not supported on free plan".into(),
                }));
            }
            let mut limited = lock(&self.limited);
            if let Some(i) = limited.iter().position(|b| *b == from) {
                limited.remove(i);
                lock(&self.inner.w).windows.push((from, to));
                return Err(anyhow::Error::new(crate::rpc::RpcErrorAnswer {
                    said: "eth_getLogs: You reached Public endpoint rate limit, please upgrade to paid plan".into(),
                    message: "You reached Public endpoint rate limit, please upgrade to paid plan".into(),
                }));
            }
            drop(limited);
            if self.broken.is_some_and(|b| (from..=to).contains(&b)) {
                lock(&self.inner.w).windows.push((from, to));
                anyhow::bail!("the endpoint failed on {from}..={to}");
            }
        }
        self.inner.rpc(method, params)
    }
}

/// The windows of a parallel read are asked on circuits 1..=N at once and applied in block order: the same scan as one
/// window after the other.
#[test]
fn parallel_windows_are_asked_on_their_own_circuits_and_applied_in_block_order() {
    let one = Mock::new(honest_logs(), 25_000, 2_500);
    let serial = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    advance(&serial, &one, 25_000, 1_000).unwrap();
    let c = Circuits::new(Mock::new(honest_logs(), 25_000, 2_500));
    let scan = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    assert_eq!(advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 1_000).unwrap(), 25);
    let (a, b) = (lock(&serial), lock(&scan));
    assert_eq!((b.next, b.transfers.clone(), b.records.clone(), b.genesis.clone()), (a.next, a.transfers.clone(), a.records.clone(), a.genesis.clone()));
    let mut used = lock(&c.circuits).clone();
    used.sort_unstable();
    used.dedup();
    assert_eq!(used, vec![1, 2, 3, 4]);
    // at most max_windows windows applied
    let c = Circuits::new(Mock::new(honest_logs(), 25_000, 2_500));
    let scan = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    assert_eq!(advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 6).unwrap(), 6);
    assert_eq!(lock(&scan).next, FROM + 6_000);
}

/// A window refused for the endpoint's rate limit is asked again after a pause: no failure, the window not halved.
#[test]
fn a_rate_limited_window_is_asked_again_never_a_failure_nor_a_smaller_window() {
    let c = Circuits::new(Mock::new(honest_logs(), 25_000, 2_500));
    lock(&c.limited).extend([5_000, 5_000, 9_000]);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    assert_eq!(advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 1_000).unwrap(), 25);
    assert_eq!({ let s = lock(&scan); (s.next, s.window) }, (25_001, 1_000));
    assert_eq!(lock(&c.inner.w).windows.iter().filter(|w| **w == (5_000, 5_999)).count(), 3);
}

/// A window that fails: the windows before it are applied, none after it (no hole); the window is halved as by
/// [`advance`] (the caller sets it back on a failure that is no refusal of the range).
#[test]
fn a_failed_window_keeps_the_windows_before_it_and_none_after_it() {
    let mut c = Circuits::new(Mock::new(honest_logs(), 25_000, 2_500));
    c.broken = Some(3_500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    assert!(advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 1_000).is_err());
    assert_eq!(lock(&scan).next, 3_000, "1 000..=2 999 applied, 3 000.. asked again later, 4 000.. not applied");
    assert!(lock(&scan).transfers.iter().all(|t| t.block < 3_000));
}

/// A refusal of the range: the error says it ([`range_too_large`]), the window halved, nothing applied from it on.
#[test]
fn a_refusal_of_the_range_in_parallel_halves_the_window() {
    let mut c = Circuits::new(Mock::new(honest_logs(), 25_000, 2_500));
    c.max_range = Some(500);
    let scan = Mutex::new(LogScan::new(watched(), FROM, 1_000));
    let e = advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 1_000).unwrap_err();
    assert!(range_too_large(&e), "{e:#}");
    assert_eq!({ let s = lock(&scan); (s.next, s.window) }, (FROM, 500));
    assert_eq!(advance_parallel(&scan, &c, 4, Duration::ZERO, 25_000, 1_000).unwrap(), 49);
    assert_eq!(lock(&scan).next, 25_001);
}
