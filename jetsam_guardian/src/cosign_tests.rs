use super::*;
use crate::checkpoint::Deposit;
use crate::fill::FoundDeposit;
use crate::relayer::{deposits_upto, honest};
use crate::testkit;
use std::cell::RefCell;

/// The bridge genesis's locked height of these tests.
const GL: u64 = 10;

fn rep(b: u8) -> [u8; 32] {
    [b; 32]
}

fn w(x: u64) -> [u8; 32] {
    let mut o = [0u8; 32];
    o[24..].copy_from_slice(&x.to_be_bytes());
    o
}

/// checkpoint_tests.rs's vector checkpoint (its id 2df73af4…, pinned there).
fn vector_checkpoint() -> Checkpoint {
    Checkpoint {
        height: 130,
        cum_work: w(0x1234),
        headers_digest: rep(0x11),
        deposit_root: rep(0x22),
        deposit_count: 3,
        anchor_root: rep(0x33),
        locked_height: 122,
        tip_block_id: rep(0x44),
        locked_block_id: rep(0x55),
        locked_cum_work: w(0x1200),
    }
}

/// Values computed on 2026-12-15 with `cast abi-encode` / `cast keccak` (foundry), independently of this
/// crate: domain "Jetsam Bridge" "3", chain 8453, bridge 0x7777…77; parent 0x6666…66.
#[test]
fn the_digest_matches_the_contract_encoding() {
    let bridge = [0x77u8; 20];
    assert_eq!(hex::encode(domain_separator(8453, &bridge)), "e9f51292e950c84175b3e2e5a11a15ac8a2f91721848851dd77bcfb2db613936");
    assert_eq!(
        hex::encode(digest(8453, &bridge, &rep(0x66), &vector_checkpoint())),
        "cf04faba03a392da5735fae0d1025bb517c6984f03acb092459381052dddf706"
    );
}

#[test]
fn the_digest_binds_the_chain_the_bridge_the_parent_and_the_checkpoint() {
    let (b, p, cp) = ([0x77u8; 20], rep(0x66), vector_checkpoint());
    let d = digest(8453, &b, &p, &cp);
    assert_ne!(d, digest(84532, &b, &p, &cp));
    assert_ne!(d, digest(8453, &[0x78; 20], &p, &cp));
    assert_ne!(d, digest(8453, &b, &rep(0x67), &cp));
    let mut other = cp;
    other.deposit_count += 1;
    assert_ne!(d, digest(8453, &b, &p, &other));
}

#[test]
fn a_signature_recovers_to_its_key_with_v_27_or_28_and_a_low_s() {
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let d = digest(8453, &[0x77; 20], &rep(0x66), &vector_checkpoint());
    let sig = sign(&key, &d);
    assert!(sig[64] == 27 || sig[64] == 28);
    // low s: s <= n / 2
    let half_n = hex::decode("7fffffffffffffffffffffffffffffff5d576e7357a4501ddfe92f46681b20a0").unwrap();
    assert!(sig[32..64] <= half_n[..]);
    assert_eq!(signer_of(&d, &sig).unwrap(), key.address());
    let mut bad = sig;
    bad[64] = 29;
    assert!(signer_of(&d, &bad).is_err());
}

// ---------------------------------------------------------------- verdict

fn dep(h: u64, r: u8, amount: u64, c: &Chain) -> FoundDeposit {
    let mut txid = [r; 32];
    txid[..8].copy_from_slice(&h.to_be_bytes());
    FoundDeposit { height: h, group: 0, block_id: c.id_at(h).unwrap(), txid, recipient: [r; 20], amount, block_ts: 0 }
}

/// A chain of 60 blocks; every body of ]GL ; 60] read; deposits at 15 (two), 22 and 40.
fn setup() -> (Chain, BTreeMap<u64, Body>) {
    let c = testkit::chain(60, 1);
    let mut index = BTreeMap::new();
    for h in GL + 1..=60 {
        let deposits = match h {
            15 => vec![dep(15, 1, 5_000_000, &c), dep(15, 2, 7_000_000, &c)],
            22 => vec![dep(22, 3, 1_000_000, &c)],
            40 => vec![dep(40, 4, 9_000_000, &c)],
            _ => vec![],
        };
        index.insert(h, Body::Read { block_id: c.id_at(h).unwrap(), deposits });
    }
    (c, index)
}

fn found(index: &BTreeMap<u64, Body>) -> BTreeMap<u64, Vec<FoundDeposit>> {
    index
        .iter()
        .filter_map(|(h, b)| match b {
            Body::Read { deposits, .. } if !deposits.is_empty() => Some((*h, deposits.clone())),
            _ => None,
        })
        .collect()
}

/// The relayer's own honest checkpoint of tip `t` (every deposit of ]GL ; L]).
fn honest_at(c: &Chain, index: &BTreeMap<u64, Body>, t: u64) -> Checkpoint {
    let l = c.locked_height(t).unwrap();
    let deps: Vec<Deposit> = deposits_upto(&found(index), GL, l);
    honest(c, GL, t, &deps).unwrap()
}

#[test]
fn the_relayers_honest_checkpoint_is_signed() {
    let (c, index) = setup();
    for t in [30, 48, 60] {
        let cp = honest_at(&c, &index, t);
        assert_eq!(verdict(&c, &index, GL, &cp, &[]), Ok(()), "tip {t}");
    }
    assert!(honest_at(&c, &index, 60).deposit_count == 4);
}

#[test]
fn each_field_of_the_checkpoint_is_checked() {
    let (c, index) = setup();
    let good = honest_at(&c, &index, 60);
    let cases: [(&str, fn(&mut Checkpoint)); 9] = [
        ("tipBlockId", |x| x.tip_block_id = [9; 32]),
        ("lockedBlockId", |x| x.locked_block_id = [9; 32]),
        ("cumWork", |x| x.cum_work[31] ^= 1),
        ("lockedCumWork", |x| x.locked_cum_work[31] ^= 1),
        ("headersDigest", |x| x.headers_digest = [9; 32]),
        ("anchorRoot", |x| x.anchor_root = [9; 32]),
        ("depositCount", |x| x.deposit_count += 1),
        ("depositRoot", |x| x.deposit_root = [9; 32]),
        ("lockedHeight", |x| x.locked_height -= 1),
    ];
    for (field, f) in cases {
        let mut cp = good;
        f(&mut cp);
        assert_eq!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::Mismatch(field)), "{field}");
    }
}

/// A checkpoint of another branch (same heights, other blocks) is never signed, even with more work.
#[test]
fn another_branchs_checkpoint_is_refused() {
    let (c, index) = setup();
    let mut fork = c.clone();
    fork.truncate_above(45);
    testkit::extend(&mut fork, 15, 9, 19);
    let mut findex = index.clone();
    for h in 46..=60 {
        findex.insert(h, Body::Read { block_id: fork.id_at(h).unwrap(), deposits: vec![] });
    }
    let theirs = honest_at(&fork, &findex, 60);
    assert_eq!(verdict(&c, &index, GL, &theirs, &[]), Err(Refusal::Mismatch("tipBlockId")));
}

#[test]
fn a_tip_above_this_nodes_chain_waits() {
    let (c, index) = setup();
    let mut ahead = c.clone();
    testkit::extend(&mut ahead, 5, 1, 20);
    let cp = honest_at(&ahead, &index, 65);
    assert!(matches!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::NotReady(_))));
}

#[test]
fn an_unread_missing_or_foreign_body_waits() {
    let (c, mut index) = setup();
    let cp = honest_at(&c, &index, 60);
    let saved = index.remove(&33).unwrap();
    assert!(matches!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::NotReady(_))), "unread");
    index.insert(33, Body::Missing { block_id: c.id_at(33).unwrap(), reason: "not served".into() });
    assert!(matches!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::NotReady(_))), "missing");
    index.insert(33, Body::Read { block_id: [0xee; 32], deposits: vec![] });
    assert!(matches!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::NotReady(_))), "another block's body");
    index.insert(33, saved);
    assert_eq!(verdict(&c, &index, GL, &cp, &[]), Ok(()));
    // a body above L is not needed
    index.remove(&60);
    assert_eq!(verdict(&c, &index, GL, &cp, &[]), Ok(()));
}

/// A block an operator acknowledged as unknown (D41) counts as read with no deposit, as for the relayer.
#[test]
fn an_acknowledged_body_counts_as_read() {
    let (c, mut index) = setup();
    index.insert(33, Body::Acknowledged { block_id: c.id_at(33).unwrap(), reason: "operator".into() });
    let cp = honest_at(&c, &index, 60);
    assert_eq!(verdict(&c, &index, GL, &cp, &[]), Ok(()));
}

/// C1: a point that leaves out deposit blocks (its proof lists the others) is signed with the same omitted
/// heights; without them its root is not this signer's.
#[test]
fn omitted_deposit_blocks_are_honoured_and_bounded() {
    let (c, index) = setup();
    let l = c.locked_height(60).unwrap();
    let (deps, _) = tree_of(&found(&index), GL, l, &[22]);
    let cp = honest(&c, GL, 60, &deps).unwrap();
    assert_eq!(cp.deposit_count, 3);
    assert_eq!(verdict(&c, &index, GL, &cp, &[22]), Ok(()));
    assert_eq!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::Mismatch("depositCount")));
    // an omitted body need not be read
    let mut idx = index.clone();
    idx.remove(&22);
    assert_eq!(verdict(&c, &idx, GL, &cp, &[22]), Ok(()));
    // omitted heights outside ]GL ; L] are refused
    assert_eq!(verdict(&c, &index, GL, &cp, &[22, GL]), Err(Refusal::Mismatch("omitted")));
    assert_eq!(verdict(&c, &index, GL, &cp, &[22, l + 1]), Err(Refusal::Mismatch("omitted")));
}

#[test]
fn a_checkpoint_locked_at_or_below_the_genesis_is_refused() {
    let (c, index) = setup();
    let mut cp = honest_at(&c, &index, 60);
    cp.locked_height = GL;
    assert_eq!(verdict(&c, &index, GL, &cp, &[]), Err(Refusal::Mismatch("lockedHeight")));
}

// ---------------------------------------------------------------- the service

const BRIDGE: [u8; 20] = [0x77; 20];

fn request(cp: Checkpoint) -> Request {
    Request { bridge: format!("0x{}", hex::encode(BRIDGE)), chain_id: 8453, parent: rep(0x66), checkpoint: cp, omitted: vec![] }
}

#[test]
fn the_service_signs_its_chains_checkpoint_with_its_own_bridge_and_chain_id() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let r = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut PastR::default(), &mut FakeNode::v174());
    assert_eq!(r.refusal, None);
    assert_eq!(r.signer, Some(format!("0x{}", hex::encode(key.address()))));
    let sig: [u8; 65] = hex::decode(r.signature.unwrap().trim_start_matches("0x")).unwrap().try_into().unwrap();
    assert_eq!(signer_of(&digest(8453, &BRIDGE, &rep(0x66), &cp), &sig).unwrap(), key.address());
}

#[test]
fn the_service_refuses_another_bridge_another_chain_no_genesis_or_a_chain_still_read() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let mut other = request(cp);
    other.bridge = format!("0x{}", hex::encode([0x78u8; 20]));
    assert!(answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &other, &mut PastR::default(), &mut FakeNode::v174()).refusal.unwrap().starts_with("MISMATCH"));
    let mut chain = request(cp);
    chain.chain_id = 84532;
    assert!(answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &chain, &mut PastR::default(), &mut FakeNode::v174()).refusal.unwrap().starts_with("MISMATCH"));
    let r = answer(&key, 8453, &BRIDGE, &c, &index, None, true, &request(cp), &mut PastR::default(), &mut FakeNode::v174());
    assert!(r.refusal.unwrap().starts_with("NOT_READY") && r.signature.is_none());
    let r = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), false, &request(cp), &mut PastR::default(), &mut FakeNode::v174());
    assert!(r.refusal.unwrap().starts_with("NOT_READY") && r.signature.is_none());
    let mut bad = cp;
    bad.deposit_root = [9; 32];
    let r = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(bad), &mut PastR::default(), &mut FakeNode::v174());
    assert_eq!(r.refusal.as_deref(), Some("MISMATCH depositRoot"));
    assert!(r.signature.is_none());
}

#[test]
fn a_request_round_trips_through_json() {
    let (c, index) = setup();
    let mut req = request(honest_at(&c, &index, 60));
    req.omitted = vec![22];
    let text = serde_json::to_string(&req).unwrap();
    assert_eq!(serde_json::from_str::<Request>(&text).unwrap(), req);
    assert!(serde_json::from_str::<Request>(&text.replacen('{', "{\"sign_anything\":true,", 1)).is_err(), "unknown fields refused");
}

fn post(body: &str) -> Vec<u8> {
    format!("POST /cosign HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes()
}

#[test]
fn the_http_reader_takes_one_bounded_post_cosign() {
    let body = read_request(&mut std::io::Cursor::new(post("{\"a\":1}"))).unwrap();
    assert_eq!(body, b"{\"a\":1}");
    let get = b"GET /cosign HTTP/1.1\r\nContent-Length: 0\r\n\r\n".to_vec();
    assert!(read_request(&mut std::io::Cursor::new(get)).is_err(), "only POST");
    let other = b"POST /admin HTTP/1.1\r\nContent-Length: 0\r\n\r\n".to_vec();
    assert!(read_request(&mut std::io::Cursor::new(other)).is_err(), "only /cosign");
    let no_len = b"POST /cosign HTTP/1.1\r\n\r\n".to_vec();
    assert!(read_request(&mut std::io::Cursor::new(no_len)).is_err(), "no Content-Length");
    let huge = format!("POST /cosign HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_REQUEST_BYTES + 1).into_bytes();
    assert!(read_request(&mut std::io::Cursor::new(huge)).is_err(), "a body too long");
    let mut endless = b"POST /cosign HTTP/1.1\r\n".to_vec();
    endless.extend(std::iter::repeat_n(b'x', 9 * 1024));
    assert!(read_request(&mut std::io::Cursor::new(endless)).is_err(), "headers too long");
    let short = b"POST /cosign HTTP/1.1\r\nContent-Length: 10\r\n\r\n{}".to_vec();
    assert!(read_request(&mut std::io::Cursor::new(short)).is_err(), "a body cut short");
    let resp = String::from_utf8(http_response(200, "{}")).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n") && resp.ends_with("\r\n\r\n{}") && resp.contains("Content-Length: 2"));
}

/// v1.7.4 (c): a lock refused is no start, checked before the key file is even opened.
#[test]
fn a_refused_lock_is_no_start() {
    let none = std::path::Path::new("/nonexistent/cosign.key");
    let refuse_stack = || -> std::io::Result<usize> { Err(std::io::Error::from_raw_os_error(libc::ENOMEM)) };
    let stack_ok = || -> std::io::Result<usize> { Ok(0) };
    let lock_ok = |_: *const u8, _: usize| -> std::io::Result<()> { Ok(()) };
    let refuse = |_: *const u8, _: usize| -> std::io::Result<()> { Err(std::io::Error::from_raw_os_error(libc::EPERM)) };
    let e = LockedSigner::spawn_with(none, refuse_stack, lock_ok).err().unwrap().to_string();
    assert!(e.contains("stack refused") && e.contains("does not start"), "{e}");
    let e = LockedSigner::spawn_with(none, stack_ok, refuse).err().unwrap().to_string();
    assert!(e.contains("key's page refused") && e.contains("does not start"), "{e}");
    let e = LockedSigner::spawn_with(none, stack_ok, lock_ok).err().unwrap().to_string();
    assert!(e.contains("/nonexistent/cosign.key"), "{e}");
}

// ---------------------------------------------------------------- v1.7.4 G2: the snapshot

/// `SnapshotMinter.snapshotDigest(holders, listedTotal, deadline)` of the contract (F4 with its deadline, 17/12): the
/// domain of the bridge of `SnapshotMint.t.sol` (0xc7183455a4C133Ae270771860664b6B7ec320bB1, chain 31337), holders
/// 0x11…, 0x22…, 0x33…, listedTotal 53 612 393 019, deadline 1 797 600 000 — the vector computed with cast.
#[test]
fn the_snapshot_digest_is_the_contracts() {
    let bridge = crate::fill::parse20("0xc7183455a4C133Ae270771860664b6B7ec320bB1").unwrap();
    assert_eq!(hex::encode(domain_separator(31337, &bridge)), "290eb24fac70f2cbfd07de69d01b35d1baeb97c875afc5c690977fe039cac274");
    assert_eq!(SNAPSHOT_TYPE, "Snapshot(bytes32 holders,uint256 listedTotal,uint64 deadline)");
    let holders = [[0x11u8; 20], [0x22; 20], [0x33; 20]];
    assert_eq!(hex::encode(snapshot_digest(31337, &bridge, &holders, 53_612_393_019, 1_797_600_000)), SNAPSHOT_VECTOR);
}
const SNAPSHOT_VECTOR: &str = "8548f9e6f34d1c05c5b44a4a4db53194fada0622c58c4820436ac23e289cb532";

const T: u64 = 1_797_500_000; // the Base block's time read
const SUPPLY: u128 = 53_704_393_019;

fn snap_req(holders: &[[u8; 20]], listed_total: u128, deadline: u64) -> SnapshotRequest {
    SnapshotRequest {
        bridge: "0x1111111111111111111111111111111111111111".into(),
        chain_id: 8453,
        holders: holders.iter().map(|h| format!("0x{}", hex::encode(h))).collect(),
        listed_total: listed_total.to_string(),
        deadline,
    }
}

/// Base as read at one block: the old bridge paused, `balances` (also every known receiver), the supply.
fn view(balances: &[([u8; 20], u128)], supply: u128) -> SnapshotView {
    SnapshotView {
        block: 71_200_000,
        time: T,
        old_paused: true,
        total_supply: supply,
        balances: balances.iter().copied().collect(),
        known: balances.iter().map(|(a, _)| *a).collect(),
    }
}

const A: [u8; 20] = [0x0a; 20];
const B: [u8; 20] = [0x0b; 20];
const C: [u8; 20] = [0x0c; 20];
fn honest_view() -> SnapshotView {
    view(&[(A, 3_704_393_019), (B, 49_981_000_000), (C, 19_000_000)], SUPPLY)
}
fn honest_req() -> SnapshotRequest {
    snap_req(&[A, B, C], SUPPLY, T + 3_600)
}

/// The co-signer signs the snapshot only at or above R (its own node's tip), caught up; never before R.
#[test]
fn the_snapshot_is_signed_only_from_r_on() {
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let bridge = [0x11u8; 20];
    let req = honest_req();
    let base = Ok(honest_view());
    let r = 73_920;
    let before = answer_snapshot(&key, 8453, &bridge, r - 1, Some(r), true, &req, &base);
    assert_eq!(before.signature, None);
    assert!(before.refusal.as_deref().unwrap().starts_with("NOT_READY before R"), "{before:?}");
    let behind = answer_snapshot(&key, 8453, &bridge, r, Some(r), false, &req, &base);
    assert!(behind.refusal.as_deref().unwrap().starts_with("NOT_READY"));
    let at = answer_snapshot(&key, 8453, &bridge, r, Some(r), true, &req, &base);
    let sig: [u8; 65] = hex::decode(at.signature.unwrap().trim_start_matches("0x")).unwrap().try_into().unwrap();
    assert_eq!(signer_of(&snapshot_digest(8453, &bridge, &[A, B, C], SUPPLY, T + 3_600), &sig).unwrap(), key.address());
    assert!(answer_snapshot(&key, 8453, &bridge, r + 10_000, Some(r), true, &req, &base).signature.is_some());
    let unread = answer_snapshot(&key, 8453, &bridge, r, Some(r), true, &req, &Err("eth_call failed".into()));
    assert!(unread.signature.is_none() && unread.refusal.unwrap().starts_with("NOT_READY"), "Base not read: no signature");
}

/// No switch to this bridge in the build, another bridge or chain, a list the contract refuses (i): no signature.
#[test]
fn a_snapshot_the_contract_would_refuse_is_never_signed() {
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let bridge = [0x11u8; 20];
    let base = Ok(honest_view());
    let refused = |tip, r, req: &SnapshotRequest| answer_snapshot(&key, 8453, &bridge, tip, r, true, req, &base).signature.is_none();
    let ok = honest_req();
    assert!(refused(100, None, &ok), "no R in this build for this bridge");
    assert!(refused(100, Some(50), &SnapshotRequest { chain_id: 1, ..ok.clone() }));
    assert!(refused(100, Some(50), &SnapshotRequest { bridge: "0x2222222222222222222222222222222222222222".into(), ..ok.clone() }));
    assert!(refused(100, Some(50), &snap_req(&[], SUPPLY, T + 60)), "empty");
    assert!(refused(100, Some(50), &snap_req(&[B, A, C], SUPPLY, T + 60)), "not ascending");
    assert!(refused(100, Some(50), &snap_req(&[A, A, B, C], SUPPLY, T + 60)), "twice");
    assert!(refused(100, Some(50), &snap_req(&[[0u8; 20], A, B, C], SUPPLY, T + 60)), "the zero address");
    assert!(refused(100, Some(50), &SnapshotRequest { listed_total: "12x".into(), ..ok.clone() }), "not an amount");
    let many: Vec<[u8; 20]> = (1..=257u32).map(|i| { let mut a = [0u8; 20]; a[16..].copy_from_slice(&i.to_be_bytes()); a }).collect();
    assert!(refused(100, Some(50), &snap_req(&many, SUPPLY, T + 60)), "more than 256");
    assert!(!refused(100, Some(50), &ok));
}

/// (v): the old bridge must be paused at the block read.
#[test]
fn snapshot_v_the_old_bridge_paused_at_the_block_read() {
    let mut v = honest_view();
    assert_eq!(check_snapshot_on_base(&[A, B, C], SUPPLY, T + 60, &v), Ok(()));
    v.old_paused = false;
    assert!(check_snapshot_on_base(&[A, B, C], SUPPLY, T + 60, &v).unwrap_err().contains("not paused"));
}

/// The deadline (Base time of the block read, never this host's clock): after it, at most 2 h after it.
#[test]
fn snapshot_the_deadline_is_after_the_base_time_read_and_within_2_hours() {
    let v = honest_view();
    let c = |d| check_snapshot_on_base(&[A, B, C], SUPPLY, d, &v);
    assert_eq!(c(T + 1), Ok(()));
    assert_eq!(c(T + SNAPSHOT_DEADLINE_MAX_SECS), Ok(()), "2 h exactly");
    assert!(c(T + SNAPSHOT_DEADLINE_MAX_SECS + 1).unwrap_err().contains("deadline"), "beyond 2 h");
    assert!(c(T).unwrap_err().contains("deadline"), "already reached");
    assert!(c(T - 1).unwrap_err().contains("deadline"), "already passed");
}

/// (ii): the listed balances sum to listed_total, exactly.
#[test]
fn snapshot_ii_the_listed_balances_sum_to_the_signed_total() {
    let v = honest_view();
    assert!(check_snapshot_on_base(&[A, B, C], SUPPLY + 1, T + 60, &v).unwrap_err().contains("listed_total"), "one too many");
    assert!(check_snapshot_on_base(&[A, B, C], SUPPLY - 1, T + 60, &v).unwrap_err().contains("listed_total"), "one too few");
    // a listed address it has no balance for: not read, never assumed 0
    let mut w = v.clone();
    w.balances.remove(&C);
    w.known.remove(&C);
    assert!(check_snapshot_on_base(&[A, B, C], SUPPLY, T + 60, &w).unwrap_err().starts_with("NOT_READY"));
}

/// (iii): listed_total + 1 wJTM covers the supply.
#[test]
fn snapshot_iii_the_signed_total_covers_the_supply_within_1_wjtm() {
    let dust = view(&[(A, 3_704_393_019), (B, 49_981_000_000)], SUPPLY); // C's 19 wJTM read nowhere
    let total = 3_704_393_019 + 49_981_000_000;
    assert!(check_snapshot_on_base(&[A, B], total, T + 60, &dust).unwrap_err().contains("supply"), "19 wJTM short");
    let one = view(&[(A, 3_704_393_019), (B, 49_981_000_000)], total + SNAPSHOT_TOLERANCE);
    assert_eq!(check_snapshot_on_base(&[A, B], total, T + 60, &one), Ok(()), "1 wJTM short: the contract's tolerance");
    let more = view(&[(A, 3_704_393_019), (B, 49_981_000_000)], total + SNAPSHOT_TOLERANCE + 1);
    assert!(check_snapshot_on_base(&[A, B], total, T + 60, &more).is_err());
}

/// (iv): every address that ever received old wJTM and holds some is listed — the "forgotten holder" an inflated
/// listed_total would otherwise hide (the contract's `test_f4_an_inflated_signed_total_never_mints_more_…`).
#[test]
fn snapshot_iv_no_holder_seen_on_base_is_left_out() {
    let v = honest_view();
    // A and B forgotten, C listed with a total inflated to cover the supply: refused, A named
    let e = check_snapshot_on_base(&[C], SUPPLY, T + 60, &v).unwrap_err();
    assert!(e.contains("listed_total") || e.contains(&hex::encode(A)), "{e}");
    let mut w = v.clone();
    w.balances.insert([0x0d; 20], 5);
    w.known.insert([0x0d; 20]);
    w.total_supply += 5;
    let e = check_snapshot_on_base(&[A, B, C], SUPPLY, T + 60, &w).unwrap_err();
    assert!(e.contains(&hex::encode([0x0d; 20])), "a holder of 5 µJTM left out is named: {e}");
    // a known receiver that holds nothing now need not be listed; a listed address holding nothing is fine
    let mut z = v.clone();
    z.balances.insert([0x0d; 20], 0);
    z.known.insert([0x0d; 20]);
    assert_eq!(check_snapshot_on_base(&[A, B, C], SUPPLY, T + 60, &z), Ok(()));
    assert_eq!(check_snapshot_on_base(&[A, B, C, [0x0d; 20]], SUPPLY, T + 60, &z), Ok(()));
}

/// (iv)'s scan: every receiver of the old wJTM, window by window, never past what was read; an error skips nothing.
#[test]
fn the_holder_scan_reads_every_window_once_and_skips_nothing() {
    let mut scan = HolderScan::new([0x77; 20], 100);
    let asked = RefCell::new(Vec::new());
    let mut fail_at = Some(100 + 2 * HOLDER_SCAN_WINDOW);
    let mut r = |from: u64, to: u64| -> anyhow::Result<Vec<[u8; 20]>> {
        if Some(from) == fail_at {
            fail_at = None;
            anyhow::bail!("eth_getLogs failed");
        }
        asked.borrow_mut().push((from, to));
        Ok(vec![[(from % 251) as u8 + 1; 20], [0u8; 20]])
    };
    let upto = 100 + 3 * HOLDER_SCAN_WINDOW + 5;
    assert!(!scan.advance(upto, 1, &mut r).unwrap(), "one window per call here");
    assert_eq!(scan.next, 100 + HOLDER_SCAN_WINDOW);
    assert!(scan.advance(upto, 10, &mut r).is_err(), "the third window fails");
    assert_eq!(scan.next, 100 + 2 * HOLDER_SCAN_WINDOW, "nothing skipped past the failure");
    assert!(scan.advance(upto, 10, &mut r).unwrap());
    assert_eq!(scan.next, upto + 1);
    assert_eq!(*asked.borrow(), vec![
        (100, 100 + HOLDER_SCAN_WINDOW - 1),
        (100 + HOLDER_SCAN_WINDOW, 100 + 2 * HOLDER_SCAN_WINDOW - 1),
        (100 + 2 * HOLDER_SCAN_WINDOW, 100 + 3 * HOLDER_SCAN_WINDOW - 1),
        (100 + 3 * HOLDER_SCAN_WINDOW, upto),
    ]);
    assert!(!scan.seen.contains(&[0u8; 20]), "the zero address (mints) is no holder");
    assert_eq!(scan.seen.len(), 4);
    assert!(scan.advance(upto, 10, &mut r).unwrap(), "nothing more to read");
}

/// The build's R for a bridge: the height of the rotation to it that keeps the old bridge's fast lane.
#[test]
fn the_switch_height_is_the_rotation_to_this_bridge_with_a_minter() {
    use jetsam_chain::consensus::destination::l1_read::L1BridgeParams;
    use jetsam_chain::consensus::destination::state::BridgeRotation;
    let p = |a: u8| L1BridgeParams { address: [a; 20], code_hash: [1; 32], withdrawals_slot: 9, genesis_id_slot: 13, genesis_id: [2; 32] };
    let rot = |h, a, m: Option<[u8; 20]>| BridgeRotation { height: h, bridge: p(a), first_burn: 1_000_000, outstanding_ceil: None, snapshot_minter: m };
    let table = [rot(900, 0x2b, None), rot(73_920, 0x3c, Some([0x5d; 20]))];
    assert_eq!(switch_height(&table, &[0x3c; 20]), Some(73_920));
    assert_eq!(switch_height(&table, &[0x2b; 20]), None, "a rotation without a snapshot minter");
    assert_eq!(switch_height(&table, &[0x77; 20]), None);
}

// ---------------------------------------------------------------- G4: the cold key, by hand (`jg-relay cosign --manual`)

/// The same checks as the service; the operator is asked (French summary) only once they pass, and signs only on OUI.
#[test]
fn the_cold_key_signs_by_hand_only_its_chains_point_and_only_when_confirmed() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let req = ManualRequest::Checkpoint(request(cp));
    let shown = RefCell::new(Vec::<String>::new());
    let no = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, None, &req, &Err(String::new()), &mut FakeNode::v174(), &mut |s| { shown.borrow_mut().push(s.to_string()); false });
    assert!(no.signature.is_none() && no.refusal.as_deref().unwrap().contains("did not confirm"), "{no:?}");
    assert_eq!(shown.borrow().len(), 1);
    let s = &shown.borrow()[0];
    assert!(s.contains("Point de contrôle") && s.contains(&format!("hauteur {}", cp.height)) && s.contains(&format!("hauteur verrouillée {}", cp.locked_height)), "{s}");
    assert!(s.contains(&hex::encode(manual_digest(&req).unwrap())), "the digest shown: {s}");
    let yes = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, None, &req, &Err(String::new()), &mut FakeNode::v174(), &mut |_| true);
    let sig: [u8; 65] = hex::decode(yes.signature.unwrap().trim_start_matches("0x")).unwrap().try_into().unwrap();
    assert_eq!(signer_of(&manual_digest(&req).unwrap(), &sig).unwrap(), key.address());
    let mut bad = cp;
    bad.deposit_root = [9; 32];
    let asked = std::cell::Cell::new(false);
    let r = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, None, &ManualRequest::Checkpoint(request(bad)), &Err(String::new()), &mut FakeNode::v174(), &mut |_| { asked.set(true); true });
    assert_eq!(r.refusal.as_deref(), Some("MISMATCH depositRoot"));
    assert!(!asked.get(), "never shown to the operator");
    let r = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), false, None, &req, &Err(String::new()), &mut FakeNode::v174(), &mut |_| { asked.set(true); true });
    assert!(r.refusal.unwrap().starts_with("NOT_READY") && !asked.get(), "its chain still read");
}

/// The snapshot by hand: refused before R without asking; from R on, shown in French and signed on OUI.
#[test]
fn the_cold_key_signs_the_snapshot_by_hand_from_r_on() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let tip = c.tip_height();
    let mut sr = honest_req();
    sr.bridge = format!("0x{}", hex::encode(BRIDGE));
    let req = ManualRequest::Snapshot(sr);
    let base = Ok(honest_view());
    let asked = std::cell::Cell::new(false);
    let early = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, Some(tip + 1), &req, &base, &mut FakeNode::v174(), &mut |_| { asked.set(true); true });
    assert!(early.refusal.unwrap().contains("before R") && !asked.get());
    let mut short = honest_view();
    short.old_paused = false;
    let r = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, Some(tip), &req, &Ok(short), &mut FakeNode::v174(), &mut |_| { asked.set(true); true });
    assert!(r.refusal.unwrap().contains("not paused") && !asked.get(), "Base's checks come before the operator");
    let shown = RefCell::new(String::new());
    let r = answer_manual(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, Some(tip), &req, &base, &mut FakeNode::v174(), &mut |s| { *shown.borrow_mut() = s.to_string(); true });
    assert!(r.signature.is_some(), "{r:?}");
    let s = shown.borrow();
    assert!(s.contains("Photo") && s.contains("3 détenteurs") && s.contains(&format!("total listé {SUPPLY}")) && s.contains(&format!("{}", T + 3_600)), "{s}");
}

/// The request file: a snapshot's or a checkpoint's, nothing else; its digest is the one the collector names.
#[test]
fn a_manual_request_is_a_checkpoints_or_the_snapshots() {
    let (c, index) = setup();
    let cp = honest_at(&c, &index, 60);
    let rq = request(cp);
    let parsed = parse_manual(&serde_json::to_vec(&rq).unwrap()).unwrap();
    assert_eq!(parsed, ManualRequest::Checkpoint(rq.clone()));
    assert_eq!(manual_digest(&parsed).unwrap(), digest(8453, &BRIDGE, &rep(0x66), &cp));
    let sr = SnapshotRequest { bridge: format!("0x{}", hex::encode(BRIDGE)), ..snap_req(&[[0x0a; 20]], 7, T + 60) };
    let parsed = parse_manual(&serde_json::to_vec(&sr).unwrap()).unwrap();
    assert_eq!(manual_digest(&parsed).unwrap(), snapshot_digest(8453, &BRIDGE, &[[0x0a; 20]], 7, T + 60));
    assert!(parse_manual(b"{\"anything\": 1}").is_err());
    assert!(parse_manual(b"not json").is_err());
}

/// The end of `cosign --manual`: a signature of the named digest by this key goes to a NEW file; a refusal says why
/// in French and writes nothing; an existing file is never overwritten.
#[test]
fn the_manual_signature_is_written_once_and_a_refusal_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let d = [0x5au8; 32];
    let out = dir.path().join("signature.txt");
    let good = Response { signer: None, signature: Some(format!("0x{}", hex::encode(sign(&key, &d)))), refusal: None };
    let refused = |code: &str| Response { signer: None, signature: None, refusal: Some(code.into()) };
    let e = finish_manual(&refused("MISMATCH depositRoot"), &d, &key.address(), &out).unwrap_err().to_string();
    assert!(e.starts_with("NON signé") && e.contains("PAS notre chaîne"), "{e}");
    assert!(finish_manual(&refused("NOT_READY the signing thread: the operator did not confirm"), &d, &key.address(), &out).unwrap_err().to_string().contains("pas tapé OUI"));
    assert!(finish_manual(&refused("NOT_READY before R"), &d, &key.address(), &out).unwrap_err().to_string().contains("pas prêt"));
    assert!(!out.exists(), "a refusal writes nothing");
    let other = HotKey::from_bytes(&rep(0x43)).unwrap();
    let theirs = Response { signature: Some(format!("0x{}", hex::encode(sign(&other, &d)))), ..good.clone() };
    assert!(finish_manual(&theirs, &d, &key.address(), &out).is_err() && !out.exists(), "another key's");
    let elsewhere = Response { signature: Some(format!("0x{}", hex::encode(sign(&key, &[1; 32])))), ..good.clone() };
    assert!(finish_manual(&elsewhere, &d, &key.address(), &out).is_err() && !out.exists(), "another digest");
    finish_manual(&good, &d, &key.address(), &out).unwrap();
    let text = std::fs::read_to_string(&out).unwrap();
    assert_eq!(text.trim(), good.signature.clone().unwrap());
    let a = crate::quorum::read_manual_signature(dir.path(), &[0u8; 32]);
    assert!(a.is_err(), "named by its digest only");
    std::fs::write(&out, "kept").unwrap();
    assert!(finish_manual(&good, &d, &key.address(), &out).is_err(), "never over a file");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "kept");
}

// ---------------------------------------------------------------- I1 (17/12): past R, only this node's 1.7.4 branch

/// A co-signer's own node as its RPC answers: the version it says, and per block id whether the block carries the
/// tag in force (an error: a body not read). It counts what it is asked.
struct FakeNode {
    version: Option<String>,
    tags: BTreeMap<[u8; 32], Result<Option<bool>, String>>,
    asked: Vec<u64>,
}

impl FakeNode {
    /// A 1.7.4 node whose every block carries the tag.
    fn v174() -> Self {
        FakeNode { version: Some("1.7.4".into()), tags: BTreeMap::new(), asked: Vec::new() }
    }
    fn says(mut self, version: Option<&str>) -> Self {
        self.version = version.map(str::to_string);
        self
    }
    fn tag_of(mut self, id: [u8; 32], t: Result<Option<bool>, String>) -> Self {
        self.tags.insert(id, t);
        self
    }
}

impl OwnNode for FakeNode {
    fn version(&mut self) -> anyhow::Result<Option<String>> {
        Ok(self.version.clone())
    }
    fn tag(&mut self, height: u64, id: &[u8; 32]) -> anyhow::Result<Option<bool>> {
        self.asked.push(height);
        self.tags.get(id).cloned().unwrap_or(Ok(Some(true))).map_err(|e| anyhow::anyhow!(e))
    }
}

const R: u64 = 40;

fn past(r: Option<u64>) -> PastR {
    PastR { r, pins: None, r_tagged: None }
}

fn signed(r: &Response) -> bool {
    r.signature.is_some() && r.refusal.is_none()
}

/// The defect of 17/12: a co-signer whose node serves a 1.7.3 branch past R (no 1.7.4 tag) signed its point.
#[test]
fn i1_a_1_7_3_branch_past_r_is_not_signed() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let mut n = FakeNode::v174();
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n)), "the 1.7.4 branch");
    assert_eq!(n.asked, vec![R, 60], "the blocks at R and at the tip read");
    let mut n = FakeNode::v174().tag_of(c.id_at(R).unwrap(), Ok(Some(false))).tag_of(c.id_at(60).unwrap(), Ok(Some(false)));
    let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n);
    assert!(!signed(&a));
    assert_eq!(a.refusal.as_deref(), Some("MISMATCH the block at R does not carry the 1.7.4 coinbase tag"));
}

/// The tip too: a branch tagged at R and not at its tip (no honest node builds it) is not signed.
#[test]
fn i1_the_tip_is_checked_as_well_as_r() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let mut n = FakeNode::v174().tag_of(c.id_at(60).unwrap(), Ok(Some(false)));
    let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n);
    assert_eq!(a.refusal.as_deref(), Some("MISMATCH the tip block does not carry the 1.7.4 coinbase tag"));
}

/// A body not read is no tag: NOT_READY, never signed; no tag in force at R (a build without R): refused.
#[test]
fn i1_an_unread_body_or_no_tag_in_force_is_not_signed() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    for id in [c.id_at(R).unwrap(), c.id_at(60).unwrap()] {
        let mut n = FakeNode::v174().tag_of(id, Err("getBlock: pruned".into()));
        let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n);
        assert!(!signed(&a) && a.refusal.as_deref().unwrap().starts_with("NOT_READY"), "{:?}", a.refusal);
        let mut n = FakeNode::v174().tag_of(id, Ok(None));
        let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n);
        assert!(!signed(&a) && a.refusal.as_deref().unwrap().starts_with("MISMATCH"), "{:?}", a.refusal);
    }
}

/// The node's version: below 1.7.4, or none said (a 1.7.3 node), NOT_READY with the operator told; nothing is read.
#[test]
fn i1_a_node_below_1_7_4_is_not_signed_on() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    for v in [None, Some("1.7.3"), Some("1.6.9"), Some("garbage")] {
        let mut n = FakeNode::v174().says(v);
        let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n);
        let why = a.refusal.unwrap_or_default();
        assert!(why.starts_with("NOT_READY") && why.contains("update it to 1.7.4"), "{v:?}: {why}");
        assert!(n.asked.is_empty());
    }
    for v in ["1.7.4", "1.7.5", "1.8.0", "1.10.0", "2.0.0", "1.7.4-rc1"] {
        let mut n = FakeNode::v174().says(Some(v));
        assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(R)), &mut n)), "{v}");
    }
    assert!(version_at_least("1.7.4", MIN_NODE_VERSION_PAST_R) && !version_at_least("1.7.3", MIN_NODE_VERSION_PAST_R));
    assert!(version_at_least("1.8.0", MIN_NODE_VERSION_PAST_R) && !version_at_least("1.6.10", MIN_NODE_VERSION_PAST_R));
}

/// Below R nothing is asked of the node (any version signs); R is read once per id: another block at R is read again.
#[test]
fn i1_below_r_nothing_is_asked_and_r_is_read_once_per_id() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let mut n = FakeNode::v174().says(Some("1.7.3"));
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(Some(61)), &mut n)), "tip below R");
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut past(None), &mut n)), "no R");
    assert!(n.asked.is_empty());

    let mut p = past(Some(R));
    let mut n = FakeNode::v174();
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut p, &mut n)));
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut p, &mut n)));
    assert_eq!(n.asked, vec![R, 60, 60], "R read once for its id");
    // the co-signer's chain now holds another block at R (a 1.7.3 branch, its tip tagged): R is read again, refused
    let mut fork = c.clone();
    fork.truncate_above(R - 1);
    testkit::extend(&mut fork, 21, 9, 19);
    let mut findex = index.clone();
    for h in R..=60 {
        findex.insert(h, Body::Read { block_id: fork.id_at(h).unwrap(), deposits: vec![] });
    }
    let theirs = honest_at(&fork, &findex, 60);
    let mut n = FakeNode::v174().tag_of(fork.id_at(R).unwrap(), Ok(Some(false)));
    let a = answer(&key, 8453, &BRIDGE, &fork, &findex, Some(GL), true, &request(theirs), &mut p, &mut n);
    assert_eq!(a.refusal.as_deref(), Some("MISMATCH the block at R does not carry the 1.7.4 coinbase tag"));
}

/// The R crossing pins once declared: the co-signer's blocks at R − 1 and R must be them.
#[test]
fn i1_the_r_crossing_pins_once_declared() {
    let (c, index) = setup();
    let key = HotKey::from_bytes(&rep(0x42)).unwrap();
    let cp = honest_at(&c, &index, 60);
    let ours = (c.id_at(R - 1).unwrap(), c.id_at(R).unwrap());
    let mut p = PastR { r: Some(R), pins: Some(ours), r_tagged: None };
    assert!(signed(&answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut p, &mut FakeNode::v174())));
    for pins in [([9; 32], ours.1), (ours.0, [9; 32])] {
        let mut p = PastR { r: Some(R), pins: Some(pins), r_tagged: None };
        let a = answer(&key, 8453, &BRIDGE, &c, &index, Some(GL), true, &request(cp), &mut p, &mut FakeNode::v174());
        assert_eq!(a.refusal.as_deref(), Some("MISMATCH the R crossing pins"));
    }
}
