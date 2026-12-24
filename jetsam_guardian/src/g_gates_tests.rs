use super::*;

const GL: u64 = 10;
const L_OLD: u64 = 40;
const CUT: u64 = 50;

fn id(h: u64) -> [u8; 32] {
    let mut x = [0u8; 32];
    x[..8].copy_from_slice(&h.to_be_bytes());
    x[31] = 0xb1;
    x
}

fn dep(h: u64, n: u8) -> FoundDeposit {
    FoundDeposit { height: h, group: n as u32, block_id: id(h), txid: [n; 32], recipient: [n; 20], amount: 1_000_000 * n as u64, block_ts: 0 }
}

/// Bodies 11..=60 read; deposits at 15 (two), 22 and 33.
fn archive() -> BTreeMap<u64, Body> {
    (GL + 1..=60)
        .map(|h| {
            let deposits = match h {
                15 => vec![dep(15, 1), dep(15, 2)],
                22 => vec![dep(22, 3)],
                33 => vec![dep(33, 4)],
                _ => vec![],
            };
            (h, Body::Read { block_id: id(h), deposits })
        })
        .collect()
}

fn listed() -> BTreeSet<u64> {
    [15, 22, 33].into()
}

/// The supply of an old bridge that minted every deposit of the archive up to `l` and burned nothing.
fn sup(a: &BTreeMap<u64, Body>, l: u64) -> Option<Supply<'static>> {
    let total: u128 = a.range(..=l).filter_map(|(_, b)| read_deposits(b)).flatten().map(|d| u128::from(d.amount)).sum();
    Some(Supply { total_supply: total, burned: 0, burns: 0, first_burn_index: 1, next_burn_index: 1, recorded: None, burn_log: &[] })
}

fn all_minted(_: &[u8; 32]) -> anyhow::Result<bool> {
    Ok(true)
}

/// A node that serves every block of `from..=to` as the archive holds it.
fn honest_answers(a: &BTreeMap<u64, Body>, from: u64, to: u64) -> NodeAnswers {
    (from..=to).map(|h| (h, Ok(read_deposits(&a[&h]).map(|d| d.to_vec()).filter(|d| !d.is_empty())))).collect()
}

fn node(name: &str, required: bool, a: &BTreeMap<u64, Body>) -> NodeRead {
    NodeRead {
        name: name.into(),
        required,
        unreachable: None,
        answers: honest_answers(a, L_OLD + 1, CUT),
        cut_id: Some(id(CUT)),
        check: node_against_archive(a, name, &honest_answers(a, 20, 60), 20, 60),
    }
}

fn nodes(a: &BTreeMap<u64, Body>) -> Vec<NodeRead> {
    vec![node("mseed1", true, a), node("mseed4", true, a), node("mseed2", false, a)]
}

// ---------------------------------------------------------------- A

#[test]
fn gate_a_is_green_when_every_deposit_up_to_l_old_is_minted() {
    let a = archive();
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert!(g.orange.is_empty());
    assert!(g.notes[0].starts_with("4 deposits"), "{:?}", g.notes);
}

#[test]
fn gate_a_is_red_on_one_deposit_not_minted_or_unreadable() {
    let a = archive();
    let not_22 = |t: &[u8; 32]| -> anyhow::Result<bool> { Ok(*t != [3; 32]) };
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &not_22);
    assert_eq!(g.red.len(), 2, "{}", g.report());
    assert!(g.red[0].contains("NOT minted") && g.red[0].contains(" at 22 "));
    assert!(g.red[1].contains("totalSupply"), "the supply holds wJTM no deposit minted counts: {}", g.report());
    let unreadable = |_: &[u8; 32]| -> anyhow::Result<bool> { anyhow::bail!("L1 down") };
    assert_eq!(gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &unreadable).red.len(), 5);
}

/// Deposits above L_old are not gate A's (they are the new bridge's, gate B keeps them out of ]L_old ; H]).
#[test]
fn gate_a_does_not_judge_deposits_above_l_old() {
    let a = archive();
    let none = |_: &[u8; 32]| -> anyhow::Result<bool> { Ok(false) };
    let g = gate_a(&a, GL, 14, &TipCheck::default(), &listed(), &[], &[], sup(&a, 14), None, &none);
    assert!(g.green(), "{}", g.report());
}

#[test]
fn gate_a_is_red_when_the_old_bridge_has_a_pending_point() {
    let a = archive();
    let t = OldTip {
        tip_id: [2; 32],
        final_id: [1; 32],
        pending: vec![],
        paused: Ok(false),
        paused_until: 0,
        last_switch_at: Ok(0),
        d_slow: Ok(86_400),
        suspect_minted: Ok(0),
        suspect_minted_at_g0: None,
        l_new: None,
        g0: 1_800_000_000,
        now: 1_800_000_000,
        signing: false,
    };
    let g = gate_a(&a, GL, L_OLD, &judge_tip(&t, L_OLD, &a), &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.red[0].contains("pending"));
}

#[test]
fn gate_a_is_red_on_a_hole_or_an_unknown_body_in_the_archive() {
    let mut a = archive();
    a.remove(&27);
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("block 27: not in the archive")), "{}", g.report());
    let mut a = archive();
    a.insert(27, Body::Missing { block_id: id(27), reason: "not served".into() });
    assert!(gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted).red.iter().any(|r| r.contains("block 27: its deposits are unknown")));
    a.insert(27, Body::Acknowledged { block_id: id(27), reason: "operator".into() });
    assert!(!gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted).green(), "acknowledged = deposits unknown");
}

#[test]
fn gate_a_is_red_when_a_point_lists_a_deposit_block_the_archive_has_none_in() {
    let a = archive();
    let mut l = listed();
    l.insert(30);
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &l, &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("block 30: a canonical point lists it")), "{}", g.report());
}

/// The lead's rule: the deposit blocks a proof left out (C1) are shown ORANGE, listed, and still judged.
#[test]
fn gate_a_shows_the_omitted_deposit_blocks_in_orange() {
    let a = archive();
    let l: BTreeSet<u64> = [15, 33].into();
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &l, &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert_eq!(g.orange.len(), 1);
    assert!(g.orange[0].contains("[22]"), "{:?}", g.orange);
    assert!(g.report().contains("  ORANGE: 1 deposit block(s)"));
    let not_22 = |t: &[u8; 32]| -> anyhow::Result<bool> { Ok(*t != [3; 32]) };
    assert!(!gate_a(&a, GL, L_OLD, &TipCheck::default(), &l, &[], &[], sup(&a, L_OLD), None, &not_22).green(), "judged by isMinted all the same");
}

#[test]
fn gate_a_is_red_on_the_archive_check_or_a_node_that_disagrees() {
    let a = archive();
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &["archive: block 22: x".into()], &[], sup(&a, L_OLD), None, &all_minted);
    assert_eq!(g.red, vec!["archive: block 22: x".to_string()]);
    let mut ns = nodes(&a);
    ns[2].check.disagree.push("node mseed2: the deposits of block 33 differ".into());
    assert!(!gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &ns, sup(&a, L_OLD), None, &all_minted).green(), "even an optional node");
}

// ---------------------------------------------------------------- the archive read again

#[test]
fn the_archive_is_read_again_never_taken_on_trust() {
    let a = archive();
    let canon: BTreeMap<u64, [u8; 32]> = (GL + 1..=60).map(|h| (h, id(h))).collect();
    let body = |h: u64, _: &[u8; 32]| -> anyhow::Result<Option<Vec<u8>>> { Ok(Some(vec![h as u8])) };
    let decode = |raw: &[u8], _: &[u8; 32]| -> anyhow::Result<Vec<FoundDeposit>> {
        let a = archive();
        Ok(read_deposits(&a[&(raw[0] as u64)]).unwrap().to_vec())
    };
    assert!(archive_reverified(&a, GL, L_OLD, &canon, &body, &decode).is_empty());
    // an id that is not the node's canonical block
    let mut other = canon.clone();
    other.insert(25, [9; 32]);
    let r = archive_reverified(&a, GL, L_OLD, &other, &body, &decode);
    assert!(r.len() == 1 && r[0].contains("block 25") && r[0].contains("not the node's canonical block"), "{r:?}");
    // a body gone from disk, a body refused, a body that gives other deposits
    let gone = |h: u64, _: &[u8; 32]| -> anyhow::Result<Option<Vec<u8>>> { Ok(if h == 22 { None } else { Some(vec![h as u8]) }) };
    assert!(archive_reverified(&a, GL, L_OLD, &canon, &gone, &decode)[0].contains("not on disk"));
    let refused = |_: &[u8], _: &[u8; 32]| -> anyhow::Result<Vec<FoundDeposit>> { anyhow::bail!("tx_root") };
    assert_eq!(archive_reverified(&a, GL, L_OLD, &canon, &body, &refused).len(), 3, "the three deposit blocks");
    let other_deps = |_: &[u8], _: &[u8; 32]| -> anyhow::Result<Vec<FoundDeposit>> { Ok(vec![dep(99, 9)]) };
    assert!(archive_reverified(&a, GL, L_OLD, &canon, &body, &other_deps)[0].contains("other deposits"));
}

// ---------------------------------------------------------------- nodes against the archive

#[test]
fn a_node_that_does_not_serve_a_deposit_block_is_incomplete_one_that_differs_disagrees() {
    let a = archive();
    let mut ans = honest_answers(&a, 20, 60);
    assert_eq!(node_against_archive(&a, "n", &ans, 20, 60), NodeCheck::default());
    ans.insert(22, Ok(None));
    let c = node_against_archive(&a, "n", &ans, 20, 60);
    assert!(c.missing.len() == 1 && c.disagree.is_empty(), "{c:?}");
    ans.insert(33, Ok(Some(vec![dep(33, 5)])));
    ans.insert(44, Ok(Some(vec![dep(44, 6)])));
    ans.insert(45, Err("the bytes served at 45 are not the block".into()));
    let c = node_against_archive(&a, "n", &ans, 20, 60);
    assert_eq!(c.disagree.len(), 3, "{c:?}");
}

// ---------------------------------------------------------------- B

#[test]
fn gate_b_is_green_with_no_deposit_in_the_window_on_complete_nodes() {
    let a = archive();
    let g = gate_b(&a, &nodes(&a), L_OLD, CUT);
    assert!(g.green(), "{}", g.report());
    assert!(g.notes.iter().any(|n| n.contains("3 complete nodes agree")));
}

#[test]
fn gate_b_is_red_on_a_deposit_in_the_window_in_the_archive_or_on_any_answering_node() {
    let mut a = archive();
    a.insert(45, Body::Read { block_id: id(45), deposits: vec![dep(45, 7)] });
    assert!(gate_b(&a, &nodes(&archive()), L_OLD, CUT).red.iter().any(|r| r.contains("archive: 1 deposit(s) at 45")));
    let a = archive();
    let mut ns = nodes(&a);
    ns[2].answers.insert(45, Ok(Some(vec![dep(45, 7)])));
    ns[2].check.missing.push("node mseed2: does not serve deposit block 22".into());
    let g = gate_b(&a, &ns, L_OLD, CUT);
    assert!(g.red.iter().any(|r| r.contains("node mseed2: 1 deposit(s) at 45")), "a deposit a node shows is never set aside: {}", g.report());
}

#[test]
fn gate_b_follows_the_operators_rule_for_required_and_optional_nodes() {
    let a = archive();
    // an optional node unreachable or incomplete: set aside, a note
    let mut ns = nodes(&a);
    ns.push(NodeRead { name: "wallet".into(), unreachable: Some("timeout".into()), ..Default::default() });
    ns[2].check.missing.push("node mseed2: does not serve deposit block 22".into());
    let g = gate_b(&a, &ns, L_OLD, CUT);
    assert!(g.green(), "{}", g.report());
    assert!(g.notes.iter().any(|n| n.contains("wallet unreachable, set aside")));
    assert!(g.notes.iter().any(|n| n.contains("mseed2 incomplete, set aside")));
    // a required node unreachable or incomplete: RED
    let mut ns = nodes(&a);
    ns[1].unreachable = Some("timeout".into());
    assert!(gate_b(&a, &ns, L_OLD, CUT).red.iter().any(|r| r.contains("required node mseed4 unreachable")));
    let mut ns = nodes(&a);
    ns[0].check.missing.push("node mseed1: does not serve deposit block 22".into());
    assert!(gate_b(&a, &ns, L_OLD, CUT).red.iter().any(|r| r.contains("required node mseed1 is incomplete")));
    // fewer than two complete nodes
    let ns = vec![node("mseed1", true, &a)];
    assert!(gate_b(&a, &ns, L_OLD, CUT).red.iter().any(|r| r.contains("1 complete node(s)")));
}

#[test]
fn gate_b_is_red_when_a_node_is_on_another_chain_at_h_or_disagrees_or_skipped_a_height() {
    let a = archive();
    let mut ns = nodes(&a);
    ns[2].cut_id = Some([7; 32]);
    assert!(gate_b(&a, &ns, L_OLD, CUT).red.iter().any(|r| r.contains("mseed2: its block at 50 is not the archive's")));
    let mut ns = nodes(&a);
    ns[2].check.disagree.push("node mseed2: the deposits of block 33 differ from the archive's".into());
    assert!(!gate_b(&a, &ns, L_OLD, CUT).green());
    let mut ns = nodes(&a);
    ns[0].answers.remove(&47);
    assert!(gate_b(&a, &ns, L_OLD, CUT).red.iter().any(|r| r.contains("mseed1: block 47 not asked")));
}

// ---------------------------------------------------------------- canonical chain, H(t), R

fn cp(l: u64) -> Checkpoint {
    Checkpoint {
        height: l + 8,
        cum_work: [0; 32],
        headers_digest: [0; 32],
        deposit_root: [0; 32],
        deposit_count: 0,
        anchor_root: [0; 32],
        locked_height: l,
        tip_block_id: [0; 32],
        locked_block_id: [0; 32],
        locked_cum_work: [0; 32],
    }
}

#[test]
fn the_canonical_chain_is_walked_from_the_final_point_to_the_genesis() {
    let mut p = HashMap::new();
    p.insert([1; 32], Accepted { parent: [0; 32], cp: cp(10), deposit_blocks: vec![] });
    p.insert([2; 32], Accepted { parent: [1; 32], cp: cp(20), deposit_blocks: vec![15] });
    p.insert([3; 32], Accepted { parent: [2; 32], cp: cp(30), deposit_blocks: vec![22] });
    p.insert([4; 32], Accepted { parent: [2; 32], cp: cp(31), deposit_blocks: vec![25] }); // another branch
    assert_eq!(canonical(&p, [1; 32], [3; 32]).unwrap(), vec![[1; 32], [2; 32], [3; 32]]);
    assert!(canonical(&p, [1; 32], [5; 32]).is_err(), "an unknown final point");
    p.insert([6; 32], Accepted { parent: [7; 32], cp: cp(40), deposit_blocks: vec![] });
    p.insert([7; 32], Accepted { parent: [6; 32], cp: cp(41), deposit_blocks: vec![] });
    assert!(canonical(&p, [1; 32], [6; 32]).is_err(), "a loop never reaches the genesis");
}

#[test]
fn h_at_a_time_is_the_highest_block_stamped_at_or_before_it() {
    let hs = [(100, 1000), (101, 1180), (102, 1170), (103, 1400)];
    assert_eq!(height_at_time(&hs, 1180), Some(102));
    assert_eq!(height_at_time(&hs, 1399), Some(102));
    assert_eq!(height_at_time(&hs, 999), None);
}

/// v1.7.4, F02-P2-DESIGN.md §15: R (at the pace slowed by 30 %) comes before G0 + 85 h, so that the root (after R) is
/// deposited while the old bridge is still paused (pause n° 2 ends near G0 + 94 h).
#[test]
fn gate_r_slows_the_measured_pace_by_30_percent() {
    // 481 blocks 180 s apart: 480 blocks in 86 400 s
    let recent: Vec<(u64, u64)> = (0..=480).map(|i| (70_000 + i, 1_000_000 + 180 * i)).collect();
    let (tip, now) = (70_480, 1_086_400);
    // R 1 000 blocks ahead: 180 000 s at 180 s, 257 142 s at 30 % slower
    let r = tip + 1_000;
    let slowed = now + 1_000 * 180 * 10 / 7;
    let g0_ok = slowed - R_DEADLINE_SECS + 1; // limit = G0 + 85 h just above the slowed ETA
    assert!(gate_r(&recent, r, g0_ok).green(), "{}", gate_r(&recent, r, g0_ok).report());
    let g0_red = slowed - R_DEADLINE_SECS;
    let red = gate_r(&recent, r, g0_red);
    assert!(!red.green(), "the ETA at the limit is RED");
    assert!(red.red[0].contains("G0 + 85 h"), "{}", red.red[0]);
    // at the measured pace (not slowed) this G0 would pass: the 30 % matters
    assert!(now + 1_000 * 180 < g0_red + R_DEADLINE_SECS);
    // the old limit (G0 + 120 h) would have passed it: the deadline is the pause's
    assert!(slowed < g0_red + 120 * 3600);
    assert!(!gate_r(&recent, tip, g0_ok).green(), "R passed: G0 must come before R");
    assert!(!gate_r(&[], r, g0_ok).green());
}

/// F1 (security review, 17/12), then §15 (the lead's decision 3 (a), 19/12): R by G0 + 85 h at the pace slowed by
/// 30 %: the root after R needs the co-signers (from R on) and the old bridge still paused (pause n° 2 ends near
/// G0 + 94 h). An R expected one (slowed) block past G0 + 85 h is RED even though G0 + 94 h would take it; just below
/// is green.
#[test]
fn gate_r_wants_r_by_g0_plus_85_hours() {
    assert_eq!(R_DEADLINE_SECS, 85 * 3600);
    let recent: Vec<(u64, u64)> = (0..=480).map(|i| (70_000 + i, 1_000_000 + 180 * i)).collect();
    let (tip, now) = (70_480, 1_086_400);
    let r = tip + 1_000;
    let slowed = now + 1_000 * 180 * 10 / 7;
    let block = 180 * 10 / 7;
    let g0_red = slowed - block - R_DEADLINE_SECS; // R expected one (slowed) block past G0 + 85 h
    let red = gate_r(&recent, r, g0_red);
    assert!(!red.green(), "{}", red.report());
    assert!(red.red[0].contains("G0 + 85 h"), "{}", red.red[0]);
    assert!(slowed < g0_red + ROOT_SAFETY_BOUND_SECS, "the root's bound (G0 + 94 h) would have taken it");
    let g0_ok = slowed - R_DEADLINE_SECS + 1; // just below G0 + 85 h
    assert!(gate_r(&recent, r, g0_ok).green(), "{}", gate_r(&recent, r, g0_ok).report());
}

/// §15 (the lead's decision 3 (a)): R expected at G0 + 86 h at the slowed pace is RED, and the gate says it is meant:
/// G0 waits, nothing breaks; R expected just below G0 + 85 h is green.
#[test]
fn gate_r_red_at_g0_plus_86_hours_says_g0_waits() {
    let recent: Vec<(u64, u64)> = (0..=480).map(|i| (70_000 + i, 1_000_000 + 180 * i)).collect();
    let r = 70_480 + 1_000;
    let slowed = 1_086_400 + 1_000 * 180 * 10 / 7;
    let red = gate_r(&recent, r, slowed - 86 * 3600);
    assert!(!red.green(), "R expected at G0 + 86 h: {}", red.report());
    assert!(red.red[0].contains("G0 waits") && red.red[0].contains("nothing breaks"), "{}", red.red[0]);
    assert!(gate_r(&recent, r, slowed - 85 * 3600 + 1).green(), "R expected just below G0 + 85 h");
}

/// §15 (the lead's decision 3 (b), 19/12): the snapshot's root is deposited before min(the old bridge's pausedUntil read
/// now − 1 h, G0 + 94 h); past that with no root: RED, the ALERT (no root can be deposited once the old bridge's pause
/// is over). A root deposited: GREEN whatever the time. Before G0 (g-gates decides G0): no pause of the snapshot's yet.
#[test]
fn gate_root_alerts_when_no_root_is_deposited_by_its_deadline() {
    assert_eq!((ROOT_SAFETY_BOUND_SECS, ROOT_BEFORE_PAUSE_END_SECS), (94 * 3600, 3600));
    const G0: u64 = 1_800_000_000;
    let p1 = G0 + 48 * 3600; // pause n° 1 only
    let g = gate_root(p1 - 1_800, G0, p1, Some(false));
    assert!(!g.green(), "no root 30 min before the end of the pause: {}", g.report());
    assert!(g.red[0].starts_with("ALERT") && g.red[0].contains("stop everything") && g.red[0].contains("OldBridgeNotPaused"), "{}", g.red[0]);
    assert!(gate_root(p1 - 3_601, G0, p1, Some(false)).green(), "before the deadline, no root yet");
    assert!(!gate_root(p1 - 3_600, G0, p1, Some(false)).green(), "at the deadline");
    assert!(gate_root(p1 + 10 * 3600, G0, p1, Some(true)).green(), "a root deposited: GREEN even after the deadline");
    // pause n° 2: pausedUntil − 1 h later than G0 + 94 h, min() takes G0 + 94 h
    let p2 = G0 + 96 * 3600;
    assert!(gate_root(G0 + 94 * 3600 - 1, G0, p2, Some(false)).green());
    let g = gate_root(G0 + 94 * 3600, G0, p2, Some(false));
    assert!(!g.green() && g.red[0].starts_with("ALERT"), "G0 + 94 h, before pausedUntil − 1 h: {}", g.report());
    // whether a root is deposited not read (no new_bridge, or its genesis not installed): RED past the deadline only
    assert!(!gate_root(p1, G0, p1, None).green());
    assert!(gate_root(G0 + 3600, G0, p1, None).green());
    // before G0: the old bridge never paused, or a pause that ended before G0, is not the snapshot's: G0 + 94 h
    assert!(gate_root(G0 - 3600, G0, 0, None).green(), "{}", gate_root(G0 - 3600, G0, 0, None).report());
    assert!(gate_root(G0 - 3600, G0, G0 - 7 * 24 * 3600, None).green());
}

/// The lead's decision 1 (19/12): the co-signer's gate A is `read` again in its own thread; its last verdict is given
/// as it is (GREEN or RED) only while fresh; not read yet, a read that failed, or too old: NOT_READY.
#[test]
fn gate_a_is_read_again_in_its_own_thread_and_taken_only_fresh() {
    use crate::cosign::Refusal;
    let wait = |w: &GateAWatch| {
        let t0 = std::time::Instant::now();
        while !w.done() && t0.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    let red = Gate { name: "A", red: vec!["deposit 0x03 at 22: NOT minted".into()], ..Default::default() };
    let w = GateAWatch::spawn(move || Ok(red.clone()), std::time::Duration::from_millis(20), std::time::Duration::from_millis(20)).unwrap();
    wait(&w);
    let now = crate::now_unix();
    assert!(matches!(w.current(now), Ok(g) if g.red == vec!["deposit 0x03 at 22: NOT minted".to_string()]), "{:?}", w.current(now));
    assert!(matches!(w.current(now + GATE_A_MAX_AGE_SECS + 60), Err(Refusal::NotReady(why)) if why.contains("too old")), "{:?}", w.current(now + GATE_A_MAX_AGE_SECS + 60));
    let failing = GateAWatch::spawn(|| anyhow::bail!("the L1 endpoint is down"), std::time::Duration::from_millis(20), std::time::Duration::from_millis(20)).unwrap();
    wait(&failing);
    assert!(matches!(failing.current(now), Err(Refusal::NotReady(why)) if why.contains("the L1 endpoint is down")), "{:?}", failing.current(now));
    // before its first read ends
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let rx = std::sync::Mutex::new(rx);
    let slow = GateAWatch::spawn(move || {
        let _ = rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
        anyhow::bail!("ended")
    }, std::time::Duration::from_millis(20), std::time::Duration::from_millis(20)).unwrap();
    assert!(matches!(slow.current(now), Err(Refusal::NotReady(why)) if why.contains("not read yet")), "{:?}", slow.current(now));
    drop(tx);
}

/// The lead's rule (15/12): the old wJTM's supply is exactly the real deposits minted less the burns; one wJTM more
/// (a counterfeit point's mint) or a burn not read is RED.
#[test]
fn gate_a_checks_the_old_wjtm_supply_against_the_real_deposits_and_the_burns() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let with = |s: Supply| gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], Some(s), None, &all_minted);
    let ok = Supply { total_supply: total - 2_000_000, burned: 2_000_000, burns: 2, first_burn_index: 1, next_burn_index: 3, recorded: None, burn_log: &[] };
    assert!(with(ok).green(), "{}", with(ok).report());
    assert!(with(ok).notes.iter().any(|n| n.contains("totalSupply") && n.contains("2 burns")));
    let forged = Supply { total_supply: total - 2_000_000 + 1, ..ok };
    assert!(with(forged).red.iter().any(|r| r.contains("≠ the real deposits minted")), "one µJTM too many");
    let short = Supply { total_supply: total - 2_000_000 - 1, ..ok };
    assert!(!with(short).green(), "one µJTM too few");
    let unread = Supply { next_burn_index: 4, ..ok };
    assert!(with(unread).red.iter().any(|r| r.contains("2 Burned events read, burn indices 1..4")));
    assert!(!with(Supply { first_burn_index: 4, ..ok }).green(), "an index below the first");
    let over = Supply { total_supply: 0, burned: total + 1, burns: 1, first_burn_index: 1, next_burn_index: 2, recorded: None, burn_log: &[] };
    assert!(with(over).red.iter().any(|r| r.contains("negative")));
    assert!(gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], None, None, &all_minted).red.iter().any(|r| r.contains("supply was not read")));
}

/// jetsamDEV (15/12): the new bridge's minter records the old wJTM's supply, and depositRoot refuses a higher one; gate
/// A checks that record against the real deposits minted less the burns. P2 (F02-P2-DESIGN.md §15): the record is
/// decoupled from initGenesis, read once made; one made under a pause the old bridge has since rewritten (pause n° 2)
/// must be made again (depositRoot would revert PauseChanged): RED until it is.
#[test]
fn gate_a_checks_the_supply_the_new_bridges_minter_recorded_and_under_the_pause_in_force() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let with = |s: Supply| gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], Some(s), None, &all_minted);
    let rec = |supply: u128, paused_until: u64, old_paused_until: u64| Some(Recorded { supply, paused_until, old_paused_until, root: false, at: None });
    const P1: u64 = 1_800_000_000;
    const P2: u64 = P1 + 46 * 3600;
    let ok = Supply { total_supply: total - 2_000_000, burned: 2_000_000, burns: 2, first_burn_index: 1, next_burn_index: 3, recorded: rec(total - 2_000_000, P1, P1), burn_log: &[] };
    assert!(with(ok).green(), "{}", with(ok).report());
    assert!(with(ok).notes.iter().any(|n| n.contains("minter recorded")));
    let higher = Supply { recorded: rec(total - 2_000_000 + 1, P1, P1), ..ok };
    assert!(with(higher).red.iter().any(|r| r.contains("minter recorded")), "{}", with(higher).report());
    assert!(!with(Supply { recorded: rec(total - 2_000_000 - 1, P1, P1), ..ok }).green(), "lower too: not the real supply");
    let none = Supply { recorded: None, ..ok };
    assert!(with(none).green() && with(none).notes.iter().any(|n| n.contains("not read")));
    // pause n° 2 rewrote pausedUntil: the record is made again, or RED
    let stale = Supply { recorded: rec(total - 2_000_000, P1, P2), ..ok };
    let g = with(stale);
    assert!(g.red.iter().any(|r| r.contains("recordGenesisSupply again") && r.contains("PauseChanged")), "{}", g.report());
    assert!(with(Supply { recorded: rec(total - 2_000_000, P2, P2), ..ok }).green(), "made again after pause n° 2");
}

/// The final point's proven depositCount settles the blocks whose deposits the archive does not know: equal to the
/// deposits known, they hold none (a note); different, RED.
#[test]
fn gate_a_settles_unknown_blocks_by_the_final_points_proven_count() {
    let mut a = archive();
    a.insert(27, Body::Acknowledged { block_id: id(27), reason: "operator assertion".into() });
    let known = a.range(..=L_OLD).filter_map(|(_, b)| read_deposits(b)).flatten().count() as u64;
    let with = |c: Option<u64>| gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &[], sup(&a, L_OLD), c, &all_minted);
    assert!(with(Some(known)).green(), "{}", with(Some(known)).report());
    assert!(with(Some(known)).notes.iter().any(|n| n.contains("hold none") && n.contains("[27]")));
    assert!(with(Some(known + 1)).red.iter().any(|r| r.contains("proven depositCount")), "one deposit more proven than known");
    assert!(with(Some(known - 1)).red.iter().any(|r| r.contains("proven depositCount")), "one deposit less");
    assert!(!with(None).green(), "no proven count: still unknown");
}

/// An L1 endpoint for the old bridge's logs: `Burned` logs at the given blocks ((block, index, amount)), each block's
/// hash from a salt (another salt: another chain), every `eth_getLogs` range kept; `fail_at`: a range holding that
/// block is answered an error.
struct L1Logs {
    burns: Vec<(u64, u64, u64)>,
    /// `Paused` logs: (block, until, duration).
    pauses: Vec<(u64, u64, u64)>,
    /// N-02: the minter's `GenesisSupplyRecorded` logs, served when the filter names the minter: (block, log index,
    /// supply, pausedUntil). A `Burned` log is at log index 10 of its block, a `Paused` one at 30.
    records: Vec<(u64, u64, u128, u64)>,
    st: Mutex<L1LogsState>,
}

#[derive(Default)]
struct L1LogsState {
    windows: Vec<(u64, u64)>,
    salt: u64,
    fail_at: Option<u64>,
    /// 22/12: the failures left at `fail_at` (drpc's "Public endpoint rate limit", one call in ten that day); `None`:
    /// every time.
    fail_times: Option<u32>,
    /// drpc's free plan (21/12): a range over this many blocks is refused, typed as its JSON-RPC answer.
    max_range: Option<u64>,
}

impl crate::base_capture::BaseRpc for L1Logs {
    fn as_sync(&self) -> Option<&(dyn crate::base_capture::BaseRpc + Sync)> {
        Some(self)
    }

    fn rpc(&self, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        let hex = |v: &serde_json::Value| u64::from_str_radix(v.as_str().unwrap_or_default().trim_start_matches("0x"), 16).unwrap();
        let mut st = self.st.lock().unwrap();
        match method {
            "eth_getBlockByNumber" => {
                let n = hex(&params[0]);
                Ok(serde_json::json!({"number": format!("0x{n:x}"), "hash": format!("0x{:064x}", n * 1_000 + st.salt)}))
            }
            "eth_getLogs" => {
                let (from, to) = (hex(&params[0]["fromBlock"]), hex(&params[0]["toBlock"]));
                let names_minter = params[0]["address"].to_string().to_ascii_lowercase().contains(&MINTER[2..]);
                let names_bridge = params[0]["address"].to_string().to_ascii_lowercase().contains(&OLD_BRIDGE[2..]);
                st.windows.push((from, to));
                if st.max_range.is_some_and(|m| to - from + 1 > m) {
                    return Err(anyhow::Error::new(crate::rpc::RpcErrorAnswer {
                        said: "eth_getLogs: ranges over 100 blocks are not supported on free plan".into(),
                        message: "ranges over 100 blocks are not supported on free plan".into(),
                    }));
                }
                if st.fail_at.is_some_and(|f| (from..=to).contains(&f)) && st.fail_times != Some(0) {
                    if let Some(n) = st.fail_times.as_mut() {
                        *n -= 1;
                    }
                    anyhow::bail!("the endpoint failed on {from}..={to}");
                }
                let logs: Vec<serde_json::Value> = self
                    .burns
                    .iter()
                    .filter(|(b, ..)| (from..=to).contains(b) && names_bridge)
                    .map(|(b, i, a)| {
                        serde_json::json!({
                            "blockNumber": format!("0x{b:x}"),
                            "logIndex": "0xa",
                            "topics": [TOPIC_BURNED, format!("0x{i:064x}"), format!("0x{:064x}", 0xab)],
                            "data": format!("0x{}{a:064x}", "11".repeat(32)),
                        })
                    })
                    .chain(self.pauses.iter().filter(|(b, ..)| (from..=to).contains(b) && names_bridge).map(|(b, until, duration)| {
                        serde_json::json!({
                            "blockNumber": format!("0x{b:x}"),
                            "logIndex": "0x1e",
                            "topics": [TOPIC_PAUSED],
                            "data": format!("0x{until:064x}{duration:064x}"),
                        })
                    }))
                    .chain(self.records.iter().filter(|(b, ..)| (from..=to).contains(b) && names_minter).map(|(b, i, supply, until)| {
                        serde_json::json!({
                            "address": MINTER,
                            "blockNumber": format!("0x{b:x}"),
                            "logIndex": format!("0x{i:x}"),
                            "topics": [crate::snapshot::GENESIS_SUPPLY_RECORDED_TOPIC],
                            "data": format!("0x{supply:064x}{until:064x}"),
                        })
                    }))
                    .collect();
                Ok(serde_json::Value::Array(logs))
            }
            other => anyhow::bail!("not served here: {other}"),
        }
    }
}

const OLD_BRIDGE: &str = "0x00000000000000000000000000000000000000b1";
/// N-02: the new bridge's minter (its `GenesisSupplyRecorded`).
const MINTER: &str = "0x00000000000000000000000000000000000000d5";

fn windows(l1: &L1Logs) -> Vec<(u64, u64)> {
    std::mem::take(&mut l1.st.lock().unwrap().windows)
}

/// The lead's decision B (19/12): gate A's read of the old bridge's logs is incremental: the logs read so far and the
/// last L1 block read are kept, the next read asks only for the blocks after it; a read that fails keeps nothing of
/// itself (the next one asks the same blocks again, nothing is counted twice).
#[test]
fn gate_a_reads_the_old_bridges_logs_on_from_the_last_block_read() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10), (7_000, 2, 20), (13_000, 3, 30), (16_000, 4, 40)], pauses: vec![], records: vec![], st: Default::default() };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 12_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(1_000, 5_999), (6_000, 10_999), (11_000, 12_000)]);
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (2, 30, Some(12_000)));
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 14_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(12_001, 14_000)], "only the new blocks");
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (3, 60, Some(14_000)), "the first read's logs kept, the new one added");
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 14_000, &|_| {}).unwrap();
    assert!(windows(&l1).is_empty(), "nothing new: no window asked");
    // the second window fails after the first was read: nothing of this read is kept
    l1.st.lock().unwrap().fail_at = Some(19_500);
    assert!(logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 20_000, &|_| {}).is_err());
    let mut asked = vec![(14_001, 19_000)];
    asked.extend([(19_001, 20_000); GATE_A_TRIES]); // 22/12: a failing window is asked again GATE_A_TRIES times
    assert_eq!(windows(&l1), asked);
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (3, 60, Some(14_000)), "the failed read kept nothing");
    l1.st.lock().unwrap().fail_at = None;
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 20_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(14_001, 19_000), (19_001, 20_000)], "the same blocks asked again");
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (4, 100, Some(20_000)), "burn 4 counted once");
}

/// The lead's decision B (19/12): the hash of the last L1 block read has changed (a reorganisation): everything is read
/// again from the old bridge's deployment block, nothing counted twice; then only the new blocks again.
#[test]
fn gate_a_reads_the_old_bridges_logs_again_from_the_start_when_the_last_block_read_changed() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10), (7_000, 2, 20)], pauses: vec![], records: vec![], st: Default::default() };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 12_000, &|_| {}).unwrap();
    windows(&l1);
    l1.st.lock().unwrap().salt = 1;
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 13_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(1_000, 5_999), (6_000, 10_999), (11_000, 13_000)], "block 12 000's hash changed: read again from the start");
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (2, 30, Some(13_000)), "nothing counted twice");
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 13_500, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(13_001, 13_500)], "then only the new blocks again");
}

/// 21/12 (drpc's free plan, the lead's decision A): an `eth_getLogs` refused for its range (typed answer,
/// [`crate::rpc::range_refused`]) is asked again over half the window, down to 100 blocks, never counted as a failure;
/// the next read starts at the window that was taken.
#[test]
fn gate_a_halves_its_window_on_a_range_refusal_down_to_100_never_a_failure() {
    let l1 = L1Logs { burns: vec![(1_050, 1, 10), (1_950, 2, 20)], pauses: vec![], records: vec![], st: Default::default() };
    l1.st.lock().unwrap().max_range = Some(100);
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 1_999, &|_| {}).unwrap();
    let w = windows(&l1);
    let refused = w.iter().filter(|(f, t)| t - f + 1 > 100).count();
    assert_eq!(refused, 6, "5 000, 2 500, 1 250, 625, 312, 156 refused: {w:?}");
    assert_eq!(w.len() - refused, 10, "then 100 blocks a window: {w:?}");
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (2, 30, Some(1_999)));
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 2_099, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(2_000, 2_099)], "the window taken is kept: nothing refused again");
    // a refusal that is not about the range is a failure, as before
    l1.st.lock().unwrap().fail_at = Some(2_150);
    assert!(logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 2_199, &|_| {}).is_err());
}

/// 21/12 (the lead's decision A): a long read keeps what it read: every [`GATE_A_COMMIT_WINDOWS`] windows its last block
/// and that block's hash are taken; a read that fails after keeps the blocks up to there, the next one asks from there.
#[test]
fn gate_a_keeps_what_it_read_up_to_its_last_commit_when_a_read_fails() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10), (9_000, 2, 20)], pauses: vec![], records: vec![], st: Default::default() };
    l1.st.lock().unwrap().fail_at = Some(7_050);
    let mut logs = OldBridgeLogs::default();
    assert!(logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 100, 20_000, &|_| {}).is_err());
    let committed = 1_000 + GATE_A_COMMIT_WINDOWS as u64 * 100 - 1;
    assert_eq!((logs.burns, logs.read_to()), (1, Some(committed)), "kept up to the last commit");
    windows(&l1);
    l1.st.lock().unwrap().fail_at = None;
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 100, 20_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1)[0], (committed + 1, committed + 100), "asked again from there");
    assert_eq!((logs.burns, logs.burned, logs.read_to()), (2, 30, Some(20_000)), "nothing counted twice");
}

/// 21/12 (the lead's decision A): another minter than the last read's: only ITS records are read again (from its own
/// first block), the old bridge's logs are kept.
#[test]
fn another_minter_reads_its_records_again_the_old_bridges_logs_are_kept() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10)], pauses: vec![], records: vec![(6_000, 4, 1_000, 1_800_172_800)], st: Default::default() };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, Some((MINTER, 5_500)), 1_000, 5_000, 8_000, &|_| {}).unwrap();
    assert_eq!(logs.records.len(), 1);
    windows(&l1);
    let other = "0x00000000000000000000000000000000000000d6";
    logs.read_on(&l1, OLD_BRIDGE, Some((other, 7_000)), 1_000, 5_000, 8_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(7_000, 8_000)], "the old bridge has nothing new; the other minter from its block");
    assert!(logs.records.is_empty(), "the first minter's record is not the other's");
    assert_eq!(logs.burns, 1, "the old bridge's logs kept");
}

fn logs_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("gate-a-logs-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// 21/12 (the lead's decision A): gate A's logs of one endpoint kept in a file (0600, in a 0700 directory) bound to
/// Base's chain, the old bridge, its first block and the endpoint's URL as given, sealed by the sha256 of its content;
/// copied to another machine it is taken back whole and read on from its last block; another binding or a changed
/// content is refused, never read on.
#[test]
fn gate_a_keeps_its_logs_in_a_file_bound_to_its_endpoint_that_another_machine_takes_back() {
    use std::os::unix::fs::PermissionsExt;
    let l1 = L1Logs {
        burns: vec![(1_500, 1, 10), (7_000, 2, 20)],
        pauses: vec![(8_000, 1_800_000_000, 172_800)],
        records: vec![(6_000, 4, 1_000, 1_800_172_800)],
        st: Default::default(),
    };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, Some((MINTER, 5_500)), 1_000, 5_000, 12_000, &|_| {}).unwrap();
    let b = LogsBinding { chain_id: 8453, old_bridge: OLD_BRIDGE.into(), from: 1_000, endpoint: "https://base.drpc.org".into() };
    let here = logs_dir("here");
    assert_eq!(OldBridgeLogs::load(&here, &b).unwrap(), None, "no file yet: nothing");
    logs.save(&here, &b).unwrap();
    let path = gate_a_logs_path(&here, &b.endpoint);
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::metadata(&here).unwrap().permissions().mode() & 0o777, 0o700);
    // another machine: the file copied into another directory
    let there = logs_dir("there");
    std::fs::create_dir_all(&there).unwrap();
    std::fs::copy(&path, gate_a_logs_path(&there, &b.endpoint)).unwrap();
    let mut back = OldBridgeLogs::load(&there, &b).unwrap().expect("taken back");
    assert_eq!(back, logs, "whole");
    windows(&l1);
    back.read_on(&l1, OLD_BRIDGE, Some((MINTER, 5_500)), 1_000, 5_000, 12_400, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(12_001, 12_400), (12_001, 12_400)], "read on from its last block");
    // another binding: refused
    for other in [
        LogsBinding { chain_id: 84532, ..b.clone() },
        LogsBinding { old_bridge: "0x00000000000000000000000000000000000000b2".into(), ..b.clone() },
        LogsBinding { from: 999, ..b.clone() },
    ] {
        assert!(OldBridgeLogs::load(&there, &other).is_err(), "{other:?}");
    }
    let url = "https://base-rpc.publicnode.com";
    std::fs::copy(&path, gate_a_logs_path(&there, url)).unwrap();
    let e = OldBridgeLogs::load(&there, &LogsBinding { endpoint: url.into(), ..b.clone() }).unwrap_err();
    assert!(format!("{e:#}").contains("endpoint"), "{e:#}");
    // a changed content: refused
    let text = std::fs::read_to_string(&path).unwrap().replacen("\"from\":1000", "\"from\":1001", 1);
    std::fs::write(gate_a_logs_path(&there, &b.endpoint), text).unwrap();
    let e = OldBridgeLogs::load(&there, &b).unwrap_err();
    assert!(format!("{e:#}").contains("sha256"), "{e:#}");
    std::fs::remove_dir_all(&here).unwrap();
    std::fs::remove_dir_all(&there).unwrap();
}

/// 21/12 (the lead's decision A): gates.toml `logs_state_dir`: each l1_rpcs endpoint's logs (`l1_rpcs[i]`) kept under
/// its own URL, taken back by a later read (g-gates run again, a co-signer restarted, another machine's copy).
#[test]
fn gates_toml_logs_state_dir_keeps_each_endpoints_logs_under_its_url() {
    let dir = logs_dir("cfg");
    let cfg = cosign_gates_toml(&format!("logs_state_dir = \"{}\"\nminter_from_block = 5500\n", dir.display()));
    assert_eq!(cfg.minter_from_block, Some(5_500));
    let l1 = L1Logs { burns: vec![(1_500, 1, 10)], pauses: vec![], records: vec![], st: Default::default() };
    let mut read = OldBridgeLogs::default();
    read.read_on(&l1, &cfg.old_bridge, None, cfg.l1_from_block, 5_000, 3_000, &|_| {}).unwrap();
    let mut logs = BTreeMap::new();
    logs.insert("l1_rpcs[1]".to_string(), read.clone());
    save_kept_logs(&cfg, &logs).unwrap();
    assert!(gate_a_logs_path(&dir, &cfg.l1_rpcs[1]).exists() && !gate_a_logs_path(&dir, &cfg.l1_rpcs[0]).exists());
    let mut again = BTreeMap::new();
    load_kept_logs(&cfg, &mut again).unwrap();
    assert_eq!(again, logs);
    // none configured: nothing kept, nothing read
    let none = cosign_gates_toml("");
    save_kept_logs(&none, &logs).unwrap();
    let mut empty = BTreeMap::new();
    load_kept_logs(&none, &mut empty).unwrap();
    assert!(empty.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The lead's decision C (19/12): pause n° 1 is posed AT G0 (runbook); from G0 + 1 h on, with no root deposited, an old
/// bridge not paused (pausedUntil at or before now, or at or before G0) is RED; before G0 + 1 h, or before G0, it is
/// not; once the root is deposited the pause may end.
#[test]
fn gate_root_is_red_when_the_old_bridge_is_not_paused_since_g0() {
    const G0: u64 = 1_800_000_000;
    let not_paused = |g: &Gate| g.red.iter().any(|r| r.contains("old bridge not paused since G0"));
    let g = gate_root(G0 + 2 * 3600, G0, 0, Some(false));
    assert!(!g.green() && not_paused(&g), "G0 + 2 h, never paused: {}", g.report());
    assert!(not_paused(&gate_root(G0 + 3600, G0, 0, Some(false))), "from G0 + 1 h on");
    let g = gate_root(G0 + 2 * 3600, G0, G0 - 7 * 24 * 3600, None);
    assert!(not_paused(&g), "a pause over before G0: {}", g.report());
    let g = gate_root(G0 + 2 * 3600, G0, G0 + 3600, Some(false));
    assert!(not_paused(&g), "a pause over at G0 + 1 h: {}", g.report());
    assert!(gate_root(G0 + 3599, G0, 0, Some(false)).green(), "before G0 + 1 h");
    assert!(gate_root(G0 - 3600, G0, 0, None).green(), "before G0");
    assert!(gate_root(G0 + 2 * 3600, G0, G0 + 48 * 3600, Some(false)).green(), "pause n° 1 in force");
    assert!(gate_root(G0 + 100 * 3600, G0, G0 + 94 * 3600, Some(true)).green(), "the root deposited: the pause may end");
}

/// The lead's decision D (19/12): the last line of g-gates. Before G0, or with A, B or R RED: G0 IS POSTPONED; ROOT
/// RED from G0 on: the ALERT, even with R RED (R has passed by then), in the words of the reason.
#[test]
fn the_last_line_says_g0_is_postponed_before_g0_and_the_alert_after() {
    const G0: u64 = 1_800_000_000;
    let red = |name: &'static str, why: &str| Gate { red: vec![why.into()], ..Gate::named(name) };
    let gates = |a: Gate, r: Gate, root: Gate| Gates { a, b: Gate::named("B"), r, root, l_old: 40, h_cut: Some(50) };
    let line = last_line(&gates(Gate::named("A"), Gate::named("R"), Gate::named("ROOT")), G0 - 3600, G0);
    assert!(line.starts_with("ALL GATES GREEN"), "{line}");
    let line = last_line(&gates(red("A", "deposit not minted"), Gate::named("R"), Gate::named("ROOT")), G0 - 3600, G0);
    assert!(line.starts_with("G0 IS POSTPONED"), "{line}");
    let line = last_line(&gates(Gate::named("A"), Gate::named("R"), red("ROOT", "deadline passed")), G0 - 60, G0);
    assert!(line.starts_with("G0 IS POSTPONED"), "ROOT RED before G0: {line}");
    let now = G0 + 95 * 3600;
    let line = last_line(&gates(Gate::named("A"), red("R", "R has passed"), gate_root(now, G0, G0 + 96 * 3600, Some(false))), now, G0);
    assert_eq!(line, "ALERT: no snapshot root deposited in time, stop everything and warn the team lead");
    let now = G0 + 2 * 3600;
    let line = last_line(&gates(Gate::named("A"), Gate::named("R"), gate_root(now, G0, 0, Some(false))), now, G0);
    assert_eq!(line, "ALERT: old bridge not paused since G0, stop everything and warn the team lead");
    let line = last_line(&gates(red("A", "deposit not minted"), Gate::named("R"), Gate::named("ROOT")), now, G0);
    assert!(line.starts_with("G0 IS POSTPONED"), "A RED, ROOT GREEN: {line}");
}

/// The measured length of one read of gate A by `g-gates` on the mainnet-sized rehearsal: its first line at
/// 1797424632, its verdict at 1797425337, 705 s (/opt/jetsam-v17-logs/V174E1/gates-1.log, 16/12; mostly the node
/// headers of mseed1, mseed4, mseed2).
const GATE_A_READ_SECS_MEASURED: u64 = 705;

/// The lead's decision (19/12): gate A is read again 1 800 s after the previous read ENDS; its verdict is taken up to
/// GATE_A_MAX_AGE_SECS after a read ended, so the next read (1 800 s later, then a read as long as the measured one)
/// must end within that age: a co-signer is never left without a fresh gate A between two reads.
#[test]
#[allow(clippy::assertions_on_constants)] // the relation between the constants is what is locked
fn gate_a_is_read_every_1800_s_and_the_next_read_ends_before_the_last_is_too_old() {
    assert_eq!(GATE_A_EVERY_SECS, 1_800);
    assert_eq!(GATE_A_MAX_AGE_SECS, 3_600);
    assert!(
        GATE_A_EVERY_SECS + GATE_A_READ_SECS_MEASURED < GATE_A_MAX_AGE_SECS,
        "{GATE_A_EVERY_SECS} s + a read of {GATE_A_READ_SECS_MEASURED} s is not within {GATE_A_MAX_AGE_SECS} s"
    );
}

// ---------------------------------------------------------------- §17: points above the old bridge's final point

const G0: u64 = 1_800_000_000;
const D_SLOW: u64 = 86_400;

fn pending_point(byte: u8, height: u64, deposit_blocks: Vec<u64>, accepted_at: u64) -> PendingPoint {
    PendingPoint { id: [byte; 32], height, locked_height: height - 8, deposit_blocks, accepted_at: Ok(accepted_at) }
}

/// The old bridge in pause n° 1 (until G0 + 48 h) with a point P (0x50…, height 58, deposit block 45) accepted at
/// G0 + 2 h above its final point (0x40…); the final point's guard as noted at G0 (suspectMinted 0, L_new = L_old).
fn paused_with_p() -> OldTip {
    OldTip {
        tip_id: [0x50; 32],
        final_id: [0x40; 32],
        pending: vec![pending_point(0x50, 58, vec![45], G0 + 2 * 3600)],
        paused: Ok(true),
        paused_until: G0 + 48 * 3600,
        last_switch_at: Ok(G0 - 30 * 86_400),
        d_slow: Ok(D_SLOW),
        suspect_minted: Ok(0),
        suspect_minted_at_g0: Some(0),
        l_new: Some(Ok(L_OLD)),
        g0: G0,
        now: G0 + 10 * 3600,
        signing: false,
    }
}

/// The archive with a deposit at 45 (above L_old: P's).
fn archive_with_45() -> BTreeMap<u64, Body> {
    let mut a = archive();
    a.insert(45, Body::Read { block_id: id(45), deposits: vec![dep(45, 7)] });
    a
}

/// §17 (Q1, the lead's answer 19/12): the points above the final one are its descendants, canonical or not; a branch
/// from below the final point is not above it.
#[test]
fn the_points_above_the_final_one_are_its_descendants_canonical_or_not() {
    let mut p = HashMap::new();
    let mut add = |id: u8, parent: u8, l: u64| p.insert([id; 32], Accepted { parent: [parent; 32], cp: cp(l), deposit_blocks: vec![] });
    add(1, 0, 10); // genesis
    add(2, 1, 20); // final
    add(3, 2, 30); // canonical, above the final point
    add(4, 3, 40); // the tip
    add(5, 2, 31); // another branch above the final point (not canonical)
    add(6, 1, 21); // a branch from below the final point: not above it
    assert_eq!(above_final(&p, [2; 32]), vec![[3; 32], [5; 32], [4; 32]], "by height");
    assert!(above_final(&p, [4; 32]).is_empty(), "the tip final: nothing above it");
}

/// §17 red 1: the old bridge paused, a point P above its final point whose earliest finalization (max(acceptedAt,
/// lastSwitchAt, pausedUntil) + D_SLOW) comes after the root's deadline (gate ROOT's): gate A stays GREEN, with an
/// ALERT that names P (id, height, lockedHeight, acceptedAt, earliest) and the deposits it carries; the report line
/// "old bridge tipId / finalId" names both (Q3).
#[test]
fn gate_a_stays_green_with_an_alert_naming_a_point_above_the_final_one_that_cannot_be_final_before_the_root() {
    let a = archive_with_45();
    let c = judge_tip(&paused_with_p(), L_OLD, &a);
    assert!(c.red.is_empty(), "{c:?}");
    assert_eq!(c.alerts.len(), 1, "{c:?}");
    // earliest = max(G0 + 2 h, G0 − 30 d, G0 + 48 h) + 24 h = G0 + 72 h; deadline = min(G0 + 48 h − 1 h, G0 + 94 h)
    let alert = &c.alerts[0];
    for want in [
        "ALERT".to_string(),
        hex::encode([0x50; 32]),
        "height 58".into(),
        "lockedHeight 50".into(),
        format!("acceptedAt {}", G0 + 2 * 3600),
        format!("earliest {}", G0 + 72 * 3600),
        format!("deadline {}", G0 + 47 * 3600),
        "deposit blocks [45]".into(),
        hex::encode([7; 32]),
        "7000000 µJTM".into(),
    ] {
        assert!(alert.contains(&want), "{want} not in: {alert}");
    }
    assert!(c.notes.iter().any(|n| n.contains("old bridge tipId") && n.contains(&hex::encode([0x50; 32])) && n.contains(&hex::encode([0x40; 32]))), "{c:?}");
    let g = gate_a(&a, GL, L_OLD, &c, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert!(g.report().contains("  ORANGE: ALERT: old bridge point"), "{}", g.report());
    assert!(g.report().contains("  note: old bridge tipId"), "{}", g.report());
    // a deposit block the archive does not hold is said so
    let mut t = paused_with_p();
    t.pending[0].deposit_blocks = vec![45, 70];
    let c = judge_tip(&t, L_OLD, &a);
    assert!(c.red.is_empty() && c.alerts[0].contains("70: not in the archive"), "{c:?}");
}

/// §17 red 2a (the existing check, locked): pausedUntil read ≠ the minter's recordedPausedUntil (a pause rewritten, or an
/// unpause) is RED, even with every point above the final one tolerated.
#[test]
fn gate_a_with_a_tolerated_point_is_still_red_when_the_pause_is_not_the_recorded_one() {
    let a = archive_with_45();
    let c = judge_tip(&paused_with_p(), L_OLD, &a);
    assert!(c.red.is_empty(), "{c:?}");
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let pu = G0 + 48 * 3600;
    let s = |paused_until: u64| Supply {
        total_supply: total,
        burned: 0,
        burns: 0,
        first_burn_index: 1,
        next_burn_index: 1,
        recorded: Some(Recorded { supply: total, paused_until, old_paused_until: pu, root: false, at: None }),
        burn_log: &[],
    };
    let g = gate_a(&a, GL, L_OLD, &c, &listed(), &[], &nodes(&a), Some(s(pu - 46 * 3600)), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("recordGenesisSupply again")), "{}", g.report());
    assert!(gate_a(&a, GL, L_OLD, &c, &listed(), &[], &nodes(&a), Some(s(pu)), None, &all_minted).green());
}

/// §17 red 2, NOT REACHABLE ON CHAIN (Ajout 3, 2b): during a real pause earliest(P) ≥ pausedUntil + D_SLOW, and the
/// deadline is at most pausedUntil − 1 h, so earliest > deadline always holds. This test gives the pure function
/// INCONSISTENT inputs (paused() true with a pausedUntil before G0, a D_SLOW of 1 s) to lock the explicit computation:
/// a point whose earliest finalization is not after the deadline is RED.
#[test]
fn unreachable_on_chain_inconsistent_inputs_a_point_finalizable_by_the_deadline_is_red() {
    let t = OldTip { paused_until: G0 - 3600, d_slow: Ok(1), pending: vec![pending_point(0x50, 58, vec![45], G0 + 3600)], ..paused_with_p() };
    // deadline: G0 + 94 h (a pause ending before G0 gives no bound); earliest = G0 + 1 h + 1 s
    let c = judge_tip(&t, L_OLD, &archive_with_45());
    assert!(c.alerts.is_empty(), "{c:?}");
    assert!(c.red.iter().any(|r| r.contains("not after the root's deadline")), "{c:?}");
    assert!(c.red.iter().any(|r| r.contains(&hex::encode([0x50; 32]))), "the point named: {c:?}");
}

/// §17 red 3: an unpause (pausedUntil set to now: paused() false) makes P finalizable: RED.
#[test]
fn gate_a_is_red_when_an_unpause_makes_a_point_above_the_final_one_finalizable() {
    let now = G0 + 10 * 3600;
    let t = OldTip { paused: Ok(false), paused_until: now, ..paused_with_p() };
    let c = judge_tip(&t, L_OLD, &archive_with_45());
    assert!(c.alerts.is_empty(), "{c:?}");
    assert!(c.red.iter().any(|r| r.contains("not paused")), "{c:?}");
    let a = archive_with_45();
    assert!(!gate_a(&a, GL, L_OLD, &c, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted).green());
}

/// §17 red 4: no pause (before G0) and the tip is not the final point: RED, today's rule unchanged.
#[test]
fn gate_a_is_red_before_g0_when_the_tip_is_not_final() {
    let t = OldTip { paused: Ok(false), paused_until: 0, suspect_minted_at_g0: None, l_new: None, now: G0 - 3600, ..paused_with_p() };
    let c = judge_tip(&t, L_OLD, &archive_with_45());
    assert!(c.alerts.is_empty(), "{c:?}");
    assert!(c.red[0].contains("pending"), "{c:?}");
    assert!(c.red.iter().any(|r| r.contains("not paused")), "{c:?}");
    // the guard read and checked: the missing pause alone is RED
    let guarded = OldTip { paused: Ok(false), paused_until: 0, ..paused_with_p() };
    let c = judge_tip(&guarded, L_OLD, &archive_with_45());
    assert!(c.alerts.is_empty() && c.red[0].contains("pending") && c.red.iter().any(|r| r.contains("not paused")), "{c:?}");
    // the tip final, before G0 (nothing noted, no new bridge): no reason at all
    let t = OldTip { tip_id: [0x40; 32], pending: vec![], ..t };
    assert!(judge_tip(&t, L_OLD, &archive_with_45()).red.is_empty());
}

/// §17 red 5: the final point moved back (MN-3b: suspectMinted rose, or L_old is not the new bridge's L_new =
/// anchorBase() − 1): RED, with a point above it or not; and a point above it is tolerated only with the guard read.
#[test]
fn gate_a_is_red_when_the_old_bridges_final_point_moved_back() {
    let a = archive_with_45();
    let red = |t: OldTip, why: &str| {
        let c = judge_tip(&t, L_OLD, &a);
        assert!(c.alerts.is_empty() && c.red.iter().any(|r| r.contains(why)), "{why}: {c:?}");
    };
    red(OldTip { suspect_minted: Ok(5_000_000), ..paused_with_p() }, "suspectMinted");
    red(OldTip { l_new: Some(Ok(L_OLD + 1)), ..paused_with_p() }, "L_new");
    // the tip final (a rollback then a new final): RED all the same
    let at_final = OldTip { tip_id: [0x40; 32], pending: vec![], ..paused_with_p() };
    red(OldTip { suspect_minted: Ok(5_000_000), ..at_final.clone() }, "suspectMinted");
    red(OldTip { l_new: Some(Ok(L_OLD - 1)), ..at_final.clone() }, "L_new");
    assert!(judge_tip(&at_final, L_OLD, &a).red.is_empty());
    // the guard not readable: suspectMinted not noted at G0, or no new bridge genesis: a point is not tolerated
    red(OldTip { suspect_minted_at_g0: None, ..paused_with_p() }, "old_suspect_minted");
    red(OldTip { l_new: None, ..paused_with_p() }, "L_new not read");
}

/// §17 red 6: a read that fails (nodeOf, lastSwitchAt, D_SLOW, paused, suspectMinted, the new bridge's anchorBase): RED.
#[test]
fn gate_a_is_red_when_a_read_of_the_tolerance_fails() {
    let a = archive_with_45();
    let red = |t: OldTip, why: &str| {
        let c = judge_tip(&t, L_OLD, &a);
        assert!(c.alerts.is_empty() && c.red.iter().any(|r| r.contains(why)), "{why}: {c:?}");
    };
    let mut no_node = paused_with_p();
    no_node.pending[0].accepted_at = Err("timeout".into());
    red(no_node, "nodeOf");
    let mut unknown = paused_with_p();
    unknown.pending[0].accepted_at = Ok(0);
    red(unknown, "nodeOf");
    red(OldTip { last_switch_at: Err("timeout".into()), ..paused_with_p() }, "lastSwitchAt");
    red(OldTip { d_slow: Err("timeout".into()), ..paused_with_p() }, "D_SLOW");
    red(OldTip { paused: Err("timeout".into()), ..paused_with_p() }, "paused()");
    red(OldTip { suspect_minted: Err("timeout".into()), ..paused_with_p() }, "suspectMinted");
    red(OldTip { l_new: Some(Err("timeout".into())), ..paused_with_p() }, "anchorBase");
    // the tip final: the guard's reads still count
    let at_final = OldTip { tip_id: [0x40; 32], pending: vec![], ..paused_with_p() };
    red(OldTip { l_new: Some(Err("timeout".into())), ..at_final.clone() }, "anchorBase");
    red(OldTip { suspect_minted: Err("timeout".into()), ..at_final }, "suspectMinted");
    // the tip not among the points read above the final one (accepted after the logs read): RED
    red(OldTip { tip_id: [0x51; 32], ..paused_with_p() }, "not among the points");
}

/// §17: gates.toml notes suspectMinted at G0 (`old_suspect_minted`, optional before G0).
#[test]
fn gates_toml_takes_the_suspect_minted_noted_at_g0() {
    let base = "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"0x02\"\nl1_rpcs = [\"http://127.0.0.1:1\", \"http://127.0.0.1:2\"]\nl1_from_block = 1\nfirst_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\nnodes = []\n";
    assert_eq!(toml::from_str::<GatesConfig>(base).unwrap().old_suspect_minted, None);
    assert_eq!(toml::from_str::<GatesConfig>(&format!("old_suspect_minted = 0\n{base}")).unwrap().old_suspect_minted, Some(0));
}

/// The lead (19/12): a suspectMinted noted at G0 that does not fit in a u64 is refused when gates.toml is loaded, never
/// truncated nor wrapped (2^64, a negative value, a float, a string).
#[test]
fn gates_toml_refuses_a_suspect_minted_that_does_not_fit_in_a_u64() {
    let base = "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"0x02\"\nl1_rpcs = [\"http://127.0.0.1:1\", \"http://127.0.0.1:2\"]\nl1_from_block = 1\nfirst_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\nnodes = []\n";
    for v in ["18446744073709551616", "-1", "1.5", "\"0\""] {
        assert!(toml::from_str::<GatesConfig>(&format!("old_suspect_minted = {v}\n{base}")).is_err(), "old_suspect_minted = {v} was loaded");
    }
    assert_eq!(toml::from_str::<GatesConfig>(&format!("old_suspect_minted = 9223372036854775807\n{base}")).unwrap().old_suspect_minted, Some(i64::MAX as u64));
}

// ---------------------------------------------------------------- §17 "Même lot": the ids read by the second node

fn header_at(h: u64) -> crate::chain::HeaderInfo {
    crate::chain::HeaderInfo { height: h, id: id(h), prev: [0; 32], tx_root: [0; 32], timestamp: 1_000 + 180 * h, target: [0; 32], work: [0; 32], alloc_counter: 0, raw: vec![] }
}

/// §17 "Même lot": the first required node stops in the middle of the headers: nothing of its read is kept, the node
/// is unreachable, and the next one reads every id, the stamps and H(G0 − 24 h): gate A GREEN (it was RED: the ids
/// the first node read were kept and the second read none).
#[test]
fn a_node_that_stops_in_the_middle_of_the_headers_keeps_nothing_and_the_next_one_reads_them_all() {
    let a = archive();
    let cut_time = 1_000 + 180 * CUT;
    let healthy = |hs: &[u64]| -> anyhow::Result<Vec<Option<crate::chain::HeaderInfo>>> { Ok(hs.iter().map(|&h| Some(header_at(h))).collect()) };
    // the node answers the ids up to 25, then no more
    let stops = |hs: &[u64]| -> anyhow::Result<Vec<Option<crate::chain::HeaderInfo>>> { Ok(hs.iter().map(|&h| (h <= 25).then(|| header_at(h))).collect()) };
    let mut kept = HeadersRead::default();
    assert!(read_headers_once(&stops, GL, L_OLD, 60, cut_time, &mut kept).is_err(), "the first node is unreachable");
    read_headers_once(&healthy, GL, L_OLD, 60, cut_time, &mut kept).unwrap();
    assert_eq!(kept.ids, (GL + 1..=L_OLD).map(|h| (h, id(h))).collect::<BTreeMap<_, _>>(), "the second node read every id");
    assert_eq!((kept.stamps.len(), kept.h_cut), (61, Some(CUT)));
    let body = |h: u64, _: &[u8; 32]| -> anyhow::Result<Option<Vec<u8>>> { Ok(Some(vec![h as u8])) };
    let decode = |raw: &[u8], _: &[u8; 32]| -> anyhow::Result<Vec<FoundDeposit>> { Ok(read_deposits(&archive()[&(raw[0] as u64)]).unwrap().to_vec()) };
    let red = archive_reverified(&a, GL, L_OLD, &kept.ids, &body, &decode);
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &red, &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    // the node reads every id, then fails on the headers back from its tip: none of its ids kept either
    let back_fails = |hs: &[u64]| -> anyhow::Result<Vec<Option<crate::chain::HeaderInfo>>> {
        anyhow::ensure!(hs.first() == Some(&(GL + 1)), "connection reset");
        healthy(hs)
    };
    let mut kept = HeadersRead::default();
    assert!(read_headers_once(&back_fails, GL, L_OLD, 60, cut_time, &mut kept).is_err());
    assert_eq!(kept, HeadersRead::default(), "nothing kept");
    read_headers_once(&healthy, GL, L_OLD, 60, cut_time, &mut kept).unwrap();
    assert_eq!((kept.ids.len(), kept.stamps.len(), kept.h_cut), ((L_OLD - GL) as usize, 61, Some(CUT)));
    // read once: a node asked after a complete read reads nothing
    let never = |_: &[u64]| -> anyhow::Result<Vec<Option<crate::chain::HeaderInfo>>> { anyhow::bail!("not asked") };
    read_headers_once(&never, GL, L_OLD, 60, cut_time, &mut kept).unwrap();
}

// ---------------------------------------------------------------- §17 point 2: a pause after the root

/// §17 point 2: once the root is deposited, the minter's recordedPausedUntil ≠ the old bridge's pausedUntil (a pause
/// posed after the root) is an expected ALERT, not RED (depositRoot is not called again).
#[test]
fn a_pause_after_the_root_is_an_expected_alert_not_red() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let s = |root: bool| Supply {
        total_supply: total,
        burned: 0,
        burns: 0,
        first_burn_index: 1,
        next_burn_index: 1,
        recorded: Some(Recorded { supply: total, paused_until: G0 + 94 * 3600, old_paused_until: G0 + 30 * 86_400 + 48 * 3600, root, at: None }),
        burn_log: &[],
    };
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), Some(s(true)), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert!(g.orange.iter().any(|o| o.contains("pause after the root: expected")), "{}", g.report());
}

/// §17 point 2: no root deposited, the same gap stays RED (depositRoot would revert PauseChanged).
#[test]
fn a_pause_rewritten_before_the_root_stays_red() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let s = Supply {
        total_supply: total,
        burned: 0,
        burns: 0,
        first_burn_index: 1,
        next_burn_index: 1,
        recorded: Some(Recorded { supply: total, paused_until: G0 + 48 * 3600, old_paused_until: G0 + 94 * 3600, root: false, at: None }),
        burn_log: &[],
    };
    let g = gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), Some(s), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("recordGenesisSupply again")), "{}", g.report());
    assert!(!g.orange.iter().any(|o| o.contains("pause after the root")), "{}", g.report());
}

// ---------------------------------------------------------------- §17 point 3: tip < R near the end of the pause

const R: u64 = 75_000;

/// §17 point 3: from the old bridge's pausedUntil − 12 h on, with the Jetsam tip below R: ALERT "tip < R: pause n° 2
/// before <UTC>" while pause n° 2 is not posed; once the freeze budget is spent, ALERT "freeze cannot be extended
/// (GEL_BUDGET)". The tip at or above R: no alert.
#[test]
fn g_gates_alerts_when_the_tip_is_below_r_twelve_hours_before_the_pause_ends() {
    let p1 = G0 + 48 * 3600; // pause n° 1 only
    let one = [(G0, 48 * 3600)];
    let at = p1 - 12 * 3600;
    let al = pause_alerts(at, G0, p1, &Ok(D_SLOW), Some(R - 1), R, &one);
    assert_eq!(al.len(), 1, "{al:?}");
    assert!(al[0].starts_with("ALERT: tip < R: pause n° 2 before 2027-01-17 08:00:00 UTC"), "{al:?}");
    assert!(pause_alerts(at, G0, p1, &Ok(D_SLOW), Some(R), R, &one).is_empty(), "the tip at R");
    assert!(pause_alerts(at - 1, G0, p1, &Ok(D_SLOW), Some(R - 1), R, &one).is_empty(), "before pausedUntil − 12 h");
    assert!(!pause_alerts(at, G0, p1, &Ok(D_SLOW), None, R, &one).is_empty(), "the tip not read: not known to be at R");
    // pause n° 2 posed near G0 + 46 h: the budget (96 h in 30 days) is spent
    let p2 = G0 + 94 * 3600;
    let two = [(G0, 48 * 3600), (G0 + 46 * 3600, 48 * 3600)];
    let al = pause_alerts(p2 - 12 * 3600, G0, p2, &Ok(D_SLOW), Some(R - 1), R, &two);
    assert_eq!(al.len(), 1, "{al:?}");
    assert!(al[0].starts_with("ALERT: tip < R at pausedUntil − 12 h: freeze cannot be extended (GEL_BUDGET), old fast lane cut at pausedUntil + D_SLOW"), "{al:?}");
    assert!(al[0].contains("2027-01-20 06:00:00 UTC"), "pausedUntil + D_SLOW = G0 + 118 h: {al:?}");
    assert!(pause_alerts(p2 - 12 * 3600, G0, p2, &Ok(D_SLOW), Some(R), R, &two).is_empty(), "the tip at R");
    // before G0 (a pause over before G0, or none): no pause of the snapshot's, nothing said
    assert!(pause_alerts(G0 - 3600, G0, 0, &Ok(D_SLOW), Some(R - 1), R, &[]).is_empty());
}

/// The freeze budget as the old bridge counts it (d56ca97:792-803): the declared durations of the pauses started in
/// the last 30 days, at most 96 h and 4 pauses.
#[test]
fn the_freeze_budget_counts_the_pauses_started_in_the_last_30_days() {
    let now = G0 + 50 * 3600;
    assert!(!gel_budget_spent(&[(G0, 48 * 3600)], now));
    assert!(gel_budget_spent(&[(G0, 48 * 3600), (G0 + 46 * 3600, 48 * 3600)], now));
    assert!(!gel_budget_spent(&[(now - 30 * 86_400, 48 * 3600), (G0, 48 * 3600)], now), "a pause started 30 days ago is out of the window");
    assert!(gel_budget_spent(&[(G0, 3600), (G0 + 1, 3600), (G0 + 2, 3600), (G0 + 3, 3600)], now), "4 pauses in the window");
}

/// §17 point 3: the old bridge's `Paused(until, duration)` logs are read with the others (their block and declared
/// duration).
#[test]
fn the_old_bridges_pauses_are_read_with_its_logs() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10)], pauses: vec![(7_000, 1_800_172_800, 48 * 3600)], records: vec![], st: Default::default() };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 12_000, &|_| {}).unwrap();
    assert_eq!(logs.pauses, vec![(7_000, 48 * 3600)]);
    assert_eq!(logs.burns, 1);
}

// ---------------------------------------------------------------- N-02: a holder's burn after the last record

/// The archive's supply with two burns before the minter's record (blocks 100 and 200, 1 µJTM each … 1 000 000 µJTM),
/// the record at L1 block 300 (log index 5), and the burns `after` (index, amount, block, log index) made since: what
/// gate A reads then.
fn burned_after_the_record(a: &BTreeMap<u64, Body>, after: &'static [Burn], recorded_supply_delta: i128) -> Supply<'static> {
    let total = sup(a, L_OLD).unwrap().total_supply;
    let before = [Burn { index: 1, amount: 1_000_000, block: 100, log_index: 3 }, Burn { index: 2, amount: 1_000_000, block: 200, log_index: 3 }];
    let log: &'static [Burn] = Box::leak(before.iter().chain(after).copied().collect::<Vec<_>>().into_boxed_slice());
    let burned: u128 = log.iter().map(|b| u128::from(b.amount)).sum();
    let at_record = total - 2_000_000;
    Supply {
        total_supply: total - burned,
        burned,
        burns: log.len() as u64,
        first_burn_index: 1,
        next_burn_index: 1 + log.len() as u64,
        recorded: Some(Recorded {
            supply: (at_record as i128 + recorded_supply_delta) as u128,
            paused_until: G0 + 94 * 3600,
            old_paused_until: G0 + 94 * 3600,
            root: false,
            at: Some((300, 5)),
        }),
        burn_log: log,
    }
}

/// N-02 (the lead's decision): a holder burns old wJTM after the minter's last record; the record is then above
/// deposits minted − burned by exactly the burns after its block: gate A GREEN, with a note that names each of those
/// burns (index, amount, block). A burn in the record's own block counts when its log comes after the record's.
#[test]
fn a_burn_after_the_record_keeps_gate_a_green_with_a_note_naming_it() {
    let a = archive();
    let with = |s: Supply| gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), Some(s), None, &all_minted);
    static ONE: [Burn; 1] = [Burn { index: 3, amount: 500_000, block: 400, log_index: 2 }];
    let g = with(burned_after_the_record(&a, &ONE, 0));
    assert!(g.green(), "{}", g.report());
    let note = g.notes.iter().find(|n| n.contains("minter recorded") && n.contains("after")).unwrap_or_else(|| panic!("no note: {}", g.report()));
    for want in ["index 3", "500000 µJTM", "block 400"] {
        assert!(note.contains(want), "{want} not in: {note}");
    }
    // two burns after the record, one of them in the record's own block after its log
    static TWO: [Burn; 2] = [Burn { index: 3, amount: 500_000, block: 300, log_index: 9 }, Burn { index: 4, amount: 7, block: 450, log_index: 0 }];
    let g = with(burned_after_the_record(&a, &TWO, 0));
    assert!(g.green(), "{}", g.report());
    assert!(g.notes.iter().any(|n| n.contains("index 3") && n.contains("block 300") && n.contains("index 4") && n.contains("block 450")), "{}", g.report());
}

/// N-02: any other gap stays RED, and its message says what to do: a record above deposits minted − burned by
/// something else than the burns after it (one µJTM more, or a burn in the record's block BEFORE its log), a record
/// whose log is not among the logs read, a record below.
#[test]
fn a_gap_that_is_not_the_burns_after_the_record_stays_red_and_says_what_to_do() {
    let a = archive();
    let with = |s: Supply| gate_a(&a, GL, L_OLD, &TipCheck::default(), &listed(), &[], &nodes(&a), Some(s), None, &all_minted);
    static ONE: [Burn; 1] = [Burn { index: 3, amount: 500_000, block: 400, log_index: 2 }];
    // T-01 (third Fable review): the minter takes one record per pause of the old bridge (N-01, RecordedThisPause): the
    // message says to record in a NEW pause, never "again during the pause"
    let says_what_to_do = |g: &Gate| {
        g.red.iter().any(|r| {
            r.contains("minter recorded")
                && r.contains("a new pause of the old bridge")
                && r.contains("RecordedThisPause")
                && r.contains("B after")
                && !r.contains("again during the pause")
        })
    };
    // one µJTM above the burns after the record
    let g = with(burned_after_the_record(&a, &ONE, 1));
    assert!(!g.green() && says_what_to_do(&g), "{}", g.report());
    // the burn is in the record's block, but BEFORE its log: the record already holds it, the gap is unexplained
    static BEFORE: [Burn; 1] = [Burn { index: 3, amount: 500_000, block: 300, log_index: 4 }];
    let g = with(burned_after_the_record(&a, &BEFORE, 0));
    assert!(!g.green() && says_what_to_do(&g), "{}", g.report());
    // the record's own log not read
    let mut s = burned_after_the_record(&a, &ONE, 0);
    s.recorded = s.recorded.map(|r| Recorded { at: None, ..r });
    let g = with(s);
    assert!(!g.green() && says_what_to_do(&g), "{}", g.report());
    // the record below deposits minted − burned: the supply rose since it, depositRoot reverts SupplyRose
    let g = with(burned_after_the_record(&a, &ONE, -500_001));
    assert!(!g.green(), "{}", g.report());
    assert!(g.red.iter().any(|r| r.contains("minter recorded") && r.contains("SupplyRose") && r.contains("warn the team lead")), "{}", g.report());
}

/// N-02: the `Burned` events are read with their L1 block and log index, and the minter's `GenesisSupplyRecorded` with
/// the old bridge's logs (one `eth_getLogs` a window, both contracts); the last record is found by its values; a
/// minter that changes (none before G0, then the new bridge's) makes everything read again from the start.
#[test]
fn the_burns_blocks_and_the_minters_records_are_read_with_the_old_bridges_logs() {
    let l1 = L1Logs {
        burns: vec![(1_500, 1, 10), (7_000, 2, 20)],
        pauses: vec![],
        records: vec![(6_000, 4, 1_000, 1_800_172_800), (7_000, 12, 980, 1_800_172_800)],
        st: Default::default(),
    };
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 12_000, &|_| {}).unwrap();
    assert!(logs.records.is_empty(), "no minter, no record asked");
    windows(&l1);
    logs.read_on(&l1, OLD_BRIDGE, Some((MINTER, 5_500)), 1_000, 5_000, 12_500, &|_| {}).unwrap();
    assert_eq!(
        windows(&l1),
        vec![(12_001, 12_500), (5_500, 10_499), (10_500, 12_500)],
        "a new minter (21/12, the lead's decision A): the old bridge read on, the minter read apart from its own first block"
    );
    assert_eq!(
        logs.burn_log,
        vec![Burn { index: 1, amount: 10, block: 1_500, log_index: 10 }, Burn { index: 2, amount: 20, block: 7_000, log_index: 10 }]
    );
    assert_eq!((logs.burns, logs.burned), (2, 30), "nothing counted twice");
    assert_eq!(
        logs.records,
        vec![
            RecordLog { block: 6_000, log_index: 4, supply: 1_000, paused_until: 1_800_172_800 },
            RecordLog { block: 7_000, log_index: 12, supply: 980, paused_until: 1_800_172_800 }
        ]
    );
    assert_eq!(logs.last_record(980, 1_800_172_800), Some((7_000, 12)));
    assert_eq!(logs.last_record(1_000, 1_800_172_800), None, "not the last record's values");
    logs.read_on(&l1, OLD_BRIDGE, Some((MINTER, 5_500)), 1_000, 5_000, 13_000, &|_| {}).unwrap();
    assert_eq!(windows(&l1), vec![(12_501, 13_000), (12_501, 13_000)], "the same minter: only the new blocks, each apart");
}

// ---------------------------------------------------------------- N-11: a failed read of gate A is retried sooner

/// N-11 (the lead's decision): a read of gate A that FAILED is tried again after the short retry, not after the whole
/// cycle; a read that ended (GREEN or RED) waits the cycle.
#[test]
fn a_failed_read_of_gate_a_is_tried_again_after_the_retry_not_the_whole_cycle() {
    let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = reads.clone();
    let w = GateAWatch::spawn(
        move || match counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst) {
            0 | 1 => anyhow::bail!("the L1 endpoint did not answer"),
            _ => Ok(Gate::named("A")),
        },
        std::time::Duration::from_secs(3600),
        std::time::Duration::from_millis(20),
    )
    .unwrap();
    let t0 = std::time::Instant::now();
    while w.current(crate::now_unix()).is_err() && t0.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(w.current(crate::now_unix()).is_ok_and(|g| g.green()), "two failed reads, then a GREEN one: {:?}", w.current(crate::now_unix()));
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 3, "a read that ended waits the whole cycle");
}

/// N-11: the retry after a failed read (the lead asked for a bounded value): 60 s. Below the cycle, at least 30 s (one
/// read at a time, a dead endpoint asked at most once a minute), and with a read as long as the measured one it ends
/// within the verdict's age: a co-signer whose read failed has gate A again within 60 + 705 s instead of 1 800 + 705 s.
#[test]
#[allow(clippy::assertions_on_constants)] // the relation between the constants is what is locked
fn a_failed_read_of_gate_a_is_retried_after_60_s() {
    assert_eq!(GATE_A_RETRY_SECS, 60);
    assert!((30..GATE_A_EVERY_SECS).contains(&GATE_A_RETRY_SECS));
    assert!(GATE_A_RETRY_SECS + GATE_A_READ_SECS_MEASURED < GATE_A_MAX_AGE_SECS);
}

// ---------------------------------------------------------------- N-04: fail closed

/// N-04 (the lead's decision): from G0 on, a missing guard is RED whatever the tip: the tip final with no L_new (no
/// new_bridge, or its genesis not installed) or with no suspectMinted noted at G0 (it was skipped silently). Before
/// the planned G0 the new bridge does not exist yet and g-gates decides G0: a note (RED there would postpone G0 for
/// ever); a point above the final one is RED before G0 as before.
#[test]
fn a_missing_guard_is_red_from_g0_on_whatever_the_tip() {
    let a = archive_with_45();
    let at_final = OldTip { tip_id: [0x40; 32], pending: vec![], ..paused_with_p() };
    assert!(judge_tip(&at_final, L_OLD, &a).red.is_empty(), "the guard read and checked");
    let c = judge_tip(&OldTip { l_new: None, ..at_final.clone() }, L_OLD, &a);
    assert!(c.red.iter().any(|r| r.contains("L_new not read")), "the tip final, l_new None: {c:?}");
    let c = judge_tip(&OldTip { suspect_minted_at_g0: None, ..at_final.clone() }, L_OLD, &a);
    assert!(c.red.iter().any(|r| r.contains("old_suspect_minted")), "the tip final, nothing noted at G0: {c:?}");
    let g = gate_a(&a, GL, L_OLD, &judge_tip(&OldTip { l_new: None, ..at_final.clone() }, L_OLD, &a), &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(!g.green() && g.red.iter().any(|r| r.contains("L_new not read")), "{}", g.report());
    // before the planned G0: said, not RED
    let before = OldTip { l_new: None, suspect_minted_at_g0: None, now: G0 - 1, ..at_final };
    let c = judge_tip(&before, L_OLD, &a);
    assert!(c.red.is_empty() && c.notes.iter().any(|n| n.contains("from G0 on")), "{c:?}");
}

/// The gates.toml of a co-signer (N-04), its old bridge 0x5252…, and `extra` lines.
fn cosign_gates_toml(extra: &str) -> GatesConfig {
    toml::from_str(&format!(
        "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"0x{}\"\nl1_rpcs = [\"http://127.0.0.1:1\", \"http://127.0.0.1:2\"]\nl1_from_block = 1\n\
         first_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\n{extra}nodes = []\n",
        "52".repeat(20)
    ))
    .unwrap()
}

/// N-04 (the lead's decision): jg-relay in cosign mode refuses at start a gates_config whose new_bridge is absent or
/// not [cosign]'s bridge (the relay.toml's l1_bridge), with no old_suspect_minted, or whose old_bridge is not the
/// snapshot minter's oldBridge() read at start.
#[test]
fn a_cosigner_refuses_a_gates_config_without_its_guards() {
    let (bridge, old) = ([0x2b; 20], [0x52; 20]);
    let nb = format!("new_bridge = \"0x{}\"\n", "2b".repeat(20));
    let ok = cosign_gates_toml(&format!("{nb}old_suspect_minted = 0\n"));
    check_cosign_gates(&ok, &bridge, &old).unwrap();
    let why = |g: &GatesConfig, bridge: &[u8; 20], old: &[u8; 20]| match check_cosign_gates(g, bridge, old) {
        Ok(_) => panic!("taken: {g:?}"),
        Err(e) => format!("{e:#}"),
    };
    let w = why(&cosign_gates_toml("old_suspect_minted = 0\n"), &bridge, &old);
    assert!(w.contains("new_bridge") && w.contains("absent"), "{w}");
    let w = why(&ok, &[0x2c; 20], &old);
    assert!(w.contains("new_bridge") && w.contains(&"2c".repeat(20)), "another bridge: {w}");
    let w = why(&cosign_gates_toml(&nb), &bridge, &old);
    assert!(w.contains("old_suspect_minted"), "{w}");
    let w = why(&ok, &bridge, &[0x53; 20]);
    assert!(w.contains("old_bridge") && w.contains("oldBridge()") && w.contains(&"53".repeat(20)), "{w}");
}

/// A Base endpoint that answers the snapshot minter's `oldBridge()` (and its chain), or nothing.
struct MinterBase {
    chain: u64,
    old_bridge: [u8; 20],
    down: bool,
}

impl crate::base_capture::BaseRpc for MinterBase {
    fn rpc(&self, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        anyhow::ensure!(!self.down, "{method}: connection refused");
        match method {
            "eth_chainId" => Ok(serde_json::json!(format!("0x{:x}", self.chain))),
            "eth_call" => {
                assert_eq!(params[0]["data"], serde_json::json!(format!("0x{}", hex::encode(crate::l1::selector("oldBridge()")))));
                Ok(serde_json::json!(format!("0x{}{}", "00".repeat(12), hex::encode(self.old_bridge))))
            }
            other => anyhow::bail!("{other} not served"),
        }
    }
}

/// N-04: the minter's oldBridge() is read at start on the gates' Base endpoints as F-04 reads Base: two that answer
/// and agree; one down of three set aside; one alone, two that disagree, or another chain: refused.
#[test]
fn the_minters_old_bridge_is_read_at_start_on_two_endpoints_that_agree() {
    let m = |old_bridge: u8, down: bool| MinterBase { chain: 8453, old_bridge: [old_bridge; 20], down };
    let read = |eps: &[&MinterBase]| {
        let named: Vec<(String, &dyn crate::base_capture::BaseRpc)> = eps.iter().enumerate().map(|(i, e)| (format!("l1_rpcs[{i}]"), *e as &dyn crate::base_capture::BaseRpc)).collect();
        minter_old_bridge_agreed(&named, 8453, &[0x5d; 20])
    };
    assert_eq!(read(&[&m(0x52, false), &m(0x52, false)]).unwrap(), [0x52; 20]);
    assert_eq!(read(&[&m(0x52, false), &m(0, true), &m(0x52, false)]).unwrap(), [0x52; 20], "one down set aside");
    assert!(read(&[&m(0x52, false), &m(0, true)]).is_err(), "one alone");
    let e = format!("{:#}", read(&[&m(0x52, false), &m(0x53, false)]).unwrap_err());
    assert!(e.contains("disagree") && e.contains("l1_rpcs[0]") && e.contains("l1_rpcs[1]"), "{e}");
    let other = MinterBase { chain: 1, ..m(0x52, false) };
    assert!(read(&[&m(0x52, false), &other]).is_err(), "another chain");
}

/// gates.toml (N-04): gate A reads Base on `l1_rpcs`; the single `l1_rpc` of before is no longer read.
#[test]
fn gates_toml_reads_gate_a_on_l1_rpcs_not_a_single_l1_rpc() {
    let base = "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"0x02\"\nl1_from_block = 1\nfirst_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\nnodes = []\n";
    let cfg = toml::from_str::<GatesConfig>(&format!("l1_rpcs = [\"https://a.example.com\", \"https://b.example.org\"]\n{base}")).unwrap();
    assert_eq!(cfg.l1_rpcs.len(), 2);
    assert!(toml::from_str::<GatesConfig>(&format!("l1_rpc = \"https://a.example.com\"\n{base}")).is_err(), "one endpoint is refused");
}

/// N-04: gate A needs two Base endpoints at least, none twice, each on its own host (the rule of fast-run's --base,
/// F-04): refused before anything is read.
#[test]
fn gate_a_needs_two_base_endpoints_on_two_hosts_before_anything_is_read() {
    let with = |rpcs: &[&str]| {
        let mut g = cosign_gates_toml("");
        g.l1_rpcs = rpcs.iter().map(|u| u.to_string()).collect();
        match read(&g, &mut BTreeMap::new(), &|_| {}) {
            Ok(_) => panic!("read"),
            Err(e) => format!("{e:#}"),
        }
    };
    let e = with(&["https://a.example.com/k1"]);
    assert!(e.contains("l1_rpcs") && e.contains("2 Base RPCs"), "{e}");
    let e = with(&["https://a.example.com/k1", "https://a.example.com/k2"]);
    assert!(e.contains("l1_rpcs") && e.contains("one host"), "{e}");
}

// N-04: a Base endpoint for gate A's whole reading of Base.

const NEW_BRIDGE: &str = "0x2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b";
const OLD_WJTM: &str = "0x7070707070707070707070707070707070707070";
const PU: u64 = G0 + 94 * 3600;

/// The old bridge's final point: deposits up to L_old (4 of them, in blocks 15, 22, 33), its genesis point at GL.
fn final_point() -> Checkpoint {
    Checkpoint { deposit_count: 4, ..cp(L_OLD) }
}

/// One Base endpoint as gate A reads it, at any block: the old bridge (genesis point at GL, its final point and tip at
/// L_old, every deposit minted, paused until PU, suspectMinted 0), the old wJTM (`total_supply`), the new bridge (its
/// genesis at L_old) and its minter (the supply recorded at L1 block 600, log index 1); every `eth_call` block tag kept.
struct GateBase {
    latest: u64,
    total_supply: u128,
    down: bool,
    tags: Mutex<BTreeSet<String>>,
}

fn gate_base(latest: u64, total_supply: u128) -> GateBase {
    GateBase { latest, total_supply, down: false, tags: Mutex::new(BTreeSet::new()) }
}

impl crate::base_capture::BaseRpc for GateBase {
    fn rpc(&self, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        use serde_json::json;
        anyhow::ensure!(!self.down, "{method}: connection refused");
        let num = |v: &serde_json::Value| u64::from_str_radix(v.as_str().unwrap_or_default().trim_start_matches("0x"), 16);
        let w = |x: u128| json!(format!("0x{x:064x}"));
        let addr = |a: &str| json!(format!("0x{}{}", "00".repeat(12), a.trim_start_matches("0x")));
        match method {
            "eth_chainId" => Ok(json!("0x2105")),
            "eth_blockNumber" => Ok(json!(format!("0x{:x}", self.latest))),
            "eth_getBlockByNumber" => {
                let n = num(&params[0])?;
                Ok(json!({"number": format!("0x{n:x}"), "hash": format!("0x{n:064x}"), "timestamp": format!("0x{:x}", 1_790_000_000 + 2 * n)}))
            }
            "eth_getLogs" => {
                let (from, to) = (num(&params[0]["fromBlock"])?, num(&params[0]["toBlock"])?);
                let mut logs = Vec::new();
                // the old bridge's logs to a filter that names it only (21/12: the minter is read apart)
                let names_bridge = params[0]["address"].to_string().to_ascii_lowercase().contains(&OLD_BRIDGE[2..]);
                // the genesis point, as initGenesis emits it (CheckpointAccepted, parent 0, no deposit block)
                if (from..=to).contains(&400) && names_bridge {
                    let g = cp(GL);
                    let mut data: Vec<u8> = g.words().concat();
                    for x in [0u64, 12 * 32, 0] {
                        data.extend_from_slice(&crate::checkpoint::w64(x));
                    }
                    logs.push(json!({"address": OLD_BRIDGE, "blockNumber": "0x190", "logIndex": "0x0",
                        "topics": [crate::l1::TOPIC_CHECKPOINT_ACCEPTED, format!("0x{}", hex::encode(g.id())), format!("0x{:064x}", 0)],
                        "data": format!("0x{}", hex::encode(data))}));
                }
                if (from..=to).contains(&500) && names_bridge {
                    let f = final_point();
                    let mut data: Vec<u8> = f.words().concat();
                    for x in [0u64, 12 * 32, 3, 15, 22, 33] {
                        data.extend_from_slice(&crate::checkpoint::w64(x));
                    }
                    logs.push(json!({"address": OLD_BRIDGE, "blockNumber": "0x1f4", "logIndex": "0x0",
                        "topics": [crate::l1::TOPIC_CHECKPOINT_ACCEPTED, format!("0x{}", hex::encode(f.id())), format!("0x{}", hex::encode(cp(GL).id()))],
                        "data": format!("0x{}", hex::encode(data))}));
                }
                if (from..=to).contains(&600) && params[0]["address"].to_string().to_ascii_lowercase().contains(&MINTER[2..]) {
                    logs.push(json!({"address": MINTER, "blockNumber": "0x258", "logIndex": "0x1", "topics": [crate::snapshot::GENESIS_SUPPLY_RECORDED_TOPIC],
                        "data": format!("0x{:064x}{PU:064x}", 10_000_000u128)}));
                }
                Ok(serde_json::Value::Array(logs))
            }
            "eth_call" => {
                self.tags.lock().unwrap().insert(params[1].as_str().unwrap_or_default().to_string());
                let to = params[0]["to"].as_str().unwrap_or_default().to_ascii_lowercase();
                let data = hex::decode(params[0]["data"].as_str().unwrap_or_default().trim_start_matches("0x"))?;
                let is = |s: &str| data[..4] == crate::l1::selector(s);
                let (ob, nb, mi, tk) = (to == OLD_BRIDGE, to == NEW_BRIDGE, to == MINTER, to == OLD_WJTM);
                Ok(match () {
                    _ if ob && is("genesisId()") => json!(format!("0x{}", hex::encode(cp(GL).id()))),
                    _ if ob && (is("finalId()") || is("tip()")) => json!(format!("0x{}", hex::encode(final_point().id()))),
                    _ if ob && is("anchorBase()") => w(u128::from(GL) + 1),
                    _ if ob && is("token()") => addr(OLD_WJTM),
                    _ if ob && is("nextBurnIndex()") => w(1),
                    _ if ob && is("pausedUntil()") => w(u128::from(PU)),
                    _ if ob && is("paused()") => w(1),
                    _ if ob && is("lastSwitchAt()") => w(0),
                    _ if ob && is("D_SLOW()") => w(u128::from(D_SLOW)),
                    _ if ob && is("suspectMinted()") => w(0),
                    _ if ob && is("depositsFromHeight()") => w(0),
                    _ if ob && is("isMinted(bytes32)") => w(1),
                    _ if tk && is("totalSupply()") => w(self.total_supply),
                    _ if nb && is("genesisId()") => w(0xabc),
                    _ if nb && is("anchorBase()") => w(u128::from(L_OLD) + 1),
                    _ if nb && is("snapshotter()") => addr(MINTER),
                    _ if mi && is("snapshotBurnIndex()") => w(0),
                    _ if mi && is("recordedPausedUntil()") => w(u128::from(PU)),
                    _ if mi && is("genesisSupply()") => w(10_000_000),
                    _ => anyhow::bail!("eth_call not served: {to} 0x{}", hex::encode(&data[..4])),
                })
            }
            other => anyhow::bail!("{other} not served"),
        }
    }
}

fn gate_base_cfg() -> GatesConfig {
    let mut g = cosign_gates_toml(&format!("new_bridge = \"{NEW_BRIDGE}\"\nold_suspect_minted = 0\n"));
    g.old_bridge = OLD_BRIDGE.into();
    g.l1_from_block = 100;
    g
}

fn named<'a>(eps: &[&'a GateBase]) -> Vec<(String, &'a dyn crate::base_capture::BaseRpc)> {
    eps.iter().enumerate().map(|(i, e)| (format!("l1_rpcs[{i}]"), *e as &dyn crate::base_capture::BaseRpc)).collect()
}

/// N-04: gate A reads Base on every endpoint at ONE block (the lowest readable head, 12 blocks below the latest), the
/// old bridge's logs of each endpoint kept apart; two that agree: no RED, and the minter's record found in the logs.
#[test]
fn gate_a_reads_base_at_one_block_on_each_endpoint() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_003, 10_000_000));
    let mut logs = BTreeMap::new();
    let (at, agreed) = read_base_on(&named(&[&e0, &e1]), &gate_base_cfg(), &mut logs, &archive(), &|_| {}).unwrap();
    assert_eq!(at, 1_000 - crate::relayer::DEFAULT_L1_CONFIRMATIONS);
    assert!(agreed.red.is_empty() && agreed.aside.is_empty(), "{agreed:?}");
    for e in [&e0, &e1] {
        assert_eq!(*e.tags.lock().unwrap(), [format!("0x{at:x}")].into_iter().collect::<BTreeSet<_>>(), "every eth_call at block {at}");
    }
    assert_eq!(logs.keys().cloned().collect::<Vec<_>>(), vec!["l1_rpcs[0]".to_string(), "l1_rpcs[1]".to_string()]);
    let b = &agreed.base;
    assert_eq!((b.total_supply, b.final_id, b.l_new.clone()), (10_000_000, final_point().id(), Some(Ok(L_OLD))));
    assert_eq!(b.recorded.map(|r| (r.supply, r.at)), Some((10_000_000, Some((600, 1)))));
    assert_eq!(b.minted.len(), 4);
    assert!(b.minted.values().all(|m| *m));
}

/// N-04 (the lead's red test): two Base endpoints that disagree (one µJTM of old wJTM more on one): gate A RED, both
/// named with what differs; one endpoint down of three is set aside, the two others agreeing; one alone: not read.
#[test]
fn two_base_endpoints_that_disagree_make_gate_a_red() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_001));
    let (_, agreed) = read_base_on(&named(&[&e0, &e1]), &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    assert!(
        agreed.red.iter().any(|r| r.contains("l1_rpcs[0]") && r.contains("l1_rpcs[1]") && r.contains("disagree") && r.contains("totalSupply")),
        "{agreed:?}"
    );
    let down = GateBase { down: true, ..gate_base(1_000, 0) };
    let e2 = gate_base(1_000, 10_000_000);
    let (_, agreed) = read_base_on(&named(&[&e0, &down, &e2]), &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    assert!(agreed.red.is_empty(), "{agreed:?}");
    assert!(agreed.aside.len() == 1 && agreed.aside[0].contains("l1_rpcs[1]"), "{agreed:?}");
    let e = read_base_on(&named(&[&e0, &down]), &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).map(|_| ()).unwrap_err();
    assert!(format!("{e:#}").contains("two independent"), "{e:#}");
}

/// G0 (24/12, the lead): two endpoints that read the same logs agree whatever window each one asks (publicnode 10 000,
/// drpc 100 on its free plan) and whatever the logs look like as each one gave them (fields in another order, a field
/// more such as blockTimestamp or removed): only what was read is compared.
#[test]
fn two_endpoints_that_read_the_same_logs_agree_whatever_their_window_and_raw_answers() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_000));
    let (_, agreed) = read_base_on(&named(&[&e0, &e1]), &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    let a = agreed.base;
    assert!(a.logs.points.len() == 2 && !a.logs.raw.is_empty() && !a.logs.minter_raw.is_empty(), "{:?}", a.logs);
    // (1) another window kept
    let mut b = a.clone();
    b.logs.window = Some(if a.logs.window == Some(100) { 10_000 } else { 100 });
    assert!(base_disagreement(&a, &b).is_empty(), "another window: {:?}", base_disagreement(&a, &b));
    // (2) the same logs given otherwise: fields in another order, a field more
    let mut b = a.clone();
    for raw in [&mut b.logs.raw, &mut b.logs.minter_raw] {
        raw.reverse();
        for log in raw.iter_mut() {
            let mut o = serde_json::Map::new();
            o.insert("removed".into(), serde_json::json!(false));
            o.insert("blockTimestamp".into(), serde_json::json!("0x6789"));
            o.extend(log.as_object().unwrap().clone());
            *log = serde_json::Value::Object(o);
        }
    }
    assert!(base_disagreement(&a, &b).is_empty(), "the same logs given otherwise: {:?}", base_disagreement(&a, &b));
}

/// G0 (24/12, the lead): the guard still bites on what was read: a point, a burn, a pause, the minter's records or the
/// last block read that differ make the two endpoints disagree on the old bridge's logs.
#[test]
fn two_endpoints_that_read_another_point_or_burn_still_disagree() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_000));
    let (_, agreed) = read_base_on(&named(&[&e0, &e1]), &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    let a = agreed.base;
    let logs = "the old bridge's logs";
    let differs: Vec<(&str, Box<dyn Fn(&mut OldBridgeLogs)>)> = vec![
        ("a point less", Box::new(|l| {
            let k = *l.points.keys().next().unwrap();
            l.points.remove(&k);
        })),
        ("a burn more", Box::new(|l| {
            l.burns += 1;
            l.burned += 7;
            l.burn_indices.insert(99);
        })),
        ("a pause more", Box::new(|l| l.pauses.push((700, 3600)))),
        ("no minter's record", Box::new(|l| l.records.clear())),
        ("another last block", Box::new(|l| l.last = Some((999, "0x01".into())))),
    ];
    for (what, change) in differs {
        let mut b = a.clone();
        change(&mut b.logs);
        let d = base_disagreement(&a, &b);
        assert!(d.iter().any(|x| x.starts_with(logs)), "{what}: {d:?}");
    }
}

// ---------------------------------------------------------------- N-10: two pauses, the budget not spent

/// N-10 (the lead's decision): two pauses in the freeze window totalling less than the 96 h budget (pause n° 2
/// shorter than 48 h) and the tip still below R at pausedUntil − 12 h: an ALERT too (it said nothing), with what the
/// budget still allows and when the old fast lane is cut; the tip at R: nothing.
#[test]
fn g_gates_alerts_when_two_pauses_leave_the_budget_unspent_and_the_tip_is_below_r() {
    let p2 = G0 + 86 * 3600; // pause n° 2 of 40 h posed at G0 + 46 h
    let two = [(G0, 48 * 3600), (G0 + 46 * 3600, 40 * 3600)];
    assert!(!gel_budget_spent(&two, p2 - 12 * 3600), "88 h of 96 h, 2 pauses of 4");
    let al = pause_alerts(p2 - 12 * 3600, G0, p2, &Ok(D_SLOW), Some(R - 1), R, &two);
    assert_eq!(al.len(), 1, "{al:?}");
    assert!(al[0].starts_with("ALERT: tip < R at pausedUntil − 12 h: 2 pauses posed"), "{al:?}");
    assert!(al[0].contains("88 h of the 96 h") && al[0].contains("8 h at most"), "the budget left: {al:?}");
    assert!(al[0].contains("2027-01-19 22:00:00 UTC"), "pausedUntil + D_SLOW = G0 + 110 h: {al:?}");
    assert!(pause_alerts(p2 - 12 * 3600, G0, p2, &Ok(D_SLOW), Some(R), R, &two).is_empty(), "the tip at R");
    assert!(pause_alerts(p2 - 12 * 3600 - 1, G0, p2, &Ok(D_SLOW), Some(R - 1), R, &two).is_empty(), "before pausedUntil − 12 h");
}

/// N-04, the lead's condition (19/12): gate A read for a co-signer's signature is RED without its guard even before
/// the planned G0: a G0 mistyped in the future in gates.toml does not turn the missing guard into a note on the
/// signing path (`g-gates` alone, not signing, keeps its note before G0).
#[test]
fn a_cosigners_gate_a_is_red_without_its_guard_even_before_the_planned_g0() {
    let at_final = OldTip { tip_id: [0x40; 32], pending: vec![], ..paused_with_p() };
    let unguarded = OldTip { l_new: None, suspect_minted_at_g0: None, now: G0 - 3600, ..at_final };
    let c = judge_tip(&OldTip { signing: true, ..unguarded.clone() }, L_OLD, &archive_with_45());
    assert!(c.red.iter().any(|r| r.contains("old_suspect_minted")) && c.red.iter().any(|r| r.contains("L_new")), "{c:?}");
    // g-gates (not signing): a note before G0, as before
    let c = judge_tip(&unguarded, L_OLD, &archive_with_45());
    assert!(c.red.is_empty() && c.notes.iter().any(|n| n.contains("from G0 on")), "{c:?}");
}

/// N-04: the gates a co-signer reads are the ones check_cosign_gates returns, marked for signing; gates.toml cannot
/// set that mark (an unknown key there is refused).
#[test]
fn the_gates_a_cosigner_reads_are_marked_for_signing_and_gates_toml_cannot_set_it() {
    let nb = format!("new_bridge = \"0x{}\"\n", "2b".repeat(20));
    let ok = cosign_gates_toml(&format!("{nb}old_suspect_minted = 0\n"));
    assert!(!ok.signing);
    assert!(check_cosign_gates(&ok, &[0x2b; 20], &[0x52; 20]).unwrap().signing);
    let set = toml::from_str::<GatesConfig>(&format!(
        "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"0x{}\"\nl1_rpcs = [\"http://127.0.0.1:1\", \"http://127.0.0.1:2\"]\nl1_from_block = 1\n\
         first_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\nsigning = true\nnodes = []\n",
        "52".repeat(20)
    ));
    assert!(set.is_err(), "{set:?}");
}

/// N-04, lock: the start of a co-signer refuses a gates_config without its guards whatever its planned G0 (far in the
/// future included): check_cosign_gates does not read g0.
#[test]
fn a_cosigner_refuses_a_gates_config_without_its_guards_whatever_its_g0() {
    let nb = format!("new_bridge = \"0x{}\"\n", "2b".repeat(20));
    for g0 in [0u64, 1, 4_102_444_800, u64::MAX] {
        let mut no_new_bridge = cosign_gates_toml("old_suspect_minted = 0\n");
        no_new_bridge.g0 = g0;
        assert!(check_cosign_gates(&no_new_bridge, &[0x2b; 20], &[0x52; 20]).is_err(), "g0 {g0}: no new_bridge taken");
        let mut no_suspect = cosign_gates_toml(&nb);
        no_suspect.g0 = g0;
        assert!(check_cosign_gates(&no_suspect, &[0x2b; 20], &[0x52; 20]).is_err(), "g0 {g0}: no old_suspect_minted taken");
    }
}

/// T-02 (third Fable review): gate A as [`read`] judges it, on Base endpoints given (no node: gate A is RED anyway,
/// these tests look at one message each), the archive of [`archive`] in a directory of its own.
fn read_on_endpoints(name: &str, cfg: &GatesConfig, eps: &[&GateBase]) -> Gate {
    let dir = std::env::temp_dir().join(format!("g-gates-read-on-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("index.json"), serde_json::to_string(&archive()).unwrap()).unwrap();
    let cfg = GatesConfig { archive: dir.clone(), network: format!("0x{}", "01".repeat(32)), ..cfg.clone() };
    let gates = read_on(&cfg, &named(eps), &crate::rpc::Egress::Clearnet, &mut BTreeMap::new(), &|_| {});
    std::fs::remove_dir_all(&dir).unwrap();
    gates.unwrap().a
}

/// T-02: two Base endpoints that disagree make the gate A that `read` returns RED (N-04's last link: the
/// disagreement carried into gate A, not only into the reading).
#[test]
fn the_gate_a_read_returns_is_red_when_its_base_endpoints_disagree() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_001));
    let a = read_on_endpoints("disagree", &gate_base_cfg(), &[&e0, &e1]);
    assert!(a.red.iter().any(|r| r.contains("disagree") && r.contains("totalSupply")), "{}", a.report());
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_000));
    let a = read_on_endpoints("agree", &gate_base_cfg(), &[&e0, &e1]);
    assert!(!a.red.iter().any(|r| r.contains("disagree")), "{}", a.report());
}

/// T-02: the `signing` mark of the gates a co-signer reads (56eb1ee) reaches the gate A that `read` judges: before
/// the planned G0, a missing guard (no old_suspect_minted) is RED for a co-signer, only said for a reading of the gates.
#[test]
fn the_gate_a_read_returns_for_a_cosigner_is_red_without_its_guard_before_g0() {
    let (e0, e1) = (gate_base(1_000, 10_000_000), gate_base(1_000, 10_000_000));
    let cfg = GatesConfig { old_suspect_minted: None, g0: crate::now_unix() + 30 * 86_400, ..gate_base_cfg() };
    let unguarded = |a: &Gate| a.red.iter().any(|r| r.contains("no suspectMinted noted at G0"));
    let a = read_on_endpoints("signing", &GatesConfig { signing: true, ..cfg.clone() }, &[&e0, &e1]);
    assert!(unguarded(&a), "a co-signer: RED whatever g0: {}", a.report());
    let a = read_on_endpoints("reading", &GatesConfig { signing: false, ..cfg }, &[&e0, &e1]);
    assert!(!unguarded(&a), "a reading of the gates before G0: said, not RED: {}", a.report());
}

/// T-04 (third Fable review): a co-signer whose gates.toml names gate A's Base endpoints so that gate A could never
/// be read (one endpoint, or two on one host) is refused at start, not found blind after R.
#[test]
fn a_cosigner_refuses_at_start_l1_rpcs_gate_a_could_never_read() {
    let old = crate::fill::parse20(OLD_BRIDGE).unwrap();
    let bridge = crate::fill::parse20(NEW_BRIDGE).unwrap();
    let with = |rpcs: &[&str]| {
        let g = GatesConfig { l1_rpcs: rpcs.iter().map(|u| u.to_string()).collect(), ..gate_base_cfg() };
        check_cosign_gates(&g, &bridge, &old).map(|_| ()).map_err(|e| format!("{e:#}"))
    };
    let e = with(&["https://a.example.com/k1"]).unwrap_err();
    assert!(e.contains("l1_rpcs") && e.contains("2 Base RPCs"), "{e}");
    let e = with(&["https://a.example.com/k1", "https://a.example.com/k2"]).unwrap_err();
    assert!(e.contains("l1_rpcs") && e.contains("one host"), "{e}");
    with(&["https://a.example.com/k1", "https://b.example.org/k2"]).unwrap();
}

/// T-02 + T-04: the co-signer's gate A as jg-relay starts it (`cosign_gate_a`): its gates.toml text checked at start
/// (a gates.toml without its guards: refused), then every read is of the CHECKED gates (marked `signing`) and each
/// verdict is said in one line (GREEN, RED with its reasons, NOT_READY with why).
#[test]
fn the_cosigners_gate_a_reads_the_checked_gates_and_says_each_verdict() {
    use std::sync::{Arc, Mutex};
    let old = crate::fill::parse20(OLD_BRIDGE).unwrap();
    let bridge = crate::fill::parse20(NEW_BRIDGE).unwrap();
    let text = |extra: &str| {
        format!(
            "network = \"0x01\"\nl1_chain_id = 8453\nold_bridge = \"{OLD_BRIDGE}\"\nl1_rpcs = [\"http://127.0.0.1:1\", \"http://127.0.0.1:2\"]\n\
             l1_from_block = 1\nfirst_burn_index = 1\narchive = \"/tmp/a\"\ng0 = 1\nr = 2\n{extra}nodes = []\n"
        )
    };
    let ms = std::time::Duration::from_millis(20);
    let never = |_: &GatesConfig, _: &mut BTreeMap<String, OldBridgeLogs>| -> anyhow::Result<Gate> { panic!("not read") };
    let e = cosign_gate_a(&text(""), &bridge, &old, never, |_: &str| {}, ms, ms).map(|_| ()).unwrap_err();
    assert!(format!("{e:#}").contains("new_bridge is absent"), "{e:#}");

    let signing = Arc::new(Mutex::new(Vec::new()));
    let said = Arc::new(Mutex::new(Vec::<String>::new()));
    let (seen, lines) = (signing.clone(), said.clone());
    let mut n = 0;
    let read = move |g: &GatesConfig, _: &mut BTreeMap<String, OldBridgeLogs>| -> anyhow::Result<Gate> {
        seen.lock().unwrap().push(g.signing);
        n += 1;
        match n {
            1 => Ok(Gate { red: vec!["the Base endpoints disagree".into()], ..Gate::named("A") }),
            2 => anyhow::bail!("the L1 endpoint is down"),
            _ => Ok(Gate::named("A")),
        }
    };
    let ok = text(&format!("new_bridge = \"{NEW_BRIDGE}\"\nold_suspect_minted = 0\n"));
    let w = cosign_gate_a(&ok, &bridge, &old, read, move |m: &str| lines.lock().unwrap().push(m.to_string()), ms, ms).unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while said.lock().unwrap().len() < 3 && std::time::Instant::now() < until {
        std::thread::sleep(ms);
    }
    drop(w);
    let said = said.lock().unwrap().clone();
    assert!(signing.lock().unwrap().iter().all(|s| *s) && !signing.lock().unwrap().is_empty(), "the checked gates, marked signing");
    assert!(said[0].starts_with("COSIGN gate A read: RED") && said[0].contains("the Base endpoints disagree"), "{said:?}");
    assert!(said[1].starts_with("COSIGN gate A read: NOT_READY") && said[1].contains("the L1 endpoint is down"), "{said:?}");
    assert!(said[2].starts_with("COSIGN gate A read: GREEN"), "{said:?}");
}

/// 22/12 (the lead): a pass that halved its window and then failed on something else (a 429, Tor) before it read any
/// window keeps the window it took: the next pass (a new process, from the file) does not ask the refused ranges again.
#[test]
fn a_pass_that_failed_before_reading_keeps_the_window_it_halved_to() {
    let l1 = L1Logs { burns: vec![(1_500, 1, 10)], pauses: vec![], records: vec![], st: Default::default() };
    l1.st.lock().unwrap().max_range = Some(100);
    l1.st.lock().unwrap().fail_at = Some(1_000);
    let mut logs = OldBridgeLogs::default();
    assert!(logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 5_000, 1_999, &|_| {}).is_err());
    assert_eq!((logs.read_to(), logs.window), (None, Some(100)), "nothing read, the window kept");
    windows(&l1);
    l1.st.lock().unwrap().fail_at = None;
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, logs.window.unwrap(), 1_999, &|_| {}).unwrap();
    assert!(windows(&l1).iter().all(|(f, t)| t - f + 1 <= 100), "no range refused again");
    assert_eq!((logs.burns, logs.read_to()), (1, Some(1_999)));
}

/// 22/12: drpc's free plan answers "Public endpoint rate limit" to about one call in ten (2 of 20 through Tor that day):
/// a window that fails is asked again (at most GATE_A_TRIES times) before the pass fails, or no read of 50 windows
/// would ever reach its commit.
#[test]
fn a_window_that_fails_now_and_then_is_asked_again_before_the_pass_fails() {
    let l1 = L1Logs { burns: vec![(1_550, 1, 10)], pauses: vec![], records: vec![], st: Default::default() };
    l1.st.lock().unwrap().fail_at = Some(1_550);
    l1.st.lock().unwrap().fail_times = Some(GATE_A_TRIES as u32 - 1);
    let mut logs = OldBridgeLogs::default();
    logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 100, 1_999, &|_| {}).unwrap();
    let w = windows(&l1);
    assert_eq!(w.iter().filter(|x| **x == (1_500, 1_599)).count(), GATE_A_TRIES, "asked again until it answered: {w:?}");
    assert_eq!((logs.burns, logs.read_to()), (1, Some(1_999)));
    // a window that never answers: the pass fails after GATE_A_TRIES asks
    l1.st.lock().unwrap().fail_at = Some(2_050);
    l1.st.lock().unwrap().fail_times = None;
    assert!(logs.read_on(&l1, OLD_BRIDGE, None, 1_000, 100, 2_099, &|_| {}).is_err());
    assert_eq!(windows(&l1), vec![(2_000, 2_099); GATE_A_TRIES]);
}

/// 22/12 (the lead): gates.toml `logs_parallel = N`: N windows asked at once (each on its own Tor circuit), applied in
/// block order: the same reading as one window after the other, a refusal of the range halving as before, a failing
/// window asked again; 1 to 16, 1 by default.
#[test]
fn gate_a_in_parallel_reads_what_one_window_after_the_other_reads() {
    let burns = vec![(1_050, 1, 10), (1_950, 2, 20), (4_321, 3, 30), (9_999, 4, 40)];
    let serial = L1Logs { burns: burns.clone(), pauses: vec![], records: vec![], st: Default::default() };
    let mut one = OldBridgeLogs::default();
    one.read_on(&serial, OLD_BRIDGE, None, 1_000, 100, 12_000, &|_| {}).unwrap();
    let l1 = L1Logs { burns, pauses: vec![], records: vec![], st: Default::default() };
    l1.st.lock().unwrap().max_range = Some(100);
    l1.st.lock().unwrap().fail_at = Some(4_321);
    l1.st.lock().unwrap().fail_times = Some(2);
    let mut eight = OldBridgeLogs::default();
    eight.read_on_parallel(&l1, OLD_BRIDGE, None, 1_000, 5_000, 12_000, 8, &|_| {}, &|_| {}).unwrap();
    assert_eq!((eight.burns, eight.burned, eight.read_to(), eight.window), (one.burns, one.burned, one.read_to(), Some(100)));
    assert_eq!(eight.raw, one.raw, "the same logs, in block order");
    // a window that never answers: what was read before it is kept up to the last commit, none after it
    l1.st.lock().unwrap().fail_at = Some(20_050);
    l1.st.lock().unwrap().fail_times = None;
    windows(&l1);
    assert!(eight.read_on_parallel(&l1, OLD_BRIDGE, None, 1_000, 100, 30_000, 8, &|_| {}, &|_| {}).is_err());
    let committed = eight.read_to().unwrap();
    assert!((12_000..20_000).contains(&committed), "{committed}");
    eight.read_on_parallel(&l1, OLD_BRIDGE, None, 1_000, 100, 20_000, 8, &|_| {}, &|_| {}).unwrap();
    assert_eq!((eight.burns, eight.read_to()), (4, Some(20_000)), "nothing counted twice");
    // gates.toml
    assert_eq!(cosign_gates_toml("").logs_parallel, 1);
    assert_eq!(cosign_gates_toml("logs_parallel = 8\n").logs_parallel, 8);
}

/// [`GateBase`] under load (drpc, 22/12): its first `left` calls, whatever they ask, refused for its rate limit; or
/// every `eth_getLogs` from block `fail_from` on failing.
struct Busy {
    inner: GateBase,
    left: Mutex<u32>,
    fail_from: Option<u64>,
}

impl crate::base_capture::BaseRpc for Busy {
    fn rpc(&self, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        {
            let mut left = self.left.lock().unwrap();
            if *left > 0 {
                *left -= 1;
                return Err(anyhow::Error::new(crate::rpc::RpcErrorAnswer {
                    said: format!("{method}: You reached Public endpoint rate limit, please upgrade to paid plan"),
                    message: "You reached Public endpoint rate limit, please upgrade to paid plan".into(),
                }));
            }
        }
        if method == "eth_getLogs" {
            let from = u64::from_str_radix(params[0]["fromBlock"].as_str().unwrap_or_default().trim_start_matches("0x"), 16)?;
            anyhow::ensure!(self.fail_from.is_none_or(|f| from < f), "eth_getLogs from {from}: the endpoint failed");
        }
        self.inner.rpc(method, params)
    }
}

/// 22/12 (the lead): an endpoint that refuses its first calls for its rate limit (eth_chainId, the readable head) is
/// asked again, not set aside for the pass.
#[test]
fn gate_a_asks_again_an_endpoint_whose_first_calls_are_refused_for_its_rate_limit() {
    let e0 = gate_base(1_000, 10_000_000);
    let busy = Busy { inner: gate_base(1_000, 10_000_000), left: Mutex::new(3), fail_from: None };
    let named: Vec<(String, &dyn crate::base_capture::BaseRpc)> = vec![("l1_rpcs[0]".into(), &e0), ("l1_rpcs[1]".into(), &busy)];
    let (_, agreed) = read_base_on(&named, &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    assert!(agreed.red.is_empty() && agreed.aside.is_empty(), "{agreed:?}");
}

/// 22/12 (the lead): with logs_state_dir, what a pass read up to its last commit is in the endpoint's file AT that
/// commit, not only at the end of the pass (a pass of 11 M blocks stopped half-way lost everything).
#[test]
fn gate_a_writes_its_logs_file_at_each_commit() {
    let dir = logs_dir("commit");
    let mut cfg = gate_base_cfg();
    cfg.logs_state_dir = Some(dir.clone());
    cfg.logs_span = 100;
    let e0 = gate_base(20_000, 10_000_000);
    let busy = Busy { inner: gate_base(20_000, 10_000_000), left: Mutex::new(0), fail_from: Some(8_000) };
    let named: Vec<(String, &dyn crate::base_capture::BaseRpc)> = vec![("l1_rpcs[0]".into(), &e0), ("l1_rpcs[1]".into(), &busy)];
    let mut logs = BTreeMap::new();
    let _ = read_base_on(&named, &cfg, &mut logs, &archive(), &|_| {});
    let b = LogsBinding { chain_id: cfg.l1_chain_id, old_bridge: cfg.old_bridge.to_ascii_lowercase(), from: cfg.l1_from_block, endpoint: cfg.l1_rpcs[1].clone() };
    let kept = OldBridgeLogs::load(&dir, &b).unwrap().expect("written at its commit");
    let committed = 100 + GATE_A_COMMIT_WINDOWS as u64 * 100 - 1;
    assert_eq!(kept.read_to(), Some(committed), "up to its last commit before 8 000");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// [`GateBase`] whose plain circuit is refused for its rate limit every time (a Tor exit drpc throttles, 22/12), each
/// isolated circuit answering; the circuits asked kept.
struct ThrottledExit {
    inner: GateBase,
    circuits: Mutex<Vec<usize>>,
}

impl crate::base_capture::BaseRpc for ThrottledExit {
    fn rpc(&self, method: &str, _params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        Err(anyhow::Error::new(crate::rpc::RpcErrorAnswer {
            said: format!("{method}: You reached Public endpoint rate limit, please upgrade to paid plan"),
            message: "You reached Public endpoint rate limit, please upgrade to paid plan".into(),
        }))
    }

    fn rpc_on(&self, circuit: usize, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        self.circuits.lock().unwrap().push(circuit);
        self.inner.rpc(method, params)
    }
}

/// 22/12 (the lead): gate A asks each endpoint (its chain, its head, its eth_call, its blocks' hashes, its logs) on
/// isolated Tor circuits, another one at each call: an endpoint that throttles one Tor exit is still read.
#[test]
fn gate_a_asks_each_endpoint_on_isolated_circuits_another_at_each_call() {
    let e0 = gate_base(1_000, 10_000_000);
    let t = ThrottledExit { inner: gate_base(1_000, 10_000_000), circuits: Mutex::new(vec![]) };
    let named: Vec<(String, &dyn crate::base_capture::BaseRpc)> = vec![("l1_rpcs[0]".into(), &e0), ("l1_rpcs[1]".into(), &t)];
    let (_, agreed) = read_base_on(&named, &gate_base_cfg(), &mut BTreeMap::new(), &archive(), &|_| {}).unwrap();
    assert!(agreed.red.is_empty() && agreed.aside.is_empty(), "{agreed:?}");
    let used = t.circuits.lock().unwrap().clone();
    assert!(used.len() > 5 && used.iter().all(|c| *c >= GATE_A_CALL_CIRCUITS.start), "{used:?}");
    assert!(used.windows(2).all(|w| w[0] != w[1]), "another circuit at each call: {used:?}");
}
