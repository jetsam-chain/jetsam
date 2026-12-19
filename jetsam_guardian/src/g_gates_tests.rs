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
fn sup(a: &BTreeMap<u64, Body>, l: u64) -> Option<Supply> {
    let total: u128 = a.range(..=l).filter_map(|(_, b)| read_deposits(b)).flatten().map(|d| u128::from(d.amount)).sum();
    Some(Supply { total_supply: total, burned: 0, burns: 0, first_burn_index: 1, next_burn_index: 1, recorded: None })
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
    let g = gate_a(&a, GL, L_OLD, true, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert!(g.orange.is_empty());
    assert!(g.notes[0].starts_with("4 deposits"), "{:?}", g.notes);
}

#[test]
fn gate_a_is_red_on_one_deposit_not_minted_or_unreadable() {
    let a = archive();
    let not_22 = |t: &[u8; 32]| -> anyhow::Result<bool> { Ok(*t != [3; 32]) };
    let g = gate_a(&a, GL, L_OLD, true, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &not_22);
    assert_eq!(g.red.len(), 2, "{}", g.report());
    assert!(g.red[0].contains("NOT minted") && g.red[0].contains(" at 22 "));
    assert!(g.red[1].contains("totalSupply"), "the supply holds wJTM no deposit minted counts: {}", g.report());
    let unreadable = |_: &[u8; 32]| -> anyhow::Result<bool> { anyhow::bail!("L1 down") };
    assert_eq!(gate_a(&a, GL, L_OLD, true, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &unreadable).red.len(), 5);
}

/// Deposits above L_old are not gate A's (they are the new bridge's, gate B keeps them out of ]L_old ; H]).
#[test]
fn gate_a_does_not_judge_deposits_above_l_old() {
    let a = archive();
    let none = |_: &[u8; 32]| -> anyhow::Result<bool> { Ok(false) };
    let g = gate_a(&a, GL, 14, true, &listed(), &[], &[], sup(&a, 14), None, &none);
    assert!(g.green(), "{}", g.report());
}

#[test]
fn gate_a_is_red_when_the_old_bridge_has_a_pending_point() {
    let a = archive();
    let g = gate_a(&a, GL, L_OLD, false, &listed(), &[], &nodes(&a), sup(&a, L_OLD), None, &all_minted);
    assert!(g.red[0].contains("pending"));
}

#[test]
fn gate_a_is_red_on_a_hole_or_an_unknown_body_in_the_archive() {
    let mut a = archive();
    a.remove(&27);
    let g = gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("block 27: not in the archive")), "{}", g.report());
    let mut a = archive();
    a.insert(27, Body::Missing { block_id: id(27), reason: "not served".into() });
    assert!(gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted).red.iter().any(|r| r.contains("block 27: its deposits are unknown")));
    a.insert(27, Body::Acknowledged { block_id: id(27), reason: "operator".into() });
    assert!(!gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], sup(&a, L_OLD), None, &all_minted).green(), "acknowledged = deposits unknown");
}

#[test]
fn gate_a_is_red_when_a_point_lists_a_deposit_block_the_archive_has_none_in() {
    let a = archive();
    let mut l = listed();
    l.insert(30);
    let g = gate_a(&a, GL, L_OLD, true, &l, &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.red.iter().any(|r| r.contains("block 30: a canonical point lists it")), "{}", g.report());
}

/// The lead's rule: the deposit blocks a proof left out (C1) are shown ORANGE, listed, and still judged.
#[test]
fn gate_a_shows_the_omitted_deposit_blocks_in_orange() {
    let a = archive();
    let l: BTreeSet<u64> = [15, 33].into();
    let g = gate_a(&a, GL, L_OLD, true, &l, &[], &[], sup(&a, L_OLD), None, &all_minted);
    assert!(g.green(), "{}", g.report());
    assert_eq!(g.orange.len(), 1);
    assert!(g.orange[0].contains("[22]"), "{:?}", g.orange);
    assert!(g.report().contains("  ORANGE: 1 deposit block(s)"));
    let not_22 = |t: &[u8; 32]| -> anyhow::Result<bool> { Ok(*t != [3; 32]) };
    assert!(!gate_a(&a, GL, L_OLD, true, &l, &[], &[], sup(&a, L_OLD), None, &not_22).green(), "judged by isMinted all the same");
}

#[test]
fn gate_a_is_red_on_the_archive_check_or_a_node_that_disagrees() {
    let a = archive();
    let g = gate_a(&a, GL, L_OLD, true, &listed(), &["archive: block 22: x".into()], &[], sup(&a, L_OLD), None, &all_minted);
    assert_eq!(g.red, vec!["archive: block 22: x".to_string()]);
    let mut ns = nodes(&a);
    ns[2].check.disagree.push("node mseed2: the deposits of block 33 differ".into());
    assert!(!gate_a(&a, GL, L_OLD, true, &listed(), &[], &ns, sup(&a, L_OLD), None, &all_minted).green(), "even an optional node");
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

/// v1.7.4, final order G0 <= R <= G <= G0 + 95 h 50: R (at the pace slowed by 30 %) comes before G0 + 95 h 50, so that
/// the snapshot (G, after R) is taken while the old bridge is still paused (its budget: 2 x 48 h from G0).
#[test]
fn gate_r_slows_the_measured_pace_by_30_percent() {
    assert_eq!(SNAPSHOT_DEADLINE_SECS, 95 * 3600 + 50 * 60);
    // 481 blocks 180 s apart: 480 blocks in 86 400 s
    let recent: Vec<(u64, u64)> = (0..=480).map(|i| (70_000 + i, 1_000_000 + 180 * i)).collect();
    let (tip, now) = (70_480, 1_086_400);
    // R 1 000 blocks ahead: 180 000 s at 180 s, 257 142 s at 30 % slower
    let r = tip + 1_000;
    let slowed = now + 1_000 * 180 * 10 / 7;
    let g0_ok = slowed - R_DEADLINE_SECS + 1; // limit = G0 + 90 h just above the slowed ETA
    assert!(gate_r(&recent, r, g0_ok).green(), "{}", gate_r(&recent, r, g0_ok).report());
    let g0_red = slowed - R_DEADLINE_SECS;
    let red = gate_r(&recent, r, g0_red);
    assert!(!red.green(), "the ETA at the limit is RED");
    assert!(red.red[0].contains("G0 + 90 h"), "{}", red.red[0]);
    // at the measured pace (not slowed) this G0 would pass: the 30 % matters
    assert!(now + 1_000 * 180 < g0_red + R_DEADLINE_SECS);
    // the old limit (G0 + 120 h) would have passed it: the deadline is the pause's
    assert!(slowed < g0_red + 120 * 3600);
    assert!(!gate_r(&recent, tip, g0_ok).green(), "R passed: G0 must come before R");
    assert!(!gate_r(&[], r, g0_ok).green());
}

/// F1 (security review, 17/12): R by G0 + 90 h (the lead's margin, V174_PLAN Q8.5 (e)): the snapshot after R needs
/// the co-signers (from R on) and the old bridge still paused (G0 + 96 h at most): 6 h left for G. An R expected one
/// block past G0 + 90 h is RED even though G0 + 95 h 50 would take it; just below is green.
#[test]
fn gate_r_wants_r_by_g0_plus_90_hours() {
    assert_eq!(R_DEADLINE_SECS, 90 * 3600);
    let recent: Vec<(u64, u64)> = (0..=480).map(|i| (70_000 + i, 1_000_000 + 180 * i)).collect();
    let (tip, now) = (70_480, 1_086_400);
    let r = tip + 1_000;
    let slowed = now + 1_000 * 180 * 10 / 7;
    let block = 180 * 10 / 7;
    let g0_red = slowed - block - R_DEADLINE_SECS; // R expected one (slowed) block past G0 + 90 h
    let red = gate_r(&recent, r, g0_red);
    assert!(!red.green(), "{}", red.report());
    assert!(red.red[0].contains("G0 + 90 h"), "{}", red.red[0]);
    assert!(slowed < g0_red + SNAPSHOT_DEADLINE_SECS, "the old limit (G0 + 95 h 50) would have taken it");
    let g0_ok = slowed - R_DEADLINE_SECS + 1; // just below G0 + 90 h
    assert!(gate_r(&recent, r, g0_ok).green(), "{}", gate_r(&recent, r, g0_ok).report());
}

/// The lead's rule (15/12): the old wJTM's supply is exactly the real deposits minted less the burns; one wJTM more
/// (a counterfeit point's mint) or a burn not read is RED.
#[test]
fn gate_a_checks_the_old_wjtm_supply_against_the_real_deposits_and_the_burns() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let with = |s: Supply| gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], Some(s), None, &all_minted);
    let ok = Supply { total_supply: total - 2_000_000, burned: 2_000_000, burns: 2, first_burn_index: 1, next_burn_index: 3, recorded: None };
    assert!(with(ok).green(), "{}", with(ok).report());
    assert!(with(ok).notes.iter().any(|n| n.contains("totalSupply") && n.contains("2 burns")));
    let forged = Supply { total_supply: total - 2_000_000 + 1, ..ok };
    assert!(with(forged).red.iter().any(|r| r.contains("≠ the real deposits minted")), "one µJTM too many");
    let short = Supply { total_supply: total - 2_000_000 - 1, ..ok };
    assert!(!with(short).green(), "one µJTM too few");
    let unread = Supply { next_burn_index: 4, ..ok };
    assert!(with(unread).red.iter().any(|r| r.contains("2 Burned events read, burn indices 1..4")));
    assert!(!with(Supply { first_burn_index: 4, ..ok }).green(), "an index below the first");
    let over = Supply { total_supply: 0, burned: total + 1, burns: 1, first_burn_index: 1, next_burn_index: 2, recorded: None };
    assert!(with(over).red.iter().any(|r| r.contains("negative")));
    assert!(gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], None, None, &all_minted).red.iter().any(|r| r.contains("supply was not read")));
}

/// jetsamDEV (15/12): the new bridge's minter records the old wJTM's supply, and depositRoot refuses a higher one; gate
/// A checks that record against the real deposits minted less the burns. P2 (F02-P2-DESIGN.md §15): the record is
/// decoupled from initGenesis, read once made; one made under a pause the old bridge has since rewritten (pause n° 2)
/// must be made again (depositRoot would revert PauseChanged): RED until it is.
#[test]
fn gate_a_checks_the_supply_the_new_bridges_minter_recorded_and_under_the_pause_in_force() {
    let a = archive();
    let total = sup(&a, L_OLD).unwrap().total_supply;
    let with = |s: Supply| gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], Some(s), None, &all_minted);
    let rec = |supply: u128, paused_until: u64, old_paused_until: u64| Some(Recorded { supply, paused_until, old_paused_until });
    const P1: u64 = 1_800_000_000;
    const P2: u64 = P1 + 46 * 3600;
    let ok = Supply { total_supply: total - 2_000_000, burned: 2_000_000, burns: 2, first_burn_index: 1, next_burn_index: 3, recorded: rec(total - 2_000_000, P1, P1) };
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
    let with = |c: Option<u64>| gate_a(&a, GL, L_OLD, true, &listed(), &[], &[], sup(&a, L_OLD), c, &all_minted);
    assert!(with(Some(known)).green(), "{}", with(Some(known)).report());
    assert!(with(Some(known)).notes.iter().any(|n| n.contains("hold none") && n.contains("[27]")));
    assert!(with(Some(known + 1)).red.iter().any(|r| r.contains("proven depositCount")), "one deposit more proven than known");
    assert!(with(Some(known - 1)).red.iter().any(|r| r.contains("proven depositCount")), "one deposit less");
    assert!(!with(None).green(), "no proven count: still unknown");
}
