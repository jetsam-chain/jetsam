// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! C1-a (`[prover] max_new_headers`), P2 of its audit (09/12/2026): catch-up sequences of bounded points against the
//! relayer of before (`old_plan`, the original `plan_submission` copied verbatim from the tree in production), on a
//! fixed chain and L1 time: every deposit block listed once, L strictly up, every point's tree the full one up to its L,
//! and every sequence ends where the original's ends (the same L, the same answer). Without the P2 fix, a bounded point
//! could leave a base just before a fall of the difficulty that the rest of the chain could not pass MN-5 from.
//! (From the audit's `audit_bounded.rs`, test C and the helpers it uses, unchanged.)

use std::collections::{BTreeMap, HashMap};

use jetsam_guardian::chain::{merkle_root, Chain};
use jetsam_guardian::checkpoint::{deposit_leaf, genesis_checkpoint, Deposit};
use jetsam_guardian::fill::FoundDeposit;
use jetsam_guardian::relayer::{
    fork_base, honest, mn5_ok, mn_values, on_new_branch, plan_submission_bounded, tree_of, Known, Mn5Rule, NoSubmission, Submission, MAX_TS_DRIFT,
};
use jetsam_guardian::{testkit, u256};

const GL: u64 = 10;

// ------------------------------------------------------------------ the original, verbatim (src/, production)

#[allow(clippy::too_many_arguments)]
fn old_plan(
    rule: Mn5Rule,
    chain: &Chain,
    known: &HashMap<[u8; 32], Known>,
    tip: &[u8; 32],
    tip_cum_work_be: &[u8; 32],
    bridge_tip_block: &[u8; 32],
    bridge_tip_locked_block: &[u8; 32],
    gl: u64,
    found: &BTreeMap<u64, Vec<FoundDeposit>>,
    missing: &[u64],
    l1_at: u64,
    max_deposit_blocks: usize,
) -> Result<Submission, NoSubmission> {
    let mut cursor = *tip;
    let (parent_id, parent, base, omitted) = loop {
        let Some(k) = known.get(&cursor) else { return Err(NoSubmission::NoParentOnThisChain) };
        let omitted = k.omitted.clone().unwrap_or_default();
        let ours_upto = tree_of(found, gl, k.cp.locked_height, &omitted).0;
        let leaves: Vec<[u8; 32]> = ours_upto.iter().map(deposit_leaf).collect();
        let roots_ok = merkle_root(&leaves) == k.cp.deposit_root
            && ours_upto.len() as u64 == k.cp.deposit_count
            && chain.anchor_root(gl, k.cp.locked_height) == Some(k.cp.anchor_root);
        if roots_ok {
            if let Some(b) = fork_base(k, chain) {
                break (cursor, k, b, omitted);
            }
        }
        if k.parent == [0u8; 32] {
            return Err(NoSubmission::NoParentOnThisChain);
        }
        cursor = k.parent;
    };
    let first_missing = missing.iter().copied().filter(|m| *m > parent.cp.locked_height).min();
    let first_over = found.range(parent.cp.locked_height + 1..).nth(max_deposit_blocks).map(|(h, _)| *h);
    let mut unbounded_t = None;
    let mut t = chain.tip_height();
    loop {
        let l = chain.locked_height(t).ok_or(NoSubmission::ChainTooShort)?;
        if let Some(m) = first_missing.filter(|m| l >= *m) {
            if t <= parent.cp.height {
                return Err(NoSubmission::MissingBody(m));
            }
            t -= 1;
        } else if first_over.is_some_and(|o| l >= o) {
            if t <= parent.cp.height {
                return Err(NoSubmission::TooManyDepositBlocks(max_deposit_blocks));
            }
            unbounded_t.get_or_insert(t);
            t -= 1;
        } else {
            break;
        }
    }
    let l = chain.locked_height(t).ok_or(NoSubmission::ChainTooShort)?;
    let fork_depth = parent.cp.height - base;
    if l < parent.cp.locked_height || t < parent.cp.height || (fork_depth == 0 && l == parent.cp.locked_height) {
        return Err(match first_missing {
            Some(m) if chain.locked_height(chain.tip_height()).is_some_and(|x| x >= m) => NoSubmission::MissingBody(m),
            _ if unbounded_t.is_some() => NoSubmission::TooManyDepositBlocks(max_deposit_blocks),
            _ => NoSubmission::NotAdvancing,
        });
    }
    let fork_depth = u8::try_from(fork_depth).map_err(|_| NoSubmission::NoParentOnThisChain)?;
    let deposits = tree_of(found, gl, l, &omitted).0;
    let deposit_blocks: Vec<u64> = if l > parent.cp.locked_height {
        found.range(parent.cp.locked_height + 1..=l).map(|(h, _)| *h).collect()
    } else {
        Vec::new()
    };
    let next = honest(chain, gl, t, &deposits).ok_or(NoSubmission::ChainTooShort)?;
    if u256::cmp(&u256::from_be(&next.cum_work), &u256::from_be(tip_cum_work_be)) != std::cmp::Ordering::Greater {
        return Err(NoSubmission::NotHeavier);
    }
    let mut mn = mn_values(chain, base, t).ok_or(NoSubmission::ChainTooShort)?;
    mn.tip_on_branch = on_new_branch(chain, &parent.cp, fork_depth, t, bridge_tip_block);
    mn.locked_on_branch = on_new_branch(chain, &parent.cp, fork_depth, t, bridge_tip_locked_block);
    if (parent_id != *tip || fork_depth != 0) && mn.tip_on_branch {
        return Err(NoSubmission::MustExtendTip);
    }
    if mn.max_timestamp > l1_at + MAX_TS_DRIFT {
        return Err(NoSubmission::TimestampAhead);
    }
    if !mn5_ok(rule, &mn, l1_at) {
        if let Some(m) = first_missing {
            let free = (t + 1..=chain.tip_height()).rev().find(|u| chain.locked_height(*u).is_some_and(|x| first_over.is_none_or(|o| x < o)));
            if free.and_then(|u| mn_values(chain, base, u)).is_some_and(|v| mn5_ok(rule, &v, l1_at)) {
                return Err(NoSubmission::MissingBody(m));
            }
        }
        let bound_is_why = unbounded_t.and_then(|u| mn_values(chain, base, u)).is_some_and(|m| mn5_ok(rule, &m, l1_at));
        return Err(if bound_is_why { NoSubmission::TooManyDepositBlocks(max_deposit_blocks) } else { NoSubmission::WorkRateTooLow });
    }
    Ok(Submission {
        parent: parent_id,
        fork_depth,
        base,
        next,
        mn,
        deposits,
        bridge_tip_block: *bridge_tip_block,
        bridge_tip_locked_block: *bridge_tip_locked_block,
        omitted,
        deposit_blocks,
    })
}

/// The parent's tip height the original picks (same walk), `None` when none.
fn parent_height(chain: &Chain, known: &HashMap<[u8; 32], Known>, tip: &[u8; 32], found: &BTreeMap<u64, Vec<FoundDeposit>>) -> Option<u64> {
    let mut cursor = *tip;
    loop {
        let k = known.get(&cursor)?;
        let omitted = k.omitted.clone().unwrap_or_default();
        let ours = tree_of(found, GL, k.cp.locked_height, &omitted).0;
        let leaves: Vec<[u8; 32]> = ours.iter().map(deposit_leaf).collect();
        let ok = merkle_root(&leaves) == k.cp.deposit_root && ours.len() as u64 == k.cp.deposit_count && chain.anchor_root(GL, k.cp.locked_height) == Some(k.cp.anchor_root);
        if ok && fork_base(k, chain).is_some() {
            return Some(k.cp.height);
        }
        if k.parent == [0u8; 32] {
            return None;
        }
        cursor = k.parent;
    }
}

// ------------------------------------------------------------------ scenarios

fn dep(h: u64, r: u8) -> FoundDeposit {
    let mut txid = [r; 32];
    txid[..8].copy_from_slice(&h.to_be_bytes());
    FoundDeposit { height: h, group: 0, block_id: [h as u8; 32], txid, recipient: [r; 20], amount: 1_000_000 + h, block_ts: 0 }
}

fn found_of(list: &[FoundDeposit]) -> BTreeMap<u64, Vec<FoundDeposit>> {
    let mut m: BTreeMap<u64, Vec<FoundDeposit>> = BTreeMap::new();
    for d in list {
        m.entry(d.height).or_default().push(*d);
    }
    m
}

fn genesis_known(c: &Chain) -> ([u8; 32], Known) {
    let cp = genesis_checkpoint(GL, c.id_at(GL).unwrap(), u256::to_be(&c.work_at(GL).unwrap()), c.headers_digest(GL).unwrap());
    (cp.id(), Known { cp, parent: [0u8; 32], accepted_at: 1, headers: Known::context_from(&cp, c), ours: false, omitted: Some(Vec::new()), deposit_blocks: Some(Vec::new()) })
}

/// A point of tip `t` on `on` (its context from `on`), its tree the deposits of `found` up to its L.
fn point(on: &Chain, t: u64, parent: [u8; 32], found: &BTreeMap<u64, Vec<FoundDeposit>>, ours: bool) -> ([u8; 32], Known) {
    let l = on.locked_height(t).unwrap();
    let deps: Vec<Deposit> = tree_of(found, GL, l, &[]).0;
    let cp = honest(on, GL, t, &deps).unwrap();
    (cp.id(), Known { cp, parent, accepted_at: 100, headers: Known::context_from(&cp, on), ours, omitted: Some(Vec::new()), deposit_blocks: None })
}

/// Chain shapes: blocks above GL with these (count, difficulty bits).
fn chain_of(shape: &[(u64, u32)], salt: u8) -> Chain {
    let mut c = testkit::chain(GL, 1);
    for (n, bits) in shape {
        testkit::extend(&mut c, *n, salt, *bits);
    }
    c
}

/// The contract states: (name, known, the contract's tip) on chain `c`.
fn states(c: &Chain, found: &BTreeMap<u64, Vec<FoundDeposit>>) -> Vec<(&'static str, HashMap<[u8; 32], Known>, [u8; 32])> {
    let (gid, g) = genesis_known(c);
    let mut out = vec![("genesis", HashMap::from([(gid, g.clone())]), gid)];
    // A at 30 on this chain, the tip
    let (aid, a) = point(c, 30, gid, found, true);
    out.push(("A30", HashMap::from([(gid, g.clone()), (aid, a.clone())]), aid));
    // B: the contract's tip at 45 on a branch that left this chain at 40 (its L, 37, on it): a fork of its unlocked
    // context (fork_depth 5)
    let mut b = c.clone();
    b.truncate_above(40);
    testkit::extend(&mut b, 5, 9, 20);
    let (bid, bk) = point(&b, 45, aid, found, false);
    out.push(("B45-fork-ctx", HashMap::from([(gid, g.clone()), (aid, a.clone()), (bid, bk)]), bid));
    // C: a heavier competitor on a branch that left this chain at 36 (60 blocks of 4x the work): its L is not on this
    // chain, the parent is A, and R3 asks this chain to outweigh C
    let mut h = c.clone();
    h.truncate_above(36);
    testkit::extend(&mut h, 60, 5, 22);
    let (cid, ck) = point(&h, 96, aid, found, false);
    out.push(("C96-heavier", HashMap::from([(gid, g.clone()), (aid, a.clone()), (cid, ck)]), cid));
    // X: another submitter's tip at 60 on this chain whose tree leaves the block 50 out (MN-1: MustExtendTip when
    // `found` holds 50, a plain extension otherwise)
    let lx = c.locked_height(60).unwrap();
    let deps: Vec<Deposit> = tree_of(found, GL, lx, &[50]).0;
    let xcp = honest(c, GL, 60, &deps).unwrap();
    let xk = Known { cp: xcp, parent: aid, accepted_at: 100, headers: Known::context_from(&xcp, c), ours: false, omitted: None, deposit_blocks: None };
    out.push(("X60-omits-50", HashMap::from([(gid, g), (aid, a), (xcp.id(), xk)]), xcp.id()));
    out
}

fn shapes() -> Vec<(&'static str, Vec<(u64, u32)>)> {
    vec![
        ("uniform", vec![(260, 20)]),
        ("drop-1/8", vec![(110, 20), (150, 17)]),
        ("mixed", vec![(60, 20), (60, 17), (60, 22), (80, 18)]),
    ]
}

fn founds(top: u64) -> Vec<(&'static str, BTreeMap<u64, Vec<FoundDeposit>>)> {
    vec![
        ("none", BTreeMap::new()),
        ("sparse", found_of(&[dep(20, 1), dep(50, 2), dep(100, 3), dep(101, 4), dep(122, 5), dep(200, 6), dep(201, 7), dep(250, 8)])),
        ("dense", found_of(&(GL + 1..=top).map(|h| dep(h, (h % 250) as u8)).collect::<Vec<_>>())),
    ]
}

// ------------------------------------------------------------------ C: catch-up sequences

fn accept(s: &Submission, c: &Chain) -> Known {
    Known { cp: s.next, parent: s.parent, accepted_at: 1, headers: Known::context_from(&s.next, c), ours: true, omitted: Some(s.omitted.clone()), deposit_blocks: Some(s.deposit_blocks.clone()) }
}

/// A catch-up from `tip0` with the planner `plan` (the L1 time fixed): (deposit blocks listed in order, the parent's L at
/// the start, the last L, the answer that ended it, the points).
fn run_seq(
    c: &Chain,
    known0: &HashMap<[u8; 32], Known>,
    tip0: [u8; 32],
    found: &BTreeMap<u64, Vec<FoundDeposit>>,
    plan: &dyn Fn(&HashMap<[u8; 32], Known>, &[u8; 32]) -> Result<Submission, NoSubmission>,
) -> Option<(Vec<u64>, u64, u64, NoSubmission, usize)> {
    let mut known = known0.clone();
    let mut tip = tip0;
    let p = parent_height(c, &known, &tip, found)?;
    let first_l = known.values().find(|k| k.cp.height == p).map(|k| k.cp.locked_height).unwrap();
    let (mut listed, mut last_l, mut steps) = (Vec::new(), first_l, 0usize);
    let end = loop {
        let s = match plan(&known, &tip) {
            Ok(s) => s,
            Err(e) => break e,
        };
        steps += 1;
        assert!(steps < 300, "no end");
        assert!(s.next.locked_height > last_l || s.fork_depth > 0, "L moves");
        assert!(s.next.locked_height >= last_l, "L never goes back");
        last_l = s.next.locked_height;
        listed.extend(&s.deposit_blocks);
        assert_eq!(s.deposits, tree_of(found, GL, s.next.locked_height, &s.omitted).0, "the tree of its L");
        let id = s.next.id();
        known.insert(id, accept(&s, c));
        tip = id;
    };
    Some((listed, first_l, last_l, end, steps))
}

#[test]
fn audit_c_catch_up_sequences_list_every_deposit_block_once() {
    let (mut runs, mut same_end, mut diff_end) = (0, 0, 0);
    for (shape_name, shape) in shapes() {
        let mut c = chain_of(&shape, 1);
        // a longer outage: 900 blocks
        testkit::extend(&mut c, 640, 1, 20);
        let top = c.tip_height();
        let at = c.header_at(top).unwrap().timestamp + 60;
        for (fname, found) in founds(top) {
            for (sname, known0, tip0) in states(&c, &found) {
                for rule in [Mn5Rule::V3Tn1, Mn5Rule::V3Mn5] {
                    for gas in [2_500usize, 40] {
                        let old = |known: &HashMap<[u8; 32], Known>, tip: &[u8; 32]| {
                            let k = &known[tip];
                            old_plan(rule, &c, known, tip, &k.cp.cum_work, &k.cp.tip_block_id, &k.cp.locked_block_id, GL, &found, &[], at, gas)
                        };
                        let Some((_, _, old_l, old_end, old_steps)) = run_seq(&c, &known0, tip0, &found, &old) else { continue };
                        for n in [37u64, 120] {
                            let bounded = |known: &HashMap<[u8; 32], Known>, tip: &[u8; 32]| {
                                let k = &known[tip];
                                plan_submission_bounded(rule, &c, known, tip, &k.cp.cum_work, &k.cp.tip_block_id, &k.cp.locked_block_id, GL, &found, &[], at, gas, Some(n))
                            };
                            let (listed, first_l, last_l, end, steps) = run_seq(&c, &known0, tip0, &found, &bounded).unwrap();
                            let what = format!("{shape_name} {fname} {sname} {rule:?} gas {gas} n {n}");
                            let mut sorted = listed.clone();
                            sorted.dedup();
                            assert_eq!(sorted, listed, "{what}: a block listed twice");
                            let expected: Vec<u64> = if last_l > first_l { found.range(first_l + 1..=last_l).map(|(h, _)| *h).collect() } else { Vec::new() };
                            assert_eq!(listed, expected, "{what}: a deposit block forgotten");
                            if (last_l, &end) == (old_l, &old_end) {
                                same_end += 1;
                            } else {
                                diff_end += 1;
                                eprintln!("C DIFFERENT END {what}: bounded L {last_l} ({end:?}, {steps} points) / original L {old_l} ({old_end:?}, {old_steps} points)");
                            }
                            runs += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("C: {runs} catch-up sequences, every deposit block listed once; {same_end} end where the original ends, {diff_end} elsewhere");
    assert_eq!(diff_end, 0);
}
