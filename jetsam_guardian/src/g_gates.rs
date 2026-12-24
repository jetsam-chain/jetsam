// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4: the gates of G0, read only (`jg-relay g-gates --config gates.toml`). Order (F02-P2-DESIGN.md §15, the lead's
//! decision 18/12): G0 <= R <= B, the snapshot's root deposited during the old bridge's pause — G0 the new bridge
//! deployed with its genesis at L_new = L_old, then the old bridge's pause n° 1 (48 h) and the record of its supply;
//! pause n° 2 near G0 + 46 h (pausedUntil near G0 + 94 h), the record made again; R the switch height; B a finalized
//! Base block after R, its root co-signed and deposited (`depositRoot`, refused once the pause is over). G0 goes ahead
//! only when every gate is GREEN; a RED gate postpones G0. The co-signers sign a root only with gate A GREEN, read as
//! here ([`read`], [`GateAWatch`]).
//!
//! * A: every deposit up to L_old (the locked height of the old bridge's final point, which is also its tip) is
//!   minted on the old bridge (`isMinted`). The deposits come from a relayer's archive of bodies (the only source
//!   back to F: a node serves a deposit block for 14 days, `BRIDGE_DEPOSIT_BODY_RETENTION_DEPTH`), checked against
//!   the deposit blocks the old bridge's canonical points list (`CheckpointAccepted`) and, where they still serve
//!   them, against every node. A point the old bridge accepted above its final point is RED, unless the old bridge
//!   is paused and it cannot be final before the root's deadline: then an ALERT names it ([`judge_tip`], §17).
//! * B: no deposit in ]L_old ; H(G0 − 24 h)], read on at least two nodes (`getDepositBlock`) and in the archive; a
//!   node's "no deposit" is believed only if it served every deposit block of the archive it should still hold.
//! * R: the switch height R, at the chain's measured pace slowed by 30 %, comes after G0 (not reached yet) and before
//!   G0 + 85 h ([`R_DEADLINE_SECS`], §15): the root (after R) needs the old bridge paused, over near G0 + 94 h. An R
//!   expected later is RED on purpose: G0 waits, nothing breaks.
//! * ROOT: once its deadline is reached, min(the old bridge's `pausedUntil` read now − 1 h, G0 + 94 h)
//!   ([`gate_root`], §15), the snapshot's root is deposited; else the ALERT (no root can be deposited once the pause
//!   is over). From G0 + 1 h on, with no root, the old bridge is paused (pause n° 1 is posed at G0). From G0 on, ROOT
//!   RED is the ALERT on the last line ([`last_line`]). From pausedUntil − 12 h on, a Jetsam tip still below R is an
//!   ALERT ([`pause_alerts`], §17 point 3).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::checkpoint::Checkpoint;
use crate::cosign::Refusal;
use crate::fill::FoundDeposit;
use crate::relayer::Body;

/// One gate's verdict: GREEN when no reason is red (ORANGE lines are shown, they do not block).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gate {
    pub name: &'static str,
    /// Why it is RED (empty: GREEN).
    pub red: Vec<String>,
    /// What the operator must look at, without blocking G0.
    pub orange: Vec<String>,
    /// What the operator should know.
    pub notes: Vec<String>,
}

impl Gate {
    fn named(name: &'static str) -> Self {
        Gate { name, ..Default::default() }
    }

    pub fn green(&self) -> bool {
        self.red.is_empty()
    }

    /// The report: `GATE A: GREEN` / `GATE A: RED`, then one line per reason (at most 40 of each kind).
    pub fn report(&self) -> String {
        let mut out = format!("GATE {}: {}\n", self.name, if self.green() { "GREEN" } else { "RED" });
        for (tag, list) in [("RED", &self.red), ("ORANGE", &self.orange), ("note", &self.notes)] {
            for r in list.iter().take(40) {
                out.push_str(&format!("  {tag}: {r}\n"));
            }
            if list.len() > 40 {
                out.push_str(&format!("  {tag}: … and {} more\n", list.len() - 40));
            }
        }
        out
    }
}

/// One point the old bridge accepted (`CheckpointAccepted`): its parent, its checkpoint, the deposit blocks its proof
/// gave (C1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    pub parent: [u8; 32],
    pub cp: Checkpoint,
    pub deposit_blocks: Vec<u64>,
}

/// The old bridge's canonical chain of points, from its genesis to `final_id` (genesis first); an error if a link is
/// missing or the walk does not reach the genesis.
pub fn canonical(points: &HashMap<[u8; 32], Accepted>, genesis: [u8; 32], final_id: [u8; 32]) -> anyhow::Result<Vec<[u8; 32]>> {
    let mut chain = vec![final_id];
    let mut at = final_id;
    while at != genesis {
        let p = points.get(&at).ok_or_else(|| anyhow::anyhow!("point {} not among the CheckpointAccepted read", hex::encode(at)))?;
        anyhow::ensure!(chain.len() <= points.len(), "the parents of {} loop", hex::encode(final_id));
        at = p.parent;
        chain.push(at);
    }
    chain.reverse();
    Ok(chain)
}

/// The deposits of a body that is read (`None`: its deposits are unknown).
fn read_deposits(b: &Body) -> Option<&[FoundDeposit]> {
    match b {
        Body::Read { deposits, .. } => Some(deposits),
        Body::CoinbaseOnly { .. } => Some(&[]),
        _ => None,
    }
}

/// What makes two reads of one deposit the same deposit.
fn key(d: &FoundDeposit) -> (u64, [u8; 32], [u8; 32], [u8; 20], u64) {
    (d.height, d.block_id, d.txid, d.recipient, d.amount)
}

fn same(a: &[FoundDeposit], b: &[FoundDeposit]) -> bool {
    let set = |x: &[FoundDeposit]| x.iter().map(key).collect::<BTreeSet<_>>();
    a.len() == b.len() && set(a) == set(b)
}

/// The archive read again, never taken on trust: over ]gl ; l_old], each block id is the node's canonical header id
/// (`canonical_ids`, read from a node), and each body kept (one with deposits) is read again from disk (`body(h, id)`)
/// and its deposits recomputed (`deposits_of(raw, id)`: the id recomputed from the header, `tx_root`, the node's vault
/// rule) equal to the index's. Red reasons.
pub fn archive_reverified(
    archive: &BTreeMap<u64, Body>,
    gl: u64,
    l_old: u64,
    canonical_ids: &BTreeMap<u64, [u8; 32]>,
    body: &dyn Fn(u64, &[u8; 32]) -> anyhow::Result<Option<Vec<u8>>>,
    deposits_of: &dyn Fn(&[u8], &[u8; 32]) -> anyhow::Result<Vec<FoundDeposit>>,
) -> Vec<String> {
    let mut red = Vec::new();
    for h in gl + 1..=l_old {
        let Some(b) = archive.get(&h) else { continue }; // a hole is gate A's own reason
        let id = b.block_id();
        if canonical_ids.get(&h) != Some(&id) {
            red.push(format!("archive: block {h} {} is not the node's canonical block at {h}", hex::encode(id)));
            continue;
        }
        let Some(deps) = read_deposits(b) else { continue };
        if deps.is_empty() {
            continue;
        }
        match body(h, &id) {
            Ok(Some(raw)) => match deposits_of(&raw, &id) {
                Ok(again) if same(&again, deps) => {}
                Ok(_) => red.push(format!("archive: block {h}: its body read again gives other deposits than its index")),
                Err(e) => red.push(format!("archive: block {h}: its body read again is refused: {e:#}")),
            },
            Ok(None) => red.push(format!("archive: block {h}: its deposits are indexed but its body is not on disk")),
            Err(e) => red.push(format!("archive: block {h}: {e:#}")),
        }
    }
    red
}

/// A node's answers to `getDepositBlock(h)`, read: its deposits (none for a block it serves without deposit), or
/// `None` (it served no body), or an error (unreadable, or another block than the archive's).
pub type NodeAnswers = BTreeMap<u64, Result<Option<Vec<FoundDeposit>>, String>>;

/// A node against the archive: what it does not serve (`missing`: the node is incomplete, set aside) and where it
/// says otherwise (`disagree`: RED, whatever the node).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeCheck {
    pub missing: Vec<String>,
    pub disagree: Vec<String>,
}

/// The node `name` against the archive over `[from, to]` (heights it should still serve, < 14 days): every deposit
/// block of the archive served with the same deposits, no deposit the archive does not hold.
pub fn node_against_archive(archive: &BTreeMap<u64, Body>, name: &str, answers: &NodeAnswers, from: u64, to: u64) -> NodeCheck {
    let mut c = NodeCheck::default();
    for h in from..=to {
        let Some(ours) = archive.get(&h).and_then(read_deposits) else { continue };
        match answers.get(&h) {
            Some(Ok(Some(theirs))) if !same(ours, theirs) => c.disagree.push(format!("node {name}: the deposits of block {h} differ from the archive's")),
            Some(Ok(Some(_))) => {}
            Some(Ok(None)) if ours.is_empty() => {}
            Some(Ok(None)) => c.missing.push(format!("node {name}: does not serve deposit block {h}")),
            Some(Err(e)) => c.disagree.push(format!("node {name}: block {h}: {e}")),
            None if ours.is_empty() => {}
            None => c.missing.push(format!("node {name}: deposit block {h} not asked")),
        }
    }
    c
}

/// One node as the gates read it.
#[derive(Clone, Debug, Default)]
pub struct NodeRead {
    pub name: String,
    /// mseed1 and mseed4 (the operator's rule): unreachable or incomplete, RED.
    pub required: bool,
    /// Why it could not be read (None: it answered).
    pub unreachable: Option<String>,
    /// Over ]L_old ; H(G0 − 24 h)].
    pub answers: NodeAnswers,
    /// Its block id at H(G0 − 24 h).
    pub cut_id: Option<[u8; 32]>,
    /// Against the archive over the heights it should still serve.
    pub check: NodeCheck,
}

impl NodeRead {
    fn complete(&self) -> bool {
        self.unreachable.is_none() && self.check.missing.is_empty()
    }
}

/// The old wJTM's supply and the old bridge's burns, read at one L1 block (the lead's rule, 15/12: a wJTM minted by a
/// counterfeit point would otherwise enter the snapshot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supply<'a> {
    /// `token.totalSupply()` (µJTM).
    pub total_supply: u128,
    /// Σ `Burned.amount` (µJTM) and the number of `Burned` events.
    pub burned: u128,
    pub burns: u64,
    /// `Config.firstBurnIndex` of the old bridge (its deployment record; not readable on chain) and `nextBurnIndex()`.
    pub first_burn_index: u64,
    pub next_burn_index: u64,
    /// What the new bridge's snapshot minter recorded (`recordGenesisSupply`, decoupled from initGenesis: read after
    /// the record, F02-P2-DESIGN.md §15); None: no new bridge in the configuration, its genesis not installed yet, or
    /// no record yet.
    pub recorded: Option<Recorded>,
    /// Every `Burned` event read, in chain order (N-02: the burns after the record).
    pub burn_log: &'a [Burn],
}

/// The minter's last `recordGenesisSupply` (P2, §15), and the old bridge's pause now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recorded {
    /// `genesisSupply()` (µJTM).
    pub supply: u128,
    /// `recordedPausedUntil()`: the old bridge's `pausedUntil` at that record.
    pub paused_until: u64,
    /// The old bridge's `pausedUntil()` now.
    pub old_paused_until: u64,
    /// Whether the minter holds the snapshot's root (its `snapshotBurnIndex` is not 0).
    pub root: bool,
    /// N-02: where its `GenesisSupplyRecorded` is (L1 block, log index); None: not among the logs read.
    pub at: Option<(u64, u64)>,
}

/// One `Burned` event of the old bridge: its burn index, its amount (µJTM), where it is (L1 block, log index).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Burn {
    pub index: u64,
    pub amount: u64,
    pub block: u64,
    pub log_index: u64,
}

/// One `GenesisSupplyRecorded(supply, pausedUntil)` of the new bridge's minter, where it is (L1 block, log index).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordLog {
    pub block: u64,
    pub log_index: u64,
    pub supply: u128,
    pub paused_until: u64,
}

/// A point the old bridge accepted above its final point (F02-P2-DESIGN.md §17), from its `CheckpointAccepted`, with
/// `nodeOf(id).acceptedAt` read now (`Err`: why it was not read).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPoint {
    pub id: [u8; 32],
    pub height: u64,
    pub locked_height: u64,
    pub deposit_blocks: Vec<u64>,
    pub accepted_at: Result<u64, String>,
}

/// What gate A reads of the old bridge to judge its tip against its final point (F02-P2-DESIGN.md §17), read now
/// (`Err`: why a read failed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OldTip {
    pub tip_id: [u8; 32],
    pub final_id: [u8; 32],
    /// Every point above the final one, canonical or not ([`above_final`]).
    pub pending: Vec<PendingPoint>,
    /// `paused()`, `pausedUntil()`, `lastSwitchAt()` and `D_SLOW()` of the old bridge.
    pub paused: Result<bool, String>,
    pub paused_until: u64,
    pub last_switch_at: Result<u64, String>,
    pub d_slow: Result<u64, String>,
    /// `suspectMinted()` of the old bridge, and the value gates.toml noted at G0 (`old_suspect_minted`).
    pub suspect_minted: Result<u128, String>,
    pub suspect_minted_at_g0: Option<u128>,
    /// L_new, the new bridge's `anchorBase()` − 1 (None: no new bridge, or its genesis not installed).
    pub l_new: Option<Result<u64, String>>,
    /// The planned G0.
    pub g0: u64,
    /// N-04: when it is read (host time).
    pub now: u64,
    /// N-04 (the lead's decision 19/12): read for a co-signer's signature ([`check_cosign_gates`]): a missing guard is
    /// RED whatever the planned G0 (a G0 mistyped in the future does not soften it); `g-gates` alone notes it before G0.
    pub signing: bool,
}

/// Gate A's verdict on the old bridge's tip ([`judge_tip`]): RED reasons, ALERT lines (shown, not blocking), notes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TipCheck {
    pub red: Vec<String>,
    pub alerts: Vec<String>,
    pub notes: Vec<String>,
}

/// The points above `final_id` among `points`: its descendants, canonical or not (F02-P2-DESIGN.md §17, Q1), by height.
pub fn above_final(points: &HashMap<[u8; 32], Accepted>, final_id: [u8; 32]) -> Vec<[u8; 32]> {
    let mut children: HashMap<[u8; 32], Vec<[u8; 32]>> = HashMap::new();
    for (id, p) in points {
        children.entry(p.parent).or_default().push(*id);
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut todo = vec![final_id];
    while let Some(at) = todo.pop() {
        for c in children.get(&at).into_iter().flatten() {
            if *c != final_id && seen.insert(*c) {
                out.push(*c);
                todo.push(*c);
            }
        }
    }
    out.sort_by_key(|id| (points[id].cp.height, *id));
    out
}

/// Gate A's judgement of the old bridge's tip (F02-P2-DESIGN.md §17, the lead's decision 19/12), with `l_old` the
/// locked height of its final point and `archive` the deposits read. The tip is final: GREEN. Otherwise RED unless
/// every point above the final one is tolerated: the old bridge paused now, each point's earliest finalization
/// max(acceptedAt, lastSwitchAt, pausedUntil) + D_SLOW after the root's deadline ([`root_deadline`], gate ROOT's),
/// every read done, and the final point's guard checked; each tolerated point is an ALERT that names it and the
/// deposits it carries. The guard, whatever the tip: RED once `suspectMinted()` is not the value noted at G0, or L_old
/// is not the new bridge's L_new (the final point moved back, MN-3b). N-04 (fail closed): from the planned G0 on, a
/// guard missing (no suspectMinted noted at G0, or no L_new) is RED whatever the tip; before it (no new bridge yet,
/// nothing to note, and a RED gate would postpone G0 for ever) it is a note while the tip is final. A note says the
/// tip and the final point.
pub fn judge_tip(t: &OldTip, l_old: u64, archive: &BTreeMap<u64, Body>) -> TipCheck {
    let mut c = TipCheck::default();
    let above = t.tip_id != t.final_id;
    c.notes.push(format!(
        "old bridge tipId 0x{} / finalId 0x{}: {}",
        hex::encode(t.tip_id),
        hex::encode(t.final_id),
        if above { format!("{} point(s) above the final point", t.pending.len()) } else { "the tip is final".into() }
    ));
    let mut why = Vec::new();
    match (t.suspect_minted_at_g0, &t.suspect_minted) {
        (None, _) => {}
        (Some(at_g0), Ok(now)) if *now == at_g0 => {}
        (Some(at_g0), Ok(now)) => why.push(format!(
            "the old bridge's suspectMinted is {now}, not {at_g0} as noted at G0 (gates.toml old_suspect_minted): its final point moved back (MN-3b)"
        )),
        (Some(_), Err(e)) => why.push(format!("the old bridge's suspectMinted() unreadable: {e}")),
    }
    match &t.l_new {
        None => {}
        Some(Ok(l_new)) if *l_new == l_old => {}
        Some(Ok(l_new)) => why.push(format!(
            "L_old = {l_old} (the old bridge's final point) ≠ L_new = {l_new} (the new bridge's anchorBase() − 1): the old bridge's final point moved since the new bridge's genesis"
        )),
        Some(Err(e)) => why.push(format!("the new bridge's anchorBase() unreadable: {e}")),
    }
    let mut missing = Vec::new();
    if t.suspect_minted_at_g0.is_none() {
        missing.push("no suspectMinted noted at G0 (gates.toml old_suspect_minted): the final point's guard is not checked".to_string());
    }
    if t.l_new.is_none() {
        missing.push("L_new not read (no new_bridge, or its genesis not installed): the final point's guard is not checked".to_string());
    }
    if !above && !t.signing && t.now < t.g0 {
        c.notes.extend(missing.into_iter().map(|m| format!("{m}; RED from G0 on (the planned G0 {})", t.g0)));
    } else {
        why.extend(missing);
    }
    if !above {
        c.red = why;
        return c;
    }
    match &t.paused {
        Ok(true) => {}
        Ok(false) => why.push(format!("the old bridge is not paused now (pausedUntil {}): a point above its final point can be finalized", t.paused_until)),
        Err(e) => why.push(format!("the old bridge's paused() unreadable: {e}")),
    }
    if !t.pending.iter().any(|p| p.id == t.tip_id) {
        why.push(format!("the tip 0x{} is not among the points read above the final point (accepted after the logs read?)", hex::encode(t.tip_id)));
    }
    let last_switch_at = match &t.last_switch_at {
        Ok(at) => Some(*at),
        Err(e) => {
            why.push(format!("the old bridge's lastSwitchAt() unreadable: {e}"));
            None
        }
    };
    let d_slow = match &t.d_slow {
        Ok(d) => Some(*d),
        Err(e) => {
            why.push(format!("the old bridge's D_SLOW() unreadable: {e}"));
            None
        }
    };
    let deadline = root_deadline(t.g0, t.paused_until);
    let mut points = Vec::new();
    for p in &t.pending {
        let name = format!("old bridge point 0x{} above the final point (height {}, lockedHeight {}", hex::encode(p.id), p.height, p.locked_height);
        let deposits: Vec<String> = p
            .deposit_blocks
            .iter()
            .map(|h| match archive.get(h).map(read_deposits) {
                None => format!("{h}: not in the archive"),
                Some(None) => format!("{h}: deposits unknown in the archive"),
                Some(Some([])) => format!("{h}: no deposit in the archive"),
                Some(Some(d)) => format!("{h}: {}", d.iter().map(|d| format!("0x{} ({} µJTM)", hex::encode(d.txid), d.amount)).collect::<Vec<_>>().join(", ")),
            })
            .collect();
        let carries = format!("deposit blocks {:?}{}{}", p.deposit_blocks, if deposits.is_empty() { "" } else { ": " }, deposits.join("; "));
        match (&p.accepted_at, last_switch_at, d_slow) {
            (Err(e), ..) => {
                why.push(format!("{name}): nodeOf unreadable: {e}"));
                points.push(format!("{name}); {carries}"));
            }
            (Ok(0), ..) => {
                why.push(format!("{name}): nodeOf gives no acceptedAt (the old bridge does not know it now)"));
                points.push(format!("{name}); {carries}"));
            }
            (Ok(accepted_at), Some(switch), Some(d)) => {
                let earliest = (*accepted_at).max(switch).max(t.paused_until).saturating_add(d);
                if earliest <= deadline {
                    why.push(format!("{name}): its earliest finalization {earliest} is not after the root's deadline {deadline}"));
                }
                points.push(format!("{name}, acceptedAt {accepted_at}, earliest {earliest}, deadline {deadline}); {carries}"));
            }
            (Ok(accepted_at), ..) => points.push(format!("{name}, acceptedAt {accepted_at}); {carries}")),
        }
    }
    if why.is_empty() {
        c.alerts = points
            .into_iter()
            .map(|p| {
                format!(
                    "ALERT: {p}: tolerated, it cannot be final before the root's deadline while the old bridge is paused (F02-P2-DESIGN.md §17); \
                     its deposits are above L_old, the new bridge's: follow them by hand"
                )
            })
            .collect();
    } else {
        c.red.push("the old bridge's tip is not its final point: a point is still pending (L_old not final)".into());
        c.red.extend(why);
        c.red.extend(points);
    }
    c
}

/// Gate A (see the module). `archive_red`: [`archive_reverified`]; `minted(txid)`: `isMinted` on the old bridge.
#[allow(clippy::too_many_arguments)]
pub fn gate_a(
    archive: &BTreeMap<u64, Body>,
    gl: u64,
    l_old: u64,
    tip: &TipCheck,
    listed: &BTreeSet<u64>,
    archive_red: &[String],
    nodes: &[NodeRead],
    supply: Option<Supply<'_>>,
    proven_count: Option<u64>,
    minted: &dyn Fn(&[u8; 32]) -> anyhow::Result<bool>,
) -> Gate {
    let mut g = Gate::named("A (every deposit up to L_old is minted on the old bridge, and nothing else)");
    let mut minted_sum: u128 = 0;
    g.red.extend(tip.red.iter().cloned());
    g.orange.extend(tip.alerts.iter().cloned());
    g.red.extend(archive_red.iter().cloned());
    for n in nodes.iter().filter(|n| n.unreachable.is_none()) {
        g.red.extend(n.check.disagree.iter().cloned());
    }
    let mut count = 0usize;
    let mut omitted = Vec::new();
    let mut unknown = Vec::new();
    for h in gl + 1..=l_old {
        match archive.get(&h) {
            None => g.red.push(format!("block {h}: not in the archive")),
            Some(b) => match read_deposits(b) {
                None if listed.contains(&h) => g.red.push(format!("block {h}: listed as a deposit block, its deposits are unknown in the archive ({b:?})")),
                None => unknown.push(h),
                Some(deps) => {
                    if listed.contains(&h) && deps.is_empty() {
                        g.red.push(format!("block {h}: a canonical point lists it as a deposit block, the archive has no deposit there"));
                    }
                    if !deps.is_empty() && !listed.contains(&h) {
                        omitted.push(h);
                    }
                    for d in deps {
                        count += 1;
                        match minted(&d.txid) {
                            Ok(true) => minted_sum += u128::from(d.amount),
                            Ok(false) => g.red.push(format!("deposit {} at {h} ({} µJTM): NOT minted", hex::encode(d.txid), d.amount)),
                            Err(e) => g.red.push(format!("deposit {} at {h}: isMinted unreadable: {e:#}", hex::encode(d.txid))),
                        }
                    }
                }
            },
        }
    }
    // The final point's depositCount is proven (the checkpoint program counts every deposit from the genesis): equal
    // to the deposits known, the blocks whose deposits the archive does not know hold none.
    match proven_count {
        Some(c) if c == count as u64 => {
            if !unknown.is_empty() {
                g.notes.push(format!(
                    "{} block(s) whose deposits the archive does not know hold none: the final point's proven depositCount {c} is the {count} deposits known: {unknown:?}",
                    unknown.len()
                ));
            }
        }
        Some(c) => {
            g.red.push(format!("the final point's proven depositCount is {c}, the archive knows {count} deposits in ]{gl} ; {l_old}]"));
            g.red.extend(unknown.iter().map(|h| format!("block {h}: its deposits are unknown in the archive")));
        }
        None => g.red.extend(unknown.iter().map(|h| format!("block {h}: its deposits are unknown in the archive (no proven count to settle it)"))),
    }
    if !omitted.is_empty() {
        g.orange.push(format!(
            "{} deposit block(s) no canonical point lists (left out of a proof, C1), judged by isMinted like the others: {omitted:?}",
            omitted.len()
        ));
    }
    g.notes.push(format!("{count} deposits in ]{gl} ; {l_old}], {} deposit blocks listed by the canonical points", listed.range(gl + 1..=l_old).count()));
    match supply {
        None => g.red.push("the old wJTM's supply was not read".into()),
        Some(s) => {
            if Some(s.burns) != s.next_burn_index.checked_sub(s.first_burn_index) {
                g.red.push(format!("{} Burned events read, burn indices {}..{}: the burns are not all known", s.burns, s.first_burn_index, s.next_burn_index));
            }
            let expected = minted_sum.checked_sub(s.burned);
            if expected != Some(s.total_supply) {
                g.red.push(format!(
                    "old wJTM totalSupply {} µJTM ≠ the real deposits minted {} − burned {} = {}: some wJTM no real deposit covers (or a deposit not counted)",
                    s.total_supply,
                    minted_sum,
                    s.burned,
                    expected.map_or("negative".to_string(), |e| e.to_string())
                ));
            } else {
                g.notes.push(format!("old wJTM totalSupply {} µJTM = deposits minted {minted_sum} − burned {} ({} burns)", s.total_supply, s.burned, s.burns));
            }
            // jetsamDEV (15/12): the snapshot refuses a supply above the one recorded, which must be the real one; P2
            // (§15): recorded during the old bridge's pause, and again after a pause that rewrote pausedUntil; §17 point 2:
            // once the root is deposited depositRoot is not called again, a pause posed after it is expected
            if let Some(r) = s.recorded.filter(|r| r.root && r.paused_until != r.old_paused_until) {
                g.orange.push(format!(
                    "ALERT: pause after the root: expected (the minter recorded the supply under the old bridge's pause until {}, the old bridge is \
                     paused until {} now; the root is deposited, depositRoot is not called again)",
                    r.paused_until, r.old_paused_until
                ));
            }
            match (s.recorded, expected) {
                (None, _) => g.notes.push(
                    "the supply the new bridge's minter recorded: not read (no new_bridge, its genesis not installed yet, or recordGenesisSupply not called yet)".into(),
                ),
                (Some(r), _) if r.paused_until != r.old_paused_until && !r.root => g.red.push(format!(
                    "the minter recorded the supply under the old bridge's pause until {}, but the old bridge is paused until {} now: \
                     call recordGenesisSupply again (§15, after pause n° 2), else depositRoot reverts (PauseChanged)",
                    r.paused_until, r.old_paused_until
                )),
                (Some(r), Some(e)) if r.supply == e => g.notes.push(format!(
                    "the new bridge's minter recorded {} µJTM = deposits minted − burned, under the old bridge's pause until {}",
                    r.supply, r.paused_until
                )),
                // N-02 (the lead's decision): a holder's burn after the record lowers the supply, never the record; the
                // record above deposits minted − burned by exactly the burns after it is the real supply at the record
                (Some(r), Some(e)) if r.supply > e => {
                    let after: Vec<&Burn> = s.burn_log.iter().filter(|b| r.at.is_some_and(|at| (b.block, b.log_index) > at)).collect();
                    let sum: u128 = after.iter().map(|b| u128::from(b.amount)).sum();
                    let named = after.iter().map(|b| format!("index {}, amount {} µJTM, block {}", b.index, b.amount, b.block)).collect::<Vec<_>>().join("; ");
                    match r.at {
                        Some((block, _)) if r.supply - e == sum => g.notes.push(format!(
                            "the new bridge's minter recorded {} µJTM at L1 block {block} = deposits minted {minted_sum} − burned {} + the {} burn(s) after \
                             that record ({sum} µJTM), under the old bridge's pause until {}: {named}",
                            r.supply,
                            s.burned,
                            after.len(),
                            r.paused_until
                        )),
                        Some((block, _)) => g.red.push(format!(
                            "the new bridge's minter recorded {} µJTM at L1 block {block}, deposits minted {minted_sum} − burned {} = {e}: the gap of {} µJTM is \
                             not the {sum} µJTM of the {} burn(s) after that record{}{named}; to do: read gate A again (a log not read yet); if it \
                             stays RED, check that no old wJTM was minted since initGenesis, then call recordGenesisSupply in a new pause of the old \
                             bridge (one record per pause: a second one in this pause reverts RecordedThisPause; F02-P2-DESIGN.md §15) and \
                             take B after that record",
                            r.supply,
                            s.burned,
                            r.supply - e,
                            after.len(),
                            if after.is_empty() { "" } else { ": " }
                        )),
                        None => g.red.push(format!(
                            "the new bridge's minter recorded {} µJTM, deposits minted {minted_sum} − burned {} = {e}, and its GenesisSupplyRecorded is not \
                             among the logs read: the burns after it are not known; to do: read gate A again; if it stays RED, call \
                             recordGenesisSupply in a new pause of the old bridge (one record per pause: a second one in this pause reverts \
                             RecordedThisPause; F02-P2-DESIGN.md §15) and take B after that record",
                            r.supply, s.burned
                        )),
                    }
                }
                (Some(r), None) => g.red.push(format!(
                    "the new bridge's minter recorded {} µJTM ≠ deposits minted {minted_sum} − burned {}: the snapshot would take a supply no real deposit covers, or refuse",
                    r.supply, s.burned
                )),
                (Some(r), Some(_)) => g.red.push(format!(
                    "the new bridge's minter recorded {} µJTM, below deposits minted {minted_sum} − burned {}: the old wJTM's supply rose since that \
                     record (a mint), depositRoot would revert SupplyRose and recordGenesisSupply SupplyRoseSinceLastRecord; to do: stop, sign \
                     nothing, and warn the team lead (F02-P2-DESIGN.md §15, exit (b))",
                    r.supply, s.burned
                )),
            }
        }
    }
    g.notes.extend(tip.notes.iter().cloned());
    g
}

/// Gate B (see the module). The operator's rule: the required nodes complete, at least two complete nodes, any
/// disagreement RED; an optional node unreachable or incomplete is set aside (a note).
pub fn gate_b(archive: &BTreeMap<u64, Body>, nodes: &[NodeRead], l_old: u64, h_cut: u64) -> Gate {
    let mut g = Gate::named("B (no deposit in ]L_old ; H(G0 - 24 h)], on two complete nodes and the archive)");
    if h_cut <= l_old {
        g.notes.push(format!("H(G0 - 24 h) = {h_cut} is at or below L_old = {l_old}: the window is empty"));
    }
    let archive_cut = archive.get(&h_cut).map(|b| b.block_id());
    if h_cut > l_old && archive_cut.is_none() {
        g.red.push(format!("block {h_cut} (H(G0 - 24 h)) is not in the archive"));
    }
    for h in l_old + 1..=h_cut {
        match archive.get(&h).map(|b| (b, read_deposits(b))) {
            Some((_, Some(d))) if d.is_empty() => {}
            Some((_, Some(d))) => g.red.push(format!("archive: {} deposit(s) at {h}", d.len())),
            Some((b, None)) => g.red.push(format!("archive: block {h}: deposits unknown ({b:?})")),
            None => g.red.push(format!("archive: block {h} missing")),
        }
    }
    let mut complete = 0;
    for n in nodes {
        let name = &n.name;
        if let Some(e) = &n.unreachable {
            if n.required {
                g.red.push(format!("required node {name} unreachable: {e}"));
            } else {
                g.notes.push(format!("node {name} unreachable, set aside: {e}"));
            }
            continue;
        }
        // what a node that answered says against the others is never set aside
        g.red.extend(n.check.disagree.iter().cloned());
        for h in l_old + 1..=h_cut {
            match n.answers.get(&h) {
                Some(Ok(Some(d))) if !d.is_empty() => g.red.push(format!("node {name}: {} deposit(s) at {h}", d.len())),
                Some(Ok(_)) => {}
                Some(Err(e)) => g.red.push(format!("node {name}: block {h}: {e}")),
                None => g.red.push(format!("node {name}: block {h} not asked")),
            }
        }
        if h_cut > l_old && n.cut_id != archive_cut {
            g.red.push(format!("node {name}: its block at {h_cut} is not the archive's (another chain, or not read)"));
        }
        if n.complete() {
            complete += 1;
        } else if n.required {
            g.red.push(format!("required node {name} is incomplete ({} deposit block(s) not served, first: {})", n.check.missing.len(), n.check.missing[0]));
        } else {
            g.notes.push(format!("node {name} incomplete, set aside ({} deposit block(s) not served, first: {})", n.check.missing.len(), n.check.missing[0]));
        }
    }
    if complete < 2 {
        g.red.push(format!("{complete} complete node(s) answered: at least two are needed"));
    } else {
        g.notes.push(format!("{complete} complete nodes agree"));
    }
    g
}

/// H(t): the highest height whose header timestamp is at or below `t`, among `headers` ((height, timestamp)); None
/// if none is.
pub fn height_at_time(headers: &[(u64, u64)], t: u64) -> Option<u64> {
    headers.iter().filter(|(_, ts)| *ts <= t).map(|(h, _)| *h).max()
}

/// What `g-gates` reads of the headers of the first node that answers: the canonical ids of ]start ; L_old], the
/// (height, timestamp) of the blocks up to [`MAX_HEADERS_BACK`] below its tip, H(G0 − 24 h).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeadersRead {
    pub ids: BTreeMap<u64, [u8; 32]>,
    pub stamps: Vec<(u64, u64)>,
    pub h_cut: Option<u64>,
}

/// A node's `getHeaderByHeight`, by heights (`None`: no header there).
pub type HeadersOf<'a> = dyn Fn(&[u64]) -> anyhow::Result<Vec<Option<crate::chain::HeaderInfo>>> + 'a;

/// The headers of one node (`headers`: its `getHeaderByHeight`, by heights) into `kept` (F02-P2-DESIGN.md §17, "Même
/// lot"): the canonical ids of ]`start` ; `l_old`], the stamps of the blocks up to [`MAX_HEADERS_BACK`] below its
/// `tip`, H(`cut_time`). Read once: a node asked after the ids are read reads nothing. Kept only when the read is
/// complete: otherwise nothing of it is kept, the error makes the node unreachable, and the next one reads everything.
pub fn read_headers_once(
    headers: &HeadersOf<'_>,
    start: u64,
    l_old: u64,
    tip: u64,
    cut_time: u64,
    kept: &mut HeadersRead,
) -> anyhow::Result<()> {
    if !kept.ids.is_empty() {
        return Ok(());
    }
    // read into `read`, kept only once complete: a node that stops in the middle keeps nothing (it is unreachable)
    let mut read = HeadersRead::default();
    let ids: Vec<u64> = (start + 1..=l_old).collect();
    for (h, hd) in ids.iter().zip(headers(&ids)?) {
        let hd = hd.ok_or_else(|| anyhow::anyhow!("no header at {h}"))?;
        read.ids.insert(*h, hd.id);
    }
    anyhow::ensure!(read.ids.len() == ids.len(), "{} headers of the {} asked in ]{start} ; {l_old}]", read.ids.len(), ids.len());
    let back: Vec<u64> = (tip.saturating_sub(MAX_HEADERS_BACK)..=tip).collect();
    for (h, hd) in back.iter().zip(headers(&back)?) {
        if let Some(hd) = hd {
            read.stamps.push((*h, hd.timestamp));
        }
    }
    read.h_cut = height_at_time(&read.stamps, cut_time);
    *kept = read;
    Ok(())
}

/// R's deadline after G0 (F02-P2-DESIGN.md §15, the lead's decision 19/12): G0 + 85 h at the pace slowed by 30 %, so
/// that the root (after R: the co-signers sign it from R on) is deposited before the old bridge's pause n° 2 is over
/// (near G0 + 94 h).
pub const R_DEADLINE_SECS: u64 = 85 * 3600;

/// Gate R (see the module): `recent` = (height, timestamp) of the chain's last blocks (480 or so, increasing), `g0`
/// the planned G0 (unix seconds).
pub fn gate_r(recent: &[(u64, u64)], r: u64, g0: u64) -> Gate {
    let mut gate = Gate::named("R (the switch height comes after G0 and before G0 + 85 h at a pace 30 % slower)");
    let (Some(first), Some(last)) = (recent.first(), recent.last()) else {
        gate.red.push("no header read".into());
        return gate;
    };
    if last.0 <= first.0 || last.1 <= first.1 {
        gate.red.push("the headers read give no pace".into());
        return gate;
    }
    if last.0 >= r {
        gate.red.push(format!("the chain is at {} : R = {r} has passed (G0 must come before R)", last.0));
        return gate;
    }
    let span = (last.1 - first.1) as u128;
    let blocks = (last.0 - first.0) as u128;
    // (R − tip) blocks at the measured block time divided by 0.7 (a pace 30 % slower): × 10 / 7
    let eta = last.1 as u128 + (r - last.0) as u128 * span * 10 / (blocks * 7);
    let limit = g0 as u128 + R_DEADLINE_SECS as u128;
    gate.notes.push(format!(
        "measured {:.1} s a block over {} blocks; R = {r} expected at {} at that pace slowed by 30 %, limit G0 + 85 h = {}",
        span as f64 / blocks as f64,
        blocks,
        eta,
        limit
    ));
    if eta >= limit {
        gate.red.push(format!(
            "R is expected at {eta} at the pace slowed by 30 %, not before G0 + 85 h = {limit}: G0 waits, as intended (nothing breaks: \
             G0 goes ahead once R is expected before G0 + 85 h); the root (after R) must be deposited before the old bridge's pause \
             n° 2 is over (near G0 + 94 h, F02-P2-DESIGN.md §15)"
        ));
    }
    gate
}

/// §15: the root's fixed safety bound after G0 (the old bridge's pause n° 2 ends near G0 + 94 h).
pub const ROOT_SAFETY_BOUND_SECS: u64 = 94 * 3600;
/// §15: the root is deposited at least this long before the old bridge's pause is over.
pub const ROOT_BEFORE_PAUSE_END_SECS: u64 = 3600;

/// The runbook poses the old bridge's pause n° 1 at G0: from this long after G0 on, with no root deposited, an old
/// bridge not paused is RED (the lead's decision C, 19/12).
pub const PAUSE_AT_G0_GRACE_SECS: u64 = 3600;
/// How gate ROOT's reason for an old bridge not paused since G0 starts (the last line of `g-gates` reads it).
pub const NOT_PAUSED_SINCE_G0: &str = "old bridge not paused since G0";

/// The root's deadline (§15): min(the old bridge's `pausedUntil` − 1 h, G0 + 94 h); a pause that ends at or before G0
/// is not the snapshot's: G0 + 94 h.
pub fn root_deadline(g0: u64, old_paused_until: u64) -> u64 {
    let bound = g0.saturating_add(ROOT_SAFETY_BOUND_SECS);
    if old_paused_until > g0 {
        bound.min(old_paused_until.saturating_sub(ROOT_BEFORE_PAUSE_END_SECS))
    } else {
        bound
    }
}

/// §17 point 3: from this long before the old bridge's `pausedUntil` on, `g-gates` says a Jetsam tip still below R.
pub const R_LATE_BEFORE_PAUSE_END_SECS: u64 = 12 * 3600;
/// The old bridge's freeze budget (d56ca97:245-254): the declared durations of the pauses started in the last
/// `GEL_WINDOW` stay within `GEL_BUDGET`, at most `PAUSE_COUNT_MAX` of them.
pub const OLD_GEL_BUDGET_SECS: u64 = 96 * 3600;
pub const OLD_GEL_WINDOW_SECS: u64 = 30 * 86_400;
pub const OLD_PAUSE_COUNT_MAX: usize = 4;

/// Whether the old bridge refuses any further pause at `now` (`GelBudgetExhausted`, d56ca97:792-803), `pauses` being
/// (start, declared duration) of every pause read.
pub fn gel_budget_spent(pauses: &[(u64, u64)], now: u64) -> bool {
    let live: Vec<u64> = pauses.iter().filter(|(start, _)| start.saturating_add(OLD_GEL_WINDOW_SECS) > now).map(|(_, d)| *d).collect();
    live.iter().sum::<u64>() >= OLD_GEL_BUDGET_SECS || live.len() >= OLD_PAUSE_COUNT_MAX
}

/// A unix time as `YYYY-MM-DD HH:MM:SS UTC`.
fn utc(t: u64) -> String {
    format!("{} {:02}:{:02}:{:02} UTC", crate::feed::utc_day(t), t % 86_400 / 3600, t % 3600 / 60, t % 60)
}

/// §17 point 3: the ALERT lines of `g-gates` at `now` about the Jetsam `tip` (None: not read) still below R, from the
/// old bridge's `paused_until` − [`R_LATE_BEFORE_PAUSE_END_SECS`] on (a pause that ends at or before `g0` is not the
/// snapshot's: nothing said): "pause n° 2 before <its end>" while fewer than two pauses are in the freeze window and
/// the budget allows one; once the budget is spent ([`gel_budget_spent`] of `pauses`, (start, declared duration)), the
/// freeze cannot be extended and the old fast lane is cut at pausedUntil + `d_slow` (runbook, §17 point 5); N-10: two
/// pauses or more posed and the budget not spent, what the budget still allows, and the same cut.
pub fn pause_alerts(now: u64, g0: u64, paused_until: u64, d_slow: &Result<u64, String>, tip: Option<u64>, r: u64, pauses: &[(u64, u64)]) -> Vec<String> {
    if paused_until <= g0 || now < paused_until.saturating_sub(R_LATE_BEFORE_PAUSE_END_SECS) || tip.is_some_and(|t| t >= r) {
        return Vec::new();
    }
    let tip = tip.map_or("not read".to_string(), |t| t.to_string());
    let in_window = pauses.iter().filter(|(start, _)| start.saturating_add(OLD_GEL_WINDOW_SECS) > now).count();
    let cut = match d_slow {
        Ok(d) => utc(paused_until.saturating_add(*d)),
        Err(e) => format!("? (D_SLOW() unreadable: {e})"),
    };
    if gel_budget_spent(pauses, now) {
        vec![format!(
            "ALERT: tip < R at pausedUntil − 12 h: freeze cannot be extended (GEL_BUDGET), old fast lane cut at pausedUntil + D_SLOW = {cut} \
             (tip {tip}, R {r}, the old bridge paused until {}; F02-P2-DESIGN.md §17)",
            utc(paused_until)
        )]
    } else if in_window < 2 {
        vec![format!("ALERT: tip < R: pause n° 2 before {} (tip {tip}, R {r}; F02-P2-DESIGN.md §15, §17)", utc(paused_until))]
    } else {
        // N-10: pause n° 2 posed shorter than planned, the budget not spent: said too
        let used: u64 = pauses.iter().filter(|(start, _)| start.saturating_add(OLD_GEL_WINDOW_SECS) > now).map(|(_, d)| *d).sum();
        let left = OLD_GEL_BUDGET_SECS - used;
        vec![format!(
            "ALERT: tip < R at pausedUntil − 12 h: {in_window} pauses posed, {} h of the {} h freeze budget used ({used} s): the freeze can be \
             extended by {} h at most ({left} s, one more pause, posed before {}), else the old fast lane is cut at pausedUntil + D_SLOW = {cut} \
             (tip {tip}, R {r}; F02-P2-DESIGN.md §17)",
            used / 3600,
            OLD_GEL_BUDGET_SECS / 3600,
            left / 3600,
            utc(paused_until)
        )]
    }
}

/// Gate ROOT (see the module, F02-P2-DESIGN.md §15; the lead's decision 19/12): at `now`, for the planned `g0`, the old
/// bridge's `pausedUntil` read now (`old_paused_until`; a pause that ends at or before G0 is not the snapshot's: no
/// bound from it) and whether the minter holds a root (`root`: its `snapshotBurnIndex` is not 0; None: not read).
/// Decision C: from G0 + [`PAUSE_AT_G0_GRACE_SECS`] on, with no root deposited, the old bridge must be paused.
pub fn gate_root(now: u64, g0: u64, old_paused_until: u64, root: Option<bool>) -> Gate {
    let mut gate = Gate::named("ROOT (the snapshot's root is deposited before min(the old bridge's pausedUntil - 1 h, G0 + 94 h))");
    let bound = g0.saturating_add(ROOT_SAFETY_BOUND_SECS);
    let deadline = root_deadline(g0, old_paused_until);
    gate.notes.push(format!("the root's deadline: {deadline} (the old bridge paused until {old_paused_until}, G0 + 94 h = {bound}); now {now}"));
    if root != Some(true) && now >= g0.saturating_add(PAUSE_AT_G0_GRACE_SECS) && (old_paused_until <= now || old_paused_until <= g0) {
        gate.red.push(format!(
            "{NOT_PAUSED_SINCE_G0}: its pausedUntil {old_paused_until} is {} (now {now}, G0 {g0}); pause n° 1 is posed at G0 (runbook), \
             and no root can be deposited while the old bridge is not paused (depositRoot reverts OldBridgeNotPaused): stop everything and \
             warn the team lead",
            if old_paused_until <= g0 { "at or before G0" } else { "over" }
        ));
    }
    match root {
        Some(true) => gate.notes.push("the snapshot's root is deposited (the minter's snapshotBurnIndex is not 0)".into()),
        _ if now < deadline => gate.notes.push(format!(
            "no root deposited yet ({}): {} s left",
            if root.is_none() { "not read: no new_bridge, or its genesis not installed" } else { "the minter's snapshotBurnIndex is 0" },
            deadline - now
        )),
        _ => gate.red.push(format!(
            "ALERT: no snapshot root deposited{} and its deadline {deadline} has passed (now {now}): stop everything and warn the team lead; \
             no root can be deposited once the old bridge's pause is over (depositRoot reverts OldBridgeNotPaused) (F02-P2-DESIGN.md §15)",
            if root.is_none() { " (not read: no new_bridge, or its genesis not installed)" } else { "" }
        )),
    }
    gate
}

// ---------------------------------------------------------------- the command (reads only)

/// `gates.toml`.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatesConfig {
    /// The Jetsam network (genesis block id, hex), the L1 chain and the OLD bridge: the domain (its profile decides the
    /// egress: Tor only off the private rehearsal).
    pub network: String,
    pub l1_chain_id: u64,
    pub old_bridge: String,
    /// N-04 (F-04): the Base endpoints gate A reads, two at least, each of another provider (`l1_rpc`, one endpoint,
    /// is no longer read).
    pub l1_rpcs: Vec<String>,
    /// The old bridge's deployment block (its `CheckpointAccepted` are read from it).
    pub l1_from_block: u64,
    /// L1 blocks per `eth_getLogs` (the endpoint's bound; 5 000 by default, as the robots).
    #[serde(default = "default_logs_span")]
    pub logs_span: u64,
    /// 22/12 (the lead): `eth_getLogs` windows asked at once, each on its own Tor circuit, 1 to
    /// [`crate::snapshot_tool::PARALLEL_MAX`] (1 by default: one after the other).
    #[serde(default = "default_logs_parallel")]
    pub logs_parallel: usize,
    /// `Config.firstBurnIndex` of the old bridge, from its deployment record (1 for the first bridge).
    pub first_burn_index: u64,
    /// A relayer's archive directory (`<state_dir>/archive`: `index.json`, `blocks/`), read only.
    pub archive: std::path::PathBuf,
    /// 21/12 (the lead's decision A): where each `l1_rpcs` endpoint's old bridge logs are kept between reads (one file
    /// 0600 an endpoint in a 0700 directory, bound to its URL as given, [`OldBridgeLogs::save`]): a later read (g-gates
    /// run again, a co-signer restarted, another machine's copy) reads on from it. Without it, nothing is kept.
    #[serde(default)]
    pub logs_state_dir: Option<std::path::PathBuf>,
    /// 21/12 (the lead's decision A): the new bridge's minter's first block (the block of its deployment): its
    /// `GenesisSupplyRecorded` are read apart from there; absent: from `l1_from_block`.
    #[serde(default)]
    pub minter_from_block: Option<u64>,
    /// The new bridge (v1.7.4), once its genesis is installed (G0): the supply its snapshotter recorded is checked.
    #[serde(default)]
    pub new_bridge: Option<String>,
    /// The old bridge's `suspectMinted()` noted at G0 (F02-P2-DESIGN.md §17, the final point's guard; 0 on 19/12):
    /// gate A is RED when it changes, and tolerates no point above the final one without it.
    #[serde(default)]
    pub old_suspect_minted: Option<u64>,
    /// The planned G0, unix seconds.
    pub g0: u64,
    /// The switch height R.
    pub r: u64,
    #[serde(default)]
    pub egress: crate::config::EgressConfig,
    pub nodes: Vec<GateNodeConfig>,
    /// N-04: set by [`check_cosign_gates`] only (never read from gates.toml): gate A read for a co-signer's signature.
    #[serde(skip)]
    pub signing: bool,
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateNodeConfig {
    pub name: String,
    pub rpc: String,
    /// mseed1 and mseed4 (the operator's rule).
    #[serde(default)]
    pub required: bool,
}

fn default_logs_parallel() -> usize {
    1
}

fn default_logs_span() -> u64 {
    5_000
}

/// topic0 of the old bridge's `Burned(uint64,address,bytes32,uint64)` (`cast keccak`, 15/12).
pub const TOPIC_BURNED: &str = "0x2097fd5befd53bc27f6f6deb7fca7b5af11abe9c76273392b181d042cf70c0ef";
/// topic0 of the old bridge's `Paused(uint256,uint256)` (`cast keccak`, 19/12).
pub const TOPIC_PAUSED: &str = "0x71fadc84eac8319a0023578765c6569aaa883615cfab3992b163d5a986ab9dd5";

/// A node keeps a deposit block this long; the gates ask it only this far back, less a margin.
const RETENTION_MARGIN: u64 = 100;
/// How far back from a node's tip H(G0 − 24 h) and the pace are looked for.
const MAX_HEADERS_BACK: u64 = 3_000;
/// The blocks the pace of gate R is measured over.
const PACE_BLOCKS: u64 = 480;

fn word(data: &[u8], i: usize) -> [u8; 32] {
    data.get(32 * i..32 * i + 32).and_then(|w| w.try_into().ok()).unwrap_or([0u8; 32])
}

fn word_u64(data: &[u8], i: usize) -> u64 {
    let w = word(data, i);
    u64::from_be_bytes(w[24..].try_into().expect("8 bytes"))
}

/// Gate A's reading of the old bridge's logs (`CheckpointAccepted`, `Burned`): the points, the burns, and the last L1
/// block read with its hash.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OldBridgeLogs {
    /// The last L1 block read and its hash (None: nothing read yet).
    last: Option<(u64, String)>,
    pub points: HashMap<[u8; 32], Accepted>,
    /// Σ `Burned.amount` (µJTM), the number of `Burned` events, their indices.
    pub burned: u128,
    pub burns: u64,
    pub burn_indices: BTreeSet<u64>,
    /// N-02: every `Burned` event, in chain order.
    pub burn_log: Vec<Burn>,
    /// The `Paused` events: (L1 block, declared duration).
    pub pauses: Vec<(u64, u64)>,
    /// N-02: the new bridge's minter whose `GenesisSupplyRecorded` are read with them (None: none), and those records.
    pub minter: Option<String>,
    pub records: Vec<RecordLog>,
    /// 21/12 (the lead's decision A): the minter read apart: its first block, the last block read with its hash.
    minter_from: u64,
    minter_last: Option<(u64, String)>,
    /// The blocks an `eth_getLogs` asks now (halved on a range refusal, kept from one read to the next).
    window: Option<u64>,
    /// The logs read, as the endpoint gave them (the old bridge's, the minter's): what [`OldBridgeLogs::save`] keeps.
    raw: Vec<serde_json::Value>,
    minter_raw: Vec<serde_json::Value>,
}

/// 21/12 (the lead's decision A): every this many windows a long read of gate A keeps what it read (its last block
/// and that block's hash): a read that fails after asks again from there.
pub const GATE_A_COMMIT_WINDOWS: usize = 50;
/// The smallest window gate A asks (drpc's free plan: 100 blocks).
pub const GATE_A_LOGS_FLOOR: u64 = crate::snapshot::LOGS_WINDOW_FLOOR;
/// The version of gate A's logs file.
/// 22/12: the asks of one `eth_getLogs` window (or one block's hash) before a pass of gate A fails: drpc's free plan
/// says "Public endpoint rate limit" to about one call in ten (2 of 20 through Tor that day), and a pass keeps its logs
/// only every [`GATE_A_COMMIT_WINDOWS`] windows. A refusal of the range is never asked again as it is (the window halves).
pub const GATE_A_TRIES: usize = 6;

/// The wait after the n-th failure of a window ([`crate::snapshot::retry_wait`]: n times this, a new Tor circuit likely).
#[cfg(not(test))]
const GATE_A_RETRY_PAUSE: std::time::Duration = std::time::Duration::from_secs(3);
#[cfg(test)]
const GATE_A_RETRY_PAUSE: std::time::Duration = std::time::Duration::ZERO;

/// 22/12 (the lead): the isolated Tor circuits gate A asks each endpoint's own calls on (its chain, its head, its
/// eth_call, its blocks' hashes, its logs one window after the other), another one at each call: an endpoint that
/// throttles one Tor exit (drpc's 429) is asked through the next. Its parallel windows use circuits 1 to 16.
pub const GATE_A_CALL_CIRCUITS: std::ops::Range<usize> = 100..116;

/// An endpoint asked on [`GATE_A_CALL_CIRCUITS`] in turn ([`crate::base_capture::BaseRpc::rpc_on`]).
struct InTurn<'a> {
    rpc: &'a dyn crate::base_capture::BaseRpc,
    next: std::sync::atomic::AtomicUsize,
}

impl crate::base_capture::BaseRpc for InTurn<'_> {
    fn rpc(&self, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        let n = self.next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.rpc.rpc_on(GATE_A_CALL_CIRCUITS.start + n % GATE_A_CALL_CIRCUITS.len(), method, params)
    }

    fn rpc_batch(&self, calls: &[(&str, serde_json::Value)]) -> anyhow::Result<Vec<serde_json::Value>> {
        self.rpc.rpc_batch(calls)
    }

    fn rpc_on(&self, circuit: usize, method: &str, params: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        self.rpc.rpc_on(circuit, method, params)
    }

    fn as_sync(&self) -> Option<&(dyn crate::base_capture::BaseRpc + Sync)> {
        self.rpc.as_sync()
    }
}

/// `ask` until it answers, at most [`GATE_A_TRIES`] times; a refusal of the range is returned at once.
fn asked_again<T>(what: &str, say: &dyn Fn(&str), mut ask: impl FnMut() -> anyhow::Result<T>) -> anyhow::Result<T> {
    let mut n = 0;
    loop {
        match ask() {
            // an answer (a revert, another JSON-RPC error) is not asked again, unless it says the endpoint's rate limit
            Err(e) if !crate::rpc::range_refused(&e) && (!crate::rpc::answered(&e) || crate::rpc::rate_limit_said(&e)) && n + 1 < GATE_A_TRIES => {
                n += 1;
                say(&format!("{what}: failure {n} of {GATE_A_TRIES}, asked again: {e:#}"));
                std::thread::sleep(crate::snapshot::retry_wait(GATE_A_RETRY_PAUSE, n));
            }
            r => return r,
        }
    }
}

pub const GATE_A_LOGS_VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stream {
    Bridge,
    Minter,
}

/// 21/12 (the lead's decision A): what gate A's logs file of one endpoint is bound to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogsBinding {
    pub chain_id: u64,
    pub old_bridge: String,
    pub from: u64,
    /// The endpoint's URL as given.
    pub endpoint: String,
}

/// Gate A's logs file of `endpoint` (its URL as given) in `dir`: `gate-a-<the first 16 hex digits of the SHA-256 of the
/// URL>.json` (the URL itself is in the file).
pub fn gate_a_logs_path(dir: &std::path::Path, endpoint: &str) -> std::path::PathBuf {
    use sha2::Digest as _;
    dir.join(format!("gate-a-{}.json", hex::encode(&sha2::Sha256::digest(endpoint.as_bytes())[..8])))
}

fn sha256_hex(v: &serde_json::Value) -> anyhow::Result<String> {
    use sha2::Digest as _;
    Ok(hex::encode(sha2::Sha256::digest(serde_json::to_vec(v)?)))
}

fn last_json(l: &Option<(u64, String)>) -> serde_json::Value {
    l.as_ref().map_or(serde_json::Value::Null, |(b, h)| serde_json::json!([b, h]))
}

fn last_of(v: &serde_json::Value) -> anyhow::Result<Option<(u64, String)>> {
    match v {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Array(a) if a.len() == 2 => Ok(Some((
            a[0].as_u64().ok_or_else(|| anyhow::anyhow!("a last block that is not a number"))?,
            a[1].as_str().ok_or_else(|| anyhow::anyhow!("a last hash that is not a string"))?.to_string(),
        ))),
        _ => anyhow::bail!("a last block that is neither null nor [block, hash]"),
    }
}

/// 21/12 (the lead's decision A): each `l1_rpcs` endpoint's logs (`l1_rpcs[i]`) not read yet, taken back from
/// `logs_state_dir` (a file refused: an error, nothing read on).
pub fn load_kept_logs(cfg: &GatesConfig, logs: &mut BTreeMap<String, OldBridgeLogs>) -> anyhow::Result<()> {
    let Some(dir) = &cfg.logs_state_dir else { return Ok(()) };
    for (i, url) in cfg.l1_rpcs.iter().enumerate() {
        let key = format!("l1_rpcs[{i}]");
        if logs.contains_key(&key) {
            continue;
        }
        let b = LogsBinding { chain_id: cfg.l1_chain_id, old_bridge: cfg.old_bridge.to_ascii_lowercase(), from: cfg.l1_from_block, endpoint: url.clone() };
        if let Some(l) = OldBridgeLogs::load(dir, &b).map_err(|e| anyhow::anyhow!("gate A's logs of {key}: {e:#}"))? {
            logs.insert(key, l);
        }
    }
    Ok(())
}

/// 21/12 (the lead's decision A): each `l1_rpcs` endpoint's logs kept in `logs_state_dir`.
pub fn save_kept_logs(cfg: &GatesConfig, logs: &BTreeMap<String, OldBridgeLogs>) -> anyhow::Result<()> {
    for (key, l) in logs {
        save_one_kept_logs(cfg, key, l)?;
    }
    Ok(())
}

/// The logs of endpoint `key` (`l1_rpcs[i]`) kept in `logs_state_dir` (none configured, or another key: nothing).
fn save_one_kept_logs(cfg: &GatesConfig, key: &str, l: &OldBridgeLogs) -> anyhow::Result<()> {
    let Some(dir) = &cfg.logs_state_dir else { return Ok(()) };
    let Some(url) = cfg.l1_rpcs.iter().enumerate().find(|(i, _)| format!("l1_rpcs[{i}]") == key).map(|(_, u)| u) else { return Ok(()) };
    let b = LogsBinding { chain_id: cfg.l1_chain_id, old_bridge: cfg.old_bridge.to_ascii_lowercase(), from: cfg.l1_from_block, endpoint: url.clone() };
    l.save(dir, &b)
}

impl OldBridgeLogs {
    /// The last L1 block read (None: nothing read yet).
    pub fn read_to(&self) -> Option<u64> {
        self.last.as_ref().map(|(b, _)| *b)
    }

    /// G0 (24/12, the lead): two endpoints' readings compared on what was read only: the last block read and its hash,
    /// the points, the burns, the pauses, the minter and its records. Never on the window each one asks (publicnode
    /// 10 000, drpc 100), nor on the logs as each one gave them (`raw`, `minter_raw`: fields in another order, or more).
    pub fn same_reading(&self, o: &Self) -> bool {
        self.last == o.last
            && self.points == o.points
            && self.burned == o.burned
            && self.burns == o.burns
            && self.burn_indices == o.burn_indices
            && self.burn_log == o.burn_log
            && self.pauses == o.pauses
            && self.minter == o.minter
            && self.records == o.records
            && self.minter_from == o.minter_from
            && self.minter_last == o.minter_last
    }

    /// N-02: where the minter's last `GenesisSupplyRecorded` read is (L1 block, log index), if it recorded `supply`
    /// under `paused_until` (the values its `genesisSupply()` and `recordedPausedUntil()` give); None otherwise.
    pub fn last_record(&self, supply: u128, paused_until: u64) -> Option<(u64, u64)> {
        self.records.iter().max_by_key(|r| (r.block, r.log_index)).filter(|r| r.supply == supply && r.paused_until == paused_until).map(|r| (r.block, r.log_index))
    }

    /// The old bridge `bridge`'s logs read on up to `head`, `span` blocks an `eth_getLogs` (the lead's decision B,
    /// 19/12): only the blocks after the last one read; from its deployment block `from_block` the first time, or when
    /// the last block read has another hash now (a reorganisation: everything read again). `head`'s hash is taken
    /// before its logs are read: a reorganisation during the read is seen by the next one. N-02: the
    /// `GenesisSupplyRecorded` of the new bridge's `minter` (with its first block) are read too.
    /// 21/12 (the lead's decision A): the minter APART (another minter, or its last block's hash changed: only its
    /// records read again, from its first block); an `eth_getLogs` refused for its range asked again over half the
    /// window, down to [`GATE_A_LOGS_FLOOR`], never a failure (the window taken kept); every [`GATE_A_COMMIT_WINDOWS`]
    /// windows what was read is kept: a read that fails keeps the blocks up to its last commit, nothing counted twice.
    #[allow(clippy::too_many_arguments)]
    pub fn read_on(
        &mut self,
        l1: &dyn crate::base_capture::BaseRpc,
        bridge: &str,
        minter: Option<(&str, u64)>,
        from_block: u64,
        span: u64,
        head: u64,
        say: &dyn Fn(&str),
    ) -> anyhow::Result<()> {
        self.read_on_parallel(l1, bridge, minter, from_block, span, head, 1, &|_| {}, say)
    }

    /// [`OldBridgeLogs::read_on`] with `parallel` windows asked at once, each on its own Tor circuit (22/12, the lead:
    /// gates.toml `logs_parallel`), applied in block order up to the first window that failed.
    #[allow(clippy::too_many_arguments)]
    pub fn read_on_parallel(
        &mut self,
        l1: &dyn crate::base_capture::BaseRpc,
        bridge: &str,
        minter: Option<(&str, u64)>,
        from_block: u64,
        span: u64,
        head: u64,
        parallel: usize,
        keep: &dyn Fn(&OldBridgeLogs),
        say: &dyn Fn(&str),
    ) -> anyhow::Result<()> {
        let mut span = self.window.unwrap_or(span).max(1);
        // the old bridge
        let next = match &self.last {
            None => self.cleared(Stream::Bridge),
            Some((b, hash)) if block_hash(l1, *b)? == *hash => self.clone(),
            Some((b, _)) => {
                say(&format!("L1 block {b}, the last one read, has another hash now: the old bridge's logs are read again from block {from_block}"));
                self.cleared(Stream::Bridge)
            }
        };
        let from = next.last.as_ref().map_or(from_block, |(b, _)| b + 1);
        self.read_stream(next, Stream::Bridge, l1, bridge, from, head, &mut span, parallel, keep, say)?;
        // the minter, apart
        let Some((m, m_from)) = minter else {
            if self.minter.is_some() {
                *self = self.cleared(Stream::Minter);
            }
            return Ok(());
        };
        let m = m.to_ascii_lowercase();
        let fresh = |l: &OldBridgeLogs| OldBridgeLogs { minter: Some(m.clone()), minter_from: m_from, ..l.cleared(Stream::Minter) };
        let next = if self.minter.as_deref() != Some(m.as_str()) || self.minter_from != m_from {
            say(&format!("the new bridge's minter is {m} now: its records are read from block {m_from}"));
            fresh(self)
        } else {
            match &self.minter_last {
                None => self.clone(),
                Some((b, hash)) if block_hash(l1, *b)? == *hash => self.clone(),
                Some((b, _)) => {
                    say(&format!("L1 block {b}, the minter's last one read, has another hash now: its records are read again from block {m_from}"));
                    fresh(self)
                }
            }
        };
        let from = next.minter_last.as_ref().map_or(m_from, |(b, _)| b + 1);
        self.read_stream(next, Stream::Minter, l1, &m, from, head, &mut span, parallel, keep, say)
    }

    /// This reading without one stream's logs (the other one's kept).
    fn cleared(&self, s: Stream) -> OldBridgeLogs {
        match s {
            Stream::Bridge => OldBridgeLogs {
                minter: self.minter.clone(),
                records: self.records.clone(),
                minter_from: self.minter_from,
                minter_last: self.minter_last.clone(),
                minter_raw: self.minter_raw.clone(),
                window: self.window,
                ..OldBridgeLogs::default()
            },
            Stream::Minter => OldBridgeLogs { minter: None, records: Vec::new(), minter_from: 0, minter_last: None, minter_raw: Vec::new(), ..self.clone() },
        }
    }

    /// One stream read on from `from` to `head` into `next`, kept in `self` at each commit and at the end.
    #[allow(clippy::too_many_arguments)]
    fn read_stream(
        &mut self,
        mut next: OldBridgeLogs,
        s: Stream,
        l1: &dyn crate::base_capture::BaseRpc,
        address: &str,
        mut from: u64,
        head: u64,
        span: &mut u64,
        parallel: usize,
        keep: &dyn Fn(&OldBridgeLogs),
        say: &dyn Fn(&str),
    ) -> anyhow::Result<()> {
        let what = match s {
            Stream::Bridge => "CheckpointAccepted",
            Stream::Minter => "GenesisSupplyRecorded",
        };
        if from <= head {
            let head_hash = asked_again(&format!("the hash of L1 block {head}"), say, || block_hash(l1, head))?;
            let mut since = 0usize;
            'read: while from <= head {
                // 22/12 (the lead): `parallel` windows asked at once (each on its own Tor circuit), applied in block order
                let mut windows = Vec::new();
                let mut f = from;
                while windows.len() < parallel.max(1) && f <= head {
                    let t = head.min(f.saturating_add(*span - 1));
                    windows.push((f, t));
                    f = t + 1;
                }
                let answers = if let Some(l1) = l1.as_sync().filter(|_| parallel > 1) {
                    // what the windows' readers say, said once they are all back (in their order)
                    let heard = std::sync::Mutex::new(Vec::new());
                    let answers = crate::snapshot::ask_in_parallel(&windows, GATE_A_RETRY_PAUSE, &|c, f, t| {
                        let tell = |l: &str| heard.lock().unwrap_or_else(|p| p.into_inner()).push(l.to_string());
                        asked_again(&format!("eth_getLogs {f}..={t} (Tor circuit {c})"), &tell, || fetch_logs_on(l1, Some(c), s, address, f, t))
                    });
                    for l in heard.into_inner().unwrap_or_else(|p| p.into_inner()) {
                        say(&l);
                    }
                    answers
                } else {
                    let (f, t) = windows[0];
                    vec![asked_again(&format!("eth_getLogs {f}..={t}"), say, || fetch_logs_on(l1, None, s, address, f, t))]
                };
                for ((f, to), answer) in windows.into_iter().zip(answers) {
                    let logs = match answer {
                        Ok(logs) => logs,
                        Err(e) if crate::rpc::range_refused(&e) && *span > GATE_A_LOGS_FLOOR => {
                            *span = (*span / 2).max(GATE_A_LOGS_FLOOR);
                            say(&format!("eth_getLogs {f}..={to} refused for its range: {} blocks a window now", *span));
                            continue 'read;
                        }
                        Err(e) => {
                            // 22/12 (the lead): the window taken is kept, even when nothing was read since the last commit
                            self.window = Some(*span);
                            return Err(e);
                        }
                    };
                    next.apply(&logs, s)?;
                    match s {
                        Stream::Bridge => next.raw.extend(logs),
                        Stream::Minter => next.minter_raw.extend(logs),
                    }
                    from = to + 1;
                    since += 1;
                    if since >= GATE_A_COMMIT_WINDOWS && from <= head {
                        let kept = Some((to, asked_again(&format!("the hash of L1 block {to}"), say, || block_hash(l1, to))?));
                        match s {
                            Stream::Bridge => next.last = kept,
                            Stream::Minter => next.minter_last = kept,
                        }
                        next.window = Some(*span);
                        *self = next.clone();
                        keep(self);
                        since = 0;
                        say(&format!("{what} read up to L1 block {to} of {head}: {} points, kept", next.points.len()));
                    }
                }
            }
            say(&format!("{what} read up to L1 block {head}: {} points", next.points.len()));
            match s {
                Stream::Bridge => next.last = Some((head, head_hash)),
                Stream::Minter => next.minter_last = Some((head, head_hash)),
            }
        }
        next.window = Some(*span);
        *self = next;
        Ok(())
    }

    /// One `eth_getLogs`' logs applied (E-1: each one checked; one of the other stream refused).
    fn apply(&mut self, logs: &[serde_json::Value], s: Stream) -> anyhow::Result<()> {
        for lg in logs {
            let topics: Vec<String> = lg["topics"].as_array().cloned().unwrap_or_default().iter().map(|t| t.as_str().unwrap_or_default().to_string()).collect();
            let genesis_log = topics.first().map(String::as_str) == Some(crate::snapshot::GENESIS_SUPPLY_RECORDED_TOPIC);
            anyhow::ensure!(genesis_log == (s == Stream::Minter), "a log of topic {:?} in the {s:?} read", topics.first());
            if topics.first().map(String::as_str) == Some(TOPIC_BURNED) {
                // Burned(uint64 indexed index, address indexed from, bytes32 jetsamRecipient, uint64 amount)
                let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
                anyhow::ensure!(data.len() == 64, "Burned data of {} bytes", data.len());
                let index = topics.get(1).and_then(|t| crate::parse32(t).ok()).map(|w| word_u64(&w, 0)).ok_or_else(|| anyhow::anyhow!("Burned without its index"))?;
                anyhow::ensure!(self.burn_indices.insert(index), "Burned index {index} read twice");
                let amount = word_u64(&data, 1);
                self.burned += u128::from(amount);
                self.burns += 1;
                self.burn_log.push(Burn { index, amount, block: crate::l1::hex_u64(&lg["blockNumber"])?, log_index: crate::l1::hex_u64(&lg["logIndex"])? });
                continue;
            }
            if topics.first().map(String::as_str) == Some(crate::snapshot::GENESIS_SUPPLY_RECORDED_TOPIC) {
                // GenesisSupplyRecorded(uint256 supply, uint48 pausedUntil), the minter's only
                let from_minter = lg["address"].as_str().map(str::to_ascii_lowercase);
                anyhow::ensure!(from_minter.is_some() && from_minter == self.minter, "a GenesisSupplyRecorded log of {from_minter:?}, not of the minter");
                let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
                anyhow::ensure!(data.len() == 64 && data[..16] == [0u8; 16], "GenesisSupplyRecorded data of {} bytes, or a supply above 2^128", data.len());
                self.records.push(RecordLog {
                    block: crate::l1::hex_u64(&lg["blockNumber"])?,
                    log_index: crate::l1::hex_u64(&lg["logIndex"])?,
                    supply: u128::from_be_bytes(data[16..32].try_into().expect("16 bytes")),
                    paused_until: word_u64(&data, 1),
                });
                continue;
            }
            if topics.first().map(String::as_str) == Some(TOPIC_PAUSED) {
                // Paused(uint256 until, uint256 duration)
                let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
                anyhow::ensure!(data.len() == 64, "Paused data of {} bytes", data.len());
                self.pauses.push((crate::l1::hex_u64(&lg["blockNumber"])?, word_u64(&data, 1)));
                continue;
            }
            let (Some(id), Some(parent)) = (topics.get(1).and_then(|t| crate::parse32(t).ok()), topics.get(2).and_then(|t| crate::parse32(t).ok())) else { continue };
            let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
            let (cp, _, deposit_blocks) = crate::l1::checkpoint_accepted(&data)?;
            anyhow::ensure!(cp.id() == id, "CheckpointAccepted {}: its checkpoint's id is {}", hex::encode(id), hex::encode(cp.id()));
            self.points.insert(id, Accepted { parent, cp, deposit_blocks });
        }
        Ok(())
    }
}

/// One `eth_getLogs` of one stream over `from..=to`: the old bridge's `CheckpointAccepted`, `Burned` and `Paused`, or the
/// minter's `GenesisSupplyRecorded` (E-1: an answer that is not a list is an error).
fn fetch_logs_on(l1: &dyn crate::base_capture::BaseRpc, circuit: Option<usize>, s: Stream, address: &str, from: u64, to: u64) -> anyhow::Result<Vec<serde_json::Value>> {
    let topics = match s {
        Stream::Bridge => serde_json::json!([[crate::l1::TOPIC_CHECKPOINT_ACCEPTED, TOPIC_BURNED, TOPIC_PAUSED]]),
        Stream::Minter => serde_json::json!([crate::snapshot::GENESIS_SUPPLY_RECORDED_TOPIC]),
    };
    let filter = serde_json::json!([{ "address": address, "fromBlock": format!("0x{from:x}"), "toBlock": format!("0x{to:x}"), "topics": topics }]);
    let answer = match circuit {
        Some(c) => l1.rpc_on(c, "eth_getLogs", filter)?,
        None => l1.rpc("eth_getLogs", filter)?,
    };
    match answer {
        serde_json::Value::Array(logs) => Ok(logs),
        other => anyhow::bail!("eth_getLogs {from}..={to} answered {} instead of a list of logs", other.to_string().chars().take(200).collect::<String>()),
    }
}

impl OldBridgeLogs {
    /// 21/12 (the lead's decision A): kept in `dir` (created 0700, private) as [`gate_a_logs_path`] (0600, written whole
    /// or not at all): the logs as the endpoint gave them, the last blocks read with their hashes, the window, bound
    /// to `b`, sealed by the sha256 of its content. Nothing in it is of this machine: a copy is read on elsewhere.
    pub fn save(&self, dir: &std::path::Path, b: &LogsBinding) -> anyhow::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        crate::private_state_dir(dir, true).map_err(|e| anyhow::anyhow!("logs_state_dir: {e:#}"))?;
        let state = serde_json::json!({
            "version": GATE_A_LOGS_VERSION,
            "chain_id": b.chain_id,
            "old_bridge": b.old_bridge.to_ascii_lowercase(),
            "from": b.from,
            "endpoint": b.endpoint,
            "last": last_json(&self.last),
            "window": self.window,
            "logs": self.raw,
            "minter": self.minter,
            "minter_from": self.minter_from,
            "minter_last": last_json(&self.minter_last),
            "minter_logs": self.minter_raw,
        });
        let sha = sha256_hex(&state)?;
        let path = gate_a_logs_path(dir, &b.endpoint);
        crate::write_atomic(&path, &serde_json::to_vec(&serde_json::json!({ "state": state, "sha256": sha }))?)?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        Ok(())
    }

    /// The reading kept in `dir` for `b`'s endpoint (None: no file): refused when its sha256 is not its content's, or
    /// when it is bound to another chain, old bridge, first block or endpoint. Its logs are applied again as read.
    pub fn load(dir: &std::path::Path, b: &LogsBinding) -> anyhow::Result<Option<OldBridgeLogs>> {
        let path = gate_a_logs_path(dir, &b.endpoint);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => anyhow::bail!("{}: {e}", path.display()),
        };
        let refused = |why: String| anyhow::anyhow!("{}: {why}: refused, nothing read on from it", path.display());
        let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| refused(format!("unreadable ({e})")))?;
        let st = &v["state"];
        if v["sha256"].as_str() != Some(sha256_hex(st)?.as_str()) {
            return Err(refused("its sha256 is not the sha256 of its content (changed after it was written)".into()));
        }
        if st["version"].as_u64() != Some(GATE_A_LOGS_VERSION) {
            return Err(refused(format!("version {}: unknown", st["version"])));
        }
        let field = |k: &str| st[k].clone();
        if field("chain_id").as_u64() != Some(b.chain_id) {
            return Err(refused(format!("bound to chain {}, not {}", st["chain_id"], b.chain_id)));
        }
        if field("old_bridge").as_str() != Some(b.old_bridge.to_ascii_lowercase().as_str()) {
            return Err(refused(format!("bound to the old bridge {}, not {}", st["old_bridge"], b.old_bridge)));
        }
        if field("from").as_u64() != Some(b.from) {
            return Err(refused(format!("bound to the first block {}, not {}", st["from"], b.from)));
        }
        if field("endpoint").as_str() != Some(b.endpoint.as_str()) {
            return Err(refused("bound to another endpoint (not this one's URL as given)".into()));
        }
        let list = |k: &str| -> anyhow::Result<Vec<serde_json::Value>> { st[k].as_array().cloned().ok_or_else(|| refused(format!("{k} is not a list"))) };
        let mut l = OldBridgeLogs {
            last: last_of(&st["last"]).map_err(|e| refused(format!("{e:#}")))?,
            window: st["window"].as_u64(),
            minter: st["minter"].as_str().map(str::to_string),
            minter_from: st["minter_from"].as_u64().unwrap_or(0),
            minter_last: last_of(&st["minter_last"]).map_err(|e| refused(format!("{e:#}")))?,
            ..OldBridgeLogs::default()
        };
        let (raw, minter_raw) = (list("logs")?, list("minter_logs")?);
        l.apply(&raw, Stream::Bridge).map_err(|e| refused(format!("{e:#}")))?;
        l.apply(&minter_raw, Stream::Minter).map_err(|e| refused(format!("{e:#}")))?;
        (l.raw, l.minter_raw) = (raw, minter_raw);
        Ok(Some(l))
    }
}

/// N-04: what gate A reads of Base on one endpoint at one L1 block, compared between endpoints (F-04). The reads
/// that were RED when they failed (not a missing reading) keep their error (`Err`); any other read that fails sets the
/// endpoint aside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseRead {
    /// The old bridge's logs read up to that block (and the minter's records).
    pub logs: OldBridgeLogs,
    pub genesis: [u8; 32],
    pub final_id: [u8; 32],
    pub tip_id: [u8; 32],
    /// The old bridge's genesis L (`anchorBase()` − 1) and `depositsFromHeight()`.
    pub gl: u64,
    pub f_old: u64,
    /// The old wJTM (`token()`) and its `totalSupply()`.
    pub token: [u8; 20],
    pub total_supply: u128,
    pub next_burn_index: u64,
    pub old_paused_until: u64,
    /// The new bridge's minter's record, whether it holds the root, L_new (see [`Supply`], [`OldTip`]).
    pub recorded: Option<Recorded>,
    pub root: Option<bool>,
    pub l_new: Option<Result<u64, String>>,
    /// `paused()`, `lastSwitchAt()`, `D_SLOW()`, `suspectMinted()` of the old bridge (see [`OldTip`]).
    pub paused: Result<bool, String>,
    pub last_switch_at: Result<u64, String>,
    pub d_slow: Result<u64, String>,
    pub suspect_minted: Result<u128, String>,
    /// `nodeOf(id).acceptedAt` of each point above the final one.
    pub accepted_at: BTreeMap<[u8; 32], Result<u64, String>>,
    /// `isMinted(txid)` of each deposit of the archive in ]max(GL, depositsFromHeight) ; L_old].
    pub minted: BTreeMap<[u8; 32], bool>,
    /// Each `Paused` event's L1 block time and declared duration.
    pub pause_times: Result<Vec<(u64, u64)>, String>,
}

/// N-04: gate A's Base, agreed: the endpoint whose reading is judged, its reading, the RED reasons (endpoints that
/// disagree) and the endpoints set aside.
#[derive(Clone, Debug)]
pub struct AgreedBase {
    pub name: String,
    pub base: BaseRead,
    pub red: Vec<String>,
    pub aside: Vec<String>,
}

/// What two readings of Base disagree on (an error on both is no disagreement: it is judged as before, RED where a
/// failed read was RED).
fn base_disagreement(a: &BaseRead, b: &BaseRead) -> Vec<&'static str> {
    let ok_map = |m: &BTreeMap<[u8; 32], Result<u64, String>>| m.iter().map(|(k, v)| (*k, v.as_ref().ok().copied())).collect::<BTreeMap<_, _>>();
    [
        (!a.logs.same_reading(&b.logs), "the old bridge's logs (CheckpointAccepted, Burned, Paused, GenesisSupplyRecorded)"),
        (a.genesis != b.genesis, "genesisId()"),
        (a.final_id != b.final_id, "finalId()"),
        (a.tip_id != b.tip_id, "tip()"),
        (a.gl != b.gl, "anchorBase()"),
        (a.f_old != b.f_old, "depositsFromHeight()"),
        (a.token != b.token, "token()"),
        (a.total_supply != b.total_supply, "the old wJTM's totalSupply()"),
        (a.next_burn_index != b.next_burn_index, "nextBurnIndex()"),
        (a.old_paused_until != b.old_paused_until, "pausedUntil()"),
        (a.recorded != b.recorded, "the minter's genesisSupply() or recordedPausedUntil()"),
        (a.root != b.root, "the minter's snapshotBurnIndex()"),
        (a.l_new.as_ref().map(|l| l.as_ref().ok().copied()) != b.l_new.as_ref().map(|l| l.as_ref().ok().copied()), "the new bridge's anchorBase()"),
        (a.paused.as_ref().ok() != b.paused.as_ref().ok(), "paused()"),
        (a.last_switch_at.as_ref().ok() != b.last_switch_at.as_ref().ok(), "lastSwitchAt()"),
        (a.d_slow.as_ref().ok() != b.d_slow.as_ref().ok(), "D_SLOW()"),
        (a.suspect_minted.as_ref().ok() != b.suspect_minted.as_ref().ok(), "suspectMinted()"),
        (ok_map(&a.accepted_at) != ok_map(&b.accepted_at), "nodeOf().acceptedAt"),
        (a.minted != b.minted, "isMinted()"),
        (a.pause_times.as_ref().ok() != b.pause_times.as_ref().ok(), "the Paused events' block times"),
    ]
    .into_iter()
    .filter_map(|(differ, what)| differ.then_some(what))
    .collect()
}

/// N-04 (F-04 for gate A, the lead's decision): the readings of Base at block `at` (each endpoint's name and its
/// reading, or why it has none): one that has none is set aside; two at least must read
/// ([`crate::snapshot::read_through`]), else an error (gate A not read: NOT_READY); each one that disagrees with the
/// first is a RED reason naming both and what differs. The first one's reading is judged.
pub fn agreed_base(readings: Vec<(String, Result<BaseRead, String>)>, at: u64) -> anyhow::Result<AgreedBase> {
    let (read, aside) = crate::snapshot::read_through(readings, at).map_err(|r| anyhow::anyhow!("gate A's Base at L1 block {at}: {}", r.code()))?;
    let mut read = read.into_iter();
    let (name, base) = read.next().expect("two readings at least");
    let red = read
        .filter_map(|(other, b)| {
            let what = base_disagreement(&base, &b);
            (!what.is_empty()).then(|| format!("the Base endpoints {name} and {other} disagree at L1 block {at} on {} (F-04): gate A is not judged on one reading", what.join(", ")))
        })
        .collect();
    Ok(AgreedBase { name, base, red, aside })
}

/// `eth_call` of `data` at `to`, at the block `tag`.
fn call_at(rpc: &dyn crate::base_capture::BaseRpc, to: &str, data: &[u8], tag: &str) -> anyhow::Result<Vec<u8>> {
    let v = rpc.rpc("eth_call", serde_json::json!([{"to": to, "data": format!("0x{}", hex::encode(data))}, tag]))?;
    Ok(hex::decode(v.as_str().unwrap_or("0x").trim_start_matches("0x"))?)
}

/// The highest block `confirmations` below the endpoint's latest one, if it serves it (as [`crate::l1::L1::readable_head`]).
fn readable_head(rpc: &dyn crate::base_capture::BaseRpc, confirmations: u64) -> anyhow::Result<u64> {
    let latest = crate::l1::hex_u64(&rpc.rpc("eth_blockNumber", serde_json::json!([]))?)?;
    let head = latest.saturating_sub(confirmations);
    block_hash(rpc, head)?;
    Ok(head)
}

/// N-04: gate A's reading of Base on one endpoint, every call at block `at`, its old bridge's logs read on from `logs`.
#[allow(clippy::too_many_arguments)]
fn read_base(
    rpc: &dyn crate::base_capture::BaseRpc,
    cfg: &GatesConfig,
    at: u64,
    logs: &mut OldBridgeLogs,
    index: &BTreeMap<u64, Body>,
    keep: &dyn Fn(&OldBridgeLogs),
    say: &dyn Fn(&str),
) -> anyhow::Result<BaseRead> {
    let tag = format!("0x{at:x}");
    let bridge = format!("0x{}", hex::encode(crate::fill::parse20(&cfg.old_bridge)?));
    let call = |to: &str, sig: &str, arg: &[u8]| call_at(rpc, to, &[&crate::l1::selector(sig)[..], arg].concat(), &tag);
    let w = |to: &str, sig: &str| -> anyhow::Result<[u8; 32]> { Ok(word(&call(to, sig, &[])?, 0)) };
    let u64_of = |w: [u8; 32]| u64::from_be_bytes(w[24..].try_into().expect("8 bytes"));
    let u128_of = |w: [u8; 32]| u128::from_be_bytes(w[16..].try_into().expect("16 bytes"));
    let genesis = w(&bridge, "genesisId()")?;
    let final_id = w(&bridge, "finalId()")?;
    let tip_id = w(&bridge, "tip()")?;
    let gl = u64_of(w(&bridge, "anchorBase()")?).checked_sub(1).ok_or_else(|| anyhow::anyhow!("the old bridge has no genesis"))?;
    // N-02: the new bridge's minter (none before the new bridge is deployed): its GenesisSupplyRecorded are read with
    // the old bridge's logs
    let minter = match &cfg.new_bridge {
        None => None,
        Some(nb) => Some(w(nb, "snapshotter()")?).filter(|w| *w != [0u8; 32]).map(|w| format!("0x{}", hex::encode(&w[12..]))),
    };
    let minter_from = cfg.minter_from_block.unwrap_or(cfg.l1_from_block);
    anyhow::ensure!(
        (1..=crate::snapshot_tool::PARALLEL_MAX).contains(&cfg.logs_parallel),
        "gates.toml logs_parallel = {}: 1 to {}",
        cfg.logs_parallel,
        crate::snapshot_tool::PARALLEL_MAX
    );
    logs.read_on_parallel(rpc, &bridge, minter.as_deref().map(|m| (m, minter_from)), cfg.l1_from_block, cfg.logs_span, at, cfg.logs_parallel, keep, say)?;
    let token: [u8; 20] = w(&bridge, "token()")?[12..].try_into().expect("20 bytes");
    let total_supply = u128_of(w(&format!("0x{}", hex::encode(token)), "totalSupply()")?);
    let next_burn_index = u64_of(w(&bridge, "nextBurnIndex()")?);
    anyhow::ensure!(
        logs.burn_indices.iter().all(|i| (cfg.first_burn_index..next_burn_index).contains(i)),
        "a Burned index outside {}..{next_burn_index}: {:?}",
        cfg.first_burn_index,
        logs.burn_indices
    );
    // the supply the new bridge's minter recorded (its genesis installed; P2: recordGenesisSupply is decoupled from
    // initGenesis, read once called: recordedPausedUntil not 0), and the old bridge's pause now; gate ROOT (§15): the
    // same pause, and whether the minter holds the root (its snapshotBurnIndex not 0)
    let old_paused_until = u64_of(w(&bridge, "pausedUntil()")?);
    // §17: L_new, the new bridge's anchorBase() − 1 (its genesis installed), for the old final point's guard
    let (recorded, root, l_new) = match &cfg.new_bridge {
        None => (None, None, None),
        Some(_) if w(cfg.new_bridge.as_deref().expect("some"), "genesisId()")? == [0u8; 32] => (None, None, None),
        Some(nb) => {
            let l_new = w(nb, "anchorBase()").map_err(|e| format!("{e:#}")).and_then(|w| u64_of(w).checked_sub(1).ok_or_else(|| "anchorBase() is 0".to_string()));
            let minter = minter.as_deref().ok_or_else(|| anyhow::anyhow!("the new bridge {nb} has its genesis and no snapshotter()"))?;
            let root_deposited = u64_of(w(minter, "snapshotBurnIndex()")?) != 0;
            let recorded = match u64_of(w(minter, "recordedPausedUntil()")?) {
                0 => None,
                paused_until => {
                    let supply = u128_of(w(minter, "genesisSupply()")?);
                    Some(Recorded { supply, paused_until, old_paused_until, root: root_deposited, at: logs.last_record(supply, paused_until) })
                }
            };
            (recorded, Some(root_deposited), Some(l_new))
        }
    };
    // §17: what judges the points above the final one, read live like the rest of the gate (a failing read is RED)
    let read_word = |sig: &str| w(&bridge, sig).map_err(|e| format!("{e:#}"));
    let paused = read_word("paused()").map(|w| w[31] == 1);
    let last_switch_at = read_word("lastSwitchAt()").map(u64_of);
    let d_slow = read_word("D_SLOW()").map(u64_of);
    let suspect_minted = read_word("suspectMinted()").map(u128_of);
    // No deposit is valid at or below depositsFromHeight (the bridge's immutable): the deposits start above it.
    let f_old = u64_of(w(&bridge, "depositsFromHeight()")?);
    canonical(&logs.points, genesis, final_id)?;
    let l_old = logs.points[&final_id].cp.locked_height;
    let mut minted = BTreeMap::new();
    for h in gl.max(f_old) + 1..=l_old {
        for d in index.get(&h).and_then(read_deposits).unwrap_or(&[]) {
            minted.insert(d.txid, word(&call(&bridge, "isMinted(bytes32)", &d.txid)?, 0)[31] == 1);
        }
    }
    // §17: every point above the final one (canonical or not), its acceptedAt (`nodeOf`: height, depositCount, depth,
    // acceptedAt, canonical, lockedHeight)
    let accepted_at = above_final(&logs.points, final_id)
        .into_iter()
        .map(|id| {
            let at = match call(&bridge, "nodeOf(bytes32)", &id) {
                Ok(d) if d.len() >= 6 * 32 => Ok(word_u64(&d, 3)),
                Ok(d) => Err(format!("nodeOf answered {} bytes", d.len())),
                Err(e) => Err(format!("{e:#}")),
            };
            (id, at)
        })
        .collect();
    // §17 point 3: each pause's start is its L1 block's time
    let pause_times = logs.pauses.iter().map(|(b, d)| block_time(rpc, *b).map(|t| (t, *d)).map_err(|e| format!("{e:#}"))).collect();
    Ok(BaseRead {
        logs: logs.clone(),
        genesis,
        final_id,
        tip_id,
        gl,
        f_old,
        token,
        total_supply,
        next_burn_index,
        old_paused_until,
        recorded,
        root,
        l_new,
        paused,
        last_switch_at,
        d_slow,
        suspect_minted,
        accepted_at,
        minted,
        pause_times,
    })
}

/// N-04 (F-04 for gate A, the lead's decision): gate A's Base read on every endpoint of `endpoints` (each one's name and
/// its RPC) at ONE block, the lowest readable head of those that answer (12 blocks below their latest); each
/// endpoint's old bridge's logs read on from its own entry of `logs`; then [`agreed_base`]. One on another chain stops
/// the reading; one that does not answer is set aside.
pub fn read_base_on(
    endpoints: &[(String, &dyn crate::base_capture::BaseRpc)],
    cfg: &GatesConfig,
    logs: &mut BTreeMap<String, OldBridgeLogs>,
    index: &BTreeMap<u64, Body>,
    say: &dyn Fn(&str),
) -> anyhow::Result<(u64, AgreedBase)> {
    let mut readings: Vec<(String, Result<BaseRead, String>)> = Vec::new();
    let mut heads = Vec::new();
    // 22/12 (the lead): each endpoint asked on isolated Tor circuits, another one at each call
    let in_turn: Vec<(&String, InTurn)> = endpoints.iter().map(|(name, rpc)| (name, InTurn { rpc: *rpc, next: Default::default() })).collect();
    for (name, rpc) in &in_turn {
        let rpc: &dyn crate::base_capture::BaseRpc = rpc;
        // 22/12 (the lead): asked again on a failure or a rate limit (drpc under load), before the endpoint is set aside
        let tell = |m: &str| say(&format!("{name}: {m}"));
        let chain = asked_again("eth_chainId", &tell, || rpc.rpc("eth_chainId", serde_json::json!([])).and_then(|v| crate::l1::hex_u64(&v)));
        if !crate::fast_run::base_chain(chain, cfg.l1_chain_id).map_err(|e| anyhow::anyhow!("gate A's Base endpoint {name}: {e:#}"))? {
            readings.push(((*name).clone(), Err("eth_chainId not answered".into())));
            continue;
        }
        match asked_again("its readable head", &tell, || readable_head(rpc, crate::relayer::DEFAULT_L1_CONFIRMATIONS)) {
            Ok(head) => heads.push((*name, rpc, head)),
            Err(e) => readings.push(((*name).clone(), Err(format!("{e:#}")))),
        }
    }
    let at = heads.iter().map(|(_, _, h)| *h).min().unwrap_or(0);
    for (name, rpc, _) in heads {
        // 22/12 (the lead): its logs written to logs_state_dir at each commit, not only after the read
        let keep = |l: &OldBridgeLogs| {
            if let Err(e) = save_one_kept_logs(cfg, name, l) {
                say(&format!("{name}: gate A's logs not kept: {e:#}"));
            }
        };
        let reading = read_base(rpc, cfg, at, logs.entry(name.clone()).or_default(), index, &keep, &|m: &str| say(&format!("{name}: {m}")));
        readings.push((name.clone(), reading.map_err(|e| format!("{e:#}"))));
    }
    Ok((at, agreed_base(readings, at)?))
}

/// N-04 (the lead's decision): a co-signer's gates.toml (`[cosign] gates_config`), checked at start: its new_bridge is
/// the co-signer's `bridge` (relay.toml `l1_bridge`), it noted old_suspect_minted at G0, and its old_bridge is
/// `minter_old_bridge`, the snapshot minter's `oldBridge()` read at start. Any of these missing or another: an error
/// (jg-relay does not start). Taken: the gates the co-signer reads, marked `signing` (a missing guard RED whatever g0).
pub fn check_cosign_gates(g: &GatesConfig, bridge: &[u8; 20], minter_old_bridge: &[u8; 20]) -> anyhow::Result<GatesConfig> {
    let nb = g.new_bridge.as_deref().ok_or_else(|| {
        anyhow::anyhow!("new_bridge is absent: gate A would not read L_new, the old bridge's final point would go unguarded (N-04)")
    })?;
    anyhow::ensure!(
        crate::fill::parse20(nb)? == *bridge,
        "new_bridge {nb} is not the bridge this co-signer signs for (relay.toml l1_bridge 0x{}): gate A would guard another bridge",
        hex::encode(bridge)
    );
    anyhow::ensure!(g.old_suspect_minted.is_some(), "old_suspect_minted is absent: the old bridge's suspectMinted() noted at G0 is needed to guard its final point (N-04)");
    // T-04: gate A's Base endpoints, the rule `read` applies before each read, checked at start: a co-signer that
    // could never read gate A is refused now, not found after R
    crate::fast_run::check_base_rpcs(&g.l1_rpcs, &|_: &str| anyhow::bail!("not asked here"), g.l1_chain_id)
        .map_err(|e| anyhow::anyhow!("gates.toml l1_rpcs (F-04, the rule of fast-run's --base): {e:#}: gate A could never be read (T-04)"))?;
    let old = crate::fill::parse20(&g.old_bridge)?;
    anyhow::ensure!(
        old == *minter_old_bridge,
        "old_bridge 0x{} is not the snapshot minter's oldBridge() 0x{}: gate A would judge another old bridge than the one the snapshot reads",
        hex::encode(old),
        hex::encode(minter_old_bridge)
    );
    // the gates the co-signer reads: a missing guard RED whatever the planned G0 (the lead's condition 19/12)
    Ok(GatesConfig { signing: true, ..g.clone() })
}

/// The co-signer's gate A as jg-relay starts it (T-02, T-04): its gates.toml `text` checked now
/// ([`check_cosign_gates`]; refused: jg-relay does not start), then read by `read` again and again in a
/// [`GateAWatch`] (`every`, `retry`), always the CHECKED gates (marked `signing`), the old bridge's logs read on from one
/// read to the next; each verdict said in one line ([`gate_a_said`]).
pub fn cosign_gate_a(
    text: &str,
    bridge: &[u8; 20],
    minter_old_bridge: &[u8; 20],
    mut read: impl FnMut(&GatesConfig, &mut BTreeMap<String, OldBridgeLogs>) -> anyhow::Result<Gate> + Send + 'static,
    say: impl Fn(&str) + Send + 'static,
    every: Duration,
    retry: Duration,
) -> anyhow::Result<GateAWatch> {
    let g: GatesConfig = toml::from_str(text)?;
    let gates = check_cosign_gates(&g, bridge, minter_old_bridge)?;
    let mut logs = BTreeMap::new();
    GateAWatch::spawn(
        move || {
            let verdict = read(&gates, &mut logs);
            say(&gate_a_said(&verdict));
            verdict
        },
        every,
        retry,
    )
}

/// T-04: one line per read of the co-signer's gate A: GREEN, RED with its reasons, NOT_READY with why the read failed.
pub fn gate_a_said(verdict: &anyhow::Result<Gate>) -> String {
    match verdict {
        Ok(g) if g.green() => "COSIGN gate A read: GREEN".to_string(),
        Ok(g) => format!("COSIGN gate A read: RED ({} reason(s)): {}", g.red.len(), g.red.join(" | ")),
        Err(e) => format!("COSIGN gate A read: NOT_READY (read again in {GATE_A_RETRY_SECS} s): {e:#}"),
    }
}

/// N-04: the snapshot minter `minter`'s `oldBridge()` (an immutable) read at start on `endpoints` (each one's name and
/// its RPC), as F-04 reads Base: one on another chain than `chain_id` stops the reading; one that does not answer is
/// set aside; two at least must answer and all those that answer must agree.
pub fn minter_old_bridge_agreed(endpoints: &[(String, &dyn crate::base_capture::BaseRpc)], chain_id: u64, minter: &[u8; 20]) -> anyhow::Result<[u8; 20]> {
    let minter_hex = format!("0x{}", hex::encode(minter));
    let (mut read, mut aside) = (Vec::new(), Vec::new());
    for (name, rpc) in endpoints {
        let chain = rpc.rpc("eth_chainId", serde_json::json!([])).and_then(|v| crate::l1::hex_u64(&v));
        if !crate::fast_run::base_chain(chain, chain_id).map_err(|e| anyhow::anyhow!("Base endpoint {name}: {e:#}"))? {
            aside.push(format!("{name}: eth_chainId not answered"));
            continue;
        }
        let answer = call_at(*rpc, &minter_hex, &crate::l1::selector("oldBridge()"), "latest")
            .and_then(|d| <[u8; 32]>::try_from(d.as_slice()).map_err(|_| anyhow::anyhow!("oldBridge() answered {} bytes", d.len())));
        match answer {
            Ok(w) if w[..12] == [0u8; 12] => read.push((name, <[u8; 20]>::try_from(&w[12..]).expect("20 bytes"))),
            Ok(w) => aside.push(format!("{name}: oldBridge() answered 0x{}, not an address", hex::encode(w))),
            Err(e) => aside.push(format!("{name}: {e:#}")),
        }
    }
    anyhow::ensure!(
        read.len() >= 2,
        "the snapshot minter {minter_hex}'s oldBridge() read on {} Base endpoint(s): two independent ones are needed (F-04){}",
        read.len(),
        aside.iter().map(|a| format!("; {a}")).collect::<String>()
    );
    for (name, old) in &read[1..] {
        anyhow::ensure!(
            *old == read[0].1,
            "the Base endpoints {} and {name} disagree on the snapshot minter {minter_hex}'s oldBridge() (0x{} and 0x{}, F-04)",
            read[0].0,
            hex::encode(read[0].1),
            hex::encode(old)
        );
    }
    Ok(read[0].1)
}

/// The hash of L1 block `n` (an error when the endpoint does not serve it).
fn block_hash(l1: &dyn crate::base_capture::BaseRpc, n: u64) -> anyhow::Result<String> {
    let b = l1.rpc("eth_getBlockByNumber", serde_json::json!([format!("0x{n:x}"), false]))?;
    match (crate::l1::hex_u64(&b["number"]).ok(), b["hash"].as_str()) {
        (Some(m), Some(h)) if m == n => Ok(h.to_string()),
        _ => anyhow::bail!("the L1 endpoint does not serve block {n}"),
    }
}

/// The time of L1 block `n` (an error when the endpoint does not serve it).
fn block_time(l1: &dyn crate::base_capture::BaseRpc, n: u64) -> anyhow::Result<u64> {
    let b = l1.rpc("eth_getBlockByNumber", serde_json::json!([format!("0x{n:x}"), false]))?;
    match (crate::l1::hex_u64(&b["number"]).ok(), crate::l1::hex_u64(&b["timestamp"]).ok()) {
        (Some(m), Some(t)) if m == n => Ok(t),
        _ => anyhow::bail!("the L1 endpoint does not serve block {n}"),
    }
}

/// The gates as [`read`] judges them, and what the line of ALL GATES GREEN says.
pub struct Gates {
    pub a: Gate,
    pub b: Gate,
    pub r: Gate,
    pub root: Gate,
    pub l_old: u64,
    pub h_cut: Option<u64>,
}

/// `jg-relay g-gates --config gates.toml`: prints each gate, GREEN or RED; an error (exit 1) unless all are GREEN.
pub fn cli(args: &[String]) -> anyhow::Result<()> {
    let path = args.iter().position(|a| a == "--config").and_then(|i| args.get(i + 1)).ok_or_else(|| anyhow::anyhow!("g-gates --config <gates.toml>"))?;
    let cfg: GatesConfig = toml::from_str(&std::fs::read_to_string(path)?)?;
    let gates = read(&cfg, &mut BTreeMap::new(), &|m: &str| eprintln!("{} g-gates {m}", crate::now_unix()))?;
    let all = [&gates.a, &gates.b, &gates.r, &gates.root];
    for g in all {
        print!("{}", g.report());
    }
    println!("{}", last_line(&gates, crate::now_unix(), cfg.g0));
    anyhow::ensure!(all.iter().all(|g| g.green()), "a gate is RED");
    Ok(())
}

/// The last line of `g-gates` at `now`, for the planned `g0` (the lead's decision D, 19/12): ROOT RED from G0 on is the
/// ALERT, whatever the other gates say (R is RED once passed, and the root comes after R); otherwise a RED gate
/// postpones G0.
pub fn last_line(gates: &Gates, now: u64, g0: u64) -> String {
    let all = [&gates.a, &gates.b, &gates.r, &gates.root];
    if all.iter().all(|g| g.green()) {
        format!("ALL GATES GREEN: G0 may go ahead (L_old = {}, H(G0 - 24 h) = {})", gates.l_old, gates.h_cut.map_or("?".into(), |h| h.to_string()))
    } else if now >= g0 && !gates.root.green() {
        let what = if gates.root.red.iter().any(|r| r.starts_with(NOT_PAUSED_SINCE_G0)) { NOT_PAUSED_SINCE_G0 } else { "no snapshot root deposited in time" };
        format!("ALERT: {what}, stop everything and warn the team lead")
    } else {
        format!("G0 IS POSTPONED: {} gate(s) RED", all.iter().filter(|g| !g.green()).count())
    }
}

/// The gates of `cfg`, read and judged (`say`: what is read, as it goes). Reads only: the L1 (`eth_call`,
/// `eth_getLogs`), the nodes (headers, `getDepositBlock`), the archive's files. The old bridge's logs are read on from
/// `logs` (the reading kept from the last call, [`OldBridgeLogs::read_on`]). The co-signer reads gate A with it
/// ([`GateAWatch`], the lead's decision 1, 19/12).
pub fn read(cfg: &GatesConfig, logs: &mut BTreeMap<String, OldBridgeLogs>, say: &dyn Fn(&str)) -> anyhow::Result<Gates> {
    // N-04 (F-04): gate A's Base endpoints, two at least, none twice, each on its own host (fast-run's rule for its
    // --base): refused before anything is read; their chain is checked as each one is read (read_base_on)
    crate::fast_run::check_base_rpcs(&cfg.l1_rpcs, &|_: &str| anyhow::bail!("not asked here"), cfg.l1_chain_id)
        .map_err(|e| anyhow::anyhow!("gates.toml l1_rpcs (F-04, the rule of fast-run's --base): {e:#}"))?;
    let domain = crate::Domain { network: crate::parse32(&cfg.network)?, l1_chain_id: cfg.l1_chain_id, l1_bridge: crate::fill::parse20(&cfg.old_bridge)? };
    let sources = cfg.nodes.iter().map(|n| (format!("node {}", n.name), n.rpc.as_str())).chain(cfg.l1_rpcs.iter().enumerate().map(|(i, u)| (format!("l1_rpcs[{i}]"), u.as_str())));
    let egress = crate::config::checked_egress(&cfg.egress, Some(&domain), sources)?;
    // the old bridge, the old wJTM, the new bridge and its minter: read on every endpoint at one block, agreed (N-04)
    let l1s: Vec<crate::l1::L1> = cfg.l1_rpcs.iter().map(|u| crate::l1::L1::via(u, egress.clone())).collect();
    let endpoints: Vec<(String, &dyn crate::base_capture::BaseRpc)> =
        l1s.iter().enumerate().map(|(i, l)| (format!("l1_rpcs[{i}]"), l as &dyn crate::base_capture::BaseRpc)).collect();
    // 21/12 (the lead's decision A): each endpoint's logs taken back from logs_state_dir, kept again after the read
    // (even a failed one: what it read up to its last commit)
    load_kept_logs(cfg, logs)?;
    let gates = read_on(cfg, &endpoints, &egress, logs, say);
    if let Err(e) = save_kept_logs(cfg, logs) {
        say(&format!("gate A's logs not kept: {e:#}"));
    }
    gates
}

/// [`read`] on gate A's Base `endpoints` (each one's name and its RPC), the nodes reached through `egress`.
pub(crate) fn read_on(
    cfg: &GatesConfig,
    endpoints: &[(String, &dyn crate::base_capture::BaseRpc)],
    egress: &crate::rpc::Egress,
    logs: &mut BTreeMap<String, OldBridgeLogs>,
    say: &dyn Fn(&str),
) -> anyhow::Result<Gates> {
    use crate::observer::NodeSource;
    let domain = crate::Domain { network: crate::parse32(&cfg.network)?, l1_chain_id: cfg.l1_chain_id, l1_bridge: crate::fill::parse20(&cfg.old_bridge)? };
    let rules = jetsam_chain::consensus::vault::VaultRules::current();

    // the archive (read only: its files, never Archive::open)
    let index: BTreeMap<u64, Body> = serde_json::from_str(&std::fs::read_to_string(cfg.archive.join("index.json"))?)?;
    say(&format!("archive {}: {} bodies, {}..={}", cfg.archive.display(), index.len(), index.keys().next().unwrap_or(&0), index.keys().last().unwrap_or(&0)));
    let archive_top = *index.keys().last().unwrap_or(&0);

    let (at, agreed) = read_base_on(endpoints, cfg, logs, &index, say)?;
    for a in &agreed.aside {
        say(&format!("set aside at L1 block {at}: {a}"));
    }
    let base = &agreed.base;
    let bridge = format!("0x{}", hex::encode(domain.l1_bridge));
    let OldBridgeLogs { points, burned, burns, .. } = &base.logs;
    let (burned, burns) = (*burned, *burns);
    let (genesis, final_id, tip_id, gl, f_old) = (base.genesis, base.final_id, base.tip_id, base.gl, base.f_old);
    let (total_supply, next_burn_index, old_paused_until) = (base.total_supply, base.next_burn_index, base.old_paused_until);
    let supply = Supply { total_supply, burned, burns, first_burn_index: cfg.first_burn_index, next_burn_index, recorded: base.recorded, burn_log: &base.logs.burn_log };
    say(&format!("old wJTM 0x{}: totalSupply {total_supply} µJTM; {burns} burns of {burned} µJTM read, nextBurnIndex {next_burn_index}", hex::encode(base.token)));
    let canon = canonical(points, genesis, final_id)?;
    let l_old = points[&final_id].cp.locked_height;
    let canon_final_count = u64::from(points[&final_id].cp.deposit_count);
    let listed: BTreeSet<u64> = canon.iter().flat_map(|id| points[id].deposit_blocks.iter().copied()).collect();
    let start = gl.max(f_old);
    say(&format!(
        "old bridge {bridge} at L1 block {at} ({} agreeing): genesis L {gl}, depositsFromHeight {f_old}, {} points read, {} canonical, final L_old {l_old}, tip {} final",
        agreed.name,
        points.len(),
        canon.len(),
        if tip_id == final_id { "=" } else { "≠" }
    ));

    // H(G0 − 24 h) and the pace, from the first required node that answers
    let mut reads: Vec<NodeRead> = Vec::new();
    let mut kept = HeadersRead::default();
    let cut_time = cfg.g0.saturating_sub(24 * 3600);
    let too_early = crate::now_unix() < cut_time;
    let order: Vec<&GateNodeConfig> = cfg.nodes.iter().filter(|n| n.required).chain(cfg.nodes.iter().filter(|n| !n.required)).collect();
    for n in order {
        let mut c = crate::rpc::NodeClient::fill(&n.rpc, egress.clone());
        let mut read = NodeRead { name: n.name.clone(), required: n.required, ..Default::default() };
        let tip = match c.tip_height() {
            Ok(t) => t,
            Err(e) => {
                read.unreachable = Some(format!("{e:#}"));
                reads.push(read);
                continue;
            }
        };
        let result = (|| -> anyhow::Result<()> {
            if kept.ids.is_empty() {
                say(&format!("node {}: tip {tip}; reading the canonical ids of ]{start} ; {l_old}] and {} headers back", n.name, MAX_HEADERS_BACK));
            }
            read_headers_once(&|hs| c.headers(hs), start, l_old, tip, cut_time, &mut kept)?;
            let retained_from = (start + 1).max(tip.saturating_sub(jetsam_chain::consensus::params::BRIDGE_DEPOSIT_BODY_RETENTION_DEPTH - RETENTION_MARGIN));
            let ask = |c: &crate::rpc::NodeClient, h: u64, expected: Option<[u8; 32]>| -> Result<Option<Vec<FoundDeposit>>, String> {
                match c.raw_deposit_block(h) {
                    Ok(None) => Ok(None),
                    Ok(Some(raw)) => {
                        let id = expected.ok_or_else(|| format!("no archive id at {h} to check its bytes against"))?;
                        crate::fill::deposits_of_block(&raw, &id, &rules).map(Some).map_err(|e| format!("{e:#}"))
                    }
                    Err(e) => Err(format!("{e:#}")),
                }
            };
            let mut against = NodeAnswers::new();
            for h in retained_from..=archive_top.min(tip) {
                if index.get(&h).and_then(|b| read_deposits(b)).is_some_and(|d| !d.is_empty()) {
                    against.insert(h, ask(&c, h, index.get(&h).map(|b| b.block_id())));
                }
            }
            read.check = node_against_archive(&index, &n.name, &against, retained_from, archive_top.min(tip));
            if let Some(cut) = kept.h_cut.filter(|_| !too_early) {
                for h in l_old + 1..=cut {
                    read.answers.insert(h, ask(&c, h, index.get(&h).map(|b| b.block_id())));
                }
                read.cut_id = c.header(cut)?.map(|hd| hd.id);
            }
            Ok(())
        })();
        if let Err(e) = result {
            read.unreachable = Some(format!("{e:#}"));
        }
        say(&format!("node {}: {}", n.name, match &read.unreachable { Some(e) => format!("unreachable: {e}"), None => format!("{} missing, {} disagree", read.check.missing.len(), read.check.disagree.len()) }));
        reads.push(read);
    }
    let HeadersRead { ids: canonical_ids, stamps, h_cut } = kept;

    // the gates
    let body = |h: u64, id: &[u8; 32]| -> anyhow::Result<Option<Vec<u8>>> {
        match std::fs::read(cfg.archive.join("blocks").join(format!("{h}-{}.bin", hex::encode(id)))) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let deposits_of = |raw: &[u8], id: &[u8; 32]| crate::fill::deposits_of_block(raw, id, &rules);
    let archive_red = if canonical_ids.is_empty() {
        vec!["no required node answered: the archive's ids were not checked against a canonical chain".to_string()]
    } else {
        archive_reverified(&index, start, l_old, &canonical_ids, &body, &deposits_of)
    };
    let mut archive_red = archive_red;
    for h in listed.range(..=start).copied() {
        archive_red.push(format!("block {h}: a canonical point lists it as a deposit block, at or below depositsFromHeight {f_old} or the genesis"));
    }
    let minted = |txid: &[u8; 32]| -> anyhow::Result<bool> { base.minted.get(txid).copied().ok_or_else(|| anyhow::anyhow!("isMinted not read at L1 block {at}")) };
    // §17: every point above the final one (canonical or not), its acceptedAt read now (`nodeOf`: height, depositCount,
    // depth, acceptedAt, canonical, lockedHeight)
    let pending = above_final(points, final_id)
        .into_iter()
        .map(|id| PendingPoint {
            id,
            height: points[&id].cp.height,
            locked_height: points[&id].cp.locked_height,
            deposit_blocks: points[&id].deposit_blocks.clone(),
            accepted_at: base.accepted_at.get(&id).cloned().unwrap_or_else(|| Err(format!("nodeOf not read at L1 block {at}"))),
        })
        .collect();
    let old_tip = OldTip {
        tip_id,
        final_id,
        pending,
        paused: base.paused.clone(),
        paused_until: old_paused_until,
        last_switch_at: base.last_switch_at.clone(),
        d_slow: base.d_slow.clone(),
        suspect_minted: base.suspect_minted.clone(),
        suspect_minted_at_g0: cfg.old_suspect_minted.map(u128::from),
        l_new: base.l_new.clone(),
        g0: cfg.g0,
        now: crate::now_unix(),
        signing: cfg.signing,
    };
    let mut a = gate_a(&index, start, l_old, &judge_tip(&old_tip, l_old, &index), &listed, &archive_red, &reads, Some(supply), Some(canon_final_count), &minted);
    // N-04 (F-04): Base endpoints that disagree make gate A RED, whatever the reading judged says
    a.red.splice(0..0, agreed.red.iter().cloned());
    let b = match h_cut {
        _ if too_early => Gate { red: vec![format!("too early: G0 − 24 h = {cut_time} is still to come (now {})", crate::now_unix())], ..Gate::named("B") },
        None => Gate { red: vec![format!("H(G0 − 24 h) not found within {MAX_HEADERS_BACK} blocks of the first required node's tip")], ..Gate::named("B") },
        Some(cut) => gate_b(&index, &reads, l_old, cut),
    };
    let recent: Vec<(u64, u64)> = stamps.iter().rev().take(PACE_BLOCKS as usize + 1).rev().copied().collect();
    let r = gate_r(&recent, cfg.r, cfg.g0);
    let now = crate::now_unix();
    let mut root = gate_root(now, cfg.g0, old_paused_until, base.root);
    // §17 point 3: the Jetsam tip (the first node read) below R as the old bridge's pause ends; each pause's start is
    // its L1 block's time
    let pauses = base.pause_times.clone().unwrap_or_else(|e| {
        root.orange.push(format!("ALERT: the old bridge's pauses not read ({e}): its freeze budget is not known"));
        Vec::new()
    });
    root.orange.extend(pause_alerts(now, cfg.g0, old_paused_until, &base.d_slow, stamps.iter().map(|s| s.0).max(), cfg.r, &pauses));
    Ok(Gates { a, b, r, root, l_old, h_cut })
}

/// The co-signer's gate A is read again this long after each read ends (a read is minutes of L1 logs and node headers:
/// 705 s in the rehearsal of 16/12); with the read after it, it stays below [`GATE_A_MAX_AGE_SECS`] (the lead, 19/12).
pub const GATE_A_EVERY_SECS: u64 = 1800;
/// N-11 (the lead's decision): a read of gate A that FAILED (no verdict: NOT_READY) is tried again this long after it
/// ended, not [`GATE_A_EVERY_SECS`]: one read at a time, a dead endpoint asked at most once a minute.
pub const GATE_A_RETRY_SECS: u64 = 60;
/// The co-signer takes gate A's last verdict only this long after its read ended (older: NOT_READY).
pub const GATE_A_MAX_AGE_SECS: u64 = 3600;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The co-signer's gate A (F02-P2-DESIGN.md §6 (7), the lead's decision 1, 19/12): `read` (gate A of [`read`], a read of
/// minutes) run again and again in its own thread, apart from the requests; its last verdict and when its read ended
/// (host time). The thread ends at the drop (after the read it is in, if any).
pub struct GateAWatch {
    last: Arc<Mutex<LastRead>>,
    stop: Arc<AtomicBool>,
}

/// When gate A's last read ended (host time) and its verdict, or why it failed; None before the first one ends.
type LastRead = Option<(u64, Result<Gate, String>)>;

impl GateAWatch {
    /// The thread, started now: `read`, then `every` before the next read, `retry` after a read that failed (N-11)
    /// (`read` keeps what it read between calls).
    pub fn spawn(mut read: impl FnMut() -> anyhow::Result<Gate> + Send + 'static, every: Duration, retry: Duration) -> anyhow::Result<Self> {
        let last = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (thread_last, thread_stop) = (last.clone(), stop.clone());
        std::thread::Builder::new().name("gate-a".into()).spawn(move || {
            while !thread_stop.load(Ordering::SeqCst) {
                let verdict = read().map_err(|e| format!("{e:#}"));
                let wait = if verdict.is_ok() { every } else { retry };
                *lock(&thread_last) = Some((crate::now_unix(), verdict));
                let until = std::time::Instant::now() + wait;
                while !thread_stop.load(Ordering::SeqCst) && std::time::Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(50).min(wait));
                }
            }
        })?;
        Ok(GateAWatch { last, stop })
    }

    /// Whether a read has ended.
    pub fn done(&self) -> bool {
        lock(&self.last).is_some()
    }

    /// Gate A's last verdict at `now`, GREEN or RED as it is; NOT_READY when no read has ended yet, when the last one
    /// failed, or when it ended more than [`GATE_A_MAX_AGE_SECS`] before `now`.
    pub fn current(&self, now: u64) -> Result<Gate, Refusal> {
        match &*lock(&self.last) {
            None => Err(Refusal::NotReady("gate A not read yet (its first read, g-gates', is running)".into())),
            Some((at, _)) if now.saturating_sub(*at) > GATE_A_MAX_AGE_SECS => {
                Err(Refusal::NotReady(format!("gate A too old: its last read ended at {at}, more than {GATE_A_MAX_AGE_SECS} s before {now}")))
            }
            Some((_, Err(e))) => Err(Refusal::NotReady(format!("gate A not read: {e}"))),
            Some((_, Ok(g))) => Ok(g.clone()),
        }
    }
}

impl Drop for GateAWatch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

#[cfg(test)]
#[path = "g_gates_tests.rs"]
mod tests;
