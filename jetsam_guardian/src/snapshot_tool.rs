// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! F-04 (audit v1.7.4): `jg-snapshot`, the one-shot tool of the snapshot's day (F02-P2-DESIGN.md §9, §11, §15).
//!
//! * `build`: the old wJTM's holders at Base block B, read from two Base endpoints at least with the co-signer's own
//!   code ([`crate::snapshot`]: the same scan, the same endpoint selection, the same signing rule, the same tree of
//!   §16), into ONE file: the request the co-signers are asked, its digest, every leaf with its proof; a holder that is
//!   a contract at B is flagged (F-10.4), never dropped. With `--scan-state <dir>` (the lead, 19/12) each endpoint's
//!   scan is kept there between runs ([`crate::snapshot::StateFile`]: bound to the chain, the contracts, the first
//!   block and the endpoint's URL, sha256-sealed, finalized blocks only): the bulk of the logs is read days before the
//!   pause, and the run after B reads again only the [`crate::snapshot::OVERLAP`] before the state's end (the same
//!   logs, else the state is discarded and every block read again) and the tail; the checks at B are unchanged.
//! * `prescan` (the lead, 20/12): build's scan alone, read up to each endpoint's finalized block into `--scan-state`,
//!   with eth_chainId, the finalized block and eth_getLogs only (the new minter and bridge need not be deployed: the
//!   state is bound to the contracts given, as the minter will name them), for the build at B to resume; an endpoint's
//!   failure retried, given up after [`PRESCAN_TRIES`] in a row (its state kept). Run again, it reads the blocks since.
//! * `collect`: the co-signers asked for that request until the new bridge's `QUORUM()` (3) of signatures of distinct
//!   expected signers are held, each co-signer one of the bridge's `signers()` at B (read first on two Base endpoints
//!   that agree; not: stopped before anyone is asked) (NOT_READY: asked again, with a bounded backoff, until the
//!   deadline; MISMATCH: stopped at once).
//! * `deposit`: `depositRoot` of the file, with the bridge's `QUORUM()` at B of signatures at least (read as collect
//!   reads it), a dry run by default (the call data and its `eth_call` on Base).
//! * `claim`: `claimMany` for the holders not claimed yet, in batches, a dry run by default.
//!
//! `--send` signs and sends with the robots' signer ([`crate::l1tx`]); on Base mainnet (chain 8453) it needs
//! `--mainnet` as well, checked before anything is read.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::json;

use crate::base_capture::BaseRpc;
use crate::cosign::{Refusal, Response, SnapshotRootRequest};
use crate::snapshot::{range_too_large, EndpointAtB, LogScan, RootSnapshot, ScanBinding, StateFile, DEADLINE_MAX_SECS};

#[cfg(test)]
#[path = "snapshot_tool_tests.rs"]
mod tests;

/// `SnapshotMinter.depositRoot` (contracts 20c1759, SnapshotMinter.sol:124).
pub const DEPOSIT_ROOT_SIGNATURE: &str = "depositRoot(bytes32,uint64,uint256,uint64,uint48,uint64,bytes[])";
/// `SnapshotMinter.claimMany` (SnapshotMinter.sol:163): a holder already claimed is skipped (`ClaimSkipped`).
pub const CLAIM_MANY_SIGNATURE: &str = "claimMany(address[],uint256[],bytes32[][])";
const CLAIMED_SIGNATURE: &str = "claimed(address)";
/// The chain id of Base mainnet: `--send` there needs `--mainnet` too.
pub const BASE_MAINNET: u64 = 8453;
/// collect: the first wait before the co-signers that did not sign are asked again; doubled at each round, at most
/// [`COLLECT_BACKOFF_MAX_SECS`].
pub const COLLECT_BACKOFF_START_SECS: u64 = 15;
pub const COLLECT_BACKOFF_MAX_SECS: u64 = 300;
/// collect: no co-signer is asked again later than this before the request's deadline (`depositRoot` must be mined
/// before it).
pub const COLLECT_DEADLINE_MARGIN_SECS: u64 = 600;
/// The default batch of `claim`.
pub const CLAIM_BATCH: usize = 50;
/// build: blocks per `eth_getLogs` at the start (halved on an error, as the co-signer's scan).
const BUILD_WINDOW: u64 = 10_000;
/// `SnapshotMinter`'s custom errors (SnapshotMinter.sol:85-101 at contracts 9650f8c, none with arguments), named in a
/// dry run's revert.
const MINTER_ERRORS: [&str; 17] = [
    "SnapshotTaken",
    "SnapshotExpired",
    "NoQuorum",
    "BadCosignature",
    "OldBridgeNotPaused",
    "NotRecorded",
    "PauseChanged",
    "BadSnapshot",
    "SupplyRose",
    "SupplyRoseSinceLastRecord",
    "RecordedThisPause",
    "NoRoot",
    "AlreadyClaimed",
    "BadProof",
    "ZeroAmount",
    "ClaimedAboveTotal",
    "LengthMismatch",
];

fn hex0x(a: &[u8]) -> String {
    format!("0x{}", hex::encode(a))
}

fn word_of(x: u128) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[16..].copy_from_slice(&x.to_be_bytes());
    w
}

fn address_word(a: &[u8; 20]) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..].copy_from_slice(a);
    w
}

/// What `build` is asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    /// Base's chain id (each endpoint must say it).
    pub chain_id: u64,
    pub old_wjtm: [u8; 20],
    pub old_bridge: [u8; 20],
    pub minter: [u8; 20],
    /// The new bridge (the request names it; the digest is under its domain).
    pub bridge: [u8; 20],
    /// The old wJTM's first block (the co-signers' `old_wjtm_from_block`).
    pub from_block: u64,
    /// B.
    pub block: u64,
    /// None: block B's time + 6 h ([`DEADLINE_MAX_SECS`], the latest the co-signers sign).
    pub deadline: Option<u64>,
    /// The `eth_getCode` calls of one JSON-RPC batch ([`CODE_BATCH`] unless `--code-batch`, at most [`CODE_BATCH_MAX`]).
    pub code_batch: usize,
    /// The blocks of the first `eth_getLogs` of the scan (`--log-window`, [`BUILD_WINDOW`] by default).
    pub log_window: u64,
    /// `--scan-state <dir>`: each endpoint's scan kept there between runs ([`crate::snapshot::StateFile`]); None: read
    /// from the first block at each run.
    pub scan_state: Option<std::path::PathBuf>,
    /// prescan only: `--until-block U`, each endpoint's scan read up to U (below its finalized block) and bound to U.
    pub until_block: Option<u64>,
    /// build: the time the deadline is checked against (None: this machine's clock).
    pub now: Option<u64>,
    /// build: the pause before an endpoint is asked again after a failure (None: [`PRESCAN_PAUSE`]).
    pub pause: Option<std::time::Duration>,
    /// prescan only (22/12, the lead): `--parallel N`, each endpoint's windows asked N at once, each on its own Tor
    /// circuit ([`crate::snapshot::advance_parallel`]); 1: one after the other.
    pub parallel: usize,
}

/// `--parallel`: at most this many windows of one endpoint asked at once.
pub const PARALLEL_MAX: usize = 16;

/// The first wait before a window refused for the endpoint's rate limit is asked again (n times this after n refusals,
/// at most 10 times).
pub const RATE_LIMIT_PAUSE: std::time::Duration = std::time::Duration::from_secs(2);

/// One leaf of the file: a holder at B, its amount (µJTM, decimal), its proof (§16), whether it is a contract at B.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leaf {
    #[serde(with = "crate::checkpoint::hex20")]
    pub holder: [u8; 20],
    pub amount: String,
    pub proof: Vec<String>,
    pub contract: bool,
}

/// A co-signature held: its signer and its 65 bytes (hex).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoSignature {
    #[serde(with = "crate::checkpoint::hex20")]
    pub signer: [u8; 20],
    pub signature: String,
}

/// The file `build` writes and the other commands read.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotFile {
    /// What the co-signers are asked (their `SnapshotRootRequest`, the same fields).
    pub request: SnapshotRootRequest,
    /// What they sign ([`crate::snapshot::root_snapshot_digest`]).
    #[serde(with = "crate::checkpoint::hex32")]
    pub digest: [u8; 32],
    #[serde(with = "crate::checkpoint::hex20")]
    pub minter: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub old_wjtm: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub old_bridge: [u8; 20],
    /// Block B's time (the deadline is at most 6 h after it).
    pub base_block_time: u64,
    /// The endpoints that read through B and agree.
    pub endpoints: Vec<String>,
    /// The endpoints set aside, and why.
    pub set_aside: Vec<String>,
    /// By holder ascending (the leaves of §16).
    pub leaves: Vec<Leaf>,
    /// F-10.4: the holders that are contracts at B (their leaves kept).
    pub contract_holders: Vec<String>,
    /// By signer ascending (`depositRoot`'s rule), once collected.
    pub signatures: Vec<CoSignature>,
}

impl SnapshotFile {
    /// The request's snapshot, and its digest checked against the file's (a file changed by hand is refused).
    fn snapshot(&self) -> anyhow::Result<RootSnapshot> {
        let s = self.request.snapshot().map_err(|why| anyhow::anyhow!("the file's request: {why}"))?;
        let bridge = crate::fill::parse20(&self.request.bridge)?;
        anyhow::ensure!(
            crate::snapshot::root_snapshot_digest(self.request.chain_id, &bridge, &s) == self.digest,
            "the file's digest is not its request's: the file was changed after build"
        );
        Ok(s)
    }
}

/// One endpoint read for `build`: its scan and its reading at B.
struct Reading<'a> {
    rpc: &'a dyn BaseRpc,
    scan: LogScan,
    at: EndpointAtB,
}

/// One endpoint's reading through B. `Ok(Err(why))`: set aside (it cannot be read now); `Err`: a refusal of the whole
/// build (another chain, another old wJTM or old bridge, B above its finalized block, the root already deposited).
fn read_endpoint<'a>(name: &str, rpc: &'a dyn BaseRpc, w: &Wanted, say: &mut dyn FnMut(&str)) -> anyhow::Result<Result<Reading<'a>, String>> {
    let b = w.block;
    let chain = match rpc.rpc("eth_chainId", json!([])).and_then(|v| crate::l1::hex_u64(&v)) {
        Ok(c) => c,
        Err(e) => return Ok(Err(format!("{e:#}"))),
    };
    anyhow::ensure!(chain == w.chain_id, "Base endpoint {name} is chain {chain}, not {}", w.chain_id);
    let watched = match crate::snapshot::watched_of(rpc, w.chain_id, &w.minter, &w.bridge) {
        Ok(x) => x,
        Err(e) => return Ok(Err(format!("{e:#}"))),
    };
    anyhow::ensure!(
        watched.token == w.old_wjtm && watched.old_bridge == w.old_bridge,
        "Base endpoint {name}: the minter 0x{} names the old wJTM 0x{} and the old bridge 0x{}, not --old-wjtm 0x{} and --old-bridge 0x{}",
        hex::encode(w.minter),
        hex::encode(watched.token),
        hex::encode(watched.old_bridge),
        hex::encode(w.old_wjtm),
        hex::encode(w.old_bridge)
    );
    match crate::snapshot::snapshot_burn_index(rpc, &w.minter) {
        Ok(0) => {}
        Ok(_) => anyhow::bail!("Base endpoint {name}: the minter's snapshotBurnIndex is not 0: the root is already deposited"),
        Err(e) => return Ok(Err(format!("{e:#}"))),
    }
    // §11 (2): B at or below the finalized block of every endpoint read
    let fin = match crate::snapshot::finalized(rpc) {
        Ok(f) => f,
        Err(e) => return Ok(Err(format!("{e:#}"))),
    };
    anyhow::ensure!(b <= fin, "baseBlock {b} is above the finalized block {fin} of Base endpoint {name}: wait until B is final on every endpoint");
    // the co-signer's scan, read up to the finalized block (a record after B is seen, as the co-signer sees it); the
    // lead (19/12): with --scan-state, resumed from the endpoint's state (its overlap read again first) and written
    // every WINDOWS_PER_PASS windows and at the end
    let binding = ScanBinding { chain_id: w.chain_id, watched, from: w.from_block, endpoint: name.to_string() };
    let mut kept = w.scan_state.as_deref().map(|dir| StateFile::new(dir, binding));
    // the audit U-02 (the lead, 20/12): prescan's policy — a failure waits retry_wait(pause, n), the count starts
    // again when the scan read on, the endpoint given up after PRESCAN_TRIES failures in a row, its state kept first
    let pause = w.pause.unwrap_or(PRESCAN_PAUSE);
    let mut failed = 0usize;
    let mut fin = fin;
    let mut first = match kept.as_mut() {
        // the lead (20/12): a prescan's state with addresses to be linked, linked by rule (iii); the audit U-01: not
        // now (a read failed, the endpoint behind its state) is a failure, the state left as it is
        Some(k) => loop {
            match k.start_relinking(w.log_window, Some(fin), &|at| crate::snapshot::no_code_at(rpc, &[w.minter, w.bridge], at), &mut |l| {
                say(&format!("Base endpoint {name}: {l}"))
            }) {
                Ok(s) => break s,
                Err(why) => {
                    if let Err(e) = build_failure(name, &mut failed, pause, &format!("its scan state not resumed now: {why}"), say) {
                        return Ok(Err(e));
                    }
                    // the endpoint asked again for its finalized block (never below B)
                    if let Ok(f) = crate::snapshot::finalized(rpc) {
                        fin = f.max(b);
                    }
                }
            }
        },
        None => LogScan::new(watched, w.from_block, w.log_window),
    };
    first.finalized = Some(fin);
    let scan = std::sync::Mutex::new(first);
    loop {
        let (next, window) = {
            let s = scan.lock().unwrap_or_else(|p| p.into_inner());
            (s.next, s.window)
        };
        if next > fin {
            break;
        }
        match crate::snapshot::advance(&scan, rpc, fin, crate::snapshot::WINDOWS_PER_PASS) {
            Ok(_) => {
                failed = 0;
                keep_state(kept.as_mut(), &scan, name, say);
            }
            // the lead (19/12): a window the endpoint says is too large is halved (advance) and asked again at once, not
            // counted, down to the smallest window; refused there, it counts as any failure
            Err(e) if range_too_large(&e) && window > crate::snapshot::LOGS_WINDOW_FLOOR => {
                say(&format!("Base endpoint {name}: {e:#} (a range too large: the window halved, not counted)"));
            }
            Err(e) => {
                // only a refusal of the range halves the window (advance halved it); a batch that read on before it
                // failed starts the count again
                let read_on = {
                    let mut s = scan.lock().unwrap_or_else(|p| p.into_inner());
                    s.window = window;
                    s.next > next
                };
                if read_on {
                    failed = 0;
                }
                keep_state(kept.as_mut(), &scan, name, say);
                if let Err(e) = build_failure(name, &mut failed, pause, &format!("{e:#}"), say) {
                    return Ok(Err(format!("its scan of the old wJTM's logs: {e}")));
                }
            }
        }
    }
    keep_state(kept.as_mut(), &scan, name, say);
    let scan = scan.into_inner().unwrap_or_else(|p| p.into_inner());
    let scan_b = match scan.at(b) {
        Ok(s) => s,
        Err(r) => return Ok(Err(r.code())),
    };
    let at = match crate::snapshot::read_at_b(rpc, &scan.watched, b) {
        Ok(a) => a,
        Err(e) => return Ok(Err(format!("{e:#}"))),
    };
    Ok(Ok(Reading { rpc, scan, at: EndpointAtB { name: name.to_string(), finalized: fin, scan: scan_b, at } }))
}

/// A prescan or build endpoint given up after this many failures in a row (its state kept: a later run resumes it).
pub const PRESCAN_TRIES: usize = 20;

/// The pause before a prescan endpoint is asked again after a failure.
pub const PRESCAN_PAUSE: std::time::Duration = std::time::Duration::from_secs(30);

/// The wait after the `n`-th failure in a row of a prescan endpoint: `pause` times n, at most 10 times (the lead, 20/12:
/// an endpoint that refuses a Tor exit for minutes is asked again through the next circuits; Tor keeps one ~10 min).
pub fn prescan_wait(pause: std::time::Duration, n: usize) -> std::time::Duration {
    crate::snapshot::retry_wait(pause, n)
}

/// `prescan` (the lead, 20/12; see the module): each endpoint's scan of the old wJTM's logs read up to its finalized
/// block into `--scan-state`, one thread an endpoint, before the new minter and bridge are deployed: only eth_chainId,
/// the finalized block and eth_getLogs are asked, the state bound to the contracts given (`w.block` unused). The
/// finalized block each endpoint was read to, or why not (an endpoint given up: its state kept, a later run resumes it).
pub fn prescan(endpoints: &[(String, &(dyn BaseRpc + Sync))], w: &Wanted, pause: std::time::Duration, say: &(dyn Fn(&str) + Sync)) -> anyhow::Result<Vec<u64>> {
    let dir = w.scan_state.as_deref().ok_or_else(|| anyhow::anyhow!("prescan needs --scan-state <dir>: a prescan that keeps nothing reads for nothing"))?;
    crate::private_state_dir(dir, true).map_err(|e| anyhow::anyhow!("--scan-state: {e:#}"))?;
    let read: Vec<anyhow::Result<u64>> = std::thread::scope(|s| {
        let threads: Vec<_> = endpoints.iter().map(|(name, rpc)| s.spawn(move || prescan_endpoint(name, *rpc, w, dir, pause, say))).collect();
        threads.into_iter().map(|t| t.join().unwrap_or_else(|_| Err(anyhow::anyhow!("its prescan thread panicked")))).collect()
    });
    let failed: Vec<String> = read.iter().filter_map(|r| r.as_ref().err().map(|e| format!("{e:#}"))).collect();
    anyhow::ensure!(failed.is_empty(), "prescan: {}", failed.join("; "));
    // the audit U-03 (the lead, 20/12): the kept scans compared now, never first at B
    if endpoints.len() > 1 {
        let names: Vec<String> = endpoints.iter().map(|(n, _)| n.clone()).collect();
        let (lo, hi, n) = compare_states(dir, &names, w)?;
        say(&format!("PRESCAN the endpoints' kept scans agree on blocks {lo}..={hi}: the same logs, {n} Transfer"));
    }
    Ok(read.into_iter().filter_map(Result::ok).collect())
}

/// The audit U-03 (the lead, 20/12): the endpoints' kept scans (`--scan-state`) compared on the blocks they all read,
/// from the first block to the lowest end: the same Transfer, GenesisSupplyRecorded and BridgeGenesis logs, or an
/// error that names two endpoints and the first window of [`BUILD_WINDOW`] blocks where they differ. Each state checked
/// first: its sha256, bound to `w`'s chain, contracts and first block and to its endpoint. Nothing is read from the
/// endpoints, nothing written. Ok: the first and the last block compared, the Transfer logs there.
pub fn compare_states(dir: &std::path::Path, names: &[String], w: &Wanted) -> anyhow::Result<(u64, u64, usize)> {
    let mut states = Vec::with_capacity(names.len());
    for name in names {
        let path = crate::snapshot::state_path(dir, name);
        let bytes = std::fs::read(&path).map_err(|e| anyhow::anyhow!("Base endpoint {name}: its state {}: {e}", path.display()))?;
        let f: crate::snapshot::ScanStateFile = serde_json::from_slice(&bytes).map_err(|e| anyhow::anyhow!("Base endpoint {name}: its state {}: unreadable ({e})", path.display()))?;
        let s = f.state;
        anyhow::ensure!(s.sha256() == f.sha256, "Base endpoint {name}: its state {}: its sha256 is not the sha256 of its content", path.display());
        anyhow::ensure!(
            s.chain_id == w.chain_id && s.token == w.old_wjtm && s.old_bridge == w.old_bridge && s.minter == w.minter && s.bridge == w.bridge && s.from == w.from_block && s.endpoint == *name,
            "Base endpoint {name}: its state {} is bound to another chain, other contracts, another first block or another endpoint than the ones given",
            path.display()
        );
        states.push((name, s));
    }
    let from = w.from_block;
    let end = states.iter().map(|(_, s)| s.next).min().ok_or_else(|| anyhow::anyhow!("no state to compare"))?;
    anyhow::ensure!(end > from, "a state read no block yet: nothing to compare");
    // each state's logs below `end`, in chain order
    let logs = |s: &crate::snapshot::ScanState| -> Vec<(u64, String)> {
        let mut v: Vec<(u64, String)> = s.transfers.iter().filter(|t| t.block < end).map(|t| (t.block, format!("{t:?}"))).collect();
        v.extend(s.records.iter().filter(|r| r.block < end).map(|r| (r.block, format!("{r:?}"))));
        v.extend(s.genesis.iter().filter(|g| **g < end).map(|g| (*g, format!("BridgeGenesis {g}"))));
        v.sort();
        v
    };
    let (first_name, first_state) = &states[0];
    let first_logs = logs(first_state);
    for (name, s) in &states[1..] {
        let l = logs(s);
        if l == first_logs {
            continue;
        }
        let at = first_logs
            .iter()
            .zip(&l)
            .find(|(a, b)| a != b)
            .map(|(a, b)| a.0.min(b.0))
            .or_else(|| first_logs.get(l.len()).or_else(|| l.get(first_logs.len())).map(|x| x.0))
            .expect("two lists that differ");
        let lo = from + (at - from) / BUILD_WINDOW * BUILD_WINDOW;
        let hi = lo.saturating_add(BUILD_WINDOW - 1).min(end - 1);
        let count = |v: &[(u64, String)]| v.iter().filter(|(b, _)| (lo..=hi).contains(b)).count();
        anyhow::bail!(
            "the Base endpoints {first_name} and {name} kept different logs in blocks {lo}..={hi} (the first window of {BUILD_WINDOW} blocks \
             where they differ, first at block {at}): {first_name} {} logs there, {name} {}; which one is right is not known from two: keep \
             both states as they are, and read one endpoint's scan again from its first block into another --scan-state, or a third endpoint",
            count(&first_logs),
            count(&l)
        );
    }
    Ok((from, end - 1, first_state.transfers.iter().filter(|t| t.block < end).count()))
}

/// One endpoint of [`prescan`]: its chain checked, its finalized block read, its scan resumed from its state (or from
/// the first block) and read to that block, kept after each batch of windows; a window the endpoint says is too large
/// halved and asked again at once; another failure retried after `pause`, given up after [`PRESCAN_TRIES`] in a row.
fn prescan_endpoint(name: &str, rpc: &(dyn BaseRpc + Sync), w: &Wanted, dir: &std::path::Path, pause: std::time::Duration, say: &(dyn Fn(&str) + Sync)) -> anyhow::Result<u64> {
    let tell = |l: &str| say(&format!("Base endpoint {name}: {l}"));
    let failed = std::cell::Cell::new(0usize);
    let failure = |e: anyhow::Error| -> anyhow::Result<()> {
        failed.set(failed.get() + 1);
        tell(&format!("failure {} in a row (of {PRESCAN_TRIES}): {e:#}", failed.get()));
        anyhow::ensure!(failed.get() < PRESCAN_TRIES, "Base endpoint {name}: given up after {PRESCAN_TRIES} failures in a row, its state kept: {e:#}");
        std::thread::sleep(prescan_wait(pause, failed.get()));
        Ok(())
    };
    let watched = crate::snapshot::Watched { token: w.old_wjtm, old_bridge: w.old_bridge, minter: w.minter, bridge: w.bridge };
    let mut file = StateFile::new(dir, ScanBinding { chain_id: w.chain_id, watched, from: w.from_block, endpoint: name.to_string() });
    let (fin, mut first) = loop {
        match rpc.rpc("eth_chainId", json!([])).and_then(|v| crate::l1::hex_u64(&v)) {
            Ok(c) => anyhow::ensure!(c == w.chain_id, "Base endpoint {name} is chain {c}, not {}", w.chain_id),
            Err(e) => {
                failure(e)?;
                continue;
            }
        }
        let finalized_now = match crate::snapshot::finalized(rpc) {
            Ok(f) => f,
            Err(e) => {
                failure(e)?;
                continue;
            }
        };
        // the lead (20/12): --until-block U, below the finalized block, is the block the state is read to and bound to
        let fin = match w.until_block {
            Some(u) => {
                anyhow::ensure!(u < finalized_now, "Base endpoint {name}: --until-block {u} is not below its finalized block {finalized_now}");
                u
            }
            None => finalized_now,
        };
        // resumed against the endpoint's finalized block (a state read past U is refused below, never dropped); the
        // audit U-01: not now (a read failed, the endpoint behind its state) is a failure, the state left as it is
        match file.start_relinking(w.log_window, Some(finalized_now), &|at| crate::snapshot::no_code_at(rpc, &[w.minter, w.bridge], at), &mut |l| tell(l)) {
            Ok(first) => break (fin, first),
            Err(why) => failure(anyhow::anyhow!("its scan state not resumed now: {why}"))?,
        }
    };
    // the audit U-04 (the lead, 20/12): the state's own end (its overlap's end), not the block its scan restarts from
    if let Some(u) = w.until_block {
        let end = first.overlap.as_ref().map_or(first.next, |o| o.until);
        anyhow::ensure!(end <= u + 1, "Base endpoint {name}: --until-block {u}: its state already read up to block {}", end - 1);
    }
    first.finalized = Some(fin);
    let scan = std::sync::Mutex::new(first);
    let keep = |file: &mut StateFile| {
        if let Err(e) = file.keep(&scan, &mut |l| tell(l)) {
            tell(&format!("its scan state not written: {e:#}"));
        }
    };
    loop {
        let (next, window) = {
            let s = scan.lock().unwrap_or_else(|p| p.into_inner());
            (s.next, s.window)
        };
        if next > fin {
            break;
        }
        // 22/12 (the lead): --parallel N, N windows at once, each on its own Tor circuit, applied in block order
        let advanced = if w.parallel > 1 {
            crate::snapshot::advance_parallel(&scan, rpc, w.parallel, pause.min(RATE_LIMIT_PAUSE), fin, crate::snapshot::WINDOWS_PER_PASS)
        } else {
            crate::snapshot::advance(&scan, rpc, fin, crate::snapshot::WINDOWS_PER_PASS)
        };
        match advanced {
            Ok(_) => {
                failed.set(0);
                keep(&mut file);
                let mut s = scan.lock().unwrap_or_else(|p| p.into_inner());
                // the lead's priority (20/12): each endpoint finds its own window; a batch read doubles it (at most
                // BUILD_WINDOW), a refusal of the range halves it (advance)
                s.window = s.window.saturating_mul(2).min(BUILD_WINDOW);
                tell(&format!("read up to block {} of {fin} ({} blocks a window, {} Transfer)", s.next - 1, s.window, s.transfers.len()));
            }
            Err(e) if range_too_large(&e) && window > crate::snapshot::LOGS_WINDOW_FLOOR => {
                tell(&format!("a range too large: the window halved, not counted: {e:#}"));
            }
            Err(e) => {
                // the lead (20/12): only a refusal of the range halves the window; a Tor failure, a 403, a 429 or a
                // timeout leaves it as it was (advance halved it)
                // and a batch that read on before it failed starts the count again (failures in a row = nothing read)
                let read_on = {
                    let mut s = scan.lock().unwrap_or_else(|p| p.into_inner());
                    s.window = window;
                    s.next > next
                };
                if read_on {
                    failed.set(0);
                }
                keep(&mut file);
                failure(e)?;
            }
        }
    }
    keep(&mut file);
    tell(&format!("PRESCAN read up to its finalized block {fin}, its state kept"));
    Ok(fin)
}

/// One more failure in a row of a build endpoint (said): it waits retry_wait(pause, n), or it is given up (`Err`) at
/// [`PRESCAN_TRIES`].
fn build_failure(name: &str, failed: &mut usize, pause: std::time::Duration, e: &str, say: &mut dyn FnMut(&str)) -> Result<(), String> {
    *failed += 1;
    say(&format!("Base endpoint {name}: failure {failed} in a row (of {PRESCAN_TRIES}): {e} (asked again)"));
    if *failed >= PRESCAN_TRIES {
        return Err(format!("given up after {PRESCAN_TRIES} failures in a row, its state kept: {e}"));
    }
    std::thread::sleep(crate::snapshot::retry_wait(pause, *failed));
    Ok(())
}

/// build's `--scan-state` of one endpoint written ([`StateFile::keep`]); not written: said, the scan goes on.
fn keep_state(kept: Option<&mut StateFile>, scan: &std::sync::Mutex<LogScan>, name: &str, say: &mut dyn FnMut(&str)) {
    if let Some(k) = kept {
        if let Err(e) = k.keep(scan, &mut |l| say(&format!("Base endpoint {name}: {l}"))) {
            say(&format!("Base endpoint {name}: its scan state not written: {e:#}"));
        }
    }
}

/// `build` (see the module): the file, or why not. `endpoints`: each Base endpoint's name and its RPC (the name is
/// the identity its `--scan-state` is bound to: the URL as given).
pub fn build(endpoints: &[(String, &dyn BaseRpc)], w: &Wanted, say: &mut dyn FnMut(&str)) -> anyhow::Result<SnapshotFile> {
    let b = w.block;
    // F-7's rule for a state directory: created 0700, an existing one this user's and private
    if let Some(dir) = &w.scan_state {
        crate::private_state_dir(dir, true).map_err(|e| anyhow::anyhow!("--scan-state: {e:#}"))?;
    }
    let mut readings = Vec::with_capacity(endpoints.len());
    for (name, rpc) in endpoints {
        let r = read_endpoint(name, *rpc, w, say)?;
        if let Err(why) = &r {
            say(&format!("Base endpoint {name} set aside: {why}"));
        }
        readings.push((name.clone(), r));
    }
    // F-04: two endpoints at least read through B (the co-signer's own selection)
    let (read, set_aside) = crate::snapshot::read_through(readings, b).map_err(|r| anyhow::anyhow!("{}", r.code()))?;
    let reads: Vec<Reading> = read.into_iter().map(|(_, r)| r).collect();
    let eps: Vec<EndpointAtB> = reads.iter().map(|r| r.at.clone()).collect();
    let first = &reads[0];
    let at = &first.at.at;
    let root = first.at.scan.root.ok_or_else(|| anyhow::anyhow!("no holder of old wJTM at block {b}"))?;
    let s = RootSnapshot {
        root,
        base_block: b,
        total: at.total_supply,
        next_burn_index: at.next_burn_index,
        paused_until: at.paused_until,
        deadline: w.deadline.unwrap_or(at.time.saturating_add(DEADLINE_MAX_SECS)),
    };
    // the co-signer's own signing rule (§6, §11): what each of them checks, checked first
    crate::snapshot::verdict(&s, &eps).map_err(|r| anyhow::anyhow!("{}: the co-signers would refuse it, no file written", r.code()))?;
    // the lead (20/12): no file for a root depositRoot could no longer take (SnapshotExpired after the deadline)
    let now = w.now.unwrap_or_else(crate::now_unix);
    anyhow::ensure!(
        crate::snapshot::deadline_open(s.deadline, now),
        "the deadline {} is passed or less than {} s away (now {now}): no file written",
        s.deadline,
        crate::snapshot::DEADLINE_MARGIN_SECS
    );
    // the leaves and their proofs, from the scan's own balances at B (§16)
    let balances = first.scan.balances_at(b).map_err(|r: Refusal| anyhow::anyhow!("{}", r.code()))?;
    let leaves = crate::snapshot::leaves_of(&balances);
    anyhow::ensure!(crate::snapshot::root_of(&leaves) == Some(root), "the leaves do not give the scan's root (no file written)");
    let mut out = Vec::with_capacity(leaves.len());
    let mut contracts = Vec::new();
    // N-03: every holder's code at B, in batches (not one request a holder and an endpoint)
    let named: Vec<(&str, &dyn BaseRpc)> = reads.iter().map(|r| (r.at.name.as_str(), r.rpc)).collect();
    let holders: Vec<[u8; 20]> = balances.keys().copied().collect();
    let code_at_b = contracts_at(&named, &holders, b, w.code_batch)?;
    // every proof from one hashing of the tree (not a tree a holder: O(n²) on many holders)
    let proofs = crate::snapshot::proofs_of(&leaves);
    for ((k, (holder, amount)), proof) in balances.iter().enumerate().zip(proofs) {
        anyhow::ensure!(crate::snapshot::verify(&proof, &root, &leaves[k]), "the proof of 0x{} does not verify (no file written)", hex::encode(holder));
        let contract = code_at_b.contains(holder);
        if contract {
            say(&format!(
                "F-10.4 0x{} holds {amount} µJTM at block {b} and is a CONTRACT (its code is not empty): its leaf is kept; \
                 see that it can use what claimMany sends it",
                hex::encode(holder)
            ));
            contracts.push(hex0x(holder));
        }
        out.push(Leaf { holder: *holder, amount: amount.to_string(), proof: proof.iter().map(|p| hex0x(p)).collect(), contract });
    }
    let request = SnapshotRootRequest {
        bridge: hex0x(&w.bridge),
        chain_id: w.chain_id,
        root,
        base_block: b,
        total: s.total.to_string(),
        next_burn_index: s.next_burn_index,
        paused_until: s.paused_until,
        deadline: s.deadline,
    };
    Ok(SnapshotFile {
        digest: crate::snapshot::root_snapshot_digest(w.chain_id, &w.bridge, &s),
        request,
        minter: w.minter,
        old_wjtm: w.old_wjtm,
        old_bridge: w.old_bridge,
        base_block_time: at.time,
        endpoints: eps.iter().map(|e| e.name.clone()).collect(),
        set_aside,
        leaves: out,
        contract_holders: contracts,
        signatures: Vec::new(),
    })
}

/// N-03: the code reads of `build`, in JSON-RPC batches of this many `eth_getCode` by default (the lead, 19/12:
/// https://sepolia.base.org answered 25 calls of a batch of 100, V174SEP2/batch-check.txt); `--code-batch` sets another
/// size, up to [`CODE_BATCH_MAX`].
pub const CODE_BATCH: usize = 25;
/// The largest batch `--code-batch` takes.
pub const CODE_BATCH_MAX: usize = 100;

/// F-10.4, N-03: the `holders` whose code at block `b` is not empty on an endpoint, read in JSON-RPC batches of `batch`
/// calls on each endpoint: at most ⌈holders / batch⌉ requests an endpoint, whatever the number of holders. A batch an endpoint refuses (or answers in part) is not asked again call by call (that is one request a
/// holder again): another endpoint's answer is enough; a batch no endpoint answered stops the build, each endpoint's
/// reason said.
pub fn contracts_at(endpoints: &[(&str, &dyn BaseRpc)], holders: &[[u8; 20]], b: u64, batch: usize) -> anyhow::Result<std::collections::BTreeSet<[u8; 20]>> {
    anyhow::ensure!((1..=CODE_BATCH_MAX).contains(&batch), "a code batch of {batch} calls: 1 to {CODE_BATCH_MAX}");
    let mut out = std::collections::BTreeSet::new();
    let tag = format!("0x{b:x}");
    for chunk in holders.chunks(batch) {
        let calls: Vec<(&str, serde_json::Value)> = chunk.iter().map(|h| ("eth_getCode", json!([hex0x(h), tag]))).collect();
        let mut answered = false;
        let mut why = Vec::new();
        for (name, rpc) in endpoints {
            match rpc.rpc_batch(&calls) {
                Ok(codes) if codes.len() == chunk.len() => {
                    answered = true;
                    for (h, code) in chunk.iter().zip(&codes) {
                        if code.as_str().is_some_and(|c| !c.trim_start_matches("0x").is_empty()) {
                            out.insert(*h);
                        }
                    }
                }
                Ok(codes) => why.push(format!("{name}: {} answers to a batch of {}", codes.len(), chunk.len())),
                Err(e) => why.push(format!("{name}: {e:#}")),
            }
        }
        anyhow::ensure!(
            answered,
            "the code of {} holders from 0x{} at block {b}: no endpoint answered their batch ({})",
            chunk.len(),
            hex::encode(chunk[0]),
            why.join("; ")
        );
    }
    Ok(out)
}

/// `collect` (see the module): asks co-signer `i` (`names[i]`, expected to sign as `signers[i]`) with `ask(i)`, round
/// after round, until `quorum` signatures of distinct expected signers over the file's digest are held; written into
/// `f` (by signer ascending). NOT_READY, or a co-signer that does not answer: asked again after `wait` (15 s, doubled,
/// at most 300 s) up to [`COLLECT_DEADLINE_MARGIN_SECS`] before the deadline (`now()`); MISMATCH: stopped at once (the
/// field said); EXPIRED (that co-signer's clock says the deadline is near, the audit U-06) or a signature that is not
/// its signer's over the digest: that co-signer set aside. The team lead (19/12):
/// `bridge_signers` and `quorum` are the new bridge's `signers()` and `QUORUM()` at B ([`bridge_signers_at`]): a
/// co-signer whose key is not one of them, or fewer co-signers than `quorum`, stops the collection before anyone is
/// asked.
#[allow(clippy::too_many_arguments)]
pub fn collect(
    f: &mut SnapshotFile,
    names: &[String],
    signers: &[[u8; 20]],
    bridge_signers: &[[u8; 20]],
    quorum: usize,
    ask: &mut dyn FnMut(usize) -> anyhow::Result<Response>,
    wait: &mut dyn FnMut(Duration),
    now: &dyn Fn() -> u64,
    say: &mut dyn FnMut(&str),
) -> anyhow::Result<()> {
    f.snapshot()?;
    anyhow::ensure!(names.len() == signers.len(), "{} co-signer names for {} signers", names.len(), signers.len());
    let mut distinct = signers.to_vec();
    distinct.sort();
    distinct.dedup();
    anyhow::ensure!(distinct.len() == signers.len(), "a signer is listed twice: {quorum} DISTINCT signers are needed");
    // only signatures of the bridge's signers count: each held one recovers to its co-signer's key (quorum::checked),
    // and every co-signer's key is one of the bridge's signers at B
    for (name, signer) in names.iter().zip(signers) {
        anyhow::ensure!(
            bridge_signers.contains(signer),
            "co-signer {name} signs as 0x{}, not a signer of the bridge {} at block {} (signers(): {}): collection stopped before anyone was asked",
            hex::encode(signer),
            f.request.bridge,
            f.request.base_block,
            bridge_signers.iter().map(|a| hex0x(a)).collect::<Vec<_>>().join(", ")
        );
    }
    anyhow::ensure!(
        signers.len() >= quorum,
        "{} co-signers listed for the bridge's QUORUM() of {quorum}: collection stopped before anyone was asked",
        signers.len()
    );
    let digest = f.digest;
    let stop_at = f.request.deadline.saturating_sub(COLLECT_DEADLINE_MARGIN_SECS);
    let mut held: BTreeMap<[u8; 20], Vec<u8>> = BTreeMap::new();
    let mut aside = vec![false; signers.len()];
    let mut last = vec![String::new(); signers.len()];
    let mut backoff = COLLECT_BACKOFF_START_SECS;
    loop {
        for (i, signer) in signers.iter().enumerate() {
            if held.len() >= quorum {
                break;
            }
            if held.contains_key(signer) || aside[i] {
                continue;
            }
            let answer = match ask(i) {
                Ok(a) => a,
                Err(e) => {
                    last[i] = format!("{}: {e:#}", names[i]);
                    say(&format!("{} (asked again)", last[i]));
                    continue;
                }
            };
            match &answer.refusal {
                Some(r) if r.starts_with("MISMATCH") => {
                    anyhow::bail!("{} refused: {r}: the request is not what its Base says at block {}: collection stopped", names[i], f.request.base_block)
                }
                // the audit U-06 (the lead, 20/12): read on that co-signer's clock: it alone is set aside
                Some(r) if r.starts_with("EXPIRED") => {
                    last[i] = format!("{} refused: {r}", names[i]);
                    say(&format!("{}: set aside", last[i]));
                    aside[i] = true;
                    continue;
                }
                Some(r) => {
                    last[i] = format!("{} refused: {r}", names[i]);
                    say(&format!("{} (asked again)", last[i]));
                    continue;
                }
                None => {}
            }
            match crate::quorum::checked(&names[i], signer, &digest, &answer) {
                Ok(sig) => {
                    say(&format!("{} signed (0x{})", names[i], hex::encode(signer)));
                    held.insert(*signer, sig);
                }
                Err(why) => {
                    say(&format!("{why}: {} set aside", names[i]));
                    last[i] = why;
                    aside[i] = true;
                }
            }
        }
        if held.len() >= quorum {
            f.signatures = held.into_iter().map(|(signer, sig)| CoSignature { signer, signature: hex0x(&sig) }).collect();
            return Ok(());
        }
        let missing = format!("{} signature(s) of {quorum}: {}", held.len(), last.iter().filter(|l| !l.is_empty()).cloned().collect::<Vec<_>>().join("; "));
        let open = (0..signers.len()).filter(|i| !aside[*i] && !held.contains_key(&signers[*i])).count();
        anyhow::ensure!(held.len() + open >= quorum, "{missing}: not enough co-signers left to ask");
        anyhow::ensure!(
            now().saturating_add(backoff) <= stop_at,
            "{missing}: the deadline {} is near (no co-signer is asked later than {COLLECT_DEADLINE_MARGIN_SECS} s before it)",
            f.request.deadline
        );
        wait(Duration::from_secs(backoff));
        backoff = (backoff * 2).min(COLLECT_BACKOFF_MAX_SECS);
    }
}

/// The new bridge's co-signers at B (the team lead, 19/12): its `signers()` (JetsamBridge.sol:637, the five,
/// ascending) and its `QUORUM()` (JetsamBridge.sol:304, the distinct listed co-signatures needed; the minter's
/// `_checkQuorum` asks it, SnapshotMinter.sol:215), by eth_call at block `b`. A quorum that is not 1 to 5: an error.
pub fn bridge_signers_at(rpc: &dyn BaseRpc, bridge: &[u8; 20], b: u64) -> anyhow::Result<(Vec<[u8; 20]>, usize)> {
    use crate::cosign::SIGNERS;
    let call = |signature: &str| -> anyhow::Result<Vec<u8>> {
        let v = rpc.rpc("eth_call", json!([{"to": hex0x(bridge), "data": hex0x(&crate::l1::selector(signature))}, format!("0x{b:x}")]))?;
        hex::decode(v.as_str().unwrap_or_default().trim_start_matches("0x")).map_err(|e| anyhow::anyhow!("{signature} of the bridge {} at block {b}: {e}", hex0x(bridge)))
    };
    let raw = call("signers()")?;
    anyhow::ensure!(raw.len() == 32 * SIGNERS, "signers() of the bridge {} at block {b} answered {} bytes, not {}", hex0x(bridge), raw.len(), 32 * SIGNERS);
    let signers = raw.chunks(32).map(|w| w[12..].try_into().expect("20 bytes")).collect();
    let q = call("QUORUM()")?;
    anyhow::ensure!(
        q.len() == 32 && q[..31].iter().all(|x| *x == 0) && (1..=SIGNERS).contains(&usize::from(q[31])),
        "QUORUM() of the bridge {} at block {b} answered {}: not 1 to {SIGNERS}",
        hex0x(bridge),
        hex0x(&q)
    );
    Ok((signers, usize::from(q[31])))
}

/// F-04 (the team lead, 19/12): [`bridge_signers_at`] read on every endpoint (each one's name and its RPC), as Base is
/// read everywhere else: one on another chain than `chain_id` stops the reading; one that does not answer is set
/// aside; two at least must answer ([`crate::snapshot::read_through`]) and all those that answer must agree (signers
/// and quorum), else the reading stops, the two endpoints named.
pub fn bridge_signers_agreed(endpoints: &[(String, &dyn BaseRpc)], chain_id: u64, bridge: &[u8; 20], b: u64) -> anyhow::Result<(Vec<[u8; 20]>, usize)> {
    let mut readings = Vec::with_capacity(endpoints.len());
    for (name, rpc) in endpoints {
        let reading = match rpc.rpc("eth_chainId", json!([])).and_then(|v| crate::l1::hex_u64(&v)) {
            Err(e) => Err(format!("{e:#}")),
            Ok(c) => {
                anyhow::ensure!(c == chain_id, "Base endpoint {name} is chain {c}, not the file's request chain {chain_id}");
                bridge_signers_at(*rpc, bridge, b).map_err(|e| format!("{e:#}"))
            }
        };
        readings.push((name.clone(), reading));
    }
    let (mut read, _) =
        crate::snapshot::read_through(readings, b).map_err(|r| anyhow::anyhow!("the bridge {}'s signers() and QUORUM() at block {b}: {}", hex0x(bridge), r.code()))?;
    for (name, r) in &read[1..] {
        anyhow::ensure!(
            *r == read[0].1,
            "the Base endpoints {} and {name} disagree on the bridge {}'s signers() or QUORUM() at block {b} (F-04): stopped",
            read[0].0,
            hex0x(bridge)
        );
    }
    Ok(read.swap_remove(0).1)
}

/// N-13: the new bridge's minter, its `snapshotter()` (an immutable: the minter it created), by eth_call at block `b`.
pub fn bridge_snapshotter_at(rpc: &dyn BaseRpc, bridge: &[u8; 20], b: u64) -> anyhow::Result<[u8; 20]> {
    let v = rpc.rpc("eth_call", json!([{"to": hex0x(bridge), "data": hex0x(&crate::l1::selector("snapshotter()"))}, format!("0x{b:x}")]))?;
    let w = hex::decode(v.as_str().unwrap_or_default().trim_start_matches("0x")).map_err(|e| anyhow::anyhow!("snapshotter() of the bridge {} at block {b}: {e}", hex0x(bridge)))?;
    anyhow::ensure!(w.len() == 32 && w[..12] == [0u8; 12], "snapshotter() of the bridge {} at block {b} answered {}: not an address", hex0x(bridge), hex0x(&w));
    Ok(w[12..].try_into().expect("20 bytes"))
}

/// N-13 (the lead's decision): [`bridge_snapshotter_at`] read on every endpoint as [`bridge_signers_agreed`] reads: one
/// on another chain than `chain_id` stops the reading; one that does not answer is set aside; two at least must answer
/// and all those that answer must agree, else the reading stops, the two endpoints named.
pub fn bridge_snapshotter_agreed(endpoints: &[(String, &dyn BaseRpc)], chain_id: u64, bridge: &[u8; 20], b: u64) -> anyhow::Result<[u8; 20]> {
    let mut readings = Vec::with_capacity(endpoints.len());
    for (name, rpc) in endpoints {
        let reading = match rpc.rpc("eth_chainId", json!([])).and_then(|v| crate::l1::hex_u64(&v)) {
            Err(e) => Err(format!("{e:#}")),
            Ok(c) => {
                anyhow::ensure!(c == chain_id, "Base endpoint {name} is chain {c}, not the file's request chain {chain_id}");
                bridge_snapshotter_at(*rpc, bridge, b).map_err(|e| format!("{e:#}"))
            }
        };
        readings.push((name.clone(), reading));
    }
    let (mut read, _) =
        crate::snapshot::read_through(readings, b).map_err(|r| anyhow::anyhow!("the bridge {}'s snapshotter() at block {b}: {}", hex0x(bridge), r.code()))?;
    for (name, m) in &read[1..] {
        anyhow::ensure!(
            *m == read[0].1,
            "the Base endpoints {} and {name} disagree on the bridge {}'s snapshotter() at block {b} ({} and {}, F-04): stopped",
            read[0].0,
            hex0x(bridge),
            hex0x(&read[0].1),
            hex0x(m)
        );
    }
    Ok(read.swap_remove(0).1)
}

/// `depositRoot`'s call data: the snapshot `s` and the co-signatures `sigs` (65 bytes each, by signer ascending).
pub fn deposit_root_call(s: &RootSnapshot, sigs: &[Vec<u8>]) -> Vec<u8> {
    use crate::checkpoint::w64;
    use crate::l1::Arg;
    crate::l1::encode_call(
        DEPOSIT_ROOT_SIGNATURE,
        &[
            Arg::Words(vec![s.root, w64(s.base_block), word_of(s.total), w64(s.next_burn_index), w64(s.paused_until), w64(s.deadline)]),
            Arg::BytesList(sigs),
        ],
    )
}

/// The file's `depositRoot` call data, its signatures checked first: `quorum` (the new bridge's `QUORUM()` at B, as
/// collect reads it) to five, each its signer's over the file's digest, by signer strictly ascending (the contract's
/// rule).
pub fn deposit_calldata(f: &SnapshotFile, quorum: usize, now: u64) -> anyhow::Result<Vec<u8>> {
    let s = f.snapshot()?;
    // the lead (20/12): no call data depositRoot would revert (SnapshotExpired after the deadline)
    anyhow::ensure!(
        crate::snapshot::deadline_open(s.deadline, now),
        "the deadline {} is passed or less than {} s away (now {now}): nothing to sign or send",
        s.deadline,
        crate::snapshot::DEADLINE_MARGIN_SECS
    );
    anyhow::ensure!(
        f.signatures.len() >= quorum && f.signatures.len() <= crate::cosign::SIGNERS,
        "{} signature(s) in the file: the bridge's QUORUM() of {quorum} at block {} to {} are needed (jg-snapshot collect)",
        f.signatures.len(),
        f.request.base_block,
        crate::cosign::SIGNERS
    );
    anyhow::ensure!(f.signatures.windows(2).all(|p| p[0].signer < p[1].signer), "the signatures are not by signer strictly ascending");
    let mut sigs = Vec::with_capacity(f.signatures.len());
    for c in &f.signatures {
        let sig: [u8; 65] = hex::decode(c.signature.trim_start_matches("0x"))?
            .try_into()
            .map_err(|_| anyhow::anyhow!("the signature of 0x{}: not 65 bytes", hex::encode(c.signer)))?;
        let by = crate::cosign::signer_of(&f.digest, &sig)?;
        anyhow::ensure!(by == c.signer, "the signature listed for 0x{} is 0x{}'s", hex::encode(c.signer), hex::encode(by));
        sigs.push(sig.to_vec());
    }
    Ok(deposit_root_call(&s, &sigs))
}

/// `eth_call` of `data` to `to` on Base (the latest block): it would pass, or why not (a revert of the minter named
/// by its error).
pub fn simulate(rpc: &dyn BaseRpc, to: &[u8; 20], data: &[u8]) -> Result<(), String> {
    match rpc.rpc("eth_call", json!([{"to": hex0x(to), "data": hex0x(data)}, "latest"])) {
        Ok(_) => Ok(()),
        Err(e) => {
            let text = format!("{e:#}");
            let named = text
                .split("(data 0x")
                .nth(1)
                .and_then(|d| d.get(..8))
                .and_then(|sel| MINTER_ERRORS.iter().find(|n| hex::encode(crate::l1::selector(&format!("{n}()"))) == sel.to_ascii_lowercase()));
            Err(match named {
                Some(n) => format!("{text}: {n}()"),
                None => text,
            })
        }
    }
}

/// One holder's claim: its address, its amount (µJTM), its proof.
pub type ClaimEntry = ([u8; 20], u128, Vec<[u8; 32]>);

/// `claimMany`'s call data for `entries`.
pub fn claim_many_call(entries: &[ClaimEntry]) -> Vec<u8> {
    use crate::l1::Arg;
    let holders: Vec<[u8; 32]> = entries.iter().map(|(h, _, _)| address_word(h)).collect();
    let amounts: Vec<[u8; 32]> = entries.iter().map(|(_, a, _)| word_of(*a)).collect();
    let proofs: Vec<Vec<[u8; 32]>> = entries.iter().map(|(_, _, p)| p.clone()).collect();
    crate::l1::encode_call(CLAIM_MANY_SIGNATURE, &[Arg::WordList(&holders), Arg::WordList(&amounts), Arg::WordLists(&proofs)])
}

/// One `claimMany` of a batch of holders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimBatch {
    pub holders: Vec<[u8; 20]>,
    pub data: Vec<u8>,
}

/// `claim`'s batches: the file's holders not claimed yet (`claimed(holder)` read on Base), `batch` at most a call; and
/// the holders already claimed (skipped).
pub fn claim_batches(f: &SnapshotFile, rpc: &dyn BaseRpc, batch: usize) -> anyhow::Result<(Vec<ClaimBatch>, Vec<[u8; 20]>)> {
    let mut todo = Vec::new();
    let mut skipped = Vec::new();
    for l in &f.leaves {
        let mut data = crate::l1::selector(CLAIMED_SIGNATURE).to_vec();
        data.extend_from_slice(&address_word(&l.holder));
        let v = rpc.rpc("eth_call", json!([{"to": hex0x(&f.minter), "data": hex0x(&data)}, "latest"]))?;
        let word = crate::parse32(v.as_str().unwrap_or_default()).map_err(|e| anyhow::anyhow!("claimed(0x{}): {e:#}", hex::encode(l.holder)))?;
        if word != [0u8; 32] {
            skipped.push(l.holder);
            continue;
        }
        let amount: u128 = l.amount.parse().map_err(|_| anyhow::anyhow!("the amount of 0x{}: not a decimal amount", hex::encode(l.holder)))?;
        let proof = l.proof.iter().map(|p| crate::parse32(p)).collect::<anyhow::Result<Vec<_>>>()?;
        todo.push((l.holder, amount, proof));
    }
    let batches = todo
        .chunks(batch.max(1))
        .map(|c| ClaimBatch { holders: c.iter().map(|(h, _, _)| *h).collect(), data: claim_many_call(c) })
        .collect();
    Ok((batches, skipped))
}

/// `--send` (`send`) sends, on Base mainnet only with `--mainnet` as well (`mainnet`); without `--send`, a dry run
/// (false). Checked before any key or endpoint is read.
pub fn may_send(chain_id: u64, send: bool, mainnet: bool) -> anyhow::Result<bool> {
    if !send {
        return Ok(false);
    }
    anyhow::ensure!(
        chain_id != BASE_MAINNET || mainnet,
        "--send on Base mainnet (chain {BASE_MAINNET}) needs --mainnet as well: nothing read, nothing signed, nothing sent"
    );
    Ok(true)
}

// ---------------------------------------------------------------- the command line

/// `jg-snapshot.toml`: the co-signers (`[[quorum.cosigners]]`, as `relay.toml`'s) and the sending key (`[signer]`, as
/// `jg-relay`'s and `jg-fill`'s).
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolConfig {
    #[serde(default)]
    pub quorum: Option<crate::quorum::QuorumConfig>,
    #[serde(default)]
    pub signer: Option<crate::l1tx::SignerConfig>,
}

pub const USAGE: &str = "jg-snapshot build --base <url> --base <url> [--base <url>…, each on another host] --old-wjtm <0x…> --old-bridge <0x…> \
     --minter <0x…> --bridge <0x…> --from-block <n> --block <B> --out <file> [--chain-id <id>, this build's Base] \
     [--deadline <unix time>] [--code-batch <n>, 25: eth_getCode calls a JSON-RPC batch, at most 100] \
     [--log-window <n>, 10000: blocks of the first eth_getLogs, 100 to 10000] \
     [--scan-state <dir>, each endpoint's scan of the old wJTM's logs kept there (0700, a file 0600 an endpoint, finalized \
     blocks only): a later run reads again the 1000 blocks before it and the blocks after; the bulk can be read days \
     before the pause by a run with a --block already final (that run's file may be refused: its scan is kept all the same)]\n\
     jg-snapshot prescan --base <url> --base <url> [--base <url>…, each on another host] --old-wjtm <0x…> --old-bridge <0x…> \
     --minter <0x…> --bridge <0x…> --from-block <n> --scan-state <dir> [--chain-id <id>] [--log-window <n>] [--until-block <U>, below each endpoint's finalized block: read up to U, bound to U] [--parallel <N>, 1 to 16: N windows at once, each on its own Tor circuit]: build's scan \
     of the old wJTM's logs read up to each endpoint's finalized block into <dir> (eth_chainId, the finalized block and \
     eth_getLogs only: the minter and the bridge need not be deployed yet), for the build at B to resume, then the kept \
     scans compared on the blocks they all read (an error if they differ); never run while a build on the same <dir> runs; \
     [--compare-only]: that comparison alone, nothing read from the endpoints\n\
     jg-snapshot collect --snapshot <file> --config <jg-snapshot.toml> --base <url> --base <url> [--base <url>…, each on another host]\n\
     jg-snapshot deposit --snapshot <file> --base <url> --base <url> [--base <url>…, each on another host] [--send [--mainnet] \
     --config <jg-snapshot.toml> --state-dir <dir>]\n\
     jg-snapshot claim --snapshot <file> --base <url> --base <url> [--base <url>…, each on another host; each serves the state at the \
     file's block B] [--batch <n>, 50] [--send [--mainnet] --config <jg-snapshot.toml> --state-dir <dir>]\n\
     every command: [--egress onion|clearnet, onion] [--tor-socks <ip:port>, 127.0.0.1:9050]";

struct Args<'a>(&'a [String]);

/// `--log-window <n>`: the blocks of build's first `eth_getLogs`, [`crate::snapshot::LOGS_WINDOW_FLOOR`] to
/// [`BUILD_WINDOW`]; absent: [`BUILD_WINDOW`].
fn log_window(a: &Args) -> anyhow::Result<u64> {
    let floor = crate::snapshot::LOGS_WINDOW_FLOOR;
    match a.value("--log-window") {
        None => Ok(BUILD_WINDOW),
        Some(n) => match n.parse::<u64>() {
            Ok(n) if (floor..=BUILD_WINDOW).contains(&n) => Ok(n),
            _ => anyhow::bail!("--log-window {n}: the blocks of one eth_getLogs, {floor} to {BUILD_WINDOW}"),
        },
    }
}

/// `--code-batch <n>`: 1 to [`CODE_BATCH_MAX`]; absent: [`CODE_BATCH`].
fn code_batch(a: &Args) -> anyhow::Result<usize> {
    match a.value("--code-batch") {
        None => Ok(CODE_BATCH),
        Some(n) => match n.parse::<usize>() {
            Ok(n) if (1..=CODE_BATCH_MAX).contains(&n) => Ok(n),
            _ => anyhow::bail!("--code-batch {n}: a number of eth_getCode calls a batch, 1 to {CODE_BATCH_MAX}"),
        },
    }
}

impl Args<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0.iter().position(|a| a == name).and_then(|i| self.0.get(i + 1)).cloned()
    }
    fn values(&self, name: &str) -> Vec<String> {
        self.0.iter().zip(self.0.iter().skip(1)).filter(|(a, _)| *a == name).map(|(_, v)| v.clone()).collect()
    }
    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }
    fn need(&self, name: &str) -> anyhow::Result<String> {
        self.value(name).ok_or_else(|| anyhow::anyhow!("{name} is missing\n{USAGE}"))
    }
    fn address(&self, name: &str) -> anyhow::Result<[u8; 20]> {
        crate::fill::parse20(&self.need(name)?).map_err(|e| anyhow::anyhow!("{name}: {e:#}"))
    }
    fn number(&self, name: &str) -> anyhow::Result<u64> {
        self.need(name)?.parse().map_err(|_| anyhow::anyhow!("{name}: not a number"))
    }
}

fn say(line: &str) {
    println!("{} jg-snapshot {line}", crate::now_unix());
}

fn read_file(path: &str) -> anyhow::Result<SnapshotFile> {
    let bytes = std::fs::read(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| anyhow::anyhow!("{path}: {e}"))
}

fn read_config(path: &str) -> anyhow::Result<ToolConfig> {
    let text = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    toml::from_str(&text).map_err(|e| anyhow::anyhow!("{path}: {e}"))
}

/// Base, from several `--base` asked in turn, each one used only once it said `chain_id`.
fn base_of(a: &Args, egress: crate::rpc::Egress, chain_id: u64) -> anyhow::Result<crate::l1::L1> {
    let base = crate::l1::L1::via_any(&a.values("--base"), egress).ok_or_else(|| anyhow::anyhow!("--base is missing\n{USAGE}"))?.with_chain(chain_id);
    let said = crate::l1::hex_u64(&base.rpc("eth_chainId", json!([]))?)?;
    anyhow::ensure!(said == chain_id, "--base is chain {said}, not the file's request chain {chain_id}");
    Ok(base)
}

/// The new bridge's `signers()` and `QUORUM()` at the file's B, read on every `--base` ([`bridge_signers_agreed`]).
fn bridge_signers_on(a: &Args, egress: crate::rpc::Egress, f: &SnapshotFile) -> anyhow::Result<(Vec<[u8; 20]>, usize)> {
    let urls = a.values("--base");
    let bases: Vec<crate::l1::L1> = urls.iter().map(|u| crate::l1::L1::via(u, egress)).collect();
    let named: Vec<(String, &dyn BaseRpc)> = urls.iter().zip(&bases).map(|(u, b)| (u.clone(), b as &dyn BaseRpc)).collect();
    bridge_signers_agreed(&named, f.request.chain_id, &crate::fill::parse20(&f.request.bridge)?, f.request.base_block)
}

/// N-13: the file's minter is the new bridge's `snapshotter()` at the file's B, read on every `--base`
/// ([`bridge_snapshotter_agreed`]); else deposit and claim stop before any simulation or send.
fn minter_checked(a: &Args, egress: crate::rpc::Egress, f: &SnapshotFile) -> anyhow::Result<()> {
    let urls = a.values("--base");
    let bases: Vec<crate::l1::L1> = urls.iter().map(|u| crate::l1::L1::via(u, egress)).collect();
    let named: Vec<(String, &dyn BaseRpc)> = urls.iter().zip(&bases).map(|(u, b)| (u.clone(), b as &dyn BaseRpc)).collect();
    let snapshotter = bridge_snapshotter_agreed(&named, f.request.chain_id, &crate::fill::parse20(&f.request.bridge)?, f.request.base_block)?;
    anyhow::ensure!(
        snapshotter == f.minter,
        "the file's minter {} is not the bridge {}'s snapshotter() {} at block {}: stopped, nothing simulated, nothing sent",
        hex0x(&f.minter),
        f.request.bridge,
        hex0x(&snapshotter),
        f.request.base_block
    );
    say(&format!("the bridge {}'s snapshotter() at block {}: {}, the file's minter", f.request.bridge, f.request.base_block, hex0x(&snapshotter)));
    Ok(())
}

/// The sending key of `[signer]` (the robots' signer: its write-ahead in `--state-dir`).
fn signer_of(a: &Args, chain_id: u64) -> anyhow::Result<crate::l1tx::L1Tx> {
    let cfg = read_config(&a.need("--config")?)?;
    let signer = cfg.signer.ok_or_else(|| anyhow::anyhow!("--send needs [signer] in --config"))?;
    let dir = std::path::PathBuf::from(a.need("--state-dir")?);
    let profile = crate::Profile::of(&crate::config::robot_domain());
    crate::private_state_dir(&dir, profile.strict())?;
    signer.open(profile, chain_id, None, &dir)
}

/// `jg-snapshot <command> …` (see the module). The binary hardens the process first when `--send` is given.
pub fn cli(args: &[String]) -> anyhow::Result<()> {
    let a = Args(args);
    let command = args.first().map(String::as_str).unwrap_or_default();
    // the file and `--send` first: a send on Base mainnet without --mainnet is refused before anything else is read
    let file = match command {
        "collect" | "deposit" | "claim" => Some(read_file(&a.need("--snapshot")?)?),
        "build" | "prescan" => None,
        _ => anyhow::bail!("{USAGE}"),
    };
    let send = match &file {
        Some(f) if command != "collect" => may_send(f.request.chain_id, a.has("--send"), a.has("--mainnet"))?,
        _ => false,
    };
    let config = match command {
        "collect" => Some(read_config(&a.need("--config")?)?),
        _ => None,
    };
    let cosigners = config.and_then(|c| c.quorum);
    // AN-1: every source through the robots' egress, checked before any socket (Base and the co-signers on the network)
    let mut sources: Vec<(String, &str)> = a.0.iter().zip(a.0.iter().skip(1)).filter(|(f, _)| *f == "--base").map(|(f, u)| (f.clone(), u.as_str())).collect();
    if let Some(q) = &cosigners {
        sources.extend(
            q.cosigners
                .iter()
                .filter(|c| crate::quorum::manual_dir(&c.url).is_none())
                .map(|c| (format!("[[quorum.cosigners]] {}", c.name), c.url.as_str())),
        );
    }
    let egress = crate::config::robot_egress(args, sources)?;
    // T-07 (third Fable review): collect, deposit and claim take their --base endpoints as build does (F-04, fast-run's
    // rule): two at least, none twice, none on the host of another, none on another chain than the file's request
    if let Some(f) = &file {
        crate::fast_run::check_base_rpcs(
            &a.values("--base"),
            &|u: &str| crate::l1::hex_u64(&crate::l1::L1::via(u, egress).rpc("eth_chainId", json!([]))?),
            f.request.chain_id,
        )
        .map_err(|e| anyhow::anyhow!("--base (checked as fast-run's): {e:#}"))?;
    }
    match (command, file) {
        ("prescan", _) => {
            let state = a.need("--scan-state")?;
            let chain_id = match a.value("--chain-id") {
                Some(c) => c.parse().map_err(|_| anyhow::anyhow!("--chain-id: not a number"))?,
                None => jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.effective_at(u64::MAX).base_return.fast.base_chain_id,
            };
            let w = Wanted {
                chain_id,
                old_wjtm: a.address("--old-wjtm")?,
                old_bridge: a.address("--old-bridge")?,
                minter: a.address("--minter")?,
                bridge: a.address("--bridge")?,
                from_block: a.number("--from-block")?,
                block: 0,
                deadline: None,
                code_batch: CODE_BATCH,
                log_window: log_window(&a)?,
                scan_state: Some(std::path::PathBuf::from(state)),
                now: None,
                pause: None,
                parallel: match a.value("--parallel") {
                    None => 1,
                    Some(n) => {
                        let n: usize = n.parse().map_err(|_| anyhow::anyhow!("--parallel: not a number"))?;
                        anyhow::ensure!((1..=PARALLEL_MAX).contains(&n), "--parallel {n}: 1 to {PARALLEL_MAX}");
                        n
                    }
                },
                until_block: a.value("--until-block").map(|u| u.parse()).transpose().map_err(|_| anyhow::anyhow!("--until-block: not a number"))?,
            };
            let urls = a.values("--base");
            // the audit U-03 (the lead, 20/12): --compare-only compares the kept scans, nothing read from the endpoints
            if a.has("--compare-only") {
                anyhow::ensure!(urls.len() >= 2, "--compare-only: two --base at least");
                let (lo, hi, n) = compare_states(w.scan_state.as_deref().expect("--scan-state given"), &urls, &w)?;
                say(&format!("COMPARED: the endpoints' kept scans agree on blocks {lo}..={hi}: the same logs, {n} Transfer (nothing read from the endpoints)"));
                return Ok(());
            }
            // F-04: the same endpoints as the build at B will read (the state is bound to each URL as given)
            crate::fast_run::check_base_rpcs(&urls, &|u: &str| crate::l1::hex_u64(&crate::l1::L1::via(u, egress).rpc("eth_chainId", json!([]))?), chain_id)
                .map_err(|e| anyhow::anyhow!("--base (checked as fast-run's): {e:#}"))?;
            let bases: Vec<crate::l1::L1> = urls.iter().map(|u| crate::l1::L1::via(u, egress)).collect();
            let named: Vec<(String, &(dyn BaseRpc + Sync))> = urls.iter().zip(&bases).map(|(u, b)| (u.clone(), b as &(dyn BaseRpc + Sync))).collect();
            let read = prescan(&named, &w, PRESCAN_PAUSE, &|l: &str| say(l))?;
            say(&format!("PRESCAN DONE: each endpoint read up to its finalized block ({read:?}); run it again to read the blocks since"));
            Ok(())
        }
        ("build", _) => {
            let out = a.need("--out")?;
            let chain_id = match a.value("--chain-id") {
                Some(c) => c.parse().map_err(|_| anyhow::anyhow!("--chain-id: not a number"))?,
                None => jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.effective_at(u64::MAX).base_return.fast.base_chain_id,
            };
            let w = Wanted {
                chain_id,
                old_wjtm: a.address("--old-wjtm")?,
                old_bridge: a.address("--old-bridge")?,
                minter: a.address("--minter")?,
                bridge: a.address("--bridge")?,
                from_block: a.number("--from-block")?,
                block: a.number("--block")?,
                deadline: a.value("--deadline").map(|d| d.parse()).transpose().map_err(|_| anyhow::anyhow!("--deadline: not a number"))?,
                code_batch: code_batch(&a)?,
                log_window: log_window(&a)?,
                scan_state: a.value("--scan-state").map(std::path::PathBuf::from),
                until_block: None,
                now: None,
                pause: None,
                parallel: 1,
            };
            let urls = a.values("--base");
            // F-04 (the team lead, 19/12): the --base endpoints checked as fast-run's (FR-7, M-7) before any scan: two at
            // least, none twice, none on the host of another, none on another chain
            crate::fast_run::check_base_rpcs(&urls, &|u: &str| crate::l1::hex_u64(&crate::l1::L1::via(u, egress).rpc("eth_chainId", json!([]))?), chain_id)
                .map_err(|e| anyhow::anyhow!("--base (checked as fast-run's): {e:#}"))?;
            let bases: Vec<crate::l1::L1> = urls.iter().map(|u| crate::l1::L1::via(u, egress)).collect();
            let named: Vec<(String, &dyn BaseRpc)> = urls.iter().zip(&bases).map(|(u, b)| (u.clone(), b as &dyn BaseRpc)).collect();
            let f = build(&named, &w, &mut |l| say(l))?;
            let mut file =
                std::fs::OpenOptions::new().write(true).create_new(true).open(&out).map_err(|e| anyhow::anyhow!("--out {out}: {e} (an existing file is never overwritten)"))?;
            std::io::Write::write_all(&mut file, &serde_json::to_vec_pretty(&f)?)?;
            file.sync_all()?;
            say(&format!(
                "WROTE {out}: root 0x{} at Base block {} ({} holders, {} µJTM), digest 0x{}, deadline {}, read from {} (set aside: {})",
                hex::encode(f.request.root),
                f.request.base_block,
                f.leaves.len(),
                f.request.total,
                hex::encode(f.digest),
                f.request.deadline,
                f.endpoints.join(", "),
                if f.set_aside.is_empty() { "none".to_string() } else { f.set_aside.join("; ") }
            ));
            for c in &f.contract_holders {
                say(&format!("F-10.4 contract holder {c} (kept)"));
            }
            Ok(())
        }
        ("collect", Some(mut f)) => {
            let path = a.need("--snapshot")?;
            let q = cosigners.ok_or_else(|| anyhow::anyhow!("collect needs [[quorum.cosigners]] in --config"))?;
            q.check_manual()?;
            let names: Vec<String> = q.cosigners.iter().map(|c| c.name.clone()).collect();
            let signers = q.signers()?;
            // the team lead (19/12): the new bridge's signers() and QUORUM() at B, read on two Base endpoints that agree,
            // before anyone is asked
            let (bridge_signers, quorum) = bridge_signers_on(&a, egress, &f)?;
            say(&format!(
                "the bridge {} at block {}: signers() {}, QUORUM() {quorum}",
                f.request.bridge,
                f.request.base_block,
                bridge_signers.iter().map(|s| hex0x(s)).collect::<Vec<_>>().join(", ")
            ));
            let tokens = q
                .cosigners
                .iter()
                .map(|c| c.token_file.as_deref().map(crate::cosign_net::load_token).transpose().map_err(|e| anyhow::anyhow!("[[quorum.cosigners]] {}: {e:#}", c.name)))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let req = f.request.clone();
            let digest = f.digest;
            collect(
                &mut f,
                &names,
                &signers,
                &bridge_signers,
                quorum,
                &mut |i| match crate::quorum::manual_dir(&q.cosigners[i].url) {
                    Some(dir) => {
                        if crate::quorum::write_manual_request(dir, &digest, &req)? {
                            say(&format!("the cold key: sign {} on epyc1 (jg-relay cosign --manual)", crate::quorum::manual_paths(dir, &digest).0.display()));
                        }
                        crate::quorum::read_manual_signature(dir, &digest)
                    }
                    None => crate::quorum::ask_http(&egress, &q.cosigners[i].url, &req, Duration::from_secs(60), tokens[i].as_deref().map(|t| t.as_str())),
                },
                &mut std::thread::sleep,
                &crate::now_unix,
                &mut |l| say(l),
            )?;
            crate::write_atomic(std::path::Path::new(&path), &serde_json::to_vec_pretty(&f)?)?;
            say(&format!("WROTE {path}: {} signatures ({})", f.signatures.len(), f.signatures.iter().map(|s| hex0x(&s.signer)).collect::<Vec<_>>().join(", ")));
            Ok(())
        }
        ("deposit", Some(f)) => {
            minter_checked(&a, egress, &f)?;
            // the signatures needed: the new bridge's QUORUM() at B, read as collect reads it
            let (_, quorum) = bridge_signers_on(&a, egress, &f)?;
            say(&format!("the bridge {} at block {}: QUORUM() {quorum}", f.request.bridge, f.request.base_block));
            let data = deposit_calldata(&f, quorum, crate::now_unix())?;
            let base = base_of(&a, egress, f.request.chain_id)?;
            say(&format!("depositRoot to the minter 0x{}: call data {}", hex::encode(f.minter), hex0x(&data)));
            let sim = simulate(&base, &f.minter, &data);
            match &sim {
                Ok(()) => say("simulation (eth_call on Base, the latest block): it passes"),
                Err(why) => say(&format!("simulation (eth_call on Base, the latest block): it REVERTS: {why}")),
            }
            if !send {
                say("DRY RUN: nothing signed, nothing sent (--send sends it)");
                return sim.map_err(|why| anyhow::anyhow!("depositRoot would revert: {why}"));
            }
            sim.map_err(|why| anyhow::anyhow!("depositRoot would revert: {why}: not sent"))?;
            let tx = signer_of(&a, f.request.chain_id)?;
            let r = tx.send(&base, &hex0x(&f.minter), &data, "depositRoot")?;
            say(&format!("SENT depositRoot: {} mined in block {}, status {}", r.tx_hash, r.block_number, if r.status { "success" } else { "REVERTED" }));
            anyhow::ensure!(r.status, "depositRoot reverted ({})", r.tx_hash);
            Ok(())
        }
        ("claim", Some(f)) => {
            f.snapshot()?;
            minter_checked(&a, egress, &f)?;
            let base = base_of(&a, egress, f.request.chain_id)?;
            let batch = a.value("--batch").map(|b| b.parse::<usize>()).transpose().map_err(|_| anyhow::anyhow!("--batch: not a number"))?.unwrap_or(CLAIM_BATCH);
            let (batches, skipped) = claim_batches(&f, &base, batch)?;
            say(&format!(
                "{} holders, {} already claimed (skipped), {} to claim in {} call(s)",
                f.leaves.len(),
                skipped.len(),
                f.leaves.len() - skipped.len(),
                batches.len()
            ));
            for h in &skipped {
                say(&format!("already claimed: {}", hex0x(h)));
            }
            for c in &f.contract_holders {
                say(&format!("F-10.4 contract holder {c}: its leaf is claimed as any other"));
            }
            let tx = if send { Some(signer_of(&a, f.request.chain_id)?) } else { None };
            let minted_topic = crate::keccak256(b"SnapshotMinted(address,uint256)");
            let skipped_topic = crate::keccak256(b"ClaimSkipped(address)");
            let topic0 = |l: &serde_json::Value| l["topics"][0].as_str().and_then(|t| crate::parse32(t).ok());
            for (k, b) in batches.iter().enumerate() {
                let sim = simulate(&base, &f.minter, &b.data);
                say(&format!(
                    "claimMany {}/{} ({} holders, from {}): simulation {}",
                    k + 1,
                    batches.len(),
                    b.holders.len(),
                    hex0x(&b.holders[0]),
                    match &sim {
                        Ok(()) => "passes".to_string(),
                        Err(why) => format!("REVERTS: {why}"),
                    }
                ));
                let Some(tx) = &tx else {
                    say(&format!("DRY RUN call data {}", hex0x(&b.data)));
                    continue;
                };
                sim.map_err(|why| anyhow::anyhow!("claimMany {} would revert: {why}: not sent", k + 1))?;
                let r = tx.send(&base, &hex0x(&f.minter), &b.data, &format!("claimMany-{}", k + 1))?;
                anyhow::ensure!(r.status, "claimMany {} reverted ({})", k + 1, r.tx_hash);
                let minted = r.logs.iter().filter(|l| topic0(l) == Some(minted_topic)).count();
                let skipped_logs: Vec<&serde_json::Value> = r.logs.iter().filter(|l| topic0(l) == Some(skipped_topic)).collect();
                say(&format!("SENT claimMany {}: {} mined in block {}: {minted} SnapshotMinted, {} ClaimSkipped", k + 1, r.tx_hash, r.block_number, skipped_logs.len()));
                for l in skipped_logs {
                    say(&format!("ClaimSkipped {}", l["topics"][1].as_str().unwrap_or_default()));
                }
            }
            if !send {
                say("DRY RUN: nothing signed, nothing sent (--send sends them)");
            }
            Ok(())
        }
        _ => anyhow::bail!("{USAGE}"),
    }
}
