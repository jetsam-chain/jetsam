// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4 P2 + F-03 (F02-P2-DESIGN.md §2, §5, §6, §11, §16): the old wJTM's snapshot is the Merkle root of every non-zero
//! holder at one Base block B, co-signed by the bridge's signers (`SnapshotMinter.depositRoot`); no list is signed.
//!
//! * The tree rule (§16, the one jg-snapshot builds too): [`leaf`], [`levels`], [`root_of`], [`proof_of`], [`verify`].
//! * What a co-signer signs: `RootSnapshot(root, B, total, nG, pausedUntilB, deadline)` in the bridge's EIP-712 domain
//!   ([`root_snapshot_digest`], `SnapshotMinter.rootSnapshotDigest`).
//! * Its own reading of Base, from its OWN logs: the old wJTM's `Transfer`, the minter's `GenesisSupplyRecorded`, the
//!   new bridge's `BridgeGenesis`, one `eth_getLogs` a window, never an `eth_call` per address ([`LogScan`],
//!   [`advance`]); one thread per Base endpoint, apart from the one that answers the requests ([`Scanner`]); a few
//!   `eth_call` at B ([`read_at_b`]).
//! * The signing rule over two independent endpoints ([`verdict`]); F-03 for the old bridge's fast lane too, over two
//!   independent endpoints as well ([`no_mint_since_genesis_on`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use serde_json::{json, Value};

use crate::base_capture::BaseRpc;
use crate::cosign::Refusal;
use crate::keccak256;

#[cfg(test)]
#[path = "snapshot_tests.rs"]
mod tests;

/// `ROOT_SNAPSHOT_TYPEHASH` of `SnapshotMinter` (contracts 20c1759).
pub const ROOT_SNAPSHOT_TYPE: &str =
    "RootSnapshot(bytes32 root,uint64 baseBlock,uint256 total,uint64 nextBurnIndex,uint48 pausedUntil,uint64 deadline)";
/// §6 (6): a deadline is signed at most this long after the time of block B (Base time, never this host's clock), so
/// that a set of signatures does not live from one pause to the next.
pub const DEADLINE_MAX_SECS: u64 = 6 * 3600;
/// `Transfer(address,address,uint256)`.
pub const TRANSFER_TOPIC: &str = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef";
/// `GenesisSupplyRecorded(uint256,uint48)` of the minter (`cast keccak`, 18/12).
pub const GENESIS_SUPPLY_RECORDED_TOPIC: &str = "0xf2a8e7433d4fcf14a91405fddb24ddc8309eb3b5edd8ef56e2ffb391404d67fa";
/// `BridgeGenesis(bytes32,uint64,bytes32,uint256)` of the new bridge, emitted by its `initGenesis` (G0).
pub const BRIDGE_GENESIS_TOPIC: &str = "0x864e092a758c7ce6f2470113f1502c49f8eb34976c1aa7ea0bbec6363508b51d";
/// Blocks per `eth_getLogs` of the scan by default (`[cosign] logs_window`).
pub const DEFAULT_LOGS_WINDOW: u64 = 10_000;
/// §6: the window is halved on an error, never below this.
pub const LOGS_WINDOW_FLOOR: u64 = 100;
/// Windows read per pass at most (the pass then reads the minter's `snapshotBurnIndex` again).
pub const WINDOWS_PER_PASS: usize = 50;
/// `pausedUntil` is a `uint48`.
pub const PAUSED_UNTIL_LIMIT: u64 = 1 << 48;

const ZERO: [u8; 20] = [0u8; 20];

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn word_u64(x: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..].copy_from_slice(&x.to_be_bytes());
    w
}

fn word_u128(x: u128) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[16..].copy_from_slice(&x.to_be_bytes());
    w
}

fn hex0x(a: &[u8]) -> String {
    format!("0x{}", hex::encode(a))
}

// ---------------------------------------------------------------- the tree rule (§16)

/// §16.2: `keccak(keccak(abi.encode(holder, amount)))`.
pub fn leaf(holder: &[u8; 20], amount: u128) -> [u8; 32] {
    let mut enc = [0u8; 64];
    enc[12..32].copy_from_slice(holder);
    enc[32..].copy_from_slice(&word_u128(amount));
    keccak256(&keccak256(&enc))
}

#[cfg(test)]
thread_local! {
    /// Tests: the pairs [`pair`] hashed on this thread, to bound what a tree costs.
    pub(crate) static PAIRS_HASHED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// §16.4: the sorted pair, `keccak(min(x, y) ‖ max(x, y))` (words compared big-endian, byte by byte).
pub fn pair(x: &[u8; 32], y: &[u8; 32]) -> [u8; 32] {
    #[cfg(test)]
    PAIRS_HASHED.with(|c| c.set(c.get() + 1));
    let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(lo);
    buf[32..].copy_from_slice(hi);
    keccak256(&buf)
}

/// §16.4: the levels, the leaves first, the root last; the last node of a level of odd length goes up as it is.
pub fn levels(leaves: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    let mut out = vec![leaves.to_vec()];
    while out.last().is_some_and(|l| l.len() > 1) {
        let next = out.last().expect("a level").chunks(2).map(|c| if c.len() == 2 { pair(&c[0], &c[1]) } else { c[0] }).collect();
        out.push(next);
    }
    out
}

/// §16.4-5: the root; none for no leaf, the leaf itself for one.
pub fn root_of(leaves: &[[u8; 32]]) -> Option<[u8; 32]> {
    levels(leaves).last().and_then(|l| l.first().copied())
}

/// §16.6: the proof of leaf `k`, from the bottom up (a promoted node adds nothing).
pub fn proof_of(leaves: &[[u8; 32]], k: usize) -> Vec<[u8; 32]> {
    proof_in(&levels(leaves), k)
}

/// §16.6: the proof of leaf `k` in the levels already hashed.
fn proof_in(levels: &[Vec<[u8; 32]>], k: usize) -> Vec<[u8; 32]> {
    let mut proof = Vec::new();
    let mut k = k;
    for level in levels.iter().filter(|l| l.len() > 1) {
        if let Some(sibling) = level.get(k ^ 1) {
            proof.push(*sibling);
        }
        k >>= 1;
    }
    proof
}

/// §16.6: the proof of every leaf, in the leaves' order, the tree hashed once (n − 1 pairs; `proof_of` a leaf rehashes
/// it: O(n²) for every holder's proof, the lead's decision 19/12).
pub fn proofs_of(leaves: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    let levels = levels(leaves);
    (0..leaves.len()).map(|k| proof_in(&levels, k)).collect()
}

/// §16.6: what `MerkleProof.verifyCalldata` accepts.
pub fn verify(proof: &[[u8; 32]], root: &[u8; 32], leaf: &[u8; 32]) -> bool {
    proof.iter().fold(*leaf, |c, p| pair(&c, p)) == *root
}

/// §16.1-3: the leaves of the balances, by holder address ascending (a `BTreeMap`'s order), non-zero only, never 0x0.
pub fn leaves_of(balances: &BTreeMap<[u8; 20], u128>) -> Vec<[u8; 32]> {
    balances.iter().filter(|(h, a)| **a > 0 && **h != ZERO).map(|(h, a)| leaf(h, *a)).collect()
}

// ---------------------------------------------------------------- what is signed

/// The fields of `depositRoot` a co-signature covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootSnapshot {
    pub root: [u8; 32],
    /// B.
    pub base_block: u64,
    /// The old wJTM's supply at B (µJTM), the sum of the leaves.
    pub total: u128,
    /// N_G: the old bridge's `nextBurnIndex()` at B.
    pub next_burn_index: u64,
    /// The old bridge's `pausedUntil()` at B (a uint48).
    pub paused_until: u64,
    /// Base time.
    pub deadline: u64,
}

/// `rootSnapshotDigest(...)` of the bridge's `SnapshotMinter`, in the bridge's domain (`domainSeparator()`).
pub fn root_snapshot_digest(chain_id: u64, bridge: &[u8; 20], s: &RootSnapshot) -> [u8; 32] {
    let mut st = Vec::with_capacity(7 * 32);
    st.extend_from_slice(&keccak256(ROOT_SNAPSHOT_TYPE.as_bytes()));
    st.extend_from_slice(&s.root);
    st.extend_from_slice(&word_u64(s.base_block));
    st.extend_from_slice(&word_u128(s.total));
    st.extend_from_slice(&word_u64(s.next_burn_index));
    st.extend_from_slice(&word_u64(s.paused_until));
    st.extend_from_slice(&word_u64(s.deadline));
    let mut pre = Vec::with_capacity(2 + 64);
    pre.extend_from_slice(b"\x19\x01");
    pre.extend_from_slice(&crate::cosign::domain_separator(chain_id, bridge));
    pre.extend_from_slice(&keccak256(&st));
    keccak256(&pre)
}

// ---------------------------------------------------------------- the scan of the logs

/// The contracts a scan reads: the old wJTM (`Transfer`, and `totalSupply()` at B), the old bridge (`paused()`,
/// `pausedUntil()`, `nextBurnIndex()` at B), the minter (`GenesisSupplyRecorded`, `snapshotBurnIndex()`), the new
/// bridge (`BridgeGenesis`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watched {
    pub token: [u8; 20],
    pub old_bridge: [u8; 20],
    pub minter: [u8; 20],
    pub bridge: [u8; 20],
}

/// One `Transfer` of the old wJTM (`from` 0x0: a mint; `to` 0x0: a burn).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub block: u64,
    pub index: u64,
    pub from: [u8; 20],
    pub to: [u8; 20],
    pub value: u128,
}

/// One `GenesisSupplyRecorded(supply, pausedUntil)` of the minter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub block: u64,
    pub supply: u128,
    pub paused_until: u64,
}

/// One log the scan keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Transfer(Transfer),
    Record(Record, u64),
    Genesis(u64, u64),
}

impl Event {
    fn key(&self) -> (u64, u64) {
        match self {
            Event::Transfer(t) => (t.block, t.index),
            Event::Record(r, i) => (r.block, *i),
            Event::Genesis(b, i) => (*b, *i),
        }
    }
}

/// A scan of one endpoint: every log read from `from` up to `next − 1`, kept (a pass reads only the blocks after).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogScan {
    pub watched: Watched,
    pub from: u64,
    /// The next block to read: every block of `from..next` is read.
    pub next: u64,
    /// Blocks per `eth_getLogs`: halved on an error, never below [`LOGS_WINDOW_FLOOR`].
    pub window: u64,
    /// In chain order (block, log index).
    pub transfers: Vec<Transfer>,
    pub records: Vec<Record>,
    /// The blocks of the new bridge's `BridgeGenesis`.
    pub genesis: Vec<u64>,
    /// The minter's `snapshotBurnIndex` was found not 0 (the root is deposited): the scan stopped for good.
    pub stopped: bool,
}

fn word_at(data: &[u8], i: usize) -> anyhow::Result<[u8; 32]> {
    data.get(32 * i..32 * i + 32).and_then(|w| w.try_into().ok()).ok_or_else(|| anyhow::anyhow!("{} bytes: no word {i}", data.len()))
}

fn amount_of(w: &[u8; 32]) -> anyhow::Result<u128> {
    anyhow::ensure!(w[..16] == [0u8; 16], "an amount above 2^128");
    Ok(u128::from_be_bytes(w[16..].try_into().expect("16 bytes")))
}

fn u64_of(w: &[u8; 32]) -> anyhow::Result<u64> {
    anyhow::ensure!(w[..24] == [0u8; 24], "a value above 2^64");
    Ok(u64::from_be_bytes(w[24..].try_into().expect("8 bytes")))
}

fn address_of(w: &[u8; 32]) -> anyhow::Result<[u8; 20]> {
    anyhow::ensure!(w[..12] == [0u8; 12], "not an address word");
    Ok(w[12..].try_into().expect("20 bytes"))
}

/// The topic 0 of each log the scan keeps: `Transfer`, `GenesisSupplyRecorded`, `BridgeGenesis`.
fn topics0() -> [[u8; 32]; 3] {
    [TRANSFER_TOPIC, GENESIS_SUPPLY_RECORDED_TOPIC, BRIDGE_GENESIS_TOPIC].map(|t| crate::parse32(t).expect("a topic"))
}

fn parse_log(lg: &Value, w: &Watched, kept: &[[u8; 32]; 3], from: u64, to: u64) -> anyhow::Result<Event> {
    anyhow::ensure!(lg["removed"].as_bool() != Some(true), "a removed log");
    let address = crate::fill::parse20(lg["address"].as_str().unwrap_or_default())?;
    let topics = lg["topics"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("a log without topics"))?
        .iter()
        .map(|t| crate::parse32(t.as_str().unwrap_or_default()))
        .collect::<anyhow::Result<Vec<[u8; 32]>>>()?;
    let block = crate::l1::hex_u64(&lg["blockNumber"])?;
    let index = crate::l1::hex_u64(&lg["logIndex"])?;
    anyhow::ensure!((from..=to).contains(&block), "a log of block {block} answered for blocks {from}..={to}");
    let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
    let t0 = topics.first().copied().unwrap_or_default();
    if address == w.token && t0 == kept[0] {
        anyhow::ensure!(topics.len() == 3 && data.len() == 32, "a Transfer log with {} topics and {} bytes of data", topics.len(), data.len());
        return Ok(Event::Transfer(Transfer {
            block,
            index,
            from: address_of(&topics[1])?,
            to: address_of(&topics[2])?,
            value: amount_of(&word_at(&data, 0)?)?,
        }));
    }
    if address == w.minter && t0 == kept[1] {
        anyhow::ensure!(data.len() == 64, "a GenesisSupplyRecorded log with {} bytes of data", data.len());
        let paused_until = u64_of(&word_at(&data, 1)?)?;
        anyhow::ensure!(paused_until < PAUSED_UNTIL_LIMIT, "a GenesisSupplyRecorded pausedUntil above 2^48");
        return Ok(Event::Record(Record { block, supply: amount_of(&word_at(&data, 0)?)?, paused_until }, index));
    }
    if address == w.bridge && t0 == kept[2] {
        return Ok(Event::Genesis(block, index));
    }
    anyhow::bail!("a log the filter does not ask for (0x{} topic 0x{})", hex::encode(address), hex::encode(t0))
}

/// The logs the scan keeps in blocks `from..=to`, in chain order: ONE `eth_getLogs` (the three contracts, the three
/// topics); an answer that is no list, a log outside the filter or the window, or the same log twice is an error.
pub fn read_logs(rpc: &dyn BaseRpc, w: &Watched, from: u64, to: u64) -> anyhow::Result<Vec<Event>> {
    let filter = json!([{
        "address": [hex0x(&w.token), hex0x(&w.minter), hex0x(&w.bridge)],
        "fromBlock": format!("0x{from:x}"),
        "toBlock": format!("0x{to:x}"),
        "topics": [[TRANSFER_TOPIC, GENESIS_SUPPLY_RECORDED_TOPIC, BRIDGE_GENESIS_TOPIC]],
    }]);
    let logs = match rpc.rpc("eth_getLogs", filter)? {
        Value::Array(logs) => logs,
        other => anyhow::bail!("eth_getLogs {from}..={to} answered {} instead of a list of logs", other.to_string().chars().take(120).collect::<String>()),
    };
    let kept = topics0();
    let mut events = logs.iter().map(|lg| parse_log(lg, w, &kept, from, to)).collect::<anyhow::Result<Vec<_>>>()?;
    events.sort_by_key(Event::key);
    anyhow::ensure!(events.windows(2).all(|p| p[0].key() < p[1].key()), "eth_getLogs {from}..={to} answered the same log twice");
    Ok(events)
}

/// What one endpoint's scan gives at B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanAtB {
    /// The holders of non-zero balances at the end of block B (the leaves).
    pub holders: usize,
    /// §16 (none: no holder).
    pub root: Option<[u8; 32]>,
    /// The sum of the leaves.
    pub sum: u128,
    /// The last `GenesisSupplyRecorded` at or before B.
    pub record: Option<Record>,
    /// The first `BridgeGenesis` (initGenesis, G0) at or before B.
    pub genesis: Option<u64>,
    /// Every mint (`Transfer` from 0x0) at or before B.
    pub mints: Vec<Transfer>,
    /// The block of the last `GenesisSupplyRecorded` this scan read after B (not compared between endpoints: each
    /// reads as far as its own finalized block).
    pub record_after: Option<u64>,
}

impl LogScan {
    pub fn new(watched: Watched, from: u64, window: u64) -> Self {
        LogScan {
            watched,
            from,
            next: from,
            window: window.max(LOGS_WINDOW_FLOOR),
            transfers: Vec::new(),
            records: Vec::new(),
            genesis: Vec::new(),
            stopped: false,
        }
    }

    /// The highest block read (none yet: `None`).
    pub fn read_to(&self) -> Option<u64> {
        (self.next > self.from).then(|| self.next - 1)
    }

    /// Keeps what the window `from..=to` read (in chain order); a window that is not the next one is not kept.
    pub fn apply(&mut self, from: u64, to: u64, events: Vec<Event>) {
        if from != self.next || to < from {
            return;
        }
        for e in events {
            match e {
                Event::Transfer(t) => self.transfers.push(t),
                Event::Record(r, _) => self.records.push(r),
                Event::Genesis(b, _) => self.genesis.push(b),
            }
        }
        self.next = to + 1;
    }

    /// F-04: the balances at the end of block `b`, from the `Transfer` logs alone (§16.1): the map [`LogScan::at`] builds
    /// its leaves from (jg-snapshot builds the file's leaves and proofs from it). The scan must have read through `b`
    /// (else NOT_READY).
    pub fn balances_at(&self, b: u64) -> Result<BTreeMap<[u8; 20], u128>, Refusal> {
        if self.next <= b {
            return Err(Refusal::NotReady(format!(
                "the scan of the old wJTM's logs read up to block {}, not yet baseBlock {b}",
                self.read_to().map_or("(none)".to_string(), |x| x.to_string())
            )));
        }
        let mut balances: BTreeMap<[u8; 20], u128> = BTreeMap::new();
        for t in self.transfers.iter().take_while(|t| t.block <= b) {
            if t.from != ZERO {
                let have = balances.get(&t.from).copied().unwrap_or(0);
                let left = have.checked_sub(t.value).ok_or_else(|| {
                    Refusal::NotReady(format!(
                        "the Transfer logs read do not add up: 0x{} sends {} at block {} and holds {have}",
                        hex::encode(t.from),
                        t.value,
                        t.block
                    ))
                })?;
                if left == 0 {
                    balances.remove(&t.from);
                } else {
                    balances.insert(t.from, left);
                }
            }
            if t.to != ZERO && t.value > 0 {
                let e = balances.entry(t.to).or_insert(0);
                *e = e.checked_add(t.value).ok_or_else(|| Refusal::NotReady("the Transfer logs read add up above 2^128".into()))?;
            }
        }
        Ok(balances)
    }

    /// The balances at the end of block `b` ([`LogScan::balances_at`]), their tree, and what F-03 reads; the scan must
    /// have read through `b` (else NOT_READY).
    pub fn at(&self, b: u64) -> Result<ScanAtB, Refusal> {
        let balances = self.balances_at(b)?;
        let mints = self.transfers.iter().take_while(|t| t.block <= b).filter(|t| t.from == ZERO).copied().collect();
        let sum = balances.values().try_fold(0u128, |s, v| s.checked_add(*v)).ok_or_else(|| Refusal::NotReady("the balances add up above 2^128".into()))?;
        let leaves = leaves_of(&balances);
        Ok(ScanAtB {
            holders: leaves.len(),
            root: root_of(&leaves),
            sum,
            record: self.records.iter().rfind(|r| r.block <= b).copied(),
            genesis: self.genesis.iter().copied().filter(|g| *g <= b).min(),
            mints,
            record_after: self.records.iter().filter(|r| r.block > b).map(|r| r.block).max(),
        })
    }
}

/// Reads the scan on, window by window, up to block `upto` (included), at most `max_windows` windows: the windows read.
/// An error halves the window (never below [`LOGS_WINDOW_FLOOR`]) and ends the call, nothing skipped: the same blocks
/// are asked again at the next call. The lock is held only to plan a window and to keep what it read, never while an
/// endpoint is asked.
pub fn advance(scan: &Mutex<LogScan>, rpc: &dyn BaseRpc, upto: u64, max_windows: usize) -> anyhow::Result<usize> {
    let mut read = 0;
    while read < max_windows {
        let (w, from, to) = {
            let s = lock(scan);
            if s.stopped || s.next > upto {
                break;
            }
            (s.watched, s.next, upto.min(s.next.saturating_add(s.window - 1)))
        };
        match read_logs(rpc, &w, from, to) {
            Ok(events) => {
                lock(scan).apply(from, to, events);
                read += 1;
            }
            Err(e) => {
                let mut s = lock(scan);
                s.window = (s.window / 2).max(LOGS_WINDOW_FLOOR);
                return Err(e.context(format!("eth_getLogs {from}..={to}: read again at the next pass, {} blocks a window now", s.window)));
            }
        }
    }
    Ok(read)
}

fn eth_call(rpc: &dyn BaseRpc, to: &[u8; 20], signature: &str, block: &str) -> anyhow::Result<[u8; 32]> {
    let v = rpc.rpc("eth_call", json!([{"to": hex0x(to), "data": hex0x(&crate::l1::selector(signature))}, block]))?;
    let bytes = hex::decode(v.as_str().unwrap_or("0x").trim_start_matches("0x"))?;
    anyhow::ensure!(bytes.len() == 32, "{signature} answered {} bytes", bytes.len());
    Ok(bytes.try_into().expect("32 bytes"))
}

/// The minter's `snapshotBurnIndex()` now (not 0: the root is deposited).
pub fn snapshot_burn_index(rpc: &dyn BaseRpc, minter: &[u8; 20]) -> anyhow::Result<u64> {
    u64_of(&eth_call(rpc, minter, "snapshotBurnIndex()", "latest")?)
}

/// The endpoint's `finalized` block (§11: B is read at or below it, on both endpoints).
pub fn finalized(rpc: &dyn BaseRpc) -> anyhow::Result<u64> {
    let b = rpc.rpc("eth_getBlockByNumber", json!(["finalized", false]))?;
    crate::l1::hex_u64(&b["number"])
}

/// How a co-signer's pass ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The minter's `snapshotBurnIndex` is not 0: the root is deposited, the scan stopped for good.
    Stopped,
    /// Windows are left below the endpoint's finalized block.
    Behind,
    /// Read up to the endpoint's finalized block.
    Caught,
}

/// The co-signer's pass on one endpoint (§6): the minter's `snapshotBurnIndex` first (not 0: the scan stops for good),
/// then the logs read on up to the endpoint's `finalized` block, at most `max_windows` windows.
pub fn cosigner_pass(scan: &Mutex<LogScan>, rpc: &dyn BaseRpc, max_windows: usize) -> anyhow::Result<Pass> {
    let minter = {
        let s = lock(scan);
        if s.stopped {
            return Ok(Pass::Stopped);
        }
        s.watched.minter
    };
    if snapshot_burn_index(rpc, &minter)? != 0 {
        lock(scan).stopped = true;
        return Ok(Pass::Stopped);
    }
    let fin = finalized(rpc)?;
    advance(scan, rpc, fin, max_windows)?;
    Ok(if lock(scan).next > fin { Pass::Caught } else { Pass::Behind })
}

// ---------------------------------------------------------------- the reads at B

/// What one endpoint says at block B (`eth_call` at B), and the block itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtB {
    pub hash: [u8; 32],
    pub time: u64,
    /// The old bridge's `paused()`, `pausedUntil()`, `nextBurnIndex()`.
    pub paused: bool,
    pub paused_until: u64,
    pub next_burn_index: u64,
    /// The old wJTM's `totalSupply()`.
    pub total_supply: u128,
}

/// The few `eth_call` at B (§6 (2)) and block B's hash and time.
pub fn read_at_b(rpc: &dyn BaseRpc, w: &Watched, b: u64) -> anyhow::Result<AtB> {
    let at = format!("0x{b:x}");
    let block = rpc.rpc("eth_getBlockByNumber", json!([at, false]))?;
    anyhow::ensure!(crate::l1::hex_u64(&block["number"]).ok() == Some(b), "the endpoint does not serve block {b}");
    let hash = crate::parse32(block["hash"].as_str().unwrap_or_default())?;
    let time = crate::l1::hex_u64(&block["timestamp"])?;
    let paused = eth_call(rpc, &w.old_bridge, "paused()", &at)?;
    anyhow::ensure!(paused[..31] == [0u8; 31] && paused[31] <= 1, "paused() is not a bool");
    let paused_until = u64_of(&eth_call(rpc, &w.old_bridge, "pausedUntil()", &at)?)?;
    anyhow::ensure!(paused_until < PAUSED_UNTIL_LIMIT, "pausedUntil() above 2^48");
    Ok(AtB {
        hash,
        time,
        paused: paused[31] == 1,
        paused_until,
        next_burn_index: u64_of(&eth_call(rpc, &w.old_bridge, "nextBurnIndex()", &at)?)?,
        total_supply: amount_of(&eth_call(rpc, &w.token, "totalSupply()", &at)?)?,
    })
}

/// One endpoint's reading for a request at B: its finalized block, its scan at B, its reads at B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointAtB {
    pub name: String,
    pub finalized: u64,
    pub scan: ScanAtB,
    pub at: AtB,
}

// ---------------------------------------------------------------- the signing rule (§6, §11)

/// F-04: what two endpoints' scans at B disagree on (their logs: the holders, the root, the sum; the mints; the last
/// record; the new bridge's BridgeGenesis), if anything.
fn scan_disagreement(a: &ScanAtB, b: &ScanAtB) -> Option<&'static str> {
    if a.root != b.root || a.sum != b.sum || a.holders != b.holders {
        Some("the Transfer logs (holders, root or sum)")
    } else if a.mints != b.mints {
        Some("the mints of old wJTM")
    } else if a.record != b.record {
        Some("the last GenesisSupplyRecorded")
    } else if a.genesis != b.genesis {
        Some("the new bridge's BridgeGenesis")
    } else {
        None
    }
}

/// §6 points 1-6 with §11 (point 7, its own node's tip at or above R, is the caller's): `s` against what two
/// independent Base endpoints at least read (`eps`). NOT_READY: a reading behind or in doubt (asked again later);
/// MISMATCH: the request is not what Base says at B.
pub fn verdict(s: &RootSnapshot, eps: &[EndpointAtB]) -> Result<(), Refusal> {
    let b = s.base_block;
    // (5) F-04: two independent endpoints
    if eps.len() < 2 {
        return Err(Refusal::NotReady(format!("{} Base endpoint(s) read: two independent ones are needed (F-04)", eps.len())));
    }
    // (1) §11: B at or below the finalized block of each endpoint
    for e in eps {
        if b > e.finalized {
            return Err(Refusal::NotReady(format!("baseBlock {b} is above the finalized block {} of Base endpoint {}", e.finalized, e.name)));
        }
    }
    // (1) B at or after the last GenesisSupplyRecorded (any endpoint that read one after B)
    if eps.iter().any(|e| e.scan.record_after.is_some()) {
        return Err(Refusal::Mismatch("baseBlock: before the last GenesisSupplyRecorded"));
    }
    // (5) F-04: the same logs and the same state at B on every endpoint
    let first = &eps[0];
    for e in &eps[1..] {
        let what = scan_disagreement(&first.scan, &e.scan).or_else(|| {
            if e.at.hash != first.at.hash || e.at.time != first.at.time {
                Some("block baseBlock itself")
            } else if e.at != first.at {
                Some("the old bridge's or the old wJTM's state at baseBlock")
            } else {
                None
            }
        });
        if let Some(what) = what {
            return Err(Refusal::NotReady(format!("the Base endpoints {} and {} disagree at block {b}: {what} (F-04)", first.name, e.name)));
        }
    }
    let (scan, at) = (&first.scan, &first.at);
    // (1) a record at or before B
    let Some(record) = scan.record else { return Err(Refusal::Mismatch("baseBlock: no GenesisSupplyRecorded at or before it")) };
    // (2) at B
    if !at.paused {
        return Err(Refusal::Mismatch("the old bridge is not paused at baseBlock"));
    }
    if at.paused_until != s.paused_until {
        return Err(Refusal::Mismatch("pausedUntil: not the old bridge's at baseBlock"));
    }
    // (2) the lead's decision 2 (19/12): depositRoot reverts PauseChanged unless the old bridge's pausedUntil is both the
    // last record's (recordedPausedUntil) and the signed one
    if record.paused_until != at.paused_until {
        return Err(Refusal::Mismatch("pausedUntil: not the last GenesisSupplyRecorded's (depositRoot would revert PauseChanged)"));
    }
    if at.next_burn_index != s.next_burn_index {
        return Err(Refusal::Mismatch("nextBurnIndex: not the old bridge's at baseBlock"));
    }
    if at.total_supply != s.total {
        return Err(Refusal::Mismatch("total: not the old wJTM's totalSupply at baseBlock"));
    }
    // (3) its own logs give the same leaves, root and sum
    let Some(root) = scan.root else { return Err(Refusal::Mismatch("root: no holder at baseBlock")) };
    if scan.sum != s.total {
        return Err(Refusal::Mismatch("total: not the sum of the leaves at baseBlock"));
    }
    if root != s.root {
        return Err(Refusal::Mismatch("root: not the tree of the holders at baseBlock"));
    }
    // (4) F-03: no mint of old wJTM in [initGenesis ; B], nor in [the last record ; B]
    let Some(g0) = scan.genesis else { return Err(Refusal::Mismatch("no BridgeGenesis of the new bridge at or before baseBlock")) };
    if scan.mints.iter().any(|m| m.block >= g0) {
        return Err(Refusal::Mismatch("F-03: a mint of old wJTM between initGenesis and baseBlock"));
    }
    if scan.mints.iter().any(|m| m.block >= record.block) {
        return Err(Refusal::Mismatch("F-03: a mint of old wJTM between the last GenesisSupplyRecorded and baseBlock"));
    }
    // (6) the deadline within 6 h of block B's time
    if s.deadline > at.time.saturating_add(DEADLINE_MAX_SECS) {
        return Err(Refusal::Mismatch("deadline: more than 6 h after baseBlock's time"));
    }
    Ok(())
}

/// F-03 for the old bridge's fast lane (§5): a scan read through `b` (the minter's `snapshotBlock`) sees the new
/// bridge's initGenesis at or before `b` and no mint of old wJTM (a `Transfer` from 0x0) in [initGenesis ; b]. The
/// reason otherwise.
pub fn no_mint_since_genesis(scan: &LogScan, b: u64) -> Result<(), String> {
    let s = scan.at(b).map_err(|r| r.code())?;
    let g0 = s.genesis.ok_or_else(|| format!("no BridgeGenesis of the new bridge read at or before Base block {b}"))?;
    match s.mints.iter().find(|m| m.block >= g0) {
        Some(m) => Err(format!(
            "F-03: a mint of {} µJTM of old wJTM to 0x{} at Base block {} (initGenesis at {g0}, snapshotBlock {b})",
            m.value,
            hex::encode(m.to),
            m.block
        )),
        None => Ok(()),
    }
}

/// F-03 for the old bridge's fast lane (§5) with F-04, as the co-signer compares Base endpoints (the lead's decisions 4
/// and F, 19/12): `scans` (each endpoint's name and its own scan, None: not started); those read through `b` (two at
/// least) agree at `b` as [`verdict`] compares them, none of them disagreeing; one not started, behind or in error is
/// set aside (with two endpoints, both are needed); then [`no_mint_since_genesis`]. The reason otherwise.
pub fn no_mint_since_genesis_on(scans: &[(&str, Option<&LogScan>)], b: u64) -> Result<(), String> {
    let readings = scans
        .iter()
        .map(|(name, scan)| {
            let reading = match scan.map(|s| (s, s.at(b))) {
                None => Err("its scan of the old wJTM's logs has not started".to_string()),
                Some((_, Err(why))) => Err(why.code()),
                Some((s, Ok(at))) => Ok((s, at)),
            };
            (name.to_string(), reading)
        })
        .collect();
    let (read, _) = read_through(readings, b).map_err(|r| r.code())?;
    for (name, (_, at)) in &read[1..] {
        if let Some(what) = scan_disagreement(&read[0].1 .1, at) {
            return Err(Refusal::NotReady(format!("the Base endpoints {} and {name} disagree through block {b}: {what} (F-04)", read[0].0)).code());
        }
    }
    no_mint_since_genesis(read[0].1 .0, b)
}

/// F-04: the readings kept by [`read_through`] (each endpoint's name and its reading) and the endpoints set aside (said).
pub(crate) type ReadThrough<T> = (Vec<(String, T)>, Vec<String>);

/// F-04 (the lead's decisions 4 and F, 19/12): the readings (each endpoint's name and its reading, or why it has none)
/// of the endpoints that read through `b`, and those set aside (one not started, behind or in error, said); two at
/// least are needed (with two endpoints, both). Whether those read agree is the caller's ([`scan_disagreement`]).
pub(crate) fn read_through<T>(readings: Vec<(String, Result<T, String>)>, b: u64) -> Result<ReadThrough<T>, Refusal> {
    let (mut read, mut aside) = (Vec::new(), Vec::new());
    for (name, reading) in readings {
        match reading {
            Ok(r) => read.push((name, r)),
            Err(why) => aside.push(format!("Base endpoint {name}: {why}")),
        }
    }
    if read.len() < 2 {
        return Err(Refusal::NotReady(format!(
            "{} Base endpoint(s) read through block {b}: two independent ones are needed (F-04){}",
            read.len(),
            aside.iter().map(|a| format!("; {a}")).collect::<String>()
        )));
    }
    Ok((read, aside))
}

// ---------------------------------------------------------------- the scanner (its own threads)

/// The scan's start: the endpoint on chain `chain_id`, the old wJTM and the old bridge read from the minter.
pub fn watched_of(rpc: &dyn BaseRpc, chain_id: u64, minter: &[u8; 20], bridge: &[u8; 20]) -> anyhow::Result<Watched> {
    let chain = crate::l1::hex_u64(&rpc.rpc("eth_chainId", json!([]))?)?;
    anyhow::ensure!(chain == chain_id, "the endpoint is chain {chain}, not {chain_id}");
    Ok(Watched {
        token: address_of(&eth_call(rpc, minter, "oldToken()", "latest")?)?,
        old_bridge: address_of(&eth_call(rpc, minter, "oldBridge()", "latest")?)?,
        minter: *minter,
        bridge: *bridge,
    })
}

/// What the scanner is set to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanConfig {
    /// Base's chain id (each endpoint must say it).
    pub chain_id: u64,
    /// The minter of the rotation to this co-signer's bridge, and that bridge.
    pub minter: [u8; 20],
    pub bridge: [u8; 20],
    /// The old wJTM's first block (`[cosign] old_wjtm_from_block`).
    pub from: u64,
    /// Blocks per `eth_getLogs` at the start (`[cosign] logs_window`).
    pub window: u64,
    /// The pause between two passes once read up to the finalized block, or after an error.
    pub pause: Duration,
}

/// One endpoint of the scanner.
pub struct Endpoint {
    pub name: String,
    rpc: Arc<dyn BaseRpc + Send + Sync>,
    scan: OnceLock<Mutex<LogScan>>,
    last_error: Mutex<Option<String>>,
}

/// §6: the scan in threads apart from the one that answers the requests, one per endpoint (an endpoint that hangs
/// never holds the other back); the requests read what they have read ([`Scanner::reads_at`]). The threads end at
/// the drop (after the request they are in, if any).
pub struct Scanner {
    endpoints: Vec<Arc<Endpoint>>,
    stop: Arc<AtomicBool>,
}

fn run_endpoint(e: &Endpoint, cfg: &ScanConfig, stop: &AtomicBool) {
    while !stop.load(Ordering::SeqCst) {
        let pass = (|| -> anyhow::Result<Pass> {
            if e.scan.get().is_none() {
                let w = watched_of(&*e.rpc, cfg.chain_id, &cfg.minter, &cfg.bridge)?;
                let _ = e.scan.set(Mutex::new(LogScan::new(w, cfg.from, cfg.window)));
            }
            cosigner_pass(e.scan.get().expect("set"), &*e.rpc, WINDOWS_PER_PASS)
        })();
        let wait = match pass {
            Ok(Pass::Stopped) => {
                *lock(&e.last_error) = None;
                return;
            }
            Ok(Pass::Behind) => {
                *lock(&e.last_error) = None;
                false
            }
            Ok(Pass::Caught) => {
                *lock(&e.last_error) = None;
                true
            }
            Err(err) => {
                *lock(&e.last_error) = Some(format!("{err:#}"));
                true
            }
        };
        if wait {
            let until = std::time::Instant::now() + cfg.pause;
            while !stop.load(Ordering::SeqCst) && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50).min(cfg.pause));
            }
        }
    }
}

impl Scanner {
    /// One scan thread per endpoint (`(name, rpc)`), started now.
    pub fn spawn(rpcs: Vec<(String, Arc<dyn BaseRpc + Send + Sync>)>, cfg: ScanConfig) -> anyhow::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let mut endpoints = Vec::new();
        for (i, (name, rpc)) in rpcs.into_iter().enumerate() {
            let e = Arc::new(Endpoint { name, rpc, scan: OnceLock::new(), last_error: Mutex::new(None) });
            let (thread_e, thread_stop) = (e.clone(), stop.clone());
            std::thread::Builder::new().name(format!("snapshot-scan-{i}")).spawn(move || run_endpoint(&thread_e, &cfg, &thread_stop))?;
            endpoints.push(e);
        }
        Ok(Scanner { endpoints, stop })
    }

    /// The highest block each endpoint's scan read (None: none yet).
    pub fn read_to(&self) -> Vec<Option<u64>> {
        self.endpoints.iter().map(|e| e.scan.get().and_then(|s| lock(s).read_to())).collect()
    }

    /// Whether an endpoint found the root deposited (its scan stopped).
    pub fn stopped(&self) -> bool {
        self.endpoints.iter().any(|e| e.scan.get().is_some_and(|s| lock(s).stopped))
    }

    /// One line per endpoint: how far it read, its window, what it kept, its last error.
    pub fn status(&self) -> String {
        self.endpoints
            .iter()
            .map(|e| match e.scan.get() {
                None => format!("{}: not started ({})", e.name, lock(&e.last_error).clone().unwrap_or_else(|| "starting".into())),
                Some(s) => {
                    let s = lock(s);
                    format!(
                        "{}: {}read up to block {} ({} blocks a window), {} Transfer, {} GenesisSupplyRecorded, {} BridgeGenesis{}",
                        e.name,
                        if s.stopped { "STOPPED (the root is deposited), " } else { "" },
                        s.read_to().map_or("(none)".to_string(), |x| x.to_string()),
                        s.window,
                        s.transfers.len(),
                        s.records.len(),
                        s.genesis.len(),
                        lock(&e.last_error).as_ref().map_or(String::new(), |x| format!("; last error: {x}"))
                    )
                }
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// The readings for a request at B of the endpoints that read through B: each one's scan at B (what it has read,
    /// never waited for) and its few `eth_call` at B. F-04 (item 4 of the lead, 19/12): as fast-run takes Base, an
    /// endpoint not started, behind B, in error or whose finalized block is below B is set aside; two at least are
    /// needed (with two endpoints, both); [`verdict`] then compares those read, none may disagree. A root already
    /// deposited is a MISMATCH (the contract refuses it: `SnapshotTaken`).
    pub fn reads_at(&self, b: u64) -> Result<Vec<EndpointAtB>, Refusal> {
        let mut readings = Vec::with_capacity(self.endpoints.len());
        for e in &self.endpoints {
            let Some(scan) = e.scan.get() else {
                let why = format!("its scan has not started ({})", lock(&e.last_error).clone().unwrap_or_else(|| "starting".into()));
                readings.push((e.name.clone(), Err(why)));
                continue;
            };
            let (watched, scan_b) = {
                let s = lock(scan);
                if s.stopped {
                    return Err(Refusal::Mismatch("the root is already deposited (the minter's snapshotBurnIndex is not 0)"));
                }
                (s.watched, s.at(b))
            };
            let reading = match scan_b {
                Err(Refusal::NotReady(why)) => Err(why),
                Err(other) => return Err(other),
                Ok(scan_b) => match finalized(&*e.rpc).and_then(|f| Ok((f, read_at_b(&*e.rpc, &watched, b)?))) {
                    Err(x) => Err(format!("{x:#}")),
                    Ok((finalized, _)) if finalized < b => Err(format!("baseBlock {b} is above its finalized block {finalized}")),
                    Ok((finalized, at)) => Ok(EndpointAtB { name: e.name.clone(), finalized, scan: scan_b, at }),
                },
            };
            readings.push((e.name.clone(), reading));
        }
        Ok(read_through(readings, b)?.0.into_iter().map(|(_, r)| r).collect())
    }
}

impl Drop for Scanner {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}
