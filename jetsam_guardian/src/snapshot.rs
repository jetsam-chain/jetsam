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
//! * The scan kept between runs (the lead, 19/12; `jg-snapshot build --scan-state`, `[cosign] scan_state_dir`): one
//!   file an endpoint ([`StateFile`], [`ScanStateFile`]), bound to the chain, the contracts watched, the first block
//!   and the endpoint's URL as given, sealed by the sha256 of its content, finalized blocks only (`next − 1` at or
//!   below the endpoint's finalized block the reads were bounded by), written whole (0600, a temporary renamed); a
//!   resumed scan reads the [`OVERLAP`] before the state's `next` again and must find the same logs, else the state is
//!   discarded and the scan starts again from the first block; a state refused for any reason is said and set aside
//!   beside it (`….refused-<unix time>`, never deleted: the audit U-01, the lead, 20/12); a read that fails while a state
//!   is resumed, or an endpoint behind its state, refuses nothing: the state is left as it is and asked again.
//! * The signing rule over two independent endpoints ([`verdict`]); F-03 for the old bridge's fast lane too, over two
//!   independent endpoints as well ([`no_mint_since_genesis_on`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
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
    /// The endpoint's finalized block its reads were bounded by, the highest read (None: none read yet): the scan
    /// never reads above it, and its state is written at or below it ([`StateFile::keep`]).
    pub finalized: Option<u64>,
    /// A scan resumed from its state: the state's logs in the [`OVERLAP`] before its `next`, read again before the
    /// scan is used ([`LogScan::balances_at`] is NOT_READY until then).
    pub overlap: Option<Overlap>,
    /// Why the state this scan was resumed from was discarded by its overlap (the scan then started again from
    /// `from`), until [`StateFile::keep`] says it.
    pub discarded: Option<String>,
}

/// The logs a resumed scan's state held in blocks `from..until` (`until`: the state's `next`): read again, they must
/// be the same, or the state is discarded and the scan starts again from its first block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overlap {
    pub from: u64,
    pub until: u64,
    pub transfers: Vec<Transfer>,
    pub records: Vec<Record>,
    pub genesis: Vec<u64>,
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
    read_logs_on(rpc, None, w, from, to)
}

/// [`read_logs`] on Tor circuit `circuit` ([`BaseRpc::rpc_on`]); None: as `rpc`.
fn read_logs_on(rpc: &dyn BaseRpc, circuit: Option<usize>, w: &Watched, from: u64, to: u64) -> anyhow::Result<Vec<Event>> {
    let filter = json!([{
        "address": [hex0x(&w.token), hex0x(&w.minter), hex0x(&w.bridge)],
        "fromBlock": format!("0x{from:x}"),
        "toBlock": format!("0x{to:x}"),
        "topics": [[TRANSFER_TOPIC, GENESIS_SUPPLY_RECORDED_TOPIC, BRIDGE_GENESIS_TOPIC]],
    }]);
    let answer = match circuit {
        Some(c) => rpc.rpc_on(c, "eth_getLogs", filter)?,
        None => rpc.rpc("eth_getLogs", filter)?,
    };
    let logs = match answer {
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
            finalized: None,
            overlap: None,
            discarded: None,
        }
    }

    /// The highest block read (none yet: `None`).
    pub fn read_to(&self) -> Option<u64> {
        (self.next > self.from).then(|| self.next - 1)
    }

    /// Keeps what the window `from..=to` read (in chain order); a window that is not the next one is not kept. A scan
    /// resumed from its state checks its overlap once read again through it: the same logs, the scan goes on; others,
    /// the state is discarded and the scan starts again from `from` (said by [`StateFile::keep`]).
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
        if let Some(o) = self.overlap.take_if(|o| self.next >= o.until) {
            let r = o.from..o.until;
            let same = self.transfers.iter().filter(|t| r.contains(&t.block)).eq(o.transfers.iter())
                && self.records.iter().filter(|x| r.contains(&x.block)).eq(o.records.iter())
                && self.genesis.iter().filter(|g| r.contains(*g)).eq(o.genesis.iter());
            if !same {
                let why = format!(
                    "blocks {}..={} read again do not give the state's logs (Transfer, GenesisSupplyRecorded, BridgeGenesis): the state \
                     discarded, the scan starts again from block {}",
                    o.from,
                    o.until - 1,
                    self.from
                );
                *self = LogScan { finalized: self.finalized, discarded: Some(why), ..LogScan::new(self.watched, self.from, self.window) };
            }
        }
    }

    /// F-04: the balances at the end of block `b`, from the `Transfer` logs alone (§16.1): the map [`LogScan::at`] builds
    /// its leaves from (jg-snapshot builds the file's leaves and proofs from it). The scan must have read through `b`,
    /// and a scan resumed from its state must have read its overlap again (else NOT_READY).
    pub fn balances_at(&self, b: u64) -> Result<BTreeMap<[u8; 20], u128>, Refusal> {
        if let Some(o) = &self.overlap {
            return Err(Refusal::NotReady(format!(
                "the scan of the old wJTM's logs, resumed from its state, reads blocks {}..={} again first (read up to block {})",
                o.from,
                o.until - 1,
                self.read_to().map_or("(none)".to_string(), |x| x.to_string())
            )));
        }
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

/// 22/12 (the lead): the asks of one window an endpoint refuses for its rate limit ([`crate::rpc::rate_limit_said`])
/// before it is a failure: drpc's free plan refused 2 calls in 20 through Tor that day, 6 in 30 asked at once.
pub const RATE_LIMIT_TRIES: usize = 30;

/// 22/12 (the lead): `windows` asked at once, window i on Tor circuit i + 1 (`ask(circuit, from, to)`), their answers
/// in the order of `windows`. A window refused for the endpoint's rate limit is asked again after
/// [`retry_wait`]`(pause, n)`, at most [`RATE_LIMIT_TRIES`] times; any other answer is returned as it is.
pub fn ask_in_parallel<T: Send>(windows: &[(u64, u64)], pause: Duration, ask: &(dyn Fn(usize, u64, u64) -> anyhow::Result<T> + Sync)) -> Vec<anyhow::Result<T>> {
    std::thread::scope(|sc| {
        let asked: Vec<_> = windows
            .iter()
            .enumerate()
            .map(|(i, &(from, to))| {
                sc.spawn(move || {
                    let mut n = 0;
                    loop {
                        match ask(i + 1, from, to) {
                            Err(e) if crate::rpc::rate_limit_said(&e) && n + 1 < RATE_LIMIT_TRIES => {
                                n += 1;
                                std::thread::sleep(retry_wait(pause, n));
                            }
                            Err(e) if crate::rpc::rate_limit_said(&e) => {
                                return Err(e.context(format!(
                                    "eth_getLogs {from}..={to} refused for the endpoint's rate limit {RATE_LIMIT_TRIES} times in a row on Tor \
                                     circuit {}: the endpoint refuses these Tor exits",
                                    i + 1
                                )))
                            }
                            answer => return answer,
                        }
                    }
                })
            })
            .collect();
        asked.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("the reader of a window panicked")))).collect()
    })
}

/// [`advance`] with `parallel` windows asked at once, each on its own Tor circuit ([`ask_in_parallel`]): their logs
/// applied in block order, up to the first window that failed (none after it: no hole); that failure halves the
/// window and ends the call as in [`advance`]. A window refused for the rate limit is asked again, never a failure.
pub fn advance_parallel(scan: &Mutex<LogScan>, rpc: &(dyn BaseRpc + Sync), parallel: usize, pause: Duration, upto: u64, max_windows: usize) -> anyhow::Result<usize> {
    let mut read = 0;
    while read < max_windows {
        let (w, windows) = {
            let s = lock(scan);
            if s.stopped || s.next > upto {
                break;
            }
            let mut windows = Vec::new();
            let mut from = s.next;
            while windows.len() < parallel.max(1).min(max_windows - read) && from <= upto {
                let to = upto.min(from.saturating_add(s.window - 1));
                windows.push((from, to));
                from = to + 1;
            }
            (s.watched, windows)
        };
        let answers = ask_in_parallel(&windows, pause, &|c, from, to| read_logs_on(rpc, Some(c), &w, from, to));
        for ((from, to), answer) in windows.into_iter().zip(answers) {
            match answer {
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
    {
        // the finalized block its reads are bounded by, recorded (a state is written at or below it)
        let mut s = lock(scan);
        s.finalized = s.finalized.max(Some(fin));
    }
    advance(scan, rpc, fin, max_windows)?;
    Ok(if lock(scan).next > fin { Pass::Caught } else { Pass::Behind })
}

// ---------------------------------------------------------------- the scan kept between runs

/// A scan resumed from its state reads this many blocks before the state's `next` again (clamped at its first block):
/// the same logs, or the state is discarded and the scan starts again from its first block ([`StateFile::start`]).
pub const OVERLAP: u64 = 1_000;
/// The version of a scan state file ([`ScanState`]); another one is refused.
pub const SCAN_STATE_VERSION: u32 = 1;

/// What a scan state is bound to: Base's chain, the contracts watched, the scan's first block, the endpoint (its URL
/// as given: `--base`, `[cosign] base_rpcs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanBinding {
    pub chain_id: u64,
    pub watched: Watched,
    pub from: u64,
    pub endpoint: String,
}

/// One `Transfer` of a state file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedTransfer {
    pub block: u64,
    pub index: u64,
    #[serde(with = "crate::checkpoint::hex20")]
    pub from: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub to: [u8; 20],
    /// µJTM, decimal.
    pub value: String,
}

/// One `GenesisSupplyRecorded` of a state file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedRecord {
    pub block: u64,
    /// µJTM, decimal.
    pub supply: String,
    pub paused_until: u64,
}

/// A scan's state on disk: its binding ([`ScanBinding`]), how far it read (every block of `from..next`, `next − 1`
/// at or below `finalized`, the endpoint's finalized block its reads were bounded by), and the logs it kept.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanState {
    pub version: u32,
    pub chain_id: u64,
    #[serde(with = "crate::checkpoint::hex20")]
    pub token: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub old_bridge: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub minter: [u8; 20],
    #[serde(with = "crate::checkpoint::hex20")]
    pub bridge: [u8; 20],
    pub from: u64,
    pub endpoint: String,
    pub next: u64,
    pub finalized: u64,
    pub transfers: Vec<SavedTransfer>,
    pub records: Vec<SavedRecord>,
    pub genesis: Vec<u64>,
}

impl ScanState {
    /// The SHA-256 of the state's compact JSON (its fields in this order): the file's `sha256`.
    pub fn sha256(&self) -> [u8; 32] {
        use sha2::Digest as _;
        sha2::Sha256::digest(serde_json::to_vec(self).expect("a state serializes")).into()
    }
}

/// A scan state file: `{"state": {…}, "sha256": "0x…"}` ([`ScanState::sha256`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanStateFile {
    pub state: ScanState,
    #[serde(with = "crate::checkpoint::hex32")]
    pub sha256: [u8; 32],
}

/// The state file of `endpoint`'s scan (its URL as given) in `dir`: `scan-<the first 16 hex digits of the SHA-256 of
/// the URL>.json` (the URL itself is in the file, never in its name).
pub fn state_path(dir: &Path, endpoint: &str) -> PathBuf {
    use sha2::Digest as _;
    dir.join(format!("scan-{}.json", hex::encode(&sha2::Sha256::digest(endpoint.as_bytes())[..8])))
}

fn amount_text(text: &str, what: &str) -> Result<u128, String> {
    text.parse().map_err(|_| format!("{what} {text:?}: not a decimal amount"))
}

/// Why a state file is not resumed: refused (said, set aside beside it, the scan from its first block), or not now (a
/// read failed, such as one eth_getCode answered 429, or the endpoint is behind the state: the state left as it is,
/// asked again). The audit U-01 (the lead, 20/12).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unresumed {
    Refused(String),
    NotReady(String),
}

impl From<String> for Unresumed {
    fn from(why: String) -> Self {
        Unresumed::Refused(why)
    }
}

impl std::fmt::Display for Unresumed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unresumed::Refused(m) | Unresumed::NotReady(m) => f.write_str(m),
        }
    }
}

/// The scan a state file gives back for `binding`, from `OVERLAP` blocks before its `next` (its logs there to be read
/// again first), with `window` blocks a window; or why it is refused. `finalized_now`: the endpoint's finalized block
/// when it is read before the scan (build).
fn resumed(bytes: &[u8], binding: &ScanBinding, window: u64, finalized_now: Option<u64>, relink: Option<&dyn Fn(u64) -> Result<(), Unresumed>>) -> Result<(LogScan, u64, bool), Unresumed> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("unreadable ({e})"))?;
    match v["state"]["version"].as_u64() {
        Some(x) if x == u64::from(SCAN_STATE_VERSION) => {}
        other => return Err(Unresumed::Refused(format!("version {}: unknown (this build reads version {SCAN_STATE_VERSION})", other.map_or("(none)".to_string(), |x| x.to_string())))),
    }
    let file: ScanStateFile = serde_json::from_value(v).map_err(|e| format!("unreadable ({e})"))?;
    let s = file.state;
    if s.sha256() != file.sha256 {
        return Err(Unresumed::Refused("its sha256 is not the sha256 of its content (changed after it was written)".into()));
    }
    let watched = Watched { token: s.token, old_bridge: s.old_bridge, minter: s.minter, bridge: s.bridge };
    if s.chain_id != binding.chain_id {
        return Err(Unresumed::Refused(format!("bound to chain {}, not {}", s.chain_id, binding.chain_id)));
    }
    let mut linked = false;
    if watched != binding.watched {
        let names = |w: &Watched| format!("old wJTM 0x{}, old bridge 0x{}, minter 0x{}, bridge 0x{}", hex::encode(w.token), hex::encode(w.old_bridge), hex::encode(w.minter), hex::encode(w.bridge));
        let same_old = watched.token == binding.watched.token && watched.old_bridge == binding.watched.old_bridge;
        // the lead (20/12, rule (iii)): a state read before the new minter and bridge were deployed (they had no code,
        // so no log) is linked to the deployed ones; one that holds a log of a minter or bridge never is
        let Some(no_code_at) = relink.filter(|_| same_old) else {
            return Err(Unresumed::Refused(format!("bound to the {}, not the {}", names(&watched), names(&binding.watched))));
        };
        if !s.records.is_empty() || !s.genesis.is_empty() {
            return Err(Unresumed::Refused(format!("bound to the {}, and it holds logs of its minter or bridge: never linked to the {}", names(&watched), names(&binding.watched))));
        }
        no_code_at(s.finalized).map_err(|e| match e {
            Unresumed::Refused(m) => Unresumed::Refused(format!("bound to the {}, not linked to the {}: {m}", names(&watched), names(&binding.watched))),
            Unresumed::NotReady(m) => Unresumed::NotReady(format!("not linked to the {} now: {m}", names(&binding.watched))),
        })?;
        linked = true;
    }
    if s.from != binding.from {
        return Err(Unresumed::Refused(format!("bound to the first block {}, not {}", s.from, binding.from)));
    }
    if s.endpoint != binding.endpoint {
        return Err(Unresumed::Refused("bound to another Base endpoint (not this one's URL as given)".into()));
    }
    if s.next < s.from || s.next > s.finalized.saturating_add(1) {
        return Err(Unresumed::Refused(format!("it read up to block {} from block {}, its finalized block {}: not finalized blocks only", s.next.saturating_sub(1), s.from, s.finalized)));
    }
    if let Some(f) = finalized_now.filter(|f| s.next > f.saturating_add(1)) {
        // the audit U-01 (the lead, 20/12): the endpoint behind its state (one server behind another under one URL)
        return Err(Unresumed::NotReady(format!("it read up to block {}, above the endpoint's finalized block {f} now", s.next - 1)));
    }
    let inside = |b: u64| (s.from..s.next).contains(&b);
    let mut transfers = Vec::with_capacity(s.transfers.len());
    for t in &s.transfers {
        let value = amount_text(&t.value, "a Transfer value")?;
        transfers.push(Transfer { block: t.block, index: t.index, from: t.from, to: t.to, value });
    }
    let mut records = Vec::with_capacity(s.records.len());
    for r in &s.records {
        if r.paused_until >= PAUSED_UNTIL_LIMIT {
            return Err(Unresumed::Refused("a GenesisSupplyRecorded pausedUntil above 2^48".into()));
        }
        records.push(Record { block: r.block, supply: amount_text(&r.supply, "a GenesisSupplyRecorded supply")?, paused_until: r.paused_until });
    }
    let ordered = transfers.windows(2).all(|p| (p[0].block, p[0].index) < (p[1].block, p[1].index))
        && records.windows(2).all(|p| p[0].block <= p[1].block)
        && s.genesis.windows(2).all(|p| p[0] <= p[1]);
    let within = transfers.iter().all(|t| inside(t.block)) && records.iter().all(|r| inside(r.block)) && s.genesis.iter().all(|g| inside(*g));
    if !ordered || !within {
        return Err(Unresumed::Refused(format!("its logs are not in chain order inside blocks {}..{}", s.from, s.next)));
    }
    let start = s.next.saturating_sub(OVERLAP).max(s.from);
    let (r, below) = (start..s.next, |b: &u64| *b < start);
    let overlap = (start < s.next).then(|| Overlap {
        from: start,
        until: s.next,
        transfers: transfers.iter().filter(|t| r.contains(&t.block)).copied().collect(),
        records: records.iter().filter(|x| r.contains(&x.block)).copied().collect(),
        genesis: s.genesis.iter().copied().filter(|g| r.contains(g)).collect(),
    });
    let scan = LogScan {
        next: start,
        transfers: transfers.into_iter().filter(|t| below(&t.block)).collect(),
        records: records.into_iter().filter(|x| below(&x.block)).collect(),
        genesis: s.genesis.iter().copied().filter(below).collect(),
        finalized: Some(s.finalized),
        overlap,
        ..LogScan::new(binding.watched, s.from, window)
    };
    Ok((scan, s.next, linked))
}

/// One endpoint's scan state file in a state directory (`jg-snapshot build --scan-state`, `[cosign] scan_state_dir`):
/// its path ([`state_path`]), what it is bound to, the `next` of the state last written or read back.
#[derive(Clone, Debug)]
pub struct StateFile {
    pub path: PathBuf,
    pub binding: ScanBinding,
    kept: Option<u64>,
}

impl StateFile {
    pub fn new(dir: &Path, binding: ScanBinding) -> Self {
        StateFile { path: state_path(dir, &binding.endpoint), binding, kept: None }
    }

    /// The audit U-01 (the lead, 20/12): a refused state is never deleted. Renamed beside it,
    /// `<its name>.refused-<unix time>` (`-1`, `-2`… after it when that name is taken); the name it got, or why not.
    fn set_aside(&mut self) -> Result<Option<PathBuf>, String> {
        self.kept = None;
        if !self.path.exists() {
            return Ok(None);
        }
        let name = self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let stem = format!("{name}.refused-{}", crate::now_unix());
        let aside = (0..)
            .map(|i| self.path.with_file_name(if i == 0 { stem.clone() } else { format!("{stem}-{i}") }))
            .find(|p| !p.exists())
            .expect("a free name");
        std::fs::rename(&self.path, &aside).map_err(|e| format!("{} not set aside: {e}", self.path.display()))?;
        Ok(Some(aside))
    }

    /// The scan to start with: the state's, resumed [`OVERLAP`] blocks before its `next` (said), those blocks read again
    /// before any reading at B; no state: from the first block; a state refused (unreadable, an unknown version, a bad
    /// sha256, bound to another chain, contracts, first block or endpoint, not finalized blocks only): said, set aside
    /// beside it, and from the first block. `Err`: not now (a read failed, the endpoint behind the state at
    /// `finalized_now`, or the refused state could not be set aside): said, the state left as it is, to be asked again.
    /// `finalized_now`: the endpoint's finalized block, when read before (build, prescan).
    /// [`StateFile::start`], and a state read before the new minter and bridge were deployed (`jg-snapshot prescan`
    /// with addresses to be linked) linked to the binding's, the lead's rule (iii) (20/12): the same old wJTM and old
    /// bridge, no log of a minter or bridge in it, and `no_code_at(the state's finalized block)` Ok (the endpoint says
    /// the new minter and bridge had no code there). Else refused as any other binding.
    pub fn start_relinking(&mut self, window: u64, finalized_now: Option<u64>, no_code_at: &dyn Fn(u64) -> Result<(), Unresumed>, say: &mut dyn FnMut(&str)) -> Result<LogScan, String> {
        self.start_with(window, finalized_now, Some(no_code_at), say)
    }

    pub fn start(&mut self, window: u64, finalized_now: Option<u64>, say: &mut dyn FnMut(&str)) -> Result<LogScan, String> {
        self.start_with(window, finalized_now, None, say)
    }

    fn start_with(&mut self, window: u64, finalized_now: Option<u64>, relink: Option<&dyn Fn(u64) -> Result<(), Unresumed>>, say: &mut dyn FnMut(&str)) -> Result<LogScan, String> {
        let from = self.binding.from;
        let fresh = LogScan::new(self.binding.watched, from, window);
        let refused = match std::fs::read(&self.path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(fresh),
            Err(e) => format!("unreadable ({e})"),
            Ok(bytes) => match resumed(&bytes, &self.binding, window, finalized_now, relink) {
                Ok((scan, next, linked)) => {
                    self.kept = if linked { None } else { Some(next) };
                    say(&format!(
                        "scan state {} resumed{}: read up to block {}; blocks {}..={} read again first (the same logs, else the state is discarded)",
                        self.path.display(),
                        if linked { " and linked to the deployed minter and bridge (they had no code at its finalized block)" } else { "" },
                        next - 1,
                        scan.next,
                        next - 1
                    ));
                    return Ok(scan);
                }
                Err(Unresumed::NotReady(why)) => {
                    say(&format!("scan state {} not resumed now: {why}: left as it is, asked again", self.path.display()));
                    return Err(why);
                }
                Err(Unresumed::Refused(why)) => why,
            },
        };
        match self.set_aside() {
            Ok(aside) => {
                let aside = aside.map_or_else(|| "(gone)".to_string(), |p| p.display().to_string());
                say(&format!("scan state {} REFUSED: {refused}: set aside as {aside}; the scan starts again from block {from}", self.path.display()));
                Ok(fresh)
            }
            Err(e) => {
                say(&format!("scan state {} REFUSED: {refused}; {e}: never written over, asked again", self.path.display()));
                Err(format!("{refused}; {e}"))
            }
        }
    }

    /// After a pass, or a batch of windows, and at the end: a state discarded by its overlap is said and set aside
    /// beside it (not set aside: an error, nothing written over it, asked again at the next keep); then
    /// the scan is written when it read on since the state last kept, whole (a temporary 0600, synced, renamed), never
    /// while its overlap is not read again, never with `next` above its finalized block (an error, nothing written).
    pub fn keep(&mut self, scan: &Mutex<LogScan>, say: &mut dyn FnMut(&str)) -> anyhow::Result<()> {
        let state = {
            let mut s = lock(scan);
            if let Some(why) = s.discarded.take() {
                match self.set_aside() {
                    Ok(aside) => {
                        let aside = aside.map_or_else(|| "(gone)".to_string(), |p| p.display().to_string());
                        say(&format!("scan state {} REFUSED: {why}: set aside as {aside}", self.path.display()));
                    }
                    Err(e) => {
                        s.discarded = Some(why.clone());
                        anyhow::bail!("scan state {} REFUSED: {why}; {e}: nothing written over it", self.path.display());
                    }
                }
            }
            if s.overlap.is_some() || self.kept == Some(s.next) || (self.kept.is_none() && s.next == s.from) {
                return Ok(());
            }
            anyhow::ensure!(s.watched == self.binding.watched && s.from == self.binding.from, "the scan is not the one its state file is bound to");
            let fin = s.finalized.ok_or_else(|| anyhow::anyhow!("no finalized block read: the scan's state not written"))?;
            anyhow::ensure!(
                s.next <= fin.saturating_add(1),
                "the scan read up to block {}, above the finalized block {fin} its reads were bounded by: its state not written",
                s.next - 1
            );
            let b = &self.binding;
            ScanState {
                version: SCAN_STATE_VERSION,
                chain_id: b.chain_id,
                token: b.watched.token,
                old_bridge: b.watched.old_bridge,
                minter: b.watched.minter,
                bridge: b.watched.bridge,
                from: b.from,
                endpoint: b.endpoint.clone(),
                next: s.next,
                finalized: fin,
                transfers: s.transfers.iter().map(|t| SavedTransfer { block: t.block, index: t.index, from: t.from, to: t.to, value: t.value.to_string() }).collect(),
                records: s.records.iter().map(|r| SavedRecord { block: r.block, supply: r.supply.to_string(), paused_until: r.paused_until }).collect(),
                genesis: s.genesis.clone(),
            }
        };
        let next = state.next;
        let bytes = serde_json::to_vec(&ScanStateFile { sha256: state.sha256(), state })?;
        // whole or not at all: a temporary beside it (one left there removed, never written through), created 0600
        // whatever the umask, synced, renamed over the state, the directory synced
        use std::io::Write as _;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let tmp = self.path.with_extension("json.tmp");
        match std::fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => anyhow::bail!("{}: not removed: {e}", tmp.display()),
        }
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)
            .map_err(|e| anyhow::anyhow!("{}: {e}", tmp.display()))?;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(&bytes).map_err(|e| anyhow::anyhow!("{}: {e}", tmp.display()))?;
        f.sync_all().map_err(|e| anyhow::anyhow!("{}: sync: {e}", tmp.display()))?;
        drop(f);
        std::fs::rename(&tmp, &self.path).map_err(|e| anyhow::anyhow!("{} -> {}: {e}", tmp.display(), self.path.display()))?;
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::File::open(dir).and_then(|d| d.sync_all()).map_err(|e| anyhow::anyhow!("{}: sync: {e}", dir.display()))?;
        }
        self.kept = Some(next);
        Ok(())
    }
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

/// The lead's rule (iii) (20/12): `contracts` had no code at block `at` on this endpoint (asked with eth_getCode at
/// that block). Code there: refused. The audit U-01 (the lead, 20/12): an error of the call (a 429, a timeout, a pruned
/// state) is no refusal: not now, asked again.
pub fn no_code_at(rpc: &dyn BaseRpc, contracts: &[[u8; 20]], at: u64) -> Result<(), Unresumed> {
    for c in contracts {
        let code = rpc.rpc("eth_getCode", json!([hex0x(c), format!("0x{at:x}")])).map_err(|e| Unresumed::NotReady(format!("eth_getCode of 0x{} at block {at}: {e:#}", hex::encode(c))))?;
        if code.as_str() != Some("0x") {
            return Err(Unresumed::Refused(format!("0x{} has code at block {at}", hex::encode(c))));
        }
    }
    Ok(())
}

/// The lead (20/12): no root is built, signed or deposited when its deadline is passed or less than this away
/// (`depositRoot` reverts `SnapshotExpired` after it, SnapshotMinter.sol:137).
pub const DEADLINE_MARGIN_SECS: u64 = 600;

/// The deadline still open at `now`: more than [`DEADLINE_MARGIN_SECS`] away.
pub fn deadline_open(deadline: u64, now: u64) -> bool {
    now.saturating_add(DEADLINE_MARGIN_SECS) < deadline
}

/// The wait after the `n`-th failure in a row: `pause` times n, at most 10 times (the lead, 20/12: an endpoint that
/// refuses a Tor exit for minutes is asked again through the next circuits; Tor keeps one ~10 min).
pub fn retry_wait(pause: Duration, n: usize) -> Duration {
    pause * n.clamp(1, 10) as u32
}

/// The lead (19/12, after the Sepolia rehearsal): an endpoint's refusal of an `eth_getLogs` over too many blocks: HTTP
/// 413 (https://sepolia.base.org: "limited to a 200 range", -32614), drpc's 400 "ranges over 100 blocks", "requested
/// blocks" (thirdweb, -32005), "query returned more than" (too many logs); never a rate limit. The audits U-05 and U-07
/// (20/12): read on the endpoint's typed answer only ([`crate::rpc::range_refused`]), never on its URL or a block number.
/// (Moved here on 20/12: the co-signer's Scanner reads it too.)
pub fn range_too_large(e: &anyhow::Error) -> bool {
    crate::rpc::range_refused(e)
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

/// One endpoint's place in `[cosign] scan_state_dir`: the directory, its URL as given, where it is said.
type EndpointKeep = (PathBuf, String, fn(&str));

fn run_endpoint(e: &Endpoint, cfg: &ScanConfig, stop: &AtomicBool, keep: Option<EndpointKeep>) {
    let mut kept: Option<StateFile> = None;
    let mut failed = 0usize;
    while !stop.load(Ordering::SeqCst) {
        // the window before this pass (the one it is set to, before its first pass) and how far it had read
        let before = Some(e.scan.get().map_or((cfg.window, 0), |s| {
            let s = lock(s);
            (s.window, s.next)
        }));
        let pass = (|| -> anyhow::Result<Pass> {
            if e.scan.get().is_none() {
                let w = watched_of(&*e.rpc, cfg.chain_id, &cfg.minter, &cfg.bridge)?;
                let scan = match &keep {
                    None => LogScan::new(w, cfg.from, cfg.window),
                    // the lead (19/12): resumed from its state (its overlap read again first), else from the first block
                    Some((dir, url, log)) => {
                        let binding = ScanBinding { chain_id: cfg.chain_id, watched: w, from: cfg.from, endpoint: url.clone() };
                        // the audit U-01: not now (a read failed): this pass fails, the state left as it is
                        kept.insert(StateFile::new(dir, binding))
                            .start_relinking(cfg.window, None, &|at| no_code_at(&*e.rpc, &[cfg.minter, cfg.bridge], at), &mut |l| {
                                log(&format!("snapshot scan {}: {l}", e.name))
                            })
                            .map_err(|why| anyhow::anyhow!("its scan state not resumed now: {why}"))?
                    }
                };
                let _ = e.scan.set(Mutex::new(scan));
            }
            cosigner_pass(e.scan.get().expect("set"), &*e.rpc, WINDOWS_PER_PASS)
        })();
        // its state written after each pass that read on (a discarded one said and set aside)
        if let (Some(file), Some(scan), Some((_, _, log))) = (kept.as_mut(), e.scan.get(), &keep) {
            if let Err(err) = file.keep(scan, &mut |l| log(&format!("snapshot scan {}: {l}", e.name))) {
                log(&format!("snapshot scan {}: its state not written: {err:#}", e.name));
            }
        }
        let pass_failed = pass.is_err();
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
                // the lead (20/12): only a refusal of the range halves the window for good (advance halved it); a pass
                // that read on before it failed starts the count of failures in a row again
                if let (Some((window, next)), Some(scan)) = (before, e.scan.get()) {
                    let mut s = lock(scan);
                    if !range_too_large(&err) {
                        s.window = window;
                    }
                    if s.next > next {
                        failed = 0;
                    }
                }
                failed += 1;
                true
            }
        };
        if !pass_failed {
            failed = 0;
        }
        if wait {
            let until = std::time::Instant::now() + if failed > 0 { retry_wait(cfg.pause, failed) } else { cfg.pause };
            while !stop.load(Ordering::SeqCst) && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50).min(cfg.pause));
            }
        }
    }
}

/// `[cosign] scan_state_dir` (the lead, 19/12): where the scanner keeps each endpoint's scan between runs of jg-relay
/// ([`StateFile`]), bound to its endpoint's URL as given; a state resumed, refused or discarded is said with `log`.
#[derive(Clone, Debug)]
pub struct ScanKeep {
    pub dir: PathBuf,
    /// Each endpoint's URL as given, in the endpoints' order.
    pub urls: Vec<String>,
    pub log: fn(&str),
}

impl Scanner {
    /// One scan thread per endpoint (`(name, rpc)`), started now, nothing kept between runs.
    pub fn spawn(rpcs: Vec<(String, Arc<dyn BaseRpc + Send + Sync>)>, cfg: ScanConfig) -> anyhow::Result<Self> {
        Self::spawn_kept(rpcs, cfg, None)
    }

    /// [`Scanner::spawn`], each endpoint's scan kept in `keep` (`[cosign] scan_state_dir`): resumed from its state at
    /// the start, written after each pass that read on.
    pub fn spawn_kept(rpcs: Vec<(String, Arc<dyn BaseRpc + Send + Sync>)>, cfg: ScanConfig, keep: Option<ScanKeep>) -> anyhow::Result<Self> {
        if let Some(k) = &keep {
            anyhow::ensure!(k.urls.len() == rpcs.len(), "{} URLs for {} Base endpoints", k.urls.len(), rpcs.len());
        }
        let stop = Arc::new(AtomicBool::new(false));
        let mut endpoints = Vec::new();
        for (i, (name, rpc)) in rpcs.into_iter().enumerate() {
            let e = Arc::new(Endpoint { name, rpc, scan: OnceLock::new(), last_error: Mutex::new(None) });
            let (thread_e, thread_stop) = (e.clone(), stop.clone());
            let kept = keep.as_ref().map(|k| (k.dir.clone(), k.urls[i].clone(), k.log));
            std::thread::Builder::new().name(format!("snapshot-scan-{i}")).spawn(move || run_endpoint(&thread_e, &cfg, &thread_stop, kept))?;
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
