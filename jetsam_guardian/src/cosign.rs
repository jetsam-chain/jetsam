//! v1.7.4 Q-1..Q-3 ("the bridge depends only on us"): the co-signature of a checkpoint.
//!
//! The bridge accepts a checkpoint only with the signatures of `QUORUM` (3) of its five signers
//! (`JetsamBridge.submitCheckpoint`, `cosignatures`). Each signer runs next to its OWN full node and signs
//! `Cosign(parentId, checkpointId)` (EIP-712, domain "Jetsam Bridge" version "3", chain id, bridge) only when
//! every field of the checkpoint is what its own chain and its own reading of the block bodies give
//! ([`verdict`]): the proof says the checkpoint is consistent with SOME chain; the signers say it is OURS.

use std::collections::BTreeMap;

use crate::chain::{merkle_root, Chain};
use crate::checkpoint::{deposit_leaf, Checkpoint};
use crate::keccak256;
use crate::l1tx::HotKey;
use crate::relayer::{tree_of, Body};
use crate::u256;

/// `COSIGN_TYPEHASH` of the contract.
pub const COSIGN_TYPE: &str = "Cosign(bytes32 parentId,bytes32 checkpointId)";
/// `QUORUM` of the contract.
pub const QUORUM: usize = 3;
/// Number of signers of the contract.
pub const SIGNERS: usize = 5;

fn word_u64(x: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..].copy_from_slice(&x.to_be_bytes());
    w
}

fn word_addr(a: &[u8; 20]) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..].copy_from_slice(a);
    w
}

/// `domainSeparator()` of the bridge at `bridge` on chain `chain_id`.
pub fn domain_separator(chain_id: u64, bridge: &[u8; 20]) -> [u8; 32] {
    let mut pre = Vec::with_capacity(5 * 32);
    pre.extend_from_slice(&keccak256(b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"));
    pre.extend_from_slice(&keccak256(b"Jetsam Bridge"));
    pre.extend_from_slice(&keccak256(b"3"));
    pre.extend_from_slice(&word_u64(chain_id));
    pre.extend_from_slice(&word_addr(bridge));
    keccak256(&pre)
}

/// `cosignDigest(parentId, next)` of the bridge: what each signer signs.
pub fn digest(chain_id: u64, bridge: &[u8; 20], parent: &[u8; 32], cp: &Checkpoint) -> [u8; 32] {
    let mut s = Vec::with_capacity(3 * 32);
    s.extend_from_slice(&keccak256(COSIGN_TYPE.as_bytes()));
    s.extend_from_slice(parent);
    s.extend_from_slice(&cp.id());
    let struct_hash = keccak256(&s);
    let mut pre = Vec::with_capacity(2 + 64);
    pre.extend_from_slice(b"\x19\x01");
    pre.extend_from_slice(&domain_separator(chain_id, bridge));
    pre.extend_from_slice(&struct_hash);
    keccak256(&pre)
}

/// The 65-byte signature the bridge reads (`r ‖ s ‖ v`, v in {27, 28}, low s).
pub fn sign(key: &HotKey, digest: &[u8; 32]) -> [u8; 65] {
    let (parity, r, s) = key.sign_prehash(digest);
    let mut out = [0u8; 65];
    out[..32].copy_from_slice(&r);
    out[32..64].copy_from_slice(&s);
    out[64] = 27 + parity;
    out
}

/// The signer of a 65-byte signature of `digest` (v in {27, 28}).
pub fn signer_of(digest: &[u8; 32], sig: &[u8; 65]) -> anyhow::Result<[u8; 20]> {
    anyhow::ensure!(sig[64] == 27 || sig[64] == 28, "v must be 27 or 28");
    let r: [u8; 32] = sig[..32].try_into().expect("32 bytes");
    let s: [u8; 32] = sig[32..64].try_into().expect("32 bytes");
    crate::l1tx::recover(digest, sig[64] - 27, &r, &s)
}

/// Why a signer does not sign. `NotReady`: its node or its reading is behind (asked again later, never
/// alerted alone); `Mismatch`: the checkpoint is not its chain (a field named), never signed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    NotReady(String),
    Mismatch(&'static str),
}

impl Refusal {
    pub fn code(&self) -> String {
        match self {
            Refusal::NotReady(why) => format!("NOT_READY {why}"),
            Refusal::Mismatch(field) => format!("MISMATCH {field}"),
        }
    }
}

/// Whether this signer signs `cp`, against its own `chain` (headers from its own node, bridge genesis
/// locked at `gl`) and its own `index` of block bodies (the relayer's archive): the tip and locked blocks,
/// their works, the headers digest and the anchor root are its chain's; every body of `]gl ; L]` but the
/// heights `omitted` was read by it, and their deposits, in chain order, make the deposit root and count.
pub fn verdict(chain: &Chain, index: &BTreeMap<u64, Body>, gl: u64, cp: &Checkpoint, omitted: &[u64]) -> Result<(), Refusal> {
    let (t, l) = (cp.height, cp.locked_height);
    if t > chain.tip_height() {
        return Err(Refusal::NotReady(format!("tip {t} above this node's chain ({})", chain.tip_height())));
    }
    if l <= gl {
        return Err(Refusal::Mismatch("lockedHeight"));
    }
    if chain.id_at(t) != Some(cp.tip_block_id) {
        return Err(Refusal::Mismatch("tipBlockId"));
    }
    if chain.locked_height(t) != Some(l) {
        return Err(Refusal::Mismatch("lockedHeight"));
    }
    if chain.id_at(l) != Some(cp.locked_block_id) {
        return Err(Refusal::Mismatch("lockedBlockId"));
    }
    if chain.work_at(t).map(|w| u256::to_be(&w)) != Some(cp.cum_work) {
        return Err(Refusal::Mismatch("cumWork"));
    }
    if chain.work_at(l).map(|w| u256::to_be(&w)) != Some(cp.locked_cum_work) {
        return Err(Refusal::Mismatch("lockedCumWork"));
    }
    if chain.headers_digest(l) != Some(cp.headers_digest) {
        return Err(Refusal::Mismatch("headersDigest"));
    }
    if chain.anchor_root(gl, l) != Some(cp.anchor_root) {
        return Err(Refusal::Mismatch("anchorRoot"));
    }
    if omitted.iter().any(|h| *h <= gl || *h > l) {
        return Err(Refusal::Mismatch("omitted"));
    }
    for h in gl + 1..=l {
        if omitted.contains(&h) {
            continue;
        }
        // read (deposits known, none for a coinbase-only block), or acknowledged by an operator as the relayer
        // does (D41); a missing or unreadable body, or another chain's, is not
        match index.get(&h) {
            Some(Body::Missing { .. } | Body::Unreadable { .. }) | None => {
                return Err(Refusal::NotReady(format!("body of block {h} not read")));
            }
            Some(b) if chain.id_at(h) != Some(b.block_id()) => {
                return Err(Refusal::NotReady(format!("body of block {h} read for another block")));
            }
            Some(_) => {}
        }
    }
    let found = index
        .iter()
        .filter_map(|(h, b)| match b {
            Body::Read { deposits, .. } if !deposits.is_empty() => Some((*h, deposits.clone())),
            _ => None,
        })
        .collect();
    let (deposits, _) = tree_of(&found, gl, l, omitted);
    if deposits.len() as u64 != cp.deposit_count {
        return Err(Refusal::Mismatch("depositCount"));
    }
    let leaves: Vec<[u8; 32]> = deposits.iter().map(deposit_leaf).collect();
    if merkle_root(&leaves) != cp.deposit_root {
        return Err(Refusal::Mismatch("depositRoot"));
    }
    Ok(())
}

// ---------------------------------------------------------------- I1 (17/12): past R, only this node's 1.7.4 branch

/// The lowest node version a co-signer signs a point past R on.
pub const MIN_NODE_VERSION_PAST_R: (u64, u64, u64) = (1, 7, 4);

/// What a co-signer reads on its own node for a point whose tip is at or past R (the frozen proof program checks
/// neither the 1.7.4 coinbase tag nor the R pins: the co-signer does, on its own node).
pub trait OwnNode {
    /// The version its node says (`getChainInfo.node_version`); `None`: a node before 1.7.4 says none.
    fn version(&mut self) -> anyhow::Result<Option<String>>;
    /// Whether block `height` (id `id` on this co-signer's chain) carries the coinbase tag in force at its height
    /// (`jetsam_chain::consensus::validation::coinbase_version_tag_carried`; `None`: no tag in force there).
    fn tag(&mut self, height: u64, id: &[u8; 32]) -> anyhow::Result<Option<bool>>;
}

/// R for the co-signer's bridge, and the id of the block at R it last found tagged (read once per id).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PastR {
    pub r: Option<u64>,
    /// The build's R crossing pins (R − 1, R) once declared (`params::V1_7_4_CROSSING_PINS`).
    pub pins: Option<([u8; 32], [u8; 32])>,
    pub r_tagged: Option<[u8; 32]>,
}

/// `a.b.c` (anything after a `-` or `+` ignored) at least `min`; false for what does not read as one.
pub fn version_at_least(v: &str, min: (u64, u64, u64)) -> bool {
    let core = v.trim().trim_start_matches('v').split(['-', '+']).next().unwrap_or("");
    let n: Vec<Option<u64>> = core.split('.').map(|x| x.parse().ok()).collect();
    match n.as_slice() {
        [Some(a), Some(b), Some(c)] => (*a, *b, *c) >= min,
        _ => false,
    }
}

/// I1: a point whose tip is at or past R is signed only on this co-signer's own 1.7.4 branch: its node says 1.7.4 or
/// above (else NOT_READY, the operator told to update it), the R crossing pins once declared, and the blocks at R and
/// at the tip carry the 1.7.4 coinbase tag (a 1.7.3 node's branch does not: MISMATCH; a body not read: NOT_READY).
pub fn check_past_r(chain: &Chain, cp: &Checkpoint, past: &mut PastR, node: &mut dyn OwnNode) -> Result<(), Refusal> {
    let Some(r) = past.r else { return Ok(()) };
    if cp.height < r {
        return Ok(());
    }
    match node.version() {
        Err(e) => return Err(Refusal::NotReady(format!("this co-signer's node did not say its version: {e:#}"))),
        Ok(v) if !v.as_deref().is_some_and(|v| version_at_least(v, MIN_NODE_VERSION_PAST_R)) => {
            return Err(Refusal::NotReady(format!(
                "this co-signer's node says version {}: a point past R (height {r}) is signed only on a 1.7.4 node or above: update it to 1.7.4",
                v.as_deref().unwrap_or("(none, before 1.7.4)")
            )))
        }
        Ok(_) => {}
    }
    if let Some((before, at)) = past.pins {
        if chain.id_at(r - 1) != Some(before) || chain.id_at(r) != Some(at) {
            return Err(Refusal::Mismatch("the R crossing pins"));
        }
    }
    let r_id = chain.id_at(r).ok_or_else(|| Refusal::NotReady(format!("block {r} (R) not in this node's chain")))?;
    if past.r_tagged != Some(r_id) {
        tagged(node, r, &r_id, "the block at R does not carry the 1.7.4 coinbase tag")?;
        past.r_tagged = Some(r_id);
    }
    tagged(node, cp.height, &cp.tip_block_id, "the tip block does not carry the 1.7.4 coinbase tag")
}

/// Whether `raw`, the bytes a node serves at `height`, are the block `id` and carry the coinbase tag in force,
/// read against its parent's header bytes `parent_raw` (this co-signer's own chain).
pub fn block_tag_from_bytes(raw: &[u8], id: &[u8; 32], parent_raw: &[u8]) -> anyhow::Result<Option<bool>> {
    let block = jetsam_chain::block::Block::from_bytes(raw).map_err(|e| anyhow::anyhow!("block bytes: {e:?}"))?;
    anyhow::ensure!(jetsam_chain::block_header::block_id(&block.header) == *id, "the bytes served are not the block 0x{}", hex::encode(id));
    let root = jetsam_chain::block::try_compute_tx_root(&block.transactions).map_err(|e| anyhow::anyhow!("block body: {e:?}"))?;
    anyhow::ensure!(root == block.header.tx_root, "the body served does not match block 0x{}'s tx_root", hex::encode(id));
    let parent = jetsam_chain::block_header::BlockHeader::decode(&mut &parent_raw[..]).map_err(|e| anyhow::anyhow!("parent header: {e:?}"))?;
    jetsam_chain::consensus::validation::coinbase_version_tag_carried(&block, &parent).map_err(|e| anyhow::anyhow!("block {}: {e:?}", block.header.height))
}

/// [`OwnNode`] over this co-signer's configured nodes and its chain: the LOWEST version any of them says (each must
/// be 1.7.4 or above), and the block from the first node that serves its bytes.
pub struct Nodes<'a> {
    pub nodes: &'a [crate::rpc::NodeClient],
    pub chain: &'a Chain,
}

impl OwnNode for Nodes<'_> {
    fn version(&mut self) -> anyhow::Result<Option<String>> {
        anyhow::ensure!(!self.nodes.is_empty(), "no node configured");
        let mut lowest: Option<Option<String>> = None;
        for n in self.nodes {
            let v = n.call("getChainInfo", serde_json::json!([]))?["node_version"].as_str().map(str::to_string);
            let below = !v.as_deref().is_some_and(|v| version_at_least(v, MIN_NODE_VERSION_PAST_R));
            if below || lowest.is_none() {
                lowest = Some(v);
                if below {
                    break;
                }
            }
        }
        Ok(lowest.flatten())
    }

    fn tag(&mut self, height: u64, id: &[u8; 32]) -> anyhow::Result<Option<bool>> {
        let parent = self.chain.header_at(height.saturating_sub(1)).ok_or_else(|| anyhow::anyhow!("no header {} in this chain", height.saturating_sub(1)))?;
        let mut last = anyhow::anyhow!("no node serves block {height}");
        for n in self.nodes {
            match n.raw_block(height) {
                Ok(Some(raw)) => match block_tag_from_bytes(&raw, id, &parent.raw) {
                    Ok(t) => return Ok(t),
                    Err(e) => last = e,
                },
                Ok(None) => {}
                Err(e) => last = e,
            }
        }
        Err(last)
    }
}

fn tagged(node: &mut dyn OwnNode, height: u64, id: &[u8; 32], mismatch: &'static str) -> Result<(), Refusal> {
    match node.tag(height, id) {
        Ok(Some(true)) => Ok(()),
        Ok(_) => Err(Refusal::Mismatch(mismatch)),
        Err(e) => Err(Refusal::NotReady(format!("body of block {height} not read for its coinbase tag: {e:#}"))),
    }
}

// ---------------------------------------------------------------- the co-signer's service (jg-relay cosign_only)

/// What a collector asks (`POST /cosign`, JSON): the bridge and chain it collects for (checked against the
/// co-signer's own configuration, never taken from the request), the parent and the checkpoint, and the deposit
/// blocks the point leaves out of its window (C1).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub bridge: String,
    pub chain_id: u64,
    #[serde(with = "crate::checkpoint::hex32")]
    pub parent: [u8; 32],
    pub checkpoint: Checkpoint,
    #[serde(default)]
    pub omitted: Vec<u64>,
}

/// The answer: a signature (`signer`, `signature` 65 bytes hex) or a refusal (its code).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Response {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

impl Response {
    fn refused(code: String) -> Self {
        Response { signer: None, signature: None, refusal: Some(code) }
    }
}

/// The co-signer's answer to `req`: its own `chain_id` and `bridge` (the request must name them), its chain read
/// up to its node's tip (`caught_up`), the bridge genesis's locked height `gl` (None: no genesis yet).
#[allow(clippy::too_many_arguments)]
pub fn answer(
    key: &dyn Cosigner,
    chain_id: u64,
    bridge: &[u8; 20],
    chain: &Chain,
    index: &BTreeMap<u64, Body>,
    gl: Option<u64>,
    caught_up: bool,
    req: &Request,
    past: &mut PastR,
    node: &mut dyn OwnNode,
) -> Response {
    let asked = crate::fill::parse20(&req.bridge).ok();
    if asked != Some(*bridge) || req.chain_id != chain_id {
        return Response::refused("MISMATCH bridge or chain id".into());
    }
    let Some(gl) = gl else { return Response::refused(Refusal::NotReady("no bridge genesis yet".into()).code()) };
    if !caught_up {
        return Response::refused(Refusal::NotReady("this node's chain is still being read".into()).code());
    }
    match verdict(chain, index, gl, &req.checkpoint, &req.omitted).and_then(|()| check_past_r(chain, &req.checkpoint, past, node)) {
        Ok(()) => match key.sign_digest(&digest(chain_id, bridge, &req.parent, &req.checkpoint)) {
            Ok(sig) => Response {
                signer: Some(format!("0x{}", hex::encode(key.address()))),
                signature: Some(format!("0x{}", hex::encode(sig))),
                refusal: None,
            },
            Err(e) => Response::refused(Refusal::NotReady(format!("the signing thread: {e:#}")).code()),
        },
        Err(r) => Response::refused(r.code()),
    }
}

// ---------------------------------------------------------------- v1.7.4 G2: the snapshot

/// `SNAPSHOT_TYPEHASH` of `SnapshotMinter` (security review F4, decisions of 17/12: N_G read in the transaction, no
/// longer signed; the co-signers sign the list, its total and a deadline).
pub const SNAPSHOT_TYPE: &str = "Snapshot(bytes32 holders,uint256 listedTotal,uint64 deadline)";
/// `MAX_SNAPSHOT_HOLDERS` of `SnapshotMinter`.
pub const MAX_SNAPSHOT_HOLDERS: usize = 256;
/// `SNAPSHOT_TOLERANCE` of `SnapshotMinter` (1 wJTM in µJTM): the list may leave out at most this much of the supply.
pub const SNAPSHOT_TOLERANCE: u128 = 1_000_000;
/// A deadline is signed at most this far after the Base block read (Base time, never this host's clock).
pub const SNAPSHOT_DEADLINE_MAX_SECS: u64 = 2 * 3600;

fn word_u128(x: u128) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[16..].copy_from_slice(&x.to_be_bytes());
    w
}

/// `snapshotDigest(holders, listedTotal, deadline)` of the bridge's `SnapshotMinter`: the bridge's domain,
/// `abi.encodePacked(holders)` one word per address.
pub fn snapshot_digest(chain_id: u64, bridge: &[u8; 20], holders: &[[u8; 20]], listed_total: u128, deadline: u64) -> [u8; 32] {
    let packed: Vec<u8> = holders.iter().flat_map(word_addr).collect();
    let mut s = Vec::with_capacity(4 * 32);
    s.extend_from_slice(&keccak256(SNAPSHOT_TYPE.as_bytes()));
    s.extend_from_slice(&keccak256(&packed));
    s.extend_from_slice(&word_u128(listed_total));
    s.extend_from_slice(&word_u64(deadline));
    let mut pre = Vec::with_capacity(2 + 64);
    pre.extend_from_slice(b"\x19\x01");
    pre.extend_from_slice(&domain_separator(chain_id, bridge));
    pre.extend_from_slice(&keccak256(&s));
    keccak256(&pre)
}

/// The snapshot's request (G, after R): the old wJTM's holders, ascending, the sum of their balances
/// (`listed_total`, µJTM, decimal) and the deadline (Base time). The contract reads N_G, the balances and the supply
/// in the same transaction; the co-signer checks the list itself first ([`check_snapshot_on_base`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotRequest {
    pub bridge: String,
    pub chain_id: u64,
    pub holders: Vec<String>,
    pub listed_total: String,
    pub deadline: u64,
}

/// What the co-signer read on Base at ONE block to check a snapshot list (security review F4/F5): that block and
/// its time, whether the old bridge is paused there, the old wJTM's supply, the balances (of the listed addresses
/// and of every address it ever saw receive old wJTM), and those addresses (its `Transfer` logs from the old wJTM's
/// first block up to that block).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotView {
    pub block: u64,
    pub time: u64,
    pub old_paused: bool,
    pub total_supply: u128,
    pub balances: BTreeMap<[u8; 20], u128>,
    pub known: std::collections::BTreeSet<[u8; 20]>,
}

/// The co-signer's own check of a snapshot list against what it read on Base (lead's decision 17/12, closes the
/// review's F5): (v) the old bridge paused at the block read; the deadline after that block's time and at most
/// [`SNAPSHOT_DEADLINE_MAX_SECS`] after it; (ii) the listed balances sum to `listed_total`; (iii) `listed_total` +
/// 1 wJTM covers the supply; (iv) no address that ever received old wJTM and holds some is left out.
pub fn check_snapshot_on_base(holders: &[[u8; 20]], listed_total: u128, deadline: u64, v: &SnapshotView) -> Result<(), String> {
    if !v.old_paused {
        return Err(format!("MISMATCH the old bridge is not paused at Base block {}", v.block));
    }
    if deadline <= v.time || deadline > v.time.saturating_add(SNAPSHOT_DEADLINE_MAX_SECS) {
        return Err(format!(
            "MISMATCH deadline {deadline}: after Base block {}'s time {} and at most {SNAPSHOT_DEADLINE_MAX_SECS} s after it",
            v.block, v.time
        ));
    }
    let mut sum: u128 = 0;
    for h in holders {
        let Some(b) = v.balances.get(h) else { return Err(Refusal::NotReady(format!("the balance of 0x{} at Base block {} was not read", hex::encode(h), v.block)).code()) };
        sum = sum.saturating_add(*b);
    }
    if sum != listed_total {
        return Err(format!("MISMATCH listed_total {listed_total}: the listed balances sum to {sum} at Base block {}", v.block));
    }
    if listed_total.saturating_add(SNAPSHOT_TOLERANCE) < v.total_supply {
        return Err(format!("MISMATCH listed_total {listed_total} + 1 wJTM is below the old wJTM's supply {} at Base block {}", v.total_supply, v.block));
    }
    let listed: std::collections::BTreeSet<&[u8; 20]> = holders.iter().collect();
    for k in &v.known {
        if listed.contains(k) {
            continue;
        }
        match v.balances.get(k) {
            Some(0) => {}
            Some(b) => return Err(format!("MISMATCH 0x{} holds {b} µJTM at Base block {} and is not listed", hex::encode(k), v.block)),
            None => return Err(Refusal::NotReady(format!("the balance of 0x{} at Base block {} was not read", hex::encode(k), v.block)).code()),
        }
    }
    Ok(())
}

/// Every address that ever received the old wJTM (`Transfer` logs, topic 2), read from the old wJTM's first block on,
/// in windows; the co-signer's (iv): an address holding old wJTM that a snapshot list leaves out is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HolderScan {
    pub token: [u8; 20],
    /// The next block to read (every block below is read).
    pub next: u64,
    pub seen: std::collections::BTreeSet<[u8; 20]>,
}

/// `Transfer(address,address,uint256)`.
pub const TRANSFER_TOPIC: &str = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef";
/// Blocks per `eth_getLogs` of the scan, and windows read per step.
pub const HOLDER_SCAN_WINDOW: u64 = 10_000;
pub const HOLDER_SCAN_WINDOWS_PER_STEP: usize = 50;

impl HolderScan {
    pub fn new(token: [u8; 20], from: u64) -> Self {
        Self { token, next: from, seen: Default::default() }
    }

    /// Reads on up to `upto` (included), at most `windows` windows: `receivers(from, to)` gives the receivers of the
    /// `Transfer` logs in `from..=to` (an error stops here, nothing skipped). True when `upto` is reached.
    pub fn advance(&mut self, upto: u64, windows: usize, receivers: &mut dyn FnMut(u64, u64) -> anyhow::Result<Vec<[u8; 20]>>) -> anyhow::Result<bool> {
        for _ in 0..windows {
            if self.next > upto {
                break;
            }
            let to = upto.min(self.next.saturating_add(HOLDER_SCAN_WINDOW - 1));
            for a in receivers(self.next, to)? {
                if a != [0u8; 20] {
                    self.seen.insert(a);
                }
            }
            self.next = to + 1;
        }
        Ok(self.next > upto)
    }
}

/// The snapshot minter of the rotation to `bridge` (the co-signer reads the old wJTM and the old bridge from it).
pub fn snapshot_minter(rotations: &[jetsam_chain::consensus::destination::state::BridgeRotation], bridge: &[u8; 20]) -> Option<[u8; 20]> {
    rotations.iter().find(|r| r.bridge.address == *bridge).and_then(|r| r.snapshot_minter)
}

/// R for `bridge` in a build's bridge table: the height of the rotation to it that keeps the old bridge's fast lane
/// (a snapshot minter); None: this build switches to no such bridge.
pub fn switch_height(rotations: &[jetsam_chain::consensus::destination::state::BridgeRotation], bridge: &[u8; 20]) -> Option<u64> {
    rotations.iter().find(|r| r.bridge.address == *bridge && r.snapshot_minter.is_some()).map(|r| r.height)
}

/// The co-signer's answer to a snapshot request: signed only from R on (`tip`, its own node's, at or above `r`),
/// caught up, for its own chain and bridge, with a list the contract takes and that holds against what this co-signer
/// read on Base itself (`base`, [`check_snapshot_on_base`]; an error: not read, NOT_READY).
#[allow(clippy::too_many_arguments)]
pub fn answer_snapshot(
    key: &dyn Cosigner,
    chain_id: u64,
    bridge: &[u8; 20],
    tip: u64,
    r: Option<u64>,
    caught_up: bool,
    req: &SnapshotRequest,
    base: &Result<SnapshotView, String>,
) -> Response {
    if crate::fill::parse20(&req.bridge).ok() != Some(*bridge) || req.chain_id != chain_id {
        return Response::refused("MISMATCH bridge or chain id".into());
    }
    let Some(r) = r else { return Response::refused("MISMATCH this build switches to no snapshot of this bridge".into()) };
    if !caught_up {
        return Response::refused(Refusal::NotReady("this node's chain is still being read".into()).code());
    }
    if tip < r {
        return Response::refused(Refusal::NotReady(format!("before R: this node's tip {tip} is below the switch height {r}")).code());
    }
    let holders: Option<Vec<[u8; 20]>> = req.holders.iter().map(|h| crate::fill::parse20(h).ok()).collect();
    let Some(holders) = holders else { return Response::refused("MISMATCH holders: not addresses".into()) };
    if holders.is_empty() || holders.len() > MAX_SNAPSHOT_HOLDERS || holders[0] == [0u8; 20] || holders.windows(2).any(|w| w[0] >= w[1]) {
        return Response::refused("MISMATCH holders: 1 to 256 non-zero addresses, strictly ascending".into());
    }
    let Ok(listed_total) = req.listed_total.parse::<u128>() else { return Response::refused("MISMATCH listed_total: not a decimal amount".into()) };
    let view = match base {
        Ok(v) => v,
        Err(e) => return Response::refused(Refusal::NotReady(format!("Base not read: {e}")).code()),
    };
    if let Err(why) = check_snapshot_on_base(&holders, listed_total, req.deadline, view) {
        return Response::refused(why);
    }
    match key.sign_digest(&snapshot_digest(chain_id, bridge, &holders, listed_total, req.deadline)) {
        Ok(sig) => Response { signer: Some(format!("0x{}", hex::encode(key.address()))), signature: Some(format!("0x{}", hex::encode(sig))), refusal: None },
        Err(e) => Response::refused(Refusal::NotReady(format!("the signing thread: {e:#}")).code()),
    }
}

// ---------------------------------------------------------------- v1.7.4 G4: the cold key, by hand

/// What the cold key (epyc1) is asked to sign by hand: the request file the collector wrote, a checkpoint's or the
/// snapshot's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ManualRequest {
    Checkpoint(Request),
    Snapshot(SnapshotRequest),
}

/// The request file: the snapshot's shape, else a checkpoint's (both refuse unknown fields).
pub fn parse_manual(bytes: &[u8]) -> anyhow::Result<ManualRequest> {
    if let Ok(s) = serde_json::from_slice::<SnapshotRequest>(bytes) {
        return Ok(ManualRequest::Snapshot(s));
    }
    serde_json::from_slice::<Request>(bytes)
        .map(ManualRequest::Checkpoint)
        .map_err(|e| anyhow::anyhow!("neither a checkpoint's nor the snapshot's request: {e}"))
}

/// The digest a request asks to sign (the collector's file names carry it).
pub fn manual_digest(req: &ManualRequest) -> anyhow::Result<[u8; 32]> {
    match req {
        ManualRequest::Checkpoint(r) => Ok(digest(r.chain_id, &crate::fill::parse20(&r.bridge)?, &r.parent, &r.checkpoint)),
        ManualRequest::Snapshot(s) => {
            let holders = s.holders.iter().map(|h| crate::fill::parse20(h)).collect::<anyhow::Result<Vec<_>>>()?;
            let total = s.listed_total.parse::<u128>().map_err(|_| anyhow::anyhow!("listed_total: not a decimal amount"))?;
            Ok(snapshot_digest(s.chain_id, &crate::fill::parse20(&s.bridge)?, &holders, total, s.deadline))
        }
    }
}

/// What the operator reads before typing OUI (in French: the operator reads no English).
pub fn summary_fr(req: &ManualRequest) -> String {
    let d = manual_digest(req).map(hex::encode).unwrap_or_else(|e| format!("illisible ({e:#})"));
    match req {
        ManualRequest::Checkpoint(r) => format!(
            "Point de contrôle du pont {} (chaîne {}) :\n  hauteur {}, hauteur verrouillée {}, {} dépôt(s)\n  racine des dépôts 0x{}\n  \
             point parent 0x{}\n  ce point 0x{}\n  blocs de dépôt laissés hors fenêtre : {}\n\
             Vérifié sur le nœud de CETTE machine : c'est notre chaîne.\nCe qui sera signé : 0x{d}",
            r.bridge,
            r.chain_id,
            r.checkpoint.height,
            r.checkpoint.locked_height,
            r.checkpoint.deposit_count,
            hex::encode(r.checkpoint.deposit_root),
            hex::encode(r.parent),
            hex::encode(r.checkpoint.id()),
            if r.omitted.is_empty() { "aucun".to_string() } else { format!("{:?}", r.omitted) }
        ),
        ManualRequest::Snapshot(s) => format!(
            "Photo de l'ancien wJTM pour le pont {} (chaîne {}) :\n  {} détenteurs, total listé {} µJTM, valable jusqu'à {} (heure Base)\n  \
             premier 0x…{}, dernier 0x…{}\n\
             Vérifié sur le nœud de CETTE machine (la hauteur R est atteinte) et sur Base : ancien pont en pause, soldes,\n\
             total, offre, aucun détenteur oublié. Le contrat lit lui-même N_G.\nCe qui sera signé : 0x{d}",
            s.bridge,
            s.chain_id,
            s.holders.len(),
            s.listed_total,
            s.deadline,
            s.holders.first().map(|h| h.trim_start_matches("0x").chars().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<String>()).unwrap_or_default(),
            s.holders.last().map(|h| h.trim_start_matches("0x").chars().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<String>()).unwrap_or_default(),
        ),
    }
}

/// A signer that asks the operator first: `confirm` is called only when every check passed (the service signs only
/// then), and the key signs only if it says yes.
struct Confirmed<'a> {
    key: &'a dyn Cosigner,
    summary: String,
    confirm: std::cell::RefCell<&'a mut dyn FnMut(&str) -> bool>,
}

impl Cosigner for Confirmed<'_> {
    fn address(&self) -> [u8; 20] {
        self.key.address()
    }

    fn sign_digest(&self, digest: &[u8; 32]) -> anyhow::Result<[u8; 65]> {
        anyhow::ensure!((self.confirm.borrow_mut())(&self.summary), "the operator did not confirm");
        self.key.sign_digest(digest)
    }
}

/// `jg-relay cosign --manual`: the service's answer (the same checks against this machine's own chain), the operator
/// asked once they pass. `r`: the build's R for this bridge ([`switch_height`]).
#[allow(clippy::too_many_arguments)]
pub fn answer_manual(
    key: &dyn Cosigner,
    chain_id: u64,
    bridge: &[u8; 20],
    chain: &Chain,
    index: &BTreeMap<u64, Body>,
    gl: Option<u64>,
    caught_up: bool,
    r: Option<u64>,
    req: &ManualRequest,
    base: &Result<SnapshotView, String>,
    node: &mut dyn OwnNode,
    confirm: &mut dyn FnMut(&str) -> bool,
) -> Response {
    let c = Confirmed { key, summary: summary_fr(req), confirm: std::cell::RefCell::new(confirm) };
    match req {
        ManualRequest::Checkpoint(q) => answer(&c, chain_id, bridge, chain, index, gl, caught_up, q, &mut PastR { r, pins: jetsam_chain::consensus::params::V1_7_4_CROSSING_PINS, r_tagged: None }, node),
        ManualRequest::Snapshot(s) => answer_snapshot(&c, chain_id, bridge, chain.tip_height(), r, caught_up, s, base),
    }
}

/// The end of `cosign --manual`: a refusal said in French (nothing written); a signature of `digest` by `address`
/// written to `out`, a NEW file (never over one).
pub fn finish_manual(a: &Response, digest: &[u8; 32], address: &[u8; 20], out: &std::path::Path) -> anyhow::Result<()> {
    let Some(sig) = &a.signature else {
        let code = a.refusal.clone().unwrap_or_default();
        let why = if code.starts_with("MISMATCH") {
            "ce n'est PAS notre chaîne (ou pas notre pont) : ne jamais signer"
        } else if code.contains("did not confirm") {
            "tu n'as pas tapé OUI"
        } else {
            "le nœud de cette machine n'est pas prêt : réessayer plus tard"
        };
        anyhow::bail!("NON signé : {why} ({code})");
    };
    let bytes: [u8; 65] = hex::decode(sig.trim_start_matches("0x"))?.try_into().map_err(|_| anyhow::anyhow!("not a 65-byte signature"))?;
    anyhow::ensure!(signer_of(digest, &bytes)? == *address, "the signature is not this key's over this request's digest");
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(out).map_err(|e| anyhow::anyhow!("{}: {e}: rien n'est écrasé", out.display()))?;
    std::io::Write::write_all(&mut f, format!("{sig}\n").as_bytes())?;
    Ok(())
}

/// What signs a co-signature: the co-signer's [`LockedSigner`] (jg-relay), a [`HotKey`] in tests.
pub trait Cosigner {
    fn address(&self) -> [u8; 20];
    fn sign_digest(&self, digest: &[u8; 32]) -> anyhow::Result<[u8; 65]>;
}

impl Cosigner for HotKey {
    fn address(&self) -> [u8; 20] {
        HotKey::address(self)
    }
    fn sign_digest(&self, digest: &[u8; 32]) -> anyhow::Result<[u8; 65]> {
        Ok(sign(self, digest))
    }
}

/// The stack of the co-signer's signing thread: locked whole (an ECDSA nonce is as secret as the key).
pub const SIGNER_STACK_BYTES: usize = 128 * 1024;

type SignRequest = ([u8; 32], std::sync::mpsc::SyncSender<[u8; 65]>);

/// v1.7.4 (cosign_only, the operator's decision (c)): the co-signing key read, held and used in one thread whose whole
/// stack is locked (`mlock`), in a heap slot locked before the key is written to it; nothing else of the process is
/// locked (no `mlockall`). The key's scalar is zeroed when the thread ends (`ecdsa::SigningKey` drops with
/// `zeroize`). A lock refused is no start, with no way around it.
pub struct LockedSigner {
    address: [u8; 20],
    requests: Option<std::sync::mpsc::Sender<SignRequest>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LockedSigner {
    pub fn spawn(key_file: &std::path::Path) -> anyhow::Result<Self> {
        Self::spawn_with(key_file, crate::harden::lock_this_threads_stack, crate::harden::lock_region)
    }

    /// [`LockedSigner::spawn`] with its two locks given (a test makes one refuse).
    pub fn spawn_with(
        key_file: &std::path::Path,
        lock_stack: fn() -> std::io::Result<usize>,
        lock: fn(*const u8, usize) -> std::io::Result<()>,
    ) -> anyhow::Result<Self> {
        let path = key_file.to_path_buf();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<[u8; 20], String>>(1);
        let (requests, inbox) = std::sync::mpsc::channel::<SignRequest>();
        let thread = std::thread::Builder::new().name("cosign-key".into()).stack_size(SIGNER_STACK_BYTES).spawn(move || {
            if let Err(e) = lock_stack() {
                let _ = ready_tx.send(Err(format!("mlock of the signing thread's stack refused: {e}")));
                return;
            }
            let mut slot = Box::<HotKey>::new_uninit();
            if let Err(e) = lock(slot.as_ptr().cast(), std::mem::size_of::<HotKey>()) {
                let _ = ready_tx.send(Err(format!("mlock of the key's page refused: {e}")));
                return;
            }
            let key = match HotKey::load(&path) {
                Ok(k) => k,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("{e:#}")));
                    return;
                }
            };
            slot.write(key);
            // SAFETY: written just above.
            let key = unsafe { slot.assume_init() };
            let _ = ready_tx.send(Ok(key.address()));
            while let Ok((d, reply)) = inbox.recv() {
                let _ = reply.send(sign(&key, &d));
            }
        })?;
        let address = match ready_rx.recv() {
            Ok(Ok(a)) => a,
            Ok(Err(e)) => {
                let _ = thread.join();
                anyhow::bail!(
                    "{e}: the co-signer does not start (RLIMIT_MEMLOCK must be at least {} KiB: its signing stack and the key's \
                     pages, two if the key spans them; or grant CAP_IPC_LOCK)",
                    SIGNER_STACK_BYTES / 1024 + 8
                );
            }
            Err(_) => anyhow::bail!("the signing thread ended before its key was read"),
        };
        Ok(LockedSigner { address, requests: Some(requests), thread: Some(thread) })
    }
}

impl Cosigner for LockedSigner {
    fn address(&self) -> [u8; 20] {
        self.address
    }
    fn sign_digest(&self, digest: &[u8; 32]) -> anyhow::Result<[u8; 65]> {
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        self.requests.as_ref().ok_or_else(|| anyhow::anyhow!("signer stopped"))?.send((*digest, reply)).map_err(|_| anyhow::anyhow!("the signing thread ended"))?;
        answer.recv().map_err(|_| anyhow::anyhow!("the signing thread ended"))
    }
}

impl Drop for LockedSigner {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The largest request body read (a request is well under 2 KiB).
pub const MAX_REQUEST_BYTES: usize = 16 * 1024;

/// The body of one `POST /cosign` (HTTP/1.x, `Content-Length`), bounded: headers at most 8 KiB, the body at most
/// [`MAX_REQUEST_BYTES`]; anything else is an error (the connection is answered 400 and closed).
pub fn read_request<R: std::io::Read>(r: &mut R) -> anyhow::Result<Vec<u8>> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        anyhow::ensure!(head.len() < 8 * 1024, "headers too long");
        anyhow::ensure!(r.read(&mut byte)? == 1, "connection closed in the headers");
        head.push(byte[0]);
    }
    let text = std::str::from_utf8(&head)?;
    let mut lines = text.split("\r\n");
    let first = lines.next().unwrap_or_default();
    anyhow::ensure!(first.starts_with("POST /cosign HTTP/1."), "only POST /cosign");
    let mut len = None;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = Some(v.trim().parse::<usize>()?);
            }
        }
    }
    let len = len.ok_or_else(|| anyhow::anyhow!("no Content-Length"))?;
    anyhow::ensure!(len <= MAX_REQUEST_BYTES, "body too long");
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok(body)
}

/// A complete HTTP response (`status` 200 or 400) carrying `json`, connection closed.
pub fn http_response(status: u16, json: &str) -> Vec<u8> {
    let reason = if status == 200 { "OK" } else { "Bad Request" };
    format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}", json.len())
        .into_bytes()
}

#[cfg(test)]
#[path = "cosign_tests.rs"]
mod tests;
