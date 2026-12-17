// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.
//! JSON response types for the Jetsam RPC API.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Chain types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainInfo {
    pub height: u64,
    pub best_hash: String,
    pub difficulty_target: String,
    pub active_slot_count: u64,
    pub log_slots: u32,
    /// Exact sum of all live UTXO values, encoded as a decimal string so the
    /// JSON boundary never loses precision.
    pub circulating_supply_micro_jtm: String,
    /// Health of the chain database file and of its volume. Absent from
    /// nodes before this field, and when the figures cannot be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageHealthInfo>,
    /// v1.7.4 (I1): this node's software version (`1.7.4`); absent from the nodes before it. A bridge co-signer
    /// signs a point past R only on a node that says 1.7.4 or above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_version: Option<String>,
}

/// `getChainInfo.storage`: the chain database file and its volume, in bytes.
/// `gc_free_bytes` are pages the file keeps free for reuse; when they are
/// most of `file_bytes`, `jetsam --compact-db` (node stopped) gives them back
/// to the disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageHealthInfo {
    pub file_bytes: u64,
    pub live_bytes: u64,
    pub gc_free_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_available_bytes: Option<u64>,
}

impl From<&jetsam_chain::storage::DbHealth> for StorageHealthInfo {
    fn from(health: &jetsam_chain::storage::DbHealth) -> Self {
        Self {
            file_bytes: health.file_bytes,
            live_bytes: health.live_bytes,
            gc_free_bytes: health.gc_free_bytes,
            disk_total_bytes: health.disk_total_bytes,
            disk_used_bytes: health.disk_used_bytes,
            disk_available_bytes: health.disk_available_bytes,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotInfo {
    pub slot_index: u32,
    pub value: u64,
    /// Alloc-counter incarnation assigned when this UTXO was minted.
    pub creation_id: u64,
    pub owner: String,
    pub empty: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptVerifyResult {
    pub merkle_valid: bool,
    pub canonical: bool,
    pub confirmed: bool,
    pub error: Option<String>,
    /// Payment data reconstructed from the receipt and authenticated by its
    /// Merkle path. Present only when `merkle_valid` is true; `canonical`
    /// separately says whether the claimed root is on this node's chain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub authenticated_summary: Option<ReceiptSummaryInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptSummaryInfo {
    pub txid: String,
    pub claimed_height: u64,
    pub confirmed_unix: u64,
    pub tx_index: u16,
    pub tx_count: u16,
    pub fee_micro_jtm: u64,
    pub inputs: Vec<ReceiptInputInfo>,
    pub outputs: Vec<ReceiptOutputInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptInputInfo {
    pub slot_index: u32,
    pub owner: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptOutputInfo {
    pub slot_index: u32,
    pub amount_micro_jtm: u64,
    pub owner: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockTemplateResponse {
    /// Opaque, single-use identifier for the node-owned prepared template.
    /// The external miner cannot use it to mutate the block body or witnesses.
    pub template_id: String,
    /// Fixed 16-field Poseidon2b PoW input as hex, with the nonce field zeroed.
    /// Each field is serialized as 16 little-endian bytes. Patch the field at
    /// `nonce_field_index` with the LE u128 nonce — read the index from the
    /// response, never hardcode it. A valid nonce satisfies:
    /// `Poseidon2b(POWHDR__, patched_fields) < difficulty_target`.
    pub pow_fields_hex: String,
    /// Field index to replace with the canonical 16-byte little-endian nonce.
    pub nonce_field_index: usize,
    /// Difficulty target as 64-char little-endian hex.
    pub difficulty_target_hex: String,
    pub height: u64,
    /// Strict server-side lifetime of this template after this response is built.
    pub expires_in_seconds: u64,
    /// Total transaction count including coinbase.
    pub n_txs: usize,
    /// `true` when a valid nonce must additionally satisfy the cache-resident
    /// walk: `TowerWalk(Poseidon2b(POWHDR__, patched_fields)) < difficulty_target`.
    ///
    /// **Read this field; do not derive it from the height.** The activation
    /// height is a consensus constant of the node, not of the miner, and a miner
    /// that hardcoded it would mine an invalid chain for everyone the day it moved.
    /// Absent means `false`, so a miner built before the fork keeps working
    /// unchanged until the node tells it otherwise — and a node past the fork
    /// serving a miner that ignores this field simply rejects its nonces, which is
    /// the loud failure rather than the silent one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pow_walk: bool,
    /// Live input counts per user transaction in canonical block order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tx_input_counts: Vec<usize>,
    /// Live output counts per user transaction in canonical block order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tx_output_counts: Vec<usize>,
    /// Coinbase output value in μJTM.
    pub coinbase_value_micro_jtm: u64,
    /// Sum of user fees claimable by the miner after burned state-growth fees.
    pub claimable_fees_micro_jtm: u64,

    // --- Template self-description -----------------------------------------
    //
    // Everything below lets a pool answer "is this the same work I already
    // handed out, and how long have I got?" without guessing. All fields carry
    // `serde(default)`, so a client built against an earlier node keeps
    // deserializing these responses unchanged.
    /// Strictly increasing per node process. Two responses carrying the same
    /// sequence describe the same work; a pool compares this instead of
    /// diffing `pow_fields_hex`.
    #[serde(default)]
    pub template_seq: u64,
    /// Block id of the parent, hex. A pool detects "the tip moved" from this
    /// alone, without decoding fields 1 and 2.
    #[serde(default)]
    pub parent_id: String,
    /// The bech32m address actually sealed into the coinbase. A pool checks
    /// this is its own before handing the job to anyone.
    #[serde(default)]
    pub miner_address: String,
    /// Header timestamp. Two templates on one parent differ by it.
    #[serde(default)]
    pub timestamp: u64,
    /// `"preview"` while the proof is still being built (a submission waits),
    /// `"ready"` when a submission can be served immediately.
    #[serde(default)]
    pub state: String,
    /// Lifetime left, measured when this response was built.
    ///
    /// `expires_in_seconds` is a constant and always reports the full TTL, so a
    /// pool re-served a preview 40 s old believed it had the whole window.
    #[serde(default)]
    pub ttl_remaining_ms: u64,
    /// `ceil(2^256 / target)` in decimal — the difficulty a dashboard shows.
    #[serde(default)]
    pub difficulty: String,
}

// ---------------------------------------------------------------------------
// Wallet types
// ---------------------------------------------------------------------------

/// Local derivation metadata for one generated wallet address.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletAddressInfo {
    /// Bech32m address string.
    pub address: String,
    /// Derivation index (0 = default on first load/import).
    pub key_index: u32,
    /// Whether this is the wallet's ACTIVE address (sends spend from it;
    /// one owner per transaction is a consensus rule).
    pub is_active: bool,
}

/// Overall wallet status.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletStatus {
    /// Whether a wallet file exists.
    pub exists: bool,
    /// The ACTIVE address as bech32m, or empty string (sends spend from
    /// this address only — one owner per transaction).
    pub address: String,
    /// The active address's key index.
    pub active_index: u32,
    /// Confirmed balance of the ACTIVE address in μJTM.
    pub balance_micro_jtm: u64,
    /// Active-address balance in JTM (6 decimal places).
    pub balance_eld: f64,
    /// Number of confirmed UTXOs at the active address.
    pub utxo_count: usize,
    /// Number of derived addresses.
    pub address_count: u32,
}

/// Balance breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletBalance {
    /// Confirmed balance of the ACTIVE address (the spendable pool under
    /// the one-owner-per-tx rule).
    pub balance_micro_jtm: u64,
    pub balance_eld: f64,
    /// Number of confirmed UTXOs at the active address.
    pub utxo_count: usize,
    /// Confirmed UTXOs being spent by pending (mempool) txs.
    /// These are locked and cannot be spent again until confirmed or evicted.
    pub pending_outbound_micro_jtm: u64,
    /// Pending external outputs addressed to the ACTIVE address. Change from
    /// this same address is deliberately excluded.
    #[serde(default)]
    pub pending_incoming_micro_jtm: u64,
    /// Spendable = active balance - pending_outbound.
    pub spendable_micro_jtm: u64,
    pub spendable_eld: f64,
}

/// Info about a single UTXO.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletUtxoInfo {
    pub slot_index: u32,
    pub value_micro_jtm: u64,
    /// Alloc-counter incarnation committed alongside the amount.
    pub creation_id: u64,
    pub value_eld: f64,
    pub address: String,
    pub key_index: u32,
    pub confirmed_height: u64,
    /// True while a pending mempool transaction reserves this input.
    #[serde(default)]
    pub reserved: bool,
}

/// A historical transaction entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletHistoryEntry {
    pub tx_hash: String,
    pub height: u64,
    pub direction: String, // "sent" or "received"
    /// True only for the canonical coinbase at logical transaction zero.
    #[serde(default)]
    pub is_coinbase: bool,
    pub amount_micro_jtm: u64,
    pub amount_eld: f64,
    pub peer_address: Option<String>,
    pub timestamp: u64,
    /// Which of our own addresses was involved (received-to or sent-from address).
    pub own_address: Option<String>,
    /// Key index of the own address.
    pub own_key_index: Option<u32>,
    /// Exact block that confirmed this entry, when the wallet recorded it.
    /// Server-side input for `canonical`; not part of the JSON response.
    #[serde(skip)]
    pub block_hash: Option<[u8; 32]>,
    /// Locally mined coinbases only: false once the block lost a
    /// reorganization (the reward does not exist). Absent for payments and
    /// from older nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical: Option<bool>,
    /// Locally mined coinbases only: tip-inclusive confirmations, 0 when
    /// orphaned. Absent for payments and from older nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmations: Option<u64>,
}

/// One durable receipt for a payment whose recipient differs from its source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletReceiptInfo {
    pub txid: String,
    pub height: u64,
    pub timestamp: u64,
    pub amount_micro_jtm: u64,
    pub fee_micro_jtm: u64,
    pub peer_address: Option<String>,
    pub own_address: Option<String>,
    pub own_key_index: Option<u32>,
    pub input_count: usize,
    pub output_count: usize,
    pub receipt_bytes: usize,
}

/// Newest-first bounded page over durable payment receipts in the local
/// wallet. Same-owner consolidations do not produce receipts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletReceiptsPage {
    pub page: u32,
    pub page_size: u32,
    pub total: usize,
    pub total_pages: u32,
    pub receipts: Vec<WalletReceiptInfo>,
}

/// One block mined by this local wallet and its current canonical status.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletMinedBlockInfo {
    pub height: u64,
    pub block_hash: String,
    pub coinbase_txid: String,
    pub timestamp: u64,
    pub reward_micro_jtm: u64,
    pub reward_eld: f64,
    pub payout_address: String,
    pub payout_key_index: u32,
    /// True only while the exact locally mined block remains canonical.
    pub canonical: bool,
    /// Tip-inclusive confirmation count on the current canonical chain.
    pub confirmations: u64,
    /// Exact truth from retained storage, not an inferred height comparison.
    pub full_block_available: bool,
}

/// Bounded newest-first page of blocks mined by this local wallet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletMinedBlocksPage {
    pub page: u32,
    pub page_size: u32,
    pub total: usize,
    pub total_pages: u32,
    pub blocks: Vec<WalletMinedBlockInfo>,
}

/// Result of reloading the active owner from one verified durable snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletScanResult {
    pub found_utxos: usize,
    pub balance_micro_jtm: u64,
    pub balance_eld: f64,
    pub active_index: u32,
    pub snapshot_height: u64,
    pub snapshot_tip_hash: String,
    pub snapshot_state_root: String,
}

/// Detailed deterministic fee calculation exposed over RPC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeeBreakdownInfo {
    /// Fixed per-transaction anti-DoS component.
    pub base: u64,
    /// Small anti-DoS/prover-work component for live inputs.
    pub input: u64,
    /// Output component for created live UTXOs.
    pub output: u64,
    /// Aggregate input + output component.
    pub io: u64,
    /// Burned state-growth component for net-new live slots.
    pub state_growth: u64,
    /// Consensus-required minimum before relay floor.
    pub required_total: u64,
    /// Current relay/mempool floor applied by this node.
    pub relay_floor: u64,
    /// Required amount accepted by this node: max(required_total, relay_floor).
    pub relay_total: u64,
    /// Actual fee this estimate/transaction pays. For estimates this equals
    /// `relay_total`; for no-change wallet transactions it can be higher and
    /// the excess is a miner tip.
    pub paid_total: u64,
    /// Portion burned by consensus.
    pub burned: u64,
    /// Miner-claimable portion at `paid_total`.
    pub miner_claimable: u64,
}

/// Fee estimate for explicit live input/output counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeeEstimate {
    pub n_inputs: usize,
    pub n_outputs: usize,
    pub net_new_slots: u64,
    pub active_slot_count: u64,
    pub log_slots: u32,
    pub fee_micro_jtm: u64,
    pub breakdown: FeeBreakdownInfo,
}

/// Dry-run plan for one ordinary Tx8x2 payment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletSendPlan {
    pub amount_micro_jtm: u64,
    pub fee_micro_jtm: u64,
    pub total_spend_micro_jtm: u64,
    pub input_count: usize,
    pub output_count: usize,
    pub change_micro_jtm: u64,
    pub fee_breakdown: FeeBreakdownInfo,
}

/// Stable JSON-RPC code for a payment that exceeds the canonical input limit.
pub const WALLET_INPUT_LIMIT_EXCEEDED_CODE: i32 = -32011;
/// Stable JSON-RPC message for a payment that exceeds the canonical input limit.
pub const WALLET_INPUT_LIMIT_EXCEEDED_MESSAGE: &str = "InputLimitExceeded";

/// JSON-RPC error data when no legal payment can be formed within the fixed
/// transaction input bound.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletInputLimitExceeded {
    pub max_inputs: usize,
}

// --- Mining error codes ----------------------------------------------------
//
// A pool has to act on a rejection, not read it. "template unavailable" told a
// caller nothing about whether to retry the same nonce, fetch a new template,
// or stop mining altogether — so `jetsampool.py` matched on message text, which
// breaks the day a sentence is reworded. These codes are the contract instead.
//
// -32011 is already taken by WalletInputLimitExceeded, hence the -3202x block.

/// The template id was never issued by this node, or has been purged.
pub const ERR_TEMPLATE_UNKNOWN: i32 = -32020;
/// R-1 (audit 2026-11-10): the method needs the node's RPC cookie.
pub const ERR_RPC_COOKIE_REQUIRED: i32 = -32030;
/// The template existed and its lifetime ran out. Fetch a new one.
pub const ERR_TEMPLATE_EXPIRED: i32 = -32021;
/// Another submission already claimed this template. The race was lost; the
/// nonce is not wrong.
pub const ERR_TEMPLATE_CONSUMED: i32 = -32022;
/// The template's parent is no longer the tip. The work is stale, not invalid.
pub const ERR_TEMPLATE_STALE: i32 = -32024;
/// The digest is not below the target. This one is the miner's fault.
pub const ERR_INVALID_POW: i32 = -32025;
/// The nonce could not be decoded (length or encoding).
pub const ERR_INVALID_NONCE: i32 = -32026;
/// The node will not hand out work yet. `data.reason` says why, so an operator
/// can tell "still syncing" from "no peers" without reading logs.
pub const ERR_MINING_NOT_READY: i32 = -32027;

/// Error data attached to every mining rejection.
///
/// The tip is included on purpose: a pool that gets `TemplateStale` needs to
/// know what the tip became, and asking again costs another round trip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiningErrorData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_seq: Option<u64>,
    pub tip_height: u64,
    pub tip_id: String,
    /// Only set for [`ERR_MINING_NOT_READY`]: "sync" | "no_peer" | "better_header".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One successfully admitted ordinary payment transaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletSendResult {
    pub txid: String,
    pub amount_micro_jtm: u64,
    pub fee_micro_jtm: u64,
    pub input_count: usize,
    pub output_count: usize,
}

/// Maximum number of active-owner UTXOs merged by one GUI consolidation.
///
/// The protocol supports larger paged spends, but keeping the wallet action at
/// 64 inputs bounds interactive proving latency, remains comfortably inside
/// B25 page capacity and leaves additional UTXOs for a later consolidation.
pub const WALLET_CONSOLIDATION_INPUT_LIMIT: usize = 64;

/// Exact live consolidation quote produced from the active wallet snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletConsolidationPlan {
    pub input_value_micro_jtm: u64,
    pub fee_micro_jtm: u64,
    pub output_value_micro_jtm: u64,
    pub balance_before_micro_jtm: u64,
    pub balance_after_micro_jtm: u64,
    pub input_count: usize,
    pub untouched_count: usize,
    pub remaining_count: usize,
    pub freed_slots: usize,
    pub selected_input_slots: Vec<u32>,
    pub fee_breakdown: FeeBreakdownInfo,
}

/// One successfully admitted active-wallet consolidation transaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalletConsolidationResult {
    pub txid: String,
    pub input_value_micro_jtm: u64,
    pub fee_micro_jtm: u64,
    pub output_value_micro_jtm: u64,
    pub input_count: usize,
    pub output_count: usize,
    pub freed_slots: usize,
}

/// Decoded block header (structured, not raw bytes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockHeaderInfo {
    pub height: u64,
    /// H_BLOCK hash of this header (64-char hex).
    pub hash: String,
    /// H_BLOCK hash of the parent header.
    pub prev_hash: String,
    /// Poseidon2b Merkle root of UTXO state after this block.
    pub state_root: String,
    /// Poseidon2b Merkle root of transactions in this block.
    pub tx_root: String,
    /// Unix timestamp (seconds).
    pub timestamp: u64,
    /// Coinbase recipient address (bech32m).
    pub miner: String,
    /// Fixed-width hexadecimal encoding of the little-endian u128 PoW nonce.
    pub nonce_hex: String,
    /// Poseidon2b PoW difficulty target (64-char hex, LE).
    pub difficulty_target: String,
    /// log₂ of total UTXO slot space capacity.
    pub log_slots: u32,
    /// Live UTXO count after this block.
    pub active_slot_count: u64,
    /// Monotonic PRNG seed for coinbase slot allocation.
    pub alloc_counter: u64,
}

/// One logical transaction summary decoded from a retained full block.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockTransactionInfo {
    pub position: u16,
    pub txid: String,
    pub page_count: u16,
    pub live_inputs: u16,
    pub live_outputs: u16,
    pub fee_micro_jtm: u64,
    pub coinbase: bool,
    /// Deterministic batched payout of the two development-reward shares.
    #[serde(default)]
    pub development_payout: bool,
    /// Shared anti-replay anchor carried by every physical page.
    pub epoch_anchor: String,
    /// One owner shared by every live input. Coinbase has no input owner.
    pub input_owner: Option<String>,
    /// Decimal u128 strings preserve exact aggregate values in JSON.
    pub input_sum_micro_jtm: String,
    pub output_sum_micro_jtm: String,
    /// Hash of every physical Tx8x2 page composing this logical transaction.
    pub page_hashes: Vec<String>,
    pub inputs: Vec<BlockTransactionInputInfo>,
    pub outputs: Vec<BlockTransactionOutputInfo>,
}

/// One live input inside a retained logical transaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockTransactionInputInfo {
    pub page: u16,
    pub lane: u8,
    pub slot_index: u32,
    pub amount_micro_jtm: u64,
    pub creation_id: u64,
}

/// One live output inside a retained logical transaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockTransactionOutputInfo {
    pub page: u16,
    pub lane: u8,
    pub slot_index: u32,
    pub amount_micro_jtm: u64,
    pub owner: String,
    /// Incarnation assigned when this output was applied to the state.
    pub creation_id: u64,
}

/// Body-dependent detail available only while the node retains the full block.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetainedBlockInfo {
    pub proof_class: String,
    /// Coinbase, optional development payout, and logical PagedSpend groups.
    pub logical_transactions: u16,
    pub user_pages: u16,
    pub live_inputs: u16,
    /// Includes all system-mint outputs.
    pub live_outputs: u16,
    pub reward_micro_jtm: u64,
    pub reward_eld: f64,
    /// Decimal u128 string; a complete block can aggregate more than u64.
    pub total_fees_micro_jtm: String,
    pub block_bytes: u64,
    pub history_step_bytes: u64,
    pub bundle_bytes: u64,
    pub transactions: Vec<BlockTransactionInfo>,
}

/// Permanent canonical header plus optional data from the retained body window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockDetailsInfo {
    pub header: BlockHeaderInfo,
    pub retained: Option<RetainedBlockInfo>,
}

/// Compact logical-transaction row from the consensus-retained body window.
/// Full inputs, outputs and page hashes remain lazy and are returned only by
/// `getBlockDetails` after the user opens one row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentTransactionInfo {
    pub height: u64,
    pub block_hash: String,
    pub timestamp: u64,
    pub position: u16,
    pub txid: String,
    pub page_count: u16,
    pub live_inputs: u16,
    pub live_outputs: u16,
    pub fee_micro_jtm: u64,
    pub coinbase: bool,
    /// Deterministic batched payout of the two development-reward shares.
    #[serde(default)]
    pub development_payout: bool,
    pub input_owner: Option<String>,
    /// Decimal u128 strings preserve exact aggregates in JSON.
    pub input_sum_micro_jtm: String,
    pub output_sum_micro_jtm: String,
    /// Present only when the request filters by an address.
    pub address_spent_micro_jtm: Option<String>,
    /// Present only when the request filters by an address.
    pub address_received_micro_jtm: Option<String>,
}

/// One bounded page over logical transactions in retained full blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentTransactionsPage {
    pub page: u32,
    pub page_size: u32,
    pub total: usize,
    pub total_pages: u32,
    pub tip_height: u64,
    pub retained_from_height: u64,
    pub address: Option<String>,
    pub transactions: Vec<RecentTransactionInfo>,
}

/// Transaction location info (from the permanent tx index).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TxInfo {
    /// Canonical logical transaction id (64-char hex).
    pub tx_hash: String,
    /// Block height where this tx was confirmed.
    pub height: u64,
    /// H_BLOCK of the confirming block.
    pub block_hash: String,
    /// Zero-based position in the logical tx tree (coinbase is position zero).
    pub tx_position: u32,
}

/// Mining / network status.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiningInfo {
    /// Current tip height.
    pub height: u64,
    /// Number of leading zero bits in the current difficulty target.
    pub difficulty_bits: u32,
    /// Difficulty target as 64-char hex (LE 256-bit).
    pub difficulty_target: String,
    /// Block reward for the next block in μJTM.
    pub block_reward_micro_jtm: u64,
    /// Block reward in JTM.
    pub block_reward_eld: f64,
    /// Number of live UTXOs (determines reward via occupancy formula).
    pub active_slot_count: u64,
    /// Measured PoW rate of this node's built-in miner, in hashes per second.
    /// `null` when the node is not mining, or is proving rather than searching.
    pub pow_hashrate_hps: Option<f64>,
    /// Total PoW hashes this node has computed since it started.
    pub pow_hashes_total: u64,
    /// Address this node pays its blocks to. `null` when the node is not
    /// mining. When it is set and the local wallet does not own it, mined
    /// coins land outside this wallet — which is the intended effect of
    /// `--miner-address`, and a common surprise.
    pub payout_address: Option<String>,
    /// Whether the next block is governed by the walked proof-of-work.
    ///
    /// **Read this field; never derive it from the height.** The activation
    /// height is a consensus constant of the node, and anything that hardcoded
    /// it would be wrong the day it moved — the same rule the block template's
    /// own `pow_walk` states. A desktop wallet uses this to stop offering GPU
    /// mining the moment the fork takes, without carrying a date or a height of
    /// its own.
    ///
    /// Absent means `false`, so a caller talking to a node built before this
    /// field keeps behaving exactly as it did.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pow_walk: bool,
}

/// The software version announced by every peer this node has identified,
/// connected or recently gone (`getPeerVersions`). Read to measure how much
/// of the network runs a release before a hardfork; informative only, the
/// node decides nothing from it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerVersionsInfo {
    /// What this node itself announces, e.g. `jetsam/1.6.0 (v1.6=4800)`.
    pub local_agent_version: String,
    /// This node's clock when it answered, Unix seconds: the reference for
    /// the sighting times below, so answers of several nodes can be merged.
    pub now_unix: u64,
    /// One entry per remembered peer (at most 1 024).
    pub peers: Vec<PeerVersionInfo>,
}

/// One peer's announced version, as `getPeerVersions` reports it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerVersionInfo {
    /// The peer's identity. Given only to a loopback caller, or to a caller
    /// that holds the RPC bearer; `null` on a public endpoint.
    pub peer_id: Option<String>,
    /// What the peer announced, at most 64 printable ASCII characters
    /// (`unknown` when empty). A node built before the announcement shows
    /// `rust-libp2p/<version>`. Whatever the peer chose to send: a claim,
    /// not a proof.
    pub agent_version: String,
    /// Connected now.
    pub connected: bool,
    /// Its network profile was verified (now, or before it left): the peer
    /// is on this chain.
    pub profile_verified: bool,
    /// First and latest sighting (announcement or departure), Unix seconds.
    pub first_seen_unix: u64,
    pub last_seen_unix: u64,
}

/// Runtime status of the daemon which serves this RPC endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeStatus {
    /// Whether the node has established a current canonical chain view.
    pub synced: bool,
    /// Whether this process owns the built-in miner.
    pub mining: bool,
    /// Whether block production may safely extend the current synchronized tip.
    pub mining_ready: bool,
    /// Compatible peers which have confirmed or advanced the canonical tip.
    pub mining_confirmed_peers: usize,
    /// Confirmed peers required for ordinary block production (currently one).
    pub mining_required_peers: usize,
    /// Explicit isolated/genesis mode bypasses the peer quorum.
    pub isolated_mining: bool,
    /// Runtime-selected CPU implementation.
    pub backend: String,
    /// Logical CPUs visible to the process.
    pub available_threads: usize,
    /// Workers in the single shared proof/mining pool.
    pub worker_threads: usize,
    /// The P2P reactor has published a heartbeat within its bounded window.
    pub p2p_healthy: bool,
    /// Age of the latest lock-free P2P heartbeat.
    pub p2p_heartbeat_age_ms: u64,
    /// Raw established peer identities visible to the swarm.
    pub p2p_connected_peers: usize,
    /// Profile-authenticated peers safe for exact-object dispatch.
    pub p2p_dispatchable_peers: usize,
    /// Active Circuit Relay v2 reservations held by this node.
    pub p2p_relay_reservations: usize,
    /// Reserved control/header queue pressure, independent from bulk data.
    pub p2p_control_queue: usize,
    pub p2p_header_queue: usize,
    /// Combined bulk command/event queue pressure.
    pub p2p_data_queue: usize,
    /// Correlated outbound requests awaiting a terminal event.
    pub p2p_pending_requests: usize,
}

/// Current UTXO state dimensions and fill metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateInfo {
    /// log₂ of total slot capacity. Capacity = 2^log_slots.
    pub log_slots: u32,
    /// Total slot space capacity (2^log_slots).
    pub capacity: u64,
    /// Live (non-zero) UTXOs.
    pub active_slots: u64,
    /// Fill percentage (active / capacity × 100), rounded to 2 decimal places.
    pub fill_pct: f64,
    /// Slots remaining before current occupancy reaches the 75% sample
    /// threshold. Negative means the current header is above that threshold;
    /// expansion still requires the consensus finalized-window majority.
    pub slots_until_expand: i64,
    /// Expansion trigger threshold in percent (always 75).
    pub expand_trigger_pct: u8,
    /// Maximum allowed log_slots (slot space cannot grow beyond 2^log_slots_max).
    pub log_slots_max: u32,
    /// Exact canonical sparse bytes in the current-state segment table.
    /// Virtual-zero segments consume no bytes; MDBX page/index overhead is
    /// deliberately excluded.
    pub state_bytes: u64,
    /// Human-readable resident/encoded/current-domain/protocol-limit breakdown.
    /// Encoded bytes exclude MDBX page and owner-index overhead, which depend
    /// on the storage engine and workload.
    pub state_size_human: String,
}

/// Bounded occupancy map of the live state for operator and wallet UIs.
///
/// The map has at most 256 buckets. At the launch `m24` state each bucket is
/// one physical segment; after state expansion adjacent segments are folded
/// into the same stable 16×16 atlas cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateMapInfo {
    pub log_slots: u32,
    pub bucket_capacity: u64,
    pub live_counts: Vec<u64>,
}

/// Result of `validateAddress`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddressInfo {
    /// Whether the address is valid.
    pub valid: bool,
    /// Canonical bech32m form (`j1…`).
    pub bech32: Option<String>,
    /// Raw 32-byte payload as hex.
    pub hex: Option<String>,
    /// Error message if invalid.
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------

/// Convert μJTM to JTM with 6 decimal places.
#[inline]
pub fn microjetsam_to_eld(micro_jtm: u64) -> f64 {
    micro_jtm as f64 / 1_000_000.0
}

// ---------------------------------------------------------------------------
// Mempool types
// ---------------------------------------------------------------------------

/// Information about a single pending transaction in the mempool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MempoolTxInfo {
    /// Canonical logical transaction id (hex).
    pub tx_hash: String,
    /// Fee in μJTM.
    pub fee_micro_jtm: u64,
    /// Fee rate using weighted resource units (`inputs + outputs + 4 × net_new_slots`).
    pub fee_rate: u64,
    /// Number of live inputs.
    pub n_inputs: usize,
    /// Number of live outputs.
    pub n_outputs: usize,
    /// Number of physical Tx8x2 pages in this indivisible logical transaction.
    pub page_count: usize,
    /// Smallest block proof class capable of including the complete intent.
    pub minimum_proof_class: String,
    /// True while this pending intent requires a B255-qualified producer.
    pub requires_b255_miner: bool,
    /// Chain height at admission.
    pub admitted_height: u64,
    /// Whether a wallet authorization bundle is cached.
    pub has_authorization: bool,
}

/// Summary of the current mempool state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MempoolInfo {
    /// Number of pending transactions.
    pub size: usize,
    /// Current dynamic fee floor in μJTM of a transaction with one input and
    /// one output; a larger one is asked the floor's rate times its weight
    /// (`estimateFeeDetailed` gives it for any shape).
    pub fee_floor: u64,
    /// All pending transactions.
    pub txs: Vec<MempoolTxInfo>,
}

/// Constant-size mempool pressure summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MempoolStats {
    pub size: usize,
    pub capacity: usize,
    pub intent_bytes: u64,
    pub max_intent_bytes: u64,
    pub fee_floor: u64,
}

#[cfg(test)]
mod chain_info_storage_tests {
    use super::*;

    #[test]
    fn chain_info_without_storage_still_parses_and_serializes_as_before() {
        let before = r#"{"height":7,"best_hash":"ab","difficulty_target":"cd","active_slot_count":3,"log_slots":4,"circulating_supply_micro_jtm":"12"}"#;
        let info: ChainInfo = serde_json::from_str(before).unwrap();
        assert_eq!(info.storage, None);
        assert_eq!(serde_json::to_string(&info).unwrap(), before);
    }

    #[test]
    fn chain_info_carries_the_database_health() {
        let health = jetsam_chain::storage::DbHealth {
            file_bytes: 11_600_000_000,
            allocated_bytes: 11_500_000_000,
            live_bytes: 95_000_000,
            gc_free_bytes: 11_405_000_000,
            disk_total_bytes: Some(20_000_000_000),
            disk_used_bytes: Some(19_000_000_000),
            disk_available_bytes: Some(900_000_000),
        };
        let storage = StorageHealthInfo::from(&health);
        assert_eq!(
            storage,
            StorageHealthInfo {
                file_bytes: 11_600_000_000,
                live_bytes: 95_000_000,
                gc_free_bytes: 11_405_000_000,
                disk_total_bytes: Some(20_000_000_000),
                disk_used_bytes: Some(19_000_000_000),
                disk_available_bytes: Some(900_000_000),
            }
        );
        let json = serde_json::to_value(&storage).unwrap();
        assert_eq!(json["gc_free_bytes"], 11_405_000_000u64);
        assert_eq!(json["disk_available_bytes"], 900_000_000u64);
    }
}
