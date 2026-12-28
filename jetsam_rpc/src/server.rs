// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! JSON-RPC server implementation.
//!
//! All JSON-RPC methods are implemented. See API.md for the full method reference.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use jsonrpsee::core::async_trait;
use jsonrpsee::core::RpcResult;
use jsonrpsee::server::Server;
use jsonrpsee::types::ErrorObject;
use tokio::sync::RwLock;

use jetsam_chain::consensus::params::RECENT_BLOCK_RETENTION_DEPTH;
use jetsam_chain::consensus::timestamps::median_time_past;
use jetsam_chain::consensus::pow::{
    block_id, poseidon_pow_digest_from_fields, pow_header_fields, validate_pow,
    PowHeaderFields, POW_HEADER_FIELD_COUNT, POW_NONCE_FIELD_INDEX,
};
use jetsam_chain::consensus::wire_limits::{
    hex_chars_for_bytes, MAX_RPC_RECEIPT_BYTES, MAX_RPC_SALT_BYTES, MAX_TX_INTENT_BYTES_GLOBAL,
};
use jetsam_chain::storage::MdbxChainContext;
use jetsam_mempool::AsyncMempool;
use jetsam_miner::template::{TemplateBuilder, TemplateChainSnapshot};
use jetsam_miner::{AdaptiveProofCapacity, PreparedBlockAttempt};

use crate::api::JetsamApiServer;
use crate::types::StorageHealthInfo;
use crate::types::{
    AddressInfo, BlockDetailsInfo, BlockHeaderInfo, BlockTemplateResponse, BlockTransactionInfo,
    BlockTransactionInputInfo, BlockTransactionOutputInfo, ChainInfo, FeeBreakdownInfo,
    FeeEstimate, MempoolInfo, MempoolStats, MempoolTxInfo, MiningInfo, NodeStatus,
    ReceiptInputInfo, ReceiptOutputInfo, ReceiptSummaryInfo, ReceiptVerifyResult,
    RecentTransactionInfo, RecentTransactionsPage, RetainedBlockInfo, SlotInfo, StateInfo,
    StateMapInfo, TxInfo, WalletAddressInfo, WalletBalance, WalletConsolidationPlan,
    WalletConsolidationResult, WalletHistoryEntry, WalletInputLimitExceeded, WalletMinedBlockInfo,
    WalletMinedBlocksPage, WalletReceiptInfo, WalletReceiptsPage, WalletScanResult, WalletSendPlan,
    WalletSendResult, WalletStatus, WalletUtxoInfo, WALLET_CONSOLIDATION_INPUT_LIMIT,
    WALLET_INPUT_LIMIT_EXCEEDED_CODE, WALLET_INPUT_LIMIT_EXCEEDED_MESSAGE,
};
use crate::types::{
    ERR_INVALID_POW, ERR_TEMPLATE_CONSUMED, ERR_TEMPLATE_STALE, ERR_TEMPLATE_UNKNOWN,
};
use crate::wallet_ops::{WalletActivationPreview, WalletOps, WalletSendPlanError};
use crate::wallet_submit::{
    collect_empty_slot_hints, next_user_epoch_anchor, PendingAdmissionGuard, WalletOperationGate,
};

/// `getChainInfo.storage` is read again at most this often.
const STORAGE_HEALTH_MAX_AGE: Duration = Duration::from_secs(60);

/// External workers receive only a short-lived capability for immutable
/// node-owned material.  The server retains exactly one attempt across its
/// preparation, PoW, proof and commit lifecycle.
///
/// JETSAM CHANGE: 120 s, was 30 s. The upstream value assumed a ~20 s block
/// target; Jetsam mines 90 s blocks with a cache-hard hash, so a modest
/// external CPU miner needs close to the whole window just to find one nonce
/// at the young-network difficulty. A 30 s TTL expired the node-owned template
/// before such a miner could ever submit, wasting every solution it found. The
/// TTL must exceed one block interval; the compile-time guard below pins that.
///
/// This is the lifetime of a template for a block below the v1.5 height; see
/// [`external_mining_template_ttl`].
const EXTERNAL_MINING_TEMPLATE_TTL: Duration = Duration::from_secs(120);

const _: () = assert!(
    EXTERNAL_MINING_TEMPLATE_TTL.as_secs() > jetsam_chain::consensus::params::BLOCK_TIME,
    "external template TTL must exceed one block interval, or a slow miner can never \
     complete a template within its validity window"
);

/// The lifetime of a template for a block at or above the v1.5 height: 240 s.
///
/// JETSAM CHANGE (v1.5): the interval doubles to 180 s, and at an unchanged
/// hashrate ASERT doubles the difficulty with it, so the same modest external
/// miner needs about twice as long to find a nonce. 120 s would sit below one
/// interval and expire templates such a miner was about to solve — exactly the
/// failure the 30 s → 120 s change above fixed. 240 s keeps the released ratio
/// (4/3 of the interval). A template is only ever served while its parent is
/// the tip, so a longer lifetime never hands out work on a stale parent.
const EXTERNAL_MINING_TEMPLATE_TTL_V1_5: Duration = Duration::from_secs(240);

const _: () = assert!(
    EXTERNAL_MINING_TEMPLATE_TTL_V1_5.as_secs() > jetsam_chain::consensus::params::BLOCK_TIME_V1_5,
    "the v1.5 external template TTL must exceed one v1.5 block interval"
);

/// The lifetime of an external template for the block at `child_height`:
/// read at that block's own height, so every template below the v1.5 height
/// keeps the released 120 s.
const fn external_mining_template_ttl(child_height: u64) -> Duration {
    external_mining_template_ttl_for_interval(jetsam_chain::consensus::params::block_time_at(
        child_height,
    ))
}

/// The lifetime for a block whose interval is `block_time_secs`: 120 s for the
/// released 90-second block, 240 s for the 180-second one.
const fn external_mining_template_ttl_for_interval(block_time_secs: u64) -> Duration {
    if block_time_secs > jetsam_chain::consensus::params::BLOCK_TIME {
        EXTERNAL_MINING_TEMPLATE_TTL_V1_5
    } else {
        EXTERNAL_MINING_TEMPLATE_TTL
    }
}

// --- OVERLAP ---------------------------------------------------------------
// The PoW work (pow_fields + target) is fully determined BEFORE the HistoryStep
// proof, which is explicitly nonce-free. Publishing it immediately turns block
// production from `proof + nonce` into `max(proof, nonce)`.
struct PowPreview {
    response: BlockTemplateResponse,
    parent_height: u64,
    parent_id: [u8; 32],
    published_at: Instant,
}

/// The `getPeerVersions` answer. `operator` (loopback, or bearer required)
/// adds peer identities, so the answers of several nodes can be merged
/// without counting a peer twice.
fn peer_versions_view(
    mut observed: Vec<jetsam_p2p::peer_versions::ObservedPeerVersion>,
    operator: bool,
    now_unix: u64,
) -> crate::types::PeerVersionsInfo {
    observed.sort_by(|a, b| {
        (&a.agent_version, b.last_seen_unix, &a.peer_id).cmp(&(
            &b.agent_version,
            a.last_seen_unix,
            &b.peer_id,
        ))
    });
    crate::types::PeerVersionsInfo {
        local_agent_version: jetsam_p2p::peer_versions::local_agent_version(),
        now_unix,
        peers: observed
            .into_iter()
            .map(|peer| crate::types::PeerVersionInfo {
                peer_id: operator.then_some(peer.peer_id),
                agent_version: peer.agent_version,
                connected: peer.connected,
                profile_verified: peer.profile_verified,
                first_seen_unix: peer.first_seen_unix,
                last_seen_unix: peer.last_seen_unix,
            })
            .collect(),
    }
}

/// Compare a presented bearer against the expected one without leaking where
/// they first differ.
///
/// `==` on strings stops at the first differing byte, and the time it takes says
/// how many bytes were right. Repeated against a network endpoint that is the
/// difference between guessing a token byte by byte and guessing it whole.
///
/// The length comparison is deliberate and standard: a token's length is not
/// the secret, its content is.
fn bearer_matches(presented: &str, expected: &str) -> bool {
    let (presented, expected) = (presented.as_bytes(), expected.as_bytes());
    if presented.len() != expected.len() {
        return false;
    }
    let mut difference = 0u8;
    for (left, right) in presented.iter().zip(expected) {
        difference |= left ^ right;
    }
    difference == 0
}

static POW_PREVIEW: std::sync::LazyLock<Mutex<Option<PowPreview>>> =
    std::sync::LazyLock::new(|| Mutex::new(None));

/// Strictly increasing identifier for the work a template carries.
///
/// A pool serving many miners needs to know whether two responses describe the
/// same job. Comparing `template_id` does not answer that — a preview and the
/// ready template it becomes share an id — and diffing `pow_fields_hex` costs a
/// 512-character comparison per poll. This is one integer, and it never repeats
/// within a node process.
static TEMPLATE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_template_seq() -> u64 {
    TEMPLATE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The block's difficulty in decimal — `2^256 / target`, the number a pool
/// compares its share difficulty against.
///
/// The arithmetic is consensus code that already exists and is already tested
/// (`difficulty::block_work`): reusing it means this display value can never
/// disagree with the work the chain actually accounts for. Only the decimal
/// rendering is new.
fn difficulty_from_target(target_le: &[u8; 32]) -> String {
    decimal_from_le_u256(&jetsam_chain::consensus::difficulty::block_work(target_le))
}

/// Render a little-endian 256-bit integer as decimal.
///
/// Schoolbook long division by 10 over big-endian bytes: 256 bits does not fit
/// any primitive, and pulling in a bignum crate to print one field would be a
/// poor trade.
fn decimal_from_le_u256(value_le: &[u8; 32]) -> String {
    let mut be: Vec<u8> = value_le.iter().rev().copied().collect();
    let mut digits = Vec::new();
    while be.iter().any(|byte| *byte != 0) {
        let mut carry = 0u16;
        for byte in be.iter_mut() {
            let current = carry * 256 + u16::from(*byte);
            *byte = (current / 10) as u8;
            carry = current % 10;
        }
        digits.push(b'0' + carry as u8);
    }
    if digits.is_empty() {
        return "0".to_string();
    }
    digits.reverse();
    String::from_utf8(digits).expect("ascii digits")
}

fn publish_pow_preview(
    response: &BlockTemplateResponse,
    parent_height: u64,
    parent_id: [u8; 32],
) {
    if let Ok(mut guard) = POW_PREVIEW.lock() {
        *guard = Some(PowPreview {
            response: response.clone(),
            parent_height,
            parent_id,
            published_at: Instant::now(),
        });
    }
}

/// Return already published PoW work ONLY while it is still mineable: same
/// parent as the current tip, and inside the template's validity window.
fn take_pow_preview(tip_height: u64, tip_id: [u8; 32]) -> Option<BlockTemplateResponse> {
    let guard = POW_PREVIEW.lock().ok()?;
    let preview = guard.as_ref()?;
    if preview.parent_height != tip_height || preview.parent_id != tip_id {
        return None;
    }
    let age = preview.published_at.elapsed();
    let ttl = external_mining_template_ttl(preview.parent_height.saturating_add(1));
    if age >= ttl {
        return None;
    }
    // The stored response was built when the preview was published, so its
    // `ttl_remaining_ms` says "the whole window" forever. A pool re-served this
    // template 40 s later would hand its miners work it believes has 120 s left
    // and watch it die at 80. Restate the lifetime as it actually is.
    let mut response = preview.response.clone();
    response.ttl_remaining_ms = (ttl - age).as_millis() as u64;
    Some(response)
}

fn clear_pow_preview() {
    if let Ok(mut guard) = POW_PREVIEW.lock() {
        *guard = None;
    }
}

/// The PoW input published for a template, by id, regardless of the tip, with
/// the height whose rules that input is to be judged under.
///
/// [`take_pow_preview`] refuses a preview whose parent moved, which is right
/// when handing out work. Judging a nonce that has already been found is a
/// different question: the miner did the work, and the answer is "is this
/// digest below that target", not "should I still be mining this".
///
/// The height comes from the preview's own parent for the same reason. The tip
/// may have moved since the work was published, and the rule that decides which
/// digest a nonce has to produce is a rule of the block's own height — not of
/// whatever height the node happens to be building on when the nonce arrives.
fn pow_preview_work_for(template_id: &str) -> Option<(PowHeaderFields, [u8; 32], u64)> {
    let guard = POW_PREVIEW.lock().ok()?;
    let preview = guard.as_ref()?;
    if preview.response.template_id != template_id {
        return None;
    }
    let bytes = hex::decode(&preview.response.pow_fields_hex).ok()?;
    if bytes.len() != POW_HEADER_FIELD_COUNT * 16 {
        return None;
    }
    let mut fields: PowHeaderFields = Default::default();
    for (index, field) in fields.iter_mut().enumerate() {
        let mut chunk = [0u8; 16];
        chunk.copy_from_slice(&bytes[index * 16..(index + 1) * 16]);
        *field = jetsam_core::Block128::from(u128::from_le_bytes(chunk));
    }
    let target_bytes = hex::decode(&preview.response.difficulty_target_hex).ok()?;
    let target: [u8; 32] = target_bytes.try_into().ok()?;
    Some((fields, target, preview.parent_height.saturating_add(1)))
}

/// Drops a published preview unless the template reached `Ready`.
///
/// A preview is published BEFORE the proof exists, so the miner can search
/// while the node proves. When preparation then fails — gate closed, tip moved,
/// proving error — the preview stayed on offer for its full 120 s with an id
/// that would never become submittable: every miner in the pool worked on a
/// template whose block could not be built. Tying the cleanup to a guard means
/// it happens on every early return, including the ones added later.
struct PreviewGuard {
    armed: bool,
}

impl PreviewGuard {
    fn new() -> Self {
        Self { armed: true }
    }

    /// The template became submittable: the preview is legitimate, keep it.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PreviewGuard {
    fn drop(&mut self) {
        if self.armed {
            clear_pow_preview();
        }
    }
}
// --- fin OVERLAP -----------------------------------------------------------

type ExternalMiningTemplateId = [u8; 16];

fn rpc_err(msg: impl Into<String>) -> ErrorObject<'static> {
    ErrorObject::owned(-32000, msg.into(), None::<()>)
}

/// A mining rejection a caller can act on.
///
/// Every mining failure used to arrive as `-32000` with prose, so a pool had to
/// match on sentences to tell "your nonce is wrong" from "you lost the race"
/// from "fetch a new template" — three situations with three different
/// responses. The code carries that distinction; the message stays for humans.
fn mining_err(code: i32, msg: impl Into<String>) -> ErrorObject<'static> {
    ErrorObject::owned(code, msg.into(), None::<()>)
}

/// How long a submission holds while the node finishes proving the template its
/// nonce was found against.
///
/// Long enough to cover a proof already in flight, short enough that a client
/// gets an answer rather than a hung socket.
const EXTERNAL_MINING_PREVIEW_WAIT: Duration = Duration::from_secs(30);

fn mined_record_is_canonical(
    recorded_block_hash: Option<[u8; 32]>,
    recorded_timestamp: u64,
    recorded_payout_address: &str,
    canonical_header: &jetsam_chain::block_header::BlockHeader,
) -> bool {
    recorded_block_hash.map_or_else(
        || {
            recorded_timestamp == canonical_header.timestamp
                && recorded_payout_address == canonical_header.miner_address.to_bech32()
        },
        |mined_hash| mined_hash == block_id(canonical_header),
    )
}

/// Mark each locally mined coinbase in `history` canonical or orphaned with
/// the identity check `walletMinedBlocks` uses. Payments are left unmarked.
fn annotate_coinbase_status<E>(
    history: &mut [WalletHistoryEntry],
    tip: u64,
    mut canonical_header_at: impl FnMut(u64) -> Result<Option<jetsam_chain::BlockHeader>, E>,
) -> Result<(), E> {
    for entry in history
        .iter_mut()
        .filter(|entry| entry.is_coinbase && entry.height != 0)
    {
        let Some(payout) = entry.own_address.as_deref() else {
            continue;
        };
        let canonical = canonical_header_at(entry.height)?.is_some_and(|header| {
            mined_record_is_canonical(entry.block_hash, entry.timestamp, payout, &header)
        });
        entry.canonical = Some(canonical);
        entry.confirmations = Some(if canonical {
            tip.saturating_sub(entry.height).saturating_add(1)
        } else {
            0
        });
    }
    Ok(())
}

fn discover_contiguous_funded_prefix<E>(
    expected_next_index: u32,
    candidates: &[(u32, [u8; 32])],
    mut is_funded: impl FnMut(&[u8; 32]) -> Result<bool, E>,
) -> Result<u32, E> {
    let mut discovered_next_index = expected_next_index;
    for (index, owner) in candidates {
        if !is_funded(owner)? {
            break;
        }
        discovered_next_index = index.saturating_add(1);
    }
    Ok(discovered_next_index)
}

fn block_header_info(header: &jetsam_chain::BlockHeader) -> BlockHeaderInfo {
    use jetsam_poseidon2b::primitives::Address;

    BlockHeaderInfo {
        height: header.height,
        hash: hex::encode(block_id(header)),
        prev_hash: hex::encode(header.prev_block_hash),
        state_root: hex::encode(header.state_root),
        tx_root: hex::encode(header.tx_root),
        timestamp: header.timestamp,
        miner: Address(header.miner_address.0).to_bech32(),
        nonce_hex: hex::encode(header.nonce.to_le_bytes()),
        difficulty_target: hex::encode(header.difficulty_target),
        log_slots: header.log_slots,
        active_slot_count: header.active_slot_count,
        alloc_counter: header.alloc_counter,
    }
}

fn retained_transaction_summaries(
    header: &jetsam_chain::BlockHeader,
    bundle_bytes: &[u8],
    address: Option<&jetsam_poseidon2b::primitives::Address>,
) -> Result<Vec<RecentTransactionInfo>, String> {
    let bundle = jetsam_chain::AcceptedBlockBundle::decode(bundle_bytes)
        .map_err(|error| format!("decode retained block bundle: {error}"))?;
    let block = jetsam_chain::Block::from_bytes(bundle.block_bytes())
        .map_err(|error| format!("decode retained block: {error:?}"))?;
    if block.header != *header {
        return Err("retained block header does not match canonical header".into());
    }
    let stream = jetsam_chain::validate_block_page_stream(&block.transactions)
        .map_err(|error| format!("decode retained transaction stream: {error}"))?;
    let logical_txids = jetsam_chain::try_compute_logical_txids(&block.transactions)
        .map_err(|error| format!("derive retained transaction ids: {error}"))?;
    let coinbase = block
        .transactions
        .first()
        .ok_or_else(|| "retained block is missing coinbase".to_string())?;
    let block_hash = hex::encode(block_id(header));

    let coinbase_output_sum = coinbase
        .body
        .live_outputs()
        .map(|(_, output)| u128::from(output.amount))
        .sum::<u128>();
    let coinbase_received = address.map(|owner| {
        coinbase
            .body
            .live_outputs()
            .filter(|(_, output)| &output.owner == owner)
            .map(|(_, output)| u128::from(output.amount))
            .sum::<u128>()
    });
    let coinbase_outputs = u16::try_from(coinbase.body.live_outputs().count())
        .map_err(|_| "coinbase output count does not fit u16".to_string())?;
    let mut transactions = Vec::with_capacity(logical_txids.len());
    if coinbase_received.is_none_or(|received| received > 0) {
        transactions.push(RecentTransactionInfo {
            height: header.height,
            block_hash: block_hash.clone(),
            timestamp: header.timestamp,
            position: 0,
            txid: hex::encode(
                logical_txids
                    .first()
                    .ok_or_else(|| "retained block has no logical coinbase id".to_string())?
                    .0,
            ),
            page_count: 1,
            live_inputs: 0,
            live_outputs: coinbase_outputs,
            fee_micro_jtm: 0,
            coinbase: true,
            development_payout: false,
            input_owner: None,
            input_sum_micro_jtm: "0".into(),
            output_sum_micro_jtm: coinbase_output_sum.to_string(),
            address_spent_micro_jtm: address.map(|_| "0".into()),
            address_received_micro_jtm: coinbase_received.map(|value| value.to_string()),
        });
    }

    if stream.has_development_payout {
        let payout = &block.transactions[1];
        let payout_output_sum = payout
            .body
            .live_outputs()
            .map(|(_, output)| u128::from(output.amount))
            .sum::<u128>();
        let payout_received = address.map(|owner| {
            payout
                .body
                .live_outputs()
                .filter(|(_, output)| &output.owner == owner)
                .map(|(_, output)| u128::from(output.amount))
                .sum::<u128>()
        });
        if payout_received.is_none_or(|received| received > 0) {
            transactions.push(RecentTransactionInfo {
                height: header.height,
                block_hash: block_hash.clone(),
                timestamp: header.timestamp,
                position: 1,
                txid: hex::encode(logical_txids[1].0),
                page_count: 1,
                live_inputs: 0,
                live_outputs: 2,
                fee_micro_jtm: 0,
                coinbase: true,
                development_payout: true,
                input_owner: None,
                input_sum_micro_jtm: "0".into(),
                output_sum_micro_jtm: payout_output_sum.to_string(),
                address_spent_micro_jtm: address.map(|_| "0".into()),
                address_received_micro_jtm: payout_received.map(|value| value.to_string()),
            });
        }
    }

    for (index, group) in stream.groups.iter().enumerate() {
        let (address_spent, address_received) = if let Some(owner) = address {
            let spent = if &group.spend.input_owner == owner {
                group.spend.input_sum
            } else {
                0
            };
            let start = stream.user_body_start(usize::from(group.start_page));
            let end = start
                .checked_add(usize::from(group.page_count))
                .ok_or_else(|| "retained transaction page range overflow".to_string())?;
            let pages = block
                .transactions
                .get(start..end)
                .ok_or_else(|| "retained transaction page range is unavailable".to_string())?;
            let received = pages
                .iter()
                .flat_map(|page| page.body.live_outputs())
                .filter(|(_, output)| &output.owner == owner)
                .map(|(_, output)| u128::from(output.amount))
                .sum::<u128>();
            if spent == 0 && received == 0 {
                continue;
            }
            (Some(spent.to_string()), Some(received.to_string()))
        } else {
            (None, None)
        };

        transactions.push(RecentTransactionInfo {
            height: header.height,
            block_hash: block_hash.clone(),
            timestamp: header.timestamp,
            position: u16::try_from(stream.user_logical_index(index))
                .map_err(|_| "logical transaction position does not fit u16".to_string())?,
            txid: hex::encode(group.spend.logical_txid.0),
            page_count: group.page_count,
            live_inputs: group.spend.live_inputs,
            live_outputs: group.spend.live_outputs,
            fee_micro_jtm: group.spend.fee,
            coinbase: false,
            development_payout: false,
            input_owner: Some(group.spend.input_owner.to_bech32()),
            input_sum_micro_jtm: group.spend.input_sum.to_string(),
            output_sum_micro_jtm: group.spend.output_sum.to_string(),
            address_spent_micro_jtm: address_spent,
            address_received_micro_jtm: address_received,
        });
    }
    Ok(transactions)
}

fn wallet_plan_error(error: WalletSendPlanError) -> ErrorObject<'static> {
    match error {
        WalletSendPlanError::InputLimitExceeded { max_inputs } => ErrorObject::owned(
            WALLET_INPUT_LIMIT_EXCEEDED_CODE,
            WALLET_INPUT_LIMIT_EXCEEDED_MESSAGE,
            Some(WalletInputLimitExceeded { max_inputs }),
        ),
        other => rpc_err(other.to_string()),
    }
}

/// Read a canonical slot without treating an MDBX-evicted segment as virtual
/// zero. `SegmentedFriState::slot` intentionally cannot distinguish those at
/// the read call site, so RPC reads hydrate the one needed segment from the
/// durable store. The cache amortizes owner-index responses with many UTXOs in
/// the same segment.
fn read_canonical_slot(
    chain: &MdbxChainContext,
    slot_index: u32,
    segment_cache: &mut HashMap<u16, jetsam_chain::segmented_state::SegmentColumns>,
) -> Result<jetsam_chain::fri_state::SlotValue, String> {
    use jetsam_chain::fri_state::SlotValue;

    let state = &chain.state.state;
    if u64::from(slot_index) >= state.num_slots() {
        return Err(format!("slot {slot_index} is out of range"));
    }
    let segment_log = state.effective_log_segment_size();
    let segment_id = (slot_index >> segment_log) as u16;
    if !state.is_evicted(segment_id) {
        return Ok(state.slot(slot_index));
    }

    if !segment_cache.contains_key(&segment_id) {
        let Some((stored_log, columns)) = chain
            .store
            .get_segment(segment_id)
            .map_err(|error| error.to_string())?
        else {
            return Err(format!(
                "evicted segment {segment_id} is missing from durable state"
            ));
        };
        if usize::from(stored_log) != segment_log {
            return Err(format!(
                "segment {segment_id} depth mismatch: stored {stored_log}, expected {segment_log}"
            ));
        }
        segment_cache.insert(segment_id, columns);
    }

    let local_mask = (1u32 << segment_log) - 1;
    let local_index = (slot_index & local_mask) as usize;
    let columns = &segment_cache[&segment_id];
    if local_index >= columns.values.len()
        || local_index >= columns.owners_hi.len()
        || local_index >= columns.owners_lo.len()
    {
        return Err(format!(
            "segment {segment_id} is too short for local slot {local_index}"
        ));
    }
    Ok(SlotValue {
        value: columns.values[local_index],
        owner_hi: columns.owners_hi[local_index],
        owner_lo: columns.owners_lo[local_index],
    })
}

fn history_step_terminal_bytes(ctx: &MdbxChainContext) -> Result<Option<Vec<u8>>, String> {
    let finalized = ctx.finalized_checkpoint();
    if finalized.height == 0 {
        return Ok(None);
    }
    ctx.store
        .get_history_step_terminal_at(finalized.height, finalized.hash)
        .map_err(|error| {
            format!(
                "HistoryStep terminal read h={} failed: {error}",
                finalized.height
            )
        })
}

#[inline]
fn trim_hex_prefix(s: &str) -> &str {
    s.strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s)
}

fn encode_pow_fields_hex(header: &jetsam_chain::BlockHeader) -> String {
    let fields = pow_header_fields(header);
    let mut bytes = Vec::with_capacity(fields.len() * 16);
    for field in fields {
        bytes.extend_from_slice(&field.to_u128().to_le_bytes());
    }
    hex::encode(bytes)
}

fn ensure_hex_max_chars(
    name: &str,
    hex_str: &str,
    max_bytes: usize,
) -> Result<(), ErrorObject<'static>> {
    let hex_str = trim_hex_prefix(hex_str);
    let max_chars = hex_chars_for_bytes(max_bytes);
    if hex_str.len() > max_chars {
        return Err(rpc_err(format!(
            "{name} too large: {} hex chars (max {max_chars}, {max_bytes} bytes)",
            hex_str.len()
        )));
    }
    Ok(())
}

fn decode_bounded_hex(
    name: &str,
    hex_str: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, ErrorObject<'static>> {
    ensure_hex_max_chars(name, hex_str, max_bytes)?;
    hex::decode(trim_hex_prefix(hex_str)).map_err(|e| rpc_err(format!("{name} hex decode: {e}")))
}

fn decode_32_byte_hex(name: &str, hex_str: &str) -> Result<[u8; 32], ErrorObject<'static>> {
    let hex_str = trim_hex_prefix(hex_str);
    if hex_str.len() != 64 {
        return Err(rpc_err(format!("invalid {name}: expected 64-char hex")));
    }
    hex::decode(hex_str)
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| rpc_err(format!("invalid {name}: expected 32-byte hex")))
}

fn decode_canonical_fixed_hex<const N: usize>(
    name: &str,
    encoded: &str,
) -> Result<[u8; N], ErrorObject<'static>> {
    if encoded.len() != N.saturating_mul(2) {
        return Err(rpc_err(format!(
            "invalid {name}: expected exactly {} lowercase hex chars",
            N.saturating_mul(2)
        )));
    }
    let decoded = hex::decode(encoded)
        .map_err(|error| rpc_err(format!("invalid {name}: canonical hex decode: {error}")))?;
    if hex::encode(&decoded) != encoded {
        return Err(rpc_err(format!(
            "invalid {name}: expected canonical lowercase hex without a prefix"
        )));
    }
    decoded
        .try_into()
        .map_err(|_| rpc_err(format!("invalid {name}: expected exactly {} bytes", N)))
}

fn decode_external_template_id(
    encoded: &str,
) -> Result<ExternalMiningTemplateId, ErrorObject<'static>> {
    decode_canonical_fixed_hex("template_id", encoded)
}

fn decode_external_nonce_hex(encoded: &str) -> Result<u128, ErrorObject<'static>> {
    let bytes = decode_canonical_fixed_hex::<16>("nonce_hex", encoded)?;
    Ok(u128::from_le_bytes(bytes))
}

#[inline]
fn node_entropy_nonce() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

#[inline]
fn mix_slot_hint_seed(tip_seed: u64, salt: u64) -> u64 {
    let mut s = tip_seed ^ salt ^ 0x9E37_79B9_7F4A_7C15;
    jetsam_chain::consensus::allocator::splitmix64(&mut s)
}

fn fee_breakdown_info(
    breakdown: jetsam_chain::consensus::FeeBreakdown,
    relay_floor: u64,
    paid_total: u64,
) -> FeeBreakdownInfo {
    let relay_total = breakdown.required_total.max(relay_floor);
    let paid_total = paid_total.max(relay_total);
    FeeBreakdownInfo {
        base: breakdown.base,
        input: breakdown.input,
        output: breakdown.output,
        io: breakdown.io,
        state_growth: breakdown.state_growth,
        required_total: breakdown.required_total,
        relay_floor,
        relay_total,
        paid_total,
        burned: breakdown.burned,
        miner_claimable: paid_total.saturating_sub(breakdown.burned),
    }
}

fn mempool_tx_info(
    entry: jetsam_mempool::MempoolEntryMetadata,
    next_block_height: u64,
) -> MempoolTxInfo {
    use jetsam_chain::consensus::paged_spend::BlockProofClass;

    let page_count = usize::from(entry.page_count);
    let proof_class = BlockProofClass::for_page_count_at_height(page_count, next_block_height)
        .expect("admitted PagedSpend always fits a consensus proof class");
    let requires_b255_miner = matches!(proof_class, BlockProofClass::B255);
    MempoolTxInfo {
        tx_hash: hex::encode(entry.tx_hash.0),
        fee_micro_jtm: entry.fee_micro_jtm,
        fee_rate: entry.fee_rate,
        n_inputs: usize::from(entry.n_inputs),
        n_outputs: usize::from(entry.n_outputs),
        page_count,
        minimum_proof_class: if requires_b255_miner { "B255" } else { "B25" }.to_owned(),
        requires_b255_miner,
        admitted_height: entry.admitted_height,
        has_authorization: entry.has_authorization,
    }
}

fn validate_tx_counts(n_inputs: usize, n_outputs: usize) -> Result<(), ErrorObject<'static>> {
    if (1..=jetsam_tx::MAX_PAGED_SPEND_INPUTS).contains(&n_inputs)
        && (1..=jetsam_tx::MAX_PAGED_SPEND_OUTPUTS).contains(&n_outputs)
    {
        Ok(())
    } else {
        Err(rpc_err(format!(
            "canonical PagedSpend supports 1..={} inputs and 1..={} outputs, got {n_inputs} and {n_outputs}",
            jetsam_tx::MAX_PAGED_SPEND_INPUTS,
            jetsam_tx::MAX_PAGED_SPEND_OUTPUTS,
        )))
    }
}

fn seed_from_salt_hex(salt_hex: &str) -> Result<u64, ErrorObject<'static>> {
    let bytes = decode_bounded_hex("salt", salt_hex, MAX_RPC_SALT_BYTES)?;
    let mut acc = 0xD6E8_FD9D_AA28_4A7Bu64;
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        acc ^= u64::from_le_bytes(word);
        acc = jetsam_chain::consensus::allocator::splitmix64(&mut acc);
    }
    Ok(acc)
}

struct CachedExternalMiningTemplate<T> {
    prepared: T,
    template_id: ExternalMiningTemplateId,
    parent_height: u64,
    parent_id: [u8; 32],
    expires_at: Instant,
}

enum ExternalMiningAttemptState<T> {
    Idle,
    Preparing {
        template_id: ExternalMiningTemplateId,
        invalidated: bool,
    },
    Ready(CachedExternalMiningTemplate<T>),
    Proving {
        template_id: ExternalMiningTemplateId,
    },
}

/// The external miner owns one attempt, not a cache of independent proofs.
/// The generic payload keeps the lifecycle testable without constructing a
/// cryptographic witness in unit tests.
struct ExternalMiningAttemptSlot<T> {
    state: ExternalMiningAttemptState<T>,
    namespace: u64,
    next_sequence: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExternalMiningConsumeError {
    Unavailable,
    Stale,
}

impl<T> ExternalMiningAttemptSlot<T> {
    fn new(namespace: u64) -> Self {
        Self {
            state: ExternalMiningAttemptState::Idle,
            namespace,
            next_sequence: 0,
        }
    }

    fn purge_expired(&mut self, now: Instant) {
        let expired = matches!(
            &self.state,
            ExternalMiningAttemptState::Ready(cached) if cached.expires_at <= now
        );
        if expired {
            self.state = ExternalMiningAttemptState::Idle;
        }
    }

    fn reserve_preparation(&mut self, now: Instant) -> Result<ExternalMiningTemplateId, String> {
        self.purge_expired(now);
        if !matches!(self.state, ExternalMiningAttemptState::Idle) {
            return Err("external mining attempt is already active".to_string());
        }
        self.next_sequence = self.next_sequence.wrapping_add(1);
        let mut template_id = [0u8; 16];
        template_id[..8].copy_from_slice(&self.namespace.to_le_bytes());
        template_id[8..].copy_from_slice(&self.next_sequence.to_le_bytes());
        self.state = ExternalMiningAttemptState::Preparing {
            template_id,
            invalidated: false,
        };
        Ok(template_id)
    }

    fn cancel_preparation(&mut self, template_id: ExternalMiningTemplateId) {
        if matches!(
            &self.state,
            ExternalMiningAttemptState::Preparing {
                template_id: active,
                ..
            } if *active == template_id
        ) {
            self.state = ExternalMiningAttemptState::Idle;
        }
    }

    fn install_ready(
        &mut self,
        template_id: ExternalMiningTemplateId,
        prepared: T,
        parent_height: u64,
        parent_id: [u8; 32],
        expires_at: Instant,
    ) -> Result<(), String> {
        let installable = matches!(
            &self.state,
            ExternalMiningAttemptState::Preparing {
                template_id: active,
                invalidated: false,
            } if *active == template_id
        );
        if !installable {
            self.cancel_preparation(template_id);
            return Err("external mining preparation was invalidated".to_string());
        }
        self.state = ExternalMiningAttemptState::Ready(CachedExternalMiningTemplate {
            prepared,
            template_id,
            parent_height,
            parent_id,
            expires_at,
        });
        Ok(())
    }

    fn expire_ready(&mut self, template_id: ExternalMiningTemplateId, now: Instant) {
        if matches!(
            &self.state,
            ExternalMiningAttemptState::Ready(cached)
                if cached.template_id == template_id && cached.expires_at <= now
        ) {
            self.state = ExternalMiningAttemptState::Idle;
        }
    }

    /// Read the staged attempt without consuming it.
    ///
    /// `begin_proving` moves the prepared template out of the slot, and the
    /// node holds exactly one. Checking a submitted nonce only after that move
    /// meant any nonce that failed to be a proof of work destroyed the template
    /// every worker was still mining.
    fn peek_ready<R>(
        &self,
        template_id: ExternalMiningTemplateId,
        read: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        match &self.state {
            ExternalMiningAttemptState::Ready(cached) if cached.template_id == template_id => {
                Some(read(&cached.prepared))
            }
            _ => None,
        }
    }

    fn begin_proving(
        &mut self,
        template_id: ExternalMiningTemplateId,
        now: Instant,
        tip_height: u64,
        tip_id: [u8; 32],
    ) -> Result<T, ExternalMiningConsumeError> {
        self.purge_expired(now);
        let previous = std::mem::replace(&mut self.state, ExternalMiningAttemptState::Idle);
        match previous {
            ExternalMiningAttemptState::Ready(cached)
                if cached.template_id == template_id
                    && cached.parent_height == tip_height
                    && cached.parent_id == tip_id =>
            {
                self.state = ExternalMiningAttemptState::Proving { template_id };
                Ok(cached.prepared)
            }
            ExternalMiningAttemptState::Ready(cached) if cached.template_id == template_id => {
                Err(ExternalMiningConsumeError::Stale)
            }
            other => {
                self.state = other;
                Err(ExternalMiningConsumeError::Unavailable)
            }
        }
    }

    fn finish_proving(&mut self, template_id: ExternalMiningTemplateId) {
        if matches!(
            &self.state,
            ExternalMiningAttemptState::Proving {
                template_id: active,
                ..
            } if *active == template_id
        ) {
            self.state = ExternalMiningAttemptState::Idle;
        }
    }

    fn invalidate_except(&mut self, tip_height: u64, tip_id: [u8; 32]) {
        match &mut self.state {
            ExternalMiningAttemptState::Idle => {}
            ExternalMiningAttemptState::Preparing { invalidated, .. } => {
                // The parent may have been captured immediately before this
                // canonical advance. Keep the owner occupied until its running
                // preparation returns, but never publish that result.
                *invalidated = true;
            }
            ExternalMiningAttemptState::Ready(cached) => {
                if cached.parent_height != tip_height || cached.parent_id != tip_id {
                    self.state = ExternalMiningAttemptState::Idle;
                }
            }
            // Proving cannot be synchronously cancelled. Keep the slot occupied
            // until its owner exits; atomic commit rejects a replaced parent.
            ExternalMiningAttemptState::Proving { .. } => {}
        }
    }
}

/// A small node-facing handle which immediately drops a ready attempt when a
/// P2P block, reorg or snapshot replaces its parent. Running preparation/proof
/// owners remain occupied until their cancellation-safe lease is dropped.
#[derive(Clone)]
pub struct ExternalMiningAttemptInvalidator {
    inner: Arc<Mutex<ExternalMiningAttemptSlot<PreparedBlockAttempt>>>,
}

impl Default for ExternalMiningAttemptInvalidator {
    fn default() -> Self {
        Self::new()
    }
}

impl ExternalMiningAttemptInvalidator {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ExternalMiningAttemptSlot::new(
                node_entropy_nonce(),
            ))),
        }
    }

    pub fn invalidate_for_tip(&self, tip_height: u64, tip_id: [u8; 32]) {
        match self.inner.lock() {
            Ok(mut slot) => slot.invalidate_except(tip_height, tip_id),
            Err(_) => tracing::error!("external mining attempt slot lock poisoned"),
        }
    }

    fn reserve_preparation(&self, now: Instant) -> Result<ExternalMiningPreparationLease, String> {
        let template_id = self
            .inner
            .lock()
            .map_err(|_| "external mining attempt slot lock poisoned".to_string())?
            .reserve_preparation(now)?;
        Ok(ExternalMiningPreparationLease {
            attempts: self.clone(),
            template_id,
            armed: true,
        })
    }

    /// The sealed PoW header for a nonce against the staged attempt, leaving
    /// that attempt in place. `None` means no attempt with that id is staged;
    /// the consume below then reports the exact reason.
    fn pow_header_for(
        &self,
        template_id: ExternalMiningTemplateId,
        nonce: u128,
    ) -> Option<jetsam_chain::BlockHeader> {
        self.inner
            .lock()
            .ok()?
            .peek_ready(template_id, |prepared| prepared.pow_header(nonce))
    }

    fn begin_proving(
        &self,
        template_id: ExternalMiningTemplateId,
        now: Instant,
        tip_height: u64,
        tip_id: [u8; 32],
    ) -> Result<ExternalMiningProvingAttempt, ExternalMiningConsumeError> {
        let prepared = self
            .inner
            .lock()
            .map_err(|_| ExternalMiningConsumeError::Unavailable)?
            .begin_proving(template_id, now, tip_height, tip_id)?;
        Ok(ExternalMiningProvingAttempt {
            prepared,
            lease: ExternalMiningProvingLease {
                attempts: self.clone(),
                template_id,
            },
        })
    }
}

struct ExternalMiningPreparationLease {
    attempts: ExternalMiningAttemptInvalidator,
    template_id: ExternalMiningTemplateId,
    armed: bool,
}

impl ExternalMiningPreparationLease {
    const fn template_id(&self) -> ExternalMiningTemplateId {
        self.template_id
    }

    fn install_ready(
        mut self,
        prepared: PreparedBlockAttempt,
        parent_height: u64,
        parent_id: [u8; 32],
        now: Instant,
    ) -> Result<(), String> {
        let expires_at = now
            .checked_add(external_mining_template_ttl(
                parent_height.saturating_add(1),
            ))
            .ok_or_else(|| "external template expiry overflow".to_string())?;
        let retained_bytes = prepared.retained_bytes();
        self.attempts
            .inner
            .lock()
            .map_err(|_| "external mining attempt slot lock poisoned".to_string())?
            .install_ready(
                self.template_id,
                prepared,
                parent_height,
                parent_id,
                expires_at,
            )?;
        self.armed = false;
        tracing::debug!(
            template_id = %hex::encode(self.template_id),
            retained_bytes,
            "external mining attempt staged"
        );

        let attempts = self.attempts.clone();
        let template_id = self.template_id;
        tokio::spawn(async move {
            tokio::time::sleep_until(tokio::time::Instant::from_std(expires_at)).await;
            match attempts.inner.lock() {
                Ok(mut slot) => slot.expire_ready(template_id, Instant::now()),
                Err(_) => tracing::error!("external mining attempt slot lock poisoned"),
            }
        });
        Ok(())
    }
}

impl Drop for ExternalMiningPreparationLease {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        match self.attempts.inner.lock() {
            Ok(mut slot) => slot.cancel_preparation(self.template_id),
            Err(_) => tracing::error!("external mining attempt slot lock poisoned"),
        }
    }
}

struct ExternalMiningProvingAttempt {
    prepared: PreparedBlockAttempt,
    lease: ExternalMiningProvingLease,
}

struct ExternalMiningProvingLease {
    attempts: ExternalMiningAttemptInvalidator,
    template_id: ExternalMiningTemplateId,
}

impl Drop for ExternalMiningProvingLease {
    fn drop(&mut self) {
        match self.attempts.inner.lock() {
            Ok(mut slot) => slot.finish_proving(self.template_id),
            Err(_) => tracing::error!("external mining attempt slot lock poisoned"),
        }
    }
}

// ---------------------------------------------------------------------------
// RpcHandler
// ---------------------------------------------------------------------------

/// The JSON-RPC handler.
///
/// Holds shared references to the chain context, mempool, and wallet.
/// All state access goes through `Arc<RwLock<MdbxChainContext>>`.
#[derive(Clone)]
pub struct RpcHandler {
    pub chain: Arc<RwLock<MdbxChainContext>>,
    pub mempool: AsyncMempool,
    /// Shared mempool state with a local-only CPU executor for wallet
    /// authorization verification. P2P and public submitTx keep the ordinary
    /// inbound executor and cannot acquire wallet priority over PoW.
    wallet_submission_mempool: AsyncMempool,
    pub wallet: Arc<dyn WalletOps + Send + Sync>,
    /// Serializes stateful wallet RPC operations from snapshot/reload through
    /// proving and mempool admission. The wallet's short synchronous mutex is
    /// intentionally not held during proving.
    pub wallet_operation_gate: Arc<tokio::sync::Mutex<()>>,
    /// Channel to the P2P layer for queries (peer count, etc.).
    pub p2p_cmd: jetsam_p2p::NetworkCommandSender,
    /// Lock-free reactor heartbeat and queue snapshot. Status RPC remains
    /// responsive even while the chain writer owns its commit lock.
    pub p2p_health: tokio::sync::watch::Receiver<jetsam_p2p::P2PHealthSnapshot>,
    /// Exact canonical-tip notification consumed by networking readiness.
    /// A locally committed RPC block must revoke the previous parent's nonce
    /// authorization synchronously rather than waiting for a polling tick.
    pub canonical_tip_changes: tokio::sync::watch::Sender<jetsam_p2p::object_protocol::ChainPoint>,
    /// The same durable readiness watch consumed by the internal miner.
    pub initial_sync_ready: tokio::sync::watch::Receiver<bool>,
    /// Live mining gate and its authenticated-peer count.
    pub mining_network_ready: tokio::sync::watch::Receiver<bool>,
    pub mining_confirmed_peers: tokio::sync::watch::Receiver<usize>,
    pub mining_required_peers: usize,
    pub isolated_mining: bool,
    /// Immutable process role and CPU plan selected at startup.
    pub internal_mining_enabled: bool,
    pub cpu_backend: String,
    pub available_threads: usize,
    pub worker_threads: usize,
    /// One-shot sender: firing this triggers graceful daemon shutdown
    /// (same effect as Ctrl-C). Wrapped in Mutex so the RPC handler can
    /// take ownership on first call.
    pub stop_tx: Arc<tokio::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
    /// Whether getBlockTemplate/submitBlock are enabled for external PoW workers.
    /// This is true only for nodes explicitly started with `--mode extminer`.
    pub mining_api_enabled: bool,
    /// Explicit configured payout. `None` means resolve the wallet's current
    /// active address for every newly built template.
    pub mining_payout_address: Option<jetsam_poseidon2b::primitives::Address>,
    /// Optional bearer token for external mining API access.
    /// If None, only localhost callers may use getBlockTemplate / submitBlock
    /// (enforced by binding RPC to 127.0.0.1 by default).
    /// If Some(token), callers must include `Authorization: Bearer <token>`.
    pub mining_key: Option<String>,
    /// When true (requires mining_key to be set), external miners may specify
    /// any valid address as `miner_address` in getBlockTemplate and receive
    /// block rewards directly. The node operator earns via off-chain service fees.
    pub allow_custom_coinbase: bool,
    /// True when this endpoint only answers this machine. Read-only detail that
    /// would identify the operator stays behind it.
    pub rpc_is_loopback: bool,
    /// The HistoryStep prover for a block at a given height.
    ///
    /// External mining goes through here, so this is the path most of the
    /// chain's blocks are produced on. The pack is chosen per template, by
    /// the height of the block being built: resolving it once would have the
    /// producer prove the first post-fork block with the pre-fork matrices.
    pub history_step_runtime_for_height: Option<jetsam_miner::HistoryStepRuntimeSelector>,
    /// Process-wide prepared ghost authorization reused by every block attempt.
    pub history_step_ghost: Option<
        Arc<jetsam_recursive::acceptance::history_step::PreparedHistoryStepGhostAuthorization>,
    >,
    /// Every handler clone shares the same one-attempt lifecycle owner.
    external_mining_attempts: ExternalMiningAttemptInvalidator,
    /// Wakes the internal miner when a dynamic wallet payout changes.
    mining_template_changes: tokio::sync::broadcast::Sender<()>,
    /// Node-side proof capacity for external PoW templates. External workers
    /// do not choose the B25/B255 class.
    external_mining_capacity: Arc<Mutex<AdaptiveProofCapacity>>,
    /// The node's v1.5 client objects (M3.8): offered to external-mining
    /// templates, reached by the client-object methods.
    pub client_objects: Option<crate::client_objects::SharedRpcClientObjects>,
    /// The node's record of refused branches (T3.10b, `getObservedBranches`).
    pub observed_branches: crate::observed_branches::SharedObservedBranches,
    /// The parent for which the external-mining path serves a coinbase-only
    /// template. While the tip is that parent, templates on it carry the
    /// coinbase alone; when the parent changes, the next template on it
    /// carries a full selection again.
    external_mining_coinbase_only_parent: Arc<Mutex<Option<[u8; 32]>>>,
}

#[derive(Clone)]
enum WalletSubmissionBuild {
    Payment,
    Consolidation { selected_input_slots: Vec<u32> },
}

#[derive(Clone)]
struct WalletSubmissionRequest {
    to_address: [u8; 32],
    amount_micro_jtm: u64,
    fee_micro_jtm: u64,
    expected_input_count: usize,
    expected_output_count: usize,
    pending_history_amount_micro_jtm: u64,
    build: WalletSubmissionBuild,
    failure_label: &'static str,
}

impl RpcHandler {
    fn require_mining_network(&self) -> RpcResult<()> {
        if *self.mining_network_ready.borrow() {
            Ok(())
        } else {
            Err(rpc_err("mining is waiting for network synchronization"))
        }
    }

    /// Admission gate for template CONSTRUCTION.
    ///
    /// Measured over three hours of node log: `nonce_search_ready` holds only
    /// 33.8% of the time; every announced competing block closes the gate for
    /// the whole of its P2P fetch (median 13 s, p90 24 s for a 540-byte body)
    /// even though THE LOCAL PARENT HAS NOT MOVED. A template sitting on the
    /// committed tip stays valid until the competing block commits — that is a
    /// depth-1 fork race, not a guaranteed orphan. Refusing it outright throws
    /// away 100% of that mining time.
    ///
    /// Validity never rested on this gate: it is guaranteed by the parent locks
    /// and re-checks (TemplateChainSnapshot under the write lock, install_ready
    /// -> tip unchanged, invalidate_for_tip on P2P advance, begin_proving ->
    /// parent == tip, atomic re-check at commit).
    ///
    /// TWO real requirements remain:
    ///  - initial sync finished (never mine during a cold sync);
    ///  - at least one healthy authenticated peer (never mine isolated: a node
    ///    cut off from the network would mine an invisible private fork).
    /// `mining_confirmed_peers` (healthy failure domains) is stable across
    /// suffix-sync churn: it only drops on disconnection, expiry (45 s TTL) or
    /// ancestor incompatibility, never on a bare announcement.
    ///
    /// DEFAULT since integration (CHANGES-FROM-UPSTREAM §5): the relaxed
    /// behaviour applies with no configuration. Escape hatch:
    /// `JETSAM_TEMPLATE_STRICT_GATE=1` restores the full historical gate
    /// (`require_mining_network`), which also refuses templates for the whole
    /// P2P fetch of a competing block. The former `JETSAM_TEMPLATE_NOGATE`
    /// opt-in no longer exists.
    fn require_template_gate(&self) -> RpcResult<()> {
        static TEMPLATE_STRICT_GATE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| {
                std::env::var("JETSAM_TEMPLATE_STRICT_GATE").is_ok_and(|v| v == "1")
            });
        if *TEMPLATE_STRICT_GATE {
            return self.require_mining_network();
        }
        if !*self.initial_sync_ready.borrow() {
            // Same message as the historical gate, so existing clients match.
            return Err(rpc_err("mining is waiting for network synchronization"));
        }
        if !self.isolated_mining && *self.mining_confirmed_peers.borrow() == 0 {
            return Err(rpc_err("mining is waiting for network synchronization"));
        }
        Ok(())
    }

    fn resolved_mining_payout(&self) -> RpcResult<jetsam_poseidon2b::primitives::Address> {
        if let Some(address) = self.mining_payout_address {
            return Ok(address);
        }
        let (_, address) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("wallet not initialized"))?;
        parse_address_param(&address)
    }

    async fn install_wallet_activation(
        &self,
        preview: WalletActivationPreview,
    ) -> RpcResult<(WalletAddressInfo, WalletScanResult)> {
        let (reserved_inputs, reserved_outputs) = self.mempool.reserved_slots().await;
        let chain = self.chain.read().await;
        let snapshot = chain
            .store
            .get_verified_utxos_by_owner(&preview.owner)
            .map_err(|error| rpc_err(error.to_string()))?;
        // Keep the chain read guard alive through the wallet commit. A block
        // writer cannot advance the durable tip between lookup and install.
        let result = self
            .wallet
            .commit_activation_snapshot(preview, snapshot, &reserved_inputs, &reserved_outputs)
            .map_err(rpc_err);
        drop(chain);
        result
    }

    /// The transaction of the active wallet paying `payments`, then carrying
    /// `marker` (value 0), then its change: proven, its inputs reserved until
    /// mined (`walletBuildDestinationPayment`, `walletBuildAdvance`).
    async fn build_marker_payment(
        &self,
        payments: Vec<([u8; 32], u64)>,
        marker: jetsam_poseidon2b::primitives::Address,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::destination::DestinationPaymentResponse> {
        let output_count = payments.len() + 2; // the payments, the marker and, at most, change
        let reserved_outputs = self.mempool.reserved_output_slots().await;
        let (epoch_anchor, log_slots, slot_hints, required, next_height) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            let seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap())
                ^ u64::from_le_bytes(marker.0[8..16].try_into().unwrap());
            let epoch_anchor = next_user_epoch_anchor(&chain).map_err(rpc_err)?;
            let slot_hints =
                collect_empty_slot_hints(&chain, &reserved_outputs, seed, output_count)
                    .map_err(rpc_err)?;
            let required = crate::client_objects::client_payment_required_fee(
                output_count as u64,
                tip.active_slot_count,
                tip.log_slots,
            );
            (
                epoch_anchor,
                tip.log_slots,
                slot_hints,
                required,
                chain.tip_height().saturating_add(1),
            )
        };
        if !jetsam_chain::consensus::destination::state::DestinationRules::current()
            .active_at(next_height)
        {
            return Err(rpc_err("destination objects are carried from the v1.7 height only"));
        }
        let fee = fee_micro_jtm.unwrap_or(required);
        let wallet = Arc::clone(&self.wallet);
        let paid: u64 = payments.iter().map(|(_, amount)| amount).sum();
        let (intent_bytes, input_slots) = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_wallet_proof_cpu(|| {
                wallet.build_client_payment(
                    payments,
                    marker.0,
                    fee,
                    epoch_anchor,
                    slot_hints,
                    log_slots,
                )
            })
            .map_err(|error| format!("wallet proof CPU admission failed: {error}"))
            .and_then(|result| result)
        })
        .await
        .map_err(|error| rpc_err(format!("wallet proof task: {error}")))?
        .map_err(rpc_err)?;
        let payment = jetsam_tx::PagedSpendIntent::from_bytes(&intent_bytes)
            .map_err(|error| rpc_err(format!("intent decode: {error:?}")))?;
        let txid = payment.logical_txid().0;
        let output_slots: Vec<u32> = payment
            .pages
            .iter()
            .flat_map(|page| page.body.live_outputs())
            .map(|(_, output)| output.slot_index)
            .collect();
        // Held until mined, or until no block can include it any more, as a
        // guardian object's payment.
        self.wallet
            .reserve_pending_submission(txid, &input_slots, &output_slots, paid, marker.0)
            .map_err(rpc_err)?;
        let built_at = self.chain.read().await.tip_height();
        self.wallet.track_client_payment(txid, built_at);
        Ok(crate::destination::DestinationPaymentResponse {
            payment_hex: hex::encode(&intent_bytes),
            txid: hex::encode(txid),
            fee_micro_jtm: fee,
            marker: hex::encode(marker.0),
        })
    }

    async fn reload_active_wallet(&self) -> RpcResult<WalletScanResult> {
        let preview = self.wallet.preview_active_reload().map_err(rpc_err)?;
        let (_address, scan) = self.install_wallet_activation(preview).await?;
        Ok(scan)
    }

    async fn submit_wallet_transaction(
        &self,
        request: WalletSubmissionRequest,
    ) -> RpcResult<WalletSendResult> {
        let WalletSubmissionRequest {
            to_address,
            amount_micro_jtm,
            fee_micro_jtm,
            expected_input_count,
            expected_output_count,
            pending_history_amount_micro_jtm,
            build,
            failure_label,
        } = request;
        let call_nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos() as u64;
        let mut last_error = String::new();
        for attempt in 0..3u32 {
            if attempt > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            }
            let reserved_outputs = self.mempool.reserved_output_slots().await;
            let selection = {
                let chain = self.chain.read().await;
                let tip = chain.tip_header();
                let unique_seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap())
                    .wrapping_add(
                        call_nonce
                            .wrapping_add(attempt as u64)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    );
                next_user_epoch_anchor(&chain).and_then(|epoch_anchor| {
                    collect_empty_slot_hints(
                        &chain,
                        &reserved_outputs,
                        unique_seed,
                        jetsam_tx::TX_OUTPUTS,
                    )
                    .map(|slot_hints| (epoch_anchor, tip.log_slots, slot_hints))
                })
            };
            let (epoch_anchor, log_slots, slot_hints) = match selection {
                Ok(selection) => selection,
                Err(error) => {
                    last_error = error;
                    break;
                }
            };
            if slot_hints.len() < expected_output_count {
                last_error = "not enough empty output slots available".to_string();
                break;
            }

            let wallet = Arc::clone(&self.wallet);
            let build_attempt = build.clone();
            let (intent_bytes, input_slots) = match tokio::task::spawn_blocking(move || {
                jetsam_miner::install_wallet_proof_cpu(|| match build_attempt {
                    WalletSubmissionBuild::Payment => wallet.build_send(
                        to_address,
                        amount_micro_jtm,
                        fee_micro_jtm,
                        epoch_anchor,
                        slot_hints,
                        log_slots,
                    ),
                    WalletSubmissionBuild::Consolidation {
                        selected_input_slots,
                    } => wallet.build_consolidation(
                        selected_input_slots,
                        amount_micro_jtm,
                        fee_micro_jtm,
                        epoch_anchor,
                        slot_hints,
                        log_slots,
                    ),
                })
                .map_err(|error| format!("wallet proof CPU admission failed: {error}"))
                .and_then(|result| result)
            })
            .await
            {
                Ok(Ok(parts)) => parts,
                Ok(Err(error)) => {
                    last_error = error;
                    break;
                }
                Err(error) => {
                    last_error = format!("wallet proof task: {error}");
                    break;
                }
            };

            let intent = match jetsam_tx::PagedSpendIntent::from_bytes(&intent_bytes) {
                Ok(intent) => intent,
                Err(error) => {
                    last_error = format!("intent decode: {error:?}");
                    break;
                }
            };
            let facts = jetsam_tx::validate_paged_spend(&intent.pages)
                .map_err(|error| rpc_err(format!("wallet PagedSpend: {error}")))?;
            let input_count = usize::from(facts.live_inputs);
            let output_count = usize::from(facts.live_outputs);
            let actual_fee = facts.fee;
            let failed_txid = facts.logical_txid.0;
            let output_slots: Vec<u32> = intent
                .pages
                .iter()
                .flat_map(|page| page.body.live_outputs())
                .map(|(_, output)| output.slot_index)
                .collect();
            if actual_fee != fee_micro_jtm
                || input_count != expected_input_count
                || output_count != expected_output_count
            {
                last_error = format!(
                    "wallet builder diverged from plan: expected fee/counts {fee_micro_jtm}/{expected_input_count}/{expected_output_count}, got {actual_fee}/{input_count}/{output_count}"
                );
                break;
            }

            let reservation = match PendingAdmissionGuard::reserve(
                Arc::clone(&self.wallet),
                failed_txid,
                input_slots,
                output_slots,
                pending_history_amount_micro_jtm,
                to_address,
            ) {
                Ok(reservation) => reservation,
                Err(error) => {
                    last_error = error;
                    break;
                }
            };
            match self
                .wallet_submission_mempool
                .submit(intent, intent_bytes)
                .await
            {
                Ok(txid) => {
                    reservation.commit();
                    if attempt > 0 {
                        tracing::info!(
                            attempt,
                            failure_label,
                            "wallet submission succeeded after retry"
                        );
                    }
                    return Ok(WalletSendResult {
                        txid: hex::encode(txid.0),
                        amount_micro_jtm,
                        fee_micro_jtm: actual_fee,
                        input_count,
                        output_count,
                    });
                }
                Err(error) => {
                    drop(reservation);
                    last_error = error.to_string();
                }
            }
        }

        Err(rpc_err(format!(
            "{failure_label} failed after 3 attempts: {last_error}"
        )))
    }

    /// v1.7 (F4): the plan of a deposit from the active address for the
    /// Base/EVM `recipient`, refused before anything is built by this build's
    /// rules (no v1.7 height, the next block not above `F`, V4's limits:
    /// `crate::bridge::check_deposit`). The recipient's 20 bytes with it.
    async fn bridge_deposit_plan(
        &self,
        recipient: &str,
        amount_micro_jtm: u64,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<(crate::bridge::BridgeDepositPlan, [u8; 20])> {
        use crate::bridge::{check_deposit, checksummed, deposit_fee, parse_recipient};
        use jetsam_chain::consensus::vault::{deposit_marker, VaultRules};
        let recipient =
            parse_recipient(recipient).map_err(|error| rpc_err(format!("recipient: {error}")))?;
        let rules = VaultRules::current();
        let next_height = self.chain.read().await.tip_height().saturating_add(1);
        check_deposit(amount_micro_jtm, &recipient, next_height, &rules)
            .map_err(|refusal| rpc_err(format!("deposit refused: {refusal}")))?;
        let deposits_from_height = rules
            .deposits_from_height
            .ok_or_else(|| rpc_err("deposit refused: the bridge is not armed in this build"))?;
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let floor = self.mempool.relay_floor().await;
        let fee = fee_micro_jtm.unwrap_or_else(|| deposit_fee(active_slot_count, log_slots, floor));
        let total_micro_jtm = amount_micro_jtm
            .checked_add(fee)
            .ok_or_else(|| rpc_err("amount plus fee overflows u64"))?;
        let (_, from) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("no active wallet address"))?;
        Ok((
            crate::bridge::BridgeDepositPlan {
                recipient: checksummed(&recipient),
                amount_micro_jtm,
                fee_micro_jtm: fee,
                total_micro_jtm,
                from,
                spendable_micro_jtm: self.wallet.get_balance().spendable_micro_jtm,
                vault: rules.vault.to_bech32(),
                marker: hex::encode(deposit_marker(&recipient).0),
                next_height,
                deposits_from_height,
            },
            recipient,
        ))
    }

    async fn collect_slot_hints(&self, count: u32, salt_seed: u64) -> RpcResult<Vec<u32>> {
        let count = (count as usize).min(256);
        if count == 0 {
            return Ok(Vec::new());
        }

        let reserved = self.mempool.reserved_output_slots().await;
        let chain = self.chain.read().await;
        let tip = chain.tip_header();
        let tip_seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap());
        let seed = mix_slot_hint_seed(tip_seed, salt_seed);

        collect_empty_slot_hints(&chain, &reserved, seed, count).map_err(rpc_err)
    }

    /// Owned preparation coordinator. `getBlockTemplate` runs this in its own
    /// Tokio task, so disconnecting the RPC client cannot drop the one-attempt
    /// lease while a detached blocking/Rayon job still owns the template.
    async fn prepare_external_mining_attempt(
        self,
        requested: Option<jetsam_poseidon2b::primitives::Address>,
        preparation: ExternalMiningPreparationLease,
        early: Arc<Mutex<Option<tokio::sync::oneshot::Sender<RpcResult<BlockTemplateResponse>>>>>,
    ) -> RpcResult<BlockTemplateResponse> {
        // NOGATE-TEMPLATE (22/08) : voir require_template_gate().
        self.require_template_gate()?;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let builder = TemplateBuilder::new(self.mempool.clone()).with_client_source(
            self.client_objects
                .clone()
                .map(|objects| objects as jetsam_miner::client_slot::SharedMinerClientSource),
        );
        // Snapshot/reorg installation holds the same gate while it replaces
        // chain, mempool and wallet views. Capture the exact parent+payout
        // boundary under that gate, then release it before witness preparation.
        let wallet_operation = self.wallet_operation_gate.lock().await;
        let (snapshot, addr) = {
            let mut ctx = self.chain.write().await;
            let operator_payout = self.resolved_mining_payout()?;
            let addr = match requested {
                None => operator_payout,
                Some(requested) if self.allow_custom_coinbase => requested,
                Some(requested) if requested.0 == operator_payout.0 => requested,
                Some(_) => {
                    return Err(rpc_err(
                        "miner_address must match the node's configured payout address. \
                         Use empty string \"\" to use the node's address, or start the \
                         node with --allow-custom-coinbase (requires --mining-key) to \
                         allow miners to specify their own payout address.",
                    ));
                }
            };
            let snapshot = TemplateChainSnapshot::from_context(&mut ctx)
                .map_err(|e| rpc_err(format!("template snapshot: {e:?}")))?;
            (snapshot, addr)
        };
        drop(wallet_operation);
        // BLOCK TIMESTAMP — the wall clock, never `parent + 1`.
        //
        // A block's difficulty target is NOT derived from its own timestamp. It
        // is derived from its PARENT's, and every accepting node recomputes it
        // that way — `header.rs::validate_header_inner`, and the test
        // `difficulty_target_is_anchored_on_parent_not_on_self` which proves two
        // children of one parent get the same target whatever they stamp.
        //
        // The previous rule here took `max(MTP + 1, min(parent + 1, now))`,
        // which is `parent + 1` in every practical case. It was introduced on
        // the belief that an earlier stamp makes a block heavier and wins ties.
        // That belief is wrong under the rule above: stamping early wins the
        // stamper nothing at all. What it does instead is tell ASERT that the
        // interval since the parent was one second, so ASERT hardens the target
        // of the NEXT block — for everyone, the stamper included.
        //
        // Measured on mainnet before this fix: the share of blocks stamped
        // `parent + 1` went 0% (h 1019-1118) → 38% → 53% → 62% (last 50) as
        // miners upgraded, because every upgraded node stamps this way. Each
        // such block pushed the target up by up to +29% in one step; the chain
        // stalled 38 minutes between h=1619 and h=1620 under a target inflated
        // 155% in thirteen blocks. With every miner upgraded the ratchet is
        // unbounded: ×1.77 per six-block epoch.
        //
        // The in-process miner never had this problem — it has always used the
        // wall clock (`jetsam_miner/src/template.rs`), and none of its blocks
        // carry a `+1` stamp. This restores the same rule for the RPC template
        // path, so both producers behave identically.
        //
        // Validity (jetsam_chain/consensus/timestamps.rs, header.rs):
        //   timestamp > median of the last 11   AND   timestamp <= now + 120 s
        //   AND, from V1_6, timestamp >= parent - 600 s. The template builder
        //   raises this clock to that bound (`template_timestamp`, the
        //   validator's `lowest_admitted_timestamp`).
        let block_ts = {
            let mtp = median_time_past(&snapshot.prev_timestamps);
            now.max(mtp.saturating_add(1))
        };
        // The cap the block will be judged by is the one active at its own
        // height, the child of this parent.
        let child_height = snapshot.parent.height.saturating_add(1);
        // Shared with the in-process miner: when this exact parent is the one
        // recorded for coinbase-only service, serve the coinbase alone. A
        // template on a parent carries the full selection once per parent,
        // then the coinbase alone while the tip stays on it.
        let template_parent_id = block_id(&snapshot.parent);
        let build_coinbase_only = *self
            .external_mining_coinbase_only_parent
            .lock()
            .map_err(|_| rpc_err("external mining coinbase-only lock poisoned"))?
            == Some(template_parent_id);
        let snapshot_ts = snapshot;
        let max_user_pages = {
            let mut capacity = self
                .external_mining_capacity
                .lock()
                .map_err(|_| rpc_err("external mining capacity lock poisoned"))?;
            // The same re-measurement the in-process miner does, on the same
            // height, so a pool asking for a template past the activation
            // height is told the same page budget the node would have used
            // itself. Without it this path would read launch-pack sizes off
            // the v1.3 ladder for as long as the process lived.
            jetsam_miner::align_terminal_measurement_to_height(
                &mut capacity,
                child_height,
                |height| {
                    self.history_step_runtime_for_height
                        .as_ref()
                        .and_then(|select| select(height))
                },
            )
            .map_err(rpc_err)?;
            capacity.page_limit(child_height)
        };
        let tmpl = match if build_coinbase_only {
            builder
                .build_coinbase_only_from_snapshot(snapshot_ts, addr, block_ts)
                .await
        } else {
            builder
                .build_from_snapshot_with_limit(snapshot_ts, addr, block_ts, max_user_pages)
                .await
        } {
            Some(tmpl) => tmpl,
            None => return Err(rpc_err("template build failed")),
        };

        let height = tmpl.inner.height;
        let n_txs = tmpl.inner.n_txs();
        let tx_input_counts: Vec<usize> = tmpl
            .inner
            .txs
            .iter()
            .map(|tx| tx.body.live_input_count())
            .collect();
        let tx_output_counts: Vec<usize> = tmpl
            .inner
            .txs
            .iter()
            .map(|tx| tx.body.live_output_count())
            .collect();
        let coinbase_value_micro_jtm: u64 = tmpl
            .inner
            .coinbase
            .body
            .live_outputs()
            .map(|(_, output)| output.amount)
            .fold(0u64, |acc, value| acc.saturating_add(value));
        let claimable_fees_micro_jtm = tmpl
            .inner
            .txs
            .iter()
            .map(|tx| {
                jetsam_chain::consensus::claimable_fee_for_tx_body(
                    &tx.body,
                    tmpl.parent.active_slot_count,
                    tmpl.parent.log_slots,
                )
            })
            .fold(0u64, |acc, fee| acc.saturating_add(fee));
        let pow_header = tmpl.header_for_pow(0);
        let pow_fields_hex = encode_pow_fields_hex(&pow_header);
        let diff_target = pow_header.difficulty_target;

        // OVERLAP: the PoW work is COMPLETE here. Return it to the caller and
        // publish it for the next ones, then prove. The miner searches for the
        // nonce during the proof instead of waiting for it.
        let preview_parent_height = tmpl.parent.height;
        let preview_parent_id = block_id(&tmpl.parent);
        // One sequence for this job. The preview and the ready template it
        // becomes describe the SAME work, so they must carry the same number —
        // a pool that saw the sequence change would re-publish an identical job
        // to every miner for nothing.
        let template_seq = next_template_seq();
        let preview_published_at = Instant::now();
        let early_template = BlockTemplateResponse {
            template_id: hex::encode(preparation.template_id()),
            pow_fields_hex: pow_fields_hex.clone(),
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: hex::encode(diff_target),
            height,
            expires_in_seconds: external_mining_template_ttl(height).as_secs(),
            n_txs,
            pow_walk: jetsam_chain::consensus::params::v1_4_active(height),
            tx_input_counts: tx_input_counts.clone(),
            tx_output_counts: tx_output_counts.clone(),
            coinbase_value_micro_jtm,
            claimable_fees_micro_jtm,
            template_seq,
            parent_id: hex::encode(preview_parent_id),
            miner_address: addr.to_bech32(),
            timestamp: pow_header.timestamp,
            state: "preview".to_string(),
            // Freshly published, so the whole window is genuinely left. Every
            // later re-serving recomputes this from the publication instant.
            ttl_remaining_ms: external_mining_template_ttl(height).as_millis() as u64,
            difficulty: difficulty_from_target(&diff_target),
        };
        publish_pow_preview(&early_template, preview_parent_height, preview_parent_id);
        // From here every early return must take the preview back down with it.
        let mut preview_guard = PreviewGuard::new();
        if let Ok(mut slot) = early.lock() {
            if let Some(sender) = slot.take() {
                let _ = sender.send(Ok(early_template));
            }
        }

        // Build and prove the complete nonce-independent HistoryStep before
        // exposing the capability. The worker's only remaining job is PoW.
        let runtime = self
            .history_step_runtime_for_height
            .as_ref()
            .and_then(|select| select(tmpl.inner.height))
            .ok_or_else(|| {
                rpc_err(format!(
                    "no HistoryStep pack for a block at height {}",
                    tmpl.inner.height
                ))
            })?;
        let ghost = self
            .history_step_ghost
            .as_ref()
            .cloned()
            .ok_or_else(|| rpc_err("HistoryStep producer authorization is unavailable"))?;
        let (prepared, prepare_elapsed) = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            let result = jetsam_miner::install_history_step_phase_cpu(|| {
                PreparedBlockAttempt::prepare(tmpl, &runtime, &ghost, now)
            })
            .map_err(|error| format!("HistoryStep CPU admission failed: {error}"))
            .and_then(|result| result);
            (result, started.elapsed())
        })
        .await
        .map_err(|error| rpc_err(format!("HistoryStep preparation task failed: {error}")))?;
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                // Record this parent so the next request for it is served
                // with the coinbase alone; the following parent is served a
                // full template again. Only a full template records the
                // parent here, so one that is already coinbase only leaves
                // the record unchanged.
                if !build_coinbase_only {
                    if let Ok(mut pin) = self.external_mining_coinbase_only_parent.lock() {
                        *pin = Some(template_parent_id);
                    }
                }
                return Err(rpc_err(format!("HistoryStep preparation failed: {error}")));
            }
        };
        // This post-proof re-check used to throw away a FINISHED HistoryStep
        // proof (~6 s) over a transient state, while the preview had ALREADY
        // been published to workers — they were mining a template_id that would
        // never become Ready, and every nonce they found came back "unknown,
        // expired, consumed, or busy" (six solutions out of twelve lost in one
        // measured run). The real staleness guard is the tip check just below,
        // plus install_ready and begin_proving.
        self.require_template_gate()?;

        let proof_class = prepared.proof_class();
        let user_pages = prepared.user_page_count();
        let (previous_page_limit, next_page_limit, b25_prepare_ms_ewma, b255_prepare_ms_ewma) = {
            let mut capacity = self
                .external_mining_capacity
                .lock()
                .map_err(|_| rpc_err("external mining capacity lock poisoned"))?;
            let observed_child_height = prepared.expected_parent_height().saturating_add(1);
            let previous = capacity.page_limit(observed_child_height);
            capacity.observe_preparation(proof_class, prepare_elapsed);
            (
                previous,
                capacity.page_limit(observed_child_height),
                capacity.prepare_ms_ewma(jetsam_chain::consensus::paged_spend::BlockProofClass::B25),
                capacity.prepare_ms_ewma(jetsam_chain::consensus::paged_spend::BlockProofClass::B255),
            )
        };
        tracing::info!(
            mining = "external",
            user_pages,
            ?proof_class,
            max_user_pages,
            previous_page_limit,
            next_page_limit,
            history_step_ms = prepare_elapsed.as_millis(),
            b25_prepare_ms_ewma,
            b255_prepare_ms_ewma,
            "external mining template proved"
        );

        let parent_height = prepared.expected_parent_height();
        let parent_id = prepared.expected_parent_id();
        {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            if tip.height != parent_height || block_id(tip) != parent_id {
                return Err(rpc_err(
                    "chain tip changed while preparing external mining template",
                ));
            }
        }

        let template_id = preparation.template_id();
        preparation
            .install_ready(prepared, parent_height, parent_id, Instant::now())
            .map_err(|error| rpc_err(format!("install external mining attempt: {error}")))?;
        // The template is submittable now, so the published preview describes
        // real, usable work. Everything before this point was a failure path.
        preview_guard.disarm();
        Ok(BlockTemplateResponse {
            template_id: hex::encode(template_id),
            pow_fields_hex,
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: hex::encode(diff_target),
            height,
            expires_in_seconds: external_mining_template_ttl(height).as_secs(),
            n_txs,
            pow_walk: jetsam_chain::consensus::params::v1_4_active(height),
            tx_input_counts,
            tx_output_counts,
            coinbase_value_micro_jtm,
            claimable_fees_micro_jtm,
            // Same job as the preview above, so the same sequence.
            template_seq,
            parent_id: hex::encode(parent_id),
            miner_address: addr.to_bech32(),
            timestamp: pow_header.timestamp,
            state: "ready".to_string(),
            // Measured from publication, not assumed: proving took real time,
            // and a pool told it had the full window would hand out work that
            // dies under its miners.
            ttl_remaining_ms: external_mining_template_ttl(height)
                .saturating_sub(preview_published_at.elapsed())
                .as_millis() as u64,
            difficulty: difficulty_from_target(&diff_target),
        })
    }

    /// Seal the sole miner-controlled value into an immutable node-owned
    /// template, check the exact parent and PoW, then finalize it through the
    /// node-owned consensus path.
    async fn finalize_node_owned_template_after_nonce(
        &self,
        prepared: PreparedBlockAttempt,
        nonce: u128,
        nonce_submitted_at: Instant,
    ) -> RpcResult<String> {
        // The consume is already irreversible at this point ("cannot be
        // retried"), so discarding the block over a transient network state is
        // a dead loss. The parent check just below guards against staleness.
        // Consume happened before this check, so a stale or losing template
        // cannot be retried. Atomic apply repeats the parent checks under the
        // chain write lock and closes the race with a peer block.
        {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            if tip.height != prepared.expected_parent_height()
                || block_id(tip) != prepared.expected_parent_id()
            {
                return Err(rpc_err("stale external mining template parent"));
            }
        }

        validate_pow(&prepared.pow_header(nonce))
            .map_err(|error| rpc_err(format!("proof of work: {error}")))?;

        let seal_started = Instant::now();
        // The same pack that prepared this attempt seals it: the height is
        // the one the attempt was built for, not the tip as it is now.
        let sealed_height = prepared.pow_header(nonce).height;
        let runtime = self
            .history_step_runtime_for_height
            .as_ref()
            .and_then(|select| select(sealed_height))
            .ok_or_else(|| {
                rpc_err(format!(
                    "no HistoryStep pack for a block at height {sealed_height}"
                ))
            })?;
        let proved = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_history_step_phase_cpu(|| prepared.prove(&runtime, nonce))
                .map_err(|error| format!("HistoryStep CPU admission failed: {error}"))?
        })
        .await
        .map_err(|error| rpc_err(format!("HistoryStep task failed: {error}")))?
        .map_err(|error| rpc_err(format!("HistoryStep prove failed: {error}")))?;
        // The block is FULLY proved at this point. Integrity is guaranteed by
        // the parent re-check under the write lock at commit time; the
        // transient gate used to throw away a finished block.
        let seal_ms = seal_started.elapsed().as_millis();
        // Serialize canonical commit + wallet delta + mempool view replacement.
        let wallet_operation = self.wallet_operation_gate.lock().await;
        let chain = Arc::clone(&self.chain);
        let wallet = Arc::clone(&self.wallet);
        let canonical_tip_changes = self.canonical_tip_changes.clone();
        let (committed, new_view) = tokio::task::spawn_blocking(move || {
            let mut ctx = chain.blocking_write();
            let committed = proved
                .commit(&mut ctx)
                .map_err(|error| format!("consensus: {error}"))?;
            if let Err(error) = wallet.on_accepted_block(committed.block()) {
                tracing::error!(
                    height = committed.block().header.height,
                    %error,
                    "committed RPC block but wallet update failed"
                );
            }
            let view = jetsam_mempool::ChainView::from_mdbx(&ctx);
            canonical_tip_changes.send_replace(jetsam_p2p::object_protocol::ChainPoint::new(
                committed.block().header.height,
                block_id(&committed.block().header),
            ));
            Ok::<_, String>((committed, view))
        })
        .await
        .map_err(|error| rpc_err(format!("block commit task failed: {error}")))?
        .map_err(rpc_err)?;

        let block = committed.block();
        let height = block.header.height;
        let hash = block_id(&block.header);
        let confirmed = jetsam_chain::try_compute_logical_txids(&block.transactions)
            .expect("locally committed block has a canonical logical tx stream");
        let n_txs = confirmed.len();
        self.mempool
            .on_new_block(&confirmed, height, new_view)
            .await;
        if let Some(objects) = &self.client_objects {
            objects.on_block_committed(block);
        }
        drop(wallet_operation);

        tracing::info!(
            height,
            hash = %hex::encode(hash),
            txs = n_txs,
            mining = "external",
            seal_ms,
            nonce_to_commit_ms = nonce_submitted_at.elapsed().as_millis(),
            "block accepted"
        );

        let (_block, bundle) = committed.into_parts();
        let mut command = jetsam_p2p::NetworkCommand::AnnounceBlock { bundle };
        loop {
            match self.p2p_cmd.try_send(command) {
                Ok(()) => break,
                Err(tokio::sync::mpsc::error::TrySendError::Full(returned)) => {
                    command = returned;
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                    tracing::error!(
                        height,
                        "P2P command lanes closed before RPC-submitted block announcement"
                    );
                    break;
                }
            }
        }

        Ok(hex::encode(hash))
    }
}

#[async_trait]
impl JetsamApiServer for RpcHandler {
    // -----------------------------------------------------------------------
    // Chain state (always available)
    // -----------------------------------------------------------------------

    async fn block_count(&self) -> RpcResult<u64> {
        let chain = self.chain.read().await;
        Ok(chain.tip_height())
    }

    async fn get_chain_info(&self) -> RpcResult<ChainInfo> {
        let chain = self.chain.read().await;
        let tip = chain.tip_header();
        Ok(ChainInfo {
            height: chain.tip_height(),
            best_hash: hex::encode(chain.tip_hash()),
            difficulty_target: hex::encode(tip.difficulty_target),
            active_slot_count: tip.active_slot_count,
            log_slots: tip.log_slots,
            circulating_supply_micro_jtm: chain.state.circulating_supply_micro_jtm.to_string(),
            // Read-only, at most once a minute whatever the callers do.
            storage: chain
                .store
                .database_health_cached(STORAGE_HEALTH_MAX_AGE)
                .ok()
                .map(|health| StorageHealthInfo::from(&health)),
            node_version: Some(env!("CARGO_PKG_VERSION").to_string()),
        })
    }

    async fn get_header_by_height(&self, height: u64) -> RpcResult<Option<String>> {
        let chain = self.chain.read().await;
        match chain.get_header_from_store(height) {
            Ok(Some(hdr)) => {
                let mut buf = Vec::new();
                hdr.encode(&mut buf);
                Ok(Some(hex::encode(buf)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_header_by_hash(&self, hash: String) -> RpcResult<Option<String>> {
        let hash_bytes = decode_32_byte_hex("hash", &hash)?;
        let chain = self.chain.read().await;
        match chain.store.get_header_by_hash(&hash_bytes) {
            Ok(Some(hdr)) => {
                let mut buf = Vec::new();
                hdr.encode(&mut buf);
                Ok(Some(hex::encode(buf)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_history_step_terminal(&self) -> RpcResult<Option<String>> {
        let chain = self.chain.read().await;
        history_step_terminal_bytes(&chain)
            .map(|bytes| bytes.map(hex::encode))
            .map_err(rpc_err)
    }

    async fn get_slot(&self, slot_index: u32) -> RpcResult<SlotInfo> {
        let chain = self.chain.read().await;
        let tip = chain.tip_header();
        let log_slots = tip.log_slots;
        if (slot_index as u64) >= (1u64 << log_slots) {
            return Err(rpc_err(format!(
                "slot {slot_index} out of range (log_slots={log_slots})"
            )));
        }
        use jetsam_chain::fri_state::SlotValue;
        let sv = read_canonical_slot(&chain, slot_index, &mut HashMap::new()).map_err(rpc_err)?;
        // Decode both packed limbs independently so the response always reflects
        // the actual FRI state. Never suppress them based on `empty` — that would
        // hide a malformed all-zero-owner/non-zero-value state.
        let value = sv.amount();
        let creation_id = sv.creation_id();
        let empty = sv == SlotValue::EMPTY;
        let owner_bytes = {
            let mut b = [0u8; 32];
            b[..16].copy_from_slice(&sv.owner_hi.0.to_le_bytes());
            b[16..].copy_from_slice(&sv.owner_lo.0.to_le_bytes());
            b
        };
        use jetsam_poseidon2b::primitives::Address;
        let owner = if empty {
            String::new()
        } else {
            Address(owner_bytes).to_bech32()
        };
        Ok(SlotInfo {
            slot_index,
            value,
            creation_id,
            owner,
            empty,
        })
    }

    async fn get_active_slot_count(&self) -> RpcResult<u64> {
        let chain = self.chain.read().await;
        Ok(chain.state.active_slot_count)
    }

    async fn get_state_info(&self) -> RpcResult<StateInfo> {
        use jetsam_chain::consensus::params::{EXPAND_DENOM, EXPAND_NUM, LOG_SLOTS_MAX};
        use jetsam_chain::fri_state::LOG_SEGMENT_SIZE;
        let chain = self.chain.read().await;
        let tip = chain.tip_header();
        let log_slots = tip.log_slots;
        let active = tip.active_slot_count;

        let capacity = 1u64.checked_shl(log_slots).unwrap_or(u64::MAX);

        // Total number of segments = 2^(log_slots - LOG_SEGMENT_SIZE)
        // At genesis (log_slots=24, LOG_SEGMENT_SIZE=16): 256 segments.
        let num_segments = if log_slots as usize > LOG_SEGMENT_SIZE {
            1usize << (log_slots as usize - LOG_SEGMENT_SIZE)
        } else {
            1
        };

        // Populated = segments with at least one live UTXO. Fully-empty touched
        // segments are dematerialised and excluded from RAM, disk, and snapshots.
        let materialized_in_ram = chain.state.state.materialized_segment_ids().count();
        // Per-materialized-segment RAM size:
        //   3 columns (values, owners_hi, owners_lo)
        //   × 2^LOG_SEGMENT_SIZE slots
        //   × 16 bytes per Block128
        // = 3 × 65536 × 16 = 3,145,728 bytes = 3 MB
        let seg_size_bytes: u64 = 3 * (1u64 << LOG_SEGMENT_SIZE) * 16;

        // RAM is still materialized densely while a segment is hot. Durable
        // state and snapshots use canonical sparse records instead.
        let state_bytes_ram = (materialized_in_ram as u64).saturating_mul(seg_size_bytes);
        let state_bytes_disk = chain
            .store
            .encoded_state_bytes()
            .map_err(|error| rpc_err(error.to_string()))?;
        // Theoretical maxima are deliberately reported separately.  The
        // current slot domain grows at the consensus expansion boundary, so
        // its fully-materialised size is not the lifetime protocol ceiling.
        let max_encoded_segment_bytes =
            jetsam_chain::storage::max_encoded_segment_len_for_eff_log(LOG_SEGMENT_SIZE as u8)
                .unwrap_or(usize::MAX) as u64;
        let state_bytes_current_domain_max =
            (num_segments as u64).saturating_mul(max_encoded_segment_bytes);
        let protocol_num_segments = if LOG_SLOTS_MAX as usize > LOG_SEGMENT_SIZE {
            1u64 << (LOG_SLOTS_MAX as usize - LOG_SEGMENT_SIZE)
        } else {
            1
        };
        let state_bytes_protocol_max =
            protocol_num_segments.saturating_mul(max_encoded_segment_bytes);

        let fill_pct = if capacity > 0 {
            (active as f64 / capacity as f64 * 10000.0).round() / 100.0
        } else {
            0.0
        };

        let trigger_slots = capacity
            .saturating_mul(EXPAND_NUM)
            .checked_div(EXPAND_DENOM)
            .unwrap_or(0);
        let slots_until_expand = trigger_slots as i64 - active as i64;

        Ok(StateInfo {
            log_slots,
            capacity,
            active_slots: active,
            fill_pct,
            slots_until_expand,
            expand_trigger_pct: (EXPAND_NUM * 100 / EXPAND_DENOM) as u8,
            log_slots_max: LOG_SLOTS_MAX,
            // Real current size (non-zero segments only)
            state_bytes: state_bytes_disk,
            state_size_human: format!(
                "{} materialized RAM  /  {} encoded state  /  {} encoded at 2^{}  /  {} encoded protocol max",
                human_bytes(state_bytes_ram),
                human_bytes(state_bytes_disk),
                human_bytes(state_bytes_current_domain_max),
                log_slots,
                human_bytes(state_bytes_protocol_max),
            ),
        })
    }

    async fn get_state_map(&self) -> RpcResult<StateMapInfo> {
        use jetsam_chain::fri_state::LOG_SEGMENT_SIZE;

        const MAX_BUCKETS: usize = 256;
        let chain = self.chain.read().await;
        let log_slots = chain.tip_header().log_slots;
        let num_segments = if log_slots as usize > LOG_SEGMENT_SIZE {
            1usize << (log_slots as usize - LOG_SEGMENT_SIZE)
        } else {
            1
        };
        let bucket_count = num_segments.clamp(1, MAX_BUCKETS);
        let capacity = 1u64.checked_shl(log_slots).unwrap_or(u64::MAX);
        let bucket_capacity = capacity / bucket_count as u64;
        let mut live_counts = vec![0u64; bucket_count];
        for segment_id in 0..num_segments {
            let bucket = segment_id.saturating_mul(bucket_count) / num_segments;
            live_counts[bucket] = live_counts[bucket].saturating_add(u64::from(
                chain.state.state.segment_live_count(segment_id as u16),
            ));
        }
        Ok(StateMapInfo {
            log_slots,
            bucket_capacity,
            live_counts,
        })
    }

    // -----------------------------------------------------------------------
    // New chain methods
    // -----------------------------------------------------------------------

    async fn get_block_hash(&self, height: u64) -> RpcResult<Option<String>> {
        let chain = self.chain.read().await;
        match chain.get_header_from_store(height) {
            Ok(Some(hdr)) => Ok(Some(hex::encode(block_id(&hdr)))),
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_block_header(&self, height: u64) -> RpcResult<Option<BlockHeaderInfo>> {
        let chain = self.chain.read().await;
        match chain.get_header_from_store(height) {
            Ok(Some(header)) => Ok(Some(block_header_info(&header))),
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_block_header_by_hash(&self, hash: String) -> RpcResult<Option<BlockHeaderInfo>> {
        let hash_bytes = decode_32_byte_hex("hash", &hash)?;
        let chain = self.chain.read().await;
        match chain.store.get_header_by_hash(&hash_bytes) {
            Ok(Some(header)) => Ok(Some(block_header_info(&header))),
            Ok(None) => Ok(None),
            Err(error) => Err(rpc_err(error.to_string())),
        }
    }

    async fn get_slots_by_owner(&self, address: String) -> RpcResult<Vec<SlotInfo>> {
        use jetsam_poseidon2b::primitives::Address;
        let addr =
            Address::parse(&address).map_err(|e| rpc_err(format!("invalid address: {e}")))?;
        let chain = self.chain.read().await;
        let snapshot = chain
            .store
            .get_verified_utxos_by_owner(&addr.0)
            .map_err(|e| rpc_err(e.to_string()))?;
        Ok(snapshot
            .utxos
            .into_iter()
            .map(|utxo| SlotInfo {
                slot_index: utxo.slot_index,
                value: utxo.amount,
                creation_id: utxo.creation_id,
                owner: address.clone(),
                empty: false,
            })
            .collect())
    }

    async fn get_tx(&self, txhash: String) -> RpcResult<Option<TxInfo>> {
        let hash_bytes = decode_32_byte_hex("txhash", &txhash)?;
        let chain = self.chain.read().await;
        match chain.store.get_tx_index(&hash_bytes) {
            Ok(Some((height, tx_position))) => {
                let block_hash = chain
                    .get_header_from_store(height)
                    .ok()
                    .flatten()
                    .map(|h| hex::encode(block_id(&h)))
                    .unwrap_or_default();
                Ok(Some(TxInfo {
                    tx_hash: txhash,
                    height,
                    block_hash,
                    tx_position,
                }))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_block(&self, height: u64) -> RpcResult<Option<String>> {
        let chain = self.chain.read().await;
        match chain.store.get_recent_block(height) {
            Ok(Some(bytes)) => Ok(Some(hex::encode(bytes))),
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_deposit_block(&self, height: u64) -> RpcResult<Option<String>> {
        let chain = self.chain.read().await;
        match chain.store.get_canonical_deposit_block(height) {
            Ok(Some(bytes)) => Ok(Some(hex::encode(bytes))),
            Ok(None) => Ok(None),
            Err(e) => Err(rpc_err(e.to_string())),
        }
    }

    async fn get_block_details(&self, height: u64) -> RpcResult<Option<BlockDetailsInfo>> {
        let (header, retained_bytes) = {
            let chain = self.chain.read().await;
            let Some(header) = chain
                .get_header_from_store(height)
                .map_err(|error| rpc_err(error.to_string()))?
            else {
                return Ok(None);
            };
            let retained = chain
                .store
                .get_recent_accepted_block_bundle_bounded(height)
                .map_err(|error| rpc_err(error.to_string()))?;
            (header, retained)
        };
        let header_info = block_header_info(&header);
        let Some(bundle_bytes) = retained_bytes else {
            return Ok(Some(BlockDetailsInfo {
                header: header_info,
                retained: None,
            }));
        };

        let bundle = jetsam_chain::AcceptedBlockBundle::decode(&bundle_bytes)
            .map_err(|error| rpc_err(format!("decode retained block bundle: {error}")))?;
        let block = jetsam_chain::Block::from_bytes(bundle.block_bytes())
            .map_err(|error| rpc_err(format!("decode retained block: {error:?}")))?;
        if block.header != header {
            return Err(rpc_err(
                "retained block header does not match canonical header",
            ));
        }
        let generation =
            jetsam_chain::consensus::params::HistoryStepPackGeneration::at_height(header.height);
        let stream =
            jetsam_chain::validate_block_page_stream_in(&block.transactions, generation)
                .map_err(|error| rpc_err(format!("decode retained transaction stream: {error}")))?;
        let logical_txids = jetsam_chain::try_compute_logical_txids(&block.transactions)
            .map_err(|error| rpc_err(format!("derive retained transaction ids: {error}")))?;
        let coinbase = block
            .transactions
            .first()
            .ok_or_else(|| rpc_err("retained block is missing coinbase"))?;
        let reward_micro_jtm = coinbase
            .body
            .live_outputs()
            .map(|(_, output)| output.amount)
            .fold(0u64, u64::saturating_add);
        let coinbase_outputs = u16::try_from(coinbase.body.live_outputs().count())
            .map_err(|_| rpc_err("coinbase output count does not fit u16"))?;
        let development_outputs = if stream.has_development_payout {
            u16::try_from(block.transactions[1].body.live_outputs().count())
                .map_err(|_| rpc_err("development payout output count does not fit u16"))?
        } else {
            0
        };
        let minted_outputs = u64::from(stream.live_outputs)
            .checked_add(u64::from(coinbase_outputs))
            .and_then(|count| count.checked_add(u64::from(development_outputs)))
            .ok_or_else(|| rpc_err("retained block output count overflow"))?;
        let mut alloc_cursor = header
            .alloc_counter
            .checked_sub(minted_outputs)
            .ok_or_else(|| rpc_err("retained block allocator counter underflow"))?;

        let mut transactions = Vec::with_capacity(logical_txids.len());
        let mut coinbase_output_details = Vec::with_capacity(usize::from(coinbase_outputs));
        for (lane, output) in coinbase.body.live_outputs() {
            alloc_cursor = alloc_cursor
                .checked_add(1)
                .ok_or_else(|| rpc_err("retained block allocator counter overflow"))?;
            coinbase_output_details.push(BlockTransactionOutputInfo {
                page: 0,
                lane: lane as u8,
                slot_index: output.slot_index,
                amount_micro_jtm: output.amount,
                owner: output.owner.to_bech32(),
                creation_id: jetsam_chain::consensus::params::coinbase_creation_id(header.height),
            });
        }
        let coinbase_txid = hex::encode(logical_txids[0].0);
        transactions.push(BlockTransactionInfo {
            position: 0,
            txid: coinbase_txid.clone(),
            page_count: 1,
            live_inputs: 0,
            live_outputs: coinbase_outputs,
            fee_micro_jtm: 0,
            coinbase: true,
            development_payout: false,
            epoch_anchor: hex::encode(coinbase.body.epoch_anchor),
            input_owner: None,
            input_sum_micro_jtm: "0".into(),
            output_sum_micro_jtm: reward_micro_jtm.to_string(),
            page_hashes: vec![coinbase_txid],
            inputs: Vec::new(),
            outputs: coinbase_output_details,
        });

        if stream.has_development_payout {
            let payout = &block.transactions[1];
            let mut payout_outputs = Vec::with_capacity(usize::from(development_outputs));
            let mut payout_output_sum = 0u128;
            for (lane, output) in payout.body.live_outputs() {
                alloc_cursor = alloc_cursor
                    .checked_add(1)
                    .ok_or_else(|| rpc_err("retained block allocator counter overflow"))?;
                payout_output_sum = payout_output_sum
                    .checked_add(u128::from(output.amount))
                    .ok_or_else(|| rpc_err("development payout sum overflow"))?;
                payout_outputs.push(BlockTransactionOutputInfo {
                    page: 0,
                    lane: lane as u8,
                    slot_index: output.slot_index,
                    amount_micro_jtm: output.amount,
                    owner: output.owner.to_bech32(),
                    creation_id: alloc_cursor,
                });
            }
            let payout_txid = hex::encode(logical_txids[1].0);
            transactions.push(BlockTransactionInfo {
                position: 1,
                txid: payout_txid.clone(),
                page_count: 1,
                live_inputs: 0,
                live_outputs: development_outputs,
                fee_micro_jtm: 0,
                coinbase: true,
                development_payout: true,
                epoch_anchor: hex::encode(payout.body.epoch_anchor),
                input_owner: None,
                input_sum_micro_jtm: "0".into(),
                output_sum_micro_jtm: payout_output_sum.to_string(),
                page_hashes: vec![payout_txid],
                inputs: Vec::new(),
                outputs: payout_outputs,
            });
        }

        for (index, group) in stream.groups.iter().enumerate() {
            let start = stream.user_body_start(usize::from(group.start_page));
            let end = start
                .checked_add(usize::from(group.page_count))
                .ok_or_else(|| rpc_err("retained transaction page range overflow"))?;
            let pages = block
                .transactions
                .get(start..end)
                .ok_or_else(|| rpc_err("retained transaction page range is unavailable"))?;

            let mut inputs = Vec::with_capacity(usize::from(group.spend.live_inputs));
            let mut outputs = Vec::with_capacity(usize::from(group.spend.live_outputs));
            let mut page_hashes = Vec::with_capacity(pages.len());
            for (page_index, page) in pages.iter().enumerate() {
                page_hashes.push(hex::encode(page.txid().0));
                for (lane, input) in page.body.live_inputs() {
                    inputs.push(BlockTransactionInputInfo {
                        page: page_index as u16,
                        lane: lane as u8,
                        slot_index: input.slot_index,
                        amount_micro_jtm: input.amount,
                        creation_id: input.creation_id,
                    });
                }
                for (lane, output) in page.body.live_outputs() {
                    alloc_cursor = alloc_cursor
                        .checked_add(1)
                        .ok_or_else(|| rpc_err("retained block allocator counter overflow"))?;
                    outputs.push(BlockTransactionOutputInfo {
                        page: page_index as u16,
                        lane: lane as u8,
                        slot_index: output.slot_index,
                        amount_micro_jtm: output.amount,
                        owner: output.owner.to_bech32(),
                        creation_id: alloc_cursor,
                    });
                }
            }

            transactions.push(BlockTransactionInfo {
                position: stream.user_logical_index(index) as u16,
                txid: hex::encode(group.spend.logical_txid.0),
                page_count: group.page_count,
                live_inputs: group.spend.live_inputs,
                live_outputs: group.spend.live_outputs,
                fee_micro_jtm: group.spend.fee,
                coinbase: false,
                development_payout: false,
                epoch_anchor: hex::encode(group.spend.epoch_anchor),
                input_owner: Some(group.spend.input_owner.to_bech32()),
                input_sum_micro_jtm: group.spend.input_sum.to_string(),
                output_sum_micro_jtm: group.spend.output_sum.to_string(),
                page_hashes,
                inputs,
                outputs,
            });
        }
        if alloc_cursor != header.alloc_counter {
            return Err(rpc_err(
                "retained transaction outputs do not match the header allocator counter",
            ));
        }
        let total_fees_micro_jtm = stream
            .groups
            .iter()
            .map(|group| u128::from(group.spend.fee))
            .sum::<u128>()
            .to_string();
        let proof_class = proof_class_label(stream.proof_class, generation);
        let retained = RetainedBlockInfo {
            proof_class,
            logical_transactions: logical_txids.len() as u16,
            user_pages: stream.page_count,
            live_inputs: stream.live_inputs,
            live_outputs: stream
                .live_outputs
                .saturating_add(coinbase_outputs)
                .saturating_add(development_outputs),
            reward_micro_jtm,
            reward_eld: crate::types::microjetsam_to_eld(reward_micro_jtm),
            total_fees_micro_jtm,
            block_bytes: bundle.block_bytes().len() as u64,
            history_step_bytes: bundle.history_step_terminal_bytes().len() as u64,
            bundle_bytes: bundle_bytes.len() as u64,
            transactions,
        };
        Ok(Some(BlockDetailsInfo {
            header: header_info,
            retained: Some(retained),
        }))
    }

    async fn get_recent_transactions(
        &self,
        page: u32,
        page_size: u32,
        address: Option<String>,
    ) -> RpcResult<RecentTransactionsPage> {
        use jetsam_poseidon2b::primitives::Address;

        const MAX_PAGE_SIZE: u32 = 32;
        let page_size = page_size.clamp(1, MAX_PAGE_SIZE);
        let filter = address
            .as_deref()
            .map(Address::parse)
            .transpose()
            .map_err(|error| rpc_err(format!("invalid address: {error}")))?;
        let canonical_address = filter.as_ref().map(Address::to_bech32);

        let (tip_height, retained_from_height, retained) = {
            let chain = self.chain.read().await;
            let tip_height = chain.tip_height();
            let retained_from_height = if tip_height == 0 {
                0
            } else {
                tip_height
                    .saturating_sub(RECENT_BLOCK_RETENTION_DEPTH.saturating_sub(1))
                    .max(1)
            };
            let mut retained = Vec::new();
            for height in (retained_from_height..=tip_height).rev() {
                let Some(header) = chain
                    .get_header_from_store(height)
                    .map_err(|error| rpc_err(error.to_string()))?
                else {
                    return Err(rpc_err(format!("canonical header {height} is unavailable")));
                };
                if let Some(bundle) = chain
                    .store
                    .get_recent_accepted_block_bundle_bounded(height)
                    .map_err(|error| rpc_err(error.to_string()))?
                {
                    retained.push((header, bundle));
                }
            }
            (tip_height, retained_from_height, retained)
        };

        let mut transactions = Vec::new();
        for (header, bundle) in retained {
            transactions.extend(
                retained_transaction_summaries(&header, &bundle, filter.as_ref())
                    .map_err(rpc_err)?,
            );
        }

        let total = transactions.len();
        let total_pages = if total == 0 {
            0
        } else {
            u32::try_from(total.div_ceil(page_size as usize)).unwrap_or(u32::MAX)
        };
        let page = if total_pages == 0 {
            1
        } else {
            page.max(1).min(total_pages)
        };
        let offset = (page.saturating_sub(1) as usize).saturating_mul(page_size as usize);
        let transactions = transactions
            .into_iter()
            .skip(offset)
            .take(page_size as usize)
            .collect();

        Ok(RecentTransactionsPage {
            page,
            page_size,
            total,
            total_pages,
            tip_height,
            retained_from_height,
            address: canonical_address,
            transactions,
        })
    }

    // -----------------------------------------------------------------------
    // Mining / network info
    // -----------------------------------------------------------------------

    async fn get_mining_info(&self) -> RpcResult<MiningInfo> {
        use jetsam_chain::consensus::emission::block_reward;
        let chain = self.chain.read().await;
        let tip = chain.tip_header();
        let height = chain.tip_height();
        let diff = tip.difficulty_target;
        let diff_bits = jetsam_chain::consensus::target_leading_zero_bits(&diff);
        // JETSAM CHANGE: the reward is a function of height, not state depth.
        // Report the reward of the block a miner would build NEXT, which is
        // what a miner asking for mining info actually needs.
        let reward = block_reward(height.saturating_add(1));
        Ok(MiningInfo {
            height,
            difficulty_bits: diff_bits,
            difficulty_target: hex::encode(diff),
            block_reward_micro_jtm: reward,
            block_reward_eld: reward as f64 / 1_000_000.0,
            active_slot_count: tip.active_slot_count,
            pow_hashrate_hps: jetsam_miner::local_hashrate_hps(),
            pow_hashes_total: jetsam_miner::local_pow_hashes(),
            // Where the rewards land is told to a local client, or to a caller
            // that already holds the bearer. On an endpoint reachable from
            // outside with no bearer, publishing it tied an IP address to an
            // amount of money for anyone who asked.
            payout_address: (self.rpc_is_loopback || self.mining_key.is_some())
                .then(|| self.resolved_mining_payout().ok().map(|a| a.to_bech32()))
                .flatten(),
            // The block a miner would build NEXT, same height the reward above
            // is computed for. A caller that asked about the tip instead would
            // flip one block late, i.e. exactly once, on the block that matters.
            pow_walk: jetsam_chain::consensus::params::v1_4_active(height.saturating_add(1)),
        })
    }

    async fn get_peer_count(&self) -> RpcResult<usize> {
        // An unanswerable question is an error, not a zero. Returning 0 when
        // the P2P task cannot be reached told a wallet "you have no peers",
        // which sends its owner looking for a firewall problem instead of a
        // node that is still starting or already stopping. Callers that
        // display this — the desktop app among them — already show nothing at
        // all on an RPC error, which is the honest rendering.
        match jetsam_p2p::P2PNetwork::peer_count_via(&self.p2p_cmd).await {
            Some(count) => Ok(count),
            None => Err(mining_err(
                crate::types::ERR_MINING_NOT_READY,
                "the P2P task did not answer; the node is starting or stopping",
            )),
        }
    }

    async fn get_peer_versions(&self) -> RpcResult<crate::types::PeerVersionsInfo> {
        match jetsam_p2p::P2PNetwork::peer_versions_via(&self.p2p_cmd).await {
            // Who our neighbours are is told to the operator only, as the
            // payout address is in `getMiningInfo`.
            Some(observed) => Ok(peer_versions_view(
                observed,
                self.rpc_is_loopback || self.mining_key.is_some(),
                jetsam_p2p::peer_versions::unix_now_secs(),
            )),
            None => Err(mining_err(
                crate::types::ERR_MINING_NOT_READY,
                "the P2P task did not answer; the node is starting or stopping",
            )),
        }
    }

    async fn get_observed_branches(
        &self,
        since_unix: u64,
    ) -> RpcResult<crate::observed_branches::ObservedBranchesResponse> {
        let (tip, work) = {
            let chain = self.chain.read().await;
            (
                jetsam_p2p::object_protocol::ChainPoint::new(chain.tip_height(), chain.tip_hash()),
                *chain.tip_chain_work(),
            )
        };
        crate::observed_branches::get_observed_branches(
            self.observed_branches.clone(),
            since_unix,
            tip,
            work,
        )
        .await
    }

    async fn get_node_status(&self) -> RpcResult<NodeStatus> {
        let p2p = self.p2p_health.borrow().clone();
        let heartbeat_age = p2p.updated_at.elapsed();
        Ok(NodeStatus {
            synced: *self.initial_sync_ready.borrow(),
            mining: self.internal_mining_enabled,
            mining_ready: *self.mining_network_ready.borrow(),
            mining_confirmed_peers: *self.mining_confirmed_peers.borrow(),
            mining_required_peers: self.mining_required_peers,
            isolated_mining: self.isolated_mining,
            backend: self.cpu_backend.clone(),
            available_threads: self.available_threads,
            worker_threads: self.worker_threads,
            p2p_healthy: p2p.sequence > 0 && heartbeat_age <= std::time::Duration::from_secs(30),
            p2p_heartbeat_age_ms: heartbeat_age.as_millis().min(u128::from(u64::MAX)) as u64,
            p2p_connected_peers: p2p.connected_peers,
            p2p_dispatchable_peers: p2p.dispatchable_peers,
            p2p_relay_reservations: p2p.relay_reservations,
            p2p_control_queue: p2p.control_queue,
            p2p_header_queue: p2p.header_queue,
            p2p_data_queue: p2p.data_queue,
            p2p_pending_requests: p2p.pending_requests,
        })
    }

    async fn estimate_fee(&self, n_outputs: u32) -> RpcResult<u64> {
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let floor = self.mempool.relay_floor().await;
        Ok(
            jetsam_chain::consensus::fee_breakdown(1, n_outputs as u64, active_slot_count, log_slots)
                .required_total
                .max(floor.required(1, n_outputs as u64)),
        )
    }

    async fn estimate_fee_detailed(&self, n_inputs: u32, n_outputs: u32) -> RpcResult<FeeEstimate> {
        let n_inputs = n_inputs as usize;
        let n_outputs = n_outputs as usize;
        validate_tx_counts(n_inputs, n_outputs)?;
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let floor = self
            .mempool
            .relay_floor()
            .await
            .required(n_inputs as u64, n_outputs as u64);
        let breakdown = jetsam_chain::consensus::fee_breakdown(
            n_inputs as u64,
            n_outputs as u64,
            active_slot_count,
            log_slots,
        );
        let relay_total = breakdown.required_total.max(floor);
        let info = fee_breakdown_info(breakdown, floor, relay_total);
        Ok(FeeEstimate {
            n_inputs,
            n_outputs,
            net_new_slots: (n_outputs as u64).saturating_sub(n_inputs as u64),
            active_slot_count,
            log_slots,
            fee_micro_jtm: info.relay_total,
            breakdown: info,
        })
    }

    async fn validate_address(&self, address: String) -> RpcResult<AddressInfo> {
        use jetsam_poseidon2b::primitives::Address;
        match Address::parse(&address) {
            Ok(addr) => Ok(AddressInfo {
                valid: true,
                bech32: Some(addr.to_bech32()),
                hex: Some(hex::encode(addr.0)),
                error: None,
            }),
            Err(e) => Ok(AddressInfo {
                valid: false,
                bech32: None,
                hex: None,
                error: Some(e.to_string()),
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Wallet support
    // -----------------------------------------------------------------------

    async fn get_slot_hints(&self, count: u32) -> RpcResult<Vec<u32>> {
        self.collect_slot_hints(count, node_entropy_nonce()).await
    }

    async fn get_slot_hints_salted(&self, count: u32, salt_hex: String) -> RpcResult<Vec<u32>> {
        self.collect_slot_hints(count, seed_from_salt_hex(&salt_hex)?)
            .await
    }

    async fn get_epoch_anchor(&self) -> RpcResult<String> {
        let chain = self.chain.read().await;
        Ok(hex::encode(
            next_user_epoch_anchor(&chain).map_err(rpc_err)?,
        ))
    }

    async fn submit_tx_intent(&self, hex_str: String) -> RpcResult<String> {
        let bytes = decode_bounded_hex("tx intent", &hex_str, MAX_TX_INTENT_BYTES_GLOBAL)?;
        let intent = jetsam_tx::PagedSpendIntent::from_bytes(&bytes)
            .map_err(|e| rpc_err(format!("decode: {e:?}")))?;
        let hash = self
            .mempool
            .submit(intent, bytes)
            .await
            .map_err(|e| rpc_err(e.to_string()))?;
        Ok(hex::encode(hash.0))
    }

    async fn get_mempool_size(&self) -> RpcResult<usize> {
        Ok(self.mempool.len().await)
    }

    async fn submit_client_proof(
        &self,
        bundle_hex: String,
    ) -> RpcResult<crate::client_objects::SubmitClientProofResponse> {
        use jetsam_chain::consensus::client_objects::ClientObjectRules;
        let objects = self
            .client_objects
            .clone()
            .ok_or_else(|| rpc_err("this node holds no v1.5 client objects (no v1.5 pack)"))?;
        let bytes = decode_bounded_hex(
            "client proof bundle",
            &bundle_hex,
            jetsam_p2p::client_object_protocol::MAX_CLIENT_PROOF_BUNDLE_BYTES,
        )?;
        let bundle = jetsam_p2p::client_object_protocol::ClientProofBundle::decode(&bytes)
            .map_err(|error| rpc_err(format!("client proof bundle: {error}")))?;
        let rules = ClientObjectRules::current();
        let (registry, tip_height) = {
            let chain = self.chain.read().await;
            (chain.client_registry().clone(), chain.tip_height())
        };
        if !rules.active_at(tip_height.saturating_add(1)) {
            return Err(rpc_err("client objects are carried from the v1.5 height only"));
        }
        if jetsam_chain::consensus::client_objects::ClientBatchRules::current()
            .active_at(tip_height.saturating_add(1))
        {
            return Err(rpc_err(
                "a v1.5 client proof is not carried from the v1.6 height on (submit a batch)",
            ));
        }
        if let Err(error) = self.mempool.check_client_payment(&bundle.payment).await {
            tracing::info!(
                matrix_digest = %hex::encode(bundle.submission.matrix_digest),
                %error,
                "client proof refused: its payment"
            );
            return Err(rpc_err(format!("submission payment: {error}")));
        }
        // Admitted or refused from here on, it is logged by the node's
        // client objects (INFO, `D`).
        let next_height = tip_height.saturating_add(1);
        let announcement = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_inbound_verifier_cpu(|| {
                objects.receive_client_proof(&bytes, &registry, &rules, next_height)
            })
            .map_err(|error| error.to_string())?
        })
        .await
        .map_err(|error| rpc_err(format!("client proof reception: {error}")))?
        .map_err(rpc_err)?;
        let _ = self
            .p2p_cmd
            .send(jetsam_p2p::NetworkCommand::AnnounceClientProof { announcement })
            .await;
        Ok(crate::client_objects::SubmitClientProofResponse {
            matrix_digest: hex::encode(announcement.id.submission.matrix_digest),
            io_commitment: hex::encode(announcement.id.submission.io_commitment),
            bundle_digest: hex::encode(announcement.id.bundle_digest),
            bundle_len: announcement.id.encoded_len,
            fee_micro_jtm: announcement.fee,
        })
    }

    async fn submit_client_batch(
        &self,
        bundle_hex: String,
    ) -> RpcResult<crate::client_objects::SubmitClientBatchResponse> {
        use jetsam_chain::consensus::client_objects::ClientBatchRules;
        let objects = self
            .client_objects
            .clone()
            .ok_or_else(|| rpc_err("this node holds no client objects"))?;
        let bytes = decode_bounded_hex(
            "client batch bundle",
            &bundle_hex,
            jetsam_p2p::client_object_protocol::MAX_CLIENT_BATCH_BUNDLE_BYTES,
        )?;
        let bundle = jetsam_p2p::client_object_protocol::ClientBatchBundle::decode(&bytes)
            .map_err(|error| rpc_err(format!("client batch bundle: {error}")))?;
        let (registry, tip_height, terminal) = {
            let chain = self.chain.read().await;
            let tip = *chain.tip_header();
            let terminal = if tip.height == 0 {
                None
            } else {
                chain
                    .store
                    .get_history_step_terminal_at(tip.height, jetsam_chain::block_header::block_id(&tip))
                    .map_err(|error| rpc_err(format!("tip terminal: {error}")))?
            };
            (chain.client_registry().clone(), tip.height, terminal)
        };
        if !ClientBatchRules::current().active_at(tip_height.saturating_add(1)) {
            return Err(rpc_err("client batches are carried from the v1.6 height only"));
        }
        if let Err(error) = self.mempool.check_client_payment(&bundle.payment).await {
            tracing::info!(
                statements_root = %hex::encode(bundle.submission.statements_root),
                %error,
                "client batch refused: its payment"
            );
            return Err(rpc_err(format!("batch payment: {error}")));
        }
        let announcement = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_inbound_verifier_cpu(|| {
                objects.receive_client_batch(&bytes, tip_height, terminal.as_deref(), &registry, None)
            })
            .map_err(|error| error.to_string())?
        })
        .await
        .map_err(|error| rpc_err(format!("client batch reception: {error}")))?
        .map_err(rpc_err)?;
        let _ = self
            .p2p_cmd
            .send(jetsam_p2p::NetworkCommand::AnnounceClientBatch { announcement })
            .await;
        Ok(crate::client_objects::SubmitClientBatchResponse {
            batch_class: hex::encode(announcement.id.submission.batch_class),
            statements_root: hex::encode(announcement.id.submission.statements_root),
            count: announcement.id.submission.count,
            bundle_digest: hex::encode(announcement.id.bundle_digest),
            bundle_len: announcement.id.encoded_len,
            fee_micro_jtm: announcement.fee,
        })
    }

    async fn get_client_batch_parent(
        &self,
    ) -> RpcResult<crate::client_objects::ClientBatchParentResponse> {
        use jetsam_chain::consensus::client_objects::{CLIENT_BATCH_CLASS, CLIENT_REGISTRY_CAPACITY};
        let objects = self
            .client_objects
            .clone()
            .ok_or_else(|| rpc_err("this node holds no client objects"))?;
        let (registry, tip, terminal) = {
            let chain = self.chain.read().await;
            let tip = *chain.tip_header();
            let terminal = if tip.height == 0 {
                None
            } else {
                chain
                    .store
                    .get_history_step_terminal_at(tip.height, jetsam_chain::block_header::block_id(&tip))
                    .map_err(|error| rpc_err(format!("tip terminal: {error}")))?
            };
            (chain.client_registry().clone(), tip, terminal)
        };
        let lanes = tokio::task::spawn_blocking(move || {
            objects.client_batch_parent_lanes(tip.height, terminal.as_deref())
        })
        .await
        .map_err(|error| rpc_err(format!("batch parent lanes: {error}")))?
        .map_err(rpc_err)?;
        let mut leaves = registry.digests();
        leaves.resize(CLIENT_REGISTRY_CAPACITY.max(leaves.len()), [0u8; 32]);
        Ok(crate::client_objects::ClientBatchParentResponse {
            tip_height: tip.height,
            tip_hash: hex::encode(jetsam_chain::block_header::block_id(&tip)),
            batch_class: CLIENT_BATCH_CLASS.map(hex::encode).unwrap_or_default(),
            leaves: leaves.iter().map(hex::encode).collect(),
            lanes_hex: hex::encode(lanes.encode()),
        })
    }

    async fn build_client_batch_bundle(
        &self,
        batch_class: String,
        statements_root: String,
        count: u32,
        payment_hex: String,
        proof_hex: String,
    ) -> RpcResult<String> {
        let submission = jetsam_chain::consensus::client_objects::ClientBatchSubmission {
            batch_class: decode_32_byte_hex("batch_class", &batch_class)?,
            statements_root: decode_32_byte_hex("statements_root", &statements_root)?,
            count,
        };
        let payment_bytes =
            decode_bounded_hex("batch payment", &payment_hex, MAX_TX_INTENT_BYTES_GLOBAL)?;
        let payment = jetsam_tx::PagedSpendIntent::from_bytes(&payment_bytes)
            .map_err(|error| rpc_err(format!("batch payment: {error:?}")))?;
        let proof = decode_bounded_hex(
            "batch proof",
            &proof_hex,
            jetsam_chain::consensus::client_objects::CLIENT_BATCH_PROOF_MAX_WIRE_BYTES,
        )?;
        let bundle =
            jetsam_p2p::client_object_protocol::ClientBatchBundle::new(submission, payment, proof)
                .map_err(|error| rpc_err(format!("client batch bundle: {error}")))?;
        Ok(hex::encode(bundle.encode()))
    }

    async fn register_client(
        &self,
        payment_hex: String,
        matrix_path: String,
    ) -> RpcResult<crate::client_objects::RegisterClientResponse> {
        use jetsam_chain::consensus::client_objects::{ClientObjectRules, CLIENT_REGISTRY_CAPACITY};
        let objects = self
            .client_objects
            .clone()
            .ok_or_else(|| rpc_err("this node holds no v1.5 client objects (no v1.5 pack)"))?;
        let payment_bytes =
            decode_bounded_hex("license payment", &payment_hex, MAX_TX_INTENT_BYTES_GLOBAL)?;
        let payment = jetsam_tx::PagedSpendIntent::from_bytes(&payment_bytes)
            .map_err(|error| rpc_err(format!("license payment: {error:?}")))?;
        let rules = ClientObjectRules::current();
        let matrix_file = {
            let path = std::path::PathBuf::from(&matrix_path);
            let max = u64::from(rules.max_matrix_file_bytes);
            tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
                use std::io::Read as _;
                let file = std::fs::File::open(&path).map_err(|error| error.to_string())?;
                let mut bytes = Vec::new();
                file.take(max + 1)
                    .read_to_end(&mut bytes)
                    .map_err(|error| error.to_string())?;
                if bytes.len() as u64 > max {
                    return Err(format!("matrix file exceeds {max} bytes"));
                }
                Ok(bytes)
            })
            .await
            .map_err(|error| rpc_err(error.to_string()))?
            .map_err(|error| rpc_err(format!("matrix file {matrix_path}: {error}")))?
        };
        let (registry, tip_height) = {
            let chain = self.chain.read().await;
            (chain.client_registry().clone(), chain.tip_height())
        };
        if !rules.active_at(tip_height.saturating_add(1)) {
            return Err(rpc_err("client objects are carried from the v1.5 height only"));
        }
        let registration = {
            let objects = std::sync::Arc::clone(&objects);
            let matrix_file = matrix_file.clone();
            tokio::task::spawn_blocking(move || objects.registration_of_matrix_file(&matrix_file))
                .await
                .map_err(|error| rpc_err(error.to_string()))?
                .map_err(|error| {
                    tracing::info!(
                        file = %matrix_path,
                        %error,
                        "client registration refused: the file is not a client matrix"
                    );
                    rpc_err(error)
                })?
        };
        let digest = hex::encode(registration.matrix_digest);
        tracing::info!(
            matrix_digest = %digest,
            bytes = registration.matrix_file_len,
            "client registration submitted"
        );
        let refused = |reason: String| {
            tracing::info!(matrix_digest = %digest, %reason, "client registration refused");
            rpc_err(reason)
        };
        if registry.entry(&registration.matrix_digest).is_some() {
            return Err(refused("this client is already registered".into()));
        }
        if registry.len() >= rules.registry_capacity.min(CLIENT_REGISTRY_CAPACITY) {
            return Err(refused("the client registry is full".into()));
        }
        self.mempool
            .check_client_payment(&payment)
            .await
            .map_err(|error| refused(format!("license payment: {error}")))?;
        // Held or refused from here on, it is logged by the node's client
        // objects (INFO, `D`).
        let relayed_payment = payment.clone();
        let registration = tokio::task::spawn_blocking(move || {
            objects.hold_client_registration(payment, &matrix_file, &rules)
        })
        .await
        .map_err(|error| rpc_err(error.to_string()))?
        .map_err(rpc_err)?;
        // Relayed whole to the peers, for any miner to include it (M3.10,
        // §8 gap b); held here whatever the relay does.
        let relayed = match jetsam_p2p::client_object_protocol::ClientRegistrationNotice::new(
            registration,
            relayed_payment,
            &rules,
        ) {
            Ok(notice) => self
                .p2p_cmd
                .send(jetsam_p2p::NetworkCommand::AnnounceClientRegistration {
                    notice: std::sync::Arc::new(notice),
                })
                .await
                .is_ok(),
            Err(error) => {
                tracing::warn!(%error, "client registration held but not relayed");
                false
            }
        };
        Ok(crate::client_objects::RegisterClientResponse {
            matrix_digest: hex::encode(registration.matrix_digest),
            matrix_file_root: hex::encode(registration.matrix_file_root),
            matrix_file_len: registration.matrix_file_len,
            next_index: registry.len(),
            relayed,
        })
    }

    async fn build_client_proof_bundle(
        &self,
        matrix_digest: String,
        io_commitment: String,
        payment_hex: String,
        proof_hex: String,
    ) -> RpcResult<String> {
        let submission = jetsam_chain::consensus::client_objects::ClientSubmission {
            matrix_digest: decode_32_byte_hex("matrix_digest", &matrix_digest)?,
            io_commitment: decode_32_byte_hex("io_commitment", &io_commitment)?,
        };
        let payment_bytes =
            decode_bounded_hex("submission payment", &payment_hex, MAX_TX_INTENT_BYTES_GLOBAL)?;
        let payment = jetsam_tx::PagedSpendIntent::from_bytes(&payment_bytes)
            .map_err(|error| rpc_err(format!("submission payment: {error:?}")))?;
        let proof = decode_bounded_hex(
            "client proof",
            &proof_hex,
            jetsam_chain::consensus::client_objects::CLIENT_PROOF_MAX_WIRE_BYTES,
        )?;
        let bundle =
            jetsam_p2p::client_object_protocol::ClientProofBundle::new(submission, payment, proof)
                .map_err(|error| rpc_err(format!("client proof bundle: {error}")))?;
        Ok(hex::encode(bundle.encode()))
    }

    async fn wallet_build_client_payment(
        &self,
        object: crate::client_objects::ClientPaymentObject,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::client_objects::ClientPaymentResponse> {
        use crate::client_objects::ClientPaymentObject;
        use jetsam_chain::consensus::client_objects::{
            ClientObject, ClientObjectRules, ClientSubmission,
        };
        let rules = ClientObjectRules::current();
        let (client_object, payments) = match &object {
            ClientPaymentObject::Registration { matrix_path } => {
                // The registry at the tip: a D already registered, or a full
                // registry, is refused before anything is built.
                let (registry, next_height) = {
                    let chain = self.chain.read().await;
                    (chain.client_registry().clone(), chain.tip_height().saturating_add(1))
                };
                let (registration, payments) = crate::client_objects::plan_registration_payment_at(
                    self.client_objects.clone(),
                    matrix_path,
                    &registry,
                    &rules,
                    next_height,
                )
                .await
                .map_err(rpc_err)?;
                (ClientObject::Registration(registration), payments)
            }
            ClientPaymentObject::Submission {
                matrix_digest,
                io_commitment,
            } => (
                ClientObject::Submission(ClientSubmission {
                    matrix_digest: decode_32_byte_hex("matrix_digest", matrix_digest)?,
                    io_commitment: decode_32_byte_hex("io_commitment", io_commitment)?,
                }),
                Vec::new(),
            ),
            ClientPaymentObject::Batch {
                batch_class,
                statements_root,
                count,
            } => {
                // As a registration or a submission: refused before anything
                // is built or reserved when no block could carry it.
                let batch_rules = jetsam_chain::consensus::client_objects::ClientBatchRules::current();
                let next_height = self.chain.read().await.tip_height().saturating_add(1);
                let batch_class = decode_32_byte_hex("batch_class", batch_class)?;
                if !batch_rules.active_at(next_height) {
                    return Err(rpc_err("client batches are carried from the v1.6 height only"));
                }
                if batch_rules.batch_class != Some(batch_class) {
                    return Err(rpc_err("the batch class is not the chain's (CLIENT_BATCH_CLASS)"));
                }
                if *count == 0 || *count > batch_rules.max_clients {
                    return Err(rpc_err(format!(
                        "a batch covers 1 to {} clients",
                        batch_rules.max_clients
                    )));
                }
                (
                    ClientObject::BatchSubmission(
                        jetsam_chain::consensus::client_objects::ClientBatchSubmission {
                            batch_class,
                            statements_root: decode_32_byte_hex("statements_root", statements_root)?,
                            count: *count,
                        },
                    ),
                    Vec::new(),
                )
            }
        };
        let marker = client_object.marker();
        let output_count = payments.len() + 2; // the marker and, at most, change
        let reserved_outputs = self.mempool.reserved_output_slots().await;
        let (epoch_anchor, log_slots, slot_hints, required) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            let seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap())
                ^ u64::from_le_bytes(marker.0[8..16].try_into().unwrap());
            let epoch_anchor = next_user_epoch_anchor(&chain).map_err(rpc_err)?;
            let slot_hints =
                collect_empty_slot_hints(&chain, &reserved_outputs, seed, output_count)
                    .map_err(rpc_err)?;
            // Enough for any input count of one page (state growth included).
            let required = crate::client_objects::client_payment_required_fee(
                output_count as u64,
                tip.active_slot_count,
                tip.log_slots,
            );
            (epoch_anchor, tip.log_slots, slot_hints, required)
        };
        let submission_fee = match client_object {
            ClientObject::Submission(_) | ClientObject::BatchSubmission(_) => {
                rules.submission_fee_micro
            }
            ClientObject::Registration(_) => 0,
        };
        let fee = fee_micro_jtm.unwrap_or(required.saturating_add(submission_fee));
        let wallet = Arc::clone(&self.wallet);
        let build_payments = payments.clone();
        let (intent_bytes, input_slots) = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_wallet_proof_cpu(|| {
                wallet.build_client_payment(
                    build_payments,
                    marker.0,
                    fee,
                    epoch_anchor,
                    slot_hints,
                    log_slots,
                )
            })
            .map_err(|error| format!("wallet proof CPU admission failed: {error}"))
            .and_then(|result| result)
        })
        .await
        .map_err(|error| rpc_err(format!("wallet proof task: {error}")))?
        .map_err(rpc_err)?;
        let intent = jetsam_tx::PagedSpendIntent::from_bytes(&intent_bytes)
            .map_err(|error| rpc_err(format!("intent decode: {error:?}")))?;
        let txid = intent.logical_txid().0;
        let output_slots: Vec<u32> = intent
            .pages
            .iter()
            .flat_map(|page| page.body.live_outputs())
            .map(|(_, output)| output.slot_index)
            .collect();
        // Held until mined, or until no block can include it any more: the
        // wallet must not spend these inputs again meanwhile.
        self.wallet
            .reserve_pending_submission(
                txid,
                &input_slots,
                &output_slots,
                payments.iter().map(|(_, amount)| amount).sum(),
                marker.0,
            )
            .map_err(rpc_err)?;
        let built_at = self.chain.read().await.tip_height();
        self.wallet.track_client_payment(txid, built_at);
        let (matrix_file_root, matrix_file_len, io_commitment) = match client_object {
            ClientObject::Registration(registration) => (
                Some(hex::encode(registration.matrix_file_root)),
                Some(registration.matrix_file_len),
                None,
            ),
            ClientObject::Submission(submission) => {
                (None, None, Some(hex::encode(submission.io_commitment)))
            }
            // A batch payment names its class, root and count.
            ClientObject::BatchSubmission(_) => (None, None, None),
        };
        Ok(crate::client_objects::ClientPaymentResponse {
            payment_hex: hex::encode(&intent_bytes),
            txid: hex::encode(txid),
            fee_micro_jtm: fee,
            marker: hex::encode(marker.0),
            matrix_digest: hex::encode(match client_object {
                ClientObject::Registration(registration) => registration.matrix_digest,
                ClientObject::Submission(submission) => submission.matrix_digest,
                ClientObject::BatchSubmission(batch) => batch.batch_class,
            }),
            matrix_file_root,
            matrix_file_len,
            io_commitment,
        })
    }

    async fn list_clients(&self) -> RpcResult<crate::client_objects::ClientListResponse> {
        let (registry, tip_height) = {
            let chain = self.chain.read().await;
            (chain.client_registry().clone(), chain.tip_height())
        };
        let objects = self.client_objects.clone();
        Ok(crate::client_objects::client_list(
            &registry,
            tip_height,
            &jetsam_chain::consensus::client_objects::ClientObjectRules::current(),
            |digest| {
                objects
                    .as_ref()
                    .is_some_and(|objects| objects.holds_client_matrix(digest))
            },
            objects.as_ref().map(|objects| objects.queued_client_proofs()),
        ))
    }

    async fn submit_destination_object(
        &self,
        intent_hex: String,
    ) -> RpcResult<crate::destination::SubmitDestinationObjectResponse> {
        let bytes = hex::decode(intent_hex.trim())
            .map_err(|error| rpc_err(format!("intent_hex: {error}")))?;
        if bytes.len() > jetsam_mempool::destination::MAX_DESTINATION_INTENT_BYTES {
            return Err(rpc_err("destination intent too large"));
        }
        self.mempool
            .submit_destination(&bytes)
            .await
            .map(Into::into)
            .map_err(|error| rpc_err(format!("destination intent refused: {error}")))
    }

    async fn get_vault_state(&self) -> RpcResult<crate::destination::VaultStateResponse> {
        use crate::destination::{deposit_count_of_outputs, vault_state, DEPOSIT_COUNT_HEIGHTS};
        let rules = jetsam_chain::consensus::destination::state::DestinationRules::current();
        let held_releases = self.mempool.destination_candidates().await.1.len();
        let chain = self.chain.read().await;
        let tip = chain.tip_height();
        let state = chain.destination_state();
        let mut deposits = Vec::new();
        let mut unread = 0u64;
        if let Some(state) = state {
            let from = state
                .start
                .max(tip.saturating_sub(DEPOSIT_COUNT_HEIGHTS - 1));
            for height in from..=tip {
                let block = chain
                    .store
                    .get_recent_block(height)
                    .ok()
                    .flatten()
                    .and_then(|bytes| jetsam_chain::block::Block::from_bytes(&bytes).ok());
                let Some(block) = block else {
                    unread += 1;
                    continue;
                };
                let count = deposit_count_of_outputs(block.transactions.iter().flat_map(|tx| {
                    tx.body
                        .live_outputs()
                        .map(|(_, output)| (output.owner, output.amount))
                        .collect::<Vec<_>>()
                }));
                deposits.push((height, count));
            }
        }
        let mut reply = vault_state(state, tip, &rules, &deposits, held_releases);
        reply.deposit_heights_unread = unread;
        // RC-5: what one release can pay today from the vault's slots.
        if let Some(state) = state {
            let vault = chain
                .store
                .get_verified_utxos_by_owner(&rules.vault.vault.0)
                .map_err(|e| rpc_err(e.to_string()))?;
            let slots: Vec<jetsam_chain::consensus::vault::VaultSlotRef> = vault
                .utxos
                .into_iter()
                .map(|utxo| jetsam_chain::consensus::vault::VaultSlotRef {
                    slot_index: utxo.slot_index,
                    amount: utxo.amount,
                    creation_id: utxo.creation_id,
                })
                .collect();
            reply.largest_release =
                jetsam_chain::consensus::vault::largest_payable_release(&slots, state.floor);
        }
        Ok(reply)
    }

    async fn get_destination_committee(
        &self,
    ) -> RpcResult<crate::destination::DestinationCommitteeResponse> {
        let chain = self.chain.read().await;
        // The next block's rules: from the return-over-Base height on, its
        // anchor and bridge.
        let rules = jetsam_chain::consensus::destination::state::DestinationRules::current()
            .effective_at(chain.tip_height().saturating_add(1));
        let keys = chain.committee_keys();
        Ok(crate::destination::destination_committee(
            chain.destination_state(),
            &rules,
            |root| keys.get(root).is_some(),
        ))
    }

    async fn get_fast_lane(&self) -> RpcResult<crate::destination::FastLaneResponse> {
        let rules = jetsam_chain::consensus::destination::state::DestinationRules::current();
        let chain = self.chain.read().await;
        Ok(crate::destination::fast_lane_of(
            chain.destination_state(),
            chain.tip_height(),
            &rules,
        ))
    }

    async fn get_activations(
        &self,
    ) -> RpcResult<jetsam_chain::consensus::activations::Activations> {
        Ok(jetsam_chain::consensus::activations::Activations::current())
    }

    async fn get_advances(
        &self,
        n: u64,
        owner: Option<String>,
        amount: Option<u64>,
    ) -> RpcResult<crate::destination::AdvancesResponse> {
        let burn = match (owner, amount) {
            (Some(owner), Some(amount)) => Some((parse_address_param(&owner)?, amount)),
            (None, None) => None,
            _ => return Err(rpc_err("owner and amount go together")),
        };
        let rules = jetsam_chain::consensus::destination::state::DestinationRules::current();
        let chain = self.chain.read().await;
        Ok(crate::destination::advances_of(
            chain.destination_state(),
            chain.tip_height(),
            &rules,
            n,
            burn,
        ))
    }

    async fn submit_guardian_object(
        &self,
        ext: &jsonrpsee::Extensions,
        intent_hex: String,
    ) -> RpcResult<crate::guardian::SubmitGuardianObjectResponse> {
        crate::guardian::submit_guardian_object(&self.mempool, ext, &intent_hex)
            .await
            .map_err(rpc_err)
    }

    async fn get_guardian_state(&self) -> RpcResult<crate::guardian::GuardianStateResponse> {
        let rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let held = self.mempool.guardian_candidates().await.len();
        let chain = self.chain.read().await;
        let tip = chain.tip_height();
        let state = guardian_state_for_child(&chain, &rules);
        let stake_vault = guardian_pool_slots(&chain, &rules.stake_vault)?;
        let reward_pool = guardian_pool_slots(&chain, &rules.reward_pool)?;
        Ok(crate::guardian::guardian_state(
            state.as_ref(),
            tip,
            &rules,
            &stake_vault,
            &reward_pool,
            held,
        ))
    }

    async fn get_stake_info(&self, owner: String) -> RpcResult<crate::guardian::StakeInfoResponse> {
        let owner = parse_address_param(&owner)?;
        let rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let chain = self.chain.read().await;
        let state = guardian_state_for_child(&chain, &rules);
        let stake_vault = guardian_pool_slots(&chain, &rules.stake_vault)?;
        Ok(crate::guardian::stake_info(
            state.as_ref(),
            &owner,
            chain.tip_height(),
            &rules,
            &stake_vault,
        ))
    }

    async fn get_reward_info(
        &self,
        owner: String,
    ) -> RpcResult<crate::guardian::RewardInfoResponse> {
        let owner = parse_address_param(&owner)?;
        let rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let chain = self.chain.read().await;
        let state = guardian_state_for_child(&chain, &rules);
        Ok(crate::guardian::reward_info(
            state.as_ref(),
            &owner,
            chain.tip_height(),
            &rules,
        ))
    }

    async fn wallet_build_guardian_payment(
        &self,
        object: crate::guardian::GuardianPaymentObject,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::guardian::GuardianPaymentResponse> {
        let rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let (_, active) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("no active wallet address"))?;
        let owner = parse_address_param(&active)?;
        let (guardian_object, payments) =
            crate::guardian::plan_guardian_payment(&object, owner, &rules).map_err(rpc_err)?;
        let marker = guardian_object.marker();
        let output_count = payments.len() + 2; // the marker and, at most, change
        let reserved_outputs = self.mempool.reserved_output_slots().await;
        let (epoch_anchor, log_slots, slot_hints, required, next_height) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            let seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap())
                ^ u64::from_le_bytes(marker.0[8..16].try_into().unwrap());
            let epoch_anchor = next_user_epoch_anchor(&chain).map_err(rpc_err)?;
            let slot_hints =
                collect_empty_slot_hints(&chain, &reserved_outputs, seed, output_count)
                    .map_err(rpc_err)?;
            let required = crate::client_objects::client_payment_required_fee(
                output_count as u64,
                tip.active_slot_count,
                tip.log_slots,
            );
            (
                epoch_anchor,
                tip.log_slots,
                slot_hints,
                required,
                chain.tip_height().saturating_add(1),
            )
        };
        if !jetsam_chain::consensus::params::v1_7_active_with(
            next_height,
            rules.activation_height,
        ) {
            return Err(rpc_err("guardian objects are carried from the v1.7 height only"));
        }
        let fee = fee_micro_jtm.unwrap_or(required);
        let wallet = Arc::clone(&self.wallet);
        let build_payments = payments.clone();
        let (intent_bytes, input_slots) = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_wallet_proof_cpu(|| {
                wallet.build_client_payment(
                    build_payments,
                    marker.0,
                    fee,
                    epoch_anchor,
                    slot_hints,
                    log_slots,
                )
            })
            .map_err(|error| format!("wallet proof CPU admission failed: {error}"))
            .and_then(|result| result)
        })
        .await
        .map_err(|error| rpc_err(format!("wallet proof task: {error}")))?
        .map_err(rpc_err)?;
        let payment = jetsam_tx::PagedSpendIntent::from_bytes(&intent_bytes)
            .map_err(|error| rpc_err(format!("intent decode: {error:?}")))?;
        let guardian_intent = crate::guardian::guardian_intent_bytes(&guardian_object, &payment)
            .map_err(rpc_err)?;
        let txid = payment.logical_txid().0;
        let output_slots: Vec<u32> = payment
            .pages
            .iter()
            .flat_map(|page| page.body.live_outputs())
            .map(|(_, output)| output.slot_index)
            .collect();
        // Held until mined, or until no block can include it any more, as a
        // client-object payment: it never enters the fee pool either.
        self.wallet
            .reserve_pending_submission(
                txid,
                &input_slots,
                &output_slots,
                payments.iter().map(|(_, amount)| amount).sum(),
                marker.0,
            )
            .map_err(rpc_err)?;
        let built_at = self.chain.read().await.tip_height();
        self.wallet.track_client_payment(txid, built_at);
        Ok(crate::guardian::GuardianPaymentResponse {
            kind: crate::guardian::kind_name(guardian_object.kind).into(),
            payment_hex: hex::encode(&intent_bytes),
            intent_hex: hex::encode(guardian_intent),
            txid: hex::encode(txid),
            fee_micro_jtm: fee,
            marker: hex::encode(marker.0),
        })
    }

    async fn wallet_build_destination_payment(
        &self,
        marker: String,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::destination::DestinationPaymentResponse> {
        let marker = crate::destination::destination_payment_marker(&marker).map_err(rpc_err)?;
        if self.wallet.active_address().is_none() {
            return Err(rpc_err("no active wallet address"));
        }
        self.build_marker_payment(Vec::new(), marker, fee_micro_jtm).await
    }

    async fn wallet_build_advance(
        &self,
        n: u64,
        owner: String,
        amount_micro_jtm: u64,
        paid_micro_jtm: Option<u64>,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::destination::DestinationPaymentResponse> {
        let (_, active) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("no active wallet address"))?;
        let advancer = parse_address_param(&active)?;
        let owner = parse_address_param(&owner)?;
        let rules = jetsam_chain::consensus::destination::state::DestinationRules::current();
        // FIXRC ET-1: the marker of the block the advance is built for.
        let next_height = self.chain.read().await.tip_height().saturating_add(1);
        let (payments, marker) = crate::destination::advance_plan(
            n,
            owner,
            amount_micro_jtm,
            paid_micro_jtm,
            advancer,
            &rules,
            next_height,
        )
        .map_err(rpc_err)?;
        self.build_marker_payment(payments, marker, fee_micro_jtm).await
    }

    async fn wallet_plan_bridge_deposit(
        &self,
        recipient: String,
        amount_micro_jtm: u64,
        fee_micro_jtm: Option<u64>,
    ) -> RpcResult<crate::bridge::BridgeDepositPlan> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        Ok(self
            .bridge_deposit_plan(&recipient, amount_micro_jtm, fee_micro_jtm)
            .await?
            .0)
    }

    async fn wallet_bridge_deposit(
        &self,
        recipient: String,
        amount_micro_jtm: u64,
        fee_micro_jtm: u64,
    ) -> RpcResult<crate::bridge::BridgeDepositResult> {
        use jetsam_chain::consensus::vault::VAULT_ADDRESS;
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        if fee_micro_jtm == 0 {
            return Err(rpc_err(
                "walletBridgeDeposit pays the fee its plan gave (walletPlanBridgeDeposit)",
            ));
        }
        let (plan, recipient) = self
            .bridge_deposit_plan(&recipient, amount_micro_jtm, Some(fee_micro_jtm))
            .await?;
        if plan.total_micro_jtm > plan.spendable_micro_jtm {
            return Err(rpc_err(format!(
                "insufficient funds: the deposit and its fee take {} \u{03bc}{ticker}, the active address can spend {} \u{03bc}{ticker}",
                plan.total_micro_jtm,
                plan.spendable_micro_jtm,
                ticker = jetsam_chain::consensus::identity::TICKER
            )));
        }
        // The vault, then the marker (the one definition of a deposit's
        // outputs); the wallet adds the change after them.
        let outputs = crate::bridge::deposit_outputs(amount_micro_jtm, &recipient);
        let payments = vec![(outputs[0].0 .0, outputs[0].1)];
        let marker = outputs[1].0;
        let reserved_outputs = self.mempool.reserved_output_slots().await;
        let (epoch_anchor, log_slots, slot_hints) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            let seed = u64::from_le_bytes(tip.state_root[..8].try_into().unwrap())
                ^ u64::from_le_bytes(marker.0[8..16].try_into().unwrap());
            let epoch_anchor = next_user_epoch_anchor(&chain).map_err(rpc_err)?;
            let slot_hints = collect_empty_slot_hints(
                &chain,
                &reserved_outputs,
                seed,
                crate::bridge::DEPOSIT_OUTPUTS_WITH_CHANGE as usize,
            )
            .map_err(rpc_err)?;
            (epoch_anchor, tip.log_slots, slot_hints)
        };
        let wallet = Arc::clone(&self.wallet);
        let (intent_bytes, input_slots) = tokio::task::spawn_blocking(move || {
            jetsam_miner::install_wallet_proof_cpu(|| {
                wallet.build_client_payment(
                    payments,
                    marker.0,
                    fee_micro_jtm,
                    epoch_anchor,
                    slot_hints,
                    log_slots,
                )
            })
            .map_err(|error| format!("wallet proof CPU admission failed: {error}"))
            .and_then(|result| result)
        })
        .await
        .map_err(|error| rpc_err(format!("wallet proof task: {error}")))?
        .map_err(rpc_err)?;
        let intent = jetsam_tx::PagedSpendIntent::from_bytes(&intent_bytes)
            .map_err(|error| rpc_err(format!("intent decode: {error:?}")))?;
        let facts = jetsam_tx::validate_paged_spend(&intent.pages)
            .map_err(|error| rpc_err(format!("wallet PagedSpend: {error}")))?;
        let output_slots: Vec<u32> = intent
            .pages
            .iter()
            .flat_map(|page| page.body.live_outputs())
            .map(|(_, output)| output.slot_index)
            .collect();
        // Reserved before admission, rolled back if the mempool refuses it
        // (V4 and V8 are checked there, at the next block's height).
        let reservation = PendingAdmissionGuard::reserve(
            Arc::clone(&self.wallet),
            facts.logical_txid.0,
            input_slots,
            output_slots,
            amount_micro_jtm,
            VAULT_ADDRESS.0,
        )
        .map_err(rpc_err)?;
        match self
            .wallet_submission_mempool
            .submit(intent, intent_bytes)
            .await
        {
            Ok(txid) => {
                reservation.commit();
                tracing::info!(
                    amount_micro_jtm,
                    fee_micro_jtm,
                    next_height = plan.next_height,
                    recipient = %plan.recipient,
                    "bridge deposit admitted"
                );
                Ok(crate::bridge::BridgeDepositResult {
                    txid: hex::encode(txid.0),
                    recipient: plan.recipient,
                    amount_micro_jtm,
                    fee_micro_jtm: facts.fee,
                    input_count: usize::from(facts.live_inputs),
                    output_count: usize::from(facts.live_outputs),
                    next_height: plan.next_height,
                })
            }
            Err(error) => {
                drop(reservation);
                Err(rpc_err(format!("deposit refused by the mempool: {error}")))
            }
        }
    }

    async fn plan_guardian_payout(&self, entry_id: u64) -> RpcResult<crate::guardian::PayoutPlan> {
        use jetsam_chain::consensus::guardian::PayoutEntryKind;
        let rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let chain = self.chain.read().await;
        let state = guardian_state_for_child(&chain, &rules)
            .ok_or_else(|| rpc_err(crate::guardian::DELEGATION_INACTIVE_MESSAGE))?;
        let pool = match state.entries.get(&entry_id).map(|entry| entry.kind) {
            Some(PayoutEntryKind::Stake) => rules.stake_vault,
            Some(_) => rules.reward_pool,
            None => return Err(rpc_err(format!("no open entry {entry_id}"))),
        };
        let slots = guardian_pool_slots(&chain, &pool)?;
        let tip = chain.tip_header();
        crate::guardian::plan_guardian_payout(
            &state,
            entry_id,
            chain.tip_height().saturating_add(1),
            &rules,
            &slots,
            tip.active_slot_count,
            tip.log_slots,
        )
        .map_err(rpc_err)
    }

    async fn get_mempool_entry(&self, txhash: String) -> RpcResult<Option<MempoolTxInfo>> {
        let hash_bytes = decode_32_byte_hex("txhash", &txhash)?;
        let hash = jetsam_poseidon2b::primitives::TxBodyHash(hash_bytes);
        let next_block_height = self.chain.read().await.tip_height().saturating_add(1);
        let found = self.mempool.get_entry_metadata(&hash).await;
        Ok(found.map(|entry| mempool_tx_info(entry, next_block_height)))
    }

    // -----------------------------------------------------------------------
    // Receipt verification
    // -----------------------------------------------------------------------

    async fn verify_receipt(&self, receipt_hex: String) -> RpcResult<ReceiptVerifyResult> {
        use jetsam_chain::consensus::receipt::{verify_against_header, verify_merkle_inclusion};

        let bytes = decode_bounded_hex("receipt", &receipt_hex, MAX_RPC_RECEIPT_BYTES)?;

        let receipt = jetsam_chain::consensus::receipt::JetsamReceipt::from_bytes(&bytes)
            .map_err(|e| rpc_err(format!("decode receipt: {e:?}")))?;

        // Verify Merkle inclusion (offline, math only).
        let merkle_valid = verify_merkle_inclusion(&receipt);

        // Verify against canonical chain (look up header by height).
        let chain = self.chain.read().await;
        let canonical = match chain.get_header_from_store(receipt.claimed_height) {
            Ok(Some(hdr)) => Some(verify_against_header(&receipt, &hdr)),
            Ok(None) => None,
            Err(_) => None,
        };

        let confirmed = merkle_valid && canonical == Some(true);
        let authenticated_summary = merkle_valid.then(|| ReceiptSummaryInfo {
            txid: hex::encode(receipt.summary.logical_txid),
            claimed_height: receipt.claimed_height,
            confirmed_unix: receipt.summary.confirmed_unix,
            tx_index: receipt.tx_index,
            tx_count: receipt.tx_count,
            fee_micro_jtm: receipt.summary.fee_micro_jtm,
            inputs: receipt
                .summary
                .inputs
                .iter()
                .map(|(slot_index, owner)| ReceiptInputInfo {
                    slot_index: *slot_index,
                    owner: owner.to_bech32(),
                })
                .collect(),
            outputs: receipt
                .summary
                .outputs
                .iter()
                .map(|(slot_index, amount_micro_jtm, owner)| ReceiptOutputInfo {
                    slot_index: *slot_index,
                    amount_micro_jtm: *amount_micro_jtm,
                    owner: owner.to_bech32(),
                })
                .collect(),
        });

        Ok(ReceiptVerifyResult {
            merkle_valid,
            canonical: canonical.unwrap_or(false),
            confirmed,
            error: if !confirmed && canonical.is_none() {
                Some(format!(
                    "header at height {} not found",
                    receipt.claimed_height
                ))
            } else {
                None
            },
            authenticated_summary,
        })
    }

    // -----------------------------------------------------------------------
    // Mining — Block Template API
    // -----------------------------------------------------------------------

    /// Get a block template for external miners (or internal use).
    ///
    /// Returns the fixed Poseidon2b PoW field schedule as hex.
    /// The external miner brute-forces `nonce` such that:
    ///   `Poseidon2b(POWHDR__, patched_fields) < difficulty_target`
    ///
    /// Every semantic field, including the coinbase address, is fixed inside
    /// the node-owned prepared attempt. The worker can return only a nonce.
    async fn get_block_template(&self, miner_address: String) -> RpcResult<BlockTemplateResponse> {
        if !self.mining_api_enabled {
            return Err(rpc_err(
                "external mining API is disabled; start this node with --mode extminer",
            ));
        }
        // NOGATE-TEMPLATE (22/08) : voir require_template_gate().
        self.require_template_gate()?;

        let requested = if miner_address.is_empty() {
            None
        } else {
            Some(parse_address_param(&miner_address)?)
        };
        // OVERLAP: PoW work already published for THIS parent can be served as
        // is, even while the attempt slot is busy with the proof in flight.
        // That is what lifts the "external mining attempt is already active"
        // limit without ever serving work whose parent has moved.
        let (tip_height, tip_id) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            (tip.height, block_id(tip))
        };
        // COINBASE GUARD: the preview was built for the node's own payout
        // address. Serving it to a worker that REQUESTED a different address
        // would make it mine for someone else without knowing. An explicit
        // miner_address therefore goes through the normal path, which validates
        // the address (allow_custom_coinbase / equality with the payout).
        if requested.is_none() {
            if let Some(preview) = take_pow_preview(tip_height, tip_id) {
                return Ok(preview);
            }
        }
        let preparation = self
            .external_mining_attempts
            .reserve_preparation(Instant::now())
            .map_err(rpc_err)?;
        let handler = self.clone();
        let (early_tx, early_rx) = tokio::sync::oneshot::channel();
        let early = Arc::new(Mutex::new(Some(early_tx)));
        let early_task = Arc::clone(&early);
        // The task, not the request future, owns the lease. Dropping a client
        // connection detaches this coordinator but cannot admit a second
        // attempt while its blocking preparation is still running.
        tokio::spawn(async move {
            let result = handler
                .prepare_external_mining_attempt(requested, preparation, early_task)
                .await;
            // Error path BEFORE any PoW work exists: return the error to the
            // caller instead of leaving it waiting.
            if let Ok(mut slot) = early.lock() {
                if let Some(sender) = slot.take() {
                    let _ = sender.send(result);
                }
            }
        });
        early_rx.await.map_err(|_| {
            rpc_err("external mining coordinator failed before publishing PoW work")
        })?
    }

    async fn wait_block_template(
        &self,
        miner_address: String,
        known_seq: u64,
        timeout_s: u64,
    ) -> RpcResult<BlockTemplateResponse> {
        if !self.mining_api_enabled {
            return Err(rpc_err(
                "external mining API is disabled; start this node with --mode extminer",
            ));
        }
        // Bound the hold: an unbounded wait would pin a connection for as long
        // as the chain is quiet, and no HTTP client tolerates that.
        let deadline = Instant::now() + Duration::from_secs(timeout_s.clamp(1, 120));

        loop {
            // Ask the ordinary path. It serves a live preview when one exists
            // and prepares a template when none does, so a caller that arrives
            // on an idle node is not left waiting for work nobody asked for.
            let current = self.get_block_template(miner_address.clone()).await?;
            if current.template_seq != known_seq {
                return Ok(current);
            }
            if Instant::now() >= deadline {
                // Same work as the caller already has. Say so by returning it:
                // an error here would make a quiet chain look like a fault.
                return Ok(current);
            }
            // Poll rather than subscribe. A watch channel would have to be
            // threaded through preview publication, proof installation, tip
            // invalidation and expiry — four call sites, each a chance to miss
            // a wake-up and hang the caller for the whole timeout. Half a
            // second of latency on a 90-second block costs nothing, and the
            // check is a mutex and a clone, never a chain read.
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// Consume one node-owned template and submit its canonical LE nonce.
    async fn submit_block(&self, template_id: String, nonce_hex: String) -> RpcResult<String> {
        let nonce_submitted_at = Instant::now();
        if !self.mining_api_enabled {
            return Err(rpc_err(
                "external mining API is disabled; start this node with --mode extminer",
            ));
        }
        // A submitted nonce is FINISHED work. The readiness gate closes on a
        // transient state (a competing header in flight) and used to discard 20
        // of 30 measured submissions. The real staleness protection is
        // begin_proving() -> Stale/Unavailable just below.

        let template_id = decode_external_template_id(&template_id)?;
        let nonce = decode_external_nonce_hex(&nonce_hex)?;
        let (tip_height, tip_id) = {
            let chain = self.chain.read().await;
            let tip = chain.tip_header();
            (tip.height, block_id(tip))
        };
        // Check the proof of work BEFORE consuming the attempt. Consuming
        // first meant a nonce that is not a proof of work destroyed the sole
        // template every worker was still mining, and the next template_id is
        // guessable (a namespace plus a counter), so a caller sending junk
        // nonces could keep the pool permanently without work.
        if let Some(header) = self
            .external_mining_attempts
            .pow_header_for(template_id, nonce)
        {
            validate_pow(&header)
                .map_err(|error| mining_err(ERR_INVALID_POW, format!("proof of work: {error}")))?;
        } else if let Some((fields, target, preview_height)) =
            pow_preview_work_for(&hex::encode(template_id))
        {
            // The slot is still proving, so there is no prepared header to
            // check against — but the PoW input was published before the proof
            // started, which is the whole point of the overlap. A nonce found
            // against it is finished work; losing it because the node had not
            // caught up would throw away a block the miner genuinely won.
            let mut patched = fields;
            patched[POW_NONCE_FIELD_INDEX] = jetsam_core::Block128::from(nonce);
            let seed = poseidon_pow_digest_from_fields(&patched);
            // The preview check must be the SAME function the sealed header will
            // face. Below the v1.4 activation the walk is the identity and this is
            // byte for byte what it was; above it, checking the seed alone would
            // call a nonce genuine for work that costs 1/87th of a real attempt
            // [MEASURED 2026-09-23, one idle EPYC 7742 core; table in
            // `jetsam_chain::consensus::pow::pow_digest`], and the node would then
            // wait on a proof for a block it will reject.
            //
            // The height is the previewed template's own child height, not the
            // tip's. The tip can move between publishing the work and the nonce
            // coming back, and judging the nonce under `tip + 1` then applies the
            // rules of a height the miner was never working on: one block either
            // side of the activation that is the difference between the sponge
            // and the walk, and the miner is told its proof of work is invalid
            // when the truth is that its template is stale. This path never
            // decides consensus — the nonce still goes through
            // `validate_pow(&prepared.pow_header(nonce))` on the sealed header —
            // but it is the only answer the miner sees, so it has to be true.
            let digest = if jetsam_chain::consensus::params::v1_4_active(preview_height) {
                jetsam_chain::consensus::pow_walk::towerwalk_digest(&seed)
            } else {
                seed
            };
            if !jetsam_chain::consensus::difficulty::le256_lt(&digest, &target) {
                // Rejected in microseconds, and the slot is untouched: junk
                // nonces still cannot cost anyone their template.
                return Err(mining_err(
                    ERR_INVALID_POW,
                    "proof of work: digest is not below the target",
                ));
            }
            // Genuine. Wait for the proof to land, bounded — a client that
            // hangs forever is worse than one told to retry.
            let deadline = Instant::now() + EXTERNAL_MINING_PREVIEW_WAIT;
            while self
                .external_mining_attempts
                .pow_header_for(template_id, nonce)
                .is_none()
            {
                if Instant::now() >= deadline {
                    return Err(mining_err(
                        ERR_TEMPLATE_UNKNOWN,
                        "external mining template was still being prepared; retry",
                    ));
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        let proving = self
            .external_mining_attempts
            .begin_proving(template_id, Instant::now(), tip_height, tip_id)
            .map_err(|error| match error {
                ExternalMiningConsumeError::Unavailable => mining_err(
                    ERR_TEMPLATE_CONSUMED,
                    "external mining template is unknown, expired, consumed, or busy",
                ),
                ExternalMiningConsumeError::Stale => mining_err(
                    ERR_TEMPLATE_STALE,
                    "stale external mining template parent",
                ),
            })?;
        let handler = self.clone();
        // Keep the Proving marker in an owned task. If the RPC client
        // disconnects, proof/commit continues to own the sole slot and its
        // lease releases it on every return or panic path.
        tokio::spawn(async move {
            // OVERLAP: this template_id is going to proof; stop serving it.
            clear_pow_preview();
            let ExternalMiningProvingAttempt { prepared, lease } = proving;
            let _lease = lease;
            handler
                .finalize_node_owned_template_after_nonce(prepared, nonce, nonce_submitted_at)
                .await
        })
        .await
        .map_err(|error| rpc_err(format!("external proving coordinator failed: {error}")))?
    }

    // -----------------------------------------------------------------------
    // Wallet RPC methods
    // -----------------------------------------------------------------------

    async fn wallet_status(&self) -> RpcResult<WalletStatus> {
        Ok(self.wallet.status())
    }

    async fn wallet_get_address(&self, index: u32) -> RpcResult<String> {
        self.wallet
            .get_address(index)
            .ok_or_else(|| rpc_err("wallet not initialized"))
    }

    async fn wallet_get_balance(&self) -> RpcResult<WalletBalance> {
        let mut balance = self.wallet.get_balance();
        if let Some((_, address)) = self.wallet.active_address() {
            let owner = jetsam_poseidon2b::primitives::Address::parse(&address)
                .map_err(|error| rpc_err(format!("active wallet address: {error}")))?;
            balance.pending_incoming_micro_jtm =
                self.mempool.pending_incoming_for_owner(&owner).await;
        }
        Ok(balance)
    }

    async fn wallet_list_utxos(&self) -> RpcResult<Vec<WalletUtxoInfo>> {
        Ok(self.wallet.list_utxos())
    }

    async fn wallet_history(&self) -> RpcResult<Vec<WalletHistoryEntry>> {
        let mut history = self.wallet.history();
        let chain = self.chain.read().await;
        annotate_coinbase_status(&mut history, chain.tip_height(), |height| {
            chain.get_header_from_store(height)
        })
        .map_err(|error| rpc_err(error.to_string()))?;
        Ok(history)
    }

    async fn wallet_receipts(&self, page: u32, page_size: u32) -> RpcResult<WalletReceiptsPage> {
        const MAX_PAGE_SIZE: u32 = 50;
        if page == 0 {
            return Err(rpc_err("page must be at least 1"));
        }
        if page_size == 0 || page_size > MAX_PAGE_SIZE {
            return Err(rpc_err(format!("page_size must be in 1..={MAX_PAGE_SIZE}")));
        }
        let offset = usize::try_from(page.saturating_sub(1))
            .ok()
            .and_then(|page| page.checked_mul(page_size as usize))
            .ok_or_else(|| rpc_err("receipt page offset overflow"))?;
        let slice = self
            .wallet
            .receipts(offset, page_size as usize)
            .map_err(rpc_err)?;
        let total_pages = if slice.total == 0 {
            0
        } else {
            u32::try_from(slice.total.div_ceil(page_size as usize))
                .map_err(|_| rpc_err("receipt page count overflow"))?
        };
        let receipts = slice
            .receipts
            .into_iter()
            .map(|receipt| WalletReceiptInfo {
                txid: hex::encode(receipt.txid),
                height: receipt.height,
                timestamp: receipt.timestamp,
                amount_micro_jtm: receipt.amount_micro_jtm,
                fee_micro_jtm: receipt.fee_micro_jtm,
                peer_address: receipt.peer_address,
                own_address: receipt.own_address,
                own_key_index: receipt.own_key_index,
                input_count: receipt.input_count,
                output_count: receipt.output_count,
                receipt_bytes: receipt.receipt_bytes,
            })
            .collect();

        Ok(WalletReceiptsPage {
            page,
            page_size,
            total: slice.total,
            total_pages,
            receipts,
        })
    }

    async fn wallet_mined_blocks(
        &self,
        page: u32,
        page_size: u32,
    ) -> RpcResult<WalletMinedBlocksPage> {
        const MAX_PAGE_SIZE: u32 = 50;
        if page == 0 {
            return Err(rpc_err("page must be at least 1"));
        }
        if page_size == 0 || page_size > MAX_PAGE_SIZE {
            return Err(rpc_err(format!("page_size must be in 1..={MAX_PAGE_SIZE}")));
        }
        let offset = usize::try_from(page.saturating_sub(1))
            .ok()
            .and_then(|page| page.checked_mul(page_size as usize))
            .ok_or_else(|| rpc_err("mined-block page offset overflow"))?;
        let slice = self.wallet.mined_blocks(offset, page_size as usize);
        let total_pages = if slice.total == 0 {
            0
        } else {
            u32::try_from(slice.total.div_ceil(page_size as usize))
                .map_err(|_| rpc_err("mined-block page count overflow"))?
        };

        let chain = self.chain.read().await;
        let tip = chain.tip_height();
        let mut blocks = Vec::with_capacity(slice.blocks.len());
        for record in slice.blocks {
            let header = chain
                .get_header_from_store(record.height)
                .map_err(|error| rpc_err(error.to_string()))?;
            // New history records bind the exact mined header. For legacy
            // records, a timestamp or payout mismatch is still definitive
            // evidence that another block won at this height; matching legacy
            // metadata is the best migration-safe identity available. A
            // missing canonical height is also definitive non-canonical state.
            let canonical = header.as_ref().is_some_and(|header| {
                mined_record_is_canonical(
                    record.block_hash,
                    record.timestamp,
                    &record.payout_address,
                    header,
                )
            });
            let displayed_hash = record
                .block_hash
                .or_else(|| header.as_ref().filter(|_| canonical).map(block_id));
            let full_block_available = canonical
                && chain
                    .store
                    .get_recent_block(record.height)
                    .map_err(|error| rpc_err(error.to_string()))?
                    .is_some();
            blocks.push(WalletMinedBlockInfo {
                height: record.height,
                block_hash: displayed_hash.map(hex::encode).unwrap_or_default(),
                coinbase_txid: hex::encode(record.coinbase_txid),
                timestamp: record.timestamp,
                reward_micro_jtm: record.reward_micro_jtm,
                reward_eld: crate::types::microjetsam_to_eld(record.reward_micro_jtm),
                payout_address: record.payout_address,
                payout_key_index: record.payout_key_index,
                canonical,
                confirmations: canonical
                    .then(|| tip.saturating_sub(record.height).saturating_add(1))
                    .unwrap_or(0),
                full_block_available,
            });
        }

        Ok(WalletMinedBlocksPage {
            page,
            page_size,
            total: slice.total,
            total_pages,
            blocks,
        })
    }

    async fn wallet_scan(&self) -> RpcResult<WalletScanResult> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        if !self.wallet.status().exists {
            return Err(rpc_err("wallet not initialized"));
        }
        self.reload_active_wallet().await
    }

    async fn wallet_discover_addresses(
        &self,
        max_additional: u32,
    ) -> RpcResult<Vec<WalletAddressInfo>> {
        const MAX_IMPORT_DISCOVERY_ADDRESSES: u32 = 20;
        if max_additional == 0 || max_additional > MAX_IMPORT_DISCOVERY_ADDRESSES {
            return Err(rpc_err(format!(
                "max_additional must be in 1..={MAX_IMPORT_DISCOVERY_ADDRESSES}"
            )));
        }

        let mut readiness = self.initial_sync_ready.clone();
        if !*readiness.borrow() {
            tokio::time::timeout(std::time::Duration::from_secs(180), async {
                while !*readiness.borrow() {
                    readiness
                        .changed()
                        .await
                        .map_err(|_| rpc_err("node stopped before state synchronization"))?;
                }
                Ok::<(), ErrorObject<'static>>(())
            })
            .await
            .map_err(|_| rpc_err("state synchronization timed out during address discovery"))??;
        }

        // Discovery is a read-mostly preview/commit operation. Keep sends and
        // balance work available while the owner index is queried. The commit
        // rejects a stale active/next index or newly pending wallet activity.
        let preview = self
            .wallet
            .preview_address_discovery(max_additional)
            .map_err(rpc_err)?;
        let chain = self.chain.read().await;
        let discovered_next_index = discover_contiguous_funded_prefix(
            preview.expected_next_index,
            &preview.candidates,
            |owner| {
                chain
                    .store
                    .has_verified_utxo_by_owner(owner)
                    .map_err(|error| rpc_err(error.to_string()))
            },
        )?;
        drop(chain);
        let addresses = self
            .wallet
            .commit_address_discovery(
                preview.expected_active_index,
                preview.expected_next_index,
                discovered_next_index,
            )
            .map_err(rpc_err)?;
        Ok(addresses)
    }

    async fn wallet_plan_send(
        &self,
        to_address: String,
        amount_micro_jtm: u64,
        fee_micro_jtm: u64,
    ) -> RpcResult<WalletSendPlan> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        let _to_address = parse_address_param(&to_address)?.0;
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let floor = self.mempool.relay_floor().await;
        self.wallet
            .plan_send(
                amount_micro_jtm,
                if fee_micro_jtm == 0 {
                    None
                } else {
                    Some(fee_micro_jtm)
                },
                active_slot_count,
                log_slots,
                floor,
            )
            .map_err(wallet_plan_error)
    }

    async fn wallet_send(
        &self,
        to_address: String,
        amount_micro_jtm: u64,
        fee_micro_jtm: u64,
    ) -> RpcResult<WalletSendResult> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        let to_address = parse_address_param(&to_address)?.0;

        let (fee_active_slot_count, fee_log_slots) = self.mempool.fee_context().await;
        let fee_floor = self.mempool.relay_floor().await;
        let plan = self
            .wallet
            .plan_send(
                amount_micro_jtm,
                (fee_micro_jtm != 0).then_some(fee_micro_jtm),
                fee_active_slot_count,
                fee_log_slots,
                fee_floor,
            )
            .map_err(wallet_plan_error)?;
        tracing::info!(
            amount_micro_jtm,
            fee_micro_jtm = plan.fee_micro_jtm,
            input_count = plan.input_count,
            output_count = plan.output_count,
            "wallet_send deterministic plan ready"
        );

        self.submit_wallet_transaction(WalletSubmissionRequest {
            to_address,
            amount_micro_jtm,
            fee_micro_jtm: plan.fee_micro_jtm,
            expected_input_count: plan.input_count,
            expected_output_count: plan.output_count,
            pending_history_amount_micro_jtm: amount_micro_jtm,
            build: WalletSubmissionBuild::Payment,
            failure_label: "wallet send",
        })
        .await
    }

    async fn wallet_plan_consolidation(&self) -> RpcResult<WalletConsolidationPlan> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let relay_floor = self.mempool.relay_floor().await;
        self.wallet
            .plan_consolidation(
                WALLET_CONSOLIDATION_INPUT_LIMIT,
                active_slot_count,
                log_slots,
                relay_floor,
            )
            .map_err(wallet_plan_error)
    }

    async fn wallet_consolidate(
        &self,
        selected_input_slots: Vec<u32>,
        expected_fee_micro_jtm: u64,
        expected_output_value_micro_jtm: u64,
    ) -> RpcResult<WalletConsolidationResult> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        let (_, active_address) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("wallet not initialized"))?;
        let active_address = parse_address_param(&active_address)?.0;
        let (active_slot_count, log_slots) = self.mempool.fee_context().await;
        let relay_floor = self.mempool.relay_floor().await;
        let plan = self
            .wallet
            .plan_consolidation(
                WALLET_CONSOLIDATION_INPUT_LIMIT,
                active_slot_count,
                log_slots,
                relay_floor,
            )
            .map_err(wallet_plan_error)?;
        if selected_input_slots != plan.selected_input_slots
            || expected_fee_micro_jtm != plan.fee_micro_jtm
            || expected_output_value_micro_jtm != plan.output_value_micro_jtm
        {
            return Err(rpc_err(
                "consolidation quote changed; request a new live quote before submitting",
            ));
        }
        tracing::info!(
            input_count = plan.input_count,
            input_value_micro_jtm = plan.input_value_micro_jtm,
            fee_micro_jtm = plan.fee_micro_jtm,
            output_value_micro_jtm = plan.output_value_micro_jtm,
            untouched_count = plan.untouched_count,
            "wallet_consolidate deterministic plan ready"
        );

        let submitted = self
            .submit_wallet_transaction(WalletSubmissionRequest {
                to_address: active_address,
                amount_micro_jtm: plan.output_value_micro_jtm,
                fee_micro_jtm: plan.fee_micro_jtm,
                expected_input_count: plan.input_count,
                expected_output_count: 1,
                pending_history_amount_micro_jtm: plan.fee_micro_jtm,
                build: WalletSubmissionBuild::Consolidation {
                    selected_input_slots: plan.selected_input_slots.clone(),
                },
                failure_label: "wallet consolidation",
            })
            .await?;
        Ok(WalletConsolidationResult {
            txid: submitted.txid,
            input_value_micro_jtm: plan.input_value_micro_jtm,
            fee_micro_jtm: submitted.fee_micro_jtm,
            output_value_micro_jtm: submitted.amount_micro_jtm,
            input_count: submitted.input_count,
            output_count: submitted.output_count,
            freed_slots: plan.freed_slots,
        })
    }

    async fn wallet_export_receipt(&self, txhash_hex: String) -> RpcResult<String> {
        self.wallet.export_receipt(&txhash_hex).map_err(rpc_err)
    }

    async fn wallet_next_address(&self) -> RpcResult<WalletAddressInfo> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.wallet.create_next_address().map_err(rpc_err)
    }

    async fn wallet_list_addresses(&self) -> RpcResult<Vec<WalletAddressInfo>> {
        Ok(self.wallet.list_addresses())
    }

    async fn wallet_active_address(&self) -> RpcResult<WalletAddressInfo> {
        let (key_index, address) = self
            .wallet
            .active_address()
            .ok_or_else(|| rpc_err("wallet not initialized"))?;
        Ok(WalletAddressInfo {
            address,
            key_index,
            is_active: true,
        })
    }

    async fn wallet_set_active_address(&self, index: u32) -> RpcResult<WalletAddressInfo> {
        let _wallet_operation = self.wallet_operation_gate.lock().await;
        self.reload_active_wallet().await?;
        if self
            .wallet
            .active_address()
            .is_some_and(|(active_index, _)| active_index == index)
        {
            return self.wallet_active_address().await;
        }
        let preview = self.wallet.preview_address_switch(index).map_err(rpc_err)?;
        let (activated, _scan) = self.install_wallet_activation(preview).await?;
        if self.mining_payout_address.is_none() {
            let _ = self.mining_template_changes.send(());
        }
        Ok(activated)
    }

    // -----------------------------------------------------------------------
    // Node control
    // -----------------------------------------------------------------------

    async fn stop(&self) -> RpcResult<String> {
        // Take the sender (one-shot: subsequent calls are no-ops).
        let taken = self.stop_tx.lock().await.take();
        match taken {
            Some(tx) => {
                tracing::info!("RPC stop command received — initiating graceful shutdown");
                let _ = tx.send(());
                Ok("stopping".to_string())
            }
            None => Ok("already stopping".to_string()),
        }
    }

    // -----------------------------------------------------------------------
    // Mempool inspection
    // -----------------------------------------------------------------------

    async fn get_mempool_info(&self) -> RpcResult<MempoolInfo> {
        let next_block_height = self.chain.read().await.tip_height().saturating_add(1);
        let snapshot = self.mempool.metadata_snapshot().await;

        let txs: Vec<MempoolTxInfo> = snapshot
            .entries
            .iter()
            .copied()
            .map(|entry| mempool_tx_info(entry, next_block_height))
            .collect();

        Ok(MempoolInfo {
            size: txs.len(),
            fee_floor: snapshot.fee_floor.required(1, 1),
            txs,
        })
    }

    async fn get_mempool_stats(&self) -> RpcResult<MempoolStats> {
        let usage = self.mempool.usage_snapshot().await;
        Ok(MempoolStats {
            size: usage.size,
            capacity: usage.capacity,
            intent_bytes: usage.intent_bytes as u64,
            max_intent_bytes: usage.max_intent_bytes as u64,
            fee_floor: usage.fee_floor.required(1, 1),
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn human_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1} KB", bytes as f64 / KB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// The v1.7 guardian state the tip's child is judged against (T3.7): at J a
/// fresh one on the tip's `alloc_counter`, `None` below J.
fn guardian_state_for_child(
    chain: &jetsam_chain::storage::MdbxChainContext,
    rules: &jetsam_chain::consensus::guardian::GuardianRules,
) -> Option<jetsam_chain::consensus::guardian::GuardianState> {
    jetsam_chain::consensus::guardian::GuardianState::for_child(
        chain.guardian_state(),
        chain.tip_header().alloc_counter,
        chain.tip_height().saturating_add(1),
        rules.activation_height,
    )
}

/// The live slots of a guardian pool, from the store's owner index.
fn guardian_pool_slots(
    chain: &jetsam_chain::storage::MdbxChainContext,
    pool: &jetsam_poseidon2b::primitives::Address,
) -> RpcResult<Vec<crate::guardian::PoolSlot>> {
    let snapshot = chain
        .store
        .get_verified_utxos_by_owner(&pool.0)
        .map_err(|error| rpc_err(format!("pool slots: {error}")))?;
    Ok(snapshot
        .utxos
        .iter()
        .map(|utxo| crate::guardian::PoolSlot {
            slot: utxo.slot_index,
            amount: utxo.amount,
            creation_id: utxo.creation_id,
        })
        .collect())
}

/// Parse a required address parameter from canonical bech32m (`o1…`).
/// Optional mining payout selection handles its empty sentinel before calling
/// this function; wallet recipients and active addresses must never be empty.
fn parse_address_param(s: &str) -> RpcResult<jetsam_poseidon2b::primitives::Address> {
    if s.is_empty() {
        return Err(rpc_err("address must not be empty"));
    }
    jetsam_poseidon2b::primitives::Address::parse(s)
        .map_err(|e| rpc_err(format!("invalid address: {e}")))
}

/// The proof class of a retained block as `getBlockDetails` names it: the
/// class's page capacity and outer dimension under the block's generation.
fn proof_class_label(
    class: jetsam_chain::consensus::BlockProofClass,
    generation: jetsam_chain::consensus::params::HistoryStepPackGeneration,
) -> String {
    format!(
        "B{} / m{}",
        class.page_capacity_in_generation(generation),
        class.outer_m_in_generation(generation)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A retained block's proof class reads the generation in force at its
    /// height: the class's page capacity and its outer dimension, so the
    /// small class is B24 from v1.3 and both classes move to m = 23 / 25 at
    /// v1.5 and stay there under v1.6.
    #[test]
    fn the_proof_class_label_follows_the_generation_of_the_block() {
        use jetsam_chain::consensus::params::HistoryStepPackGeneration::{V1, V1_3, V1_5, V1_6};
        use jetsam_chain::consensus::BlockProofClass::{B25, B255};
        for (generation, small, large) in [
            (V1, "B25 / m22", "B255 / m24"),
            (V1_3, "B24 / m22", "B255 / m24"),
            (V1_5, "B24 / m23", "B255 / m25"),
            (V1_6, "B24 / m23", "B255 / m25"),
        ] {
            assert_eq!(proof_class_label(B25, generation), small, "{generation:?}");
            assert_eq!(proof_class_label(B255, generation), large, "{generation:?}");
        }
    }

    #[test]
    fn peer_versions_name_peers_only_to_the_operator() {
        let peer = "12D3KooWJwcz3pB3Y1eGxXUSvbHLuRqhtKvHzhgFSXMJt3GNyY5t".to_string();
        let observed = vec![jetsam_p2p::peer_versions::ObservedPeerVersion {
            peer_id: peer.clone(),
            agent_version: "jetsam/1.6.0 (v1.6=5760)".to_string(),
            connected: true,
            profile_verified: true,
            first_seen_unix: 100,
            last_seen_unix: 400,
        }];

        // A public endpoint: versions and counts, never who our neighbours are.
        let public = peer_versions_view(observed.clone(), false, 500);
        assert_eq!(
            public.local_agent_version,
            jetsam_p2p::peer_versions::local_agent_version()
        );
        assert_eq!(public.now_unix, 500);
        assert_eq!(public.peers.len(), 1);
        assert_eq!(public.peers[0].peer_id, None);
        assert_eq!(public.peers[0].agent_version, "jetsam/1.6.0 (v1.6=5760)");
        assert!(public.peers[0].connected && public.peers[0].profile_verified);
        assert_eq!(
            (public.peers[0].first_seen_unix, public.peers[0].last_seen_unix),
            (100, 400)
        );

        // Loopback or bearer-authenticated: identities, so several nodes'
        // answers can be merged without counting a peer twice.
        let operator = peer_versions_view(observed, true, 500);
        assert_eq!(operator.peers[0].peer_id, Some(peer));
    }

    #[test]
    fn mined_block_identity_marks_exact_and_legacy_reorganizations() {
        let header = jetsam_chain::consensus::genesis_header();
        let payout = header.miner_address.to_bech32();
        let exact_hash = block_id(&header);

        assert!(mined_record_is_canonical(
            Some(exact_hash),
            header.timestamp,
            &payout,
            &header,
        ));
        let mut displaced_hash = exact_hash;
        displaced_hash[0] ^= 1;
        assert!(!mined_record_is_canonical(
            Some(displaced_hash),
            header.timestamp,
            &payout,
            &header,
        ));

        // Old history files have no block hash. Matching immutable metadata
        // keeps their canonical display, while either mismatch is sufficient
        // to mark a displaced local block without inventing confirmations.
        assert!(mined_record_is_canonical(
            None,
            header.timestamp,
            &payout,
            &header,
        ));
        assert!(!mined_record_is_canonical(
            None,
            header.timestamp.saturating_add(1),
            &payout,
            &header,
        ));
        assert!(!mined_record_is_canonical(
            None,
            header.timestamp,
            &jetsam_poseidon2b::primitives::Address([1; 32]).to_bech32(),
            &header,
        ));
    }

    #[test]
    fn wallet_history_marks_orphaned_and_canonical_coinbases() {
        let mut header = jetsam_chain::consensus::genesis_header();
        header.height = 5;
        let payout = header.miner_address.to_bech32();
        let exact_hash = block_id(&header);
        let mut displaced_hash = exact_hash;
        displaced_hash[0] ^= 1;
        let entry = |height, is_coinbase, block_hash| WalletHistoryEntry {
            tx_hash: format!("{height:064x}"),
            height,
            direction: "received".into(),
            is_coinbase,
            amount_micro_jtm: 60_010_000,
            amount_eld: 60.01,
            peer_address: None,
            timestamp: header.timestamp,
            own_address: Some(payout.clone()),
            own_key_index: Some(0),
            block_hash,
            canonical: None,
            confirmations: None,
        };
        let mut history = vec![
            entry(5, true, Some(exact_hash)),
            entry(5, true, Some(displaced_hash)),
            // The canonical chain no longer reaches this height.
            entry(6, true, Some(exact_hash)),
            entry(5, false, None),
        ];
        annotate_coinbase_status(&mut history, 7, |height| {
            Ok::<_, ()>((height == 5).then(|| header.clone()))
        })
        .unwrap();

        let status = history
            .iter()
            .map(|entry| (entry.canonical, entry.confirmations))
            .collect::<Vec<_>>();
        assert_eq!(
            status,
            [
                (Some(true), Some(3)),
                (Some(false), Some(0)),
                (Some(false), Some(0)),
                (None, None),
            ]
        );

        // Wire format: the status is optional and the internal block identity
        // is not serialized; an older node's entry still deserializes.
        let json = serde_json::to_value(&history[1]).unwrap();
        assert_eq!(json["canonical"], serde_json::json!(false));
        assert!(json.get("block_hash").is_none());
        let payment = serde_json::to_value(&history[3]).unwrap();
        assert!(payment.get("canonical").is_none());
        assert!(payment.get("confirmations").is_none());
        let mut legacy = payment;
        legacy.as_object_mut().unwrap().remove("is_coinbase");
        let legacy: WalletHistoryEntry = serde_json::from_value(legacy).unwrap();
        assert_eq!((legacy.canonical, legacy.confirmations), (None, None));
    }

    /// The same recorded coinbase, read by `walletHistory` while the chain
    /// switches branch at its height: mined, then orphaned when another block
    /// wins the height, then mined again when the chain returns to ours. The
    /// status is recomputed from the canonical header on every call, never
    /// remembered.
    #[test]
    fn wallet_history_follows_a_coinbase_across_reorganizations() {
        let mut ours = jetsam_chain::consensus::genesis_header();
        ours.height = 5;
        let payout = ours.miner_address.to_bech32();
        let mut theirs = ours.clone();
        theirs.timestamp += 1;
        assert_ne!(block_id(&ours), block_id(&theirs));
        let recorded = |block_hash| WalletHistoryEntry {
            tx_hash: format!("{:064x}", 5),
            height: 5,
            direction: "received".into(),
            is_coinbase: true,
            amount_micro_jtm: 60_010_000,
            amount_eld: 60.01,
            peer_address: None,
            timestamp: ours.timestamp,
            own_address: Some(payout.clone()),
            own_key_index: Some(0),
            block_hash,
            canonical: None,
            confirmations: None,
        };
        // Exact identity (new records) and legacy timestamp/payout identity.
        for block_hash in [Some(block_id(&ours)), None] {
            let read = |canonical_at_5: &jetsam_chain::BlockHeader, tip| {
                let mut history = vec![recorded(block_hash)];
                annotate_coinbase_status(&mut history, tip, |height| {
                    Ok::<_, ()>((height == 5).then(|| canonical_at_5.clone()))
                })
                .unwrap();
                (history[0].canonical, history[0].confirmations)
            };
            assert_eq!(read(&ours, 5), (Some(true), Some(1)), "{block_hash:?}");
            assert_eq!(read(&theirs, 6), (Some(false), Some(0)), "{block_hash:?}");
            assert_eq!(read(&ours, 8), (Some(true), Some(4)), "{block_hash:?}");
        }
    }

    #[test]
    fn imported_address_discovery_stops_at_the_first_empty_owner() {
        let candidates = (1u32..=5)
            .map(|index| (index, [index as u8; 32]))
            .collect::<Vec<_>>();
        let mut queried = Vec::new();
        let next_index = discover_contiguous_funded_prefix(1, &candidates, |owner| {
            queried.push(owner[0]);
            Ok::<bool, ()>(owner[0] < 3)
        })
        .unwrap();

        assert_eq!(next_index, 3);
        assert_eq!(queried, vec![1, 2, 3]);
    }

    #[test]
    fn imported_address_discovery_can_add_exactly_twenty_funded_addresses() {
        let candidates = (1u32..=20)
            .map(|index| (index, [index as u8; 32]))
            .collect::<Vec<_>>();
        let mut queries = 0usize;
        let next_index = discover_contiguous_funded_prefix(1, &candidates, |_| {
            queries += 1;
            Ok::<bool, ()>(true)
        })
        .unwrap();

        assert_eq!(queries, 20);
        assert_eq!(next_index, 21);
    }

    #[test]
    fn external_mining_slot_owns_exactly_one_attempt() {
        let now = Instant::now();
        let mut slot = ExternalMiningAttemptSlot::new(7);
        let template_id = slot.reserve_preparation(now).unwrap();
        assert!(slot.reserve_preparation(now).is_err());
        slot.install_ready(
            template_id,
            "prepared",
            11,
            [3u8; 32],
            now + Duration::from_secs(30),
        )
        .unwrap();

        let mut unknown = template_id;
        unknown[15] ^= 1;
        assert_eq!(
            slot.begin_proving(unknown, now, 11, [3u8; 32]),
            Err(ExternalMiningConsumeError::Unavailable)
        );
        assert_eq!(
            slot.begin_proving(template_id, now, 11, [3u8; 32]),
            Ok("prepared")
        );
        assert!(slot.reserve_preparation(now).is_err());
        slot.finish_proving(template_id);
        assert!(slot.reserve_preparation(now).is_ok());
    }

    #[test]
    fn reading_a_staged_attempt_leaves_it_available_to_every_worker() {
        // A submitted nonce is checked against the staged attempt before that
        // attempt is consumed. Reading it must therefore leave the slot exactly
        // as it was, or one worker's bad nonce would take the template away
        // from all the others.
        let now = Instant::now();
        let mut slot = ExternalMiningAttemptSlot::new(13);
        let template_id = slot.reserve_preparation(now).unwrap();
        slot.install_ready(
            template_id,
            "prepared",
            11,
            [3u8; 32],
            now + Duration::from_secs(30),
        )
        .unwrap();

        for _ in 0..3 {
            assert_eq!(
                slot.peek_ready(template_id, |prepared| *prepared),
                Some("prepared"),
                "reading the attempt must not consume it"
            );
        }

        let mut unknown = template_id;
        unknown[15] ^= 1;
        assert_eq!(slot.peek_ready(unknown, |prepared| *prepared), None);

        // The attempt is still there for the worker that does find a proof.
        assert_eq!(
            slot.begin_proving(template_id, now, 11, [3u8; 32]),
            Ok("prepared")
        );
        // Once consumed there is nothing left to read.
        assert_eq!(slot.peek_ready(template_id, |prepared| *prepared), None);
    }

    #[test]
    fn external_mining_slot_drops_expired_and_stale_ready_attempts() {
        let now = Instant::now();
        let mut slot = ExternalMiningAttemptSlot::new(9);
        let expired = slot.reserve_preparation(now).unwrap();
        slot.install_ready(expired, (), 4, [1u8; 32], now).unwrap();
        assert!(slot.reserve_preparation(now).is_ok());

        let active = match &slot.state {
            ExternalMiningAttemptState::Preparing { template_id, .. } => *template_id,
            _ => panic!("fresh reservation must be preparing"),
        };
        slot.install_ready(active, (), 5, [2u8; 32], now + Duration::from_secs(30))
            .unwrap();
        slot.invalidate_except(6, [4u8; 32]);
        assert_eq!(
            slot.begin_proving(active, now, 6, [4u8; 32]),
            Err(ExternalMiningConsumeError::Unavailable)
        );
        assert!(slot.reserve_preparation(now).is_ok());
    }

    #[test]
    fn canonical_advance_invalidates_preparing_but_keeps_proving_occupied() {
        let now = Instant::now();
        let mut slot = ExternalMiningAttemptSlot::new(11);
        let preparing = slot.reserve_preparation(now).unwrap();
        slot.invalidate_except(8, [8u8; 32]);
        assert!(slot
            .install_ready(preparing, (), 7, [7u8; 32], now + Duration::from_secs(30),)
            .is_err());
        let proving = slot.reserve_preparation(now).unwrap();
        slot.install_ready(proving, (), 8, [8u8; 32], now + Duration::from_secs(30))
            .unwrap();
        slot.begin_proving(proving, now, 8, [8u8; 32]).unwrap();
        slot.invalidate_except(9, [9u8; 32]);
        assert!(slot.reserve_preparation(now).is_err());
        slot.finish_proving(proving);
        assert!(slot.reserve_preparation(now).is_ok());
    }

    #[test]
    fn preparation_lease_drop_releases_only_its_own_token() {
        let attempts = ExternalMiningAttemptInvalidator::new();
        let first = attempts.reserve_preparation(Instant::now()).unwrap();
        assert!(attempts.reserve_preparation(Instant::now()).is_err());
        drop(first);
        let second = attempts.reserve_preparation(Instant::now()).unwrap();
        let second_id = second.template_id();
        let mut stale_id = second_id;
        stale_id[15] ^= 1;
        attempts.inner.lock().unwrap().cancel_preparation(stale_id);
        assert!(attempts.reserve_preparation(Instant::now()).is_err());
        drop(second);
        assert!(attempts.reserve_preparation(Instant::now()).is_ok());
    }

    #[test]
    fn proving_lease_drop_releases_the_occupied_slot() {
        let attempts = ExternalMiningAttemptInvalidator::new();
        let mut preparation = attempts.reserve_preparation(Instant::now()).unwrap();
        let template_id = preparation.template_id();
        attempts.inner.lock().unwrap().state = ExternalMiningAttemptState::Proving { template_id };
        preparation.armed = false;
        drop(preparation);

        let proving = ExternalMiningProvingLease {
            attempts: attempts.clone(),
            template_id,
        };
        assert!(attempts.reserve_preparation(Instant::now()).is_err());
        drop(proving);
        assert!(attempts.reserve_preparation(Instant::now()).is_ok());
    }

    #[test]
    fn transaction_count_validation_matches_paged_spend() {
        assert!(validate_tx_counts(1, 1).is_ok());
        assert!(validate_tx_counts(
            jetsam_tx::MAX_PAGED_SPEND_INPUTS,
            jetsam_tx::MAX_PAGED_SPEND_OUTPUTS,
        )
        .is_ok());
        assert!(validate_tx_counts(0, 1).is_err());
        assert!(validate_tx_counts(jetsam_tx::MAX_PAGED_SPEND_INPUTS + 1, 1).is_err());
        assert!(validate_tx_counts(1, jetsam_tx::MAX_PAGED_SPEND_OUTPUTS + 1).is_err());
    }

    /// The small class holds 25 pages at launch and 24 from v1.3, so the
    /// boundary shown for a pending transaction is the one of the block that
    /// would carry it, not the launch ladder.
    #[test]
    fn mempool_status_exposes_the_b25_b255_boundary_of_the_next_block() {
        let metadata = |page_count| jetsam_mempool::MempoolEntryMetadata {
            tx_hash: jetsam_poseidon2b::primitives::TxBodyHash([page_count as u8; 32]),
            fee_micro_jtm: 7,
            fee_rate: 3,
            n_inputs: 1,
            n_outputs: 1,
            page_count,
            admitted_height: 11,
            has_authorization: true,
        };
        let v1_3 = jetsam_chain::consensus::params::V1_3_ACTIVATION_HEIGHT
            .expect("v1.3 is armed on every profile");
        let launch = v1_3 - 1;

        for (page_count, next_block_height, expect_b255) in [
            (24, v1_3, false),
            (25, v1_3, true),
            (255, v1_3, true),
            (25, launch, false),
            (26, launch, true),
        ] {
            let info = mempool_tx_info(metadata(page_count), next_block_height);
            assert_eq!(info.page_count, usize::from(page_count));
            assert_eq!(
                info.requires_b255_miner, expect_b255,
                "{page_count} pages for block {next_block_height}"
            );
            assert_eq!(
                info.minimum_proof_class,
                if expect_b255 { "B255" } else { "B25" },
                "{page_count} pages for block {next_block_height}"
            );
        }
    }

    #[test]
    fn input_limit_error_exposes_only_the_canonical_limit() {
        let error = wallet_plan_error(WalletSendPlanError::InputLimitExceeded { max_inputs: 8 });

        assert_eq!(error.code(), WALLET_INPUT_LIMIT_EXCEEDED_CODE);
        assert_eq!(error.message(), WALLET_INPUT_LIMIT_EXCEEDED_MESSAGE);
        let data: WalletInputLimitExceeded = serde_json::from_str(
            error
                .data()
                .expect("input-limit error has structured data")
                .get(),
        )
        .expect("input-limit error data decodes");
        assert_eq!(data.max_inputs, 8);
        let value = serde_json::to_value(data).unwrap();
        assert_eq!(value.as_object().unwrap().len(), 1);
    }

    #[test]
    fn block_template_response_serializes_canonical_counts() {
        let response = BlockTemplateResponse {
            template_id: "00112233445566778899aabbccddeeff".into(),
            pow_fields_hex: "00".into(),
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: "ff".into(),
            height: 7,
            expires_in_seconds: 120,
            n_txs: 3,
            pow_walk: false,
            tx_input_counts: vec![2, 5],
            tx_output_counts: vec![2, 1],
            coinbase_value_micro_jtm: 50,
            claimable_fees_micro_jtm: 9,
            template_seq: 12,
            parent_id: "aa".repeat(32),
            miner_address: "j1example".into(),
            timestamp: 1_700_000_000,
            state: "ready".into(),
            ttl_remaining_ms: 118_500,
            difficulty: "4096".into(),
        };

        let json = serde_json::to_value(response).expect("serialize template response");
        assert_eq!(json["tx_input_counts"][1], 5);
        assert_eq!(json["template_id"], "00112233445566778899aabbccddeeff");
        assert_eq!(json["nonce_field_index"], POW_NONCE_FIELD_INDEX);
        assert_eq!(json["expires_in_seconds"], 120);
        // The template now describes itself, so a pool can answer "same work?"
        // and "how long have I got?" without guessing.
        assert_eq!(json["template_seq"], 12);
        assert_eq!(json["state"], "ready");
        assert_eq!(json["ttl_remaining_ms"], 118_500);
        assert_eq!(json["miner_address"], "j1example");
        assert_eq!(json["difficulty"], "4096");
        // The count is pinned on purpose: a field added without thinking about
        // the miners already parsing this shape shows up right here.
        assert_eq!(json.as_object().unwrap().len(), 18);
    }

    #[test]
    fn external_nonce_is_exact_canonical_little_endian_u128() {
        let bytes = [
            0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45,
            0x23, 0x01,
        ];
        let encoded = hex::encode(bytes);
        assert_eq!(
            decode_external_nonce_hex(&encoded).unwrap(),
            0x0123_4567_89ab_cdef_0123_4567_89ab_cdef
        );
        assert!(decode_external_nonce_hex(&encoded.to_uppercase()).is_err());
        assert!(decode_external_nonce_hex(&format!("0x{encoded}")).is_err());
        assert!(decode_external_nonce_hex(&encoded[..30]).is_err());
    }

    /// The clock the served template starts from, kept here so a regression in
    /// `getBlockTemplate` fails a test instead of quietly throttling the chain.
    /// From V1_6 the template builder raises it to the parent bound
    /// (`jetsam_miner::template::template_timestamp`, tested there).
    fn template_block_timestamp(now: u64, prev_timestamps: &[u64]) -> u64 {
        now.max(median_time_past(prev_timestamps).saturating_add(1))
    }

    #[test]
    fn a_served_template_carries_the_wall_clock_not_parent_plus_one() {
        // Eleven parents one minute apart, the newest at 10_000.
        let prev: Vec<u64> = (0..11).map(|i| 10_000 - i * 60).collect();
        let parent = prev[0];
        let mtp = median_time_past(&prev);

        // A template built well after its parent must say so. Stamping
        // `parent + 1` told ASERT the interval was one second and hardened the
        // next block's target for the whole network — measured at up to +29%
        // in a single step on mainnet.
        let now = parent + 95;
        let stamped = template_block_timestamp(now, &prev);
        assert_eq!(stamped, now, "the template must carry the wall clock");
        assert_ne!(
            stamped,
            parent + 1,
            "parent + 1 is the rule that stalled the chain; it must not come back"
        );
        assert_eq!(
            stamped - parent,
            95,
            "the interval ASERT reads must be the real one"
        );

        // Validity is preserved: strictly above the median of the last eleven.
        assert!(stamped > mtp);

        // A clock behind the median still yields a legal stamp rather than an
        // invalid one — this is the only case where the result is not `now`.
        let stamped_behind = template_block_timestamp(mtp - 500, &prev);
        assert_eq!(stamped_behind, mtp + 1);
        assert!(stamped_behind > mtp);
    }

    #[test]
    fn required_address_parameters_reject_the_empty_mining_sentinel() {
        let error = parse_address_param("").unwrap_err();
        assert_eq!(error.message(), "address must not be empty");

        let address = jetsam_poseidon2b::primitives::Address([0x42; 32]);
        assert_eq!(parse_address_param(&address.to_bech32()).unwrap(), address);
    }
}

// ---------------------------------------------------------------------------
// Server startup
// ---------------------------------------------------------------------------

/// Start the JSON-RPC server and return a handle.
///
/// The server runs until `handle.stop()` is called or it is dropped.
/// Start the RPC server and return (handle, stop_rx).
/// `stop_rx` fires when `jetsam_stop` is called via RPC.
#[allow(clippy::too_many_arguments)]
pub async fn start_rpc_server(
    listen: SocketAddr,
    chain: Arc<RwLock<MdbxChainContext>>,
    mempool: AsyncMempool,
    wallet: Arc<dyn WalletOps + Send + Sync>,
    wallet_operation_gate: WalletOperationGate,
    p2p_cmd: jetsam_p2p::NetworkCommandSender,
    p2p_health: tokio::sync::watch::Receiver<jetsam_p2p::P2PHealthSnapshot>,
    canonical_tip_changes: tokio::sync::watch::Sender<jetsam_p2p::object_protocol::ChainPoint>,
    initial_sync_ready: tokio::sync::watch::Receiver<bool>,
    mining_network_ready: tokio::sync::watch::Receiver<bool>,
    mining_confirmed_peers: tokio::sync::watch::Receiver<usize>,
    mining_required_peers: usize,
    isolated_mining: bool,
    internal_mining_enabled: bool,
    cpu_backend: String,
    available_threads: usize,
    worker_threads: usize,
    history_step_runtime_for_height: Option<jetsam_miner::HistoryStepRuntimeSelector>,
    history_step_ghost: Option<
        Arc<jetsam_recursive::acceptance::history_step::PreparedHistoryStepGhostAuthorization>,
    >,
    external_mining_attempts: ExternalMiningAttemptInvalidator,
    mining_template_changes: tokio::sync::broadcast::Sender<()>,
    mining_api_enabled: bool,
    mining_payout_address: Option<jetsam_poseidon2b::primitives::Address>,
    mining_key: Option<String>,
    rpc_cookie: String,
    allow_custom_coinbase: bool,
    rpc_is_loopback: bool,
    client_objects: Option<crate::client_objects::SharedRpcClientObjects>,
    observed_branches: crate::observed_branches::SharedObservedBranches,
) -> anyhow::Result<(
    jsonrpsee::server::ServerHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let stop_tx = Arc::new(tokio::sync::Mutex::new(Some(stop_tx)));
    let wallet_submission_mempool =
        mempool
            .clone()
            .with_authorization_verification_executor(Arc::new(
                |task: jetsam_mempool::AuthorizationVerificationTask| {
                    jetsam_miner::install_wallet_verifier_cpu(task).map_err(|error| {
                        format!("wallet verification CPU admission failed: {error}")
                    })?
                },
            ));
    // External miners get their page budget from the same controller as the
    // in-process one, so they must inherit the same measurements. On 2026-09-07
    // this path handed 26-page templates to a pool for 68 minutes; every
    // solution it returned was refused by the node that had asked for it.
    //
    // The sizes are measured once per relation; the cap they are compared
    // against is selected per template by the block's own height.
    // Measured against the pack that governs the next block this node would
    // build, and taken again on the boundary by the same call the in-process
    // miner makes, inside the template handler.
    //
    // The tip is read before the selector runs, not inside it: this is an
    // async function, and `blocking_read` on a runtime thread is not a slow
    // path, it is a panic.
    let next_block_height = chain.read().await.tip_height().saturating_add(1);
    let (external_mining_generation, external_mining_terminal_bytes) =
        match history_step_runtime_for_height
            .as_ref()
            .and_then(|select| select(next_block_height))
        {
            Some(runtime) => (
                runtime.bank().generation(),
                jetsam_miner::measured_terminal_bytes_from_runtime(&runtime)
                    .map_err(|reason| anyhow::anyhow!("{reason}"))?,
            ),
            // No proof runtime means nothing can be proved here at all, so this
            // ceiling never gates a real template. Declare every class unpublishable
            // rather than a number that would read like a measurement.
            None => (
                jetsam_chain::consensus::params::HistoryStepPackGeneration::at_height(
                    next_block_height,
                ),
                vec![usize::MAX; jetsam_chain::consensus::params::BLOCK_PAGE_CLASS_TIERS.len()],
            ),
        };
    tracing::info!(
        ?external_mining_generation,
        ?external_mining_terminal_bytes,
        "mining API terminal sizes measured"
    );

    let handler = RpcHandler {
        chain,
        mempool,
        wallet_submission_mempool,
        wallet,
        wallet_operation_gate,
        p2p_cmd,
        p2p_health,
        canonical_tip_changes,
        initial_sync_ready,
        mining_network_ready,
        mining_confirmed_peers,
        mining_required_peers,
        isolated_mining,
        internal_mining_enabled,
        cpu_backend,
        available_threads,
        worker_threads,
        stop_tx,
        mining_api_enabled,
        mining_payout_address,
        mining_key: mining_key.clone(),
        allow_custom_coinbase,
        rpc_is_loopback,
        history_step_runtime_for_height,
        history_step_ghost,
        external_mining_attempts,
        mining_template_changes,
        external_mining_capacity: Arc::new(Mutex::new(AdaptiveProofCapacity::new_in(
            external_mining_generation,
            external_mining_terminal_bytes,
        ))),
        client_objects,
        observed_branches,
        external_mining_coinbase_only_parent: Arc::new(Mutex::new(None)),
    };

    anyhow::ensure!(!rpc_cookie.is_empty(), "the RPC cookie is empty");
    let services = rpc_services(&rpc_cookie, mining_key.as_deref());
    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .map_err(|e| anyhow::anyhow!("build RPC server: {e}"))?;
    let handle = serve_rpc(listener, services, handler.into_rpc().into());
    tracing::debug!(%listen, "RPC server started");
    Ok((handle, stop_rx))
}

/// R-5 (audit 2026-11-10): the most calls one JSON-RPC batch carries.
pub const RPC_MAX_BATCH_CALLS: u32 = 16;

/// R-5: the largest object one call hands the node, in bytes: an intent, a
/// client proof or batch bundle, a destination or guardian intent, a receipt
/// (an assembled bundle's parts are within its bundle).
const RPC_LARGEST_OBJECT_BYTES: usize = {
    let objects = [
        MAX_TX_INTENT_BYTES_GLOBAL,
        jetsam_p2p::client_object_protocol::MAX_CLIENT_PROOF_BUNDLE_BYTES,
        jetsam_p2p::client_object_protocol::MAX_CLIENT_BATCH_BUNDLE_BYTES,
        jetsam_mempool::destination::MAX_DESTINATION_INTENT_BYTES,
        jetsam_mempool::guardian::MAX_GUARDIAN_INTENT_BYTES,
        MAX_RPC_RECEIPT_BYTES,
    ];
    let mut largest = 0;
    let mut index = 0;
    while index < objects.len() {
        if objects[index] > largest {
            largest = objects[index];
        }
        index += 1;
    }
    largest
};

/// R-5: the largest request body: one such object in hex and 64 KiB of JSON
/// around it, where jsonrpsee's default was 10 MB.
pub const RPC_MAX_REQUEST_BODY_BYTES: u32 = (2 * RPC_LARGEST_OBJECT_BYTES + 64 * 1024) as u32;

/// R-1, R-2 (audit 2026-11-10): whether `method` (its wire name) answers only
/// to the node's RPC cookie: every wallet method — they spend, sign with or
/// reveal the node's keys and history — `stop`, and `registerClient` (it
/// opens a path of this node's disk). Neither the `--mining-key` bearer nor
/// an anonymous caller reaches them.
fn method_needs_cookie(method: &str) -> bool {
    let name = method.strip_prefix("jetsam_").unwrap_or(method);
    name.starts_with("wallet") || name == "stop" || name == "registerClient"
}

/// R-1, R-2: what a request authenticated with, put in its extensions by
/// [`BearerAuthLayer`] for [`CookieGate`] to read call by call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RpcCredential {
    /// The node's RPC cookie: every method.
    Cookie,
    /// The `--mining-key` bearer, or no credential on a node without one:
    /// every method but those of [`method_needs_cookie`].
    Other,
}

/// The RPC middleware of [`CookieGate`].
#[derive(Clone, Copy, Debug)]
struct CookieGateLayer;

impl<S> tower::Layer<S> for CookieGateLayer {
    type Service = CookieGate<S>;
    fn layer(&self, inner: S) -> Self::Service {
        CookieGate(inner)
    }
}

/// R-1, R-2: refuses, call by call (a batch included), every method of
/// [`method_needs_cookie`] to a request that did not present the cookie.
#[derive(Clone, Debug)]
struct CookieGate<S>(S);

impl<'a, S> jsonrpsee::server::middleware::rpc::RpcServiceT<'a> for CookieGate<S>
where
    S: jsonrpsee::server::middleware::rpc::RpcServiceT<'a> + Send + Sync,
    S::Future: Send + 'a,
{
    type Future = Pin<Box<dyn Future<Output = jsonrpsee::MethodResponse> + Send + 'a>>;

    fn call(&self, request: jsonrpsee::types::Request<'a>) -> Self::Future {
        if method_needs_cookie(request.method_name())
            && request.extensions().get::<RpcCredential>() != Some(&RpcCredential::Cookie)
        {
            let refusal = ErrorObject::owned(
                crate::types::ERR_RPC_COOKIE_REQUIRED,
                format!(
                    "{} needs this node's RPC cookie: send `Authorization: Bearer <cookie>`, the \
                     cookie being the contents of rpc.cookie in the node's data directory \
                     (written at every start, readable by the node's user only)",
                    request.method_name()
                ),
                None::<()>,
            );
            let response = jsonrpsee::MethodResponse::error(request.id(), refusal);
            return Box::pin(std::future::ready(response));
        }
        Box::pin(self.0.call(request))
    }
}

/// The layers every RPC connection is served through.
type RpcServices = jsonrpsee::server::TowerServiceBuilder<
    tower::layer::util::Stack<CookieGateLayer, tower::layer::util::Identity>,
    tower::layer::util::Stack<BearerAuthLayer, tower::layer::util::Identity>,
>;

/// Always add the RPC access-control middleware layer. Browser-originated
/// requests are rejected before JSON-RPC dispatch so an arbitrary website
/// cannot reach a wallet through its loopback listener. Native local
/// clients do not send Origin. When mining_key is Some(key), all remaining
/// requests must also carry `Authorization: Bearer <key>` or the cookie.
///
/// R-1, R-2 (audit 2026-11-10): the wallet methods, `stop` and
/// `registerClient` answer only to `Authorization: Bearer <cookie>`
/// ([`CookieGate`]); the mining key opens mining and reads, never them.
/// R-5: at most [`RPC_MAX_BATCH_CALLS`] calls a batch, bodies of at most
/// [`RPC_MAX_REQUEST_BODY_BYTES`].
///
/// Pool operators:  jetsam --rpc-listen 0.0.0.0:9701 --mining-key <secret>
/// Solo miners:     no --mining-key; RPC stays on 127.0.0.1 (safe by default)
fn rpc_services(cookie: &str, mining_key: Option<&str>) -> RpcServices {
    assert!(!cookie.is_empty(), "the RPC cookie is never empty");
    Server::builder()
        .max_request_body_size(RPC_MAX_REQUEST_BODY_BYTES)
        .set_batch_request_config(jsonrpsee::server::BatchRequestConfig::Limit(
            RPC_MAX_BATCH_CALLS,
        ))
        .set_http_middleware(tower::ServiceBuilder::new().layer(BearerAuthLayer {
            cookie: format!("Bearer {cookie}"),
            mining_key: mining_key.map(|key| format!("Bearer {key}")),
        }))
        .set_rpc_middleware(jsonrpsee::server::RpcServiceBuilder::new().layer(CookieGateLayer))
        .to_service_builder()
}

/// Serve `methods` through `services` on every connection `listener` accepts.
fn serve_rpc(
    listener: tokio::net::TcpListener,
    services: RpcServices,
    methods: jsonrpsee::Methods,
) -> jsonrpsee::server::ServerHandle {
    let (stop, handle) = jsonrpsee::server::stop_channel();
    // A3-5: jsonrpsee's own accept loop does not hand a method the client's
    // address; this one (its low-level API) puts it in every request's
    // extensions, for the guardian rate limit to key by it.
    tokio::spawn(async move {
        loop {
            let (socket, remote) = tokio::select! {
                accepted = listener.accept() => match accepted {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        tracing::debug!(%error, "RPC: failed to accept a connection");
                        continue;
                    }
                },
                _ = stop.clone().shutdown() => break,
            };
            // As jsonrpsee's own loop does (its default `tcp_no_delay`).
            if let Err(error) = socket.set_nodelay(true) {
                tracing::warn!(%error, "RPC: could not set NODELAY on a connection");
                continue;
            }
            let (services, methods, stop_conn) = (services.clone(), methods.clone(), stop.clone());
            let service = tower::service_fn(move |mut request: http::Request<_>| {
                request
                    .extensions_mut()
                    .insert(crate::guardian::RpcRemoteAddr(remote));
                let mut service = services.clone().build(methods.clone(), stop_conn.clone());
                async move { tower::Service::call(&mut service, request).await }
            });
            tokio::spawn(jsonrpsee::server::serve_with_graceful_shutdown(
                socket,
                service,
                stop.clone().shutdown(),
            ));
        }
    });
    handle
}

// ---------------------------------------------------------------------------
// Simple Bearer-token HTTP middleware
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BearerAuthLayer {
    /// `Authorization: <cookie>` opens every method (R-1).
    cookie: String,
    /// `None` = no bearer token required. `Some(s)` = require
    /// `Authorization: <s>` (or the cookie); it never opens the methods of
    /// [`method_needs_cookie`] (R-2).
    mining_key: Option<String>,
}

impl<S> tower::Layer<S> for BearerAuthLayer {
    type Service = BearerAuthService<S>;
    fn layer(&self, inner: S) -> Self::Service {
        BearerAuthService {
            inner,
            cookie: self.cookie.clone(),
            mining_key: self.mining_key.clone(),
        }
    }
}

#[derive(Clone)]
struct BearerAuthService<S> {
    inner: S,
    cookie: String,
    mining_key: Option<String>,
}

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

impl<S, B> tower::Service<http::Request<B>> for BearerAuthService<S>
where
    S: tower::Service<http::Request<B>, Response = http::Response<jsonrpsee::server::HttpBody>>
        + Clone
        + Send
        + 'static,
    S::Future: Send + 'static,
    B: Send + 'static,
{
    type Response = http::Response<jsonrpsee::server::HttpBody>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: http::Request<B>) -> Self::Future {
        // A browser can reach a loopback TCP listener from an unrelated web
        // origin. Reject every browser-originated HTTP and WebSocket request;
        // the official GUI, CLI and miner are native clients without Origin.
        if req.headers().contains_key(http::header::ORIGIN) {
            return Box::pin(async {
                Ok(http::Response::builder()
                    .status(http::StatusCode::FORBIDDEN)
                    .body(jsonrpsee::server::HttpBody::empty())
                    .expect("static 403 response"))
            });
        }

        let auth = req
            .headers()
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");

        // The cookie opens everything. No key configured — native clients
        // may pass without bearer auth, to every method but the cookie's.
        let credential = if bearer_matches(auth, &self.cookie) {
            Some(RpcCredential::Cookie)
        } else {
            match self.mining_key {
                None => Some(RpcCredential::Other),
                Some(ref expected) => {
                    bearer_matches(auth, expected).then_some(RpcCredential::Other)
                }
            }
        };

        if let Some(credential) = credential {
            req.extensions_mut().insert(credential);
            let fut = self.inner.call(req);
            Box::pin(fut)
        } else {
            Box::pin(async {
                Ok(http::Response::builder()
                    .status(http::StatusCode::UNAUTHORIZED)
                    .header(
                        http::header::WWW_AUTHENTICATE,
                        "Bearer realm=\"jetsam-rpc\"",
                    )
                    .body(jsonrpsee::server::HttpBody::empty())
                    .expect("static 401 response"))
            })
        }
    }
}

#[cfg(test)]
mod rpc_access_tests {
    //! R-1, R-2, R-5 (audit 2026-11-10), through the real layers and limits
    //! of `start_rpc_server` over HTTP, in front of stand-in methods that
    //! answer their own name.
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const COOKIE: &str = "5f2c8e0d4b7a91c3e6f80d1b2a3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e";
    const MINING_KEY: &str = "a-mining-key-of-the-pool";

    /// Methods of each kind, by their wire name.
    const READS: &[&str] = &[
        "jetsam_getChainInfo",
        "jetsam_getAdvances",
        "jetsam_getBlock",
        "jetsam_getActivations",
    ];
    const MINING: &[&str] = &["jetsam_getBlockTemplate", "jetsam_submitBlock"];
    const COOKIE_ONLY: &[&str] = &[
        "jetsam_walletSend",
        "jetsam_walletConsolidate",
        "jetsam_walletBuildClientPayment",
        "jetsam_walletBuildGuardianPayment",
        "jetsam_walletBuildDestinationPayment",
        "jetsam_walletBuildAdvance",
        "jetsam_walletBridgeDeposit",
        "jetsam_walletGetBalance",
        "jetsam_stop",
        "jetsam_registerClient",
    ];

    async fn node(mining_key: Option<&str>) -> (SocketAddr, jsonrpsee::server::ServerHandle) {
        let mut module = jsonrpsee::RpcModule::new(());
        for name in READS
            .iter()
            .chain(MINING)
            .chain(COOKIE_ONLY)
            .chain(&["jetsam_submitTxIntent"])
        {
            module
                .register_method(name, move |_, _, _| name.to_string())
                .unwrap();
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = serve_rpc(listener, rpc_services(COOKIE, mining_key), module.into());
        (address, handle)
    }

    /// POST `body` (with `Content-Length: declared` when given, and nothing
    /// sent after the headers): the status and the JSON answer.
    async fn post_with(
        address: SocketAddr,
        bearer: Option<&str>,
        body: &str,
        declared: Option<usize>,
    ) -> (u16, serde_json::Value) {
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        let auth = bearer
            .map(|bearer| format!("Authorization: Bearer {bearer}\r\n"))
            .unwrap_or_default();
        let head = format!(
            "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n{auth}\r\n",
            declared.unwrap_or(body.len())
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        if declared.is_none() {
            socket.write_all(body.as_bytes()).await.unwrap();
        }
        // A node that waits for a body never sent must fail the test, not hang it.
        let mut raw = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(20), socket.read_to_end(&mut raw)).await;
        let raw = String::from_utf8_lossy(&raw);
        let status = raw
            .split(' ')
            .nth(1)
            .and_then(|status| status.parse().ok())
            .unwrap_or(0);
        let answer = raw
            .split_once("\r\n\r\n")
            .and_then(|(_, body)| serde_json::from_str(body.trim()).ok())
            .unwrap_or(serde_json::Value::Null);
        (status, answer)
    }

    async fn post(
        address: SocketAddr,
        bearer: Option<&str>,
        body: &str,
    ) -> (u16, serde_json::Value) {
        post_with(address, bearer, body, None).await
    }

    fn call(method: &str) -> String {
        format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":[]}}"#)
    }

    /// The method answered (its stand-in returns its own name).
    async fn answers(address: SocketAddr, bearer: Option<&str>, method: &str) -> bool {
        let (status, answer) = post(address, bearer, &call(method)).await;
        status == 200 && answer["result"] == method
    }

    /// The method was refused for want of the cookie, with its own code.
    async fn needs_cookie(address: SocketAddr, bearer: Option<&str>, method: &str) -> bool {
        let (status, answer) = post(address, bearer, &call(method)).await;
        status == 200
            && answer["error"]["code"] == crate::types::ERR_RPC_COOKIE_REQUIRED
            && answer["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("rpc.cookie"))
    }

    /// R-1: on a node without `--mining-key`, anything local could spend
    /// the wallet and stop the node. Reads and mining stay open; every
    /// method that spends, signs with or reveals the wallet, `stop` and
    /// `registerClient` answer only to the cookie.
    #[tokio::test]
    async fn without_a_mining_key_spending_and_stopping_need_the_cookie() {
        let (address, _node) = node(None).await;
        for method in READS.iter().chain(MINING).chain(&["jetsam_submitTxIntent"]) {
            assert!(
                answers(address, None, method).await,
                "{method} without a credential"
            );
        }
        for method in COOKIE_ONLY {
            assert!(
                needs_cookie(address, None, method).await,
                "{method} without the cookie"
            );
            assert!(
                needs_cookie(address, Some("a-guess"), method).await,
                "{method} with a guess"
            );
            assert!(
                answers(address, Some(COOKIE), method).await,
                "{method} with the cookie"
            );
        }
    }

    /// R-2: the mining key handed to a pool's miners used to open every
    /// method. It opens mining and reads now, never the wallet nor `stop`;
    /// without any credential the node still answers 401, as before.
    #[tokio::test]
    async fn the_mining_key_opens_mining_and_reads_but_never_the_wallet() {
        let (address, _node) = node(Some(MINING_KEY)).await;
        let (status, _) = post(address, None, &call("jetsam_getChainInfo")).await;
        assert_eq!(
            status, 401,
            "a gated node still refuses an anonymous caller"
        );
        for method in READS.iter().chain(MINING) {
            assert!(
                answers(address, Some(MINING_KEY), method).await,
                "{method} with the key"
            );
            assert!(
                answers(address, Some(COOKIE), method).await,
                "{method} with the cookie"
            );
        }
        for method in COOKIE_ONLY {
            assert!(
                needs_cookie(address, Some(MINING_KEY), method).await,
                "{method} with the key"
            );
            assert!(
                answers(address, Some(COOKIE), method).await,
                "{method} with the cookie"
            );
        }
    }

    /// R-1: a batch is judged call by call: a read beside `walletSend`
    /// does not carry it through.
    #[tokio::test]
    async fn a_batch_is_judged_call_by_call() {
        let (address, _node) = node(None).await;
        let body = format!(
            r#"[{},{}]"#,
            call("jetsam_getChainInfo"),
            call("jetsam_walletSend").replace(r#""id":1"#, r#""id":2"#)
        );
        let (status, answer) = post(address, None, &body).await;
        assert_eq!(status, 200);
        let answers = answer.as_array().expect("a batch answer");
        let by_id = |id: u64| answers.iter().find(|a| a["id"] == id).unwrap().clone();
        assert_eq!(by_id(1)["result"], "jetsam_getChainInfo");
        assert_eq!(
            by_id(2)["error"]["code"],
            crate::types::ERR_RPC_COOKIE_REQUIRED
        );
    }

    /// R-5: jsonrpsee's defaults (batches unlimited, 10 MB bodies) are
    /// bounded: at most `RPC_MAX_BATCH_CALLS` calls, and a body of
    /// `RPC_MAX_REQUEST_BODY_BYTES` — room for the largest object a method
    /// takes, in hex, with its JSON.
    #[tokio::test]
    async fn batches_and_bodies_are_bounded() {
        let (address, _node) = node(None).await;
        let batch = |n: u32| {
            let calls: Vec<String> = (1..=n)
                .map(|id| {
                    call("jetsam_getChainInfo").replace(r#""id":1"#, &format!(r#""id":{id}"#))
                })
                .collect();
            format!("[{}]", calls.join(","))
        };
        let (_, answer) = post(address, None, &batch(RPC_MAX_BATCH_CALLS)).await;
        assert_eq!(
            answer.as_array().map(Vec::len),
            Some(RPC_MAX_BATCH_CALLS as usize)
        );
        let (_, answer) = post(address, None, &batch(RPC_MAX_BATCH_CALLS + 1)).await;
        assert!(
            answer["error"].is_object(),
            "one call more is refused: {answer}"
        );

        // The largest legitimate request fits...
        let largest = 2 * RPC_LARGEST_OBJECT_BYTES;
        let body = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"jetsam_submitTxIntent","params":["{}"]}}"#,
            "a".repeat(largest)
        );
        assert!(body.len() <= RPC_MAX_REQUEST_BODY_BYTES as usize);
        assert!(
            answers_body(address, &body).await,
            "the largest object in hex is served"
        );
        // ... one byte over the bound is refused before it is read.
        let (status, _) = post_with(
            address,
            None,
            "",
            Some(RPC_MAX_REQUEST_BODY_BYTES as usize + 1),
        )
        .await;
        assert_eq!(status, 413);
        // And the bound is far below jsonrpsee's 10 MB.
        assert!(RPC_MAX_REQUEST_BODY_BYTES <= 4 * 1024 * 1024);
        for object in [
            MAX_TX_INTENT_BYTES_GLOBAL,
            jetsam_p2p::client_object_protocol::MAX_CLIENT_PROOF_BUNDLE_BYTES,
            jetsam_p2p::client_object_protocol::MAX_CLIENT_BATCH_BUNDLE_BYTES,
            jetsam_mempool::destination::MAX_DESTINATION_INTENT_BYTES,
            jetsam_mempool::guardian::MAX_GUARDIAN_INTENT_BYTES,
            MAX_RPC_RECEIPT_BYTES,
        ] {
            assert!(object <= RPC_LARGEST_OBJECT_BYTES, "{object}");
        }
    }

    async fn answers_body(address: SocketAddr, body: &str) -> bool {
        let (status, answer) = post(address, None, body).await;
        status == 200 && answer["result"] == "jetsam_submitTxIntent"
    }

    /// The cookie gate keys on the method's name: every wallet method,
    /// `stop` and `registerClient`; nothing else.
    #[test]
    fn the_methods_that_need_the_cookie() {
        for method in COOKIE_ONLY {
            assert!(method_needs_cookie(method), "{method}");
        }
        for method in [
            "jetsam_walletStatus",
            "jetsam_walletPlanSend",
            "jetsam_walletPlanBridgeDeposit",
            "jetsam_walletScan",
            "jetsam_walletSetActiveAddress",
        ] {
            assert!(method_needs_cookie(method), "{method}");
        }
        for method in READS.iter().chain(MINING).chain(&[
            "jetsam_submitTxIntent",
            "jetsam_submitGuardianObject",
            "jetsam_estimateFee",
        ]) {
            assert!(!method_needs_cookie(method), "{method}");
        }
    }

    /// D171, D176: the node has `getActivations` (a method of the handler,
    /// wire name `jetsam_getActivations`), a read every guardian program
    /// reaches as it reaches the others: never behind the cookie.
    #[test]
    fn the_activations_are_a_read_of_the_handler_open_without_the_cookie() {
        let _method = <RpcHandler as crate::api::JetsamApiServer>::get_activations;
        assert!(!method_needs_cookie("jetsam_getActivations"));
    }
}

#[cfg(test)]
mod access_control_tests {
    use std::convert::Infallible;
    use std::future::{ready, Ready};
    use std::task::{Context, Poll};

    use super::*;
    use tower::{Layer, Service, ServiceExt};

    #[derive(Clone)]
    struct OkService;

    impl<B> Service<http::Request<B>> for OkService {
        type Response = http::Response<jsonrpsee::server::HttpBody>;
        type Error = Infallible;
        type Future = Ready<Result<Self::Response, Self::Error>>;

        fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn call(&mut self, _request: http::Request<B>) -> Self::Future {
            ready(Ok(http::Response::builder()
                .status(http::StatusCode::OK)
                .body(jsonrpsee::server::HttpBody::empty())
                .expect("static test response")))
        }
    }

    #[tokio::test]
    async fn browser_origin_is_rejected_before_rpc_dispatch() {
        let service = BearerAuthLayer {
            cookie: "Bearer cookie".into(),
            mining_key: None,
        }
        .layer(OkService);
        let request = http::Request::builder()
            .header(http::header::ORIGIN, "https://attacker.example")
            .header(http::header::UPGRADE, "websocket")
            .body(())
            .unwrap();

        let response = service.oneshot(request).await.unwrap();
        assert_eq!(response.status(), http::StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn native_originless_client_remains_available_without_a_key() {
        let service = BearerAuthLayer {
            cookie: "Bearer cookie".into(),
            mining_key: None,
        }
        .layer(OkService);
        let request = http::Request::builder().body(()).unwrap();

        let response = service.oneshot(request).await.unwrap();
        assert_eq!(response.status(), http::StatusCode::OK);
    }

    #[tokio::test]
    async fn bearer_auth_remains_required_when_configured() {
        let layer = BearerAuthLayer {
            cookie: "Bearer cookie".into(),
            mining_key: Some("Bearer correct-token".into()),
        };

        let unauthorized = layer
            .clone()
            .layer(OkService)
            .oneshot(http::Request::builder().body(()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), http::StatusCode::UNAUTHORIZED);

        let authorized = layer
            .layer(OkService)
            .oneshot(
                http::Request::builder()
                    .header(http::header::AUTHORIZATION, "Bearer correct-token")
                    .body(())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(authorized.status(), http::StatusCode::OK);
    }

    // --- P0: what a pool needs the template to say about itself -------------

    #[test]
    fn difficulty_is_the_work_the_chain_accounts_for() {
        // The displayed difficulty must be the same number the chain uses for
        // cumulative work, or a dashboard and the consensus disagree about how
        // hard a block was. Anchor on the one value we can compute both ways.
        let target = jetsam_chain::consensus::params::GENESIS_TARGET;
        let work = jetsam_chain::consensus::difficulty::block_work(&target);
        assert_eq!(difficulty_from_target(&target), decimal_from_le_u256(&work));
    }

    #[test]
    fn decimal_rendering_handles_zero_one_and_the_full_width() {
        let mut zero = [0u8; 32];
        assert_eq!(decimal_from_le_u256(&zero), "0");
        zero[0] = 1;
        assert_eq!(decimal_from_le_u256(&zero), "1");
        // 2^256 - 1, the widest value block_work can saturate to. Getting the
        // carry wrong shows up here and nowhere else.
        assert_eq!(
            decimal_from_le_u256(&[0xFFu8; 32]),
            "115792089237316195423570985008687907853269984665640564039457584007913129639935"
        );
        // A byte in the high limb: catches a big/little-endian slip, which
        // would otherwise be off by a factor of 2^248 and still look plausible.
        let mut high = [0u8; 32];
        high[31] = 1;
        assert_eq!(
            decimal_from_le_u256(&high),
            "452312848583266388373324160190187140051835877600158453279131187530910662656"
        );
    }

    /// Below the v1.5 height a template lives the released 120 s; from it on,
    /// 240 s, more than one 180-second interval. Production reads the clock at
    /// the template's own height.
    #[test]
    fn the_template_lifetime_follows_the_interval_of_its_block() {
        use jetsam_chain::consensus::params::{block_time_at, block_time_at_with};
        const J: u64 = 30_720;
        assert_eq!(
            external_mining_template_ttl_for_interval(block_time_at_with(J - 1, Some(J))),
            Duration::from_secs(120)
        );
        assert_eq!(
            external_mining_template_ttl_for_interval(block_time_at_with(J, Some(J))),
            Duration::from_secs(240)
        );
        for height in [0u64, 7, 24_846, J, 1_000_000] {
            assert_eq!(
                external_mining_template_ttl(height),
                external_mining_template_ttl_for_interval(block_time_at(height))
            );
            assert!(external_mining_template_ttl(height).as_secs() > block_time_at(height));
        }
    }

    #[test]
    fn a_re_served_preview_reports_the_lifetime_it_actually_has_left() {
        // The stored response is built once, at publication. Serving it later
        // used to repeat the full window, so a pool handed its miners work it
        // believed had 120 s left and watched it expire early.
        let published = BlockTemplateResponse {
            template_id: "aa".repeat(16),
            pow_fields_hex: "00".repeat(256),
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: "ff".repeat(32),
            height: 7,
            expires_in_seconds: EXTERNAL_MINING_TEMPLATE_TTL.as_secs(),
            n_txs: 1,
            pow_walk: false,
            tx_input_counts: vec![],
            tx_output_counts: vec![],
            coinbase_value_micro_jtm: 0,
            claimable_fees_micro_jtm: 0,
            template_seq: 42,
            parent_id: "bb".repeat(32),
            miner_address: String::new(),
            timestamp: 0,
            state: "preview".to_string(),
            ttl_remaining_ms: EXTERNAL_MINING_TEMPLATE_TTL.as_millis() as u64,
            difficulty: "1".to_string(),
        };
        let parent_id = [0xbbu8; 32];
        publish_pow_preview(&published, 7, parent_id);

        // Backdate the publication instead of sleeping: the property under test
        // is "the lifetime is recomputed", not "time passes".
        if let Ok(mut guard) = POW_PREVIEW.lock() {
            if let Some(preview) = guard.as_mut() {
                preview.published_at = Instant::now() - Duration::from_secs(40);
            }
        }

        let served = take_pow_preview(7, parent_id).expect("still inside its window");
        assert_eq!(served.template_seq, 42, "same work, same sequence");
        let left = Duration::from_millis(served.ttl_remaining_ms);
        assert!(
            left <= EXTERNAL_MINING_TEMPLATE_TTL - Duration::from_secs(39)
                && left >= EXTERNAL_MINING_TEMPLATE_TTL - Duration::from_secs(41),
            "expected about 80 s left, got {left:?}"
        );
        assert_eq!(
            served.expires_in_seconds,
            EXTERNAL_MINING_TEMPLATE_TTL.as_secs(),
            "the old constant stays for compatibility"
        );
        clear_pow_preview();
    }

    #[test]
    fn a_failed_preparation_takes_its_preview_down_with_it() {
        // Publishing happens before the proof exists. When preparation then
        // fails, the preview used to stay on offer for its whole window with an
        // id that could never be submitted — every miner working for nothing.
        let published = BlockTemplateResponse {
            template_id: "cc".repeat(16),
            pow_fields_hex: "00".repeat(256),
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: "ff".repeat(32),
            height: 9,
            expires_in_seconds: EXTERNAL_MINING_TEMPLATE_TTL.as_secs(),
            n_txs: 1,
            pow_walk: false,
            tx_input_counts: vec![],
            tx_output_counts: vec![],
            coinbase_value_micro_jtm: 0,
            claimable_fees_micro_jtm: 0,
            template_seq: 1,
            parent_id: "dd".repeat(32),
            miner_address: String::new(),
            timestamp: 0,
            state: "preview".to_string(),
            ttl_remaining_ms: 0,
            difficulty: "1".to_string(),
        };
        let parent_id = [0xddu8; 32];

        publish_pow_preview(&published, 9, parent_id);
        {
            let _guard = PreviewGuard::new(); // never disarmed: preparation failed
        }
        assert!(
            take_pow_preview(9, parent_id).is_none(),
            "a preview whose template never became ready must not stay on offer"
        );

        publish_pow_preview(&published, 9, parent_id);
        {
            let mut guard = PreviewGuard::new();
            guard.disarm(); // install_ready succeeded
        }
        assert!(
            take_pow_preview(9, parent_id).is_some(),
            "a preview backed by a ready template must survive"
        );
        clear_pow_preview();
    }

    #[test]
    fn preview_work_is_returned_only_for_the_template_that_published_it() {
        // submit_block judges a nonce against this. Handing back another
        // template's fields would validate a nonce against the wrong work.
        //
        // It also carries the height the nonce will be judged under, which is
        // the preview's own child height and not the current tip's. The two
        // differ exactly when the tip has moved under the template — and at the
        // v1.4 boundary that difference is the difference between the sponge
        // and the walk, so a miner holding a genuine nonce would be told its
        // proof of work is invalid when the truth is that its template is
        // stale.
        let fields_hex = (0..16)
            .map(|i| format!("{:02x}", i).repeat(16))
            .collect::<String>();
        let published = BlockTemplateResponse {
            template_id: "ee".repeat(16),
            pow_fields_hex: fields_hex,
            nonce_field_index: POW_NONCE_FIELD_INDEX,
            difficulty_target_hex: "ab".repeat(32),
            height: 12,
            expires_in_seconds: EXTERNAL_MINING_TEMPLATE_TTL.as_secs(),
            n_txs: 1,
            pow_walk: false,
            tx_input_counts: vec![],
            tx_output_counts: vec![],
            coinbase_value_micro_jtm: 0,
            claimable_fees_micro_jtm: 0,
            template_seq: 3,
            parent_id: String::new(),
            miner_address: String::new(),
            timestamp: 0,
            state: "preview".to_string(),
            ttl_remaining_ms: 0,
            difficulty: "1".to_string(),
        };
        publish_pow_preview(&published, 11, [0u8; 32]);

        assert!(
            pow_preview_work_for(&"ff".repeat(16)).is_none(),
            "another template's id must not be served this work"
        );
        let (fields, target, child_height) =
            pow_preview_work_for(&"ee".repeat(16)).expect("its own id resolves");
        assert_eq!(fields.len(), POW_HEADER_FIELD_COUNT);
        assert_eq!(target, [0xabu8; 32]);
        assert_eq!(
            child_height, 12,
            "the nonce is judged under the preview's own child height"
        );
        assert_eq!(
            child_height, published.height,
            "and that height is the one the template was published with"
        );
        clear_pow_preview();
    }

    #[test]
    fn template_sequences_never_repeat() {
        // Two responses carrying one sequence must describe one job; a repeat
        // would make a pool skip work it has not published.
        let first = next_template_seq();
        let second = next_template_seq();
        assert!(second > first, "the sequence must strictly increase");
    }
}
