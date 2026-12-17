// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Consensus checks shared by proof-native validation and in-memory utilities.
//!
//! Live full nodes use `validate_block_checks` as the cheap native first stage,
//! verify the block's fused recursive `HistoryStep`, then materialize and commit
//! the exact public state transition atomically. `validate_block_consensus` is
//! the sequential interpreter path for RAM tests and utilities.
//!
//! # Invariants checked here (SPEC §16)
//!
//!  ✅  Header chain (prev_hash, height, difficulty, timestamp, PoW)     [P.6]
//!  ✅  Mandatory canonical coinbase (exactly one, first, fixed bitmap)  [P.7 partial]
//!  ✅  Coinbase value ≤ block_reward(log_slots) + Σ claimable fees      [P.7 full]
//!  ✅  Per-tx: fixed canonical body and anchor structure                 [P.8]
//!  ✅  Cross-tx slot conflicts                                           [P.8]
//!  ✅  Decoder tx cap and semantic block budget                          [P.9]
//!  ✅  Sequential state transition (`validate_block_consensus` only)       [P.9]
//!
//! # Invariants checked by the production proof layer
//!
//!  ✅  Wallet authorization proof verifies for every user transaction
//!  ✅  Exact public transaction predicate verifies for every user transaction
//!  ✅  Exact authenticated state transition verifies state updates
//!  ✅  The sealed semantic header and recursive parent bind the complete step
//! Exact user epoch-anchor equality is checked by the owning chain context
//! before this state-free validation boundary.

use std::collections::BTreeSet;

use crate::block::{apply_block, validate_block_page_stream, Block, BlockPageStreamError};
use crate::block_header::BlockHeader;
use crate::consensus::{
    checks::{validate_block_slot_conflicts, validate_tx_consensus},
    emission::{coinbase_version_tag_at, max_coinbase_value_from_claimable_fee_sum},
    fees::fee_breakdown,
    header::{validate_header, validate_header_template, validate_header_timeless},
    params::{
        BLOCK_MAX_ACTIONS, BLOCK_MAX_DISTINCT_SEGMENTS, BLOCK_MAX_LIVE_INPUTS, BLOCK_MAX_TXS,
        BLOCK_MAX_USER_OUTPUTS, BLOCK_MAX_USER_PAGES, LOG_SEGMENT_SIZE,
    },
    ConsensusError,
};
use crate::state::ChainState;

/// Parameters needed for header chain validation (defined beside the rule
/// that reads them).
pub use crate::consensus::difficulty::AnchorInfo;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockResourcePreflight {
    pub user_page_count: usize,
    pub logical_tx_count: usize,
    pub live_input_count: usize,
    /// All live outputs, including coinbase.
    pub output_count: usize,
    /// Live inputs plus all live outputs, including coinbase.
    pub action_count: usize,
    pub touched_slot_count: usize,
    pub distinct_segment_count: usize,
    /// Missing digest nodes in the canonical structural multiproof frontier at
    /// this block's declared state depth.
    pub state_frontier_node_count: usize,
}

fn resource_limit(
    limit: &'static str,
    actual: usize,
    max: usize,
) -> Result<BlockResourcePreflight, ConsensusError> {
    Err(ConsensusError::BlockResourceLimitExceeded { limit, actual, max })
}

fn page_stream_consensus_error(error: BlockPageStreamError) -> ConsensusError {
    use crate::consensus::paged_spend::PagedSpendStreamError;
    match error {
        BlockPageStreamError::MissingCoinbase => ConsensusError::MissingCoinbase,
        BlockPageStreamError::CoinbaseNotFirst => ConsensusError::CoinbaseNotFirst,
        BlockPageStreamError::MultipleCoinbase => ConsensusError::MultipleCoinbase,
        BlockPageStreamError::PagedSpend(PagedSpendStreamError::BlockPageLimit {
            actual,
            capacity,
        }) => ConsensusError::BlockResourceLimitExceeded {
            limit: "user_pages",
            actual,
            max: capacity,
        },
        BlockPageStreamError::PagedSpend(PagedSpendStreamError::TooManyGroups {
            actual,
            capacity,
        }) => ConsensusError::BlockResourceLimitExceeded {
            limit: "logical_txs",
            actual,
            max: capacity,
        },
        BlockPageStreamError::PagedSpend(PagedSpendStreamError::BlockInputLimit {
            actual,
            capacity,
        }) => ConsensusError::BlockResourceLimitExceeded {
            limit: "live_inputs",
            actual,
            max: capacity,
        },
        BlockPageStreamError::PagedSpend(PagedSpendStreamError::BlockOutputLimit {
            actual,
            capacity,
        }) => ConsensusError::BlockResourceLimitExceeded {
            limit: "user_outputs",
            actual,
            max: capacity,
        },
        BlockPageStreamError::PagedSpend(
            PagedSpendStreamError::DuplicateInputSlot { .. }
            | PagedSpendStreamError::DuplicateOutputSlot { .. }
            | PagedSpendStreamError::InputOutputSlotOverlap { .. },
        ) => ConsensusError::SlotConflict,
        other => ConsensusError::InvalidPagedSpend(other.to_string()),
    }
}

/// Count and bound the complete raw block resource surface before any
/// segment-sized work, proof decode, or state clone.
///
/// The fixed arrays bound each body before allocation. Live selectors drive
/// the consensus block caps and touched-slot/segment union.
pub fn validate_block_resource_preflight(
    block: &Block,
) -> Result<BlockResourcePreflight, ConsensusError> {
    validate_block_resource_preflight_with_v1_7(
        block,
        crate::consensus::params::V1_7_ACTIVATION_HEIGHT,
    )
}

/// [`validate_block_resource_preflight`] on an injected v1.7 clock: the
/// destination section (0xC2) is absent below the height, present from it on,
/// within its own budget, outside `MAX_BLOCK_BYTES`.
pub(crate) fn validate_block_resource_preflight_with_v1_7(
    block: &Block,
    v1_7_activation: Option<u64>,
) -> Result<BlockResourcePreflight, ConsensusError> {
    if block.transactions.len() > BLOCK_MAX_TXS {
        return Err(ConsensusError::TooManyTxs);
    }
    crate::consensus::destination::check_destination_section(block, v1_7_activation)?;
    if !block.client_objects.is_empty() {
        let rules = crate::consensus::client_objects::ClientObjectRules::current();
        if !rules.active_at(block.header.height) {
            return Err(ConsensusError::ClientObject(
                crate::consensus::client_objects::ClientObjectError::ObjectsBeforeActivation,
            ));
        }
        let wire_len = block.canonical_wire_len_before_destination().map_err(|_| {
            ConsensusError::ShapeMismatch("block wire length overflows".into())
        })?;
        if wire_len > crate::consensus::wire_limits::MAX_BLOCK_BYTES {
            return resource_limit(
                "block_bytes",
                wire_len,
                crate::consensus::wire_limits::MAX_BLOCK_BYTES,
            );
        }
    }
    if !(1..=32).contains(&block.header.log_slots) {
        return Err(ConsensusError::ShapeMismatch(
            "block log_slots is outside the u32 slot domain".into(),
        ));
    }
    let slot_domain = 1u64 << block.header.log_slots;

    let stream =
        validate_block_page_stream(&block.transactions).map_err(page_stream_consensus_error)?;
    let user_page_count = usize::from(stream.page_count);
    let logical_tx_count = usize::from(stream.logical_count);
    if user_page_count > BLOCK_MAX_USER_PAGES {
        return resource_limit("user_pages", user_page_count, BLOCK_MAX_USER_PAGES);
    }

    let mut live_input_count = 0usize;
    let mut output_count = 0usize;
    let mut touched_slots = BTreeSet::new();
    let mut segments = BTreeSet::new();
    for tx in &block.transactions {
        for (_, input) in tx.body.live_inputs() {
            if u64::from(input.slot_index) >= slot_domain {
                return Err(ConsensusError::ShapeMismatch(
                    "live input slot is outside block log_slots".into(),
                ));
            }
            live_input_count += 1;
            touched_slots.insert(input.slot_index);
            segments.insert(input.slot_index >> LOG_SEGMENT_SIZE);
        }
        for (_, output) in tx.body.live_outputs() {
            if u64::from(output.slot_index) >= slot_domain {
                return Err(ConsensusError::ShapeMismatch(
                    "live output slot is outside block log_slots".into(),
                ));
            }
            output_count += 1;
            touched_slots.insert(output.slot_index);
            segments.insert(output.slot_index >> LOG_SEGMENT_SIZE);
        }
        if segments.len() > BLOCK_MAX_DISTINCT_SEGMENTS {
            return resource_limit(
                "distinct_segments",
                segments.len(),
                BLOCK_MAX_DISTINCT_SEGMENTS,
            );
        }
    }

    if live_input_count > BLOCK_MAX_LIVE_INPUTS {
        return resource_limit("live_inputs", live_input_count, BLOCK_MAX_LIVE_INPUTS);
    }
    if output_count > BLOCK_MAX_USER_OUTPUTS + 1 {
        return resource_limit("outputs", output_count, BLOCK_MAX_USER_OUTPUTS + 1);
    }
    let action_count = live_input_count + output_count;
    if action_count > BLOCK_MAX_ACTIONS {
        return resource_limit("actions", action_count, BLOCK_MAX_ACTIONS);
    }

    let touched_indices: Vec<_> = touched_slots.iter().copied().collect();
    let state_frontier_node_count = if touched_indices.is_empty() {
        0
    } else {
        crate::sparse_merkle::expected_sibling_count(&touched_indices, block.header.log_slots)
            .expect("preflight already produced sorted in-range unique slots")
    };

    Ok(BlockResourcePreflight {
        user_page_count,
        logical_tx_count,
        live_input_count,
        output_count,
        action_count,
        touched_slot_count: touched_slots.len(),
        distinct_segment_count: segments.len(),
        state_frontier_node_count,
    })
}

fn validate_fee_policy_and_claimable_fee_sum(
    block: &Block,
    parent: &BlockHeader,
) -> Result<u128, ConsensusError> {
    let stream =
        validate_block_page_stream(&block.transactions).map_err(page_stream_consensus_error)?;
    let mut claimable_fee_sum = 0u128;
    for group in stream.groups {
        let breakdown = fee_breakdown(
            u64::from(group.spend.live_inputs),
            u64::from(group.spend.live_outputs),
            parent.active_slot_count,
            parent.log_slots,
        );
        let required = breakdown.required_total;
        let actual = group.spend.fee;
        if actual < required {
            return Err(ConsensusError::BelowMinFee { required, actual });
        }
        claimable_fee_sum = claimable_fee_sum
            .checked_add(u128::from(actual.saturating_sub(breakdown.burned)))
            .ok_or_else(|| ConsensusError::ShapeMismatch("claimable fee sum overflow".into()))?;
    }
    Ok(claimable_fee_sum)
}

/// Validate the complete mandatory system-mint contract for a non-genesis block.
///
/// This is the single cheap, state-free predicate shared by every accepted
/// block entry point. Genesis is deliberately outside this contract and is
/// required to have an empty transaction list by `apply_genesis_block`.
pub fn validate_mandatory_coinbase(
    block: &Block,
    parent: &BlockHeader,
) -> Result<(), ConsensusError> {
    let expected_anchor = crate::consensus::pow::block_id(parent);
    let stream =
        validate_block_page_stream(&block.transactions).map_err(page_stream_consensus_error)?;

    let coinbase = &block.transactions[0];
    // This one shared predicate owns fee/input/output counts and canonical
    // dead-entry encoding. Keeping it here (rather than relying on the later
    // per-transaction loop) makes the complete coinbase contract one atomic
    // cheap preflight.
    jetsam_tx::validate_body_semantics_no_hash(&coinbase.body)
        .map_err(|error| ConsensusError::ShapeMismatch(format!("coinbase semantics: {error}")))?;

    if coinbase.body.epoch_anchor != expected_anchor {
        return Err(ConsensusError::BadCoinbaseAnchor);
    }
    let output = &coinbase.body.outputs[0];
    if output.owner != block.header.miner_address {
        return Err(ConsensusError::BadCoinbaseOwner);
    }

    let allocation = crate::consensus::development_allocation::development_allocation(
        block.header.height,
    )
    .map_err(|_| ConsensusError::BadDevelopmentPayout)?;

    match (allocation.payout_each, stream.has_development_payout) {
        (Some(_), false) => return Err(ConsensusError::MissingDevelopmentPayout),
        (None, true) => return Err(ConsensusError::UnexpectedDevelopmentPayout),
        (None, false) => {}
        (Some(expected_amount), true) => {
            let payout = &block.transactions[1];
            jetsam_tx::validate_body_semantics_no_hash(&payout.body).map_err(|_| {
                ConsensusError::ShapeMismatch(
                    "development payout has non-canonical body semantics".into(),
                )
            })?;
            if payout.body.epoch_anchor != expected_anchor {
                return Err(ConsensusError::BadDevelopmentPayout);
            }
            let first = &payout.body.outputs[0];
            let second = &payout.body.outputs[1];
            if first.owner != crate::consensus::development_allocation::NETWORK_FUND_ADDRESS
                || second.owner != crate::consensus::development_allocation::LAB_FUND_ADDRESS
                || first.amount != expected_amount
                || second.amount != expected_amount
            {
                return Err(ConsensusError::BadDevelopmentPayout);
            }
        }
    }

    Ok(())
}

/// Run all native consensus checks WITHOUT applying the state transition.
///
/// Use this as the first step of the full-proof-native validation path:
///   1. `validate_block_checks()` — header + tx checks (no MDBX reads)
///   2. exact block transition verification
///   3. commit the verifier-sealed slot updates and counters atomically
///
/// Note: does NOT check `state_root` (that's done by minimal proof verification).
/// Does NOT check `active_slot_count` / `alloc_counter` (done by the exact
/// transition verifier).
pub fn validate_block_checks(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    local_time: u64,
    anchor: &AnchorInfo,
) -> Result<(), ConsensusError> {
    validate_block_checks_inner(
        block,
        parent,
        prev_timestamps,
        finalized_active_counts,
        anchor,
        Some(local_time),
        true,
        0,
    )
}

/// [`validate_block_checks`] with the coinbase ceiling raised by the v1.5
/// license dividend owed to this block's miner
/// (`ClientRegistryState::license_dividend_at`): zero below the v1.5 height
/// and under the `Burn` and `Treasury` destinations, so the checks are then
/// exactly [`validate_block_checks`].
pub fn validate_block_checks_with_license_dividend(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    local_time: u64,
    anchor: &AnchorInfo,
    license_dividend: u64,
) -> Result<(), ConsensusError> {
    validate_block_checks_inner(
        block,
        parent,
        prev_timestamps,
        finalized_active_counts,
        anchor,
        Some(local_time),
        true,
        license_dividend,
    )
}

/// Run deterministic block consensus checks without local wall-clock policy.
///
/// This is the deterministic boundary for historical history proofs. Live node
/// admission must continue to use [`validate_block_checks`] so far-future
/// timestamps are filtered before relay/acceptance.
/// Run every block consensus check of a node-owned template except proof of
/// work (see `validate_header_template`).
pub fn validate_block_checks_template(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    local_time: u64,
    anchor: &AnchorInfo,
) -> Result<(), ConsensusError> {
    validate_block_checks_inner(
        block,
        parent,
        prev_timestamps,
        finalized_active_counts,
        anchor,
        Some(local_time),
        false,
        0,
    )
}

pub fn validate_block_checks_timeless(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    anchor: &AnchorInfo,
) -> Result<(), ConsensusError> {
    validate_block_checks_inner(
        block,
        parent,
        prev_timestamps,
        finalized_active_counts,
        anchor,
        None,
        true,
        0,
    )
}

fn validate_block_checks_inner(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    anchor: &AnchorInfo,
    local_time: Option<u64>,
    check_pow: bool,
    license_dividend: u64,
) -> Result<(), ConsensusError> {
    // Bound the raw semantic surface before any O(n) consensus scan.  This is
    // also the first line of defence for direct in-memory callers that did not
    // arrive through the bounded wire decoder.
    validate_block_resource_preflight(block)?;
    match (local_time, check_pow) {
        (Some(local_time), true) => validate_header(
            &block.header,
            parent,
            prev_timestamps,
            finalized_active_counts,
            local_time,
            anchor,
        )?,
        (Some(local_time), false) => validate_header_template(
            &block.header,
            parent,
            prev_timestamps,
            finalized_active_counts,
            local_time,
            anchor,
        )?,
        (None, _) => validate_header_timeless(
            &block.header,
            parent,
            prev_timestamps,
            finalized_active_counts,
            anchor,
        )?,
    }
    validate_mandatory_coinbase(block, parent)?;
    validate_block_page_stream(&block.transactions).map_err(page_stream_consensus_error)?;
    validate_block_slot_conflicts(&block.transactions)?;
    validate_tx_consensus(&block.transactions[0])?;
    let claimable_fee_sum = validate_fee_policy_and_claimable_fee_sum(block, parent)?;
    validate_coinbase_ceiling(block, claimable_fee_sum, license_dividend)
}

/// The coinbase may claim the miner subsidy, the claimable fees, and the v1.5
/// license dividend owed to this block (zero outside the `Miners` variants).
///
/// v1.7.2: from the height of a coinbase version tag on
/// ([`coinbase_version_tag_at`]), the miner output claims exactly the
/// subsidy plus claimable fees minus the tag (zero when that ceiling is
/// below the tag); the license dividend stays outside the tag, an allowance
/// the node's template never claims. Below it, the rule is unchanged.
pub(crate) fn validate_coinbase_ceiling(
    block: &Block,
    claimable_fee_sum: u128,
    license_dividend: u64,
) -> Result<(), ConsensusError> {
    if let Some(cb) = block.transactions.first() {
        if cb.body.is_coinbase {
            let cb_value = cb
                .body
                .live_outputs()
                .next()
                .expect("mandatory coinbase has output zero live")
                .1
                .amount;
            let ceiling =
                max_coinbase_value_from_claimable_fee_sum(block.header.height, claimable_fee_sum);
            let max_allowed = ceiling + u128::from(license_dividend);
            if u128::from(cb_value) > max_allowed {
                return Err(ConsensusError::InflatedCoinbase);
            }
            if let Some(tag) = coinbase_version_tag_at(block.header.height) {
                let expected = ceiling.saturating_sub(u128::from(tag));
                if u128::from(cb_value) != expected {
                    tracing::warn!(
                        height = block.header.height,
                        claimed = cb_value,
                        expected = %expected,
                        tag,
                        "block built by an outdated node version: its coinbase does not carry \
                         the version tag in force at its height; refused"
                    );
                    return Err(ConsensusError::OutdatedNodeVersion {
                        height: block.header.height,
                        tag,
                    });
                }
            }
        }
    }
    Ok(())
}

/// v1.7.4 (I1, 17/12): whether `block`'s coinbase carries the node-version tag in force at its height
/// ([`coinbase_version_tag_at`]: its miner output exactly the subsidy plus the claimable fees minus the tag), its
/// fees read against `parent` as [`validate_coinbase_ceiling`] reads them; `None` below the first tag. A bridge
/// co-signer reads it to sign only its 1.7.4 branch past R (the frozen proof program knows no tag). No rule
/// changes: the node's own check stays [`validate_coinbase_ceiling`].
pub fn coinbase_version_tag_carried(block: &Block, parent: &BlockHeader) -> Result<Option<bool>, ConsensusError> {
    let Some(tag) = coinbase_version_tag_at(block.header.height) else { return Ok(None) };
    let cb = block
        .transactions
        .first()
        .filter(|t| t.body.is_coinbase)
        .ok_or_else(|| ConsensusError::ShapeMismatch("no coinbase".into()))?;
    let value = cb
        .body
        .live_outputs()
        .next()
        .ok_or_else(|| ConsensusError::ShapeMismatch("a coinbase without its output zero".into()))?
        .1
        .amount;
    let claimable_fee_sum = validate_fee_policy_and_claimable_fee_sum(block, parent)?;
    let ceiling = max_coinbase_value_from_claimable_fee_sum(block.header.height, claimable_fee_sum);
    Ok(Some(u128::from(value) == ceiling.saturating_sub(u128::from(tag))))
}

/// Validate through the sequential interpreter and apply it to `state`.
///
/// This is not the live full-node production path. It is used by the in-memory
/// context and tests/utilities that intentionally recompute the transition
/// directly. Production validation uses:
/// `validate_block_checks` + exact transition verification + sealed commit.
///
/// On success, `state` is updated. On failure, `state` is left unchanged.
pub fn validate_block_consensus(
    block: &Block,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    finalized_active_counts: &[u64],
    local_time: u64,
    anchor: &AnchorInfo,
    state: &mut ChainState,
) -> Result<[u8; 32], ConsensusError> {
    // --- Header checks (P.6) ---
    validate_header(
        &block.header,
        parent,
        prev_timestamps,
        finalized_active_counts,
        local_time,
        anchor,
    )?;

    // --- Bounded canonical resource preflight ---
    validate_block_resource_preflight(block)?;

    validate_mandatory_coinbase(block, parent)?;
    validate_block_page_stream(&block.transactions).map_err(page_stream_consensus_error)?;

    // --- Cross-tx slot conflict check (P.8, §16 invariants 4-5) ---
    validate_block_slot_conflicts(&block.transactions)?;

    // Coinbase retains the fixed-body predicate. User pages were checked as
    // complete groups above; validating them independently would reject the
    // START/END bits and group-wide balance by construction.
    validate_tx_consensus(&block.transactions[0])?;

    let claimable_fee_sum = validate_fee_policy_and_claimable_fee_sum(block, parent)?;

    // --- Coinbase amount validation (P.7), the v1.7.2 tag included ---
    validate_coinbase_ceiling(block, claimable_fee_sum, 0)?;

    // --- Sequential state transition (apply_block handles state_root, active counts, etc.) ---
    // apply_block returns Err(BlockApplyError) on mismatch; map to ConsensusError.
    apply_block(state, block).map_err(|e| {
        use crate::block::BlockApplyError;
        match e {
            BlockApplyError::TooManyTransactions => ConsensusError::TooManyTxs,
            BlockApplyError::InvalidTxBody => {
                ConsensusError::ShapeMismatch("invalid fixed transaction body".to_string())
            }
            BlockApplyError::InvalidPagedSpend => {
                ConsensusError::InvalidPagedSpend("invalid block page stream".to_string())
            }
            BlockApplyError::HeaderStateRootMismatch => ConsensusError::BadStateRoot,
            BlockApplyError::HeaderTxRootMismatch => ConsensusError::BadTxRoot,
            _ => ConsensusError::ShapeMismatch(format!("{:?}", e)),
        }
    })?;

    Ok(block.header.state_root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::params::GENESIS_TARGET;
    use crate::consensus::pow::block_id;
    use jetsam_poseidon2b::primitives::Address;
    use jetsam_tx::{
        output_bitmap_bit, Transaction, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT,
        PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS,
    };

    fn header(height: u64) -> BlockHeader {
        BlockHeader {
            prev_block_hash: [0u8; 32],
            state_root: [0u8; 32],
            tx_root: [0u8; 32],
            timestamp: height,
            height,
            miner_address: Address([9u8; 32]),
            nonce: 0,
            difficulty_target: GENESIS_TARGET,
            log_slots: 24,
            active_slot_count: 0,
            alloc_counter: 0,
        }
    }

    fn coinbase(parent: &BlockHeader) -> Transaction {
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput {
            slot_index: 15_000_000,
            amount: 1,
            owner: Address([9u8; 32]),
        };
        Transaction::new(TxBody {
            epoch_anchor: block_id(parent),
            fee: 0,
            input_owner: Address([0u8; 32]),
            inputs: [TxInput::dummy(); TX_INPUTS],
            outputs,
            validity_bitmap: output_bitmap_bit(0),
            is_coinbase: true,
        })
    }

    fn development_payout(parent: &BlockHeader, amount: u64) -> Transaction {
        Transaction::new(TxBody {
            epoch_anchor: block_id(parent),
            fee: 0,
            input_owner: Address([0u8; 32]),
            inputs: [TxInput::dummy(); TX_INPUTS],
            outputs: [
                TxOutput {
                    slot_index: 15_000_001,
                    amount,
                    owner: crate::consensus::development_allocation::NETWORK_FUND_ADDRESS,
                },
                TxOutput {
                    slot_index: 15_000_002,
                    amount,
                    owner: crate::consensus::development_allocation::LAB_FUND_ADDRESS,
                },
            ],
            validity_bitmap: output_bitmap_bit(0) | output_bitmap_bit(1),
            is_coinbase: true,
        })
    }

    fn user(index: usize, live_inputs: usize, live_outputs: usize) -> Transaction {
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        for (i, input) in inputs.iter_mut().take(live_inputs).enumerate() {
            *input = TxInput {
                slot_index: (index * 16 + i) as u32,
                amount: 2,
                creation_id: 1,
            };
        }
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        for (i, output) in outputs.iter_mut().take(live_outputs).enumerate() {
            *output = TxOutput {
                slot_index: (8_000_000 + index * 2 + i) as u32,
                amount: 1,
                owner: Address([2u8; 32]),
            };
        }
        let input_sum = (live_inputs as u64) * 2;
        let output_sum = live_outputs as u64;
        let input_bits = if live_inputs == 0 {
            0
        } else {
            (1u16 << live_inputs) - 1
        };
        let output_bits = (0..live_outputs).fold(0u16, |bits, i| bits | output_bitmap_bit(i));
        Transaction::new(TxBody {
            epoch_anchor: [7u8; 32],
            fee: input_sum - output_sum,
            input_owner: Address([1u8; 32]),
            inputs,
            outputs,
            validity_bitmap: input_bits | output_bits | PAGED_SPEND_START_BIT | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        })
    }

    #[test]
    fn max_real_block_surface_is_exact() {
        let parent = header(0);
        let mut transactions = vec![coinbase(&parent)];
        transactions.extend((0..255).map(|i| user(i, 4, 2)));
        let block = Block {
            header: header(1),
            transactions,
            client_objects: Vec::new(),
            destination: None,
        };
        let counts = validate_block_resource_preflight(&block).unwrap();
        assert_eq!(counts.user_page_count, 255);
        assert_eq!(counts.logical_tx_count, 255);
        assert_eq!(counts.live_input_count, 1_020);
        assert_eq!(counts.output_count, 511);
        assert_eq!(counts.action_count, 1_531);
        assert_eq!(counts.touched_slot_count, 1_531);
    }

    /// The destination section of a v1.7 block, at the sizes the SPEC
    /// measured: one committee update (26 913 B), one finality update
    /// (2 090 B), the bridge account proof (3 794 B) followed by the storage
    /// proof of `genesisId` (A5-8: one storage path of the same contract,
    /// counted at a release's measured 2 914 B) and four releases of
    /// 48 + 2 914 B: 47 559 bytes of objects.
    fn largest_measured_destination_section() -> crate::consensus::destination::DestinationSection
    {
        use crate::consensus::destination::{
            DestinationObject, DestinationObjectKind, DestinationSection,
        };
        let object = |kind, len| DestinationObject {
            kind,
            payload: vec![0x5a; len],
        };
        let mut objects = vec![
            object(DestinationObjectKind::CommitteeUpdate, 26_913),
            object(DestinationObjectKind::FinalityUpdate, 2_090),
            object(DestinationObjectKind::BridgeAccountProof, 3_794 + 2_914),
        ];
        objects.extend((0..4).map(|_| object(DestinationObjectKind::VaultRelease, 48 + 2_914)));
        DestinationSection { objects }
    }

    const J: u64 = 69_120;

    #[test]
    fn destination_objects_before_v1_7_are_refused() {
        use crate::consensus::destination::{DestinationError, DestinationSection};
        let parent = header(J - 2);
        for (height, v1_7) in [(J - 1, Some(J)), (J, None), (J + 1, None)] {
            for section in [
                DestinationSection::default(),
                largest_measured_destination_section(),
            ] {
                let block = Block {
                    header: header(height),
                    transactions: vec![coinbase(&parent)],
                    client_objects: Vec::new(),
                    destination: Some(section),
                };
                assert_eq!(
                    validate_block_resource_preflight_with_v1_7(&block, v1_7),
                    Err(ConsensusError::Destination(
                        DestinationError::SectionBeforeActivation
                    )),
                    "height {height} under {v1_7:?}"
                );
            }
        }
        // The production rule reads this build's clock.
        if crate::consensus::params::V1_7_ACTIVATION_HEIGHT.is_none() {
            let block = Block {
                header: header(J),
                transactions: vec![coinbase(&parent)],
                client_objects: Vec::new(),
                destination: Some(DestinationSection::default()),
            };
            assert_eq!(
                validate_block_resource_preflight(&block),
                Err(ConsensusError::Destination(
                    DestinationError::SectionBeforeActivation
                ))
            );
        }
    }

    #[test]
    fn block_at_or_above_j_without_0xc2_is_refused() {
        use crate::consensus::destination::{DestinationError, DestinationSection};
        let parent = header(J - 1);
        for height in [J, J + 1, J + 960] {
            let mut block = Block {
                header: header(height),
                transactions: vec![coinbase(&parent)],
                client_objects: Vec::new(),
                destination: None,
            };
            assert_eq!(
                validate_block_resource_preflight_with_v1_7(&block, Some(J)),
                Err(ConsensusError::Destination(DestinationError::SectionMissing)),
                "height {height}"
            );
            // A v1.6 block's bytes at that height decode without the section,
            // and are refused for it.
            let decoded = Block::from_bytes_with_activations(&block.to_bytes(), None, Some(J))
                .expect("a v1.6 wire still decodes");
            assert_eq!(decoded.destination, None);
            assert_eq!(
                validate_block_resource_preflight_with_v1_7(&decoded, Some(J)),
                Err(ConsensusError::Destination(DestinationError::SectionMissing))
            );
            // The same block with an empty section passes this rule.
            block.destination = Some(DestinationSection::default());
            assert!(validate_block_resource_preflight_with_v1_7(&block, Some(J)).is_ok());
        }
        // Below the height, and with the clock dormant, no section is needed.
        let block = Block {
            header: header(J - 1),
            transactions: vec![coinbase(&parent)],
            client_objects: Vec::new(),
            destination: None,
        };
        assert!(validate_block_resource_preflight_with_v1_7(&block, Some(J)).is_ok());
        assert!(validate_block_resource_preflight_with_v1_7(&block, None).is_ok());
        // Under an armed clock, the production rule refuses it too.
        if let Some(v1_7) = crate::consensus::params::V1_7_ACTIVATION_HEIGHT {
            let block = Block {
                header: header(v1_7),
                transactions: vec![coinbase(&header(v1_7 - 1))],
                client_objects: Vec::new(),
                destination: None,
            };
            assert_eq!(
                validate_block_resource_preflight(&block),
                Err(ConsensusError::Destination(DestinationError::SectionMissing))
            );
        }
    }

    /// D78: the test chain's frontier through the production wire and the
    /// production rule, no clock injected. Block 8 159 is a 1.6.1 block: a
    /// destination section is trailing bytes on the wire and refused by the
    /// rule, none is needed. Blocks 8 160 and 8 161 must carry one.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    #[test]
    fn the_test_chain_frontier_is_8160_in_the_production_rule() {
        use crate::consensus::destination::{DestinationError, DestinationSection};
        let at = |height: u64, destination| Block {
            header: header(height),
            transactions: vec![coinbase(&header(height - 1))],
            client_objects: Vec::new(),
            destination,
        };
        let before = at(8_159, None);
        assert!(validate_block_resource_preflight(&before).is_ok());
        assert_eq!(Block::from_bytes(&before.to_bytes()).as_ref(), Ok(&before));
        let with_section = at(8_159, Some(DestinationSection::default()));
        assert_eq!(
            Block::from_bytes(&with_section.to_bytes()),
            Err(jetsam_tx::wire::WireError::TrailingBytes)
        );
        assert_eq!(
            validate_block_resource_preflight(&with_section),
            Err(ConsensusError::Destination(
                DestinationError::SectionBeforeActivation
            ))
        );
        for height in [8_160, 8_161] {
            assert_eq!(
                validate_block_resource_preflight(&at(height, None)),
                Err(ConsensusError::Destination(DestinationError::SectionMissing)),
                "height {height}"
            );
            let block = at(height, Some(DestinationSection::default()));
            assert_eq!(Block::from_bytes(&block.to_bytes()).as_ref(), Ok(&block));
            assert!(
                validate_block_resource_preflight(&block).is_ok(),
                "height {height}"
            );
        }
    }

    #[test]
    fn destination_section_over_budget_is_refused() {
        use crate::consensus::destination::{
            destination_section_wire_len, DestinationError, DestinationObject,
            DestinationObjectKind,
        };
        use crate::consensus::wire_limits::MAX_DESTINATION_SECTION_BYTES;
        let parent = header(J - 1);
        let mut section = largest_measured_destination_section();
        let room = MAX_DESTINATION_SECTION_BYTES - destination_section_wire_len(&section);
        // Fill the budget exactly with one more object, then go one byte over.
        section.objects.push(DestinationObject {
            kind: DestinationObjectKind::VaultRelease,
            payload: vec![1u8; room - 5],
        });
        assert_eq!(
            destination_section_wire_len(&section),
            MAX_DESTINATION_SECTION_BYTES
        );
        let mut block = Block {
            header: header(J),
            transactions: vec![coinbase(&parent)],
            client_objects: Vec::new(),
            destination: Some(section),
        };
        assert!(validate_block_resource_preflight_with_v1_7(&block, Some(J)).is_ok());
        block.destination.as_mut().unwrap().objects[7].payload.push(1);
        assert_eq!(
            validate_block_resource_preflight_with_v1_7(&block, Some(J)),
            Err(ConsensusError::Destination(DestinationError::SectionOverBudget {
                len: MAX_DESTINATION_SECTION_BYTES + 1,
                max: MAX_DESTINATION_SECTION_BYTES,
            }))
        );
        // Too many objects, each tiny, is refused as well.
        let many = crate::consensus::destination::MAX_BLOCK_DESTINATION_OBJECTS + 1;
        block.destination.as_mut().unwrap().objects = (0..many)
            .map(|_| DestinationObject {
                kind: DestinationObjectKind::VaultRelease,
                payload: vec![1u8],
            })
            .collect();
        assert!(matches!(
            validate_block_resource_preflight_with_v1_7(&block, Some(J)),
            Err(ConsensusError::Destination(
                DestinationError::TooManyObjects { .. }
            ))
        ));
    }

    /// The largest destination section the SPEC measured, with the genesis
    /// proof A5-8 adds to the account proof (47.6 kB of objects), rides on
    /// the largest v1.6 block: the section is outside `MAX_BLOCK_BYTES`,
    /// under its own budget.
    #[test]
    fn max_section_47_6_kb_is_accepted() {
        use crate::consensus::destination::destination_section_wire_len;
        use crate::consensus::wire_limits::{
            MAX_BLOCK_BYTES, MAX_DESTINATION_SECTION_BYTES, MAX_V1_7_BLOCK_BYTES,
        };
        let parent = header(J - 1);
        let mut transactions = vec![coinbase(&parent)];
        transactions.extend((0..255).map(|i| user(i, 4, 2)));
        let section = largest_measured_destination_section();
        let payload: usize = section.objects.iter().map(|o| o.payload.len()).sum();
        assert_eq!(payload, 47_559);
        let section_len = destination_section_wire_len(&section);
        assert!(section_len <= MAX_DESTINATION_SECTION_BYTES);
        let block = Block {
            header: header(J),
            transactions,
            client_objects: Vec::new(),
            destination: Some(section),
        };
        let counts = validate_block_resource_preflight_with_v1_7(&block, Some(J))
            .expect("the largest measured section is within budget");
        assert_eq!(counts.user_page_count, 255);
        let bytes = block.to_bytes();
        assert_eq!(bytes.len(), 82_905 + section_len);
        assert_eq!(block.canonical_wire_len(), Ok(bytes.len()));
        assert!(bytes.len() > MAX_BLOCK_BYTES);
        assert!(bytes.len() <= MAX_V1_7_BLOCK_BYTES);
        assert_eq!(
            Block::from_bytes_with_activations(&bytes, Some(J), Some(J)),
            Ok(block)
        );
    }

    #[test]
    fn decoder_and_live_caps_reject_overflow() {
        let parent = header(0);
        let mut transactions = vec![coinbase(&parent)];
        transactions.extend((0..256).map(|i| user(i, 1, 1)));
        let block = Block {
            header: header(1),
            transactions,
            client_objects: Vec::new(),
            destination: None,
        };
        assert_eq!(
            validate_block_resource_preflight(&block),
            Err(ConsensusError::TooManyTxs)
        );

        let mut transactions = vec![coinbase(&parent)];
        transactions.extend((0..128).map(|i| user(i, 8, 1)));
        let block = Block {
            header: header(1),
            transactions,
            client_objects: Vec::new(),
            destination: None,
        };
        assert!(matches!(
            validate_block_resource_preflight(&block),
            Err(ConsensusError::BlockResourceLimitExceeded {
                limit: "live_inputs",
                ..
            })
        ));
    }

    #[test]
    fn mandatory_coinbase_is_one_exact_fixed_body() {
        let parent = header(0);
        let mut block = Block {
            header: header(1),
            transactions: vec![coinbase(&parent)],
            client_objects: Vec::new(),
            destination: None,
        };
        assert_eq!(validate_mandatory_coinbase(&block, &parent), Ok(()));

        block.transactions[0].body.input_owner = Address([1u8; 32]);
        assert!(matches!(
            validate_mandatory_coinbase(&block, &parent),
            Err(ConsensusError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn scheduled_development_payout_is_mandatory_and_exact() {
        use crate::consensus::development_allocation::{
            development_allocation, development_share_each, DEVELOPMENT_PAYOUT_INTERVAL_90S,
        };
        use crate::consensus::emission::block_reward;

        let parent = header(DEVELOPMENT_PAYOUT_INTERVAL_90S - 1);
        let share = development_share_each(block_reward(DEVELOPMENT_PAYOUT_INTERVAL_90S)).unwrap();
        let allocation = development_allocation(DEVELOPMENT_PAYOUT_INTERVAL_90S).unwrap();
        let amount = allocation.payout_each.unwrap();
        let block = Block {
            header: header(DEVELOPMENT_PAYOUT_INTERVAL_90S),
            transactions: vec![coinbase(&parent), development_payout(&parent, amount)],
            client_objects: Vec::new(),
            destination: None,
        };
        assert_eq!(amount, share * DEVELOPMENT_PAYOUT_INTERVAL_90S);
        assert_eq!(validate_mandatory_coinbase(&block, &parent), Ok(()));

        let mut missing = block.clone();
        missing.transactions.pop();
        assert_eq!(
            validate_mandatory_coinbase(&missing, &parent),
            Err(ConsensusError::MissingDevelopmentPayout)
        );

        let mut wrong_amount = block.clone();
        wrong_amount.transactions[1].body.outputs[0].amount += 1;
        assert_eq!(
            validate_mandatory_coinbase(&wrong_amount, &parent),
            Err(ConsensusError::BadDevelopmentPayout)
        );

        let mut wrong_recipient = block.clone();
        wrong_recipient.transactions[1].body.outputs.swap(0, 1);
        assert_eq!(
            validate_mandatory_coinbase(&wrong_recipient, &parent),
            Err(ConsensusError::BadDevelopmentPayout)
        );
    }

    #[test]
    fn the_license_dividend_raises_the_coinbase_ceiling_exactly() {
        let parent = header(0);
        let mut block = Block {
            header: header(1),
            transactions: vec![coinbase(&parent)],
            client_objects: Vec::new(),
            destination: None,
        };
        let ceiling = max_coinbase_value_from_claimable_fee_sum(1, 5) as u64;
        block.transactions[0].body.outputs[0].amount = ceiling + 7;
        assert_eq!(validate_coinbase_ceiling(&block, 5, 7), Ok(()));
        assert_eq!(
            validate_coinbase_ceiling(&block, 5, 6),
            Err(ConsensusError::InflatedCoinbase)
        );
        assert_eq!(
            validate_coinbase_ceiling(&block, 5, 0),
            Err(ConsensusError::InflatedCoinbase)
        );
        block.transactions[0].body.outputs[0].amount = ceiling;
        assert_eq!(validate_coinbase_ceiling(&block, 5, 0), Ok(()));
    }

    /// v1.7.4 (I1): the tag a co-signer reads: carried with exactly the ceiling minus the tag in force, not with
    /// the previous release's tag (a 1.7.3 node's block past R), the full ceiling or one μJTM off; none below J.
    #[test]
    fn a_coinbase_carries_the_tag_in_force_or_not() {
        use crate::consensus::emission::test_tags;
        use crate::consensus::params::{V1_7_2_COINBASE_TAG_MICRO as OLD, V1_7_4_COINBASE_TAG_MICRO as TAG};
        const J: u64 = 10;
        static TABLE: [(u64, u64); 2] = [(4, OLD), (J, TAG)];
        let _armed = test_tags::install(&TABLE);
        let at = |height: u64, amount: u64| {
            let parent = header(height - 1);
            let mut block = Block {
                header: header(height),
                transactions: vec![coinbase(&parent)],
                client_objects: Vec::new(),
                destination: None,
            };
            block.transactions[0].body.outputs[0].amount = amount;
            (block, parent)
        };
        for height in [J, J + 1, 1_000] {
            let ceiling = max_coinbase_value_from_claimable_fee_sum(height, 0) as u64;
            let (b, p) = at(height, ceiling - TAG);
            assert_eq!(coinbase_version_tag_carried(&b, &p), Ok(Some(true)), "1.7.4 at {height}");
            for wrong in [ceiling - OLD, ceiling, ceiling - TAG + 1, ceiling - TAG - 1, 0] {
                let (b, p) = at(height, wrong);
                assert_eq!(coinbase_version_tag_carried(&b, &p), Ok(Some(false)), "{wrong} at {height}");
            }
        }
        let below = max_coinbase_value_from_claimable_fee_sum(3, 0) as u64;
        let (b, p) = at(3, below);
        assert_eq!(coinbase_version_tag_carried(&b, &p), Ok(None), "no tag below the first");
        let (mut b, p) = at(J, 0);
        b.transactions.clear();
        assert!(coinbase_version_tag_carried(&b, &p).is_err(), "no coinbase: no answer");
    }

    /// v1.7.2 anti-fork marker: below J the plain ceiling, byte for byte;
    /// from J on the miner output claims exactly the ceiling minus the tag.
    #[test]
    fn coinbase_version_tag_is_exact_from_j_and_absent_below() {
        use crate::consensus::emission::test_tags;
        use crate::consensus::params::{EMISSION_END_HEIGHT, V1_7_2_COINBASE_TAG_MICRO as TAG};
        const J: u64 = 10;
        static TABLE: [(u64, u64); 1] = [(J, TAG)];
        let _armed = test_tags::install(&TABLE);
        let block_at = |height: u64, amount: u64| {
            let parent = header(height - 1);
            let mut block = Block {
                header: header(height),
                transactions: vec![coinbase(&parent)],
                client_objects: Vec::new(),
                destination: None,
            };
            block.transactions[0].body.outputs[0].amount = amount;
            block
        };
        let fees = 5u128;

        let below = max_coinbase_value_from_claimable_fee_sum(J - 1, fees) as u64;
        for amount in [0, below - TAG - 1, below - TAG, below] {
            assert_eq!(validate_coinbase_ceiling(&block_at(J - 1, amount), fees, 0), Ok(()));
        }
        assert_eq!(
            validate_coinbase_ceiling(&block_at(J - 1, below + 1), fees, 0),
            Err(ConsensusError::InflatedCoinbase)
        );

        for height in [J, J + 1, 1_000] {
            let ceiling = max_coinbase_value_from_claimable_fee_sum(height, fees) as u64;
            assert_eq!(
                validate_coinbase_ceiling(&block_at(height, ceiling - TAG), fees, 0),
                Ok(())
            );
            // Full claim (an outdated node), tag - 1, tag + 1, nothing.
            for wrong in [ceiling, ceiling - TAG + 1, ceiling - TAG - 1, 0] {
                assert_eq!(
                    validate_coinbase_ceiling(&block_at(height, wrong), fees, 0),
                    Err(ConsensusError::OutdatedNodeVersion { height, tag: TAG })
                );
            }
            assert_eq!(
                validate_coinbase_ceiling(&block_at(height, ceiling + 1), fees, 0),
                Err(ConsensusError::InflatedCoinbase)
            );
            // The license dividend stays an allowance outside the tag.
            assert_eq!(
                validate_coinbase_ceiling(&block_at(height, ceiling - TAG), fees, 7),
                Ok(())
            );
            assert_eq!(
                validate_coinbase_ceiling(&block_at(height, ceiling + 7 - TAG), fees, 7),
                Err(ConsensusError::OutdatedNodeVersion { height, tag: TAG })
            );
        }

        // After the emission, a ceiling under the tag is claimed as zero.
        assert_eq!(
            validate_coinbase_ceiling(&block_at(EMISSION_END_HEIGHT, 0), 100, 0),
            Ok(())
        );
        assert_eq!(
            validate_coinbase_ceiling(&block_at(EMISSION_END_HEIGHT, 100), 100, 0),
            Err(ConsensusError::OutdatedNodeVersion {
                height: EMISSION_END_HEIGHT,
                tag: TAG
            })
        );
    }

    /// The tag concerns the miner output only: the development payout of a
    /// scheduled height keeps its exact amounts.
    #[test]
    fn coinbase_version_tag_leaves_the_development_payout_exact() {
        use crate::consensus::development_allocation::{
            development_allocation, miner_subsidy, DEVELOPMENT_PAYOUT_INTERVAL_90S as PAYOUT,
        };
        use crate::consensus::emission::test_tags;
        use crate::consensus::params::V1_7_2_COINBASE_TAG_MICRO as TAG;
        static TABLE: [(u64, u64); 1] = [(PAYOUT, TAG)];
        let _armed = test_tags::install(&TABLE);

        let parent = header(PAYOUT - 1);
        let amount = development_allocation(PAYOUT).unwrap().payout_each.unwrap();
        let mut block = Block {
            header: header(PAYOUT),
            transactions: vec![coinbase(&parent), development_payout(&parent, amount)],
            client_objects: Vec::new(),
            destination: None,
        };
        block.transactions[0].body.outputs[0].amount = miner_subsidy(PAYOUT) - TAG;
        assert_eq!(validate_mandatory_coinbase(&block, &parent), Ok(()));
        assert_eq!(validate_coinbase_ceiling(&block, 0, 0), Ok(()));

        let mut full = block.clone();
        full.transactions[0].body.outputs[0].amount = miner_subsidy(PAYOUT);
        assert_eq!(
            validate_coinbase_ceiling(&full, 0, 0),
            Err(ConsensusError::OutdatedNodeVersion { height: PAYOUT, tag: TAG })
        );
        let mut tagged_payout = block.clone();
        tagged_payout.transactions[1].body.outputs[0].amount -= TAG;
        assert_eq!(
            validate_mandatory_coinbase(&tagged_payout, &parent),
            Err(ConsensusError::BadDevelopmentPayout)
        );
    }

    #[test]
    fn client_objects_exist_only_at_v1_5_heights_and_within_the_block_cap() {
        use crate::consensus::client_objects::{
            test_rules, ClientObject, ClientObjectError, ClientObjectRules, ClientSubmission,
        };
        let parent = header(0);
        let mut block = Block {
            header: header(1),
            transactions: vec![coinbase(&parent)],
            client_objects: vec![ClientObject::Submission(ClientSubmission {
                matrix_digest: [1u8; 32],
                io_commitment: [2u8; 32],
            })],
            destination: None,
        };
        if ClientObjectRules::CONSENSUS.activation_height.is_none() {
            assert_eq!(
                validate_block_resource_preflight(&block),
                Err(ConsensusError::ClientObject(
                    ClientObjectError::ObjectsBeforeActivation
                ))
            );
        }
        let _armed = test_rules::install(ClientObjectRules {
            activation_height: Some(2),
            ..ClientObjectRules::CONSENSUS
        });
        assert_eq!(
            validate_block_resource_preflight(&block),
            Err(ConsensusError::ClientObject(
                ClientObjectError::ObjectsBeforeActivation
            ))
        );
        block.header.height = 2;
        assert!(validate_block_resource_preflight(&block).is_ok());

        // A full block leaves no room for a section.
        block
            .transactions
            .extend((0..255).map(|index| user(index, 1, 1)));
        assert!(matches!(
            validate_block_resource_preflight(&block),
            Err(ConsensusError::BlockResourceLimitExceeded {
                limit: "block_bytes",
                ..
            })
        ));
        block.client_objects.clear();
        assert!(validate_block_resource_preflight(&block).is_ok());
    }

    #[test]
    fn unscheduled_development_payout_is_rejected() {
        let parent = header(0);
        let block = Block {
            header: header(1),
            transactions: vec![coinbase(&parent), development_payout(&parent, 1)],
            client_objects: Vec::new(),
            destination: None,
        };
        assert_eq!(
            validate_mandatory_coinbase(&block, &parent),
            Err(ConsensusError::UnexpectedDevelopmentPayout)
        );
    }
}
