// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Consensus logic — pure, I/O-free validation functions.
//!
//! This module contains every consensus rule for Jetsam. All functions
//! are deterministic and produce identical results on any architecture.
//! No networking, no disk I/O, no mutable global state.
//!
//! # Modules
//!
//! - [`params`]         — All consensus constants (single source of truth).
//! - [`emission`]       — Block reward schedule (halves per state expansion).
//! - [`fees`]           — Consensus fee model and burned state-growth fee.
//! - [`difficulty`]     — ASERT difficulty adjustment (no floats).
//! - [`pow`]            — Poseidon2b PoW over semantic header fields.
//! - [`timestamps`]     — Median-time-past and future-drift rules.
//! - [`receipt`]        — JetsamReceipt generation and verification.
//! - [`header`]         — Per-block header validation rules.
//! - [`checks`]         — Slot-conflict and tx-consensus validation.
//! - [`allocator`]      — Slot hint generation (splitmix64, zone-based).
//! - [`fork_choice`]    — Cumulative-chainwork fork choice rule.
//! - [`reorg`]          — Chain reorganisation within finality window.
//! - [`template`]       — Block template assembly for the miner.
//! - [`validation`]     — Full block consensus + state application.
//! - [`ordering`]       — Canonical tx ordering policy for block assembly.
//! - [`conflict`]       — Slot-conflict resolution between competing txs.
//! - [`da_prune`]       — Undo-log build/prune for chain reorg support.
//! - [`genesis`]        — Genesis block / state root derivation.
//! - [`network`]        — Network-kind parameters and per-network constants.
//! - [`wire_limits`]    — Shared wire/memory/decode DoS caps.
//! - [`destination`]    — v1.7 destination section (0xC2) and its objects.
//! - [`vault`]          — v1.7 native gate of the bridge vault (V1-V7).
//! - [`activations`]    — The activations this build applies, as one record
//!                        (`jetsam_getActivations`, D171, D176).

pub mod activations;
pub mod checks;
pub mod conflict;
pub mod da_prune;
pub mod network;
pub mod ordering;
pub mod paged_spend;
pub mod reorg;
pub mod template;
pub mod validation;
pub mod wire_limits;

pub mod allocator;
pub mod client_objects;
pub mod destination;
pub mod guardian;
pub mod vault;
pub mod development_allocation;
pub mod difficulty;
pub mod emission;
pub mod epoch_anchor;
pub mod fees;
pub mod fork_choice;
pub mod genesis;
pub mod header;
pub mod identity;
pub mod params;
pub mod pow;
pub mod pow_walk;
pub mod receipt;
pub mod slot_expansion;
pub mod timestamps;

// Convenient re-exports.
pub use allocator::{
    deduplicate_hints, generate_slot_hints, generate_zone_segment_hints, splitmix64,
};
pub use checks::{validate_block_slot_conflicts, validate_tx_consensus};
pub use conflict::resolve_slot_conflicts;
pub use da_prune::{build_undo_log, prune_undo_logs, revert_block, BlockUndoLog};
pub use development_allocation::{
    development_allocation, development_allocation_active, development_payout_due,
    development_share_each, miner_subsidy, DevelopmentAllocation, DevelopmentAllocationError,
    DEVELOPMENT_ALLOCATION_END_HEIGHT, DEVELOPMENT_ALLOCATION_PAYOUTS,
    DEVELOPMENT_PAYOUT_INTERVAL_180S, DEVELOPMENT_PAYOUT_INTERVAL_90S,
    DEVELOPMENT_SHARE_DENOMINATOR, NETWORK_FUND_ADDRESS, LAB_FUND_ADDRESS,
};
pub use difficulty::{
    add_work, block_work, expected_target, le256_lt, next_target, target_leading_zero_bits,
    work_gt, DifficultySchedule,
};
pub use emission::{
    block_reward, max_coinbase_value, max_coinbase_value_from_claimable_fee_sum, total_fees,
};
pub use epoch_anchor::{
    checked_tx_epoch_height_decomposition, next_tx_epoch_anchor_id,
    previous_tx_epoch_anchor_height_for_child, resolve_accepted_user_epoch_anchor_ids,
    resolve_user_epoch_anchor_id, tx_epoch_anchor_height_for_child,
    tx_epoch_anchor_is_acceptable_for_child, validate_block_epoch_anchors,
    validate_block_epoch_anchors_in, AcceptedEpochAnchors, TxEpochHeightDecomposition,
    TX_EPOCH_ACCEPTED_ANCHORS,
};
pub use fees::{
    burned_fee_for_tx_body, claimable_fee_for_tx_body, fee_breakdown, fee_breakdown_for_tx_body,
    occupancy_bps, pressure_multiplier, required_fee_for_tx_body, state_growth_fee_per_slot,
    tx_live_counts, FeeBreakdown,
};
pub use fork_choice::{choose_chain_by_work, reorg_allowed, ChainChoice};
pub use genesis::{find_genesis_nonce, genesis_header, genesis_state_root, GENESIS_TIMESTAMP};
pub use header::{asert_anchor_height, is_final, validate_header};
pub use network::{NetworkConfig, NetworkKind};
pub use ordering::order_block_txs;
pub use paged_spend::{
    validate_paged_spend_transaction_stream, validate_paged_spend_transaction_stream_for_class,
    validate_paged_spend_transaction_stream_in, validate_paged_spend_tx_page_stream,
    validate_paged_spend_tx_page_stream_for_class, validate_paged_spend_tx_page_stream_in,
    BlockProofClass, PagedSpendGroupFacts, PagedSpendStreamError, PagedSpendStreamFacts,
    BLOCK_PROOF_CLASS_TIERS,
};
pub use params::*;
pub use pow::{
    block_id, poseidon_pow_digest, pow_header_fields, search_pow, validate_pow, BlockHash,
};
pub use receipt::{
    generate_receipt, tx_root, verify_against_header, verify_merkle_inclusion, JetsamReceipt,
    ReceiptVerifyResult, TxSummary,
};
pub use reorg::ReorgResult;
pub use slot_expansion::{expected_child_log_slots, finalized_expansion_window};
pub use template::{build_block_template, BlockTemplate, TemplateBuildError};
pub use timestamps::{
    median_time_past, median_u64, validate_future_drift, validate_median_time_past,
    validate_timestamp,
};
pub use validation::{
    validate_block_checks, validate_block_checks_timeless,
    validate_block_checks_with_license_dividend, validate_block_consensus,
    validate_block_resource_preflight, validate_mandatory_coinbase, AnchorInfo,
    BlockResourcePreflight,
};

/// Consensus validation errors — one variant per block invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsensusError {
    /// §16.1 — PoW hash ≥ difficulty target.
    InvalidPoW,
    /// §16.2 — `prev_block_hash` does not match canonical parent.
    BadParentHash,
    /// §16.3 — `height != parent.height + 1`.
    BadHeight,
    /// §16.4 — `difficulty_target` differs from ASERT expectation.
    BadDifficultyTarget,
    /// The header sits at a height whose block id is pinned in this binary
    /// (`params::HARD_CHECKPOINTS`), and it is not that block.
    CheckpointMismatch,
    /// §16.5 — Timestamp violates MTP or future-drift rules.
    BadTimestamp,
    /// §16.8 — Block contains more than `BLOCK_MAX_TXS` decoded transactions.
    TooManyTxs,
    /// §16.8b — Block exceeds a canonical shape or availability resource bound.
    BlockResourceLimitExceeded {
        limit: &'static str,
        actual: usize,
        max: usize,
    },
    /// §16.9 — `tx_root` does not match the computed Merkle root.
    BadTxRoot,
    /// §16.10 — Two transactions claim the same input or output slot.
    SlotConflict,
    /// User records do not form canonical complete PagedSpend groups.
    InvalidPagedSpend(String),
    /// §16.11 — user `epoch_anchor` differs from the one current epoch id.
    BadEpochAnchor,
    /// §16.14 — LogicProof verification failed.
    InvalidLogicProof { tx_index: usize },
    /// Every non-genesis block must carry its canonical coinbase at index zero.
    MissingCoinbase,
    /// A block carries more than one transaction marked as coinbase.
    MultipleCoinbase,
    /// The unique coinbase is present but is not transaction zero.
    CoinbaseNotFirst,
    /// The unique live coinbase output must pay `header.miner_address`.
    BadCoinbaseOwner,
    /// §16.15 — Coinbase value exceeds `block_reward + sum(fees)`.
    InflatedCoinbase,
    /// v1.7.2: from the height of a coinbase version tag on, the miner output
    /// must claim exactly its ceiling minus `tag`. Any other claim is a block
    /// built by an outdated node version.
    OutdatedNodeVersion { height: u64, tag: u64 },
    /// v1.7.2: a snapshot boundary at `height`, at or above a coinbase version
    /// tag whose crossing is not pinned
    /// ([`params::snapshot_boundary_crossings_pinned`]).
    UnpinnedVersionCrossing { height: u64 },
    /// Coinbase `epoch_anchor` must equal the parent block hash.
    BadCoinbaseAnchor,
    /// A scheduled development payout record is missing.
    MissingDevelopmentPayout,
    /// A development payout record appears outside its scheduled height.
    UnexpectedDevelopmentPayout,
    /// The mandatory development payout has a wrong anchor, owner, or amount.
    BadDevelopmentPayout,
    /// The block's mandatory current-height history terminal is missing, does
    /// not natively verify, or does not bind the exact candidate header.
    /// Nodes without the pinned verifier artifacts fail closed here.
    BadHistoryStepTerminal(String),
    /// P.16 — transaction fee is below the deterministic minimum fee.
    BelowMinFee { required: u64, actual: u64 },
    /// §15.3.6 — `log_slots` must expand exactly when occupancy ≥ 75 %,
    /// and must not expand when occupancy < 75 %.
    BadLogSlotsExpansion,
    /// §16.16 — `state_root` does not match post-block state.
    BadStateRoot,
    /// Generic shape / length mismatch.
    ShapeMismatch(String),
    /// v1.5: the block's client objects (registrations, submissions) break a
    /// rule of `client_objects`.
    ClientObject(client_objects::ClientObjectError),
    /// v1.7: the block's destination section (0xC2) breaks a rule of
    /// `destination`.
    Destination(destination::DestinationError),
    /// v1.7: the block breaks a destination rule against its branch's
    /// destination state (light client, vault gate, V7).
    DestinationBlock(destination::state::DestinationBlockError),
    /// v1.7 (T3.6): the guardian rules of a block.
    Guardian(guardian::GuardianError),
    /// v1.7 (T7.1): a snapshot's destination state file does not open the
    /// installed state's markers, or is missing (the sender's data).
    DestinationSnapshot(destination::state::SnapshotDestinationError),
}

impl From<destination::DestinationError> for ConsensusError {
    fn from(error: destination::DestinationError) -> Self {
        Self::Destination(error)
    }
}

impl From<client_objects::ClientObjectError> for ConsensusError {
    fn from(error: client_objects::ClientObjectError) -> Self {
        Self::ClientObject(error)
    }
}

impl std::fmt::Display for ConsensusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLogicProof { tx_index } => {
                write!(f, "InvalidLogicProof at tx_index={tx_index}")
            }
            Self::BadLogSlotsExpansion => write!(f, "BadLogSlotsExpansion"),
            Self::ShapeMismatch(msg) => write!(f, "ShapeMismatch: {msg}"),
            Self::InvalidPagedSpend(msg) => write!(f, "InvalidPagedSpend: {msg}"),
            Self::BelowMinFee { required, actual } => {
                write!(f, "BelowMinFee: required={required} actual={actual}")
            }
            Self::ClientObject(error) => write!(f, "ClientObject({error})"),
            Self::Destination(error) => write!(f, "Destination({error})"),
            Self::DestinationBlock(error) => write!(f, "DestinationBlock({error})"),
            Self::Guardian(error) => write!(f, "Guardian({error:?})"),
            Self::DestinationSnapshot(error) => write!(f, "DestinationSnapshot({error:?})"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for ConsensusError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consensus_error_display() {
        let e = ConsensusError::InvalidLogicProof { tx_index: 3 };
        assert!(e.to_string().contains("3"));
        let e2 = ConsensusError::InvalidPoW;
        assert!(e2.to_string().contains("InvalidPoW"));
    }
}
