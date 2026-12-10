// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Block template construction for the mining pipeline .
//!
//! A `BlockTemplate` is a fully computed block ready for PoW search:
//! - Transaction set selected and conflict-resolved
//! - State applied to scratch copy → `state_root` known
//! - All semantic header fields computed except `nonce`
//!
//! The miner receives a semantic header with `nonce = 0` and searches for a
//! valid nonce under the fixed Poseidon2b PoW field schedule.
//! When found, the full node finalises the semantic header and attaches detached
//! proof/sidecar witness bytes for validation.
//!
//! # Why state_root is in the PoW input
//!
//! Including `state_root` in the PoW hash prevents external miners from changing
//! the coinbase address: a different coinbase → different post-state → different
//! `state_root` → different Poseidon2b PoW input → must redo PoW from scratch.
//! This is Jetsam's block-withholding protection.

use std::collections::{BTreeSet, HashSet};

use jetsam_poseidon2b::primitives::{Address, Digest};
use jetsam_tx::{PagedSpendFacts, Transaction};

use crate::accepted_block_bundle::AcceptedBlockBundle;
use crate::block::Block;
use crate::block_header::BlockHeader;
use crate::consensus::client_objects::TerminalClientView;
use crate::consensus::da_prune::{build_undo_log, BlockUndoLog};
use crate::consensus::pow::block_id;
use crate::state::{apply_tx_checked_deferred_root, ChainState};

// ---------------------------------------------------------------------------
// BlockTemplate
// ---------------------------------------------------------------------------

/// A fully assembled block template ready for PoW search.
///
/// All semantic header fields except `nonce` are fixed.
/// The miner iterates nonces over the fixed Poseidon2b PoW field schedule.
#[derive(Debug, Clone)]
pub struct BlockTemplate {
    /// Coinbase transaction (always first in the block).
    pub coinbase: Transaction,
    /// Mandatory batched development payout, present only on scheduled heights.
    pub development_payout: Option<Transaction>,
    /// User PagedSpend pages in canonical order (system mints excluded here).
    pub txs: Vec<Transaction>,
    /// Post-apply state root (computed from applying all txs to prev state).
    pub state_root: Digest,
    /// Merkle root of all transactions: compute_tx_root(&[coinbase] + txs).
    pub tx_root: Digest,
    /// Post-apply active slot count.
    pub active_slot_count: u64,
    /// Post-apply alloc counter.
    pub alloc_counter: u64,
    /// Current log_slots depth.
    pub log_slots: u32,
    /// Block height (parent.height + 1).
    pub height: u64,
    /// Block timestamp (wall-clock seconds at template creation).
    pub timestamp: u64,
    /// Miner's payout address (embedded in coinbase).
    pub miner_address: Address,
    /// ASERT difficulty target for this block.
    pub difficulty_target: Digest,
    /// Hash of parent block header.
    pub prev_block_hash: Digest,
}

impl BlockTemplate {
    /// Consume the template into its exact block without cloning transactions.
    pub fn into_block(self, nonce: u128) -> crate::block::Block {
        let Self {
            coinbase,
            development_payout,
            txs,
            state_root,
            tx_root,
            active_slot_count,
            alloc_counter,
            log_slots,
            height,
            timestamp,
            miner_address,
            difficulty_target,
            prev_block_hash,
        } = self;
        let mut transactions =
            Vec::with_capacity(1 + usize::from(development_payout.is_some()) + txs.len());
        transactions.push(coinbase);
        transactions.extend(development_payout);
        transactions.extend(txs);
        crate::block::Block {
            header: BlockHeader {
                prev_block_hash,
                state_root,
                tx_root,
                timestamp,
                height,
                miner_address,
                nonce,
                difficulty_target,
                log_slots,
                active_slot_count,
                alloc_counter,
            },
            transactions,
            client_objects: Vec::new(),
            // From the v1.7 height on, a block carries the destination
            // section, even empty.
            destination: crate::consensus::params::v1_7_active(height)
                .then(crate::consensus::destination::DestinationSection::default),
        }
    }

    /// Build a semantic `BlockHeader` from this template with the given nonce.
    pub fn into_header(self, nonce: u128) -> BlockHeader {
        BlockHeader {
            prev_block_hash: self.prev_block_hash,
            state_root: self.state_root,
            tx_root: self.tx_root,
            timestamp: self.timestamp,
            height: self.height,
            miner_address: self.miner_address,
            nonce,
            difficulty_target: self.difficulty_target,
            log_slots: self.log_slots,
            active_slot_count: self.active_slot_count,
            alloc_counter: self.alloc_counter,
        }
    }

    /// Build a `BlockHeader` for PoW purposes with the supplied nonce.
    /// Use `pow_header_fields(hdr)` from pow.rs to get the fixed PoW input.
    pub fn to_pow_header(&self, nonce: u128) -> BlockHeader {
        BlockHeader {
            prev_block_hash: self.prev_block_hash,
            state_root: self.state_root,
            tx_root: self.tx_root,
            timestamp: self.timestamp,
            height: self.height,
            miner_address: self.miner_address,
            nonce,
            difficulty_target: self.difficulty_target,
            log_slots: self.log_slots,
            active_slot_count: self.active_slot_count,
            alloc_counter: self.alloc_counter,
        }
    }

    /// All bodies in block order: coinbase, optional payout, then user pages.
    pub fn all_txs(&self) -> Vec<Transaction> {
        let mut all = vec![self.coinbase.clone()];
        all.extend(self.development_payout.iter().cloned());
        all.extend(self.txs.iter().cloned());
        all
    }

    /// Total tx count (coinbase + non-coinbase).
    pub fn n_txs(&self) -> usize {
        1 + usize::from(self.development_payout.is_some()) + self.txs.len()
    }
}

/// Non-serializable state handoff minted together with one canonical
/// node-owned block template.
///
/// It owns the already-computed post-state and exact parent undo rather than
/// asking the commit path to replay the public transition.  Private fields and
/// the absence of `Clone` make this a one-shot phase capability.
#[must_use = "dropping the prepared state capability cancels its local fast commit"]
pub struct PreparedBlockStateCommit {
    parent_header: BlockHeader,
    nonce_free_header: BlockHeader,
    post_state: ChainState,
    undo_log: BlockUndoLog,
}

/// One-shot commit authority after the node-owned HistoryStep prover has
/// produced the bundle for the exact prepared block.
///
/// Network and reorg acceptance never construct this type; they continue
/// through full terminal verification and state materialization.
#[must_use = "a locally proved block is not accepted until this capability is committed"]
pub struct LocallyProvedBlockCommit {
    parent_header: BlockHeader,
    block: Block,
    bundle: AcceptedBlockBundle,
    post_state: ChainState,
    undo_log: BlockUndoLog,
    /// The client lanes the terminal publishes (v1.5), read back from the
    /// terminal bytes the bundle carries: checked against the chain like a
    /// received block's.
    client_view: TerminalClientView,
}

impl PreparedBlockStateCommit {
    /// Consume the prepared phase after trusted local HistoryStep proving and
    /// bind it to the exact sealed block and complete bundle without
    /// re-verifying that just-authored proof.
    ///
    /// # Safety
    ///
    /// `history_step_terminal_bytes` must be the canonical encoding returned
    /// by the pinned HistoryStep prover after full native consensus validation
    /// for this exact `block`. Violating this precondition can authorize the
    /// local fast-commit path to persist an unverified terminal. Inbound and
    /// reorg acceptance do not use this bridge and always verify the proof.
    pub unsafe fn seal_after_trusted_history_step_proof_unchecked(
        self,
        block: Block,
        history_step_terminal_bytes: Vec<u8>,
        client_view: TerminalClientView,
    ) -> Result<LocallyProvedBlockCommit, String> {
        let mut nonce_free_header = block.header;
        nonce_free_header.nonce = 0;
        if nonce_free_header != self.nonce_free_header {
            return Err("sealed block header differs from its prepared template".to_string());
        }
        let tx_hashes = crate::block::try_compute_logical_txids(&block.transactions)
            .map_err(|error| format!("sealed block has invalid PagedSpend stream: {error}"))?;
        if tx_hashes != self.undo_log.tx_hashes {
            return Err("sealed block body differs from its prepared template".to_string());
        }
        if self.post_state.cached_state_root() != block.header.state_root
            || self.post_state.state.log_slots() as u32 != block.header.log_slots
            || self.post_state.active_slot_count != block.header.active_slot_count
            || self.post_state.alloc_counter != block.header.alloc_counter
        {
            return Err("prepared post-state differs from the sealed block header".to_string());
        }
        if self.undo_log.block_height != block.header.height {
            return Err("prepared undo does not bind the sealed block height".to_string());
        }
        let bundle =
            AcceptedBlockBundle::try_from_locally_built_block(&block, history_step_terminal_bytes)
                .map_err(|error| error.to_string())?;

        Ok(LocallyProvedBlockCommit {
            parent_header: self.parent_header,
            block,
            bundle,
            post_state: self.post_state,
            undo_log: self.undo_log,
            client_view,
        })
    }
}

impl LocallyProvedBlockCommit {
    pub const fn block(&self) -> &Block {
        &self.block
    }

    pub const fn bundle(&self) -> &AcceptedBlockBundle {
        &self.bundle
    }

    pub(crate) const fn parent_header(&self) -> &BlockHeader {
        &self.parent_header
    }

    pub(crate) fn into_commit_parts(
        self,
    ) -> (
        Block,
        AcceptedBlockBundle,
        ChainState,
        BlockUndoLog,
        TerminalClientView,
    ) {
        (
            self.block,
            self.bundle,
            self.post_state,
            self.undo_log,
            self.client_view,
        )
    }
}

// ---------------------------------------------------------------------------
// Template builder
// ---------------------------------------------------------------------------

/// Error returned by `build_block_template`.
#[derive(Debug, Clone)]
pub enum TemplateBuildError {
    /// No empty slot available for the coinbase output.
    NoCoinbaseSlot,
    /// State application failed for a transaction (conflict, out-of-range, etc.).
    StateApplyError(String),
}

#[derive(Clone, Default)]
struct TemplateResourceSelection {
    system_record_count: usize,
    system_output_count: usize,
    user_page_count: usize,
    logical_count: usize,
    live_input_count: usize,
    live_output_count: usize,
    touched_slots: HashSet<u32>,
    touched_segments: BTreeSet<u32>,
}

impl TemplateResourceSelection {
    fn with_system_outputs(system_record_count: usize, system_output_count: usize) -> Self {
        Self {
            system_record_count,
            system_output_count,
            ..Self::default()
        }
    }

    /// Return the next bounded selection, reserving possible new segments for
    /// every mandatory system output.
    fn with_group(&self, pages: &[Transaction], spend: &PagedSpendFacts) -> Option<Self> {
        let user_page_count = self.user_page_count.checked_add(pages.len())?;
        let logical_count = self.logical_count.checked_add(1)?;
        let live_input_count = self
            .live_input_count
            .checked_add(usize::from(spend.live_inputs))?;
        let live_output_count = self
            .live_output_count
            .checked_add(usize::from(spend.live_outputs))?;
        if user_page_count.checked_add(self.system_record_count)?
            > crate::consensus::params::BLOCK_MAX_USER_PAGES
            || logical_count > crate::consensus::params::BLOCK_MAX_USER_PAGES
            || live_input_count > crate::consensus::params::BLOCK_MAX_LIVE_INPUTS
            || live_output_count.checked_add(self.system_output_count)?
                > crate::consensus::params::BLOCK_MAX_USER_OUTPUTS + 1
            || live_input_count
                .checked_add(live_output_count)?
                .checked_add(self.system_output_count)?
                > crate::consensus::params::BLOCK_MAX_ACTIONS
        {
            return None;
        }

        let mut touched_slots = self.touched_slots.clone();
        let mut touched_segments = self.touched_segments.clone();
        for page in pages {
            for slot in page
                .body
                .live_inputs()
                .map(|(_, input)| input.slot_index)
                .chain(
                    page.body
                        .live_outputs()
                        .map(|(_, output)| output.slot_index),
                )
            {
                if !touched_slots.insert(slot) {
                    return None;
                }
                touched_segments.insert(slot >> crate::consensus::params::LOG_SEGMENT_SIZE);
            }
        }
        if touched_segments
            .len()
            .checked_add(self.system_output_count)?
            > crate::consensus::params::BLOCK_MAX_DISTINCT_SEGMENTS
        {
            return None;
        }

        Some(Self {
            system_record_count: self.system_record_count,
            system_output_count: self.system_output_count,
            user_page_count,
            logical_count,
            live_input_count,
            live_output_count,
            touched_slots,
            touched_segments,
        })
    }
}

/// M-1 (audit 2026-11-10): whether this builder would place the group `pages`
/// in a block that carries nothing else — the coinbase alone, its segment
/// reserved as [`TemplateResourceSelection::with_group`] reserves it in every
/// template. No node running this builder ever mines a group outside it,
/// though the consensus would accept one (256 touched segments): the mempool
/// admits only groups inside it. Node policy: block validation never calls it.
pub fn group_fits_an_empty_template(pages: &[Transaction], spend: &PagedSpendFacts) -> bool {
    TemplateResourceSelection::with_system_outputs(0, 1)
        .with_group(pages, spend)
        .is_some()
}

#[derive(Debug)]
struct CandidatePagedSpend {
    pages: Vec<Transaction>,
    spend: PagedSpendFacts,
}

/// Select one exact empty slot for the mandatory coinbase.
///
/// Loaded live segments are searched first so ordinary churn reuses holes and
/// does not grow durable state. If none has an available hole, the allocator's
/// duplicate-free segment probe skips full zones and opens one virtual-zero
/// segment. Evicted live segments remain fail-closed; the miner snapshot must
/// authenticate and hydrate one before calling the pure builder.
fn select_system_mint_slot(
    state: &ChainState,
    reuse_seed: u64,
    reserved: &HashSet<u32>,
) -> Option<u32> {
    if let Some(slot) = state
        .state
        .empty_slot_hints_in_populated_segments(reuse_seed, 1, reserved)
        .into_iter()
        .next()
    {
        return Some(slot);
    }

    let log_slots = state.state.log_slots() as u32;
    let effective_log = state.state.effective_log_segment_size();
    let segment_size = 1usize << effective_log;
    let local_mask = segment_size - 1;
    let segment_count = state.state.num_segments();
    let local_start = if log_slots <= 16 {
        crate::consensus::allocator::generate_slot_hints(state.alloc_counter, log_slots, 1)
            .first()
            .copied()
            .unwrap_or(0) as usize
    } else {
        (state.alloc_counter as usize) & local_mask
    };

    for segment_id in crate::consensus::allocator::generate_zone_segment_hints(
        state.alloc_counter,
        log_slots,
        segment_count,
    ) {
        // A non-zero evicted segment cannot be treated as empty. A resident
        // non-full segment would already have produced a reuse hint above.
        if state.state.segment_live_count(segment_id) != 0 || state.state.is_evicted(segment_id) {
            continue;
        }

        let base = (u32::from(segment_id)) << effective_log;
        // A virtual-zero segment needs only `reserved + 1` probes to prove one
        // unreserved slot exists; never scan or allocate all 65,536 columns.
        let probes = segment_size.min(reserved.len().saturating_add(1));
        for step in 0..probes {
            let slot = base | (((local_start + step) & local_mask) as u32);
            if !reserved.contains(&slot)
                && state.state.slot(slot) == crate::fri_state::SlotValue::EMPTY
            {
                return Some(slot);
            }
        }
    }
    None
}

/// Build a `BlockTemplate` from a set of candidate transactions.
///
/// Steps:
/// 1. Conflict-resolve candidate txs, then enforce full touched-slot
///    disjointness during bounded selection.
/// 2. Apply all txs to a scratch copy of `state`.
/// 3. Compute coinbase: slot from `alloc_counter + 1`, value = block_reward + fees.
/// 4. Apply coinbase to scratch state.
/// 5. Compute `state_root`, `tx_root`, `active_slot_count`, `alloc_counter`.
/// 6. Return the fully populated `BlockTemplate`.
///
/// `state` is NOT modified — all changes happen on a scratch copy.
///
/// `candidate_txs` must be pre-validated (not yet conflict-resolved).
/// Coinbase is constructed internally using `miner_address`.
///
/// A miner may search PoW over this template, but the resulting block is not
/// admissible until its exact current-height terminal has also been produced.
pub fn build_block_template(
    parent: &BlockHeader,
    state: &ChainState,
    finalized_active_counts: &[u64],
    candidate_txs: Vec<Transaction>,
    miner_address: Address,
    timestamp: u64,
    difficulty_target: Digest,
) -> Result<BlockTemplate, TemplateBuildError> {
    build_block_template_with_post_state(
        parent,
        state,
        finalized_active_counts,
        candidate_txs,
        miner_address,
        timestamp,
        difficulty_target,
    )
    .map(|(template, _)| template)
}

/// Build the canonical node-owned template together with its one-shot local
/// state-commit capability.
///
/// The returned post-state is the same scratch state used to derive the
/// header, not a second replay.  Only the local miner/RPC template pipeline
/// carries this value; inbound blocks cannot select this commit path.
pub fn build_node_owned_block_template(
    parent: &BlockHeader,
    state: &ChainState,
    finalized_active_counts: &[u64],
    candidate_txs: Vec<Transaction>,
    miner_address: Address,
    timestamp: u64,
    difficulty_target: Digest,
) -> Result<(BlockTemplate, PreparedBlockStateCommit), TemplateBuildError> {
    let (template, post_state) = build_block_template_with_post_state(
        parent,
        state,
        finalized_active_counts,
        candidate_txs,
        miner_address,
        timestamp,
        difficulty_target,
    )?;
    let nonce_free_block = template.clone().into_block(0);
    let undo_log = build_undo_log(state, &nonce_free_block).map_err(|error| {
        TemplateBuildError::StateApplyError(format!("canonical PagedSpend undo log: {error}"))
    })?;
    let prepared = PreparedBlockStateCommit {
        parent_header: *parent,
        nonce_free_header: nonce_free_block.header,
        post_state,
        undo_log,
    };
    Ok((template, prepared))
}

#[allow(clippy::too_many_arguments)]
fn build_block_template_with_post_state(
    parent: &BlockHeader,
    state: &ChainState,
    finalized_active_counts: &[u64],
    candidate_txs: Vec<Transaction>,
    miner_address: Address,
    timestamp: u64,
    difficulty_target: Digest,
) -> Result<(BlockTemplate, ChainState), TemplateBuildError> {
    use crate::consensus::development_allocation::{
        development_allocation, NETWORK_FUND_ADDRESS, LAB_FUND_ADDRESS,
    };
    use crate::consensus::expected_child_log_slots;
    use crate::consensus::fees::fee_breakdown;
    use jetsam_tx::{TxBody, TxInput, TxOutput, TX_INPUTS};

    let child_height = parent.height.checked_add(1).ok_or_else(|| {
        TemplateBuildError::StateApplyError("parent height exhausted".to_string())
    })?;

    // 1. Parse complete groups once, then sort the indivisible candidates by
    // fee and logical txid. Physical pages are never independently reordered.
    let stream =
        crate::consensus::paged_spend::validate_paged_spend_transaction_stream(&candidate_txs)
            .map_err(|error| TemplateBuildError::StateApplyError(error.to_string()))?;
    let mut source = candidate_txs.into_iter();
    let mut candidates = Vec::with_capacity(stream.groups.len());
    for group in stream.groups {
        let pages: Vec<_> = source
            .by_ref()
            .take(usize::from(group.page_count))
            .collect();
        debug_assert_eq!(pages.len(), usize::from(group.page_count));
        candidates.push(CandidatePagedSpend {
            pages,
            spend: group.spend,
        });
    }
    debug_assert!(source.next().is_none());
    candidates.sort_by(|left, right| {
        right
            .spend
            .fee
            .cmp(&left.spend.fee)
            .then_with(|| left.spend.logical_txid.0.cmp(&right.spend.logical_txid.0))
    });

    // 2. Determine expansion from the strict-majority hard-finalized window.
    //    Must match validate_block_consensus exactly so the block we produce
    //    passes consensus validation.
    let new_log_slots =
        expected_child_log_slots(parent.height, parent.log_slots, finalized_active_counts);
    let should_expand = new_log_slots != parent.log_slots;
    let allocation = development_allocation(child_height).map_err(|error| {
        TemplateBuildError::StateApplyError(format!("development allocation: {error}"))
    })?;
    let system_record_count = usize::from(allocation.payout_due);
    let system_output_count = 1 + 2 * system_record_count;

    // 3. Apply non-coinbase txs to scratch state.
    // PagedSpend authorization binds (logical_txid, owner), not the state
    // depth.  Expansion therefore keeps valid parent-mempool work: the miner
    // builds its exact-state frontier directly against the expanded domain.
    let mut selection_scratch = state.clone();
    if should_expand {
        selection_scratch.expand_one();
    }
    // Selection executes users before their fee-dependent coinbase is known.
    // Reserve every system mint's canonical creation IDs so user outputs get
    // exactly the same IDs here as in the final system -> users replay.
    selection_scratch.alloc_counter = selection_scratch
        .alloc_counter
        .checked_add(system_output_count as u64)
        .ok_or_else(|| {
            TemplateBuildError::StateApplyError(
                "alloc_counter exhausted while reserving system mint creation IDs".into(),
            )
        })?;

    let mut applied_winners: Vec<CandidatePagedSpend> = Vec::new();
    // Reserve one segment for coinbase. Typical templates place coinbase in
    // an already-populated segment, but this conservative reservation makes
    // the final 256-segment consensus bound unconditional.
    let mut resources =
        TemplateResourceSelection::with_system_outputs(system_record_count, system_output_count);
    for group in candidates {
        let Some(next_resources) = resources.with_group(&group.pages, &group.spend) else {
            continue;
        };
        let required = fee_breakdown(
            u64::from(group.spend.live_inputs),
            u64::from(group.spend.live_outputs),
            parent.active_slot_count,
            parent.log_slots,
        )
        .required_total;
        let actual = group.spend.fee;
        if actual < required {
            continue;
        }
        for page in &group.pages {
            apply_tx_checked_deferred_root(&mut selection_scratch, &page.body, None)
                .map_err(|error| TemplateBuildError::StateApplyError(format!("{error:?}")))?;
        }
        resources = next_resources;
        applied_winners.push(group);
    }
    let ordered_winners = applied_winners;

    // Selection and final replay need the same logical parent state, but never
    // at the same time.  Release the first dense scratch image before cloning
    // the final replay state; otherwise a maximal state keeps two additional
    // resident state images alive across the rest of template construction.
    drop(selection_scratch);

    // Rebuild the final scratch state in semantic block order. Selection runs
    // users first because coinbase value depends on the selected fee set, but
    // the actual block and exact action stream are system mints -> users.
    let mut scratch = state.clone();
    if should_expand {
        scratch.expand_one();
    }

    // 4. Build coinbase transaction.
    // Find an empty slot for coinbase output using the allocator.
    // Use the scratch state's actual capacity so hints are always in range.
    let (coinbase_slot, development_slots) = {
        let mut reserved: HashSet<u32> = ordered_winners
            .iter()
            .flat_map(|group| {
                group.pages.iter().flat_map(|page| {
                    page.body
                        .live_inputs()
                        .map(|(_, input)| input.slot_index)
                        .chain(
                            page.body
                                .live_outputs()
                                .map(|(_, output)| output.slot_index),
                        )
                })
            })
            .collect();
        let seed =
            scratch.alloc_counter ^ u64::from_le_bytes(parent.state_root[..8].try_into().unwrap());

        let coinbase = select_system_mint_slot(&scratch, seed, &reserved)
            .ok_or(TemplateBuildError::NoCoinbaseSlot)?;
        reserved.insert(coinbase);
        let development = if allocation.payout_due {
            let first = select_system_mint_slot(&scratch, seed, &reserved)
                .ok_or(TemplateBuildError::NoCoinbaseSlot)?;
            reserved.insert(first);
            let second = select_system_mint_slot(&scratch, seed, &reserved)
                .ok_or(TemplateBuildError::NoCoinbaseSlot)?;
            Some([first, second])
        } else {
            None
        };
        (coinbase, development)
    };

    // Sum only claimable fees. The deterministic state-growth component is burned.
    let claimable_fee_sum: u128 = ordered_winners
        .iter()
        .map(|group| {
            let burned = fee_breakdown(
                u64::from(group.spend.live_inputs),
                u64::from(group.spend.live_outputs),
                parent.active_slot_count,
                parent.log_slots,
            )
            .burned;
            u128::from(group.spend.fee.saturating_sub(burned))
        })
        .sum();
    // The mathematical ceiling may exceed the body amount lane. Claiming less
    // is canonical, so the miner selects the largest representable amount.
    // v1.7.2: from the height of a coinbase version tag on, exactly the
    // ceiling minus the tag (floored at zero), the marker of this release.
    let ceiling = u128::from(allocation.miner_subsidy) + claimable_fee_sum;
    let claim = match crate::consensus::emission::coinbase_version_tag_at(child_height) {
        Some(tag) => ceiling.saturating_sub(u128::from(tag)),
        None => ceiling,
    };
    let coinbase_value = claim.min(u128::from(u64::MAX)) as u64;

    let prev_block_hash = block_id(parent);
    let cb_body = TxBody {
        epoch_anchor: prev_block_hash,
        fee: 0,
        input_owner: Address([0u8; 32]),
        inputs: [TxInput::dummy(); TX_INPUTS],
        outputs: [
            TxOutput {
                slot_index: coinbase_slot,
                amount: coinbase_value,
                owner: miner_address,
            },
            TxOutput::dummy(),
        ],
        validity_bitmap: 1 << TX_INPUTS,
        is_coinbase: true,
    };
    let coinbase = Transaction::new(cb_body);
    let development_payout = allocation.payout_each.map(|amount| {
        let [network_slot, lab_slot] =
            development_slots.expect("scheduled payout has two selected slots");
        Transaction::new(TxBody {
            epoch_anchor: prev_block_hash,
            fee: 0,
            input_owner: Address([0u8; 32]),
            inputs: [TxInput::dummy(); TX_INPUTS],
            outputs: [
                TxOutput {
                    slot_index: network_slot,
                    amount,
                    owner: NETWORK_FUND_ADDRESS,
                },
                TxOutput {
                    slot_index: lab_slot,
                    amount,
                    owner: LAB_FUND_ADDRESS,
                },
            ],
            validity_bitmap: jetsam_tx::output_bitmap_bit(0) | jetsam_tx::output_bitmap_bit(1),
            is_coinbase: true,
        })
    });

    // Apply the complete block to scratch in its real semantic order.
    apply_tx_checked_deferred_root(&mut scratch, &coinbase.body, Some(child_height))
        .map_err(|e| TemplateBuildError::StateApplyError(format!("{:?}", e)))?;
    if let Some(payout) = &development_payout {
        apply_tx_checked_deferred_root(&mut scratch, &payout.body, Some(child_height))
            .map_err(|e| TemplateBuildError::StateApplyError(format!("{:?}", e)))?;
    }
    for group in &ordered_winners {
        for page in &group.pages {
            apply_tx_checked_deferred_root(&mut scratch, &page.body, None)
                .map_err(|e| TemplateBuildError::StateApplyError(format!("{:?}", e)))?;
        }
    }

    // 5. Compute final header fields.
    let state_root = scratch
        .try_state_root()
        .map_err(|e| TemplateBuildError::StateApplyError(format!("{e:?}")))?;
    let tx_hashes_for_root: Vec<[u8; 32]> = std::iter::once(coinbase.txid().0)
        .chain(development_payout.iter().map(|payout| payout.txid().0))
        .chain(
            ordered_winners
                .iter()
                .map(|group| group.spend.logical_txid.0),
        )
        .collect();
    let tx_root = crate::tx_tree::root_from_hashes(&tx_hashes_for_root);

    let ordered_pages = ordered_winners
        .into_iter()
        .flat_map(|group| group.pages)
        .collect();

    let template = BlockTemplate {
        coinbase,
        development_payout,
        txs: ordered_pages,
        state_root,
        tx_root,
        active_slot_count: scratch.active_slot_count,
        alloc_counter: scratch.alloc_counter,
        log_slots: new_log_slots,
        height: child_height,
        timestamp,
        miner_address,
        difficulty_target,
        prev_block_hash,
    };
    Ok((template, scratch))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::fees::required_fee_for_tx_body;
    use crate::history_step::HistoryStepTerminalMetadata;
    use jetsam_tx::{
        output_bitmap_bit, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT, PAGED_SPEND_START_BIT,
        TX_INPUTS, TX_OUTPUTS,
    };

    /// One input in segment 0 and one output in each of segments
    /// `1..=output_segments` (`slot >> LOG_SEGMENT_SIZE`), paged as the
    /// consensus requires.
    fn group_over_segments(output_segments: u32) -> Vec<jetsam_tx::TxPage> {
        let page_count = (output_segments as usize).div_ceil(TX_OUTPUTS).max(1);
        let fee = 1_000;
        let input_amount = u64::from(output_segments) + fee;
        (0..page_count)
            .map(|index| {
                let mut inputs = [TxInput::dummy(); TX_INPUTS];
                let mut bitmap = 0u16;
                if index == 0 {
                    inputs[0] = TxInput {
                        slot_index: 1,
                        amount: input_amount,
                        creation_id: 1,
                    };
                    bitmap |= 1 | PAGED_SPEND_START_BIT;
                }
                if index + 1 == page_count {
                    bitmap |= PAGED_SPEND_END_BIT;
                }
                let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
                for (offset, segment) in (1..=output_segments)
                    .skip(index * TX_OUTPUTS)
                    .take(TX_OUTPUTS)
                    .enumerate()
                {
                    outputs[offset] = TxOutput {
                        slot_index: segment << crate::consensus::params::LOG_SEGMENT_SIZE,
                        amount: 1,
                        owner: Address([0xB6; 32]),
                    };
                    bitmap |= output_bitmap_bit(offset);
                }
                jetsam_tx::TxPage::new(TxBody {
                    epoch_anchor: [1; 32],
                    fee: if index == 0 { fee } else { 0 },
                    input_owner: Address([0xA5; 32]),
                    inputs,
                    outputs,
                    validity_bitmap: bitmap,
                    is_coinbase: false,
                })
                .unwrap()
            })
            .collect()
    }

    /// M-1 (audit 2026-11-10): the bound mempool admission asks of a group is
    /// the template builder's own — every resource, the coinbase's segment
    /// reserved: 255 touched segments fit, 256 do not (consensus would accept
    /// 256, the template never offers them).
    #[test]
    fn a_group_fits_an_empty_template_up_to_the_segment_bound() {
        for (output_segments, fits) in [(254, true), (255, false)] {
            let group = group_over_segments(output_segments);
            let spend = jetsam_tx::validate_paged_spend(&group).unwrap();
            let pages: Vec<Transaction> = group
                .into_iter()
                .map(|page| Transaction::new(page.body))
                .collect();
            assert_eq!(
                group_fits_an_empty_template(&pages, &spend),
                fits,
                "{} touched segments",
                output_segments + 1
            );
            // The template builder itself agrees.
            let resources = TemplateResourceSelection::with_system_outputs(0, 1);
            assert_eq!(resources.with_group(&pages, &spend).is_some(), fits);
        }
    }

    fn parent(state: &mut ChainState) -> BlockHeader {
        BlockHeader {
            prev_block_hash: [0u8; 32],
            state_root: state.state_root(),
            tx_root: [0u8; 32],
            timestamp: 0,
            height: 0,
            miner_address: Address([0u8; 32]),
            nonce: 0,
            difficulty_target: [0xff; 32],
            log_slots: state.state.log_slots() as u32,
            active_slot_count: state.active_slot_count,
            alloc_counter: state.alloc_counter,
        }
    }

    fn user(
        input_slot: u32,
        output_slot: u32,
        amount: u64,
        owner: Address,
        parent: &BlockHeader,
    ) -> Transaction {
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        inputs[0] = TxInput {
            slot_index: input_slot,
            amount,
            creation_id: 1,
        };
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput {
            slot_index: output_slot,
            amount,
            owner,
        };
        let mut body = TxBody {
            epoch_anchor: block_id(parent),
            fee: 0,
            input_owner: owner,
            inputs,
            outputs,
            validity_bitmap: 1 | output_bitmap_bit(0) | PAGED_SPEND_START_BIT | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        };
        body.fee = required_fee_for_tx_body(&body, parent.active_slot_count, parent.log_slots);
        body.outputs[0].amount -= body.fee;
        Transaction::new(body)
    }

    /// v1.7.2: the template claims the full ceiling below J and the ceiling
    /// minus the tag from J on, development payout heights included, and the
    /// block it yields passes the coinbase predicates.
    #[test]
    fn template_claims_the_ceiling_minus_the_version_tag_from_j() {
        use crate::consensus::development_allocation::{
            miner_subsidy, DEVELOPMENT_PAYOUT_INTERVAL_90S as PAYOUT,
        };
        use crate::consensus::emission::test_tags;
        use crate::consensus::params::V1_7_2_COINBASE_TAG_MICRO as TAG;
        use crate::consensus::validation::{validate_coinbase_ceiling, validate_mandatory_coinbase};
        static TABLE: [(u64, u64); 1] = [(2, TAG)];
        let _armed = test_tags::install(&TABLE);

        for (child, tagged) in [(1, false), (2, true), (3, true), (PAYOUT, true)] {
            let mut state = ChainState::with_log_slots(8);
            let mut parent = parent(&mut state);
            parent.height = child - 1;
            let template = build_block_template(
                &parent,
                &state,
                &[0; 18],
                vec![],
                Address([9u8; 32]),
                1,
                [0xff; 32],
            )
            .unwrap();
            let expected = miner_subsidy(child) - if tagged { TAG } else { 0 };
            assert_eq!(template.coinbase.body.outputs[0].amount, expected, "{child}");
            assert_eq!(template.development_payout.is_some(), child == PAYOUT);
            let block = template.into_block(0);
            assert_eq!(validate_mandatory_coinbase(&block, &parent), Ok(()));
            assert_eq!(validate_coinbase_ceiling(&block, 0, 0), Ok(()));
        }
    }

    #[test]
    fn template_coinbase_is_exact_and_root_uses_shared_helper() {
        let mut state = ChainState::with_log_slots(8);
        let parent = parent(&mut state);
        let template = build_block_template(
            &parent,
            &state,
            &[0],
            vec![],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();
        assert!(template.coinbase.body.is_coinbase);
        assert_eq!(template.height, 1);
        assert_eq!(template.coinbase.body.validity_bitmap, output_bitmap_bit(0));
        assert_eq!(template.coinbase.body.input_owner, Address([0u8; 32]));
        assert_eq!(
            template.tx_root,
            crate::block::compute_tx_root(&template.all_txs())
        );
    }

    #[test]
    fn due_template_builds_the_mandatory_two_recipient_payout() {
        use crate::consensus::development_allocation::{
            development_share_each, miner_subsidy, NETWORK_FUND_ADDRESS, LAB_FUND_ADDRESS,
            DEVELOPMENT_PAYOUT_INTERVAL_90S,
        };
        use crate::consensus::emission::block_reward;

        let mut state = ChainState::with_log_slots(8);
        let mut parent = parent(&mut state);
        parent.height = DEVELOPMENT_PAYOUT_INTERVAL_90S - 1;
        let share = development_share_each(block_reward(DEVELOPMENT_PAYOUT_INTERVAL_90S)).unwrap();

        let template = build_block_template(
            &parent,
            &state,
            &[0; 18],
            vec![],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();
        let payout = template
            .development_payout
            .as_ref()
            .expect("daily payout is mandatory");
        assert_eq!(payout.body.outputs[0].owner, NETWORK_FUND_ADDRESS);
        assert_eq!(payout.body.outputs[1].owner, LAB_FUND_ADDRESS);
        assert_eq!(
            payout.body.outputs[0].amount,
            share * DEVELOPMENT_PAYOUT_INTERVAL_90S
        );
        assert_eq!(
            payout.body.outputs[1].amount,
            share * DEVELOPMENT_PAYOUT_INTERVAL_90S
        );
        assert_eq!(
            template.coinbase.body.outputs[0].amount,
            miner_subsidy(DEVELOPMENT_PAYOUT_INTERVAL_90S)
        );
        assert_eq!(template.active_slot_count, 3);
        assert_eq!(template.alloc_counter, 3);

        let block = template.into_block(0);
        assert_eq!(
            crate::consensus::validation::validate_mandatory_coinbase(&block, &parent),
            Ok(())
        );
        assert_eq!(
            block.header.tx_root,
            crate::block::compute_tx_root(&block.transactions)
        );
    }

    #[test]
    fn scheduled_payout_and_state_expansion_use_the_child_reward_tier() {
        use crate::consensus::development_allocation::{
            development_share_each, miner_subsidy, DEVELOPMENT_PAYOUT_INTERVAL_90S,
        };
        use crate::consensus::emission::block_reward;

        // 5,760 is simultaneously the first payout height and an exact
        // 144-block transaction-epoch boundary. The system mint still anchors
        // directly to the selected parent, while its current share uses the
        // newly expanded child depth.
        let mut state = ChainState::with_log_slots(24);
        let mut parent = parent(&mut state);
        parent.height = DEVELOPMENT_PAYOUT_INTERVAL_90S - 1;
        let new_share = development_share_each(block_reward(25)).unwrap();
        let expansion_threshold = (1u64 << 24) * 3 / 4;

        let template = build_block_template(
            &parent,
            &state,
            &[expansion_threshold; 18],
            vec![],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();

        assert_eq!(template.log_slots, 25);
        assert_eq!(
            template.coinbase.body.outputs[0].amount,
            miner_subsidy(DEVELOPMENT_PAYOUT_INTERVAL_90S)
        );
        let payout = template
            .development_payout
            .as_ref()
            .expect("payout remains mandatory on an expansion block");
        let expected_each = new_share * DEVELOPMENT_PAYOUT_INTERVAL_90S;
        assert_eq!(payout.body.outputs[0].amount, expected_each);
        assert_eq!(payout.body.outputs[1].amount, expected_each);
        assert_eq!(payout.body.epoch_anchor, block_id(&parent));

        let block = template.into_block(0);
        assert_eq!(
            crate::consensus::validation::validate_mandatory_coinbase(&block, &parent),
            Ok(())
        );
    }

    #[test]
    fn payout_and_user_keep_distinct_anchors_at_epoch_boundary() {
        use crate::consensus::development_allocation::DEVELOPMENT_PAYOUT_INTERVAL_90S;
        use crate::consensus::validate_block_epoch_anchors;
        use crate::fri_state::SlotValue;

        assert!(DEVELOPMENT_PAYOUT_INTERVAL_90S
            .is_multiple_of(crate::consensus::params::TX_EPOCH_BLOCKS));
        let owner = Address([4u8; 32]);
        let mut state = ChainState::with_log_slots(8);
        state
            .state
            .set_slot(
                7,
                SlotValue::with_owner_fields(1_000_000, 1, owner.as_fields()),
            )
            .unwrap();
        state.active_slot_count = 1;
        state.alloc_counter = 1;
        state.circulating_supply_micro_jtm = 1_000_000;
        let mut parent = parent(&mut state);
        parent.height = DEVELOPMENT_PAYOUT_INTERVAL_90S - 1;

        // Boundary block 5,760 still consumes the previous 144-block user
        // anchor, while both system mints bind the immediate parent.
        let user_epoch_anchor = [0x44u8; 32];
        let mut candidate = user(7, 8, 1_000_000, owner, &parent);
        candidate.body.epoch_anchor = user_epoch_anchor;
        let template = build_block_template(
            &parent,
            &state,
            &[1; 18],
            vec![candidate],
            Address([9u8; 32]),
            2,
            [0xff; 32],
        )
        .unwrap();
        let block = template.into_block(0);
        let parent_id = block_id(&parent);

        assert_eq!(block.transactions.len(), 3);
        assert_eq!(block.transactions[0].body.epoch_anchor, parent_id);
        assert_eq!(block.transactions[1].body.epoch_anchor, parent_id);
        assert_eq!(block.transactions[2].body.epoch_anchor, user_epoch_anchor);
        assert_eq!(
            validate_block_epoch_anchors(&block, user_epoch_anchor, parent_id),
            Ok(())
        );
    }

    #[test]
    fn coinbase_segment_probe_escapes_a_full_current_zone() {
        use crate::consensus::allocator::generate_zone_segment_hints;

        let mut state = ChainState::with_log_slots(17);
        let primary = generate_zone_segment_hints(0, 17, 2)[0];
        state
            .state
            .install_evicted_exact_summary(primary, 1u32 << 16)
            .unwrap();
        state.state.finish_evicted_exact_summaries();
        state.active_slot_count = 1u64 << 16;

        let slot = select_system_mint_slot(&state, 7, &HashSet::new())
            .expect("the other production-size segment is virtual zero");
        assert_ne!((slot >> 16) as u16, primary);
        assert_eq!(state.state.slot(slot), crate::fri_state::SlotValue::EMPTY);
    }

    #[test]
    fn expansion_block_keeps_parent_mempool_and_grows_exact_domain_once() {
        use crate::fri_state::SlotValue;

        let owner = Address([4u8; 32]);
        let mut state = ChainState::with_log_slots(8);
        let occupied = (0..192u32)
            .map(|slot| {
                (
                    slot,
                    SlotValue::with_owner_fields(
                        100_000_000,
                        u64::from(slot) + 1,
                        owner.as_fields(),
                    ),
                )
            })
            .collect::<Vec<_>>();
        state.state.apply_delta_unrooted(&occupied).unwrap();
        state.active_slot_count = occupied.len() as u64;
        state.alloc_counter = occupied.len() as u64;
        state.circulating_supply_micro_jtm = occupied
            .iter()
            .map(|(_, slot)| u128::from(slot.amount()))
            .sum();
        let mut parent = parent(&mut state);
        parent.height = 35;
        let candidate = user(0, 220, 100_000_000, owner, &parent);

        let template = build_block_template(
            &parent,
            &state,
            &[192; 18],
            vec![candidate.clone()],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();

        assert_eq!(template.log_slots, 9);
        assert_eq!(template.txs.len(), 1);
        assert_eq!(template.txs[0].txid(), candidate.txid());
        assert_eq!(template.active_slot_count, 193);
        assert_eq!(template.alloc_counter, 194);
        assert!(u64::from(template.coinbase.body.outputs[0].slot_index) < (1u64 << 9));
    }

    #[test]
    fn competing_expansion_miners_include_pending_work_and_advance_once() {
        use crate::fri_state::SlotValue;

        let owner = Address([4u8; 32]);
        let mut state = ChainState::with_log_slots(8);
        let occupied = (0..192u32)
            .map(|slot| {
                (
                    slot,
                    SlotValue::with_owner_fields(
                        100_000_000,
                        u64::from(slot) + 1,
                        owner.as_fields(),
                    ),
                )
            })
            .collect::<Vec<_>>();
        state.state.apply_delta_unrooted(&occupied).unwrap();
        state.active_slot_count = occupied.len() as u64;
        state.alloc_counter = occupied.len() as u64;
        state.circulating_supply_micro_jtm = occupied
            .iter()
            .map(|(_, slot)| u128::from(slot.amount()))
            .sum();
        let mut parent = parent(&mut state);
        parent.height = 35;

        let pending = user(0, 220, 100_000_000, owner, &parent);

        let first = build_block_template(
            &parent,
            &state,
            &[192; 18],
            vec![pending.clone()],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();
        let second = build_block_template(
            &parent,
            &state,
            &[192; 18],
            vec![pending.clone()],
            Address([10u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();
        assert_eq!(first.log_slots, 9);
        assert_eq!(second.log_slots, 9);
        assert_eq!(first.txs.len(), 1);
        assert_eq!(second.txs.len(), 1);
        assert_eq!(first.txs[0].txid(), pending.txid());
        assert_eq!(second.txs[0].txid(), pending.txid());
        assert_ne!(first.state_root, second.state_root);

        let winning = crate::block::Block {
            header: first.to_pow_header(0),
            transactions: first.all_txs(),
            client_objects: Vec::new(),
            destination: None,
        };
        crate::block::apply_block(&mut state, &winning).unwrap();
        assert_eq!(state.state.log_slots(), 9);
        assert_eq!(state.active_slot_count, 193);
        assert_eq!(state.alloc_counter, 194);
        assert_eq!(state.state.slot(0), SlotValue::EMPTY);
        assert!(!state.state.slot(220).is_empty());

        // The competing block is now stale. Applying it must fail atomically:
        // the winner's tip/state stays unchanged.
        let losing = crate::block::Block {
            header: second.to_pow_header(0),
            transactions: second.all_txs(),
            client_objects: Vec::new(),
            destination: None,
        };
        let winning_root = state.cached_state_root();
        assert!(crate::block::apply_block(&mut state, &losing).is_err());
        assert_eq!(state.cached_state_root(), winning_root);
        assert_eq!(state.state.log_slots(), 9);

        // The following block remains at the expanded depth and continues
        // normally; the boundary was crossed exactly once.
        let next = build_block_template(
            &winning.header,
            &state,
            &[193; 18],
            vec![],
            Address([11u8; 32]),
            2,
            [0xff; 32],
        )
        .unwrap();
        assert_eq!(next.log_slots, 9);
        assert!(next.txs.is_empty());
        let next_block = crate::block::Block {
            header: next.to_pow_header(0),
            transactions: next.all_txs(),
            client_objects: Vec::new(),
            destination: None,
        };
        crate::block::apply_block(&mut state, &next_block).unwrap();
        assert_eq!(state.state.log_slots(), 9);
        assert_eq!(state.active_slot_count, 194);
    }

    #[test]
    fn reward_minted_at_parent_height_is_selected_for_child() {
        use crate::consensus::params::coinbase_creation_id;

        let owner = Address([1u8; 32]);
        let mut state = ChainState::with_log_slots(8);
        let mint_height = 6;
        // The accepted parent state already contains its height-6 reward.
        state
            .state
            .set_slot(
                1,
                crate::fri_state::SlotValue::with_owner_fields(
                    1_000_000,
                    coinbase_creation_id(mint_height),
                    owner.as_fields(),
                ),
            )
            .unwrap();
        state.active_slot_count = 1;
        state.alloc_counter = 1;
        state.circulating_supply_micro_jtm = 1_000_000;
        let mut parent = parent(&mut state);
        parent.height = mint_height;

        let mut spend = user(1, 3, 1_000_000, owner, &parent);
        let mut body = spend.body;
        body.inputs[0].creation_id = coinbase_creation_id(mint_height);
        spend = Transaction::new(body);

        let child = build_block_template(
            &parent,
            &state,
            &[1],
            vec![spend],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap();
        assert_eq!(child.height, mint_height + 1);
        assert_eq!(child.txs.len(), 1);
    }

    #[test]
    fn candidate_stream_rejects_same_block_slot_chains() {
        let owner = Address([1u8; 32]);
        let mut state = ChainState::with_log_slots(8);
        for slot in [1u32, 2] {
            state
                .state
                .set_slot(
                    slot,
                    crate::fri_state::SlotValue::with_owner_fields(1_000_000, 1, owner.as_fields()),
                )
                .unwrap();
        }
        state.active_slot_count = 2;
        state.alloc_counter = 1;
        state.circulating_supply_micro_jtm = 2_000_000;
        let parent = parent(&mut state);
        let a = user(1, 3, 1_000_000, owner, &parent);
        let b = user(2, 1, 1_000_000, owner, &parent);
        let error = build_block_template(
            &parent,
            &state,
            &[2],
            vec![a, b],
            Address([9u8; 32]),
            1,
            [0xff; 32],
        )
        .unwrap_err();
        assert!(matches!(error, TemplateBuildError::StateApplyError(_)));
    }

    fn node_owned_coinbase_template(
        parent: &BlockHeader,
        state: &ChainState,
    ) -> (BlockTemplate, PreparedBlockStateCommit) {
        build_node_owned_block_template(
            parent,
            state,
            &[parent.active_slot_count],
            vec![],
            Address([9u8; 32]),
            parent.timestamp + 1,
            [0xff; 32],
        )
        .unwrap()
    }

    fn structural_terminal_for_unsafe_binding_test(block: &Block) -> Vec<u8> {
        let mut terminal =
            HistoryStepTerminalMetadata::new(block.header.height, block_id(&block.header), 0)
                .unwrap()
                .encode_prefix()
                .to_vec();
        terminal.push(0xA5);
        terminal
    }

    #[test]
    fn unsafe_local_seal_still_binds_header_body_and_post_state() {
        let mut state = ChainState::with_log_slots(8);
        let parent = parent(&mut state);

        let (template, prepared) = node_owned_coinbase_template(&parent, &state);
        let mut changed_header = template.into_block(17);
        changed_header.header.miner_address = Address([0xA5; 32]);
        let terminal = structural_terminal_for_unsafe_binding_test(&changed_header);
        assert_eq!(
            // SAFETY: this deliberately malformed test input exercises only
            // the unsafe bridge's immutable template binding and is never
            // committed.
            unsafe {
                prepared.seal_after_trusted_history_step_proof_unchecked(changed_header, terminal, TerminalClientView::default())
            }
            .err(),
            Some("sealed block header differs from its prepared template".to_string())
        );

        let (template, prepared) = node_owned_coinbase_template(&parent, &state);
        let mut changed_body = template.into_block(17);
        let mut body = changed_body.transactions[0].body.clone();
        body.outputs[0].amount = body.outputs[0].amount.saturating_sub(1);
        changed_body.transactions[0] = Transaction::new(body);
        let terminal = structural_terminal_for_unsafe_binding_test(&changed_body);
        assert_eq!(
            // SAFETY: as above, no capability produced here reaches commit.
            unsafe {
                prepared.seal_after_trusted_history_step_proof_unchecked(changed_body, terminal, TerminalClientView::default())
            }
            .err(),
            Some("sealed block body differs from its prepared template".to_string())
        );
    }
}
