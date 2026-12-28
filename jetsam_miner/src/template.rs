// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Block template management.
//!
//! A `BlockTemplate` is a fully computed block ready for phase-ordered proving
//! preparation and PoW:
//! - Transaction set selected, conflict-resolved, ordered
//! - State applied to scratch → `state_root` known
//! - Coinbase constructed
//! - Correct ASERT difficulty target computed
//! - All semantic header fields set except `nonce`
//!
//! ## Template refresh triggers
//!
//! 1. Heartbeat every `refresh_interval_secs` seconds (safety net)
//! 2. First `TxAdmitted` while a coinbase-only template is being mined
//! 3. New chain tip from P2P (block received or snapshot applied)

use std::collections::{HashMap, HashSet};

use jetsam_chain::block::Block;
use jetsam_chain::block_header::BlockHeader;
use jetsam_chain::consensus::difficulty::expected_target;
use jetsam_chain::consensus::params::HistoryStepPackGeneration;
use jetsam_chain::consensus::pow::block_id;
use jetsam_chain::consensus::template::BlockTemplate as ChainTemplate;
use jetsam_chain::consensus::{AcceptedEpochAnchors, AnchorInfo};
use jetsam_chain::state::ChainState;
use jetsam_chain::storage::{MdbxChainContext, MdbxContextError, MdbxStore};
use jetsam_mempool::AsyncMempool;
use jetsam_poseidon2b::primitives::Address;

use crate::cpu_budget::install_history_step_phase_cpu;

/// Why the template was refreshed (carried in `MinerEvent::TemplateRefreshed`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateRefreshTrigger {
    /// Regular heartbeat (safety net — fires every `refresh_interval_secs`).
    Heartbeat,
    /// First `TxAdmitted` event while prove was already done (Sealed state).
    /// The miner immediately rebuilds to include the new tx in the current block.
    TxAdmitted,
    /// New chain tip available: P2P block applied or state snapshot synced.
    SyncReady,
    /// Node startup — generate the very first template.
    Startup,
}

/// A `BlockTemplate` ready for nonce-independent witness preparation followed
/// by the all-core PoW phase.
///
/// Security: `state_root` is in the Poseidon2b PoW field schedule.
/// An external miner cannot change the coinbase or any other semantic field;
/// it receives the fixed PoW header and returns only a nonce.
pub struct BlockTemplate {
    /// Inner chain-level template with tx ordering and coinbase.
    pub inner: ChainTemplate,
    /// Correctly computed ASERT difficulty target for the new block.
    pub difficulty_target: [u8; 32],
    /// Miner address (coinbase recipient).
    pub miner_address: Address,
    /// Timestamp used for this template.
    pub timestamp: u64,
    /// Parent header.
    pub parent: BlockHeader,
    /// Cached WalletAuthorizationBundle bytes for each non-coinbase tx (same order as inner.txs).
    pub authorization_bytes: Vec<Option<Vec<u8>>>,
    /// Hydrated exact parent state reused directly by HistoryStep preparation.
    pub parent_state: ChainState,
    pub finalized_active_counts: Vec<u64>,
    pub previous_timestamps: Vec<u64>,
    pub asert_anchor: AnchorInfo,
    /// Canonical anchor carried by the parent terminal. This is deliberately
    /// distinct from the anchor selected for this template's child
    /// transactions at a 144-block boundary.
    pub parent_tx_epoch_anchor_header: BlockHeader,
    /// The older anchor of the parent boundary, present exactly when the
    /// generation proving this template binds two anchors.
    pub parent_previous_tx_epoch_anchor_header: Option<BlockHeader>,
    pub parent_history_step_terminal_bytes: Option<Vec<u8>>,
    /// One-shot post-state/undo capability minted by the same canonical
    /// builder that fixed `inner.state_root`.
    pub(crate) prepared_state_commit: jetsam_chain::consensus::template::PreparedBlockStateCommit,
    /// The v1.5 client slot (M3.8): the block's client objects, the client
    /// proof it carries and the registry leaves it publishes. Empty below
    /// the v1.5 height.
    pub client_slot: crate::client_slot::TemplateClientSlot,
    /// The v1.7 destination section (T2.5): the destination objects whose
    /// transactions the block carries, judged by the destination rules of
    /// its height. `None` below J.
    pub destination: Option<jetsam_chain::consensus::destination::DestinationSection>,
}

impl BlockTemplate {
    /// Build the partial header for PoW search.
    ///
    /// The miner hashes the fixed semantic header field schedule.
    pub fn header_for_pow(&self, nonce: u128) -> BlockHeader {
        self.inner.to_pow_header(nonce)
    }

    /// Assemble the final sealed block after PoW fixes its nonce.
    pub fn seal(&self, nonce: u128) -> Block {
        let header = self.inner.clone().into_header(nonce);
        let destination = jetsam_chain::consensus::params::v1_7_active(header.height)
            .then(|| self.destination.clone().unwrap_or_default());
        Block {
            header,
            transactions: self.inner.all_txs(),
            client_objects: self.client_slot.objects.clone(),
            destination,
        }
    }

    /// Number of selected physical user pages.
    pub fn n_user_txs(&self) -> usize {
        self.inner.txs.len()
    }
}

/// Immutable chain view used for template construction.
///
/// Capture this under the chain lock, then drop the lock before awaiting mempool
/// selection or doing proof/template work. Raw segment columns are deliberately
/// excluded; selected transaction segments are faulted in from the cloned MDBX
/// handle for the chosen block.
pub struct TemplateChainSnapshot {
    pub parent: BlockHeader,
    pub finalized_active_counts: Vec<u64>,
    pub prev_timestamps: Vec<u64>,
    pub anchor: AnchorInfo,
    pub state: ChainState,
    /// Anchor committed by the current parent terminal.
    pub parent_tx_epoch_anchor_header: BlockHeader,
    /// Anchor that user transactions in the next child block must bind.
    pub child_tx_epoch_anchor_header: BlockHeader,
    /// The older anchor of the parent boundary and the older anchor the
    /// child's pages may also bind; both present exactly when the child's
    /// generation binds two anchors.
    pub parent_previous_tx_epoch_anchor_header: Option<BlockHeader>,
    pub child_previous_tx_epoch_anchor_header: Option<BlockHeader>,
    pub parent_history_step_terminal_bytes: Option<Vec<u8>>,
    /// The v1.5 client registry of the parent, on its branch.
    pub client_registry: jetsam_chain::consensus::client_objects::ClientRegistryState,
    /// v1.7: the destination state the child is judged against (at J a
    /// fresh one on the parent's `alloc_counter`), `None` below J; and the
    /// keys of the L1 committees it names (D57).
    pub destination: Option<jetsam_chain::consensus::destination::state::DestinationState>,
    pub committee_keys: jetsam_chain::consensus::destination::state::CommitteeKeyCache,
    /// v1.7: the guardian state the child is judged against (at J a fresh
    /// one on the parent's `alloc_counter`), `None` below J (T3.7).
    pub guardian: Option<jetsam_chain::consensus::guardian::GuardianState>,
    store: MdbxStore,
}

/// The branch of the template's parent, for the rules of an attestation
/// (T3.7): ids and chain work of the parent and its ancestors.
impl jetsam_chain::consensus::guardian::GuardianBranch for TemplateChainSnapshot {
    fn block_id(&self, height: u64) -> Option<[u8; 32]> {
        if height > self.parent.height {
            return None;
        }
        if height == self.parent.height {
            return Some(block_id(&self.parent));
        }
        self.store
            .get_header(height)
            .ok()
            .flatten()
            .map(|header| block_id(&header))
    }

    fn chain_work(&self, height: u64) -> Option<[u8; 32]> {
        if height > self.parent.height {
            return None;
        }
        self.store.get_chain_work(height).ok().flatten()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TemplateEpochAnchorHeights {
    parent_terminal: u64,
    child_transactions: u64,
    /// The older anchor of the parent boundary, in the form of the child's
    /// generation. `None` under a generation that binds one anchor.
    parent_previous_terminal: Option<u64>,
    /// The older anchor the child's user pages may also bind. `None` under a
    /// generation that binds one anchor.
    child_previous_transactions: Option<u64>,
}

fn template_epoch_anchor_heights(parent_height: u64) -> Option<TemplateEpochAnchorHeights> {
    let child_height = parent_height.checked_add(1)?;
    template_epoch_anchor_heights_in(
        HistoryStepPackGeneration::at_height(child_height),
        parent_height,
    )
}

/// The anchor headers a template needs, under the generation proving the
/// child. The generation is the child's, for both anchors of the *parent*
/// boundary as well: the start boundary a template consumes is in the form
/// of the relation proving it, which is what the v1.3 verifier's recursion
/// root — read off headers at the block before the fork — is built from.
fn template_epoch_anchor_heights_in(
    child_generation: HistoryStepPackGeneration,
    parent_height: u64,
) -> Option<TemplateEpochAnchorHeights> {
    let child_height = parent_height.checked_add(1)?;
    let binds_two = child_generation.binds_two_epoch_anchors();
    Some(TemplateEpochAnchorHeights {
        parent_terminal: jetsam_chain::consensus::tx_epoch_anchor_height_for_child(parent_height),
        child_transactions: jetsam_chain::consensus::tx_epoch_anchor_height_for_child(child_height),
        parent_previous_terminal: binds_two.then(|| {
            jetsam_chain::consensus::previous_tx_epoch_anchor_height_for_child(parent_height)
        }),
        child_previous_transactions: binds_two.then(|| {
            jetsam_chain::consensus::previous_tx_epoch_anchor_height_for_child(child_height)
        }),
    })
}

impl TemplateChainSnapshot {
    pub fn from_context(ctx: &mut MdbxChainContext) -> Result<Self, MdbxContextError> {
        let parent = *ctx.tip_header();
        let anchor_heights = template_epoch_anchor_heights(parent.height).ok_or(
            MdbxContextError::Corrupt("tip height cannot produce a child block template"),
        )?;
        let parent_tx_epoch_anchor_header = ctx
            .get_header_from_store(anchor_heights.parent_terminal)?
            .ok_or(MdbxContextError::Corrupt(
                "parent terminal transaction epoch anchor header missing",
            ))?;
        let child_tx_epoch_anchor_header =
            if anchor_heights.child_transactions == anchor_heights.parent_terminal {
                parent_tx_epoch_anchor_header
            } else {
                ctx.get_header_from_store(anchor_heights.child_transactions)?
                    .ok_or(MdbxContextError::Corrupt(
                        "child transaction epoch anchor header missing",
                    ))?
            };
        let parent_previous_tx_epoch_anchor_header = match anchor_heights.parent_previous_terminal {
            Some(height) => Some(ctx.get_header_from_store(height)?.ok_or(
                MdbxContextError::Corrupt(
                    "parent terminal previous transaction epoch anchor header missing",
                ),
            )?),
            None => None,
        };
        let child_previous_tx_epoch_anchor_header = match anchor_heights.child_previous_transactions
        {
            Some(height) => Some(ctx.get_header_from_store(height)?.ok_or(
                MdbxContextError::Corrupt("child previous transaction epoch anchor header missing"),
            )?),
            None => None,
        };
        let parent_history_step_terminal_bytes = if parent.height == 0 {
            None
        } else {
            Some(
                ctx.store
                    .get_history_step_terminal_at(parent.height, block_id(&parent))?
                    .ok_or(MdbxContextError::Corrupt(
                        "parent HistoryStep terminal missing",
                    ))?,
            )
        };
        Ok(Self {
            parent,
            finalized_active_counts: ctx.finalized_active_counts()?,
            prev_timestamps: ctx.prev_timestamps()?,
            anchor: ctx.anchor_info()?,
            state: ctx
                .state
                .durable_metadata_clone()
                .ok_or(MdbxContextError::Corrupt(
                    "template snapshot requested outside durable state boundary",
                ))?,
            parent_tx_epoch_anchor_header,
            child_tx_epoch_anchor_header,
            parent_previous_tx_epoch_anchor_header,
            child_previous_tx_epoch_anchor_header,
            parent_history_step_terminal_bytes,
            client_registry: ctx.client_registry().clone(),
            destination: jetsam_chain::consensus::destination::state::DestinationState::for_child(
                ctx.destination_state(),
                parent.alloc_counter,
                parent.height.saturating_add(1),
                &jetsam_chain::consensus::destination::state::DestinationRules::current(),
            ),
            committee_keys: ctx.committee_keys().clone(),
            guardian: jetsam_chain::consensus::guardian::GuardianState::for_child(
                ctx.guardian_state(),
                parent.alloc_counter,
                parent.height.saturating_add(1),
                jetsam_chain::consensus::guardian::GuardianRules::current().activation_height,
            ),
            store: ctx.store.clone(),
        })
    }

    pub fn prev_state_root(&self) -> [u8; 32] {
        self.parent.state_root
    }

    fn hydrate_transaction_segments(
        &self,
        state: &mut ChainState,
        txs: &[jetsam_tx::Transaction],
    ) -> Result<(), MdbxContextError> {
        let effective_log = state.state.effective_log_segment_size();
        let mut needed = HashSet::new();
        for tx in txs {
            for (_, input) in tx.body.live_inputs() {
                needed.insert((input.slot_index >> effective_log) as u16);
            }
            for (_, output) in tx.body.live_outputs() {
                needed.insert((output.slot_index >> effective_log) as u16);
            }
        }
        self.hydrate_segments(state, needed)
    }

    /// Hydrate one evicted non-full segment so coinbase construction can reuse
    /// a durable hole without retaining the complete state in RAM.
    ///
    /// Compact live counts identify the segment without raw reads. The segment
    /// with the most holes is chosen, so one 3-MiB load is sufficient even when
    /// selected transaction outputs reserve many candidate slots. If every
    /// live segment is full, the pure template builder opens a virtual-zero
    /// allocator segment and no hydration is needed.
    fn hydrate_coinbase_reuse_segment(
        &self,
        state: &mut ChainState,
    ) -> Result<(), MdbxContextError> {
        if !state
            .state
            .empty_slot_hints_in_populated_segments(0, 1, &HashSet::new())
            .is_empty()
        {
            return Ok(());
        }

        let segment_capacity = 1u32 << state.state.effective_log_segment_size();
        let candidate = (0..state.state.num_segments())
            .map(|segment| segment as u16)
            .filter(|segment| {
                let live = state.state.segment_live_count(*segment);
                live > 0 && live < segment_capacity
            })
            .min_by_key(|segment| state.state.segment_live_count(*segment));
        match candidate {
            Some(segment) => self.hydrate_segments(state, HashSet::from([segment])),
            None => Ok(()),
        }
    }

    fn hydrate_segments(
        &self,
        state: &mut ChainState,
        needed: HashSet<u16>,
    ) -> Result<(), MdbxContextError> {
        for segment_id in needed {
            if !state.state.is_evicted(segment_id) {
                continue;
            }
            let (_, columns) =
                self.store
                    .get_segment(segment_id)?
                    .ok_or(MdbxContextError::Corrupt(
                        "template segment is missing from durable state",
                    ))?;
            state
                .restore_evicted_segment(segment_id, columns)
                .map_err(|_| {
                    MdbxContextError::Corrupt("template segment exact summary mismatch")
                })?;
        }
        Ok(())
    }
}

/// Builds `BlockTemplate` from a chain snapshot and top-fee mempool txs.
pub struct TemplateBuilder {
    pub mempool: AsyncMempool,
    /// What the node holds for v1.5 client slots (M3.8): received client
    /// proofs and held registrations, with their payments.
    pub client_source: Option<crate::client_slot::SharedMinerClientSource>,
}

impl TemplateBuilder {
    pub fn new(mempool: AsyncMempool) -> Self {
        Self {
            mempool,
            client_source: None,
        }
    }

    /// Offer the node's client objects to the templates this builder makes.
    pub fn with_client_source(
        mut self,
        client_source: Option<crate::client_slot::SharedMinerClientSource>,
    ) -> Self {
        self.client_source = client_source;
        self
    }

    /// Build a B25-default template from a pre-captured chain snapshot.
    ///
    /// Computes the difficulty target with `expected_target()`, the function
    /// the validator calls.
    pub async fn build_from_snapshot(
        &self,
        snapshot: TemplateChainSnapshot,
        miner_address: Address,
        now_unix: u64,
    ) -> Option<BlockTemplate> {
        self.build_from_snapshot_with_limit(
            snapshot,
            miner_address,
            now_unix,
            jetsam_chain::consensus::paged_spend::BlockProofClass::B25.page_capacity(),
        )
        .await
    }

    /// Build a template within one effective proof-class page budget. A
    /// mandatory development payout consumes one position; complete
    /// PagedSpend groups remain indivisible while fee-packing the remainder.
    pub async fn build_from_snapshot_with_limit(
        &self,
        snapshot: TemplateChainSnapshot,
        miner_address: Address,
        now_unix: u64,
        max_effective_pages: usize,
    ) -> Option<BlockTemplate> {
        self.build_from_snapshot_limited(snapshot, miner_address, now_unix, max_effective_pages, false)
            .await
    }

    /// A block with no user objects at all: the coinbase and the mandatory
    /// development payout only. Strips the mempool selection and every held
    /// or offered object, so nothing but the coinbase and that payout
    /// remain. The in-process miner and the external-mining path build this
    /// variant for a parent recorded for coinbase-only service; the next
    /// block, on a new parent, carries a full selection again, built from
    /// the mempool.
    pub async fn build_coinbase_only_from_snapshot(
        &self,
        snapshot: TemplateChainSnapshot,
        miner_address: Address,
        now_unix: u64,
    ) -> Option<BlockTemplate> {
        self.build_from_snapshot_limited(
            snapshot,
            miner_address,
            now_unix,
            jetsam_chain::consensus::paged_spend::BlockProofClass::B25.page_capacity(),
            true,
        )
        .await
    }

    async fn build_from_snapshot_limited(
        &self,
        snapshot: TemplateChainSnapshot,
        miner_address: Address,
        now_unix: u64,
        max_effective_pages: usize,
        coinbase_only: bool,
    ) -> Option<BlockTemplate> {
        let parent = snapshot.parent;
        if !mining_launch_is_open(&parent, now_unix) {
            return None;
        }
        let finalized_active_counts = &snapshot.finalized_active_counts;
        let prev_timestamps = &snapshot.prev_timestamps;

        // Compute the minimum valid timestamp for the new block:
        //   timestamp MUST be strictly greater than MTP (median of last 11 blocks),
        //   and from v1.6 no more than 600 s below the parent's
        //   (`header::lowest_admitted_timestamp`, the validator's own bound).
        // This prevents BadTimestamp when blocks are found faster than 1 second
        // (genesis target is trivial; multiple blocks per second are possible).
        let timestamp = template_timestamp(
            now_unix,
            &parent,
            prev_timestamps,
            jetsam_chain::consensus::params::V1_6_ACTIVATION_HEIGHT,
        );

        // Compute the correct ASERT target for the new block.
        // MUST match what validate_header computes; wrong target = block rejected.
        //
        // JETSAM CHANGE (vs upstream Parano1d): ASERT is fed `parent.timestamp`,
        // not this block's `timestamp`. See the matching comment in
        // jetsam_chain::consensus::header::validate_header_inner. The two sites
        // MUST stay identical: a mismatch produces templates whose target the
        // network rejects.
        //
        // JETSAM CHANGE (v1.4, v1.5): the first block of each new regime carries a
        // constant target, and ASERT is bounded by height (180-second blocks from
        // the v1.5 height). `expected_target` is the very function
        // `validate_header_inner` calls, so the template and the validator can no
        // longer disagree — a template that computed plain ASERT here was rejected
        // at the activation height and stalled the chain at `activation - 1`.
        let anchor = &snapshot.anchor;
        let child_height = parent.height + 1;
        let difficulty_target = expected_target(anchor, child_height, parent.timestamp);

        // Select top txs from mempool (coinbase is added separately by the chain template).
        let max_user_pages = user_page_limit_for_child(parent.height, max_effective_pages)?;
        // The child's generation decides which anchors its pages may bind:
        // the one current anchor at launch, the current or the previous one
        // from v1.3. The pair is only consulted through the generation.
        let child_generation = HistoryStepPackGeneration::at_height(parent.height + 1);
        let user_epoch_anchor = block_id(&snapshot.child_tx_epoch_anchor_header);
        let user_epoch_anchors = AcceptedEpochAnchors {
            current: user_epoch_anchor,
            previous: snapshot
                .child_previous_tx_epoch_anchor_header
                .as_ref()
                .map(block_id)
                .unwrap_or(user_epoch_anchor),
        };
        // v1.5 client slot (M3.8): the paying transactions of the client
        // objects this node holds are offered to the same fee selection. They
        // take their page budget first; mempool groups touching their slots
        // are left out (a conflicting apply would abort the whole template).
        let client_rules = self.mempool.client_object_rules();
        // A pool whose view has not reached this parent yet still holds what
        // it admitted for an earlier next block: the child's own rule is
        // applied to it before anything is selected (review B1).
        if client_rules.active_at(child_height) {
            self.mempool.evict_unminable_at(child_height).await;
        }
        // The child's rules: from the return-over-Base height on, its anchor
        // and bridge.
        let destination_rules = child_destination_rules(
            jetsam_chain::consensus::destination::state::DestinationRules::current(),
            child_height,
        );
        let mut offered = crate::client_slot::OfferedClientObjects::default();
        let mut held_payments: Vec<jetsam_tx::PagedSpendIntent> = Vec::new();
        // v1.6: the slot carries a batch, never a v1.5 client.
        let batch_rules = jetsam_chain::consensus::client_objects::ClientBatchRules::current();
        let carries_batch_slot = batch_rules.active_at(child_height);
        let mut offered_batch: Option<crate::client_slot::MinerBatch> = None;
        if client_rules.active_at(child_height) {
            if let Some(source) = &self.client_source {
                let anchor_ok =
                    |anchor: &[u8; 32]| user_epoch_anchors.accepts(*anchor, child_generation);
                if carries_batch_slot {
                    if let Some(batch) = source.best_batch(
                        &parent,
                        snapshot.parent_history_step_terminal_bytes.as_deref(),
                        &snapshot.client_registry,
                        &anchor_ok,
                    ).filter(|batch| {
                        // v1.7.2 R: a batch whose payment the block rule
                        // refuses (a `JTMBGC01`) is forgotten, never offered.
                        let minable = minable_held_payment(
                            &batch.payment.pages,
                            child_height,
                            &destination_rules,
                        );
                        if !minable {
                            source.forget_batch(&batch.submission);
                        }
                        minable
                    }) {
                        offered.objects.push(
                            jetsam_chain::consensus::client_objects::ClientObject::BatchSubmission(
                                batch.submission,
                            ),
                        );
                        held_payments.push(batch.payment.clone());
                        offered_batch = Some(batch);
                    }
                }
                if let Some(candidate) = source.best_candidate(
                    &parent,
                    &snapshot.client_registry,
                    &client_rules,
                    &anchor_ok,
                ).filter(|_| !carries_batch_slot)
                .filter(|candidate| {
                    minable_held_payment(&candidate.payment.pages, child_height, &destination_rules)
                }) {
                    offered.objects.push(
                        jetsam_chain::consensus::client_objects::ClientObject::Submission(
                            candidate.submission,
                        ),
                    );
                    offered.candidate =
                        Some((candidate.submission, std::sync::Arc::clone(&candidate.payload)));
                    held_payments.push(candidate.payment);
                }
                for (registration, payment) in offered_registrations(
                    source
                        .held_registrations(&snapshot.client_registry)
                        .into_iter()
                        .filter(|(_, payment)| {
                            minable_held_payment(&payment.pages, child_height, &destination_rules)
                        })
                        .collect(),
                    snapshot.client_registry.len(),
                    &client_rules,
                    &batch_rules,
                    child_height,
                    offered_batch.is_some(),
                    &anchor_ok,
                ) {
                    offered.objects.push(
                        jetsam_chain::consensus::client_objects::ClientObject::Registration(
                            registration,
                        ),
                    );
                    held_payments.push(payment);
                }
            }
        }
        // v1.7 destination slot (T2.5): what the branch can use of the
        // destination intents the pool holds, their transactions offered
        // beside the client payments.
        let offer = match &snapshot.destination {
            Some(state) if destination_rules.active_at(child_height) => {
                let (updates, releases) = self.mempool.destination_candidates().await;
                let (contradictions, revocation) = self.mempool.fast_candidates().await;
                let game_code = self.mempool.game_code_candidate().await;
                let anchor_ok =
                    |anchor: &[u8; 32]| user_epoch_anchors.accepts(*anchor, child_generation);
                let offer = crate::destination_slot::plan_destination_offer_with(
                    state,
                    &destination_rules,
                    child_height,
                    updates,
                    releases,
                    contradictions,
                    revocation,
                    &anchor_ok,
                    0,
                );
                // v1.7.2 R: a game code the branch can learn, alone on the
                // Base side (dormant below v1.7.2's pins).
                crate::destination_slot::with_game_code(
                    offer,
                    state,
                    &destination_rules,
                    child_height,
                    game_code,
                    &anchor_ok,
                    0,
                )
            }
            _ => crate::destination_slot::DestinationOffer::default(),
        };
        // RC-4: a release offered whose payment binds an anchor this block
        // refuses (it waited for the window longer than an anchor lives) is
        // bound to this block's anchor with the vault's published secret.
        let offer = crate::destination_slot::with_releases_anchored(
            offer,
            user_epoch_anchor,
            &|anchor: &[u8; 32]| user_epoch_anchors.accepts(*anchor, child_generation),
        );
        // v1.7 guardian slot (T3.7): the minable held guardian payments the
        // pool has, forgetting those the block rule refuses (a `JTMBGC01`). The
        // planner itself is given to the source-commitment filter below; the
        // fetch stays here because it is async.
        let guardian_rules = jetsam_chain::consensus::guardian::GuardianRules::current();
        let guardian_candidates = match &snapshot.guardian {
            Some(_) => {
                let (candidates, refused): (Vec<_>, Vec<_>) =
                    self.mempool.guardian_candidates().await.into_iter().partition(|held| {
                        minable_held_payment(
                            &held.intent.payment.pages,
                            child_height,
                            &destination_rules,
                        )
                    });
                if !refused.is_empty() {
                    self.mempool
                        .forget_guardian(&refused.iter().map(|held| held.seq).collect::<Vec<_>>())
                        .await;
                }
                candidates
            }
            None => Vec::new(),
        };
        let anchor_ok = |anchor: &[u8; 32]| user_epoch_anchors.accepts(*anchor, child_generation);
        // One authorization per source commitment across the template's
        // sections: the offer, then the guardian offer the planner places over
        // what the offer leaves, then the held client payments. The guardian
        // objects follow the destination objects in the order of T1.1 §10
        // within the section's objects and bytes; the kept caps seed the fee
        // selection below.
        let (offer, guardian_offer, held_payments, seen_source_commitment_caps) =
            filter_special_source_commitments(
                offer,
                guardian_candidates,
                held_payments,
                |offer, candidates| match &snapshot.guardian {
                    Some(state) => crate::guardian_slot::plan_guardian_offer(
                        state,
                        &guardian_rules,
                        child_height,
                        &snapshot,
                        candidates,
                        &anchor_ok,
                        &offer.section_for(&offer.payment_order()),
                    ),
                    None => crate::guardian_slot::GuardianOffer::default(),
                },
            );
        let offers_destination = !offer.is_empty();
        let offers_guardian = !guardian_offer.is_empty();
        let held_pages: usize = held_payments
            .iter()
            .chain(offer.payments())
            .chain(guardian_offer.payments())
            .map(|payment| payment.pages.len())
            .sum();
        let held_slots: HashSet<u32> = held_payments
            .iter()
            .chain(offer.payments())
            .chain(guardian_offer.payments())
            .flat_map(|payment| payment.pages.iter())
            .flat_map(|page| {
                page.body
                    .live_inputs()
                    .map(|(_, input)| input.slot_index)
                    .chain(page.body.live_outputs().map(|(_, output)| output.slot_index))
                    .collect::<Vec<_>>()
            })
            .collect();
        let max_user_pages = max_user_pages.saturating_sub(held_pages);
        // Filter against the captured anchor while entries are still borrowed
        // under the mempool lock. This preserves the same fee-ordered prefix
        // while cloning only the authorization bundles selected for this block.
        let entries = if child_generation.binds_two_epoch_anchors() {
            self.mempool
                .select_for_block_at_anchors(max_user_pages, user_epoch_anchors, child_generation)
                .await
        } else {
            self.mempool
                .select_for_block_at_anchor(max_user_pages, user_epoch_anchor)
                .await
        };
        let entries: Vec<_> = minable_plain_entries(entries, child_height, &client_rules, &destination_rules)
            .into_iter()
            .filter(|entry| {
                held_slots.is_empty()
                    || !entry.pages.iter().any(|page| {
                        page.body
                            .live_inputs()
                            .any(|(_, input)| held_slots.contains(&input.slot_index))
                            || page
                                .body
                                .live_outputs()
                                .any(|(_, output)| held_slots.contains(&output.slot_index))
                    })
            })
            .collect();
        // V8 in the order the chain template places the groups (A1 bis
        // n-6): a deposit that would take the vault over its ceiling stays
        // in the pool. Judged without the offer's releases, so that the block
        // built again without its destination objects keeps V8 too.
        let entries = match &snapshot.destination {
            Some(state) => crate::destination_slot::deposits_within_ceiling(
                entries,
                |entry| entry.pages.as_slice(),
                &crate::destination_slot::DestinationOffer::default(),
                state.bridge_locked,
                &destination_rules.vault,
                child_height,
            ),
            None => entries,
        };
        // The return over Base (D107, D114): the advances and claim
        // transfers the block rule accepts together, beside the offer's
        // releases; the others stay in the pool. Inert below its height.
        let entries = match &snapshot.destination {
            Some(state) => crate::destination_slot::advances_within_rules(
                entries,
                |entry| entry.pages.as_slice(),
                &offer,
                state,
                &destination_rules,
                child_height,
            ),
            None => entries,
        };
        // One authorization per source commitment in a template, the selection
        // seeded with the caps the offer, guardian and held payments keep.
        let entries = drop_duplicate_source_commitments_seeded(entries, seen_source_commitment_caps);
        // Keep each authorization paired with its indivisible logical group;
        // flatten only the public pages passed into the chain template.
        let (authorization_bytes, groups): (Vec<Option<Vec<u8>>>, Vec<_>) = entries
            .into_iter()
            .map(|e| (e.cached_authorization, (e.logical_txid, e.pages)))
            .unzip();

        // Recheck the exact start-of-block anchor after selection. A boundary
        // may have advanced while the transaction waited in the mempool.
        let (authorization_bytes, groups): (Vec<_>, Vec<_>) = authorization_bytes
            .into_iter()
            .zip(groups)
            .filter(|(_, (_, pages))| {
                pages.first().is_some_and(|page| {
                    user_epoch_anchors.accepts(page.body.epoch_anchor, child_generation)
                })
            })
            .unzip();
        // The template's authorizations, in block order: the selection, then
        // the offer, the guardian offer and the held payments. If a source
        // commitment still repeats among them, log it; nothing here changes
        // what the block carries.
        if live_authorizations_repeat_a_source_commitment(
            authorization_bytes
                .iter()
                .filter_map(|bytes| bytes.as_deref())
                .chain(offer.payments().map(|payment| payment.authorization_bytes.as_slice()))
                .chain(
                    guardian_offer
                        .payments()
                        .map(|payment| payment.authorization_bytes.as_slice()),
                )
                .chain(held_payments.iter().map(|payment| payment.authorization_bytes.as_slice())),
        ) {
            tracing::warn!("template objects overlap");
        }
        let mut proof_by_hash: HashMap<jetsam_poseidon2b::primitives::TxBodyHash, Option<Vec<u8>>> =
            authorization_bytes
                .into_iter()
                .zip(groups.iter().map(|(logical_txid, _)| *logical_txid))
                .map(|(proof, logical_txid)| (logical_txid, proof))
                .collect();
        let mut txs: Vec<_> = groups
            .into_iter()
            .flat_map(|(_, pages)| pages)
            .map(|page| jetsam_tx::Transaction::new(page.body))
            .collect();
        let mempool_txs = txs.clone();
        for payment in offer.payments().chain(guardian_offer.payments()) {
            if let Ok(spend) = jetsam_tx::validate_paged_spend(&payment.pages) {
                proof_by_hash.insert(
                    spend.logical_txid,
                    Some(payment.authorization_bytes.clone()),
                );
            }
        }
        let destination_txs = offer.payment_order();
        let guardian_txs = guardian_offer.payment_order();
        for payment in &held_payments {
            if let Ok(spend) = jetsam_tx::validate_paged_spend(&payment.pages) {
                proof_by_hash.insert(spend.logical_txid, Some(payment.authorization_bytes.clone()));
                txs.extend(
                    payment
                        .pages
                        .iter()
                        .map(|page| jetsam_tx::Transaction::new(page.body.clone())),
                );
            }
        }
        // Fault in only segments referenced by the admitted transaction set.
        // The canonical snapshot itself remains metadata-only, so template
        // construction never clones unrelated UTXO columns.
        let mut state = snapshot.state.clone();
        let hydrate: Vec<jetsam_tx::Transaction> = txs
            .iter()
            .chain(destination_txs.iter())
            .chain(guardian_txs.iter())
            .cloned()
            .collect();
        if let Err(error) = snapshot.hydrate_transaction_segments(&mut state, &hydrate) {
            tracing::warn!(err = %error, "template touched-segment hydration failed");
            return None;
        }
        if let Err(error) = snapshot.hydrate_coinbase_reuse_segment(&mut state) {
            tracing::warn!(err = %error, "template coinbase-reuse hydration failed");
            return None;
        }
        let offers_clients = !held_payments.is_empty();
        let client_registry = &snapshot.client_registry;
        let offered = &offered;
        let offer_ref = &offer;
        let destination_state = snapshot.destination.as_ref();
        let committee_keys = &snapshot.committee_keys;
        // What a destination refusal blames, forgotten by the pool once the
        // CPU phase is over.
        let mut blamed: Option<crate::destination_slot::Culprits> = None;
        let guardian_offer_ref = &guardian_offer;
        let guardian_state = snapshot.guardian.as_ref();
        let guardian_branch = &snapshot;
        // What a guardian refusal blames (arrival numbers), likewise.
        let mut guardian_blamed: Vec<u64> = Vec::new();
        let template_cpu_result = install_history_step_phase_cpu(|| {
            let build = |txs| {
                jetsam_chain::consensus::template::build_node_owned_block_template(
                    &parent,
                    &state,
                    finalized_active_counts,
                    txs,
                    miner_address,
                    timestamp,
                    difficulty_target,
                )
            };
            // The client slot of a selection, and the client-object rules of
            // block validation applied to the block it makes — exactly what
            // the commit will judge the sealed block by, before any proof or
            // proof of work is spent on it (review B1).
            let judged = |inner: &jetsam_chain::consensus::template::BlockTemplate,
                          with_clients: bool| {
                let slot = if with_clients {
                    let mut slot = crate::client_slot::client_slot_of_selection_at(
                        &inner.txs,
                        offered,
                        client_registry,
                        child_height,
                        &batch_rules,
                    );
                    slot.batch = offered_batch
                        .as_ref()
                        .filter(|batch| slot.batch_submission == Some(batch.submission))
                        .map(|batch| batch.prepared.clone());
                    slot
                } else {
                    crate::client_slot::TemplateClientSlot::default()
                };
                let slot = crate::client_slot::with_registry_at_v1_6_base(
                    slot,
                    client_registry,
                    child_height,
                    &batch_rules,
                );
                if client_rules.active_at(child_height) {
                    check_template_client_objects(
                        inner,
                        &slot.objects,
                        &parent,
                        client_registry,
                        &client_rules,
                    )?;
                }
                Ok::<_, jetsam_chain::consensus::client_objects::ClientObjectError>(slot)
            };
            // v1.7 (T2.5): the destination section of a selection — the
            // offer's objects whose transactions it kept, or none — and the
            // destination rules applied to the block it makes, against the
            // parent's destination state: what the commit will judge.
            let judged_destination = |inner: &jetsam_chain::consensus::template::BlockTemplate,
                                      with_destination: bool,
                                      with_guardian: bool| {
                if !destination_rules.active_at(child_height) {
                    return Ok(None);
                }
                let mut section = if with_destination {
                    offer_ref.section_for(&inner.txs)
                } else {
                    jetsam_chain::consensus::destination::DestinationSection::default()
                };
                // v1.7 (T3.7): the guardian objects after the destination
                // objects, in the order of their markers.
                if with_guardian {
                    section
                        .objects
                        .extend(guardian_offer_ref.objects_for(&inner.txs));
                }
                let Some(parent_state) = destination_state else {
                    return Err(
                        jetsam_chain::consensus::destination::state::DestinationBlockError::StateNotParent {
                            tip: parent.height,
                            height: child_height,
                        },
                    );
                };
                let block = Block {
                    header: inner.clone().into_header(0),
                    transactions: inner.all_txs(),
                    client_objects: Vec::new(),
                    destination: Some(section.clone()),
                };
                jetsam_chain::consensus::destination::state::validate_block_destination(
                    &block,
                    parent_state,
                    &destination_rules,
                    committee_keys,
                )
                .map(|_| Some(section))
            };
            // v1.7 (T3.7): the guardian rules applied to the block with its
            // section, against the parent's guardian state.
            let judged_guardian = |inner: &jetsam_chain::consensus::template::BlockTemplate,
                                   section: Option<&jetsam_chain::consensus::destination::DestinationSection>| {
                let Some(parent_state) = guardian_state else {
                    return Ok(());
                };
                let block = Block {
                    header: inner.clone().into_header(0),
                    transactions: inner.all_txs(),
                    client_objects: Vec::new(),
                    destination: section.cloned(),
                };
                jetsam_chain::consensus::guardian::validate_block_guardian(
                    &block,
                    parent_state,
                    guardian_branch,
                    &guardian_rules,
                )
                .map(|_| ())
            };
            let mut attempt = |txs: Vec<jetsam_tx::Transaction>,
                               with_clients: bool,
                               with_destination: bool,
                               with_guardian: bool| {
                let built = build(txs).map_err(|error| Refusal::Build(format!("{error:?}")))?;
                let slot = judged(&built.0, with_clients).map_err(Refusal::Client)?;
                let section = judged_destination(&built.0, with_destination, with_guardian)
                    .map_err(Refusal::Destination)?;
                judged_guardian(&built.0, section.as_ref()).map_err(Refusal::Guardian)?;
                Ok::<_, Refusal>((built, slot, section))
            };
            let selections = Selections {
                txs: if coinbase_only { Vec::new() } else { txs.clone() },
                mempool_txs: if coinbase_only { Vec::new() } else { mempool_txs },
                destination_txs: if coinbase_only { Vec::new() } else { destination_txs.clone() },
                guardian_txs: if coinbase_only { Vec::new() } else { guardian_txs.clone() },
                offers_clients: offers_clients && !coinbase_only,
                offers_destination: offers_destination && !coinbase_only,
                offers_guardian: offers_guardian && !coinbase_only,
            };
            let (built, culprits) = build_with_fallbacks(
                &selections,
                offer_ref,
                &destination_rules.vault,
                &mut attempt,
                &mut |refusal| {
                    // v1.7 (T3.7): what a guardian refusal blames is
                    // forgotten.
                    if let (Refusal::Guardian(error), Some(parent_state)) = (refusal, guardian_state)
                    {
                        guardian_blamed = crate::guardian_slot::culprits_of(
                            error,
                            guardian_offer_ref,
                            parent_state,
                            child_height,
                            guardian_branch,
                            &guardian_rules,
                        );
                    }
                },
                &mut |refusal| {
                    // An offered batch the client rules refuse is not offered
                    // again.
                    if let (Refusal::Client(_), Some(batch), Some(source)) =
                        (refusal, &offered_batch, &self.client_source)
                    {
                        source.forget_batch(&batch.submission);
                    }
                },
            );
            blamed = culprits;
            built
        });
        if !guardian_blamed.is_empty() {
            self.mempool.forget_guardian(&guardian_blamed).await;
        }
        if let Some(culprits) = blamed {
            self.mempool
                .forget_destination(
                    &culprits.releases,
                    culprits
                        .committee_update
                        .then(|| {
                            offer
                                .committee_update
                                .as_ref()
                                .and_then(|u| u.next_period())
                        })
                        .flatten(),
                )
                .await;
            self.mempool
                .forget_fast_destination(&culprits.contradictions, culprits.revocation)
                .await;
            if culprits.game_code {
                self.mempool.forget_game_code().await;
            }
        }
        let ((inner, prepared_state_commit), client_slot, destination) = match template_cpu_result {
            Ok(Some(built)) => built,
            Ok(None) => return None,
            Err(error) => {
                tracing::error!(%error, "template CPU phase failed");
                return None;
            }
        };
        if destination
            .as_ref()
            .is_some_and(|section| !section.objects.is_empty())
        {
            tracing::info!(
                height = child_height,
                objects = destination
                    .as_ref()
                    .map_or(0, |section| section.objects.len()),
                "template carries destination objects"
            );
        }
        if !client_slot.objects.is_empty() {
            tracing::info!(
                height = child_height,
                objects = client_slot.objects.len(),


                carries = %client_slot
                    .carried
                    .as_ref()
                    .map(|client| hex::encode(&client.digest()[..8]))
                    .unwrap_or_default(),
                registers = client_slot.registry_leaves.is_some(),
                batch = client_slot.batch.is_some(),
                "template carries client objects"
            );
        }

        let selected_stream =
            jetsam_chain::consensus::validate_paged_spend_transaction_stream(&inner.txs)
                .expect("chain template emits one canonical PagedSpend stream");
        let authorization_bytes = selected_stream
            .groups
            .iter()
            .map(|group| {
                proof_by_hash
                    .remove(&group.spend.logical_txid)
                    .unwrap_or(None)
            })
            .collect();
        Some(BlockTemplate {
            inner,
            difficulty_target,
            miner_address,
            timestamp,
            parent,
            authorization_bytes,
            parent_state: state,
            finalized_active_counts: snapshot.finalized_active_counts,
            previous_timestamps: snapshot.prev_timestamps,
            asert_anchor: snapshot.anchor,
            parent_tx_epoch_anchor_header: snapshot.parent_tx_epoch_anchor_header,
            parent_previous_tx_epoch_anchor_header: snapshot.parent_previous_tx_epoch_anchor_header,
            parent_history_step_terminal_bytes: snapshot.parent_history_step_terminal_bytes,
            prepared_state_commit,
            client_slot,
            destination,
        })
    }
}

/// Why a template's attempt at a block failed: the chain template could not
/// build it (a group that no longer applies to the parent's state, ...), or
/// the rules its block is judged by refused it.
#[derive(Debug)]
pub(crate) enum Refusal {
    Build(String),
    Client(jetsam_chain::consensus::client_objects::ClientObjectError),
    Destination(jetsam_chain::consensus::destination::state::DestinationBlockError),
    Guardian(jetsam_chain::consensus::guardian::GuardianError),
}

fn report(refusal: &Refusal, what: &str) {
    match refusal {
        Refusal::Build(error) => tracing::warn!(%error, "template build failed {what}"),
        Refusal::Client(error) => {
            tracing::warn!(%error, "template refused by the client-object rules {what}")
        }
        Refusal::Destination(error) => {
            tracing::warn!(%error, "template refused by the destination rules {what}")
        }
        Refusal::Guardian(error) => {
            tracing::warn!(%error, "template refused by the guardian rules {what}")
        }
    }
}

/// What a template may put in its block: the mempool's selection with the
/// held client payments (`txs`), the selection alone, the destination
/// offer's and the guardian offer's transactions, and whether it offers
/// client objects, destination objects, guardian objects.
pub(crate) struct Selections {
    pub txs: Vec<jetsam_tx::Transaction>,
    pub mempool_txs: Vec<jetsam_tx::Transaction>,
    pub destination_txs: Vec<jetsam_tx::Transaction>,
    pub guardian_txs: Vec<jetsam_tx::Transaction>,
    pub offers_clients: bool,
    pub offers_destination: bool,
    pub offers_guardian: bool,
}

/// The blocks a template tries, in order, until one is built and accepted:
/// 1. everything held (without the guardian objects if they are refused);
///    1b. (A2-M1) without the destination objects a destination refusal
///    blames ([`crate::destination_slot::retry_without_culprits`]);
/// 2. without the destination offer — then (NO-4, NO-5) with the offer's
///    objects not blamed added back one at a time ([`payment_by_payment`]);
/// 3. the mempool's selection alone; 4. (NO-1, NO-5) the coinbase alone.
/// `attempt(txs, with_clients, with_destination, with_guardian)` builds and
/// judges one block; `on_guardian` and `on_client` hear the refusals of the
/// guardian and client objects. Returns the block built, if any, and what
/// destination refusals blamed (for the pool to forget).
pub(crate) fn build_with_fallbacks<T>(
    s: &Selections,
    offer: &crate::destination_slot::DestinationOffer,
    vault_rules: &jetsam_chain::consensus::vault::VaultRules,
    attempt: &mut dyn FnMut(Vec<jetsam_tx::Transaction>, bool, bool, bool) -> Result<T, Refusal>,
    on_guardian: &mut dyn FnMut(&Refusal),
    on_client: &mut dyn FnMut(&Refusal),
) -> (Option<T>, Option<crate::destination_slot::Culprits>) {
    let mut blamed = None;
    // 1. Everything held: client payments and the destination offer.
    let mut everything = s.txs.clone();
    everything.extend(s.destination_txs.iter().cloned());
    let mut with_guardian = everything.clone();
    with_guardian.extend(s.guardian_txs.iter().cloned());
    let first = match attempt(with_guardian, true, s.offers_destination, s.offers_guardian) {
        Ok(built) => return (Some(built), blamed),
        // v1.7 (T3.7): the guardian objects make a block the rules
        // refuse, or one of their transactions no longer applies:
        // the block goes out without them, and what the refusal
        // blames is forgotten.
        Err(refusal) if s.offers_guardian => {
            on_guardian(&refusal);
            report(&refusal, "with its guardian objects: built again without them");
            attempt(everything, true, s.offers_destination, false)
        }
        Err(refusal) => Err(refusal),
    };
    match first {
        Ok(built) => return (Some(built), blamed),
        // The destination objects make a block the rules refuse, or
        // one of their transactions no longer applies: the block goes
        // out without them, and what the refusal blames is forgotten.
        Err(refusal) if s.offers_destination => {
            if let Refusal::Destination(error) = &refusal {
                report(
                    &refusal,
                    "with its destination objects: built again without the ones it blames",
                );
                // 1b. (A2-M1) Without what the refusal blames, before
                // the whole offer is given up: one bad release no
                // longer takes the others out of the block.
                let (built, culprits) = crate::destination_slot::retry_without_culprits(
                    offer,
                    error,
                    vault_rules,
                    |reduced| {
                        let mut retry = s.txs.clone();
                        retry.extend(reduced.payment_order());
                        attempt(retry, true, true, false).map_err(|refusal| match refusal {
                            Refusal::Destination(error) => Some(error),
                            other => {
                                report(&other, "without the destination objects it blamed");
                                None
                            }
                        })
                    },
                );
                blamed = Some(culprits);
                if let Some(built) = built {
                    return (Some(built), blamed);
                }
            }
            on_client(&refusal);
            report(&refusal, "with its destination objects: built again without them");
            // 2. Without the destination offer, then (NO-4, NO-5) with its
            //    objects added back one by one: a payment that no longer
            //    applies, or that the rule refuses without blaming an
            //    object, takes only itself out.
            match attempt(s.txs.clone(), true, false, false) {
                Ok(built) => {
                    let left = match &blamed {
                        Some(culprits) => offer.without(culprits),
                        None => offer.clone(),
                    };
                    let built = payment_by_payment(&left, &s.txs, attempt).unwrap_or(built);
                    return (Some(built), blamed);
                }
                Err(refusal) if s.offers_clients => report(
                    &refusal,
                    "with its held client payments: built again without them",
                ),
                Err(refusal) => report(&refusal, "at its height"),
            }
        }
        // The held client objects make a block the rules refuse:
        // the block goes out without them rather than not at all,
        // and an offered batch is not offered again.
        Err(refusal) if s.offers_clients => {
            on_client(&refusal);
            report(&refusal, "with its held client payments: built again without them");
        }
        Err(refusal) => report(&refusal, "at its height"),
    }
    // 3. The mempool's selection alone (tried already when no client
    //    payment is held: it is `txs` then).
    if s.offers_clients {
        match attempt(s.mempool_txs.clone(), false, false, false) {
            Ok(built) => return (Some(built), blamed),
            Err(refusal) => report(&refusal, "with the mempool's selection alone"),
        }
    }
    // 4. (NO-1, NO-5) The coinbase alone: never no template — a selection
    //    the chain template cannot build (a pool whose view is not the
    //    parent's) would otherwise stop this miner until the pool changes.
    match attempt(Vec::new(), false, false, false) {
        Ok(built) => (Some(built), blamed),
        Err(refusal) => {
            report(&refusal, "with the coinbase alone");
            (None, blamed)
        }
    }
}

/// NO-4, NO-5 (audit 13/11): the block of `txs` with the objects of `offer`
/// added one at a time — committee update, revocation, contradictions,
/// releases, a game code (v1.7.2 R: alone in its offer), in the order the planner made the offer — each kept if the
/// block with it is built and accepted. The last block accepted with at
/// least one object, if any.
fn payment_by_payment<T>(
    offer: &crate::destination_slot::DestinationOffer,
    txs: &[jetsam_tx::Transaction],
    attempt: &mut dyn FnMut(Vec<jetsam_tx::Transaction>, bool, bool, bool) -> Result<T, Refusal>,
) -> Option<T> {
    use crate::destination_slot::DestinationOffer;
    let mut steps: Vec<Box<dyn Fn(&mut DestinationOffer)>> = Vec::new();
    if let Some(update) = &offer.committee_update {
        let update = update.clone();
        steps.push(Box::new(move |o| o.committee_update = Some(update.clone())));
    }
    if let Some(revocation) = &offer.revocation {
        let revocation = revocation.clone();
        steps.push(Box::new(move |o| o.revocation = Some(revocation.clone())));
    }
    for contradiction in &offer.contradictions {
        let contradiction = contradiction.clone();
        steps.push(Box::new(move |o| o.contradictions.push(contradiction.clone())));
    }
    for release in &offer.releases {
        let release = release.clone();
        steps.push(Box::new(move |o| o.releases.push(release.clone())));
    }
    if let Some(game_code) = &offer.game_code {
        let game_code = game_code.clone();
        steps.push(Box::new(move |o| o.game_code = Some(game_code.clone())));
    }
    let mut kept = DestinationOffer::default();
    let mut built = None;
    for step in steps {
        let mut candidate = kept.clone();
        step(&mut candidate);
        let mut block = txs.to_vec();
        block.extend(candidate.payment_order());
        match attempt(block, true, true, false) {
            Ok(accepted) => {
                kept = candidate;
                built = Some(accepted);
            }
            Err(refusal) => report(&refusal, "with this destination object: built without it"),
        }
    }
    built
}

/// The mempool entries a block at `child_height` may carry: plain
/// transactions under the v1.5 client-object rule of that height
/// (`check_plain_transaction`, the rule the block is judged by). Inert below
/// the v1.5 height (review B1: a marker payment admitted for J - 1 reached
/// the template of J, and every miner proved, sealed and lost the block).
/// NO-1: nor, from the return-over-Base height on, one carrying a fast-lane
/// marker without its object (`check_plain_fast_markers`, the block rule's).
pub(crate) fn minable_plain_entries(
    entries: Vec<jetsam_mempool::SelectedMempoolEntry>,
    child_height: u64,
    rules: &jetsam_chain::consensus::client_objects::ClientObjectRules,
    destination_rules: &jetsam_chain::consensus::destination::state::DestinationRules,
) -> Vec<jetsam_mempool::SelectedMempoolEntry> {
    let entries: Vec<_> = entries
        .into_iter()
        .filter(|entry| {
            jetsam_mempool::destination::check_plain_fast_markers(
                &entry.pages,
                child_height,
                destination_rules,
            )
            .is_ok()
        })
        .collect();
    if !rules.active_at(child_height) {
        return entries;
    }
    entries
        .into_iter()
        .filter(|entry| {
            jetsam_chain::consensus::client_objects::check_plain_transaction(
                &entry.pages,
                child_height,
                rules,
            )
            .is_ok()
        })
        .collect()
}

/// v1.7.2 R: whether a held client or guardian payment may go in the block
/// at `child_height`: none carrying a `JTMBGC01` where the pins learn, nor a
/// fast-lane or committee-update marker
/// (`check_client_or_guardian_payment_markers`, the block rule's) — the pool
/// refuses it at admission; one held from before, or from a pool without
/// that rule, would make every template refused.
pub(crate) fn minable_held_payment(
    pages: &[jetsam_tx::TxPage],
    child_height: u64,
    destination_rules: &jetsam_chain::consensus::destination::state::DestinationRules,
) -> bool {
    jetsam_mempool::destination::check_client_or_guardian_payment_markers(
        pages,
        child_height,
        destination_rules,
    )
    .is_ok()
}

/// The client-object rules of block validation
/// (`validate_block_client_objects`) applied to the block `inner` makes with
/// `objects`, against the parent's registry: the very check the commit runs
/// on the sealed block (the nonce is not one of its inputs).
/// The held registrations a template at `child_height` offers, in order.
///
/// Only those whose payment binds an epoch anchor the block accepts; none in
/// a block that carries a batch (a batch is built over the registry the
/// parent publishes); several per block (decision of 2026-10-01), within what
/// the registry still holds.
pub(crate) fn offered_registrations(
    held: Vec<(
        jetsam_chain::consensus::client_objects::ClientRegistration,
        jetsam_tx::PagedSpendIntent,
    )>,
    registry_len: usize,
    client_rules: &jetsam_chain::consensus::client_objects::ClientObjectRules,
    batch_rules: &jetsam_chain::consensus::client_objects::ClientBatchRules,
    child_height: u64,
    carries_batch: bool,
    anchor_ok: &dyn Fn(&[u8; 32]) -> bool,
) -> Vec<(
    jetsam_chain::consensus::client_objects::ClientRegistration,
    jetsam_tx::PagedSpendIntent,
)> {
    held.into_iter()
        .filter(|(_, payment)| {
            payment
                .pages
                .first()
                .is_some_and(|page| anchor_ok(&page.body.epoch_anchor))
        })
        .filter(|_| !carries_batch)
        // Only a registration the block's own height admits: one the block
        // would refuse would take every client
        // object out of the template.
        .filter(|(registration, _)| {
            jetsam_chain::consensus::client_objects::registrable_at(
                &registration.matrix_digest,
                client_rules,
                batch_rules,
                child_height,
            )
        })
        .take(
            client_rules
                .registry_capacity
                .min(jetsam_chain::consensus::client_objects::MAX_BLOCK_CLIENT_REGISTRATIONS)
                .saturating_sub(registry_len),
        )
        .collect()
}

pub(crate) fn check_template_client_objects(
    inner: &ChainTemplate,
    objects: &[jetsam_chain::consensus::client_objects::ClientObject],
    parent: &BlockHeader,
    registry: &jetsam_chain::consensus::client_objects::ClientRegistryState,
    rules: &jetsam_chain::consensus::client_objects::ClientObjectRules,
) -> Result<(), jetsam_chain::consensus::client_objects::ClientObjectError> {
    let block = Block {
        header: inner.to_pow_header(0),
        transactions: inner.all_txs(),
        client_objects: objects.to_vec(),
        // The client-object rules do not read the destination section.
        destination: None,
    };
    jetsam_chain::consensus::client_objects::validate_block_client_objects(
        &block, objects, parent, registry, rules,
    )
    .map(|_| ())
}

fn user_page_limit_for_child(parent_height: u64, max_effective_pages: usize) -> Option<usize> {
    let child_height = parent_height.checked_add(1)?;
    let consensus_max = jetsam_chain::consensus::params::BLOCK_MAX_USER_PAGES;
    let system_positions = usize::from(
        jetsam_chain::consensus::development_allocation::development_payout_due(child_height),
    );
    Some(
        max_effective_pages
            .min(consensus_max)
            .saturating_sub(system_positions),
    )
}

pub(crate) fn mining_launch_is_open(parent: &BlockHeader, now_unix: u64) -> bool {
    parent.height != 0 || now_unix >= parent.timestamp
}

/// The timestamp of a template for the child of `parent`: the clock, raised
/// to the lowest timestamp that child admits
/// (`header::lowest_admitted_timestamp_with`, the validator's bound) — with
/// the v1.6 height injected for the tests.
pub(crate) fn template_timestamp(
    now_unix: u64,
    parent: &BlockHeader,
    prev_timestamps: &[u64],
    v1_6_activation: Option<u64>,
) -> u64 {
    now_unix.max(jetsam_chain::consensus::header::lowest_admitted_timestamp_with(
        parent.height + 1,
        parent.timestamp,
        prev_timestamps,
        v1_6_activation,
    ))
}

/// A source commitment: the `proof.source_commitment.cap.hashes` of a
/// payment's authorization, decoded to a
/// [`jetsam_gkr::WalletAuthorizationBundle`]. One authorization per source
/// commitment is kept in a template.
type SourceCommitmentCap = Vec<[u8; 32]>;

/// The source commitment of a payment's authorization, or `None` when it does
/// not decode. Never panics: `from_bytes` returns `Err`, mapped to `None`.
fn payment_source_commitment_cap(
    payment: &jetsam_tx::PagedSpendIntent,
) -> Option<SourceCommitmentCap> {
    let bundle = jetsam_gkr::WalletAuthorizationBundle::from_bytes(&payment.authorization_bytes).ok()?;
    Some(bundle.proof.source_commitment.cap.hashes.clone())
}

/// Record `cap` in `seen`; return whether it was already there (keeping the
/// first occurrence).
fn note_source_commitment_cap(seen: &mut Vec<SourceCommitmentCap>, cap: SourceCommitmentCap) -> bool {
    if seen.iter().any(|s| *s == cap) {
        true
    } else {
        seen.push(cap);
        false
    }
}

/// Record the source commitment of each decodable payment in `seen`.
fn seed_source_commitment_caps<'a>(
    seen: &mut Vec<SourceCommitmentCap>,
    payments: impl Iterator<Item = &'a jetsam_tx::PagedSpendIntent>,
) {
    for payment in payments {
        if let Some(cap) = payment_source_commitment_cap(payment) {
            note_source_commitment_cap(seen, cap);
        }
    }
}

/// One authorization per source commitment within the offer: the first of each
/// is kept and any later repeat removed with [`DestinationOffer::without`].
/// Returns the offer and the caps it keeps. Pure, so it is unit-testable.
fn dedup_offer_source_commitments(
    offer: crate::destination_slot::DestinationOffer,
) -> (crate::destination_slot::DestinationOffer, Vec<SourceCommitmentCap>) {
    // The offer's payments in `DestinationOffer::payments` order: committee
    // update, releases, contradictions, revocation, game code.
    let mut seen = Vec::new();
    let mut culprits = crate::destination_slot::Culprits::default();
    // The committee update is traversed first, so it is never a later repeat:
    // its cap only seeds the set for the payments after it.
    if let Some(update) = &offer.committee_update {
        if let Some(cap) = payment_source_commitment_cap(&update.payment) {
            note_source_commitment_cap(&mut seen, cap);
        }
    }
    for release in &offer.releases {
        if let Some(cap) = payment_source_commitment_cap(&release.payment) {
            if note_source_commitment_cap(&mut seen, cap) {
                culprits.releases.push(release.release.n);
            }
        }
    }
    for contradiction in &offer.contradictions {
        if let Some(cap) = payment_source_commitment_cap(&contradiction.payment) {
            if note_source_commitment_cap(&mut seen, cap) {
                culprits.contradictions.push(contradiction.n());
            }
        }
    }
    if let Some(revocation) = &offer.revocation {
        if let Some(cap) = payment_source_commitment_cap(&revocation.payment) {
            if note_source_commitment_cap(&mut seen, cap) {
                culprits.revocation = true;
            }
        }
    }
    if let Some(game_code) = &offer.game_code {
        if let Some(cap) = payment_source_commitment_cap(&game_code.payment) {
            if note_source_commitment_cap(&mut seen, cap) {
                culprits.game_code = true;
            }
        }
    }
    (offer.without(&culprits), seen)
}

/// Leave out the guardian candidates whose authorization repeats a cap in
/// `seen` or that of an earlier kept candidate, keeping the first of each.
/// `plan_guardian_offer` then pairs (F-4) over what is left. Pure.
fn drop_guardian_candidates_sharing_a_source_commitment(
    candidates: Vec<jetsam_mempool::guardian::HeldGuardian>,
    seen: &[SourceCommitmentCap],
) -> Vec<jetsam_mempool::guardian::HeldGuardian> {
    let mut seen = seen.to_vec();
    let mut kept = Vec::with_capacity(candidates.len());
    for held in candidates {
        let repeats = payment_source_commitment_cap(&held.intent.payment)
            .is_some_and(|cap| note_source_commitment_cap(&mut seen, cap));
        if !repeats {
            kept.push(held);
        }
    }
    kept
}

/// Keep one held payment per source commitment: the first of each is kept and
/// any later repeat (of a cap in `seen` or an earlier kept held payment) left
/// out. Pure.
fn drop_held_payments_sharing_a_source_commitment(
    held_payments: Vec<jetsam_tx::PagedSpendIntent>,
    seen: &[SourceCommitmentCap],
) -> Vec<jetsam_tx::PagedSpendIntent> {
    let mut seen = seen.to_vec();
    let mut kept = Vec::with_capacity(held_payments.len());
    for payment in held_payments {
        let repeats = payment_source_commitment_cap(&payment)
            .is_some_and(|cap| note_source_commitment_cap(&mut seen, cap));
        if !repeats {
            kept.push(payment);
        }
    }
    kept
}

/// Keep one authorization per source commitment across a template's sections,
/// in placement order: the offer first, then the guardian offer the planner
/// places over what the offer leaves, then the held client payments. Returns
/// the kept offer, that guardian offer, the kept held payments and the caps
/// they keep (to seed the fee selection). `plan_guardians` plans over the
/// candidates left after the offer. Pure given the planner.
fn filter_special_source_commitments(
    offer: crate::destination_slot::DestinationOffer,
    guardian_candidates: Vec<jetsam_mempool::guardian::HeldGuardian>,
    held_payments: Vec<jetsam_tx::PagedSpendIntent>,
    plan_guardians: impl FnOnce(
        &crate::destination_slot::DestinationOffer,
        Vec<jetsam_mempool::guardian::HeldGuardian>,
    ) -> crate::guardian_slot::GuardianOffer,
) -> (
    crate::destination_slot::DestinationOffer,
    crate::guardian_slot::GuardianOffer,
    Vec<jetsam_tx::PagedSpendIntent>,
    Vec<SourceCommitmentCap>,
) {
    let (offer, mut seen) = dedup_offer_source_commitments(offer);
    let candidates = drop_guardian_candidates_sharing_a_source_commitment(guardian_candidates, &seen);
    let guardian_offer = plan_guardians(&offer, candidates);
    seed_source_commitment_caps(&mut seen, guardian_offer.payments());
    let held_payments = drop_held_payments_sharing_a_source_commitment(held_payments, &seen);
    seed_source_commitment_caps(&mut seen, held_payments.iter());
    (offer, guardian_offer, held_payments, seen)
}

/// One authorization per source commitment in a template. Keeps the first
/// occurrence (selection is fee-ordered, so the higher-fee one) of each
/// authorization source commitment and drops any later entry that repeats it.
/// Entries with no decodable authorization pass through unchanged. `seen`
/// seeds the set with the caps the offer, guardian and held payments keep, so
/// a selection entry repeating one of them is dropped too.
fn drop_duplicate_source_commitments_seeded(
    entries: Vec<jetsam_mempool::SelectedMempoolEntry>,
    mut seen: Vec<SourceCommitmentCap>,
) -> Vec<jetsam_mempool::SelectedMempoolEntry> {
    entries
        .into_iter()
        .filter(|entry| {
            let Some(bytes) = entry.cached_authorization.as_deref() else {
                return true;
            };
            let Ok(bundle) = jetsam_gkr::WalletAuthorizationBundle::from_bytes(bytes) else {
                return true;
            };
            !note_source_commitment_cap(&mut seen, bundle.proof.source_commitment.cap.hashes.clone())
        })
        .collect()
}

/// Whether the authorizations (in order) hold two with the same source
/// commitment. An authorization that does not decode contributes no cap.
fn live_authorizations_repeat_a_source_commitment<'a>(
    authorizations: impl Iterator<Item = &'a [u8]>,
) -> bool {
    let mut seen: Vec<SourceCommitmentCap> = Vec::new();
    for bytes in authorizations {
        let Ok(bundle) = jetsam_gkr::WalletAuthorizationBundle::from_bytes(bytes) else {
            continue;
        };
        if note_source_commitment_cap(&mut seen, bundle.proof.source_commitment.cap.hashes.clone()) {
            return true;
        }
    }
    false
}

/// The destination rules of a template for the child at `child_height`: the
/// rules its block is judged by — from the return-over-Base height on, the
/// return's anchor and bridge (`DestinationRules::effective_at`) — with the
/// rules injected for the tests.
pub(crate) fn child_destination_rules(
    rules: jetsam_chain::consensus::destination::state::DestinationRules,
    child_height: u64,
) -> jetsam_chain::consensus::destination::state::DestinationRules {
    rules.effective_at(child_height)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn payout_position_stays_inside_the_selected_proof_class() {
        use jetsam_chain::consensus::development_allocation::{
            DEVELOPMENT_ALLOCATION_END_HEIGHT, DEVELOPMENT_PAYOUT_INTERVAL_90S,
        };

        assert_eq!(
            user_page_limit_for_child(DEVELOPMENT_PAYOUT_INTERVAL_90S - 2, 25),
            Some(25)
        );
        assert_eq!(
            user_page_limit_for_child(DEVELOPMENT_PAYOUT_INTERVAL_90S - 1, 25),
            Some(24)
        );
        assert_eq!(
            user_page_limit_for_child(DEVELOPMENT_PAYOUT_INTERVAL_90S - 1, 255),
            Some(254)
        );
        assert_eq!(
            user_page_limit_for_child(DEVELOPMENT_ALLOCATION_END_HEIGHT, 25),
            Some(25)
        );
        assert_eq!(user_page_limit_for_child(u64::MAX, 25), None);
    }

    #[test]
    fn template_separates_parent_and_child_anchors_at_transaction_epoch_boundary() {
        // JETSAM CHANGE: derived from TX_EPOCH_BLOCKS instead of the literals
        // 143/144/145/287/288, which pinned the epoch length at 144.
        let e = jetsam_chain::consensus::params::TX_EPOCH_BLOCKS;
        // How many anchors the child binds is the child's generation's
        // business, and the test above owns that question; this one is about
        // *which* heights the boundary names. It still has to survive an
        // arming, so the second pair is derived from the clock rather than
        // asserted absent.
        let armed = jetsam_chain::consensus::params::V1_3_ACTIVATION_HEIGHT;
        for (parent_height, parent_terminal, child_transactions) in [
            (e - 1, 0, 0),
            (e, 0, e),
            (e + 1, e, e),
            (2 * e - 1, e, e),
            (2 * e, e, 2 * e),
        ] {
            let binds_two = matches!(armed, Some(activation) if parent_height + 1 >= activation);
            assert_eq!(
                template_epoch_anchor_heights(parent_height),
                Some(TemplateEpochAnchorHeights {
                    parent_terminal,
                    child_transactions,
                    parent_previous_terminal: binds_two
                        .then(|| parent_terminal.saturating_sub(e)),
                    child_previous_transactions: binds_two
                        .then(|| child_transactions.saturating_sub(e)),
                }),
                "parent height {parent_height}, activation {armed:?}",
            );
        }
        assert_eq!(template_epoch_anchor_heights(u64::MAX), None);
    }

    /// The template asks the generation of the *child* which anchors it
    /// needs: under the launch generation the two it always needed, and
    /// nothing else; under v1.3 also the older anchor of the parent boundary
    /// (in the form the v1.3 relation consumes) and the older anchor the
    /// child's pages may bind. Which of the two the fixed clock answers is
    /// derived from the activation height, not assumed: while it is `None`
    /// every parent height answers the launch pair, but that is the
    /// constant's answer of today and not a property of the template.
    #[test]
    fn the_template_asks_the_childs_generation_for_its_anchors() {
        use jetsam_chain::consensus::params::HistoryStepPackGeneration::{V1, V1_3};

        let e = jetsam_chain::consensus::params::TX_EPOCH_BLOCKS;
        let armed = jetsam_chain::consensus::params::V1_3_ACTIVATION_HEIGHT;
        for parent_height in [0, e - 1, e, 2 * e, 2 * e + 1, 3 * e + 1] {
            let launch = template_epoch_anchor_heights_in(V1, parent_height).unwrap();
            assert_eq!(launch.parent_previous_terminal, None);
            assert_eq!(launch.child_previous_transactions, None);

            let v1_3 = template_epoch_anchor_heights_in(V1_3, parent_height).unwrap();
            // On the fixed clock the child's generation decides, so this is
            // the launch pair below the activation height — and at every
            // height while the clock is `None` — and the v1.3 one from the
            // activation height on.
            assert_eq!(
                template_epoch_anchor_heights(parent_height),
                Some(
                    if matches!(armed, Some(activation) if parent_height + 1 >= activation) {
                        v1_3
                    } else {
                        launch
                    }
                ),
                "parent height {parent_height}, activation {armed:?}"
            );
            assert_eq!(v1_3.parent_terminal, launch.parent_terminal);
            assert_eq!(v1_3.child_transactions, launch.child_transactions);
            assert_eq!(
                v1_3.parent_previous_terminal,
                Some(launch.parent_terminal.saturating_sub(e)),
                "parent height {parent_height}"
            );
            assert_eq!(
                v1_3.child_previous_transactions,
                Some(launch.child_transactions.saturating_sub(e)),
                "parent height {parent_height}"
            );
        }
        // Past two epochs the two v1.3 anchors name distinct headers.
        let v1_3 = template_epoch_anchor_heights_in(V1_3, 3 * e + 1).unwrap();
        assert_eq!(v1_3.parent_terminal, 3 * e);
        assert_eq!(v1_3.parent_previous_terminal, Some(2 * e));
        assert_eq!(v1_3.child_transactions, 3 * e);
        assert_eq!(v1_3.child_previous_transactions, Some(2 * e));
        assert_eq!(template_epoch_anchor_heights_in(V1_3, u64::MAX), None);
    }

    /// The v1.5 height of the B1 tests, armed with the public profile's empty
    /// catalogue.
    const B1_J: u64 = 1_200;

    fn b1_rules() -> jetsam_chain::consensus::client_objects::ClientObjectRules {
        jetsam_chain::consensus::client_objects::ClientObjectRules {
            activation_height: Some(B1_J),
            catalogue: &[],
            ..jetsam_chain::consensus::client_objects::ClientObjectRules::CONSENSUS
        }
    }

    /// One page spending slot 7 (owner 0xA5) to `owner`, `fee` μJTM.
    fn b1_page(owner: Address, amount: u64, fee: u64) -> jetsam_tx::TxPage {
        use jetsam_tx::{
            output_bitmap_bit, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT,
            PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS,
        };
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        inputs[0] = TxInput {
            slot_index: 7,
            amount: amount + fee,
            creation_id: jetsam_chain::consensus::params::coinbase_creation_id(3),
        };
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput {
            slot_index: 8,
            amount,
            owner,
        };
        jetsam_tx::TxPage::new(TxBody {
            epoch_anchor: [7u8; 32],
            fee,
            input_owner: Address([0xA5; 32]),
            inputs,
            outputs,
            validity_bitmap: 1 | output_bitmap_bit(0) | PAGED_SPEND_START_BIT | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        })
        .unwrap()
    }

    fn marker_owner() -> Address {
        let mut marker = [0x5Au8; 32];
        marker[..8]
            .copy_from_slice(&jetsam_chain::consensus::client_objects::CLIENT_REGISTRATION_MARKER_TAG);
        Address(marker)
    }

    fn selected(page: jetsam_tx::TxPage) -> jetsam_mempool::SelectedMempoolEntry {
        let pages = vec![page];
        jetsam_mempool::SelectedMempoolEntry {
            logical_txid: jetsam_tx::validate_paged_spend(&pages).unwrap().logical_txid,
            pages,
            cached_authorization: None,
        }
    }

    /// B1: a marker payment the pool still holds (its view lagging) is never
    /// offered to the block at J, while below J it stays the plain
    /// transaction it was in v1.4.3.
    #[test]
    fn the_template_of_j_never_offers_a_marker_payment_without_its_object() {
        let rules = b1_rules();

        let plain = selected(b1_page(Address([0xB6; 32]), 900, 100));
        let marker = selected(b1_page(marker_owner(), 900, 100));
        let plain_id = plain.logical_txid;
        let kept = minable_plain_entries(vec![marker, plain], B1_J, &rules, &dormant_destination());
        assert_eq!(
            kept.iter().map(|entry| entry.logical_txid).collect::<Vec<_>>(),
            vec![plain_id]
        );
        let marker = selected(b1_page(marker_owner(), 900, 100));
        assert_eq!(minable_plain_entries(vec![marker], B1_J - 1, &rules, &dormant_destination()).len(), 1);
    }

    fn dormant_destination() -> jetsam_chain::consensus::destination::state::DestinationRules {
        jetsam_chain::consensus::destination::state::DestinationRules {
            base_return: jetsam_chain::consensus::destination::state::BaseReturnRules {
                activation_height: None,
                ..jetsam_chain::consensus::destination::state::DestinationRules::current().base_return
            },
            ..jetsam_chain::consensus::destination::state::DestinationRules::current()
        }
    }

    /// NO-1 (audit 13/11): a plain entry carrying a fast-lane marker
    /// (`JTMFCT01`, `JTMFRV01`) — one the pool still holds, its view
    /// lagging — is never offered to a block from the return-over-Base
    /// height on (the block rule asks an object for each such marker: every
    /// block carrying it is refused, and the miner retried the same
    /// selection forever). Below the height it stays a plain transaction.
    #[test]
    fn over_base_the_template_never_offers_a_plain_entry_carrying_a_fast_lane_marker() {
        use jetsam_chain::consensus::destination::fast::{
            FAST_CONTRADICTION_MARKER_TAG, FAST_REVOCATION_MARKER_TAG,
        };
        let rules = b1_rules();
        let base_height = B1_J + 100;
        let destination = jetsam_chain::consensus::destination::state::DestinationRules {
            base_return: jetsam_chain::consensus::destination::state::BaseReturnRules {
                activation_height: Some(base_height),
                ..dormant_destination().base_return
            },
            ..dormant_destination()
        };
        let tagged = |tag: [u8; 8]| {
            let mut owner = [0x33u8; 32];
            owner[..8].copy_from_slice(&tag);
            Address(owner)
        };
        let entries = || {
            vec![
                selected(b1_page(tagged(FAST_CONTRADICTION_MARKER_TAG), 0, 100)),
                selected(b1_page(Address([0xB6; 32]), 900, 100)),
                selected(b1_page(tagged(FAST_REVOCATION_MARKER_TAG), 0, 100)),
            ]
        };
        let plain_id = entries()[1].logical_txid;
        let kept = minable_plain_entries(entries(), base_height, &rules, &destination);
        assert_eq!(
            kept.iter().map(|entry| entry.logical_txid).collect::<Vec<_>>(),
            vec![plain_id]
        );
        assert_eq!(minable_plain_entries(entries(), base_height - 1, &rules, &destination).len(), 3);
        assert_eq!(minable_plain_entries(entries(), base_height, &rules, &dormant_destination()).len(), 3);
    }

    /// v1.7.2 R (security review, HIGH): a plain entry carrying a `JTMBGC01`
    /// output (value 0 or not) the pool still holds is never offered from the
    /// height whose pins learn (the block rule asks a `BaseGameCode` for
    /// each: every template carrying it would be refused and the miner fall
    /// back to coinbase-only blocks); the plain entries beside it still go.
    /// Under pins that do not learn it stays a plain transaction.
    #[test]
    fn from_v1_7_2_the_template_never_offers_a_plain_entry_carrying_a_game_code_marker() {
        use jetsam_chain::consensus::destination::base_read::{
            BaseParams, BASE_MAINNET_GAME_CODE_TEMPLATE, BASE_MAINNET_V1_7_0,
        };
        use jetsam_chain::consensus::destination::fast::game_code_marker;
        let rules = b1_rules();
        let base_height = B1_J + 100;
        let over_base = jetsam_chain::consensus::destination::state::DestinationRules {
            base_return: jetsam_chain::consensus::destination::state::BaseReturnRules {
                activation_height: Some(base_height),
                ..dormant_destination().base_return
            },
            ..dormant_destination()
        };
        let mut learning = over_base;
        learning.base_return.base = BaseParams {
            anchored: true,
            game_code_template: Some(BASE_MAINNET_GAME_CODE_TEMPLATE),
            ..BASE_MAINNET_V1_7_0
        };
        let marker = game_code_marker(&[0x25; 20]);
        let entries = || {
            vec![
                selected(b1_page(marker, 0, 100)),
                selected(b1_page(Address([0xB6; 32]), 900, 100)),
                selected(b1_page(marker, 7, 100)),
            ]
        };
        let plain_id = entries()[1].logical_txid;
        let kept = minable_plain_entries(entries(), base_height, &rules, &learning);
        assert_eq!(
            kept.iter().map(|entry| entry.logical_txid).collect::<Vec<_>>(),
            vec![plain_id],
            "the plain entry still goes"
        );
        assert_eq!(minable_plain_entries(entries(), base_height, &rules, &over_base).len(), 3);
        assert_eq!(minable_plain_entries(entries(), base_height - 1, &rules, &learning).len(), 3);
    }

    /// v1.7.2 R (security review, MEDIUM): a held client or guardian payment
    /// carrying a `JTMBGC01` output (value 0 or not) — one admitted before
    /// the pins learned, or by a pool without the admission rule — is never
    /// offered from the height whose pins learn: the block rule would refuse
    /// every template carrying it, and the releases and committee updates
    /// with it. The honest payment still goes; under pins that do not learn
    /// it stays an ordinary payment.
    #[test]
    fn from_v1_7_2_a_held_payment_carrying_a_game_code_marker_is_never_offered() {
        use jetsam_chain::consensus::destination::base_read::{
            BaseParams, BASE_MAINNET_GAME_CODE_TEMPLATE, BASE_MAINNET_V1_7_0,
        };
        use jetsam_chain::consensus::destination::fast::game_code_marker;
        let base_height = B1_J + 100;
        let over_base = jetsam_chain::consensus::destination::state::DestinationRules {
            base_return: jetsam_chain::consensus::destination::state::BaseReturnRules {
                activation_height: Some(base_height),
                ..dormant_destination().base_return
            },
            ..dormant_destination()
        };
        let mut learning = over_base;
        learning.base_return.base = BaseParams {
            anchored: true,
            game_code_template: Some(BASE_MAINNET_GAME_CODE_TEMPLATE),
            ..BASE_MAINNET_V1_7_0
        };
        let marker = game_code_marker(&[0x25; 20]);
        for amount in [0, 7] {
            let pages = [b1_page(marker, amount, 100)];
            assert!(!minable_held_payment(&pages, base_height, &learning), "{amount}");
            assert!(minable_held_payment(&pages, base_height, &over_base));
            assert!(minable_held_payment(&pages, base_height - 1, &learning));
        }
        assert!(minable_held_payment(&[b1_page(Address([0xB6; 32]), 900, 100)], base_height, &learning));
    }

    /// A held client or guardian payment carrying a fast-lane marker
    /// (`JTMFCT01`, `JTMFRV01`, from the return over Base) or a committee
    /// update's (`JTMLCU01`, from J) is never offered: the block rule counts
    /// them among every user group and asks an object for each.
    #[test]
    fn over_base_a_held_payment_carrying_a_fast_lane_or_update_marker_is_never_offered() {
        use jetsam_chain::consensus::destination::fast::{
            FAST_CONTRADICTION_MARKER_TAG, FAST_REVOCATION_MARKER_TAG,
        };
        let base_height = B1_J + 100;
        let over_base = jetsam_chain::consensus::destination::state::DestinationRules {
            activation_height: Some(B1_J),
            base_return: jetsam_chain::consensus::destination::state::BaseReturnRules {
                activation_height: Some(base_height),
                ..dormant_destination().base_return
            },
            ..dormant_destination()
        };
        let tagged = |tag: [u8; 8]| {
            let mut owner = [0x33u8; 32];
            owner[..8].copy_from_slice(&tag);
            Address(owner)
        };
        for (tag, amount) in [
            (FAST_CONTRADICTION_MARKER_TAG, 0),
            (FAST_REVOCATION_MARKER_TAG, 0),
            (FAST_CONTRADICTION_MARKER_TAG, 7),
            (*b"JTMLCU01", 0),
        ] {
            let pages = [b1_page(tagged(tag), amount, 100)];
            assert!(!minable_held_payment(&pages, base_height, &over_base), "{tag:?} {amount}");
        }
        assert!(minable_held_payment(&[b1_page(Address([0xB6; 32]), 900, 100)], base_height, &over_base));
    }

    /// B1: the template is judged by the client-object rules of block
    /// validation before anything is proved: a block at J carrying a marker
    /// without its object is refused there (as the commit refuses it after
    /// the proof and the proof of work), the same block below J passes.
    #[test]
    fn a_template_is_judged_by_the_rules_its_block_will_be_judged_by() {
        use jetsam_chain::consensus::client_objects::{ClientObjectError, ClientRegistryState};
        use jetsam_chain::fri_state::SlotValue;
        let owner = Address([0xA5; 32]);
        let build = |parent_height: u64, owner_of_output: Address| {
            let mut state = ChainState::with_log_slots(6);
            state
                .state
                .set_slot(
                    7,
                    SlotValue::with_owner_fields(
                        1_000_000,
                        jetsam_chain::consensus::params::coinbase_creation_id(3),
                        owner.as_fields(),
                    ),
                )
                .unwrap();
            state.active_slot_count = 1;
            state.circulating_supply_micro_jtm = 1_000_000;
            let mut parent = jetsam_chain::consensus::genesis_header();
            parent.height = parent_height;
            parent.state_root = state.cached_state_root();
            parent.active_slot_count = 1;
            parent.log_slots = state.state.log_slots() as u32;
            let fee = jetsam_chain::consensus::fee_breakdown(
                1,
                1,
                parent.active_slot_count,
                parent.log_slots,
            )
            .required_total
                * 4;
            let page = b1_page(owner_of_output, 1_000_000 - fee, fee);
            let (inner, _) = jetsam_chain::consensus::template::build_node_owned_block_template(
                &parent,
                &state,
                &[],
                vec![jetsam_tx::Transaction::new(page.body)],
                Address([0x61; 32]),
                parent.timestamp + 1,
                parent.difficulty_target,
            )
            .expect("the template builds: the rule is a client-object one");
            (inner, parent)
        };
        let registry = ClientRegistryState::new();
        let rules = b1_rules();

        let (at_j, parent) = build(B1_J - 1, marker_owner());
        assert!(matches!(
            check_template_client_objects(&at_j, &[], &parent, &registry, &rules),
            Err(ClientObjectError::ObjectsDoNotMatchMarkers | ClientObjectError::MarkerCarriesValue { .. })
        ));
        let (plain_at_j, parent) = build(B1_J - 1, Address([0xB6; 32]));
        assert_eq!(
            check_template_client_objects(&plain_at_j, &[], &parent, &registry, &rules),
            Ok(())
        );
        let (below_j, parent) = build(B1_J - 2, marker_owner());
        assert_eq!(
            check_template_client_objects(&below_j, &[], &parent, &registry, &rules),
            Ok(())
        );
    }

    /// NO-1, NO-5 (b) (audit 13/11), end to end: a real MDBX store at genesis,
    /// its template snapshot, a real pool whose view is not the snapshot's
    /// (it saw a block the miner's parent does not have: the transaction it
    /// admitted spends a slot that is empty at the parent). The chain
    /// template cannot build the selection; with nothing else held, the
    /// template used to be `None` (and the miner retried the same selection
    /// every second, no block at all). It now mines the coinbase alone.
    #[tokio::test]
    async fn a_template_whose_selection_never_builds_mines_the_coinbase_alone() {
        use jetsam_chain::fri_state::SlotValue;
        use jetsam_tx::{
            output_bitmap_bit, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT,
            PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS,
        };
        // The template's CPU phase runs on the process pool, as in the node
        // (unconfigured, the phase itself fails closed: no template).
        let _ = crate::configure_process_cpu_budget_with_threads(
            crate::ProcessCpuBudgetMode::ProofOnly,
            Some(2),
        );
        assert!(
            crate::configured_process_cpu_budget().is_some(),
            "the premise: the process CPU budget is configured"
        );
        let directory = tempfile::tempdir().unwrap();
        let mut ctx =
            jetsam_chain::storage::MdbxChainContext::open_or_create(directory.path()).unwrap();
        let snapshot = TemplateChainSnapshot::from_context(&mut ctx).expect("a snapshot");
        assert_eq!(snapshot.parent.height, 0);
        // The pool's view: the same tip and anchor, slot 7 live (owner 0xA5).
        let owner = Address([0xA5; 32]);
        let fee = 1_000_000u64;
        let amount = 10_000_000u64;
        let creation = 50u64;
        let mut seen = ChainState::with_log_slots(6);
        seen.state
            .set_slot(7, SlotValue::with_owner_fields(amount + fee, creation, owner.as_fields()))
            .unwrap();
        let mut view = jetsam_mempool::ChainView::new(
            ctx.tip_height,
            ctx.recent_headers.clone(),
            1,
            seen.state,
        );
        let anchor = block_id(&snapshot.child_tx_epoch_anchor_header);
        view.user_epoch_anchor_id = anchor;
        view.previous_user_epoch_anchor_id = anchor;
        let pool = AsyncMempool::new(view, jetsam_mempool::MempoolConfig::default())
            .with_authorization_verification_executor(std::sync::Arc::new(|_task| Ok(())));
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        inputs[0] = TxInput {
            slot_index: 7,
            amount: amount + fee,
            creation_id: creation,
        };
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput {
            slot_index: 8,
            amount,
            owner: Address([0xB6; 32]),
        };
        let page = jetsam_tx::TxPage::new(TxBody {
            epoch_anchor: anchor,
            fee,
            input_owner: owner,
            inputs,
            outputs,
            validity_bitmap: 1 | output_bitmap_bit(0) | PAGED_SPEND_START_BIT | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        })
        .unwrap();
        let intent = jetsam_tx::PagedSpendIntent::new(vec![page], vec![0xA5; 64]).unwrap();
        let bytes = intent.to_bytes().unwrap();
        pool.submit(intent, bytes).await.expect("the pool admits it on its view");
        assert_eq!(
            pool.select_for_block_at_anchor(25, anchor).await.len(),
            1,
            "the premise: the template's selection takes it"
        );
        let now = snapshot.parent.timestamp + 10;
        let template = TemplateBuilder::new(pool.clone())
            .build_from_snapshot(snapshot, Address([0x61; 32]), now)
            .await
            .expect("a template: the coinbase alone");
        assert_eq!(template.n_user_txs(), 0);
        assert_eq!(template.parent.height, 0);
        assert_eq!(pool.len().await, 1, "the pool keeps what it admitted");
    }

    #[test]
    fn first_template_unlocks_exactly_at_genesis_time() {
        let genesis = jetsam_chain::consensus::genesis_header();
        assert!(!mining_launch_is_open(
            &genesis,
            genesis.timestamp.saturating_sub(1)
        ));
        assert!(mining_launch_is_open(&genesis, genesis.timestamp));

        let mut later_parent = genesis;
        later_parent.height = 1;
        assert!(mining_launch_is_open(&later_parent, 0));
    }

    /// A template offers only the
    /// registrations its own block admits. From the v1.6 height a v1.5
    /// catalogue entry is refused by the block (`registrable_at`): offered,
    /// it would take every client object out of the template. Below that
    /// height the v1.5 entry is offered and the form-Z one is not.
    #[test]
    fn a_template_offers_only_the_registrations_its_block_admits() {
        use jetsam_chain::consensus::client_objects::{
            CatalogueEntry, ClientBatchRules, ClientObjectRules, ClientRegistration,
        };
        const K: u64 = 1_920;
        static V15: [CatalogueEntry; 1] = [CatalogueEntry {
            matrix_digest: [0x15; 32],
            matrix_file_root: [0x51; 32],
            matrix_file_len: 1_000,
        }];
        static Z: [CatalogueEntry; 1] = [CatalogueEntry {
            matrix_digest: [0x16; 32],
            matrix_file_root: [0x61; 32],
            matrix_file_len: 1_000,
        }];
        let client_rules = ClientObjectRules {
            activation_height: Some(K - 960),
            catalogue: &V15,
            ..ClientObjectRules::CONSENSUS
        };
        let batch_rules = ClientBatchRules {
            activation_height: Some(K),
            catalogue: &Z,
            ..ClientBatchRules::CONSENSUS
        };
        let registration = |entry: &CatalogueEntry| ClientRegistration {
            matrix_digest: entry.matrix_digest,
            matrix_file_root: entry.matrix_file_root,
            matrix_file_len: entry.matrix_file_len,
        };
        let held = || {
            [&V15[0], &Z[0]]
                .into_iter()
                .map(|entry| {
                    let page = b1_page(marker_owner(), 900, 100);
                    let payment = jetsam_tx::PagedSpendIntent::new(vec![page], vec![0xA5; 64]).unwrap();
                    (registration(entry), payment)
                })
                .collect::<Vec<_>>()
        };
        let offered = |height: u64| {
            offered_registrations(held(), 0, &client_rules, &batch_rules, height, false, &|_| true)
                .into_iter()
                .map(|(registration, _)| registration.matrix_digest)
                .collect::<Vec<_>>()
        };
        assert_eq!(offered(K - 1), vec![V15[0].matrix_digest], "below v1.6: the v1.5 catalogue");
        assert_eq!(offered(K), vec![Z[0].matrix_digest], "at v1.6: the form-Z catalogue only");
        assert_eq!(offered(K + 1), vec![Z[0].matrix_digest]);
        // A block carrying a batch registers nothing; an anchor the block
        // refuses keeps its payment out.
        assert!(offered_registrations(held(), 0, &client_rules, &batch_rules, K, true, &|_| true).is_empty());
        assert!(offered_registrations(held(), 0, &client_rules, &batch_rules, K, false, &|_| false).is_empty());
    }

    /// From the v1.6 height a block may not be dated more
    /// than 600 s below its parent. A template built by a node whose clock is
    /// behind a parent dated at its future limit takes the lowest timestamp
    /// the block admits, not its clock; below the height, its clock or the
    /// median, as released.
    #[test]
    fn a_template_timestamp_meets_the_parent_floor_from_v1_6() {
        const K: u64 = 48_000;
        let parent_ts = 1_900_000_000u64;
        let prev: Vec<u64> = (0..11).map(|i| parent_ts - (10 - i) * 180).collect();
        // The parent of a child at `child_height`.
        let parent_of = |child_height: u64| {
            let mut parent = jetsam_chain::consensus::genesis_header();
            parent.height = child_height - 1;
            parent.timestamp = parent_ts;
            parent
        };
        // Clock 720 s behind the parent: the floor, from the v1.6 height on.
        assert_eq!(template_timestamp(parent_ts - 720, &parent_of(K), &prev, Some(K)), parent_ts - 600);
        assert_eq!(template_timestamp(parent_ts - 720, &parent_of(K + 1), &prev, Some(K)), parent_ts - 600);
        // Below the height, or dormant: the clock above the median.
        assert_eq!(template_timestamp(parent_ts - 720, &parent_of(K - 1), &prev, Some(K)), parent_ts - 720);
        assert_eq!(template_timestamp(parent_ts - 720, &parent_of(K), &prev, None), parent_ts - 720);
        assert_eq!(template_timestamp(parent_ts - 2_000, &parent_of(K - 1), &prev, Some(K)), parent_ts - 899);
        // A clock past the floor is kept.
        assert_eq!(template_timestamp(parent_ts + 5, &parent_of(K), &prev, Some(K)), parent_ts + 5);
    }

    /// The template offers and judges the child's destination objects under
    /// the rules its block is judged by: from the return-over-Base height on,
    /// the return's anchor and bridge; below it, and while the height is
    /// dormant, the L1's.
    #[test]
    fn a_template_takes_the_return_over_bases_anchor_and_bridge_from_its_height() {
        use jetsam_chain::consensus::destination::state::{
            BaseReturnRules, DestinationRules, L1Anchor,
        };
        const HB: u64 = 9_000;
        let base_anchor = L1Anchor {
            period: 1_409,
            committee_root: [9; 32],
        };
        let consensus = DestinationRules::current();
        let l1_bridge = jetsam_chain::consensus::destination::l1_read::L1BridgeParams {
            address: [0x11; 20],
            code_hash: [0x22; 32],
            withdrawals_slot: 9,
            genesis_id_slot: 13,
            genesis_id: [0x33; 32],
        };
        let base_bridge = jetsam_chain::consensus::destination::l1_read::L1BridgeParams {
            address: [0x52; 20],
            ..l1_bridge
        };
        let rules = DestinationRules {
            anchor: None,
            bridge: Some(l1_bridge),
            base_return: BaseReturnRules {
                activation_height: Some(HB),
                anchor: Some(base_anchor),
                bridge: Some(base_bridge),
                ..consensus.base_return
            },
            ..consensus
        };
        let at_h = child_destination_rules(rules, HB);
        assert_eq!(at_h.anchor, Some(base_anchor));
        assert_eq!(at_h.bridge, Some(base_bridge));
        assert_eq!(at_h.network, rules.base_return.network);
        assert_eq!(child_destination_rules(rules, HB + 1).anchor, Some(base_anchor));
        assert_eq!(child_destination_rules(rules, HB - 1), rules);
        let dormant = DestinationRules {
            base_return: BaseReturnRules {
                activation_height: None,
                ..rules.base_return
            },
            ..rules
        };
        assert_eq!(child_destination_rules(dormant, u64::MAX), dormant);
    }

    // -----------------------------------------------------------------------
    // One authorization per source commitment in a template.
    // -----------------------------------------------------------------------

    /// Canonical `WalletAuthorizationBundle` bytes whose source commitment is
    /// keyed by `cap_tag`: the same tag gives the same commitment, a different
    /// tag a different one. `grind_nonce` varies the bytes and leaves the
    /// commitment unchanged. Structurally canonical (it round-trips
    /// `to_bytes`/`from_bytes`); every other field is arbitrary, and mirrors
    /// the shape of the gkr crate's own wire fixture.
    fn fixture_authorization_bytes(cap_tag: u8, grind_nonce: u32) -> Vec<u8> {
        use jetsam_core::{Block128, Block256};
        use jetsam_fri_binius::interleaved_commit::{
            MerkleCap, SourceBatchedMerkleProof, SourceHash,
        };
        use jetsam_fri_binius::zk_capsule_pcs::{
            ZkCapsulePcsMidCommitment, ZkCapsulePcsOpening, ZkCapsulePcsSourceCommitment,
            ZkCapsulePcsTailReveal, ZK_CAPSULE_PCS_MID_SYMBOLS, ZK_CAPSULE_PCS_SOURCE_SYMBOLS,
        };
        use jetsam_fri_binius::zk_phase_a::ZkPhaseAProof;
        use jetsam_gkr::zk_authorization::{
            ZkAuthCapsuleOwnerProof, ZkAuthorizationProof, ZkAuthorizationUpper,
        };
        use jetsam_gkr::zk_mlecheck::ZkMleCheckRoundProof;

        let wide = |i: usize| {
            Block256::new(
                Block128::from(i as u128),
                Block128::from((i as u128).rotate_left(37) ^ 0xC1_0256),
            )
        };
        let hash = |i: usize| -> SourceHash {
            let mut h = [0u8; 32];
            h[..8].copy_from_slice(&(i as u64).to_le_bytes());
            h
        };
        // The source cap: SOURCE_CAP_HASHES (== 8) hashes keyed by `cap_tag`.
        let cap_hash = |i: usize| -> SourceHash {
            let mut h = [0u8; 32];
            h[0] = cap_tag;
            h[1..9].copy_from_slice(&(i as u64).to_le_bytes());
            h
        };
        let owner = ZkAuthCapsuleOwnerProof {
            mask_mu: wide(1),
            rounds: std::array::from_fn(|round| ZkMleCheckRoundProof {
                coeffs_without_constant: std::array::from_fn(|c| wide(round * 16 + c + 2)),
            }),
            mask_final: wide(113),
            terminal_operand_claims: std::array::from_fn(|i| wide(i + 114)),
        };
        let proof = ZkAuthorizationProof {
            source_commitment: ZkCapsulePcsSourceCommitment {
                cap: MerkleCap { hashes: (0..8).map(cap_hash).collect() },
            },
            owner,
            sigma: wide(119),
            phase_a: ZkPhaseAProof::default(),
            phase_b_value: wide(120),
            upper: ZkAuthorizationUpper::new(std::array::from_fn(|i| wide(i + 121))),
            mid_commitment: ZkCapsulePcsMidCommitment {
                cap: MerkleCap { hashes: (0..8).map(hash).collect() },
            },
            tail: ZkCapsulePcsTailReveal {
                coefficients: std::array::from_fn(|i| wide(i + 300)),
            },
            grind_nonce: grind_nonce.into(),
            opening: ZkCapsulePcsOpening {
                source_joint_symbols: (0..ZK_CAPSULE_PCS_SOURCE_SYMBOLS)
                    .map(|i| Block128::from((i + 1_000) as u128))
                    .collect(),
                source_batch: SourceBatchedMerkleProof {
                    siblings: (20_000..20_017).map(hash).collect(),
                },
                mid_symbols: (0..ZK_CAPSULE_PCS_MID_SYMBOLS).map(|i| wide(i + 3_000)).collect(),
                mid_batch: SourceBatchedMerkleProof {
                    siblings: (30_000..30_009).map(hash).collect(),
                },
            },
        };
        jetsam_gkr::WalletAuthorizationBundle { proof }
            .to_bytes()
            .expect("canonical fixture bundle encodes")
    }

    /// The source commitment of `cap_tag` (the grind nonce does not change it).
    fn fixture_cap(cap_tag: u8) -> SourceCommitmentCap {
        jetsam_gkr::WalletAuthorizationBundle::from_bytes(&fixture_authorization_bytes(cap_tag, 0))
            .expect("fixture decodes")
            .proof
            .source_commitment
            .cap
            .hashes
    }

    /// The source commitments of some payments, in order.
    fn caps_of(payments: &[jetsam_tx::PagedSpendIntent]) -> Vec<SourceCommitmentCap> {
        payments.iter().filter_map(payment_source_commitment_cap).collect()
    }

    /// A single-page spend from `input_slot` (distinct slots give distinct
    /// logical txids and no mempool slot conflict). The authorization is set by
    /// the caller.
    fn dedup_page(input_slot: u32) -> jetsam_tx::TxPage {
        use jetsam_tx::{
            output_bitmap_bit, TxBody, TxInput, TxOutput, PAGED_SPEND_END_BIT,
            PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS,
        };
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        inputs[0] = TxInput {
            slot_index: input_slot,
            amount: 1_000,
            creation_id: jetsam_chain::consensus::params::coinbase_creation_id(3),
        };
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput { slot_index: input_slot + 1, amount: 900, owner: Address([0xB6; 32]) };
        jetsam_tx::TxPage::new(TxBody {
            epoch_anchor: [7u8; 32],
            fee: 100,
            input_owner: Address([0xA5; 32]),
            inputs,
            outputs,
            validity_bitmap: 1 | output_bitmap_bit(0) | PAGED_SPEND_START_BIT | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        })
        .unwrap()
    }

    fn payment_with_cap(
        input_slot: u32,
        cap_tag: u8,
        grind_nonce: u32,
    ) -> jetsam_tx::PagedSpendIntent {
        jetsam_tx::PagedSpendIntent::new(
            vec![dedup_page(input_slot)],
            fixture_authorization_bytes(cap_tag, grind_nonce),
        )
        .unwrap()
    }

    fn committee_update_carrying(
        payment: jetsam_tx::PagedSpendIntent,
    ) -> jetsam_mempool::destination::CommitteeUpdateIntent {
        jetsam_mempool::destination::CommitteeUpdateIntent { payload: vec![0u8; 4], payment }
    }

    fn release_carrying(
        n: u64,
        payment: jetsam_tx::PagedSpendIntent,
    ) -> jetsam_mempool::destination::ReleaseIntent {
        jetsam_mempool::destination::ReleaseIntent {
            release: jetsam_chain::consensus::vault::VaultRelease {
                n,
                owner: Address([0xA1; 32]),
                amount: 1_000,
                storage_proof: Vec::new(),
            },
            finality: Vec::new(),
            account_proof: Vec::new(),
            payment,
            base: None,
            fast: None,
        }
    }

    fn guardian_candidate_carrying(
        seq: u64,
        payment: jetsam_tx::PagedSpendIntent,
    ) -> jetsam_mempool::guardian::HeldGuardian {
        let funder = Address([0x71; 32]);
        let object = jetsam_chain::consensus::guardian::RewardFund { funder, amount: 5 }.object();
        jetsam_mempool::guardian::HeldGuardian {
            seq,
            group: jetsam_mempool::guardian::group_facts(&payment.pages, funder, 100),
            intent: jetsam_mempool::guardian::GuardianIntent { object, payment },
        }
    }

    fn selected_with_cap(
        input_slot: u32,
        cap_tag: u8,
        grind_nonce: u32,
    ) -> jetsam_mempool::SelectedMempoolEntry {
        let pages = vec![dedup_page(input_slot)];
        jetsam_mempool::SelectedMempoolEntry {
            logical_txid: jetsam_tx::validate_paged_spend(&pages).unwrap().logical_txid,
            pages,
            cached_authorization: Some(fixture_authorization_bytes(cap_tag, grind_nonce)),
        }
    }

    /// A reward-funding guardian candidate for `fund_address`, arrival `seq`,
    /// its payment carrying the fixture authorization keyed by
    /// `(cap_tag, grind_nonce)` and paying `amount` into the reward pool.
    fn funding_candidate(
        seq: u64,
        fund_address: Address,
        amount: u64,
        cap_tag: u8,
        grind_nonce: u32,
    ) -> jetsam_mempool::guardian::HeldGuardian {
        use jetsam_tx::{
            output_bitmap_bit, TxBody, TxInput, TxOutput, TxPage, PAGED_SPEND_END_BIT,
            PAGED_SPEND_START_BIT, TX_INPUTS, TX_OUTPUTS,
        };
        let object = jetsam_chain::consensus::guardian::RewardFund { funder: fund_address, amount }
            .object();
        let fee = 50_000u64;
        let slot = 8 * (seq as u32 + 1);
        let mut inputs = [TxInput::dummy(); TX_INPUTS];
        inputs[0] = TxInput { slot_index: slot, amount: amount + fee, creation_id: 50 };
        let mut outputs = [TxOutput::dummy(); TX_OUTPUTS];
        outputs[0] = TxOutput {
            slot_index: slot + 1,
            amount,
            owner: jetsam_chain::consensus::guardian::REWARD_POOL,
        };
        outputs[1] = TxOutput { slot_index: slot + 2, amount: 0, owner: object.marker() };
        let page = TxPage::new(TxBody {
            epoch_anchor: [7u8; 32],
            fee,
            input_owner: fund_address,
            inputs,
            outputs,
            validity_bitmap: 1
                | output_bitmap_bit(0)
                | output_bitmap_bit(1)
                | PAGED_SPEND_START_BIT
                | PAGED_SPEND_END_BIT,
            is_coinbase: false,
        })
        .unwrap();
        let payment =
            jetsam_tx::PagedSpendIntent::new(vec![page], fixture_authorization_bytes(cap_tag, grind_nonce))
                .unwrap();
        jetsam_mempool::guardian::HeldGuardian {
            seq,
            group: jetsam_mempool::guardian::group_facts(&payment.pages, fund_address, fee),
            intent: jetsam_mempool::guardian::GuardianIntent { object, payment },
        }
    }

    /// A branch a reward funding does not consult.
    struct FundingBranch;
    impl jetsam_chain::consensus::guardian::GuardianBranch for FundingBranch {
        fn block_id(&self, _: u64) -> Option<[u8; 32]> {
            None
        }
        fn chain_work(&self, _: u64) -> Option<[u8; 32]> {
            None
        }
    }

    fn seqs(candidates: &[jetsam_mempool::guardian::HeldGuardian]) -> Vec<u64> {
        candidates.iter().map(|held| held.seq).collect()
    }

    /// The fixture matches within a tag and differs across tags, and a
    /// different grind nonce changes the bytes but not the source commitment.
    /// Guards every test below.
    #[test]
    fn source_commitment_fixture_matches_within_a_tag_and_differs_across_tags() {
        assert_eq!(fixture_cap(1), fixture_cap(1), "same tag => same source commitment");
        assert_ne!(fixture_cap(1), fixture_cap(2), "different tag => different source commitment");
        assert_ne!(
            fixture_authorization_bytes(1, 100),
            fixture_authorization_bytes(1, 200),
            "a different grind nonce gives different bytes"
        );
        let cap_of = |bytes: &[u8]| {
            jetsam_gkr::WalletAuthorizationBundle::from_bytes(bytes)
                .expect("fixture decodes")
                .proof
                .source_commitment
                .cap
                .hashes
        };
        assert_eq!(
            cap_of(&fixture_authorization_bytes(1, 100)),
            cap_of(&fixture_authorization_bytes(1, 200)),
            "the same tag gives the same source commitment whatever the grind nonce"
        );
    }

    /// The offer keeps the first of two payments that share a source
    /// commitment and drops the later one via `without`.
    #[test]
    fn offer_keeps_one_authorization_per_source_commitment() {
        let offer = crate::destination_slot::DestinationOffer {
            committee_update: Some(committee_update_carrying(payment_with_cap(10, 1, 1))),
            releases: vec![release_carrying(3, payment_with_cap(20, 1, 2))],
            ..Default::default()
        };
        let (offer, caps) = dedup_offer_source_commitments(offer);
        assert!(offer.committee_update.is_some(), "the first offer payment is kept");
        assert!(offer.releases.is_empty(), "the later one is removed via `without`");
        assert_eq!(caps.len(), 1, "one source commitment kept");
    }

    /// Two vault releases share one source commitment: the first is kept and
    /// the later one removed via `without`.
    #[test]
    fn two_releases_of_one_source_keep_one_authorization() {
        let offer = crate::destination_slot::DestinationOffer {
            releases: vec![
                release_carrying(3, payment_with_cap(20, 40, 1)),
                release_carrying(4, payment_with_cap(30, 40, 2)),
            ],
            ..Default::default()
        };
        let (offer, caps) = dedup_offer_source_commitments(offer);
        assert_eq!(
            offer.releases.iter().map(|r| r.release.n).collect::<Vec<_>>(),
            vec![3],
            "the first release is kept, the later repeat removed via `without`"
        );
        assert_eq!(caps.len(), 1, "one source commitment kept");
    }

    /// A guardian candidate sharing a source commitment already kept by the
    /// offer is left out before planning; a distinct candidate stays.
    #[test]
    fn guardian_candidate_sharing_an_offer_source_commitment_is_left_out() {
        let offer = crate::destination_slot::DestinationOffer {
            committee_update: Some(committee_update_carrying(payment_with_cap(10, 3, 1))),
            ..Default::default()
        };
        let (_offer, offer_caps) = dedup_offer_source_commitments(offer);
        let candidates = vec![
            guardian_candidate_carrying(0, payment_with_cap(30, 3, 2)),
            guardian_candidate_carrying(1, payment_with_cap(40, 9, 1)),
        ];
        let kept = drop_guardian_candidates_sharing_a_source_commitment(candidates, &offer_caps);
        assert_eq!(seqs(&kept), vec![1], "the candidate sharing the offer's cap is left out");
    }

    /// Guardian candidates keep the first of any that share a source
    /// commitment.
    #[test]
    fn guardian_candidates_keep_one_authorization_per_source_commitment() {
        let candidates = vec![
            guardian_candidate_carrying(0, payment_with_cap(30, 5, 1)),
            guardian_candidate_carrying(1, payment_with_cap(40, 5, 2)),
            guardian_candidate_carrying(2, payment_with_cap(50, 6, 1)),
        ];
        let kept = drop_guardian_candidates_sharing_a_source_commitment(candidates, &[]);
        assert_eq!(seqs(&kept), vec![0, 2], "the first is kept, the later repeat left out");
    }

    /// A held payment sharing a source commitment already kept by a section is
    /// left out; a distinct held payment is kept.
    #[test]
    fn a_held_payment_sharing_a_kept_source_commitment_is_left_out() {
        let offer = crate::destination_slot::DestinationOffer {
            committee_update: Some(committee_update_carrying(payment_with_cap(10, 7, 1))),
            ..Default::default()
        };
        let (_offer, offer_caps) = dedup_offer_source_commitments(offer);
        let held = vec![payment_with_cap(60, 8, 1), payment_with_cap(70, 7, 2)];
        let kept = drop_held_payments_sharing_a_source_commitment(held, &offer_caps);
        assert_eq!(caps_of(&kept), vec![fixture_cap(8)], "only the distinct held payment is kept");
    }

    /// Held payments keep the first of any that share a source commitment;
    /// distinct held payments are all kept.
    #[test]
    fn held_payments_keep_one_authorization_per_source_commitment() {
        let colliding = vec![payment_with_cap(60, 11, 1), payment_with_cap(70, 11, 2)];
        assert_eq!(
            caps_of(&drop_held_payments_sharing_a_source_commitment(colliding, &[])),
            vec![fixture_cap(11)],
            "the first is kept, the later repeat left out"
        );
        let distinct = vec![payment_with_cap(60, 11, 1), payment_with_cap(70, 12, 1)];
        assert_eq!(
            drop_held_payments_sharing_a_source_commitment(distinct, &[]).len(),
            2,
            "distinct held payments are kept"
        );
    }

    /// A held payment sharing a source commitment with the planned guardian
    /// offer is left out; a distinct held payment is kept.
    #[test]
    fn a_held_payment_sharing_a_planned_guardian_source_commitment_is_left_out() {
        let guardian_offer = crate::guardian_slot::GuardianOffer {
            held: vec![guardian_candidate_carrying(0, payment_with_cap(30, 13, 1))],
        };
        let mut seen = Vec::new();
        seed_source_commitment_caps(&mut seen, guardian_offer.payments());
        let held = vec![payment_with_cap(60, 14, 1), payment_with_cap(70, 13, 2)];
        let kept = drop_held_payments_sharing_a_source_commitment(held, &seen);
        assert_eq!(
            caps_of(&kept),
            vec![fixture_cap(14)],
            "the held payment sharing the planned guardian cap is left out, the distinct one kept"
        );
    }

    /// Through the grouped filter: the guardian offer the planner places seeds
    /// the set, so a held payment sharing its source commitment is left out and
    /// a distinct one is kept.
    #[test]
    fn the_grouped_filter_seeds_held_payments_with_the_planned_guardian() {
        let held = vec![payment_with_cap(60, 14, 1), payment_with_cap(70, 13, 2)];
        let (_, _, kept, _) = filter_special_source_commitments(
            crate::destination_slot::DestinationOffer::default(),
            Vec::new(),
            held,
            |_offer, _candidates| crate::guardian_slot::GuardianOffer {
                held: vec![guardian_candidate_carrying(0, payment_with_cap(30, 13, 1))],
            },
        );
        assert_eq!(
            caps_of(&kept),
            vec![fixture_cap(14)],
            "the held payment repeating the planned guardian is left out, the distinct one kept"
        );
    }

    /// A funding pair before the latch funds nothing when one half is left out
    /// for sharing a source commitment the offer keeps. The real planner places
    /// the pair when both halves are present (F-4), and none when only one is.
    #[test]
    fn a_guardian_funding_pair_losing_one_half_to_a_kept_cap_funds_nothing() {
        use jetsam_chain::consensus::development_allocation::{
            LAB_FUND_ADDRESS, NETWORK_FUND_ADDRESS,
        };
        use jetsam_chain::consensus::params::MICRO_PER_JTM;
        let amount = 5 * MICRO_PER_JTM;
        let rules = jetsam_chain::consensus::guardian::GuardianRules {
            activation_height: Some(1_000),
            delegation_height: Some(1_064),
            ..jetsam_chain::consensus::guardian::GuardianRules::consensus()
        };
        let state = jetsam_chain::consensus::guardian::GuardianState::at_v1_7(10);
        let height = 1_065;
        let any_anchor = |_: &[u8; 32]| true;
        let plan = |offer: &crate::destination_slot::DestinationOffer, candidates| {
            crate::guardian_slot::plan_guardian_offer(
                &state,
                &rules,
                height,
                &FundingBranch,
                candidates,
                &any_anchor,
                &offer.section_for(&offer.payment_order()),
            )
        };

        // Both halves present and distinct: the planner places the pair.
        let both = vec![
            funding_candidate(0, NETWORK_FUND_ADDRESS, amount, 20, 1),
            funding_candidate(1, LAB_FUND_ADDRESS, amount, 21, 1),
        ];
        let (_, control_offer, _, _) = filter_special_source_commitments(
            crate::destination_slot::DestinationOffer::default(),
            both,
            Vec::new(),
            plan,
        );
        assert_eq!(control_offer.held.len(), 2, "both halves present: the pair is placed");

        // One half repeats a cap the offer keeps: it is left out before
        // planning, so the half pair that is left funds nothing.
        let offer = crate::destination_slot::DestinationOffer {
            committee_update: Some(committee_update_carrying(payment_with_cap(10, 30, 1))),
            ..Default::default()
        };
        let candidates = vec![
            funding_candidate(0, NETWORK_FUND_ADDRESS, amount, 30, 2),
            funding_candidate(1, LAB_FUND_ADDRESS, amount, 31, 1),
        ];
        let (offer, guardian_offer, held, _) =
            filter_special_source_commitments(offer, candidates, Vec::new(), plan);
        assert!(guardian_offer.is_empty(), "a half pair funds nothing");
        assert!(
            !live_authorizations_repeat_a_source_commitment(
                offer
                    .payments()
                    .map(|p| p.authorization_bytes.as_slice())
                    .chain(guardian_offer.payments().map(|p| p.authorization_bytes.as_slice()))
                    .chain(held.iter().map(|p| p.authorization_bytes.as_slice()))
            ),
            "no source commitment repeats across the sections"
        );
    }

    /// The seeded selection keeps one authorization per source commitment: an
    /// entry repeating a seeded cap is dropped, and unseeded, the first of each
    /// is kept.
    #[test]
    fn seeded_selection_keeps_one_authorization_per_source_commitment() {
        let entries = vec![selected_with_cap(80, 1, 1), selected_with_cap(90, 2, 1)];
        let kept = drop_duplicate_source_commitments_seeded(entries, vec![fixture_cap(1)]);
        assert_eq!(kept.len(), 1, "the entry repeating the seeded cap is dropped");
        assert_eq!(
            kept[0].logical_txid,
            selected_with_cap(90, 2, 1).logical_txid,
            "the other entry is kept"
        );

        let entries = vec![
            selected_with_cap(80, 1, 1),
            selected_with_cap(90, 1, 2),
            selected_with_cap(100, 2, 1),
        ];
        assert_eq!(
            drop_duplicate_source_commitments_seeded(entries, Vec::new()).len(),
            2,
            "unseeded, the first of each source commitment is kept"
        );
    }

    /// The check detects a repeated source commitment among authorizations
    /// (repeats that differ byte for byte included), and authorizations that do
    /// not decode never trip it.
    #[test]
    fn detects_a_repeated_source_commitment_among_authorizations() {
        let a = fixture_authorization_bytes(1, 1);
        let b = fixture_authorization_bytes(1, 2);
        let c = fixture_authorization_bytes(2, 1);
        assert!(live_authorizations_repeat_a_source_commitment(
            [a.as_slice(), b.as_slice()].into_iter()
        ));
        assert!(!live_authorizations_repeat_a_source_commitment(
            [a.as_slice(), c.as_slice()].into_iter()
        ));
        let undecodable = vec![0xFFu8; 8];
        assert!(
            !live_authorizations_repeat_a_source_commitment(
                [undecodable.as_slice(), undecodable.as_slice()].into_iter()
            ),
            "an authorization that does not decode contributes no cap"
        );
    }
}
