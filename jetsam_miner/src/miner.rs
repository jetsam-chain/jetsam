// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! `BlockMiner` — phase-ordered block-production orchestrator.
//!
//! ## Block production design
//!
//! ```text
//! loop {
//!   template + complete nonce-independent HistoryStep proof
//!   bounded parallel PoW search
//!   seal exact nonce/header into the prepared terminal
//!   atomic commit + broadcast
//! }
//! ```
//!
//! Internal mining has one Rayon pool below the host-visible CPU ceiling. CPU
//! heavy phases reuse that same pool in order; there is no permanent one-core
//! PoW reservation and no independent prover pool. Every process starts with
//! a 25-page template budget and may jump directly to 255 pages only when
//! complete proof-class timings support the 20-second target.
//! External miner mode disables internal PoW, so the node can spend its CPUs on
//! template and HistoryStep preparation, validation, RPC, and P2P while miners run elsewhere.
//!
//! Template refresh triggers (see run loop):
//!   1. Heartbeat every `refresh_interval_secs` seconds (safety net)
//!   2. First `TxAdmitted` while a coinbase-only template is being mined
//!   3. New chain tip from P2P (block received or snapshot applied)

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use tokio::sync::{broadcast, watch, RwLock};
use tokio::time::interval;

use jetsam_chain::consensus::paged_spend::BlockProofClass;
use jetsam_chain::consensus::pow::block_id;
use jetsam_chain::storage::MdbxChainContext;
use jetsam_mempool::{AsyncMempool, MempoolEvent};
use jetsam_poseidon2b::primitives::Address;

use crate::block_production::{PreparedBlockAttempt, ProvedBlock};

/// The prover for a block at a given height.
///
/// A hardfork that changes the relation changes the matrices, so the pack
/// that proves a block is a function of that block's height, not of the tip
/// the node happened to have when it started. A producer that resolved this
/// once would prove the first post-fork block with the pre-fork matrices and
/// halt until someone restarted it — a one-block restart window nobody can
/// hit on purpose.
pub type HistoryStepRuntimeSelector = Arc<
    dyn Fn(u64) -> Option<Arc<jetsam_recursive::acceptance::history_step::HistoryStepRuntime>>
        + Send
        + Sync,
>;
use crate::cpu_budget::{
    configure_process_cpu_budget, configured_process_cpu_budget, install_history_step_phase_cpu,
    install_pow_phase_cpu, ProcessCpuBudgetMode,
};
use crate::proof_capacity::AdaptiveProofCapacity;
use crate::template::{
    mining_launch_is_open, TemplateBuilder, TemplateChainSnapshot, TemplateRefreshTrigger,
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the block miner.
#[derive(Debug, Clone)]
pub struct MinerConfig {
    /// Address that receives the coinbase reward.
    pub miner_address: Address,
    /// Safety-net heartbeat interval (seconds).
    ///
    /// Fires only if the miner has been stuck without a block for this long.
    /// Normal template refreshes happen immediately when the parent, dynamic
    /// payout, or coinbase-only mempool input changes.
    /// This timer exists only for edge cases where both are silent.
    ///
    /// Must be > the block interval to avoid firing during active proving and
    /// inserting unnecessary coinbase blocks. Default: 5 × the released 90 s
    /// interval, 450 s.
    pub refresh_interval_secs: u64,
}

/// The default safety-net heartbeat: five released (90 s) intervals, 450 s.
///
/// JETSAM CHANGE (v1.5): deliberately NOT read at a height. It is a timer set
/// once when the miner starts, not a rule a block is judged by, and a node
/// started before the v1.5 height keeps running across it. 450 s is still
/// 2.5 intervals of the 180-second v1.5 block — above one interval, which is
/// all the contract asks — and keeping it leaves every pre-v1.5 behaviour of
/// the miner unchanged. The assertion below holds it to that on both sides.
pub const DEFAULT_REFRESH_INTERVAL_SECS: u64 = jetsam_chain::consensus::params::BLOCK_TIME * 5;

const _: () = assert!(
    DEFAULT_REFRESH_INTERVAL_SECS > jetsam_chain::consensus::params::BLOCK_TIME
        && DEFAULT_REFRESH_INTERVAL_SECS > jetsam_chain::consensus::params::BLOCK_TIME_V1_5,
    "the heartbeat must outlast one block interval on both sides of the v1.5 height"
);

impl Default for MinerConfig {
    fn default() -> Self {
        Self {
            miner_address: Address([0u8; 32]),
            refresh_interval_secs: DEFAULT_REFRESH_INTERVAL_SECS,
        }
    }
}

impl MinerConfig {
    pub fn with_address(mut self, addr: Address) -> Self {
        self.miner_address = addr;
        self
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Events emitted by the miner for P2P broadcast and local status.
#[derive(Debug, Clone)]
pub enum MinerEvent {
    /// A complete block was proved and committed atomically.
    BlockFound {
        height: u64,
        hash: [u8; 32],
        n_txs: usize,
        pow_nonce: u128,
        /// The only network/storage representation of a non-genesis block.
        bundle: jetsam_chain::AcceptedBlockBundle,
    },
    /// Template refreshed.
    TemplateRefreshed {
        height: u64,
        n_txs: usize,
        trigger: TemplateRefreshTrigger,
    },
    /// Mining cancelled (new P2P block or heartbeat).
    MiningCancelled { reason: String },
    /// Witness preparation or HistoryStep proving failed; the block is abandoned.
    ProveFailed { height: u64, error: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MiningMempoolRefresh {
    TransactionAdmitted,
    /// v1.7: a destination object (a release, a committee update) was
    /// admitted; the template is rebuilt even when it carries transactions.
    DestinationObjectAdmitted,
    ReceiverLagged(u64),
}

/// Wait for a mempool event that can actually change a coinbase-only
/// template. Confirmations and evictions emitted while applying our own block
/// belong to the previous height and must not cancel fresh PoW on the next
/// height.
#[cfg(test)]
async fn next_mining_mempool_refresh(
    receiver: &mut broadcast::Receiver<MempoolEvent>,
) -> MiningMempoolRefresh {
    next_mining_mempool_refresh_with(receiver, true, true).await
}

/// [`next_mining_mempool_refresh`] for a template that is coinbase-only or
/// not: a plain admission refreshes only a coinbase-only template; the
/// admission of a destination object refreshes any (SPEC retour §1.3: a
/// release waits for one block less at the p90) while
/// `destination_may_cancel` (NO-2: once per parent, [`destination_may_cancel`]).
async fn next_mining_mempool_refresh_with(
    receiver: &mut broadcast::Receiver<MempoolEvent>,
    coinbase_only: bool,
    destination_may_cancel: bool,
) -> MiningMempoolRefresh {
    loop {
        match receiver.recv().await {
            Ok(MempoolEvent::TxAdmitted { .. }) if coinbase_only => {
                return MiningMempoolRefresh::TransactionAdmitted;
            }
            Ok(MempoolEvent::DestinationObjectAdmitted { .. }) if destination_may_cancel => {
                return MiningMempoolRefresh::DestinationObjectAdmitted;
            }
            Ok(
                MempoolEvent::TxAdmitted { .. }
                | MempoolEvent::DestinationObjectAdmitted { .. }
                | MempoolEvent::TxConfirmed { .. }
                | MempoolEvent::TxEvicted { .. }
                | MempoolEvent::TxAuthorizationVerified { .. }
                | MempoolEvent::BridgeIntentAdmitted { .. },
            ) => {}
            // With user pages, a missed destination admission is all the lag
            // may hide: the same budget (NO-2).
            Err(broadcast::error::RecvError::Lagged(skipped))
                if coinbase_only || destination_may_cancel =>
            {
                return MiningMempoolRefresh::ReceiverLagged(skipped);
            }
            Err(broadcast::error::RecvError::Lagged(_)) => {}
            Err(broadcast::error::RecvError::Closed) => {
                return std::future::pending().await;
            }
        }
    }
}

/// NO-2 (audit 13/11): whether a destination admission may still cancel the
/// search on `parent`, the one it cancelled last being `spent_on`: once per
/// parent. An intent renewed every few seconds otherwise cancelled every
/// search (and every one prepared meanwhile) before a second of proof of
/// work; what a later admission brings waits for the next template.
fn destination_may_cancel(spent_on: Option<[u8; 32]>, parent: [u8; 32]) -> bool {
    spent_on != Some(parent)
}

/// What a prepared, proof-valid attempt is still good for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreparedAttemptGate {
    /// Same parent, no template input change, canonical sync authority held
    /// and exact frontier authorization present: search its nonce.
    Search,
    /// The attempt no longer describes the next block on the canonical tip.
    Stale,
    /// Shutdown, or a readiness channel closed.
    Stop,
}

/// Hold a prepared attempt until its nonce may be searched, before the first
/// search and again whenever frontier authorization interrupts one.
///
/// The HistoryStep proof binds the template — its parent, body and payout —
/// and nothing about peer frontier reports, which can lapse and return on the
/// same tip. The attempt is therefore kept across such a pause
/// and dropped only when its parent is no longer the tip, a template input
/// changed, or canonical sync authority was lost.
async fn gate_prepared_attempt_for_nonce_search<F, Fut>(
    height: u64,
    nonce_network_ready: &mut watch::Receiver<bool>,
    proof_network_ready: &mut watch::Receiver<bool>,
    template_changes: &mut broadcast::Receiver<()>,
    stopped: &AtomicBool,
    mut parent_is_still_tip: F,
) -> PreparedAttemptGate
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    if !*proof_network_ready.borrow() {
        tracing::debug!(
            height,
            "prepared template lost canonical sync authority before PoW"
        );
        return PreparedAttemptGate::Stale;
    }
    // Preparation may be expensive. Refuse to spend PoW on a parent
    // that was replaced while it ran; the final commit repeats this
    // exact-parent check under the canonical write lock.
    if !parent_is_still_tip().await {
        tracing::debug!(height, "prepared template parent changed before PoW");
        return PreparedAttemptGate::Stale;
    }
    match template_changes.try_recv() {
        Ok(()) => {
            tracing::debug!(height, "prepared template input changed before PoW");
            return PreparedAttemptGate::Stale;
        }
        Err(broadcast::error::TryRecvError::Lagged(skipped)) => {
            tracing::debug!(
                height,
                skipped,
                "template-change receiver lagged before PoW"
            );
            return PreparedAttemptGate::Stale;
        }
        Err(broadcast::error::TryRecvError::Empty) => {}
        Err(broadcast::error::TryRecvError::Closed) => unreachable!(),
    }

    // Frontier authorization may lag an ordinary child commit by one
    // compact header round-trip. Preserve the expensive prepared
    // transition while waiting; only a real parent/sync change makes
    // it stale.
    if !*nonce_network_ready.borrow() {
        tracing::info!(
            height,
            "miner: proof ready; waiting for exact frontier authorization"
        );
        loop {
            if stopped.load(Ordering::Acquire) {
                return PreparedAttemptGate::Stop;
            }
            tokio::select! {
                readiness = nonce_network_ready.changed() => {
                    match readiness {
                        Ok(()) if *nonce_network_ready.borrow() => break,
                        Ok(()) => {}
                        Err(_) => return PreparedAttemptGate::Stop,
                    }
                }
                readiness = proof_network_ready.changed() => {
                    match readiness {
                        Ok(()) if !*proof_network_ready.borrow() => {
                            tracing::info!(height, "miner: canonical sync changed while awaiting frontier authorization");
                            return PreparedAttemptGate::Stale;
                        }
                        Ok(()) => {}
                        Err(_) => return PreparedAttemptGate::Stop,
                    }
                }
                template_change = template_changes.recv() => {
                    match template_change {
                        Ok(()) | Err(broadcast::error::RecvError::Lagged(_)) => {
                            tracing::debug!(height, "prepared template parent changed while awaiting frontier authorization");
                            return PreparedAttemptGate::Stale;
                        }
                        Err(broadcast::error::RecvError::Closed) => unreachable!(),
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
        if !parent_is_still_tip().await || !*proof_network_ready.borrow() {
            tracing::debug!(height, "prepared template became stale before nonce search");
            return PreparedAttemptGate::Stale;
        }
    }
    PreparedAttemptGate::Search
}

// ---------------------------------------------------------------------------
// BlockMiner
// ---------------------------------------------------------------------------

/// The main block production orchestrator.
/// Callback invoked synchronously inside `apply_found_block`, before the mempool
/// is updated. Enables the built-in wallet to capture receipts race-free:
/// by the time `getMempoolSize` drops to 0, the receipt is already stored.
///
/// Remote wallets subscribe via the P2P block event instead.
pub type BlockAppliedHook = Arc<dyn Fn(&jetsam_chain::block::Block) + Send + Sync>;
/// Resolves the payout address immediately before each template is built.
/// Used by the built-in wallet when no explicit mining address is configured.
pub type MiningPayoutResolver = Arc<dyn Fn() -> Address + Send + Sync>;
/// Optional node-wide ordering gate for canonical chain operations which also
/// replace wallet/mempool views (snapshot install, reorg, mining apply).
pub type ChainOperationGate = Arc<tokio::sync::Mutex<()>>;
fn resolve_mining_payout(configured: Address, resolver: Option<&MiningPayoutResolver>) -> Address {
    resolver.map(|resolve| resolve()).unwrap_or(configured)
}

pub struct BlockMiner {
    config: MinerConfig,
    mempool: AsyncMempool,
    chain: Arc<RwLock<MdbxChainContext>>,
    events: broadcast::Sender<MinerEvent>,
    /// Cancel flag: set to abort current PoW search and restart.
    cancel_pow: Arc<AtomicBool>,
    /// Permanent stop flag: set only by stop(), never reset. The main loop
    /// checks this at the top of each iteration and breaks cleanly.
    stopped: Arc<AtomicBool>,
    /// Stable permission to construct the recursive proof for the committed
    /// parent. Ordinary child commits do not revoke it.
    proof_network_ready: watch::Receiver<bool>,
    /// Exact authorization to search a nonce for the current template parent.
    /// This may pause briefly while fresh frontier reports are collected,
    /// without throwing away an already prepared proof-valid template.
    nonce_network_ready: watch::Receiver<bool>,
    /// Edge-triggered changes which invalidate a prepared template: a new
    /// canonical tip or a dynamic wallet payout switch.
    template_changes: broadcast::Receiver<()>,
    /// Keep the channel open for library-only miners even when their caller
    /// does not retain a sender after construction.
    _template_change_sender: broadcast::Sender<()>,
    history_step_runtime_for_height: HistoryStepRuntimeSelector,
    ghost_authorization:
        Arc<jetsam_recursive::acceptance::history_step::PreparedHistoryStepGhostAuthorization>,
    /// Optional hook called synchronously after block is applied to chain, before
    /// the mempool is updated. Used by the built-in wallet to generate receipts
    /// race-free (receipt ready before getMempoolSize → 0 is observable).
    on_block_applied: Option<BlockAppliedHook>,
    /// Optional dynamic payout. Explicitly configured miner addresses leave
    /// this unset and continue to use `config.miner_address`.
    payout_resolver: Option<MiningPayoutResolver>,
    /// When installed by the full node, prevents a template capture or found
    /// block apply from entering the interval between snapshot commit and the
    /// corresponding mempool/wallet reload. Library-only miners may leave it
    /// unset when no external state-replacement path exists.
    chain_operation_gate: Option<ChainOperationGate>,
    /// The node's v1.5 client objects (M3.8): offered to every template,
    /// told of every block this miner commits.
    client_source: Option<crate::client_slot::SharedMinerClientSource>,
}

impl BlockMiner {
    pub fn new(
        config: MinerConfig,
        mempool: AsyncMempool,
        chain: Arc<RwLock<MdbxChainContext>>,
        proof_network_ready: watch::Receiver<bool>,
        nonce_network_ready: watch::Receiver<bool>,
        template_change_sender: broadcast::Sender<()>,
        history_step_runtime_for_height: HistoryStepRuntimeSelector,
        ghost_authorization: Arc<
            jetsam_recursive::acceptance::history_step::PreparedHistoryStepGhostAuthorization,
        >,
    ) -> (Self, broadcast::Receiver<MinerEvent>) {
        let (events, rx) = broadcast::channel(32);
        let cpu_plan = configured_process_cpu_budget()
            .map(Ok)
            .unwrap_or_else(|| configure_process_cpu_budget(ProcessCpuBudgetMode::InternalMiner))
            .unwrap_or_else(|error| {
                panic!("invalid process CPU budget for internal miner: {error}")
            });
        assert!(
            cpu_plan.pow_phase_threads > 0,
            "internal miner requires a process CPU budget with PoW enabled"
        );
        let pow_threads = cpu_plan.pow_phase_threads;
        let history_step_threads = cpu_plan.history_step_phase_threads;
        tracing::debug!(
            pow_threads,
            history_step_threads,
            "internal miner bounded PoW and HistoryStep pool configured"
        );
        let miner = Self {
            config,
            mempool,
            chain,
            events,
            cancel_pow: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
            proof_network_ready,
            nonce_network_ready,
            template_changes: template_change_sender.subscribe(),
            _template_change_sender: template_change_sender,
            history_step_runtime_for_height,
            ghost_authorization,
            on_block_applied: None,
            payout_resolver: None,
            chain_operation_gate: None,
            client_source: None,
        };
        (miner, rx)
    }

    /// Register a callback to be called synchronously after each block is applied
    /// to the chain, before the mempool is updated. The built-in wallet uses this
    /// to generate payment receipts race-free at any mining speed.
    pub fn set_block_applied_hook(&mut self, hook: BlockAppliedHook) {
        self.on_block_applied = Some(hook);
    }

    /// Resolve the wallet's active address for every future template.
    pub fn set_payout_resolver(&mut self, resolver: MiningPayoutResolver) {
        self.payout_resolver = Some(resolver);
    }

    /// Serialize template capture and canonical apply with node-wide snapshot
    /// and reorg replacement. The gate is held only while shared boundaries
    /// are captured/updated, never while HistoryStep proving or PoW runs.
    pub fn set_chain_operation_gate(&mut self, gate: ChainOperationGate) {
        self.chain_operation_gate = Some(gate);
    }

    /// Offer the node's v1.5 client objects (held client proofs and
    /// registrations, with their payments) to every template.
    pub fn set_client_source(&mut self, source: crate::client_slot::SharedMinerClientSource) {
        self.client_source = Some(source);
    }

    /// Cancel the current PoW search (call when a new P2P block arrives).
    pub fn cancel_current_pow(&self) {
        self.cancel_pow.store(true, Ordering::Relaxed);
    }

    /// Signal the miner to stop after the current search iteration.
    /// Sets both the permanent `stopped` flag (causes the loop to break) and
    /// `cancel_pow` (causes the current PoW chunk to abort quickly).
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.cancel_pow.store(true, Ordering::SeqCst);
        tracing::info!("miner stop signal sent — Rayon threads will exit at next iteration");
    }

    pub fn subscribe(&self) -> broadcast::Receiver<MinerEvent> {
        self.events.subscribe()
    }

    /// Return a cloned handle to the PoW cancel flag.
    /// Call `handle.store(true, Ordering::SeqCst)` to stop mining cleanly.
    /// This must be called BEFORE `run()` consumes the miner.
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        self.cancel_pow.clone()
    }

    /// Return a cloned handle to the permanent shutdown flag.
    /// Set to `true` (with `Ordering::Release`) to signal the miner loop to
    /// exit after the current PoW chunk finishes. Combine with `stop_handle()`
    /// to also abort the current PoW immediately.
    /// This must be called BEFORE `run()` consumes the miner.
    pub fn stopped_handle(&self) -> Arc<AtomicBool> {
        self.stopped.clone()
    }

    async fn wait_for_proof_network(&mut self) -> bool {
        if *self.proof_network_ready.borrow() {
            return true;
        }
        tracing::info!("miner: waiting for a synchronized authenticated chain view");
        loop {
            if self.stopped.load(Ordering::Acquire) {
                return false;
            }
            tokio::select! {
                result = self.proof_network_ready.changed() => {
                    if result.is_err() {
                        tracing::info!("miner: proof readiness channel closed");
                        return false;
                    }
                    if *self.proof_network_ready.borrow() {
                        tracing::info!("miner: synchronized chain view ready for proving");
                        return true;
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
    }

    /// Main mining loop. Run in a dedicated `tokio::spawn` task.
    /// Never returns under normal operation.
    pub async fn run(mut self) {
        let builder =
            TemplateBuilder::new(self.mempool.clone()).with_client_source(self.client_source.clone());
        let cancel = self.cancel_pow.clone();
        let mut heartbeat = interval(Duration::from_secs(self.config.refresh_interval_secs));
        let mut mempool_events = self.mempool.subscribe();
        // NO-2: the parent a destination admission last cancelled the search on.
        let mut destination_cancel_spent_on: Option<[u8; 32]> = None;
        // Measured once, from this node's own frozen bank: a class whose
        // terminal exceeds the consensus cap can never be published, and a
        // template built in it wastes the proof of work that found it.
        // Measured against the pack that governs the next block. A pack
        // switch at the fork height changes the terminal sizes, so this is
        // re-measured when the producer first builds a template past it —
        // see the `align_terminal_measurement_to_height` call below, which
        // runs before every template and measures only on the boundary.
        let next_height = {
            let ctx = self.chain.read().await;
            ctx.tip_height().saturating_add(1)
        };
        let Some(capacity_runtime) = (self.history_step_runtime_for_height)(next_height) else {
            tracing::error!(
                next_height,
                "miner: no HistoryStep pack for the next block; not producing"
            );
            return;
        };
        let measured_terminal_bytes =
            match crate::proof_capacity::measured_terminal_bytes_from_runtime(&capacity_runtime) {
                Ok(sizes) => sizes,
                Err(reason) => {
                    tracing::error!(
                        %reason,
                        "miner not starting: cannot tell how large this node's terminals are"
                    );
                    return;
                }
            };
        tracing::info!(?measured_terminal_bytes, "miner terminal sizes measured");
        let mut proof_capacity = AdaptiveProofCapacity::new_in(
            capacity_runtime.bank().generation(),
            measured_terminal_bytes,
        );

        tracing::debug!("BlockMiner started");

        // The parent for which the current build carries the coinbase alone.
        // While the tip is that parent, the next build on it carries the
        // coinbase alone; once the parent changes, a full template is built
        // again, so there is one full build per parent. A coinbase-only build
        // never records a parent here, so a parent is recorded from a full
        // build only. The value stays None until a full build records a
        // parent, and returns to None when the tip moves on.
        let mut coinbase_only_parent: Option<[u8; 32]> = None;

        'mining: loop {
            // Clean shutdown: stop() sets `stopped` permanently; break before
            // starting a new template build so the task exits promptly.
            if self.stopped.load(Ordering::Acquire) {
                tracing::info!("miner: shutdown flag set, exiting loop");
                break;
            }
            if !self.wait_for_proof_network().await {
                break;
            }

            // Changes already observed before this iteration are represented
            // by the fresh parent and payout captured below.
            loop {
                match self.template_changes.try_recv() {
                    Ok(()) | Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                    Err(broadcast::error::TryRecvError::Empty) => break,
                    Err(broadcast::error::TryRecvError::Closed) => unreachable!(),
                }
            }
            // Readiness may have become true before `run()` began polling its
            // receivers. Mark those current values observed so an old true
            // edge cannot later cancel valid work.
            let _ = *self.proof_network_ready.borrow_and_update();
            let _ = *self.nonce_network_ready.borrow_and_update();

            // --- Build template ---
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            // Resolve payout under the same chain guard that captures the
            // template snapshot. Account activation takes `chain -> wallet`
            // too, so the selected owner and parent snapshot form one instant.
            // An already-built template remains immutable.
            let chain_operation = match &self.chain_operation_gate {
                Some(gate) => Some(gate.lock().await),
                None => None,
            };
            let (snapshot_result, addr) = {
                let mut ctx = self.chain.write().await;
                let addr =
                    resolve_mining_payout(self.config.miner_address, self.payout_resolver.as_ref());
                (TemplateChainSnapshot::from_context(&mut ctx), addr)
            };
            drop(chain_operation);
            let snapshot = match snapshot_result {
                Ok(snapshot) => snapshot,
                Err(e) => {
                    tracing::warn!(err = ?e, "template snapshot failed, retrying in 1s");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
            };
            if !mining_launch_is_open(&snapshot.parent, now) {
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
            // The cap the block will be judged by is the one active at the
            // block's own height, which is the child of this parent.
            let child_height = snapshot.parent.height.saturating_add(1);
            // Identity of the parent this template builds on, for the
            // parent-attached record below.
            let parent_id = block_id(&snapshot.parent);
            // The ladder is a function of that height too, and the sizes on
            // file were taken on one relation's bank. Crossing the activation
            // height therefore means taking them again, here, rather than
            // reading launch-pack measurements off the v1.3 ladder. While the
            // relation holds this is a comparison and costs nothing.
            if let Err(reason) = crate::proof_capacity::align_terminal_measurement_to_height(
                &mut proof_capacity,
                child_height,
                |height| (self.history_step_runtime_for_height)(height),
            ) {
                tracing::error!(
                    child_height,
                    %reason,
                    "miner: cannot measure this node's terminals for this height; retrying in 1s"
                );
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
            let max_effective_pages = proof_capacity.page_limit(child_height);
            let building_coinbase_only = coinbase_only_parent == Some(parent_id);
            let tmpl = match if building_coinbase_only {
                builder
                    .build_coinbase_only_from_snapshot(snapshot, addr, now)
                    .await
            } else {
                builder
                    .build_from_snapshot_with_limit(snapshot, addr, now, max_effective_pages)
                    .await
            } {
                Some(t) => t,
                None => {
                    tracing::warn!("template build failed, retrying in 1s");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
            };

            let height = tmpl.inner.height;
            let n_txs = tmpl.inner.n_txs();

            let _ = self.events.send(MinerEvent::TemplateRefreshed {
                height,
                n_txs,
                trigger: TemplateRefreshTrigger::Startup,
            });
            tracing::debug!(height, n_txs, max_effective_pages, "mining template ready");

            let expected_parent_height = tmpl.parent.height;
            let expected_parent_hash = block_id(&tmpl.parent);
            // The pack that proves this block is chosen by *this block's*
            // height, and the same one seals it after the nonce is found.
            let Some(block_runtime) = (self.history_step_runtime_for_height)(height) else {
                tracing::error!(
                    height,
                    "miner: no HistoryStep pack for this block height; skipping template"
                );
                continue;
            };
            let prepare_runtime = Arc::clone(&block_runtime);
            let prepare_ghost = Arc::clone(&self.ghost_authorization);
            let prepare_cancellation = Arc::new(AtomicBool::new(false));
            let worker_cancellation = Arc::clone(&prepare_cancellation);
            let mut prepare_handle = tokio::task::spawn_blocking(move || {
                let started = Instant::now();
                let result = install_history_step_phase_cpu(|| {
                    PreparedBlockAttempt::prepare_cancellable(
                        tmpl,
                        &prepare_runtime,
                        &prepare_ghost,
                        now,
                        &worker_cancellation,
                    )
                })
                .map_err(|error| format!("HistoryStep preparation CPU phase: {error}"))
                .and_then(|result| result);
                (result, started.elapsed())
            });
            let prepare_result = loop {
                tokio::select! {
                    result = &mut prepare_handle => break result,
                    template_change = self.template_changes.recv() => {
                        prepare_cancellation.store(true, Ordering::Release);
                        let _ = prepare_handle.await;
                        match template_change {
                            Ok(()) => tracing::debug!(height, "canonical/template change cancelled HistoryStep preparation"),
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                tracing::debug!(height, skipped, "lagged template change cancelled HistoryStep preparation");
                            }
                            Err(broadcast::error::RecvError::Closed) => unreachable!(),
                        }
                        continue 'mining;
                    }
                    readiness = self.proof_network_ready.changed() => {
                        match readiness {
                            Ok(()) if !*self.proof_network_ready.borrow() => {
                                prepare_cancellation.store(true, Ordering::Release);
                                let _ = prepare_handle.await;
                                tracing::info!(height, "miner: canonical sync authority cancelled HistoryStep preparation");
                                continue 'mining;
                            }
                            Ok(()) => {}
                            Err(_) => {
                                prepare_cancellation.store(true, Ordering::Release);
                                let _ = prepare_handle.await;
                                break 'mining;
                            }
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(50)) => {
                        if self.stopped.load(Ordering::Acquire) {
                            prepare_cancellation.store(true, Ordering::Release);
                            let _ = prepare_handle.await;
                            break 'mining;
                        }
                    }
                }
            };
            let (attempt, prepare_elapsed) = match prepare_result {
                Ok((Ok(Some(attempt)), elapsed)) => (attempt, elapsed),
                Ok((Ok(None), elapsed)) => {
                    // Was debug, and therefore off. A cancelled preparation is
                    // work this node paid for and threw away, and the longest
                    // preparations are the likeliest to be cancelled — so the
                    // node that is too slow for the class it chose is exactly
                    // the node whose losses were invisible.
                    tracing::info!(
                        height,
                        prepare_ms = elapsed.as_millis(),
                        "HistoryStep preparation cancelled before completion"
                    );
                    continue;
                }
                Ok((Err(error), elapsed)) => {
                    tracing::error!(
                        height,
                        prepare_ms = elapsed.as_millis(),
                        %error,
                        "HistoryStep witness preparation failed"
                    );
                    // Record this parent so the next build on it carries the
                    // coinbase alone, whatever the mempool keeps offering; the
                    // next parent is built full again. Only a full build
                    // records the parent here, so a build that is already
                    // coinbase only leaves the record unchanged. This keeps at
                    // most one full build per parent before the build on it
                    // becomes coinbase only while the tip stays on it.
                    if !building_coinbase_only {
                        coinbase_only_parent = Some(parent_id);
                    }
                    let _ = self.events.send(MinerEvent::ProveFailed { height, error });
                    continue;
                }
                Err(error) => {
                    tracing::error!(height, ?error, "HistoryStep preparation task panicked");
                    continue;
                }
            };

            let user_pages = attempt.user_page_count();
            let proof_class = attempt.proof_class();

            // Complete class cost is independent of live-page occupancy. A
            // coinbase-only B25 therefore calibrates the hardware just as a
            // full B25 block does.
            let observed_child_height = attempt.expected_parent_height().saturating_add(1);
            let previous_page_limit = proof_capacity.page_limit(observed_child_height);
            proof_capacity.observe_preparation(proof_class, prepare_elapsed);
            let next_page_limit = proof_capacity.page_limit(observed_child_height);
            let b25_prepare_ms_ewma = proof_capacity.prepare_ms_ewma(BlockProofClass::B25);
            let b255_prepare_ms_ewma = proof_capacity.prepare_ms_ewma(BlockProofClass::B255);
            if previous_page_limit != next_page_limit {
                tracing::info!(
                    ?proof_class,
                    previous_page_limit,
                    next_page_limit,
                    prepare_ms = prepare_elapsed.as_millis(),
                    b25_prepare_ms_ewma,
                    b255_prepare_ms_ewma,
                    "miner proof capacity changed"
                );
            } else if crate::proof_capacity::preparation_starves_proof_of_work(
                prepare_elapsed,
                observed_child_height,
            ) {
                // The limit only moves when the admissible class moves, so a
                // node that keeps its class and merely becomes too slow to use
                // it says nothing at all: it stops winning blocks during the
                // busy stretch that made its templates large, and the operator
                // is left guessing. Before a node owns a real large-class
                // sample its budget is a prediction, and this is the line that
                // reports the prediction being wrong.
                tracing::warn!(
                    ?proof_class,
                    page_limit = next_page_limit,
                    prepare_ms = prepare_elapsed.as_millis(),
                    block_time_secs =
                        jetsam_chain::consensus::params::block_time_at(observed_child_height),
                    b25_prepare_ms_ewma,
                    b255_prepare_ms_ewma,
                    "proving consumed most of the block interval — little of it was left to \
                     search for a nonce, so this node is barely competing at this proof class"
                );
            }

            // HistoryStep preparation is deliberately atomic and therefore
            // may finish after a shutdown request. Never turn that completed
            // work into a new block: discard it before resetting the PoW
            // cancellation flag.
            if self.stopped.load(Ordering::Acquire) {
                tracing::info!(
                    height,
                    "miner: shutdown requested during preparation; discarding prepared block"
                );
                break;
            }
            if !*self.proof_network_ready.borrow() {
                tracing::info!(
                    height,
                    "miner: canonical sync changed during preparation; discarding prepared block"
                );
                continue;
            }

            // A pause in frontier authorization during PoW returns here with
            // the same prepared attempt: the gate decides whether it resumes.
            let mut nonce_search_resumed = false;
            'nonce_search: loop {
                let chain = &self.chain;
                let gate = gate_prepared_attempt_for_nonce_search(
                    height,
                    &mut self.nonce_network_ready,
                    &mut self.proof_network_ready,
                    &mut self.template_changes,
                    &self.stopped,
                    || async move {
                        let context = chain.read().await;
                        context.tip_height() == expected_parent_height
                            && block_id(context.tip_header()) == expected_parent_hash
                    },
                )
                .await;
                match gate {
                    PreparedAttemptGate::Search => {}
                    PreparedAttemptGate::Stale => continue 'mining,
                    PreparedAttemptGate::Stop => break 'mining,
                }

                // Logged once per completed proof: scripts count this line.
                if nonce_search_resumed {
                    tracing::info!(
                        height,
                        "miner: frontier authorization restored; resuming nonce search with the prepared proof"
                    );
                } else {
                    tracing::info!(
                        height,
                        txs = n_txs,
                        user_pages,
                        ?proof_class,
                        prepare_ms = prepare_elapsed.as_millis(),
                        "mining complete block"
                    );
                }

                // `watch::Receiver::changed` is edge-triggered. Readiness may
                // have become true while this miner was waiting to start or
                // while the proof was being built; consume that already-observed
                // version before entering the PoW select. Otherwise the stale
                // true edge wakes the select immediately and throws away a valid
                // proof even though network authorization never changed.
                let _ = *self.proof_network_ready.borrow_and_update();
                let _ = *self.nonce_network_ready.borrow_and_update();

                // Phase 2: all workers search the already-proven semantic header.
                // A winning nonce only seals the nonce-free HistoryStep terminal.
                let pow_header = attempt.pow_header(0);
                let cancel_pow = Arc::clone(&cancel);
                cancel.store(false, Ordering::Relaxed);
                // Close the race where shutdown set cancel between the check
                // above and the reset. A later shutdown cannot be lost because it
                // sets cancel after this point and the PoW worker observes it.
                if self.stopped.load(Ordering::Acquire) {
                    cancel.store(true, Ordering::SeqCst);
                    tracing::info!(
                        height,
                        "miner: shutdown requested before PoW; discarding prepared block"
                    );
                    break 'mining;
                }
                // A resumed search keeps counting from the template's first
                // PoW start: the safety net still bounds the template's age.
                if !nonce_search_resumed {
                    heartbeat.reset();
                }
                let pow_start = Instant::now();
                let mut pow_handle = tokio::task::spawn_blocking(move || {
                    install_pow_phase_cpu(|| {
                        crate::pow::search_pow_parallel(&pow_header, &cancel_pow)
                    })
                });

                tokio::select! {
                    pow_res = &mut pow_handle => {
                        match pow_res {
                            Ok(Ok(Some(sol))) => {
                                if self.stopped.load(Ordering::Acquire) {
                                    tracing::info!(height, "miner: shutdown requested after PoW; discarding nonce");
                                    break 'mining;
                                }
                                // A found nonce is finished work. The readiness
                                // watches are a local heuristic about peers, not a
                                // consensus rule, and they flip several times a
                                // second while suffix plans come and go. Discarding
                                // here threw away blocks this node had actually won.
                                //
                                // The authoritative check is atomic and happens
                                // anyway: commit_locally_proved_next_block rejects a
                                // moved parent under the chain write lock
                                // (BadParentHash / BadHeight). The external mining
                                // path dropped this same guard for the same reason.
                                let nonce_found_at = Instant::now();
                                let sealed_header = attempt.pow_header(sol.nonce);
                                let hash = block_id(&sealed_header);
                                let elapsed = pow_start.elapsed();
                                let elapsed_s = elapsed.as_secs_f64();

                                // Count leading zeros of the difficulty target (MSB-first, LE).
                                // Matches block_work() in difficulty.rs — higher = harder.
                                // Genesis = 27lz. ASERT raises this when blocks arrive faster
                                // than the block interval (90 s, 180 s from v1.5) and lowers
                                // it when they're slower.
                                let diff_lz = jetsam_chain::consensus::target_leading_zero_bits(
                                    &sealed_header.difficulty_target,
                                );

                                tracing::debug!(
                                    height,
                                    hash = %hex::encode(hash),
                                    n_txs,
                                    prepare_ms = prepare_elapsed.as_millis(),
                                    ?proof_class,
                                    b25_prepare_ms_ewma,
                                    b255_prepare_ms_ewma,
                                    pow_time = %format!("{elapsed_s:.2}s"),
                                    diff = %format!("lz{diff_lz}"),
                                    "PoW nonce found; sealing prepared HistoryStep"
                                );

                                let seal_runtime = Arc::clone(&block_runtime);
                                let seal_handle = tokio::task::spawn_blocking(move || {
                                    let started = Instant::now();
                                    let result = install_history_step_phase_cpu(|| {
                                        attempt.prove(&seal_runtime, sol.nonce)
                                    })
                                    .map_err(|error| format!("HistoryStep seal CPU phase: {error}"))
                                    .and_then(|result| result);
                                    (result, started.elapsed())
                                });
                                let (proved, seal_elapsed) = match seal_handle.await {
                                    Ok((Ok(proved), elapsed)) => (proved, elapsed),
                                    Ok((Err(error), elapsed)) => {
                                        tracing::error!(
                                            height,
                                            seal_ms = elapsed.as_millis(),
                                            %error,
                                            "prepared HistoryStep sealing failed"
                                        );
                                        let _ = self.events.send(MinerEvent::ProveFailed { height, error });
                                        continue 'mining;
                                    }
                                    Err(error) => {
                                        tracing::error!(height, ?error, "HistoryStep sealing task panicked");
                                        continue 'mining;
                                    }
                                };

                                if self.stopped.load(Ordering::Acquire) {
                                    tracing::info!(height, "miner: shutdown requested during seal; discarding proved block");
                                    break 'mining;
                                }
                                // Fully proved at this point: same reasoning as
                                // above. The parent re-check at commit decides.

                                // IMPORTANT: apply and store the block FIRST, THEN fire the event.
                                // The announcement triggers peers to request the block immediately;
                                // if we fire the event before storing, a fast peer gets None.
                                let proved = match self.apply_found_block(proved, addr).await {
                                    Ok(proved) => proved,
                                    Err(error) => {
                                        tracing::warn!(height, "miner: block superseded: {error}");
                                        continue 'mining;
                                    }
                                };
                                // The one line worth scrolling back for. The
                                // structured fields are unchanged — every script
                                // that reads them keeps working — but the message
                                // now stands out from the sync chatter around it,
                                // and says what the operator wants to know first:
                                // which block, and what it paid.
                                tracing::info!(
                                    height,
                                    hash = %hex::encode(hash),
                                    txs = n_txs,
                                    pow_ms = elapsed.as_millis(),
                                    history_step_ms = prepare_elapsed.as_millis(),
                                    seal_ms = seal_elapsed.as_millis(),
                                    nonce_to_commit_ms = nonce_found_at.elapsed().as_millis(),
                                    "{} BLOCK WON #{height} — {} {}  ·  block accepted  ·  \
                                     pow {:.1}s · proof {:.1}s",
                                    crate::colour::WON,
                                    jetsam_chain::consensus::emission::block_reward(height)
                                        / jetsam_chain::consensus::params::MICRO_PER_JTM,
                                    jetsam_chain::consensus::identity::TICKER,
                                    elapsed.as_secs_f64(),
                                    prepare_elapsed.as_secs_f64(),
                                );

                                // Now safe to announce: the complete bundle is durable.
                                let _ = self.events.send(MinerEvent::BlockFound {
                                    height,
                                    hash,
                                    n_txs,
                                    pow_nonce: sol.nonce,
                                    bundle: proved.into_parts().1,
                                });
                            }
                            Ok(Ok(None)) => {
                                // PoW cancelled.
                                let _ = self.events.send(MinerEvent::MiningCancelled {
                                    reason: "cancelled".into(),
                                });
                            }
                            Ok(Err(error)) => {
                                tracing::error!(height, %error, "PoW CPU admission failed");
                            }
                            Err(error) => {
                                tracing::error!(height, ?error, "PoW task panicked");
                            }
                        }
                    }

                    _ = heartbeat.tick(), if user_pages == 0 => {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = pow_handle.await;
                        tracing::debug!("heartbeat: refreshing coinbase-only template (safety net)");
                    }

                    refresh = next_mining_mempool_refresh_with(
                        &mut mempool_events,
                        user_pages == 0,
                        destination_may_cancel(destination_cancel_spent_on, expected_parent_hash),
                    ) => {
                        // No blocking PoW task may escape this select branch. A
                        // new transaction must be included immediately. Lag is
                        // conservative because the missed range may contain an
                        // admission; previous-height confirmations are filtered
                        // inside `next_mining_mempool_refresh`.
                        cancel.store(true, Ordering::Relaxed);
                        let _ = pow_handle.await;
                        match refresh {
                            MiningMempoolRefresh::TransactionAdmitted => {
                                tracing::debug!("coinbase-only template: new tx admitted, cancelling PoW for immediate inclusion");
                            }
                            MiningMempoolRefresh::DestinationObjectAdmitted => {
                                destination_cancel_spent_on = Some(expected_parent_hash);
                                tracing::info!("destination object admitted: cancelling PoW to rebuild the template with it");
                            }
                            MiningMempoolRefresh::ReceiverLagged(skipped) => {
                                if user_pages > 0 {
                                    destination_cancel_spent_on = Some(expected_parent_hash);
                                }
                                tracing::debug!(skipped, "coinbase-only template: mempool receiver lagged, rebuilding after PoW drain");
                            }
                        }
                    }

                    template_change = self.template_changes.recv() => {
                        // A new chain tip or wallet payout invalidates this exact template.
                        cancel.store(true, Ordering::Relaxed);
                        let _ = pow_handle.await;
                        match template_change {
                            Ok(()) => tracing::debug!("template input changed: cancelling PoW to rebuild"),
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                tracing::debug!(skipped, "template-change receiver lagged: cancelling PoW to rebuild");
                            }
                            // The miner owns a sender, so closure is unreachable
                            // until the miner itself is dropped.
                            Err(broadcast::error::RecvError::Closed) => unreachable!(),
                        }
                    }

                    readiness = self.nonce_network_ready.changed() => {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = pow_handle.await;
                        match readiness {
                            Ok(()) if !*self.nonce_network_ready.borrow() => {
                                tracing::info!("miner: frontier authorization lost; pausing nonce search");
                            }
                            Ok(()) => {
                                tracing::debug!("miner: frontier authorization changed; re-checking the prepared proof");
                            }
                            Err(_) => break 'mining,
                        }
                        // Authorization is not part of the proof: keep the
                        // attempt and let the gate resume or discard it.
                        nonce_search_resumed = true;
                        continue 'nonce_search;
                    }

                    readiness = self.proof_network_ready.changed() => {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = pow_handle.await;
                        match readiness {
                            Ok(()) if !*self.proof_network_ready.borrow() => {
                                tracing::info!("miner: canonical sync authority changed; discarding template");
                            }
                            Ok(()) => {
                                tracing::debug!("miner: proof readiness changed; rebuilding");
                            }
                            Err(_) => break 'mining,
                        }
                    }
                }
                // Every other outcome rebuilds from a fresh template.
                break;
            }
        }
    }

    /// Apply a found block to the chain and update the mempool.
    ///
    /// # Lock strategy
    ///
    /// Write lock is held for MDBX commit + wallet hook + ChainView clone.
    /// Building ChainView inside the write lock adds zero contention (the lock
    /// is already exclusive) and eliminates a separate ~50ms read lock.
    async fn apply_found_block(
        &self,
        proved: ProvedBlock,
        expected_payout: Address,
    ) -> anyhow::Result<crate::block_production::CommittedBlock> {
        use jetsam_mempool::ChainView;

        // Snapshot installation retains this gate from before its atomic MDBX
        // commit through mempool and wallet reload. A mined block therefore
        // cannot observe the new parent and publish a newer ChainView halfway
        // through that replacement sequence.
        let chain_operation = match &self.chain_operation_gate {
            Some(gate) => Some(gate.lock().await),
            None => None,
        };
        if self.payout_resolver.is_some()
            && resolve_mining_payout(self.config.miner_address, self.payout_resolver.as_ref())
                != expected_payout
        {
            anyhow::bail!("wallet mining payout changed");
        }

        // --- MDBX commit + ChainView build off the async executor ---
        //
        // SyncMode::Durable means commit_block issues fsync before returning —
        // a blocking syscall.  spawn_blocking keeps it off the tokio worker.
        // The wallet hook fires inside the closure while the write lock is
        // still held, preserving the original "hook before mempool" ordering.
        // ChainView is built inside the write lock (no added contention since
        // the lock is already exclusive).
        let (new_view, committed) = {
            let chain_clone = self.chain.clone();
            let hook = self.on_block_applied.clone();
            tokio::task::spawn_blocking(move || {
                let mut ctx = chain_clone.blocking_write();
                let committed = proved.commit(&mut ctx)?;
                if let Some(h) = &hook {
                    h(committed.block());
                }
                let view = ChainView::from_mdbx(&ctx);
                Ok::<_, jetsam_chain::storage::MdbxContextError>((view, committed))
            })
            .await
            .expect("apply_next_block panicked in spawn_blocking")
            .map_err(anyhow::Error::from)?
        };

        // --- Update mempool (no chain lock held) ---
        let block = committed.block();
        let confirmed = jetsam_chain::try_compute_logical_txids(&block.transactions)
            .expect("locally committed block has a canonical logical tx stream");
        self.mempool
            .on_new_block(&confirmed, block.header.height, new_view)
            .await;
        if let Some(source) = &self.client_source {
            source.on_block_committed(block);
        }
        drop(chain_operation);

        Ok(committed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU8;

    #[test]
    fn payout_resolver_is_dynamic_while_configured_address_is_fixed() {
        let configured = jetsam_poseidon2b::primitives::Address([0x11; 32]);
        assert_eq!(resolve_mining_payout(configured, None), configured);

        let marker = Arc::new(AtomicU8::new(0x22));
        let resolver_marker = Arc::clone(&marker);
        let resolver: MiningPayoutResolver = Arc::new(move || {
            jetsam_poseidon2b::primitives::Address([resolver_marker.load(Ordering::Relaxed); 32])
        });
        assert_eq!(
            resolve_mining_payout(configured, Some(&resolver)),
            jetsam_poseidon2b::primitives::Address([0x22; 32])
        );
        marker.store(0x33, Ordering::Relaxed);
        assert_eq!(
            resolve_mining_payout(configured, Some(&resolver)),
            jetsam_poseidon2b::primitives::Address([0x33; 32])
        );
    }

    #[tokio::test]
    async fn previous_height_confirmation_does_not_cancel_fresh_pow() {
        let (sender, mut receiver) = broadcast::channel(8);
        sender
            .send(MempoolEvent::TxConfirmed {
                hash: jetsam_poseidon2b::primitives::TxBodyHash([0x11; 32]),
                block_height: 1,
            })
            .unwrap();

        assert!(
            tokio::time::timeout(
                Duration::from_millis(20),
                next_mining_mempool_refresh(&mut receiver),
            )
            .await
            .is_err(),
            "a confirmation from our own previous block must be ignored",
        );

        sender
            .send(MempoolEvent::TxAdmitted {
                hash: jetsam_poseidon2b::primitives::TxBodyHash([0x22; 32]),
                fee: 1,
                intent_bytes: Arc::from(Vec::<u8>::new().into_boxed_slice()),
            })
            .unwrap();
        assert_eq!(
            tokio::time::timeout(
                Duration::from_secs(1),
                next_mining_mempool_refresh(&mut receiver),
            )
            .await
            .unwrap(),
            MiningMempoolRefresh::TransactionAdmitted,
        );
    }

    /// NO-2 (audit 13/11): once a destination admission has cancelled the
    /// search on a parent, the next ones on that parent do not: an intent
    /// replayed or renewed every few seconds no longer leaves the miner
    /// without a second of proof of work. What they bring waits for the next
    /// template (a new tip, the heartbeat, or a plain admission while
    /// coinbase-only); the lag of the receiver still refreshes.
    #[tokio::test]
    async fn a_destination_admission_cancels_the_search_once_per_parent() {
        let (sender, mut receiver) = broadcast::channel(8);
        for user_pages in [false, true] {
            sender
                .send(MempoolEvent::DestinationObjectAdmitted { release: Some(7) })
                .unwrap();
            assert!(
                tokio::time::timeout(
                    Duration::from_millis(20),
                    next_mining_mempool_refresh_with(&mut receiver, !user_pages, false),
                )
                .await
                .is_err(),
                "after the first, no destination admission cancels on this parent \
                 (user pages: {user_pages})",
            );
        }
        // A receiver that lagged may have missed a destination admission:
        // with user pages, that is all it could have missed — the same
        // budget, spent already.
        for _ in 0..12 {
            sender
                .send(MempoolEvent::DestinationObjectAdmitted { release: Some(8) })
                .unwrap();
        }
        assert!(
            tokio::time::timeout(
                Duration::from_millis(20),
                next_mining_mempool_refresh_with(&mut receiver, false, false),
            )
            .await
            .is_err(),
            "a flood that lags the receiver does not cancel either",
        );
        // A coinbase-only template still takes a plain transaction.
        sender
            .send(MempoolEvent::TxAdmitted {
                hash: jetsam_poseidon2b::primitives::TxBodyHash([0x23; 32]),
                fee: 1,
                intent_bytes: Arc::from(Vec::<u8>::new().into_boxed_slice()),
            })
            .unwrap();
        assert_eq!(
            tokio::time::timeout(
                Duration::from_secs(1),
                next_mining_mempool_refresh_with(&mut receiver, true, false),
            )
            .await
            .unwrap(),
            MiningMempoolRefresh::TransactionAdmitted,
        );
    }

    /// The parent a destination admission may still cancel the search on:
    /// any, until one did; then none but a new one.
    #[test]
    fn the_destination_cancel_is_spent_per_parent() {
        let mut spent: Option<[u8; 32]> = None;
        assert!(destination_may_cancel(spent, [1; 32]));
        spent = Some([1; 32]);
        assert!(!destination_may_cancel(spent, [1; 32]));
        assert!(destination_may_cancel(spent, [2; 32]));
    }

    /// T2.5 (SPEC retour §1.3, §6.2): the admission of a destination object
    /// wakes the miner even while its template already carries transactions
    /// (a plain admission does not, then), and it is not mistaken for one.
    #[tokio::test]
    async fn miner_rebuilds_template_on_release_admission_with_user_pages() {
        let (sender, mut receiver) = broadcast::channel(8);
        sender
            .send(MempoolEvent::TxAdmitted {
                hash: jetsam_poseidon2b::primitives::TxBodyHash([0x22; 32]),
                fee: 1,
                intent_bytes: Arc::from(Vec::<u8>::new().into_boxed_slice()),
            })
            .unwrap();
        assert!(
            tokio::time::timeout(
                Duration::from_millis(20),
                next_mining_mempool_refresh_with(&mut receiver, false, true),
            )
            .await
            .is_err(),
            "with user pages, a plain admission does not cancel the PoW",
        );
        sender
            .send(MempoolEvent::DestinationObjectAdmitted { release: Some(7) })
            .unwrap();
        assert_eq!(
            tokio::time::timeout(
                Duration::from_secs(1),
                next_mining_mempool_refresh_with(&mut receiver, false, true),
            )
            .await
            .unwrap(),
            MiningMempoolRefresh::DestinationObjectAdmitted,
        );
        // Coinbase-only: both wake it, each for what it is.
        sender
            .send(MempoolEvent::DestinationObjectAdmitted { release: None })
            .unwrap();
        assert_eq!(
            next_mining_mempool_refresh_with(&mut receiver, true, true).await,
            MiningMempoolRefresh::DestinationObjectAdmitted,
        );
    }

    /// The receivers exactly as the nonce search leaves them when frontier
    /// authorization drops: both readiness versions consumed before PoW, then
    /// the authorization edge observed by the PoW select.
    struct PausedSearch {
        nonce_tx: watch::Sender<bool>,
        proof_tx: watch::Sender<bool>,
        template_tx: broadcast::Sender<()>,
        nonce_rx: watch::Receiver<bool>,
        proof_rx: watch::Receiver<bool>,
        template_rx: broadcast::Receiver<()>,
        stopped: AtomicBool,
        parent_is_tip: Arc<AtomicBool>,
    }

    async fn search_paused_by_lost_authorization() -> PausedSearch {
        let (nonce_tx, mut nonce_rx) = watch::channel(true);
        let (proof_tx, mut proof_rx) = watch::channel(true);
        let (template_tx, template_rx) = broadcast::channel(4);
        let _ = *nonce_rx.borrow_and_update();
        let _ = *proof_rx.borrow_and_update();
        nonce_tx.send_replace(false);
        nonce_rx.changed().await.unwrap();
        assert!(!*nonce_rx.borrow());
        PausedSearch {
            nonce_tx,
            proof_tx,
            template_tx,
            nonce_rx,
            proof_rx,
            template_rx,
            stopped: AtomicBool::new(false),
            parent_is_tip: Arc::new(AtomicBool::new(true)),
        }
    }

    async fn gate(search: &mut PausedSearch) -> PreparedAttemptGate {
        let parent_is_tip = Arc::clone(&search.parent_is_tip);
        gate_prepared_attempt_for_nonce_search(
            7,
            &mut search.nonce_rx,
            &mut search.proof_rx,
            &mut search.template_rx,
            &search.stopped,
            move || std::future::ready(parent_is_tip.load(Ordering::SeqCst)),
        )
        .await
    }

    async fn still_paused(
        gate: &mut (impl std::future::Future<Output = PreparedAttemptGate> + Unpin),
    ) {
        assert!(
            tokio::time::timeout(Duration::from_millis(300), gate)
                .await
                .is_err(),
            "no nonce may be searched while frontier authorization is absent",
        );
    }

    async fn decided(
        gate: impl std::future::Future<Output = PreparedAttemptGate>,
    ) -> PreparedAttemptGate {
        tokio::time::timeout(Duration::from_secs(5), gate)
            .await
            .expect("the gate decides once its inputs settle")
    }

    #[tokio::test]
    async fn prepared_proof_survives_a_frontier_authorization_pause_on_the_same_tip() {
        // Authorization drops during PoW and returns on the unchanged tip:
        // the HistoryStep proof is kept and the nonce search resumes.
        let mut search = search_paused_by_lost_authorization().await;
        let nonce_tx = search.nonce_tx.clone();
        let mut pending = Box::pin(gate(&mut search));
        still_paused(&mut pending).await;
        nonce_tx.send_replace(true);
        assert_eq!(decided(pending).await, PreparedAttemptGate::Search);

        // The same when the authorization already came back before the
        // miner looked again (false then true between two polls).
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx.send_replace(true);
        search.nonce_rx.changed().await.unwrap();
        assert_eq!(
            decided(gate(&mut search)).await,
            PreparedAttemptGate::Search
        );
    }

    #[tokio::test]
    async fn prepared_proof_is_discarded_when_the_tip_moves_during_the_pause() {
        // A new canonical tip (or payout switch) signalled during the pause.
        let mut search = search_paused_by_lost_authorization().await;
        let template_tx = search.template_tx.clone();
        let mut pending = Box::pin(gate(&mut search));
        still_paused(&mut pending).await;
        template_tx.send(()).unwrap();
        assert_eq!(decided(pending).await, PreparedAttemptGate::Stale);

        // The parent stopped being the tip; seen when authorization returns.
        let mut search = search_paused_by_lost_authorization().await;
        let (nonce_tx, parent_is_tip) =
            (search.nonce_tx.clone(), Arc::clone(&search.parent_is_tip));
        let mut pending = Box::pin(gate(&mut search));
        still_paused(&mut pending).await;
        parent_is_tip.store(false, Ordering::SeqCst);
        nonce_tx.send_replace(true);
        assert_eq!(decided(pending).await, PreparedAttemptGate::Stale);

        // Authorization already back, but a tip change is queued.
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx.send_replace(true);
        search.template_tx.send(()).unwrap();
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stale);

        // Authorization already back, but the parent was replaced.
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx.send_replace(true);
        search.parent_is_tip.store(false, Ordering::SeqCst);
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stale);
    }

    #[tokio::test]
    async fn prepared_proof_is_discarded_when_sync_authority_is_lost_during_the_pause() {
        let mut search = search_paused_by_lost_authorization().await;
        let proof_tx = search.proof_tx.clone();
        let mut pending = Box::pin(gate(&mut search));
        still_paused(&mut pending).await;
        proof_tx.send_replace(false);
        assert_eq!(decided(pending).await, PreparedAttemptGate::Stale);

        // Authorization reads true, but canonical sync authority is gone.
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx.send_replace(true);
        search.proof_tx.send_replace(false);
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stale);
    }

    #[tokio::test]
    async fn shutdown_or_a_closed_authorization_channel_ends_the_pause() {
        let mut search = search_paused_by_lost_authorization().await;
        search.stopped.store(true, Ordering::Release);
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stop);

        // Replacing the only sender closes the authorization channel.
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx = watch::channel(false).0;
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stop);

        // The same for the canonical-sync channel while authorization is awaited.
        let mut search = search_paused_by_lost_authorization().await;
        search.proof_tx = watch::channel(true).0;
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stop);
    }

    #[tokio::test]
    async fn prepared_proof_is_discarded_when_tip_changes_overflow_the_receiver_during_the_pause() {
        // A burst of tip changes (a reorg and back) that ends on the same
        // parent: the lagged receiver may have dropped an input change, so the
        // attempt is not resumed even though its parent reads as the tip.
        let mut search = search_paused_by_lost_authorization().await;
        search.nonce_tx.send_replace(true);
        for _ in 0..5 {
            search.template_tx.send(()).unwrap();
        }
        assert_eq!(decided(gate(&mut search)).await, PreparedAttemptGate::Stale);

        // The same burst while authorization is still awaited.
        let mut search = search_paused_by_lost_authorization().await;
        let template_tx = search.template_tx.clone();
        let mut pending = Box::pin(gate(&mut search));
        still_paused(&mut pending).await;
        for _ in 0..5 {
            template_tx.send(()).unwrap();
        }
        assert_eq!(decided(pending).await, PreparedAttemptGate::Stale);
    }
}
