// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Source-independent exact-object runtime for one immutable live suffix.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use libp2p::PeerId;
use jetsam_p2p::{
    header_protocol::{HeaderAnnouncement, HeaderInventoryRecord, ProviderFlags},
    object_protocol::{
        ObjectId, ObjectPayload, MAX_OBJECTS_PER_REQUEST, MAX_OBJECT_RESPONSE_PAYLOAD_BYTES,
    },
};
use thiserror::Error;
use tokio::sync::OwnedSemaphorePermit;

use super::{
    header_dag::ValidatedHeader,
    object_fetcher::{FetchError, FetchState, ObjectFetcher},
    sync_plan::{suffix_relation_root, SyncPlan, SyncPlanError, SyncPlanKind},
    types::{ChainPoint, FailureDomain, ObjectClaimId, PlanId},
};

/// A recursive terminal is roughly one MiB.  If its primary stream has made
/// no progress for this long and another failure domain advertises the exact
/// bytes, issue one bounded hedge instead of waiting behind a producer's
/// serving FIFO.  Bodies are at most ~83 KiB and remain single-source.
const TERMINAL_HEDGE_NO_PROGRESS_MS: u64 = 4_000;
/// A hedge that has itself produced no complete response for this long may be
/// replaced once by an exact provider in a third failure domain. The original
/// primary remains alive, so a slow source is not confused with a dead one.
const TERMINAL_HEDGE_ROTATE_AFTER_MS: u64 = 8_000;
/// A deliberately rotated hedge remains a valid late responder, but is not
/// selected for another request while its original 60-second transport may
/// still be draining.
const TERMINAL_ROTATED_SOURCE_BACKOFF_MS: u64 = 60_000;

fn current_time_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Clone, Debug)]
pub struct SuffixOffer {
    plan: SyncPlan,
    objects: Vec<ObjectId>,
}

impl SuffixOffer {
    pub fn live(
        base: ChainPoint,
        headers: Vec<ValidatedHeader>,
        records: &[HeaderInventoryRecord],
    ) -> Result<Self, SuffixSyncError> {
        Self::new(SyncPlanKind::LiveSuffix, None, base, headers, records)
    }

    pub fn reorg(
        old_tip: ChainPoint,
        ancestor: ChainPoint,
        headers: Vec<ValidatedHeader>,
        records: &[HeaderInventoryRecord],
    ) -> Result<Self, SuffixSyncError> {
        Self::new(
            SyncPlanKind::Reorg,
            Some(old_tip),
            ancestor,
            headers,
            records,
        )
    }

    fn new(
        kind: SyncPlanKind,
        old_tip: Option<ChainPoint>,
        base: ChainPoint,
        headers: Vec<ValidatedHeader>,
        records: &[HeaderInventoryRecord],
    ) -> Result<Self, SuffixSyncError> {
        if records.len() != headers.len() {
            return Err(SuffixSyncError::InventoryLength);
        }
        let mut objects = Vec::with_capacity(headers.len().saturating_add(1));
        for (header, record) in headers.iter().zip(records) {
            if header.header != record.header {
                return Err(SuffixSyncError::InventoryHeaderMismatch);
            }
            if let Some(body) = record.body {
                if body.claim.height != header.header.height || body.claim.block_hash != header.hash
                {
                    return Err(SuffixSyncError::ObjectClaimMismatch);
                }
                objects.push(ObjectId::BlockBody(body));
            }
        }
        let target_header = headers.last().ok_or(SuffixSyncError::EmptySuffix)?;
        let terminal = records
            .last()
            .and_then(|record| record.terminal)
            .ok_or(SuffixSyncError::MissingTipTerminal)?;
        if terminal.claim.height != target_header.header.height
            || terminal.claim.semantic_header_id
                != jetsam_chain::block_header::semantic_header_id(&target_header.header)
        {
            return Err(SuffixSyncError::ObjectClaimMismatch);
        }
        objects.push(ObjectId::Terminal(terminal));
        // Review I1: a suffix starting below the root of its tip's relation
        // brings that root block's own terminal as well.
        let relation_root_terminal = match suffix_relation_root(base, &headers) {
            None => None,
            Some(index) => {
                let root = &headers[index];
                let root_terminal = records[index]
                    .terminal
                    .ok_or(SuffixSyncError::MissingRelationRootTerminal)?;
                if root_terminal.claim.height != root.header.height
                    || root_terminal.claim.semantic_header_id
                        != jetsam_chain::block_header::semantic_header_id(&root.header)
                {
                    return Err(SuffixSyncError::ObjectClaimMismatch);
                }
                objects.push(ObjectId::Terminal(root_terminal));
                Some(root_terminal.claim)
            }
        };

        let plan = match kind {
            SyncPlanKind::LiveSuffix => SyncPlan::live_suffix_with_root(
                base,
                headers,
                terminal.claim.proof_class,
                relation_root_terminal,
            )?,
            SyncPlanKind::Reorg => SyncPlan::reorg_with_root(
                old_tip.ok_or(SuffixSyncError::MissingOldTip)?,
                base,
                headers,
                terminal.claim.proof_class,
                relation_root_terminal,
            )?,
            SyncPlanKind::Snapshot => return Err(SuffixSyncError::WrongPlanKind),
        };
        if objects
            .iter()
            .any(|object| !plan.required_objects().contains(&object.claim()))
        {
            return Err(SuffixSyncError::ObjectClaimMismatch);
        }
        Ok(Self { plan, objects })
    }

    pub const fn plan(&self) -> &SyncPlan {
        &self.plan
    }

    pub fn objects(&self) -> &[ObjectId] {
        &self.objects
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactObjectRequest {
    pub token: u64,
    pub peer: PeerId,
    pub objects: Vec<ObjectId>,
}

#[derive(Debug)]
struct PendingRequest {
    peer: PeerId,
    objects: Vec<ObjectId>,
    issued_at_ms: u64,
    disconnected_at: Option<Instant>,
}

const DISCONNECTED_RESPONSE_GRACE: Duration = Duration::from_secs(70);

#[derive(Debug)]
struct ReceivedObject {
    object: ObjectId,
    source: PeerId,
    bytes: Vec<u8>,
    _permit: Option<Arc<OwnedSemaphorePermit>>,
}

/// Fully downloaded suffix. The inbound permits stay alive until the caller
/// finishes verification/commit and drops this value.
#[derive(Debug)]
pub struct FetchedSuffix {
    pub plan: SyncPlan,
    pub body_bytes: Vec<Vec<u8>>,
    pub body_sources: Vec<PeerId>,
    pub terminal_bytes: Vec<u8>,
    pub terminal_source: PeerId,
    /// The terminal of the root block of the tip's relation, and who served
    /// it, when the plan starts below that root (review I1).
    pub relation_root_terminal: Option<(Vec<u8>, PeerId)>,
    tip_announcement: HeaderAnnouncement,
    _permits: Vec<Arc<OwnedSemaphorePermit>>,
}

impl FetchedSuffix {
    /// Small source-independent availability notice for the exact selected
    /// tip. It may be emitted only after verification and canonical commit.
    pub const fn tip_announcement(&self) -> HeaderAnnouncement {
        self.tip_announcement
    }

    /// Peers that supplied exact objects for the selected tip.
    ///
    /// These identities carry no consensus authority by themselves.  The
    /// node may use them as fresh liveness confirmations only after the
    /// terminal has passed recursive verification and the suffix has
    /// committed exactly at the HeaderDAG-selected tip.  Keeping both the
    /// terminal and target-body source avoids an unnecessary probe delay if
    /// either connection closes while verification runs.
    pub fn tip_confirmation_sources(&self) -> Vec<PeerId> {
        let mut sources = vec![self.terminal_source];
        if let Some(source) = self.body_sources.last().copied() {
            if source != self.terminal_source {
                sources.push(source);
            }
        }
        sources
    }

    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        SyncPlan,
        Vec<Vec<u8>>,
        Vec<PeerId>,
        Vec<u8>,
        PeerId,
        Option<(Vec<u8>, PeerId)>,
        Vec<Arc<OwnedSemaphorePermit>>,
    ) {
        (
            self.plan,
            self.body_bytes,
            self.body_sources,
            self.terminal_bytes,
            self.terminal_source,
            self.relation_root_terminal,
            self._permits,
        )
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SuffixSyncError {
    #[error("the suffix is empty")]
    EmptySuffix,
    #[error("header inventory length differs from the validated suffix")]
    InventoryLength,
    #[error("header inventory identifies another header")]
    InventoryHeaderMismatch,
    #[error("the selected suffix tip has no exact terminal identity")]
    MissingTipTerminal,
    #[error(
        "the selected suffix starts below the root of its tip's relation and that root block \
         has no exact terminal identity"
    )]
    MissingRelationRootTerminal,
    #[error("the selected suffix has no exact body source for every header")]
    MissingBodySource,
    #[error("an exact object claim differs from the immutable plan")]
    ObjectClaimMismatch,
    #[error("a reorg offer has no old canonical tip")]
    MissingOldTip,
    #[error("snapshot plans do not use the live suffix runtime")]
    WrongPlanKind,
    #[error("the offer belongs to another immutable plan")]
    PlanMismatch,
    #[error("the response token is unknown or stale")]
    UnknownToken,
    #[error("the response peer or exact object vector does not match its request")]
    CorrelationMismatch,
    #[error("the exact object payload failed its content identity")]
    ContentMismatch,
    #[error("the suffix has not received every required object")]
    Incomplete,
    #[error("the exact-object scheduler rejected the transition: {0}")]
    Fetch(#[from] FetchError),
    #[error("the immutable plan is invalid: {0}")]
    Plan(#[from] SyncPlanError),
}

/// Mutable transport state for one immutable semantic suffix plan.
///
/// Peers and byte encodings are source leases. Disconnecting one peer never
/// changes the plan or discards bytes already received for another claim.
pub struct SuffixSync {
    plan: SyncPlan,
    fetcher: ObjectFetcher,
    received: HashMap<ObjectClaimId, ReceivedObject>,
    pending: HashMap<u64, PendingRequest>,
    /// Who was asked for what: the requests that left this node, per object
    /// and source ([`Self::defer_request`] takes back one that never left).
    asked: HashMap<(ObjectClaimId, PeerId), u32>,
    next_token: u64,
    terminal_hedge_rotation_used: bool,
}

impl SuffixSync {
    pub fn from_offer(
        peer: PeerId,
        failure_domain: FailureDomain,
        offer: SuffixOffer,
    ) -> Result<Self, SuffixSyncError> {
        // v1.7.4: not the plan id alone (`source_order::token_seed`).
        let token_seed = crate::networking::source_order::token_seed(&offer.plan.id().0);
        let mut runtime = Self {
            plan: offer.plan.clone(),
            fetcher: ObjectFetcher::new(),
            received: HashMap::new(),
            pending: HashMap::new(),
            asked: HashMap::new(),
            next_token: token_seed,
            terminal_hedge_rotation_used: false,
        };
        for claim in runtime.plan.required_objects() {
            runtime.fetcher.want(*claim);
        }
        runtime.add_offer(peer, failure_domain, offer)?;
        Ok(runtime)
    }

    pub const fn plan(&self) -> &SyncPlan {
        &self.plan
    }

    pub const fn plan_id(&self) -> PlanId {
        self.plan.id()
    }

    pub fn add_offer(
        &mut self,
        peer: PeerId,
        failure_domain: FailureDomain,
        offer: SuffixOffer,
    ) -> Result<usize, SuffixSyncError> {
        if offer.plan.id() != self.plan.id() {
            return Err(SuffixSyncError::PlanMismatch);
        }
        let mut added = 0usize;
        for object in offer.objects {
            if self
                .fetcher
                .advertise_new(object.claim(), peer, failure_domain, object)?
            {
                added = added.saturating_add(1);
            }
        }
        Ok(added)
    }

    /// Merge storage-backed availability for the already selected semantic
    /// suffix. A provider may hold only some bodies or only the tip terminal;
    /// source diversity must not require every object to coexist on one peer.
    pub fn add_inventory(
        &mut self,
        peer: PeerId,
        failure_domain: FailureDomain,
        headers: &[ValidatedHeader],
        records: &[HeaderInventoryRecord],
    ) -> Result<usize, SuffixSyncError> {
        if headers != self.plan.headers() || records.len() != headers.len() {
            return Err(SuffixSyncError::PlanMismatch);
        }
        let mut advertised = 0usize;
        for (header, record) in headers.iter().zip(records) {
            if record.header != header.header {
                return Err(SuffixSyncError::InventoryHeaderMismatch);
            }
            if let Some(body) = record.body {
                if body.claim.height != header.header.height || body.claim.block_hash != header.hash
                {
                    return Err(SuffixSyncError::ObjectClaimMismatch);
                }
                if self.fetcher.advertise_new(
                    ObjectClaimId::BlockBody(body.claim),
                    peer,
                    failure_domain,
                    ObjectId::BlockBody(body),
                )? {
                    advertised = advertised.saturating_add(1);
                }
            }
        }
        // Review I1: the root block's terminal of a plan that requires it.
        if let Some(root_claim) = self.plan.relation_root_terminal() {
            let base_height = self.plan.base().height;
            let root_terminal = root_claim
                .height
                .checked_sub(base_height.saturating_add(1))
                .and_then(|index| records.get(index as usize))
                .and_then(|record| record.terminal);
            if let Some(terminal) = root_terminal {
                if terminal.claim != root_claim {
                    return Err(SuffixSyncError::ObjectClaimMismatch);
                }
                if self.fetcher.advertise_new(
                    ObjectClaimId::Terminal(root_claim),
                    peer,
                    failure_domain,
                    ObjectId::Terminal(terminal),
                )? {
                    advertised = advertised.saturating_add(1);
                }
            }
        }
        if let Some(terminal) = records.last().and_then(|record| record.terminal) {
            let required_terminal = self
                .plan
                .required_objects()
                .last()
                .copied()
                .ok_or(SuffixSyncError::MissingTipTerminal)?;
            if required_terminal != ObjectClaimId::Terminal(terminal.claim) {
                return Err(SuffixSyncError::ObjectClaimMismatch);
            }
            if self.fetcher.advertise_new(
                required_terminal,
                peer,
                failure_domain,
                ObjectId::Terminal(terminal),
            )? {
                advertised = advertised.saturating_add(1);
            }
        }
        Ok(advertised)
    }

    /// Start all currently schedulable jobs and coalesce body requests by
    /// source. A terminal always occupies its own bounded request.
    pub fn schedule(&mut self, now_ms: u64) -> Vec<ExactObjectRequest> {
        self.expire_disconnected_requests();
        let mut assignments = Vec::new();
        for claim in self.plan.required_objects() {
            if self.fetcher.state(*claim) != Some(FetchState::Wanted) {
                continue;
            }
            if let Ok(assignment) = self.fetcher.start_primary(*claim, now_ms) {
                assignments.push(assignment);
            }
        }
        for claim in self.plan.required_objects() {
            if !matches!(claim, ObjectClaimId::Terminal(_)) {
                continue;
            }
            if let Ok(assignment) =
                self.fetcher
                    .start_hedge(*claim, now_ms, TERMINAL_HEDGE_NO_PROGRESS_MS)
            {
                assignments.push(assignment);
            }
        }
        if !self.terminal_hedge_rotation_used {
            let rotation_claim = self.plan.required_objects().iter().find_map(|claim| {
                let ObjectClaimId::Terminal(_) = claim else {
                    return None;
                };
                let Some(FetchState::InFlight {
                    hedge: Some(hedge), ..
                }) = self.fetcher.state(*claim)
                else {
                    return None;
                };
                let hedge_started_ms = self
                    .pending
                    .values()
                    .filter(|pending| {
                        pending.peer == hedge
                            && pending.objects.len() == 1
                            && pending.objects[0].claim() == *claim
                    })
                    .map(|pending| pending.issued_at_ms)
                    .max()?;
                (now_ms.saturating_sub(hedge_started_ms) >= TERMINAL_HEDGE_ROTATE_AFTER_MS)
                    .then_some(*claim)
            });
            if let Some(claim) = rotation_claim {
                if let Ok(assignment) =
                    self.fetcher
                        .rotate_hedge(claim, now_ms, TERMINAL_ROTATED_SOURCE_BACKOFF_MS)
                {
                    self.terminal_hedge_rotation_used = true;
                    tracing::info!(
                        plan_id = ?self.plan.id(),
                        target_height = self.plan.target().height,
                        peer = %assignment.peer,
                        "stalled exact terminal hedge rotated to a third failure domain"
                    );
                    assignments.push(assignment);
                }
            }
        }

        let mut body_groups: Vec<(PeerId, Vec<ObjectId>, usize)> = Vec::new();
        let mut requests = Vec::new();
        for assignment in assignments {
            if matches!(assignment.object, ObjectId::Terminal(_)) {
                requests.push(self.allocate_request(
                    assignment.peer,
                    vec![assignment.object],
                    now_ms,
                ));
                continue;
            }
            let encoded_len = assignment.object.encoded_len().unwrap_or(0) as usize;
            if let Some((_, objects, bytes)) =
                body_groups.iter_mut().find(|(peer, objects, bytes)| {
                    *peer == assignment.peer
                        && objects.len() < MAX_OBJECTS_PER_REQUEST
                        && bytes.saturating_add(encoded_len) <= MAX_OBJECT_RESPONSE_PAYLOAD_BYTES
                })
            {
                objects.push(assignment.object);
                *bytes += encoded_len;
            } else {
                body_groups.push((assignment.peer, vec![assignment.object], encoded_len));
            }
        }
        requests.extend(
            body_groups
                .into_iter()
                .map(|(peer, objects, _)| self.allocate_request(peer, objects, now_ms)),
        );
        requests
    }

    fn allocate_request(
        &mut self,
        peer: PeerId,
        objects: Vec<ObjectId>,
        issued_at_ms: u64,
    ) -> ExactObjectRequest {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        for object in &objects {
            *self.asked.entry((object.claim(), peer)).or_default() += 1;
        }
        let previous = self.pending.insert(
            token,
            PendingRequest {
                peer,
                objects: objects.clone(),
                issued_at_ms,
                disconnected_at: None,
            },
        );
        debug_assert!(previous.is_none());
        ExactObjectRequest {
            token,
            peer,
            objects,
        }
    }

    pub fn accept_response(
        &mut self,
        token: u64,
        peer: PeerId,
        payloads: Vec<ObjectPayload>,
        permit: Option<Arc<OwnedSemaphorePermit>>,
    ) -> Result<usize, SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        let response_objects = payloads
            .iter()
            .map(|payload| payload.object)
            .collect::<Vec<_>>();
        if pending.peer != peer || pending.objects != response_objects {
            for object in pending.objects {
                let _ =
                    self.fetcher
                        .fail_source_at(object.claim(), pending.peer, current_time_ms());
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }

        // Validate the complete response before advancing any object. One bad
        // member of a coalesced body response must rotate the whole source
        // lease, not leave the remaining claims stuck in Receiving after the
        // correlation token has been consumed.
        if payloads.iter().any(|payload| {
            payload
                .bytes
                .as_ref()
                .is_some_and(|bytes| !payload.object.matches_bytes(bytes))
        }) {
            self.fetcher.quarantine_source(peer);
            return Err(SuffixSyncError::ContentMismatch);
        }

        let mut received = 0usize;
        for payload in payloads {
            let claim = payload.object.claim();
            // The other leg of a bounded hedge may complete after the exact
            // object was already authenticated.  Consume that correlation as
            // a harmless duplicate rather than treating an honest provider
            // as an inactive source.
            if matches!(
                self.fetcher.state(claim),
                Some(FetchState::Verified { object }) if object == payload.object
            ) {
                continue;
            }
            let Some(bytes) = payload.bytes else {
                self.fetcher.mark_unavailable(claim, peer)?;
                continue;
            };
            self.fetcher.finish_receive(claim, peer, payload.object)?;
            self.fetcher.mark_verified(claim, payload.object)?;
            self.received.insert(
                claim,
                ReceivedObject {
                    object: payload.object,
                    source: peer,
                    bytes,
                    _permit: permit.clone(),
                },
            );
            received = received.saturating_add(1);
        }
        Ok(received)
    }

    /// Reject a provider across this immutable suffix after a response proves
    /// that its exact-object service is malformed. Headers from that peer may
    /// still be useful; only its object advertisements lose transport trust.
    pub fn quarantine_provider(&mut self, peer: PeerId) {
        self.fetcher.quarantine_source(peer);
    }

    /// v1.7.4: ask `peers` for this plan's objects before its other
    /// providers, at equal failures ([`ObjectFetcher::prefer`]).
    pub fn prefer_sources(&mut self, peers: impl IntoIterator<Item = PeerId>) {
        self.fetcher.prefer(peers);
    }

    /// v1.7.4: `peer` served bytes for this plan that match the digest it
    /// named but are no block of it. Everything it served is dropped and it
    /// is no source of this plan any more ([`Self::quarantine_provider`]):
    /// each object it served is wanted again from the other providers, and
    /// what they served is kept. Returns whether every object still missing
    /// has a provider left.
    pub fn reject_served_by(&mut self, peer: PeerId) -> bool {
        self.fetcher.quarantine_source(peer);
        let served = self
            .received
            .iter()
            .filter(|(_, received)| received.source == peer)
            .map(|(claim, _)| *claim)
            .collect::<Vec<_>>();
        for claim in served {
            self.received.remove(&claim);
            let _ = self.fetcher.reopen(claim);
        }
        self.asked.retain(|(_, asked), _| *asked != peer);
        self.plan
            .required_objects()
            .iter()
            .all(|claim| self.received.contains_key(claim) || self.fetcher.has_source(*claim))
    }

    pub fn request_unavailable(
        &mut self,
        token: u64,
        peer: PeerId,
        objects: &[ObjectId],
    ) -> Result<(), SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        if pending.peer != peer || pending.objects != objects {
            for object in pending.objects {
                let _ =
                    self.fetcher
                        .fail_source_at(object.claim(), pending.peer, current_time_ms());
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }
        for object in pending.objects {
            self.fetcher.mark_unavailable(object.claim(), peer)?;
        }
        Ok(())
    }

    pub fn reject_response_provider(
        &mut self,
        token: u64,
        peer: PeerId,
        objects: &[ObjectId],
    ) -> Result<(), SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        if pending.peer != peer || pending.objects != objects {
            for object in pending.objects {
                let _ =
                    self.fetcher
                        .fail_source_at(object.claim(), pending.peer, current_time_ms());
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }
        self.fetcher.quarantine_source(peer);
        Ok(())
    }

    pub fn request_failed(
        &mut self,
        token: u64,
        peer: PeerId,
        objects: &[ObjectId],
        now_ms: u64,
    ) -> Result<(), SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        if pending.peer != peer || pending.objects != objects {
            for object in pending.objects {
                let _ = self
                    .fetcher
                    .fail_source_at(object.claim(), pending.peer, now_ms);
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }
        for object in pending.objects {
            self.fetcher.fail_source_at(object.claim(), peer, now_ms)?;
            self.fetcher
                .forget_late_response(object.claim(), peer, object);
        }
        Ok(())
    }

    /// The serving peer is healthy and still advertises these exact objects,
    /// but its bounded data plane is temporarily full. Preserve the immutable
    /// selection and every verified object while delaying only this source.
    pub fn request_busy(
        &mut self,
        token: u64,
        peer: PeerId,
        objects: &[ObjectId],
        retry_at_ms: u64,
    ) -> Result<(), SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        if pending.peer != peer || pending.objects != objects {
            for object in pending.objects {
                let _ =
                    self.fetcher
                        .fail_source_at(object.claim(), pending.peer, current_time_ms());
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }
        for object in pending.objects {
            self.fetcher
                .busy_source(object.claim(), peer, retry_at_ms)?;
            self.fetcher
                .forget_late_response(object.claim(), peer, object);
        }
        Ok(())
    }

    /// True when this immutable suffix still has missing objects but no
    /// eligible source, request, locally received bytes, or late correlated
    /// response. The caller may then perform bounded provider discovery and,
    /// only after that fails, retire this transport plan without touching the
    /// HeaderDAG or canonical database.
    pub fn unfinished_transport_is_stalled(&self, now_ms: u64) -> bool {
        self.fetcher.unfinished_transport_is_stalled(now_ms)
    }

    pub fn unfinished_transport_is_extinct(&self) -> bool {
        self.fetcher.unfinished_transport_is_extinct()
    }

    /// Undo a request that never left the local process because the bounded
    /// data lane was full. Unlike `request_failed`, this does not increment a
    /// source failure or rotate away from a healthy provider.
    pub fn defer_request(
        &mut self,
        token: u64,
        peer: PeerId,
        objects: &[ObjectId],
    ) -> Result<(), SuffixSyncError> {
        let pending = self
            .pending
            .remove(&token)
            .ok_or(SuffixSyncError::UnknownToken)?;
        if pending.peer != peer || pending.objects != objects {
            for object in pending.objects {
                let _ =
                    self.fetcher
                        .fail_source_at(object.claim(), pending.peer, current_time_ms());
            }
            return Err(SuffixSyncError::CorrelationMismatch);
        }
        for object in pending.objects {
            let key = (object.claim(), peer);
            if let Some(asked) = self.asked.get_mut(&key) {
                *asked -= 1;
                if *asked == 0 {
                    self.asked.remove(&key);
                }
            }
            self.fetcher.defer_source(object.claim(), peer)?;
            self.fetcher
                .forget_late_response(object.claim(), peer, object);
        }
        Ok(())
    }

    pub fn disconnect(&mut self, peer: PeerId) {
        let now = Instant::now();
        for pending in self.pending.values_mut() {
            if pending.peer == peer {
                pending.disconnected_at.get_or_insert(now);
            }
        }
        self.fetcher.disconnect(peer);
    }

    fn expire_disconnected_requests(&mut self) {
        let now = Instant::now();
        let expired = self
            .pending
            .iter()
            .filter_map(|(token, pending)| {
                pending
                    .disconnected_at
                    .is_some_and(|at| now.duration_since(at) >= DISCONNECTED_RESPONSE_GRACE)
                    .then_some(*token)
            })
            .collect::<Vec<_>>();
        for token in expired {
            if let Some(pending) = self.pending.remove(&token) {
                for object in pending.objects {
                    self.fetcher
                        .forget_late_response(object.claim(), pending.peer, object);
                }
            }
        }
    }

    /// The authenticated bytes of `object` and the peer that served them,
    /// once received (until [`Self::into_fetched`] consumes the plan).
    pub fn received_bytes(&self, object: &ObjectId) -> Option<(&[u8], PeerId)> {
        self.received
            .get(&object.claim())
            .filter(|received| received.object == *object)
            .map(|received| (received.bytes.as_slice(), received.source))
    }

    /// How many of the plan's objects are received and authenticated.
    pub fn received_count(&self) -> usize {
        self.received.len()
    }

    /// Every peer asked for an object of this plan still missing, in a stable
    /// order: a request for it left this node (one [`Self::defer_request`]
    /// took back never did). A peer that only offered the object was never
    /// asked, and withheld nothing.
    pub fn missing_object_sources(&self) -> Vec<PeerId> {
        let mut sources = self
            .asked
            .keys()
            .filter(|(claim, _)| !self.received.contains_key(claim))
            .map(|(_, peer)| *peer)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        sources.sort_by_key(|peer| peer.to_bytes());
        sources
    }

    pub fn is_complete(&self) -> bool {
        self.plan.required_objects().iter().all(|claim| {
            matches!(
                self.fetcher.state(*claim),
                Some(FetchState::Verified { .. })
            ) && self.received.contains_key(claim)
        })
    }

    pub fn into_fetched(mut self) -> Result<FetchedSuffix, SuffixSyncError> {
        if !self.is_complete() {
            return Err(SuffixSyncError::Incomplete);
        }
        let mut body_bytes = Vec::with_capacity(self.plan.headers().len());
        let mut body_sources = Vec::with_capacity(self.plan.headers().len());
        let mut terminal_bytes = None;
        let mut terminal_source = None;
        let mut relation_root_terminal = None;
        let mut tip_body_object = None;
        let mut terminal_object = None;
        let target_height = self.plan.target().height;
        let mut permits = Vec::new();
        for claim in self.plan.required_objects() {
            let received = self
                .received
                .remove(claim)
                .ok_or(SuffixSyncError::Incomplete)?;
            if received.object.claim() != *claim {
                return Err(SuffixSyncError::ObjectClaimMismatch);
            }
            if let Some(permit) = received._permit {
                permits.push(permit);
            }
            match received.object {
                ObjectId::BlockBody(body) => {
                    tip_body_object = Some(body);
                    body_bytes.push(received.bytes);
                    body_sources.push(received.source);
                }
                ObjectId::Terminal(terminal) if terminal.claim.height != target_height => {
                    relation_root_terminal = Some((received.bytes, received.source));
                }
                ObjectId::Terminal(terminal) => {
                    terminal_object = Some(terminal);
                    terminal_bytes = Some(received.bytes);
                    terminal_source = Some(received.source);
                }
                ObjectId::SnapshotManifest(_) | ObjectId::StateSegment(_) => {
                    return Err(SuffixSyncError::WrongPlanKind)
                }
            }
        }
        let tip_header = self
            .plan
            .headers()
            .last()
            .ok_or(SuffixSyncError::EmptySuffix)?
            .header;
        let tip_announcement = HeaderAnnouncement {
            header: tip_header,
            body: tip_body_object.ok_or(SuffixSyncError::Incomplete)?,
            terminal: terminal_object.ok_or(SuffixSyncError::MissingTipTerminal)?,
            providers: ProviderFlags::new(true, true, false),
        };
        tip_announcement
            .validate()
            .map_err(|_| SuffixSyncError::ObjectClaimMismatch)?;
        Ok(FetchedSuffix {
            plan: self.plan,
            body_bytes,
            body_sources,
            terminal_bytes: terminal_bytes.ok_or(SuffixSyncError::MissingTipTerminal)?,
            terminal_source: terminal_source.ok_or(SuffixSyncError::MissingTipTerminal)?,
            relation_root_terminal,
            tip_announcement,
            _permits: permits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jetsam_chain::{
        block_header::{block_id, semantic_header_id, BlockHeader},
        consensus::genesis_header,
    };
    use jetsam_p2p::object_protocol::{
        BlockBodyClaimId, BlockBodyObjectId, TerminalClaimId, TerminalObjectId,
    };

    fn child(parent: BlockHeader, marker: u8) -> ValidatedHeader {
        let mut header = parent;
        header.height += 1;
        header.prev_block_hash = block_id(&parent);
        header.timestamp += 1;
        header.nonce = marker.into();
        ValidatedHeader::new_after_consensus_checks(header, [marker; 32])
    }

    fn offer(markers: &[u8], body_digest_delta: u8) -> SuffixOffer {
        let genesis = genesis_header();
        let base = ChainPoint::new(0, block_id(&genesis));
        let mut parent = genesis;
        let mut headers = Vec::new();
        let mut records = Vec::new();
        for marker in markers {
            let validated = child(parent, *marker);
            parent = validated.header;
            let body = BlockBodyObjectId {
                claim: BlockBodyClaimId {
                    height: validated.header.height,
                    block_hash: validated.hash,
                },
                byte_digest: [marker.wrapping_add(body_digest_delta); 32],
                encoded_len: 8,
            };
            records.push(HeaderInventoryRecord {
                header: validated.header,
                body: Some(body),
                terminal: None,
            });
            headers.push(validated);
        }
        let tip = headers.last().unwrap();
        records.last_mut().unwrap().terminal = Some(TerminalObjectId {
            claim: TerminalClaimId {
                height: tip.header.height,
                semantic_header_id: semantic_header_id(&tip.header),
                proof_class: 0,
            },
            byte_digest: [0xEE; 32],
            encoded_len: 16,
        });
        SuffixOffer::live(base, headers, &records).unwrap()
    }

    fn payload(object: ObjectId) -> ObjectPayload {
        // Tests below exercise state transitions rather than the production
        // Poseidon digest, so synthesize unavailable replies unless exact
        // bytes are explicitly built by the test.
        ObjectPayload {
            object,
            bytes: None,
        }
    }

    #[test]
    fn offer_accepts_partial_bodies_but_requires_one_tip_terminal() {
        let valid = offer(&[1, 2], 1);
        assert_eq!(valid.plan().required_objects().len(), 3);

        let mut records = valid
            .plan()
            .headers()
            .iter()
            .map(|header| HeaderInventoryRecord::header_only(header.header))
            .collect::<Vec<_>>();
        records[0].body = valid.objects()[0].into_block_body();
        records[1].terminal = match valid.objects().last().copied().unwrap() {
            ObjectId::Terminal(terminal) => Some(terminal),
            _ => panic!("suffix offer must end in a terminal"),
        };
        let partial = SuffixOffer::live(
            valid.plan().base(),
            valid.plan().headers().to_vec(),
            &records,
        )
        .unwrap();
        assert_eq!(partial.objects().len(), 2);

        records[1].terminal = None;
        assert_eq!(
            SuffixOffer::live(
                valid.plan().base(),
                valid.plan().headers().to_vec(),
                &records,
            )
            .unwrap_err(),
            SuffixSyncError::MissingTipTerminal
        );
    }

    /// v1.7.4: two plans for one suffix (one let go, the next toward the same
    /// header: the same plan id) share no request token, so that what the
    /// first hears late is answered to nobody in the second. Tokens are
    /// never zero.
    #[test]
    fn two_plans_with_one_id_share_no_request_token() {
        let peer = PeerId::random();
        let suffix = offer(&[1, 2], 1);
        let object = suffix.objects()[0];
        let mut first = SuffixSync::from_offer(peer, FailureDomain(1), suffix.clone()).unwrap();
        let mut second = SuffixSync::from_offer(peer, FailureDomain(1), suffix).unwrap();
        assert_eq!(first.plan_id(), second.plan_id());
        let tokens = |sync: &mut SuffixSync| {
            (0..64)
                .map(|_| sync.allocate_request(peer, vec![object], 0).token)
                .collect::<HashSet<_>>()
        };
        let (first, second) = (tokens(&mut first), tokens(&mut second));
        assert_eq!((first.len(), second.len()), (64, 64));
        assert!(!first.contains(&0) && !second.contains(&0));
        assert!(first.is_disjoint(&second), "a token shared by two plans");
    }

    #[test]
    fn failed_source_rotates_without_losing_other_object_progress() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let first_offer = offer(&[1, 2], 1);
        let second_offer = first_offer.clone();
        let first_claim = first_offer.objects()[0].claim();
        let second_claim = first_offer.objects()[1].claim();
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), first_offer).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), second_offer)
            .unwrap();
        let requests = sync.schedule(0);
        let body_request = requests
            .iter()
            .find(|request| {
                request
                    .objects
                    .iter()
                    .any(|object| object.claim() == first_claim)
            })
            .unwrap()
            .clone();
        sync.request_failed(
            body_request.token,
            body_request.peer,
            &body_request.objects,
            0,
        )
        .unwrap();
        let retried = sync.schedule(1);
        assert!(retried.iter().any(|request| {
            request.peer != body_request.peer
                && request
                    .objects
                    .iter()
                    .any(|object| object.claim() == first_claim)
        }));
        assert_ne!(sync.fetcher.state(second_claim), None);
    }

    #[test]
    fn unavailable_encoding_can_move_to_another_exact_encoding() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let first_offer = offer(&[1], 1);
        let second_offer = offer(&[1], 9);
        assert_eq!(first_offer.plan().id(), second_offer.plan().id());
        let claim = first_offer.objects()[0].claim();
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), first_offer).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), second_offer)
            .unwrap();
        let request = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects.iter().any(|object| object.claim() == claim))
            .unwrap();
        let unavailable = request.objects.iter().copied().map(payload).collect();
        sync.accept_response(request.token, request.peer, unavailable, None)
            .unwrap();
        let replacement = sync
            .schedule(1)
            .into_iter()
            .find(|request| request.objects.iter().any(|object| object.claim() == claim))
            .unwrap();
        assert_ne!(replacement.peer, request.peer);
        assert_ne!(replacement.objects[0], request.objects[0]);
    }

    #[test]
    fn body_only_inventory_can_join_an_existing_terminal_plan() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let offer = offer(&[1, 2], 1);
        let headers = offer.plan().headers().to_vec();
        let mut records = headers
            .iter()
            .map(|header| HeaderInventoryRecord::header_only(header.header))
            .collect::<Vec<_>>();
        for (record, object) in records.iter_mut().zip(&offer.objects[..headers.len()]) {
            record.body = (*object).into_block_body();
        }
        let first_body = offer.objects[0];
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), offer).unwrap();
        assert_eq!(
            sync.add_inventory(second_peer, FailureDomain(2), &headers, &records)
                .unwrap(),
            headers.len()
        );
        let request = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects.contains(&first_body))
            .unwrap();
        let expected_retry_peer = if request.peer == first_peer {
            second_peer
        } else {
            first_peer
        };
        sync.request_failed(request.token, request.peer, &request.objects, 0)
            .unwrap();
        assert!(sync.schedule(1).iter().any(|retry| {
            retry.peer == expected_retry_peer && retry.objects.contains(&first_body)
        }));
    }

    #[test]
    fn local_data_queue_backpressure_returns_every_object_to_wanted() {
        let peer = PeerId::random();
        let offer = offer(&[1, 2], 1);
        let mut sync = SuffixSync::from_offer(peer, FailureDomain(1), offer).unwrap();
        let requests = sync.schedule(0);
        assert!(!requests.is_empty());
        for request in &requests {
            sync.defer_request(request.token, request.peer, &request.objects)
                .unwrap();
        }
        let counts = sync.fetcher.counts();
        assert_eq!(counts.in_flight, 0);
        assert_eq!(counts.wanted, sync.plan.required_objects().len());
        assert_eq!(sync.schedule(1).len(), requests.len());
    }

    /// v1.7.4: only a source asked for an object still missing withheld it.
    /// Three sources offer the same objects; the one asked (fewest failures,
    /// then lowest rank, `source_order`) never answers: it alone is named. A
    /// request that never left this node (`defer_request`) asked nobody.
    #[test]
    fn only_a_source_asked_for_a_missing_object_withheld_it() {
        let mut peers = [PeerId::random(), PeerId::random(), PeerId::random()];
        peers.sort_by_key(crate::networking::source_order::rank);
        let offer = offer(&[1, 2], 1);
        let mut sync = SuffixSync::from_offer(peers[2], FailureDomain(1), offer.clone()).unwrap();
        sync.add_offer(peers[1], FailureDomain(1), offer.clone())
            .unwrap();
        sync.add_offer(peers[0], FailureDomain(1), offer).unwrap();
        assert!(sync.missing_object_sources().is_empty(), "nobody asked yet");

        let requests = sync.schedule(0);
        assert!(!requests.is_empty() && requests.iter().all(|request| request.peer == peers[0]));
        for request in &requests {
            sync.defer_request(request.token, request.peer, &request.objects)
                .unwrap();
        }
        assert!(
            sync.missing_object_sources().is_empty(),
            "the requests never left"
        );

        let requests = sync.schedule(1);
        assert!(!requests.is_empty() && requests.iter().all(|request| request.peer == peers[0]));
        assert_eq!(sync.missing_object_sources(), vec![peers[0]]);
    }

    #[test]
    fn remote_busy_preserves_exact_objects_and_delays_the_source() {
        let peer = PeerId::random();
        let offer = offer(&[1], 1);
        let mut sync = SuffixSync::from_offer(peer, FailureDomain(1), offer).unwrap();
        let request = sync.schedule(10).pop().unwrap();
        sync.request_busy(request.token, peer, &request.objects, 100)
            .unwrap();
        assert!(sync.schedule(349).is_empty());
        let retry = sync.schedule(350).pop().unwrap();
        assert_eq!(retry.peer, peer);
        assert_eq!(retry.objects, request.objects);
    }

    #[test]
    fn stalled_terminal_uses_one_distinct_domain_hedge() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let offer = offer(&[1], 1);
        let terminal = *offer.objects().last().unwrap();
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), offer.clone()).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), offer)
            .unwrap();

        let primary = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .expect("tip terminal receives a primary request");
        assert!(sync.schedule(TERMINAL_HEDGE_NO_PROGRESS_MS - 1).is_empty());

        let hedge = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .expect("stalled terminal receives one bounded hedge");
        assert_ne!(hedge.peer, primary.peer);
        assert!(sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS.saturating_mul(2))
            .is_empty());
    }

    #[test]
    fn stalled_terminal_hedge_rotates_once_to_a_third_domain() {
        let peers = [PeerId::random(), PeerId::random(), PeerId::random()];
        let offer = offer(&[1], 1);
        let terminal = *offer.objects().last().unwrap();
        let mut sync = SuffixSync::from_offer(peers[0], FailureDomain(1), offer.clone()).unwrap();
        sync.add_offer(peers[1], FailureDomain(2), offer.clone())
            .unwrap();
        sync.add_offer(peers[2], FailureDomain(3), offer).unwrap();

        let primary = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();
        let hedge = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();
        assert!(sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS + TERMINAL_HEDGE_ROTATE_AFTER_MS - 1)
            .is_empty());

        let replacement = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS + TERMINAL_HEDGE_ROTATE_AFTER_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .expect("stalled hedge rotates to the remaining independent provider");
        assert_ne!(replacement.peer, primary.peer);
        assert_ne!(replacement.peer, hedge.peer);
        sync.request_failed(
            hedge.token,
            hedge.peer,
            &hedge.objects,
            TERMINAL_HEDGE_NO_PROGRESS_MS + TERMINAL_HEDGE_ROTATE_AFTER_MS,
        )
        .unwrap();
        assert_eq!(
            sync.fetcher.state(terminal.claim()),
            Some(FetchState::InFlight {
                primary: primary.peer,
                hedge: Some(replacement.peer),
            })
        );
        assert!(sync
            .schedule(
                TERMINAL_HEDGE_NO_PROGRESS_MS + TERMINAL_HEDGE_ROTATE_AFTER_MS.saturating_mul(2)
            )
            .is_empty());
    }

    #[test]
    fn late_rotated_terminal_hedge_remains_a_harmless_winner() {
        let peers = [PeerId::random(), PeerId::random(), PeerId::random()];
        let mut offer = offer(&[1], 1);
        let terminal_bytes = vec![0xC7; 101];
        let terminal = match *offer.objects().last().unwrap() {
            ObjectId::Terminal(terminal) => ObjectId::Terminal(
                TerminalObjectId::from_bytes(terminal.claim, &terminal_bytes).unwrap(),
            ),
            _ => panic!("suffix offer must end in a terminal"),
        };
        *offer.objects.last_mut().unwrap() = terminal;
        let mut sync = SuffixSync::from_offer(peers[0], FailureDomain(1), offer.clone()).unwrap();
        sync.add_offer(peers[1], FailureDomain(2), offer.clone())
            .unwrap();
        sync.add_offer(peers[2], FailureDomain(3), offer).unwrap();
        let _primary = sync.schedule(0);
        let retired_hedge = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();
        let replacement = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS + TERMINAL_HEDGE_ROTATE_AFTER_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();
        assert_ne!(replacement.peer, retired_hedge.peer);

        assert_eq!(
            sync.accept_response(
                retired_hedge.token,
                retired_hedge.peer,
                vec![ObjectPayload {
                    object: terminal,
                    bytes: Some(terminal_bytes),
                }],
                None,
            )
            .unwrap(),
            1
        );
    }

    #[test]
    fn terminal_hedge_never_duplicates_one_failure_domain() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let offer = offer(&[1], 1);
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(7), offer.clone()).unwrap();
        sync.add_offer(second_peer, FailureDomain(7), offer)
            .unwrap();
        let _primary = sync.schedule(0);
        assert!(sync.schedule(TERMINAL_HEDGE_NO_PROGRESS_MS).is_empty());
    }

    #[test]
    fn late_primary_after_terminal_hedge_is_a_harmless_duplicate() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let mut offer = offer(&[1], 1);
        let terminal_bytes = vec![0xA5; 97];
        let terminal = match *offer.objects().last().unwrap() {
            ObjectId::Terminal(terminal) => ObjectId::Terminal(
                TerminalObjectId::from_bytes(terminal.claim, &terminal_bytes).unwrap(),
            ),
            _ => panic!("suffix offer must end in a terminal"),
        };
        *offer.objects.last_mut().unwrap() = terminal;
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), offer.clone()).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), offer)
            .unwrap();
        let primary = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();
        let hedge = sync
            .schedule(TERMINAL_HEDGE_NO_PROGRESS_MS)
            .into_iter()
            .find(|request| request.objects == [terminal])
            .unwrap();

        let payload = || ObjectPayload {
            object: terminal,
            bytes: Some(terminal_bytes.clone()),
        };
        assert_eq!(
            sync.accept_response(hedge.token, hedge.peer, vec![payload()], None)
                .unwrap(),
            1
        );
        assert_eq!(
            sync.accept_response(primary.token, primary.peer, vec![payload()], None)
                .unwrap(),
            0
        );
    }

    #[test]
    fn complete_exact_responses_preserve_body_order_and_tip_terminal() {
        let peer = PeerId::random();
        let mut offer = offer(&[1, 2], 1);
        let mut expected = HashMap::new();
        for (index, object) in offer.objects.iter_mut().enumerate() {
            let bytes = vec![0x40 + index as u8; 11 + index];
            *object = match *object {
                ObjectId::BlockBody(body) => {
                    ObjectId::BlockBody(BlockBodyObjectId::from_bytes(body.claim, &bytes).unwrap())
                }
                ObjectId::Terminal(terminal) => ObjectId::Terminal(
                    TerminalObjectId::from_bytes(terminal.claim, &bytes).unwrap(),
                ),
                _ => unreachable!(),
            };
            expected.insert(*object, bytes);
        }
        let expected_bodies = offer.objects[..2]
            .iter()
            .map(|object| expected[object].clone())
            .collect::<Vec<_>>();
        let expected_terminal = expected[offer.objects.last().unwrap()].clone();
        let expected_tip_body = offer.objects[1].into_block_body().unwrap();
        let expected_tip_terminal = offer.objects[2].into_terminal().unwrap();
        let expected_tip_header = offer.plan().headers().last().unwrap().header;
        let mut sync = SuffixSync::from_offer(peer, FailureDomain(1), offer).unwrap();
        for request in sync.schedule(0) {
            let payloads = request
                .objects
                .iter()
                .map(|object| ObjectPayload {
                    object: *object,
                    bytes: Some(expected[object].clone()),
                })
                .collect();
            sync.accept_response(request.token, request.peer, payloads, None)
                .unwrap();
        }
        assert!(sync.is_complete());
        let fetched = sync.into_fetched().unwrap();
        assert_eq!(fetched.body_bytes, expected_bodies);
        assert_eq!(fetched.body_sources, vec![peer, peer]);
        assert_eq!(fetched.terminal_bytes, expected_terminal);
        assert_eq!(fetched.terminal_source, peer);
        assert_eq!(
            fetched.tip_announcement(),
            HeaderAnnouncement {
                header: expected_tip_header,
                body: expected_tip_body,
                terminal: expected_tip_terminal,
                providers: ProviderFlags::new(true, true, false),
            }
        );
    }

    #[test]
    fn fetched_suffix_preserves_independent_body_and_terminal_sources() {
        let body_peer = PeerId::random();
        let terminal_peer = PeerId::random();
        let mut complete = offer(&[1, 2], 1);
        let mut bytes_by_object = HashMap::new();
        for (index, object) in complete.objects.iter_mut().enumerate() {
            let bytes = vec![0x50 + index as u8; 12 + index];
            *object = match *object {
                ObjectId::BlockBody(body) => {
                    ObjectId::BlockBody(BlockBodyObjectId::from_bytes(body.claim, &bytes).unwrap())
                }
                ObjectId::Terminal(terminal) => ObjectId::Terminal(
                    TerminalObjectId::from_bytes(terminal.claim, &bytes).unwrap(),
                ),
                _ => unreachable!(),
            };
            bytes_by_object.insert(*object, bytes);
        }

        let headers = complete.plan().headers().to_vec();
        let mut terminal_records = headers
            .iter()
            .map(|header| HeaderInventoryRecord::header_only(header.header))
            .collect::<Vec<_>>();
        terminal_records.last_mut().unwrap().terminal =
            complete.objects.last().copied().unwrap().into_terminal();
        let terminal_offer =
            SuffixOffer::live(complete.plan().base(), headers.clone(), &terminal_records).unwrap();

        let mut body_records = headers
            .iter()
            .map(|header| HeaderInventoryRecord::header_only(header.header))
            .collect::<Vec<_>>();
        for (record, object) in body_records
            .iter_mut()
            .zip(&complete.objects[..headers.len()])
        {
            record.body = (*object).into_block_body();
        }

        let mut sync =
            SuffixSync::from_offer(terminal_peer, FailureDomain(1), terminal_offer).unwrap();
        sync.add_inventory(body_peer, FailureDomain(2), &headers, &body_records)
            .unwrap();
        for request in sync.schedule(0) {
            let payloads = request
                .objects
                .iter()
                .map(|object| ObjectPayload {
                    object: *object,
                    bytes: Some(bytes_by_object[object].clone()),
                })
                .collect();
            sync.accept_response(request.token, request.peer, payloads, None)
                .unwrap();
        }

        let fetched = sync.into_fetched().unwrap();
        assert_eq!(fetched.body_sources, vec![body_peer, body_peer]);
        assert_eq!(fetched.terminal_source, terminal_peer);
    }

    #[test]
    fn queued_exact_response_survives_disconnect_event_overtake() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let mut offer = offer(&[1, 2], 1);
        let mut bytes_by_object = HashMap::new();
        for (index, object) in offer.objects.iter_mut().enumerate() {
            let bytes = vec![0x60 + index as u8; 12 + index];
            *object = match *object {
                ObjectId::BlockBody(body) => {
                    ObjectId::BlockBody(BlockBodyObjectId::from_bytes(body.claim, &bytes).unwrap())
                }
                ObjectId::Terminal(terminal) => ObjectId::Terminal(
                    TerminalObjectId::from_bytes(terminal.claim, &bytes).unwrap(),
                ),
                _ => unreachable!(),
            };
            bytes_by_object.insert(*object, bytes);
        }
        let second_offer = offer.clone();
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), offer).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), second_offer)
            .unwrap();
        let queued = sync.schedule(0).pop().unwrap();
        let disconnected = queued.peer;
        let payloads = queued
            .objects
            .iter()
            .map(|object| ObjectPayload {
                object: *object,
                bytes: Some(bytes_by_object[object].clone()),
            })
            .collect::<Vec<_>>();

        sync.disconnect(disconnected);
        let retry = sync
            .schedule(1)
            .into_iter()
            .find(|request| {
                request.peer != disconnected
                    && request
                        .objects
                        .iter()
                        .any(|object| queued.objects.contains(object))
            })
            .expect("failover begins without invalidating the queued old response");
        assert_ne!(retry.peer, disconnected);

        sync.accept_response(queued.token, disconnected, payloads, None)
            .unwrap();
        for object in queued.objects {
            assert!(matches!(
                sync.fetcher.state(object.claim()),
                Some(FetchState::Verified { object: verified }) if verified == object
            ));
        }
    }

    #[test]
    fn one_bad_batched_body_rotates_every_claim_in_the_consumed_request() {
        let first_peer = PeerId::random();
        let second_peer = PeerId::random();
        let mut offer = offer(&[1, 2], 1);
        let mut bytes_by_object = HashMap::new();
        for (index, object) in offer.objects.iter_mut().enumerate() {
            let bytes = vec![0x70 + index as u8; 13 + index];
            *object = match *object {
                ObjectId::BlockBody(body) => {
                    ObjectId::BlockBody(BlockBodyObjectId::from_bytes(body.claim, &bytes).unwrap())
                }
                ObjectId::Terminal(terminal) => ObjectId::Terminal(
                    TerminalObjectId::from_bytes(terminal.claim, &bytes).unwrap(),
                ),
                _ => unreachable!(),
            };
            bytes_by_object.insert(*object, bytes);
        }
        let second_offer = offer.clone();
        let mut sync = SuffixSync::from_offer(first_peer, FailureDomain(1), offer).unwrap();
        sync.add_offer(second_peer, FailureDomain(2), second_offer)
            .unwrap();

        let request = sync
            .schedule(0)
            .into_iter()
            .find(|request| request.objects.len() == 2)
            .expect("two body claims are coalesced");
        let mut payloads = request
            .objects
            .iter()
            .map(|object| ObjectPayload {
                object: *object,
                bytes: Some(bytes_by_object[object].clone()),
            })
            .collect::<Vec<_>>();
        payloads[1].bytes.as_mut().unwrap()[0] ^= 1;
        assert_eq!(
            sync.accept_response(request.token, request.peer, payloads, None),
            Err(SuffixSyncError::ContentMismatch)
        );

        let replacements = sync.schedule(1);
        assert!(
            replacements
                .iter()
                .all(|candidate| candidate.peer != request.peer),
            "a content-invalid provider is quarantined across the whole suffix"
        );
        let replacement = replacements
            .into_iter()
            .find(|candidate| candidate.objects.len() == 2)
            .expect("every claim from the consumed request is schedulable again");
        assert_eq!(replacement.objects, request.objects);
    }

    /// Review I1: headers from two below the root of the v1.3 relation (the
    /// block before its activation) to its activation, with bodies, the
    /// tip's terminal, and the root block's terminal when `with_root`.
    fn crossing(with_root: bool) -> (ChainPoint, Vec<ValidatedHeader>, Vec<HeaderInventoryRecord>) {
        let activation = jetsam_chain::consensus::params::V1_3_ACTIVATION_HEIGHT
            .expect("both profiles arm v1.3");
        let mut base_header = genesis_header();
        base_header.height = activation - 3;
        let base = ChainPoint::new(base_header.height, block_id(&base_header));
        let mut parent = base_header;
        let mut headers = Vec::new();
        let mut records = Vec::new();
        for marker in [1u8, 2, 3] {
            let validated = child(parent, marker);
            parent = validated.header;
            let bytes = vec![marker; 9];
            records.push(HeaderInventoryRecord {
                header: validated.header,
                body: Some(
                    BlockBodyObjectId::from_bytes(
                        BlockBodyClaimId {
                            height: validated.header.height,
                            block_hash: validated.hash,
                        },
                        &bytes,
                    )
                    .unwrap(),
                ),
                terminal: None,
            });
            headers.push(validated);
        }
        let terminal_of = |header: &BlockHeader, byte: u8| {
            TerminalObjectId::from_bytes(
                TerminalClaimId {
                    height: header.height,
                    semantic_header_id: semantic_header_id(header),
                    proof_class: 0,
                },
                &[byte; 17],
            )
            .unwrap()
        };
        records[2].terminal = Some(terminal_of(&headers[2].header, 0xE2));
        if with_root {
            records[1].terminal = Some(terminal_of(&headers[1].header, 0xE1));
        }
        assert_eq!(headers[2].header.height, activation);
        assert_eq!(super::suffix_relation_root(base, &headers), Some(1));
        (base, headers, records)
    }

    /// Review I1: a suffix that starts below the root of its tip's relation
    /// is planned only with the root block's own terminal (the tip's proves
    /// only the blocks above the root), fetched like the tip's and handed to
    /// the committer apart from it; from the root on, the tip's alone.
    #[test]
    fn a_suffix_below_its_tip_relations_root_carries_the_roots_terminal() {
        let (base, headers, without_root) = crossing(false);
        assert_eq!(
            SuffixOffer::live(base, headers.clone(), &without_root).unwrap_err(),
            SuffixSyncError::MissingRelationRootTerminal
        );
        assert_eq!(
            SyncPlan::live_suffix(base, headers.clone(), 0).unwrap_err(),
            SyncPlanError::MissingRelationRootTerminal
        );
        // From the root itself, the tip's terminal alone (unchanged).
        assert!(SuffixOffer::live(headers[1].point(), headers[2..].to_vec(), &without_root[2..])
            .is_ok());

        let (base, headers, records) = crossing(true);
        let offer = SuffixOffer::live(base, headers.clone(), &records).unwrap();
        let root_claim = records[1].terminal.unwrap().claim;
        let tip_claim = records[2].terminal.unwrap().claim;
        assert_eq!(offer.plan().relation_root_terminal(), Some(root_claim));
        let required = offer.plan().required_objects();
        assert_eq!(
            &required[required.len() - 2..],
            &[ObjectClaimId::Terminal(root_claim), ObjectClaimId::Terminal(tip_claim)]
        );

        // The root's terminal from one provider, everything else from another.
        let (root_peer, other_peer) = (PeerId::random(), PeerId::random());
        let mut tip_only = records.clone();
        tip_only[1].terminal = None;
        let mut sync = SuffixSync::from_offer(
            other_peer,
            FailureDomain(1),
            SuffixOffer::live(base, headers.clone(), &records).unwrap(),
        )
        .unwrap();
        let mut root_only = headers
            .iter()
            .map(|header| HeaderInventoryRecord::header_only(header.header))
            .collect::<Vec<_>>();
        root_only[1].terminal = records[1].terminal;
        assert_eq!(
            sync.add_inventory(root_peer, FailureDomain(2), &headers, &root_only)
                .unwrap(),
            1
        );
        let bytes_of = |object: &ObjectId| match object {
            ObjectId::BlockBody(body) => vec![
                headers
                    .iter()
                    .position(|header| header.hash == body.claim.block_hash)
                    .unwrap() as u8
                    + 1;
                9
            ],
            ObjectId::Terminal(terminal) if terminal.claim == root_claim => vec![0xE1; 17],
            ObjectId::Terminal(_) => vec![0xE2; 17],
            _ => unreachable!(),
        };
        let mut rounds = 0;
        while !sync.is_complete() {
            rounds += 1;
            assert!(rounds < 8, "the plan never completes");
            for request in sync.schedule(rounds) {
                let payloads = request
                    .objects
                    .iter()
                    .map(|object| ObjectPayload {
                        object: *object,
                        bytes: Some(bytes_of(object)),
                    })
                    .collect();
                sync.accept_response(request.token, request.peer, payloads, None)
                    .unwrap();
            }
        }
        let fetched = sync.into_fetched().unwrap();
        assert_eq!(fetched.terminal_bytes, vec![0xE2; 17]);
        let (root_bytes, _) = fetched.relation_root_terminal.clone().unwrap();
        assert_eq!(root_bytes, vec![0xE1; 17]);
        assert_eq!(fetched.body_bytes.len(), 3);
        let _ = tip_only;
    }

    trait ObjectIdTestExt {
        fn into_block_body(self) -> Option<BlockBodyObjectId>;
        fn into_terminal(self) -> Option<TerminalObjectId>;
    }

    impl ObjectIdTestExt for ObjectId {
        fn into_block_body(self) -> Option<BlockBodyObjectId> {
            match self {
                ObjectId::BlockBody(body) => Some(body),
                _ => None,
            }
        }

        fn into_terminal(self) -> Option<TerminalObjectId> {
            match self {
                ObjectId::Terminal(terminal) => Some(terminal),
                _ => None,
            }
        }
    }
}
