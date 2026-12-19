// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Bounded branch graph for headers that already passed native validation.

use std::collections::{HashMap, HashSet};

use libp2p::PeerId;
use jetsam_chain::{
    add_work,
    block_header::{block_id, BlockHeader},
    block_work,
    consensus::fork_choice::{choose_chain_by_work, ChainChoice},
};
use jetsam_p2p::header_protocol::HeaderInventoryRecord;
use jetsam_p2p::object_protocol::BlockBodyObjectId;
use thiserror::Error;

use super::source_order;
use super::types::{ChainPoint, Hash32};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedHeader {
    pub header: BlockHeader,
    pub hash: Hash32,
    pub cumulative_work: Hash32,
}

impl ValidatedHeader {
    /// Construct only after the caller has run the complete native header
    /// checks for this exact ancestry.
    pub fn new_after_consensus_checks(header: BlockHeader, cumulative_work: Hash32) -> Self {
        Self {
            hash: block_id(&header),
            header,
            cumulative_work,
        }
    }

    pub const fn point(&self) -> ChainPoint {
        ChainPoint::new(self.header.height, self.hash)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderDagUpdate {
    Duplicate,
    Added,
    NewBest {
        previous: ChainPoint,
        best: ChainPoint,
    },
    /// The header, or its parent, was condemned by [`HeaderDag::invalidate`]:
    /// it is not retained and can never be selected.
    Invalid,
    /// The header, or its parent, was withheld ([`HeaderDag::withhold`]): it
    /// is retained but not selected until a body releases its branch.
    Withheld,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum HeaderDagError {
    #[error("header is at or below the finalized boundary")]
    BelowFinalized,
    #[error("validated header parent is unknown")]
    MissingParent,
    #[error("validated header height does not follow its parent")]
    BadHeight,
    #[error("validated header cumulative work does not extend its parent")]
    BadCumulativeWork,
    #[error("header hash already identifies different data")]
    HashCollision,
    #[error("header DAG reached its configured capacity")]
    Capacity,
    #[error("requested header is unknown")]
    UnknownHeader,
    #[error("requested base is not an ancestor of the target")]
    NotAncestor,
    #[error("new finalized point is not on the current best ancestry")]
    FinalizedOffBestChain,
    #[error("object inventory refers to an unknown or different header")]
    InventoryHeaderMismatch,
    #[error("object inventory provider capacity is exhausted")]
    InventoryProviderCapacity,
}

/// The DAG does not validate State or commit chain data. It only retains
/// already native-validated headers and performs deterministic work ordering.
pub struct HeaderDag {
    finalized: ChainPoint,
    finalized_work: Hash32,
    best: ChainPoint,
    best_work: Hash32,
    nodes: HashMap<Hash32, ValidatedHeader>,
    /// Headers whose block was proved invalid (a body refused by a native
    /// rule under a verified terminal), with every descendant seen since.
    invalid: HashSet<Hash32>,
    /// v1.7.4: headers whose exact plan was delivered none of their blocks in
    /// time (or bytes that are none of them), with every descendant seen
    /// since. Retained, never selected: a header is a promise of a block, and
    /// a branch nobody delivers must not pause mining again each time another
    /// peer relays it or its miner extends it. Only its blocks, delivered,
    /// bring it back ([`Self::release_withheld`]).
    withheld: HashSet<Hash32>,
    /// v1.7.4: the tips whose delivered branch released it, once each.
    released: HashSet<Hash32>,
    /// v1.7.4: the providers that delivered a block to this node: they keep
    /// their slots ([`Self::advertise_inventory`]).
    delivered: HashSet<PeerId>,
    /// v1.7.4: the connected providers this node dialed: they keep their
    /// slots too ([`Self::note_dialed`]).
    dialed: HashSet<PeerId>,
    /// Availability hints are deliberately subordinate to the validated DAG.
    /// They can select a byte source, never a branch or a cumulative-work view.
    inventories: HashMap<Hash32, HashMap<PeerId, HeaderInventoryRecord>>,
    max_nodes: usize,
}

impl HeaderDag {
    pub fn new(finalized: ChainPoint, finalized_work: Hash32, max_nodes: usize) -> Self {
        assert!(max_nodes > 0, "header DAG capacity must be non-zero");
        Self {
            finalized,
            finalized_work,
            best: finalized,
            best_work: finalized_work,
            nodes: HashMap::new(),
            invalid: HashSet::new(),
            withheld: HashSet::new(),
            released: HashSet::new(),
            delivered: HashSet::new(),
            dialed: HashSet::new(),
            inventories: HashMap::new(),
            max_nodes,
        }
    }

    /// Condemn the header `hash` — its block was proved invalid — and every
    /// descendant the DAG holds: they leave the DAG, are never re-admitted,
    /// and the best tip is chosen again by work among what remains (the
    /// finalized point at worst). Returns whether the best tip changed.
    pub fn invalidate(&mut self, hash: &Hash32) -> bool {
        if *hash == self.finalized.hash {
            // A finalized block was committed; nothing refuses it later.
            return false;
        }
        let condemned = self.remove_with_descendants(hash);
        self.invalid.extend(condemned);
        self.reselect_best()
    }

    /// Whether `hash` was condemned.
    pub fn is_invalid(&self, hash: &Hash32) -> bool {
        self.invalid.contains(hash)
    }

    /// Whether any provider still advertises the objects of `hash`.
    pub fn has_inventory(&self, hash: &Hash32) -> bool {
        self.inventories
            .get(hash)
            .is_some_and(|providers| !providers.is_empty())
    }

    /// Forget the header `hash` and its descendants without condemning them
    /// (M3.10): their objects were refused from every provider that offered
    /// them, so nothing can be fetched for them, and a tip nobody can supply
    /// must not hold the best-tip selection. Unlike [`Self::invalidate`] they
    /// may come back, announced again by a provider. Returns whether the best
    /// tip changed.
    pub fn forget(&mut self, hash: &Hash32) -> bool {
        if *hash == self.finalized.hash {
            return false;
        }
        self.remove_with_descendants(hash);
        self.reselect_best()
    }

    /// M3.10: a selected tip no provider advertises (an invalid header
    /// relayed by gossip, its objects held only by a peer this node never
    /// reaches) must not keep a tie of work against `supplied`, a header a
    /// provider does advertise: it is forgotten, not condemned, so the
    /// selection falls to what can be fetched instead of waiting for the next
    /// block. `applied` is the committed tip: its objects are held locally
    /// although no provider advertises them, so it is never forgotten.
    /// Returns whether the best tip changed.
    pub fn forget_unsupplied_tie(&mut self, supplied: &Hash32, applied: &Hash32) -> bool {
        let best = self.best.hash;
        if best == *supplied
            || best == *applied
            || self.has_inventory(&best)
            || !self.has_inventory(supplied)
            || !self
                .nodes
                .get(supplied)
                .is_some_and(|node| node.cumulative_work == self.best_work)
        {
            return false;
        }
        self.forget(&best)
    }

    /// M3.10: a body whose objects do not open its markers condemns only the
    /// source (a relay may have stripped them), so the header stays. Once the
    /// source is rejected and no provider advertises the block, the headers on
    /// the path to `target` that nobody supplies are forgotten, not condemned,
    /// so the selection falls back to what can be fetched instead of holding
    /// the node behind a block it cannot get. `applied` (the committed tip) is
    /// never forgotten. Returns whether the best tip changed.
    pub fn forget_unsupplied_branch(&mut self, target: &Hash32, applied: &Hash32) -> bool {
        // The path to `target`, read before anything is forgotten.
        let mut path = HashSet::new();
        let mut cursor = *target;
        while let Some(node) = self.nodes.get(&cursor) {
            path.insert(cursor);
            cursor = node.header.prev_block_hash;
        }
        let mut changed = false;
        loop {
            let best = self.best;
            if best.hash == *applied
                || best == self.finalized
                || self.has_inventory(&best.hash)
                || !path.contains(&best.hash)
            {
                return changed;
            }
            changed |= self.forget(&best.hash);
        }
    }

    /// v1.7.4: withhold `headers` (the headers of an exact plan that was
    /// delivered none of their blocks in time, or bytes that are none of
    /// them) and every descendant the DAG holds.
    /// They stay, so that a peer relaying them again or a miner extending
    /// them brings nothing new ([`Self::insert`] gives a child the same
    /// status), but no withheld header is selected: no exact plan is formed
    /// toward it and mining does not wait on it. Nothing proved them invalid,
    /// so their blocks bring them back ([`Self::release_withheld`]). The finalized
    /// point is never withheld. Returns whether the best tip changed.
    pub fn withhold(&mut self, headers: impl IntoIterator<Item = Hash32>) -> bool {
        let roots = headers
            .into_iter()
            .filter(|hash| *hash != self.finalized.hash)
            .collect();
        let withheld = self.with_descendants(roots);
        self.withheld.extend(withheld);
        self.reselect_best()
    }

    /// Whether `hash` is withheld ([`Self::withhold`]).
    pub fn is_withheld(&self, hash: &Hash32) -> bool {
        self.withheld.contains(hash)
    }

    /// v1.7.4: the withheld tip `hash`, every block of its branch delivered
    /// (the caller fetched them on probation), releases its branch: its
    /// withheld ancestors and its descendants are selectable again, and the
    /// branch is applied, its blocks checked in full. Once per tip: a tip
    /// released and withheld anew is not fetched on probation again
    /// ([`Self::withheld_path_from`]); a block extending it, a real one, is a
    /// new tip. Returns whether the branch was released.
    pub fn release_withheld(&mut self, hash: &Hash32) -> bool {
        if !self.withheld.contains(hash) || !self.released.insert(*hash) {
            return false;
        }
        let mut lifted = self.with_descendants(HashSet::from([*hash]));
        let mut cursor = *hash;
        while let Some(node) = self.nodes.get(&cursor) {
            cursor = node.header.prev_block_hash;
            if !self.withheld.contains(&cursor) {
                break;
            }
            lifted.insert(cursor);
        }
        for hash in &lifted {
            self.withheld.remove(hash);
        }
        self.reselect_best();
        true
    }

    /// v1.7.4: the heaviest withheld tip not released before, when it
    /// outweighs the selected one, and its path from the common ancestor with
    /// `committed`: what a plan on probation fetches, mining going on
    /// meanwhile, to learn whether its blocks exist. `None` when no such
    /// branch outweighs the selection.
    pub fn withheld_path_from(
        &self,
        committed: ChainPoint,
    ) -> Option<(ChainPoint, Vec<ValidatedHeader>)> {
        self.withheld_paths_from(committed).next()
    }

    /// v1.7.4: every withheld tip not released before that outweighs the
    /// selected one, heaviest first, each with its path
    /// ([`Self::withheld_path_from`]): a tip that cannot be fetched on
    /// probation (no provider of its terminal, say) does not keep a lighter
    /// one from being fetched. A tip here is a header that no other such
    /// header extends: a branch is fetched toward its tip or not at all.
    pub fn withheld_paths_from(
        &self,
        committed: ChainPoint,
    ) -> impl Iterator<Item = (ChainPoint, Vec<ValidatedHeader>)> + '_ {
        let candidates = self
            .nodes
            .values()
            .filter(|node| {
                self.withheld.contains(&node.hash)
                    && !self.released.contains(&node.hash)
                    && matches!(
                        choose_chain_by_work(
                            &node.cumulative_work,
                            &node.hash,
                            &self.best_work,
                            &self.best.hash
                        ),
                        ChainChoice::A
                    )
            })
            .collect::<Vec<_>>();
        let extended = candidates
            .iter()
            .map(|node| node.header.prev_block_hash)
            .collect::<HashSet<_>>();
        let mut tips = candidates
            .into_iter()
            .filter(|node| !extended.contains(&node.hash))
            .collect::<Vec<_>>();
        tips.sort_by(|a, b| {
            match choose_chain_by_work(&a.cumulative_work, &a.hash, &b.cumulative_work, &b.hash) {
                ChainChoice::A => std::cmp::Ordering::Less,
                ChainChoice::B => std::cmp::Ordering::Greater,
                ChainChoice::Equal => std::cmp::Ordering::Equal,
            }
        });
        tips.into_iter().filter_map(move |node| {
            let ancestor = self.common_ancestor(committed, node.point()).ok()?;
            let path = self.path_from(ancestor, node.point()).ok()?;
            Some((ancestor, path))
        })
    }

    /// `roots` and every descendant of them the DAG holds.
    fn with_descendants(&self, mut roots: HashSet<Hash32>) -> HashSet<Hash32> {
        loop {
            let descendants: Vec<Hash32> = self
                .nodes
                .values()
                .filter(|node| {
                    !roots.contains(&node.hash) && roots.contains(&node.header.prev_block_hash)
                })
                .map(|node| node.hash)
                .collect();
            if descendants.is_empty() {
                return roots;
            }
            roots.extend(descendants);
        }
    }

    /// Remove `hash` and every descendant the DAG holds; returns them.
    fn remove_with_descendants(&mut self, hash: &Hash32) -> HashSet<Hash32> {
        let removed = self.with_descendants(HashSet::from([*hash]));
        for hash in &removed {
            self.nodes.remove(hash);
            self.inventories.remove(hash);
        }
        removed
    }

    /// Choose the best tip again, by work, among what the DAG holds (the
    /// finalized point at worst). Returns whether it changed.
    fn reselect_best(&mut self) -> bool {
        let previous = self.best;
        let (mut best, mut best_work) = (self.finalized, self.finalized_work);
        for node in self
            .nodes
            .values()
            .filter(|node| !self.withheld.contains(&node.hash))
        {
            if matches!(
                choose_chain_by_work(&node.cumulative_work, &node.hash, &best_work, &best.hash),
                ChainChoice::A
            ) {
                best = node.point();
                best_work = node.cumulative_work;
            }
        }
        self.best = best;
        self.best_work = best_work;
        self.best != previous
    }

    pub const fn finalized(&self) -> ChainPoint {
        self.finalized
    }

    pub const fn finalized_work(&self) -> Hash32 {
        self.finalized_work
    }

    pub const fn best_tip(&self) -> ChainPoint {
        self.best
    }

    pub const fn best_work(&self) -> Hash32 {
        self.best_work
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, hash: &Hash32) -> Option<&ValidatedHeader> {
        self.nodes.get(hash)
    }

    /// v1.7.4: `peer` delivered a block to this node: it keeps its provider
    /// slots ([`Self::advertise_inventory`]).
    pub fn note_delivered(&mut self, peer: PeerId) {
        self.delivered.insert(peer);
    }

    /// v1.7.4: whether this node dialed `peer` (`locally_selected`), noted
    /// as it connects, cleared as it disconnects. A provider it dialed keeps
    /// its slots ([`Self::advertise_inventory`]): identities that connect to
    /// this node cost nothing, a peer it chose does.
    pub fn note_dialed(&mut self, peer: PeerId, dialed: bool) {
        if dialed {
            self.dialed.insert(peer);
        } else {
            self.dialed.remove(&peer);
        }
    }

    /// v1.7.4: become `rebuilt` (the DAG rebuilt from the store), still
    /// knowing the peers this node dialed ([`Self::note_dialed`]) and the
    /// ones that delivered a block to it ([`Self::note_delivered`]): the
    /// connections, and what the peers did, outlive the rebuild.
    pub fn replace_keeping_peers(&mut self, rebuilt: HeaderDag) {
        let dialed = std::mem::take(&mut self.dialed);
        let delivered = std::mem::take(&mut self.delivered);
        *self = rebuilt;
        self.dialed = dialed;
        self.delivered = delivered;
    }

    /// Whether `provider` keeps its slots: it delivered a block to this node
    /// or this node dialed it.
    fn keeps_its_slots(&self, provider: &PeerId) -> bool {
        self.delivered.contains(provider) || self.dialed.contains(provider)
    }

    /// Attach exact-object availability to headers which already passed the
    /// native consensus path. A peer can never introduce a header through this
    /// API and at most a bounded provider set is retained per header. v1.7.4:
    /// the slots of a header are not kept by whoever came first. Full, they
    /// take a new provider in place of one that never delivered a block to
    /// this node ([`Self::note_delivered`]) and that it did not dial
    /// ([`Self::note_dialed`]), drawn under the process key
    /// ([`source_order::draw`]): identities that never deliver cannot hold
    /// them against the peers that announce the header after them, nor take
    /// them from a peer this node dialed.
    pub fn advertise_inventory(
        &mut self,
        peer: PeerId,
        records: &[HeaderInventoryRecord],
    ) -> Result<usize, HeaderDagError> {
        const MAX_PROVIDERS_PER_HEADER: usize = 16;
        for record in records {
            let hash = block_id(&record.header);
            let Some(header) = self.nodes.get(&hash) else {
                return Err(HeaderDagError::InventoryHeaderMismatch);
            };
            if header.header != record.header {
                return Err(HeaderDagError::InventoryHeaderMismatch);
            }
            if self.inventories.get(&hash).is_some_and(|providers| {
                !providers.contains_key(&peer)
                    && providers.len() >= MAX_PROVIDERS_PER_HEADER
                    && providers.keys().all(|provider| self.keeps_its_slots(provider))
            }) {
                return Err(HeaderDagError::InventoryProviderCapacity);
            }
        }
        let mut inserted = 0usize;
        for record in records {
            let hash = block_id(&record.header);
            let providers = self.inventories.entry(hash).or_default();
            if !providers.contains_key(&peer) && providers.len() >= MAX_PROVIDERS_PER_HEADER {
                let replaced = providers
                    .keys()
                    .filter(|provider| {
                        !self.delivered.contains(provider) && !self.dialed.contains(provider)
                    })
                    .min_by_key(|provider| source_order::draw(&peer, provider))
                    .copied();
                if let Some(replaced) = replaced {
                    providers.remove(&replaced);
                }
            }
            if providers.insert(peer, *record) != Some(*record) {
                inserted = inserted.saturating_add(1);
            }
        }
        Ok(inserted)
    }

    /// Return one path-shaped inventory for a specific source. Missing
    /// objects stay explicit; callers may merge several peer views without
    /// pretending that any one peer owns the complete path.
    pub fn inventory_for_provider(
        &self,
        peer: PeerId,
        headers: &[ValidatedHeader],
    ) -> Vec<HeaderInventoryRecord> {
        headers
            .iter()
            .map(|header| {
                self.inventories
                    .get(&header.hash)
                    .and_then(|providers| providers.get(&peer))
                    .copied()
                    .unwrap_or_else(|| HeaderInventoryRecord::header_only(header.header))
            })
            .collect()
    }

    pub fn inventory_providers(&self, headers: &[ValidatedHeader]) -> Vec<PeerId> {
        let mut providers = headers
            .iter()
            .filter_map(|header| self.inventories.get(&header.hash))
            .flat_map(HashMap::keys)
            .copied()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        providers.sort_by_key(|peer| peer.to_bytes());
        providers
    }

    /// Choose a provider for the exact terminal at one selected tip. The
    /// preferred peer wins only when it advertised that same validated tip.
    pub fn terminal_provider(
        &self,
        target: ChainPoint,
        preferred: Option<PeerId>,
    ) -> Option<(PeerId, jetsam_p2p::object_protocol::TerminalObjectId)> {
        let providers = self.inventories.get(&target.hash)?;
        let terminal = |peer: PeerId| {
            providers
                .get(&peer)
                .and_then(|record| record.terminal)
                .filter(|terminal| {
                    terminal.claim.height == target.height
                        && self.nodes.get(&target.hash).is_some_and(|header| {
                            terminal.claim.semantic_header_id
                                == jetsam_chain::block_header::semantic_header_id(&header.header)
                        })
                })
                .map(|terminal| (peer, terminal))
        };
        if let Some(preferred) = preferred.and_then(terminal) {
            return Some(preferred);
        }
        // v1.7.4: by rank, never by peer id ([`source_order`]).
        let mut peers = providers.keys().copied().collect::<Vec<_>>();
        peers.sort_by_key(source_order::rank);
        peers.into_iter().find_map(terminal)
    }

    /// The providers whose inventory for the block of `body` advertises
    /// exactly that body (these bytes), in a fixed order.
    pub fn providers_of_body(&self, body: &BlockBodyObjectId) -> Vec<PeerId> {
        let mut peers = self
            .inventories
            .get(&body.claim.block_hash)
            .map(|providers| {
                providers
                    .iter()
                    .filter(|(_, record)| record.body.as_ref() == Some(body))
                    .map(|(peer, _)| *peer)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        peers.sort_by_key(|peer| peer.to_bytes());
        peers
    }

    /// Whether a provider advertises, for the block of `body`, a body other
    /// than `body`: an inventory record without a body offers none.
    pub fn offers_other_body(&self, body: &BlockBodyObjectId) -> bool {
        self.inventories
            .get(&body.claim.block_hash)
            .is_some_and(|providers| {
                providers
                    .values()
                    .any(|record| record.body.is_some_and(|offered| offered != *body))
            })
    }

    /// v1.7.4: `peer` was quarantined: its inventory goes
    /// ([`Self::remove_inventory_provider`]), and with it the slots it kept
    /// for having delivered a block ([`Self::note_delivered`]): one block
    /// relayed once does not let a provider hold slots it never serves.
    pub fn drop_provider(&mut self, peer: PeerId) {
        self.delivered.remove(&peer);
        self.remove_inventory_provider(peer);
    }

    /// v1.7.4 (N-08): `peer` disconnected: its inventory goes, and its dialed
    /// mark with it ([`Self::note_dialed`]: a reconnection notes it again).
    /// The event loop calls this on every disconnection.
    pub fn peer_disconnected(&mut self, peer: PeerId) {
        self.remove_inventory_provider(peer);
        self.dialed.remove(&peer);
    }

    pub fn remove_inventory_provider(&mut self, peer: PeerId) {
        self.inventories.retain(|_, providers| {
            providers.remove(&peer);
            !providers.is_empty()
        });
    }

    pub fn cumulative_work(&self, point: ChainPoint) -> Result<Hash32, HeaderDagError> {
        if point == self.finalized {
            return Ok(self.finalized_work);
        }
        let header = self
            .nodes
            .get(&point.hash)
            .ok_or(HeaderDagError::UnknownHeader)?;
        if header.header.height != point.height {
            return Err(HeaderDagError::UnknownHeader);
        }
        Ok(header.cumulative_work)
    }

    pub fn insert(
        &mut self,
        candidate: ValidatedHeader,
    ) -> Result<HeaderDagUpdate, HeaderDagError> {
        if candidate.header.height <= self.finalized.height {
            return Err(HeaderDagError::BelowFinalized);
        }
        if self.invalid.contains(&candidate.hash) {
            return Ok(HeaderDagUpdate::Invalid);
        }
        if self.invalid.contains(&candidate.header.prev_block_hash) {
            self.invalid.insert(candidate.hash);
            return Ok(HeaderDagUpdate::Invalid);
        }
        if let Some(existing) = self.nodes.get(&candidate.hash) {
            return if existing == &candidate {
                Ok(HeaderDagUpdate::Duplicate)
            } else {
                Err(HeaderDagError::HashCollision)
            };
        }
        // A withheld header comes back withheld, and a child inherits it:
        // the extension of a branch nobody delivers promises no more.
        let withheld = self.withheld.contains(&candidate.hash)
            || self.withheld.contains(&candidate.header.prev_block_hash);

        let (parent, parent_work) = if candidate.header.prev_block_hash == self.finalized.hash {
            (self.finalized, self.finalized_work)
        } else {
            let parent = self
                .nodes
                .get(&candidate.header.prev_block_hash)
                .ok_or(HeaderDagError::MissingParent)?;
            (parent.point(), parent.cumulative_work)
        };
        if candidate.header.height != parent.height.saturating_add(1) {
            return Err(HeaderDagError::BadHeight);
        }
        if candidate.cumulative_work
            != add_work(
                &parent_work,
                &block_work(&candidate.header.difficulty_target),
            )
        {
            return Err(HeaderDagError::BadCumulativeWork);
        }
        if self.nodes.len() >= self.max_nodes && !self.evict_unprotected_leaf(parent)? {
            return Err(HeaderDagError::Capacity);
        }

        let previous = self.best;
        let candidate_point = candidate.point();
        let candidate_work = candidate.cumulative_work;
        self.nodes.insert(candidate.hash, candidate);
        if withheld {
            self.withheld.insert(candidate.hash);
            return Ok(HeaderDagUpdate::Withheld);
        }
        if matches!(
            choose_chain_by_work(
                &candidate_work,
                &candidate_point.hash,
                &self.best_work,
                &self.best.hash,
            ),
            ChainChoice::A
        ) {
            self.best = candidate_point;
            self.best_work = candidate_work;
            Ok(HeaderDagUpdate::NewBest {
                previous,
                best: self.best,
            })
        } else {
            Ok(HeaderDagUpdate::Added)
        }
    }

    /// Make room without breaking either the selected ancestry or the branch
    /// extended by the incoming header. A bounded DAG must not become
    /// permanently unusable after many valid losing siblings arrive.
    fn evict_unprotected_leaf(
        &mut self,
        candidate_parent: ChainPoint,
    ) -> Result<bool, HeaderDagError> {
        let mut protected = HashSet::new();
        self.collect_ancestry_hashes(self.best, &mut protected)?;
        self.collect_ancestry_hashes(candidate_parent, &mut protected)?;

        let parent_hashes = self
            .nodes
            .values()
            .map(|node| node.header.prev_block_hash)
            .collect::<HashSet<_>>();
        let mut eviction: Option<ValidatedHeader> = None;
        for node in
            self.nodes.values().copied().filter(|node| {
                !protected.contains(&node.hash) && !parent_hashes.contains(&node.hash)
            })
        {
            if eviction.is_none_or(|current| {
                matches!(
                    choose_chain_by_work(
                        &node.cumulative_work,
                        &node.hash,
                        &current.cumulative_work,
                        &current.hash,
                    ),
                    ChainChoice::B
                )
            }) {
                eviction = Some(node);
            }
        }

        let Some(eviction) = eviction else {
            return Ok(false);
        };
        self.nodes.remove(&eviction.hash);
        self.inventories.remove(&eviction.hash);
        Ok(true)
    }

    fn collect_ancestry_hashes(
        &self,
        mut point: ChainPoint,
        hashes: &mut HashSet<Hash32>,
    ) -> Result<(), HeaderDagError> {
        while point != self.finalized {
            hashes.insert(point.hash);
            point = self.parent(point)?;
        }
        Ok(())
    }

    pub fn path_from(
        &self,
        base: ChainPoint,
        target: ChainPoint,
    ) -> Result<Vec<ValidatedHeader>, HeaderDagError> {
        if base == target {
            return Ok(Vec::new());
        }
        let mut cursor = target;
        let mut reversed = Vec::new();
        while cursor != base {
            if cursor.height <= base.height {
                return Err(HeaderDagError::NotAncestor);
            }
            let node = self
                .nodes
                .get(&cursor.hash)
                .ok_or(HeaderDagError::UnknownHeader)?;
            reversed.push(*node);
            cursor = ChainPoint::new(
                node.header.height.saturating_sub(1),
                node.header.prev_block_hash,
            );
        }
        reversed.reverse();
        Ok(reversed)
    }

    /// Freeze the exact winning ancestry relative to the currently committed
    /// chain point. This is the only path a data-plane planner may turn into a
    /// live/reorg suffix.
    pub fn selected_path_from(
        &self,
        committed: ChainPoint,
    ) -> Result<(ChainPoint, Vec<ValidatedHeader>), HeaderDagError> {
        let ancestor = self.common_ancestor(committed, self.best)?;
        let path = self.path_from(ancestor, self.best)?;
        Ok((ancestor, path))
    }

    pub fn common_ancestor(
        &self,
        left: ChainPoint,
        right: ChainPoint,
    ) -> Result<ChainPoint, HeaderDagError> {
        let mut left = left;
        let mut right = right;
        while left.height > right.height {
            left = self.parent(left)?;
        }
        while right.height > left.height {
            right = self.parent(right)?;
        }
        while left != right {
            if left.height <= self.finalized.height || right.height <= self.finalized.height {
                return Err(HeaderDagError::NotAncestor);
            }
            left = self.parent(left)?;
            right = self.parent(right)?;
        }
        Ok(left)
    }

    pub fn is_ancestor(
        &self,
        ancestor: ChainPoint,
        descendant: ChainPoint,
    ) -> Result<bool, HeaderDagError> {
        if ancestor.height > descendant.height {
            return Ok(false);
        }
        let mut cursor = descendant;
        while cursor.height > ancestor.height {
            cursor = self.parent(cursor)?;
        }
        Ok(cursor == ancestor)
    }

    /// Return the exact point at `height` on `descendant`'s validated
    /// ancestry. Data-plane manifests may use this only after HeaderDAG has
    /// selected `descendant`; a peer-provided height/hash pair is never fork
    /// choice authority by itself.
    pub fn point_at_height(
        &self,
        descendant: ChainPoint,
        height: u64,
    ) -> Result<ChainPoint, HeaderDagError> {
        if height < self.finalized.height || height > descendant.height {
            return Err(HeaderDagError::NotAncestor);
        }
        let mut cursor = descendant;
        while cursor.height > height {
            cursor = self.parent(cursor)?;
        }
        Ok(cursor)
    }

    pub fn advance_finalized(
        &mut self,
        finalized: ChainPoint,
        finalized_work: Hash32,
    ) -> Result<(), HeaderDagError> {
        if finalized == self.finalized {
            self.finalized_work = finalized_work;
            return Ok(());
        }
        if !self.is_ancestor(finalized, self.best)? {
            return Err(HeaderDagError::FinalizedOffBestChain);
        }

        let mut keep = HashSet::new();
        for point in self
            .nodes
            .values()
            .map(ValidatedHeader::point)
            .filter(|point| point.height > finalized.height)
        {
            if self.is_ancestor(finalized, point).unwrap_or(false) {
                keep.insert(point.hash);
            }
        }
        self.nodes.retain(|hash, _| keep.contains(hash));
        self.inventories.retain(|hash, _| keep.contains(hash));
        self.finalized = finalized;
        self.finalized_work = finalized_work;
        if self.best.height <= finalized.height {
            self.best = finalized;
            self.best_work = finalized_work;
        }
        Ok(())
    }

    fn parent(&self, point: ChainPoint) -> Result<ChainPoint, HeaderDagError> {
        if point == self.finalized {
            return Err(HeaderDagError::NotAncestor);
        }
        let node = self
            .nodes
            .get(&point.hash)
            .ok_or(HeaderDagError::UnknownHeader)?;
        let parent = ChainPoint::new(
            node.header.height.saturating_sub(1),
            node.header.prev_block_hash,
        );
        if parent.height < self.finalized.height {
            return Err(HeaderDagError::NotAncestor);
        }
        if parent.height == self.finalized.height && parent != self.finalized {
            return Err(HeaderDagError::NotAncestor);
        }
        Ok(parent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jetsam_chain::consensus::genesis_header;
    use jetsam_p2p::{
        header_protocol::HeaderInventoryRecord,
        object_protocol::{BlockBodyClaimId, BlockBodyObjectId, TerminalClaimId, TerminalObjectId},
    };

    fn child(parent: BlockHeader, parent_work: Hash32, nonce: u128) -> ValidatedHeader {
        let mut header = parent;
        header.prev_block_hash = block_id(&parent);
        header.height = parent.height + 1;
        header.timestamp += 1;
        header.nonce = nonce;
        let cumulative_work = add_work(&parent_work, &block_work(&header.difficulty_target));
        ValidatedHeader::new_after_consensus_checks(header, cumulative_work)
    }

    fn inventory(header: ValidatedHeader, marker: u8, terminal: bool) -> HeaderInventoryRecord {
        HeaderInventoryRecord {
            header: header.header,
            body: Some(BlockBodyObjectId {
                claim: BlockBodyClaimId {
                    height: header.header.height,
                    block_hash: header.hash,
                },
                byte_digest: [marker; 32],
                encoded_len: 1,
            }),
            terminal: terminal.then_some(TerminalObjectId {
                claim: TerminalClaimId {
                    height: header.header.height,
                    semantic_header_id: jetsam_chain::block_header::semantic_header_id(
                        &header.header,
                    ),
                    proof_class: 0,
                },
                byte_digest: [marker.wrapping_add(1); 32],
                encoded_len: 2,
            }),
        }
    }

    /// M3.10: a block whose terminal verified but whose body a native rule
    /// refused leaves the DAG with its descendants, is never re-admitted
    /// (nor is any child of it), and the best tip falls back to the best
    /// remaining branch — so the honest chain is selected again without a
    /// restart, and its next block is not a tie against the condemned one.
    #[test]
    fn a_condemned_header_and_its_descendants_leave_the_dag_for_good() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let honest_1 = child(genesis, [1; 32], 1);
        dag.insert(honest_1).unwrap();
        // The bad block 2 and a child on top of it: the best branch.
        let bad_2 = child(honest_1.header, honest_1.cumulative_work, 2);
        let bad_3 = child(bad_2.header, bad_2.cumulative_work, 3);
        dag.insert(bad_2).unwrap();
        dag.insert(bad_3).unwrap();
        assert_eq!(dag.best_tip(), bad_3.point());

        assert!(dag.invalidate(&bad_2.hash));
        assert_eq!(dag.best_tip(), honest_1.point());
        assert_eq!(dag.best_work(), honest_1.cumulative_work);
        assert!(dag.get(&bad_2.hash).is_none() && dag.get(&bad_3.hash).is_none());
        assert!(dag.is_invalid(&bad_2.hash) && dag.is_invalid(&bad_3.hash));
        // Announced again, or extended: never re-admitted, never selected.
        assert_eq!(dag.insert(bad_2), Ok(HeaderDagUpdate::Invalid));
        assert_eq!(dag.insert(bad_3), Ok(HeaderDagUpdate::Invalid));
        let bad_4 = child(bad_3.header, bad_3.cumulative_work, 4);
        assert_eq!(dag.insert(bad_4), Ok(HeaderDagUpdate::Invalid));
        assert!(dag.is_invalid(&bad_4.hash));
        assert_eq!(dag.best_tip(), honest_1.point());
        // The honest block 2 is selected as soon as it arrives.
        let honest_2 = child(honest_1.header, honest_1.cumulative_work, 5);
        assert!(matches!(
            dag.insert(honest_2).unwrap(),
            HeaderDagUpdate::NewBest { best, .. } if best == honest_2.point()
        ));
        // Condemning a branch that is not selected keeps the tip.
        let side = child(honest_1.header, honest_1.cumulative_work, 6);
        dag.insert(side).unwrap();
        let tip = dag.best_tip();
        let other = if tip == side.point() { honest_2.hash } else { side.hash };
        assert!(!dag.invalidate(&other));
        assert_eq!(dag.best_tip(), tip);
        // Condemning the root of everything falls back to the finalized point.
        assert!(dag.invalidate(&honest_1.hash));
        assert_eq!(dag.best_tip(), finalized);
        assert!(dag.is_empty());
    }

    /// M3.10: a selected tip whose objects every provider failed to supply
    /// is forgotten (with its descendants): the best tip falls back to what
    /// can be fetched, and the header may be admitted again later.
    #[test]
    fn an_unprovidable_tip_is_forgotten_but_not_condemned() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let honest = child(genesis, [1; 32], 1);
        dag.insert(honest).unwrap();
        let withheld = child(honest.header, honest.cumulative_work, 2);
        let above = child(withheld.header, withheld.cumulative_work, 3);
        dag.insert(withheld).unwrap();
        dag.insert(above).unwrap();
        let liar = PeerId::random();
        dag.advertise_inventory(liar, &[inventory(withheld, 1, true)]).unwrap();
        assert!(dag.has_inventory(&withheld.hash));
        assert!(!dag.has_inventory(&above.hash));
        dag.remove_inventory_provider(liar);
        assert!(!dag.has_inventory(&withheld.hash));

        assert!(dag.forget(&withheld.hash));
        assert_eq!(dag.best_tip(), honest.point());
        assert!(dag.get(&withheld.hash).is_none() && dag.get(&above.hash).is_none());
        assert!(!dag.is_invalid(&withheld.hash), "forgotten, not condemned");
        assert!(matches!(
            dag.insert(withheld).unwrap(),
            HeaderDagUpdate::NewBest { best, .. } if best == withheld.point()
        ));
    }

    /// M3.10 replay (mutation 5): a node not connected to the attacker gets
    /// the invalid header by gossip, without objects. It wins the hash
    /// tie-break against the honest block at the same height, which peers do
    /// supply: the unsupplied tip is forgotten as soon as the supplied one is
    /// advertised, so the node does not wait for the next block.
    #[test]
    fn an_unsupplied_tip_loses_a_tie_to_a_supplied_header() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let honest_1 = child(genesis, [1; 32], 1);
        dag.insert(honest_1).unwrap();
        let left = child(honest_1.header, honest_1.cumulative_work, 2);
        let right = child(honest_1.header, honest_1.cumulative_work, 3);
        dag.insert(left).unwrap();
        dag.insert(right).unwrap();
        let (unsupplied, supplied) = if dag.best_tip() == left.point() {
            (left, right)
        } else {
            (right, left)
        };
        assert_eq!(dag.best_tip(), unsupplied.point());
        assert_eq!(unsupplied.cumulative_work, supplied.cumulative_work);

        // Nothing to yield to while the competitor is not supplied either.
        assert!(!dag.forget_unsupplied_tie(&supplied.hash, &honest_1.hash));
        assert_eq!(dag.best_tip(), unsupplied.point());

        dag.advertise_inventory(PeerId::random(), &[inventory(supplied, 1, true)])
            .unwrap();
        assert!(dag.forget_unsupplied_tie(&supplied.hash, &honest_1.hash));
        assert_eq!(dag.best_tip(), supplied.point());
        assert!(dag.get(&unsupplied.hash).is_none());
        assert!(!dag.is_invalid(&unsupplied.hash), "forgotten, not condemned");

        // Once supplied, it wins its tie by hash again and keeps it.
        dag.insert(unsupplied).unwrap();
        assert_eq!(dag.best_tip(), unsupplied.point());
        dag.advertise_inventory(PeerId::random(), &[inventory(unsupplied, 2, true)])
            .unwrap();
        assert!(!dag.forget_unsupplied_tie(&supplied.hash, &honest_1.hash));
        assert_eq!(dag.best_tip(), unsupplied.point());

        // More work is no tie: an unsupplied stronger tip is waited for.
        let above = child(supplied.header, supplied.cumulative_work, 4);
        dag.insert(above).unwrap();
        assert_eq!(dag.best_tip(), above.point());
        assert!(!dag.forget_unsupplied_tie(&supplied.hash, &honest_1.hash));
        assert_eq!(dag.best_tip(), above.point());
    }

    /// The applied canonical tip has no provider in the DAG (it was inserted
    /// from the store, not advertised), yet its objects are ours: a peer
    /// relaying a same-work sibling with inventory must not make it forgotten,
    /// or the committed tip leaves the DAG and the selected ancestry from it
    /// can no longer be frozen.
    #[test]
    fn the_applied_tip_is_never_forgotten_for_a_supplied_tie() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let honest_1 = child(genesis, [1; 32], 1);
        dag.insert(honest_1).unwrap();
        let left = child(honest_1.header, honest_1.cumulative_work, 2);
        let right = child(honest_1.header, honest_1.cumulative_work, 3);
        dag.insert(left).unwrap();
        dag.insert(right).unwrap();
        let (applied, sibling) = if dag.best_tip() == left.point() {
            (left, right)
        } else {
            (right, left)
        };
        assert_eq!(dag.best_tip(), applied.point());
        dag.advertise_inventory(PeerId::random(), &[inventory(sibling, 1, true)])
            .unwrap();

        assert!(!dag.forget_unsupplied_tie(&sibling.hash, &applied.hash));
        assert_eq!(dag.best_tip(), applied.point());
        assert!(dag.selected_path_from(applied.point()).is_ok());
    }

    /// M3.10 (marker without object): a header whose body keeps failing with
    /// `ObjectsDoNotMatchMarkers` is not condemnable, so it stays in the DAG
    /// once its only provider is rejected. It must not hold the selection:
    /// the unsupplied block and its unsupplied parent on the failed path are
    /// forgotten, the committed tip and a supplied header are not.
    #[test]
    fn an_unsupplied_branch_after_a_body_fault_is_forgotten_not_condemned() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let applied = child(genesis, [1; 32], 1);
        let stripped_1 = child(applied.header, applied.cumulative_work, 2);
        let stripped_2 = child(stripped_1.header, stripped_1.cumulative_work, 3);
        for header in [applied, stripped_1, stripped_2] {
            dag.insert(header).unwrap();
        }
        let attacker = PeerId::random();
        dag.advertise_inventory(attacker, &[inventory(stripped_1, 1, true), inventory(stripped_2, 2, true)])
            .unwrap();
        assert_eq!(dag.best_tip(), stripped_2.point());
        dag.remove_inventory_provider(attacker);

        assert!(dag.forget_unsupplied_branch(&stripped_2.hash, &applied.hash));
        assert_eq!(dag.best_tip(), applied.point());
        assert!(dag.get(&stripped_1.hash).is_none() && dag.get(&stripped_2.hash).is_none());
        assert!(!dag.is_invalid(&stripped_1.hash) && !dag.is_invalid(&stripped_2.hash));

        // A provider still advertising the target keeps it: nothing forgotten.
        dag.insert(stripped_1).unwrap();
        dag.insert(stripped_2).unwrap();
        dag.advertise_inventory(PeerId::random(), &[inventory(stripped_2, 2, true)]).unwrap();
        assert!(!dag.forget_unsupplied_branch(&stripped_2.hash, &applied.hash));
        assert_eq!(dag.best_tip(), stripped_2.point());
    }

    /// v1.7.4: a withheld branch is kept but never selected; relayed again,
    /// extended, or evicted and relayed, it comes back withheld, while a
    /// lighter honest block is selected; its tip, delivered, releases it
    /// whole, once per tip, and a released tip is not fetched again.
    #[test]
    fn a_withheld_branch_is_kept_unselected_until_a_body_releases_it_once() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let honest_1 = child(genesis, [1; 32], 1);
        dag.insert(honest_1).unwrap();
        let held_2 = child(honest_1.header, honest_1.cumulative_work, 2);
        let held_3 = child(held_2.header, held_2.cumulative_work, 3);
        dag.insert(held_2).unwrap();
        dag.insert(held_3).unwrap();
        assert_eq!(dag.best_tip(), held_3.point());

        // Withholding the root withholds what the DAG holds above it.
        assert!(dag.withhold([held_2.hash]));
        assert_eq!(dag.best_tip(), honest_1.point());
        assert!(dag.is_withheld(&held_2.hash) && dag.is_withheld(&held_3.hash));
        assert!(dag.get(&held_3.hash).is_some(), "kept");
        assert!(!dag.is_invalid(&held_2.hash), "nothing proved it invalid");
        assert_eq!(
            dag.withheld_path_from(honest_1.point()),
            Some((honest_1.point(), vec![held_2, held_3]))
        );
        assert_eq!(dag.insert(held_3), Ok(HeaderDagUpdate::Duplicate));
        let held_4 = child(held_3.header, held_3.cumulative_work, 4);
        assert_eq!(dag.insert(held_4), Ok(HeaderDagUpdate::Withheld));
        assert!(dag.is_withheld(&held_4.hash));
        dag.forget(&held_4.hash);
        assert!(dag.get(&held_4.hash).is_none());
        assert_eq!(dag.insert(held_4), Ok(HeaderDagUpdate::Withheld));
        assert_eq!(dag.best_tip(), honest_1.point());
        // Evicted from its root, whose parent is not withheld, and relayed
        // again: the branch comes back withheld all the same.
        dag.forget(&held_2.hash);
        assert!(dag.get(&held_2.hash).is_none() && dag.get(&held_4.hash).is_none());
        for header in [held_2, held_3, held_4] {
            assert_eq!(dag.insert(header), Ok(HeaderDagUpdate::Withheld));
        }
        assert_eq!(dag.best_tip(), honest_1.point());

        // The honest chain goes on under the heavier withheld branch.
        let honest_2 = child(honest_1.header, honest_1.cumulative_work, 5);
        assert!(matches!(
            dag.insert(honest_2).unwrap(),
            HeaderDagUpdate::NewBest { best, .. } if best == honest_2.point()
        ));
        assert_eq!(
            dag.withheld_path_from(honest_2.point()),
            Some((honest_1.point(), vec![held_2, held_3, held_4]))
        );

        // A tip in the middle releases its ancestor and descendant.
        assert!(dag.release_withheld(&held_3.hash));
        for header in [held_2, held_3, held_4] {
            assert!(!dag.is_withheld(&header.hash));
        }
        assert_eq!(dag.best_tip(), held_4.point());
        assert_eq!(dag.withheld_path_from(honest_2.point()), None);

        // Withheld again: the same tip releases nothing, another one does;
        // a released tip is not fetched on probation again.
        assert!(dag.withhold([held_2.hash, held_3.hash, held_4.hash]));
        assert_eq!(dag.best_tip(), honest_2.point());
        assert!(!dag.release_withheld(&held_3.hash));
        assert!(dag.is_withheld(&held_2.hash));
        assert_eq!(dag.best_tip(), honest_2.point());
        assert_eq!(
            dag.withheld_path_from(honest_2.point()),
            Some((honest_1.point(), vec![held_2, held_3, held_4]))
        );
        assert!(dag.release_withheld(&held_4.hash));
        assert_eq!(dag.best_tip(), held_4.point());

        // Only a withheld header is released; a lighter withheld branch is
        // nothing to fetch; the finalized point is never withheld.
        assert!(!dag.release_withheld(&honest_2.hash));
        assert!(!dag.withhold([honest_2.hash]));
        assert!(dag.is_withheld(&honest_2.hash));
        assert_eq!(dag.withheld_path_from(held_4.point()), None);
        dag.withhold([finalized.hash]);
        assert!(!dag.is_withheld(&finalized.hash));

        // Both tips released once: withheld anew, neither is fetched again.
        dag.withhold([held_3.hash]);
        assert!(dag.is_withheld(&held_4.hash));
        assert!(dag
            .withheld_path_from(honest_2.point())
            .is_none_or(|(_, path)| !path.contains(&held_3) && !path.contains(&held_4)));
    }

    /// v1.7.4: the provider slots of a header are not kept by whoever came
    /// first. Full, they take a new provider in place of one that never
    /// delivered anything to this node, drawn under the process key
    /// (`source_order`), not always the same; one that delivered keeps its
    /// slot, and when every provider delivered the new one is not taken.
    #[test]
    fn a_new_provider_takes_the_slot_of_one_that_never_delivered() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let header = child(genesis, [1; 32], 1);
        let record = inventory(header, 7, true);
        let full = |providers: &[PeerId]| {
            let mut dag = HeaderDag::new(finalized, [1; 32], 16);
            dag.insert(header).unwrap();
            for provider in providers {
                dag.advertise_inventory(*provider, &[record]).unwrap();
            }
            dag
        };
        let first = (0..16).map(|_| PeerId::random()).collect::<Vec<_>>();
        let mut dag = full(&first);
        for provider in &first[1..] {
            dag.note_delivered(*provider);
        }
        let newcomer = PeerId::random();
        assert_eq!(dag.advertise_inventory(newcomer, &[record]), Ok(1));
        let providers = dag.inventory_providers(&[header]);
        assert_eq!(providers.len(), 16);
        assert!(providers.contains(&newcomer));
        assert!(!providers.contains(&first[0]), "the one that never delivered");
        dag.note_delivered(newcomer);
        assert_eq!(
            dag.advertise_inventory(PeerId::random(), &[record]),
            Err(HeaderDagError::InventoryProviderCapacity),
            "every provider delivered"
        );

        let mut replaced = HashSet::new();
        for key in 0..8u8 {
            source_order::set_key_for_this_thread(Some([key; 32]));
            let mut dag = full(&first);
            dag.advertise_inventory(newcomer, &[record]).unwrap();
            let providers = dag.inventory_providers(&[header]);
            replaced.extend(first.iter().filter(|provider| !providers.contains(provider)).copied());
        }
        source_order::set_key_for_this_thread(None);
        assert!(replaced.len() > 1, "drawn, not always the same: {replaced:?}");
    }

    /// v1.7.4: a provider this node dialed keeps its slot whatever the
    /// number of providers that come after it; once it is no longer dialed
    /// (disconnected), it can be replaced like any other.
    #[test]
    fn a_provider_this_node_dialed_keeps_its_slot() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let header = child(genesis, [1; 32], 1);
        let record = inventory(header, 7, true);
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        dag.insert(header).unwrap();
        let dialed = PeerId::random();
        dag.note_dialed(dialed, true);
        dag.advertise_inventory(dialed, &[record]).unwrap();
        for _ in 0..200 {
            dag.advertise_inventory(PeerId::random(), &[record]).unwrap();
        }
        let providers = dag.inventory_providers(&[header]);
        assert_eq!(providers.len(), 16);
        assert!(providers.contains(&dialed), "dialed, never replaced");

        dag.note_dialed(dialed, false);
        for _ in 0..200 {
            dag.advertise_inventory(PeerId::random(), &[record]).unwrap();
        }
        assert!(!dag.inventory_providers(&[header]).contains(&dialed), "no longer dialed");
    }

    /// N-08 (the lead's decision 19/12, the unit mutant of main.rs's
    /// disconnection): a dialed peer that disconnects leaves neither its
    /// inventory nor its dialed mark (the mark lives as long as the
    /// connection: the set stays bounded by the connected peers). Back
    /// inbound with the same PeerId (the event loop notes it not dialed), it
    /// keeps no slot under pressure.
    #[test]
    fn a_dialed_peer_that_disconnects_keeps_no_dialed_mark() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let header = child(genesis, [1; 32], 1);
        let record = inventory(header, 7, true);
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        dag.insert(header).unwrap();
        let dialed = PeerId::random();
        dag.note_dialed(dialed, true);
        dag.advertise_inventory(dialed, &[record]).unwrap();

        dag.peer_disconnected(dialed);
        assert!(!dag.inventory_providers(&[header]).contains(&dialed), "no inventory once disconnected");
        assert!(!dag.dialed.contains(&dialed), "the dialed mark outlives the connection");

        dag.note_dialed(dialed, false);
        dag.advertise_inventory(dialed, &[record]).unwrap();
        for _ in 0..200 {
            dag.advertise_inventory(PeerId::random(), &[record]).unwrap();
        }
        assert!(!dag.inventory_providers(&[header]).contains(&dialed), "back inbound: no dialed protection");
    }

    /// v1.7.4: the DAG rebuilt from the store (a finality jump) still knows
    /// the peers this node dialed: still connected, they keep their slots.
    #[test]
    fn a_rebuilt_dag_still_knows_the_providers_this_node_dialed() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let header = child(genesis, [1; 32], 1);
        let record = inventory(header, 7, true);
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let dialed = PeerId::random();
        dag.note_dialed(dialed, true);

        let mut rebuilt = HeaderDag::new(finalized, [1; 32], 16);
        rebuilt.insert(header).unwrap();
        dag.replace_keeping_peers(rebuilt);
        dag.advertise_inventory(dialed, &[record]).unwrap();
        for _ in 0..200 {
            dag.advertise_inventory(PeerId::random(), &[record]).unwrap();
        }
        assert!(dag.inventory_providers(&[header]).contains(&dialed), "dialed, kept across the rebuild");
    }

    /// v1.7.4: the DAG rebuilt from the store still knows the providers that
    /// delivered a block to this node: they keep their slots.
    #[test]
    fn a_rebuilt_dag_still_knows_the_providers_that_delivered() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let header = child(genesis, [1; 32], 1);
        let record = inventory(header, 7, true);
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let delivered = PeerId::random();
        dag.note_delivered(delivered);

        let mut rebuilt = HeaderDag::new(finalized, [1; 32], 16);
        rebuilt.insert(header).unwrap();
        dag.replace_keeping_peers(rebuilt);
        dag.advertise_inventory(delivered, &[record]).unwrap();
        for _ in 0..200 {
            dag.advertise_inventory(PeerId::random(), &[record]).unwrap();
        }
        assert!(
            dag.inventory_providers(&[header]).contains(&delivered),
            "delivered, kept across the rebuild"
        );
    }

    /// v1.7 gate 1: the bytes a body provider advertises are told apart. The
    /// providers of one exact body are named, and only a provider offering
    /// other bytes for the same block — or another block — is not among them;
    /// a header-only record offers no body at all.
    #[test]
    fn the_providers_of_one_exact_body_are_told_apart_from_other_bodies() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let ours = child(genesis, [1; 32], 1);
        let theirs = child(genesis, [1; 32], 2);
        for header in [ours, theirs] {
            dag.insert(header).unwrap();
        }
        let refused = inventory(theirs, 7, false).body.unwrap();
        let mut peers = [
            PeerId::random(),
            PeerId::random(),
            PeerId::random(),
            PeerId::random(),
        ];
        peers.sort_by_key(|peer| peer.to_bytes());
        let [first, second, header_only, elsewhere] = peers;
        assert!(dag.providers_of_body(&refused).is_empty());
        assert!(!dag.offers_other_body(&refused));
        // Listed in reverse order: the answer is ordered all the same.
        dag.advertise_inventory(second, &[inventory(theirs, 7, true)])
            .unwrap();
        dag.advertise_inventory(first, &[inventory(theirs, 7, false)])
            .unwrap();
        dag.advertise_inventory(
            header_only,
            &[HeaderInventoryRecord::header_only(theirs.header)],
        )
        .unwrap();
        dag.advertise_inventory(elsewhere, &[inventory(ours, 7, true)])
            .unwrap();
        assert_eq!(dag.providers_of_body(&refused), [first, second]);
        assert!(
            !dag.offers_other_body(&refused),
            "no body, or the block next door, is no other body"
        );

        let honest = PeerId::random();
        dag.advertise_inventory(honest, &[inventory(theirs, 8, false)])
            .unwrap();
        assert_eq!(dag.providers_of_body(&refused), [first, second]);
        assert!(dag.offers_other_body(&refused));
        let honest_body = inventory(theirs, 8, false).body.unwrap();
        assert_eq!(dag.providers_of_body(&honest_body), [honest]);
        assert!(dag.offers_other_body(&honest_body));
        dag.remove_inventory_provider(honest);
        assert!(!dag.offers_other_body(&refused));
    }

    #[test]
    fn best_tip_uses_work_and_exact_hash_tie_break() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let left = child(genesis, [1; 32], 1);
        let right = child(genesis, [1; 32], 2);
        let (a, b) = if matches!(
            choose_chain_by_work(
                &left.cumulative_work,
                &left.hash,
                &right.cumulative_work,
                &right.hash,
            ),
            ChainChoice::A
        ) {
            (right, left)
        } else {
            (left, right)
        };

        assert!(matches!(
            dag.insert(a).unwrap(),
            HeaderDagUpdate::NewBest { .. }
        ));
        assert!(matches!(
            dag.insert(b).unwrap(),
            HeaderDagUpdate::NewBest { best, .. } if best == b.point()
        ));
        assert_eq!(dag.best_tip(), b.point());
    }

    #[test]
    fn exact_paths_and_common_ancestor_are_source_independent() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let a1 = child(genesis, [1; 32], 1);
        let a2 = child(a1.header, a1.cumulative_work, 2);
        let b2 = child(a1.header, a1.cumulative_work, 3);
        dag.insert(a1).unwrap();
        dag.insert(a2).unwrap();
        dag.insert(b2).unwrap();

        assert_eq!(
            dag.common_ancestor(a2.point(), b2.point()).unwrap(),
            a1.point()
        );
        assert_eq!(dag.path_from(a1.point(), b2.point()).unwrap(), vec![b2]);
    }

    #[test]
    fn selected_path_is_independent_of_peer_branch_arrival_order() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let a1 = child(genesis, [1; 32], 1);
        let a2 = child(a1.header, a1.cumulative_work, 2);
        let b1 = child(genesis, [1; 32], 3);
        let b2 = child(b1.header, b1.cumulative_work, 4);
        let b3 = child(b2.header, b2.cumulative_work, 5);

        let mut left_first = HeaderDag::new(finalized, [1; 32], 16);
        for header in [a1, a2, b1, b2, b3] {
            left_first.insert(header).unwrap();
        }

        let mut right_first = HeaderDag::new(finalized, [1; 32], 16);
        for header in [b1, b2, b3, a1, a2] {
            right_first.insert(header).unwrap();
        }

        assert_eq!(left_first.best_tip(), right_first.best_tip());
        assert_eq!(
            left_first.selected_path_from(finalized).unwrap(),
            right_first.selected_path_from(finalized).unwrap()
        );
    }

    #[test]
    fn point_at_height_binds_data_to_the_selected_ancestry() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let first = child(genesis, [1; 32], 1);
        let second = child(first.header, first.cumulative_work, 2);
        dag.insert(first).unwrap();
        dag.insert(second).unwrap();

        assert_eq!(
            dag.point_at_height(second.point(), first.header.height)
                .unwrap(),
            first.point()
        );
        assert_eq!(
            dag.point_at_height(second.point(), finalized.height)
                .unwrap(),
            finalized
        );
        assert_eq!(
            dag.point_at_height(first.point(), second.header.height),
            Err(HeaderDagError::NotAncestor)
        );
    }

    #[test]
    fn inventories_merge_sources_without_changing_header_authority() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 16);
        let first = child(genesis, [1; 32], 1);
        let second = child(first.header, first.cumulative_work, 2);
        dag.insert(first).unwrap();
        dag.insert(second).unwrap();

        let body_peer = PeerId::random();
        let terminal_peer = PeerId::random();
        dag.advertise_inventory(body_peer, &[inventory(first, 1, false)])
            .unwrap();
        dag.advertise_inventory(terminal_peer, &[inventory(second, 2, true)])
            .unwrap();

        let path = [first, second];
        let body_view = dag.inventory_for_provider(body_peer, &path);
        let terminal_view = dag.inventory_for_provider(terminal_peer, &path);
        assert!(body_view[0].body.is_some());
        assert!(body_view[1].body.is_none());
        assert!(terminal_view[0].body.is_none());
        assert!(terminal_view[1].terminal.is_some());
        assert_eq!(
            dag.terminal_provider(second.point(), Some(body_peer))
                .map(|(peer, _)| peer),
            Some(terminal_peer)
        );
        assert_eq!(dag.best_tip(), second.point());

        dag.remove_inventory_provider(terminal_peer);
        assert!(dag.terminal_provider(second.point(), None).is_none());
    }

    #[test]
    fn missing_parent_and_capacity_fail_without_mutation() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 1);
        let a = child(genesis, [1; 32], 1);
        let mut orphan = child(a.header, a.cumulative_work, 2);
        orphan.header.prev_block_hash = [9; 32];
        orphan.hash = block_id(&orphan.header);
        assert_eq!(dag.insert(orphan), Err(HeaderDagError::MissingParent));
        assert_eq!(dag.len(), 0);
        dag.insert(a).unwrap();
        let b = child(genesis, [1; 32], 4);
        assert_eq!(dag.insert(b), Err(HeaderDagError::Capacity));
        assert_eq!(dag.len(), 1);
    }

    #[test]
    fn malformed_cached_work_is_rejected_before_insertion() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 4);
        let mut candidate = child(genesis, [1; 32], 1);
        candidate.cumulative_work[0] ^= 1;
        assert_eq!(
            dag.insert(candidate),
            Err(HeaderDagError::BadCumulativeWork)
        );
        assert!(dag.is_empty());
    }

    #[test]
    fn full_sibling_set_cannot_block_the_selected_chain_extension() {
        let genesis = genesis_header();
        let finalized = ChainPoint::new(0, block_id(&genesis));
        let mut dag = HeaderDag::new(finalized, [1; 32], 4);
        for nonce in 1..=4 {
            dag.insert(child(genesis, [1; 32], nonce)).unwrap();
        }
        let selected = dag.best_tip();
        let selected_header = dag.get(&selected.hash).copied().unwrap();
        let mut invalid = child(selected_header.header, selected_header.cumulative_work, 5);
        invalid.cumulative_work[0] ^= 1;
        assert_eq!(dag.insert(invalid), Err(HeaderDagError::BadCumulativeWork));
        assert_eq!(dag.len(), 4);

        let extension = child(selected_header.header, selected_header.cumulative_work, 5);

        assert!(matches!(
            dag.insert(extension).unwrap(),
            HeaderDagUpdate::NewBest { best, .. } if best == extension.point()
        ));
        assert_eq!(dag.len(), 4);
        assert!(dag.get(&selected.hash).is_some());
        assert!(dag.get(&extension.hash).is_some());
    }
}
