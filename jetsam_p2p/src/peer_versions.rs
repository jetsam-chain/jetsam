// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The software version each peer announces, kept so that the share of the
//! network already running a release can be measured before a hardfork.
//!
//! The announcement is the Identify `agent_version`, outside the network-v7
//! profile: announcing it changes neither the wire version nor any protocol.
//! It is whatever the remote chooses to send. Below the v1.7.2 height it is
//! informative only: nothing in admission, synchronization, peer selection or
//! consensus reads it. From the v1.7.2 height on (h + 1 ≥ J, h the local tip
//! or the higher height the node knows the network reached), one gate reads
//! it: a peer announcing a release older than 1.7.2 is disconnected
//! ([`refuses_outdated_peer`]) and its headers and manifests from J − 1 on
//! are not taken; from the v1.7.4 height R on, the same for a release older
//! than 1.7.4 ([`release_gates`]). That gate is a courtesy, not a
//! defence — a peer can lie — the defence is the consensus coinbase tag. It
//! is bounded when it arrives (length and characters), and the table that
//! keeps it is bounded in peers.

use std::collections::HashMap;

use jetsam_chain::consensus::params::{
    V1_6_ACTIVATION_HEIGHT, V1_7_2_ACTIVATION_HEIGHT, V1_7_4_ACTIVATION_HEIGHT, V1_7_ACTIVATION_HEIGHT,
};
use libp2p::PeerId;

/// Longest announcement kept, in characters (all printable ASCII, so also
/// in bytes). An honest one is about 30.
pub const MAX_AGENT_VERSION_CHARS: usize = 64;
/// Peers remembered at most. Connected peers are the last ones evicted.
pub const MAX_OBSERVED_PEERS: usize = 1_024;
/// What an empty announcement is recorded as.
pub const UNKNOWN_AGENT_VERSION: &str = "unknown";

/// What this node announces: its release and the v1.6 height it carries,
/// for example `jetsam/1.6.0 (v1.6=5760)`, or `(v1.6=dormant)` when none;
/// with the v1.7 height after it once armed, `(v1.6=46080, v1.7=69120)`.
/// While v1.7 is dormant the announcement is the v1.6 one, byte for byte.
/// A release that predates this announcement shows libp2p's default,
/// `rust-libp2p/<version>`.
pub fn local_agent_version() -> String {
    local_agent_version_with(V1_6_ACTIVATION_HEIGHT, V1_7_ACTIVATION_HEIGHT)
}

/// [`local_agent_version`] for the given heights.
pub fn local_agent_version_with(v1_6: Option<u64>, v1_7: Option<u64>) -> String {
    let v1_6 = match v1_6 {
        Some(height) => height.to_string(),
        None => "dormant".to_string(),
    };
    match v1_7 {
        Some(v1_7) => format!(
            "jetsam/{} (v1.6={v1_6}, v1.7={v1_7})",
            env!("CARGO_PKG_VERSION")
        ),
        None => format!("jetsam/{} (v1.6={v1_6})", env!("CARGO_PKG_VERSION")),
    }
}

/// A remote announcement as it is kept: at most [`MAX_AGENT_VERSION_CHARS`]
/// characters, every one outside printable ASCII replaced by `?` (no control
/// sequence reaches a log or a terminal), surrounding whitespace removed
/// first.
pub fn sanitize_agent_version(raw: &str) -> String {
    let kept: String = raw
        .trim()
        .chars()
        .take(MAX_AGENT_VERSION_CHARS)
        .map(|c| if (' '..='~').contains(&c) { c } else { '?' })
        .collect();
    let kept = kept.trim_end();
    if kept.is_empty() {
        UNKNOWN_AGENT_VERSION.to_string()
    } else {
        kept.to_string()
    }
}

/// The oldest release a peer may announce once v1.7.2 is in force: an older
/// node builds blocks without the v1.7.2 coinbase tag, which this node
/// refuses.
pub const MIN_RELEASE_FROM_V1_7_2: Release = (1, 7, 2);

/// The oldest release a peer may announce once v1.7.4 is in force (R): an
/// older node builds blocks without the v1.7.4 coinbase tag and reads the
/// abandoned bridge.
pub const MIN_RELEASE_FROM_V1_7_4: Release = (1, 7, 4);

/// A release `major.minor.patch`.
pub type Release = (u64, u64, u64);

/// The release gates of this binary: `(from height, oldest release a peer may
/// announce)`, each armed with its height.
pub fn release_gates() -> Vec<(u64, Release)> {
    release_gates_with(V1_7_2_ACTIVATION_HEIGHT, V1_7_4_ACTIVATION_HEIGHT)
}

/// [`release_gates`] for the given v1.7.2 and v1.7.4 heights.
pub fn release_gates_with(v1_7_2: Option<u64>, v1_7_4: Option<u64>) -> Vec<(u64, Release)> {
    let mut gates = Vec::new();
    if let Some(j) = v1_7_2 {
        gates.push((j, MIN_RELEASE_FROM_V1_7_2));
    }
    if let Some(r) = v1_7_4 {
        gates.push((r, MIN_RELEASE_FROM_V1_7_4));
    }
    gates
}

/// The release `major.minor.patch` of a `jetsam/<release> …` announcement;
/// `None` for anything else (libp2p's default of a release that predates the
/// announcement, `unknown`, garbage).
pub fn announced_release(agent_version: &str) -> Option<(u64, u64, u64)> {
    let release = agent_version.strip_prefix("jetsam/")?;
    let release = release.split(' ').next()?;
    let mut parts = release.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?;
    let digits = patch.find(|c: char| !c.is_ascii_digit()).unwrap_or(patch.len());
    let patch = patch[..digits].parse().ok()?;
    Some((major, minor, patch))
}

/// Whether a peer announcing `agent_version` is refused by this binary while
/// its tip is at `local_tip_height`.
pub fn refuses_outdated_peer(agent_version: &str, local_tip_height: u64) -> bool {
    refuses_outdated_peer_with(&release_gates(), agent_version, local_tip_height)
}

/// [`refuses_outdated_peer`] for the given gates: the newest gate whose
/// height tip + 1 reached names the oldest release kept.
pub fn refuses_outdated_peer_with(
    gates: &[(u64, Release)],
    agent_version: &str,
    local_tip_height: u64,
) -> bool {
    let next = local_tip_height.saturating_add(1);
    let Some(min) = gates.iter().filter(|(from, _)| next >= *from).map(|(_, release)| *release).max() else {
        return false;
    };
    announced_release(agent_version).is_none_or(|release| release < min)
}

/// Wall-clock Unix seconds, for the sighting times kept below.
pub fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// One peer's announced version, as reported to the operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedPeerVersion {
    /// The peer's libp2p identity (base58).
    pub peer_id: String,
    /// Its latest announcement, bounded by [`sanitize_agent_version`].
    pub agent_version: String,
    /// Connected now.
    pub connected: bool,
    /// Its network-v7 profile was verified (now, or before it left): the
    /// peer is on this chain, not merely speaking its protocols.
    pub profile_verified: bool,
    /// First and latest announcement or departure, Unix seconds.
    pub first_seen_unix: u64,
    pub last_seen_unix: u64,
}

#[derive(Clone, Debug)]
struct Observation {
    agent_version: String,
    connected: bool,
    verified_before_leaving: bool,
    first_seen_unix: u64,
    last_seen_unix: u64,
}

/// Announced versions of the peers this node has identified, connected or
/// recently gone. Written by the reactor, read to answer the operator and by
/// the v1.7.2 gate.
#[derive(Debug, Default)]
pub(crate) struct ObservedPeerVersions {
    entries: HashMap<PeerId, Observation>,
    /// The highest height the node reported the network has reached (its
    /// committed tip or best natively validated header); never lowered.
    network_height: u64,
}

impl ObservedPeerVersions {
    /// The node reports the network has reached `height`.
    pub(crate) fn note_network_height(&mut self, height: u64) {
        self.network_height = self.network_height.max(height);
    }

    /// The height the v1.7.2 gate reads: the local tip, or the height the
    /// network is known to have reached when higher (a fresh node is at 0).
    pub(crate) fn gate_height(&self, local_tip: u64) -> u64 {
        local_tip.max(self.network_height)
    }

    /// The connected peers [`refuses_outdated_peer_with`] refuses at the
    /// gate height: the ones admitted while this node was still below J − 1.
    pub(crate) fn outdated_connected_with(
        &self,
        gates: &[(u64, Release)],
        local_tip: u64,
    ) -> Vec<PeerId> {
        let height = self.gate_height(local_tip);
        self.entries
            .iter()
            .filter(|(_, entry)| {
                entry.connected && refuses_outdated_peer_with(gates, &entry.agent_version, height)
            })
            .map(|(peer, _)| *peer)
            .collect()
    }

    /// Whether a header or manifest answer from `peer` reaching
    /// `claimed_height` is refused: an outdated peer's chain past J − 1 is
    /// not one this node can follow, nor is anything it serves once the
    /// network is known past J − 1.
    pub(crate) fn refuses_data_from_with(
        &self,
        gates: &[(u64, Release)],
        peer: &PeerId,
        claimed_height: u64,
    ) -> bool {
        let agent = self
            .entries
            .get(peer)
            .map_or(UNKNOWN_AGENT_VERSION, |entry| entry.agent_version.as_str());
        refuses_outdated_peer_with(gates, agent, self.gate_height(claimed_height))
    }

    /// Record `peer`'s announcement, received at `now_unix` on a live
    /// connection.
    pub(crate) fn observe(&mut self, peer: PeerId, raw_agent_version: &str, now_unix: u64) {
        let agent_version = sanitize_agent_version(raw_agent_version);
        if let Some(entry) = self.entries.get_mut(&peer) {
            entry.agent_version = agent_version;
            entry.connected = true;
            // A live connection's profile is read live, not remembered.
            entry.verified_before_leaving = false;
            entry.last_seen_unix = now_unix;
            return;
        }
        if self.entries.len() >= MAX_OBSERVED_PEERS {
            // Departed peers go first, the longest gone before the others.
            if let Some(evicted) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| (entry.connected, entry.last_seen_unix))
                .map(|(peer, _)| *peer)
            {
                self.entries.remove(&evicted);
            }
        }
        self.entries.insert(
            peer,
            Observation {
                agent_version,
                connected: true,
                verified_before_leaving: false,
                first_seen_unix: now_unix,
                last_seen_unix: now_unix,
            },
        );
    }

    /// `peer`'s last connection closed at `now_unix`; `was_verified` is
    /// whether its profile was verified at that moment.
    pub(crate) fn disconnected(&mut self, peer: PeerId, now_unix: u64, was_verified: bool) {
        if let Some(entry) = self.entries.get_mut(&peer) {
            entry.connected = false;
            entry.verified_before_leaving |= was_verified;
            entry.last_seen_unix = now_unix;
        }
    }

    /// Every remembered peer; `verified_now` says whether a connected peer's
    /// profile is verified at this moment.
    pub(crate) fn snapshot(
        &self,
        verified_now: impl Fn(&PeerId) -> bool,
    ) -> Vec<ObservedPeerVersion> {
        self.entries
            .iter()
            .map(|(peer, entry)| ObservedPeerVersion {
                peer_id: peer.to_string(),
                agent_version: entry.agent_version.clone(),
                connected: entry.connected,
                profile_verified: entry.verified_before_leaving
                    || (entry.connected && verified_now(peer)),
                first_seen_unix: entry.first_seen_unix,
                last_seen_unix: entry.last_seen_unix,
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_agent_names_this_release_and_its_v1_6_height() {
        let agent = local_agent_version();
        let height = match jetsam_chain::consensus::params::V1_6_ACTIVATION_HEIGHT {
            Some(height) => height.to_string(),
            None => "dormant".to_string(),
        };
        // An armed v1.7 (private builds only, so far) is named after it.
        let v1_7 = match jetsam_chain::consensus::params::V1_7_ACTIVATION_HEIGHT {
            Some(height) => format!(", v1.7={height}"),
            None => String::new(),
        };
        assert_eq!(
            agent,
            format!("jetsam/{} (v1.6={height}{v1_7})", env!("CARGO_PKG_VERSION"))
        );
        // What we announce is exactly what a peer of ours records.
        assert_eq!(sanitize_agent_version(&agent), agent);
    }

    /// From the release that knows v1.7 on, the announcement names its v1.7
    /// height beside the v1.6 one; while v1.7 is dormant, it is byte for byte
    /// the v1.6 announcement.
    #[test]
    fn agent_version_announces_v1_7() {
        let release = env!("CARGO_PKG_VERSION");
        assert_eq!(
            local_agent_version_with(Some(46_080), Some(69_120)),
            format!("jetsam/{release} (v1.6=46080, v1.7=69120)")
        );
        assert_eq!(
            local_agent_version_with(Some(46_080), None),
            format!("jetsam/{release} (v1.6=46080)")
        );
        assert_eq!(
            local_agent_version_with(None, None),
            format!("jetsam/{release} (v1.6=dormant)")
        );
        let armed = local_agent_version_with(Some(46_080), Some(69_120));
        assert_eq!(sanitize_agent_version(&armed), armed);
        assert!(armed.len() <= MAX_AGENT_VERSION_CHARS);
        assert_eq!(
            local_agent_version(),
            local_agent_version_with(
                jetsam_chain::consensus::params::V1_6_ACTIVATION_HEIGHT,
                jetsam_chain::consensus::params::V1_7_ACTIVATION_HEIGHT
            )
        );
    }

    /// v1.7.2: from tip + 1 ≥ J, a peer announcing an older release (or no
    /// `jetsam/` release at all) is refused; never while v1.7.2 is dormant,
    /// never below J.
    #[test]
    fn outdated_peers_are_refused_from_v1_7_2_only() {
        const J: u64 = 1_000;
        assert_eq!(announced_release("jetsam/1.7.2 (v1.6=5760, v1.7=9)"), Some((1, 7, 2)));
        assert_eq!(announced_release("jetsam/1.10.0"), Some((1, 10, 0)));
        assert_eq!(announced_release("jetsam/1.7.2-rc1 (v1.6=1)"), Some((1, 7, 2)));
        assert_eq!(announced_release("rust-libp2p/0.46.0"), None);
        assert_eq!(announced_release("jetsam/1.7"), None);

        for agent in ["jetsam/1.7.1 (v1.6=5760)", "jetsam/1.7.2", "rust-libp2p/0.46.0"] {
            assert!(!refuses_outdated_peer_with(&[], agent, u64::MAX), "{agent}");
            assert!(!refuses_outdated_peer_with(&g172(J), agent, J - 2), "{agent}");
        }
        for tip in [J - 1, J, J + 50] {
            for refused in [
                "jetsam/1.7.1 (v1.6=5760, v1.7=69120)",
                "jetsam/1.6.0 (v1.6=5760)",
                "rust-libp2p/0.46.0",
                UNKNOWN_AGENT_VERSION,
                "jetsam/x.y.z",
            ] {
                assert!(refuses_outdated_peer_with(&g172(J), refused, tip), "{refused}");
            }
            for kept in ["jetsam/1.7.2 (v1.6=5760, v1.7=69120)", "jetsam/1.8.0", "jetsam/2.0.0"] {
                assert!(!refuses_outdated_peer_with(&g172(J), kept, tip), "{kept}");
            }
        }
        assert_eq!(
            refuses_outdated_peer("jetsam/1.0.0", u64::MAX),
            V1_7_2_ACTIVATION_HEIGHT.is_some()
        );
        // Arming v1.7.2 without the release that announces it would make a
        // node refuse its own peers.
        if V1_7_2_ACTIVATION_HEIGHT.is_some() {
            assert!(!refuses_outdated_peer(&local_agent_version(), u64::MAX));
        }
    }

    /// A fresh node (tip 0) that knows the network reached J − 1 refuses an
    /// outdated peer at Identify, drops the one it kept while it was low and
    /// takes no data from it; nothing changes below J − 1; dormant without J.
    #[test]
    fn the_gate_reads_the_height_the_network_reached_not_only_the_local_tip() {
        const J: u64 = 1_000;
        const OUTDATED: &str = "jetsam/1.7.1 (v1.6=5760, v1.7=69120)";
        const CURRENT: &str = "jetsam/1.7.2 (v1.6=5760, v1.7=69120)";
        let mut table = ObservedPeerVersions::default();
        let (outdated, current, gone) = (PeerId::random(), PeerId::random(), PeerId::random());
        table.observe(outdated, OUTDATED, 1);
        table.observe(current, CURRENT, 1);
        table.observe(gone, OUTDATED, 1);
        table.disconnected(gone, 2, true);

        for known in [0, J - 2] {
            table.note_network_height(known);
            assert!(!refuses_outdated_peer_with(&g172(J), OUTDATED, table.gate_height(0)));
            assert!(table.outdated_connected_with(&g172(J), 0).is_empty(), "{known}");
            assert!(!table.refuses_data_from_with(&g172(J), &outdated, J - 2));
        }
        // An outdated peer's own answer at J − 1 or above is not taken.
        assert!(table.refuses_data_from_with(&g172(J), &outdated, J - 1));
        assert!(!table.refuses_data_from_with(&g172(J), &current, J + 50));

        table.note_network_height(J - 1);
        table.note_network_height(3); // never lowered
        assert_eq!(table.gate_height(0), J - 1);
        assert!(refuses_outdated_peer_with(&g172(J), OUTDATED, table.gate_height(0)));
        assert!(!refuses_outdated_peer_with(&g172(J), CURRENT, table.gate_height(0)));
        assert_eq!(table.outdated_connected_with(&g172(J), 0), vec![outdated]);
        assert!(table.refuses_data_from_with(&g172(J), &outdated, 0));
        assert!(table.refuses_data_from_with(&g172(J), &PeerId::random(), 0));
        assert!(!table.refuses_data_from_with(&g172(J), &current, 0));

        table.note_network_height(u64::MAX);
        assert!(table.outdated_connected_with(&[], u64::MAX).is_empty());
        assert!(!table.refuses_data_from_with(&[], &outdated, u64::MAX));
    }

    #[test]
    fn a_hostile_announcement_is_bounded_and_printable() {
        let hostile = format!("jetsam/9.9.9\u{1b}[31m\n\r\0é漢{}", "x".repeat(4_000));
        let kept = sanitize_agent_version(&hostile);
        assert_eq!(kept.chars().count(), MAX_AGENT_VERSION_CHARS);
        assert_eq!(kept.len(), MAX_AGENT_VERSION_CHARS);
        assert!(kept.bytes().all(|byte| (0x20..=0x7e).contains(&byte)));
        assert!(kept.starts_with("jetsam/9.9.9?[31m"));
        assert_eq!(sanitize_agent_version(""), UNKNOWN_AGENT_VERSION);
        assert_eq!(sanitize_agent_version(" \t\n "), UNKNOWN_AGENT_VERSION);
    }

    #[test]
    fn the_table_is_bounded_and_keeps_connected_peers_first() {
        let mut table = ObservedPeerVersions::default();
        let honest = PeerId::random();
        table.observe(honest, "jetsam/1.6.0 (v1.6=5760)", 10);
        for index in 0..(3 * MAX_OBSERVED_PEERS) {
            let peer = PeerId::random();
            table.observe(peer, &format!("jetsam/{index}"), 20 + index as u64);
            table.disconnected(peer, 20 + index as u64, false);
        }
        assert_eq!(table.len(), MAX_OBSERVED_PEERS);
        let snapshot = table.snapshot(|_| false);
        let kept = snapshot
            .iter()
            .find(|entry| entry.peer_id == honest.to_string())
            .expect("a connected peer outlives a flood of departed identities");
        assert!(kept.connected);
        assert_eq!(kept.agent_version, "jetsam/1.6.0 (v1.6=5760)");
    }

    #[test]
    fn a_peer_keeps_its_first_sighting_and_its_verified_state_after_leaving() {
        let mut table = ObservedPeerVersions::default();
        let peer = PeerId::random();
        table.observe(peer, "rust-libp2p/0.46.0", 100);
        table.observe(peer, "jetsam/1.6.0 (v1.6=5760)", 400);
        let live = table.snapshot(|candidate| *candidate == peer);
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].first_seen_unix, 100);
        assert_eq!(live[0].last_seen_unix, 400);
        assert_eq!(live[0].agent_version, "jetsam/1.6.0 (v1.6=5760)");
        assert!(live[0].connected && live[0].profile_verified);

        table.disconnected(peer, 700, true);
        let gone = table.snapshot(|_| false);
        assert!(!gone[0].connected);
        assert!(gone[0].profile_verified);
        assert_eq!(gone[0].last_seen_unix, 700);

        // Disconnecting an identity that never identified records nothing.
        table.disconnected(PeerId::random(), 800, true);
        assert_eq!(table.len(), 1);

        // Back on a new connection, its profile is the live one again.
        table.observe(peer, "jetsam/1.6.0 (v1.6=5760)", 900);
        let back = table.snapshot(|_| false);
        assert!(back[0].connected && !back[0].profile_verified);
        assert_eq!(back[0].first_seen_unix, 100);
    }

    /// The reactor writes a peer's announcement into the two stores and reads
    /// it only through the v1.7.2 gate (at Identify, when the node reports a
    /// network height, on a header or manifest answer): no dial or ranking
    /// path can depend on it.
    #[test]
    fn the_reactor_only_records_announced_versions() {
        let reactor = include_str!("network.rs");
        let mentions: Vec<&str> = reactor
            .lines()
            .map(str::trim)
            .filter(|line| line.contains("agent_version"))
            .collect();
        assert_eq!(
            mentions,
            vec![
                "if crate::peer_versions::refuses_outdated_peer(&info.agent_version, known_height) {",
                "agent = %crate::peer_versions::sanitize_agent_version(&info.agent_version),",
                "observed_peer_versions.observe(peer_id, &info.agent_version, seen_unix);",
                "successful_peer_cache.note_agent_version(peer_id, &info.agent_version);",
            ]
        );
        for line in reactor
            .lines()
            .filter(|line| line.contains("observed_peer_versions."))
        {
            let line = line.trim();
            assert!(
                line.starts_with("observed_peer_versions.observe(")
                    || line.starts_with("observed_peer_versions.disconnected(")
                    || line.starts_with("observed_peer_versions.snapshot(")
                    || line == "let known_height = observed_peer_versions.gate_height(local_tip);"
                    || line == "observed_peer_versions.note_network_height(height);"
                    || line == "for peer in observed_peer_versions.outdated_connected_with(&gates, 0) {"
                    || line.starts_with("let outdated = observed_peer_versions.refuses_data_from_with("),
                "unexpected use of the version table: {line}"
            );
        }
        // Every gate is wired: Identify, the reported height, both answers.
        for wired in [
            "let known_height = observed_peer_versions.gate_height(local_tip);",
            "observed_peer_versions.note_network_height(height);",
            "for peer in observed_peer_versions.outdated_connected_with(&gates, 0) {",
        ] {
            assert!(reactor.contains(wired), "{wired}");
        }
        assert_eq!(
            reactor
                .matches("let outdated = observed_peer_versions.refuses_data_from_with(")
                .count(),
            2,
            "the header and the manifest answers are gated"
        );
        // v1.7.4: the reported height and both answers read this binary's
        // gates (1.7.2 from J, 1.7.4 from R), never a hand-picked set.
        assert_eq!(reactor.matches("crate::peer_versions::release_gates()").count(), 3);
        assert!(!reactor.contains("release_gates_with("));
    }

    fn g172(j: u64) -> Vec<(u64, Release)> {
        vec![(j, MIN_RELEASE_FROM_V1_7_2)]
    }

    /// v1.7.4 (the operator's permanent rule: a hardfork blocks the nodes not up to date): from tip + 1 ≥ R, a peer
    /// below 1.7.4 is refused, 1.7.2 and 1.7.3 too; below R the 1.7.2 gate alone holds; each gate dormant without
    /// its height.
    #[test]
    fn from_r_a_peer_below_1_7_4_is_refused() {
        const J: u64 = 1_000;
        const R: u64 = 5_000;
        let gates = release_gates_with(Some(J), Some(R));
        assert_eq!(gates, vec![(J, (1, 7, 2)), (R, (1, 7, 4))]);
        for (tip, agent, refused) in [
            (R - 2, "jetsam/1.7.3 (v1.6=5760, v1.7=61440)", false),
            (R - 2, "jetsam/1.7.1 (v1.6=5760, v1.7=61440)", true),
            (R - 1, "jetsam/1.7.3 (v1.6=5760, v1.7=61440)", true),
            (R - 1, "jetsam/1.7.2", true),
            (R, "jetsam/1.7.4 (v1.6=5760, v1.7=61440)", false),
            (R + 9, "jetsam/1.7.5", false),
            (R + 9, "jetsam/1.8.0", false),
            (R + 9, "rust-libp2p/0.46.0", true),
        ] {
            assert_eq!(refuses_outdated_peer_with(&gates, agent, tip), refused, "{tip} {agent}");
        }
        assert_eq!(release_gates_with(None, Some(R)), vec![(R, (1, 7, 4))]);
        assert!(release_gates_with(None, None).is_empty());
        assert!(!refuses_outdated_peer_with(&release_gates_with(Some(J), None), "jetsam/1.7.3", u64::MAX - 1));
        // this binary's own gates never refuse its own announcement
        assert!(!refuses_outdated_peer(&local_agent_version(), u64::MAX - 1));
        let mut table = ObservedPeerVersions::default();
        let old = PeerId::random();
        table.observe(old, "jetsam/1.7.3", 1);
        table.note_network_height(R - 2);
        assert!(table.outdated_connected_with(&gates, 0).is_empty());
        table.note_network_height(R - 1);
        assert_eq!(table.outdated_connected_with(&gates, 0), vec![old]);
        assert!(table.refuses_data_from_with(&gates, &old, 0));
    }
}
