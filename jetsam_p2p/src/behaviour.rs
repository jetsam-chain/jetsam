// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! Combined libp2p NetworkBehaviour for the Jetsam full node.
//!
//! ## Peer discovery stack
//!
//! Jetsam uses three complementary mechanisms, mirroring the approach taken
//! by Substrate/Polkadot:
//!
//! 1. **Bootstrap nodes** — hard-coded seed addresses dialled on startup.
//! 2. **Kademlia DHT** — once connected, random `FIND_NODE` walks propagate
//!    the network view across all nodes.  Critical lesson from all libp2p
//!    chains: Kademlia is useless without Identify hooked to it.  Every time
//!    `identify::Event::Received` fires the handler must call
//!    `kad.add_address(peer_id, addr)` for every listen address.  Without
//!    this, remote nodes cannot put us into their routing tables and discovery
//!    stops at the boot nodes.
//! 3. **mDNS** — UDP broadcast on the local network.  Useful for local dev
//!    and private clusters; has no effect on the public internet.
//!
//! GossipSub PX is intentionally not used with rust-libp2p 0.47: that version
//! cannot consume the signed address records required to make PeerId-only PX a
//! trustworthy discovery mechanism. Kademlia remains the address-bearing
//! discovery layer.

use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use libp2p::{
    autonat, dcutr, gossipsub, identify, kad, mdns, ping, relay, request_response,
    swarm::{behaviour::toggle::Toggle, NetworkBehaviour},
    upnp, StreamProtocol,
};
use libp2p_connection_limits as connection_limits;
use jetsam_chain::consensus::wire_limits::MAX_TX_INTENT_BYTES_GLOBAL;
use jetsam_poseidon2b::native::poseidon2b_hash_bytes;

const GOSSIPSUB_MESSAGE_ID_DOMAIN: &[u8] = b"JETSAM_P2P_GOSSIPSUB_MESSAGE_ID";

/// Period of the outbound ping on every connection. yamux and libp2p-tcp
/// have no keepalive of their own: a flow dropped in silence by a NAT is
/// noticed only through these pings.
pub const PING_INTERVAL: Duration = Duration::from_secs(15);
/// An unanswered ping fails after this long.
pub const PING_TIMEOUT: Duration = Duration::from_secs(10);
/// How long one exact-object request may take before it fails. A coalesced
/// body response is several MiB and must complete over an ordinary
/// residential link; the node's exact-data plans count on this deadline.
pub const OBJECT_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

use crate::availability_codec::AvailabilityCodec;
use crate::client_object_codec::ClientObjectCodec;
use crate::header_protocol::MAX_HEADER_ANNOUNCE_BYTES;
use crate::header_sync_codec::HeaderSyncCodec;
use crate::history_step_codec::HistoryStepTerminalCodec;
use crate::manifest_page_codec::ManifestPageCodec;
use crate::mempool_sync_codec::MempoolSyncCodec;
use crate::network_profile::NetworkProfileCodec;
use crate::object_codec::ObjectCodec;
use crate::resource_profile::BackgroundCapacity;
use crate::state_manifest_codec::StateManifestCodec;
use crate::state_segment_codec::StateSegmentCodec;

/// All P2P behaviours composed via the derive macro.
///
/// Field order matters. Connection limits must reject an endpoint before any
/// stateful behaviour records its ConnectionId. The remaining behaviours keep
/// latency-sensitive gossip and request-response near the front.
#[derive(NetworkBehaviour)]
pub struct NodeBehaviour {
    /// Per-source admission ahead of the global limits (audit 2026-11-10,
    /// P-1 and P-6): one public IP holds at most a few half-open handshakes,
    /// and a penalized peer and its direct IP are refused for a while.
    pub inbound_gate: InboundGate,

    /// Hard connection limits — evaluated before every stateful behaviour.
    ///
    /// Limits (production defaults, tunable via config):
    ///   128 established inbound  — matches Substrate's default
    ///    64 established outbound — we initiate fewer than we accept
    ///    64 pending inbound      — cap half-open handshakes
    ///    32 pending outbound     — cap simultaneous dial attempts
    ///     2 established per peer — direct plus relay during path upgrade
    ///
    /// Inbound network-group admission keeps 32 slots reserved for
    /// underrepresented prefixes, while allowing shared CGNAT/VPN exits to
    /// use the unreserved pool.
    pub connection_limits: connection_limits::Behaviour,

    /// Denies every outbound dial to a seed proven on a refused branch.
    pub refused_seed_dials: RefusedSeedDials,

    /// Fixed header announcements and TxIntent gossip broadcast.
    pub gossipsub: gossipsub::Behaviour,

    /// Exact network-v7 profile handshake. A transport is never exposed to
    /// consensus/sync until this profile matches byte-for-byte.
    pub network_profile_sync: request_response::Behaviour<NetworkProfileCodec>,

    /// Content-addressed bodies and recursive terminals for header-first
    /// propagation and immutable sync plans.
    pub object_sync: request_response::Behaviour<ObjectCodec>,

    /// Small direct availability notices between current GossipSub mesh
    /// neighbours. This lets newly committed object providers expand the data
    /// plane without globally gossiping large proofs or polling public nodes.
    pub availability_sync: request_response::Behaviour<AvailabilityCodec>,

    /// Typed request-response for chain headers.
    pub chain_sync: request_response::Behaviour<HeaderSyncCodec>,

    /// Fused HistoryStep terminal for O(1) snapshot sync.
    pub history_step_sync: request_response::Behaviour<HistoryStepTerminalCodec>,

    /// Kademlia DHT — primary peer discovery mechanism.
    ///
    /// Performs random `FIND_NODE` walks once connected to bootstrap peers.
    /// MUST be integrated with `identify`: every `identify::Event::Received`
    /// must call `kad.add_address()` to populate the routing table.
    pub kad: kad::Behaviour<kad::store::MemoryStore>,

    /// mDNS — LAN peer discovery, off unless the operator asks for it.
    ///
    /// "LAN-scoped" is not the reassurance it sounds like. On a VPS the local
    /// segment belongs to the host and is shared with other tenants: the node
    /// broadcast there every minute and dialled whatever answered. Providers
    /// treat that traffic as noise at best, and a datacentre neighbour is not
    /// a peer anybody chose. Adding a peer by hand costs one flag, so this is
    /// opt-in and belongs to local clusters and development.
    pub mdns: libp2p::swarm::behaviour::toggle::Toggle<mdns::tokio::Behaviour>,

    /// Peer identification — required for Kademlia routing table population.
    ///
    /// Every `identify::Event::Received` MUST call `kad.add_address()` for
    /// each listen address.  This is the #1 lesson from all libp2p chains:
    /// Kademlia alone cannot discover peers beyond boot nodes without Identify.
    pub identify: identify::Behaviour,

    /// Liveness probing.
    pub ping: ping::Behaviour,

    /// Circuit relay client — routes traffic through relay nodes when
    /// direct connections are not possible (NAT, firewall).
    ///
    /// A relay reservation can make the node reachable via:
    ///   /ip4/<relay>/tcp/<port>/p2p/<relay_id>/p2p-circuit/p2p/<our_id>
    ///
    /// Absent in onion-only (guardian) mode, as are DCUtR and AutoNAT.
    pub relay_client: Toggle<relay::client::Behaviour>,

    /// Bounded Circuit Relay v2 service, enabled automatically only when this
    /// node declares a globally routable direct address. Private GUI nodes are
    /// relay clients, never accidental relay servers.
    pub relay_server: Toggle<relay::Behaviour>,

    /// DCUtR — Direct Connection Upgrade Through Relay.
    ///
    /// Once two NAT'd nodes are connected through a relay, DCUtR coordinates
    /// simultaneous TCP/UDP connection attempts to punch through both NATs.
    /// On success the relay connection is replaced by a direct connection.
    pub dcutr: Toggle<dcutr::Behaviour>,

    /// UPnP / IGD — ask the router to map the listening port outward.
    ///
    /// Without it, an operator behind a home router receives blocks but serves
    /// nobody: the node dials out and is never dialled. Relay and DCUtR above
    /// are the fallback for when this fails; this is the path that yields a
    /// real, direct, inbound-capable address and costs no third party.
    ///
    /// Many routers ship with UPnP disabled, and it can do nothing against a
    /// carrier-grade NAT, so a failed mapping is an ordinary outcome rather
    /// than an error. Disabled on a node that already declares a routable
    /// address — a datacentre host has nothing to ask a router for.
    pub upnp: Toggle<upnp::tokio::Behaviour>,

    /// AutoNAT — have peers dial us back so the node learns its own
    /// reachability instead of assuming it.
    ///
    /// Without it a node cannot tell a working inbound path from a broken one,
    /// so it reserves relay circuits it may not need and cannot know whether
    /// its UPnP mapping actually worked.
    pub autonat: Toggle<autonat::Behaviour>,

    /// State manifest sync — small control header only.
    pub state_manifest_sync: request_response::Behaviour<StateManifestCodec>,

    /// Exact content-addressed descriptor pages. This is a State-metadata data
    /// plane separate from live bodies/terminals and multi-megabyte segments.
    pub manifest_page_sync: request_response::Behaviour<ManifestPageCodec>,

    /// State segment sync — step 2: request individual segments (~3 MB each).
    /// The node keeps one network request in flight and overlaps transfer with
    /// bounded disk authentication.
    pub state_segment_sync: request_response::Behaviour<StateSegmentCodec>,

    /// Mempool sync — exchange pending TXs on peer connect.
    /// When a new peer joins, both sides request each other's mempool so that
    /// TXs submitted before connection are immediately propagated.
    /// This complements gossipsub (which only delivers NEW events) with a
    /// state-sync mechanism for existing mempool entries.
    pub mempool_sync: request_response::Behaviour<MempoolSyncCodec>,

    /// v1.5 client objects (M3.7, wired in M3.8): client proof bundles and
    /// registered matrix files (manifest, then 1 MiB chunks), one object per
    /// request, checked against its identity by the codec before it is read.
    /// Optional for the peer: a peer without it answers nothing, and the
    /// requester tries another.
    ///
    /// Present only on a node with v1.5 client objects (a v1.5 pack): a
    /// dormant node neither serves nor advertises the protocol, so what it
    /// announces through identify is exactly what it announced before v1.5.
    pub client_object_sync: Toggle<request_response::Behaviour<ClientObjectCodec>>,
}

impl NodeBehaviour {
    /// Build the combined behaviour from a libp2p keypair.
    ///
    /// `protocol_id` is the network-specific prefix used for all sync stream
    /// protocols (for example the current mainnet namespace). This
    /// ensures distinct networks can never accidentally sync with each other.
    /// Build the combined behaviour.
    ///
    /// `relay_client` MUST come from `SwarmBuilder::with_relay_client()` —
    /// it cannot be constructed manually because it is wired into the relay
    /// transport layer by the builder.
    pub fn new(
        key: &libp2p::identity::Keypair,
        protocol_id: &str,
        relay_client: relay::client::Behaviour,
        background_capacity: BackgroundCapacity,
        serve_relay: bool,
        lan_discovery: bool,
        upnp_enabled: bool,
        client_objects: bool,
        bridge_intents: bool,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::build(
            key,
            protocol_id,
            Some(relay_client),
            background_capacity,
            serve_relay,
            lan_discovery,
            upnp_enabled,
            client_objects,
            bridge_intents,
            false,
        )
    }

    /// The behaviour of a guardian (onion only, D60): no relay client or
    /// server, no DCUtR, no AutoNAT, no UPnP, no mDNS, and Identify announces
    /// the external (onion) address only, never a listen address.
    pub fn onion_only(
        key: &libp2p::identity::Keypair,
        protocol_id: &str,
        background_capacity: BackgroundCapacity,
        client_objects: bool,
        bridge_intents: bool,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::build(
            key,
            protocol_id,
            None,
            background_capacity,
            false,
            false,
            false,
            client_objects,
            bridge_intents,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        key: &libp2p::identity::Keypair,
        protocol_id: &str,
        relay_client: Option<relay::client::Behaviour>,
        background_capacity: BackgroundCapacity,
        serve_relay: bool,
        lan_discovery: bool,
        upnp_enabled: bool,
        client_objects: bool,
        bridge_intents: bool,
        onion_only: bool,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        use libp2p::gossipsub::MessageAuthenticity;
        use libp2p::request_response::ProtocolSupport;

        // ----------------------------------------------------------------
        // GossipSub
        // ----------------------------------------------------------------
        //
        // Tuned for heterogeneous network sizes (2 → 10 000+ peers):
        //
        //  flood_publish=false  rely on the mesh for propagation at scale.
        //                       With flood_publish=true every block would be
        //                       sent to all 192 connections simultaneously
        //                       (~400 MB/s egress at max capacity).  The mesh
        //                       handles small networks fine once formed.
        //
        //  mesh_n / _low / _high  scaled-down so a mesh FORMS with as few as
        //                         2 nodes in local tests; still works at scale.
        //
        //  Kademlia             is the address-bearing discovery mechanism.
        //                       PX is deliberately disabled: rust-libp2p 0.47
        //                       cannot consume signed address records here, so
        //                       unauthenticated PeerId-only PX is not a safe
        //                       substitute for discovery.
        //
        //  heartbeat 700ms      fast mesh maintenance for dev/test; fine at
        //                       scale (Ethereum uses 700ms too).
        // Network v2 never places bodies or recursive terminals in gossip.
        // Its transmit cap therefore covers only one fixed header announcement
        // or one bounded TxIntent; bulk data uses exact request-response.

        let gossipsub_cfg = gossipsub::ConfigBuilder::default()
            .heartbeat_interval(Duration::from_millis(700))
            // Mesh params tuned for 2-1000 peers:
            //   mesh_n(4)           — target mesh; forms with as few as 4 peers
            //   mesh_n_low(2)       — expand if fewer than 2 mesh peers
            //   mesh_n_high(8)      — prune above 8 (vs 12 before)
            //   mesh_outbound_min(1)— CRITICAL: was 2, blocked publish with ≤1 outbound
            //                        (every spoke node connecting to a single seed
            //                         has exactly 1 outbound; publish was silently
            //                         failing with InsufficientPeers for all of them)
            .mesh_n(4)
            .mesh_n_low(2)
            .mesh_n_high(8)
            .mesh_outbound_min(1)
            // v1.7 (T7.1): a node on the bridge-intent topic also takes an
            // intent whole (larger than a transaction); any other node keeps
            // the limit of v1.6.
            .max_transmit_size(crate::bridge_intent_gossip::gossip_max_transmit_size(
                MAX_TX_INTENT_BYTES_GLOBAL.max(MAX_HEADER_ANNOUNCE_BYTES),
                bridge_intents,
            ))
            // Hold inbound messages until the network event loop has applied
            // structural, per-peer, and process-global admission. Without
            // manual validation, GossipSub forwards and retains a large block
            // bundle before our rate limit can see it, so many divergent
            // miners can turn a harmless node-side drop into unbounded
            // memcache and outbound-buffer growth.
            .validate_messages()
            // Public network: rely on the mesh for publish fanout. Flood-publishing to
            // every connected peer turns inbound spam into O(connected_peers)
            // outbound bandwidth even when downstream validation drops it.
            .flood_publish(false)
            .validation_mode(gossipsub::ValidationMode::Strict)
            .message_id_fn(|msg| {
                // Content-addressed: hash the message data (not author+seq).
                let hash = poseidon2b_hash_bytes(GOSSIPSUB_MESSAGE_ID_DOMAIN, &msg.data);
                gossipsub::MessageId::from(hash.to_vec())
            })
            .build()
            .map_err(|e| format!("gossipsub config: {e}"))?;

        let mut gossipsub =
            gossipsub::Behaviour::new(MessageAuthenticity::Signed(key.clone()), gossipsub_cfg)
                .map_err(|e| format!("gossipsub: {e}"))?;

        // Peer scoring is a topology control, not a consensus oracle. Even
        // without application topic scores it provides two important v1.1
        // defences: protocol-behaviour penalties and exact-IP colocation
        // penalties. The threshold of eight follows Lighthouse's production
        // profile: ordinary NAT/datacenter co-location remains usable while a
        // large identity farm on one IP becomes expensive. Loopback is
        // whitelisted so multi-process local networks retain realistic mesh
        // behaviour.
        let mut ip_colocation_whitelist = HashSet::new();
        ip_colocation_whitelist.insert(IpAddr::V4(Ipv4Addr::LOCALHOST));
        ip_colocation_whitelist.insert(IpAddr::V6(Ipv6Addr::LOCALHOST));
        let peer_score_params = gossipsub::PeerScoreParams {
            ip_colocation_factor_threshold: 8.0,
            ip_colocation_factor_whitelist: ip_colocation_whitelist,
            ..gossipsub::PeerScoreParams::default()
        };
        let peer_score_thresholds = gossipsub::PeerScoreThresholds {
            // With no trusted-bootstrap application score, accepting PX must
            // fail closed. Kademlia carries actual transport addresses.
            accept_px_threshold: 1.0,
            // Trigger recovery only when the current mesh median is negative.
            opportunistic_graft_threshold: 0.0,
            ..gossipsub::PeerScoreThresholds::default()
        };
        gossipsub
            .with_peer_score(peer_score_params, peer_score_thresholds)
            .map_err(|e| format!("gossipsub peer score: {e}"))?;

        // ----------------------------------------------------------------
        // Request-response protocols
        // ----------------------------------------------------------------
        //
        // Network-aware protocol IDs — use the network's protocol_id prefix.
        // This keeps distinct network sync protocols fully isolated.
        let network_profile_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/profile/6", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(10))
                .with_max_concurrent_streams(16),
        );

        let object_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/objects/2", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(OBJECT_REQUEST_TIMEOUT)
                .with_max_concurrent_streams(8),
        );

        let availability_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/availability/1", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(10))
                .with_max_concurrent_streams(16),
        );

        let chain_sync = request_response::Behaviour::new(
            [
                (
                    // New peers negotiate v5 and receive explicit bounded
                    // Busy backpressure from a saturated header server.
                    StreamProtocol::try_from_owned(format!("{}/sync/headers/5", protocol_id))?,
                    ProtocolSupport::Full,
                ),
                (
                    // v2.0.1 already carries the same canonical headers and
                    // exact retained-object inventory. Keep v4 as a fallback
                    // so transport improvements do not split mainnet.
                    StreamProtocol::try_from_owned(format!("{}/sync/headers/4", protocol_id))?,
                    ProtocolSupport::Full,
                ),
            ],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(30))
                .with_max_concurrent_streams(8),
        );

        let history_step_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/history-step/1", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                // A legal terminal is almost 1 MiB. Ten seconds was shorter
                // than an ordinary residential path needs and caused a
                // verified header staging pass to be thrown away mid-sync.
                .with_request_timeout(Duration::from_secs(60))
                .with_max_concurrent_streams(4),
        );

        // Manifest v7 carries only fixed metadata and <=64 page identities.
        let state_manifest_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/manifest/7", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(30))
                .with_max_concurrent_streams(8),
        );

        let manifest_page_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/manifest-page/1", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(30))
                .with_max_concurrent_streams(8),
        );

        // Segment: each response is ~3 MB; 60s per segment is generous.
        // The server cap bounds aggregate inbound work from concurrent peers;
        // one snapshot client uses a single transfer lane.
        let state_segment_sync = request_response::Behaviour::new(
            [(
                // v3 additionally echoes the exact snapshot boundary in every
                // response, while retaining pre-allocation length validation.
                StreamProtocol::try_from_owned(format!("{}/sync/segment/5", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                .with_request_timeout(Duration::from_secs(60))
                .with_max_concurrent_streams(8),
        );

        // Mempool exchange v3 keeps the bounded pull used on peer connect and
        // adds one length-delimited direct push for reliable transaction relay
        // before a small network's gossipsub mesh has formed.
        let mempool_sync = request_response::Behaviour::new(
            [(
                StreamProtocol::try_from_owned(format!("{}/sync/mempool/3", protocol_id))?,
                ProtocolSupport::Full,
            )],
            request_response::Config::default()
                // A full bounded response is 16 MiB; permit ordinary
                // residential links to complete without weakening byte caps.
                .with_request_timeout(Duration::from_secs(30))
                // Pulls and a small bounded direct relay fanout may overlap.
                // Request decoding and response bytes remain process-globally
                // governed by the shared inbound/outbound budgets.
                .with_max_concurrent_streams(8),
        );

        let client_object_sync = Toggle::from(if client_objects {
            Some(crate::client_object_codec::client_object_behaviour(
                protocol_id,
            )?)
        } else {
            None
        });

        // ----------------------------------------------------------------
        // Kademlia DHT
        // ----------------------------------------------------------------
        //
        // Network-isolated: each chain gets its own protocol ID so distinct
        // networks never pollute each other's routing tables.
        //
        // KBucketInserts::OnConnected: only insert peers we actually have
        // open connections to. This prevents phantom entries from stale
        // `FIND_NODE` responses from filling the table.
        let kad_protocol = StreamProtocol::try_from_owned(format!("{}/kad/1.0.0", protocol_id))?;
        let mut kad_cfg = kad::Config::new(kad_protocol);
        kad_cfg
            // Discovery is paced by the outer topology controller. The
            // library default additionally starts a complete multi-bucket
            // bootstrap every five minutes; that duplicates the bounded
            // random lookup below and can create a relay circuit wave.
            .set_periodic_bootstrap_interval(None)
            .set_replication_factor(std::num::NonZeroUsize::new(20).unwrap())
            // One probe at a time is enough because every fresh node already
            // has two independent bootstrap paths. It also lets the outer
            // topology controller stop the lookup as soon as two ordinary
            // neighbours complete the four-peer mesh, before a relay wave can
            // fan out to the rest of the returned routing table.
            .set_parallelism(std::num::NonZeroUsize::new(1).unwrap())
            .set_query_timeout(Duration::from_secs(60))
            // Only insert peers into the routing table when we have an
            // established connection (not from hearsay in FIND_NODE responses).
            .set_kbucket_inserts(kad::BucketInserts::OnConnected);
        let kad_store = kad::store::MemoryStore::new(key.public().to_peer_id());
        let mut kad = kad::Behaviour::with_config(key.public().to_peer_id(), kad_store, kad_cfg);
        // Start in server mode: respond to Kademlia queries from other nodes.
        // Client mode would only query, not serve — wrong for a full node.
        kad.set_mode(Some(kad::Mode::Server));

        // ----------------------------------------------------------------
        // mDNS (LAN discovery)
        // ----------------------------------------------------------------
        //
        // Broadcasts UDP packets on every interface and dials whatever
        // answers. That is what makes a local cluster zero-config, and it is
        // also why it is off by default: on a VPS the "local network" is the
        // provider's segment, shared with other tenants who never agreed to
        // receive a query a minute. Enable it deliberately, on a LAN you own.
        let mdns = if lan_discovery {
            libp2p::swarm::behaviour::toggle::Toggle::from(Some(mdns::tokio::Behaviour::new(
                mdns::Config {
                    // Re-query every 60s so long-lived LANs stay connected.
                    query_interval: Duration::from_secs(60),
                    ..Default::default()
                },
                key.public().to_peer_id(),
            )?))
        } else {
            libp2p::swarm::behaviour::toggle::Toggle::from(None)
        };

        // ----------------------------------------------------------------
        // Identify
        // ----------------------------------------------------------------
        //
        // Tells connected peers our listen addresses and supported protocols,
        // and our release (`peer_versions::local_agent_version`), read back
        // only to measure adoption before a hardfork. The protocol version
        // string stays "/jetsam/1.0.0": the release is not a compatibility
        // claim, and no peer is judged by it.
        // CRITICAL: the event handler in network.rs MUST call
        //   `kad.add_address(peer_id, addr)` for every listen address
        //   received via `identify::Event::Received`.
        // Without this, Kademlia cannot populate its routing table because
        // the DHT only stores addresses it has been explicitly told about.
        let identify = identify::Behaviour::new(
            identify::Config::new("/jetsam/1.0.0".into(), key.public())
                .with_agent_version(crate::peer_versions::local_agent_version())
                .with_push_listen_addr_updates(true)
                // Re-identify periodically so address changes propagate.
                .with_interval(Duration::from_secs(300))
                // A guardian announces its onion address (an external
                // address) and never the loopback target it listens on.
                .with_hide_listen_addrs(onion_only),
        );

        // Liveness of every connection: the network closes a connection whose
        // pings fail (libp2p-ping reports the second failure in a row).
        let ping = ping::Behaviour::new(
            ping::Config::new()
                .with_interval(PING_INTERVAL)
                .with_timeout(PING_TIMEOUT),
        );

        // ----------------------------------------------------------------
        // NAT traversal: relay client + DCUtR
        // ----------------------------------------------------------------
        // DCUtR: coordinates simultaneous dial attempts between two NAT'd
        // nodes connected through a relay, upgrading to a direct connection.
        let relay_client = Toggle::from(relay_client);
        let dcutr =
            Toggle::from((!onion_only).then(|| dcutr::Behaviour::new(key.public().to_peer_id())));

        // UPnP: only a node that does NOT already declare a routable address
        // has anything to ask a router for. `serve_relay` is exactly that
        // signal, so the two are mutually exclusive by construction.
        // A node that advertises a public address has no router to ask, so it
        // never needed this. Everyone else does, and the operator can still
        // refuse: some routers answer UPnP badly, and some networks forbid it.
        let upnp = Toggle::from(
            (upnp_enabled && !serve_relay).then(upnp::tokio::Behaviour::default),
        );

        // AutoNAT client: peers dial us back, and the answer tells us whether
        // the mapping above (or a manual port forward) actually works. The
        // defaults probe rarely enough to cost nothing on a small network.
        let autonat = Toggle::from((!onion_only).then(|| {
            autonat::Behaviour::new(
                key.public().to_peer_id(),
                autonat::Config {
                    // A young network has few servers; asking three of them keeps
                    // one unlucky peer from deciding our reachability alone.
                    confidence_max: 3,
                    ..autonat::Config::default()
                },
            )
        }));
        let relay_server = serve_relay
            .then(|| {
                let mut relay_server = relay::Behaviour::new(
                    key.public().to_peer_id(),
                    relay::Config {
                        max_reservations: background_capacity.relay_max_reservations(),
                        max_reservations_per_peer:
                            crate::resource_profile::relay_018_per_peer_config(1),
                        // Relay is an auxiliary reachability path, not the
                        // bulk-data backbone. A small per-node cap protects
                        // ordinary public nodes while capacity grows with
                        // their number.
                        max_circuits: background_capacity.relay_max_circuits(),
                        max_circuits_per_peer: crate::resource_profile::relay_018_per_peer_config(
                            background_capacity.relay_max_circuits_per_peer(),
                        ),
                        max_circuit_duration: Duration::from_secs(5 * 60),
                        // A client that cannot complete DCUtR must still
                        // sustain the declared 256 KiB/s minimum for the
                        // complete five-minute circuit lifetime.
                        max_circuit_bytes: 80 * 1024 * 1024,
                        ..relay::Config::default()
                    },
                );
                // libp2p-relay 0.22 serves the hop protocol only once an
                // external address is confirmed, unless told otherwise. A node
                // that declares a public address has always served it from the
                // start, as with libp2p-relay 0.19: keep it so.
                relay_server.set_status(Some(relay::Status::Enable));
                relay_server
            })
            .into();

        // ----------------------------------------------------------------
        // Connection limits
        // ----------------------------------------------------------------
        //
        // Enforced at the swarm level before any behaviour receives events.
        // Substrate defaults: 100 in / 25 out.  We use slightly higher
        // values because public nodes also serve bounded snapshot and proof
        // objects over request-response streams.
        let connection_limits = connection_limits::Behaviour::new(
            connection_limits::ConnectionLimits::default()
                .with_max_established_incoming(Some(128))
                .with_max_established_outgoing(Some(64))
                .with_max_pending_incoming(Some(64))
                .with_max_pending_outgoing(Some(32))
                // Simultaneous dials and direct/relay upgrades can briefly
                // require two paths. More paths from one identity must not be
                // able to consume a node's connection budget.
                .with_max_established_per_peer(Some(2)),
        );

        Ok(Self {
            inbound_gate: InboundGate::default(),
            connection_limits,
            refused_seed_dials: RefusedSeedDials::default(),
            gossipsub,
            network_profile_sync,
            object_sync,
            availability_sync,
            chain_sync,
            history_step_sync,
            kad,
            mdns,
            identify,
            ping,
            relay_client,
            relay_server,
            dcutr,
            upnp,
            autonat,
            state_manifest_sync,
            manifest_page_sync,
            state_segment_sync,
            mempool_sync,
            client_object_sync,
        })
    }
}

/// Seeds proven on a refused branch: no behaviour dials them; their own connections are left alone.
#[derive(Default)]
pub struct RefusedSeedDials {
    peers: HashSet<libp2p::PeerId>,
}

impl RefusedSeedDials {
    pub fn set(&mut self, peers: HashSet<libp2p::PeerId>) {
        self.peers = peers;
    }
}

impl NetworkBehaviour for RefusedSeedDials {
    type ConnectionHandler = libp2p::swarm::dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_established_inbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        _: libp2p::PeerId,
        _: &libp2p::Multiaddr,
        _: &libp2p::Multiaddr,
    ) -> Result<libp2p::swarm::THandler<Self>, libp2p::swarm::ConnectionDenied> {
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        peer: Option<libp2p::PeerId>,
        _: &[libp2p::Multiaddr],
        _: libp2p::core::Endpoint,
    ) -> Result<Vec<libp2p::Multiaddr>, libp2p::swarm::ConnectionDenied> {
        match peer {
            Some(peer) if self.peers.contains(&peer) => Err(libp2p::swarm::ConnectionDenied::new(
                std::io::Error::other("seed on a refused branch"),
            )),
            _ => Ok(Vec::new()),
        }
    }

    fn handle_established_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        _: libp2p::PeerId,
        _: &libp2p::Multiaddr,
        _: libp2p::core::Endpoint,
        _: libp2p::core::transport::PortUse,
    ) -> Result<libp2p::swarm::THandler<Self>, libp2p::swarm::ConnectionDenied> {
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, _: libp2p::swarm::FromSwarm) {}

    fn on_connection_handler_event(
        &mut self,
        _: libp2p::PeerId,
        _: libp2p::swarm::ConnectionId,
        event: libp2p::swarm::THandlerOutEvent<Self>,
    ) {
        match event {}
    }

    fn poll(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<libp2p::swarm::ToSwarm<Self::ToSwarm, libp2p::swarm::THandlerInEvent<Self>>>
    {
        std::task::Poll::Pending
    }
}

/// Half-open inbound handshakes one public source IP may hold at once
/// (audit 2026-11-10, P-1). `connection_limits` counts pending inbound
/// connections without looking at their source, so 64 sockets from one host
/// that never finish Noise used to refuse every honest newcomer.
pub(crate) const MAX_PENDING_INBOUND_PER_IP: usize = 4;

/// How long a penalized peer, and the public IP it reached us from directly,
/// is refused (audit 2026-11-10, P-6).
pub(crate) const PEER_BAN_DURATION: Duration = Duration::from_secs(5 * 60);

/// Per-source admission placed before `connection_limits`.
///
/// Only a globally routable IP on a direct path is counted or banned: every
/// onion session arrives from the local Tor process (loopback), a LAN or test
/// cluster shares private addresses, and a relayed session carries no IP of
/// its own. Those paths keep exactly the limits they had.
#[derive(Default)]
pub struct InboundGate {
    pending: std::collections::HashMap<libp2p::swarm::ConnectionId, IpAddr>,
    pending_per_ip: std::collections::HashMap<IpAddr, usize>,
    banned_ips: std::collections::HashMap<IpAddr, std::time::Instant>,
    banned_peers: std::collections::HashMap<libp2p::PeerId, std::time::Instant>,
}

impl InboundGate {
    /// The IP an inbound path is counted against, if any.
    fn direct_public_source(remote_addr: &libp2p::Multiaddr) -> Option<IpAddr> {
        if remote_addr
            .iter()
            .any(|protocol| matches!(protocol, libp2p::multiaddr::Protocol::P2pCircuit))
        {
            return None;
        }
        crate::peer_diversity::public_ip(remote_addr)
    }

    pub(crate) fn admit_pending(
        &mut self,
        connection_id: libp2p::swarm::ConnectionId,
        remote_addr: &libp2p::Multiaddr,
        now: std::time::Instant,
    ) -> Result<(), &'static str> {
        let Some(ip) = Self::direct_public_source(remote_addr) else {
            return Ok(());
        };
        if self.is_ip_banned(ip, now) {
            return Err("penalized source address");
        }
        let pending = self.pending_per_ip.get(&ip).copied().unwrap_or(0);
        if pending >= MAX_PENDING_INBOUND_PER_IP {
            return Err("too many pending handshakes from one address");
        }
        self.pending_per_ip.insert(ip, pending + 1);
        self.pending.insert(connection_id, ip);
        Ok(())
    }

    fn release_pending(&mut self, connection_id: libp2p::swarm::ConnectionId) {
        let Some(ip) = self.pending.remove(&connection_id) else {
            return;
        };
        if let Some(count) = self.pending_per_ip.get_mut(&ip) {
            *count -= 1;
            if *count == 0 {
                self.pending_per_ip.remove(&ip);
            }
        }
    }

    /// Refuse `peer` on every path, and the public IPs it reached us from
    /// directly, until `now + PEER_BAN_DURATION`.
    pub(crate) fn ban(
        &mut self,
        peer: libp2p::PeerId,
        direct_ips: impl IntoIterator<Item = IpAddr>,
        now: std::time::Instant,
    ) {
        // Bans only grow through penalties; expired ones go on every new one.
        self.banned_peers.retain(|_, until| *until > now);
        self.banned_ips.retain(|_, until| *until > now);
        let until = now + PEER_BAN_DURATION;
        self.banned_peers.insert(peer, until);
        for ip in direct_ips {
            if crate::peer_diversity::public_ip(&libp2p::Multiaddr::from(ip)).is_some() {
                self.banned_ips.insert(ip, until);
            }
        }
    }

    pub(crate) fn is_peer_banned(&mut self, peer: libp2p::PeerId, now: std::time::Instant) -> bool {
        match self.banned_peers.get(&peer) {
            Some(until) if *until > now => true,
            Some(_) => {
                self.banned_peers.remove(&peer);
                false
            }
            None => false,
        }
    }

    fn is_ip_banned(&mut self, ip: IpAddr, now: std::time::Instant) -> bool {
        match self.banned_ips.get(&ip) {
            Some(until) if *until > now => true,
            Some(_) => {
                self.banned_ips.remove(&ip);
                false
            }
            None => false,
        }
    }

    fn refuse(reason: &'static str) -> libp2p::swarm::ConnectionDenied {
        libp2p::swarm::ConnectionDenied::new(std::io::Error::other(reason))
    }
}

impl NetworkBehaviour for InboundGate {
    type ConnectionHandler = libp2p::swarm::dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: libp2p::swarm::ConnectionId,
        _: &libp2p::Multiaddr,
        remote_addr: &libp2p::Multiaddr,
    ) -> Result<(), libp2p::swarm::ConnectionDenied> {
        self.admit_pending(connection_id, remote_addr, std::time::Instant::now())
            .map_err(Self::refuse)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: libp2p::swarm::ConnectionId,
        peer: libp2p::PeerId,
        _: &libp2p::Multiaddr,
        remote_addr: &libp2p::Multiaddr,
    ) -> Result<libp2p::swarm::THandler<Self>, libp2p::swarm::ConnectionDenied> {
        self.release_pending(connection_id);
        let now = std::time::Instant::now();
        if self.is_peer_banned(peer, now)
            || Self::direct_public_source(remote_addr).is_some_and(|ip| self.is_ip_banned(ip, now))
        {
            return Err(Self::refuse("penalized peer"));
        }
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        peer: Option<libp2p::PeerId>,
        _: &[libp2p::Multiaddr],
        _: libp2p::core::Endpoint,
    ) -> Result<Vec<libp2p::Multiaddr>, libp2p::swarm::ConnectionDenied> {
        match peer {
            Some(peer) if self.is_peer_banned(peer, std::time::Instant::now()) => {
                Err(Self::refuse("penalized peer"))
            }
            _ => Ok(Vec::new()),
        }
    }

    fn handle_established_outbound_connection(
        &mut self,
        _: libp2p::swarm::ConnectionId,
        peer: libp2p::PeerId,
        _: &libp2p::Multiaddr,
        _: libp2p::core::Endpoint,
        _: libp2p::core::transport::PortUse,
    ) -> Result<libp2p::swarm::THandler<Self>, libp2p::swarm::ConnectionDenied> {
        if self.is_peer_banned(peer, std::time::Instant::now()) {
            return Err(Self::refuse("penalized peer"));
        }
        Ok(libp2p::swarm::dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, event: libp2p::swarm::FromSwarm) {
        // Every pending inbound connection ends in exactly one of these: the
        // established path (handled above) or a listen failure, including a
        // denial by a behaviour placed after this one.
        if let libp2p::swarm::FromSwarm::ListenFailure(failure) = event {
            self.release_pending(failure.connection_id);
        }
    }

    fn on_connection_handler_event(
        &mut self,
        _: libp2p::PeerId,
        _: libp2p::swarm::ConnectionId,
        event: libp2p::swarm::THandlerOutEvent<Self>,
    ) {
        match event {}
    }

    fn poll(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<libp2p::swarm::ToSwarm<Self::ToSwarm, libp2p::swarm::THandlerInEvent<Self>>>
    {
        std::task::Poll::Pending
    }
}

/// Topic score for the block topic (audit 2026-11-10, P-6).
///
/// Without topic parameters a `Reject` cost the forwarder nothing. Only the
/// invalid-delivery term is used, and the reactor rejects a message only when
/// its signed author handed it over directly and its bytes alone condemn it
/// (it does not decode, or a header misses its own proof-of-work target).
/// The delivery-rate terms stay off: on a young network with one block every
/// few minutes they would punish quiet honest neighbours.
pub(crate) fn jetsam_topic_score_params() -> gossipsub::TopicScoreParams {
    gossipsub::TopicScoreParams {
        topic_weight: 1.0,
        time_in_mesh_weight: 0.0,
        first_message_deliveries_weight: 0.0,
        mesh_message_deliveries_weight: 0.0,
        mesh_failure_penalty_weight: 0.0,
        // Per one-second decay interval, one rejected message keeps its
        // forwarder under the graylist threshold (-80) for about 37 s and
        // under the gossip threshold (-10) for about six minutes; rejections
        // add up quadratically.
        invalid_message_deliveries_weight: -100.0,
        invalid_message_deliveries_decay: 0.997,
        ..gossipsub::TopicScoreParams::default()
    }
}

/// Install [`jetsam_topic_score_params`] on every given topic.
pub(crate) fn apply_topic_scores(
    gossipsub: &mut gossipsub::Behaviour,
    topics: &[gossipsub::IdentTopic],
) -> Result<(), &'static str> {
    for topic in topics {
        gossipsub.set_topic_params(topic.clone(), jetsam_topic_score_params())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::swarm::ConnectionId;
    use libp2p::{Multiaddr, PeerId};
    use std::time::Instant;

    fn addr(value: &str) -> Multiaddr {
        value.parse().unwrap()
    }

    /// P-1: one host used to hold every pending slot of the node.
    #[test]
    fn one_public_ip_holds_at_most_four_pending_inbound_handshakes() {
        let mut gate = InboundGate::default();
        let now = Instant::now();
        let attacker = addr("/ip4/8.8.8.8/tcp/40000");
        for id in 0..MAX_PENDING_INBOUND_PER_IP {
            gate.admit_pending(ConnectionId::new_unchecked(id), &attacker, now)
                .expect("a few concurrent handshakes from one address stay usable");
        }
        assert!(
            gate.admit_pending(ConnectionId::new_unchecked(100), &attacker, now)
                .is_err(),
            "one source IP must not take more pending slots"
        );
        gate.admit_pending(
            ConnectionId::new_unchecked(101),
            &addr("/ip4/9.9.9.9/tcp/40000"),
            now,
        )
        .expect("another source keeps its own budget");

        // A handshake that ends, by success or by failure, gives its slot back.
        gate.release_pending(ConnectionId::new_unchecked(0));
        gate.admit_pending(ConnectionId::new_unchecked(102), &attacker, now)
            .expect("a released slot is reusable");
        gate.release_pending(ConnectionId::new_unchecked(0));
        assert!(
            gate.admit_pending(ConnectionId::new_unchecked(103), &attacker, now)
                .is_err(),
            "releasing the same connection twice frees nothing more"
        );
    }

    /// Onion sessions all come from the local Tor process, LAN clusters share
    /// private addresses and circuits carry no IP: none of them is capped here.
    #[test]
    fn loopback_private_and_relayed_sources_keep_their_pending_budget() {
        let mut gate = InboundGate::default();
        let now = Instant::now();
        let relay = PeerId::random();
        let source = PeerId::random();
        let mut id = 0;
        for remote in [
            addr("/ip4/127.0.0.1/tcp/40000"),
            addr("/ip6/::1/tcp/40000"),
            addr("/ip4/10.0.0.7/tcp/40000"),
            addr(&format!("/p2p/{source}")),
            addr(&format!(
                "/ip4/8.8.8.8/tcp/9700/p2p/{relay}/p2p-circuit/p2p/{source}"
            )),
        ] {
            for _ in 0..(MAX_PENDING_INBOUND_PER_IP * 4) {
                gate.admit_pending(ConnectionId::new_unchecked(id), &remote, now)
                    .unwrap_or_else(|_| panic!("{remote} is not a direct public source"));
                id += 1;
            }
        }
    }

    /// P-6: a penalized peer is refused on every path, and the public IP it
    /// reached us from directly is refused before any handshake, until the
    /// ban expires.
    #[test]
    fn a_penalized_peer_and_its_direct_ip_are_refused_until_the_ban_expires() {
        let mut gate = InboundGate::default();
        let now = Instant::now();
        let peer = PeerId::random();
        let ip: IpAddr = "8.8.4.4".parse().unwrap();
        gate.ban(peer, [ip], now);

        assert!(gate.is_peer_banned(peer, now));
        assert!(!gate.is_peer_banned(PeerId::random(), now));
        assert!(gate
            .admit_pending(
                ConnectionId::new_unchecked(1),
                &addr("/ip4/8.8.4.4/tcp/40000"),
                now
            )
            .is_err());
        gate.admit_pending(
            ConnectionId::new_unchecked(2),
            &addr("/ip4/8.8.4.5/tcp/40000"),
            now,
        )
        .expect("a neighbouring address is not banned");

        let later = now + PEER_BAN_DURATION + Duration::from_secs(1);
        assert!(!gate.is_peer_banned(peer, later), "a ban expires");
        gate.admit_pending(
            ConnectionId::new_unchecked(3),
            &addr("/ip4/8.8.4.4/tcp/40000"),
            later,
        )
        .expect("an expired IP ban admits again");
    }

    /// P-6: never ban a shared non-public source (all onion peers, a LAN).
    #[test]
    fn a_ban_never_covers_a_loopback_or_private_address() {
        let mut gate = InboundGate::default();
        let now = Instant::now();
        gate.ban(
            PeerId::random(),
            ["127.0.0.1".parse().unwrap(), "10.0.0.7".parse().unwrap()],
            now,
        );
        for remote in ["/ip4/127.0.0.1/tcp/40000", "/ip4/10.0.0.7/tcp/40000"] {
            gate.admit_pending(ConnectionId::new_unchecked(9), &addr(remote), now)
                .unwrap_or_else(|_| panic!("{remote} must stay admissible"));
            gate.release_pending(ConnectionId::new_unchecked(9));
        }
    }

    /// P-6: a `Reject` graylists its forwarder at once, the penalty fades,
    /// and no delivery-rate term can punish a quiet honest neighbour.
    #[test]
    fn one_rejected_message_graylists_its_forwarder_for_a_while() {
        let params = jetsam_topic_score_params();
        params.validate().expect("valid topic parameters");
        let thresholds = gossipsub::PeerScoreThresholds::default();
        let score_after = |invalid: f64, seconds: i32| {
            let counter = invalid * params.invalid_message_deliveries_decay.powi(seconds);
            params.topic_weight * params.invalid_message_deliveries_weight * counter * counter
        };
        assert!(score_after(1.0, 0) <= thresholds.graylist_threshold);
        assert!(score_after(1.0, 20) <= thresholds.graylist_threshold);
        assert!(score_after(1.0, 600) > thresholds.gossip_threshold);
        assert_eq!(params.mesh_message_deliveries_weight, 0.0);
        assert_eq!(params.mesh_failure_penalty_weight, 0.0);
        assert_eq!(params.first_message_deliveries_weight, 0.0);
        assert_eq!(params.time_in_mesh_weight, 0.0);
    }

    #[test]
    fn topic_scores_are_installed_on_every_given_topic() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let mut behaviour = NodeBehaviour::onion_only(
            &key,
            "/jetsam/test/1.0.0",
            BackgroundCapacity::Full,
            false,
            false,
        )
        .unwrap();
        let blocks = gossipsub::IdentTopic::new("/jetsam/test/blocks/1");
        let txs = gossipsub::IdentTopic::new("/jetsam/test/txs/1");
        apply_topic_scores(&mut behaviour.gossipsub, &[blocks.clone(), txs.clone()]).unwrap();
        for topic in [&blocks, &txs] {
            let params = behaviour
                .gossipsub
                .get_topic_params(topic)
                .expect("topic parameters installed");
            assert!(params.invalid_message_deliveries_weight < 0.0);
        }
    }
}
