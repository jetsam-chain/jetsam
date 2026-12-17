// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4 liveness (private rehearsal, 17/12, R = 128): a 1.7.3 miner alone
//! mined R − 1. The 1.7.4 nodes, still at R − 2, closed it the moment they
//! learned that header and refused every answer it gave from then on: nobody
//! else held the body of R − 1, and they stalled at 126 for good while the
//! 1.7.3 branch went on to 145.
//!
//! Read through the real P2P reactor (`P2PNetwork::start`) on loopback, with
//! peers built on the production behaviour that announce a release: what an
//! outdated peer hands over up to R − 1 (valid under both rules) reaches the
//! node, whatever the heights around it; nothing it hands over past R − 1
//! does — not as a header answer, not as a pushed announcement, not as a
//! gossiped one, not as a state manifest — so it can neither become the
//! node's selected tip nor raise the network height the gate reads. Only on
//! the public profile, where R is armed.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use jetsam_chain::block_header::{block_id, semantic_header_id};
use jetsam_chain::consensus::genesis_header;
use jetsam_chain::storage::MdbxChainContext;
use jetsam_mempool::{AsyncMempool, ChainView, MempoolConfig};
use jetsam_p2p::availability_codec::{AvailabilityRequest, AvailabilityResponse};
use jetsam_p2p::behaviour::{NodeBehaviour, NodeBehaviourEvent};
use jetsam_p2p::header_protocol::{HeaderAnnouncement, HeaderInventoryRecord, ProviderFlags};
use jetsam_p2p::network::NetworkEvent;
use jetsam_p2p::network_profile::{NetworkProfile, NetworkProfileResponse};
use jetsam_p2p::object_protocol::{
    BlockBodyClaimId, BlockBodyObjectId, ChainPoint, DataResponseStatus, TerminalClaimId,
    TerminalObjectId,
};
use jetsam_p2p::protocol::{
    GetHeadersResponse, GetStateManifestHeader, SnapshotManifestPageRef,
    SNAPSHOT_MANIFEST_DESCRIPTOR_BYTES, SNAPSHOT_MANIFEST_FORMAT_VERSION,
    SNAPSHOT_MANIFEST_PAGE_HEADER_BYTES,
};
use jetsam_p2p::{
    BackgroundCapacity, NetworkCommand, NetworkTopics, P2PNetwork, RequestFailureKind,
};
use libp2p::{
    gossipsub, identify, noise, request_response, swarm::SwarmEvent, tcp, yamux, Multiaddr, PeerId,
    SwarmBuilder,
};
use tokio::sync::{mpsc, RwLock};

const PROOF_BANK: [u8; 32] = [0x7A; 32];
const OUTDATED: &str = "jetsam/1.7.3 (v1.6=5760, v1.7=61440)";
const CURRENT: &str = "jetsam/1.7.4 (v1.6=5760, v1.7=61440)";

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn topics() -> NetworkTopics {
    NetworkTopics::for_network_cfg(&jetsam_chain::consensus::NetworkConfig::mainnet())
}

async fn start(directory: &std::path::Path, port: u16) -> P2PNetwork {
    let context = MdbxChainContext::open_or_create(directory).unwrap();
    let view = ChainView::from_mdbx(&context);
    let chain = Arc::new(RwLock::new(context));
    let mempool = AsyncMempool::new(view, MempoolConfig::default());
    let listen: Multiaddr = format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap();
    let (network, _task) = P2PNetwork::start(
        vec![listen],
        Vec::new(),
        chain,
        mempool,
        topics(),
        PROOF_BANK,
        directory.to_path_buf(),
        BackgroundCapacity::Full,
        false,
        false,
        None,
    )
    .unwrap();
    network
}

/// A header of height `height`; nothing about it is valid but its shape (the
/// reactor judges releases and heights, the node judges blocks).
fn header_at(height: u64) -> jetsam_chain::BlockHeader {
    let mut header = genesis_header();
    header.height = height;
    header.prev_block_hash = [height as u8; 32];
    header.nonce = u128::from(height);
    header
}

fn announcement_at(height: u64) -> HeaderAnnouncement {
    let header = header_at(height);
    HeaderAnnouncement {
        header,
        body: BlockBodyObjectId {
            claim: BlockBodyClaimId {
                height,
                block_hash: block_id(&header),
            },
            byte_digest: [7; 32],
            encoded_len: 64,
        },
        terminal: TerminalObjectId {
            claim: TerminalClaimId {
                height,
                semantic_header_id: semantic_header_id(&header),
                proof_class: 0,
            },
            byte_digest: [8; 32],
            encoded_len: 512,
        },
        providers: ProviderFlags::new(true, true, false),
    }
}

/// A state manifest of one segment whose boundary is `tip` and bridge tip
/// `bridge`: canonical in shape (the codec checks it on the wire) and
/// sealed, so a node that takes it goes on to ask the peer that served it
/// for its descriptor page.
fn manifest_at(tip: u64, bridge: u64) -> GetStateManifestHeader {
    let (tip_hash, cumulative_chainwork) = ([0xC1; 32], [1; 32]);
    // A bridge tip past the boundary carries more work; at it, the same.
    let (bridge_tip_hash, bridge_cumulative_chainwork) = if bridge > tip {
        ([0xC3; 32], [2; 32])
    } else {
        (tip_hash, cumulative_chainwork)
    };
    let mut manifest = GetStateManifestHeader {
        tip_height: tip,
        tip_hash,
        cumulative_chainwork,
        format_version: SNAPSHOT_MANIFEST_FORMAT_VERSION,
        state_root: [0xC2; 32],
        log_slots: 1,
        active_slot_count: 1,
        alloc_counter: 1,
        eff_log: 1,
        bridge_tip_height: bridge,
        bridge_tip_hash,
        bridge_cumulative_chainwork,
        segment_count: 1,
        descriptor_pages: vec![SnapshotManifestPageRef {
            page_index: 0,
            byte_digest: [0xC4; 32],
            encoded_len: (SNAPSHOT_MANIFEST_PAGE_HEADER_BYTES + SNAPSHOT_MANIFEST_DESCRIPTOR_BYTES)
                as u32,
            descriptor_count: 1,
        }],
        ..Default::default()
    };
    assert!(manifest.seal_manifest_digest());
    manifest
}

enum Push {
    /// A direct availability announcement to the node that dialed it.
    Direct(HeaderAnnouncement),
    /// The same on the blocks topic, published until the mesh takes it.
    Gossip(HeaderAnnouncement),
}

/// A peer with the production behaviour announcing `agent`. It answers the
/// network-profile handshake, answers every header request with the
/// requested heights (and a snapshot boundary at `boundary_height`), serves
/// the state manifest set in `manifest` (boundary, bridge tip) and reports
/// the boundary of every descriptor page it is asked for, and pushes what it
/// is handed.
struct Peer {
    id: PeerId,
    port: u16,
    push: mpsc::UnboundedSender<Push>,
    direct_answers: mpsc::UnboundedReceiver<AvailabilityResponse>,
    manifest: Arc<std::sync::Mutex<(u64, u64)>>,
    manifest_pages: mpsc::UnboundedReceiver<u64>,
}

async fn spawn_peer(agent: &str, boundary_height: u64) -> Peer {
    let protocol_id = topics().protocol_id;
    let agent = agent.to_string();
    let mut swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_tcp(
            tcp::Config::default().nodelay(true),
            noise::Config::new,
            yamux::Config::default,
        )
        .unwrap()
        .with_dns()
        .unwrap()
        .with_relay_client(noise::Config::new, yamux::Config::default)
        .unwrap()
        .with_behaviour(move |key, relay_client| {
            let mut behaviour = NodeBehaviour::new(
                key,
                &protocol_id,
                relay_client,
                BackgroundCapacity::Full,
                false,
                false,
                false,
                false,
                false,
            )?;
            behaviour.identify = identify::Behaviour::new(
                identify::Config::new("/jetsam/1.0.0".into(), key.public())
                    .with_agent_version(agent),
            );
            Ok(behaviour)
        })
        .unwrap()
        .with_swarm_config(|cfg| cfg.with_idle_connection_timeout(Duration::from_secs(300)))
        .build();
    let port = free_port();
    swarm
        .listen_on(format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap())
        .unwrap();
    let blocks = gossipsub::IdentTopic::new(topics().blocks);
    swarm.behaviour_mut().gossipsub.subscribe(&blocks).unwrap();
    let id = *swarm.local_peer_id();
    let (push, mut pushes) = mpsc::unbounded_channel::<Push>();
    let (answer, direct_answers) = mpsc::unbounded_channel();
    let manifest = Arc::new(std::sync::Mutex::new((0, 0)));
    let served = Arc::clone(&manifest);
    let (page_asked, manifest_pages) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut node = None;
        let mut gossip_pending = Vec::new();
        let mut retry = tokio::time::interval(Duration::from_millis(300));
        loop {
            tokio::select! {
                event = swarm.select_next_some() => match event {
                    SwarmEvent::ConnectionEstablished { peer_id, .. } => node = Some(peer_id),
                    SwarmEvent::Behaviour(NodeBehaviourEvent::NetworkProfileSync(
                        request_response::Event::Message {
                            message: request_response::Message::Request { channel, .. },
                            ..
                        },
                    )) => {
                        let _ = swarm.behaviour_mut().network_profile_sync.send_response(
                            channel,
                            NetworkProfileResponse {
                                profile: NetworkProfile::for_proof_bank(PROOF_BANK),
                            },
                        );
                    }
                    SwarmEvent::Behaviour(NodeBehaviourEvent::ChainSync(
                        request_response::Event::Message {
                            message: request_response::Message::Request { request, channel, .. },
                            ..
                        },
                    )) => {
                        let records = (request.start_height
                            ..request.start_height + u64::from(request.count))
                            .map(|height| HeaderInventoryRecord::header_only(header_at(height)))
                            .collect();
                        let _ = swarm.behaviour_mut().chain_sync.send_response(
                            channel,
                            GetHeadersResponse {
                                status: DataResponseStatus::Ready,
                                records,
                                snapshot_boundary: Some(ChainPoint {
                                    height: boundary_height,
                                    hash: [0xB0; 32],
                                }),
                            },
                        );
                    }
                    SwarmEvent::Behaviour(NodeBehaviourEvent::AvailabilitySync(
                        request_response::Event::Message {
                            message: request_response::Message::Response { response, .. },
                            ..
                        },
                    )) => {
                        let _ = answer.send(response);
                    }
                    SwarmEvent::Behaviour(NodeBehaviourEvent::StateManifestSync(
                        request_response::Event::Message {
                            message: request_response::Message::Request { channel, .. },
                            ..
                        },
                    )) => {
                        let (tip, bridge) = *served.lock().unwrap();
                        let _ = swarm
                            .behaviour_mut()
                            .state_manifest_sync
                            .send_response(channel, manifest_at(tip, bridge));
                    }
                    SwarmEvent::Behaviour(NodeBehaviourEvent::ManifestPageSync(
                        request_response::Event::Message {
                            message: request_response::Message::Request { request, .. },
                            ..
                        },
                    )) => {
                        let _ = page_asked.send(request.object.snapshot.boundary.height);
                    }
                    _ => {}
                },
                Some(next) = pushes.recv() => match next {
                    Push::Direct(announcement) => {
                        let node = node.expect("the node dialed this peer");
                        swarm
                            .behaviour_mut()
                            .availability_sync
                            .send_request(&node, AvailabilityRequest { announcement });
                    }
                    Push::Gossip(announcement) => gossip_pending.push(announcement),
                },
                _ = retry.tick() => {
                    gossip_pending.retain(|announcement: &HeaderAnnouncement| {
                        swarm
                            .behaviour_mut()
                            .gossipsub
                            .publish(blocks.clone(), announcement.encode().unwrap().to_vec())
                            .is_err()
                    });
                }
            }
        }
    });
    Peer {
        id,
        port,
        push,
        direct_answers,
        manifest,
        manifest_pages,
    }
}

/// A fresh node connected to `peer`, its version recorded and its profile
/// verified: a dispatchable header source.
async fn connected_node(
    directory: &std::path::Path,
    peer: &Peer,
) -> (P2PNetwork, jetsam_p2p::NetworkEventReceiver) {
    let node = start(directory, free_port()).await;
    let mut events = node.subscribe();
    node.dial(format!("/ip4/127.0.0.1/tcp/{}", peer.port).parse().unwrap())
        .await;
    tokio::time::timeout(Duration::from_secs(120), async {
        loop {
            if let Ok(NetworkEvent::PeerConnected {
                peer: connected, ..
            }) = events.recv().await
            {
                if connected == peer.id {
                    return;
                }
            }
        }
    })
    .await
    .expect("the peer is admitted");
    assert!(
        verified(&node, peer.id).await,
        "the peer's profile is verified"
    );
    (node, events)
}

/// Whether `peer` is connected with its profile verified (waits for it up to
/// two minutes, as the handshake takes).
async fn verified(node: &P2PNetwork, peer: PeerId) -> bool {
    tokio::time::timeout(Duration::from_secs(120), async {
        loop {
            let observed = P2PNetwork::peer_versions_via(&node.cmd_tx)
                .await
                .expect("the reactor answers");
            if observed.iter().any(|entry| {
                entry.peer_id == peer.to_string() && entry.connected && entry.profile_verified
            }) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .is_ok()
}

async fn still_connected(node: &P2PNetwork, peer: PeerId) -> bool {
    P2PNetwork::peer_versions_via(&node.cmd_tx)
        .await
        .expect("the reactor answers")
        .iter()
        .any(|entry| entry.peer_id == peer.to_string() && entry.connected)
}

/// Whether `peer` is kept: the node reports no disconnect of it for two
/// seconds and still counts it connected. The connection table alone can
/// miss a drop: the node may dial the dropped peer again at once.
async fn kept(
    node: &P2PNetwork,
    events: &mut jetsam_p2p::NetworkEventReceiver,
    peer: PeerId,
) -> bool {
    let dropped = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Ok(NetworkEvent::PeerDisconnected(disconnected)) = events.recv().await {
                if disconnected == peer {
                    return;
                }
            }
        }
    })
    .await
    .is_ok();
    !dropped && still_connected(node, peer).await
}

/// The answer the node gets to a header request to `peer`: the heights it
/// takes and the snapshot boundary, or `None` when the answer is refused.
async fn header_answer(
    node: &P2PNetwork,
    events: &mut jetsam_p2p::NetworkEventReceiver,
    peer: PeerId,
    start_height: u64,
    count: u16,
) -> Option<(Vec<u64>, Option<u64>)> {
    node.cmd_tx
        .send(NetworkCommand::FetchHeaders {
            peer,
            start_height,
            count,
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            match events.recv().await {
                Ok(NetworkEvent::HeaderInventoryBatch {
                    from,
                    records,
                    snapshot_boundary,
                }) if from == peer => {
                    return Some((
                        records.iter().map(|record| record.header.height).collect(),
                        snapshot_boundary.map(|boundary| boundary.height),
                    ));
                }
                Ok(NetworkEvent::HeadersRequestFailed { from, .. }) if from == peer => return None,
                _ => {}
            }
        }
    })
    .await
    .expect("the header request is answered")
}

/// Whether the node takes the state manifest `peer` serves at boundary `tip`
/// and bridge tip `bridge`: taken, it asks the peer for the manifest's
/// descriptor page; refused, the request fails and no page is asked for.
async fn manifest_taken(
    node: &P2PNetwork,
    events: &mut jetsam_p2p::NetworkEventReceiver,
    peer: &mut Peer,
    generation: u64,
    tip: u64,
    bridge: u64,
) -> bool {
    *peer.manifest.lock().unwrap() = (tip, bridge);
    node.cmd_tx
        .send(NetworkCommand::RequestStateManifest {
            generation,
            peer: peer.id,
            requester_height: 0,
            requested_manifest_digest: [0; 32],
        })
        .await
        .unwrap();
    if let Ok(Some(height)) =
        tokio::time::timeout(Duration::from_secs(5), peer.manifest_pages.recv()).await
    {
        assert_eq!(height, tip, "the page asked for is the served manifest's");
        return true;
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(NetworkEvent::StateManifestRequestFailed {
                generation: failed,
                from,
                kind,
                ..
            }) = events.recv().await
            {
                if from == peer.id && failed == generation {
                    assert_eq!(kind, RequestFailureKind::InvalidResponse);
                    return;
                }
            }
        }
    })
    .await
    .expect("the manifest request is answered, and refused");
    false
}

/// The heights of the header announcements from `peer` the node is handed
/// within `window`.
async fn announced_heights(
    events: &mut jetsam_p2p::NetworkEventReceiver,
    peer: PeerId,
    window: Duration,
) -> Vec<u64> {
    let mut heights = Vec::new();
    let _ = tokio::time::timeout(window, async {
        loop {
            if let Ok(NetworkEvent::HeaderAnnouncement {
                from, announcement, ..
            }) = events.recv().await
            {
                if from == peer {
                    heights.push(announcement.header.height);
                }
            }
        }
    })
    .await;
    heights
}

/// (b) An outdated miner raced past R − 1 before this node held it: asked
/// from R − 2, it answers R − 2 … R + 1. The node takes R − 2 and R − 1
/// (valid under both rules; it may be their only source) and nothing past
/// them, nor its snapshot boundary past them; asked from R, nothing at all.
/// Its connection is kept: the gate drops it when this node's own tip reaches
/// R − 1, not on an answer. An up-to-date peer's same answer is taken whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_outdated_peers_header_answer_is_taken_up_to_r_minus_one_and_cut_there() {
    let Some(r) = jetsam_chain::consensus::params::V1_7_4_ACTIVATION_HEIGHT else {
        return;
    };
    let outdated = spawn_peer(OUTDATED, r + 8).await;
    let node_dir = tempfile::tempdir().unwrap();
    let (node, mut events) = connected_node(node_dir.path(), &outdated).await;

    assert_eq!(
        header_answer(&node, &mut events, outdated.id, r - 2, 4).await,
        Some((vec![r - 2, r - 1], None)),
        "an outdated peer's headers are taken up to R - 1 and cut there"
    );
    assert!(
        kept(&node, &mut events, outdated.id).await,
        "its connection is kept"
    );
    assert_eq!(
        header_answer(&node, &mut events, outdated.id, r, 2).await,
        None
    );
    assert!(
        kept(&node, &mut events, outdated.id).await,
        "its connection is kept"
    );

    let current = spawn_peer(CURRENT, r + 8).await;
    let current_dir = tempfile::tempdir().unwrap();
    let (current_node, mut current_events) = connected_node(current_dir.path(), &current).await;
    assert_eq!(
        header_answer(&current_node, &mut current_events, current.id, r - 2, 4).await,
        Some((vec![r - 2, r - 1, r, r + 1], Some(r + 8))),
        "an up-to-date peer's answer is taken whole"
    );
}

/// (a) The outdated miner pushes its blocks to the node: R − 1 is handed on
/// (and accepted), R and past it never are (the node answers busy), so they
/// can neither select a tip nor raise the height the gate reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_outdated_peers_direct_announcement_past_r_minus_one_never_reaches_the_node() {
    let Some(r) = jetsam_chain::consensus::params::V1_7_4_ACTIVATION_HEIGHT else {
        return;
    };
    let mut outdated = spawn_peer(OUTDATED, 0).await;
    let node_dir = tempfile::tempdir().unwrap();
    let (node, mut events) = connected_node(node_dir.path(), &outdated).await;

    for (height, answer) in [
        (r - 1, AvailabilityResponse::Accepted),
        (r, AvailabilityResponse::Busy),
        (r + 1, AvailabilityResponse::Busy),
    ] {
        outdated
            .push
            .send(Push::Direct(announcement_at(height)))
            .unwrap();
        let answered =
            tokio::time::timeout(Duration::from_secs(60), outdated.direct_answers.recv())
                .await
                .expect("the push is answered")
                .unwrap();
        assert_eq!(answered, answer, "{height}");
    }
    assert_eq!(
        announced_heights(&mut events, outdated.id, Duration::from_secs(2)).await,
        vec![r - 1]
    );
    assert!(still_connected(&node, outdated.id).await);
}

/// The same on the blocks topic: R − 1 is handed on, R and past it are not
/// (nor relayed).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_outdated_peers_gossiped_announcement_past_r_minus_one_never_reaches_the_node() {
    let Some(r) = jetsam_chain::consensus::params::V1_7_4_ACTIVATION_HEIGHT else {
        return;
    };
    let outdated = spawn_peer(OUTDATED, 0).await;
    let node_dir = tempfile::tempdir().unwrap();
    let (_node, mut events) = connected_node(node_dir.path(), &outdated).await;

    for height in [r, r + 1, r - 1] {
        outdated
            .push
            .send(Push::Gossip(announcement_at(height)))
            .unwrap();
    }
    // R − 1 is published last: once it arrived, the two before it had their
    // turn on the same mesh.
    let mut heights = Vec::new();
    tokio::time::timeout(Duration::from_secs(120), async {
        while !heights.contains(&(r - 1)) {
            heights
                .extend(announced_heights(&mut events, outdated.id, Duration::from_secs(1)).await);
        }
    })
    .await
    .expect("the gossiped R - 1 reaches the node");
    heights.extend(announced_heights(&mut events, outdated.id, Duration::from_secs(2)).await);
    assert_eq!(heights, vec![r - 1]);
}

/// (c) A fresh node syncing from a snapshot with an outdated peer connected:
/// its state manifest ending at R − 1 is taken (the node goes on to fetch the
/// descriptor page from it), one whose boundary or bridge tip reaches R is
/// refused, and its connection is kept. An up-to-date peer's manifest at R is
/// taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_outdated_peers_state_manifest_is_taken_up_to_r_minus_one_and_refused_past_it() {
    let Some(r) = jetsam_chain::consensus::params::V1_7_4_ACTIVATION_HEIGHT else {
        return;
    };
    let mut outdated = spawn_peer(OUTDATED, 0).await;
    let node_dir = tempfile::tempdir().unwrap();
    let (node, mut events) = connected_node(node_dir.path(), &outdated).await;

    for (generation, tip, bridge) in [(1, r, r), (2, r - 1, r)] {
        assert!(
            !manifest_taken(&node, &mut events, &mut outdated, generation, tip, bridge).await,
            "an outdated peer's manifest reaching R is refused ({tip}, bridge {bridge})"
        );
        assert!(
            kept(&node, &mut events, outdated.id).await,
            "its connection is kept"
        );
    }
    assert!(
        manifest_taken(&node, &mut events, &mut outdated, 3, r - 1, r - 1).await,
        "an outdated peer's manifest ending at R - 1 is taken"
    );

    let mut current = spawn_peer(CURRENT, 0).await;
    let current_dir = tempfile::tempdir().unwrap();
    let (current_node, mut current_events) = connected_node(current_dir.path(), &current).await;
    assert!(
        manifest_taken(&current_node, &mut current_events, &mut current, 1, r, r).await,
        "an up-to-date peer's manifest at R is taken"
    );
}
