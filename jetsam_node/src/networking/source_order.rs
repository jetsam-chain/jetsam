// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! v1.7.4: the order in which this node tries the providers of one object.
//!
//! Sorted by peer id, every node would ask the same provider first, and a
//! peer id is cheap to choose: one identity placed first everywhere could
//! answer for every node, round after round. Here the order is a keyed hash
//! of the peer id under a key drawn once per process, so it differs from one
//! node to the next and no peer can tell where it stands.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use libp2p::PeerId;

thread_local! {
    static THREAD_KEY: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
}

/// The rank of `peer`: providers are tried by increasing rank.
pub fn rank(peer: &PeerId) -> [u8; 32] {
    *blake3::keyed_hash(&key(), &peer.to_bytes()).as_bytes()
}

/// A draw among peers for `event` (the peer whose arrival calls for it):
/// like [`rank`], but a new order for each event, so that no peer is always
/// the one drawn.
pub fn draw(event: &PeerId, peer: &PeerId) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_keyed(&key());
    hasher.update(&event.to_bytes());
    hasher.update(&peer.to_bytes());
    *hasher.finalize().as_bytes()
}

/// v1.7.4: the first request token of a plan for `plan` (its id): a keyed
/// hash, under the process key, of a counter that never repeats in this
/// process and of the plan id; never zero. Two plans toward the same header
/// share their id but not their tokens: what the first hears late is
/// answered to nobody in the second. Nothing in the branch tells the tokens.
pub fn token_seed(plan: &[u8; 32]) -> u64 {
    static PLANS: AtomicU64 = AtomicU64::new(0);
    let mut hasher = blake3::Hasher::new_keyed(&key());
    hasher.update(b"jetsam v1.7.4 request tokens");
    hasher.update(&PLANS.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    hasher.update(plan);
    let bytes = hasher.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap()).max(1)
}

/// Pin the key on the calling thread (`None`: the process key again), so
/// that a test can replay the order of a given process.
#[doc(hidden)]
pub fn set_key_for_this_thread(key: Option<[u8; 32]>) {
    THREAD_KEY.with(|cell| cell.set(key));
}

fn key() -> [u8; 32] {
    static PROCESS_KEY: OnceLock<[u8; 32]> = OnceLock::new();
    THREAD_KEY
        .with(Cell::get)
        .unwrap_or_else(|| *PROCESS_KEY.get_or_init(rand::random))
}
