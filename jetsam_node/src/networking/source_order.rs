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
use std::sync::OnceLock;

use libp2p::PeerId;

thread_local! {
    static THREAD_KEY: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
}

/// The rank of `peer`: providers are tried by increasing rank.
pub fn rank(peer: &PeerId) -> [u8; 32] {
    *blake3::keyed_hash(&key(), &peer.to_bytes()).as_bytes()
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
