// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! v1.5 client objects: the chain's client registry, client registration and
//! client proof submission (M3 tasks 3.5 and 3.6).
//!
//! # What this is
//!
//! A v1.5 block can carry, next to its ordinary transactions, a short ordered
//! list of native **client objects**:
//!
//! - a [`ClientRegistration`] appends one client matrix digest `D` to the
//!   chain's append-only registry (16 entries per bank), against a license,
//!   if `D` is in the closed [`CLIENT_CATALOGUE`];
//! - a [`ClientSubmission`] pays the miner who carries one client proof
//!   (`D`, `io_commitment`) in the block's HistoryStep client lanes.
//!
//! Neither object moves value. Each one is **paid by an ordinary
//! transaction** of the same block, and that transaction names it: one of its
//! outputs is a zero-value **marker** whose owner is the object's tagged
//! commitment ([`ClientObject::marker`]). This one output does three jobs:
//!
//! 1. **commitment** — the object list is not a header field, but every
//!    object is committed by the transaction root through its marker, so a
//!    relay cannot alter, add or drop an object without breaking the body's
//!    commitments ([`ClientObjectError::ObjectsDoNotMatchMarkers`]);
//! 2. **binding** — the payer's owner proof covers the marker, so a payment
//!    cannot be re-attached to another object (no registration paid with
//!    someone else's license, no submission fee collected by a block that
//!    does not carry that proof);
//! 3. **recognition** — markers carry a fixed 8-byte tag, so a paying
//!    transaction is recognised as such without its object.
//!
//! A marker owner has no known spend secret (it is not an `ADDRFX` image) and
//! is refused as an input owner from v1.5 on; it is a permanent zero-value
//! slot. That is the price of the binding (bounded: 16 registrations per bank,
//! at most one submission per block).
//!
//! # The license (decision D5, OPEN)
//!
//! The destination of the license is one consensus parameter,
//! [`CLIENT_LICENSE_DESTINATION`], a [`LicenseDestination`]: burned, spread
//! over the miners of the following blocks, a burn/miners mix, or a declared
//! treasury. **PROVISIONAL**: burned 100 %, 1 000 JTM, 1 JTM submission fee.
//! Changing D5 or the amounts is a change of constants in this file.
//!
//! - `Burn`: the license goes to [`CLIENT_LICENSE_BURN_ADDRESS`], an address
//!   built from a public nothing-up-my-sleeve string under the byte-hash
//!   domain: nobody knows a spend secret whose `ADDRFX` image it is, and from
//!   v1.5 on any spend from it is refused.
//! - `Miners`: the license goes to [`CLIENT_LICENSE_POOL_ADDRESS`] (built the
//!   same way, locked the same way) and an equal amount is re-issued to the
//!   miners of the next [`CLIENT_LICENSE_DIVIDEND_BLOCKS`] blocks, as a raise
//!   of their coinbase ceiling ([`ClientRegistryState::license_dividend_at`]).
//!   **This variant also needs the v1.5 relation to raise its in-circuit
//!   coinbase ceiling by the same dividend** (one public IO lane, checked
//!   natively): not wired here.
//! - `BurnAndMiners { burn_bps }`: the first two, split.
//! - `Treasury(address)`: the license goes to a declared, spendable address.
//!
//! # Availability of registered matrices
//!
//! A registration carries `D` and the length and root of the matrix file, not
//! the matrix (megabytes). The matrix travels by request-response, in chunks
//! authenticated against `matrix_file_root`; once complete, its structural
//! digest must equal `D`. An entry becomes **carriable**
//! [`CLIENT_ACTIVATION_DELAY_BLOCKS`] blocks after the block that registers it
//! ([`ClientRegistryEntry::active_from`]; on the test network, from
//! [`CLIENT_SHORT_ACTIVATION_FROM`] on, the shorter delay of
//! [`ClientObjectRules::effective_active_from`]): a block carrying it earlier is
//! invalid. That delay is the time every node has to fetch the matrix before
//! any block can need it. A node that must judge a block carrying a carriable
//! entry whose matrix it does not hold has no verdict yet: it must keep the
//! block pending and fetch the matrix, never mark the block invalid (node
//! policy, M3.8).
//!
//! # Activation
//!
//! Everything here is governed by the v1.5 clock
//! ([`crate::consensus::params::V1_5_ACTIVATION_HEIGHT`]). Below it a block
//! must carry no object, and no output or input is interpreted: an output
//! that happens to carry a marker tag is an ordinary output, exactly as
//! before.

use std::collections::BTreeSet;

use jetsam_poseidon2b::native::{
    compress_flat_feed_forward_with_tag, poseidon2b_hash_byte_slices, poseidon2b_hash_bytes,
    DomainTag,
};
use jetsam_poseidon2b::primitives::{Address, Digest};
use jetsam_tx::wire::WireError;

use crate::block::{validate_block_page_stream, Block};
use crate::block_header::BlockHeader;
use crate::consensus::fees::fee_breakdown;
use crate::consensus::params::{MICRO_PER_JTM, V1_5_ACTIVATION_HEIGHT, V1_6_ACTIVATION_HEIGHT};

// ---------------------------------------------------------------------------
// Consensus parameters
// ---------------------------------------------------------------------------

/// Depth of the registry Merkle tree (`HISTORY_STEP_CLIENT_REGISTRY_DEPTH`).
pub const CLIENT_REGISTRY_DEPTH: usize = 4;

/// Entries per bank (decision D3: append-only, 16).
pub const CLIENT_REGISTRY_CAPACITY: usize = 1 << CLIENT_REGISTRY_DEPTH;

/// The client catalogue: the matrix digests `D` the project allows to
/// register (decision of 2026-10-04, confirmed 2026-10-07: **closed**), each
/// with the exact matrix file of its `D` (its file root and length, the
/// **pin**). A registration whose `D` is not listed
/// is refused by consensus ([`ClientObjectError::NotInCatalogue`]): the block
/// carrying it is invalid, and a node refuses it before that
/// ([`check_registration_payment`]: RPC, relay, restart). A snapshot whose
/// registry holds an unlisted `D` is refused ([`SnapshotRegistryCheck`]).
///
/// One consensus constant per profile; changing it takes a new release, and
/// is a fork (a node of an older release refuses a block registering a digest
/// it does not list). **Append-only**: a release may add an entry, never
/// remove one a chain may have registered — every block and every snapshot of
/// the chain is judged against this list.
///
/// Only registrations are concerned: license, capacity, activation delay,
/// fees, the refusal of a `D` already registered, cadence and the HistoryStep
/// relation are unchanged (the relation proves the leaves its terminal
/// publishes; the node checks they are the chain's registry).
///
/// **The pin is node policy, not a consensus rule** ([`CatalogueEntry`]):
/// consensus reads `D` alone, and a registration naming another file root or
/// length for a listed `D` is judged exactly as before. Every node fetches,
/// keeps and serves, for a listed `D`, the pinned file and no other, whatever
/// a registry, a snapshot manifest or a peer names. Making the registry agree
/// with the pin on chain (refusing such a registration) would be a consensus
/// rule: a release of its own, at an activation height.
///
/// Every entry is pinned: an entry with a null root or length, a length
/// beyond [`CLIENT_MATRIX_MAX_FILE_BYTES`] or a `D` listed twice does not
/// compile ([`catalogue_is_pinned`]). A release that lists an entry also adds
/// the test that recomputes its pin from the client's source (as
/// `jetsam_recursive`'s catalogue tests do).
///
/// **Public network: empty.** No tool is ready at launch: no registration is
/// possible until a release lists one.
#[cfg(not(feature = "testnet"))]
pub const CLIENT_CATALOGUE: &[CatalogueEntry] = &[];

/// **Test network**: the client of the registration rehearsals, so that a
/// real registration stays repeatable on the test chain.
///
/// 1. `87c1a7b0…977d7f` — catalogue entry 1, the example client
///    `jetsam_client_agent` (an AI agent's tool-call trace complies with its
///    tool policy and budget): the structural digest of its matrix in the
///    canonical client form, i.e. the `matrix.bin` that `bench_prover`'s
///    `jetsam_client_demo` writes, registered in the M3.10 private-chain
///    private runs (2026-10-02). Its file: 9 911 119 bytes, root
///    `9ed90bff…61259b`. Recomputed from this repository by
///    `jetsam_recursive`'s `the_test_network_catalogue_lists_the_example_client`.
/// 2. `32796d82…b21464` — a **TEST entry**: the computed batch of 128
///    statements of entry 1 (`jetsam_client_agent_batch`, capacity 128,
///    prototype of the proof-aggregation design, step 1): the structural
///    digest of the 212 931 651-byte `matrix.bin` that `bench_prover`'s
///    `jetsam_client_batch_demo` writes, listed to rehearse a matrix file of
///    this size on the test network. Its capacity, leaf and IO layout are not
///    frozen for the public network. Its file root: `1285c72a…98327f`.
///    Recomputed by `jetsam_recursive`'s ignored
///    `the_test_network_catalogue_lists_the_batch_of_128_statements`
///    (production scale: `--release -- --ignored`).
///
/// Both pins were also measured on the files test network 3 holds (the ones
/// its registrations at 971 and 1219 name, 2026-10-11): same root, same
/// length, and each file is the one canonical artifact of its matrix (decoded
/// and written again, the same bytes).
#[cfg(feature = "testnet")]
pub const CLIENT_CATALOGUE: &[CatalogueEntry] = &[
    CatalogueEntry {
        matrix_digest: [
            0x87, 0xc1, 0xa7, 0xb0, 0xf5, 0x65, 0x27, 0x19, 0x8e, 0x46, 0xb1, 0x89, 0x97, 0xe8,
            0xd2, 0xf5, 0x29, 0x3a, 0x2b, 0xc4, 0x1b, 0xc9, 0x10, 0x53, 0xa8, 0xa3, 0x61, 0xc3,
            0x83, 0x97, 0x7d, 0x7f,
        ],
        matrix_file_root: [
            0x9e, 0xd9, 0x0b, 0xff, 0x4b, 0xe0, 0x1d, 0xb7, 0x3d, 0x50, 0x97, 0xcb, 0x69, 0x94,
            0x37, 0xc4, 0x52, 0x9d, 0x71, 0xbf, 0x10, 0xc5, 0x93, 0xc4, 0x1a, 0xdb, 0x23, 0xcc,
            0x29, 0x61, 0x25, 0x9b,
        ],
        matrix_file_len: 9_911_119,
    },
    CatalogueEntry {
        matrix_digest: [
            0x32, 0x79, 0x6d, 0x82, 0x6b, 0x53, 0x0e, 0x03, 0xb8, 0x84, 0x42, 0x14, 0xe3, 0x40,
            0x3a, 0x68, 0x0d, 0x8e, 0xd7, 0xb0, 0xb9, 0x2c, 0x2a, 0xdc, 0x47, 0x17, 0x6a, 0x74,
            0xc5, 0xb2, 0x14, 0x64,
        ],
        matrix_file_root: [
            0x12, 0x85, 0xc7, 0x2a, 0xf6, 0x71, 0xab, 0x53, 0x87, 0xc4, 0xe5, 0x56, 0x5d, 0xd8,
            0xc6, 0xa9, 0x57, 0xe5, 0x1b, 0x65, 0xb4, 0xe0, 0x3b, 0xef, 0x7a, 0xb3, 0x19, 0xac,
            0x75, 0x98, 0x32, 0x7f,
        ],
        matrix_file_len: 212_931_651,
    },
];

/// The **form-Z** client catalogue (v1.6): the
/// matrices of the hiding client form a v1.6 batch may use. A form-Z matrix
/// is a catalogue relation renamed into the hiding form (its physical
/// matrix, nothing on a free row or column: the registration rule), and its
/// `D` is the structural digest of that physical matrix. One form per matrix:
/// no `D` is in both catalogues.
///
/// Read only at a v1.6 height ([`ClientBatchRules::catalogue`]): a form-Z
/// entry registers from the v1.6 height on, and every entry a carried batch
/// uses must be one ([`check_batch_mask_form_z`]). From that height on it is
/// the **only** catalogue a registration may name: a v1.5 entry is refused
/// (no V1_6 slot can use it). Below it nothing changes.
/// Append-only, pinned like [`CLIENT_CATALOGUE`].
///
/// **Public network: empty.**
#[cfg(not(feature = "testnet"))]
pub const CLIENT_CATALOGUE_Z: &[CatalogueEntry] = &[];

/// **Test network**:
///
/// 1. `3e75f295…3d93a0` — catalogue entry 1 (`jetsam_client_agent`, the
///    example client) in form Z: the canonical-form matrix renamed at layout
///    `ZkFormLayout::CLIENT`. Its file: 9 921 644 bytes, root `8139fe88…3307c8`.
///    Recomputed by `jetsam_recursive`'s
///    `the_test_network_form_z_catalogue_lists_the_example_client`.
/// 2. `1070676e…1772e8` — a **TEST entry**: the computed batch of 97
///    statements of entry 1 (`jetsam_client_agent_batch`, capacity 97) in form
///    Z, replacing for v1.6 the batch of 128, which does not fit the hiding
///    form (4 117 805 rows against a useful capacity of 3 139 584; 97 is the
///    largest capacity that fits: 3 122 242 rows). Its file: 163 615 237
///    bytes, root `e0fba419…805c1e`. Recomputed by the ignored
///    `the_test_network_form_z_catalogue_lists_the_batch_of_97_statements`
///    (production scale: `--release -- --ignored`).
#[cfg(feature = "testnet")]
pub const CLIENT_CATALOGUE_Z: &[CatalogueEntry] = &[
    CatalogueEntry {
        matrix_digest: [
            0x3e, 0x75, 0xf2, 0x95, 0x7b, 0x3e, 0xb3, 0x9c, 0x17, 0x17, 0xd8, 0x28, 0xc4, 0x27,
            0x0b, 0x4e, 0x61, 0x69, 0x5a, 0xda, 0x8b, 0xca, 0x05, 0x97, 0x9a, 0xb1, 0x1e, 0x73,
            0xba, 0x3d, 0x93, 0xa0,
        ],
        matrix_file_root: [
            0x81, 0x39, 0xfe, 0x88, 0x7e, 0xc4, 0x31, 0xee, 0x7c, 0x90, 0x62, 0x0a, 0xfc, 0x3c,
            0x16, 0x63, 0xb3, 0xff, 0x1e, 0xe4, 0xfb, 0x0d, 0x93, 0xf9, 0x77, 0x11, 0x03, 0x06,
            0x1c, 0x33, 0x07, 0xc8,
        ],
        matrix_file_len: 9_921_644,
    },
    CatalogueEntry {
        matrix_digest: [
            0x10, 0x70, 0x67, 0x6e, 0x3c, 0x87, 0xd2, 0xd8, 0xc0, 0x6c, 0xb7, 0x1f, 0x1c, 0xaa,
            0x27, 0xff, 0x4c, 0x22, 0xd9, 0x0f, 0x11, 0xa7, 0x4f, 0x1e, 0x4e, 0x60, 0x2c, 0xdb,
            0xe9, 0x17, 0x72, 0xe8,
        ],
        matrix_file_root: [
            0xe0, 0xfb, 0xa4, 0x19, 0x44, 0xe0, 0xef, 0xfd, 0xd5, 0xdf, 0xb4, 0x47, 0x0a, 0x25,
            0x4f, 0x76, 0x71, 0x63, 0x3f, 0xa7, 0x52, 0xca, 0x99, 0x57, 0x1c, 0x07, 0x27, 0x77,
            0x06, 0x80, 0x5c, 0x1e,
        ],
        matrix_file_len: 163_615_237,
    },
];

/// Whether no `D` is listed in both `left` and `right`.
pub const fn catalogues_are_disjoint(left: &[CatalogueEntry], right: &[CatalogueEntry]) -> bool {
    let mut i = 0;
    while i < left.len() {
        let mut j = 0;
        while j < right.len() {
            let mut same = true;
            let mut k = 0;
            while k < 32 {
                if left[i].matrix_digest[k] != right[j].matrix_digest[k] {
                    same = false;
                }
                k += 1;
            }
            if same {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const _: () = assert!(
    catalogue_is_pinned(CLIENT_CATALOGUE_Z) && catalogues_are_disjoint(CLIENT_CATALOGUE, CLIENT_CATALOGUE_Z),
    "every form-Z catalogue entry is pinned, and no D is of both forms"
);

/// One entry of the client catalogue: a matrix digest `D` and the exact file
/// of its matrix, the **pin**.
///
/// The file of a `D` is unique. The matrix artifact codec admits one byte
/// string per matrix (`FieldR1cs::write_artifact`; its reader refuses any
/// other: a non-canonical dictionary or count, a wrong total length,
/// trailing bytes, another version), and `D` is the structural digest of the
/// whole matrix (its shape and both sparse matrices). So the file, its length
/// and its root ([`matrix_file_root`], 1 MiB chunks) are functions of `D`.
///
/// What a pin closes: a node that synchronises from
/// a snapshot needs the matrices of the live client lanes before the
/// snapshot's registry can be checked, and it used to learn which file to
/// fetch from unauthenticated snapshot manifests, so a lying provider could
/// name decoy files and keep the honest one from being fetched. The node now
/// knows the file of every listed `D` in advance: what a manifest names is
/// irrelevant to what it fetches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CatalogueEntry {
    /// `D`, the structural digest of the client's matrix.
    pub matrix_digest: Digest,
    /// Root of its matrix file ([`matrix_file_root`]).
    pub matrix_file_root: Digest,
    /// Exact byte length of its matrix file.
    pub matrix_file_len: u32,
}

/// Whether every entry of `catalogue` is pinned: a non-null `D`, a non-null
/// file root, a file length in `1..=CLIENT_MATRIX_MAX_FILE_BYTES`, and no
/// `D` listed twice. Checked when this crate compiles, for the catalogue of
/// each profile.
pub const fn catalogue_is_pinned(catalogue: &[CatalogueEntry]) -> bool {
    const fn is_null(digest: &Digest) -> bool {
        let mut index = 0;
        while index < digest.len() {
            if digest[index] != 0 {
                return false;
            }
            index += 1;
        }
        true
    }
    const fn same(left: &Digest, right: &Digest) -> bool {
        let mut index = 0;
        while index < left.len() {
            if left[index] != right[index] {
                return false;
            }
            index += 1;
        }
        true
    }
    let mut index = 0;
    while index < catalogue.len() {
        let entry = &catalogue[index];
        if is_null(&entry.matrix_digest)
            || is_null(&entry.matrix_file_root)
            || entry.matrix_file_len == 0
            || entry.matrix_file_len > CLIENT_MATRIX_MAX_FILE_BYTES
        {
            return false;
        }
        let mut earlier = 0;
        while earlier < index {
            if same(&catalogue[earlier].matrix_digest, &entry.matrix_digest) {
                return false;
            }
            earlier += 1;
        }
        index += 1;
    }
    true
}

const _: () = assert!(
    catalogue_is_pinned(CLIENT_CATALOGUE),
    "every client catalogue entry pins its matrix file: a non-null D and root, a length within \
     CLIENT_MATRIX_MAX_FILE_BYTES, each D once"
);

/// License price of one registration, in μJTM.
///
/// **PROVISIONAL (D5 open)**: a symbolic 1 000 JTM for the test network.
pub const CLIENT_LICENSE_MICRO: u64 = 1_000 * MICRO_PER_JTM;

/// Minimum extra fee of a submission's paying transaction, in μJTM, on top
/// of its ordinary required fee. It is an ordinary fee: the miner of the
/// block that carries the proof claims it in its coinbase.
///
/// **PROVISIONAL**: a symbolic 1 JTM.
pub const CLIENT_SUBMISSION_FEE_MICRO: u64 = MICRO_PER_JTM;

/// Where the license goes (decision D5).
///
/// **PROVISIONAL (D5 open)**: burned, 100 %.
pub const CLIENT_LICENSE_DESTINATION: LicenseDestination = LicenseDestination::Burn;

/// Blocks between a registration and the first block that may carry the
/// registered client: the window every node has to fetch the matrix.
///
/// **Public network: 120 blocks** (six hours at 180 s; decision of
/// 2026-10-09).
#[cfg(not(feature = "testnet"))]
pub const CLIENT_ACTIVATION_DELAY_BLOCKS: u64 = 120;

/// **Test network: 480 blocks** (one day at 180 s), unchanged: test network
/// 3 registered its clients at 971 and 1219 under it, and its snapshots are
/// checked against `r + 480` below [`TESTNET_SHORT_ACTIVATION_HEIGHT`].
#[cfg(feature = "testnet")]
pub const CLIENT_ACTIVATION_DELAY_BLOCKS: u64 = 480;

/// **Test network only**: the height `H` from which the activation delay is
/// [`CLIENT_SHORT_ACTIVATION_DELAY_BLOCKS`] instead of
/// [`CLIENT_ACTIVATION_DELAY_BLOCKS`] (decision of 2026-10-09: the test
/// network runs only our nodes, which fetch a matrix in minutes).
///
/// - a registration at `r >= H` stores `active_from = r + 20`;
/// - a registration at `r < H` keeps its stored `active_from = r + 480` (no
///   state is rewritten), but is active from
///   `min(active_from, max(r + 20, H))` ([`ClientObjectRules::client_active_at`]):
///   below `H` nothing changes, so the blocks already on the chain are
///   judged as before.
///
/// **PROVISIONAL value**: set [`TESTNET_SHORT_ACTIVATION_HEIGHT`] to the
/// height chosen for the switch right before building the testnet release;
/// every node of the test network must run the same value.
#[cfg(feature = "testnet")]
pub const CLIENT_SHORT_ACTIVATION_FROM: Option<u64> = Some(TESTNET_SHORT_ACTIVATION_HEIGHT);

/// **Public network: none.** Every registration waits
/// [`CLIENT_ACTIVATION_DELAY_BLOCKS`] blocks, at every height.
#[cfg(not(feature = "testnet"))]
pub const CLIENT_SHORT_ACTIVATION_FROM: Option<u64> = None;

/// `H` of [`CLIENT_SHORT_ACTIVATION_FROM`] on the test network.
///
/// **PROVISIONAL — change it here** (the tip of test network 3 plus a margin,
/// right before the build).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
pub const TESTNET_SHORT_ACTIVATION_HEIGHT: u64 = 1_347;

/// **Private builds only** (`rehearsal-v1-6`): the short delay
/// from genesis, so a client registered after the private v1.6 height is
/// carriable 20 blocks later.
#[cfg(feature = "rehearsal-v1-6")]
pub const TESTNET_SHORT_ACTIVATION_HEIGHT: u64 = 0;

/// Activation delay of a registration from [`CLIENT_SHORT_ACTIVATION_FROM`]
/// on (test network only): 20 blocks (one hour at 180 s).
pub const CLIENT_SHORT_ACTIVATION_DELAY_BLOCKS: u64 = 20;

/// Blocks over which a license share owed to miners is re-issued (variants
/// `Miners` and `BurnAndMiners` only).
///
/// **PROVISIONAL**: 480 blocks (one day at 180 s).
pub const CLIENT_LICENSE_DIVIDEND_BLOCKS: u64 = 480;

/// Upper bound of a registered matrix file (the bytes a node fetches).
/// A dense m22 matrix compresses to ~3.8 MB (B24's); catalogue entry 1's
/// file is 9.45 MiB; a computed batch of 128 statements of entry 1 fills the
/// m22 client form and its file is 203.07 MiB (212 931 651 bytes).
///
/// **256 MiB** (decision of 2026-10-08, before the public network: raising it
/// later is a fork). A file this size travels in 256 chunks of 1 MiB.
pub const CLIENT_MATRIX_MAX_FILE_BYTES: u32 = 256 * 1024 * 1024;

/// One client proof per block: the HistoryStep relation has one client arm.
pub const MAX_BLOCK_CLIENT_SUBMISSIONS: usize = 1;

/// Registrations one block may carry: as many as the registry holds. The
/// relation publishes the 16 leaves (M3.4), so a block may append several;
/// decided on 2026-10-01 (the one-per-block rule of `a850324` is lifted). The
/// registry capacity, the refusal of a digest already registered and the
/// license of each registration still bound them.
pub const MAX_BLOCK_CLIENT_REGISTRATIONS: usize = CLIENT_REGISTRY_CAPACITY;

/// Wire cap of one block's object list.
pub const MAX_BLOCK_CLIENT_OBJECTS: usize =
    MAX_BLOCK_CLIENT_REGISTRATIONS + MAX_BLOCK_CLIENT_SUBMISSIONS;

/// The license burn address.
///
/// `poseidon2b_hash_bytes(CLIENT_LICENSE_BURN_ADDRESS_DOMAIN, b"")` — a value
/// anyone can recompute, under the byte-hash domain. A spend from an address
/// proves knowledge of a secret whose `ADDRFX` image is the address; finding
/// one for this value is a Poseidon2b preimage. Spends from it are also
/// refused by consensus from v1.5 on.
pub const CLIENT_LICENSE_BURN_ADDRESS: Address = Address([
    0xf0, 0xf6, 0x21, 0x88, 0xb7, 0xeb, 0x3b, 0x6f, 0x27, 0x56, 0xe5, 0xf2, 0x66, 0xb1, 0x22, 0x1c,
    0x07, 0x5f, 0xa7, 0x3a, 0x5b, 0x1d, 0x00, 0x38, 0x3f, 0xde, 0x5d, 0x9d, 0x60, 0x1b, 0xc1, 0x99,
]);

/// Public nothing-up-my-sleeve string of [`CLIENT_LICENSE_BURN_ADDRESS`].
pub const CLIENT_LICENSE_BURN_ADDRESS_DOMAIN: &[u8] =
    b"JTM/CONSENSUS/V1.5/CLIENT-LICENSE/BURN/NO-SPEND-SECRET";

/// The license pool address (variants owing a share to miners), built and
/// locked like [`CLIENT_LICENSE_BURN_ADDRESS`].
pub const CLIENT_LICENSE_POOL_ADDRESS: Address = Address([
    0x98, 0x04, 0xff, 0x55, 0x97, 0x06, 0x75, 0x50, 0x09, 0x0f, 0x2e, 0x67, 0xe8, 0x98, 0xc7, 0xad,
    0x62, 0xe1, 0x37, 0x15, 0xae, 0x3d, 0xae, 0xa4, 0x60, 0x9b, 0x7d, 0x5b, 0x37, 0x77, 0x15, 0x5d,
]);

/// Public nothing-up-my-sleeve string of [`CLIENT_LICENSE_POOL_ADDRESS`].
pub const CLIENT_LICENSE_POOL_ADDRESS_DOMAIN: &[u8] =
    b"JTM/CONSENSUS/V1.5/CLIENT-LICENSE/MINER-POOL/NO-SPEND-SECRET";

/// 8-byte tag of a registration marker owner.
pub const CLIENT_REGISTRATION_MARKER_TAG: [u8; 8] = *b"JTMCREG1";
/// 8-byte tag of a submission marker owner.
pub const CLIENT_SUBMISSION_MARKER_TAG: [u8; 8] = *b"JTMCSUB1";

/// 8-byte tag of a batch submission marker owner (v1.6). Read as a marker
/// only at a v1.6 height ([`client_object_marker_kind_at`]): below it an
/// output whose owner happens to carry it is an ordinary output, exactly as
/// before v1.6 existed.
pub const CLIENT_BATCH_SUBMISSION_MARKER_TAG: [u8; 8] = *b"JTMCBAT1";

const REGISTRATION_COMMITMENT_DOMAIN: &[u8] = b"JTM/CONSENSUS/V1.5/CLIENT-OBJECT/REGISTRATION";
const SUBMISSION_COMMITMENT_DOMAIN: &[u8] = b"JTM/CONSENSUS/V1.5/CLIENT-OBJECT/SUBMISSION";
const BATCH_SUBMISSION_COMMITMENT_DOMAIN: &[u8] =
    b"JTM/CONSENSUS/V1.6/CLIENT-OBJECT/BATCH-SUBMISSION";

/// Largest number of client proofs one batch may cover (`n` of its count
/// lane `g^n`): the bound the native decision of a batch searches its count
/// up to (`jetsam_recursive`'s `decide_client_batch`).
pub const CLIENT_BATCH_MAX_CLIENTS: u32 = 1 << 16;

/// The class of the batch proof a v1.6 block's batch slot verifies:
/// `D_batch`, the structural digest of the batch-step matrix over the hiding
/// client form (`HistoryStepClientForm::canonical_z`, m = 22, 1 843 584
/// rows), **frozen** (`f6599908…49c89b6`, its post-commit class
/// `2539ef57…82ead0`): recomputed from the repository by
/// `jetsam_recursive`'s `the_chain_batch_class_is_the_form_z_class`. Dormant
/// while [`V1_6_ACTIVATION_HEIGHT`] is unset.
pub const CLIENT_BATCH_CLASS: Option<Digest> = Some([
    0xf6, 0x59, 0x99, 0x08, 0x67, 0x6d, 0x7c, 0xed, 0xad, 0xb8, 0x6f, 0x51, 0xc7, 0x46,
    0x2f, 0xc4, 0xaa, 0xeb, 0x3c, 0xfa, 0x56, 0xff, 0xf2, 0xa3, 0x6f, 0x1b, 0x1b, 0x18,
    0xe4, 0x9c, 0x89, 0xb6,
]);

/// Node tag of the registry tree: the same `merkle::hash_pair` the
/// HistoryStep client arm proves membership with (`jetsam_ivc_core`), so the
/// root here is the root the IO carries.
const REGISTRY_NODE_TAG: DomainTag = DomainTag::new(b"IVCPCSN_");

// ---------------------------------------------------------------------------
// D5: the license destination
// ---------------------------------------------------------------------------

/// Destination of the license (decision D5, one consensus parameter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LicenseDestination {
    /// Everything to [`CLIENT_LICENSE_BURN_ADDRESS`].
    Burn,
    /// Everything to [`CLIENT_LICENSE_POOL_ADDRESS`], re-issued to the miners
    /// of the following [`CLIENT_LICENSE_DIVIDEND_BLOCKS`] blocks.
    Miners,
    /// `burn_bps` / 10 000 burned, the rest to miners as in `Miners`.
    BurnAndMiners { burn_bps: u16 },
    /// Everything to a declared, spendable treasury address.
    Treasury(Address),
}

/// The amounts one license owes to each destination, in μJTM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LicenseSplit {
    pub burn: u64,
    pub miners: u64,
    pub treasury: u64,
}

impl LicenseSplit {
    pub const fn total(self) -> u64 {
        self.burn + self.miners + self.treasury
    }
}

impl LicenseDestination {
    /// Split `license` μJTM. Rounding favours the burn: the miners' share of
    /// a mix is `floor(license × (10 000 − burn_bps) / 10 000)`.
    pub const fn split(self, license: u64) -> LicenseSplit {
        match self {
            Self::Burn => LicenseSplit {
                burn: license,
                miners: 0,
                treasury: 0,
            },
            Self::Miners => LicenseSplit {
                burn: 0,
                miners: license,
                treasury: 0,
            },
            Self::BurnAndMiners { burn_bps } => {
                let burn_bps = if burn_bps > 10_000 { 10_000 } else { burn_bps };
                let miners = (license as u128 * (10_000 - burn_bps as u128) / 10_000) as u64;
                LicenseSplit {
                    burn: license - miners,
                    miners,
                    treasury: 0,
                }
            }
            Self::Treasury(_) => LicenseSplit {
                burn: 0,
                miners: 0,
                treasury: license,
            },
        }
    }

    /// The declared treasury address, for the `Treasury` variant.
    pub const fn treasury_address(self) -> Option<Address> {
        match self {
            Self::Treasury(address) => Some(address),
            _ => None,
        }
    }

    /// Whether the parameter is admissible (a share in range; a treasury
    /// address that is neither null nor locked).
    pub fn is_admissible(self) -> bool {
        match self {
            Self::Burn | Self::Miners => true,
            Self::BurnAndMiners { burn_bps } => burn_bps <= 10_000,
            Self::Treasury(address) => {
                address != Address([0u8; 32]) && !is_client_locked_address(&address)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rules: every knob in one value, so each D5 variant is testable
// ---------------------------------------------------------------------------

/// The complete rule set for client objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientObjectRules {
    pub activation_height: Option<u64>,
    pub license_micro: u64,
    pub destination: LicenseDestination,
    pub submission_fee_micro: u64,
    pub activation_delay: u64,
    /// Height from which [`Self::short_activation_delay`] replaces
    /// [`Self::activation_delay`] ([`CLIENT_SHORT_ACTIVATION_FROM`]).
    pub short_activation_from: Option<u64>,
    pub short_activation_delay: u64,
    pub dividend_blocks: u64,
    pub registry_capacity: usize,
    pub max_matrix_file_bytes: u32,
    /// The matrix digests allowed to register, each with its pinned file
    /// ([`CLIENT_CATALOGUE`]).
    pub catalogue: &'static [CatalogueEntry],
}

impl ClientObjectRules {
    /// The consensus rules of this binary.
    pub const CONSENSUS: Self = Self {
        activation_height: V1_5_ACTIVATION_HEIGHT,
        license_micro: CLIENT_LICENSE_MICRO,
        destination: CLIENT_LICENSE_DESTINATION,
        submission_fee_micro: CLIENT_SUBMISSION_FEE_MICRO,
        activation_delay: CLIENT_ACTIVATION_DELAY_BLOCKS,
        short_activation_from: CLIENT_SHORT_ACTIVATION_FROM,
        short_activation_delay: CLIENT_SHORT_ACTIVATION_DELAY_BLOCKS,
        dividend_blocks: CLIENT_LICENSE_DIVIDEND_BLOCKS,
        registry_capacity: CLIENT_REGISTRY_CAPACITY,
        max_matrix_file_bytes: CLIENT_MATRIX_MAX_FILE_BYTES,
        catalogue: CLIENT_CATALOGUE,
    };

    /// Whether the catalogue lists `matrix_digest` (the consensus rule: `D`
    /// alone).
    pub fn lists(&self, matrix_digest: &Digest) -> bool {
        self.pinned_file(matrix_digest).is_some()
    }

    /// The catalogue entry of `matrix_digest`: the file a node fetches,
    /// keeps and serves for it (node policy, [`CatalogueEntry`]).
    pub fn pinned_file(&self, matrix_digest: &Digest) -> Option<&'static CatalogueEntry> {
        self.catalogue
            .iter()
            .find(|entry| entry.matrix_digest == *matrix_digest)
    }

    /// Whether `height` is governed by the v1.5 client-object rules.
    pub const fn active_at(&self, height: u64) -> bool {
        matches!(self.activation_height, Some(activation) if height >= activation)
    }

    /// The activation delay of a registration at `registered_at`: the
    /// `active_from` it stores is `registered_at` plus this.
    pub fn activation_delay_at(&self, registered_at: u64) -> u64 {
        match self.short_activation_from {
            Some(from) if registered_at >= from => self.short_activation_delay,
            _ => self.activation_delay,
        }
    }

    /// The first height at which a block may carry `entry`: its stored
    /// `active_from`, or earlier under a short activation
    /// ([`CLIENT_SHORT_ACTIVATION_FROM`]): `min(active_from, max(r + short
    /// delay, H))`, which is `active_from` itself for a registration at
    /// `r >= H` and never below `H` otherwise.
    pub fn effective_active_from(&self, entry: &ClientRegistryEntry) -> u64 {
        match self.short_activation_from {
            None => entry.active_from,
            Some(from) => entry.active_from.min(
                entry
                    .registered_at
                    .saturating_add(self.short_activation_delay)
                    .max(from),
            ),
        }
    }

    /// Whether a block at `height` may carry `entry`: THE activation
    /// predicate, used by block validation, admission, relay, the miner's
    /// choice and the RPC listing alike.
    pub fn client_active_at(&self, entry: &ClientRegistryEntry, height: u64) -> bool {
        height >= self.effective_active_from(entry)
    }

    /// The rules in force: [`Self::CONSENSUS`]. In this crate's own unit
    /// tests, a test may install other rules on its thread
    /// ([`test_rules::install`]) so that the storage paths can be driven
    /// through an armed clock and test-sized amounts.
    pub fn current() -> Self {
        #[cfg(test)]
        if let Some(rules) = test_rules::installed() {
            return rules;
        }
        Self::CONSENSUS
    }
}

/// Per-thread rule injection for this crate's unit tests only.
#[cfg(test)]
pub(crate) mod test_rules {
    use super::{CatalogueEntry, ClientObjectRules};
    use std::cell::Cell;

    /// Every uniform non-null digest `[b; 32]`: the catalogue of the tests
    /// written for the open registry, which register such digests freely.
    /// The catalogue's own tests narrow it. Its pins (root `[0xF0; 32]`,
    /// 4 096 bytes) are no consensus rule: these tests register any file.
    pub(crate) static UNIFORM_CATALOGUE: [CatalogueEntry; 255] = {
        let mut entries = [CatalogueEntry {
            matrix_digest: [0u8; 32],
            matrix_file_root: [0u8; 32],
            matrix_file_len: 0,
        }; 255];
        let mut index = 0;
        while index < 255 {
            entries[index] = CatalogueEntry {
                matrix_digest: [index as u8 + 1; 32],
                matrix_file_root: [0xF0; 32],
                matrix_file_len: 4_096,
            };
            index += 1;
        }
        entries
    };

    /// A catalogue listing `digests`, each pinned to a file these tests do
    /// not fetch (a pin is no consensus rule).
    pub(crate) fn listing(digests: &[super::Digest]) -> &'static [CatalogueEntry] {
        Box::leak(
            digests
                .iter()
                .map(|digest| CatalogueEntry {
                    matrix_digest: *digest,
                    matrix_file_root: [0xF0; 32],
                    matrix_file_len: 4_096,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    }

    thread_local! {
        static INSTALLED: Cell<Option<ClientObjectRules>> = const { Cell::new(None) };
    }

    /// Restores the consensus rules when dropped.
    pub(crate) struct Installed(());

    impl Drop for Installed {
        fn drop(&mut self) {
            INSTALLED.with(|cell| cell.set(None));
        }
    }

    pub(crate) fn install(rules: ClientObjectRules) -> Installed {
        INSTALLED.with(|cell| cell.set(Some(rules)));
        Installed(())
    }

    pub(super) fn installed() -> Option<ClientObjectRules> {
        INSTALLED.with(Cell::get)
    }
}

// ---------------------------------------------------------------------------
// v1.6: the batch slot
// ---------------------------------------------------------------------------

/// The rules of the v1.6 batch slot, beside [`ClientObjectRules`]:
/// from the v1.6 height on, the client slot of a block carries **one batch
/// proof** of [`Self::batch_class`] instead of one client proof. So:
///
/// - a block pays at most one [`ClientBatchSubmission`] (the batch slot holds
///   one batch), and no v1.5 [`ClientSubmission`] any more: a v1.6 block has
///   no client lanes to carry one;
/// - the payment names `(class, statements root, count)`, which the block's
///   batch lanes publish; the batch must be the carried one;
/// - every registry entry the carried batch uses is carriable at the block's
///   height ([`check_batch_mask_carriable`], the one activation predicate).
///
/// **Replays.** A batch is not de-duplicated: the same `(D, io_commitment)`
/// may appear twice under its root and is counted twice (the circuit counts
/// what it folds, the payment is per batch, not per client). The same batch
/// proof cannot be carried twice: its incoming lanes are those of the
/// parent of the block that carries it, and carrying it moves them.
///
/// Below the v1.6 height none of this exists: a batch marker is an ordinary
/// output, a batch object is refused, and the v1.5 rules are unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientBatchRules {
    /// The v1.6 height ([`V1_6_ACTIVATION_HEIGHT`]).
    pub activation_height: Option<u64>,
    /// [`CLIENT_BATCH_CLASS`].
    pub batch_class: Option<Digest>,
    /// [`CLIENT_BATCH_MAX_CLIENTS`].
    pub max_clients: u32,
    /// [`CLIENT_CATALOGUE_Z`]: the form-Z matrices a batch may use, and the
    /// digests that register from the v1.6 height on.
    pub catalogue: &'static [CatalogueEntry],
}

impl ClientBatchRules {
    /// The consensus rules of this binary.
    pub const CONSENSUS: Self = Self {
        activation_height: V1_6_ACTIVATION_HEIGHT,
        batch_class: CLIENT_BATCH_CLASS,
        max_clients: CLIENT_BATCH_MAX_CLIENTS,
        catalogue: CLIENT_CATALOGUE_Z,
    };

    /// Whether `height` carries a batch slot.
    pub const fn active_at(&self, height: u64) -> bool {
        matches!(self.activation_height, Some(activation) if height >= activation)
    }

    /// The rules in force: [`Self::CONSENSUS`].
    pub const fn current() -> Self {
        Self::CONSENSUS
    }

    /// Whether the form-Z catalogue lists `matrix_digest`.
    pub fn lists(&self, matrix_digest: &Digest) -> bool {
        self.catalogue
            .iter()
            .any(|entry| entry.matrix_digest == *matrix_digest)
    }
}

// ---------------------------------------------------------------------------
// Objects and markers
// ---------------------------------------------------------------------------

/// Registration: append `matrix_digest` to the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClientRegistration {
    /// `D`, the structural digest of the client matrix (the registry leaf).
    pub matrix_digest: Digest,
    /// Root of the matrix file's chunk digests ([`matrix_file_root`]).
    pub matrix_file_root: Digest,
    /// Exact byte length of the matrix file.
    pub matrix_file_len: u32,
}

/// Submission: pay the miner who carries this client proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClientSubmission {
    pub matrix_digest: Digest,
    /// The `io_commitment` lane of the carried client (`client_io_commitment`).
    pub io_commitment: Digest,
}

/// Batch submission (v1.6): pay the miner who carries this batch proof in
/// the block's batch slot ([`ClientBatchRules`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClientBatchSubmission {
    /// The class of the batch proof (`D_batch`, then `D_wrap`):
    /// [`CLIENT_BATCH_CLASS`].
    pub batch_class: Digest,
    /// Root of the ordered `(D, io_commitment)` tree of the clients covered.
    pub statements_root: Digest,
    /// How many client proofs it covers (`n` of its count lane `g^n`).
    pub count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ClientObject {
    Registration(ClientRegistration),
    Submission(ClientSubmission),
    /// v1.6 only: refused below the v1.6 height.
    BatchSubmission(ClientBatchSubmission),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientObjectKind {
    Registration,
    Submission,
    BatchSubmission,
}

const OBJECT_TAG_REGISTRATION: u8 = 1;
const OBJECT_TAG_SUBMISSION: u8 = 2;
const OBJECT_TAG_BATCH_SUBMISSION: u8 = 3;
const REGISTRATION_PAYLOAD_BYTES: usize = 32 + 32 + 4;
const SUBMISSION_PAYLOAD_BYTES: usize = 32 + 32;
const BATCH_SUBMISSION_PAYLOAD_BYTES: usize = 32 + 32 + 4;

/// First byte of a block's object section (after the last transaction).
pub const CLIENT_OBJECTS_SECTION_MARKER: u8 = 0xC1;

impl ClientObject {
    pub const fn kind(&self) -> ClientObjectKind {
        match self {
            Self::Registration(_) => ClientObjectKind::Registration,
            Self::Submission(_) => ClientObjectKind::Submission,
            Self::BatchSubmission(_) => ClientObjectKind::BatchSubmission,
        }
    }

    /// Canonical bytes: tag, then the fixed payload.
    pub fn encode(&self, buf: &mut Vec<u8>) {
        match self {
            Self::Registration(object) => {
                buf.push(OBJECT_TAG_REGISTRATION);
                buf.extend_from_slice(&registration_payload(object));
            }
            Self::Submission(object) => {
                buf.push(OBJECT_TAG_SUBMISSION);
                buf.extend_from_slice(&submission_payload(object));
            }
            Self::BatchSubmission(object) => {
                buf.push(OBJECT_TAG_BATCH_SUBMISSION);
                buf.extend_from_slice(&batch_submission_payload(object));
            }
        }
    }

    pub fn decode(src: &mut &[u8]) -> Result<Self, WireError> {
        let tag = *take(src, 1)?.first().expect("one byte requested");
        match tag {
            OBJECT_TAG_REGISTRATION => {
                let payload = take(src, REGISTRATION_PAYLOAD_BYTES)?;
                Ok(Self::Registration(ClientRegistration {
                    matrix_digest: digest_at(payload, 0),
                    matrix_file_root: digest_at(payload, 32),
                    matrix_file_len: u32::from_le_bytes(
                        payload[64..68].try_into().expect("four bytes"),
                    ),
                }))
            }
            OBJECT_TAG_SUBMISSION => {
                let payload = take(src, SUBMISSION_PAYLOAD_BYTES)?;
                Ok(Self::Submission(ClientSubmission {
                    matrix_digest: digest_at(payload, 0),
                    io_commitment: digest_at(payload, 32),
                }))
            }
            OBJECT_TAG_BATCH_SUBMISSION => {
                let payload = take(src, BATCH_SUBMISSION_PAYLOAD_BYTES)?;
                Ok(Self::BatchSubmission(ClientBatchSubmission {
                    batch_class: digest_at(payload, 0),
                    statements_root: digest_at(payload, 32),
                    count: u32::from_le_bytes(payload[64..68].try_into().expect("four bytes")),
                }))
            }
            _ => Err(WireError::BadMarker),
        }
    }

    /// Encoded length of this object.
    pub const fn wire_len(&self) -> usize {
        1 + match self {
            Self::Registration(_) => REGISTRATION_PAYLOAD_BYTES,
            Self::Submission(_) => SUBMISSION_PAYLOAD_BYTES,
            Self::BatchSubmission(_) => BATCH_SUBMISSION_PAYLOAD_BYTES,
        }
    }

    /// The zero-value marker output owner that commits to this object: its
    /// kind's 8-byte tag, then 24 bytes of the object's tagged byte-hash.
    pub fn marker(&self) -> Address {
        let (tag, domain, payload): ([u8; 8], &[u8], Vec<u8>) = match self {
            Self::Registration(object) => (
                CLIENT_REGISTRATION_MARKER_TAG,
                REGISTRATION_COMMITMENT_DOMAIN,
                registration_payload(object).to_vec(),
            ),
            Self::Submission(object) => (
                CLIENT_SUBMISSION_MARKER_TAG,
                SUBMISSION_COMMITMENT_DOMAIN,
                submission_payload(object).to_vec(),
            ),
            Self::BatchSubmission(object) => (
                CLIENT_BATCH_SUBMISSION_MARKER_TAG,
                BATCH_SUBMISSION_COMMITMENT_DOMAIN,
                batch_submission_payload(object).to_vec(),
            ),
        };
        let commitment = poseidon2b_hash_bytes(domain, &payload);
        let mut owner = [0u8; 32];
        owner[..8].copy_from_slice(&tag);
        owner[8..].copy_from_slice(&commitment[..24]);
        Address(owner)
    }
}

fn registration_payload(object: &ClientRegistration) -> [u8; REGISTRATION_PAYLOAD_BYTES] {
    let mut payload = [0u8; REGISTRATION_PAYLOAD_BYTES];
    payload[..32].copy_from_slice(&object.matrix_digest);
    payload[32..64].copy_from_slice(&object.matrix_file_root);
    payload[64..].copy_from_slice(&object.matrix_file_len.to_le_bytes());
    payload
}

fn submission_payload(object: &ClientSubmission) -> [u8; SUBMISSION_PAYLOAD_BYTES] {
    let mut payload = [0u8; SUBMISSION_PAYLOAD_BYTES];
    payload[..32].copy_from_slice(&object.matrix_digest);
    payload[32..].copy_from_slice(&object.io_commitment);
    payload
}

fn batch_submission_payload(object: &ClientBatchSubmission) -> [u8; BATCH_SUBMISSION_PAYLOAD_BYTES] {
    let mut payload = [0u8; BATCH_SUBMISSION_PAYLOAD_BYTES];
    payload[..32].copy_from_slice(&object.batch_class);
    payload[32..64].copy_from_slice(&object.statements_root);
    payload[64..].copy_from_slice(&object.count.to_le_bytes());
    payload
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8], WireError> {
    if src.len() < n {
        return Err(WireError::Truncated);
    }
    let (head, tail) = src.split_at(n);
    *src = tail;
    Ok(head)
}

fn digest_at(bytes: &[u8], offset: usize) -> Digest {
    bytes[offset..offset + 32]
        .try_into()
        .expect("a 32-byte digest")
}

fn take_u64(src: &mut &[u8]) -> Result<u64, WireError> {
    Ok(u64::from_le_bytes(
        take(src, 8)?.try_into().expect("eight bytes"),
    ))
}

/// The kind a marker owner announces, if it carries a marker tag.
pub fn client_object_marker_kind(owner: &Address) -> Option<ClientObjectKind> {
    match owner.0[..8].try_into().expect("eight bytes") {
        CLIENT_REGISTRATION_MARKER_TAG => Some(ClientObjectKind::Registration),
        CLIENT_SUBMISSION_MARKER_TAG => Some(ClientObjectKind::Submission),
        _ => None,
    }
}

/// Whether consensus refuses `owner` as an input owner from v1.5 on: the burn
/// and pool addresses and every marker owner.
pub fn is_client_locked_address(owner: &Address) -> bool {
    *owner == CLIENT_LICENSE_BURN_ADDRESS
        || *owner == CLIENT_LICENSE_POOL_ADDRESS
        || client_object_marker_kind(owner).is_some()
}

/// [`client_object_marker_kind`] at `height`: from the v1.6 height on, a
/// batch submission marker is a marker too. Below it the batch tag means
/// nothing ([`CLIENT_BATCH_SUBMISSION_MARKER_TAG`]).
pub fn client_object_marker_kind_at(
    owner: &Address,
    height: u64,
    batch: &ClientBatchRules,
) -> Option<ClientObjectKind> {
    match client_object_marker_kind(owner) {
        Some(kind) => Some(kind),
        None if batch.active_at(height)
            && owner.0[..8] == CLIENT_BATCH_SUBMISSION_MARKER_TAG =>
        {
            Some(ClientObjectKind::BatchSubmission)
        }
        None => None,
    }
}

/// [`is_client_locked_address`] at `height`: from the v1.6 height on, a batch
/// submission marker owner is locked too; from the v1.7 height on, the
/// bridge's markers (`vault::is_destination_locked_address_at`, rule V5) and
/// the guardians' (`guardian::is_guardian_locked_address_at`, rule M-5); from
/// the return-over-Base height on, the advance's markers
/// (`destination::advance::is_advance_locked_address_at`) and the fast lane's
/// (`destination::fast::is_fast_locked_address_at`); from the fix height on
/// (FIXRC), `JTMADV03` (`destination::advance::is_advance_v3_locked_address_at`);
/// from v1.7.2's height on (R), `JTMBGC01`
/// (`destination::fast::is_game_code_locked_address_at`).
pub fn is_client_locked_address_at(owner: &Address, height: u64, batch: &ClientBatchRules) -> bool {
    *owner == CLIENT_LICENSE_BURN_ADDRESS
        || *owner == CLIENT_LICENSE_POOL_ADDRESS
        || client_object_marker_kind_at(owner, height, batch).is_some()
        || crate::consensus::vault::is_destination_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_ACTIVATION_HEIGHT,
        )
        || crate::consensus::guardian::is_guardian_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_ACTIVATION_HEIGHT,
        )
        || crate::consensus::destination::advance::is_advance_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_BASE_RETURN_HEIGHT,
        )
        || crate::consensus::destination::fast::is_fast_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_BASE_RETURN_HEIGHT,
        )
        || crate::consensus::destination::advance::is_advance_v3_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_RETURN_FIX_HEIGHT,
        )
        || crate::consensus::destination::fast::is_game_code_locked_address_at(
            owner,
            height,
            crate::consensus::params::V1_7_2_ACTIVATION_HEIGHT,
        )
}

/// Root of a matrix file: the byte-hash of its 1 MiB chunk digests, in order.
/// The transport authenticates each chunk against it (M3.7).
pub fn matrix_file_root(file: &[u8]) -> Digest {
    let digests = file
        .chunks(CLIENT_MATRIX_CHUNK_BYTES)
        .enumerate()
        .map(|(index, chunk)| matrix_file_chunk_digest(index as u32, chunk))
        .collect::<Vec<_>>();
    matrix_file_root_from_chunk_digests(file.len() as u64, &digests)
}

/// Digest of chunk `index` of a matrix file.
pub fn matrix_file_chunk_digest(index: u32, chunk: &[u8]) -> Digest {
    poseidon2b_hash_byte_slices(MATRIX_CHUNK_DOMAIN, &[&index.to_le_bytes(), chunk])
}

/// The root over a file's length and its chunk digests, in order.
pub fn matrix_file_root_from_chunk_digests(file_len: u64, digests: &[Digest]) -> Digest {
    let flat = digests.concat();
    poseidon2b_hash_byte_slices(MATRIX_FILE_ROOT_DOMAIN, &[&file_len.to_le_bytes(), &flat])
}

/// Number of chunks of a `file_len`-byte matrix file.
pub const fn matrix_file_chunk_count(file_len: u32) -> usize {
    (file_len as usize).div_ceil(CLIENT_MATRIX_CHUNK_BYTES)
}

const MATRIX_CHUNK_DOMAIN: &[u8] = b"JTM/CONSENSUS/V1.5/CLIENT-MATRIX-FILE/CHUNK";
const MATRIX_FILE_ROOT_DOMAIN: &[u8] = b"JTM/CONSENSUS/V1.5/CLIENT-MATRIX-FILE/ROOT";

/// Chunk size of a matrix file transfer.
pub const CLIENT_MATRIX_CHUNK_BYTES: usize = 1 << 20;

/// Encoded length of a non-empty object section.
pub fn client_objects_section_wire_len(objects: &[ClientObject]) -> usize {
    if objects.is_empty() {
        0
    } else {
        2 + objects.iter().map(ClientObject::wire_len).sum::<usize>()
    }
}

/// Append a block's object section; nothing for an empty list.
pub fn encode_client_objects_section(objects: &[ClientObject], buf: &mut Vec<u8>) {
    if objects.is_empty() {
        return;
    }
    assert!(
        objects.len() <= MAX_BLOCK_CLIENT_OBJECTS,
        "client objects exceed MAX_BLOCK_CLIENT_OBJECTS"
    );
    buf.push(CLIENT_OBJECTS_SECTION_MARKER);
    buf.push(objects.len() as u8);
    for object in objects {
        object.encode(buf);
    }
}

/// Decode the section that follows a block's transactions. An empty input is
/// an empty list; a present section is canonical (marker, count in
/// `1..=MAX_BLOCK_CLIENT_OBJECTS`, objects, nothing after).
pub fn decode_client_objects_section(src: &mut &[u8]) -> Result<Vec<ClientObject>, WireError> {
    let objects = decode_client_objects_section_prefix(src)?;
    if !src.is_empty() {
        return Err(WireError::TrailingBytes);
    }
    Ok(objects)
}

/// [`decode_client_objects_section`] without its final check: from the v1.7
/// height on, the destination section follows this one.
pub fn decode_client_objects_section_prefix(
    src: &mut &[u8],
) -> Result<Vec<ClientObject>, WireError> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    if *take(src, 1)?.first().expect("one byte requested") != CLIENT_OBJECTS_SECTION_MARKER {
        return Err(WireError::BadMarker);
    }
    let count = usize::from(*take(src, 1)?.first().expect("one byte requested"));
    if count == 0 || count > MAX_BLOCK_CLIENT_OBJECTS {
        return Err(WireError::LengthOverflow);
    }
    let mut objects = Vec::with_capacity(count);
    for _ in 0..count {
        objects.push(ClientObject::decode(src)?);
    }
    Ok(objects)
}

// ---------------------------------------------------------------------------
// Registry state
// ---------------------------------------------------------------------------

/// One registry entry, as chain state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientRegistryEntry {
    /// Leaf index in the registry tree (append order).
    pub index: u8,
    pub matrix_digest: Digest,
    pub matrix_file_root: Digest,
    pub matrix_file_len: u32,
    /// Height of the block that registered it.
    pub registered_at: u64,
    /// First height at which a block may carry it.
    pub active_from: u64,
    /// License paid, as owed per destination at registration.
    pub license: LicenseSplit,
}

/// The chain's client registry on one branch: append-only, ordered by
/// registration. A reorg below a registration removes it
/// ([`Self::truncate_above`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClientRegistryState {
    entries: Vec<ClientRegistryEntry>,
}

/// Root of a registry whose leaves are `digests` in index order, padded with
/// zero digests to `2^CLIENT_REGISTRY_DEPTH`. Equal to
/// `HistoryStepClientRegistry::root` for the same entries.
pub fn client_registry_root(digests: &[Digest]) -> Digest {
    assert!(
        digests.len() <= CLIENT_REGISTRY_CAPACITY,
        "registry exceeds its capacity"
    );
    let mut level = digests.to_vec();
    level.resize(CLIENT_REGISTRY_CAPACITY, [0u8; 32]);
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|pair| compress_flat_feed_forward_with_tag(REGISTRY_NODE_TAG, &pair[0], &pair[1]))
            .collect();
    }
    level[0]
}

impl ClientRegistryState {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn entries(&self) -> &[ClientRegistryEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The leaves `D`, in index order (`HistoryStepClientRegistry::new`).
    pub fn digests(&self) -> Vec<Digest> {
        self.entries
            .iter()
            .map(|entry| entry.matrix_digest)
            .collect()
    }

    pub fn root(&self) -> Digest {
        client_registry_root(&self.digests())
    }

    pub fn entry(&self, matrix_digest: &Digest) -> Option<&ClientRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.matrix_digest == *matrix_digest)
    }

    /// The entry a block at `height` may carry: registered, and active
    /// ([`ClientObjectRules::client_active_at`]).
    pub fn check_carriable(
        &self,
        matrix_digest: &Digest,
        height: u64,
        rules: &ClientObjectRules,
    ) -> Result<&ClientRegistryEntry, ClientObjectError> {
        let entry = self
            .entry(matrix_digest)
            .ok_or(ClientObjectError::ClientNotRegistered {
                matrix_digest: *matrix_digest,
            })?;
        if !rules.client_active_at(entry, height) {
            return Err(ClientObjectError::ClientNotYetActive {
                matrix_digest: *matrix_digest,
                active_from: rules.effective_active_from(entry),
            });
        }
        Ok(entry)
    }

    /// Entries whose matrix a node must hold to judge a block at `height`.
    pub fn carriable_at<'a>(
        &'a self,
        height: u64,
        rules: &'a ClientObjectRules,
    ) -> impl Iterator<Item = &'a ClientRegistryEntry> {
        self.entries
            .iter()
            .filter(move |entry| rules.client_active_at(entry, height))
    }

    /// Append one block's registrations (the effect of a validated block).
    pub fn apply(&mut self, effect: &ClientObjectsEffect) {
        for entry in &effect.registrations {
            assert_eq!(
                usize::from(entry.index),
                self.entries.len(),
                "registry entries are appended in index order"
            );
            self.entries.push(*entry);
        }
    }

    /// Drop every entry registered above `height` (a reorg to `height`).
    pub fn truncate_above(&mut self, height: u64) {
        self.entries.retain(|entry| entry.registered_at <= height);
    }

    /// Coinbase raise owed to the miner of the block at `height` by the
    /// licenses' miners shares: each share is spread over the
    /// `rules.dividend_blocks` blocks after its registration, the remainder
    /// of the division in the first of them. Zero under `Burn`/`Treasury`.
    pub fn license_dividend_at(&self, height: u64, rules: &ClientObjectRules) -> u64 {
        let blocks = rules.dividend_blocks.max(1);
        let total: u128 = self
            .entries
            .iter()
            .filter(|entry| entry.license.miners > 0)
            .filter(|entry| height > entry.registered_at && height - entry.registered_at <= blocks)
            .map(|entry| {
                let share = entry.license.miners;
                let each = share / blocks;
                let first = if height == entry.registered_at + 1 {
                    share % blocks
                } else {
                    0
                };
                u128::from(each) + u128::from(first)
            })
            .sum();
        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Canonical bytes, for storage: version, count, then fixed entries.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(2 + self.entries.len() * REGISTRY_ENTRY_BYTES);
        bytes.push(REGISTRY_STATE_VERSION);
        bytes.push(self.entries.len() as u8);
        for entry in &self.entries {
            bytes.push(entry.index);
            bytes.extend_from_slice(&entry.matrix_digest);
            bytes.extend_from_slice(&entry.matrix_file_root);
            bytes.extend_from_slice(&entry.matrix_file_len.to_le_bytes());
            bytes.extend_from_slice(&entry.registered_at.to_le_bytes());
            bytes.extend_from_slice(&entry.active_from.to_le_bytes());
            bytes.extend_from_slice(&entry.license.burn.to_le_bytes());
            bytes.extend_from_slice(&entry.license.miners.to_le_bytes());
            bytes.extend_from_slice(&entry.license.treasury.to_le_bytes());
        }
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        let mut src = bytes;
        if *take(&mut src, 1)?.first().expect("one byte requested") != REGISTRY_STATE_VERSION {
            return Err(WireError::BadMarker);
        }
        let count = usize::from(*take(&mut src, 1)?.first().expect("one byte requested"));
        if count > CLIENT_REGISTRY_CAPACITY {
            return Err(WireError::LengthOverflow);
        }
        let mut entries: Vec<ClientRegistryEntry> = Vec::with_capacity(count);
        for position in 0..count {
            let index = *take(&mut src, 1)?.first().expect("one byte requested");
            let fixed = take(&mut src, 64)?;
            let matrix_file_len =
                u32::from_le_bytes(take(&mut src, 4)?.try_into().expect("four bytes"));
            let entry = ClientRegistryEntry {
                index,
                matrix_digest: digest_at(fixed, 0),
                matrix_file_root: digest_at(fixed, 32),
                matrix_file_len,
                registered_at: take_u64(&mut src)?,
                active_from: take_u64(&mut src)?,
                license: LicenseSplit {
                    burn: take_u64(&mut src)?,
                    miners: take_u64(&mut src)?,
                    treasury: take_u64(&mut src)?,
                },
            };
            let previous = entries.last();
            if usize::from(index) != position
                || entry.matrix_digest == [0u8; 32]
                || entry.active_from < entry.registered_at
                || previous.is_some_and(|previous| previous.registered_at > entry.registered_at)
                || entries
                    .iter()
                    .any(|other| other.matrix_digest == entry.matrix_digest)
            {
                return Err(WireError::NonCanonicalBody);
            }
            entries.push(entry);
        }
        if !src.is_empty() {
            return Err(WireError::TrailingBytes);
        }
        Ok(Self { entries })
    }
}

const REGISTRY_STATE_VERSION: u8 = 1;
const REGISTRY_ENTRY_BYTES: usize = 1 + 32 + 32 + 4 + 8 + 8 + 3 * 8;

// ---------------------------------------------------------------------------
// Block validation
// ---------------------------------------------------------------------------

/// What a valid block does to the client state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClientObjectsEffect {
    /// Entries appended, in order.
    pub registrations: Vec<ClientRegistryEntry>,
    /// The submission the block pays, if any.
    pub submission: Option<ClientSubmission>,
    /// The batch submission the block pays, if any (v1.6).
    pub batch_submission: Option<ClientBatchSubmission>,
    /// Coinbase raise owed to this block's miner (`Miners` variants).
    pub license_dividend: u64,
}

/// The client a block's HistoryStep IO carries (`client_present = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarriedClient {
    pub matrix_digest: Digest,
    pub io_commitment: Digest,
}

/// The batch a v1.6 block's HistoryStep IO carries (`batch_present = 1`):
/// what its batch lanes publish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CarriedBatch {
    /// Root of the ordered `(D, io_commitment)` tree of the clients covered.
    pub statements_root: Digest,
    /// `n` of the count lane `g^n`.
    pub count: u64,
    /// The registry entries the batch uses, in index order
    /// ([`CLIENT_REGISTRY_CAPACITY`] of them).
    pub mask: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClientObjectError {
    /// A block below the v1.5 height carries objects.
    ObjectsBeforeActivation,
    /// The object list is not exactly the openings of the block's markers,
    /// in order: a body that does not match its own commitments.
    ObjectsDoNotMatchMarkers,
    /// A logical transaction carries more than one marker.
    MultipleMarkersInTransaction {
        group: usize,
    },
    /// A marker output carries value (it would be locked forever).
    MarkerCarriesValue {
        group: usize,
    },
    /// A system record (coinbase, development payout) carries a marker.
    MarkerInSystemRecord,
    /// A live input is owned by the burn or pool address or by a marker.
    SpendFromLockedAddress {
        owner: Address,
    },
    NullMatrixDigest,
    NullMatrixFileRoot,
    MatrixFileLength {
        len: u32,
        max: u32,
    },
    DuplicateRegistration {
        matrix_digest: Digest,
    },
    /// A registration of a matrix digest the client catalogue does not list.
    NotInCatalogue {
        matrix_digest: Digest,
    },
    RegistryFull {
        capacity: usize,
    },
    /// The paying transaction sends nothing to a license destination.
    LicenseMissing {
        destination: Address,
        required: u64,
    },
    /// The paying transaction sends too little to a license destination.
    LicenseUnderpaid {
        destination: Address,
        required: u64,
        paid: u64,
    },
    TooManySubmissions,
    ClientNotRegistered {
        matrix_digest: Digest,
    },
    ClientNotYetActive {
        matrix_digest: Digest,
        active_from: u64,
    },
    SubmissionFeeTooLow {
        required: u64,
        paid: u64,
    },
    /// A submission is paid but the block's IO does not carry that client.
    SubmissionNotCarried,
    /// The block's transactions are not a canonical page stream.
    PageStream,
    /// A paying transaction offered alone: it is minable only together with
    /// the object its marker names, and travels with it.
    PaymentWithoutObject,
    /// A block at a v1.5 height whose verified terminal has no client lanes.
    ClientLanesMissing,
    /// A block below the v1.5 height whose verified terminal has client lanes.
    UnexpectedClientLanes,
    /// A v1.5 client submission in a block at a v1.6 height: its client slot
    /// carries a batch.
    ClientSubmissionInBatchSlot,
    /// A batch submission below the v1.6 height.
    BatchSubmissionBeforeV1_6,
    /// A batch submission while the batch class is not a consensus constant
    /// yet ([`CLIENT_BATCH_CLASS`] unset).
    BatchClassUnset,
    /// A batch submission naming another class than the chain's.
    ForeignBatchClass {
        batch_class: Digest,
    },
    /// A batch covering no client, or more than the bound.
    BatchCount {
        count: u64,
        max: u32,
    },
    /// A batch submission is paid but the block's IO does not carry that
    /// batch.
    BatchSubmissionNotCarried,
    /// A carried batch uses a registry entry that is not a form-Z catalogue
    /// entry ([`check_batch_mask_form_z`], v1.6).
    BatchEntryNotFormZ {
        matrix_digest: Digest,
    },
    /// Batch lanes in a block below the v1.6 height.
    UnexpectedBatchLanes,
    /// The registry leaves a terminal publishes are not the chain's registry
    /// after the block (its parent's entries, then its own registrations).
    RegistryLeavesMismatch,
    /// The registry a state snapshot carries is not the one its state and
    /// headers prove ([`SnapshotRegistryCheck`]).
    SnapshotRegistry {
        reason: &'static str,
    },
}

impl ClientObjectError {
    /// Whether this refusal proves the **block** invalid — its header can be
    /// condemned for good — rather than the bytes a peer served for it.
    ///
    /// Every rule here is checked after the transactions matched the header
    /// (`tx_root`), so it judges what the header commits to; the exceptions
    /// are the object section itself, which the header commits to only
    /// through the markers: objects that do not open the markers
    /// (`ObjectsDoNotMatchMarkers`) or objects attached below the v1.5 height
    /// (`ObjectsBeforeActivation`) may be a relay's tampering with an honest
    /// block, so they condemn the source, not the header.
    pub fn condemns_block(&self) -> bool {
        !matches!(
            self,
            Self::ObjectsDoNotMatchMarkers | Self::ObjectsBeforeActivation
        )
    }
}

/// A digest as every listing, file name and RPC answer shows it: hex.
struct DigestHex<'a>(&'a Digest);

impl std::fmt::Display for DigestHex<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// The refusal's name and fields, its digests in hex and its addresses in
/// bech32m (the derived `Debug` prints them as decimal byte arrays).
impl std::fmt::Display for ClientObjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SpendFromLockedAddress { owner } => {
                write!(f, "SpendFromLockedAddress {{ owner: {owner} }}")
            }
            Self::DuplicateRegistration { matrix_digest } => write!(
                f,
                "DuplicateRegistration {{ matrix_digest: {} }}",
                DigestHex(matrix_digest)
            ),
            Self::NotInCatalogue { matrix_digest } => write!(
                f,
                "NotInCatalogue {{ matrix_digest: {} }}",
                DigestHex(matrix_digest)
            ),
            Self::BatchEntryNotFormZ { matrix_digest } => write!(
                f,
                "BatchEntryNotFormZ {{ matrix_digest: {} }}",
                DigestHex(matrix_digest)
            ),
            Self::ClientNotRegistered { matrix_digest } => write!(
                f,
                "ClientNotRegistered {{ matrix_digest: {} }}",
                DigestHex(matrix_digest)
            ),
            Self::ClientNotYetActive {
                matrix_digest,
                active_from,
            } => write!(
                f,
                "ClientNotYetActive {{ matrix_digest: {}, active_from: {active_from} }}",
                DigestHex(matrix_digest)
            ),
            Self::LicenseMissing {
                destination,
                required,
            } => write!(
                f,
                "LicenseMissing {{ destination: {destination}, required: {required} }}"
            ),
            Self::LicenseUnderpaid {
                destination,
                required,
                paid,
            } => write!(
                f,
                "LicenseUnderpaid {{ destination: {destination}, required: {required}, paid: {paid} }}"
            ),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for ClientObjectError {}

/// Native validation of one block's client objects against the registry of
/// its parent, on its own branch. Pure; returns the effect to apply. The
/// v1.6 batch slot under the rules of this binary ([`ClientBatchRules`]).
pub fn validate_block_client_objects(
    block: &Block,
    objects: &[ClientObject],
    parent: &BlockHeader,
    registry: &ClientRegistryState,
    rules: &ClientObjectRules,
) -> Result<ClientObjectsEffect, ClientObjectError> {
    validate_block_client_objects_with(
        block,
        objects,
        parent,
        registry,
        rules,
        &ClientBatchRules::current(),
    )
}

/// [`validate_block_client_objects`] with the batch slot's rules injected.
pub fn validate_block_client_objects_with(
    block: &Block,
    objects: &[ClientObject],
    parent: &BlockHeader,
    registry: &ClientRegistryState,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<ClientObjectsEffect, ClientObjectError> {
    let height = block.header.height;
    if !rules.active_at(height) {
        return if objects.is_empty() {
            Ok(ClientObjectsEffect::default())
        } else {
            Err(ClientObjectError::ObjectsBeforeActivation)
        };
    }
    let stream = validate_block_page_stream(&block.transactions)
        .map_err(|_| ClientObjectError::PageStream)?;
    let (system, user) = block.transactions.split_at(stream.user_start_index);
    if system.iter().any(|record| {
        record
            .body
            .live_outputs()
            .any(|(_, output)| client_object_marker_kind_at(&output.owner, height, batch).is_some())
    }) {
        return Err(ClientObjectError::MarkerInSystemRecord);
    }

    // Spends from locked owners; then each group's marker, if any.
    let mut marked = Vec::new();
    for (group_index, group) in stream.groups.iter().enumerate() {
        if is_client_locked_address_at(&group.spend.input_owner, height, batch) {
            return Err(ClientObjectError::SpendFromLockedAddress {
                owner: group.spend.input_owner,
            });
        }
        let pages = &user[usize::from(group.start_page)..group.end_page_exclusive()];
        let mut marker = None;
        for (_, output) in pages.iter().flat_map(|page| page.body.live_outputs()) {
            if let Some(kind) = client_object_marker_kind_at(&output.owner, height, batch) {
                if output.amount != 0 {
                    return Err(ClientObjectError::MarkerCarriesValue { group: group_index });
                }
                if marker.replace((kind, output.owner)).is_some() {
                    return Err(ClientObjectError::MultipleMarkersInTransaction {
                        group: group_index,
                    });
                }
            }
        }
        if let Some((kind, owner)) = marker {
            marked.push((group_index, kind, owner));
        }
    }

    // The object list is exactly the markers' openings, in order.
    if marked.len() != objects.len()
        || marked
            .iter()
            .zip(objects)
            .any(|((_, kind, owner), object)| object.kind() != *kind || object.marker() != *owner)
    {
        return Err(ClientObjectError::ObjectsDoNotMatchMarkers);
    }

    let split = rules.destination.split(rules.license_micro);
    let mut registered: BTreeSet<Digest> = registry
        .entries()
        .iter()
        .map(|entry| entry.matrix_digest)
        .collect();
    let mut effect = ClientObjectsEffect {
        license_dividend: registry.license_dividend_at(height, rules),
        ..ClientObjectsEffect::default()
    };
    for ((group_index, _, _), object) in marked.iter().zip(objects) {
        let group = &stream.groups[*group_index];
        let pages = &user[usize::from(group.start_page)..group.end_page_exclusive()];
        match object {
            ClientObject::Registration(registration) => {
                if registration.matrix_digest == [0u8; 32] {
                    return Err(ClientObjectError::NullMatrixDigest);
                }
                if registration.matrix_file_root == [0u8; 32] {
                    return Err(ClientObjectError::NullMatrixFileRoot);
                }
                if registration.matrix_file_len == 0
                    || registration.matrix_file_len > rules.max_matrix_file_bytes
                {
                    return Err(ClientObjectError::MatrixFileLength {
                        len: registration.matrix_file_len,
                        max: rules.max_matrix_file_bytes,
                    });
                }
                // The v1.5 catalogue below the v1.6 height; from it on, the
                // form-Z one only: a v1.5 entry has no use at V1_6 and would
                // spend a registry leaf.
                if !registrable_at(&registration.matrix_digest, rules, batch, height) {
                    return Err(ClientObjectError::NotInCatalogue {
                        matrix_digest: registration.matrix_digest,
                    });
                }
                if !registered.insert(registration.matrix_digest) {
                    return Err(ClientObjectError::DuplicateRegistration {
                        matrix_digest: registration.matrix_digest,
                    });
                }
                let index = registry.len() + effect.registrations.len();
                if index >= rules.registry_capacity.min(CLIENT_REGISTRY_CAPACITY) {
                    return Err(ClientObjectError::RegistryFull {
                        capacity: rules.registry_capacity.min(CLIENT_REGISTRY_CAPACITY),
                    });
                }
                check_license_paid(pages, split, rules.destination)?;
                effect.registrations.push(ClientRegistryEntry {
                    index: index as u8,
                    matrix_digest: registration.matrix_digest,
                    matrix_file_root: registration.matrix_file_root,
                    matrix_file_len: registration.matrix_file_len,
                    registered_at: height,
                    active_from: height.saturating_add(rules.activation_delay_at(height)),
                    license: split,
                });
            }
            ClientObject::Submission(submission) => {
                if batch.active_at(height) {
                    return Err(ClientObjectError::ClientSubmissionInBatchSlot);
                }
                if effect.submission.is_some() {
                    return Err(ClientObjectError::TooManySubmissions);
                }
                registry.check_carriable(&submission.matrix_digest, height, rules)?;
                let required = fee_breakdown(
                    u64::from(group.spend.live_inputs),
                    u64::from(group.spend.live_outputs),
                    parent.active_slot_count,
                    parent.log_slots,
                )
                .required_total
                .saturating_add(rules.submission_fee_micro);
                if group.spend.fee < required {
                    return Err(ClientObjectError::SubmissionFeeTooLow {
                        required,
                        paid: group.spend.fee,
                    });
                }
                effect.submission = Some(*submission);
            }
            ClientObject::BatchSubmission(submission) => {
                if !batch.active_at(height) {
                    return Err(ClientObjectError::BatchSubmissionBeforeV1_6);
                }
                if effect.batch_submission.is_some() {
                    return Err(ClientObjectError::TooManySubmissions);
                }
                match batch.batch_class {
                    None => return Err(ClientObjectError::BatchClassUnset),
                    Some(class) if class != submission.batch_class => {
                        return Err(ClientObjectError::ForeignBatchClass {
                            batch_class: submission.batch_class,
                        })
                    }
                    Some(_) => {}
                }
                check_batch_count(u64::from(submission.count), batch)?;
                let required = fee_breakdown(
                    u64::from(group.spend.live_inputs),
                    u64::from(group.spend.live_outputs),
                    parent.active_slot_count,
                    parent.log_slots,
                )
                .required_total
                .saturating_add(rules.submission_fee_micro);
                if group.spend.fee < required {
                    return Err(ClientObjectError::SubmissionFeeTooLow {
                        required,
                        paid: group.spend.fee,
                    });
                }
                effect.batch_submission = Some(*submission);
            }
        }
    }
    Ok(effect)
}

/// The paying transaction sends at least each destination's share.
fn check_license_paid(
    pages: &[jetsam_tx::Transaction],
    split: LicenseSplit,
    destination: LicenseDestination,
) -> Result<(), ClientObjectError> {
    let owed = [
        (Some(CLIENT_LICENSE_BURN_ADDRESS), split.burn),
        (Some(CLIENT_LICENSE_POOL_ADDRESS), split.miners),
        (destination.treasury_address(), split.treasury),
    ];
    for (address, required) in owed {
        if required == 0 {
            continue;
        }
        let address = address.expect("a treasury share has a treasury address");
        let paid: u128 = pages
            .iter()
            .flat_map(|page| page.body.live_outputs())
            .filter(|(_, output)| output.owner == address)
            .map(|(_, output)| u128::from(output.amount))
            .sum();
        if paid == 0 {
            return Err(ClientObjectError::LicenseMissing {
                destination: address,
                required,
            });
        }
        if paid < u128::from(required) {
            return Err(ClientObjectError::LicenseUnderpaid {
                destination: address,
                required,
                paid: paid as u64,
            });
        }
    }
    Ok(())
}

/// The checks of a registration's paying transaction `pages` a node runs
/// before holding it for its miner (M3.8), against the rules the block will
/// be judged by: the registration itself is admissible (non-null `D` and file
/// root, a file length in bounds, `D` in the catalogue), the transaction
/// carries exactly one marker, of zero value, opening this registration, and
/// pays the license to every destination of D5. What depends on the chain
/// (registry full, `D` already registered, the transaction's inputs) is
/// checked by the block.
pub fn check_registration_payment(
    pages: &[jetsam_tx::Transaction],
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    check_registration_admissible(registration, rules)?;
    check_registration_paid(pages, registration, rules)
}

/// [`check_registration_payment`] for a registration a node holds or relays
/// without knowing the height of the block that will carry it: the
/// registration [`check_registration_relayable`], then its payment.
pub fn check_registration_payment_relayable(
    pages: &[jetsam_tx::Transaction],
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    check_registration_relayable(registration, rules, batch)?;
    check_registration_paid(pages, registration, rules)
}

/// A registration a node holds or relays without the height of the block
/// that will carry it: its shape, and its `D` listed by the v1.5
/// catalogue or — on a build whose v1.6 clock is armed — by the form-Z one.
/// The block judges it at its height ([`registrable_at`]).
pub fn check_registration_relayable(
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    check_registration_shape(registration, rules)?;
    if !rules.lists(&registration.matrix_digest)
        && !(batch.activation_height.is_some() && batch.lists(&registration.matrix_digest))
    {
        return Err(ClientObjectError::NotInCatalogue {
            matrix_digest: registration.matrix_digest,
        });
    }
    Ok(())
}

/// The transaction `pages` opens exactly `registration` (one zero-value
/// marker) and pays its license.
fn check_registration_paid(
    pages: &[jetsam_tx::Transaction],
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    let marker = ClientObject::Registration(*registration).marker();
    let mut markers = pages
        .iter()
        .flat_map(|page| page.body.live_outputs())
        .filter(|(_, output)| client_object_marker_kind(&output.owner).is_some());
    match (markers.next(), markers.next()) {
        (Some((_, output)), None) if output.owner == marker => {
            if output.amount != 0 {
                return Err(ClientObjectError::MarkerCarriesValue { group: 0 });
            }
        }
        (Some(_), Some(_)) => {
            return Err(ClientObjectError::MultipleMarkersInTransaction { group: 0 })
        }
        _ => return Err(ClientObjectError::ObjectsDoNotMatchMarkers),
    }
    check_license_paid(
        pages,
        rules.destination.split(rules.license_micro),
        rules.destination,
    )
}

/// Whether a block at `height` may register `digest`: listed by the v1.5
/// catalogue below the v1.6 height, by the form-Z one from it on. The one
/// rule block validation, the snapshot check
/// and a wallet's pre-check read.
pub fn registrable_at(
    digest: &Digest,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
    height: u64,
) -> bool {
    if batch.active_at(height) {
        batch.lists(digest)
    } else {
        rules.lists(digest)
    }
}

/// [`check_registration_admissible`] for a block at `height`: `D` must
/// be [`registrable_at`] that height.
pub fn check_registration_admissible_at(
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
    height: u64,
) -> Result<(), ClientObjectError> {
    check_registration_shape(registration, rules)?;
    if !registrable_at(&registration.matrix_digest, rules, batch, height) {
        return Err(ClientObjectError::NotInCatalogue {
            matrix_digest: registration.matrix_digest,
        });
    }
    Ok(())
}

/// The checks of a registration alone, before anything pays it: a non-null
/// `D` and file root, a file length in bounds, `D` in the catalogue. A wallet
/// runs them before building a license payment (a payment for a registration
/// no block can carry would hold its inputs until it expires).
pub fn check_registration_admissible(
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    check_registration_shape(registration, rules)?;
    if !rules.lists(&registration.matrix_digest) {
        return Err(ClientObjectError::NotInCatalogue {
            matrix_digest: registration.matrix_digest,
        });
    }
    Ok(())
}

/// A non-null `D` and file root, a file length in bounds.
fn check_registration_shape(
    registration: &ClientRegistration,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    if registration.matrix_digest == [0u8; 32] {
        return Err(ClientObjectError::NullMatrixDigest);
    }
    if registration.matrix_file_root == [0u8; 32] {
        return Err(ClientObjectError::NullMatrixFileRoot);
    }
    if registration.matrix_file_len == 0
        || registration.matrix_file_len > rules.max_matrix_file_bytes
    {
        return Err(ClientObjectError::MatrixFileLength {
            len: registration.matrix_file_len,
            max: rules.max_matrix_file_bytes,
        });
    }
    Ok(())
}

/// Upper bound of one client proof on the wire: the fixed, unshared length
/// of the pinned client form (m = 22, decision D2), as computed by
/// `history_step_client_proof_max_wire_bytes` (pinned against it by
/// `jetsam_recursive/tests/client_registry_chain_state.rs`). The transport
/// refuses a longer proof before reading it.
pub const CLIENT_PROOF_MAX_WIRE_BYTES: usize = 509_009;

/// Whether the logical transaction `pages` pays `submission`: exactly one
/// marker output among its live outputs, of zero value, opening it.
pub fn pays_submission(pages: &[jetsam_tx::TxPage], submission: &ClientSubmission) -> bool {
    let marker = ClientObject::Submission(*submission).marker();
    let mut markers = pages
        .iter()
        .flat_map(|page| page.body.live_outputs())
        .filter(|(_, output)| client_object_marker_kind(&output.owner).is_some());
    matches!(
        (markers.next(), markers.next()),
        (Some((_, output)), None) if output.owner == marker && output.amount == 0
    )
}

/// Upper bound of one v1.6 batch proof on the wire: the fixed
/// bound of the batch class's encoding (version, Link-only sidecar,
/// commitment root, IO, field proof with shared paths), as computed by
/// `jetsam_recursive`'s `client_batch_proof_max_wire_bytes` at the production
/// class (m = 22) and pinned against it by its gate. The transport refuses
/// a longer batch before reading it. **v1.6 only**: the v1.5 client bound
/// [`CLIENT_PROOF_MAX_WIRE_BYTES`] is unchanged.
pub const CLIENT_BATCH_PROOF_MAX_WIRE_BYTES: usize = 889_492;

/// Whether the logical transaction `pages` pays the batch `submission`
/// (v1.6): exactly one marker output among its live outputs (of any kind),
/// of zero value, opening it.
pub fn pays_batch_submission(pages: &[jetsam_tx::TxPage], submission: &ClientBatchSubmission) -> bool {
    let marker = ClientObject::BatchSubmission(*submission).marker();
    let mut markers = pages
        .iter()
        .flat_map(|page| page.body.live_outputs())
        .filter(|(_, output)| {
            client_object_marker_kind(&output.owner).is_some()
                || output.owner.0[..8] == CLIENT_BATCH_SUBMISSION_MARKER_TAG
        });
    matches!(
        (markers.next(), markers.next()),
        (Some((_, output)), None) if output.owner == marker && output.amount == 0
    )
}

/// Mempool policy for one plain logical transaction (`pages`) offered for
/// the block at `next_height`: a spend from a locked owner can never be mined,
/// and a paying transaction (one with a marker) is mined only with its object.
pub fn check_plain_transaction(
    pages: &[jetsam_tx::TxPage],
    next_height: u64,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    check_plain_transaction_with(pages, next_height, rules, &ClientBatchRules::current())
}

/// [`check_plain_transaction`] with the batch slot's rules injected: from the
/// v1.6 height on, a batch marker is a marker too.
pub fn check_plain_transaction_with(
    pages: &[jetsam_tx::TxPage],
    next_height: u64,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    if !rules.active_at(next_height) {
        return Ok(());
    }
    if let Some(owner) = pages
        .iter()
        .map(|page| page.body.input_owner)
        .find(|owner| is_client_locked_address_at(owner, next_height, batch))
    {
        return Err(ClientObjectError::SpendFromLockedAddress { owner });
    }
    if pages
        .iter()
        .flat_map(|page| page.body.live_outputs())
        .any(|(_, output)| client_object_marker_kind_at(&output.owner, next_height, batch).is_some())
    {
        return Err(ClientObjectError::PaymentWithoutObject);
    }
    Ok(())
}

/// The cross-check between a block's paid submission and the client its
/// HistoryStep IO carries, once the IO is parsed: a paid submission must be
/// carried, and a carried client must be registered and active (a carried
/// client without a submission is allowed: the miner carries it for free).
pub fn check_carried_client(
    effect: &ClientObjectsEffect,
    carried: Option<CarriedClient>,
    registry: &ClientRegistryState,
    height: u64,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    if let Some(submission) = effect.submission {
        match carried {
            Some(client)
                if client.matrix_digest == submission.matrix_digest
                    && client.io_commitment == submission.io_commitment => {}
            _ => return Err(ClientObjectError::SubmissionNotCarried),
        }
    }
    if let Some(client) = carried {
        registry.check_carriable(&client.matrix_digest, height, rules)?;
    }
    Ok(())
}

/// The client lanes a verified v1.5 terminal publishes (M3.8): what the
/// node reads out of a block's public IO and checks natively against the
/// chain, on the block's own branch. `Default` is "no client lanes", the
/// answer of every generation without the client slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TerminalClientView {
    /// The client the block carries (`client_present = 1`).
    pub carried: Option<CarriedClient>,
    /// The registry leaves the block publishes, in index order (zero for an
    /// empty entry), [`CLIENT_REGISTRY_CAPACITY`] of them; `None` under a
    /// generation without the client slot.
    pub registry_leaves: Option<Vec<Digest>>,
    /// The batch the block carries (`batch_present = 1`, v1.6).
    pub batch: Option<CarriedBatch>,
}

/// The client state a suffix's bodies leave at its tip, every block judged
/// ([`judge_suffix_client_objects`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JudgedSuffixClientObjects {
    /// The registry of the tip's parent, on the suffix's branch.
    pub tip_parent_registry: ClientRegistryState,
    /// What the tip's own objects do (its registrations, its submission).
    pub tip_effect: ClientObjectsEffect,
}

impl JudgedSuffixClientObjects {
    /// The registry leaves the tip's terminal must publish
    /// ([`registry_leaves_after`]).
    pub fn tip_leaves(&self) -> Vec<Digest> {
        registry_leaves_after(&self.tip_parent_registry, &self.tip_effect)
    }

    /// Every native check of the tip's terminal client lanes
    /// ([`check_terminal_client_view`]), on the suffix's branch.
    pub fn check_tip_view(
        &self,
        view: &TerminalClientView,
        tip_height: u64,
        rules: &ClientObjectRules,
    ) -> Result<(), ClientObjectError> {
        check_terminal_client_view(
            view,
            &self.tip_effect,
            &self.tip_parent_registry,
            tip_height,
            rules,
        )
    }
}

/// Why [`judge_suffix_client_objects`] refused a suffix, and which body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SuffixClientObjectsRefusal {
    /// Body `index` is not the one its header commits to (`tx_root`): the
    /// bytes of whoever served it, not the block.
    BodyNotCommitted { index: usize },
    /// Block `index` breaks a native client-object rule
    /// ([`ClientObjectError::condemns_block`] tells the block's fault from
    /// a relay's tampering with the object section).
    Refused {
        index: usize,
        error: ClientObjectError,
    },
}

/// The native client-object rules of block validation
/// ([`validate_block_client_objects`]) applied to a suffix's bodies, block
/// by block, on the branch whose registry at `base_header`'s height is
/// `base` (a registry known at a later height, truncated): a registration
/// enters the registry only once its block's rules accepted it (closed
/// catalogue, license, uniqueness, capacity). From the v1.5 height on, each
/// body is first checked to be the one its header commits to, so a refusal
/// judges the block, not a relay's bytes.
///
/// This is what a node knows of a suffix **before** it concludes that a live
/// lane whose matrix it lacks has no verdict (review B2: leaves counted from
/// unjudged bodies let an attacker's own `D`, outside the catalogue, hold
/// every node without a verdict). Below the v1.5 height a block carries no
/// object and nothing is refused.
pub fn judge_suffix_client_objects(
    base: &ClientRegistryState,
    base_header: &BlockHeader,
    blocks: &[Block],
    rules: &ClientObjectRules,
) -> Result<JudgedSuffixClientObjects, SuffixClientObjectsRefusal> {
    let mut registry = base.clone();
    registry.truncate_above(base_header.height);
    let mut tip_parent_registry = registry.clone();
    let mut tip_effect = ClientObjectsEffect::default();
    let mut parent = base_header;
    for (index, block) in blocks.iter().enumerate() {
        if rules.active_at(block.header.height)
            && crate::block::try_compute_tx_root(&block.transactions)
                .map_or(true, |root| root != block.header.tx_root)
        {
            return Err(SuffixClientObjectsRefusal::BodyNotCommitted { index });
        }
        let effect =
            validate_block_client_objects(block, &block.client_objects, parent, &registry, rules)
                .map_err(|error| SuffixClientObjectsRefusal::Refused { index, error })?;
        tip_parent_registry = registry.clone();
        registry.apply(&effect);
        tip_effect = effect;
        parent = &block.header;
    }
    Ok(JudgedSuffixClientObjects {
        tip_parent_registry,
        tip_effect,
    })
}

/// The registry leaves a v1.5 block must publish: its parent's registered
/// digests, then the digests its own registrations append, zero-padded to
/// [`CLIENT_REGISTRY_CAPACITY`] (the IO carries the state **after** the
/// block's registrations).
pub fn registry_leaves_after(
    parent: &ClientRegistryState,
    effect: &ClientObjectsEffect,
) -> Vec<Digest> {
    let mut leaves = parent.digests();
    leaves.extend(effect.registrations.iter().map(|entry| entry.matrix_digest));
    leaves.resize(CLIENT_REGISTRY_CAPACITY.max(leaves.len()), [0u8; 32]);
    leaves
}

/// The native checks of a block's terminal client lanes (M3.8), run where the
/// node reads the IO, against the registry of the block's parent on its own
/// branch and the effect of its own objects:
///
/// - below the v1.5 height a terminal has no client lanes;
/// - from it on it has them, and its leaves are exactly
///   [`registry_leaves_after`] — the relation proves the leaves append-only
///   and every client verified against its leaf; that they are the chain's
///   registrations is this native check;
/// - a paid submission is the carried client, and a carried client is
///   registered and carriable at this height ([`check_carried_client`]).
pub fn check_terminal_client_view(
    view: &TerminalClientView,
    effect: &ClientObjectsEffect,
    parent_registry: &ClientRegistryState,
    height: u64,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    check_terminal_client_view_with(
        view,
        effect,
        parent_registry,
        height,
        rules,
        &ClientBatchRules::current(),
    )
}

/// [`check_terminal_client_view`] with the batch slot's rules injected. From
/// the v1.6 height on, a terminal carries batch lanes instead of client lanes
/// ([`check_carried_batch`]); below it, it carries none.
pub fn check_terminal_client_view_with(
    view: &TerminalClientView,
    effect: &ClientObjectsEffect,
    parent_registry: &ClientRegistryState,
    height: u64,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    if !rules.active_at(height) {
        return if view.registry_leaves.is_none() && view.carried.is_none() && view.batch.is_none() {
            Ok(())
        } else {
            Err(ClientObjectError::UnexpectedClientLanes)
        };
    }
    let leaves = view
        .registry_leaves
        .as_ref()
        .ok_or(ClientObjectError::ClientLanesMissing)?;
    if *leaves != registry_leaves_after(parent_registry, effect) {
        return Err(ClientObjectError::RegistryLeavesMismatch);
    }
    if batch.active_at(height) {
        if view.carried.is_some() {
            return Err(ClientObjectError::UnexpectedClientLanes);
        }
        return check_carried_batch(
            effect,
            view.batch.as_ref(),
            leaves,
            parent_registry,
            height,
            rules,
            batch,
        );
    }
    if view.batch.is_some() {
        return Err(ClientObjectError::UnexpectedBatchLanes);
    }
    check_carried_client(effect, view.carried, parent_registry, height, rules)
}

/// The cross-check between a v1.6 block's paid batch submission and the
/// batch its IO carries, once the IO is parsed: a paid batch must be the
/// carried one (class by the relation, root and count by the lanes), and a
/// carried batch covers between one and the bound clients, every registry
/// entry it uses carriable at this height ([`check_batch_mask_carriable`]).
/// A carried batch without a submission is allowed: the miner carries it for
/// free.
pub fn check_carried_batch(
    effect: &ClientObjectsEffect,
    carried: Option<&CarriedBatch>,
    leaves: &[Digest],
    registry: &ClientRegistryState,
    height: u64,
    rules: &ClientObjectRules,
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    if let Some(submission) = effect.batch_submission {
        match carried {
            Some(carried)
                if carried.statements_root == submission.statements_root
                    && carried.count == u64::from(submission.count) => {}
            _ => return Err(ClientObjectError::BatchSubmissionNotCarried),
        }
    }
    if let Some(carried) = carried {
        check_batch_count(carried.count, batch)?;
        check_batch_mask_carriable(&carried.mask, leaves, registry, height, rules)?;
        check_batch_mask_form_z(&carried.mask, leaves, batch)?;
    }
    Ok(())
}

/// Every registry entry a batch uses (`mask`, over the block's registry
/// `leaves`) is a form-Z catalogue entry ([`ClientBatchRules::catalogue`],
/// v1.6): a v1.6 batch class verifies form-Z client proofs, whose
/// lincheck it folds stripped of the form's tautologies, which is a claim
/// about the registered matrix only if that matrix is a form-Z matrix. An
/// entry of the v1.5 form (registered before v1.6) is refused, carriable or
/// not; an entry the batch does not use is asked nothing.
pub fn check_batch_mask_form_z(
    mask: &[bool],
    leaves: &[Digest],
    batch: &ClientBatchRules,
) -> Result<(), ClientObjectError> {
    for (used, leaf) in mask.iter().zip(leaves) {
        if *used && !batch.lists(leaf) {
            return Err(ClientObjectError::BatchEntryNotFormZ { matrix_digest: *leaf });
        }
    }
    Ok(())
}

/// A batch covers between one and [`ClientBatchRules::max_clients`] clients.
fn check_batch_count(count: u64, batch: &ClientBatchRules) -> Result<(), ClientObjectError> {
    if count == 0 || count > u64::from(batch.max_clients) {
        return Err(ClientObjectError::BatchCount {
            count,
            max: batch.max_clients,
        });
    }
    Ok(())
}

/// Every registry entry a batch uses (`mask`, over the block's registry
/// `leaves`) is carriable at `height`: THE activation predicate of the v1.5
/// client slot, [`ClientRegistryState::check_carriable`] (registered, and
/// active by [`ClientObjectRules::client_active_at`]), the entry found at the
/// mask's index. An entry the batch does not use is asked nothing. One
/// implementation: the native preparation of a batch in `jetsam_recursive`
/// calls this one.
pub fn check_batch_mask_carriable(
    mask: &[bool],
    leaves: &[Digest],
    registry: &ClientRegistryState,
    height: u64,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    for (index, (used, leaf)) in mask.iter().zip(leaves).enumerate() {
        if !*used {
            continue;
        }
        let entry = registry.check_carriable(leaf, height, rules)?;
        if usize::from(entry.index) != index {
            return Err(ClientObjectError::ClientNotRegistered {
                matrix_digest: *leaf,
            });
        }
    }
    Ok(())
}

/// Authenticate the client registry a state snapshot carries (M3.8) against
/// the snapshot's own state and the header chain, for a node installed from a
/// snapshot to start from the exact registry, verified.
///
/// The registry is not in the state root, but every registration left a
/// permanent trace in the state: its paying transaction's **marker output**,
/// a zero-value slot owned by `tag ‖ hash(D, file root, file length)`, which
/// no one can spend (refused from v1.5 on), and whose `creation_id` is the
/// allocation cursor of the block that minted it. So:
///
/// - each entry's marker opens exactly one slot minted after the v1.5 height,
///   of zero value, by the block the entry names: `alloc(r − 1) < creation_id
///   ≤ alloc(r)`, with `J ≤ r ≤ F` — this authenticates `D`, the file root and
///   length, and `registered_at`; the entries' indices follow the order their
///   markers were minted in (several per block are possible);
/// - `active_from` and the license are what the rules give at `r`
///   ([`ClientObjectRules::activation_delay_at`]);
/// - every registration marker minted after the v1.5 height opens an entry:
///   the registry omits none (they are counted while the slots stream past).
///
/// Below the v1.5 height the registry is empty. What a snapshot node cannot
/// re-check, as for every native-only rule, is that each license was paid:
/// it inherits that from the chain it trusts for the state.
pub struct SnapshotRegistryCheck<'a> {
    registry: &'a ClientRegistryState,
    /// `alloc_counter` of the header before the v1.5 height; `None` when the
    /// boundary is below it (nothing to observe).
    floor: Option<u64>,
    /// Marker owner bytes of each entry → its index.
    expected: std::collections::BTreeMap<[u8; 32], usize>,
    found: Vec<Vec<(u64, u64)>>,
    unmatched: u64,
}

impl<'a> SnapshotRegistryCheck<'a> {
    /// Start the check of `registry`, claimed for the boundary at
    /// `boundary_height`. `activation_alloc_floor` is the `alloc_counter` of
    /// the header just below the v1.5 height (zero for a chain that is v1.5
    /// from genesis), required when the boundary is at or above it.
    pub fn new(
        registry: &'a ClientRegistryState,
        boundary_height: u64,
        activation_alloc_floor: Option<u64>,
        rules: &ClientObjectRules,
    ) -> Result<Self, ClientObjectError> {
        Self::new_with_batch(
            registry,
            boundary_height,
            activation_alloc_floor,
            rules,
            &ClientBatchRules::current(),
        )
    }

    /// [`Self::new`] with the v1.6 rules injected: each entry is judged by
    /// the catalogue its registration height reads ([`registrable_at`]),
    /// as the block that registered it was.
    pub fn new_with_batch(
        registry: &'a ClientRegistryState,
        boundary_height: u64,
        activation_alloc_floor: Option<u64>,
        rules: &ClientObjectRules,
        batch: &ClientBatchRules,
    ) -> Result<Self, ClientObjectError> {
        let refuse = |reason| Err(ClientObjectError::SnapshotRegistry { reason });
        let Some(activation) = rules
            .activation_height
            .filter(|_| rules.active_at(boundary_height))
        else {
            return if registry.is_empty() {
                Ok(Self {
                    registry,
                    floor: None,
                    expected: Default::default(),
                    found: Vec::new(),
                    unmatched: 0,
                })
            } else {
                refuse("a registry below the v1.5 height")
            };
        };
        let Some(floor) = activation_alloc_floor else {
            return refuse("no allocation floor at the v1.5 height");
        };
        let capacity = rules.registry_capacity.min(CLIENT_REGISTRY_CAPACITY);
        if registry.len() > capacity {
            return refuse("more entries than the registry holds");
        }
        let split = rules.destination.split(rules.license_micro);
        let mut expected = std::collections::BTreeMap::new();
        let mut previous: Option<u64> = None;
        for (position, entry) in registry.entries().iter().enumerate() {
            let height = entry.registered_at;
            if usize::from(entry.index) != position
                || entry.matrix_digest == [0u8; 32]
                || entry.matrix_file_root == [0u8; 32]
                || entry.matrix_file_len == 0
                || entry.matrix_file_len > rules.max_matrix_file_bytes
            {
                return refuse("an entry the registration rules forbid");
            }
            if !registrable_at(&entry.matrix_digest, rules, batch, height) {
                return refuse("an entry outside the client catalogue");
            }
            if height < activation.max(1) || height > boundary_height {
                return refuse("an entry registered outside the v1.5 range of the snapshot");
            }
            if previous.is_some_and(|previous| height < previous) {
                return refuse("entries out of registration order");
            }
            previous = Some(height);
            if entry.active_from != height.saturating_add(rules.activation_delay_at(height))
                || entry.license != split
            {
                return refuse("an activation or a license the rules do not give");
            }
            let marker = ClientObject::Registration(ClientRegistration {
                matrix_digest: entry.matrix_digest,
                matrix_file_root: entry.matrix_file_root,
                matrix_file_len: entry.matrix_file_len,
            })
            .marker();
            expected.insert(marker.0, position);
        }
        Ok(Self {
            registry,
            floor: Some(floor),
            expected,
            found: vec![Vec::new(); registry.len()],
            unmatched: 0,
        })
    }

    /// Observe one live slot of the snapshot state.
    pub fn observe_slot(&mut self, owner: &Address, amount: u64, creation_id: u64) {
        let Some(floor) = self.floor else {
            return;
        };
        if client_object_marker_kind(owner) != Some(ClientObjectKind::Registration)
            || crate::consensus::params::is_coinbase_creation_id(creation_id)
            || creation_id <= floor
        {
            return;
        }
        match self.expected.get(&owner.0) {
            Some(&index) => self.found[index].push((amount, creation_id)),
            None => self.unmatched = self.unmatched.saturating_add(1),
        }
    }

    /// Finish once every slot was observed. `alloc_counter_at` reads the
    /// canonical header at a height (the headers the snapshot installs).
    pub fn finish(
        self,
        mut alloc_counter_at: impl FnMut(u64) -> Option<u64>,
    ) -> Result<(), ClientObjectError> {
        let refuse = |reason| Err(ClientObjectError::SnapshotRegistry { reason });
        if self.floor.is_none() {
            return Ok(());
        }
        if self.unmatched != 0 {
            return refuse("a registration marker of the state opens no entry");
        }
        let mut previous_creation: Option<u64> = None;
        for (entry, found) in self.registry.entries().iter().zip(&self.found) {
            let [(amount, creation_id)] = found.as_slice() else {
                return refuse("an entry without exactly one marker slot in the state");
            };
            // Entries are indexed in the order their markers were minted —
            // across blocks and, since a block may register several, within
            // one block (decision of 2026-10-01).
            if previous_creation.is_some_and(|previous| previous >= *creation_id) {
                return refuse("entries out of the order their markers were minted in");
            }
            previous_creation = Some(*creation_id);
            if *amount != 0 {
                return refuse("a marker slot carrying value");
            }
            let height = entry.registered_at;
            let (Some(before), Some(after)) = (
                alloc_counter_at(height.saturating_sub(1)),
                alloc_counter_at(height),
            ) else {
                return refuse("a registration height without its headers");
            };
            if !(before < *creation_id && *creation_id <= after) {
                return refuse("a marker slot not minted by the block the entry names");
            }
        }
        Ok(())
    }
}

/// The leaves the boundary terminal of a snapshot publishes against the
/// registry it carries (M3.8): below the v1.5 height no client lanes and an
/// empty registry; from it on, exactly the registry's digests, padded.
pub fn check_snapshot_registry_leaves(
    view: &TerminalClientView,
    registry: &ClientRegistryState,
    boundary_height: u64,
    rules: &ClientObjectRules,
) -> Result<(), ClientObjectError> {
    if !rules.active_at(boundary_height) {
        return if view.registry_leaves.is_none() && registry.is_empty() {
            Ok(())
        } else {
            Err(ClientObjectError::UnexpectedClientLanes)
        };
    }
    let leaves = view
        .registry_leaves
        .as_ref()
        .ok_or(ClientObjectError::ClientLanesMissing)?;
    if *leaves != registry_leaves_after(registry, &ClientObjectsEffect::default()) {
        return Err(ClientObjectError::RegistryLeavesMismatch);
    }
    Ok(())
}

pub mod queue;

#[cfg(test)]
mod tests;
