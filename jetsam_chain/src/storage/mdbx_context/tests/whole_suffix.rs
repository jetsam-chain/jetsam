// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! A suffix that extends the canonical tip is stored whole, in one
//! transaction, or not at all. What it leaves in the store is what its blocks
//! leave there when they are stored one after the other; a store written
//! either way opens, extends and reorganizes.
//!
//! The test and rehearsal profiles arm the TowerWalk proof of work at height
//! 6, which a test context cannot mine: the longer chains run on the default
//! profile only.

use super::snapshot_v17::{arm, bundle_with, journal_entry, spend_page, J_T};
use super::*;
use crate::consensus::params::MICRO_PER_JTM;
use crate::consensus::vault::{deposit_marker, VAULT_ADDRESS};
use crate::AcceptedBlockBundle as Bundle;
use jetsam_poseidon2b::primitives::Address;

type Rows = std::collections::BTreeMap<&'static str, Vec<(Vec<u8>, Vec<u8>)>>;

/// The longest chain of these tests: on the default profile, two whole
/// windows of served bodies and the block after them.
#[cfg(any(feature = "testnet", feature = "rehearsal-v1-7"))]
const CHAIN: usize = 5;
#[cfg(not(any(feature = "testnet", feature = "rehearsal-v1-7")))]
const CHAIN: usize = 2 * MAX_RECURSIVE_SUFFIX_BLOCKS + 1;

fn block_of(bundle: &Bundle) -> Block {
    Block::from_bytes(bundle.block_bytes()).unwrap()
}

fn bodies_of(bundles: &[Bundle]) -> Vec<Vec<u8>> {
    bundles
        .iter()
        .map(|bundle| bundle.block_bytes().to_vec())
        .collect()
}

fn materialize(block: &Block, state: &mut ChainState) -> Result<[u8; 32], String> {
    crate::materialize_accepted_block_state(state, block).map_err(|error| format!("{error:?}"))
}

/// A node that holds `blocks`, each stored with its own terminal.
fn node_with(path: &Path, blocks: &[Bundle]) -> MdbxChainContext {
    let mut node = easy_block_context(path);
    for bundle in blocks {
        accept_test_bundle(&mut node, bundle);
    }
    node
}

fn reopen(node: MdbxChainContext, path: &Path) -> MdbxChainContext {
    drop(node);
    MdbxChainContext::restore_from_mdbx(MdbxStore::open(path).unwrap()).unwrap()
}

/// `count` empty blocks of `miner` above `below`.
fn branch(below: &[Bundle], miner: u8, count: usize) -> Vec<Bundle> {
    let directory = tempfile::tempdir().unwrap();
    let mut producer = node_with(directory.path(), below);
    (0..count)
        .map(|_| {
            let bundle = test_next_bundle_for_miner(&producer, miner);
            accept_test_bundle(&mut producer, &bundle);
            bundle
        })
        .collect()
}

/// `count` blocks that move coins: every third spends the coinbase two blocks
/// below it, which a suffix may create and spend, and makes two others; the
/// first of these is a deposit to the vault.
fn moving_chain(count: usize) -> Vec<Bundle> {
    let directory = tempfile::tempdir().unwrap();
    let mut producer = easy_block_context(directory.path());
    let mut blocks: Vec<Bundle> = Vec::new();
    for height in 1..=count {
        let bundle = if height % 3 == 0 {
            let outputs = if height == 3 {
                [
                    (VAULT_ADDRESS, 10 * MICRO_PER_JTM),
                    (deposit_marker(&[7; 20]), 0),
                ]
            } else {
                [
                    (Address([height as u8; 32]), 1_000),
                    (Address([0x61; 32]), 2_000),
                ]
            };
            let page = spend_page(&producer, &blocks[height - 3], &outputs);
            bundle_with(&mut producer, vec![page])
        } else {
            test_next_bundle_for_miner(&producer, 0x61)
        };
        assert_eq!(
            block_of(&bundle).transactions.len(),
            1 + usize::from(height % 3 == 0)
        );
        accept_test_bundle(&mut producer, &bundle);
        blocks.push(bundle);
    }
    blocks
}

/// The terminal of the last of `blocks`, which extend the node's tip or an
/// ancestor of it, through a verifier that accepts it.
fn verified(node: &MdbxChainContext, blocks: &[Bundle]) -> VerifiedHistoryStepTerminal {
    let target = blocks.last().unwrap();
    let block = block_of(target);
    let anchor_height = tx_epoch_anchor_height_for_child(block.header.height);
    let anchor = blocks
        .iter()
        .map(|bundle| block_of(bundle).header)
        .find(|header| header.height == anchor_height)
        .unwrap_or_else(|| node.get_header_from_store(anchor_height).unwrap().unwrap());
    verify_history_step_terminal_candidate(
        block.header,
        anchor,
        target.history_step_terminal_bytes().to_vec(),
        |_| Ok(Default::default()),
    )
    .unwrap()
}

fn store_whole(node: &mut MdbxChainContext, blocks: &[Bundle]) {
    let target = blocks.last().unwrap();
    let terminal = verified(node, blocks);
    let authority = node
        .authorize_preverified_recursive_suffix_with_root(terminal, None)
        .unwrap();
    let local_time = block_of(target).header.timestamp;
    node.apply_verified_recursive_suffix(authority, &bodies_of(blocks), local_time, materialize)
        .unwrap();
    assert_eq!(node.tip_hash(), target.block_hash());
}

/// `blocks`, stored one after the other under the terminal of `target`.
fn store_each(node: &mut MdbxChainContext, suffix: &[Bundle], count: usize) {
    let terminal = verified(node, suffix);
    let mut authority = node.begin_preverified_recursive_suffix(terminal).unwrap();
    let local_time = block_of(suffix.last().unwrap()).header.timestamp;
    for bundle in &suffix[..count] {
        node.apply_verified_recursive_suffix_block(
            &mut authority,
            bundle.block_bytes(),
            local_time,
            materialize,
        )
        .unwrap();
    }
}

fn reorg_to(node: &mut MdbxChainContext, ancestor: u64, blocks: &[Bundle]) {
    let target = blocks.last().unwrap();
    let terminal = verified(node, blocks);
    let authority = node
        .authorize_preverified_reorg_suffix(ancestor, terminal)
        .unwrap();
    let local_time = block_of(target).header.timestamp;
    node.apply_verified_reorg_suffix_with_applier(
        authority,
        &bodies_of(blocks),
        local_time,
        materialize,
    )
    .unwrap();
    assert_eq!(node.tip_hash(), target.block_hash());
}

/// The tip has its own complete terminal: a block can be built on it.
fn assert_tip_is_proved(node: &MdbxChainContext) {
    assert!(node
        .store
        .has_history_step_terminal_at(node.tip_height(), node.tip_hash())
        .unwrap());
}

/// The tables where `left` and `right` differ.
fn differing(left: &Rows, right: &Rows) -> Vec<&'static str> {
    assert_eq!(left.len(), right.len());
    left.iter()
        .filter(|(name, rows)| right[*name] != **rows)
        .map(|(name, _)| *name)
        .collect()
}

/// `rows` without what the store has to retire at the tip `tip`. It does so by
/// bounded steps, one at each commit: a suffix stored whole is one commit.
fn still_held(mut rows: Rows, tip: u64) -> Rows {
    for (table, rows) in &mut rows {
        rows.retain(|(key, _)| !MdbxStore::retires(table, key, tip));
    }
    rows
}

/// Below the v1.7 height, which these tests bring down to [`J_T`] for the
/// state rules, no block carries a guardian object: a destination section is
/// trailing bytes on the wire and is refused by the block checks.
#[test]
fn no_guardian_object_is_carried_below_the_v1_7_height() {
    use crate::consensus::destination::{
        DestinationError, DestinationObject, DestinationObjectKind, DestinationSection,
    };
    use crate::consensus::guardian::GuardianObjectKind;
    let first = branch(&[], 0x44, 1).remove(0);
    let mut early = block_of(&first);
    early.destination = Some(DestinationSection {
        objects: vec![DestinationObject {
            kind: DestinationObjectKind::Guardian(GuardianObjectKind::StakeUnlock),
            payload: journal_entry(1, 1).body,
        }],
    });
    assert_eq!(
        crate::consensus::guardian::block_guardian_journal(&early).len(),
        1
    );
    assert_eq!(
        crate::consensus::validation::validate_block_resource_preflight(&early).unwrap_err(),
        ConsensusError::Destination(DestinationError::SectionBeforeActivation)
    );
    let directory = tempfile::tempdir().unwrap();
    let mut node = node_with(directory.path(), &[]);
    let terminal = verified(&node, std::slice::from_ref(&first));
    let authority = node
        .authorize_preverified_recursive_suffix_with_root(terminal, None)
        .unwrap();
    let failure = node
        .apply_verified_recursive_suffix(
            authority,
            &[early.to_bytes()],
            early.header.timestamp,
            materialize,
        )
        .unwrap_err();
    assert_eq!(failure.body_index, Some(0), "{failure}");
    assert_eq!(node.tip_height(), 0);
}

#[test]
fn a_suffix_stored_whole_leaves_the_rows_of_its_blocks_stored_one_by_one() {
    let _rules = arm();
    let blocks = moving_chain(CHAIN);
    let longest = MAX_RECURSIVE_SUFFIX_BLOCKS.min(CHAIN - 1);
    // From the v1.7 height on: the suffixes from 0 cross it.
    for bundle in &blocks[J_T as usize - 1..5] {
        let id = block_id(&block_of(bundle).header);
        test_journal::set(id, vec![journal_entry(block_of(bundle).header.height, 1)]);
    }
    for (base, count) in [
        (0, 1),
        (1, 1),
        (0, 2),
        (1, 3),
        (0, longest),
        (CHAIN - 1 - longest, longest),
    ] {
        let suffix = &blocks[base..base + count];
        let (whole_dir, each_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut whole = node_with(whole_dir.path(), &blocks[..base]);
        let mut each = node_with(each_dir.path(), &blocks[..base]);
        store_whole(&mut whole, suffix);
        store_each(&mut each, suffix, count);

        let (whole_rows, each_rows) = (whole.store.rows(), each.store.rows());
        if count == 1 {
            assert_eq!(
                differing(&whole_rows, &each_rows),
                Vec::<&str>::new(),
                "{base} + 1"
            );
        }
        let tip = (base + count) as u64;
        assert_eq!(
            differing(&still_held(whole_rows, tip), &still_held(each_rows, tip)),
            Vec::<&str>::new(),
            "{base} + {count}"
        );
        assert_eq!(
            whole.state.cached_state_root(),
            each.state.cached_state_root()
        );
        assert_eq!(whole.finalized_checkpoint(), each.finalized_checkpoint());
        assert_eq!(whole.destination_state(), each.destination_state());
        assert_eq!(whole.guardian_state(), each.guardian_state());

        // The same again after a reopening and the next block.
        let mut whole = reopen(whole, whole_dir.path());
        let mut each = reopen(each, each_dir.path());
        accept_test_bundle(&mut whole, &blocks[base + count]);
        accept_test_bundle(&mut each, &blocks[base + count]);
        assert_eq!(
            differing(&whole.store.rows(), &each.store.rows()),
            Vec::<&str>::new(),
            "{base} + {count}, one block later"
        );
    }
    test_journal::clear();
}

/// Whatever body is refused, the store keeps every row it had, the node goes
/// on from its tip, and the body is named.
#[test]
fn a_refused_body_leaves_the_store_as_it_was() {
    let _rules = arm();
    let blocks = moving_chain(5);
    for base in [0usize, 2] {
        let suffix = &blocks[base..];
        for index in 0..suffix.len() {
            let directory = tempfile::tempdir().unwrap();
            let mut node = node_with(directory.path(), &blocks[..base]);
            let before = node.store.rows();
            let (tip, root) = (node.tip_hash(), node.state.cached_state_root());

            let mut bodies = bodies_of(suffix);
            let mut altered = block_of(&suffix[index]);
            altered.transactions[0].body.outputs[0].owner = Address([0x99; 32]);
            bodies[index] = altered.to_bytes();
            let terminal = verified(&node, suffix);
            let authority = node
                .authorize_preverified_recursive_suffix_with_root(terminal, None)
                .unwrap();
            let local_time = altered.header.timestamp + 10;
            let failure = node
                .apply_verified_recursive_suffix(authority, &bodies, local_time, materialize)
                .unwrap_err();
            assert_eq!(failure.body_index, Some(index), "{failure}");
            assert!(
                matches!(failure.error, MdbxContextError::Consensus(_)),
                "{failure}"
            );

            assert_eq!((node.tip_height(), node.tip_hash()), (base as u64, tip));
            assert_eq!(node.state.cached_state_root(), root);
            assert_eq!(differing(&node.store.rows(), &before), Vec::<&str>::new());
            let mut node = if index % 2 == 0 {
                node
            } else {
                reopen(node, directory.path())
            };
            store_whole(&mut node, suffix);
            assert_tip_is_proved(&node);
        }
    }
}

/// The same when the applier panics: the state in RAM is the store's again.
#[test]
fn a_panic_while_a_suffix_is_staged_leaves_the_node_on_its_tip() {
    let blocks = branch(&[], 0x44, 4);
    let directory = tempfile::tempdir().unwrap();
    let mut node = node_with(directory.path(), &blocks[..1]);
    let before = node.store.rows();
    let terminal = verified(&node, &blocks[1..]);
    let authority = node
        .authorize_preverified_recursive_suffix_with_root(terminal, None)
        .unwrap();
    let local_time = block_of(&blocks[3]).header.timestamp;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        node.apply_verified_recursive_suffix(
            authority,
            &bodies_of(&blocks[1..]),
            local_time,
            |block, state| {
                let root = materialize(block, state);
                assert!(block.header.height != 3, "deliberate");
                root
            },
        )
    }));
    assert!(outcome.is_err());
    assert_eq!(
        (node.tip_height(), node.tip_hash()),
        (1, blocks[0].block_hash())
    );
    assert_eq!(differing(&node.store.rows(), &before), Vec::<&str>::new());
    store_whole(&mut node, &blocks[1..]);
}

/// An authorization is for one tip and one number of bodies.
#[test]
fn a_suffix_is_applied_from_its_base_to_its_verified_tip() {
    let blocks = branch(&[], 0x44, 4);
    let directory = tempfile::tempdir().unwrap();
    let mut node = node_with(directory.path(), &blocks[..1]);
    let before = node.store.rows();
    let local_time = block_of(&blocks[3]).header.timestamp;
    let authorize = |node: &MdbxChainContext| {
        let terminal = verified(node, &blocks[1..]);
        node.authorize_preverified_recursive_suffix_with_root(terminal, None)
            .unwrap()
    };
    for count in [0usize, 1, 2] {
        let authority = authorize(&node);
        let failure = node
            .apply_verified_recursive_suffix(
                authority,
                &bodies_of(&blocks[1..1 + count]),
                local_time,
                materialize,
            )
            .unwrap_err();
        assert_eq!(failure.body_index, None, "{failure}");
        assert_eq!(node.tip_height(), 1);
    }
    assert_eq!(differing(&node.store.rows(), &before), Vec::<&str>::new());

    // The tip moved after the authorization, below the verified tip, to it,
    // then above it: refused before any body is read, whatever their number.
    let stale = |node: &MdbxChainContext| {
        let terminal = verified(node, &blocks[1..3]);
        node.authorize_preverified_recursive_suffix_with_root(terminal, None)
            .unwrap()
    };
    let mut authorities = (0..9).map(|_| stale(&node)).collect::<Vec<_>>();
    for tip in 2..=4 {
        accept_test_bundle(&mut node, &blocks[tip - 1]);
        let before = node.store.rows();
        for count in 0..=2 {
            let failure = node
                .apply_verified_recursive_suffix(
                    authorities.pop().unwrap(),
                    &bodies_of(&blocks[3 - count..3]),
                    local_time,
                    materialize,
                )
                .unwrap_err();
            assert!(
                matches!(
                    failure,
                    IndexedReorgSuffixError {
                        body_index: None,
                        error: MdbxContextError::Corrupt(
                            "recursive suffix authority no longer matches the canonical tip"
                        ),
                    }
                ),
                "{failure:?}"
            );
        }
        assert_eq!(node.tip_height(), tip as u64);
        assert_eq!(differing(&node.store.rows(), &before), Vec::<&str>::new());
    }
}

/// One block more than the window of served bodies is refused before
/// anything is applied; the reorganization keeps its own, shorter, bound.
#[test]
#[cfg(not(any(feature = "testnet", feature = "rehearsal-v1-7")))]
fn a_suffix_is_at_most_as_long_as_the_served_window() {
    let longest = MAX_RECURSIVE_SUFFIX_BLOCKS;
    assert_eq!((longest, MAX_REORG_REPLACEMENT_BLOCKS), (22, 16));
    let blocks = branch(&[], 0x44, longest + 1);
    let directory = tempfile::tempdir().unwrap();
    let mut node = node_with(directory.path(), &[]);
    let terminal = verified(&node, &blocks);
    let authority = node
        .authorize_preverified_recursive_suffix_with_root(terminal, None)
        .unwrap();
    let failure = node
        .apply_verified_recursive_suffix(
            authority,
            &bodies_of(&blocks),
            block_of(&blocks[longest]).header.timestamp,
            materialize,
        )
        .unwrap_err();
    assert!(
        matches!(
            failure.error,
            MdbxContextError::ResourceLimit {
                actual: 23,
                maximum: 22,
                ..
            }
        ),
        "{failure}"
    );
    assert_eq!(node.tip_height(), 0);
    store_whole(&mut node, &blocks[..longest]);
}

/// A store whose tip is `held` blocks into a suffix opens, takes another
/// suffix, whose blocks are then replaced from eight below, and opens again.
/// The rows of the first suffix are served to nobody and retired like any
/// other.
#[test]
fn a_store_whose_tip_is_inside_a_suffix_extends_and_reorganizes() {
    let span = MAX_RECURSIVE_SUFFIX_BLOCKS.min(CHAIN);
    let blocks = branch(&[], 0x44, span);
    // Another tip.
    let mut elsewhere = blocks[..span - 1].to_vec();
    elsewhere.extend(branch(&blocks[..span - 1], 0x45, 1));
    for held in 1..span {
        let directory = tempfile::tempdir().unwrap();
        let mut node = node_with(directory.path(), &[]);
        store_each(&mut node, &elsewhere, held);
        assert_eq!(node.tip_height(), held as u64);
        let mut node = reopen(node, directory.path());
        assert_eq!(node.tip_hash(), blocks[held - 1].block_hash());

        // The record of the suffix it was in leaves with it.
        let recorded = |node: &MdbxChainContext| {
            let tip = node.tip_height();
            let rows = still_held(node.store.rows(), tip);
            rows["retention_meta"].len()
        };
        assert_eq!(recorded(&node), 1);
        store_whole(&mut node, &blocks[held..held + 1]);
        assert_eq!(recorded(&node), 0);
        assert_tip_is_proved(&node);
        for height in 1..=held as u64 {
            let hash = blocks[height as usize - 1].block_hash();
            assert!(!node
                .store
                .has_history_step_terminal_at(height, hash)
                .unwrap());
            assert_eq!(
                node.store
                    .get_history_step_terminal_at(height, hash)
                    .unwrap(),
                None
            );
            let bundle = node
                .store
                .get_recent_accepted_block_bundle_bounded(height)
                .unwrap();
            assert_eq!(bundle, None, "held {held}, height {height}");
        }

        let ancestor = (held + 1).saturating_sub(CONSENSUS_FINALITY_DEPTH as usize);
        let other = branch(&blocks[..ancestor], 0x66, held + 2 - ancestor);
        if ancestor + other.len() > CHAIN {
            continue;
        }
        let mut node = reopen(node, directory.path());
        reorg_to(&mut node, ancestor as u64, &other);
        let mut node = reopen(node, directory.path());
        assert_tip_is_proved(&node);

        // Its rows leave with their heights.
        let end = if held + 1 == span { CHAIN } else { held + 3 };
        while node.tip_height() < end.min(CHAIN) as u64 {
            let next = test_next_bundle_for_miner(&node, 0x66);
            store_whole(&mut node, std::slice::from_ref(&next));
        }
        let kept = node.store.rows()["history_step_terminals"].len() as u64;
        assert_eq!(
            kept,
            node.tip_height().min(RETAINED_BLOCK_SERVING_DEPTH + 1),
            "held {held}"
        );
        let tip = node.tip_hash();
        assert_eq!(reopen(node, directory.path()).tip_hash(), tip);
    }
}
