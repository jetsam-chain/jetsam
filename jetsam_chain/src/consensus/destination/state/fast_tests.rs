// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The fast lane of the return over Base through a block (D127, D130,
//! RETOUR-RAPIDE SPEC §4-§8): a release under a game Base has **proposed**
//! and the relay's signature; its refusals; one payment per `n`; V6; the
//! advance's payee; the contradiction (fuse, deficit, the real burner paid);
//! the cold key's revocation; D107's rule; the state, its undo, its
//! encoding and its snapshot. Synthetic signed L1 and Base of
//! `base_return_tests`; every key a deterministic test key.

use super::base_return_tests::{
    advance_group, base_objects, base_release_block, base_rules, base_world, base_world_on, known,
    second_bridge, switched, BaseWorld, HB, JTM, SECOND_FIRST_BURN, TIMES,
};
use super::tests::{
    block_with, committee, committee_update, finality_update, keys_of, object, state_at,
    update_group, Committee, P0,
};
use crate::consensus::destination::tests::prototype_bridge;
use super::*;
use crate::consensus::destination::base_read::tests::{Knobs, PROPOSED, VALID};
use crate::consensus::destination::base_read::{
    read_game_facts, BaseGameError, GAME_STATUS_DEFENDER_WINS,
};
use crate::consensus::destination::fast::tests::{attest, revoke, test_key};
use crate::consensus::destination::fast::{
    ContradictionEntry, FastAttestation, FastStatement, FAST_ATTESTATION_BYTES,
};
use crate::consensus::destination::{
    decode_destination_section, encode_destination_section, DestinationSection,
};
use crate::consensus::guardian::network_id;
use crate::consensus::vault::tests::{
    block_at, logical, release, ALICE, BOB, FEE, HEIGHT, PAYER, RF,
};
use crate::consensus::vault::{VAULT_ADDRESS, VAULT_RELEASE_WINDOW_BLOCKS};
use blst::min_pk::SecretKey;
use jetsam_tx::wire::WireError;

/// A game proposed (in progress, one proof) at `TIMES.0`, resolved never.
const PROPOSED_TIMES: (u64, u64, u64) = (TIMES.0, 0, TIMES.2);

struct Lane {
    c0: Committee,
    relay: SecretKey,
    cold: SecretKey,
    rules: DestinationRules,
    keys: CommitteeKeyCache,
}

/// The return over Base armed at `HB`, the fast lane's test keys set.
fn lane() -> Lane {
    let c0 = committee(1);
    let (relay, relay_pk) = test_key("relay");
    let (cold, cold_pk) = test_key("cold");
    let mut rules = base_rules(&c0);
    rules.base_return.fast = FastLaneRules {
        release_key: Some(relay_pk),
        revoke_key: Some(cold_pk),
        ..FastLaneRules::CONSENSUS
    };
    let keys = keys_of(&[&c0]);
    Lane {
        c0,
        relay,
        cold,
        rules,
        keys,
    }
}

impl Lane {
    fn relay_key(&self) -> [u8; KEY_BYTES] {
        self.rules.base_return.fast.release_key.expect("set")
    }

    /// The statement of `world`'s game, as the relay signs it.
    fn statement(&self, world: &BaseWorld) -> FastStatement {
        let facts = read_game_facts(world.l1_root, &self.rules.base_return.base, &world.game)
            .expect("reads");
        FastStatement {
            network: network_id(),
            l1_chain_id: self.rules.base_return.fast.l1_chain_id,
            base_chain_id: self.rules.base_return.fast.base_chain_id,
            bridge: self.rules.bridge.expect("bridge").address,
            game: facts.game,
            l2_block: facts.l2_block_number,
            root_claim: facts.root_claim,
        }
    }

    fn attestation(&self, world: &BaseWorld) -> FastAttestation {
        attest(&self.relay, self.statement(world))
    }

    fn check(
        &self,
        b: &Block,
        parent: &DestinationState,
    ) -> Result<DestinationEffect, DestinationBlockError> {
        validate_block_destination(b, parent, &self.rules, &self.keys)
    }
}

/// A Base world for `r` under a game Base has proposed (`knobs`).
fn proposed_world(r: &VaultRelease, knobs: Knobs) -> BaseWorld {
    base_world(r, knobs, PROPOSED_TIMES)
}

/// A block at `height` releasing `r` by the fast lane: its group carries
/// the fast marker of `attestation`'s L2 block, the section the Base objects
/// and the attestation.
fn fast_block(
    height: u64,
    r: &VaultRelease,
    payee: Address,
    signers: &Committee,
    world: &BaseWorld,
    attestation: &FastAttestation,
) -> Block {
    let r = VaultRelease {
        storage_proof: world.storage_proof.clone(),
        ..r.clone()
    };
    let marker = fast_release_marker(r.n, &r.owner, r.amount, attestation.statement.l2_block);
    let group = logical(
        100,
        VAULT_ADDRESS,
        &[(payee, r.amount - RF), (marker, 0)],
        FEE,
    );
    let mut b = block_at(height, vec![group], &[r]);
    let section = b.destination.as_mut().unwrap();
    for (i, o) in base_objects(world, signers).into_iter().enumerate() {
        section.objects.insert(i, o);
    }
    section.objects.push(object(
        DestinationObjectKind::FastGameAttestation,
        attestation.encode_payload(),
    ));
    b
}

fn replace(b: &Block, kind: DestinationObjectKind, payload: Vec<u8>) -> Block {
    let mut b = b.clone();
    for o in &mut b.destination.as_mut().unwrap().objects {
        if o.kind == kind {
            o.payload = payload.clone();
        }
    }
    b
}

/// A group that pays for a fast-lane marker, from `PAYER`.
fn marker_group(slot_base: u32, marker: Address) -> Vec<jetsam_tx::Transaction> {
    logical(slot_base, PAYER, &[(marker, 0), (ALICE, 5)], FEE)
}

fn applied(parent: &DestinationState, effect: &DestinationEffect) -> DestinationState {
    let mut s = parent.clone();
    s.apply(effect, VAULT_RELEASE_WINDOW_BLOCKS)
        .expect("next block");
    s
}

// ---------------------------------------------------------------------------
// The release
// ---------------------------------------------------------------------------

#[test]
fn a_fast_release_pays_under_a_proposed_game_and_the_relays_signature() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    let effect = l.check(&b, &parent).expect("the fast lane pays");
    assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
    assert_eq!(
        effect.fast.created,
        vec![(
            3,
            FastRecord {
                owner: ALICE,
                amount: r.amount,
                l2_block: att.statement.l2_block,
                height: HEIGHT,
                contradicted: false,
                consumed: false,
            }
        )]
    );
    let after = applied(&parent, &effect);
    assert!(after.released.contains(3));
    assert_eq!(after.fast.records.len(), 1);
    // The slow return refuses the same game (not final): only the two
    // locks together pay.
    let slow = base_release_block(HEIGHT, &r, ALICE, &l.c0, &world);
    assert_eq!(
        l.check(&slow, &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::NotResolved
        )))
    );
    // One attestation covers several releases of its game, in later blocks
    // too (each reproves the game under its own finalized root).
    let r4 = release(4, BOB, 2 * JTM);
    let world4 = proposed_world(&r4, PROPOSED);
    let att4 = l.attestation(&world4);
    assert_eq!(att4.statement.game, att.statement.game);
    let b4 = fast_block(HEIGHT + 1, &r4, BOB, &l.c0, &world4, &att4);
    assert!(l.check(&b4, &after).is_ok());
}

#[test]
fn a_fast_release_needs_the_relays_key_and_signature() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let good = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    assert!(l.check(&good, &parent).is_ok());
    // No relay key in the build.
    let unkeyed = DestinationRules {
        base_return: BaseReturnRules {
            fast: FastLaneRules {
                release_key: None,
                ..l.rules.base_return.fast
            },
            ..l.rules.base_return
        },
        ..l.rules
    };
    assert_eq!(
        validate_block_destination(&good, &parent, &unkeyed, &l.keys),
        Err(DestinationBlockError::FastKeyUnset)
    );
    // Signed by another key (the cold one, or a stranger's).
    let (stranger, _) = test_key("stranger");
    for secret in [&l.cold, &stranger] {
        let b = fast_block(
            HEIGHT,
            &r,
            ALICE,
            &l.c0,
            &world,
            &attest(secret, att.statement),
        );
        assert_eq!(
            l.check(&b, &parent),
            Err(DestinationBlockError::FastBadSignature)
        );
    }
    // A signature over another statement than the one carried.
    let mut forged = att;
    forged.statement.root_claim[0] ^= 1;
    let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &forged);
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::FastBadSignature)
    );
    // Signed, but for another network, L1, Base chain or bridge.
    let others: [fn(&mut FastStatement); 4] = [
        |s| s.network[0] ^= 1,
        |s| s.l1_chain_id ^= 1,
        |s| s.base_chain_id ^= 1,
        |s| s.bridge[0] ^= 1,
    ];
    for change in others {
        let mut s = att.statement;
        change(&mut s);
        let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &attest(&l.relay, s));
        assert_eq!(
            l.check(&b, &parent),
            Err(DestinationBlockError::FastStatementMismatch)
        );
    }
    // Signed, but not the game the proof reads: another game, L2 block or
    // root claim.
    let not_the_game: [fn(&mut FastStatement); 3] = [
        |s| s.game[0] ^= 1,
        |s| s.l2_block += 1,
        |s| s.root_claim[0] ^= 1,
    ];
    for change in not_the_game {
        let mut s = att.statement;
        change(&mut s);
        let signed = attest(&l.relay, s);
        // The group carries the marker of the signed L2 block, so the vault
        // gate does not decide first.
        let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &signed);
        assert_eq!(
            l.check(&b, &parent),
            Err(DestinationBlockError::FastStatementNotTheGame)
        );
    }
    // Two attestations, or one that does not decode.
    let mut twice = good.clone();
    twice.destination.as_mut().unwrap().objects.push(object(
        DestinationObjectKind::FastGameAttestation,
        att.encode_payload(),
    ));
    assert_eq!(
        l.check(&twice, &parent),
        Err(DestinationBlockError::TooManyObjects {
            kind: DestinationObjectKind::FastGameAttestation
        })
    );
    let short = replace(
        &good,
        DestinationObjectKind::FastGameAttestation,
        att.encode_payload()[..FAST_ATTESTATION_BYTES - 1].to_vec(),
    );
    assert_eq!(
        l.check(&short, &parent),
        Err(DestinationBlockError::MalformedObject {
            kind: DestinationObjectKind::FastGameAttestation
        })
    );
}

/// The game must be registered by the factory, in progress, proven at
/// least once and not countered; the proof must carry slots 5 and 7.
#[test]
fn a_fast_release_needs_a_game_base_has_proposed() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let cases = [
        (
            Knobs {
                registered: Some([0x77; 20]),
                ..PROPOSED
            },
            BaseGameError::NotRegistered,
        ),
        (
            Knobs {
                fast: Some((1, 2)),
                ..PROPOSED
            },
            BaseGameError::Countered,
        ),
        (
            Knobs {
                fast: Some((0, 0)),
                ..PROPOSED
            },
            BaseGameError::NoProof,
        ),
        (
            Knobs {
                blacklisted: true,
                ..PROPOSED
            },
            BaseGameError::Blacklisted,
        ),
        (
            Knobs {
                fast: None,
                ..PROPOSED
            },
            BaseGameError::FastFactsMissing,
        ),
    ];
    for (knobs, error) in cases {
        let world = proposed_world(&r, knobs);
        let att = l.attestation(&world);
        let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
        assert_eq!(
            l.check(&b, &parent),
            Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
                error
            )))
        );
    }
    // A game Base resolved already is the slow return's, not the fast lane's.
    let world = base_world(
        &r,
        Knobs {
            status: GAME_STATUS_DEFENDER_WINS,
            ..PROPOSED
        },
        TIMES,
    );
    let att = l.attestation(&world);
    let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::NotInProgress
        )))
    );
}

/// A fast release's group carries the fast marker; a slow block's, the slow
/// one.
#[test]
fn a_fast_release_group_carries_the_fast_lanes_marker() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    // The slow marker beside an attestation.
    let mut slow_marker = base_release_block(HEIGHT, &r, ALICE, &l.c0, &world);
    slow_marker
        .destination
        .as_mut()
        .unwrap()
        .objects
        .push(object(
            DestinationObjectKind::FastGameAttestation,
            att.encode_payload(),
        ));
    assert_eq!(
        l.check(&slow_marker, &parent),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasesDoNotMatchMarkers
        ))
    );
    // The fast marker without an attestation (a slow block, final game).
    let final_world = base_world(&r, VALID, TIMES);
    let fast = fast_block(HEIGHT, &r, ALICE, &l.c0, &final_world, &att);
    let without =
        super::base_return_tests::drop_kind(&fast, DestinationObjectKind::FastGameAttestation);
    assert_eq!(
        l.check(&without, &parent),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasesDoNotMatchMarkers
        ))
    );
}

/// Fast then slow, slow then fast, fast then fast: `n` is paid once.
#[test]
fn a_burn_is_paid_once_by_either_lane() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let proposed = proposed_world(&r, PROPOSED);
    let att = l.attestation(&proposed);
    let fast = fast_block(HEIGHT, &r, ALICE, &l.c0, &proposed, &att);
    let after_fast = applied(&parent, &l.check(&fast, &parent).expect("fast"));
    let final_world = base_world(&r, VALID, TIMES);
    let slow = base_release_block(HEIGHT + 1, &r, ALICE, &l.c0, &final_world);
    assert_eq!(
        l.check(&slow, &after_fast),
        Err(DestinationBlockError::Vault(
            VaultError::ReleaseAlreadyPaid { n: 3 }
        ))
    );
    let again = fast_block(HEIGHT + 1, &r, ALICE, &l.c0, &proposed, &att);
    assert_eq!(
        l.check(&again, &after_fast),
        Err(DestinationBlockError::Vault(
            VaultError::ReleaseAlreadyPaid { n: 3 }
        ))
    );
    let slow_first = base_release_block(HEIGHT, &r, ALICE, &l.c0, &final_world);
    let after_slow = applied(&parent, &l.check(&slow_first, &parent).expect("slow"));
    assert!(after_slow.fast.records.is_empty());
    let fast_after = fast_block(HEIGHT + 1, &r, ALICE, &l.c0, &proposed, &att);
    assert_eq!(
        l.check(&fast_after, &after_slow),
        Err(DestinationBlockError::Vault(
            VaultError::ReleaseAlreadyPaid { n: 3 }
        ))
    );
}

/// V6 counts a fast release as any release.
#[test]
fn a_fast_release_counts_in_the_window() {
    let l = lane();
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    let mut parent = state_at(HEIGHT - 1, known(&l.c0));
    let cap = l.rules.vault.at(HEIGHT).window_cap;
    parent.window.push(WindowRelease {
        height: HEIGHT - 2,
        n: 99,
        owner: BOB,
        amount: cap - r.amount,
    });
    assert!(l.check(&b, &parent).is_ok());
    parent.window[0].amount += 1;
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::Vault(
            VaultError::WindowCapExceeded {
                released: cap + 1,
                cap
            }
        ))
    );
}

/// The fast lane repays the reserve as the slow return does: the creditor
/// of the advance of exactly that burn, consumed (D188: that one only).
#[test]
fn a_fast_release_repays_the_advance_of_the_burn() {
    let l = lane();
    let r = release(3, ALICE, 5 * JTM);
    let parent = state_at(HEIGHT - 2, known(&l.c0));
    let advanced = block_with(
        HEIGHT - 1,
        vec![advance_group(300, PAYER, 3, ALICE, 5 * JTM)],
        vec![],
    );
    let parent = applied(&parent, &l.check(&advanced, &parent).expect("the advance"));
    assert!(parent.advances.holds_n(3));
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let to_owner = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    assert_eq!(
        l.check(&to_owner, &parent),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasePaysOtherOwner { group: 0 }
        ))
    );
    let to_reserve = fast_block(HEIGHT, &r, PAYER, &l.c0, &world, &att);
    let effect = l.check(&to_reserve, &parent).expect("repays the reserve");
    assert!(effect.advances.consumed.is_empty());
    assert_eq!(
        effect.advances.repaid,
        vec![AdvanceKey {
            n: 3,
            owner: ALICE,
            amount: 5 * JTM
        }]
    );
    let after = applied(&parent, &effect);
    assert!(!after.advances.holds_n(3));
}

// ---------------------------------------------------------------------------
// D107, dormancy
// ---------------------------------------------------------------------------

#[test]
fn the_fast_lane_never_rides_with_a_committee_update() {
    let l = lane();
    let c1 = committee(2);
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let update = committee_update(&l.c0, P0, &c1).encode_payload();
    let mut b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    b.transactions.extend(update_group(500, &update));
    b.destination.as_mut().unwrap().objects.insert(
        0,
        object(DestinationObjectKind::CommitteeUpdate, update.clone()),
    );
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::FastObjectWithCommitteeUpdate)
    );
}

/// Below the height, and on a dormant build, the fast lane's objects are
/// refused (and do not even decode), its markers are ordinary owners.
#[test]
fn the_fast_lane_is_dormant_below_the_height() {
    let l = lane();
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let parent = state_at(HB - 2, known(&l.c0));
    let below = fast_block(HB - 1, &r, ALICE, &l.c0, &world, &att);
    assert_eq!(
        l.check(&below, &parent),
        Err(DestinationBlockError::BaseObjectBeforeActivation)
    );
    let (_, relay_pk) = test_key("relay");
    let marker = revocation_marker(&relay_pk);
    // A marker-shaped output with value below the height: an ordinary
    // spend.
    let plain = block_with(
        HB - 1,
        vec![logical(300, PAYER, &[(marker, 7)], FEE)],
        vec![],
    );
    assert!(l.check(&plain, &parent).is_ok());
    // At the height, the same output carries value: refused.
    let parent = state_at(HB - 1, known(&l.c0));
    let at = block_with(HB, vec![logical(300, PAYER, &[(marker, 7)], FEE)], vec![]);
    assert_eq!(
        l.check(&at, &parent),
        Err(DestinationBlockError::FastMarkerCarriesValue)
    );
    // Tags 7, 8 and 9 on the wire: unknown to a dormant build (the test
    // chain's build is armed: it decodes them, its rules refuse them below
    // the height, above).
    for kind in [
        DestinationObjectKind::FastGameAttestation,
        DestinationObjectKind::FastContradiction,
        DestinationObjectKind::FastKeyRevocation,
    ] {
        let mut wire = Vec::new();
        encode_destination_section(
            &DestinationSection {
                objects: vec![object(kind, vec![1, 2, 3])],
            },
            &mut wire,
        );
        assert!(matches!(wire[2], 7..=9));
        if crate::consensus::params::V1_7_BASE_RETURN_HEIGHT.is_none() {
            assert_eq!(
                decode_destination_section(&mut wire.as_slice()),
                Err(WireError::BadMarker)
            );
        }
        let _armed = test_rules::install(l.rules);
        assert!(decode_destination_section(&mut wire.as_slice()).is_ok());
    }
}

// ---------------------------------------------------------------------------
// Reconciliation: the contradiction
// ---------------------------------------------------------------------------

/// The parent after a fast release of `(3, ALICE, 5 JTM)`, and that release.
fn after_fast_release(l: &Lane) -> (DestinationState, FastRecord) {
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let att = l.attestation(&world);
    let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &att);
    let effect = l.check(&b, &parent).expect("fast");
    let record = effect.fast.created[0].1;
    (applied(&parent, &effect), record)
}

/// A slow block at `height` carrying the Base objects of `world` (a final
/// game), the contradictions of `ns` with `world`'s proof of `withdrawals[n]`
/// and their marker groups (for `entries`), and maybe slow releases.
fn contradiction_block(
    height: u64,
    l: &Lane,
    world: &BaseWorld,
    contradictions: &[(u64, Vec<Vec<u8>>)],
    entries: &[ContradictionEntry],
    releases: &[(VaultRelease, Address)],
) -> Block {
    let mut groups = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        groups.push(marker_group(600 + 10 * i as u32, entry.marker()));
    }
    let mut objects = base_objects(world, &l.c0);
    for (r, payee) in releases {
        let r = VaultRelease {
            storage_proof: world.storage_proof.clone(),
            ..r.clone()
        };
        groups.push(logical(
            100,
            VAULT_ADDRESS,
            &[(*payee, r.amount - RF), (r.marker(), 0)],
            FEE,
        ));
        objects.push(r.object());
    }
    for (n, proof) in contradictions {
        objects.push(object(
            DestinationObjectKind::FastContradiction,
            FastContradiction {
                n: *n,
                storage_proof: proof.clone(),
            }
            .encode_payload(),
        ));
    }
    block_with(height, groups, objects)
}

fn entry_for(l: &Lane, n: u64, record: &FastRecord) -> ContradictionEntry {
    ContradictionEntry {
        n,
        owner: record.owner,
        amount: record.amount,
        l2_block: record.l2_block,
        height: record.height,
        key: Some(l.relay_key()),
    }
}

/// Base final shows `withdrawals[3]` = BOB's 7 JTM, not ALICE's 5 the fast
/// lane paid: the key is closed, the deficit counted, and BOB is paid by one
/// more release of 3 — in the same block or later; never ALICE twice.
#[test]
fn a_contradiction_fuses_the_lane_and_the_real_burner_is_paid() {
    let l = lane();
    let (parent, record) = after_fast_release(&l);
    let truth = release(3, BOB, 7 * JTM);
    let world = base_world(&truth, VALID, TIMES);
    let entry = entry_for(&l, 3, &record);
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &world,
        &[(3, world.storage_proof.clone())],
        &[entry],
        &[(truth.clone(), BOB)],
    );
    let effect = l.check(&b, &parent).expect("contradicted, and BOB paid");
    assert_eq!(effect.fast.contradicted, vec![entry]);
    assert_eq!(effect.fast.consumed, vec![3]);
    assert_eq!(effect.vault.releases, vec![(3, BOB, 7 * JTM)]);
    let after = applied(&parent, &effect);
    assert!(after.fast.is_closed(&l.relay_key()));
    assert_eq!(after.fast.deficit(), 5 * JTM);
    assert!(after.fast.records[&3].contradicted && after.fast.records[&3].consumed);
    // The fuse: no fast release any more under that key.
    let r9 = release(9, ALICE, 2 * JTM);
    let w9 = proposed_world(&r9, PROPOSED);
    let fast9 = fast_block(HEIGHT + 2, &r9, ALICE, &l.c0, &w9, &l.attestation(&w9));
    assert_eq!(
        l.check(&fast9, &after),
        Err(DestinationBlockError::FastKeyClosed)
    );
    // BOB is paid once: a third release of 3 is refused.
    let third = base_release_block(HEIGHT + 2, &truth, BOB, &l.c0, &world);
    assert_eq!(
        l.check(&third, &after),
        Err(DestinationBlockError::Vault(
            VaultError::ReleaseAlreadyPaid { n: 3 }
        ))
    );
    // The undo restores the lane and the paid set.
    let undone = after.clone().truncate_above(HEIGHT).unwrap().unwrap();
    assert_eq!(undone.fast, parent.fast);
    assert!(undone.released.contains(3));
    assert_eq!(undone.released, parent.released);
}

#[test]
fn a_contradiction_alone_then_the_real_burner_later() {
    let l = lane();
    let (parent, record) = after_fast_release(&l);
    let truth = release(3, BOB, 7 * JTM);
    let world = base_world(&truth, VALID, TIMES);
    let entry = entry_for(&l, 3, &record);
    let alone = contradiction_block(
        HEIGHT + 1,
        &l,
        &world,
        &[(3, world.storage_proof.clone())],
        &[entry],
        &[],
    );
    let effect = l.check(&alone, &parent).expect("the contradiction alone");
    assert!(effect.vault.releases.is_empty());
    let after = applied(&parent, &effect);
    assert_eq!(
        after.fast.reopened().map(|(n, _)| n).collect::<Vec<_>>(),
        vec![3]
    );
    // The burn the fast lane paid cannot be paid twice.
    let alice_again = base_release_block(
        HEIGHT + 2,
        &release(3, ALICE, 5 * JTM),
        ALICE,
        &l.c0,
        &base_world(&release(3, ALICE, 5 * JTM), VALID, TIMES),
    );
    assert_eq!(
        l.check(&alice_again, &after),
        Err(DestinationBlockError::RepeatsTheFastRecord { n: 3 })
    );
    // The real burner, a block later.
    let bob = base_release_block(HEIGHT + 2, &truth, BOB, &l.c0, &world);
    let effect = l.check(&bob, &after).expect("BOB paid");
    assert_eq!(effect.fast.consumed, vec![3]);
    // A second contradiction of the same release.
    let twice = contradiction_block(
        HEIGHT + 2,
        &l,
        &world,
        &[(3, world.storage_proof.clone())],
        &[entry],
        &[],
    );
    assert_eq!(
        l.check(&twice, &after),
        Err(DestinationBlockError::AlreadyContradicted { n: 3 })
    );
}

/// Absent from Base's final state (written once, never cleared): a
/// contradiction too.
#[test]
fn a_burn_absent_from_bases_final_state_is_a_contradiction() {
    let l = lane();
    let (parent, record) = after_fast_release(&l);
    // Base final holds another burn (n = 4); withdrawals[3] is empty.
    let world = base_world(&release(4, BOB, 7 * JTM), VALID, TIMES);
    let bridge = l.rules.bridge.unwrap();
    let base = verify_base_state_root(
        world.l1_root,
        TIMES.1 + 1,
        &l.rules.base_return.base,
        &world.game,
        &world.preimage,
    )
    .expect("a final game");
    let (account_nodes, _) = decode_bridge_account_proof(&world.account).unwrap();
    let account = read_account(base.state_root, &bridge.address, &account_nodes).unwrap();
    let slot = withdrawal_slot(3, bridge.withdrawals_slot);
    let absent = [
        vec![world.storage_proof[0].clone()],
        world.storage_proof.clone(),
    ]
    .into_iter()
    .find(|p| read_storage_word(account.storage_root, &slot, p) == Ok([0u8; 32]))
    .expect("an exclusion proof of withdrawals[3]");
    let entry = entry_for(&l, 3, &record);
    let b = contradiction_block(HEIGHT + 1, &l, &world, &[(3, absent)], &[entry], &[]);
    let effect = l.check(&b, &parent).expect("absent is a contradiction");
    assert_eq!(effect.fast.contradicted, vec![entry]);
}

#[test]
fn a_contradiction_must_contradict_a_fast_release_of_the_branch() {
    let l = lane();
    let (parent, record) = after_fast_release(&l);
    let entry = entry_for(&l, 3, &record);
    // Base final agrees with what the fast lane paid.
    let agreeing = base_world(&release(3, ALICE, 5 * JTM), VALID, TIMES);
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &agreeing,
        &[(3, agreeing.storage_proof.clone())],
        &[entry],
        &[],
    );
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::NotAContradiction { n: 3 })
    );
    let truth = release(3, BOB, 7 * JTM);
    let world = base_world(&truth, VALID, TIMES);
    let proof = world.storage_proof.clone();
    // An `n` the fast lane never paid.
    let unknown = ContradictionEntry { n: 5, ..entry };
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &world,
        &[(5, proof.clone())],
        &[unknown],
        &[],
    );
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::NoFastRecord { n: 5 })
    );
    // Read under a game before the fast release's.
    let mut later = parent.clone();
    later.fast.records.get_mut(&3).unwrap().l2_block += 1;
    let late_entry = ContradictionEntry {
        l2_block: record.l2_block + 1,
        ..entry
    };
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &world,
        &[(3, proof.clone())],
        &[late_entry],
        &[],
    );
    assert_eq!(
        l.check(&b, &later),
        Err(DestinationBlockError::ContradictionTooEarly { n: 3 })
    );
    // Its marker missing, or not its own.
    let b = contradiction_block(HEIGHT + 1, &l, &world, &[(3, proof.clone())], &[], &[]);
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::FastObjectsDoNotMatchMarkers)
    );
    let wrong = ContradictionEntry { amount: 1, ..entry };
    let b = contradiction_block(HEIGHT + 1, &l, &world, &[(3, proof.clone())], &[wrong], &[]);
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::FastObjectsDoNotMatchMarkers)
    );
    // Under a game Base has not finalized.
    let proposed = base_world(&truth, PROPOSED, PROPOSED_TIMES);
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &proposed,
        &[(3, proposed.storage_proof.clone())],
        &[entry],
        &[],
    );
    assert_eq!(
        l.check(&b, &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::NotResolved
        )))
    );
    // Beside an attestation (one game proof, one mode).
    let mut mixed = contradiction_block(HEIGHT + 1, &l, &world, &[(3, proof)], &[entry], &[]);
    mixed.destination.as_mut().unwrap().objects.push(object(
        DestinationObjectKind::FastGameAttestation,
        l.attestation(&world).encode_payload(),
    ));
    assert_eq!(
        l.check(&mixed, &parent),
        Err(DestinationBlockError::FastWithContradiction)
    );
}

// ---------------------------------------------------------------------------
// The cold key's revocation
// ---------------------------------------------------------------------------

fn revocation_block(height: u64, revocation: &FastRevocation, marker: Address) -> Block {
    block_with(
        height,
        vec![marker_group(700, marker)],
        vec![object(
            DestinationObjectKind::FastKeyRevocation,
            revocation.encode_payload(),
        )],
    )
}

#[test]
fn the_cold_key_closes_the_lane_and_nothing_else_can() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let relay_pk = l.relay_key();
    let good = revoke(&l.cold, network_id(), relay_pk);
    let b = revocation_block(HEIGHT, &good, revocation_marker(&relay_pk));
    let effect = l.check(&b, &parent).expect("revoked");
    assert_eq!(effect.fast.revoked, Some(relay_pk));
    let after = applied(&parent, &effect);
    assert!(after.fast.is_closed(&relay_pk));
    // No fast release after it.
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let fast = fast_block(HEIGHT + 1, &r, ALICE, &l.c0, &world, &l.attestation(&world));
    assert_eq!(
        l.check(&fast, &after),
        Err(DestinationBlockError::FastKeyClosed)
    );
    // Nor in the block that revokes.
    let mut both = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &l.attestation(&world));
    both.transactions
        .extend(marker_group(700, revocation_marker(&relay_pk)));
    both.destination.as_mut().unwrap().objects.push(object(
        DestinationObjectKind::FastKeyRevocation,
        good.encode_payload(),
    ));
    assert_eq!(
        l.check(&both, &parent),
        Err(DestinationBlockError::FastKeyClosed)
    );
    // Twice.
    let again = revocation_block(HEIGHT + 1, &good, revocation_marker(&relay_pk));
    assert_eq!(
        l.check(&again, &after),
        Err(DestinationBlockError::FastKeyClosed)
    );
    // Signed by the relay's key (a thief of it cannot revoke, nor lift).
    let by_relay = revoke(&l.relay, network_id(), relay_pk);
    assert_eq!(
        l.check(
            &revocation_block(HEIGHT, &by_relay, revocation_marker(&relay_pk)),
            &parent
        ),
        Err(DestinationBlockError::FastBadSignature)
    );
    // Of another key, or another network.
    let (_, other) = test_key("stranger");
    let of_other = revoke(&l.cold, network_id(), other);
    assert_eq!(
        l.check(
            &revocation_block(HEIGHT, &of_other, revocation_marker(&other)),
            &parent
        ),
        Err(DestinationBlockError::FastStatementMismatch)
    );
    let mut net = network_id();
    net[0] ^= 1;
    let elsewhere = revoke(&l.cold, net, relay_pk);
    assert_eq!(
        l.check(
            &revocation_block(HEIGHT, &elsewhere, revocation_marker(&relay_pk)),
            &parent
        ),
        Err(DestinationBlockError::FastStatementMismatch)
    );
    // No cold key in the build.
    let no_cold = DestinationRules {
        base_return: BaseReturnRules {
            fast: FastLaneRules {
                revoke_key: None,
                ..l.rules.base_return.fast
            },
            ..l.rules.base_return
        },
        ..l.rules
    };
    assert_eq!(
        validate_block_destination(&b, &parent, &no_cold, &l.keys),
        Err(DestinationBlockError::FastRevokeKeyUnset)
    );
    // Without its marker, or with another's.
    let mut bare = b.clone();
    bare.transactions.truncate(1);
    assert_eq!(
        l.check(&bare, &parent),
        Err(DestinationBlockError::FastObjectsDoNotMatchMarkers)
    );
    assert_eq!(
        l.check(
            &revocation_block(HEIGHT, &good, revocation_marker(&other)),
            &parent
        ),
        Err(DestinationBlockError::FastObjectsDoNotMatchMarkers)
    );
    // Beside a committee update: allowed (208 bytes; it must pass at once).
    let c1 = committee(2);
    let update = committee_update(&l.c0, P0, &c1).encode_payload();
    let mut with_update = b.clone();
    with_update.transactions.extend(update_group(500, &update));
    with_update
        .destination
        .as_mut()
        .unwrap()
        .objects
        .insert(0, object(DestinationObjectKind::CommitteeUpdate, update));
    assert!(l.check(&with_update, &parent).is_ok());
}

// ---------------------------------------------------------------------------
// The state: horizon, undo, encoding, snapshot
// ---------------------------------------------------------------------------

#[test]
fn the_fast_lane_forgets_a_release_past_its_horizon_unless_contradicted() {
    let l = lane();
    let (parent, _) = after_fast_release(&l);
    let horizon = l.rules.base_return.fast.reconcile_blocks;
    let mut at = parent.clone();
    at.tip = HEIGHT + horizon - 1;
    let empty = |h: u64| block_with(h, vec![], vec![]);
    let effect = l
        .check(&empty(HEIGHT + horizon), &at)
        .expect("an empty block");
    assert_eq!(effect.fast.expired, vec![3]);
    let mut before = parent.clone();
    before.tip = HEIGHT + horizon - 2;
    let effect = l
        .check(&empty(HEIGHT + horizon - 1), &before)
        .expect("an empty block");
    assert!(effect.fast.expired.is_empty());
    let mut waiting = at.clone();
    waiting.fast.records.get_mut(&3).unwrap().contradicted = true;
    let effect = l
        .check(&empty(HEIGHT + horizon), &waiting)
        .expect("an empty block");
    assert!(effect.fast.expired.is_empty());
}

#[test]
fn the_fast_lane_is_state_version_3_and_round_trips() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    assert_eq!(parent.encode()[0], 1);
    let (after, record) = after_fast_release(&l);
    let bytes = after.encode();
    assert_eq!(bytes[0], DESTINATION_STATE_VERSION_FAST);
    assert_eq!(DestinationState::decode(&bytes), Ok(after.clone()));
    // With a contradiction, a revocation and an expiry in the undo.
    let mut fuller = after.clone();
    let entry = entry_for(&l, 3, &record);
    let effect = DestinationEffect {
        height: HEIGHT + 1,
        vault: VaultEffect {
            bridge_locked_after: after.bridge_locked,
            ..VaultEffect::default()
        },
        committees_after: None,
        committee_update: None,
        advances: AdvanceEffect::default(),
        fast: FastEffect {
            contradicted: vec![entry],
            revoked: Some([0x33; KEY_BYTES]),
            ..FastEffect::default()
        },
    };
    fuller.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    let bytes = fuller.encode();
    assert_eq!(DestinationState::decode(&bytes), Ok(fuller.clone()));
    // Canonical: a version 3 that holds nothing of the fast lane is refused.
    let mut v3_empty = parent.encode();
    v3_empty[0] = DESTINATION_STATE_VERSION_FAST;
    v3_empty.extend_from_slice(&0u32.to_le_bytes()); // advances
    for _ in &parent.undo {
        v3_empty.extend_from_slice(&[0; 12]);
    }
    v3_empty.extend_from_slice(&[0; 12]); // records, contradictions, revocations
    assert_eq!(
        DestinationState::decode(&v3_empty),
        Err(DestinationStateError::Malformed)
    );
    // The undo brings the state of before back, byte for byte.
    let back = fuller.truncate_above(HEIGHT).unwrap().unwrap();
    assert_eq!(back.encode(), after.encode());
}

/// Headers whose `alloc_counter` is `10 × height`.
fn alloc(h: u64) -> Option<u64> {
    Some(h * 10)
}

fn install(
    rules: &DestinationRules,
    file: &DestinationSnapshotFile,
    tip: u64,
    slots: &[(Address, u64)],
) -> Result<DestinationState, SnapshotDestinationError> {
    let floor = alloc(rules.activation_height.unwrap() - 1).unwrap();
    let mut check = SnapshotDestinationCheck::new(file, tip, floor, *rules);
    for (owner, id) in slots {
        check.observe_slot(owner, 0, *id);
    }
    check.finish(alloc, &mut CommitteeKeyCache::default())
}

/// A boundary the return over Base governs: every release of the horizon
/// opens its marker, fast or slow; the contradictions and revocations open
/// theirs; a lying file is refused.
#[test]
fn a_snapshot_rebuilds_the_fast_lane_from_its_markers() {
    let l = lane();
    let rules = l.rules;
    let tip = HEIGHT + 20;
    let at = |h: u64| h * 10 - 3;
    let l2 = 56_993_063;
    let key = l.relay_key();
    let fast5 = SnapshotRelease {
        n: 5,
        owner: ALICE,
        amount: 5 * JTM,
        fast_l2_block: Some(l2),
    };
    let slow6 = SnapshotRelease {
        n: 6,
        owner: BOB,
        amount: 2 * JTM,
        fast_l2_block: None,
    };
    let fast7 = SnapshotRelease {
        n: 7,
        owner: ALICE,
        amount: 3 * JTM,
        fast_l2_block: Some(l2),
    };
    let contradiction = ContradictionEntry {
        n: 7,
        owner: ALICE,
        amount: 3 * JTM,
        l2_block: l2,
        height: HEIGHT + 3,
        key: Some(key),
    };
    let slots = vec![
        (fast5.marker(), at(HEIGHT + 2)),
        (fast7.marker(), at(HEIGHT + 3)),
        (slow6.marker(), at(HEIGHT + 4)),
        (contradiction.marker(), at(HEIGHT + 9)),
        (revocation_marker(&key), at(HEIGHT + 10)),
    ];
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: Vec::new(),
        fast: Some(FastSnapshot {
            releases: vec![fast5, fast7, slow6],
            contradictions: vec![contradiction],
            revocations: vec![key],
        }),
    };
    let state = install(&rules, &file, tip, &slots).expect("the fast lane");
    assert_eq!(state.window.len(), 3);
    assert_eq!(state.fast.records.len(), 2);
    assert_eq!(state.fast.records[&5].height, HEIGHT + 2);
    assert!(!state.fast.records[&5].contradicted);
    assert!(state.fast.records[&7].contradicted && !state.fast.records[&7].consumed);
    assert_eq!(state.fast.contradictions, vec![contradiction]);
    assert_eq!(state.fast.revocations, vec![key]);
    assert_eq!(state.fast.deficit(), 3 * JTM);
    // The file round-trips, as JTMDST03.
    let bytes = file.encode();
    assert_eq!(&bytes[..8], b"JTMDST03");
    assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file.clone()));
    // A fast release passed off as slow, a slow one as fast, one forgotten,
    // a contradiction or a revocation forgotten or altered.
    let lies: Vec<FastSnapshot> = vec![
        FastSnapshot {
            releases: vec![
                SnapshotRelease {
                    fast_l2_block: None,
                    ..fast5
                },
                fast7,
                slow6,
            ],
            ..file.fast.clone().unwrap()
        },
        FastSnapshot {
            releases: vec![
                fast5,
                fast7,
                SnapshotRelease {
                    fast_l2_block: Some(l2),
                    ..slow6
                },
            ],
            ..file.fast.clone().unwrap()
        },
        FastSnapshot {
            releases: vec![fast7, slow6],
            ..file.fast.clone().unwrap()
        },
        FastSnapshot {
            contradictions: vec![],
            ..file.fast.clone().unwrap()
        },
        FastSnapshot {
            contradictions: vec![ContradictionEntry {
                key: None,
                ..contradiction
            }],
            ..file.fast.clone().unwrap()
        },
        FastSnapshot {
            revocations: vec![],
            ..file.fast.clone().unwrap()
        },
    ];
    for lie in lies {
        let lying = DestinationSnapshotFile {
            fast: Some(lie),
            ..file.clone()
        };
        assert!(matches!(
            install(&rules, &lying, tip, &slots),
            Err(SnapshotDestinationError::Mismatch { .. })
        ));
    }
    // The return over Base governs the boundary: the file of before is
    // refused.
    let old = DestinationSnapshotFile {
        fast: None,
        ..file.clone()
    };
    assert!(install(&rules, &old, tip, &slots).is_err());
    // The real burner paid (a second release marker of 7): consumed.
    let mut paid = slots.clone();
    let bob7 = SnapshotRelease {
        n: 7,
        owner: BOB,
        amount: 4 * JTM,
        fast_l2_block: None,
    };
    paid.push((bob7.marker(), at(HEIGHT + 11)));
    let file2 = DestinationSnapshotFile {
        fast: Some(FastSnapshot {
            releases: vec![fast5, fast7, slow6, bob7],
            ..file.fast.clone().unwrap()
        }),
        ..file.clone()
    };
    let state = install(&rules, &file2, tip, &paid).expect("consumed");
    assert!(state.fast.records[&7].consumed);
}

/// A node exports, from the return-over-Base height on, the fast lane's
/// file: the releases of the horizon, each fast or slow.
#[test]
fn a_snapshot_export_carries_the_releases_of_the_horizon() {
    let l = lane();
    let (after, record) = after_fast_release(&l);
    let file = after.snapshot_file_at(&l.keys, &l.rules).expect("a file");
    let fast = file.fast.clone().expect("JTMDST03");
    assert_eq!(
        fast.releases,
        vec![SnapshotRelease {
            n: 3,
            owner: ALICE,
            amount: 5 * JTM,
            fast_l2_block: Some(record.l2_block),
        }]
    );
    // Below the return over Base, the file of before.
    let below = state_at(HB - 1, known(&l.c0));
    let below_file = below.snapshot_file_at(&l.keys, &l.rules).expect("a file");
    assert_eq!(below_file.fast, None);
    // The undo's margin: a boundary one block below the tip still opens the
    // release.
    assert_eq!(l.rules.release_retention_at(HEIGHT), 14_401);
    assert_eq!(
        l.rules.release_retention_at(HB - 1),
        VAULT_RELEASE_WINDOW_BLOCKS
    );
}

// ---------------------------------------------------------------------------
// D188: a fast release consumes the advance of exactly its burn, no other
// ---------------------------------------------------------------------------

/// A reserve that advanced a burn the fast lane did not pay.
const RESERVE: Address = Address([0x5e; 32]);

/// The lane with a horizon of `blocks`, short enough to reach block by block.
fn lane_with_horizon(blocks: u64) -> Lane {
    let mut l = lane();
    l.rules.base_return.fast.reconcile_blocks = blocks;
    l
}

/// The branch after the block `HEIGHT - 1` making the advances `advances`
/// `(advancer, n, owner, amount)`.
fn after_advances(l: &Lane, advances: &[(Address, u64, Address, u64)]) -> DestinationState {
    let parent = state_at(HEIGHT - 2, known(&l.c0));
    let groups = advances
        .iter()
        .enumerate()
        .map(|(i, (advancer, n, owner, amount))| {
            advance_group(300 + 20 * i as u32, *advancer, *n, *owner, *amount)
        })
        .collect();
    let b = block_with(HEIGHT - 1, groups, vec![]);
    applied(&parent, &l.check(&b, &parent).expect("the advances"))
}

fn key(n: u64, owner: Address, amount: u64) -> AdvanceKey {
    AdvanceKey { n, owner, amount }
}

/// The fast block at `HEIGHT` paying `(3, ALICE, 5 JTM)` to `payee`.
fn fast_alice(l: &Lane, payee: Address) -> Block {
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    fast_block(HEIGHT, &r, payee, &l.c0, &world, &l.attestation(&world))
}

/// The block `HEIGHT + 1` contradicting the fast release `record` of 3 under
/// Base's final `withdrawals[3]` = BOB's 7 JTM, and paying that burn to `payee`.
fn contradiction_paying_bob(l: &Lane, record: &FastRecord, payee: Address) -> Block {
    let truth = release(3, BOB, 7 * JTM);
    let world = base_world(&truth, VALID, TIMES);
    contradiction_block(
        HEIGHT + 1,
        l,
        &world,
        &[(3, world.storage_proof.clone())],
        &[entry_for(l, 3, record)],
        &[(truth.clone(), payee)],
    )
}

/// The RET24NODE probe (§6), now a rule: a reserve advanced BOB's real burn;
/// the fast lane pays ALICE's by mistake. The fast block leaves the reserve's
/// advance held; after the contradiction the real burner's release repays the
/// reserve (V2), and a block paying BOB a second time is refused.
#[test]
fn d188_a_contradicted_fast_release_leaves_the_real_burns_advance_to_repay_the_reserve() {
    let l = lane();
    let parent = after_advances(&l, &[(RESERVE, 3, BOB, 7 * JTM)]);
    let effect = l.check(&fast_alice(&l, ALICE), &parent).expect("fast");
    assert!(effect.advances.consumed.is_empty());
    assert!(effect.advances.repaid.is_empty(), "no advance of ALICE's burn");
    let after = applied(&parent, &effect);
    assert_eq!(after.advances.repaid(3), None);
    assert_eq!(
        after.advances.get(&key(3, BOB, 7 * JTM)).map(|e| e.creditor),
        Some(RESERVE)
    );
    assert_eq!(after.advances.outstanding_of(&RESERVE), 7 * JTM);
    let record = effect.fast.created[0].1;
    assert!(matches!(
        l.check(&contradiction_paying_bob(&l, &record, BOB), &after),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasePaysOtherOwner { .. }
        ))
    ));
    let repaid = l
        .check(&contradiction_paying_bob(&l, &record, RESERVE), &after)
        .expect("the reserve repaid");
    assert_eq!(repaid.vault.releases, vec![(3, BOB, 7 * JTM)]);
    assert_eq!(repaid.fast.consumed, vec![3]);
    assert_eq!(repaid.advances.consumed, vec![3]);
    let end = applied(&after, &repaid);
    assert!(!end.advances.holds_n(3));
    assert_eq!(end.advances.outstanding_of(&RESERVE), 0);
    // Back through both blocks: exactly the states before.
    let back = end.clone().truncate_above(HEIGHT).unwrap().unwrap();
    assert_eq!(back, after);
    assert_eq!(back.truncate_above(HEIGHT - 1).unwrap(), Some(parent));
}

/// The advance of exactly the burn the fast lane pays is consumed by the fast
/// block (its creditor repaid, its outstanding freed), as before; another
/// advance of the same `n` stays held and counted.
#[test]
fn d188_a_fast_release_consumes_the_advance_of_exactly_its_burn_and_no_other() {
    let l = lane();
    let parent = after_advances(
        &l,
        &[(PAYER, 3, ALICE, 5 * JTM), (RESERVE, 3, BOB, 7 * JTM)],
    );
    assert!(matches!(
        l.check(&fast_alice(&l, ALICE), &parent),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasePaysOtherOwner { .. }
        ))
    ));
    let effect = l
        .check(&fast_alice(&l, PAYER), &parent)
        .expect("repays the advance of exactly the burn");
    let after = applied(&parent, &effect);
    assert_eq!(after.advances.get(&key(3, ALICE, 5 * JTM)), None);
    assert_eq!(after.advances.outstanding_of(&PAYER), 0);
    assert_eq!(
        after.advances.get(&key(3, BOB, 7 * JTM)).map(|e| e.origin),
        Some(RESERVE)
    );
    assert_eq!(after.advances.outstanding_of(&RESERVE), 7 * JTM);
    assert_eq!(after.clone().truncate_above(HEIGHT - 1).unwrap(), Some(parent));
}

/// Never contradicted, the fast release is forgotten at its horizon, and that
/// block consumes the other advances of its `n` (they were wrong: their
/// authors lose them); not one block earlier. The undo, block by block, gives
/// back exactly each state before.
#[test]
fn d188_the_other_advances_of_n_are_consumed_where_its_fast_release_expires() {
    let l = lane_with_horizon(3);
    let parent = after_advances(&l, &[(RESERVE, 3, BOB, 7 * JTM)]);
    let mut states = vec![parent.clone()];
    let effect = l.check(&fast_alice(&l, ALICE), &parent).expect("fast");
    states.push(applied(&parent, &effect));
    for h in HEIGHT + 1..=HEIGHT + 3 {
        let tip = states.last().unwrap().clone();
        let effect = l.check(&block_with(h, vec![], vec![]), &tip).expect("empty");
        if h < HEIGHT + 3 {
            assert!(effect.fast.expired.is_empty());
            assert!(effect.advances.consumed.is_empty());
            assert!(applied(&tip, &effect).advances.holds_n(3));
        } else {
            assert_eq!(effect.fast.expired, vec![3]);
            assert_eq!(effect.advances.consumed, vec![3]);
        }
        states.push(applied(&tip, &effect));
    }
    let end = states.last().unwrap().clone();
    assert!(!end.advances.holds_n(3) && end.advances.is_empty());
    assert_eq!(end.advances.outstanding_of(&RESERVE), 0);
    assert!(end.fast.records.is_empty());
    let mut s = end;
    for before in states.iter().rev().skip(1) {
        s = s.truncate_above(before.tip).unwrap().unwrap();
        assert_eq!(&s, before);
    }
}

/// What a paid `n` refused before it still refuses with an advance of it
/// held: a new advance of it, the transfer of a held advance's claim.
#[test]
fn d188_a_paid_n_still_refuses_a_new_advance_and_a_transfer_of_a_claim() {
    let l = lane();
    let parent = after_advances(&l, &[(RESERVE, 3, BOB, 7 * JTM)]);
    let effect = l.check(&fast_alice(&l, ALICE), &parent).expect("fast");
    let after = applied(&parent, &effect);
    let held = *after.advances.get(&key(3, BOB, 7 * JTM)).expect("held");
    let transfer = block_with(
        HEIGHT + 1,
        vec![logical(
            400,
            RESERVE,
            &[(PAYER, JTM), (held.transfer_marker(3, &PAYER), 0)],
            FEE,
        )],
        vec![],
    );
    assert_eq!(
        l.check(&transfer, &after),
        Err(DestinationBlockError::Advance(
            AdvanceError::NoAdvanceToTransfer { group: 0 }
        ))
    );
    let again = block_with(
        HEIGHT + 1,
        vec![advance_group(400, PAYER, 3, ALICE, 4 * JTM)],
        vec![],
    );
    assert_eq!(
        l.check(&again, &after),
        Err(DestinationBlockError::Advance(
            AdvanceError::AdvanceOfReleased { n: 3 }
        ))
    );
    // Before the fast release, the same transfer was the reserve's to make.
    let transfer_before = block_with(
        HEIGHT,
        vec![logical(
            400,
            RESERVE,
            &[(PAYER, JTM), (held.transfer_marker(3, &PAYER), 0)],
            FEE,
        )],
        vec![],
    );
    assert!(l.check(&transfer_before, &parent).is_ok());
}

/// One branch of D188, block by block, with every marker it creates
/// `(owner, creation id)` and its state after each block.
struct Replay {
    states: Vec<DestinationState>,
    slots: Vec<(Address, u64)>,
}

impl Replay {
    /// From the advances `advances` (block `HEIGHT - 1`) and the fast release
    /// of `(3, ALICE, 5 JTM)` paying `payee` (block `HEIGHT`).
    fn start(l: &Lane, advances: &[(Address, u64, Address, u64)], payee: Address) -> Self {
        use crate::consensus::destination::advance::advance_marker;
        let at = |h: u64, i: u64| h * 10 - 9 + i;
        let parent = after_advances(l, advances);
        let mut slots: Vec<(Address, u64)> = advances
            .iter()
            .enumerate()
            .map(|(i, (advancer, n, owner, amount))| {
                (advance_marker(*n, owner, *amount, advancer), at(HEIGHT - 1, i as u64))
            })
            .collect();
        let effect = l.check(&fast_alice(l, payee), &parent).expect("fast");
        slots.push((effect.fast.created[0].1.marker(3), at(HEIGHT, 0)));
        let after = applied(&parent, &effect);
        Self {
            states: vec![parent, after],
            slots,
        }
    }

    fn tip(&self) -> &DestinationState {
        self.states.last().unwrap()
    }

    /// The next block, with the markers it creates.
    fn push(&mut self, l: &Lane, b: &Block, markers: &[Address]) -> DestinationEffect {
        let effect = l.check(b, self.tip()).expect("the next block");
        let h = b.header.height;
        for (i, marker) in markers.iter().enumerate() {
            self.slots.push((*marker, h * 10 - 9 + i as u64));
        }
        let next = applied(self.tip(), &effect);
        self.states.push(next);
        effect
    }

    fn slots_to(&self, tip: u64) -> Vec<(Address, u64)> {
        self.slots
            .iter()
            .filter(|(_, id)| id.div_ceil(10) <= tip)
            .copied()
            .collect()
    }

    /// Every state from the fast block on: its snapshot export installs, from
    /// the markers of its branch, to exactly its advances (held and
    /// remembered), fast records and paid set; its bytes round-trip.
    fn assert_snapshots_equal_the_replay(&self, l: &Lane) {
        for state in &self.states[1..] {
            let file = export(l, state);
            let bytes = file.encode();
            assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file.clone()));
            let rebuilt = install(&l.rules, &file, state.tip, &self.slots_to(state.tip))
                .unwrap_or_else(|e| panic!("tip {}: {e:?}", state.tip));
            assert_eq!(rebuilt.advances, state.advances, "tip {}", state.tip);
            assert_eq!(rebuilt.fast.records, state.fast.records, "tip {}", state.tip);
            assert_eq!(rebuilt.released, state.released, "tip {}", state.tip);
            assert_eq!(DestinationState::decode(&state.encode()), Ok(state.clone()));
        }
    }
}

/// D188 through a snapshot and the state's bytes, in the three cases: the
/// reserve's advance of the real burn held after the fast release, then
/// repaid after the contradiction; the advance of exactly the burn repaid
/// (remembered) beside a wrong one held, both gone at the horizon; the
/// advance of exactly the burn alone (the test chain's case).
#[test]
fn d188_a_snapshot_rebuilds_exactly_the_replays_advances() {
    let l = lane_with_horizon(3);
    let empty = |h: u64| block_with(h, vec![], vec![]);
    // The contradiction, and the real burner's release repaying the reserve.
    let mut a = Replay::start(&l, &[(RESERVE, 3, BOB, 7 * JTM)], ALICE);
    let record = a.tip().fast.records[&3];
    let real = contradiction_paying_bob(&l, &record, RESERVE);
    a.push(
        &l,
        &real,
        &[entry_for(&l, 3, &record).marker(), release(3, BOB, 7 * JTM).marker()],
    );
    assert!(a.tip().advances.is_empty());
    for h in HEIGHT + 2..=HEIGHT + 3 {
        a.push(&l, &empty(h), &[]);
    }
    a.assert_snapshots_equal_the_replay(&l);
    // The exact advance alone repaid, then Base contradicts: the real
    // burner (no advance of his) is paid, and the memory goes with it.
    let mut d = Replay::start(&l, &[(PAYER, 3, ALICE, 5 * JTM)], PAYER);
    let record = d.tip().fast.records[&3];
    let effect = d.push(
        &l,
        &contradiction_paying_bob(&l, &record, BOB),
        &[entry_for(&l, 3, &record).marker(), release(3, BOB, 7 * JTM).marker()],
    );
    assert_eq!(effect.advances.consumed, vec![3]);
    assert!(d.tip().advances.is_empty());
    for h in HEIGHT + 2..=HEIGHT + 3 {
        d.push(&l, &empty(h), &[]);
    }
    d.assert_snapshots_equal_the_replay(&l);
    let mut s = d.tip().clone();
    for before in d.states.iter().rev().skip(1) {
        s = s.truncate_above(before.tip).unwrap().unwrap();
        assert_eq!(&s, before);
    }
    // The exact advance repaid, a wrong one held, to the horizon.
    for advances in [
        vec![(PAYER, 3, ALICE, 5 * JTM), (RESERVE, 3, BOB, 7 * JTM)],
        vec![(PAYER, 3, ALICE, 5 * JTM)],
    ] {
        let mut b = Replay::start(&l, &advances, PAYER);
        assert_eq!(
            b.tip().advances.repaid(3).map(|e| (e.origin, e.creditor)),
            Some((PAYER, PAYER))
        );
        for h in HEIGHT + 1..=HEIGHT + 3 {
            b.push(&l, &empty(h), &[]);
        }
        assert!(b.tip().advances.is_empty());
        b.assert_snapshots_equal_the_replay(&l);
        // The undo, block by block: each state of before, byte for byte.
        let mut s = b.tip().clone();
        for before in b.states.iter().rev().skip(1) {
            s = s.truncate_above(before.tip).unwrap().unwrap();
            assert_eq!(&s, before);
            assert_eq!(s.encode(), before.encode());
        }
    }
}

/// A file that hides or invents an advance of a paid `n` whose fast release
/// is remembered, or passes a held one off as the repaid one, is refused.
#[test]
fn d188_a_lying_snapshot_of_a_fast_released_n_is_refused() {
    let l = lane();
    let b = Replay::start(
        &l,
        &[(PAYER, 3, ALICE, 5 * JTM), (RESERVE, 3, BOB, 7 * JTM)],
        PAYER,
    );
    let state = b.tip();
    let slots = b.slots_to(state.tip);
    let file = export(&l, state);
    let repaid = (3, entry_of_test(PAYER, ALICE, 5 * JTM));
    let held = (3, entry_of_test(RESERVE, BOB, 7 * JTM));
    assert_eq!(file.advances, vec![repaid, held]);
    assert!(install(&l.rules, &file, state.tip, &slots).is_ok());
    for advances in [
        // The repaid one forgotten, the held one forgotten.
        vec![held],
        vec![repaid],
        // The repaid one from another advancer, or naming a creditor.
        vec![(3, entry_of_test(RESERVE, ALICE, 5 * JTM)), held],
        vec![(3, AdvanceEntry { creditor: BOB, ..repaid.1 }), held],
        // One more of 3 that no marker opens.
        vec![repaid, (3, entry_of_test(BOB, ALICE, 6 * JTM)), held],
    ] {
        let lying = DestinationSnapshotFile {
            advances,
            ..file.clone()
        };
        assert!(
            matches!(
                install(&l.rules, &lying, state.tip, &slots),
                Err(SnapshotDestinationError::Mismatch { .. })
            ),
            "{:?}",
            lying.advances
        );
    }
    // Without its exact advance (the fast release paid ALICE herself), a
    // file claiming one is refused: no such marker.
    let c = Replay::start(&l, &[(RESERVE, 3, BOB, 7 * JTM)], ALICE);
    let file = export(&l, c.tip());
    assert_eq!(file.advances, vec![held]);
    let claimed = DestinationSnapshotFile {
        advances: vec![repaid, held],
        ..file.clone()
    };
    assert!(install(&l.rules, &claimed, c.tip().tip, &c.slots_to(c.tip().tip)).is_err());
    // The state's bytes: the repaid one's creditor is its origin, or the
    // bytes are refused.
    let mut odd = state.clone();
    odd.advances
        .restore_repaid(3, AdvanceEntry { creditor: BOB, ..repaid.1 });
    assert_eq!(
        DestinationState::decode(&odd.encode()),
        Err(DestinationStateError::Malformed)
    );
}

/// The snapshot export of `state` (its committees' updates left out: these
/// branches create no committee marker).
fn export(l: &Lane, state: &DestinationState) -> DestinationSnapshotFile {
    DestinationSnapshotFile {
        committee_updates: Vec::new(),
        ..state.snapshot_file_at(&l.keys, &l.rules).expect("a file")
    }
}

fn entry_of_test(origin: Address, owner: Address, amount: u64) -> AdvanceEntry {
    AdvanceEntry {
        origin,
        creditor: origin,
        owner,
        amount,
    }
}

/// The advance a fast release repays is remembered with its origin as its
/// creditor (what a snapshot can check), even after a transfer of its claim;
/// the state's bytes keep it.
#[test]
fn d188_the_repaid_advance_is_remembered_by_its_origin() {
    let l = lane();
    let mut parent = state_at(HEIGHT - 1, known(&l.c0));
    let transferred = AdvanceEntry {
        origin: PAYER,
        creditor: BOB,
        owner: ALICE,
        amount: 5 * JTM,
    };
    parent.advances.insert(3, transferred);
    let effect = l
        .check(&fast_alice(&l, BOB), &parent)
        .expect("repays the creditor");
    assert_eq!(effect.advances.repaid, vec![key(3, ALICE, 5 * JTM)]);
    let after = applied(&parent, &effect);
    assert_eq!(after.advances.get(&key(3, ALICE, 5 * JTM)), None);
    assert_eq!(after.advances.outstanding_of(&PAYER), 0);
    assert_eq!(
        after.advances.repaid(3),
        Some(&AdvanceEntry {
            creditor: PAYER,
            ..transferred
        })
    );
    assert_eq!(DestinationState::decode(&after.encode()), Ok(after.clone()));
    let back = after.truncate_above(HEIGHT - 1).unwrap().unwrap();
    assert_eq!(back, parent);
}

// ---------------------------------------------------------------------------
// FIXALL: D188's transition (D199) — a node updated in place recalls the
// repaid advances from the live state
// ---------------------------------------------------------------------------

/// The live owners of the D188 branch besides its markers: the advancer's
/// change (`PAYER`, block `HEIGHT - 1`), the owner paid by the advance
/// (`ALICE`), another account (`BOB`).
fn with_owners(markers: Vec<(Address, u64)>) -> Vec<(Address, u64)> {
    let mut live = markers;
    live.extend([
        (PAYER, (HEIGHT - 1) * 10 - 4),
        (ALICE, (HEIGHT - 1) * 10 - 3),
        (BOB, HEIGHT * 10 - 4),
    ]);
    live
}

/// The branch of `Replay::start(advances, PAYER)` then empty blocks up to
/// `tip`, as the replay holds it, and as a node updated in place holds it:
/// its build of before D188 judged the fast block (`HEIGHT`) — every advance
/// of 3 consumed, nothing remembered — and the blocks after are judged alike.
fn replay_and_in_place(
    l: &Lane,
    advances: &[(Address, u64, Address, u64)],
    tip: u64,
) -> (Replay, Vec<DestinationState>) {
    let mut r = Replay::start(l, advances, PAYER);
    let parent = r.states[0].clone();
    let mut old = l.check(&fast_alice(l, PAYER), &parent).expect("fast");
    old.advances.repaid.clear();
    old.advances.consumed = vec![3];
    let mut in_place = vec![applied(&parent, &old)];
    for h in HEIGHT + 1..=tip {
        let b = block_with(h, vec![], vec![]);
        r.push(l, &b, &[]);
        let last = in_place.last().unwrap();
        let effect = l.check(&b, last).expect("the next block");
        in_place.push(applied(last, &effect));
    }
    (r, in_place)
}

/// (a), (b): the state of a node updated in place has no memory of the
/// advance its fast release repaid, and the snapshot it exports is refused
/// (D199: "advances do not match their markers"); recalled from the live
/// state, it is the replay's state byte for byte (the undo included), its
/// export is the replay's and installs to the replay's advances, and its undo
/// brings back the replay's states — below the fix height, and above it with
/// the `JTMADV02` marker made before it (FIXRC ET-1).
#[test]
fn fixall_a_node_updated_in_place_recalls_the_repaid_advance_as_the_replay_holds_it() {
    for fix_height in [None, Some(HEIGHT + 2)] {
        let mut l = lane();
        l.rules.base_return.advance.fix_height = fix_height;
        let (r, in_place) = replay_and_in_place(&l, &[(PAYER, 3, ALICE, 5 * JTM)], HEIGHT + 3);
        let parent = &r.states[0];
        for (replay, before) in r.states[1..].iter().zip(&in_place) {
            let tip = replay.tip;
            assert_eq!(before.tip, tip);
            assert_eq!(before.advances.repaid(3), None, "tip {tip}");
            assert_ne!(before.encode(), replay.encode(), "tip {tip}");
            assert_eq!(
                install(&l.rules, &export(&l, before), tip, &r.slots_to(tip)),
                Err(SnapshotDestinationError::Mismatch {
                    reason: "advances do not match their markers"
                }),
                "tip {tip}: the export of the node updated in place"
            );
            let mut s = before.clone();
            let found = s
                .recall_repaid_advances(&l.rules, &with_owners(r.slots_to(tip)), alloc)
                .unwrap();
            assert_eq!(
                found,
                RecalledAdvances {
                    recalled: vec![(3, PAYER)],
                    left: Vec::new(),
                },
                "tip {tip}"
            );
            assert_eq!(&s, replay, "tip {tip}");
            assert_eq!(s.encode(), replay.encode(), "tip {tip}");
            let file = export(&l, &s);
            assert_eq!(file, export(&l, replay), "tip {tip}");
            let installed = install(&l.rules, &file, tip, &r.slots_to(tip))
                .unwrap_or_else(|e| panic!("tip {tip}: {e:?}"));
            assert_eq!(installed.advances, replay.advances, "tip {tip}");
            assert_eq!(installed.fast, replay.fast, "tip {tip}");
            assert_eq!(installed.released, replay.released, "tip {tip}");
            assert_eq!(
                s.truncate_above(HEIGHT - 1).unwrap().as_ref(),
                Some(parent),
                "tip {tip}: the undo of the recalled state"
            );
        }
    }
}

/// (c): the recall is idempotent, and leaves a state that has its memory —
/// replayed, recalled, or installed from a snapshot (ET-3's install) — as it
/// is; the installed node's own export installs again.
#[test]
fn fixall_the_recall_is_idempotent() {
    let l = lane();
    let tip = HEIGHT + 2 + VAULT_RELEASE_WINDOW_BLOCKS;
    let (r, in_place) = replay_and_in_place(&l, &[(PAYER, 3, ALICE, 5 * JTM)], tip);
    let live = with_owners(r.slots_to(tip));
    let mut s = in_place.last().unwrap().clone();
    s.recall_repaid_advances(&l.rules, &live, alloc).unwrap();
    let mut installed = install(&l.rules, &export(&l, &s), tip, &r.slots_to(tip)).unwrap();
    assert_eq!(installed.advances, r.tip().advances);
    for state in [&mut s, &mut r.tip().clone(), &mut installed] {
        let before = state.clone();
        assert_eq!(
            state.recall_repaid_advances(&l.rules, &live, alloc),
            Ok(RecalledAdvances::default())
        );
        assert_eq!(*state, before);
        assert_eq!(state.encode(), before.encode());
    }
    let again = install(&l.rules, &export(&l, &installed), tip, &r.slots_to(tip))
        .expect("the installed node's export installs");
    assert_eq!(again.advances, installed.advances);
}

/// (d): nothing changes for a state without an advance to recall: a fast
/// release that repaid none, a branch without fast release, the return over
/// Base dormant, a fast release reconciled (its record consumed).
#[test]
fn fixall_the_recall_changes_nothing_without_an_advance() {
    let l = lane();
    let mut no_advance = Replay::start(&l, &[], ALICE);
    no_advance.push(&l, &block_with(HEIGHT + 1, vec![], vec![]), &[]);
    let (r, in_place) = replay_and_in_place(&l, &[(PAYER, 3, ALICE, 5 * JTM)], HEIGHT + 1);
    let mut dormant = l.rules;
    dormant.base_return.activation_height = None;
    // A fast release reconciled: contradicted, the real burner paid (the
    // memory consumed with it), the repaid advance's marker still live.
    let mut reconciled = Replay::start(&l, &[(PAYER, 3, ALICE, 5 * JTM)], PAYER);
    let record = reconciled.tip().fast.records[&3];
    reconciled.push(
        &l,
        &contradiction_paying_bob(&l, &record, BOB),
        &[entry_for(&l, 3, &record).marker(), release(3, BOB, 7 * JTM).marker()],
    );
    assert!(reconciled.tip().fast.records[&3].consumed);
    let cases = [
        (no_advance.tip().clone(), l.rules, no_advance.slots_to(HEIGHT + 1)),
        (state_at(HEIGHT - 1, known(&l.c0)), l.rules, r.slots_to(HEIGHT + 1)),
        (in_place.last().unwrap().clone(), dormant, r.slots_to(HEIGHT + 1)),
        (reconciled.tip().clone(), l.rules, reconciled.slots_to(HEIGHT + 1)),
    ];
    for (i, (state, rules, slots)) in cases.into_iter().enumerate() {
        let mut s = state.clone();
        assert_eq!(
            s.recall_repaid_advances(&rules, &with_owners(slots), alloc),
            Ok(RecalledAdvances::default()),
            "case {i}"
        );
        assert_eq!(s.encode(), state.encode(), "case {i}");
    }
}

/// The recall never guesses: another burn's advance of `n` (which the build
/// of before consumed and the replay holds) or an advancer that owns no live
/// slot leave the state as it was, said (two live owners opening the marker
/// would take a 64-bit collision on the advancer: not built here); a marker
/// the install does not count (made by a coinbase, or below the return over
/// Base) is not one.
#[test]
fn fixall_the_recall_leaves_what_the_live_state_does_not_tell() {
    use crate::consensus::destination::advance::advance_marker;
    use crate::consensus::params::coinbase_creation_id;
    let l = lane();
    let tip = HEIGHT + 1;
    // Another burn's advance of 3, held by the replay.
    let (r, in_place) = replay_and_in_place(
        &l,
        &[(PAYER, 3, ALICE, 5 * JTM), (RESERVE, 3, BOB, 7 * JTM)],
        tip,
    );
    assert!(r.tip().advances.get(&key(3, BOB, 7 * JTM)).is_some());
    let mut s = in_place.last().unwrap().clone();
    let mut live = with_owners(r.slots_to(tip));
    live.push((RESERVE, HEIGHT * 10 - 3));
    assert_eq!(
        s.recall_repaid_advances(&l.rules, &live, alloc),
        Ok(RecalledAdvances {
            recalled: Vec::new(),
            left: vec![(3, "advances of other burns of n")],
        })
    );
    assert_eq!(&s, in_place.last().unwrap());
    // The advancer owns no live slot; or a second owner opens the marker.
    let (r, in_place) = replay_and_in_place(&l, &[(PAYER, 3, ALICE, 5 * JTM)], tip);
    let markers = r.slots_to(tip);
    let marker = markers[0].0;
    assert_eq!(marker, advance_marker(3, &ALICE, 5 * JTM, &PAYER));
    let without_advancer: Vec<(Address, u64)> =
        with_owners(markers.clone()).into_iter().filter(|(o, _)| *o != PAYER).collect();
    let mut s = in_place.last().unwrap().clone();
    assert_eq!(
        s.recall_repaid_advances(&l.rules, &without_advancer, alloc),
        Ok(RecalledAdvances {
            recalled: Vec::new(),
            left: vec![(3, "no live owner opens its marker as the burn paid")],
        })
    );
    assert_eq!(&s, in_place.last().unwrap());
    // Markers the install would not count: a coinbase output and one below
    // the return over Base's floor; nor is an advance of another `n` one of
    // 3; the recall goes on as without them.
    let floor = alloc(l.rules.base_return.activation_height.unwrap() - 1).unwrap();
    let mut live = with_owners(markers);
    let other = advance_marker(3, &BOB, 7 * JTM, &RESERVE);
    live.push((other, coinbase_creation_id(HEIGHT)));
    live.push((other, floor));
    live.push((advance_marker(4, &BOB, 7 * JTM, &RESERVE), HEIGHT * 10 - 2));
    let mut s = in_place.last().unwrap().clone();
    assert_eq!(
        s.recall_repaid_advances(&l.rules, &live, alloc).map(|f| f.recalled),
        Ok(vec![(3, PAYER)])
    );
    assert_eq!(&s, r.tip());
}

// ---------------------------------------------------------------------------
// FIXRC (AUDIT-FINAL2 §3.4, §3.5): RC-2, ET-3, RC-3
// ---------------------------------------------------------------------------

/// RC-2: the honest block "contradiction of 3 + the real burner of 3 paid",
/// relayed with the uncommitted contradiction object's `n` changed (3 → 4).
/// The header commits to the marker (`n` = 3 in clear), not to the object:
/// the refusal must not condemn the block (a re-download serves it right).
#[test]
fn a_tampered_contradiction_object_never_condemns_an_honest_block() {
    let l = lane();
    let (parent, record) = after_fast_release(&l);
    let honest = contradiction_paying_bob(&l, &record, BOB);
    assert!(l.check(&honest, &parent).is_ok(), "the honest block");
    let world = base_world(&release(3, BOB, 7 * JTM), VALID, TIMES);
    for n in [4u64, 9] {
        let tampered = replace(
            &honest,
            DestinationObjectKind::FastContradiction,
            FastContradiction {
                n,
                storage_proof: world.storage_proof.clone(),
            }
            .encode_payload(),
        );
        // Same header, same committed transactions.
        assert_eq!(tampered.header, honest.header);
        assert_eq!(tampered.transactions, honest.transactions);
        let e = l.check(&tampered, &parent).expect_err("tampered");
        assert!(!e.condemns_block(), "n = {n}: {e:?} condemns an honest block");
    }
}

/// ET-3: a node installed from a snapshot exports a snapshot another node
/// installs — here a boundary whose fast release (`HEIGHT + 2`) is in the
/// horizon but out of the window (V6) of the next block.
#[test]
fn an_installed_state_exports_a_snapshot_another_node_installs() {
    let l = lane();
    let rules = l.rules;
    let at = |h: u64| h * 10 - 3;
    let fast5 = SnapshotRelease {
        n: 5,
        owner: ALICE,
        amount: 5 * JTM,
        fast_l2_block: Some(56_993_063),
    };
    let slots = vec![(fast5.marker(), at(HEIGHT + 2))];
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: Vec::new(),
        fast: Some(FastSnapshot {
            releases: vec![fast5],
            contradictions: Vec::new(),
            revocations: Vec::new(),
        }),
    };
    for tip in [HEIGHT + 20, HEIGHT + 2 + VAULT_RELEASE_WINDOW_BLOCKS + 100] {
        let installed = install(&rules, &file, tip, &slots).expect("the first install");
        assert_eq!(installed.fast.records[&5].height, HEIGHT + 2);
        let exported = export(&l, &installed);
        assert_eq!(exported, file, "tip {tip}: the installed node exports the file it installed");
        let again = install(&rules, &exported, tip, &slots)
            .unwrap_or_else(|e| panic!("tip {tip}: the second install: {e:?}"));
        assert_eq!(again.fast, installed.fast);
        assert_eq!(again.released, installed.released);
        assert_eq!(again.released_in_window(tip + 1, VAULT_RELEASE_WINDOW_BLOCKS),
                   installed.released_in_window(tip + 1, VAULT_RELEASE_WINDOW_BLOCKS));
    }
}

/// RC-3: a fast release signed by the relay key of its time stays valid when
/// the build is re-armed with another key afterwards (history replays); from
/// the rotation's height the new key signs; a contradiction closes the key
/// that signed its fast release, not the new one. Base's pins likewise: a
/// block keeps the pins of its height.
#[test]
fn history_signed_by_a_former_key_still_validates_after_rearming() {
    use crate::consensus::destination::fast::FastKeyRotation;
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let old = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &l.attestation(&world));
    assert!(l.check(&old, &parent).is_ok());
    // Re-armed from HEIGHT + 5 with a new pair of keys.
    let (relay2, relay2_pk) = test_key("relay-2");
    let (_, cold2_pk) = test_key("cold-2");
    let rotations: &'static [FastKeyRotation] = Box::leak(Box::new([
        FastKeyRotation {
            height: HB,
            release_key: l.rules.base_return.fast.release_key,
            revoke_key: l.rules.base_return.fast.revoke_key,
        },
        FastKeyRotation {
            height: HEIGHT + 5,
            release_key: Some(relay2_pk),
            revoke_key: Some(cold2_pk),
        },
    ]));
    let mut rearmed = l.rules;
    rearmed.base_return.fast.rotations = rotations;
    assert!(crate::consensus::destination::fast::fast_rotations_are_valid(
        rotations,
        Some(HB),
        l.rules.base_return.fast.release_key,
        l.rules.base_return.fast.revoke_key,
    ));
    let check = |b: &Block, s: &DestinationState| validate_block_destination(b, s, &rearmed, &l.keys);
    let effect = check(&old, &parent).expect("the history replays under the table");
    let after = applied(&parent, &effect);
    // From HEIGHT + 5: the new key signs; the former one no longer does.
    let tip = (HEIGHT + 1..HEIGHT + 5).fold(after.clone(), |s, h| {
        applied(&s, &check(&block_with(h, vec![], vec![]), &s).expect("empty"))
    });
    let r9 = release(9, BOB, 2 * JTM);
    let w9 = proposed_world(&r9, PROPOSED);
    let by_old = fast_block(HEIGHT + 5, &r9, BOB, &l.c0, &w9, &l.attestation(&w9));
    assert_eq!(check(&by_old, &tip), Err(DestinationBlockError::FastBadSignature));
    let statement = l.statement(&w9);
    let by_new = fast_block(HEIGHT + 5, &r9, BOB, &l.c0, &w9, &attest(&relay2, statement));
    assert!(check(&by_new, &tip).is_ok());
    // The contradiction of the release of HEIGHT closes the key that signed
    // it, not the one in force now.
    let record = after.fast.records[&3];
    let truth = release(3, BOB, 7 * JTM);
    let final_world = base_world(&truth, VALID, TIMES);
    let entry = ContradictionEntry {
        n: 3,
        owner: record.owner,
        amount: record.amount,
        l2_block: record.l2_block,
        height: record.height,
        key: l.rules.base_return.fast.release_key,
    };
    let b = contradiction_block(
        HEIGHT + 5,
        &l,
        &final_world,
        &[(3, final_world.storage_proof.clone())],
        &[entry],
        &[],
    );
    let effect = check(&b, &tip).expect("the contradiction");
    assert_eq!(effect.fast.contradicted, vec![entry]);
    let fused = applied(&tip, &effect);
    assert!(fused.fast.is_closed(&l.relay_key()));
    assert!(!fused.fast.is_closed(&relay2_pk));
    let next = fast_block(
        HEIGHT + 6,
        &r9,
        BOB,
        &l.c0,
        &w9,
        &attest(&relay2, statement),
    );
    assert!(check(&next, &fused).is_ok(), "the new key is open");
    // A contradiction naming the new key is not this record's.
    let wrong = ContradictionEntry {
        key: Some(relay2_pk),
        ..entry
    };
    let b = contradiction_block(
        HEIGHT + 5,
        &l,
        &final_world,
        &[(3, final_world.storage_proof.clone())],
        &[wrong],
        &[],
    );
    assert_eq!(check(&b, &tip), Err(DestinationBlockError::FastObjectsDoNotMatchMarkers));
    // Base's pins: other pins from HEIGHT + 5 on. The block of HEIGHT keeps
    // the pins of its time; at HEIGHT + 5 the old contracts are refused.
    let mut repinned = l.rules;
    let other = BaseParams {
        system_config_impl: [0x77; 20],
        ..l.rules.base_return.base
    };
    repinned.base_return.base.rotations = Box::leak(Box::new([(HEIGHT + 5, other)]));
    assert!(validate_block_destination(&old, &parent, &repinned, &l.keys).is_ok());
    let by_old_pins = fast_block(HEIGHT + 5, &r9, BOB, &l.c0, &w9, &l.attestation(&w9));
    assert!(matches!(
        validate_block_destination(&by_old_pins, &tip, &repinned, &l.keys),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::UnknownImplementation(_)
        )))
    ));
    // Without a table, the rules a block is judged by are the build's.
    assert_eq!(l.rules.effective_at(HEIGHT + 5).base_return.fast, l.rules.base_return.fast);
    assert_eq!(l.rules.effective_at(HEIGHT + 5).base_return.base, l.rules.base_return.base);
}


// ---------------------------------------------------------------------------
// BRIDGE2 (D208): the fast lane across the switch to a second bridge
// ---------------------------------------------------------------------------

/// From the second bridge's height on, a fast release names the second bridge
/// (its statement), never the first; below it, the first.
#[test]
fn bridge2_a_fast_release_names_the_bridge_of_its_blocks_height() {
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let r = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
    let world = base_world_on(&second_bridge(), &r, PROPOSED, PROPOSED_TIMES);
    let naming = |bridge: [u8; 20]| {
        attest(
            &l.relay,
            FastStatement {
                bridge,
                ..l.statement(&world)
            },
        )
    };
    let from = switched(l.rules, HEIGHT);
    let check = |att: &FastAttestation| {
        let b = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, att);
        validate_block_destination(&b, &parent, &from, &l.keys)
    };
    assert_eq!(
        check(&naming(prototype_bridge().address)).map(|_| ()),
        Err(DestinationBlockError::FastStatementMismatch)
    );
    let effect = check(&naming(second_bridge().address)).expect("under the second bridge");
    assert_eq!(effect.fast.created[0].0, SECOND_FIRST_BURN);
}

/// A fast release the first bridge paid is never contradicted under the
/// second one: Base's word there (here another burn's; an absence for the real
/// contract, whose indices start above) says nothing of that burn. The relay
/// key is not closed, the record expires at its horizon as before; the same
/// rule for the mempool (`verify_fast_contradiction`). A fast release the
/// second bridge paid is contradicted under it as ever.
#[test]
fn bridge2_a_fast_release_of_the_first_bridge_is_never_contradicted_under_the_second() {
    let l = lane();
    // n = 3 paid fast at HEIGHT under the first bridge.
    let (parent, record) = after_fast_release(&l);
    let from = switched(l.rules, HEIGHT + 1);
    let other = release(3, BOB, 7 * JTM);
    let world = base_world_on(&second_bridge(), &other, VALID, TIMES);
    let entry = entry_for(&l, 3, &record);
    let b = contradiction_block(
        HEIGHT + 1,
        &l,
        &world,
        &[(3, world.storage_proof.clone())],
        &[entry],
        &[],
    );
    assert_eq!(
        validate_block_destination(&b, &parent, &from, &l.keys).map(|_| ()),
        Err(DestinationBlockError::FastRecordOfAnotherBridge { n: 3 })
    );
    let objects = BaseReleaseObjects {
        finality: &finality_update(&l.c0, P0, world.l1_root).encode_payload(),
        game_proof: &crate::consensus::destination::base_read::encode_game_proof(&world.game),
        output_preimage: &crate::consensus::destination::base_read::encode_output_root_preimage(
            &world.preimage,
        ),
        account_proof: &world.account,
    };
    let payload = FastContradiction {
        n: 3,
        storage_proof: world.storage_proof.clone(),
    }
    .encode_payload();
    assert_eq!(
        verify_fast_contradiction(
            &objects,
            &payload,
            entry.marker(),
            &known(&l.c0),
            &from.effective_at(HEIGHT + 1),
            &parent.fast,
            &l.keys,
            &l.keys,
        ),
        Err(DestinationBlockError::FastRecordOfAnotherBridge { n: 3 })
    );
    assert!(!parent.fast.is_closed(&l.relay_key()));
    // Below the switch the same contradiction under the first bridge stands.
    let first_world = base_world(&other, VALID, TIMES);
    let below = contradiction_block(
        HEIGHT + 1,
        &l,
        &first_world,
        &[(3, first_world.storage_proof.clone())],
        &[entry],
        &[],
    );
    assert!(validate_block_destination(&below, &parent, &switched(l.rules, HEIGHT + 2), &l.keys).is_ok());
    // A fast release of the second bridge, contradicted under it.
    let start = state_at(HEIGHT - 1, known(&l.c0));
    let paid = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
    let proposed = base_world_on(&second_bridge(), &paid, PROPOSED, PROPOSED_TIMES);
    let att = attest(
        &l.relay,
        FastStatement {
            bridge: second_bridge().address,
            ..l.statement(&proposed)
        },
    );
    let on = switched(l.rules, HEIGHT);
    let fast = fast_block(HEIGHT, &paid, ALICE, &l.c0, &proposed, &att);
    let effect = validate_block_destination(&fast, &start, &on, &l.keys).expect("fast, second bridge");
    let after = applied(&start, &effect);
    let record2 = effect.fast.created[0].1;
    let truth = release(SECOND_FIRST_BURN, BOB, 7 * JTM);
    let truth_world = base_world_on(&second_bridge(), &truth, VALID, TIMES);
    let entry2 = entry_for(&l, SECOND_FIRST_BURN, &record2);
    let contradicted = contradiction_block(
        HEIGHT + 1,
        &l,
        &truth_world,
        &[(SECOND_FIRST_BURN, truth_world.storage_proof.clone())],
        &[entry2],
        &[],
    );
    let effect = validate_block_destination(&contradicted, &after, &on, &l.keys)
        .expect("contradicted under its own bridge");
    assert_eq!(effect.fast.contradicted, vec![entry2]);
    assert!(applied(&after, &effect).fast.is_closed(&l.relay_key()));
}

// ---------------------------------------------------------------------------
// v1.7.2 R: the fast lane learns a game implementation once
// ---------------------------------------------------------------------------

use crate::consensus::destination::base_read::tests::{
    sepolia_new_code, synthetic_game_code, synthetic_game_of, SEPOLIA_NEW_IMPL,
};
use crate::consensus::destination::base_read::{
    encode_game_code, GameCodeProof, BASE_SEPOLIA_GAME_CODE_TEMPLATE, BASE_SEPOLIA_V1_7_0,
};
use crate::consensus::destination::fast::{game_code_marker, MAX_LEARNED_GAME_IMPLS};
use super::base_return_tests::drop_kind;

/// v1.7.2's height in these tests: above the return over Base (`HB`).
const J2: u64 = HEIGHT - 3;

const LEARNING_ROTATION: [(u64, BaseParams); 1] = [(
    J2,
    BaseParams {
        anchored: true,
        game_code_template: Some(BASE_SEPOLIA_GAME_CODE_TEMPLATE),
        ..BASE_SEPOLIA_V1_7_0
    },
)];

/// The fast lane's rules, v1.7.2 armed at `J2` (Base Sepolia's pins: the
/// synthetic L1 holds its contracts).
fn learning_lane() -> Lane {
    let mut l = lane();
    l.rules.base_return.base = BaseParams {
        rotations: &LEARNING_ROTATION,
        ..BASE_SEPOLIA_V1_7_0
    };
    l
}

/// Base Sepolia's current implementation, its real code, under a synthetic
/// L1 where the factory names `current`.
fn learning_proof(code: &[u8], current: [u8; 20]) -> (Root, GameCodeProof) {
    synthetic_game_code(&BASE_SEPOLIA_V1_7_0, SEPOLIA_NEW_IMPL, code, current)
}

/// A block at `height` teaching `proof` (under the L1 root `root`): its
/// marker's group, the finality update and the object.
fn learning_block(height: u64, l: &Lane, root: Root, proof: &GameCodeProof) -> Block {
    block_with(
        height,
        vec![marker_group(800, game_code_marker(&proof.implementation))],
        vec![
            object(
                DestinationObjectKind::FinalityUpdate,
                finality_update(&l.c0, P0, root).encode_payload(),
            ),
            object(DestinationObjectKind::BaseGameCode, encode_game_code(proof)),
        ],
    )
}

/// The branch after learning `0xbd53…ea19` at `HEIGHT`.
fn after_learning(l: &Lane) -> DestinationState {
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    let effect = l
        .check(&learning_block(HEIGHT, l, root, &proof), &parent)
        .expect("learned");
    applied(&parent, &effect)
}

#[test]
fn r_a_block_at_v1_7_2_teaches_the_factorys_new_implementation() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    let b = learning_block(HEIGHT, &l, root, &proof);
    let effect = l.check(&b, &parent).expect("learned");
    assert_eq!(effect.fast.learned, Some(SEPOLIA_NEW_IMPL));
    let after = applied(&parent, &effect);
    assert_eq!(after.fast.learned_game_impls, vec![SEPOLIA_NEW_IMPL]);
    // Exactly at the height too.
    let parent = state_at(J2 - 1, known(&l.c0));
    assert!(l.check(&learning_block(J2, &l, root, &proof), &parent).is_ok());
}

/// v1.7.2 R (security review): a learning block reads Base under a recent L1
/// block, as every other Base read (FIXEXT E-1): an old finalized root would
/// teach an implementation Base already left.
#[test]
fn r_a_learning_block_reads_base_under_an_l1_block_at_most_six_hours_old() {
    use super::base_return_tests::L1_TIME;
    use crate::consensus::params::BASE_READ_MAX_AGE_SECONDS;
    let mut l = learning_lane();
    l.rules.base_return.fixext_height = Some(J2);
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    let at = |timestamp: u64| {
        let mut b = learning_block(HEIGHT, &learning_lane(), root, &proof);
        b.header.timestamp = timestamp;
        b
    };
    for timestamp in [L1_TIME + BASE_READ_MAX_AGE_SECONDS, L1_TIME, L1_TIME - 600] {
        assert!(l.check(&at(timestamp), &parent).is_ok(), "{timestamp}");
    }
    let stale = L1_TIME + BASE_READ_MAX_AGE_SECONDS + 1;
    assert_eq!(
        l.check(&at(stale), &parent),
        Err(DestinationBlockError::BaseReadTooOld {
            l1_time: L1_TIME,
            block_time: stale,
        })
    );
    // FIXEXT not armed at the height: as before.
    l.rules.base_return.fixext_height = Some(HEIGHT + 1);
    assert!(l.check(&at(stale), &parent).is_ok());
}

#[test]
fn r_nothing_is_learned_below_v1_7_2() {
    let l = learning_lane();
    let parent = state_at(J2 - 2, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    assert_eq!(
        l.check(&learning_block(J2 - 1, &l, root, &proof), &parent),
        Err(DestinationBlockError::GameCodeBeforeActivation)
    );
    // Nor under v1.7.1's rules at any height (the build's pins as today).
    let l = lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    assert_eq!(
        l.check(&learning_block(HEIGHT, &l, root, &proof), &parent),
        Err(DestinationBlockError::GameCodeBeforeActivation)
    );
    // Below it, the marker is an ordinary owner (a payment to it with value
    // is valid); from it on, it carries no value.
    let marker = game_code_marker(&SEPOLIA_NEW_IMPL);
    let l = learning_lane();
    let plain = |h| block_with(h, vec![logical(300, PAYER, &[(marker, 7)], FEE)], vec![]);
    assert!(l.check(&plain(J2 - 1), &state_at(J2 - 2, known(&l.c0))).is_ok());
    assert_eq!(
        l.check(&plain(J2), &state_at(J2 - 1, known(&l.c0))),
        Err(DestinationBlockError::GameCodeMarkerCarriesValue)
    );
}

#[test]
fn r_a_code_differing_outside_the_seven_sites_is_not_learned() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let mut code = sepolia_new_code();
    code[2091] ^= 1; // the registry immutable
    let (root, proof) = learning_proof(&code, SEPOLIA_NEW_IMPL);
    assert_eq!(
        l.check(&learning_block(HEIGHT, &l, root, &proof), &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::NotTheTemplate
        )))
    );
}

#[test]
fn r_only_the_factorys_current_implementation_is_learned() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), [0x77; 20]);
    assert_eq!(
        l.check(&learning_block(HEIGHT, &l, root, &proof), &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::NotTheCurrentImplementation
        )))
    );
}

#[test]
fn r_an_implementation_is_learned_once_and_the_pinned_one_never() {
    let l = learning_lane();
    let after = after_learning(&l);
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    assert_eq!(
        l.check(&learning_block(HEIGHT + 1, &l, root, &proof), &after),
        Err(DestinationBlockError::GameCodeAlreadyKnown)
    );
    // The pinned implementation, factory's current or not, is known already.
    let pinned = BASE_SEPOLIA_V1_7_0.game_impls[0];
    let code = std::fs::read(format!(
        "{}/src/consensus/destination/testdata/game_impl_sep_4234216f.bin",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let (root, proof) = synthetic_game_code(&BASE_SEPOLIA_V1_7_0, pinned, &code, pinned);
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    assert_eq!(
        l.check(&learning_block(HEIGHT, &l, root, &proof), &parent),
        Err(DestinationBlockError::GameCodeAlreadyKnown)
    );
}

#[test]
fn r_the_learned_set_is_bounded() {
    let l = learning_lane();
    let mut parent = state_at(HEIGHT - 1, known(&l.c0));
    parent.fast.learned_game_impls = (0..MAX_LEARNED_GAME_IMPLS as u8).map(|i| [i; 20]).collect();
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    assert_eq!(
        l.check(&learning_block(HEIGHT, &l, root, &proof), &parent),
        Err(DestinationBlockError::TooManyLearnedGameImpls)
    );
    parent.fast.learned_game_impls.pop();
    assert!(l.check(&learning_block(HEIGHT, &l, root, &proof), &parent).is_ok());
}

#[test]
fn r_the_object_opens_exactly_one_marker_and_rides_alone() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let (root, proof) = learning_proof(&sepolia_new_code(), SEPOLIA_NEW_IMPL);
    let b = learning_block(HEIGHT, &l, root, &proof);
    // Stripped by a relay: the marker stays unopened.
    let stripped = drop_kind(&b, DestinationObjectKind::BaseGameCode);
    assert_eq!(
        l.check(&stripped, &parent),
        Err(DestinationBlockError::GameCodeObjectsDoNotMatchMarkers)
    );
    // An object without its marker, or the marker of another implementation.
    let mut unmarked = b.clone();
    unmarked.transactions = block_at(HEIGHT, vec![], &[]).transactions;
    assert_eq!(
        l.check(&unmarked, &parent),
        Err(DestinationBlockError::GameCodeObjectsDoNotMatchMarkers)
    );
    let mut other = learning_block(HEIGHT, &l, root, &proof);
    other.transactions = block_with(
        HEIGHT,
        vec![marker_group(800, game_code_marker(&[0x77; 20]))],
        vec![],
    )
    .transactions;
    assert_eq!(
        l.check(&other, &parent),
        Err(DestinationBlockError::GameCodeObjectsDoNotMatchMarkers)
    );
    // Without its finality update.
    assert_eq!(
        l.check(&drop_kind(&b, DestinationObjectKind::FinalityUpdate), &parent),
        Err(DestinationBlockError::FinalityMissing)
    );
    // With a release (the section's budget: ≈ 42 KB of code and proofs
    // beside a release's ≈ 30 KB do not fit 48 KiB).
    let r = release(3, ALICE, 5 * JTM);
    let world = proposed_world(&r, PROPOSED);
    let mut with_release = fast_block(HEIGHT, &r, ALICE, &l.c0, &world, &l.attestation(&world));
    with_release
        .transactions
        .extend(marker_group(800, game_code_marker(&SEPOLIA_NEW_IMPL)));
    with_release.destination.as_mut().unwrap().objects.push(object(
        DestinationObjectKind::BaseGameCode,
        encode_game_code(&proof),
    ));
    assert_eq!(
        l.check(&with_release, &parent),
        Err(DestinationBlockError::GameCodeNotAlone)
    );
}

#[test]
fn r_a_reorg_forgets_what_its_blocks_taught() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let after = after_learning(&l);
    assert_eq!(after.undo.last().map(|u| u.fast.learned), Some(true));
    let back = after.clone().truncate_above(HEIGHT - 1).unwrap().unwrap();
    assert!(back.fast.learned_game_impls.is_empty());
    assert_eq!(back.encode(), parent.encode());
}

#[test]
fn r_the_learned_set_is_state_version_5_and_old_versions_still_decode() {
    let l = learning_lane();
    let parent = state_at(HEIGHT - 1, known(&l.c0));
    let after = after_learning(&l);
    let bytes = after.encode();
    assert_eq!(bytes[0], DESTINATION_STATE_VERSION_LEARNED);
    assert_eq!(DestinationState::decode(&bytes), Ok(after.clone()));
    // A state that learned nothing keeps its bytes of before (version 1 here,
    // 3 with the fast lane).
    assert_eq!(parent.encode()[0], DESTINATION_STATE_VERSION);
    assert_eq!(DestinationState::decode(&parent.encode()), Ok(parent.clone()));
    let (fast, _) = after_fast_release(&lane());
    assert_eq!(fast.encode()[0], DESTINATION_STATE_VERSION_FAST);
    assert_eq!(DestinationState::decode(&fast.encode()), Ok(fast.clone()));
    // Past the undo, the learned set alone still makes it version 5.
    let mut kept = after.clone();
    kept.undo.clear();
    assert_eq!(kept.encode()[0], DESTINATION_STATE_VERSION_LEARNED);
    assert_eq!(DestinationState::decode(&kept.encode()), Ok(kept.clone()));
    // Canonical: a version 5 that learned nothing, a duplicate, too many.
    let mut empty = after.clone();
    empty.fast.learned_game_impls.clear();
    empty.undo.clear();
    let mut bytes = kept.encode();
    let tail = bytes.len() - 1 - 20;
    bytes.truncate(tail);
    bytes.push(0);
    assert_eq!(empty.encode()[0], DESTINATION_STATE_VERSION);
    assert_eq!(DestinationState::decode(&bytes), Err(DestinationStateError::Malformed));
    let mut twice = kept.clone();
    twice.fast.learned_game_impls.push(SEPOLIA_NEW_IMPL);
    assert_eq!(
        DestinationState::decode(&twice.encode()),
        Err(DestinationStateError::Malformed)
    );
    let mut many = kept.clone();
    many.fast.learned_game_impls = (0..=MAX_LEARNED_GAME_IMPLS as u8).map(|i| [i; 20]).collect();
    assert_eq!(
        DestinationState::decode(&many.encode()),
        Err(DestinationStateError::Malformed)
    );
}

#[test]
fn r_the_fast_lane_at_v1_7_2_pays_under_a_game_of_a_learned_implementation_only() {
    let l = learning_lane();
    let r = release(3, ALICE, 5 * JTM);
    // A game proposed by the new implementation.
    let bridge = prototype_bridge();
    let l2 = crate::consensus::destination::tests::synthetic_bridge_with_genesis(
        &bridge,
        r.n,
        crate::consensus::destination::l1_read::withdrawal_commitment(&r.owner.0, r.amount),
        Some(bridge.genesis_id),
    );
    let preimage = crate::consensus::destination::base_read::OutputRootPreimage {
        version: [0u8; 32],
        state_root: l2.state_root,
        message_passer_storage_root: [0x4d; 32],
        block_hash: [0xb1; 32],
    };
    let (l1_root, game) = synthetic_game_of(
        PROPOSED,
        Some(crate::consensus::destination::base_read::output_root(&preimage)),
        PROPOSED_TIMES,
        SEPOLIA_NEW_IMPL,
    );
    let world = BaseWorld {
        l1_root,
        game,
        preimage,
        account: l2.account_payload(),
        storage_proof: l2.storage_proof,
    };
    let statement = FastStatement {
        game: world.game.game,
        ..l.statement(&base_world(&r, PROPOSED, PROPOSED_TIMES))
    };
    let att = attest(&l.relay, statement);
    let b = fast_block(HEIGHT + 1, &r, ALICE, &l.c0, &world, &att);
    // Unlearned: refused as today.
    let mut unlearned = state_at(HEIGHT, known(&l.c0));
    unlearned.fast.learned_game_impls.clear();
    assert_eq!(
        l.check(&b, &unlearned),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::UnknownGameCode
        )))
    );
    // Learned on the branch: paid.
    let learned = after_learning(&l);
    let effect = l.check(&b, &learned).expect("the fast lane pays");
    assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
    // The pinned implementation's games still pay.
    let pinned = proposed_world(&r, PROPOSED);
    let b = fast_block(HEIGHT + 1, &r, ALICE, &l.c0, &pinned, &l.attestation(&pinned));
    assert!(l.check(&b, &learned).is_ok());
}

#[test]
fn r_a_snapshot_rebuilds_the_learned_set_from_its_markers() {
    let l = learning_lane();
    let rules = l.rules;
    let tip = HEIGHT + 20;
    let at = |h: u64| h * 10 - 3;
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: Vec::new(),
        fast: Some(FastSnapshot::default()),
    };
    let second = [0x42; 20];
    let slots = vec![
        // Below v1.7.2: an ordinary owner.
        (game_code_marker(&[0x11; 20]), at(J2 - 1)),
        (game_code_marker(&SEPOLIA_NEW_IMPL), at(HEIGHT)),
        (game_code_marker(&second), at(HEIGHT + 4)),
    ];
    let state = install(&rules, &file, tip, &slots).expect("installed");
    assert_eq!(state.fast.learned_game_impls, vec![SEPOLIA_NEW_IMPL, second]);
    // In creation order, whatever the order seen.
    let mut shuffled = slots.clone();
    shuffled.reverse();
    let state = install(&rules, &file, tip, &shuffled).expect("installed");
    assert_eq!(state.fast.learned_game_impls, vec![SEPOLIA_NEW_IMPL, second]);
    // A marker no valid block makes (a tail not zero) is refused.
    let mut bad = game_code_marker(&second);
    bad.0[31] = 1;
    let lying = vec![(bad, at(HEIGHT + 5))];
    assert!(matches!(
        install(&rules, &file, tip, &lying),
        Err(SnapshotDestinationError::Mismatch { .. })
    ));
}

#[test]
fn r_the_game_code_object_is_unknown_to_a_build_that_does_not_learn() {
    let mut wire = Vec::new();
    encode_destination_section(
        &DestinationSection {
            objects: vec![object(DestinationObjectKind::BaseGameCode, vec![1, 2, 3])],
        },
        &mut wire,
    );
    assert_eq!(wire[2], 10);
    // This build's own rules: unknown while its v1.7.2 is dormant; a build
    // that arms it decodes the object at every height (the block rule, not
    // the wire, refuses it below the height: `r_nothing_is_learned_below_v1_7_2`).
    let decoded = decode_destination_section(&mut wire.as_slice());
    if crate::consensus::params::V1_7_2_ACTIVATION_HEIGHT.is_none() {
        assert_eq!(decoded, Err(WireError::BadMarker));
    } else {
        assert!(decoded.is_ok());
    }
    // The return over Base armed but not v1.7.2: still unknown.
    {
        let _armed = test_rules::install(lane().rules);
        assert_eq!(
            decode_destination_section(&mut wire.as_slice()),
            Err(WireError::BadMarker)
        );
    }
    let _armed = test_rules::install(learning_lane().rules);
    assert!(decode_destination_section(&mut wire.as_slice()).is_ok());
}

#[test]
fn r_the_marker_is_locked_from_v1_7_2_on() {
    use crate::consensus::destination::fast::is_game_code_locked_address_at;
    let marker = game_code_marker(&SEPOLIA_NEW_IMPL);
    assert!(!is_game_code_locked_address_at(&marker, u64::MAX, None));
    assert!(!is_game_code_locked_address_at(&marker, J2 - 1, Some(J2)));
    assert!(is_game_code_locked_address_at(&marker, J2, Some(J2)));
    assert!(!is_game_code_locked_address_at(&ALICE, J2, Some(J2)));
}

/// v1.7.2, the counterpart of `a_contradiction_fuses_the_lane_and_the_real_burner_is_paid`
/// from its height on: the slow block reads Base's final state under the
/// registry's anchor (the anchored proof); a game's own proof no longer
/// carries a contradiction.
#[test]
fn r_from_v1_7_2_a_contradiction_reads_bases_final_state_under_the_anchor() {
    use super::base_return_tests::anchored_world;
    let l = learning_lane();
    let (parent, record) = after_fast_release(&l);
    let truth = release(3, BOB, 7 * JTM);
    let entry = entry_for(&l, 3, &record);
    let block = |world: &BaseWorld| {
        contradiction_block(
            HEIGHT + 1,
            &l,
            world,
            &[(3, world.storage_proof.clone())],
            &[entry],
            &[(truth.clone(), BOB)],
        )
    };
    assert_eq!(
        l.check(&block(&base_world(&truth, VALID, TIMES)), &parent),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::ProofShape
        )))
    );
    let anchored = anchored_world(&BASE_SEPOLIA_V1_7_0, &truth, VALID, TIMES);
    let effect = l
        .check(&block(&anchored), &parent)
        .expect("contradicted under the anchor, and BOB paid");
    assert_eq!(effect.fast.contradicted, vec![entry]);
    assert_eq!(effect.fast.consumed, vec![3]);
    assert_eq!(effect.vault.releases, vec![(3, BOB, 7 * JTM)]);
    assert!(applied(&parent, &effect).fast.is_closed(&l.relay_key()));
}

// ---------------------------------------------------------------------------
// v1.7.4: two bridges from R on — the slow lane the new bridge's only, the
// fast lane and its contradictions the old bridge's too, below the new first
// burn and below N_G (the snapshot minter's snapshotBurnIndex, 0: no snapshot)
// ---------------------------------------------------------------------------

mod two_bridges {
    use super::*;
    use crate::consensus::destination::base_read::tests::synthetic_game_at;
    use crate::consensus::destination::base_read::{output_root, OutputRootPreimage};
    use crate::consensus::destination::l1_read::withdrawal_commitment;
    use crate::consensus::destination::tests::synthetic_bridge_and_minter;
    use crate::consensus::vault::VAULT_OUTSTANDING_CEIL_MICRO;

    const MINTER: [u8; 20] = [0x5d; 20];
    /// R in these tests.
    const R: u64 = HEIGHT + 100;

    /// The lane's rules with the new bridge from R on; `keep`: the old one keeps its fast lane.
    fn rules(l: &Lane, keep: bool) -> DestinationRules {
        let table: &'static [BridgeRotation] = Box::leak(Box::new([BridgeRotation {
            height: R,
            bridge: second_bridge(),
            first_burn: SECOND_FIRST_BURN,
            outstanding_ceil: Some(VAULT_OUTSTANDING_CEIL_MICRO),
            snapshot_minter: keep.then_some(MINTER),
        }]));
        DestinationRules {
            base_return: BaseReturnRules {
                bridge: Some(prototype_bridge()),
                bridge_rotations: table,
                ..l.rules.base_return
            },
            ..l.rules
        }
    }

    /// Base holding the old bridge with `r`'s burn and the minter `minter` with N_G `n_g`.
    fn old_world(r: &VaultRelease, minter: &[u8; 20], n_g: Option<u64>, knobs: Knobs, times: (u64, u64, u64)) -> BaseWorld {
        let bridge = prototype_bridge();
        let (state_root, account, storage_proof) = synthetic_bridge_and_minter(
            &bridge,
            r.n,
            withdrawal_commitment(&r.owner.0, r.amount),
            bridge.genesis_id,
            minter,
            n_g,
        );
        let preimage = OutputRootPreimage {
            version: [0u8; 32],
            state_root,
            message_passer_storage_root: [0x4d; 32],
            block_hash: [0xb1; 32],
        };
        let (l1_root, game) = synthetic_game_at(knobs, Some(output_root(&preimage)), times);
        BaseWorld { l1_root, game, preimage, account, storage_proof }
    }

    fn att(l: &Lane, world: &BaseWorld, bridge: &L1BridgeParams) -> FastAttestation {
        let mut statement = l.statement(world);
        statement.bridge = bridge.address;
        attest(&l.relay, statement)
    }

    fn check(rules: &DestinationRules, l: &Lane, b: &Block, parent: &DestinationState) -> Result<DestinationEffect, DestinationBlockError> {
        validate_block_destination(b, parent, rules, &l.keys)
    }

    /// An old burn paid by the fast lane at `height` (N_G `n_g`).
    fn old_fast(l: &Lane, height: u64, n: u64, n_g: Option<u64>) -> Block {
        let r = release(n, ALICE, 5 * JTM);
        let world = old_world(&r, &MINTER, n_g, PROPOSED, PROPOSED_TIMES);
        fast_block(height, &r, ALICE, &l.c0, &world, &att(l, &world, &prototype_bridge()))
    }

    // ----- the fast lane, the old bridge, after R

    /// Security review F1 (17/12, replaces the lead's precision 1): after R, before the snapshot (N_G = 0), no old
    /// burn is paid by the fast lane — the old bridge's pause ends by itself (96 h at most), and a counterfeit old
    /// wJTM minted after it would be paid twice. An honest burn waits for the snapshot (n < N_G then): latency only.
    #[test]
    fn after_r_before_the_snapshot_no_old_burn_is_paid_by_the_fast_lane() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        assert_eq!(check(&rules, &l, &old_fast(&l, R, 3, None), &parent), Err(DestinationBlockError::BeforeTheSnapshot { n: 3 }), "no minter word");
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R + 50, 3, Some(0)), &state_at(R + 49, known(&l.c0))),
            Err(DestinationBlockError::BeforeTheSnapshot { n: 3 }),
            "a zero word: no snapshot"
        );
        // once taken, the same burn (below N_G) is paid
        assert!(check(&rules, &l, &old_fast(&l, R + 50, 3, Some(4)), &state_at(R + 49, known(&l.c0))).is_ok());
    }

    #[test]
    fn after_r_after_the_snapshot_an_old_burn_below_n_g_is_paid() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        assert!(check(&rules, &l, &old_fast(&l, R, 3, Some(4)), &parent).is_ok());
        assert!(check(&rules, &l, &old_fast(&l, R, SECOND_FIRST_BURN - 1, Some(SECOND_FIRST_BURN)), &parent).is_ok());
    }

    /// The double withdrawal the snapshot closes: a burn at or above N_G holds the new wJTM already.
    #[test]
    fn after_r_an_old_burn_at_or_above_n_g_is_refused() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        for (n, n_g) in [(3, 3), (4, 3), (999, 3)] {
            assert_eq!(
                check(&rules, &l, &old_fast(&l, R, n, Some(n_g)), &parent),
                Err(DestinationBlockError::AtOrAboveTheSnapshot { n, snapshot: n_g }),
                "n {n} N_G {n_g}"
            );
        }
    }

    #[test]
    fn after_r_the_old_lane_pays_no_index_of_the_new_bridge() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R, SECOND_FIRST_BURN, None), &parent),
            Err(DestinationBlockError::NotThePreviousBridgesIndex { n: SECOND_FIRST_BURN })
        );
    }

    #[test]
    fn after_r_the_old_lane_needs_the_minters_proof() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        // the old bridge's account alone (two lists): malformed
        let r = release(3, ALICE, 5 * JTM);
        let plain = base_world(&r, PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R, &r, ALICE, &l.c0, &plain, &att(&l, &plain, &prototype_bridge()));
        assert_eq!(
            check(&rules, &l, &b, &parent),
            Err(DestinationBlockError::MalformedObject { kind: DestinationObjectKind::BridgeAccountProof })
        );
        // another minter's account: not the pinned one
        let other = old_world(&r, &[0x6e; 20], Some(9), PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R, &r, ALICE, &l.c0, &other, &att(&l, &other, &prototype_bridge()));
        assert!(matches!(check(&rules, &l, &b, &parent), Err(DestinationBlockError::SnapshotMinter(_))));
    }

    // ----- the fast lane, the new bridge; before R

    #[test]
    fn after_r_the_new_bridge_pays_its_own_indices_only_and_needs_no_minter() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        let r = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
        let world = base_world_on(&second_bridge(), &r, PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R, &r, ALICE, &l.c0, &world, &att(&l, &world, &second_bridge()));
        assert!(check(&rules, &l, &b, &parent).is_ok());
        let r = release(3, ALICE, 5 * JTM);
        let world = base_world_on(&second_bridge(), &r, PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R, &r, ALICE, &l.c0, &world, &att(&l, &world, &second_bridge()));
        assert_eq!(check(&rules, &l, &b, &parent), Err(DestinationBlockError::BelowTheBridgesFirstBurn { n: 3 }));
    }

    #[test]
    fn before_r_nothing_changes() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 2, known(&l.c0));
        let r = release(3, ALICE, 5 * JTM);
        let world = base_world(&r, PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R - 1, &r, ALICE, &l.c0, &world, &att(&l, &world, &prototype_bridge()));
        assert!(check(&rules, &l, &b, &parent).is_ok(), "the old bridge, the plain proof");
        // the minter's proof is no proof of the old bridge before R
        assert!(check(&rules, &l, &old_fast(&l, R - 1, 3, None), &parent).is_err());
        let world = base_world_on(&second_bridge(), &r, PROPOSED, PROPOSED_TIMES);
        let b = fast_block(R - 1, &r, ALICE, &l.c0, &world, &att(&l, &world, &second_bridge()));
        assert_eq!(check(&rules, &l, &b, &parent), Err(DestinationBlockError::FastStatementMismatch));
        let (with, without) = (rules.effective_at(R - 1), without_minter(&l).effective_at(R - 1));
        assert_eq!((with.bridge, with.first_burn()), (without.bridge, without.first_burn()), "the same bridge below R");
        assert_eq!(with.previous_fast_lane(), None);
    }

    fn without_minter(l: &Lane) -> DestinationRules {
        rules(l, false)
    }

    /// BRIDGE2's rotation (no minter): the old bridge's fast lane closes at R, as before.
    #[test]
    fn a_rotation_without_a_minter_abandons_the_old_fast_lane() {
        let l = lane();
        let rules = rules(&l, false);
        let parent = state_at(R - 1, known(&l.c0));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R, 3, None), &parent),
            Err(DestinationBlockError::FastStatementMismatch)
        );
    }

    // ----- the slow lane

    #[test]
    fn after_r_the_slow_lane_is_the_new_bridges_only() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        let r = release(3, ALICE, 5 * JTM);
        let old = base_world(&r, VALID, TIMES);
        let b = base_release_block(R, &r, ALICE, &l.c0, &old);
        assert_eq!(check(&rules, &l, &b, &parent), Err(DestinationBlockError::BelowTheBridgesFirstBurn { n: 3 }));
        let r = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
        let new = base_world_on(&second_bridge(), &r, VALID, TIMES);
        assert!(check(&rules, &l, &base_release_block(R, &r, ALICE, &l.c0, &new), &parent).is_ok());
        // below R the old bridge's slow lane pays
        let r = release(3, ALICE, 5 * JTM);
        let parent = state_at(R - 2, known(&l.c0));
        assert!(check(&rules, &l, &base_release_block(R - 1, &r, ALICE, &l.c0, &old), &parent).is_ok());
    }

    // ----- one n, paid once, across R and the lanes (lead's precision 2)

    #[test]
    fn one_n_is_paid_once_across_r_and_the_lanes() {
        let l = lane();
        let rules = rules(&l, true);
        let r = release(3, ALICE, 5 * JTM);
        // slow before R, then fast after R
        let parent = state_at(R - 2, known(&l.c0));
        let slow = base_release_block(R - 1, &r, ALICE, &l.c0, &base_world(&r, VALID, TIMES));
        let after = applied(&parent, &check(&rules, &l, &slow, &parent).expect("slow before R"));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R, 3, None), &after),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 3 }))
        );
        // fast before R, then fast after R
        let world = base_world(&r, PROPOSED, PROPOSED_TIMES);
        let fast = fast_block(R - 1, &r, ALICE, &l.c0, &world, &att(&l, &world, &prototype_bridge()));
        let after = applied(&parent, &check(&rules, &l, &fast, &parent).expect("fast before R"));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R, 3, None), &after),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 3 }))
        );
        // fast after R, then again
        let parent = state_at(R - 1, known(&l.c0));
        let after = applied(&parent, &check(&rules, &l, &old_fast(&l, R, 3, Some(9)), &parent).expect("fast after R"));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R + 1, 3, Some(9)), &after),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 3 }))
        );
    }

    // ----- contradictions

    /// A slow block at `height` contradicting the record of 3 under `world` (no release), its marker paid.
    fn contradiction(l: &Lane, height: u64, world: &BaseWorld, record: &FastRecord, releases: &[(VaultRelease, Address)]) -> Block {
        contradiction_block(height, l, world, &[(3, world.storage_proof.clone())], &[entry_for(l, 3, record)], releases)
    }

    /// The truth under the old bridge's final state: withdrawals[3] is BOB's 7, not ALICE's 5.
    fn old_truth() -> BaseWorld {
        base_world(&release(3, BOB, 7 * JTM), VALID, TIMES)
    }

    #[test]
    fn after_r_an_old_fast_release_is_contradicted_under_the_old_bridge_only() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 1, known(&l.c0));
        let effect = check(&rules, &l, &old_fast(&l, R, 3, Some(9)), &parent).expect("fast after R");
        let record = effect.fast.created[0].1;
        let after = applied(&parent, &effect);
        let effect = check(&rules, &l, &contradiction(&l, R + 1, &old_truth(), &record, &[]), &after)
            .expect("contradicted under the old bridge");
        assert_eq!(effect.fast.contradicted.len(), 1);
        // under the new bridge's state: that bridge did not pay it
        let new_truth = base_world_on(&second_bridge(), &release(3, BOB, 7 * JTM), VALID, TIMES);
        assert!(check(&rules, &l, &contradiction(&l, R + 1, &new_truth, &record, &[]), &after).is_err());
        // with a release of the new bridge in the same block: one bridge account per block
        let r = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
        assert_eq!(
            check(&rules, &l, &contradiction(&l, R + 1, &old_truth(), &record, &[(r, ALICE)]), &after),
            Err(DestinationBlockError::SlowBlockMixesBridges)
        );
    }

    /// An old fast release paid before R stays contradictable after R (the bridge that paid it is kept).
    #[test]
    fn a_fast_release_paid_before_r_is_contradicted_after_r_under_the_old_bridge() {
        let l = lane();
        let rules = rules(&l, true);
        let parent = state_at(R - 2, known(&l.c0));
        let r = release(3, ALICE, 5 * JTM);
        let world = base_world(&r, PROPOSED, PROPOSED_TIMES);
        let fast = fast_block(R - 1, &r, ALICE, &l.c0, &world, &att(&l, &world, &prototype_bridge()));
        let effect = check(&rules, &l, &fast, &parent).expect("fast before R");
        let record = effect.fast.created[0].1;
        let after = applied(&parent, &effect);
        assert!(check(&rules, &l, &contradiction(&l, R, &old_truth(), &record, &[]), &after).is_ok());
        // BRIDGE2 without a minter: abandoned, never contradicted after R
        assert!(matches!(
            check(&without_minter(&l), &l, &contradiction(&l, R, &old_truth(), &record, &[]), &after),
            Err(DestinationBlockError::BridgeAccount(_) | DestinationBlockError::FastRecordOfAnotherBridge { n: 3 })
        ));
    }

    #[test]
    fn the_record_s_bridge_follows_its_n_and_its_height() {
        let l = lane();
        let rules = rules(&l, true);
        let (below, above) = (rules.effective_at(R - 1), rules.effective_at(R));
        let old = Some(prototype_bridge());
        let new = Some(second_bridge());
        for (h, n, on_old) in [(R - 1, 3, true), (R, 3, true), (R, SECOND_FIRST_BURN - 1, true), (R, SECOND_FIRST_BURN, false), (R + 9, 5_000, false)] {
            assert_eq!(above.fast_record_under(h, n, old), on_old, "{h} {n}");
            assert_eq!(above.fast_record_under(h, n, new), !on_old, "{h} {n}");
        }
        assert!(below.fast_record_under_this_bridge(R - 1, 3));
        assert_eq!(above.previous_fast_lane().map(|p| (p.bridge, p.minter, p.first_burn)), Some((prototype_bridge(), MINTER, SECOND_FIRST_BURN)));
        assert_eq!(below.previous_fast_lane(), None);
        assert_eq!(rules_without(&l).effective_at(R).previous_fast_lane(), None);
    }

    fn rules_without(l: &Lane) -> DestinationRules {
        rules(l, false)
    }

    // ----- the first rotation in production: a chain of blocks across R, a reorg through R, a restart
    // (lead's B1 reduced (a), 17/12)

    /// The bridge a block at `h` reads (in force) and the one its fast lane may still read (the previous), as
    /// addresses: the trace of the rotation.
    fn chosen(rules: &DestinationRules, h: u64) -> ([u8; 20], Option<[u8; 20]>) {
        let at = rules.effective_at(h);
        (at.bridge.expect("a bridge").address, at.previous_fast_lane().map(|p| p.bridge.address))
    }

    fn plain(h: u64) -> Block {
        block_at(h, Vec::new(), &[])
    }

    fn new_fast(l: &Lane, h: u64, n: u64) -> Block {
        let r = release(n, ALICE, 5 * JTM);
        let world = base_world_on(&second_bridge(), &r, PROPOSED, PROPOSED_TIMES);
        fast_block(h, &r, ALICE, &l.c0, &world, &att(l, &world, &second_bridge()))
    }

    fn new_slow(l: &Lane, h: u64, n: u64) -> Block {
        let r = release(n, ALICE, 5 * JTM);
        base_release_block(h, &r, ALICE, &l.c0, &base_world_on(&second_bridge(), &r, VALID, TIMES))
    }

    fn old_slow(l: &Lane, h: u64, n: u64) -> Block {
        let r = release(n, ALICE, 5 * JTM);
        base_release_block(h, &r, ALICE, &l.c0, &base_world(&r, VALID, TIMES))
    }

    fn old_fast_before_r(l: &Lane, h: u64, n: u64) -> Block {
        let r = release(n, ALICE, 5 * JTM);
        let world = base_world(&r, PROPOSED, PROPOSED_TIMES);
        fast_block(h, &r, ALICE, &l.c0, &world, &att(l, &world, &prototype_bridge()))
    }

    /// Apply `blocks` in order from `from` (each must be valid), with the trace of each block's bridges.
    fn run(rules: &DestinationRules, l: &Lane, from: &DestinationState, blocks: &[Block]) -> (Vec<DestinationState>, Vec<DestinationEffect>) {
        let (mut states, mut effects) = (vec![from.clone()], Vec::new());
        for b in blocks {
            let h = b.header.height;
            let parent = states.last().expect("a parent");
            let effect = check(rules, l, b, parent).unwrap_or_else(|e| panic!("block {h}: {e:?}"));
            let (in_force, previous) = chosen(rules, h);
            eprintln!(
                "rotation trace: block {h} (R {R}) bridge in force {:02x}{:02x}.. previous fast lane {:?} releases {:?}",
                in_force[0], in_force[1], previous.map(|p| format!("{:02x}{:02x}..", p[0], p[1])),
                effect.vault.releases.iter().map(|(n, _, _)| *n).collect::<Vec<_>>()
            );
            states.push(applied(parent, &effect));
            effects.push(effect);
        }
        (states, effects)
    }

    /// A chain of blocks from R − 3 to R + 3: the old bridge below R (slow and fast), at R its fast lane refused
    /// while N_G = 0 (F1), then paid below N_G and refused at it, the new bridge's slow and fast lanes, the old
    /// bridge's slow lane refused; each block's bridges traced.
    #[test]
    fn across_r_each_block_reads_the_bridge_of_its_height() {
        let l = lane();
        let rules = rules(&l, true);
        let (old, new) = (prototype_bridge().address, second_bridge().address);
        assert_ne!(old, new);
        for (h, want) in [(R - 3, (old, None)), (R - 1, (old, None)), (R, (new, Some(old))), (R + 3, (new, Some(old)))] {
            assert_eq!(chosen(&rules, h), want, "block {h}");
        }
        let s0 = state_at(R - 3, known(&l.c0));
        let (states, _) = run(&rules, &l, &s0, &[old_slow(&l, R - 2, 1), old_fast_before_r(&l, R - 1, 2)]);
        let at_r_1 = states.last().unwrap().clone();
        // at R: the old fast lane before the snapshot pays nothing (N_G = 0), at or above N_G nothing either
        assert_eq!(check(&rules, &l, &old_fast(&l, R, 3, Some(0)), &at_r_1), Err(DestinationBlockError::BeforeTheSnapshot { n: 3 }));
        assert_eq!(check(&rules, &l, &old_fast(&l, R, 9, Some(9)), &at_r_1), Err(DestinationBlockError::AtOrAboveTheSnapshot { n: 9, snapshot: 9 }));
        // the old bridge's slow lane, and an n already paid, refused after R
        assert_eq!(check(&rules, &l, &old_slow(&l, R, 4), &at_r_1), Err(DestinationBlockError::BelowTheBridgesFirstBurn { n: 4 }));
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R, 2, Some(9)), &at_r_1),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 2 }))
        );
        let (states, effects) = run(
            &rules,
            &l,
            &at_r_1,
            &[plain(R), old_fast(&l, R + 1, 3, Some(9)), new_slow(&l, R + 2, SECOND_FIRST_BURN), new_fast(&l, R + 3, SECOND_FIRST_BURN + 1)],
        );
        let tip = states.last().unwrap();
        for n in [1, 2, 3, SECOND_FIRST_BURN, SECOND_FIRST_BURN + 1] {
            assert!(tip.released.contains(n), "{n} paid");
        }
        assert!(!tip.released.contains(4) && !tip.released.contains(9));
        assert_eq!(effects[1].vault.releases.iter().map(|r| r.0).collect::<Vec<_>>(), vec![3], "the old bridge's fast lane after R");
    }

    /// AJOUT 1: a chain through R, a reorg back to R − 2, the other branch replayed: the state and the bridges
    /// are those of the other branch applied directly — nothing paid twice, no index lost.
    #[test]
    fn a_reorg_through_r_gives_the_state_of_the_other_branch_applied_directly() {
        let l = lane();
        let rules = rules(&l, true);
        let s0 = state_at(R - 3, known(&l.c0));
        let below = [old_slow(&l, R - 2, 1)];
        let branch_a = [old_fast_before_r(&l, R - 1, 2), plain(R), old_fast(&l, R + 1, 3, Some(9)), new_slow(&l, R + 2, SECOND_FIRST_BURN)];
        // branch B: 2 is paid after R (under the snapshot), 3 never; the new bridge's fast lane
        let branch_b = [plain(R - 1), old_fast(&l, R, 2, Some(5)), new_fast(&l, R + 1, SECOND_FIRST_BURN + 7), plain(R + 2), old_fast(&l, R + 3, 4, Some(5))];
        let (base, _) = run(&rules, &l, &s0, &below);
        let at_r_2 = base.last().unwrap().clone();
        let (a, _) = run(&rules, &l, &at_r_2, &branch_a);
        let back = a.last().unwrap().clone().truncate_above(R - 2).expect("undo deep enough").expect("above J");
        assert_eq!(back, at_r_2, "back at R − 2: the state of R − 2");
        let (replayed, effects_replayed) = run(&rules, &l, &back, &branch_b);
        let (direct, effects_direct) = run(&rules, &l, &at_r_2, &branch_b);
        assert_eq!(replayed.last(), direct.last(), "the reorged state is the direct one");
        assert_eq!(effects_replayed, effects_direct);
        let tip = replayed.last().unwrap();
        for n in [1, 2, 4, SECOND_FIRST_BURN + 7] {
            assert!(tip.released.contains(n), "{n} paid");
        }
        for n in [3, SECOND_FIRST_BURN] {
            assert!(!tip.released.contains(n), "{n} of the abandoned branch unpaid");
        }
        // nothing twice: 1 (below the fork) and 2 (paid again on this branch) refused once more
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R + 4, 1, Some(5)), tip),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 1 }))
        );
        assert_eq!(
            check(&rules, &l, &old_fast(&l, R + 4, 2, Some(5)), tip),
            Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 2 }))
        );
        // 3 of the abandoned branch stays payable (below N_G = 5 on this branch): no index lost
        assert!(check(&rules, &l, &old_fast(&l, R + 4, 3, Some(5)), tip).is_ok());
        // and back again to the branch A: its state, exactly
        let again = tip.clone().truncate_above(R - 2).unwrap().unwrap();
        let (a_again, _) = run(&rules, &l, &again, &branch_a);
        assert_eq!(a_again.last(), a.last());
    }

    /// AJOUT 2: the state persisted at R − 1 and at R + 1 (its canonical bytes), reloaded, gives the same verdicts
    /// and the same state as without the restart.
    #[test]
    fn a_restart_at_r_minus_1_or_r_plus_1_changes_nothing() {
        let l = lane();
        let rules = rules(&l, true);
        let s0 = state_at(R - 3, known(&l.c0));
        let blocks = [
            old_slow(&l, R - 2, 1),
            old_fast_before_r(&l, R - 1, 2),
            plain(R),
            old_fast(&l, R + 1, 3, Some(9)),
            new_slow(&l, R + 2, SECOND_FIRST_BURN),
            new_fast(&l, R + 3, SECOND_FIRST_BURN + 1),
        ];
        let (continuous, effects) = run(&rules, &l, &s0, &blocks);
        for stop in [R - 1, R + 1] {
            let i = (stop - (R - 3)) as usize;
            let bytes = continuous[i].encode();
            let reloaded = DestinationState::decode(&bytes).expect("its own bytes");
            assert_eq!(reloaded, continuous[i], "reloaded at {stop}");
            let (after, effects_after) = run(&rules, &l, &reloaded, &blocks[i..]);
            assert_eq!(effects_after, effects[i..], "the same verdicts after a restart at {stop}");
            assert_eq!(after.last(), continuous.last(), "the same state after a restart at {stop}");
            // the refusals too
            let tip = after.last().unwrap();
            assert_eq!(
                check(&rules, &l, &old_fast(&l, R + 4, 3, Some(9)), tip),
                Err(DestinationBlockError::Vault(VaultError::ReleaseAlreadyPaid { n: 3 }))
            );
            assert_eq!(
                check(&rules, &l, &old_fast(&l, R + 4, 9, Some(9)), tip),
                Err(DestinationBlockError::AtOrAboveTheSnapshot { n: 9, snapshot: 9 })
            );
        }
    }
}

// ---------------------------------------------------------------------------
// v1.7.4 F4 on REAL proofs: the E1 anvil (a fork of Base mainnet, loopback) answered eth_getProof for the old
// bridge (d56ca97, at its real address) and the fork-v174 snapshot minter (N_G = 3, its snapshot() sent on the
// fork) at one block, and for the minter again at a later block (testdata/e1_f4_real_proofs.json, captured by
// /opt/jetsam-v17-logs/V174X/capture-e1-f4-proofs.py). The fork's headers carry stateRoot 0: the root is keccak
// of the first account-proof node, the one both accounts' proofs start from. The fork proves the old bridge's
// pre-fork storage as empty (it holds it remotely), so these tests stop at the snapshot rule and the bridge's
// account and genesis; the withdrawals are the synthetic worlds' (two_bridges above).
// ---------------------------------------------------------------------------

mod real_e1_proofs {
    use super::*;
    use crate::consensus::destination::base_read::BaseState;
    use crate::consensus::destination::l1_read::verify_bridge_account;
    use crate::consensus::destination::mpt::keccak256;
    use crate::consensus::vault::{encode_bridge_account_proof, encode_bridge_account_proof_with_snapshot};

    struct Proof {
        address: [u8; 20],
        code_hash: [u8; 32],
        account: Vec<Vec<u8>>,
        /// (key, value word, proof), in the captured order
        storage: Vec<([u8; 32], [u8; 32], Vec<Vec<u8>>)>,
    }

    fn unhex(s: &str) -> Vec<u8> {
        assert!(s.len() % 2 == 0, "even hex");
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
    }
    fn bytes(v: &serde_json::Value) -> Vec<u8> {
        unhex(v.as_str().expect("hex").trim_start_matches("0x"))
    }
    fn word(v: &serde_json::Value) -> [u8; 32] {
        let s = v.as_str().expect("hex").trim_start_matches("0x");
        unhex(&format!("{s:0>64}")).try_into().expect("32 bytes")
    }
    fn nodes(v: &serde_json::Value) -> Vec<Vec<u8>> {
        v.as_array().expect("list").iter().map(bytes).collect()
    }
    fn proof(v: &serde_json::Value) -> Proof {
        Proof {
            address: bytes(&v["address"]).try_into().expect("20 bytes"),
            code_hash: word(&v["codeHash"]),
            account: nodes(&v["accountProof"]),
            storage: v["storage"]
                .as_array()
                .expect("list")
                .iter()
                .map(|s| (word(&s["key"]), word(&s["value"]), nodes(&s["proof"])))
                .collect(),
        }
    }

    struct E1 {
        root: [u8; 32],
        bridge: Proof,
        minter: Proof,
        empty: Proof,
        later_root: [u8; 32],
        later_minter: Proof,
    }

    fn e1() -> E1 {
        let path = format!("{}/src/consensus/destination/testdata/e1_f4_real_proofs.json", env!("CARGO_MANIFEST_DIR"));
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let (bridge, minter, empty) = (proof(&j["at"]["old_bridge"]), proof(&j["at"]["minter"]), proof(&j["at"]["empty_slot_account"]));
        let later_minter = proof(&j["later"]["minter"]);
        E1 { root: keccak256(&bridge.account[0]), bridge, minter, empty, later_root: keccak256(&later_minter.account[0]), later_minter }
    }

    /// The old bridge as the node pins it: its real address and code hash, `withdrawals` at 9, `genesisId` at 13.
    fn old_bridge(e: &E1) -> L1BridgeParams {
        L1BridgeParams {
            address: e.bridge.address,
            code_hash: e.bridge.code_hash,
            withdrawals_slot: 9,
            genesis_id_slot: 13,
            genesis_id: e.bridge.storage[0].1,
        }
    }

    /// The account-proof object of an old fast release: the bridge's account and genesis proofs, then `minter`'s
    /// account and its slot-1 proof.
    fn objects_with(e: &E1, minter: &Proof) -> Vec<u8> {
        encode_bridge_account_proof_with_snapshot(&e.bridge.account, &e.bridge.storage[0].2, &minter.account, &minter.storage[0].2)
    }

    /// decode_base_objects_with(…, true) on `account_proof` (the other objects a synthetic world's), then
    /// check_previous_bridge_indices under `root` for the releases `ns`.
    fn check(root: [u8; 32], account_proof: &[u8], minter: [u8; 20], ns: &[u64]) -> Result<(), DestinationBlockError> {
        let l = lane();
        let world = base_world(&release(1, ALICE, 5 * JTM), VALID, TIMES);
        let objects = BaseReleaseObjects {
            finality: &finality_update(&l.c0, P0, world.l1_root).encode_payload(),
            game_proof: &crate::consensus::destination::base_read::encode_game_proof(&world.game),
            output_preimage: &crate::consensus::destination::base_read::encode_output_root_preimage(&world.preimage),
            account_proof,
        };
        let decoded = decode_base_objects_with(&objects, true)?;
        let base = BaseState { game: [0u8; 20], l2_block_number: 0, state_root: root };
        let previous = PreviousFastLane { bridge: L1BridgeParams { address: [0x0b; 20], ..prototype_bridge() }, minter, first_burn: SECOND_FIRST_BURN };
        let releases: Vec<VaultRelease> = ns.iter().map(|&n| release(n, ALICE, 5 * JTM)).collect();
        check_previous_bridge_indices(&base, &previous, &decoded, &releases)
    }

    #[test]
    fn the_captured_proofs_are_what_the_fork_holds() {
        let e = e1();
        // the bridge and the minter at one block: one root; the later capture another (a 1-wei local transfer)
        assert_eq!(keccak256(&e.minter.account[0]), e.root);
        assert_eq!(keccak256(&e.empty.account[0]), e.root);
        assert_ne!(e.later_root, e.root);
        // the bridge's pinned code (d56ca97's, record bridge_deployment_mainnet.json) and its genesis, read as V7 does
        assert_eq!(e.bridge.code_hash.to_vec(), unhex("baf618904e2afb1766a446e2e38d78d46dbd831837878f38b94711de64d1e728"));
        assert!(verify_bridge_account(e.root, &old_bridge(&e), &e.bridge.account, &e.bridge.storage[0].2).is_ok());
        // N_G = 3 in the minter's slot 1 (its low 8 bytes; the word packs more above), none in the empty account's
        assert_eq!(u64::from_be_bytes(e.minter.storage[0].1[24..32].try_into().unwrap()), 3);
        assert_ne!(e.minter.storage[0].1[..24], [0u8; 24], "the packed word: the node reads its low 8 bytes only");
        assert_eq!(e.empty.storage[0].1, [0u8; 32]);
    }

    #[test]
    fn real_minter_n_below_n_g_is_paid_at_or_above_refused() {
        let e = e1();
        let obj = objects_with(&e, &e.minter);
        let m = e.minter.address;
        assert_eq!(check(e.root, &obj, m, &[1]), Ok(()));
        assert_eq!(check(e.root, &obj, m, &[2, 1]), Ok(()));
        assert_eq!(check(e.root, &obj, m, &[3]), Err(DestinationBlockError::AtOrAboveTheSnapshot { n: 3, snapshot: 3 }));
        assert_eq!(check(e.root, &obj, m, &[1, 4]), Err(DestinationBlockError::AtOrAboveTheSnapshot { n: 4, snapshot: 3 }));
        assert_eq!(
            check(e.root, &obj, m, &[SECOND_FIRST_BURN]),
            Err(DestinationBlockError::NotThePreviousBridgesIndex { n: SECOND_FIRST_BURN })
        );
    }

    /// F1: an account whose slot 1 is empty (a real exclusion proof: no minter of this fork lacks its snapshot, so
    /// the F4 deployment's new wJTM stands in) reads N_G = 0: nothing is paid.
    #[test]
    fn real_empty_slot_reads_n_g_zero_and_pays_nothing() {
        let e = e1();
        let obj = objects_with(&e, &e.empty);
        assert_eq!(check(e.root, &obj, e.empty.address, &[1]), Err(DestinationBlockError::BeforeTheSnapshot { n: 1 }));
    }

    /// The minter's proof of another block than the bridge's: refused under the bridge's root.
    #[test]
    fn real_minter_proof_of_another_block_is_refused() {
        let e = e1();
        let obj = objects_with(&e, &e.later_minter);
        assert!(matches!(check(e.root, &obj, e.minter.address, &[1]), Err(DestinationBlockError::SnapshotMinter(_))));
        // under its own root it reads N_G = 3 again
        assert_eq!(check(e.later_root, &obj, e.minter.address, &[1]), Ok(()));
        // the minter of the right block, but under the wrong address in the rules: refused
        let obj = objects_with(&e, &e.minter);
        assert!(matches!(check(e.root, &obj, e.empty.address, &[1]), Err(DestinationBlockError::SnapshotMinter(_))));
    }

    /// The object without the minter's two lists is malformed where the minter's proof is due.
    #[test]
    fn real_bridge_proof_without_the_minters_is_malformed() {
        let e = e1();
        let obj = encode_bridge_account_proof(&e.bridge.account, &e.bridge.storage[0].2);
        assert!(matches!(
            check(e.root, &obj, e.minter.address, &[1]),
            Err(DestinationBlockError::MalformedObject { kind: DestinationObjectKind::BridgeAccountProof })
        ));
    }
}
