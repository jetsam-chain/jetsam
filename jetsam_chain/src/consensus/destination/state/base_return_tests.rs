// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The return over Base wired into the destination rules (D101, D107): its
//! own height (dormant on every profile), V7 read on Base end to end under a
//! synthetic signed L1 that holds Base's five contracts and a game claiming a
//! synthetic Base state root, the rule of D107, the section objects on the
//! wire, the advance through a block, its state, undo, encoding and snapshot.

use super::tests::{
    anchored_rules, block_with, committee, committee_update, finality_update, keys_of, object,
    root_of, state_at, update_group, Committee, P0,
};
use super::*;
use crate::consensus::destination::advance::AdvanceRules;
use crate::consensus::destination::base_read::tests::{
    synthetic_anchor_of, synthetic_game_at, Knobs, VALID,
};
use crate::consensus::destination::base_read::{
    encode_game_proof, encode_output_root_preimage, output_root, BaseGameError, GameProof,
    OutputRootPreimage, BASE_SEPOLIA_GAME_CODE_TEMPLATE, BASE_SEPOLIA_V1_7_0,
};
use crate::consensus::destination::forks::{
    L1_MAINNET, L1_REHEARSAL, SLOTS_PER_SYNC_COMMITTEE_PERIOD,
};
use crate::consensus::destination::l1_read::withdrawal_commitment;
use crate::consensus::destination::tests::{prototype_bridge, synthetic_bridge_with_genesis};
use crate::consensus::destination::{
    decode_destination_section, encode_destination_section, DestinationObject, DestinationSection,
};
use crate::consensus::params::MICRO_PER_JTM;
use crate::consensus::vault::tests::{
    block_at, logical, release, ALICE, BOB, FEE, HEIGHT, PAYER, RF,
};
use crate::consensus::vault::{VAULT_ADDRESS, VAULT_OUTSTANDING_CEIL_MICRO, VAULT_RELEASE_WINDOW_BLOCKS};
use jetsam_tx::wire::WireError;

pub(super) const JTM: u64 = MICRO_PER_JTM;
/// The return over Base armed five blocks below the test height.
pub(super) const HB: u64 = HEIGHT - 5;
/// The L1 time of the test finality updates: the Fulu header of slot
/// `P0 × 8 192 + 300` carries `slot × 12`.
pub(super) const L1_TIME: u64 = (P0 * SLOTS_PER_SYNC_COMMITTEE_PERIOD + 300) * 12;
/// A game created, then resolved well before that time, after the
/// retirement.
pub(super) const TIMES: (u64, u64, u64) = (100_000_000, 150_000_000, 50_000_000);

/// The return over Base armed at `HB` on Base Sepolia's pins of v1.7.0/v1.7.1
/// (no rotation): the synthetic game is a game's own proof, the rule of the
/// blocks below v1.7.2 (`J2` below arms v1.7.2's anchored read; a profile
/// that arms it rotates `BASE_SEPOLIA` itself, so it is not the one here).
pub(super) fn base_rules(anchor: &Committee) -> DestinationRules {
    let mut rules = anchored_rules(anchor);
    rules.base_return = BaseReturnRules {
        activation_height: Some(HB),
        network: L1_MAINNET,
        base: BASE_SEPOLIA_V1_7_0,
        // FIXRC: not armed here (the test clock is far above the test
        // chain's fix height); the tests of the fix arm it (`fixed_rules`).
        advance: AdvanceRules {
            fix_height: None,
            ..AdvanceRules::CONSENSUS
        },
        fast: crate::consensus::destination::fast::FastLaneRules::CONSENSUS,
        anchor: None,
        bridge: None,
        bridge_rotations: &[],
        fixext_height: None,
    };
    rules
}

pub(super) fn known(c: &Committee) -> Vec<CommitteeRef> {
    vec![CommitteeRef {
        period: P0,
        root: root_of(c),
    }]
}

/// Base for one burn: a Base state root holding the bridge with
/// `withdrawals[n] = keccak(owner ‖ amount)` and its genesis, the preimage of
/// its output root, and an L1 state root holding Base's five contracts and a
/// game claiming that output root.
pub(super) struct BaseWorld {
    pub(super) l1_root: Root,
    pub(super) game: GameProof,
    pub(super) preimage: OutputRootPreimage,
    pub(super) account: Vec<u8>,
    pub(super) storage_proof: Vec<Vec<u8>>,
}

pub(super) fn base_world(r: &VaultRelease, knobs: Knobs, times: (u64, u64, u64)) -> BaseWorld {
    base_world_on(&prototype_bridge(), r, knobs, times)
}

/// [`base_world`] for the bridge `bridge` (BRIDGE2: the Base state root holds
/// that bridge's account only).
pub(super) fn base_world_on(
    bridge: &L1BridgeParams,
    r: &VaultRelease,
    knobs: Knobs,
    times: (u64, u64, u64),
) -> BaseWorld {
    let bridge = *bridge;
    let l2 = synthetic_bridge_with_genesis(
        &bridge,
        r.n,
        withdrawal_commitment(&r.owner.0, r.amount),
        Some(bridge.genesis_id),
    );
    let preimage = OutputRootPreimage {
        version: [0u8; 32],
        state_root: l2.state_root,
        message_passer_storage_root: [0x4d; 32],
        block_hash: [0xb1; 32],
    };
    let (l1_root, game) = synthetic_game_at(knobs, Some(output_root(&preimage)), times);
    BaseWorld {
        l1_root,
        game,
        preimage,
        account: l2.account_payload(),
        storage_proof: l2.storage_proof,
    }
}

/// The section objects of a release over Base, in their usual order: the
/// finality update, the game proof, the preimage, the account proof.
pub(super) fn base_objects(world: &BaseWorld, signers: &Committee) -> Vec<DestinationObject> {
    vec![
        object(
            DestinationObjectKind::FinalityUpdate,
            finality_update(signers, P0, world.l1_root).encode_payload(),
        ),
        object(
            DestinationObjectKind::BaseGameProof,
            encode_game_proof(&world.game),
        ),
        object(
            DestinationObjectKind::OutputRootPreimage,
            encode_output_root_preimage(&world.preimage),
        ),
        object(
            DestinationObjectKind::BridgeAccountProof,
            world.account.clone(),
        ),
    ]
}

/// A block at `height` releasing `r` over Base, its first output to `payee`.
pub(super) fn base_release_block(
    height: u64,
    r: &VaultRelease,
    payee: Address,
    signers: &Committee,
    world: &BaseWorld,
) -> Block {
    let r = VaultRelease {
        storage_proof: world.storage_proof.clone(),
        ..r.clone()
    };
    let group = logical(
        100,
        VAULT_ADDRESS,
        &[(payee, r.amount - RF), (r.marker(), 0)],
        FEE,
    );
    let mut b = block_at(height, vec![group], &[r]);
    let section = b.destination.as_mut().unwrap();
    for (i, o) in base_objects(world, signers).into_iter().enumerate() {
        section.objects.insert(i, o);
    }
    b
}

pub(super) fn drop_kind(b: &Block, kind: DestinationObjectKind) -> Block {
    let mut b = b.clone();
    b.destination
        .as_mut()
        .unwrap()
        .objects
        .retain(|o| o.kind != kind);
    b
}

// ---------------------------------------------------------------------------
// The height and the rules of each profile
// ---------------------------------------------------------------------------

/// Dormant on the public network and the private rehearsal; on the test
/// chain (update n°2) in force from 8982, with its anchor and bridge from that
/// height only; the L1 and the Base network of each profile.
#[test]
fn the_return_over_base_reads_its_profiles_base_from_its_height() {
    let rules = DestinationRules::CONSENSUS;
    assert_eq!(rules.base_return.advance, AdvanceRules::CONSENSUS);
    #[cfg(feature = "rehearsal-v1-7")]
    {
        assert_eq!(rules.base_return.activation_height, None);
        assert!(!rules.base_return.active_at(u64::MAX));
        assert_eq!(rules.effective_at(u64::MAX), rules);
    }
    // The public network (26/11/2026): from F = 62 880 on, with its anchor
    // and bridge from that height only.
    #[cfg(not(feature = "testnet"))]
    {
        const H: u64 = 62_880;
        assert_eq!(rules.base_return.activation_height, Some(H));
        assert!(!rules.base_return.active_at(H - 1));
        assert!(rules.base_return.active_at(H));
        assert_eq!(rules.effective_at(H).anchor, BASE_RETURN_ANCHOR);
        assert_eq!(rules.effective_at(H).bridge, BASE_RETURN_BRIDGE);
        assert!(BASE_RETURN_ANCHOR.is_some() && BASE_RETURN_BRIDGE.is_some());
    }
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    {
        const H: u64 = 8_982;
        assert_eq!(rules.base_return.activation_height, Some(H));
        assert!(!rules.base_return.active_at(H - 1));
        assert!(rules.base_return.active_at(H));
        assert_eq!(rules.effective_at(H - 1), rules);
        let at_h = rules.effective_at(H);
        assert_eq!(at_h.network, crate::consensus::destination::forks::L1_SEPOLIA);
        assert_eq!(at_h.anchor, BASE_RETURN_ANCHOR);
        assert_eq!(at_h.bridge, BASE_RETURN_BRIDGE);
        assert!(at_h.anchor.is_some() && at_h.bridge.is_some());
        // BRIDGE2: the same rules up to the second bridge's height, its bridge
        // only from it on (`bridge2_the_profiles_bridge_table`).
        let h2 = crate::consensus::params::V1_7_BRIDGE2_HEIGHT.expect("armed on the test chain");
        assert_eq!(rules.effective_at(h2 - 1), at_h);
        // BRIDGE3: the second bridge up to the third's height, the third from
        // it on (`bridge3_the_profiles_bridge_table`).
        let h3 = crate::consensus::params::V1_7_BRIDGE3_HEIGHT.expect("armed on the test chain");
        assert_eq!(
            rules.effective_at(h3 - 1),
            DestinationRules {
                bridge: Some(BASE_RETURN_BRIDGE2),
                ..at_h
            }
        );
        assert_eq!(
            rules.effective_at(u64::MAX),
            DestinationRules {
                bridge: Some(BASE_RETURN_BRIDGE3),
                ..at_h
            }
        );
    }
    #[cfg(not(feature = "testnet"))]
    {
        assert_eq!(rules.base_return.network, L1_MAINNET);
        assert_eq!(
            rules.base_return.base,
            crate::consensus::destination::base_read::BASE_MAINNET
        );
    }
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    {
        assert_eq!(
            rules.base_return.network,
            crate::consensus::destination::forks::L1_SEPOLIA
        );
        assert_eq!(
            rules.base_return.base,
            crate::consensus::destination::base_read::BASE_SEPOLIA
        );
    }
    #[cfg(feature = "rehearsal-v1-7")]
    assert_eq!(rules.base_return.network, L1_REHEARSAL);
    // Armed, the light client reads the L1 Base settles on from the height on
    // (BRIDGE2: without the profile's bridge table, tested on its own).
    let armed = DestinationRules {
        base_return: BaseReturnRules {
            activation_height: Some(HB),
            network: L1_REHEARSAL,
            bridge_rotations: &[],
            ..rules.base_return
        },
        ..rules
    };
    assert_eq!(armed.effective_at(HB - 1), armed);
    assert_eq!(armed.effective_at(HB).network, L1_REHEARSAL);
    // Nothing else changes but the return's anchor and bridge, when it has
    // them (the next test), and Base's pins of the height: the profile's own
    // while none of its rotations is at or below `HB` (v1.7.2's, on a profile
    // that arms it, is: `the_profiles_pins_read_the_anchor_from_v1_7_2_on`).
    let at_hb = armed.effective_at(HB);
    assert_eq!(at_hb.base_return.base, armed.base_return.base.at(HB));
    assert_eq!(
        DestinationRules {
            network: armed.network,
            anchor: armed.anchor,
            bridge: armed.bridge,
            base_return: BaseReturnRules {
                base: armed.base_return.base,
                ..at_hb.base_return
            },
            ..at_hb
        },
        armed
    );
}

/// v1.7.2 on this build's profile: Base's pins read the registry's anchor
/// from its height on, v1.7.1's rule below it (the blocks of 62 880..J − 1 of
/// the public network still replay by it); dormant, never.
#[test]
fn the_profiles_pins_read_the_anchor_from_v1_7_2_on() {
    let rules = DestinationRules::CONSENSUS;
    let pins = rules.base_return.base;
    match crate::consensus::params::V1_7_2_ACTIVATION_HEIGHT {
        Some(j) => {
            let open = rules.base_return.activation_height.expect("v1.7.2 needs the return");
            assert!(j > open);
            for h in [open, j - 1] {
                let base = rules.effective_at(h).base_return.base;
                assert!(!base.anchored && base.game_code_template.is_none(), "{h}");
            }
            for h in [j, j + 1, u64::MAX] {
                let base = rules.effective_at(h).base_return.base;
                assert!(base.anchored && base.game_code_template.is_some(), "{h}");
                // Only the read changes: the four proxies and their
                // implementations stay pinned.
                assert_eq!(
                    BaseParams {
                        anchored: false,
                        game_code_template: None,
                        ..base
                    },
                    pins
                );
            }
            assert_eq!(pins.learning_height(), Some(j));
        }
        None => {
            assert!(!rules.effective_at(u64::MAX).base_return.base.anchored);
            assert_eq!(pins.learning_height(), None);
        }
    }
}

/// The return over Base brings the anchor of the light client of the L1 Base
/// settles on and the bridge on Base: in force from its height only, so that
/// no committee update nor release reads them before (a node of before the
/// update knows none of them).
#[test]
fn the_return_over_base_brings_its_anchor_and_bridge_from_its_height() {
    let l1_anchor = L1Anchor {
        period: 7,
        committee_root: [7; 32],
    };
    let base_anchor = L1Anchor {
        period: 1_409,
        committee_root: [9; 32],
    };
    let base_bridge = L1BridgeParams {
        address: [0x52; 20],
        ..prototype_bridge()
    };
    let rules = DestinationRules {
        anchor: None,
        bridge: None,
        base_return: BaseReturnRules {
            activation_height: Some(HB),
            anchor: Some(base_anchor),
            bridge: Some(base_bridge),
            // BRIDGE2: the return's own bridge (the table is tested on its own).
            bridge_rotations: &[],
            ..DestinationRules::CONSENSUS.base_return
        },
        ..DestinationRules::CONSENSUS
    };
    assert_eq!(rules.effective_at(HB - 1).anchor, None);
    assert_eq!(rules.effective_at(HB - 1).bridge, None);
    assert_eq!(rules.effective_at(HB).anchor, Some(base_anchor));
    assert_eq!(rules.effective_at(HB).bridge, Some(base_bridge));
    // Dormant, never.
    let dormant = DestinationRules {
        base_return: BaseReturnRules {
            activation_height: None,
            ..rules.base_return
        },
        ..rules
    };
    assert_eq!(dormant.effective_at(u64::MAX).anchor, None);
    assert_eq!(dormant.effective_at(u64::MAX).bridge, None);
    // A chain whose L1 has its own keeps them where the return brings none,
    // and takes the return's where it brings them.
    let l1 = DestinationRules {
        anchor: Some(l1_anchor),
        bridge: Some(prototype_bridge()),
        base_return: BaseReturnRules {
            anchor: None,
            bridge: None,
            ..rules.base_return
        },
        ..rules
    };
    assert_eq!(l1.effective_at(HB).anchor, Some(l1_anchor));
    assert_eq!(l1.effective_at(HB).bridge, Some(prototype_bridge()));
    let both = DestinationRules {
        base_return: rules.base_return,
        ..l1
    };
    assert_eq!(both.effective_at(HB - 1).anchor, Some(l1_anchor));
    assert_eq!(both.effective_at(HB).anchor, Some(base_anchor));
    assert_eq!(both.effective_at(HB).bridge, Some(base_bridge));
}

/// Each profile's anchor and bridge of the return over Base. The test
/// chain's genesis is the deployed bridge's `genesisId()` after its
/// `initGenesis` (update n°2): a deliberate edit of the constant and of this
/// test.
#[test]
fn the_profiles_base_return_anchor_and_bridge() {
    let base = DestinationRules::CONSENSUS.base_return;
    assert_eq!(base.anchor, BASE_RETURN_ANCHOR);
    assert_eq!(base.bridge, BASE_RETURN_BRIDGE);
    #[cfg(not(feature = "testnet"))]
    {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
                .collect()
        };
        let anchor = BASE_RETURN_ANCHOR.expect("Ethereum's committee 1921");
        assert_eq!(anchor.period, 1_921);
        assert_eq!(
            anchor.committee_root.to_vec(),
            hex("0f91266be1cd1a0984fdffd2c9d6123ee6c58debcc1620af98cf467584048d3c")
        );
        let bridge = BASE_RETURN_BRIDGE.expect("the public network's bridge");
        assert_eq!(
            bridge.address.to_vec(),
            hex("d9caa158dcec2947c5429eafbe561a36a958f74b")
        );
        assert_eq!(
            bridge.code_hash.to_vec(),
            hex("baf618904e2afb1766a446e2e38d78d46dbd831837878f38b94711de64d1e728")
        );
        assert_eq!((bridge.withdrawals_slot, bridge.genesis_id_slot), (9, 13));
        // initGenesis ran at L = 61 448, inside its window [61 440 ; 62 880], and 1.7.1 writes
        // what both Base endpoints read back: `genesisId()` equal to this, `anchorBase()` 61 449.
        assert_eq!(
            bridge.genesis_id.to_vec(),
            hex("3cf95eed28d843f93392ce39b105ed351d7e351e8908d9897a6aa461fbfaa34c")
        );
        assert_eq!(L1_ANCHOR, None);
        assert_eq!(L1_BRIDGE, None);
    }
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
                .collect()
        };
        let anchor = BASE_RETURN_ANCHOR.expect("Sepolia's committee 1409");
        assert_eq!(anchor.period, 1_409);
        assert_eq!(
            anchor.committee_root.to_vec(),
            hex("2e9d359d79f40d0bd65eb738332cd9d9d1999a23f741e996e3e0766d6c37babc")
        );
        let bridge = BASE_RETURN_BRIDGE.expect("TN1's test bridge");
        assert_eq!(
            bridge.address.to_vec(),
            hex("5221245deb99771dd76ccf785fd39a5d4f692254")
        );
        assert_eq!(
            bridge.code_hash.to_vec(),
            hex("ec2c82249680d925cf8718550e5ce35573bae8ecc0a8afb2546d97e989839f75")
        );
        assert_eq!((bridge.withdrawals_slot, bridge.genesis_id_slot), (9, 13));
        assert_eq!(
            bridge.genesis_id.to_vec(),
            hex("0d16f514c6b4787cef1c9aafd0af2028d8ad8a9b8a407637db833a17cea0a2b9")
        );
        // The L1's own stay unset on the test chain.
        assert_eq!(L1_ANCHOR, None);
        assert_eq!(L1_BRIDGE, None);
    }
    #[cfg(feature = "rehearsal-v1-7")]
    {
        assert_eq!(BASE_RETURN_ANCHOR, None);
        assert_eq!(BASE_RETURN_BRIDGE, None);
    }
}

/// A dormant build reads tags 5 and 6 as an unknown tag (the wire of a build
/// without them); an armed one decodes them (and its rules refuse them below
/// the height: `BaseObjectBeforeActivation`).
#[test]
fn the_base_objects_decode_only_once_the_height_is_armed() {
    let objects = vec![
        object(DestinationObjectKind::BaseGameProof, vec![1, 2, 3]),
        object(DestinationObjectKind::OutputRootPreimage, vec![4; 128]),
    ];
    for one in &objects {
        let mut wire = Vec::new();
        encode_destination_section(
            &DestinationSection {
                objects: vec![one.clone()],
            },
            &mut wire,
        );
        assert_eq!(
            wire[2],
            if one.kind == DestinationObjectKind::BaseGameProof {
                5
            } else {
                6
            }
        );
        // This build: dormant on the public network and the rehearsal, armed
        // on the test chain.
        let armed_build = crate::consensus::params::V1_7_BASE_RETURN_HEIGHT.is_some();
        assert_eq!(
            crate::consensus::destination::base_objects_on_the_wire(),
            armed_build
        );
        if !armed_build {
            assert_eq!(
                decode_destination_section(&mut wire.as_slice()),
                Err(WireError::BadMarker)
            );
        }
        let _armed = test_rules::install(base_rules(&committee(1)));
        assert!(crate::consensus::destination::base_objects_on_the_wire());
        assert_eq!(
            decode_destination_section(&mut wire.as_slice()),
            Ok(DestinationSection {
                objects: vec![one.clone()]
            })
        );
    }
}

// ---------------------------------------------------------------------------
// V7 over Base, end to end
// ---------------------------------------------------------------------------

#[test]
fn a_release_is_paid_under_a_game_base_holds_valid() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let mut parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    let effect = validate_block_destination(&b, &parent, &rules, &keys).expect("V7 over Base");
    assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
    assert!(effect.advances.is_empty());
    parent.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    assert!(parent.released.contains(3));
    // Paid once.
    let again = base_release_block(HEIGHT + 1, &r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&again, &parent, &rules, &keys),
        Err(DestinationBlockError::Vault(
            VaultError::ReleaseAlreadyPaid { n: 3 }
        ))
    );
}

#[test]
fn over_base_a_release_needs_the_game_and_its_output_root() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let full = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    for kind in [
        DestinationObjectKind::BaseGameProof,
        DestinationObjectKind::OutputRootPreimage,
    ] {
        assert_eq!(
            validate_block_destination(&drop_kind(&full, kind), &parent, &rules, &keys),
            Err(DestinationBlockError::BaseProofMissing)
        );
    }
    // The L1 reading of before (no game) is no longer a release.
    let l1_only = drop_kind(
        &drop_kind(&full, DestinationObjectKind::BaseGameProof),
        DestinationObjectKind::OutputRootPreimage,
    );
    assert_eq!(
        validate_block_destination(&l1_only, &parent, &rules, &keys),
        Err(DestinationBlockError::BaseProofMissing)
    );
    // Two of either.
    for kind in [
        DestinationObjectKind::BaseGameProof,
        DestinationObjectKind::OutputRootPreimage,
    ] {
        let mut twice = full.clone();
        let o = twice
            .destination
            .as_ref()
            .unwrap()
            .objects
            .iter()
            .find(|o| o.kind == kind)
            .unwrap()
            .clone();
        twice.destination.as_mut().unwrap().objects.push(o);
        assert_eq!(
            validate_block_destination(&twice, &parent, &rules, &keys),
            Err(DestinationBlockError::TooManyObjects { kind })
        );
    }
    // The Base objects without a release.
    let mut idle = block_at(HEIGHT, vec![], &[]);
    idle.destination = Some(DestinationSection {
        objects: base_objects(&world, &c0),
    });
    assert_eq!(
        validate_block_destination(&idle, &parent, &rules, &keys),
        Err(DestinationBlockError::UnusedFinality)
    );
    for kind in [
        DestinationObjectKind::BaseGameProof,
        DestinationObjectKind::OutputRootPreimage,
    ] {
        let mut lone = block_at(HEIGHT, vec![], &[]);
        lone.destination = Some(DestinationSection {
            objects: base_objects(&world, &c0)
                .into_iter()
                .filter(|o| o.kind == kind)
                .collect(),
        });
        assert_eq!(
            validate_block_destination(&lone, &parent, &rules, &keys),
            Err(DestinationBlockError::UnusedFinality)
        );
    }
    // Undecodable.
    for kind in [
        DestinationObjectKind::BaseGameProof,
        DestinationObjectKind::OutputRootPreimage,
    ] {
        let mut bad = full.clone();
        for o in &mut bad.destination.as_mut().unwrap().objects {
            if o.kind == kind {
                o.payload.push(0);
            }
        }
        assert_eq!(
            validate_block_destination(&bad, &parent, &rules, &keys),
            Err(DestinationBlockError::MalformedObject { kind })
        );
    }
}

/// Below the height the objects are refused, and the L1 reading of before
/// pays as it did.
#[test]
fn below_the_height_the_base_objects_are_refused() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HB - 2, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let b = base_release_block(HB - 1, &r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::BaseObjectBeforeActivation)
    );
    // The same rules, dormant: the very same refusal of the objects.
    let dormant = DestinationRules {
        base_return: BaseReturnRules {
            activation_height: None,
            ..rules.base_return
        },
        ..rules
    };
    let parent = state_at(HEIGHT - 1, known(&c0));
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&b, &parent, &dormant, &keys),
        Err(DestinationBlockError::BaseObjectBeforeActivation)
    );
}

/// D107: a block that carries a committee update carries no game proof.
#[test]
fn a_game_proof_never_shares_a_block_with_a_committee_update() {
    let (c0, c1) = (committee(1), committee(2));
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let update = committee_update(&c0, P0, &c1).encode_payload();
    let mut b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    b.transactions.extend(update_group(500, &update));
    b.destination.as_mut().unwrap().objects.insert(
        0,
        object(DestinationObjectKind::CommitteeUpdate, update.clone()),
    );
    assert_eq!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::GameProofWithCommitteeUpdate)
    );
    // The committee update alone in its block is fine, and so is the release
    // in the next.
    let alone = block_with(
        HEIGHT,
        vec![update_group(500, &update)],
        vec![object(DestinationObjectKind::CommitteeUpdate, update)],
    );
    assert!(validate_block_destination(&alone, &parent, &rules, &keys).is_ok());
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    assert!(validate_block_destination(&b, &parent, &rules, &keys).is_ok());
}

#[test]
fn over_base_the_game_must_be_final_at_the_l1_time() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let cases = [
        // Resolved at the L1 time itself: not final yet (strict).
        (
            VALID,
            (TIMES.0, L1_TIME, TIMES.2),
            BaseGameError::NotFinalized,
        ),
        // Resolved after it.
        (
            VALID,
            (TIMES.0, L1_TIME + 1, TIMES.2),
            BaseGameError::NotFinalized,
        ),
        // Still in progress.
        (
            Knobs {
                status: crate::consensus::destination::base_read::GAME_STATUS_IN_PROGRESS,
                ..VALID
            },
            TIMES,
            BaseGameError::NotResolved,
        ),
        // Blacklisted.
        (
            Knobs {
                blacklisted: true,
                ..VALID
            },
            TIMES,
            BaseGameError::Blacklisted,
        ),
        // Retired.
        (VALID, (TIMES.0, TIMES.1, TIMES.0), BaseGameError::Retired),
    ];
    for (knobs, times, error) in cases {
        let world = base_world(&r, knobs, times);
        let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
        assert_eq!(
            validate_block_destination(&b, &parent, &rules, &keys),
            Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
                error
            )))
        );
    }
    // Resolved one second before: final.
    let world = base_world(&r, VALID, (TIMES.0, L1_TIME - 1, TIMES.2));
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    assert!(validate_block_destination(&b, &parent, &rules, &keys).is_ok());
}

#[test]
fn over_base_every_link_of_the_chain_is_checked() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let replace = |b: &Block, kind: DestinationObjectKind, payload: Vec<u8>| {
        let mut b = b.clone();
        for o in &mut b.destination.as_mut().unwrap().objects {
            if o.kind == kind {
                o.payload = payload.clone();
            }
        }
        b
    };
    let good = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    // Another preimage than the claim's.
    let mut other = world.preimage;
    other.block_hash[0] ^= 1;
    let b = replace(
        &good,
        DestinationObjectKind::OutputRootPreimage,
        encode_output_root_preimage(&other),
    );
    assert_eq!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::BaseReturn(
            BaseReturnError::OutputRootMismatch
        ))
    );
    // A game proof under another L1 root (the finality update's root holds
    // another game).
    let elsewhere = base_world(&release(4, BOB, 5 * JTM), VALID, TIMES);
    let b = replace(
        &good,
        DestinationObjectKind::BaseGameProof,
        encode_game_proof(&elsewhere.game),
    );
    assert!(matches!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::Read(_)
        )))
    ));
    // The bridge account of another Base root.
    let b = replace(
        &good,
        DestinationObjectKind::BridgeAccountProof,
        elsewhere.account.clone(),
    );
    assert!(matches!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::BridgeAccount(_))
    ));
    // Another code pinned for the bridge.
    let other_code = DestinationRules {
        bridge: Some(L1BridgeParams {
            code_hash: [0xcc; 32],
            ..prototype_bridge()
        }),
        ..rules
    };
    assert_eq!(
        validate_block_destination(&good, &parent, &other_code, &keys),
        Err(DestinationBlockError::BridgeAccount(
            L1ReadError::CodeHashMismatch
        ))
    );
    // Another amount than the burn: withdrawals[n] holds another commitment.
    let greedy_r = VaultRelease {
        amount: r.amount + 1,
        ..r.clone()
    };
    let greedy = base_release_block(HEIGHT, &greedy_r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&greedy, &parent, &rules, &keys),
        Err(DestinationBlockError::Vault(VaultError::NotProvenOnL1 {
            n: 3,
            error: L1ReadError::CommitmentMismatch
        }))
    );
    // Signed by a committee the branch does not know.
    let b = base_release_block(HEIGHT, &r, ALICE, &committee(9), &world);
    assert_eq!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::LightClient(
            LightClientError::BadSignature
        ))
    );
    // Base's other network pinned (another registry): the game is not read.
    let main = DestinationRules {
        base_return: BaseReturnRules {
            base: crate::consensus::destination::base_read::BASE_MAINNET,
            ..rules.base_return
        },
        ..rules
    };
    assert!(matches!(
        validate_block_destination(&good, &parent, &main, &keys),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(_)))
    ));
    // No bridge in the build.
    let unbridged = DestinationRules {
        bridge: None,
        ..rules
    };
    assert_eq!(
        validate_block_destination(&good, &parent, &unbridged, &keys),
        Err(DestinationBlockError::BridgeUnset)
    );
}

/// From the height on the light client reads the L1 Base settles on: an
/// update signed for another L1 no longer verifies.
#[test]
fn over_base_the_light_client_reads_the_l1_base_settles_on() {
    let c0 = committee(1);
    let mut rules = base_rules(&c0);
    rules.base_return.network = L1_REHEARSAL;
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&b, &parent, &rules, &keys),
        Err(DestinationBlockError::LightClient(
            LightClientError::BadSignature
        ))
    );
}

// ---------------------------------------------------------------------------
// v1.7.2: the slow return reads the registry's anchor
// ---------------------------------------------------------------------------

/// v1.7.2's height in these tests: above the return over Base (`HB`).
const J2: u64 = HEIGHT - 3;

/// Base Sepolia's pins (the synthetic L1's) rotating at `J2` as v1.7.2
/// rotates a profile's: the slow return through the registry's anchor, the
/// fast lane learning.
const V1_7_2_AT_J2: [(u64, BaseParams); 1] = [(
    J2,
    BaseParams {
        anchored: true,
        game_code_template: Some(BASE_SEPOLIA_GAME_CODE_TEMPLATE),
        ..BASE_SEPOLIA_V1_7_0
    },
)];

/// [`base_rules`] with v1.7.2 armed at `J2`, whatever the profile.
fn v1_7_2_rules(anchor: &Committee) -> DestinationRules {
    let mut rules = base_rules(anchor);
    rules.base_return.base = BaseParams {
        rotations: &V1_7_2_AT_J2,
        ..BASE_SEPOLIA_V1_7_0
    };
    rules
}

/// [`base_world`] whose game is the registry's anchor under the contracts of
/// `pins`, its proof the anchored one (v1.7.2): the same Base, another L1.
pub(super) fn anchored_world(
    pins: &BaseParams,
    r: &VaultRelease,
    knobs: Knobs,
    times: (u64, u64, u64),
) -> BaseWorld {
    let world = base_world(r, knobs, times);
    let (l1_root, game) =
        synthetic_anchor_of(pins, knobs, Some(output_root(&world.preimage)), times);
    BaseWorld {
        l1_root,
        game,
        ..world
    }
}

/// The counterpart of `a_release_is_paid_under_a_game_base_holds_valid` from
/// v1.7.2 on: the release is paid under the registry's anchor, a game's own
/// proof is refused; below it, the reverse.
#[test]
fn v1_7_2_from_its_height_a_release_is_paid_under_the_registrys_anchor_only() {
    let c0 = committee(1);
    let rules = v1_7_2_rules(&c0);
    let keys = keys_of(&[&c0]);
    let r = release(3, ALICE, 5 * JTM);
    let listed = base_world(&r, VALID, TIMES);
    let anchored = anchored_world(&BASE_SEPOLIA_V1_7_0, &r, VALID, TIMES);
    let check = |height: u64, world: &BaseWorld| {
        validate_block_destination(
            &base_release_block(height, &r, ALICE, &c0, world),
            &state_at(height - 1, known(&c0)),
            &rules,
            &keys,
        )
    };
    let game = |e| Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(e)));
    // Below v1.7.2: v1.7.1's read of the game itself, never the anchor.
    assert!(check(J2 - 1, &listed).is_ok());
    assert_eq!(check(J2 - 1, &anchored), game(BaseGameError::ProofShape));
    // From it on: the anchor, never a game's own account.
    for height in [J2, HEIGHT] {
        let effect = check(height, &anchored).expect("paid under the anchor");
        assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
        assert_eq!(check(height, &listed), game(BaseGameError::ProofShape));
    }
    // What the anchor stands for is read again under the block's L1 root.
    let retired = (TIMES.2, TIMES.1, TIMES.2);
    for (knobs, times, error) in [
        (Knobs { blacklisted: true, ..VALID }, TIMES, BaseGameError::Blacklisted),
        (Knobs { pause_global: L1_TIME - 60, ..VALID }, TIMES, BaseGameError::Paused),
        (Knobs { registered: Some([0x77; 20]), ..VALID }, TIMES, BaseGameError::NotRegistered),
        (VALID, retired, BaseGameError::Retired),
    ] {
        let world = anchored_world(&BASE_SEPOLIA_V1_7_0, &r, knobs, times);
        assert_eq!(check(HEIGHT, &world), game(error.clone()), "{error:?}");
    }
}

/// The same on this build's own profile, by its own pins: from its v1.7.2
/// height on a release is paid under the registry's anchor and a game's own
/// proof is refused (dormant: nothing to arm).
#[test]
fn v1_7_2_this_profiles_pins_pay_under_the_anchor_from_its_height() {
    let pins = DestinationRules::CONSENSUS.base_return.base;
    let Some(j) = crate::consensus::params::V1_7_2_ACTIVATION_HEIGHT else {
        assert!(!pins.at(u64::MAX).anchored);
        return;
    };
    assert!(j <= HB, "the heights of these tests are above the profile's v1.7.2");
    let c0 = committee(1);
    let mut rules = base_rules(&c0);
    rules.base_return.base = pins;
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let anchored = anchored_world(&pins, &r, VALID, TIMES);
    let effect = validate_block_destination(
        &base_release_block(HEIGHT, &r, ALICE, &c0, &anchored),
        &parent,
        &rules,
        &keys,
    )
    .expect("paid under the anchor by the profile's pins");
    assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
    let listed = base_world(&r, VALID, TIMES);
    assert_eq!(
        validate_block_destination(
            &base_release_block(HEIGHT, &r, ALICE, &c0, &listed),
            &parent,
            &rules,
            &keys
        ),
        Err(DestinationBlockError::BaseReturn(BaseReturnError::Game(
            BaseGameError::ProofShape
        )))
    );
}

/// Lowercase hex, no `0x`.
fn to_hex(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// The fixture lines of a synthetic world: the release, the finality update
/// signed by `signers`, the game proof, the preimage, the bridge's proofs.
fn fixture_lines(r: &VaultRelease, signers: &Committee, world: &BaseWorld) -> String {
    let mut storage = Vec::new();
    crate::consensus::vault::encode_proof_nodes(&world.storage_proof, &mut storage);
    [
        ("release_n", r.n.to_string()),
        ("release_owner", to_hex(r.owner.0)),
        ("release_amount", r.amount.to_string()),
        (
            "finality",
            to_hex(finality_update(signers, P0, world.l1_root).encode_payload()),
        ),
        ("game_proof", to_hex(encode_game_proof(&world.game))),
        (
            "output_preimage",
            to_hex(encode_output_root_preimage(&world.preimage)),
        ),
        ("account_proof", to_hex(&world.account)),
        ("storage_proof", to_hex(storage)),
    ]
    .iter()
    .map(|(key, value)| format!("{key}={value}\n"))
    .collect()
}

/// `base_synthetic_anchored.txt`, the anchored world of the robots' and the
/// miner's tests, is this one: `base_synthetic.txt`'s release and Base, its
/// game made the registry's anchor under Base mainnet's pins, the anchored
/// proof, and what an L1 RPC serves of it (the portal, the game's code).
#[test]
fn v1_7_2_the_anchored_synthetic_fixture_is_this_world() {
    use crate::consensus::destination::base_read::tests::PORTAL;
    use crate::consensus::destination::base_read::{clone_code, BASE_MAINNET_V1_7_0};
    let c0 = committee(1);
    let r = release(3, ALICE, 5 * JTM);
    let pins = BASE_MAINNET_V1_7_0;
    let world = anchored_world(&pins, &r, VALID, TIMES);
    let text = format!(
        "# v1.7.2 test fixture: the world of base_synthetic.txt (the same release, Base and committee)\n\
         # whose game is the registry's anchor (anchorGame, slot 2) under Base MAINNET's pins, with its\n\
         # ANCHORED proof (the game's own account not proven), under a SYNTHETIC signed L1 (test keys\n\
         # only, never a real L1). Checked by jetsam_chain (destination::state::base_return_tests::\n\
         # v1_7_2_the_anchored_synthetic_fixture_is_this_world).\n\
         {}portal={}\ngame_code={}\n",
        fixture_lines(&r, &c0, &world),
        to_hex(PORTAL),
        to_hex(clone_code(&pins.game_impls[0], &world.game.args)),
    );
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jetsam_mempool/src/destination/testdata/base_synthetic_anchored.txt"
    );
    assert_eq!(std::fs::read_to_string(path).expect("the fixture"), text);
    // And `base_synthetic.txt` is the v1.7.1 world of the same helpers: the
    // two differ by their L1 (the finality update) and their game proof only.
    let v171 = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jetsam_mempool/src/destination/testdata/base_synthetic.txt"
    ))
    .expect("the v1.7.1 fixture");
    assert_eq!(
        v171.lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| format!("{line}\n"))
            .collect::<String>(),
        fixture_lines(&r, &c0, &base_world(&r, VALID, TIMES))
    );
}

// ---------------------------------------------------------------------------
// The advance through a block
// ---------------------------------------------------------------------------

pub(super) fn advance_group(
    slot_base: u32,
    advancer: Address,
    n: u64,
    owner: Address,
    amount: u64,
) -> Vec<jetsam_tx::Transaction> {
    let paid = AdvanceRules::CONSENSUS.min_paid(amount, RF);
    logical(
        slot_base,
        advancer,
        &[
            (owner, paid),
            (
                crate::consensus::destination::advance::advance_marker(
                    n, &owner, amount, &advancer,
                ),
                0,
            ),
        ],
        FEE,
    )
}

/// Below the height an advance-shaped group is an ordinary spend, even one
/// the rule would refuse: a dormant node judges it as a node without the rule.
#[test]
fn below_the_height_an_advance_is_an_ordinary_spend() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let marker = crate::consensus::destination::advance::advance_marker(7, &ALICE, 5 * JTM, &PAYER);
    let good = vec![advance_group(300, PAYER, 7, ALICE, 5 * JTM)];
    // Its marker carries value.
    let bad = vec![logical(300, PAYER, &[(ALICE, 1), (marker, 9)], FEE)];
    for groups in [good.clone(), bad.clone()] {
        let parent = state_at(HB - 2, known(&c0));
        let b = block_at(HB - 1, groups, &[]);
        let effect = validate_block_destination(&b, &parent, &rules, &keys).expect("plain");
        assert!(effect.advances.is_empty());
    }
    // From the height on, the rule reads it.
    let parent = state_at(HB - 1, known(&c0));
    let effect = validate_block_destination(&block_at(HB, good, &[]), &parent, &rules, &keys)
        .expect("an advance");
    assert_eq!(effect.advances.created.len(), 1);
    let mut state = parent.clone();
    state.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    assert_eq!(state.advances.outstanding_of(&PAYER), 5 * JTM);
    let refused = validate_block_destination(&block_at(HB, bad, &[]), &parent, &rules, &keys);
    assert_eq!(
        refused,
        Err(DestinationBlockError::Advance(
            AdvanceError::MarkerCarriesValue { group: 0 }
        ))
    );
    assert!(refused.unwrap_err().condemns_block());
}

/// V2 over Base: the release of an advanced burn pays the advance's current
/// creditor and consumes the advance; a wrong advance is consumed while the
/// owner is paid.
#[test]
fn the_release_of_an_advanced_burn_repays_the_creditor() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let entry = AdvanceEntry {
        origin: PAYER,
        creditor: BOB,
        owner: ALICE,
        amount: r.amount,
    };
    let mut parent = state_at(HEIGHT - 1, known(&c0));
    parent.advances.insert(3, entry);
    let to_creditor = base_release_block(HEIGHT, &r, BOB, &c0, &world);
    let effect =
        validate_block_destination(&to_creditor, &parent, &rules, &keys).expect("repays BOB");
    assert_eq!(effect.advances.consumed, vec![3]);
    assert_eq!(effect.vault.releases, vec![(3, ALICE, r.amount)]);
    let to_owner = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    assert_eq!(
        validate_block_destination(&to_owner, &parent, &rules, &keys),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasePaysOtherOwner { group: 0 }
        ))
    );
    let mut state = parent.clone();
    state.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    assert!(state.advances.is_empty());
    assert_eq!(state.advances.outstanding_of(&PAYER), 0);
    // A wrong advance (another amount): the owner is paid, the advance gone.
    let mut wrong = state_at(HEIGHT - 1, known(&c0));
    wrong.advances.insert(
        3,
        AdvanceEntry {
            amount: r.amount + 1,
            ..entry
        },
    );
    let effect = validate_block_destination(&to_owner, &wrong, &rules, &keys).expect("ALICE");
    assert_eq!(effect.advances.consumed, vec![3]);
    assert_eq!(
        validate_block_destination(&to_creditor, &wrong, &rules, &keys),
        Err(DestinationBlockError::Vault(
            VaultError::ReleasePaysOtherOwner { group: 0 }
        ))
    );
    // Below the height there is no advance to read: the owner is paid.
    let dormant = DestinationRules {
        base_return: BaseReturnRules {
            activation_height: None,
            ..rules.base_return
        },
        ..rules
    };
    let l1_r = release(5, ALICE, 5 * JTM);
    let l1_block = super::tests::release_block(HEIGHT, &l1_r, &c0, P0);
    let mut with_entry = state_at(HEIGHT - 1, known(&c0));
    with_entry.advances.insert(5, entry);
    let effect = validate_block_destination(&l1_block, &with_entry, &dormant, &keys).expect("L1");
    assert!(effect.advances.is_empty());
}

/// D114: several advances of one `n`. The release of the proven burn repays
/// the creditor of the advance of exactly that burn — whatever was placed
/// before it — and consumes every advance of `n`: the others are lost by their
/// authors, whose outstanding no longer counts them.
#[test]
fn the_release_repays_only_the_advance_of_the_proven_burn_and_consumes_every_advance_of_n() {
    let c0 = committee(1);
    let rules = base_rules(&c0);
    let keys = keys_of(&[&c0]);
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    const STRANGER: Address = Address([0x5e; 32]);
    let fake = AdvanceEntry {
        origin: STRANGER,
        creditor: STRANGER,
        owner: STRANGER,
        amount: RF,
    };
    let honest = AdvanceEntry {
        origin: PAYER,
        creditor: BOB,
        owner: ALICE,
        amount: r.amount,
    };
    let other_amount = AdvanceEntry {
        origin: STRANGER,
        creditor: STRANGER,
        owner: ALICE,
        amount: r.amount + 1,
    };
    let mut parent = state_at(HEIGHT - 1, known(&c0));
    parent.advances.insert(3, fake);
    parent.advances.insert(3, honest);
    parent.advances.insert(3, other_amount);
    parent.advances.insert(4, entry_of(STRANGER, ALICE, JTM));
    assert_eq!(parent.advances.len(), 4);
    let to_creditor = base_release_block(HEIGHT, &r, BOB, &c0, &world);
    let effect =
        validate_block_destination(&to_creditor, &parent, &rules, &keys).expect("repays BOB");
    assert_eq!(effect.advances.consumed, vec![3]);
    for wrong in [ALICE, STRANGER, PAYER] {
        assert_eq!(
            validate_block_destination(
                &base_release_block(HEIGHT, &r, wrong, &c0, &world),
                &parent,
                &rules,
                &keys
            ),
            Err(DestinationBlockError::Vault(
                VaultError::ReleasePaysOtherOwner { group: 0 }
            ))
        );
    }
    let mut state = parent.clone();
    state.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    assert_eq!(state.advances.len(), 1, "only the advance of 4 is left");
    assert_eq!(state.advances.outstanding_of(&PAYER), 0);
    assert_eq!(state.advances.outstanding_of(&STRANGER), JTM);
    // The undo brings all three back.
    assert_eq!(
        state.clone().truncate_above(HEIGHT - 1).unwrap(),
        Some(parent)
    );
}

// ---------------------------------------------------------------------------
// State: apply, undo, encoding
// ---------------------------------------------------------------------------

fn effect(height: u64, advances: AdvanceEffect) -> DestinationEffect {
    DestinationEffect {
        height,
        vault: VaultEffect {
            bridge_locked_after: 5_000 * JTM,
            ..VaultEffect::default()
        },
        committees_after: None,
        committee_update: None,
        advances,
        fast: Default::default(),
    }
}

fn entry_of(origin: Address, owner: Address, amount: u64) -> AdvanceEntry {
    AdvanceEntry {
        origin,
        creditor: origin,
        owner,
        amount,
    }
}

#[test]
fn advances_apply_and_undo_with_the_branch() {
    let base = state_at(HEIGHT - 1, Vec::new());
    let mut s = base.clone();
    let a = entry_of(PAYER, ALICE, 5 * JTM);
    s.apply(
        &effect(
            HEIGHT,
            AdvanceEffect {
                created: vec![(3, a), (4, entry_of(BOB, ALICE, 2 * JTM))],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    let after_1 = s.clone();
    let k3 = a.key(3);
    assert_eq!(s.advances.get(&k3), Some(&a));
    assert_eq!(s.advances.outstanding_of(&PAYER), 5 * JTM);
    s.apply(
        &effect(
            HEIGHT + 1,
            AdvanceEffect {
                transfers: vec![(k3, BOB)],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    let after_2 = s.clone();
    assert_eq!(s.advances.get(&k3).map(|e| e.creditor), Some(BOB));
    assert_eq!(s.advances.outstanding_of(&PAYER), 5 * JTM);
    s.apply(
        &effect(
            HEIGHT + 2,
            AdvanceEffect {
                consumed: vec![3],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    assert_eq!(s.advances.get(&k3), None);
    assert_eq!(s.advances.outstanding_of(&PAYER), 0);
    assert_eq!(s.advances.len(), 1);
    assert_eq!(
        s.undo.last().map(|u| u.advances.consumed.clone()),
        Some(vec![(3, AdvanceEntry { creditor: BOB, ..a })])
    );
    // Back one block at a time: exactly the states before.
    let s = s.truncate_above(HEIGHT + 1).unwrap().unwrap();
    assert_eq!(s, after_2);
    let s = s.truncate_above(HEIGHT).unwrap().unwrap();
    assert_eq!(s, after_1);
    let s = s.truncate_above(HEIGHT - 1).unwrap().unwrap();
    assert_eq!(s.advances, base.advances);
    assert!(s.advances.is_empty());
}

#[test]
fn a_state_without_advances_encodes_as_before_and_one_with_them_as_version_2() {
    let mut s = state_at(HEIGHT - 1, Vec::new());
    let v1 = s.encode();
    assert_eq!(v1[0], DESTINATION_STATE_VERSION);
    assert_eq!(DestinationState::decode(&v1), Ok(s.clone()));
    s.apply(
        &effect(
            HEIGHT,
            AdvanceEffect {
                created: vec![(3, entry_of(PAYER, ALICE, 5 * JTM))],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    s.apply(
        &effect(
            HEIGHT + 1,
            AdvanceEffect {
                transfers: vec![(entry_of(PAYER, ALICE, 5 * JTM).key(3), BOB)],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    let v2 = s.encode();
    assert_eq!(v2[0], DESTINATION_STATE_VERSION_ADVANCES);
    assert_eq!(DestinationState::decode(&v2), Ok(s.clone()));
    // The undo alone holds advances (consumed ones): still version 2.
    s.apply(
        &effect(
            HEIGHT + 2,
            AdvanceEffect {
                consumed: vec![3],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    assert!(s.advances.is_empty());
    let v2 = s.encode();
    assert_eq!(v2[0], DESTINATION_STATE_VERSION_ADVANCES);
    assert_eq!(DestinationState::decode(&v2), Ok(s.clone()));
    // Once the undo forgets them: version 1 again, byte for byte the state's
    // version-1 encoding.
    let mut plain = s.clone();
    plain.undo.clear();
    assert_eq!(plain.encode()[0], DESTINATION_STATE_VERSION);
    // Version 2 holding nothing of the advances is not canonical.
    let mut fake = plain.encode();
    fake[0] = DESTINATION_STATE_VERSION_ADVANCES;
    fake.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        DestinationState::decode(&fake),
        Err(DestinationStateError::Malformed)
    );
    // Advances out of order, or of no amount.
    let mut two = state_at(HEIGHT - 1, Vec::new());
    two.advances.insert(3, entry_of(PAYER, ALICE, 5 * JTM));
    two.advances.insert(9, entry_of(PAYER, ALICE, 6 * JTM));
    let bytes = two.encode();
    assert_eq!(DestinationState::decode(&bytes), Ok(two.clone()));
    let body = state_at(HEIGHT - 1, Vec::new()).encode().len();
    let mut swapped = bytes.clone();
    // count:u32, then 112-byte entries: n (8), origin, creditor, owner, amount.
    let (a, b) = (body + 4, body + 4 + 112);
    let first = swapped[a..a + 8].to_vec();
    let second = swapped[b..b + 8].to_vec();
    swapped[a..a + 8].copy_from_slice(&second);
    swapped[b..b + 8].copy_from_slice(&first);
    assert_eq!(
        DestinationState::decode(&swapped),
        Err(DestinationStateError::Malformed)
    );
    let mut zero = bytes;
    zero[a + 8 + 96..a + 112].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        DestinationState::decode(&zero),
        Err(DestinationStateError::Malformed)
    );
}

/// D114 in the state's bytes: several advances of one `n`, by increasing key
/// `(n, owner, amount)`; the undo names keys; a list out of key order, a key
/// twice, or two advances whose markers share their commitment bytes, is not
/// a state.
#[test]
fn a_state_with_several_advances_of_one_n_encodes_them_by_key() {
    const STRANGER: Address = Address([0x5e; 32]);
    let fake = entry_of(STRANGER, STRANGER, RF);
    let honest = entry_of(PAYER, ALICE, 5 * JTM);
    let mut s = state_at(HEIGHT - 1, Vec::new());
    s.apply(
        &effect(
            HEIGHT,
            AdvanceEffect {
                created: vec![(3, honest), (3, fake), (4, honest)],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    s.apply(
        &effect(
            HEIGHT + 1,
            AdvanceEffect {
                transfers: vec![(fake.key(3), BOB)],
                consumed: vec![4],
                ..AdvanceEffect::default()
            },
        ),
        VAULT_RELEASE_WINDOW_BLOCKS,
    )
    .unwrap();
    assert_eq!(s.advances.len(), 2);
    let bytes = s.encode();
    assert_eq!(DestinationState::decode(&bytes), Ok(s.clone()));
    // The list: count, then (3, STRANGER, RF) before (3, ALICE, 5 JTM).
    let body = {
        let mut plain = s.clone();
        plain.advances = AdvanceBook::new();
        for undo in &mut plain.undo {
            undo.advances = AdvanceUndo::default();
        }
        plain.encode().len()
    };
    let at = body + 4;
    assert_eq!(bytes[at..at + 8], 3u64.to_le_bytes());
    assert_eq!(bytes[at + 8 + 64..at + 8 + 96], STRANGER.0);
    let mut swapped = bytes.clone();
    let first = swapped[at..at + 112].to_vec();
    let second = swapped[at + 112..at + 224].to_vec();
    swapped[at..at + 112].copy_from_slice(&second);
    swapped[at + 112..at + 224].copy_from_slice(&first);
    assert_eq!(
        DestinationState::decode(&swapped),
        Err(DestinationStateError::Malformed)
    );
    let mut twice = bytes.clone();
    twice[at + 112..at + 224].copy_from_slice(&first);
    assert_eq!(
        DestinationState::decode(&twice),
        Err(DestinationStateError::Malformed)
    );
    // Back two blocks: exactly the state before them.
    let back = s.truncate_above(HEIGHT - 1).unwrap().unwrap();
    assert_eq!(back.advances, AdvanceBook::new());
}

// ---------------------------------------------------------------------------
// Snapshot: the advances rebuilt from their markers
// ---------------------------------------------------------------------------

/// Headers whose `alloc_counter` is `10 × height`: a slot of creation id `x`
/// was created by the block `⌈x / 10⌉`.
fn alloc(h: u64) -> Option<u64> {
    Some(h * 10)
}

fn snapshot_rules() -> DestinationRules {
    base_rules(&committee(1))
}

/// The check of a snapshot at `tip` fed `slots` `(owner, creation_id)`.
/// From the return-over-Base height on the file is the fast lane's
/// (`JTMDST03`, RETOUR-RAPIDE SPEC §7): its releases are every release of the
/// horizon — here the window's, the only ones these tests make.
fn install(
    file: &DestinationSnapshotFile,
    tip: u64,
    slots: &[(Address, u64)],
) -> Result<DestinationState, SnapshotDestinationError> {
    let file = &DestinationSnapshotFile {
        window_releases: Vec::new(),
        fast: Some(FastSnapshot {
            releases: file
                .window_releases
                .iter()
                .map(|(n, owner, amount)| SnapshotRelease {
                    n: *n,
                    owner: *owner,
                    amount: *amount,
                    fast_l2_block: None,
                })
                .collect(),
            ..FastSnapshot::default()
        }),
        ..file.clone()
    };
    let rules = snapshot_rules();
    let floor = alloc(rules.activation_height.unwrap() - 1).unwrap();
    let mut check = SnapshotDestinationCheck::new(file, tip, floor, rules);
    for (owner, id) in slots {
        check.observe_slot(owner, 0, *id);
    }
    check.finish(alloc, &mut CommitteeKeyCache::default())
}

/// A snapshot of a tip at or above the return-over-Base height reads its
/// committees from the return's anchor (the rules of its tip); below that
/// height there is no anchor, and a committee marker is a mismatch.
#[test]
fn a_snapshot_above_the_return_height_reads_the_returns_anchor() {
    let mut rules = snapshot_rules();
    rules.base_return.anchor = rules.anchor.take();
    let payload = super::tests::anchor_update(&committee(1)).encode_payload();
    let marker = committee_update_marker(&payload);
    let file = DestinationSnapshotFile {
        committee_updates: vec![payload],
        window_releases: Vec::new(),
        advances: Vec::new(),
        fast: Some(FastSnapshot::default()),
    };
    let floor = alloc(rules.activation_height.unwrap() - 1).unwrap();
    let mut check = SnapshotDestinationCheck::new(&file, HEIGHT + 20, floor, rules);
    check.observe_slot(&marker, 0, (HB + 1) * 10 - 3);
    let state = check
        .finish(alloc, &mut CommitteeKeyCache::default())
        .expect("the return's anchor");
    assert_eq!(
        state.committees.last().map(|c| (c.period, c.root)),
        Some((P0, root_of(&committee(1))))
    );
    let below = DestinationSnapshotFile {
        fast: None,
        ..file.clone()
    };
    let mut check = SnapshotDestinationCheck::new(&below, HB - 2, floor, rules);
    check.observe_slot(&marker, 0, (HB - 3) * 10 - 3);
    assert!(check
        .finish(alloc, &mut CommitteeKeyCache::default())
        .is_err());
}

#[test]
fn a_snapshot_rebuilds_the_advances_from_their_markers() {
    use crate::consensus::destination::advance::advance_marker;
    let tip = HEIGHT + 20;
    let a3 = AdvanceEntry {
        origin: PAYER,
        creditor: BOB,
        owner: ALICE,
        amount: 5 * JTM,
    };
    let a4 = entry_of(BOB, ALICE, 2 * JTM);
    let at = |h: u64| h * 10 - 3;
    let slots = vec![
        // Before the return over Base: an ordinary owner then, not an advance.
        (advance_marker(8, &ALICE, JTM, &PAYER), at(HB - 1)),
        (advance_marker(3, &ALICE, 5 * JTM, &PAYER), at(HB + 1)),
        (a3.transfer_marker(3, &PAYER), at(HB + 2)),
        (a3.transfer_marker(3, &BOB), at(HB + 3)),
        (advance_marker(4, &ALICE, 2 * JTM, &BOB), at(HB + 3) + 1),
        // Advanced, then released: consumed.
        (advance_marker(6, &ALICE, JTM, &PAYER), at(HB + 4)),
        (release(6, ALICE, JTM).marker(), at(HB + 9)),
    ];
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: vec![(3, a3), (4, a4)],
        fast: None,
    };
    // The window of the next block reads the release of block HB + 9.
    let file = DestinationSnapshotFile {
        window_releases: vec![(6, ALICE, JTM)],
        ..file
    };
    let state = install(&file, tip, &slots).expect("the advances");
    assert_eq!(state.advances.get(&a3.key(3)), Some(&a3));
    assert_eq!(state.advances.get(&a4.key(4)), Some(&a4));
    assert_eq!(state.advances.len(), 2);
    assert_eq!(state.advances.outstanding_of(&PAYER), 5 * JTM);
    // The file round-trips, as version 2 (JTMDST02).
    let bytes = file.encode();
    assert_eq!(&bytes[..8], b"JTMDST02");
    assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file.clone()));
    // A file that lies about one of them, or forgets one, or adds one.
    for advances in [
        vec![
            (
                3,
                AdvanceEntry {
                    creditor: PAYER,
                    ..a3
                },
            ),
            (4, a4),
        ],
        vec![(3, AdvanceEntry { owner: BOB, ..a3 }), (4, a4)],
        vec![(3, AdvanceEntry { origin: BOB, ..a3 }), (4, a4)],
        vec![
            (
                3,
                AdvanceEntry {
                    amount: 6 * JTM,
                    ..a3
                },
            ),
            (4, a4),
        ],
        vec![(3, a3)],
        vec![(3, a3), (4, a4), (6, entry_of(PAYER, ALICE, JTM))],
        vec![(4, a4), (3, a3)],
        vec![(3, a3), (3, a3), (4, a4)],
    ] {
        let lying = DestinationSnapshotFile {
            advances,
            ..file.clone()
        };
        assert!(matches!(
            install(&lying, tip, &slots),
            Err(SnapshotDestinationError::Mismatch { .. })
        ));
    }
    // An advance marker no file advance opens: refused.
    let mut doubled = slots.clone();
    doubled.push((advance_marker(3, &BOB, 5 * JTM, &PAYER), at(HB + 5)));
    assert!(install(&file, tip, &doubled).is_err());
}

/// D114 through a snapshot: several advances of one `n`, each with its own
/// transfers; the file lists them by key; a creditor is read from the
/// transfers naming its own advance only.
#[test]
fn a_snapshot_rebuilds_several_advances_of_one_n_each_with_its_creditor() {
    use crate::consensus::destination::advance::advance_marker_commitment;
    const STRANGER: Address = Address([0x5e; 32]);
    let tip = HEIGHT + 20;
    let at = |h: u64| h * 10 - 3;
    let honest = AdvanceEntry {
        origin: PAYER,
        creditor: BOB,
        owner: ALICE,
        amount: 5 * JTM,
    };
    let fake = AdvanceEntry {
        origin: STRANGER,
        creditor: PAYER,
        owner: STRANGER,
        amount: RF,
    };
    let plain = entry_of(STRANGER, ALICE, 5 * JTM + 1);
    let slots = vec![
        (fake.marker(3), at(HB + 1)),
        (honest.marker(3), at(HB + 2)),
        (plain.marker(3), at(HB + 2) + 1),
        // The stranger hands its claim to PAYER; PAYER hands the honest
        // one to BOB: neither is the other's.
        (fake.transfer_marker(3, &PAYER), at(HB + 3)),
        (honest.transfer_marker(3, &BOB), at(HB + 4)),
    ];
    // By key (owner bytes 0x5e… before 0xa1…): (3, STRANGER, RF),
    // (3, ALICE, 5 JTM), (3, ALICE, 5 JTM + 1).
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: vec![(3, fake), (3, honest), (3, plain)],
        fast: None,
    };
    let state = install(&file, tip, &slots).expect("three advances of 3");
    assert_eq!(state.advances.len(), 3);
    assert_eq!(state.advances.get(&honest.key(3)), Some(&honest));
    assert_eq!(state.advances.get(&fake.key(3)), Some(&fake));
    assert_eq!(state.advances.get(&plain.key(3)), Some(&plain));
    assert_eq!(state.advances.outstanding_of(&STRANGER), RF + 5 * JTM + 1);
    assert_eq!(
        state
            .advances
            .by_marker(&advance_marker_commitment(&honest.marker(3)))
            .map(|(key, _)| key),
        Some(honest.key(3))
    );
    let bytes = file.encode();
    assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file.clone()));
    // Out of key order, or a creditor taken from another advance's transfer.
    for advances in [
        vec![(3, honest), (3, fake), (3, plain)],
        vec![
            (3, fake),
            (
                3,
                AdvanceEntry {
                    creditor: PAYER,
                    ..honest
                },
            ),
            (3, plain),
        ],
        vec![
            (
                3,
                AdvanceEntry {
                    creditor: BOB,
                    ..fake
                },
            ),
            (3, honest),
            (3, plain),
        ],
        vec![
            (3, fake),
            (3, honest),
            (
                3,
                AdvanceEntry {
                    creditor: BOB,
                    ..plain
                },
            ),
        ],
    ] {
        let lying = DestinationSnapshotFile {
            advances,
            ..file.clone()
        };
        assert!(matches!(
            install(&lying, tip, &slots),
            Err(SnapshotDestinationError::Mismatch { .. })
        ));
    }
    // Every advance of a released n is consumed, whichever burn was proven.
    let mut released = slots.clone();
    released.push((release(3, ALICE, 5 * JTM).marker(), at(HB + 9)));
    let none = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: vec![(3, ALICE, 5 * JTM)],
        advances: Vec::new(),
        fast: None,
    };
    assert_eq!(
        install(&none, tip, &released).map(|s| s.advances.len()),
        Ok(0)
    );
}

/// A transfer marker naming the commitment bytes of an advance that was
/// consumed before a later advance took the same bytes (a search of 2⁴⁸
/// hashes; forged here) is not the later one's: only the transfers created
/// after an advance's marker are read for it.
#[test]
fn a_snapshot_reads_for_an_advance_only_the_transfers_made_after_it() {
    let tip = HEIGHT + 20;
    let at = |h: u64| h * 10 - 3;
    let live = entry_of(PAYER, ALICE, 5 * JTM);
    let mut stale_transfer = entry_of(BOB, BOB, JTM).transfer_marker(6, &CAROL_ADDR);
    stale_transfer.0[8..16].copy_from_slice(&live.marker(3).0[24..]);
    let slots = vec![(stale_transfer, at(HB + 1)), (live.marker(3), at(HB + 2))];
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: vec![(3, live)],
        fast: None,
    };
    assert_eq!(
        install(&file, tip, &slots).map(|s| s.advances.get(&live.key(3)).copied()),
        Ok(Some(live))
    );
    // The same marker after it is read (and opens to no creditor).
    let after = vec![(live.marker(3), at(HB + 2)), (stale_transfer, at(HB + 3))];
    assert!(install(&file, tip, &after).is_err());
}

const CAROL_ADDR: Address = Address([0xca; 32]);

#[test]
fn a_snapshot_file_without_advances_is_the_file_of_before() {
    let file = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: vec![(1, ALICE, JTM)],
        advances: Vec::new(),
        fast: None,
    };
    let bytes = file.encode();
    assert_eq!(&bytes[..8], b"JTMDST01");
    assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file));
    // A version-2 file with no advance is not canonical.
    let mut fake = bytes;
    fake[..8].copy_from_slice(b"JTMDST02");
    fake.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        DestinationSnapshotFile::decode(&fake),
        Err(DestinationStateError::Malformed)
    );
    // Below the return over Base a file carries none.
    let early = DestinationSnapshotFile {
        committee_updates: Vec::new(),
        window_releases: Vec::new(),
        advances: vec![(3, entry_of(PAYER, ALICE, JTM))],
        fast: None,
    };
    assert!(install(&early, HB - 3, &[]).is_err());
}

// ---------------------------------------------------------------------------
// FIXRC (AUDIT-FINAL2 §3.5): ET-1, ET-2
// ---------------------------------------------------------------------------

/// The rules of these tests with the fix armed at `fix`.
fn fixed_rules(c0: &Committee, fix: u64) -> DestinationRules {
    let mut rules = base_rules(c0);
    rules.base_return.advance.fix_height = Some(fix);
    rules
}

/// An advance group of the second format (`JTMADV03`).
fn advance_group_v3(
    slot_base: u32,
    advancer: Address,
    n: u64,
    owner: Address,
    amount: u64,
) -> Vec<jetsam_tx::Transaction> {
    use crate::consensus::destination::advance::advance_marker_v3;
    let paid = AdvanceRules::CONSENSUS.min_paid(amount, RF);
    let marker = advance_marker_v3(n, &owner, amount, &advancer).expect("fits");
    logical(slot_base, advancer, &[(owner, paid), (marker, 0)], FEE)
}

/// ET-2: junk advances — a burn of `RELEASE_FEE` paying its owner nothing, of
/// an `n` no burn will ever have, advanced by the attacker to himself — as
/// many as 160 blocks take, never make the boundary's snapshot file larger
/// than what a node reads (else no node can join by snapshot, for ever).
/// Under the fix a block takes 4 of them (a block of 255 is refused).
#[test]
fn junk_advances_never_make_the_snapshot_unservable() {
    let c0 = committee(1);
    let rules = fixed_rules(&c0, HB);
    let keys = keys_of(&[&c0]);
    let mut state = state_at(HB - 1, known(&c0));
    let mut next = 100_000_000u64;
    let groups = |next: u64, count: u64| -> Vec<Vec<jetsam_tx::Transaction>> {
        (0..count)
            .map(|i| advance_group_v3(1_000 + 10 * i as u32, PAYER, next + i, PAYER, RF))
            .collect()
    };
    // 255 in one block: refused at the fifth (the rule is the same at every
    // height; tried once, a debug build hashes slowly).
    let e = validate_block_destination(&block_with(HB, groups(next, 255), vec![]), &state, &rules, &keys)
        .expect_err("255 advances in a block");
    assert_eq!(
        e,
        DestinationBlockError::Advance(AdvanceError::TooManyAdvances { group: 4, max: 4 })
    );
    assert!(e.condemns_block());
    // Then the most a block may carry, 160 blocks long.
    for h in HB..HB + 160 {
        let b = block_with(h, groups(next, 4), vec![]);
        let effect = validate_block_destination(&b, &state, &rules, &keys).expect("four");
        state.apply(&effect, rules.release_retention_at(h)).unwrap();
        next += 4;
    }
    assert_eq!(state.advances.len(), 640);
    let file = state.snapshot_file_at(&keys, &rules).expect("a file");
    let bytes = file.encode();
    assert!(
        bytes.len() <= MAX_DESTINATION_SNAPSHOT_FILE_BYTES,
        "{} advances: a file of {} bytes, a node reads {}",
        file.advances.len(),
        bytes.len(),
        MAX_DESTINATION_SNAPSHOT_FILE_BYTES
    );
    assert_eq!(DestinationSnapshotFile::decode(&bytes), Ok(file));
}

/// ET-2: the true worst case of a boundary under the fix — every release of
/// the horizon (4 a block), the most advances held (4 a block for a
/// lifetime) beside a memory per fast release, a contradiction per release,
/// a revocation per key, two committee updates of a full section — is a file
/// a node reads; one byte more is refused.
#[test]
fn the_snapshot_file_bound_holds_the_worst_case() {
    use crate::consensus::destination::advance::{ADVANCE_LIFETIME_BLOCKS, ADVANCE_MAX_PER_BLOCK};
    use crate::consensus::destination::fast::FAST_RECONCILE_BLOCKS;
    use crate::consensus::vault::MAX_RELEASES_PER_BLOCK;
    let releases = (FAST_RECONCILE_BLOCKS as usize + 1) * MAX_RELEASES_PER_BLOCK;
    let advances = ADVANCE_MAX_PER_BLOCK * ADVANCE_LIFETIME_BLOCKS as usize + releases;
    let update = vec![7u8; crate::consensus::wire_limits::MAX_DESTINATION_SECTION_BYTES];
    let file = DestinationSnapshotFile {
        committee_updates: vec![update.clone(), update],
        window_releases: Vec::new(),
        advances: (0..advances as u64)
            .map(|n| (n, entry_of(PAYER, ALICE, u64::MAX)))
            .collect(),
        fast: Some(FastSnapshot {
            releases: (0..releases as u64)
                .map(|n| SnapshotRelease {
                    n,
                    owner: ALICE,
                    amount: JTM,
                    fast_l2_block: Some(n),
                })
                .collect(),
            contradictions: (0..releases as u64)
                .map(|n| ContradictionEntry {
                    n,
                    owner: ALICE,
                    amount: JTM,
                    l2_block: n,
                    height: n,
                    key: Some([9; 48]),
                })
                .collect(),
            revocations: vec![[9; 48]; MAX_SNAPSHOT_FAST_KEYS],
        }),
    };
    let bytes = file.encode();
    assert_eq!(bytes.len(), MAX_DESTINATION_SNAPSHOT_FILE_BYTES);
    assert!(DestinationSnapshotFile::decode(&bytes).is_ok());
    let mut over = bytes;
    over.push(0);
    assert_eq!(
        DestinationSnapshotFile::decode(&over),
        Err(DestinationStateError::Malformed)
    );
}

/// ET-2: under the fix a block makes at most 4 advances (the template leaves
/// the fifth for a later block); below it, as before, any number.
#[test]
fn a_block_makes_at_most_four_advances_under_the_fix() {
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let rules = fixed_rules(&c0, HB + 1);
    let parent = state_at(HB, known(&c0));
    let five = |v3: bool| {
        (0..5u64)
            .map(|i| {
                if v3 {
                    advance_group_v3(300 + 20 * i as u32, PAYER, 10 + i, ALICE, JTM)
                } else {
                    advance_group(300 + 20 * i as u32, PAYER, 10 + i, ALICE, JTM)
                }
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        validate_block_destination(&block_with(HB + 1, five(true), vec![]), &parent, &rules, &keys),
        Err(DestinationBlockError::Advance(AdvanceError::TooManyAdvances {
            group: 4,
            max: 4
        }))
    );
    let four = five(true).into_iter().take(4).collect();
    let effect = validate_block_destination(&block_with(HB + 1, four, vec![]), &parent, &rules, &keys)
        .expect("four");
    assert_eq!((effect.advances.created.len(), effect.advances.made_at), (4, Some(HB + 1)));
    // Below the fix (the block HB): five, the format of before.
    let below = state_at(HB - 1, known(&c0));
    let effect = validate_block_destination(&block_with(HB, five(false), vec![]), &below, &rules, &keys)
        .expect("five below the fix");
    assert_eq!((effect.advances.created.len(), effect.advances.made_at), (5, None));
}

/// ET-1: at the fix height the marker takes its second format: `JTMADV02`
/// is refused (as `JTMADV01` was), `JTMADV03` is the advance; below it a
/// `JTMADV03` group is an ordinary spend and its owner is not locked (V5),
/// exactly as for a node without the fix.
#[test]
fn the_advance_marker_takes_its_second_format_at_the_fix_height() {
    use crate::consensus::client_objects::{is_client_locked_address_at, ClientBatchRules};
    use crate::consensus::destination::advance::{advance_marker_v3, is_advance_v3_locked_address_at};
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let rules = fixed_rules(&c0, HB + 1);
    let v3 = vec![advance_group_v3(300, PAYER, 7, ALICE, 5 * JTM)];
    let v2 = vec![advance_group(300, PAYER, 7, ALICE, 5 * JTM)];
    let below = state_at(HB - 1, known(&c0));
    let effect = validate_block_destination(&block_with(HB, v3.clone(), vec![]), &below, &rules, &keys)
        .expect("an ordinary spend below the fix");
    assert!(effect.advances.is_empty());
    assert_eq!(
        validate_block_destination(&block_with(HB, v2.clone(), vec![]), &below, &rules, &keys)
            .map(|e| e.advances.created.len()),
        Ok(1)
    );
    let parent = state_at(HB, known(&c0));
    assert_eq!(
        validate_block_destination(&block_with(HB + 1, v2, vec![]), &parent, &rules, &keys),
        Err(DestinationBlockError::Advance(
            AdvanceError::ObsoleteAdvanceMarker { group: 0 }
        ))
    );
    let effect = validate_block_destination(&block_with(HB + 1, v3, vec![]), &parent, &rules, &keys)
        .expect("JTMADV03 at the fix");
    let mut after = parent.clone();
    after.apply(&effect, VAULT_RELEASE_WINDOW_BLOCKS).unwrap();
    let key = entry_of(PAYER, ALICE, 5 * JTM).key(7);
    assert_eq!(after.advances.made(&key), Some(HB + 1));
    assert_eq!(
        after.advances.marker_of(&key),
        advance_marker_v3(7, &ALICE, 5 * JTM, &PAYER)
    );
    // V5 for JTMADV03 from the fix height on only.
    let marker = advance_marker_v3(7, &ALICE, 5 * JTM, &PAYER).unwrap();
    assert!(!is_advance_v3_locked_address_at(&marker, HB, Some(HB + 1)));
    assert!(is_advance_v3_locked_address_at(&marker, HB + 1, Some(HB + 1)));
    assert!(!is_advance_v3_locked_address_at(&marker, u64::MAX, None));
    let batch = ClientBatchRules::CONSENSUS;
    assert_eq!(
        is_client_locked_address_at(&marker, 0, &batch),
        false,
        "an ordinary owner far below the fix"
    );
    // A transfer of a JTMADV03 advance names its 16-byte commitment's first
    // 8 bytes and opens as any transfer.
    let held = *after.advances.get(&key).unwrap();
    let transfer = after.advances.transfer_marker_of(&key, &BOB).unwrap();
    assert_eq!(&transfer.0[8..16], &marker.0[16..24]);
    let b = block_with(
        HB + 2,
        vec![logical(400, PAYER, &[(BOB, JTM), (transfer, 0)], FEE)],
        vec![],
    );
    let effect = validate_block_destination(&b, &after, &rules, &keys).expect("a transfer");
    assert_eq!(effect.advances.transfers, vec![(key, BOB)]);
    assert_ne!(transfer, held.transfer_marker(7, &BOB), "not the JTMADV02 naming");
}

/// ET-2 through the branch and a snapshot: an advance of before the fix
/// (`JTMADV02`) lives until the fix height plus the lifetime, one made under
/// it (`JTMADV03`) for the lifetime from its block; each is consumed by the
/// block that ends it (its author's outstanding freed), a transfer before
/// keeps it; at every height the snapshot export installs, from the branch's
/// markers, to exactly the replay's advances (with their heights), the state
/// bytes round-trip, and the undo gives back each state byte for byte.
#[test]
fn advances_end_with_their_lifetime_and_a_snapshot_is_the_replay() {
    use crate::consensus::destination::advance::advance_marker_v3;
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let fix = HB + 2;
    let mut rules = fixed_rules(&c0, fix);
    rules.base_return.advance.lifetime_blocks = 3;
    let at = |h: u64, i: u64| h * 10 - 9 + i;
    let legacy = entry_of(PAYER, ALICE, 5 * JTM);
    let made = entry_of(BOB, ALICE, 2 * JTM);
    // (block, groups, markers it creates)
    let mut plan: Vec<(u64, Vec<Vec<jetsam_tx::Transaction>>, Vec<Address>)> = vec![
        (HB, vec![advance_group(300, PAYER, 3, ALICE, 5 * JTM)], vec![legacy.marker(3)]),
        // Below the fix, a JTMADV03-shaped group is an ordinary spend: its
        // output is no advance, for the replay as for a snapshot.
        (
            HB + 1,
            vec![advance_group_v3(300, PAYER, 5, ALICE, JTM)],
            vec![advance_marker_v3(5, &ALICE, JTM, &PAYER).unwrap()],
        ),
        (HB + 2, vec![], vec![]),
        (
            HB + 3,
            vec![advance_group_v3(300, BOB, 4, ALICE, 2 * JTM)],
            vec![advance_marker_v3(4, &ALICE, 2 * JTM, &BOB).unwrap()],
        ),
    ];
    for h in HB + 4..=HB + 8 {
        plan.push((h, vec![], vec![]));
    }
    let mut states = vec![state_at(HB - 1, known(&c0))];
    let mut slots: Vec<(Address, u64)> = Vec::new();
    for (h, groups, markers) in plan {
        let tip = states.last().unwrap().clone();
        let effect = validate_block_destination(&block_with(h, groups, vec![]), &tip, &rules, &keys)
            .unwrap_or_else(|e| panic!("block {h}: {e:?}"));
        let expected: Vec<AdvanceKey> = match h {
            // The legacy one: clock = the fix height; ends with fix + 3.
            _ if h == fix + 3 => vec![legacy.key(3)],
            // The one made at HB + 3: ends with HB + 6.
            _ if h == HB + 6 => vec![made.key(4)],
            _ => vec![],
        };
        assert_eq!(effect.advances.expired, expected, "block {h}");
        let mut next = tip.clone();
        next.apply(&effect, rules.release_retention_at(h)).unwrap();
        for (i, marker) in markers.iter().enumerate() {
            slots.push((*marker, at(h, i as u64)));
        }
        states.push(next);
    }
    let held = |h: u64| states[(h + 1 - HB) as usize].advances.clone();
    assert!(!held(HB + 1).holds_n(5), "an ordinary output below the fix");
    assert!(held(fix + 2).get(&legacy.key(3)).is_some());
    assert!(held(fix + 3).get(&legacy.key(3)).is_none());
    assert_eq!(held(fix + 3).outstanding_of(&PAYER), 0);
    assert_eq!(held(HB + 5).made(&made.key(4)), Some(HB + 3));
    assert!(held(HB + 6).is_empty());
    assert_eq!(held(HB + 6).outstanding_of(&BOB), 0);
    // Snapshot = replay, at every height; bytes; undo.
    for state in &states[1..] {
        let file = DestinationSnapshotFile {
            committee_updates: Vec::new(),
            ..state.snapshot_file_at(&keys, &rules).expect("a file")
        };
        let floor = alloc(rules.activation_height.unwrap() - 1).unwrap();
        let mut check = SnapshotDestinationCheck::new(&file, state.tip, floor, rules);
        for (owner, id) in slots.iter().filter(|(_, id)| id.div_ceil(10) <= state.tip) {
            check.observe_slot(owner, 0, *id);
        }
        let rebuilt = check
            .finish(alloc, &mut CommitteeKeyCache::default())
            .unwrap_or_else(|e| panic!("tip {}: {e:?}", state.tip));
        assert_eq!(rebuilt.advances, state.advances, "tip {}", state.tip);
        assert_eq!(DestinationState::decode(&state.encode()), Ok(state.clone()), "tip {}", state.tip);
        let version = state.encode()[0];
        let expected = if state.tip >= HB + 3 { DESTINATION_STATE_VERSION_FIX } else { DESTINATION_STATE_VERSION_ADVANCES };
        if state.tip <= HB + 6 + DESTINATION_UNDO_BLOCKS {
            assert_eq!(version, expected, "tip {}", state.tip);
        }
    }
    let mut s = states.last().unwrap().clone();
    for before in states.iter().rev().skip(1) {
        s = s.truncate_above(before.tip).unwrap().unwrap();
        assert_eq!(&s, before);
        assert_eq!(s.encode(), before.encode());
    }
}

/// ET-1: two burns of `n` = 7 — owners `a` and `b`, one amount, one advancer
/// — whose `JTMADV02` markers are the same 32 bytes: a 64-bit collision found
/// by a parallel rho search of 3 240 207 372 hashes (≈ 2³², 2 h 22 min on 5 cores,
/// `/opt/jetsam-v17-logs/FIXRC/collide/`). Below the fix a snapshot opens the
/// advance of `(7, a)` as one of `(7, b)` (the red test of the audit); under the
/// fix the advance's marker is `JTMADV03` (128 bits): the same lie is refused,
/// and the honest file installs to the replay's advance.
const COLLIDING_OWNERS: (Address, Address) = (Address([
    0xd8, 0x38, 0x82, 0x56, 0x21, 0x66, 0x1b, 0x9f, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
]), Address([
    0x2c, 0xaa, 0xbf, 0x78, 0x36, 0x58, 0x17, 0xa2, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
]));

#[test]
fn a_snapshot_cannot_open_an_advance_marker_with_another_burn() {
    use crate::consensus::destination::advance::{advance_marker, advance_marker_v3};
    let (a, b) = COLLIDING_OWNERS;
    assert_ne!(a, b);
    assert_eq!(
        advance_marker(7, &a, 5 * JTM, &PAYER),
        advance_marker(7, &b, 5 * JTM, &PAYER),
        "the pair collides under JTMADV02"
    );
    assert_ne!(advance_marker_v3(7, &a, 5 * JTM, &PAYER), advance_marker_v3(7, &b, 5 * JTM, &PAYER));
    // The JTMADV03 marker: `n << 36 | amount`, then 16 bytes of the hash of
    // the four fields under its own domain.
    let v3 = advance_marker_v3(7, &a, 5 * JTM, &PAYER).unwrap();
    let mut fields = [0u8; 80];
    fields[..8].copy_from_slice(&7u64.to_le_bytes());
    fields[8..40].copy_from_slice(&a.0);
    fields[40..48].copy_from_slice(&(5 * JTM).to_le_bytes());
    fields[48..].copy_from_slice(&PAYER.0);
    let c = jetsam_poseidon2b::native::poseidon2b_hash_bytes(
        b"JTM/CONSENSUS/V1.7/BASE-RETURN/ADVANCE/V3",
        &fields,
    );
    assert_eq!(&v3.0[..8], b"JTMADV03");
    assert_eq!(&v3.0[8..16], &(7u64 << 36 | 5 * JTM).to_le_bytes());
    assert_eq!(&v3.0[16..], &c[..16]);
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let rules = fixed_rules(&c0, HB);
    // The branch makes the advance of (7, a) under the fix.
    let parent = state_at(HB, known(&c0));
    let b1 = block_with(HB + 1, vec![advance_group_v3(300, PAYER, 7, a, 5 * JTM)], vec![]);
    let effect = validate_block_destination(&b1, &parent, &rules, &keys).expect("the advance");
    let mut state = parent.clone();
    state.apply(&effect, rules.release_retention_at(HB + 1)).unwrap();
    let slots = vec![(advance_marker_v3(7, &a, 5 * JTM, &PAYER).unwrap(), (HB + 1) * 10 - 9)];
    let install = |advances: Vec<(u64, AdvanceEntry)>| {
        let file = DestinationSnapshotFile {
            committee_updates: Vec::new(),
            window_releases: Vec::new(),
            advances,
            fast: Some(FastSnapshot::default()),
        };
        let floor = alloc(rules.activation_height.unwrap() - 1).unwrap();
        let mut check = SnapshotDestinationCheck::new(&file, HB + 1, floor, rules);
        for (owner, id) in &slots {
            check.observe_slot(owner, 0, *id);
        }
        check.finish(alloc, &mut CommitteeKeyCache::default())
    };
    let honest = install(vec![(7, entry_of(PAYER, a, 5 * JTM))]).expect("the honest file");
    assert_eq!(honest.advances, state.advances);
    assert!(matches!(
        install(vec![(7, entry_of(PAYER, b, 5 * JTM))]),
        Err(SnapshotDestinationError::Mismatch { .. })
    ));
}


// ---------------------------------------------------------------------------
// BRIDGE2 (D208): the test chain's second bridge, from its height on
// ---------------------------------------------------------------------------

/// The second bridge of these tests: another address, code and genesis than
/// [`prototype_bridge`], the same layout.
pub(super) fn second_bridge() -> L1BridgeParams {
    L1BridgeParams {
        address: [0x2b; 20],
        code_hash: [0xc2; 32],
        genesis_id: [0x2e; 32],
        ..prototype_bridge()
    }
}

/// Its first burn index in these tests.
pub(super) const SECOND_FIRST_BURN: u64 = 1_000;

/// `rules` with the second bridge from `h2` on.
pub(super) fn switched(rules: DestinationRules, h2: u64) -> DestinationRules {
    let table: &'static [BridgeRotation] = Box::leak(Box::new([BridgeRotation {
        height: h2,
        bridge: second_bridge(),
        first_burn: SECOND_FIRST_BURN,
        outstanding_ceil: Some(VAULT_OUTSTANDING_CEIL_MICRO),
        snapshot_minter: None,
    }]));
    DestinationRules {
        base_return: BaseReturnRules {
            bridge_rotations: table,
            ..rules.base_return
        },
        ..rules
    }
}

/// `rules` without their bridge table (what a build of before applies).
fn without_table(rules: DestinationRules) -> DestinationRules {
    DestinationRules {
        base_return: BaseReturnRules {
            bridge_rotations: &[],
            ..rules.base_return
        },
        ..rules
    }
}

/// Below the second bridge's height the first one is read, from it on the
/// second, for ever; the first burn index is the second bridge's from its
/// height on only.
#[test]
fn bridge2_the_return_reads_its_first_bridge_below_the_height_and_the_second_from_it() {
    let c0 = committee(1);
    let h2 = HEIGHT + 100;
    let rules = switched(base_rules(&c0), h2);
    for h in [HB, HEIGHT, h2 - 1] {
        assert_eq!(rules.effective_at(h).bridge, Some(prototype_bridge()), "at {h}");
        assert_eq!(rules.effective_at(h).first_burn(), 0, "at {h}");
        assert_eq!(rules.base_return.rotation_at(h), None, "at {h}");
    }
    for h in [h2, h2 + 1, u64::MAX] {
        assert_eq!(rules.effective_at(h).bridge, Some(second_bridge()), "at {h}");
        assert_eq!(rules.effective_at(h).first_burn(), SECOND_FIRST_BURN, "at {h}");
        assert_eq!(rules.base_return.bridge_at(h), Some(second_bridge()), "at {h}");
    }
    // Everything else read at a height is the same on both sides of it.
    let (below, above) = (rules.effective_at(h2 - 1), rules.effective_at(h2));
    assert_eq!(
        DestinationRules {
            bridge: above.bridge,
            ..below
        },
        above
    );
    // Below the return over Base, the table changes nothing either.
    assert_eq!(rules.effective_at(HB - 1), rules);
}

/// The history replays: below the second bridge's height every rule a block
/// is judged by is the one of a build without the table — on these test
/// rules, and on this build's own rules at every height below its second
/// bridge (all heights on a profile without one).
#[test]
fn bridge2_below_its_height_every_block_is_judged_by_the_rules_of_before() {
    let c0 = committee(1);
    let h2 = HEIGHT + 100;
    let rules = switched(base_rules(&c0), h2);
    for h in HB - 3..h2 {
        assert_eq!(
            without_table(rules.effective_at(h)),
            without_table(rules).effective_at(h),
            "at {h}"
        );
    }
    let consensus = DestinationRules::CONSENSUS;
    let end = crate::consensus::params::V1_7_BRIDGE2_HEIGHT.unwrap_or(20_000);
    for h in (0..end).chain([end.saturating_sub(1)]) {
        assert_eq!(
            without_table(consensus.effective_at(h)),
            without_table(consensus).effective_at(h),
            "at {h}"
        );
    }
    if crate::consensus::params::V1_7_BRIDGE2_HEIGHT.is_none() {
        assert!(consensus.base_return.bridge_rotations.is_empty());
        assert_eq!(consensus.effective_at(u64::MAX), without_table(consensus).effective_at(u64::MAX));
    }
}

/// From the second bridge's height on a release is read under the second
/// bridge only (the first's account proves nothing then), below it under the
/// first only.
#[test]
fn bridge2_a_release_is_read_under_the_bridge_of_its_blocks_height() {
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(SECOND_FIRST_BURN, ALICE, 5 * JTM);
    let on_first = base_world(&r, VALID, TIMES);
    let on_second = base_world_on(&second_bridge(), &r, VALID, TIMES);
    let first_block = base_release_block(HEIGHT, &r, ALICE, &c0, &on_first);
    let second_block = base_release_block(HEIGHT, &r, ALICE, &c0, &on_second);
    // The block at HEIGHT is the second bridge's first.
    let from = switched(base_rules(&c0), HEIGHT);
    assert!(matches!(
        validate_block_destination(&first_block, &parent, &from, &keys),
        Err(DestinationBlockError::BridgeAccount(_))
    ));
    let effect = validate_block_destination(&second_block, &parent, &from, &keys)
        .expect("under the second bridge");
    assert_eq!(effect.vault.releases, vec![(SECOND_FIRST_BURN, ALICE, r.amount)]);
    // The block at HEIGHT is the first bridge's last.
    let below = switched(base_rules(&c0), HEIGHT + 1);
    assert!(validate_block_destination(&first_block, &parent, &below, &keys).is_ok());
    assert!(matches!(
        validate_block_destination(&second_block, &parent, &below, &keys),
        Err(DestinationBlockError::BridgeAccount(_))
    ));
}

/// Under the second bridge no `n` below its first burn index is paid, even
/// where its word shows one (an index the first bridge gave: never another
/// burn's); its first index is.
#[test]
fn bridge2_no_index_below_the_second_bridges_first_burn_is_paid_under_it() {
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let from = switched(base_rules(&c0), HEIGHT);
    for n in [1, 3, SECOND_FIRST_BURN - 1] {
        let r = release(n, ALICE, 5 * JTM);
        let world = base_world_on(&second_bridge(), &r, VALID, TIMES);
        let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
        assert_eq!(
            validate_block_destination(&b, &parent, &from, &keys).map(|_| ()),
            Err(DestinationBlockError::BelowTheBridgesFirstBurn { n }),
            "n = {n}"
        );
    }
    for n in [SECOND_FIRST_BURN, SECOND_FIRST_BURN + 1] {
        let r = release(n, ALICE, 5 * JTM);
        let world = base_world_on(&second_bridge(), &r, VALID, TIMES);
        let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
        assert!(validate_block_destination(&b, &parent, &from, &keys).is_ok(), "n = {n}");
    }
    // Under the first bridge, no bound (the blocks of before).
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
    let below = switched(base_rules(&c0), HEIGHT + 1);
    assert!(validate_block_destination(&b, &parent, &below, &keys).is_ok());
}

/// A fast release is judged only under the bridge that paid it: under the
/// rules of a block below the switch, a release made below it (the first
/// bridge's) and not one made from it; from the switch on, the reverse.
#[test]
fn bridge2_a_fast_release_is_judged_only_under_the_bridge_that_paid_it() {
    let c0 = committee(1);
    let h2 = HEIGHT + 100;
    let rules = switched(base_rules(&c0), h2);
    let (below, above) = (rules.effective_at(h2 - 1), rules.effective_at(h2));
    for paid_at in [HB, HEIGHT, h2 - 1] {
        assert!(below.fast_record_under_this_bridge(paid_at, 0), "{paid_at}");
        assert!(!above.fast_record_under_this_bridge(paid_at, 0), "{paid_at}");
    }
    for paid_at in [h2, h2 + 1] {
        assert!(!below.fast_record_under_this_bridge(paid_at, 0), "{paid_at}");
        assert!(above.fast_record_under_this_bridge(paid_at, 0), "{paid_at}");
    }
    // without a table every fast release is the bridge's, as before
    let before = base_rules(&c0).effective_at(h2);
    assert!(before.fast_record_under_this_bridge(HEIGHT, 0) && before.fast_record_under_this_bridge(h2, 0));
}

/// The table's own rule: empty with a dormant height; else starting at it,
/// above the return, each bridge its own address, first burn ≥ 1.
#[test]
fn bridge2_the_bridge_table_sits_only_beside_its_height() {
    let first = Some(prototype_bridge());
    let rotation = |height, bridge, first_burn| BridgeRotation {
        height,
        bridge,
        first_burn,
        outstanding_ceil: Some(VAULT_OUTSTANDING_CEIL_MICRO),
        snapshot_minter: None,
    };
    let ok = [rotation(900, second_bridge(), 1_000_000)];
    assert!(bridge_rotations_are_valid(&[], first, Some(800), None));
    assert!(bridge_rotations_are_valid(&ok, first, Some(800), Some(900)));
    assert!(!bridge_rotations_are_valid(&ok, first, Some(800), None));
    assert!(!bridge_rotations_are_valid(&[], first, Some(800), Some(900)));
    assert!(!bridge_rotations_are_valid(&ok, first, Some(800), Some(901)));
    assert!(!bridge_rotations_are_valid(&ok, first, Some(900), Some(900)));
    assert!(!bridge_rotations_are_valid(&ok, first, None, Some(900)));
    assert!(!bridge_rotations_are_valid(
        &[rotation(900, prototype_bridge(), 1_000_000)],
        first,
        Some(800),
        Some(900)
    ));
    assert!(!bridge_rotations_are_valid(
        &[rotation(900, second_bridge(), 0)],
        first,
        Some(800),
        Some(900)
    ));
    let third = L1BridgeParams {
        address: [0x3c; 20],
        ..second_bridge()
    };
    let two = [
        rotation(900, second_bridge(), 1_000_000),
        rotation(950, third, 2_000_000),
    ];
    assert!(bridge_rotations_are_valid(&two, first, Some(800), Some(900)));
    let back = [
        rotation(900, second_bridge(), 1_000_000),
        rotation(900, third, 2_000_000),
    ];
    assert!(!bridge_rotations_are_valid(&back, first, Some(800), Some(900)));
    let same = [
        rotation(900, second_bridge(), 1_000_000),
        rotation(950, second_bridge(), 2_000_000),
    ];
    assert!(!bridge_rotations_are_valid(&same, first, Some(800), Some(900)));
}

/// Each profile's table: the test chain's second bridge from its height on
/// (its pins written at the switch: a deliberate edit of the constant and of
/// this test), none on the public network and the private rehearsal.
#[test]
fn bridge2_the_profiles_bridge_table() {
    let consensus = DestinationRules::CONSENSUS;
    assert_eq!(consensus.base_return.bridge_rotations, BASE_RETURN_BRIDGE_ROTATIONS);
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
                .collect()
        };
        let h2 = crate::consensus::params::V1_7_BRIDGE2_HEIGHT.expect("armed");
        assert_eq!(h2, 13_440);
        // BRIDGE3: the third bridge after it (`bridge3_the_profiles_bridge_table`).
        assert_eq!(BASE_RETURN_BRIDGE_ROTATIONS.len(), 2);
        let second = BASE_RETURN_BRIDGE_ROTATIONS[0];
        assert_eq!((second.height, second.first_burn), (h2, 1_000_000));
        assert_eq!(second.bridge, BASE_RETURN_BRIDGE2);
        assert_eq!(
            BASE_RETURN_BRIDGE2.address.to_vec(),
            hex(BRIDGE2_ADDRESS_HEX)
        );
        assert_eq!(
            BASE_RETURN_BRIDGE2.code_hash.to_vec(),
            hex(BRIDGE2_CODE_HASH_HEX)
        );
        assert_eq!(
            BASE_RETURN_BRIDGE2.genesis_id.to_vec(),
            hex(BRIDGE2_GENESIS_ID_HEX)
        );
        assert_eq!((BASE_RETURN_BRIDGE2.withdrawals_slot, BASE_RETURN_BRIDGE2.genesis_id_slot), (9, 13));
        assert_eq!(consensus.effective_at(h2 - 1).bridge, BASE_RETURN_BRIDGE);
        assert_eq!(consensus.effective_at(h2).bridge, Some(BASE_RETURN_BRIDGE2));
        assert_eq!(consensus.effective_at(h2).first_burn(), 1_000_000);
        // Above the tip of the re-target (18/11, 12 623) by a day at least.
        assert!(h2 >= 12_623 + 480);
        // The test chain's first bridge gave n = 1, 2, 3 (nextBurnIndex 4).
        assert!(second.first_burn > 3);
        // FIXEXT-CAP: TN1's bridge and BRIDGE2B's (code of b54fa07) keep their C-6 of 50 000 JTM.
        assert_eq!(second.outstanding_ceil, Some(VAULT_OUTSTANDING_CEIL_MICRO));
        assert_eq!(BASE_RETURN_BRIDGE_OUTSTANDING_CEIL, Some(VAULT_OUTSTANDING_CEIL_MICRO));
    }
    #[cfg(feature = "rehearsal-v1-7")]
    {
        assert!(BASE_RETURN_BRIDGE_ROTATIONS.is_empty());
        assert_eq!(crate::consensus::params::V1_7_BRIDGE2_HEIGHT, None);
    }
    // v1.7.4 (N1): the public network's second bridge at R, the old one's fast lane kept below N_G
    #[cfg(not(feature = "testnet"))]
    {
        let r = crate::consensus::params::V1_7_4_ACTIVATION_HEIGHT.expect("v1.7.4 is armed on the public network");
        assert_eq!(crate::consensus::params::V1_7_BRIDGE2_HEIGHT, Some(r));
        assert_eq!(BASE_RETURN_BRIDGE_ROTATIONS.len(), 1);
        let second = &BASE_RETURN_BRIDGE_ROTATIONS[0];
        assert_eq!(second.height, r);
        assert_eq!(second.bridge, BASE_RETURN_BRIDGE_V174);
        assert_ne!(second.bridge.address, BASE_RETURN_BRIDGE.expect("the first bridge").address);
        assert_eq!((second.bridge.withdrawals_slot, second.bridge.genesis_id_slot), (9, 13));
        // the first bridge gave n = 1, 2 (nextBurnIndex 3 on 15/12)
        assert_eq!(second.first_burn, 1_000_000);
        assert_eq!(second.outstanding_ceil, None);
        assert_eq!(second.snapshot_minter, Some(BASE_RETURN_V174_SNAPSHOT_MINTER));
    }
}

/// The pins of the test chain's second bridge, as the switch reads them: its
/// address and code hash (CREATE2 of `v3-mn5-bridge2b`, profile
/// `testnet-bridge2`, deployed on Base Sepolia on 18/11, block 60 534 248), and
/// its real genesis id (`initGenesis` at G = 12 782, read back on the contract).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE2_ADDRESS_HEX: &str = "7ba0229a5a04cfa5a827be3c749eaf442c1764d4";
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE2_CODE_HASH_HEX: &str = "baad551d9d3b7e2bd7dbde6f0748c13f2b6968dabeab0144c4088e1325c69c75";
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE2_GENESIS_ID_HEX: &str = "93f67b6955f7d4f184cb3333515ad9dfcaca57bb56ae81f62e792be5628a4c5b";

/// BRIDGE3 (19/11): the test chain's third bridge (the contract without C-6,
/// `v3-fixext` 9aac4fc, profile `testnet-bridge3`: J 13 200, F 13 600, first
/// burn 2 000 000) from its height on, after BRIDGE2B; V8 lifted from it on
/// (its pins written at the switch: a deliberate edit of the constant and of
/// this test).
#[test]
fn bridge3_the_profiles_bridge_table() {
    let consensus = DestinationRules::CONSENSUS;
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
                .collect()
        };
        let h2 = crate::consensus::params::V1_7_BRIDGE2_HEIGHT.expect("armed");
        let h3 = crate::consensus::params::V1_7_BRIDGE3_HEIGHT.expect("armed");
        assert_eq!(h3, 13_600);
        assert!(h3 > h2);
        assert_eq!(BASE_RETURN_BRIDGE_ROTATIONS.len(), 2);
        let (second, third) = (BASE_RETURN_BRIDGE_ROTATIONS[0], BASE_RETURN_BRIDGE_ROTATIONS[1]);
        assert_eq!((third.height, third.first_burn), (h3, 2_000_000));
        // above every n BRIDGE2B gives (from 1 000 000 on)
        assert!(third.first_burn > second.first_burn);
        assert_eq!(third.bridge, BASE_RETURN_BRIDGE3);
        assert_eq!(BASE_RETURN_BRIDGE3.address.to_vec(), hex(BRIDGE3_ADDRESS_HEX));
        assert_eq!(BASE_RETURN_BRIDGE3.code_hash.to_vec(), hex(BRIDGE3_CODE_HASH_HEX));
        assert_eq!(BASE_RETURN_BRIDGE3.genesis_id.to_vec(), hex(BRIDGE3_GENESIS_ID_HEX));
        assert_ne!(BASE_RETURN_BRIDGE3.genesis_id, [0; 32], "the genesis id read back after initGenesis");
        assert_eq!((BASE_RETURN_BRIDGE3.withdrawals_slot, BASE_RETURN_BRIDGE3.genesis_id_slot), (9, 13));
        assert_eq!(consensus.effective_at(h3 - 1).bridge, Some(BASE_RETURN_BRIDGE2));
        assert_eq!(consensus.effective_at(h3 - 1).first_burn(), 1_000_000);
        assert_eq!(consensus.effective_at(h3).bridge, Some(BASE_RETURN_BRIDGE3));
        assert_eq!(consensus.effective_at(h3).first_burn(), 2_000_000);
        // FIXEXT-CAP: its code has no C-6 (jetsam_bridge_xtest holds it to the deployment): V8 lifted from h3 on.
        assert_eq!(third.outstanding_ceil, None);
        assert_eq!(
            outstanding_ceil_lifted_at(BASE_RETURN_BRIDGE_OUTSTANDING_CEIL, BASE_RETURN_BRIDGE_ROTATIONS),
            Some(h3)
        );
    }
    #[cfg(not(all(feature = "testnet", not(feature = "rehearsal-v1-7"))))]
    {
        // no third bridge; the public network has its second only (v1.7.4)
        assert!(consensus.base_return.bridge_rotations.len() <= 1);
        assert_eq!(crate::consensus::params::V1_7_BRIDGE3_HEIGHT, None);
    }
}

/// The pins of the test chain's third bridge: its address and code hash
/// (CREATE2 of `v3-fixext` 9aac4fc, profile `testnet-bridge3`, deployed on Base
/// Sepolia on 19/11, block 60 843 869, code hash read back), and its real
/// genesis id (`initGenesis` read back on the contract).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE3_ADDRESS_HEX: &str = "3b1c5c35c52a8daba3c6f8b7481d2ee25e27a4ce";
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE3_CODE_HASH_HEX: &str = "caaeae5c02d77ad26ba49b7e2ce8d026f09aa063a0623e950114aa73bebebcfe";
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const BRIDGE3_GENESIS_ID_HEX: &str = "43688e071df1fd208385557ac66f8366408aa3e87c07570339bb13515e1b4cd0";

// ---------------------------------------------------------------------------
// FIXEXT E-1: Base is read under a recent L1 block
// ---------------------------------------------------------------------------

/// [`base_rules`] with the FIXEXT rules armed at `h`.
fn fixext_rules(c0: &Committee, h: Option<u64>) -> DestinationRules {
    let mut rules = base_rules(c0);
    rules.base_return.fixext_height = h;
    rules
}

#[test]
fn fixext_a_release_reads_base_under_an_l1_block_at_most_six_hours_old() {
    use crate::consensus::params::BASE_READ_MAX_AGE_SECONDS;
    let c0 = committee(1);
    let keys = keys_of(&[&c0]);
    let parent = state_at(HEIGHT - 1, known(&c0));
    let r = release(3, ALICE, 5 * JTM);
    let world = base_world(&r, VALID, TIMES);
    let at = |timestamp: u64| {
        let mut b = base_release_block(HEIGHT, &r, ALICE, &c0, &world);
        b.header.timestamp = timestamp;
        b
    };
    let armed = fixext_rules(&c0, Some(HEIGHT));
    // At the age bound (inclusive), and with a block time behind the L1's.
    for timestamp in [L1_TIME + BASE_READ_MAX_AGE_SECONDS, L1_TIME, L1_TIME - 600] {
        assert!(
            validate_block_destination(&at(timestamp), &parent, &armed, &keys).is_ok(),
            "{timestamp}"
        );
    }
    // One second older: refused (a blacklist after that L1 block would be
    // ignored).
    let stale = L1_TIME + BASE_READ_MAX_AGE_SECONDS + 1;
    assert_eq!(
        validate_block_destination(&at(stale), &parent, &armed, &keys),
        Err(DestinationBlockError::BaseReadTooOld {
            l1_time: L1_TIME,
            block_time: stale,
        })
    );
    // Below its height (and without it), the block of before: accepted.
    for rules in [fixext_rules(&c0, Some(HEIGHT + 1)), fixext_rules(&c0, None)] {
        assert!(validate_block_destination(&at(stale), &parent, &rules, &keys).is_ok());
        assert!(validate_block_destination(&at(L1_TIME + 30 * 86_400), &parent, &rules, &keys).is_ok());
    }
}

#[test]
fn fixext_the_heights_of_each_profile() {
    use crate::consensus::params::{
        fixext_schedule_is_valid, V1_7_BASE_RETURN_HEIGHT, V1_7_FIXEXT_HEIGHT,
    };
    // Public: the return's own height, never apart from it.
    assert!(fixext_schedule_is_valid(None, None, true));
    assert!(fixext_schedule_is_valid(Some(5), Some(5), true));
    assert!(!fixext_schedule_is_valid(Some(5), Some(6), true));
    assert!(!fixext_schedule_is_valid(Some(5), None, true));
    assert!(!fixext_schedule_is_valid(None, Some(5), true));
    // Elsewhere: dormant, or at or above the return.
    assert!(fixext_schedule_is_valid(Some(5), None, false));
    assert!(fixext_schedule_is_valid(Some(5), Some(5), false));
    assert!(fixext_schedule_is_valid(Some(5), Some(9), false));
    assert!(!fixext_schedule_is_valid(Some(5), Some(4), false));
    assert!(!fixext_schedule_is_valid(None, Some(5), false));
    // BRIDGE3: the test chain arms it at 13 500 (above its return, 8 982, and
    // below its third bridge, 13 600); the rehearsal keeps it dormant.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    assert_eq!(V1_7_FIXEXT_HEIGHT, Some(13_500));
    #[cfg(feature = "rehearsal-v1-7")]
    assert_eq!(V1_7_FIXEXT_HEIGHT, None);
    #[cfg(not(feature = "testnet"))]
    assert_eq!(V1_7_FIXEXT_HEIGHT, V1_7_BASE_RETURN_HEIGHT);
    assert!(fixext_schedule_is_valid(V1_7_BASE_RETURN_HEIGHT, V1_7_FIXEXT_HEIGHT, cfg!(not(feature = "testnet"))));
    assert_eq!(
        DestinationRules::CONSENSUS.base_return.fixext_height,
        V1_7_FIXEXT_HEIGHT
    );
}

#[test]
fn fixext_the_public_network_never_arms_v1_7_without_its_return() {
    // Dormant: always.
    assert!(public_arming_is_complete(None, None, false, false, false, false));
    // Armed: the return above J, its bridge, its anchor, both fast keys.
    assert!(public_arming_is_complete(Some(960), Some(1_920), true, true, true, true));
    assert!(!public_arming_is_complete(Some(960), None, true, true, true, true));
    assert!(!public_arming_is_complete(Some(960), Some(960), true, true, true, true));
    for missing in 0..4 {
        let mut pieces = [true; 4];
        pieces[missing] = false;
        assert!(!public_arming_is_complete(
            Some(960),
            Some(1_920),
            pieces[0],
            pieces[1],
            pieces[2],
            pieces[3]
        ));
    }
    // The test chain's own arming would pass it (its return is complete).
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    assert!(public_arming_is_complete(
        V1_7_ACTIVATION_HEIGHT,
        V1_7_BASE_RETURN_HEIGHT,
        BASE_RETURN_BRIDGE.is_some(),
        BASE_RETURN_ANCHOR.is_some(),
        crate::consensus::destination::fast::FAST_RELEASE_KEY.is_some(),
        crate::consensus::destination::fast::FAST_REVOKE_KEY.is_some(),
    ));
}

// ---------------------------------------------------------------------------
// FIXEXT-CAP (19/11): the outstanding ceiling is the bridge's
// ---------------------------------------------------------------------------

fn capped(height: u64, first_burn: u64, outstanding_ceil: Option<u64>) -> BridgeRotation {
    BridgeRotation {
        height,
        bridge: L1BridgeParams {
            address: [(height % 251) as u8; 20],
            ..second_bridge()
        },
        first_burn,
        outstanding_ceil,
        snapshot_minter: None,
    }
}

/// The ceilings of a table: each the contract's C-6 of 50 000 JTM (D123) or none, and once a bridge has none
/// no later one has one again (V8 lifted for good: the vault may by then hold more than any ceiling).
#[test]
fn fixextcap_a_tables_ceilings_are_c6_or_none_and_never_come_back() {
    const C: Option<u64> = Some(VAULT_OUTSTANDING_CEIL_MICRO);
    assert!(outstanding_ceils_are_valid(C, &[]));
    assert!(outstanding_ceils_are_valid(None, &[]));
    assert!(outstanding_ceils_are_valid(C, &[capped(900, 10, C), capped(950, 20, None)]));
    assert!(outstanding_ceils_are_valid(C, &[capped(900, 10, None), capped(950, 20, None)]));
    assert!(outstanding_ceils_are_valid(None, &[capped(900, 10, None)]));
    assert!(!outstanding_ceils_are_valid(None, &[capped(900, 10, C)]));
    assert!(!outstanding_ceils_are_valid(C, &[capped(900, 10, None), capped(950, 20, C)]));
    assert!(!outstanding_ceils_are_valid(Some(10_000 * MICRO_PER_JTM), &[]));
    assert!(!outstanding_ceils_are_valid(C, &[capped(900, 10, Some(1))]));
}

/// V8 is lifted from the height of the first bridge without C-6: `Some(0)` when the network's first has none,
/// none while every bridge has one.
#[test]
fn fixextcap_v8_is_lifted_at_the_first_bridge_without_a_ceiling() {
    const C: Option<u64> = Some(VAULT_OUTSTANDING_CEIL_MICRO);
    assert_eq!(outstanding_ceil_lifted_at(C, &[]), None);
    assert_eq!(outstanding_ceil_lifted_at(None, &[]), Some(0));
    assert_eq!(outstanding_ceil_lifted_at(None, &[capped(900, 10, None)]), Some(0));
    assert_eq!(outstanding_ceil_lifted_at(C, &[capped(900, 10, C)]), None);
    assert_eq!(outstanding_ceil_lifted_at(C, &[capped(900, 10, C), capped(950, 20, None)]), Some(950));
    assert_eq!(outstanding_ceil_lifted_at(C, &[capped(900, 10, None), capped(950, 20, None)]), Some(900));
}

/// Each profile: the public network's bridge has no C-6 (the contract of v3-fixext from FIXEXT-CAP on, the one
/// its vector in jetsam_bridge_xtest is), the test chain's bridges keep theirs (TN1's, BRIDGE2B's) until a
/// bridge without one is added to its table, the rehearsal keeps V8.
#[test]
fn fixextcap_each_profiles_ceilings() {
    #[cfg(not(feature = "testnet"))]
    {
        assert_eq!(BASE_RETURN_BRIDGE_OUTSTANDING_CEIL, None);
        assert!(BASE_RETURN_BRIDGE_ROTATIONS.iter().all(|r| r.outstanding_ceil.is_none()));
    }
    #[cfg(feature = "testnet")]
    assert_eq!(BASE_RETURN_BRIDGE_OUTSTANDING_CEIL, Some(VAULT_OUTSTANDING_CEIL_MICRO));
    // BRIDGE3: the test chain's third bridge (the contract without C-6) has none; BRIDGE2B keeps its own.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    assert_eq!(
        BASE_RETURN_BRIDGE_ROTATIONS.iter().map(|r| r.outstanding_ceil).collect::<Vec<_>>(),
        [Some(VAULT_OUTSTANDING_CEIL_MICRO), None]
    );
    #[cfg(feature = "rehearsal-v1-7")]
    assert!(BASE_RETURN_BRIDGE_ROTATIONS.is_empty());
    assert!(outstanding_ceils_are_valid(BASE_RETURN_BRIDGE_OUTSTANDING_CEIL, BASE_RETURN_BRIDGE_ROTATIONS));
}

/// v1.7.4 (security review F2, 17/12): a public build refuses the fork-v174 rehearsal's second bridge — the flag, its
/// address, its genesis id or its minter, each one alone — and an unfilled genesis id; it takes other values.
#[test]
fn v174_public_values_refuse_every_trace_of_the_fork_rehearsal() {
    let public = L1BridgeParams { address: [0x11; 20], code_hash: [0x22; 32], withdrawals_slot: 9, genesis_id_slot: 13, genesis_id: [0x33; 32] };
    let minter = [0x44; 20];
    assert!(v174_values_are_public(false, &public, &minter), "G0's values (here made up, none of the fork's)");
    assert!(!v174_values_are_public(true, &public, &minter), "the flag still true");
    assert!(!v174_values_are_public(false, &L1BridgeParams { address: FORK_V174_BRIDGE_ADDRESS, ..public }, &minter), "fork address");
    assert!(!v174_values_are_public(false, &L1BridgeParams { genesis_id: FORK_V174_GENESIS_ID, ..public }, &minter), "fork genesis id");
    assert!(!v174_values_are_public(false, &public, &FORK_V174_SNAPSHOT_MINTER), "fork minter");
    assert!(!v174_values_are_public(false, &L1BridgeParams { genesis_id: [0; 32], ..public }, &minter), "genesis id not filled");
}
