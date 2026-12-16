// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The activations this build applies, as one record (D171, D176, 11
//! November 2026): a relayer and a robot built before a rule of the nodes
//! read the nodes' blocks otherwise than the nodes accept them (`BadMarker`,
//! then `ReleasesDoNotMatchMarkers`), and nothing said so at their start. A
//! node publishes this record (`jetsam_getActivations`); a guardian program
//! compares it with its own build's (this same function) before it uses the
//! node.
//!
//! Every field is read from the rules the node's validation reads
//! ([`DestinationRules::current`], [`ClientObjectRules::current`],
//! [`GuardianRules::current`], [`network_id`]), never from a copy of their
//! constants: what is published is what is applied.

use serde::Serialize;

use crate::consensus::client_objects::ClientObjectRules;
use crate::consensus::destination::state::DestinationRules;
use crate::consensus::guardian::{network_id, GuardianRules};
use crate::consensus::vault::VaultRules;

/// The activations of a build. Byte fields in lowercase hex without `0x`; a
/// height or a key `null` while dormant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Activations {
    /// The network: the id of this build's genesis block.
    pub network: String,
    /// v1.5: from it on, a block's client object section
    /// ([`ClientObjectRules`]; the block decoder reads it).
    pub v1_5_height: Option<u64>,
    /// `J`: v1.7, the destination section and the vault
    /// ([`DestinationRules`]).
    pub v1_7_height: Option<u64>,
    /// `F`: deposits only in blocks above it (V4-d).
    pub deposits_from_height: Option<u64>,
    /// The bridge vault's address (32 bytes).
    pub vault: String,
    /// D123: the first height whose blocks are judged under D123's caps
    /// ([`VaultRules::at`]): 0 on a chain without caps of before, `null`
    /// while a chain's caps height is not chosen (the caps of before at
    /// every height).
    pub vault_caps_height: Option<u64>,
    /// `H`: the return over Base and its fast lane.
    pub base_return_height: Option<u64>,
    /// The bridge the return over Base reads from `H` on (20 bytes).
    pub base_return_bridge: Option<String>,
    /// The fast lane's relay key (48 bytes), in force from `H` on.
    pub fast_release_key: Option<String>,
    /// The fast lane's cold revocation key (48 bytes).
    pub fast_revoke_key: Option<String>,
    /// FIXRC (AUDIT-FINAL2 ET-1, ET-2): from it on, the advance's marker is
    /// `JTMADV03`, a block makes at most 4 advances and an advance lives
    /// 14 400 blocks ([`crate::consensus::destination::advance::AdvanceRules`]).
    pub return_fix_height: Option<u64>,
    /// FIXRC RC-3: the fast lane's keys by height, when re-armed (absent
    /// while the keys of `H` are the only ones).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fast_key_rotations: Vec<FastKeyRotationRecord>,
    /// FIXRC RC-3: the heights from which other pins of Base's contracts are
    /// in force (absent while the pins of `H` are the only ones).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub base_pin_rotations: Vec<u64>,
    /// BRIDGE2 (D208): the bridges the return over Base reads after
    /// `base_return_bridge`, each from its height on, with its pins and its
    /// first burn index (absent while `base_return_bridge` is the only one).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub base_return_bridge_rotations: Vec<BridgeRotationRecord>,
    /// The guardian rules' v1.7 height ([`GuardianRules`]).
    pub guardian_height: Option<u64>,
    /// `J_D`: the guardians' delegation height.
    pub delegation_height: Option<u64>,
    /// The guardians' group key (48 bytes), none until a ceremony arms it:
    /// the first of `guardian_keys`.
    pub guardian_group_key: Option<String>,
    /// FIXEXT E-2: the guardians' keys by height, each with the L1 bridge its
    /// attestations name (absent while there is none).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub guardian_keys: Vec<GuardianKeyRecord>,
    /// FIXEXT (E-1): from it on, Base is read under a recent L1 block (absent
    /// while dormant; on the public network, `base_return_height`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fixext_height: Option<u64>,
}

impl Activations {
    /// This build's: the rules its validation reads, now.
    pub fn current() -> Self {
        Self::of(
            &DestinationRules::current(),
            &ClientObjectRules::current(),
            &GuardianRules::current(),
            network_id(),
        )
    }

    /// The record of these rules on the network whose genesis block id is
    /// `network`.
    pub fn of(
        destination: &DestinationRules,
        client: &ClientObjectRules,
        guardian: &GuardianRules,
        network: [u8; 32],
    ) -> Self {
        let base_return = &destination.base_return;
        Self {
            network: hex(&network),
            v1_5_height: client.activation_height,
            v1_7_height: destination.activation_height,
            deposits_from_height: destination.vault.deposits_from_height,
            vault: hex(&destination.vault.vault.0),
            vault_caps_height: vault_caps_height(&destination.vault),
            base_return_height: base_return.activation_height,
            base_return_bridge: base_return
                .activation_height
                .and_then(|h| destination.effective_at(h).bridge)
                .map(|bridge| hex(&bridge.address)),
            fast_release_key: base_return.fast.release_key.map(|key| hex(&key)),
            fast_revoke_key: base_return.fast.revoke_key.map(|key| hex(&key)),
            return_fix_height: base_return.advance.fix_height,
            fast_key_rotations: base_return
                .fast
                .rotations
                .iter()
                .map(|rotation| FastKeyRotationRecord {
                    height: rotation.height,
                    release_key: rotation.release_key.map(|key| hex(&key)),
                    revoke_key: rotation.revoke_key.map(|key| hex(&key)),
                })
                .collect(),
            base_pin_rotations: base_return.base.rotations.iter().map(|(h, _)| *h).collect(),
            base_return_bridge_rotations: base_return
                .bridge_rotations
                .iter()
                .map(|r| BridgeRotationRecord {
                    height: r.height,
                    address: hex(&r.bridge.address),
                    code_hash: hex(&r.bridge.code_hash),
                    genesis_id: hex(&r.bridge.genesis_id),
                    first_burn: r.first_burn,
                    no_outstanding_ceil: r.outstanding_ceil.is_none(),
                })
                .collect(),
            guardian_height: guardian.activation_height,
            delegation_height: guardian.delegation_height,
            guardian_group_key: guardian.keys.first().map(|epoch| hex(&epoch.key)),
            guardian_keys: guardian
                .keys
                .iter()
                .map(|epoch| GuardianKeyRecord {
                    height: epoch.height,
                    key: hex(&epoch.key),
                    l1_bridge: hex(&epoch.l1_bridge),
                })
                .collect(),
            fixext_height: base_return.fixext_height,
        }
    }
}

/// One re-arming of the fast lane (FIXRC RC-3): its height and keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FastKeyRotationRecord {
    pub height: u64,
    pub release_key: Option<String>,
    pub revoke_key: Option<String>,
}

/// One guardian key (FIXEXT E-2): its height, key (48 bytes) and L1 bridge
/// (20 bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GuardianKeyRecord {
    pub height: u64,
    pub key: String,
    pub l1_bridge: String,
}

/// One later bridge of the return over Base (BRIDGE2): its height, its pins
/// (20 and 32 bytes hex) and its first burn index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BridgeRotationRecord {
    pub height: u64,
    pub address: String,
    pub code_hash: String,
    pub genesis_id: String,
    pub first_burn: u64,
    /// FIXEXT-CAP: `true` for a bridge whose contract has no outstanding
    /// ceiling (C-6; V8 not applied from its height on); absent for one that
    /// has (every bridge of before: their record is unchanged).
    #[serde(skip_serializing_if = "is_false")]
    pub no_outstanding_ceil: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// D123's caps height of `vault` ([`Activations::vault_caps_height`]).
fn vault_caps_height(vault: &VaultRules) -> Option<u64> {
    match vault.legacy {
        None => Some(0),
        Some(legacy) => legacy.raised_at,
    }
}

/// Lowercase hex, no `0x`.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consensus::client_objects::test_rules as client_rules;
    use crate::consensus::destination::l1_read::L1BridgeParams;
    use crate::consensus::destination::state::test_rules as destination_rules;
    use crate::consensus::guardian::test_rules as guardian_rules;
    use crate::consensus::vault::LegacyVaultCaps;

    fn hex_of(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Each field is the one of the rules the node's validation reads now.
    #[test]
    fn the_activations_are_the_rules_the_validation_reads() {
        let (d, c, g) = (
            DestinationRules::current(),
            ClientObjectRules::current(),
            GuardianRules::current(),
        );
        let a = Activations::current();
        assert_eq!(a.network, hex_of(&network_id()));
        assert_eq!(a.v1_5_height, c.activation_height);
        assert_eq!(a.v1_7_height, d.activation_height);
        assert_eq!(a.deposits_from_height, d.vault.deposits_from_height);
        assert_eq!(a.vault, hex_of(&d.vault.vault.0));
        assert_eq!(a.base_return_height, d.base_return.activation_height);
        assert_eq!(
            a.base_return_bridge,
            d.base_return
                .activation_height
                .and_then(|h| d.effective_at(h).bridge)
                .map(|b| hex_of(&b.address))
        );
        assert_eq!(
            a.fast_release_key,
            d.base_return.fast.release_key.map(|k| hex_of(&k))
        );
        assert_eq!(
            a.fast_revoke_key,
            d.base_return.fast.revoke_key.map(|k| hex_of(&k))
        );
        assert_eq!(a.guardian_height, g.activation_height);
        assert_eq!(a.delegation_height, g.delegation_height);
        assert_eq!(a.guardian_group_key, g.keys.first().map(|k| hex_of(&k.key)));
        assert_eq!(a.guardian_keys.len(), g.keys.len());
        assert_eq!(a.fixext_height, d.base_return.fixext_height);
        assert_eq!(a.return_fix_height, d.base_return.advance.fix_height);
        assert_eq!(a.fast_key_rotations.len(), d.base_return.fast.rotations.len());
        assert_eq!(a.base_pin_rotations.len(), d.base_return.base.rotations.len());
        assert_eq!(
            a.base_return_bridge_rotations.len(),
            d.base_return.bridge_rotations.len()
        );
        assert_eq!(a, Activations::of(&d, &c, &g, network_id()));
    }

    /// BRIDGE2: each later bridge is published with its height, its pins and
    /// its first burn index; none, and the record keeps the fields of before
    /// (a robot of before reads a node without a second bridge).
    #[test]
    fn bridge2_the_later_bridges_are_published_with_their_height_pins_and_first_burn() {
        use crate::consensus::destination::state::BridgeRotation;
        let (c, g) = (ClientObjectRules::CONSENSUS, GuardianRules::consensus());
        let mut d = DestinationRules::CONSENSUS;
        d.base_return.bridge_rotations = &[];
        let v = serde_json::to_value(Activations::of(&d, &c, &g, [0; 32])).unwrap();
        assert!(v.get("base_return_bridge_rotations").is_none());
        d.base_return.activation_height = Some(1_000);
        d.base_return.bridge = Some(L1BridgeParams {
            address: [0x11; 20],
            code_hash: [0; 32],
            withdrawals_slot: 9,
            genesis_id_slot: 13,
            genesis_id: [0; 32],
        });
        d.base_return.bridge_rotations = &[BridgeRotation {
            height: 2_000,
            bridge: L1BridgeParams {
                address: [0x22; 20],
                code_hash: [0x33; 32],
                withdrawals_slot: 9,
                genesis_id_slot: 13,
                genesis_id: [0x44; 32],
            },
            first_burn: 1_000_000,
            outstanding_ceil: Some(crate::consensus::vault::VAULT_OUTSTANDING_CEIL_MICRO),
            snapshot_minter: None,
        }];
        let a = Activations::of(&d, &c, &g, [0; 32]);
        // The bridge of `H` stays the first one; the second is in the table.
        assert_eq!(a.base_return_bridge, Some("11".repeat(20)));
        assert_eq!(
            a.base_return_bridge_rotations,
            vec![BridgeRotationRecord {
                height: 2_000,
                address: "22".repeat(20),
                code_hash: "33".repeat(32),
                genesis_id: "44".repeat(32),
                first_burn: 1_000_000,
                no_outstanding_ceil: false,
            }]
        );
        let v = serde_json::to_value(&a).unwrap();
        assert_eq!(v["base_return_bridge_rotations"][0]["height"], serde_json::json!(2_000));
        assert_eq!(v["base_return_bridge_rotations"][0]["first_burn"], serde_json::json!(1_000_000));
    }

    /// FIXEXT-CAP: a bridge with C-6 (every bridge of before) is published with exactly the five fields of
    /// before (the record, and its digest, unchanged); one without is published with
    /// `"no_outstanding_ceil": true` (V8 not applied from its height on).
    #[test]
    fn fixextcap_a_bridge_without_a_ceiling_says_so_one_with_is_published_as_before() {
        use crate::consensus::destination::state::BridgeRotation;
        let (c, g) = (ClientObjectRules::CONSENSUS, GuardianRules::consensus());
        let mut d = DestinationRules::CONSENSUS;
        d.base_return.activation_height = Some(1_000);
        let bridge = |byte| L1BridgeParams {
            address: [byte; 20],
            code_hash: [0; 32],
            withdrawals_slot: 9,
            genesis_id_slot: 13,
            genesis_id: [0; 32],
        };
        d.base_return.bridge = Some(bridge(0x11));
        d.base_return.bridge_rotations = Box::leak(Box::new([
            BridgeRotation {
                height: 2_000,
                bridge: L1BridgeParams { address: [0x22; 20], ..bridge(0) },
                first_burn: 1_000_000,
                outstanding_ceil: Some(crate::consensus::vault::VAULT_OUTSTANDING_CEIL_MICRO),
                snapshot_minter: None,
            },
            BridgeRotation {
                height: 3_000,
                bridge: L1BridgeParams { address: [0x33; 20], ..bridge(0) },
                first_burn: 2_000_000,
                outstanding_ceil: None,
                snapshot_minter: None,
            },
        ]));
        let v = serde_json::to_value(Activations::of(&d, &c, &g, [0; 32])).unwrap();
        let keys = |i: usize| -> Vec<String> {
            let mut k: Vec<String> = v["base_return_bridge_rotations"][i].as_object().unwrap().keys().cloned().collect();
            k.sort();
            k
        };
        assert_eq!(keys(0), ["address", "code_hash", "first_burn", "genesis_id", "height"]);
        assert_eq!(keys(1), ["address", "code_hash", "first_burn", "genesis_id", "height", "no_outstanding_ceil"]);
        assert_eq!(v["base_return_bridge_rotations"][1]["no_outstanding_ceil"], serde_json::json!(true));
    }

    /// Rules a test installs on its thread (other heights, keys, bridge) are
    /// what is published: the record follows the rules, never a copy of
    /// their constants.
    #[test]
    fn rules_installed_by_a_test_are_what_is_published() {
        let mut d = DestinationRules::CONSENSUS;
        d.activation_height = Some(320);
        d.vault.activation_height = Some(320);
        d.vault.deposits_from_height = Some(864);
        d.vault.vault = jetsam_poseidon2b::primitives::Address([0x31; 32]);
        d.vault.legacy = Some(LegacyVaultCaps {
            raised_at: Some(900),
            max_deposit: 1,
            window_cap: 1,
            outstanding_ceil: 1,
        });
        d.base_return.activation_height = Some(1_000);
        d.base_return.bridge = Some(L1BridgeParams {
            address: [0x42; 20],
            code_hash: [0; 32],
            withdrawals_slot: 0,
            genesis_id_slot: 0,
            genesis_id: [0; 32],
        });
        d.base_return.fast.release_key = Some([0x07; 48]);
        d.base_return.fast.revoke_key = Some([0x08; 48]);
        let _d = destination_rules::install(d);
        let mut c = ClientObjectRules::CONSENSUS;
        c.activation_height = Some(36);
        let _c = client_rules::install(c);
        let mut g = GuardianRules::consensus();
        g.activation_height = Some(321);
        g.delegation_height = Some(640);
        g.keys = &[crate::consensus::guardian::GuardianKeyEpoch {
            height: 321,
            key: [0x09; 48],
            l1_bridge: [0x0a; 20],
        }];
        let _g = guardian_rules::install(g);

        let a = Activations::current();
        assert_eq!(a.network, hex_of(&network_id()));
        assert_eq!(a.v1_5_height, Some(36));
        assert_eq!(
            (a.v1_7_height, a.deposits_from_height),
            (Some(320), Some(864))
        );
        assert_eq!(a.vault, "31".repeat(32));
        assert_eq!(a.vault_caps_height, Some(900));
        assert_eq!(a.base_return_height, Some(1_000));
        assert_eq!(a.base_return_bridge, Some("42".repeat(20)));
        assert_eq!(a.fast_release_key, Some("07".repeat(48)));
        assert_eq!(a.fast_revoke_key, Some("08".repeat(48)));
        assert_eq!(
            (a.guardian_height, a.delegation_height),
            (Some(321), Some(640))
        );
        assert_eq!(a.guardian_group_key, Some("09".repeat(48)));
        assert_eq!(
            a.guardian_keys,
            vec![GuardianKeyRecord {
                height: 321,
                key: "09".repeat(48),
                l1_bridge: "0a".repeat(20),
            }]
        );
    }

    /// The bridge the return over Base reads from `H` on: its own, else the
    /// v1.7 one (`DestinationRules::effective_at`); none while `H` is not
    /// armed, whatever the rules carry.
    #[test]
    fn the_return_bridge_is_the_one_in_force_from_h_on() {
        let bridge = |byte: u8| L1BridgeParams {
            address: [byte; 20],
            code_hash: [0; 32],
            withdrawals_slot: 0,
            genesis_id_slot: 0,
            genesis_id: [0; 32],
        };
        let (c, g) = (ClientObjectRules::CONSENSUS, GuardianRules::consensus());
        let mut d = DestinationRules::CONSENSUS;
        d.bridge = Some(bridge(0x11));
        d.base_return.bridge = None;
        d.base_return.activation_height = Some(1_000);
        assert_eq!(
            Activations::of(&d, &c, &g, [0; 32]).base_return_bridge,
            Some("11".repeat(20))
        );
        d.base_return.bridge = Some(bridge(0x22));
        assert_eq!(
            Activations::of(&d, &c, &g, [0; 32]).base_return_bridge,
            Some("22".repeat(20))
        );
        d.base_return.activation_height = None;
        assert_eq!(
            Activations::of(&d, &c, &g, [0; 32]).base_return_bridge,
            None
        );
    }

    /// D123: 0 on a chain without caps of before; the caps height chosen, or
    /// `null` while it is not (the caps of before at every height).
    #[test]
    fn the_caps_height_says_from_which_block_d123_caps_apply() {
        let mut v = VaultRules::current();
        v.legacy = None;
        assert_eq!(vault_caps_height(&v), Some(0));
        let legacy = |raised_at| LegacyVaultCaps {
            raised_at,
            max_deposit: 1,
            window_cap: 1,
            outstanding_ceil: 1,
        };
        v.legacy = Some(legacy(None));
        assert_eq!(vault_caps_height(&v), None);
        v.legacy = Some(legacy(Some(8_910)));
        assert_eq!(vault_caps_height(&v), Some(8_910));
        // what `VaultRules::at` applies on either side of it
        assert_ne!(
            v.at(8_909).max_deposit,
            VaultRules { legacy: None, ..v }.max_deposit
        );
        assert_eq!(
            v.at(8_910).max_deposit,
            VaultRules { legacy: None, ..v }.max_deposit
        );
    }

    /// The test chain's record: its genesis, `J` = 8 160, `F` = 8 704, `H` =
    /// 8 982 and the relay key of update n°2 (FAST_ARMING.txt).
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    #[test]
    fn the_test_chain_publishes_its_v1_7_clock_its_return_over_base_and_its_relay_key() {
        let a = Activations::current();
        assert_eq!(
            a.network,
            "d9d156ee35e725cf6b133216809c1b0f165d1120c9cf42cc2bfeb0ef9031ee85"
        );
        assert_eq!(
            (a.v1_7_height, a.deposits_from_height, a.base_return_height),
            (Some(8_160), Some(8_704), Some(8_982))
        );
        assert_eq!(
            a.fast_release_key.as_deref(),
            Some(
                "80745c70916a6fb2d759fdb13f313882bada31e770fa460f27e79c4475ad4bd5\
                 f92126e7e8973c265f9fb25cdf574ff8"
            )
        );
        assert!(a.fast_revoke_key.is_some() && a.fast_revoke_key != a.fast_release_key);
        assert_eq!(a.vault_caps_height, jetsam_vault_rule::TESTNET_CAPS_HEIGHT);
        assert_eq!(a.guardian_height, Some(8_160));
        // FIXRC: the fix height (proposed; the operator fixes it at
        // deployment), no rotation of the keys or the pins.
        assert_eq!(a.return_fix_height, crate::consensus::params::V1_7_RETURN_FIX_HEIGHT);
        assert!(a.return_fix_height.is_some_and(|h| h > 10_351));
        assert!(a.fast_key_rotations.is_empty() && a.base_pin_rotations.is_empty());
        // BRIDGE2: TN1's bridge from H on, the second bridge from its height.
        assert_eq!(
            a.base_return_bridge.as_deref(),
            Some("5221245deb99771dd76ccf785fd39a5d4f692254")
        );
        let h2 = crate::consensus::params::V1_7_BRIDGE2_HEIGHT.expect("armed on the test chain");
        // BRIDGE3: the third bridge after it.
        assert_eq!(a.base_return_bridge_rotations.len(), 2);
        let second = &a.base_return_bridge_rotations[0];
        let pinned = crate::consensus::destination::state::BASE_RETURN_BRIDGE2;
        assert_eq!(
            (second.height, second.first_burn),
            (h2, 1_000_000)
        );
        assert_eq!(second.address, hex_of(&pinned.address));
        assert_eq!(second.code_hash, hex_of(&pinned.code_hash));
        assert_eq!(second.genesis_id, hex_of(&pinned.genesis_id));
        // FIXEXT-CAP: BRIDGE2B keeps C-6, its record is the one of before: the five fields of before.
        assert!(!second.no_outstanding_ceil);
        let v = serde_json::to_value(&a).unwrap();
        let mut keys: Vec<&String> = v["base_return_bridge_rotations"][0].as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["address", "code_hash", "first_burn", "genesis_id", "height"]);
        // BRIDGE3: the third bridge (no C-6) from its height on, published with `no_outstanding_ceil: true` (the
        // record, hence its digest, changes with it: wanted).
        let h3 = crate::consensus::params::V1_7_BRIDGE3_HEIGHT.expect("armed on the test chain");
        let third = &a.base_return_bridge_rotations[1];
        let pinned3 = crate::consensus::destination::state::BASE_RETURN_BRIDGE3;
        assert_eq!((third.height, third.first_burn), (h3, 2_000_000));
        assert_eq!(third.address, "3b1c5c35c52a8daba3c6f8b7481d2ee25e27a4ce");
        assert_eq!(third.address, hex_of(&pinned3.address));
        assert_eq!(third.code_hash, hex_of(&pinned3.code_hash));
        assert_eq!(third.genesis_id, hex_of(&pinned3.genesis_id));
        assert!(third.no_outstanding_ceil);
        assert_eq!(v["base_return_bridge_rotations"][1]["no_outstanding_ceil"], serde_json::json!(true));
        // BRIDGE3: FIXEXT armed on the test chain at 13 500, published.
        assert_eq!(a.fixext_height, Some(13_500));
        assert_eq!(v["fixext_height"], serde_json::json!(13_500));
    }

    /// The public network's record: its genesis, v1.7 armed with the operator
    /// (26/11/2026): J 61 440, F = H = 62 880, its bridge on Base and the fast
    /// lane's two keys; the guardians from J, delegation from J + 15 360, no
    /// group key yet (the mainnet ceremony).
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn the_public_network_publishes_its_armed_v1_7() {
        let a = Activations::current();
        assert_eq!(
            a.network,
            "6e592c07be6fd1b4259eeacbf4eb7eb2948a77f1d02626a12fdab42c448c5f44"
        );
        assert_eq!(a.v1_5_height, Some(38_400));
        assert_eq!(
            (a.v1_7_height, a.deposits_from_height, a.base_return_height),
            (Some(61_440), Some(62_880), Some(62_880))
        );
        assert_eq!(
            a.fast_release_key.as_deref(),
            Some("89e5abece0a938dfda69785d3bbf84ce2ac62938d653def88a43e3bc3111a9d8d306295d1c76e8c8b51ff0bd25c47b6e")
        );
        assert_eq!(
            a.fast_revoke_key.as_deref(),
            Some("b9cd52c4221ca1cb26cfc5fccb29d2bd9b17f71bfb00c2f91c7d4afa4eedce993eb67f98a176cf90c3ee7bde7a4329f1")
        );
        assert_eq!(
            a.base_return_bridge.as_deref(),
            Some("d9caa158dcec2947c5429eafbe561a36a958f74b")
        );
        assert_eq!(
            (a.guardian_height, a.delegation_height, a.guardian_group_key),
            (Some(61_440), Some(61_440 + 15_360), None)
        );
        assert_eq!(a.vault_caps_height, Some(0));
        assert_eq!(a.return_fix_height, Some(62_880));
        assert_eq!(a.fixext_height, Some(62_880));
        // v1.7.4 (N1): the second bridge at R, published with its pins
        let r = crate::consensus::params::V1_7_4_ACTIVATION_HEIGHT.expect("armed");
        assert_eq!(a.base_return_bridge_rotations.len(), 1);
        let second = &a.base_return_bridge_rotations[0];
        assert_eq!((second.height, second.first_burn, second.no_outstanding_ceil), (r, 1_000_000, true));
        let b = crate::consensus::destination::state::BASE_RETURN_BRIDGE_V174;
        assert_eq!(second.address, super::hex(&b.address));
        assert_eq!(second.code_hash, super::hex(&b.code_hash));
    }

    /// On the wire: one JSON object of these named fields, heights as
    /// numbers or `null`, bytes as lowercase hex.
    #[test]
    fn the_record_is_one_json_object_of_named_fields() {
        let mut d = DestinationRules::CONSENSUS;
        d.base_return.fast.release_key = Some([0xab; 48]);
        // BRIDGE2: the test chain's table is published apart (its own test).
        d.base_return.bridge_rotations = &[];
        // BRIDGE3: so is the test chain's FIXEXT height (absent while dormant).
        d.base_return.fixext_height = None;
        let a = Activations::of(
            &d,
            &ClientObjectRules::CONSENSUS,
            &GuardianRules::consensus(),
            [0xcd; 32],
        );
        let v = serde_json::to_value(&a).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        // v1.7.2: a build that arms it publishes the height its rotation of
        // Base's pins is in force from (absent while dormant).
        let v1_7_2 = crate::consensus::params::V1_7_2_ACTIVATION_HEIGHT;
        let mut expected = vec![
            "base_return_bridge",
            "base_return_height",
            "delegation_height",
            "deposits_from_height",
            "fast_release_key",
            "fast_revoke_key",
            "guardian_group_key",
            "guardian_height",
            "network",
            "return_fix_height",
            "v1_5_height",
            "v1_7_height",
            "vault",
            "vault_caps_height",
        ];
        if v1_7_2.is_some() {
            expected.insert(0, "base_pin_rotations");
        }
        assert_eq!(keys, expected);
        if let Some(j) = v1_7_2 {
            assert_eq!(v["base_pin_rotations"], serde_json::json!([j]));
        }
        assert_eq!(v["network"], serde_json::json!("cd".repeat(32)));
        // FIXRC RC-3: a re-arming is published with its height and keys.
        let mut r = d;
        r.base_return.fast.rotations = &[crate::consensus::destination::fast::FastKeyRotation {
            height: 9,
            release_key: Some([0x01; 48]),
            revoke_key: None,
        }];
        let v = serde_json::to_value(Activations::of(
            &r,
            &ClientObjectRules::CONSENSUS,
            &GuardianRules::consensus(),
            [0xcd; 32],
        ))
        .unwrap();
        assert_eq!(v["fast_key_rotations"][0]["height"], serde_json::json!(9));
        assert_eq!(v["fast_key_rotations"][0]["release_key"], serde_json::json!("01".repeat(48)));
        assert_eq!(v["fast_release_key"], serde_json::json!("ab".repeat(48)));
        assert_eq!(v["v1_7_height"], serde_json::json!(d.activation_height));
    }
}
