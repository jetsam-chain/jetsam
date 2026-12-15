// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The collector (G2): QUORUM valid signatures in ascending signer order, rounds of ten minutes, three at most;
//! the co-signers' list against the bridge's `signers()`.

use super::*;
use crate::cosign::{sign, Cosigner};
use crate::l1tx::HotKey;
use std::cell::{Cell, RefCell};

fn keys() -> Vec<HotKey> {
    (1u8..=5).map(|b| HotKey::from_bytes(&[b; 32]).unwrap()).collect()
}

fn names() -> Vec<String> {
    (0..5).map(|i| format!("c{i}")).collect()
}

const DIGEST: [u8; 32] = [0x5a; 32];

fn signed(k: &HotKey, digest: &[u8; 32]) -> Response {
    Response { signer: Some(format!("0x{}", hex::encode(Cosigner::address(k)))), signature: Some(format!("0x{}", hex::encode(sign(k, digest)))), refusal: None }
}

fn refused(code: &str) -> Response {
    Response { signer: None, signature: None, refusal: Some(code.into()) }
}

#[test]
fn three_valid_signatures_in_ascending_signer_order_and_no_more_asked() {
    let k = keys();
    let signers: Vec<[u8; 20]> = k.iter().map(Cosigner::address).collect();
    let asked = RefCell::new(Vec::new());
    let sigs = collect(&names(), &signers, &DIGEST, &mut |i| {
        asked.borrow_mut().push(i);
        Ok(signed(&k[i], &DIGEST))
    }, &mut |_| panic!("no wait: QUORUM in the first round"))
    .expect("quorum");
    assert_eq!(sigs.len(), QUORUM);
    assert_eq!(*asked.borrow(), vec![0, 1, 2], "asked no further once QUORUM held");
    let by: Vec<[u8; 20]> = sigs.iter().map(|s| signer_of(&DIGEST, s.as_slice().try_into().unwrap()).unwrap()).collect();
    let mut sorted = by.clone();
    sorted.sort();
    assert_eq!(by, sorted, "ascending signer order");
    assert!(by.iter().all(|a| signers.contains(a)));
}

/// A refusal, a signature of another digest, another signer's signature, garbage, an error: none counts.
#[test]
fn only_a_signature_of_the_digest_by_its_own_signer_counts() {
    let k = keys();
    let signers: Vec<[u8; 20]> = k.iter().map(Cosigner::address).collect();
    let waits = Cell::new(0);
    let r = collect(&names(), &signers, &DIGEST, &mut |i| match i {
        0 => Ok(refused("NOT_READY behind")),
        1 => Ok(signed(&k[1], &[0x77; 32])),
        2 => Ok(signed(&k[0], &DIGEST)),
        3 => Ok(Response { signature: Some("0x1234".into()), ..refused("x") }.clone()).map(|mut a| { a.refusal = None; a }),
        _ => anyhow::bail!("connection refused"),
    }, &mut |d| {
        assert_eq!(d, Duration::from_secs(ROUND_SECS));
        waits.set(waits.get() + 1);
    });
    let missing = r.expect_err("no quorum");
    assert_eq!(missing.got, 0);
    assert_eq!(waits.get(), ROUNDS - 1, "three rounds, two waits");
    assert_eq!(missing.last.len(), 5);
    assert!(missing.last[0].contains("NOT_READY"));
    assert!(missing.last[2].contains("not its signer"));
    assert!(missing.to_string().starts_with("0 signature(s) of 3 after 3 rounds of 600 s"));
}

/// A co-signer behind in the first round signs in the second; one that signed is not asked again.
#[test]
fn a_cosigner_behind_signs_at_the_next_round_ten_minutes_later() {
    let k = keys();
    let signers: Vec<[u8; 20]> = k.iter().map(Cosigner::address).collect();
    let round = Cell::new(0);
    let asked = RefCell::new(Vec::new());
    let sigs = collect(&names(), &signers, &DIGEST, &mut |i| {
        asked.borrow_mut().push((round.get(), i));
        match (round.get(), i) {
            (_, 0) | (_, 1) => Ok(signed(&k[i], &DIGEST)),
            (0, _) => Ok(refused("NOT_READY")),
            (_, 4) => Ok(signed(&k[4], &DIGEST)),
            _ => Ok(refused("NOT_READY")),
        }
    }, &mut |_| round.set(round.get() + 1))
    .expect("quorum at the second round");
    assert_eq!(sigs.len(), 3);
    assert_eq!(*asked.borrow(), vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]);
}

/// Two signatures of three after the last round: short, never sent (the caller alerts BRIDGE_QUORUM).
#[test]
fn two_of_five_is_no_quorum() {
    let k = keys();
    let signers: Vec<[u8; 20]> = k.iter().map(Cosigner::address).collect();
    let r = collect(&names(), &signers, &DIGEST, &mut |i| if i < 2 { Ok(signed(&k[i], &DIGEST)) } else { Ok(refused("REFUSED x")) }, &mut |_| {});
    assert_eq!(r.unwrap_err().got, 2);
}

#[test]
fn the_cosigners_must_be_the_bridges_five_signers() {
    let k = keys();
    let five: [[u8; 20]; 5] = std::array::from_fn(|i| Cosigner::address(&k[i]));
    let mut mine = five.to_vec();
    mine.reverse();
    assert!(check_signers(&mine, &five).is_ok(), "any order");
    assert!(check_signers(&five[..4], &five).is_err(), "one missing");
    let mut other = five.to_vec();
    other[2] = [0x99; 20];
    assert!(check_signers(&other, &five).is_err(), "a stranger");
    let mut twice = five.to_vec();
    twice.push(five[0]);
    assert!(check_signers(&twice, &five).is_err(), "one twice");
    let cfg: QuorumConfig = toml::from_str(&format!(
        "{}",
        five.iter().enumerate().map(|(i, a)| format!("[[cosigners]]\nname = \"c{i}\"\nurl = \"http://x{i}.onion/cosign\"\nsigner = \"0x{}\"\n", hex::encode(a))).collect::<String>()
    ))
    .unwrap();
    assert_eq!(cfg.signers().unwrap(), five.to_vec());
}
