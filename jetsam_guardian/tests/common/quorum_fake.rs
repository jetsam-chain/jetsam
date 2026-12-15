// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4 G2, for the tests that run `jg-relay`: the bridge's five signers (TEST keys only), the fake L1's answer to
//! `signers()`, five fake co-signers (`POST /cosign` on the loopback, each signing the request's own digest) and the
//! `[quorum]` section that names them.

#![allow(dead_code)]

use jetsam_guardian::cosign::{self, Cosigner, Request, Response};
use jetsam_guardian::l1tx::HotKey;

/// The five TEST signers, by ascending address (the contract's `signers()` order).
pub fn keys() -> Vec<HotKey> {
    let mut k: Vec<HotKey> = (1u8..=5).map(|b| HotKey::from_bytes(&[0x70 + b; 32]).expect("a TEST key")).collect();
    k.sort_by_key(|k| Cosigner::address(k));
    k
}

/// The selector of `signers()`, `0x…` lower case.
pub fn signers_selector() -> String {
    format!("0x{}", hex::encode(jetsam_guardian::l1::selector("signers()")))
}

/// The answer of `signers()`: five words, one address each.
pub fn signers_answer() -> String {
    let mut out = String::from("0x");
    for k in keys() {
        out.push_str(&"00".repeat(12));
        out.push_str(&hex::encode(Cosigner::address(&k)));
    }
    out
}

/// Five co-signers on the loopback, each signing every request's digest (`cosign::digest` of the request's chain,
/// bridge, parent and point) with its TEST key; the `[quorum]` section naming them.
pub fn spawn_cosigners() -> String {
    let mut toml = String::from("[quorum]\n");
    for (i, key) in keys().into_iter().enumerate() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let port = listener.local_addr().unwrap().port();
        toml.push_str(&format!(
            "[[quorum.cosigners]]\nname = \"fake{i}\"\nurl = \"http://127.0.0.1:{port}/cosign\"\nsigner = \"0x{}\"\n",
            hex::encode(Cosigner::address(&key))
        ));
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut conn) = conn else { continue };
                let answer = cosign::read_request(&mut conn)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<Request>(&b).ok())
                    .map(|req| {
                        let bridge = jetsam_guardian::fill::parse20(&req.bridge).expect("a bridge");
                        let digest = cosign::digest(req.chain_id, &bridge, &req.parent, &req.checkpoint);
                        Response {
                            signer: Some(format!("0x{}", hex::encode(Cosigner::address(&key)))),
                            signature: Some(format!("0x{}", hex::encode(cosign::sign(&key, &digest)))),
                            refusal: None,
                        }
                    });
                let body = match answer {
                    Some(r) => (200, serde_json::to_string(&r).unwrap()),
                    None => (400, "{\"refusal\":\"BAD_REQUEST\"}".to_string()),
                };
                let _ = std::io::Write::write_all(&mut conn, &cosign::http_response(body.0, &body.1));
            }
        });
    }
    toml
}
