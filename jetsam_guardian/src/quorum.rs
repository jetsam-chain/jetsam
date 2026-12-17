// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! v1.7.4 G2: the collector of a submitting relayer (r1). Before each `submitCheckpoint` it asks the bridge's
//! co-signers (`jg-relay cosign`) for their signature of `cosignDigest(parent, next)`: rounds of
//! [`ROUND_SECS`], [`ROUNDS`] at most; QUORUM valid signatures of distinct signers of the bridge, sent in ascending
//! signer order (the contract's rule). Short of QUORUM after the last round: `ALERT BRIDGE_QUORUM`, nothing sent.
//! At its start the relayer refuses to run when its co-signers' list is not the bridge's `signers()`.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::cosign::{signer_of, Response};

/// The contract's QUORUM: three signatures of the five.
pub const QUORUM: usize = 3;
/// A round's length: a co-signer that refused (its node behind) is asked again this much later.
pub const ROUND_SECS: u64 = 600;
/// Rounds before `ALERT BRIDGE_QUORUM`.
pub const ROUNDS: usize = 3;

/// `[[quorum.cosigners]]` of `relay.toml`: a co-signer, its URL (`http://…/cosign`, through the relayer's egress)
/// and the signer address it signs as (one of the bridge's five).
#[derive(Clone, Debug, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CosignerEndpoint {
    pub name: String,
    pub url: String,
    pub signer: String,
    /// v1.7.4 (security review F3): the token this co-signer wants from its collector (`Authorization: Bearer`), a
    /// file of the collector's (0600/0400, `cosign_net::load_token`); required off the private rehearsal for every
    /// co-signer reached over the network, none for the cold key (`manual:`).
    #[serde(default)]
    pub token_file: Option<std::path::PathBuf>,
}

/// `[quorum]` of `relay.toml` (v1.7.4): the co-signers a submitting relayer asks.
#[derive(Clone, Debug, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QuorumConfig {
    pub cosigners: Vec<CosignerEndpoint>,
}

impl QuorumConfig {
    /// The signer addresses, in the order of the list.
    pub fn signers(&self) -> anyhow::Result<Vec<[u8; 20]>> {
        self.cosigners
            .iter()
            .map(|c| crate::fill::parse20(&c.signer).map_err(|e| anyhow::anyhow!("[quorum] {}: signer {}: {e:#}", c.name, c.signer)))
            .collect()
    }
}

/// The relayer's start: its co-signers are exactly the bridge's five signers (`signers()`), each once.
pub fn check_signers(configured: &[[u8; 20]], bridge: &[[u8; 20]; 5]) -> anyhow::Result<()> {
    // sorted, the list equals the five only if it holds each of them once
    let mut mine = configured.to_vec();
    mine.sort();
    let mut theirs = bridge.to_vec();
    theirs.sort();
    anyhow::ensure!(
        mine == theirs,
        "[quorum] lists {} signer(s) that are not the bridge's signers() ({}): the relayer does not start",
        mine.iter().filter(|a| !theirs.contains(a)).count() + theirs.iter().filter(|a| !mine.contains(a)).count(),
        theirs.iter().map(|a| format!("0x{}", hex::encode(a))).collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

/// What a collection ended with short of QUORUM: the signatures held, and each co-signer's last refusal or error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumMissing {
    pub got: usize,
    pub last: Vec<String>,
}

impl std::fmt::Display for QuorumMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} signature(s) of {QUORUM} after {ROUNDS} rounds of {ROUND_SECS} s: {}", self.got, self.last.join("; "))
    }
}

/// The answer of co-signer `signer` (`name`) to `digest`, checked: a 65-byte signature that recovers to `signer`.
pub fn checked(name: &str, signer: &[u8; 20], digest: &[u8; 32], answer: &Response) -> Result<Vec<u8>, String> {
    if let Some(refusal) = &answer.refusal {
        return Err(format!("{name} refused: {refusal}"));
    }
    let sig = answer
        .signature
        .as_deref()
        .and_then(|s| hex::decode(s.trim_start_matches("0x")).ok())
        .filter(|s| s.len() == 65)
        .ok_or_else(|| format!("{name}: no 65-byte signature"))?;
    let by = signer_of(digest, sig.as_slice().try_into().expect("65 bytes")).map_err(|e| format!("{name}: {e:#}"))?;
    if by != *signer {
        return Err(format!("{name}: the signature is 0x{}'s, not its signer 0x{}'s", hex::encode(by), hex::encode(signer)));
    }
    Ok(sig)
}

/// Collects QUORUM signatures of `digest` from `signers` (one per co-signer, in the order of the configuration):
/// `ask(i)` asks co-signer `i`, `wait` waits between two rounds (the relayer reads its chain meanwhile). Each round
/// asks every co-signer that has not signed; it stops as soon as QUORUM are held. The signatures returned: QUORUM
/// of them, by ascending signer address.
pub fn collect(
    names: &[String],
    signers: &[[u8; 20]],
    digest: &[u8; 32],
    ask: &mut dyn FnMut(usize) -> anyhow::Result<Response>,
    wait: &mut dyn FnMut(Duration),
) -> Result<Vec<Vec<u8>>, QuorumMissing> {
    let mut held: BTreeMap<[u8; 20], Vec<u8>> = BTreeMap::new();
    let mut last: Vec<String> = vec![String::new(); signers.len()];
    for round in 0..ROUNDS {
        if round > 0 {
            wait(Duration::from_secs(ROUND_SECS));
        }
        for (i, signer) in signers.iter().enumerate() {
            if held.len() >= QUORUM {
                break;
            }
            if held.contains_key(signer) {
                continue;
            }
            match ask(i).map_err(|e| format!("{}: {e:#}", names[i])).and_then(|a| checked(&names[i], signer, digest, &a)) {
                Ok(sig) => {
                    held.insert(*signer, sig);
                    last[i].clear();
                }
                Err(why) => last[i] = why,
            }
        }
        if held.len() >= QUORUM {
            return Ok(held.into_values().take(QUORUM).collect());
        }
    }
    Err(QuorumMissing { got: held.len(), last: last.into_iter().filter(|l| !l.is_empty()).collect() })
}

/// Asks a co-signer at `url` (`POST`, the relayer's egress) for its answer to `req` (a checkpoint's or the
/// snapshot's request), with its `token` (`Authorization: Bearer`, security review F3) when configured.
pub fn ask_http(egress: &crate::rpc::Egress, url: &str, req: &impl serde::Serialize, timeout: Duration, token: Option<&str>) -> anyhow::Result<Response> {
    let body = serde_json::to_vec(req)?;
    let v = crate::rpc::post_json_bearer_via(egress, url, &body, timeout, token)?;
    Ok(serde_json::from_value(v)?)
}

// ---------------------------------------------------------------- G4: the cold key (epyc1), signed by hand

/// A co-signer whose URL is `manual:<absolute directory>`: the cold key, never reached over the network. The
/// collector writes the request there (`request-<digest>.json`), the operator carries it to epyc1, signs it with
/// `jg-relay cosign --manual` and puts `signature-<digest>.txt` back.
pub const MANUAL: &str = "manual:";

/// The directory of a `manual:` co-signer.
pub fn manual_dir(url: &str) -> Option<&std::path::Path> {
    url.strip_prefix(MANUAL).map(std::path::Path::new)
}

impl QuorumConfig {
    /// The cold key is asked last (only when the hot co-signers fall short): every `manual:` co-signer after every
    /// HTTP one, its directory absolute.
    pub fn check_manual(&self) -> anyhow::Result<()> {
        let mut seen_manual = false;
        for c in &self.cosigners {
            match manual_dir(&c.url) {
                Some(d) => {
                    anyhow::ensure!(d.is_absolute(), "[quorum] {}: {} is not an absolute directory", c.name, c.url);
                    seen_manual = true;
                }
                None => anyhow::ensure!(!seen_manual, "[quorum] {}: listed after a manual: co-signer (the cold key is asked last)", c.name),
            }
        }
        Ok(())
    }
}

/// The request's and the signature's files of `digest` in `dir`.
pub fn manual_paths(dir: &std::path::Path, digest: &[u8; 32]) -> (std::path::PathBuf, std::path::PathBuf) {
    let d = hex::encode(digest);
    (dir.join(format!("request-{d}.json")), dir.join(format!("signature-{d}.txt")))
}

/// Writes the request of `digest` for the operator (whole, then renamed); false: already there.
pub fn write_manual_request(dir: &std::path::Path, digest: &[u8; 32], req: &impl serde::Serialize) -> anyhow::Result<bool> {
    let (rq, _) = manual_paths(dir, digest);
    if rq.exists() {
        return Ok(false);
    }
    std::fs::create_dir_all(dir)?;
    let tmp = rq.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(req)?)?;
    std::fs::rename(&tmp, &rq)?;
    Ok(true)
}

/// The cold key's answer: the signature put back (hex, checked by [`checked`] as any other), or waiting.
pub fn read_manual_signature(dir: &std::path::Path, digest: &[u8; 32]) -> anyhow::Result<Response> {
    let (rq, sg) = manual_paths(dir, digest);
    match std::fs::read_to_string(&sg) {
        Ok(text) => {
            let hex = text.trim().trim_start_matches("0x").to_string();
            Ok(Response { signer: None, signature: Some(format!("0x{hex}")), refusal: None })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => anyhow::bail!(
            "waiting for the cold key: {} to sign on epyc1 (jg-relay cosign --manual), its signature into {}",
            rq.display(),
            sg.display()
        ),
        Err(e) => anyhow::bail!("{}: {e}", sg.display()),
    }
}

#[cfg(test)]
#[path = "quorum_tests.rs"]
mod tests;
