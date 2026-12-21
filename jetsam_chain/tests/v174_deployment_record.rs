//! v1.7.4 (audit F-06): the second bridge's consensus values against the deployment record they come from.
//!
//! The node reads the public network's second bridge from R on through four constants
//! (`BASE_RETURN_BRIDGE_V174`: address, runtime code hash, genesis id; `BASE_RETURN_V174_SNAPSHOT_MINTER`) and R
//! itself (`V1_7_BRIDGE2_HEIGHT` = `V1_7_4_ACTIVATION_HEIGHT`). After G0 they are filled in by hand from the public
//! deployment. This test compares them with the record the contracts' script wrote for that deployment, so that a
//! typo cannot ship: `scripts/build_release.sh` runs it before any build.
//!
//! - While `BASE_RETURN_V174_IS_REHEARSAL`: the fork-v174 record (`bridge_deployment_fork_v174.json`).
//! - Once it is false: G0's record (`bridge_deployment_mainnet_v174.json`), which must then exist.
//!
//! The record holds the bridge's address, code hash, snapshotter (the minter) and `config.depositsFromHeight` (R).
//! The genesis id exists only after `initGenesis`: it is read from the sidecar file `<record>.genesis-id` (one line,
//! `0x` + 64 hex digits, the bridge's `genesisId()` read after `initGenesis`).
#![cfg(not(feature = "testnet"))]

use jetsam_chain::consensus::destination::l1_read::L1BridgeParams;
use jetsam_chain::consensus::destination::state::{
    BASE_RETURN_BRIDGE_V174, BASE_RETURN_V174_IS_REHEARSAL, BASE_RETURN_V174_SNAPSHOT_MINTER,
};
use jetsam_chain::consensus::params::{V1_7_4_ACTIVATION_HEIGHT, V1_7_BRIDGE2_HEIGHT};
use std::path::{Path, PathBuf};

const FIXTURES: &str = "../jetsam_bridge_program/xtest/tests/fixtures";
const REHEARSAL_RECORD: &str = "bridge_deployment_fork_v174.json";
const PUBLIC_RECORD: &str = "bridge_deployment_mainnet_v174.json";

struct Record {
    json: serde_json::Value,
    genesis_id: String,
}

/// The record the constants must match: the rehearsal's while the flag is true, G0's once it is false (missing:
/// an error, never a fallback to the rehearsal's).
fn load_record(dir: &Path, is_rehearsal: bool) -> Result<Record, String> {
    let name = if is_rehearsal { REHEARSAL_RECORD } else { PUBLIC_RECORD };
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!("{}: {e} (G0's deployment record and its .genesis-id are required once BASE_RETURN_V174_IS_REHEARSAL is false)", path.display())
    })?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let side = PathBuf::from(format!("{}.genesis-id", path.display()));
    let genesis_id = std::fs::read_to_string(&side)
        .map_err(|e| format!("{}: {e}", side.display()))?
        .trim()
        .to_string();
    Ok(Record { json, genesis_id })
}

/// Lower-case hex of `bytes` (no dependency for two helpers).
fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn from_hex(digits: &str) -> Result<Vec<u8>, String> {
    if digits.len() % 2 != 0 || !digits.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("not an even run of hex digits".to_string());
    }
    Ok((0..digits.len()).step_by(2).map(|i| u8::from_str_radix(&digits[i..i + 2], 16).unwrap()).collect())
}

fn parse_hex<const N: usize>(field: &str, value: Option<&str>) -> Result<[u8; N], String> {
    let s = value.ok_or_else(|| format!("{field}: missing"))?;
    let digits = s.strip_prefix("0x").ok_or_else(|| format!("{field}: {s} has no 0x prefix"))?;
    let bytes = from_hex(digits).map_err(|e| format!("{field}: {s}: {e}"))?;
    bytes.try_into().map_err(|b: Vec<u8>| format!("{field}: {s} is {} bytes, {N} expected", b.len()))
}

/// Every difference between the constants and the record (empty: they match). Hex is compared as bytes, so the
/// record's checksummed addresses need no case folding.
fn mismatches(record: &Record, bridge: &L1BridgeParams, minter: &[u8; 20], r: u64) -> Vec<String> {
    let mut out = Vec::new();
    let b = &record.json["bridge"];
    let mut check = |field: &str, got: Result<Vec<u8>, String>, want: &[u8]| match got {
        Ok(v) if v == want => {}
        Ok(v) => out.push(format!("{field}: record 0x{} != constant 0x{}", to_hex(&v), to_hex(want))),
        Err(e) => out.push(e),
    };
    check("bridge.address", parse_hex::<20>("bridge.address", b["address"].as_str()).map(|a| a.to_vec()), &bridge.address);
    check("bridge.codeHash", parse_hex::<32>("bridge.codeHash", b["codeHash"].as_str()).map(|a| a.to_vec()), &bridge.code_hash);
    check("bridge.snapshotter", parse_hex::<20>("bridge.snapshotter", b["snapshotter"].as_str()).map(|a| a.to_vec()), minter);
    check("genesisId", parse_hex::<32>("genesisId", Some(&record.genesis_id)).map(|a| a.to_vec()), &bridge.genesis_id);
    match record.json["config"]["depositsFromHeight"].as_u64() {
        Some(h) if h == r => {}
        Some(h) => out.push(format!("config.depositsFromHeight: record {h} != R {r}")),
        None => out.push("config.depositsFromHeight: missing".to_string()),
    }
    out
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES)
}

/// The test `scripts/build_release.sh` runs: the shipped constants match their record, and R is one height.
#[test]
fn v174_values_match_their_deployment_record() {
    let r = V1_7_4_ACTIVATION_HEIGHT.expect("the public network arms R");
    assert_eq!(V1_7_BRIDGE2_HEIGHT, Some(r), "R: V1_7_BRIDGE2_HEIGHT and V1_7_4_ACTIVATION_HEIGHT differ");
    let record = load_record(&fixtures(), BASE_RETURN_V174_IS_REHEARSAL).unwrap_or_else(|e| panic!("{e}"));
    let diff = mismatches(&record, &BASE_RETURN_BRIDGE_V174, &BASE_RETURN_V174_SNAPSHOT_MINTER, r);
    assert!(diff.is_empty(), "the v1.7.4 bridge constants differ from their deployment record:\n{}", diff.join("\n"));
}

/// Each of the five values, changed by one byte (or one height) in the record, is reported on its own.
#[test]
fn each_value_that_differs_is_reported() {
    let r = V1_7_4_ACTIVATION_HEIGHT.expect("R");
    let base = load_record(&fixtures(), BASE_RETURN_V174_IS_REHEARSAL).unwrap_or_else(|e| panic!("{e}"));
    let flip = |s: &str| {
        let mut c: Vec<char> = s.chars().collect();
        let last = c.len() - 1;
        c[last] = if c[last] == '0' { '1' } else { '0' };
        c.into_iter().collect::<String>()
    };
    for field in ["address", "codeHash", "snapshotter", "genesisId", "depositsFromHeight"] {
        let mut rec = Record { json: base.json.clone(), genesis_id: base.genesis_id.clone() };
        match field {
            "genesisId" => rec.genesis_id = flip(&rec.genesis_id),
            "depositsFromHeight" => rec.json["config"]["depositsFromHeight"] = serde_json::json!(r + 1),
            f => {
                let v = rec.json["bridge"][f].as_str().unwrap().to_string();
                rec.json["bridge"][f] = serde_json::json!(flip(&v));
            }
        }
        // The rehearsal's own values: the fixture they were filled from.
        let diff = mismatches(&rec, &BASE_RETURN_BRIDGE_V174, &BASE_RETURN_V174_SNAPSHOT_MINTER, r);
        assert_eq!(diff.len(), 1, "{field} changed: {diff:?}");
        assert!(diff[0].contains(field), "{field} changed: {diff:?}");
    }
}

/// Once the flag is false, G0's record is required: a missing one is an error naming G0, never the rehearsal's.
#[test]
fn the_public_record_is_required_once_the_flag_is_false() {
    let empty = std::env::temp_dir().join(format!("jetsam-v174-record-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let err = load_record(&empty, false).err().expect("no record in an empty directory");
    assert!(err.contains(PUBLIC_RECORD) && err.contains("G0"), "{err}");
    let err = load_record(&fixtures(), false);
    if !fixtures().join(PUBLIC_RECORD).exists() {
        assert!(err.is_err(), "the rehearsal's record must never stand in for G0's");
    }
    let _ = std::fs::remove_dir(&empty);
}
