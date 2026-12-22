// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! The L1 side, written against the contract v3 ABI: call data of the calls
//! anyone may make from an archive entry (`initGenesis`, `finalizeFast`,
//! `submitCheckpoint`, `submitAndFinalizeFast`, `claimDeposit`,
//! `proveEquivocation`, `burn`), and an Ethereum JSON-RPC client for the
//! LOCAL L1 of the rehearsal (anvil: `eth_sendTransaction` from its unlocked
//! TEST accounts, receipts, logs, storage).

use std::time::Duration;

use serde_json::{json, Value};

use crate::checkpoint::{Checkpoint, Deposit, Mn};
use crate::keccak256;

/// The 4-byte selector of a signature.
pub fn selector(signature: &str) -> [u8; 4] {
    keccak256(signature.as_bytes())[..4].try_into().expect("4 bytes")
}

pub const CHECKPOINT_TUPLE: &str =
    "(uint64,uint256,bytes32,bytes32,uint64,bytes32,uint64,bytes32,bytes32,uint256)";
pub const MN_TUPLE: &str = "(uint256,uint64,uint256,uint256,uint64,bool,bool)";

/// An ABI argument.
pub enum Arg<'a> {
    /// Static words, in place.
    Words(Vec<[u8; 32]>),
    /// `bytes`: dynamic.
    Bytes(&'a [u8]),
    /// `uint64[]`: dynamic (its length, then one word per element).
    U64s(&'a [u64]),
    /// `bytes[]`: dynamic (its length, the offsets of its elements from after the length, then each `bytes`).
    BytesList(&'a [Vec<u8>]),
    /// F-04: a list of static words (`address[]`, `uint256[]`, `bytes32[]`): dynamic (its length, then its words).
    WordList(&'a [[u8; 32]]),
    /// F-04: `bytes32[][]`: dynamic (its length, the offsets of its lists from after the length, then each list).
    WordLists(&'a [Vec<[u8; 32]>]),
}

/// `bytes` in a tail: its length, then its bytes padded to a word.
fn push_bytes(tail: &mut Vec<u8>, b: &[u8]) {
    tail.extend_from_slice(&crate::checkpoint::w64(b.len() as u64));
    tail.extend_from_slice(b);
    tail.extend(std::iter::repeat_n(0u8, (32 - b.len() % 32) % 32));
}

/// `selector ‖ abi.encode(args)`.
pub fn encode_call(signature: &str, args: &[Arg<'_>]) -> Vec<u8> {
    let head_words: usize = args
        .iter()
        .map(|a| match a {
            Arg::Words(w) => w.len(),
            Arg::Bytes(_) | Arg::U64s(_) | Arg::BytesList(_) | Arg::WordList(_) | Arg::WordLists(_) => 1,
        })
        .sum();
    let mut head: Vec<[u8; 32]> = Vec::with_capacity(head_words);
    let mut tail: Vec<u8> = Vec::new();
    for a in args {
        match a {
            Arg::Words(w) => head.extend_from_slice(w),
            Arg::Bytes(b) => {
                head.push(crate::checkpoint::w64((head_words * 32 + tail.len()) as u64));
                push_bytes(&mut tail, b);
            }
            Arg::BytesList(xs) => {
                head.push(crate::checkpoint::w64((head_words * 32 + tail.len()) as u64));
                tail.extend_from_slice(&crate::checkpoint::w64(xs.len() as u64));
                let mut elements = Vec::new();
                for x in *xs {
                    tail.extend_from_slice(&crate::checkpoint::w64((xs.len() * 32 + elements.len()) as u64));
                    push_bytes(&mut elements, x);
                }
                tail.extend_from_slice(&elements);
            }
            Arg::U64s(xs) => {
                head.push(crate::checkpoint::w64((head_words * 32 + tail.len()) as u64));
                tail.extend_from_slice(&crate::checkpoint::w64(xs.len() as u64));
                for x in *xs {
                    tail.extend_from_slice(&crate::checkpoint::w64(*x));
                }
            }
            Arg::WordList(xs) => {
                head.push(crate::checkpoint::w64((head_words * 32 + tail.len()) as u64));
                tail.extend_from_slice(&crate::checkpoint::w64(xs.len() as u64));
                for x in *xs {
                    tail.extend_from_slice(x);
                }
            }
            Arg::WordLists(xs) => {
                head.push(crate::checkpoint::w64((head_words * 32 + tail.len()) as u64));
                tail.extend_from_slice(&crate::checkpoint::w64(xs.len() as u64));
                let mut lists = Vec::new();
                for x in *xs {
                    tail.extend_from_slice(&crate::checkpoint::w64((xs.len() * 32 + lists.len()) as u64));
                    lists.extend_from_slice(&crate::checkpoint::w64(x.len() as u64));
                    for word in x {
                        lists.extend_from_slice(word);
                    }
                }
                tail.extend_from_slice(&lists);
            }
        }
    }
    let mut out = selector(signature).to_vec();
    for w in head {
        out.extend_from_slice(&w);
    }
    out.extend_from_slice(&tail);
    out
}

fn w(x: u64) -> [u8; 32] {
    crate::checkpoint::w64(x)
}

pub fn finalize_fast(c: &Checkpoint, not_after: u64, sig256: &[u8]) -> Vec<u8> {
    encode_call(
        &format!("finalizeFast({CHECKPOINT_TUPLE},uint64,bytes)"),
        &[Arg::Words(c.words().to_vec()), Arg::Words(vec![w(not_after)]), Arg::Bytes(sig256)],
    )
}

pub fn init_genesis(c: &Checkpoint, not_after: u64, sig256: &[u8]) -> Vec<u8> {
    encode_call(
        &format!("initGenesis({CHECKPOINT_TUPLE},uint64,bytes)"),
        &[Arg::Words(c.words().to_vec()), Arg::Words(vec![w(not_after)]), Arg::Bytes(sig256)],
    )
}

/// `submitCheckpoint(parentId, next, forkDepth, mn, depositBlocks, proof, cosignatures)`: `deposit_blocks` are the
/// heights of the whole blocks the proof gave (C1, re-audit n°2: public value 23, published in `CheckpointAccepted`);
/// v1.7.4 (Q-3, G2): `cosignatures`, QUORUM 65-byte signatures of `cosignDigest(parent, next)` at least, by distinct
/// signers in ascending address order.
#[allow(clippy::too_many_arguments)]
pub fn submit_checkpoint(parent: &[u8; 32], next: &Checkpoint, fork_depth: u8, mn: &Mn, deposit_blocks: &[u64], proof: &[u8], cosignatures: &[Vec<u8>]) -> Vec<u8> {
    encode_call(
        &format!("submitCheckpoint(bytes32,{CHECKPOINT_TUPLE},uint8,{MN_TUPLE},uint64[],bytes,bytes[])"),
        &[
            Arg::Words(vec![*parent]),
            Arg::Words(next.words().to_vec()),
            Arg::Words(vec![w(u64::from(fork_depth))]),
            Arg::Words(mn.words().to_vec()),
            Arg::U64s(deposit_blocks),
            Arg::Bytes(proof),
            Arg::BytesList(cosignatures),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn submit_and_finalize_fast(parent: &[u8; 32], next: &Checkpoint, fork_depth: u8, mn: &Mn, proof: &[u8], not_after: u64, sig256: &[u8]) -> Vec<u8> {
    encode_call(
        &format!("submitAndFinalizeFast(bytes32,{CHECKPOINT_TUPLE},uint8,{MN_TUPLE},bytes,uint64,bytes)"),
        &[
            Arg::Words(vec![*parent]),
            Arg::Words(next.words().to_vec()),
            Arg::Words(vec![w(u64::from(fork_depth))]),
            Arg::Words(mn.words().to_vec()),
            Arg::Bytes(proof),
            Arg::Words(vec![w(not_after)]),
            Arg::Bytes(sig256),
        ],
    )
}

pub fn claim_deposit(d: &Deposit, deposit_root: &[u8; 32], branch: &[[u8; 32]; 32]) -> Vec<u8> {
    let mut recipient = [0u8; 32];
    recipient[12..].copy_from_slice(&d.recipient);
    let mut words = vec![w(d.index), recipient, w(d.amount), d.jetsam_tx_id, *deposit_root];
    words.extend_from_slice(branch);
    encode_call("claimDeposit((uint64,address,uint64,bytes32),bytes32,bytes32[32])", &[Arg::Words(words)])
}

/// N2 / A5-22: `claimDepositDirect(anchor (height, blockId, txRoot), anchorRoot, anchorBranch, (recipient,
/// amount, txid), proof)`: the mint of a vault deposit of a block anchored by a final point, with a proof of
/// the deposit-claim program.
#[allow(clippy::too_many_arguments)]
pub fn claim_deposit_direct(
    height: u64,
    block_id: &[u8; 32],
    tx_root: &[u8; 32],
    anchor_root: &[u8; 32],
    anchor_branch: &[[u8; 32]; 32],
    recipient: &[u8; 20],
    amount: u64,
    txid: &[u8; 32],
    proof: &[u8],
) -> Vec<u8> {
    let mut words = vec![w(height), *block_id, *tx_root, *anchor_root];
    words.extend_from_slice(anchor_branch);
    words.extend_from_slice(&[address_word(recipient), w(amount), *txid]);
    encode_call(
        "claimDepositDirect((uint64,bytes32,bytes32),bytes32,bytes32[32],(address,uint64,bytes32),bytes)",
        &[Arg::Words(words), Arg::Bytes(proof)],
    )
}

pub fn prove_equivocation(body: &[u8], hints: &[u8]) -> Vec<u8> {
    encode_call("proveEquivocation(bytes,bytes)", &[Arg::Bytes(body), Arg::Bytes(hints)])
}

pub fn burn(amount: u64, jetsam_recipient: &[u8; 32]) -> Vec<u8> {
    encode_call("burn(uint64,bytes32)", &[Arg::Words(vec![w(amount), *jetsam_recipient])])
}

/// Contract v3-advance (D72, D73): `initGenesis(cp)`, sent once by the genesis key.
pub fn init_genesis_by_key(c: &Checkpoint) -> Vec<u8> {
    encode_call(&format!("initGenesis({CHECKPOINT_TUPLE})"), &[Arg::Words(c.words().to_vec())])
}

/// `finalizeSlow(cp)`: the only finality of the contract v3-advance (24 h without a switch).
pub fn finalize_slow(c: &Checkpoint) -> Vec<u8> {
    encode_call(&format!("finalizeSlow({CHECKPOINT_TUPLE})"), &[Arg::Words(c.words().to_vec())])
}

pub const ADVANCE_ORDER_TUPLE: &str = "(bytes32,address,uint64,uint16,address,bytes32)";

/// topic0 of `Advanced(bytes32,bytes32,address,address,uint64,uint16,address,bytes32)`.
pub const TOPIC_ADVANCED: &str = "0x7920df7ac525028a91c141dd8a1c7d7a445b2fa4b63b78a4ab674ba4e796863e";
/// topic0 of `AdvanceSkipped(uint256,bytes32,bytes4)`.
pub const TOPIC_ADVANCE_SKIPPED: &str = "0x8e013f08267d3ff5f03b3add7d4fd72183fd8bc6c02abbb114cbd637e89ce570";
/// topic0 of `AdvanceRepaid(bytes32,bytes32,address,uint64)`.
pub const TOPIC_ADVANCE_REPAID: &str = "0x374af8d08c7aeb84535775e8a485766641992214748b0a320ca05ca2ed046e79";
/// topic0 of `CheckpointAccepted(bytes32,bytes32,<checkpoint>,uint8,uint64[])` (C1: the heights of the whole
/// blocks the point's proof gave, last).
pub const TOPIC_CHECKPOINT_ACCEPTED: &str = "0xea05d2c1684beb945db7c655a95930d9016f2febfff07d69d06421c2cadc8b80";

/// The data of a `CheckpointAccepted` log: the checkpoint (ten words), the fork depth, and the heights of the whole
/// blocks its proof gave (C1, re-audit n°2), exactly as the contract encodes them; anything else is refused.
pub fn checkpoint_accepted(data: &[u8]) -> anyhow::Result<(Checkpoint, u8, Vec<u64>)> {
    let word = |i: usize| -> anyhow::Result<[u8; 32]> {
        data.get(32 * i..32 * i + 32).and_then(|x| x.try_into().ok()).ok_or_else(|| anyhow::anyhow!("CheckpointAccepted data of {} bytes: no word {i}", data.len()))
    };
    let small = |i: usize| -> anyhow::Result<u64> {
        let x = word(i)?;
        anyhow::ensure!(x[..24].iter().all(|b| *b == 0), "CheckpointAccepted word {i} is not a uint64");
        Ok(u64::from_be_bytes(x[24..].try_into().expect("8")))
    };
    let cp = Checkpoint {
        height: small(0)?,
        cum_work: word(1)?,
        headers_digest: word(2)?,
        deposit_root: word(3)?,
        deposit_count: small(4)?,
        anchor_root: word(5)?,
        locked_height: small(6)?,
        tip_block_id: word(7)?,
        locked_block_id: word(8)?,
        locked_cum_work: word(9)?,
    };
    let fork_depth = u8::try_from(small(10)?)?;
    anyhow::ensure!(small(11)? == 12 * 32, "CheckpointAccepted: the list is not where the contract puts it");
    let n = usize::try_from(small(12)?)?;
    anyhow::ensure!(n.checked_add(13).and_then(|x| x.checked_mul(32)) == Some(data.len()), "CheckpointAccepted data of {} bytes for {n} heights", data.len());
    let heights = (0..n).map(|i| small(13 + i)).collect::<anyhow::Result<Vec<u64>>>()?;
    Ok((cp, fork_depth, heights))
}

/// One `AdvanceOrder` of the contract v3-advance (`ADVANCER_INTERFACE.md` §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdvanceOrder {
    pub jetsam_tx_id: [u8; 32],
    pub recipient: [u8; 20],
    /// µJTM.
    pub amount: u64,
    pub fee_bps: u16,
    /// The claim owner the slow mint repays (0: the caller).
    pub refund_to: [u8; 20],
    pub evidence: [u8; 32],
}

/// An address as an ABI word.
pub fn address_word(a: &[u8; 20]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[12..].copy_from_slice(a);
    out
}

impl AdvanceOrder {
    /// The six static words of the tuple, in ABI order.
    pub fn words(&self) -> [[u8; 32]; 6] {
        [self.jetsam_tx_id, address_word(&self.recipient), w(self.amount), w(u64::from(self.fee_bps)), address_word(&self.refund_to), self.evidence]
    }
}

/// `advance(order, seenCheckpoint)`.
pub fn advance(o: &AdvanceOrder, seen: &[u8; 32]) -> Vec<u8> {
    encode_call(&format!("advance({ADVANCE_ORDER_TUPLE},bytes32)"), &[Arg::Words(o.words().to_vec()), Arg::Words(vec![*seen])])
}

/// `advanceBatch(orders, seenCheckpoint)`: a dynamic array of static tuples, then the checkpoint.
pub fn advance_batch(orders: &[AdvanceOrder], seen: &[u8; 32]) -> Vec<u8> {
    let mut out = selector(&format!("advanceBatch({ADVANCE_ORDER_TUPLE}[],bytes32)")).to_vec();
    out.extend_from_slice(&w(64));
    out.extend_from_slice(seen);
    out.extend_from_slice(&w(orders.len() as u64));
    for o in orders {
        for word in o.words() {
            out.extend_from_slice(&word);
        }
    }
    out
}

/// An Ethereum JSON-RPC endpoint (the local L1).
pub struct L1 {
    pub url: String,
    pub timeout: Duration,
    /// How the endpoint is reached (`jg-aggregate`: its configured egress, D66).
    pub egress: crate::rpc::Egress,
    /// F-04 (the user's GO, 18/12): the other endpoints of the same chain (several `--l1`), asked in turn after `url`
    /// ([`crate::rpc::in_turn`]); none: `url` alone, as before.
    more: Vec<String>,
    /// F-04: the endpoint asked first (0: `url`, i: `more[i − 1]`), the one that answered last.
    at: std::sync::atomic::AtomicUsize,
    /// F-04 with M-7: with several endpoints, each one is used only once it said this chain (`eth_chainId`, asked of
    /// it alone): one that has not (silent, or another chain) is passed over.
    chain: Option<(u64, Vec<std::sync::atomic::AtomicBool>)>,
}

/// A mined transaction.
#[derive(Clone, Debug)]
pub struct Receipt {
    pub tx_hash: String,
    pub status: bool,
    pub gas_used: u64,
    pub block_number: u64,
    pub block_timestamp: u64,
    pub logs: Vec<Value>,
}

impl L1 {
    /// Plain TCP (the rehearsal tools).
    pub fn new(url: &str) -> Self {
        Self::via(url, crate::rpc::Egress::Clearnet)
    }

    /// Reached by `egress`.
    pub fn via(url: &str, egress: crate::rpc::Egress) -> Self {
        Self { url: url.to_string(), timeout: Duration::from_secs(60), egress, more: Vec::new(), at: 0.into(), chain: None }
    }

    /// F-04 (the user's GO, 18/12): the endpoints `urls` of one L1 (several `--l1`), asked in turn: the one that
    /// answered last first; one that cannot be reached, times out or answers an HTTP error (429) is passed over for the
    /// next (a JSON-RPC error is an answer: returned as it is; but a rate limit in one, code -32005 or "429", is passed
    /// over too). One URL: [`L1::via`]. None: `None`.
    pub fn via_any(urls: &[String], egress: crate::rpc::Egress) -> Option<Self> {
        let (first, more) = urls.split_first()?;
        Some(Self { more: more.to_vec(), ..Self::via(first, egress) })
    }

    /// F-04 with M-7: with several endpoints, each one used only once it said `chain_id` itself (`eth_chainId`). One
    /// endpoint: unchanged (its chain is its caller's to check, as before).
    pub fn with_chain(self, chain_id: u64) -> Self {
        if self.more.is_empty() {
            return self;
        }
        let checked = (0..=self.more.len()).map(|_| false.into()).collect();
        Self { chain: Some((chain_id, checked)), ..self }
    }

    /// Several JSON-RPC calls in one batch ([`crate::rpc::call_batch_via`]); F-04: with several endpoints, to the one
    /// that answered last (a batch that fails is asked again call by call by its caller, those in turn).
    pub fn batch(&self, calls: &[(&str, Value)]) -> anyhow::Result<Vec<Value>> {
        let i = self.at.load(std::sync::atomic::Ordering::SeqCst);
        let url = if i == 0 { &self.url } else { self.more.get(i - 1).unwrap_or(&self.url) };
        self.chain_said(i, url)?;
        crate::rpc::call_batch_via(&self.egress, url, calls, self.timeout)
    }

    pub fn rpc(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        if self.more.is_empty() {
            return crate::rpc::call_via(&self.egress, &self.url, method, params, self.timeout);
        }
        let urls: Vec<&str> = std::iter::once(self.url.as_str()).chain(self.more.iter().map(String::as_str)).collect();
        crate::rpc::in_turn(&urls, &self.at, crate::rpc::answered, |i| {
            self.chain_said(i, urls[i])?;
            crate::rpc::call_via(&self.egress, urls[i], method, params.clone(), self.timeout)
        })
    }

    /// 22/12 (the lead): the call on Tor circuit `circuit` ([`crate::rpc::Egress::OnionCircuit`]): one endpoint reached
    /// through Tor only; any other (several endpoints, another egress): as [`L1::rpc`].
    pub fn rpc_on(&self, circuit: usize, method: &str, params: Value) -> anyhow::Result<Value> {
        match self.egress {
            crate::rpc::Egress::Onion { socks } if self.more.is_empty() => {
                let circuit = u16::try_from(circuit).map_err(|_| anyhow::anyhow!("circuit {circuit}: too large"))?;
                crate::rpc::call_via(&crate::rpc::Egress::OnionCircuit { socks, circuit }, &self.url, method, params, self.timeout)
            }
            _ => self.rpc(method, params),
        }
    }

    /// M-7 for endpoint `i` (`url`) of several: it said the chain wanted (asked once, until it does). Not said: an
    /// error that is no answer (the next endpoint is asked).
    fn chain_said(&self, i: usize, url: &str) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;
        let Some((want, checked)) = &self.chain else { return Ok(()) };
        if checked[i].load(Ordering::SeqCst) {
            return Ok(());
        }
        let said = crate::rpc::call_via(&self.egress, url, "eth_chainId", json!([]), self.timeout).and_then(|v| hex_u64(&v));
        match said {
            Ok(id) if id == *want => {
                checked[i].store(true, Ordering::SeqCst);
                Ok(())
            }
            Ok(id) => anyhow::bail!("{url}: it is chain {id} (eth_chainId), not {want}: not used"),
            Err(e) => anyhow::bail!("{url}: its chain not read (eth_chainId: {e:#}): not used before it says {want}"),
        }
    }

    /// `eth_call` of `data` at `to`.
    pub fn call(&self, to: &str, data: &[u8]) -> anyhow::Result<Vec<u8>> {
        let v = self.rpc("eth_call", json!([{"to": to, "data": format!("0x{}", hex::encode(data))}, "latest"]))?;
        Ok(hex::decode(v.as_str().unwrap_or("0x").trim_start_matches("0x"))?)
    }

    /// `eth_call` of `data` at `to`, at block `block` (a snapshot's checks read everything at one block).
    pub fn call_at(&self, to: &str, data: &[u8], block: u64) -> anyhow::Result<Vec<u8>> {
        let v = self.rpc("eth_call", json!([{"to": to, "data": format!("0x{}", hex::encode(data))}, format!("0x{block:x}")]))?;
        Ok(hex::decode(v.as_str().unwrap_or("0x").trim_start_matches("0x"))?)
    }

    /// Send from an unlocked TEST account and wait for the receipt (a
    /// reverted transaction is a receipt with `status = false`; a call the
    /// node refuses to estimate is an error carrying the revert reason).
    pub fn send(&self, from: &str, to: &str, data: &[u8]) -> anyhow::Result<Receipt> {
        // a call that would revert is not sent: its reason is the error
        let probe = json!({"from": from, "to": to, "data": format!("0x{}", hex::encode(data))});
        // probed on the pending block: it carries the time the transaction will see
        if let Err(e) = self.rpc("eth_call", json!([probe, "pending"])) {
            anyhow::bail!("reverts: {e}");
        }
        let tx = json!({"from": from, "to": to, "data": format!("0x{}", hex::encode(data)), "gas": "0x1c9c380"});
        let hash = self.rpc("eth_sendTransaction", json!([tx]))?;
        let hash = hash.as_str().ok_or_else(|| anyhow::anyhow!("no transaction hash"))?.to_string();
        for _ in 0..600 {
            let r = self.rpc("eth_getTransactionReceipt", json!([hash]))?;
            if !r.is_null() {
                let block_number = hex_u64(&r["blockNumber"])?;
                let b = self.rpc("eth_getBlockByNumber", json!([format!("0x{block_number:x}"), false]))?;
                return Ok(Receipt {
                    tx_hash: hash,
                    status: hex_u64(&r["status"])? == 1,
                    gas_used: hex_u64(&r["gasUsed"])?,
                    block_number,
                    block_timestamp: hex_u64(&b["timestamp"])?,
                    logs: r["logs"].as_array().cloned().unwrap_or_default(),
                });
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        anyhow::bail!("no receipt for {hash}")
    }

    /// The latest block's timestamp.
    pub fn now(&self) -> anyhow::Result<u64> {
        let b = self.rpc("eth_getBlockByNumber", json!(["latest", false]))?;
        hex_u64(&b["timestamp"])
    }

    /// The time the NEXT block will carry, as far as this host can say: the
    /// latest block's timestamp, or this host's clock if later (a local L1
    /// that mines on demand keeps the time of its last transaction).
    pub fn next_time(&self) -> anyhow::Result<u64> {
        Ok(self.now()?.max(crate::now_unix()))
    }

    /// `eth_getStorageAt`.
    pub fn storage(&self, to: &str, slot: &[u8; 32]) -> anyhow::Result<[u8; 32]> {
        let v = self.rpc("eth_getStorageAt", json!([to, format!("0x{}", hex::encode(slot)), "latest"]))?;
        crate::parse32(v.as_str().unwrap_or_default())
    }

    /// E-1 (audit 2026-11-10): the logs of `address` under `topics` in the blocks `from..=to`; an answer that is
    /// not a list (`null`, an object, a string) is an error, never "no event".
    pub fn logs(&self, address: &str, topics: Value, from: u64, to: u64) -> anyhow::Result<Vec<Value>> {
        let filter = json!([{"address": address, "fromBlock": format!("0x{from:x}"), "toBlock": format!("0x{to:x}"), "topics": topics}]);
        match self.rpc("eth_getLogs", filter)? {
            Value::Array(logs) => Ok(logs),
            other => anyhow::bail!("eth_getLogs {from}..={to} answered {} instead of a list of logs", printable(&other.to_string())),
        }
    }

    /// E-1: the block up to which logs may be read now, `confirmations` below `eth_blockNumber`, and its timestamp;
    /// an error when the endpoint does not serve that block itself (a number ahead of its own chain: logs read up to
    /// it would leave every later event unread).
    pub fn readable_head(&self, confirmations: u64) -> anyhow::Result<(u64, u64)> {
        let latest = hex_u64(&self.rpc("eth_blockNumber", json!([]))?)?;
        let head = latest.saturating_sub(confirmations);
        let b = self.rpc("eth_getBlockByNumber", json!([format!("0x{head:x}"), false]))?;
        anyhow::ensure!(
            hex_u64(&b["number"]).ok() == Some(head),
            "eth_blockNumber says {latest}, but the endpoint does not serve block {head} ({latest} − {confirmations}): no log is read past it"
        );
        Ok((head, hex_u64(&b["timestamp"])?))
    }
}

/// E-8 (audit 2026-11-10): blocks per `eth_getLogs` query of [`L1::newest_logs`] (an endpoint bounds the range of
/// one query: 50 000 blocks at publicnode).
pub const LOG_WINDOW: u64 = 5_000;

impl L1 {
    /// E-8: the logs of `address` under `topics` in the blocks from `from` to the latest, read in windows of
    /// [`LOG_WINDOW`] blocks from the newest down, up to the first window that holds any: that window's logs (none:
    /// an empty list).
    pub fn newest_logs(&self, address: &str, topics: Value, from: u64) -> anyhow::Result<Vec<Value>> {
        let mut to = hex_u64(&self.rpc("eth_blockNumber", json!([]))?)?;
        while to >= from {
            let low = to.saturating_sub(LOG_WINDOW - 1).max(from);
            let logs = self.logs(address, topics.clone(), low, to)?;
            if !logs.is_empty() || low == from {
                return Ok(logs);
            }
            to = low - 1;
        }
        Ok(Vec::new())
    }
}

/// At most 200 characters of an endpoint's answer, as it may appear in a log.
fn printable(text: &str) -> String {
    text.chars().take(200).map(|c| if c.is_control() { '?' } else { c }).collect()
}

/// A `0x…` quantity.
pub fn hex_u64(v: &Value) -> anyhow::Result<u64> {
    let text = v.as_str().ok_or_else(|| anyhow::anyhow!("not a quantity: {v}"))?;
    Ok(u64::from_str_radix(text.trim_start_matches("0x"), 16)?)
}

#[cfg(test)]
#[path = "l1_tests.rs"]
mod tests;
