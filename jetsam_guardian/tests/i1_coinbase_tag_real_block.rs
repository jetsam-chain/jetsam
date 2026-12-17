//! I1 (17/12): the co-signer reads the coinbase tag of a REAL public-network block, served by a 1.7.3 node
//! (block 69 386 and the header of 69 385, read on 17/12/2026): 69 386 is past v1.7.2's J (67 680) and below R, the
//! tag in force there is 172 and it carries it. Its body changed under the same header (a coinbase claiming 2 µJTM
//! less) is refused (tx_root), and so are bytes that are not the block asked.

use jetsam_chain::block::Block;
use jetsam_chain::block_header::block_id;
use jetsam_guardian::cosign::block_tag_from_bytes;

const BLOCK: &[u8] = include_bytes!("fixtures/mainnet-block-69386.bin");
const PARENT: &[u8] = include_bytes!("fixtures/mainnet-header-69385.bin");

#[cfg(not(feature = "testnet"))]
#[test]
fn a_real_block_carries_the_tag_in_force_and_another_amount_does_not() {
    let block = Block::from_bytes(BLOCK).unwrap();
    assert_eq!(block.header.height, 69_386);
    let id = block_id(&block.header);
    assert_eq!(block_tag_from_bytes(BLOCK, &id, PARENT).unwrap(), Some(true), "the 1.7.2 tag at 69 386");

    let mut other = block.clone();
    other.transactions[0].body.outputs[0].amount -= 2;
    let raw = other.to_bytes();
    let e = block_tag_from_bytes(&raw, &id, PARENT).unwrap_err().to_string();
    assert!(e.contains("tx_root"), "another body under the same header: {e}");

    assert!(block_tag_from_bytes(BLOCK, &[9; 32], PARENT).is_err(), "bytes of another block");
    assert!(block_tag_from_bytes(&BLOCK[..100], &id, PARENT).is_err(), "bytes that are no block");
}

// ---------------------------------------------------------------- the co-signer on a fake node (its RPC), real blocks

use jetsam_guardian::chain::{Chain, HeaderInfo};
use jetsam_guardian::checkpoint::Checkpoint;
use jetsam_guardian::cosign::{check_past_r, Nodes, PastR, Refusal};
use jetsam_guardian::rpc::{Egress, NodeClient};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;

/// A fake node on 127.0.0.1 answering `getChainInfo` (with `node_version` when `version` is some: a 1.7.3 node says
/// none, as the public network's nodes answered on 17/12) and `getBlock(h)` from `blocks`.
fn fake_node(version: Option<&'static str>, blocks: Vec<(u64, Vec<u8>)>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut s) = conn else { continue };
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let req: Value = loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break Value::Null;
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&raw[..i]).to_ascii_lowercase();
                    let len: usize = head.lines().find_map(|l| l.strip_prefix("content-length:")).unwrap().trim().parse().unwrap();
                    while raw.len() < i + 4 + len {
                        let n = s.read(&mut buf).unwrap_or(0);
                        raw.extend_from_slice(&buf[..n]);
                    }
                    break serde_json::from_slice(&raw[i + 4..i + 4 + len]).unwrap_or(Value::Null);
                }
            };
            let result = match req["method"].as_str().unwrap_or_default() {
                "jetsam_getChainInfo" => match version {
                    Some(v) => json!({"height": 69_386, "node_version": v}),
                    None => json!({"height": 69_386}),
                },
                "jetsam_getBlock" => {
                    let h = req["params"][0].as_u64().unwrap_or(0);
                    blocks.iter().find(|(x, _)| *x == h).map_or(Value::Null, |(_, b)| json!(hex::encode(b)))
                }
                _ => Value::Null,
            };
            let body = json!({"jsonrpc": "2.0", "id": req["id"].clone(), "result": result}).to_string();
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
        }
    });
    format!("http://127.0.0.1:{port}")
}

/// The co-signer's chain: 69 385 then 69 386 (the real headers), and a point whose tip is 69 386 with R = 69 386.
fn real() -> (Chain, Checkpoint, PastR) {
    let block = Block::from_bytes(BLOCK).unwrap();
    let mut chain = Chain::from_genesis(HeaderInfo::from_raw(PARENT).unwrap());
    chain.extend(HeaderInfo::from_header(&block.header)).unwrap();
    let id = block_id(&block.header);
    let cp = Checkpoint {
        height: 69_386,
        cum_work: [0; 32],
        headers_digest: [0; 32],
        deposit_root: [0; 32],
        deposit_count: 0,
        anchor_root: [0; 32],
        locked_height: 69_386,
        tip_block_id: id,
        locked_block_id: id,
        locked_cum_work: [0; 32],
    };
    (chain, cp, PastR { r: Some(69_386), pins: None, r_tagged: None })
}

/// The defect of 17/12, end to end over RPC: a co-signer on a 1.7.3 node (it says no version) past R is not signed.
#[cfg(not(feature = "testnet"))]
#[test]
fn i1_a_co_signer_on_a_1_7_3_node_past_r_does_not_sign() {
    let (chain, cp, mut past) = real();
    let url = fake_node(None, vec![(69_386, BLOCK.to_vec())]);
    let nodes = [NodeClient::fill(&url, Egress::Clearnet)];
    let r = check_past_r(&chain, &cp, &mut past, &mut Nodes { nodes: &nodes, chain: &chain });
    match r {
        Err(Refusal::NotReady(why)) => assert!(why.contains("update it to 1.7.4"), "{why}"),
        other => panic!("a 1.7.3 node past R: {other:?}"),
    }
    // two nodes, one 1.7.4 and one 1.7.3: still refused (every configured node)
    let ok = fake_node(Some("1.7.4"), vec![(69_386, BLOCK.to_vec())]);
    let nodes = [NodeClient::fill(&ok, Egress::Clearnet), NodeClient::fill(&url, Egress::Clearnet)];
    assert!(matches!(check_past_r(&chain, &cp, &mut past, &mut Nodes { nodes: &nodes, chain: &chain }), Err(Refusal::NotReady(_))));
}

/// The same over RPC on a 1.7.4 node: the real block read, its tag checked (172 is the one in force at 69 386 in this
/// build); a node serving no body, or another body under the same header, is NOT_READY, never signed.
#[cfg(not(feature = "testnet"))]
#[test]
fn i1_on_a_1_7_4_node_the_real_block_is_read_and_its_tag_checked() {
    let (chain, cp, mut past) = real();
    let url = fake_node(Some("1.7.4"), vec![(69_386, BLOCK.to_vec())]);
    let nodes = [NodeClient::fill(&url, Egress::Clearnet)];
    assert_eq!(check_past_r(&chain, &cp, &mut past, &mut Nodes { nodes: &nodes, chain: &chain }), Ok(()));
    assert_eq!(past.r_tagged, Some(cp.tip_block_id));

    let mut other = Block::from_bytes(BLOCK).unwrap();
    other.transactions[0].body.outputs[0].amount -= 2;
    for served in [vec![], vec![(69_386, other.to_bytes())]] {
        let (chain, cp, mut past) = real();
        let url = fake_node(Some("1.7.4"), served);
        let nodes = [NodeClient::fill(&url, Egress::Clearnet)];
        assert!(matches!(check_past_r(&chain, &cp, &mut past, &mut Nodes { nodes: &nodes, chain: &chain }), Err(Refusal::NotReady(_))));
    }
}
