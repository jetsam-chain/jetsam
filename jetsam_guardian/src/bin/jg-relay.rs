// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! `jg-relay` — the production relayer of the bridge (T4.10, contract v3-advance, D72). The policy is
//! `jetsam_guardian::relayer`; this program reads, decides, proves, sends and keeps:
//!
//! * the Jetsam chain from its nodes (headers recomputed: ids, links, work), every block above F read
//!   while a source serves it (A5-7: every node's `getBlock` (22 blocks), then their long retention of
//!   deposit blocks `getDepositBlock`, then the `archive_mirrors`; a failing source never stops the others
//!   nor the next blocks), its deposits taken with the node's rule, the body of every deposit block archived
//!   and published (`<publish_dir>/blocks/`); a body no source serves verifiable is MISSING (retried): no
//!   point of this relayer locks it until a source serves it, or an operator imports it or acknowledges it;
//!   RELFIX2 (D171): a body a source served for the block (its header checked) that this build cannot read is
//!   UNREADABLE, blocking alike: its bytes kept (`<state_dir>/archive/unreadable/`), read again at every start and
//!   every retry with this build's rules (an upgraded jg-relay reads them, the nodes may have pruned them);
//!   BODYFIX: read the same way while a proof runs (a point's or a claim's), every minute (`relayer::while_proving_every`);
//! * every checkpoint the contract accepted (`CheckpointAccepted`: anyone may submit), with its context
//!   when it is on this chain;
//! * a point every `cadence_secs` (D-AV3), started `prove_ahead_secs` early (A5-6, 900 s by default), at
//!   once when the contract has stalled, and as soon as the chain allows it under the fast cadence (A5-5:
//!   MN-5 refused a point, or the chain's work rate fell below 60 % of the tip's target), proven by
//!   `[prover]` against the contract's current tip, its block and its locked block (A5-4, N1: a proof made
//!   against a former tip is void), only
//!   when `min_nodes` nodes have its tip and its locked block; in standby (`standby_after_secs`, A-2: a second
//!   relayer), only once the contract's newest point is that old on the L1 clock, whatever the cadence;
//! * every point's deposit tree rebuilt (N2 of the re-audit A5: a submitter may leave whole deposit blocks
//!   out; C1 of the re-audit n°2: which blocks it gave is in its `CheckpointAccepted`, the tree is rebuilt from
//!   that list) and such a point extended when it is the tip, an ALERT for each block left out, and before
//!   finalizing a point that leaves blocks out;
//! * `finalizeSlow` of the highest point stable for 24 h; `claimDeposit` of every unminted deposit of the
//!   final root (a mint, or the repayment of its advance), and `<publish_dir>/final.json` (what a claimer,
//!   the advance robot first, needs to claim by itself); an ALERT naming every deposit under the final point
//!   that no root of its branch holds (claimable only by `claimDepositDirect`), each queued for it at once (C1,
//!   option B: the relayer's own `claim-direct`);
//! * the queued `claim-direct` requests (its own and the operator's, A5-22): the claim program's proof (`[prover]
//!   claim_command`) and `claimDepositDirect` against the final anchor root, within `claim_direct_daily_gas`;
//! * its own transactions signed by its hot key (`[signer]`), written ahead before they leave the host.
//!
//! Egress (A4-1, D60, D66): nodes and L1 through Tor or on the loopback only (the private rehearsal's
//! clearnet: its bridge only). Operator commands: `acknowledge <height> <reason>`, `import-block <height>
//! <file>` (the relayer stopped: refused while it holds `<state_dir>/lock`, T7.7), `print-genesis <locked height>`,
//! `claim-direct <height> <txid>` (queued for the running relayer). `jg-relay watch --config <watch.toml>`: the passive
//! watcher (A-2, `jetsam_guardian::watch`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use jetsam_chain::consensus::vault::VaultRules;
use jetsam_guardian::chain::{Chain, HeaderInfo};
use jetsam_guardian::checkpoint::genesis_checkpoint;
use jetsam_guardian::l1::{self, L1};
use jetsam_guardian::l1tx::{L1Tx, Recovered};
use jetsam_guardian::observer::NodeSource;
use jetsam_guardian::relay::checkpoint_due;
use jetsam_guardian::relayer::{self, Archive, CommandProver, Known, MockProver, NoProver, NoSubmission, ProofRequest, Prover, RelayConfig};
use jetsam_guardian::rpc::NodeClient;
use jetsam_guardian::{cosign, now_unix, parse32, snapshot, u256};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_term(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn log(msg: &str) {
    eprintln!("{} jg-relay {msg}", now_unix());
}

fn word(data: &[u8], i: usize) -> [u8; 32] {
    data.get(32 * i..32 * i + 32).and_then(|w| w.try_into().ok()).unwrap_or([0u8; 32])
}

fn word_u64(data: &[u8], i: usize) -> u64 {
    u64::from_be_bytes(word(data, i)[24..].try_into().expect("8"))
}

fn hex0x(b: &[u8]) -> String {
    format!("0x{}", hex::encode(b))
}

/// The contract's errors this program meets, by selector.
fn reason_name(text: &str) -> String {
    for name in [
        "WindowCapReached()",
        "OutstandingCapReached()",
        "MintPathsPaused()",
        "AlreadyMinted(bytes32)",
        "FinalityDelayNotElapsed()",
        "NotCanonical()",
        "AlreadyFinal()",
        "InsufficientWork()",
        "HeightNotAdvancing()",
        "ParentBeforeFinal()",
        "ForkTooDeep()",
        "WorkRateTooLow()",
        "TimestampTooFarAhead()",
        "MustExtendTip()",
        "InvalidProof()",
        "NotInitialized()",
    ] {
        if text.contains(&hex::encode(l1::selector(name))) {
            return name.trim_end_matches("()").split('(').next().unwrap_or(name).to_string();
        }
    }
    "refused".into()
}

/// What the relayer keeps across a restart (`state.json`).
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct State {
    /// checkpointId (hex) → what is known of it.
    known: HashMap<String, Known>,
    /// The last L1 block whose `CheckpointAccepted` logs were read.
    logs_to: u64,
    /// txids whose mint was seen.
    minted: HashSet<String>,
    /// The final point last published.
    published_final: String,
    /// A5-5: the fast cadence is on.
    #[serde(default)]
    fast: bool,
    /// A5-5: a `WorkRateTooLow` refusal (planned or reverted) since the last accepted point.
    #[serde(default)]
    work_rate_refused: bool,
    /// N2: the points whose unknown tree was alerted (once each).
    #[serde(default)]
    tree_unknown_alerted: HashSet<String>,
    /// N2: the final point whose deposits left out of every root were last alerted.
    #[serde(default)]
    direct_alerted: String,
    /// C1: (L1 time, gas used) of the `claimDepositDirect` sent in the last 24 h (`claim_direct_daily_gas`).
    #[serde(default)]
    direct_gas: Vec<(u64, u64)>,
    /// A5-13: its own transactions reverted in a row, none explained by a race (`relayer::after_own_receipt`).
    #[serde(default)]
    reverts: u32,
    /// M5-2 (audit n°2): the seconds from the last plan to its proof ready (MN-5 is judged at now + this + inclusion).
    #[serde(default)]
    proof_secs: Option<u64>,
    /// M-3 (external audit 2026-11-18), D-0: the host times of its own transactions' reverts in the last `D_SLOW`, raced or not.
    #[serde(default)]
    revert_times: Vec<u64>,
}

struct Relay {
    cfg: RelayConfig,
    l1: L1,
    tx: L1Tx,
    bridge: String,
    rules: VaultRules,
    nodes: Vec<NodeClient>,
    chain: Chain,
    archive: Archive,
    state: State,
    /// BODYFIX: shared, so that the relayer reads its chain and archives the new bodies while it proves.
    prover: Rc<dyn Prover>,
    /// BODYFIX: how often it does, while a proof runs (`relayer::while_proving_every`).
    while_proving_every: Duration,
    events: PathBuf,
    /// N2: (deposit blocks read, points known) at the last rebuild of the trees: rebuilt again only when
    /// one of them changed (C1: a rebuild from a point's list is one root per point not rebuilt yet).
    trees_at: Option<(usize, usize)>,
    /// E-1: the timestamp of L1 block `state.logs_to` when the last `learn` read every block up to it (0: none yet).
    read_to_time: u64,
    /// E-1: when the points the contract names and this relayer does not know were last read again by their ids.
    reread_at: Option<u64>,
    /// A-2: the contract's tip this standby relayer last took over from (alerted once each).
    standby_takeover: Option<[u8; 32]>,
    /// GU-3: each node's steps in a row off the relayer's chain.
    node_off: Vec<u32>,
    /// BRIDGE2 (MN5CT §9 S1): the bridge's MN-5 rule, read from it at start (`MN5_MAX_ELAPSED()`).
    mn5_rule: relayer::Mn5Rule,
    /// M-1: the strict profiles take a node's header only with its ASERT target and its proof of work.
    check_headers: bool,
    /// M-1: the ids of the headers whose proof of work was checked.
    pow_checked: HashSet<[u8; 32]>,
    /// F-4: a halt whose latch could not be written still holds this process (until it stops).
    halt_unlatched: Option<String>,
    /// M-10: when each alert was last sent through the alert command (at most once an hour each).
    alerted_at: HashMap<String, u64>,
    /// M-10: steps in a row that ended in an error.
    failed_steps: u32,
    /// E-1 (c): the last sync read every header its nodes announced (none left past MAX_HEADERS_PER_STEP).
    caught_up: bool,
    /// C1-b: catching up at the last step (`relayer::catching_up`; said when it changes).
    catch_up: bool,
    /// M-13: the tip id and host time of the chain last kept in `<state_dir>/chain.bin`.
    chain_kept: ([u8; 32], u64),
    /// v1.7.4: `[cosign] only = true`: this process only co-signs (no step sends anything).
    cosign: Option<CosignService>,
    /// v1.7.4 G2: a submitting relayer's co-signers (checked against the bridge's `signers()` at the start).
    quorum: Option<Quorum>,
}

/// v1.7.4 G2: the co-signers a submitting relayer asks, in the order of `[quorum]`.
#[derive(Clone)]
struct Quorum {
    names: Vec<String>,
    urls: Vec<String>,
    /// F3: each co-signer's token (`token_file`), None for the cold key and on the rehearsal without one.
    tokens: Vec<Option<zeroize::Zeroizing<String>>>,
    signers: Vec<[u8; 20]>,
    egress: jetsam_guardian::rpc::Egress,
    chain_id: u64,
    bridge: [u8; 20],
}

/// v1.7.4 G2: a co-signer's answer is awaited this long.
const COSIGN_ASK_SECS: u64 = 60;

/// v1.7.4: the co-signer's service: its key (one of the bridge's five signers, EIP-712 digests only), its loopback
/// listener, what it read at its last step.
struct CosignService {
    key: cosign::LockedSigner,
    /// None: `cosign --manual` (G4, the cold key: one request read from a file, no socket). F3: the requests are read
    /// on the listener's own threads (the collector's token checked, one deadline a request); the main loop answers.
    listener: Option<jetsam_guardian::cosign_net::Listener>,
    /// F3: connections closed unanswered, as last logged.
    refused_logged: u64,
    /// P2 (F02-P2-DESIGN.md §6): the old wJTM's first block (`[cosign] old_wjtm_from_block`), and the scan of its logs
    /// from there on every `[cosign] base_rpcs` endpoint, in its own threads (None: not configured, or this build has
    /// no snapshot minter for this bridge); its status as last logged (host time, line).
    old_wjtm_from: Option<u64>,
    scanner: Option<snapshot::Scanner>,
    scan_logged: (u64, String),
    /// P2 (§6 (7), the lead's decision 1): gate A read as `g-gates` reads it (`[cosign] gates_config`), in its own
    /// thread (None: not configured, no snapshot root is signed).
    gate_a: Option<jetsam_guardian::g_gates::GateAWatch>,
    /// I1 (17/12): R, its crossing pins once declared, and the block at R last found tagged.
    past_r: cosign::PastR,
    chain_id: u64,
    bridge: [u8; 20],
    /// The bridge genesis's locked height (`anchorBase() − 1`), None before the genesis.
    gl: Option<u64>,
    /// Requests answered in the current minute (host clock), and that minute.
    served: (u64, u32),
}

/// P2: the scan's status is logged at most this often (when it changed).
const SNAPSHOT_SCAN_LOG_EVERY_SECS: u64 = 300;

impl CosignService {
    /// P2: what Base says for a root request at B (every endpoint's scan and reads at B), or why not.
    fn base_at(&self, b: u64) -> Result<Vec<snapshot::EndpointAtB>, cosign::Refusal> {
        match (&self.old_wjtm_from, &self.scanner) {
            (None, _) => Err(cosign::Refusal::NotReady("[cosign] old_wjtm_from_block is not configured: no snapshot root is signed".into())),
            (_, None) => Err(cosign::Refusal::NotReady("no scan of the old wJTM: this build has no snapshot minter for this bridge".into())),
            (_, Some(s)) => s.reads_at(b),
        }
    }

    /// P2 (§6 (7)): gate A now, as its thread last read it, or why not.
    fn gate_a_now(&self) -> Result<jetsam_guardian::g_gates::Gate, cosign::Refusal> {
        match &self.gate_a {
            None => Err(cosign::Refusal::NotReady("[cosign] gates_config is not configured: gate A is not read, no snapshot root is signed".into())),
            Some(w) => w.current(now_unix()),
        }
    }
}

/// v1.7.4: at most this many requests a minute are answered (the others are closed unanswered): a collector asks
/// once per point and per round.
const COSIGN_PER_MINUTE: u32 = 30;

/// M-13: the chain is kept at most this often (and at the stop).
const KEEP_CHAIN_EVERY_SECS: u64 = 600;

/// M-10: the same alert goes through the alert command at most this often (every one is in the log).
const ALERT_REPEAT_SECS: u64 = 3_600;
/// M-10: steps in a row ending in an error before it is alerted.
const FAILED_STEPS_ALERT: u32 = 10;

/// E-1: the points the contract names (its tip, its final point) and this relayer does not know are read again by
/// their ids at most this often.
const REREAD_EVERY_SECS: u64 = 600;

impl Relay {
    /// M-10 (external audit 2026-11-18): an alert, in the log and through the operator's `alert_command` (argv, no
    /// shell, run apart and bounded: the relayer never waits for it), the same event at most once an hour.
    /// Its log line is the one the relayer wrote before (`ALERT <EVENT> <detail>`), which its tests and its operators read.
    fn alert(&mut self, event: &str, detail: &str) {
        self.alert_as(&format!("ALERT {event} {detail}"), event, detail);
    }

    /// An alert whose log line is `line` (a line older than the alert command kept as it was).
    fn alert_as(&mut self, line: &str, event: &str, detail: &str) {
        log(line);
        if self.cfg.alert_command.is_empty() {
            return;
        }
        let now = now_unix();
        if self.alerted_at.get(event).is_some_and(|t| now < t + ALERT_REPEAT_SECS) {
            return;
        }
        self.alerted_at.insert(event.to_string(), now);
        let argv = jetsam_guardian::watch::substitute(&self.cfg.alert_command, &[("{event}", event), ("{detail}", detail)]);
        let event = event.to_string();
        std::thread::spawn(move || match jetsam_guardian::watch::run_command(&argv, Duration::from_secs(300)) {
            Ok(st) if st.success() => {}
            Ok(st) => log(&format!("ALERT ALERT_COMMAND_FAILED {event}: {st}")),
            Err(e) => log(&format!("ALERT ALERT_COMMAND_FAILED {event}: {e:#}")),
        });
    }

    /// F-4: the latched halt, or one this process could not latch.
    fn halted(&self) -> Option<String> {
        relayer::relay_halted(&self.cfg.state_dir).or_else(|| self.halt_unlatched.clone())
    }

    fn event(&self, mut v: Value) {
        if let Some(o) = v.as_object_mut() {
            o.insert("t".into(), json!(now_unix()));
        }
        // I-2 (decision D-7): rolled over past EVENTS_MAX_BYTES
        let _ = relayer::append_event(&self.events, &v.to_string(), relayer::EVENTS_MAX_BYTES);
    }

    fn view(&self, sig: &str, args: &[u8]) -> anyhow::Result<Vec<u8>> {
        let mut data = l1::selector(sig).to_vec();
        data.extend_from_slice(args);
        self.l1.call(&self.bridge, &data)
    }

    /// `isMinted(txid)`, false when it cannot be read.
    fn minted_now(&self, txid: &[u8; 32]) -> bool {
        self.view("isMinted(bytes32)", txid).is_ok_and(|v| word(&v, 0)[31] == 1)
    }

    /// A5-13: the receipt of one of its own transactions; `raced`: a reverted one is explained by another transaction
    /// landing first. `MAX_CONSECUTIVE_REVERTS` unexplained reverts in a row latch `HALT_REPEATED_REVERTS` in
    /// `<state_dir>/HALT`: it then sends nothing until an operator removes the file (D41).
    /// True when the halt is reached now (the caller sends nothing more).
    fn receipt_seen(&mut self, label: &str, status: bool, raced: bool) -> bool {
        // M-3, D-0: every revert counts toward a bound over D_SLOW of the host's clock, raced or not, above every point
        // an honest relayer plans there
        let cap = relayer::max_reverts(self.cfg.cadence_secs);
        let halt = relayer::after_own_revert_receipt(&mut self.state.reverts, &mut self.state.revert_times, status, raced, now_unix(), cap);
        if !status {
            let n = self.state.reverts;
            log(&format!("{label} reverted ({}; {n} unexplained in a row)", if raced { "another transaction landed first" } else { "unexplained" }));
        }
        let Some(code) = halt else { return false };
        let why = if code == relayer::HALT_REVERT_BUDGET {
            // counted afresh once an operator removes the halt
            self.state.revert_times.clear();
            format!("{cap} of its transactions reverted in {} s, races included", relayer::D_SLOW)
        } else {
            format!("{} of its transactions reverted in a row", jetsam_guardian::fill::MAX_CONSECUTIVE_REVERTS)
        };
        match relayer::latch_relay_halt(&self.cfg.state_dir, code) {
            Ok(()) => self.alert("HALT", &format!("{code}: {why} (latched in {}; an operator removes it)", self.cfg.state_dir.join("HALT").display())),
            Err(e) => {
                // F-4: not written, it still holds this process
                self.halt_unlatched = Some(code.to_string());
                self.alert("HALT", &format!("{code}: {why}; NOT LATCHED ({e:#}): it holds this process until it stops"));
            }
        }
        self.event(json!({"event": "halt", "reason": code}));
        true
    }

    /// M-13 (external audit 2026-11-18): the chain kept in `<state_dir>/chain.bin` (`force`: at the stop), when its tip
    /// moved, at most every KEEP_CHAIN_EVERY_SECS: a restart reads only what came since, not every header from the genesis.
    fn keep_chain(&mut self, force: bool) {
        let now = now_unix();
        let tip = self.chain.tip_id();
        if tip == self.chain_kept.0 || (!force && now < self.chain_kept.1 + KEEP_CHAIN_EVERY_SECS) {
            return;
        }
        match jetsam_guardian::write_atomic(&self.cfg.state_dir.join("chain.bin"), &relayer::chain_to_bytes(&self.chain)) {
            Ok(()) => self.chain_kept = (tip, now),
            Err(e) => log(&format!("chain.bin not written: {e:#}")),
        }
    }

    fn save(&self) {
        // A5-14 (re-audit R5): synced around its rename, as jg-fill's
        let path = self.cfg.state_dir.join("state.json");
        match serde_json::to_string(&self.state) {
            Ok(text) => {
                if let Err(e) = jetsam_guardian::write_atomic(&path, text.as_bytes()) {
                    log(&format!("ALERT STATE NOT SAVED: {e:#}"));
                }
            }
            Err(e) => log(&format!("ALERT STATE NOT SAVED: {e}")),
        }
        if let Err(e) = self.archive.save() {
            log(&format!("ARCHIVE INDEX NOT SAVED: {e:#}"));
        }
    }

    /// The chain from every node in turn (GU-3, audit n°2: not only the first that answers — node 0 stuck behind, or on
    /// a branch the relayer does not follow, no longer holds it back): common ancestor, then the new headers. A node off
    /// the relayer's chain for [`relayer::NODE_OFF_CHAIN_ALERT_STEPS`] steps in a row is said once. An error only when
    /// no node could be read.
    fn sync(&mut self) -> anyhow::Result<bool> {
        let mut last = None;
        let mut read = false;
        self.caught_up = true;
        self.node_off.resize(self.nodes.len(), 0);
        for i in 0..self.nodes.len() {
            let (on_ours, why) = match self.sync_from(i) {
                Ok(on_ours) => {
                    read = true;
                    (on_ours, String::new())
                }
                Err(e) => {
                    let why = format!(" (last: {e:#})");
                    last = Some(e);
                    (false, why)
                }
            };
            let (count, say) = relayer::node_off_chain_step(self.node_off[i], on_ours);
            self.node_off[i] = count;
            if say {
                let name = self.cfg.nodes[i].name.clone();
                let detail = format!(
                    "node {name}: not on this relayer's chain (tip {}) for {count} steps in a row (behind, on a branch \
                     not followed, or not answering){why}: it does not count toward min_nodes = {}",
                    self.chain.tip_height(),
                    self.cfg.min_nodes
                );
                self.alert("NODE_OFF_OUR_CHAIN", &detail);
                self.event(json!({"event": "node_off_chain", "node": name, "steps": count, "tip": self.chain.tip_height()}));
            }
        }
        if read {
            return Ok(self.caught_up);
        }
        Err(last.unwrap_or_else(|| anyhow::anyhow!("no node")))
    }

}

/// M-1: the next header of `chain` from a node, its target and proof of work checked on the strict profiles (`check`;
/// `cache`: the ids whose proof of work was checked).
fn admit(check: bool, cache: &mut HashSet<[u8; 32]>, chain: &Chain, hd: &HeaderInfo) -> anyhow::Result<()> {
        if !check {
            return Ok(());
        }
        let mut pow = |h: &HeaderInfo| {
            if cache.contains(&h.id) {
                return true;
            }
            let mut src = h.raw.as_slice();
            let ok = jetsam_chain::block_header::BlockHeader::decode(&mut src).ok().is_some_and(|b| jetsam_chain::consensus::pow::validate_pow(&b).is_ok());
            if ok {
                cache.insert(h.id);
            }
            ok
        };
        relayer::admit_header(chain, hd, &jetsam_bridge_program::rules::PRODUCTION, &mut pow)
            .map_err(|why| anyhow::anyhow!("header {} (0x{}) refused: {why}", hd.height, hex::encode(hd.id)))
}

impl Relay {

    /// One node's chain against the relayer's: true when, after it, the node's tip is the relayer's or above it, on it.
    fn sync_from(&mut self, i: usize) -> anyhow::Result<bool> {
        let tip = self.nodes[i].tip_height()?;
        let top = self.chain.tip_height().min(tip);
        // E-1 (b): found in ≈ 2·log2(top) reads, never one per block
        let (n, chain) = (&mut self.nodes[i], &self.chain);
        let common = relayer::common_ancestor(top, &mut |h| Ok(n.block_hash(h)? == chain.id_at(h)))?;
        // a node that is only behind agrees up to its tip: nothing is dropped (its lag is no reorganization)
        if common < top {
            let from = self.chain.tip_height();
            // GU-3: the node's branch read whole before anything is dropped (its work against the relayer's chain)
            let mut branch = self.chain.clone();
            branch.truncate_above(common);
            // E-1 (c), M-1: a bounded number of headers, each one's target and proof of work checked
            for h in relayer::headers_to_read(common, tip) {
                let Some(hd) = self.nodes[i].header(h)? else { break };
                admit(self.check_headers, &mut self.pow_checked, &branch, &hd)?;
                branch.extend(hd)?;
            }
            let ours = self.chain.work_at(from).expect("the tip's work");
            let theirs = branch.work_at(branch.tip_height()).expect("the tip's work");
            // E-5: deeper than eight blocks, or below a known point's locked block: never on one node's word; GU-3: nor
            // onto a branch with no more work than the relayer's chain
            let floor = self.state.known.values().filter(|k| self.chain.id_at(k.cp.locked_height) == Some(k.cp.locked_block_id)).map(|k| k.cp.locked_height).max().unwrap_or(0);
            if !relayer::reorg_on_one_nodes_word(from, common, floor, &ours, &theirs) {
                let first = self.nodes[i].block_hash(common + 1)?;
                let mut agree = 0;
                for n in &mut self.nodes {
                    if first.is_some() && n.block_hash(common + 1).ok().flatten() == first {
                        agree += 1;
                    }
                }
                if agree < self.cfg.min_nodes {
                    let name = self.cfg.nodes[i].name.clone();
                    if relayer::reorg_needs_nodes(from, common, floor) {
                        let detail = format!(
                            "node {name}: a reorganization from {from} down to {common} (locked floor {floor}) whose block {} {agree} of the nodes serve, min_nodes = {}: not followed",
                            common + 1,
                            self.cfg.min_nodes
                        );
                        self.alert("DEEP_REORG_REFUSED", &detail);
                    } else {
                        log(&format!(
                            "node {name}: its branch from {common} (tip {}) has no more work than this relayer's chain (tip {from}) and {agree} of the nodes serve its block {}, min_nodes = {}: not followed (GU-3)",
                            branch.tip_height(),
                            common + 1,
                            self.cfg.min_nodes
                        ));
                    }
                    self.event(json!({"event": "reorg_refused", "from": from, "to": common, "node": name, "agree": agree}));
                    anyhow::bail!("node {name}: reorganization to {common} refused");
                }
            }
            self.chain = branch;
            self.archive.follow(&self.chain);
            self.event(json!({"event": "reorg", "from": from, "to": common, "node": self.cfg.nodes[i].name}));
            return Ok(true);
        }
        // E-1 (c), M-1: a bounded number of headers a step, each one's target and proof of work checked
        let range = relayer::headers_to_read(self.chain.tip_height(), tip);
        let capped = *range.end() < tip;
        for h in range {
            let Some(hd) = self.nodes[i].header(h)? else { break };
            admit(self.check_headers, &mut self.pow_checked, &self.chain, &hd)?;
            self.chain.extend(hd)?;
        }
        if capped && self.chain.tip_height() < tip {
            self.caught_up = false;
        }
        Ok(tip >= self.chain.tip_height())
    }

    /// The body of block `h` (id `id`) recorded from `source`: its deposits published (the archived body) and said.
    fn body_recorded(&mut self, h: u64, id: &[u8; 32], source: &str, found: &[jetsam_guardian::fill::FoundDeposit]) {
        if !found.is_empty() {
            if let Ok(Some(raw)) = self.archive.body(h) {
                let _ = std::fs::create_dir_all(self.cfg.publish_dir.join("blocks"));
                let _ = std::fs::write(self.cfg.publish_dir.join("blocks").join(format!("{h}-{}.bin", hex::encode(id))), &raw);
            }
            self.event(json!({"event": "deposit_block", "height": h, "id": hex::encode(id), "deposits": found, "source": source}));
        }
    }

    /// RELFIX2 (D171): the kept bytes of the UNREADABLE block `h` read again with this build's rules (`when`: "after
    /// upgrade, at start", or "at a retry"); recorded when they read (an upgrade reads what an older build could not).
    /// True then.
    fn read_again(&mut self, h: u64, when: &str) -> bool {
        let Some(id) = self.archive.index.get(&h).map(relayer::Body::block_id) else { return false };
        match self.archive.read_again(h, &self.rules) {
            Some(Ok((source, found))) => {
                log(&format!("block {h}: body read again {when} (the bytes {source} served, kept while unreadable): {} deposits", found.len()));
                self.event(json!({"event": "body_read_again", "height": h, "id": hex::encode(id), "deposits": found.len(), "source": source}));
                self.body_recorded(h, &id, &source, &found);
                true
            }
            Some(Err(reason)) => {
                if when != "at a retry" {
                    log(&format!("block {h}: its kept bytes are still unreadable by this build ({reason}): it still blocks"));
                }
                false
            }
            None => false,
        }
    }

    /// Every block above F not read yet, and every MISSING one again (a node or a mirror may serve it
    /// later): its body from any source that serves it verifiable, else MISSING. RELFIX2: or UNREADABLE when a source
    /// served it (its header checked) and this build cannot read it: its bytes kept, read again at every retry first.
    fn read_bodies(&mut self) {
        let tip = self.chain.tip_height();
        let (mut read, mut retried) = (0, 0);
        for h in self.cfg.deposits_from_height + 1..=tip {
            let unreadable = matches!(self.archive.index.get(&h), Some(relayer::Body::Unreadable { .. }));
            let was_missing = unreadable || matches!(self.archive.index.get(&h), Some(relayer::Body::Missing { .. }));
            if self.archive.index.contains_key(&h) && !was_missing {
                continue;
            }
            // 64 new blocks and the 8 lowest missing ones per step: the retries never starve the reading
            if was_missing {
                if retried >= 8 {
                    continue;
                }
                retried += 1;
            } else {
                if read >= 64 {
                    continue;
                }
                read += 1;
            }
            let Some(id) = self.chain.id_at(h) else { continue };
            if unreadable && self.read_again(h, "at a retry") {
                continue;
            }
            // A5-7: every node's getBlock, then every node's long retention (getDepositBlock), then the
            // archive mirrors; a source that fails never stops the others, nor the blocks above
            let mut sources: Vec<relayer::BodySource> = Vec::new();
            for (i, n) in self.nodes.iter().enumerate() {
                sources.push((format!("{} getBlock", self.cfg.nodes[i].name), Box::new(move || n.raw_block(h))));
            }
            for (i, n) in self.nodes.iter().enumerate() {
                sources.push((format!("{} getDepositBlock", self.cfg.nodes[i].name), Box::new(move || n.raw_deposit_block(h))));
            }
            for dir in &self.cfg.archive_mirrors {
                sources.push((format!("mirror {}", dir.display()), Box::new(move || relayer::mirror_body(dir, h, &id))));
            }
            match relayer::record_from_sources(&mut self.archive, h, &id, sources, &self.rules) {
                Ok((source, found)) => {
                    if was_missing {
                        log(&format!("block {h}: body found again ({source})"));
                    }
                    self.body_recorded(h, &id, &source, &found);
                }
                Err(reason) => {
                    // T7.7 (A5): known without its body only when its header proves it holds no deposit, else MISSING
                    // (nothing concluded: an operator decides)
                    if self.archive.record_unserved(&self.chain, h, &id, &reason) {
                        if was_missing {
                            log(&format!("block {h}: no deposit, proven by its header (its coinbase's output only): no longer missing"));
                        }
                        continue;
                    }
                    // RELFIX2: a source served it (its header checked) and this build cannot read it: its bytes kept
                    let kept = matches!(self.archive.index.get(&h), Some(relayer::Body::Unreadable { .. }));
                    if !was_missing {
                        let outputs = relayer::outputs_created(&self.chain, h).map_or("an unknown number of".to_string(), |n| n.to_string());
                        let what = if kept {
                            "its body as served cannot be read by this build (its bytes are kept and read again at every start and every retry: a jg-relay that reads them unblocks it)"
                        } else {
                            "its body is unknown"
                        };
                        let detail = format!(
                            "{h} ({reason}): {what} and its header does not prove it holds no deposit ({outputs} outputs created, \
                             the coinbase's one among them): no point of this relayer locks it until a source serves it, an operator imports it or acknowledges it"
                        );
                        self.alert_as(&format!("ALERT MISSING_DEPOSIT_BODY:{detail}"), "MISSING_DEPOSIT_BODY", &detail);
                        self.event(json!({"event": "missing_body", "height": h, "id": hex::encode(id), "reason": reason, "unreadable": kept}));
                    } else if kept && !unreadable {
                        log(&format!("block {h}: the bytes a source served for it are kept, unreadable by this build ({reason})"));
                    }
                }
            }
        }
    }

    /// BODYFIX (the public network, 2026-12-06: 64145, 64148, 64172): while a proof runs, the chain and the bodies read
    /// as every step reads them (`sync`, then `read_bodies`: the same sources and checks, MISSING and its alert as
    /// before), and the archive index kept. A node serves a body 8 blocks only (≈ 24 min), less than a proof may take:
    /// the bodies of the blocks that came meanwhile were lost before. A failure is logged, the proof goes on.
    fn while_proving(&mut self) {
        match self.sync() {
            Ok(_) => self.read_bodies(),
            Err(e) => log(&format!("while proving: {e:#}")),
        }
        if let Err(e) = self.archive.save() {
            log(&format!("ARCHIVE INDEX NOT SAVED: {e:#}"));
        }
    }

    /// `CheckpointAccepted` since the last read: every checkpoint anyone submitted, its id recomputed; up to
    /// `l1_confirmations` blocks below the L1's latest (A5-9: a short L1 reorganization never makes the relayer
    /// learn a point that is gone). E-1: never up to a block the endpoint does not serve itself, and a window whose
    /// answer is not a list of logs is not read: it is read again at the next step.
    fn learn(&mut self) -> anyhow::Result<()> {
        let (latest, latest_time) = self.l1.readable_head(self.cfg.l1_confirmations()?)?;
        let mut from = self.state.logs_to.max(self.cfg.l1_from_block.saturating_sub(1)) + 1;
        if self.state.logs_to == 0 {
            from = self.cfg.l1_from_block;
        }
        while from <= latest {
            let to = latest.min(from + 4_999);
            for lg in self.l1.logs(&self.bridge, json!([l1::TOPIC_CHECKPOINT_ACCEPTED]), from, to)? {
                self.learn_log(&lg)?;
            }
            self.state.logs_to = to;
            from = to + 1;
        }
        if self.state.logs_to == latest {
            self.read_to_time = latest_time;
        }
        Ok(())
    }

    /// One `CheckpointAccepted` log: its checkpoint, its id recomputed, learned once.
    fn learn_log(&mut self, lg: &Value) -> anyhow::Result<()> {
        let topics: Vec<String> = lg["topics"].as_array().cloned().unwrap_or_default().iter().map(|t| t.as_str().unwrap_or_default().to_string()).collect();
        let (Some(id), Some(prev)) = (topics.get(1).and_then(|t| parse32(t).ok()), topics.get(2).and_then(|t| parse32(t).ok())) else { return Ok(()) };
        let data = hex::decode(lg["data"].as_str().unwrap_or("0x").trim_start_matches("0x"))?;
        // C1: the checkpoint, and the heights of the whole blocks its proof gave
        let (cp, _, blocks) = match l1::checkpoint_accepted(&data) {
            Ok(x) => x,
            Err(e) => {
                log(&format!("ALERT CHECKPOINT_EVENT_UNREADABLE {}: {e:#}", hex::encode(id)));
                return Ok(());
            }
        };
        if cp.id() != id || self.state.known.contains_key(&hex::encode(id)) {
            return Ok(());
        }
        let node = self.view("nodeOf(bytes32)", &id)?;
        let k = Known { cp, parent: prev, accepted_at: word_u64(&node, 3), headers: Known::context_from(&cp, &self.chain), ours: false, omitted: None, deposit_blocks: Some(blocks) };
        log(&format!("learned checkpoint {} L={} T={} (another submitter's, context {})", hex::encode(id), cp.locked_height, cp.height, if k.headers.is_empty() { "off this chain" } else { "on this chain" }));
        self.event(json!({"event": "checkpoint_learned", "id": hex::encode(id), "parent": hex::encode(prev), "locked_height": cp.locked_height, "height": cp.height, "on_chain": !k.headers.is_empty()}));
        self.state.known.insert(hex::encode(id), k);
        Ok(())
    }

    /// E-1: the points of `ids` (the contract's tip and final point) that this relayer does not know although the
    /// contract accepted them before the last block it read: their `CheckpointAccepted` read again by their ids
    /// (`topics[1]`) over the blocks read, newest first, at most once every [`REREAD_EVERY_SECS`] (an answer that left
    /// a log out never loses its point for ever).
    fn reread(&mut self, ids: &[[u8; 32]]) -> anyhow::Result<()> {
        let now = now_unix();
        if self.read_to_time == 0 || self.reread_at.is_some_and(|t| now < t + REREAD_EVERY_SECS) {
            return Ok(());
        }
        let mut want = Vec::new();
        for id in ids {
            if *id == [0u8; 32] || want.contains(id) || self.state.known.contains_key(&hex::encode(id)) {
                continue;
            }
            if word_u64(&self.view("nodeOf(bytes32)", id)?, 3) < self.read_to_time {
                want.push(*id);
            }
        }
        if want.is_empty() {
            return Ok(());
        }
        self.reread_at = Some(now);
        let names: Vec<String> = want.iter().map(hex::encode).collect();
        log(&format!(
            "ALERT POINT_NOT_LEARNED {}: the contract accepted it before L1 block {}, no answer gave its CheckpointAccepted: read again by its id",
            names.join(", "),
            self.state.logs_to
        ));
        self.event(json!({"event": "point_read_again", "ids": names}));
        let topics = json!([l1::TOPIC_CHECKPOINT_ACCEPTED, want.iter().map(|id| hex0x(id)).collect::<Vec<_>>()]);
        let first = self.cfg.l1_from_block;
        let mut to = self.state.logs_to;
        while to >= first && want.iter().any(|id| !self.state.known.contains_key(&hex::encode(id))) {
            let from = to.saturating_sub(4_999).max(first);
            for lg in self.l1.logs(&self.bridge, topics.clone(), from, to)? {
                self.learn_log(&lg)?;
            }
            if from == first {
                break;
            }
            to = from - 1;
        }
        let lost: Vec<String> = want.iter().filter(|id| !self.state.known.contains_key(&hex::encode(id))).map(hex::encode).collect();
        if !lost.is_empty() {
            log(&format!("ALERT POINT_NOT_FOUND_AGAIN {}: read again in {REREAD_EVERY_SECS} s", lost.join(", ")));
        }
        Ok(())
    }

    fn known(&self) -> HashMap<[u8; 32], Known> {
        self.state.known.iter().filter_map(|(id, k)| parse32(id).ok().map(|i| (i, k.clone()))).collect()
    }

    /// N2: the deposit tree of every point not rebuilt yet (which of this relayer's deposit blocks it left
    /// out); an ALERT for each block left out, and once for each point whose tree cannot be rebuilt.
    fn resolve_trees(&mut self, gl: u64) {
        let found = self.archive.found();
        if self.trees_at == Some((found.len(), self.state.known.len())) {
            return;
        }
        self.trees_at = Some((found.len(), self.state.known.len()));
        let mut known = self.known();
        for (id, own) in relayer::resolve_trees(&mut known, &found, gl) {
            let txids: Vec<String> = own.iter().flat_map(|h| found.get(h).into_iter().flatten().map(move |d| format!("{h}:0x{}", hex::encode(d.txid)))).collect();
            log(&format!(
                "ALERT POINT_LEAVES_DEPOSITS_OUT {} leaves the deposit blocks {own:?} out ({}): no root of its branch will hold them, claimDepositDirect only (claim-direct)",
                hex::encode(id),
                txids.join(", ")
            ));
            self.event(json!({"event": "point_leaves_deposits_out", "id": hex::encode(id), "heights": own, "deposits": txids}));
        }
        for (id, k) in known {
            let hid = hex::encode(id);
            if k.omitted.is_none() && self.state.tree_unknown_alerted.insert(hid.clone()) {
                log(&format!("ALERT POINT_TREE_UNKNOWN {hid} (L={}, {} deposits): its deposit tree is not one this relayer rebuilds from its blocks", k.cp.locked_height, k.cp.deposit_count));
                self.event(json!({"event": "point_tree_unknown", "id": hid, "locked_height": k.cp.locked_height, "deposit_count": k.cp.deposit_count}));
            }
            if let Some(e) = self.state.known.get_mut(&hid) {
                e.omitted = k.omitted;
            }
        }
    }

    /// E-1 (external audit 2026-11-18): `min_nodes` nodes have block `id` at `h`, and more nodes have them than have
    /// another block at one of those heights ([`relayer::witnessed_by`]): one node that answers other hashes no longer
    /// vetoes every point (it is alerted); a tie or a majority against submits nothing.
    fn witnessed(&mut self, points: &[(u64, [u8; 32])]) -> bool {
        let mut answers = Vec::new();
        for n in &mut self.nodes {
            let mut w = relayer::Witness::Holds;
            for (h, id) in points {
                match n.block_hash(*h) {
                    Ok(Some(x)) if x == *id => {}
                    Ok(Some(_)) => {
                        w = relayer::Witness::Other;
                        break;
                    }
                    _ => w = relayer::Witness::Silent,
                }
            }
            answers.push(w);
        }
        let ok = relayer::witnessed_by(&answers, self.cfg.min_nodes);
        let dissent: Vec<String> =
            answers.iter().zip(&self.cfg.nodes).filter(|(w, _)| **w == relayer::Witness::Other).map(|(_, n)| n.name.clone()).collect();
        if !dissent.is_empty() {
            let at: Vec<u64> = points.iter().map(|(h, _)| *h).collect();
            if ok {
                self.alert("NODE_DISSENTS", &format!("nodes {dissent:?} hold other blocks at {at:?} than the majority of this relayer's nodes ({answers:?}): outvoted, the point goes"));
            } else {
                self.alert("NODES_DISAGREE", &format!("at {at:?}: {answers:?} (nodes {dissent:?} hold other blocks): no submission"));
            }
        }
        ok
    }

    fn finalize(&mut self, fin_id: &[u8; 32], final_locked: u64, last_switch: u64, paused_until: u64, l1_now: u64) -> anyhow::Result<()> {
        let known = self.known();
        let mut canonical = HashSet::new();
        for (id, k) in &known {
            if k.cp.locked_height > final_locked && word(&self.view("nodeOf(bytes32)", id)?, 4)[31] == 1 {
                canonical.insert(*id);
            }
        }
        for id in relayer::finalize_order(&known, &canonical, final_locked, last_switch, paused_until, l1_now) {
            let k = &known[&id];
            if self.chain.id_at(k.cp.locked_height) != Some(k.cp.locked_block_id) {
                // its locked block is not on this chain: never finalized by this relayer
                log(&format!("ALERT FINALIZABLE_POINT_OFF_THIS_CHAIN {} (L={}): not finalized here", hex::encode(id), k.cp.locked_height));
                continue;
            }
            // N2: a point that leaves deposit blocks out is finalized all the same (they are in no root of its
            // branch for ever; refusing would hold every other deposit), never in silence
            if let Some(why) = relayer::finalize_alert(k, known.get(fin_id)) {
                log(&format!("ALERT FINALIZING_POINT_NOT_COMPLETE {} (L={}): {why}", hex::encode(id), k.cp.locked_height));
                self.event(json!({"event": "finalize_point_not_complete", "id": hex::encode(id), "locked_height": k.cp.locked_height, "why": why}));
            }
            match self.tx.send(&self.l1, &self.bridge, &l1::finalize_slow(&k.cp), "finalizeSlow") {
                Ok(r) => {
                    log(&format!("finalizeSlow L={} T={} status {} gas {}", k.cp.locked_height, k.cp.height, r.status, r.gas_used));
                    self.event(json!({"event": "finalizeSlow", "id": hex::encode(id), "locked_height": k.cp.locked_height, "status": r.status, "gas": r.gas_used, "l1_tx": r.tx_hash}));
                    // A5-13: another point finalized first explains a revert
                    let raced = !r.status && self.view("finalId()", &[]).is_ok_and(|v| word(&v, 0) != *fin_id);
                    if self.receipt_seen("finalizeSlow", r.status, raced) || r.status {
                        return Ok(());
                    }
                }
                Err(e) => log(&format!("finalizeSlow L={}: {} ({e:#})", k.cp.locked_height, reason_name(&format!("{e:#}")))),
            }
        }
        Ok(())
    }

    /// `halted` (A5-13): `final.json` published and the direct claims queued, nothing sent.
    fn claim(&mut self, fin_id: &[u8; 32], gl: u64, l1_now: u64, halted: bool) -> anyhow::Result<()> {
        let Some(fin) = self.state.known.get(&hex::encode(fin_id)).cloned() else { return Ok(()) };
        let found = self.archive.found();
        // N2: the final point's tree (the blocks it or an ancestor left out excluded)
        let (deps, heights) = relayer::tree_of(&found, gl, fin.cp.locked_height, fin.omitted.as_deref().unwrap_or(&[]));
        let hex_id = hex::encode(fin_id);
        if self.state.published_final != hex_id {
            let v = relayer::published_final(fin_id, &fin.cp, &deps, &heights);
            if relayer::read_published_final(&v).is_ok() {
                std::fs::create_dir_all(&self.cfg.publish_dir)?;
                let p = self.cfg.publish_dir.join("final.json");
                std::fs::write(p.with_extension("tmp"), v.to_string())?;
                std::fs::rename(p.with_extension("tmp"), &p)?;
                self.state.published_final = hex_id.clone();
                self.event(json!({"event": "final_published", "id": hex_id, "deposits": deps.len()}));
            }
        }
        let minted = self.state.minted.clone();
        // R3-6: under an unknown tree, the deposits of the blocks its proof gave wait for it (TREE_WAIT_SECS)
        let direct = relayer::direct_claims_needed(fin_id, &self.known(), &found, gl, &|t| minted.contains(&hex::encode(t)), l1_now);
        if !direct.is_empty() && self.state.direct_alerted != hex_id {
            let cmds: Vec<String> = direct.iter().map(|d| format!("claim-direct {} 0x{}", d.height, hex::encode(d.txid))).collect();
            log(&format!(
                "ALERT DEPOSITS_IN_NO_FINAL_ROOT {} deposits under the final point {hex_id} are in no root this relayer claims from ({}): \
                 queued for claimDepositDirect by this relayer, within claim_direct_daily_gas = {} ({})",
                direct.len(),
                if fin.omitted.is_some() { "blocks left out of its tree" } else { "its tree unknown here" },
                self.cfg.claim_direct_daily_gas,
                cmds.join(" ; ")
            ));
            self.event(json!({"event": "deposits_in_no_final_root", "final": hex_id, "tree_known": fin.omitted.is_some(), "commands": cmds}));
            self.state.direct_alerted = hex_id.clone();
        }
        // C1, option B (decision 8 of the re-audit n°2): this relayer's own claim-direct, each deposit once
        match relayer::queue_direct_claims(&self.cfg.state_dir.join("claim-direct"), &direct) {
            Ok(0) => {}
            Ok(n) => {
                log(&format!("claim-direct: {n} deposits in no root queued by this relayer"));
                self.event(json!({"event": "claim_direct_queued", "final": hex_id, "count": n}));
            }
            Err(e) => log(&format!("ALERT claim-direct NOT QUEUED: {e:#}")),
        }
        if halted {
            return Ok(());
        }
        let claims = match relayer::claims_of(&fin, &found, gl, &|t| minted.contains(&hex::encode(t))) {
            Ok(c) => c,
            Err(e) => {
                log(&format!("ALERT FINAL_ROOT_NOT_OURS: {e}"));
                return Ok(());
            }
        };
        for (d, branch) in claims.into_iter().take(self.cfg.claims_per_step) {
            if word(&self.view("isMinted(bytes32)", &d.jetsam_tx_id)?, 0)[31] == 1 {
                self.state.minted.insert(hex::encode(d.jetsam_tx_id));
                continue;
            }
            match self.tx.send(&self.l1, &self.bridge, &l1::claim_deposit(&d, &fin.cp.deposit_root, &branch), "claimDeposit") {
                Ok(r) => {
                    let repaid = r.logs.iter().any(|lg| lg["topics"][0].as_str().map(str::to_lowercase).as_deref() == Some(l1::TOPIC_ADVANCE_REPAID));
                    log(&format!("claimDeposit {} {} µJTM status {} gas {}{}", hex::encode(d.jetsam_tx_id), d.amount, r.status, r.gas_used, if repaid { " (an advance repaid)" } else { "" }));
                    self.event(json!({"event": "claimDeposit", "txid": hex::encode(d.jetsam_tx_id), "index": d.index, "amount": d.amount, "status": r.status, "repaid_advance": repaid, "gas": r.gas_used, "l1_tx": r.tx_hash}));
                    if r.status {
                        self.state.minted.insert(hex::encode(d.jetsam_tx_id));
                    }
                    // A5-13: minted first by another transaction explains a revert
                    let raced = !r.status && self.minted_now(&d.jetsam_tx_id);
                    if self.receipt_seen("claimDeposit", r.status, raced) {
                        break;
                    }
                }
                Err(e) => {
                    let why = reason_name(&format!("{e:#}"));
                    log(&format!("claimDeposit {}: {why} (waits)", hex::encode(d.jetsam_tx_id)));
                    if why == "AlreadyMinted" {
                        self.state.minted.insert(hex::encode(d.jetsam_tx_id));
                        continue;
                    }
                    // a full window, the ceiling or a freeze: the next deposits wait as well
                    break;
                }
            }
        }
        Ok(())
    }

    /// N2 / A5-22: the oldest queued `claim-direct` request that may go now (one per step: a claim proof each):
    /// minted by `claimDepositDirect` against the final point's anchor root, with the claim program's proof; a
    /// request waits (logged) while its block is not under a final anchor root of this chain — without holding the
    /// requests behind it (R3-3) —, no claim prover answers, or the daily gas budget is spent (C1:
    /// `claim_direct_daily_gas`).
    fn claim_direct(&mut self, gl: u64, l1_now: u64) -> anyhow::Result<()> {
        let queue = self.cfg.state_dir.join("claim-direct");
        let requests = relayer::claim_requests(&queue)?;
        if requests.is_empty() {
            return Ok(());
        }
        let fin_id = word(&self.view("finalId()", &[])?, 0);
        let Some(fin) = self.state.known.get(&hex::encode(fin_id)).cloned() else {
            log(&format!("claim-direct: {} requests wait: the final point is not known yet", requests.len()));
            return Ok(());
        };
        let queued = requests.len();
        // R3-3: a request whose block is not under the final point of this chain waits apart
        let Some((path, h, txid)) = relayer::claim_requests_ready(requests, &self.archive, &self.chain, gl, fin.cp.locked_height).into_iter().next() else {
            log(&format!("claim-direct: {queued} requests wait: none is under the final point (L={}) of this chain", fin.cp.locked_height));
            return Ok(());
        };
        let tx = format!("0x{}", hex::encode(txid));
        if word(&self.view("isMinted(bytes32)", &txid)?, 0)[31] == 1 {
            self.state.minted.insert(hex::encode(txid));
            relayer::close_claim_request(&path, &json!({"outcome": "already minted", "height": h, "txid": tx}))?;
            log(&format!("claim-direct {h} {tx}: already minted"));
            return Ok(());
        }
        let archived = match self.archive.index.get(&h) {
            Some(relayer::Body::Read { block_id, .. }) => *block_id,
            other => {
                relayer::close_claim_request(&path, &json!({"outcome": "refused", "why": format!("no archived body at {h}: {other:?}")}))?;
                log(&format!("ALERT claim-direct {h} {tx} refused: no archived body"));
                return Ok(());
            }
        };
        if h > fin.cp.locked_height || self.chain.id_at(h) != Some(archived) {
            log(&format!("claim-direct {h} {tx} waits: block {h} is not under the final point (L={}) of this chain", fin.cp.locked_height));
            return Ok(());
        }
        let Some((root, branch)) = relayer::anchor_branch(&self.chain, gl, fin.cp.locked_height, h) else {
            log(&format!("claim-direct {h} {tx} waits: no anchor branch on this chain"));
            return Ok(());
        };
        if root != fin.cp.anchor_root || word(&self.view("isFinalAnchorRoot(bytes32)", &root)?, 0)[31] != 1 {
            log(&format!("ALERT claim-direct {h} {tx} waits: this chain does not rebuild the final anchor root"));
            return Ok(());
        }
        self.state.direct_gas.retain(|(t, _)| t + relayer::CLAIM_DIRECT_WINDOW_SECS > l1_now);
        if !relayer::claim_direct_within_budget(&self.state.direct_gas, l1_now, self.cfg.claim_direct_daily_gas) {
            log(&format!(
                "ALERT CLAIM_DIRECT_BUDGET claim-direct {h} {tx} waits: {} gas of claimDepositDirect in the last 24 h, claim_direct_daily_gas = {}",
                relayer::claim_direct_gas_spent(&self.state.direct_gas, l1_now),
                self.cfg.claim_direct_daily_gas
            ));
            return Ok(());
        }
        let req = match relayer::ClaimRequest::build(&self.archive, h, &txid) {
            Ok(r) => r,
            Err(e) => {
                relayer::close_claim_request(&path, &json!({"outcome": "refused", "why": format!("{e:#}")}))?;
                log(&format!("ALERT claim-direct {h} {tx} refused: {e:#}"));
                return Ok(());
            }
        };
        if self.cfg.prover.native_check {
            if let Err(e) = relayer::check_claim_native(&req) {
                relayer::close_claim_request(&path, &json!({"outcome": "refused", "why": format!("{e:#}")}))?;
                log(&format!("ALERT claim-direct {h} {tx} refused: {e:#}"));
                return Ok(());
            }
        }
        // BODYFIX: the chain and the new bodies read meanwhile
        let (prover, every) = (Rc::clone(&self.prover), self.while_proving_every);
        let proof = match prover.prove_claim_meanwhile(&req, every, &mut || self.while_proving()) {
            Ok(p) => p,
            Err(e) => {
                log(&format!("ALERT claim-direct {h} {tx} waits: {e:#}"));
                return Ok(());
            }
        };
        let d = req.deposit;
        let data = l1::claim_deposit_direct(h, &archived, &req.tx_root, &root, &branch, &d.recipient, d.amount, &d.txid, &proof);
        match self.tx.send(&self.l1, &self.bridge, &data, "claimDepositDirect") {
            Ok(r) => {
                self.state.direct_gas.push((r.block_timestamp.max(l1_now), r.gas_used));
                log(&format!("claimDepositDirect {h} {tx} {} µJTM status {} gas {}", d.amount, r.status, r.gas_used));
                self.event(json!({"event": "claimDepositDirect", "height": h, "txid": tx, "amount": d.amount, "status": r.status, "gas": r.gas_used, "l1_tx": r.tx_hash}));
                if r.status {
                    self.state.minted.insert(hex::encode(txid));
                    relayer::close_claim_request(&path, &json!({"outcome": "minted", "height": h, "txid": tx, "l1_tx": r.tx_hash}))?;
                }
                // A5-13: a front-run (minted first by another transaction, R3-4) explains a revert
                let raced = !r.status && self.minted_now(&txid);
                self.receipt_seen("claimDepositDirect", r.status, raced);
            }
            Err(e) => log(&format!("claimDepositDirect {h} {tx}: {} (waits)", reason_name(&format!("{e:#}")))),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(&mut self, gl: u64, anchor_base: u64, tip_id: [u8; 32], tip_cum_work: [u8; 32], tip_block: [u8; 32], tip_locked: [u8; 32], l1_now: u64) -> anyhow::Result<()> {
        let known = self.known();
        let missing = self.archive.missing();
        let found = self.archive.found();
        // M5-2: MN-5 judged when the point lands: now, the proof as last measured (timeout_secs before any), inclusion
        let at = relayer::mn5_planned_at(l1_now, self.cfg.prover.timeout_secs, self.state.proof_secs);
        // R3-5: no more deposit blocks a point than the signer's max_gas lets its submitCheckpoint carry
        let bound = self.cfg.deposit_blocks_bound();
        // C1-a: at most [prover] max_new_headers new blocks a point (a proof bounded in time), unless MN-5 asks more
        let new_headers = self.cfg.prover.max_new_headers;
        let s = match relayer::plan_submission_bounded(self.mn5_rule, &self.chain, &known, &tip_id, &tip_cum_work, &tip_block, &tip_locked, gl, &found, &missing, at, bound, new_headers) {
            Ok(s) => s,
            Err(why) => {
                // WorkRateTooLow: MN-5 since the fork base; the fast cadence takes over (A5-5)
                if why == NoSubmission::WorkRateTooLow {
                    self.state.work_rate_refused = true;
                }
                // T7.7 (A4): an unread body says what settles it
                if let NoSubmission::MissingBody(m) = why {
                    match self.archive.index.get(&m) {
                        // RELFIX2: served, unreadable by this build: an upgrade settles it
                        Some(relayer::Body::Unreadable { reason, .. }) => log(&format!(
                            "ALERT NO_SUBMISSION MissingBody({m}): the body of block {m} was served and this build cannot read it ({reason}); its bytes are kept \
                             and read again at every start: a jg-relay that reads them unblocks it, or an operator (jg-relay stopped) imports it (import-block) or acknowledges its omission (acknowledge)"
                        )),
                        _ => log(&format!(
                            "ALERT NO_SUBMISSION MissingBody({m}): the body of block {m} is unknown (no source served it): \
                             no point locks it until a source serves it, or an operator (jg-relay stopped) imports it (import-block) or acknowledges its omission (acknowledge)"
                        )),
                    }
                }
                // MustExtendTip: the tip is on this chain with roots that are not ours (A5-4: a new question, noted)
                if matches!(why, NoSubmission::NoParentOnThisChain | NoSubmission::NotHeavier | NoSubmission::WorkRateTooLow | NoSubmission::MustExtendTip) {
                    self.alert("NO_SUBMISSION", &format!("{why:?}"));
                }
                if let NoSubmission::TooManyDepositBlocks(n) = why {
                    log(&format!(
                        "ALERT NO_SUBMISSION TooManyDepositBlocks({n}): a point within {n} deposit blocks (the signer's max_gas {} with its margin) does not advance or fails MN-5: raise [signer] max_gas",
                        self.cfg.signer.max_gas
                    ));
                }
                self.event(json!({"event": "no_submission", "why": format!("{why:?}")}));
                return Ok(());
            }
        };
        let planned = std::time::Instant::now();
        // M5-2: the last L1 second the contract takes this point (BRIDGE2: none under v3-mn5 when its capped
        // requirement is met), and MN-5's margin when it lands (alerted below 1.5)
        let deadline = relayer::mn5_deadline(self.mn5_rule, &s.mn);
        if relayer::mn5_margin_low(self.mn5_rule, &s.mn, at) {
            let when = match deadline {
                Some(d) => format!("its deadline {d}, {} s after it lands", d.saturating_sub(at)),
                None => "no deadline: the requirement capped at 6 h is met".to_string(),
            };
            log(&format!(
                "ALERT MN5_MARGIN: the point T={} over the fork base {} lands with an MN-5 margin below 1.5 ({when}): the chain's work rate is falling",
                s.next.height,
                s.base,
            ));
            self.event(json!({"event": "mn5_margin_low", "height": s.next.height, "base": s.base, "deadline": deadline, "at": at, "rule": self.mn5_rule.describe()}));
        }
        if !self.witnessed(&[(s.next.height, s.next.tip_block_id), (s.next.locked_height, s.next.locked_block_id)]) {
            log(&format!("T={} L={}: fewer than {} nodes have them, no submission", s.next.height, s.next.locked_height, self.cfg.min_nodes));
            return Ok(());
        }
        let parent = &known[&s.parent];
        let req = ProofRequest::build(&s, parent, &self.chain, &self.archive, gl, anchor_base, self.cfg.prover.context_below)?;
        if self.cfg.prover.native_check {
            // the program itself, natively: no proof is asked for a transition it refuses or commits otherwise
            relayer::check_native(&req)?;
        }
        // BODYFIX: its context as the chain it is planned on holds it (that chain is read on while the proof runs)
        let headers = Known::context_from(&s.next, &self.chain);
        let started = std::time::Instant::now();
        // BODYFIX: the chain and the new bodies read meanwhile
        let (prover, every) = (Rc::clone(&self.prover), self.while_proving_every);
        let proof = prover.prove_meanwhile(&req, every, &mut || self.while_proving())?;
        let proving = started.elapsed().as_secs();
        self.state.proof_secs = Some(planned.elapsed().as_secs());
        // v1.7.4 G2: QUORUM co-signatures of this point (rounds of ten minutes, the chain read meanwhile); short of
        // them nothing is sent
        let q = self.quorum.clone().ok_or_else(|| anyhow::anyhow!("no [quorum]: nothing is submitted"))?;
        let req = cosign::Request { bridge: self.bridge.clone(), chain_id: q.chain_id, parent: s.parent, checkpoint: s.next, omitted: s.omitted.clone() };
        let digest = cosign::digest(q.chain_id, &q.bridge, &s.parent, &s.next);
        let every = self.while_proving_every;
        // G4: a request newly written for the cold key, alerted before the next round (the operator has the rounds
        // left to sign it on epyc1)
        let cold = std::cell::RefCell::new(Vec::<String>::new());
        let collected = jetsam_guardian::quorum::collect(
            &q.names,
            &q.signers,
            &digest,
            &mut |i| match jetsam_guardian::quorum::manual_dir(&q.urls[i]) {
                Some(dir) => {
                    if jetsam_guardian::quorum::write_manual_request(dir, &digest, &req)? {
                        cold.borrow_mut().push(jetsam_guardian::quorum::manual_paths(dir, &digest).0.display().to_string());
                    }
                    jetsam_guardian::quorum::read_manual_signature(dir, &digest)
                }
                None => jetsam_guardian::quorum::ask_http(&q.egress, &q.urls[i], &req, Duration::from_secs(COSIGN_ASK_SECS), q.tokens[i].as_deref().map(|t| t.as_str())),
            },
            &mut |d| {
                for path in cold.borrow_mut().drain(..) {
                    self.alert(
                        "BRIDGE_COLD_KEY",
                        &format!("the point T={} needs the cold key: sign {path} on epyc1 (jg-relay cosign --manual) within {} min", s.next.height, (d.as_secs() / 60) * (jetsam_guardian::quorum::ROUNDS as u64 - 1)),
                    );
                }
                let until = std::time::Instant::now() + d;
                while std::time::Instant::now() < until && !STOP.load(Ordering::SeqCst) {
                    std::thread::sleep(every.min(until.saturating_duration_since(std::time::Instant::now())));
                    self.while_proving();
                }
            },
        );
        let cosignatures = match collected {
            Ok(sigs) => sigs,
            Err(missing) => {
                self.alert("BRIDGE_QUORUM", &format!("the point T={} L={}: {missing}: not sent", s.next.height, s.next.locked_height));
                self.event(json!({"event": "bridge_quorum", "height": s.next.height, "got": missing.got, "last": missing.last}));
                return Ok(());
            }
        };
        // A5-4, N1: the proof names the tip it was made against (its block and its locked block); another
        // point landed meanwhile (or while the co-signatures were collected): made again
        let now_tip = word(&self.view("tipBlockId()", &[])?, 0);
        let now_locked = word(&self.view("tipLockedBlockId()", &[])?, 0);
        if now_tip != s.bridge_tip_block || now_locked != s.bridge_tip_locked_block {
            log(&format!("the bridge tip moved during the proof ({proving} s): this proof is void, planned again at the next step"));
            // N3 (re-audit): the cost of an extension landed first, one proof made again
            self.event(json!({"event": "proof_void_tip_moved", "planned_tip_block": hex::encode(s.bridge_tip_block), "tip_block": hex::encode(now_tip), "proof_secs": proving}));
            return Ok(());
        }
        // M5-2: sent while its deadline is not passed (a later one would revert WorkRateTooLow)
        let now = self.l1.next_time()?;
        if let Some(deadline) = deadline.filter(|d| now > *d) {
            self.alert("MN5_DEADLINE_PASSED", &format!("the proof of T={} came at {now}, after its MN-5 deadline {deadline} ({proving} s of proof): not sent", s.next.height));
            self.event(json!({"event": "mn5_deadline_passed", "height": s.next.height, "deadline": deadline, "now": now, "proof_secs": proving}));
            self.state.work_rate_refused = true;
            return Ok(());
        }
        let data = l1::submit_checkpoint(&s.parent, &s.next, s.fork_depth, &s.mn, &s.deposit_blocks, &proof, &cosignatures);
        let r = match self.tx.send(&self.l1, &self.bridge, &data, "submitCheckpoint") {
            Ok(r) => r,
            Err(e) => {
                let why = reason_name(&format!("{e:#}"));
                if why == "WorkRateTooLow" {
                    self.state.work_rate_refused = true;
                }
                anyhow::bail!("{why} ({e:#})");
            }
        };
        let id = s.next.id();
        log(&format!("submitCheckpoint T={} L={} forkDepth={} deposits={} status {} gas {} (proof {proving} s)", s.next.height, s.next.locked_height, s.fork_depth, s.next.deposit_count, r.status, r.gas_used));
        self.event(json!({"event": "submitCheckpoint", "id": hex::encode(id), "parent": hex::encode(s.parent), "height": s.next.height, "locked_height": s.next.locked_height,
                          "fork_depth": s.fork_depth, "deposit_count": s.next.deposit_count, "status": r.status, "gas": r.gas_used, "l1_tx": r.tx_hash, "l1_ts": r.block_timestamp, "proof_secs": proving}));
        // A5-13: another point landed first (the tip moved: this proof was void) explains a revert
        let raced = !r.status
            && (self.view("tipBlockId()", &[]).is_ok_and(|v| word(&v, 0) != s.bridge_tip_block)
                || self.view("tipLockedBlockId()", &[]).is_ok_and(|v| word(&v, 0) != s.bridge_tip_locked_block));
        self.receipt_seen("submitCheckpoint", r.status, raced);
        if r.status {
            let k = Known {
                cp: s.next,
                parent: s.parent,
                accepted_at: r.block_timestamp,
                headers,
                ours: true,
                omitted: Some(s.omitted.clone()),
                deposit_blocks: Some(s.deposit_blocks.clone()),
            };
            self.state.known.insert(hex::encode(id), k);
            self.state.work_rate_refused = false;
        }
        Ok(())
    }

    /// v1.7.4: a co-signer's step: its chain and bodies read from its own node (the relayer's rules: GU-3, E-5,
    /// RELFIX2), the bridge genesis's locked height read; nothing learned, finalized, claimed or sent.
    fn cosign_step(&mut self) -> anyhow::Result<()> {
        let caught_up = self.sync()?;
        self.read_bodies();
        self.caught_up = caught_up;
        let genesis = word(&self.view("genesisId()", &[])?, 0);
        let gl = if genesis == [0u8; 32] { None } else { Some(word_u64(&self.view("anchorBase()", &[])?, 0) - 1) };
        if let Some(c) = self.cosign.as_mut() {
            c.gl = gl;
            // P2: the scan runs in its own threads; its status said when it changed
            if let Some(status) = c.scanner.as_ref().map(snapshot::Scanner::status) {
                if status != c.scan_logged.1 && now_unix() >= c.scan_logged.0 + SNAPSHOT_SCAN_LOG_EVERY_SECS {
                    log(&format!("cosign: snapshot scan: {status}"));
                    c.scan_logged = (now_unix(), status);
                }
            }
        }
        Ok(())
    }

    /// v1.7.4: answer the requests waiting on the co-signer's listener (non-blocking; at most
    /// [`COSIGN_PER_MINUTE`] a minute, each read within 5 s and bounded, `cosign::read_request`).
    fn serve_cosign(&mut self) {
        let Some(c) = self.cosign.as_mut() else { return };
        let Some(listener) = c.listener.as_ref() else { return };
        let refused = listener.refused.load(std::sync::atomic::Ordering::SeqCst);
        if refused > c.refused_logged {
            log(&format!(
                "cosign: {} connection(s) closed unanswered (no collector's token, not complete within {} s, malformed, or beyond the limits), {refused} in all",
                refused - c.refused_logged,
                jetsam_guardian::cosign_net::REQUEST_DEADLINE.as_secs()
            ));
            c.refused_logged = refused;
        }
        loop {
            let (mut conn, body) = match listener.inbox.try_recv() {
                Ok(x) => x,
                Err(_) => return,
            };
            let minute = now_unix() / 60;
            if c.served.0 != minute {
                c.served = (minute, 0);
            }
            if c.served.1 >= COSIGN_PER_MINUTE {
                log("cosign: request closed unanswered (rate limit)");
                continue;
            }
            c.served.1 += 1;
            let _ = conn.set_write_timeout(Some(Duration::from_secs(5)));
            let raw: anyhow::Result<Vec<u8>> = Ok(body);
            // v1.7.4 P2: the snapshot root's request (its own shape), signed from R on only
            if let Some(req) = raw.as_ref().ok().and_then(|b| serde_json::from_slice::<cosign::SnapshotRootRequest>(b).ok()) {
                let rotations = jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.base_return.bridge_rotations;
                let r = cosign::switch_height(rotations, &c.bridge);
                let tip = self.chain.tip_height();
                let a = cosign::answer_root(&c.key, c.chain_id, &c.bridge, tip, r, self.caught_up, &req, &mut || c.gate_a_now(), &mut |b| c.base_at(b), now_unix());
                log(&format!(
                    "cosign: snapshot root 0x{} at Base block {}, total {} µJTM, N_G {}, pausedUntil {}, deadline {} (tip {tip}, R {}): {}",
                    hex::encode(req.root),
                    req.base_block,
                    req.total,
                    req.next_burn_index,
                    req.paused_until,
                    req.deadline,
                    r.map_or("none".into(), |r| r.to_string()),
                    a.refusal.as_deref().unwrap_or("SIGNED")
                ));
                let _ = std::io::Write::write_all(&mut conn, &cosign::http_response(200, &serde_json::to_string(&a).unwrap_or_default()));
                continue;
            }
            let (status, body) = match raw.and_then(|b| serde_json::from_slice::<cosign::Request>(&b).map_err(anyhow::Error::from)) {
                Ok(req) => {
                    let r = cosign::answer(&c.key, c.chain_id, &c.bridge, &self.chain, &self.archive.index, c.gl, self.caught_up, &req, &mut c.past_r, &mut cosign::Nodes { nodes: &self.nodes, chain: &self.chain });
                    log(&format!(
                        "cosign: checkpoint {} (T {}, L {}): {}",
                        hex::encode(req.checkpoint.id()),
                        req.checkpoint.height,
                        req.checkpoint.locked_height,
                        r.refusal.as_deref().unwrap_or("SIGNED")
                    ));
                    (200, serde_json::to_string(&r).unwrap_or_default())
                }
                Err(e) => {
                    log(&format!("cosign: bad request: {e:#}"));
                    (400, json!({"refusal": "BAD_REQUEST"}).to_string())
                }
            };
            let _ = std::io::Write::write_all(&mut conn, &cosign::http_response(status, &body));
        }
    }

    fn step(&mut self) -> anyhow::Result<()> {
        let caught_up = self.sync()?;
        self.read_bodies();
        if !caught_up {
            // E-1 (c): headers left past MAX_HEADERS_PER_STEP: nothing decided on a chain still being read
            log(&format!("syncing: this relayer's chain is at {}, its nodes announce more (read {} headers a step): nothing sent this step", self.chain.tip_height(), relayer::MAX_HEADERS_PER_STEP));
            return Ok(());
        }
        let genesis = word(&self.view("genesisId()", &[])?, 0);
        if genesis == [0u8; 32] {
            log("waiting for the bridge genesis (installed once by the genesis key)");
            return Ok(());
        }
        self.learn()?;
        let anchor_base = word_u64(&self.view("anchorBase()", &[])?, 0);
        let gl = anchor_base - 1;
        self.resolve_trees(gl);
        let t = self.view("tip()", &[])?;
        let (tip_id, tip_height, tip_cum_work) = (word(&t, 0), word_u64(&t, 1), word(&t, 2));
        let fin = word(&self.view("finalId()", &[])?, 0);
        // E-1: the tip or the final point not known: read again by their ids
        if let Err(e) = self.reread(&[tip_id, fin]) {
            log(&format!("read again by id: {e:#}"));
        }
        let tip_block = word(&self.view("tipBlockId()", &[])?, 0);
        let tip_locked = word(&self.view("tipLockedBlockId()", &[])?, 0);
        if let Some(k) = self.state.known.get(&hex::encode(tip_id)) {
            anyhow::ensure!(k.cp.tip_block_id == tip_block, "the contract's tipBlockId is not its tip's block");
            anyhow::ensure!(k.cp.locked_block_id == tip_locked, "the contract's tipLockedBlockId is not its tip's locked block");
        }
        let last_switch = word_u64(&self.view("lastSwitchAt()", &[])?, 0);
        let paused_until = word_u64(&self.view("pausedUntil()", &[])?, 0);
        let stalled = word(&self.view("stalled()", &[])?, 0)[31] == 1;
        let l1_now = self.l1.next_time()?;
        // A5-13: latched on repeated reverts, the relayer reads, learns, rebuilds, publishes and queues, and sends
        // nothing (checked again after each phase that sends)
        let halted = |s: &Self| s.halted();
        if let Some(h) = halted(self) {
            log(&format!("HALTED ({}): nothing is sent until an operator removes {}", h.replace('\n', ", "), self.cfg.state_dir.join("HALT").display()));
        }
        let final_locked = self.state.known.get(&hex::encode(fin)).map_or(gl, |k| k.cp.locked_height);
        if halted(self).is_none() {
            self.finalize(&fin, final_locked, last_switch, paused_until, l1_now)?;
        }
        let fin = word(&self.view("finalId()", &[])?, 0);
        self.claim(&fin, gl, l1_now, halted(self).is_some())?;
        if halted(self).is_some() {
            return Ok(());
        }
        self.claim_direct(gl, l1_now)?;
        if halted(self).is_some() {
            return Ok(());
        }
        let tip_accepted = self.state.known.get(&hex::encode(tip_id)).map(|k| k.accepted_at);
        let due = checkpoint_due(tip_accepted.map(|a| a.saturating_sub(self.cfg.prove_ahead())), l1_now, self.cfg.cadence_secs);
        // A5-5: the fast cadence, measured against the target of the tip's block on this chain
        let reference = self.chain.header_at(tip_height).map(|h| h.work);
        let fast = relayer::fast_cadence(self.state.fast, self.state.work_rate_refused, &self.chain, reference.as_ref());
        if fast != self.state.fast {
            log(&format!("ALERT FAST_CADENCE {}: {}", if fast { "on" } else { "off" }, if self.state.work_rate_refused { "MN-5 refused a point (WorkRateTooLow)" } else { "the chain's recent work rate against the tip's target" }));
            self.event(json!({"event": "fast_cadence", "on": fast, "work_rate_refused": self.state.work_rate_refused}));
            self.state.fast = fast;
        }
        // A-2: in standby, a point only once the contract's newest point is standby_after_secs old on the L1 clock,
        // whatever the cadence; everything above (bodies, points learned, trees, finalizeSlow, claims) went on as usual
        if let Some(after) = self.cfg.standby_after_secs {
            let accepted = word_u64(&self.view("nodeOf(bytes32)", &tip_id)?, 3);
            let age = l1_now.saturating_sub(accepted);
            if let Some(wait) = relayer::standby_wait(Some(after), accepted, l1_now) {
                log(&format!("STANDBY: the contract's newest point is {age} s old on the L1 clock, below standby_after_secs {after}: no point from this relayer ({wait} s left)"));
                return Ok(());
            }
            if self.standby_takeover != Some(tip_id) {
                self.alert("STANDBY_TAKEOVER", &format!("the contract's newest point {} is {age} s old on the L1 clock (standby_after_secs {after}): this standby relayer submits", hex::encode(tip_id)));
                self.event(json!({"event": "standby_takeover", "tip": hex::encode(tip_id), "age": age}));
                self.standby_takeover = Some(tip_id);
            }
            if stalled {
                self.alert("STALLED", "the contract has stalled (MN-3): a point now");
            }
            return self.submit(gl, anchor_base, tip_id, tip_cum_work, tip_block, tip_locked, l1_now);
        }
        // C1-b: while this relayer's chain is more than max_new_headers blocks above the contract's tip, a point as soon as
        // the last one is accepted, whatever the cadence
        let catch_up = relayer::catching_up(self.cfg.prover.max_new_headers, self.chain.tip_height(), tip_height);
        if catch_up != self.catch_up {
            let (n, at) = (self.cfg.prover.max_new_headers.unwrap_or_default(), self.chain.tip_height());
            log(&format!("CATCH_UP {}: this relayer's chain is at {at}, the contract's tip at {tip_height} (max_new_headers {n})", if catch_up { "on" } else { "off" }));
            self.event(json!({"event": "catch_up", "on": catch_up, "chain_tip": at, "bridge_tip": tip_height}));
            self.catch_up = catch_up;
        }
        if due || stalled || fast || catch_up {
            if stalled {
                self.alert("STALLED", "the contract has stalled (MN-3): a point now");
            }
            self.submit(gl, anchor_base, tip_id, tip_cum_work, tip_block, tip_locked, l1_now)?;
        }
        Ok(())
    }
}

fn config(args: &[String]) -> anyhow::Result<(RelayConfig, String)> {
    let path = PathBuf::from(args.iter().position(|a| a == "--config").and_then(|i| args.get(i + 1)).ok_or_else(|| anyhow::anyhow!("--config <relay.toml>"))?);
    let text = std::fs::read_to_string(&path)?;
    let digest: [u8; 32] = {
        use sha2::Digest;
        sha2::Sha256::digest(text.as_bytes()).into()
    };
    let cfg = RelayConfig::parse(&text).map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
    // E-10: before any socket and before any operator command (import-block records deposits with this clock)
    cfg.build_matches(&VaultRules::current()).map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
    Ok((cfg, hex::encode(digest)))
}

/// A5-14 (re-audit R5): the state kept across a restart; none yet is a fresh start, a file present but
/// unreadable is no start (a default would forget every known point and every mint seen).
fn read_state(path: &std::path::Path) -> anyhow::Result<State> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}: jg-relay does not start", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(State::default()),
        Err(e) => Err(anyhow::anyhow!("{}: {e}: jg-relay does not start", path.display())),
    }
}

/// Operator commands (D41): they change the archive or the request queue only, never the L1 (the running
/// relayer, the only process signing with its key, sends what is queued).
fn operator(cfg: &RelayConfig, cmd: &[String]) -> anyhow::Result<()> {
    // T7.7 (A3): acknowledge and import-block write the archive index, which a running relayer writes over from its
    // memory at its next step: refused while another process holds the state directory, never a success then lost
    let _lock = match cmd.first().map(String::as_str) {
        Some(c @ ("acknowledge" | "import-block")) => Some(relayer::lock_relay_state_dir(&cfg.state_dir).map_err(|e| {
            anyhow::anyhow!("{e:#}: {c} refused, nothing written (a running jg-relay would write its own archive index over it at its next step): stop it by its PID, then run {c} again")
        })?),
        _ => None,
    };
    let mut archive = Archive::open(&cfg.state_dir.join("archive"))?;
    match cmd.first().map(String::as_str) {
        Some("acknowledge") => {
            let h: u64 = cmd.get(1).ok_or_else(|| anyhow::anyhow!("acknowledge <height> <reason>"))?.parse()?;
            let reason = cmd.get(2..).map(|r| r.join(" ")).filter(|r| !r.trim().is_empty()).ok_or_else(|| anyhow::anyhow!("a reason is required"))?;
            archive.acknowledge(h, &reason)?;
            archive.save()?;
            println!("block {h}: omission acknowledged ({reason})");
        }
        Some("import-block") => {
            let h: u64 = cmd.get(1).ok_or_else(|| anyhow::anyhow!("import-block <height> <file>"))?.parse()?;
            let raw = std::fs::read(cmd.get(2).ok_or_else(|| anyhow::anyhow!("import-block <height> <file>"))?)?;
            let id = match archive.index.get(&h) {
                Some(relayer::Body::Missing { block_id, .. }) | Some(relayer::Body::Acknowledged { block_id, .. }) | Some(relayer::Body::Unreadable { block_id, .. }) => *block_id,
                other => anyhow::bail!("block {h} is not missing ({other:?})"),
            };
            let n = archive.record(h, &id, &raw, &VaultRules::current())?.len();
            archive.save()?;
            println!("block {h} imported: {n} deposits");
        }
        Some("print-genesis") => {
            // the checkpoint the genesis key installs once (`initGenesis(cp)`), from this relayer's nodes
            let l: u64 = cmd.get(1).ok_or_else(|| anyhow::anyhow!("print-genesis <locked height>"))?.parse()?;
            let mut c = NodeClient::fill(&cfg.nodes[0].rpc, cfg.egress()?);
            let g = c.header(0)?.ok_or_else(|| anyhow::anyhow!("no block 0"))?;
            let mut chain = Chain::from_genesis(g);
            for h in 1..=l {
                chain.extend(c.header(h)?.ok_or_else(|| anyhow::anyhow!("no block {h}"))?)?;
            }
            let cp = genesis_checkpoint(l, chain.id_at(l).unwrap_or_default(), u256::to_be(&chain.work_at(l).unwrap_or_default()), chain.headers_digest(l).ok_or_else(|| anyhow::anyhow!("L ≥ 7"))?);
            println!("{}", json!({"checkpoint": cp, "checkpoint_id": hex0x(&cp.id()), "calldata": hex0x(&l1::init_genesis_by_key(&cp))}));
        }
        Some("claim-direct") => {
            // N2 / A5-22: a deposit no final root of the branch holds, minted by claimDepositDirect
            let usage = || anyhow::anyhow!("claim-direct <height> <txid>");
            let h: u64 = cmd.get(1).ok_or_else(usage)?.parse()?;
            let txid = parse32(cmd.get(2).ok_or_else(usage)?)?;
            let req = relayer::ClaimRequest::build(&archive, h, &txid)?;
            let path = relayer::queue_claim_request(&cfg.state_dir.join("claim-direct"), h, &txid)?;
            println!("queued {} ({} µJTM to 0x{}): the running jg-relay proves and sends it once block {h} is under a final anchor root", path.display(), req.deposit.amount, hex::encode(req.deposit.recipient));
        }
        other => anyhow::bail!("unknown command {other:?}: acknowledge | import-block | print-genesis | claim-direct"),
    }
    Ok(())
}

fn run() -> anyhow::Result<()> {
    // A5-15, decision 10 of the audit A5: hardened before anything is read (the hot key in clear, 0600). v1.7.4:
    // `jg-relay cosign` (a co-signer) locks its key's pages only, never the whole process (the operator's decision (c))
    let cosign_cmd = std::env::args().nth(1).as_deref() == Some("cosign");
    let h = if cosign_cmd { jetsam_guardian::harden::harden_key_pages_only() } else { jetsam_guardian::harden::harden() };
    log(&format!(
        "hardened: dumpable {}, core dumps {}, memory {}",
        if h.dumpable_off { "off" } else { "ON (prctl refused)" },
        if h.core_off { "off" } else { "ON (setrlimit refused)" },
        match &h.memory_locked {
            Ok(()) => "locked".to_string(),
            Err(why) => format!("NOT locked ({why})"),
        }
    ));
    anyhow::ensure!(h.dumpable_off && h.core_off, "the process cannot be hardened: jg-relay does not start");
    let mut args: Vec<String> = std::env::args().collect();
    let mut manual: Option<(std::path::PathBuf, std::path::PathBuf)> = None;
    let allow_unlocked = args.iter().any(|a| a == jetsam_guardian::harden::ALLOW_UNLOCKED_MEMORY);
    if cosign_cmd {
        anyhow::ensure!(!allow_unlocked, "jg-relay cosign: {} is refused (the key's pages are locked, or no start)", jetsam_guardian::harden::ALLOW_UNLOCKED_MEMORY);
        args.remove(1);
        // G4: `--manual <request.json> <signature.txt>`, the cold key on epyc1: one request signed by hand
        if args.len() == 6 && args[3] == "--manual" {
            manual = Some((std::path::PathBuf::from(&args[4]), std::path::PathBuf::from(&args[5])));
            args.truncate(3);
        }
        anyhow::ensure!(
            args.len() == 3 && args[1] == "--config",
            "jg-relay cosign --config <relay.toml> [--manual <request.json> <signature.txt>] (nothing else)"
        );
    }
    let args: Vec<String> = args.into_iter().filter(|a| a != jetsam_guardian::harden::ALLOW_UNLOCKED_MEMORY).collect();
    // The fast lane's dry run (RETOUR-RAPIDE SPEC §10): RPC reads only, a throwaway key, nothing sent.
    if args.get(1).map(String::as_str) == Some("fast-dry-run") {
        return jetsam_guardian::fast::dry_run_cli(&args[2..]);
    }
    // The fast lane for real: one fast release assembled, checked natively and handed to the node (or, with
    // --dry-run, written and not sent).
    if args.get(1).map(String::as_str) == Some("fast-release") {
        return jetsam_guardian::fast_release::fast_release_cli(&args[2..]);
    }
    // The fast lane run for real: burns, captures at once, fast releases, contradictions, slow releases of the burns
    // the fast lane did not pay (a dry run unless `--slow-release send`); and the cold key's revocation of the relay key.
    if args.get(1).map(String::as_str) == Some("fast-run") {
        return jetsam_guardian::fast_run::run_cli(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("fast-revoke") {
        return jetsam_guardian::fast_run::revoke_cli(&args[2..]);
    }
    // The light client of the L1: the committee updates the relay's node needs (and the anchor check).
    if args.get(1).map(String::as_str) == Some("light-feed") {
        return jetsam_guardian::light_feed::feed_cli(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("light-anchor") {
        return jetsam_guardian::light_feed::anchor_cli(&args[2..]);
    }
    // A-2: the passive watcher (no key, sends nothing): the contract's tip against its own nodes, the operator's pause
    // and alert commands (`watch.toml`, `jetsam_guardian::watch`)
    // v1.7.4: the gates of G, read only (`jetsam_guardian::g_gates`)
    if args.get(1).map(String::as_str) == Some("g-gates") {
        return jetsam_guardian::g_gates::cli(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("watch") {
        return jetsam_guardian::watch::watch_cli(&args[2..]);
    }
    // The fast lane's keys (the relay's, the cold revocation key): a secret from the system's randomness in a
    // file created 0600 (never over another), never printed; its public key printed.
    if args.get(1).map(String::as_str) == Some("fast-keygen") {
        let out = args
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| args.get(i + 1))
            .ok_or_else(|| anyhow::anyhow!("fast-keygen --out <file>"))?;
        let public = jetsam_guardian::fast::fast_keygen(std::path::Path::new(out))?;
        println!("public 0x{}", hex::encode(public));
        log(&format!("fast-keygen: secret written to {out} (0600, never printed); public key above"));
        return Ok(());
    }
    let (cfg, digest) = config(&args)?;
    anyhow::ensure!(
        cfg.cosign.is_some() == cosign_cmd,
        "{}: jg-relay does not start",
        if cosign_cmd { "jg-relay cosign needs a [cosign] section" } else { "a [cosign] configuration runs as `jg-relay cosign --config <file>`" }
    );
    if let Some(i) = args.iter().position(|a| a == "--config") {
        let rest: Vec<String> = args.iter().skip(i + 2).cloned().collect();
        if !rest.is_empty() {
            return operator(&cfg, &rest);
        }
    }
    // E-2: the hot key is held in locked memory only, unless the operator's explicit flag (an ALERT then); a co-signer
    // holds its co-signing key
    // (a co-signer: its key's pages locked by cosign::LockedSigner, or no start; read before any socket)
    let mut cosign_key = match &cfg.cosign {
        Some(x) => {
            let key = cosign::LockedSigner::spawn(&x.key_file).map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
            log(&format!("COSIGN_ONLY: key and signing stack locked alone, VmLck {} bytes (no mlockall)", jetsam_guardian::harden::locked_bytes().unwrap_or(0)));
            Some(key)
        }
        None => None,
    };
    if !cosign_cmd {
        let gate = jetsam_guardian::harden::memory_gate(&h, cfg.signer.holds_hot_key(cfg.profile()?), allow_unlocked);
        if let Some(alert) = gate.map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))? {
            log(&alert);
        }
    }
    unsafe {
        libc::signal(libc::SIGTERM, on_term as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_term as *const () as libc::sighandler_t);
    }
    let profile = cfg.profile()?;
    let egress = cfg.egress()?;
    let standby = cfg.standby_after_secs.map_or("standby off".to_string(), |s| {
        format!("STANDBY standby_after_secs {s}: a point only once the contract's newest point is {s} s old on the L1 clock")
    });
    log(&format!("config sha256 {digest}, {profile}, egress {egress:?}, {} nodes, cadence {} s, prover {}, {standby}", cfg.nodes.len(), cfg.cadence_secs, cfg.prover.mode));
    // F-7 (decision D-3): created 0700; on the public networks one others may read or write does not start it
    jetsam_guardian::private_state_dir(&cfg.state_dir, profile.strict()).map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
    std::fs::create_dir_all(&cfg.publish_dir)?;
    // T7.7 (A3): the state directory is this process's for the whole run (an operator's acknowledge or import-block
    // meanwhile is refused instead of written over), taken before any socket
    let _lock = relayer::lock_relay_state_dir(&cfg.state_dir).map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
    // A5-14: read before any socket (an unreadable state is no start, and nothing is dialled)
    let state = read_state(&cfg.state_dir.join("state.json"))?;
    let l1 = L1::via(&cfg.l1_rpc, egress);
    let chain_id = l1::hex_u64(&l1.rpc("eth_chainId", json!([]))?)?;
    anyhow::ensure!(chain_id == cfg.l1_chain_id, "the L1 endpoint is chain {chain_id}, not {}: jg-relay does not start", cfg.l1_chain_id);
    // v1.7.4: a co-signer has no sending path at all (RelayConfig::parse refused any [signer], from_address, prover)
    let tx = if cfg.cosign.is_some() { L1Tx::None } else { cfg.signer.open(profile, chain_id, cfg.from()?, &cfg.state_dir)? };
    match tx.recover(&l1)? {
        Recovered::Nothing => {}
        Recovered::Mined(r, label) => log(&format!("the {label} in flight at the stop was mined (block {}, status {})", r.block_number, r.status)),
        Recovered::Dropped(label) => log(&format!("the {label} in flight at the stop was dropped")),
        Recovered::Cancelled(label) => log(&format!("the {label} in flight at the stop was cancelled")),
    }
    // v1.7.4 G2: a submitting relayer's co-signers are the bridge's five signers, or it does not start
    let quorum = match (&cfg.cosign, &cfg.quorum) {
        (Some(_), _) => None,
        (None, None) => anyhow::bail!("no [quorum]: the bridge takes a point with QUORUM co-signatures only: jg-relay does not start"),
        (None, Some(q)) => {
            let bridge = jetsam_guardian::fill::parse20(&cfg.l1_bridge)?;
            let raw = l1.call(&hex0x(&bridge), &l1::selector("signers()"))?;
            anyhow::ensure!(raw.len() == 5 * 32, "signers(): {} bytes, not five words: jg-relay does not start", raw.len());
            let onchain: [[u8; 20]; 5] = std::array::from_fn(|i| raw[32 * i + 12..32 * i + 32].try_into().expect("20 bytes"));
            let signers = q.signers()?;
            jetsam_guardian::quorum::check_signers(&signers, &onchain).map_err(|e| anyhow::anyhow!("{e:#}"))?;
            // G4: the cold key (manual:) asked last, its directory absolute
            q.check_manual().map_err(|e| anyhow::anyhow!("{e:#}: jg-relay does not start"))?;
            log(&format!("QUORUM: {} co-signers, the bridge's signers() ({} needed)", signers.len(), jetsam_guardian::quorum::QUORUM));
            Some(Quorum {
                names: q.cosigners.iter().map(|c| c.name.clone()).collect(),
                urls: q.cosigners.iter().map(|c| c.url.clone()).collect(),
                tokens: q
                    .cosigners
                    .iter()
                    .map(|c| c.token_file.as_deref().map(jetsam_guardian::cosign_net::load_token).transpose().map_err(|e| anyhow::anyhow!("[[quorum.cosigners]] {}: {e:#}: jg-relay does not start", c.name)))
                    .collect::<anyhow::Result<_>>()?,
                signers,
                egress,
                chain_id,
                bridge,
            })
        }
    };
    let domain = cfg.domain()?;
    let mut nodes = Vec::new();
    let mut genesis: Option<HeaderInfo> = None;
    for n in &cfg.nodes {
        let mut c = NodeClient::fill(&n.rpc, egress);
        let g = c.header(0)?.ok_or_else(|| anyhow::anyhow!("node {} has no block 0", n.name))?;
        anyhow::ensure!(g.id == domain.network, "node {}'s genesis is not the configured network: jg-relay does not start", n.name);
        // D171, D176: the node applies this build's activations (its blocks are read as it accepts them), or no start
        jetsam_guardian::activations::require(&c, &n.name, jetsam_guardian::activations::Scope::All, "jg-relay")?;
        genesis.get_or_insert(g);
        nodes.push(c);
    }
    let prover: Rc<dyn Prover> = match cfg.prover.mode.as_str() {
        "none" => Rc::new(NoProver),
        "mock" => Rc::new(MockProver),
        "signed-test" => Rc::new(signed_test_prover(&cfg, &l1, &tx)?),
        _ => Rc::new(CommandProver {
            argv: cfg.prover.command.clone(),
            claim_argv: cfg.prover.claim_command.clone(),
            work_dir: cfg.state_dir.join("proofs"),
            timeout: Duration::from_secs(cfg.prover.timeout_secs),
            encode: relayer::program_input,
        }),
    };
    // BRIDGE2 (MN5CT §9 S1): MN-5 is judged by the bridge's own rule, read from it (a bridge without the getter: the
    // rule of before; an unknown answer: no start); the lead (20/12): no answer of the endpoint is asked again (30 s
    // times the failures in a row, 300 s at most), never a start on a rule guessed
    let bridge_hex = hex0x(&jetsam_guardian::fill::parse20(&cfg.l1_bridge)?);
    let mn5_rule = relayer::mn5_rule_asked(&mut || l1.call(&bridge_hex, &l1::selector("MN5_MAX_ELAPSED()")), Duration::from_secs(30), &mut |l| log(l)).map_err(|e| anyhow::anyhow!("the bridge {bridge_hex}: {e}: jg-relay does not start"))?;
    log(mn5_rule.describe());
    if let Some(n) = cfg.prover.max_new_headers {
        log(&format!("max_new_headers {n}: at most {n} new blocks a point unless MN-5 asks more (C1-a), a point as soon as the last one is accepted while more are behind (C1-b)"));
    }
    let archive = Archive::open(&cfg.state_dir.join("archive"))?;
    log(&format!(
        "signer 0x{} ({}), {} checkpoints known, {} bodies archived, {} missing ({} of them unreadable by this build, their bytes kept)",
        hex::encode(tx.address()),
        match tx {
            L1Tx::Local(_) => "local key",
            L1Tx::Endpoint { .. } => "endpoint, TEST",
            L1Tx::None => "none: cosign_only, nothing is ever sent",
        },
        state.known.len(),
        archive.index.len(),
        archive.missing().len(),
        archive.unreadable().len()
    ));
    let events = cfg.state_dir.join("events.jsonl");
    // M-13: the chain kept at the last run, read back (every id and link checked again), else from the genesis; the
    // first sync then reads only what changed since (a reorganization meanwhile included: the same rules)
    let genesis = genesis.ok_or_else(|| anyhow::anyhow!("no node"))?;
    let chain = match std::fs::read(cfg.state_dir.join("chain.bin")) {
        Ok(bytes) => match relayer::chain_from_bytes(genesis.clone(), &bytes) {
            Ok(c) => {
                log(&format!("chain kept at the last run read back: tip {}", c.tip_height()));
                c
            }
            Err(e) => {
                log(&format!("chain.bin not used ({e:#}): read again from the genesis"));
                Chain::from_genesis(genesis)
            }
        },
        Err(_) => Chain::from_genesis(genesis),
    };
    // M-1: off the private rehearsal (synthetic headers), every header taken carries its ASERT target and its proof of work
    let check_headers = profile.strict();
    // v1.7.4: the co-signer's key (0600/0400, this user's) and its loopback listener
    let cosign = match &cfg.cosign {
        None => None,
        Some(x) => {
            let key = cosign_key.take().ok_or_else(|| anyhow::anyhow!("the co-signing key was not read"))?;
            let listener = if manual.is_some() {
                log(&format!("COSIGN_MANUAL: cold key 0x{}, one request signed by hand, no socket; this process sends nothing to the L1", hex::encode(cosign::Cosigner::address(&key))));
                None
            } else {
                let token = x.auth_token_file.as_deref().map(jetsam_guardian::cosign_net::load_token).transpose().map_err(|e| anyhow::anyhow!("[cosign] {e:#}: jg-relay does not start"))?;
                let authenticated = token.is_some();
                let listener = std::net::TcpListener::bind(&x.listen).map_err(|e| anyhow::anyhow!("[cosign] listen {}: {e}: jg-relay does not start", x.listen))?;
                let listener = jetsam_guardian::cosign_net::spawn(listener, token, jetsam_guardian::cosign_net::REQUEST_DEADLINE)?;
                log(&format!(
                    "COSIGN_ONLY: co-signer 0x{} listening on {} ({}; a request within {} s, read off the main loop); this process sends nothing to the L1",
                    hex::encode(cosign::Cosigner::address(&key)),
                    x.listen,
                    if authenticated { "its collector's token required" } else { "NO token: the private rehearsal only" },
                    jetsam_guardian::cosign_net::REQUEST_DEADLINE.as_secs()
                ));
                Some(listener)
            };
            let past_r = cosign::PastR {
                r: cosign::switch_height(jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.base_return.bridge_rotations, &jetsam_guardian::fill::parse20(&cfg.l1_bridge)?),
                pins: jetsam_chain::consensus::params::V1_7_4_CROSSING_PINS,
                r_tagged: None,
            };
            // I1: whether this co-signer checks its own node past R (its bridge is a rotation's with a snapshot minter)
            log(&format!(
                "COSIGN past R: switch_height {:?} for the bridge {}, R crossing pins {}",
                past_r.r,
                cfg.l1_bridge,
                if past_r.pins.is_some() { "declared" } else { "not declared" }
            ));
            let bridge = jetsam_guardian::fill::parse20(&cfg.l1_bridge)?;
            // P2: the old wJTM's logs scanned from its first block on every Base endpoint, apart from the requests
            let minter = cosign::snapshot_minter(jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.base_return.bridge_rotations, &bridge);
            let scanner = match (x.old_wjtm_from_block, minter) {
                (Some(from), Some(minter)) => {
                    let rpcs: Vec<(String, std::sync::Arc<dyn jetsam_guardian::base_capture::BaseRpc + Send + Sync>)> = x
                        .base_rpcs
                        .iter()
                        .enumerate()
                        .map(|(i, u)| (format!("base_rpcs[{i}]"), std::sync::Arc::new(L1::via(u, egress)) as std::sync::Arc<dyn jetsam_guardian::base_capture::BaseRpc + Send + Sync>))
                        .collect();
                    let window = x.logs_window.unwrap_or(snapshot::DEFAULT_LOGS_WINDOW);
                    log(&format!(
                        "COSIGN snapshot: minter 0x{}, the old wJTM's logs read from Base block {from} on {} endpoints ({window} blocks a window), apart from the requests",
                        hex::encode(minter),
                        rpcs.len()
                    ));
                    let pause = Duration::from_secs(cfg.poll_secs.max(1));
                    // the lead (19/12): each endpoint's scan kept in [cosign] scan_state_dir (F-7: created 0700, private on
                    // the public networks), resumed at the start
                    let keep = match &x.scan_state_dir {
                        None => {
                            log(&format!("COSIGN snapshot: [cosign] scan_state_dir is not configured: the scan is read again from block {from} at each start"));
                            None
                        }
                        Some(dir) => {
                            jetsam_guardian::private_state_dir(dir, profile.strict()).map_err(|e| anyhow::anyhow!("[cosign] scan_state_dir: {e:#}: jg-relay does not start"))?;
                            log(&format!("COSIGN snapshot: each endpoint's scan kept in {} (resumed at the start, its last blocks read again)", dir.display()));
                            Some(snapshot::ScanKeep { dir: dir.clone(), urls: x.base_rpcs.clone(), log })
                        }
                    };
                    Some(snapshot::Scanner::spawn_kept(rpcs, snapshot::ScanConfig { chain_id, minter, bridge, from, window, pause }, keep)?)
                }
                (None, _) => None,
                (Some(_), None) => {
                    log("COSIGN snapshot: this build has no snapshot minter for this bridge: no snapshot root is signed");
                    None
                }
            };
            // P2 (§6 (7), the lead's decision 1): gate A read as g-gates reads it, in its own thread, apart from the requests
            let gate_a = match &x.gates_config {
                None => {
                    log("COSIGN gate A: [cosign] gates_config is not configured: no snapshot root is signed");
                    None
                }
                Some(path) => {
                    let text = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("[cosign] gates_config {}: {e}: jg-relay does not start", path.display()))?;
                    // N-04 (fail closed): the gates' new_bridge is this bridge, old_suspect_minted is noted, the
                    // old_bridge is the snapshot minter's oldBridge(), read now on [cosign] base_rpcs (F-04), and gate
                    // A's l1_rpcs could be read (T-04); gate A then reads the checked gates, each verdict logged
                    let refused = |e: anyhow::Error| anyhow::anyhow!("[cosign] gates_config {}: {e:#}: jg-relay does not start", path.display());
                    let minter = minter.ok_or_else(|| {
                        refused(anyhow::anyhow!("this build has no snapshot minter for the bridge {}: the gates' old_bridge cannot be checked against its oldBridge()", cfg.l1_bridge))
                    })?;
                    let bases: Vec<L1> = x.base_rpcs.iter().map(|u| L1::via(u, egress)).collect();
                    let named: Vec<(String, &dyn jetsam_guardian::base_capture::BaseRpc)> =
                        bases.iter().enumerate().map(|(i, l)| (format!("base_rpcs[{i}]"), l as &dyn jetsam_guardian::base_capture::BaseRpc)).collect();
                    let old_bridge = jetsam_guardian::g_gates::minter_old_bridge_agreed(&named, chain_id, &minter).map_err(refused)?;
                    // the lead's decision B: the old bridge's logs read on from one read to the next (cosign_gate_a)
                    let watch = jetsam_guardian::g_gates::cosign_gate_a(
                        &text,
                        &bridge,
                        &old_bridge,
                        |gates, logs| jetsam_guardian::g_gates::read(gates, logs, &|_| {}).map(|g| g.a),
                        log,
                        Duration::from_secs(jetsam_guardian::g_gates::GATE_A_EVERY_SECS),
                        Duration::from_secs(jetsam_guardian::g_gates::GATE_A_RETRY_SECS),
                    )
                    .map_err(refused)?;
                    log(&format!(
                        "COSIGN gate A: read as g-gates reads it ({}), every {} s apart from the requests; a snapshot root is signed only with it GREEN, read at most {} s before",
                        path.display(),
                        jetsam_guardian::g_gates::GATE_A_EVERY_SECS,
                        jetsam_guardian::g_gates::GATE_A_MAX_AGE_SECS
                    ));
                    Some(watch)
                }
            };
            Some(CosignService { key, listener, refused_logged: 0, old_wjtm_from: x.old_wjtm_from_block, scanner, scan_logged: (0, String::new()), gate_a, past_r, chain_id, bridge, gl: None, served: (0, 0) })
        }
    };
    let mut r = Relay {
        bridge: hex0x(&jetsam_guardian::fill::parse20(&cfg.l1_bridge)?),
        l1,
        tx,
        rules: VaultRules::current(),
        nodes,
        chain,
        archive,
        state,
        prover,
        while_proving_every: relayer::while_proving_every(profile, cfg.poll_secs),
        events,
        trees_at: None,
        read_to_time: 0,
        reread_at: None,
        standby_takeover: None,
        node_off: Vec::new(),
        mn5_rule,
        check_headers,
        pow_checked: HashSet::new(),
        halt_unlatched: None,
        alerted_at: HashMap::new(),
        failed_steps: 0,
        caught_up: true,
        catch_up: false,
        chain_kept: ([0u8; 32], 0),
        cosign,
        quorum,
        cfg,
    };
    r.event(json!({"event": "start", "config_sha256": digest, "signer": hex0x(&r.tx.address()), "prover": r.prover.name()}));
    // RELFIX2 (D171): every body kept unreadable, read again with this build's rules before the first step
    let again = r.archive.unreadable().into_iter().filter(|h| r.read_again(*h, "after upgrade, at start")).count();
    if again > 0 {
        r.save();
    }
    if let Some((request, signature)) = manual {
        return manual_sign(&mut r, &request, &signature);
    }
    while !STOP.load(Ordering::SeqCst) {
        let stepped = if r.cosign.is_some() { r.cosign_step() } else { r.step() };
        match stepped {
            Ok(()) => r.failed_steps = 0,
            Err(e) => {
                log(&format!("step: {e:#}"));
                // M-10: steps that keep failing leave the log
                r.failed_steps += 1;
                if r.failed_steps % FAILED_STEPS_ALERT == 0 {
                    r.alert("STEPS_FAILING", &format!("{} steps in a row ended in an error, the last: {e:#}", r.failed_steps));
                }
            }
        }
        r.save();
        r.keep_chain(false);
        for _ in 0..(r.cfg.poll_secs * 5) {
            if STOP.load(Ordering::SeqCst) {
                break;
            }
            r.serve_cosign();
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    r.save();
    r.keep_chain(true);
    log("stopped");
    Ok(())
}

/// G4: `jg-relay cosign --manual <request.json> <signature.txt>` on epyc1 (the cold key): this machine's chain read
/// up to its node's tip, the request checked as the service checks it, shown in French; signed only on OUI, the
/// signature written to a new file (never over one). Exit 0: signed.
fn manual_sign(r: &mut Relay, request: &std::path::Path, signature: &std::path::Path) -> anyhow::Result<()> {
    let req = cosign::parse_manual(&std::fs::read(request).map_err(|e| anyhow::anyhow!("{}: {e}", request.display()))?)?;
    let digest = cosign::manual_digest(&req)?;
    anyhow::ensure!(!signature.exists(), "{} existe déjà : rien n'est écrasé, rien n'est signé", signature.display());
    eprintln!("Lecture de la chaîne sur le nœud de cette machine…");
    loop {
        anyhow::ensure!(!STOP.load(Ordering::SeqCst), "arrêté : rien n'est signé");
        if let Err(e) = r.cosign_step() {
            log(&format!("step: {e:#}"));
        }
        r.save();
        r.keep_chain(false);
        if r.caught_up {
            break;
        }
        std::thread::sleep(Duration::from_secs(r.cfg.poll_secs.max(1)));
    }
    // P2: a snapshot root by hand is checked against Base too: every endpoint's scan read through B first
    if let cosign::ManualRequest::Snapshot(s) = &req {
        if let Some(scanner) = r.cosign.as_ref().and_then(|c| c.scanner.as_ref()) {
            eprintln!("Lecture des journaux de l'ancien wJTM sur Base jusqu'au bloc B {} (chaque point d'accès)…", s.base_block);
            let mut said = 0;
            while !scanner.stopped() && !scanner.read_to().iter().all(|x| x.is_some_and(|x| x >= s.base_block)) {
                anyhow::ensure!(!STOP.load(Ordering::SeqCst), "arrêté : rien n'est signé");
                if now_unix() >= said + 30 {
                    log(&format!("cosign: snapshot scan: {}", scanner.status()));
                    said = now_unix();
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        // the lead's decision 1: gate A's first read (g-gates') ended
        if let Some(w) = r.cosign.as_ref().and_then(|c| c.gate_a.as_ref()) {
            eprintln!("Lecture de la porte A (comme g-gates : ancien pont, archive, nœuds)…");
            while !w.done() {
                anyhow::ensure!(!STOP.load(Ordering::SeqCst), "arrêté : rien n'est signé");
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    }
    let c = r.cosign.as_ref().ok_or_else(|| anyhow::anyhow!("no co-signing key"))?;
    let rotations = jetsam_chain::consensus::destination::state::DestinationRules::CONSENSUS.base_return.bridge_rotations;
    let switch = cosign::switch_height(rotations, &c.bridge);
    let a = cosign::answer_manual(&c.key, c.chain_id, &c.bridge, &r.chain, &r.archive.index, c.gl, r.caught_up, switch, &req, &mut || c.gate_a_now(), &mut |b| c.base_at(b), &mut cosign::Nodes { nodes: &r.nodes, chain: &r.chain }, &mut |summary| {
        eprintln!("\n{summary}\n\nTape OUI (en majuscules) puis Entrée pour signer ; n'importe quoi d'autre refuse :");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).is_ok() && line.trim() == "OUI"
    }, now_unix());
    cosign::finish_manual(&a, &digest, &cosign::Cosigner::address(&c.key), signature)?;
    log(&format!("COSIGN_MANUAL: signed 0x{} into {}", hex::encode(digest), signature.display()));
    eprintln!("Signé. La signature est dans {} : la rapporter dans le dossier de la clé froide de r1 (même nom).", signature.display());
    Ok(())
}

/// A-7: the test bridge's prover, this relayer's own key (`[signer] key_file`, read like the signer's: never argv)
/// signing under each program's vkey as the bridge's adapters hold them (`verifier()`/`claimVerifier()` →
/// `programVKey()`), only when their test verifier (`sp1()` → `relayKey()`) takes this key.
fn signed_test_prover(cfg: &RelayConfig, l1: &L1, tx: &L1Tx) -> anyhow::Result<relayer::SignedTestProver> {
    let path = cfg.signer.key_file.as_ref().ok_or_else(|| {
        anyhow::anyhow!("[prover] mode = \"signed-test\" signs with the relayer's own key: [signer] key_file is required")
    })?;
    let key = jetsam_guardian::l1tx::HotKey::load(path)?;
    anyhow::ensure!(key.address() == tx.address(), "[prover] mode = \"signed-test\": the signer is not the key of [signer] key_file");
    let read = |to: &[u8; 20], sig: &str| -> anyhow::Result<[u8; 32]> { Ok(word(&l1.call(&hex0x(to), &l1::selector(sig))?, 0)) };
    let address = |w: [u8; 32]| -> [u8; 20] { w[12..].try_into().expect("20 bytes") };
    let bridge = jetsam_guardian::fill::parse20(&cfg.l1_bridge)?;
    let (cp, claim) = (address(read(&bridge, "verifier()")?), address(read(&bridge, "claimVerifier()")?));
    let (cp_vkey, claim_vkey) = (read(&cp, "programVKey()")?, read(&claim, "programVKey()")?);
    let (test, test_claim) = (address(read(&cp, "sp1()")?), address(read(&claim, "sp1()")?));
    anyhow::ensure!(test == test_claim, "the bridge's two adapters wrap two verifiers (0x{} / 0x{}): jg-relay does not start", hex::encode(test), hex::encode(test_claim));
    relayer::check_signed_test_key(&address(read(&test, "relayKey()")?), &key.address())?;
    log(&format!(
        "A-7 test verifier 0x{} takes this relayer's key; vkeys: checkpoint 0x{}, claim 0x{}",
        hex::encode(test),
        hex::encode(cp_vkey),
        hex::encode(claim_vkey)
    ));
    Ok(relayer::SignedTestProver::new(key, cp_vkey, claim_vkey))
}

/// The word before an error that ends the process: `refusé` for the cold key signed by hand (`cosign --manual`: the
/// operator's own "no", or a signature file already there, is a refusal, not the relayer dying), `fatal` otherwise.
/// Either way the exit status stays 1: a script never takes a refusal for a signature.
fn exit_word(args: &[String]) -> &'static str {
    if args.get(1).map(String::as_str) == Some("cosign") && args.iter().any(|a| a == "--manual") { "refusé" } else { "fatal" }
}

fn main() {
    if let Err(e) = run() {
        log(&format!("{}: {e:#}", exit_word(&std::env::args().collect::<Vec<_>>())));
        std::process::exit(1);
    }
}


#[cfg(test)]
mod exit_word_tests {
    use super::exit_word;
    fn args(a: &[&str]) -> Vec<String> { a.iter().map(|s| s.to_string()).collect() }

    /// The operator's own refusal (or an existing signature file) at the cold key is not the relayer dying.
    #[test]
    fn a_manual_cosign_that_ends_in_an_error_says_refused_not_fatal() {
        assert_eq!(exit_word(&args(&["jg-relay", "cosign", "--config", "c.toml", "--manual", "r.json", "s.txt"])), "refusé");
        assert_eq!(exit_word(&args(&["jg-relay", "--config", "r1.toml"])), "fatal");
        assert_eq!(exit_word(&args(&["jg-relay", "cosign", "--config", "c.toml"])), "fatal");
    }
}

