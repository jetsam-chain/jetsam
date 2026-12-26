// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.
// Portions derived from an Apache-2.0 licensed upstream; see NOTICE.

//! All consensus constants.

/// Target inter-block interval in seconds.
///
/// ASERT adjusts PoW difficulty so all hardware converges to this target.
/// Bounded below by `prove_block_time` on the miner's hardware; PoW is
/// ordering-only, not security-critical.
/// JETSAM CHANGE: 90 s, up from upstream's 20 s.
///
/// Three independent constraints converge on this value:
///   1. the 21M schedule at 50 JTM/block requires ~90 s blocks;
///   2. the recursive prover needs 7–35 s per template — at 20 s a miner sits
///      idle for a large share of every block (measured duty cycle upstream:
///      79%), and the prover cannot even keep up in the worst case;
///   3. that idle window hands a structural head start to whoever found the
///      previous block, which is what makes a minority miner lose blocks far
///      beyond its hashrate share.
///
/// Must divide one day exactly — see the assertion below. 86400 / 90 = 960.
///
/// # The released interval, not "the" interval (v1.5)
///
/// This is the target interval of every block **below**
/// [`V1_5_ACTIVATION_HEIGHT`] — the rule every block the chain already holds
/// was judged by, and therefore a value that never changes. From that height
/// on a block targets [`BLOCK_TIME_V1_5`]. A rule that a block at or above the
/// activation can reach reads [`block_time_at`] with that block's height,
/// never this constant: reading it there would judge a v1.5 block by the 90 s
/// rule, and moving it would re-judge every header already in the chain.
///
/// The development allocation does not read this constant: its two payout
/// cadences are literals (`development_allocation::DEVELOPMENT_PAYOUT_INTERVAL_90S`
/// and `_180S`), so changing the interval cannot move a past payout.
pub const BLOCK_TIME: u64 = 90;

const _: () = assert!(
    (24_u64 * 60 * 60).is_multiple_of(BLOCK_TIME),
    "BLOCK_TIME must divide one day exactly"
);

/// Target interval of every block at or above [`V1_5_ACTIVATION_HEIGHT`].
///
/// Decided on 2026-09-29 together with the m = 25 large class ("voie A"):
/// one hardfork, never the interval alone. Read through [`block_time_at`].
pub const BLOCK_TIME_V1_5: u64 = 180;

const _: () = assert!(
    (24_u64 * 60 * 60).is_multiple_of(BLOCK_TIME_V1_5),
    "BLOCK_TIME_V1_5 must divide one day exactly"
);

/// Number of blocks per ASERT epoch: the anchor rolls every six blocks on both
/// sides of the v1.5 height. It only sets how often the anchor is refreshed;
/// the response speed is [`halflife_at`], in seconds.
pub const EPOCH_LENGTH: u64 = 6;

/// ASERT halflife in seconds below [`V1_5_ACTIVATION_HEIGHT`]: 540 s, six
/// 90-second blocks.
///
/// It used to be written `EPOCH_LENGTH × BLOCK_TIME`. That formula is the
/// released value and is pinned below, but it no longer *defines* the
/// halflife: applied to the 180-second interval it would silently give
/// 1 080 s, a decision the operator did not take. Read through
/// [`halflife_at`].
pub const HALFLIFE: u64 = 540;

const _: () = assert!(
    HALFLIFE == EPOCH_LENGTH * BLOCK_TIME,
    "the released halflife is six released intervals"
);

/// ASERT halflife in seconds at and above [`V1_5_ACTIVATION_HEIGHT`]: **540 s,
/// unchanged in seconds** — three 180-second blocks instead of six 90-second
/// ones.
///
/// Decided with the operator on 2026-10-01 (decision D1 of the M3 plan): the
/// mining network is concentrated, so the departure of one large miner is the
/// scenario to absorb fast. Simulated at 180 s (plan M3 §0.4): a drop to 10 %
/// of the hashrate costs 65 min for the next ten blocks at 540 s against 87 min
/// at 1 080 s, for a difficulty about 1.6 times noisier at steady state.
pub const HALFLIFE_V1_5: u64 = 540;

/// ASERT halflife in seconds for every child above [`V1_6_ACTIVATION_HEIGHT`]:
/// **2 160 s**, twelve 180-second blocks. Read through
/// `difficulty::DifficultySchedule::halflife_at`.
pub const HALFLIFE_V1_6: u64 = 2_160;

/// Target interval, in seconds, of the block at `height`: [`BLOCK_TIME`] below
/// [`V1_5_ACTIVATION_HEIGHT`], [`BLOCK_TIME_V1_5`] from it on.
///
/// "The interval of block `h`" is the one that ends with it, from `h - 1` to
/// `h`. The activation block's own interval is therefore a v1.5 one, which is
/// what its derived target (half the 90-second one) is calibrated for.
#[inline]
pub const fn block_time_at(height: u64) -> u64 {
    block_time_at_with(height, V1_5_ACTIVATION_HEIGHT)
}

/// Testable twin of [`block_time_at`] with the v1.5 activation height injected.
#[inline]
pub const fn block_time_at_with(height: u64, v1_5_activation: Option<u64>) -> u64 {
    if v1_5_active_with(height, v1_5_activation) {
        BLOCK_TIME_V1_5
    } else {
        BLOCK_TIME
    }
}

/// ASERT halflife, in seconds, for the child block at `height`.
#[inline]
pub const fn halflife_at(height: u64) -> u64 {
    halflife_at_with(height, V1_5_ACTIVATION_HEIGHT)
}

/// Testable twin of [`halflife_at`] with the v1.5 activation height injected.
#[inline]
pub const fn halflife_at_with(height: u64, v1_5_activation: Option<u64>) -> u64 {
    if v1_5_active_with(height, v1_5_activation) {
        HALFLIFE_V1_5
    } else {
        HALFLIFE
    }
}

/// The target of the block at [`V1_5_ACTIVATION_HEIGHT`] is **derived, not
/// declared** (decision of 2026-10-01): the ASERT target the 90-second rule
/// gives it, halved (`difficulty::v1_5_activation_target`).
///
/// The interval doubles at that height. ASERT anchors on the **parent's**
/// timestamp and measures elapsed time against the ideal of the rule in force,
/// so a target carried across the boundary unchanged would be calibrated for
/// 90-second blocks: the first v1.5 blocks would come about twice too fast
/// until ASERT had walked the difficulty up, roughly one halflife. The
/// proof-of-work does not change at v1.5 (unlike v1.4), so the equilibrium
/// target at 180 s is simply half the one at 90 s at the same hashrate: the
/// activation block carries exactly that, with no measurement to take and no
/// number to carve before arming. It is also heavier than its parent, so no
/// reorg window opens at the boundary. From `activation + 1` on, ASERT resumes
/// at 180 s against an anchor floored at the activation height
/// (`header::asert_anchor_height`).

/// Dormant hardfork: first block height whose ASERT target is computed with
/// the corrected `2^(frac/65536)` polynomial. **`u64::MAX` means "never".**
///
/// The polynomial shipped at genesis (`difficulty::asert_factor_legacy`) was
/// mis-transcribed from the BCH reference: the quadratic term is divided by
/// 65536 once too often and the cubic term is identically zero. It is up to
/// 15.2 % below `2^x` and steps by 18 % at every halflife crossing. The
/// corrected polynomial (`difficulty::asert_factor_fixed`) is within 0.012 %
/// of `2^x` and continuous. See `difficulty.rs` for both.
///
/// Semantics: a child block at `height < ASERT_POLYNOMIAL_FIX_HEIGHT` must
/// carry the legacy target; a child at `height >= ASERT_POLYNOMIAL_FIX_HEIGHT`
/// must carry the corrected one. The block at exactly this height is the
/// first one affected. Nothing else in header validation changes.
///
/// # Arming (operator decision, never a routine edit)
///
/// The real height is decided with the network operator and must sit far
/// enough above the tip that every node and every miner is running a binary
/// that carries this constant *before* the height is reached; any node still
/// on the old rule rejects block `H` with `BadDifficultyTarget` and forks.
/// `difficulty::tests::asert_polynomial_fix_is_not_armed` fails the moment
/// this value is anything but `u64::MAX`, so arming is visible in CI.
///
/// The target is not part of the HistoryStep relation: the circuit binds the
/// header's `difficulty_target` lanes only through the `SEMHDR` hash and never
/// recomputes them (`jetsam_recursive::acceptance::block_slots`,
/// `append_direct_block_tail`), so the proof bank and the v7 network profile
/// are unchanged by this switch.
///
/// # ASERT anchor at activation: kept, not reset
///
/// Jetsam's anchor rolls every `EPOCH_LENGTH` (6) blocks
/// (`header::asert_anchor_height`), so unlike BCH's single genesis-era anchor
/// there is no long-lived exponent to reinterpret under the new curve: at any
/// block the exponent spans at most five intervals, and the only state carried
/// across an epoch edge is the anchor block's own target, which is a valid
/// number under either polynomial. Resetting the anchor to `H` would buy
/// nothing and would touch every anchor-derivation site (node, snapshot
/// staging, external template builders) for no consensus benefit. Activation
/// therefore changes exactly one thing: which polynomial maps `frac` to a
/// factor.
///
/// Expected effect: the first affected blocks get a target up to 18 % easier
/// than the legacy rule would have given (only when `frac` is near its top;
/// nothing at `frac = 0`), and the legacy bias that hardened every early
/// parent by up to 15 % disappears. Monte-Carlo of the rolling-anchor loop at
/// constant hashrate (40 000 blocks): legacy ≈ 99 s per block, corrected ≈
/// 90 s; stationary difficulty ≈ 8–9 % lower after the fix.
/// # Armed for mainnet
///
/// Height 2000, chosen with the operator on 2026-09-05 with the tip at 1897 —
/// about three hours of notice at the interval the chain was actually
/// producing. This is a hardfork: a node older than v1.1.0 keeps computing the
/// legacy target from height 2000 on and rejects blocks that follow the
/// corrected curve. Below 2000 the two versions agree byte for byte, which
/// `difficulty::tests::production_next_target_replays_mainnet_headers_exactly`
/// proves against real mainnet headers.
#[cfg(not(feature = "testnet"))]
pub const ASERT_POLYNOMIAL_FIX_HEIGHT: u64 = 2000;

/// The test chain reset on 2026-10-07 carries the corrected polynomial from its
/// first block. The public network crossed 2000 long before v1.4 and will meet
/// v1.5 with the corrected curve only; a test chain that crossed the fix after
/// v1.5 would rehearse an order of clocks the public network never sees.
#[cfg(feature = "testnet")]
pub const ASERT_POLYNOMIAL_FIX_HEIGHT: u64 = 0;

/// First block height governed by the complete v1.2 consensus rules.
///
/// **`None` keeps every v1.2 rule disabled.** One activation height is set
/// once, for the whole upgrade: the shared-path terminal encoding, the raised
/// terminal cap, the 24-page small class and the two-epoch transaction anchor
/// all switch on this single clock. Individual v1.2 changes must never
/// introduce an independent one — two clocks are two forks, and the second one
/// partitions the network on a day nobody watched.
///
/// # Arming (operator decision, never a routine edit)
///
/// The height is decided with the network operator and must sit far enough
/// above the tip that every node and every miner runs a binary carrying this
/// constant *before* the height is reached. rplant places about 96 % of the
/// blocks: if that miner misses the date, **we** are the minority chain. The
/// three hours of notice taken for `ASERT_POLYNOMIAL_FIX_HEIGHT` are not a
/// precedent — that fork was native-only and touched no proof artifact.
///
/// `wire_limits::tests::arming_the_fork_takes_two_deliberate_edits` fails the
/// moment this value disagrees with the declaration beside it, so arming is
/// visible in CI and cannot happen as a side effect of an unrelated edit.
///
/// **Armed at 8450 on 2026-09-11.** The tip was 7249 at 11:26:15 UTC and the
/// measured interval was 90.2 s over the preceding 960 blocks, 92.4 s over the
/// last 100 — so 1201 blocks is between 30.1 and 30.8 hours of notice, landing
/// on 2026-09-12 around 17:30-18:15 UTC.
///
/// The margin is deliberately on the late side. An operator given more time
/// than announced loses nothing; one given less loses the ability to sync at
/// all, and the largest miner on this chain places about 96 % of the blocks.
#[cfg(not(feature = "testnet"))]
pub const V1_2_ACTIVATION_HEIGHT: Option<u64> = Some(8450);

/// The test chain arms the fork, so the crossing can be watched on a real chain
/// with real pre-fork history behind it — the one thing no bench stands in for.
/// Chosen against that chain's own tip, which was 859 when this was set.
///
/// A mainnet build never sees this value: the `cfg` above keeps mainnet `None`,
/// and the test-chain identity is a separate feature, so arming one cannot arm
/// the other. A binary carrying this constant also carries the `tj1…` address
/// prefix and its own genesis, and therefore cannot join the mainnet at all.
#[cfg(feature = "testnet")]
pub const V1_2_ACTIVATION_HEIGHT: Option<u64> = Some(0);

/// Whether one candidate block height is governed by the v1.2 consensus rules.
#[inline]
pub const fn v1_2_active(height: u64) -> bool {
    v1_2_active_with(height, V1_2_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_2_active`] with the activation height injected.
#[inline]
pub(crate) const fn v1_2_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// First block height governed by the v1.3 consensus rules.
///
/// **`None` keeps every v1.3 rule disabled**, and that is what every profile
/// carries today. One activation height for the whole upgrade: the 24-page
/// small class, the two-epoch transaction anchor, the second matrix pack
/// generation and the recursion root carried in the public IO all switch on
/// this single clock, and on nothing else. A binary with this constant at
/// `None` proves, verifies and encodes byte for byte what v1.2.0 does.
///
/// # Why this is not [`V1_2_ACTIVATION_HEIGHT`]
///
/// v1.2 is armed and past — 8450 on mainnet, genesis on the test chain.
/// Hanging the v1.3 rules off that constant would arm them retroactively, at
/// a height the chain crossed days ago, against blocks that were proved by a
/// pack whose small class held 25 pages. A node built that way judges live
/// history by a ladder that has never existed and rejects the chain it is
/// syncing. Two clocks are two forks, and this is the second one.
///
/// # Arming (operator decision, never a routine edit)
///
/// The height is decided with the network operator and must sit far enough
/// above the tip that every node and every miner runs a binary carrying this
/// constant *before* the height is reached. rplant places about 96 % of the
/// blocks: if that miner misses the date, **we** are the minority chain.
/// This fork changes the proof relation itself, so the notice has to cover
/// the time it takes every operator to install a binary that carries the
/// second matrix pack.
///
/// `wire_limits::tests::arming_v1_3_takes_two_deliberate_edits` fails the
/// moment this value disagrees with the declaration beside it, so arming is
/// visible in CI and cannot happen as a side effect of an unrelated edit.
///
/// **Armed at 17750 on 2026-09-21**, decided with the network operator against
/// a tip of 16950 and a measured rate of 89.3 s per block — about seventeen
/// hours of notice from the announcement, published as a height rather than a
/// time, because the hour depends on everyone's hashrate and the height does
/// not.
///
/// What earned this height: the test chain crossed at block 20 and has run
/// past both development payout blocks, 960 and 1920, under two competing
/// miners and through 50 reorganisations, with no proof failure. The large
/// proof class — the one that stopped the chain in v1.2 — has been produced,
/// sealed at block 2629, and re-verified by a peer that had never seen it.
#[cfg(not(feature = "testnet"))]
pub const V1_3_ACTIVATION_HEIGHT: Option<u64> = Some(17_750);

/// The test chain crosses v1.3 first, so the crossing is watched before the
/// public network is ever armed.
///
/// Two earlier attempts are worth remembering. The first was armed at 1304 and
/// stalled there on a decoding defect, since fixed: the first block of a new
/// relation is its base and reads no parent terminal. The second crossed at
/// 1419, ran 500 blocks, and stopped dead at 1920 — the first development
/// payout after the fork — because the pack had been generated under the
/// public profile and had frozen that network's fund addresses. Such a
/// disagreement is invisible on 959 blocks out of 960 and fatal on the 960th.
///
/// The chain was then rebuilt from genesis with a pack generated under this
/// profile, which is why the height is low: 20 is simply above the tip the
/// corrected binary was deployed at. It crossed, and has since passed both
/// 960 and 1920 — the two payout blocks — without a proof failure. Nothing is
/// armed on the public network until a height is chosen there with the
/// operator, against the tip of the day.
#[cfg(feature = "testnet")]
pub const V1_3_ACTIVATION_HEIGHT: Option<u64> = Some(20);

/// First block height whose proof-of-work digest is [`crate::consensus::pow_walk`].
///
/// **`None` keeps the cache-resident PoW dormant**, and that is what every profile
/// carries today. A binary with this constant at `None` mines, verifies and
/// encodes byte for byte what v1.3.1 does.
///
/// # Why this is its own clock
///
/// It is not [`V1_3_ACTIVATION_HEIGHT`] and it must never be hung off it. v1.3 is
/// armed and past — 17750 on mainnet, block 20 on the test chain — so reusing that
/// constant would arm the new digest retroactively, at heights the chains crossed
/// days ago, against blocks proved under the Poseidon2b sponge. Every node built
/// that way would reject the chain it is syncing. Three clocks are three forks, and
/// this is the third.
///
/// # What crossing this height changes, and what it does not
///
/// The nonce appears nowhere in the R1CS and nowhere in HistoryStep
/// (`block_slots.rs`), so this fork costs **zero relation rows, zero pack, zero
/// network identity**. What it does change: header verification goes from
/// **21.8 µs to 1.92 ms, a factor of 88** [MEASURED 2026-09-23, one idle EPYC 7742
/// core — the *unit cost* of a single digest; `pow::pow_digest` is the table of
/// record and names the three regimes]. That is the number to know before announcing
/// a height. Resyncing 500 000 blocks goes from 11 s to 16 minutes on one thread; a
/// 2 GB seed VPS that boots in 105 s today will not, unless the verification is
/// threaded first.
///
/// It also invalidates every existing miner and pool. They are not warned by a
/// failure; they are warned by us, before the height, or they mine a chain nobody
/// else accepts.
///
/// # Arming (operator decision, never a routine edit)
///
/// `wire_limits::tests::arming_v1_4_takes_two_deliberate_edits` fails the moment
/// this value disagrees with the declaration beside it, so arming is visible in CI
/// and cannot happen as a side effect of an unrelated edit.
///
/// **The public network is NOT armed and will not be until the test chain has
/// crossed and been watched.** The two profiles are declared separately, exactly
/// like [`V1_3_ACTIVATION_HEIGHT`], so that arming one can never arm the other.
#[cfg(not(feature = "testnet"))]
pub const V1_4_ACTIVATION_HEIGHT: Option<u64> = Some(24846);

/// **Disarmed on 2026-09-26, for the rehearsal from a clean start.** It had been
/// armed at 4650 on the test chain on 2026-09-23, on a chain that was reset that
/// day at height 7477 and whose genesis no longer exists in any binary.
///
/// The pre-fork chain of the final rehearsal must be *exactly* the binary the
/// public network runs, in its test profile — and the public network is dormant.
/// A test chain that started already armed would rehearse nothing: the height
/// would be behind the tip from the first block, and the crossing — which is the
/// event being rehearsed — would never be observable.
///
/// Arming it again is the rehearsal itself: it is decided against the tip of the
/// day, with the operator, and it moves this constant, the declaration beside it
/// in `wire_limits`, and [`V1_4_ANCHOR_TARGET`] in one commit. Three edits,
/// three guards.
#[cfg(feature = "testnet")]
pub const V1_4_ACTIVATION_HEIGHT: Option<u64> = Some(6);

/// Whether one candidate block height is governed by the v1.4 proof-of-work.
#[inline]
pub const fn v1_4_active(height: u64) -> bool {
    v1_4_active_with(height, V1_4_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_4_active`] with the activation height injected.
#[inline]
pub(crate) const fn v1_4_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// First block height governed by the v1.5 consensus rules.
///
/// **`None` keeps every v1.5 rule dormant**; the public profile carries 38 400.
/// The test profile carries a provisional height (below); a
/// binary validates, proves and pays byte for byte what v1.4.3 does until it,
/// and for ever when this constant is `None`.
///
/// # What it switches today
///
/// * The development-allocation schedule
///   (`development_allocation::development_allocation_with`). Decided with the
///   operator on 2026-09-30: the allocation keeps lasting two years of *target
///   time* when blocks go from 90 to 180 seconds. Payouts fall every 960 blocks
///   up to and including this height, every 480 blocks after it, and the window
///   ends on the 730th payout, at `J + (730 − J/960) × 480`.
/// * The block interval ([`block_time_at`], 90 → 180 s) and everything that
///   reads it: the ASERT ideal elapsed time (`difficulty::DifficultySchedule`),
///   the ASERT anchor, floored at this height, the target of this height itself
///   (derived: half the 90-second ASERT target), and the miner's proof-time budget. The halflife
///   stays 540 s in seconds ([`HALFLIFE_V1_5`]).
///
/// The rest of v1.5 — the m = 25 packs, the client slot — joins this clock in
/// M3, and none of it may open a clock of its own.
///
/// # Constraints
///
/// A multiple of 960, no later than block 700 800: a height between two
/// 90-second payouts would split a target-time day between two rules. Checked
/// at compile time beside the schedule it feeds, in `development_allocation.rs`.
///
/// # Why this is its own clock
///
/// v1.4 is armed and past on both profiles. Hanging these rules off
/// [`V1_4_ACTIVATION_HEIGHT`] would move payouts the chain has already made.
/// Four clocks are four forks, and this is the fourth.
///
/// # Arming (operator decision, never a routine edit)
///
/// `wire_limits::tests::arming_v1_5_takes_two_deliberate_edits` fails the moment
/// this value disagrees with the declaration beside it. The payout schedule is
/// also in the proof relation, so the release that arms this height carries the
/// v1.5 pack generated for **this** profile: a pack built under the wrong one
/// fails on the first payout block after the height, not before.
#[cfg(not(feature = "testnet"))]
pub const V1_5_ACTIVATION_HEIGHT: Option<u64> = Some(38400);

/// Armed on the test chain at **9600 = 10 x 960**, a PROVISIONAL height chosen
/// on 2026-10-03 against a tip of about 5 900 (90 s per block): it leaves some
/// 3 700 blocks, about four days, for the release build, the v1.5 pack, the
/// seeds and a 24-48 hour notice. It is moved (`arm.sh --clock v1.5 --postpone`,
/// later only) or confirmed with the operator the day the test chain is told.
/// Declared per profile, like [`V1_4_ACTIVATION_HEIGHT`], so that arming one
/// can never arm the other.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
pub const V1_5_ACTIVATION_HEIGHT: Option<u64> = Some(960);

/// **Private builds only** (cargo feature `rehearsal-v1-6`): the
/// test profile with v1.5 at 36, so that a private chain
/// on a loopback-only network crosses v1.5 and then v1.6 in a few hours.
/// Never a release build, never a public network. The development schedule
/// accepts it under the same feature only.
#[cfg(feature = "rehearsal-v1-6")]
pub const V1_5_ACTIVATION_HEIGHT: Option<u64> = Some(REHEARSAL_V1_5_ACTIVATION);

/// The v1.5 height of a private build (`rehearsal-v1-6`).
pub const REHEARSAL_V1_5_ACTIVATION: u64 = 36;

/// The v1.6 height of a private build (`rehearsal-v1-6`): above
/// the private v1.5 height, on a 32-block transaction epoch boundary (v1.6
/// moves neither the ASERT clock nor the payout cadence; the first payout
/// after the private v1.5 height is at 480, the relation's cadence: T7.7). The v1.6
/// pack does not depend on it (the relation is rooted at a height given at
/// startup).
pub const REHEARSAL_V1_6_ACTIVATION: u64 = 64;

/// Whether one candidate block height is governed by the v1.5 rules.
#[inline]
pub const fn v1_5_active(height: u64) -> bool {
    v1_5_active_with(height, V1_5_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_5_active`] with the activation height injected.
#[inline]
pub(crate) const fn v1_5_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// First block height governed by the v1.6 relation: the client slot carries
/// a recursive batch of client proofs instead of one bare client proof.
///
/// **Armed on both profiles**: the public network's height below
/// (`arm.sh --clock v1.6 --profile mainnet`), the test chain's after it. A
/// release carries the v1.6 pack generated for its profile. A node refuses to
/// start when this clock is armed and its build carries no v1.6 pack, rather
/// than stopping with every other node at the same block
/// (`jetsam_node::embedded_history_step_pack`).
///
/// # What it will switch
///
/// The HistoryStep relation: the client arm becomes the batch arm. And the
/// difficulty rule for every child above it
/// (`difficulty::DifficultySchedule::v1_6_rule_at`,
/// [`HALFLIFE_V1_6`]); the block at the height
/// keeps the v1.5 rule's target, the anchor is floored there
/// (`difficulty::DifficultySchedule`). It does not move the block interval
/// or the development schedule, which stay on the v1.5 clock.
///
/// # Constraints
///
/// Armed only after v1.5 ([`V1_5_ACTIVATION_HEIGHT`] armed, and strictly
/// below it), on a multiple of 960: that is a multiple of the 480-block
/// payout cadence after v1.5 (the v1.5 height is itself a multiple of 960),
/// of the 32-block transaction epoch and of the 6-block ASERT epoch, so the
/// new relation never starts inside any of them. Checked at compile time by
/// [`v1_6_schedule_is_valid`].
///
/// # Arming (operator decision, never a routine edit)
///
/// `wire_limits::tests::arming_v1_6_takes_two_deliberate_edits` fails the moment
/// this value disagrees with the declaration beside it.
#[cfg(not(feature = "testnet"))]
pub const V1_6_ACTIVATION_HEIGHT: Option<u64> = Some(46080);

/// The test chain's v1.6 height: 4 800 = 5 × 960, decided
/// with the operator against the tip of the day. First armed at 6 720, then
/// moved earlier on a test chain whose every node the operator runs
/// (`arm.sh --clock v1.6 --advance`, at least 300 blocks above the tip and
/// every node redeployed before it). Otherwise moved later only
/// (`arm.sh --clock v1.6 --postpone`); the public network is never moved
/// earlier. A release of this profile carries the v1.6 test pack.
/// Declared per profile, like [`V1_5_ACTIVATION_HEIGHT`], so that arming one
/// can never arm the other.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
pub const V1_6_ACTIVATION_HEIGHT: Option<u64> = Some(4800);

/// **Private builds only** (`rehearsal-v1-6`): v1.6 armed at
/// [`REHEARSAL_V1_6_ACTIVATION`]. The public network's constant above is not
/// affected by it.
#[cfg(feature = "rehearsal-v1-6")]
pub const V1_6_ACTIVATION_HEIGHT: Option<u64> = Some(REHEARSAL_V1_6_ACTIVATION);

/// Whether one candidate block height is governed by the v1.6 relation.
#[inline]
pub const fn v1_6_active(height: u64) -> bool {
    v1_6_active_with(height, V1_6_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_6_active`] with the activation height injected.
#[inline]
pub(crate) const fn v1_6_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// Whether a v1.6 height may sit beside a v1.5 height: dormant, or armed
/// strictly after an armed v1.5, on a multiple of 960.
pub const fn v1_6_schedule_is_valid(
    v1_5_activation: Option<u64>,
    v1_6_activation: Option<u64>,
) -> bool {
    match (v1_5_activation, v1_6_activation) {
        (_, None) => true,
        (Some(v1_5), Some(v1_6)) => v1_6 > v1_5 && v1_6.is_multiple_of(960),
        (None, Some(_)) => false,
    }
}

#[cfg(not(feature = "rehearsal-v1-6"))]
const _: () = assert!(
    v1_6_schedule_is_valid(V1_5_ACTIVATION_HEIGHT, V1_6_ACTIVATION_HEIGHT),
    "V1_6_ACTIVATION_HEIGHT must be None, or a multiple of 960 strictly above an armed V1_5_ACTIVATION_HEIGHT"
);

#[cfg(feature = "rehearsal-v1-6")]
const _: () = assert!(
    REHEARSAL_V1_6_ACTIVATION > REHEARSAL_V1_5_ACTIVATION
        && REHEARSAL_V1_6_ACTIVATION.is_multiple_of(TX_EPOCH_BLOCKS),
    "the rehearsal v1.6 height sits above the rehearsal v1.5 height, on an epoch boundary"
);

/// First block height governed by the v1.7 rules: every block carries the
/// destination section (0xC2), even empty, after its client-object section;
/// below it a block carries none.
///
/// **`None` keeps every v1.7 rule dormant**: a binary validates, relays and
/// announces byte for byte what v1.6.0 does until it, and for ever while this
/// constant is `None` (the public network today). Armed, a block below it is
/// still judged by the v1.6.1 rules (the test chain, below 8 160).
///
/// # What it switches
///
/// The block wire (the 0xC2 section, outside [`crate::consensus::wire_limits::MAX_BLOCK_BYTES`],
/// under its own budget `wire_limits::MAX_DESTINATION_SECTION_BYTES`) and the
/// rules that read it. It moves neither the header, the proof relation, the
/// difficulty rule, the block interval nor the development schedule.
///
/// # Constraints
///
/// Armed only after v1.6 ([`V1_6_ACTIVATION_HEIGHT`] armed, and strictly
/// below it), on a multiple of [`V1_7_ACTIVATION_ALIGNMENT`]: 960 on the
/// public network, 32 on the test chain (D78). Checked at compile time by
/// [`v1_7_schedule_is_valid_on`].
///
/// # Arming (operator decision, never a routine edit)
///
/// `wire_limits::tests::arming_v1_7_takes_two_deliberate_edits` fails the moment
/// this value disagrees with the declaration beside it.
///
/// The public network's: 61 440 = 64 × 960, decided with the operator on
/// 25 November 2026 and confirmed on 26 November 2026 (tip 59 509, ≈ 180 s a
/// block: ≈ 30 November 2026, 22:10-23:00 UTC).
#[cfg(not(feature = "testnet"))]
pub const V1_7_ACTIVATION_HEIGHT: Option<u64> = Some(61_440);

/// The test chain's v1.7 height: 8 160 = 255 × 32, decided with the operator
/// against the tip of the day (D78, 8 November 2026, tip ≈ 8 095), brought
/// forward from 8 640 (D75): the test chain has a single miner, its operator,
/// and every node it runs is redeployed before it. On a 32-block transaction
/// epoch ([`V1_7_ACTIVATION_ALIGNMENT`]) and on the guardians' 480-block
/// reward period (17 × 480). A release of this profile needs no v1.7 pack
/// (v1.7 is not a HistoryStep generation). Declared per profile, like
/// [`V1_6_ACTIVATION_HEIGHT`], so that arming one can never arm the other.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_ACTIVATION_HEIGHT: Option<u64> = Some(8160);

/// **Private builds only** (`rehearsal-v1-7`): v1.7 armed at
/// [`REHEARSAL_V1_7_ACTIVATION`], above the private v1.6 height. The public
/// network's constant above is not affected by it.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_ACTIVATION_HEIGHT: Option<u64> = Some(REHEARSAL_V1_7_ACTIVATION);

/// The v1.7 height of a private build (`rehearsal-v1-7`): above the private
/// v1.6 height, on a 32-block transaction epoch boundary.
pub const REHEARSAL_V1_7_ACTIVATION: u64 = 96;

/// v1.7, the return over Base (D94, D101, D107, SPEC retour Base): from this
/// height on, the vault's releases are proven on Base (V7 reads a dispute game
/// Base holds valid under a finalized L1 root, its output root, then the
/// bridge under the Base state root), a block carrying a Base game proof
/// carries no committee update, and the advance (`JTMADV01`) and its claim's
/// transfer (`JTMADT01`) are rules.
///
/// **`None` on the public network and the private rehearsal builds**, armed
/// on the test chain (update n°2): the operator chooses it at deployment. While it
/// is `None` a node judges every block exactly as a node without this code
/// (the Base objects do not even decode). Armed, it sits strictly above an
/// armed [`V1_7_ACTIVATION_HEIGHT`] ([`base_return_schedule_is_valid`]).
/// Declared per profile, like [`V1_7_ACTIVATION_HEIGHT`], so that arming the
/// test chain's can never arm another's.
///
/// The public network's: 62 880 = J + 1 440, the bridge's opening (D44).
#[cfg(not(feature = "testnet"))]
pub const V1_7_BASE_RETURN_HEIGHT: Option<u64> = Some(62_880);
/// The test chain's: the only one an operator arms (update n°2 of the test
/// chain, `FAST_ARMING.txt`): 8982.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_BASE_RETURN_HEIGHT: Option<u64> = Some(8_982);
/// The private rehearsal's: dormant.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_BASE_RETURN_HEIGHT: Option<u64> = None;

/// v1.7.2 (decided with the operator on 10 December 2026, « B TOUT dans
/// v1.7.2 »): from this height on, the slow return reads Base's registry
/// anchor ([`BaseParams::anchored`](crate::consensus::destination::base_read::BaseParams))
/// instead of a pinned list of game implementations.
///
/// **`None` on every profile until the operator chooses it**, announced well
/// before (a hardfork). While it is `None` a node judges every block exactly
/// as v1.7.1. Armed, it sits strictly above [`V1_7_BASE_RETURN_HEIGHT`]
/// (checked at compile time in `base_read`).
#[cfg(not(feature = "testnet"))]
pub const V1_7_2_ACTIVATION_HEIGHT: Option<u64> = Some(67_680);
/// The test chain's: chosen at its deployment.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_2_ACTIVATION_HEIGHT: Option<u64> = None;
/// The private rehearsal's: dormant.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_2_ACTIVATION_HEIGHT: Option<u64> = None;

/// v1.7.2 anti-fork marker (decided 06/12/2026): from
/// [`V1_7_2_ACTIVATION_HEIGHT`] on, the miner output of every coinbase claims
/// exactly its ceiling minus this many μJTM. A node of an older release
/// claims the full ceiling, so its blocks are refused by up-to-date nodes and
/// its heavier chain can no longer erase theirs. The header is untouched.
pub const V1_7_2_COINBASE_TAG_MICRO: u64 = 172;

const V1_7_2_COINBASE_TAG_ENTRY: [(u64, u64); 1] = [(
    match V1_7_2_ACTIVATION_HEIGHT {
        Some(height) => height,
        None => u64::MAX,
    },
    V1_7_2_COINBASE_TAG_MICRO,
)];

/// v1.7.4 (the bridge that depends only on us, N1): from this height R on, the
/// return over Base reads the public network's second bridge (the first entry
/// of `destination::state::BASE_RETURN_BRIDGE_ROTATIONS`, at
/// [`V1_7_BRIDGE2_HEIGHT`] = R), every coinbase carries the tag
/// [`V1_7_4_COINBASE_TAG_MICRO`], and a peer below 1.7.4 is refused (the
/// operator's permanent rule, 14/12: a hardfork blocks the nodes not up to
/// date). **73 920 is a WORKING value**: the date is decided after full green
/// (operator, 15/12), announced well before.
#[cfg(not(feature = "testnet"))]
pub const V1_7_4_ACTIVATION_HEIGHT: Option<u64> = Some(73_920);
/// The test chain's and the private rehearsal's: dormant.
#[cfg(feature = "testnet")]
pub const V1_7_4_ACTIVATION_HEIGHT: Option<u64> = None;

/// v1.7.4's coinbase tag (as [`V1_7_2_COINBASE_TAG_MICRO`]): from
/// [`V1_7_4_ACTIVATION_HEIGHT`] on, the miner output claims its ceiling minus
/// this many μJTM; a 1.7.3 or older node's blocks are refused there.
pub const V1_7_4_COINBASE_TAG_MICRO: u64 = 174;

const V1_7_2_AND_V1_7_4_COINBASE_TAG_ENTRIES: [(u64, u64); 2] = [
    V1_7_2_COINBASE_TAG_ENTRY[0],
    (
        match V1_7_4_ACTIVATION_HEIGHT {
            Some(height) => height,
            None => u64::MAX,
        },
        V1_7_4_COINBASE_TAG_MICRO,
    ),
];

/// The coinbase version tags of this binary, `(from height, tag μJTM)`, in
/// strictly increasing height. The last entry at or below a block's height
/// is in force ([`crate::consensus::emission::coinbase_version_tag_at`]); a
/// later release appends its own tag at its own height, which retires the
/// older binaries from that height on. Empty while v1.7.2 is dormant; v1.7.4
/// is armed only above an armed v1.7.2.
pub const COINBASE_VERSION_TAGS: &[(u64, u64)] = match (V1_7_2_ACTIVATION_HEIGHT, V1_7_4_ACTIVATION_HEIGHT) {
    (Some(_), Some(_)) => &V1_7_2_AND_V1_7_4_COINBASE_TAG_ENTRIES,
    (Some(_), None) => &V1_7_2_COINBASE_TAG_ENTRY,
    (None, None) => &[],
    (None, Some(_)) => panic!("V1_7_4_ACTIVATION_HEIGHT is armed only above an armed V1_7_2_ACTIVATION_HEIGHT"),
};

const _: () = {
    let mut index = 1;
    while index < COINBASE_VERSION_TAGS.len() {
        assert!(
            COINBASE_VERSION_TAGS[index - 1].0 < COINBASE_VERSION_TAGS[index].0,
            "coinbase version tags must be in strictly increasing height"
        );
        index += 1;
    }
};

/// FIXRC (AUDIT-FINAL2 ET-1, ET-2, 13 November 2026): from this height on,
/// the advance of the return over Base takes its second format — its marker
/// `JTMADV03` commits with 128 bits (`JTMADV02`, 64 bits, is refused: a
/// snapshot could open it with another burn), a block makes at most 4
/// advances, and an advance not consumed 14 400 blocks after it was made
/// (one made before this height: after this height) is consumed, lost by its
/// author (else junk advances make every snapshot unservable for ever).
/// Below it every block is judged exactly as by a node without the fix
/// (`4efe6c7`), and every state keeps its bytes.
///
/// **`None` on the public network and the private rehearsal** (their return
/// over Base is dormant; arming it needs this height too, at or below it:
/// [`return_fix_schedule_is_valid`]). On the test chain: a height the
/// operator chooses at deployment, above the tip of the day by at least two
/// days of blocks, every node redeployed before it (proposed 11 520: tip
/// 10 351 on 13/11 ≈ 17:30 UTC, ≈ 290 to 480 blocks a day). **Easy to move:
/// this constant only.**
///
/// FIXEXT I-3 / F-6: on the public network the return-over-Base height
/// itself (its return starts fixed: no `JTMADV02` advance, no burst of
/// expiries at `fix + lifetime`), never apart from it.
#[cfg(not(feature = "testnet"))]
pub const V1_7_RETURN_FIX_HEIGHT: Option<u64> = V1_7_BASE_RETURN_HEIGHT;
/// The test chain's (proposed; the operator fixes it at deployment).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_RETURN_FIX_HEIGHT: Option<u64> = Some(11_520);
/// The private rehearsal's: dormant.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_RETURN_FIX_HEIGHT: Option<u64> = None;

/// Whether a fix height may sit beside a return-over-Base height: both
/// dormant, or both armed with the fix at or above the return.
pub const fn return_fix_schedule_is_valid(
    base_return_activation: Option<u64>,
    fix_activation: Option<u64>,
) -> bool {
    match (base_return_activation, fix_activation) {
        (None, None) => true,
        (Some(base_return), Some(fix)) => fix >= base_return,
        _ => false,
    }
}

const _: () = assert!(
    return_fix_schedule_is_valid(V1_7_BASE_RETURN_HEIGHT, V1_7_RETURN_FIX_HEIGHT),
    "V1_7_RETURN_FIX_HEIGHT must be None with a dormant V1_7_BASE_RETURN_HEIGHT, else armed at or above it"
);

#[cfg(not(feature = "testnet"))]
const _: () = assert!(
    matches!(
        (V1_7_BASE_RETURN_HEIGHT, V1_7_RETURN_FIX_HEIGHT),
        (None, None)
    ) || matches!(
        (V1_7_BASE_RETURN_HEIGHT, V1_7_RETURN_FIX_HEIGHT),
        (Some(h), Some(f)) if h == f
    ),
    "FIXEXT I-3: on the public network V1_7_RETURN_FIX_HEIGHT is V1_7_BASE_RETURN_HEIGHT"
);

/// FIXEXT (external audit of the chain, E-1): from this height on, a block
/// that reads Base (a release, a fast release, a contradiction) reads it under
/// an L1 block at most [`BASE_READ_MAX_AGE_SECONDS`] older than its own
/// timestamp — `isGameClaimValid` judged (about) at present, as Base's portal
/// judges it when a withdrawal is finalized, so that a blacklist, a
/// retirement or a pause of Base's guardian binds the return within that age
/// instead of the ≈ 54 h two known committees span. Below it every block is
/// judged exactly as before.
///
/// **On the public network: the return-over-Base height itself** (its return
/// is dormant: these rules are part of it from its first block, no height of
/// their own: [`fixext_schedule_is_valid`] holds them equal). **On the test
/// chain: 13 500** (BRIDGE3, 19/11), a height the operator chose above the tip
/// of the day, every node redeployed before it (a node without it accepts a
/// stale read the others refuse: a hard fork of the test chain at that
/// height), below its third bridge's height (13 600). **Easy to move: this
/// constant only.**
#[cfg(not(feature = "testnet"))]
pub const V1_7_FIXEXT_HEIGHT: Option<u64> = V1_7_BASE_RETURN_HEIGHT;
/// The test chain's (BRIDGE3: chosen, 13 500).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_FIXEXT_HEIGHT: Option<u64> = Some(13_500);
/// The private rehearsal's: dormant (its return is).
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_FIXEXT_HEIGHT: Option<u64> = None;

/// FIXEXT E-1: the oldest L1 block (by its execution timestamp) a block may
/// read Base under, behind its own timestamp: 6 h. Well above the relayer's
/// own rebuild of a pending intent (2 h, `jetsam_guardian::slow_release`) and
/// the L1's finality lag (≈ 13-19 min); far below the two committees' span.
pub const BASE_READ_MAX_AGE_SECONDS: u64 = 6 * 3_600;

/// Whether a FIXEXT height may sit beside a return-over-Base height: on the
/// public network equal to it (the rules come with the return); elsewhere
/// dormant, or at or above an armed return.
pub const fn fixext_schedule_is_valid(
    base_return_activation: Option<u64>,
    fixext: Option<u64>,
    public: bool,
) -> bool {
    match (base_return_activation, fixext) {
        (None, None) => true,
        (Some(base_return), Some(h)) => {
            if public {
                h == base_return
            } else {
                h >= base_return
            }
        }
        (Some(_), None) => !public,
        (None, Some(_)) => false,
    }
}

const _: () = assert!(
    fixext_schedule_is_valid(
        V1_7_BASE_RETURN_HEIGHT,
        V1_7_FIXEXT_HEIGHT,
        cfg!(not(feature = "testnet"))
    ),
    "V1_7_FIXEXT_HEIGHT must equal V1_7_BASE_RETURN_HEIGHT on the public network, else be None or at or above it"
);

/// BRIDGE2 (D208, 14 November 2026): from this height on, the return over
/// Base reads the test chain's second bridge (`v3-mn5-bridge2`, MN-5 without
/// a dead end) instead of TN1's, abandoned: the bridge table of
/// `destination::state` (`BASE_RETURN_BRIDGE_ROTATIONS`). Below it every
/// block is judged exactly as before (the same bridge, the same pins), so the
/// history replays; from it on, no release, fast release or contradiction is
/// judged under the abandoned bridge, and a fast release that bridge paid is
/// never contradicted under the new one (its record expires at its horizon).
///
/// **The public network: R = [`V1_7_4_ACTIVATION_HEIGHT`]** (v1.7.4: its
/// second bridge, which snapshots the first). **`None` on the private
/// rehearsal.** On the test chain: a height the operator
/// chooses, every node and every robot redeployed before it (first proposed
/// 12 480, passed on 18/11 without a switch; now 13 440 = 14 × 960: tip
/// 12 623 on 18/11 ≈ 10:20 UTC, ≈ 3 min a block, ≈ 20/11 03:30 UTC).
/// **Easy to move: this constant and the bridge it reads** (the new bridge's
/// genesis window ends at it: `depositsFromHeight` of its deployment, a
/// constructor argument, hence its address).
#[cfg(not(feature = "testnet"))]
pub const V1_7_BRIDGE2_HEIGHT: Option<u64> = V1_7_4_ACTIVATION_HEIGHT;
/// The test chain's (proposed; the operator fixes it at deployment).
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_BRIDGE2_HEIGHT: Option<u64> = Some(13_440);
/// The private rehearsal's: dormant.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_BRIDGE2_HEIGHT: Option<u64> = None;

/// Whether a second-bridge height may sit beside a return-over-Base height:
/// dormant, or strictly above an armed return (the first bridge is read at
/// least one block).
pub const fn bridge2_schedule_is_valid(base_return_activation: Option<u64>, bridge2: Option<u64>) -> bool {
    match (base_return_activation, bridge2) {
        (_, None) => true,
        (Some(base_return), Some(h)) => h > base_return,
        (None, Some(_)) => false,
    }
}

const _: () = assert!(
    bridge2_schedule_is_valid(V1_7_BASE_RETURN_HEIGHT, V1_7_BRIDGE2_HEIGHT),
    "V1_7_BRIDGE2_HEIGHT must be None, or strictly above an armed V1_7_BASE_RETURN_HEIGHT"
);

/// BRIDGE3 (19/11): from this height on, the return over Base reads the test
/// chain's third bridge (`v3-fixext` 9aac4fc: the external audit's fixes, no
/// outstanding ceiling C-6) instead of the second one (BRIDGE2B), abandoned:
/// the second entry of the bridge table of `destination::state`
/// (`BASE_RETURN_BRIDGE_ROTATIONS`), with V8 lifted from it on. Below it every
/// block is judged exactly as before.
///
/// **`None` on the public network and the private rehearsal.** On the test
/// chain: 13 600, the new bridge's `depositsFromHeight` (its genesis window
/// [13 200 ; 13 600] ends at it: a constructor argument, hence its address),
/// every node and every robot redeployed before it.
#[cfg(not(feature = "testnet"))]
pub const V1_7_BRIDGE3_HEIGHT: Option<u64> = None;
/// The test chain's.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_BRIDGE3_HEIGHT: Option<u64> = Some(13_600);
/// The private rehearsal's: dormant.
#[cfg(feature = "rehearsal-v1-7")]
pub const V1_7_BRIDGE3_HEIGHT: Option<u64> = None;

/// Whether a third-bridge height may sit beside the second-bridge height:
/// dormant, or strictly above an armed second bridge (the second bridge is
/// read at least one block).
pub const fn bridge3_schedule_is_valid(bridge2: Option<u64>, bridge3: Option<u64>) -> bool {
    match (bridge2, bridge3) {
        (_, None) => true,
        (Some(h2), Some(h3)) => h3 > h2,
        (None, Some(_)) => false,
    }
}

const _: () = assert!(
    bridge3_schedule_is_valid(V1_7_BRIDGE2_HEIGHT, V1_7_BRIDGE3_HEIGHT),
    "V1_7_BRIDGE3_HEIGHT must be None, or strictly above an armed V1_7_BRIDGE2_HEIGHT"
);

/// Whether the return over Base governs the block at `height`.
#[inline]
pub const fn v1_7_base_return_active(height: u64) -> bool {
    v1_7_base_return_active_with(height, V1_7_BASE_RETURN_HEIGHT)
}

/// Testable twin of [`v1_7_base_return_active`].
#[inline]
pub const fn v1_7_base_return_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// Whether a return-over-Base height may sit beside a v1.7 height: dormant,
/// or strictly above an armed v1.7 height.
pub const fn base_return_schedule_is_valid(
    v1_7_activation: Option<u64>,
    base_return_activation: Option<u64>,
) -> bool {
    match (v1_7_activation, base_return_activation) {
        (_, None) => true,
        (Some(v1_7), Some(base_return)) => base_return > v1_7,
        (None, Some(_)) => false,
    }
}

const _: () = assert!(
    base_return_schedule_is_valid(V1_7_ACTIVATION_HEIGHT, V1_7_BASE_RETURN_HEIGHT),
    "V1_7_BASE_RETURN_HEIGHT must be None, or strictly above an armed V1_7_ACTIVATION_HEIGHT"
);

/// v1.7, D123 (10 November 2026): the bridge's caps are the operator's bond,
/// 50 000 JTM — a deposit (`MAX_DEPOSIT`, V4-c), the release window (V6) and
/// the vault (V8), as the contract's C-4, C-5, C-6, B-2, A-13 and A-14. The
/// public network and the private rehearsal have them from their v1.7 height
/// on: no height of their own.
///
/// The test chain ran v1.7 from 8 160 under the caps of before (1 000 JTM a
/// deposit, 2 500 a release window, 10 000 in the vault,
/// `vault::TESTNET_LEGACY_VAULT_CAPS`): there D123's caps are a **hard fork at
/// this height** — a block at or above it is judged under D123's caps, a block
/// below it under the old ones (more is valid from it on: a node without this
/// height refuses those blocks).
///
/// **`None` until the operator chooses it at deployment**: while it is `None`
/// a test node judges every block exactly as before. Its value is
/// `jetsam_vault_rule::TESTNET_CAPS_HEIGHT` (the test chain's proof program
/// reads that one too); `tests::the_test_chain_caps_height_is_not_chosen` pins
/// it, the second deliberate edit of an arming. Armed, it sits strictly above
/// the test chain's v1.7 height ([`testnet_caps_schedule_is_valid`]) and every
/// node of the test chain, its relayer, its robot and the test bridge's
/// programs are rebuilt with it.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
pub const V1_7_TESTNET_CAPS_HEIGHT: Option<u64> = jetsam_vault_rule::TESTNET_CAPS_HEIGHT;

/// Whether a caps height may sit beside a v1.7 height: dormant, or strictly
/// above an armed v1.7 height.
pub const fn testnet_caps_schedule_is_valid(v1_7_activation: Option<u64>, caps: Option<u64>) -> bool {
    match (v1_7_activation, caps) {
        (_, None) => true,
        (Some(v1_7), Some(caps)) => caps > v1_7,
        (None, Some(_)) => false,
    }
}

#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
const _: () = assert!(
    testnet_caps_schedule_is_valid(V1_7_ACTIVATION_HEIGHT, V1_7_TESTNET_CAPS_HEIGHT),
    "V1_7_TESTNET_CAPS_HEIGHT must be None, or strictly above V1_7_ACTIVATION_HEIGHT"
);

/// Whether one candidate block height is governed by the v1.7 rules.
#[inline]
pub const fn v1_7_active(height: u64) -> bool {
    v1_7_active_with(height, V1_7_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_7_active`] with the activation height injected.
///
/// Public so that the transport caps of another crate can be tested across
/// the boundary while the real schedule stays dormant; it grants nothing: what
/// a node accepts is decided by [`V1_7_ACTIVATION_HEIGHT`].
#[inline]
pub const fn v1_7_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// Whether a v1.7 height may sit beside a v1.6 height: dormant, or armed
/// strictly after an armed v1.6, on a multiple of 960 (the public network's
/// rule).
pub const fn v1_7_schedule_is_valid(
    v1_6_activation: Option<u64>,
    v1_7_activation: Option<u64>,
) -> bool {
    v1_7_schedule_is_valid_on(v1_6_activation, v1_7_activation, 960)
}

/// [`v1_7_schedule_is_valid`] with the alignment injected: dormant, or armed
/// strictly after an armed v1.6, on a multiple of `alignment`.
pub const fn v1_7_schedule_is_valid_on(
    v1_6_activation: Option<u64>,
    v1_7_activation: Option<u64>,
    alignment: u64,
) -> bool {
    match (v1_6_activation, v1_7_activation) {
        (_, None) => true,
        (Some(v1_6), Some(v1_7)) => {
            alignment > 0 && v1_7 > v1_6 && v1_7.is_multiple_of(alignment)
        }
        (None, Some(_)) => false,
    }
}

/// The multiple a v1.7 height of this profile must sit on: 960 on the public
/// network.
#[cfg(not(feature = "testnet"))]
pub const V1_7_ACTIVATION_ALIGNMENT: u64 = 960;

/// The multiple a v1.7 height of the test chain must sit on: a 32-block
/// transaction epoch, as the rehearsal's (D78).
#[cfg(feature = "testnet")]
pub const V1_7_ACTIVATION_ALIGNMENT: u64 = TX_EPOCH_BLOCKS;

#[cfg(not(feature = "rehearsal-v1-7"))]
const _: () = assert!(
    v1_7_schedule_is_valid_on(
        V1_6_ACTIVATION_HEIGHT,
        V1_7_ACTIVATION_HEIGHT,
        V1_7_ACTIVATION_ALIGNMENT
    ),
    "V1_7_ACTIVATION_HEIGHT must be None, or a multiple of V1_7_ACTIVATION_ALIGNMENT strictly above an armed V1_6_ACTIVATION_HEIGHT"
);

#[cfg(feature = "rehearsal-v1-7")]
const _: () = assert!(
    REHEARSAL_V1_7_ACTIVATION > REHEARSAL_V1_6_ACTIVATION
        && REHEARSAL_V1_7_ACTIVATION.is_multiple_of(TX_EPOCH_BLOCKS),
    "the rehearsal v1.7 height sits above the rehearsal v1.6 height, on an epoch boundary"
);

/// The ASERT anchor target the first post-v1.4 block carries, verbatim.
///
/// # Why a constant is needed at all
///
/// ASERT anchors a block's target on its **parent's** timestamp
/// (`difficulty.rs`, `header.rs`), not on wall-clock. A block that never arrives
/// therefore never makes the target easier: the miners keep hammering the same
/// value. ASERT absorbs a loss of hashrate; it does not absorb a stall.
///
/// The new digest costs 1.85 ms [MEASURED 2026-09-23, one idle EPYC 7742 core, unit
/// cost] where the old one costs about 90 µs **on the release the network runs
/// today**, whose sponge has no PCLMULQDQ kernel — not the 21.4 µs the release that
/// carries this fork measures. Carrying the pre-fork target across the boundary
/// would make the first post-fork block take roughly twenty times longer — half an
/// hour instead of ninety seconds, on a chain whose whole point that day is to be
/// watched.
///
/// # Why it is set on the easy side, deliberately
///
/// The unknown is not our hashrate, it is everyone else's on an algorithm nobody
/// has run. The two errors do not cost the same:
///
/// * too **hard** — the chain stops, and it does not restart without a new binary;
/// * too **easy** — a burst of fast blocks, and ASERT tightens by about 10 % per
///   block at a 540 s halflife, reaching equilibrium in roughly thirty blocks.
///
/// So this is chosen as the measured equilibrium target made **eight times
/// easier**: three halflives of tightening if we judged right, and enough margin to
/// absorb a third-party kernel two to four times faster than ours without stopping
/// the chain.
///
/// # It also sizes a reorg window — weigh this before carving the value
///
/// For [`CONSENSUS_FINALITY_DEPTH`] blocks after the crossing, the heights *below*
/// the activation are still mineable under the sponge, by exactly the hardware the
/// fork removes. Fork choice is cumulative work (`fork_choice.rs`) and work is
/// `2^256 / target`, a number with no unit: a post-fork block and a pre-fork block
/// are compared as integers although one cost a walk and the other a sponge.
///
/// An adversary replacing the `d` blocks below the activation with minimal
/// timestamps makes ASERT tighten each of *its own* blocks by about
/// `2^(BLOCK_TIME/540) = 1.12`, so its branch weighs `Phi(d) = sum(2^(i/6), i < d)`
/// where the honest one weighs `d` — a surplus of 0.12 blocks at `d = 2`, 4.4 at
/// `d = 8`. The honest chain cannot answer that with post-fork work: on the test
/// chain the anchor was 2^9.73 (about 850x) easier than the last pre-fork target
/// (block 4649 carried 2^228.3, block 4650 carried GENESIS_TARGET = 2^238), so a
/// post-fork block weighed 1/850 of a pre-fork one and it would take ~105 of them
/// to answer a 0.12-block surplus. What closes the window is the depth limit
/// alone: a reorg
/// is refused once `d + n > CONSENSUS_FINALITY_DEPTH`, i.e. after `9 - d`
/// post-fork blocks.
///
/// That leaves the anchor as the only lever the fork itself has here, and it points
/// the opposite way from "set it harder to be safe". Writing `E` for how many times
/// **faster** the anchor makes the first post-fork blocks than the pre-fork ones,
/// the attack needs
///
/// ```text
/// H_adversary / H_pre-fork-network  >  E · Phi(d) / (9 - d)
/// ```
///
/// which is smallest at `d = 2`, where it is `0.30 · E`. The window is shut — the
/// attack costs more than the entire pre-fork network — from about `E = 3.3`, and
/// the eightfold margin above lands at `2.4x`. That is the second reason for it.
///
/// **`E` is not the target ratio, and the test chain is the warning.** The anchor
/// there was 860x easier in target terms, but the post-fork network is also far
/// slower in hashes per second, so the first post-fork blocks arrived 49–56 s apart
/// against 19–100 s before the crossing: `E` ≈ 1, and 30 % of the pre-fork hashrate
/// would have been enough for a two-deep reorg. Choose the public network's anchor
/// against a **measured post-fork block interval**, not against a target ratio.
///
/// Two limits on raising `E`: `BLOCK_TIME / E` has to stay above the time this node
/// needs to produce a block at all, and an adversary that starts its private branch
/// when the fork point appears buys `d · BLOCK_TIME` more (at `E = 8, d = 2` the bar
/// falls from 2.4x to 0.74x; shutting the window against *that* would take `E ≈ 57`,
/// i.e. 1.6 s blocks, which the proving pipeline cannot do). So the residual risk is
/// managed by watching the first eight blocks, not by the anchor alone.
///
/// `None` while the fork is dormant — the value is decided from a fresh
/// measurement taken **after** the optimised CPU kernel has shipped and ASERT has
/// settled, never before. Shipping both at once makes the ratio unknowable at the
/// exact moment it has to be carved into a constant.
#[cfg(not(feature = "testnet"))]
pub const V1_4_ANCHOR_TARGET: Option<[u8; 32]> = Some(two_pow_target(235));

/// **Disarmed on 2026-09-26 together with [`V1_4_ACTIVATION_HEIGHT`]**, because
/// `wire_limits::tests::the_pow_fork_cannot_be_armed_without_its_anchor_target`
/// allows no other combination: a height without a target stops the chain at the
/// fork, and ASERT does not recover from a stall.
///
/// When the test chain is armed again, the value it carried before the reset was
/// `Some(GENESIS_TARGET)` — the easiest target the protocol allows, and 25x easier
/// than the measured equilibrium of the chain that has just been retired. That
/// direction is the one the design argues for: a target set too hard stops the
/// chain and it does not restart without a new binary, while one set too easy
/// costs a burst of fast blocks that ASERT tightens away in about thirty.
/// Watching ASERT climb back from a known distance is precisely the rehearsal the
/// public network needs. The equilibrium of the *new* chain is the number to
/// measure before choosing again, not the old one.
///
/// ⚠️ **The public network must NOT copy the test chain's value.** Its own anchor
/// is chosen from a fresh measurement of the network's rate taken after the
/// optimised CPU kernel has shipped and ASERT has settled, never before, and never
/// from a test chain whose hashrate is a handful of processes on three machines.
#[cfg(feature = "testnet")]
pub const V1_4_ANCHOR_TARGET: Option<[u8; 32]> = Some(GENESIS_TARGET);

/// Whether a candidate anchor target is one this protocol can ever mine.
///
/// # What it catches
///
/// * **zero** — the value an uninitialised `[u8; 32]` carries. `digest < 0`
///   holds for no digest, so the activation block is unmineable and the chain
///   stops at it permanently: ASERT anchors on the parent's timestamp, and a
///   block that never arrives never makes the target easier.
/// * anything **easier than [`GENESIS_TARGET`]** — ASERT clamps it away at
///   `activation + 1`, but the activation block itself would still carry a
///   weight below anything the difficulty ladder can issue.
///
/// * anything **harder than [`V1_4_ANCHOR_FLOOR`]** — see below.
///
/// # Why the floor, and not just `MIN_TARGET`
///
/// `MIN_TARGET` is 1: the hardest target the wire format can express, and one
/// no network will ever mine. An interval that only excludes zero therefore
/// admits every typo between 1 and genesis, including the one that actually
/// happens. Reversing the 32 bytes of [`GENESIS_TARGET`] — the classic slip on
/// a little-endian constant — gives 2^22, which sits *inside*
/// `[MIN_TARGET, GENESIS_TARGET]` and would stop the chain exactly like a zero
/// would.
///
/// The floor separates a target a network could plausibly be mining from one
/// that is a mistake. At one terahash per second under the walked digest —
/// orders of magnitude beyond anything this chain has seen — the equilibrium
/// target sits near 2^209, still far above the floor. Nothing legitimate lands
/// below it; a reversed constant does.
///
/// # What it still does NOT catch
///
/// A target that is wrong but plausible. This is a range check, not a
/// measurement: before a public network is armed the value has to be read back
/// against the measurement it came from, and the sanity check for that is
/// wall-clock — `2^256 / target` attempts at the measured cost of one walked
/// digest has to come out near [`BLOCK_TIME`] at the network's rate.
#[inline]
pub(crate) const fn anchor_target_is_mineable(target: [u8; 32]) -> bool {
    !le256_lt_const(&target, &V1_4_ANCHOR_FLOOR) && !le256_lt_const(&GENESIS_TARGET, &target)
}

/// `2^exp` as a little-endian 256-bit target.
///
/// Targets in this protocol are compared as 256-bit integers, and every value
/// this module carves is a power of two — one bit set, the rest zero. Writing
/// the byte and the bit by hand is how a constant ends up one byte off, so it
/// is arithmetic here instead.
pub const fn two_pow_target(exp: u32) -> [u8; 32] {
    assert!(exp < 256, "a 256-bit target cannot hold 2^256 or beyond");
    let mut t = [0u8; 32];
    t[(exp / 8) as usize] = 1u8 << (exp % 8);
    t
}

const fn targets_eq(a: [u8; 32], b: [u8; 32]) -> bool {
    let mut i = 0;
    while i < 32 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Ties [`two_pow_target`] to the constant the genesis block actually carries.
/// If either moves, this stops the build rather than letting the two drift.
const _: () = assert!(
    targets_eq(two_pow_target(238), GENESIS_TARGET),
    "GENESIS_TARGET is 2^238; two_pow_target no longer agrees with it"
);

/// The hardest anchor target a real network could be asking for: **2^226**.
///
/// # Why it moved up from 2^206
///
/// 2^206 excluded zero and a byte-reversed genesis, and nothing else. It did
/// **not** exclude the mistake that actually threatens this fork: copying the
/// target the live network carries the day it is armed. The public chain runs at
/// **2^220.62** [MEASURED 2026-09-26 over blocks 21437-21537, 95.6 s per block],
/// which is 4.5e10 attempts — about 470 MH/s of the sponge on GPUs. The same
/// number under the walked digest is **four days for the first block on the
/// operator's whole measured CPU fleet** (213 kH/s), and **seventeen days on a
/// single EPYC socket** (46.7 kH/s) — the "fifteen days" quoted while this was
/// being decided was the per-socket figure, not the fleet's. Either way ASERT
/// never recovers from a block that does not arrive, and that value sat
/// comfortably inside the old interval.
///
/// # What 2^226 admits and rejects
///
/// It rejects everything at or below 2^226. The live target sits at 2^220.62,
/// so it is out by a factor of **42** — not a comfortable margin, a deliberate
/// one: the floor has to sit close enough to plausible values to catch this
/// mistake, and any looser lets it through.
///
/// 2^226 is equilibrium for a network of about **12 MH/s** of walked digest.
/// With the eightfold easing the design applies, the largest fleet whose anchor
/// still clears the floor runs at roughly **1.5 MH/s** — seven times the 213 kH/s
/// measured here. Beyond that the floor would have to move too, and whoever
/// moves it will be re-measuring anyway: the anchor is read exactly once, at one
/// height, from a measurement taken just before arming. Sizing this interval for
/// a network that does not exist is what made the old floor useless.
pub const V1_4_ANCHOR_FLOOR: [u8; 32] = two_pow_target(226);

/// The floor has to reject the one value that would stop the chain for good.
const _: () = assert!(
    le256_lt_const(&two_pow_target(221), &V1_4_ANCHOR_FLOOR),
    "the floor must reject the target the live network carries (2^220.62): \
     copying it across the fork is fifteen days for the first block"
);
const _: () = assert!(
    le256_lt_const(&V1_4_ANCHOR_FLOOR, &GENESIS_TARGET),
    "the floor must stay below the easiest target the ladder can issue"
);

/// The value the public network should carry when it is armed: **2^235**.
///
/// Not wired to anything — [`V1_4_ANCHOR_TARGET`] is still `None` on this
/// profile, and `wire_limits::tests::the_pow_fork_cannot_be_armed_without_its_anchor_target`
/// keeps the height and the target armed together or not at all. Arming is then
/// two edits whose number has already been checked by the tests below.
///
/// # Where it comes from
///
/// [MEASURED 2026-09-26] the operator's CPU fleet produces **213 kH/s** of
/// walked digest in its current state (shared with other workloads), rounded
/// down to **200 kH/s** as the nominal. One dual-socket EPYC 7742 server alone
/// gives 93.4 kH/s across 256 threads — 46.7 kH/s per socket, not the 34.6 estimated earlier.
///
/// Equilibrium at that rate is `2^256 / (200_000 * 90)` = 2^231.9. The design
/// asks for eight times easier, which lands on **2^235** once rounded to a
/// single set bit: `2^21` = 2 097 152 attempts per block, 10.5 s of search at
/// the nominal rate, on top of 14-31 s of HistoryStep proving.
///
/// # Why not 2^234, the literal fourfold
///
/// The operator's constraint is that the **first block must never exceed ten
/// minutes**. Simulated over 400 draws: 2^235 holds that down to an eighth of
/// the measured fleet (102 s mean, 378 s at p99), while 2^234 fails 3 % of the
/// time at an eighth and 29 % at a tenth. The cost of the extra slack is a burst
/// of 25-40 s blocks for one to two hours while ASERT climbs back — coins
/// arriving sooner in wall-clock, never more of them, since emission is indexed
/// on height.
pub const V1_4_MAINNET_ANCHOR_CANDIDATE: [u8; 32] = two_pow_target(235);

const _: () = assert!(
    anchor_target_is_mineable(V1_4_MAINNET_ANCHOR_CANDIDATE),
    "the candidate anchor must itself pass the range check it will be held to"
);

// ---------------------------------------------------------------------------
// Hard checkpoints
// ---------------------------------------------------------------------------

/// Block ids pinned in the binary, as `(height, block_id)`.
///
/// A header at a pinned height whose id is not the pinned one is refused
/// outright, whatever work it carries — step 0 of
/// `header::validate_header_inner`, which every acceptance path goes through,
/// including the header staging of a snapshot sync.
///
/// # Why the activation block
///
/// A block past the v1.4 fork weighs `2^256 / target`, and the anchor makes that
/// target far easier than the last pre-fork one: 1/182 of a pre-fork block on the
/// test chain [MEASURED 2026-09-27, blocks 749 and 750], about 1/21 600 on the
/// public network at the candidate anchor. For thousands of blocks after the
/// fork the honest chain therefore carries less work than a single competing
/// pre-fork block, and what keeps a synchronized node on it is the depth limit
/// (`fork_choice::reorg_allowed`) — see the comment on [`V1_4_ANCHOR_TARGET`].
/// A node that does not hold the prefix — a fresh sync, an explorer, an exchange
/// reinstalling — chooses by work alone, and the depth limit protects nobody
/// there. Pinning the activation block closes exactly that case: every
/// candidate chain has to contain it.
///
/// The id exists only once the block is mined, so a pin ships in the release
/// **after** a crossing. It replaces neither the anchor nor the depth limit; it
/// covers the one population they cannot.
///
/// # A pin belongs to one genesis
///
/// [`HARD_CHECKPOINTS_GENESIS`] names the chain the pins were taken on, and
/// `hard_checkpoints_belong_to_this_profiles_genesis` fails as soon as the
/// genesis moves without the pins being cleared. The test chain gets reset; a
/// pin left over from the previous one would stop the new chain dead at the
/// pinned height, exactly like an unmineable anchor.
///
/// # Why the v1.5 block and the one before it
///
/// The public network crossed v1.5 on 2026-10-13 (block 38 400, 20:48:25 UTC).
/// The 1.4.3 nodes that did not upgrade go on mining their own 38 400' and
/// beyond at the old 90-second target. Their branch is durably HIGHER than
/// this one (180 s) and may carry more work; height or work alone therefore
/// never rule it out. Pinning 38 399 (the last block both rule sets share,
/// review 2 R2) and 38 400 (J) refuses that branch by its id at 38 400, on
/// every acceptance path, whatever its height or its work.
///
/// The public network's v1.4 activation block, crossed on 2026-09-29 at 18:21 UTC.
/// Read back from the four seeds and equal to the `prev_block_hash` of block 24847.
/// Blocks 38 399 and 38 400 read back from the four seeds (`jetsam_getBlockHash`
/// and `jetsam_getHeaderByHeight`, 2026-10-14 03:16 UTC, identical on all four);
/// each is the `prev_block_hash` of the next one.
///
/// Blocks 46 079 and 46 080: the public network crossed v1.6 on 2026-10-29
/// (block 46 080). Same reasoning as the v1.5 crossing above — a node left on
/// v1.5.1 goes on mining its own 46 080' at the old rules, and that branch is
/// refused here by its id at 46 080. Read back from the four mainnet seeds
/// (`jetsam_getBlockHash` and `jetsam_getHeaderByHeight`, 2026-10-30, identical
/// on all four); each is the `prev_block_hash` of the next one.
///
/// H-2 (audit 2026-11-10): the public network's pins through its v1.6 crossing;
/// its v1.7 crossing joins them when declared ([`V1_7_CROSSING_PINS`]).
#[cfg(not(feature = "testnet"))]
pub(crate) const PINS_THROUGH_V1_6: [(u64, [u8; 32]); 5] = [
    (
        24846,
        [
            0x97, 0x97, 0xe7, 0xb0, 0x95, 0x96, 0xbe, 0x35, 0xde, 0x3e, 0x71, 0xfa, 0x13, 0x00,
            0xef, 0xb6, 0x63, 0x1f, 0x95, 0xba, 0x5f, 0x76, 0xad, 0x4f, 0x28, 0x4f, 0xbf, 0x44,
            0x0d, 0x7a, 0xa3, 0x3a,
        ],
    ),
    (
        38399,
        [
            0x91, 0xea, 0x8a, 0xb3, 0x24, 0xb7, 0xbc, 0xae, 0x81, 0x55, 0x4a, 0x5f, 0x04, 0x68,
            0xa2, 0x62, 0xde, 0x54, 0x25, 0xd8, 0xcc, 0xda, 0x54, 0x9c, 0x9e, 0xe9, 0x04, 0x5d,
            0x1f, 0x88, 0xdf, 0x9c,
        ],
    ),
    (
        38400,
        [
            0xec, 0x7c, 0x3d, 0xaa, 0x6b, 0xbf, 0x5f, 0xd0, 0x5f, 0x29, 0xff, 0x56, 0x78, 0x2d,
            0x2c, 0x56, 0xd2, 0xb7, 0xf1, 0xbe, 0x88, 0x7a, 0xe3, 0x42, 0xc1, 0x68, 0x01, 0x8f,
            0x9e, 0xf4, 0x05, 0xc5,
        ],
    ),
    (
        46079,
        [
            0xcf, 0x00, 0xa7, 0xd0, 0x07, 0x82, 0x1c, 0xd3, 0x84, 0x88, 0xec, 0x02, 0x5a, 0x78,
            0xa4, 0x56, 0xbf, 0xaf, 0x7f, 0x69, 0x58, 0x59, 0x56, 0x06, 0x79, 0x8e, 0x0d, 0xe8,
            0xa8, 0x52, 0xa6, 0x93,
        ],
    ),
    (
        46080,
        [
            0xa2, 0xa9, 0x1f, 0x26, 0xd8, 0xa1, 0x4a, 0x73, 0x46, 0xf1, 0x3d, 0xf1, 0x11, 0x85,
            0x1d, 0x5c, 0x70, 0x3d, 0x32, 0x68, 0xa5, 0x2f, 0x42, 0xce, 0x91, 0x37, 0xde, 0xe8,
            0x18, 0xdb, 0x58, 0x5f,
        ],
    ),
];

/// H-2 (audit 2026-11-10): the public network's v1.7 crossing, the ids of
/// blocks J − 1 and J (in that order). They exist only once mined, so they
/// ship in the release that follows the crossing (`MAINFIX_RAPPORT.md`, H-2:
/// read back from the four seeds within hours of J, the seeds updated first);
/// `None` until then. Set together with [`V1_7_CROSSING_SEED_HEADERS`]: they
/// then join [`HARD_CHECKPOINTS`] at J − 1 and J, on every acceptance path, so
/// the branch of the nodes left on the old rules is refused by its id at J
/// whatever its height or its work. Until then a node of this profile that
/// already holds a chain reaching J does not start
/// ([`V1_7_CROSSING_PIN_REQUIRED`]).
#[cfg(not(feature = "testnet"))]
pub const V1_7_CROSSING_PINS: Option<([u8; 32], [u8; 32])> = Some((
    [
        0x17, 0xad, 0xeb, 0x43, 0xb5, 0x6a, 0x8c, 0xe8, 0x67, 0xdc, 0x59, 0xfb, 0x3b, 0x3d, 0xe7,
        0x9c, 0xfc, 0x89, 0xd2, 0x48, 0x40, 0x4a, 0xa0, 0xa6, 0x44, 0xa3, 0x53, 0xe6, 0x7e, 0x9b,
        0x55, 0x5a,
    ],
    [
        0x69, 0x2a, 0x88, 0x91, 0x9b, 0x18, 0x6b, 0xb7, 0xee, 0x0c, 0x4e, 0x1c, 0x6b, 0xfc, 0x88,
        0xf6, 0xca, 0x52, 0xac, 0x70, 0x15, 0xba, 0x06, 0x84, 0x3d, 0x66, 0x44, 0xe5, 0x88, 0xb6,
        0x16, 0x5b,
    ],
));

/// H-2: the raw wire headers J − 1, J and J + 1 (hex, `jetsam_getHeaderByHeight`,
/// identical on the four seeds), the source of [`V1_7_CROSSING_PINS`]: the
/// test `h2_the_public_network_pins_its_v1_7_crossing_exactly_as_declared`
/// hashes and links them. `None` with the pins.
#[cfg(not(feature = "testnet"))]
pub const V1_7_CROSSING_SEED_HEADERS: Option<[&str; 3]> = Some([
    "0d2b8b7fbef4a327307d16d5fd10a0d54bcf1e42882f7a7fcec80a01fd778e5d03cb876414d3a3b8c00d91da5916da89c4d6b3742c523159d501349cc4426bb5b398de8e85236748afafb00b4b1f70343a040dbdc680ddd188d3358990814698a9f40d6b00000000ffef000000000000b5d62e858b47b510663140ad4fe2b842403322d8b8ddf3369cca5c5542e5bb4775770901000090015c1b00000000e93eeaaa439cbad04cd477c5e3bdc39418fba5932f7a05e85f393f6fb3e71700000018000000a53e0200000000000279040000000000",
    "17adeb43b56a8ce867dc59fb3b3de79cfc89d248404aa0a644a353e67e9b555af6324ffd139840f8ad6f567866898e37d424f3f6591bd305c4ed87919d9feeca52d3b8cff92c6e679a7fcdf12245b2eb6a80ba5b390d1f35d5c8a0bf9633341276f50d6b0000000000f00000000000008f2bdf39af91926de8204283e0a01a661ef9292bb30792adb54295c6faa0607d0b3b00000000c00285f2f025cd0f0000a4f66ac52708d4b7f1bdc17f2f4fc15bd1e9f3661c01cf7eac1866cf1600000018000000a83e0200000000000579040000000000",
    "692a88919b186bb7ee0c4e1c6bfc88f6ca52ac7015ba06843d6644e588b6165b67cb7662462aa0812968cd6b072bfe4da4ccbc24a4e05d70de4e0cd14b2d3cb296a6b0f74596104accd84bd45f37ca1e5e87eaba8d6edfdf7f8dc13664391e45bbf50d6b0000000001f0000000000000b5d62e858b47b510663140ad4fe2b842403322d8b8ddf3369cca5c5542e5bb47ec225e4ec0ba5d70461c00000000e93eabe8999f4ce550384bbde820a4e95f85d7a7a4b2dd0a417ba5aa88fe1600000018000000a93e0200000000000679040000000000",
]);

/// v1.7.2, the same freeze as H-2: the public network's v1.7.2 crossing, the
/// ids of blocks J − 1 and J of [`V1_7_2_ACTIVATION_HEIGHT`] (in that order).
/// They exist only once mined, so they ship in the release that follows the
/// crossing, read back from the four seeds with 4/4 agreement
/// (`scripts/fill-v172-crossing-pins.py`); `None` until then. Set together
/// with [`V1_7_2_CROSSING_SEED_HEADERS`]: they then join [`HARD_CHECKPOINTS`]
/// at J − 1 and J, after the v1.7 crossing, on every acceptance path, so the
/// branch of the nodes left on 1.7.1 or older is refused by its id at J
/// whatever its height or its work; and a snapshot boundary at or above J can
/// be installed again ([`snapshot_boundary_crossings_pinned`]).
#[cfg(not(feature = "testnet"))]
pub const V1_7_2_CROSSING_PINS: Option<([u8; 32], [u8; 32])> = Some((
    [
        0xe8, 0x84, 0x82, 0x52, 0x21, 0x6e, 0x83, 0x87, 0xd3, 0xaf, 0xc1, 0xfc, 0xac, 0xb3, 0xd2,
        0x0e, 0x62, 0x89, 0x88, 0x72, 0x76, 0x55, 0x2b, 0x81, 0x05, 0x86, 0xf9, 0xb5, 0xad, 0x0c,
        0xeb, 0xcb,
    ],
    [
        0x33, 0x7c, 0x5d, 0x31, 0xc6, 0xeb, 0x1e, 0x53, 0x3e, 0xbf, 0x78, 0xa0, 0x52, 0x1e, 0x54,
        0xb3, 0x93, 0x9a, 0x26, 0xe3, 0x67, 0xf0, 0x72, 0xbb, 0xdd, 0xbf, 0x70, 0xc3, 0x2c, 0x86,
        0x39, 0xd5,
    ],
));

/// v1.7.2: the raw wire headers J − 1, J and J + 1 (hex,
/// `jetsam_getHeaderByHeight`, identical on the four seeds), the source of
/// [`V1_7_2_CROSSING_PINS`]: the test
/// `v1_7_2_the_public_network_pins_its_crossing_exactly_as_declared` hashes
/// and links them. `None` with the pins.
#[cfg(not(feature = "testnet"))]
pub const V1_7_2_CROSSING_SEED_HEADERS: Option<[&str; 3]> = Some([
    "79f8be87c82953a8a1f6f4cf8ddeff4396913b8d1389f6c83e557f412d2d670124fbd51dbf85a96a7165fe32151e9f1be58006d17dd0684791be9d496b5299fbfb834171f9f32144aeac3010f4fa26d0975f012d8687eedf2118c810b0fefe21071b1f6b000000005f08010000000000d9b1eb9c59cc1564fd2e9bf7c7b28fb6bfe1aceb3677ec64639e2a555e33096a44a156a408000000d6d6d567e511c576d75b312b8be118282b798afac41122b85ec546afd5a9bd2915b91d2b2000000018000000967502000000000008df040000000000",
    "e8848252216e8387d3afc1fcacb3d20e6289887276552b810586f9b5ad0cebcb3a7c633e5ac92ac1c969446bdd51ba70b5b34ba2a4f5c272d2dffa073378b0db772f6aa0f9f85b06ac5c790b831ca8630250e61de81c5aefe5977a09ef20e673971b1f6b000000006008010000000000d9b1eb9c59cc1564fd2e9bf7c7b28fb6bfe1aceb3677ec64639e2a555e33096abe9501000000b00014bdc111e011c576cbd963a0fa4ed6c6f93b5091070abc4430cd51fcc90106790b788bfe1e0000001800000099750200000000000bdf040000000000",
    "337c5d31c6eb1e533ebf78a0521e54b3939a26e367f072bbddbf70c32c8639d5d1760ec896e141211ca29dc95530d99ccbae62cd97bc36f752423baf30ed861e837bd45fd0702d84317a924ea43ae47ef3d6ea97c408cc096abef56f2e1ebbe41f1c1f6b0000000061080100000000002f3c1654dd1288326987fa6cc82f8108b84ae31beb23e3907457cff6bc9de4420e1401000000800553f09fb15330c31c11a5a416b4e314f341ba202ac488ba3a6097abbdadb5630b2c3caea31e000000180000009a750200000000000cdf040000000000",
]);

#[cfg(not(feature = "testnet"))]
const PINS_THROUGH_V1_7_COUNT: usize =
    PINS_THROUGH_V1_6.len() + if V1_7_CROSSING_PINS.is_some() { 2 } else { 0 };

/// [`PINS_THROUGH_V1_6`], then the v1.7 crossing once declared
/// ([`V1_7_CROSSING_PINS`]).
#[cfg(not(feature = "testnet"))]
pub(crate) const PINS_THROUGH_V1_7: [(u64, [u8; 32]); PINS_THROUGH_V1_7_COUNT] =
    with_v1_7_crossing(&PINS_THROUGH_V1_6, V1_7_ACTIVATION_HEIGHT, V1_7_CROSSING_PINS);

/// v1.7.4, the same freeze: the public network's v1.7.4 crossing, the ids of
/// blocks R − 1 and R of [`V1_7_4_ACTIVATION_HEIGHT`] (in that order). They
/// exist only once mined, so they ship in the release that follows R
/// (1.7.4.x), read back from the four seeds with 4/4 agreement; `None` until
/// then, and meanwhile no snapshot boundary at or above R is installed
/// ([`snapshot_boundary_crossings_pinned`]). Set together with
/// [`V1_7_4_CROSSING_SEED_HEADERS`]: they then join [`HARD_CHECKPOINTS`] at
/// R − 1 and R, after the v1.7.2 crossing, so the branch of the nodes left on
/// 1.7.3 or older is refused by its id at R whatever its height or its work.
#[cfg(not(feature = "testnet"))]
pub const V1_7_4_CROSSING_PINS: Option<([u8; 32], [u8; 32])> = Some((
    [
        0x03, 0xd7, 0xce, 0x47, 0x3c, 0x92, 0x42, 0xdd, 0xfb, 0xad, 0xb3, 0x37, 0xcc, 0x97, 0x85,
        0x6e, 0xe5, 0x2b, 0x88, 0x14, 0xc2, 0x01, 0xd1, 0xa5, 0x2e, 0x78, 0xb5, 0x22, 0xe9, 0xf1,
        0xe5, 0x3d,
    ],
    [
        0x6d, 0x36, 0x4d, 0xf9, 0xdc, 0x81, 0xa9, 0x1b, 0x37, 0x1f, 0xba, 0xb8, 0xb8, 0x0f, 0x42,
        0x08, 0x42, 0x17, 0x6d, 0x76, 0xc4, 0x69, 0x4d, 0xfa, 0x10, 0x69, 0x4e, 0x99, 0x9f, 0xea,
        0xc6, 0x08,
    ],
));
/// The test chain and the private rehearsal declare no v1.7.4 crossing (their pins, if any, are
/// [`HARD_CHECKPOINTS`]'): the co-signer's past-R check (`jetsam_guardian::cosign`) reads this name on every
/// profile.
#[cfg(feature = "testnet")]
pub const V1_7_4_CROSSING_PINS: Option<([u8; 32], [u8; 32])> = None;

/// v1.7.4: the raw wire headers R − 1, R and R + 1 (hex,
/// `jetsam_getHeaderByHeight`, identical on the four seeds), the source of
/// [`V1_7_4_CROSSING_PINS`]. `None` with the pins.
#[cfg(not(feature = "testnet"))]
pub const V1_7_4_CROSSING_SEED_HEADERS: Option<[&str; 3]> = Some([
    "10234f9dc08a211e6ccde1474e24c037cd092eea56a3bddd055ee382616a071113a97bc59b9b7d5467b2df0c07f2509e24c524b08e6bea5f75ff2e1f383e9ae6722491ab92bae00cd7261b68cf737fe78edc3c7230debc241f20af4907cd408c2545306b00000000bf20010000000000b5d62e858b47b510663140ad4fe2b842403322d8b8ddf3369cca5c5542e5bb4794091a0000000000276d00000000e93e7e62ea4afefb35bdb0dc41b9c82951ef86bbabe00789f58cab8168d63a0000001800000059be020000000000786e050000000000",
    "03d7ce473c9242ddfbadb337cc97856ee52b8814c201d1a52e78b522e9f1e53d81082a9925466c4ed59cc42ef6ec77c0002cb998fda7b33cf861e7acf5329b07270a09a93224bf854910b728f5023121367db85c2a52fe392a3699d7c08121eccb45306b00000000c0200100000000005dc24ea08a5560b51c36c3c27660886327af0d095f0132d527585558495e3eb7cfa8000000003000ea67d908e008255e60a287b2a1fd5b09187c33dfa371e93cc2c16681a9b3bab032b4987039000000180000005fbe020000000000836e050000000000",
    "6d364df9dc81a91b371fbab8b80f420842176d76c4694dfa10694e999feac6083e23bfb45306ff70c012cabd30c49002de670bac02cdc16a3e965bda7fb074ba427b3945d1406a9d570028346f7c18f1375a51b224f2096fc677e2fcb73965b8a247306b00000000c1200100000000005dc24ea08a5560b51c36c3c27660886327af0d095f0132d527585558495e3eb766b800000000c000466a153be20a407d66264767064ce5bfc4f57687e9d87adad9673a3a57c6cfccb88df72e390000001800000064be0200000000008c6e050000000000",
]);

#[cfg(not(feature = "testnet"))]
const PINS_THROUGH_V1_7_2_COUNT: usize =
    PINS_THROUGH_V1_7_COUNT + if V1_7_2_CROSSING_PINS.is_some() { 2 } else { 0 };

/// [`PINS_THROUGH_V1_7`], then the v1.7.2 crossing once declared
/// ([`V1_7_2_CROSSING_PINS`]).
#[cfg(not(feature = "testnet"))]
pub(crate) const PINS_THROUGH_V1_7_2: [(u64, [u8; 32]); PINS_THROUGH_V1_7_2_COUNT] =
    with_v1_7_crossing(&PINS_THROUGH_V1_7, V1_7_2_ACTIVATION_HEIGHT, V1_7_2_CROSSING_PINS);

#[cfg(not(feature = "testnet"))]
const MAINNET_PIN_COUNT: usize =
    PINS_THROUGH_V1_7_2_COUNT + if V1_7_4_CROSSING_PINS.is_some() { 2 } else { 0 };

#[cfg(not(feature = "testnet"))]
const MAINNET_PINS: [(u64, [u8; 32]); MAINNET_PIN_COUNT] =
    with_v1_7_crossing(&PINS_THROUGH_V1_7_2, V1_7_4_ACTIVATION_HEIGHT, V1_7_4_CROSSING_PINS);

/// The public network's pins: [`PINS_THROUGH_V1_6`], then its v1.7 crossing
/// once declared ([`V1_7_CROSSING_PINS`]), then its v1.7.2 crossing once
/// declared ([`V1_7_2_CROSSING_PINS`]), then its v1.7.4 crossing once
/// declared ([`V1_7_4_CROSSING_PINS`]).
#[cfg(not(feature = "testnet"))]
pub const HARD_CHECKPOINTS: &[(u64, [u8; 32])] = &MAINNET_PINS;

/// H-2: `base`, then a declared crossing at `j` (v1.7, then v1.7.2):
/// `(j − 1, before)` and `(j, at)`; `base` alone without one. `N` is the
/// length of the result, checked when a constant is built with it.
pub(crate) const fn with_v1_7_crossing<const N: usize>(
    base: &[(u64, [u8; 32])],
    j: Option<u64>,
    crossing: Option<([u8; 32], [u8; 32])>,
) -> [(u64, [u8; 32]); N] {
    let mut out = [(0u64, [0u8; 32]); N];
    let mut i = 0;
    while i < base.len() {
        out[i] = base[i];
        i += 1;
    }
    match (j, crossing) {
        (_, None) => assert!(N == base.len(), "no crossing declared: the pins before it only"),
        (Some(j), Some((before, at))) => {
            assert!(N == base.len() + 2, "a declared crossing adds J - 1 and J");
            out[i] = (j - 1, before);
            out[i + 1] = (j, at);
        }
        (None, Some(_)) => panic!("a crossing is pinned only with its activation height armed"),
    }
    out
}

/// H-2: whether `pins` hold both blocks of the v1.7 crossing at `j` (J − 1 and
/// J); a profile without J has nothing to pin.
pub const fn v1_7_crossing_pinned_in(pins: &[(u64, [u8; 32])], j: Option<u64>) -> bool {
    let Some(j) = j else {
        return true;
    };
    let (mut before, mut at) = (false, false);
    let mut i = 0;
    while i < pins.len() {
        if pins[i].0 + 1 == j {
            before = true;
        }
        if pins[i].0 == j {
            at = true;
        }
        i += 1;
    }
    before && at
}

/// v1.7.2 (security review, 10 December 2026): whether a snapshot boundary at
/// `boundary_height` may be installed under the coinbase version `tags`
/// ([`COINBASE_VERSION_TAGS`]) and the `pins` ([`HARD_CHECKPOINTS`]). A tag is
/// a native body rule that the HistoryStep terminal does not prove, and a
/// snapshot replays no body below its boundary: past a tag's height, the
/// heavier chain of the nodes left on an older release would install whole.
/// So a boundary at or above a tag's height needs that crossing pinned (its
/// blocks `from − 1` and `from`, as [`v1_7_crossing_pinned_in`]); below every
/// tag nothing is asked, and the native replay above the boundary judges the
/// tag block by block.
pub fn snapshot_boundary_crossings_pinned(
    boundary_height: u64,
    tags: &[(u64, u64)],
    pins: &[(u64, [u8; 32])],
) -> bool {
    tags.iter()
        .filter(|(from, _)| *from <= boundary_height)
        .all(|(from, _)| v1_7_crossing_pinned_in(pins, Some(*from)))
}

/// H-2: whether a node of this profile needs its v1.7 crossing pinned once its
/// stored chain reaches J: the public network's. The test chain crossed 8 160
/// unpinned (one operator, every node redeployed before it, D78) and a private
/// build starts a new chain.
pub const V1_7_CROSSING_PIN_REQUIRED: bool = cfg!(not(feature = "testnet"));

/// The test chain was reset on 2026-10-07 (walked from block 6). It crossed
/// v1.6 at 4 800 on 2026-10-21: 4 799 and 4 800 read
/// back on 2026-10-22 (`jetsam_getBlockHash` and `jetsam_getHeaderByHeight`)
/// from the seed, the public RPC and four test nodes, identical everywhere;
/// each is the `prev_block_hash` of the next one. The nodes left on the v1.5
/// release hold another 4 800, refused here by its id.
#[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
pub const HARD_CHECKPOINTS: &[(u64, [u8; 32])] = &[
    (
        4799,
        [
            0xa7, 0x2a, 0x4b, 0x45, 0x41, 0xf4, 0x8c, 0x10, 0x2e, 0xde, 0x08, 0xe0, 0x13, 0x40,
            0x94, 0x75, 0x3b, 0xbb, 0x08, 0x09, 0x94, 0xd4, 0x7a, 0xf4, 0x69, 0x04, 0x97, 0x6f,
            0x5e, 0x19, 0xc6, 0xbe,
        ],
    ),
    (
        4800,
        [
            0x4d, 0xb8, 0x93, 0x58, 0x83, 0xfa, 0x2a, 0xd0, 0x67, 0x69, 0x4d, 0x45, 0x71, 0xc5,
            0x14, 0xaf, 0x55, 0xe2, 0xcb, 0x38, 0x28, 0x9f, 0xdc, 0x40, 0xbb, 0x33, 0x89, 0x29,
            0x32, 0x22, 0xa0, 0x7b,
        ],
    ),
];

/// **Private builds only** (`rehearsal-v1-6`): a private build starts a
/// new private chain, so it carries no pin.
#[cfg(feature = "rehearsal-v1-6")]
pub const HARD_CHECKPOINTS: &[(u64, [u8; 32])] = &[];

/// The genesis block id the pins in [`HARD_CHECKPOINTS`] were taken on.
#[cfg(not(feature = "testnet"))]
pub const HARD_CHECKPOINTS_GENESIS: [u8; 32] = [
    0x6e, 0x59, 0x2c, 0x07, 0xbe, 0x6f, 0xd1, 0xb4, 0x25, 0x9e, 0xea, 0xcb, 0xf4, 0xeb, 0x7e,
    0xb2, 0x94, 0x8a, 0x77, 0xf1, 0xd0, 0x26, 0x26, 0xa1, 0x2f, 0xda, 0xb4, 0x2c, 0x44, 0x8c,
    0x5f, 0x44,
];

/// The genesis block id the pins in [`HARD_CHECKPOINTS`] were taken on.
#[cfg(feature = "testnet")]
pub const HARD_CHECKPOINTS_GENESIS: [u8; 32] = [
    0xd9, 0xd1, 0x56, 0xee, 0x35, 0xe7, 0x25, 0xcf, 0x6b, 0x13, 0x32, 0x16, 0x80, 0x9c, 0x1b,
    0x0f, 0x16, 0x5d, 0x11, 0x20, 0xc9, 0xcf, 0x42, 0xcc, 0x2b, 0xfe, 0xb0, 0xef, 0x90, 0x31,
    0xee, 0x85,
];

/// The block id pinned at `height` on this profile, if any.
#[inline]
pub fn hard_checkpoint(height: u64) -> Option<[u8; 32]> {
    hard_checkpoint_in(HARD_CHECKPOINTS, height)
}

/// Testable twin of [`hard_checkpoint`] with the pin list injected.
#[inline]
pub(crate) fn hard_checkpoint_in(pins: &[(u64, [u8; 32])], height: u64) -> Option<[u8; 32]> {
    pins.iter()
        .find(|(pinned, _)| *pinned == height)
        .map(|(_, id)| *id)
}

/// The pins in force: [`HARD_CHECKPOINTS`] (a test thread may install others,
/// `test_pins`).
pub(crate) fn hard_checkpoints() -> &'static [(u64, [u8; 32])] {
    #[cfg(test)]
    if let Some(pins) = test_pins::installed() {
        return pins;
    }
    HARD_CHECKPOINTS
}

/// v1.7.4: the pins a test thread installs in place of [`HARD_CHECKPOINTS`]
/// (as `emission::test_tags` installs coinbase version tags), so a fresh
/// node's snapshot install past a crossing the public constants do not pin
/// yet (R, until the release that follows it) is exercised with test-only ids.
#[cfg(test)]
pub(crate) mod test_pins {
    use std::cell::Cell;

    thread_local! {
        static INSTALLED: Cell<Option<&'static [(u64, [u8; 32])]>> = const { Cell::new(None) };
    }

    /// Restores the consensus pins when dropped.
    pub(crate) struct Installed(());

    impl Drop for Installed {
        fn drop(&mut self) {
            INSTALLED.with(|cell| cell.set(None));
        }
    }

    pub(crate) fn install(pins: &'static [(u64, [u8; 32])]) -> Installed {
        INSTALLED.with(|cell| cell.set(Some(pins)));
        Installed(())
    }

    pub(crate) fn installed() -> Option<&'static [(u64, [u8; 32])]> {
        INSTALLED.with(Cell::get)
    }
}

#[cfg(test)]
pub(crate) mod hard_checkpoint_tests {
    use super::*;
    use crate::block_header::block_id;
    use crate::consensus::genesis::genesis_header;

    /// A pin taken on another genesis stops the chain at its height. This is
    /// what makes a test-chain reset clear the pins instead of inheriting them.
    #[test]
    fn hard_checkpoints_belong_to_this_profiles_genesis() {
        assert_eq!(
            HARD_CHECKPOINTS_GENESIS,
            block_id(&genesis_header()),
            "the genesis moved: clear HARD_CHECKPOINTS, and pin again only once \
             the new chain has crossed its own fork"
        );
    }

    /// H-2 (audit 2026-11-10): a v1.7 crossing is pinned when both J − 1 and J are; a profile without J has
    /// nothing to pin.
    #[test]
    fn h2_a_crossing_is_pinned_with_both_of_its_blocks_only() {
        let pins = [(10, [1; 32]), (95, [2; 32]), (96, [3; 32])];
        assert!(v1_7_crossing_pinned_in(&pins, Some(96)));
        assert!(!v1_7_crossing_pinned_in(&pins[..2], Some(96)), "J − 1 alone");
        assert!(!v1_7_crossing_pinned_in(&[(10, [1; 32]), (96, [3; 32])], Some(96)), "J alone");
        assert!(!v1_7_crossing_pinned_in(&pins, Some(128)), "another J");
        assert!(v1_7_crossing_pinned_in(&[], None));
    }

    /// v1.7.2 (security review): a snapshot boundary at or above a coinbase
    /// version tag needs that tag's crossing pinned (both J − 1 and J); below
    /// every tag, or without tags, nothing is asked.
    #[test]
    fn v1_7_2_a_snapshot_boundary_past_a_tag_needs_its_crossing_pinned() {
        let tags = [(96, 172)];
        let pinned = [(10, [1; 32]), (95, [2; 32]), (96, [3; 32])];
        for boundary in [0, 95] {
            assert!(snapshot_boundary_crossings_pinned(boundary, &tags, &[]), "{boundary}");
        }
        for boundary in [96, 97, u64::MAX] {
            assert!(!snapshot_boundary_crossings_pinned(boundary, &tags, &[]), "{boundary}");
            assert!(!snapshot_boundary_crossings_pinned(boundary, &tags, &pinned[..2]), "J − 1 alone");
            assert!(snapshot_boundary_crossings_pinned(boundary, &tags, &pinned), "{boundary}");
        }
        assert!(snapshot_boundary_crossings_pinned(u64::MAX, &[], &[]));
        // A later tag asks its own crossing too, from its own height.
        let later = [(96, 172), (200, 180)];
        assert!(snapshot_boundary_crossings_pinned(199, &later, &pinned));
        assert!(!snapshot_boundary_crossings_pinned(200, &later, &pinned));
    }

    /// H-2: the declared crossing joins the pinned list at J − 1 and J, after the pins before it; without a
    /// declaration the list is the same, entry for entry.
    #[test]
    fn h2_the_declared_crossing_joins_the_pinned_list() {
        let base = [(5, [5; 32]), (9, [9; 32])];
        let with: [(u64, [u8; 32]); 4] = with_v1_7_crossing(&base, Some(96), Some(([7; 32], [8; 32])));
        assert_eq!(with, [(5, [5; 32]), (9, [9; 32]), (95, [7; 32]), (96, [8; 32])]);
        assert_eq!(hard_checkpoint_in(&with, 96), Some([8; 32]));
        assert_eq!(hard_checkpoint_in(&with, 95), Some([7; 32]));
        assert!(v1_7_crossing_pinned_in(&with, Some(96)));
        let without: [(u64, [u8; 32]); 2] = with_v1_7_crossing(&base, Some(96), None);
        assert_eq!(without, base);
        assert!(!v1_7_crossing_pinned_in(&without, Some(96)));
        let unarmed: [(u64, [u8; 32]); 2] = with_v1_7_crossing(&base, None, None);
        assert_eq!(unarmed, base);
    }

    /// H-2, the freeze: the public network's crossing is pinned exactly when it is declared — `None` until the
    /// release that follows it, then J − 1 and J at the end of HARD_CHECKPOINTS, the ids of the raw headers the
    /// four seeds serve (J − 1, J, J + 1, each the `prev_block_hash` of the next); and its nodes need it once past J.
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn h2_the_public_network_pins_its_v1_7_crossing_exactly_as_declared() {
        assert!(V1_7_CROSSING_PIN_REQUIRED, "the public network's nodes need the crossing pinned past J");
        match (V1_7_CROSSING_PINS, V1_7_CROSSING_SEED_HEADERS) {
            (None, None) => {
                assert_eq!(&PINS_THROUGH_V1_7[..], &PINS_THROUGH_V1_6[..], "nothing pinned beyond v1.6");
                if let Some(j) = V1_7_ACTIVATION_HEIGHT {
                    assert!(!v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(j)));
                }
            }
            (Some((before, at)), Some(raw)) => {
                use crate::block_header::BlockHeader;
                let j = V1_7_ACTIVATION_HEIGHT.expect("a crossing is pinned only with J armed");
                // The v1.7.2 crossing, once declared, comes after this one.
                assert!(HARD_CHECKPOINTS.starts_with(&PINS_THROUGH_V1_7));
                let n = PINS_THROUGH_V1_7.len();
                assert_eq!(&PINS_THROUGH_V1_7[..n - 2], &PINS_THROUGH_V1_6[..]);
                assert_eq!(PINS_THROUGH_V1_7[n - 2..], [(j - 1, before), (j, at)]);
                let h: Vec<BlockHeader> = raw
                    .iter()
                    .map(|hex| {
                        let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
                        BlockHeader::from_bytes(&bytes).expect("a wire header")
                    })
                    .collect();
                assert_eq!((h[0].height, h[1].height, h[2].height), (j - 1, j, j + 1));
                assert_eq!((block_id(&h[0]), block_id(&h[1])), (before, at));
                assert_eq!(h[1].prev_block_hash, block_id(&h[0]));
                assert_eq!(h[2].prev_block_hash, block_id(&h[1]));
                assert!(v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(j)));
            }
            _ => panic!("the crossing's pins and the seeds' headers they come from are set together"),
        }
    }

    /// v1.7.2, the same freeze: the public network's v1.7.2 crossing is pinned exactly when it is declared —
    /// `None` until the release that follows it, and meanwhile a snapshot boundary at or above J is refused; then
    /// J − 1 and J at the end of HARD_CHECKPOINTS, after the v1.7 crossing, the ids of the raw headers the four
    /// seeds serve (J − 1, J, J + 1, each the `prev_block_hash` of the next), and such a boundary is admitted.
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn v1_7_2_the_public_network_pins_its_crossing_exactly_as_declared() {
        let j = V1_7_2_ACTIVATION_HEIGHT.expect("v1.7.2 is armed on the public network");
        // (v1.7.4 appends its own tag at R, above J)
        assert_eq!(COINBASE_VERSION_TAGS[0], (j, V1_7_2_COINBASE_TAG_MICRO));
        assert!(COINBASE_VERSION_TAGS[1..].iter().all(|(h, _)| *h > j));
        match (V1_7_2_CROSSING_PINS, V1_7_2_CROSSING_SEED_HEADERS) {
            (None, None) => {
                assert_eq!(&PINS_THROUGH_V1_7_2[..], &PINS_THROUGH_V1_7[..], "nothing pinned beyond v1.7");
                assert!(!v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(j)));
                assert!(snapshot_boundary_crossings_pinned(j - 1, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
                assert!(!snapshot_boundary_crossings_pinned(j, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
            }
            (Some((before, at)), Some(raw)) => {
                use crate::block_header::BlockHeader;
                // The v1.7.4 crossing, once declared, comes after this one.
                assert!(HARD_CHECKPOINTS.starts_with(&PINS_THROUGH_V1_7_2));
                let n = PINS_THROUGH_V1_7_2.len();
                assert_eq!(&PINS_THROUGH_V1_7_2[..n - 2], &PINS_THROUGH_V1_7[..]);
                assert_eq!(PINS_THROUGH_V1_7_2[n - 2..], [(j - 1, before), (j, at)]);
                assert_eq!((hard_checkpoint(j - 1), hard_checkpoint(j)), (Some(before), Some(at)));
                let h: Vec<BlockHeader> = raw
                    .iter()
                    .map(|hex| {
                        let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
                        BlockHeader::from_bytes(&bytes).expect("a wire header")
                    })
                    .collect();
                assert_eq!((h[0].height, h[1].height, h[2].height), (j - 1, j, j + 1));
                assert_eq!((block_id(&h[0]), block_id(&h[1])), (before, at));
                assert_eq!(h[1].prev_block_hash, block_id(&h[0]));
                assert_eq!(h[2].prev_block_hash, block_id(&h[1]));
                assert!(v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(j)));
                assert!(snapshot_boundary_crossings_pinned(j, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
            }
            _ => panic!("the crossing's pins and the seeds' headers they come from are set together"),
        }
    }

    /// v1.7.2: the builder chained as `MAINNET_PINS` chains it places the v1.7 crossing, then the v1.7.2 one,
    /// after the pins before them; a snapshot boundary at or above the v1.7.2 height is admitted once that second
    /// crossing is declared, and refused while it is not. Dummy ids, the public network's heights.
    #[test]
    fn v1_7_2_the_second_declared_crossing_joins_the_pinned_list_and_admits_a_boundary_past_it() {
        const BASE: [(u64, [u8; 32]); 2] = [(24_846, [5; 32]), (46_080, [6; 32])];
        const THROUGH_V1_7: [(u64, [u8; 32]); 4] =
            with_v1_7_crossing(&BASE, Some(61_440), Some(([7; 32], [8; 32])));
        const BOTH: [(u64, [u8; 32]); 6] =
            with_v1_7_crossing(&THROUGH_V1_7, Some(67_680), Some(([9; 32], [10; 32])));
        const UNDECLARED: [(u64, [u8; 32]); 4] = with_v1_7_crossing(&THROUGH_V1_7, Some(67_680), None);
        assert_eq!(
            BOTH,
            [(24_846, [5; 32]), (46_080, [6; 32]), (61_439, [7; 32]), (61_440, [8; 32]), (67_679, [9; 32]), (67_680, [10; 32])]
        );
        assert_eq!(UNDECLARED, THROUGH_V1_7);
        assert_eq!((hard_checkpoint_in(&BOTH, 67_679), hard_checkpoint_in(&BOTH, 67_680)), (Some([9; 32]), Some([10; 32])));
        assert!(v1_7_crossing_pinned_in(&BOTH, Some(61_440)) && v1_7_crossing_pinned_in(&BOTH, Some(67_680)));
        assert!(!v1_7_crossing_pinned_in(&UNDECLARED, Some(67_680)));
        let tags = [(67_680, V1_7_2_COINBASE_TAG_MICRO)];
        for boundary in [67_680, 67_686, u64::MAX] {
            assert!(snapshot_boundary_crossings_pinned(boundary, &tags, &BOTH), "{boundary}");
            assert!(!snapshot_boundary_crossings_pinned(boundary, &tags, &UNDECLARED), "{boundary}, undeclared");
        }
        assert!(snapshot_boundary_crossings_pinned(67_679, &tags, &UNDECLARED), "below J nothing is asked");
    }

    /// v1.7.4, the same freeze: the public network's v1.7.4 crossing is pinned exactly when it is declared —
    /// `None` until the release that follows R (1.7.4.x), and meanwhile a snapshot boundary at or above R is
    /// refused while one below R (and at or above J, the v1.7.2 crossing being pinned) is admitted; then R − 1
    /// and R at the end of HARD_CHECKPOINTS, after the v1.7.2 crossing, the ids of the raw headers the four
    /// seeds serve (R − 1, R, R + 1, each the `prev_block_hash` of the next), and such a boundary is admitted.
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn v1_7_4_the_public_network_pins_its_crossing_exactly_as_declared() {
        let r = V1_7_4_ACTIVATION_HEIGHT.expect("v1.7.4 is armed on the public network");
        let j = V1_7_2_ACTIVATION_HEIGHT.expect("v1.7.2 below it");
        assert_eq!(COINBASE_VERSION_TAGS, &[(j, V1_7_2_COINBASE_TAG_MICRO), (r, V1_7_4_COINBASE_TAG_MICRO)]);
        match (V1_7_4_CROSSING_PINS, V1_7_4_CROSSING_SEED_HEADERS) {
            (None, None) => {
                assert_eq!(HARD_CHECKPOINTS, &PINS_THROUGH_V1_7_2[..], "nothing pinned beyond v1.7.2");
                assert!(!v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(r)));
                if V1_7_2_CROSSING_PINS.is_some() {
                    assert!(snapshot_boundary_crossings_pinned(r - 1, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
                }
                assert!(!snapshot_boundary_crossings_pinned(r, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
            }
            (Some((before, at)), Some(raw)) => {
                use crate::block_header::BlockHeader;
                let n = HARD_CHECKPOINTS.len();
                assert_eq!(&HARD_CHECKPOINTS[..n - 2], &PINS_THROUGH_V1_7_2[..]);
                assert_eq!(HARD_CHECKPOINTS[n - 2..], [(r - 1, before), (r, at)]);
                assert_eq!((hard_checkpoint(r - 1), hard_checkpoint(r)), (Some(before), Some(at)));
                let h: Vec<BlockHeader> = raw
                    .iter()
                    .map(|hex| {
                        let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
                        BlockHeader::from_bytes(&bytes).expect("a wire header")
                    })
                    .collect();
                assert_eq!((h[0].height, h[1].height, h[2].height), (r - 1, r, r + 1));
                assert_eq!((block_id(&h[0]), block_id(&h[1])), (before, at));
                assert_eq!(h[1].prev_block_hash, block_id(&h[0]));
                assert_eq!(h[2].prev_block_hash, block_id(&h[1]));
                assert!(v1_7_crossing_pinned_in(HARD_CHECKPOINTS, Some(r)));
                assert!(snapshot_boundary_crossings_pinned(r, COINBASE_VERSION_TAGS, HARD_CHECKPOINTS));
            }
            _ => panic!("the crossing's pins and the seeds' headers they come from are set together"),
        }
    }

    /// v1.7.4: a fresh node boots from a snapshot past R only with BOTH crossings pinned. The builder chained as
    /// `MAINNET_PINS` chains it places the v1.7.4 crossing after the v1.7.2 one; with J − 1/J and R − 1/R a
    /// boundary past R is admitted; with R − 1/R alone (J missing) or J − 1/J alone (the 1.7.4.x release not out
    /// yet) it is refused; below R, J − 1/J suffice. Dummy ids, the public network's J and R.
    #[test]
    fn v1_7_4_a_fresh_node_boots_past_r_only_with_both_crossings_pinned() {
        const BASE: [(u64, [u8; 32]); 2] = [(61_439, [7; 32]), (61_440, [8; 32])];
        const THROUGH_J: [(u64, [u8; 32]); 4] = with_v1_7_crossing(&BASE, Some(67_680), Some(([9; 32], [10; 32])));
        const BOTH: [(u64, [u8; 32]); 6] = with_v1_7_crossing(&THROUGH_J, Some(73_920), Some(([11; 32], [12; 32])));
        const R_ONLY: [(u64, [u8; 32]); 4] = with_v1_7_crossing(&BASE, Some(73_920), Some(([11; 32], [12; 32])));
        const J_ONLY: [(u64, [u8; 32]); 4] = with_v1_7_crossing(&THROUGH_J, Some(73_920), None);
        assert_eq!(BOTH[4..], [(73_919, [11; 32]), (73_920, [12; 32])]);
        assert_eq!(J_ONLY, THROUGH_J);
        let tags = [(67_680, V1_7_2_COINBASE_TAG_MICRO), (73_920, V1_7_4_COINBASE_TAG_MICRO)];
        for boundary in [73_920, 74_000, u64::MAX] {
            assert!(snapshot_boundary_crossings_pinned(boundary, &tags, &BOTH), "{boundary}");
            assert!(!snapshot_boundary_crossings_pinned(boundary, &tags, &R_ONLY), "{boundary}, J missing");
            assert!(!snapshot_boundary_crossings_pinned(boundary, &tags, &J_ONLY), "{boundary}, R missing");
        }
        for boundary in [67_680, 73_919] {
            assert!(snapshot_boundary_crossings_pinned(boundary, &tags, &J_ONLY), "{boundary}: below R, J suffices");
        }
    }

    /// H-2: the test chain crossed v1.7 unpinned (one operator, every node redeployed, D78) and a private build
    /// starts a new chain: neither needs the crossing pinned.
    #[cfg(feature = "testnet")]
    #[test]
    fn h2_only_the_public_network_needs_its_crossing_pinned() {
        assert!(!V1_7_CROSSING_PIN_REQUIRED);
    }

    #[test]
    fn a_pin_is_found_only_at_its_own_height() {
        let pins = [(750, [0xAA; 32]), (1_200, [0xBB; 32])];
        assert_eq!(hard_checkpoint_in(&pins, 750), Some([0xAA; 32]));
        assert_eq!(hard_checkpoint_in(&pins, 1_200), Some([0xBB; 32]));
        assert_eq!(hard_checkpoint_in(&pins, 749), None);
        assert_eq!(hard_checkpoint_in(&pins, 751), None);
        assert_eq!(hard_checkpoint_in(&[], 750), None);
    }

    /// The test chain was reset on 2026-10-07 and crossed v1.6 at 4 800 on
    /// 2026-10-21: it pins `V1_6 − 1` and `V1_6`, nothing else.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
    #[test]
    fn the_test_chain_pins_the_block_before_its_v1_6_height_and_its_v1_6_block() {
        let k = V1_6_ACTIVATION_HEIGHT.expect("v1.6 is armed on the test chain");
        let heights: Vec<u64> = HARD_CHECKPOINTS.iter().map(|(height, _)| *height).collect();
        assert_eq!(heights, [k - 1, k]);
    }

    /// A private build (`rehearsal-v1-6`) starts a new private chain:
    /// it carries no pin.
    #[cfg(feature = "rehearsal-v1-6")]
    #[test]
    fn a_private_build_carries_no_pin() {
        assert!(HARD_CHECKPOINTS.is_empty());
    }

    #[cfg(not(feature = "testnet"))]
    #[test]
    fn the_public_network_pins_its_activation_block() {
        assert_eq!(Some(HARD_CHECKPOINTS[0].0), V1_4_ACTIVATION_HEIGHT);
    }

    /// Parse 64 hex digits; the test inputs below are copied from the seeds.
    #[cfg(not(feature = "testnet"))]
    fn id(hex: &str) -> [u8; 32] {
        let bytes = hex.as_bytes();
        assert_eq!(bytes.len(), 64, "a block id is 64 hex digits");
        let nibble = |c: u8| match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("not a lowercase hex digit: {}", c as char),
        };
        std::array::from_fn(|i| (nibble(bytes[2 * i]) << 4) | nibble(bytes[2 * i + 1]))
    }

    /// The public network crossed its v1.5 height on 2026-10-13 (block 38 400,
    /// 20:48:25 UTC). The 1.4.3 nodes that did not upgrade go on mining their
    /// own 38 400' and beyond at the old 90-second target, refused here by
    /// `BadDifficultyTarget`; their branch is durably higher than ours. Both
    /// the block before J (review 2, R2) and J itself are pinned, so that
    /// branch is refused by its id at 38 400, by every acceptance path,
    /// whatever its height or its work.
    ///
    /// Read back from the four seeds (`jetsam_getBlockHash`, 2026-10-13 22:32
    /// UTC, and again 2026-10-14 03:16 UTC at their tip 38 516): 38 399 and
    /// 38 400 equal on all four, and the `prev_block_hash` of 38 400 and
    /// 38 401 equal to the ids of 38 399 and 38 400.
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn the_public_network_pins_the_block_before_its_v1_5_height_and_its_v1_5_block() {
        let j = V1_5_ACTIVATION_HEIGHT.expect("v1.5 is armed on the public network");
        assert_eq!(j, 38_400, "the pins below follow J: read them again if J moved");
        assert_eq!(
            hard_checkpoint(j - 1),
            Some(id("91ea8ab324b7bcae81554a5f0468a262de5425d8ccda549c9ee9045d1f88df9c"))
        );
        assert_eq!(
            hard_checkpoint(j),
            Some(id("ec7c3daa6bbf5fd05f29ff56782d2c56d2b7f1be887ae342c168018f9ef405c5"))
        );
        assert!(
            HARD_CHECKPOINTS.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "pins in height order"
        );
    }

    /// The pins are the ids of the headers the four seeds serve, not two
    /// strings copied by hand: the raw headers 38 399, 38 400 and 38 401
    /// (`jetsam_getHeaderByHeight`, identical bytes on the four seeds) hash to
    /// the pinned ids and link to each other.
    #[cfg(not(feature = "testnet"))]
    #[test]
    fn the_v1_5_pins_are_the_ids_of_the_headers_the_seeds_serve() {
        use crate::block_header::{block_id, BlockHeader};
        fn header(hex: &str) -> BlockHeader {
            let bytes = (0..hex.len() / 2)
                .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
                .collect::<Vec<_>>();
            BlockHeader::from_bytes(&bytes).expect("a 212-byte wire header")
        }
        let h38399 = header(SEED_HEADER_38399);
        let h38400 = header(SEED_HEADER_38400);
        let h38401 = header(SEED_HEADER_38401);
        assert_eq!((h38399.height, h38400.height, h38401.height), (38_399, 38_400, 38_401));
        assert_eq!(hard_checkpoint(38_399), Some(block_id(&h38399)));
        assert_eq!(hard_checkpoint(38_400), Some(block_id(&h38400)));
        assert_eq!(h38400.prev_block_hash, block_id(&h38399));
        assert_eq!(h38401.prev_block_hash, block_id(&h38400));
    }

    #[cfg(not(feature = "testnet"))]
    pub(crate) const SEED_HEADER_38399: &str = "63a6e5e9a4ca276b8a6f5ebd2e3002eeb09275fa5a55e43d173625b8d721e2591619022398c6219db713cbb33685047552cf6e8e1fdbf5e9431a6f0a0fd67a9026e4db813bafdec46e6f102c98e02faa61164323f6ae06edf4c82be8a82577c61297ce6a00000000ff95000000000000823e9c2302894c5be2180cc9eaa1efc2f66bcb116c1a828e7fd470b236becfeb3d02c084bbcd0000839e4c40cec3f4cb9f5d108083a02ac55d1b4a9952e17946b96335e1ebdbd723813a774b1c000000180000008b71000000000000d7d6000000000000";
    #[cfg(not(feature = "testnet"))]
    pub(crate) const SEED_HEADER_38400: &str = "91ea8ab324b7bcae81554a5f0468a262de5425d8ccda549c9ee9045d1f88df9ce69d836abc7457f717c25a8dfbf858dbd2d60d908dbe470db960bc1a66892ddaef31defddf738cb17dcc657039ef36afc172d4e0ffb85dc97cab2963aaf901211999ce6a000000000096000000000000b5d62e858b47b510663140ad4fe2b842403322d8b8ddf3369cca5c5542e5bb47a90080840e2a0000280f00000000e3ddec5d8ae87c17790aa6d084d960084aa31ce4383faec0ec8d5202d2170e000000180000008e71000000000000dad6000000000000";
    #[cfg(not(feature = "testnet"))]
    pub(crate) const SEED_HEADER_38401: &str = "ec7c3daa6bbf5fd05f29ff56782d2c56d2b7f1be887ae342c168018f9ef405c5f7bb6fa8d732563dc28a3cbc85dd00f4eb6828cee8a831bf43c69bac50b9140c95814db645a2ae67ccd0b07a3beadc165d27084a185c9107d7095f5958b004662a9bce6a000000000196000000000000b5d62e858b47b510663140ad4fe2b842403322d8b8ddf3369cca5c5542e5bb47e5510c0000000000490e00000000d4f2ec5d8ae87c17790aa6d084d960084aa31ce4383faec0ec8d5202d2170e000000180000008f71000000000000dbd6000000000000";
}

// ---------------------------------------------------------------------------
// Reading an anchor back against the measurement it came from
// ---------------------------------------------------------------------------

/// Expected attempts before one digest satisfies `target`: `2^256 / target`.
///
/// `f64` on purpose. This is not consensus — nothing here is read while a block
/// is validated — it is the arithmetic an operator has to be able to run before
/// carving a constant, and 53 bits of mantissa is four more digits than the
/// decision needs.
pub fn expected_attempts(target: &[u8; 32]) -> f64 {
    let mut value = 0.0_f64;
    // Little-endian: byte 31 is the most significant.
    for byte in target.iter().rev() {
        value = value * 256.0 + *byte as f64;
    }
    if value <= 0.0 {
        return f64::INFINITY;
    }
    2.0_f64.powi(256) / value
}

/// Seconds one block takes at `hashes_per_second`, search only.
///
/// The HistoryStep proof comes on top and is not a function of the target:
/// 14 s on 254 threads, 31 s on four [MEASURED 2026-09-26 on the test chain].
pub fn expected_search_seconds(target: &[u8; 32], hashes_per_second: f64) -> f64 {
    if !(hashes_per_second > 0.0) {
        return f64::INFINITY;
    }
    expected_attempts(target) / hashes_per_second
}

/// The check the comment above [`V1_4_ANCHOR_FLOOR`] asks for, as code.
///
/// An anchor is only ever right *relative to a measured rate*. This says how
/// many times easier than equilibrium a candidate is at that rate: the design
/// asks for 4 to 8, a value near 1 means the chain will not accelerate at all,
/// and a value below 1 means the first block is **slower** than the target
/// interval — the direction that stops the chain.
///
/// Returns `None` when the rate is not a measurement.
pub fn anchor_easing_factor(target: &[u8; 32], hashes_per_second: f64) -> Option<f64> {
    if !(hashes_per_second > 0.0) {
        return None;
    }
    // The released 90 s on purpose: this is the arithmetic of the v1.4 anchor,
    // a 90-second-era decision. It is not consensus and nothing at a v1.5
    // height reads it; a v1.5 anchor is weighed against `BLOCK_TIME_V1_5`.
    let equilibrium_seconds = BLOCK_TIME as f64;
    Some(equilibrium_seconds / expected_search_seconds(target, hashes_per_second))
}

#[cfg(test)]
mod anchor_arithmetic_tests {
    use super::*;

    /// The fleet rate this candidate was carved from [MEASURED 2026-09-26].
    const FLEET_HPS: f64 = 200_000.0;
    /// The operator's hard constraint on the first post-fork block.
    const FIRST_BLOCK_CEILING_SECONDS: f64 = 600.0;
    /// Worst HistoryStep proof measured, four threads.
    const PROOF_SECONDS: f64 = 31.0;

    #[test]
    fn the_helper_agrees_with_the_genesis_constant() {
        // 2^256 / 2^238 = 2^18.
        let attempts = expected_attempts(&GENESIS_TARGET);
        assert!((attempts - 2.0_f64.powi(18)).abs() < 1.0, "{attempts}");
    }

    /// The number in the docs: 2^21 attempts, about ten and a half seconds.
    #[test]
    fn the_candidate_asks_for_the_attempts_its_comment_claims() {
        let attempts = expected_attempts(&V1_4_MAINNET_ANCHOR_CANDIDATE);
        assert!(
            (attempts - 2_097_152.0).abs() < 1.0,
            "the candidate no longer asks for 2^21 attempts: {attempts}"
        );
        let search = expected_search_seconds(&V1_4_MAINNET_ANCHOR_CANDIDATE, FLEET_HPS);
        assert!(
            (10.0..11.0).contains(&search),
            "search at the measured fleet rate is {search:.1} s, not ~10.5"
        );
    }

    /// The design asks for four to eight times easier than equilibrium.
    #[test]
    fn the_candidate_sits_in_the_easing_band_the_design_asks_for() {
        let easing = anchor_easing_factor(&V1_4_MAINNET_ANCHOR_CANDIDATE, FLEET_HPS)
            .expect("a measured rate");
        assert!(
            (4.0..=16.0).contains(&easing),
            "easing factor is {easing:.1}x; the design argues for 4-8x and \
             anything at or below 1x stops the chain"
        );
    }

    /// The operator's constraint, at the nominal rate and down to an eighth of
    /// it. This is the assertion that would have caught a copied mainnet target.
    #[test]
    fn the_first_block_stays_under_ten_minutes_down_to_an_eighth_of_the_fleet() {
        for divisor in [1.0, 2.0, 4.0, 8.0] {
            let hps = FLEET_HPS / divisor;
            let first = expected_search_seconds(&V1_4_MAINNET_ANCHOR_CANDIDATE, hps)
                + PROOF_SECONDS;
            assert!(
                first < FIRST_BLOCK_CEILING_SECONDS,
                "at 1/{divisor} of the measured fleet the first block takes \
                 {first:.0} s, past the {FIRST_BLOCK_CEILING_SECONDS:.0} s ceiling"
            );
        }
    }

    /// The mistake the floor exists for, stated as a measurement rather than a
    /// range: the live network's own target is fifteen days per block once the
    /// GPUs are gone.
    #[test]
    fn the_live_mainnet_target_would_stall_the_chain_and_is_rejected() {
        // 2^220.62 measured; 2^220 is the nearest power of two below it, so the
        // real value is harder still.
        let live = two_pow_target(220);
        let days = expected_search_seconds(&live, FLEET_HPS) / 86_400.0;
        assert!(
            days > 3.0,
            "the premise of the floor no longer holds: {days:.1} days on the \
             whole fleet"
        );
        // And on one socket, which is what a single operator would bring.
        let socket_days = expected_search_seconds(&live, 46_700.0) / 86_400.0;
        assert!(socket_days > 14.0, "{socket_days:.1} days on one socket");
        assert!(
            !anchor_target_is_mineable(live),
            "the floor must reject the live target; it is the error that stops \
             the chain with no way back"
        );
    }

    /// The classic slip on a little-endian constant, for this exact value.
    #[test]
    fn the_candidate_reversed_is_rejected() {
        let mut reversed = V1_4_MAINNET_ANCHOR_CANDIDATE;
        reversed.reverse();
        assert!(
            !anchor_target_is_mineable(reversed),
            "a byte-reversed anchor must not pass the range check"
        );
    }

    #[test]
    fn a_rate_that_is_not_a_measurement_yields_nothing() {
        assert!(anchor_easing_factor(&GENESIS_TARGET, 0.0).is_none());
        assert!(anchor_easing_factor(&GENESIS_TARGET, -1.0).is_none());
        assert_eq!(expected_attempts(&[0u8; 32]), f64::INFINITY);
    }
}

/// `a < b` on two little-endian 256-bit integers, in a `const` context.
///
/// This is [`crate::consensus::difficulty::le256_lt`] with a `while` loop in
/// place of its `for` loop, because iterators are not available in a `const
/// fn`. The two are pinned to each other — and to an independent big-endian
/// oracle — by `tests::the_compile_time_target_order_is_the_consensus_target_order`.
///
/// Byte 0 is the least significant one here, so the derived order on
/// `[u8; 32]` answers a different question: it would reject a valid constant
/// and accept a reversed one.
const fn le256_lt_const(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut i = 32;
    while i > 0 {
        i -= 1;
        if a[i] < b[i] {
            return true;
        }
        if a[i] > b[i] {
            return false;
        }
    }
    false
}

/// This binary does not link if it carries an anchor the chain cannot mine.
///
/// `wire_limits::tests::the_pow_fork_cannot_be_armed_without_its_anchor_target`
/// proves the height and the target are armed together; nothing proved the
/// *value* of the armed one, and the cost of getting it wrong is a public
/// network that stops at its activation block and does not restart without a
/// new binary. A build failure is the cheap end of that trade.
const _: () = assert!(
    match V1_4_ANCHOR_TARGET {
        Some(target) => anchor_target_is_mineable(target),
        None => true,
    },
    "V1_4_ANCHOR_TARGET must lie in [MIN_TARGET, GENESIS_TARGET]: below it the \
     activation block can never be mined and the chain stops there for good, \
     above it that block carries a weight the difficulty ladder never issues"
);

/// The target a block at `height` carries verbatim, bypassing ASERT.
///
/// Exactly one height has one: the first block of the new proof-of-work. Every
/// other height, and every height at all while the fork is dormant, gets `None`
/// and is governed by ASERT as before.
///
/// This is deliberately not "the first few blocks": one constant, one height, one
/// discontinuity. From `activation + 1` onward ASERT resumes normally against an
/// anchor floored at the activation height (`header::asert_anchor_height`), so the
/// new regime is found by the usual mechanism rather than by a second constant
/// nobody would think to re-measure.
#[inline]
pub const fn v1_4_boundary_target(height: u64) -> Option<[u8; 32]> {
    match (V1_4_ACTIVATION_HEIGHT, V1_4_ANCHOR_TARGET) {
        (Some(activation), Some(target)) if height == activation => Some(target),
        _ => None,
    }
}

/// Whether one candidate block height is governed by the v1.3 consensus rules.
#[inline]
pub const fn v1_3_active(height: u64) -> bool {
    v1_3_active_with(height, V1_3_ACTIVATION_HEIGHT)
}

/// Testable twin of [`v1_3_active`] with the activation height injected.
#[inline]
pub(crate) const fn v1_3_active_with(height: u64, activation_height: Option<u64>) -> bool {
    matches!(activation_height, Some(activation) if height >= activation)
}

/// Maximum seconds a block timestamp may exceed local wall clock.
pub const MAX_FUTURE_DRIFT: u64 = 120;

/// Number of previous blocks used for median-time-past.
pub const MEDIAN_TIME_BLOCKS: usize = 11;

/// From [`V1_6_ACTIVATION_HEIGHT`] on, the most seconds a block's timestamp
/// may fall below its parent's: **600 s**. Below the height, the median rule
/// alone.
///
/// The bound is wider than the gap the future-drift limit allows between
/// two honest clocks (a child built on a 120 s slow clock under a parent at
/// the future limit of a 120 s fast one). Read through
/// `header::lowest_admitted_timestamp`.
pub const V1_6_PARENT_TIMESTAMP_LAG: u64 = 600;

// ---------------------------------------------------------------------------
// Block limits
// ---------------------------------------------------------------------------

/// Maximum fixed bodies decoded in one block, including system records.
///
/// This is a hard decoder/DoS cap. The consensus throughput budget is the
/// semantic block budget below: one mandatory coinbase plus 255 effective
/// page positions. A scheduled development payout consumes one of those
/// positions, leaving at most 254 physical user pages in that block.
pub const BLOCK_MAX_TXS: usize = 256;

/// Fixed input capacity of every transaction body.
pub const MAX_INPUTS: usize = 8;

/// Fixed output capacity of every transaction body.
pub const MAX_OUTPUTS: usize = 2;

/// Maximum physical non-coinbase PagedSpend pages accepted by consensus.
pub const BLOCK_MAX_USER_PAGES: usize = BLOCK_MAX_TXS - 1;

/// Maximum live user inputs accepted in one block.
pub const BLOCK_MAX_LIVE_INPUTS: usize = 1_020;

/// Maximum live user outputs accepted in one block.
pub const BLOCK_MAX_USER_OUTPUTS: usize = 510;

/// Maximum bitmap-live user action capacity accepted by consensus.
pub const BLOCK_MAX_USER_ACTIONS: usize = BLOCK_MAX_LIVE_INPUTS + BLOCK_MAX_USER_OUTPUTS;

/// Maximum accepted live action count across system and user bodies.
pub const BLOCK_MAX_ACTIONS: usize = BLOCK_MAX_USER_ACTIONS + 1;

/// Maximum number of distinct dense state segments a block may make resident.
/// This is an availability/DoS bound and is checked before segment preload.
pub const BLOCK_MAX_DISTINCT_SEGMENTS: usize = 256;

// ---------------------------------------------------------------------------
// HistoryStep classes
// ---------------------------------------------------------------------------

/// The two launch proof classes, indexed by effective page positions.
/// Physical user pages count one each and a live development payout counts
/// one; the primary coinbase is excluded. Counts through 25 use B25 and
/// 26 through 255 use B255. Logical groups/capsules never select the class.
pub const BLOCK_PAGE_CLASS_TIERS: [usize; 2] = [25, 255];

/// Smallest tier in `tiers` holding `count`, or None past the top tier.
#[inline]
fn class_tier_for(tiers: &[usize], count: usize) -> Option<usize> {
    tiers.iter().copied().find(|&tier| tier >= count)
}

/// Proof class tier for a block's effective page-position count.
#[inline]
pub fn block_page_class_tier(page_count: usize) -> Option<usize> {
    class_tier_for(&BLOCK_PAGE_CLASS_TIERS, page_count)
}

/// Live-input (spend) capacity of a proof class: what the class's per-input
/// proof structures are padded to. Capped by the semantic
/// block budget, which admits the tier mix only up to the global
/// live-input maximum.
#[inline]
pub fn block_class_spend_capacity(user_tier: usize) -> usize {
    (user_tier * MAX_INPUTS).min(BLOCK_MAX_LIVE_INPUTS)
}

/// Live user-output capacity of one proof class.
#[inline]
pub fn block_class_output_capacity(user_tier: usize) -> usize {
    (user_tier * MAX_OUTPUTS).min(BLOCK_MAX_USER_OUTPUTS)
}

/// Maximum exact-state touched surface across system and user bodies.
#[inline]
pub fn block_class_touched_capacity(user_tier: usize) -> usize {
    block_class_spend_capacity(user_tier) + block_class_output_capacity(user_tier) + 1
}

/// Spend capacity of the proof class holding a block with the given physical
/// page count, or None past the tier table.
#[inline]
pub fn block_class_spend_capacity_for_page_count(page_count: usize) -> Option<usize> {
    block_page_class_tier(page_count).map(block_class_spend_capacity)
}

/// Page positions held by the small class of the v1.3 matrices.
///
/// One less than at launch. The page given up returns no terminal bytes —
/// the terminal is a function of the class *shape*, and B24 and B25 pack
/// into the same one — it returns circuit rows, which is what the second
/// epoch anchor spends. It is never read below [`V1_3_ACTIVATION_HEIGHT`].
pub const V1_3_TIER_SMALL: usize = 24;

/// The class ladder in force at `height`.
///
/// [`BLOCK_PAGE_CLASS_TIERS`] is the ladder of the matrices this binary
/// carries and is what the proof side builds against today. Admission that
/// has to judge blocks proved by another pack asks this instead. With the
/// v1.3 clock at `None` it answers the launch ladder at every height.
#[inline]
pub const fn block_page_class_tiers_at_height(height: u64) -> [usize; 2] {
    block_page_class_tiers_at_activation(height, V1_3_ACTIVATION_HEIGHT)
}

/// Testable twin of [`block_page_class_tiers_at_height`] with the schedule
/// injected.
#[inline]
pub const fn block_page_class_tiers_at_activation(
    height: u64,
    activation_height: Option<u64>,
) -> [usize; 2] {
    HistoryStepPackGeneration::at_activation(height, activation_height).tiers()
}

/// Proof class tier for a block's effective page-position count, under the
/// ladder in force at the block's own height.
#[inline]
pub fn block_page_class_tier_at_height(page_count: usize, height: u64) -> Option<usize> {
    block_page_class_tier_at_activation(page_count, height, V1_3_ACTIVATION_HEIGHT)
}

/// Testable twin of [`block_page_class_tier_at_height`] with the schedule
/// injected.
#[inline]
pub fn block_page_class_tier_at_activation(
    page_count: usize,
    height: u64,
    activation_height: Option<u64>,
) -> Option<usize> {
    class_tier_for(
        &block_page_class_tiers_at_activation(height, activation_height),
        page_count,
    )
}

/// Which matrix pack — which *relation* — a block belongs to.
///
/// The v1.3 upgrade changes the relation itself: the small class holds 24
/// page positions instead of 25, the recursive boundary carries a second
/// epoch anchor, and the recursion root travels in the public IO instead of
/// being pinned as this chain's genesis. None of that is expressible in one
/// set of matrices, so a block below the activation height was proved
/// against the launch pack and is only ever verifiable against the launch
/// pack — for ever, whatever the tip is.
///
/// One binary therefore carries **both relations** and picks by the block's
/// own height, never by its tip. Everything the two generations disagree
/// about is a method on this enum, so that the disagreement is enumerable
/// rather than scattered: a reader sees the whole of what the fork changes by
/// reading the methods below. The pre-fork answers are the constants the
/// chain launched with, and a `V1` answer never changes.
///
/// v1.2 is deliberately not a generation. It raised the terminal byte cap and
/// changed a wire encoding, neither of which touches a matrix; the chain
/// crossed it on the pack it already had.
///
/// v1.5 is the third generation: its classes are proved at m = 23 and m = 25
/// instead of 22 and 24, and its relation carries the client slot. It keeps
/// the v1.3 ladder, boundary and recursion root.
///
/// v1.6 is the fourth: its client slot carries a recursive batch of client
/// proofs (the batch arm) instead of one client proof. Its relation is
/// written; its batch class, its pack and its native rules are not yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HistoryStepPackGeneration {
    /// The relation the chain has run on since block one.
    V1,
    /// The relation that starts at [`V1_3_ACTIVATION_HEIGHT`].
    V1_3,
    /// The relation that starts at [`V1_5_ACTIVATION_HEIGHT`].
    V1_5,
    /// The relation that starts at [`V1_6_ACTIVATION_HEIGHT`].
    V1_6,
}

impl HistoryStepPackGeneration {
    /// The generation that governs `height`, under the fixed schedule.
    #[inline]
    pub const fn at_height(height: u64) -> Self {
        Self::at_full_schedule(
            height,
            V1_3_ACTIVATION_HEIGHT,
            V1_5_ACTIVATION_HEIGHT,
            V1_6_ACTIVATION_HEIGHT,
        )
    }

    /// Testable twin with all three clocks injected. The latest clock wins: a
    /// height at or above the v1.6 activation is v1.6 whatever the earlier
    /// clocks say; below it (or with v1.6 dormant) this is [`Self::at_schedule`].
    #[inline]
    pub const fn at_full_schedule(
        height: u64,
        v1_3_activation: Option<u64>,
        v1_5_activation: Option<u64>,
        v1_6_activation: Option<u64>,
    ) -> Self {
        if v1_6_active_with(height, v1_6_activation) {
            Self::V1_6
        } else {
            Self::at_schedule(height, v1_3_activation, v1_5_activation)
        }
    }

    /// Testable twin with the v1.3 clock injected and v1.5 dormant. Production
    /// always reads the fixed clocks; this exists so the launch and v1.3
    /// relations can be exercised across their boundary while the real clock
    /// stays dormant.
    #[inline]
    pub const fn at_activation(height: u64, activation_height: Option<u64>) -> Self {
        Self::at_schedule(height, activation_height, None)
    }

    /// Testable twin with the v1.3 and v1.5 clocks injected and v1.6 dormant.
    /// The later clock wins: a height at or above the v1.5 activation is v1.5
    /// whatever the v1.3 clock says.
    #[inline]
    pub const fn at_schedule(
        height: u64,
        v1_3_activation: Option<u64>,
        v1_5_activation: Option<u64>,
    ) -> Self {
        if v1_5_active_with(height, v1_5_activation) {
            Self::V1_5
        } else if v1_3_active_with(height, v1_3_activation) {
            Self::V1_3
        } else {
            Self::V1
        }
    }

    /// The class ladder this generation's matrices were built for. v1.5 keeps
    /// the v1.3 ladder: the classes grow in rows, not in pages.
    #[inline]
    pub const fn tiers(self) -> [usize; 2] {
        match self {
            Self::V1 => BLOCK_PAGE_CLASS_TIERS,
            Self::V1_3 | Self::V1_5 | Self::V1_6 => [V1_3_TIER_SMALL, BLOCK_PAGE_CLASS_TIERS[1]],
        }
    }

    /// Outer dimension `m` (rows and columns are `2^m`) of each class,
    /// indexed like [`Self::tiers`].
    ///
    /// v1.5 moves both classes up by one: the client arm and its share of the
    /// Link carrier (~0.47 M rows, M2 note §14) take the small class past
    /// 2^22 and the large one past 2^24.
    ///
    /// v1.6 keeps them: its relation (the batch slot in place of the client
    /// slot) has 5 416 876 rows in the small class (2^23) and 17 604 564 in
    /// the large one (2^25), 233 505 more than v1.5 in each (rows gate,
    /// measured on honest witnesses, both profiles).
    #[inline]
    pub const fn class_ms(self) -> [usize; 2] {
        match self {
            Self::V1 | Self::V1_3 => [22, 24],
            Self::V1_5 | Self::V1_6 => [23, 25],
        }
    }

    /// Whether this generation's relation carries the client slot: the client
    /// arm, its Link role and its public-IO lanes. Only v1.5 does.
    #[inline]
    pub const fn carries_client_slot(self) -> bool {
        matches!(self, Self::V1_5)
    }

    /// Whether this generation's client slot carries a recursive batch of
    /// client proofs (the batch arm) instead of one client proof. Only v1.6
    /// does, and never together with [`Self::carries_client_slot`].
    #[inline]
    pub const fn carries_batch_slot(self) -> bool {
        matches!(self, Self::V1_6)
    }

    /// Page positions held by this generation's small class.
    #[inline]
    pub const fn small_tier(self) -> usize {
        self.tiers()[0]
    }

    /// Page positions held by this generation's large class. The same in both,
    /// and named rather than indexed so a reader never has to count.
    #[inline]
    pub const fn large_tier(self) -> usize {
        self.tiers()[1]
    }

    /// `Block128` lanes in this generation's recursive boundary.
    ///
    /// Ten at launch; twelve from v1.3, the two added ones carrying the
    /// previous epoch anchor. This is the width of the accumulator wherever it
    /// is encoded: public IO, in-circuit wires, the terminal wire frame.
    #[inline]
    pub const fn chain_accumulator_lanes(self) -> usize {
        match self {
            Self::V1 => 10,
            Self::V1_3 | Self::V1_5 | Self::V1_6 => 12,
        }
    }

    /// Public-IO lanes naming the boundary the recursion starts from, or zero
    /// when the relation pins this chain's genesis as constants instead.
    ///
    /// v1.3 carries the root — the accumulator lanes plus the two block-id
    /// lanes of the header that produced it — because its own recursion starts
    /// at the activation height, not at genesis.
    #[inline]
    pub const fn recursion_root_lanes(self) -> usize {
        match self {
            Self::V1 => 0,
            Self::V1_3 | Self::V1_5 | Self::V1_6 => self.chain_accumulator_lanes() + 2,
        }
    }

    /// Whether a live user page may bind either of two accepted epoch anchors.
    ///
    /// K = 1 at launch: one anchor, and a transaction built one block before a
    /// boundary had 90 seconds to be mined. K = 2 from v1.3.
    #[inline]
    pub const fn binds_two_epoch_anchors(self) -> bool {
        matches!(self, Self::V1_3 | Self::V1_5 | Self::V1_6)
    }

    /// Whether the recursion root travels in the public IO.
    #[inline]
    pub const fn carries_recursion_root(self) -> bool {
        self.recursion_root_lanes() != 0
    }
}

/// The height of the header that roots the HistoryStep relation proving a
/// block at `height`: genesis for the launch relation, the block before the
/// activation height for a relation that starts there (the root the node
/// derives from the branch's own headers). A terminal at `height` proves the
/// blocks above that root and **nothing at or below it** (review I1): a
/// suffix whose base lies below the root needs the root's own terminal for
/// the blocks up to it.
#[inline]
pub const fn history_step_relation_root_height(height: u64) -> u64 {
    history_step_relation_root_height_with_v1_6(
        height,
        V1_3_ACTIVATION_HEIGHT,
        V1_5_ACTIVATION_HEIGHT,
        V1_6_ACTIVATION_HEIGHT,
    )
}

/// Testable twin of [`history_step_relation_root_height`] with all three
/// clocks injected: a v1.6 relation is rooted at the block before the v1.6
/// height; below it (or with v1.6 dormant) this is
/// [`history_step_relation_root_height_with`].
#[inline]
pub const fn history_step_relation_root_height_with_v1_6(
    height: u64,
    v1_3_activation: Option<u64>,
    v1_5_activation: Option<u64>,
    v1_6_activation: Option<u64>,
) -> u64 {
    match v1_6_activation {
        Some(activation) if height >= activation => activation.saturating_sub(1),
        _ => history_step_relation_root_height_with(height, v1_3_activation, v1_5_activation),
    }
}

/// Testable twin of [`history_step_relation_root_height`] with the v1.3 and
/// v1.5 clocks injected and v1.6 dormant.
#[inline]
pub const fn history_step_relation_root_height_with(
    height: u64,
    v1_3_activation: Option<u64>,
    v1_5_activation: Option<u64>,
) -> u64 {
    let activation = match HistoryStepPackGeneration::at_schedule(
        height,
        v1_3_activation,
        v1_5_activation,
    ) {
        HistoryStepPackGeneration::V1 => None,
        HistoryStepPackGeneration::V1_3 => v1_3_activation,
        HistoryStepPackGeneration::V1_5 => v1_5_activation,
        // `at_schedule` never answers v1.6: its own clock is dormant here.
        HistoryStepPackGeneration::V1_6 => None,
    };
    match activation {
        Some(activation) => activation.saturating_sub(1),
        None => 0,
    }
}

const _: () = assert!(
    V1_3_TIER_SMALL < BLOCK_PAGE_CLASS_TIERS[0],
    "the v1.3 small class gives up a page position, it never adds one"
);

/// Number of blocks for the transaction replay-protection epoch.
///
/// This is a separate protocol clock from ASERT's short difficulty epoch.
///
/// JETSAM CHANGE: 32, down from upstream's 144, so that the wall-clock epoch
/// stays at 48 minutes at 90 s blocks (144 × 20 s = 32 × 90 s = 2880 s) and a
/// day still divides into whole epochs: 960 / 32 = 30, exactly as upstream had
/// 4320 / 144 = 30. Leaving it at 144 would make the daily payout interval a
/// non-multiple of the epoch and break the daily-payout anchor invariant, which
/// `development_allocation` now asserts on both of its cadences.
pub const TX_EPOCH_BLOCKS: u64 = 32;

const _: () = assert!(
    (24_u64 * 60 * 60 / BLOCK_TIME).is_multiple_of(TX_EPOCH_BLOCKS),
    "one day must divide into whole transaction epochs"
);

/// And on the v1.5 interval: 480 / 32 = 15 epochs a day, each 96 minutes. The
/// epoch is counted in blocks, so it doubles in wall-clock at the v1.5 height;
/// what has to survive is the whole-epoch day the payout anchors rely on.
const _: () = assert!(
    (24_u64 * 60 * 60 / BLOCK_TIME_V1_5).is_multiple_of(TX_EPOCH_BLOCKS),
    "one v1.5 day must divide into whole transaction epochs"
);

const _: () = assert!(
    TX_EPOCH_BLOCKS == jetsam_tx::TX_EPOCH_BLOCKS,
    "jetsam_chain TX_EPOCH_BLOCKS must equal jetsam_tx"
);

// ---------------------------------------------------------------------------
// Finality
// ---------------------------------------------------------------------------

/// Consensus hard-finality depth.
///
/// Reorgs that would change the finalized prefix are rejected by fork choice.
/// This depth is fixed by the public-network consensus profile.
///
/// JETSAM CHANGE: 8, down from upstream's 18. With BLOCK_TIME raised from 20 s
/// to 90 s, keeping 18 would push wall-clock finality from 6 to 27 minutes —
/// too slow for an exchange. 8 blocks × 90 s ≈ 12 minutes.
pub const CONSENSUS_FINALITY_DEPTH: u64 = 8;

/// Undo-log retention depth for local shallow reorg recovery and incremental
/// finalized-state snapshot generation.
///
/// This is intentionally separate from consensus finality. Retention may be
/// tuned for operational needs; it must not silently define finality.
/// Two finality windows let the snapshot publisher advance from its preceding
/// finalized generation without rescanning the complete live state.
pub const UNDO_RETENTION_DEPTH: u64 = CONSENSUS_FINALITY_DEPTH * 2;

/// Authenticated recent-suffix depth for normal catch-up and reorganization.
///
/// This remains equal to consensus finality. Local nodes may retain additional
/// complete bundles for serving through `RETAINED_BLOCK_SERVING_DEPTH`, but a
/// cold snapshot still authenticates and applies only this suffix. Undo
/// metadata has its own operational window; headers remain permanent.
pub const RECENT_BLOCK_RETENTION_DEPTH: u64 = CONSENSUS_FINALITY_DEPTH;

/// Local full-block serving window for bounded fork recovery.
///
/// This is deliberately not a finality or snapshot parameter.  Nodes still
/// authenticate and apply the same `RECENT_BLOCK_RETENTION_DEPTH` compact
/// suffix, while retaining a
/// bounded set of older complete bundles for peers recovering a non-final
/// fork.  In the worst automatically recoverable case the receiver may need
/// `CONSENSUS_FINALITY_DEPTH` replacement blocks below its tip plus
/// `RECENT_BLOCK_RETENTION_DEPTH` blocks above it before the remote snapshot
/// boundary is itself ahead.  Six further blocks cover movement while the
/// oldest bundles are requested.  None of these additional bundles are part
/// of cold snapshot sync.
pub const RETAINED_BLOCK_SERVING_DEPTH: u64 =
    CONSENSUS_FINALITY_DEPTH + RECENT_BLOCK_RETENTION_DEPTH + 6;

/// A5-7: how many blocks a node keeps the body of a bridge **deposit block**
/// (one with a group V4 classifies as a deposit, above
/// `BRIDGE_DEPOSITS_FROM_HEIGHT`), served by `getDepositBlock` long after
/// `RETAINED_BLOCK_SERVING_DEPTH` and the body objects' window: 14 days of
/// 180-second blocks.
///
/// A deposit is proven from its whole block (the relayer's checkpoint, the
/// claim program), and its root may become claimable late: 24 h of the
/// contract's slow path (`D_SLOW`) after its checkpoint, plus the contract's
/// pauses (at most 48 h each and 96 h per 30 days), i.e. up to five days;
/// the nine further days leave an operator the time to bring a stopped
/// relayer back, re-prove a branch, or claim a deposit directly.
///
/// Operational, not consensus: it never decides a block's validity, and it
/// may be raised without a fork. Bounded: at most one body per block, so
/// 6 720 bodies of at most `MAX_V1_7_BLOCK_BYTES` (about 0.9 GB) in the
/// worst case of every block being a full deposit block for 14 days.
pub const BRIDGE_DEPOSIT_BODY_RETENTION_DEPTH: u64 = 14 * 24 * 60 * 60 / BLOCK_TIME_V1_5;

// At least D_SLOW and one longest pause, and more than every other window.
const _: () = assert!(BRIDGE_DEPOSIT_BODY_RETENTION_DEPTH * BLOCK_TIME_V1_5 >= (24 + 48) * 3_600);
const _: () = assert!(BRIDGE_DEPOSIT_BODY_RETENTION_DEPTH > RETAINED_BLOCK_SERVING_DEPTH);

/// Number of hard-finalized block headers used for the state-expansion trigger.
///
/// Expansion requires a strict majority of this complete window to be at or
/// above 75% occupancy. With an even window, a 9/9 tie does not expand; at
/// least 10 of 18 finalized headers must meet the threshold.
///
/// JETSAM CHANGE: pinned to 18 explicitly instead of aliasing
/// `CONSENSUS_FINALITY_DEPTH`. Upstream tied the two together, so lowering
/// finality from 18 to 8 — done here purely to keep wall-clock finality near
/// 12 minutes at 90 s blocks — would silently have changed the state-expansion
/// rule from 10-of-18 to 5-of-8, deciding expansion on a sample less than half
/// the size. The two constants answer unrelated questions: how deep a reorg may
/// go, and how much evidence justifies growing the state domain. Only the first
/// one was meant to change.
pub const EXPANSION_WINDOW: u64 = 18;

/// Oldest parent-relative header depth needed to validate state expansion.
///
/// For parent height `H`, the finalized window ends at
/// `H - CONSENSUS_FINALITY_DEPTH` and contains `EXPANSION_WINDOW` headers, so
/// its oldest member is `H - EXPANSION_HEADER_LOOKBACK`.
pub const EXPANSION_HEADER_LOOKBACK: u64 = CONSENSUS_FINALITY_DEPTH + EXPANSION_WINDOW - 1;

const _: () = assert!(EXPANSION_WINDOW > 0, "expansion window must be non-zero");

// ---------------------------------------------------------------------------
// Slot state
// ---------------------------------------------------------------------------

/// Initial `log_slots` at genesis: 2^24 = 16,777,216 slots.
pub const LOG_SLOTS_GENESIS: u32 = 24;

/// Maximum `log_slots`: 2^32 = 4,294,967,296 slots.
pub const LOG_SLOTS_MAX: u32 = 32;

/// Each segment holds 2^LOG_SEGMENT_SIZE slots.
pub const LOG_SEGMENT_SIZE: u32 = 16;

const _: () = assert!(
    LOG_SEGMENT_SIZE as usize == crate::fri_state::LOG_SEGMENT_SIZE,
    "consensus and state segment geometry must match"
);

/// Fraction of current capacity that triggers expansion (numerator/denominator).
/// When `active_slot_count * EXPAND_DENOM >= 2^log_slots * EXPAND_NUM`, expand.
pub const EXPAND_NUM: u64 = 3; // 75 %
pub const EXPAND_DENOM: u64 = 4;

// ---------------------------------------------------------------------------
// PoW
// ---------------------------------------------------------------------------

/// Genesis difficulty target = 2^238.
///
/// Calibrated to roughly the same wall-clock genesis solve time as the previous
/// difficulty floor, using production Poseidon2b PoW on the current 12-core laptop:
///   measured parallel Poseidon2b PoW ≈ 186 KH/s
///   avg_nonces = 2^(256-238) = 2^18 = 262,144
///   time = 262K / 186K ≈ 1.4s
///
/// LE 256-bit layout: byte 29 = 0x40 (bit 238 = bit 6 of byte 29).
/// Bytes 30-31 = 0x00 so the target value equals 2^238.
///
/// This is the minimum allowed difficulty floor. ASERT may only move harder.
/// Halved difficulty (2^237 -> 2^238 target, owner decision 2026-07-13) so
/// young-network block discovery is twice as fast; ASERT converges to
/// BLOCK_TIME either way.
pub const GENESIS_TARGET: [u8; 32] = {
    let mut t = [0u8; 32];
    t[29] = 0x40; // bit 6 of byte 29 -> 2^(8*29+6) = 2^238
    t
};

/// Minimum allowed target (maximum difficulty). Theoretical floor.
pub const MIN_TARGET: [u8; 32] = {
    let mut t = [0u8; 32];
    t[0] = 1;
    t
};

/// Maximum allowed target (minimum difficulty = trivially satisfied).
pub const MAX_TARGET: [u8; 32] = [0xFF; 32];

// ---------------------------------------------------------------------------
// DA retention
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

/// Precision: 1 JTM = 1_000_000 μJTM.
pub const MICRO_PER_JTM: u64 = 1_000_000;

/// Starting block reward: 50 JTM.
pub const BASE_REWARD_MICRO: u64 = 50 * MICRO_PER_JTM;

// ---------------------------------------------------------------------------
// JETSAM CHANGE — height-based halving under a hard cap
// ---------------------------------------------------------------------------
//
// Upstream halved on state expansion (`log_slots += 1` at 75% occupancy) and
// floored the reward at 1 JTM forever. That floor is why upstream has no
// maximum supply: on a network that never reaches ~12.6M occupied slots the
// halving never fires at all, so emission stays at 50/block indefinitely —
// about 78.8M per year, unbounded. `FLOOR_REWARD_MICRO_JTM` is deliberately
// removed; emission reaches exactly zero.
//
// Schedule at BLOCK_TIME = 90 s (28 800 blocks/month):
//
//   height          0 →      28 800   50      JTM   (1 month)
//   height     28 800 →     172 800   25      JTM   (to 6 months)
//   height    172 800 →     831 800   12.5    JTM
//   height    831 800 →   1 490 800   6.25    JTM
//   height  1 490 800 →   2 149 800   3.125   JTM
//   height  2 149 800 →   2 808 800   1.5625  JTM
//   height  2 808 800 →   3 467 664   0.78125 JTM
//   height  3 467 664 →         ...   0       (≈9.89 years)
//
// A naive final boundary at 3 467 800 would sum to 21 000 106.25 JTM over the
// heights that carry a coinbase (h ≥ 1; genesis has none) — 136 final-tier
// blocks over the cap. `EMISSION_END_HEIGHT` trims exactly those blocks, so
// the schedule sums to the cap BY HEIGHT and consensus needs no cumulative
// issuance counter. See `emission::total_emission_is_exactly_the_cap`.

/// Hard cap on total issuance, in μJTM. Enforced in consensus through
/// [`EMISSION_END_HEIGHT`]: the height schedule alone sums to exactly this cap.
pub const MAX_SUPPLY_MICRO: u128 = 21_000_000 * MICRO_PER_JTM as u128;

/// First halving: one month after genesis.
pub const H1_HEIGHT: u64 = 28_800;

/// Second halving: six months after genesis.
pub const H2_HEIGHT: u64 = 172_800;

/// Interval between the remaining halvings (H3 … H7).
pub const HALVING_INTERVAL: u64 = 659_000;

/// Number of halvings. Reaching this one ends emission entirely.
pub const HALVING_COUNT: u32 = 7;

/// First height with zero subsidy — the seventh (final) halving boundary.
///
/// The naive schedule would end the last 0.78125-JTM tier at
/// `H2_HEIGHT + 5 × HALVING_INTERVAL` = 3 467 800, but summed over the heights
/// that actually carry a coinbase (h ≥ 1 — genesis has none) that pays
/// 21 000 106.25 JTM: 106.25 JTM, exactly 136 final-tier blocks, over the cap.
/// The boundary is therefore derived by trimming the excess off the final
/// tier, making the end of emission exact BY HEIGHT with no cumulative-issuance
/// state: `Σ block_reward(h) for h ≥ 1` equals [`MAX_SUPPLY_MICRO`] exactly
/// (verified block-by-block in `emission::total_emission_is_exactly_the_cap`).
pub const EMISSION_END_HEIGHT: u64 = {
    let final_tier_reward = (BASE_REWARD_MICRO >> (HALVING_COUNT - 1)) as u128;
    // What the naive schedule pays over h ∈ [1, H2 + 5×INTERVAL).
    let naive_total: u128 = (H1_HEIGHT - 1) as u128 * BASE_REWARD_MICRO as u128
        + (H2_HEIGHT - H1_HEIGHT) as u128 * (BASE_REWARD_MICRO >> 1) as u128
        + HALVING_INTERVAL as u128
            * ((BASE_REWARD_MICRO >> 2) as u128
                + (BASE_REWARD_MICRO >> 3) as u128
                + (BASE_REWARD_MICRO >> 4) as u128
                + (BASE_REWARD_MICRO >> 5) as u128
                + final_tier_reward);
    let excess = naive_total - MAX_SUPPLY_MICRO;
    assert!(
        excess % final_tier_reward == 0,
        "the schedule overshoot must be a whole number of final-tier blocks"
    );
    H2_HEIGHT + 5 * HALVING_INTERVAL - (excess / final_tier_reward) as u64
};

const _: () = assert!(
    H1_HEIGHT < H2_HEIGHT,
    "halving boundaries must be strictly increasing"
);

const _: () = assert!(
    H2_HEIGHT + (HALVING_COUNT as u64 - 3) * HALVING_INTERVAL < EMISSION_END_HEIGHT,
    "the emission end must come after the last halving that pays"
);

// ---------------------------------------------------------------------------
// Height-tagged coinbase creation ids
// ---------------------------------------------------------------------------

/// High-bit tag marking a coinbase mint's `creation_id`.
///
/// Coinbase outputs store `creation_id = COINBASE_CREATION_TAG | mint_height`.
/// Normal mints use the monotone `alloc_counter` namespace, which consensus
/// keeps strictly below `2^63` (allocation fails closed at the namespace
/// boundary), so the two id spaces can never collide. Exactly one live
/// coinbase output exists per block (canonical coinbase bitmap), so tagged
/// ids stay unique per chain history.
pub const COINBASE_CREATION_TAG: u64 = 1 << 63;

/// True when a `creation_id` names a coinbase mint.
#[inline]
pub const fn is_coinbase_creation_id(creation_id: u64) -> bool {
    creation_id & COINBASE_CREATION_TAG != 0
}

/// The tagged `creation_id` of the unique coinbase output minted at `height`.
#[inline]
pub const fn coinbase_creation_id(height: u64) -> u64 {
    COINBASE_CREATION_TAG | height
}

/// Mint height encoded in a tagged coinbase `creation_id`.
#[inline]
pub const fn coinbase_creation_height(creation_id: u64) -> u64 {
    creation_id & !COINBASE_CREATION_TAG
}

/// Whether a live slot's creation id can exist at one authenticated chain
/// boundary. User outputs are bounded by the monotone allocator; coinbase
/// outputs occupy the disjoint tagged namespace and are bounded by mint
/// height instead.
pub const fn creation_id_within_boundary(
    creation_id: u64,
    alloc_counter: u64,
    height: u64,
) -> bool {
    if is_coinbase_creation_id(creation_id) {
        coinbase_creation_height(creation_id) <= height
    } else {
        creation_id <= alloc_counter
    }
}

// ---------------------------------------------------------------------------
// Slot allocator PRNG
// ---------------------------------------------------------------------------
// splitmix64 constants are embedded in jetsam_chain::consensus::allocator.
// No separate params needed — the algorithm uses fixed Weyl/mixing constants.

// ---------------------------------------------------------------------------
// Fee policy
// ---------------------------------------------------------------------------

/// Base minimum fee in μJTM per non-coinbase transaction.
pub const MIN_FEE_BASE: u64 = 5_000; // 0.005 JTM

/// Small anti-DoS fee charged per live input verified by a transaction.
///
/// Inputs do not grow chain state, so this intentionally stays much lower than
/// the output fee. It keeps very large-input transactions from becoming free
/// relay/prover spam without penalising useful state-shrinking transactions.
pub const FEE_PER_INPUT: u64 = 100; // 0.0001 JTM per input

/// Fee charged per live output created by a transaction.
///
/// Outputs are the main user-visible driver of fee because they create UTXOs and
/// may increase state pressure. The 1-input/2-output low-pressure send remains
/// at the historical 9_000 μJTM baseline together with state-growth burn.
pub const FEE_PER_OUTPUT: u64 = 700; // 0.0007 JTM per output

/// Base fee charged per net-new live UTXO slot at low occupancy.
/// This state-growth component is burned by consensus.
pub const STATE_GROWTH_FEE_BASE: u64 = 2_500; // 0.0025 JTM per net-new slot

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_block_caps_are_exact() {
        assert_eq!(BLOCK_MAX_TXS, 256);
        assert_eq!(BLOCK_MAX_USER_PAGES, 255);
        assert_eq!(MAX_INPUTS, 8);
        assert_eq!(MAX_OUTPUTS, 2);
        assert_eq!(BLOCK_MAX_LIVE_INPUTS, 1_020);
        assert_eq!(BLOCK_MAX_USER_OUTPUTS, 510);
        assert_eq!(BLOCK_MAX_USER_ACTIONS, 1_530);
        assert_eq!(BLOCK_MAX_ACTIONS, 1_531);
    }

    #[test]
    fn history_step_page_classes_are_exact() {
        assert_eq!(BLOCK_PAGE_CLASS_TIERS, [25, 255]);
        assert_eq!(block_page_class_tier(0), Some(25));
        assert_eq!(block_page_class_tier(25), Some(25));
        assert_eq!(block_page_class_tier(26), Some(255));
        assert_eq!(block_page_class_tier(255), Some(255));
        assert_eq!(block_page_class_tier(256), None);
        assert_eq!(block_class_spend_capacity(255), BLOCK_MAX_LIVE_INPUTS);
        assert_eq!(block_class_output_capacity(255), BLOCK_MAX_USER_OUTPUTS);
        assert_eq!(block_class_touched_capacity(255), 1_531);
    }

    #[test]
    fn creation_id_boundary_uses_disjoint_user_and_coinbase_bounds() {
        assert!(creation_id_within_boundary(9, 9, 7));
        assert!(!creation_id_within_boundary(10, 9, 7));
        assert!(creation_id_within_boundary(coinbase_creation_id(7), 0, 7));
        assert!(!creation_id_within_boundary(
            coinbase_creation_id(8),
            u64::MAX,
            7,
        ));
    }

    #[test]
    fn transaction_epoch_is_not_asert_epoch() {
        assert_eq!(TX_EPOCH_BLOCKS, 32); // JETSAM: 48 min at 90s blocks
        assert_ne!(TX_EPOCH_BLOCKS, EPOCH_LENGTH);
    }

    /// The fourth clock counts from its own height, and a dormant clock
    /// governs no height at all.
    #[test]
    fn the_v1_5_clock_counts_from_its_own_height() {
        assert!(!v1_5_active_with(30_719, Some(30_720)));
        assert!(v1_5_active_with(30_720, Some(30_720)));
        assert!(v1_5_active_with(30_721, Some(30_720)));
        for height in [0, 1, 30_720, 700_800, u64::MAX] {
            assert!(!v1_5_active_with(height, None));
        }
    }

    /// The interval is the one in force at the block's own height: 90 s below
    /// the v1.5 height, 180 s from it on, 90 s everywhere while it is dormant.
    /// The halflife stays 540 s in seconds on both sides (decision D1).
    #[test]
    fn the_block_interval_follows_the_v1_5_clock() {
        const J: u64 = 30_720;
        assert_eq!(block_time_at_with(0, Some(J)), 90);
        assert_eq!(block_time_at_with(J - 1, Some(J)), 90);
        assert_eq!(block_time_at_with(J, Some(J)), 180);
        assert_eq!(block_time_at_with(J + 1, Some(J)), 180);
        assert_eq!(block_time_at_with(u64::MAX, Some(J)), 180);
        for height in [0, 1, J, 700_800, u64::MAX] {
            assert_eq!(block_time_at_with(height, None), BLOCK_TIME);
            assert_eq!(halflife_at_with(height, None), HALFLIFE);
            assert_eq!(halflife_at_with(height, Some(J)), 540);
        }
        assert_eq!(HALFLIFE, 540);
        assert_eq!(HALFLIFE_V1_5, 540);
        // Production reads the profile's clock and nothing else.
        for height in [0, 1, 24_846, 30_720, 700_800] {
            assert_eq!(
                block_time_at(height),
                block_time_at_with(height, V1_5_ACTIVATION_HEIGHT)
            );
            assert_eq!(
                halflife_at(height),
                halflife_at_with(height, V1_5_ACTIVATION_HEIGHT)
            );
        }
    }

    /// The pack generation is a function of the block's own height and the
    /// schedule, and of nothing else. Under a dormant clock every height is
    /// the launch generation.
    #[test]
    fn the_pack_generation_is_chosen_by_the_blocks_own_height() {
        use HistoryStepPackGeneration::{V1, V1_3};
        const ACTIVATION: u64 = 42;

        assert_eq!(HistoryStepPackGeneration::at_activation(0, Some(ACTIVATION)), V1);
        assert_eq!(HistoryStepPackGeneration::at_activation(41, Some(ACTIVATION)), V1);
        assert_eq!(HistoryStepPackGeneration::at_activation(42, Some(ACTIVATION)), V1_3);
        assert_eq!(HistoryStepPackGeneration::at_activation(43, Some(ACTIVATION)), V1_3);
        assert_eq!(
            HistoryStepPackGeneration::at_activation(u64::MAX, Some(ACTIVATION)),
            V1_3
        );
        for height in [0, 1, 4_004, 8450, u64::MAX] {
            assert_eq!(HistoryStepPackGeneration::at_activation(height, None), V1);
            assert!(!v1_3_active_with(height, None));
        }
    }

    /// Everything the fork changes, enumerated: what `V1` answers is what the
    /// chain launched with, and it is what every height answers while the
    /// clock is dormant.
    #[test]
    fn the_launch_generation_answers_the_launch_constants() {
        let v1 = HistoryStepPackGeneration::V1;
        assert_eq!(v1.tiers(), BLOCK_PAGE_CLASS_TIERS);
        assert_eq!(v1.tiers(), [25, 255]);
        assert_eq!(v1.small_tier(), 25);
        assert_eq!(v1.large_tier(), 255);
        assert_eq!(v1.chain_accumulator_lanes(), 10);
        assert_eq!(v1.recursion_root_lanes(), 0);
        assert!(!v1.binds_two_epoch_anchors());
        assert!(!v1.carries_recursion_root());

        let v1_3 = HistoryStepPackGeneration::V1_3;
        assert_eq!(v1_3.tiers(), [V1_3_TIER_SMALL, 255]);
        assert_eq!(v1_3.tiers(), [24, 255]);
        assert_eq!(v1_3.small_tier(), 24);
        assert_eq!(v1_3.large_tier(), v1.large_tier());
        assert_eq!(v1_3.chain_accumulator_lanes(), 12);
        assert_eq!(v1_3.recursion_root_lanes(), 14);
        assert!(v1_3.binds_two_epoch_anchors());
        assert!(v1_3.carries_recursion_root());
    }

    /// v1.5 is the third relation. It is chosen by the fourth clock, at the
    /// block's own height, over v1.3 and over launch; a dormant v1.5 clock
    /// leaves the v1.3 schedule exactly as it was.
    #[test]
    fn the_v1_5_generation_is_chosen_by_the_blocks_own_height() {
        use HistoryStepPackGeneration::{V1, V1_3, V1_5};
        let (v1_3, v1_5) = (Some(17_750), Some(30_720));
        let at = |height| HistoryStepPackGeneration::at_schedule(height, v1_3, v1_5);
        assert_eq!(at(0), V1);
        assert_eq!(at(17_749), V1);
        assert_eq!(at(17_750), V1_3);
        assert_eq!(at(30_719), V1_3);
        assert_eq!(at(30_720), V1_5);
        assert_eq!(at(u64::MAX), V1_5);
        for height in [0, 1, 17_749, 17_750, 30_720, u64::MAX] {
            assert_eq!(
                HistoryStepPackGeneration::at_schedule(height, v1_3, None),
                HistoryStepPackGeneration::at_activation(height, v1_3),
                "a dormant v1.5 clock must leave height {height} where it was"
            );
        }
        // The production schedule, at whatever this profile carries, below an
        // armed v1.6 (above it, `the_v1_6_generation_is_chosen_by_the_blocks_own_height`
        // checks the production schedule against the full four-clock one).
        for height in [0, 1, 17_750, 24_846, 30_720, u64::MAX] {
            if V1_6_ACTIVATION_HEIGHT.is_some_and(|v1_6| height >= v1_6) {
                continue;
            }
            assert_eq!(
                HistoryStepPackGeneration::at_height(height),
                HistoryStepPackGeneration::at_schedule(
                    height,
                    V1_3_ACTIVATION_HEIGHT,
                    V1_5_ACTIVATION_HEIGHT
                )
            );
        }
    }

    /// What v1.5 changes in the relation, enumerated beside the other two:
    /// the outer dimensions go to m = 23 / m = 25, the class ladder, the
    /// boundary and the recursion root are those of v1.3, and only v1.5
    /// carries the client slot.
    #[test]
    fn the_v1_5_generation_answers_its_own_constants() {
        use HistoryStepPackGeneration::{V1, V1_3, V1_5};
        assert_eq!(V1.class_ms(), [22, 24]);
        assert_eq!(V1_3.class_ms(), [22, 24]);
        assert_eq!(V1_5.class_ms(), [23, 25]);
        assert_eq!(V1_5.tiers(), V1_3.tiers());
        assert_eq!(V1_5.chain_accumulator_lanes(), 12);
        assert_eq!(V1_5.recursion_root_lanes(), 14);
        assert!(V1_5.binds_two_epoch_anchors());
        assert!(V1_5.carries_recursion_root());
        assert!(V1_5.carries_client_slot());
        assert!(!V1_3.carries_client_slot());
        assert!(!V1.carries_client_slot());
    }

    /// The v1.6 clock counts from its own height, and a dormant clock governs
    /// no height at all.
    #[test]
    fn the_v1_6_clock_counts_from_its_own_height() {
        assert!(!v1_6_active_with(42_239, Some(42_240)));
        assert!(v1_6_active_with(42_240, Some(42_240)));
        assert!(v1_6_active_with(42_241, Some(42_240)));
        assert!(v1_6_active_with(u64::MAX, Some(42_240)));
        for height in [0, 1, 38_400, 42_240, 700_800, u64::MAX] {
            assert!(!v1_6_active_with(height, None));
        }
        // Production reads the profile's clock and nothing else.
        for height in [0, 1, 960, 38_400, 42_240, u64::MAX] {
            assert_eq!(
                v1_6_active(height),
                v1_6_active_with(height, V1_6_ACTIVATION_HEIGHT)
            );
        }
    }

    /// v1.6 comes after an armed v1.5, strictly, on a multiple of 960 (the
    /// payout cadence after v1.5, the transaction epoch and the ASERT epoch
    /// all divide it); dormant is always allowed.
    #[test]
    fn the_v1_6_height_is_a_multiple_of_960_after_an_armed_v1_5() {
        for v1_5 in [None, Some(960), Some(38_400)] {
            assert!(v1_6_schedule_is_valid(v1_5, None));
        }
        assert!(v1_6_schedule_is_valid(Some(960), Some(1_920)));
        assert!(v1_6_schedule_is_valid(Some(960), Some(11_520)));
        assert!(v1_6_schedule_is_valid(Some(38_400), Some(39_360)));
        // Not after v1.5: before it, at it, or with v1.5 dormant.
        assert!(!v1_6_schedule_is_valid(Some(38_400), Some(37_440)));
        assert!(!v1_6_schedule_is_valid(Some(38_400), Some(38_400)));
        assert!(!v1_6_schedule_is_valid(None, Some(960)));
        // Off the 960 cadence, including a multiple of 480 only.
        assert!(!v1_6_schedule_is_valid(Some(960), Some(1_440)));
        assert!(!v1_6_schedule_is_valid(Some(960), Some(1_921)));
        assert!(!v1_6_schedule_is_valid(Some(960), Some(0)));
        // The schedule this build carries.
        assert!(v1_6_schedule_is_valid(
            V1_5_ACTIVATION_HEIGHT,
            V1_6_ACTIVATION_HEIGHT
        ));
    }

    /// The v1.7 clock counts from its own height, and a dormant clock governs
    /// no height at all.
    #[test]
    fn the_v1_7_clock_counts_from_its_own_height() {
        assert!(!v1_7_active_with(69_119, Some(69_120)));
        assert!(v1_7_active_with(69_120, Some(69_120)));
        assert!(v1_7_active_with(69_121, Some(69_120)));
        assert!(v1_7_active_with(u64::MAX, Some(69_120)));
        for height in [0, 1, 46_080, 69_120, 700_800, u64::MAX] {
            assert!(!v1_7_active_with(height, None));
        }
        // Production reads the profile's clock and nothing else.
        for height in [0, 1, 960, 46_080, 69_120, u64::MAX] {
            assert_eq!(
                v1_7_active(height),
                v1_7_active_with(height, V1_7_ACTIVATION_HEIGHT)
            );
        }
    }

    /// v1.7 comes after an armed v1.6, strictly, on a multiple of 960;
    /// dormant is always allowed.
    #[test]
    fn v1_7_schedule_is_valid_multiple_of_960() {
        for v1_6 in [None, Some(4_800), Some(46_080)] {
            assert!(v1_7_schedule_is_valid(v1_6, None));
        }
        assert!(v1_7_schedule_is_valid(Some(46_080), Some(69_120)));
        assert!(v1_7_schedule_is_valid(Some(46_080), Some(84_480)));
        assert!(v1_7_schedule_is_valid(Some(46_080), Some(47_040)));
        // Not after v1.6: before it, at it, or with v1.6 dormant.
        assert!(!v1_7_schedule_is_valid(Some(46_080), Some(45_120)));
        assert!(!v1_7_schedule_is_valid(Some(46_080), Some(46_080)));
        assert!(!v1_7_schedule_is_valid(None, Some(69_120)));
        // Off the 960 cadence, including a multiple of 480 only.
        assert!(!v1_7_schedule_is_valid(Some(46_080), Some(69_600)));
        assert!(!v1_7_schedule_is_valid(Some(46_080), Some(69_121)));
        assert!(!v1_7_schedule_is_valid(Some(46_080), Some(0)));
        // The schedule this build carries, under its profile's alignment (a
        // private build has its own rule, checked at compile time beside its
        // height).
        #[cfg(not(feature = "rehearsal-v1-7"))]
        assert!(v1_7_schedule_is_valid_on(
            V1_6_ACTIVATION_HEIGHT,
            V1_7_ACTIVATION_HEIGHT,
            V1_7_ACTIVATION_ALIGNMENT
        ));
    }

    /// D78: the public network keeps the 960 rule for its v1.7 height; the
    /// test chain's sits on a 32-block transaction epoch, as the rehearsal's
    /// does. The public rule refuses the test chain's 8 160.
    #[test]
    fn the_v1_7_alignment_of_each_profile() {
        #[cfg(not(feature = "testnet"))]
        {
            assert_eq!(V1_7_ACTIVATION_ALIGNMENT, 960);
            for (v1_6, v1_7) in [
                (Some(46_080), Some(69_120)),
                (Some(46_080), Some(69_600)),
                (Some(46_080), Some(46_112)),
                (Some(4_800), Some(8_160)),
                (Some(4_800), Some(8_640)),
                (None, Some(69_120)),
                (Some(46_080), None),
            ] {
                assert_eq!(
                    v1_7_schedule_is_valid_on(v1_6, v1_7, V1_7_ACTIVATION_ALIGNMENT),
                    v1_7_schedule_is_valid(v1_6, v1_7),
                    "{v1_6:?} {v1_7:?}"
                );
            }
        }
        #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
        {
            assert_eq!(V1_7_ACTIVATION_ALIGNMENT, TX_EPOCH_BLOCKS);
            assert!(v1_7_schedule_is_valid_on(Some(4_800), Some(8_160), V1_7_ACTIVATION_ALIGNMENT));
            assert!(v1_7_schedule_is_valid_on(Some(4_800), Some(4_832), V1_7_ACTIVATION_ALIGNMENT));
            assert!(!v1_7_schedule_is_valid_on(Some(4_800), Some(8_150), V1_7_ACTIVATION_ALIGNMENT));
            assert!(!v1_7_schedule_is_valid_on(Some(4_800), Some(4_800), V1_7_ACTIVATION_ALIGNMENT));
            assert!(!v1_7_schedule_is_valid_on(None, Some(8_160), V1_7_ACTIVATION_ALIGNMENT));
        }
        // The public rule itself never moves: 960, whatever the profile.
        assert!(!v1_7_schedule_is_valid(Some(4_800), Some(8_160)));
        assert!(v1_7_schedule_is_valid(Some(4_800), Some(8_640)));
        assert!(!v1_7_schedule_is_valid_on(Some(4_800), Some(8_160), 0));
    }

    /// The public network carries no v1.7 height until it is armed with the
    /// operator; the test chain carries 8 160 (D78); a private build its own.
    #[test]
    fn the_v1_7_height_of_each_profile() {
        #[cfg(not(feature = "testnet"))]
        {
            assert_eq!(V1_7_ACTIVATION_HEIGHT, Some(61_440));
            assert!(61_440_u64.is_multiple_of(V1_7_ACTIVATION_ALIGNMENT));
        }
        #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
        assert_eq!(V1_7_ACTIVATION_HEIGHT, Some(8_160));
        #[cfg(feature = "rehearsal-v1-7")]
        {
            assert_eq!(V1_7_ACTIVATION_HEIGHT, Some(REHEARSAL_V1_7_ACTIVATION));
            assert!(REHEARSAL_V1_7_ACTIVATION > REHEARSAL_V1_6_ACTIVATION);
            assert!(REHEARSAL_V1_7_ACTIVATION.is_multiple_of(TX_EPOCH_BLOCKS));
        }
    }

    /// The return over Base (D94, D101, D107) has its own height, dormant on
    /// every profile until the operator chooses it at deployment: the public
    /// network, the test chain and the private rehearsal builds alike (a test
    /// arms it on its own thread through injected rules only).
    /// D123: the test chain's caps height is not chosen (`None`) until the
    /// operator arms it at deployment, in `jetsam_vault_rule::TESTNET_CAPS_HEIGHT`
    /// (the proof program reads it too); this test is the second, deliberate
    /// edit of an arming. Armed, it sits strictly above the test chain's J.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    #[test]
    fn the_test_chain_caps_height_is_not_chosen() {
        assert_eq!(V1_7_TESTNET_CAPS_HEIGHT, Some(8_910));
        assert_eq!(V1_7_TESTNET_CAPS_HEIGHT, jetsam_vault_rule::TESTNET_CAPS_HEIGHT);
        assert!(testnet_caps_schedule_is_valid(V1_7_ACTIVATION_HEIGHT, V1_7_TESTNET_CAPS_HEIGHT));
    }

    /// D123: a caps height is dormant, or strictly above an armed v1.7 height
    /// (the test chain ran v1.7 under its caps of before from J on).
    #[test]
    fn the_caps_height_sits_strictly_above_v1_7() {
        assert!(testnet_caps_schedule_is_valid(None, None));
        assert!(testnet_caps_schedule_is_valid(Some(8_160), None));
        assert!(testnet_caps_schedule_is_valid(Some(8_160), Some(8_161)));
        assert!(testnet_caps_schedule_is_valid(Some(8_160), Some(9_600)));
        assert!(!testnet_caps_schedule_is_valid(Some(8_160), Some(8_160)));
        assert!(!testnet_caps_schedule_is_valid(Some(8_160), Some(8_000)));
        assert!(!testnet_caps_schedule_is_valid(None, Some(9_600)));
    }

    #[test]
    fn the_base_return_height_of_each_profile() {
        assert!(base_return_schedule_is_valid(V1_7_ACTIVATION_HEIGHT, None));
        assert!(base_return_schedule_is_valid(
            V1_7_ACTIVATION_HEIGHT,
            V1_7_BASE_RETURN_HEIGHT
        ));
        #[cfg(feature = "rehearsal-v1-7")]
        {
            assert_eq!(V1_7_BASE_RETURN_HEIGHT, None);
            assert!(!v1_7_base_return_active(u64::MAX));
        }
        // The public network's: from F = J + 1 440 = 62 880 on, not one block earlier.
        #[cfg(not(feature = "testnet"))]
        {
            assert_eq!(V1_7_BASE_RETURN_HEIGHT, Some(62_880));
            assert!(!v1_7_base_return_active(62_880 - 1));
            assert!(v1_7_base_return_active(62_880));
        }
        // The test chain's, armed by update n°2: from 8982 on, not one block earlier.
        #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
        {
            assert_eq!(V1_7_BASE_RETURN_HEIGHT, Some(8_982));
            assert!(!v1_7_base_return_active(8_982 - 1));
            assert!(v1_7_base_return_active(8_982));
            assert!(v1_7_base_return_active(8_982 + 1));
            assert!(v1_7_base_return_active(u64::MAX));
        }
    }

    /// Armed, the return over Base sits strictly above an armed v1.7 height
    /// (its destination state exists before it); never without v1.7.
    #[test]
    fn the_base_return_height_sits_strictly_above_v1_7() {
        assert!(base_return_schedule_is_valid(None, None));
        assert!(base_return_schedule_is_valid(Some(8_160), None));
        assert!(base_return_schedule_is_valid(Some(8_160), Some(8_161)));
        assert!(base_return_schedule_is_valid(Some(8_160), Some(20_000)));
        assert!(!base_return_schedule_is_valid(Some(8_160), Some(8_160)));
        assert!(!base_return_schedule_is_valid(Some(8_160), Some(8_000)));
        assert!(!base_return_schedule_is_valid(None, Some(8_161)));
        assert!(v1_7_base_return_active_with(9_000, Some(9_000)));
        assert!(!v1_7_base_return_active_with(8_999, Some(9_000)));
        assert!(!v1_7_base_return_active_with(9_000, None));
    }

    /// D78: the test chain crosses v1.7 at block 8 160 and not one block
    /// earlier. J − 1 keeps every clock of the 1.6.1 test build (v1.4 at 6,
    /// v1.5 at 960, v1.6 at 4 800, the v1.6 body cap, the v1.6 relation);
    /// J and J + 1 are v1.7 blocks. The clocks that hang off J follow it:
    /// deposits from F = 8 704 (J + 544, D104), delegation from J_D = 23 520.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-7")))]
    #[test]
    fn the_test_chain_crosses_v1_7_at_8160() {
        use crate::consensus::wire_limits::{
            block_bytes_limit, MAX_BLOCK_BYTES, MAX_BLOCK_TRANSPORT_BYTES, MAX_V1_7_BLOCK_BYTES,
        };
        assert_eq!(V1_4_ACTIVATION_HEIGHT, Some(6));
        assert_eq!(V1_5_ACTIVATION_HEIGHT, Some(960));
        assert_eq!(V1_6_ACTIVATION_HEIGHT, Some(4_800));
        assert!(!v1_7_active(8_159));
        assert!(v1_7_active(8_160));
        assert!(v1_7_active(8_161));
        assert_eq!(block_bytes_limit(8_159), MAX_BLOCK_BYTES);
        assert_eq!(block_bytes_limit(8_160), MAX_V1_7_BLOCK_BYTES);
        assert_eq!(block_bytes_limit(8_161), MAX_V1_7_BLOCK_BYTES);
        // An armed build bounds the transport by the largest v1.7 body and
        // judges each block by the cap of its own height (above).
        assert_eq!(MAX_BLOCK_TRANSPORT_BYTES, MAX_V1_7_BLOCK_BYTES);
        // v1.7 is not a HistoryStep generation: the relation stays v1.6's.
        for height in [8_159, 8_160, 8_161] {
            assert!(v1_6_active(height));
            assert_eq!(
                HistoryStepPackGeneration::at_height(height),
                HistoryStepPackGeneration::V1_6,
                "height {height}"
            );
        }
        assert_eq!(
            crate::consensus::vault::bridge_deposits_from_height(V1_7_ACTIVATION_HEIGHT),
            Some(8_704)
        );
        assert_eq!(
            crate::consensus::guardian::DELEGATION_ACTIVATION_HEIGHT,
            Some(23_520)
        );
        // J and J_D sit on the guardians' 480-block reward period (checked at
        // compile time in guardian/mod.rs).
        assert!(8_160_u64.is_multiple_of(crate::consensus::guardian::REWARD_PERIOD_BLOCKS));
    }

    /// v1.6 is the fourth relation. It is chosen by its own clock, at the
    /// block's own height, over every earlier one; a dormant v1.6 clock leaves
    /// the three-generation schedule exactly as it was, at every height.
    #[test]
    fn the_v1_6_generation_is_chosen_by_the_blocks_own_height() {
        use HistoryStepPackGeneration::{V1, V1_3, V1_5, V1_6};
        let (v1_3, v1_5, v1_6) = (Some(17_750), Some(38_400), Some(42_240));
        let at = |height| HistoryStepPackGeneration::at_full_schedule(height, v1_3, v1_5, v1_6);
        assert_eq!(at(0), V1);
        assert_eq!(at(17_749), V1);
        assert_eq!(at(17_750), V1_3);
        assert_eq!(at(38_399), V1_3);
        assert_eq!(at(38_400), V1_5);
        assert_eq!(at(42_239), V1_5);
        assert_eq!(at(42_240), V1_6);
        assert_eq!(at(u64::MAX), V1_6);
        for height in [0, 1, 17_749, 17_750, 38_399, 38_400, 42_240, u64::MAX] {
            assert_eq!(
                HistoryStepPackGeneration::at_full_schedule(height, v1_3, v1_5, None),
                HistoryStepPackGeneration::at_schedule(height, v1_3, v1_5),
                "a dormant v1.6 clock must leave height {height} where it was"
            );
        }
        // The production schedule, at whatever this profile carries, is the
        // full one; with v1.6 dormant it is also the three-generation one.
        for height in [0, 1, 6, 20, 960, 17_750, 24_846, 38_400, u64::MAX] {
            assert_eq!(
                HistoryStepPackGeneration::at_height(height),
                HistoryStepPackGeneration::at_full_schedule(
                    height,
                    V1_3_ACTIVATION_HEIGHT,
                    V1_5_ACTIVATION_HEIGHT,
                    V1_6_ACTIVATION_HEIGHT
                )
            );
            if V1_6_ACTIVATION_HEIGHT.is_none() {
                assert_eq!(
                    HistoryStepPackGeneration::at_height(height),
                    HistoryStepPackGeneration::at_schedule(
                        height,
                        V1_3_ACTIVATION_HEIGHT,
                        V1_5_ACTIVATION_HEIGHT
                    )
                );
            }
        }
    }

    /// Neutrality of a dormant v1.6, height by height: on this profile's
    /// clocks, with v1.6 dormant, every height from genesis to 1 000 000 (and
    /// the top of the range) picks the generation and the relation root the
    /// three-clock schedule picked before v1.6 existed. Answers what this
    /// build does, so it holds while the clock sleeps and is skipped once a
    /// profile arms it.
    #[test]
    fn a_dormant_v1_6_clock_changes_no_height() {
        if V1_6_ACTIVATION_HEIGHT.is_some() {
            return;
        }
        for height in (0..=1_000_000u64).chain([u64::MAX - 1, u64::MAX]) {
            assert_eq!(
                HistoryStepPackGeneration::at_height(height),
                HistoryStepPackGeneration::at_schedule(
                    height,
                    V1_3_ACTIVATION_HEIGHT,
                    V1_5_ACTIVATION_HEIGHT
                ),
                "height {height}"
            );
            assert_eq!(
                history_step_relation_root_height(height),
                history_step_relation_root_height_with(
                    height,
                    V1_3_ACTIVATION_HEIGHT,
                    V1_5_ACTIVATION_HEIGHT
                ),
                "height {height}"
            );
            assert!(!v1_6_active(height), "height {height}");
        }
    }

    /// What v1.6 changes in the relation, enumerated beside the others: the
    /// client slot carries a batch, never a bare client proof; classes,
    /// ladder, boundary and recursion root are those of v1.5.
    #[test]
    fn the_v1_6_generation_answers_its_own_constants() {
        use HistoryStepPackGeneration::{V1, V1_3, V1_5, V1_6};
        assert_eq!(V1_6.class_ms(), V1_5.class_ms());
        assert_eq!(V1_6.class_ms(), [23, 25]);
        assert_eq!(V1_6.tiers(), V1_5.tiers());
        assert_eq!(V1_6.chain_accumulator_lanes(), 12);
        assert_eq!(V1_6.recursion_root_lanes(), 14);
        assert!(V1_6.binds_two_epoch_anchors());
        assert!(V1_6.carries_recursion_root());
        assert!(V1_6.carries_batch_slot());
        assert!(!V1_6.carries_client_slot());
        for earlier in [V1, V1_3, V1_5] {
            assert!(
                !earlier.carries_batch_slot(),
                "{earlier:?} carries no batch slot"
            );
        }
    }

    /// A v1.6 relation is rooted at the block before the v1.6 height, like
    /// every relation that starts above genesis; a dormant v1.6 clock leaves
    /// every root where the three-generation schedule puts it.
    #[test]
    fn the_v1_6_relation_is_rooted_before_its_own_height() {
        let (v1_3, v1_5, v1_6) = (Some(17_750), Some(38_400), Some(42_240));
        let root = |height| history_step_relation_root_height_with_v1_6(height, v1_3, v1_5, v1_6);
        assert_eq!(root(1), 0);
        assert_eq!(root(17_750), 17_749);
        assert_eq!(root(38_400), 38_399);
        assert_eq!(root(42_239), 38_399);
        assert_eq!(root(42_240), 42_239);
        assert_eq!(root(u64::MAX), 42_239);
        for height in [0, 1, 17_750, 38_399, 38_400, 42_240, u64::MAX] {
            assert_eq!(
                history_step_relation_root_height_with_v1_6(height, v1_3, v1_5, None),
                history_step_relation_root_height_with(height, v1_3, v1_5),
            );
            assert_eq!(
                history_step_relation_root_height(height),
                history_step_relation_root_height_with_v1_6(
                    height,
                    V1_3_ACTIVATION_HEIGHT,
                    V1_5_ACTIVATION_HEIGHT,
                    V1_6_ACTIVATION_HEIGHT
                )
            );
        }
    }

    /// A block is judged by the class ladder in force at its own height.
    ///
    /// The v1.3 pack holds 24 pages in the small class; every block below the
    /// activation height was proved against a pack that held 25. A node
    /// replaying history therefore has to resolve a 25-position block to the
    /// *small* class, exactly as the pack that produced it did — otherwise it
    /// asks the large class for a terminal the chain never made, and rejects
    /// a block the network accepted long before.
    #[test]
    fn the_class_ladder_is_the_one_in_force_at_the_blocks_own_height() {
        const ACTIVATION: u64 = 42;

        // Below the fork: the ladder the chain launched with.
        assert_eq!(block_page_class_tiers_at_activation(41, Some(ACTIVATION)), [25, 255]);
        assert_eq!(
            block_page_class_tier_at_activation(25, 41, Some(ACTIVATION)),
            Some(25)
        );
        assert_eq!(
            block_page_class_tier_at_activation(26, 41, Some(ACTIVATION)),
            Some(255)
        );

        // At and above it: the v1.3 ladder.
        assert_eq!(
            block_page_class_tiers_at_activation(ACTIVATION, Some(ACTIVATION)),
            [24, 255]
        );
        assert_eq!(
            block_page_class_tier_at_activation(24, ACTIVATION, Some(ACTIVATION)),
            Some(24)
        );
        assert_eq!(
            block_page_class_tier_at_activation(25, ACTIVATION, Some(ACTIVATION)),
            Some(255)
        );
        assert_eq!(
            block_page_class_tier_at_activation(256, ACTIVATION, Some(ACTIVATION)),
            None
        );

        // And the same rule on the fixed clock, at whatever height this
        // profile has it set to — including the block before the crossing,
        // the crossing itself and the block after it. While the clock is
        // `None` that is the launch ladder at every height, so this binary
        // judges the live chain exactly as v1.2.0 does.
        //
        // Asserting the dormant ladder outright instead would state a
        // property of today's constant as a property of the code: green while
        // the fork sleeps, red on the morning a profile arms, and
        // indistinguishable from a regression on the one day nobody should be
        // repairing guard-rails.
        let armed = V1_3_ACTIVATION_HEIGHT;
        let mut heights = vec![0, 1, 4_004, 8450, u64::MAX];
        if let Some(activation) = armed {
            heights.extend([
                activation.saturating_sub(1),
                activation,
                activation.saturating_add(1),
            ]);
        }
        for height in heights {
            let post_fork = matches!(armed, Some(activation) if height >= activation);
            assert_eq!(
                block_page_class_tiers_at_height(height),
                if post_fork {
                    [V1_3_TIER_SMALL, BLOCK_PAGE_CLASS_TIERS[1]]
                } else {
                    BLOCK_PAGE_CLASS_TIERS
                },
                "height {height}, activation {armed:?}"
            );
            for (page_count, post_fork_tier) in [
                (0usize, Some(24usize)),
                (24, Some(24)),
                (25, Some(255)),
                (26, Some(255)),
                (255, Some(255)),
                (256, None),
            ] {
                assert_eq!(
                    block_page_class_tier_at_height(page_count, height),
                    if post_fork {
                        post_fork_tier
                    } else {
                        block_page_class_tier(page_count)
                    },
                    "height {height}, {page_count} pages, activation {armed:?}"
                );
            }
        }
    }

    /// The truth table of the compile-time guard that sits beside
    /// [`V1_4_ANCHOR_TARGET`].
    ///
    /// The anchor is carved by hand from a measurement, and the two ways of
    /// getting it wrong do not cost the same: a value the chain can still mine
    /// costs a burst of fast blocks ASERT takes away, a value it cannot mine
    /// stops the chain at the activation block and it does not restart without
    /// a new binary.
    #[test]
    fn an_anchor_target_the_chain_cannot_mine_is_refused() {
        // The two endpoints the guard allows, both inclusive.
        assert!(anchor_target_is_mineable(GENESIS_TARGET));
        assert!(anchor_target_is_mineable(V1_4_ANCHOR_FLOOR));

        // `MIN_TARGET` is 1 -- expressible on the wire, and no network will
        // ever mine it. It sat inside the old interval; the floor excludes it,
        // along with every typo between it and 2^206.
        assert!(!anchor_target_is_mineable(MIN_TARGET));
        // One notch below the floor, derived from it so the two cannot drift:
        // the floor is a single set bit, so clearing it and setting every lower
        // bit gives exactly `floor - 1`.
        let just_under_floor = {
            let mut t = [0u8; 32];
            let mut i = 0;
            while i < 32 {
                if V1_4_ANCHOR_FLOOR[i] != 0 {
                    t[i] = V1_4_ANCHOR_FLOOR[i] - 1;
                    break;
                }
                t[i] = 0xff;
                i += 1;
            }
            t
        };
        assert!(le256_lt_const(&just_under_floor, &V1_4_ANCHOR_FLOOR));
        assert!(!anchor_target_is_mineable(just_under_floor));

        // Zero: `digest < 0` holds for no digest, so the activation block can
        // never be mined. This is what an uninitialised `[u8; 32]` holds, and
        // it is the value that stops the chain for good.
        assert!(!anchor_target_is_mineable([0u8; 32]));

        // Easier than genesis: ASERT clamps it away at `activation + 1`, but the
        // activation block itself would carry a weight below anything the
        // difficulty ladder can issue.
        assert!(!anchor_target_is_mineable(MAX_TARGET));
        let mut one_above_genesis = GENESIS_TARGET;
        one_above_genesis[0] = 1;
        assert!(!anchor_target_is_mineable(one_above_genesis));

        // Inside the range: the guard is an interval and not an equality,
        // because the public network's anchor is a measurement nobody can
        // predict here.
        let mut half_of_genesis = GENESIS_TARGET;
        half_of_genesis[29] = 0x20; // 2^237
        assert!(anchor_target_is_mineable(half_of_genesis));
    }

    /// A constant written back to front must not build.
    ///
    /// Reversing the 32 bytes of a little-endian constant is the classic slip,
    /// and it is the one an interval check cannot see: reversed,
    /// [`GENESIS_TARGET`] becomes 2^22, which sits comfortably inside
    /// `[MIN_TARGET, GENESIS_TARGET]` while stopping the chain exactly like a
    /// zero would. The floor is what separates a target the network could
    /// plausibly be mining from one that is a typo.
    #[test]
    fn an_anchor_target_written_back_to_front_is_refused() {
        let mut reversed = GENESIS_TARGET;
        reversed.reverse();

        // It really is inside the interval -- that is the whole problem.
        assert!(!le256_lt_const(&reversed, &MIN_TARGET));
        assert!(!le256_lt_const(&GENESIS_TARGET, &reversed));

        // And it is refused anyway.
        assert!(!anchor_target_is_mineable(reversed));

        // The floor leaves alone every anchor a network of this era would pick.
        // Equilibrium for the measured fleet is 2^231.9 and the candidate sits
        // at 2^235; both clear the floor with room.
        assert!(anchor_target_is_mineable(two_pow_target(232)));
        assert!(anchor_target_is_mineable(V1_4_MAINNET_ANCHOR_CANDIDATE));

        // ⚠️ CHANGED 2026-09-26 with the floor. A terahash-era network settles
        // near 2^209 and is now **refused**, where the 2^206 floor admitted it.
        // That is the price of catching the mistake that actually threatens this
        // fork — copying the live 2^220.62 target, four days per block on the
        // whole fleet. The anchor is read once, at one height, from a fresh
        // measurement; a network three orders of magnitude larger than this one
        // would be moving this floor in the same edit.
        assert!(!anchor_target_is_mineable(two_pow_target(209)));
    }

    /// The compile-time comparison and the one consensus uses must agree.
    ///
    /// Two answers to "which of these two 256-bit targets is smaller" that
    /// disagree would make the guard green on a value the chain rejects, or red
    /// on one it accepts — and the naive order on `[u8; 32]` is one of those
    /// wrong answers, because byte 0 is the least significant one here.
    #[test]
    fn the_compile_time_target_order_is_the_consensus_target_order() {
        use crate::consensus::difficulty::le256_lt;

        let mut corpus: Vec<[u8; 32]> = vec![[0u8; 32], MIN_TARGET, GENESIS_TARGET, MAX_TARGET];
        // GENESIS_TARGET written the wrong way round — the classic slip on a
        // 32-byte little-endian constant.
        let mut reversed = GENESIS_TARGET;
        reversed.reverse();
        corpus.push(reversed);
        // A deterministic spread that differs at every byte position, so the
        // pairs that agree on all but their most significant byte are covered.
        let mut x = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..192 {
            let mut t = [0u8; 32];
            for byte in t.iter_mut() {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *byte = (x >> 33) as u8;
            }
            corpus.push(t);
            // Near-ties: the same value with one low byte moved.
            let mut near = t;
            near[0] ^= 1;
            corpus.push(near);
        }
        for a in &corpus {
            for b in &corpus {
                // An independent oracle: big-endian byte order IS numeric order
                // for an unsigned integer, so reading both arrays backwards and
                // comparing lexicographically answers the same question.
                let oracle = a.iter().rev().cmp(b.iter().rev()) == std::cmp::Ordering::Less;
                assert_eq!(le256_lt(a, b), oracle, "consensus order: {a:?} < {b:?}");
                assert_eq!(le256_lt_const(a, b), oracle, "guard order: {a:?} < {b:?}");
            }
        }
    }
}

/// The pins of the release that follows a v1.6 crossing (lesson of
/// 2026-10-13): `V1_6 − 1` and `V1_6` in [`HARD_CHECKPOINTS`],
/// read back from the seeds as raw headers and checked here, not copied by
/// hand. The v1.6 rule makes the two branches part one block ABOVE the
/// height (the block at `V1_6` keeps the v1.5 rule's target, so a
/// not-upgraded `V1_6'` ties ours on work): the pin at `V1_6` is what refuses
/// the old branch from its first block, and `V1_6 + 1` is read to prove the
/// pinned id (its parent) and that it carries the v1.6 rule's target.
#[cfg(test)]
mod v1_6_crossing_pin_tests {
    use super::*;
    use crate::block_header::{block_id, BlockHeader};
    use crate::consensus::difficulty::{expected_target_in, DifficultySchedule};

    /// The raw headers `V1_6 − 1`, `V1_6`, `V1_6 + 1` (`jetsam_getHeaderByHeight`)
    /// the test network serves after its v1.6 crossing (block 4 800,
    /// 2026-10-21): read back on 2026-10-22 from the seed, the public RPC and
    /// four test nodes, the same bytes everywhere.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
    const V1_6_CROSSING_HEADERS: Option<[&str; 3]> = Some([
        "89bfaee6c689c0ae4ae81f4008920f545e98e2904f67ffa1c4807faf6441036db3f0e6ff3fea3f35f9427b5bf66d407a6d7a19e7ce159ce36cd46fa9d814323c6e4afea807e2f302de9aa4b91dd630fd02ce437e4bc4e4ab2c37eaf90f770a78ec01d86a00000000bf12000000000000373ff7d3ed3a2f9b3cb699b2adaf48f503cb649aa568225bf4153be78307a980a09d0f0259dcf2f1000000000000000020c5e530e52024431ad3e75a6fc42f06dad48e8ccf9971bdee76f222c40f0000180000006b12000000000000e212000000000000",
        "a72a4b4541f48c102ede08e0134094753bbb080994d47af46904976f5e19c6be8a4daa5c3e30687bd4399b5b959fb8ec5403bc3b9f1d56aa0c70f2508bc87fe8e48b6df440370df31ec1e5a9efe184178d9c9afa65922624dbf59d7cb4b79c6f8103d86a00000000c01200000000000077f42d6aa829ff5ff48b885ffdb47b7f00f77882898de7be9edf5698e583d74e14d9778612562a9000000000000000007d16b7aae1ab927d5cf35681947b7d6b9368f5649c45c42932659fc7490f0000180000005a12000000000000e812000000000000",
        "4db8935883fa2ad067694d4571c514af55e2cb38289fdc40bb3389293222a07b827e89110ea2192799d6a40b7abd1ee367b4b25515c033b1e5dc1471a909f0b62f0d0fea6f5ca1bcd2a8846dff7b7cf27db5e622c810fa3efa00bd923ca74e3f4b04d86a00000000c11200000000000077f42d6aa829ff5ff48b885ffdb47b7f00f77882898de7be9edf5698e583d74e7f09e72ccccf612e0000000000000000ea0476fc4815f5e267aaf1a942ca42c94457ff981cffa9a6d636d93d6f100000180000004712000000000000ec12000000000000",
    ]);
    /// A private build: its private chain is not the test network.
    #[cfg(feature = "rehearsal-v1-6")]
    const V1_6_CROSSING_HEADERS: Option<[&str; 3]> = None;
    /// The raw headers 46 079, 46 080, 46 081 (`jetsam_getHeaderByHeight`) the
    /// public network serves after its v1.6 crossing (block 46 080, 2026-10-29):
    /// read back on 2026-10-30 from the four mainnet seeds, the same bytes
    /// on every one.
    #[cfg(not(feature = "testnet"))]
    const V1_6_CROSSING_HEADERS: Option<[&str; 3]> = Some([
        "3f3578cad1c7d8fb40f247ca4554de26322b06043310edf560a3a5fbde88633b0577d4b4374fbae064aeff79888a07fc02c27362706f10643f78d7b51de79d6e72cd2a5cd9127f0e41c8adbc59cd7d351435255fbed884e1e3f66c28318a8b4ba8c0e36a00000000ffb30000000000008f2bdf39af91926de8204283e0a01a661ef9292bb30792adb54295c6faa0607dc13602000000c00055586517aa06000007d9df5f3824cefb090b780852676292bf3bb3a537faa05e1abbdaed0f00000018000000b8e7000000000000a1d0010000000000",
        "cf00a7d007821cd38488ec025a78a456bfaf7f6958595606798e0de8a852a6934bcb98ca2bc921f4818762f135f9e29127e30601162271d438bbe708754c641c14414e912da7410ec1e25821cca329cf2791314ea4e6df62b83232a92156dd5830c1e36a0000000000b40000000000002f3c1654dd1288326987fa6cc82f8108b84ae31beb23e3907457cff6bc9de442174b010000007006f121269bf1f15403cbe1eb41a33bafc0c07dfeb3c3436a457006f79603ed262a8205beb90d00000018000000bbe7000000000000a4d0010000000000",
        "a2a91f26d8a14a7346f13df111851d5c703d3268a52f42ce9137dee818db585f46d2a82afc599d1303c63526bd61cb50288e9598bcf75e1802f7871a7ed68d6f4391ba49da6e7e7205303691bd34dba30e42ca3367deb84a7c7e25ea95c798fdb0c1e36a0000000001b400000000000005e12595e43723f0f90d3907f57276acd0c005bbafb1072ea0deb686e06224b3178a7038070000008005940da3091013c701c4dda1c8fdca2673be3b89e3b13b8dda1e86bb1968749669a1880d00000018000000bce7000000000000a5d0010000000000",
    ]);

    fn header(hex: &str) -> BlockHeader {
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        BlockHeader::from_bytes(&bytes).expect("a wire header")
    }

    /// The release's check: `crossing` is `[V1_6 − 1, V1_6, V1_6 + 1]` as
    /// served; `v1_5_anchor` is the block the v1.5 rule would anchor
    /// `V1_6 + 1` on and its parent's timestamp (the block `V1_6` itself on a
    /// production height, a multiple of 960).
    fn check_v1_6_crossing_pins(
        pins: &[(u64, [u8; 32])],
        schedule: &DifficultySchedule,
        crossing: &[BlockHeader; 3],
        v1_5_anchor: (&BlockHeader, u64),
    ) -> Result<(), String> {
        let k = schedule.v1_6_activation.ok_or("v1.6 is not armed")?;
        let [before, at, after] = crossing;
        if (before.height, at.height, after.height) != (k - 1, k, k + 1) {
            return Err(format!("not the crossing: {} {} {}", before.height, at.height, after.height));
        }
        if at.prev_block_hash != block_id(before) || after.prev_block_hash != block_id(at) {
            return Err("the three headers are not one chain".into());
        }
        for header in [before, at] {
            if hard_checkpoint_in(pins, header.height) != Some(block_id(header)) {
                return Err(format!("the pin at {} is not the served header's id", header.height));
            }
        }
        // V1_6 + 1 under the v1.6 rule: its anchor is V1_6 (floored there),
        // paired with the timestamp of V1_6 − 1.
        if schedule.anchor_height(k) != k {
            return Err("the v1.6 anchor is not floored at the v1.6 height".into());
        }
        let v1_6_target = expected_target_in(schedule, k, at.timestamp, before.timestamp, &at.difficulty_target, k + 1, at.timestamp);
        if after.difficulty_target != v1_6_target {
            return Err(format!("{} does not carry the v1.6 rule's target", k + 1));
        }
        let v1_5 = DifficultySchedule { v1_6_activation: None, ..*schedule };
        let (anchor, anchor_parent_timestamp) = v1_5_anchor;
        if anchor.height != v1_5.anchor_height(k) {
            return Err("not the v1.5 rule's anchor".into());
        }
        let v1_5_target = expected_target_in(&v1_5, anchor.height, anchor.timestamp, anchor_parent_timestamp, &anchor.difficulty_target, k + 1, at.timestamp);
        if v1_5_target == v1_6_target {
            return Err(format!("the two rules agree at {}: the crossing proves nothing", k + 1));
        }
        Ok(())
    }

    /// The release that follows a crossing: its pins are the ids of the
    /// headers the seeds serve. Before the crossing no v1.6 pin exists.
    #[test]
    fn the_v1_6_pins_are_the_ids_of_the_crossing_headers_the_seeds_serve() {
        match (V1_6_ACTIVATION_HEIGHT, V1_6_CROSSING_HEADERS) {
            (Some(k), Some(raw)) => {
                let crossing = raw.map(header);
                check_v1_6_crossing_pins(
                    HARD_CHECKPOINTS,
                    &DifficultySchedule::PRODUCTION,
                    &crossing,
                    (&crossing[1], crossing[0].timestamp),
                )
                .unwrap_or_else(|error| panic!("v1.6 crossing at {k}: {error}"));
            }
            (Some(k), None) => assert!(
                hard_checkpoint(k).is_none() && hard_checkpoint(k - 1).is_none(),
                "a pin at the v1.6 height without the crossing headers it was read from"
            ),
            (None, raw) => assert!(raw.is_none(), "crossing headers without a v1.6 height"),
        }
    }

    /// The test chain's nodes left on the v1.5 release mined their own 4 800'
    /// on the same 4 799 (raw header served by two of them, 2026-10-22): the
    /// real pin list refuses it, and passes ours.
    #[cfg(all(feature = "testnet", not(feature = "rehearsal-v1-6")))]
    #[test]
    fn the_test_chain_pins_refuse_the_old_branch_block_at_the_v1_6_height() {
        use crate::consensus::header::check_hard_checkpoint;
        use crate::consensus::ConsensusError::CheckpointMismatch;
        let raw = V1_6_CROSSING_HEADERS.expect("the test chain has crossed v1.6");
        let (before, ours) = (header(raw[0]), header(raw[1]));
        let theirs = header("a72a4b4541f48c102ede08e0134094753bbb080994d47af46904976f5e19c6be402eb4d9e007c44fe5692dc6c693a79b38b9af2e94e630e4a1d2f0306697d991c5ddc59bfe686d08b082ecb1f865e3976f96e67df1f9d7d050b54e12ed46e53ae002d86a00000000c01200000000000087555e7c01546eb4a7fa203e1ae3e913bbc2afbbcbd3f4f18ca1c1917d29a4aaad693a9812562a9000000000000000007d16b7aae1ab927d5cf35681947b7d6b9368f5649c45c42932659fc7490f0000180000006e12000000000000e512000000000000");
        assert_eq!(theirs.height, ours.height);
        assert_eq!(theirs.prev_block_hash, block_id(&before), "the same parent");
        assert_ne!(block_id(&theirs), block_id(&ours));
        assert_eq!(
            check_hard_checkpoint(&theirs, HARD_CHECKPOINTS),
            Err(CheckpointMismatch)
        );
        assert_eq!(check_hard_checkpoint(&ours, HARD_CHECKPOINTS), Ok(()));
        assert_eq!(check_hard_checkpoint(&before, HARD_CHECKPOINTS), Ok(()));
    }

    /// The same check over a private test chain's real crossing
    /// (v1.5 at 36, v1.6 at 64; its v1.6 branch and the branch a
    /// v1.5.1 node kept mining, read from their nodes). Its pins pass; the old
    /// branch is refused at the pinned height; a pin on the old block refuses
    /// ours; the old block above the height carries the v1.5 rule's target.
    #[test]
    fn the_v1_6_crossing_check_on_a_private_chain() {
        let rows = |text: &str| -> std::collections::BTreeMap<u64, BlockHeader> {
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    let (height, hex) = line.split_once(' ').expect("height hex");
                    let header = header(hex);
                    assert_eq!(header.height, height.parse::<u64>().unwrap());
                    (header.height, header)
                })
                .collect()
        };
        let new = rows(include_str!("testdata/raw-headers-private-v1-6-52-70.txt"));
        let old = rows(include_str!("testdata/raw-headers-private-v1-5-branch-59-66.txt"));
        let schedule = DifficultySchedule {
            polynomial_fix_height: 0,
            v1_4_activation: Some(6),
            v1_4_anchor_target: Some(GENESIS_TARGET),
            v1_5_activation: Some(36),
            v1_6_activation: Some(64),
        };
        let v1_5_anchor = (&new[&60], new[&59].timestamp);
        assert_eq!(old[&63], new[&63], "one chain below the height");
        let pins = [(63, block_id(&new[&63])), (64, block_id(&new[&64]))];
        let ours = [new[&63], new[&64], new[&65]];
        let theirs = [old[&63], old[&64], old[&65]];
        assert_eq!(check_v1_6_crossing_pins(&pins, &schedule, &ours, v1_5_anchor), Ok(()));
        assert_eq!(
            check_v1_6_crossing_pins(&pins, &schedule, &theirs, v1_5_anchor),
            Err("the pin at 64 is not the served header's id".into())
        );
        assert_eq!(
            crate::consensus::header::check_hard_checkpoint(&old[&64], &pins),
            Err(crate::consensus::ConsensusError::CheckpointMismatch),
            "the validator refuses the old branch at its first block"
        );
        assert_eq!(crate::consensus::header::check_hard_checkpoint(&new[&64], &pins), Ok(()));
        let their_pins = [(63, block_id(&old[&63])), (64, block_id(&old[&64]))];
        assert_eq!(
            check_v1_6_crossing_pins(&their_pins, &schedule, &theirs, v1_5_anchor),
            Err("65 does not carry the v1.6 rule's target".into())
        );
        assert_eq!(
            old[&64].difficulty_target, new[&64].difficulty_target,
            "the block at the height keeps the v1.5 rule's target on both branches"
        );
    }
}
