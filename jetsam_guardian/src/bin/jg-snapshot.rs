// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 the Jetsam developers.

//! `jg-snapshot`: the one-shot tool of the snapshot's day (F-04, F02-P2-DESIGN.md §9, §11, §15): `build`, `collect`,
//! `deposit`, `claim` ([`jetsam_guardian::snapshot_tool`]). A dry run unless `--send`; with `--send` the process is
//! hardened before the hot key is read (A5-15, E-2: as `jg-fill`).

fn run() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--send") {
        let h = jetsam_guardian::harden::harden();
        anyhow::ensure!(h.dumpable_off && h.core_off, "the process cannot be hardened: jg-snapshot does not send");
        let allow_unlocked = args.iter().any(|a| a == jetsam_guardian::harden::ALLOW_UNLOCKED_MEMORY);
        if let Some(alert) = jetsam_guardian::harden::memory_gate(&h, true, allow_unlocked)? {
            println!("{} jg-snapshot {alert}", jetsam_guardian::now_unix());
        }
    }
    jetsam_guardian::snapshot_tool::cli(&args)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{} jg-snapshot fatal: {e:#}", jetsam_guardian::now_unix());
        std::process::exit(1);
    }
}
