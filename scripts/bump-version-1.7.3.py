#!/usr/bin/python3 -I
"""Bump the workspace from 1.7.2 to 1.7.3 — to run AFTER the v1.7.2 crossing pins are committed.

    scripts/bump-version-1.7.3.py [--root DIR] [--dry-run]

The bump of 869dd7c (1.7.1) and eeb6f49 (1.7.2) touched four files; since
5c12345 the bridge's path crates (jetsam_bridge_program, jetsam_bridge_towerwalk,
jetsam_vault_rule) are pinned at 1.7.0 so that a build reproduces the guest ELFs
deployed on Base, and the guests' lockfiles are those of 1.7.0. So this bump
touches two files only:
  * Cargo.toml: the workspace version, with its paragraph;
  * Cargo.lock: the local crates (no `source`) at 1.7.2, exactly 24 of them.
It refuses (exit 1, nothing written) if the tree is not in that state, and it
never touches the 1.7.0 crates nor jetsam_bridge_program/guest-*/Cargo.lock.
"""

import argparse
import os
import sys

OLD, NEW = "1.7.2", "1.7.3"
LOCAL_AT_OLD = 24
FROZEN = {"jetsam_bridge_program", "jetsam_bridge_towerwalk", "jetsam_vault_rule"}

TOML_OLD = (
    "# branch of its own instead of silently splitting the network later.\n"
    'version = "1.7.2"\n'
)
TOML_NEW = (
    "# branch of its own instead of silently splitting the network later.\n"
    "# 1.7.3 keeps the 1.7.2 consensus rules and activation heights, and pins\n"
    "# blocks 67679 and 67680 (the public network's v1.7.2 crossing) with the\n"
    "# seed headers they were read from: a node installed or re-synced from now\n"
    "# on can only follow the real chain, and a snapshot boundary at or above\n"
    "# 67680 installs again.\n"
    'version = "1.7.3"\n'
)


def bump_lock(text):
    out, bumped = [], []
    for k, block in enumerate(text.split("[[package]]\n")):
        lines = block.split("\n")
        if k > 0 and len(lines) > 1 and lines[1] == 'version = "%s"' % OLD \
                and not any(line.startswith("source = ") for line in lines):
            name = lines[0].split('"')[1]
            if name in FROZEN:
                raise SystemExit("REFUSED: %s is at %s, it must stay at 1.7.0 (5c12345)" % (name, OLD))
            lines[1] = 'version = "%s"' % NEW
            bumped.append(name)
        out.append("\n".join(lines))
    return "[[package]]\n".join(out), bumped


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    toml_path, lock_path = os.path.join(args.root, "Cargo.toml"), os.path.join(args.root, "Cargo.lock")
    toml, lock = open(toml_path).read(), open(lock_path).read()
    if toml.count(TOML_OLD) != 1:
        raise SystemExit("REFUSED: Cargo.toml does not hold `version = \"%s\"` after the 1.7.2 paragraph" % OLD)
    new_lock, bumped = bump_lock(lock)
    if len(bumped) != LOCAL_AT_OLD:
        raise SystemExit("REFUSED: %d local crates at %s in Cargo.lock, expected %d: %s"
                         % (len(bumped), OLD, LOCAL_AT_OLD, bumped))
    for name in sorted(FROZEN):
        if '[[package]]\nname = "%s"\nversion = "1.7.0"\n' % name not in lock:
            raise SystemExit("REFUSED: %s is not at 1.7.0 in Cargo.lock" % name)
    print("Cargo.toml: workspace version %s -> %s (paragraph added)" % (OLD, NEW))
    print("Cargo.lock: %d local crates %s -> %s: %s" % (len(bumped), OLD, NEW, " ".join(bumped)))
    print("untouched: %s at 1.7.0; jetsam_bridge_program/guest-*/Cargo.lock" % ", ".join(sorted(FROZEN)))
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    with open(toml_path, "w") as f:
        f.write(toml.replace(TOML_OLD, TOML_NEW, 1))
    with open(lock_path, "w") as f:
        f.write(new_lock)
    print("WRITTEN. Check: cargo metadata --locked --offline --format-version 1 >/dev/null")
    return 0


if __name__ == "__main__":
    sys.exit(main())
