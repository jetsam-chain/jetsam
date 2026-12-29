#!/usr/bin/python3 -I
"""Bump the workspace from 1.7.6 to 1.7.7 (no fork: the 1.7.4 rules, no new pin).

    scripts/bump-version-1.7.7.py [--root DIR] [--dry-run]

As 1.7.6's bump (scripts/bump-version-1.7.6.py): since
5c12345 the bridge's path crates (jetsam_bridge_program, jetsam_bridge_towerwalk,
jetsam_vault_rule) are pinned at 1.7.0 so that a build reproduces the guest ELFs
deployed on Base, and the guests' lockfiles are those of 1.7.0. So this bump
touches two files only:
  * Cargo.toml: the workspace version, with its paragraph;
  * Cargo.lock: the local crates (no `source`) at 1.7.6, exactly 24 of them.
It refuses (exit 1, nothing written) if the tree is not in that state, and it
never touches the 1.7.0 crates nor jetsam_bridge_program/guest-*/Cargo.lock.

1.7.7 keeps the 1.7.4 consensus rules and activation heights, adds no pin and
no fork: a node and wallet reliability update. Blocks carry the same 1.7.4
coinbase tag, so 1.7.4 through 1.7.6 nodes accept them.
"""

import argparse
import os
import sys

OLD, NEW = "1.7.6", "1.7.7"
LOCAL_AT_OLD = 24
FROZEN = {"jetsam_bridge_program", "jetsam_bridge_towerwalk", "jetsam_vault_rule"}

TOML_OLD = (
    "# 1.7.6 keeps the 1.7.4 consensus rules and activation heights, adds no\n"
    "# pin and no fork: a block-production update, recommended for every node\n"
    "# and pool. Blocks carry the same 1.7.4 coinbase tag, so 1.7.4 and 1.7.5\n"
    "# nodes accept them.\n"
    'version = "1.7.6"\n'
)
TOML_NEW = (
    "# 1.7.7 keeps the 1.7.4 consensus rules and activation heights, adds no\n"
    "# pin and no fork: a node and wallet reliability update, recommended for\n"
    "# every node and pool. Blocks carry the same 1.7.4 coinbase tag, so 1.7.4\n"
    "# through 1.7.6 nodes accept them.\n"
    'version = "1.7.7"\n'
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
        raise SystemExit("REFUSED: Cargo.toml does not hold the 1.7.6 paragraph with `version = \"%s\"`" % OLD)
    new_lock, bumped = bump_lock(lock)
    if len(bumped) != LOCAL_AT_OLD:
        raise SystemExit("REFUSED: %d local crates at %s in Cargo.lock, expected %d: %s"
                         % (len(bumped), OLD, LOCAL_AT_OLD, bumped))
    for name in sorted(FROZEN):
        if '[[package]]\nname = "%s"\nversion = "1.7.0"\n' % name not in lock:
            raise SystemExit("REFUSED: %s is not at 1.7.0 in Cargo.lock" % name)
    print("Cargo.toml: workspace version %s -> %s (paragraph replaced)" % (OLD, NEW))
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
