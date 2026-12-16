#!/usr/bin/python3 -I
"""Fill the public network's v1.7.2 (or v1.7.4) crossing pins from the mainnet seeds.

    scripts/fill-v172-crossing-pins.py [--crossing v1.7.4|v1.7.2|v1.7] [--j J]
                                       [--seeds mseed1,mseed4] [--params PATH] [--check]

Reads, on each of the four mainnet seeds through its own loopback RPC (over
SSH), `jetsam_getChainInfo`, then `jetsam_getBlockHash` and
`jetsam_getHeaderByHeight` at J - 1, J and J + 1. Read-only: nothing else is
sent to a seed, nothing is restarted, written or changed there.

It refuses (exit 1, params.rs untouched) unless:
  * every seed read answers (`--seeds`: the four by default, at least two),
    every value well formed (ids of 64 hex digits, wire headers of 212 bytes);
  * every seed's tip is at least J + 6 (J + 8 = CONSENSUS_FINALITY_DEPTH for
    the v1.7.4 crossing R);
  * the seeds read return the same three ids and the same three headers: one
    disagreement is a STOP;
  * each header carries its own height, and the headers link: the
    `prev_block_hash` of J is the id of J - 1, that of J + 1 the id of J.
Hashing the headers (Poseidon2b) is left to the test
`v1_7_2_the_public_network_pins_its_crossing_exactly_as_declared`, which the
suites run on the constants this script writes.

Write mode (default): the two constants `<P>_PINS` and `<P>_SEED_HEADERS`
of params.rs must still be `None`; they are rewritten in the layout of the
v1.7 crossing's (rustfmt, 15 bytes a line). `--check` writes nothing and
compares what the seeds serve now with what params.rs declares, byte for
byte (exit 0 when identical): run after a write, it is a second, independent
read of the same values; run with `--crossing v1.7` it reproduces the pins
1.7.1 shipped for the crossing at 61 440.

J is read from params.rs (the public network's `<V>_ACTIVATION_HEIGHT`);
`--j` may restate it and is refused if it differs.
"""

import argparse
import difflib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

SEEDS = [
    ("mseed1", "151.240.19.146"),
    ("mseed2", "146.19.168.131"),
    ("mseed3", "45.145.165.251"),
    ("mseed4", "74.208.191.231"),
]
SSH_KEY = "/root/.ssh/jetsam_ed25519"
RPC_URL = "http://127.0.0.1:9701"
MIN_DEPTH = 6
# v1.7.4 (jetsam dev, 16/12): R's ids are taken at R + CONSENSUS_FINALITY_DEPTH (params.rs) or above.
MIN_DEPTH_BY_CROSSING = {"v1.7.4": 8}
MIN_SEEDS = 2
HEADER_BYTES = 212
HEIGHT_OFFSET = 104  # prev 32, state_root 32, tx_root 32, timestamp 8, then height (u64 LE)

CROSSINGS = {
    "v1.7.4": ("V1_7_4_CROSSING", "V1_7_4_ACTIVATION_HEIGHT"),
    "v1.7.2": ("V1_7_2_CROSSING", "V1_7_2_ACTIVATION_HEIGHT"),
    "v1.7": ("V1_7_CROSSING", "V1_7_ACTIVATION_HEIGHT"),
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEXHDR = re.compile(r"^[0-9a-f]{%d}$" % (2 * HEADER_BYTES))


class Refused(Exception):
    pass


def default_params_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "jetsam_chain", "src", "consensus", "params.rs")


def public_activation_height(text, name):
    """The public network's (`#[cfg(not(feature = "testnet"))]`) `Some(height)` of `name`."""
    pattern = (
        r'#\[cfg\(not\(feature = "testnet"\)\)\]\n'
        r"pub const %s: Option<u64> = Some\(([0-9_]+)\);\n" % re.escape(name)
    )
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise Refused("params.rs: no single armed public-network %s (found %d)" % (name, len(found)))
    return int(found[0].replace("_", ""))


def rpc_batch(ip, calls):
    """One SSH session to a seed, one loopback JSON-RPC read per call; {tag: result}."""
    parts = []
    for tag, method, params in calls:
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "jetsam_" + method, "params": params},
                             separators=(",", ":"))
        parts.append(
            "printf '%%s ' %s; curl -s -m 10 -H 'Content-Type: application/json' -d %s %s; echo"
            % (shlex.quote(tag), shlex.quote(payload), RPC_URL)
        )
    command = "; ".join(parts)
    try:
        out = subprocess.run(
            ["ssh", "-i", SSH_KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "root@" + ip, command],
            capture_output=True, text=True, timeout=120, check=False,
        ).stdout
    except subprocess.TimeoutExpired:
        return {}
    results = {}
    for line in out.splitlines():
        tag, _, body = line.partition(" ")
        try:
            results[tag] = json.loads(body).get("result")
        except (ValueError, AttributeError):
            results[tag] = None
    return results


def read_seed(name, ip, j, min_depth=MIN_DEPTH):
    heights = (j - 1, j, j + 1)
    calls = [("tip", "getChainInfo", [])]
    for h in heights:
        calls.append(("hash%d" % h, "getBlockHash", [h]))
        calls.append(("header%d" % h, "getHeaderByHeight", [h]))
    got = rpc_batch(ip, calls)
    info = got.get("tip")
    if not isinstance(info, dict) or not isinstance(info.get("height"), int):
        raise Refused("%s (%s): no chain info (unreachable, or RPC down)" % (name, ip))
    if info["height"] < j + min_depth:
        raise Refused("%s: tip %d is below J + %d = %d" % (name, info["height"], min_depth, j + min_depth))
    seed = {"tip": info["height"], "hashes": [], "headers": []}
    for h in heights:
        hid, hdr = got.get("hash%d" % h), got.get("header%d" % h)
        if not isinstance(hid, str) or not HEX64.match(hid):
            raise Refused("%s: getBlockHash(%d) is not 64 lowercase hex digits: %r" % (name, h, hid))
        if not isinstance(hdr, str) or not HEXHDR.match(hdr):
            raise Refused("%s: getHeaderByHeight(%d) is not a %d-byte wire header: %r"
                          % (name, h, HEADER_BYTES, (hdr or "")[:80]))
        seed["hashes"].append(hid)
        seed["headers"].append(hdr)
    return seed


def judge(seeds, j, wanted=len(SEEDS), min_depth=MIN_DEPTH):
    """The agreed (ids, headers), or Refused."""
    if wanted < MIN_SEEDS or len(seeds) != wanted or any(s["tip"] < j + min_depth for s in seeds.values()):
        raise Refused("not every one of the %d seeds (at least %d) was read at J + %d or above"
                      % (wanted, MIN_SEEDS, min_depth))
    reference = next(iter(seeds.values()))
    for name, seed in seeds.items():
        if seed["hashes"] != reference["hashes"] or seed["headers"] != reference["headers"]:
            raise Refused("the seeds disagree (%s differs from %s): not %d/%d, STOP"
                          % (name, next(iter(seeds)), wanted, wanted))
    ids, headers = reference["hashes"], reference["headers"]
    for k, h in enumerate((j - 1, j, j + 1)):
        raw = bytes.fromhex(headers[k])
        carried = int.from_bytes(raw[HEIGHT_OFFSET:HEIGHT_OFFSET + 8], "little")
        if carried != h:
            raise Refused("the header served for %d carries height %d" % (h, carried))
    if headers[1][:64] != ids[0]:
        raise Refused("the prev_block_hash of %d is not the id of %d" % (j, j - 1))
    if headers[2][:64] != ids[1]:
        raise Refused("the prev_block_hash of %d is not the id of %d" % (j + 1, j))
    return ids, headers


def render_pins(prefix, ids):
    def array(hexid):
        cells = ["0x%02x," % b for b in bytes.fromhex(hexid)]
        rows = [" ".join(cells[i:i + 15]) for i in range(0, len(cells), 15)]
        return "    [\n" + "".join("        %s\n" % row for row in rows) + "    ],\n"

    return ("pub const %s_PINS: Option<([u8; 32], [u8; 32])> = Some((\n" % prefix
            + array(ids[0]) + array(ids[1]) + "));\n")


def render_headers(prefix, headers):
    return ("pub const %s_SEED_HEADERS: Option<[&str; 3]> = Some([\n" % prefix
            + "".join('    "%s",\n' % hdr for hdr in headers) + "]);\n")


def declaration(text, prefix, kind):
    """The current statement of `<prefix>_<kind>` (exactly one), as written in params.rs."""
    head = {
        "PINS": "pub const %s_PINS: Option<([u8; 32], [u8; 32])> = " % prefix,
        "SEED_HEADERS": "pub const %s_SEED_HEADERS: Option<[&str; 3]> = " % prefix,
    }[kind]
    tail = {"PINS": r"(?:None|Some\(\(\n.*?\n\)\));\n", "SEED_HEADERS": r"(?:None|Some\(\[\n.*?\n\]\));\n"}[kind]
    found = re.findall(re.escape(head) + tail, text, re.S)
    if len(found) != 1:
        raise Refused("params.rs: %d statements of %s_%s, expected exactly one" % (len(found), prefix, kind))
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--crossing", choices=sorted(CROSSINGS), default="v1.7.2")
    parser.add_argument("--seeds", default=",".join(n for n, _ in SEEDS),
                        help="comma-separated seed names to read (at least %d), every one must agree" % MIN_SEEDS)
    parser.add_argument("--j", type=int, help="J; must equal the public network's activation height in params.rs")
    parser.add_argument("--params", default=default_params_path())
    parser.add_argument("--check", action="store_true", help="write nothing; compare the seeds with params.rs")
    args = parser.parse_args()
    prefix, activation = CROSSINGS[args.crossing]
    min_depth = MIN_DEPTH_BY_CROSSING.get(args.crossing, MIN_DEPTH)
    known = dict(SEEDS)
    chosen = [n for n in args.seeds.split(",") if n]

    try:
        with open(args.params, encoding="utf-8") as f:
            text = f.read()
        j = public_activation_height(text, activation)
        if args.j is not None and args.j != j:
            raise Refused("--j %d differs from params.rs: %s = Some(%d)" % (args.j, activation, j))
        if len(chosen) < MIN_SEEDS or len(set(chosen)) != len(chosen) or any(n not in known for n in chosen):
            raise Refused("--seeds: at least %d distinct names among %s" % (MIN_SEEDS, ", ".join(known)))
        print("crossing %s: J = %d (%s in %s); reading %d, %d, %d on %s (tips >= J + %d)"
              % (args.crossing, j, activation, args.params, j - 1, j, j + 1, ", ".join(chosen), min_depth))

        seeds = {}
        for name in chosen:
            ip = known[name]
            seeds[name] = read_seed(name, ip, j, min_depth)
            s = seeds[name]
            print("  %s tip=%d  id(%d)=%s  id(%d)=%s  id(%d)=%s"
                  % (name, s["tip"], j - 1, s["hashes"][0][:16], j, s["hashes"][1][:16], j + 1, s["hashes"][2][:16]))
        ids, headers = judge(seeds, j, len(chosen), min_depth)
        print("%d/%d agree, every tip >= J + %d, the headers carry %d..%d and link"
              % (len(chosen), len(chosen), min_depth, j - 1, j + 1))
        print("  id(%d) = %s\n  id(%d) = %s" % (j - 1, ids[0], j, ids[1]))

        new_pins, new_headers = render_pins(prefix, ids), render_headers(prefix, headers)
        old_pins, old_headers = declaration(text, prefix, "PINS"), declaration(text, prefix, "SEED_HEADERS")

        if args.check:
            if (old_pins, old_headers) == (new_pins, new_headers):
                print("IDENTICAL: %s_PINS and %s_SEED_HEADERS in params.rs are, byte for byte, what %s serve"
                      % (prefix, prefix, ", ".join(chosen)))
                return 0
            for old, new in ((old_pins, new_pins), (old_headers, new_headers)):
                sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                           "params.rs", "seeds"))
            raise Refused("params.rs does not declare what the seeds serve")

        if (old_pins, old_headers) == (new_pins, new_headers):
            print("nothing to write: params.rs already declares exactly these values")
            return 0
        none_pins = "pub const %s_PINS: Option<([u8; 32], [u8; 32])> = None;\n" % prefix
        none_headers = "pub const %s_SEED_HEADERS: Option<[&str; 3]> = None;\n" % prefix
        if old_pins != none_pins or old_headers != none_headers:
            raise Refused("%s_PINS / %s_SEED_HEADERS are already declared with other values: not overwritten"
                          % (prefix, prefix))
        text = text.replace(none_pins, new_pins, 1).replace(none_headers, new_headers, 1)
        directory = os.path.dirname(os.path.abspath(args.params))
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".params.rs.")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, os.stat(args.params).st_mode & 0o777)
        os.replace(tmp, args.params)
        print("WRITTEN: %s_PINS and %s_SEED_HEADERS in %s" % (prefix, prefix, args.params))
        return 0
    except Refused as refusal:
        sys.stdout.flush()
        print("REFUSED: %s (params.rs untouched)" % refusal, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
