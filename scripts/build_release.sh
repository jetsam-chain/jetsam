#!/usr/bin/env bash

set -Eeuo pipefail
IFS=$'\n\t'
umask 022

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=release_common.sh
source "$SCRIPT_DIR/release_common.sh"

BUILD_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
DEFAULT_RELEASE_DIR="$RELEASE_ROOT_DIR/target/release-builds/$BUILD_ID"
LAST_RELEASE_FILE="$RELEASE_ROOT_DIR/target/release-builds/LAST_RELEASE"
PACK_DIR=
PACK_DIR_V1_3=
RELEASE_DIR=
usage() {
  cat <<'EOF'
Usage: ./scripts/build_release.sh --pack PACK_DIR [--pack-v1-3 PACK_DIR]
                                  [--output RELEASE_DIR]

Embed the already authenticated canonical HistoryStep packs into the node and
build two native deliverables for the current host:
the operator bundle (node, CLI, external miner) and the independently
installable GUI wallet (GUI plus its private node). This command never
regenerates or re-authenticates matrices. Source checks and tests are separate
pre-build gates.

The v1.3 pack is a second, separate relation, selected by block height from the
v1.3 activation onwards. A binary whose activation height is armed but which
carries no v1.3 pack cannot verify a single block from that height on, and
refuses to start rather than stop the chain later; pass --pack-v1-3 whenever
the fork is armed.

Options:
  --pack DIR       Canonical HistoryStep pack root for the launch relation
                   (required).
  --pack-v1-3 DIR  Canonical HistoryStep pack root for the post-fork relation.
  --output DIR     Fresh output directory. Defaults under target/release-builds/.
  -h, --help       Show this help.

Environment:
  JETSAM_MACOS_SIGN_IDENTITY        Optional Developer ID identity; defaults to
                                  an ad-hoc macOS application signature.
  SOURCE_DATE_EPOCH               Archive timestamp on GNU tar hosts (default 0).

Native GUI packaging requires appstreamcli and dpkg-deb on Linux, Inno Setup 6
on Windows, and the standard codesign/iconutil/hdiutil toolchain on macOS.
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --pack)
      (( $# >= 2 )) || release_die "--pack requires a directory"
      PACK_DIR=$2
      shift 2
      ;;
    --pack-v1-3)
      (( $# >= 2 )) || release_die "--pack-v1-3 requires a directory"
      PACK_DIR_V1_3=$2
      shift 2
      ;;
    --output)
      (( $# >= 2 )) || release_die "--output requires a directory"
      RELEASE_DIR=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      release_die "unknown argument: $1"
      ;;
  esac
done

[[ -n $PACK_DIR ]] || {
  usage >&2
  release_die "--pack is required"
}
PACK_DIR=$(release_absolute_from_root "$PACK_DIR")
PACK_DIR=$(release_canonical_directory "$PACK_DIR")
if [[ -n $PACK_DIR_V1_3 ]]; then
  PACK_DIR_V1_3=$(release_absolute_from_root "$PACK_DIR_V1_3")
  PACK_DIR_V1_3=$(release_canonical_directory "$PACK_DIR_V1_3")
  [[ $PACK_DIR_V1_3 != "$PACK_DIR" ]] || \
    release_die "--pack and --pack-v1-3 name the same pack: they are two different relations"
fi
if [[ -z $RELEASE_DIR ]]; then
  RELEASE_DIR=$DEFAULT_RELEASE_DIR
else
  RELEASE_DIR=$(release_absolute_from_root "$RELEASE_DIR")
fi

release_require_command cargo
release_require_command rustc
release_require_command date
release_require_command gzip
release_require_command sed
release_require_command tar
release_require_command tr

release_workspace_version
HOST_TRIPLE=$(rustc -vV | sed -n 's/^host: //p' | tr -d '\r')
case "$HOST_TRIPLE" in
  x86_64-unknown-linux-gnu)
    PLATFORM=linux-x86_64
    RELEASE_RUSTFLAGS='-C target-cpu=x86-64'
    ISA_PROFILE='portable x86-64 control path; runtime PCLMULQDQ / AVX2+VPCLMULQDQ / AVX-512'
    BINARY_SUFFIX=
    ARCHIVE_KIND=tar
    GUI_ARTIFACT_NAME="jetsam-gui-v$RELEASE_VERSION-linux-x86_64.deb"
    ;;
  aarch64-unknown-linux-gnu)
    PLATFORM=linux-aarch64
    RELEASE_RUSTFLAGS=
    ISA_PROFILE='portable AArch64 control path; runtime NEON+PMULL'
    BINARY_SUFFIX=
    ARCHIVE_KIND=tar
    GUI_ARTIFACT_NAME="jetsam-gui-v$RELEASE_VERSION-linux-aarch64.deb"
    ;;
  x86_64-pc-windows-msvc)
    PLATFORM=windows-x86_64
    RELEASE_RUSTFLAGS='-C target-cpu=x86-64'
    ISA_PROFILE='portable x86-64 control path; runtime PCLMULQDQ / AVX2+VPCLMULQDQ / AVX-512'
    BINARY_SUFFIX=.exe
    ARCHIVE_KIND=zip
    GUI_ARTIFACT_NAME="jetsam-gui-v$RELEASE_VERSION-windows-x86_64-setup.exe"
    ;;
  aarch64-apple-darwin)
    PLATFORM=macos-aarch64
    RELEASE_RUSTFLAGS=
    ISA_PROFILE='portable Apple Silicon control path; runtime NEON+PMULL'
    BINARY_SUFFIX=
    ARCHIVE_KIND=tar
    GUI_ARTIFACT_NAME="jetsam-gui-v$RELEASE_VERSION-macos-aarch64.dmg"
    ;;
  x86_64-apple-darwin)
    PLATFORM=macos-x86_64
    RELEASE_RUSTFLAGS='-C target-cpu=x86-64'
    ISA_PROFILE='portable Intel x86-64 control path; runtime PCLMULQDQ / AVX2+VPCLMULQDQ'
    BINARY_SUFFIX=
    ARCHIVE_KIND=tar
    GUI_ARTIFACT_NAME="jetsam-gui-v$RELEASE_VERSION-macos-x86_64.dmg"
    ;;
  *) release_die "unsupported release host: $HOST_TRIPLE" ;;
esac

if [[ $PLATFORM == macos-* ]]; then
  export MACOSX_DEPLOYMENT_TARGET=11.0
fi

if [[ $ARCHIVE_KIND == zip ]]; then
  ARCHIVE_NAME="jetsam-core-v$RELEASE_VERSION-$PLATFORM.zip"
  release_require_command 7z
else
  ARCHIVE_NAME="jetsam-core-v$RELEASE_VERSION-$PLATFORM.tar.gz"
fi

# v1.7.4: the second bridge's address, code hash and genesis id are the
# rehearsal's (fork-v174) until G0 deploys the public one. A public node built
# with them would read a bridge that does not exist on Base from R on. Fail
# closed: only an explicit `false` lets a release through.
V174_REHEARSAL_SOURCE="$RELEASE_ROOT_DIR/jetsam_chain/src/consensus/destination/state.rs"
grep -qxF 'pub const BASE_RETURN_V174_IS_REHEARSAL: bool = false;' "$V174_REHEARSAL_SOURCE" || \
  release_die "BASE_RETURN_V174_IS_REHEARSAL is not false in $V174_REHEARSAL_SOURCE: the v1.7.4 bridge values are still the rehearsal's (fill them from G0 first)"
# v1.7.4 (audit F-06): the four values filled in by hand after G0 (address, code
# hash, genesis id, minter) and R must match G0's deployment record
# (jetsam_bridge_program/xtest/tests/fixtures/bridge_deployment_mainnet_v174.json
# and its .genesis-id); the test fails closed when the record is missing.
(cd "$RELEASE_ROOT_DIR" && cargo test --locked -p jetsam_chain --test v174_deployment_record) || \
  release_die "the v1.7.4 bridge constants do not match G0's deployment record (jetsam_chain/tests/v174_deployment_record.rs)"

RELEASE_PARENT=$(dirname -- "$RELEASE_DIR")
mkdir -p -- "$RELEASE_PARENT"
[[ ! -e $RELEASE_DIR && ! -L $RELEASE_DIR ]] || \
  release_die "release directory already exists: $RELEASE_DIR"
mkdir -- "$RELEASE_DIR"
RELEASE_DIR=$(release_canonical_directory "$RELEASE_DIR")
BIN_DIR="$RELEASE_DIR/bin"
GUI_BIN_DIR="$RELEASE_DIR/gui-bin"
ARCHIVE="$RELEASE_DIR/$ARCHIVE_NAME"
GUI_ARTIFACT="$RELEASE_DIR/$GUI_ARTIFACT_NAME"
LOG_FILE="$RELEASE_DIR/build.log"
USER_GUIDE_SOURCE="$RELEASE_ROOT_DIR/scripts/release/README.txt"
LICENSE_SOURCE="$RELEASE_ROOT_DIR/LICENSE"
NOTICE_SOURCE="$RELEASE_ROOT_DIR/NOTICE"
LOCK_DIR="$RELEASE_ROOT_DIR/target/.build_release.lock"
LOCK_HELD=0
CURRENT_STAGE=initialization

[[ -f $USER_GUIDE_SOURCE && -s $USER_GUIDE_SOURCE && ! -L $USER_GUIDE_SOURCE ]] || \
  release_die "release user guide is missing, empty, or a symlink: $USER_GUIDE_SOURCE"
for legal_source in "$LICENSE_SOURCE" "$NOTICE_SOURCE"; do
  [[ -f $legal_source && -s $legal_source && ! -L $legal_source ]] || \
    release_die "release legal file is missing, empty, or a symlink: $legal_source"
done

on_exit() {
  local status=$?
  if [[ $LOCK_HELD == 1 ]]; then
    rmdir -- "$LOCK_DIR" 2>/dev/null || true
  fi
  if (( status != 0 )); then
    printf '\nFAILED during: %s\n' "$CURRENT_STAGE" >&2
    printf 'Partial output was kept at: %s\n' "$RELEASE_DIR" >&2
  fi
  exit "$status"
}
trap on_exit EXIT

mkdir -p -- "$RELEASE_ROOT_DIR/target"
mkdir -- "$LOCK_DIR" 2>/dev/null || \
  release_die "another build_release.sh process is running (or remove stale $LOCK_DIR)"
LOCK_HELD=1

exec > >(tee "$LOG_FILE") 2>&1
cd "$RELEASE_ROOT_DIR"

unset CARGO_BUILD_TARGET CARGO_ENCODED_RUSTFLAGS RUSTFLAGS
unset JETSAM_HISTORY_STEP_PACK_DIR
unset JETSAM_HISTORY_STEP_RUNTIME_METADATA_RELEASE_DIGEST
unset JETSAM_HISTORY_STEP_PACK_DIR_V1_3
unset JETSAM_HISTORY_STEP_RUNTIME_METADATA_RELEASE_DIGEST_V1_3
unset TAR_OPTIONS GZIP GZIP_OPT
export CARGO_TARGET_DIR="$RELEASE_ROOT_DIR/target"

printf 'Jetsam self-contained release build\n'
printf '  source:       %s\n' "$RELEASE_ROOT_DIR"
printf '  matrix pack:  %s\n' "$PACK_DIR"
printf '  v1.3 pack:    %s\n' "${PACK_DIR_V1_3:-<none>}"
printf '  release dir:  %s\n' "$RELEASE_DIR"
printf '  version:      %s\n' "$RELEASE_VERSION"
printf '  target:       %s\n' "$HOST_TRIPLE"
printf '  ISA profile:  %s\n' "$ISA_PROFILE"
printf '  core bundle:  %s\n' "$ARCHIVE_NAME"
printf '  GUI package:  %s\n' "$GUI_ARTIFACT_NAME"
printf '  rustc:        %s\n' "$(rustc --version)"
printf '  cargo:        %s\n' "$(cargo --version)"

# Refuse a Linux release from a host whose glibc headers are newer than the
# oldest base we target, before spending twelve minutes producing a binary the
# symbol gate below would reject anyway. See release_common.sh for why no
# compiler flag substitutes for this.
if [[ $PLATFORM == linux-* ]]; then
  CURRENT_STAGE='glibc build host gate'
  release_assert_glibc_build_host
fi

CURRENT_STAGE='pack metadata load'
release_validate_pack_layout "$PACK_DIR" 1
release_read_pin_file "$PACK_DIR/pins.env"
RELEASE_METADATA_DIGEST=$RELEASE_FILE_METADATA_DIGEST
# This script builds the public-network node: no testnet feature reaches cargo
# below. A pack that declares another network freezes that network's fund
# addresses in its matrices, and the node would refuse to start on it — better
# to say so here, with the pack named, than after a full release build.
if [[ -n $RELEASE_FILE_PACK_PROFILE && $RELEASE_FILE_PACK_PROFILE != mainnet ]]; then
  release_die "pack $PACK_DIR declares the '$RELEASE_FILE_PACK_PROFILE' profile; this script builds the public-network node"
fi

if [[ -n $PACK_DIR_V1_3 ]]; then
  release_validate_pack_layout "$PACK_DIR_V1_3" 1
  release_read_pin_file "$PACK_DIR_V1_3/pins.env"
  RELEASE_METADATA_DIGEST_V1_3=$RELEASE_FILE_METADATA_DIGEST
  if [[ -n $RELEASE_FILE_PACK_PROFILE && $RELEASE_FILE_PACK_PROFILE != mainnet ]]; then
    release_die "pack $PACK_DIR_V1_3 declares the '$RELEASE_FILE_PACK_PROFILE' profile; this script builds the public-network node"
  fi
  [[ $RELEASE_METADATA_DIGEST_V1_3 != "$RELEASE_METADATA_DIGEST" ]] || \
    release_die "--pack and --pack-v1-3 carry the same runtime metadata: they are two different relations"
fi

export RUSTFLAGS="$RELEASE_RUSTFLAGS"
export JETSAM_HISTORY_STEP_PACK_DIR="$PACK_DIR"
export JETSAM_HISTORY_STEP_RUNTIME_METADATA_RELEASE_DIGEST="$RELEASE_METADATA_DIGEST"
if [[ -n $PACK_DIR_V1_3 ]]; then
  export JETSAM_HISTORY_STEP_PACK_DIR_V1_3="$PACK_DIR_V1_3"
  export JETSAM_HISTORY_STEP_RUNTIME_METADATA_RELEASE_DIGEST_V1_3="$RELEASE_METADATA_DIGEST_V1_3"
fi

CURRENT_STAGE='self-contained binary build'
printf '\n==> Building matrix-embedded native binaries\n'
cargo build --locked --release --target "$HOST_TRIPLE" -p jetsam_node --bins
cargo build --locked --release --target "$HOST_TRIPLE" \
  -p jetsam-extminer --bin jetsam-miner
cargo build --locked --release --target "$HOST_TRIPLE" \
  -p jetsam_gui --bin jetsam-gui

TARGET_BIN_DIR="$CARGO_TARGET_DIR/$HOST_TRIPLE/release"
for binary in jetsam jetsam-cli jetsam-miner; do
  [[ -f $TARGET_BIN_DIR/$binary$BINARY_SUFFIX ]] || \
    release_die "release binary is missing: $TARGET_BIN_DIR/$binary$BINARY_SUFFIX"
done
[[ -f $TARGET_BIN_DIR/jetsam-gui$BINARY_SUFFIX ]] || \
  release_die "release GUI is missing: $TARGET_BIN_DIR/jetsam-gui$BINARY_SUFFIX"

CURRENT_STAGE='native smoke test'
printf '\n==> Smoke-testing native executables\n'
"$TARGET_BIN_DIR/jetsam$BINARY_SUFFIX" --check-hardware >/dev/null
"$TARGET_BIN_DIR/jetsam$BINARY_SUFFIX" --help >/dev/null
"$TARGET_BIN_DIR/jetsam-cli$BINARY_SUFFIX" --help >/dev/null
"$TARGET_BIN_DIR/jetsam-miner$BINARY_SUFFIX" --check-hardware >/dev/null
"$TARGET_BIN_DIR/jetsam-miner$BINARY_SUFFIX" --help >/dev/null
"$TARGET_BIN_DIR/jetsam-gui$BINARY_SUFFIX" --release-self-check >/dev/null

# The smoke test above runs the binaries on the machine that built them, so it
# passes for a binary that no target base can start. This gate reads the
# binaries instead of running them, and it decides whether anything may be
# packaged at all.
if [[ $PLATFORM == linux-* ]]; then
  CURRENT_STAGE='glibc floor gate'
  printf '\n==> Checking the glibc floor of every Linux deliverable\n'
  for binary in jetsam jetsam-cli jetsam-miner jetsam-gui; do
    release_assert_glibc_floor "$TARGET_BIN_DIR/$binary$BINARY_SUFFIX"
  done
fi

CURRENT_STAGE='binary packaging'
printf '\n==> Packaging %s\n' "$ARCHIVE_NAME"
mkdir -- "$BIN_DIR"
for binary in jetsam jetsam-cli jetsam-miner; do
  cp -- "$TARGET_BIN_DIR/$binary$BINARY_SUFFIX" "$BIN_DIR/$binary$BINARY_SUFFIX"
  chmod 0755 "$BIN_DIR/$binary$BINARY_SUFFIX" 2>/dev/null || true
done

CURRENT_STAGE='GUI wallet packaging'
printf '\n==> Packaging %s\n' "$GUI_ARTIFACT_NAME"
mkdir -- "$GUI_BIN_DIR"
cp -- "$TARGET_BIN_DIR/jetsam-gui$BINARY_SUFFIX" \
  "$GUI_BIN_DIR/jetsam-gui$BINARY_SUFFIX"
cp -- "$TARGET_BIN_DIR/jetsam$BINARY_SUFFIX" \
  "$GUI_BIN_DIR/jetsam$BINARY_SUFFIX"
chmod 0755 "$GUI_BIN_DIR/jetsam-gui$BINARY_SUFFIX" 2>/dev/null || true
chmod 0755 "$GUI_BIN_DIR/jetsam$BINARY_SUFFIX" 2>/dev/null || true
case "$PLATFORM" in
  linux-*)
    "$RELEASE_ROOT_DIR/scripts/release/package_linux_gui.sh" \
      "$GUI_BIN_DIR" "$RELEASE_DIR" "$RELEASE_VERSION" "$PLATFORM" >/dev/null
    ;;
  windows-*)
    release_require_command pwsh
    pwsh -NoLogo -NoProfile -NonInteractive \
      -File "$RELEASE_ROOT_DIR/scripts/release/package_windows_gui.ps1" \
      -BinDir "$GUI_BIN_DIR" \
      -OutputDir "$RELEASE_DIR" \
      -Version "$RELEASE_VERSION" \
      -Platform "$PLATFORM" >/dev/null
    ;;
  macos-*)
    "$RELEASE_ROOT_DIR/scripts/release/package_macos_gui.sh" \
      "$GUI_BIN_DIR" "$RELEASE_DIR" "$RELEASE_VERSION" "$PLATFORM" >/dev/null
    ;;
esac
[[ -f $GUI_ARTIFACT && -s $GUI_ARTIFACT ]] || \
  release_die "GUI package is missing or empty: $GUI_ARTIFACT"
cp -- "$USER_GUIDE_SOURCE" "$BIN_DIR/README.txt"
cp -- "$LICENSE_SOURCE" "$BIN_DIR/LICENSE"
cp -- "$NOTICE_SOURCE" "$BIN_DIR/NOTICE"
chmod 0644 "$BIN_DIR/README.txt" 2>/dev/null || true
chmod 0644 "$BIN_DIR/LICENSE" "$BIN_DIR/NOTICE" 2>/dev/null || true

archive_entries=(
  README.txt
  LICENSE
  NOTICE
  "jetsam$BINARY_SUFFIX"
  "jetsam-cli$BINARY_SUFFIX"
  "jetsam-miner$BINARY_SUFFIX"
)

if [[ $ARCHIVE_KIND == zip ]]; then
  (
    cd "$BIN_DIR"
    7z a -bd -tzip -mx=9 "$ARCHIVE" "${archive_entries[@]}" >/dev/null
  )
else
  SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-0}
  [[ $SOURCE_DATE_EPOCH =~ ^[0-9]+$ ]] || \
    release_die "SOURCE_DATE_EPOCH must be a non-negative integer"
  if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    tar -C "$BIN_DIR" \
      --sort=name \
      --owner=0 \
      --group=0 \
      --numeric-owner \
      --mtime="@$SOURCE_DATE_EPOCH" \
      -cf - "${archive_entries[@]}" |
      gzip -n -9 > "$ARCHIVE"
  else
    COPYFILE_DISABLE=1 tar -C "$BIN_DIR" -cf - "${archive_entries[@]}" |
      gzip -n -9 > "$ARCHIVE"
  fi
fi

CURRENT_STAGE='archive member verification'
archive_members=()
if [[ $ARCHIVE_KIND == zip ]]; then
  while IFS= read -r member; do
    archive_members+=("$member")
  done < <(7z l -ba -slt "$ARCHIVE" | sed -n 's/^Path = //p' | tr -d '\r')
else
  while IFS= read -r member; do
    member=${member%$'\r'}
    archive_members+=("$member")
  done < <(tar -tzf "$ARCHIVE")
fi
(( ${#archive_members[@]} == ${#archive_entries[@]} )) || \
  release_die "release archive contains an unexpected number of entries"
for expected in "${archive_entries[@]}"; do
  member_count=0
  for member in "${archive_members[@]}"; do
    if [[ $member == "$expected" ]]; then
      (( member_count += 1 ))
    fi
  done
  (( member_count == 1 )) || release_die "release archive must contain exactly one $expected"
done

ARCHIVE_DIGEST=$(release_sha256_file "$ARCHIVE")
GUI_ARTIFACT_DIGEST=$(release_sha256_file "$GUI_ARTIFACT")
printf '%s  %s\n' "$ARCHIVE_DIGEST" "$ARCHIVE_NAME" > "$RELEASE_DIR/SHA256SUMS"
printf '%s  %s\n' "$GUI_ARTIFACT_DIGEST" "$GUI_ARTIFACT_NAME" >> "$RELEASE_DIR/SHA256SUMS"

mkdir -p -- "$(dirname -- "$LAST_RELEASE_FILE")"
LAST_RELEASE_TMP="$LAST_RELEASE_FILE.tmp.$$"
printf '%s\n' "$RELEASE_DIR" > "$LAST_RELEASE_TMP"
mv -- "$LAST_RELEASE_TMP" "$LAST_RELEASE_FILE"

CURRENT_STAGE=complete
printf '\nSUCCESS\n'
printf '  binaries:     %s\n' "$BIN_DIR"
printf '  archive:      %s\n' "$ARCHIVE"
printf '  SHA-256:      %s\n' "$ARCHIVE_DIGEST"
printf '  GUI package:  %s\n' "$GUI_ARTIFACT"
printf '  GUI SHA-256:  %s\n' "$GUI_ARTIFACT_DIGEST"
printf '  checksums:    %s\n' "$RELEASE_DIR/SHA256SUMS"
printf '  build log:    %s\n' "$LOG_FILE"
printf '  last release: %s\n' "$LAST_RELEASE_FILE"
