#!/bin/sh
# Installs Bob, its agent skill, its MCP server (tools/mcp/bob-mcp.py) and `bob-live`, the live
# preview in a browser (tools/live).
#   Linux x86-64: the native binary.
#   macOS: a native program, with Metal on Apple Silicon. If it cannot be had or does not run, Bob is
#   compiled from its source where Rust and Xcode's Command Line Tools are installed, and else the
#   Linux binary runs through Docker (Docker Desktop, OrbStack or Colima).
#   BOB_NATIVE=1 never uses Docker, BOB_NATIVE=build always compiles, BOB_NATIVE=0 always uses Docker.
#   Other Linux CPUs: the Linux binary through Docker.
#   Windows: use tools/install.ps1 in PowerShell instead.
# Every program is checked against the release's SHA256SUMS before it takes the place of an older one.
# Usage: curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
set -eu
BIN="${BOB_DIR:-$HOME/.local/bin}"
RELEASE="${BOB_RELEASE_URL:-https://github.com/bndrwe/bob/releases/latest/download}"
# Until there is a release, the binary in the repo (dist/, built from main) is used instead.
DIST="${BOB_DIST_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/dist}"
SKILL_URL="${BOB_SKILL_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/skills/bob/SKILL.md}"
SKILL_DIR="${BOB_SKILL_DIR:-$HOME/.claude/skills/bob}"
MCP_URL="${BOB_MCP_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/tools/mcp/bob-mcp.py}"
LIVE_URL="${BOB_LIVE_URL:-https://raw.githubusercontent.com/bndrwe/bob/main/tools/live}"
SRC_URL="${BOB_SRC_URL:-https://github.com/bndrwe/bob/archive/refs/heads/main.tar.gz}"
NATIVE="${BOB_NATIVE:-auto}"
sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
# get NAME FILE: a program of the release, if its checksum is right. BOB_URL names another one, unchecked.
get() {
    rm -f "$2"
    if [ -n "${BOB_URL:-}" ]; then
        curl -fsSL -o "$2" "$BOB_URL"
        return
    fi
    for FROM in "$RELEASE" "$DIST"; do
        curl -fsSL -o "$2" "$FROM/$1" 2>/dev/null && curl -fsSL -o "$2.sums" "$FROM/SHA256SUMS" 2>/dev/null || continue
        WANT=$(sed -n "s/^\([0-9a-f]\{64\}\)  *[*]*$1\$/\1/p" "$2.sums")
        rm -f "$2.sums"
        if [ -n "$WANT" ] && [ "$(sha "$2")" = "$WANT" ]; then return; fi
        echo "$FROM/$1 has not the checksum it should have, so it is not used." >&2
    done
    rm -f "$2" "$2.sums"
    return 1
}
# To compile it: an arm64 Rust toolchain, Xcode's clang, arm64 Python.
can_build() {
    [ "$(uname -m)" = arm64 ] && command -v rustc >/dev/null 2>&1 && rustc -vV 2>/dev/null | grep -q '^host: aarch64-apple-darwin$' &&
        xcrun --find clang >/dev/null 2>&1 &&
        [ "$(python3 -c 'import platform; print(platform.machine())' 2>/dev/null)" = arm64 ]
}
# The program made for this Mac. The bob already installed stays unless the new one runs.
download() {
    case "$(uname -m)" in arm64) NAME=bob-macos-arm64 ;; *) NAME=bob-macos-x86_64 ;; esac
    get "$NAME" "$BIN/bob.new" && chmod +x "$BIN/bob.new" || return 1
    # Some apps mark what is downloaded in them, and macOS does not start such a program.
    xattr -d com.apple.quarantine "$BIN/bob.new" 2>/dev/null || :
    "$BIN/bob.new" version >/dev/null 2>&1 </dev/null && replace && return
    rm -f "$BIN/bob.new"
    return 1
}
replace() { mv -f "$BIN/bob.new" "$BIN/bob" && rm -f "$BIN/bob-linux-x86_64"; }
# Compiles Bob's current source with tools/metal/build.py. Nothing but the binary is kept.
build() {
    can_build || return 1
    SRC=$(mktemp -d) || return 1
    trap 'rm -rf "$SRC"' EXIT
    echo "Building Bob from source for Apple Silicon (under a minute)..." >&2
    curl -fsSL "$SRC_URL" | tar -xzf - -C "$SRC" --strip-components 1 &&
        python3 "$SRC/tools/metal/build.py" >&2 &&
        "$SRC/target/bob-metal" version >/dev/null &&
        cp "$SRC/target/bob-metal" "$BIN/bob.new" && replace
}
has_docker() { command -v docker >/dev/null 2>&1; }
mkdir -p "$BIN" "$SKILL_DIR"
curl -fsSL -o "$SKILL_DIR/SKILL.md" "$SKILL_URL"
curl -fsSL -o "$SKILL_DIR/scenes.md" "${SKILL_URL%/*}/scenes.md" || echo "scenes.md of the skill was not downloaded" >&2
# Where Bob runs: linux and mac (a program of its own) or docker.
MODE=docker
case "$(uname -s)-$(uname -m)" in
Linux-x86_64 | Linux-amd64) MODE=linux ;;
Darwin-*)
    if [ "$NATIVE" != 0 ]; then
        if { [ "$NATIVE" != build ] && download; } || build; then
            MODE=mac
        elif [ "$NATIVE" != auto ] || ! has_docker; then
            echo "There is no program for this Mac that runs. To compile Bob on Apple Silicon, install Rust" >&2
            echo "(https://rustup.rs) and Xcode's Command Line Tools (xcode-select --install); or install Docker" >&2
            echo "(Docker Desktop, OrbStack or Colima). Then run this again." >&2
            exit 1
        else
            echo "There is no program for this Mac that runs; using Docker instead." >&2
        fi
    fi
    ;;
esac
case "$MODE" in
linux)
    get bob-linux-x86_64 "$BIN/bob.new" || { echo "Bob could not be downloaded." >&2; exit 1; }
    chmod +x "$BIN/bob.new"
    mv -f "$BIN/bob.new" "$BIN/bob"
    ;;
mac) ;;
*)
    if ! has_docker; then
        echo "On this system Bob runs inside Docker. Install Docker Desktop, OrbStack or Colima, start it, then run this again." >&2
        exit 1
    fi
    get bob-linux-x86_64 "$BIN/bob.new" || { echo "Bob could not be downloaded." >&2; exit 1; }
    mv -f "$BIN/bob.new" "$BIN/bob-linux-x86_64"
    chmod +x "$BIN/bob-linux-x86_64"
    # On ARM hosts (Apple Silicon) Docker Desktop's default Rosetta emulation computes wrong
    # results for Bob (issue 34), so run the binary through QEMU in a native image instead.
    case "$(uname -m)" in
    x86_64 | amd64)
        IMG="--platform linux/amd64 alpine:3" RUN=""
        docker pull -q --platform linux/amd64 alpine:3 >/dev/null
        ;;
    *)
        IMG="bob-qemu" RUN="qemu-x86_64 "
        printf 'FROM alpine:3\nRUN apk add --no-cache qemu-x86_64\n' | docker build -q -t bob-qemu - >/dev/null
        ;;
    esac
    cat >"$BIN/bob" <<'SHIM'
#!/bin/sh
# Runs Bob's Linux binary in a small container. Files under your home folder and the
# current folder are visible to it at the same paths. --init lets Ctrl-C stop a run.
P=$0  # follow links to it; older macOS has no readlink -f
while [ -L "$P" ]; do
    L=$(readlink "$P")
    case $L in /*) P=$L ;; *) P=$(dirname "$P")/$L ;; esac
done
D=$(cd "$(dirname "$P")" && pwd)
set -- -v "$HOME:$HOME" -w "$PWD" @IMG@ @RUN@/usr/local/bin/bob "$@"
case "$PWD/" in "$HOME"/*) ;; *) set -- -v "$PWD:$PWD" "$@" ;; esac
exec docker run --rm -i --init -u "$(id -u):$(id -g)" -e HOME="$HOME" \
    -v "$D/bob-linux-x86_64:/usr/local/bin/bob:ro" "$@"
SHIM
    sed -i.bak -e "s|@IMG@|$IMG|" -e "s|@RUN@|$RUN|" "$BIN/bob" && rm -f "$BIN/bob.bak"
    chmod +x "$BIN/bob"
    ;;
esac
# Piped into sh, this script is stdin; docker run -i would swallow the rest of it.
V=$("$BIN/bob" version </dev/null)
# The MCP server is optional: a failed download does not stop the install.
if curl -fsSL -o "$BIN/bob-mcp.py" "$MCP_URL"; then chmod +x "$BIN/bob-mcp.py"; else rm -f "$BIN/bob-mcp.py"; fi
# So is the live preview, which uses the MCP server's file to find and run bob.
if [ -f "$BIN/bob-mcp.py" ] && curl -fsSL -o "$BIN/bob-live.py" "$LIVE_URL/bob-live.py" &&
    curl -fsSL -o "$BIN/bob-live.html" "$LIVE_URL/bob-live.html"; then
    cat >"$BIN/bob-live" <<'SHIM'
#!/bin/sh
# Live preview of a Bob script in the browser: bob-live scene.pipe
P=$0  # follow links to it; older macOS has no readlink -f
while [ -L "$P" ]; do
    L=$(readlink "$P")
    case $L in /*) P=$L ;; *) P=$(dirname "$P")/$L ;; esac
done
D=$(cd "$(dirname "$P")" && pwd)
[ -n "${BOB:-}" ] || BOB="$D/bob"
export BOB
exec python3 "$D/bob-live.py" "$@"
SHIM
    chmod +x "$BIN/bob-live"
else
    rm -f "$BIN/bob-live" "$BIN/bob-live.py" "$BIN/bob-live.html"
fi
case ":$PATH:" in *":$BIN:"*) ;; *) echo "Add $BIN to your PATH, e.g.: echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.profile" ;; esac
echo "$V installed in $BIN, skill in $SKILL_DIR/SKILL.md. Next: bob spec"
if [ -f "$BIN/bob-mcp.py" ]; then
    PY=$(command -v python3 || echo python3)
    command -v python3 >/dev/null 2>&1 || echo "The MCP server and bob-live need Python 3; install it first."
    echo "MCP (optional): claude mcp add -s user bob -e BOB=\"$BIN/bob\" -- \"$PY\" \"$BIN/bob-mcp.py\""
    echo "  other clients: https://github.com/bndrwe/bob/blob/main/tools/mcp/README.md"
fi
if [ -f "$BIN/bob-live" ]; then echo "Live 3D preview: bob-live scene.pipe"; fi
