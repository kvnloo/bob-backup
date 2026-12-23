#!/usr/bin/env bash
# Bob regression suite: the 32 benchmark tasks against Sculta, 20 handmade
# degenerate scenes (bench/cases), then a block of seeded fuzz cases
# (bench/fuzz.py). Exits nonzero on any failure.
# Known-failing minimized repros in bench/regress/ are reported (XFAIL/XPASS)
# but do not affect the exit status unless STRICT_REGRESS=1.
#
#   bench/tests.sh                 # tasks + seeds 0:300
#   FUZZ_SEEDS=1000:1600 bench/tests.sh
#   SKIP_BUILD=1 bench/tests.sh
set -u -o pipefail
cd "$(dirname "$0")/.."
export SCULTA="${SCULTA:-/home/user/ext/sculta/target/release/sculta}"
export BOB="${BOB:-$PWD/bazel-bin/bob}"
export FUZZ_TIMEOUT="${FUZZ_TIMEOUT:-5}"
SEEDS="${FUZZ_SEEDS:-0:300}"
JOBS="${FUZZ_JOBS:-2}"
status=0

if [ -z "${SKIP_BUILD:-}" ]; then
    bazel build //:bob 2>&1 | tail -1 || exit 1
fi

echo "== tasks (bench/tasks vs Sculta)"
out=$(REPS=1 python3 bench/compare.py)
echo "$out" | grep -E '^(FAIL|.*BOB FAILED)' || true
summary=$(echo "$out" | grep -E '^[0-9]+/[0-9]+ match' || true)
echo "$summary"
if [ -z "$summary" ]; then
    echo "no summary line from bench/compare.py"
    status=1
else
    read -r got total <<<"$(echo "$summary" | sed -E 's#^([0-9]+)/([0-9]+).*#\1 \2#')"
    if [ "${got:-}" != "${total:-x}" ]; then status=1; fi
fi

echo "== handmade degenerate cases (bench/cases)"
if ! python3 bench/fuzz.py check --expect pass bench/cases/*.pipe; then status=1; fi

echo "== MCP server (tools/mcp)"
if ! python3 tools/mcp/test_mcp.py | grep -v '^ok '; then status=1; fi

echo "== live preview (tools/live)"
if ! python3 bench/test_live.py; then status=1; fi

echo "== batch runs and --set (bench/test_batch.py)"
if ! python3 bench/test_batch.py | grep -v '^ok '; then status=1; fi

echo "== unwrap UVs (bench/test_unwrap.py)"
if ! python3 bench/test_unwrap.py; then status=1; fi

echo "== transparent render (RGBA, corner alpha 0, centre alpha 255)"
tdir=$(mktemp -d)
printf 'b = box(1, 1, 1)\nrender(size=(64, 36), spp=4, transparent=true)\n' > "$tdir/t.pipe"
if ! "$BOB" render --out "$tdir/t.png" "$tdir/t.pipe" >/dev/null || ! python3 - "$tdir/t.png" <<'PY'
import struct, sys, zlib
d = open(sys.argv[1], "rb").read()
w, h, depth, ctype = struct.unpack(">IIBB", d[16:26])
raw, i = b"", 8
while i < len(d):
    n, kind = struct.unpack(">I4s", d[i : i + 8])
    raw += d[i + 8 : i + 8 + n] if kind == b"IDAT" else b""
    i += 12 + n
raw, s = zlib.decompress(raw), w * 4 + 1
rows, prev = [], bytearray(s - 1)
for y in range(h):  # undo the PNG row filters
    f, r = raw[y * s], bytearray(raw[y * s + 1 : (y + 1) * s])
    for x in range(len(r)):
        a, b = r[x - 4] if x >= 4 else 0, prev[x]
        c = prev[x - 4] if x >= 4 else 0
        p = a + b - c
        pr = a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else b if abs(p - b) <= abs(p - c) else c
        r[x] = (r[x] + [0, a, b, (a + b) // 2, pr][f]) & 255
    rows.append(r)
    prev = r
ok = ctype == 6 and depth == 8 and rows[0][3] == 0 and rows[h // 2][(w // 2) * 4 + 3] == 255
print("ok" if ok else "FAIL: colour type %d, corner alpha %d, centre alpha %d" % (ctype, rows[0][3], rows[h // 2][(w // 2) * 4 + 3]))
sys.exit(0 if ok else 1)
PY
then status=1; fi
rm -rf "$tdir"

echo "== native Metal sources still translate (tools/metal/test_compat.py)"
if ! python3 tools/metal/test_compat.py; then status=1; fi

echo "== fuzz seeds $SEEDS"
if ! python3 bench/fuzz.py run --seeds "$SEEDS" --jobs "$JOBS"; then status=1; fi

if ls bench/regress/*.pipe >/dev/null 2>&1; then
    echo "== known-bug repros (bench/regress, expected to fail)"
    python3 bench/fuzz.py check bench/regress/*.pipe | sed 's/^FAIL /XFAIL /'
    if [ "${PIPESTATUS[0]}" != 0 ] && [ -n "${STRICT_REGRESS:-}" ]; then status=1; fi
fi

echo "== result: $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
