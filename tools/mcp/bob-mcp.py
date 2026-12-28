#!/usr/bin/env python3
"""MCP server for Bob: lets any MCP client (Claude Desktop, Claude Code, Cursor, ...) model,
check and render with Bob. One file, Python 3.8+ standard library only.

It speaks MCP over stdio (newline-delimited JSON-RPC 2.0) and runs the `bob` command found
on PATH, or the one $BOB names. On Windows that is bob.exe, or an installer's bob.cmd that
runs Bob in WSL; elsewhere it may be a script that runs Bob in Docker.

Both protocol eras are served: the stateless 2026-07-28 revision (server/discover, version in
each request's _meta) and the initialize handshake of 2025-11-25 and earlier.

Environment:
  BOB              path to the bob command (default: bob on PATH)
  BOB_MCP_DIR      default working directory for relative paths (default: the server's
                   current directory, or ~/bob-mcp when that is / or not writable)
  BOB_MCP_TIMEOUT  seconds before a bob run is stopped (default 120 for eval, 900 for render)
"""

import base64
import difflib
import hashlib
import http.client
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import sys
import threading
import time
import zlib
from functools import reduce
from operator import add, floordiv, mul
from urllib.parse import urlsplit

SERVER_VERSION = "0.1.0"
MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
SUPPORTED = MODERN + LEGACY
WINDOWS = os.name == "nt"
FBX = os.environ.get("BOB_FBX") == "1"
MESH_EXTS = (".glb", ".stl", ".obj", ".3mf") + ((".fbx",) if FBX else ())
BATCH_EXTS = tuple(ext[1:] for ext in MESH_EXTS) + ("png",)
IMAGE_BYTES = 700_000  # largest PNG sent back as-is (base64 grows it by a third)
SHOW_WIDTH = 512  # default width of the picture sent back: images cost many tokens
INSTRUCTIONS = (
    "Bob builds solid parts and renders scenes from short scripts. Read spec once. eval checks "
    "every part: fix leaks, stray pieces and warnings. render with preview=true to check the look. "
    "Relative paths are in cwd."
)

STRING = {"type": "string"}
BOOLEAN = {"type": "boolean"}
STRINGS = {"type": "array", "items": STRING}
SOURCE = {"script": STRING, "path": STRING, "edits": {"type": "array", "items": STRINGS}}
TOOLS = [
    {
        "name": "spec",
        "description": "Bob's language reference. topic: none for the core; names (gear thread) for just these; "
        "or materials, scene, anim, rig, sculta, " + ("fbx, " if FBX else "") + "cli, all.",
        "inputSchema": {"type": "object", "properties": {"topic": STRING}},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "eval",
        "description": "Run a script: warnings, then a line per part (see Check in spec; WT=NO leaks; like copies as one, name_0..9). "
        "path (.pipe) keeps the script: then send only path, and edits [[old, new], ...]. "
        f"out: files to write ({' '.join(MESH_EXTS)}), the last part or all with scene=true. "
        "Many models: scripts {name: script} and/or sets [{var: value}, ...] (new "
        "top-level values); writes out_dir/<name>[_k].<ext> (glb), a JSON line each.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **SOURCE,
                "out": STRINGS,
                "scene": BOOLEAN,
                "scripts": {"type": "object", "additionalProperties": STRING},
                "sets": {"type": "array", "items": {"type": ["object", "string"]}},
                "out_dir": STRING,
                "ext": STRINGS,
                "cwd": STRING,
            },
        },
    },
    {
        "name": "render",
        "description": "Render script (or path, edits) to out (.png .gif .y4m) and show the PNG. preview: small. "
        "fast: drawn, not ray traced, if the user wants it fast or a draft (tell them); not for photoreal. "
        "size: WxH. show: width sent back (512; 0: none). frames>1 animates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **SOURCE,
                "out": STRING,
                "preview": BOOLEAN,
                "fast": BOOLEAN,
                "size": STRING,
                "spp": {"type": "integer"},
                "frames": {"type": "integer"},
                "show": {"type": "integer"},
                "cwd": STRING,
            },
            "required": ["out"],
        },
    },
    {
        "name": "live_preview",
        "description": "Link to a live view of path (.pipe) for the user, new on every save. "
        "script: write it to path first. lan: also a phone link. fast: drawn.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": STRING, "script": STRING, "lan": BOOLEAN, "fast": BOOLEAN, "stop": BOOLEAN, "cwd": STRING},
            "required": ["path"],
        },
    },
    {
        "name": "inspect",
        "description": "Check an .stl or .obj mesh (watertight, genus, volume, bbox).",
        "inputSchema": {"type": "object", "properties": {"path": STRING, "cwd": STRING}, "required": ["path"]},
        "annotations": {"readOnlyHint": True},
    },
]


if FBX:
    evaluation = next(tool for tool in TOOLS if tool["name"] == "eval")
    evaluation["inputSchema"]["properties"]["shapes"] = {
        "type": "object", "description": "for .fbx: {blink: 1}"
    }


class ToolError(Exception):
    """A problem the agent can fix: reported as a tool result with isError, not a protocol error."""


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# Finding and running bob


def find_bob():
    """The command list that runs bob, and how it runs: 'native', 'wsl' or 'cmd'."""
    env = os.environ.get("BOB")
    if env:
        path = os.path.expanduser(env)
        if not os.path.exists(path):
            path = shutil.which(path) or path
    elif WINDOWS:
        path = None
        for d in os.environ.get("PATH", "").split(os.pathsep) + [
            os.path.join(os.path.expanduser("~"), ".local", "bin")
        ]:
            for ext in (".exe", ".cmd", ".bat"):
                p = os.path.join(d.strip('"'), "bob" + ext)
                if d and os.path.isfile(p):
                    path = p
                    break
            if path:
                break
    else:
        path = shutil.which("bob") or shutil.which(os.path.expanduser("~/.local/bin/bob"))
    if not path or not os.path.exists(path):
        return None, None
    if path.lower().endswith((".cmd", ".bat")):
        # The Windows installer's bob.cmd hands its arguments to ~/.local/bin/bob in WSL.
        # Calling wsl.exe directly skips cmd.exe, whose quoting mangles % and ", and lets a
        # stopped run be killed as one process.
        try:
            with open(path, "r", errors="replace") as f:
                text = f.read()
        except OSError:
            text = ""
        m = re.search(r"wsl(?:\.exe)?\s+-e\s+sh\s+-c\s+\"[^\r\n]*?\bexec\s+(\S+)\s", text, re.I)
        if m:
            return ["wsl.exe", "-e", "sh", "-c", 'exec %s "$@"' % m.group(1), "bob"], "wsl"
        # Where bob.exe is installed, bob.cmd only starts it.
        exe = os.path.join(os.path.dirname(path), "bob.exe")
        if "%~dp0bob.exe" in text and os.path.isfile(exe):
            return [exe], "native"
        return [path], "cmd"
    return [path], "native"


def child_env():
    """The environment for bob. Apps started from the macOS Dock or Finder (Claude Desktop,
    Cursor) get a bare PATH without /usr/local/bin, so the Docker shim would not find docker."""
    env = dict(os.environ)
    if not WINDOWS:
        path = env.get("PATH", "/usr/bin:/bin").split(os.pathsep)
        home = os.path.expanduser("~")
        for d in ("/usr/local/bin", "/opt/homebrew/bin", home + "/.orbstack/bin", home + "/.docker/bin",
                  "/Applications/Docker.app/Contents/Resources/bin", home + "/.local/bin"):
            if d not in path and os.path.isdir(d):
                path.append(d)
        env["PATH"] = os.pathsep.join(path)
    return env


def default_dir():
    d = os.environ.get("BOB_MCP_DIR")
    if d:
        return os.path.abspath(os.path.expanduser(d))
    cwd = os.getcwd()
    # Desktop apps start servers in / or in their own install folder: no place for renders.
    apps = [os.environ.get(v) for v in ("LOCALAPPDATA", "APPDATA", "ProgramFiles", "ProgramFiles(x86)", "WINDIR")]
    apps = [os.path.normcase(os.path.abspath(a)) for a in apps + ["/Applications"] if a]
    here = os.path.normcase(cwd)
    inside_app = any(here == a or here.startswith(a.rstrip(os.sep) + os.sep) for a in apps)
    if os.path.dirname(cwd) != cwd and os.access(cwd, os.W_OK) and not inside_app:
        return cwd
    return os.path.join(os.path.expanduser("~"), "bob-mcp")


def work_dir(args):
    d = args.get("cwd")
    if d is not None and not isinstance(d, str):
        raise ToolError("cwd must be a string")
    base = default_dir()
    d = os.path.abspath(os.path.join(base, os.path.expanduser(d))) if d else base
    if not os.path.isdir(d):
        if d == base and not args.get("cwd"):
            try:
                os.makedirs(d, exist_ok=True)
            except OSError as e:
                raise ToolError("cannot use %s as the working directory: %s" % (d, e))
        else:
            raise ToolError("cwd %s is not a directory" % d)
    return d


def wsl_path(p):
    """A Windows path as WSL sees it: C:\\a\\b -> /mnt/c/a/b, \\\\wsl$\\Distro\\x -> /x."""
    m = re.match(r"^\\\\(?:\?\\)?(?:wsl\$|wsl\.localhost)\\[^\\]+(.*)$", p, re.I)
    if m:
        return m.group(1).replace("\\", "/") or "/"
    m = re.match(r"^([A-Za-z]):[\\/]?(.*)$", p)
    if m:
        rest = m.group(2).replace("\\", "/")
        return "/mnt/%s/%s" % (m.group(1).lower(), rest)
    return p.replace("\\", "/")


def bob_path(p, cwd, mode, nt=None):
    """How to name host path p to bob, which runs in cwd.

    Paths inside cwd become relative, which works everywhere: natively, in the Docker shim
    (it mounts the current folder) and in WSL (it starts in the same folder). Other absolute
    paths are converted for WSL, and passed unchanged otherwise.
    """
    nt = WINDOWS if nt is None else nt
    pm = __import__("ntpath") if nt else __import__("posixpath")
    full = pm.normpath(pm.join(cwd, pm.expanduser(p)))
    try:
        rel = pm.relpath(full, cwd)
    except ValueError:  # another drive on Windows
        rel = None
    if rel is not None and rel != pm.pardir and not rel.startswith(pm.pardir + pm.sep):
        out = rel.replace("\\", "/") if nt else rel
    elif mode == "wsl":
        out = wsl_path(full)
    else:
        out = full
    if mode == "cmd" and re.search(r'["%^&|<>!]', out):
        raise ToolError("path %r has characters bob.cmd cannot pass on; rename it or use cwd" % p)
    return out, full


def run_bob(argv, cwd, stdin, timeout, job):
    """Runs bob; returns (exit code, stdout, stderr)."""
    cmd, mode = find_bob()
    if cmd is None:
        raise ToolError(
            "bob was not found. Install it (https://github.com/bndrwe/bob, tools/install.sh or "
            "tools/install.ps1), put it on PATH, or set BOB to its path in the MCP server's env."
        )
    flags = 0x08000000 if WINDOWS else 0  # CREATE_NO_WINDOW: no console flashing up
    try:
        proc = subprocess.Popen(
            cmd + argv,
            cwd=cwd,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
    except OSError as e:
        raise ToolError("could not start %s: %s" % (cmd[0], e))
    job.proc = proc
    out, err = [], []

    def feed():
        try:
            if stdin:
                proc.stdin.write(stdin)
            proc.stdin.close()
        except OSError:
            pass

    def read_err():
        for line in iter(proc.stderr.readline, b""):
            s = line.decode("utf-8", "replace").rstrip("\r\n")
            err.append(s)

    threads = [
        threading.Thread(target=feed, daemon=True),
        threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True),
        threading.Thread(target=read_err, daemon=True),
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + timeout
    while True:
        try:
            proc.wait(timeout=1.0)
            break
        except subprocess.TimeoutExpired:
            pass
        if job.cancelled or time.monotonic() > deadline:
            stop(proc)
            if job.cancelled:
                raise Cancelled()
            raise ToolError(
                "bob did not finish within %d s and was stopped. Render smaller (size, spp, "
                "frames) or raise BOB_MCP_TIMEOUT." % timeout
            )
        job.progress()
    for t in threads[1:]:
        t.join(5)
    stdout = out[0].decode("utf-8", "replace") if out else ""
    return proc.returncode, stdout, "\n".join(err)


def stop(proc):
    if WINDOWS:
        subprocess.call(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=0x08000000,
        )
    else:
        proc.terminate()  # SIGTERM first: the Docker client passes it on to the container
    try:
        proc.wait(3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def timeout_for(default):
    try:
        return max(1, int(float(os.environ["BOB_MCP_TIMEOUT"])))
    except (KeyError, ValueError):
        return default


# ---------------------------------------------------------------------------------------------
# PNG: read back and shrink large renders so the agent can see them (bob writes 8-bit RGB or
# RGBA, Sub-filtered, which this decodes fast; the other filters are handled, only slower).


def png_read(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, ihdr = 8, [], None
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + n]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    w, h, depth, color, _, _, interlace = ihdr
    ch = {0: 1, 2: 3, 4: 2, 6: 4}.get(color)
    if w < 1 or h < 1 or depth != 8 or ch is None or interlace:
        raise ValueError("unsupported PNG format")
    raw = zlib.decompress(b"".join(idat))
    stride = w * ch
    if len(raw) < h * (stride + 1):
        raise ValueError("truncated PNG data")
    low, high = (int.from_bytes(b * stride, "little") for b in (b"\x7f", b"\x80"))
    mask = low + high
    rows, prev = [], bytes(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        if f == 0:
            cur = bytes(line)
        elif f == 1:
            # The whole row as one number: add it to itself, moved on by 1, 2, 4, ... pixels.
            x, by = int.from_bytes(line, "little"), 8 * ch
            while by < 8 * stride:
                t = x << by & mask
                x = (x & low) + (t & low) ^ (x ^ t) & high  # no carry from one byte to the next
                by *= 2
            cur = x.to_bytes(stride, "little")
        elif f == 2:
            x, t = int.from_bytes(line, "little"), int.from_bytes(prev, "little")
            cur = ((x & low) + (t & low) ^ (x ^ t) & high).to_bytes(stride, "little")
        else:
            cur = bytearray(line)
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                b = prev[i]
                if f == 3:
                    cur[i] = (cur[i] + ((a + b) >> 1)) & 255
                else:
                    c = prev[i - ch] if i >= ch else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                    cur[i] = (cur[i] + pr) & 255
            cur = bytes(cur)
        rows.append(cur)
        prev = cur
    return w, h, ch, color, rows


def add_up(rows):
    """The sums of the columns. Only a few rows go in nested maps, as thousands overflow the stack."""
    return list(reduce(lambda a, b: map(add, a, b), rows) if len(rows) < 10 else map(sum, zip(*rows)))


def png_shrink(w, h, ch, rows, k):
    """Box-filters the image down by whole factors up to k, keeping at least 1 px per side.
    RGBA colour is weighted by alpha, as bob writes straight alpha, so transparent edges keep
    their colour."""
    kx, ky = min(k, w), min(k, h)
    ow, oh = w // kx, h // ky
    # Fold partial boxes into the last column and row without changing preview dimensions.
    last_x = (ow - 1) * kx

    def boxes(band):
        if len(band) > 8:
            band = [add_up(band)]
        return add_up([r[x:last_x:kx] for r in band for x in range(kx)]) + [sum(sum(r[last_x:]) for r in band)]

    def divide(sums, by, half):
        return bytes(map(floordiv, map(add, sums, half), by))

    pairs = ch == 4 and kx == ky == 2 and w % 2 == 0
    if pairs:
        opaque_row = b"\xff" * w
        lo, bias = (int.from_bytes(b * ow, "little") for b in (b"\xff\0", b"\x02\0"))
        pair_row = bytearray(opaque_row * 2)
    out = []
    for oy in range(oh):
        band = rows[oy * ky : h if oy == oh - 1 else (oy + 1) * ky]
        if pairs and len(band) == 2 and all(r[3::4] == opaque_row for r in band):
            # One 16-bit sum per box, rounded to the nearest byte.
            for c in range(3):
                a, b = (int.from_bytes(r[c::4], "little") for r in band)
                s = (a & lo) + (a >> 8 & lo) + (b & lo) + (b >> 8 & lo)
                pair_row[c::4] = ((s + bias) >> 2).to_bytes(w, "little")[::2]
            out.append(bytes(pair_row))
            continue
        by = [kx * len(band)] * (ow - 1) + [(w - last_x) * len(band)]
        half = [n >> 1 for n in by]
        alpha = [r[3::4] for r in band] if ch == 4 else []
        clear = any(a.strip(b"\xff") for a in alpha)
        line = bytearray(b"\xff" * (ow * ch))
        if clear:
            sums = boxes(alpha)
            line[3::4] = divide(sums, by, half)
            by, half = [a or 1 for a in sums], [a >> 1 for a in sums]
        for c in range(min(ch, 3)):
            plane = [r[c::ch] for r in band]
            if clear:
                plane = [list(map(mul, p, a)) for p, a in zip(plane, alpha)]
            line[c::ch] = divide(boxes(plane), by, half)
        out.append(bytes(line))
    return ow, oh, out


def png_write(w, h, ch, color, rows):
    raw = bytearray()
    high = int.from_bytes(b"\x80" * (w * ch), "little")
    for r in rows:  # Sub filter, as bob writes it: all bytes of a row at once, with no borrow between them
        a, b = (int.from_bytes(v, "little") for v in (r, bytes(ch) + r[:-ch]))
        raw.append(1)
        raw += ((a | high) - (b & ~high) ^ (a ^ ~b) & high).to_bytes(w * ch, "little")

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def png_for_agent(path, width=SHOW_WIDTH):
    """The PNG at path as (bytes, note), shrunk by a whole factor to about width pixels wide
    (and under IMAGE_BYTES)."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        w, h = struct.unpack(">II", data[16:24])
    except struct.error:
        return None, "the PNG could not be read"
    if w < 1 or h < 1:
        return None, "the PNG could not be read"
    k = max(1, -(-w // max(width, 1)))
    if k == 1 and len(data) <= IMAGE_BYTES:
        return data, None
    try:
        w, h, ch, color, rows = png_read(data)
    except (ValueError, TypeError, zlib.error) as e:
        return None, "the PNG is too large to show (%s)" % e
    while True:
        if k > 1:
            ow, oh, small = png_shrink(w, h, ch, rows, k)
        else:
            ow, oh, small = w, h, rows
        out = png_write(ow, oh, ch, color, small)
        if len(out) <= IMAGE_BYTES or ow < 64:
            return out, "shown at %dx%d (the file is %dx%d)" % (ow, oh, w, h)
        k += 1


# ---------------------------------------------------------------------------------------------
# Tools


def text(s):
    return {"type": "text", "text": s}


def fold_copies(parts):
    """The parts with each run of 3 or more numbered ones (leaf_0, leaf_1, ...) that have the
    same checks as one entry, "leaf_0..93", with their count and the box around them all. A
    scene of 100 copies would otherwise cost thousands of tokens on every run. They are "copies"
    when they differ only in place; parts of other sizes, turned or not alike at all, are "parts"
    whose "sizes" vary."""
    runs = []  # [stem, first, last, stats, lo, hi]
    for name, part in parts.items():
        stem, _, num = name.rpartition("_")
        at = int(num) if stem and num.isdecimal() and str(int(num)) == num else None
        rest = {k: v for k, v in part.items() if k not in ("bbox_min", "bbox_max")}
        lo, hi = part.get("bbox_min"), part.get("bbox_max")
        r = runs[-1] if runs else None
        if r and r[2] is not None and at is not None and lo and hi and r[4] and r[0] == stem and at == r[2] + 1 and rest == r[3]:
            r[2], r[4], r[5] = at, list(map(min, r[4], lo)), list(map(max, r[5], hi))
            r[6].append((name, part))
        else:
            runs.append([stem, at, at, rest, lo, hi, [(name, part)]])
    out = {}
    for stem, first, last, rest, lo, hi, each in runs:
        label = "%s_%s..%s" % (stem, first, last)
        if len(each) < 3 or label in parts:
            out.update(each)
        else:
            sizes = [box_size(p) for _, p in each]
            same = all(abs(a - b) <= t + u for s, t in sizes for r, u in sizes[:1] for a, b in zip(s, r))
            head = {"copies": len(each)} if same else {"parts": len(each), "sizes": "vary"}
            out[label] = dict(head, **rest, bbox_min=lo, bbox_max=hi)
    return out


def box_size(part):
    """The size of a part's box, and how far it can be off: Bob gives 4 digits of each number."""
    lo, hi = part["bbox_min"], part["bbox_max"]
    return [b - a for a, b in zip(lo, hi)], 1e-3 * max(map(abs, lo + hi))


def report(code, stdout, stderr, drop=(), brief=False):
    """Bob's JSON report with its stderr (errors) in front; isError when it failed. brief: of the
    parts, only those that leak (eval gives the rest)."""
    ok = code == 0
    try:
        rep = json.loads(stdout)
        ok = ok and not (isinstance(rep, dict) and rep.get("ok") is False)
        if isinstance(rep, dict):
            for k in drop:
                rep.pop(k, None)
            if isinstance(rep.get("parts"), dict):
                rep["parts"] = fold_copies(rep["parts"])
                if brief:
                    rep["parts"] = {k: v for k, v in rep["parts"].items() if not v.get("watertight")}
                    if not rep["parts"]:
                        del rep["parts"]
        stdout = json.dumps(rep, separators=(",", ":"))
    except ValueError:
        pass
    parts = []
    if stderr.strip():
        parts.append(stderr.strip())
    if stdout.strip():
        parts.append(stdout.strip())
    return "\n".join(parts) or "(no output, exit code %d)" % code, not ok


def get_str(args, key, required=False):
    v = args.get(key)
    if v is None:
        if required:
            raise ToolError("missing argument: %s" % key)
        return None
    if not isinstance(v, str):
        raise ToolError("%s must be a string" % key)
    return v


def get_int(args, key, lo, hi):
    v = args.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or not lo <= v <= hi:
        raise ToolError("%s must be a whole number from %d to %d" % (key, lo, hi))
    return int(v)


def prepare_out(p, cwd, mode, exts):
    if not p.lower().endswith(exts):
        raise ToolError("%s: the file must end in %s" % (p, " ".join(exts)))
    arg, full = bob_path(p, cwd, mode)
    parent = os.path.dirname(full)
    if parent and not os.path.isdir(parent):
        try:
            os.makedirs(parent)
        except OSError as e:
            raise ToolError("cannot create %s: %s" % (parent, e))
    return arg


def edited(script, edits):
    """The script with each [old, new] of edits done in turn. An old text that is not there just once is an
    error, so that nothing else than what was meant changes."""
    if not isinstance(edits, list):
        raise ToolError("edits is a list of [old, new]")
    for i, e in enumerate([edits] if edits and all(isinstance(x, str) for x in edits) else edits, 1):
        if not isinstance(e, list) or len(e) != 2 or not all(isinstance(x, str) for x in e) or not e[0]:
            raise ToolError("edit %d is not [old, new]; nothing was changed" % i)
        n = script.count(e[0])
        if n > 1:
            raise ToolError("edit %d: its old text is there %d times: give more of it; nothing was changed" % (i, n))
        if n == 0:
            near = difflib.get_close_matches(e[0].strip().split("\n")[0], script.split("\n"), 1, 0.4)
            raise ToolError("edit %d: its old text is not in the script; nothing was changed%s" % (i, "; near it: " + near[0] if near else ""))
        script = script.replace(e[0], e[1])
    return script


def script_path(path, cwd):
    if not path.lower().endswith(".pipe"):
        raise ToolError("path must be a .pipe file")
    return os.path.normpath(os.path.join(cwd, os.path.expanduser(path)))


def get_script(args, cwd):
    """The script of a call: script, or else what path has, with the edits done. A path keeps it for the next call."""
    script, path, edits = get_str(args, "script"), get_str(args, "path"), args.get("edits")
    if path is None:
        if script is None:
            raise ToolError("missing argument: script, or path of a .pipe file that has it")
        return script if edits is None else edited(script, edits)
    full = script_path(path, cwd)
    try:
        old = None
        if os.path.isfile(full):
            with open(full, "r", encoding="utf-8") as f:
                old = f.read()
        elif script is None:
            raise ToolError("%s: no such file; send script too, once" % full)
        new = old if script is None else script
        if edits is not None:
            new = edited(new, edits)
        if new != old:
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(new)
    except (OSError, UnicodeDecodeError) as e:
        raise ToolError("%s: %s" % (full, e))
    return new


_spec_cache = {}


def tool_spec(args, job):
    topic = get_str(args, "topic") or ""
    if not re.match(r"^[A-Za-z0-9_=, -]{0,200}$", topic):
        raise ToolError("topic is a word such as materials or gear, or several")
    said, before = [], []
    for word in dict.fromkeys(topic.replace(",", " ").split() or [""]):
        if word not in _spec_cache:
            code, out, err = run_bob(["spec"] + ([word] if word else []), default_dir_or_home(), None, 60, job)
            if code != 0:
                raise ToolError((err or out).strip() or "bob spec failed")
            _spec_cache[word] = out.strip("\n")
        # A line that is said of two of them comes once.
        said += [l for l in _spec_cache[word].split("\n") if l not in before]
        before = list(said)
    return [text("\n".join(said))], False


def default_dir_or_home():
    d = default_dir()
    return d if os.path.isdir(d) else os.path.expanduser("~")


def bob_value(v):
    """A JSON value as a Bob expression: a string is a Bob string, a list a tuple."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        # Bob keeps a string literal exactly as written between the quotes: no escapes.
        # Pick the quote the value does not contain rather than escaping it.
        q = "'" if '"' in v and "'" not in v else '"'
        if q in v:
            raise ToolError("a string value with both ' and \" cannot be written as a Bob string")
        return q + v + q
    if isinstance(v, list):
        return "(" + ", ".join(bob_value(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    raise ToolError("set values are numbers, strings, booleans or lists")


def variant(d):
    """{"w": 1.2, "top": "steel"} as w=1.2;top="steel" (a string is passed on as it is)."""
    if isinstance(d, str):
        return d
    if not isinstance(d, dict) or not d:
        raise ToolError("each item of sets is an object such as {\"w\": 1.2} or a string w=1.2;h=2")
    for k in d:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ToolError("%r is not a variable name" % k)
    return ";".join("%s=%s" % (k, bob_value(v)) for k, v in d.items())


def shape_args(args):
    if "shapes" not in args:
        return []
    if not FBX:
        raise ToolError("shapes requires the FBX build and BOB_FBX=1")
    shapes = args["shapes"]
    if not isinstance(shapes, dict):
        raise ToolError("shapes must be an object with one parameter per FBX blend shape")
    argv = []
    for key, value in shapes.items():
        argv += ["--shape", variant({key: value})]
    return argv


def case_insensitive(directory):
    """Ask the export directory itself, without touching an existing output."""
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".bob-batch-", suffix=".A") as probe:
            return os.path.exists(probe.name[:-1] + "a")
    except OSError as e:
        raise ToolError("cannot check file names in %s: %s" % (directory, e))


def tool_batch(args, job):
    """Many models in one bob run: scripts {name: script}, each with every variant in sets."""
    scripts = args.get("scripts")
    cwd = work_dir(args)
    if scripts is None:
        scripts = {"model": get_script(args, cwd)}
    elif any(args.get(k) is not None for k in ("script", "path", "edits")):
        raise ToolError("give script or scripts, not both")
    if not isinstance(scripts, dict) or not scripts or not all(isinstance(v, str) for v in scripts.values()):
        raise ToolError("scripts must be an object {name: script}")
    for n in scripts:
        if not re.match(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$", n):
            raise ToolError("%r: a name is letters, digits, _ . -" % n)
    sets = args.get("sets") or []
    if not isinstance(sets, list):
        raise ToolError("sets must be a list")
    if args.get("out"):
        raise ToolError("a batch writes with out_dir and ext, not out")
    _, mode = find_bob()
    # --json: Bob prints JSON for a batch, but a lone script with no variants or
    # out_dir is not a batch, and would otherwise print its human report.
    argv = ["eval", "--json"] + shape_args(args)
    for v in sets:
        argv += ["--variant", variant(v)]
    out_dir = get_str(args, "out_dir")
    exts = args.get("ext") or (["glb"] if out_dir else [])
    if isinstance(exts, str):
        exts = [exts]
    if not isinstance(exts, list):
        raise ToolError("ext must be a list of file types")
    exts = [e.lower().lstrip(".") if isinstance(e, str) else e for e in exts]
    for e in exts:
        if e not in BATCH_EXTS:
            raise ToolError("ext is " + ", ".join(BATCH_EXTS[:-1]) + " or png")
    if out_dir:
        arg, full = bob_path(out_dir, cwd, mode)
        out_dir = full
        try:
            os.makedirs(full, exist_ok=True)
        except OSError as e:
            raise ToolError("cannot create %s: %s" % (full, e))
        # cwd and out_dir may be on volumes with different case rules.
        seen = {}
        for name in scripts:
            other = seen.setdefault(name.lower(), name)
            if other != name:
                if case_insensitive(full):
                    raise ToolError("%r and %r would write the same file in %s" % (other, name, full))
                break
        argv += ["--out-dir", arg]
    for e in exts:
        argv += ["--ext", e]
    if args.get("scene"):
        argv.append("--scene")
    # The scripts go in a folder inside cwd, so that bob reaches them in Docker and WSL too.
    tmp = tempfile.mkdtemp(prefix=".bob-batch-", dir=cwd)
    try:
        for name, src in scripts.items():
            path = os.path.join(tmp, name + ".pipe")
            try:
                # Let the filesystem decide whether Frame and frame are distinct.
                with open(path, "x", encoding="utf-8") as f:
                    f.write(src)
            except FileExistsError:
                raise ToolError("%r: same file as another script here; choose distinct names" % name)
            argv.append(bob_path(path, cwd, mode)[0])
        n = len(scripts) * max(1, len(sets))
        code, out, err = run_bob(argv, cwd, None, timeout_for(max(120, 30 * n)), job)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lines, good, frames = [], 0, False
    only = list(scripts)[0] if len(scripts) == 1 else None
    for line in out.splitlines():
        try:
            rep = json.loads(line)
        except ValueError:
            continue
        named = rep.pop("script", None)
        name = os.path.splitext(os.path.basename(named))[0] if named else (only or "")
        if sets:  # bob runs each script's variants in order: name_0, name_1, ...
            name = "%s_%d" % (name, len(lines) % len(sets))
        frames = frames or len(rep.get("written") or []) > len(exts)  # one PNG per frame
        for key in ("elapsed_ms", "written", "set"):
            rep.pop(key, None)
        if isinstance(rep.get("parts"), dict):
            rep["parts"] = fold_copies(rep["parts"])
        good += rep.get("ok") is True
        lines.append(dict({"name": name}, **rep))
    head = "%d/%d ok" % (good, n)
    if exts:
        where = os.path.normpath(os.path.join(cwd, out_dir)) if out_dir else cwd
        head += "; files: " + os.path.join(where, "<name>." + "|".join(exts))
        if frames:
            head += " (frames: <name>_0000.png, ...)"
    body = [head] + ([err.strip()] if err.strip() else []) + [json.dumps(x, separators=(",", ":")) for x in lines]
    return [text("\n".join(body))], good < n


def tool_eval(args, job):
    if any(args.get(k) is not None for k in ("scripts", "sets", "out_dir")) or args.get("ext"):
        return tool_batch(args, job)
    cwd = work_dir(args)
    script = get_script(args, cwd)
    _, mode = find_bob()
    argv = ["eval"] + shape_args(args)
    outs = args.get("out") or []
    if isinstance(outs, str):
        outs = [outs]
    if not isinstance(outs, list) or not all(isinstance(o, str) for o in outs):
        raise ToolError("out must be a list of file paths")
    for o in outs:
        argv += ["--out", prepare_out(o, cwd, mode, MESH_EXTS)]
    if args.get("scene"):
        argv.append("--scene")
    argv.append("-")
    code, out, err = run_bob(argv, cwd, script.encode("utf-8"), timeout_for(120), job)
    # The text report says the same as the JSON in about half the size; its first line has the time
    # and its last ones the files, which are named below as the host sees them.
    lines = [l for l in out.splitlines() if not l.startswith(("OK [", "wrote "))]
    msg, failed = "\n".join([l for l in [err.strip()] + lines if l]) or "(no output, exit code %d)" % code, code != 0
    if outs and not failed:
        msg += "\nwrote: " + ", ".join(os.path.normpath(os.path.join(cwd, os.path.expanduser(o))) for o in outs)
    return [text(msg)], failed


def render_paths(cwd, out, written, path=os.path):
    """Bob writes every frame next to out. Keep the host directory, since Bob may
    report a WSL path like /mnt/d/renders/a_0000.png, and take just the filenames."""
    target = path.normpath(path.join(cwd, path.expanduser(out)))
    parent = path.dirname(target)
    return [path.join(parent, path.basename(w)) for w in written] or [target]


def tool_render(args, job):
    out = get_str(args, "out", True)
    cwd = work_dir(args)
    script = get_script(args, cwd)
    _, mode = find_bob()
    argv = ["eval", "--json", "--render", prepare_out(out, cwd, mode, (".png", ".gif", ".y4m"))]
    size = get_str(args, "size")
    if size is not None:
        if not re.match(r"^\d{1,5}x\d{1,5}$", size.strip()):
            raise ToolError("size must look like 640x360")
        argv += ["--size", size.strip()]
    spp = get_int(args, "spp", 1, 65536)
    if spp:
        argv += ["--spp", str(spp)]
    frames = get_int(args, "frames", 1, 10000)
    if frames:
        argv += ["--frames", str(frames)]
    if args.get("preview"):
        argv.append("--preview")
    if args.get("fast"):
        argv.append("--fast")
    show = get_int(args, "show", 0, 8192)
    show = SHOW_WIDTH if show is None else show
    argv.append("-")
    code, stdout, err = run_bob(argv, cwd, script.encode("utf-8"), timeout_for(900), job)
    msg, failed = report(code, stdout, err, ("written", "elapsed_ms", "render"), True)
    content = []
    if not failed:
        try:
            written = json.loads(stdout).get("written") or []
        except ValueError:
            written = []
        host = render_paths(cwd, out, written)
        shown = len(host) if len(host) <= 4 else 2
        names = host[:shown] + (["... (%d files)" % len(host), host[-1]] if shown < len(host) else [])
        msg = "wrote: " + ", ".join(names) + "\n" + msg
        first = host[0]
        if show and first.lower().endswith(".png") and os.path.isfile(first):
            data, note = png_for_agent(first, show)
            if note:
                msg += "\nimage " + note
            if data:
                content.append({"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": "image/png"})
    return [text(msg)] + content, failed


def tool_inspect(args, job):
    p = get_str(args, "path", True)
    cwd = work_dir(args)
    _, mode = find_bob()
    arg, full = bob_path(p, cwd, mode)
    if not os.path.isfile(full):
        raise ToolError("%s: no such file" % full)
    code, out, err = run_bob(["inspect", arg], cwd, None, timeout_for(120), job)
    msg, failed = report(code, out, err)
    return [text(msg)], failed


_previews = {}  # script path: (bob-live process, the links it printed)
_previews_lock = threading.Lock()


def close_preview(full):
    proc, _ = _previews.pop(full, (None, None))
    if proc is None or proc.poll() is not None:
        return False
    try:
        proc.stdin.close()  # bob-live --stdin cleans up and stops
        proc.wait(5)
    except (OSError, subprocess.TimeoutExpired):
        stop(proc)
    return True


def preview_state(link):
    u = urlsplit(link)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    try:
        c.request("GET", "/state" + ("?" + u.query if u.query else ""))
        return json.loads(c.getresponse().read())
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise ToolError("the live preview does not answer: %s" % e)
    finally:
        c.close()


def read_script(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def script_id(script):
    """What bob-live puts in its state to say which text of the script the state is of."""
    return hashlib.sha256(script.encode("utf-8", "replace")).hexdigest()[:16]


def tool_live(args, job):
    cwd = work_dir(args)
    path = get_str(args, "path", True)
    if args.get("stop"):
        full = os.path.normpath(os.path.join(cwd, os.path.expanduser(path)))
        with _previews_lock:
            return [text("closed" if close_preview(full) else "it was not open")], False
    full = script_path(path, cwd)
    here = os.path.dirname(os.path.realpath(__file__))
    live = next((p for p in (os.path.join(here, "bob-live.py"), os.path.join(here, "..", "live", "bob-live.py")) if os.path.isfile(p)), None)
    if live is None:
        raise ToolError("bob-live.py is not beside bob-mcp.py; run Bob's installer again")
    lan, fast = bool(args.get("lan")), bool(args.get("fast"))
    with _previews_lock:
        proc, info = _previews.get(full, (None, None))
        if proc is not None and (proc.poll() is not None or (lan and "lan" not in info) or fast != ("fast" in info)):
            close_preview(full)
            proc = None
        get_script(args, cwd)
        if proc is None:
            proc = subprocess.Popen(
                [sys.executable, live, full, "--json", "--stdin", "--cwd", cwd] + (["--lan"] if lan else []) + (["--fast"] if fast else []),
                cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=0x08000000 if WINDOWS else 0,
            )
            try:
                info = json.loads(proc.stdout.readline())
            except ValueError:
                raise ToolError("the live preview did not start: " + proc.stderr.read().decode("utf-8", "replace").strip()[-500:])
            if fast:
                info["fast"] = True
            _previews[full] = (proc, info)
    end = time.monotonic() + 30
    want = None
    while True:
        s = preview_state(info["url"])
        # A build or a render of the text before this one can still end meanwhile: take only a
        # state that is of the file as it is now.
        try:
            want = script_id(read_script(full))
        except OSError:
            pass
        done = s["status"] != "building" and s.get("src", want) == want
        if done or time.monotonic() > end:
            break
        if job.cancelled:
            raise Cancelled()
        time.sleep(0.03)
    msg = info["url"] + ("\non a phone: " + info["lan"] if "lan" in info else "") + "\nupdates on every save of " + full + "\n"
    if not done:
        return [text(msg + "still building")], False
    if s["status"] == "error":
        return [text(msg + "error: " + s["error"]["message"])], True
    return [text(msg + "\n".join(["ok, %d parts" % len(s["parts"])] + s["warnings"]))], False


HANDLERS = {"spec": tool_spec, "eval": tool_eval, "render": tool_render, "live_preview": tool_live, "inspect": tool_inspect}


# ---------------------------------------------------------------------------------------------
# JSON-RPC over stdio

_write_lock = threading.Lock()
_jobs = {}
_jobs_lock = threading.Lock()


def send(msg):
    line = json.dumps(msg, separators=(",", ":"), ensure_ascii=False) + "\n"
    with _write_lock:
        sys.stdout.buffer.write(line.encode("utf-8"))
        sys.stdout.buffer.flush()


def log(s):
    sys.stderr.write("bob-mcp: %s\n" % s)
    sys.stderr.flush()


def server_meta():
    return {"io.modelcontextprotocol/serverInfo": {"name": "bob", "version": SERVER_VERSION}}


class Reply:
    """Where a request's response goes: out at once, or into its batch's array."""

    def __init__(self, batch=None):
        self.batch = batch

    def send(self, msg):
        if self.batch is None:
            send(msg)
        else:
            self.batch.done(msg)

    def close(self):
        """The request will never answer (it was cancelled): let its batch finish."""
        if self.batch is not None:
            self.batch.done(None)


class Batch:
    """A JSON-RPC batch request: its answers go out together, as one array."""

    def __init__(self, n):
        self.left = n
        self.msgs = []
        self.lock = threading.Lock()

    def done(self, msg):
        with self.lock:
            if msg is not None:
                self.msgs.append(msg)
            self.left -= 1
            if self.left == 0 and self.msgs:
                send(self.msgs)


SINGLE = Reply()


def result(rid, res, reply=SINGLE):
    res.setdefault("resultType", "complete")
    res.setdefault("_meta", {}).update(server_meta())
    reply.send({"jsonrpc": "2.0", "id": rid, "result": res})


def error(rid, code, message, data=None, reply=SINGLE):
    e = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    reply.send({"jsonrpc": "2.0", "id": rid, "error": e})


class Job:
    def __init__(self, rid, token, reply=SINGLE):
        self.rid, self.token, self.reply = rid, token, reply
        self.cancelled, self.proc = False, None
        self.count, self.last = 0, time.monotonic()

    def progress(self):
        """A progress notification every 5 s, when the client asked for them, keeps long renders
        from hitting client timeouts that reset on progress."""
        if self.token is None:
            return
        now = time.monotonic()
        if now - self.last < 5 or self.cancelled:
            return
        self.last = now
        self.count += 1
        p = {"progressToken": self.token, "progress": self.count, "message": "bob is running"}
        send({"jsonrpc": "2.0", "method": "notifications/progress", "params": p})


def call_tool(job, params):
    rid = job.rid
    name = params.get("name")
    args = params.get("arguments") or {}
    try:
        if job.cancelled:
            raise Cancelled()
        if not isinstance(args, dict):
            raise ToolError("arguments must be an object")
        content, failed = HANDLERS[name](args, job)
        res = {"content": content, "isError": failed}
    except Cancelled:
        job.cancelled = True
    except ToolError as e:
        res = {"content": [text(str(e))], "isError": True}
    except Exception as e:  # a bug here should still reach the agent as a readable result
        log("tool %s failed: %r" % (name, e))
        res = {"content": [text("bob-mcp internal error: %r" % (e,))], "isError": True}
    finally:
        with _jobs_lock:
            _jobs.pop(rid, None)
    if not job.cancelled:
        result(rid, res, job.reply)
    else:
        job.reply.close()


def capabilities():
    return {"tools": {"listChanged": False}}


def handle(msg, reply=SINGLE):
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request", reply=reply)
        return
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}
    if not isinstance(method, str):
        if "id" in msg and ("result" in msg or "error" in msg):
            return  # a response to nothing we sent; ignore
        error(rid, -32600, "Invalid Request", reply=reply)
        return
    if "id" not in msg:  # notification
        if method == "notifications/cancelled":
            with _jobs_lock:
                job = _jobs.get(params.get("requestId"))
            if job:
                job.cancelled = True
        return
    if not isinstance(params, dict):
        error(rid, -32602, "params must be an object", reply=reply)
        return
    meta = params.get("_meta") or {}
    version = meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(meta, dict) else None
    if version is not None and version not in SUPPORTED:
        error(rid, -32022, "Unsupported protocol version", {"supported": SUPPORTED, "requested": version}, reply=reply)
        return
    if method == "initialize":
        asked = params.get("protocolVersion")
        result(
            rid,
            {
                "protocolVersion": asked if asked in LEGACY else LEGACY[0],
                "capabilities": capabilities(),
                "serverInfo": {"name": "bob", "title": "Bob", "version": SERVER_VERSION},
                "instructions": INSTRUCTIONS,
            },
            reply,
        )
    elif method == "server/discover":
        result(
            rid,
            {
                "supportedVersions": SUPPORTED,
                "capabilities": capabilities(),
                "instructions": INSTRUCTIONS,
                "ttlMs": 3600000,
                "cacheScope": "public",
            },
            reply,
        )
    elif method == "ping":
        result(rid, {}, reply)
    elif method == "tools/list":
        result(rid, {"tools": TOOLS, "ttlMs": 3600000, "cacheScope": "public"}, reply)
    elif method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str) or name not in HANDLERS:
            error(rid, -32602, "Unknown tool: %s" % (name,), reply=reply)
            return
        token = meta.get("progressToken") if isinstance(meta, dict) else None
        job = Job(rid, token, reply)
        with _jobs_lock:
            _jobs[rid] = job
        try:
            threading.Thread(target=call_tool, args=(job, params), daemon=True).start()
        except RuntimeError:
            with _jobs_lock:
                _jobs.pop(rid, None)
            error(rid, -32603, "Unable to start tool worker", reply=reply)
    elif method in ("resources/list", "prompts/list"):
        key = method.split("/")[0]
        result(rid, {key: [], "ttlMs": 3600000, "cacheScope": "public"}, reply)
    else:
        error(rid, -32601, "Method not found: %s" % method, reply=reply)


def replies_to(m):
    """Whether a message gets a response: not a notification, and not a response."""
    if not isinstance(m, dict) or m.get("jsonrpc") != "2.0":
        return True
    if not isinstance(m.get("method"), str):
        return not ("id" in m and ("result" in m or "error" in m))
    return "id" in m


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help", "--version"):
        print(__doc__.strip() if sys.argv[1] != "--version" else SERVER_VERSION)
        return
    cmd, mode = find_bob()
    log("bob is %s (%s); working directory %s" % (" ".join(cmd) if cmd else "NOT FOUND", mode, default_dir()))
    for line in iter(sys.stdin.buffer.readline, b""):
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            error(None, -32700, "Parse error")
            continue
        if isinstance(msg, list) and not msg:
            error(None, -32600, "Invalid Request")  # an empty batch
            continue
        # A batch is answered with one array, so each request's reply is collected.
        batch = Batch(sum(1 for m in msg if replies_to(m))) if isinstance(msg, list) else None
        for m in msg if isinstance(msg, list) else [msg]:
            reply = Reply(batch) if batch else SINGLE
            try:
                handle(m, reply)
            except Exception as e:
                log("error handling message: %r" % (e,))
                if replies_to(m):
                    error(m.get("id") if isinstance(m, dict) else None, -32603, "Internal error", reply=reply)
    # stdin closed: stop any bob still running, then exit.
    with _jobs_lock:
        jobs = list(_jobs.values())
    for job in jobs:
        job.cancelled = True
        if job.proc and job.proc.poll() is None:
            stop(job.proc)
    for full in list(_previews):
        close_preview(full)


if __name__ == "__main__":
    main()
