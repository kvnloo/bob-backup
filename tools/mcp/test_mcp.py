#!/usr/bin/env python3
"""Tests bob-mcp.py as a real MCP client would: starts the server over stdio, lists its tools
and calls each one with real Bob scripts. Python standard library only.

  python3 tools/mcp/test_mcp.py        # uses $BOB, else bob on PATH, else dist/bob-linux-x86_64
  python3 tools/mcp/test_mcp.py -v     # also prints every message sent and received
"""

import base64
import hashlib
import importlib.util
import json
import ntpath
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request
import zlib
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SERVER = os.path.join(HERE, "bob-mcp.py")
VERBOSE = "-v" in sys.argv
FAILS = []
FBX = os.environ.get("BOB_FBX") == "1"

NEAR_MISS = """units("mm")
cup = cyl(40, 90, segs=48) | shell(3)
handle = torus(25, 5, segs=24, rings=12, rot=(90, 0, 0), at=(70.5, 0, 0))
"""
JOINED = """units("mm")
cup = cyl(40, 90, segs=48) | shell(3)
  | add(torus(25, 5, segs=24, rings=12, rot=(90, 0, 0), at=(65, 0, 0)))
"""
SCENE = """plate = box(4, 2, 0.4) | bevel(vertical, 0.3, segs=4) | cut(cyl(0.5, 0.6, segs=48))
  | mat("steel")
light("area", at=(-3,-4,5), look=(0,0,0), power=900, size=3)
camera((4.2,-5.0,3.4), (0,0,0), fov=34)
"""


def find_bob():
    for b in (os.environ.get("BOB"), shutil.which("bob"),
              os.path.join(ROOT, "bazel-bin", "bob"), os.path.join(ROOT, "dist", "bob-linux-x86_64")):
        if b and os.path.isfile(b):
            return os.path.abspath(b)
    sys.exit("no bob found: set BOB")


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


class Client:
    def __init__(self, env=None, cwd=None):
        e = dict(os.environ)
        e.update(env or {})
        self.p = subprocess.Popen([sys.executable, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=e, cwd=cwd)
        self.q = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self.p.stderr.read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            msg = json.loads(line)
            if VERBOSE:
                print("  <- " + clip(line.decode().strip()))
            self.q.put(msg)

    def send(self, msg):
        line = json.dumps(msg)
        if VERBOSE:
            print("  -> " + clip(line))
        self.p.stdin.write(line.encode() + b"\n")
        self.p.stdin.flush()

    def request(self, method, params=None, timeout=120, notes=None):
        self.next_id += 1
        rid = self.next_id
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        while True:
            m = self.q.get(timeout=timeout)
            if m.get("id") == rid:
                return m
            if notes is not None and "method" in m:
                notes.append(m)

    def call(self, name, args, **kw):
        return self.request("tools/call", {"name": name, "arguments": args}, **kw)

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


def clip(s, n=400):
    return s if len(s) <= n else s[:n] + "... (%d chars)" % len(s)


def body(resp):
    r = resp.get("result") or {}
    return "\n".join(c.get("text", "") for c in r.get("content", []) if c["type"] == "text")


def images(resp):
    return [c for c in (resp.get("result") or {}).get("content", []) if c["type"] == "image"]


def png_size(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def load_server():
    spec = importlib.util.spec_from_file_location("bob_mcp", SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_protocol(c):
    r = c.request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                 "clientInfo": {"name": "test", "version": "1"}})
    check(r["result"]["protocolVersion"] == "2025-11-25", "initialize echoes 2025-11-25")
    c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    r = c.request("initialize", {"protocolVersion": "2099-01-01", "capabilities": {}})
    check(r["result"]["protocolVersion"] == "2025-11-25", "initialize with an unknown version gets 2025-11-25")
    check(c.request("ping")["result"].get("resultType") == "complete", "ping")
    r = c.request("tools/list")
    names = [t["name"] for t in r["result"]["tools"]]
    check(names == ["spec", "eval", "render", "live_preview", "inspect"], "tools/list: %s" % names)
    check(len(json.dumps(r["result"]["tools"])) < 2800, "tool schemas stay small (%d chars)" % len(json.dumps(r["result"]["tools"])))
    evaluation = r["result"]["tools"][1]
    check(("shapes" in evaluation["inputSchema"]["properties"]) == FBX, "eval schema matches the FBX setting")
    check((".fbx" in evaluation["description"]) == FBX, "eval formats match the FBX setting")
    modern = {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientCapabilities": {}}}
    r = c.request("server/discover", modern)
    check("2026-07-28" in r["result"]["supportedVersions"] and r["result"]["ttlMs"] > 0, "server/discover (2026-07-28)")
    r = c.request("tools/list", modern)
    check(len(r["result"]["tools"]) == 5 and r["result"]["cacheScope"] == "public", "stateless tools/list")
    r = c.request("tools/list", {"_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01"}})
    check(r.get("error", {}).get("code") == -32022, "unsupported version gives -32022")
    check(c.request("nope/nope").get("error", {}).get("code") == -32601, "unknown method gives -32601")
    check(c.call("nope", {}).get("error", {}).get("code") == -32602, "unknown tool gives -32602")
    check(c.call(["spec"], {}).get("error", {}).get("code") == -32602, "a non-string tool name gives -32602")
    c.p.stdin.write(b"{not json\n")
    c.p.stdin.flush()
    check(c.q.get(timeout=10).get("error", {}).get("code") == -32700, "bad JSON gives -32700")
    # A JSON-RPC batch is answered with one array, and notifications get no entry.
    c.send([{"jsonrpc": "2.0", "id": 101, "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 102, "method": "tools/list"}])
    m = c.q.get(timeout=10)
    check(isinstance(m, list) and sorted(x.get("id") for x in m) == [101, 102], "a batch is answered with one array")
    c.send([])
    check(c.q.get(timeout=10).get("error", {}).get("code") == -32600, "an empty batch is an invalid request")
    c.send([{"jsonrpc": "2.0", "method": "notifications/initialized"}])
    check("result" in c.request("ping"), "a notifications-only batch sends nothing")


def test_tools(c, d):
    r = c.call("spec", {})
    check("Bob-Pipe" in body(r) and not r["result"]["isError"], "spec returns the language reference")
    r = c.call("spec", {"topic": "materials"})
    check("subsurface" in body(r) and "Bob-Pipe" not in body(r), "spec: one topic")
    if FBX:
        r = c.call("spec", {"topic": "fbx"})
        check("--shape" in body(r) and "FBX 7.4" in body(r), "spec: FBX help")
    r = c.call("spec", {"topic": "nope"})
    check(r["result"]["isError"], "spec: unknown topic is a tool error")

    r = c.call("eval", {"script": "box(10,10", "cwd": d})
    check(r["result"]["isError"] and "line" in body(r), "eval: syntax error comes back as a tool error: " + body(r))

    r = c.call("eval", {"script": NEAR_MISS, "cwd": d})
    check(not r["result"]["isError"] and 'almost touch' in body(r), "eval: near-miss warning reaches the agent")
    r = c.call("eval", {"script": JOINED, "cwd": d})
    check("almost touch" not in body(r) and re.search(r"^- cup: F=\d+ WT=ok g=1 vol=", body(r), re.M), "eval: joined handle, no warning, genus 1")

    if FBX:
        eye = "blink=0\neye=box(1,1,1-0.8*blink)"
        r = c.call("eval", {"script": eye, "cwd": d, "out": ["eye.fbx"], "shapes": {"blink": 1}})
        check(not r["result"]["isError"] and b"BlendShapeChannel" in open(os.path.join(d, "eye.fbx"), "rb").read(),
              "eval: native FBX with a named shape")
        r = c.call("eval", {"script": eye, "cwd": d, "out": ["eye.fbx"], "shapes": ["blink=1"]})
        check(r["result"]["isError"] and "shapes must be an object" in body(r), "eval: bad shapes are refused")
    else:
        r = c.call("eval", {"script": JOINED, "cwd": d, "out": ["x.glb"], "shapes": {"test": 1}})
        check(r["result"]["isError"] and "BOB_FBX" in body(r), "eval: stock server rejects shapes")
        r = c.call("eval", {"script": JOINED, "cwd": d, "out": ["x.fbx"]})
        check(r["result"]["isError"], "eval: stock server rejects FBX output")
    r = c.call("eval", {"script": NEAR_MISS, "cwd": d, "out": ["out/mug.glb", "out/mug.stl"], "scene": True})
    check(os.path.isfile(os.path.join(d, "out", "mug.glb")) and os.path.isfile(os.path.join(d, "out", "mug.stl")),
          "eval: exports into a new folder")
    check("wrote: " + os.path.join(d, "out", "mug.glb") in body(r), "eval: reports where it wrote")
    r = c.call("eval", {"script": NEAR_MISS, "out": ["x.png"], "cwd": d})
    check(r["result"]["isError"], "eval: refuses an export it cannot write")

    r = c.call("inspect", {"path": "out/mug.stl", "cwd": d})
    check("WT=ok" in body(r) and not r["result"]["isError"], "inspect: " + body(r).splitlines()[0])
    # A batch with a tool call waits for it before answering as one array.
    c.send([{"jsonrpc": "2.0", "id": 201, "method": "tools/call", "params": {"name": "spec", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 202, "method": "ping"}])
    m = c.q.get(timeout=60)
    check(isinstance(m, list) and sorted(x.get("id") for x in m) == [201, 202], "a batch waits for its tool call")
    r = c.call("inspect", {"path": "missing.stl", "cwd": d})
    check(r["result"]["isError"], "inspect: missing file is a tool error")

    r = c.call("render", {"script": SCENE, "out": "shots/plate.png", "size": "160x90", "spp": 4, "cwd": d})
    img = images(r)
    path = os.path.join(d, "shots", "plate.png")
    check(os.path.isfile(path) and len(img) == 1 and img[0]["mimeType"] == "image/png", "render: PNG written and returned")
    check(img and png_size(base64.b64decode(img[0]["data"])) == (160, 90), "render: small image sent as is")
    check("wrote: " + path in body(r), "render: reports the path")

    if os.name == "nt":  # The Docker shim on other platforms may not mount the parent of cwd.
        work = os.path.join(d, "work")
        os.mkdir(work)
        r = c.call("render", {"script": SCENE, "out": "../outside.png", "size": "32x32", "spp": 1, "cwd": work})
        path = os.path.join(d, "outside.png")
        check(os.path.isfile(path) and "wrote: " + path in body(r) and len(images(r)) == 1,
              "render: PNG outside cwd reported and shown")

    r = c.call("render", {"script": SCENE, "out": "wide.png", "size": "1800x120", "spp": 1, "cwd": d})
    img = images(r)
    w, h = png_size(base64.b64decode(img[0]["data"])) if img else (0, 0)
    check(img and w <= 1024 and h > 0 and "shown at" in body(r), "render: big image shrunk to %dx%d" % (w, h))
    if img:  # the shrunk PNG must decode
        raw = base64.b64decode(img[0]["data"])
        idat = raw[33 + 8 : -12]
        check(len(zlib.decompress(idat)) == (w * 3 + 1) * h, "render: shrunk PNG is valid")

    r = c.call("render", {"script": SCENE + "render(transparent=true)\n", "out": "clear.png", "size": "1024x576", "spp": 1, "cwd": d})
    img = images(r)
    raw = base64.b64decode(img[0]["data"]) if img else b""
    w, h = png_size(raw) if img else (0, 0)
    check(img and w == 512 and raw[25] == 6 and len(zlib.decompress(raw[41:-12])) == (w * 4 + 1) * h,
          "render: transparent PNG shrunk as RGBA")

    r = c.call("render", {"script": SCENE + "render(size=(1280,720))\n", "out": "pv.png", "preview": True, "cwd": d})
    img = images(r)
    check(img and png_size(base64.b64decode(img[0]["data"])) == (400, 225), "render: preview is 400 px wide")
    r = c.call("render", {"script": SCENE, "out": "big.png", "size": "1024x576", "spp": 1, "cwd": d})
    img = images(r)
    check(img and png_size(base64.b64decode(img[0]["data"]))[0] == 512, "render: shown 512 px wide by default")
    r = c.call("render", {"script": SCENE, "out": "none.png", "size": "64x36", "spp": 1, "show": 0, "cwd": d})
    check(not images(r) and not r["result"]["isError"], "render: show=0 sends no picture")

    r = c.call("render", {"script": SCENE + "b = box(1,1,1) | rot(0,0,90*t) | move(0,0,1)\n",
                          "out": "spin.png", "size": "32x32", "spp": 1, "frames": 3, "cwd": d})
    frames = [os.path.join(d, "spin_%04d.png" % i) for i in range(3)]
    check(all(os.path.isfile(f) for f in frames) and len(images(r)) == 1, "render: PNG frames written, first shown")

    r = c.call("render", {"script": SCENE, "out": "clip.gif", "size": "32x32", "spp": 1, "frames": 2, "cwd": d})
    check(os.path.isfile(os.path.join(d, "clip.gif")) and not images(r), "render: GIF written, path only")

    r = c.call("render", {"script": SCENE, "out": "a.png", "size": "huge", "cwd": d})
    check(r["result"]["isError"] and "640x360" in body(r), "render: bad size is a tool error")
    r = c.call("render", {"script": SCENE, "out": "a.png", "spp": 0, "cwd": d})
    check(r["result"]["isError"], "render: spp 0 is a tool error")
    r = c.call("render", {"script": "x = box(1,1,1)\nrender(size=(100000,100000))\n", "out": "a.png", "cwd": d})
    check(r["result"]["isError"] and "at most" in body(r), "render: bob's own error reaches the agent")


def test_edits(c, d):
    """A script is sent once: later calls name its file, and what changes in it."""
    file = os.path.join(d, "kept", "cup.pipe")
    text = "r = 0.5\ncup = cyl(r, 1)\n"
    r = c.call("eval", {"path": "kept/cup.pipe", "script": text, "cwd": d})
    check("vol=0.7804" in body(r) and open(file).read() == text, "edits: path keeps the script")
    again = c.call("eval", {"path": "kept/cup.pipe", "cwd": d})
    check(body(again) == body(r), "edits: path alone runs it again")
    r = c.call("eval", {"path": "kept/cup.pipe", "edits": [["r = 0.5", "r = 1"], ["1)", "2)"]], "cwd": d})
    check("vol=6.243" in body(r) and open(file).read() == "r = 1\ncup = cyl(r, 2)\n", "edits: done in turn, and kept")
    r = c.call("render", {"path": file, "edits": ["r, 2", "r, 3"], "out": "cup.png", "size": "16x16", "spp": 1, "cwd": d})
    check(len(images(r)) == 1 and "cyl(r, 3)" in open(file).read(), "edits: render takes them too, and one without a list round it")
    r = c.call("eval", {"path": file, "sets": [{"r": 0.5}, {"r": 2}], "cwd": d})
    check(body(r).startswith("2/2 ok"), "edits: a batch of a kept script")
    for edits, why in (([["r = 1", "r = 9"], ["cup = cil", "x"]], "near it: cup = cyl(r, 3)"), ([["r", "q"]], "2 times"), ([["", "q"]], "not [old, new]"),
                       ([["r = 1"]], "not [old, new]"), ("r", "a list")):
        r = c.call("eval", {"path": file, "edits": edits, "cwd": d})
        check(r["result"]["isError"] and why in body(r) and "r = 1\n" in open(file).read(), "edits: refused, the file as it was: " + body(r))
    for args, why in (({"path": "none.pipe"}, "no such file"), ({"path": "cup.txt", "script": text}, ".pipe"), ({}, "missing argument"),
                      ({"path": file, "scripts": {"a": text}}, "not both")):
        r = c.call("eval", dict(args, cwd=d))
        check(r["result"]["isError"] and why in body(r), "edits: " + body(r))
    r = c.call("eval", {"script": text, "edits": [["r = 0.5", "r = 1"]], "cwd": d})
    check("vol=3.121" in body(r), "edits: of a script sent along")
    r = c.call("spec", {"topic": "gear, text3d"})
    check("gear(teeth" in body(r) and "text3d(" in body(r) and "sheet(" not in body(r), "spec: some names, just their lines")


def test_batch(c, d):
    sized = "w = 2\nh = 1\nplate = box(w, h, 0.2) | mat(\"steel\")\n"
    r = c.call("eval", {"script": sized, "sets": [{"w": 1}, {"w": 3, "h": 2}, "w=0"], "out_dir": "var", "cwd": d})
    lines = body(r).splitlines()
    reps = [json.loads(x) for x in lines[1:]]
    check(lines[0].startswith("2/3 ok") and r["result"]["isError"], "batch: one failing variant does not stop the others")
    check([x["name"] for x in reps] == ["model_0", "model_1", "model_2"] and not reps[2]["ok"], "batch: one line per variant, in order")
    check([x["parts"]["plate"]["bbox_max"][:2] for x in reps[:2]] == [[0.5, 0.5], [1.5, 1]], "batch: sets replace the variables")
    one = c.call("eval", {"script": sized.replace("w = 2\nh = 1", "w = 3\nh = 2"), "out": ["one.glb"], "cwd": d})
    same = open(os.path.join(d, "var", "model_1.glb"), "rb").read() == open(os.path.join(d, "one.glb"), "rb").read()
    check(not one["result"]["isError"] and same, "batch: a variant's GLB is byte-identical to the single run")
    formats = ["glb", "stl", "fbx"] if FBX else ["glb", "stl"]
    r = c.call("eval", {"scripts": {"cup": JOINED, "plate": SCENE}, "out_dir": "many", "ext": formats, "cwd": d})
    check(not r["result"]["isError"] and body(r).startswith("2/2 ok")
          and all(os.path.isfile(os.path.join(d, "many", name + "." + ext)) for name in ("cup", "plate") for ext in formats),
          "batch: several scripts, several formats")
    # Check both the export-volume probe (with out_dir) and temporary-script staging (without out_dir).
    out = os.path.join(d, "cases")
    os.mkdir(out)
    r = c.call("eval", {"scripts": {"Frame": "red = box(1)", "frame": "blue = box(3)"}, "cwd": d, "out_dir": "cases"})
    if os.path.exists(os.path.join(d, "CASES")):
        check(r["result"]["isError"] and "frame" in body(r) and not os.listdir(out),
              "batch: refuse colliding names before running either script")
    else:
        rows = [json.loads(line) for line in body(r).splitlines()[1:]]
        check(not r["result"]["isError"] and [list(row["parts"]) for row in rows] == [["red"], ["blue"]]
              and sorted(os.listdir(out)) == ["Frame.glb", "frame.glb"], "batch: distinct names keep both scripts")
    r = c.call("eval", {"scripts": {"Frame": "red = box(1)", "frame": "blue = box(3)"}, "cwd": d})
    if os.path.exists(os.path.join(d, "CASES")):
        check(r["result"]["isError"] and "same file as another script" in body(r),
              "batch: refuse colliding temporary scripts without out_dir")
    else:
        rows = [json.loads(line) for line in body(r).splitlines()[1:]]
        check(not r["result"]["isError"] and [list(row["parts"]) for row in rows] == [["red"], ["blue"]],
              "batch: distinct temporary scripts without out_dir keep both scripts")
    check(not [f for f in os.listdir(d) if f.startswith(".bob-batch-")], "batch: leaves no temporary scripts")
    r = c.call("eval", {"script": sized, "sets": [{"depth": 1}], "cwd": d})
    check(r["result"]["isError"] and "no top-level" in body(r), "batch: an unknown variable is an error")
    r = c.call("eval", {"scripts": {"../x": sized}, "cwd": d})
    check(r["result"]["isError"], "batch: a name with a path is refused")
    r = c.call("eval", {"scripts": {"cup": JOINED}, "cwd": d})
    lines = body(r).splitlines()
    check(not r["result"]["isError"] and lines[0] == "1/1 ok" and json.loads(lines[1])["name"] == "cup",
          "batch: one script in scripts is still reported as JSON")
    r = c.call("eval", {"scripts": {"cup": JOINED}, "ext": ["stl"], "cwd": d})
    check(not r["result"]["isError"] and os.path.isfile(os.path.join(d, "cup.stl")),
          "batch: ext without out_dir writes next to the working directory")
    r = c.call("eval", {"scripts": {"cup": JOINED}, "out_dir": "dots", "ext": [".stl"], "cwd": d})
    check(os.path.join(d, "dots", "<name>.stl") in body(r) and "..stl" not in body(r),
          "batch: the files hint has no doubled dot")
    r = c.call("eval", {"script": sized, "sets": [{"w": 1}], "out": ["a.glb"], "cwd": d})
    check(r["result"]["isError"] and "out_dir" in body(r) and not os.path.exists(os.path.join(d, "a.glb")),
          "batch: out is refused, not ignored")
    r = c.call("eval", {"scripts": {"cup": JOINED}, "out": ["cup.glb"], "cwd": d})
    check(r["result"]["isError"] and "out_dir" in body(r), "batch: out is refused with scripts too")
    r = c.call("eval", {"script": sized, "ext": ["stl"], "cwd": d})
    check(not r["result"]["isError"] and os.path.isfile(os.path.join(d, "model.stl")),
          "batch: ext alone writes model.<ext>, as in the CLI")
    r = c.call("eval", {"script": "render(size=(32,24), spp=1, frames=2)\nb = box(1) | move(t,0,0)\n", "ext": ["png"], "cwd": d})
    check(not r["result"]["isError"] and "<name>_0000.png" in body(r).splitlines()[0]
          and all(os.path.isfile(os.path.join(d, "model_%04d.png" % i)) for i in range(2)),
          "batch: the files hint names numbered PNG frames")


def process_alive(pid):
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_dead(pid, timeout=5.0):
    deadline = time.time() + timeout
    while process_alive(pid) and time.time() < deadline:
        time.sleep(0.1)
    return not process_alive(pid)


def slow_bob(d, pidfile):
    """A bob that records its process id and then hangs until it is stopped."""
    helper = os.path.join(d, "slow_bob.py")
    with open(helper, "w", encoding="utf-8") as f:
        f.write("import os, sys, time\n"
                "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
                "time.sleep(30)\n")
    if os.name == "nt":
        fake = os.path.join(d, "slowbob.cmd")
        with open(fake, "w", encoding="ascii") as f:
            f.write('@"%s" "%s" "%s"\r\n' % (sys.executable, helper, pidfile))
    else:
        fake = os.path.join(d, "slowbob")
        with open(fake, "w", encoding="utf-8") as f:
            f.write('#!/bin/sh\nexec "%s" "%s" "%s"\n' % (sys.executable, helper, pidfile))
        os.chmod(fake, 0o755)
    return fake


def read_pid(pidfile, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(pidfile) as f:
                return int(f.read())
        except (OSError, ValueError):
            time.sleep(0.05)
    return None


def test_timeout_and_cancel(d):
    pidfile = os.path.join(d, "bob.pid")
    c = Client({"BOB": slow_bob(d, pidfile), "BOB_MCP_TIMEOUT": "6"})
    notes = []
    r = c.request("tools/call", {"name": "eval", "_meta": {"progressToken": 7},
                                 "arguments": {"script": "x = box(1,1,1)", "cwd": d}}, timeout=30, notes=notes)
    check(r["result"]["isError"] and "did not finish" in body(r), "timeout stops bob and says so")
    check([n["params"]["progressToken"] for n in notes] == [7], "progress notification while bob runs")
    pid = read_pid(pidfile)
    check(pid is not None and wait_dead(pid), "timeout kills the bob process")
    os.unlink(pidfile)
    c.next_id += 1
    c.send({"jsonrpc": "2.0", "id": c.next_id, "method": "tools/call",
            "params": {"name": "eval", "arguments": {"script": "x = 1", "cwd": d}}})
    pid = read_pid(pidfile)  # wait for it to start before cancelling it
    c.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": c.next_id}})
    r = c.request("ping", timeout=20)
    check("result" in r and c.q.empty(), "cancelled call sends no result; server still answers")
    check(pid is not None and wait_dead(pid), "cancel kills the bob process")
    c.close()

    c = Client({"BOB": os.path.join(d, "no-such-bob")})
    r = c.call("eval", {"script": "x = box(1,1,1)", "cwd": d})
    check(r["result"]["isError"] and "install" in body(r).lower(), "missing bob: tool error with install hint")
    c.close()


def test_cancel_before_worker_starts():
    server = load_server()
    dispatched, evaluations, replies = [], [], []

    class DelayedThread:
        def __init__(self, *, target, args, daemon):
            self.run = lambda: target(*args)

        def start(self):
            dispatched.append(self.run)

    def evaluate(args, job):
        evaluations.append(args)
        return [], False

    server.HANDLERS["eval"] = evaluate
    with patch.object(server.threading, "Thread", DelayedThread), patch.object(server, "send", replies.append):
        server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "eval", "arguments": {"script": "box(1,1,1)"}}})
        server.handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}})
        dispatched.pop()()
    check(not evaluations and not replies, "cancel before dispatch neither calls Bob nor sends a result")
    check(not server._jobs, "cancel before dispatch leaves no active job")
    # In a batch, the cancelled call must not hold the other request's array back.
    dispatched, replies = [], []
    with patch.object(server.threading, "Thread", DelayedThread), patch.object(server, "send", replies.append):
        batch = server.Batch(2)
        server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                       "params": {"name": "eval", "arguments": {"script": "box(1,1,1)"}}}, server.Reply(batch))
        server.handle({"jsonrpc": "2.0", "id": 3, "method": "ping"}, server.Reply(batch))
        server.handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 2}})
        dispatched.pop()()
    check(len(replies) == 1 and isinstance(replies[0], list) and [m.get("id") for m in replies[0]] == [3],
          "a cancelled call in a batch still lets the array out")


def test_thin_png_shrink(d):
    m = load_server()
    rgb_path = os.path.join(d, "thin_rgb.png")
    with open(rgb_path, "wb") as f:
        f.write(m.png_write(1024, 1, 3, 2, [bytes([100, 150, 200] * 1024)]))
    data, note = m.png_for_agent(rgb_path, 512)
    w, h, ch, _, rows = m.png_read(data)
    check((w, h, ch) == (512, 1, 3) and rows[0][:3] == bytes([100, 150, 200]) and "512x1" in (note or ""),
          "png: thin RGB banner shrinks to 512x1 instead of 512x0")

    rgba_path = os.path.join(d, "thin_rgba.png")
    with open(rgba_path, "wb") as f:
        f.write(m.png_write(1600, 2, 4, 6, [bytes([200, 40, 80, 128] * 1600)] * 2))
    data, note = m.png_for_agent(rgba_path, 512)
    w, h, ch, _, rows = m.png_read(data)
    check((w, h, ch) == (400, 1, 4) and rows[0][:4] == bytes([200, 40, 80, 128]) and "400x1" in (note or ""),
          "png: thin RGBA banner shrinks to 400x1 with alpha preserved")


def test_png_filters():
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    m = load_server()
    a, b = bytes([0, 127, 255]), bytes([255, 129, 255])
    total = bytes((x + y) & 255 for x, y in zip(a, b))
    for w, h, raw, want in ((2, 1, b"\1" + a + b, [a + total]), (1, 2, b"\2" + a + b"\2" + b, [a, total])):
        header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        check(m.png_read(data)[4] == want, "png: filter %d adds without carry between bytes" % raw[0])
    # A truncated Up row must fail instead of padding missing bytes with zero.
    short = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\2\1\2")) + chunk(b"IEND", b"")
    try:
        m.png_read(short)
        check(False, "png: truncated filter 2 row should raise ValueError")
    except ValueError:
        check(True, "png: truncated filter 2 row raises ValueError")


def test_preview_edges():
    m = load_server()
    for ch in (3, 4):
        alpha = b"\xff" if ch == 4 else b""
        black = bytes(3) + alpha
        red = bytes([255, 0, 0]) + alpha
        green = bytes([0, 255, 0]) + alpha
        rows = [black * 4 + red] * 4 + [green * 5]
        w, h, preview = m.png_shrink(5, 5, ch, rows, 2)
        check((w, h) == (2, 2) and preview == [
            black + bytes([85, 0, 0]) + alpha,
            bytes([0, 85, 0]) + alpha + bytes([57, 85, 0]) + alpha,
        ], "png: include bottom and right edges for %d channels" % ch)
    rows = [bytes(12)] * 2 + [bytes(8) + bytes([255, 0, 0, 255])]
    check(m.png_shrink(3, 3, 4, rows, 2)[2] == [bytes([255, 0, 0, 28])],
          "png: weight the last pixel by alpha over the full source area")
    for ch in (3, 4):  # a factor of 512 once put 262,144 maps into each other, which ended the server
        w, h, small = m.png_shrink(1024, 1024, ch, [bytes([9, 8, 7, 255][:ch]) * 1024] * 1024, 512)
        check((w, h, small) == (2, 2, [bytes([9, 8, 7, 255][:ch]) * 2] * 2), "png: a large factor, %d channels" % ch)
    rows = [bytes((x * x + 91 * x * y + 7 * y) & (255 if x % 4 < 3 else x) for x in range(23 * 4)) for y in range(17)]
    kept = m.png_read(m.png_write(23, 17, 4, 6, rows))[4]
    check(kept == rows, "png: written and read again")

    def check_boxes(rows, k):
        width, height = len(rows[0]) // 4, len(rows)
        w, h, small = m.png_shrink(width, height, 4, rows, k)
        check((w, h) == (max(1, width // k), max(1, height // k)), "png: %dx%d by %d" % (width, height, k))
        for oy in range(h):
            for ox in range(w):
                box = [rows[y][4 * x:4 * x + 4] for y in range(oy * k, height if oy == h - 1 else oy * k + k)
                       for x in range(ox * k, width if ox == w - 1 else ox * k + k)]
                a = sum(p[3] for p in box)
                want = [(sum(p[c] * p[3] for p in box) + a // 2) // a if a else 0 for c in range(3)] + [(a + len(box) // 2) // len(box)]
                if list(small[oy][4 * ox:4 * ox + 4]) != want:
                    check(False, "png: box %d, %d of factor %d" % (ox, oy, k))

    for k in (2, 3, 5, 30):
        check_boxes(rows, k)
    opaque = [bytearray(r[:24]) for r in rows[:6]]
    for r in opaque:
        r[3::4] = b"\xff" * 6
    check_boxes(opaque, 2)
    check_boxes(opaque[:-1], 2)
    check_boxes([r[:-4] for r in opaque], 2)
    opaque[2][3] = 0
    check_boxes(opaque, 2)


def test_batch_output_case(d):
    # A Linux working directory can export to a case-insensitive Windows drive.
    m = load_server()
    out = os.path.join(d, "case-output")
    args = {"scripts": {"Frame": "red = box(1)", "frame": "blue = box(3)"}, "cwd": d, "out_dir": out}
    with patch.object(m, "case_insensitive", return_value=True) as probe, patch.object(m, "run_bob") as run:
        try:
            m.tool_batch(args, None)
        except m.ToolError as e:
            check("frame" in str(e) and out in str(e) and not run.called and not os.listdir(out),
                  "batch: refuse output aliases before running Bob")
        else:
            check(False, "batch: an output alias is a tool error")
        probe.assert_called_once_with(out)


def test_small_preview():
    m = load_server()
    for ch in (1, 2, 3, 4):
        a, b = bytes([42] * ch), bytes([93] * ch)
        if ch == 4:
            a, b = a[:3] + b"\xff", b[:3] + b"\xff"
        rows = [a * 256 + b * 257] * 512
        check(m.png_shrink(513, 512, ch, rows, 256) == (2, 2, [a + b] * 2),
              "png: two-column preview for %d channels" % ch)
    clear = b"\xff\0\0\0"
    green = b"\0\xff\0\xff"
    rows = [clear * 256 + green * 256] * 256 + [green * 512] * 256
    check(m.png_shrink(512, 512, 4, rows, 256) == (2, 2, [bytes(4) + green, green * 2]),
          "png: tiny preview with transparent and opaque bands")


def test_set_values():
    m = load_server()
    check(m.bob_value('a"b') == "'a\"b'", "sets: a value with a double quote uses single quotes")
    check(m.bob_value("a'b") == '"a\'b"', "sets: a value with a single quote uses double quotes")
    try:
        m.bob_value("a'\"b")
        check(False, "sets: a value with both quotes is a tool error")
    except m.ToolError:
        check(True, "sets: a value with both quotes is a tool error")


def test_fold_copies():
    m = load_server()
    part = lambda lo, hi: {"faces": 6, "watertight": True, "volume": 6, "bbox_min": lo, "bbox_max": hi}
    same = {"a_%d" % i: part([i, 0, 0], [i + 1.0, 2, 3]) for i in range(4)}
    check(m.fold_copies(same) == {"a_0..3": dict(part([0, 0, 0], [4, 2, 3]), copies=4)}, "copies: one entry")
    for name in ("a_tip", "a_00"):
        mixed = {name: same["a_0"], **same}
        check(m.fold_copies(mixed) == {name: mixed[name], **m.fold_copies(same)},
              "copies: a numbered run after " + name)
    named = {"a_0..3": part([9, 9, 9], [10, 11, 12]), **same}
    check(m.fold_copies(named) == named, "copies: a part that has the name of the entry stays")
    far = {"a_%d" % i: part([x, 0, 0], [y, 2, 3]) for i, (x, y) in enumerate([(0, 1.234), (1000, 1001), (99.88, 101.1)])}
    check(list(m.fold_copies(far)["a_0..2"])[0] == "copies", "copies: the size is known to 4 digits of the place")
    boxes = {"x_1": part([-.5, -1, -1.5], [.5, 1, 1.5]), "x_2": part([-1.5, -1, -.5], [1.5, 1, .5]), "x_3": part([-1, -.5, -1.5], [1, .5, 1.5])}
    r = m.fold_copies(boxes)["x_1..3"]
    check("copies" not in r and r["parts"] == 3 and r["sizes"] == "vary", "copies: different boxes are not called copies")


def test_live_waits_for_its_own_script(d):
    """What ends just after a save may be the build of the script before it."""
    m = load_server()
    path = os.path.join(d, "race.pipe")
    with open(path, "w") as f:
        f.write("old = box(1)\n")
    state = lambda v, src, status, *parts: {"v": v, "src": src, "status": status, "parts": dict.fromkeys(parts, {}), "warnings": []}
    new = "new = box(1)\ntwo = box(2)\n"
    old_id, new_id = [hashlib.sha256(s.encode()).hexdigest()[:16] for s in ("old = box(1)\n", new)]
    states = [state(5, old_id, "building"), state(6, old_id, "ok", "old"), state(6, old_id, "ok", "old"),
              state(7, new_id, "building"), state(8, new_id, "ok", "new", "two")]
    m.preview_state = lambda link: states.pop(0) if len(states) > 1 else states[0]
    m._previews[path] = (types.SimpleNamespace(poll=lambda: None), {"url": "http://127.0.0.1:1/"})
    out, bad = m.tool_live({"path": path, "script": new}, types.SimpleNamespace(cancelled=False))
    check(not bad and out[0]["text"].endswith("ok, 2 parts"), "live_preview: not the result of the script before")


def test_bad_workdir(d):
    bad = os.path.join(d, "notadir")
    open(bad, "w").close()
    c = Client({"BOB_MCP_DIR": bad})
    r = c.call("eval", {"script": "x = 1"})
    c.close()
    check(r["result"]["isError"] and "internal error" not in body(r) and bad in body(r),
          "a working directory that is a file is a tool error")


def test_home_paths(d):
    home, work = os.path.join(d, "home"), os.path.join(d, "home_work")
    os.mkdir(home)
    os.mkdir(work)
    c = Client({"HOME": home, "USERPROFILE": home}, cwd=work)
    try:
        r = c.call("eval", {"script": "x = box(1, 1, 1)\n", "out": ["~/a.stl"], "cwd": work})
        check(os.path.isfile(os.path.join(home, "a.stl")) and
              "wrote: " + os.path.join(home, "a.stl") in body(r), "home: eval out writes in ~")
        c.call("eval", {"script": "x = box(1, 1, 1)\n", "out": [os.path.join(home, "b.stl")], "cwd": work})
        r = c.call("inspect", {"path": "~/b.stl", "cwd": work})
        check(not r["result"]["isError"] and "WT=ok" in body(r), "home: inspect path ~")
        r = c.call("eval", {"scripts": {"cup": JOINED}, "out_dir": "~/many", "cwd": work})
        check(os.path.isfile(os.path.join(home, "many", "cup.glb")) and
              os.path.join(home, "many", "<name>.glb") in body(r).splitlines()[0],
              "home: batch out_dir writes in ~ and names it")
        r = c.call("render", {"script": SCENE, "out": "~/a.png", "size": "32x32", "spp": 1, "cwd": work})
        check(os.path.isfile(os.path.join(home, "a.png")) and
              "wrote: " + os.path.join(home, "a.png") in body(r) and len(images(r)) == 1,
              "home: render out writes in ~, names it and shows it")
        check(not os.path.exists(os.path.join(work, "~")), "home: nothing written under cwd/~/")
    finally:
        c.close()


def test_windows_paths(d):
    m = load_server()
    cwd = r"C:\Users\ann\proj"
    check(m.bob_path(r"C:\Users\ann\proj\out\a.png", cwd, "wsl", nt=True)[0] == "out/a.png", "win: inside cwd -> relative")
    check(m.bob_path(r"out\a.png", cwd, "wsl", nt=True) == ("out/a.png", r"C:\Users\ann\proj\out\a.png"), "win: relative stays")
    check(m.bob_path(r"D:\renders\a.png", cwd, "wsl", nt=True)[0] == "/mnt/d/renders/a.png", "win: other drive -> /mnt/d")
    written = ["/mnt/d/renders/a_0000.png", "/mnt/d/renders/a_0001.png"]
    check(m.render_paths(cwd, r"D:\renders\a.png", written, path=ntpath) ==
          [r"D:\renders\a_0000.png", r"D:\renders\a_0001.png"], "win: numbered frames on another drive")
    check(m.bob_path(r"C:\Temp\a b.png", cwd, "wsl", nt=True)[0] == "/mnt/c/Temp/a b.png", "win: outside cwd -> /mnt/c")
    check(m.wsl_path(r"\\wsl.localhost\Ubuntu\home\ann\a.png") == "/home/ann/a.png", "win: \\\\wsl.localhost path")
    check(m.wsl_path(r"\\wsl$\Ubuntu\tmp") == "/tmp", "win: \\\\wsl$ path")
    check(m.bob_path("../x.png", "/home/ann/p", "native", nt=False)[0] == "/home/ann/x.png", "posix: outside cwd -> absolute")
    with patch.dict(os.environ, {"USERPROFILE": r"C:\Users\ann"}):
        check(m.bob_path(r"~\a.png", r"D:\proj", "wsl", nt=True) ==
              ("/mnt/c/Users/ann/a.png", r"C:\Users\ann\a.png"), "win: ~ expands to the user's home")
    try:
        m.bob_path(r"C:\100%\a.png", r"C:\x", "cmd", nt=True)
        check(False, "win: %% path through a generic bob.cmd is refused")
    except m.ToolError:
        check(True, "win: %% path through a generic bob.cmd is refused")
    # The bob.cmd that tools/install.ps1 writes (and the older form): run wsl.exe directly.
    with open(os.path.join(ROOT, "tools", "install.ps1"), encoding="utf-8") as f:
        ps1 = f.read()
    m_cmd = re.search(r"(@wsl\.exe [^\r\n']+)", ps1)
    check(m_cmd is not None, "win: install.ps1 defines a wsl.exe bob.cmd shim")
    shims = [
        ("legacy bob.cmd", '@wsl.exe -e sh -c "exec ~/.local/bin/bob \\"$@\\"" bob %*\r\n'),
    ]
    if m_cmd:
        shims.append(("install.ps1 bob.cmd", m_cmd.group(1) + "\r\n"))
    shim = os.path.join(d, "bob.cmd")
    old = os.environ.get("BOB")
    try:
        for label, content in shims:
            with open(shim, "w", encoding="ascii") as f:
                f.write(content)
            os.environ["BOB"] = shim
            cmd, mode = m.find_bob()
            check(mode == "wsl" and cmd == ["wsl.exe", "-e", "sh", "-c", 'exec ~/.local/bin/bob "$@"', "bob"],
                  "win: %s is run as wsl.exe directly" % label)
        m_exe = re.search(r"'(@\"%~dp0bob\.exe\"[^'\r\n]*)'", ps1)
        check(m_exe is not None, "win: install.ps1 defines a bob.cmd for bob.exe")
        exe = os.path.join(d, "bob.exe")
        with open(shim, "w", encoding="ascii") as f:
            f.write(m_exe.group(1) + "\r\n" if m_exe else "")
        open(exe, "w").close()
        cmd, mode = m.find_bob()
        os.remove(exe)
        check(mode == "native" and cmd == [exe], "win: that bob.cmd is passed over for bob.exe")
    finally:
        if old is None:
            os.environ.pop("BOB", None)
        else:
            os.environ["BOB"] = old


def test_live(c, d):
    """live_preview starts one preview, updates it, reports errors and closes it."""
    path = os.path.join(d, "live.pipe")
    r = c.call("live_preview", {"path": "live.pipe", "script": "a = box(1)\n", "cwd": d})
    link = body(r).split("\n")[0]
    check(re.match(r"^http://127\.0\.0\.1:\d+/$", link) and body(r).endswith("ok, 1 parts"), "live_preview: started (%s)" % link)
    page = urllib.request.urlopen(link, timeout=10).read()
    check(b"<title>Bob" in page, "live_preview: the link opens the page")
    r = c.call("live_preview", {"path": path, "script": "a = box(1)\nb = box(1, at=(3, 0, 0))\n"})
    check(body(r).startswith(link + "\n") and body(r).endswith("ok, 2 parts"), "live_preview: same link after an update")
    r = c.call("live_preview", {"path": path, "script": "a = boxx(1)\n"})
    check(r["result"]["isError"] and "did you mean 'box'" in body(r), "live_preview: a script error comes back")
    r = c.call("live_preview", {"path": path, "stop": True})
    check(body(r) == "closed", "live_preview: closed")
    try:
        urllib.request.urlopen(link, timeout=5)
        check(False, "live_preview: nothing left running")
    except OSError:
        check(True, "live_preview: nothing left running")
    check(c.call("live_preview", {"path": "none.pipe", "cwd": d})["result"]["isError"], "live_preview: a missing file is an error")


def main():
    bob = find_bob()
    os.environ["BROWSER"] = "true"  # live_preview must not open a real browser here
    os.environ["BOB"] = bob
    print("bob: " + bob)
    d = tempfile.mkdtemp(prefix="bob_mcp_test_")
    try:
        c = Client(cwd=d)
        test_protocol(c)
        test_tools(c, d)
        test_edits(c, d)
        test_batch(c, d)
        test_batch_output_case(d)
        test_live(c, d)
        c.close()
        test_timeout_and_cancel(d)
        test_cancel_before_worker_starts()
        test_thin_png_shrink(d)
        test_png_filters()
        test_preview_edges()
        test_small_preview()
        test_set_values()
        test_fold_copies()
        test_live_waits_for_its_own_script(d)
        test_bad_workdir(d)
        test_home_paths(d)
        test_windows_paths(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("%s: %d failed" % ("FAIL" if FAILS else "PASS", len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
