"""Keys, paths, cycles, jiggle and moving parts in the GLB. Run with BOB=/path/to/bob python3 bench/test_anim.py."""
import itertools
import json
import math
import struct
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from test_rig import IDENT, Glb, local, logs, mul, run


def val(expr, before=""):
    """The value of an expression, printed with digits to spare."""
    return logs(before + "\nprint(%s)\nx = box(1,1,1)" % expr)[-1]


def num(expr, before=""):
    return float(val(expr, before))


def vec(text):
    return [float(x) for x in text.strip("()[]").replace("(", "").replace(")", "").replace("[", "").replace("]", "").split(",")]


def far(a, b):
    return math.dist(a, b)


def nodes_at(g, time):
    """Each node's matrix in Bob's axes when it has no parent that moves, at a time of the clip."""
    return {n.get("name"): local(n) for n in g.nodes(time)}


def points(g, name, time):
    """The corners of a part that moves as a node, in Bob's axes."""
    m = nodes_at(g, time)[name]
    mesh = g.doc["meshes"][g.node(name)["mesh"]]
    ps = g.data(mesh["primitives"][0]["attributes"]["POSITION"])
    out = []
    for p in ps:
        q = [sum(m[r * 4 + c] * (p[c] if c < 3 else 1) for c in range(4)) for r in range(3)]
        out.append((q[0], -q[2], q[1]))
    return out


def box(ps):
    return [min(p[i] for p in ps) for i in range(3)] + [max(p[i] for p in ps) for i in range(3)]


class Keys(unittest.TestCase):
    def test_values_and_ends(self):
        k = "keys(%s, [(0,10),(1,20),(3,0)], ease=\"linear\")"
        for t, want in [(-1, 10), (0, 10), (0.5, 15), (1, 20), (2, 10), (3, 0), (9, 0)]:
            self.assertAlmostEqual(num(k % t), want, 4)

    def test_easings_start_and_end_on_the_keys(self):
        for e in ["linear", "smooth", "in", "out", "bounce", "spring", "hold"]:
            self.assertAlmostEqual(num('keys(0, [(0,2),(1,5)], ease="%s")' % e), 2, 4)
            self.assertAlmostEqual(num('keys(1, [(0,2),(1,5)], ease="%s")' % e), 5, 4)
        self.assertGreater(num('keys(0.25, [(0,0),(1,1)], ease="spring")'), 1.2)
        self.assertAlmostEqual(num('keys(0.25, [(0,0),(1,1)], ease="in")'), 0.0625, 4)
        self.assertAlmostEqual(num('keys(0.25, [(0,0),(1,1,"in")], ease="out")'), 0.0625, 4)
        self.assertAlmostEqual(num('ease(0.25, "in")'), 0.0625, 4)

    def test_loops(self):
        k = '[(1,0),(2,1)], ease="linear"'
        self.assertAlmostEqual(num("keys(4.25, %s, loop=true)" % k), 0.25, 4)
        self.assertAlmostEqual(num('keys(2.25, %s, loop="pingpong")' % k), 0.75, 4)
        self.assertAlmostEqual(num("keys(4.25, %s, loop=false)" % k), 1, 4)

    def test_tuples_colours_and_poses(self):
        self.assertEqual(vec(val('keys(0.5, [(0,(0,2,4)),(1,(2,4,0))])')), [1, 3, 2])
        c = vec(val('keys(0.5, [(0,"#000000"),(1,"#ff8000")])'))
        self.assertAlmostEqual(c[0], 0.5, 3)
        self.assertAlmostEqual(c[1], 0.251, 3)
        r = 'r = skeleton([("a",(0,0,0),(0,0,1))])\n'
        p = vec(val('bone(keys(0.5, [(0,pose(r,a=(0,0,0))),(1,pose(r,a=(0,90,0)))]), "a", 1)', r))
        self.assertLess(far(p, (math.sqrt(0.5), 0, math.sqrt(0.5))), 2e-3)
        self.assertEqual(vec(val("lerp((0,0),(2,4),0.5)")), [1, 2])

    def test_mistakes_are_named(self):
        for s, w in [("keys(0, [])", "key 1"), ("keys(0, [(1,0),(0,1)])", "key 2"), ("keys(0, [(0,1),(1,(1,2))], ease=\"linear\")", "between"),
                     ('keys(0, [(0,1),(1,2)], ease="fast")', "easing 'fast'"), ("keys(0, 5)", "key 1"), ("follow([(1,2)],0)", "path")]:
            r = run("x = %s\n" % s, ok=False)
            self.assertNotEqual(r.returncode, 0, s)
            self.assertIn(w, r.stderr + r.stdout)


class Paths(unittest.TestCase):
    ring = "c = [(2*cos(2*pi*i/12), 2*sin(2*pi*i/12), 0) for i in range(13)]\n"

    def test_even_speed(self):
        s = "p = [(0,0,0),(1,0,0),(5,0,0),(5,3,0)]\n"
        ps = [vec(val("follow(p,%s)[0]" % (i / 20), s)) for i in range(21)]
        d = [far(a, b) for a, b in zip(ps, ps[1:])]
        self.assertLess(max(d) / min(d), 1.06)
        self.assertLess(far(ps[0], (0, 0, 0)) + far(ps[-1], (5, 3, 0)), 1e-3)

    def test_heading_and_bank(self):
        # At (2,0) the ring runs to +y: what faced -y has turned half way round.
        p, turn, length = json.loads(val("follow(c,0)", self.ring).replace("(", "[").replace(")", "]"))
        self.assertLess(far(p, (2, 0, 0)), 1e-6)
        self.assertAlmostEqual(abs(turn[2]), 180, 0)
        self.assertAlmostEqual(length, 4 * math.pi, 1)
        lean = vec(val("follow(c,0.25,bank=4)[1]", self.ring))[1]
        self.assertAlmostEqual(abs(lean), math.degrees(math.atan(16 / 2 / 9.81)), delta=3)

    def test_moves_a_part(self):
        g = Glb('render(frames=4,fps=4)\nx = box(0.2,1,0.2) | follow([(0,0,0),(8,0,0)], t)', "--scene")
        a, b = box(points(g, "x", 0)), box(points(g, "x", 0.5))
        self.assertAlmostEqual(a[3] - a[0], 1, 4)
        self.assertAlmostEqual(b[0] - a[0], 4, 4)
        self.assertEqual(g.errors, [])


class Moving(unittest.TestCase):
    def test_turn_scale_and_shift(self):
        s = "x = box(1,2,3) | scale(1,1+T,1) | rot(10*T,0,90*T) | move(T,0,2*T)\ny = box(1,1,1,at=(5,0,0))"
        g = Glb("render(frames=4,fps=4)\n" + s.replace("T", "t"), "--scene")
        self.assertEqual(g.errors, [])
        n = g.doc["nodes"].index(g.node("y"))
        self.assertFalse([c for c in g.doc["animations"][0]["channels"] if c["target"]["node"] == n])
        for k in (1, 3):
            want = Glb(s.replace("T", str(k / 4)), "--scene")
            for a, b in zip(box(points(g, "x", k / 4)), box(points(want, "x", 0))):
                self.assertAlmostEqual(a, b, 3)

    def test_flat_groups_pivots_and_copies(self):
        s = '''render(frames=2,fps=2)
a = box(1,1,1) | rot(0,0,90*t) | move(3,0,0) | pivot((3,0,0))
b = box(1,1,1) | rot(0,0,90*t) | move(3,0,0)
group("g",["b"],pivot=(3,0,1))
_c = box(0.1,0.1,0.1)
n = inst(_c, at=[(0,0,k+t) for k in range(3)], name="c")
'''
        g = Glb(s, "--scene")
        self.assertEqual(g.errors, [])
        paths = {(g.doc["nodes"][c["target"]["node"]]["name"], c["target"]["path"]) for c in g.doc["animations"][0]["channels"]}
        self.assertIn(("a", "rotation"), paths)
        self.assertNotIn(("a", "translation"), paths)
        self.assertNotIn(("b", "translation"), paths)
        self.assertTrue(any(n.startswith("c") and p == "translation" for n, p in paths))

    def test_still_scripts_do_not_change(self):
        s = "x = box(1,2,3) | bevel(all,0.1)\ny = cyl(1,2)\ncamera((3,3,3),(0,0,0))\n"
        self.assertEqual(Glb(s, "--scene").raw, Glb("render(frames=5)\n" + s, "--scene").raw)

    def test_change_of_shape_is_said(self):
        g = Glb("render(frames=3)\nx = sphere(1+t) | cut(box(1,1,9))", "--scene")
        self.assertNotIn("animations", g.doc)
        self.assertIn("stills", g.out.stderr)

    def test_camera(self):
        g = Glb("render(frames=4,fps=4)\nx = box(1,1,1)\ncamera((4*cos(t),4*sin(t),2),(0,0,0))", "--scene")
        self.assertEqual(g.errors, [])
        cam = nodes_at(g, 0.5)["camera"]
        self.assertAlmostEqual(cam[3], 4 * math.cos(0.5), 5)
        # It looks down its -z, at the origin.
        d = [-cam[2], -cam[6], -cam[10]]
        o = [-cam[3], -cam[7], -cam[11]]
        self.assertAlmostEqual(sum(x * y for x, y in zip(d, o)) / math.hypot(*o), 1, 5)


class Cycles(unittest.TestCase):
    body = '\nx = box(1,1,1)'

    def feet(self, call, times, rig='skeleton("biped",1.75)', bone="toes_l"):
        s = "r = %s\n" % rig + "\n".join('p%d = %s\nprint(bone(p%d,"%s"))' % (i, call.replace("T", str(t)), i, bone) for i, t in enumerate(times)) + self.body
        r = run(s, "--json")
        doc = json.loads(r.stdout)
        self.assertFalse(doc.get("warnings"), call)
        return [vec(x) for x in doc["log"]]

    def test_planted_feet(self):
        # On the spot the ground goes back at the speed of the walk, 1.25 legs a cycle.
        for call in ['cycle(r,"walk",T,stride=1)', 'cycle(r,"run",T,stride=1.5)']:
            v = 1.5 if "run" in call else 1.0
            ps = self.feet(call, [0.12, 0.15, 0.18])
            for a, b in zip(ps, ps[1:]):
                self.assertAlmostEqual((b[1] - a[1]) / 0.03, v, 1)
                self.assertAlmostEqual(a[2], b[2], 3)

    def test_planted_on_a_curve(self):
        c = Paths.ring.strip()
        ps = self.feet('cycle(r,"walk",T,path=[(2*cos(2*pi*i/12),2*sin(2*pi*i/12),0) for i in range(13)])', [3.12, 3.18, 3.24, 3.30])
        self.assertLess(max(far(ps[0], p) for p in ps), 2e-3, c)

    def test_loops_and_blends(self):
        for kind in ["walk", "run", "idle"]:
            a, b = self.feet('cycle(r,"%s",T)' % kind, [0, 1], bone="hand_l")
            self.assertLess(far(a, b), 1e-3)
        self.feet('keys(T,[(0,cycle(r,"walk",0.3)),(1,cycle(r,"run",0.3))])', [0.5])
        for kind in ["flap", "glide"]:
            self.feet('cycle(r,"%s",T)' % kind, [0.3], 'skeleton("bird",1.2)', "wing_l")
        for kind in ["walk", "run", "idle"]:
            self.feet('cycle(r,"%s",T)' % kind, [i / 10 for i in range(10)], 'skeleton("quadruped",0.6)', "hand_l")

    def test_wrong_skeleton(self):
        for s in ['cycle(skeleton("biped"),"flap",0)', 'cycle(skeleton("bird"),"hop",0)', 'cycle(skeleton([("a",(0,0,0),(0,0,1))]),"walk",0)']:
            r = run("p = " + s + self.body, ok=False)
            self.assertIn("cycle: takes", r.stderr + r.stdout)


JIG = '''render(frames=%d,fps=%d)
r = skeleton([("a",(0,0,0),(0,0,1)),("b",0,(0,0,1.5),"a"),("c",0,(0,0,2),"b")])
p = pose(r, move=(%s,0,0))
p = jiggle(p, ["b"], %s)
x = cyl(0.1,2,z0=0) | bind(p)
print(bone(p,"c",1))
'''


class Jiggle(unittest.TestCase):
    move = "0.3*clamp((t-0.2)/0.2,0,1)"

    def test_two_swings_in_one_script(self):
        # Each has its own stiffness, and swings as it does alone.
        head = """render(frames=30,fps=30)
r = skeleton([("a",(0,0,0),(0,0,1)),("b",0,(0,0,1.5),"a"),("c",(1,0,0),(1,0,1),"a")])
p = pose(r, move=(%s,0,0))
""" % self.move
        tail = 'x = cyl(0.1,1.5,z0=0) | bind(p,["a","b"])\ny = cyl(0.1,1,z0=0,at=(1,0,0)) | bind(p,"c")\n'
        b, c = 'p = jiggle(p,["b"],stiffness=3)\n', 'p = jiggle(p,["c"],stiffness=5)\n'
        both, still = Glb(head + b + c + tail), Glb(head + tail)
        for part, one in (("x", b), ("y", c)):
            alone = Glb(head + one + tail)
            off = [max(far(p, q) for k in range(7, 14) for p, q in zip(both.skin(part, k / 30), g.skin(part, k / 30))) for g in (alone, still)]
            self.assertLess(off[0], 1e-4)
            self.assertGreater(off[1], 0.01)

    def test_a_gust_blows_only_when_it_does(self):
        # The wind stops at 0.25 s. What it did shows after that, and at any rate the same.
        gust = "stiffness=1,damping=0.05,wind=((20 if t<0.25 else 0),0,0)"
        g, h, still = (Glb(JIG % (n, n, "0", a)) for n, a in ((12, gust), (24, gust), (12, "stiffness=1,damping=0.05")))
        top = lambda q: [p for k in (6, 8, 10) for p in q.skin("x", k / 12)]
        self.assertLess(max(map(far, top(g), top(h))), 1e-3)
        self.assertGreater(max(map(far, top(g), top(still))), 0.1)

    def test_lags_overshoots_and_settles(self):
        g = Glb(JIG % (60, 30, self.move, "damping=0.15"))
        self.assertEqual(g.errors, [])
        x = [sum(p[0] for p in g.skin("x", k / 30) if p[2] > 1.7) / max(1, sum(p[2] > 1.7 for p in g.skin("x", k / 30))) for k in range(0, 61, 2)]
        self.assertLess(x[4], 0.12)  # the root is at 0.1 at 0.267 s
        self.assertGreater(max(x), 0.32)
        self.assertAlmostEqual(x[-1], 0.3, 1)

    def test_stable_and_same_at_any_rate(self):
        for a in ["stiffness=1000", "stiffness=0.1,damping=0", "stiffness=30,damping=5", "gravity=9.8"]:
            s = JIG % (12, 12, self.move, a)
            g, h = Glb(s), Glb(JIG % (24, 24, self.move, a))
            top = lambda q: q.skin("x", 0.5)[0]
            self.assertTrue(all(abs(c) < 3 for c in top(g)))
            self.assertLess(far(top(g), top(h)), 1e-4)

    def test_loops(self):
        g = Glb(JIG % (30, 30, "0.2*sin(2*pi*t)", "loop=1"))
        a, b = g.skin("x", 0), g.skin("x", 1)
        self.assertLess(max(far(p, q) for p, q in zip(a, b)), 2e-3)

    def test_mistakes(self):
        for s, w in [('jiggle(r,["zz"])', "zz"), ("jiggle(r,[])", "name the bones"), ("jiggle(4,[\"a\"])", "pose")]:
            out = run('r = skeleton([("a",(0,0,0),(0,0,1))])\np = %s\nx=box(1,1,1)' % s, ok=False)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn(w, out.stderr + out.stdout)


GAME = '''clips("idle", "walk", "jump", nod=1)
r = skeleton("biped", 1.75, root=true, names="%s", add=[("weapon_r", 0, (-0.66,-0.12,0.8), "hand_r", "socket")])
p = cycle(r, clip%s) if clip != "nod" else pose(cycle(r, "idle", 0), head=20*sin(2*pi*t))
_b = cyl(0.12, 1.6, z0=0.05, segs=16) | cut(box(1,1,0.001,at=(0,0,5)))
body_LOD0 = _b | subdivide(1) | bind(p)
body_LOD1 = _b | bind(p)
eyes = sphere(0.02, at=(0,-0.1,1.65)) | bind(p, "head")
sword = box(0.03,0.9,0.05,at=(-0.64,-0.5,0.82)) | bind(p, "hand_r")
'''


class Clips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = Glb(GAME % ("humanoid", ""))

    def test_one_skeleton_and_names(self):
        d = self.g.doc
        self.assertEqual(self.g.errors, [])
        self.assertEqual([a["name"] for a in d["animations"]], ["idle", "walk", "jump", "nod"])
        self.assertEqual([a["extras"]["loop"] for a in d["animations"]], [True, True, False, True])
        self.assertEqual(len(d["skins"]), 1)
        self.assertEqual([m["name"] for m in d["nodes"][:4]], ["body_LOD0", "body_LOD1", "eyes", "sword"])
        names = [n["name"] for n in d["nodes"]]
        for n in ("root", "Hips", "LeftUpperArm", "RightLowerLeg", "LeftToes", "weapon_r"):
            self.assertIn(n, names)

    def test_rests_in_the_bind_pose(self):
        for n in self.g.doc["nodes"]:
            self.assertEqual(n.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1])
        self.assertEqual(self.g.node("root")["translation"], [0, 0, 0])

    def test_clips_start_at_0_and_close(self):
        d = self.g.doc
        for k, (a, secs) in enumerate(zip(d["animations"], (4, 1.1, 1.3, 1))):
            ends = set()
            for s in a["samplers"]:
                ts, vs = [x[0] for x in self.g.data(s["input"])], self.g.data(s["output"])
                self.assertEqual(ts[0], 0)
                self.assertEqual(sorted(set(ts)), ts)
                ends.add(round(ts[-1], 4))
                if a["extras"]["loop"]:
                    self.assertEqual(vs[0], vs[-1])
            self.assertLessEqual(ends, {0, secs})

    def test_speed_is_that_of_the_feet(self):
        speed = self.g.doc["animations"][1]["extras"]["speed"]
        self.assertIn("clip walk: 1.1 s, repeats, %.2f m/s" % speed, self.g.out.stdout)
        g = Glb(GAME % ("bob", ", travel=true"))
        for t in (0.0, 0.55, 1.1):
            z = next(n for n in g.nodes(t, 1) if n["name"] == "root")["translation"][2]
            self.assertAlmostEqual(z, speed * t, 3)
            self.assertEqual(next(n for n in self.g.nodes(t, 1) if n["name"] == "root")["translation"], [0, 0, 0])

    def test_no_jump_in_speed_where_it_repeats(self):
        for kind, bone in itertools.product(("walk", "run", "idle"), ("hips", "head", "hand_l", "shin_r")):
            h = 0.005
            a, b, c = (vec(val('bone(cycle(skeleton("biped",1.75),"%s",%g),"%s")' % (kind, x, bone))) for x in (1 - h, 1, h))
            v, w = [y - x for x, y in zip(a, b)], [y - x for x, y in zip(b, c)]
            self.assertLess(far(v, w), 0.0012, kind + bone)

    def test_names_of_others(self):
        for like, want in (("mixamo", ["mixamorig:Hips", "mixamorig:LeftForeArm", "mixamorig:RightUpLeg"]), ("unreal", ["pelvis", "lowerarm_l", "thigh_r", "ball_l"])):
            names = [n["name"] for n in Glb(GAME % (like, "")).doc["nodes"]]
            for n in want:
                self.assertIn(n, names)

    def test_detail_levels_share_the_skeleton(self):
        g = Glb(GAME % ("bob", "") + "\n_b = tube([(0,0,1),(0,0,1.4)],0.12,segs=64) | remesh(0.02)\nbody_LOD0 = _b | bind(p)\nbody_LOD1 = _b | decimate(0.3) | bind(p)")
        n = {m["name"]: g.doc["accessors"][m["primitives"][0]["indices"]]["count"] for m in g.doc["meshes"]}
        self.assertLess(n["body_LOD1"], 0.35 * n["body_LOD0"])
        self.assertEqual(len({x["skin"] for x in g.doc["nodes"] if x.get("name", "").startswith("body_LOD")}), 1)

    def test_motions_on_other_skeletons_and_names(self):
        legs = 'r = skeleton([("hips",(0,0,0.9),(0,0,1.1)),("thigh_l",(0.1,0,0.9),(0.1,0,0.5),"hips"),("shin_l",0,(0.1,0,0.1),"thigh_l"),("foot_l",0,(0.1,-0.15,0.03),"shin_l")])\n'
        self.assertGreater(far(vec(val('bone(cycle(r,"walk",0.1),"foot_l")', legs)), vec(val('bone(cycle(r,"walk",0.6),"foot_l")', legs))), 0.1)
        own = "def ease(x) = 7\ndef _go(x) = 3\npi = 4\n"
        for k in ("walk", "attack", "jump"):
            e = 'bone(cycle(skeleton("biped",1.7),"%s",0.4),"hand_r")' % k
            self.assertEqual(val(e), val(e, own))

    def test_jiggle_bend_limit(self):
        s = 'r = skeleton("biped",1,add=[("tuft",(0,0,1),(0,0,1.2),"head")])\np = jiggle(r,["tuft"],stiffness=1,gravity=200,bend=20)\n'
        x = [v - w for v, w in zip(vec(val('bone(p,"tuft",1)', s)), vec(val('bone(p,"tuft")', s)))]
        self.assertGreater(x[2] / sum(v * v for v in x) ** 0.5, math.cos(math.radians(20.1)))

    def test_open_loop_is_said(self):
        s = 'clips(spin=1%s)\nr = skeleton("biped",1.75)\nx = cyl(0.1,1) | bind(pose(r, head=30*t))'
        self.assertIn("clip spin does not end as it starts", Glb(s % "").out.stderr)
        self.assertNotIn("does not end", Glb(s % ',once=["spin"]').out.stderr)

    def test_mistakes(self):
        for s, want in (('clips("spin")', "seconds of those"), ("clips()", "names of all clips"), ("clips(a=0)", "seconds"), ('clips("walk","walk")', "once"),
                        ('clips("walk")\nclips("run")', "one call"), ('r = skeleton("biped",names="x")', "humanoid"), ('p = cycle(skeleton("bird"),"jump",0)', "biped")):
            r = run(s + "\nx = box(1,1,1)", ok=False)
            self.assertNotEqual(r.returncode, 0, s)
            self.assertIn(want, r.stderr, s)


class Blur(unittest.TestCase):
    SCENE = """render(frames=2, fps=4, size=(96,48), spp=32, denoise=false, bloom=0%s)
x = box(0.3,1,1) | move(4*t-0.8,0,0) | mat("b", color=(1,1,1)%s)
world(color=(0,0,0))
light("area", at=(0,-6,0), look=(0,0,0), power=150, size=2)
camera((0,-4,0), (0,0,0), fov=40)
"""

    def frames(self, shutter, tex=""):
        """The brightness of the middle row of each frame."""
        with TemporaryDirectory() as d:
            if tex:
                chunk = lambda k, x: struct.pack(">I", len(x)) + k + x + struct.pack(">I", zlib.crc32(k + x))
                (Path(d) / "white.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\0\xff\xff\xff")) + chunk(b"IEND", b""))
                tex = ', texture="%s/white.png"' % d
            out = Path(d) / "a.y4m"
            run(self.SCENE % (shutter, tex), "--render", out)
            w = out.read_bytes().split(b"FRAME\n")[1:]
        self.assertEqual(len(w), 2)
        return [list(f[24 * 96:25 * 96]) for f in w]

    def test_one_picture_while_the_shutter_is_open(self):
        # Size, sample count and transparency stay fixed for the frame.
        with TemporaryDirectory() as d:
            for now, still in (("size=(16,12) if t < 0.05 else (8192,8192)", "size=(16,12)"), ("transparent=t < 0.05", "transparent=true"), ("spp=4 if t < 0.05 else 65537", "spp=4")):
                pictures = []
                for how in (now, still):
                    run("p = box(1)\nrender(size=(16,12), spp=4, shutter=1, fps=10)\nrender(%s)\n" % how, "--render", Path(d) / "a.png")
                    pictures.append((Path(d) / "a.png").read_bytes())
                self.assertEqual(*pictures)
            for what in ("snow", "rain"):
                pictures = []
                for when in ("false", "true", "t < 0.05", "t > 0.05"):
                    run(f"p = box(1)\n{what}(0.5 if {when} else 0, size=4, drift=0, fog=0)\n"
                        "camera((0,-4,2),(0,0,0),fov=32)\nrender(size=(24,16), spp=8, shutter=1, fps=10, ground=false)\n",
                        "--render", Path(d) / "a.png")
                    pictures.append((Path(d) / "a.png").read_bytes())
                for image in pictures[2:]:
                    self.assertNotIn(image, pictures[:2], what)

    def test_edges_of_what_moves_are_soft(self):
        soft = lambda row: sum(min(row) + 25 < v < max(row) - 25 for v in row)
        for tex in ("", "yes"):
            still, blur = self.frames("", tex), self.frames(", shutter=0.5", tex)
            self.assertEqual(still, self.frames(", shutter=0", tex))
            for a, b in zip(still, blur):
                self.assertLess(soft(a), 4)
                self.assertGreater(soft(b), 6)


if __name__ == "__main__":
    unittest.main()
