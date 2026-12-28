"""Read Bob's FBX records independently using only Python's standard library.

Run with BOB=/path/to/bob-fbx python3 bench/test_fbx.py.
For importer and animation checks see fbx_blender.py.
"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "target/bob-fbx")).resolve()
MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
NULL = bytes(13)
BOX = "base=box(1,2,3)"
RIG = '''rig=skeleton([("arm",(0,0,0),(0,0,1)),("hand",(0,0,1),(0,0,2),"arm")])
p=pose(rig,hand=60*t,move=(0,t,0))
forearm=cyl(0.1,2,z0=0,segs=16) | bind(p)
palm=box(0.2) | move(0,0,2) | bind(p,"hand")
'''


class Node:
    def __init__(self, data, at):
        self.end, count, size, n = struct.unpack_from("<IIIB", data, at)
        at += 13
        self.name = data[at:at+n].decode()
        at += n
        stop = at + size
        self.args = []
        for _ in range(count):
            tag = chr(data[at])
            at += 1
            if tag in "ILD":
                fmt = {"I": "i", "L": "q", "D": "d"}[tag]
                value, = struct.unpack_from("<" + fmt, data, at)
                at += struct.calcsize("<" + fmt)
            elif tag in "SR":
                length, = struct.unpack_from("<I", data, at)
                at += 4
                value = data[at:at+length]
                if tag == "S":
                    value = value.decode()
                at += length
            else:
                fmt = {"d": "d", "f": "f", "l": "q", "i": "i"}[tag]
                n, encoding, length = struct.unpack_from("<III", data, at)
                assert encoding == 0 and length == struct.calcsize("<" + fmt) * n
                at += 12
                value = struct.unpack_from("<" + str(n) + fmt, data, at)
                assert all(math.isfinite(x) for x in value)
                at += length
            self.args.append(value)
        assert at == stop
        self.children = []
        if at < self.end:
            while at < self.end - 13:
                child = Node(data, at)
                self.children.append(child)
                at = child.end
            assert data[at:at+13] == NULL
            at += 13
        assert at == self.end

    def all(self, key):
        return [c for c in self.children if c.name == key]

    def __getitem__(self, key):
        child, = self.all(key)
        return child

    def value(self, key):
        value, = self[key].args
        return value

    def prop(self, key):
        prop, = [c.args for c in self["Properties70"].all("P") if c.args[0] == key]
        return prop[4:]

    @property
    def label(self):
        return self.args[1].split("\0\x01")[0]


class Document:
    def __init__(self, data):
        assert data[:27] == MAGIC + struct.pack("<I", 7400)
        at, self.nodes = 27, {}
        while data[at:at+13] != NULL:
            top = Node(data, at)
            self.nodes[top.name] = top
            at = top.end
        assert data[-16:] == bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
        assert struct.unpack_from("<I", data, len(data)-140) == (7400,)
        self.objects = self.nodes["Objects"]
        ids = {c.args[0] for c in self.objects.children}
        assert len(ids) == len(self.objects.children) and 0 not in ids
        counts = Counter(c.name for c in self.objects.children)
        counts["GlobalSettings"] += 1
        defs = self.nodes["Definitions"]
        assert defs.value("Count") == sum(counts.values())
        for item in defs.all("ObjectType"):
            assert item.value("Count") == counts.pop(item.args[0], 0)
        assert not counts
        self.links = [c.args for c in self.nodes["Connections"].all("C")]
        for kind, a, b, *prop in self.links:
            assert a in ids and (b == 0 or b in ids)
            assert kind == ("OP" if prop else "OO")

    def get(self, kind, sub=None):
        return [n for n in self.objects.all(kind) if sub is None or n.args[2] == sub]


class TestFbx(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "result.fbx"

    def run_bob(self, script, *args, ok=True):
        result = subprocess.run([BOB, "eval", *args, "-"], text=True, input=script, cwd=self.folder,
                                timeout=30, capture_output=True)
        self.assertEqual(result.returncode, 0 if ok else 1, result.stdout + result.stderr)
        return result

    def export(self, script, *args):
        self.run_bob(script, "--out", self.path, *args)
        return Document(self.path.read_bytes())

    def test_axes_units_and_geometry(self):
        doc = self.export('units("mm")\n' + BOX)
        settings = doc.nodes["GlobalSettings"]
        for key, x in [("UnitScaleFactor", 1.0), ("UpAxis", 2), ("FrontAxisSign", -1), ("CoordAxis", 0)]:
            self.assertEqual(settings.prop(key), [x])
        mesh, = doc.get("Geometry", "Mesh")
        pts = mesh.value("Vertices")
        self.assertEqual(len(pts), 24)
        for i in range(3):
            self.assertAlmostEqual(max(pts[i::3]) - min(pts[i::3]), (i+1)/10)
        idx = mesh.value("PolygonVertexIndex")
        self.assertEqual(len(idx), 36)
        self.assertEqual([x < 0 for x in idx], [False, False, True] * 12)
        self.assertEqual({x if x >= 0 else ~x for x in idx}, set(range(8)))
        # A triangulated box has twelve sharp edges and six smooth diagonals.
        edges = mesh.value("Edges")
        self.assertEqual(len(edges), 18)
        smoothing = mesh["LayerElementSmoothing"]
        self.assertEqual(smoothing.value("MappingInformationType"), "ByEdge")
        self.assertEqual(Counter(smoothing.value("Smoothing")), {0: 12, 1: 6})
        normals = mesh["LayerElementNormal"].value("Normals")
        self.assertEqual(len(normals), 3 * len(idx))
        for i in range(0, len(normals), 3):
            self.assertAlmostEqual(math.hypot(*normals[i:i+3]), 1.0)
        uv = mesh["LayerElementUV"]
        self.assertEqual(len(uv.value("UV")), 2 * len(idx))
        self.assertEqual(uv.value("UVIndex"), tuple(range(len(idx))))

    def test_format_batch_and_multi_output(self):
        src = "x=box(1)\ny=box(2)"
        self.assertEqual([m.label for m in self.export(src).get("Model")], ["y"])
        path = self.folder / "a.tmp"
        self.run_bob(src, "--format", "fbx", "--out", path)
        self.assertEqual(self.path.read_bytes(), path.read_bytes())
        doc = self.export(src, "--scene", "--out", "a.FBX", "--out", "a.glb", "--out", "a.obj")
        self.assertEqual([m.label for m in doc.get("Model")], ["x", "y"])
        self.assertEqual((self.folder / "a.FBX").read_bytes(), self.path.read_bytes())
        self.assertEqual((self.folder / "a.glb").read_bytes()[:4], b"glTF")
        self.assertIn("o x", (self.folder / "a.obj").read_text())
        result = self.run_bob(src, "--scene", "--out-dir", ".", "--ext", ".fbx")
        self.assertTrue(json.loads(result.stdout)["ok"])
        self.assertEqual((self.folder / "-.fbx").read_bytes(), self.path.read_bytes())

    def test_groups_and_pivots(self):
        doc = self.export(BOX + '\ngroup("house",["base"],pivot=(1,2,3))\n'
                         'group("house/door",["base"],pivot=(3,4,5))')
        nodes = {n.label: n for n in doc.get("Model")}
        self.assertEqual(nodes["house"].prop("Lcl Translation"), [100, 200, 300])
        self.assertEqual(nodes["door"].prop("Lcl Translation"), [200, 200, 200])
        for a, b in [("base", "door"), ("door", "house")]:
            self.assertIn(["OO", nodes[a].args[0], nodes[b].args[0]], doc.links)

    def test_empty_part_name_in_group(self):
        (self.folder / ".obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        parts = 'load(".obj", parts=true)\na=box(1)\nb=box(2)\nc=box(3)\n'
        group = 'group("g", ["", "a", "b", "c"])'
        glb = self.folder / "result.glb"
        doc = self.export(parts + group, "--scene", "--out", glb)
        models = {m.label: m.args[0] for m in doc.get("Model")}
        self.assertIn(["OO", models[""], models["g"]], doc.links)
        raw = glb.read_bytes()
        size, = struct.unpack_from("<I", raw, 12)
        nodes = json.loads(raw[20:20+size])["nodes"]
        children = next(n["children"] for n in nodes if n["name"] == "g")
        self.assertEqual([nodes[i]["name"] for i in children], ["", "a", "b", "c"])

        # An earlier assignment of the unnamed part must leave both exports unchanged.
        fbx = self.path.read_bytes()
        self.export(parts + 'group("x", [""])\n' + group, "--scene", "--out", glb)
        self.assertEqual(glb.read_bytes(), raw)
        self.assertEqual(self.path.read_bytes(), fbx)

    def test_batch_shapes_and_sets(self):
        source = "w=1\nblink=0\nx=box(w,1,1-0.8*blink)"
        self.run_bob(source, "--variant", "w=2", "--variant", "w=3", "--out-dir", ".",
                     "--ext", "fbx", "--shape", "blink=1")
        for i, width in enumerate((2, 3)):
            doc = self.export(source, "--set", f"w={width}", "--shape", "blink=1")
            self.assertEqual(self.path.read_bytes(), (self.folder / f"-_{i}.fbx").read_bytes())
            self.assertEqual(doc.get("Geometry", "Shape")[0].label, "blink")
            self.assertEqual(max(doc.get("Geometry", "Mesh")[0].value("Vertices")[::3]), width*50)

    def test_instances(self):
        src = ('_part = box(1,2,3) | mat("steel")\n'
               'inst(_part, at=[(0,0,0),(1,2,3)], rot=[(0,0,0),(0,0,90)], scale=[(1,1,1),(2,3,4)])')
        doc = self.export(src, "--scene")
        a, b = doc.get("Model", "Mesh")
        mesh, = doc.get("Geometry")
        mat, = doc.get("Material")
        for node in (a, b):
            for link in (mesh, mat):
                self.assertIn(["OO", link.args[0], node.args[0]], doc.links)
        self.assertEqual(b.prop("Lcl Translation"), [100, 200, 300])
        self.assertAlmostEqual(b.prop("Lcl Rotation")[2], 90)
        self.assertEqual(b.prop("Lcl Scaling"), [2, 3, 4])

    def test_camera_and_light_only(self):
        doc = self.export('camera((2,-4,1),(0,0,0), fov=42)\nlight("point", at=(1,1,1), power=2)')
        self.assertFalse(doc.get("Geometry"))
        camera, = doc.get("NodeAttribute", "Camera")
        self.assertEqual(camera.prop("FieldOfView"), [42])
        light, = doc.get("NodeAttribute", "Light")
        self.assertEqual(light.prop("Intensity"), [200])

    def test_scene_animation(self):
        source = '''camera((t,-3,1), (0,0,0), fov=40+10*t, focus=2+t)
light("point", at=(0,1+t,2), color=(1,0.2+t/2,0), power=2+3*t)
render(frames=4, fps=4, size=(480,480))'''
        doc = self.export(source)
        properties = {link[3] for link in doc.links if link[0] == "OP"}
        self.assertTrue({"FocalLength", "FieldOfView", "FocusDistance", "Intensity", "Color",
                         "Lcl Translation", "Lcl Rotation"} <= properties)
        camera, = doc.get("NodeAttribute", "Camera")
        self.assertEqual(camera.prop("FocusDistance"), [200])
        for channel, first, last in [("Intensity", 200, 500), ("FieldOfView", 40, 50),
                                     ("FocusDistance", 200000, 300000)]:
            curve_id, = [c[1] for c in doc.links if c[0] == "OP" and c[3] == "d|" + channel]
            curve, = [c for c in doc.get("AnimationCurve") if c.args[0] == curve_id]
            values = curve.value("KeyValueFloat")
            self.assertEqual((values[0], values[-1]), (first, last))

    def test_obj_uv_and_material(self):
        (self.folder / "uv.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt .1 .2\nvt .3 .4\nvt .5 .6\nf 1/1 2/2 3/3\n")
        doc = self.export('tri=load("uv.obj") | mat("gold",roughness=0.25,metallic=0.7,alpha=0.4)')
        uv = doc.get("Geometry")[0]["LayerElementUV"].value("UV")
        for a, b in zip(uv, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), strict=True):
            self.assertAlmostEqual(a, b)
        mat, = doc.get("Material")
        self.assertEqual(mat.label, "gold")
        for key, x in [("Opacity", 0.4), ("ReflectionFactor", 0.7), ("Shininess", 56.25)]:
            self.assertAlmostEqual(mat.prop(key)[0], x)

    def test_embedded_maps_and_selection(self):
        self.run_bob(BOX, "--render", "map.png", "--size", "32x32", "--spp", "1")
        doc = self.export('a=box(1) | mat(texture="map.png",rough_tex="map.png")\n'
                          'b=box(2) | mat(texture="map.png",bump_tex="map.png")', "--scene")
        self.assertEqual(len(doc.get("Video")), 2)
        for video in doc.get("Video"):
            self.assertTrue(video.value("Content").startswith(b"\x89PNG"))
            self.assertEqual(Path(video.value("RelativeFilename")).name, video.label)
        self.assertEqual({link[3] for link in doc.links if link[0] == "OP"},
                         {"DiffuseColor", "ShininessExponent", "Bump"})
        self.assertFalse(self.export('bad=box(1) | mat(texture="missing.png")\n' + BOX).get("Texture"))

    def test_triangulated_face_centre_follows_the_shape(self):
        # A polygon with two collinear edges needs an extra point in Bob's
        # triangulation if it has UVs. Its delta is the mean over the entire original ring.
        (self.folder / "flat.obj").write_text(
            "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nf 1 2 3 4 5\n")
        doc = self.export('w=1\nx=load("flat.obj") | unwrap() | scale(w,1,1)', "--shape", "w=2")
        mesh, = doc.get("Geometry", "Mesh")
        shape, = doc.get("Geometry", "Shape")
        self.assertEqual(mesh.value("Vertices")[-3:], (100, 80, 0))
        self.assertEqual(shape.value("Indexes"), (1, 2, 3, 5))
        self.assertEqual(shape.value("Vertices")[-3:], (100, 0, 0))
        # Without UVs its triangles are made even, and have only its own points.
        doc = self.export('w=1\nx=load("flat.obj") | scale(w,1,1)', "--shape", "w=2")
        mesh, = doc.get("Geometry", "Mesh")
        shape, = doc.get("Geometry", "Shape")
        self.assertEqual(len(mesh.value("Vertices")), 15)
        self.assertEqual(shape.value("Indexes"), (1, 2, 3))

    def test_two_clips_and_skin(self):
        doc = self.export('clips(a=1,b=0.5,once=["a","b"])\n' + RIG, "--fps", "8",
                          "--out", "copy.glb", "--out", "copy.fbx")
        self.assertEqual((self.folder / "copy.fbx").read_bytes(), self.path.read_bytes())
        glb = (self.folder / "copy.glb").read_bytes()
        size, = struct.unpack_from("<I", glb, 12)
        self.assertEqual([a["name"] for a in json.loads(glb[20:20+size])["animations"]], ["a", "b"])
        self.assertEqual([n.label for n in doc.get("AnimationStack")], ["a", "b"])
        self.assertEqual([n.prop("LocalStop")[0] for n in doc.get("AnimationStack")], [46186158000, 23093079000])
        takes = doc.nodes["Takes"]
        self.assertEqual(takes.value("Current"), "a")
        self.assertEqual([take.args for take in takes.all("Take")], [["a"], ["b"]])
        for take, stack in zip(takes.all("Take"), doc.get("AnimationStack"), strict=True):
            for key in ("LocalTime", "ReferenceTime"):
                self.assertEqual(take[key].args, [0, stack.prop("LocalStop")[0]])
        for model in doc.get("Model"):
            if model.args[2] != "Null":
                self.assertEqual(model.prop("DefaultAttributeIndex"), [0])
        self.assertEqual(len(doc.get("Model", "LimbNode")), 4)
        self.assertEqual(len(doc.get("Deformer", "Skin")), 2)
        self.assertEqual(len(doc.get("Pose")), 2)
        for skin, mesh in zip(doc.get("Deformer", "Skin"), doc.get("Geometry"), strict=True):
            sums = [0] * (len(mesh.value("Vertices")) // 3)
            for cluster in doc.get("Deformer", "Cluster"):
                if ["OO", cluster.args[0], skin.args[0]] in doc.links:
                    for idx, w in zip(cluster.value("Indexes"), cluster.value("Weights"), strict=True):
                        sums[idx] += w
                    self.assertEqual(len(cluster.value("TransformLink")), 16)
            for w in sums:
                self.assertAlmostEqual(w, 1)
        self.assertTrue(doc.get("AnimationCurve"))
        for curve in doc.get("AnimationCurve"):
            time = curve.value("KeyTime")
            self.assertEqual(time, tuple(sorted(set(time))))
            self.assertEqual(len(time), len(curve.value("KeyValueFloat")))

    def test_clips_reset_inactive_channels(self):
        source = '''clips(spin=1,hold=0.5,once=["spin","hold"])
wide=0
amount=t if clip=="spin" else 0
rotor=box(1,2,3) | rot(0,0,90*amount)
strip=join(box(1),box(1) | move(2+wide,0,amount))
light("point",at=(0,1,2),power=2+amount)'''
        doc = self.export(source, "--fps", "4", "--scene", "--shape", "wide=1")
        # Animated channels have matching targets in both clips. Explicit
        # sliders are never forced back to zero by the animation.
        layers = {l.args[0]: l.label for l in doc.get("AnimationLayer")}
        channel = {src: layers[dst] for kind, src, dst, *_ in doc.links if kind == "OO" and dst in layers}
        targets = {link[1]: (link[2], link[3]) for link in doc.links if link[0] == "OP" and link[1] in channel}
        spin = [targets[k] for k, clip in channel.items() if clip == "spin"]
        hold = [targets[k] for k, clip in channel.items() if clip == "hold"]
        self.assertCountEqual(spin, hold)
        self.assertCountEqual([prop for _, prop in hold], ["Lcl Rotation", "Intensity"] + ["DeformPercent"] * 4)
        wide, = [c for c in doc.get("Deformer", "BlendShapeChannel") if c.label == "wide"]
        self.assertNotIn(wide.args[0], [k for k, _ in hold])
        curves = {c.args[0]: c for c in doc.get("AnimationCurve")}
        for kind, src, dst, *_ in doc.links:
            if channel.get(dst) == "hold" and kind == "OP":
                curve = curves[src]
                self.assertEqual(curve.value("KeyTime"), (0, 23093079000))
                value = 200 if targets[dst][1] == "Intensity" else 0
                self.assertEqual(curve.value("KeyValueFloat"), (value, value))

    def test_shapes_and_animated_deformation(self):
        doc = self.export("blink=0\nx=box(1,1,1-0.8*blink)", "--shape", "blink=1")
        shape, = doc.get("Geometry", "Shape")
        self.assertEqual(shape.label, "blink")
        self.assertEqual(len(shape.value("Indexes")), 8)
        self.assertAlmostEqual(max(shape.value("Vertices")), 40)
        doc = self.export("x=join(box(1),box(1) | move(2,0,t))\nrender(frames=4,fps=4)")
        self.assertEqual(len(doc.get("Deformer", "BlendShapeChannel")), 4)
        self.assertEqual(len(doc.get("AnimationCurve")), 4)
        result = self.run_bob("x=sphere(1,segs=10+frame)\nrender(frames=3)", "--out", self.path)
        self.assertIn("topology", result.stdout + result.stderr)
        self.assertFalse(Document(self.path.read_bytes()).get("Geometry", "Shape"))

    def test_mirrored_part(self):
        """A part whose scale passes zero is mirrored: Bob turns its faces over, and an FBX reader does by the scale."""
        for frames in (6, 5):  # also where only the last frame is mirrored
            result = self.run_bob("x=box(1,2,3) | move(0.2,0.1,0) | scale(1.05-%s*frame,1,1)\nrender(frames=%d,fps=4)" % (0.3 if frames == 6 else 0.22, frames),
                                  "--out", self.path)
            self.assertNotIn("FBX", result.stdout + result.stderr)
            doc = Document(self.path.read_bytes())
            self.assertFalse(doc.get("Geometry", "Shape"))
            stretch = [c.value("KeyValueFloat") for c in doc.get("AnimationCurve")]
            self.assertTrue(any(min(v) < 0 and abs(min(v) + max(v)) < 1e-5 for v in stretch), stretch)
        # A shape of its own and mirrored: the points are right, and a warning tells of the faces.
        bend = "x=join(box(1),box(1) | move(2,0,t)) | scale(1-2.2*t,1,1)\nrender(frames=4,fps=4)"
        result = self.run_bob(bend, "--out", self.path)
        self.assertIn("x: mirrored in some frames", result.stdout + result.stderr)
        self.assertEqual(len(Document(self.path.read_bytes()).get("Geometry", "Shape")), 4)

    def test_clips_are_told_once(self):
        script = 'clips("walk","run")\nx=box(1) | move(0,0,t)'
        for outs in ([self.path], [self.path, self.folder / "x.glb"], [self.folder / "x.glb", self.path]):
            result = self.run_bob(script, *[a for out in outs for a in ("--out", out)])
            self.assertEqual((result.stdout + result.stderr).count("clip walk: "), 1)

    def test_last_frame_with_other_faces_is_reported(self):
        result = self.run_bob("x=sphere(1,segs=10+(1 if frame==3 else 0))\nrender(frames=3)", "--out", self.path)
        self.assertIn("x: its faces change in the last frame", result.stdout + result.stderr)

    def test_blend_shapes_before_skinning(self):
        source = RIG.replace("box(0.2)", "box(0.2,0.2+t,0.2+grip)")
        doc = self.export("grip=0\n" + source + "render(frames=4,fps=4)", "--shape", "grip=1")
        shapes = doc.get("Geometry", "Shape")
        self.assertEqual([s.label for s in shapes], ["frame_1", "frame_2", "frame_3", "frame_4", "grip"])
        self.assertEqual(len(doc.get("Deformer", "Skin")), 2)
        palm = next(n for n in doc.get("Geometry", "Mesh") if n.label == "palm")
        blend, = doc.get("Deformer", "BlendShape")
        self.assertIn(["OO", blend.args[0], palm.args[0]], doc.links)
        for i, shape in enumerate(shapes):
            offsets = shape.value("Vertices")
            for axis in range(3):
                maximum = max(map(abs, offsets[axis::3]))
                if i < 4:
                    self.assertAlmostEqual(maximum, (i+1)*12.5 if axis == 1 else 0)
                else:
                    self.assertAlmostEqual(maximum, 50 if axis == 2 else 0)

    def test_skinned_topology_change_is_reported(self):
        result = self.run_bob(RIG.replace("segs=16", "segs=16+frame") + "render(frames=3)",
                              "--json", "--out", self.path)
        self.assertIn("skin weights", result.stdout)
        self.assertEqual(len(Document(self.path.read_bytes()).get("Deformer", "Skin")), 2)

    def test_fur_follows_its_part(self):
        coat = ' | mat("coat",color=(0.8,0.5,0.2)) | fur(length=0.02,export=100)'
        doc = self.export('ball=sphere(0.1,segs=16)' + coat + '|rot(0,90*t,0)|move(t,0,0)\n'
                          'inst(sphere(0.1,segs=16)' + coat + ',at=[(0,1,0),(0,2,0)],name="copy")\n'
                          'inst(box(0.1),at=[(1,1,0),(1,2,0)],name="cube")\n'
                          'group("toy/ball",["ball"],pivot=(0,0,0.1))\n'
                          'rig=skeleton([("arm",(0,0,0),(0,0,0.1)),("hand",(0,0,0.1),(0,0,0.2),"arm")])\n'
                          '_leg=cyl(0.03,0.2,z0=0,segs=16)' + coat + '\n'
                          'leg=_leg|bind(pose(rig,hand=60*t))\nrender(frames=5,fps=5)', "--scene")
        models = {n.label: n for n in doc.get("Model", "Mesh")}
        up = lambda n: [c[2] for c in doc.links if c[0] == "OO" and c[1] == n.args[0]]
        curves = {}
        for c in doc.links:
            if c[0] == "OP" and c[3].startswith("Lcl "):
                curves.setdefault(c[2], set()).add(c[3])
        for name in ("ball", "copy_0", "copy_1", "leg"):
            coats = [n for k, n in models.items() if k.startswith(name + ".fur")]
            self.assertGreater(len(coats), 1)
            for n in coats:
                self.assertEqual(up(n), up(models[name]))
                self.assertEqual(curves.get(n.args[0]), curves.get(models[name].args[0]), n.label)
        self.assertIn("Lcl Translation", curves[models["ball"].args[0]])
        # Every part of the leg has a skin.
        legs = sum(k.startswith("leg") for k in models)
        self.assertEqual(len(doc.get("Deformer", "Skin")), legs)
        # The copies of the plain box still share their mesh.
        shared = [[c[1] for c in doc.links if c[0] == "OO" and c[2] == models[n].args[0]] for n in ("cube_0", "cube_1")]
        self.assertEqual(*shared)

    def test_fur_turns_with_a_shape_even_across_colours(self):
        source = '''angle=0
ball=sphere(0.1,segs=16) | rot(0,0,angle) | fur(length=0.02,export=100,tip=(1,0,0))'''
        doc = self.export(source, "--shape", "angle=90")
        meshes = doc.get("Geometry", "Mesh")
        self.assertGreater(len(meshes), 2)
        for mesh, shape in zip(meshes, doc.get("Geometry", "Shape"), strict=True):
            self.assertEqual(shape.label, "angle")
            v = mesh.value("Vertices")
            delta = shape.value("Vertices")
            for j, i in enumerate(shape.value("Indexes")):
                x, y, z = v[3*i:3*i+3]
                dx, dy, dz = delta[3*j:3*j+3]
                self.assertAlmostEqual(x+dx, -y)
                self.assertAlmostEqual(y+dy, x)
                self.assertAlmostEqual(dz, 0)
            if ".fur" in mesh.label:
                self.assertEqual(len(delta), len(v))

    def test_fur_only_moves_on_deformed_triangles(self):
        source = '''coat=join(box(0.1),box(0.1)|move(0.2,0,t*0.1)) | fur(length=0.02,export=100,jitter=0)
render(frames=4,fps=4)'''
        doc = self.export(source)
        _, coat = doc.get("Geometry", "Mesh")
        x = coat.value("Vertices")[::3]
        moved = tuple(i for i, p in enumerate(x) if p > 10)
        self.assertTrue(0 < len(moved) < len(x))
        shapes = doc.get("Geometry", "Shape")
        self.assertEqual(len(shapes), 8)
        for frame, shape in enumerate(shapes[4:], 1):
            self.assertEqual(shape.value("Indexes"), moved)
            for z in shape.value("Vertices")[2::3]:
                self.assertAlmostEqual(z, 2.5*frame)
        self.assertEqual(len(doc.get("AnimationCurve")), 8)

    def test_fur_shapes_before_skinning(self):
        source = '''offset=0
rig=skeleton([("arm",(0,0,0),(0,0,0.2))])
leg=cyl(0.03,0.2,z0=0,segs=16) | move(offset,0,t*0.01) | fur(length=0.02,export=100) | bind(pose(rig,arm=60*t))
render(frames=3,fps=3)'''
        doc = self.export(source, "--shape", "offset=0.05")
        self.assertEqual(len(doc.get("Deformer", "Skin")), 2)
        self.assertEqual([s.label for s in doc.get("Geometry", "Shape")],
                         ["frame_1","frame_2","frame_3","offset"]*2)
        for dx in doc.get("Geometry", "Shape")[-1].value("Vertices")[::3]:
            self.assertAlmostEqual(dx, 5)

    def test_fur_rejects_collapsed_shape_before_writing(self):
        self.path.write_bytes(b"keep")
        source = '''w=1
x=box(1)|deform(lattice,corners=[(0,0,0),(w,0,0),(0,1,0),(w,1,0),(0,0,1),(w,0,1),(0,1,1),(w,1,1)])|fur(export=100)'''
        result = self.run_bob(source, "--shape", "w=0", "--out", self.path, ok=False)
        self.assertIn("collapses", result.stdout + result.stderr)
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_errors_leave_existing_file_intact(self):
        self.path.write_bytes(b"keep")
        for src, args in [('x=box(1) | mat(texture="missing.png")', []),
                          ("camera((0,0,3),(0,0,0),fov=0)", []),
                          ("w=1\nx=box(w)", ["--shape", "w=2;y=3"]),
                          ("n=10\nx=sphere(1,segs=n)", ["--shape", "n=12"]),
                          (BOX, ["--shape", "bad=3"]), ("n=0\nx=box(1+n)", ["--shape", "n=1", "--shape", "n=2"])]:
            result = self.run_bob(src, "--json", "--out", self.path, *args, ok=False)
            self.assertFalse(json.loads(result.stdout)["ok"])
            self.assertEqual(self.path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
