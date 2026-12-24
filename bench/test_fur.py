"""fur(): strands stay with the part, files warn, wrong values are told, and coats have their colour."""
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zlib

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
SIZE = 72
# Even light, so that a turned part looks the same to a camera that turned with it.
EVEN = "world(color=(1,1,1), strength=0.5)\n"
LOOK = "render(size=(%d,%d), spp=16, ground=false, denoise=false, tonemap=\"none\", exposure=0, bloom=0, clamp=0, threads=2)\n" % (SIZE, SIZE)
BALL = 'ball = sphere(0.1, segs=24) | mat("coat", color=(0.8,0.5,0.2), wear=0)'


def pictures(source, *flags):
    """The pixels of each frame of a render: lists of (r, g, b), 0 to 255."""
    with TemporaryDirectory() as d:
        r = subprocess.run([BOB, "eval", "-q", *flags, "--render", Path(d) / "a.png", "-"], input=source, text=True, capture_output=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        return [unpack(p.read_bytes()) for p in sorted(Path(d).iterdir())]


def picture(source):
    return pictures(source)[0]


def unpack(data, alpha=False):
    at, raw = 8, b""
    while at < len(data):
        n, kind = struct.unpack_from(">I4s", data, at)
        if kind == b"IHDR":
            w, h = struct.unpack_from(">II", data, at + 8)
            step = {2: 3, 6: 4}[data[at + 17]]
        if kind == b"IDAT":
            raw += data[at + 8:at + 8 + n]
        at += 12 + n
    channels = step if alpha else 3
    raw, line, out = zlib.decompress(raw), bytes(w * step), []
    for y in range(h):
        kind, row = raw[y * (w * step + 1)], bytearray(raw[y * (w * step + 1) + 1:(y + 1) * (w * step + 1)])
        for i in range(len(row)):
            a, b, c = row[i - step] if i >= step else 0, line[i], line[i - step] if i >= step else 0
            p = a + b - c
            paeth = min((a, b, c), key=lambda v: abs(p - v))
            row[i] = (row[i] + (0, a, b, (a + b) // 2, paeth)[kind]) & 255
        line = bytes(row)
        out += [tuple(row[i:i + channels]) for i in range(0, len(row), step)]
    return out


def apart(a, b):
    """The mean difference of two pictures."""
    return sum(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q)) / (3 * len(a))


def middle(pixels):
    """The mean colour of the middle, in linear light."""
    s, n = [0.0] * 3, 0
    for y in range(SIZE * 3 // 8, SIZE * 5 // 8):
        for x in range(SIZE * 3 // 8, SIZE * 5 // 8):
            for i, c in enumerate(pixels[y * SIZE + x]):
                c /= 255
                s[i] += c / 12.92 if c < 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            n += 1
    return [c / n for c in s]


def evaluate(source, *flags):
    return subprocess.run([BOB, "eval", *flags, "-"], input=source, text=True, capture_output=True, timeout=60)


class Fur(unittest.TestCase):
    def test_strands_stay_as_the_part_moves(self):
        cam = "camera((%s,-0.9,0.1), (%s,0,0), fov=17)\n"
        first = picture(BALL + " | fur(length=0.02)\n" + cam % (0, 0) + EVEN + LOOK)
        # In a later frame, and with other parts before it in the scene.
        moved = picture("_t = icosphere(0.1, 3)\nother = _t | move(0,9,0)\n" + BALL + " | fur(length=0.02) | move(0.4,0,0)\n" + cam % (0.4, 0.4) + EVEN + LOOK)
        other = picture(BALL + " | fur(length=0.0202)\n" + cam % (0, 0) + EVEN + LOOK)
        self.assertGreater(apart(first, other), 1)
        self.assertLess(apart(first, moved), 0.5 * apart(first, other))

    def test_strands_turn_with_the_part(self):
        half = math.sqrt(0.5)
        still = picture(BALL + " | fur(length=0.02, lie=(1,0,0))\ncamera((0,-0.9,0), (0,0,0), fov=17)\n" + EVEN + LOOK)
        turned = picture(BALL + " | fur(length=0.02, lie=(1,0,0)) | rot(0,0,45)\ncamera((%f,%f,0), (0,0,0), fov=17)\n" % (0.9 * half, -0.9 * half) + EVEN + LOOK)
        other = picture(BALL + " | fur(length=0.02, lie=(1,0,0.2))\ncamera((0,-0.9,0), (0,0,0), fov=17)\n" + EVEN + LOOK)
        self.assertLess(apart(still, turned), 0.5 * apart(still, other))

    def test_strands_follow_bones(self):
        arm = '''
rig = skeleton([("upper",(0,0,0),(0,0,0.1)), ("lower",(0,0,0.1),(0,0,0.2),"upper")])
_arm = cyl(0.03, 0.2, z0=0, segs=16) | remesh(0.012) | mat("coat", color=(0.8,0.5,0.2), wear=0) | fur(length=0.02)
'''
        cam = "camera((0,-0.9,0), (0,0,0), fov=30)\n"
        up = picture(arm + "arm = _arm\n" + cam + EVEN + LOOK)
        bent = picture(arm + "arm = _arm | bind(pose(rig, upper=(0,90,0)))\n" + cam + EVEN + LOOK)
        turned = min(apart(bent, picture(arm + "arm = _arm | rot(0,%d,0)\n" % k + cam + EVEN + LOOK)) for k in (90, -90))
        # Set down elsewhere after the bend, as in a walk.
        there = picture(arm + "arm = _arm | bind(pose(rig, upper=(0,90,0))) | move(0.3,0,0)\n" + cam.replace("(0,", "(0.3,") + EVEN + LOOK)
        self.assertLess(apart(bent, there), 2)
        self.assertGreater(apart(bent, up), 10)
        self.assertLess(turned, 2)

    def test_files_leave_the_strands_out(self):
        with TemporaryDirectory() as d:
            for kind in ("glb", "stl", "obj", "3mf"):
                files = []
                for op in ("", " | fur()"):
                    path = Path(d) / ("a." + kind)
                    r = evaluate(BALL + op + "\n", "--out", path)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual((r.stdout + r.stderr).count("without its strands"), 1 if op else 0)
                    files.append(path.read_bytes())
                self.assertEqual(files[0], files[1], kind)
        self.assertNotIn("strands", evaluate(BALL + " | fur()\n").stdout)

    def test_wrong_values_are_told(self):
        for args, told in (("length=-1", "'length' must be 0 to"), ("density=50", "'density' must be 0 to 20"), ("lift=2", "'lift' must be 0 to 1"),
                           ("curl=-0.1", "'curl' must be 0 to 1"), ('clump="a"', "'clump' must be a number"), ('color="nocolor"', "'color' must be"),
                           ("lenght=0.1", "did you mean 'length'")):
            r = evaluate(BALL + f" | fur({args})\n")
            self.assertNotEqual(r.returncode, 0, args)
            self.assertIn(told, r.stdout + r.stderr)

    def test_coats_have_their_colour(self):
        # All light coming from all round, a coat sends back the share of it that its colour says, a white
        # one all of it.
        cam = "camera((0,-0.9,0), (0,0,0), fov=17)\n"
        sky = middle(picture("p = sphere(0.01, at=(0,5,0))\n" + cam.replace("(0,0,0)", "(0,0,1)") + EVEN + LOOK))[0]
        for text, want in (("1,1,1", (1, 1, 1)), ("0.8,0.5,0.2", (0.604, 0.214, 0.033)), ("0.1,0.1,0.1", (0.01, 0.01, 0.01))):
            got = middle(picture(BALL.replace("0.8,0.5,0.2", text) + " | fur(length=0.01)\n" + cam + EVEN + LOOK))
            for g, c in zip(got, want):
                self.assertAlmostEqual(g / sky, c, delta=0.03 + 0.05 * c, msg=text)

    def test_a_coat_is_wider_than_its_skin(self):
        cam = "camera((0,-0.9,0), (0,0,0), fov=17)\n"
        skin, coat = (picture(BALL + op + "\n" + cam + EVEN + LOOK) for op in ("", " | fur(length=0.02)"))
        # Pixels not as bright as the sky.
        count = [sum(p[2] < 160 for p in a) for a in (skin, coat)]
        self.assertGreater(count[1], count[0] * 1.08)
        self.assertLess(count[1], count[0] * 1.5)

    def test_light_from_left_and_right_is_the_same(self):
        # Where a ray met a strand, left or right of its middle, has to last over the bounces: once it was
        # pushed to the right behind the first strand, and the right side of a coat came out brighter.
        look, ratio = LOOK.replace("spp=16", "spp=32"), 1.0
        for length in (0.02, 0.025, 0.03, 0.035):
            rod = f'rod = cyl(0.1, 0.5, segs=48) | mat("coat", color=(0.98,0.98,0.98), wear=0) | fur(length={length}, lift=0.2, clump=0, jitter=0.2)\n'
            for x in (1, -1):
                p = picture(rod + f'camera((0,-0.9,0), (0,0,0), fov=22)\nworld(color=(0,0,0))\nlight("sun", dir=({x},0.3,0), power=6)\n' + look)
                side = [sum(((p[y * SIZE + x][1] / 255 + 0.055) / 1.055) ** 2.4 for y in range(SIZE) for x in half) for half in (range(SIZE // 2), range(SIZE // 2, SIZE))]
                ratio *= side[0] / side[1]
        self.assertAlmostEqual(ratio ** 0.25, 1, delta=0.07)


if __name__ == "__main__":
    unittest.main()
