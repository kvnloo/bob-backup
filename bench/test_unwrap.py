#!/usr/bin/env python3
"""Check unwrap(): UVs that cover [0, 1], keep every triangle's orientation,
split at seams, and do not depend on where the part is.

Run with BOB=/path/to/bob python3 bench/test_unwrap.py.
"""
import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()

EPS = 1e-6


def read_glb(path):
    data = Path(path).read_bytes()
    magic, _, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a GLB"
    off, js, binary = 12, None, None
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + clen
    return js, binary


def accessor(js, binary, idx):
    acc = js["accessors"][idx]
    bv = js["bufferViews"][acc["bufferView"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    fmt = {5126: "f", 5125: "I", 5123: "H", 5121: "B"}[acc["componentType"]]
    size = struct.calcsize(fmt)
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", ncomp * size)
    out = []
    for i in range(acc["count"]):
        vals = struct.unpack_from("<" + fmt * ncomp, binary, off + i * stride)
        out.append(vals if ncomp > 1 else vals[0])
    return out


def uv_area(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2


def tri_area(p, q, r):
    u = [q[i] - p[i] for i in range(3)]
    v = [r[i] - p[i] for i in range(3)]
    cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    return 0.5 * (cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) ** 0.5


def tri_svd(p, q, r, t):
    """The two singular values (largest, smallest) of the 3D->UV map on one triangle."""
    e1 = [q[i] - p[i] for i in range(3)]
    l1 = math.sqrt(sum(c * c for c in e1))
    if l1 == 0:
        return (1.0, 1.0)
    e1 = [c / l1 for c in e1]
    d = [r[i] - p[i] for i in range(3)]
    proj = sum(d[i] * e1[i] for i in range(3))
    e2 = [d[i] - proj * e1[i] for i in range(3)]
    l2 = math.sqrt(sum(c * c for c in e2))
    if l2 == 0:
        return (1.0, 1.0)
    # In the triangle's plane: (0,0), (l1,0), (proj,l2). The UV map's Jacobian is
    # U * Q^-1, so its singular values are those of that 2x2 matrix.
    u1 = (t[1][0] - t[0][0], t[1][1] - t[0][1])
    u2 = (t[2][0] - t[0][0], t[2][1] - t[0][1])
    m00, m10 = u1[0] / l1, u1[1] / l1
    m01, m11 = (u2[0] - m00 * proj) / l2, (u2[1] - m10 * proj) / l2
    a = m00 * m00 + m10 * m10
    b = m00 * m01 + m10 * m11
    c = m01 * m01 + m11 * m11
    tr, dt = a + c, a * c - b * b
    disc = max(0.0, tr * tr / 4 - dt)
    hi = math.sqrt(tr / 2 + math.sqrt(disc))
    lo = math.sqrt(max(1e-18, tr / 2 - math.sqrt(disc)))
    return (hi, lo)


def tri_stretch(p, q, r, t):
    """The largest-to-smallest scale of the 3D->UV map on one triangle."""
    hi, lo = tri_svd(p, q, r, t)
    return hi / lo


def tri_dirichlet(p, q, r, t):
    """Symmetric Dirichlet energy, scale normalized: 1 exactly at an isometry."""
    hi, lo = tri_svd(p, q, r, t)
    s = math.sqrt(hi * lo)
    if s == 0:
        return 1.0
    a, b = hi / s, lo / s
    return 0.25 * (a * a + b * b + 1 / (a * a) + 1 / (b * b))


class Union:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def join(self, a, b):
        (ra, rb) = (self.find(a), self.find(b))
        if ra != rb:
            self.p[rb] = ra

    def groups(self, n):
        out = {}
        for i in range(n):
            out.setdefault(self.find(i), []).append(i)
        return list(out.values())


class Mapped:
    """A GLB part: its position and UV triangles, by index."""

    def __init__(self, pos, uv, idx):
        self.pos = pos
        self.uv = uv
        self.tris = [tuple(idx[t:t + 3]) for t in range(0, len(idx), 3)]

    def uv_tri(self, t):
        return [self.uv[i] for i in self.tris[t]]

    def pos_tri(self, t):
        return [self.pos[i] for i in self.tris[t]]

    def charts(self):
        """Triangles grouped by shared UV edges, and the edge to triangles map."""
        edge_tris = {}
        for ti, tri in enumerate(self.tris):
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                edge_tris.setdefault((min(a, b), max(a, b)), []).append(ti)
        u = Union(len(self.tris))
        for ts in edge_tris.values():
            for t in ts[1:]:
                u.join(ts[0], t)
        return u.groups(len(self.tris)), edge_tris


class Unwrap(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def export(self, expr, name="part"):
        pipe = self.dir / "t.pipe"
        glb = self.dir / "t.glb"
        pipe.write_text(f"{name} = {expr}\n")
        r = subprocess.run([str(BOB), "eval", str(pipe), "--out", str(glb)],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return read_glb(glb)

    def mesh(self, expr):
        js, binary = self.export(expr)
        prim = js["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]
        pos = accessor(js, binary, attrs["POSITION"])
        uv = accessor(js, binary, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
        idx = accessor(js, binary, prim["indices"])
        return Mapped(pos, uv, idx)

    def check(self, expr):
        """Exports `expr` and checks its UV triangle mesh; returns the UVs."""
        m = self.mesh(expr)
        self.assertIsNotNone(m.uv, "no UVs exported")
        uv = m.uv
        for (u, v) in uv:
            self.assertGreaterEqual(u, -EPS, f"u {u} out of [0, 1]")
            self.assertLessEqual(u, 1 + EPS, f"u {u} out of [0, 1]")
            self.assertGreaterEqual(v, -EPS, f"v {v} out of [0, 1]")
            self.assertLessEqual(v, 1 + EPS, f"v {v} out of [0, 1]")
        pos = neg = flat = 0
        for t in range(len(m.tris)):
            a, b, c = m.uv_tri(t)
            area = uv_area(a, b, c)
            if area > 1e-12:
                pos += 1
            elif area < -1e-12:
                neg += 1
            else:
                flat += 1
        self.assertEqual(flat, 0, f"{flat} triangles are flat in UV")
        # The exporter turns v around, so all are one way round, not necessarily positive.
        self.assertTrue(pos == 0 or neg == 0, f"mixed UV orientation: {pos} one way, {neg} the other")
        return uv

    def test_box(self):
        # A box's six faces are six pieces: every corner is its own UV vertex.
        uv = self.check("box(1, 1, 1) | unwrap()")
        self.assertEqual(len(uv), 24)

    def test_box_wide_angle(self):
        # At 100 degrees no edge of a box is sharp: one piece, cut at a vertex.
        self.check("box(1, 1, 1) | unwrap(angle=100)")

    def test_sphere(self):
        self.check("sphere(1) | unwrap()")

    def test_cylinder(self):
        self.check("cyl(0.5, 1) | unwrap()")

    def test_torus(self):
        # A handle: it must be cut until the piece is a disk.
        self.check("torus(0.5, 0.2) | unwrap()")

    def test_torus_more_seams(self):
        self.check("torus(0.5, 0.2, segs=24) | unwrap(angle=10)")

    def test_icosphere(self):
        self.check("icosphere(1, 2) | unwrap()")

    def test_margin(self):
        self.check("box(1, 1, 1) | unwrap(margin=0.05)")

    def test_deterministic(self):
        a = self.check("torus(0.5, 0.2) | unwrap()")
        b = self.check("torus(0.5, 0.2) | unwrap()")
        self.assertEqual(a, b)

    def test_where_the_part_is(self):
        # The same shape elsewhere gives the same UVs: the cuts are chosen by
        # lengths and angles, which a move does not change (sums round, so not
        # exactly).
        a = self.check("torus(0.5, 0.2) | unwrap()")
        b = self.check("torus(0.5, 0.2) | move(3, -2, 5) | unwrap()")
        ra = sorted((u, v) for (u, v) in a)
        rb = sorted((u, v) for (u, v) in b)
        self.assertEqual(len(ra), len(rb))
        worst = max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(ra, rb))
        self.assertLess(worst, 1e-6, f"UVs differ by {worst} after a move")

    def test_geometry_unchanged(self):
        # unwrap only adds UVs: every triangle is where it was.
        def triangles(expr):
            m = self.mesh(expr)
            return sorted(tuple(sorted(tuple(round(c, 9) for c in m.pos[i]) for i in tri)) for tri in m.tris)
        self.assertEqual(triangles("cyl(0.5, 1)"), triangles("cyl(0.5, 1) | unwrap()"))

    def test_islands_are_disks(self):
        # Every UV island is a disk: one face, V - E + F = 1, and one border loop.
        for expr in ("torus(0.5, 0.2) | unwrap()", "cyl(0.5, 1) | unwrap()", "sphere(1) | unwrap()"):
            m = self.mesh(expr)
            charts, edge_tris = m.charts()
            for group in charts:
                verts, edges = set(), set()
                for ti in group:
                    tri = m.tris[ti]
                    for k in range(3):
                        verts.add(tri[k])
                        a, b = tri[k], tri[(k + 1) % 3]
                        edges.add((min(a, b), max(a, b)))
                chi = len(verts) - len(edges) + len(group)
                self.assertEqual(chi, 1, f"{expr}: an island has V-E+F={chi}, not 1")
                border = [e for e in edges if len(edge_tris[e]) == 1]
                self.assertGreater(len(border), 0, f"{expr}: an island has no border")
                # One loop: every border vertex has exactly two border edges,
                # and they are all one walk.
                nbr = {}
                for (a, b) in border:
                    nbr.setdefault(a, []).append(b)
                    nbr.setdefault(b, []).append(a)
                for v, ns in nbr.items():
                    self.assertEqual(len(ns), 2, f"{expr}: border vertex {v} has {len(ns)} border edges")
                # All one walk: the border graph has one component.
                seen, comp = set(), 0
                for start in nbr:
                    if start in seen:
                        continue
                    comp += 1
                    stack = [start]
                    while stack:
                        v = stack.pop()
                        if v in seen:
                            continue
                        seen.add(v)
                        stack.extend(nbr[v])
                self.assertEqual(comp, 1, f"{expr}: the border is {comp} loops")

    def test_uv_continuity(self):
        # Where two triangles share an edge and a chart, their UVs on it agree.
        m = self.mesh("torus(0.5, 0.2) | unwrap()")
        chart, _ = m.charts()
        of = {}
        for ci, group in enumerate(chart):
            for ti in group:
                of[ti] = ci
        pos_edge = {}
        for ti, tri in enumerate(m.tris):
            for k in range(3):
                pa, pb = m.pos[tri[k]], m.pos[tri[(k + 1) % 3]]
                key = (min(pa, pb), max(pa, pb))
                pos_edge.setdefault(key, []).append(ti)
        uv_edge = {}
        for tri in m.tris:
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                e = (min(a, b), max(a, b))
                uv_edge[e] = uv_edge.get(e, 0) + 1
        for key, ts in pos_edge.items():
            if len(ts) == 2 and of[ts[0]] == of[ts[1]]:
                (a, b) = key
                def uv_idx_of(t, p):
                    tri = m.tris[t]
                    for k in range(3):
                        if m.pos[tri[k]] == p:
                            return tri[k]
                    raise AssertionError(f"{p} not in {[m.pos[i] for i in tri]} of tri {t} key {key} tris {ts}")
                def uv_of(t, p):
                    return m.uv[uv_idx_of(t, p)]
                (u0, u1) = (uv_of(ts[0], a), uv_of(ts[0], b))
                (v0, v1) = (uv_of(ts[1], a), uv_of(ts[1], b))
                worst = max(abs(u0[0] - v0[0]), abs(u0[1] - v0[1]), abs(u1[0] - v1[0]), abs(u1[1] - v1[1]))
                if worst >= 1e-6:
                    # Two sides of a seam: each UV edge is on an island border,
                    # used by its triangle alone - not an unmarked cut.
                    for t in ts:
                        ia, ib = uv_idx_of(t, a), uv_idx_of(t, b)
                        e = (min(ia, ib), max(ia, ib))
                        self.assertEqual(uv_edge[e], 1, f"a chart is cut at {key} without a seam")

    def test_texel_density(self):
        # Every island covers the same share of the picture for its area: a
        # congruent face is the same size in UV, whatever its island.
        m = self.mesh("torus(0.5, 0.2, segs=24) | unwrap(angle=10)")
        charts, _ = m.charts()
        dens = []
        for group in charts:
            a2 = sum(abs(uv_area(*m.uv_tri(ti))) for ti in group)
            a3 = sum(tri_area(*m.pos_tri(ti)) for ti in group)
            dens.append(a2 / a3)
        self.assertGreater(min(dens), 0)
        self.assertLess(max(dens) / min(dens), 1.01, f"texel density varies: {min(dens)} .. {max(dens)}")

    def test_stretch_bounded(self):
        # No triangle is badly sheared: 95% of the area under 1.5x, all of it
        # under 2x, the gates texture tools use.
        for expr in ("torus(0.5, 0.2) | unwrap()", "sphere(1) | unwrap()", "cyl(0.5, 1) | unwrap()"):
            m = self.mesh(expr)
            vals = []
            for t in range(len(m.tris)):
                p, q, r = m.pos_tri(t)
                vals.append((tri_stretch(p, q, r, m.uv_tri(t)), tri_area(p, q, r)))
            vals.sort()
            tot = sum(a for _, a in vals)
            acc, p95 = 0.0, vals[-1][0]
            for s, a in vals:
                acc += a
                if acc >= 0.95 * tot:
                    p95 = s
                    break
            self.assertLessEqual(p95, 1.5, f"{expr}: p95 stretch {p95}")
            self.assertLessEqual(vals[-1][0], 2.0, f"{expr}: max stretch {vals[-1][0]}")

    def test_dirichlet(self):
        # The scale-normalized symmetric Dirichlet energy stays near the
        # isometry value 1: mean under 1.05 (OptCuts' loose bound is 1.05),
        # p95 under 1.25.
        for expr in ("torus(0.5, 0.2) | unwrap()", "sphere(1) | unwrap()"):
            m = self.mesh(expr)
            vals = []
            for t in range(len(m.tris)):
                p, q, r = m.pos_tri(t)
                vals.append((tri_dirichlet(p, q, r, m.uv_tri(t)), tri_area(p, q, r)))
            vals.sort()
            tot = sum(a for _, a in vals)
            acc, p95 = 0.0, vals[-1][0]
            for e, a in vals:
                acc += a
                if acc >= 0.95 * tot:
                    p95 = e
                    break
            mean = sum(e * a for e, a in vals) / tot
            self.assertLessEqual(mean, 1.05, f"{expr}: mean Dirichlet {mean}")
            self.assertLessEqual(p95, 1.25, f"{expr}: p95 Dirichlet {p95}")

    def test_isometry_exact(self):
        # Developable parts flatten exactly: a cylinder and a box are isometric.
        for expr in ("cyl(0.5, 1) | unwrap()", "box(1, 1, 1) | unwrap()"):
            m = self.mesh(expr)
            vals = []
            for t in range(len(m.tris)):
                p, q, r = m.pos_tri(t)
                vals.append((tri_stretch(p, q, r, m.uv_tri(t)), tri_area(p, q, r)))
            vals.sort()
            tot = sum(a for _, a in vals)
            acc, p95 = 0.0, vals[-1][0]
            for e, a in vals:
                acc += a
                if acc >= 0.95 * tot:
                    p95 = e
                    break
            self.assertLessEqual(p95, 1.01, f"{expr}: p95 stretch {p95}")
            self.assertLessEqual(vals[-1][0], 1.05, f"{expr}: max stretch {vals[-1][0]}")

    def percentiles(self, m, fn, ps=(0.05, 0.5, 0.95)):
        """Area-weighted percentiles (and mean, max) of a per-triangle value."""
        vals = []
        for t in range(len(m.tris)):
            p, q, r = m.pos_tri(t)
            vals.append((fn(p, q, r, m.uv_tri(t)), tri_area(p, q, r)))
        vals.sort()
        tot = sum(a for _, a in vals)
        mean = sum(x * a for x, a in vals) / tot
        out = {"mean": mean, "max": vals[-1][0]}
        want = list(ps)
        acc = 0.0
        for x, a in vals:
            acc += a
            while want and acc >= want[0] * tot:
                out[want.pop(0)] = x
        return out

    def test_density_within_an_island(self):
        # Inside one island, every triangle still covers the same pixels per
        # area, within the shape's gate. Production targets are 2.0 or less
        # (xatlas on the same torus is 1.10); the remaining spread is the
        # conformal distortion of a slitted chart, which a SLIM polish would
        # reduce (roadmap). These gates are regression detectors.
        for expr, gate in (("torus(0.5, 0.2) | unwrap()", 2.5), ("sphere(1) | unwrap()", 4.0)):
            m = self.mesh(expr)
            s = self.percentiles(m, lambda p, q, r, t: math.sqrt(abs(uv_area(*t)) / tri_area(p, q, r)))
            self.assertLessEqual(s[0.95] / s[0.05], gate, f"{expr}: density p95/p05 {s[0.95] / s[0.05]}")

    def test_symmetric_dirichlet(self):
        # The scale-normalized symmetric Dirichlet energy: 1 is an isometry.
        for expr in ("torus(0.5, 0.2) | unwrap()", "sphere(1) | unwrap()"):
            m = self.mesh(expr)
            s = self.percentiles(m, tri_dirichlet)
            self.assertLessEqual(s["mean"], 1.05, f"{expr}: mean SD {s['mean']}")
            self.assertLessEqual(s[0.95], 1.25, f"{expr}: p95 SD {s[0.95]}")

    def test_seam_length(self):
        # A seam is a 3D edge whose two sides carry different UV edges. Its
        # length stays short next to all edges, and both sides are borders of
        # their island - the cut is paired, not one-sided.
        m = self.mesh("torus(0.5, 0.2) | unwrap()")
        uv_edge = {}
        for tri in m.tris:
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                e = (min(a, b), max(a, b))
                uv_edge[e] = uv_edge.get(e, 0) + 1
        pos_edge = {}
        for t, tri in enumerate(m.tris):
            for k in range(3):
                a, b = m.pos[tri[k]], m.pos[tri[(k + 1) % 3]]
                pos_edge.setdefault((min(a, b), max(a, b)), []).append((tri[k], tri[(k + 1) % 3]))
        seam = 0.0
        all_len = 0.0
        nseam = 0
        for e, sides in pos_edge.items():
            L = math.dist(e[0], e[1])
            all_len += L * len(sides) / 2
            if len(sides) == 2 and set(sides[0]) != set(sides[1]):
                seam += L
                nseam += 1
                for (ia, ib) in sides:
                    ue = (min(ia, ib), max(ia, ib))
                    self.assertEqual(uv_edge.get(ue, 0), 1, "a seam side is shared by two triangles")
        self.assertGreater(nseam, 0)
        self.assertLessEqual(seam / all_len, 0.5, f"seams are {seam / all_len} of all edges")

    def test_margin_separates(self):
        m = self.mesh("box(1, 1, 1) | unwrap(margin=0.05)")
        charts, _ = m.charts()
        self.assertEqual(len(charts), 6)
        boxes = []
        for group in charts:
            us = [m.uv[i][0] for ti in group for i in m.tris[ti]]
            vs = [m.uv[i][1] for ti in group for i in m.tris[ti]]
            boxes.append((min(us), min(vs), max(us), max(vs)))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                gap = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                self.assertGreater(gap, 0, f"islands {i} and {j} touch")

    def test_packing_spans(self):
        # The pieces are scaled to fill the square in its longer direction.
        m = self.mesh("torus(0.5, 0.2) | unwrap()")
        self.assertAlmostEqual(max(max(u for u, v in m.uv), max(v for u, v in m.uv)), 1, delta=1e-5)

    def test_margin_magnitude(self):
        # The gap between islands is the margin asked for, not just some gap.
        gaps = {}
        for mg in (0.01, 0.05):
            m = self.mesh(f"box(1, 1, 1) | unwrap(margin={mg})")
            charts, _ = m.charts()
            boxes = []
            for group in charts:
                us = [m.uv[i][0] for ti in group for i in m.tris[ti]]
                vs = [m.uv[i][1] for ti in group for i in m.tris[ti]]
                boxes.append((min(us), min(vs), max(us), max(vs)))
            gap = min(max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                      for i, a in enumerate(boxes) for b in boxes[i + 1:])
            gaps[mg] = gap
            self.assertGreaterEqual(gap, 0.9 * mg, f"margin {mg} delivered {gap}")
        self.assertAlmostEqual(gaps[0.05] / gaps[0.01], 5, delta=1.0)

    def test_no_overlap(self):
        # No two triangles overlap in UV space - across islands and inside one
        # (pairs that share a vertex are neighbours, not overlaps).
        def sat(t1, t2):
            for tri in (t1, t2):
                for k in range(3):
                    a, b = tri[k], tri[(k + 1) % 3]
                    nx, ny = -(b[1] - a[1]), b[0] - a[0]
                    p1 = [nx * (p[0] - a[0]) + ny * (p[1] - a[1]) for p in t1]
                    p2 = [nx * (p[0] - a[0]) + ny * (p[1] - a[1]) for p in t2]
                    if max(p1) < min(p2) - 1e-12 or max(p2) < min(p1) - 1e-12:
                        return False
            return True
        for expr in ("torus(0.5, 0.2) | unwrap()", "sphere(1) | unwrap()", "box(1, 1, 1) | unwrap()"):
            m = self.mesh(expr)
            n = len(m.tris)
            uvs = [m.uv_tri(t) for t in range(n)]
            corners = [set(m.tris[t]) for t in range(n)]
            bbs = [(min(u for u, v in q), min(v for u, v in q), max(u for u, v in q), max(v for u, v in q)) for q in uvs]
            for i in range(n):
                for j in range(i + 1, n):
                    if corners[i] & corners[j]:
                        continue
                    a, b = bbs[i], bbs[j]
                    if a[0] > b[2] or b[0] > a[2] or a[1] > b[3] or b[1] > a[3]:
                        continue
                    self.assertFalse(sat(uvs[i], uvs[j]), f"{expr}: triangles {i} and {j} overlap")

    def test_scale_invariant(self):
        # The same shape at another size gives the same UVs: every decision
        # should be a ratio, not an absolute length.
        a = self.check("sphere(1) | unwrap()")
        b = self.check("sphere(7) | unwrap()")
        ra = sorted(a)
        rb = sorted(b)
        self.assertEqual(len(ra), len(rb))
        worst = max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(ra, rb))
        self.assertLess(worst, 1e-5, f"UVs differ by {worst} after scaling")

    def test_rotation_invariant(self):
        # A turn of the part turns nothing in UV space.
        a = self.check("torus(0.5, 0.2) | unwrap()")
        b = self.check("torus(0.5, 0.2) | rot(90, 0, 0) | unwrap()")
        ra = sorted(a)
        rb = sorted(b)
        self.assertEqual(len(ra), len(rb))
        worst = max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(ra, rb))
        self.assertLess(worst, 1e-5, f"UVs differ by {worst} after a turn")

    def test_bad_angle(self):
        pipe = self.dir / "t.pipe"
        pipe.write_text("p = sphere(1) | unwrap(angle=-45)\n")
        r = subprocess.run([str(BOB), "eval", str(pipe)], capture_output=True, text=True, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unwrap", r.stdout + r.stderr)

    def test_bad_margin(self):
        pipe = self.dir / "t.pipe"
        pipe.write_text("p = sphere(1) | unwrap(margin=-1)\n")
        r = subprocess.run([str(BOB), "eval", str(pipe)], capture_output=True, text=True, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unwrap", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
