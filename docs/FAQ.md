# FAQ

Short answers about Bob. The language is `bob spec` (`bob spec all` for every topic). Setup
lives in the [README](../README.md) and the [MCP notes](../tools/mcp/README.md).

## How do I install Bob and connect it to Claude, Codex, Cursor, or an MCP client?

Paste this to a coding agent with a shell (Claude Code, Codex, Cursor, or similar):

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

Or install it yourself:

```sh
# Linux or macOS
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

```powershell
# Windows
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

The installers put `bob` in `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows), save
`skills/bob/SKILL.md` as a Claude Code skill, and drop `bob-mcp.py` next to `bob`. They print
the Claude Code MCP line; they do not edit any client's config.

Claude Code:

```sh
claude mcp add -s user bob -- python3 ~/.local/bin/bob-mcp.py
```

On Windows: `claude mcp add -s user bob -- py -3 %USERPROFILE%\.local\bin\bob-mcp.py`.

Claude Desktop, Cursor, and other MCP apps use the same `mcpServers` block. Full paths are
required. Details: [tools/mcp/README.md](../tools/mcp/README.md).

Codex and other shell agents can run `bob` directly. After install, `bob spec` is the language
and `bob eval --json scene.pipe` is the check.

## Can I watch the model change while I or my agent edit the script?

Yes, on any system: `bob-live scene.pipe` opens it in 3D in a live window and updates it on every
save, with script errors shown over the last good model. `bob-live scene.pipe --lan` also prints a
link and a QR code for a phone or tablet on the same network. Agents can open it with the MCP tool
`live_preview`. Details: [tools/live/README.md](../tools/live/README.md).

## Can Bob make video and animation?

Yes. `render(frames=48, fps=24)` reruns the script for every frame with `t` (seconds), `frame`,
`frames` and `fps` set, so `| rot(0, 0, 90 * t)` spins a part and
`camera((5*sin(radians(a)), -5*cos(radians(a)), 2), (0,0,1))` can orbit.

- `--render f.png` with more than one frame writes `f_0000.png`, `f_0001.png`, …
- `--render clip.gif` writes a looping GIF
- `--render clip.y4m` writes a Y4M video (`ffmpeg -i clip.y4m clip.mp4`)

`keys()` gives values between keyframes, `follow()` moves a part or a camera along a path, and
`render(shutter=0.5)` adds motion blur. A GLB has the whole clip: the parts that move, turn or scale,
those bound to a skeleton (see the next question) and the camera. A part whose shape changes in
another way is a still in it. STL, OBJ and 3MF have frame 0. Each frame is a full render; try `--preview --frames 4` first.
`bob spec anim` is the short reference. [examples/animation.pipe](../examples/animation.pipe)
swings a pendulum while the camera circles.

## Does Bob have rigging and joints?

Yes. `skeleton("biped"|"bird"|"quadruped", size)`, or your own list of bones, `pose()` turns the
bones, `reach()` puts a foot or a hand at a point, and `part | bind(pose)` bends a one-piece body with
automatic weights. `cycle()` has ready-made motions (walk, run, idle, jump, turn, wave, attack, and
flap and glide for the bird), and `jiggle()` lets hair, ears, tails and straps swing after the body.
A GLB then has the skin and the clip. `bob spec rig` is the reference;
[bird_flight.pipe](../examples/bird_flight.pipe) and
[walk_cycle.pipe](../examples/walk_cycle.pipe) are complete examples.

## Can I use the characters in a game?

Yes. `clips("idle", "walk", "jump")` puts several named clips on one skeleton in one GLB;
[game_character.pipe](../examples/game_character.pipe) has six. The clips stay on the spot, and Bob
prints the speed in metres a second at which the feet do not slide. The model is in metres, faces +Z,
stands with its feet at the origin and rests in the pose it was modelled in. Every vertex has at most
four weights that add to 1.

- `skeleton(..., names="humanoid")` names the bones as Unity's humanoid, Godot's humanoid profile and
  VRM do; `"mixamo"` and `"unreal"` use the names of those.

  | Bob | humanoid | mixamo (after `mixamorig:`) | unreal |
  |---|---|---|---|
  | hips, spine, chest | Hips, Spine, Chest | Hips, Spine, Spine1 | pelvis, spine_01, spine_02 |
  | neck, head | Neck, Head | Neck, Head | neck_01, head |
  | shoulder_l, arm_l | LeftShoulder, LeftUpperArm | LeftShoulder, LeftArm | clavicle_l, upperarm_l |
  | forearm_l, hand_l | LeftLowerArm, LeftHand | LeftForeArm, LeftHand | lowerarm_l, hand_l |
  | thigh_l, shin_l | LeftUpperLeg, LeftLowerLeg | LeftUpLeg, LeftLeg | thigh_l, calf_l |
  | foot_l, toes_l | LeftFoot, LeftToes | LeftFoot, LeftToeBase | foot_l, ball_l |

- `root=true` adds a bone on the ground for root motion, which `cycle(..., travel=true)` moves.
- A bone marked `"socket"` moves no vertex: attach a weapon or a bag to it.
- Between every two bones is a helper bone (`NAME_half`) that keeps elbows and knees from
  collapsing. The clips move it. A clip from another program does not, so joints bend less smoothly then.
- Tested in three.js and in Godot 4.5, where a name that ends in `_loop` makes a clip repeat. Not
  tested in Unity or Unreal, which need a glTF importer.
- For a face that blinks and talks, give the script a value for each shape and save one version of the
  model for each. `tools/glb_shapes.py` joins them into one GLB with blendshapes (morph targets), and
  keeps the skeleton and the clips:

  ```
  bob eval --scene --out face.glb face.pipe
  bob eval --scene --set blink=1 --out blink.glb face.pipe
  python3 tools/glb_shapes.py face.glb out.glb blink=blink.glb
  ```

  The value may only move points, as in `scale(1, 0.4, 1.25 - 1.15*blink)`. One that changes how many
  there are, or that a cut or `remesh()` depends on, is reported and nothing is written.

For parts that you want to turn yourself in another program, `group("arm/hand", ["hand"],
pivot=(x,y,z))` names a hierarchy and puts each group's origin on a joint. A `--scene` GLB then has
parent nodes (`hero` > `spine` > `shoulder_l` > `elbow_l`).
[examples/character.pipe](../examples/character.pipe) is built that way, one part per bone.
`part | pivot((x, y, z))` puts one part's node origin on a hinge without moving it in the scene;
`pivot("origin"|"center"|"base")` sets the default for ungrouped parts.

## Can Bob make organic shapes, characters, and faces?

Yes, as polygon meshes. Useful tools:

- `spline`, `bezier`, `nurbs` and `resample` for smooth paths
- `loft` through cross-sections, `sweep` of a 2D profile along a 3D path, `tube` with a radius list
- `revolve` of an `(r, z)` outline, `sheet` for cloth or leaves
- `deform(bend|twist|taper|curve|lattice)` and `subsurf` to smooth a coarse cage
- `join` to keep overlapping pieces as one part without a boolean

Characters in the examples are built from those parts: tubes and spheres for limbs, a revolved
or lofted torso, an icosphere or assembled skull for the head, spheres for eyes.
[examples/character.pipe](../examples/character.pipe) is low-poly;
[examples/character_real.pipe](../examples/character_real.pipe) is a lofted vinyl-toy figure with
skin subsurface scattering. There is no sculpt brush, no blend-shape face rig, and no dedicated
face topology.

## Does Bob run on Windows and macOS?

Yes, each with a program of its own that needs nothing beside it. The installers fetch it and check it
against the release's SHA256SUMS.

- **Linux x86-64:** the main program, the one that is proved.
- **Windows:** `bob.exe`, for PowerShell, cmd and Git Bash. If it does not run on a machine, the installer
  puts the Linux program in WSL and `bob` calls that; `$env:BOB_WSL = '1'` asks for it.
- **macOS:** one program for Apple Silicon, which renders with [Metal](../tools/metal/README.md) or on the
  processor (`--cpu`), and one for Intel, on the processor. If neither runs, the installer compiles Bob where
  Rust and Xcode's Command Line Tools are installed, and else runs the Linux program in Docker (Docker Desktop,
  OrbStack or Colima). `BOB_NATIVE=0` asks for Docker. On Apple Silicon that uses QEMU, because Docker's default
  Rosetta emulation gives wrong bevels and hangs on cuts ([#34](https://github.com/bndrwe/bob/issues/34)).

The programs for Windows and macOS are the same sources compiled with rustc
([tools/native](../tools/native/README.md)). They are not proved, and experimental until people have used them.
GitHub's Windows machines and Macs test them for each release: a program is only put on it if it gives the same
models as the Linux program, byte for byte, and passes the other tests. A separate [CPU build with Rattle](../tools/macos/README.md) exists for Apple Silicon.

## What are the system requirements?

- One program of about 1.2 MB (1,146,937 bytes on Linux), no libraries to install and no extra data files.
- On Intel and AMD, a processor with AVX2: from about 2013 on.
- Modeling is light. On Bob's published benchmark set (4-core machine) peak memory
  was 1.91 MB on average, and 1.2 to 3.5 MB per part.
- The release renderer is a CPU path tracer. It uses every core by default (`render(threads=)`
  overrides that, up to 256). A 1280×720 still takes from a few seconds to a couple of minutes,
  depending on the scene and the machine. For Full HD, use
  `bob render --out f.png --size 1920x1080 scene.pipe`; for 4K, `--size 3840x2160` or
  `render(size=(3840,2160))` in the script. Image size is at most 8,192×4,096 pixels in all.
- The Linux release binary does not publish a minimum RAM or OS version. Modeling fits on a small
  Linux machine; a large render needs RAM for the image, the BVH and the mesh. The programs for
  macOS need macOS 13 or later.
- The MCP server needs Python 3.8 or newer (standard library only).

## How do triangle count and level of detail work?

`segs` is the tessellation of round shapes. Cylinders, cones, spheres, tori and `revolve` default
to `segs=32`; `tube` defaults to 12; `loft` to 24. Spheres and tori also take `rings=`. Higher
`segs` means more faces. Low-poly work often uses `segs=6..10` and `icosphere(r, 1)`.

`smooth(angle=35)` changes shading: edges sharper than `angle` stay creased. It does not add
triangles. `flat()` turns smoothing off. `subsurf(levels)` is the operation that densifies a
mesh; each level turns every face into one quad per corner (4 per face on a quad mesh).
`icosphere(r, subdiv)` does the same for a sphere.

`bob eval --json` reports `faces` (polygon count) for every part. `--full` adds `verts`, `tris`
and `surface_area`. The text report prints `V=` (vertices) and `F=` (faces). `bob inspect` on an
STL counts triangles, because STL stores triangles.

## Can Bob import `.blend` files? What about OBJ and STL?

`load("file.obj")` and `load("file.stl")` read those meshes. `import()` is the same call.
`yup=true` rotates a Y-up file into Bob's Z-up space.

`.blend` is not a mesh format Bob reads. `load("file.blend")` stops with
`unsupported mesh format`. The same applies to GLB, 3MF and STEP. An optional
[STEP inspector](STEP_INSPECTION.md) can list solids in a STEP file; it does not import the
file into Bob.

To bring a Blender scene into Bob, export OBJ or STL from Blender and `load()` that. To open
Bob's work in Blender, export GLB (File > Import > glTF) or use
[Bob's add-on](../tools/blender/README.md).

## Which export formats does Bob write? What is missing?

`--out file.glb`, `--out file.stl`, `--out file.obj` and `--out file.3mf`. GLB carries PBR materials, the
lights and the camera; `--scene` only makes it carry every part instead of the last. STL is for
3D printing. OBJ is the plain mesh. 3MF is for 3D printing too: it keeps each part's name and base
colour, and its size in millimetres, converted from `units()` (metres unless the script says
otherwise). Every part in it must be watertight.

`--out` writes the last part, or, when parts are bound to a skeleton, all of the bound parts, in any
format, and a warning names the parts it left out. `--scene` writes every part.

An OBJ with UVs keeps them, through cuts, joins and poses and into the GLB, and `unwrap()` makes
UVs for any part (seams at its sharp edges, pieces packed into the unit square). On any other mesh
Bob lays photo textures on from six sides, so its own renders need no UVs; `tools/glb_uv.py` adds
matching UVs to a GLB, and the Blender add-on rebuilds the shaders.

## How do I check manifold or watertight meshes and geometry quality?

Every `bob eval` already checks each part. The text line looks like:

```
- plate: F=196 WT=ok g=1 vol=2.886 bbox=[-2,-1,-0.2]..[2,1,0.2]
```

- `WT=ok` means watertight (closed). `WT=NO` means a leak.
- A leaky part adds `NM` (non-manifold edges), `B` (boundary, open edges) and `open_at`, a point on the
  first of them.
- `pieces` is there when a part is not in one piece, and `g` (genus) when it has holes through it (a mug
  handle is 1).
- Three or more numbered parts with the same checks are one line: `leaf_0..93`. It ends in
  `sizes vary` when they are not mere copies: turned, or other parts.
- `vol` and `bbox` are volume and size.

`--json` always includes `watertight`, `volume` and the bounding box. A leaky part also gets
`boundary_edges`, `non_manifold_edges` and `open_at` (a point on the first bad edge). Warnings
name likely mistakes: a cut that misses, pieces left apart, parts that almost touch, a dropped
material.

`bob inspect part.stl` (or `.obj`) runs the same checks on an existing mesh. Bob has no
wireframe viewport; the numbers above are the geometry report. `--preview --render` is the
quick picture.

## Can one part have more than one material?

A part has one material. `a | add(b)` keeps `a`'s material and warns that `b`'s was lost.
`mat(faces=)` is not supported; the material covers the whole part.

Keep differently coloured pieces as separate parts:

```
body = box(1, 1, 1) | mat("steel")
cap  = cyl(0.4, 0.2, z0=1) | mat("gold")
```

Then `--scene --out scene.glb` writes both. `join()` also keeps the first mesh's material.

## How does Bob work with Blender?

Bob models, lights, animates, path-traces and exports from a script that an agent writes. To edit
by hand, open Bob's GLB in Blender: the add-on rebuilds Bob's procedural shaders, camera, lights,
sky and ground. What Bob runs on, reads and writes is under
[Compatibility](../README.md#compatibility).
