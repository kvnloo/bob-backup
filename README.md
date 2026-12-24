<h1>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
<img src="docs/logo.svg" alt="Bob" width="230">
</picture>
</h1>

**A 3D modeling, lighting and rendering engine for AI agents.** One 1.15 MB file, no dependencies.

> **Bob is built for AI agents.** You tell your agent what you want; it writes a short Bob script,
> reads the checks Bob sends back, fixes its own mistakes and hands you the model, picture or video.
> To edit by hand, open Bob's files in Blender or any 3D tool.

**[Download the latest release](https://github.com/bndrwe/bob/releases/latest)** or [install in one
line](#how-to-use-it). If you want to support future work on Bob,
[buy me a coffee](https://buymeacoffee.com/bndrw88). Setup and capability questions: [FAQ](docs/FAQ.md).

- **Small:** one static binary of 1,146,937 bytes, no dependencies.
- **Fast:** on Bob's 31-part benchmark set, up to 409x faster than Blender (218x on average) and
  up to 3.1x faster than Sculta (2.0x on average) ([numbers and limits](#benchmarks)). Many cuts
  on one big part stay fast: a 384x192 sphere with 268 overlapping crater cuts builds in about 2 s,
  every part watertight.
- **Photoreal:** a CPU path tracer with HDRI and physical skies, real metals, glass, subsurface
  scattering, photo textures, depth of field and lens effects. One line, `photo()`, puts the subject
  in a room with window light and a camera lens.
- **Fur, weather and buildings:** `fur()` grows hair, grass or plush on any part, `snow()`, `rain()`,
  `fog()` and `wind()` fill the air, and
  `mat("windows")` puts lit rooms behind the glass of a whole street of houses.
- **Moving characters:** skeletons, walk cycles, hair and straps that swing, and GLB files with
  named clips for game engines.
- **Made for agents:** the core language fits on one screen (`bob spec`, about 1,000 tokens), and
  every part comes back with compact checks an agent can read (closed solid, holes, volume, size,
  parts that almost touch), so it can see and fix its own mistakes. Errors give the line, the
  column and the fix, and `--preview` checks a scene without a full render. Batch runs build many models or variants in one call; through MCP, 20 variants of one
  part cost about 70% fewer tokens per model than 20 separate calls. Works from the shell or as an
  [MCP server](tools/mcp/README.md).

![Bob against Sculta and Blender](bench/results/figures/summary.png)

## How to use it

You don't need to learn Bob. Your agent does.

**1. Install it.** Paste this to your coding agent (Claude Code, Codex, Cursor, or any agent with a
shell):

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

It runs on Linux and in cloud agents, on Windows and on macOS, as one small program each. Using Claude Desktop, Cursor
or another MCP app? The installer also sets up Bob's [MCP server](tools/mcp/README.md) and prints
the line to add.

**2. Ask for what you want, in plain words.**

> A white ceramic coffee mug on a walnut table, soft morning light from a window. Render it at
> 1080p and give me a GLB I can open in Blender.

> A wall bracket for a 25 mm pipe with two screw holes, as an STL I can 3D print.

> A 5 second camera orbit around a brass desk lamp, as a looping GIF.

**3. Your agent builds it with Bob.** It writes a few lines of Bob script and runs it. Bob builds
each part, usually in milliseconds, and reports back on each one: is it a closed solid, how many pieces,
how many holes, its volume and size, and whether two parts almost touch without being joined.
That last one catches mistakes a person would only notice in the picture:

```
warning: parts "mug" and "handle" almost touch (gap 0.0055); join them with add() or move one
- mug: F=98 WT=ok vol=0.167 bbox=[-0.4,-0.4,0]..[0.4,0.4,1]
- handle: F=290 WT=ok vol=0.005 bbox=[0.41,-0.05,0.2]..[0.64,0.05,0.8]
```

The agent reads that, attaches the handle, and runs it again:

```
- mug: F=400 WT=ok g=1 vol=0.172 bbox=[-0.4,-0.4,0]..[0.62,0.4,1]
```

One solid part with one hole through it (`g=1`, the handle loop). Then Bob renders the scene.

**4. Get your files.** Pictures as PNG, animations as GIF or video, and models as GLB, STL, OBJ
or 3MF for Blender, a 3D printer, a game engine or a web page.

**See it live.** `bob-live scene.pipe` opens the scene in a live window on Windows, Linux and macOS
and updates it on every save;
`--lan` shows it on your phone too ([live preview](tools/live/README.md)).

**5. Change it by asking.** "Make the mug blue and the handle thicker." The agent edits the script
and Bob rebuilds it, usually in well under a second. To edit by hand, open the GLB in Blender; Bob's add-on
brings in its materials, camera and lights ([details](#using-bobs-files-in-other-tools)).

<details>
<summary><b>Install it yourself</b></summary>

On Linux or macOS:

```sh
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

Each system gets one small program of its own that needs nothing beside it, checked against the release's
SHA256SUMS: 64-bit Linux, Windows (`bob.exe`) and macOS, with [Metal](tools/metal/README.md) on Apple
Silicon. The Linux file is the one that is proved. The others are [the same sources](tools/native/README.md)
compiled with rustc, and experimental until people have used them. GitHub's machines build and test them for each
release, and only a program that gives the same models as the Linux file, byte for byte, is put on it. Where
there is none that runs, the installers go back to the Linux file, in WSL on Windows and in Docker on a Mac. They
also save `skills/bob/SKILL.md` as a Claude Code skill; for other agents, put it wherever the agent reads its
instructions.

To render on a graphics card, add `bob-gpu` (experimental). It is a program of its own next to `bob`
and needs only the card's driver, or on Linux with an AMD card ROCm's HIP library. For Linux
([Windows](tools/gpu/README.md)):

```sh
curl -fL --create-dirs -o ~/.local/bin/bob-gpu https://github.com/bndrwe/bob/releases/download/v1.2.1/bob-gpu-linux-x86_64
chmod +x ~/.local/bin/bob-gpu
bob-gpu devices                             # the cards that it can use
bob-gpu render --out house.png house.pipe
```

It is checked on an NVIDIA A10 with Linux. On AMD, on Windows and in WSL it has not run on a card yet:
`bob-gpu check` [tries yours](tools/gpu/README.md#try-your-card) and writes one file to send.

To download the binary by hand, take it from the
[latest release](https://github.com/bndrwe/bob/releases/latest). Each new binary on `main` is
kept in [`dist/`](dist) and published as a release automatically.

```sh
curl -LO https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64
curl -LO https://github.com/bndrwe/bob/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS && chmod +x bob-linux-x86_64
```

</details>

<details>
<summary><b>Write a script yourself</b></summary>

`plate.pipe`:

```
plate = box(4.0, 2.0, 0.4)
  | bevel(vertical, 0.3, segs=6)
  | cut(cyl(0.5, 0.6, segs=64))
  | cut(cyl(0.25, 0.6, segs=48), at=[(1.4,0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(-1.4,-0.5,0)])
  | mat("steel", metallic=1, roughness=0.3)
light("area", at=(-3,-4,5), look=(0,0,0), power=900, size=3)
camera((4.2,-5.0,3.4), (0,0,0), fov=34)
render(size=(1280,720), spp=64)
```

```sh
bob eval --json --out plate.glb --render plate.png plate.pipe
bob spec        # the language; bob spec all for every topic
```

`panel = box(1) | inset(top, 0.1, depth=-0.2)` recesses the top face with a 0.1-wide border.
Each selected face gets its own border. Positive depth raises the inner face, and
omitting depth leaves it flush. Select by normal with `top`, `bottom`, `left`, `right`,
`front`, `back` or `sides`, or use `all`.

More scenes are in [examples/](examples).

</details>

## What it does

- **Modeling:** boxes, cylinders, cones, spheres, tori, revolve, extrude, tubes, terrain,
  involute spur gears and screw threads, with sweeps along 3D paths, lofts through cross-sections,
  thickened sheets and spline and Bezier curves (with `resample` for even spacing) for organic parts, bend, twist, taper, curve and
  lattice deforms, instanced copies and 3D text. `join()` merges meshes without a boolean (fast for
  trees and foliage), and `group("arm/hand", [...], pivot=(x,y,z))` names a hierarchy with joint
  origins, so a character's arm turns at the shoulder in Blender or three.js. OBJ and STL meshes load with `load()`. Union,
  cut and intersect with exact local booleans and a BSP
  fallback; a cut that touches a few faces of a large part redoes only those faces, and
  `cut([parts])` or `cut(part, at=[points])` subtracts overlapping tools correctly. Bevel, shell, solidify, subdivision surface, mirror, array and radial copies.
- **Checks:** every part reports watertightness, non-manifold and boundary edges, shell count,
  genus, volume and bounding box, and where a leak or a stray piece is, so an agent can see
  its own mistakes and fix them. `--full` adds vertex and triangle counts and surface area.
- **Materials:** colours are sRGB, as in CSS: `(0.8, 0.1, 0.1)` or `"#cc2222"`. A Principled-style BSDF (metal, roughness, glass, clearcoat, sheen, emission) with
  energy-conserving rough metals, measured metal edge tints, brushed metal (straight, spun or
  sunburst), uneven gloss for smudges and prints (`rough_var=`) and subsurface scattering for
  porcelain, marble and wax. Water and rough glass conserve energy, let sunlight reach the floor
  beneath them and show ripples. Procedural shaders
  (wood and floor planks, marble, brick, noise, voronoi, water ripples, wear and dirt, and more)
  and photo textures, HDR or PNG: colour, roughness, normal and bump maps on a loaded OBJ by its own
  UVs, through cuts, joins and poses and into the GLB, or boxed onto any mesh with none
  (and `unwrap()` makes real UVs for any part; `tools/totex.py` converts photos).
- **Fur and grass:** `part | fur(length=, density=, curl=)` grows strands when the picture is made: coats, grass,
  carpet or plush. They follow poses and bend in the `wind()`. GLB, STL and OBJ files leave the strands out.
- **Weather:** `snow()`, `rain()` (it wets what faces up, with puddles) and `fog()` in real sizes and speeds,
  lit by the lamps and the sun of the scene, with halos and beams. Fur and weather render on the CPU.
- **Buildings:** `mat("windows")` puts rooms and lamps behind the glass, and `grime=` ages brick and concrete.
  [buildings.pipe](examples/buildings.pipe) has a `building()` function to copy, which makes a whole house as separate parts.
- **Photo look:** `photo()` sets a room with a window, a lens focused on the subject and film tone.
  Wood grain follows each piece, copies differ a little, and edges are slightly rounded
  ([breakfast_photo.pipe](examples/breakfast_photo.pipe)); `round=0`, `wear=0` and `vary=0` turn these off.
- **Light and rendering:** point, spot, round or rectangular area and sun lights, rows of lights
  from one call (`light(at=[...])`), HDRI and physical skies. A path tracer
  with a BVH and denoiser on every core, depth of field, bloom, lens effects and AgX or ACES tone
  mapping. `--size 1920x1080` or `render(size=(3840,2160))`
  sets the image size, up to 8192x4096 pixels in all.
  `render(transparent=true)` writes an RGBA PNG for compositing: no ground or sky
  backdrop, while the sky still lights the model. There are experimental GPU builds: [bob-gpu](tools/gpu/README.md), a
  separate download for NVIDIA and AMD cards on Linux and Windows (not yet run on an AMD card or on Windows with a card), [Metal](tools/metal/README.md) for Apple Silicon and
  [CUDA/OptiX](tools/optix/README.md) for NVIDIA cards on Windows.
- **Animation:** anything can move, with keyframes, paths and motion blur; Bob writes PNG frames, a
  looping GIF, a Y4M video or an animated GLB
  ([below](#animation)).
- **Characters:** skeletons for a person, a bird, a four-legged animal or your own, poses, feet that
  stay planted, automatic skinning, ready-made motions (walk, run, idle, jump, wave, flap) and
  hair, ears and straps that swing. The GLB has the skin and one or more named clips (`bob spec rig`,
  [walk_cycle.pipe](examples/walk_cycle.pipe), [game_character.pipe](examples/game_character.pipe)).
- **Export:** compact GLB with PBR materials, lights and camera (corners that share a position and
  normal share one vertex, 16-bit indices when the mesh fits, and photo-texture paths in the
  material extras), plus STL and OBJ. A scene with only a camera and lights still exports a valid GLB.

The language follows Sculta-Pipe (Sculta was formerly Forma), and Sculta scripts that use only
operations and options Bob has run unchanged, colours included.
`--strict` is the default; as in Sculta, `--no-strict` builds a self-crossing extrude2d or
revolve outline, with a warning, instead of rejecting it.

## Animation

Anything can move: `render(frames=48, fps=24)` reruns the script for every frame with `t`
(seconds) and `frame` set, so `| rot(0, 0, 90 * t)` spins a part. `--render clip.gif` writes a
looping GIF, `clip.y4m` a video (`ffmpeg -i clip.y4m clip.mp4`) and `f.png` numbered frames
(`bob spec anim`).

## Using Bob's files in other tools

- **Blender, three.js, Unity, Unreal, Godot:** use GLB. It carries meshes, PBR materials, lights
  and the camera. In Blender: File > Import > glTF. The GLB has UVs only where a part had them (an
  OBJ's own, or made by `unwrap()`; Bob otherwise boxes textures on in world space); for an engine
  that needs them, `python3 tools/glb_uv.py in.glb out.glb` adds box-projected ones.
  `python3 tools/glb_shapes.py` makes blendshapes (morph targets), such as a blink or a smile, from
  versions of one model ([how](docs/FAQ.md)).
- **3D printing and slicers:** use 3MF or STL. `bob eval --scene --out model.3mf part.pipe` keeps each
  part's name and colour and writes millimetres, so set `units("mm")` (the default is metres). Every
  part must be watertight. It holds no printer settings or bed layout. `bob inspect --json part.stl`
  reports an STL's bounds, volume and watertightness (OBJ works too).
- **Everything else:** OBJ.

For a small, reproducible STL-to-slicer check, see the [3D printing handoff](docs/3d-printing.md).

`--out` saves only the last part of a script, since earlier parts are usually build steps. Parts bound
to a skeleton are all saved together. Add `--scene` to save every part:

```sh
bob eval --scene --out scene.glb scene.pipe
```

Many models in one call: list several scripts and an existing output folder, and add `--variant` (or
`--set`) to change a script's top-level values without editing it. Each run prints one JSON line,
and one failure does not stop the rest. Through MCP, one `eval` call takes the same list.

```sh
bob eval --out-dir out --variant w=0.8 --variant 'w=1.6;top="steel"' table.pipe chair.pipe
```

In a scene GLB, copies from one `inst` call share a mesh and material. Each copy keeps its own
node name and transform. Bob bakes a stretched copy separately when the stretch could change
crease angles or how a non-planar quad splits into triangles.

Procedural shaders (wood, marble, windows and so on) are computed inside Bob, so other tools get
their base colour, with the shader's settings stored in the material's `extras`. Photo maps
(`texture=`, `rough_tex=`, `bump_tex=`) are stored there too, by the path the script gave. For Blender,
the add-on `tools/blender/bob_import.py` rebuilds those shaders and photo maps as editable node
materials, including materials set through helpers like `def oak(m) = mat(m, ...)`, can bake them
to image maps, and sets up Bob's camera, lights, sky and ground. Install it with Edit > Preferences > Add-ons >
Install, then use File > Import > Bob scene on a `--scene` GLB or a `.pipe`.
You can also [save a packed `.blend` file in the background](tools/blender/README.md#save-an-editable-file)
and set each part's origin to its centre or base.

## Benchmarks

32 test parts in `bench/tasks`, 5 runs each on a shared 4-core machine. Each figure is a geometric
mean over 31 parts; the chess pawn is left out because Blender's script for it uses no boolean, so
it is not the same job. Every engine starts, builds the part and saves a GLB.

| | Bob | Sculta 0.4.8-dev | Blender 4.0.2 |
|---|---|---|---|
| Whole run (start, build, save GLB) | 3.16 ms | 6.28 ms (2.0x slower) | 688 ms (218x slower) |
| Modeling step only | 1.03 ms | 2.60 ms (2.5x slower) | 31.4 ms (30x slower) |
| Peak memory | 1.83 MB | 6.18 MB (3.4x more) | 219 MB (120x more) |
| Cold start | 0.94 ms | 1.81 ms | 452 ms |
| Program size | 1.15 MB | 4.06 MB | 149 MB, plus 467 MB of libraries |
| Script size (words and symbols) | 70 | 70 (same script) | 719 with the bpy helpers it needs |
| Closed solids | 32 of 32 | 32 of 32 | 32 of 32 |

Bob is faster than Sculta on all 31 parts (1.4x to 3.1x) and faster than Blender on every part's
whole run (79x to 409x). The machine is shared, so single-part ratios carry some noise. These are
Bob's own test parts, small and quick to build, so Blender's startup time dominates its numbers.

On a 400-point outline Bob bevels in about 0.02 s, a plate with four 64-sided holes and
`bevel(all)` builds in about 0.05 s with exact rims, and a 384x192 sphere with 268 overlapping
crater cuts builds in about 2 s, every part watertight. Full method and per-part tables: [bench/results/BLENDER.md](bench/results/BLENDER.md).
Charts: [bench/results/figures/benchmarks.pdf](bench/results/figures/benchmarks.pdf).

To run them: `python3 bench/compare.py` checks and times every part against Sculta,
`python3 bench/blender_bench.py` adds Blender, and `bench/tests.sh` runs the regression suite.
Prerequisites are in [bench/README.md](bench/README.md).

## Compatibility

- **Runs on:** 64-bit Linux, Windows and macOS 13 or later, on Intel and AMD processors from about 2013 on
  (AVX2) and on Apple Silicon. The programs for Windows and macOS are built and tested on GitHub's machines and
  experimental until people have used them ([details](tools/native/README.md)).
- **Renders on:** the CPU, on every core. Experimental GPU builds: [NVIDIA and AMD on Linux and Windows](tools/gpu/README.md)
  (a separate download, `bob-gpu`),
  [Metal on Apple Silicon](tools/metal/README.md) and [CUDA/OptiX on Windows with an NVIDIA card](tools/optix/README.md).
- **Imports:** OBJ and STL, with `load("file.obj")` (`yup=true` turns Y-up files).
- **Exports:** GLB, OBJ, STL and 3MF.
- **Sculta scripts:** scripts that use only operations and options Bob has run unchanged. An
  unknown option is an error that names it, never a silent change.
- **Materials:** one per part. `a | add(b)` keeps `a`'s and warns; keep differently coloured
  pieces as separate parts.

## Building

Bob is written in [Rattle](https://github.com/anthropics/rattle), Anthropic's verified systems
language. Every source file is `.rt`.

- `src/*.rt`: the modeller, booleans, exporters and path tracer. Only `cli.rt` does IO; every other
  module is confined. `bazel build //:bob_proved` proves every operator, index, cast and float
  operation safe. Where a bound depends on the input, `src/at.rt` and `src/conv.rt` check it at
  run time and panic, as Rust would.
- `kernel/`: Rattle with proved contracts for the closed-solid check and the GLB container. See
  [kernel/README.md](kernel/README.md).

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_with_symbols            # with function names, for profilers
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

## License

MIT. See [LICENSE](LICENSE).
