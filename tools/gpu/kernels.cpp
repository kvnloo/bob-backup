// Every kernel of the GPU build, compiled for NVIDIA cards, for AMD cards and for the CPU
// (standin.cpp and standin.rs). The kernels are the shaders of the Metal build, taken as they are: include/ has the
// two headers they ask for.
#if defined(__CUDA__) || defined(__HIP__)
#pragma clang force_cuda_host_device begin
// The path loop belongs in its kernel: across a call its whole state would have to be in memory.
#define noinline always_inline
#endif

#define BOB_ENTER_FIRST  // include/metal_raytracing has it, Metal has not

namespace {  // so that nothing is kept but the entries below

#include "../metal/shaders/Shared.metal"
struct Sheet;

CALLED Mat eval_material(const device RawMat &m, float3 pw, float3 local, float3 p, thread float3 &n,
                         float3 d, float4 view, float fp, float footprint, const device ImageInfo *info,
                         const device float4 *pixels, thread const Sheet &sheet, float3 origin, constant Ground *ground);
#ifdef BOB_INLINE
struct Scene;
struct Path;
struct Hit;
struct Rng;
FN bool path_step(const thread Scene &sc, thread Path &path, thread Rng &rng);
FN bool path_shade(const thread Scene &sc, thread Path &path, thread Hit &s, thread Rng &rng);
#endif
#include "../metal/shaders/Random.metal"
#include "../metal/shaders/BSDF.metal"
#include "../metal/shaders/Materials.metal"
#include "../metal/shaders/Lights.metal"
#include "../metal/shaders/Intersect.metal"
#include "../metal/shaders/Trace.metal"
#include "../metal/shaders/Denoise.metal"
#include "../metal/shaders/Finish.metal"
#ifdef BOB_AIR
#include "fall.h"
#endif

// Motion blur: adds a moment to those before, and after the last makes the samples of the whole frame.
// The noise is that within the moments, as on the CPU: what moves is not noise. In between, `squares`
// is the sum of the variances of the moments.
FN void add_moment(Output *all, Output *pixels, uint moment, bool last, uint i) {
    Output p = pixels[i], a = {};
    if (moment) a = all[i];
    a.squares.xyz += pixel_variances(p);
    a.color.xyz += p.color.xyz, a.albedo.xyz += p.albedo.xyz, a.normal.xyz += p.normal.xyz, a.normal.w += p.normal.w;
    if (!last) {
        all[i] = a;
        return;
    }
    float hits = max(a.normal.w, 1.0f), inv = a.albedo.w = 1.0f / hits, each = 1.0f / float(moment + 1u);
    float3 c = a.color.xyz * inv, b = a.albedo.xyz * inv, n = a.normal.xyz * inv;
    a.squares.xyz = (a.squares.xyz * (each * each) * hits + float3(dot(c, c), dot(b, b), dot(n, n))) * hits;
    pixels[i] = a;
}
}
#undef noinline

// What a launch hands over, the same for every kernel. bridge.rs has it too. The camera and the world
// go along by value, because reading an argument costs next to nothing on a card.
struct Job {
    Config cfg;
    const float4 *vertices;
    const Attr *attrs;
    const float4 *edges;
    const RawMat *materials;
    const Light *lights;
    const Emitter *emitters;
    const ImageInfo *info;
    const float4 *pixels;
    primitive_acceleration_structure geometry;
    Output *outputs;
    float4 *a, *b, *c, *d;  // images, in the order of the kernel's own arguments
    void *out;              // hit counts while tracing, then the picture
    uint2 size;             // of this launch in pixels
    float4 settings;
    uint4 batch;            // first sample, samples, left, top: of the flakes how many, samples, 0, top
    uint2 knobs;
    const void *air;        // the weather, and the depths of the samples
    float *depth;
};
static_assert(sizeof(Job) == 1360 && sizeof(Config) == 1136 && sizeof(RawMat) == 304 && sizeof(Light) == 112
              && sizeof(Output) == 64 && sizeof(TreeNode) == 64);

// Work goes out in groups of 8 by 8 pixels.
#if defined(__NVPTX__)
#define LANE __nvvm_read_ptx_sreg_tid_x()
#define GROUP uint2(__nvvm_read_ptx_sreg_ctaid_x(), __nvvm_read_ptx_sreg_ctaid_y())
#define ENTRY(name) extern "C" __attribute__((global)) void name(Job j)
#elif defined(__AMDGCN__)
#define LANE __builtin_amdgcn_workitem_id_x()
#define GROUP uint2(__builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y())
#define ENTRY(name) extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(64, 64))) void name(Job j)
#elif defined(__CUDA__) || defined(__HIP__)
#define LANE 0u
#define GROUP uint2(0u)
#define ENTRY(name) extern "C" __attribute__((global)) void name(Job j)
#else
#define LANE lane_
#define GROUP group_
#define ENTRY(name) static void name(const Job &j, uint lane_, uint2 group_)
#endif

// `top` is the first row of pixels of a launch: the kernel that traces adds it by itself.
#define EACH_PIXEL(call) EACH(0u, call)
#define EACH_ROW(call) EACH(j.batch.w, call)
#define EACH(top, call)                                                       \
    {                                                                         \
        uint lane = LANE;                                                     \
        uint2 p = GROUP * 8u + uint2(lane & 7u, (lane >> 3) + top);           \
        if (p.x < j.size.x && p.y < j.size.y) call;                           \
    }
#if defined(BOB_AIR)  // the set of kernels that knows weather and strands (air.h)
#define bob_trace bob_trace_air
#define WEATHER (const Air *)j.air, j.depth,
#elif defined(BOB_FUR)  // that which knows strands (fur.h)
#define bob_trace bob_trace_fur
#define WEATHER
#else
#define WEATHER
#endif
ENTRY(bob_trace) EACH_PIXEL(trace_pixels(j.cfg, j.vertices, j.attrs, j.edges, j.materials, j.lights, j.emitters,
                                               j.info, j.pixels, j.geometry, j.outputs, j.batch, (uint *)j.out, WEATHER p))
#ifdef BOB_AIR
// a: the flakes, b: of every 8 by 8 pixels the first of c, the numbers of those flakes that lie there.
FN void light_flakes(const Job &j, uint i) {
    Scene sc = {&j.cfg, j.vertices, j.attrs, j.edges, j.materials, j.lights, j.emitters, j.info, j.pixels, j.geometry,
                (const Air *)j.air};
    if (i < j.batch.x) light_flake(sc, ((Flake *)j.a)[i], j.batch.y, j.knobs);
}
FN void add_fall(const Job &j, uint2 p) {
    const uint *first = (const uint *)j.b + (p.y / 8u) * ((j.size.x + 7u) / 8u) + p.x / 8u;
    uint i = p.y * j.size.x + p.x, n = ((const Air *)j.air)->depths;
    float4 sum = strew((const Flake *)j.a, (const uint *)j.c + first[0], first[1] - first[0], float2(p), j.depth, i, n);
    j.d[i] = j.knobs.x == 0u ? sum : j.d[i] + sum;
}
FN void put_fall(const Job &j, uint i) {
    j.a[i] = fallen(j.a[i], j.d[i] / float(j.knobs.x), j.cfg.options.w != 0u, float(j.cfg.frame.z));
}
ENTRY(bob_flakes) EACH_ROW(light_flakes(j, p.y * j.size.x + p.x))
ENTRY(bob_strew) EACH_ROW(add_fall(j, p))
ENTRY(bob_fall) EACH_ROW(put_fall(j, p.y * j.size.x + p.x))
#endif
ENTRY(bob_moment) EACH_ROW(add_moment((Output *)j.a, j.outputs, j.knobs.x, j.knobs.y, p.y * j.size.x + p.x))
ENTRY(bob_prepare) EACH_ROW(denoise_prepare(j.cfg, j.outputs, j.a, j.b, j.c, p))
ENTRY(bob_paint) EACH_ROW(denoise_paint(j.cfg, j.outputs, j.a, j.b, j.knobs.x, p))
ENTRY(bob_filter) EACH_ROW(denoise_atrous(j.cfg, j.outputs, j.a, j.b, j.c, j.knobs.x, j.knobs.y, p))
ENTRY(bob_resolve) EACH_ROW(resolve_color(j.cfg, j.settings, j.outputs, j.a, p))
ENTRY(bob_bloom_start) EACH_ROW(bloom_start(j.cfg, j.settings, j.a, j.b, p))
ENTRY(bob_bloom_pass) EACH_ROW(bloom_pass(j.cfg, j.settings, j.a, j.b, j.c, j.knobs.x, p))
ENTRY(bob_finish) EACH_ROW(finish_image(j.cfg, j.settings, j.a, (uchar4 *)j.out, p))

#if defined(__CUDA__) || defined(__HIP__)
#pragma clang force_cuda_host_device end
#endif
