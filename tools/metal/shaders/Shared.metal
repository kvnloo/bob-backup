// Bob Metal. All scene buffers use arrays of 16-byte vectors shared with Rust.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

constant float PI = M_PI_F;

struct RawMat {
    float4 color;       // xyz linear base, w positive alpha
    float4 secondary;   // xyz color2, w shader_scale
    float4 emission;    // xyz emissive * emission_strength, w lit
    float4 pbr;         // metallic, roughness, transmission, ior
    float4 finish;      // clearcoat, sheen, anisotropic aspect ratio, absorbing medium
    float4 pattern;     // sk, bump, snow/plank, tscale
    float4 fx;          // uses local coordinates, wear, dirt, sss
    float4 edge;        // xyz edge tint, w roughness variation
    float4 tex;         // xyz bbox centre, w half-height
    float4 sssExtinction; // xyz inverse scattering radii, w last accepted alpha draw (bitcast)
    float4 sssColor;    // w uncovered fraction (1 - alpha)
    float4 medium;      // xyz extinction, w transmissive shadow weight
    float4 grain;
    float4 thin;
    float4 detail;      // has rest positions, largest scattering radius, normal reflectance, floor cutoff
    uint4 images;       // 1-based colour, roughness, bump; w brush mode
    uint4 maps;         // clearcoat, normal map, slope mipmaps, two UNORM16 window tints
    long2 windowFaces;  // seeds for negative and positive wall normals
    float4 texLow;      // xyz centre residual, w bitcast photo axes
};

struct Mat {
    float3 base;
    float metallic, rough, transmission, ior, clearcoat, sheen, f0;
    float3 emit;
    float cc_a;
    float3 edge;
    float asp;
    float3 bt;          // brushed rough direction before projection, zero for default
    bool lam;
#ifdef BOB_FUR  // the strands of fur, in ../../gpu/fur.h
    bool strand;
#endif
#ifdef BOB_AIR  // what falls, in ../../gpu/air.h
    bool flake;
#endif
};

struct Light {
    float4 pos;       // w type 0 point, 1 spot, 2 area, 3 sun
    float4 dir;       // w area width
    float4 tangent;   // w radius
    float4 bitangent; // w sun cap (1 - cos_max)
    float4 color;     // w power
    float4 le;        // w camera
    float4 shape;     // spot squared chord, inverse falloff width, area height, softbox/window or sun PDF
};

struct World {
    float4 top;       // w strength
    float4 horizon;   // w physical
    float4 bottom;    // w fog density
    float4 sun;       // xyz sun_dir, w physical sky scale
    float4 glow;      // w glow_height
    float4 fog;       // xyz fog radiance, w fog_height
    float4 hdri;      // x rotation radians; studio sweep: y and z middle, w radius (0 = none)
    float4 room;      // xyz the way to the window of a photo's studio, 0 = no room
    float4 indirect;  // xyz short-path sky transmission, w opaque ground
    uint4 image;      // width (0 = no HDRI), height, pixel offset, PDF scale (bitcast)
};

struct Lattice { float4 cell, offset; };
struct Ground {
    float4 projection; // xy centre-ray displacement, z height delta, w forward.z or zero
    float4 phase;      // xyz periodic offsets, w nonzero for relative coordinates (subpixel bits for ripples)
    float4 rings;      // xy wood axis offset, z radius, w reduced radius
    float4 ripple[3];  // split camera steps and forward
    Lattice boards, pattern[9], wear[7], rough[5];
};

struct Config {
    float4 pos;     // w tan_half
    float4 forward; // w ortho_h (zero for perspective)
    float4 right;   // w aperture
    float4 up;      // w focus
    float4 params;  // ground z, clamp, pixel angle, emitter total
    uint4 frame;    // width, height, samples, bounces
    uint4 counts;   // ground material (0xffffffff = none), lights, emitters, triangles
    uint4 options;  // seed low, seed high, all opaque, transparent background
    World world;
    float4 posLow;  // camera position remainder, w fractional horizon row (bitcast Q0.32)
    float4 forwardLow; // forward remainder, w signed pinhole ground height or zero
    float4 origin;  // scene origin, w integer horizon row or -1
    Ground ground;
};

struct ImageInfo { uint width, height, offset; float aspect; float4 phase; };
struct Emitter { uint tri; uint cutoff; float lum; uint mat; };
// squares accumulates the squared lengths of the colour, albedo and normal. The guide w lanes hold
// the inverse hit count and hit count respectively.
struct Output { float4 color; float4 albedo; float4 normal; float4 squares; };
struct Attr { float4 n0, n1, n2, plane; }; // n0.w = bitcast material index, n1.w = bitcast edge index
struct LightSample { float3 wi; float dist; float3 radiance; float pdf; }; // radiance pre-divided by pdf

inline float max3(float3 v) { return max(max(v.x, v.y), v.z); }
inline float lum(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }
inline float3 unit(float3 v) { return v * rsqrt(max(dot(v,v), 1e-30f)); }
inline float3 unit_or_z(float3 v) { float d = dot(v, v); return d > 1e-30f ? v * rsqrt(d) : float3(0.0f, 0.0f, 1.0f); }
inline void onb(float3 n, thread float3 &t, thread float3 &b) {
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z), h = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s*h, -s*n.x);
    b = float3(h, s + n.y*n.y*a, -n.y);
}
// Directions that turn with the triangle whose sides are e1 and e2.
inline float3x3 triangle_frame(float3 e1, float3 e2) {
    float3 x = unit(e1), z = unit(cross(e1, e2));
    return float3x3(x, cross(z, x), z);
}
