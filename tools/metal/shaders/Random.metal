// The same Owen-scrambled Sobol pairs as Bob (math.rs). The fallback PCG
// stream restarts per sample, independent of previous path lengths.
inline uint hash32(uint x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

inline uint scramble(uint v, uint seed) {
    v += seed;
    v ^= v * 0x6c50b47cu;
    v ^= v * 0xb82f1e52u;
    v ^= v * 0xc7afe638u;
    return v ^ (v * 0x8d22f6e6u);
}

inline uint cutoff(const device Emitter &e) { return e.cutoff; }
inline uint cutoff(const device float4 &pixel) { return as_type<uint>(pixel.w); }

// First inclusive cutoff covering the draw, for both mesh lights and HDR pixels.
template<typename T>
inline uint sample_cdf(const device T *items, uint count, uint draw) {
    uint lo = 0, hi = count - 1;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1);
        if (cutoff(items[mid]) < draw) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

inline float uniform01(uint bits) {
    return min(float(bits) * 0x1p-32f, 0x1.fffffep-1f);
}

constant uint SOBOL_DIMS = 24u;

struct Rng {
    ulong state, inc, initial;
    uint key, idx, dim, next;

    void init(uint2 raw, uint pixel) {
        ulong seed = ((ulong(raw.y) << 32) | raw.x) * 0x9E3779B97F4A7C15ul ^ pixel;
        inc = 2ul * (pixel + 1u) + 1ul;
        key = uint(seed ^ (seed >> 32));
        initial = (inc + seed) * 6364136223846793005ul + inc;
        next = 0u;
    }
    void start(uint sampleIndex) {
        state = initial + ulong(sampleIndex) * 0x9E3779B97F4A7C15ul;
        idx = reverse_bits(sampleIndex);
        dim = 0u;
    }
    uint draw() {
        uint u;
        if (dim < SOBOL_DIMS) {
            uint d = dim++;
            if (d & 1u) {
                u = next;
            } else {
                uint ps = hash32(key ^ hash32(d));
                uint z = reverse_bits(scramble(idx, ps));
                uint y = z;
                y ^= (y >> 1) & 0x55555555u;
                y ^= (y >> 2) & 0x33333333u;
                y ^= (y >> 4) & 0x0f0f0f0fu;
                y ^= (y >> 8) & 0x00ff00ffu;
                y ^= y >> 16;
                next = reverse_bits(scramble(y, hash32(ps ^ 0x5bd1e995u)));
                u = reverse_bits(scramble(z, hash32(ps)));
            }
        } else {
            ulong old = state;
            state = old * 6364136223846793005ul + inc;
            uint x = uint(((old >> 18) ^ old) >> 27);
            uint r = uint(old >> 59);
            u = (x >> r) | (x << ((32u - r) & 31u));
        }
        return u;
    }
    float f() {
        return uniform01(draw());
    }
    float2 pair(bool discard = false) {
        // Only a whole Sobol pair can be skipped without updating next or PCG.
        if (discard && dim < SOBOL_DIMS && !(dim & 1u)) {
            dim += 2;
            return 0.0f;
        }
        float x = f();
        return float2(x, f());
    }
};
