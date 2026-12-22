// The C ABI is synchronous. Metal owns copies of the input slices; no Rust
// allocation can be retained once bob_render returns, even on a GPU error.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct { const void *bytes; size_t length; } Blob;
typedef struct { double build_ms, trace_ms, finish_ms; char name[128]; } Timings;
typedef struct { char *bytes; size_t size; } Error;

static int fail(Error err, NSString *message) {
    if (err.bytes && err.size) snprintf(err.bytes, err.size, "%s", message.UTF8String);
    return 1;
}

static id<MTLDevice> selectDevice(Error err) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !device.supportsRaytracing) {
        fail(err, @"Metal ray tracing unavailable on the default device. Use the CPU renderer.");
        return nil;
    }
    return device;
}

int bob_device(char *name, size_t capacity) {
    @autoreleasepool {
        if (!name || !capacity) return 1;
        id<MTLDevice> device = selectDevice((Error){name, capacity});
        if (!device) return 1;
        snprintf(name, capacity, "%s", device.name.UTF8String);
        return 0;
    }
}

enum { Trace, Prepare, Paint, Filter, Resolve, BloomStart, BloomPass, Finish, PipelineCount };

@interface BobPipelines : NSObject {
@public
    NSString *source;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernels[PipelineCount];
    id<MTLBuffer> empty;
    id<MTLBuffer> vertices;
    id<MTLAccelerationStructure> geometry;
}
@end
@implementation BobPipelines
@end

// Keep the device, command queue and pipeline states alive across frames.
static BobPipelines *pipelines(const char *shader, Error err) {
    static BobPipelines *cached;
    NSString *text = [NSString stringWithUTF8String:shader];
    if (!text) {
        fail(err, @"Invalid UTF-8 in Metal source");
        return nil;
    }
    @synchronized (BobPipelines.class) {
        if (cached && [cached->source isEqualToString:text]) return cached;
        id<MTLDevice> device = selectDevice(err);
        if (!device) return nil;
        BobPipelines *p = [BobPipelines new];
        p->source = text;
        p->queue = [device newCommandQueue];
        if (!p->queue) {
            fail(err, @"Cannot create the Metal command queue");
            return nil;
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else
#endif
        {
            options.fastMathEnabled = NO;
        }
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:text options:options error:&e];
        if (!lib) {
            fail(err, [NSString stringWithFormat:@"Metal compile error: %@", e.localizedDescription]);
            return nil;
        }
        NSString *names[] = { @"trace_pixels", @"denoise_prepare", @"denoise_paint", @"denoise_atrous",
                             @"resolve_color", @"bloom_start", @"bloom_pass", @"finish_image" };
        for (int i = 0; i < PipelineCount; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (fn) p->kernels[i] = [device newComputePipelineStateWithFunction:fn error:&e];
            if (!p->kernels[i]) {
                fail(err, [NSString stringWithFormat:@"Metal kernel %@: %@", names[i],
                            fn ? e.localizedDescription : @"function missing"]);
                return nil;
            }
        }
        // Empty inputs share a read-only placeholder large enough for a RawMat
        // and usable as a zero-area triangle in an empty scene.
        static const uint8_t zeros[19 * 16] = {};
        p->empty = [device newBufferWithBytes:zeros length:sizeof(zeros) options:MTLResourceStorageModeShared];
        cached = p;
        return cached;
    }
}

static int complete(id<MTLCommandBuffer> cmd, Error err) {
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        return fail(err, [NSString stringWithFormat:@"Metal %@: %@", cmd.label, cmd.error.localizedDescription]);
    return 0;
}

static id<MTLAccelerationStructure> buildScene(id<MTLCommandBuffer> cmd, id<MTLBuffer> vertices,
                                                NSUInteger triangles, Error err) {
    @autoreleasepool {
        MTLAccelerationStructureTriangleGeometryDescriptor *geometry =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geometry.vertexBuffer = vertices;
        geometry.vertexStride = 16;
        geometry.vertexFormat = MTLAttributeFormatFloat3;
        geometry.triangleCount = MAX(triangles, 1u);
        geometry.opaque = YES; // Glass and cutouts are handled by the path tracer.
        MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = @[geometry];
        id<MTLDevice> device = cmd.device;
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
        id<MTLAccelerationStructure> scene = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 16u)
                                                    options:MTLResourceStorageModePrivate];
        if (!scene || !scratch) {
            fail(err, @"Cannot allocate the Metal ray tracing acceleration structure");
            return nil;
        }
        cmd.label = @"build acceleration structure";
        id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
        if (!enc) {
            fail(err, @"Cannot create the Metal acceleration structure encoder");
            return nil;
        }
        [enc buildAccelerationStructure:scene descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [enc endEncoding];
        [cmd commit];
        return scene;
    }
}

enum { Window = 3 };

typedef struct {
    id<MTLBuffer> input[9];
    id<MTLAccelerationStructure> scene;
    id<MTLBuffer> pixels;
    id<MTLBuffer> out; // Between trace batches the RGBA buffer holds one hit count per pixel.
    uint32_t width, height, samples, bounces;
    id<MTLCommandBuffer> pending[Window];
    size_t submitted;
    double traceStart;
} Frame;

static int trace(BobPipelines *p, Frame *f, Error err) {
    // Limit both samples and pixel area per submission for the GPU watchdog.
    // The first sample batch overwrites every pixel; subsequent batches add.
    const uint32_t budget = MAX(4096u, (2u << 20) * 6 / MAX(6u, f->bounces));
    const uint32_t batch = MIN(64u, MAX(1u, budget / (f->width * f->height)));
    const uint32_t tileW = MIN(f->width, 4096u);
    const uint32_t tileH = MIN(f->height, budget / (batch * tileW));
    const MTLSize group = MTLSizeMake(8, 8, 1);
    for (uint32_t s = 0; s < f->samples; s += batch) {
        for (uint32_t y = 0; y < f->height; y += tileH) {
            for (uint32_t x = 0; x < f->width; x += tileW) {
                @autoreleasepool {
                    size_t slot = f->submitted % Window;
                    if (f->pending[slot]) {
                        if (complete(f->pending[slot], err)) return 1;
                        if (!f->traceStart) f->traceStart = f->pending[slot].GPUStartTime;
                    }
                    id<MTLCommandBuffer> cmd = [p->queue commandBuffer];
                    cmd.label = @"path tracing";
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    if (!enc) return fail(err, @"Cannot create the Metal tracing encoder");
                    [enc setComputePipelineState:p->kernels[Trace]];
                    for (int i = 0; i < 9; ++i) [enc setBuffer:f->input[i] offset:0 atIndex:i];
                    [enc setAccelerationStructure:f->scene atBufferIndex:9];
                    [enc setBuffer:f->pixels offset:0 atIndex:10];
                    uint32_t job[] = { s, MIN(batch, f->samples - s), x, y };
                    [enc setBytes:job length:sizeof(job) atIndex:11];
                    [enc setBuffer:f->out offset:0 atIndex:12];
                    MTLSize grid = MTLSizeMake(MIN(tileW, f->width - x), MIN(tileH, f->height - y), 1);
                    [enc dispatchThreads:grid threadsPerThreadgroup:group];
                    [enc endEncoding];
                    [cmd commit];
                    f->pending[slot] = cmd;
                    ++f->submitted;
                }
            }
        }
    }
    return 0;
}

static int finish(BobPipelines *p, const Frame *f, const float *settings, BOOL denoise,
                  uint8_t *rgba, Timings *timings, Error err) {
    NSUInteger count = (NSUInteger)f->width * f->height;
    id<MTLDevice> device = p->queue.device;
    BOOL bloom = settings[2] > 0;
    id<MTLBuffer> a = [device newBufferWithLength:count * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> b = nil, c = nil;
    if (denoise || bloom) b = [device newBufferWithLength:count * 16 options:MTLResourceStorageModePrivate];
    if (bloom) c = [device newBufferWithLength:count * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> paint = nil, guides = nil;
    if (denoise) {
        paint = [device newBufferWithLength:count * 16 options:MTLResourceStorageModePrivate];
        guides = [device newBufferWithLength:count * 16 options:MTLResourceStorageModePrivate];
    }
    if (!a || ((denoise || bloom) && !b) || (bloom && !c) || (denoise && (!paint || !guides)))
        return fail(err, @"Cannot allocate the Metal image buffers");

    // A serial encoder orders all ping-pong reads and writes.
    id<MTLCommandBuffer> cmd = [p->queue commandBuffer];
    cmd.label = @"image processing";
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return fail(err, @"Cannot create the Metal image processing encoder");
    MTLSize grid = MTLSizeMake(f->width, f->height, 1);
    MTLSize group = MTLSizeMake(8, 8, 1);
    [enc setBuffer:f->input[0] offset:0 atIndex:0];
    if (denoise) {
        [enc setComputePipelineState:p->kernels[Prepare]];
        [enc setBuffer:f->pixels offset:0 atIndex:1];
        [enc setBuffer:a offset:0 atIndex:2];
        [enc setBuffer:paint offset:0 atIndex:3];
        [enc setBuffer:guides offset:0 atIndex:4];
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
        // Two passes over the albedo, the light divided by it, four over the light, and back.
        for (int pass = 0; pass < 6; ++pass) {
            uint32_t step = pass < 2 ? 1u << pass : 1u << (pass - 2), restore = 0;
            id<MTLBuffer> image = pass < 2 ? paint : a;
            if (pass == 2) {
                [enc setComputePipelineState:p->kernels[Paint]];
                [enc setBuffer:a offset:0 atIndex:2];
                [enc setBuffer:paint offset:0 atIndex:3];
                [enc setBytes:&restore length:sizeof(restore) atIndex:5];
                [enc dispatchThreads:grid threadsPerThreadgroup:group];
            }
            [enc setComputePipelineState:p->kernels[Filter]];
            [enc setBuffer:(pass & 1) ? b : image offset:0 atIndex:2];
            [enc setBuffer:(pass & 1) ? image : b offset:0 atIndex:3];
            [enc setBytes:&step length:sizeof(step) atIndex:5];
            // The second and last passes over the light allow for more noise.
            uint32_t more = pass == 3 || pass == 5;
            [enc setBytes:&more length:sizeof(more) atIndex:6];
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        }
        uint32_t restore = 1;
        [enc setComputePipelineState:p->kernels[Paint]];
        [enc setBuffer:a offset:0 atIndex:2];
        [enc setBuffer:paint offset:0 atIndex:3];
        [enc setBytes:&restore length:sizeof(restore) atIndex:5];
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
    } else {
        [enc setComputePipelineState:p->kernels[Resolve]];
        [enc setBytes:settings length:16 atIndex:1];
        [enc setBuffer:f->pixels offset:0 atIndex:2];
        [enc setBuffer:a offset:0 atIndex:3];
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
    }
    [enc setBytes:settings length:16 atIndex:1];
    if (bloom) {
        [enc setComputePipelineState:p->kernels[BloomStart]];
        [enc setBuffer:a offset:0 atIndex:2];
        [enc setBuffer:b offset:0 atIndex:3];
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
        [enc setComputePipelineState:p->kernels[BloomPass]];
        [enc setBuffer:a offset:0 atIndex:4];
        for (uint32_t pass = 0; pass < 12; ++pass) {
            [enc setBuffer:(pass & 1) ? c : b offset:0 atIndex:2];
            [enc setBuffer:(pass & 1) ? b : c offset:0 atIndex:3];
            [enc setBytes:&pass length:sizeof(pass) atIndex:5];
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        }
    }
    [enc setComputePipelineState:p->kernels[Finish]];
    [enc setBuffer:a offset:0 atIndex:2];
    [enc setBuffer:f->out offset:0 atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
    [enc endEncoding];
    // Post-processing shares the ordered queue with tracing, so the last sample batches
    // are checked after it is committed.
    [cmd commit];
    double start = f->traceStart;
    for (size_t i = f->submitted > Window ? f->submitted - Window : 0; i < f->submitted; ++i) {
        id<MTLCommandBuffer> batch = f->pending[i % Window];
        if (complete(batch, err)) return 1;
        if (!start) start = batch.GPUStartTime;
        timings->trace_ms = (batch.GPUEndTime - start) * 1000;
    }
    if (complete(cmd, err)) return 1;
    timings->finish_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
    memcpy(rgba, f->out.contents, count * 4);
    return 0;
}

int bob_render(const char *shader_source, const Blob *buffers, const float *settings,
               uint32_t denoise, uint8_t *rgba, Timings *timings, char *error, size_t error_cap) {
    @autoreleasepool {
        Error err = {error, error_cap};
        if (error && error_cap) error[0] = 0;
        if (!shader_source || !buffers || !settings || !rgba || !timings)
            return fail(err, @"Invalid Metal bridge arguments");
        memset(timings, 0, sizeof(*timings));
        if (!buffers[0].bytes || buffers[0].length < 20 * 16)
            return fail(err, @"Missing Metal scene configuration");
        // Config.frame and Config.counts follow five float4s in Shared.metal.
        uint32_t layout[8];
        memcpy(layout, (const uint8_t *)buffers[0].bytes + 5 * 16, sizeof(layout));
        Frame f = { .width = layout[0], .height = layout[1], .samples = layout[2], .bounces = layout[3] };
        NSUInteger triangles = layout[7], count = (NSUInteger)f.width * f.height;
        if (!count || count > (1u << 25) || !f.samples || f.samples > (1u << 16))
            return fail(err, @"Invalid Metal resolution or sample count");
        if (buffers[1].length < triangles * 48 || buffers[2].length < triangles * 64 ||
            buffers[5].length < (NSUInteger)layout[5] * 112 || buffers[6].length < (NSUInteger)layout[6] * 16)
            return fail(err, @"Incomplete Metal triangle, light or emitter data");
        if (buffers[3].length % 16 || buffers[4].length % (19 * 16) || buffers[7].length % 32 || buffers[8].length % 16)
            return fail(err, @"Unaligned Metal edge, material or texture buffer length");

        BobPipelines *p = pipelines(shader_source, err);
        if (!p) return 1;
        id<MTLDevice> device = p->queue.device;
        snprintf(timings->name, sizeof(timings->name), "%s", device.name.UTF8String);
        id<MTLCommandBuffer> build = nil;
        for (int i = 0; i < 9; ++i) {
            Blob blob = buffers[i];
            if (blob.length > device.maxBufferLength || (blob.length && !blob.bytes))
                return fail(err, [NSString stringWithFormat:@"Invalid Metal input buffer %d", i]);
            if (i == 1) {
                // Camera, materials and lights do not enter the build. Equal sizes are not
                // enough: compare the bytes to catch moved or reordered vertices.
                @synchronized (p) {
                    if (p->geometry && p->vertices.length == blob.length && blob.length > 0 && blob.length == triangles * 48 &&
                        memcmp(p->vertices.contents, blob.bytes, blob.length) == 0) {
                        f.input[i] = p->vertices;
                        f.scene = p->geometry;
                    } else {
                        p->vertices = nil;
                        p->geometry = nil;
                    }
                }
                if (f.scene) continue;
            }
            f.input[i] = blob.length
                ? [device newBufferWithBytes:blob.bytes length:blob.length options:MTLResourceStorageModeShared]
                : p->empty;
            if (!f.input[i]) return fail(err, [NSString stringWithFormat:@"Cannot allocate Metal buffer %d", i]);
            if (i == 1) {
                // The GPU builds the acceleration structure while the CPU uploads normals,
                // materials and textures.
                build = [p->queue commandBuffer];
                f.scene = buildScene(build, f.input[i], triangles, err);
                if (!f.scene) return 1;
            }
        }
        if (count * 64 > device.maxBufferLength)
            return fail(err, @"Requested image exceeds the Metal device buffer limit");
        f.pixels = [device newBufferWithLength:count * 64 options:MTLResourceStorageModePrivate];
        f.out = [device newBufferWithLength:count * 4 options:MTLResourceStorageModeShared];
        if (!f.pixels || !f.out) return fail(err, @"Cannot allocate the Metal path accumulation buffers");
        if (build) {
            if (complete(build, err)) return 1;
            timings->build_ms = (build.GPUEndTime - build.GPUStartTime) * 1000;
            if (triangles && buffers[1].length == triangles * 48) {
                @synchronized (p) {
                    p->vertices = f.input[1];
                    p->geometry = f.scene;
                }
            }
        }
        if (trace(p, &f, err)) return 1;
        return finish(p, &f, settings, denoise != 0, rgba, timings, err);
    }
}
