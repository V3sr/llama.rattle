// All launches are one dimensional blocks. Routes use flat index token*k+rank.
// Router: one warp per token, grid.x=tokens. Finite logits, 1 <= k <= min(E,10).
// A score bias only changes selection. Weight the original probabilities.
__device__ __forceinline__ float sum32(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(~0u, x, d);
    return x;
}

// A private module and one compute stream per context. A missing page
// stops subsequent kernels at the projection boundary. The host clears
// this latch only after draining the entire step, never during capture.
__device__ int fault, hit_groups;

extern "C" __global__ void moe_resume(int reset) {
    if (reset) fault = hit_groups = 0;
}

extern "C" __global__ void moe_update_page(
    unsigned long long* table, int page, unsigned long long address, int old) {
    if (old >= 0) table[old] = 0;
    table[page] = address;
}

struct Best { int id; float peak; int invalid; };
__device__ __forceinline__ Best better(Best a, Best b) {
    if (b.peak > a.peak || (a.peak == b.peak && b.id < a.id)) {
        a.peak = b.peak;
        a.id = b.id;
    }
    a.invalid |= b.invalid;
    return a;
}

__device__ __forceinline__ Best reduce_best(Best a) {
    for (int d = 16; d; d >>= 1) {
        Best b = {__shfl_down_sync(~0u,a.id,d), __shfl_down_sync(~0u,a.peak,d),
                  __shfl_down_sync(~0u,a.invalid,d)};
        a = better(a,b);
    }
    return a;
}

// First pass stripes the vocabulary. Second pass reads the block winners.
// Header (fault, group count) and one 12-byte triple per slot share a read.
extern "C" __global__ void moe_argmax_f32(
    const float* x, Best* partial, int* reply, int width, int final_pass) {
    int lane = threadIdx.x, t = blockIdx.y;
    if (final_pass && !lane && !t) { reply[0] = fault; reply[1] = hit_groups; }
    if (fault) return;
    Best empty = {0x7fffffff, -__int_as_float(0x7f800000), 0}, a = empty;
    for (int i = 256*blockIdx.x+lane; i < width; i += 256*gridDim.x) {
        if (final_pass) a = better(a,partial[t*width+i]);
        else {
            float v = x[t*width+i];
            a = better(a,Best{i,v,!isfinite(v)});
        }
    }
    __shared__ Best warps[8];
    a = reduce_best(a);
    if (!(lane%32)) warps[lane/32] = a;
    __syncthreads();
    if (lane < 32) {
        a = reduce_best(lane < 8 ? warps[lane] : empty);
        if (!lane) {
            if (final_pass) reinterpret_cast<Best*>(reply+2)[t] = a;
            else partial[t*gridDim.x+blockIdx.x] = a;
        }
    }
}

extern "C" __global__ void moe_topk_route_f32(
    const float* logits, int* ids, float* weights, int experts, int k, int sigmoid,
    const float* bias, float scale) {
    if (fault) return;
    if (blockDim.x != 32 || experts > 512 || k < 1 || k > 10 || k > experts) return;
    int lane = threadIdx.x;
    size_t base = size_t(blockIdx.x) * k;
    unsigned used = 0;
    float peak = 0, total = 0;
    for (int rank = 0; rank < k; ++rank) {
        int id = 512;
        float best = -__int_as_float(0x7f800000);
        for (int e = lane; e < experts; e += 32) {
            float x = logits[size_t(blockIdx.x) * experts + e];
            if (bias) x = 1.f / (1.f + expf(-x)) + bias[e];
            if (!(used & (1u << (e / 32))) && x > best) {
                best = x;
                id = e;
            }
        }
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(~0u, best, d);
            int index = __shfl_xor_sync(~0u, id, d);
            if (other > best || (other == best && index < id)) {
                best = other;
                id = index;
            }
        }
        // Reject a malformed non-finite router row before indexing logits.
        if (id >= experts) {
            if (!lane) ids[base + rank] = -1;
            return;
        }
        if (id % 32 == lane) used |= 1u << (id / 32);
        if (!lane) {
            if (bias) best = logits[size_t(blockIdx.x) * experts + id];
            float score = sigmoid ? fminf(best, 0.f) - log1pf(expf(-fabsf(best))) : best;
            if (!rank) peak = bias ? 0.f : score;
            float weight = expf(score - peak);
            ids[base + rank] = id;
            weights[base + rank] = weight;
            total += weight;
        }
    }
    if (!lane) for (int i = 0; i < k; ++i) weights[base + i] *= scale / fmaxf(total, 6.103515625e-5f);
}

// Row-major blocks of 32 consecutive values. W4 bytes store columns i and
// i+16 in low and high nibbles, each biased by 8. A8 stores signed bytes.
struct W4 { float scale; unsigned pairs[4]; };
struct A8 { float scale; int values[8]; };
static_assert(sizeof(W4) == 20 && sizeof(A8) == 36, "page ABI");

__device__ __forceinline__ float dot32(const W4& w, const A8& a) {
    int acc = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned p = w.pairs[j];
        // Subtract 8 in each byte without propagating a borrow.
        int lo = ((p & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u;
        int hi = (((p >> 4) & 0x0f0f0f0fu) | 0x80808080u) - 0x08080808u;
        acc = __dp4a(lo ^ int(0x80808080u), a.values[j], acc);
        acc = __dp4a(hi ^ int(0x80808080u), a.values[j + 4], acc);
    }
    return acc * w.scale * a.scale;
}

// Page: gate[F,H], up[F,H], down[H,F]. H and F must be multiples of 32.
// Eight warps cooperate on a tile of 32 intermediate rows. Keep SwiGLU in
// shared memory and add tile partials into a ZEROED [tokens*k,H] output.
// No cross-block barrier or intermediate global activation buffer.
template<int N>
__device__ __forceinline__ void project(const W4* page, const A8* x, float* out,
    int h, int f, int k, const int* routes, int count) {
    int tile = blockIdx.x;
    int first = blockIdx.y * N;
    if (!page || blockDim.x != 256 || first >= count || k < 1 || k > 10 ||
        h <= 0 || f <= 0 || (h | f) % 32 || tile >= f / 32) return;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    size_t cols = h / 32, matrix = size_t(f) * cols;
    __shared__ float mid[N][32];
    __shared__ A8 packed[N];
    int route[N];
    #pragma unroll
    for (int t = 0; t < N; ++t)
        route[t] = first + t < count ? (routes ? routes[first + t] : first + t) : -1;

    for (int i = warp; i < 32; i += 8) {
        size_t row = (tile * 32 + i) * cols;
        float gate[N] = {}, up[N] = {};
        for (size_t j = lane; j < cols; j += 32) {
            W4 g = page[row + j], u = page[matrix + row + j];
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                if (route[t] < 0) continue;
                A8 a = x[(route[t] / k) * cols + j];
                gate[t] += dot32(g, a);
                up[t] += dot32(u, a);
            }
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            float g = sum32(gate[t]), u = sum32(up[t]);
            if (!lane) mid[t][i] = (g / (1.f + expf(-g))) * u;
        }
    }
    __syncthreads();
    if (warp < N) {
        float y = mid[warp][lane], peak = fabsf(y);
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
        int q = peak > 0 ? __float2int_rn((y / peak) * 127.f) : 0;
        unsigned byte = (q & 255u) << (8 * (lane % 4));
        byte |= __shfl_xor_sync(~0u, byte, 1);
        byte |= __shfl_xor_sync(~0u, byte, 2);
        if (!(lane % 4)) packed[warp].values[lane / 4] = int(byte);
        if (!lane) packed[warp].scale = peak / 127.f;
    }
    __syncthreads();
    for (int r = threadIdx.x; r < h; r += 256) {
        W4 down = page[2 * matrix + size_t(r) * (f / 32) + tile];
        #pragma unroll
        for (int t = 0; t < N; ++t)
            if (route[t] >= 0) {
                // Keep the certified atom opcode. CUDA 12 lowers an unused
                // atomicAdd result to red.global, outside the checked subset.
                float previous;
                float* dst = out + size_t(route[t]) * h + r;
                asm volatile("atom.global.add.f32 %0, [%1], %2;"
                             : "=f"(previous) : "l"(dst), "f"(dot32(down, packed[t])) : "memory");
            }
    }
}

// Grid (F/32, routes), 256 threads. All selected pages must be resident.
extern "C" __global__ void moe_expert_w4a8_gemv(
    const W4* const* slot_ptrs, const int* ids, const A8* x, float* out,
    int h, int f, int k, int experts, int count) {
    if (blockIdx.y >= count) return;
    int e = ids[blockIdx.y];
    if (e >= 0 && e < experts)
        project<1>(slot_ptrs[e], x, out, h, f, k, nullptr, count);
}

// One launch per streamed page. Grid (F/32, ceil(count/4)), 256 threads.
// routes lists the original flat route indices assigned to this expert.
extern "C" __global__ void moe_superbatch_gemm(
    const W4* page, const int* routes, const A8* x, float* out,
    int h, int f, int k, int count) {
    project<4>(page, x, out, h, f, k, routes, count);
}

__device__ __forceinline__ float relu_sq(float x) {
    float y = 16.f * tanhf(fmaxf(0.f, x) * 0.0625f);
    return y * y;
}

// Single-token decode uses one input vector. Keep partner loads and
// accumulation out of that loop while sharing the same FP32 operation order.
template<bool Paired>
__device__ __forceinline__ void mxfp4_dot(
    const unsigned char* row, const float* x, float* out, int route,
    int partner, int rows, int cols, int k, int r, int down) {
    int lane = threadIdx.x % 32;
    // Lanes 0..15 hold the signed E2M1 codebook for the entire row.
    // A shuffle decodes each nibble without per-weight integer conversion.
    float magnitude = 0.5f * int(__byte_perm(0x03020100u, 0x0c080604u, lane & 7) & 255u);
    float value = lane & 8 ? -magnitude : magnitude;
    float acc = 0, second = 0;
    // Four 17-byte blocks occupy exactly 17 aligned words. Broadcast
    // their exponents and gather nibble pairs from the same warp load.
    const float* first = x + (route/k)*cols + lane;
    const float* next = Paired ? x + (partner/k)*cols + lane : nullptr;
    for (int j = 0; j < cols; j += 128) {
        unsigned word = lane < 17 ? __ldg(reinterpret_cast<const unsigned*>(row) + 17*(j/128) + lane) : 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned exp = (__shfl_sync(~0u,word,4*g) >> (8*g)) & 255u;
            float scale = __uint_as_float(exp == 255 ? 0x7fc00000u :
                                          exp == 0 ? 0x00400000u : exp << 23);
            int i = 17*g+1+lane%16;
            int code = (__shfl_sync(~0u,word,i/4) >> (8*(i%4) + (lane < 16 ? 0 : 4))) & 15;
            float w = __shfl_sync(~0u, value, code) * scale;
            int col = j + 32*g;
            acc += w * __ldg(first + col);
            if constexpr (Paired) second += w * __ldg(next + col);
        }
    }
    acc = sum32(acc);
    if (!lane) out[route*rows+r] = down ? acc : relu_sq(acc);
    if constexpr (Paired) {
        second = sum32(second);
        if (!lane) out[partner*rows+r] = down ? second : relu_sq(second);
    }
}

// GGUF MXFP4 projection: [rows,cols/32,17], UE8M0 then 16 split-half pairs.
// Grid (ceil(rows/8),routes), 256 threads. Set k=1 for route-major inputs.
// Grouped pages contain up then down. The up projection applies squared
// soft-clamped ReLU. The down projection reads the second matrix.
// Decode in registers on every architecture, including those without FP4 MMA.
// CUDA 12.4 needs more than 40 registers for spill-free route accounting.
extern "C" __global__ void __maxnreg__(48) moe_expert_mxfp4_gemv(
    const unsigned char* const* slot_ptrs, const int* ids, const float* x,
    float* out, int rows, int cols, int k, int experts, int count,
    const int* routes, int down, int probe) {
    // Keep nvcc from speculating a latch load into the writing (up) grid.
    const volatile int& latch = fault;
    if (down && latch) return;
    int r = blockIdx.x * 8 + threadIdx.x / 32, route = blockIdx.y;
    if (blockDim.x != 256 || route >= count || r >= rows || cols <= 0 ||
        cols % 32 || k < 1 || k > 10) return;
    // Up and down are consecutive on Compute with identical ids, routes
    // and page bindings. Only up can discover a miss. Its first warp checks
    // all routes, and only lane zero accesses the latch during that launch.
    // Down reads the completed latch above, never racing an in-grid store.
    int lane = threadIdx.x % 32;
    if (!blockIdx.x && !blockIdx.y && threadIdx.x < 32) {
        if (!down) {
            for (int base = 0; base < count; base += 32) {
                int j = base + lane;
                bool missing = false;
                if (j < count) {
                    int id = ids[routes ? routes[j] : j];
                    missing = id < 0 || id >= experts || !slot_ptrs[id];
                }
                if (__any_sync(~0u, missing)) {
                    if (!lane && !latch) fault = probe ? probe : -1;
                    break;
                }
            }
        } else if (probe) {
            // Only flat batches above ten routes use the pairing loop below.
            int groups = count;
            if (!routes && count > 10) {
                // Each lane owns 32 expert bits. One pass covers all 512
                // MXFP4 experts, including repeats across route tiles.
                int unique = 0;
                for (int base = 0; base < experts; base += 1024) {
                    unsigned seen = 0;
                    for (int j = 0; j < count; ++j) {
                        unsigned id = unsigned(ids[j]) - base;
                        if (id / 32 == lane) seen |= 1u << (id % 32);
                    }
                    unique += __popc(seen);
                }
                groups = __reduce_add_sync(~0u, unique);
            }
            if (!lane) hit_groups += groups;
        }
    }
    if (routes) route = routes[route];
    int e = ids[route];
    if (e < 0 || e >= experts || !slot_ptrs[e]) return;
    // Pair consecutive occurrences of the same expert. All lanes see
    // the same masks, including matches across the 32-route boundary.
    int prior = 0, partner = -1;
    if (!routes && count > 10) {
        for (int base = 0; base < count; base += 32) {
            int j = base + lane;
            unsigned matches = __ballot_sync(~0u,j < count && ids[j] == e);
            unsigned before = __ballot_sync(~0u,j < route);
            prior += __popc(matches & before);
            unsigned after = matches & __ballot_sync(~0u,j > route);
            if (partner < 0 && after) partner = base + __ffs(after)-1;
        }
        if (prior & 1) return;
    }

    const unsigned char* row = slot_ptrs[e] + size_t(r + (down ? rows : 0)) * (cols / 32) * 17;
    if (cols % 128) return;
    if (partner < 0) {
        mxfp4_dot<false>(row, x, out, route, partner, rows, cols, k, r, down);
    } else {
        mxfp4_dot<true>(row, x, out, route, partner, rows, cols, k, r, down);
    }
}

// Grid (ceil(h/blockDim.x), tokens). Add to the residual after all pages.
extern "C" __global__ void moe_weighted_scatter_add(
    float* hidden, const float* routed, const float* weights, const float* shared,
    int h, int k) {
    if (fault) return;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= h || k < 1 || k > 10) return;
    size_t dst = size_t(blockIdx.y) * h + col;
    float sum = shared ? shared[dst] : 0.f;
    for (int rank = 0; rank < k; ++rank) {
        size_t i = size_t(blockIdx.y) * k + rank;
        sum += weights[i] * routed[i * h + col];
    }
    hidden[dst] += sum;
}

// Materialize a snapshot of up to eight flat route indices from launch
// arguments. The next group can reuse this scratch on the same stream.
extern "C" __global__ void moe_bind(
    unsigned long long* table, int* routes, int id, const void* page,
    unsigned long long packed, int count) {
    if (!threadIdx.x) table[id] = reinterpret_cast<unsigned long long>(page);
    if (threadIdx.x < count)
        routes[threadIdx.x] = (packed >> (8 * threadIdx.x)) & 255;
}

// One warp per output row. Optional fuse modes are ReLU squared (1),
// SwiGLU with an earlier up projection (2), shared sigmoid gate (3),
// or add the shared branch (4).
__device__ __forceinline__ float half_value(const unsigned char* p) {
    float f;
    unsigned short h = *reinterpret_cast<const unsigned short*>(p);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Decode one 256-value block at a time. With G constant, each packed
// byte and header word can feed multiple groups without per-lane div/mod.
// Q4_K starts on 16-byte boundaries. Q6_K only guarantees 2-byte alignment.
template<int Kind>
__device__ __forceinline__ float weight(const unsigned char* b, int g, int l) {
    if (Kind == 12) {
        uint4 head = *reinterpret_cast<const uint4*>(b);
        int shift = 8*(g%4);
        int a = (head.y >> shift) & 255, c = (head.z >> shift) & 255;
        int d = (head.w >> shift) & 255;
        int scale = g < 4 ? a & 63 : (d & 15) | ((a >> 6) << 4);
        int minval = g < 4 ? c & 63 : (d >> 4) | ((c >> 6) << 4);
        int v = (b[16 + 32*(g/2) + l] >> (4*(g%2))) & 15;
        return half_value(b) * scale * v - half_value(b+2) * minval;
    }
    int lo = (b[64*(g/4) + 32*(g%2) + l] >> (4*(g/2%2))) & 15;
    int hi = (b[128 + 32*(g/4) + l] >> (2*(g%4))) & 3;
    return half_value(b+208) * (signed char)b[192 + 2*g + l/16] * (lo + 16*hi - 32);
}

// Interleave independent accumulators, never reassociate a lane's dot.
template<int N, int Kind>
__device__ __forceinline__ void dense_tile(
    const float* matrix, const float* x, float* y, int rows, int cols,
    int mode, const float* other) {
    int r = blockIdx.x*8 + threadIdx.x/32, l = threadIdx.x%32;
    if (r >= rows) return;
    float acc[N] = {};
    int t = blockIdx.y*N;
    if (Kind == 0) {
        #pragma unroll 4
        for (int i = l; i < cols; i += 32) {
            float w = matrix[r*cols+i];
            #pragma unroll
            for (int a = 0; a < N; ++a) acc[a] += w*x[(t+a)*cols+i];
        }
    } else {
        constexpr int stride = Kind == 12 ? 144 : 210;
        const unsigned char* row = reinterpret_cast<const unsigned char*>(matrix)
            + r*(cols/256)*stride;
        for (int i = 0; i < cols/256; ++i) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                float w = weight<Kind>(row+i*stride,g,l);
                #pragma unroll
                for (int a = 0; a < N; ++a)
                    acc[a] += w*x[(t+a)*cols+256*i+32*g+l];
            }
        }
    }
    #pragma unroll
    for (int a = 0; a < N; ++a) {
        float z = sum32(acc[a]);
        if (!l) {
            unsigned j = (t+a)*rows+r;
            if (mode == 1) z = relu_sq(z);
            if (mode == 2) z *= other[j] / (1.f + expf(-z));
            if (mode == 3) z /= 1.f + expf(-other[t+a]);
            if (mode == 4) z += other[j];
            y[j] = z;
        }
    }
}

extern "C" __global__ void moe_dense(
    const float* matrix, const float* x, float* y, int rows, int cols,
    int mode, const float* other, int kind, int tile) {
    if (fault) return;
    #define RUN(N,K) dense_tile<N,K>(matrix,x,y,rows,cols,mode,other)
    if (tile == 4) {
        if (kind == 12) RUN(4,12);
        else if (kind == 14) RUN(4,14);
        else RUN(4,0);
    } else {
        if (kind == 12) RUN(1,12);
        else if (kind == 14) RUN(1,14);
        else RUN(1,0);
    }
    #undef RUN
}

extern "C" __global__ void moe_norm(
    const float* x, const float* norm, float* y, int cols, float eps, int groups) {
    if (fault) return;
    int base = blockIdx.x * cols;
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += 32) sum += x[base+i] * x[base+i];
    float inv = rsqrtf(__shfl_sync(~0u, sum32(sum), 0) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += 32)
        y[base+i] = x[base+i] * inv * (norm ? norm[(blockIdx.x % groups)*cols+i] : 1.f);
}

extern "C" __global__ void moe_pack_a8(const float* x, A8* a) {
    int lane = threadIdx.x;
    float v = x[blockIdx.x * 32 + lane], peak = fabsf(v);
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    int q = peak > 0 ? __float2int_rn((v / peak) * 127.f) : 0;
    unsigned byte = (q & 255u) << (8 * (lane % 4));
    byte |= __shfl_xor_sync(~0u, byte, 1);
    byte |= __shfl_xor_sync(~0u, byte, 2);
    if (!(lane % 4)) a[blockIdx.x].values[lane / 4] = int(byte);
    if (!lane) a[blockIdx.x].scale = peak / 127.f;
}

// Three hyper-connection streams. Without a mix, read a weighted sum or
// initialize all streams from the embedding. A write updates them in place.
extern "C" __global__ void moe_hc(float* streams, float* x, const float* w, const float* mix) {
    if (fault) return;
    int i = blockIdx.x * 256 + threadIdx.x;
    float* s = streams + 3*i;
    if (!w) { s[0] = s[1] = s[2] = x[i]; return; }
    float a = s[0], b = s[1], c = s[2];
    if (!mix) { x[i] = a*w[0] + b*w[1] + c*w[2]; return; }
    for (int j = 0; j < 3; ++j)
        s[j] = a*mix[3*j] + b*mix[3*j+1] + c*mix[3*j+2] + x[i]*w[j];
}

// The host uploads one u16 position per slot alongside the embeddings.
// Position zero also initializes a newly admitted sequence's recurrent state.
extern "C" __global__ void moe_conv(
    const float* q, const float* k, const float* v, const float* w,
    float* hist, float* out, const unsigned short* positions) {
    if (fault) return;
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    int p = positions[t];
    float z = i < 3072 ? q[t*3072+i] : i < 12288 ? k[t*9216+i-3072] : v[t*4608+i-12288];
    int j = t*16896 + i;
    float* a = hist + j*3;
    float x = w[i*4+3]*z;
    if (p) x += a[0]*w[i*4] + a[1]*w[i*4+1] + a[2]*w[i*4+2];
    a[0] = p ? a[1] : 0.f;
    a[1] = p ? a[2] : 0.f;
    a[2] = z;
    out[j] = x / (1.f + expf(-x));
}

// One warp per value channel. Apply decay once and three successive
// rank-one delta updates. Keep just the 64 non-padding state columns.
extern "C" __global__ void moe_delta(
    const float* x, const float* alpha, const float* beta, const float* a,
    const float* dt, float* state, const float* gate, float* out,
    const unsigned short* positions) {
    if (fault) return;
    int t = blockIdx.y, h = blockIdx.x / 64, c = blockIdx.x % 64;
    int l = threadIdx.x, j = t*24+h, row = j*64+c;
    float u = alpha[j] + dt[h];
    float decay = expf(a[h] * (fmaxf(u,0.f) + log1pf(expf(-fabsf(u)))));
    bool reset = (positions[t]) == 0;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        s[i] = reset ? 0.f : state[row*128+i*32+l] * decay;
    x += t*16896;
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        float k[4], n = 0, dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            k[i] = x[3072+(r*24+h)*128+i*32+l];
            n += k[i]*k[i];
            dot += k[i]*s[i];
        }
        float inv = rsqrtf(__shfl_sync(~0u,sum32(n),0) + 1e-6f);
        float value = x[12288+(r*24+h)*64+c];
        float d = (value - __shfl_sync(~0u,sum32(dot),0)*inv) * inv /
                  (1.f + expf(-beta[t*72+r*24+h]));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] += k[i]*d;
    }
    float n = 0, dot = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float q = x[h*128+i*32+l];
        n += q*q;
        dot += q*s[i];
        state[row*128+i*32+l] = s[i];
    }
    n = sum32(n);
    dot = sum32(dot);
    if (!l) out[row] = dot * rsqrtf(128.f*(n+1e-6f)) * gate[row] / (1.f + expf(-gate[row]));
}

// Direct MQA is exact below the indexer's top-2048 threshold. Each head
// stores its own KV history to avoid inter-block dependencies.
extern "C" __global__ void moe_attention(
    const float* q, const float* k, const float* v, float* history,
    float* y, const unsigned short* positions, int capacity) {
    if (fault) return;
    int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x, j = t*16+h;
    int p = positions[t];
    history += j*capacity*512;
    history[p*512+i] = k[t*256+i];
    history[p*512+i+256] = v[t*256+i];
    __shared__ float sums[8];
    float peak = -1e30f, den = 0, acc = 0;
    for (int r = 0; r <= p; ++r) {
        float partial = sum32(q[j*256+i] * history[r*512+i]);
        if (!(i%32)) sums[i/32] = partial;
        __syncthreads();
        float score = sum32(i%32 < 8 ? sums[i%32] : 0.f);
        score = __shfl_sync(~0u,score,0) * 0.0625f;
        __syncthreads();
        float next = fmaxf(score,peak), a = expf(peak-next), b = expf(score-next);
        den = den*a + b;
        acc = acc*a + b*history[r*512+i+256];
        peak = next;
    }
    y[j*256+i] = acc/den;
}
