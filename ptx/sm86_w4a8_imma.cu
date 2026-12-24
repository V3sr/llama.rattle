#include <cuda_fp16.h>
#include <cstdint>
#include <cfloat>

// Projection ABI: [N/8, K/256, 2, 32] uint4 plus [N/8, K/256, 8] half2.
// Each byte pairs K elements 16 apart. The high half of metadata is an
// additive offset in code units. Activation sums are unscaled signed codes.
static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t cvta_smem_u32(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ void ldmatrix_x4_u32(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void * gmem_ptr, bool pred) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    }
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ float2 unpack_so_f16x2(uint32_t raw) {
    __half2 h2;
    *reinterpret_cast<uint32_t *>(&h2) = raw;
    return __half22float2(h2);
}
extern "C" __global__ void quantize_act_int8(
    const float* x_f32,
    int K,
    int8_t* q_out,
    __half* scale_f16_out,
    float* group_x_sum_out)
{
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = K >> 8;

    const int j = (g << 8) + tid;
    const float xv = __ldg(&x_f32[(size_t)m * K + j]);

    float amax = fabsf(xv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float smem_max[8];
    if (lane == 0) smem_max[warp_id] = amax;
    __syncthreads();

    __shared__ float s_inv_scale;
    if (tid == 0) {
        float gmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, smem_max[w]);
        const float min_scale = 5.9604644775390625e-8f;
        __half scale_h = __float2half_rn(fmaxf(gmax / 127.0f, min_scale));
        float scale_f = __half2float(scale_h);
        if (scale_f == 0.0f) {
            scale_h = __float2half_rn(min_scale);
            scale_f = __half2float(scale_h);
        }
        scale_f16_out[(size_t)m * n_groups + g] = scale_h;
        s_inv_scale = 1.0f / scale_f;
    }
    __syncthreads();

    float val = fminf(fmaxf(rintf(xv * s_inv_scale), -127.0f), 127.0f);
    int qv = (int)val;
    q_out[(size_t)m * K + j] = (int8_t)qv;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qv += __shfl_xor_sync(0xffffffffu, qv, off);
    }
    __shared__ int smem_gsum[8];
    if (lane == 0) smem_gsum[warp_id] = qv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_gsum[w];
        group_x_sum_out[(size_t)m * n_groups + g] = (float)tot;
    }
}

__device__ __forceinline__ bool dev_better(float v, int id, float bv, int bi) {
    return (v > bv) || (v == bv && id < bi);
}
__device__ __forceinline__ void head_warp_argmax(float & val, int & idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (dev_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}
template<bool SPLIT_K, bool Head = false, bool Fuse = false>
__device__ __forceinline__ void gemv(
    const int8_t * __restrict__ a_q,
    const __half * __restrict__ a_scale_f16,
    const float * __restrict__ a_group_sum,
    const uint4 * __restrict__ b_packed_u4,
    const uint32_t * __restrict__ b_so_u32,
    float * __restrict__ c_out,
    int N,
    int K,
    int* ids = nullptr, int softcap = 0, float* logits = nullptr)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tidx = lane & 3;

    const int n_tile = Fuse ? warp_id : (int)blockIdx.x * 4 + warp_id;
    const int n_row = n_tile * 8 + groupID;
    if (n_tile * 8 >= N) return;

    const int n_groups = K >> 8;
    // Match persistent<16, true>: one warp owns the tile and folds
    // four contiguous K ranges in order without a cross-warp reduction.
    const int width = (n_groups + 3) / 4;
    int boundary = width;
    float total = 0.f;

    float acc_f[1];
    #pragma unroll
    for (int m = 0; m < 1; ++m) acc_f[m] = 0.0f;

    if (n_groups > 0) {
        const int32_t * a_i32 = reinterpret_cast<const int32_t *>(a_q);
        const int K_i32 = K >> 2;
        const size_t tile_base = (size_t)n_tile * n_groups;
        const uint4 * w_base = b_packed_u4 + tile_base * 64ULL + lane;
        const uint32_t * so_base = b_so_u32 + tile_base * 8ULL + groupID;

        uint4 w0 = __ldcs(w_base);
        uint4 w1 = __ldcs(w_base + 32ULL);
        uint32_t so_raw = __ldcs(so_base);

        // Pipeline two independent uint4 pairs ahead on long projections.
        constexpr int lead = 2;
        uint4 next0{}, next1{};
        uint32_t next_so = 0;
        if (1 < n_groups) {
            next0 = __ldcs(w_base + 64ULL);
            next1 = __ldcs(w_base + 64ULL + 32);
            next_so = __ldcs(so_base + 8ULL);
        }
        #pragma unroll 2
        for (int g = 0; g < n_groups; ++g) {
            uint4 nw0{}, nw1{};
            uint32_t nso_raw = 0u;
            if (g + lead < n_groups) {
                const uint4 * nxt_w = w_base + (size_t)(g + lead) * 64ULL;
                nw0 = __ldcs(nxt_w);
                nw1 = __ldcs(nxt_w + 32ULL);
                nso_raw = __ldcs(so_base + (size_t)(g + lead) * 8ULL);
            }

            const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const int g_i32 = g * 64;
            const float2 so = unpack_so_f16x2(so_raw);

            #pragma unroll
            for (int m = 0; m < 1; ++m) {
                const int32_t * am = a_i32 + (size_t)m * K_i32 + g_i32;
                // Four independent integer chains hide DP4A latency. Even
                // the full group fits in i32 (256 * 128 * 15).
                int32_t partial[4] = {};
                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const uint32_t w = words[sub];
                    const int32_t b0 = (int32_t)(w & 0x0F0F0F0Fu);
                    const int32_t b1 = (int32_t)((w >> 4) & 0x0F0F0F0Fu);
                    const int32_t a0 = __ldg(&am[sub * 8 + tidx]);
                    const int32_t a1 = __ldg(&am[sub * 8 + 4 + tidx]);
                    partial[sub&3] = __dp4a(b0, a0, partial[sub&3]);
                    partial[sub&3] = __dp4a(b1, a1, partial[sub&3]);
                }
                int32_t dot = (partial[0]+partial[1]) + (partial[2]+partial[3]);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                const size_t mg = (size_t)m * n_groups + g;
                const float xsum = __ldg(&a_group_sum[mg]);
                const float sa_g = __half2float(__ldg(&a_scale_f16[mg]));
                acc_f[m] = fmaf(so.x * sa_g, fmaf(so.y, xsum, (float)dot), acc_f[m]);
            }

            if constexpr (SPLIT_K) {
                if (g + 1 == boundary || g + 1 == n_groups) {
                    total = boundary == width ? acc_f[0] : __fadd_rn(total, acc_f[0]);
                    acc_f[0] = 0.f;
                    boundary += width;
                }
            }
            w0 = next0; w1 = next1; so_raw = next_so;
            next0 = nw0; next1 = nw1; next_so = nso_raw;
        }
    }

    if constexpr (SPLIT_K) {
        if (tidx == 0 && n_row < N) c_out[n_row] = total;
    } else if constexpr (Head) {
        float val = acc_f[0];
        if (softcap) val = 20.f * tanhf(val * (0.19611613513818404f / 20.f));
        int id = tidx == 0 && n_row < N ? n_row : 0x7fffffff;
        if (id == 0x7fffffff) val = -FLT_MAX;
        if (logits && id != 0x7fffffff) logits[id] = val;
        head_warp_argmax(val, id);
        if (!lane) {
            c_out[n_tile] = val;
            ids[n_tile] = id;
        }
    } else if constexpr (Fuse) {
        // The two XOR shuffles leave the same dot product in all four lanes.
        *c_out = acc_f[0];
    } else if (tidx == 0 && n_row < N) {
        #pragma unroll
        for (int m = 0; m < 1; ++m) {
            c_out[(size_t)m * N + n_row] = acc_f[m];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8) w4a8_gemv(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    gemv<false>(codes, reinterpret_cast<const half*>(scales), sums, packed, so, out, n, k);
}

extern "C" __global__ void __launch_bounds__(128, 8) w4a8_gemv_split(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    gemv<true>(codes, reinterpret_cast<const half*>(scales), sums, packed, so, out, n, k);
}

extern "C" __global__ void __launch_bounds__(128, 8) lm_head_one(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k, int* ids, int softcap,
    const int* step, float* logits)
{
    int offset = (step[3]-1)*k;
    gemv<false, true>(codes+offset, reinterpret_cast<const half*>(scales)+offset/256, sums+offset/256, packed, so, out, n, k, ids, softcap, logits);
}

// One CTA per 256-channel quantization group. Each warp evaluates
// two sets of eight channels, with one scale across both halves.
extern "C" __global__ void __launch_bounds__(512, 2) w4a8_swiglu_one(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, int k, int ff,
    int8_t* dst, half* sc, float* total)
{
    __shared__ int peaks[16], totals[16];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    // Keep completed values out of the weight-prefetch register window.
    // Each thread reads only its own slots.
    __shared__ float values[2][512];
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        float gate, up = 0.f;
        #pragma unroll 1
        for (int part = 0; part < 2; ++part) {
            gate = up;
            const size_t tile = size_t(blockIdx.x * 256 + h * 128 + part * ff) / 8 * (k / 256);
            gemv<false, false, true>(codes, reinterpret_cast<const half*>(scales), sums,
                packed + tile*64, so + tile*8, &up, 128, k);
        }
        values[h][threadIdx.x] = (gate / (1.f + expf(-gate))) * up;
    }
    float y[2] = {values[0][threadIdx.x], values[1][threadIdx.x]};
    int peak = max(__float_as_int(fabsf(y[0])), __float_as_int(fabsf(y[1])));
    peak = __reduce_max_sync(0xffffffff, peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    float amax = __int_as_float(__reduce_max_sync(0xffffffff, lane < 16 ? peaks[lane] : 0));
    half scale = __float2half_rn(fmaxf(amax*(1.f/127.f),0x1p-24f));
    if (!threadIdx.x) sc[blockIdx.x] = scale;
    int sum = 0;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int q = max(-127,min(127,__float2int_rn(y[h]*(1.f/__half2float(scale)))));
        if (!(lane % 4)) dst[blockIdx.x*256 + h*128 + threadIdx.x/4] = q;
        sum += q;
    }
    sum = __reduce_add_sync(0xffffffff, lane % 4 ? 0 : sum);
    if (!lane) totals[warp] = sum;
    __syncthreads();
    if (!warp) {
        int all = __reduce_add_sync(0xffffffff, lane < 16 ? totals[lane] : 0);
        if (!lane) total[blockIdx.x] = float(all);
    }
}

// Persistent panel permutation. A CTA owns all K partitions for its tile.
struct Plan { int tiles, warps, base, extra; };
__device__ __forceinline__ Plan plan(int n, int vectors, int max_warps = 16) {
    const int nt = n/8, grid = gridDim.x, cap = max_warps*vectors;
    const int rounds = (nt + grid*cap - 1)/(grid*cap);
    const int tiles = nt < grid ? nt : rounds * grid;
    return {tiles, int(blockDim.x/32), nt/tiles, nt%tiles};
}
struct Tile { int first, count; };
__device__ __forceinline__ Tile tile(Plan p, int id) {

    const int panel = id >> 3, col = id & 7, start = panel * 8;
    const int t = start + (start+8 <= p.tiles ? (col ^ (panel & 7)) : p.tiles-start-1-col);
    return {t*p.base + (t < p.extra ? t : p.extra), p.base + (t < p.extra)};
}
__device__ __forceinline__ int swz(int row, int vec) { return row*16 + (vec ^ (row & 7)); }
__device__ __forceinline__ float update(float scale, float offset, float sa, float sum, int dot, float prior) {
    return fmaf(scale*sa, fmaf(offset, sum, float(dot)), prior);
}
__device__ __forceinline__ int span(int groups, bool split) { return split ? (groups+3)/4 : groups; }

struct Args {
    const int8_t *q;
    const uint16_t *sa;
    const float *sum;
    const uint32_t *packed, *so;
    float *fp32;
    int m, n, k;
};

template<int M, bool UseCA = false>
__device__ __forceinline__ void stage(uint4 *dst, const uint4 *q, int groups, int g) {
    for (int i = threadIdx.x; i < M * 16; i += blockDim.x) {
        const int row = i >> 4, vec = i & 15;
        const unsigned address = unsigned(__cvta_generic_to_shared(dst + swz(row, vec)));
        if constexpr (UseCA) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                :: "r"(address), "l"(q + (row * groups + g) * 16 + vec) : "memory");
        } else {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                :: "r"(address), "l"(q + (row * groups + g) * 16 + vec) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void mac(int *d, const uint4 *a, unsigned w) {
    unsigned x,y,z,t;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(x),"=r"(y),"=r"(z),"=r"(t) : "r"(unsigned(__cvta_generic_to_shared(a))) : "memory");
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        : "r"(x),"r"(y),"r"(z),"r"(t),"r"(w & 0x0f0f0f0fu),"r"((w>>4) & 0x0f0f0f0fu));
}

template<int R>
__device__ __forceinline__ void compute_tile_v(
    float acc_v[R][4], const uint4 * smem_cur,
    const uint4 & lo, const uint4 & hi, const uint2 & meta,
    const uint16_t * a_sa, const float * a_sum,
    int groups, int g, int lane, int row)
{
    const unsigned w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const float s0 = __half2float(__ushort_as_half(meta.x & 65535u));
    const float o0 = __half2float(__ushort_as_half(meta.x >> 16));
    const float s1 = __half2float(__ushort_as_half(meta.y & 65535u));
    const float o1 = __half2float(__ushort_as_half(meta.y >> 16));
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int d[4] = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            mac(d, smem_cur + swz(r * 16 + (lane & 15), 2 * j + (lane >> 4)), w[j]);
        const int mg0 = (16 * r + row) * groups + g;
        const int mg1 = (16 * r + row + 8) * groups + g;
        const float sa0 = __half2float(__ushort_as_half(__ldg(a_sa + mg0)));
        const float sm0 = __ldg(a_sum + mg0);
        const float sa1 = __half2float(__ushort_as_half(__ldg(a_sa + mg1)));
        const float sm1 = __ldg(a_sum + mg1);
        acc_v[r][0] = update(s0, o0, sa0, sm0, d[0], acc_v[r][0]);
        acc_v[r][1] = update(s1, o1, sa0, sm0, d[1], acc_v[r][1]);
        acc_v[r][2] = update(s0, o0, sa1, sm1, d[2], acc_v[r][2]);
        acc_v[r][3] = update(s1, o1, sa1, sm1, d[3], acc_v[r][3]);
    }
}

template<bool UseLDG = false>
__device__ __forceinline__ void load_w_tile(
    const uint4 * b, const uint32_t * so, int nt_idx, int groups, int g, int lane, int pair,
    uint4 & lo, uint4 & hi, uint2 & meta)
{
    const int idx = nt_idx * groups + g;
    if constexpr (UseLDG) {
        lo = __ldg(b + idx * 64 + lane);
        hi = __ldg(b + idx * 64 + 32 + lane);
        meta = __ldg(reinterpret_cast<const uint2 *>(so + idx * 8 + pair));
    } else {
        lo = __ldcs(b + idx * 64 + lane);
        hi = __ldcs(b + idx * 64 + 32 + lane);
        meta = __ldcs(reinterpret_cast<const uint2 *>(so + idx * 8 + pair));
    }
}
template<int M, bool Split>
__device__ __forceinline__ void persistent(Args a, Plan p, uint4 (*buf)[M <= 16 ? 256 : 1024]) {
    constexpr bool V1_WIDE = (!Split && M <= 32);
    constexpr int R = M / 16, H8 = M / 8, V = (Split || V1_WIDE) ? 1 : 2;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, pair = (lane & 3) * 2;
    const int groups = a.k >> 8, width = span(groups, Split);
    const auto q = reinterpret_cast<const uint4 *>(a.q);
    const auto b = reinterpret_cast<const uint4 *>(a.packed);
    for (int job = blockIdx.x; job < p.tiles; job += gridDim.x) {
        Tile work = tile(p, job);
        float acc[V][R][4] = {};
        float total[R][4] = {};
        stage<M, V1_WIDE>(buf[0], q, groups, 0);
        if constexpr (M == 16) {
            if (groups > 1) stage<M, V1_WIDE>(buf[1], q, groups, 1);
            else cp_async_commit();
        }
        [[maybe_unused]] int boundary = width;
        [[maybe_unused]] uint4 p_lo{}, p_hi{};
        [[maybe_unused]] uint2 p_meta{};
        [[maybe_unused]] const bool has0 = (warp < work.count);
        if constexpr ((Split && M <= 32) || V1_WIDE) {
            if (has0) load_w_tile<V1_WIDE>(b, a.so, work.first + warp, groups, 0, lane, pair, p_lo, p_hi, p_meta);
        }
        #pragma unroll 1
        for (int g = 0; g < groups; ++g) {
            const int cur = M == 16 ? g % 3 : g & 1;
            cp_async_wait<M == 16 ? 1 : 0>();
            __syncthreads();
            if constexpr (M == 16) {
                // The barrier retires all readers before a stage is recycled.
                if (g + 2 < groups) stage<M, V1_WIDE>(buf[(g+2)%3], q, groups, g + 2);
                else cp_async_commit();
            } else if (g + 1 < groups) {
                stage<M, V1_WIDE>(buf[cur ^ 1], q, groups, g + 1);
            }
            if constexpr ((Split && M <= 32) || V1_WIDE) {
                if (has0) {
                    const uint4 cur_lo = p_lo, cur_hi = p_hi;
                    const uint2 cur_meta = p_meta;
                    if (g + 1 < groups) load_w_tile<V1_WIDE>(b, a.so, work.first + warp, groups, g + 1, lane, pair, p_lo, p_hi, p_meta);
                    compute_tile_v<R>(acc[0], buf[cur], cur_lo, cur_hi, cur_meta, a.sa, a.sum, groups, g, lane, row);
                }
            } else {
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    const int rel = warp + v * p.warps;
                    if (rel >= work.count) continue;
                    uint4 lo, hi;
                    uint2 meta;
                    load_w_tile<false>(b, a.so, work.first + rel, groups, g, lane, pair, lo, hi, meta);
                    compute_tile_v<R>(acc[v], buf[cur], lo, hi, meta, a.sa, a.sum, groups, g, lane, row);
                }
            }
            if constexpr (Split) {
                if (g + 1 == boundary || g + 1 == groups) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float part = acc[0][r][i];
                            total[r][i] = boundary == width ? part : __fadd_rn(total[r][i], part);
                            acc[0][r][i] = 0.f;
                        }
                    }
                    boundary += width;
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const int rel = warp + v * p.warps;
            if (rel >= work.count) continue;
            #pragma unroll
            for (int h = 0; h < H8; ++h) {
                const int off = (h * 8 + row) * a.n + (work.first + rel) * 8 + pair;
                const float * out = Split ? total[h / 2] : acc[v][h / 2];
                const float x = out[2 * (h % 2)], y = out[2 * (h % 2) + 1];
                *reinterpret_cast<float2 *>(a.fp32 + off) = make_float2(x, y);
            }
        }
        __syncthreads();
    }
}

template<int M, bool APPLY_SOFTCAP>
__device__ __forceinline__ void persistent_argmax(Args a, Plan p, float inv_cap_mult, float cap, float * ws_v, int32_t * ws_i, float* logits, uint4 (*buf)[M <= 16 ? 256 : 1024]) {
    constexpr bool V1 = false;
    constexpr int R = M / 16, H8 = M / 8, V = V1 ? 1 : 2;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, pair = (lane & 3) * 2;
    const int groups = a.k >> 8;
    const auto q = reinterpret_cast<const uint4 *>(a.q);
    const auto b = reinterpret_cast<const uint4 *>(a.packed);

    float best_v[H8];
    int   best_i[H8];
    #pragma unroll
    for (int h = 0; h < H8; ++h) { best_v[h] = -FLT_MAX; best_i[h] = 0x7fffffff; }

    for (int job = blockIdx.x; job < p.tiles; job += gridDim.x) {
        Tile work = tile(p, job);
        float acc[V][R][4] = {};
        stage<M, V1>(buf[0], q, groups, 0);
        [[maybe_unused]] uint4 p_lo{}, p_hi{};
        [[maybe_unused]] uint2 p_meta{};
        [[maybe_unused]] const bool has0 = (warp < work.count);
        const bool has1 = warp + p.warps < work.count;
        if constexpr (M == 16) {
            if (groups > 1) stage<16>(buf[1], q, groups, 1);
            else cp_async_commit();
            if (has0) load_w_tile<false>(b, a.so, work.first + warp, groups, 0, lane, pair, p_lo, p_hi, p_meta);
        }
        #pragma unroll 1
        for (int g = 0; g < groups; ++g) {
            const int cur = M == 16 ? g % 3 : g & 1;
            cp_async_wait<M == 16 ? 1 : 0>();
            __syncthreads();
            if constexpr (M == 16) {
                if (g + 2 < groups) stage<16>(buf[(g+2)%3], q, groups, g + 2);
                else cp_async_commit();
                // Alternate projections so each load overlaps the other dot product.
                uint4 lo{}, hi{};
                uint2 meta{};
                if (has1) load_w_tile<false>(b, a.so, work.first + warp + p.warps, groups, g, lane, pair, lo, hi, meta);
                if (has0) {
                    compute_tile_v<R>(acc[0], buf[cur], p_lo, p_hi, p_meta, a.sa, a.sum, groups, g, lane, row);
                    if (g + 1 < groups) load_w_tile<false>(b, a.so, work.first + warp, groups, g + 1, lane, pair, p_lo, p_hi, p_meta);
                }
                if (has1) compute_tile_v<R>(acc[1], buf[cur], lo, hi, meta, a.sa, a.sum, groups, g, lane, row);
            } else {
                if (g + 1 < groups) stage<M>(buf[cur ^ 1], q, groups, g + 1);
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    const int rel = warp + v * p.warps;
                    if (rel >= work.count) continue;
                    uint4 lo, hi;
                    uint2 meta;
                    load_w_tile<false>(b, a.so, work.first + rel, groups, g, lane, pair, lo, hi, meta);
                    compute_tile_v<R>(acc[v], buf[cur], lo, hi, meta, a.sa, a.sum, groups, g, lane, row);
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const int rel = warp + v * p.warps;
            if (rel >= work.count) continue;
            const int col0 = (work.first + rel) * 8 + pair;
            #pragma unroll
            for (int h = 0; h < H8; ++h) {
                const float * out = acc[v][h / 2];
                float x = out[2 * (h % 2)], y = out[2 * (h % 2) + 1];
                if (APPLY_SOFTCAP && (M == 16 || cap != 0.f)) {
                    x = cap * tanhf(x * inv_cap_mult);
                    y = cap * tanhf(y * inv_cap_mult);
                }
                if (logits) {
                    float* dst = logits + (8*h + row)*a.n;
                    if (col0 < a.n) dst[col0] = x;
                    if (col0+1 < a.n) dst[col0+1] = y;
                }
                if (col0 < a.n && dev_better(x, col0, best_v[h], best_i[h])) { best_v[h] = x; best_i[h] = col0; }
                if (col0 + 1 < a.n && dev_better(y, col0 + 1, best_v[h], best_i[h])) { best_v[h] = y; best_i[h] = col0 + 1; }
            }
        }
        __syncthreads();
    }

    __syncthreads();
    float * smem_v = reinterpret_cast<float *>(&buf[0][0]);
    int32_t * smem_i = reinterpret_cast<int32_t *>(smem_v + 16 * M);
    #pragma unroll
    for (int h = 0; h < H8; ++h) {
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v[h], off);
            const int   oi = __shfl_xor_sync(0xffffffffu, best_i[h], off);
            if (ov > best_v[h] || (ov == best_v[h] && oi < best_i[h])) { best_v[h] = ov; best_i[h] = oi; }
        }
        if ((lane & 3) == 0) {
            const int r_idx = h * 8 + row;
            smem_v[warp * M + r_idx] = best_v[h];
            smem_i[warp * M + r_idx] = best_i[h];
        }
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float bv = smem_v[threadIdx.x];
        int   bi = smem_i[threadIdx.x];
        for (int w = 1; w < p.warps; ++w) {
            const float ov = smem_v[w * M + threadIdx.x];
            const int   oi = smem_i[w * M + threadIdx.x];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ws_v[(size_t)threadIdx.x * gridDim.x + blockIdx.x] = bv;
        ws_i[(size_t)threadIdx.x * gridDim.x + blockIdx.x] = bi;
    }
}

// A block owns a complete quantization group for all 16 rows. Keep the
// gate and up accumulators in registers until both projections finish.
// Outputs must be disjoint from the input activations across all CTAs.
extern "C" __global__ void __launch_bounds__(1024, 1) w4a8_swiglu16(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* weights, const uint32_t* metadata, int width, int ff,
    int8_t* dst, half* dst_scale, float* dst_sum)
{
    __shared__ uint4 stages[3][256];
    __shared__ float values[16][256];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = 32 * blockIdx.x + warp;
    const int row = lane / 4, pair = (lane % 4) * 2;
    const int groups = width / 256;
    const uint4* input = reinterpret_cast<const uint4*>(codes);
    float gate[1][4] = {}, up[1][4] = {};
    uint4 lo, hi;
    uint2 meta;
    stage<16, true>(stages[0], input, groups, 0);
    if (groups > 1) stage<16, true>(stages[1], input, groups, 1);
    else cp_async_commit();

    #pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        uint4 a, b;
        uint2 scale;
        load_w_tile<true>(weights, metadata, col, groups, g, lane, pair, lo, hi, meta);
        cp_async_wait<1>();
        __syncthreads();
        if (g+2 < groups) stage<16, true>(stages[(g+2)%3], input, groups, g+2);
        else cp_async_commit();
        compute_tile_v<1>(gate, stages[g%3], lo, hi, meta, scales, sums, groups, g, lane, row);
        load_w_tile<true>(weights, metadata, col + ff/8, groups, g, lane, pair, a, b, scale);
        compute_tile_v<1>(up, stages[g%3], a, b, scale, scales, sums, groups, g, lane, row);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = gate[0][i];
        values[row + (i/2)*8][warp*8 + pair + (i&1)] = (x / (1.f + expf(-x))) * up[0][i];
    }
    __syncthreads();

    // Two warps per row. Each lane converts four consecutive columns.
    const int m = warp/2, j = threadIdx.x % 64;
    float v[4];
    float peak = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = values[m][4*j+i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    __shared__ float peaks[32];
    __shared__ int totals[32];
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    const half scale = __float2half_rn(fmaxf(fmaxf(peak, peaks[warp^1]) * (1.f/127.f), 0x1p-24f));
    const float inv = 1.f / __half2float(scale);
    const int group = m*(ff/256) + blockIdx.x;
    int total = 0;
    unsigned packed = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = max(-127, min(127, __float2int_rn(v[i]*inv)));
        packed |= unsigned(q & 255) << (8*i);
        total += q;
    }
    reinterpret_cast<unsigned*>(dst)[group*64+j] = packed;
    if (!j) dst_scale[group] = scale;
    total = __reduce_add_sync(0xffffffff, total);
    if (!lane) totals[warp] = total;
    __syncthreads();
    if (!j) dst_sum[group] = float(total + totals[warp+1]);
}

extern "C" __global__ void w4a8_imma(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    Args a{codes, scales, sums, reinterpret_cast<const uint32_t*>(packed), so, out, 16, n, k};
    __shared__ uint4 storage[3][256];
    // Dense small-K projections tag aligned K to keep the split kernel's
    // four consecutive partials, folded by one warp without a CTA exchange.
    if (k & 1) {
        a.k = k & ~1;
        persistent<16, true>(a, plan(n, 1), storage);
    } else {
        persistent<16, false>(a, plan(n, 1), storage);
    }
}

// M=16, N=4096, K=4096 or 12288. Eight warps per K partition.
// Both widths have a multiple of four groups. Fold the partial sums
// in the same order as the persistent verifier and single-row GEMV.
extern "C" __global__ void __launch_bounds__(1024, 1) w4a8_imma_4096(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    constexpr int Tiles = 8;
    constexpr int Threads = Tiles*32;
    __shared__ uint4 buf[2][4][256];
    const int tid = threadIdx.x%Threads;
    const int part = threadIdx.x/Threads;
    const int lane = tid%32, warp = tid/32;
    const int row = lane/4, pair = (lane%4)*2;
    const int col = blockIdx.x*Tiles + warp;
    const int groups = k/256, width = groups/4;
    const auto input = reinterpret_cast<const uint4*>(codes);
    float acc[1][4] = {};
    #pragma unroll 1
    for (int j = 0; j < width; ++j) {
        int g = part*width+j;
        uint4 lo, hi;
        uint2 meta;
        load_w_tile<false>(packed, so, col, groups, g, lane, pair, lo, hi, meta);
        int r = tid/16, v = tid%16;
        buf[j%2][part][swz(r, v)] = input[(r*groups+g)*16+v];
        __syncthreads();
        compute_tile_v<1>(acc, buf[j%2][part], lo, hi, meta, scales, sums, groups, g, lane, row);
    }
    __syncthreads();
    // All activation reads have finished. Reuse the same storage for partials.
    auto partial = reinterpret_cast<float4*>(buf);
    partial[threadIdx.x] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    __syncthreads();
    if (!part) {
        float4 t = partial[tid];
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            float4 v = partial[tid+i*Threads];
            t.x = __fadd_rn(t.x, v.x); t.y = __fadd_rn(t.y, v.y);
            t.z = __fadd_rn(t.z, v.z); t.w = __fadd_rn(t.w, v.w);
        }
        int base = row*n+col*8+pair;
        *reinterpret_cast<float2*>(out+base) = make_float2(t.x, t.y);
        *reinterpret_cast<float2*>(out+base+8*n) = make_float2(t.z, t.w);
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1) w4a8_imma_split(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    // Each half owns two consecutive span() chunks. For 26 groups the
    // baseline folds 7+7+7+5, so only the second half can finish early.
    const int groups = k >> 8, width = span(groups, true), steps = 2 * width;
    const int threads = blockDim.x / 2, second = threadIdx.x >= threads;
    const int tid = threadIdx.x - second * threads, warp = tid >> 5;
    const int lane = tid & 31, row = lane >> 2, pair = (lane & 3) * 2;
    const int start = second * steps;
    const Plan p = plan(n, 1);
    __shared__ union {
        uint4 a[2][3][256];
        float4 parts[2][512];
    } storage;
    auto copy = [&](int step) {
        const int g = start + step;
        if (g < groups) {
            for (int i = tid; i < 256; i += threads) {
                const int r = i >> 4, v = i & 15;
                const auto src = reinterpret_cast<const uint4*>(codes) + (r * groups + g) * 16 + v;
                const auto dst = storage.a[second][step % 3] + swz(r, v);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"(cvta_smem_u32(dst)), "l"(src) : "memory");
            }
        }
        cp_async_commit();
    };
    for (int job = blockIdx.x; job < p.tiles; job += gridDim.x) {
        const Tile work = tile(p, job);
        const int col = work.first + warp;
        const bool active = warp < work.count;
        float acc[1][4] = {}, first[4] = {};
        uint4 lo, hi;
        uint2 meta;
        copy(0);
        copy(1);
        if (active) load_w_tile(packed, so, col, groups, start, lane, pair, lo, hi, meta);
        #pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            cp_async_wait<1>();
            __syncthreads();
            if (step + 2 < steps) copy(step + 2);
            else cp_async_commit();
            const int g = start + step;
            if (active && g < groups) {
                const uint4 l = lo, h = hi;
                const uint2 m = meta;
                if (step + 1 < steps && g + 1 < groups)
                    load_w_tile(packed, so, col, groups, g+1, lane, pair, lo, hi, meta);
                compute_tile_v<1>(acc, storage.a[second][step % 3], l, h, m,
                                  scales, sums, groups, g, lane, row);
            }
            if (step + 1 == width) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    first[i] = acc[0][i];
                    acc[0][i] = 0.f;
                }
            }
        }
        // Retire the final ldmatrix readers before aliasing the stages.
        __syncthreads();
        if (second && active) {
            storage.parts[0][tid] = make_float4(first[0], first[1], first[2], first[3]);
            storage.parts[1][tid] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        }
        __syncthreads();
        if (!second && active) {
            const float4 a = storage.parts[0][tid], b = storage.parts[1][tid];
            const float p2[] = {a.x,a.y,a.z,a.w}, p3[] = {b.x,b.y,b.z,b.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                first[i] = __fadd_rn(__fadd_rn(__fadd_rn(first[i], acc[0][i]), p2[i]), p3[i]);
            const int off = row*n + col*8 + pair;
            *reinterpret_cast<float2*>(out + off) = make_float2(first[0], first[1]);
            *reinterpret_cast<float2*>(out + off + 8*n) = make_float2(first[2], first[3]);
        }
        __syncthreads();
    }
}

extern "C" __global__ void w4a8_persistent64_split(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k)
{
    // K is a multiple of 256. Its low byte is zero for the original
    // split64 path, 1/2 for regular/split32, or rows | softcap for a
    // shared vocabulary projection. The 16-row head stays independent.
    const int variant = k & 255;
    k &= ~255;
    __shared__ uint4 storage[2][64 * 16];
    Args a{codes, scales, sums, reinterpret_cast<const uint32_t*>(packed), so, out, 64, n, k};
    if (variant >= 32) {
        const int rows = variant & ~1;
        a.m = rows;
        // Layout: logits[rows][n], maxima[rows][grid], ids[rows][grid].
        float* maxima = out + rows*n;
        int* ids = reinterpret_cast<int*>(maxima + rows*gridDim.x);
        const float cap = (variant & 1) ? 20.f : 0.f;
        const float inv = 0.19611613513818404f / 20.f;
        const Plan p = plan((n+7)&~7, 2, 10);
        if (rows == 64) persistent_argmax<64, true>(a, p, inv, cap, maxima, ids, out, storage);
        else persistent_argmax<32, true>(a, p, inv, cap, maxima, ids, out, storage);
    } else if (variant == 1) persistent<32, false>(a, plan(n, 1, 10), storage);
    else if (variant == 2) persistent<32, true>(a, plan(n, 1, 10), storage);
    else persistent<64, true>(a, plan(n, 1, 10), storage);
}

extern "C" __global__ void lm_head_block(
    const int8_t* codes, const uint16_t* scales, const float* sums,
    const uint4* packed, const uint32_t* so, float* out, int n, int k, int* ids, int softcap, float* logits)
{
    Args a{codes, scales, sums, reinterpret_cast<const uint32_t*>(packed), so, nullptr, 16, n, k};
    __shared__ uint4 storage[3][256];
    if (softcap)
        persistent_argmax<16, true>(a, plan((n+7)&~7, 2), 0.19611613513818404f / 20.f, 20.f, out, ids, logits, storage);
    else
        persistent_argmax<16, false>(a, plan((n+7)&~7, 2), 0.f, 0.f, out, ids, logits, storage);
}

extern "C" __global__ void lm_head_reduce(
    const float* ws_vals,
    const int32_t* ws_ids,
    int n_chunks,
    int32_t* out_argmax)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float bv = -FLT_MAX;
    int   bi = 0x7fffffff;
    const size_t row_off = (size_t)m * n_chunks;
    for (int c = tid; c < n_chunks; c += 256) {
        const float v = ws_vals[row_off + c];
        const int   id = ws_ids[row_off + c];
        if (id >= 0 && id < 0x7fffffff && isfinite(v) && dev_better(v, id, bv, bi)) { bv = v; bi = id; }
    }
    head_warp_argmax(bv, bi);

    __shared__ float sv[8];
    __shared__ int   si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int   id = (lane < 8) ? si[lane] : 0x7fffffff;
        head_warp_argmax(v, id);
        if (lane == 0) out_argmax[m] = (id >= 0 && id < 0x7fffffff && isfinite(v)) ? id : -1;
    }
}

// Each prefill launch covers one row tile. Grid Y selects either one
// unpartitioned dot or four disjoint K partitions in engine scratch.
extern "C" __global__ void reduce_splitk(const float* partials, float* out, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = partials[i];
    #pragma unroll
    for (int j = 1; j < 4; ++j) v = __fadd_rn(v, partials[j * count + i]);
    out[i] = v;
}

// Permute the eight 16-byte vectors in each 128-byte B sector.
__device__ __forceinline__ int b_slot(int tile, int lane) {
    return tile * 32 + (lane ^ (lane >> 3));
}

// 64 prefill rows, staged half-groups of 128 codes.
extern "C" __global__ void w4a8_prefill64(
    const int8_t* a_q,
    const __half* a_scale_f16,
    const float* a_group_sum,
    const uint4* b_packed_u4,
    const uint32_t* b_so_u32,
    float* c_out,
    int M,
    int N,
    int K)
{
    const int split_k = gridDim.y;
    __shared__ uint4 smem_dyn[3072];
    constexpr int STAGE_A_U4 = 64 * 8;
    constexpr int STAGE_B_U4 = 16 * 32;
    constexpr int STAGE_U4   = STAGE_A_U4 + STAGE_B_U4;

    const int tid_cta = threadIdx.x;
    const int warp_id = tid_cta >> 5;
    const int wm      = warp_id >> 2;
    const int wn      = warp_id & 3;
    const int lane_id = tid_cta & 31;
    const int groupID = lane_id >> 2;
    const int tid     = lane_id & 3;

    const int nt_cta        = blockIdx.x * 16;
    const int nt_base       = nt_cta + wn * 4;

    constexpr int m_base = 0;
    const int wm_row_base   = wm * 32;
    const int n_tiles_total = N >> 3;
    const int num_groups    = K >> 8;

    const int sk = blockIdx.y;
    const int g_per = (num_groups + split_k - 1) / split_k;
    const int g_beg = sk * g_per;
    const int g_end = min(num_groups, g_beg + g_per);

    float acc[4][2][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            acc[ni][mt][0] = acc[ni][mt][1] = acc[ni][mt][2] = acc[ni][mt][3] = 0.0f;

    const int n_halves = (g_end - g_beg) * 2;
    if (n_halves > 0) {
        const uint4 * a_u4 = reinterpret_cast<const uint4 *>(a_q);
        const int K_u4 = K >> 4;

        auto load_stage_async = [&](int stage, int step) {
            uint4 * s_a = smem_dyn + stage * STAGE_U4;
            uint4 * s_b = s_a + STAGE_A_U4;
            const int g = g_beg + (step >> 1);
            const int h = step & 1;
            const size_t k_u4_off = (size_t)g * 16ULL + (size_t)h * 8ULL;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid_cta + it * 256;
                const int rm = idx >> 3;
                const int ck = idx & 7;
                const int gm = m_base + rm;
                const uint32_t saddr = cvta_smem_u32(&s_a[rm * 8 + (ck ^ (rm & 7))]);
                cp_async_cg_16(saddr, &a_u4[(size_t)(gm < M ? gm : 0) * K_u4 + k_u4_off + ck], gm < M);
            }
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int local_nt = warp_id + it * 8;
                const int nt = nt_cta + local_nt;
                const uint32_t saddr = cvta_smem_u32(&s_b[b_slot(local_nt, lane_id)]);
                const size_t tile_idx = (size_t)(nt < n_tiles_total ? nt : 0) * num_groups + g;
                cp_async_cg_16(saddr, &b_packed_u4[tile_idx * 64ULL + (size_t)h * 32ULL + lane_id], nt < n_tiles_total);
            }
            cp_async_commit();
        };

        load_stage_async(0, 0);
        if (n_halves > 1) {
            load_stage_async(1, 1);
        } else {
            cp_async_commit();
        }

        const int ld_r0 = wm_row_base + (lane_id & 15);
        const int ld_r1 = ld_r0 + 16;
        const int ld_c_hi = lane_id >> 4;
        const int m00 = m_base + wm_row_base + groupID;
        const int m01 = m00 + 8;
        const int m10 = m00 + 16;
        const int m11 = m10 + 8;

        int32_t i_acc[4][2][4];
        uint2 so_p_pref[4];
        int cur_stage = 0;

        for (int step = 0; step < n_halves; ++step) {
            cp_async_wait<1>();
            __syncthreads();

            const int nxt_step = step + 2;
            const int nxt_stage = (cur_stage + 2 >= 3) ? (cur_stage - 1) : (cur_stage + 2);
            if (nxt_step < n_halves) {
                load_stage_async(nxt_stage, nxt_step);
            } else {
                cp_async_commit();
            }

            const uint4 * s_a = smem_dyn + cur_stage * STAGE_U4;
            const uint4 * s_b = s_a + STAGE_A_U4;

            if ((step & 1) == 0) {
                const int g_cur = g_beg + (step >> 1);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nt = nt_base + ni;
                    so_p_pref[ni] = (nt < n_tiles_total)
                        ? __ldg(reinterpret_cast<const uint2 *>(&b_so_u32[((size_t)nt * num_groups + g_cur) * 8ULL + (tid * 2)]))
                        : make_uint2(0u, 0u);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        i_acc[ni][mt][0] = i_acc[ni][mt][1] = i_acc[ni][mt][2] = i_acc[ni][mt][3] = 0;
                }
            }

            uint4 wb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                wb[ni] = s_b[b_slot(wn * 4 + ni, lane_id)];
            }

            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const int c_raw = (kc << 1) | ld_c_hi;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                uint32_t a1_0, a1_1, a1_2, a1_3;
                ldmatrix_x4_u32(a0_0, a0_1, a0_2, a0_3, cvta_smem_u32(&s_a[ld_r0 * 8 + (c_raw ^ (ld_r0 & 7))]));
                ldmatrix_x4_u32(a1_0, a1_1, a1_2, a1_3, cvta_smem_u32(&s_a[ld_r1 * 8 + (c_raw ^ (ld_r1 & 7))]));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t w_raw = (kc == 0) ? wb[ni].x : (kc == 1) ? wb[ni].y : (kc == 2) ? wb[ni].z : wb[ni].w;
                    const uint32_t w_lo = w_raw & 0x0F0F0F0Fu;
                    const uint32_t w_hi = (w_raw >> 4) & 0x0F0F0F0Fu;
                    mma_m16n8k32_s8(i_acc[ni][0][0], i_acc[ni][0][1], i_acc[ni][0][2], i_acc[ni][0][3], a0_0, a0_1, a0_2, a0_3, w_lo, w_hi);
                    mma_m16n8k32_s8(i_acc[ni][1][0], i_acc[ni][1][1], i_acc[ni][1][2], i_acc[ni][1][3], a1_0, a1_1, a1_2, a1_3, w_lo, w_hi);
                }
            }

            if ((step & 1) == 1) {
                const int g = g_beg + (step >> 1);
                const float xs00 = (m00 < M) ? __ldg(&a_group_sum[(size_t)m00 * num_groups + g]) : 0.0f;
                const float xs01 = (m01 < M) ? __ldg(&a_group_sum[(size_t)m01 * num_groups + g]) : 0.0f;
                const float xs10 = (m10 < M) ? __ldg(&a_group_sum[(size_t)m10 * num_groups + g]) : 0.0f;
                const float xs11 = (m11 < M) ? __ldg(&a_group_sum[(size_t)m11 * num_groups + g]) : 0.0f;
                const float gs00 = (m00 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m00 * num_groups + g])) : 0.0f;
                const float gs01 = (m01 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m01 * num_groups + g])) : 0.0f;
                const float gs10 = (m10 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m10 * num_groups + g])) : 0.0f;
                const float gs11 = (m11 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m11 * num_groups + g])) : 0.0f;

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nt = nt_base + ni;
                    if (nt < n_tiles_total) {
                        const uint2 so_p = so_p_pref[ni];
                        const float2 so0 = unpack_so_f16x2(so_p.x);
                        const float2 so1 = unpack_so_f16x2(so_p.y);
                        acc[ni][0][0] = fmaf(so0.x * gs00, fmaf(so0.y, xs00, (float)i_acc[ni][0][0]), acc[ni][0][0]);
                        acc[ni][0][1] = fmaf(so1.x * gs00, fmaf(so1.y, xs00, (float)i_acc[ni][0][1]), acc[ni][0][1]);
                        acc[ni][0][2] = fmaf(so0.x * gs01, fmaf(so0.y, xs01, (float)i_acc[ni][0][2]), acc[ni][0][2]);
                        acc[ni][0][3] = fmaf(so1.x * gs01, fmaf(so1.y, xs01, (float)i_acc[ni][0][3]), acc[ni][0][3]);
                        acc[ni][1][0] = fmaf(so0.x * gs10, fmaf(so0.y, xs10, (float)i_acc[ni][1][0]), acc[ni][1][0]);
                        acc[ni][1][1] = fmaf(so1.x * gs10, fmaf(so1.y, xs10, (float)i_acc[ni][1][1]), acc[ni][1][1]);
                        acc[ni][1][2] = fmaf(so0.x * gs11, fmaf(so0.y, xs11, (float)i_acc[ni][1][2]), acc[ni][1][2]);
                        acc[ni][1][3] = fmaf(so1.x * gs11, fmaf(so1.y, xs11, (float)i_acc[ni][1][3]), acc[ni][1][3]);
                    }
                }
            }
            cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        }
        cp_async_wait<0>();
    }

    float * dst = c_out + size_t(sk) * M * N;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int nt = nt_base + ni;
        if (nt < n_tiles_total) {
            const int ncol = (nt << 3) + (tid << 1);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = m_base + wm_row_base + mt * 16 + groupID;
                const int m1 = m0 + 8;
                if (m0 < M) *reinterpret_cast<float2 *>(dst + (size_t)m0 * N + ncol) = make_float2(acc[ni][mt][0], acc[ni][mt][1]);
                if (m1 < M) *reinterpret_cast<float2 *>(dst + (size_t)m1 * N + ncol) = make_float2(acc[ni][mt][2], acc[ni][mt][3]);
            }
        }
    }
}

// Three half-groups of 128 codes, 20 KiB each.
extern "C" __global__ void w4a8_prefill128(
    const int8_t* a_q,
    const __half* a_scale_f16,
    const float* a_group_sum,
    const uint4* b_packed_u4,
    const uint32_t* b_so_u32,
    float* c_out,
    int M,
    int N,
    int K)
{
    const int split_k = gridDim.y;
    extern __shared__ uint4 smem_dyn[];
    constexpr int STAGE_A_U4 = 128 * 8;
    constexpr int STAGE_B_U4 = 8 * 32;
    constexpr int STAGE_U4   = STAGE_A_U4 + STAGE_B_U4;

    const int tid_cta = threadIdx.x;
    const int warp_id = tid_cta >> 5;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int lane_id = tid_cta & 31;
    const int groupID = lane_id >> 2;
    const int tid     = lane_id & 3;

    const int nt_cta        = blockIdx.x * 8;
    const int nt_base       = nt_cta + wn * 4;
    constexpr int m_base = 0;
    const int wm_row_base   = wm * 32;
    const int n_tiles_total = N >> 3;
    const int num_groups    = K >> 8;

    const int sk = blockIdx.y;
    const int g_per = (num_groups + split_k - 1) / split_k;
    const int g_beg = sk * g_per;
    const int g_end = min(num_groups, g_beg + g_per);

    float acc[4][2][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            acc[ni][mt][0] = acc[ni][mt][1] = acc[ni][mt][2] = acc[ni][mt][3] = 0.0f;

    const int n_halves = (g_end - g_beg) * 2;
    if (n_halves > 0) {
        const uint4 * a_u4 = reinterpret_cast<const uint4 *>(a_q);
        const int K_u4 = K >> 4;

        auto load_stage_async = [&](int stage, int step) {
            uint4 * s_a = smem_dyn + stage * STAGE_U4;
            uint4 * s_b = s_a + STAGE_A_U4;
            const int g = g_beg + (step >> 1);
            const int h = step & 1;
            const size_t k_u4_off = (size_t)g * 16ULL + (size_t)h * 8ULL;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid_cta + it * 256;
                const int rm = idx >> 3;
                const int ck = idx & 7;
                const int gm = m_base + rm;
                const uint32_t saddr = cvta_smem_u32(&s_a[rm * 8 + (ck ^ (rm & 7))]);
                cp_async_cg_16(saddr, &a_u4[(size_t)(gm < M ? gm : 0) * K_u4 + k_u4_off + ck], gm < M);
            }
            {
                const int nt = nt_cta + warp_id;
                const uint32_t saddr = cvta_smem_u32(&s_b[b_slot(warp_id, lane_id)]);
                const size_t tile_idx = (size_t)(nt < n_tiles_total ? nt : 0) * num_groups + g;
                cp_async_cg_16(saddr, &b_packed_u4[tile_idx * 64ULL + (size_t)h * 32ULL + lane_id], nt < n_tiles_total);
            }
            cp_async_commit();
        };

        load_stage_async(0, 0);
        load_stage_async(1, 1);

        const int ld_r0 = wm_row_base + (lane_id & 15);
        const int ld_r1 = ld_r0 + 16;
        const int ld_c_hi = lane_id >> 4;
        const int m00 = m_base + wm_row_base + groupID;
        const int m01 = m00 + 8;
        const int m10 = m00 + 16;
        const int m11 = m10 + 8;

        int32_t i_acc[4][2][4];
        uint2 so_p_pref[4];

        for (int step = 0; step < n_halves; ++step) {
            const int cur = step % 3;
            cp_async_wait<1>();
            __syncthreads();
            if (step + 2 < n_halves) load_stage_async((step + 2) % 3, step + 2);
            else cp_async_commit();

            const uint4 * s_a = smem_dyn + cur * STAGE_U4;
            const uint4 * s_b = s_a + STAGE_A_U4;

            if ((step & 1) == 0) {
                const int g_cur = g_beg + (step >> 1);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nt = nt_base + ni;
                    so_p_pref[ni] = (nt < n_tiles_total)
                        ? __ldg(reinterpret_cast<const uint2 *>(&b_so_u32[((size_t)nt * num_groups + g_cur) * 8ULL + (tid * 2)]))
                        : make_uint2(0u, 0u);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        i_acc[ni][mt][0] = i_acc[ni][mt][1] = i_acc[ni][mt][2] = i_acc[ni][mt][3] = 0;
                }
            }

            uint4 wb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                wb[ni] = s_b[b_slot(wn * 4 + ni, lane_id)];
            }

            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const int c_raw = (kc << 1) | ld_c_hi;
                uint32_t a0_0, a0_1, a0_2, a0_3;
                uint32_t a1_0, a1_1, a1_2, a1_3;
                ldmatrix_x4_u32(a0_0, a0_1, a0_2, a0_3, cvta_smem_u32(&s_a[ld_r0 * 8 + (c_raw ^ (ld_r0 & 7))]));
                ldmatrix_x4_u32(a1_0, a1_1, a1_2, a1_3, cvta_smem_u32(&s_a[ld_r1 * 8 + (c_raw ^ (ld_r1 & 7))]));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t w_raw = (kc == 0) ? wb[ni].x : (kc == 1) ? wb[ni].y : (kc == 2) ? wb[ni].z : wb[ni].w;
                    const uint32_t w_lo = w_raw & 0x0F0F0F0Fu;
                    const uint32_t w_hi = (w_raw >> 4) & 0x0F0F0F0Fu;
                    mma_m16n8k32_s8(i_acc[ni][0][0], i_acc[ni][0][1], i_acc[ni][0][2], i_acc[ni][0][3], a0_0, a0_1, a0_2, a0_3, w_lo, w_hi);
                    mma_m16n8k32_s8(i_acc[ni][1][0], i_acc[ni][1][1], i_acc[ni][1][2], i_acc[ni][1][3], a1_0, a1_1, a1_2, a1_3, w_lo, w_hi);
                }
            }

            if ((step & 1) == 1) {
                const int g = g_beg + (step >> 1);
                const float xs00 = (m00 < M) ? __ldg(&a_group_sum[(size_t)m00 * num_groups + g]) : 0.0f;
                const float xs01 = (m01 < M) ? __ldg(&a_group_sum[(size_t)m01 * num_groups + g]) : 0.0f;
                const float xs10 = (m10 < M) ? __ldg(&a_group_sum[(size_t)m10 * num_groups + g]) : 0.0f;
                const float xs11 = (m11 < M) ? __ldg(&a_group_sum[(size_t)m11 * num_groups + g]) : 0.0f;
                const float gs00 = (m00 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m00 * num_groups + g])) : 0.0f;
                const float gs01 = (m01 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m01 * num_groups + g])) : 0.0f;
                const float gs10 = (m10 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m10 * num_groups + g])) : 0.0f;
                const float gs11 = (m11 < M) ? __half2float(__ldg(&a_scale_f16[(size_t)m11 * num_groups + g])) : 0.0f;

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nt = nt_base + ni;
                    if (nt < n_tiles_total) {
                        const uint2 so_p = so_p_pref[ni];
                        const float2 so0 = unpack_so_f16x2(so_p.x);
                        const float2 so1 = unpack_so_f16x2(so_p.y);
                        acc[ni][0][0] = fmaf(so0.x * gs00, fmaf(so0.y, xs00, (float)i_acc[ni][0][0]), acc[ni][0][0]);
                        acc[ni][0][1] = fmaf(so1.x * gs00, fmaf(so1.y, xs00, (float)i_acc[ni][0][1]), acc[ni][0][1]);
                        acc[ni][0][2] = fmaf(so0.x * gs01, fmaf(so0.y, xs01, (float)i_acc[ni][0][2]), acc[ni][0][2]);
                        acc[ni][0][3] = fmaf(so1.x * gs01, fmaf(so1.y, xs01, (float)i_acc[ni][0][3]), acc[ni][0][3]);
                        acc[ni][1][0] = fmaf(so0.x * gs10, fmaf(so0.y, xs10, (float)i_acc[ni][1][0]), acc[ni][1][0]);
                        acc[ni][1][1] = fmaf(so1.x * gs10, fmaf(so1.y, xs10, (float)i_acc[ni][1][1]), acc[ni][1][1]);
                        acc[ni][1][2] = fmaf(so0.x * gs11, fmaf(so0.y, xs11, (float)i_acc[ni][1][2]), acc[ni][1][2]);
                        acc[ni][1][3] = fmaf(so1.x * gs11, fmaf(so1.y, xs11, (float)i_acc[ni][1][3]), acc[ni][1][3]);
                    }
                }
            }
        }
    }

    float * dst = c_out + size_t(sk) * M * N;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int nt = nt_base + ni;
        if (nt < n_tiles_total) {
            const int ncol = (nt << 3) + (tid << 1);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = m_base + wm_row_base + mt * 16 + groupID;
                const int m1 = m0 + 8;
                if (m0 < M) *reinterpret_cast<float2 *>(dst + (size_t)m0 * N + ncol) = make_float2(acc[ni][mt][0], acc[ni][mt][1]);
                if (m1 < M) *reinterpret_cast<float2 *>(dst + (size_t)m1 * N + ncol) = make_float2(acc[ni][mt][2], acc[ni][mt][3]);
            }
        }
    }
}

// Draft top 16. Each chunk retains 16 candidates per row.
__device__ __forceinline__ bool dev_worse(float v, int id, float wv, int wi) {
    return (v < wv) || (v == wv && id > wi);
}

__device__ __forceinline__ float2 head_unpack_so(uint32_t packed) {
    __half2 h2 = *reinterpret_cast<const __half2 *>(&packed);
    return __half22float2(h2);
}

__device__ __forceinline__ void head_mma_m16n8k32_s8(
    int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern "C" __global__ void draft_top16(
    const int8_t* a_q,
    const __half* a_scale_f16,
    const float* a_group_sum,
    const uint4* b_packed_u4,
    const uint32_t* b_so_u32,
    int M,
    int N,
    int K,
    float* out_vals,
    int32_t* out_ids)
{
    __shared__ uint4   smem_a[2][16][17];
    __shared__ float   s_top_v[16][16];
    __shared__ int32_t s_top_i[16][16];
    __shared__ float   s_min_v[16];
    __shared__ int32_t s_min_i[16];
    __shared__ int32_t s_min_slot[16];
    __shared__ float   s_tile_v[16][65];

    const int tid_cta = threadIdx.x;
    const int warp_id = tid_cta >> 5;
    const int lane_id = tid_cta & 31;
    const int groupID = lane_id >> 2;
    const int tid     = lane_id & 3;
    const int m0 = groupID;
    const int m1 = groupID + 8;

    for (int idx = tid_cta; idx < 256; idx += 128) {
        s_top_v[idx >> 4][idx & 15] = -FLT_MAX;
        s_top_i[idx >> 4][idx & 15] = -1;
    }
    if (tid_cta < 16) {
        s_min_v[tid_cta] = -FLT_MAX;
        s_min_i[tid_cta] = 0x7fffffff;
        s_min_slot[tid_cta] = 0;
    }
    __syncthreads();

    const int n_tiles_total = N >> 3;
    const int n_blocks = (N + 63) >> 6;
    const int num_groups = K >> 8;
    const uint4 * a_u4 = reinterpret_cast<const uint4 *>(a_q);
    const int K_u4 = K >> 4;

    auto load_a_stage = [&](int stage, int g) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid_cta + it * 128;
            const int rm = idx >> 4;
            const int ck = idx & 15;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (rm < M) val = __ldg(&a_u4[(size_t)rm * K_u4 + (size_t)g * 16ULL + ck]);
            smem_a[stage][rm][ck] = val;
        }
    };

    for (int blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        const int nt0 = blk * 8 + warp_id * 2;
        const int nt1 = nt0 + 1;
        const bool has0 = (nt0 < n_tiles_total);
        const bool has1 = (nt1 < n_tiles_total);

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

        const size_t tb0 = (size_t)nt0 * num_groups;
        const size_t tb1 = (size_t)nt1 * num_groups;
        uint4 b0_lo = make_uint4(0u, 0u, 0u, 0u), b0_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 b1_lo = make_uint4(0u, 0u, 0u, 0u), b1_hi = make_uint4(0u, 0u, 0u, 0u);
        uint2 so0_pair = make_uint2(0u, 0u), so1_pair = make_uint2(0u, 0u);

        if (has0) {
            const size_t off = tb0 * 64ULL + lane_id;
            b0_lo = __ldcs(&b_packed_u4[off]);
            b0_hi = __ldcs(&b_packed_u4[off + 32ULL]);
            so0_pair = __ldcs(reinterpret_cast<const uint2 *>(&b_so_u32[tb0 * 8ULL + (tid * 2)]));
        }
        if (has1) {
            const size_t off = tb1 * 64ULL + lane_id;
            b1_lo = __ldcs(&b_packed_u4[off]);
            b1_hi = __ldcs(&b_packed_u4[off + 32ULL]);
            so1_pair = __ldcs(reinterpret_cast<const uint2 *>(&b_so_u32[tb1 * 8ULL + (tid * 2)]));
        }
        load_a_stage(0, 0);
        __syncthreads();

        #pragma unroll 1
        for (int g = 0; g < num_groups; ++g) {
            const int cur = g & 1;
            const int nxt = cur ^ 1;
            uint4 nb0_lo = make_uint4(0u, 0u, 0u, 0u), nb0_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 nb1_lo = make_uint4(0u, 0u, 0u, 0u), nb1_hi = make_uint4(0u, 0u, 0u, 0u);
            uint2 nso0_pair = make_uint2(0u, 0u), nso1_pair = make_uint2(0u, 0u);

            if (g + 1 < num_groups) {
                load_a_stage(nxt, g + 1);
                if (has0) {
                    const size_t off = (tb0 + g + 1) * 64ULL + lane_id;
                    nb0_lo = __ldcs(&b_packed_u4[off]);
                    nb0_hi = __ldcs(&b_packed_u4[off + 32ULL]);
                    nso0_pair = __ldcs(reinterpret_cast<const uint2 *>(&b_so_u32[(tb0 + g + 1) * 8ULL + (tid * 2)]));
                }
                if (has1) {
                    const size_t off = (tb1 + g + 1) * 64ULL + lane_id;
                    nb1_lo = __ldcs(&b_packed_u4[off]);
                    nb1_hi = __ldcs(&b_packed_u4[off + 32ULL]);
                    nso1_pair = __ldcs(reinterpret_cast<const uint2 *>(&b_so_u32[(tb1 + g + 1) * 8ULL + (tid * 2)]));
                }
            }

            const uint32_t * a_row0 = reinterpret_cast<const uint32_t *>(&smem_a[cur][groupID][0]);
            const uint32_t * a_row1 = reinterpret_cast<const uint32_t *>(&smem_a[cur][groupID + 8][0]);

            int32_t i0_0 = 0, i0_1 = 0, i0_2 = 0, i0_3 = 0;
            int32_t i1_0 = 0, i1_1 = 0, i1_2 = 0, i1_3 = 0;
            const uint32_t w0[8] = {b0_lo.x, b0_lo.y, b0_lo.z, b0_lo.w, b0_hi.x, b0_hi.y, b0_hi.z, b0_hi.w};
            const uint32_t w1[8] = {b1_lo.x, b1_lo.y, b1_lo.z, b1_lo.w, b1_hi.x, b1_hi.y, b1_hi.z, b1_hi.w};

            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const uint32_t a0 = a_row0[(kc << 3) + tid];
                const uint32_t a1 = a_row1[(kc << 3) + tid];
                const uint32_t a2 = a_row0[(kc << 3) + 4 + tid];
                const uint32_t a3 = a_row1[(kc << 3) + 4 + tid];
                const uint32_t wb0 = w0[kc];
                const uint32_t wb1 = w1[kc];
                head_mma_m16n8k32_s8(i0_0, i0_1, i0_2, i0_3, a0, a1, a2, a3, wb0 & 0x0F0F0F0Fu, (wb0 >> 4) & 0x0F0F0F0Fu);
                head_mma_m16n8k32_s8(i1_0, i1_1, i1_2, i1_3, a0, a1, a2, a3, wb1 & 0x0F0F0F0Fu, (wb1 >> 4) & 0x0F0F0F0Fu);
            }

            const size_t mg0 = (size_t)m0 * num_groups + g;
            const size_t mg1 = (size_t)m1 * num_groups + g;
            const float xsum0 = (m0 < M) ? __ldg(&a_group_sum[mg0]) : 0.0f;
            const float xsum1 = (m1 < M) ? __ldg(&a_group_sum[mg1]) : 0.0f;
            const float gsc0  = (m0 < M) ? __half2float(__ldg(&a_scale_f16[mg0])) : 0.0f;
            const float gsc1  = (m1 < M) ? __half2float(__ldg(&a_scale_f16[mg1])) : 0.0f;

            if (has0) {
                const float2 so0 = head_unpack_so(so0_pair.x);
                const float2 so1 = head_unpack_so(so0_pair.y);
                a0_0 = fmaf(so0.x * gsc0, fmaf(so0.y, xsum0, (float)i0_0), a0_0);
                a0_1 = fmaf(so1.x * gsc0, fmaf(so1.y, xsum0, (float)i0_1), a0_1);
                a0_2 = fmaf(so0.x * gsc1, fmaf(so0.y, xsum1, (float)i0_2), a0_2);
                a0_3 = fmaf(so1.x * gsc1, fmaf(so1.y, xsum1, (float)i0_3), a0_3);
            }
            if (has1) {
                const float2 so0 = head_unpack_so(so1_pair.x);
                const float2 so1 = head_unpack_so(so1_pair.y);
                a1_0 = fmaf(so0.x * gsc0, fmaf(so0.y, xsum0, (float)i1_0), a1_0);
                a1_1 = fmaf(so1.x * gsc0, fmaf(so1.y, xsum0, (float)i1_1), a1_1);
                a1_2 = fmaf(so0.x * gsc1, fmaf(so0.y, xsum1, (float)i1_2), a1_2);
                a1_3 = fmaf(so1.x * gsc1, fmaf(so1.y, xsum1, (float)i1_3), a1_3);
            }

            b0_lo = nb0_lo; b0_hi = nb0_hi; so0_pair = nso0_pair;
            b1_lo = nb1_lo; b1_hi = nb1_hi; so1_pair = nso1_pair;
            __syncthreads();
        }

        bool any_hit = false;
        if (has0) {
            if (m0 < M && (a0_0 >= s_min_v[m0] || a0_1 >= s_min_v[m0])) any_hit = true;
            if (m1 < M && (a0_2 >= s_min_v[m1] || a0_3 >= s_min_v[m1])) any_hit = true;
        }
        if (has1) {
            if (m0 < M && (a1_0 >= s_min_v[m0] || a1_1 >= s_min_v[m0])) any_hit = true;
            if (m1 < M && (a1_2 >= s_min_v[m1] || a1_3 >= s_min_v[m1])) any_hit = true;
        }
        if (__syncthreads_or(any_hit)) {
            const int c0 = warp_id * 16 + (tid << 1);
            const int c1 = c0 + 8;
            if (m0 < M) {
                s_tile_v[m0][c0]     = has0 ? a0_0 : -FLT_MAX;
                s_tile_v[m0][c0 + 1] = has0 ? a0_1 : -FLT_MAX;
                s_tile_v[m0][c1]     = has1 ? a1_0 : -FLT_MAX;
                s_tile_v[m0][c1 + 1] = has1 ? a1_1 : -FLT_MAX;
            }
            if (m1 < M) {
                s_tile_v[m1][c0]     = has0 ? a0_2 : -FLT_MAX;
                s_tile_v[m1][c0 + 1] = has0 ? a0_3 : -FLT_MAX;
                s_tile_v[m1][c1]     = has1 ? a1_2 : -FLT_MAX;
                s_tile_v[m1][c1 + 1] = has1 ? a1_3 : -FLT_MAX;
            }
            __syncthreads();

            if (tid_cta < M) {
                const int r = tid_cta;
                const int col_base = blk << 6;
                const int col_lim = min(64, N - col_base);
                float   mv = s_min_v[r];
                int32_t mi = s_min_i[r];
                int32_t ms = s_min_slot[r];
                for (int c = 0; c < col_lim; ++c) {
                    const float v = s_tile_v[r][c];
                    const int32_t col = col_base + c;
                    if (dev_better(v, col, mv, mi)) {
                        s_top_v[r][ms] = v;
                        s_top_i[r][ms] = col;
                        ms = 0;
                        mv = s_top_v[r][0];
                        mi = (s_top_i[r][0] < 0) ? 0x7fffffff : s_top_i[r][0];
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) {
                            const int32_t kid = (s_top_i[r][k] < 0) ? 0x7fffffff : s_top_i[r][k];
                            if (dev_worse(s_top_v[r][k], kid, mv, mi)) {
                                ms = k;
                                mv = s_top_v[r][k];
                                mi = kid;
                            }
                        }
                    }
                }
                s_min_v[r] = mv;
                s_min_i[r] = mi;
                s_min_slot[r] = ms;
            }
            __syncthreads();
        }
    }

    const int n_chunks = gridDim.x;
    for (int idx = tid_cta; idx < M * 16; idx += 128) {
        const int r = idx >> 4;
        const int k = idx & 15;
        const size_t o = ((size_t)r * n_chunks + blockIdx.x) * 16ULL + k;
        out_vals[o] = s_top_v[r][k];
        out_ids[o]  = s_top_i[r][k];
    }
}
extern "C" __global__ void draft_top16_reduce(
    const float* in_vals,
    const int32_t* in_ids,
    int n_chunks,
    int32_t* cand_ids,
    float* cand_unary)
{
    const int pos = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = n_chunks * 16;
    const float * iv = in_vals + (size_t)pos * total;
    const int32_t * ii = in_ids + (size_t)pos * total;

    constexpr int MAX_REG = 12;
    float   rv[MAX_REG];
    int32_t ri[MAX_REG];
    // Constant indices let CUDA 12 keep both candidate arrays in registers.
    #pragma unroll
    for (int r = 0; r < MAX_REG; ++r) {
        const int s = tid + 256 * r;
        rv[r] = s < total ? iv[s] : -FLT_MAX;
        ri[r] = s < total ? ii[s] : -1;
    }

    __shared__ float   smem_v[8];
    __shared__ int32_t smem_i[8];
    __shared__ int32_t picked_id;

    for (int k = 0; k < 16; ++k) {
        float best_v = -FLT_MAX;
        int   best_i = 0x7fffffff;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            if (ri[r] >= 0 && dev_better(rv[r], ri[r], best_v, best_i)) {
                best_v = rv[r];
                best_i = ri[r];
            }
        }
        head_warp_argmax(best_v, best_i);
        if (lane == 0) { smem_v[wid] = best_v; smem_i[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? smem_v[lane] : -FLT_MAX;
            int   id = (lane < 8) ? smem_i[lane] : 0x7fffffff;
            head_warp_argmax(v, id);
            if (lane == 0) {
                picked_id = id;
                cand_ids[(size_t)pos * 16 + k] = (id == 0x7fffffff) ? 0 : id;
                cand_unary[(size_t)pos * 16 + k] = v;
            }
        }
        __syncthreads();
        const int pid = picked_id;
        bool removed = false;
        #pragma unroll
        for (int r = 0; r < MAX_REG; ++r) {
            if (!removed && ri[r] == pid) { ri[r] = -1; removed = true; }
        }
    }
}
