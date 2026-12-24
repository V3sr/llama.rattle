#include <cuda_fp16.h>
#include <math.h>

// First four fields retain the step ABI. Only tree graphs read the tail.
struct TreeStep {
    int anchor, pos, ring, live;
    unsigned char depth[64], parent[64];
    unsigned long long anc_mask[64];
};
static_assert(sizeof(TreeStep) == 656, "TreeStep ABI");

struct CacheLayer {
    uint4 *k, *v;
    int kv, window;
};
static_assert(sizeof(CacheLayer) == 24, "CacheLayer ABI");

// Each CTA owns one layer. A lane copies the same columns for every
// row, in increasing path order. Earlier destinations never overlap a
// later source, even across a ring wrap (64 spare slots).
extern "C" __global__ void compact_tree_all(const TreeStep* tree, const CacheLayer* layers)
{
    const unsigned char* path = reinterpret_cast<const unsigned char*>(tree + 1);
    if (tree->live <= 1 || path[tree->live-1] == tree->live-1) return;
    const CacheLayer layer = layers[blockIdx.x];
    const int vectors = layer.kv * 16, window = layer.window;
    for (int col = threadIdx.x; col < vectors; col += blockDim.x) {
        for (int i = 1; i < tree->live; ++i) {
            const int src = path[i];
            if (src == i) continue;
            const int from = window ? (tree->ring+src)%(window+64) : tree->pos+src;
            const int to = window ? (tree->ring+i)%(window+64) : tree->pos+i;
            const size_t dst = size_t(to)*vectors+col, source = size_t(from)*vectors+col;
            layer.k[dst] = layer.k[source];
            layer.v[dst] = layer.v[source];
        }
    }
}

// grid (heads + 2*kv, rows), 64 lanes per NeoX pair group. step =
// [anchor, position, ring slot]. mode 0 target, 1 noise, 2 accepted context injection.
// A nonzero window uses a ring with 64 spare slots for speculative writes.
extern "C" __global__ void qk_norm_rope_kv_store(
    const float* x, const float* qw, const float* kw, const int* step,
    half* q, half* k, half* v, int heads, int kv, int mode, int window,
    float eps, double theta, int hybrid, const int* valid, float2* rotation)
{
    int b = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    if (valid && r >= *valid) return;
    const bool tree = mode >= 4;
    mode &= 3;
    const int pos = step[1] + (tree ? reinterpret_cast<const TreeStep*>(step)->depth[r] : r);
    int slot = mode == 1 ? r : (window ? (step[2] + r) % (window + 64) : step[1]+r);
    int stride = heads + 2*kv + (hybrid ? heads : 0);
    const float* in = x + (r*stride + b)*128;
    bool query = b < heads;
    size_t base = (size_t(slot)*kv + (b-heads)%kv)*128;
    if (b >= heads + kv) {
        v[base+i] = in[i];
        v[base+i+64] = in[i+64];
        return;
    }
    float a = in[i], c = in[i+64];
    const float* w = query ? qw : kw;
    if (w || hybrid) {
        __shared__ float norm[2];
        float t = a*a + c*c;
        for (int j = 16; j; j >>= 1) t += __shfl_xor_sync(0xffffffff, t, j);
        if (!(i%32)) norm[i/32] = t;
        __syncthreads();
        float s = rsqrtf((norm[0]+norm[1])/128.f + eps);
        if (hybrid && query) s *= 3.87f;
        a = a * s * (w ? w[i] : 1.f);
        c = c * s * (w ? w[i+64] : 1.f);
    }
    float sn = 0, cs = 1;
    // Layer zero writes one pair per live row and frequency. Later layers
    // in the same pass read it in stream order. Zero skips rotation.
    if (theta < 0) {
        const float2 pair = rotation[r*64+i];
        sn = pair.x;
        cs = pair.y;
    } else if (theta > 0) {
        double angle = pos * pow(theta, -double(i)/64);
        if (window) {
            sincosf(float(angle), &sn, &cs);
        } else {
            double sd, cd;
            sincos(angle, &sd, &cd);
            sn = float(sd);
            cs = float(cd);
        }
        if (b == 0) rotation[r*64+i] = make_float2(sn, cs);
    }
    half* dst = query ? q + (r*heads+b)*128 : k + base;
    dst[i] = hybrid ? fmaf(a, cs, -c*sn) : a*cs - c*sn;
    dst[i+64] = hybrid ? fmaf(c, cs, a*sn) : c*cs + a*sn;
}

// One warp per query head. The four interleaved online softmax states
// retain the reduction order of the four-warp implementation. Adjacent
// warps share a 256-element activation quantization group.
// Each CTA runs exactly one of the three attention variants. Overlay
// their shared workspaces to preserve prefill occupancy on Ampere.
union AttentionScratch {
    struct {
        uint2 ks[16][32], vs[16][32];
        int peaks[16], totals[16];
    } grouped;
    struct {
        float maxima[2][4], normalizers[2][4], parts[2][4][128];
        int reduction[8];
    } direct;
};
static_assert(sizeof(AttentionScratch) == 8320, "attention scratch size");

__device__ __forceinline__ void grouped_direct(AttentionScratch& scratch,
    const half* q, const half* k, const half* v, const half* noise_k,
    const half* noise_v, int pos, int rows, int heads, int kv, float scale,
    const float* gates, int stride, int8_t* codes, half* scales, float* sums)
{
    constexpr int tile = 16;
    auto& ks = scratch.grouped.ks;
    auto& vs = scratch.grouped.vs;
    auto& peaks = scratch.grouped.peaks;
    auto& totals = scratch.grouped.totals;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int row = blockIdx.y, g = blockIdx.x, h = g*(heads/kv)+warp;
    const int id = row*heads+h;
    const int end = pos+(noise_k ? rows : row+1);
    const float2 q0 = __half22float2(reinterpret_cast<const half2*>(q)[id*64+2*lane]);
    const float2 q1 = __half22float2(reinterpret_cast<const half2*>(q)[id*64+2*lane+1]);
    float peak[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, mass[4] = {}, acc[4][4] = {};
    for (int start=0; start<end; start+=tile) {
        const int count = min(tile,end-start);
        for (int r=warp; r<count; r+=blockDim.x/32) {
            const int t = start+r;
            const bool noise = noise_k && t>=pos;
            const size_t off = (size_t(noise ? t-pos : t)*kv+g)*32+lane;
            ks[r][lane] = reinterpret_cast<const uint2*>(noise ? noise_k : k)[off];
            vs[r][lane] = reinterpret_cast<const uint2*>(noise ? noise_v : v)[off];
        }
        __syncthreads();
        #pragma unroll 1
        for (int r=0; r<count; r+=4) {
            #pragma unroll
            for (int j=0; j<4; ++j) {
                if (r+j>=count) continue;
                uint2 key = ks[r+j][lane], val = vs[r+j][lane];
                float2 k0 = __half22float2(*reinterpret_cast<half2*>(&key.x));
                float2 k1 = __half22float2(*reinterpret_cast<half2*>(&key.y));
                float2 v0 = __half22float2(*reinterpret_cast<half2*>(&val.x));
                float2 v1 = __half22float2(*reinterpret_cast<half2*>(&val.y));
                float dot = fmaf(q0.x,k0.x,q0.y*k0.y);
                dot = fmaf(q1.x,k1.x,dot);
                dot = fmaf(q1.y,k1.y,dot);
                for (int d=16; d; d/=2) dot += __shfl_xor_sync(0xffffffff,dot,d);
                float score = dot*scale, next = fmaxf(peak[j],score);
                float a = __expf(peak[j]-next), b = __expf(score-next);
                peak[j] = next;
                mass[j] = fmaf(mass[j],a,b);
                acc[j][0] = fmaf(acc[j][0],a,b*v0.x);
                acc[j][1] = fmaf(acc[j][1],a,b*v0.y);
                acc[j][2] = fmaf(acc[j][2],a,b*v1.x);
                acc[j][3] = fmaf(acc[j][3],a,b*v1.y);
            }
        }
        __syncthreads();
    }
    float hi = fmaxf(fmaxf(peak[0],peak[1]),fmaxf(peak[2],peak[3]));
    float val[4] = {}, den = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        if (mass[j]>0) {
            float w = __expf(peak[j]-hi);
            den = fmaf(mass[j],w,den);
            #pragma unroll
            for (int i=0; i<4; ++i) val[i] = fmaf(acc[j][i],w,val[i]);
        }
    }
    int maximum = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        val[i] *= den>0 ? 1.f/den : 0.f;
        if (gates) val[i] /= 1.f+expf(-gates[(row+1)*stride-heads*128+h*128+lane*4+i]);
        maximum = max(maximum,__float_as_int(fabsf(val[i])));
    }
    maximum = __reduce_max_sync(0xffffffff,maximum);
    if (!lane) peaks[warp] = maximum;
    __syncthreads();
    const float maxval = __int_as_float(max(maximum,peaks[warp^1]));
    const half sc = __float2half_rn(fmaxf(maxval*(1.f/127.f),0x1p-24f));
    const float inv = 1.f/__half2float(sc);
    int sum = 0;
    unsigned packed = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int code = max(-127,min(127,__float2int_rn(val[i]*inv)));
        packed |= unsigned(code & 255) << (8*i);
        sum += code;
    }
    reinterpret_cast<unsigned*>(codes)[id*32+lane] = packed;
    sum = __reduce_add_sync(0xffffffff,sum);
    if (!lane) totals[warp] = sum;
    __syncthreads();
    if (!(warp&1) && !lane) {
        scales[id/2] = sc;
        sums[id/2] = float(sum+totals[warp+1]);
    }
}

// Qwen uses four independent online softmax states per head.
// Each CTA handles two adjacent heads. Four warps per head preserve
// the dense accumulation order. A gated target only enters on a short
// prefix where both the sliding ring and global cache start at slot 0.
template<bool Tree>
__device__ __forceinline__ void direct_attention(AttentionScratch& scratch,
    const __half* q_f16,
    const __half* k_cache_f16,
    const __half* v_cache_f16,
    const __half* k_noise_f16,
    const __half* v_noise_f16,
    const int32_t* positions,
    int M,
    int nq,
    int nkv,
    int max_ctx,
    float scale,
    const float* gates, int stride, int8_t* codes, half* scales, float* sums)
{
    // Negative capacity selects tree mode, only on the four-warps/head path.
    const TreeStep* tree = Tree ? reinterpret_cast<const TreeStep*>(positions) : nullptr;
    const int ctx_len = positions[1];
    const int half_group = threadIdx.x / 128;
    const int qh = blockIdx.x * 2 + half_group;
    const int m = blockIdx.y;
    if (qh >= nq || m >= M || m >= positions[3]) return;

    const int group = nq / nkv;
    const int kvh = qh / group;
    const int tid = threadIdx.x % 128;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half * q_ptr = q_f16 + (static_cast<size_t>(m) * nq + qh) * 128 + (lane << 2);
    const uint2 q_raw = *reinterpret_cast<const uint2 *>(q_ptr);
    const __half2 qh0 = *reinterpret_cast<const __half2 *>(&q_raw.x);
    const __half2 qh1 = *reinterpret_cast<const __half2 *>(&q_raw.y);
    const float q0 = __half2float(__low2half(qh0));
    const float q1 = __half2float(__high2half(qh0));
    const float q2 = __half2float(__low2half(qh1));
    const float q3 = __half2float(__high2half(qh1));

    const bool noncausal = (k_noise_f16 != nullptr);
    int total_keys = 0;
    if (noncausal) {
        total_keys = ctx_len + M;
    } else {
        const int q_pos = ctx_len + (Tree ? tree->depth[m] : m);
        if (q_pos < 0 || q_pos >= max_ctx) return;
        total_keys = q_pos + 1;
    }

    const size_t kv_stride = static_cast<size_t>(nkv) * 128;
    const size_t kvh_off = static_cast<size_t>(kvh) * 128 + (lane << 2);

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = warp; t < total_keys; t += 4) {
        const __half * k_ptr;
        const __half * v_ptr;
        if (!noncausal || t < ctx_len) {
            // Enumerate only ancestors in logical order so each of the four
            // online softmax states receives exactly its single-row keys.
            int physical = t;
            if (Tree && t >= ctx_len) {
                // depth == row implies a contiguous chain. No link chasing
                // is needed for the common suffix-only verification.
                int node = t - ctx_len;
                if (tree->depth[m] != m) {
                    node = m;
                    while (tree->depth[node] > t-ctx_len) node = tree->parent[node];
                }
                if (!((tree->anc_mask[m] >> node) & 1ULL)) continue;
                physical = ctx_len+node;
            }
            const size_t off = static_cast<size_t>(physical) * kv_stride + kvh_off;
            k_ptr = k_cache_f16 + off;
            v_ptr = v_cache_f16 + off;
        } else {
            const size_t off = static_cast<size_t>(t - ctx_len) * kv_stride + kvh_off;
            k_ptr = k_noise_f16 + off;
            v_ptr = v_noise_f16 + off;
        }
        const uint2 k_raw = *reinterpret_cast<const uint2 *>(k_ptr);
        const __half2 kh0 = *reinterpret_cast<const __half2 *>(&k_raw.x);
        const __half2 kh1 = *reinterpret_cast<const __half2 *>(&k_raw.y);
        float dot = q0 * __half2float(__low2half(kh0))
                  + q1 * __half2float(__high2half(kh0))
                  + q2 * __half2float(__low2half(kh1))
                  + q3 * __half2float(__high2half(kh1));
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = __expf(m_w - m_new);
        const float p = __expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        const uint2 v_raw = *reinterpret_cast<const uint2 *>(v_ptr);
        const __half2 vh0 = *reinterpret_cast<const __half2 *>(&v_raw.x);
        const __half2 vh1 = *reinterpret_cast<const __half2 *>(&v_raw.y);
        a0 = a0 * alpha + p * __half2float(__low2half(vh0));
        a1 = a1 * alpha + p * __half2float(__high2half(vh0));
        a2 = a2 * alpha + p * __half2float(__low2half(vh1));
        a3 = a3 * alpha + p * __half2float(__high2half(vh1));
    }

    auto& s_m = scratch.direct.maxima[half_group];
    auto& s_l = scratch.direct.normalizers[half_group];
    auto& s_acc = scratch.direct.parts[half_group];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_acc[warp][lane * 4 + 0] = a0;
    s_acc[warp][lane * 4 + 1] = a1;
    s_acc[warp][lane * 4 + 2] = a2;
    s_acc[warp][lane * 4 + 3] = a3;
    __syncthreads();

    float m_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float denom = 0.0f;
    float num = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            const float ew = __expf(s_m[w] - m_max);
            denom += s_l[w] * ew;
            num += s_acc[w][tid] * ew;
        }
    }
    const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float y = num * inv_l;
    if (gates) {
        const int j = (m+1)*stride - nq*128 + qh*128 + tid;
        y /= 1.f + expf(-gates[j]);
    }
    const int group_id = m*(nq/2) + blockIdx.x;
    const int w = threadIdx.x/32;
    auto& reduction = scratch.direct.reduction;
    int peak = __reduce_max_sync(0xffffffff, __float_as_int(fabsf(y)));
    if (!lane) reduction[w] = peak;
    __syncthreads();
    peak = __reduce_max_sync(0xffffffff, lane < 8 ? reduction[lane] : 0);
    const half scale_h = __float2half_rn(fmaxf(__int_as_float(peak)*(1.f/127.f), 0x1p-24f));
    if (!threadIdx.x) scales[group_id] = scale_h;
    const int code = max(-127, min(127, __float2int_rn(y * (1.f/__half2float(scale_h)))));
    codes[group_id*256+threadIdx.x] = int8_t(code);
    int sum = __reduce_add_sync(0xffffffff, code);
    __syncthreads();
    if (!lane) reduction[w] = sum;
    __syncthreads();
    if (!w) {
        sum = __reduce_add_sync(0xffffffff, lane < 8 ? reduction[lane] : 0);
        if (!lane) sums[group_id] = float(sum);
    }
}

extern "C" __global__ void direct_attention_quant(
    const __half* q_f16,
    const __half* k_cache_f16,
    const __half* v_cache_f16,
    const __half* k_noise_f16,
    const __half* v_noise_f16,
    const int32_t* positions,
    int M,
    int nq,
    int nkv,
    int max_ctx,
    float scale,
    const float* gates, int stride, int8_t* codes, half* scales, float* sums)
{
    __shared__ AttentionScratch scratch;
    // Grouped CTAs are used only for causal prefill, never draft noise.
    if (blockDim.x != 256) {
        if (blockIdx.y >= M || blockIdx.y >= positions[3]) return;
        grouped_direct(scratch,q_f16,k_cache_f16,v_cache_f16,nullptr,nullptr,
                       positions[1],M,nq,nkv,scale,gates,stride,codes,scales,sums);
        return;
    }
    // Dispatch once, outside the streaming softmax loop.
    if (max_ctx < 0) {
        direct_attention<true>(scratch, q_f16, k_cache_f16, v_cache_f16, k_noise_f16, v_noise_f16,
                            positions, M, nq, nkv, -max_ctx, scale, gates, stride, codes, scales, sums);
    } else {
        direct_attention<false>(scratch, q_f16, k_cache_f16, v_cache_f16, k_noise_f16, v_noise_f16,
                            positions, M, nq, nkv, max_ctx, scale, gates, stride, codes, scales, sums);
    }
}

#include <cfloat>
#include <cstdint>
constexpr int HEAD_DIM        = 128;
constexpr int GQA_GROUP       = 16;
constexpr float KQ_SCALE      = 0.08838834764831845f;
constexpr float LOG2E_F       = 1.4426950408889634f;
constexpr float LN2_F         = 0.6931471805599453f;
constexpr float KQ_SCALE_LOG2 = KQ_SCALE * LOG2E_F;
constexpr float NEG_INF_GUARD = -1e29f;

constexpr int SPLIT_WS_STRIDE = 130;

namespace ptx {

__device__ __forceinline__ uint32_t cvta_shared(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
    return chunk ^ (row & 7);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
    uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
    uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float & d0, float & d1, float & d2, float & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t & d0, uint32_t & d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}
__device__ __forceinline__ uint32_t pack_f32x2_to_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

}

// One thread expands eight adjacent values in a single 32-value group.
// Q4_1 stores adjacent low/high nibbles and half (scale, minimum).
// Q8 stores a half scale followed by biased bytes, only 2-byte aligned.
__device__ __forceinline__ uint4 kv_chunk(const unsigned char* p, int bytes, int chunk) {
    p += (chunk >> 2) * bytes;
    const half* meta = reinterpret_cast<const half*>(p);
    const half2 scale = __half2half2(meta[0]);
    const int part = chunk & 3;
    uint4 result;
    half2* pairs = reinterpret_cast<half2*>(&result);
    if (bytes == 20) {
        const half2 bias = __half2half2(meta[1]);
        const unsigned codes = reinterpret_cast<const unsigned*>(p + 4)[part];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned b = codes >> (8*i);
            // Insert each nibble into a half mantissa at exponent 10 (ulp=1).
            const unsigned raw = 0x64006400u | (b & 15u) | ((b & 240u) << 12);
            const half2 q = __hsub2(*reinterpret_cast<const half2*>(&raw), __float2half2_rn(1024.f));
            pairs[i] = __hfma2(q, scale, bias);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned b = reinterpret_cast<const unsigned short*>(p + 2)[4*part+i];
            const unsigned raw = 0x64006400u | (b & 255u) | ((b & 0xff00u) << 8);
            const half2 q = __hsub2(*reinterpret_cast<const half2*>(&raw), __float2half2_rn(1152.f));
            pairs[i] = __hmul2(q, scale);
        }
    }
    return result;
}

// Muse target. Each CTA stages 16 query rows and a 32-key tile in
// 80 KiB of dynamic shared memory. A split stores 128 numerators, max
// and denominator. For prefill grid.x enumerates 16-row tiles and KV heads.
template<bool Packed>
__device__ __forceinline__ void muse_split(
    const half* q_f16, const void* k_cache, const void* v_cache,
    const int* step, int M, int swa_window, int n_splits,
    int fixed_k_per, int bytes, float* split_workspace)
{
    constexpr int n_head_q = 32, n_head_kv = 2;
    const int row0 = (blockIdx.x >> 1) * 16;
    M = min(min(M, step[3]) - row0, 16);
    if (M <= 0) return;
    const bool IS_SWA = swa_window > 0;
    const int swa_ring_cap = swa_window + 64;
    const int split_id = blockIdx.y;
    const int h_kv = blockIdx.x & 1;
    const int pos_min_q = step[1] + row0;
    const int pos_max_q = pos_min_q + M - 1;
    q_f16 += row0 * n_head_q * HEAD_DIM;
    split_workspace += size_t(row0) * n_head_q * n_splits * SPLIT_WS_STRIDE;
    constexpr int first_warp = 0;
    constexpr int BN = 32;

    extern __shared__ uint8_t dyn_smem[];
    constexpr size_t Q_SMEM_BYTES = 65536ULL;
    uint4 * Q_smem_u4 = reinterpret_cast<uint4 *>(dyn_smem);
    uint4 * K_smem_u4 = reinterpret_cast<uint4 *>(dyn_smem + Q_SMEM_BYTES);
    uint4 * V_smem_u4 = reinterpret_cast<uint4 *>(dyn_smem + Q_SMEM_BYTES + 8192ULL);

    const int tid        = threadIdx.x;
    const int wid = first_warp + (tid >> 5);
    const int lane       = tid & 31;
    const int tid_in_grp = lane & 3;

    const bool warp_active = (wid < M);

    int t_beg, t_end;
    const int k_start_raw = IS_SWA ? max(0, pos_min_q - swa_window + 1) : 0;
    {
        // Packed globals stripe complete 32-key tiles over the grid. The
        // owner and reduction order depend only on the absolute key index,
        // even when cache capacity greatly exceeds the live prefix.
        const int base_align = fixed_k_per ? (k_start_raw & ~(fixed_k_per - 1)) : (k_start_raw & ~31);
        if (!fixed_k_per) {
            const int span = pos_max_q + 1 - base_align;
            fixed_k_per = max(128, ((span + n_splits - 1) / n_splits + 31) & ~31);
        }
        t_beg = Packed ? split_id * BN : base_align + split_id * fixed_k_per;
        t_end = Packed ? pos_max_q + 1 : min(pos_max_q + 1, t_beg + fixed_k_per);
        if (t_beg >= t_end) {
            if (warp_active && tid_in_grp == 0) {
                const int groupID = lane >> 2;
                const int h0 = h_kv * GQA_GROUP + groupID;
                const int h1 = h0 + 8;
                const size_t base0 = ((static_cast<size_t>(wid) * n_head_q + h0) * n_splits + split_id) * SPLIT_WS_STRIDE;
                const size_t base1 = ((static_cast<size_t>(wid) * n_head_q + h1) * n_splits + split_id) * SPLIT_WS_STRIDE;
                split_workspace[base0 + 128] = -FLT_MAX;
                split_workspace[base0 + 129] = 0.0f;
                split_workspace[base1 + 128] = -FLT_MAX;
                split_workspace[base1 + 129] = 0.0f;
            }
            return;
        }
    }

    const uint4 * q_u4 = reinterpret_cast<const uint4 *>(q_f16);
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx     = it * 32 + lane;
        const int r_local = idx >> 4;
        const int c       = idx & 15;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (warp_active) {
            const int h = h_kv * GQA_GROUP + r_local;
            qv = __ldg(&q_u4[(static_cast<size_t>(wid) * n_head_q + h) * 16ULL + c]);
        }
        Q_smem_u4[(wid * 16 + r_local) * 16 + ptx::swizzle_chunk(r_local, c)] = qv;
    }

    const int q_pos_m = warp_active ? pos_min_q + wid : -1;
    const int k_min_m = (IS_SWA && warp_active) ? max(0, q_pos_m - swa_window + 1) : 0;

    float O[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    const int load_chunk = tid & 15;

    __syncthreads();

    #pragma unroll 1
    for (int tb = t_beg; tb < t_end; tb += (Packed ? BN * n_splits : BN)) {
        const int tn = min(BN, t_end - tb);
        const int load_ti = tid >> 4;
        const int load_swz_c = ptx::swizzle_chunk(load_ti, load_chunk);
        const int dst = load_ti * 16 + load_swz_c;
        if (load_ti < tn) {
            const int pos = tb + load_ti;
            const size_t slot = IS_SWA ? pos % swa_ring_cap : pos;
            const size_t head = slot * n_head_kv + h_kv;
            if (Packed) {
                const size_t off = head * 4 * bytes;
                K_smem_u4[dst] = kv_chunk(static_cast<const unsigned char*>(k_cache)+off, bytes, load_chunk);
                V_smem_u4[dst] = kv_chunk(static_cast<const unsigned char*>(v_cache)+off, bytes, load_chunk);
            } else {
                const size_t src = head * 16 + load_chunk;
                K_smem_u4[dst] = __ldg(static_cast<const uint4*>(k_cache) + src);
                V_smem_u4[dst] = __ldg(static_cast<const uint4*>(v_cache) + src);
            }
        } else {
            K_smem_u4[dst] = make_uint4(0u, 0u, 0u, 0u);
            V_smem_u4[dst] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const bool tile_has_valid = warp_active && (tb <= q_pos_m) && (tb + tn - 1 >= k_min_m);
        if (tile_has_valid) {

            float S[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f}
            };

            auto run_qk_kt = [&](int kt) {
                uint32_t a0, a1, a2, a3;
                const int q_ld_r = lane & 15;
                const int q_c = kt * 2 + (lane >> 4);
                const uint32_t q_addr = ptx::cvta_shared(
                    &Q_smem_u4[(wid * 16 + q_ld_r) * 16 + ptx::swizzle_chunk(q_ld_r, q_c)]);
                ptx::ldmatrix_x4(a0, a1, a2, a3, q_addr);

                #pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    uint32_t b0, b1, b2, b3;
                    const int k_ti = nt2 * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int k_c  = kt * 2 + ((lane >> 3) & 1);
                    const uint32_t k_addr = ptx::cvta_shared(
                        &K_smem_u4[k_ti * 16 + ptx::swizzle_chunk(k_ti, k_c)]);
                    ptx::ldmatrix_x4(b0, b1, b2, b3, k_addr);

                    ptx::mma_m16n8k16_f32(
                        S[nt2 * 2 + 0][0], S[nt2 * 2 + 0][1], S[nt2 * 2 + 0][2], S[nt2 * 2 + 0][3],
                        a0, a1, a2, a3, b0, b1,
                        S[nt2 * 2 + 0][0], S[nt2 * 2 + 0][1], S[nt2 * 2 + 0][2], S[nt2 * 2 + 0][3]);
                    ptx::mma_m16n8k16_f32(
                        S[nt2 * 2 + 1][0], S[nt2 * 2 + 1][1], S[nt2 * 2 + 1][2], S[nt2 * 2 + 1][3],
                        a0, a1, a2, a3, b2, b3,
                        S[nt2 * 2 + 1][0], S[nt2 * 2 + 1][1], S[nt2 * 2 + 1][2], S[nt2 * 2 + 1][3]);
                }
            };
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) run_qk_kt(kt);

            const bool tile_all_valid = (tn == BN) && (tb >= k_min_m) && (tb + BN - 1 <= q_pos_m);
            float m_tile0 = -FLT_MAX;
            float m_tile1 = -FLT_MAX;

            // Use one masking path for packed KV to avoid CUDA 12.4 spills
            // at 512 threads per block on sm_90 and sm_120.
            if (!Packed && tile_all_valid) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    S[nt][0] *= KQ_SCALE_LOG2;
                    S[nt][1] *= KQ_SCALE_LOG2;
                    S[nt][2] *= KQ_SCALE_LOG2;
                    S[nt][3] *= KQ_SCALE_LOG2;
                    m_tile0 = fmaxf(m_tile0, fmaxf(S[nt][0], S[nt][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(S[nt][2], S[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ti0 = nt * 8 + tid_in_grp * 2;
                    const int ti1 = ti0 + 1;
                    const int p0 = tb + ti0;
                    const int p1 = tb + ti1;
                    const bool v0 = (ti0 < tn) && (p0 >= k_min_m && p0 <= q_pos_m);
                    const bool v1 = (ti1 < tn) && (p1 >= k_min_m && p1 <= q_pos_m);

                    S[nt][0] = v0 ? (S[nt][0] * KQ_SCALE_LOG2) : -FLT_MAX;
                    S[nt][1] = v1 ? (S[nt][1] * KQ_SCALE_LOG2) : -FLT_MAX;
                    S[nt][2] = v0 ? (S[nt][2] * KQ_SCALE_LOG2) : -FLT_MAX;
                    S[nt][3] = v1 ? (S[nt][3] * KQ_SCALE_LOG2) : -FLT_MAX;

                    m_tile0 = fmaxf(m_tile0, fmaxf(S[nt][0], S[nt][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(S[nt][2], S[nt][3]));
                }
            }

            m_tile0 = ptx::quad_reduce_max(m_tile0);
            m_tile1 = ptx::quad_reduce_max(m_tile1);

            const float m_new0 = fmaxf(m0, m_tile0);
            const float m_new1 = fmaxf(m1, m_tile1);
            const float alpha0 = (m0 > NEG_INF_GUARD) ? exp2f(m0 - m_new0) : 0.0f;
            const float alpha1 = (m1 > NEG_INF_GUARD) ? exp2f(m1 - m_new1) : 0.0f;

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                O[dt][0] *= alpha0;
                O[dt][1] *= alpha0;
                O[dt][2] *= alpha1;
                O[dt][3] *= alpha1;
            }
            l0 *= alpha0;
            l1 *= alpha1;
            m0 = m_new0;
            m1 = m_new1;

            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = (S[nt][0] > NEG_INF_GUARD) ? exp2f(S[nt][0] - m0) : 0.0f;
                S[nt][1] = (S[nt][1] > NEG_INF_GUARD) ? exp2f(S[nt][1] - m0) : 0.0f;
                S[nt][2] = (S[nt][2] > NEG_INF_GUARD) ? exp2f(S[nt][2] - m1) : 0.0f;
                S[nt][3] = (S[nt][3] > NEG_INF_GUARD) ? exp2f(S[nt][3] - m1) : 0.0f;
                p_sum0 += S[nt][0] + S[nt][1];
                p_sum1 += S[nt][2] + S[nt][3];
            }
            l0 += ptx::quad_reduce_sum(p_sum0);
            l1 += ptx::quad_reduce_sum(p_sum1);

            uint32_t P_frag[2][4];
            P_frag[0][0] = ptx::pack_f32x2_to_h2(S[0][0], S[0][1]);
            P_frag[0][1] = ptx::pack_f32x2_to_h2(S[0][2], S[0][3]);
            P_frag[0][2] = ptx::pack_f32x2_to_h2(S[1][0], S[1][1]);
            P_frag[0][3] = ptx::pack_f32x2_to_h2(S[1][2], S[1][3]);

            P_frag[1][0] = ptx::pack_f32x2_to_h2(S[2][0], S[2][1]);
            P_frag[1][1] = ptx::pack_f32x2_to_h2(S[2][2], S[2][3]);
            P_frag[1][2] = ptx::pack_f32x2_to_h2(S[3][0], S[3][1]);
            P_frag[1][3] = ptx::pack_f32x2_to_h2(S[3][2], S[3][3]);

            {
                #pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    uint32_t acc0_0 = 0u, acc0_1 = 0u;
                    uint32_t acc1_0 = 0u, acc1_1 = 0u;
                    #pragma unroll
                    for (int kt_v = 0; kt_v < 2; ++kt_v) {
                        uint32_t v0, v1, v2, v3;
                        const int v_ti = kt_v * 16 + (((lane >> 3) & 1) * 8) + (lane & 7);
                        const int v_c  = dt2 * 2 + (lane >> 4);
                        const uint32_t v_addr = ptx::cvta_shared(
                            &V_smem_u4[v_ti * 16 + ptx::swizzle_chunk(v_ti, v_c)]);
                        ptx::ldmatrix_x4_trans(v0, v1, v2, v3, v_addr);

                        ptx::mma_m16n8k16_f16(
                            acc0_0, acc0_1,
                            P_frag[kt_v][0], P_frag[kt_v][1], P_frag[kt_v][2], P_frag[kt_v][3],
                            v0, v1, acc0_0, acc0_1);
                        ptx::mma_m16n8k16_f16(
                            acc1_0, acc1_1,
                            P_frag[kt_v][0], P_frag[kt_v][1], P_frag[kt_v][2], P_frag[kt_v][3],
                            v2, v3, acc1_0, acc1_1);
                    }
                    const float2 f00 = __half22float2(*reinterpret_cast<const __half2 *>(&acc0_0));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&acc0_1));
                    const float2 f10 = __half22float2(*reinterpret_cast<const __half2 *>(&acc1_0));
                    const float2 f11 = __half22float2(*reinterpret_cast<const __half2 *>(&acc1_1));

                    const int dt0 = dt2 * 2;
                    const int dt1 = dt0 + 1;
                    O[dt0][0] += f00.x; O[dt0][1] += f00.y;
                    O[dt0][2] += f01.x; O[dt0][3] += f01.y;
                    O[dt1][0] += f10.x; O[dt1][1] += f10.y;
                    O[dt1][2] += f11.x; O[dt1][3] += f11.y;
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    const int groupID = lane >> 2;
    const int h0 = h_kv * GQA_GROUP + groupID;
    const int h1 = h0 + 8;

    {
        const size_t base0 = ((static_cast<size_t>(wid) * n_head_q + h0) * n_splits + split_id) * SPLIT_WS_STRIDE;
        const size_t base1 = ((static_cast<size_t>(wid) * n_head_q + h1) * n_splits + split_id) * SPLIT_WS_STRIDE;
        if (l0 > 0.0f) {
            float2 * ws0 = reinterpret_cast<float2 *>(split_workspace + base0);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d2 = dt * 4 + tid_in_grp;
                ws0[d2] = make_float2(O[dt][0], O[dt][1]);
            }
        }
        if (l1 > 0.0f) {
            float2 * ws1 = reinterpret_cast<float2 *>(split_workspace + base1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d2 = dt * 4 + tid_in_grp;
                ws1[d2] = make_float2(O[dt][2], O[dt][3]);
            }
        }
        if (tid_in_grp == 0) {

            split_workspace[base0 + 128] = (l0 > 0.0f) ? (m0 * LN2_F) : -FLT_MAX;
            split_workspace[base0 + 129] = l0;
            split_workspace[base1 + 128] = (l1 > 0.0f) ? (m1 * LN2_F) : -FLT_MAX;
            split_workspace[base1 + 129] = l1;
        }
    }
}


extern "C" __global__ void __launch_bounds__(512, 1) flashdecode_split(
    const half* q_f16, const half* k_cache, const half* v_cache,
    const int* step, int M, int swa_window, int n_splits,
    int fixed_k_per, float* split_workspace)
{
    muse_split<false>(q_f16, k_cache, v_cache, step, M, swa_window, n_splits,
                      fixed_k_per, 0, split_workspace);
}

extern "C" __global__ void __launch_bounds__(512, 1) kv_flashdecode_split(
    const half* query, const unsigned char* keys, const unsigned char* values,
    const int* step, int rows, int bytes, int splits, float* out)
{
    muse_split<true>(query, keys, values, step, rows, 0, splits, 32, bytes, out);
}

// Combine only nonempty splits, then apply sigmoid gating and quantize.
extern "C" __global__ void flashdecode_gate_quant(
    const float* split_workspace,
    const float* qkvg_f32,
    int n_head_q,
    int n_splits,
    int qkvg_stride,
    int gate_offset,
    int8_t* act_q_out,
    __half* act_scale_f16_out,
    float* act_gsum_out, const int* step)
{
    if (blockIdx.y >= step[3]) return;
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_local = tid >> 7;
    const int h = (g << 1) + h_local;
    const int d = tid & 127;

    const size_t head_base = (static_cast<size_t>(m) * n_head_q + h) * n_splits * SPLIT_WS_STRIDE;

    __shared__ float s_ms[2][48];
    __shared__ float s_ls[2][48];
    __shared__ float smem_f[8];
    __shared__ int   smem_i[8];

    float m_tot = -FLT_MAX;
    float o_acc = 0.0f;
    float l_tot = 0.0f;

    if (n_splits <= 48) {
        if (d < n_splits) {
            const size_t off = head_base + static_cast<size_t>(d) * SPLIT_WS_STRIDE;
            s_ms[h_local][d] = split_workspace[off + 128];
            s_ls[h_local][d] = split_workspace[off + 129];
        }
        __syncthreads();
        for (int s = 0; s < n_splits; ++s) {
            const float ls = s_ls[h_local][s];
            if (ls > 0.0f) {
                m_tot = fmaxf(m_tot, s_ms[h_local][s]);
            }
        }
        for (int s = 0; s < n_splits; ++s) {
            const float ls = s_ls[h_local][s];
            if (ls > 0.0f) {
                const float ms = s_ms[h_local][s];
                const float w  = expf(ms - m_tot);
                o_acc += split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + d] * w;
                l_tot += ls * w;
            }
        }
    } else {
        for (int s = 0; s < n_splits; ++s) {
            const float ls = split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + 129];
            if (ls > 0.0f) {
                m_tot = fmaxf(m_tot, split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + 128]);
            }
        }
        for (int s = 0; s < n_splits; ++s) {
            const float ls = split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + 129];
            if (ls > 0.0f) {
                const float ms = split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + 128];
                const float w  = expf(ms - m_tot);
                o_acc += split_workspace[head_base + static_cast<size_t>(s) * SPLIT_WS_STRIDE + d] * w;
                l_tot += ls * w;
            }
        }
    }

    const float val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    const int q_dim = n_head_q * HEAD_DIM;
    const int n_groups = q_dim >> 8;
    const int j = (g << 8) + tid;
    const float gv = qkvg_f32[static_cast<size_t>(m) * qkvg_stride + gate_offset + j];
    const float y = val / (1.0f + expf(-gv));

    float am = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if (lane == 0) smem_f[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem_f[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) {
            const __half sh = __float2half_rn(fmaxf(v * (1.0f / 127.0f), 5.9604644775390625e-8f));
            act_scale_f16_out[static_cast<size_t>(m) * n_groups + g] = sh;
            smem_f[0] = 1.0f / __half2float(sh);
        }
    }
    __syncthreads();

    const float inv_s = smem_f[0];
    const int qv = max(-127, min(127, __float2int_rn(y * inv_s)));
    act_q_out[static_cast<size_t>(m) * q_dim + j] = static_cast<int8_t>(qv);

    int qs = qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, off);
    if (lane == 0) smem_i[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_i[w];
        act_gsum_out[static_cast<size_t>(m) * n_groups + g] = static_cast<float>(tot);
    }
}

// Each group of 32 has either a half scale and 32 biased signed codes or
// half scale/minimum and 16 adjacent nibble pairs.
extern "C" __global__ void kv_pack(
    const half* src, unsigned char* dst, const int* step, int heads, int bytes)
{
    int row = blockIdx.y, group = blockIdx.x, lane = threadIdx.x;
    if (row >= step[3]) return;
    float x = src[(row*heads*4+group)*32+lane];
    float lo = x, hi = x;
    for (int i=16; i; i/=2) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffff,lo,i));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffff,hi,i));
    }
    unsigned char* p = dst + (size_t(step[1]+row)*heads*4+group)*bytes;
    float scale = bytes == 34 ? fmaxf(-lo,hi)/127.f : (hi-lo)/15.f;
    if (!lane) {
        reinterpret_cast<half*>(p)[0] = scale;
        if (bytes == 20) reinterpret_cast<half*>(p)[1] = lo;
    }
    if (bytes == 34) {
        int q = scale ? __float2int_rn(x/scale) : 0;
        p[2+lane] = max(-127,min(127,q))+128;
    } else {
        int q = scale ? max(0,min(15,__float2int_rn((x-lo)/scale))) : 0;
        int other = __shfl_xor_sync(0xffffffff,q,1);
        if (!(lane&1)) p[4+lane/2] = q | (other<<4);
    }
}

__device__ float unpack_kv(const unsigned char* p, int bytes, int i) {
    p += (i/32)*bytes;
    int j = i%32;
    const half* meta = reinterpret_cast<const half*>(p);
    float s = meta[0];
    if (bytes == 34) return s*(int(p[2+j])-128);
    return s*((p[4+j/2] >> (4*(j&1)))&15) + float(meta[1]);
}

// One CTA per KV head and causal row. Each warp owns one query head.
// Dequantize a tile once, then preserve the original token order and
// XOR reduction tree for every head. No split softmax reassociation.
extern "C" __global__ void kv_flashdecode(
    const half* query, const unsigned char* keys, const unsigned char* values,
    const int* step, int heads, int kv, int bytes, int gated, float* out)
{
    const int row = blockIdx.y, group = blockIdx.x, lane = threadIdx.x & 31;
    if (row >= step[3]) return;
    const int h = group*(heads/kv) + threadIdx.x/32;
    const int id = row*heads+h;
    const int length = step[1]+row+1;
    constexpr int tile = 16;
    __shared__ float k[tile][128], v[tile][128];
    float q[4], a[4] = {}, peak = -FLT_MAX, mass = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) q[i] = query[id*128+lane+32*i];

    for (int start=0; start<length; start+=tile) {
        const int count = min(tile, length-start);
        for (int j=threadIdx.x; j<count*128; j+=blockDim.x) {
            const int t = j/128, d = j%128;
            size_t off = (size_t(start+t)*kv+group)*4*bytes;
            k[t][d] = unpack_kv(keys+off,bytes,d);
            v[t][d] = unpack_kv(values+off,bytes,d);
        }
        __syncthreads();
        #pragma unroll 4
        for (int t=0; t<count; ++t) {
            float score = 0;
            #pragma unroll
            for (int i=0; i<4; ++i) score = fmaf(q[i], k[t][lane+32*i], score);
            for (int i=16; i; i/=2) score += __shfl_xor_sync(0xffffffff,score,i);
            score *= KQ_SCALE;
            float next = fmaxf(peak,score), old = expf(peak-next), w = expf(score-next);
            mass = fmaf(old,mass,w);
            peak = next;
            #pragma unroll
            for (int i=0; i<4; ++i) a[i] = fmaf(old,a[i],w*v[t][lane+32*i]);
        }
        __syncthreads();
    }
    out += id*(gated ? 130 : 128);
    if (gated && !lane) { out[128] = peak; out[129] = mass; }
    #pragma unroll
    for (int i=0; i<4; ++i) out[lane+32*i] = gated ? a[i] : a[i]/mass;
}

// Extended dense targets use absolute positions and reserve a full 128-row
// prompt tile beyond each window. No tentative write can evict a live key.
// One warp per head. GGUF neighbour pairs were split into halves at pack time.
extern "C" __global__ void dense_store(
    const float* x, const float* qw, const float* kw, const int* step,
    half* q, half* k, half* v, int heads, int kv, int dim, int window,
    float eps, const float* freq, const float* qb, const float* kb, const float* vb)
{
    const int b = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    if (r >= step[3]) return;
    const int pos = step[1]+r, slot = window ? pos % (window+128) : pos;
    const bool query = b < heads, value = b >= heads+kv;
    const int head = query ? b : b-heads-(value ? kv : 0);
    const float* bias = query ? qb : (value ? vb : kb);
    const float* src = x + (r*(heads+2*kv)+b)*dim;
    half* dst = query ? q+(r*heads+head)*dim : (value ? v : k)+(size_t(slot)*kv+head)*dim;
    const float* norm = value ? nullptr : (query ? qw : kw);
    float scale = 1.f;
    if (norm) {
        float sum = 0;
        for (int j=lane; j<dim; j+=32) {
            float z = src[j]+(bias ? bias[head*dim+j] : 0.f);
            sum += z*z;
        }
        for (int d=16; d; d/=2) sum += __shfl_xor_sync(0xffffffff, sum, d);
        scale = rsqrtf(sum/dim+eps);
    }
    for (int j=lane; j<dim/2; j+=32) {
        int t = j+dim/2;
        float a = src[j]+(bias ? bias[head*dim+j] : 0.f);
        float b1 = src[t]+(bias ? bias[head*dim+t] : 0.f);
        if (value) { dst[j]=a; dst[t]=b1; continue; }
        if (norm) { a *= scale*norm[j]; b1 *= scale*norm[t]; }
        // Reduce the double-precision product before fast trig. Rounding
        // pos*freq to float first loses phase at long context lengths.
        const double angle = double(pos)*double(freq[j]);
        const double turns = nearbyint(angle*0.15915494309189533577);
        const float reduced = float(fma(-6.28318530717958647693, turns, angle));
        float sn, cs;
        sincosf(reduced, &sn, &cs);
        sn *= freq[dim/2];
        cs *= freq[dim/2];
        dst[j] = a*cs-b1*sn;
        dst[t] = b1*cs+a*sn;
    }
}

template<int D>
__device__ __forceinline__ void dense_online(
    const half* q, const half* k, const half* v, const int* step, int heads,
    int kv, int window, float scale, float cap, float temperature, float* out)
{
    const int r=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
    if (r >= step[3]) return;
    const int pos = step[1]+r;
    const int start = window ? max(0,pos+1-window) : 0;
    const int offset = (r*heads+h)*D+lane;
    float acc[D/32] = {}, query[D/32];
    #pragma unroll
    for (int i=0; i<D/32; ++i) query[i] = __half2float(q[offset+32*i]);
    float peak = -INFINITY, sum = 0;
    for (int t=start; t<=pos; ++t) {
        const int slot = window ? t%(window+128) : t;
        const size_t base = (size_t(slot)*kv+h/(heads/kv))*D+lane;
        float dot = 0;
        #pragma unroll
        for (int i=0; i<D/32; ++i) dot += query[i]*__half2float(k[base+32*i]);
        for (int d=16; d; d/=2) dot += __shfl_xor_sync(0xffffffff, dot, d);
        float score = dot*scale*temperature;
        if (cap > 0) score = cap*tanhf(score/cap);
        float next = fmaxf(peak, score), a = __expf(peak-next), p = __expf(score-next);
        sum = a*sum+p;
        #pragma unroll
        for (int i=0; i<D/32; ++i) acc[i] = a*acc[i]+p*__half2float(v[base+32*i]);
        peak = next;
    }
    #pragma unroll
    for (int i=0; i<D/32; ++i) out[offset+32*i] = acc[i]/sum;
}

extern "C" __global__ void dense_attention(
    const half* q, const half* k, const half* v, const int* step, int heads,
    int kv, int dim, int window, float scale, float cap,
    float temp_scale, int orig_ctx, float* out)
{
    float temperature = 1.f;
    if (temp_scale > 0.f && orig_ctx > 0) {
        const int pos = step[1] + int(blockIdx.y);
        temperature += temp_scale * floorf(logf(1.f + float(pos) / float(orig_ctx)));
    }
    if (dim == 64) dense_online<64>(q,k,v,step,heads,kv,window,scale,cap,temperature,out);
    else if (dim == 96) dense_online<96>(q,k,v,step,heads,kv,window,scale,cap,temperature,out);
    else if (dim == 128) dense_online<128>(q,k,v,step,heads,kv,window,scale,cap,temperature,out);
    else dense_online<256>(q,k,v,step,heads,kv,window,scale,cap,temperature,out);
}

// The output lives in the idle attention/activation workspace.
extern "C" __global__ void dense_activation(const float* gu, float* out, int ff, int kind)
{
    int row = blockIdx.y, j = blockIdx.x*256+threadIdx.x;
    int i = row*(kind < 2 ? 2*ff : ff)+j;
    float g = gu[i];
    float exponent = kind & 1 ? -1.5957691216f*g*(1.f+0.044715f*g*g) : -g;
    out[row*ff+j] = g/(1.f+expf(exponent))*(kind < 2 ? gu[i+ff] : 1.f);
}

extern "C" __global__ void dense_scale(float* data, float factor)
{
    data[blockIdx.x*256+threadIdx.x] *= factor;
}

// Post-normalized layers amplify rounding of small branch outputs. Preserve
// FP32 activations here, reading the same W4 tiles as the IMMA path. Each
// warp owns eight output rows, four lanes per row, two uint4s per lane.
// The head can select only the last live prompt row, and supplies matching
// vocabulary indices for the shared lm_head_reduce kernel.
extern "C" __global__ void dense_product(
    const float* x, const unsigned* w, const half2* so, float* y, int n, int k,
    const int* last, int* ids)
{
    const int tile = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    if (tile*8 >= n) return;
    const int j = tile*8+lane/4, r = blockIdx.y;
    const int input = last ? last[3]-1 : r;
    x += input*k;
    float sum = 0.f;
    for (int g=0; g<k/256; ++g) {
        const size_t t = size_t(tile)*(k/256)+g;
        float2 a = __half22float2(so[t*8+lane/4]);
        #pragma unroll
        for (int i=0; i<8; ++i) {
            unsigned word = w[t*256+(i/4*32+lane)*4+i%4];
            const float* group = x+g*256+i*32+(lane%4)*4;
            #pragma unroll
            for (int b=0; b<4; ++b) {
                float lo = float((word>>(8*b))&15);
                float hi = float((word>>(8*b+4))&15);
                sum = fmaf(group[b], (lo+a.y)*a.x, sum);
                sum = fmaf(group[b+16], (hi+a.y)*a.x, sum);
            }
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    if (lane%4 == 0 && j < n) {
        y[r*n+j] = sum;
        if (ids) ids[r*n+j] = j;
    }
}

__device__ __forceinline__ float dense_rms(const float* row, int h, float eps, float* partial)
{
    int tid = threadIdx.x;
    float sum = 0.f;
    for (int j=tid; j<h; j+=256) sum = fmaf(row[j], row[j], sum);
    for (int d=16; d; d/=2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (tid%32 == 0) partial[tid/32] = sum;
    __syncthreads();
    sum = tid%32 < 8 ? partial[tid%32] : 0.f;
    for (int d=4; d; d/=2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    __syncthreads();
    return rsqrtf(__shfl_sync(0xffffffff, sum, 0)/h+eps);
}

extern "C" __global__ void dense_residual(
    float* res, const float* branch, const float* post, const float* next,
    int h, float eps, float* out)
{
    __shared__ float partial[8];
    const int offset = blockIdx.x*h;
    res += offset;
    if (branch) {
        branch += offset;
        float scale = dense_rms(branch, h, eps, partial);
        for (int j=threadIdx.x; j<h; j+=256)
            res[j] = fmaf(branch[j]*scale, post[j], res[j]);
        __syncthreads();
    }
    float scale = dense_rms(res, h, eps, partial);
    for (int j=threadIdx.x; j<h; j+=256)
        out[offset+j] = res[j]*scale*next[j];
}
