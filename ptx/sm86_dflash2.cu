#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

extern "C" __global__ void setup_noise(const int* step, int mask, int* tokens)
{
    tokens[threadIdx.x] = threadIdx.x ? mask : step[0];
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int warp_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ uint32_t f2_to_h2_u32(float2 f) {
    __half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void mma_m16n8k16_f16(
    float & d0, float & d1, float & d2, float & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t pack_h2_u32(__half a, __half b) {
    __half2 h = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}
extern "C" __global__ void f16_projection(
    const float* x_f32,
    const __half2* w_h2,
    float* y_f32,
    int M,
    int N,
    int K)
{
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int tidx = lane & 3;
    const int n_base = blockIdx.x * 8;
    const int n_row = n_base + groupID;
    const int K2 = K >> 1;

    const uint32_t * w_u32 = reinterpret_cast<const uint32_t *>(w_h2) + (size_t)n_row * K2;
    const float2 * x_f2 = reinterpret_cast<const float2 *>(x_f32);

    float d0[1], d1[1], d2[1], d3[1];
    #pragma unroll
    for (int mt = 0; mt < 1; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    for (int k = wid * 16; k < K; k += 64) {
        const int kh = k >> 1;
        const uint32_t b0 = __ldcs(&w_u32[kh + tidx]);
        const uint32_t b1 = __ldcs(&w_u32[kh + tidx + 4]);
        #pragma unroll
        for (int mt = 0; mt < 1; ++mt) {
            const int r0 = mt * 16 + groupID;
            const int r1 = r0 + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (r0 < M) {
                const float2 * xr0 = x_f2 + (size_t)r0 * K2 + kh;
                a0 = f2_to_h2_u32(__ldg(&xr0[tidx]));
                a2 = f2_to_h2_u32(__ldg(&xr0[tidx + 4]));
            }
            if (r1 < M) {
                const float2 * xr1 = x_f2 + (size_t)r1 * K2 + kh;
                a1 = f2_to_h2_u32(__ldg(&xr1[tidx]));
                a3 = f2_to_h2_u32(__ldg(&xr1[tidx + 4]));
            }
            mma_m16n8k16_f16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float smem[4][1 * 16][8];
    #pragma unroll
    for (int mt = 0; mt < 1; ++mt) {
        const int r0 = mt * 16 + groupID;
        const int r1 = r0 + 8;
        const int c0 = tidx * 2;
        smem[wid][r0][c0]     = d0[mt];
        smem[wid][r0][c0 + 1] = d1[mt];
        smem[wid][r1][c0]     = d2[mt];
        smem[wid][r1][c0 + 1] = d3[mt];
    }
    __syncthreads();

    const int total = M * 8;
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        const int m = idx >> 3;
        const int c = idx & 7;
        const float sum = smem[0][m][c] + smem[1][m][c] + smem[2][m][c] + smem[3][m][c];
        y_f32[(size_t)m * N + n_base + c] = sum;
    }
}
// Four warps quantize four independent convolution groups.
extern "C" __global__ void conv_quant(
    const float* hidden_f32,
    const float* dyn_f32,
    const float* base_f32,
    int total_rows,
    int K_block,
    int H,
    int group_size,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    const int n_qgroups = H >> 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + wid;
    const int b = blockIdx.y;
    if (g >= n_qgroups || b >= total_rows) return;

    const int k_in_seq = b % K_block;
    const int n_groups_conv = H / group_size;
    const int c0 = (g << 8) + (lane << 3);
    const int grp = c0 / group_size;
    const float * dyn_b = dyn_f32 + (size_t)b * (4ULL * (size_t)n_groups_conv);
    const float d0 = dyn_b[grp];
    const float d1 = dyn_b[n_groups_conv + grp];

    const float4 b0a = *reinterpret_cast<const float4 *>(base_f32 + c0);
    const float4 b0b = *reinterpret_cast<const float4 *>(base_f32 + c0 + 4);
    const float4 b1a = *reinterpret_cast<const float4 *>(base_f32 + H + c0);
    const float4 b1b = *reinterpret_cast<const float4 *>(base_f32 + H + c0 + 4);
    const float4 v0a = *reinterpret_cast<const float4 *>(hidden_f32 + (size_t)b * H + c0);
    const float4 v0b = *reinterpret_cast<const float4 *>(hidden_f32 + (size_t)b * H + c0 + 4);
    float4 v1a = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v1b = make_float4(0.f, 0.f, 0.f, 0.f);
    if (k_in_seq > 0) {
        v1a = *reinterpret_cast<const float4 *>(hidden_f32 + (size_t)(b - 1) * H + c0);
        v1b = *reinterpret_cast<const float4 *>(hidden_f32 + (size_t)(b - 1) * H + c0 + 4);
    }

    float r[8];
    r[0] = (b0a.x + d0) * v0a.x + (b1a.x + d1) * v1a.x;
    r[1] = (b0a.y + d0) * v0a.y + (b1a.y + d1) * v1a.y;
    r[2] = (b0a.z + d0) * v0a.z + (b1a.z + d1) * v1a.z;
    r[3] = (b0a.w + d0) * v0a.w + (b1a.w + d1) * v1a.w;
    r[4] = (b0b.x + d0) * v0b.x + (b1b.x + d1) * v1b.x;
    r[5] = (b0b.y + d0) * v0b.y + (b1b.y + d1) * v1b.y;
    r[6] = (b0b.z + d0) * v0b.z + (b1b.z + d1) * v1b.z;
    r[7] = (b0b.w + d0) * v0b.w + (b1b.w + d1) * v1b.w;

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3]))),
                       fmaxf(fmaxf(fabsf(r[4]), fabsf(r[5])), fmaxf(fabsf(r[6]), fabsf(r[7]))));
    const float gmax = warp_max_f(lmax);
    const __half sh = __float2half(fmaxf(gmax / 127.0f, 5.96046448e-8f));
    const float inv_s = 1.0f / __half2float(sh);

    int qv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = max(-127, min(127, __float2int_rn(r[k] * inv_s)));
    const uint32_t p0 = (static_cast<uint32_t>(qv[0] & 0xFF)) | (static_cast<uint32_t>(qv[1] & 0xFF) << 8)
                      | (static_cast<uint32_t>(qv[2] & 0xFF) << 16) | (static_cast<uint32_t>(qv[3] & 0xFF) << 24);
    const uint32_t p1 = (static_cast<uint32_t>(qv[4] & 0xFF)) | (static_cast<uint32_t>(qv[5] & 0xFF) << 8)
                      | (static_cast<uint32_t>(qv[6] & 0xFF) << 16) | (static_cast<uint32_t>(qv[7] & 0xFF) << 24);
    *reinterpret_cast<uint2 *>(q_out + (size_t)b * H + c0) = make_uint2(p0, p1);
    int lsum = (qv[0] + qv[1]) + (qv[2] + qv[3]) + (qv[4] + qv[5]) + (qv[6] + qv[7]);
    lsum = warp_sum_i(lsum);
    if (lane == 0) {
        sc_out[(size_t)b * n_qgroups + g] = __half_as_ushort(sh);
        gsum_out[(size_t)b * n_qgroups + g] = (float)lsum;
    }
}

extern "C" __global__ void conv_res_quant(
    const float* sub_out_f32,
    const float* dyn_f32,
    const float* base_f32,
    const float* next_norm_w,
    int K_block,
    int H,
    int group_size,
    float eps,
    float* res_io,
    float* norm_out,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int k_in_seq = b % K_block;
    const int n_groups_conv = H / group_size;
    const size_t dyn_stride = 4ULL * (size_t)n_groups_conv;
    const float * base_s0 = base_f32 + 2ULL * (size_t)H;
    const float * base_s1 = base_f32 + 3ULL * (size_t)H;
    const float * dyn_b = dyn_f32 + (size_t)b * dyn_stride + 2ULL * (size_t)n_groups_conv;

    float * res_row = res_io + (size_t)b * H;
    const float * sub_cur = sub_out_f32 + (size_t)b * H;
    const float * sub_prv = (k_in_seq > 0) ? (sub_out_f32 + (size_t)(b - 1) * H) : nullptr;

    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int grp = c / group_size;
        const float w0 = base_s0[c] + dyn_b[grp];
        const float w1 = base_s1[c] + dyn_b[n_groups_conv + grp];
        const float v0 = sub_cur[c];
        const float v1 = sub_prv ? sub_prv[c] : 0.0f;
        const float val = res_row[c] + (w0 * v0 + w1 * v1);
        res_row[c] = val;
        ss += val * val;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float rrms = smem[0];

    const int n_groups = H >> 8;
    float * norm_row = norm_out + (size_t)b * H;
    if (q_out == nullptr) {
        for (int c = tid; c < H; c += 256) {
            norm_row[c] = res_row[c] * rrms * next_norm_w[c];
        }
        return;
    }

    for (int g = wid; g < n_groups; g += 8) {
        const int base = (g << 8) + (lane << 3);
        const float4 r0 = *reinterpret_cast<const float4 *>(res_row + base);
        const float4 r1 = *reinterpret_cast<const float4 *>(res_row + base + 4);
        const float4 w0 = *reinterpret_cast<const float4 *>(next_norm_w + base);
        const float4 w1 = *reinterpret_cast<const float4 *>(next_norm_w + base + 4);
        float y[8];
        y[0] = r0.x * rrms * w0.x;
        y[1] = r0.y * rrms * w0.y;
        y[2] = r0.z * rrms * w0.z;
        y[3] = r0.w * rrms * w0.w;
        y[4] = r1.x * rrms * w1.x;
        y[5] = r1.y * rrms * w1.y;
        y[6] = r1.z * rrms * w1.z;
        y[7] = r1.w * rrms * w1.w;
        *reinterpret_cast<float4 *>(norm_row + base)     = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4 *>(norm_row + base + 4) = make_float4(y[4], y[5], y[6], y[7]);

        float lmax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                           fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        const float gmax = warp_max_f(lmax);
        const __half sh = __float2half(fmaxf(gmax / 127.0f, 5.96046448e-8f));
        const float inv_s = 1.0f / __half2float(sh);

        int qv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = max(-127, min(127, __float2int_rn(y[k] * inv_s)));
        const uint32_t p0 = (static_cast<uint32_t>(qv[0] & 0xFF)) | (static_cast<uint32_t>(qv[1] & 0xFF) << 8)
                          | (static_cast<uint32_t>(qv[2] & 0xFF) << 16) | (static_cast<uint32_t>(qv[3] & 0xFF) << 24);
        const uint32_t p1 = (static_cast<uint32_t>(qv[4] & 0xFF)) | (static_cast<uint32_t>(qv[5] & 0xFF) << 8)
                          | (static_cast<uint32_t>(qv[6] & 0xFF) << 16) | (static_cast<uint32_t>(qv[7] & 0xFF) << 24);
        *reinterpret_cast<uint2 *>(q_out + (size_t)b * H + base) = make_uint2(p0, p1);
        int lsum = (qv[0] + qv[1]) + (qv[2] + qv[3]) + (qv[4] + qv[5]) + (qv[6] + qv[7]);
        lsum = warp_sum_i(lsum);
        if (lane == 0) {
            sc_out[(size_t)b * n_groups + g] = __half_as_ushort(sh);
            gsum_out[(size_t)b * n_groups + g] = (float)lsum;
        }
    }
}

extern "C" __global__ void draft_norm_quant(
    const float* x,
    const float* w,
    int H,
    float eps,
    float* y_out,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float * xr = x + (size_t)m * H;
    float * yr = y_out + (size_t)m * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float rrms = smem[0];

    const int n_groups = H >> 8;
    if (q_out == nullptr) {
        for (int c = tid; c < H; c += 256) {
            yr[c] = xr[c] * rrms * w[c];
        }
        return;
    }

    for (int g = wid; g < n_groups; g += 8) {
        const int base = (g << 8) + (lane << 3);
        const float4 x0 = *reinterpret_cast<const float4 *>(xr + base);
        const float4 x1 = *reinterpret_cast<const float4 *>(xr + base + 4);
        const float4 w0 = *reinterpret_cast<const float4 *>(w + base);
        const float4 w1 = *reinterpret_cast<const float4 *>(w + base + 4);
        float y[8];
        y[0] = x0.x * rrms * w0.x;
        y[1] = x0.y * rrms * w0.y;
        y[2] = x0.z * rrms * w0.z;
        y[3] = x0.w * rrms * w0.w;
        y[4] = x1.x * rrms * w1.x;
        y[5] = x1.y * rrms * w1.y;
        y[6] = x1.z * rrms * w1.z;
        y[7] = x1.w * rrms * w1.w;
        *reinterpret_cast<float4 *>(yr + base)     = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4 *>(yr + base + 4) = make_float4(y[4], y[5], y[6], y[7]);

        float lmax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                           fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        const float gmax = warp_max_f(lmax);
        const __half sh = __float2half(fmaxf(gmax / 127.0f, 5.96046448e-8f));
        const float inv_s = 1.0f / __half2float(sh);

        int qv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = max(-127, min(127, __float2int_rn(y[k] * inv_s)));
        const uint32_t p0 = (static_cast<uint32_t>(qv[0] & 0xFF)) | (static_cast<uint32_t>(qv[1] & 0xFF) << 8)
                          | (static_cast<uint32_t>(qv[2] & 0xFF) << 16) | (static_cast<uint32_t>(qv[3] & 0xFF) << 24);
        const uint32_t p1 = (static_cast<uint32_t>(qv[4] & 0xFF)) | (static_cast<uint32_t>(qv[5] & 0xFF) << 8)
                          | (static_cast<uint32_t>(qv[6] & 0xFF) << 16) | (static_cast<uint32_t>(qv[7] & 0xFF) << 24);
        *reinterpret_cast<uint2 *>(q_out + (size_t)m * H + base) = make_uint2(p0, p1);
        int lsum = (qv[0] + qv[1]) + (qv[2] + qv[3]) + (qv[4] + qv[5]) + (qv[6] + qv[7]);
        lsum = warp_sum_i(lsum);
        if (lane == 0) {
            sc_out[(size_t)m * n_groups + g] = __half_as_ushort(sh);
            gsum_out[(size_t)m * n_groups + g] = (float)lsum;
        }
    }
}

// Draft rotary pairs use single-precision frequencies and four warp sums.
extern "C" __global__ void draft_store(
    const float* qkv_f32,
    const float* q_norm_w,
    const float* k_norm_w,
    const int32_t* positions,
    const int32_t* d_n_valid,
    int K_block,
    int n_head_q,
    int n_head_kv,
    int head_dim,
    float rms_eps,
    float rope_theta,
    int swa_window,
    int is_inject,
    __half* q_out_f16,
    __half* k_dst_f16,
    __half* v_dst_f16)
{
    const int m = blockIdx.y;
    const int seq_id = 0;
    const int k_in_seq = (K_block > 0) ? (m % K_block) : m;
    if (d_n_valid != nullptr && k_in_seq >= d_n_valid[seq_id]) return;
    const int blk = blockIdx.x;
    const int d = threadIdx.x;
    const int wid = d >> 5;
    const int lane = d & 31;

    const int q_dim = is_inject ? 0 : (n_head_q * head_dim);
    const int kv_dim = n_head_kv * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const float * row = qkv_f32 + (size_t)m * stride;
    // Injection mode 2 uses the TreeStep depth but the physical row slot.
    const int pos = positions[1] + (is_inject == 2 ?
        reinterpret_cast<const unsigned char*>(positions + 4)[m] : m);
    const int swa_ring_cap = swa_window + 64;
    const size_t dst_slot = is_inject
        ? ((size_t)seq_id * (size_t)swa_ring_cap + (size_t)((positions[2] + m) % swa_ring_cap))
        : (size_t)m;

    __shared__ float smem4[4];
    __shared__ float smem_h[128];

    auto apply_rope = [&](float v) -> float {
        smem_h[d] = v;
        __syncthreads();
        const int half_d = head_dim >> 1;
        const int pi = (d < half_d) ? d : (d - half_d);
        const float freq = powf(rope_theta, -2.0f * (float)pi / (float)head_dim);
        float s, c;
        __sincosf((float)pos * freq, &s, &c);
        const float x0 = smem_h[pi];
        const float x1 = smem_h[pi + half_d];
        return (d < half_d) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    };

    if (!is_inject && blk < n_head_q) {
        const int h = blk;
        float v = row[h * head_dim + d];
        float sq = warp_sum(v * v);
        if (lane == 0) smem4[wid] = sq;
        __syncthreads();
        float rrms = rsqrtf((smem4[0] + smem4[1] + smem4[2] + smem4[3]) / (float)head_dim + rms_eps);
        v = apply_rope(v * rrms * q_norm_w[d]);
        q_out_f16[((size_t)m * n_head_q + h) * head_dim + d] = __float2half_rn(v);
    } else if (blk < (is_inject ? n_head_kv : n_head_q + n_head_kv)) {
        const int h = is_inject ? blk : (blk - n_head_q);
        float v = row[q_dim + h * head_dim + d];
        float sq = warp_sum(v * v);
        if (lane == 0) smem4[wid] = sq;
        __syncthreads();
        float rrms = rsqrtf((smem4[0] + smem4[1] + smem4[2] + smem4[3]) / (float)head_dim + rms_eps);
        v = apply_rope(v * rrms * k_norm_w[d]);
        k_dst_f16[((size_t)dst_slot * n_head_kv + h) * head_dim + d] = __float2half_rn(v);
    } else {
        const int h = is_inject ? (blk - n_head_kv) : (blk - n_head_q - n_head_kv);
        float v = row[q_dim + kv_dim + h * head_dim + d];
        v_dst_f16[((size_t)dst_slot * n_head_kv + h) * head_dim + d] = __float2half_rn(v);
    }
}

// Noncausal block attention. Eight independent KV splits per head.
extern "C" __global__ void draft_split(
    const __half* q_noise,
    const __half* k_cache,
    const __half* v_cache,
    const __half* k_noise,
    const __half* v_noise,
    const int32_t* d_step_args,
    int swa_window, int noise_rows,
    float* ws_attn)
{
    constexpr int N_SPLITS = 8;
    constexpr int TILE_T = 32;
    const int h_kv = blockIdx.x;
    const int sp   = blockIdx.y;
    const int tid_cta = threadIdx.x;
    const int wid  = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int groupID = lane >> 2;
    const int tidx = lane & 3;
    const int q_sub = wid >> 1;
    const int d_half = wid & 1;
    const int h_q = h_kv * 4 + q_sub;

    const int kv_len = d_step_args[1];
    const int swa_ring_cap = swa_window + 64;
    const int k_beg_all = max(0, kv_len - (swa_window - noise_rows));
    const int n_comm = kv_len - k_beg_all;
    const int total_k = n_comm + noise_rows;

    const int per_sp = (total_k + N_SPLITS - 1) / N_SPLITS;
    const int sp_beg = sp * per_sp;
    const int sp_end = min(total_k, sp_beg + per_sp);

    const size_t ws_split_base = (size_t)sp * 16ULL * 32ULL * 130ULL;
    if (sp_beg >= sp_end) {

        if (d_half == 0 && tidx == 0) {
            ws_attn[ws_split_base + ((size_t)groupID * 32 + h_q) * 130ULL + 128] = -FLT_MAX;
            ws_attn[ws_split_base + ((size_t)groupID * 32 + h_q) * 130ULL + 129] = 0.0f;
            ws_attn[ws_split_base + ((size_t)(groupID + 8) * 32 + h_q) * 130ULL + 128] = -FLT_MAX;
            ws_attn[ws_split_base + ((size_t)(groupID + 8) * 32 + h_q) * 130ULL + 129] = 0.0f;
        }
        return;
    }

    __shared__ __half smem_k[TILE_T][136];
    __shared__ __half smem_v[TILE_T][136];

    const float kq_scale = 0.08838834764831845f;
    const __half2 h_scale = __float2half2_rn(kq_scale);

    float o[8][4];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const uint4 * kc_u4 = reinterpret_cast<const uint4 *>(k_cache);
    const uint4 * vc_u4 = reinterpret_cast<const uint4 *>(v_cache);
    const uint4 * kn_u4 = reinterpret_cast<const uint4 *>(k_noise);
    const uint4 * vn_u4 = reinterpret_cast<const uint4 *>(v_noise);

    const __half2 * q_row0_h2 = reinterpret_cast<const __half2 *>(q_noise + ((size_t)groupID * 32 + h_q) * 128ULL);
    const __half2 * q_row1_h2 = reinterpret_cast<const __half2 *>(q_noise + ((size_t)(groupID + 8) * 32 + h_q) * 128ULL);

    for (int tb = sp_beg; tb < sp_end; tb += TILE_T) {
        const int tn = min(TILE_T, sp_end - tb);

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid_cta + it * 256;
            const int ti = idx >> 4;
            const int c8 = idx & 15;
            uint4 ku = make_uint4(0u, 0u, 0u, 0u);
            uint4 vu = make_uint4(0u, 0u, 0u, 0u);
            if (ti < tn) {
                const int ki = tb + ti;
                if (ki < n_comm) {
                    const size_t slot = (size_t)((k_beg_all + ki) % swa_ring_cap);
                    const size_t base = (slot * 8 + h_kv) * 16ULL + c8;
                    ku = __ldg(&kc_u4[base]);
                    vu = __ldg(&vc_u4[base]);
                } else {
                    const int ni = ki - n_comm;
                    const size_t base = ((size_t)ni * 8 + h_kv) * 16ULL + c8;
                    ku = __ldg(&kn_u4[base]);
                    vu = __ldg(&vn_u4[base]);
                }
            }
            *reinterpret_cast<uint4 *>(&smem_k[ti][c8 * 8]) = ku;
            *reinterpret_cast<uint4 *>(&smem_v[ti][c8 * 8]) = vu;
        }
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int kh = kd * 8;
            __half2 qa0 = __hmul2(__ldg(&q_row0_h2[kh + tidx]),     h_scale);
            __half2 qa1 = __hmul2(__ldg(&q_row1_h2[kh + tidx]),     h_scale);
            __half2 qa2 = __hmul2(__ldg(&q_row0_h2[kh + 4 + tidx]), h_scale);
            __half2 qa3 = __hmul2(__ldg(&q_row1_h2[kh + 4 + tidx]), h_scale);
            const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&qa0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&qa1);
            const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&qa2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&qa3);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kt_row = nt * 8 + groupID;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&smem_k[kt_row][kd * 16 + tidx * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&smem_k[kt_row][kd * 16 + 8 + tidx * 2]);
                mma_m16n8k16_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        float tm0 = m0, tm1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + tidx * 2;
            const int c1 = c0 + 1;
            if (c0 >= tn) { s[nt][0] = -FLT_MAX; s[nt][2] = -FLT_MAX; }
            if (c1 >= tn) { s[nt][1] = -FLT_MAX; s[nt][3] = -FLT_MAX; }
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - tm0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - tm1);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o[dn][0] *= alpha0; o[dn][1] *= alpha0;
            o[dn][2] *= alpha1; o[dn][3] *= alpha1;
        }
        m0 = tm0; m1 = tm1;

        float p[4][4];
        float dl0 = 0.0f, dl1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + tidx * 2;
            const int c1 = c0 + 1;
            p[nt][0] = (c0 < tn) ? __expf(s[nt][0] - m0) : 0.0f;
            p[nt][1] = (c1 < tn) ? __expf(s[nt][1] - m0) : 0.0f;
            p[nt][2] = (c0 < tn) ? __expf(s[nt][2] - m1) : 0.0f;
            p[nt][3] = (c1 < tn) ? __expf(s[nt][3] - m1) : 0.0f;
            dl0 += p[nt][0] + p[nt][1];
            dl1 += p[nt][2] + p[nt][3];
        }
        dl0 += __shfl_xor_sync(0xffffffffu, dl0, 1);
        dl0 += __shfl_xor_sync(0xffffffffu, dl0, 2);
        dl1 += __shfl_xor_sync(0xffffffffu, dl1, 1);
        dl1 += __shfl_xor_sync(0xffffffffu, dl1, 2);
        l0 += dl0;
        l1 += dl1;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int nt0 = kt * 2;
            const int nt1 = kt * 2 + 1;
            const uint32_t p0 = f2_to_h2_u32(make_float2(p[nt0][0], p[nt0][1]));
            const uint32_t p1 = f2_to_h2_u32(make_float2(p[nt0][2], p[nt0][3]));
            const uint32_t p2 = f2_to_h2_u32(make_float2(p[nt1][0], p[nt1][1]));
            const uint32_t p3 = f2_to_h2_u32(make_float2(p[nt1][2], p[nt1][3]));
            const int t0 = kt * 16 + tidx * 2;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const int d_col = d_half * 64 + dn * 8 + groupID;
                const uint32_t b0 = pack_h2_u32(smem_v[t0][d_col],     smem_v[t0 + 1][d_col]);
                const uint32_t b1 = pack_h2_u32(smem_v[t0 + 8][d_col], smem_v[t0 + 9][d_col]);
                mma_m16n8k16_f16(o[dn][0], o[dn][1], o[dn][2], o[dn][3], p0, p1, p2, p3, b0, b1);
            }
        }
        __syncthreads();
    }

    float * dst0 = ws_attn + ws_split_base + ((size_t)groupID * 32 + h_q) * 130ULL;
    float * dst1 = ws_attn + ws_split_base + ((size_t)(groupID + 8) * 32 + h_q) * 130ULL;
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int d_out = d_half * 64 + dn * 8 + tidx * 2;
        *reinterpret_cast<float2 *>(dst0 + d_out) = make_float2(o[dn][0], o[dn][1]);
        *reinterpret_cast<float2 *>(dst1 + d_out) = make_float2(o[dn][2], o[dn][3]);
    }
    if (d_half == 0 && tidx == 0) {
        dst0[128] = m0; dst0[129] = l0;
        dst1[128] = m1; dst1[129] = l1;
    }
}
extern "C" __global__ void draft_combine_quant(
    const float* ws_attn,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    constexpr int N_SPLITS = 8;
    const int g   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_q = (g << 1) + (tid >> 7);
    const int d   = tid & 127;

    const size_t head_off = ((size_t)tok * 32 + h_q) * 130ULL;
    const size_t split_stride = 16ULL * 32ULL * 130ULL;

    float m_tot = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        const float ls = ws_attn[(size_t)s * split_stride + head_off + 129];
        if (ls > 0.0f) {
            m_tot = fmaxf(m_tot, ws_attn[(size_t)s * split_stride + head_off + 128]);
        }
    }
    float o_acc = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < N_SPLITS; ++s) {
        const float ls = ws_attn[(size_t)s * split_stride + head_off + 129];
        if (ls > 0.0f) {
            const float ms = ws_attn[(size_t)s * split_stride + head_off + 128];
            const float w = __expf(ms - m_tot);
            o_acc = fmaf(ws_attn[(size_t)s * split_stride + head_off + d], w, o_acc);
            l_tot = fmaf(ls, w, l_tot);
        }
    }
    const float val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;

    __shared__ float smem[8];
    __shared__ int smem_i[8];
    float am = warp_max_f(fabsf(val));
    if (lane == 0) smem[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max_f(v);
        if (lane == 0) {
            const __half sh = __float2half(fmaxf(v / 127.0f, 5.96046448e-8f));
            sc_out[(size_t)tok * 16 + g] = __half_as_ushort(sh);
            smem[0] = __half2float(sh);
        }
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    const int qv = max(-127, min(127, __float2int_rn(val * inv_s)));
    q_out[(size_t)tok * 4096 + (size_t)g * 256 + tid] = (int8_t)qv;
    const int qs = warp_sum_i(qv);
    if (lane == 0) smem_i[wid] = qs;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += smem_i[k];
        gsum_out[(size_t)tok * 16 + g] = (float)tot;
    }
}

// The anchor occupies slot zero. Each later choice conditions the next.
extern "C" __global__ void selector_walk(
    const float* gate_f32,
    const __half* pred_codebook,
    const __half* succ_codebook,
    const int32_t* cand_ids,
    const float* cand_unary,
    const int32_t* noise_toks,
    int K_block,
    int32_t* draft_tokens_out,
    float* selector_scores)
{
    const int seq = blockIdx.x;
    const int d = threadIdx.x;
    const int wid = d >> 5;
    const int lane = d & 31;
    const int k_draft = K_block - 1;
    const size_t seq_draft_off = (size_t)seq * k_draft;
    const size_t seq_blk_off = (size_t)seq * K_block;

    __shared__ float s_cond[256];
    __shared__ int32_t s_prev_tok;
    __shared__ float s_scores[16];

    if (d == 0) {
        s_prev_tok = noise_toks[seq_blk_off];
        draft_tokens_out[seq_blk_off] = s_prev_tok;
    }
    __syncthreads();

    for (int pos = 0; pos < k_draft; ++pos) {
        const size_t p_idx = seq_draft_off + pos;
        const int32_t ptok = s_prev_tok;
        s_cond[d] = __half2float(__ldg(&pred_codebook[(size_t)ptok * 256 + d])) * gate_f32[p_idx * 256 + d];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int k = wid + pass * 8;
            const int32_t ctok = cand_ids[p_idx * 16 + k];
            const __half * sc_row = succ_codebook + (size_t)ctok * 256;
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = r * 32 + lane;
                dot = fmaf(s_cond[idx], __half2float(__ldg(&sc_row[idx])), dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                const float score = dot + cand_unary[p_idx * 16 + k];
                s_scores[k] = score;
                if (selector_scores) selector_scores[p_idx * 16 + k] = score;
            }
        }
        __syncthreads();

        if (d == 0) {
            int best_k = 0;
            float best_s = s_scores[0];
            for (int k = 1; k < 16; ++k) {
                if (s_scores[k] > best_s) { best_s = s_scores[k]; best_k = k; }
            }
            const int32_t chosen = cand_ids[p_idx * 16 + best_k];
            s_prev_tok = chosen;
            draft_tokens_out[seq_blk_off + pos + 1] = chosen;
        }
        __syncthreads();
    }
}

// Keep the independent draft and target arrays for host prefix verification.
// Reply starts with the committed input count followed by emitted predictions.
// Preserve a checked panel before the next replay overwrites reply[0..32].
// Only used on a blocking stream with room for the entire chain.
extern "C" __global__ void advance_greedy(int* step, int* reply, int slot, int ring)
{
    int i = threadIdx.x;
    if (i < 33) reply[slot*33+i] = reply[i];
    if (i == 0) {
        int count = reply[0];
        if (count > 0 && count <= step[3]) {
            step[0] = reply[count];
            step[1] += count;
            step[2] = ring ? step[1] % ring : step[1];
        }
    }
}

extern "C" __global__ void verify_greedy(
    const int* predictions, const int* tokens, int rows, int vocab, int* reply, const int* step)
{
    rows = min(rows, step[3]);
    int i = threadIdx.x;
    if (i < 16) {
        reply[1+i] = i < rows ? predictions[i] : 0;
        reply[17+i] = i < rows ? tokens[i] : 0;
    }
    if (!i) {
        int count = 0;
        do {
            int t = predictions[count++];
            if (t < 0 || t >= vocab) { count = 0; break; }
            if (count == rows || t != tokens[count]) break;
        } while (count < rows);
        reply[0] = count;
    }
}

// Same ABI as the direct attention and compaction kernels.
struct TreeStep {
    int anchor, pos, ring, live;
    unsigned char depth[64], parent[64];
    unsigned long long anc_mask[64];
};
static_assert(sizeof(TreeStep) == 656, "TreeStep ABI");

// One CTA. Only lane zero edits the frontier. At most 8 + 3*62 entries
// are live before a pop. Each parent is expanded just once.
extern "C" __global__ void selector_pastree(
    const float* gate_f32, const __half* pred_codebook, const __half* succ_codebook,
    const int32_t* cand_ids, const float* cand_unary, const int32_t* noise_toks,
    int K_tree, float inv_tau, int32_t* tree_tokens_out, int32_t* step_out)
{
    __shared__ float cond[256], scores[16], logp[64], heap[256];
    __shared__ unsigned short meta[256];
    __shared__ int tok[64], live;
    __shared__ unsigned char depth[64], parent[64];
    __shared__ unsigned long long anc[64];
    const int d = threadIdx.x, lane = d & 31;
    int size = 0;
    if (!d) {
        live = 1;
        tok[0] = noise_toks[0];
        depth[0] = 0;
        parent[0] = 255;
        anc[0] = 1;
        logp[0] = 0;
    }
    __syncthreads();
    for (int n = 1; n < K_tree; ++n) {
        const int u = n-1;
        const int pos = u < live ? depth[u] : 15;
        if (pos < 15)
            cond[d] = __half2float(__ldg(pred_codebook + (size_t)tok[u]*256+d)) * gate_f32[pos*256+d];
        __syncthreads();
        if (pos < 15) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int k = (d >> 5) + pass*8;
                int id = cand_ids[pos*16+k];
                const __half* row = succ_codebook + (size_t)id*256;
                float dot = 0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int i = r*32+lane;
                    dot = fmaf(cond[i], __half2float(__ldg(row+i)), dot);
                }
                dot = warp_sum(dot);
                if (!lane) scores[k] = dot + cand_unary[pos*16+k];
            }
        }
        __syncthreads();
        if (!d) {
            if (pos < 15) {
                float peak = scores[0];
                for (int k = 1; k < 16; ++k) peak = fmaxf(peak, scores[k]);
                // Shift before scaling to avoid cancellation at low temperature.
                float sum = 0;
                for (int k = 0; k < 16; ++k)
                    sum += expf((scores[k]-peak)*inv_tau);
                float base = logp[u] - logf(sum);
                unsigned used = 0;
                const int max_b = pos == 0 ? 8 : 4;
                #pragma unroll 1
                for (int b = 0; b < max_b; ++b) {
                    int best = -1;
                    float high = -FLT_MAX;
                    #pragma unroll 1
                    for (int k = 0; k < 16; ++k) {
                        if (!(used & (1u<<k)) && scores[k] > high) {
                            high = scores[k];
                            best = k;
                        }
                    }
                    if (best < 0) break;
                    int id = cand_ids[pos*16+best];
                    for (int k = 0; k < 16; ++k)
                        if (cand_ids[pos*16+k] == id) used |= 1u<<k;
                    float score = base + (high-peak)*inv_tau;
                    int i = size++;
                    while (i > 0) {
                        int j = (i-1)/2;
                        if (heap[j] >= score) break;
                        heap[i] = heap[j];
                        meta[i] = meta[j];
                        i = j;
                    }
                    heap[i] = score;
                    meta[i] = (u<<8) | ((pos+1)<<4) | best;
                }
            }
            if (size) {
                int entry = meta[0], p = entry>>8, level = (entry>>4)&15;
                tok[n] = cand_ids[(level-1)*16+(entry&15)];
                parent[n] = p;
                depth[n] = level;
                anc[n] = anc[p] | (1ULL<<n);
                logp[n] = heap[0];
                live = n+1;
                float tail = heap[--size];
                unsigned short tag = meta[size];
                int i = 0;
                while (2*i+1 < size) {
                    int j = 2*i+1;
                    if (j+1 < size && heap[j+1] > heap[j]) ++j;
                    if (heap[j] <= tail) break;
                    heap[i] = heap[j];
                    meta[i] = meta[j];
                    i = j;
                }
                heap[i] = tail;
                meta[i] = tag;
            }
        }
        __syncthreads();
    }
    TreeStep* ts = reinterpret_cast<TreeStep*>(step_out);
    if (!d) ts->live = live;
    if (d < K_tree) tree_tokens_out[d] = d < live ? tok[d] : tok[0];
    if (d < 64) {
        ts->depth[d] = d < live ? depth[d] : 0;
        ts->parent[d] = d < live ? parent[d] : 255;
        ts->anc_mask[d] = d < live ? anc[d] : 0;
    }
}

// The unused draft tail must mismatch even a correction of token zero.
// For a partial path the unused final prediction carries the physical
// logits row. A full 16-node path necessarily ends at row 15.
extern "C" __global__ void verify_tree_greedy(
    const int* predictions, const int* tokens, int vocab, int* reply, int* step)
{
    if (threadIdx.x) return;
    TreeStep* ts = reinterpret_cast<TreeStep*>(step);
    unsigned char* path = reinterpret_cast<unsigned char*>(ts+1);
    int count = 0, at = 0;
    int live = min(ts->live, 16);
    for (int i = 0; i < 16; ++i) {
        reply[1+i] = 0;
        reply[17+i] = -1;
    }
    while (at < live) {
        int pred = predictions[at];
        if (pred < 0 || pred >= vocab) { count = 0; break; }
        path[count] = at;
        reply[1+count] = pred;
        reply[17+count] = tokens[at];
        ++count;
        int c = at+1;
        while (c < live && (ts->parent[c] != at || tokens[c] != pred)) ++c;
        if (c == live) break;
        at = c;
    }
    if (count < 16) reply[16] = at;
    reply[0] = count;
    ts->live = count;
}
