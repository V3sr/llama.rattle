#include <cuda_fp16.h>
#include <stdint.h>

// Embeddings are row-major W4, unlike tiled projection weights.
extern "C" __global__ void embed_lookup(
    const int* tokens, const uint8_t* packed, const half2* so, int width, int vocab, float* out)
{
    int r = blockIdx.y, c = blockIdx.x*256 + threadIdx.x;
    int t = tokens[r];
    if (t < 0 || t >= vocab) t = 0;
    size_t p = size_t(t)*width + c;
    float2 s = __half22float2(so[p/256]);
    out[r*width+c] = (float((packed[p/2] >> (4*(c%2))) & 15) + s.y) * s.x;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_int(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float * smem8) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) smem8[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem8[w];
        smem8[0] = tot;
    }
    __syncthreads();
    float result = smem8[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float * smem8) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_reduce_max(v);
    if (lane == 0) smem8[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, smem8[w]);
        smem8[0] = mx;
    }
    __syncthreads();
    float result = smem8[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ __half compute_act_scale_f16(float amax, float & scale_f32) {
    const float min_scale = 5.9604644775390625e-8f;
    __half sh = __float2half_rn(fmaxf(amax / 127.0f, min_scale));
    float sf = __half2float(sh);
    if (sf == 0.0f) {
        sh = __float2half_rn(min_scale);
        sf = __half2float(sh);
    }
    scale_f32 = sf;
    return sh;
}

// Muse first layer uses two RMS reductions, the first without weights.
extern "C" __global__ void embed_prenorm_quant(
    const int32_t* token_ids,
    const uint8_t* embed_packed,
    const __half2* embed_so,
    const float* l0_attn_norm_w,
    int H,
    float rms_eps,
    float* residual_out,
    int8_t* act_q_out,
    __half* act_scale_f16_out,
    float* act_gsum_out)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int tok = token_ids[m];
    const int n_groups = H >> 8;

    const uint8_t * ep_row = embed_packed + (size_t)tok * (H >> 1);
    const __half2 * so_row = embed_so + (size_t)tok * n_groups;
    float * res_row = residual_out + (size_t)m * H;

    __shared__ float smem[8];

    float sq = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int j = (g << 8) + tid;
        const uint8_t byte = ep_row[j >> 1];
        const float q = (float)((j & 1) ? (byte >> 4) : (byte & 0x0Fu));
        const float2 so = __half22float2(so_row[g]);
        const float val = (q + so.y) * so.x;
        res_row[j] = val;
        sq += val * val;
    }
    const float sum_sq1 = block_reduce_sum_256(sq, smem);
    const float rrms1 = rsqrtf(sum_sq1 / (float)H + rms_eps);

    float sq2 = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int j = (g << 8) + tid;
        const float v = res_row[j] * rrms1;
        res_row[j] = v;
        sq2 += v * v;
    }
    const float sum_sq2 = block_reduce_sum_256(sq2, smem);
    const float rrms2 = rsqrtf(sum_sq2 / (float)H + rms_eps);

    int8_t * q_row = act_q_out + (size_t)m * H;
    __half * sc_row = act_scale_f16_out + (size_t)m * n_groups;
    float * gsum_row = act_gsum_out + (size_t)m * n_groups;
    __shared__ int smem_i[8];
    __shared__ float s_inv_scale;
    for (int g = 0; g < n_groups; ++g) {
        const int j = (g << 8) + tid;
        const float y = res_row[j] * rrms2 * l0_attn_norm_w[j];
        const float gmax = block_reduce_max_256(fabsf(y), smem);
        if (tid == 0) {
            float sf;
            sc_row[g] = compute_act_scale_f16(gmax, sf);
            s_inv_scale = 1.0f / sf;
        }
        __syncthreads();
        int qv = (int)fminf(fmaxf(rintf(y * s_inv_scale), -127.0f), 127.0f);
        q_row[j] = (int8_t)qv;
        qv = warp_reduce_sum_int(qv);
        if (lane == 0) smem_i[wid] = qv;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem_i[w];
            gsum_row[g] = (float)tot;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float post_sum(float v, float * smem8) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) smem8[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? smem8[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_xor_sync(0xffffffffu, wv, off);
        }
        if (lane == 0) smem8[0] = wv;
    }
    __syncthreads();
    const float out = smem8[0];
    __syncthreads();
    return out;
}


// Issue independent weight and residual reads before the first reduction.
// The full Muse width needs no per-group predicates. Keep both RMS sums
// in ascending group order for every thread, including smaller widths.
template<int Groups, bool Full>
__device__ __forceinline__ float post_res_update(
    const float *sub_row, const float *post_norm_w, float *res_row,
    int H, float post_eps, float *tap, int stride, float *saved, float *smem_f)
{
    const int m = blockIdx.x, tid = threadIdx.x, n_groups = H >> 8;
    float reg[Groups], weight[Groups], prior[Groups];

    float sq1 = 0.0f;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if (Full || g < n_groups) {
            const float v = __ldg(sub_row + (g << 8) + tid);
            reg[g] = v;
            weight[g] = __ldg(post_norm_w + (g << 8) + tid);
            prior[g] = res_row[(g << 8) + tid];
            sq1 += v * v;
        }
    }
    const float rrms_post =
        rsqrtf(post_sum(sq1, smem_f) / static_cast<float>(H) + post_eps);

    float sq2 = 0.0f;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if (Full || g < n_groups) {
            const int j = (g << 8) + tid;
            const float nr = fmaf(reg[g] * rrms_post, weight[g], prior[g]);
            saved[j] = nr;
            res_row[j] = nr;
            if (tap) tap[m*stride+j] = nr;
            sq2       += nr * nr;
        }
    }
    return sq2;
}

// Fuse the normalized residual, optional feature tap and next projection input.
extern "C" __global__ void post_res_quant(
    const float* sublayer_out_f32,
    const float* post_norm_w,
    const float* next_pre_norm_w,
    float* residual_io,
    int H,
    float post_eps,
    float pre_eps,
    int8_t* act_q_out,
    __half* act_scale_f16_out,
    float* act_gsum_out, float* tap, int stride)
{
    constexpr int MAX_H_GROUPS = 26;
    const int m        = blockIdx.x;
    const int tid      = threadIdx.x;
    const int n_groups = H >> 8;
    // Keep the strided RMS accumulation order. The second post_sum
    // synchronizes the shared handoff to contiguous quantization lanes.
    __shared__ __align__(16) float saved[MAX_H_GROUPS * 256];

    const float * sub_row = sublayer_out_f32 + static_cast<size_t>(m) * H;
    float *       res_row = residual_io + static_cast<size_t>(m) * H;
    int8_t *      q_row   = act_q_out + static_cast<size_t>(m) * H;
    float *    gsum_row   = act_gsum_out + static_cast<size_t>(m) * n_groups;

    __shared__ float smem_f[8];
    if (n_groups <= MAX_H_GROUPS) {
        const float sq2 = n_groups == MAX_H_GROUPS
            ? post_res_update<MAX_H_GROUPS, true>(sub_row, post_norm_w, res_row, H, post_eps, tap, stride, saved, smem_f)
            : post_res_update<MAX_H_GROUPS, false>(sub_row, post_norm_w, res_row, H, post_eps, tap, stride, saved, smem_f);
        const float rrms_pre =
            rsqrtf(post_sum(sq2, smem_f) / static_cast<float>(H) + pre_eps);

        {
            __half * sc_row = act_scale_f16_out + static_cast<size_t>(m) * n_groups;
            const int wid = tid >> 5;
            const int lane = tid & 31;
            for (int g = wid; g < n_groups; g += 8) {
                const int base = (g << 8) + (lane << 3);
                float y[8];
                float lmax = 0.0f;
                const float4 r0 = *reinterpret_cast<const float4 *>(saved + base);
                const float4 r1 = *reinterpret_cast<const float4 *>(saved + base + 4);
                const float4 w0 = __ldg(reinterpret_cast<const float4 *>(next_pre_norm_w + base));
                const float4 w1 = __ldg(reinterpret_cast<const float4 *>(next_pre_norm_w + base + 4));
                y[0] = r0.x * rrms_pre * (w0.x); lmax = fmaxf(lmax, fabsf(y[0]));
                y[1] = r0.y * rrms_pre * (w0.y); lmax = fmaxf(lmax, fabsf(y[1]));
                y[2] = r0.z * rrms_pre * (w0.z); lmax = fmaxf(lmax, fabsf(y[2]));
                y[3] = r0.w * rrms_pre * (w0.w); lmax = fmaxf(lmax, fabsf(y[3]));
                y[4] = r1.x * rrms_pre * (w1.x); lmax = fmaxf(lmax, fabsf(y[4]));
                y[5] = r1.y * rrms_pre * (w1.y); lmax = fmaxf(lmax, fabsf(y[5]));
                y[6] = r1.z * rrms_pre * (w1.z); lmax = fmaxf(lmax, fabsf(y[6]));
                y[7] = r1.w * rrms_pre * (w1.w); lmax = fmaxf(lmax, fabsf(y[7]));
                const float gmax = warp_reduce_max(lmax);
                float sf;
                __half sh = compute_act_scale_f16(gmax, sf);
                if (lane == 0) sc_row[g] = sh;
                const float inv_s = 1.0f / sf;
                int qv[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) qv[k] = int(fminf(fmaxf(rintf(y[k] * inv_s), -127.f), 127.f));
                const uint32_t p0 = (static_cast<uint32_t>(qv[0] & 0xFF)) | (static_cast<uint32_t>(qv[1] & 0xFF) << 8)
                                  | (static_cast<uint32_t>(qv[2] & 0xFF) << 16) | (static_cast<uint32_t>(qv[3] & 0xFF) << 24);
                const uint32_t p1 = (static_cast<uint32_t>(qv[4] & 0xFF)) | (static_cast<uint32_t>(qv[5] & 0xFF) << 8)
                                  | (static_cast<uint32_t>(qv[6] & 0xFF) << 16) | (static_cast<uint32_t>(qv[7] & 0xFF) << 24);
                *reinterpret_cast<uint2 *>(q_row + base) = make_uint2(p0, p1);
                int lsum = (qv[0] + qv[1]) + (qv[2] + qv[3]) + (qv[4] + qv[5]) + (qv[6] + qv[7]);
                lsum = __reduce_add_sync(0xffffffffu, lsum);
                if (lane == 0) gsum_row[g] = static_cast<float>(lsum);
            }
        }
    }
}

extern "C" __global__ void res_rms_quant(
    float* res_io,
    const float* branch,
    const float* norm_w,
    float* tap_out,
    int tap_offset_h,
    int tap_stride_h,
    int M,
    int H,
    float eps,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = H >> 8;

    __shared__ float s_warp[8];
    __shared__ float s_inv_rms;

    float * row = res_io + static_cast<size_t>(m) * H;
    const float * b_row = branch ? (branch + static_cast<size_t>(m) * H) : nullptr;
    float * t_row = tap_out ? (tap_out + static_cast<size_t>(m) * tap_stride_h + tap_offset_h) : nullptr;

    __shared__ float saved[4096];
    float sum_sq = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int c = (g << 8) + tid;
        float v = row[c];
        if (b_row) {
            v += b_row[c];
            row[c] = v;
        }
        if (t_row) {
            t_row[c] = v;
        }
        if (H == 4096) saved[c] = v;
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    int8_t * q_row = q_out + static_cast<size_t>(m) * H;
    uint16_t * sc_row = sc_out + static_cast<size_t>(m) * n_groups;
    float * gs_row = gsum_out + static_cast<size_t>(m) * n_groups;

    // RMS reduction above makes every residual write visible. Let each
    // warp quantize a full group, preserving the original FP16 scale.
    for (int g = warp; g < n_groups; g += 8) {
        const int base = (g << 8) + lane;
        float y[8];
        float peak = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = base + 32*j;
            y[j] = (H == 4096 ? saved[c] : row[c]) * inv_rms * norm_w[c];
            peak = fmaxf(peak, fabsf(y[j]));
        }
        const float amax = warp_reduce_max(peak);
        const float raw_sc = fmaxf(amax * (1.0f / 127.0f), 5.960464477539063e-8f);
        const __half sc_h = __float2half_rn(raw_sc);
        if (lane == 0) sc_row[g] = __half_as_ushort(sc_h);
        const float inv_s = 1.0f / __half2float(sc_h);
        int sum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int qi = static_cast<int>(rintf(y[j] * inv_s));
            qi = min(127, max(-127, qi));
            q_row[base + 32*j] = static_cast<int8_t>(qi);
            sum += qi;
        }
        sum = __reduce_add_sync(0xffffffff, sum);
        if (lane == 0) gs_row[g] = static_cast<float>(sum);
    }
}

extern "C" __global__ void swiglu_quant(
    const float* gate_up,
    int M,
    int FF,
    int8_t* q_out,
    uint16_t* sc_out,
    float* gsum_out)
{
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int n_groups = FF >> 8;
    if (g >= n_groups || m >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = (g << 8) + tid;

    const float * row = gate_up + static_cast<size_t>(m) * (2 * FF);
    const float gv = row[c];
    const float uv = row[FF + c];
    const float silu = gv / (1.0f + expf(-gv));
    const float y = silu * uv;

    __shared__ float s_warp[8];
    __shared__ float s_scale;
    float amax = fabsf(y);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mval = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            mval = fmaxf(mval, __shfl_xor_sync(0xffffffffu, mval, off));
        }
        if (lane == 0) {
            const float raw_sc = fmaxf(mval * (1.0f / 127.0f), 5.960464477539063e-8f);
            const __half sc_h = __float2half_rn(raw_sc);
            s_scale = __half2float(sc_h);
            sc_out[static_cast<size_t>(m) * n_groups + g] = static_cast<uint16_t>(__half_as_ushort(sc_h));
        }
    }
    __syncthreads();
    const float inv_s = 1.0f / s_scale;
    int qi = static_cast<int>(rintf(y * inv_s));
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    q_out[static_cast<size_t>(m) * FF + c] = static_cast<int8_t>(qi);

    int qsum = qi;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }
    if (lane == 0) s_warp[warp] = static_cast<float>(qsum);
    __syncthreads();
    if (warp == 0) {
        float gsum = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
        }
        if (lane == 0) gsum_out[static_cast<size_t>(m) * n_groups + g] = gsum;
    }
}
