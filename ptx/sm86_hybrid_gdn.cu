#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <float.h>

// Single-token kernels for 16 key heads, 48 value heads and 128 channels.
__device__ float block_sum(float x) {
    __shared__ float sums[8];
    int t = threadIdx.x;
    for (int d=16; d; d/=2) x += __shfl_xor_sync(0xffffffff,x,d);
    if (!(t%32)) sums[t/32] = x;
    __syncthreads();
    x = 0;
    for (int i=0; i<blockDim.x/32; ++i) x += sums[i];
    __syncthreads();
    return x;
}

extern "C" __global__ void gdn_ba(
    const signed char* codes, const half* scales, const float* weights, float* ba)
{
    codes += blockIdx.y*5120;
    scales += blockIdx.y*20;
    ba += blockIdx.y*96;
    float sum = 0;
    int row = blockIdx.x;
    for (int i=threadIdx.x; i<5120; i+=256)
        sum += codes[i]*float(scales[i/256])*weights[row*5120+i];
    sum = block_sum(sum);
    if (!threadIdx.x) ba[row] = sum;
}

extern "C" __global__ void gdn_conv(float* x, const float* weights, float* history)
{
    int i = blockIdx.x*128+threadIdx.x;
    float a = history[i], b = history[i+10240], c = history[i+20480], d = x[i];
    history[i] = b;
    history[i+10240] = c;
    history[i+20480] = d;
    const float* w = weights+4*i;
    float v = fmaf(d,w[3],fmaf(c,w[2],fmaf(b,w[1],a*w[0])));
    v /= 1.f+expf(-v);
    if (i < 4096) {
        v *= rsqrtf(block_sum(v*v)+1e-6f);
        if (i < 2048) v *= 0.08838834764831845f;
    }
    x[i] = v;
}

// One lane owns a value coordinate. Keep the state key-major so that
// adjacent lanes read and write adjacent words throughout both passes.
extern "C" __global__ void gdn_delta(
    const float* x, const float* ba, const float* log_a, const float* bias,
    const float* norm, float* state, float* out)
{
    int h = blockIdx.x, lane = threadIdx.x, col = h*128+lane;
    float z = ba[48+h]+bias[h];
    float decay = expf(-expf(log_a[h])*(fmaxf(z,0.f)+log1pf(expf(-fabsf(z)))));
    float beta = 1.f/(1.f+expf(-ba[h]));
    const float* q = x+(h/3)*128;
    const float* k = q+2048;
    float* s = state+h*16384+lane;
    float estimate = 0;
    #pragma unroll 4
    for (int j=0; j<128; ++j)
        estimate = __fmaf_rn(__fmul_rn(decay,s[128*j]),k[j],estimate);
    float delta = beta*(x[4096+col]-estimate);
    float result = 0;
    #pragma unroll 4
    for (int j=0; j<128; ++j) {
        float value = __fmaf_rn(delta,k[j],__fmul_rn(decay,s[128*j]));
        s[128*j] = value;
        result = __fmaf_rn(value,q[j],result);
    }
    float gate = x[10240+col];
    out[col] = result*rsqrtf(block_sum(result*result)/128.f+1e-6f)*norm[lane]
               *gate/(1.f+expf(-gate));
}

// The verifier never mutates the recurrent state. One journal row contains
// the unfiltered input, normalized keys, innovations and decays. Reapply
// exactly the accepted rank-one updates, preserving FP32 rounding order.
constexpr int matrix_words = 48*128*128;
constexpr int layer_words = matrix_words + 3*10240;
constexpr int record_words = 10240+2048+6144+48;

extern "C" __global__ void gdn_filter(
    float* x, const float* weights, const float* state, float* journal, int rows)
{
    int i = blockIdx.x*128+threadIdx.x;
    const float* history = state+matrix_words+i;
    float a = history[0], b = history[10240], c = history[20480];
    const float* w = weights+4*i;
    for (int r=0; r<rows; ++r) {
        float d = x[r*16384+i];
        journal[r*record_words+i] = d;
        float v = fmaf(d,w[3],fmaf(c,w[2],fmaf(b,w[1],a*w[0])));
        v /= 1.f+expf(-v);
        if (i < 4096) {
            v *= rsqrtf(block_sum(v*v)+1e-6f);
            if (i < 2048) v *= 0.08838834764831845f;
            else journal[r*record_words+10240+i-2048] = v;
        }
        x[r*16384+i] = v;
        a = b;
        b = c;
        c = d;
    }
}

// A warp owns 32 adjacent columns. Keep a column in registers across
// the block so the full recurrent matrix is read just once per verify.
extern "C" __global__ void gdn_verify(
    const float* x, const float* ba, const float* log_a, const float* bias,
    const float* state, float* journal, float* out, int rows)
{
    int col = blockIdx.x*32+threadIdx.x, h = col/128;
    const float* src = state+h*16384+col%128;
    float values[128];
    #pragma unroll
    for (int j=0; j<128; ++j) values[j] = src[128*j];
    #pragma unroll 1
    for (int r=0; r<rows; ++r) {
        const float* q = x+r*16384+(h/3)*128;
        const float* k = q+2048;
        float z = ba[r*96+48+h]+bias[h];
        float decay = expf(-expf(log_a[h])*(fmaxf(z,0.f)+log1pf(expf(-fabsf(z)))));
        float beta = 1.f/(1.f+expf(-ba[r*96+h]));
        float estimate = 0;
        #pragma unroll
        for (int j=0; j<128; ++j) {
            values[j] = __fmul_rn(decay,values[j]);
            estimate = __fmaf_rn(values[j],k[j],estimate);
        }
        float delta = beta*(x[r*16384+4096+col]-estimate);
        journal[r*record_words+12288+col] = delta;
        if (col%128 == 0) journal[r*record_words+18432+h] = decay;
        float result = 0;
        #pragma unroll
        for (int j=0; j<128; ++j) {
            values[j] = __fmaf_rn(delta,k[j],values[j]);
            result = __fmaf_rn(values[j],q[j],result);
        }
        out[r*6144+col] = result;
    }
}

extern "C" __global__ void gdn_gate(const float* x, const float* norm, float* out)
{
    int col = blockIdx.x*128+threadIdx.x;
    int index = blockIdx.y*6144+col;
    float result = out[index], gate = x[blockIdx.y*16384+10240+col];
    out[index] = result*rsqrtf(block_sum(result*result)/128.f+1e-6f)*norm[threadIdx.x]
                 *gate/(1.f+expf(-gate));
}

extern "C" __global__ void gdn_commit(
    float* state, const float* journal, const int* reply, int rows)
{
    int i = blockIdx.x*256+threadIdx.x;
    int n = reply[0];
    if (n <= 0 || n > rows) return;
    state += blockIdx.y*layer_words;
    journal += blockIdx.y*rows*record_words;
    if (i >= matrix_words) {
        int c = i-matrix_words;
        if (c >= 10240) return;
        float* hist = state+matrix_words+c;
        float a = hist[0], b = hist[10240], d = hist[20480];
        for (int r=0; r<n; ++r) {
            a = b;
            b = d;
            d = journal[r*record_words+c];
        }
        hist[0] = a;
        hist[10240] = b;
        hist[20480] = d;
        return;
    }
    int h = i/16384, key = (h/3)*128+(i/128)%128, col = h*128+i%128;
    float v = state[i];
    for (int r=0; r<n; ++r) {
        const float* rec = journal+r*record_words;
        v = __fmaf_rn(rec[12288+col],rec[10240+key],__fmul_rn(rec[18432+h],v));
    }
    state[i] = v;
}

// A bitwise copy in either direction includes both the delta and FIR state.
extern "C" __global__ void gdn_checkpoint(const unsigned int* src, unsigned int* dst, int count)
{
    int i = blockIdx.x*256+threadIdx.x;
    if (i < count) dst[i] = src ? src[i] : 0;
}

extern "C" __global__ void hybrid_rope(
    const float* x, const float* qw, const float* kw, const int* step,
    half* query, half* keys, half* values)
{
    __shared__ float head[256];
    int h = blockIdx.x, i = threadIdx.x, pos = step[1];
    if (blockIdx.y >= step[3]) return;
    pos += blockIdx.y;
    x += blockIdx.y*14336;
    query += blockIdx.y*6144;
    bool q = h < 24;
    int index = (q ? 2*h : h+24)*256+i;
    float v = x[index];
    v *= rsqrtf(block_sum(v*v)/256.f+1e-6f)*(q ? qw[i] : kw[i]);
    head[i] = v;
    __syncthreads();
    if (i < 64) {
        float sn, cs;
        double angle = double(pos)*pow(10000000.0,-double(i%32)/32.0);
        sincosf(float(angle),&sn,&cs);
        v = v*cs + (i<32 ? -head[i+32] : head[i-32])*sn;
    }
    if (q) query[h*256+i] = v;
    else {
        size_t dst = size_t(pos)*1024+(h-24)*256+i;
        keys[dst] = v;
        values[dst] = x[index+1024];
    }
}

// Null selection means dense attention. Otherwise consume selected complete
// four-token blocks followed by the current incomplete block.
extern "C" __global__ void hybrid_qsa(
    const half* query, const half* keys, const half* values, const float* x,
    const int* step, const int* selected, int blocks, float* out)
{
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int h = 6*blockIdx.x+warp;
    int length = step[1]+1;
    if (blockIdx.y >= step[3]) return;
    length += blockIdx.y;
    query += blockIdx.y*6144;
    x += blockIdx.y*14336;
    out += blockIdx.y*6144;
    int n = selected ? 4*blocks+length%4 : length;
    float peak = -FLT_MAX, mass = 0, acc[8] = {};
    // Six 256-wide queries share a KV head. Each warp stages one
    // selected token for the entire group, including sparse tails.
    __shared__ __align__(16) half k[6][256], v[6][256];
    __shared__ int valid[6];
    float q[8];
    #pragma unroll
    for (int i=0; i<8; ++i) q[i] = query[h*256+lane+i*32];
    for (int start=0; start<n; start+=6) {
        const int j = start+warp;
        int t = j;
        if (selected && j < n)
            t = 4*(j/4 < blocks ? selected[j/4] : length/4)+j%4;
        bool live = j < n && unsigned(t) < unsigned(length);
        if (!lane) valid[warp] = live;
        if (live) {
            size_t base = size_t(t)*1024+blockIdx.x*256;
            reinterpret_cast<uint4*>(k[warp])[lane] = reinterpret_cast<const uint4*>(keys+base)[lane];
            reinterpret_cast<uint4*>(v[warp])[lane] = reinterpret_cast<const uint4*>(values+base)[lane];
        }
        __syncthreads();
        for (int r=0; r<6; ++r) {
            if (!valid[r]) continue;
            float score = 0;
            #pragma unroll
            for (int i=0; i<8; ++i) score = fmaf(q[i],float(k[r][lane+i*32]),score);
            for (int i=16; i; i/=2) score += __shfl_xor_sync(0xffffffff,score,i);
            score *= 0.0625f;
            float next = fmaxf(peak,score), a = expf(peak-next), b = expf(score-next);
            peak = next;
            mass = fmaf(a,mass,b);
            #pragma unroll
            for (int i=0; i<8; ++i) acc[i] = fmaf(a,acc[i],b*float(v[r][lane+i*32]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<8; ++i) {
        int d = lane+i*32;
        out[h*256+d] = acc[i]/mass/(1.f+expf(-x[h*512+256+d]));
    }
}

// Optional BF16 hyper-connection branch, one grid row per residual stream.
extern "C" __global__ void hc_residual(
    float* residual, const __nv_bfloat16* branch, const float* gate, int width)
{
    int i = blockIdx.x*256+threadIdx.x;
    if (i < width) residual[blockIdx.y*width+i] += __bfloat162float(branch[i])*gate[blockIdx.y];
}

// Index vectors are already normalized and rotary-encoded. A key summarizes
// one complete group of four tokens. Accumulate positive dot products.
extern "C" __global__ void qsa_rank(
    const float* queries, const float* block_keys, int heads, int dim, float* scores)
{
    int b = blockIdx.x, i = threadIdx.x;
    float k = block_keys[b*dim+i], score = 0;
    for (int h=0; h<heads; ++h)
        score += fmaxf(0.f,block_sum(k*queries[h*dim+i]));
    if (!i) scores[b] = score*rsqrtf(float(dim));
}

// Small-budget reference selector. Break ties in favor of earlier blocks.
extern "C" __global__ void qsa_select(float* scores, int count, int budget, int* selected)
{
    int lane = threadIdx.x;
    for (int j=0; j<budget; ++j) {
        float best = -FLT_MAX;
        int id = count;
        for (int b=lane; b<count; b+=32) {
            float s = scores[b];
            if (s > best) { best = s; id = b; }
        }
        for (int d=16; d; d/=2) {
            float s = __shfl_xor_sync(0xffffffff,best,d);
            int other = __shfl_xor_sync(0xffffffff,id,d);
            if (s > best || (s == best && other < id)) { best = s; id = other; }
        }
        if (!lane) {
            selected[j] = id == count ? -1 : id;
            if (id < count) scores[id] = -FLT_MAX;
        }
        __syncwarp();
    }
}

extern "C" __global__ void hc_normalize(
    const float* residual, const float* weight, float* normalized)
{
    int base = blockIdx.x*5120;
    float sum = 0;
    for (int i=threadIdx.x; i<5120; i+=256) {
        float v = residual[base+i];
        sum += v*v;
    }
    float inv = rsqrtf(block_sum(sum)/5120.f+1e-6f);
    for (int i=threadIdx.x; i<5120; i+=256)
        normalized[base+i] = residual[base+i]*inv*weight[base+i];
}

extern "C" __global__ void hc_project(
    const float* x, const __nv_bfloat16* down, const __nv_bfloat16* inject,
    int streams, int rank, float* low, float* gates)
{
    int row = blockIdx.x, width = streams*5120;
    const __nv_bfloat16* w = row < rank ? down+size_t(row)*width : inject+size_t(row-rank)*width;
    float sum = 0;
    for (int i=threadIdx.x; i<width; i+=256) sum += __bfloat162float(w[i])*x[i];
    float v = block_sum(sum)/streams;
    if (!threadIdx.x) {
        if (row < rank) low[row] = v/(1.f+expf(-v));
        else gates[row-rank] = 2.f/(1.f+expf(-v));
    }
}

extern "C" __global__ void hc_mix(
    const float* x, const float* low, const __nv_bfloat16* up, int streams, int rank, float* out)
{
    int col = blockIdx.x, lane = threadIdx.x;
    float sum = 0;
    for (int c=0; c<streams; ++c) {
        int row = c*5120+col;
        float gate = 0;
        for (int j=lane; j<rank; j+=32)
            gate += low[j]*__bfloat162float(up[size_t(row)*rank+j]);
        for (int d=16; d; d/=2) gate += __shfl_xor_sync(0xffffffff,gate,d);
        sum += x[row]/(1.f+expf(-gate));
    }
    if (!lane) out[col] = sum/streams;
}
