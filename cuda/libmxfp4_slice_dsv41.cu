#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <vector>

struct __attribute__((packed)) block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

__device__ __constant__ float c_kvalues_mxfp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

__device__ __forceinline__ float d_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t d_best_index_mxfp4(float x, float d) {
    int best_idx = 0;
    float best_err = fabsf(x);
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        float err = fabsf(c_kvalues_mxfp4[i] * d - x);
        if (err < best_err) {
            best_err = err;
            best_idx = i;
        }
    }
    return (uint8_t)best_idx;
}

// DeepSeek-V4.1-Flash-1017: H_DIM = 5120 (160 blocks), N_FF = 2304 (72 blocks = 9 slabs of 256)
__global__ void k_gate_up_norms_dsv41(
    const block_mxfp4 * __restrict__ gate,
    const block_mxfp4 * __restrict__ up,
    float * __restrict__ gate_sq, // [n_exp, 2304]
    float * __restrict__ up_sq,   // [n_exp, 2304]
    int n_exp
) {
    int j = blockIdx.x;   // 0..2303
    int e = blockIdx.y;   // 0..n_exp-1
    int b = threadIdx.x;  // 0..255 (valid 0..159)

    float sg = 0.0f, su = 0.0f;
    if (b < 160) {
        size_t idx = ((size_t)e * 2304 + j) * 160 + b;
        block_mxfp4 bg = gate[idx];
        block_mxfp4 bu = up[idx];

        float dg = d_e8m0_to_fp32_half(bg.e);
        float du = d_e8m0_to_fp32_half(bu.e);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint8_t qg = bg.qs[k];
            float g0 = c_kvalues_mxfp4[qg & 0x0F] * dg;
            float g1 = c_kvalues_mxfp4[qg >> 4]   * dg;
            sg += g0 * g0 + g1 * g1;

            uint8_t qu = bu.qs[k];
            float u0 = c_kvalues_mxfp4[qu & 0x0F] * du;
            float u1 = c_kvalues_mxfp4[qu >> 4]   * du;
            su += u0 * u0 + u1 * u1;
        }
    }

    __shared__ float sh_g[256];
    __shared__ float sh_u[256];
    sh_g[b] = sg;
    sh_u[b] = su;
    __syncthreads();

    if (b < 128) { sh_g[b] += sh_g[b + 128]; sh_u[b] += sh_u[b + 128]; }
    __syncthreads();
    if (b < 64)  { sh_g[b] += sh_g[b + 64];  sh_u[b] += sh_u[b + 64];  }
    __syncthreads();
    if (b < 32) {
        sh_g[b] += sh_g[b + 32];
        sh_u[b] += sh_u[b + 32];
        for (int off = 16; off > 0; off >>= 1) {
            sh_g[b] += __shfl_down_sync(0xffffffff, sh_g[b], off);
            sh_u[b] += __shfl_down_sync(0xffffffff, sh_u[b], off);
        }
        if (b == 0) {
            gate_sq[e * 2304 + j] = sh_g[0];
            up_sq[e * 2304 + j]   = sh_u[0];
        }
    }
}

__global__ void k_down_dequant_and_norm_dsv41(
    const block_mxfp4 * __restrict__ down_in,
    float * __restrict__ down_fp32,
    float * __restrict__ down_sq,
    int n_exp
) {
    int row = blockIdx.x; // 0..5119
    int e   = blockIdx.y; // 0..n_exp-1
    int b   = threadIdx.x; // 0..71

    size_t blk_idx = ((size_t)e * 5120 + row) * 72 + b;
    block_mxfp4 bd = down_in[blk_idx];
    float dd = d_e8m0_to_fp32_half(bd.e);

    float * out_row = down_fp32 + ((size_t)e * 5120 + row) * 2304 + b * 32;
    float * sq_base = down_sq + (size_t)e * 2304 + b * 32;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint8_t q = bd.qs[k];
        float v0 = c_kvalues_mxfp4[q & 0x0F] * dd;
        float v1 = c_kvalues_mxfp4[q >> 4]   * dd;
        out_row[k]      = v0;
        out_row[k + 16] = v1;
        atomicAdd(&sq_base[k],      v0 * v0);
        atomicAdd(&sq_base[k + 16], v1 * v1);
    }
}

__global__ void k_sort_all_neurons_dsv41(
    const float * __restrict__ gate_sq,
    const float * __restrict__ up_sq,
    const float * __restrict__ down_sq,
    int32_t * __restrict__ top_idx,
    int score_mode
) {
    int e = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float s_val[4096];
    __shared__ int   s_idx[4096];

    for (int i = tid; i < 4096; i += 256) {
        if (i < 2304) {
            float g = sqrtf(gate_sq[e * 2304 + i]);
            float u = sqrtf(up_sq[e * 2304 + i]);
            float d = sqrtf(down_sq[e * 2304 + i]);
            s_val[i] = (score_mode == 1) ? (d * g * u) : (d * g);
            s_idx[i] = i;
        } else {
            s_val[i] = -1.0f;
            s_idx[i] = i;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 4096; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 4096; i += 256) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    float vi = s_val[i], vx = s_val[ixj];
                    int   ii = s_idx[i], ix = s_idx[ixj];
                    bool swap = desc ? (vi < vx || (vi == vx && ii > ix))
                                     : (vi > vx || (vi == vx && ii < ix));
                    if (swap) {
                        s_val[i] = vx; s_val[ixj] = vi;
                        s_idx[i] = ix; s_idx[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < 2304; i += 256) {
        top_idx[e * 2304 + i] = s_idx[i];
    }
}

__global__ void k_gather_gate_up_dsv41(
    const block_mxfp4 * __restrict__ src,
    const int32_t * __restrict__ top_idx,
    block_mxfp4 * __restrict__ dst
) {
    int m = blockIdx.x;   // 0..2303
    int e = blockIdx.y;   // 0..n_exp-1
    int b = threadIdx.x;  // 0..159
    int orig_j = top_idx[e * 2304 + m];
    dst[((size_t)e * 2304 + m) * 160 + b] = src[((size_t)e * 2304 + orig_j) * 160 + b];
}

__global__ void k_pack_down_slabs_dsv41(
    const float * __restrict__ down_fp32,
    const int32_t * __restrict__ top_idx,
    block_mxfp4 * __restrict__ down_out
) {
    int r = blockIdx.x;   // 0..5119
    int s = blockIdx.y;   // 0..8 (9 slabs of 256 neurons)
    int e = blockIdx.z;   // 0..n_exp-1
    int b = threadIdx.x;  // 0..7

    const float * src_row = down_fp32 + ((size_t)e * 5120 + r) * 2304;
    const int32_t * idx_base = top_idx + e * 2304 + s * 256 + b * 32;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = src_row[idx_base[j]];
        vals[j] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }

    uint8_t exp_e = (amax > 0.0f) ? (uint8_t)(floorf(log2f(amax)) - 2.0f + 127.0f) : 0;
    float d = d_e8m0_to_fp32_half(exp_e);

    block_mxfp4 out_blk;
    out_blk.e = exp_e;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t x0 = d_best_index_mxfp4(vals[j],      d);
        uint8_t x1 = d_best_index_mxfp4(vals[j + 16], d);
        out_blk.qs[j] = x0 | (x1 << 4);
    }

    down_out[(((size_t)e * 9 + s) * 5120 + r) * 8 + b] = out_blk;
}

extern "C" {
struct Dsv41SliceCtx {
    int dev_id;
    int max_batch;
    block_mxfp4 *d_gate_in, *d_up_in, *d_down_in;
    block_mxfp4 *d_gate_out, *d_up_out, *d_down_out;
    float *d_gate_sq, *d_up_sq, *d_down_sq, *d_down_fp32;
    int32_t *d_top_idx;
};

static constexpr size_t DSV41_EXP_BYTES = 6266880ULL; // 9 * 696,320 bytes (9 * 170 * 4096)

Dsv41SliceCtx * dsv41_slice_init(int dev_id, int max_batch) {
    cudaSetDevice(dev_id);
    Dsv41SliceCtx * c = new Dsv41SliceCtx();
    c->dev_id = dev_id;
    c->max_batch = max_batch;
    size_t bsz = (size_t)max_batch * DSV41_EXP_BYTES;
    cudaMalloc(&c->d_gate_in,   bsz);
    cudaMalloc(&c->d_up_in,     bsz);
    cudaMalloc(&c->d_down_in,   bsz);
    cudaMalloc(&c->d_gate_out,  bsz);
    cudaMalloc(&c->d_up_out,    bsz);
    cudaMalloc(&c->d_down_out,  bsz);
    cudaMalloc(&c->d_gate_sq,   (size_t)max_batch * 2304 * sizeof(float));
    cudaMalloc(&c->d_up_sq,     (size_t)max_batch * 2304 * sizeof(float));
    cudaMalloc(&c->d_down_sq,   (size_t)max_batch * 2304 * sizeof(float));
    cudaMalloc(&c->d_down_fp32, (size_t)max_batch * 5120 * 2304 * sizeof(float));
    cudaMalloc(&c->d_top_idx,   (size_t)max_batch * 2304 * sizeof(int32_t));
    return c;
}

int dsv41_slice_run_batch(
    Dsv41SliceCtx * c, int n_exp, int score_mode,
    const void * h_gate_in, const void * h_up_in, const void * h_down_in,
    void * h_gate_out, void * h_up_out, void * h_down_out
) {
    cudaSetDevice(c->dev_id);
    size_t bsz = (size_t)n_exp * DSV41_EXP_BYTES;
    cudaMemcpy(c->d_gate_in, h_gate_in, bsz, cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_up_in,   h_up_in,   bsz, cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_down_in, h_down_in, bsz, cudaMemcpyHostToDevice);
    cudaMemset(c->d_down_sq, 0, (size_t)n_exp * 2304 * sizeof(float));

    k_gate_up_norms_dsv41<<<dim3(2304, n_exp), 256>>>(c->d_gate_in, c->d_up_in, c->d_gate_sq, c->d_up_sq, n_exp);
    k_down_dequant_and_norm_dsv41<<<dim3(5120, n_exp), 72>>>(c->d_down_in, c->d_down_fp32, c->d_down_sq, n_exp);
    k_sort_all_neurons_dsv41<<<dim3(n_exp), 256>>>(c->d_gate_sq, c->d_up_sq, c->d_down_sq, c->d_top_idx, score_mode);
    k_gather_gate_up_dsv41<<<dim3(2304, n_exp), 160>>>(c->d_gate_in, c->d_top_idx, c->d_gate_out);
    k_gather_gate_up_dsv41<<<dim3(2304, n_exp), 160>>>(c->d_up_in,   c->d_top_idx, c->d_up_out);
    k_pack_down_slabs_dsv41<<<dim3(5120, 9, n_exp), 8>>>(c->d_down_fp32, c->d_top_idx, c->d_down_out);

    cudaMemcpy(h_gate_out, c->d_gate_out, bsz, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_up_out,   c->d_up_out,   bsz, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_down_out, c->d_down_out, bsz, cudaMemcpyDeviceToHost);
    cudaError_t err = cudaDeviceSynchronize();
    return (int)err;
}

void dsv41_slice_free(Dsv41SliceCtx * c) {
    if (!c) return;
    cudaSetDevice(c->dev_id);
    cudaFree(c->d_gate_in); cudaFree(c->d_up_in); cudaFree(c->d_down_in);
    cudaFree(c->d_gate_out); cudaFree(c->d_up_out); cudaFree(c->d_down_out);
    cudaFree(c->d_gate_sq); cudaFree(c->d_up_sq); cudaFree(c->d_down_sq);
    cudaFree(c->d_down_fp32); cudaFree(c->d_top_idx);
    delete c;
}
}
