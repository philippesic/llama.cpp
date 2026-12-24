#include "wsp.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template<int bits>
static __device__ __forceinline__ float wsp_quant(const uint8_t * p, int i) {
    const half * h = (const half *) p;
    int q = 0;
#pragma unroll
    for (int b = 0; b < bits; ++b) q |= ((p[4+16*b+i/8] >> (i%8)) & 1) << b;
    return __half2float(h[0])*q + __half2float(h[1]);
}

static __device__ __forceinline__ float wsp_fusion(const uint8_t * row, int j) {
    const int g = j/128, i = j%128;
    float y;
    if (g < 80) {
        const uint8_t * p = row+20*g;
        const half * h = (const half *) p;
        y = __half2float(h[1]) + ((p[4+i/8] >> (i%8)) & 1 ? 1 : -1)*__half2float(h[0]);
    } else if (g < 100) {
        const uint8_t * p = row+1600+40*(g-80);
        const half * h = (const half *) p;
        y = __half2float(h[2]) + ((p[8+i/8] >> (i%8)) & 1 ? 1 : -1)*__half2float(h[0])
                              + ((p[24+i/8] >> (i%8)) & 1 ? 1 : -1)*__half2float(h[1]);
    } else if (g < 140) {
        y = wsp_quant<3>(row+2400+52*(g-100), i);
    } else {
        const uint8_t * p = row+4480+144*((j-17920)/256);
        const half * h = (const half *) p;
        const uint8_t * s = p+4;
        const int l = (j/32)%8;
        const int d = l < 4 ? s[l]&63 : (s[l+4]&15) | ((s[l-4]>>6)<<4);
        const int m = l < 4 ? s[l+4]&63 : (s[l+4]>>4) | ((s[l]>>6)<<4);
        const int q = (p[16+32*(l/2)+j%32] >> (4*(l%2))) & 15;
        return __half2float(h[0])*d*q - __half2float(h[1])*m;
    }
    const half * r = (const half *)(row+5920);
    if (j%2560 == 0) y += __half2float(r[j/2560]);
    if (j == 15361) y += __half2float(r[7]);
    return y;
}

template<int bits, int k>
static __device__ __forceinline__ float wsp_value(const uint8_t * row, int j, int m) {
    if constexpr (k == 20480) return wsp_fusion(row, j);
    constexpr int size = 4+16*bits;
    float y = wsp_quant<bits>(row+size*(j/128), j%128);
    if constexpr (k == 2560) {
        const half * r = (const half *)(row+20*size);
        if (j == 0) y += __half2float(r[0]);
        if (j == 177 && m == 1024) y += __half2float(r[1]);
        if (j == 850) y += __half2float(r[m == 1024 ? 2 : 1]);
    }
    return y;
}

template<int bits, int k, int slots, int warps, bool full = false>
static __global__ void wsp_multi(const uint8_t * w, int stride, const float * x, float * dst, int m, int n) {
    const int row = warps == 1 ? blockIdx.x*blockDim.y+threadIdx.y : blockIdx.x;
    const int lane = threadIdx.x, base = blockIdx.y*slots;
    float acc[slots] = {};
    const uint8_t * bytes = w + row*stride;
#pragma unroll 2
    for (int i = 4*(lane+32*(warps == 1 ? 0 : threadIdx.y)); i < k; i += 128*warps) {
        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = wsp_value<bits,k>(bytes, i+j, m);
#pragma unroll
        for (int t = 0; t < slots; ++t) {
            if (!full && base+t >= n) continue;
            const float4 v = *(const float4 *)(x+(base+t)*k+i);
            acc[t] += a[0]*v.x;
            acc[t] += a[1]*v.y;
            acc[t] += a[2]*v.z;
            acc[t] += a[3]*v.w;
        }
    }
    if constexpr (warps == 1) {
#pragma unroll
        for (int t = 0; t < slots; ++t) {
#pragma unroll
            for (int d = 16; d; d /= 2) acc[t] += __shfl_down_sync(0xffffffff,acc[t],d);
            if (!lane && (full || base+t < n)) dst[(base+t)*m+row] = acc[t];
        }
        return;
    }
    __shared__ float sums[slots][warps][32];
#pragma unroll
    for (int t = 0; t < slots; ++t) sums[t][threadIdx.y][lane] = acc[t];
    __syncthreads();
    for (int t = threadIdx.y; t < slots; t += warps) {
        float v = 0.f;
#pragma unroll
        for (int r = 0; r < warps; ++r) v += sums[t][r][lane];
#pragma unroll
        for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffff, v, d);
        if (!lane && (full || base+t < n)) dst[(base+t)*m+row] = v;
    }
}

template<int bits, int k>
static __global__ void wsp_unpack(const uint8_t * w, int stride, half * dst, int m) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    dst[j] = __float2half(wsp_value<bits,k>(w+(j/k)*stride, j%k, m));
}

static __global__ void wsp_half(const float * x, half * dst) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    dst[j] = __float2half(x[j]);
}

template<int bits, int k>
static void wsp_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * w = (const uint8_t *)dst->src[0]->data;
    const auto * x = (const float *)dst->src[1]->data;
    auto * y = (float *)dst->data;
    const int m = dst->ne[0], n = dst->ne[1], stride = dst->src[0]->ne[0];
    constexpr int warps = k == 20480 ? 1 : k == 4096 ? 8 : 4;
    const dim3 block(32,warps == 1 ? 4 : warps);
    const int grid = warps == 1 ? m/4 : m;
    if (n == 4) {
        wsp_multi<bits,k,4,warps,true><<<grid,block,0,ctx.stream()>>>(w,stride,x,y,m,4);
    } else if (n <= 16) {
        wsp_multi<bits,k,4,warps><<<dim3(grid,(n+3)/4),block,0,ctx.stream()>>>(w,stride,x,y,m,n);
    } else {
        const int tile = k == 20480 ? 512 : m;
        ggml_cuda_pool_alloc<half> wa(ctx.pool(), size_t(tile)*k);
        ggml_cuda_pool_alloc<half> xa(ctx.pool(), size_t(n)*k);
        wsp_half<<<n*k/256,256,0,ctx.stream()>>>(x,xa.get());
        const float alpha = 1, beta = 0;
        for (int offset = 0; offset < m; offset += tile) {
            wsp_unpack<bits,k><<<tile*k/256,256,0,ctx.stream()>>>(w+offset*stride,stride,wa.get(),m);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, tile,n,k,
                &alpha,wa.get(),CUDA_R_16F,k,xa.get(),CUDA_R_16F,k,&beta,y+offset,CUDA_R_32F,m,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

void ggml_cuda_wsp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(wsp_supported(dst));
    switch (dst->src[0]->ne[0]) {
        case 728: wsp_launch<2,2560>(ctx,dst); break;
        case 1048: wsp_launch<3,2560>(ctx,dst); break;
        case 1368: wsp_launch<4,2560>(ctx,dst); break;
        case 1152: wsp_launch<2,4096>(ctx,dst); break;
        case 1664: wsp_launch<3,4096>(ctx,dst); break;
        case 5936: wsp_launch<1,20480>(ctx,dst); break;
        default: GGML_ABORT("unexpected WSP layout");
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool announced = [] { fprintf(stderr, "WSP CUDA packed projections launched\n"); return true; }();
    (void) announced;
}
#else
void ggml_cuda_wsp(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("WSP requires CUDA"); }
#endif
