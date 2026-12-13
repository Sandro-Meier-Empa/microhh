/*
 * MicroHH
 * Copyright (c) 2011-2024 Chiel van Heerwaarden
 * Copyright (c) 2011-2024 Thijs Heus
 * Copyright (c) 2014-2024 Bart van Stratum
 *
 * This file is part of MicroHH
 *
 * MicroHH is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.

 * MicroHH is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.

 * You should have received a copy of the GNU General Public License
 * along with MicroHH.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <cstdio>
#include <cufft.h>
#include <type_traits>
#include <iostream>
#include "grid.h"
#include "fields.h"
#include "pres.h"
#include "pres_2.h"
#include "tools.h"
#include "master.h"

namespace
{
    const int TILE_DIM = 16; // Size of shared memory array used for transpose

    inline int check_cufft(cufftResult err)
    {
        if (err == CUFFT_SUCCESS)
            return 0;
        else
        {
            if (err == CUFFT_INVALID_PLAN)
                printf("cuFFT plan error: INVALID PLAN\n");
            else if (err == CUFFT_ALLOC_FAILED)
                printf("cuFFT plan error: ALLOC FAILED\n");
            else if (err == CUFFT_INVALID_TYPE)
                printf("cuFFT plan error: INVALID TYPE\n");
            else if (err == CUFFT_INVALID_VALUE)
                printf("cuFFT plan error: INVALID VALUE\n");
            else if (err == CUFFT_INTERNAL_ERROR)
                printf("cuFFT plan error: INTERNAL ERROR\n");
            else if (err == CUFFT_EXEC_FAILED)
                printf("cuFFT plan error: EXEC FAILED\n");
            else if (err == CUFFT_SETUP_FAILED)
                printf("cuFFT plan error: SETUP FAILED\n");
            else if (err == CUFFT_INVALID_SIZE)
                printf("cuFFT plan error: INVALID SIZE\n");
            else if (err == CUFFT_UNALIGNED_DATA)
                printf("cuFFT plan error: UNALIGNED DATA\n");
            else
                printf("cuFFT plan error: OTHER\n");

            return 1;
        }
    }

    template<typename TF> __global__
    void transpose_g(TF* fieldOut, const TF* fieldIn, const int itot, const int jtot, const int ktot)
    {
        __shared__ TF tile[TILE_DIM][TILE_DIM+1];

        // Index in fieldIn
        int i = blockIdx.x * TILE_DIM + threadIdx.x;
        int j = blockIdx.y * TILE_DIM + threadIdx.y;
        int k = blockIdx.z;
        int ijk = i + j*itot + k*itot*jtot;

        // Read to shared memory
        if (i < itot && j < jtot)
            tile[threadIdx.y][threadIdx.x] = fieldIn[ijk];

        __syncthreads();

        // Transposed index
        i = blockIdx.y * TILE_DIM + threadIdx.x;
        j = blockIdx.x * TILE_DIM + threadIdx.y;
        ijk = i + j*jtot + k*itot*jtot;

        // Write transposed field back from shared to global memory
        if (i < jtot && j < itot)
            fieldOut[ijk] = tile[threadIdx.x][threadIdx.y];
    }

    template<typename TF, typename cTF> __global__
    void complex_TF_x_g(cTF* __restrict__ cdata, TF* __restrict__ ddata,
                        const unsigned int itot, const unsigned int jtot, unsigned int kk, unsigned int kki, bool forward)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        const int ij   = i + j*itot + k*kk;         // index real part in ddata
        const int ij2  = (itot-i) + j*itot + k*kk;  // index complex part in ddata
        const int imax = itot/2+1;
        const int ijc  = i + j*imax + k*kki;        // index in cdata

        if (j < jtot && i < imax)
        {
            if (forward) // complex -> double
            {
                ddata[ij]  = cdata[ijc].x;
                if (i > 0 && i < imax-1)
                    ddata[ij2] = cdata[ijc].y;
            }
            else // double -> complex
            {
                cdata[ijc].x = ddata[ij];
                if (i > 0 && i < imax-1)
                    cdata[ijc].y = ddata[ij2];
                else
                    cdata[ijc].y = TF(0.);
            }
        }
    }

    template<typename TF, typename cTF> __global__
    void complex_TF_y_g(cTF* __restrict__ cdata, TF* __restrict__ ddata,
                        const unsigned int itot, const unsigned int jtot, unsigned int kk, unsigned int kkj, bool forward)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;

        const int ij   = i + j*itot + k*kk;           // index real part in ddata
        const int ij2  = i + (jtot-j)*itot + k*kk;    // index complex part in ddata
        const int jmax = jtot/2+1;
        const int ijc  = i + j*itot + k*kkj;

        if(i < itot && j < jmax)
        {
            if (forward) // complex -> double
            {
                ddata[ij] = cdata[ijc].x;
                if (j > 0 && j < jmax-1)
                    ddata[ij2] = cdata[ijc].y;
            }
            else // double -> complex
            {
                cdata[ijc].x = ddata[ij];
                if (j > 0 && j < jmax-1)
                    cdata[ijc].y = ddata[ij2];
                else
                    cdata[ijc].y = TF(0.);
            }
        }
    }

    template<typename TF> __global__
    __global__ void normalize_g(TF* const __restrict__ data, const int itot, const int jtot, const int ktot, const TF in)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        const int j = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z;
        const int ijk = i + j*itot + k*itot*jtot;

        if (i < itot && j < jtot && k < ktot)
            data[ijk] = data[ijk] * in;
    }

    // Help functions to witch between real/double -> complex and vice versa
    template<typename TF> cufftType cufft_to_complex();
    template<> cufftType cufft_to_complex<double>() { return CUFFT_D2Z; }
    template<> cufftType cufft_to_complex<float>()  { return CUFFT_R2C; }

    template<typename TF> cufftType cufft_from_complex();
    template<> cufftType cufft_from_complex<double>() { return CUFFT_Z2D; }
    template<> cufftType cufft_from_complex<float>()  { return CUFFT_C2R; }

    // Wrapper for the forward FFTs
    template<typename TF> void cufft_forward_wrapper(cufftHandle, TF*, TF*);
    template<> void cufft_forward_wrapper<double>(cufftHandle plan, double* p, double* tmp)
    {
        if( check_cufft(cufftExecD2Z(plan, (cufftDoubleReal*)p, (cufftDoubleComplex*)tmp)) )
            throw std::runtime_error("FFT error");
    }
    template<> void cufft_forward_wrapper<float>(cufftHandle plan, float* p, float* tmp)
    {
        if(  check_cufft(cufftExecR2C(plan, (cufftReal*)p, (cufftComplex*)tmp)) )
            throw std::runtime_error("FFT error");
    }

    // Wrapper for the backward FFTs
    template<typename TF> void cufft_backward_wrapper(cufftHandle, TF*, TF*);
    template<> void cufft_backward_wrapper<double>(cufftHandle plan, double* tmp, double* p)
    {
        if( check_cufft(cufftExecZ2D(plan, (cufftDoubleComplex*)tmp, (cufftDoubleReal*)p)) )
            throw std::runtime_error("FFT error");
    }
    template<> void cufft_backward_wrapper<float>(cufftHandle plan, float* tmp, float* p)
    {
        if( check_cufft(cufftExecC2R(plan, (cufftComplex*)tmp, (cufftReal*)p)) )
            throw std::runtime_error("FFT error");
    }

    /*
     * Cosine transforms for open lateral BCs (Makhoul, 1980), built on the R2C/C2R plans of
     * the periodic solver. A 1D transform of length N (`ntot`) runs along lines (l1, l2), with
     *   real index    = l1*r1 + l2*r2 + n*rs
     *   complex index = l1*c1 + l2*c2 + m*cs.
     * Forward: FFTW REDFT10 (DCT-II), Y[k] = 2 sum_n x[n] cos(pi k (2n+1) / 2N).
     * Backward: inverse of the forward transform times N (as the C2R transform), so the
     * normalisation of the periodic solver (1 / itot*jtot) also applies here.
     */
    struct Dct_lines
    {
        int n1, n2;     // Number of lines.
        int r1, r2, rs; // Real strides.
        int c1, c2, cs; // Complex strides.
    };

    __device__ inline void sincospi_tf(const double x, double* s, double* c) { sincospi(x, s, c); }
    __device__ inline void sincospi_tf(const float x, float* s, float* c) { sincospif(x, s, c); }

    // v[n] = x[2n], v[N-1-n] = x[2n+1].
    template<typename TF> __global__
    void dct_reorder_g(TF* __restrict__ out, const TF* __restrict__ in, const int ntot, const Dct_lines l)
    {
        const int n  = blockIdx.x*blockDim.x + threadIdx.x;
        const int l1 = blockIdx.y*blockDim.y + threadIdx.y;
        const int l2 = blockIdx.z;

        if (n >= ntot || l1 >= l.n1)
            return;

        const int base = l1*l.r1 + l2*l.r2;
        const int src = (n < (ntot+1)/2) ? 2*n : 2*(ntot-1-n)+1;

        out[base + n*l.rs] = in[base + src*l.rs];
    }

    // Y[k] = 2 Re( exp(-i pi k / 2N) V[k] ), V = R2C(v), V[k] = conj(V[N-k]) for k > N/2.
    template<typename TF, typename cTF> __global__
    void dct_post_g(TF* __restrict__ out, const cTF* __restrict__ in, const int ntot, const Dct_lines l)
    {
        const int k  = blockIdx.x*blockDim.x + threadIdx.x;
        const int l1 = blockIdx.y*blockDim.y + threadIdx.y;
        const int l2 = blockIdx.z;

        if (k >= ntot || l1 >= l.n1)
            return;

        const int base_r = l1*l.r1 + l2*l.r2;
        const int base_c = l1*l.c1 + l2*l.c2;

        TF vr, vi;
        if (k <= ntot/2)
        {
            vr = in[base_c + k*l.cs].x;
            vi = in[base_c + k*l.cs].y;
        }
        else
        {
            vr =  in[base_c + (ntot-k)*l.cs].x;
            vi = -in[base_c + (ntot-k)*l.cs].y;
        }

        TF sin_k, cos_k;
        sincospi_tf(-TF(k) / TF(2*ntot), &sin_k, &cos_k);

        out[base_r + k*l.rs] = TF(2) * (cos_k*vr - sin_k*vi);
    }

    // V[m] = 1/2 exp(i pi m / 2N) (Y[m] - i Y[N-m]), Y[N] = 0, for m = 0..N/2.
    template<typename TF, typename cTF> __global__
    void idct_pre_g(cTF* __restrict__ out, const TF* __restrict__ in, const int ntot, const Dct_lines l)
    {
        const int m  = blockIdx.x*blockDim.x + threadIdx.x;
        const int l1 = blockIdx.y*blockDim.y + threadIdx.y;
        const int l2 = blockIdx.z;

        if (m > ntot/2 || l1 >= l.n1)
            return;

        const int base_r = l1*l.r1 + l2*l.r2;
        const int base_c = l1*l.c1 + l2*l.c2;

        const TF ym  = in[base_r + m*l.rs];
        const TF ynm = (m == 0) ? TF(0) : in[base_r + (ntot-m)*l.rs];

        TF sin_m, cos_m;
        sincospi_tf(TF(m) / TF(2*ntot), &sin_m, &cos_m);

        out[base_c + m*l.cs].x = TF(0.5) * (cos_m*ym + sin_m*ynm);
        out[base_c + m*l.cs].y = TF(0.5) * (sin_m*ym - cos_m*ynm);
    }

    // x[2n] = v[n], x[2n+1] = v[N-1-n].
    template<typename TF> __global__
    void idct_deinterleave_g(TF* __restrict__ out, const TF* __restrict__ in, const int ntot, const Dct_lines l)
    {
        const int n  = blockIdx.x*blockDim.x + threadIdx.x;
        const int l1 = blockIdx.y*blockDim.y + threadIdx.y;
        const int l2 = blockIdx.z;

        if (n >= ntot || l1 >= l.n1)
            return;

        const int base = l1*l.r1 + l2*l.r2;
        const int src = (n % 2 == 0) ? n/2 : ntot-1-(n-1)/2;

        out[base + n*l.rs] = in[base + src*l.rs];
    }

    constexpr int dct_block_n = 64;
    constexpr int dct_block_l = 4;

    inline dim3 dct_grid(const int n, const Dct_lines& l)
    {
        return dim3(n/dct_block_n + (n%dct_block_n > 0), l.n1/dct_block_l + (l.n1%dct_block_l > 0), l.n2);
    }

    template<typename TF>
    void dct_post(TF* out, TF* in, const int ntot, const Dct_lines& l)
    {
        dim3 block(dct_block_n, dct_block_l, 1);
        if (std::is_same<TF, double>::value)
            dct_post_g<TF, cufftDoubleComplex><<<dct_grid(ntot, l), block>>>(out, (cufftDoubleComplex*)in, ntot, l);
        else
            dct_post_g<TF, cufftComplex><<<dct_grid(ntot, l), block>>>(out, (cufftComplex*)in, ntot, l);
        cuda_check_error();
    }

    template<typename TF>
    void idct_pre(TF* out, TF* in, const int ntot, const Dct_lines& l)
    {
        dim3 block(dct_block_n, dct_block_l, 1);
        if (std::is_same<TF, double>::value)
            idct_pre_g<TF, cufftDoubleComplex><<<dct_grid(ntot/2+1, l), block>>>((cufftDoubleComplex*)out, in, ntot, l);
        else
            idct_pre_g<TF, cufftComplex><<<dct_grid(ntot/2+1, l), block>>>((cufftComplex*)out, in, ntot, l);
        cuda_check_error();
    }

    template<typename TF>
    void dct_reorder(TF* out, TF* in, const int ntot, const Dct_lines& l)
    {
        dct_reorder_g<TF><<<dct_grid(ntot, l), dim3(dct_block_n, dct_block_l, 1)>>>(out, in, ntot, l);
        cuda_check_error();
    }

    template<typename TF>
    void idct_deinterleave(TF* out, TF* in, const int ntot, const Dct_lines& l)
    {
        idct_deinterleave_g<TF><<<dct_grid(ntot, l), dim3(dct_block_n, dct_block_l, 1)>>>(out, in, ntot, l);
        cuda_check_error();
    }
}

#ifdef USECUDA
template<typename TF>
void Pres<TF>::make_cufft_plan()
{
    const auto& gd = grid.get_grid_data();

    const int rank = 1;

    // Float/double input
    int i_ni[]    = {gd.itot};
    int i_nj[]    = {gd.jtot};
    int i_istride = 1;
    int i_jstride = gd.itot;
    int i_idist   = gd.itot;
    int i_jdist   = 1;

    // Float/double-complex output
    int o_ni[]    = {gd.itot/2+1};
    int o_nj[]    = {gd.jtot/2+1};
    int o_istride = 1;
    int o_jstride = gd.itot;
    int o_idist   = gd.itot/2+1;
    int o_jdist   = 1;

    // Get memory estimate of batched FFT over entire field.
    size_t work_size, total_work_size=0;

    check_cufft(cufftEstimateMany(rank, i_ni, i_ni, i_istride, i_idist,     o_ni, o_istride, o_idist,     cufft_to_complex<TF>(),   gd.jtot*gd.ktot, &work_size));
    total_work_size += work_size;
    check_cufft(cufftEstimateMany(rank, i_ni, o_ni, o_istride, o_idist,     i_ni, i_istride, i_idist,     cufft_from_complex<TF>(), gd.jtot*gd.ktot, &work_size));
    total_work_size += work_size;
    check_cufft(cufftEstimateMany(rank, i_nj, i_nj, i_istride, gd.jtot,     o_nj, o_istride, gd.jtot/2+1, cufft_to_complex<TF>(),   gd.itot*gd.ktot, &work_size));
    total_work_size += work_size;
    check_cufft(cufftEstimateMany(rank, i_nj, o_nj, o_istride, gd.jtot/2+1, i_nj, i_istride, gd.jtot,     cufft_from_complex<TF>(), gd.itot*gd.ktot, &work_size));
    total_work_size += work_size;

    // Get available memory GPU
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);

    // Note BvS: this margin is highly arbitrary, but for large cases,
    // the 2D and 3D batched FFTs are equally fast, so it does not really matter...
    size_t margin = 5 * (gd.kcells + 6) * gd.ijcells * sizeof(TF) + 1e9/4;

    master.print_message("Total memory = " + std::to_string(total_mem));
    master.print_message("Available memory pre-FFT = " + std::to_string(free_mem));
    master.print_message("Memory margin = " + std::to_string(margin));

    int nerror = 0;
    if (force_FFT_per_slice || free_mem - margin < total_work_size)
    {
        FFT_per_slice = true;
        nerror += check_cufft(cufftPlanMany(&iplanf, rank, i_ni, i_ni, i_istride, i_idist,     o_ni, o_istride, o_idist,     cufft_to_complex<TF>(),   gd.jtot));
        nerror += check_cufft(cufftPlanMany(&iplanb, rank, i_ni, o_ni, o_istride, o_idist,     i_ni, i_istride, i_idist,     cufft_from_complex<TF>(), gd.jtot));
        nerror += check_cufft(cufftPlanMany(&jplanf, rank, i_nj, i_nj, i_jstride, i_jdist,     o_nj, o_jstride, o_jdist,     cufft_to_complex<TF>(),   gd.itot));
        nerror += check_cufft(cufftPlanMany(&jplanb, rank, i_nj, o_nj, o_jstride, o_jdist,     i_nj, i_jstride, i_jdist,     cufft_from_complex<TF>(), gd.itot));

        if (force_FFT_per_slice)
            master.print_message("cuFFT strategy: batched per 2D slice (manually forced)\n");
        else
            master.print_message("cuFFT strategy: batched per 2D slice (memory limited)\n");
    }
    else
    {
        FFT_per_slice = false;
        nerror += check_cufft(cufftPlanMany(&iplanf, rank, i_ni, i_ni, i_istride, i_idist,     o_ni, o_istride, o_idist,     cufft_to_complex<TF>(),   gd.jtot*gd.ktot));
        nerror += check_cufft(cufftPlanMany(&iplanb, rank, i_ni, o_ni, o_istride, o_idist,     i_ni, i_istride, i_idist,     cufft_from_complex<TF>(), gd.jtot*gd.ktot));
        nerror += check_cufft(cufftPlanMany(&jplanf, rank, i_nj, i_nj, i_istride, gd.jtot,     o_nj, o_istride, gd.jtot/2+1, cufft_to_complex<TF>(),   gd.itot*gd.ktot));
        nerror += check_cufft(cufftPlanMany(&jplanb, rank, i_nj, o_nj, o_istride, gd.jtot/2+1, i_nj, i_istride, gd.jtot,     cufft_from_complex<TF>(), gd.itot*gd.ktot));
        master.print_message("cuFFT strategy: batched over entire 3D field\n");
    }

    cudaMemGetInfo(&free_mem, &total_mem);
    master.print_message("Available memory post-FFT=" + std::to_string(free_mem));

    if (nerror > 0)
        throw std::runtime_error("FFT error");
}

template<typename TF>
void Pres<TF>::fft_forward(TF* __restrict__ p, TF* __restrict__ tmp1, TF* __restrict__ tmp2)
{
    const auto& gd = grid.get_grid_data();

    const int blocki = gd.ithread_block;
    const int blockj = gd.jthread_block;
    int gridi = gd.imax/blocki + (gd.imax%blocki > 0);
    int gridj = gd.jmax/blockj + (gd.jmax%blockj > 0);

    // 3D grid
    dim3 gridGPU (gridi,  gridj,  gd.kmax);
    dim3 blockGPU(blocki, blockj, 1);

    // Square grid for transposes
    const int gridiT = gd.imax/TILE_DIM + (gd.imax%TILE_DIM > 0);
    const int gridjT = gd.jmax/TILE_DIM + (gd.jmax%TILE_DIM > 0);
    dim3 gridGPUTf(gridiT, gridjT, gd.ktot);
    dim3 gridGPUTb(gridjT, gridiT, gd.ktot);
    dim3 blockGPUT(TILE_DIM, TILE_DIM, 1);

    // Transposed grid
    gridi = gd.jmax/blocki + (gd.jmax%blocki > 0);
    gridj = gd.imax/blockj + (gd.imax%blockj > 0);
    dim3 gridGPUji (gridi,  gridj,  gd.kmax);

    const int kk  = gd.itot*gd.jtot;
    const int kki = (gd.itot/2+1)*gd.jtot;
    const int kkj = (gd.jtot/2+1)*gd.itot;

    // Not sure how else to do this in parts of this routine
    bool TF_is_double = std::is_same<TF, double>::value;

    // Forward FFT in the x-direction.
    if (FFT_per_slice) // Batched FFT per horizontal slice
    {
        for (int k=0; k<gd.ktot; ++k)
        {
            const int ijk  = k*kk;
            const int ijk2 = 2*k*kki;

            cufft_forward_wrapper<TF>(iplanf, &p[ijk], &tmp1[ijk2]);
        }
    }
    else // Single batched FFT over entire 3D field
    {
        cufft_forward_wrapper<TF>(iplanf, p, tmp1);
        cudaDeviceSynchronize();
    }

    // Transform complex to double output. Allows for creating parallel cuda version at a later stage
    if (TF_is_double)
        complex_TF_x_g<TF, cufftDoubleComplex><<<gridGPU,blockGPU>>>((cufftDoubleComplex*)tmp1, p, gd.itot, gd.jtot, kk, kki,  true);
    else
        complex_TF_x_g<TF, cufftComplex      ><<<gridGPU,blockGPU>>>((cufftComplex*)tmp1,       p, gd.itot, gd.jtot, kk, kki,  true);
    cuda_check_error();

    // Forward FFT in the y-direction.
    if (gd.jtot > 1)
    {
        if (FFT_per_slice) // Batched FFT per horizontal slice
        {
            for (int k=0; k<gd.ktot; ++k)
            {
                const int ijk  = k*kk;
                const int ijk2 = 2*k*kkj;

                cufft_forward_wrapper<TF>(jplanf, &p[ijk], &tmp1[ijk2]);
            }

            cudaDeviceSynchronize();
            cuda_check_error();

            if (TF_is_double)
                complex_TF_y_g<TF, cufftDoubleComplex><<<gridGPU,blockGPU>>>((cufftDoubleComplex*)tmp1, p, gd.itot, gd.jtot, kk, kkj,  true);
            else
                complex_TF_y_g<TF, cufftComplex      ><<<gridGPU,blockGPU>>>((cufftComplex*)tmp1,       p, gd.itot, gd.jtot, kk, kkj,  true);

            cuda_check_error();
        }
        else // Single batched FFT over entire 3D field. Y-direction FFT requires transpose of field
        {
            transpose_g<TF><<<gridGPUTf, blockGPUT>>>(tmp2, p, gd.itot, gd.jtot, gd.ktot);
            cuda_check_error();

            cufft_forward_wrapper<TF>(jplanf, tmp2, tmp1);
            cudaDeviceSynchronize();

            if (TF_is_double)
                complex_TF_x_g<TF, cufftDoubleComplex><<<gridGPUji,blockGPU>>>((cufftDoubleComplex*)tmp1, p, gd.jtot, gd.itot, kk, kkj,  true);
            else
                complex_TF_x_g<TF, cufftComplex      ><<<gridGPUji,blockGPU>>>((cufftComplex*)tmp1,       p, gd.jtot, gd.itot, kk, kkj,  true);
            cuda_check_error();

            transpose_g<TF><<<gridGPUTb, blockGPUT>>>(tmp1, p, gd.jtot, gd.itot, gd.ktot);

            cuda_safe_call(cudaMemcpy(p, tmp1, gd.itot*gd.jtot*gd.ktot*sizeof(TF), cudaMemcpyDeviceToDevice));
            cuda_check_error();
        }
    }
}

template<typename TF>
void Pres<TF>::fft_backward(TF* __restrict__ p, TF* __restrict__ tmp1, TF* __restrict__ tmp2)
{
    const auto& gd = grid.get_grid_data();

    const int blocki = gd.ithread_block;
    const int blockj = gd.jthread_block;
    int gridi = gd.imax/blocki + (gd.imax%blocki > 0);
    int gridj = gd.jmax/blockj + (gd.jmax%blockj > 0);

    // 3D grid
    dim3 gridGPU (gridi,  gridj,  gd.kmax);
    dim3 blockGPU(blocki, blockj, 1);

    // Square grid for transposes
    const int gridiT = gd.imax/TILE_DIM + (gd.imax%TILE_DIM > 0);
    const int gridjT = gd.jmax/TILE_DIM + (gd.jmax%TILE_DIM > 0);
    dim3 gridGPUTf(gridiT, gridjT, gd.ktot);
    dim3 gridGPUTb(gridjT, gridiT, gd.ktot);
    dim3 blockGPUT(TILE_DIM, TILE_DIM, 1);

    // Transposed grid
    gridi = gd.jmax/blocki + (gd.jmax%blocki > 0);
    gridj = gd.imax/blockj + (gd.imax%blockj > 0);
    dim3 gridGPUji (gridi,  gridj,  gd.kmax);

    const int kk = gd.itot*gd.jtot;
    const int kki = (gd.itot/2+1)*gd.jtot;
    const int kkj = (gd.jtot/2+1)*gd.itot;

    // Not sure how else to do this in parts of this routine
    bool TF_is_double = std::is_same<TF, double>::value;

    // Backward FFT in the y-direction.
    if (gd.jtot > 1)
    {
        if (FFT_per_slice) // Batched FFT per horizontal slice
        {
            if (TF_is_double)
                complex_TF_y_g<TF, cufftDoubleComplex><<<gridGPU,blockGPU>>>((cufftDoubleComplex*)tmp1, p, gd.itot, gd.jtot, kk, kkj,  false);
            else
                complex_TF_y_g<TF, cufftComplex      ><<<gridGPU,blockGPU>>>((cufftComplex*)tmp1,       p, gd.itot, gd.jtot, kk, kkj,  false);
            cuda_check_error();

            for (int k=0; k<gd.ktot; ++k)
            {
                const int ijk = k*kk;
                const int ijk2 = 2*k*kkj;

                cufft_backward_wrapper<TF>(jplanb, &tmp1[ijk2], &p[ijk]);
            }
            cudaDeviceSynchronize();
            cuda_check_error();
        }
        else // Single batched FFT over entire 3D field. Y-direction FFT requires transpose of field
        {
            transpose_g<TF><<<gridGPUTf, blockGPUT>>>(tmp2, p, gd.itot, gd.jtot, gd.ktot);
            cuda_check_error();

            if (TF_is_double)
                complex_TF_x_g<TF, cufftDoubleComplex><<<gridGPUji,blockGPU>>>((cufftDoubleComplex*)tmp1, tmp2, gd.jtot, gd.itot, kk, kkj,  false);
            else
                complex_TF_x_g<TF, cufftComplex      ><<<gridGPUji,blockGPU>>>((cufftComplex*)tmp1,       tmp2, gd.jtot, gd.itot, kk, kkj,  false);
            cuda_check_error();

            cufft_backward_wrapper<TF>(jplanb, tmp1, p);
            cudaDeviceSynchronize();
            cuda_check_error();

            transpose_g<TF><<<gridGPUTb, blockGPUT>>>(tmp1, p, gd.jtot, gd.itot, gd.ktot);

            cuda_safe_call(cudaMemcpy(p, tmp1, gd.itot*gd.jtot*gd.ktot*sizeof(TF), cudaMemcpyDeviceToDevice));
            cuda_check_error();
        }
    }

    // Backward FFT in the x-direction
    if (TF_is_double)
        complex_TF_x_g<TF, cufftDoubleComplex><<<gridGPU,blockGPU>>>((cufftDoubleComplex*)tmp1, p, gd.itot, gd.jtot, kk, kki,  false);
    else
        complex_TF_x_g<TF, cufftComplex      ><<<gridGPU,blockGPU>>>((cufftComplex*)tmp1,       p, gd.itot, gd.jtot, kk, kki,  false);
    cuda_check_error();

    if (FFT_per_slice) // Batched FFT per horizontal slice
    {
        for (int k=0; k<gd.ktot; ++k)
        {
            const int ijk = k*kk;
            const int ijk2 = 2*k*kki;

            cufft_backward_wrapper<TF>(iplanb, &tmp1[ijk2], &p[ijk]);
        }
        cudaDeviceSynchronize();
        cuda_check_error();
    }
    else // Batch FFT over entire domain
    {
        cufft_backward_wrapper<TF>(iplanb, tmp1, p);
        cudaDeviceSynchronize();
        cuda_check_error();
    }

    // Normalize output
    TF norm_factor = 1./(gd.itot*gd.jtot);
    normalize_g<TF><<<gridGPU,blockGPU>>>(p, gd.itot, gd.jtot, gd.ktot, norm_factor);
    cuda_check_error();
}

template<typename TF>
void Pres<TF>::dct_forward(TF* __restrict__ p, TF* __restrict__ tmp1, TF* __restrict__ tmp2)
{
    const auto& gd = grid.get_grid_data();

    const int kk  = gd.itot*gd.jtot;
    const int kki = (gd.itot/2+1)*gd.jtot;
    const int kkj = (gd.jtot/2+1)*gd.itot;

    // Square grid for transposes.
    const int gridiT = gd.imax/TILE_DIM + (gd.imax%TILE_DIM > 0);
    const int gridjT = gd.jmax/TILE_DIM + (gd.jmax%TILE_DIM > 0);
    dim3 gridGPUTf(gridiT, gridjT, gd.ktot);
    dim3 gridGPUTb(gridjT, gridiT, gd.ktot);
    dim3 blockGPUT(TILE_DIM, TILE_DIM, 1);

    // x-direction: lines (j,k), contiguous in i.
    const Dct_lines lx = {gd.jtot, gd.ktot, gd.itot, kk, 1, gd.itot/2+1, kki, 1};

    dct_reorder(tmp2, p, gd.itot, lx);

    if (FFT_per_slice)
        for (int k=0; k<gd.ktot; ++k)
            cufft_forward_wrapper<TF>(iplanf, &tmp2[k*kk], &tmp1[2*k*kki]);
    else
        cufft_forward_wrapper<TF>(iplanf, tmp2, tmp1);
    cudaDeviceSynchronize();

    dct_post(p, tmp1, gd.itot, lx);

    // y-direction.
    if (gd.jtot > 1)
    {
        if (FFT_per_slice)
        {
            // Lines (i,k), strided in j, as the per-slice `jplanf`.
            const Dct_lines ly = {gd.itot, gd.ktot, 1, kk, gd.itot, 1, kkj, gd.itot};

            dct_reorder(tmp2, p, gd.jtot, ly);

            for (int k=0; k<gd.ktot; ++k)
                cufft_forward_wrapper<TF>(jplanf, &tmp2[k*kk], &tmp1[2*k*kkj]);
            cudaDeviceSynchronize();

            dct_post(p, tmp1, gd.jtot, ly);
        }
        else
        {
            // Transposed field: lines (i,k), contiguous in j.
            const Dct_lines lt = {gd.itot, gd.ktot, gd.jtot, kk, 1, gd.jtot/2+1, kkj, 1};

            transpose_g<TF><<<gridGPUTf, blockGPUT>>>(tmp2, p, gd.itot, gd.jtot, gd.ktot);
            cuda_check_error();

            dct_reorder(p, tmp2, gd.jtot, lt);

            cufft_forward_wrapper<TF>(jplanf, p, tmp1);
            cudaDeviceSynchronize();

            dct_post(tmp2, tmp1, gd.jtot, lt);

            transpose_g<TF><<<gridGPUTb, blockGPUT>>>(p, tmp2, gd.jtot, gd.itot, gd.ktot);
            cuda_check_error();
        }
    }
}

template<typename TF>
void Pres<TF>::dct_backward(TF* __restrict__ p, TF* __restrict__ tmp1, TF* __restrict__ tmp2)
{
    const auto& gd = grid.get_grid_data();

    const int blocki = gd.ithread_block;
    const int blockj = gd.jthread_block;
    const int gridi = gd.imax/blocki + (gd.imax%blocki > 0);
    const int gridj = gd.jmax/blockj + (gd.jmax%blockj > 0);
    dim3 gridGPU (gridi,  gridj,  gd.kmax);
    dim3 blockGPU(blocki, blockj, 1);

    const int kk  = gd.itot*gd.jtot;
    const int kki = (gd.itot/2+1)*gd.jtot;
    const int kkj = (gd.jtot/2+1)*gd.itot;

    const int gridiT = gd.imax/TILE_DIM + (gd.imax%TILE_DIM > 0);
    const int gridjT = gd.jmax/TILE_DIM + (gd.jmax%TILE_DIM > 0);
    dim3 gridGPUTf(gridiT, gridjT, gd.ktot);
    dim3 gridGPUTb(gridjT, gridiT, gd.ktot);
    dim3 blockGPUT(TILE_DIM, TILE_DIM, 1);

    // y-direction.
    if (gd.jtot > 1)
    {
        if (FFT_per_slice)
        {
            const Dct_lines ly = {gd.itot, gd.ktot, 1, kk, gd.itot, 1, kkj, gd.itot};

            idct_pre(tmp1, p, gd.jtot, ly);

            for (int k=0; k<gd.ktot; ++k)
                cufft_backward_wrapper<TF>(jplanb, &tmp1[2*k*kkj], &tmp2[k*kk]);
            cudaDeviceSynchronize();

            idct_deinterleave(p, tmp2, gd.jtot, ly);
        }
        else
        {
            const Dct_lines lt = {gd.itot, gd.ktot, gd.jtot, kk, 1, gd.jtot/2+1, kkj, 1};

            transpose_g<TF><<<gridGPUTf, blockGPUT>>>(tmp2, p, gd.itot, gd.jtot, gd.ktot);
            cuda_check_error();

            idct_pre(tmp1, tmp2, gd.jtot, lt);

            cufft_backward_wrapper<TF>(jplanb, tmp1, p);
            cudaDeviceSynchronize();

            idct_deinterleave(tmp2, p, gd.jtot, lt);

            transpose_g<TF><<<gridGPUTb, blockGPUT>>>(p, tmp2, gd.jtot, gd.itot, gd.ktot);
            cuda_check_error();
        }
    }

    // x-direction.
    const Dct_lines lx = {gd.jtot, gd.ktot, gd.itot, kk, 1, gd.itot/2+1, kki, 1};

    idct_pre(tmp1, p, gd.itot, lx);

    if (FFT_per_slice)
        for (int k=0; k<gd.ktot; ++k)
            cufft_backward_wrapper<TF>(iplanb, &tmp1[2*k*kki], &tmp2[k*kk]);
    else
        cufft_backward_wrapper<TF>(iplanb, tmp1, tmp2);
    cudaDeviceSynchronize();

    idct_deinterleave(p, tmp2, gd.itot, lx);

    // Normalize output: each C2R gives N times the inverse.
    const TF norm_factor = 1./(gd.itot*gd.jtot);
    normalize_g<TF><<<gridGPU,blockGPU>>>(p, gd.itot, gd.jtot, gd.ktot, norm_factor);
    cuda_check_error();
}

// For debugging: FFTs need memory during execution. Check is enough memory is available..
template<typename TF>
void Pres<TF>::check_cufft_memory()
{
//    size_t workSize, totalWorkSize=0;
//    size_t freeMem, totalMem;
//
//    cufftGetSize(iplanf, &workSize);
//    totalWorkSize += workSize;
//    cufftGetSize(jplanf, &workSize);
//    totalWorkSize += workSize;
//    cufftGetSize(iplanb, &workSize);
//    totalWorkSize += workSize;
//    cufftGetSize(jplanb, &workSize);
//    totalWorkSize += workSize;
//
//    // Get available memory GPU
//    cudaMemGetInfo(&freeMem, &totalMem);
//
//    printf("Free GPU=%lu, required FFTs=%lu\n", freeMem, totalWorkSize);
}
#endif


#ifdef FLOAT_SINGLE
template class Pres<float>;
#else
template class Pres<double>;
#endif
