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

/*
 * GPU implementation of the open lateral boundary conditions. The kernels are a
 * one-to-one port of the CPU loops in `boundary_lateral.cxx`; each thread handles
 * one iteration of the CPU loop nest, launched in the same order as on the CPU.
 * Turbulence recycling is not supported on the GPU (the constructor throws).
 */

#include <algorithm>

#include "boundary_lateral.h"
#include "grid.h"
#include "fields.h"
#include "master.h"
#include "timeloop.h"
#include "stats.h"
#include "tools.h"

namespace
{
    // Number of threads along the boundary, normal to the boundary and in the vertical.
    constexpr int nthreads_a = 32;
    constexpr int nthreads_b = 4;

    inline int ceil_div(const int a, const int b) { return a/b + (a%b > 0); }


    template<typename TF> __global__
    void set_lbc_gcs_g(
            const Lbc_location location,
            TF* const __restrict__ fld,
            const TF* const __restrict__ lbc,
            const int ngc, const int nsponge,
            const int iend, const int jend,
            const int kstart, const int kend,
            const int icells, const int jcells)
    {
        // `a` runs along the boundary, `b` over the ghost cells normal to the boundary.
        const int a = blockIdx.x*blockDim.x + threadIdx.x;
        const int b = blockIdx.y*blockDim.y + threadIdx.y;
        const int k = blockIdx.z + kstart;

        if (b >= ngc || k >= kend)
            return;

        const int jstride_out = icells;
        const int kstride_out = icells * jcells;

        int ijk_in, ijk_out;

        if (location == Lbc_location::West || location == Lbc_location::East)
        {
            if (a >= jcells)
                return;

            const int jstride_lbc = ngc + nsponge;
            const int kstride_lbc = jstride_lbc * jcells;

            if (location == Lbc_location::West)
            {
                ijk_in  = b + a*jstride_lbc + k*kstride_lbc;
                ijk_out = b + a*jstride_out + k*kstride_out;
            }
            else
            {
                ijk_in  = (b+nsponge) + a*jstride_lbc + k*kstride_lbc;
                ijk_out = (b+iend   ) + a*jstride_out + k*kstride_out;
            }
        }
        else
        {
            if (a >= icells)
                return;

            const int jstride_lbc = icells;
            const int kstride_lbc = jstride_lbc * (ngc + nsponge);

            if (location == Lbc_location::South)
            {
                ijk_in  = a + b*jstride_lbc + k*kstride_lbc;
                ijk_out = a + b*jstride_out + k*kstride_out;
            }
            else
            {
                ijk_in  = a + (b+nsponge)*jstride_lbc + k*kstride_lbc;
                ijk_out = a + (b+jend   )*jstride_out + k*kstride_out;
            }
        }

        fld[ijk_out] = lbc[ijk_in];

        // Set one ghost cell below the surface (same value as the first level, as on the CPU).
        if (k == kstart)
            fld[ijk_out - kstride_out] = lbc[ijk_in];
    }


    template<typename TF> __global__
    void set_w_top_g(
            TF* const __restrict__ w,
            const TF* const __restrict__ w_top_2d,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kend,
            const int icells, const int ijcells)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x + istart;
        const int j = blockIdx.y*blockDim.y + threadIdx.y + jstart;

        if (i < iend && j < jend)
        {
            const int ij  = i + j*icells;
            w[ij + kend*ijcells] = w_top_2d[ij];
        }
    }


    // Neumann BC of 0 on w over the lateral boundaries.
    template<typename TF> __global__
    void set_ghost_cell_w_g(
            const Lbc_location location,
            TF* const __restrict__ a,
            const int istart, const int iend, const int igc,
            const int jstart, const int jend, const int jgc,
            const int kstart, const int kend,
            const int icells, const int ijcells)
    {
        const int l = blockIdx.x*blockDim.x + threadIdx.x;   // Along the boundary.
        const int n = blockIdx.y*blockDim.y + threadIdx.y;   // Ghost cell index.
        const int k = blockIdx.z + kstart;

        if (k >= kend)
            return;

        if (location == Lbc_location::West || location == Lbc_location::East)
        {
            const int j = l + jstart;
            if (j >= jend || n >= igc)
                return;

            const int ijk_d  = (location == Lbc_location::West) ?
                    (istart     ) + j*icells + k*ijcells : (iend-1) + j*icells + k*ijcells;
            const int ijk_gc = (location == Lbc_location::West) ?
                    (istart-1-n) + j*icells + k*ijcells : (iend+n) + j*icells + k*ijcells;

            a[ijk_gc] = a[ijk_d];
        }
        else
        {
            const int i = l + istart;
            if (i >= iend || n >= jgc)
                return;

            const int ijk_d  = (location == Lbc_location::South) ?
                    i + (jstart    )*icells + k*ijcells : i + (jend-1)*icells + k*ijcells;
            const int ijk_gc = (location == Lbc_location::South) ?
                    i + (jstart-1-n)*icells + k*ijcells : i + (jend+n)*icells + k*ijcells;

            a[ijk_gc] = a[ijk_d];
        }
    }


    // Extrapolate into the corner ghost cells. One thread per ghost column (di, dj) of one corner;
    // the thread loops over all levels, as the levels below `kstart` and above `kend` copy values
    // that the same thread computed first.
    template<typename TF> __global__
    void set_corner_ghost_cell_g(
            TF* const __restrict__ fld,
            const int mpiidx, const int mpiidy,
            const int npx, const int npy,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kstart, const int kend,
            const int icells, const int kcells, const int ijcells)
    {
        const int igc = istart;
        const int jgc = jstart;

        const int di = blockIdx.x*blockDim.x + threadIdx.x + 1;
        const int dj = blockIdx.y*blockDim.y + threadIdx.y + 1;
        const int corner = blockIdx.z;   // 0=SW, 1=SE, 2=NW, 3=NE

        if (di > igc || dj > jgc)
            return;

        const bool west  = (corner == 0 || corner == 2);
        const bool south = (corner == 0 || corner == 1);

        // Only the corners of the full domain are extrapolated.
        if (mpiidx != (west ? 0 : npx-1))
            return;

        if (mpiidy != (south ? 0 : npy-1))
            return;

        const int ii = 1;
        const int jj = icells;
        const int kk = ijcells;

        const int i0 = west  ? istart : iend-1;
        const int j0 = south ? jstart : jend-1;

        const int i = west  ? istart-di : (iend-1)+di;
        const int j = south ? jstart-dj : (jend-1)+dj;

        for (int k=kstart; k<kend; ++k)
        {
            const int ijk0 = i0 + j0*jj + k*kk;
            const TF dfdi = west  ? fld[ijk0] - fld[ijk0-ii] : fld[ijk0+ii] - fld[ijk0];
            const TF dfdj = south ? fld[ijk0] - fld[ijk0-jj] : fld[ijk0+jj] - fld[ijk0];

            const TF fi = west  ? -di*dfdi : di*dfdi;
            const TF fj = south ? -dj*dfdj : dj*dfdj;

            fld[i + j*jj + k*kk] = fld[ijk0] + fi + fj;
        }

        for (int k=0; k<kstart; ++k)
            fld[i + j*jj + k*kk] = fld[i + j*jj + kstart*kk];

        for (int k=kend; k<kcells; ++k)
            fld[i + j*jj + k*kk] = fld[i + j*jj + (kend-1)*kk];
    }


    // Diffusion normal to the lateral boundaries in the `n_filter` cells next to them, where the flow leaves
    // the domain (see the CPU kernel).
    template<typename TF> __global__
    void lateral_filter_g(
            TF* const __restrict__ at,
            const TF* const __restrict__ a,
            const TF* const __restrict__ u,
            const TF* const __restrict__ v,
            const TF c_filter,
            const int n_filter,
            const TF dxi, const TF dyi,
            const bool west, const bool east,
            const bool south, const bool north,
            const int istart_fld, const int jstart_fld,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kstart, const int kend,
            const int icells, const int ijcells)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x + istart_fld;
        const int j = blockIdx.y*blockDim.y + threadIdx.y + jstart_fld;
        const int k = blockIdx.z + kstart;

        if (i >= iend || j >= jend || k >= kend)
            return;

        // Rate along x from the west and east edges, along y from the south and north edges.
        TF rate_x = TF(0);
        TF rate_y = TF(0);

        if (west && i-istart < n_filter)
        {
            const TF u_out = -u[istart + j*icells + k*ijcells];
            rate_x = fmax(rate_x, u_out * dxi * TF(n_filter-(i-istart)));
        }
        if (east && iend-1-i < n_filter)
        {
            const TF u_out = u[iend + j*icells + k*ijcells];
            rate_x = fmax(rate_x, u_out * dxi * TF(n_filter-(iend-1-i)));
        }
        if (south && j-jstart < n_filter)
        {
            const TF v_out = -v[i + jstart*icells + k*ijcells];
            rate_y = fmax(rate_y, v_out * dyi * TF(n_filter-(j-jstart)));
        }
        if (north && jend-1-j < n_filter)
        {
            const TF v_out = v[i + jend*icells + k*ijcells];
            rate_y = fmax(rate_y, v_out * dyi * TF(n_filter-(jend-1-j)));
        }

        if (rate_x <= TF(0) && rate_y <= TF(0))
            return;

        const int ijk = i + j*icells + k*ijcells;
        const TF fx = c_filter * rate_x / TF(n_filter);
        const TF fy = c_filter * rate_y / TF(n_filter);

        at[ijk] += fx * (a[ijk-1] + a[ijk+1] - TF(2)*a[ijk])
                 + fy * (a[ijk-icells] + a[ijk+icells] - TF(2)*a[ijk]);
    }


    template<typename TF> __device__
    TF diffusion_3x3x3_g(
        const TF* const __restrict__ fld,
        const TF lbc_val,
        const int ijk,
        const int icells)
    {
        const TF vc = lbc_val - fld[ijk];
        const TF v1 = lbc_val - fld[ijk-1];
        const TF v2 = lbc_val - fld[ijk+1];
        const TF v3 = lbc_val - fld[ijk-icells];
        const TF v4 = lbc_val - fld[ijk+icells];

        return v1 + v2 + v3 + v4 - TF(4) * vc;
    }


    template<typename TF> __global__
    void lateral_sponge_u_g(
            const Lbc_location location,
            TF* const __restrict__ ut,
            const TF* const __restrict__ u,
            const TF* const __restrict__ lbc_u,
            const TF tau_sponge,
            const TF w_diff,
            const int nsponge,
            const int igc,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kstart, const int kend,
            const int icells, const int jcells,
            const int ijcells)
    {
        const int j = blockIdx.x*blockDim.x + threadIdx.x + jstart;
        const int nstart = (location==Lbc_location::West) ? 2 : 1;
        const int n = blockIdx.y*blockDim.y + threadIdx.y + nstart;
        const int k = blockIdx.z + kstart;

        if (j >= jend || n > nsponge || k >= kend)
            return;

        const int igc_pad = (location==Lbc_location::West) ? igc+1 : igc;
        const int jstride_lbc = igc_pad+nsponge;

        const TF w_dt = TF(1) / tau_sponge;

        const int ilbc = (location==Lbc_location::West) ? igc+n-1 : nsponge-n;
        const int ijk_lbc = ilbc + j*jstride_lbc + k*jstride_lbc*jcells;

        const int i = (location==Lbc_location::West) ? istart+(n-1) : iend-n;
        const int ijk = i + j*icells + k*ijcells;

        const TF u_diff = diffusion_3x3x3_g(u, lbc_u[ijk_lbc], ijk, icells);

        const TF f_sponge = (TF(1)+nsponge-n) / nsponge;
        const TF w1n = w_dt * f_sponge;
        const TF w2n = w_diff * f_sponge;

        ut[ijk] += w1n * (lbc_u[ijk_lbc]-u[ijk]);
        ut[ijk] -= w2n * u_diff;
    }


    template<typename TF> __global__
    void lateral_sponge_v_g(
            const Lbc_location location,
            TF* const __restrict__ vt,
            const TF* const __restrict__ v,
            const TF* const __restrict__ lbc_v,
            const TF tau_sponge,
            const TF w_diff,
            const int nsponge,
            const int jgc,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kstart, const int kend,
            const int icells, const int jcells,
            const int ijcells)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x + istart;
        const int n = blockIdx.y*blockDim.y + threadIdx.y + 2;
        const int k = blockIdx.z + kstart;

        if (i >= iend || n > nsponge || k >= kend)
            return;

        const int jgc_pad = (location==Lbc_location::South) ? jgc+1 : jgc;

        const TF w_dt = TF(1) / tau_sponge;

        const int jlbc = (location==Lbc_location::South) ? jgc+n-1 : nsponge-n;
        const int ijk_lbc = i + jlbc*icells + k*icells*(jgc_pad+nsponge);

        const int j = (location==Lbc_location::South) ? jstart+(n-1) : jend-(n-1);
        const int ijk = i + j*icells + k*ijcells;

        const TF v_diff = diffusion_3x3x3_g(v, lbc_v[ijk_lbc], ijk, icells);

        const TF f_sponge = (TF(1)+nsponge-n) / nsponge;
        const TF w1n = w_dt * f_sponge;
        const TF w2n = w_diff * f_sponge;

        vt[ijk] += w1n * (lbc_v[ijk_lbc]-v[ijk]);
        vt[ijk] -= w2n * v_diff;
    }


    template<typename TF> __global__
    void lateral_sponge_s_g(
            const Lbc_location location,
            TF* const __restrict__ at,
            const TF* const __restrict__ a,
            const TF* const __restrict__ lbc,
            const TF tau_sponge,
            const TF w_diff,
            const int nsponge,
            const int npx, const int npy,
            const int mpiidx, const int mpiidy,
            const int igc, const int jgc,
            const int istart, const int iend,
            const int jstart, const int jend,
            const int kstart, const int kend,
            const int icells, const int jcells,
            const int ijcells)
    {
        const int l = blockIdx.x*blockDim.x + threadIdx.x;   // Along the boundary.
        const int n = blockIdx.y*blockDim.y + threadIdx.y + 1;
        const int k = blockIdx.z + kstart;

        if (n > nsponge || k >= kend)
            return;

        const TF w_dt = TF(1) / tau_sponge;
        const TF f_sponge = (TF(1)+nsponge-(n+TF(0.5))) / nsponge;
        const TF w1n = w_dt * f_sponge;
        const TF w2n = w_diff * f_sponge;

        int ijk, ijk_lbc;

        if (location == Lbc_location::West || location == Lbc_location::East)
        {
            // Offset in y-direction for domain corners.
            const int jstart_loc = mpiidy == 0     ? jstart + (n-1) : jstart;
            const int jend_loc   = mpiidy == npy-1 ? jend   - (n-1) : jend;

            const int j = l + jstart;
            if (j < jstart_loc || j >= jend_loc)
                return;

            const int jstride_lbc = igc+nsponge;
            const int ilbc = (location==Lbc_location::West) ? igc+n-1 : nsponge-n;
            ijk_lbc = ilbc + j*jstride_lbc + k*jstride_lbc*jcells;

            const int i = (location==Lbc_location::West) ? istart+n-1 : iend-n;
            ijk = i + j*icells + k*ijcells;
        }
        else
        {
            const int istart_loc = (mpiidx == 0)     ? istart + n : istart;
            const int iend_loc   = (mpiidx == npx-1) ? iend   - n : iend;

            const int i = l + istart;
            if (i < istart_loc || i >= iend_loc)
                return;

            const int kstride_lbc = jgc + nsponge;
            const int jlbc = (location==Lbc_location::South) ? jgc+n-1 : nsponge-n;
            ijk_lbc = i + jlbc*icells + k*icells*kstride_lbc;

            const int j = (location==Lbc_location::South) ? jstart+n-1 : jend-n;
            ijk = i + j*icells + k*ijcells;
        }

        const TF a_diff = diffusion_3x3x3_g(a, lbc[ijk_lbc], ijk, icells);

        at[ijk] += w1n * (lbc[ijk_lbc]-a[ijk]);
        at[ijk] -= w2n * a_diff;
    }


    template<typename TF> __global__
    void interpolate_g(
            TF* const __restrict__ fld,
            const TF* const __restrict__ fld_prev,
            const TF* const __restrict__ fld_next,
            const int size,
            const TF f0)
    {
        const int n = blockIdx.x*blockDim.x + threadIdx.x;
        if (n < size)
            fld[n] = f0 * fld_prev[n] + (TF(1) - f0) * fld_next[n];
    }


    template<typename TF> __global__
    void fill_g(TF* const __restrict__ fld, const TF value, const int size)
    {
        const int n = blockIdx.x*blockDim.x + threadIdx.x;
        if (n < size)
            fld[n] = value;
    }


    template<typename TF>
    void launch_interpolate(cuda_vector<TF>& fld, cuda_vector<TF>& prev, cuda_vector<TF>& next, const TF f0)
    {
        const int size = fld.size();
        const int nthreads = 256;
        interpolate_g<TF><<<ceil_div(size, nthreads), nthreads>>>(fld, prev, next, size, f0);
        cuda_check_error();
    }


    template<typename TF>
    void upload(const std::vector<TF>& src, cuda_vector<TF>& dst)
    {
        if (src.size() != dst.size())
            throw std::runtime_error("Boundary_lateral: host/device LBC size mismatch");
        cuda_safe_call(cudaMemcpy(dst, src.data(), src.size()*sizeof(TF), cudaMemcpyHostToDevice));
    }


    template<typename TF>
    void allocate_and_upload(const Lbc_map<TF>& lbc, Lbc_map_g<TF>& lbc_g)
    {
        for (auto& it : lbc)
        {
            lbc_g.emplace(it.first, cuda_vector<TF>(it.second.size()));
            upload(it.second, lbc_g.at(it.first));
        }
    }
}


template<typename TF>
void Boundary_lateral<TF>::prepare_device()
{
    if (!sw_openbc)
        return;

    auto& gd = grid.get_grid_data();

    // Current LBCs: constant (read in `create()`), or interpolated in time on the GPU.
    allocate_and_upload(lbc_w, lbc_w_g);
    allocate_and_upload(lbc_e, lbc_e_g);
    allocate_and_upload(lbc_s, lbc_s_g);
    allocate_and_upload(lbc_n, lbc_n_g);

    if (sw_openbc_uv)
    {
        w_top_2d_g.allocate(gd.ijcells);
        upload(w_top_2d, w_top_2d_g);
    }

    if (sw_timedep)
    {
        allocate_and_upload(lbc_w_prev, lbc_w_prev_g);
        allocate_and_upload(lbc_e_prev, lbc_e_prev_g);
        allocate_and_upload(lbc_s_prev, lbc_s_prev_g);
        allocate_and_upload(lbc_n_prev, lbc_n_prev_g);

        allocate_and_upload(lbc_w_next, lbc_w_next_g);
        allocate_and_upload(lbc_e_next, lbc_e_next_g);
        allocate_and_upload(lbc_s_next, lbc_s_next_g);
        allocate_and_upload(lbc_n_next, lbc_n_next_g);

        if (sw_openbc_uv && sw_wtop_2d)
        {
            w_top_2d_prev_g.allocate(gd.ijcells);
            w_top_2d_next_g.allocate(gd.ijcells);
            upload(w_top_2d_prev, w_top_2d_prev_g);
            upload(w_top_2d_next, w_top_2d_next_g);
        }
    }
}


template<typename TF>
void Boundary_lateral<TF>::clear_device()
{
    // `cuda_vector` frees its memory on destruction.
}


template<typename TF>
void Boundary_lateral<TF>::upload_timedep_g()
{
    // Copy the (on the host) shifted and newly read LBCs to the GPU.
    auto upload_map = [&](const Lbc_map<TF>& lbc, Lbc_map_g<TF>& lbc_g)
    {
        for (auto& it : lbc)
            upload(it.second, lbc_g.at(it.first));
    };

    upload_map(lbc_w_prev, lbc_w_prev_g);
    upload_map(lbc_e_prev, lbc_e_prev_g);
    upload_map(lbc_s_prev, lbc_s_prev_g);
    upload_map(lbc_n_prev, lbc_n_prev_g);

    upload_map(lbc_w_next, lbc_w_next_g);
    upload_map(lbc_e_next, lbc_e_next_g);
    upload_map(lbc_s_next, lbc_s_next_g);
    upload_map(lbc_n_next, lbc_n_next_g);

    if (sw_openbc_uv && sw_wtop_2d)
    {
        upload(w_top_2d_prev, w_top_2d_prev_g);
        upload(w_top_2d_next, w_top_2d_next_g);
    }
}


template<typename TF>
void Boundary_lateral<TF>::interpolate_timedep_g(const TF f0)
{
    auto& gd = grid.get_grid_data();

    if (sw_openbc_uv)
    {
        if (sw_wtop_2d)
            launch_interpolate(w_top_2d_g, w_top_2d_prev_g, w_top_2d_next_g, f0);
        else
        {
            const TF w_top_now = f0 * w_top_prev + (TF(1) - f0) * w_top_next;
            const int nthreads = 256;
            fill_g<TF><<<ceil_div(gd.ijcells, nthreads), nthreads>>>(w_top_2d_g, w_top_now, gd.ijcells);
            cuda_check_error();
        }
    }

    auto interpolate_map = [&](Lbc_map_g<TF>& lbc_g, Lbc_map_g<TF>& prev_g, Lbc_map_g<TF>& next_g)
    {
        for (auto& it : lbc_g)
            launch_interpolate(it.second, prev_g.at(it.first), next_g.at(it.first), f0);
    };

    // The maps only contain the edges that this MPI subdomain owns.
    interpolate_map(lbc_w_g, lbc_w_prev_g, lbc_w_next_g);
    interpolate_map(lbc_e_g, lbc_e_prev_g, lbc_e_next_g);
    interpolate_map(lbc_s_g, lbc_s_prev_g, lbc_s_next_g);
    interpolate_map(lbc_n_g, lbc_n_prev_g, lbc_n_next_g);
}


template <typename TF>
void Boundary_lateral<TF>::set_ghost_cells(
        Timeloop<TF>& timeloop)
{
    if (!sw_openbc)
        return;

    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    auto set_lbc_gcs_wrapper = [&](
            const Lbc_location location,
            const std::string& fld,
            cuda_vector<TF>& lbc)
    {
        int ngc = gd.igc;
        if (fld == "u" && location == Lbc_location::West)
            ngc += 1;
        if (fld == "v" && location == Lbc_location::South)
            ngc += 1;

        const int nalong = (location == Lbc_location::West || location == Lbc_location::East) ? gd.jcells : gd.icells;

        dim3 grid_gpu(ceil_div(nalong, nthreads_a), ceil_div(ngc, nthreads_b), gd.kend-gd.kstart);
        dim3 block_gpu(nthreads_a, nthreads_b, 1);

        set_lbc_gcs_g<TF><<<grid_gpu, block_gpu>>>(
                location,
                fields.ap.at(fld)->fld_g,
                lbc,
                ngc, n_sponge,
                gd.iend, gd.jend,
                gd.kstart, gd.kend,
                gd.icells, gd.jcells);
        cuda_check_error();
    };

    auto set_gcs = [&](const std::string& fld)
    {
        if (md.mpicoordx == 0)
            set_lbc_gcs_wrapper(Lbc_location::West, fld, lbc_w_g.at(fld));
        if (md.mpicoordx == md.npx-1)
            set_lbc_gcs_wrapper(Lbc_location::East, fld, lbc_e_g.at(fld));
        if (md.mpicoordy == 0)
            set_lbc_gcs_wrapper(Lbc_location::South, fld, lbc_s_g.at(fld));
        if (md.mpicoordy == md.npy-1)
            set_lbc_gcs_wrapper(Lbc_location::North, fld, lbc_n_g.at(fld));
    };

    if (sw_openbc_uv)
    {
        set_gcs("u");
        set_gcs("v");
    }

    if (sw_openbc_w)
        set_gcs("w");

    for (auto& fld : slist)
        set_gcs(fld);

    // Set vertical velocity at domain top.
    if (sw_openbc_uv)
    {
        dim3 grid_gpu(ceil_div(gd.imax, gd.ithread_block), ceil_div(gd.jmax, gd.jthread_block), 1);
        dim3 block_gpu(gd.ithread_block, gd.jthread_block, 1);

        set_w_top_g<TF><<<grid_gpu, block_gpu>>>(
                fields.mp.at("w")->fld_g,
                w_top_2d_g,
                gd.istart, gd.iend,
                gd.jstart, gd.jend,
                gd.kend,
                gd.icells, gd.ijcells);
        cuda_check_error();
    }

    if (sw_neumann_w)
    {
        auto set_ghost_cell_w_wrapper = [&](const Lbc_location location)
        {
            const bool we = (location == Lbc_location::West || location == Lbc_location::East);
            const int nalong = we ? gd.jmax : gd.imax;
            const int ngc = we ? gd.igc : gd.jgc;

            // kend+1: also the top boundary value of w.
            dim3 grid_gpu(ceil_div(nalong, nthreads_a), ceil_div(ngc, nthreads_b), gd.kend+1-gd.kstart);
            dim3 block_gpu(nthreads_a, nthreads_b, 1);

            set_ghost_cell_w_g<TF><<<grid_gpu, block_gpu>>>(
                    location,
                    fields.mp.at("w")->fld_g,
                    gd.istart, gd.iend, gd.igc,
                    gd.jstart, gd.jend, gd.jgc,
                    gd.kstart, gd.kend+1,
                    gd.icells, gd.ijcells);
            cuda_check_error();
        };

        if (md.mpicoordx == 0)
            set_ghost_cell_w_wrapper(Lbc_location::West);
        if (md.mpicoordx == md.npx-1)
            set_ghost_cell_w_wrapper(Lbc_location::East);
        if (md.mpicoordy == 0)
            set_ghost_cell_w_wrapper(Lbc_location::South);
        if (md.mpicoordy == md.npy-1)
            set_ghost_cell_w_wrapper(Lbc_location::North);

        dim3 grid_gpu(ceil_div(gd.igc, nthreads_b), ceil_div(gd.jgc, nthreads_b), 4);
        dim3 block_gpu(nthreads_b, nthreads_b, 1);

        set_corner_ghost_cell_g<TF><<<grid_gpu, block_gpu>>>(
                fields.mp.at("w")->fld_g,
                md.mpicoordx, md.mpicoordy,
                md.npx, md.npy,
                gd.istart, gd.iend,
                gd.jstart, gd.jend,
                gd.kstart, gd.kend+1,
                gd.icells, gd.kcells, gd.ijcells);
        cuda_check_error();
    }
}


template <typename TF>
void Boundary_lateral<TF>::exec_lateral_sponge(
        Stats<TF>& stats)
{
    if (!sw_openbc)
        return;

    auto& gd = grid.get_grid_data();
    auto& md = master.get_MPI_data();

    if (n_filter > 0)
    {
        const bool west  = (md.mpicoordx == 0);
        const bool east  = (md.mpicoordx == md.npx-1);
        const bool south = (md.mpicoordy == 0);
        const bool north = (md.mpicoordy == md.npy-1);

        const int blocki = gd.ithread_block;
        const int blockj = gd.jthread_block;

        auto filter_wrapper = [&](const std::string& name)
        {
            // `u` at `istart` and `v` at `jstart` are on the boundary, and are set by the LBCs.
            const int istart = (name == "u" && west)  ? gd.istart+1 : gd.istart;
            const int jstart = (name == "v" && south) ? gd.jstart+1 : gd.jstart;
            const int kstart = (name == "w") ? gd.kstart+1 : gd.kstart;

            dim3 grid_gpu(ceil_div(gd.iend-istart, blocki), ceil_div(gd.jend-jstart, blockj), gd.kend-kstart);
            dim3 block_gpu(blocki, blockj, 1);

            lateral_filter_g<TF><<<grid_gpu, block_gpu>>>(
                    fields.at.at(name)->fld_g,
                    fields.ap.at(name)->fld_g,
                    fields.mp.at("u")->fld_g,
                    fields.mp.at("v")->fld_g,
                    c_filter, n_filter,
                    gd.dxi, gd.dyi,
                    west, east, south, north,
                    istart, jstart,
                    gd.istart, gd.iend,
                    gd.jstart, gd.jend,
                    kstart, gd.kend,
                    gd.icells, gd.ijcells);
            cuda_check_error();
        };

        filter_wrapper("u");
        filter_wrapper("v");
        filter_wrapper("w");

        for (auto& fld : slist)
            filter_wrapper(fld);
    }

    if (!sw_sponge)
        return;

    // n runs from 1 (or 2) to n_sponge.
    const int nthreads_n = nthreads_b;
    const int nblocks_n = ceil_div(n_sponge, nthreads_n);

    auto sponge_layer_wrapper = [&](
            const Lbc_location location,
            Lbc_map_g<TF>& lbc_map,
            const std::string& name)
    {
        const int kstart = (name == "w") ? gd.kstart+1 : gd.kstart;
        const bool we = (location == Lbc_location::West || location == Lbc_location::East);
        const int nalong = we ? gd.jmax : gd.imax;

        dim3 grid_gpu(ceil_div(nalong, nthreads_a), nblocks_n, gd.kend-kstart);
        dim3 block_gpu(nthreads_a, nthreads_n, 1);

        lateral_sponge_s_g<TF><<<grid_gpu, block_gpu>>>(
                location,
                fields.at.at(name)->fld_g,
                fields.ap.at(name)->fld_g,
                lbc_map.at(name),
                tau_sponge,
                w_diff,
                n_sponge,
                md.npx, md.npy,
                md.mpicoordx, md.mpicoordy,
                gd.igc, gd.jgc,
                gd.istart, gd.iend,
                gd.jstart, gd.jend,
                kstart, gd.kend,
                gd.icells, gd.jcells,
                gd.ijcells);
        cuda_check_error();
    };

    auto sponge_layer_u_wrapper = [&](
            const Lbc_location location,
            Lbc_map_g<TF>& lbc_map)
    {
        dim3 grid_gpu(ceil_div(gd.jmax, nthreads_a), nblocks_n, gd.kmax);
        dim3 block_gpu(nthreads_a, nthreads_n, 1);

        lateral_sponge_u_g<TF><<<grid_gpu, block_gpu>>>(
                location,
                fields.mt.at("u")->fld_g,
                fields.mp.at("u")->fld_g,
                lbc_map.at("u"),
                tau_sponge,
                w_diff,
                n_sponge,
                gd.igc,
                gd.istart, gd.iend,
                gd.jstart, gd.jend,
                gd.kstart, gd.kend,
                gd.icells, gd.jcells,
                gd.ijcells);
        cuda_check_error();
    };

    auto sponge_layer_v_wrapper = [&](
            const Lbc_location location,
            Lbc_map_g<TF>& lbc_map)
    {
        dim3 grid_gpu(ceil_div(gd.imax, nthreads_a), nblocks_n, gd.kmax);
        dim3 block_gpu(nthreads_a, nthreads_n, 1);

        lateral_sponge_v_g<TF><<<grid_gpu, block_gpu>>>(
                location,
                fields.mt.at("v")->fld_g,
                fields.mp.at("v")->fld_g,
                lbc_map.at("v"),
                tau_sponge,
                w_diff,
                n_sponge,
                gd.jgc,
                gd.istart, gd.iend,
                gd.jstart, gd.jend,
                gd.kstart, gd.kend,
                gd.icells, gd.jcells,
                gd.ijcells);
        cuda_check_error();
    };

    if (sw_openbc_uv)
    {
        // Same order as on the CPU: first the `_u` and `_v` kernels, then the generic one.
        if (md.mpicoordx == 0)
            sponge_layer_u_wrapper(Lbc_location::West, lbc_w_g);
        if (md.mpicoordx == md.npx-1)
            sponge_layer_u_wrapper(Lbc_location::East, lbc_e_g);
        if (md.mpicoordy == 0)
            sponge_layer_wrapper(Lbc_location::South, lbc_s_g, "u");
        if (md.mpicoordy == md.npy-1)
            sponge_layer_wrapper(Lbc_location::North, lbc_n_g, "u");

        if (md.mpicoordy == 0)
            sponge_layer_v_wrapper(Lbc_location::South, lbc_s_g);
        if (md.mpicoordy == md.npy-1)
            sponge_layer_v_wrapper(Lbc_location::North, lbc_n_g);
        if (md.mpicoordx == 0)
            sponge_layer_wrapper(Lbc_location::West, lbc_w_g, "v");
        if (md.mpicoordx == md.npx-1)
            sponge_layer_wrapper(Lbc_location::East, lbc_e_g, "v");

        stats.calc_tend(*fields.mt.at("u"), tend_name);
        stats.calc_tend(*fields.mt.at("v"), tend_name);
    }

    if (sw_openbc_w)
    {
        if (md.mpicoordx == 0)
            sponge_layer_wrapper(Lbc_location::West, lbc_w_g, "w");
        if (md.mpicoordx == md.npx-1)
            sponge_layer_wrapper(Lbc_location::East, lbc_e_g, "w");
        if (md.mpicoordy == 0)
            sponge_layer_wrapper(Lbc_location::South, lbc_s_g, "w");
        if (md.mpicoordy == md.npy-1)
            sponge_layer_wrapper(Lbc_location::North, lbc_n_g, "w");

        stats.calc_tend(*fields.mt.at("w"), tend_name);
    }

    // NOTE: this mirrors the CPU code, where the scalar sponge on the east, south and north
    // edges is only applied if turbulence recycling is enabled on that edge. As recycling is
    // not supported on the GPU, scalars are only nudged at the west boundary.
    for (auto& fld : slist)
    {
        if (md.mpicoordx == 0)
            sponge_layer_wrapper(Lbc_location::West, lbc_w_g, fld);
        if (md.mpicoordx == md.npx-1 && sw_recycle[Lbc_location::East])
            sponge_layer_wrapper(Lbc_location::East, lbc_e_g, fld);
        if (md.mpicoordy == 0 && sw_recycle[Lbc_location::South])
            sponge_layer_wrapper(Lbc_location::South, lbc_s_g, fld);
        if (md.mpicoordy == md.npy-1 && sw_recycle[Lbc_location::North])
            sponge_layer_wrapper(Lbc_location::North, lbc_n_g, fld);

        stats.calc_tend(*fields.at.at(fld), tend_name);
    }
}


#ifdef FLOAT_SINGLE
template class Boundary_lateral<float>;
#else
template class Boundary_lateral<double>;
#endif
