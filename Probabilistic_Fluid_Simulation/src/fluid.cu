/*
 * CUDA kernels for computing a fluid simulation
 * on GPU devices.
 */

#include <iostream>
#include <stdio.h>

#include "../includes/fluid.hpp"

#define BLOCK_SIZE_X (16)
#define BLOCK_SIZE_Y (16)

#define IX(i,j,k,w,c) ((j*w*c)+(i*c)+k)

namespace {
    __device__ int asIdx(int i, int j, int k, int width, int channels) {
        return (j * width * channels) + (i * channels) + k;
    }

    __device__ float jacobi(float xl, float xr, float xt, float xb, float alpha, float beta, float b){
        return (xl+xr+xt+xb+alpha*b)/beta;
    }

    void swapBuffers(float **vp, float **tmp) {
        /*float* swap = vp->data;
        vp->data = tmp->data;
        tmp->data = swap;*/
        float *swap = *vp;
        (*vp) = (*tmp);
        (*tmp) = swap;
    }
}

__global__ void computeDivergence(float *vp, float *vp_out, float dt, int vx, int vy, int vz) {
    int w = vx, h = vy, c = vz;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= w || j >= h) return;

    float *data_in = (vp);
    float *data_out = (vp_out);

    float gamma = -1.0f / dt;  //Divergence scaling factor

    int iminus = (i - 1 + w) % w;
    int iplus  = (i + 1) % w;
    int jminus = (j - 1 + h) % h;
    int jplus  = (j + 1) % h;

    float uR = data_in[asIdx(iplus, j, 0, w, c)] - data_in[asIdx(iminus, j, 0, w, c)];
    float vT = data_in[asIdx(i, jplus, 1, w, c)] - data_in[asIdx(i, jminus, 1, w, c)];

    float divergence = gamma * (uR + vT);

    data_in[asIdx(i, j, 3, w, c)] = divergence;
    data_out[asIdx(i, j, 3, w, c)] = divergence;
}

__global__ void advect(float *vp, float *vp_out, float dt, int vx, int vy, int vz){
    //Perform advection
    int width = vx, height = vy, depth = vz;
    float *field = (vp);
    float *new_field = (vp_out);

    float fwidth = (float)width;
    float fheight = (float)height;

    int index_x = blockDim.x * blockIdx.x + threadIdx.x;
    int index_y = blockDim.y * blockIdx.y + threadIdx.y;

    int stride_x = blockDim.x * gridDim.x;
    int stride_y = blockDim.y * gridDim.y;


    if (index_x >= width || index_y >= height) return;

    for (int j = index_y; j < height; j += stride_y) {
        for (int i = index_x; i < width; i += stride_x) { 
            int x_idx = asIdx(i, j, 0, width, depth);
            int y_idx = asIdx(i, j, 1, width, depth);

            float vx = field[x_idx];
            float vy = field[y_idx];

            float x_prev = (float)i - dt * vx;
            float y_prev = (float)j - dt * vy;

            float xrem = fmodf(fmodf(x_prev, fwidth) + fwidth, fwidth);
            float yrem = fmodf(fmodf(y_prev, fheight) + fheight, fheight);
            x_prev = xrem;
            y_prev = yrem;

            int i0 = int(x_prev), j0 = int(y_prev);
            int i1 = (i0 + 1) % width, j1 = (j0 + 1) % height;
            float sx = x_prev - (float)i0, sy = y_prev - (float)j0;

            for (int vel_dir = 0; vel_dir < 2; vel_dir++) {
                new_field[asIdx(i, j, vel_dir, width, depth)] =
                    (1 - sx) * (1 - sy) * field[asIdx(i0, j0, vel_dir, width, depth)] +
                    sx * (1 - sy) * field[asIdx(i1, j0, vel_dir, width, depth)] +
                    (1 - sx) * sy * field[asIdx(i0, j1, vel_dir, width, depth)] +
                    sx * sy * field[asIdx(i1, j1, vel_dir, width, depth)];
            }
        }
    }
}

__global__ void advect_color(float *image, float *itmp, float *vp,
                             float dt,
                             int ix, int iy, int iz,
                             int vx, int vy, int vz)
{
    int iwidth = ix,  iheight = iy,  idepth = iz;
    int vwidth = vx,  vheight = vy,  vdepth = vz;

    float fiwidth  = (float)iwidth;
    float fiheight = (float)iheight;

    float fvwidth  = (float)vwidth;
    float fvheight = (float)vheight;

    //scaling from image grid → velocity grid
    float viw = fvwidth  / fiwidth;
    float vih = fvheight / fiheight;

    int index_x = blockIdx.x * blockDim.x + threadIdx.x;
    int index_y = blockIdx.y * blockDim.y + threadIdx.y;

    int stride_x = blockDim.x * gridDim.x;
    int stride_y = blockDim.y * gridDim.y;

    if (index_x >= iwidth || index_y >= iheight) return;

    for (int j = index_y; j < iheight; j += stride_y) {
        for (int i = index_x; i < iwidth; i += stride_x) {

            //Map image pixel → velocity pixel
            int vi = (int)((float)i * viw);
            int vj = (int)((float)j * vih);

            //sample velocity from the velocity field
            float vx_val = vp[asIdx(vi, vj, 0, vwidth, vdepth)];
            float vy_val = vp[asIdx(vi, vj, 1, vwidth, vdepth)];

            //Backtrace in image space
            float x_prev = (float)i - dt * vx_val;
            float y_prev = (float)j - dt * vy_val;

            //wrapping mode (periodic)
            x_prev = fmodf(fmodf(x_prev, fiwidth)  + fiwidth,  fiwidth);
            y_prev = fmodf(fmodf(y_prev, fiheight) + fiheight, fiheight);

            int i0 = (int)x_prev;
            int j0 = (int)y_prev;
            int i1 = (i0 + 1) % iwidth;
            int j1 = (j0 + 1) % iheight;

            float sx = x_prev - (float)i0;
            float sy = y_prev - (float)j0;

            //interpolate RGB
            for (int k = 0; k < idepth; k++) {
                itmp[asIdx(i, j, k, iwidth, idepth)] =
                    (1 - sx) * (1 - sy) * image[asIdx(i0, j0, k, iwidth, idepth)] +
                    (    sx) * (1 - sy) * image[asIdx(i1, j0, k, iwidth, idepth)] +
                    (1 - sx) * (    sy) * image[asIdx(i0, j1, k, iwidth, idepth)] +
                    (    sx) * (    sy) * image[asIdx(i1, j1, k, iwidth, idepth)];
            }
        }
    }
}

__global__ void diffuse(float *vp, float *vp_out, float viscosity, float dt, int vx, int vy, int vz){
    float alpha = viscosity * dt;
    float beta = 1.0 + 4.0 * alpha;

    int w = vx, h = vy, c = vz;
    float *data = (vp);
    float *data_out = (vp_out);

    int tid_i = blockIdx.x * blockDim.x + threadIdx.x;
    int tid_j = blockIdx.y * blockDim.y + threadIdx.y;

    int stride_i = blockDim.x * gridDim.x;
    int stride_j = blockDim.y * gridDim.y;

    for (int i = tid_i; i < w; i += stride_i) {
        for (int j = tid_j; j < h; j += stride_j) {
            //For x and y components of velocity (channels 0 and 1)
            for (int k = 0; k < 2; k++) {
                int iminus = ( (i - 1 + w) % w );
                int iplus  = ( (i + 1)     % w );
                int jminus = ( (j - 1 + h) % h );
                int jplus  = ( (j + 1)     % h );

                //Get top, bottom, left, right elements
                float left = data[asIdx(iminus, j, k, w, c)];
                float right = data[asIdx(iplus, j, k, w, c)];
                float top = data[asIdx(i, jminus, k, w, c)];
                float bottom = data[asIdx(i, jplus, k, w, c)];
                float u_n = data[asIdx(i, j, k, w, c)];

                data_out[asIdx(i, j, k, w, c)] = jacobi(
                    alpha * left,
                    alpha * right,
                    alpha * top,
                    alpha * bottom,
                    1.0f,
                    beta,
                    u_n
                );
            }
        }
    }
}

__global__ void addForces(float *vp, float *vp_out,
                          int fx, int fy,
                          float strength, int radius, float dt,
                          int w, int h, int d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    fx = ((fx % w) + w) % w;
    fy = ((fy % h) + h) % h;

    if (i >= w || j >= h) return;

    int iw = ((i % w) + w) % w;
    int jw = ((j % h) + h) % h;

    float radius2 = float(radius * radius);
    float inv_r2  = 1.0f / radius2;

    //Compute distance from force center
    float dx = float(i - fx);
    float dy = float(j - fy);
    float dist2 = dx * dx + dy * dy;

    float vx_old = vp[asIdx(iw, jw, 0, w, d)];
    float vy_old = vp[asIdx(iw, jw, 1, w, d)];

    if (dist2 < radius2) {
        float len = sqrtf(dist2) + 1e-5f;
        float nx = dx / len;
        float ny = dy / len;

        //Gaussian-like decay
        float factor  = expf(-dist2 * inv_r2);
        float impulse = strength * factor * dt;

        vx_old += impulse * nx;
        vy_old += impulse * ny;
    }

    vp_out[asIdx(iw, jw, 0, w, d)] = vx_old;
    vp_out[asIdx(iw, jw, 1, w, d)] = vy_old;

    //Other channels are unchanged
    for (int k = 2; k < d; k++)
        vp_out[asIdx(iw, jw, k, w, d)] = vp[asIdx(iw, jw, k, w, d)];
}



__global__ void computePressure(float *vp, float *vp_out, float dt, int vx, int vy, int vz){
    float alpha = 1.0f;
    float beta  = 4.0f;

    int w = vx, h = vy, c = vz;
    float *data = (vp);
    float *data_out = (vp_out);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= w || j >= h) return;

    int iminus = (i - 1 + w) % w;
    int iplus  = (i + 1) % w;
    int jminus = (j - 1 + h) % h;
    int jplus  = (j + 1) %h;

    float pL = data[asIdx(iminus, j, 2, w, c)];
    float pR = data[asIdx(iplus,  j, 2, w, c)];
    float pT = data[asIdx(i, jminus, 2, w, c)];
    float pB = data[asIdx(i, jplus,  2, w, c)];

    float b = data[asIdx(i, j, 3, w, c)];

    data_out[asIdx(i, j, 2, w, c)] = jacobi(pL, pR, pT, pB, alpha, beta, b);
}

__global__
void vorticityConfinementKernel(float *vp, float *vp_out,
                                float eps,
                                int w, int h, int c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 2 || i >= w-2 || j < 2 || j >= h-2) return;

    int idx = j * w + i;

    //1. Compute ω = v/x - u/y 
    float dv_dx = (vp[asIdx(i+1,j,1,w,c)] - vp[asIdx(i-1,j,1,w,c)]) * 0.5f;
    float du_dy = (vp[asIdx(i,j+1,0,w,c)] - vp[asIdx(i,j-1,0,w,c)]) * 0.5f;
    float omega = dv_dx - du_dy;

    //compute neighbor vorticity values directly from the velocity field
    float omegaL = (vp[asIdx(i-1,j+1,1,w,c)] - vp[asIdx(i-1,j-1,1,w,c)]) * 0.5f
                - (vp[asIdx(i-1,j+1,0,w,c)] - vp[asIdx(i-1,j-1,0,w,c)]) * 0.5f;

    float omegaR = (vp[asIdx(i+1,j+1,1,w,c)] - vp[asIdx(i+1,j-1,1,w,c)]) * 0.5f
                - (vp[asIdx(i+1,j+1,0,w,c)] - vp[asIdx(i+1,j-1,0,w,c)]) * 0.5f;

    float omegaT = (vp[asIdx(i+1,j+1,1,w,c)] - vp[asIdx(i-1,j+1,1,w,c)]) * 0.5f
                - (vp[asIdx(i+1,j+1,0,w,c)] - vp[asIdx(i-1,j+1,0,w,c)]) * 0.5f;

    float omegaB = (vp[asIdx(i+1,j-1,1,w,c)] - vp[asIdx(i-1,j-1,1,w,c)]) * 0.5f
                - (vp[asIdx(i+1,j-1,0,w,c)] - vp[asIdx(i-1,j-1,0,w,c)]) * 0.5f;

    float oL = fabsf(omegaL);
    float oR = fabsf(omegaR);
    float oT = fabsf(omegaT);
    float oB = fabsf(omegaB);

    //2. Compute gradient of |w| 
    float Nx = (oR - oL) * 0.5f;
    float Ny = (oT - oB) * 0.5f;

    float len = sqrtf(Nx*Nx + Ny*Ny) + 1e-5f;
    Nx /= len;
    Ny /= len;

    //3. Confinement force Fvc = eps * (N × w) 
    float fx = eps * Ny * omega;
    float fy = -eps * Nx * omega;

    //Add to velocity
    vp_out[asIdx(i,j,0,w,c)] = vp[asIdx(i,j,0,w,c)] + fx;
    vp_out[asIdx(i,j,1,w,c)] = vp[asIdx(i,j,1,w,c)] + fy;
}

__global__ void subtractPressureGradient(float *vp, float *vp_out, float dt, int vx, int vy, int vz){
    int w = vx, h = vy, c = vz;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= w || j >= h) return;

    float *data_in = (vp);
    float *data_out = (vp_out);

    int iminus = (i - 1 + w) % w;
    int iplus  = (i + 1) % w;
    int jminus = (j - 1 + h) % h;
    int jplus  = (j + 1) % h;

    float pL = data_in[asIdx(iminus, j, 2, w, c)];
    float pR = data_in[asIdx(iplus, j, 2, w, c)];
    float pT = data_in[asIdx(i, jminus, 2, w, c)];
    float pB = data_in[asIdx(i, jplus, 2, w, c)];

    float gradX = (pR - pL) * dt * 0.5f;
    float gradY = (pB - pT) * dt * 0.5f;

    data_out[asIdx(i, j, 0, w, c)] = data_in[asIdx(i, j, 0, w, c)] - gradX; //x velocity
    data_out[asIdx(i, j, 1, w, c)] = data_in[asIdx(i, j, 1, w, c)] - gradY; //y velocity
}

void simulate_fluid_step(float **vp, float **tmp,
                         float dt, float viscosity,
                         int vx, int vy, int vz)
{
    dim3 block(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid((vx + block.x - 1) / block.x,
              (vy + block.y - 1) / block.y);

    int fx = vx / 2;
    int fy = vy / 2;
    float strength = 0.03f;
    int radius = 20;

    //1.ADVECT 
    advect<<<grid,block>>>(*vp, *tmp, dt, vx, vy, vz);
    std::swap(*vp, *tmp);

    //2.DIFFUSE 
    for(int iter=0; iter < NUM_JACOBI_ITERS; iter++){
        diffuse<<<grid,block>>>(*vp, *tmp, viscosity, dt, vx, vy, vz);
        if(iter < NUM_JACOBI_ITERS - 1) std::swap(*vp, *tmp);
    }
    if (NUM_JACOBI_ITERS % 2) std::swap(*vp, *tmp);

    addForces<<<grid,block>>>(*vp, *tmp,
                          fx, fy,
                          strength, radius, dt,
                          vx, vy, vz);
    std::swap(*vp, *tmp);

    //3.PROJECT 
    computeDivergence<<<grid,block>>>(*vp, *tmp, dt, vx, vy, vz);
    for(int iter=0; iter < NUM_JACOBI_ITERS; iter++){
        computePressure<<<grid,block>>>(*vp, *tmp, dt, vx, vy, vz);
        if(iter < NUM_JACOBI_ITERS - 1) std::swap(*vp, *tmp);
    }
    subtractPressureGradient<<<grid,block>>>(*tmp, *vp, dt, vx, vy, vz);

    //4.VORTICITY 
    vorticityConfinementKernel<<<grid,block>>>(*vp, *tmp, 0.3f, vx, vy, vz);
    std::swap(*vp, *tmp);

    //5.RE-PROJECT 
    computeDivergence<<<grid,block>>>(*vp, *tmp, dt, vx, vy, vz);
    for(int iter=0; iter < NUM_JACOBI_ITERS; iter++){
        computePressure<<<grid,block>>>(*vp, *tmp, dt, vx, vy, vz);
        if(iter < NUM_JACOBI_ITERS - 1) std::swap(*vp, *tmp);
    }
    subtractPressureGradient<<<grid,block>>>(*tmp, *vp, dt, vx, vy, vz);
}

void advect_color_step(float **image, float **itmp, float **vp, float dt, int ix, int iy, int iz, int vx, int vy, int vz){
    dim3 blockDim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridDim((ix + blockDim.x - 1) / blockDim.x,
                 (iy + blockDim.y - 1) / blockDim.y);
    advect_color<<<gridDim,blockDim>>>(*image, *itmp, *vp, dt, ix, iy, iz, vx, vy, vz);
    swapBuffers(image, itmp);
}