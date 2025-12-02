/*
 * 
 */

// System Includes
#include <iostream>
#include <math.h>
#include <cstring>


// Local Includes
#include "../includes/fluid.hpp"

namespace {
    //int NUM_CHANNELS = 4;
    inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : (v > hi ? hi : v);
    }

    inline int asIdx(int i, int j, int k, int width, int channels) {
        return (j * width * channels) + (i * channels) + k;
    }

    inline float jacobi(float xl, float xr, float xt, float xb, float alpha, float beta, float b){
        return (xl+xr+xt+xb+alpha*b)/beta;
    }
}

void advect(vp_field *vp, vp_field *vp_out, float dt){
    // Perform advection
    int width = vp->x, height = vp->y, depth = vp->z;
    float *field = vp->data;
    float *new_field = vp_out->data;

    // Store floating point constants
    float fwidth = (float)width;
    float fheight = (float)height;

    for (int j = 0; j < height; j++) {
        for (int i = 0; i < width; i++) { // Iterate through the inner part in the grid
            int x_idx = asIdx(i, j, 0, width, depth); // Cell index for x
            int y_idx = asIdx(i, j, 1, width, depth); // Cell index for y

            // clamp velocity for safety
            float vx = field[x_idx];
            float vy = field[y_idx];

            float x_prev = i - dt * vx;
            float y_prev = j - dt * vy;


            // Clamp mode
            //x_prev = std::max(0.5f, std::min<float>(fwidth - 1.5, x_prev)); // Get the center of cooridinates and prevent out-of-bounds errors
            //y_prev = std::max(0.5f, std::min<float>(fheight - 1.5, y_prev));

            // Wrapping mode
            float xrem = fmod(fmod(x_prev, fwidth) + fwidth, fwidth);
            float yrem = fmod(fmod(y_prev, fheight) + fheight, fheight);
            x_prev = xrem;
            y_prev = yrem;
            //x_prev = (x_prev >= 0) ? xrem : xrem + fwidth;
            //y_prev = (y_prev >= 0) ? yrem : yrem + fheight;

            int i0 = int(x_prev), j0 = int(y_prev);
            //int i1 = i0 + 1, j1 = j0 + 1; // Find the integer grid coordinates surrounding (x, y) (Clamp mode)
            int i1 = (i0 + 1) % width, j1 = (j0 + 1) % height; // Find the integer grid coordinates surrounding (x, y) (Wrapping mode)
            float sx = x_prev - (float)i0, sy = y_prev - (float)j0; // Represent the fractional distances from (i0, j0)

            // Bilinear Interpolation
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

void advect_color(vp_field *image, vp_field *itmp, vp_field *vp, float dt)
{
    int W = image->x;
    int H = image->y;
    int C = image->z;

    int VW = vp->x;
    int VH = vp->y;
    int VD = vp->z;

    for (int j = 0; j < H; j++)
    {
        for (int i = 0; i < W; i++)
        {
            //Sample velocity field (bilinear)
            float x_v = (float)i * (float)VW / (float)W;
            float y_v = (float)j * (float)VH / (float)H;

            int x0 = (int)x_v;
            int y0 = (int)y_v;
            int x1 = (x0 + 1) % VW;
            int y1 = (y0 + 1) % VH;

            float tx = x_v - x0;
            float ty = y_v - y0;

            float vx =
                (1-tx)*(1-ty)*vp->data[asIdx(x0,y0,0,VW,VD)] +
                tx    *(1-ty)*vp->data[asIdx(x1,y0,0,VW,VD)] +
                (1-tx)*ty    *vp->data[asIdx(x0,y1,0,VW,VD)] +
                tx    *ty    *vp->data[asIdx(x1,y1,0,VW,VD)];

            float vy =
                (1-tx)*(1-ty)*vp->data[asIdx(x0,y0,1,VW,VD)] +
                tx    *(1-ty)*vp->data[asIdx(x1,y0,1,VW,VD)] +
                (1-tx)*ty    *vp->data[asIdx(x0,y1,1,VW,VD)] +
                tx    *ty    *vp->data[asIdx(x1,y1,1,VW,VD)];

            //  2. Convert velocity to image pixel scale 
           float x_prev = i - dt * vx;
           float y_prev = j - dt * vy;

            x_prev = fmod(fmod(x_prev, W) + W, W);
            y_prev = fmod(fmod(y_prev, H) + H, H);

            int px0 = (int)x_prev;
            int py0 = (int)y_prev;
            int px1 = (px0 + 1) % W;
            int py1 = (py0 + 1) % H;

            float sx = x_prev - px0;
            float sy = y_prev - py0;

            //  4. Bilinear sample color 
            for (int k = 0; k < C; k++)
            {
                itmp->data[asIdx(i,j,k,W,C)] =
                    (1-sx)*(1-sy)*image->data[asIdx(px0,py0,k,W,C)] +
                    sx    *(1-sy)*image->data[asIdx(px1,py0,k,W,C)] +
                    (1-sx)*sy    *image->data[asIdx(px0,py1,k,W,C)] +
                    sx    *sy    *image->data[asIdx(px1,py1,k,W,C)];
            }
        }
    }
}
void diffuse(vp_field *vp, vp_field *vp_out, float viscosity, float dt){
    float alpha = viscosity * dt;
    float beta = 1.0 + 4.0 * alpha;

    int w = vp->x, h = vp->y, c = vp->z;
    float *data = vp->data, *data_out = vp_out->data;
    
    // Jacobian iteration on outside to update all spatial dependencies
    for (int iter = 0; iter < NUM_JACOBI_ITERS; iter++)
    {
        // Iterate over 2D grid
        for (int j = 0; j < h; j++)
        {
            for (int i = 0; i < w; i++)
            {
                // Calculate wrapped indices
                int iminus = ((i-1) % w + w) % w;
                int iplus = (i+1) % w;
                int jminus = ((j-1) % h + h) % h;
                int jplus = (j+1) % h;

                // For x and y components of velocity (channels 0 and 1)
                for (int k = 0; k < 2; k++)
                {
                    // Get top, bottom, left, right elements
                    float left = data[asIdx(iminus, j, k, w, c)];
                    float right = data[asIdx(iplus, j, k, w, c)];
                    float top = data[asIdx(i, jminus, k, w, c)];
                    float bottom = data[asIdx(i, jplus, k, w, c)];
                    float u_n = data[asIdx(i, j, k, w, c)];

                    // Solve Laplacian
                    data_out[asIdx(i, j, k, w, c)] = jacobi(
                        alpha * left,
                        alpha * right,
                        alpha * top,
                        alpha * bottom,
                        1.0f,
                        beta,
                        u_n);
                }
            }
        }

        // Swap buffers
        if (iter != (NUM_JACOBI_ITERS - 1)){  // Needed to prevent last iteration swap
            float *tp = vp_out->data;
            vp_out->data = vp->data;
            vp->data = tp;
            data = vp->data;
            data_out = vp_out->data;
        }
    }
}

// void addForces(vp_field *vp, float *forces){
//     // TODO: Perform force addition
//     int w = vp->x, h = vp->y, c = vp->z;
//     for (int x=0; x<w; x++){
//         for (int y=0; y<h; y++){
//             for (int z=0; z<c; z++){
                
//             }
//         }
//     }
// }

void computePressure(vp_field *vp, vp_field *vp_out, float dt){
    // Perform pressure computation
    int w = vp->x, h = vp->y, d = vp->z;
    float *data_in = vp->data;
    
    float alpha = 1.0f;  // Adjusted due to gamma sign
    float beta = 4.0f;
    
    // Compute divergence and store it into channel 3 (D), but DO NOT touch vp->data
    for (int j = 0; j < h; j++){
        for (int i = 0; i < w; i++) {

            int iminus = ((i-1) % w + w) % w;
            int iplus  = (i+1) % w;
            int jminus = ((j-1) % h + h) % h;
            int jplus  = (j+1) % h;

            float uL = data_in[asIdx(iminus, j, 0, w, d)];
            float uR = data_in[asIdx(iplus,  j, 0, w, d)];
            float vB = data_in[asIdx(i, jminus, 1, w, d)];
            float vT = data_in[asIdx(i, jplus,  1, w, d)];

            float div = 0.5f * ((uR - uL) + (vT - vB));

            // Write divergence ONLY to vp_out (pressure RHS)
            vp_out->data[asIdx(i, j, 3, w, d)] = -div;
        }
    }
    
    for (int iter = 0; iter < NUM_JACOBI_ITERS; iter++) {
        for (int j = 0; j < h; j++) {
            for (int i = 0; i < w; i++) {
                // Calculate wrapped indices
                int iminus = ((i-1) % w + w) % w;
                int iplus = (i+1) % w;
                int jminus = ((j-1) % h + h) % h;
                int jplus = (j+1) % h;
            
                // Pressure Values
                float pL = data_in[asIdx(iminus, j, 2, w, d)];
                float pR = data_in[asIdx(iplus, j, 2, w, d)];
                float pT = data_in[asIdx(i, jminus, 2, w, d)];
                float pB = data_in[asIdx(i, jplus, 2, w, d)];
                float b = data_in[asIdx(i, j, 3, w, d)];

                vp_out->data[asIdx(i, j, 2, w, d)] = jacobi(pL, pR, pT, pB, alpha, beta, b);
            }
        }

        // Swap buffers
        if (iter != (NUM_JACOBI_ITERS - 1)){ // Needed to prevent last iteration swap
            float* tp = vp_out->data;
            vp_out->data = vp->data;
            vp->data = tp;
            data_in = vp->data;
        }
    }
}


void subtractPressureGradient(vp_field *vp, vp_field *vp_out, float dt) {
    int w = vp->x, h = vp->y, d = vp->z;
    float *data_in = vp->data;

    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++) {

            int iminus = ((i-1) % w + w) % w;
            int iplus  = (i+1) % w;
            int jminus = ((j-1) % h + h) % h;
            int jplus  = (j+1) % h;

            float pL = data_in[asIdx(iminus, j, 2, w, d)];
            float pR = data_in[asIdx(iplus,  j, 2, w, d)];
            float pT = data_in[asIdx(i, jminus, 2, w, d)];
            float pB = data_in[asIdx(i, jplus,  2, w, d)];

            // Correct gradient — NO dt multiplier
            float gradX = 0.5f * (pR - pL);
            float gradY = 0.5f * (pB - pT);

            vp_out->data[asIdx(i, j, 0, w, d)] =
                data_in[asIdx(i, j, 0, w, d)] - gradX;

            vp_out->data[asIdx(i, j, 1, w, d)] =
                data_in[asIdx(i, j, 1, w, d)] - gradY;
        }
    }
}


void addForces(vp_field *vp, vp_field *vp_out, int fx, int fy, float strength, int radius, float dt) {
    int w = vp->x, h = vp->y, d = vp->z;
    float *data_in = vp->data;
    float *data_out = vp_out->data;

    // Clamp center to domain
    fx = ((fx % w) + w) % w;
    fy = ((fy % h) + h) % h;

    if (radius <= 0) return;
    float radius2 = radius * radius;
    float inv_r2 = 1.0f / (radius2);

    for (int j = fy - radius; j <= fy + radius; j++) {
        for (int i = fx - radius; i <= fx + radius; i++) {
            int iw = ((i % w) + w) % w;
            int jw = ((j % h) + h) % h;

            float dx = (float)(i - fx);
            float dy = (float)(j - fy);
            float dist2 = dx * dx + dy * dy;

            if (dist2 < radius2) {
                float len = sqrtf(dist2) + 1e-5f;
                float nx = dx / len;
                float ny = dy / len;

                // Gaussian-like falloff for smoother local effect
                float factor = expf(-dist2 * inv_r2);

                // Scale by dt for consistent force integration
                float impulse = strength * factor * dt;

                data_out[asIdx(iw, jw, 0, w, d)] += impulse * nx;
                data_out[asIdx(iw, jw, 1, w, d)] += impulse * ny;
            }
        }
    }
}
void vorticityConfinement(vp_field* vp, vp_field* out, float eps) {
    int w = vp->x;
    int h = vp->y;
    int c = vp->z;       // should be 4: u, v, p, div

    float* v_in  = vp->data;
    float* v_out = out->data;

    // Start from the current velocity field
    memcpy(v_out, v_in, sizeof(float) * w * h * c);

    // Temporary vorticity scalar field
    float* omega = (float*)malloc(w * h * sizeof(float));

    // 1) Compute scalar vorticity ω = ∂v/∂x - ∂u/∂y
    for (int j = 1; j < h - 1; ++j) {
        for (int i = 1; i < w - 1; ++i) {
            // v = channel 1, u = channel 0
            float dv_dx = (v_in[asIdx(i+1, j, 1, w, c)] -
                           v_in[asIdx(i-1, j, 1, w, c)]) * 0.5f;
            float du_dy = (v_in[asIdx(i, j+1, 0, w, c)] -
                           v_in[asIdx(i, j-1, 0, w, c)]) * 0.5f;

            omega[j * w + i] = dv_dx - du_dy;
        }
    }

    // 2) Compute gradient of |ω| and apply confinement force
    for (int j = 2; j < h - 2; ++j) {
        for (int i = 2; i < w - 2; ++i) {
            float oL = fabsf(omega[j * w + (i-1)]);
            float oR = fabsf(omega[j * w + (i+1)]);
            float oT = fabsf(omega[(j+1) * w + i]);
            float oB = fabsf(omega[(j-1) * w + i]);

            // gradient of |omega|
            float Nx = (oR - oL) * 0.5f;
            float Ny = (oT - oB) * 0.5f;

            float len = sqrtf(Nx * Nx + Ny * Ny) + 1e-5f;
            Nx /= len;
            Ny /= len;

            float wc = omega[j * w + i];

            // F_vc = eps * (N x ω) = eps * (Ny*ω, -Nx*ω)
            float fx = eps * Ny * wc;
            float fy = -eps * Nx * wc;

            // Add to velocity (channels 0 and 1)
            v_out[asIdx(i, j, 0, w, c)] += fx;
            v_out[asIdx(i, j, 1, w, c)] += fy;
        }
    }

    free(omega);
}


void simulate_fluid_step(vp_field *vp, vp_field *tmp, float dt, float viscosity){
    int w = vp->x, h = vp->y, c = vp->z;
    size_t bytes = w * h * c * sizeof(float);

    // Force parameters
    int fx = w / 2;
    int fy = h / 2;
    float strength = 0.03f;
    int radius = 20;

    //1. ADVECT
    advect(vp, tmp, dt);
    std::swap(vp->data, tmp->data);

    //2. DIFFUSE
    diffuse(vp, tmp, viscosity, dt);
    std::swap(vp->data, tmp->data);

    //  3. APPLY FORCE (same place as OLD version) 
    memcpy(tmp->data, vp->data, bytes);
    addForces(vp, tmp, fx, fy, strength, radius, dt);
    std::swap(vp->data, tmp->data);

    //  4. PROJECT 
    computePressure(vp, tmp, dt);
    std::swap(vp->data, tmp->data);

    subtractPressureGradient(vp, tmp, dt);
    std::swap(vp->data, tmp->data);

    //  5. VORTICITY 
    vorticityConfinement(vp, tmp, 0.3f);
    std::swap(vp->data, tmp->data);

    //  6. RE-PROJECT 
    computePressure(vp, tmp, dt);
    std::swap(vp->data, tmp->data);
    subtractPressureGradient(vp, tmp, dt);
    std::swap(vp->data, tmp->data);
}


void advect_color_step(vp_field *image, vp_field *itmp, vp_field *vp, float dt){
    // Run advection on the color data
    advect_color(image, itmp, vp, dt);

    // Correct swap of buffers
    float* tmp = image->data;
    image->data = itmp->data;
    itmp->data = tmp;
}