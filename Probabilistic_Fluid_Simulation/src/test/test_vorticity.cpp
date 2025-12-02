#include <iostream>
#include <cmath>
#include <cstring>
#include <algorithm>

#include "../includes/fluid.hpp"

static inline int asIdx(int i, int j, int k, int width, int channels) {
    return (j * width * channels) + (i * channels) + k;
}

vp_field make_field(int w, int h, int c) {
    vp_field f;
    f.x = w;
    f.y = h;
    f.z = c;
    f.data = (float*)malloc(sizeof(float) * w * h * c);
    memset(f.data, 0, sizeof(float) * w * h * c);
    return f;
}

// Compute scalar vorticity
float* compute_vorticity(vp_field* vp) {
    int w = vp->x, h = vp->y, c = vp->z;
    float* v = vp->data;

    float* omega = (float*)malloc(sizeof(float) * w * h);
    memset(omega, 0, sizeof(float) * w * h);

    for(int j = 1; j < h-1; j++) {
        for(int i = 1; i < w-1; i++) {

            float dv_dx = (v[asIdx(i+1,j,1,w,c)] -
                           v[asIdx(i-1,j,1,w,c)]) * 0.5f;

            float du_dy = (v[asIdx(i,j+1,0,w,c)] -
                           v[asIdx(i,j-1,0,w,c)]) * 0.5f;

            omega[j*w + i] = dv_dx - du_dy;
        }
    }
    return omega;
}

// Sum of ω² (curl energy)
float curl_energy(float* omega, int size) {
    float e = 0.f;
    for(int i=0; i<size; i++)
        e += omega[i] * omega[i];
    return e;
}

// Max abs
float max_abs(float* f, int size) {
    float m = 0.f;
    for(int i=0; i<size; i++)
        m = std::max(m, fabsf(f[i]));
    return m;
}

// Divergence
float* compute_divergence(vp_field* vp) {
    int w = vp->x, h = vp->y, c = vp->z;
    float* v = vp->data;

    float* div = (float*)malloc(sizeof(float)*w*h);
    memset(div,0,sizeof(float)*w*h);

    for(int j=1; j<h-1; j++){
        for(int i=1; i<w-1; i++){

            float dudx = (v[asIdx(i+1,j,0,w,c)] -
                          v[asIdx(i-1,j,0,w,c)]) * 0.5f;

            float dvdy = (v[asIdx(i,j+1,1,w,c)] -
                          v[asIdx(i,j-1,1,w,c)]) * 0.5f;

            div[j*w+i] = dudx + dvdy;
        }
    }
    return div;
}

void test_vorticity_confinement() {

    int W = 128, H = 128;
    float eps = 1.0f;

    vp_field vel = make_field(W, H, 4);
    vp_field tmp = make_field(W, H, 4);

    // Initialize velocity: u = y
    for (int j = 0; j < H; j++) {
    for (int i = 0; i < W; i++) {
        float dx = i - W/2.0f;
        float dy = j - H/2.0f;
        float r = sqrtf(dx*dx + dy*dy) + 1e-5f;

        vel.data[asIdx(i,j,0,W,4)] =  dy / r; // u = tangential
        vel.data[asIdx(i,j,1,W,4)] = -dx / r; // v = tangential
    }
}

    float* omega_before = compute_vorticity(&vel);
    float curl_before = curl_energy(omega_before, W*H);
    float max_before  = max_abs(omega_before, W*H);

    vorticityConfinement(&vel, &tmp, eps);
    std::swap(vel.data, tmp.data);

    float* omega_after = compute_vorticity(&vel);
    float curl_after = curl_energy(omega_after, W*H);
    float max_after  = max_abs(omega_after, W*H);

    float* div = compute_divergence(&vel);
    float max_div = max_abs(div, W*H);

    std::cout << "==== VORTICITY TEST ====\n";
    std::cout << "Max vorticity before: " << max_before << "\n";
    std::cout << "Max vorticity after : "  << max_after  << "\n";
    std::cout << "Curl energy before  : "  << curl_before << "\n";
    std::cout << "Curl energy after   : "  << curl_after  << "\n";
    std::cout << "Max divergence after: "  << max_div     << "\n";

    if (max_after > max_before &&
        curl_after > curl_before &&
        max_div > 1e-4f)
        std::cout << "STATUS: PASS\n";
    else
        std::cout << "STATUS: FAIL\n";

    free(omega_before);
    free(omega_after);
    free(div);
}

int main() {
    test_vorticity_confinement();
    return 0;
}