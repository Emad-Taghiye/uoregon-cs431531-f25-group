#include <iostream>
#include <cmath>
#include <cstring>

#include "../includes/fluid.hpp"

static inline int asIdx(int i, int j, int k, int W, int C) {
    return (j * W * C) + (i * C) + k;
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

/// Euclidean center of mass of the color intensity
void center_of_mass(vp_field* img, float& cx, float& cy) {
    double sum = 0.0, sx = 0.0, sy = 0.0;

    for (int j = 0; j < img->y; ++j) {
        for (int i = 0; i < img->x; ++i) {
            float v = img->data[asIdx(i, j, 0, img->x, img->z)];
            sum += v;
            sx += v * i;
            sy += v * j;
        }
    }

    if (sum < 1e-6) {
        cx = cy = 0;
    } else {
        cx = sx / sum;
        cy = sy / sum;
    }
}

/// TEST: A dot should move with the velocity field through simulate_fluid_step()
void test_simulate_dot() {
    int W = 128, H = 128;

    vp_field vel = make_field(W, H, 4);
    vp_field tmp = make_field(W, H, 4);

    // Image / dye field
    vp_field img  = make_field(W, H, 1);
    vp_field itmp = make_field(W, H, 1);

    float dt = 0.1f;
    float viscosity = 0.0f;

    // --------------------------------------------------------------
    // 1) Create a constant velocity field: move RIGHT at 1 pixel / time-unit
    // --------------------------------------------------------------
    for (int j = 0; j < H; ++j) {
        for (int i = 0; i < W; ++i) {
            vel.data[asIdx(i, j, 0, W, 4)] = 1.0f;  // FIXED — real velocity
            vel.data[asIdx(i, j, 1, W, 4)] = 0.0f;
        }
    }

    // --------------------------------------------------------------
    // 2) Place a dot of dye at (32, 64)
    // --------------------------------------------------------------
    int px = 32, py = 64;
    img.data[asIdx(px, py, 0, W, 1)] = 1.0f;

    float cx0, cy0;
    center_of_mass(&img, cx0, cy0);

    std::cout << "Initial COM = (" << cx0 << ", " << cy0 << ")\n";

    // --------------------------------------------------------------
    // 3) Run advection for 20 steps
    // --------------------------------------------------------------
    int STEPS = 20;
    for (int s = 0; s < STEPS; s++) {
        advect(&vel, &tmp, dt);
        std::swap(vel.data, tmp.data);

        advect_color_step(&img, &itmp, &vel, dt);
    }

    // --------------------------------------------------------------
    // 4) Final center of mass
    // --------------------------------------------------------------
    float cx1, cy1;
    center_of_mass(&img, cx1, cy1);

    std::cout << "Final COM   = (" << cx1 << ", " << cy1 << ")\n";

    // Expected displacement = dt * steps * speed = 0.1 * 20 * 1 = 2 pixels
    float dx = cx1 - cx0;
    float dy = cy1 - cy0;

    std::cout << "Displacement = (" << dx << ", " << dy << ")\n";

    bool ok = (dx > 1.0f && dx < 3.5f) && (fabs(dy) < 1.0f);

    if (ok)
        std::cout << "STATUS: PASS (dot advected correctly)\n";
    else
        std::cout << "STATUS: FAIL (dot motion incorrect)\n";
}

int main() {
    test_simulate_dot();
    return 0;
}