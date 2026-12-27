/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#include <math.h>

#include "common.h"
#include "colorspace.h"
#include <libplacebo/cb1_processing.h>

#include <libplacebo/tone_mapping.h>

#define fclampf(x, lo, hi) fminf(fmaxf(x, lo), hi)
static void fix_constants(struct pl_tone_map_constants *c)
{
    const float eps = 1e-6f;
    c->knee_adaptation   = fclampf(c->knee_adaptation, 0.0f, 1.0f);
    c->knee_minimum      = fclampf(c->knee_minimum, eps, 0.5f - eps);
    c->knee_maximum      = fclampf(c->knee_maximum, 0.5f + eps, 1.0f - eps);
    c->knee_default      = fclampf(c->knee_default, c->knee_minimum, c->knee_maximum);
    c->knee_offset       = fclampf(c->knee_offset, 0.5f, 2.0f);
    c->slope_tuning      = fclampf(c->slope_tuning, 0.0f, 10.0f);
    c->slope_offset      = fclampf(c->slope_offset, 0.0f, 1.0f);
    c->spline_contrast   = fclampf(c->spline_contrast, 0.0f, 1.5f);
    c->reinhard_contrast = fclampf(c->reinhard_contrast, eps, 1.0f - eps);
    c->linear_knee       = fclampf(c->linear_knee, eps, 1.0f - eps);
    c->exposure          = fclampf(c->exposure, eps, 10.0f);
}

static inline bool constants_equal(const struct pl_tone_map_constants *a,
                                   const struct pl_tone_map_constants *b)
{
    pl_static_assert(sizeof(*a) % sizeof(float) == 0);
    return !memcmp(a, b, sizeof(*a));
}

bool pl_tone_map_params_equal(const struct pl_tone_map_params *a,
                              const struct pl_tone_map_params *b)
{
    return a->function == b->function &&
           a->param == b->param &&
           a->input_scaling == b->input_scaling &&
           a->output_scaling == b->output_scaling &&
           a->lut_size == b->lut_size &&
           a->input_min == b->input_min &&
           a->input_max == b->input_max &&
           a->input_avg == b->input_avg &&
           a->input_avg_present == b->input_avg_present &&
           a->cb1_cm4_pivot == b->cb1_cm4_pivot &&
           a->output_min == b->output_min &&
           a->output_max == b->output_max &&
           constants_equal(&a->constants, &b->constants) &&
           pl_hdr_metadata_equal(&a->hdr, &b->hdr);
}

bool pl_tone_map_params_noop(const struct pl_tone_map_params *p)
{
    float in_min = pl_hdr_rescale(p->input_scaling, PL_HDR_NITS, p->input_min);
    float in_max = pl_hdr_rescale(p->input_scaling, PL_HDR_NITS, p->input_max);
    float out_min = pl_hdr_rescale(p->output_scaling, PL_HDR_NITS, p->output_min);
    float out_max = pl_hdr_rescale(p->output_scaling, PL_HDR_NITS, p->output_max);
    bool can_inverse = p->function->map_inverse;

    return fabs(in_min - out_min) < 1e-4 && // no BPC
           in_max < out_max + 1e-2 && // no range reduction
           (out_max < in_max + 1e-2 || !can_inverse); // no inverse tone-mapping
}

void pl_tone_map_params_infer(struct pl_tone_map_params *par)
{
    if (!par->function)
        par->function = &pl_tone_map_clip;

    if (par->param) {
        // Backwards compatibility for older API
        if (par->function == &pl_tone_map_st2094_40 || par->function == &pl_tone_map_st2094_10)
            par->constants.knee_adaptation = par->param;
        if (par->function == &pl_tone_map_bt2390)
            par->constants.knee_offset = par->param;
        if (par->function == &pl_tone_map_spline)
            par->constants.spline_contrast = par->param;
        if (par->function == &pl_tone_map_reinhard)
            par->constants.reinhard_contrast = par->param;
        if (par->function == &pl_tone_map_mobius || par->function == &pl_tone_map_gamma)
            par->constants.linear_knee = par->param;
        if (par->function == &pl_tone_map_linear || par->function == &pl_tone_map_linear_light)
            par->constants.exposure = par->param;
    }

    fix_constants(&par->constants);

    // Constrain the input peak to be no less than 100 nits
    float sdr = pl_hdr_rescale(par->output_scaling, par->input_scaling, par->output_max);
    sdr = fminf(sdr, pl_hdr_rescale(PL_HDR_NITS, par->input_scaling, 100));
    par->input_max = fmaxf(par->input_max, sdr);

    // Constrain the output peak if function does not support inverse mapping
    if (!par->function->map_inverse) {
        float scaled_input_max = pl_hdr_rescale(par->input_scaling, par->output_scaling, par->input_max);
        par->output_max = fminf(par->output_max, scaled_input_max);
    }
}

static const struct pl_tone_map_function cm4_st2094_10;

// Infer params and rescale to function scaling
static struct pl_tone_map_params fix_params(const struct pl_tone_map_params *params)
{
    struct pl_tone_map_params fixed = *params;
    pl_tone_map_params_infer(&fixed);

    // Keep authored scene statistics on their native PQ grid. The CM4
    // evaluator performs the linear-light rational in double precision.
    if (fixed.cb1_cm4_pivot && fixed.input_avg_present &&
        fixed.function == &pl_tone_map_st2094_10 &&
        fixed.input_scaling == PL_HDR_PQ && fixed.output_scaling == PL_HDR_PQ &&
        fixed.input_min == fixed.output_min && fixed.input_max > fixed.output_max &&
        fixed.output_max > fixed.output_min)
        fixed.function = &cm4_st2094_10;

    const struct pl_tone_map_function *fun = fixed.function;
    fixed.input_scaling = fun->scaling;
    fixed.output_scaling = fun->scaling;
    fixed.input_min  = pl_hdr_rescale(params->input_scaling,  fun->scaling, fixed.input_min);
    fixed.input_max  = pl_hdr_rescale(params->input_scaling,  fun->scaling, fixed.input_max);
    fixed.input_avg  = pl_hdr_rescale(params->input_scaling,  fun->scaling, fixed.input_avg);
    fixed.output_min = pl_hdr_rescale(params->output_scaling, fun->scaling, fixed.output_min);
    fixed.output_max = pl_hdr_rescale(params->output_scaling, fun->scaling, fixed.output_max);

    return fixed;
}

#define FOREACH_LUT(lut, V)                                                     \
    for (float *_iter = lut, *_end = lut + params->lut_size, V;                 \
         _iter < _end && ( V = *_iter, 1 ); *_iter++ = V)

static void map_lut(float *lut, const struct pl_tone_map_params *params)
{
    if (params->output_max > params->input_max + 1e-4) {
        // Inverse tone-mapping
        pl_assert(params->function->map_inverse);
        params->function->map_inverse(lut, params);
    } else {
        // Forward tone-mapping
        params->function->map(lut, params);
    }
}

void pl_tone_map_generate(float *out, const struct pl_tone_map_params *params)
{
    struct pl_tone_map_params fixed = fix_params(params);

    // Generate input values evenly spaced in `params->input_scaling`
    for (size_t i = 0; i < params->lut_size; i++) {
        float x = (float) i / (params->lut_size - 1);
        x = PL_MIX(params->input_min, params->input_max, x);
        out[i] = pl_hdr_rescale(params->input_scaling, fixed.function->scaling, x);
    }

    map_lut(out, &fixed);

    // Sanitize outputs and adapt back to `params->scaling`
    for (size_t i = 0; i < params->lut_size; i++) {
        float x = PL_CLAMP(out[i], fixed.output_min, fixed.output_max);
        out[i] = pl_hdr_rescale(fixed.function->scaling, params->output_scaling, x);
    }
}

float pl_tone_map_sample(float x, const struct pl_tone_map_params *params)
{
    struct pl_tone_map_params fixed = fix_params(params);
    fixed.lut_size = 1;

    x = PL_CLAMP(x, params->input_min, params->input_max);
    x = pl_hdr_rescale(params->input_scaling, fixed.function->scaling, x);
    map_lut(&x, &fixed);
    x = PL_CLAMP(x, fixed.output_min, fixed.output_max);
    x = pl_hdr_rescale(fixed.function->scaling, params->output_scaling, x);
    return x;
}

float pl_cb1_mastered_mapping_sample(struct pl_cb1_hdr_mapping m, float nits, float black)
{
    if (m.source_peak <= m.target_peak)
        return fminf(m.target_peak, fmaxf(black, nits));
    const struct pl_tone_map_params params = {
        .function = m.mode == PL_CB1_BASE_BT2446A ? &pl_tone_map_bt2446a :
                    m.mode == PL_CB1_BASE_SDR_REFERENCE ? &pl_tone_map_spline : &pl_tone_map_st2094_10,
        .constants = {PL_TONE_MAP_CONSTANTS},
        .input_scaling = PL_HDR_PQ,
        .output_scaling = PL_HDR_PQ,
        .input_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, m.source_peak),
        .output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, black),
        .output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, m.target_peak),
    };
    const float pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, nits);
    const float mapped = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pl_tone_map_sample(pq, &params));
    return fminf(m.target_peak, fmaxf(black, mapped));
}

float pl_cb1_st2094_10_sample(struct pl_cb1_hdr_mapping m, float nits, float black)
{
    m.mode = PL_CB1_BASE_ST2094_10;
    return pl_cb1_mastered_mapping_sample(m, nits, black);
}

// Rescale from input-absolute to input-relative
static inline float rescale_in(float x, const struct pl_tone_map_params *params)
{
    return (x - params->input_min) / (params->input_max - params->input_min);
}

// Rescale from input-absolute to output-relative
static inline float rescale(float x, const struct pl_tone_map_params *params)
{
    return (x - params->input_min) / (params->output_max - params->output_min);
}

// Rescale from output-relative to output-absolute
static inline float rescale_out(float x, const struct pl_tone_map_params *params)
{
    return x * (params->output_max - params->output_min) + params->output_min;
}

static inline float bt1886_eotf(float x, float min, float max)
{
    const float lb = powf(min, 1/2.4f);
    const float lw = powf(max, 1/2.4f);
    return powf((lw - lb) * x + lb, 2.4f);
}

static inline float bt1886_oetf(float x, float min, float max)
{
    const float lb = powf(min, 1/2.4f);
    const float lw = powf(max, 1/2.4f);
    return (powf(x, 1/2.4f) - lb) / (lw - lb);
}

static void noop(float *lut, const struct pl_tone_map_params *params)
{
    return;
}

const struct pl_tone_map_function pl_tone_map_clip = {
    .name = "clip",
    .description = "No tone mapping (clip)",
    .map = noop,
    .map_inverse = noop,
};

// Helper function to pick a knee point (for suitable methods) based on the
// HDR10+ brightness metadata and scene brightness average matching.
//
// Inspired by SMPTE ST2094-10, with some modifications
static void st2094_pick_knee(float *out_src_knee, float *out_dst_knee,
                             const struct pl_tone_map_params *params)
{
    const float src_min = pl_hdr_rescale(params->input_scaling,  PL_HDR_PQ, params->input_min);
    const float src_max = pl_hdr_rescale(params->input_scaling,  PL_HDR_PQ, params->input_max);
    const float src_avg = pl_hdr_rescale(params->input_scaling,  PL_HDR_PQ, params->input_avg);
    const float dst_min = pl_hdr_rescale(params->output_scaling, PL_HDR_PQ, params->output_min);
    const float dst_max = pl_hdr_rescale(params->output_scaling, PL_HDR_PQ, params->output_max);

    const float min_knee = params->constants.knee_minimum;
    const float max_knee = params->constants.knee_maximum;
    const float def_knee = params->constants.knee_default;
    const float src_knee_min = PL_MIX(src_min, src_max, min_knee);
    const float src_knee_max = PL_MIX(src_min, src_max, max_knee);
    const float dst_knee_min = PL_MIX(dst_min, dst_max, min_knee);
    const float dst_knee_max = PL_MIX(dst_min, dst_max, max_knee);

    // Choose source knee based on source scene brightness
    float src_knee = params->input_avg_present || src_avg
                   ? src_avg : PL_MIX(src_min, src_max, def_knee);
    src_knee = fclampf(src_knee, src_knee_min, src_knee_max);

    // Choose target adaptation point based on linearly re-scaling source knee
    float target = (src_knee - src_min) / (src_max - src_min);
    float adapted = PL_MIX(dst_min, dst_max, target);

    // Choose the destnation knee by picking the perceptual adaptation point
    // between the source knee and the desired target. This moves the knee
    // point, on the vertical axis, closer to the 1:1 (neutral) line.
    //
    // Adjust the adaptation strength towards 1 based on how close the knee
    // point is to its extreme values (min/max knee)
    float tuning = 1.0f - pl_smoothstep(max_knee, def_knee, target) *
                          pl_smoothstep(min_knee, def_knee, target);
    float adaptation = PL_MIX(params->constants.knee_adaptation, 1.0f, tuning);

    // Brightness matching is only meaningful where the source knee is
    // displayable: below the output floor the anchor is unreachable, and
    // mixing towards it drags the knee into the black-point region,
    // crushing the shadows. Fade to pure relative adaptation there.
    adaptation = PL_MIX(1.0f, adaptation,
                        pl_smoothstep(dst_min, dst_knee_min, src_knee));

    float dst_knee = PL_MIX(src_knee, adapted, adaptation);
    dst_knee = fclampf(dst_knee, dst_knee_min, dst_knee_max);

    *out_src_knee = pl_hdr_rescale(PL_HDR_PQ, params->input_scaling, src_knee);
    *out_dst_knee = pl_hdr_rescale(PL_HDR_PQ, params->output_scaling, dst_knee);
}

// Pascal's triangle
static const uint16_t binom[17][17] = {
    {1},
    {1,1},
    {1,2,1},
    {1,3,3,1},
    {1,4,6,4,1},
    {1,5,10,10,5,1},
    {1,6,15,20,15,6,1},
    {1,7,21,35,35,21,7,1},
    {1,8,28,56,70,56,28,8,1},
    {1,9,36,84,126,126,84,36,9,1},
    {1,10,45,120,210,252,210,120,45,10,1},
    {1,11,55,165,330,462,462,330,165,55,11,1},
    {1,12,66,220,495,792,924,792,495,220,66,12,1},
    {1,13,78,286,715,1287,1716,1716,1287,715,286,78,13,1},
    {1,14,91,364,1001,2002,3003,3432,3003,2002,1001,364,91,14,1},
    {1,15,105,455,1365,3003,5005,6435,6435,5005,3003,1365,455,105,15,1},
    {1,16,120,560,1820,4368,8008,11440,12870,11440,8008,4368,1820,560,120,16,1},
};

static inline float st2094_intercept(uint8_t N, float Kx, float Ky)
{
    if (Kx <= 0 || Ky >= 1)
        return 1.0f / N;

    const float slope = Ky / Kx * (1 - Kx) / (1 - Ky);
    return fminf(slope / N, 1.0f);
}

static void st2094_40(float *lut, const struct pl_tone_map_params *params)
{
    const float D = params->output_max;

    // Allocate space for the adjusted bezier control points, plus endpoints
    float P[17], Kx, Ky, T;
    uint8_t N;

    if (params->hdr.ootf.num_anchors) {

        // Use bezier curve from metadata
        Kx = PL_CLAMP(params->hdr.ootf.knee_x, 0, 1);
        Ky = PL_CLAMP(params->hdr.ootf.knee_y, 0, 1);
        T = PL_CLAMP(params->hdr.ootf.target_luma, params->input_min, params->input_max);
        N = params->hdr.ootf.num_anchors + 1;
        pl_assert(N < PL_ARRAY_SIZE(P));
        memcpy(P + 1, params->hdr.ootf.anchors, (N - 1) * sizeof(*P));
        P[0] = 0.0f;
        P[N] = 1.0f;

    } else {

        // Missing metadata, default to simple brightness matching
        float src_knee, dst_knee;
        st2094_pick_knee(&src_knee, &dst_knee, params);
        Kx = src_knee / params->input_max;
        Ky = dst_knee / params->output_max;

        // Solve spline to match slope at knee intercept
        const float slope = Ky / Kx * (1 - Kx) / (1 - Ky);
        N = PL_CLAMP((int) ceilf(slope), 2, PL_ARRAY_SIZE(P) - 1);
        P[0] = 0.0f;
        P[1] = st2094_intercept(N, Kx, Ky);
        for (int i = 2; i <= N; i++)
            P[i] = 1.0f;
        T = D;

    }

    if (D < T) {

        // Output display darker than OOTF target, make brighter
        const float Dmin = 0.0f, u = fmaxf(0.0f, (D - Dmin) / (T - Dmin));

        // Scale down the knee point to make more room for the OOTF
        Kx *= u;
        Ky *= u;

        // Make the slope of the knee more closely approximate a clip(),
        // constrained to avoid exploding P[1]
        const float beta = N * Kx / (1 - Kx);
        const float Kxy = fminf(Kx * params->input_max / D, beta / (beta + 1));
        Ky = PL_MIX(Kxy, Ky, u);

        for (int p = 2; p <= N; p++)
            P[p] = PL_MIX(1.0f, P[p], u);

        // Make the OOTF intercept linear as D -> Dmin
        P[1] = PL_MIX(st2094_intercept(N, Kx, Ky), P[1], u);

    } else if (D > T) {

        // Output display brighter than OOTF target, make more linear
        pl_assert(params->input_max > T);
        const float w = powf(1 - (D - T) / (params->input_max - T), 1.4f);

        // Constrain the slope of the input knee to prevent it from
        // exploding and making the picture way too bright
        Ky *= T / D;

        // Make the slope of the knee more linear by solving for f(Kx) = Kx
        float Kxy = Kx * D / params->input_max;
        Ky = PL_MIX(Kxy, Ky, w);

        for (int p = 2; p < N; p++) {
            float anchor_lin = (float) p / N;
            P[p] = PL_MIX(anchor_lin, P[p], w);
        }

        // Make the OOTF intercept linear as D -> input_max
        P[1] = PL_MIX(st2094_intercept(N, Kx, Ky), P[1], w);

    }

    pl_assert(Kx >= 0 && Kx <= 1);
    pl_assert(Ky >= 0 && Ky <= 1);

    FOREACH_LUT(lut, x) {
        x = bt1886_oetf(x, params->input_min, params->input_max);
        x = bt1886_eotf(x, 0.0f, 1.0f);

        if (x <= Kx && Kx) {
            // Linear section
            x *= Ky / Kx;
        } else {
            // Bezier section
            const float t = (x - Kx) / (1 - Kx);

            x = 0; // Bn
            for (uint8_t p = 0; p <= N; p++)
                x += binom[N][p] * powf(t, p) * powf(1 - t, N - p) * P[p];

            x = Ky + (1 - Ky) * x;
        }

        x = bt1886_oetf(x, 0.0f, 1.0f);
        x = bt1886_eotf(x, params->output_min, params->output_max);
    }
}

const struct pl_tone_map_function pl_tone_map_st2094_40 = {
    .name = "st2094-40",
    .description = "SMPTE ST 2094-40 Annex B",
    .param_desc = "Knee point target",
    .param_min = 0.00f,
    .param_def = 0.70f,
    .param_max = 1.00f,
    .scaling = PL_HDR_NITS,
    .map = st2094_40,
};

// Single-precision PQ round trips can reverse adjacent mean codes. These
// conversions only run when evaluating the CM4 curve, never per GPU pixel.
static double cm4_linear(double pq)
{
    const double v = pow(pq, 1.0 / PQ_M2);
    return pow(fmax(0, v - PQ_C1) / (PQ_C2 - PQ_C3 * v), 1.0 / PQ_M1);
}

static double cm4_pq(double linear)
{
    const double v = pow(linear, PQ_M1);
    return pow((PQ_C1 + PQ_C2 * v) / (1 + PQ_C3 * v), PQ_M2);
}

// For equal black levels the three-point ST 2094-10 rational reduces to
// v = a*u / (1 + (a-1)*u) in normalized linear light. A knee (x,y)
// determines a by the ratio of its output and input odds.
static double cm4_log_slope(const struct pl_tone_map_params *p, double black,
                            double src, double dst, float position)
{
    struct pl_tone_map_params ref = *p;
    ref.input_avg = PL_MIX(p->input_min, p->input_max, position);
    float kx, ky;
    st2094_pick_knee(&kx, &ky, &ref);
    const double x = cm4_linear(kx), y = cm4_linear(ky);
    if (!(x > black && x < src && y > black && y < dst))
        return NAN;
    return log((y - black) * (src - x) / ((x - black) * (dst - y)));
}

struct cm4_knees {
    double limit, mid, high;
};

static struct cm4_knees cm4_knees(const struct pl_tone_map_params *p,
                                  double black, double src, double dst)
{
    const struct pl_tone_map_constants *k = &p->constants;
    // The automatic low and default knees can be in reverse order. Pool
    // them in log space and keep the high knee as the shoulder anchor.
    return (struct cm4_knees) {
        .limit = log((src - black) / (dst - black)),
        .mid = (cm4_log_slope(p, black, src, dst, k->knee_minimum) +
                cm4_log_slope(p, black, src, dst, k->knee_default)) / 2,
        .high = cm4_log_slope(p, black, src, dst, k->knee_maximum),
    };
}

static double cm4_scene_log_slope(const struct pl_tone_map_params *p, struct cm4_knees k)
{
    // The scene statistic lives in source PQ, independent of display black.
    const double t = PL_CLAMP((double) p->input_avg / p->input_max, 0, 1);
    const double d = p->constants.knee_default, h = p->constants.knee_maximum;
    const double limit = k.limit, mid = k.mid, high = k.high;
    if (!(limit > mid && mid > high && high > 0 && h > d))
        return (1 - t) * limit;

    // Keep a strictly descending tangent even outside the knee window.
    // The blend has zero slope at both joins and zero curvature at onset.
    // Thus 0 <= log(a) <= limit and increasing the mean never lifts a pixel.
    const double slope = fmin(limit - mid, fmin(high, mid - high));
    const double z = PL_CLAMP((t - d) / (h - d), 0, 1);
    const double blend = z * z * z * (4 - 3 * z);
    return mid - slope * (t - d) + (high - mid + slope * (h - d)) * blend;
}

struct cm4_anchors {
    struct cm4_knees target, join;
};

static struct cm4_anchors cm4_anchors(const struct pl_tone_map_params *p,
                                      double black, double src, double dst,
                                      float min_target)
{
    struct cm4_anchors a = {.target = cm4_knees(p, black, src, dst)};
    const struct pl_tone_map_constants *c = &p->constants;
    const float d = c->knee_default, h = c->knee_maximum;
    if (!black || p->output_max <= min_target || h <= d)
        return a;

    // At this target the adapted default knee leaves its upper bound:
    // d * ((1 - adaptation) * source + adaptation * target) = h * target,
    // with both spans measured from display black in PQ.
    const float ratio = d * (1 - c->knee_adaptation) / (h - d * c->knee_adaptation);
    const float join = fmaxf(min_target, PL_MIX(p->input_min, p->input_max, ratio));
    if (join < p->output_max) {
        struct pl_tone_map_params ref = *p;
        ref.output_max = join;
        a.join = cm4_knees(&ref, black, src, cm4_linear(join));
    }
    return a;
}

static double cm4_log_gain(const struct pl_tone_map_params *p, struct cm4_anchors a)
{
    // At raised black the tangent can fall just beyond the knee transition.
    // Compare physical gains before taking the envelope over source peaks.
    double gain = cm4_scene_log_slope(p, a.target) - a.target.limit;
    if (a.join.limit > 0)
        gain = fmax(gain, cm4_scene_log_slope(p, a.join) - a.join.limit);
    return gain;
}

static double cm4_scene_slope(const struct pl_tone_map_params *p, double black,
                              double src, double dst)
{
    // The saturation probe and LUT request the same curve. Cache only its
    // scalar coefficient, keyed by every input used in the knee calculation.
    static _Thread_local struct {
        float black, src, dst, avg;
        struct pl_tone_map_constants constants;
        double a;
    } last;
    if (last.a && last.black == p->input_min && last.src == p->input_max &&
        last.dst == p->output_max && last.avg == p->input_avg &&
        constants_equal(&last.constants, &p->constants))
        return last.a;

    // These knots depend on the target, not the changing scene mean. Share
    // one PQ12 table. Concurrent renderers can calculate directly without
    // waiting or reading another display's data.
    static atomic_flag busy = ATOMIC_FLAG_INIT;
    static struct {
        float black, dst;
        struct pl_tone_map_constants constants;
        struct cm4_anchors knots[4096];
    } table;
    const bool owner = !atomic_flag_test_and_set_explicit(&busy, memory_order_acquire);
    if (owner && (table.black != p->input_min || table.dst != p->output_max ||
                  !constants_equal(&table.constants, &p->constants))) {
        table.black = p->input_min;
        table.dst = p->output_max;
        table.constants = p->constants;
        memset(table.knots, 0, sizeof(table.knots));
    }

    // CB1 player-led targets start at 50 nits. Do not let an unreachable
    // display influence the response at the first supported peak.
    const float min_target = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 50);
    const struct cm4_anchors current = cm4_anchors(p, black, src, dst, min_target);
    const double slope = cm4_scene_log_slope(p, current.target);
    // At fixed mean a higher source peak must not lift the midtones.
    // The rational's black tangent is a * (dst-black) / (src-black).
    // Keep its lower envelope over the independently authored PQ12 peaks.
    double gain = cm4_log_gain(p, current);
    struct pl_tone_map_params ref = *p;
    for (int i = (int) fmin(4095, p->input_max * 4095); i > 0; i--) {
        ref.input_max = i / 4095.0f;
        if (ref.input_max >= p->input_max)
            continue;
        if (ref.input_max <= p->output_max)
            break;
        struct cm4_anchors k;
        if (owner && table.knots[i].target.limit > 0) {
            k = table.knots[i];
        } else {
            k = cm4_anchors(&ref, black, cm4_linear(ref.input_max), dst, min_target);
            if (owner)
                table.knots[i] = k;
        }
        if (-k.target.limit >= gain) // a >= 1 for every remaining candidate
            break;
        gain = fmin(gain, cm4_log_gain(&ref, k));
    }
    if (owner)
        atomic_flag_clear_explicit(&busy, memory_order_release);

    last.black = p->input_min;
    last.src = p->input_max;
    last.dst = p->output_max;
    last.avg = p->input_avg;
    last.constants = p->constants;
    last.a = exp(gain == slope - current.target.limit ? slope : gain + current.target.limit);
    return last.a;
}

static void cm4_map(float *lut, const struct pl_tone_map_params *params)
{
    const double black = cm4_linear(params->input_min);
    const double src = cm4_linear(params->input_max);
    const double dst = cm4_linear(params->output_max);
    const double a = cm4_scene_slope(params, black, src, dst);
    FOREACH_LUT(lut, x) {
        if (x <= params->input_min || x >= params->input_max) {
            x = x <= params->input_min ? params->output_min : params->output_max;
        } else {
            const double u = (cm4_linear(x) - black) / (src - black);
            x = cm4_pq(black + (dst - black) * a * u / (1 + (a - 1) * u));
        }
    }
}

static const struct pl_tone_map_function cm4_st2094_10 = {
    .scaling = PL_HDR_PQ,
    .map = cm4_map,
};

static void st2094_10(float *lut, const struct pl_tone_map_params *params)
{
    float src_knee, dst_knee;
    st2094_pick_knee(&src_knee, &dst_knee, params);

    const float x1 = params->input_min;
    const float x3 = params->input_max;
    const float x2 = src_knee;

    const float y1 = params->output_min;
    const float y3 = params->output_max;
    const float y2 = dst_knee;

    const pl_matrix3x3 cmat = {{
        { x2*x3*(y2 - y3), x1*x3*(y3 - y1), x1*x2*(y1 - y2) },
        { x3*y3 - x2*y2,   x1*y1 - x3*y3,   x2*y2 - x1*y1   },
        { x3 - x2,         x1 - x3,         x2 - x1         },
    }};

    float coeffs[3] = { y1, y2, y3 };
    pl_matrix3x3_apply(&cmat, coeffs);

    const float k = 1.0 / (x3*y3*(x1 - x2) + x2*y2*(x3 - x1) + x1*y1*(x2 - x3));
    const float c1 = k * coeffs[0];
    const float c2 = k * coeffs[1];
    const float c3 = k * coeffs[2];

    FOREACH_LUT(lut, x)
        x = (c1 + c2 * x) / (1 + c3 * x);
}

const struct pl_tone_map_function pl_tone_map_st2094_10 = {
    .name = "st2094-10",
    .description = "SMPTE ST 2094-10 Annex B.2",
    .param_desc = "Knee point target",
    .param_min = 0.00f,
    .param_def = 0.70f,
    .param_max = 1.00f,
    .scaling = PL_HDR_NITS,
    .map = st2094_10,
};

static void bt2390(float *lut, const struct pl_tone_map_params *params)
{
    const float minLum = rescale_in(params->output_min, params);
    const float maxLum = rescale_in(params->output_max, params);
    const float offset = params->constants.knee_offset;
    const float ks = (1 + offset) * maxLum - offset;
    const float bp = minLum > 0 ? fminf(1 / minLum, 4) : 4;
    const float gain_inv = 1 + minLum / maxLum * powf(1 - maxLum, bp);
    const float gain = maxLum < 1 ? 1 / gain_inv : 1;

    FOREACH_LUT(lut, x) {
        x = rescale_in(x, params);

        // Piece-wise hermite spline
        if (ks < 1) {
            float tb = (x - ks) / (1 - ks);
            float tb2 = tb * tb;
            float tb3 = tb2 * tb;
            float pb = (2 * tb3 - 3 * tb2 + 1) * ks +
                       (tb3 - 2 * tb2 + tb) * (1 - ks) +
                       (-2 * tb3 + 3 * tb2) * maxLum;
            x = x < ks ? x : pb;
        }

        // Black point adaptation
        if (x < 1) {
            x += minLum * powf(1 - x, bp);
            x = gain * (x - minLum) + minLum;
        }

        x = x * (params->input_max - params->input_min) + params->input_min;
    }
}

const struct pl_tone_map_function pl_tone_map_bt2390 = {
    .name = "bt2390",
    .description = "ITU-R BT.2390 EETF",
    .scaling = PL_HDR_PQ,
    .param_desc = "Knee offset",
    .param_min = 0.50,
    .param_def = 1.00,
    .param_max = 2.00,
    .map = bt2390,
};

// Keep a unit-slope entry at the threshold and a small reserve past the
// measured peak. The square-root shoulder spreads the highlight range.
static float cb1_compression_nits(float x, float knee, float target, float peak)
{
    if (peak <= target || x <= knee)
        return fminf(x, target);
    const float reserve = fminf(.02f * (target - knee), .25f * (peak - target));
    const float height = (target - knee) - reserve;
    const float span = peak - knee;
    if (x <= peak) {
        const float u = x - knee;
        return knee + 2 * height * u / (height + sqrtf(height * height + 4 * (span - height) * u));
    }
    const float above = (x - peak) * height / (2 * span - height);
    return target - reserve + reserve * above / (reserve + above);
}

float pl_cb1_update_scene_peak(struct pl_cb1_scene_peak *state,
                               const uint32_t bins[PL_CB1_DYNAMIC_BINS])
{
    return pl_cb1_update_scene_peak_with_speed(state, bins, 1.0f);
}

float pl_cb1_update_scene_peak_with_speed(struct pl_cb1_scene_peak *state,
    const uint32_t bins[PL_CB1_DYNAMIC_BINS], float speed)
{
    uint64_t count = 0;
    for (unsigned i = 1; i < PL_CB1_DYNAMIC_BINS; i++)
        count += bins[i];
    if (count < 32)
        return state->mapped_nits;
    const uint64_t top = count - count / 500;
    uint64_t seen = 0;
    float peak = 0, middle = 0;
    for (unsigned i = 1; i < PL_CB1_DYNAMIC_BINS; i++) {
        seen += bins[i];
        if (!middle && seen >= count / 2)
            middle = i;
        if (seen >= top) {
            peak = i;
            break;
        }
    }
    float coefficient = !state->mapped_nits ||
        fabsf(middle - state->middle_bin) >= 16 ? 1 :
        peak > state->peak_bin ? .50f : .20f;
    // Scale the filter's time constant and keep cuts and the default exact.
    if (coefficient < 1.0f && speed >= 0.5f && speed <= 2.0f && speed != 1.0f)
        coefficient = 1.0f - powf(1.0f - coefficient, speed);
    state->peak_bin += coefficient * (peak - state->peak_bin);
    state->middle_bin = middle;
    // Quantise only the published value to avoid regenerating a LUT for noise.
    const float nits = exp2f((roundf(state->peak_bin) - 80.5f) / 8.0f);
    state->mapped_nits = fminf(nits, 10000);
    // Average in PQ, as in the libplacebo pivot. Reuse the peak histogram so
    // both methods observe the same video region and require a single readback.
    double sum = 0;
    for (unsigned i = 1; i < PL_CB1_DYNAMIC_BINS; i++) {
        if (bins[i]) {
            const float nits = fminf(10000, exp2f(((float) i - 80.5f) / 8.0f));
            sum += bins[i] * pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, nits);
        }
    }
    const float average = sum / (count + bins[0]);
    state->average_pq = PL_MIX(state->average_pq, average, coefficient);
    // Keep scene noise from replacing a GPU LUT every time we sample.
    state->average_nits = fminf(state->mapped_nits,
        pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, roundf(state->average_pq * 256) / 256));
    return state->mapped_nits;
}

static float cb1_expansion_smoothstep(float low, float high, float value)
{
    const float t = PL_CLAMP((value - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Finish the shoulder at the measured peak without moving the lower curve.
static float cb1_expansion_anchor_peak(float nits, float mapped, float peak,
                                      float target, float strength)
{
    if (strength <= 0.0f || peak >= target)
        return mapped;
    if (nits >= peak && strength == 1.0f)
        return target;
    // The correction shrinks to zero width as the source approaches the target.
    const float knee = peak - fminf(0.20f * peak, target - peak);
    const float weight = cb1_expansion_smoothstep(knee, peak, nits) * strength;
    return fminf(target, mapped + (target - mapped) * weight);
}

static float cb1_custom_expansion_sample(struct pl_cb1_hdr_mapping m, float nits)
{
    const float scene_peak = m.source_peak, target = m.target_peak;
    float base = nits;
    if (m.dynamic.limit_highlights) {
        const float peak = scene_peak > 0.0f ? scene_peak : m.dynamic.fallback_peak;
        const float knee = 0.5f * target;
        if (peak > target && nits > knee) {
            const float above = nits - knee;
            const float rolloff = 1.0f / (target - knee) - 1.0f / (peak - knee);
            base = knee + above / (1.0f + above * rolloff);
        }
        base = fminf(base, target);
    }

    const float start = m.expansion_start * m.dynamic.fallback_peak;
    if (scene_peak <= start || scene_peak <= 100.0f || base <= start || base >= target ||
        m.dynamic.strength <= 0.0f)
        return base;

    // Keep the toe anchored as scene peaks move. A minimum width also keeps
    // starts near the mastering or output peak from collapsing the ramp.
    const float end = fminf(m.dynamic.fallback_peak, target);
    const float width = fmaxf(end - start, 0.125f * end);
    const float scene = cb1_expansion_smoothstep(start, start + 0.5f * width, scene_peak) *
        cb1_expansion_smoothstep(100.0f, 400.0f, scene_peak);
    const float balance = cb1_expansion_smoothstep(.04f, .30f, m.dynamic.scene_average / scene_peak);
    const float ramp = cb1_expansion_smoothstep(start, start + width, base);
    const float gain = powf(ramp, 1.0f + 0.5f * balance) * scene;
    // Keep the unanchored part of the expansion below the display peak.
    const float mapped = base + 0.95f * (target - base) * gain;
    const float finish = cb1_expansion_smoothstep(start + 0.75f * width, start + width, scene_peak) * scene;
    const float expanded = cb1_expansion_anchor_peak(base, mapped, scene_peak, target, finish);
    return PL_MIX(base, expanded, m.dynamic.strength);
}

float pl_cb1_dynamic_expansion_sample(struct pl_cb1_hdr_mapping m, float nits)
{
    if (m.mode == PL_CB1_BASE_DYNAMIC_EXPANSION)
        return cb1_custom_expansion_sample(m, nits);

    const float peak = m.source_peak, target = m.target_peak;
    const float master = fmaxf(peak, m.dynamic.fallback_peak);
    const float start = 10.0f;
    if (nits <= start || peak <= 100.0f || nits >= target)
        return nits;
    const float reference = fminf(master, fmaxf(100.0f, peak));

    // Neutral-trim legacy expansion, projected onto the current scene.
    const float balance = cb1_expansion_smoothstep(.04f, .30f, m.dynamic.scene_average / peak);
    const float exponent = 2.0f + 2.0f * balance;
    const float position = fminf(1.0f, (nits - start) / (reference - start));
    const float highlights = fmaxf(0.0f, target - reference) * powf(position, exponent);
    const float u = fminf(1.0f, (nits - start) / (master - start));
    const float midtones = (1.0f - cb1_expansion_smoothstep(master, 1.5f * master, target)) *
        (1.0f - .5f * balance) * .12f * (master - start) * 16.0f * u * u * (1.0f - u) * (1.0f - u);
    const float scene = cb1_expansion_smoothstep(100.0f, 400.0f, peak);
    const float gain = scene * (highlights + midtones) * m.dynamic.strength;
    const float room = target - nits, knee = .9f * room;
    float mapped = nits + gain;
    if (gain > knee) {
        const float tail = gain - knee, shoulder = .1f * room;
        mapped = nits + knee + shoulder * tail / (shoulder + tail);
    }
    return cb1_expansion_anchor_peak(nits, mapped, peak, target, scene * scene);
}

float pl_cb1_dynamic_compression_sample(struct pl_cb1_hdr_mapping m, float nits)
{
    if (m.mode == PL_CB1_BASE_DYNAMIC_LIBPLACEBO) {
        const float peak = m.source_peak > 0 ? m.source_peak : m.dynamic.fallback_peak;
        if (nits <= 0 || peak <= m.target_peak)
            return fminf(nits, m.target_peak);
        const struct pl_tone_map_params spline = {
            .function = &pl_tone_map_spline, .constants = {PL_TONE_MAP_CONSTANTS},
            .input_scaling = PL_HDR_NITS, .output_scaling = PL_HDR_NITS,
            .input_min = 0.001f, .input_max = peak,
            .input_avg = m.source_peak > 0 ? m.dynamic.scene_average : 0,
            .output_min = 0.001f, .output_max = m.target_peak,
        };
        return pl_tone_map_sample(nits, &spline);
    }
    if (nits <= m.dynamic.threshold_nits)
        return nits;
    const float knee = m.dynamic.threshold_nits, target = m.target_peak;
    const float fixed = cb1_compression_nits(nits, knee, target, m.dynamic.fallback_peak);
    if (m.source_peak <= 0 || m.dynamic.strength <= 0)
        return fminf(fminf(target, nits), fixed);
    const float scene = cb1_compression_nits(nits, knee, target, m.source_peak);
    const float strength = m.dynamic.strength;
    const float output = fixed * (1 - strength) + scene * strength;
    return fminf(fminf(target, nits), output);
}

static void bt2446a(float *lut, const struct pl_tone_map_params *params)
{
    const float phdr = 1 + 32 * powf(params->input_max / 10000, 1/2.4f);
    const float psdr = 1 + 32 * powf(params->output_max / 10000, 1/2.4f);

    FOREACH_LUT(lut, x) {
        x = powf(rescale_in(x, params), 1/2.4f);
        x = logf(1 + (phdr - 1) * x) / logf(phdr);

        if (x <= 0.7399f) {
            x = 1.0770f * x;
        } else if (x < 0.9909f) {
            x = (-1.1510f * x + 2.7811f) * x - 0.6302f;
        } else {
            x = 0.5f * x + 0.5f;
        }

        x = (powf(psdr, x) - 1) / (psdr - 1);
        x = bt1886_eotf(x, params->output_min, params->output_max);
    }
}

static void bt2446a_inv(float *lut, const struct pl_tone_map_params *params)
{
    FOREACH_LUT(lut, x) {
        x = bt1886_oetf(x, params->input_min, params->input_max);
        x *= 255.0;
        if (x > 70) {
            x = powf(x, (2.8305e-6f * x - 7.4622e-4f) * x + 1.2528f);
        } else {
            x = powf(x, (1.8712e-5f * x - 2.7334e-3f) * x + 1.3141f);
        }
        x = powf(x / 1000, 2.4f);
        x = rescale_out(x, params);
    }
}

const struct pl_tone_map_function pl_tone_map_bt2446a = {
    .name = "bt2446a",
    .description = "ITU-R BT.2446 Method A",
    .scaling = PL_HDR_NITS,
    .map = bt2446a,
    .map_inverse = bt2446a_inv,
};

static void spline(float *lut, const struct pl_tone_map_params *params)
{
    float src_pivot, dst_pivot;
    st2094_pick_knee(&src_pivot, &dst_pivot, params);

    // Solve for linear knee (Pk = 0)
    float slope = (dst_pivot - params->output_min) /
                  (src_pivot - params->input_min);

    // Tune the slope at the knee point slightly: raise it to a user-provided
    // gamma exponent, multiplied by an extra tuning coefficient designed to
    // make the slope closer to 1.0 when the difference in peaks is low, and
    // closer to linear when the difference between peaks is high.
    float ratio = params->input_max / params->output_max - 1.0f;
    ratio = fclampf(params->constants.slope_tuning * ratio,
                    params->constants.slope_offset,
                    1.0f + params->constants.slope_offset);
    slope = powf(slope, (1.0f - params->constants.spline_contrast) * ratio);

    // Normalize everything the pivot to make the math easier
    const float in_min = params->input_min - src_pivot;
    const float in_max = params->input_max - src_pivot;
    const float out_min = params->output_min - dst_pivot;
    const float out_max = params->output_max - dst_pivot;

    // Solve hyperbolic segments P (toe) and Q (shoulder) for:
    //  P(0.0) = 0.0, P'(0.0) = slope, P(in_min) = out_min
    //  Q(0.0) = 0.0, Q'(0.0) = slope, Q(in_max) = out_max
    // with P(x) = slope * x / (1 + Pk * x), and Q analogously.
    const float Pk = (slope * in_min - out_min) / (out_min * in_min);
    const float Qk = (slope * in_max - out_max) / (out_max * in_max);

    FOREACH_LUT(lut, x) {
        x -= src_pivot;
        x = slope * x / (1.0f + (x > 0 ? Qk : Pk) * x);
        x += dst_pivot;
    }
}

const struct pl_tone_map_function pl_tone_map_spline = {
    .name = "spline",
    .description = "Single-pivot hyperbolic spline",
    .param_desc = "Contrast",
    .param_min = 0.00f,
    .param_def = 0.50f,
    .param_max = 1.50f,
    .scaling = PL_HDR_PQ,
    .map = spline,
    .map_inverse = spline,
};

static void reinhard(float *lut, const struct pl_tone_map_params *params)
{
    const float peak = rescale(params->input_max, params),
                contrast = params->constants.reinhard_contrast,
                offset = (1.0 - contrast) / contrast,
                scale = (peak + offset) / peak;

    FOREACH_LUT(lut, x) {
        x = rescale(x, params);
        x = x / (x + offset);
        x *= scale;
        x = rescale_out(x, params);
    }
}

const struct pl_tone_map_function pl_tone_map_reinhard = {
    .name = "reinhard",
    .description = "Reinhard",
    .param_desc = "Contrast",
    .param_min = 0.001,
    .param_def = 0.50,
    .param_max = 0.99,
    .map = reinhard,
};

static void mobius(float *lut, const struct pl_tone_map_params *params)
{
    const float peak = rescale(params->input_max, params),
                j = params->constants.linear_knee;

    // Solve for M(j) = j; M(peak) = 1.0; M'(j) = 1.0
    // where M(x) = scale * (x+a)/(x+b)
    const float a = -j*j * (peak - 1.0f) / (j*j - 2.0f * j + peak);
    const float b = (j*j - 2.0f * j * peak + peak) /
                    fmaxf(1e-6f, peak - 1.0f);
    const float scale = (b*b + 2.0f * b*j + j*j) / (b - a);

    FOREACH_LUT(lut, x) {
        x = rescale(x, params);
        x = x <= j ? x : scale * (x + a) / (x + b);
        x = rescale_out(x, params);
    }
}

const struct pl_tone_map_function pl_tone_map_mobius = {
    .name = "mobius",
    .description = "Mobius",
    .param_desc = "Knee point",
    .param_min = 0.00,
    .param_def = 0.30,
    .param_max = 0.99,
    .map = mobius,
};

static inline float hable(float x)
{
    const float A = 0.15, B = 0.50, C = 0.10, D = 0.20, E = 0.02, F = 0.30;
    return ((x * (A*x + C*B) + D*E) / (x * (A*x + B) + D*F)) - E/F;
}

static void hable_map(float *lut, const struct pl_tone_map_params *params)
{
    const float peak = params->input_max / params->output_max,
                scale = 1.0f / hable(peak);

    FOREACH_LUT(lut, x) {
        x = bt1886_oetf(x, params->input_min, params->input_max);
        x = bt1886_eotf(x, 0, peak);
        x = scale * hable(x);
        x = bt1886_oetf(x, 0, 1);
        x = bt1886_eotf(x, params->output_min, params->output_max);
    }
}

const struct pl_tone_map_function pl_tone_map_hable = {
    .name = "hable",
    .description = "Filmic tone-mapping (Hable)",
    .map = hable_map,
};

static void gamma_map(float *lut, const struct pl_tone_map_params *params)
{
    const float peak = rescale(params->input_max, params),
                cutoff = params->constants.linear_knee,
                gamma = logf(cutoff) / logf(cutoff / peak);

    FOREACH_LUT(lut, x) {
        x = rescale(x, params);
        x = x > cutoff ? powf(x / peak, gamma) : x;
        x = rescale_out(x, params);
    }
}

const struct pl_tone_map_function pl_tone_map_gamma = {
    .name = "gamma",
    .description = "Gamma function with knee",
    .param_desc = "Knee point",
    .param_min = 0.001,
    .param_def = 0.30,
    .param_max = 1.00,
    .map = gamma_map,
};

static void linear(float *lut, const struct pl_tone_map_params *params)
{
    const float gain = params->constants.exposure;

    FOREACH_LUT(lut, x) {
        x = rescale_in(x, params);
        x *= gain;
        x = rescale_out(x, params);
    }
}

const struct pl_tone_map_function pl_tone_map_linear = {
    .name = "linear",
    .description = "Perceptually linear stretch",
    .param_desc = "Exposure",
    .param_min = 0.001,
    .param_def = 1.00,
    .param_max = 10.0,
    .scaling = PL_HDR_PQ,
    .map = linear,
    .map_inverse = linear,
};

const struct pl_tone_map_function pl_tone_map_linear_light = {
    .name = "linearlight",
    .description = "Linear light stretch",
    .param_desc = "Exposure",
    .param_min = 0.001,
    .param_def = 1.00,
    .param_max = 10.0,
    .scaling = PL_HDR_NORM,
    .map = linear,
    .map_inverse = linear,
};

const struct pl_tone_map_function * const pl_tone_map_functions[] = {
    &pl_tone_map_clip,
    &pl_tone_map_st2094_40,
    &pl_tone_map_st2094_10,
    &pl_tone_map_bt2390,
    &pl_tone_map_bt2446a,
    &pl_tone_map_spline,
    &pl_tone_map_reinhard,
    &pl_tone_map_mobius,
    &pl_tone_map_hable,
    &pl_tone_map_gamma,
    &pl_tone_map_linear,
    &pl_tone_map_linear_light,
    NULL
};

const int pl_num_tone_map_functions = PL_ARRAY_SIZE(pl_tone_map_functions) - 1;

const struct pl_tone_map_function *pl_find_tone_map_function(const char *name)
{
    for (int i = 0; i < pl_num_tone_map_functions; i++) {
        if (strcmp(name, pl_tone_map_functions[i]->name) == 0)
            return pl_tone_map_functions[i];
    }

    return NULL;
}
