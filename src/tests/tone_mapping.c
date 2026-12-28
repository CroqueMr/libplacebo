#include "utils.h"
#include "log.h"

#include <libplacebo/gamut_mapping.h>
#include <libplacebo/tone_mapping.h>
#include <libplacebo/shaders/colorspace.h>

//#define PRINT_LUTS

// Independent Hermite basis. The production implementation expands the
// two polynomials once per LUT. Verify the interpolation and both tangents.
static double cm4_reference(const struct pl_tone_map_params *p, double x)
{
    const double black = p->input_min, s = p->input_max - black;
    const double t = p->output_max - black, m = fmax(0, p->input_avg - black);
    const double k = fmin(t / 2, p->constants.knee_minimum);
    const double a = fmax(0, m - k) / (s - k), gap = s - t + k;
    const double q = fmin(2 - sqrt(3), t / s);
    const double y = fmin(fmin(m, t - (s - m) * q), fmax(fmax(m * q, m + t - s),
                          m - a * a * gap * (1 + (1 - a) * gap / (s - k))));
    const double slope = fmin(1 + y - m, pow((q + sqrt(3 * q * (4 - q))) / 2, 2));
    const double start = fmin(m - y, fmax(0, p->cb1_cm4_min_pq / 4095.0 - black));
    x -= black;
    if (x <= start)
        return black;
    if (x >= s)
        return p->output_max;
    const bool lower = x < m;
    const double len = lower ? m - start : s - m, rise = lower ? y : t - y;
    const double u = (x - (lower ? start : m)) / len;
    const double tail = rise * rise / len;
    const double v0 = lower ? tail : len * slope, v1 = lower ? len * slope : tail;
    return black + (lower ? 0 : y) + u * u * (3 - 2 * u) * rise +
           u * (1 - u) * ((1 - u) * v0 - u * v1);
}

static void test_cm4_source_peaks(void)
{
    struct pl_tone_map_params p = {
        .function = &pl_tone_map_st2094_10,
        .constants = { PL_TONE_MAP_CONSTANTS },
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_avg_present = true, .cb1_cm4_pivot = true, .lut_size = 1024,
    };
    const int targets[] = {150, 50, 100, 200, 400, 600, 1000, 2600};
    const int means[] = {2290, 2618, 2048, 1024, 0, 3079};
    const float probe = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 100);
    for (int i = 0; i < PL_ARRAY_SIZE(targets); i++) {
        p.output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, targets[i]);
        for (int j = 0; j < PL_ARRAY_SIZE(means); j++) {
            p.input_avg = means[j] / 4095.0f;
            for (int k = 0; k < 3; k++) {
                p.input_min = p.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                                                          k == 0 ? 0 : k == 1 ? 0.005f : 1);
                // Compare at fixed input light, not the same index in resized LUTs.
                for (int peak = 3079; peak <= 4095; peak += 8) {
                    p.input_max = peak / 4095.0f;
                    if (p.input_max <= p.output_max)
                        continue;
                    float v = pl_tone_map_sample(probe, &p);
                    REQUIRE(v >= p.output_min && v <= p.output_max);
                    REQUIRE(fabs(v - cm4_reference(&p, probe)) < 3e-7);
                }
            }
        }
    }
}

static void test_cm4_display_peak_order(void)
{
    struct pl_tone_map_params p = {
        .function = &pl_tone_map_st2094_10,
        .constants = {PL_TONE_MAP_CONSTANTS},
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_avg_present = true, .cb1_cm4_pivot = true, .lut_size = 1024,
    };
    const int maxima[] = {3645, 3849, 4032, 4095};
    const int means[] = {354, 1600, 2290};
    const float floors[] = {0, 0.0001f, 0.1f, 0.5f, 1.029f};
    const float targets[] = {50, 51, 51.2f, 51.3f, 52, 56, 60, 64, 70, 80, 100, 150};
    const float probe = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 3);
    for (int i = 0; i < PL_ARRAY_SIZE(floors); i++) {
        p.input_min = p.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, floors[i]);
        for (int j = 0; j < PL_ARRAY_SIZE(maxima); j++) {
            p.input_max = maxima[j] / 4095.0f;
            float prev[PL_ARRAY_SIZE(means)] = {0};
            for (int t = 0; t < PL_ARRAY_SIZE(targets); t++) {
                p.output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, targets[t]);
                for (int k = 0; k < PL_ARRAY_SIZE(means); k++) {
                    p.input_avg = means[k] / 4095.0f;
                    float v = pl_tone_map_sample(probe, &p);
                    REQUIRE(v >= prev[k] && v >= p.output_min && v <= p.output_max);
                    REQUIRE(fabs(v - cm4_reference(&p, probe)) < 3e-7);
                    prev[k] = v;
                }
            }
        }
    }
}

static void test_cm4_stateless(void)
{
    const struct pl_tone_map_params p = {
        .function = &pl_tone_map_st2094_10,
        .constants = { PL_TONE_MAP_CONSTANTS },
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_avg_present = true, .cb1_cm4_pivot = true, .lut_size = 1024,
        .input_max = 1, .input_avg = 2290 / 4095.0f,
        .output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 100),
    };
    const float probe = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 100);
    const float base = pl_tone_map_sample(probe, &p);
    // Alternate targets and knees. Returning to the original parameters
    // must give the same response regardless of the previous scene.
    for (int i = 0; i < 6; i++) {
        struct pl_tone_map_params other = p;
        switch (i) {
        case 0: other.input_min = other.output_min = 0.1f; break;
        case 1: other.output_max = 0.6f; break;
        case 2: other.constants.knee_minimum = 0.2f; break;
        case 3: other.input_max = 3849 / 4095.0f; break;
        case 4: other.input_avg = 0.7f; break;
        case 5: other.cb1_cm4_min_pq = 354; break;
        }
        REQUIRE(!pl_tone_map_params_equal(&other, &p));
        REQUIRE(pl_tone_map_sample(probe, &other) != base);
        REQUIRE(pl_tone_map_sample(probe, &p) == base);
    }
}

static void test_cm4_scene_pivot(void)
{
    struct pl_tone_map_params p = {
        .function = &pl_tone_map_st2094_10,
        .constants = { PL_TONE_MAP_CONSTANTS },
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_avg = 2290 / 4095.0f, .input_avg_present = true,
        .input_max = 3849 / 4095.0f, .lut_size = 1024,
    };
    const float probe = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 100);
    const int targets[] = {600, 1000, 2600, 4000};
    for (int i = 0; i < PL_ARRAY_SIZE(targets); i++) {
        p.output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, targets[i]);
        p.input_min = p.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, i % 2 ? 0.005f : 0);
        p.cb1_cm4_pivot = false;
        const struct pl_tone_map_params neutral = p;
        p.cb1_cm4_pivot = true;
        REQUIRE(!pl_tone_map_params_equal(&p, &neutral));
        for (int mean = 0; mean <= 3849; mean++) {
            p.input_avg = mean / 4095.0f;
            const float light = pl_tone_map_sample(probe, &p);
            REQUIRE(fabs(light - cm4_reference(&p, probe)) < 3e-7);
            if (mean % 512 && mean != 3849)
                continue;
            float lut[1024];
            pl_tone_map_generate(lut, &p);
            REQUIRE_FEQ(lut[0], p.output_min, 1e-5);
            REQUIRE_FEQ(lut[1023], p.output_max, 1e-5);
            for (int j = 1; j < PL_ARRAY_SIZE(lut); j++) {
                REQUIRE(isfinite(lut[j]) && lut[j] >= lut[j - 1]);
                double x = p.input_min + (p.input_max - (double) p.input_min) * j / 1023;
                REQUIRE(fabs(lut[j] - cm4_reference(&p, x)) < 5e-7);
            }
        }

        // Without scene statistics the opt-in must have no effect.
        p.input_avg_present = false;
        p.input_avg = 0;
        const float absent = pl_tone_map_sample(probe, &p);
        p.cb1_cm4_pivot = false;
        REQUIRE(absent == pl_tone_map_sample(probe, &p));
        p.input_avg_present = true;
    }
}

static void test_cm4_short_spans(void)
{
    struct pl_tone_map_params p = {
        .function = &pl_tone_map_st2094_10,
        .constants = { PL_TONE_MAP_CONSTANTS },
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_min = 0.1f, .output_min = 0.1f, .input_max = 1,
        .input_avg_present = true, .cb1_cm4_pivot = true, .lut_size = 1024,
    };
    const float boundary = 0.1 + 0.9 * (2 - sqrt(3));
    const float targets[] = {0.11f, boundary - 1e-6f, boundary, boundary + 1e-6f,
                             nextafterf(1, 0)};
    const float means[] = {0, 0.1f, nextafterf(0.1f, 1), 0.5f, nextafterf(1, 0), 1};
    for (int i = 0; i < PL_ARRAY_SIZE(means); i++) {
        p.input_avg = means[i];
        p.cb1_cm4_min_pq = i % 2 ? 850 : 0;
        for (int k = 0; k < PL_ARRAY_SIZE(targets); k++) {
            float lut[1024];
            p.output_max = targets[k];
            pl_tone_map_generate(lut, &p);
            REQUIRE(lut[0] == p.output_min && lut[1023] == p.output_max);
            for (int j = 1; j < PL_ARRAY_SIZE(lut); j++) {
                REQUIRE(lut[j] >= lut[j - 1]);
                double x = p.input_min + (1.0 - p.input_min) * j / 1023;
                REQUIRE(fabs(lut[j] - cm4_reference(&p, x)) < 5e-7);
            }
        }
    }
}

static void test_cm4_sample(void)
{
    struct pl_tone_map_params p = {
        .constants = {PL_TONE_MAP_CONSTANTS},
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_avg = 2081 / 4095.0f, .input_avg_present = true,
        .output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 600),
    };
    struct pl_color_map_args args = {
        .cb1_tone_map = &p,
        .cb1_cm4 = {.active = true, .has_scene_avg = true, .max_pq = 3696},
    };
    float lut[4096];
    for (int k = 0; k < 4; k++) {
        p.function = k & 1 ? &pl_tone_map_clip : &pl_tone_map_st2094_10;
        p.lut_size = k & 1 ? 4096 : 1024;
        p.input_min = p.output_min = k & 2 ? 0.02f : 0;
        p.input_max = k & 1 ? p.output_max : 3696 / 4095.0f;
        p.cb1_cm4_pivot = !(k & 1);
        pl_tone_map_generate(lut, &p);
        for (int i = -1; i < 104; i++) {
            double x = i / 102.;
            double u = (x - p.input_min) / (p.input_max - p.input_min);
            double pos = PL_CLAMP(u, 0, 1) * (p.lut_size - 1);
            size_t lo = PL_MIN((size_t) pos, p.lut_size - 2);
            double expected = PL_MIX(lut[lo], lut[lo+1], pos - lo);
            REQUIRE(fabs(pl_cb1_cm4_tone_sample(&args, 0, 0, x) - expected) < 1e-7);
        }
    }

    p.input_min = p.output_min = 0;
    p.input_max = p.output_max = 1;
    p.lut_size = 1025;
    p.input_avg = 0.5;
    args.cb1_cm4.max_pq = 4095;
    args.cb1_tone_shape[0] = 0.0625;
    pl_tone_map_generate(lut, &p);
    REQUIRE(fabs(pl_cb1_cm4_tone_sample(&args, 0, 0, 0.75) - lut[768] * 1.0625) < 1e-7);
    REQUIRE(fabs(pl_cb1_cm4_tone_sample(&args, 0, 0.25, 0.75) -
                 (lut[768] + 0.015625) * 1.0625) < 1e-7);
    args.cb1_tone_shape[0] = 0;
    REQUIRE(isnan(pl_cb1_cm4_tone_sample(&args, 0.1, 0, 0.5)));
    p.function = &pl_tone_map_st2094_10;
    p.output_max = 0.7;
    REQUIRE(pl_cb1_cm4_tone_sample(&args, 0.05, 0, 0.1) <
            pl_cb1_cm4_tone_sample(&args, 0, 0, 0.1));
    REQUIRE(pl_cb1_cm4_tone_sample(&args, 0.05, 0, 0.6) ==
            pl_cb1_cm4_tone_sample(&args, 0, 0, 0.6));
    REQUIRE(isnan(pl_cb1_cm4_tone_sample(&args, 0, 0, NAN)));
    p.lut_size = 1;
    REQUIRE(isnan(pl_cb1_cm4_tone_sample(&args, 0, 0, 0.5)));
}

static void test_display_curve_near_black(void)
{
    struct pl_tone_map_params tone = {
        .function = &pl_tone_map_st2094_10,
        .constants = {PL_TONE_MAP_CONSTANTS},
        .input_scaling = PL_HDR_PQ, .output_scaling = PL_HDR_PQ,
        .input_max = 1, .output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 1000),
        .lut_size = PL_CB1_DISPLAY_LUT_ENTRIES,
    };
    float gain[PL_CB1_DISPLAY_LUT_ENTRIES];
    struct pl_cb1_luminance_curve curve = {
        .count = 3, .source = {0, .000014f, 10000}, .output = {0, 0, 1000},
    };
    // A black plateau must remain active even with a neutral white endpoint.
    for (int i = 0; i < 2; i++) {
        curve.output[2] = 999 + i;
        REQUIRE(pl_cb1_display_curve_lut(gain, PL_ARRAY_SIZE(gain), &curve, &tone) ==
                PL_CB1_DISPLAY_LUT_READY);
        REQUIRE(gain[1] == 0);
    }

    const float pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, curve.source[1]);
    curve.output[1] = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pl_tone_map_sample(pq, &tone));
    REQUIRE(pl_cb1_display_curve_lut(gain, PL_ARRAY_SIZE(gain), &curve, &tone) ==
            PL_CB1_DISPLAY_LUT_NEUTRAL);
    curve.output[1] *= 0.5f;
    REQUIRE(pl_cb1_display_curve_lut(gain, PL_ARRAY_SIZE(gain), &curve, &tone) ==
            PL_CB1_DISPLAY_LUT_READY);

    // At this knot two float PQ round trips lose more than 5e-5 relative
    // accuracy in nits. Both the identity and a matching black are neutral.
    const float knot = .172328576f;
    curve.source[1] = curve.output[1] = knot;
    curve.source[2] = 1000;
    REQUIRE(pl_cb1_display_curve_lut(gain, PL_ARRAY_SIZE(gain), &curve, &tone) ==
            PL_CB1_DISPLAY_LUT_NEUTRAL);
    tone.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, knot);
    curve = (struct pl_cb1_luminance_curve) {
        .count = 2, .source = {0, 10000}, .output = {knot, 1000},
    };
    REQUIRE(pl_cb1_display_curve_lut(gain, PL_ARRAY_SIZE(gain), &curve, &tone) ==
            PL_CB1_DISPLAY_LUT_NEUTRAL);
}

int main()
{
    test_display_curve_near_black();
    test_cm4_sample();
    test_cm4_source_peaks();
    test_cm4_display_peak_order();
    test_cm4_stateless();
    test_cm4_short_spans();
    test_cm4_scene_pivot();
    pl_log log = pl_test_logger();

    // PQ unit tests
    REQUIRE_FEQ(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, 0.0), 0.0,     1e-2);
    REQUIRE_FEQ(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, 1.0), 10000.0, 1e-2);
    REQUIRE_FEQ(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, 0.58), 203.0,  1e-2);

    // Test round-trip
    for (float x = 0.0f; x < 1.0f; x += 0.01f) {
        REQUIRE_FEQ(x, pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ,
                       pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, x)),
                    1e-5);
    }

    static float lut[128];
    struct pl_tone_map_params params = {
        .constants      = { PL_TONE_MAP_CONSTANTS },
        .input_scaling  = PL_HDR_PQ,
        .output_scaling = PL_HDR_PQ,
        .lut_size       = PL_ARRAY_SIZE(lut),
    };

    struct pl_tone_map_params known = params;
    known.function = &pl_tone_map_st2094_10;
    known.input_max = 3500 / 4095.0f;
    known.output_max = 3079 / 4095.0f;
    for (int i = 0; i < 2; i++) {
        known.input_min = known.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, i * 0.05f);
        struct pl_tone_map_params missing = known;
        known.input_avg_present = true;
        REQUIRE(!pl_tone_map_params_equal(&known, &missing));
        float near_black[PL_ARRAY_SIZE(lut)], unknown[PL_ARRAY_SIZE(lut)];
        pl_tone_map_generate(lut, &known);
        struct pl_tone_map_params next = known;
        next.input_avg = 1 / 4095.0f;
        pl_tone_map_generate(near_black, &next);
        pl_tone_map_generate(unknown, &missing);
        bool different = false;
        for (int j = 0; j < PL_ARRAY_SIZE(lut); j++) {
            REQUIRE_FEQ(lut[j], near_black[j], 1e-7);
            different |= lut[j] != unknown[j];
        }
        REQUIRE(different);
        known.input_avg_present = false;
    }

    // Test regular tone-mapping
    params.input_min = pl_hdr_rescale(PL_HDR_NITS, params.input_scaling, 0.005);
    params.input_max = pl_hdr_rescale(PL_HDR_NITS, params.input_scaling, 1000.0);
    params.output_min = pl_hdr_rescale(PL_HDR_NORM, params.output_scaling, 0.001);
    params.output_max = pl_hdr_rescale(PL_HDR_NORM, params.output_scaling, 1.0);

    struct pl_tone_map_params params_inv = params;
    PL_SWAP(params_inv.input_min, params_inv.output_min);
    PL_SWAP(params_inv.input_max, params_inv.output_max);

    int tested_pure_bpc = 0;

    // Generate example tone mapping curves, forward and inverse
    for (int i = 0; i < pl_num_tone_map_functions; i++) {
        const struct pl_tone_map_function *fun = pl_tone_map_functions[i];
        printf("Testing tone-mapping function %s\n", fun->name);
        params.function = params_inv.function = fun;
        pl_clock_t start = pl_clock_now();
        pl_tone_map_generate(lut, &params);
        pl_log_cpu_time(log, start, pl_clock_now(), "generating LUT");
        for (int j = 0; j < PL_ARRAY_SIZE(lut); j++) {
            REQUIRE(isfinite(lut[j]) && !isnan(lut[j]));
            if (j > 0)
                REQUIRE_CMP(lut[j], >=, lut[j - 1], "f");
#ifdef PRINT_LUTS
            printf("%f, %f\n", j / (PL_ARRAY_SIZE(lut) - 1.0f), lut[j]);
#endif
        }

        if (fun->map_inverse || !tested_pure_bpc++) {
            start = pl_clock_now();
            pl_tone_map_generate(lut, &params_inv);
            pl_log_cpu_time(log, start, pl_clock_now(), "generating inverse LUT");
            for (int j = 0; j < PL_ARRAY_SIZE(lut); j++) {
                REQUIRE(isfinite(lut[j]) && !isnan(lut[j]));
                if (j > 0)
                    REQUIRE_CMP(lut[j], >=, lut[j - 1], "f");
#ifdef PRINT_LUTS
                printf("%f, %f\n", j / (PL_ARRAY_SIZE(lut) - 1.0f), lut[j]);
#endif
            }
        }
    }

    // Test that `spline` is a no-op for 1:1 tone mapping
    params.output_min = params.input_min;
    params.output_max = params.input_max;
    params.function = &pl_tone_map_spline;
    pl_tone_map_generate(lut, &params);
    for (int j = 0; j < PL_ARRAY_SIZE(lut); j++) {
        float x = j / (PL_ARRAY_SIZE(lut) - 1.0f);
        x = PL_MIX(params.input_min, params.input_max, x);
        REQUIRE_FEQ(x, lut[j], 1e-5);
    }

    // Test some gamut mapping methods
    for (int i = 0; i < pl_num_gamut_map_functions; i++) {
        static const float min_rgb = 0.1f, max_rgb = PL_COLOR_SDR_WHITE;
        struct pl_gamut_map_params gamut = *pl_gamut_map_params(
            .function     = pl_gamut_map_functions[i],
            .input_gamut  = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020),
            .output_gamut = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_709),
            .min_luma     = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, min_rgb),
            .max_luma     = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, max_rgb),
        );

        printf("Testing gamut-mapping function %s\n", gamut.function->name);

        // Require that black maps to black and white maps to white
        float black[3] = { gamut.min_luma, 0.0f, 0.0f };
        float white[3] = { gamut.max_luma, 0.0f, 0.0f };
        pl_gamut_map_sample(black, &gamut);
        pl_gamut_map_sample(white, &gamut);
        REQUIRE_FEQ(black[0], gamut.min_luma, 1e-4);
        REQUIRE_FEQ(black[1], 0.0f, 1e-4);
        REQUIRE_FEQ(black[2], 0.0f, 1e-4);
        if (gamut.function != &pl_gamut_map_darken)
            REQUIRE_FEQ(white[0], gamut.max_luma, 1e-4);
        REQUIRE_FEQ(white[1], 0.0f, 1e-4);
        REQUIRE_FEQ(white[2], 0.0f, 1e-4);
    }

    enum { LUT3D_SIZE = 65 }; // for benchmarking
    struct pl_gamut_map_params perceptual = *pl_gamut_map_params(
        .function     = &pl_gamut_map_perceptual,
        .input_gamut  = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020),
        .output_gamut = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_709),
        .max_luma     = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, 1.0f),
        .lut_size_I   = LUT3D_SIZE,
        .lut_size_C   = LUT3D_SIZE,
        .lut_size_h   = LUT3D_SIZE,
        .lut_stride   = 3,

        // Set strength to maximum, because otherwise the saturation mapping
        // code will not fully apply, invalidating the following test
        .constants.perceptual_strength = 1.0f,
    );

    // Test that primaries round-trip for perceptual gamut mapping
    const pl_matrix3x3 rgb2lms_src = pl_ipt_rgb2lms(&perceptual.input_gamut);
    const pl_matrix3x3 rgb2lms_dst = pl_ipt_rgb2lms(&perceptual.output_gamut);
    const pl_matrix3x3 lms2rgb_dst = pl_ipt_lms2rgb(&perceptual.output_gamut);
    static const float refpoints[][3] = {
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        {0, 1, 1}, {1, 0, 1}, {1, 1, 0},
    };

    for (int i = 0; i < PL_ARRAY_SIZE(refpoints); i++) {
        float c[3]   = { refpoints[i][0], refpoints[i][1], refpoints[i][2] };
        float ref[3] = { refpoints[i][0], refpoints[i][1], refpoints[i][2] };
        printf("Testing primary: RGB {%.0f %.0f %.0f}\n", c[0], c[1], c[2]);
        pl_matrix3x3_apply(&rgb2lms_src, c);
        c[0] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, c[0]);
        c[1] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, c[1]);
        c[2] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, c[2]);
        pl_matrix3x3_apply(&pl_ipt_lms2ipt, c);
        printf("Before:    ICh {%f %f %f}\n",
               c[0], sqrtf(c[1]*c[1] + c[2]*c[2]), atan2f(c[2], c[1]));
        pl_gamut_map_sample(c, &perceptual);
        float rgb[3] = { c[0], c[1], c[2] };
        pl_matrix3x3_apply(&pl_ipt_ipt2lms, rgb);
        rgb[0] = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, rgb[0]);
        rgb[1] = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, rgb[1]);
        rgb[2] = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, rgb[2]);
        pl_matrix3x3_apply(&lms2rgb_dst, rgb);
        const float hue = atan2f(c[2], c[1]);
        printf("After:     ICh {%f %f %f} = RGB {%f %f %f}\n",
               c[0], sqrtf(c[1]*c[1] + c[2]*c[2]), hue, rgb[0], rgb[1], rgb[2]);
        pl_matrix3x3_apply(&rgb2lms_dst, ref);
        ref[0] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, ref[0]);
        ref[1] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, ref[1]);
        ref[2] = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, ref[2]);
        pl_matrix3x3_apply(&pl_ipt_lms2ipt, ref);
        const float hue_ref = atan2f(ref[2], ref[1]);
        printf("Should be: ICh {%f %f %f}\n",
               ref[0], sqrtf(ref[1]*ref[1] + ref[2]*ref[2]), hue_ref);
        REQUIRE_FEQ(hue, hue_ref, 3.0e-3);
    }

    float *tmp = malloc(sizeof(float[LUT3D_SIZE][LUT3D_SIZE][LUT3D_SIZE][3]));
    if (tmp) {
        pl_clock_t start = pl_clock_now();
        pl_gamut_map_generate(tmp, &perceptual);
        pl_log_cpu_time(log, start, pl_clock_now(), "generating 3DLUT");
        free(tmp);
    }

    pl_log_destroy(&log);
}
