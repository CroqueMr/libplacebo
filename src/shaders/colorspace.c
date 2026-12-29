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

#include "cache.h"
#include "colorspace.h"
#include "shaders.h"

#include <libplacebo/shaders/colorspace.h>

// Original ST2084 constants, guards and domain. Avoid a rounded near-unity root.
// Fixed expm1 P5(z/16) seed and four doublings; analytic 1/n! coefficients,
// bounded primitive approximation, not a fitted curve or an exact identity.
static void cb1_pq_eotf(pl_shader sh, const char *signal)
{
    GLSL("{ for (int cb1_pq_i = 0; cb1_pq_i < 3; cb1_pq_i++) {\n"
         "float cb1_pq_q = %s[cb1_pq_i];\n"
         "if (cb1_pq_q <= 0.0) { %s[cb1_pq_i] = 0.0; } else {\n"
         "float cb1_pq_log = log(cb1_pq_q), cb1_pq_z = cb1_pq_log / 78.84375, cb1_pq_y = cb1_pq_z / 16.0;\n"
         "float cb1_pq_d = -cb1_pq_y * (1.0 + cb1_pq_y * (0.5 + cb1_pq_y * ((1.0/6.0) + cb1_pq_y * ((1.0/24.0) + cb1_pq_y/120.0))));\n"
         "cb1_pq_d = cb1_pq_d * (2.0 - cb1_pq_d);\n"
         "cb1_pq_d = cb1_pq_d * (2.0 - cb1_pq_d);\n"
         "cb1_pq_d = cb1_pq_d * (2.0 - cb1_pq_d);\n"
         "cb1_pq_d = cb1_pq_d * (2.0 - cb1_pq_d);\n"
         "%s[cb1_pq_i] = max(0.1640625 - cb1_pq_d, 0.0) / (0.1640625 + 18.6875 * cb1_pq_d);\n"
         "} } }\n"
         "%s = pow(%s, vec3(1.0/0.1593017578125));\n",
         signal, signal, signal, signal, signal);
}

static void cb1_pq_oetf(pl_shader sh, const char *signal)
{
    GLSL("{\n"
         "vec3 v = pow(max(%s, 0.0), vec3(0.1593017578125));\n"
         "v = vec3(1.0) - 0.1640625 * (vec3(1.0) - v) / (vec3(1.0) + 18.6875 * v);\n"
         "vec3 v2=v*v, v4=v2*v2, v8=v4*v4, v16=v8*v8, v32=v16*v16, v64=v32*v32;\n"
         "%s = ((v64*v8)*v4)*v2*pow(v, vec3(0.84375));\n"
         "}\n", signal, signal);
}

static void cb1_colour_dense_eotf(pl_shader sh, bool stable)
{
    if (stable) {
        cb1_pq_eotf(sh,"color.rgb");
    } else {
        GLSL("color.rgb = pow(max(color.rgb, 0.0), vec3(1.0/%f));   \n"
             "color.rgb = max(color.rgb - vec3(%f), 0.0)            \n"
             "             / (vec3(%f) - vec3(%f) * color.rgb);     \n"
             "color.rgb = pow(color.rgb, vec3(1.0/%f));             \n",
             PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1);
    }
}

static bool cb1_colour_lookup(pl_shader sh, const struct pl_cb1_dovi_processing *p,
                              bool encode)
{
    /* Public processing ABI: one 4096-entry table for each PQ direction. */
    if (!p || !(p->groups & 8)) return false;
    pl_tex texture = p->pq_texture[encode ? 1 : 0];
    if (!texture) return false;
    ident_t sample = sh_bind(sh, texture, PL_TEX_ADDRESS_CLAMP,
                            PL_TEX_SAMPLE_LINEAR, "cb1_colour_lut", NULL, NULL, NULL);
    const double domain[2][2] = {{0.02, 0.98}, {0.0000152587890625, 0.95}};
    if (!encode) GLSL("vec3 cb1_pq_source=color.rgb;bool cb1_decode_coarse=false;\n");
    GLSL("if(all(greaterThan(color.rgb,vec3("$"))) && all(lessThan(color.rgb,vec3("$")))){\n",
         SH_FLOAT(domain[encode][0]), SH_FLOAT(domain[encode][1]));
    GLSL(encode ? "vec3 cb1_pos=sqrt(sqrt(color.rgb));\n" :
                  "cb1_decode_coarse=true;vec3 cb1_pos=color.rgb;\n");
    GLSL("cb1_pos=(cb1_pos*4095.0+vec3(0.5))/4096.0;\ncolor.rgb=vec3(\n");
    const char *lanes[] = {"r", "g", "b"};
    for (int c = 0; c != 3; c++)
        GLSL("texture("$",vec2(cb1_pos.%s,0.5)).r%s\n", sample, lanes[c], c == 2 ? ");" : ",");
    GLSL("}else{\n");
    return true;
}


void pl_shader_set_alpha(pl_shader sh, struct pl_color_repr *repr,
                         enum pl_alpha_mode mode)
{
    bool src_has_alpha = repr->alpha == PL_ALPHA_INDEPENDENT ||
                         repr->alpha == PL_ALPHA_PREMULTIPLIED;
    bool dst_not_premul = mode == PL_ALPHA_INDEPENDENT ||
                          mode == PL_ALPHA_NONE;

    if (repr->alpha == PL_ALPHA_PREMULTIPLIED && dst_not_premul) {
        GLSL("if (color.a > 1e-6)               \n"
             "    color.rgb /= vec3(color.a);   \n");
        repr->alpha = PL_ALPHA_INDEPENDENT;
    }

    if (repr->alpha == PL_ALPHA_INDEPENDENT && mode == PL_ALPHA_PREMULTIPLIED) {
        GLSL("color.rgb *= vec3(color.a); \n");
        repr->alpha = PL_ALPHA_PREMULTIPLIED;
    }

    if (src_has_alpha && mode == PL_ALPHA_NONE) {
        GLSL("color.a = 1.0; \n");
        repr->alpha = PL_ALPHA_NONE;
    }
}

#ifdef PL_HAVE_DOVI
static inline void reshape_mmr(pl_shader sh, ident_t mmr, bool single,
                               int min_order, int max_order)
{
    if (single) {
        GLSL("const int mmr_idx = 0; \n");
    } else {
        GLSL("int mmr_idx = int(coeffs.y); \n");
    }

    assert(min_order <= max_order);
    if (min_order < max_order)
        GLSL("int order = int(coeffs.w); \n");

    GLSL("vec4 sigX;                            \n"
         "s = coeffs.x;                         \n"
         "sigX.xyz = sig.xxy * sig.yzz;         \n"
         "sigX.w = sigX.x * sig.z;              \n"
         "s += dot("$"[mmr_idx + 0].xyz, sig);  \n"
         "s += dot("$"[mmr_idx + 1], sigX);     \n",
         mmr, mmr);

    if (max_order >= 2) {
        if (min_order < 2)
            GLSL("if (order >= 2) { \n");

        GLSL("vec3 sig2 = sig * sig;                \n"
             "vec4 sigX2 = sigX * sigX;             \n"
             "s += dot("$"[mmr_idx + 2].xyz, sig2); \n"
             "s += dot("$"[mmr_idx + 3], sigX2);    \n",
             mmr, mmr);

        if (max_order == 3) {
            if (min_order < 3)
                GLSL("if (order >= 3) { \n");

            GLSL("s += dot("$"[mmr_idx + 4].xyz, sig2 * sig);   \n"
                 "s += dot("$"[mmr_idx + 5], sigX2 * sigX);     \n",
                 mmr, mmr);

            if (min_order < 3)
                GLSL("} \n");
        }

        if (min_order < 2)
            GLSL("} \n");
    }
}

static inline void reshape_poly(pl_shader sh)
{
    GLSL("s = (coeffs.z * s + coeffs.y) * s + coeffs.x; \n");
}

static bool reshape_univariate_mmr(pl_shader sh, const struct pl_reshape_data *comp,
                                  int channel, float low, float high)
{
    if (comp->num_pivots != 2 || comp->method[0] != 1 ||
        comp->mmr_order[0] < 1 || comp->mmr_order[0] > 3)
        return false;
    for (int order = 0; order < comp->mmr_order[0]; order++) {
        for (int term = 0; term < 7; term++) {
            if (term != channel && comp->mmr_coeffs[0][order][term] != 0.0f)
                return false;
        }
    }

    float values[4] = {comp->mmr_constant[0]};
    for (int order = 0; order < comp->mmr_order[0]; order++)
        values[order + 1] = comp->mmr_coeffs[0][order][channel];
    ident_t coeff = sh_var(sh, (struct pl_shader_var) {
        .var = pl_var_vec4("univariate_mmr"), .data = values,
    });
    float bounds[2] = {low, high};
    ident_t limits = sh_var(sh, (struct pl_shader_var) {
        .var = pl_var_vec2("univariate_bounds"), .data = bounds,
    });
    // Preserve order-by-order accumulation, not a Horner polynomial rewrite.
    GLSL("{ float x = sig[%d]; s = "$".x; s += "$".y * x; \n",
         channel, coeff, coeff);
    if (comp->mmr_order[0] >= 2)
        GLSL("float x2 = x * x; s += "$".z * x2; \n", coeff);
    if (comp->mmr_order[0] >= 3)
        GLSL("s += "$".w * (x2 * x); \n", coeff);
    GLSL("color[%d] = clamp(s, "$".x, "$".y); } \n", channel, limits, limits);
    return true;
}
#endif

void sh_dovi_compose_nlq(pl_shader sh, const struct pl_dovi_metadata *data,
                         ident_t el_signal)
{
#ifdef PL_HAVE_DOVI
    if (!data || !data->nlq_active)
        return;

    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    float offset[3], slope[3], threshold[3], hdr_max[3];
    for (int c = 0; c < 3; c++) {
        offset[c] = data->nlq[c].offset;
        slope[c] = data->nlq[c].deadzone_slope;
        threshold[c] = data->nlq[c].deadzone_threshold;
        hdr_max[c] = data->nlq[c].hdr_in_max;
    }

    ident_t off = sh_var(sh, (struct pl_shader_var) {
        .var  = pl_var_vec3("nlq_offset"),
        .data = offset,
    });
    ident_t slp = sh_var(sh, (struct pl_shader_var) {
        .var  = pl_var_vec3("nlq_slope"),
        .data = slope,
    });
    ident_t thr = sh_var(sh, (struct pl_shader_var) {
        .var  = pl_var_vec3("nlq_threshold"),
        .data = threshold,
    });
    ident_t mx = sh_var(sh, (struct pl_shader_var) {
        .var  = pl_var_vec3("nlq_max"),
        .data = hdr_max,
    });

    if (data->cb1_normalized) {
        // The mapper folds code scaling and the half-code correction into
        // these coefficients. Ignore cancellation noise around neutral.
        GLSL("{ vec3 el = "$"().rgb; \n"
             "vec3 centered = el - "$"; \n"
             "vec3 noise = 2.384185791015625e-7 * max(abs(el), abs("$")); \n"
             "centered = mix(centered, vec3(0.0), lessThanEqual(abs(centered), noise)); \n"
             "vec3 residual = sign(centered) * (abs(centered) * "$" + "$"); \n",
             el_signal, off, off, slp, thr);
        if (data->cb1_native_bounds)
            GLSL("residual = clamp(residual, -"$", "$"); \n", mx, mx);
        GLSL("color.rgb += residual; } \n");
    } else {
        // Upstream libplacebo receives integer-domain EL samples.
        GLSL("{ vec3 rr = round("$"().rgb - "$"); \n"
             "vec3 residual = sign(rr) * ((abs(rr) - 0.5) * "$" + "$"); \n"
             "color.rgb = clamp(color.rgb + clamp(residual, -"$", "$"), 0.0, 1.0); } \n",
             el_signal, off, slp, thr, mx, mx);
    }
#endif
}

/* Evaluate the processing ABI's axis tables and the remaining MMR cross terms.
 * Keep axis/order accumulation and clamping identical to the numerical contract. */
static bool cb1_reshape_texture(pl_shader sh, const struct pl_cb1_dovi_processing *p,
                               const struct pl_reshape_data *curve, int channel, ident_t texture,
                               float low, float high)
{
    if (!p || !texture) return false;
    unsigned component = 1u << channel;
    if (p->poly_components & component) {
        ident_t row = SH_FLOAT((channel * 3 + 0.5) / 9.0);
        ident_t lo = SH_FLOAT_DYN(low);
        ident_t hi = SH_FLOAT_DYN(high);
        GLSL("color[%d]=clamp(texture("$",vec2((sig[%d]*1023.0+0.5)/1024.0,"$")).r,"$","$");\n",
             channel, texture, channel, row, lo, hi);
        return true;
    }
    if (!(p->narrow_components & component)) return false;
    GLSL("s="$";\n", SH_FLOAT_DYN(curve->mmr_constant[0]));
    for (int axis = 0; axis != 3; axis++) {
        ident_t row = SH_FLOAT((channel * 3 + axis + 0.5) / 9.0);
        GLSL("s+=texture("$",vec2((sig[%d]*1023.0+0.5)/1024.0,"$")).r;\n", texture, axis, row);
    }
    GLSL("{vec4 cross1=vec4(sig.x*sig.y,sig.x*sig.z,sig.y*sig.z,sig.x*sig.y*sig.z);\n");
    const char *terms[] = {"cross1", "cross1*cross1", "cross1*cross1*cross1"};
    for (int order = 0; order < curve->mmr_order[0]; order++) {
        ident_t weights = sh_var(sh, (struct pl_shader_var){.var=pl_var_vec4("cb1_cross"),
            .data=&curve->mmr_coeffs[0][order][3]});
        GLSL("s+=dot("$",%s);\n", weights, terms[order]);
    }
    ident_t lo = SH_FLOAT_DYN(low);
    ident_t hi = SH_FLOAT_DYN(high);
    GLSL("color[%d]=clamp(s,"$","$");}\n", channel, lo, hi);
    return true;
}

static void dovi_reshape(pl_shader sh, const struct pl_dovi_metadata *data,
                         const struct pl_cb1_dovi_processing *processing)
{
#ifdef PL_HAVE_DOVI
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0) || !data)
        return;

    // Clamp every component to its own pivot range, also for the components
    // that the MMR mapping of another component reads
    float lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
    for (int c = 0; c < 3; c++) {
        const struct pl_reshape_data *comp = &data->comp[c];
        if (comp->num_pivots && (!data->cb1_normalized || data->cb1_native_bounds)) {
            lo[c] = comp->pivots[0];
            hi[c] = comp->pivots[comp->num_pivots - 1];
        }
    }

    sh_describe(sh, "reshaping");
    GLSL("// pl_shader_reshape                  \n"
         "{                                     \n"
         "vec3 sig;                             \n"
         "vec4 coeffs;                          \n"
         "float s;                              \n"
         "sig = clamp(color.rgb, "$", "$");     \n",
         sh_var(sh, (struct pl_shader_var) {
             .var  = pl_var_vec3("pivot_lo"),
             .data = lo,
         }),
         sh_var(sh, (struct pl_shader_var) {
             .var  = pl_var_vec3("pivot_hi"),
             .data = hi,
         }));

    float coeffs_data[8][4];
    float mmr_packed_data[8*6][4];
    ident_t mmr_lut=NULL_IDENT;
    if (processing && (processing->groups&3) && processing->mmr_texture &&
        (processing->narrow_components || processing->poly_components))
        mmr_lut=sh_bind(sh,processing->mmr_texture,PL_TEX_ADDRESS_CLAMP,
            PL_TEX_SAMPLE_LINEAR,"cb1_mmr",NULL,NULL,NULL);

    for (int c = 0; c < 3; c++) {
        const struct pl_reshape_data *comp = &data->comp[c];
        if (!comp->num_pivots)
            continue;

        pl_assert(comp->num_pivots >= 2 && comp->num_pivots <= 9);
        struct pl_reshape_data bounded;
        if(data->cb1_native_bounds){
            bounded=*comp;
            bounded.pivots[0]=0;
            bounded.pivots[bounded.num_pivots-1]=1;
            comp=&bounded;
        }
        struct pl_reshape_data compact;
        bool common_mmr = comp->num_pivots > 2 && comp->method[0] == 1;
        for (int i = 1; common_mmr && i < comp->num_pivots - 1; i++)
            common_mmr = comp->method[i] == 1 && comp->mmr_order[i] == comp->mmr_order[0] &&
                !memcmp(&comp->mmr_constant[i], &comp->mmr_constant[0], sizeof(float)) &&
                !memcmp(comp->mmr_coeffs[i], comp->mmr_coeffs[0], sizeof(comp->mmr_coeffs[0]));
        if (common_mmr) {
            // Identical intervals share coefficients and the original outer bounds.
            compact = *comp;
            compact.pivots[1] = comp->pivots[comp->num_pivots - 1];
            compact.num_pivots = 2;
            comp = &compact;
        }
        bool polynomial = comp->num_pivots > 2;
        for (int i = 0; polynomial && i < comp->num_pivots - 1; i++)
            polynomial = comp->method[i] == 0;
        if (polynomial) {
            compact = *comp;
            int segments = 1;
            for (int i = 1; i < comp->num_pivots - 1; i++) {
                // Adjacent bit-identical polynomials share one interval.
                if (!memcmp(comp->poly_coeffs[i], compact.poly_coeffs[segments - 1],
                            sizeof(comp->poly_coeffs[i])))
                    continue;
                compact.pivots[segments] = comp->pivots[i];
                memcpy(compact.poly_coeffs[segments], comp->poly_coeffs[i],
                       sizeof(comp->poly_coeffs[i]));
                segments++;
            }
            compact.pivots[segments] = comp->pivots[comp->num_pivots - 1];
            compact.num_pivots = segments + 1;
            comp = &compact;
        }
        // Identity segments need no coefficient selection or polynomial evaluation.
        bool identity = comp->pivots[0] == 0.0f &&
                        comp->pivots[comp->num_pivots - 1] == 1.0f;
        for (int i = 0; identity && i < comp->num_pivots - 1; i++) {
            identity = comp->method[i] == 0 &&
                       comp->poly_coeffs[i][0] == 0.0f &&
                       comp->poly_coeffs[i][1] == 1.0f &&
                       comp->poly_coeffs[i][2] == 0.0f;
        }
        if (identity) {
            GLSL("color[%d] = sig[%d]; \n", c, c);
            continue;
        }
        const bool cb1_output_bounds = data->cb1_normalized && !data->cb1_native_bounds;
        const float out_lo = cb1_output_bounds ? comp->pivots[0] : 0.0f;
        const float out_hi = cb1_output_bounds ? comp->pivots[comp->num_pivots - 1] : 1.0f;
        if (cb1_reshape_texture(sh, processing, comp, c, mmr_lut, out_lo, out_hi)) {
            continue;
        }
        if (reshape_univariate_mmr(sh, comp, c, out_lo, out_hi))
            continue;
        GLSL("s = sig[%d]; \n", c);

        // Prepare coefficients for GPU
        bool has_poly = false, has_mmr = false, mmr_single = true;
        int mmr_idx = 0, min_order = 3, max_order = 1;
        memset(coeffs_data, 0, sizeof(coeffs_data));
        for (int i = 0; i < comp->num_pivots - 1; i++) {
            switch (comp->method[i]) {
            case 0: // polynomial
                has_poly = true;
                coeffs_data[i][3] = 0.0; // order=0 signals polynomial
                for (int k = 0; k < 3; k++)
                    coeffs_data[i][k] = comp->poly_coeffs[i][k];
                break;

            case 1:
                min_order = PL_MIN(min_order, comp->mmr_order[i]);
                max_order = PL_MAX(max_order, comp->mmr_order[i]);
                mmr_single = !has_mmr;
                has_mmr = true;
                coeffs_data[i][3] = (float) comp->mmr_order[i];
                coeffs_data[i][0] = comp->mmr_constant[i];
                coeffs_data[i][1] = (float) mmr_idx;
                for (int j = 0; j < comp->mmr_order[i]; j++) {
                    // store weights per order as two packed vec4s
                    float *mmr = &mmr_packed_data[mmr_idx][0];
                    mmr[0] = comp->mmr_coeffs[i][j][0];
                    mmr[1] = comp->mmr_coeffs[i][j][1];
                    mmr[2] = comp->mmr_coeffs[i][j][2];
                    mmr[3] = 0.0; // unused
                    mmr[4] = comp->mmr_coeffs[i][j][3];
                    mmr[5] = comp->mmr_coeffs[i][j][4];
                    mmr[6] = comp->mmr_coeffs[i][j][5];
                    mmr[7] = comp->mmr_coeffs[i][j][6];
                    mmr_idx += 2;
                }
                break;

            default:
                pl_unreachable();
            }
        }

        if (comp->num_pivots > 2) {

            // Skip the (irrelevant) lower and upper bounds
            float pivots_data[7];
            memcpy(pivots_data, comp->pivots + 1,
                   (comp->num_pivots - 2) * sizeof(pivots_data[0]));

            // Fill the remainder with a quasi-infinite sentinel pivot
            for (int i = comp->num_pivots - 2; i < PL_ARRAY_SIZE(pivots_data); i++)
                pivots_data[i] = 1e9f;

            ident_t pivots = sh_var(sh, (struct pl_shader_var) {
                .data = pivots_data,
                .var = {
                    .name = "pivots",
                    .type = PL_VAR_FLOAT,
                    .dim_v = 1,
                    .dim_m = 1,
                    .dim_a = PL_ARRAY_SIZE(pivots_data),
                },
            });

            ident_t coeffs = sh_var(sh, (struct pl_shader_var) {
                .data = coeffs_data,
                .var = {
                    .name = "coeffs",
                    .type = PL_VAR_FLOAT,
                    .dim_v = 4,
                    .dim_m = 1,
                    .dim_a = PL_ARRAY_SIZE(coeffs_data),
                },
            });

            if (comp->num_pivots <= 4) {
                GLSL("coeffs = mix("$"[0], "$"[1], bvec4(s >= "$"[0])); \n",
                     coeffs, coeffs, pivots);
                if (comp->num_pivots == 4)
                    GLSL("coeffs = mix(coeffs, "$"[2], bvec4(s >= "$"[1])); \n",
                         coeffs, pivots);
            } else {
                // Select one segment with three comparisons instead of seven vec4 mixes.
                GLSL("{                                                \n"
                 "#define pivot(i) "$"[i]                          \n"
                 "int segment = int(s >= pivot(3)) * 4;             \n"
                 "segment += int(s >= pivot(segment + 1)) * 2;      \n"
                 "segment += int(s >= pivot(segment));              \n"
                 "coeffs = "$"[segment];                           \n"
                 "#undef pivot                                      \n"
                 "}                                                 \n",
                     pivots, coeffs);
            }

        } else {

            // No need for a single pivot, just set the coeffs directly
            GLSL("coeffs = "$"; \n", sh_var(sh, (struct pl_shader_var) {
                .var = pl_var_vec4("coeffs"),
                .data = coeffs_data,
            }));

        }

        ident_t mmr = NULL_IDENT;
        if (has_mmr) {
            mmr = sh_var(sh, (struct pl_shader_var) {
                .data = mmr_packed_data,
                .var = {
                    .name = "mmr",
                    .type = PL_VAR_FLOAT,
                    .dim_v = 4,
                    .dim_m = 1,
                    .dim_a = mmr_idx,
                },
            });
        }

        if (has_mmr && has_poly) {
            GLSL("if (coeffs.w == 0.0) { \n");
            reshape_poly(sh);
            GLSL("} else { \n");
            reshape_mmr(sh, mmr, mmr_single, min_order, max_order);
            GLSL("} \n");
        } else if (has_poly) {
            reshape_poly(sh);
        } else {
            assert(has_mmr);
            GLSL("{ \n");
            reshape_mmr(sh, mmr, mmr_single, min_order, max_order);
            GLSL("} \n");
        }

        GLSL("color[%d] = clamp(s, "$", "$"); \n", c,
             SH_FLOAT_DYN(out_lo), SH_FLOAT_DYN(out_hi));
    }

    GLSL("} \n");
#else
    SH_FAIL(sh, "libplacebo was compiled without support for dolbyvision reshaping");
#endif
}

void pl_shader_dovi_reshape(pl_shader sh, const struct pl_dovi_metadata *data)
{
    dovi_reshape(sh,data,NULL);
}

unsigned pl_cb1_processing_abi(void)
{
    return PL_CB1_PROCESSING_ABI;
}

unsigned pl_cb1_dovi_reference_abi(void)
{
    return PL_CB1_DOVI_REFERENCE_ABI;
}

void pl_shader_dovi_reconstruct(pl_shader sh, struct pl_color_repr *repr,
                                 pl_shader enhancement_layer)
{
    pl_shader_dovi_reconstruct_ex(sh, repr, enhancement_layer, NULL);
}

void pl_shader_dovi_reconstruct_ex(pl_shader sh, struct pl_color_repr *repr,
    pl_shader enhancement_layer, const struct pl_cb1_dovi_processing *processing)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    if (!repr || repr->sys != PL_COLOR_SYSTEM_DOLBYVISION || !repr->dovi) {
        SH_FAIL(sh, "DOVI reconstruction requires source representation and metadata");
        return;
    }
    float scale;
    if (repr->dovi->cb1_normalized) {
        scale = pl_color_repr_normalize(repr);
    } else {
        int depth;
        scale = pl_color_repr_code_scale(repr, &depth);
        scale = ldexpf(scale, -depth);
    }
    GLSL("color.rgb *= vec3("$"); \n", SH_FLOAT(scale));
    dovi_reshape(sh, repr->dovi, processing);
    if (enhancement_layer && repr->dovi->nlq_active) {
        ident_t el = sh_subpass(sh, enhancement_layer);
        if (!el) {
            SH_FAIL(sh, "Failed merging the enhancement layer shader");
            return;
        }
        sh_dovi_compose_nlq(sh, repr->dovi, el);
    }
}

void pl_shader_decode_color_ex(pl_shader sh,
                               const struct pl_color_decode_args *args)
{
    struct pl_color_repr *repr = args->repr;
    const struct pl_color_adjustment *params = args->color_adjustment;
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    sh_describe(sh, "color decoding");
    GLSL("// pl_shader_decode_color \n"
         "{ \n");
    if (repr->sys == PL_COLOR_SYSTEM_DOLBYVISION)
        pl_shader_dovi_reconstruct_ex(sh, repr, args->enhancement_layer, args->cb1_processing);

    enum pl_color_system orig_sys = repr->sys;
    float code_origin[3];
    pl_transform3x3 tr = pl_color_repr_decode_origin(repr, pl_color_repr_decode_params(
        .adjustment = params,
        .primaries  = args->primaries,
    ), code_origin);

    if (memcmp(&tr, &pl_transform3x3_identity, sizeof(tr))) {
        ident_t cmat = sh_var(sh, (struct pl_shader_var) {
            .var  = pl_var_mat3("cmat"),
            .data = PL_TRANSPOSE_3X3(tr.mat.m),
        });

#ifdef PL_HAVE_DOVI
        // Subtract the code origins before multiplication. Folding them into
        // a per-row offset loses the common grey axis by cancellation.
        if (orig_sys == PL_COLOR_SYSTEM_DOLBYVISION && repr->dovi->cb1_canonical_rgb &&
            (!params || !memcmp(params, &pl_color_adjustment_neutral, sizeof(*params)))) {
            ident_t origin = sh_var(sh, (struct pl_shader_var) {
                .var = pl_var_vec3("dovi_origin"),
                .data = code_origin,
            });
            GLSL("color.rgb = "$" * (color.rgb - "$"); \n", cmat, origin);
        } else
#endif
        {
            ident_t cmat_c = sh_var(sh, (struct pl_shader_var) {
                .var  = pl_var_vec3("cmat_c"),
                .data = tr.c,
            });

            GLSL("color.rgb = "$" * color.rgb + "$"; \n", cmat, cmat_c);
        }
    }

    switch (orig_sys) {
    case PL_COLOR_SYSTEM_BT_2020_C:
        // Conversion for C'rcY'cC'bc via the BT.2020 CL system:
        // C'bc = (B'-Y'c) / 1.9404  | C'bc <= 0
        //      = (B'-Y'c) / 1.5816  | C'bc >  0
        //
        // C'rc = (R'-Y'c) / 1.7184  | C'rc <= 0
        //      = (R'-Y'c) / 0.9936  | C'rc >  0
        //
        // as per the BT.2020 specification, table 4. This is a non-linear
        // transformation because (constant) luminance receives non-equal
        // contributions from the three different channels.
        GLSL("// constant luminance conversion                              \n"
             "color.br = color.br * mix(vec2(1.5816, 0.9936),               \n"
             "                          vec2(1.9404, 1.7184),               \n"
             "                          lessThanEqual(color.br, vec2(0.0))) \n"
             "           + color.gg;                                        \n");
        // Expand channels to camera-linear light. This shader currently just
        // assumes everything uses the BT.2020 12-bit gamma function, since the
        // difference between 10 and 12-bit is negligible for anything other
        // than 12-bit content.
        GLSL("vec3 lin = mix(color.rgb * vec3(1.0/4.5),                        \n"
             "                pow((color.rgb + vec3(0.0993))*vec3(1.0/1.0993), \n"
             "                    vec3(1.0/0.45)),                             \n"
             "                lessThanEqual(vec3(0.08145), color.rgb));        \n");
        // Calculate the green channel from the expanded RYcB, and recompress to G'
        // The BT.2020 specification says Yc = 0.2627*R + 0.6780*G + 0.0593*B
        GLSL("color.g = (lin.g - 0.2627*lin.r - 0.0593*lin.b)*1.0/0.6780;   \n"
             "color.g = mix(color.g * 4.5,                                  \n"
             "              1.0993 * pow(color.g, 0.45) - 0.0993,           \n"
             "              0.0181 <= color.g);                             \n");
        break;

    case PL_COLOR_SYSTEM_BT_2100_PQ:;
        // Conversion process from the spec:
        //
        // 1. L'M'S' = cmat * ICtCp
        // 2. LMS = linearize(L'M'S')  (EOTF for PQ, inverse OETF for HLG)
        // 3. RGB = lms2rgb * LMS
        //
        // After this we need to invert step 2 to arrive at non-linear RGB.
        // (It's important we keep the transfer function conversion separate
        // from the color system decoding, so we have to partially undo our
        // work here even though we will end up linearizing later on anyway)

        GLSL(// PQ EOTF
             "color.rgb = pow(max(color.rgb, 0.0), vec3(1.0/%f));           \n"
             "color.rgb = max(color.rgb - vec3(%f), 0.0)                    \n"
             "             / (vec3(%f) - vec3(%f) * color.rgb);             \n"
             "color.rgb = pow(color.rgb, vec3(1.0/%f));                     \n"
             // LMS matrix
             "color.rgb = mat3( 3.43661, -0.79133, -0.0259499,              \n"
             "                 -2.50645,  1.98360, -0.0989137,              \n"
             "                  0.06984, -0.192271, 1.12486) * color.rgb;   \n"
             // PQ OETF
             "color.rgb = pow(max(color.rgb, 0.0), vec3(%f));               \n"
             "color.rgb = (vec3(%f) + vec3(%f) * color.rgb)                 \n"
             "             / (vec3(1.0) + vec3(%f) * color.rgb);            \n"
             "color.rgb = pow(color.rgb, vec3(%f));                         \n",
             PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1,
             PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2);
        break;

    case PL_COLOR_SYSTEM_BT_2100_HLG:
        GLSL(// HLG OETF^-1
             "color.rgb = mix(vec3(4.0) * color.rgb * color.rgb,                \n"
             "                exp((color.rgb - vec3(%f)) * vec3(1.0/%f))        \n"
             "                    + vec3(%f),                                   \n"
             "                lessThan(vec3(0.5), color.rgb));                  \n"
             // LMS matrix
             "color.rgb = mat3( 3.43661, -0.79133, -0.0259499,                  \n"
             "                 -2.50645,  1.98360, -0.0989137,                  \n"
             "                  0.06984, -0.192271, 1.12486) * color.rgb;       \n"
            // HLG OETF
             "color.rgb = mix(vec3(0.5) * sqrt(color.rgb),                      \n"
             "                vec3(%f) * log(color.rgb - vec3(%f)) + vec3(%f),  \n"
             "                lessThan(vec3(1.0), color.rgb));                  \n",
             HLG_C, HLG_A, HLG_B,
             HLG_A, HLG_B, HLG_C);
        break;

    case PL_COLOR_SYSTEM_DOLBYVISION:;
#ifdef PL_HAVE_DOVI
        // Dolby Vision always outputs BT.2020-referred HPE LMS, so hard-code
        // the inverse LMS->RGB matrix corresponding to this color space.
        pl_matrix3x3 dovi_lms2rgb = {{
            { 3.06441879, -2.16597676,  0.10155818},
            {-0.65612108,  1.78554118, -0.12943749},
            { 0.01736321, -0.04725154,  1.03004253},
        }};

        // The inverse of the matching quantized forward matrix gives
        // identity. An independently rounded HPE inverse introduces a tint.
        if (repr->dovi->cb1_canonical_rgb)
            dovi_lms2rgb = pl_matrix3x3_identity;
        else
            pl_matrix3x3_mul(&dovi_lms2rgb, &repr->dovi->linear);
        ident_t mat = sh_var(sh, (struct pl_shader_var) {
            .var = pl_var_mat3("lms2rgb"),
            .data = PL_TRANSPOSE_3X3(dovi_lms2rgb.m),
        });

        // PQ EOTF
        // Chroma reconstruction can overshoot the signal domain. Bound
        // nonlinear components before LMS mixing, preserving linear headroom.
        if (!repr->dovi->cb1_normalized || repr->dovi->cb1_signal_pq)
            GLSL("color.rgb = clamp(color.rgb, 0.0, 1.0); \n");
        bool coarse_decode=cb1_colour_lookup(sh,args->cb1_processing,false);
        // A matched RPU matrix leaves the original PQ codes intact. Avoid
        // losing their low bits in the near-unity root before linear RGB.
        const bool stable_decode = SH_PARAMS(sh).cb1_stable_pq ||
            (args->cb1_dovi_linear && repr->dovi->cb1_canonical_rgb);
        cb1_colour_dense_eotf(sh, stable_decode);
        if (coarse_decode) GLSL("}\n");
        // LMS matrix
        GLSL("color.rgb = "$" * color.rgb; \n", mat);
        if (coarse_decode) {
            /* Cancellation before PQ encoding amplifies small linear errors. */
            GLSL("if(cb1_decode_coarse && any(lessThan(color.rgb,vec3(0.001)))) {\n"
                 "color.rgb=cb1_pq_source;\n");
            cb1_colour_dense_eotf(sh, stable_decode);
            GLSL("color.rgb = "$" * color.rgb;\n}\n",mat);
        }
        if (args->cb1_dovi_linear) {
            // Match pl_shader_linearize(PQ): 203-nit-relative linear RGB.
            GLSL("color.rgb = max(color.rgb, 0.0) * vec3(%f); \n",
                 10000.0 / PL_COLOR_SDR_WHITE);
        } else {
            // PQ OETF
            bool coarse_encode=cb1_colour_lookup(sh,args->cb1_processing,true);
            if (SH_PARAMS(sh).cb1_stable_pq) {
                cb1_pq_oetf(sh, "color.rgb");
            } else {
                GLSL("color.rgb = pow(max(color.rgb, 0.0), vec3(%f));       \n"
                     "color.rgb = (vec3(%f) + vec3(%f) * color.rgb)         \n"
                     "             / (vec3(1.0) + vec3(%f) * color.rgb);    \n"
                     "color.rgb = pow(color.rgb, vec3(%f));                 \n",
                     PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2);
            }
            if (coarse_encode) GLSL("}\n");
        }
        break;
#else
        SH_FAIL(sh, "libplacebo was compiled without support for dolbyvision reshaping");
        return;
#endif

    case PL_COLOR_SYSTEM_UNKNOWN:
    case PL_COLOR_SYSTEM_RGB:
    case PL_COLOR_SYSTEM_XYZ:
    case PL_COLOR_SYSTEM_BT_601:
    case PL_COLOR_SYSTEM_BT_709:
    case PL_COLOR_SYSTEM_SMPTE_240M:
    case PL_COLOR_SYSTEM_BT_2020_NC:
    case PL_COLOR_SYSTEM_YCGCO:
    case PL_COLOR_SYSTEM_YCGCO_RE:
    case PL_COLOR_SYSTEM_YCGCO_RO:
        break; // no special post-processing needed

    case PL_COLOR_SYSTEM_COUNT:
        pl_unreachable();
    }

    // Gamma adjustment. Doing this here (in non-linear light) is technically
    // somewhat wrong, but this is just an aesthetic parameter and not really
    // meant for colorimetric precision, so we don't care too much.
    if (params && params->gamma == 0) {
        // Avoid division by zero
        GLSL("color.rgb = vec3(0.0); \n");
    } else if (params && params->gamma != 1) {
        ident_t gamma = sh_var(sh, (struct pl_shader_var) {
            .var = pl_var_float("gamma"),
            .data = &(float){ 1 / params->gamma },
        });
        GLSL("color.rgb = pow(max(color.rgb, vec3(0.0)), vec3("$")); \n", gamma);
    }

    pl_shader_set_alpha(sh, repr, PL_ALPHA_INDEPENDENT);
    GLSL("}\n");
}

void pl_shader_decode_color(pl_shader sh, struct pl_color_repr *repr,
                            const struct pl_color_adjustment *params)
{
    pl_shader_decode_color_ex(sh, pl_color_decode_args(
        .repr             = repr,
        .color_adjustment = params,
    ));
}

void pl_shader_encode_color(pl_shader sh, const struct pl_color_repr *repr)
{
    pl_shader_encode_color_ex(sh, pl_color_encode_args( .repr = repr ));
}

void pl_shader_encode_color_ex(pl_shader sh, const struct pl_color_encode_args *args)
{
    const struct pl_color_repr *repr = args->repr;
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    sh_describe(sh, "color encoding");
    GLSL("// pl_shader_encode_color \n"
         "{ \n");

    if (repr->alpha == PL_ALPHA_PREMULTIPLIED)
        GLSL("color.rgb *= vec3(color.a); \n");

    switch (repr->sys) {
    case PL_COLOR_SYSTEM_BT_2020_C:
        // Expand R'G'B' to RGB
        GLSL("vec3 lin = mix(color.rgb * vec3(1.0/4.5),                        \n"
             "                pow((color.rgb + vec3(0.0993))*vec3(1.0/1.0993), \n"
             "                    vec3(1.0/0.45)),                             \n"
             "                lessThanEqual(vec3(0.08145), color.rgb));        \n");

        // Compute Yc from RGB and compress to R'Y'cB'
        GLSL("color.g = dot(vec3(0.2627, 0.6780, 0.0593), lin);     \n"
             "color.g = mix(color.g * 4.5,                          \n"
             "              1.0993 * pow(color.g, 0.45) - 0.0993,   \n"
             "              0.0181 <= color.g);                     \n");

        // Compute C'bc and C'rc into color.br
        GLSL("color.br = color.br - color.gg;                       \n"
             "color.br *= mix(vec2(1.0/1.5816, 1.0/0.9936),         \n"
             "                vec2(1.0/1.9404, 1.0/1.7184),         \n"
             "                lessThanEqual(color.br, vec2(0.0)));  \n");
        break;

    case PL_COLOR_SYSTEM_BT_2100_PQ:;
        GLSL("color.rgb = pow(max(color.rgb, 0.0), vec3(1.0/%f));           \n"
             "color.rgb = max(color.rgb - vec3(%f), 0.0)                    \n"
             "             / (vec3(%f) - vec3(%f) * color.rgb);             \n"
             "color.rgb = pow(color.rgb, vec3(1.0/%f));                     \n"
             "color.rgb = mat3(0.412109, 0.166748, 0.024170,                \n"
             "                 0.523925, 0.720459, 0.075440,                \n"
             "                 0.063965, 0.112793, 0.900394) * color.rgb;   \n"
             "color.rgb = pow(color.rgb, vec3(%f));                         \n"
             "color.rgb = (vec3(%f) + vec3(%f) * color.rgb)                 \n"
             "             / (vec3(1.0) + vec3(%f) * color.rgb);            \n"
             "color.rgb = pow(color.rgb, vec3(%f));                         \n",
             PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1,
             PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2);
        break;

    case PL_COLOR_SYSTEM_BT_2100_HLG:
        GLSL("color.rgb = mix(vec3(4.0) * color.rgb * color.rgb,                \n"
             "                exp((color.rgb - vec3(%f)) * vec3(1.0/%f))        \n"
             "                    + vec3(%f),                                   \n"
             "                lessThan(vec3(0.5), color.rgb));                  \n"
             "color.rgb = mat3(0.412109, 0.166748, 0.024170,                    \n"
             "                 0.523925, 0.720459, 0.075440,                    \n"
             "                 0.063965, 0.112793, 0.900394) * color.rgb;       \n"
             "color.rgb = mix(vec3(0.5) * sqrt(color.rgb),                      \n"
             "                vec3(%f) * log(color.rgb - vec3(%f)) + vec3(%f),  \n"
             "                lessThan(vec3(1.0), color.rgb));                  \n",
             HLG_C, HLG_A, HLG_B,
             HLG_A, HLG_B, HLG_C);
        break;

    case PL_COLOR_SYSTEM_DOLBYVISION:
        SH_FAIL(sh, "Cannot un-apply dolbyvision yet (no inverse reshaping)!");
        return;

    case PL_COLOR_SYSTEM_UNKNOWN:
    case PL_COLOR_SYSTEM_RGB:
    case PL_COLOR_SYSTEM_XYZ:
    case PL_COLOR_SYSTEM_BT_601:
    case PL_COLOR_SYSTEM_BT_709:
    case PL_COLOR_SYSTEM_SMPTE_240M:
    case PL_COLOR_SYSTEM_BT_2020_NC:
    case PL_COLOR_SYSTEM_YCGCO:
    case PL_COLOR_SYSTEM_YCGCO_RE:
    case PL_COLOR_SYSTEM_YCGCO_RO:
        break; // no special pre-processing needed

    case PL_COLOR_SYSTEM_COUNT:
        pl_unreachable();
    }

    // Since this is a relatively rare operation, bypass it as much as possible
    bool skip = true;
    skip &= PL_DEF(repr->sys, PL_COLOR_SYSTEM_RGB) == PL_COLOR_SYSTEM_RGB;
    skip &= PL_DEF(repr->levels, PL_COLOR_LEVELS_FULL) == PL_COLOR_LEVELS_FULL;
    skip &= !repr->bits.sample_depth || !repr->bits.color_depth ||
             repr->bits.sample_depth == repr->bits.color_depth;
    skip &= !repr->bits.bit_shift;

    if (!skip) {
        struct pl_color_repr copy = *repr;
        pl_transform3x3 tr = pl_color_repr_decode_ex(&copy, pl_color_repr_decode_params(
            .primaries = args->primaries,
        ));
        pl_transform3x3_invert(&tr);

        // Inverting the decode matrix can put video black one ULP below its
        // integer code. Encode unshifted RGB directly from the legal range.
        const int depth = PL_DEF(repr->bits.sample_depth, repr->bits.color_depth);
        if (repr->sys == PL_COLOR_SYSTEM_RGB && repr->levels == PL_COLOR_LEVELS_LIMITED &&
            depth >= 8 && depth <= 16 && !repr->bits.bit_shift &&
            PL_DEF(repr->bits.color_depth, depth) == depth) {
            const float unit = (float) (1u << (depth - 8)) / ((1u << depth) - 1);
            for (int c = 0; c < 3; c++) {
                tr.mat.m[c][c] = 219 * unit;
                tr.c[c] = 16 * unit;
            }
        }

        ident_t cmat = sh_var(sh, (struct pl_shader_var) {
            .var  = pl_var_mat3("cmat"),
            .data = PL_TRANSPOSE_3X3(tr.mat.m),
        });

        ident_t cmat_c = sh_var(sh, (struct pl_shader_var) {
            .var  = pl_var_vec3("cmat_c"),
            .data = tr.c,
        });

        GLSL("color.rgb = "$" * color.rgb + "$"; \n", cmat, cmat_c);
    }

    GLSL("}\n");
}

static ident_t sh_luma_coeffs(pl_shader sh, const struct pl_raw_primaries *prim)
{
    pl_matrix3x3 rgb2xyz;
    rgb2xyz = pl_get_rgb2xyz_matrix(prim);

    // Cannot use `const vec3` because SH_FLOAT might not be a compile-time constant
    ident_t coeffs = sh_fresh(sh, "luma_coeffs");
    GLSLH("#define "$" vec3("$", "$", "$") \n", coeffs,
          SH_FLOAT(rgb2xyz.m[1][0]), // RGB->Y vector
          SH_FLOAT(rgb2xyz.m[1][1]),
          SH_FLOAT(rgb2xyz.m[1][2]));
    return coeffs;
}

void pl_shader_linearize(pl_shader sh, const struct pl_color_space *csp)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    if (csp->transfer == PL_COLOR_TRC_LINEAR)
        return;

    float csp_min, csp_max;
    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = csp,
        .metadata   = PL_HDR_METADATA_HDR10,
        .scaling    = PL_HDR_NORM,
        .out_min    = &csp_min,
        .out_max    = &csp_max,
    ));

    csp_min = pl_signal_black(csp_min, PL_HDR_NORM);

    // Note that this clamp may technically violate the definition of
    // ITU-R BT.2100, which allows for sub-blacks and super-whites to be
    // displayed on the display where such would be possible. That said, the
    // problem is that not all gamma curves are well-defined on the values
    // outside this range, so we ignore it and just clamp anyway for sanity.
    GLSL("// pl_shader_linearize \n");
    if (csp->transfer != PL_COLOR_TRC_SCRGB)
        GLSL("color.rgb = max(color.rgb, 0.0); \n");

    switch (csp->transfer) {
    case PL_COLOR_TRC_SRGB:
        GLSL("color.rgb = mix(color.rgb * vec3(1.0/12.92),               \n"
             "                pow((color.rgb + vec3(0.055))/vec3(1.055), \n"
             "                    vec3(2.4)),                            \n"
             "                lessThan(vec3(0.04045), color.rgb));       \n");
        goto scale_out;
    case PL_COLOR_TRC_BT_1886: {
        const float lb = powf(csp_min, 1/2.4f);
        const float lw = powf(csp_max, 1/2.4f);
        const float a = powf(lw - lb, 2.4f);
        const float b = lb / (lw - lb);
        GLSL("color.rgb = "$" * pow(color.rgb + vec3("$"), vec3(2.4)); \n",
             SH_FLOAT(a), SH_FLOAT(b));
        return;
    }
    case PL_COLOR_TRC_GAMMA18:
        GLSL("color.rgb = pow(color.rgb, vec3(1.8));\n");
        goto scale_out;
    case PL_COLOR_TRC_GAMMA20:
        GLSL("color.rgb = pow(color.rgb, vec3(2.0));\n");
        goto scale_out;
    case PL_COLOR_TRC_UNKNOWN:
    case PL_COLOR_TRC_GAMMA22:
        GLSL("color.rgb = pow(color.rgb, vec3(2.2));\n");
        goto scale_out;
    case PL_COLOR_TRC_GAMMA24:
        GLSL("color.rgb = pow(color.rgb, vec3(2.4));\n");
        goto scale_out;
    case PL_COLOR_TRC_GAMMA26:
        GLSL("color.rgb = pow(color.rgb, vec3(2.6));\n");
        goto scale_out;
    case PL_COLOR_TRC_GAMMA28:
        GLSL("color.rgb = pow(color.rgb, vec3(2.8));\n");
        goto scale_out;
    case PL_COLOR_TRC_PRO_PHOTO:
        GLSL("color.rgb = mix(color.rgb * vec3(1.0/16.0),              \n"
             "                pow(color.rgb, vec3(1.8)),               \n"
             "                lessThan(vec3(0.03125), color.rgb));     \n");
        goto scale_out;
    case PL_COLOR_TRC_ST428:
        GLSL("color.rgb = vec3(52.37/48.0) * pow(color.rgb, vec3(2.6));\n");
        goto scale_out;
    case PL_COLOR_TRC_PQ:
        if (SH_PARAMS(sh).cb1_stable_pq) {
            cb1_pq_eotf(sh, "color.rgb");
            GLSL("color.rgb *= vec3(%f);\n", 10000.0 / PL_COLOR_SDR_WHITE);
            return;
        }
        GLSL("color.rgb = pow(min(color.rgb, 1.0), vec3(1.0/%f)); \n"
             "color.rgb = max(color.rgb - vec3(%f), 0.0)        \n"
             "             / (vec3(%f) - vec3(%f) * color.rgb); \n"
             "color.rgb = pow(color.rgb, vec3(1.0/%f));         \n"
             // PQ's output range is 0-10000, but we need it to be relative to
             // to PL_COLOR_SDR_WHITE instead, so rescale
             "color.rgb *= vec3(%f);                            \n",
             PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1, 10000.0 / PL_COLOR_SDR_WHITE);
        return;
    case PL_COLOR_TRC_HLG: {
        const float y = 1.2f * powf(1.111f, log2f(csp_max / HLG_REF));
        const float b = sqrtf(3 * powf(csp_min / csp_max, 1 / y));
        // OETF^-1
        GLSL("color.rgb = "$" * color.rgb + vec3("$");                  \n"
             "color.rgb = mix(vec3(4.0) * color.rgb * color.rgb,        \n"
             "                exp((color.rgb - vec3(%f)) * vec3(1.0/%f))\n"
             "                    + vec3(%f),                           \n"
             "                lessThan(vec3(0.5), color.rgb));          \n",
             SH_FLOAT(1 - b), SH_FLOAT(b),
             HLG_C, HLG_A, HLG_B);
        // OOTF
        GLSL("color.rgb *= 1.0 / 12.0;                                      \n"
             "color.rgb *= "$" * pow(max(dot("$", color.rgb), 0.0), "$");   \n",
             SH_FLOAT(csp_max),
             sh_luma_coeffs(sh, pl_raw_primaries_get(csp->primaries)),
             SH_FLOAT(y - 1));
        return;
    }
    case PL_COLOR_TRC_V_LOG:
        GLSL("color.rgb = mix((color.rgb - vec3(0.125)) * vec3(1.0/5.6), \n"
             "    pow(vec3(10.0), (color.rgb - vec3(%f)) * vec3(1.0/%f)) \n"
             "              - vec3(%f),                                  \n"
             "    lessThanEqual(vec3(0.181), color.rgb));                \n",
             VLOG_D, VLOG_C, VLOG_B);
        return;
    case PL_COLOR_TRC_S_LOG1:
        GLSL("color.rgb = pow(vec3(10.0), (color.rgb - vec3(%f)) * vec3(1.0/%f)) \n"
             "            - vec3(%f);                                            \n",
             SLOG_C, SLOG_A, SLOG_B);
        return;
    case PL_COLOR_TRC_S_LOG2:
        GLSL("color.rgb = mix((color.rgb - vec3(%f)) * vec3(1.0/%f),      \n"
             "    (pow(vec3(10.0), (color.rgb - vec3(%f)) * vec3(1.0/%f)) \n"
             "              - vec3(%f)) * vec3(1.0/%f),                   \n"
             "    lessThanEqual(vec3(%f), color.rgb));                    \n",
             SLOG_Q, SLOG_P, SLOG_C, SLOG_A, SLOG_B, SLOG_K2, SLOG_Q);
        return;
    case PL_COLOR_TRC_SCRGB:
        GLSL("color.rgb *= vec3(%f); \n",
             PL_COLOR_SCRGB_WHITE / PL_COLOR_SDR_WHITE);
        return;
    case PL_COLOR_TRC_LINEAR:
    case PL_COLOR_TRC_COUNT:
        break;
    }

    pl_unreachable();

scale_out:
    if (csp_max != 1 || csp_min != 0) {
        GLSL("color.rgb = "$" * color.rgb + vec3("$"); \n",
             SH_FLOAT(csp_max - csp_min), SH_FLOAT(csp_min));
    }
}

void pl_shader_delinearize(pl_shader sh, const struct pl_color_space *csp)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    if (csp->transfer == PL_COLOR_TRC_LINEAR)
        return;

    float csp_min, csp_max;
    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = csp,
        .metadata   = PL_HDR_METADATA_HDR10,
        .scaling    = PL_HDR_NORM,
        .out_min    = &csp_min,
        .out_max    = &csp_max,
    ));

    csp_min = pl_signal_black(csp_min, PL_HDR_NORM);

    GLSL("// pl_shader_delinearize \n");
    if (pl_color_space_is_black_scaled(csp) &&
        csp->transfer != PL_COLOR_TRC_HLG &&
        (csp_max != 1 || csp_min != 0))
    {
        if (csp_min > 0 && (csp->transfer == PL_COLOR_TRC_GAMMA22 ||
                            csp->transfer == PL_COLOR_TRC_GAMMA24)) {
            GLSL("color.rgb = (color.rgb - vec3("$")) * "$"; \n",
                 SH_FLOAT(csp_min), SH_FLOAT(1 / (csp_max - csp_min)));
        } else {
            GLSL("color.rgb = "$" * color.rgb + vec3("$"); \n",
                 SH_FLOAT(1 / (csp_max - csp_min)),
                 SH_FLOAT(-csp_min / (csp_max - csp_min)));
        }
    }

    if (csp->transfer != PL_COLOR_TRC_SCRGB)
        GLSL("color.rgb = max(color.rgb, 0.0); \n");

    switch (csp->transfer) {
    case PL_COLOR_TRC_SRGB:
        GLSL("color.rgb = mix(color.rgb * vec3(12.92),                        \n"
             "                vec3(1.055) * pow(color.rgb, vec3(1.0/2.4))     \n"
             "                    - vec3(0.055),                              \n"
             "                lessThanEqual(vec3(0.0031308), color.rgb));     \n");
        return;
    case PL_COLOR_TRC_BT_1886: {
        const float lb = powf(csp_min, 1/2.4f);
        const float lw = powf(csp_max, 1/2.4f);
        const float a = powf(lw - lb, 2.4f);
        const float b = lb / (lw - lb);
        GLSL("color.rgb = pow("$" * color.rgb, vec3(1.0/2.4)) - vec3("$"); \n",
             SH_FLOAT(1.0 / a), SH_FLOAT(b));
        return;
    }
    case PL_COLOR_TRC_GAMMA18:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/1.8));\n");
        return;
    case PL_COLOR_TRC_GAMMA20:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/2.0));\n");
        return;
    case PL_COLOR_TRC_UNKNOWN:
    case PL_COLOR_TRC_GAMMA22:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/2.2));\n");
        return;
    case PL_COLOR_TRC_GAMMA24:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/2.4));\n");
        return;
    case PL_COLOR_TRC_GAMMA26:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/2.6));\n");
        return;
    case PL_COLOR_TRC_GAMMA28:
        GLSL("color.rgb = pow(color.rgb, vec3(1.0/2.8));\n");
        return;
    case PL_COLOR_TRC_ST428:
        GLSL("color.rgb = pow(color.rgb * vec3(48.0/52.37), vec3(1.0/2.6));\n");
        return;
    case PL_COLOR_TRC_PRO_PHOTO:
        GLSL("color.rgb = mix(color.rgb * vec3(16.0),                        \n"
             "                pow(color.rgb, vec3(1.0/1.8)),                 \n"
             "                lessThanEqual(vec3(0.001953), color.rgb));     \n");
        return;
    case PL_COLOR_TRC_PQ:
        if (SH_PARAMS(sh).cb1_stable_pq) {
            GLSL("color.rgb *= vec3(1.0/%f);\n", 10000 / PL_COLOR_SDR_WHITE);
            cb1_pq_oetf(sh, "color.rgb");
            return;
        }
        GLSL("color.rgb *= vec3(1.0/%f);                         \n"
             "color.rgb = pow(color.rgb, vec3(%f));              \n"
             "color.rgb = (vec3(%f) + vec3(%f) * color.rgb)      \n"
             "             / (vec3(1.0) + vec3(%f) * color.rgb); \n"
             "color.rgb = pow(color.rgb, vec3(%f));              \n",
             10000 / PL_COLOR_SDR_WHITE, PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2);
        return;
    case PL_COLOR_TRC_HLG: {
        const float y = 1.2f * powf(1.111f, log2f(csp_max / HLG_REF));
        const float b = sqrtf(3 * powf(csp_min / csp_max, 1 / y));
        // OOTF^-1
        GLSL("color.rgb *= 1.0 / "$";                                       \n"
             "color.rgb *= 12.0 * pow(max(1e-6, dot("$", color.rgb)), "$"); \n",
             SH_FLOAT(csp_max),
             sh_luma_coeffs(sh, pl_raw_primaries_get(csp->primaries)),
             SH_FLOAT((1 - y) / y));
        // OETF
        GLSL("color.rgb = mix(vec3(0.5) * sqrt(color.rgb),                      \n"
             "                vec3(%f) * log(color.rgb - vec3(%f)) + vec3(%f),  \n"
             "                lessThan(vec3(1.0), color.rgb));                  \n"
             "color.rgb = "$" * color.rgb + vec3("$");                          \n",
             HLG_A, HLG_B, HLG_C,
             SH_FLOAT(1 / (1 - b)), SH_FLOAT(-b / (1 - b)));
        return;
    }
    case PL_COLOR_TRC_V_LOG:
        GLSL("color.rgb = mix(vec3(5.6) * color.rgb + vec3(0.125),       \n"
             "                vec3(%f) * log(color.rgb + vec3(%f))       \n"
             "                    + vec3(%f),                            \n"
             "                lessThanEqual(vec3(0.01), color.rgb));     \n",
             VLOG_C / M_LN10, VLOG_B, VLOG_D);
        return;
    case PL_COLOR_TRC_S_LOG1:
        GLSL("color.rgb = vec3(%f) * log(color.rgb + vec3(%f)) + vec3(%f);\n",
             SLOG_A / M_LN10, SLOG_B, SLOG_C);
        return;
    case PL_COLOR_TRC_S_LOG2:
        GLSL("color.rgb = mix(vec3(%f) * color.rgb + vec3(%f),                \n"
             "                vec3(%f) * log(vec3(%f) * color.rgb + vec3(%f)) \n"
             "                    + vec3(%f),                                 \n"
             "                lessThanEqual(vec3(0.0), color.rgb));           \n",
             SLOG_P, SLOG_Q, SLOG_A / M_LN10, SLOG_K2, SLOG_B, SLOG_C);
        return;
    case PL_COLOR_TRC_SCRGB:
        GLSL("color.rgb *= vec3(%f); \n",
             PL_COLOR_SDR_WHITE / PL_COLOR_SCRGB_WHITE);
        return;
    case PL_COLOR_TRC_LINEAR:
    case PL_COLOR_TRC_COUNT:
        break;
    }

    pl_unreachable();
}

const struct pl_sigmoid_params pl_sigmoid_default_params = { PL_SIGMOID_DEFAULTS };

void pl_shader_sigmoidize(pl_shader sh, const struct pl_sigmoid_params *params)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    params = PL_DEF(params, &pl_sigmoid_default_params);
    float center = PL_DEF(params->center, pl_sigmoid_default_params.center);
    float slope  = PL_DEF(params->slope, pl_sigmoid_default_params.slope);

    // This function needs to go through (0,0) and (1,1), so we compute the
    // values at 1 and 0, and then scale/shift them, respectively.
    float offset = 1.0 / (1 + expf(slope * center));
    float scale  = 1.0 / (1 + expf(slope * (center - 1))) - offset;

    // Use a logit transform with an offset bias. This is algebraically
    // equivalent to the center-based form, but is more numerically stable and
    // avoids the less robust log(1/x - 1).
    GLSL("// pl_shader_sigmoidize                                 \n"
         "{                                                       \n"
         "color.rgb = clamp(color.rgb, 0.0, 1.0);                 \n"
         "vec3 sig = color.rgb * vec3("$") + vec3("$");           \n"
         "color.rgb = (log(sig / (1.0 - sig))                     \n"
         "             - log("$" / (1.0 - "$"))) * vec3("$");     \n"
         "}                                                       \n",
         SH_FLOAT(scale), SH_FLOAT(offset),
         SH_FLOAT(offset), SH_FLOAT(offset),
         SH_FLOAT(1.0 / slope));
}

void pl_shader_unsigmoidize(pl_shader sh, const struct pl_sigmoid_params *params)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    // See: pl_shader_sigmoidize
    params = PL_DEF(params, &pl_sigmoid_default_params);
    float center = PL_DEF(params->center, pl_sigmoid_default_params.center);
    float slope  = PL_DEF(params->slope, pl_sigmoid_default_params.slope);
    float offset = 1.0 / (1 + expf(slope * center));
    float scale  = 1.0 / (1 + expf(slope * (center - 1))) - offset;

    GLSL("// pl_shader_unsigmoidize                                 \n"
         "{                                                         \n"
         "color.rgb = clamp(color.rgb, 0.0, 1.0);                   \n"
         "float bias = log("$" / (1.0 - "$"));                      \n"
         "color.rgb = (vec3(1.0) / (vec3(1.0) +                     \n"
         "                exp(-(color.rgb * vec3("$") + bias)))     \n"
         "             - 1.0 / (1.0 + exp(-bias))) * vec3("$");     \n"
         "}                                                         \n",
         SH_FLOAT(offset), SH_FLOAT(offset),
         SH_FLOAT(slope),
         SH_FLOAT(1.0 / scale));
}

const struct pl_peak_detect_params pl_peak_detect_default_params = { PL_PEAK_DETECT_DEFAULTS };
const struct pl_peak_detect_params pl_peak_detect_high_quality_params = { PL_PEAK_DETECT_HQ_DEFAULTS };

// Decide whether to use the mastering space for tone mapping.
static bool use_mastering_space(const struct pl_color_space *csp,
                                pl_matrix3x3 *out_mat)
{
    const struct pl_raw_primaries *cont = pl_raw_primaries_get(csp->primaries);
    const struct pl_raw_primaries *mast = &csp->hdr.prim;
    if (!pl_primaries_valid(mast) || pl_raw_primaries_equal(mast, cont))
        return false;
    // The mastering gamut must lie within the container.
    const pl_matrix3x3 m2c = pl_get_color_mapping_matrix(mast, cont,
                                        PL_INTENT_RELATIVE_COLORIMETRIC);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            if (m2c.m[i][j] < -0.01f)
                return false;
        }
    }
    if (out_mat) {
        // Relative colorimetric, so equal channels mean display-neutral.
        // The adaptation for non-D65 mastering whites cancels against the
        // D65 normalization in `pl_ipt_rgb2lms`, preserving absolute
        // colorimetry end to end.
        *out_mat = pl_get_color_mapping_matrix(cont, mast,
                                               PL_INTENT_RELATIVE_COLORIMETRIC);
    }
    return true;
}

static bool peak_detect_params_eq(const struct pl_peak_detect_params *a,
                                  const struct pl_peak_detect_params *b)
{
    return a->smoothing_period     == b->smoothing_period     &&
           a->scene_threshold_low  == b->scene_threshold_low  &&
           a->scene_threshold_high == b->scene_threshold_high &&
           a->percentile           == b->percentile;
    // don't compare `allow_delayed` because it doesn't change measurement
}

enum {
    // Split the peak buffer into several independent slices to reduce pressure
    // on global atomics
    SLICES = 12,

    // How many bits to use for storing PQ data. Be careful when setting this
    // too high, as it may overflow `unsigned int` on large video sources.
    //
    // The value chosen is enough to guarantee no overflow for an 8K x 4K frame
    // consisting entirely of 100% 10k nits PQ values, with 16x16 workgroups.
    PQ_BITS     = 14,
    PQ_MAX      = (1 << PQ_BITS) - 1,

    // Fixed-point bits for the linear-light scene average accumulator.
    // 16 bits is safe for frames up to 16K x 8K with 16x16 workgroups.
    LIN_BITS    = 16,
    LIN_MAX     = (1 << LIN_BITS) - 1,

    // How many bits to use for the histogram. We bias the histogram down
    // by half the PQ range (~90 nits), effectively clumping the SDR part
    // of the image into a single histogram bin.
    HIST_BITS   = 7,
    HIST_BIAS   = 1 << (HIST_BITS - 1),
    HIST_BINS   = (1 << HIST_BITS) - HIST_BIAS,

    // Convert from histogram bin to (starting) PQ value
#define HIST_PQ(bin) (((bin) + HIST_BIAS) << (PQ_BITS - HIST_BITS))
};


pl_static_assert(PQ_BITS >= HIST_BITS);

struct peak_buf_data {
    unsigned frame_wg_count[SLICES]; // number of work groups processed
    unsigned frame_wg_active[SLICES];// number of active (nonzero) work groups
    unsigned frame_sum_pq[SLICES];   // sum of PQ Y values over all WGs (PQ_BITS)
    unsigned frame_max_pq[SLICES];   // maximum PQ Y value among these WGs (PQ_BITS)
    unsigned frame_sum_lin[SLICES];  // sum of linear maxRGB means (LIN_BITS)
    unsigned frame_max_rgb[SLICES];  // maximum linear maxRGB (LIN_BITS)
    unsigned frame_hist[SLICES][HIST_BINS]; // always allocated, conditionally used
};

static const struct pl_buffer_var peak_buf_vars[] = {
#define VAR(field) {                                                            \
    .var = {                                                                    \
        .name = #field,                                                         \
        .type = PL_VAR_UINT,                                                    \
        .dim_v = 1,                                                             \
        .dim_m = 1,                                                             \
        .dim_a = sizeof(((struct peak_buf_data *) NULL)->field) /               \
                 sizeof(unsigned),                                              \
    },                                                                          \
    .layout = {                                                                 \
        .offset = offsetof(struct peak_buf_data, field),                        \
        .size   = sizeof(((struct peak_buf_data *) NULL)->field),               \
        .stride = sizeof(unsigned),                                             \
    },                                                                          \
}
    VAR(frame_wg_count),
    VAR(frame_wg_active),
    VAR(frame_sum_pq),
    VAR(frame_max_pq),
    VAR(frame_sum_lin),
    VAR(frame_max_rgb),
    VAR(frame_hist),
#undef VAR
};

struct sh_color_map_obj {
    // Tone map state
    struct {
        struct pl_tone_map_params params;
        float cb1_shape[3], shadow_offset, mid_bias;
        struct pl_cb1_cm4 cm4;
        struct pl_tone_map_params reference;
        struct pl_cb1_luminance_curve authored, correction, uploaded;
        float exposure;                     // last dynamic-target exposure
        unsigned mapping;
        float mastering_peak, reference_white;
        struct pl_cb1_compressor compressor;
        bool adaptive;
        struct pl_cb1_hdr_mapping hdr_mapping;
        struct pl_cb1_quick_tone source_tone;
        pl_shader_obj lut;
    } tone;

    pl_shader_obj sdr_inverse_lut;

    // Post-creative correction on a calibrated linear display target.
    struct {
        struct pl_tone_map_params reference;
        struct pl_cb1_luminance_curve authored;
        struct pl_cb1_luminance_curve correction;
        pl_shader_obj lut;
        float cap;
    } display_curve;

    struct {
        pl_shader_obj lut, imported_lut;
        struct pl_cb1_processing luma_key;
        uint64_t imported_id, imported_revision, imported_signature;
        unsigned imported_count;
    } processing;

    // Gamut map state
    struct {
        pl_shader_obj lut;
    } gamut;

    // Peak detection state
    struct {
        struct pl_peak_detect_params params;    // currently active parameters
        pl_buf buf;                             // pending peak detection buffer
        pl_buf readback;                        // readback buffer (fallback)
        float avg_pq;                           // current (smoothed) values
        float max_pq;
        float scene_avg_pq;                     // scene average light level
                                                // (mean of linear maxRGB),
                                                // stored as PQ of the mean
        float scene_max_pq;                     // scene peak light level in PQ
                                                // (maximum of maxRGB), in PQ
        float max_y_pq;                         // maximum PQ luminance
    } peak;
};

// Excluding size, since this is checked by sh_lut
static uint64_t gamut_map_signature(const struct pl_gamut_map_params *par)
{
    uint64_t sig = CACHE_KEY_GAMUT_LUT;
    pl_hash_merge(&sig, pl_str0_hash(par->function->name));
    pl_hash_merge(&sig, pl_var_hash(par->input_gamut));
    pl_hash_merge(&sig, pl_var_hash(par->output_gamut));
    pl_hash_merge(&sig, pl_var_hash(par->min_luma));
    pl_hash_merge(&sig, pl_var_hash(par->max_luma));
    pl_hash_merge(&sig, pl_var_hash(par->constants));
    return sig;
}

static void sh_color_map_uninit(pl_gpu gpu, void *ptr)
{
    struct sh_color_map_obj *obj = ptr;
    pl_shader_obj_destroy(&obj->tone.lut);
    pl_shader_obj_destroy(&obj->display_curve.lut);
    pl_shader_obj_destroy(&obj->sdr_inverse_lut);
    pl_shader_obj_destroy(&obj->processing.lut);
    pl_shader_obj_destroy(&obj->processing.imported_lut);
    pl_shader_obj_destroy(&obj->gamut.lut);
    pl_buf_destroy(gpu, &obj->peak.buf);
    pl_buf_destroy(gpu, &obj->peak.readback);
    memset(obj, 0, sizeof(*obj));
}

static inline float iir_coeff(float rate)
{
    if (!rate)
        return 1.0f;
    return 1.0f - expf(-1.0f / rate);
}

static float measure_peak(const struct peak_buf_data *data, float percentile,
                          float frame_max)
{
    if (percentile <= 0 || percentile >= 100)
        return frame_max;
    unsigned total_pixels = 0;
    for (int k = 0; k < SLICES; k++) {
        for (int i = 0; i < HIST_BINS; i++)
            total_pixels += data->frame_hist[k][i];
    }
    if (!total_pixels) // no histogram data available?
        return frame_max;

    const unsigned target_pixel = ceilf(percentile / 100.0f * total_pixels);
    if (target_pixel >= total_pixels)
        return frame_max;

    unsigned sum = 0;
    for (int i = 0; i < HIST_BINS; i++) {
        unsigned next = sum;
        for (int k = 0; k < SLICES; k++)
            next += data->frame_hist[k][i];
        if (next < target_pixel) {
            sum = next;
            continue;
        }

        // Upper and lower frequency boundaries of the matching histogram bin
        const unsigned count_low  = sum;      // last pixel of previous bin
        const unsigned count_high = next + 1; // first pixel of next bin
        pl_assert(count_low < target_pixel && target_pixel < count_high);

        // PQ luminance associated with count_low/high respectively
        const float pq_low  = (float) HIST_PQ(i)     / PQ_MAX;
        float pq_high       = (float) HIST_PQ(i + 1) / PQ_MAX;
        if (count_high > total_pixels) // special case for last histogram bin
            pq_high = fmaxf(frame_max, pq_low);

        // Position of `target_pixel` inside this bin, assumes pixels are
        // equidistributed inside a histogram bin
        const float ratio = (float) (target_pixel - count_low) /
                                    (count_high - count_low);
        return PL_MIX(pq_low, pq_high, ratio);
    }

    pl_unreachable();
}

// if `force` is true, ensures the buffer is read, even if `allow_delayed`
static void update_peak_buf(pl_gpu gpu, struct sh_color_map_obj *obj, bool force)
{
    const struct pl_peak_detect_params *params = &obj->peak.params;
    if (!obj->peak.buf)
        return;

    if (!force && params->allow_delayed && pl_buf_poll(gpu, obj->peak.buf, 0))
        return; // buffer not ready yet

    bool ok;
    struct peak_buf_data data = {0};
    if (obj->peak.readback) {
        pl_buf_copy(gpu, obj->peak.readback, 0, obj->peak.buf, 0, sizeof(data));
        ok = pl_buf_read(gpu, obj->peak.readback, 0, &data, sizeof(data));
    } else {
        ok = pl_buf_read(gpu, obj->peak.buf, 0, &data, sizeof(data));
    }
    if (ok && data.frame_wg_count[0] > 0) {
        // Peak detection completed successfully
        pl_buf_destroy(gpu, &obj->peak.buf);
    } else {
        // No data read? Possibly this peak obj has not been executed yet
        if (!ok) {
            PL_ERR(gpu, "Failed reading peak detection buffer!");
        } else if (params->allow_delayed) {
            PL_TRACE(gpu, "Peak detection buffer not yet ready, ignoring..");
        } else {
            PL_WARN(gpu, "Peak detection usage error: attempted detecting peak "
                    "and using detected peak in the same shader program, "
                    "but `params->allow_delayed` is false! Ignoring, but "
                    "expect incorrect output.");
        }
        if (force || !ok)
            pl_buf_destroy(gpu, &obj->peak.buf);
        return;
    }

    uint64_t frame_sum_pq = 0u, frame_sum_lin = 0u,
             frame_wg_count = 0u, frame_wg_active = 0u;
    unsigned frame_max_rgb = 0u;
    for (int k = 0; k < SLICES; k++) {
        frame_sum_pq    += data.frame_sum_pq[k];
        frame_sum_lin   += data.frame_sum_lin[k];
        frame_max_rgb    = PL_MAX(frame_max_rgb, data.frame_max_rgb[k]);
        frame_wg_count  += data.frame_wg_count[k];
        frame_wg_active += data.frame_wg_active[k];
    }
    float avg_pq, max_pq, scene_avg_pq, scene_max_pq, max_y_pq;
    if (frame_wg_active) {
        unsigned frame_max_y = data.frame_max_pq[0];
        for (int k = 1; k < SLICES; k++)
            frame_max_y = PL_MAX(frame_max_y, data.frame_max_pq[k]);
        max_y_pq = (float) frame_max_y / PQ_MAX;
        scene_avg_pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 10000.0f *
                                      frame_sum_lin / (frame_wg_active * (float) LIN_MAX));
        avg_pq = (float) frame_sum_pq / (frame_wg_active * PQ_MAX);
        max_pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, 10000.0f *
                                frame_max_rgb / (float) LIN_MAX);
        max_pq = measure_peak(&data, params->percentile, max_pq);
        scene_max_pq = max_pq;
    } else {
        // Solid black frame
        avg_pq = max_pq = scene_avg_pq = scene_max_pq = max_y_pq = PL_COLOR_HDR_BLACK;
    }

    if (!obj->peak.avg_pq) {
        // Set the initial value accordingly if it contains no data
        obj->peak.avg_pq = avg_pq;
        obj->peak.max_pq = max_pq;
        obj->peak.scene_avg_pq = scene_avg_pq;
        obj->peak.scene_max_pq = scene_max_pq;
        obj->peak.max_y_pq = max_y_pq;
    } else {
        // Ignore small deviations from existing peak (rounding error)
        static const float epsilon = 1.0f / PQ_MAX;
        if (fabsf(avg_pq - obj->peak.avg_pq) < epsilon)
            avg_pq = obj->peak.avg_pq;
        if (fabsf(max_pq - obj->peak.max_pq) < epsilon)
            max_pq = obj->peak.max_pq;
        if (fabsf(scene_avg_pq - obj->peak.scene_avg_pq) < epsilon)
            scene_avg_pq = obj->peak.scene_avg_pq;
        if (fabsf(scene_max_pq - obj->peak.scene_max_pq) < epsilon)
            scene_max_pq = obj->peak.scene_max_pq;
        if (fabsf(max_y_pq - obj->peak.max_y_pq) < epsilon)
            max_y_pq = obj->peak.max_y_pq;
    }

    // Use an IIR low-pass filter to smooth out the detected values
    const float coeff = iir_coeff(params->smoothing_period);
    obj->peak.avg_pq += coeff * (avg_pq - obj->peak.avg_pq);
    obj->peak.max_pq += coeff * (max_pq - obj->peak.max_pq);
    obj->peak.scene_avg_pq += coeff * (scene_avg_pq - obj->peak.scene_avg_pq);
    obj->peak.scene_max_pq += coeff * (scene_max_pq - obj->peak.scene_max_pq);
    obj->peak.max_y_pq += coeff * (max_y_pq - obj->peak.max_y_pq);

    // Scene change hysteresis
    if (params->scene_threshold_low > 0 && params->scene_threshold_high > 0) {
        const float log10_pq = 1e-2f; // experimentally determined approximate
        const float thresh_low = params->scene_threshold_low * log10_pq;
        const float thresh_high = params->scene_threshold_high * log10_pq;
        const float bias = (float) frame_wg_active / frame_wg_count;
        const float delta = bias * fabsf(avg_pq - obj->peak.avg_pq);
        const float mix_coeff = pl_smoothstep(thresh_low, thresh_high, delta);
        obj->peak.avg_pq = PL_MIX(obj->peak.avg_pq, avg_pq, mix_coeff);
        obj->peak.max_pq = PL_MIX(obj->peak.max_pq, max_pq, mix_coeff);
        obj->peak.scene_avg_pq = PL_MIX(obj->peak.scene_avg_pq, scene_avg_pq,
                                        mix_coeff);
        obj->peak.scene_max_pq = PL_MIX(obj->peak.scene_max_pq, scene_max_pq,
                                        mix_coeff);
        obj->peak.max_y_pq = PL_MIX(obj->peak.max_y_pq, max_y_pq, mix_coeff);
    }
}

bool pl_shader_detect_peak(pl_shader sh, struct pl_color_space csp,
                           pl_shader_obj *state,
                           const struct pl_peak_detect_params *params)
{
    params = PL_DEF(params, &pl_peak_detect_default_params);
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return false;

    pl_gpu gpu = SH_GPU(sh);
    if (!gpu || gpu->limits.max_ssbo_size < sizeof(struct peak_buf_data)) {
        PL_ERR(sh, "HDR peak detection requires a GPU with support for at "
               "least %zu bytes of SSBO data (supported: %zu)",
               sizeof(struct peak_buf_data), gpu ? gpu->limits.max_ssbo_size : 0);
        return false;
    }

    const bool use_histogram = params->percentile > 0 && params->percentile < 100;
    size_t shmem_req = 5 * sizeof(uint32_t);
    if (use_histogram)
        shmem_req += sizeof(uint32_t[HIST_BINS]);

    if (!sh_try_compute(sh, 16, 16, true, shmem_req)) {
        PL_ERR(sh, "HDR peak detection requires compute shaders with support "
               "for at least %zu bytes of shared memory! (avail: %zu)",
               shmem_req, sh_glsl(sh).max_shmem_size);
        return false;
    }

    struct sh_color_map_obj *obj;
    obj = SH_OBJ(sh, state, PL_SHADER_OBJ_COLOR_MAP, struct sh_color_map_obj,
                 sh_color_map_uninit);
    if (!obj)
        return false;

    if (peak_detect_params_eq(&obj->peak.params, params)) {
        update_peak_buf(gpu, obj, true); // prevent over-writing previous frame
    } else {
        pl_reset_detected_peak(*state);
    }

    pl_assert(!obj->peak.buf);
    static const struct peak_buf_data zero = {0};

retry_ssbo:
    if (obj->peak.readback) {
        obj->peak.buf = pl_buf_create(gpu, pl_buf_params(
            .size           = sizeof(struct peak_buf_data),
            .storable       = true,
            .initial_data   = &zero,
        ));
    } else {
        obj->peak.buf = pl_buf_create(gpu, pl_buf_params(
            .size           = sizeof(struct peak_buf_data),
            .memory_type    = PL_BUF_MEM_DEVICE,
            .host_readable  = true,
            .storable       = true,
            .initial_data   = &zero,
        ));
    }

    if (!obj->peak.buf && !obj->peak.readback) {
        PL_WARN(sh, "Failed creating host-readable peak detection SSBO, "
                "retrying with fallback buffer");
        obj->peak.readback = pl_buf_create(gpu, pl_buf_params(
            .size           = sizeof(struct peak_buf_data),
            .host_readable  = true,
        ));
        if (obj->peak.readback)
            goto retry_ssbo;
    }

    if (!obj->peak.buf) {
        SH_FAIL(sh, "Failed creating peak detection SSBO!");
        return false;
    }

    obj->peak.params = *params;

    sh_desc(sh, (struct pl_shader_desc) {
        .desc = {
            .name   = "PeakBuf",
            .type   = PL_DESC_BUF_STORAGE,
            .access = PL_DESC_ACCESS_READWRITE,
        },
        .binding.object  = obj->peak.buf,
        .buffer_vars     = (struct pl_buffer_var *) peak_buf_vars,
        .num_buffer_vars = PL_ARRAY_SIZE(peak_buf_vars),
    });

    // For performance, we want to do as few atomic operations on global
    // memory as possible, so use an atomic in shmem for the work group.
    ident_t wg_sum   = sh_fresh(sh, "wg_sum"),
            wg_max   = sh_fresh(sh, "wg_max"),
            wg_black = sh_fresh(sh, "wg_black"),
            wg_lin   = sh_fresh(sh, "wg_lin"),
            wg_rgb   = sh_fresh(sh, "wg_rgb"),
            wg_hist  = NULL_IDENT;
    GLSLH("shared uint "$", "$", "$", "$", "$"; \n",
          wg_sum, wg_max, wg_black, wg_lin, wg_rgb);
    if (use_histogram) {
        wg_hist = sh_fresh(sh, "wg_hist");
        GLSLH("shared uint "$"[%u]; \n", wg_hist, HIST_BINS);
    }

    sh_describe(sh, "peak detection");
#pragma GLSL /* pl_shader_detect_peak */                                        \
    {                                                                           \
    const uint wg_size = gl_WorkGroupSize.x * gl_WorkGroupSize.y;               \
    const uint wg_idx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;\
    const uint local_idx = gl_LocalInvocationIndex;                             \
    const uint slice = wg_idx % ${const uint: SLICES};                          \
    const uint hist_base = slice * ${const uint: HIST_BINS};                    \
    const vec4 color_orig = color;                                              \
    if (local_idx == 0u)                                                        \
        $wg_sum = $wg_max = $wg_black = $wg_lin = $wg_rgb = 0u;                 \
    @if (use_histogram) {                                                       \
        for (uint i = local_idx; i < ${const uint: HIST_BINS}; i += wg_size)    \
            $wg_hist[i] = 0u;                                                   \
    @}                                                                          \
    barrier();

    // Decode color into linear light representation
    pl_color_space_infer(&csp);
    pl_shader_linearize(sh, &csp);

    pl_matrix3x3 space_mat;
    const struct pl_raw_primaries *space = pl_raw_primaries_get(csp.primaries);
    if (use_mastering_space(&csp, &space_mat)) {
        space = &csp.hdr.prim;
        GLSL("color.rgb = "$" * color.rgb; \n", SH_MAT3(space_mat));
    }

    bool has_subgroups = sh_glsl(sh).subgroup_size > 0;
    const float cutoff = fmaxf(params->black_cutoff, 0.0f) * 1e-2f;
#pragma GLSL /* Measure luminance as N-bit PQ */                                \
    float luma = dot(${sh_luma_coeffs(sh, space)}, color.rgb);                  \
    luma *= ${const float: PL_COLOR_SDR_WHITE / 10000.0};                       \
    float mrgb = clamp(${const float: PL_COLOR_SDR_WHITE / 10000.0} *           \
        max(color.r, max(color.g, color.b)), 0.0, 1.0);                         \
    uint m_lin = uint(${const float: LIN_MAX} * mrgb);                          \
    luma = pow(clamp(luma, 0.0, 1.0), ${const float: PQ_M1});                   \
    luma = (${const float: PQ_C1} + ${const float: PQ_C2} * luma) /             \
           (1.0 + ${const float: PQ_C3} * luma);                                \
    luma = pow(luma, ${const float: PQ_M2});                                    \
    @if (cutoff)                                                                \
        luma *= smoothstep(0.0, ${float: cutoff}, luma);                        \
    uint y_pq = uint(${const float: PQ_MAX} * luma);                            \
                                                                                \
    /* Update the work group's shared atomics */                                \
    @if (use_histogram) {                                                       \
        float mpq = pow(mrgb, ${const float: PQ_M1});                           \
        mpq = (${const float: PQ_C1} + ${const float: PQ_C2} * mpq) /           \
              (1.0 + ${const float: PQ_C3} * mpq);                              \
        mpq = pow(mpq, ${const float: PQ_M2});                                  \
        int bin = int(${const float: PQ_MAX} * mpq) >>                          \
                  ${const int: PQ_BITS - HIST_BITS};                            \
        bin -= ${const int: HIST_BIAS};                                         \
        bin = clamp(bin, 0, ${const int: HIST_BINS - 1});                       \
        @if (cutoff)                                                            \
            bin = y_pq == 0u ? 0 : bin;                                         \
        @if (has_subgroups) {                                                   \
            /* Optimize for the very common case of identical histogram bins */ \
            if (subgroupAllEqual(bin)) {                                        \
                if (subgroupElect())                                            \
                    atomicAdd($wg_hist[bin], gl_SubgroupSize);                  \
            } else {                                                            \
                atomicAdd($wg_hist[bin], 1u);                                   \
            }                                                                   \
        @} else {                                                               \
            atomicAdd($wg_hist[bin], 1u);                                       \
        @}                                                                      \
    @}                                                                          \
                                                                                \
    @if (has_subgroups) {                                                       \
        uint group_sum = subgroupAdd(y_pq);                                     \
        uint group_max = subgroupMax(y_pq);                                     \
        uint group_lin = subgroupAdd(m_lin);                                    \
        uint group_rgb = subgroupMax(m_lin);                                    \
        @if (cutoff)                                                            \
            uvec4 b = subgroupBallot(y_pq == 0u);                               \
        if (subgroupElect()) {                                                  \
            atomicAdd($wg_sum, group_sum);                                      \
            atomicMax($wg_max, group_max);                                      \
            atomicAdd($wg_lin, group_lin);                                      \
            atomicMax($wg_rgb, group_rgb);                                      \
            @if (cutoff)                                                        \
                atomicAdd($wg_black, subgroupBallotBitCount(b));                \
        }                                                                       \
    @} else {                                                                   \
        atomicAdd($wg_sum, y_pq);                                               \
        atomicMax($wg_max, y_pq);                                               \
        atomicAdd($wg_lin, m_lin);                                              \
        atomicMax($wg_rgb, m_lin);                                              \
        @if (cutoff) {                                                          \
            if (y_pq == 0u)                                                     \
                atomicAdd($wg_black, 1u);                                       \
        @}                                                                      \
    @}                                                                          \
    barrier();                                                                  \
                                                                                \
    @if (use_histogram) {                                                       \
        @if (cutoff) {                                                          \
            if (gl_LocalInvocationIndex == 0u)                                  \
                $wg_hist[0] -= $wg_black;                                       \
        @}                                                                      \
        /* Update the histogram with a cooperative loop */                      \
        for (uint i = local_idx; i < ${const uint: HIST_BINS}; i += wg_size)    \
            atomicAdd(frame_hist[hist_base + i], $wg_hist[i]);                  \
    @}                                                                          \
                                                                                \
    /* Have one thread per work group update the global atomics */              \
    if (gl_LocalInvocationIndex == 0u) {                                        \
        uint num = wg_size - $wg_black;                                         \
        atomicAdd(frame_wg_count[slice], 1u);                                   \
        atomicAdd(frame_wg_active[slice], min(num, 1u));                        \
        if (num > 0u) {                                                         \
            atomicAdd(frame_sum_pq[slice], $wg_sum / num);                      \
            atomicAdd(frame_sum_lin[slice], $wg_lin / num);                     \
            atomicMax(frame_max_pq[slice], $wg_max);                            \
            atomicMax(frame_max_rgb[slice], $wg_rgb);                           \
        }                                                                       \
    }                                                                           \
    color = color_orig;                                                         \
    }

    return true;
}

bool pl_get_detected_hdr_metadata(const pl_shader_obj state,
                                  struct pl_hdr_metadata *out)
{
    if (!state || state->type != PL_SHADER_OBJ_COLOR_MAP)
        return false;

    struct sh_color_map_obj *obj = state->priv;
    update_peak_buf(state->gpu, obj, false);
    if (!obj->peak.avg_pq)
        return false;

    const float scene_avg = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS,
                                           obj->peak.scene_avg_pq);
    const float scene_max = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS,
                                           obj->peak.scene_max_pq);
    // peak.max_y_pq is not percentile-bounded, so fallback to maxRGB in case
    // it has some bogus value, it should be strictly <= maxRGB.
    // TODO: Resolve this maxRGB vs maxY discrepancy, DV L1 metadata is based on
    // maxRGB, not maxY. HDR10+ though is maxY. Our API exposes maxY.
    out->max_pq_y  = PL_MIN(obj->peak.max_y_pq, obj->peak.max_pq);
    out->avg_pq_y  = obj->peak.avg_pq;
    out->scene_avg = scene_avg;
    for (int i = 0; i < PL_ARRAY_SIZE(out->scene_max); i++)
        out->scene_max[i] = scene_max;
    return true;
}

void pl_reset_detected_peak(pl_shader_obj state)
{
    if (!state || state->type != PL_SHADER_OBJ_COLOR_MAP)
        return;

    struct sh_color_map_obj *obj = state->priv;
    pl_buf readback = obj->peak.readback;
    pl_buf_destroy(state->gpu, &obj->peak.buf);
    memset(&obj->peak, 0, sizeof(obj->peak));
    obj->peak.readback = readback;
}

void pl_shader_extract_features(pl_shader sh, struct pl_color_space csp)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;

    sh_describe(sh, "feature extraction");
    pl_shader_linearize(sh, &csp);
    GLSL("// pl_shader_extract_features             \n"
         "{                                         \n"
         "vec3 lms = %f * "$" * color.rgb;          \n"
         "lms = pow(max(lms, 0.0), vec3(%f));       \n"
         "lms = (vec3(%f) + %f * lms)               \n"
         "        / (vec3(1.0) + %f * lms);         \n"
         "lms = pow(lms, vec3(%f));                 \n"
         "float I = dot(vec3(%f, %f, %f), lms);     \n"
         "color.rgb = vec3(I, 0.0, 0.0);            \n"
         "}                                         \n",
         PL_COLOR_SDR_WHITE / 10000,
         SH_MAT3(pl_ipt_rgb2lms(pl_raw_primaries_get(csp.primaries))),
         PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2,
         pl_ipt_lms2ipt.m[0][0], pl_ipt_lms2ipt.m[0][1], pl_ipt_lms2ipt.m[0][2]);
}

const struct pl_color_map_params pl_color_map_default_params = { PL_COLOR_MAP_DEFAULTS };
const struct pl_color_map_params pl_color_map_high_quality_params = { PL_COLOR_MAP_HQ_DEFAULTS };

static ident_t rect_pos(pl_shader sh, pl_rect2df rc)
{
    if (!rc.x0 && !rc.x1)
        rc.x1 = 1.0f;
    if (!rc.y0 && !rc.y1)
        rc.y1 = 1.0f;

    return sh_attr_vec2(sh, "tone_map_coords", &(pl_rect2df) {
        .x0 = -rc.x0         / (rc.x1 - rc.x0),
        .x1 = (1.0f - rc.x0) / (rc.x1 - rc.x0),
        .y0 = -rc.y1         / (rc.y0 - rc.y1),
        .y1 = (1.0f - rc.y1) / (rc.y0 - rc.y1),
    });
}

static void visualize_tone_map(pl_shader sh, pl_rect2df rc, float alpha,
                               const struct pl_tone_map_params *params)
{
    pl_assert(params->input_scaling  == PL_HDR_PQ);
    pl_assert(params->output_scaling == PL_HDR_PQ);

    GLSL("// Visualize tone mapping                 \n"
         "{                                         \n"
         "vec2 pos = "$";                           \n"
         "if (min(pos.x, pos.y) >= 0.0 &&           \n" // visualizer rect
         "    max(pos.x, pos.y) <= 1.0)             \n"
         "{                                         \n"
         "float xmin = "$";                         \n"
         "float xmax = "$";                         \n"
         "float xavg = "$";                         \n"
         "float ymin = "$";                         \n"
         "float ymax = "$";                         \n"
         "float alpha = 0.8 * "$";                  \n"
         "vec3 viz = color.rgb;                     \n"
         "float vv = tone_map(pos.x);               \n"
         // Color based on region
         "if (pos.x < xmin || pos.x > xmax) {       \n" // outside source
         "} else if (pos.y < ymin || pos.y > ymax) {\n" // outside target
         "    if (pos.y < xmin || pos.y > xmax) {   \n" //  and also source
         "        viz = vec3(0.1, 0.1, 0.5);        \n"
         "    } else {                              \n"
         "        viz = vec3(0.2, 0.05, 0.05);      \n" //  but inside source
         "    }                                     \n"
         "} else {                                  \n" // inside domain
         "    if (abs(pos.x - pos.y) < 1e-3) {      \n" // main diagonal
         "        viz = vec3(0.2);                  \n"
         "    } else if (pos.y < vv) {              \n" // inside function
         "        alpha *= 0.6;                     \n"
         "        viz = vec3(0.05);                 \n"
         "        if (vv > pos.x && pos.y > pos.x)  \n" // output brighter than input
         "            viz.rg = vec2(0.5, 0.7);      \n"
         "    } else {                              \n" // outside function
         "        if (vv < pos.x && pos.y < pos.x)  \n" // output darker than input
         "            viz = vec3(0.0, 0.1, 0.2);    \n"
         "    }                                     \n"
         "    if (pos.y > xmax) {                   \n" // inverse tone-mapping region
         "        vec3 hi = vec3(0.2, 0.5, 0.8);    \n"
         "        viz = mix(viz, hi, 0.5);          \n"
         "    } else if (pos.y < xmin) {            \n" // black point region
         "        viz = mix(viz, vec3(0.0), 0.3);   \n"
         "    }                                     \n"
         "    if (xavg > 0.0 && abs(pos.x - xavg) < 1e-3)\n" // source avg brightness
         "        viz = vec3(0.5);                  \n"
         "}                                         \n"
         "color.rgb = mix(color.rgb, viz, alpha);   \n"
         "}                                         \n"
         "}                                         \n",
         rect_pos(sh, rc),
         SH_FLOAT_DYN(params->input_min),
         SH_FLOAT_DYN(params->input_max),
         SH_FLOAT_DYN(params->input_avg),
         SH_FLOAT(params->output_min),
         SH_FLOAT_DYN(params->output_max),
         SH_FLOAT_DYN(alpha));
}

static void visualize_gamut_map(pl_shader sh, pl_rect2df rc,
                                ident_t lut, float hue, float theta,
                                const struct pl_gamut_map_params *params)
{
    ident_t ipt2lms = SH_MAT3(pl_ipt_ipt2lms);
    ident_t lms2rgb_src = SH_MAT3(pl_ipt_lms2rgb(&params->input_gamut));
    ident_t lms2rgb_dst = SH_MAT3(pl_ipt_lms2rgb(&params->output_gamut));

    GLSL("// Visualize gamut mapping                            \n"
         "vec2 pos = "$";                                       \n"
         "float pqmin = "$";                                    \n"
         "float pqmax = "$";                                    \n"
         "float rgbmin = "$";                                   \n"
         "float rgbmax = "$";                                   \n"
         "vec3 orig = ipt;                                      \n"
         "if (min(pos.x, pos.y) >= 0.0 &&                       \n"
         "    max(pos.x, pos.y) <= 1.0)                         \n"
         "{                                                     \n"
         // Source color to visualize
         "float mid = mix(pqmin, pqmax, 0.6);                   \n"
         "vec3 base = vec3(0.5, 0.0, 0.0);                      \n"
         "float hue = "$", theta = "$";                         \n"
         "base.x = mix(base.x, mid, sin(theta));                \n"
         "mat3 rot1 = mat3(1.0,    0.0,      0.0,               \n"
         "                 0.0,  cos(hue), sin(hue),            \n"
         "                 0.0, -sin(hue), cos(hue));           \n"
         "mat3 rot2 = mat3( cos(theta), 0.0, sin(theta),        \n"
         "                     0.0,     1.0,    0.0,            \n"
         "                 -sin(theta), 0.0, cos(theta));       \n"
         "vec3 dir = vec3(pos.yx - vec2(0.5), 0.0);             \n"
         "ipt = base + rot1 * rot2 * dir;                       \n"
         // Convert back to RGB (for gamut boundary testing)
         "lmspq = "$" * ipt;                                    \n"
         "lms = pow(max(lmspq, 0.0), vec3(1.0/%f));             \n"
         "lms = max(lms - vec3(%f), 0.0)                        \n"
         "             / (vec3(%f) - %f * lms);                 \n"
         "lms = pow(lms, vec3(1.0/%f));                         \n"
         "lms *= %f;                                            \n"
         // Check against src/dst gamut boundaries
         "vec3 rgbsrc = "$" * lms;                              \n"
         "vec3 rgbdst = "$" * lms;                              \n"
         "bool insrc, indst;                                    \n"
         "insrc = all(lessThan(rgbsrc, vec3(rgbmax))) &&        \n"
         "              all(greaterThan(rgbsrc, vec3(rgbmin))); \n"
         "indst = all(lessThan(rgbdst, vec3(rgbmax))) &&        \n"
         "              all(greaterThan(rgbdst, vec3(rgbmin))); \n"
         // Sample from gamut mapping 3DLUT
         "idx.x = (ipt.x - pqmin) / (pqmax - pqmin);            \n"
         "idx.y = 2.0 * length(ipt.yz);                         \n"
         "idx.z = %f * atan(ipt.z, ipt.y) + 0.5;                \n"
         "vec3 mapped = "$"(idx).xyz;                           \n"
         "mapped.yz -= vec2(32768.0/65535.0);                   \n"
         "float mappedhue = atan(mapped.z, mapped.y);           \n"
         "float mappedchroma = length(mapped.yz);               \n"
         "ipt = mapped;                                         \n"
         // Visualize gamuts
         "if (!insrc && !indst) {                               \n"
         "    ipt = orig;                                       \n"
         "} else if (insrc && !indst) {                         \n"
         "    ipt.x -= 0.1;                                     \n"
         "} else if (indst && !insrc) {                         \n"
         "    ipt.x += 0.1;                                     \n"
         "}                                                     \n"
         // Visualize iso-luminance and iso-hue lines
         "vec3 line;                                            \n"
         "if (insrc && fract(50.0 * mapped.x) < 1e-1) {         \n"
         "    float k = smoothstep(0.1, 0.0, abs(sin(theta)));  \n"
         "    line.x = mix(mapped.x, 0.3, 0.5);                 \n"
         "    line.yz = sqrt(length(mapped.yz)) *               \n"
         "              normalize(mapped.yz);                   \n"
         "    ipt = mix(ipt, line, k);                          \n"
         "}                                                     \n"
         "if (insrc && fract(10.0 * (mappedhue - hue)) < 1e-1) {\n"
         "    float k = smoothstep(0.3, 0.0, abs(cos(theta)));  \n"
         "    line.x = mapped.x - 0.05;                         \n"
         "    line.yz = 1.2 * mapped.yz;                        \n"
         "    ipt = mix(ipt, line, k);                          \n"
         "}                                                     \n"
         "if (insrc && fract(100.0 * mappedchroma) < 1e-1) {    \n"
         "    line.x = mapped.x + 0.1;                          \n"
         "    line.yz = 0.4 * mapped.yz;                        \n"
         "    ipt = mix(ipt, line, 0.5);                        \n"
         "}                                                     \n"
         "}                                                     \n",
         rect_pos(sh, rc),
         SH_FLOAT(params->min_luma), SH_FLOAT(params->max_luma),
         SH_FLOAT(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, params->min_luma)),
         SH_FLOAT(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, params->max_luma)),
         SH_FLOAT_DYN(hue), SH_FLOAT_DYN(theta),
         ipt2lms,
         PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1,
         10000 / PL_COLOR_SDR_WHITE,
         lms2rgb_src,
         lms2rgb_dst,
         0.5f / M_PI,
         lut);
}

struct tone_lut_params {
    struct pl_tone_map_params tone;
    float shape[3], shadow_offset, mid_bias;
    struct pl_cb1_cm4 cm4;
    struct pl_cb1_luminance_curve correction;
    float exposure;
    unsigned mapping;
    float mastering_peak, reference_white, target_peak;
    struct pl_cb1_compressor compressor;
    const struct pl_cb1_adaptive_curve *adaptive;
    struct pl_cb1_hdr_mapping hdr_mapping;
    struct pl_cb1_quick_tone source_tone;
    bool *valid;
};

static void ipt_convert(pl_shader sh, ident_t rgb2lms, ident_t lms2ipt,
                        bool declare)
{
    const char *v = declare ? "vec3 " : "";
    GLSL("%s""lms = "$" * color.rgb;                \n"
         "%s""lmspq = %f * lms;                     \n"
         "lmspq = pow(max(lmspq, 0.0), vec3(%f));   \n"
         "lmspq = (vec3(%f) + %f * lmspq)           \n"
         "        / (vec3(1.0) + %f * lmspq);       \n"
         "lmspq = pow(lmspq, vec3(%f));             \n"
         "%s""ipt = "$" * lmspq;                    \n",
         v, rgb2lms,
         v, PL_COLOR_SDR_WHITE / 10000,
         PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2,
         v, lms2ipt);
}

static void sample_feature_map(pl_shader sh, pl_tex feature_map)
{
    ident_t pos, pt;
    ident_t lowres = sh_bind(sh, feature_map, PL_TEX_ADDRESS_CLAMP,
                             PL_TEX_SAMPLE_LINEAR, "feature_map",
                             NULL, &pos, &pt);
    GLSL("vec2 lpos  = "$";                                 \n"
         "vec2 lpt   = "$";                                 \n"
         "vec2 lsize = vec2(textureSize("$", 0));           \n"
         "vec2 frac  = fract(lpos * lsize + vec2(0.5));     \n"
         "vec2 frac2 = frac * frac;                         \n"
         "vec2 inv   = vec2(1.0) - frac;                    \n"
         "vec2 inv2  = inv * inv;                           \n"
         "vec2 w0 = 1.0/6.0 * inv2 * inv;                   \n"
         "vec2 w1 = 2.0/3.0 - 0.5 * frac2 * (2.0 - frac);   \n"
         "vec2 w2 = 2.0/3.0 - 0.5 * inv2  * (2.0 - inv);    \n"
         "vec2 w3 = 1.0/6.0 * frac2 * frac;                 \n"
         "vec4 g = vec4(w0 + w1, w2 + w3);                  \n"
         "vec4 h = vec4(w1, w3) / g + inv.xyxy;             \n"
         "h.xy -= vec2(2.0);                                \n"
         "vec4 p = lpos.xyxy + lpt.xyxy * h;                \n"
         "float l00 = textureLod("$", p.xy, 0.0).r;         \n"
         "float l01 = textureLod("$", p.xw, 0.0).r;         \n"
         "float l0 = mix(l01, l00, g.y);                    \n"
         "float l10 = textureLod("$", p.zy, 0.0).r;         \n"
         "float l11 = textureLod("$", p.zw, 0.0).r;         \n"
         "float l1 = mix(l11, l10, g.y);                    \n"
         "float luma = mix(l1, l0, g.x);                    \n",
         pos, pt, lowres,
         lowres, lowres, lowres, lowres);
}

#define CB1_CURVE_LUT_ENTRIES PL_CB1_DISPLAY_LUT_ENTRIES

static bool cb1_curve_equal(const struct pl_cb1_luminance_curve *a,
                            const struct pl_cb1_luminance_curve *b)
{
    return a->count == b->count && a->revision == b->revision &&
           !memcmp(a->source, b->source, a->count * sizeof(float)) &&
           !memcmp(a->output, b->output, a->count * sizeof(float));
}

// Anchor Q in a fixed reference response. Per-frame light statistics change
// the underlying tone mapping, never the meaning of the authored nodes.
static bool cb1_calibrate_curve(const struct pl_cb1_luminance_curve *curve,
                                const struct pl_tone_map_params *reference,
                                struct pl_cb1_luminance_curve *out)
{
    if (curve->count < 2 || curve->count > PL_ARRAY_SIZE(curve->source))
        return false;
    *out = (struct pl_cb1_luminance_curve) {.revision = curve->revision};
    bool neutral = true;
    float prev_pq = 0, prev_baseline_pq = 0;
    const float cell = (reference->input_max-reference->input_min) / (CB1_CURVE_LUT_ENTRIES-1);

    for (unsigned i = 0; i < curve->count; i++) {
        float x = curve->source[i], y = curve->output[i];
        if (!isfinite(x) || !isfinite(y) || x < 0 || x > 10000 || y < 0 || y > 10000 ||
            (i && (x <= curve->source[i-1] || y < curve->output[i-1])))
            return false;
        float pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, x);
        float input_pq = PL_CLAMP(pq, reference->input_min, reference->input_max);
        pq = pl_tone_map_sample(input_pq, reference);
        float baseline = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pq);
        if (!isfinite(baseline))
            return false;
        if (out->count && baseline <= out->source[out->count-1]) {
            if (y != out->output[out->count-1])
                return false;
            continue;
        }
        const float mapped_cell = (reference->output_max-reference->output_min) / (CB1_CURVE_LUT_ENTRIES-1);
        if (out->count && y != out->output[out->count-1] &&
            (input_pq-prev_pq < 2*cell || pq-prev_baseline_pq < 2*mapped_cell))
            return false;
        prev_pq = input_pq;
        prev_baseline_pq = pq;
        const float delta = fabsf(baseline - y);
        if (neutral && delta > y * 5e-5f) {
            // The float round trip can lose relative precision in nits.
            // An absolute tolerance alone hides a whole PQ12 step near black.
            neutral = delta <= 1e-5f &&
                      fabsf(pq - pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, y)) <= pq * 5e-5f;
        }
        out->source[out->count] = baseline;
        out->output[out->count++] = y;
    }
    if (neutral)
        out->count = 0;
    return true;
}

static bool cb1_apply_curve(float *values, size_t size,
                            const struct pl_cb1_luminance_curve *q)
{
    size_t cell[16] = {0};
    float fraction[16] = {0};
    // Locate each kink on this frame's native baseline before overwriting
    // it. A uniform LUT interpolates straight across an unaligned kink. Fit
    // its two surrounding texels to pass through the exact requested light.
    size_t k = 1;
    float previous_pos = -INFINITY, previous_y = 0;
    for (unsigned j = 1; j < q->count; j++) {
        float b = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, q->source[j]);
        while (k < size && values[k] < b)
            k++;
        if (k < size && b > values[k-1] && values[k] > values[k-1]) {
            cell[j] = k;
            fraction[j] = (b-values[k-1]) / (values[k]-values[k-1]);
            float pos = (float)(k-1) + fraction[j];
            if (pos-previous_pos < 2 && q->output[j] != previous_y)
                return false;
            previous_pos = pos;
            previous_y = q->output[j];
        }
    }
    unsigned hi = 1;
    for (size_t i = 0; i < size; i++) {
        float x = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, values[i]);
        while (hi < q->count && x > q->source[hi])
            hi++;
        float y = q->output[q->count-1];
        if (hi < q->count) {
            float t = (x - q->source[hi-1]) / (q->source[hi] - q->source[hi-1]);
            y = PL_MIX(q->output[hi-1], q->output[hi], PL_CLAMP(t, 0.0f, 1.0f));
        }
        values[i] = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, y);
    }
    for (unsigned j = 1; j < q->count; j++) {
        k = cell[j];
        if (!k)
            continue;
        float t = fraction[j];
        float y = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, q->output[j]);
        float lo = t > 0 ? (y-values[k-1]) / t : INFINITY;
        float upper = t < 1 ? (values[k]-y) / (1-t) : INFINITY;
        float slope = fmaxf(0, fminf(lo, upper));
        values[k-1] = y - t*slope;
        values[k] = y + (1-t)*slope;
    }
    return true;
}


static float cb1_expose_pq(float pq, float exposure)
{
    return pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                         pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pq) * exposure);
}

static void shift_expert_shadows(float *values, const struct tone_lut_params *p)
{
    size_t cells = (p->tone.lut_size - 1) / 4;
    if (!p->shadow_offset || cells < 2)
        return;

    const float step = (p->tone.input_max - p->tone.input_min) / (p->tone.lut_size - 1);
    const float shift = PL_CLAMP(p->shadow_offset / (cells * step), -0.5f, 0.5f);
    /* Warp the lower quarter of the input domain with fixed endpoints.
     * Sample only untouched cells, including when scene offsets change sign. */
    for (size_t j = 1; j < cells; j++) {
        const size_t i = shift > 0 ? cells - j : j;
        const float u = (float) i / cells, v = 1 - u;
        const float at = i - cells * shift * u * v * v;
        const size_t lo = (size_t) at;
        values[i] = PL_MIX(values[lo], values[lo + 1], at - lo);
    }
}

// Keep black fixed. Positive gain needs headroom at the display ceiling,
// but a negative gain moves away from that ceiling, even at source white.
// The two shoulders join the authored curve with a continuous tangent.
static double cm4_sop(double x, const float shape[3])
{
    if (x <= 0)
        return 0;
    x = PL_MIN(x, 1.0);
    const double v = x * (1.0 + shape[0]) + shape[1];
    const double y = v <= 0 ? 0 : shape[2] ? pow(v, 1.0 + shape[2]) : v;
    const double d = y - x, half = 0.5 * x * (d > 0 ? 1 - x : 1);
    return fabs(d) <= half ? y : x + copysign(half * (2 - half / fabs(d)), d);
}

// A cubic on each side of the scene mean. The trim sets the derivative
// at the mean and has zero value and derivative at both scene bounds.
static double cm4_contrast(const struct tone_lut_params *p, size_t i)
{
    const struct pl_tone_map_params *t = &p->tone;
    const double x = PL_MIX((double) t->input_min, t->input_max,
                            (double) i / (t->lut_size - 1));
    const double lo = PL_MAX(t->input_min, p->cm4.min_pq / 4095.0);
    const double hi = p->cm4.max_pq / 4095.0;
    if (hi <= lo)
        return 0;
    // At a boundary only the empty side collapses. Keep the opposite lobe.
    const double avg = PL_CLAMP(t->input_avg, lo, hi);
    const double d = x - avg;
    const double span = d < 0 ? avg - lo : hi - avg;
    if (fabs(d) >= span)
        return 0;
    const double u = 1 - fabs(d) / span;
    return p->mid_bias * d * u * u;
}

// The base curve can be very shallow under heavy compression. Reduce the
// trim only when an adjacent LUT pair would reverse luminance ordering.
static double cm4_contrast_limit(const float *values, const struct tone_lut_params *p)
{
    double strength = 1, prev = cm4_contrast(p, 0);
    for (size_t i = 1; i < p->tone.lut_size; i++) {
        const double next = cm4_contrast(p, i);
        const double step = (double) values[i] - values[i - 1];
        if (prev > next && step < strength * (prev - next))
            strength = PL_MAX(0.0, step / (prev - next));
        prev = next;
    }
    return strength;
}

static void fill_tone_lut(void *data, const struct sh_lut_params *params)
{
    const struct tone_lut_params *p = params->priv;
    float *values = data;
    if (pl_cb1_hdr_mapping_active(p->hdr_mapping)) {
        const float black = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p->tone.output_min);
        for (size_t i = 0; i < p->tone.lut_size; i++) {
            const float pq = (float) i / (p->tone.lut_size - 1);
            const float input = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pq);
            const float corrected = pl_cb1_source_tone_nits(&p->source_tone, input);
            const float output = p->adaptive ? pl_cb1_adaptive_sample(p->adaptive, corrected) :
                pl_cb1_mastered_base(p->hdr_mapping.mode) ?
                pl_cb1_mastered_mapping_sample(p->hdr_mapping, corrected, black) :
                pl_cb1_hdr_mapping_sample(p->hdr_mapping, corrected);
            values[i] = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, fmaxf(black, output));
        }
        return;
    }
    if (p->compressor.ratio) {
        const float black = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p->tone.output_min);
        const float peak = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p->tone.output_max);
        for (size_t i = 0; i < p->tone.lut_size; i++) {
            const float pq = (float) i / (p->tone.lut_size - 1);
            const float nits = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pq);
            const float output = pl_cb1_compressor_sample(p->compressor, nits, black, peak);
            values[i] = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, output);
        }
        return;
    }
    if (p->mapping) {
        const float step = p->tone.input_max / (p->tone.lut_size - 1);
        for (unsigned i = 0; i < p->tone.lut_size; i++) {
            float input = pl_hdr_rescale(PL_HDR_PQ,PL_HDR_NITS,i*step), output;
            if (!pl_cb1_processing_map(p->mapping,input,p->mastering_peak,
                    p->target_peak,p->reference_white,&output)) {
                *p->valid = false;
                return;
            }
            values[i] = pl_hdr_rescale(PL_HDR_NITS,PL_HDR_PQ,output);
        }
    } else {
        pl_tone_map_generate(data, &p->tone);
        shift_expert_shadows(values, p);
        if (!p->correction.count && !p->shape[0] && !p->shape[1] && !p->shape[2] && !p->mid_bias)
            return;
    }
    const double low = p->tone.output_min, range = p->tone.output_max - low;
    if (p->shape[0] || p->shape[1] || p->shape[2] || p->mid_bias) {
        const bool scene_contrast = p->cm4.active && p->mid_bias &&
            (p->cm4.has_scene_avg || p->tone.input_avg_present || p->tone.input_avg > 0);
        const double strength = scene_contrast ? cm4_contrast_limit(values, p) : 0;
        double pivot = 0;
        if (p->mid_bias && !scene_contrast) {
            // Keep the original half-light pivot in the normalized output PQ domain.
            const float black = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p->tone.output_min);
            const float peak = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p->tone.output_max);
            pivot = (pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, (black + peak) * 0.5f) - low) / range;
        }
        for (size_t i = 0; i < p->tone.lut_size; i++) {
            const double delta = strength ? strength * cm4_contrast(p, i) : 0;
            const double x = (values[i] + delta - low) / range, y = 1 - x;
            const double bend = p->shape[1]*y + p->shape[0]*x - 4*p->shape[2]*x*y;
            // Fixed endpoints/tangents guarantee a monotonic shaped curve.
            double z = p->cm4.active ? cm4_sop(x, p->shape) : x + x*x*y*y*bend;
            if (p->mid_bias && pivot > 0 && pivot < 1) {
                // Unit slope at both endpoints, 1 + bias at the pivot.
                // (1-u)^3 * (1-5u) stays in [-0.216, 1] on either side.
                const double d = z - pivot;
                const double u = fabs(d) / (d < 0 ? pivot : 1 - pivot);
                const double w = (1 - u) * (1 - u);
                z += p->mid_bias * d * w*w;
            }
            values[i] = low + range * z;
        }
    }
    if (p->correction.count) {
        // The ordinary film mapper stores a virtual target in its LUT and
        // applies scene exposure on the shader. Compose in physical light so
        // the user correction retains its reference under that exposure.
        if (p->exposure != 1) {
            for (size_t i = 0; i < p->tone.lut_size; i++)
                values[i] = cb1_expose_pq(values[i], p->exposure);
        }
        *p->valid = cb1_apply_curve(values, p->tone.lut_size, &p->correction);
        for (size_t i = 0; i < p->tone.lut_size; i++) {
            if (p->exposure != 1)
                values[i] = cb1_expose_pq(values[i], 1 / p->exposure);
            values[i] = PL_CLAMP(values[i], p->tone.output_min, p->tone.output_max);
        }
    }
}

// A PQ round trip in float can push the displayed black or white across
// a transport half-step. Use the original nits only for a matching bound.
static float cb1_clip_bound(float pq, float nits)
{
    if (nits > 0 && nits <= 10000 && pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, nits) == pq)
        return nits / PL_COLOR_SDR_WHITE;

    return pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, pq);
}

static bool cb1_scene_contained(const struct pl_color_map_args *args,
                                const struct pl_tone_map_params *tone)
{
    if (!args->cb1_cm4.active)
        return false;
    const unsigned code = args->cb1_cm4.max_pq;
    if (code / 4095.0f <= tone->input_max)
        return true;

    // At display white, float PQ may round below the authored 12-bit code.
    // Only recover the physical bound for a matching display Clip domain.
    const float peak = args->dst.hdr.max_luma;
    return tone->function == &pl_tone_map_clip &&
           tone->input_max == tone->output_max && peak > 0 &&
           tone->output_max == pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, peak) &&
           (float) (10000 * cm4_linear(code / 4095.0)) <= peak;
}

static bool valid_expert_tone(const struct pl_tone_map_params *p)
{
    return !(p->input_scaling != PL_HDR_PQ || p->output_scaling != PL_HDR_PQ ||
             (p->function != &pl_tone_map_st2094_10 && p->function != &pl_tone_map_clip) ||
             !isfinite(p->input_min) || !isfinite(p->input_max) || !isfinite(p->input_avg) ||
             !isfinite(p->output_min) || !isfinite(p->output_max) ||
             p->input_min < 0 || p->input_min > p->output_min ||
             p->input_max <= p->input_min || p->input_max > 1 ||
             p->input_avg < 0 || p->input_avg > p->input_max ||
             p->output_min < 0 || p->output_min >= p->output_max ||
             p->output_max > p->input_max || p->lut_size < 2 || p->lut_size > 65536 ||
             p->param != 0 || !isfinite(p->constants.knee_adaptation) ||
             !isfinite(p->constants.knee_minimum) || !isfinite(p->constants.knee_maximum) ||
             !isfinite(p->constants.knee_default) ||
             p->constants.knee_adaptation < 0 || p->constants.knee_adaptation > 1 ||
             p->constants.knee_minimum <= 0 || p->constants.knee_minimum >= .5f ||
             p->constants.knee_maximum <= .5f || p->constants.knee_maximum >= 1 ||
             p->constants.knee_default < p->constants.knee_minimum ||
             p->constants.knee_default > p->constants.knee_maximum);
}

double pl_cb1_cm4_tone_sample(const struct pl_color_map_args *args,
                             float shadow_offset, float mid_bias, double pq)
{
    const struct pl_tone_map_params *t = args ? args->cb1_tone_map : NULL;
    if (!t || !args->cb1_cm4.active || !valid_expert_tone(t) || t->lut_size > 4096 ||
        !isfinite(pq) || !isfinite(shadow_offset) || fabsf(shadow_offset) > 1 ||
        (shadow_offset && t->function != &pl_tone_map_st2094_10) ||
        !isfinite(mid_bias) || fabsf(mid_bias) > 0.5f || args->cb1_cm4.max_pq > 4095 ||
        args->cb1_cm4.min_pq > args->cb1_cm4.max_pq)
        return NAN;

    bool sop = false;
    for (int i = 0; i < 3; i++) {
        if (!isfinite(args->cb1_tone_shape[i]) || fabsf(args->cb1_tone_shape[i]) > 1)
            return NAN;
        sop |= args->cb1_tone_shape[i] != 0;
    }

    const double u = (pq - t->input_min) / (t->input_max - t->input_min);
    const double pos = PL_CLAMP(u, 0, 1) * (t->lut_size - 1);
    const size_t lo = PL_MIN((size_t) pos, t->lut_size - 2);
    if (!mid_bias && (!shadow_offset || lo >= (t->lut_size - 1) / 4)) {
        // Match the native LUT grid even when only two nodes are needed.
        float y[2];
        for (size_t i = 0; i < 2; i++) {
            float x = (float) (lo + i) / (t->lut_size - 1);
            y[i] = pl_tone_map_sample(PL_MIX(t->input_min, t->input_max, x), t);
            if (sop) {
                const double low = t->output_min, range = t->output_max - low;
                y[i] = low + range * cm4_sop((y[i] - low) / range, args->cb1_tone_shape);
            }
        }
        return PL_MIX(y[0], y[1], pos - lo);
    }

    // The contrast bound depends on neighbouring slopes across the whole LUT.
    float lut[4096];
    struct tone_lut_params p = {
        .tone = *t, .cm4 = args->cb1_cm4, .mid_bias = mid_bias,
        .shadow_offset = shadow_offset, .exposure = 1,
    };
    memcpy(p.shape, args->cb1_tone_shape, sizeof(p.shape));
    fill_tone_lut(lut, &(struct sh_lut_params){.priv = &p});
    return PL_MIX(lut[lo], lut[lo + 1], pos - lo);
}

static void fill_display_curve(void *data, const struct sh_lut_params *params)
{
    const struct tone_lut_params *p = params->priv;
    float *values = data;
    const unsigned last = params->width - 1;
    const float step = p->tone.output_max / last;
    for (unsigned i = 0; i < params->width; i++)
        values[i] = i * step;
    *p->valid = cb1_apply_curve(values, params->width, &p->correction);
    // Linear gain in an output-PQ addressed LUT. The mapper can preserve
    // chromaticity in one multiply instead of decoding PQ for each pixel.
    for (unsigned i = 1; i < params->width; i++) {
        float pq = PL_CLAMP(values[i], p->tone.output_min, p->tone.output_max);
        values[i] = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, pq) /
                    pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, i * step);
    }
    values[0] = values[1];
}

static struct pl_tone_map_params cb1_display_reference(
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone)
{
    struct pl_tone_map_params ref = *tone;
    ref.function = &pl_tone_map_st2094_10;
    ref.hdr = (struct pl_hdr_metadata) {0};
    ref.input_avg = ref.input_min = 0;
    ref.input_avg_present = false;
    ref.cb1_cm4_pivot = false;
    ref.input_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, authored->source[authored->count - 1]);
    ref.lut_size = CB1_CURVE_LUT_ENTRIES;
    pl_tone_map_params_infer(&ref);
    ref.input_max = PL_MAX(ref.input_max, ref.output_max);
    return ref;
}

enum pl_cb1_display_lut_status pl_cb1_display_curve_lut(float *gain, size_t entries,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone)
{
    if (!gain || entries != CB1_CURVE_LUT_ENTRIES || !tone ||
        tone->input_scaling != PL_HDR_PQ || tone->output_scaling != PL_HDR_PQ ||
        !(tone->output_min >= 0 && tone->output_max > tone->output_min && tone->output_max <= 1) ||
        !authored || authored->count < 2 || authored->count > PL_ARRAY_SIZE(authored->source))
        return PL_CB1_DISPLAY_LUT_INVALID;

    bool valid = true;
    struct tone_lut_params p = {.tone=cb1_display_reference(authored, tone), .valid=&valid};
    if (!cb1_calibrate_curve(authored, &p.tone, &p.correction))
        return PL_CB1_DISPLAY_LUT_INVALID;
    if (!p.correction.count)
        return PL_CB1_DISPLAY_LUT_NEUTRAL;
    fill_display_curve(gain, &(struct sh_lut_params){.width=entries, .priv=&p});
    return valid ? PL_CB1_DISPLAY_LUT_READY : PL_CB1_DISPLAY_LUT_INVALID;
}

bool pl_shader_cb1_display_curve(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone,
    const struct pl_raw_primaries *primaries)
{
    return pl_shader_cb1_display_curve_at_cap(sh,state,authored,tone,primaries,0);
}

// Interpolating a gain can overshoot even on a constant-light segment.
// Each ramp contributes its rise only over its own interval. Their sum
// interpolates display light without a per-pixel search or PQ round trip.
static void cb1_display_segments(pl_shader sh, const struct pl_cb1_luminance_curve *q,
                                 float floor, float peak)
{
    GLSL("float cb1_out = "$";\n", SH_FLOAT_DYN(q->output[0] / PL_COLOR_SDR_WHITE));
    for (unsigned i = 1; i < q->count; i++) {
        const float rise = q->output[i] - q->output[i - 1];
        const float ramp[] = {
            q->source[i - 1] / PL_COLOR_SDR_WHITE,
            rise > 0 ? PL_COLOR_SDR_WHITE / (q->source[i] - q->source[i - 1]) : 0,
            rise / PL_COLOR_SDR_WHITE,
        };
        ident_t r = sh_var(sh, (struct pl_shader_var) {
            .var = pl_var_vec3("ramp"), .data = ramp, .dynamic = true,
        });
        GLSL("cb1_out += clamp((cb1_y - "$".x) * "$".y, 0.0, 1.0) * "$".z;\n", r, r, r);
    }
    // Keep an authored white exact at a transport rounding boundary.
    const float black = PL_CLAMP(q->output[0] / PL_COLOR_SDR_WHITE, floor, peak);
    const float white = PL_CLAMP(q->output[q->count - 1] / PL_COLOR_SDR_WHITE, black, peak);
    GLSL("if (all(lessThanEqual(color.rgb, vec3("$")))) cb1_out = "$";\n"
         "if (all(greaterThanEqual(color.rgb, vec3("$")))) cb1_out = "$";\n"
         "float cb1_gain = cb1_y > 0.0 ? clamp(cb1_out, "$", "$") / cb1_y : 0.0;\n",
         SH_FLOAT_DYN(floor), SH_FLOAT_DYN(black), SH_FLOAT_DYN(peak), SH_FLOAT_DYN(white),
         SH_FLOAT_DYN(black), SH_FLOAT_DYN(white));
}

bool pl_shader_cb1_display_curve_at_cap(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone,
    const struct pl_raw_primaries *primaries, float linear_cap)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0) || !state || !tone || !primaries ||
        !authored || authored->count < 2 || authored->count > PL_ARRAY_SIZE(authored->source))
        return false;
    struct sh_color_map_obj *obj = SH_OBJ(sh, state, PL_SHADER_OBJ_COLOR_MAP,
        struct sh_color_map_obj, sh_color_map_uninit);
    if (!obj)
        return false;
    struct pl_tone_map_params ref = cb1_display_reference(authored, tone);
    const bool changed = linear_cap != obj->display_curve.cap ||
                         !pl_tone_map_params_equal(&ref, &obj->display_curve.reference) ||
                         !cb1_curve_equal(authored, &obj->display_curve.authored);

    if (changed) {
        struct pl_cb1_luminance_curve correction;
        if (!cb1_calibrate_curve(authored, &ref, &correction))
            return false;
        obj->display_curve.reference = ref;
        obj->display_curve.authored = *authored;
        obj->display_curve.correction = correction;
        obj->display_curve.cap = linear_cap;
    }
    const struct pl_cb1_luminance_curve *q = &obj->display_curve.correction;
    if (!q->count)
        return true;

    const pl_matrix3x3 xyz = pl_get_rgb2xyz_matrix(primaries);
    const float peak = linear_cap>0 ? linear_cap :
        pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, ref.output_max);
    GLSL("{\nfloat cb1_y = dot(color.rgb, vec3("$","$","$"));\n",
         SH_FLOAT_DYN(xyz.m[1][0]), SH_FLOAT_DYN(xyz.m[1][1]), SH_FLOAT_DYN(xyz.m[1][2]));
    if (linear_cap > 0) {
        cb1_display_segments(sh, q, cb1_clip_bound(ref.output_min, q->output[0]), peak);
    } else {
        bool valid = true;
        struct tone_lut_params lut_params = {.tone=ref, .valid=&valid, .correction=*q};
        pl_fmt fmt = pl_find_fmt(SH_GPU(sh), PL_FMT_FLOAT, 1, 32, 32,
                                 PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR);
        if (!fmt)
            return false;
        ident_t lut = sh_lut(sh, sh_lut_params(
            .object = &obj->display_curve.lut,
            .var_type = PL_VAR_FLOAT, .fmt = fmt, .lut_type = SH_LUT_TEXTURE,
            .method = SH_LUT_LINEAR, .width = CB1_CURVE_LUT_ENTRIES, .comps = 1,
            .update = changed, .dynamic = true, .fill = fill_display_curve, .priv = &lut_params,
        ));
        if (!lut || !valid) {
            pl_shader_obj_destroy(&obj->display_curve.lut);
            obj->display_curve.reference = (struct pl_tone_map_params) {0};
            return false;
        }
        GLSL("vec3 cb1_y_pq = vec3(max(cb1_y, 0.0) * %f);\n", PL_COLOR_SDR_WHITE / 10000);
        cb1_pq_oetf(sh, "cb1_y_pq");
        GLSL("float cb1_gain = "$"(clamp(cb1_y_pq.x * "$", 0.0, 1.0));\n",
             lut, SH_FLOAT_DYN(1 / ref.output_max));
    }
    GLSL(
         "float cb1_max = max(max(color.r, color.g), color.b);\n"
         "float cb1_limit = "$" / max(cb1_max, 1e-8);\n"
         "bvec3 cb1_top = equal(color.rgb,vec3(cb1_max));\n"
         "color.rgb *= min(cb1_gain,cb1_limit);\n",
         SH_FLOAT_DYN(peak));
    if (linear_cap>0)
        GLSL("if(cb1_gain>=cb1_limit && cb1_max>0.0) "
             "color.rgb=mix(color.rgb,vec3("$"),cb1_top);\n",SH_FLOAT_DYN(peak));
    GLSL("}\n");
    return !pl_shader_is_failed(sh);
}

float pl_cb1_standard_mapping_sample(enum pl_cb1_base_mode mode, float nits)
{
    if (nits <= 0)
        return 0;
    if (mode == PL_CB1_BASE_BT2408)
        return fminf(203, nits * 2.03f);
    const bool inverse = mode == PL_CB1_BASE_BT2446A_INVERSE;
    const struct pl_tone_map_params params = {
        .function = &pl_tone_map_bt2446a,
        .constants = {PL_TONE_MAP_CONSTANTS},
        .input_scaling = PL_HDR_NITS,
        .output_scaling = PL_HDR_NITS,
        .input_max = inverse ? 100 : 1000,
        .output_max = inverse ? 1000 : 100,
    };
    return pl_tone_map_sample(nits, &params);
}

static void fill_sdr_inverse_lut(void *data, const struct sh_lut_params *params)
{
    float *gain = data;
    for (unsigned i = 1; i < params->width; i++) {
        const float x = (float) i / (params->width - 1);
        const float nits = x * x * PL_CB1_SDR_SUPERWHITE_NITS;
        gain[i] = pl_cb1_standard_mapping_sample(PL_CB1_BASE_BT2446A_INVERSE, nits) / nits;
    }
    gain[0] = gain[1];
}

bool pl_shader_cb1_sdr_preset(pl_shader sh, pl_shader_obj *state, enum pl_cb1_base_mode mode)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0) || !pl_cb1_standard_sdr_expansion(mode))
        return false;

    const float cap = (mode == PL_CB1_BASE_BT2408 ? 203 : 1000) / PL_COLOR_SDR_WHITE;
    // The SDR hook supplies code-white-normalized linear RGB.
    GLSL("{vec3 cb1_rgb=max(color.rgb,0.0)*"$"; float cb1_gain=2.03;\n",
         SH_FLOAT(100.0f / PL_COLOR_SDR_WHITE));
    if (mode == PL_CB1_BASE_BT2446A_INVERSE) {
        struct sh_color_map_obj *obj = SH_OBJ(sh, state, PL_SHADER_OBJ_COLOR_MAP,
            struct sh_color_map_obj, sh_color_map_uninit);
        if (!obj)
            return false;
        ident_t lut = sh_lut(sh, sh_lut_params(
            .object = &obj->sdr_inverse_lut, .var_type = PL_VAR_FLOAT,
            .lut_type = SH_LUT_TEXTURE, .method = SH_LUT_LINEAR,
            .width = CB1_CURVE_LUT_ENTRIES, .comps = 1,
            .fill = fill_sdr_inverse_lut,
        ));
        if (!lut)
            return false;
        GLSL("float cb1_y=dot(cb1_rgb,vec3(.2627,.6780,.0593));\n"
             "cb1_gain="$"(sqrt(clamp(cb1_y * "$",0.0,1.0)));\n",
             lut, SH_FLOAT(PL_COLOR_SDR_WHITE / PL_CB1_SDR_SUPERWHITE_NITS));
    }
    GLSL("float cb1_top=max(max(cb1_rgb.r,cb1_rgb.g),cb1_rgb.b);\n"
         "color.rgb=cb1_rgb*min(cb1_gain,"$"/max(cb1_top,1e-8));}\n", SH_FLOAT(cap));
    return !pl_shader_is_failed(sh);
}

static void fill_processing_lut(void *data, const struct sh_lut_params *params)
{
    const struct pl_cb1_processing *p = params->priv;
    float *values = data;
    for (unsigned i = 0; i < params->width; i++) {
        const float u = (float)i / (params->width - 1);
        // Fourth-root address provides resolution at calibrated display black.
        const float x = (u*u)*(u*u);
        values[i] = pl_cb1_processing_luma(p,x);
    }
}

static void fill_imported_processing_lut(void *data, const struct sh_lut_params *params)
{
    const struct pl_cb1_processing *p=params->priv;
    float *values=data;
    for (unsigned i=0;i<params->width;i++) {
        for (unsigned c=0;c<3;c++)
            values[4*i+c]=p->lut[3*i+c];
        values[4*i+3]=1;
    }
}

bool pl_shader_cb1_apply_processing(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *p, const struct pl_raw_primaries *primaries,
    float peak_nits)
{
    return pl_shader_cb1_apply_processing_at_cap(sh,state,p,primaries,
        peak_nits,peak_nits/PL_COLOR_SDR_WHITE);
}

bool pl_shader_cb1_apply_processing_at_cap(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *p, const struct pl_raw_primaries *primaries,
    float peak_nits, float peak)
{
    return pl_shader_cb1_apply_processing_bounded(sh,state,p,primaries,peak_nits,peak,0);
}

bool pl_shader_cb1_apply_processing_bounded(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *p, const struct pl_raw_primaries *primaries,
    float peak_nits, float peak, float creative_peak_nits)
{
    if (!pl_cb1_processing_controls_valid(p))
        return false;
    if (!pl_cb1_processing_active(p))
        return true;
    if (!state || !primaries || !isfinite(peak_nits) || peak_nits <= 0 ||
        !isfinite(peak) || peak <= 0 ||
        !pl_cb1_quick_tone_matches_peak(p,peak_nits) || pl_cb1_processing_value(p,PL_CB1_TWEAK_MAPPING) ||
        !sh_require(sh,PL_SHADER_SIG_COLOR,0,0))
        return false;
    const bool luma = pl_cb1_processing_luma_active(p);
    const bool colour = pl_cb1_processing_stage_active(p,PL_CB1_COLOR_MASK);
    const bool calibration = pl_cb1_processing_scalar_stage_active(p,PL_CB1_CALIBRATION_MASK);
    const bool imported = p->lut_count != 0;
    if (!imported)
        peak = peak_nits/PL_COLOR_SDR_WHITE;
    if (!luma && !colour && !calibration && !imported)
        return true;
    ident_t weights = NULL_IDENT;
    if (luma || colour) {
        const pl_matrix3x3 xyz = pl_get_rgb2xyz_matrix(primaries);
        weights = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_processing_weights"),.data=xyz.m[1],.dynamic=true});
    }
    GLSL("{\nvec3 rgb = color.rgb / "$";\n",SH_FLOAT_DYN(peak));
    // Near the ceiling subtract first. A reciprocal multiply can otherwise
    // send the preceding representable value to 1, skipping the last segment
    // of a narrow CLF. The difference near the cap is exact in binary32.
    if (imported)
        GLSL("rgb = mix(rgb,vec3(1.0)+(color.rgb-"$")/"$",greaterThan(rgb,vec3(0.5)));\n",
             SH_FLOAT_DYN(peak),SH_FLOAT_DYN(peak));
    // Before artistic stages, project out-of-gamut creative output at fixed
    // luma, rather than change hue via independent channel clipping.
    if (luma || colour) {
        GLSL("float cb1_y = clamp(dot(rgb,"$"),0.0,1.0);\n"
             "vec3 cb1_chroma = rgb-cb1_y;\n"
             "vec3 cb1_bound = max(cb1_chroma / max(1.0-cb1_y,1e-10), -cb1_chroma / max(cb1_y,1e-10));\n"
             "rgb = vec3(cb1_y) + cb1_chroma / max(1.0,max(cb1_bound.x,max(cb1_bound.y,cb1_bound.z)));\n",
             weights);
    }
    ident_t lut = NULL_IDENT, imported_lut = NULL_IDENT;
    if (luma || imported) {
        struct sh_color_map_obj *obj = SH_OBJ(sh,state,PL_SHADER_OBJ_COLOR_MAP,
            struct sh_color_map_obj,sh_color_map_uninit);
        if (!obj)
            return false;
        if (luma) {
            const struct pl_cb1_processing *key = &obj->processing.luma_key;
            bool changed = !obj->processing.lut ||
                memcmp(&p->quick,&key->quick,sizeof p->quick);
            for (unsigned i = 0; !changed && i < PL_CB1_TWEAK_MAPPING; i++)
                changed = pl_cb1_processing_value(p,i) != pl_cb1_processing_value(key,i);
            pl_fmt fmt = pl_find_fmt(SH_GPU(sh),PL_FMT_FLOAT,1,32,32,PL_FMT_CAP_SAMPLEABLE|PL_FMT_CAP_LINEAR);
            if (!fmt)
                return false;
            lut = sh_lut(sh,sh_lut_params(
                .object=&obj->processing.lut,.var_type=PL_VAR_FLOAT,.fmt=fmt,
                .lut_type=SH_LUT_TEXTURE,.method=SH_LUT_LINEAR,.width=PL_CB1_LUT_MAX,.comps=1,
                .update=changed,.dynamic=true,.fill=fill_processing_lut,.priv=(void *)p,
            ));
            if (!lut)
                return false;
            obj->processing.luma_key = *p;
            obj->processing.luma_key.lut = NULL;
        }
        if (imported) {
            // Profile revision changes can be unrelated to calibration. Only
            // upload a different immutable sample grid; the domain uses uniforms.
            const bool new_source = !obj->processing.imported_lut ||
                !p->profile_id || !p->profile_revision ||
                p->profile_id != obj->processing.imported_id ||
                p->profile_revision != obj->processing.imported_revision ||
                p->lut_count != obj->processing.imported_count;
            uint64_t signature = obj->processing.imported_signature;
            if (new_source) {
                if (!pl_cb1_processing_valid(p))
                    return false;
                signature = pl_mem_hash(p->lut,p->lut_count*3*sizeof(float));
            }
            const bool changed = !obj->processing.imported_lut ||
                signature != obj->processing.imported_signature ||
                p->lut_count != obj->processing.imported_count;
            // Imported calibration requires float interpolation, not the
            // texture filter's implementation-dependent subtexel precision.
            pl_fmt fmt = pl_find_fmt(SH_GPU(sh),PL_FMT_FLOAT,4,32,32,PL_FMT_CAP_SAMPLEABLE);
            if (!fmt)
                return false;
            imported_lut = sh_lut(sh,sh_lut_params(
                .object=&obj->processing.imported_lut,.var_type=PL_VAR_FLOAT,.fmt=fmt,
                .lut_type=SH_LUT_TEXTURE,.method=SH_LUT_NONE,.width=p->lut_count,.comps=4,
                .update=changed,.dynamic=true,.fill=fill_imported_processing_lut,.priv=(void *)p,
            ));
            if (!imported_lut)
                return false;
            obj->processing.imported_id = p->profile_id;
            obj->processing.imported_revision = p->profile_revision;
            obj->processing.imported_signature = signature;
            obj->processing.imported_count = p->lut_count;
        }
    }
    if (luma) {
        GLSL("float cb1_mapped = "$"(sqrt(sqrt(cb1_y)));\n",lut);
        if (creative_peak_nits > 0 && creative_peak_nits < peak * PL_COLOR_SDR_WHITE)
            GLSL("cb1_mapped = min(cb1_mapped,"$");\n",
                 SH_FLOAT_DYN(creative_peak_nits / (peak * PL_COLOR_SDR_WHITE)));
        GLSL("cb1_chroma = cb1_y > 0.0 ? (rgb-cb1_y) * (cb1_mapped/cb1_y) : vec3(0.0);\n"
             "cb1_bound = max(cb1_chroma / max(1.0-cb1_mapped,1e-10), -cb1_chroma / max(cb1_mapped,1e-10));\n"
             "rgb = vec3(cb1_mapped) + cb1_chroma / max(1.0,max(cb1_bound.x,max(cb1_bound.y,cb1_bound.z)));\n");
    }
    if (colour) {
        float packed[4][4]={{0}};
        ident_t vars[4];
        for (unsigned i = 0; i < 15; i++)
            packed[i/4][i%4]=pl_cb1_processing_value(p,PL_CB1_TWEAK_SATURATION+i);
        for (unsigned i = 0; i < 4; i++)
            vars[i]=sh_var(sh,(struct pl_shader_var){
                .var=pl_var_vec4("cb1_processing_values"),.data=packed[i],.dynamic=true});
        GLSLH("%s",PL_CB1_COLOR_GLSL);
        GLSL("rgb = cb1_processing_color(rgb,"$","$","$","$","$");\n",
             weights,vars[0],vars[1],vars[2],vars[3]);
    }
    if (calibration) {
        float gain[3], offset[3];
        for (unsigned c = 0; c < 3; c++) {
            gain[c] = pl_cb1_processing_value(p,PL_CB1_TWEAK_RED_GAIN+c);
            offset[c] = pl_cb1_processing_value(p,PL_CB1_TWEAK_RED_OFFSET+c);
        }
        const float levels[3] = {
            pl_cb1_processing_value(p,PL_CB1_TWEAK_WHITE_LEVEL),
            pl_cb1_processing_value(p,PL_CB1_TWEAK_BLACK_LEVEL),
            1 / pl_cb1_processing_value(p,PL_CB1_TWEAK_GAMMA),
        };
        ident_t g = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_calibration_gain"),.data=gain,.dynamic=true});
        ident_t o = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_calibration_offset"),.data=offset,.dynamic=true});
        ident_t v = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_calibration_levels"),.data=levels,.dynamic=true});
        GLSLH("%s",PL_CB1_CALIBRATION_GLSL);
        GLSL("rgb = cb1_processing_calibration(rgb,"$","$","$");\n",g,o,v);
    }
    if (imported) {
        ident_t minimum = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_lut_min"),.data=p->lut_min,.dynamic=true});
        ident_t maximum = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec3("cb1_lut_max"),.data=p->lut_max,.dynamic=true});
        GLSL("vec3 cb1_lut_addr = clamp((rgb-"$")/("$"-"$"),0.0,1.0);\n"
             "cb1_lut_addr = mix(cb1_lut_addr,vec3(0.0),lessThanEqual(rgb,"$"));\n"
             "cb1_lut_addr = mix(cb1_lut_addr,vec3(1.0),greaterThanEqual(rgb,"$"));\n",
             minimum,maximum,minimum,minimum,maximum);
        if (p->lut_count == 2) {
            GLSL("rgb = mix("$"(0).rgb,"$"(1).rgb,cb1_lut_addr);\n",
                 imported_lut,imported_lut);
        } else {
            GLSL("vec3 pos = cb1_lut_addr * %d.0;\n"
                 "ivec3 lo = ivec3(pos), hi = min(lo+ivec3(1),ivec3(%d));\n"
                 "vec3 a = vec3("$"(lo.x).r,"$"(lo.y).g,"$"(lo.z).b);\n"
                 "vec3 b = vec3("$"(hi.x).r,"$"(hi.y).g,"$"(hi.z).b);\n"
                 "rgb = mix(a,b,fract(pos));\n",
                 p->lut_count-1,p->lut_count-1,
                 imported_lut,imported_lut,imported_lut,imported_lut,imported_lut,imported_lut);
        }
    }
    GLSL("color.rgb = rgb * "$";\n}\n",SH_FLOAT_DYN(peak));
    return !pl_shader_is_failed(sh);
}

static float processing_peak(struct pl_color_space *dst)
{
    float peak=0;
    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color=dst,.metadata=PL_HDR_METADATA_HDR10,.scaling=PL_HDR_NITS,.out_max=&peak));
    return peak;
}

static void sample_studio_peak(pl_shader sh, pl_buf buffer,
    const struct pl_raw_primaries *primaries, const float rect[4], unsigned offset, float nits_per_unit)
{
    if (!buffer || !primaries || !sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    const int count = buffer->params.size >= PL_CB1_SCOPE_WORDS * sizeof(uint32_t)
        ? PL_CB1_SCOPE_WORDS : 256 * PL_MIN(buffer->params.size / (256 * sizeof(uint32_t)), 3u);
    if (offset + 256u > (unsigned) count)
        return;
    ident_t table = NULL_IDENT;
    for (int i = 0; i < sh->descs.num; i++) {
        const struct pl_shader_desc *d = &sh->descs.elem[i];
        if (d->binding.object == buffer && d->desc.type == PL_DESC_BUF_STORAGE &&
            d->num_buffer_vars == 1 && d->buffer_vars[0].var.dim_a == count) {
            table = sh_ident_unpack(d->buffer_vars[0].var.name);
            break;
        }
    }
    if (!table) {
        struct pl_buffer_var bins = {.var = pl_var_uint("cb1_studio_peak")};
        bins.var.dim_a = count;
        bins.layout = pl_std430_layout(0, &bins.var);
        sh_desc(sh, (struct pl_shader_desc){
            .desc = {.name="CB1StudioPeak", .type=PL_DESC_BUF_STORAGE,
                     .access=PL_DESC_ACCESS_READWRITE},
            .binding.object=buffer, .buffer_vars=&bins, .num_buffer_vars=1});
        table = sh_ident_unpack(sh->descs.elem[sh->descs.num-1].buffer_vars[0].var.name);
    }
    const pl_matrix3x3 xyz = pl_get_rgb2xyz_matrix(primaries);
    ident_t weights = sh_var(sh,(struct pl_shader_var){
        .var=pl_var_vec3("studio_peak_weights"),.data=xyz.m[1],.dynamic=true});
    int width = 0, height = 0;
    pl_shader_output_size(sh, &width, &height);
    if (count == PL_CB1_SCOPE_WORDS && (rect || (width > 0 && height > 0))) {
        const float full[4] = {0, 0, width, height};
        const float *bounds = rect ? rect : full;
        const float span[2] = {bounds[2]-bounds[0], bounds[3]-bounds[1]};
        if (span[0] <= 0.0f || span[1] <= 0.0f)
            return;
        const float dimensions[2] = {PL_CB1_SCOPE_WIDTH, PL_CB1_SCOPE_HEIGHT};
        const float interval[2] = {dimensions[0]/span[0], dimensions[1]/span[1]};
        ident_t area = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec4("studio_scope_area"),.data=bounds,.dynamic=true});
        ident_t pitch = sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec2("studio_scope_pitch"),.data=interval,.dynamic=true});
        // Only a pixel on the leading edge of each cell reaches storage.
        // Onscreen's peak banks use the same samples while the analyzer is open.
        GLSL("{vec2 pos=gl_FragCoord.xy; vec4 area="$";\n"
             "if(all(greaterThanEqual(pos,area.xy))&&all(lessThan(pos,area.zw))){\n"
             "vec2 sample_pos=(pos-area.xy)*"$";\n"
             "if(all(lessThan(fract(sample_pos),"$"))){\n"
             "uvec2 cell=min(uvec2(sample_pos),uvec2(%uu,%uu));\n"
             "float scope_units=" $ ";\n"
             "float luma=dot(color.rgb," $ ")*scope_units;\n"
             "if(!isnan(luma)&&!isinf(luma)){\n"
             "uint value=floatBitsToUint(max(0.0,luma))+1u;\n"
             "atomicMax("$"[%uu+((cell.x+37u*cell.y)&255u)],value);\n",
             area,pitch,pitch,PL_CB1_SCOPE_WIDTH-1,PL_CB1_SCOPE_HEIGHT-1,
             SH_FLOAT_DYN(nits_per_unit),weights,table,offset);
        if (offset != 0) {
            const unsigned signal = offset == 256;
            // The first valid sample records the matrix even if the scope origin is clipped.
            const unsigned matrix = PL_CB1_SCOPE_MATRIX_START + signal * 9;
            GLSL("if(atomicCompSwap("$"[%uu],0u,1u)==0u){\n",
                 table,PL_CB1_SCOPE_MATRIX_READY+signal);
            for (unsigned row = 0; row < 3; ++row) {
                ident_t coefficients = sh_var(sh,(struct pl_shader_var){
                    .var=pl_var_vec3("studio_scope_xyz"),.data=xyz.m[row],.dynamic=true});
                for (unsigned col = 0; col < 3; ++col)
                    GLSL("{ "$"[%uu]=floatBitsToUint("$"[%u]); }\n",
                         table,matrix+row*3+col,coefficients,col);
            }
            GLSL("}\n");
            const unsigned bank = signal * PL_CB1_SCOPE_PIXELS;
            GLSL("uint scope_cell=cell.x+%uu*cell.y;\n"
                 "atomicMax("$"[%uu+scope_cell],value);\n"
                 "vec3 scope_rgb=clamp(color.rgb*(scope_units/10000.0),0.0,1.0);\n",
                 PL_CB1_SCOPE_WIDTH,table,768+bank);
            cb1_pq_oetf(sh, "scope_rgb");
            // Zero is missing; a packed black RGB sample is one.
            GLSL("uvec3 scope_code=uvec3(clamp(scope_rgb,0.0,1.0)*1023.0+0.5);\n"
                 "uint scope_packed=scope_code.r|(scope_code.g<<10u)|(scope_code.b<<20u);\n"
                 "atomicMax("$"[%uu+scope_cell],scope_packed+1u);\n",
                 table,PL_CB1_SCOPE_RGB_START+bank);
        }
        GLSL("}}}}\n");
        return;
    }
    // Sparse regular sample of the actual film shader; striped buckets avoid
    // contention on a single global atomic. Zero is reserved for no sample.
    GLSL("{ vec2 pos=gl_FragCoord.xy; uvec2 p=uvec2(pos); if (((p.x|p.y)&7u)==0u");
    if (rect) {
        ident_t area=sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec4("studio_peak_area"),.data=rect,.dynamic=true});
        GLSL(" && all(greaterThanEqual(pos,"$".xy)) && all(lessThan(pos,"$".zw))",area,area);
    }
    GLSL(") {\n"
         "float v=dot(color.rgb,"$ ")*"$";\n"
         "if (!isnan(v) && !isinf(v)) atomicMax("$"[%uu+(((p.x>>3u)+37u*(p.y>>3u))&255u)],v<=0.0?1u:floatBitsToUint(v)+1u);\n"
         "}}\n",weights,SH_FLOAT_DYN(nits_per_unit),table,offset);
}

void pl_shader_cb1_sample_peak(pl_shader sh, pl_buf buffer,
    const struct pl_raw_primaries *primaries, const float rect[4])
{
    sample_studio_peak(sh,buffer,primaries,rect,0,PL_COLOR_SDR_WHITE);
}

void pl_shader_cb1_sample_output_peak(pl_shader sh, pl_buf buffer,
    const struct pl_raw_primaries *primaries, const float rect[4])
{
    sample_studio_peak(sh,buffer,primaries,rect,256,PL_COLOR_SDR_WHITE);
}

void pl_shader_cb1_sample_source_peak(pl_shader sh, pl_buf buffer,
    const struct pl_color_space *source, bool prelinearized, const float rect[4])
{
    if (!buffer || buffer->params.size < 768 * sizeof(uint32_t))
        return;
    if (!prelinearized) {
        GLSL("{ vec4 cb1_source_signal=color;\n");
        pl_shader_linearize(sh,source);
    }
    float nits_per_unit = PL_COLOR_SDR_WHITE;
    if (source->transfer != PL_COLOR_TRC_LINEAR && !pl_color_transfer_is_hdr(source->transfer)) {
        // The SDR source graph uses 100 nits at signal white regardless of rendering white.
        float nominal_white = 0;
        pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
            .color = source, .metadata = PL_HDR_METADATA_HDR10,
            .scaling = PL_HDR_NORM, .out_max = &nominal_white));
        if (nominal_white > 0)
            nits_per_unit = 100.0f / nominal_white;
    }
    sample_studio_peak(sh,buffer,pl_raw_primaries_get(source->primaries),rect,512,nits_per_unit);
    if (!prelinearized)
        GLSL("color=cb1_source_signal; }\n");
}

void pl_shader_cb1_dynamic_cap(pl_shader sh, float nits)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    GLSL("{float peak=max(max(color.r,color.g),max(color.b,1e-8));"
         "color.rgb*=min(1.0,"$"/peak);}\n",SH_FLOAT_DYN(nits / PL_COLOR_SDR_WHITE));
}

void pl_shader_cb1_sample_dynamic_peak(pl_shader sh, pl_buf buffer,
    const struct pl_color_space *source, bool prelinearized, const float rect[4])
{
    if (!buffer || buffer->params.size < PL_CB1_DYNAMIC_BINS * sizeof(uint32_t) ||
        !sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    if (!prelinearized) {
        GLSL("{vec4 cb1_dynamic_signal=color;\n");
        pl_shader_linearize(sh, source);
    }
    struct pl_buffer_var bins = {.var = pl_var_uint("cb1_dynamic_histogram")};
    const bool extended = buffer->params.size >= PL_CB1_DYNAMIC_WORDS * sizeof(uint32_t);
    bins.var.dim_a = extended ? PL_CB1_DYNAMIC_WORDS : PL_CB1_DYNAMIC_BINS;
    bins.layout = pl_std430_layout(0, &bins.var);
    sh_desc(sh, (struct pl_shader_desc){
        .desc = {.name="CB1DynamicPeak", .type=PL_DESC_BUF_STORAGE,
                 .access=PL_DESC_ACCESS_READWRITE},
        .binding.object=buffer, .buffer_vars=&bins, .num_buffer_vars=1});
    ident_t table = sh_ident_unpack(sh->descs.elem[sh->descs.num-1].buffer_vars[0].var.name);
    const pl_matrix3x3 xyz = pl_get_rgb2xyz_matrix(pl_raw_primaries_get(source->primaries));
    ident_t weights = sh_var(sh,(struct pl_shader_var){
        .var=pl_var_vec3("dynamic_peak_weights"),.data=xyz.m[1],.dynamic=true});
    // One deterministic sample per 16x16 tile. Cycle both phases across
    // adjacent tiles. The phase matrix has an odd determinant, so each
    // phase pair occurs once per 16x16 tile group, including diagonals.
    GLSL("{vec2 pos=gl_FragCoord.xy; uvec2 p=uvec2(pos); uvec2 tile=p>>4u;"
         "uvec2 phase=uvec2(5u*tile.y+2u*tile.x+8u,7u*tile.x+11u*tile.y+8u)&15u;"
         "if(all(equal(p&15u,phase))");
    if (rect) {
        ident_t area=sh_var(sh,(struct pl_shader_var){
            .var=pl_var_vec4("dynamic_peak_area"),.data=rect,.dynamic=true});
        GLSL(" && all(greaterThanEqual(pos,"$".xy)) && all(lessThan(pos,"$".zw))",area,area);
    }
    GLSL("){float v=dot(color.rgb,"$")*"$"; "
         "if(!isinf(v) && !isnan(v)){v=clamp(v,0.0,10000.0);"
         "atomicAdd("$"[v>0.001?%s:0u],1u);\n",
         weights, SH_FLOAT_DYN(PL_COLOR_SDR_WHITE), table, PL_CB1_DYNAMIC_BIN_GLSL);
    if (extended) {
        GLSL("float pq_y=pow(v/10000.0,%f);"
             "uint q=uint(round(65535.0*pow((%f+%f*pq_y)/(1.0+%f*pq_y),%f)));"
             "atomicMax("$"[%d],uint(round(v*65536.0)));"
             "uint old=atomicAdd("$"[%d],q);"
             "if(old+q<old) atomicAdd("$"[%d],1u);\n",
             PQ_M1, PQ_C1, PQ_C2, PQ_C3, PQ_M2, table, PL_CB1_DYNAMIC_MAX,
             table, PL_CB1_DYNAMIC_SUM, table, PL_CB1_DYNAMIC_CARRY);
    }
    GLSL("}}}\n");
    if (!prelinearized)
        GLSL("color=cb1_dynamic_signal;}\n");
}

static bool apply_target_processing(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *processing,struct pl_color_space *dst, pl_buf studio_peak,
    const float rect[4], float creative_peak, bool dynamic_compression, ident_t expansion_bound)
{
    if (studio_peak)
        pl_shader_cb1_sample_peak(sh,studio_peak,pl_raw_primaries_get(dst->primaries),rect);
    // The profile/LUT lives in the shader's actual RGB channel basis, not
    // the separate mastering-primaries gamut carried in signal metadata.
    const float domain = processing_peak(dst);
    if (pl_cb1_processing_active(processing) && !pl_shader_cb1_apply_processing_bounded(sh,state,processing,
            pl_raw_primaries_get(dst->primaries),domain,domain/PL_COLOR_SDR_WHITE,creative_peak))
        return false;
    if (dynamic_compression)
        pl_shader_cb1_dynamic_cap(sh, creative_peak);
    if (expansion_bound) {
        GLSL("{float peak=max(max(color.r,color.g),max(color.b,1e-8));"
             "color.rgb*=min(1.0,"$"/peak);}", expansion_bound);
    }
    if (studio_peak)
        pl_shader_cb1_sample_output_peak(sh,studio_peak,pl_raw_primaries_get(dst->primaries),rect);
    return true;
}

static void fill_gamut_lut(void *data, const struct sh_lut_params *params)
{
    const struct pl_gamut_map_params *lut_params = params->priv;
    const int lut_size = params->width * params->height * params->depth;
    void *tmp = pl_alloc(NULL, lut_size * sizeof(float) * lut_params->lut_stride);
    pl_gamut_map_generate(tmp, lut_params);

    // Convert to 16-bit unsigned integer for GPU texture
    const float *in = tmp;
    uint16_t *out = data;
    // Preserve the authored CB1 gamut LUT's established chroma quantization.
    const int bias = lut_params->function == &pl_cb1_gamut_map_perceptual ? 32767 : 32768;
    pl_assert(lut_params->lut_stride == 3);
    pl_assert(params->comps == 4);
    for (int i = 0; i < lut_size; i++) {
        out[0] = PL_CLAMP(roundf(in[0] * UINT16_MAX), 0, UINT16_MAX);
        out[1] = PL_CLAMP(roundf(in[1] * UINT16_MAX + bias), 0, UINT16_MAX);
        out[2] = PL_CLAMP(roundf(in[2] * UINT16_MAX + bias), 0, UINT16_MAX);
        out[3] = 0;
        in  += 3;
        out += 4;
    }

    pl_free(tmp);
}

unsigned pl_cb1_expert_tone_abi(void)
{
    return PL_CB1_EXPERT_TONE_ABI;
}

static void shader_color_map_ex(pl_shader sh, const struct pl_color_map_params *params,
                               const struct pl_color_map_args *args,
                               const struct pl_cb1_luminance_curve *authored, pl_buf studio_peak, const float rect[4],
                               float shadow_offset, float mid_bias)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    const struct pl_cb1_processing *processing = authored ? authored->processing : NULL;
    if (!pl_cb1_processing_controls_valid(processing)) {
        SH_FAIL(sh,"Invalid CB1 processing controls");
        return;
    }
    const unsigned mapping = pl_cb1_processing_value(processing,PL_CB1_TWEAK_MAPPING);
    const struct pl_cb1_compressor compressor = authored ? authored->compressor : (struct pl_cb1_compressor){0};
    const bool compression = compressor.ratio != 0;
    const struct pl_cb1_hdr_mapping hdr_mapping = authored ? authored->hdr_mapping : (struct pl_cb1_hdr_mapping){0};
    const bool creative = pl_cb1_hdr_mapping_active(hdr_mapping);
    pl_buf dynamic_peak = authored ? authored->dynamic_peak : NULL;
    if (!pl_cb1_hdr_mapping_valid(hdr_mapping) || (creative &&
        (!args->state || compression || mapping || authored->count || args->cb1_tone_map ||
         hdr_mapping.target_peak > args->dst.hdr.max_luma))) {
        SH_FAIL(sh, "Invalid CB1 HDR base mapping");
        return;
    }
    if (!pl_cb1_compressor_valid(compressor) || (compression &&
        (!args->state || mapping || authored->count || args->cb1_tone_map))) {
        SH_FAIL(sh, "Invalid CB1 source compressor");
        return;
    }
    const float mastering_peak = authored ? authored->mastering_peak : 0;
    const float reference_white = authored ? authored->reference_white_nits : 0;
    struct pl_cb1_processing post_processing;
    struct pl_cb1_quick_tone source_tone = {0};
    if (hdr_mapping.mode == PL_CB1_BASE_IDENTITY && processing) {
        post_processing = *processing;
        source_tone = processing->quick;
        post_processing.quick = (struct pl_cb1_quick_tone){0};
        processing = &post_processing;
    }
    float requested_target = authored && authored->mapping_target_nits ?
        authored->mapping_target_nits : args->dst.hdr.max_luma;
    if (mapping) {
        float unused;
        if (!pl_cb1_processing_controls_valid(processing) || authored->count ||
            args->cb1_tone_map || args->src.transfer != PL_COLOR_TRC_PQ ||
            args->dst.transfer != PL_COLOR_TRC_PQ ||
            requested_target > args->dst.hdr.max_luma ||
            !pl_cb1_processing_map(mapping,0,mastering_peak,requested_target,reference_white,&unused)) {
            SH_FAIL(sh,"Invalid CB1 mastering-relative metadata or competing authored mapping");
            return;
        }
        post_processing = *processing;
        post_processing.mask &= ~PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_MAPPING);
        processing = &post_processing;
    }
    if (authored && !authored->count)
        authored = NULL;
    if ((mapping || pl_cb1_processing_active(processing)) && !args->state) {
        SH_FAIL(sh, "CB1 processing requires an owning shader state");
        return;
    }
    const struct pl_tone_map_params *explicit_tone = args->cb1_tone_map;
    if (shadow_offset && (!explicit_tone || explicit_tone->function != &pl_tone_map_st2094_10 ||
                          !isfinite(shadow_offset) || fabsf(shadow_offset) > 1)) {
        SH_FAIL(sh, "Invalid CB1 Expert source-black offset");
        return;
    }
    if (authored && (!args->state || authored->count < 2 ||
                     authored->count > PL_ARRAY_SIZE(authored->source))) {
        SH_FAIL(sh, "CB1 luminance curve requires its own tone-mapping state");
        return;
    }
    if (!isfinite(mid_bias) || mid_bias < -0.5f || mid_bias > 1.0f) {
        SH_FAIL(sh, "Invalid CB1 Expert mid contrast");
        return;
    }
    if (args->cb1_cm4.active && (!explicit_tone || args->cb1_cm4.max_pq > 4095 ||
        args->cb1_cm4.min_pq > args->cb1_cm4.max_pq || fabsf(mid_bias) > 0.5f)) {
        SH_FAIL(sh, "Invalid CB1 CM4 scene interval or contrast");
        return;
    }
    bool has_sop = false;
    for (int i = 0; i < 3; i++) {
        if (!isfinite(args->cb1_tone_shape[i]) || fabsf(args->cb1_tone_shape[i]) > 1) {
            SH_FAIL(sh, "Invalid explicit CB1 Expert curve control");
            return;
        }
        has_sop |= args->cb1_tone_shape[i] != 0;
    }
    if ((mid_bias || has_sop) && !explicit_tone) {
        SH_FAIL(sh, "CB1 Expert curve controls require an explicit curve");
        return;
    }
    if (explicit_tone && (!args->state || !valid_expert_tone(explicit_tone))) {
        SH_FAIL(sh, "Invalid explicit CB1 Expert tone curve or missing LUT state");
        return;
    }

    struct pl_color_space src = args->src, dst = args->dst;
    params = PL_DEF(params, &pl_color_map_default_params);
    const bool cb1_neutral_cm29 = params->cb1_neutral_cm29 &&
        args->prelinearized && dst.transfer == PL_COLOR_TRC_LINEAR &&
        src.primaries == PL_COLOR_PRIM_BT_2020 &&
        isfinite(params->cb1_neutral_cm29_peak) &&
        params->cb1_neutral_cm29_peak > 0.0f &&
        params->cb1_neutral_cm29_peak <= 10000.0f;
    const bool cb1_tone_path = creative || compression || mapping || explicit_tone || cb1_neutral_cm29 ||
                               params->cb1_fp32_tone_lut || SH_PARAMS(sh).cb1_stable_pq;
    struct sh_color_map_obj *obj = NULL;
    if (args->state) {
        // Authored dynamic metadata takes precedence over the measurement,
        // which only fills in what the source did not provide
        struct pl_hdr_metadata detected = {0};
        if (pl_get_detected_hdr_metadata(*args->state, &detected)) {
            src.hdr.max_pq_y  = PL_DEF(src.hdr.max_pq_y,  detected.max_pq_y);
            src.hdr.avg_pq_y  = PL_DEF(src.hdr.avg_pq_y,  detected.avg_pq_y);
            src.hdr.scene_avg = PL_DEF(src.hdr.scene_avg, detected.scene_avg);
            for (int i = 0; i < PL_ARRAY_SIZE(src.hdr.scene_max); i++) {
                src.hdr.scene_max[i] = PL_DEF(src.hdr.scene_max[i],
                                              detected.scene_max[i]);
            }
        }
        obj = SH_OBJ(sh, args->state, PL_SHADER_OBJ_COLOR_MAP, struct sh_color_map_obj,
                     sh_color_map_uninit);
        if (!obj)
            return;
    }

    pl_color_space_infer_map(&src, &dst);
    pl_shader_cb1_sample_dynamic_peak(sh,dynamic_peak,&src,args->prelinearized,rect);
    pl_shader_cb1_sample_source_peak(sh,studio_peak,&src,args->prelinearized,rect);
    if (pl_color_space_equal(&src, &dst) && !cb1_neutral_cm29 && !explicit_tone && !authored && !mapping && !compression && !creative) {
        if (pl_cb1_processing_active(processing)) {
            if (!args->prelinearized)
                pl_shader_linearize(sh,&src);
            if (!apply_target_processing(sh,args->state,processing,&dst,studio_peak,rect,0,false,0)) {
                SH_FAIL(sh,"Failed CB1 display processing");
                return;
            }
            pl_shader_delinearize(sh,&dst);
            return;
        }
        // Observe an identity mapping without a PQ/linear round trip in the
        // actual movie signal. The temporary color is only for the reduction.
        if (studio_peak) {
            if (!args->prelinearized) {
                GLSL("{ vec4 cb1_peak_signal=color;\n");
                pl_shader_linearize(sh,&src);
            }
            pl_shader_cb1_sample_peak(sh,studio_peak,pl_raw_primaries_get(dst.primaries),rect);
            pl_shader_cb1_sample_output_peak(sh,studio_peak,pl_raw_primaries_get(dst.primaries),rect);
            if (!args->prelinearized)
                GLSL("color=cb1_peak_signal; }\n");
        }
        if (args->prelinearized)
            pl_shader_delinearize(sh, &dst);
        return;
    }

    GLSL("// pl_shader_color_map \n"
         "{                      \n");

    struct pl_tone_map_params tone = {
        .function       = PL_DEF(params->tone_mapping_function, &pl_tone_map_clip),
        .constants      = params->tone_constants,
        .param          = params->tone_mapping_param,
        .input_scaling  = PL_HDR_PQ,
        .output_scaling = PL_HDR_PQ,
        .lut_size       = PL_DEF(params->lut_size, pl_color_map_default_params.lut_size),
        .hdr            = src.hdr,
    };

    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = &src,
        .metadata   = params->metadata,
        .scaling    = tone.input_scaling,
        .out_min    = &tone.input_min,
        .out_max    = &tone.input_max,
        .out_avg    = &tone.input_avg,
    ));

    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = &dst,
        .metadata   = PL_HDR_METADATA_HDR10,
        .scaling    = tone.output_scaling,
        .out_min    = &tone.output_min,
        .out_max    = &tone.output_max,
    ));

    float out_min_phys = tone.output_min;
    float dt_exposure = 1.0f;

    if (explicit_tone) {
        tone = *explicit_tone;
    } else {
    pl_tone_map_params_infer(&tone);

    // Round sufficiently similar values
    if (fabs(tone.input_max - tone.output_max) < 1e-6)
        tone.output_max = tone.input_max;
    if (fabs(tone.input_min - tone.output_min) < 1e-6)
        tone.output_min = tone.input_min;

    // Don't clamp/anchor the tone curve to the infinite-contrast sentinel,
    // otherwise an active tone map re-lifts true black off zero.
    tone.input_min  = pl_signal_black(tone.input_min,  tone.input_scaling);
    tone.output_min = pl_signal_black(tone.output_min, tone.output_scaling);

    if (!params->inverse_tone_mapping) {
        // Never exceed the source unless requested, but still allow
        // black point adaptation. Adjust the input lumiance, such that the BPC
        // is calculated correctly, for the output dynamic range. This also
        // fixes clipping if the metadata is under-reported, which is actually
        // quite common for Dolby Vision content.
        tone.input_max = PL_MAX(tone.input_max, tone.output_max);

        // The curve must cover the tone mapping metric's actual range, not
        // just the luminance range. Chromatic content carries channel values
        // far above its CIE Y.
        const float scene_max = PL_MAX(src.hdr.scene_max[0],
                PL_MAX(src.hdr.scene_max[1], src.hdr.scene_max[2]));
        if (!cb1_tone_path && scene_max > 0) {
            tone.input_max = PL_MAX(tone.input_max,
                pl_hdr_rescale(PL_HDR_NITS, tone.input_scaling, scene_max));
        }
    }

    // Physical output floor: under an active dynamic target the curve maps
    // into a virtual range, and the display black adaptation must keep
    // referring to the display's real range.
    out_min_phys = tone.output_min;

    float scene_avg = src.hdr.scene_avg;
    if (!(scene_avg > 0) && src.hdr.avg_pq_y > 0)
        scene_avg = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, src.hdr.avg_pq_y);

    // Tone map into a virtual target T between the display peak P and the
    // source peak S, and apply the remaining P/T factor as a pure exposure
    // change in the gain. An exposure change scales the entire image
    // linearly: trading some average brightness buys headroom for the tone
    // mapping and the highlights, which gives far better results than
    // compressing e.g. a 10000 nits source directly into a 203 nits target.
    if (!cb1_tone_path && obj && scene_avg > 0 && !params->inverse_tone_mapping &&
        tone.input_max > tone.output_max + 1e-4f)
    {
        // Smooth maximum of the display peak and a fixed perceptual (PQ)
        // distance below the scene average: scenes that fit the display
        // render statically, and only content whose average genuinely
        // exceeds the display trades brightness for headroom, bounding how
        // far a bright scene may drift from its native brightness.
        const float dt_dim = 0.09f, dt_soft = 0.04f;
        const float p_pq = tone.output_max;
        const float s_pq = tone.input_max;
        const float p_nits = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, p_pq);
        const float f_pq = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, scene_avg);
        const float dt_u = p_pq;
        const float dt_v = f_pq - dt_dim;
        const float t_pq =
            PL_CLAMP(0.5f * (dt_u + dt_v) +
                     hypotf(0.5f * (dt_u - dt_v), dt_soft),
                     p_pq, s_pq);
        if (t_pq > p_pq + 1e-4f && t_pq < s_pq - 1e-4f) {
            const float t_nits = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, t_pq);
            dt_exposure = p_nits / t_nits;
            tone.output_max = t_pq;

            // Keep the black-point compensation inside the virtual curve,
            // with the floor pre-divided by the exposure so it lands on the
            // display black after the exposure applies. The curve then
            // redistributes shadow range perceptually.
            tone.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, out_min_phys) /
                dt_exposure);

            if (fabsf(dt_exposure - obj->tone.exposure) > 1e-3f) {
                PL_DEBUG(sh, "Dynamic tone map target: %.0f nits "
                         "(display %.0f nits, exposure %.3fx, "
                         "scene avg %.1f nits)",
                         t_nits, p_nits, dt_exposure, scene_avg);
            }
        }
    }
    }

    if (compression || creative) {
        // Sample the single principal curve over the full PQ carrier.
        tone.function = &pl_tone_map_clip;
        tone.input_min = 0;
        tone.input_max = 1;
        if (creative)
            tone.output_min = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ, fmaxf(0, args->dst.hdr.min_luma));
        tone.output_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                                         creative ? hdr_mapping.target_peak : requested_target);
        tone.input_avg = 0;
        tone.input_avg_present = false;
        tone.cb1_cm4_pivot = false;
        tone.hdr = (struct pl_hdr_metadata){0};
        tone.lut_size = CB1_CURVE_LUT_ENTRIES;
    }
    if (mapping) {
        // This LUT replaces the recipe's principal mapper, never cascades a
        // second mapping. Mastering range is independent of scene statistics.
        tone.function = &pl_tone_map_clip;
        tone.input_min = tone.output_min = 0;
        tone.input_max = pl_hdr_rescale(PL_HDR_NITS,PL_HDR_PQ,
            mapping == 1 ? fmaxf(mastering_peak,requested_target) : mastering_peak);
        tone.output_max = pl_hdr_rescale(PL_HDR_NITS,PL_HDR_PQ,requested_target);
        tone.input_avg = 0;
        tone.input_avg_present = false;
        tone.cb1_cm4_pivot = false;
        tone.hdr = (struct pl_hdr_metadata){0};
        tone.lut_size = CB1_CURVE_LUT_ENTRIES;
    }
    const struct pl_cb1_luminance_curve *correction = NULL;
    if (authored) {
        struct pl_tone_map_params ref = tone;
        ref.hdr = (struct pl_hdr_metadata) {0};
        ref.input_avg = 0;
        ref.input_avg_present = false;
        ref.cb1_cm4_pivot = false;
        // A fixed Expert reference defines the editor knots; L1 and L2 from
        // the current image shape the scene LUT before applying the correction.
        if (explicit_tone)
            ref.function = &pl_tone_map_st2094_10;
        if (dt_exposure != 1) {
            ref.output_min = out_min_phys;
            ref.output_max = cb1_expose_pq(tone.output_max, dt_exposure);
        }
        // A saved curve spans its author's entire source-light domain. A
        // lower mastering or scene peak describes this frame and must not
        // collapse distinct reference nodes above it. Keep tone untouched:
        // the rendered LUT remains Q(native mapping for the current frame).
        ref.input_min = 0;
        ref.input_max = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                                       authored->source[authored->count - 1]);
        pl_tone_map_params_infer(&ref);
        ref.input_max = PL_MAX(ref.input_max, ref.output_max);
        if (!pl_tone_map_params_equal(&ref, &obj->tone.reference) ||
            !cb1_curve_equal(authored, &obj->tone.authored)) {
            struct pl_cb1_luminance_curve calibrated;
            if (!cb1_calibrate_curve(authored, &ref, &calibrated)) {
                SH_FAIL(sh, "Incompatible points on CB1 luminance reference curve");
                return;
            }
            obj->tone.reference = ref;
            obj->tone.authored = *authored;
            obj->tone.authored.processing = NULL;
            obj->tone.correction = calibrated;
        }
        if (obj->tone.correction.count) {
            correction = &obj->tone.correction;
            tone.lut_size = CB1_CURVE_LUT_ENTRIES;
        } else if (!explicit_tone && !pl_cb1_processing_active(processing) && pl_color_space_equal(&src, &dst)) {
            if (args->prelinearized)
                pl_shader_delinearize(sh, &dst);
            GLSL("}\n");
            return;
        }
    }


    const int *lut3d_size_def = pl_color_map_default_params.lut3d_size;
    // Tone mapping and the gamut-mapping source extent share this space
    pl_matrix3x3 space_mat;
    const bool use_mast_space = !cb1_tone_path && use_mastering_space(&src, &space_mat);
    const struct pl_raw_primaries *src_space = use_mast_space
        ? &src.hdr.prim : pl_raw_primaries_get(src.primaries);

    struct pl_gamut_map_params gamut = {
        .function        = PL_DEF(params->gamut_mapping, &pl_gamut_map_clip),
        .constants       = params->gamut_constants,
        .input_gamut     = cb1_neutral_cm29 ?
                           *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020) :
                           cb1_tone_path ? src.hdr.prim : *src_space,
        .output_gamut    = dst.hdr.prim,
        .lut_size_I      = PL_DEF(params->lut3d_size[0], lut3d_size_def[0]),
        .lut_size_C      = PL_DEF(params->lut3d_size[1], lut3d_size_def[1]),
        .lut_size_h      = PL_DEF(params->lut3d_size[2], lut3d_size_def[2]),
        .lut_stride      = 3,
    };

    if (cb1_tone_path && gamut.function == &pl_gamut_map_perceptual)
        gamut.function = &pl_cb1_gamut_map_perceptual;

    float src_peak_static;
    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = &src,
        .metadata   = PL_HDR_METADATA_HDR10,
        .scaling    = PL_HDR_PQ,
        .out_max    = &src_peak_static,
    ));

    pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
        .color      = &dst,
        .metadata   = PL_HDR_METADATA_HDR10,
        .scaling    = PL_HDR_PQ,
        .out_min    = &gamut.min_luma,
        .out_max    = &gamut.max_luma,
    ));

    gamut.min_luma = pl_signal_black(gamut.min_luma, PL_HDR_PQ);

    // Clip the gamut mapping output to the input gamut if disabled
    if (!params->gamut_expansion && gamut.function->bidirectional) {
        if (pl_primaries_compatible(&gamut.input_gamut, &gamut.output_gamut)) {
            gamut.output_gamut = pl_primaries_clip(&gamut.output_gamut,
                                                   &gamut.input_gamut);
        }
    }

    // Backwards compatibility with older API
    switch (params->gamut_mode) {
    case PL_GAMUT_CLIP:
        switch (params->intent) {
        case PL_INTENT_AUTO:
        case PL_INTENT_PERCEPTUAL:
        case PL_INTENT_RELATIVE_COLORIMETRIC:
            break; // leave default
        case PL_INTENT_SATURATION:
            gamut.function = &pl_gamut_map_saturation;
            break;
        case PL_INTENT_ABSOLUTE_COLORIMETRIC:
            gamut.function = &pl_gamut_map_absolute;
            break;
        }
        break;
    case PL_GAMUT_DARKEN:
        gamut.function = &pl_gamut_map_darken;
        break;
    case PL_GAMUT_WARN:
        gamut.function = &pl_gamut_map_highlight;
        break;
    case PL_GAMUT_DESATURATE:
        gamut.function = &pl_gamut_map_desaturate;
        break;
    case PL_GAMUT_MODE_COUNT:
        pl_unreachable();
    }

    bool can_fast = !creative && !compression && !mapping && !params->force_tone_mapping_lut && !explicit_tone && !correction;
    if (!args->state) {
        // No state object provided, forcibly disable advanced methods
        can_fast = true;
        if (tone.function != &pl_tone_map_clip)
            tone.function = &pl_tone_map_linear;
        if (gamut.function != &pl_gamut_map_clip)
            gamut.function = &pl_gamut_map_saturation;
    }

    pl_fmt gamut_fmt = pl_find_fmt(SH_GPU(sh), PL_FMT_UNORM, 4, 16, 16, PL_FMT_CAP_LINEAR);
    if (!gamut_fmt) {
        gamut.function = &pl_gamut_map_saturation;
        can_fast = !creative && !compression && !mapping && !explicit_tone && !correction;
    }

    // An explicit player-led curve also bounds pixels outside the declared
    // scene range, even when its scalar mapping is otherwise an identity.
    bool need_tone_map = creative || compression || mapping || correction || explicit_tone ||
                         !pl_tone_map_params_noop(&tone) || dt_exposure != 1.0f;
    // IPT intensity compression can leave saturated highlights outside the SDR
    // target volume even when the source and destination primaries match.
    const bool fixed_sdr = src.transfer == PL_COLOR_TRC_PQ &&
        (dst.transfer == PL_COLOR_TRC_GAMMA22 || dst.transfer == PL_COLOR_TRC_GAMMA24) &&
        (pl_cb1_mastered_base(hdr_mapping.mode) || hdr_mapping.compressor.ratio > 0) &&
        gamut.function == &pl_cb1_gamut_map_perceptual;
    bool need_gamut_map = fixed_sdr || !pl_gamut_map_params_noop(&gamut);
    bool cb1_direct_rgb_output = cb1_neutral_cm29 && !creative && !compression && !mapping && !correction &&
                                 !need_gamut_map && src.primaries == dst.primaries;

    if (!args->prelinearized)
        pl_shader_linearize(sh, &src);

    const bool dynamic = creative && pl_cb1_dynamic_mapping(hdr_mapping.mode);
    const bool limits_output = pl_cb1_mapping_limits_output(hdr_mapping);
    ident_t expansion_bound = 0;
    if (dynamic && !limits_output) {
        // Preserve highlights already above the expansion target, as in the direct Kodi shader.
        expansion_bound = sh_fresh(sh, "cb1_expansion_bound");
        GLSL("float "$"=max(max(color.r,max(color.g,color.b)),"$");",
             expansion_bound, SH_FLOAT_DYN(hdr_mapping.target_peak / PL_COLOR_SDR_WHITE));
    }

    // Preserve the neutral CM29 first-map clamp before any fast return.
    if (cb1_neutral_cm29 && !need_tone_map) {
        GLSL("color.rgb = clamp(color.rgb, 0.0, %f);\n",
             params->cb1_neutral_cm29_peak / PL_COLOR_SDR_WHITE);
    }

    pl_matrix3x3 rgb2lms = pl_ipt_rgb2lms(pl_raw_primaries_get(src.primaries));
    pl_matrix3x3 lms2rgb = pl_ipt_lms2rgb(pl_raw_primaries_get(dst.primaries));
    ident_t lms2ipt = SH_MAT3(pl_ipt_lms2ipt);
    ident_t ipt2lms = SH_MAT3(pl_ipt_ipt2lms);

    if (need_gamut_map && gamut.function == &pl_gamut_map_saturation && can_fast) {
        const pl_matrix3x3 lms2src = pl_ipt_lms2rgb(&gamut.input_gamut);
        const pl_matrix3x3 dst2lms = pl_ipt_rgb2lms(&gamut.output_gamut);
        sh_describe(sh, "gamut map (saturation)");
        pl_matrix3x3_mul(&lms2rgb, &dst2lms);
        pl_matrix3x3_mul(&lms2rgb, &lms2src);
        need_gamut_map = false;
    }

    // Fast path: simply convert between primaries (if needed)
    if (!need_tone_map && !need_gamut_map) {
        if (src.primaries != dst.primaries) {
            sh_describe(sh, "colorspace conversion");
            pl_matrix3x3_mul(&lms2rgb, &rgb2lms);
            GLSL("color.rgb = "$" * color.rgb; \n", SH_MAT3(lms2rgb));
        }
        goto done;
    }

    // Convert the pixel into the tone-mapping RGB space.
    if (use_mast_space) {
        GLSL("color.rgb = "$" * color.rgb; \n", SH_MAT3(space_mat));
        rgb2lms = pl_ipt_rgb2lms(src_space);
    }

    // Mastering-peak soft clip: reproduce the as-mastered appearance by
    // folding per-channel excursions above the mastering display's peak
    // back toward it.
    float mclip = cb1_tone_path ? 0.0f : PL_CLAMP(params->mastering_clip, 0.0f, 1.0f);
    const float master_nits = args->src.hdr.max_luma;
    if (mclip > 0.0f && master_nits > 0.0f && master_nits < 9999.0f &&
        obj && obj->peak.max_y_pq > 0.0f)
    {
        // Trust the mastering peak only while the measured scene luminance
        // stays below it; badly mastered content with wrong metadata would
        // otherwise be clipped. The trust fades out continuously as the
        // measurement exceeds the peak, and the measurement is already
        // temporally smoothed, so a scene brightening past the peak (or a
        // fade-in ending above it) cannot toggle the clip on and off.
        const float measured =
            pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, obj->peak.max_y_pq);
        mclip *= 1.0f - pl_smoothstep(1.1f, 1.4f, measured / master_nits);
    } else {
        mclip = 0.0f;
    }
    if (mclip > 1e-3f) {
        const float knee = 0.95f; // fraction of the peak where rolloff starts
        const float m_norm = pl_hdr_rescale(PL_HDR_NITS, PL_HDR_NORM, master_nits);
        #pragma GLSL /* mastering-peak soft clip */                             \
        {                                                                       \
        vec3 mcn = color.rgb * ${dynamic float: 1.0f / m_norm};                 \
        vec3 mct = max(mcn - vec3(${float: knee}), 0.0) *                       \
                   ${float: 1.0f / (1.0f - knee)};                              \
        mcn = min(mcn, vec3(${float: knee})) +                                  \
              ${float: 1.0f - knee} * mct / (1.0 + mct);                        \
        color.rgb = mix(color.rgb, ${dynamic float: m_norm} * mcn,              \
                        ${dynamic float: mclip});                               \
        }
    }

    // Exact source black has no hue. Keep it out of the PQ round trip and
    // the quantized gamut LUT, unless the authored curve lifts the endpoint.
    const bool sdr_black = src.transfer == PL_COLOR_TRC_PQ &&
        (dst.transfer == PL_COLOR_TRC_GAMMA22 || dst.transfer == PL_COLOR_TRC_GAMMA24) &&
        !explicit_tone && !mapping && !params->visualize_lut && !params->show_clipping &&
        (!authored || !authored->count || authored->output[0] <= dst.hdr.min_luma) &&
        pl_cb1_source_tone_nits(&source_tone, 0) == 0;
    if (sdr_black) {
        float floor_norm;
        pl_color_space_nominal_luma_ex(pl_nominal_luma_params(
            .color = &dst, .metadata = PL_HDR_METADATA_HDR10,
            .scaling = PL_HDR_NORM, .out_min = &floor_norm));
        GLSL("if (all(lessThanEqual(color.rgb, vec3(0.0)))) { \n"
             "    color.rgb = vec3("$"); \n"
             "} else { \n", SH_FLOAT(pl_signal_black(floor_norm, PL_HDR_NORM)));
    }

    // Full path: convert input from normalized RGB to IPT
    ident_t rgb2lms_i = SH_MAT3(rgb2lms);
    const bool preserve_gray = explicit_tone ||
        ((creative || mapping || correction) && SH_PARAMS(sh).cb1_stable_pq);
    // CM4 Mid Contrast vanishes at both limits of a contained scene.
    // Only the untrimmed identity may bypass the LUT in the interior.
    const bool fixed_bounds = explicit_tone && !has_sop &&
        (!mid_bias || cb1_scene_contained(args, &tone)) &&
        !mapping && !compression && !creative &&
        !cb1_neutral_cm29 && !(args->feature_map && params->contrast_recovery) &&
        tone.input_min == tone.output_min;
    const bool bounded_clip = fixed_bounds && tone.function == &pl_tone_map_clip &&
        tone.input_max == tone.output_max;
    const bool bounded_st = fixed_bounds && tone.function == &pl_tone_map_st2094_10 &&
        tone.input_max > tone.output_max;
    const bool plain_clip = bounded_clip && !correction && !mid_bias;
    const bool keep_peak = (bounded_clip || bounded_st) && !correction;
    // The composed LUT clamps its first point to at least display black.
    // Respect a profile that deliberately lifts black or lowers white.
    const bool keep_floor = (bounded_clip || bounded_st) && tone.output_min > 0 &&
        (!correction || (args->cb1_tone_black_nits > 0 &&
                         correction->output[0] <= args->cb1_tone_black_nits &&
                         pl_hdr_rescale(PL_HDR_NITS, PL_HDR_PQ,
                                        args->cb1_tone_black_nits) == tone.output_min));
    if (preserve_gray)
        GLSL("bool cb1_gray = color.r == color.g && color.g == color.b;\n");
    if (keep_peak || keep_floor)
        GLSL("float cb1_linear_gray = color.r;\n");
    if (SH_PARAMS(sh).cb1_stable_pq) {
        GLSL("vec3 lms = "$" * color.rgb;\n", rgb2lms_i);
        if (preserve_gray)
            GLSL("if (cb1_gray) lms = color.rgb;\n");
        GLSL("vec3 lmspq = %f * lms;\n", PL_COLOR_SDR_WHITE / 10000);
        cb1_pq_oetf(sh, "lmspq");
        GLSL("vec3 ipt = "$" * lmspq;\n", lms2ipt);
    } else {
        ipt_convert(sh, rgb2lms_i, lms2ipt, true);
    }

    if (params->show_clipping) {
        const float eps = 1e-6f;
        GLSL("bool clip_hi, clip_lo;                            \n"
             "clip_hi = any(greaterThan(color.rgb, vec3("$"))); \n"
             "clip_lo = any(lessThan(color.rgb, vec3("$")));    \n"
             "clip_hi = clip_hi || ipt.x > "$";                 \n"
             "clip_lo = clip_lo || ipt.x < "$";                 \n",
             SH_FLOAT_DYN(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, tone.input_max) + eps),
             SH_FLOAT(pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NORM, tone.input_min) - eps),
             SH_FLOAT_DYN(tone.input_max + eps),
             SH_FLOAT(tone.input_min - eps));
    }

    if (need_tone_map) {
        const struct pl_tone_map_function *fun = tone.function;
        sh_describef(sh, "%s tone map (%.0f -> %.0f)", fun->name,
                     pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, tone.input_max),
                     pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, tone.output_max));

        // An identity ramp sampled through a texture can move a neutral
        // FEL code across a half-step. Preserve the explicit bounds and
        // leave all authored curves on the LUT path.
        if (fun == &pl_tone_map_clip && (can_fast || plain_clip)) {

            GLSL("#define tone_map(x) clamp((x), "$", "$") \n",
                 SH_FLOAT(tone.input_min),
                 SH_FLOAT_DYN(tone.input_max));

        } else if (fun == &pl_tone_map_linear && can_fast) {

            const float gain = tone.constants.exposure;
            const float scale = tone.input_max - tone.input_min;

            ident_t linfun = sh_fresh(sh, "linear_pq");
            GLSLH("float "$"(float x) {                         \n"
                 // Stretch the input range (while clipping)
                 "    x = "$" * x + "$";                        \n"
                 "    x = clamp(x, 0.0, 1.0);                   \n"
                 "    x = "$" * x + "$";                        \n"
                 "    return x;                                 \n"
                 "}                                             \n",
                 linfun,
                 SH_FLOAT_DYN(gain / scale),
                 SH_FLOAT_DYN(-gain / scale * tone.input_min),
                 SH_FLOAT_DYN(tone.output_max - tone.output_min),
                 SH_FLOAT_DYN(tone.output_min));

            GLSL("#define tone_map(x) ("$"(x)) \n", linfun);

        } else {

            pl_assert(obj);
            const bool authored_lut = creative || compression || mapping || correction;
            pl_fmt tone_fmt = (authored_lut || params->cb1_fp32_tone_lut) ?
                pl_find_fmt(SH_GPU(sh), PL_FMT_FLOAT, 1, 32, 32,
                            PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR) : NULL;
            if ((authored_lut || params->cb1_fp32_tone_lut) && !tone_fmt) {
                SH_FAIL(sh, "CB policy requires FP32 linear tone-LUT storage!");
                return;
            }
            bool valid = true;
            const struct pl_cb1_adaptive_curve *adaptive =
                hdr_mapping.mode == PL_CB1_BASE_DYNAMIC_ADAPTIVE_HDR ? authored->adaptive : NULL;
            struct tone_lut_params lut_params = {.adaptive=adaptive,.tone=tone,.exposure=dt_exposure,.valid=&valid,
                .mapping=mapping,.mastering_peak=mastering_peak,.reference_white=reference_white,
                .target_peak=requested_target,.compressor=compressor,.hdr_mapping=hdr_mapping,
                .source_tone=source_tone,.shadow_offset=shadow_offset,.mid_bias=mid_bias};
            if (correction)
                lut_params.correction = *correction;
            lut_params.cm4 = args->cb1_cm4;
            memcpy(lut_params.shape, args->cb1_tone_shape, sizeof(lut_params.shape));
            ident_t lut = sh_lut(sh, sh_lut_params(
                .object     = &obj->tone.lut,
                .var_type   = PL_VAR_FLOAT,
                .fmt        = tone_fmt,
                .lut_type   = authored_lut ? SH_LUT_TEXTURE : SH_LUT_AUTO,
                .method     = SH_LUT_LINEAR,
                .width      = tone.lut_size,
                .comps      = 1,
                .update     = adaptive || obj->tone.adaptive ||
                              !pl_tone_map_params_equal(&tone, &obj->tone.params) ||
                              mapping != obj->tone.mapping ||
                              compressor.threshold_nits != obj->tone.compressor.threshold_nits ||
                              compressor.ratio != obj->tone.compressor.ratio ||
                              compressor.knee_stops != obj->tone.compressor.knee_stops ||
                              memcmp(&hdr_mapping, &obj->tone.hdr_mapping, sizeof(hdr_mapping)) ||
                              memcmp(&source_tone, &obj->tone.source_tone, sizeof(source_tone)) ||
                              (mapping && (mastering_peak != obj->tone.mastering_peak ||
                                           reference_white != obj->tone.reference_white)) ||
                              !cb1_curve_equal(&obj->tone.uploaded, &lut_params.correction) ||
                              (correction && obj->tone.exposure != dt_exposure) ||
                              obj->tone.cm4.active != lut_params.cm4.active ||
                              obj->tone.cm4.has_scene_avg != lut_params.cm4.has_scene_avg ||
                              obj->tone.cm4.min_pq != lut_params.cm4.min_pq ||
                              obj->tone.cm4.max_pq != lut_params.cm4.max_pq ||
                              memcmp(lut_params.shape, obj->tone.cb1_shape, sizeof(lut_params.shape)) ||
                              obj->tone.shadow_offset != shadow_offset || obj->tone.mid_bias != mid_bias,
                .dynamic    = authored_lut || tone.input_avg_present || tone.input_avg > 0, // editing or dynamic metadata
                .fill       = fill_tone_lut,
                .priv       = &lut_params,
            ));
            if (!valid) {
                pl_shader_obj_destroy(&obj->tone.lut);
                SH_FAIL(sh, "CB1 control points are too close on this tone LUT");
                return;
            }
            obj->tone.mapping = mapping;
            obj->tone.compressor = compressor;
            obj->tone.adaptive = !!adaptive;
            obj->tone.hdr_mapping = hdr_mapping;
            obj->tone.source_tone = source_tone;
            obj->tone.mastering_peak = mastering_peak;
            obj->tone.reference_white = reference_white;
            obj->tone.uploaded = lut_params.correction;
            obj->tone.params = tone;
            obj->tone.cm4 = lut_params.cm4;
            memcpy(obj->tone.cb1_shape, lut_params.shape, sizeof(lut_params.shape));
            obj->tone.exposure = dt_exposure;
            obj->tone.shadow_offset = shadow_offset;
            obj->tone.mid_bias = mid_bias;
            if (!lut) {
                SH_FAIL(sh, "Failed generating tone-mapping LUT!");
                return;
            }

            const float lut_range = tone.input_max - tone.input_min;
            GLSL("#define tone_map(x) ("$"("$" * (x) + "$")) \n",
                 lut, SH_FLOAT_DYN(1.0f / lut_range),
                 SH_FLOAT_DYN(-tone.input_min / lut_range));

        }

        bool need_recovery = tone.input_max >= tone.output_max;
        // Tone application in the cone (LMS) stage of the IPT model. The
        // curve is evaluated per cone channel, and the resulting cone
        // ratios are blended between the source's (chromaticity
        // preserving) and the converged result (the film response, which
        // whitens compressed emissive gradients along physiologically
        // plausible paths) by `film_strength`. Below the knee the curve
        // is linear, so both endpoints coincide and the application is
        // exact regardless of strength.
        const bool use_cr = need_recovery && params->contrast_recovery &&
                            args->feature_map;
        if (use_cr)
            sample_feature_map(sh, args->feature_map);

        const float flare_nits =
            pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS, tone.output_min);
        const float flare_frac = flare_nits / 10000.0f;
        const float film_str = PL_CLAMP(params->film_strength, 0.0f, 2.0f);
        if (cb1_tone_path) {
            // The authored CB1 curve maps IPT intensity and keeps its chroma hull.
            // The upstream default maps each cone channel independently.
            GLSL("float i_orig = ipt.x; \n");
            if (use_cr) {
                GLSL("float ih = clamp(ipt.x, 0.0, 1.0); \n"
                     "float il = clamp(luma, 0.0, 1.0); \n"
                     "float detail = ih - il; \n"
                     "ipt.x = clamp(mix(tone_map(ih), tone_map(il) + detail, "$"), "$", "$"); \n",
                     SH_FLOAT(params->contrast_recovery),
                     SH_FLOAT(tone.output_min), SH_FLOAT_DYN(tone.output_max));
            } else {
                GLSL("ipt.x = tone_map(ipt.x); \n");
            }
            GLSL("vec2 hull = vec2(i_orig, ipt.x); \n"
                 "hull = ((hull - 6.0) * hull + 9.0) * hull; \n"
                 "ipt.yz *= min(i_orig / ipt.x, hull.y / hull.x); \n");
        } else {
            const pl_matrix3x3 lms2rgb_src = pl_ipt_lms2rgb(src_space);

            const struct pl_tone_map_constants *tc = &tone.constants;
            float knee = tone.input_avg ? tone.input_avg
                       : PL_MIX(tone.input_min, tone.input_max, tc->knee_default);
            knee = PL_CLAMP(knee,
                PL_MIX(tone.input_min, tone.input_max, tc->knee_minimum),
                PL_MIX(tone.input_min, tone.input_max, tc->knee_maximum));
            const float knee_in  = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS,
                                                  knee) / 10000.0f;
            const float knee_out = pl_hdr_rescale(PL_HDR_PQ, PL_HDR_NITS,
                pl_tone_map_sample(knee, &tone)) / 10000.0f;
            const float knee_gain = fmaxf(knee_out - flare_frac, 1e-9f) /
                                    fmaxf(knee_in, 1e-9f);

    #pragma GLSL /* tone mapping */                                             \
            @if (use_cr) {                                                      \
                /* Detail-preserving recovery: shift down to the low-frequency  \
                 * level, tone map there, re-add the detail. */                 \
                float tm_d = clamp(ipt.x, 0.0, 1.0) -                           \
                             clamp(luma, 0.0, 1.0);                             \
                vec3 tm_lo = clamp(lmspq - vec3(tm_d), 0.0, 1.0);               \
                vec3 tm_o = mix(vec3(tone_map(lmspq.x), tone_map(lmspq.y),      \
                                     tone_map(lmspq.z)),                        \
                                vec3(tone_map(tm_lo.x), tone_map(tm_lo.y),      \
                                     tone_map(tm_lo.z)) + (lmspq - tm_lo),      \
                                ${float: params->contrast_recovery});           \
                tm_o = clamp(tm_o, ${dynamic float: tone.output_min},           \
                             ${dynamic float: tone.output_max});                \
            @} else {                                                           \
                vec3 tm_o = vec3(tone_map(lmspq.x), tone_map(lmspq.y),          \
                                 tone_map(lmspq.z));                            \
            @}                                                                  \
            tm_o = pow(tm_o, vec3(1.0 / ${const float: PQ_M2}));                \
            tm_o = pow(max(tm_o - ${const float: PQ_C1}, 0.0) /                 \
                       (${const float: PQ_C2} - ${const float: PQ_C3} * tm_o),  \
                       vec3(1.0 / ${const float: PQ_M1}));                      \
            /* Chromaticity-preserving endpoint: the maximum RGB channel's      \
             * gain, so the output channel range is bounded by the curve for    \
             * any hue */                                                       \
            float tm_lx = clamp(${const float: PL_COLOR_SDR_WHITE / 10000.0} *  \
                                max(color.r, max(color.g, color.b)), 0.0, 1.0); \
            float tm_vx = pow(tm_lx, ${const float: PQ_M1});                    \
            tm_vx = (${const float: PQ_C1} + ${const float: PQ_C2} * tm_vx) /   \
                    (1.0 + ${const float: PQ_C3} * tm_vx);                      \
            float tm_ox = tone_map(pow(tm_vx, ${const float: PQ_M2}));          \
            tm_ox = pow(tm_ox, 1.0 / ${const float: PQ_M2});                    \
            tm_ox = pow(max(tm_ox - ${const float: PQ_C1}, 0.0) /               \
                        (${const float: PQ_C2} - ${const float: PQ_C3} * tm_ox),\
                        1.0 / ${const float: PQ_M1});                           \
            float tm_fl = ${dynamic float: flare_frac};                         \
            float tm_ga = max(tm_ox - tm_fl, 0.0) / max(tm_lx, 1e-9);           \
            /* The film response weight, per cone channel: proportional to the  \
             * cone's own source ratio, ramping to the full response as the     \
             * shoulder attenuation deepens. */                                 \
            float tm_u = tm_lx > ${dynamic float: knee_in}                      \
                ? clamp(1.0 - tm_ga * ${dynamic float: 1.0f / knee_gain}, 0.0, 1.0) \
                : 0.0;                                                          \
            tm_u *= tm_u;                                                       \
            vec3 tm_s = clamp(lms * (1.0 /                                      \
                              max(max(lms.x, max(lms.y, lms.z)), 1e-9)),        \
                              0.0, 1.0);                                        \
            vec3 tm_w = ${const float: film_str} * mix(tm_s, vec3(1.0), tm_u);  \
            vec3 tm_r = mix(lms * (tm_ga *                                      \
                                   ${const float: PL_COLOR_SDR_WHITE / 10000.0}),\
                            tm_o - vec3(tm_fl), tm_w);                          \
            float tm_e = ${dynamic float: dt_exposure * 10000.0f / PL_COLOR_SDR_WHITE}; \
            color.rgb = tm_e * (${SH_MAT3(lms2rgb_src)} *                       \
                                (vec3(tm_fl) + tm_r));

            ipt_convert(sh, rgb2lms_i, lms2ipt, false);
        }
    }

    if (preserve_gray)
        GLSL("float cb1_mapped_neutral = ipt.x;\n");

    if (cb1_neutral_cm29 && need_tone_map) {
        const ident_t bt2020_lms2rgb = SH_MAT3(pl_ipt_lms2rgb(
            pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020)));
        GLSL("vec3 cb1_check_pq = "$" * ipt;                                   \n"
             "vec3 cb1_check_lms = pow(max(cb1_check_pq, 0.0), vec3(1.0/%f)); \n"
             "cb1_check_lms = max(cb1_check_lms - vec3(%f), 0.0)              \n"
             "    / (vec3(%f) - %f * cb1_check_lms);                           \n"
             "cb1_check_lms = pow(cb1_check_lms, vec3(1.0/%f)) * %f;           \n"
             "vec3 cb1_check_rgb = "$" * cb1_check_lms;                       \n"
             "bool cb1_check_no_nan = all(equal(cb1_check_rgb, cb1_check_rgb)); \n",
             ipt2lms,
             PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1, 10000 / PL_COLOR_SDR_WHITE,
             bt2020_lms2rgb);
        if (cb1_direct_rgb_output) {
            GLSL("if (cb1_check_no_nan) {                                      \n"
                 "    color.rgb = clamp(cb1_check_rgb, 0.0, %f);               \n"
                 "} else {                                                     \n",
                 params->cb1_neutral_cm29_peak / PL_COLOR_SDR_WHITE);
        } else {
            GLSL("if (cb1_check_no_nan && (any(lessThan(cb1_check_rgb, vec3(0.0))) ||\n"
                 "    any(greaterThan(cb1_check_rgb, vec3(%f))))) {            \n"
                 "    cb1_check_rgb = clamp(cb1_check_rgb, 0.0, %f);           \n"
                 "    vec3 cb1_clip_lms = "$" * cb1_check_rgb;                \n"
                 "    cb1_clip_lms = pow(max(cb1_clip_lms * %f, 0.0), vec3(%f));\n"
                 "    cb1_clip_lms = (vec3(%f) + %f * cb1_clip_lms)            \n"
                 "        / (vec3(1.0) + %f * cb1_clip_lms);                    \n"
                 "    cb1_clip_lms = pow(cb1_clip_lms, vec3(%f));              \n"
                 "    ipt = "$" * cb1_clip_lms;                               \n"
                 "}                                                            \n",
                 params->cb1_neutral_cm29_peak / PL_COLOR_SDR_WHITE,
                 params->cb1_neutral_cm29_peak / PL_COLOR_SDR_WHITE,
                 rgb2lms_i, PL_COLOR_SDR_WHITE / 10000, PQ_M1,
                 PQ_C1, PQ_C2, PQ_C3, PQ_M2, lms2ipt);
        }
    }

    if (need_gamut_map) {
        const struct pl_gamut_map_function *fun = gamut.function;
        sh_describef(sh, "gamut map (%s)", fun->name);

        pl_assert(obj);
        ident_t lut = sh_lut(sh, sh_lut_params(
            .object     = &obj->gamut.lut,
            .var_type   = PL_VAR_FLOAT,
            .lut_type   = SH_LUT_TEXTURE,
            .fmt        = gamut_fmt,
            .method     = params->lut3d_tricubic ? SH_LUT_CUBIC : SH_LUT_LINEAR,
            .width      = gamut.lut_size_I,
            .height     = gamut.lut_size_C,
            .depth      = gamut.lut_size_h,
            .comps      = 4,
            .signature  = gamut_map_signature(&gamut),
            .cache      = SH_CACHE(sh),
            .fill       = fill_gamut_lut,
            .priv       = &gamut,
        ));
        if (!lut) {
            SH_FAIL(sh, "Failed generating gamut-mapping LUT!");
            return;
        }

        // 3D LUT lookup (in ICh space)
        const float lut_range = gamut.max_luma - gamut.min_luma;
        GLSL("vec3 idx;                             \n"
             "idx.x = "$" * ipt.x + "$";            \n"
             "idx.y = 2.0 * length(ipt.yz);         \n"
             "idx.z = %f * atan(ipt.z, ipt.y) + 0.5;\n"
             "ipt = "$"(idx).xyz;                   \n"
             "ipt.yz -= vec2(32768.0/65535.0);      \n",
             SH_FLOAT(1.0f / lut_range),
             SH_FLOAT(-gamut.min_luma / lut_range),
             0.5f / M_PI, lut);

        if (params->show_clipping) {
            GLSL("clip_lo = clip_lo || any(lessThan(idx, vec3(0.0)));    \n"
                 "clip_hi = clip_hi || any(greaterThan(idx, vec3(1.0))); \n");
        }

        if (params->visualize_lut) {
            visualize_gamut_map(sh, params->visualize_rect, lut,
                                params->visualize_hue, params->visualize_theta,
                                &gamut);
        }
    }

    // Convert IPT back to linear RGB
    if (SH_PARAMS(sh).cb1_stable_pq) {
        GLSL("lmspq = "$" * ipt;\nlms = lmspq;\n", ipt2lms);
        if (preserve_gray)
            GLSL("if (cb1_gray) lms = vec3(cb1_mapped_neutral);\n");
        cb1_pq_eotf(sh, "lms");
        GLSL("lms *= %f;\ncolor.rgb = "$" * lms;\n", 10000 / PL_COLOR_SDR_WHITE, SH_MAT3(lms2rgb));
    } else {
    GLSL("lmspq = "$" * ipt;\n", ipt2lms);
    if (preserve_gray)
        GLSL("if (cb1_gray) lmspq = vec3(cb1_mapped_neutral);\n");
    GLSL("lms = pow(max(lmspq, 0.0), vec3(1.0/%f)); \n"
         "lms = max(lms - vec3(%f), 0.0)            \n"
         "             / (vec3(%f) - %f * lms);     \n"
         "lms = pow(lms, vec3(1.0/%f));             \n"
         "lms *= %f;                                \n"
         "color.rgb = "$" * lms;                    \n",
         PQ_M2, PQ_C1, PQ_C2, PQ_C3, PQ_M1,
         10000 / PL_COLOR_SDR_WHITE,
         SH_MAT3(lms2rgb));
    }

    if (plain_clip) {
        GLSL("if (cb1_gray) color.rgb = vec3(clamp(cb1_linear_gray, "$", "$"));\n",
             SH_FLOAT_DYN(cb1_clip_bound(tone.input_min, args->dst.hdr.min_luma)),
             SH_FLOAT_DYN(cb1_clip_bound(tone.input_max, args->dst.hdr.max_luma)));
    } else if (keep_peak || keep_floor) {
        GLSL("if (cb1_gray) { float y = lms.x; \n");
        if (keep_floor) {
            GLSL("    float lo = "$";                                \n"
                 "    y = cb1_linear_gray <= lo ? lo : max(y, lo);    \n",
                 SH_FLOAT_DYN(cb1_clip_bound(tone.output_min, args->cb1_tone_black_nits)));
        }
        if (keep_peak) {
            // A compressed input at display white is still inside the curve.
            const float hi = cb1_clip_bound(tone.output_max, args->dst.hdr.max_luma);
            const float src_hi = bounded_clip ? hi :
                cm4_linear(tone.input_max) * 10000.0 / PL_COLOR_SDR_WHITE;
            GLSL("    float hi = "$";                                 \n"
                 "    y = cb1_linear_gray >= "$" ? hi : min(y, hi);    \n",
                 SH_FLOAT_DYN(hi), SH_FLOAT_DYN(src_hi));
        }
        GLSL("    color.rgb = vec3(y); }\n");
    } else if (preserve_gray) {
        GLSL("if (cb1_gray) color.rgb = lms;\n");
    }
    if (cb1_direct_rgb_output && need_tone_map)
        GLSL("}\n");

    if (params->show_clipping) {
        GLSL("if (clip_hi) {                                                \n"
             "    float k = dot(color.rgb, vec3(2.0 / 3.0));                \n"
             "    color.rgb = clamp(vec3(k) - color.rgb, 0.0, 1.0);         \n"
             "    float cmin = min(min(color.r, color.g), color.b);         \n"
             "    float cmax = max(max(color.r, color.g), color.b);         \n"
             "    float delta = cmax - cmin;                                \n"
             "    vec3 sat = smoothstep(cmin - 1e-6, cmax, color.rgb);      \n"
             "    const vec3 red = vec3(1.0, 0.0, 0.0);                     \n"
             "    color.rgb = mix(red, sat, smoothstep(0.0, 0.3, delta));   \n"
             "} else if (clip_lo) {                                         \n"
             "    vec3 hi = vec3(0.0, 0.3, 0.3);                            \n"
             "    color.rgb = mix(color.rgb, hi, 0.5);                      \n"
             "}                                                             \n");
    }

    if (need_tone_map) {
        if (params->visualize_lut) {
            float alpha = need_gamut_map ? powf(cosf(params->visualize_theta), 5.0f) : 1.0f;
            visualize_tone_map(sh, params->visualize_rect, alpha, &tone);
        }
        GLSL("#undef tone_map \n");
    }

    if (sdr_black)
        GLSL("}\n");

done:
    if (!apply_target_processing(sh,args->state,processing,&dst,studio_peak,rect,
                                 creative && limits_output ? hdr_mapping.target_peak : 0,
                                 dynamic && limits_output, expansion_bound)) {
        SH_FAIL(sh,"Failed CB1 display processing");
        return;
    }
    pl_shader_delinearize(sh, &dst);
    GLSL("}\n");
}

void pl_shader_color_map_cb1_curve(pl_shader sh, const struct pl_color_map_params *params,
                                   const struct pl_color_map_args *args,
                                   const struct pl_cb1_luminance_curve *curve)
{
    shader_color_map_ex(sh, params, args, curve, NULL, NULL, 0, 0);
}

void pl_shader_color_map_cb1_expert(pl_shader sh, const struct pl_color_map_params *params,
    const struct pl_color_map_args *args, const struct pl_cb1_luminance_curve *curve, float shadow_offset)
{
    shader_color_map_ex(sh, params, args, curve, NULL, NULL, shadow_offset, 0);
}

void pl_shader_color_map_cb1_expert_mid_contrast(pl_shader sh,
    const struct pl_color_map_params *params, const struct pl_color_map_args *args,
    const struct pl_cb1_luminance_curve *curve, float shadow_offset, float mid_bias)
{
    shader_color_map_ex(sh, params, args, curve, NULL, NULL, shadow_offset, mid_bias);
}

void pl_shader_color_map_cb1_curve_peak(pl_shader sh, const struct pl_color_map_params *params,
    const struct pl_color_map_args *args, const struct pl_cb1_luminance_curve *curve, pl_buf peak, const float rect[4])
{
    shader_color_map_ex(sh,params,args,curve,peak,rect,0,0);
}

void pl_shader_color_map_ex(pl_shader sh, const struct pl_color_map_params *params,
                            const struct pl_color_map_args *args)
{
    shader_color_map_ex(sh, params, args, NULL, NULL, NULL, 0, 0);
}

// Backwards compatibility wrapper around `pl_shader_color_map_ex`
void pl_shader_color_map(pl_shader sh, const struct pl_color_map_params *params,
                         struct pl_color_space src, struct pl_color_space dst,
                         pl_shader_obj *state, bool prelinearized)
{
    pl_shader_color_map_ex(sh, params, pl_color_map_args(
        .src           = src,
        .dst           = dst,
        .prelinearized = prelinearized,
        .state         = state,
        .feature_map   = NULL
    ));
}

void pl_shader_cone_distort(pl_shader sh, struct pl_color_space csp,
                            const struct pl_cone_params *params)
{
    if (!sh_require(sh, PL_SHADER_SIG_COLOR, 0, 0))
        return;
    if (!params || !params->cones)
        return;

    sh_describe(sh, "cone distortion");
    GLSL("// pl_shader_cone_distort\n");
    GLSL("{\n");

    pl_color_space_infer(&csp);
    pl_shader_linearize(sh, &csp);

    pl_matrix3x3 cone_mat;
    cone_mat = pl_get_cone_matrix(params, pl_raw_primaries_get(csp.primaries));
    GLSL("color.rgb = "$" * color.rgb; \n", sh_var(sh, (struct pl_shader_var) {
        .var = pl_var_mat3("cone_mat"),
        .data = PL_TRANSPOSE_3X3(cone_mat.m),
    }));

    pl_shader_delinearize(sh, &csp);
    GLSL("}\n");
}
