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
 * License along with libplacebo.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef LIBPLACEBO_SHADERS_COLORSPACE_H_
#define LIBPLACEBO_SHADERS_COLORSPACE_H_

// Color space transformation shaders. These all input and output a color
// value (PL_SHADER_SIG_COLOR).

#include <libplacebo/colorspace.h>
#include <libplacebo/cb1_processing.h>
#include <libplacebo/gamut_mapping.h>
#include <libplacebo/tone_mapping.h>
#include <libplacebo/shaders.h>

// For backwards compatibility
#include <libplacebo/shaders/dithering.h>

PL_API_BEGIN

// Transform the input color, in its given representation, to ensure
// compatibility with the indicated alpha mode. Mutates `repr` to reflect the
// change. Note that this is a no-op if the input is PL_ALPHA_UNKNOWN.
PL_API void pl_shader_set_alpha(pl_shader sh, struct pl_color_repr *repr,
                                enum pl_alpha_mode mode);

// Colorspace reshaping for PL_COLOR_SYSTEM_DOLBYVISION. The input color holds
// the base layer sample codes divided by 2^BL_bit_depth. Note that this is done
// automatically by `pl_shader_decode_color` for PL_COLOR_SYSTEM_DOLBYVISION.
PL_API void pl_shader_dovi_reshape(pl_shader sh, const struct pl_dovi_metadata *data);

// Reconstruct normalized opponent components, without display-management color
// conversion. Caller owns their representation and subsequent transport.
#define PL_HAVE_CB1_DOVI_TRANSPORT 1
#define PL_HAVE_CB1_PROCESSING 10

// CB1-owned source contract. No decoder objects cross this boundary.
struct pl_cb1_dovi_processing {
    uint32_t groups, narrow_components, poly_components;
    uint8_t bit_depth, denominator;
    struct pl_cb1_dovi_component components[3];
    pl_tex mmr_texture;
    pl_tex pq_texture[2];
};
#define PL_CB1_PROCESSING_ABI ((PL_HAVE_CB1_PROCESSING << 16) | (unsigned)sizeof(struct pl_cb1_dovi_processing))
PL_API unsigned pl_cb1_processing_abi(void);
// Source subpasses return exact raw BL codes in RGB and EL code in R.
// Produces the reconstructed integer code replicated in RGB, without normalization.
PL_API bool pl_shader_dovi_reference_component(pl_shader sh,
    const struct pl_cb1_dovi_reference *data,int component,pl_shader base,pl_shader enhancement);
struct pl_frame;
PL_API bool pl_cb1_dovi_reference_frame_supported(const struct pl_frame *frame, unsigned depth);
PL_API bool pl_cb1_dovi_reference_prefiltered_supported(const struct pl_frame *frame,
    unsigned depth, int width, int height);

// Borrowed for shader preparation; null preserves the reference path.
PL_API void pl_shader_dovi_reconstruct_ex(pl_shader sh, struct pl_color_repr *repr,
    pl_shader enhancement_layer, const struct pl_cb1_dovi_processing *processing);
PL_API void pl_shader_dovi_reconstruct(pl_shader sh, struct pl_color_repr *repr,
                                        pl_shader enhancement_layer);

// Arguments for the `pl_shader_decode_color_ex` call.
struct pl_color_decode_args {
    // Input color representation. Mutated to reflect the decode. Required.
    struct pl_color_repr *repr;

    // Color adjustment parameters. If NULL, defaults to
    // `&pl_color_adjustment_neutral`.
    const struct pl_color_adjustment *color_adjustment;

    // Optional sub-shader producing the enhancement-layer. The expected format
    // and output of the shader depends on the EL being used, based on repr.
    // Currently only Dolby Vision EL is supported, whose shader returns the
    // EL sample codes as floats.
    pl_shader enhancement_layer;
    const struct pl_cb1_dovi_processing *cb1_processing;
    // Return DOVI as lower-clipped linear RGB relative to PL_COLOR_SDR_WHITE.
    // Ignored for all other color systems. Default false preserves PQ RGB.
    bool cb1_dovi_linear;

    // The primaries of the RGB color space to decode into. Only relevant for
    // PL_COLOR_SYSTEM_XYZ, see `pl_color_repr_decode_params.primaries`.
    // Defaults to PL_COLOR_PRIM_DCI_P3 if unknown.
    enum pl_color_primaries primaries;
};

#define pl_color_decode_args(...) (&(struct pl_color_decode_args) { __VA_ARGS__ })

// Decode the color into normalized RGB, given a specified color_repr. This
// also takes care of additional pre- and post-conversions requires for the
// "special" color systems (XYZ, BT.2020-C, etc.). If `args->color_adjustment`
// is left as NULL, it defaults to &pl_color_adjustment_neutral.
//
// Note: This function always returns PC-range RGB with independent alpha.
// It mutates the pl_color_repr to reflect the change.
//
// Note: For XYZ decoding, the input is expected to be linear (use
// `pl_shader_linearize` before calling this function), and the output is
// linear RGB with the primaries given by `args->primaries`.
PL_API void pl_shader_decode_color_ex(pl_shader sh,
                                      const struct pl_color_decode_args *args);

// Backwards compatibility wrapper around `pl_shader_decode_color_ex`.
PL_DEPRECATED_IN(v7.368)
PL_API void pl_shader_decode_color(pl_shader sh, struct pl_color_repr *repr,
                                   const struct pl_color_adjustment *params);

struct pl_color_encode_args {
    // The color representation to encode into. Required.
    const struct pl_color_repr *repr;

    // The primaries of the RGB input color space. Only relevant for
    // PL_COLOR_SYSTEM_XYZ, see `pl_color_repr_decode_params.primaries`.
    // Defaults to PL_COLOR_PRIM_DCI_P3 if unknown.
    enum pl_color_primaries primaries;
};

#define pl_color_encode_args(...) (&(struct pl_color_encode_args) { __VA_ARGS__ })

// Encodes a color from normalized, PC-range, independent alpha RGB into a
// given representation. That is, this performs the inverse operation of
// `pl_shader_decode_color_ex` (sans color adjustments).
//
// Note: For XYZ encoding, the input is expected to be linear RGB with the
// primaries given by `args->primaries`, and the output is linear XYZ.
PL_API void pl_shader_encode_color_ex(pl_shader sh,
                                      const struct pl_color_encode_args *args);

// Convenience wrapper around `pl_shader_encode_color_ex`.
PL_API void pl_shader_encode_color(pl_shader sh, const struct pl_color_repr *repr);

// Linearize (expand) `vec4 color`, given a specified color space. Shader
// equivalent of `pl_color_linearize`.
PL_API void pl_shader_linearize(pl_shader sh, const struct pl_color_space *csp);

// Delinearize (compress), given a color space as output. Shader equivalent
// of `pl_color_delinearize`.
PL_API void pl_shader_delinearize(pl_shader sh, const struct pl_color_space *csp);

struct pl_sigmoid_params {
    // The center (bias) of the sigmoid curve. Must be between 0.0 and 1.0.
    // If left as NULL, defaults to 0.75
    float center;

    // The slope (steepness) of the sigmoid curve. Must be between 1.0 and 20.0.
    // If left as NULL, defaults to 6.5.
    float slope;
};

#define PL_SIGMOID_DEFAULTS \
    .center = 0.75,         \
    .slope  = 6.50,

#define pl_sigmoid_params(...) (&(struct pl_sigmoid_params) { PL_SIGMOID_DEFAULTS __VA_ARGS__ })
PL_API extern const struct pl_sigmoid_params pl_sigmoid_default_params;

// Applies a sigmoidal color transform to all channels. This helps avoid
// ringing artifacts during upscaling by bringing the color information closer
// to neutral and away from the extremes. If `params` is NULL, it defaults to
// &pl_sigmoid_default_params.
//
// For more information about sigmoidization, see:
//   https://imagemagick.org/Usage/resize/#resize_sigmoidal
//
// Warning: This function clamps the input to the interval [0,1]; and as such
// it should *NOT* be used on already-decoded high-dynamic range content.
PL_API void pl_shader_sigmoidize(pl_shader sh, const struct pl_sigmoid_params *params);

// This performs the inverse operation to `pl_shader_sigmoidize`.
PL_API void pl_shader_unsigmoidize(pl_shader sh, const struct pl_sigmoid_params *params);

struct pl_peak_detect_params {
    // Smoothing coefficient for the detected values. This controls the time
    // parameter (tau) of an IIR low pass filter. In other words, it represent
    // the cutoff period (= 1 / cutoff frequency) in frames. Frequencies below
    // this length will be suppressed. This helps block out annoying
    // "sparkling" or "flickering" due to small variations in frame-to-frame
    // brightness. If left as 0.0, this smoothing is completely disabled.
    float smoothing_period;

    // In order to avoid reacting sluggishly on scene changes as a result of
    // the low-pass filter, we disable it when the difference between the
    // current frame brightness and the average frame brightness exceeds a
    // given threshold difference. But rather than a single hard cutoff, which
    // would lead to weird discontinuities on fades, we gradually disable it
    // over a small window of brightness ranges. These parameters control the
    // lower and upper bounds of this window, in units of 1% PQ.
    //
    // Setting either one of these to 0.0 disables this logic.
    float scene_threshold_low;
    float scene_threshold_high;

    // Which percentile of the input image brightness histogram to consider as
    // the true peak of the scene. If this is set to 100 (or 0), the brightest
    // pixel is measured. Otherwise, the top of the frequency distribution is
    // progressively cut off. Setting this too low will cause clipping of very
    // bright details, but can improve the dynamic brightness range of scenes
    // with very bright isolated highlights.
    //
    // A recommended value is 99.995%, which is very conservative and should
    // cause no major issues in typical content.
    float percentile;

    // Black cutoff strength. To prevent unnatural pixel shimmer and excessive
    // darkness in mostly black scenes, as well as avoid black bars from
    // affecting the content, (smoothly) cut off any value below this (PQ%)
    // threshold. Defaults to 1.0, or 1% PQ.
    //
    // Setting this to 0.0 (or a negative value) disables this functionality.
    float black_cutoff;

    // Allows the peak detection result to be delayed by up to a single frame,
    // which can sometimes improve thoughput, at the cost of introducing the
    // possibility of 1-frame flickers on transitions. Disabled by default.
    bool allow_delayed;

    // --- Deprecated / removed fields
    PL_DEPRECATED_IN(v6.313) float minimum_peak;
};

#define PL_PEAK_DETECT_DEFAULTS         \
    .smoothing_period       = 20.0f,    \
    .scene_threshold_low    = 1.0f,     \
    .scene_threshold_high   = 3.0f,     \
    .percentile             = 100.0f,   \
    .black_cutoff           = 1.0f,

#define PL_PEAK_DETECT_HQ_DEFAULTS      \
    PL_PEAK_DETECT_DEFAULTS             \
    .percentile             = 99.995f,

#define pl_peak_detect_params(...) (&(struct pl_peak_detect_params) { PL_PEAK_DETECT_DEFAULTS __VA_ARGS__ })
PL_API extern const struct pl_peak_detect_params pl_peak_detect_default_params;
PL_API extern const struct pl_peak_detect_params pl_peak_detect_high_quality_params;

// This function can be used to measure the CLL and FALL of a video
// source automatically, using a compute shader. The measured values are
// smoothed automatically (depending on the parameters), so to keep track of
// the measured results over time, a tone mapping shader state object is used
// to hold the state. Returns false on failure initializing the tone mapping
// object, or if compute shaders are not supported.
//
// It's important that the same shader object is used for successive frames
// belonging to the same source. If the source changes (e.g. due to a file
// change or seek), the user should reset it with `pl_reset_detected_peak` (or
// destroy it and use a new state object).
//
// The parameter `csp` holds the representation of the color values that are
// the input to this function. (They must already be in decoded RGB form, i.e.
// alternate color representations are not supported)
PL_API bool pl_shader_detect_peak(pl_shader sh, struct pl_color_space csp,
                                  pl_shader_obj *state,
                                  const struct pl_peak_detect_params *params);

// After dispatching the above shader, this function can be used to retrieve
// the detected dynamic HDR metadata parameters. The other fields of
// `metadata` are not written to. Returns whether or not any values were
// written. If not, the values are left untouched, so this can be used to
// safely update `pl_hdr_metadata` values in-place. This function may or may
// not block, depending on the previous setting of `allow_delayed`.
PL_API bool pl_get_detected_hdr_metadata(const pl_shader_obj state,
                                         struct pl_hdr_metadata *metadata);

// Resets the peak detection state in a given tone mapping state object. This
// is not equal to `pl_shader_obj_destroy`, because it does not destroy any
// state used by `pl_shader_tone_map`.
PL_API void pl_reset_detected_peak(pl_shader_obj state);

// Feature map extraction (for pl_color_map_args.feature_map). The result
// of this shader should be downscaled / low-passed to the indicated kernel
// size before use. (This does not happen automatically)
PL_API void pl_shader_extract_features(pl_shader sh, struct pl_color_space csp);

// Deprecated and unused. Libplacebo now always performs a variant of the old
// hybrid tone-mapping, mixing together the intensity (I) and per-channel (LMS)
// results.
enum pl_tone_map_mode {
    PL_TONE_MAP_AUTO    PL_DEPRECATED_ENUM_IN(v6.269),
    PL_TONE_MAP_RGB     PL_DEPRECATED_ENUM_IN(v6.269),
    PL_TONE_MAP_MAX     PL_DEPRECATED_ENUM_IN(v6.269),
    PL_TONE_MAP_HYBRID  PL_DEPRECATED_ENUM_IN(v6.269),
    PL_TONE_MAP_LUMA    PL_DEPRECATED_ENUM_IN(v6.269),
    PL_TONE_MAP_MODE_COUNT,
};

// Deprecated by <libplacebo/gamut_mapping.h>
enum pl_gamut_mode {
    PL_GAMUT_CLIP       PL_DEPRECATED_ENUM_IN(v6.269), // pl_gamut_map_clip
    PL_GAMUT_WARN       PL_DEPRECATED_ENUM_IN(v6.269), // pl_gamut_map_highlight
    PL_GAMUT_DARKEN     PL_DEPRECATED_ENUM_IN(v6.269), // pl_gamut_map_darken
    PL_GAMUT_DESATURATE PL_DEPRECATED_ENUM_IN(v6.269), // pl_gamut_map_desaturate
    PL_GAMUT_MODE_COUNT,
};

struct pl_color_map_params {
    // --- Gamut mapping options

    // Gamut mapping function to use to handle out-of-gamut colors, including
    // colors which are out-of-gamut as a consequence of tone mapping.
    const struct pl_gamut_map_function *gamut_mapping;

    // Gamut mapping constants, for expert tuning. Leave as default otherwise.
    struct pl_gamut_map_constants gamut_constants;

    // Gamut mapping 3DLUT size, for channels ICh. Defaults to {48, 32, 256}
    int lut3d_size[3];

    // Use higher quality, but slower, tricubic interpolation for gamut mapping
    // 3DLUTs. May substantially improve the 3DLUT gamut mapping accuracy, in
    // particular at smaller 3DLUT sizes. Shouldn't have much effect at the
    // default size.
    bool lut3d_tricubic;

    // If true, allows the gamut mapping function to expand the gamut, in
    // cases where the target gamut exceeds that of the source. If false,
    // the source gamut will never be enlarged, even when using a gamut
    // mapping function capable of bidirectional mapping.
    bool gamut_expansion;

    // --- Tone mapping options

    // Tone mapping function to use to handle out-of-range colors.
    const struct pl_tone_map_function *tone_mapping_function;

    // Tone mapping constants, for expert tuning. Leave as default otherwise.
    struct pl_tone_map_constants tone_constants;

    // If true, and supported by the given tone mapping function, libplacebo
    // will perform inverse tone mapping to expand the dynamic range of a
    // signal. libplacebo is not liable for any HDR-induced eye damage.
    bool inverse_tone_mapping;

    // Data source to use when tone-mapping. Setting this to a specific
    // value allows overriding the default metadata preference logic.
    enum pl_hdr_metadata_type metadata;

    // If nonzero, source channel values above the mastering display's peak
    // luminance are softly clipped toward it, reproducing the as-mastered
    // appearance. Defaults to 1.0.
    //
    // Only engages when the mastering metadata is trustworthy: the strength
    // fades out continuously as the measured scene luminance exceeds the
    // mastering peak (between 1.1x and 1.4x of it), so badly mastered
    // content with wrong metadata is not clipped.
    float mastering_clip; // [0,1]

    // Strength of the film response in the tone application. The tone curve
    // is evaluated per cone (LMS) channel, whitening compressed emissive
    // gradients along perceptually plausible paths the way print film does,
    // at the cost of some saturation of compressed colors. This value blends
    // between preserving the source chromaticity exactly (0.0) and the full
    // cone-space response (1.0). Content the curve passes linearly renders
    // identically at any strength.
    //
    // In practice, higher values give strongly compressed highlights (fire,
    // explosions, bright emissive gradients) more punch. They whiten towards
    // their peak the way they would on a brighter display, instead of
    // flattening into a dim uniformly-colored patch. Lower values keep such
    // highlights fully saturated at the cost of that intensity. Values above
    // 1.0 extrapolate beyond the full response for even more punch, at the
    // cost of clipping the brightest compressed highlights. Defaults to 0.3.
    float film_strength; // [0,2]

    // Tone mapping LUT size. Defaults to 256.
    int lut_size;

    // HDR contrast recovery strength. If set to a value above 0.0, the source
    // image will be divided into high-frequency and low-frequency components,
    // and a portion of the high-frequency image is added back onto the
    // tone-mapped output. May cause excessive ringing artifacts for some HDR
    // sources, but can improve the subjective sharpness and detail left over
    // in the image after tone-mapping.
    float contrast_recovery;

    // Contrast recovery lowpass kernel size. Defaults to 3.5. Increasing
    // or decreasing this will affect the visual appearance substantially.
    float contrast_smoothness;

    // --- Debugging options

    // Force the use of a full tone-mapping LUT even for functions that have
    // faster pure GLSL replacements (e.g. clip, linear, saturation).
    bool force_tone_mapping_lut;

    // CB policy opt-in: require actual FP32 tone-LUT storage. Default false
    // preserves existing callers' automatic format selection. This changes
    // storage precision only, not the curve or lookup operator. Requires
    // matching CB-patched headers/library; this is not an upstream ABI field.
    bool cb1_fp32_tone_lut;

    // Visualize the tone-mapping LUT and gamut mapping 3DLUT, in IPT space.
    bool visualize_lut;

    // Controls where to draw the visualization, relative to the rendered
    // video (dimensions 0-1). Optional, defaults to the full picture.
    pl_rect2df visualize_rect;

    // Controls the rotation of the 3DLUT visualization.
    float visualize_hue;    // useful range [-pi, pi]
    float visualize_theta;  // useful range [0, pi/2]

    // Graphically highlight hard-clipped pixels during tone-mapping (i.e.
    // pixels that exceed the claimed source luminance range).
    bool show_clipping;

    // --- Deprecated fields
    PL_DEPRECATED_IN(v6.269) enum pl_tone_map_mode tone_mapping_mode; // removed
    PL_DEPRECATED_IN(v6.311) float tone_mapping_param;        // see `tone_constants`
    PL_DEPRECATED_IN(v6.269) float tone_mapping_crosstalk;    // now hard-coded as 0.04
    PL_DEPRECATED_IN(v6.269) enum pl_rendering_intent intent; // see `gamut_mapping`
    PL_DEPRECATED_IN(v6.269) enum pl_gamut_mode gamut_mode;   // see `gamut_mapping`
    PL_DEPRECATED_IN(v6.290) float hybrid_mix;                // removed

    // CB1 Expert opt-in: fuse neutral-CM29 clipping into the final gamut map.
    // Disabled by default. Peak is in nits.
    bool cb1_neutral_cm29;
    float cb1_neutral_cm29_peak;
};

#define PL_COLOR_MAP_DEFAULTS                                   \
    .gamut_mapping          = &pl_gamut_map_perceptual,         \
    .tone_mapping_function  = &pl_tone_map_spline,              \
    .gamut_constants        = { PL_GAMUT_MAP_CONSTANTS },       \
    .tone_constants         = { PL_TONE_MAP_CONSTANTS },        \
    .metadata               = PL_HDR_METADATA_ANY,              \
    .mastering_clip         = 1.0f,                             \
    .film_strength          = 0.3f,                             \
    .lut3d_size             = {48, 32, 256},                    \
    .lut_size               = 256,                              \
    .visualize_rect         = {0, 0, 1, 1},                     \
    .contrast_smoothness    = 3.5f,

#define PL_COLOR_MAP_HQ_DEFAULTS                                \
    PL_COLOR_MAP_DEFAULTS                                       \
    .contrast_recovery      = 0.30f,

#define pl_color_map_params(...) (&(struct pl_color_map_params) { PL_COLOR_MAP_DEFAULTS __VA_ARGS__ })
PL_API extern const struct pl_color_map_params pl_color_map_default_params;
PL_API extern const struct pl_color_map_params pl_color_map_high_quality_params;

// Execution arguments for the `pl_shader_color_map_ex` call. Distinct from
// `pl_color_map_params` because it is filled by internally-provided execution
// metadata, instead of user-tunable aesthetic parameters.
// Original-light and requested display-light coordinates in cd/m2. The
// render call borrows this value. The state caches an independent copy.
struct pl_cb1_luminance_curve {
    uint64_t revision;
    unsigned count;
    float source[16], output[16];
    const struct pl_cb1_processing *processing; // Borrowed during this render only.
    // Actual, validated source mastering and explicit artistic reference white.
    // Required only for managed raw PQ Mastering Relative/inverse mapping.
    float mastering_peak, reference_white_nits;
    float mapping_target_nits; // Optional authored target, independent of PQ carrier.
    struct pl_cb1_compressor compressor;
    struct pl_cb1_hdr_mapping hdr_mapping;
#ifdef __cplusplus
    pl_buf dynamic_peak = nullptr;
    const struct pl_cb1_adaptive_curve *adaptive = nullptr;
#else
    pl_buf dynamic_peak;
    const struct pl_cb1_adaptive_curve *adaptive;
#endif
};

// Source bounds after L3 and Highlight Clipping, before any display clamp.
struct pl_cb1_cm4 {
    bool active;
    bool has_scene_avg; // Distinguish a measured zero from an absent average.
    uint16_t min_pq, max_pq;
};

struct pl_color_map_args {
    // Input/output color space for the mapping.
    struct pl_color_space src;
    struct pl_color_space dst;

    // If true, the logic will assume the input has already been linearized by
    // the caller (e.g. as part of a previous linear light scaling operation).
    bool prelinearized;

    // Object to be used to store generated LUTs. Note that this is the same
    // state object used by `pl_shader_detect_peak`, and if that function has
    // been called on `state` prior to `pl_shader_color_map`, the detected
    // values will be used to guide the tone mapping algorithm. If this is not
    // provided, tone/gamut mapping are disabled.
    pl_shader_obj *state;

    // Low-resolution intensity feature map, as generated by
    // `pl_shader_extract_features`. Optional. No effect if
    // `params->contrast_recovery` is disabled.
    pl_tex feature_map;

    // CB1 Expert opt-in. Explicit forward tone curve in PQ units, independent
    // of the target signal gamut's black floor. All values are copied during
    // this call; the caller owns the immutable parameters until it returns.
    // input_min may describe the display-adapted curve domain (not source
    // mastering metadata), bounded by output_min.
    // Requires a state object and a matched rebuilt library/consumer ABI.
    // PQ units, finite ordered bounds, no legacy param. Only ST2094-10/clip
    // are admitted. Native LUT
    // generation still performs its documented scaling/constants inference;
    // no source/destination metadata is changed to smuggle scene statistics.
    const struct pl_tone_map_params *cb1_tone_map;
    // Expert-only signed curve controls: slope, offset, power in [-1,1].
    // Zero is exactly neutral. Baked into the existing PQ LUT, not RGB SOP.
    float cb1_tone_shape[3];
    // Interpret the signed coefficients as CM4 SOP deltas in normalized PQ.
    struct pl_cb1_cm4 cb1_cm4;
    // Optional physical black matching the explicit curve's output_min.
    // Independent of the gamut LUT's signal black.
    float cb1_tone_black_nits;
};

#define PL_CB1_EXPERT_TONE_ABI ((8u << 16) | (unsigned)sizeof(struct pl_color_map_args))
PL_API unsigned pl_cb1_expert_tone_abi(void);

#define pl_color_map_args(...) (&(struct pl_color_map_args) { __VA_ARGS__ })

// Maps `vec4 color` from one color space to another color space according
// to the parameters (described in greater depth above). If `params` is left
// as NULL, it defaults to `&pl_color_map_default_params`
PL_API void pl_shader_color_map_ex(pl_shader sh,
                                   const struct pl_color_map_params *params,
                                   const struct pl_color_map_args *args);

// Opt in to a user luminance correction in the existing color-map stage.
PL_API void pl_shader_color_map_cb1_curve(pl_shader sh,
    const struct pl_color_map_params *params, const struct pl_color_map_args *args,
    const struct pl_cb1_luminance_curve *curve);

// Build the linearly-filtered R32F gain table used by pl_shader_cb1_display_curve.
// Index u is output luminance encoded in PQ divided by tone->output_max;
// for a normalized texture coordinate use (u * (entries - 1) + 0.5) / entries.
// The caller consumes the buffer only for READY; NEUTRAL is a literal identity.
#define PL_CB1_DISPLAY_LUT_ENTRIES 4096
enum pl_cb1_display_lut_status {
    PL_CB1_DISPLAY_LUT_INVALID,
    PL_CB1_DISPLAY_LUT_NEUTRAL,
    PL_CB1_DISPLAY_LUT_READY,
};
PL_API enum pl_cb1_display_lut_status pl_cb1_display_curve_lut(float *gain, size_t entries,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone);

// Apply optional corrections in target-primary linear light (PL_HDR_NORM).
// No render dispatch, and no LUT work for identity settings.
// Relative source-black offset in PQ. Adjusts the existing Expert LUT only.
PL_API void pl_shader_color_map_cb1_expert(pl_shader sh,
    const struct pl_color_map_params *params, const struct pl_color_map_args *args,
    const struct pl_cb1_luminance_curve *curve, float shadow_offset);

// L8 mid-tone slope relative to unity, in [-0.5, 1]. Applied in the
// existing Expert PQ LUT after the primary shape. Zero is neutral.
PL_API void pl_shader_color_map_cb1_expert_mid_contrast(pl_shader sh,
    const struct pl_color_map_params *params, const struct pl_color_map_args *args,
    const struct pl_cb1_luminance_curve *curve, float shadow_offset, float mid_bias);

// Sample the native CM4 PQ LUT before user corrections, without GPU state.
// Supports up to 4096 entries. Returns NAN for invalid arguments.
PL_API double pl_cb1_cm4_tone_sample(const struct pl_color_map_args *args,
    float shadow_offset, float mid_bias, double pq);

PL_API void pl_shader_color_map_cb1_curve_peak(pl_shader sh, const struct pl_color_map_params *params,
    const struct pl_color_map_args *args, const struct pl_cb1_luminance_curve *curve, pl_buf peak, const float rect[4]);

PL_API void pl_shader_cb1_sample_peak(pl_shader sh, pl_buf buffer,
    const struct pl_raw_primaries *primaries, const float rect[4]);
// The second bank samples film after display processing.
PL_API void pl_shader_cb1_sample_output_peak(pl_shader sh, pl_buf buffer,
    const struct pl_raw_primaries *primaries, const float rect[4]);
// The optional third bank samples source luminance before the circuit mapping.
// Preserve channel ratios when a saturated highlight reaches the dynamic output cap.
PL_API void pl_shader_cb1_dynamic_cap(pl_shader sh, float nits);
// Shader must contain video RGB prior to authored tone mapping.
// Zero PL_CB1_DYNAMIC_WORDS uints before each draw for pl_cb1_update_scene_stats.
// A histogram-only buffer of PL_CB1_DYNAMIC_BINS words remains supported.
PL_API void pl_shader_cb1_sample_dynamic_peak(pl_shader sh, pl_buf buffer,
    const struct pl_color_space *source, bool prelinearized, const float rect[4]);
PL_API void pl_shader_cb1_sample_source_peak(pl_shader sh, pl_buf buffer,
    const struct pl_color_space *source, bool prelinearized, const float rect[4]);

// Map BT.2020 SDR linear light with code white at 1 to HDR normalized light.
PL_API bool pl_shader_cb1_sdr_preset(pl_shader sh, pl_shader_obj *state, enum pl_cb1_base_mode mode);

PL_API bool pl_shader_cb1_apply_processing(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *processing, const struct pl_raw_primaries *primaries,
    float peak_nits);

// For an owner with an explicit linear ceiling, normalize against exactly
// the representable ceiling used by that owner; peak_nits is the nominal domain.
PL_API bool pl_shader_cb1_apply_processing_at_cap(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *processing, const struct pl_raw_primaries *primaries,
    float peak_nits, float linear_cap);
PL_API bool pl_shader_cb1_apply_processing_bounded(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_processing *processing, const struct pl_raw_primaries *primaries,
    float peak_nits, float linear_cap, float creative_peak_nits);

// Apply a post-creative luminance correction in linear display light.
PL_API bool pl_shader_cb1_display_curve(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone,
    const struct pl_raw_primaries *primaries);
PL_API bool pl_shader_cb1_display_curve_at_cap(pl_shader sh, pl_shader_obj *state,
    const struct pl_cb1_luminance_curve *authored, const struct pl_tone_map_params *tone,
    const struct pl_raw_primaries *primaries, float linear_cap);

// Backwards compatibility wrapper around `pl_shader_color_map_ex`
PL_API void pl_shader_color_map(pl_shader sh, const struct pl_color_map_params *params,
                                struct pl_color_space src, struct pl_color_space dst,
                                pl_shader_obj *state, bool prelinearized);

// Applies a set of cone distortion parameters to `vec4 color` in a given color
// space. This can be used to simulate color blindness. See `pl_cone_params`
// for more information.
PL_API void pl_shader_cone_distort(pl_shader sh, struct pl_color_space csp,
                                   const struct pl_cone_params *params);

PL_API_END

#endif // LIBPLACEBO_SHADERS_COLORSPACE_H_
