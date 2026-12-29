/* SPDX-License-Identifier: LGPL-2.1-or-later */
#ifndef LIBPLACEBO_CB1_PROCESSING_H_
#define LIBPLACEBO_CB1_PROCESSING_H_

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <libplacebo/common.h>

#define PL_CB1_SCOPE_WIDTH 96
#define PL_CB1_SCOPE_HEIGHT 54
#define PL_CB1_SCOPE_PIXELS (PL_CB1_SCOPE_WIDTH * PL_CB1_SCOPE_HEIGHT)
#define PL_CB1_SCOPE_RGB_START (768 + 2 * PL_CB1_SCOPE_PIXELS)
#define PL_CB1_SCOPE_MATRIX_START (PL_CB1_SCOPE_RGB_START + 2 * PL_CB1_SCOPE_PIXELS)
#define PL_CB1_SCOPE_MATRIX_READY (PL_CB1_SCOPE_MATRIX_START + 2 * 9)
#define PL_CB1_SCOPE_WORDS (PL_CB1_SCOPE_MATRIX_READY + 2)

/* Principal HDR-to-SDR mapping. Threshold and knee use the source domain. */
struct pl_cb1_compressor {
    float threshold_nits, ratio, knee_stops;
};

static inline bool pl_cb1_compressor_valid(struct pl_cb1_compressor c)
{
    if (!c.ratio)
        return !c.threshold_nits && !c.knee_stops;
    return c.threshold_nits >= 0 && c.threshold_nits <= 10000 &&
           c.ratio >= 1 && c.ratio <= 16 && c.knee_stops >= 0 && c.knee_stops <= 8;
}

/* Logarithmic compression from black with finite unit slope at zero. */
static inline float pl_cb1_black_compression_stops(float nits, float peak, float knee)
{
    return log1pf(nits / peak * exp2f(4 + .5f * knee)) * 1.44269504f;
}

static inline float pl_cb1_compressor_sample(struct pl_cb1_compressor c, float nits,
                                            float black, float peak)
{
    if (nits <= 0)
        return black;
    if (!c.threshold_nits) {
        const float stops = pl_cb1_black_compression_stops(nits, peak, c.knee_stops);
        const float x = nits * exp2f(-(1 - 1 / c.ratio) * stops);
        const float span = peak - black;
        return black + span * (x / (span + x));
    }
    const float relative = nits / c.threshold_nits;
    const float stops = log2f(relative);
    const float edge = stops + c.knee_stops * .5f;
    const float over = edge <= 0 ? 0 : edge < c.knee_stops ?
        edge * edge / (2 * c.knee_stops) : stops;
    const float drive = .6f * relative * exp2f(-(1 - 1 / c.ratio) * over);
    // Match the straight segment's slope at the shoulder and approach the cap smoothly.
    const float mapped = drive <= .5f ? drive : 1 - .25f / drive;
    return black + (peak - black) * mapped;
}

enum pl_cb1_base_mode {
    PL_CB1_BASE_HDR = 0,
    PL_CB1_BASE_IDENTITY,
    PL_CB1_BASE_SDR_EXPANSION,
    PL_CB1_BASE_BT2408,
    PL_CB1_BASE_BT2446A,
    PL_CB1_BASE_BT2446A_INVERSE,
    PL_CB1_BASE_DYNAMIC_COMPRESSION,
    PL_CB1_BASE_DYNAMIC_LIBPLACEBO,
    PL_CB1_BASE_ST2094_10,
    PL_CB1_BASE_SDR_REFERENCE,
    PL_CB1_BASE_DYNAMIC_EXPANSION,
    PL_CB1_BASE_DYNAMIC_ADAPTIVE_HDR,
};

struct pl_cb1_dynamic_compression {
    float threshold_nits, strength, fallback_peak, scene_average;
#ifdef __cplusplus
    float adaptation_speed = 0.0f;
    bool limit_highlights = false;
#else
    float adaptation_speed;
    bool limit_highlights;
#endif
};

struct pl_cb1_hdr_mapping {
    float source_peak, target_peak, expansion_start;
    struct pl_cb1_compressor compressor;
    enum pl_cb1_base_mode mode;
#ifdef __cplusplus
    struct pl_cb1_dynamic_compression dynamic = {};
#else
    struct pl_cb1_dynamic_compression dynamic;
#endif
};

// Eight bins per stop, starting at 2^-10 nits. Bin zero includes black.
#define PL_CB1_DYNAMIC_BINS 192
#define PL_CB1_DYNAMIC_BIN_GLSL "(1u + uint(clamp(floor(log2(max(v, 0.0009765625)) * 8.0) + 80.0, 0.0, 190.0)))"

// Extended sample buffer. The histogram still provides the cut detector.
// The maximum is in unsigned Q16 nits. The sum uses two words for UHD > 4K.
#define PL_CB1_DYNAMIC_MAX PL_CB1_DYNAMIC_BINS
#define PL_CB1_DYNAMIC_SUM (PL_CB1_DYNAMIC_MAX + 1)
#define PL_CB1_DYNAMIC_CARRY (PL_CB1_DYNAMIC_SUM + 1)
#define PL_CB1_DYNAMIC_WORDS (PL_CB1_DYNAMIC_CARRY + 1)

struct pl_cb1_scene_peak {
    float peak_bin, middle_bin, mapped_nits, average_pq, average_nits;
};

// Percentile rejection, IIR smoothing and scene-cut hysteresis in the same
// perceptual spirit as libplacebo's HDR peak detector, on sparse video samples.
PL_API_BEGIN
PL_API float pl_cb1_update_scene_peak(struct pl_cb1_scene_peak *state,
                                      const uint32_t bins[PL_CB1_DYNAMIC_BINS]);
// Zero uses the original speed for callers that zero-initialise the mapping.
PL_API float pl_cb1_update_scene_peak_with_speed(struct pl_cb1_scene_peak *state,
    const uint32_t bins[PL_CB1_DYNAMIC_BINS], float speed);
// Feed only extended observations to this state, in presentation order.
PL_API float pl_cb1_update_scene_stats(struct pl_cb1_scene_peak *state,
    const uint32_t stats[PL_CB1_DYNAMIC_WORDS], float speed);
PL_API_END

static inline bool pl_cb1_dynamic_expansion_mapping(enum pl_cb1_base_mode mode)
{
    return mode == PL_CB1_BASE_DYNAMIC_EXPANSION || mode == PL_CB1_BASE_DYNAMIC_ADAPTIVE_HDR;
}

static inline bool pl_cb1_dynamic_mapping(enum pl_cb1_base_mode mode)
{
    return mode == PL_CB1_BASE_DYNAMIC_COMPRESSION || mode == PL_CB1_BASE_DYNAMIC_LIBPLACEBO ||
           pl_cb1_dynamic_expansion_mapping(mode);
}

static inline bool pl_cb1_mapping_limits_output(struct pl_cb1_hdr_mapping m)
{
    return !pl_cb1_dynamic_expansion_mapping(m.mode) || m.dynamic.limit_highlights;
}

#define PL_CB1_SDR_SUPERWHITE_NITS 122.976959f

static inline float pl_cb1_sdr_expansion_sample(float nits, float target, float white)
{
    const float y = fmaxf(0, nits) / 100;
    const float anchor = .776572528f, top = PL_CB1_SDR_SUPERWHITE_NITS / 100;
    const float diffuse = white / fmaxf(anchor, top * white / target);
    const float h = fminf(1, fmaxf(0, (y - anchor) / (top - anchor)));
    return fminf(target, y * diffuse + fmaxf(0, target - top * diffuse) * h * h * h);
}

static inline bool pl_cb1_standard_sdr_expansion(enum pl_cb1_base_mode mode)
{
    return mode == PL_CB1_BASE_BT2408 || mode == PL_CB1_BASE_BT2446A_INVERSE;
}

static inline bool pl_cb1_hdr_peak_expansion(struct pl_cb1_hdr_mapping m)
{
    return m.mode == PL_CB1_BASE_HDR && m.target_peak > 0 && !m.compressor.ratio;
}

static inline bool pl_cb1_mastered_base(enum pl_cb1_base_mode mode)
{
    return mode == PL_CB1_BASE_ST2094_10 || mode == PL_CB1_BASE_BT2446A ||
           mode == PL_CB1_BASE_SDR_REFERENCE;
}

PL_API_BEGIN
PL_API float pl_cb1_standard_mapping_sample(enum pl_cb1_base_mode mode, float nits);
PL_API float pl_cb1_dynamic_compression_sample(struct pl_cb1_hdr_mapping m, float nits);
PL_API float pl_cb1_dynamic_expansion_sample(struct pl_cb1_hdr_mapping m, float nits);
// Per-stream neutral Adaptive HDR transition. Zero on a stream/profile change.
// Advance once per picture in presentation seconds, including between readings.
// Borrow the curve for rendering only while moving. At rest use the analytical
// mapping, including its exact source-peak anchor.
#define PL_CB1_ADAPTIVE_STEPS 1024
struct pl_cb1_adaptive_curve {
    float extra[PL_CB1_ADAPTIVE_STEPS + 1];
    float target, master, peak, average;
    double pts;
    bool moving;
    unsigned char held, remaining;
};

PL_API bool pl_cb1_adaptive_advance(struct pl_cb1_adaptive_curve *curve,
                                   struct pl_cb1_hdr_mapping mapping, double pts);
PL_API float pl_cb1_adaptive_sample(const struct pl_cb1_adaptive_curve *curve, float nits);

PL_API float pl_cb1_st2094_10_sample(struct pl_cb1_hdr_mapping m, float nits, float black);
PL_API float pl_cb1_mastered_mapping_sample(struct pl_cb1_hdr_mapping m, float nits, float black);
PL_API_END

static inline bool pl_cb1_hdr_mapping_valid(struct pl_cb1_hdr_mapping m)
{
    if (!pl_cb1_compressor_valid(m.compressor))
        return false;
    if (pl_cb1_dynamic_mapping(m.mode))
        return m.target_peak >= 20 && m.target_peak <= 10000 &&
            m.source_peak >= 0 && m.source_peak <= 10000 &&
            (pl_cb1_dynamic_expansion_mapping(m.mode) ?
                (m.expansion_start >= 0 && m.expansion_start <= 1 &&
                 !m.dynamic.threshold_nits &&
                 (m.mode != PL_CB1_BASE_DYNAMIC_ADAPTIVE_HDR ||
                  (!m.expansion_start && !m.dynamic.limit_highlights &&
                   m.dynamic.strength == 1))) :
                (!m.expansion_start && !m.dynamic.limit_highlights)) &&
            m.dynamic.fallback_peak > 0 && m.dynamic.fallback_peak <= 10000 &&
            !m.compressor.ratio && m.dynamic.threshold_nits >= 0 &&
            m.dynamic.threshold_nits < m.target_peak &&
            m.dynamic.strength >= 0 && m.dynamic.strength <= 1 &&
            m.dynamic.scene_average >= 0 && m.dynamic.scene_average <= 10000 &&
            (m.dynamic.adaptation_speed == 0 ||
             (m.dynamic.adaptation_speed >= 0.5f && m.dynamic.adaptation_speed <= 2.0f)) &&
            (m.mode != PL_CB1_BASE_DYNAMIC_LIBPLACEBO ||
             (!m.dynamic.threshold_nits && m.dynamic.strength == 1));
    if (m.dynamic.threshold_nits || m.dynamic.strength || m.dynamic.fallback_peak ||
        m.dynamic.scene_average || m.dynamic.adaptation_speed || m.dynamic.limit_highlights)
        return false;
    if (pl_cb1_mastered_base(m.mode))
        return isfinite(m.source_peak) && m.source_peak > 0 && m.source_peak <= 10000 &&
            isfinite(m.target_peak) && m.target_peak >= 20 && m.target_peak <= 10000 &&
            !m.expansion_start && !m.compressor.ratio;
    if (m.mode != PL_CB1_BASE_HDR) {
        if (m.source_peak || m.expansion_start || m.compressor.ratio)
            return false;
        switch (m.mode) {
        case PL_CB1_BASE_IDENTITY:
        case PL_CB1_BASE_SDR_EXPANSION: return m.target_peak >= 20 && m.target_peak <= 10000;
        case PL_CB1_BASE_BT2408: return m.target_peak == 203;
        case PL_CB1_BASE_BT2446A_INVERSE: return m.target_peak == 1000;
        default: return false;
        }
    }
    if (!m.target_peak)
        return !m.source_peak && !m.expansion_start && !m.compressor.ratio;
    return m.target_peak >= 20 && m.target_peak <= 10000 &&
        m.source_peak >= 0 && m.source_peak <= 10000 &&
        (m.compressor.ratio ? !m.expansion_start && (m.source_peak > 0 || m.compressor.threshold_nits < m.target_peak) :
         m.expansion_start >= 0 && m.expansion_start < m.target_peak);
}

static inline bool pl_cb1_hdr_mapping_active(struct pl_cb1_hdr_mapping m)
{
    return m.target_peak && (m.mode != PL_CB1_BASE_HDR || m.compressor.ratio ||
        (m.source_peak > m.expansion_start && m.target_peak > m.source_peak));
}

static inline float pl_cb1_compressor_drive(struct pl_cb1_hdr_mapping m, float nits)
{
    const float threshold = m.compressor.threshold_nits, knee = m.compressor.knee_stops;
    float over;
    if (!threshold) {
        over = pl_cb1_black_compression_stops(nits, m.target_peak, knee);
    } else {
        const float stops = log2f(nits / threshold);
        const float edge = stops + knee * .5f;
        over = edge <= 0 ? 0 : edge < knee ? edge * edge / (2 * knee) : stops;
    }
    return nits * exp2f(-(1 - 1 / m.compressor.ratio) * over);
}

static inline float pl_cb1_hdr_mapping_sample(struct pl_cb1_hdr_mapping m, float nits)
{
    if (!pl_cb1_hdr_mapping_active(m) || nits <= 0)
        return nits;
    if (pl_cb1_dynamic_expansion_mapping(m.mode))
        return pl_cb1_dynamic_expansion_sample(m, nits);
    if (pl_cb1_dynamic_mapping(m.mode))
        return pl_cb1_dynamic_compression_sample(m, nits);
    if (pl_cb1_mastered_base(m.mode))
        return pl_cb1_mastered_mapping_sample(m, nits, 0);
    if (m.mode == PL_CB1_BASE_IDENTITY)
        return fminf(nits, m.target_peak);
    if (m.mode == PL_CB1_BASE_SDR_EXPANSION)
        return pl_cb1_sdr_expansion_sample(nits, m.target_peak, 203);
    if (pl_cb1_standard_sdr_expansion(m.mode))
        return pl_cb1_standard_mapping_sample(m.mode, nits);
    if (pl_cb1_hdr_peak_expansion(m)) {
        if (nits <= m.expansion_start)
            return nits;
        const float span = m.source_peak - m.expansion_start;
        const float gain = m.target_peak - m.source_peak;
        const float reserve = .02f * gain;
        if (nits <= m.source_peak) {
            const float t = (nits - m.expansion_start) / span;
            return nits + (gain - reserve) * t * t;
        }
        // Keep the derivative continuous and reserve headroom for source outliers.
        const float slope = 1 + 2 * (gain - reserve) / span;
        return m.target_peak - reserve / (1 + slope * (nits - m.source_peak) / reserve);
    }
    const float threshold = m.compressor.threshold_nits;
    const float compressed = pl_cb1_compressor_drive(m, nits);
    const float shoulder = threshold + .65f * (m.target_peak - threshold);
    if (m.source_peak > 0) {
        // Fit the existing compressor's shoulder to the declared source range.
        // Match the incoming slope at the join and reach the target at the master peak.
        const float end = fminf(m.source_peak, m.target_peak);
        const float drive = pl_cb1_compressor_drive(m, m.source_peak);
        const float join = fminf(shoulder, .65f * fminf(drive, end));
        if (compressed <= join)
            return compressed;
        const float t = fminf(1, (compressed - join) / (drive - join));
        const float range = end - join;
        return join + range * t / (t + (1 - t) * (range / (drive - join)));
    }
    if (compressed <= shoulder)
        return compressed;
    const float span = m.target_peak - shoulder;
    const float above = compressed - shoulder;
    return shoulder + span * (above / (span + above));
}

// Match Kodi CB1ProcessingTweaks.h. Persist stable keys, not these ABI ordinals.
enum pl_cb1_tweak {
    PL_CB1_TWEAK_EXPOSURE, PL_CB1_TWEAK_BRIGHTNESS, PL_CB1_TWEAK_CONTRAST,
    PL_CB1_TWEAK_PIVOT, PL_CB1_TWEAK_PUNCH, PL_CB1_TWEAK_MIDTONE_CONTRAST,
    PL_CB1_TWEAK_SHADOWS, PL_CB1_TWEAK_SHADOW_DEPTH, PL_CB1_TWEAK_SHADOW_DETAIL,
    PL_CB1_TWEAK_HIGHLIGHTS, PL_CB1_TWEAK_HIGHLIGHT_DIMMING, PL_CB1_TWEAK_KNEE,
    PL_CB1_TWEAK_ROLL_OFF, PL_CB1_TWEAK_MAPPING,
    PL_CB1_TWEAK_SATURATION, PL_CB1_TWEAK_VIBRANCE, PL_CB1_TWEAK_HUE,
    PL_CB1_TWEAK_RED_SATURATION, PL_CB1_TWEAK_GREEN_SATURATION, PL_CB1_TWEAK_BLUE_SATURATION,
    PL_CB1_TWEAK_SHADOW_HUE, PL_CB1_TWEAK_SHADOW_TINT, PL_CB1_TWEAK_HIGHLIGHT_HUE,
    PL_CB1_TWEAK_HIGHLIGHT_TINT, PL_CB1_TWEAK_TEMPERATURE, PL_CB1_TWEAK_WHITE_HOT,
    PL_CB1_TWEAK_HUE_PROTECTION, PL_CB1_TWEAK_CLIP_GUARD, PL_CB1_TWEAK_GAMUT_MAPPING,
    PL_CB1_TWEAK_RED_GAIN, PL_CB1_TWEAK_GREEN_GAIN, PL_CB1_TWEAK_BLUE_GAIN,
    PL_CB1_TWEAK_RED_OFFSET, PL_CB1_TWEAK_GREEN_OFFSET, PL_CB1_TWEAK_BLUE_OFFSET,
    PL_CB1_TWEAK_BLACK_LEVEL, PL_CB1_TWEAK_WHITE_LEVEL, PL_CB1_TWEAK_GAMMA,
    PL_CB1_TWEAK_COUNT,
};

#define PL_CB1_TWEAK_BIT(t) (UINT64_C(1) << (t))
#define PL_CB1_LUMA_MASK (PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_SATURATION) - 1)
#define PL_CB1_COLOR_MASK (PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_RED_GAIN) - 1 - PL_CB1_LUMA_MASK)
#define PL_CB1_TWEAK_MASK (PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_COUNT) - 1)
#define PL_CB1_CALIBRATION_MASK (PL_CB1_TWEAK_MASK & ~(PL_CB1_LUMA_MASK | PL_CB1_COLOR_MASK))
#define PL_CB1_LUT_MAX 4096

// The resolved target's display-light anchors, in nits (not PQ code values).
// Zero strength leaves that interval dormant. This is a relative correction
// to the owner's mapping, never a second principal mapper.
#define PL_CB1_TONAL_RANGES 4
enum pl_cb1_tonal_kind {
    PL_CB1_TONAL_BAND, PL_CB1_TONAL_SHELF, PL_CB1_TONAL_SHADOW_COMPRESSOR,
    PL_CB1_TONAL_EXPANSION, PL_CB1_TONAL_COMPRESSOR, PL_CB1_TONAL_OFFSET,
    PL_CB1_TONAL_SHADOW_LIFT,
};
struct pl_cb1_tonal_range {
    // Stops for ordinary bands; center marks a zero-nit start for expansion and compression.
    float left, center, right;
    float gain_stops; // Absolute nits for PL_CB1_TONAL_OFFSET.
    float parameter; // Shelf plateau end, expansion curvature, or compressor knee (stops).
    enum pl_cb1_tonal_kind kind;
    // Shadow Lift uses left = end nits, gain_stops = strength, parameter = black lift nits.
};

struct pl_cb1_quick_tone {
    float black_nits, white_nits, peak_nits;
    float shadow_end_nits, shadow_strength;
    float highlight_start_nits, highlight_strength;
    float domain_nits; // Actual linear RGB normalization, not the creative ceiling.
    unsigned range_count;
    struct pl_cb1_tonal_range ranges[PL_CB1_TONAL_RANGES];
    float peak_rolloff_start_nits; // Zero preserves the legacy peak behavior.
};

struct pl_cb1_processing {
    uint64_t mask;
    float values[PL_CB1_TWEAK_COUNT];
    unsigned lut_count;
    float lut_min[3], lut_max[3];
    const float *lut; // Interleaved RGB rows, borrowed for the immutable profile lifetime.
    uint64_t profile_id, profile_revision;
    struct pl_cb1_quick_tone quick;
};

struct pl_cb1_tweak_limits {
    float minimum, maximum, neutral;
    bool discrete;
};

static const struct pl_cb1_tweak_limits pl_cb1_tweak_limits[PL_CB1_TWEAK_COUNT] = {
    {-4,4,0,false}, {-1,1,0,false}, {.25f,4,1,false}, {.02f,.8f,.18f,false},
    {-1,1,0,false}, {-1,1,0,false}, {-1,1,0,false}, {-1,1,0,false},
    {-1,1,0,false}, {-1,1,0,false}, {0,1,0,false}, {0,1,0,false}, {0,1,0,false}, {0,2,0,true},
    {0,2,1,false}, {-1,1,0,false}, {-180,180,0,false}, {0,2,1,false},
    {0,2,1,false}, {0,2,1,false}, {-180,180,0,false}, {0,1,0,false},
    {-180,180,0,false}, {0,1,0,false}, {-1,1,0,false}, {0,1,0,false},
    {0,1,0,false}, {0,1,0,false}, {0,2,0,true},
    {.25f,4,1,false}, {.25f,4,1,false}, {.25f,4,1,false}, {-.25f,.25f,0,false},
    {-.25f,.25f,0,false}, {-.25f,.25f,0,false}, {-.1f,.1f,0,false}, {.5f,1.5f,1,false},
    {.5f,2,1,false},
};

static inline float pl_cb1_processing_value(const struct pl_cb1_processing *p, enum pl_cb1_tweak t)
{
    if ((unsigned) t >= PL_CB1_TWEAK_COUNT)
        return 0;
    return p && (p->mask & PL_CB1_TWEAK_BIT(t)) ? p->values[t] : pl_cb1_tweak_limits[t].neutral;
}

static inline bool pl_cb1_processing_quick_active(const struct pl_cb1_processing *p)
{
    return p && (p->quick.shadow_strength != 0 || p->quick.highlight_strength != 0 ||
                 p->quick.range_count != 0 || p->quick.peak_rolloff_start_nits != 0);
}

static inline bool pl_cb1_quick_tone_valid(const struct pl_cb1_quick_tone *q)
{
    if (!isfinite(q->black_nits) || !isfinite(q->white_nits) || !isfinite(q->peak_nits) ||
        !isfinite(q->domain_nits) || !isfinite(q->peak_rolloff_start_nits) ||
        (q->peak_rolloff_start_nits && (q->peak_rolloff_start_nits <= q->black_nits ||
                                        q->peak_rolloff_start_nits >= q->peak_nits)) ||
        !isfinite(q->shadow_end_nits) || !isfinite(q->highlight_start_nits) ||
        !isfinite(q->shadow_strength) || !isfinite(q->highlight_strength) ||
        q->shadow_strength < -1 || q->shadow_strength > 1 ||
        q->highlight_strength < 0 || q->highlight_strength > 1)
        return false;
    if (q->range_count > PL_CB1_TONAL_RANGES ||
        (q->range_count && (q->peak_nits <= 0 || q->shadow_strength || q->highlight_strength)))
        return false;
    bool shadow_lift = false;
    for (unsigned i = 0; i < q->range_count; i++) {
        const struct pl_cb1_tonal_range r = q->ranges[i];
        if (!isfinite(r.left) || !isfinite(r.center) || !isfinite(r.right) ||
            !isfinite(r.gain_stops) || !isfinite(r.parameter) ||
            fabsf(r.gain_stops) > (r.kind == PL_CB1_TONAL_OFFSET ? 1000 * PL_CB1_TONAL_RANGES : 16))
            return false;
        switch (r.kind) {
        case PL_CB1_TONAL_BAND:
            if (r.left >= r.center || r.center >= r.right) return false;
            break;
        case PL_CB1_TONAL_SHELF:
            if (r.left >= r.center || r.center > r.parameter || r.parameter >= r.right) return false;
            break;
        case PL_CB1_TONAL_EXPANSION:
            if ((r.center && (r.center != 1 || r.left || r.right != q->peak_nits)) ||
                r.left >= r.right || r.gain_stops < 0 || r.gain_stops > 4 ||
                r.parameter < .25f || r.parameter > 4) return false;
            break;
        case PL_CB1_TONAL_COMPRESSOR:
            if (r.center && (r.center != 1 || r.left || r.right)) return false;
            /* fall through */
        case PL_CB1_TONAL_SHADOW_COMPRESSOR:
            if (r.gain_stops < 0 || r.gain_stops >= 1 || r.parameter <= 0) return false;
            break;
        case PL_CB1_TONAL_SHADOW_LIFT:
            if (shadow_lift || r.left <= q->black_nits || r.left > q->peak_nits ||
                r.center || r.right || r.gain_stops < 0 || r.gain_stops > 2 ||
                r.parameter < 0 || r.parameter > (float)(.08 * (r.left - q->black_nits)))
                return false;
            shadow_lift = true;
            break;
        case PL_CB1_TONAL_OFFSET:
            if (i + 1 != q->range_count) return false;
            break;
        default:
            return false;
        }
    }
    // Legacy/unresolved neutral is represented by the all-zero struct.
    if (!q->peak_nits)
        return !q->domain_nits && !q->black_nits && !q->white_nits && !q->shadow_end_nits &&
               !q->shadow_strength && !q->highlight_start_nits && !q->highlight_strength;
    if (q->peak_nits < 0 || q->domain_nits < q->peak_nits || q->domain_nits > 10000 || q->black_nits < 0 ||
        q->white_nits <= q->black_nits || q->white_nits > q->peak_nits ||
        q->shadow_end_nits < 0 || q->shadow_end_nits > q->peak_nits ||
        q->highlight_start_nits < 0 || q->highlight_start_nits > q->peak_nits)
        return false;
    if (q->shadow_strength && (q->shadow_end_nits <= q->black_nits ||
                               q->shadow_end_nits > q->white_nits))
        return false;
    if (q->highlight_strength && (q->highlight_start_nits < q->white_nits ||
                                  q->highlight_start_nits >= q->peak_nits))
        return false;
    return true;
}

static inline bool pl_cb1_quick_tone_matches_peak(const struct pl_cb1_processing *p,
                                                 float peak_nits)
{
    // The shader normalizes linear RGB in its actual domain, which can be
    // wider than the authored creative reference peak.
    return !pl_cb1_processing_quick_active(p) ||
        (isfinite(peak_nits) && peak_nits > 0 &&
         fabsf(p->quick.domain_nits - peak_nits) <= fmaxf(1e-4f,peak_nits*1e-5f));
}

// Validate only on profile admission or change, before constructing/uploading LUTs.
static inline bool pl_cb1_processing_controls_valid(const struct pl_cb1_processing *p)
{
    if (!p)
        return true;
    if ((p->mask & ~PL_CB1_TWEAK_MASK) || !pl_cb1_quick_tone_valid(&p->quick) ||
        (pl_cb1_processing_quick_active(p) && pl_cb1_processing_value(p,PL_CB1_TWEAK_MAPPING)))
        return false;
    for (unsigned t = 0; t < PL_CB1_TWEAK_COUNT; t++) {
        if (!(p->mask & PL_CB1_TWEAK_BIT(t)))
            continue;
        const float v = p->values[t];
        const struct pl_cb1_tweak_limits range = pl_cb1_tweak_limits[t];
        if (!isfinite(v) || v < range.minimum || v > range.maximum ||
            (range.discrete && truncf(v) != v))
            return false;
    }
    if (!p->lut_count)
        return true;
    if (p->lut_count < 2 || p->lut_count > PL_CB1_LUT_MAX || !p->lut)
        return false;
    for (unsigned c = 0; c < 3; c++) {
        if (!isfinite(p->lut_min[c]) || !isfinite(p->lut_max[c]) ||
            p->lut_min[c] < 0 || p->lut_max[c] > 1 || p->lut_min[c] >= p->lut_max[c])
            return false;
    }
    return true;
}

static inline bool pl_cb1_processing_valid(const struct pl_cb1_processing *p)
{
    if (!pl_cb1_processing_controls_valid(p))
        return false;
    if (!p)
        return true;
    for (unsigned i = 0; i < 3 * p->lut_count; i++) {
        if (!isfinite(p->lut[i]) || p->lut[i] < 0 || p->lut[i] > 1)
            return false;
    }
    return true;
}

static inline bool pl_cb1_processing_scalar_stage_active(const struct pl_cb1_processing *p,
                                                        uint64_t mask)
{
    if (!p || !(p->mask & mask))
        return false;
    for (unsigned t = 0; t < PL_CB1_TWEAK_COUNT; t++) {
        if (!(p->mask & mask & PL_CB1_TWEAK_BIT(t)) ||
            p->values[t] == pl_cb1_tweak_limits[t].neutral)
            continue;
        // Keep dependent values as preferences but they have no pixel owner
        // when their driving operation is neutral.
        switch (t) {
        case PL_CB1_TWEAK_PIVOT:
            if (pl_cb1_processing_value(p,PL_CB1_TWEAK_CONTRAST) == 1)
                continue;
            break;
        case PL_CB1_TWEAK_SHADOW_HUE:
            if (pl_cb1_processing_value(p,PL_CB1_TWEAK_SHADOW_TINT) == 0)
                continue;
            break;
        case PL_CB1_TWEAK_HIGHLIGHT_HUE:
            if (pl_cb1_processing_value(p,PL_CB1_TWEAK_HIGHLIGHT_TINT) == 0)
                continue;
            break;
        case PL_CB1_TWEAK_HUE_PROTECTION:
            if (pl_cb1_processing_value(p,PL_CB1_TWEAK_HUE) == 0)
                continue;
            break;
        }
        return true;
    }
    return false;
}

static inline bool pl_cb1_processing_stage_active(const struct pl_cb1_processing *p, uint64_t mask)
{
    return pl_cb1_processing_scalar_stage_active(p,mask) ||
           (p && (mask & PL_CB1_CALIBRATION_MASK) && p->lut_count);
}

static inline bool pl_cb1_processing_luma_active(const struct pl_cb1_processing *p)
{
    return pl_cb1_processing_quick_active(p) ||
           pl_cb1_processing_scalar_stage_active(p, PL_CB1_LUMA_MASK & ~PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_MAPPING));
}

static inline bool pl_cb1_processing_active(const struct pl_cb1_processing *p)
{
    return pl_cb1_processing_quick_active(p) || pl_cb1_processing_stage_active(p, PL_CB1_TWEAK_MASK);
}

static inline float pl_cb1_unit(float v)
{
    return fminf(1, fmaxf(0, v));
}

static inline float pl_cb1_odds(float x, float gain)
{
    return gain == 1 ? x : x * gain / (1 + (gain - 1) * x);
}

static inline float pl_cb1_low(float x, float pivot, float exponent)
{
    return x >= pivot || exponent == 1 ? x : pivot * powf(x / pivot, exponent);
}

static inline float pl_cb1_high(float x, float pivot, float exponent)
{
    return x <= pivot || exponent == 1 ? x : pivot + (1 - pivot) * powf((x - pivot) / (1 - pivot), exponent);
}

static inline float pl_cb1_contrast(float x, float pivot, float contrast)
{
    return pl_cb1_high(pl_cb1_low(x, pivot, contrast), pivot, 1 / contrast);
}

// Rational shoulder, continuous with unit derivative at the knee.
static inline float pl_cb1_shoulder(float x, float start, float amount)
{
    return x <= start || amount == 0 ? x : start + (x - start) / (1 + amount * (x - start) / (1 - start));
}

static inline float pl_cb1_tonal_offset(const struct pl_cb1_quick_tone *q, float y)
{
    if (!q->range_count) return y;
    const struct pl_cb1_tonal_range last = q->ranges[q->range_count - 1];
    if (last.kind != PL_CB1_TONAL_OFFSET) return y;
    const float adjusted = fmaxf(q->black_nits, y * q->domain_nits + last.gain_stops);
    return (q->peak_rolloff_start_nits ? adjusted : fminf(q->peak_nits, adjusted)) / q->domain_nits;
}

static inline float pl_cb1_knee(float distance, float width)
{
    const float edge = distance + .5f * width;
    if (edge <= 0) return 0;
    return edge < width ? .5f * edge * edge / width : distance;
}

static inline float pl_cb1_shadow_lift(const struct pl_cb1_tonal_range *r, float nits, float black)
{
    const float above_black = nits - black;
    if (above_black <= 0) return 0;
    float lift = r->gain_stops * pl_cb1_knee(r->left - log2f(above_black), r->parameter);
    // Bound the lift to three stops without a hard knee.
    if (lift > 2) lift = 2 + (lift - 2) / (1 + (lift - 2));
    // Match the untouched slope at the black anchor, including when it
    // falls between two texels in the fourth-root luminance LUT.
    const float toe = pl_cb1_unit(above_black / fmaxf(black, .001f));
    lift *= toe * toe * (3 - 2 * toe);
    if (!lift) return 0;
    return log2f(1 + (above_black / nits) * (exp2f(lift) - 1));
}

static inline float pl_cb1_tonal_shadow_lift(const struct pl_cb1_quick_tone *q,
                                              const struct pl_cb1_tonal_range *r, float x)
{
    if (x >= r->left / q->domain_nits || (!r->gain_stops && !r->parameter))
        return x;
    const float above_black = fmaxf(0, x * q->domain_nits - q->black_nits);
    const float t = pl_cb1_unit(above_black / (r->left - q->black_nits));
    const float blend = 1 - t;
    return x + (r->parameter + r->gain_stops * above_black) * blend * blend / q->domain_nits;
}

static inline float pl_cb1_peak_shoulder(float x, float start, float pad)
{
    const float excess = x - start;
    return excess <= 0 ? x : start + pad * (excess / (pad + excess));
}

static inline float pl_cb1_tonal_peak_rolloff(const struct pl_cb1_quick_tone *q, float x)
{
    if (!q->peak_rolloff_start_nits)
        return x;
    const float peak = q->peak_nits / q->domain_nits;
    const float start = q->peak_rolloff_start_nits / q->domain_nits;
    const float pad = (q->peak_nits - q->peak_rolloff_start_nits) / q->domain_nits;
    return fminf(peak, pl_cb1_peak_shoulder(x, start, pad));
}

static inline float pl_cb1_tonal_ranges_sample(const struct pl_cb1_quick_tone *q, float x)
{
    bool dynamics = false;
    if (x > q->black_nits / q->domain_nits) {
        const float stops = log2f(x * q->domain_nits);
        float gain = 0;
        for (unsigned i = 0; i < q->range_count; i++) {
            const struct pl_cb1_tonal_range r = q->ranges[i];
            if (r.kind > PL_CB1_TONAL_SHELF || stops <= r.left || stops >= r.right)
                continue;
            const float plateau = r.kind == PL_CB1_TONAL_SHELF ? r.parameter : r.center;
            const float t = stops < r.center ? (stops - r.left) / (r.center - r.left)
                : stops > plateau ? (r.right - stops) / (r.right - plateau) : 1;
            gain += r.gain_stops * t * t * (3 - 2 * t);
        }
        for (unsigned i = 0; i < q->range_count; i++) {
            const struct pl_cb1_tonal_range r = q->ranges[i];
            const float d = stops + gain - r.left;
            if (r.kind == PL_CB1_TONAL_SHADOW_COMPRESSOR) {
                gain += pl_cb1_shadow_lift(&r, (x * q->domain_nits) * exp2f(gain), q->black_nits);
            } else if (r.kind == PL_CB1_TONAL_EXPANSION) {
                dynamics = true;
                if (!r.center && d <= 0) continue;
                const float t = r.center ? x * q->domain_nits * exp2f(gain) / r.right :
                    d / (r.right - r.left);
                const float k = r.parameter;
                const float rise = expm1f(k), scale = rise - k;
                // Continue with the same slope at t=1, with bounded gain beyond it.
                const float shape = t <= 1 ? (expm1f(k*t) - k*t) / scale
                                           : 1 + (k * rise / scale) * ((t - 1) / t);
                gain += r.gain_stops * shape;
            } else if (r.kind == PL_CB1_TONAL_COMPRESSOR) {
                dynamics = true;
                const float over = r.center ? pl_cb1_black_compression_stops(
                    x * q->domain_nits * exp2f(gain), q->peak_nits, r.parameter) :
                    pl_cb1_knee(d, r.parameter);
                gain -= r.gain_stops * over;
            }
        }
        x *= exp2f(gain);
    }
    for (unsigned i = 0; i < q->range_count; i++) {
        const struct pl_cb1_tonal_range *r = &q->ranges[i];
        if (r->kind == PL_CB1_TONAL_SHADOW_LIFT) {
            x = pl_cb1_tonal_shadow_lift(q, r, x);
            break;
        }
    }
    if (dynamics && !q->peak_rolloff_start_nits) {
        const float peak = q->peak_nits / q->domain_nits;
        const float pad = .02f * peak;
        x = pl_cb1_peak_shoulder(x, peak - pad, pad);
    }
    return pl_cb1_tonal_offset(q, x);
}

// Warp the relative shadow/shoulder only in their own intervals. Shadow
// derivatives agree with identity at both ends. Shoulder enters with unit
// derivative and reduces slope at the fixed ceiling. Both are monotone for
// the validated strengths, preserve anchors, and never lift the black floor.
static inline float pl_cb1_quick_tone_legacy(const struct pl_cb1_quick_tone *q, float x)
{
    if (!q->shadow_strength && !q->highlight_strength)
        return x;
    const float black = q->black_nits / q->domain_nits;
    const float end = q->shadow_end_nits / q->domain_nits;
    const float start = q->highlight_start_nits / q->domain_nits;
    const float ceiling = q->peak_nits / q->domain_nits;
    if (q->shadow_strength && x > black && x < end) {
        const float t = (x - black) / (end - black), z = t * (1 - t);
        return x + (end - black) * (4 * q->shadow_strength * z*z);
    }
    if (q->highlight_strength && x > start && x < ceiling) {
        const float t = (x - start) / (ceiling - start);
        return x + (ceiling - start) * (q->highlight_strength * t*t*(1-t));
    }
    return x;
}

static inline float pl_cb1_quick_tone_before_rolloff(const struct pl_cb1_quick_tone *q, float x)
{
    return q->range_count ? pl_cb1_tonal_ranges_sample(q, x) : pl_cb1_quick_tone_legacy(q, x);
}

static inline float pl_cb1_quick_tone_sample(const struct pl_cb1_quick_tone *q, float x)
{
    return pl_cb1_tonal_peak_rolloff(q, pl_cb1_quick_tone_before_rolloff(q, x));
}

// Output-referred luma correction in [0,1]. Every operation is monotone;
// the original recipe or explicit principal mapping runs once before this LUT.
static inline float pl_cb1_source_tone_nits(const struct pl_cb1_quick_tone *q, float nits)
{
    return q && q->domain_nits > 0 ?
        pl_cb1_quick_tone_sample(q, nits / q->domain_nits) * q->domain_nits : nits;
}

static inline float pl_cb1_processing_luma(const struct pl_cb1_processing *p, float x)
{
    if (!p)
        return x;
    if (pl_cb1_processing_quick_active(p))
        x = pl_cb1_quick_tone_before_rolloff(&p->quick, x);
    if (pl_cb1_processing_scalar_stage_active(p, PL_CB1_LUMA_MASK & ~PL_CB1_TWEAK_BIT(PL_CB1_TWEAK_MAPPING))) {
        // Extend the scalar curve continuously beyond its normalized endpoint.
        // The soft limiter needs distinct levels above the peak after a band or offset.
        const float excess = p->quick.peak_rolloff_start_nits ? fmaxf(0, x - 1) : 0;
#define CB1_VALUE(t) pl_cb1_processing_value(p, PL_CB1_TWEAK_##t)
        x = pl_cb1_odds(pl_cb1_unit(x), exp2f(CB1_VALUE(EXPOSURE)));
        x = pl_cb1_odds(x, exp2f(2 * CB1_VALUE(BRIGHTNESS)));
        x = pl_cb1_contrast(x, CB1_VALUE(PIVOT), CB1_VALUE(CONTRAST));
        x = pl_cb1_contrast(x, .5f, exp2f(CB1_VALUE(PUNCH)));
        x = pl_cb1_contrast(x, .35f, exp2f(CB1_VALUE(MIDTONE_CONTRAST)));
        x = pl_cb1_low(x, .5f, exp2f(-2 * CB1_VALUE(SHADOWS)));
        x = pl_cb1_low(x, .25f, exp2f(2 * CB1_VALUE(SHADOW_DEPTH)));
        x = pl_cb1_low(x, .12f, exp2f(-2 * CB1_VALUE(SHADOW_DETAIL)));
        x = pl_cb1_high(x, .5f, exp2f(-2 * CB1_VALUE(HIGHLIGHTS)));
        x = pl_cb1_shoulder(x, .6f, CB1_VALUE(HIGHLIGHT_DIMMING));
        x = pl_cb1_shoulder(x, .7f, CB1_VALUE(KNEE));
        x = pl_cb1_shoulder(x, .85f, CB1_VALUE(ROLL_OFF));
#undef CB1_VALUE
        x = pl_cb1_unit(x);
        if (excess > 0)
            x += excess;
    }
    return pl_cb1_tonal_peak_rolloff(&p->quick, x);
}

// Mastering Relative uses the actual mastering-display peak, not MaxCLL or a
// per-frame statistic. Mode 1 compresses only; mode 2 is explicit inverse
// expansion (and refuses a smaller target). Below the explicit reference white
// the nits are unchanged. Above white, a rational segment with unit entry
// derivative arrives at the target ceiling; there is no invented source peak.
static inline bool pl_cb1_processing_map(unsigned mode, float input_nits, float mastering_peak,
                                         float target_peak, float reference_white_nits, float *output_nits)
{
    if (!output_nits || !isfinite(input_nits) || input_nits < 0 || mode > 2)
        return false;
    if (mode == 0) {
        *output_nits = input_nits;
        return true;
    }
    if (!isfinite(mastering_peak) || !isfinite(target_peak) || !isfinite(reference_white_nits) ||
        mastering_peak > 10000 || target_peak > 10000 || reference_white_nits <= 0 ||
        reference_white_nits >= fminf(mastering_peak, target_peak) ||
        (mode == 2 && target_peak < mastering_peak))
        return false;
    if ((mode == 1 && target_peak >= mastering_peak) || input_nits <= reference_white_nits) {
        *output_nits = input_nits;
        return true;
    }
    const float span = target_peak - reference_white_nits;
    const float source_span = mastering_peak - reference_white_nits;
    const float t = pl_cb1_unit((input_nits - reference_white_nits) / source_span);
    const float a = span / source_span;
    *output_nits = reference_white_nits + span * t / (a * (1 - t) + t);
    return true;
}

static inline float pl_cb1_dot(const float a[3], const float b[3])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// RGB is target-primary linear light [0,1]; weights are positive target luma
// coefficients. Chroma is always projected onto the constant-luma plane.
// Artistic tint envelopes vanish at black and reference white.
static inline void pl_cb1_processing_color(const struct pl_cb1_processing *p, float rgb[3],
                                            const float weights[3])
{
    if (!pl_cb1_processing_stage_active(p, PL_CB1_COLOR_MASK))
        return;
#define CB1_VALUE(t) pl_cb1_processing_value(p, PL_CB1_TWEAK_##t)
    if (rgb[0] == rgb[1] && rgb[1] == rgb[2] &&
        CB1_VALUE(SHADOW_TINT) == 0 && CB1_VALUE(HIGHLIGHT_TINT) == 0 &&
        CB1_VALUE(TEMPERATURE) == 0)
        return;
    const float sum = weights[0] + weights[1] + weights[2];
    const float w[3] = {weights[0]/sum, weights[1]/sum, weights[2]/sum};
    const float y = pl_cb1_unit(pl_cb1_dot(rgb, w));
    if (y <= 0 || y >= 1)
        return;
    const float deg = .017453292519943295f;
    const float low = fminf(rgb[0], fminf(rgb[1], rgb[2]));
    const float peak = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
    const float range = peak - low;
    const float sat = peak > 0 ? range / peak : 0;
    float selective = 1;
    if (range > 0) {
        selective += fmaxf(0, rgb[0] - fmaxf(rgb[1],rgb[2])) / range * (CB1_VALUE(RED_SATURATION) - 1);
        selective += fmaxf(0, rgb[1] - fmaxf(rgb[0],rgb[2])) / range * (CB1_VALUE(GREEN_SATURATION) - 1);
        selective += fmaxf(0, rgb[2] - fmaxf(rgb[0],rgb[1])) / range * (CB1_VALUE(BLUE_SATURATION) - 1);
    }
    const float scale = CB1_VALUE(SATURATION) * (1 + CB1_VALUE(VIBRANCE)*(1-sat)) *
                        selective * (1 - CB1_VALUE(WHITE_HOT)*y*y*y*y);
    const float angle = deg * CB1_VALUE(HUE) * (1 - CB1_VALUE(HUE_PROTECTION)*sat);
    const float co = cosf(angle), si = sinf(angle)*.5773502691896258f;
    const float base[3] = {rgb[0]-y, rgb[1]-y, rgb[2]-y};
    const float cast[3] = {1,0,-1};
    const float s = .6f * CB1_VALUE(SHADOW_TINT) * y*(1-y)*(1-y);
    const float h = .6f * CB1_VALUE(HIGHLIGHT_TINT) * y*y*(1-y);
    const float temperature = .4f * CB1_VALUE(TEMPERATURE)*y*(1-y);
    float chroma[3];
    for (unsigned i = 0; i < 3; i++) {
        const float phase = i * 2.0943951023931955f;
        chroma[i] = scale * (co * base[i] + si * (base[(i+2)%3]-base[(i+1)%3])) +
            s * cosf(deg*CB1_VALUE(SHADOW_HUE)-phase) +
            h * cosf(deg*CB1_VALUE(HIGHLIGHT_HUE)-phase) + temperature*cast[i];
    }
    const float offset = pl_cb1_dot(chroma,w);
    float ratio = 0;
    for (unsigned i = 0; i < 3; i++) {
        chroma[i] -= offset;
        ratio = fmaxf(ratio, fmaxf(chroma[i]/(1-y), -chroma[i]/y));
    }
    // Compress along the entire chroma ray, not per-channel clip. Optional
    // smooth gamut modes/guard move the rational knee inside the boundary.
    const float knee = 1 - .25f*CB1_VALUE(GAMUT_MAPPING) -.25f*CB1_VALUE(CLIP_GUARD);
    float gain = 1;
    if (ratio > knee) {
        const float d = ratio-knee;
        const float bounded = knee == 1 ? 1 : knee + d/(1+d/(1-knee));
        gain = bounded/ratio;
    }
    for (unsigned i = 0; i < 3; i++)
        rgb[i] = pl_cb1_unit(y + chroma[i]*gain);
#undef CB1_VALUE
}

// Same color operation for both GLES and libplacebo. Parameters are consecutive
// descriptor values packed into four vec4s, using neutral defaults for unset bits.
#define PL_CB1_COLOR_GLSL \
    "vec3 cb1_processing_color(vec3 rgb, vec3 weights, vec4 a, vec4 b, vec4 c, vec4 d) {\n" \
    "  if (rgb.r == rgb.g && rgb.g == rgb.b && b.w == 0.0 && c.y == 0.0 && c.z == 0.0) return rgb;\n" \
    "  vec3 w = weights / (weights.x + weights.y + weights.z);\n" \
    "  float y = clamp(dot(rgb,w),0.0,1.0);\n" \
    "  if (y <= 0.0 || y >= 1.0) return rgb;\n" \
    "  float lo = min(rgb.r,min(rgb.g,rgb.b)), peak = max(rgb.r,max(rgb.g,rgb.b));\n" \
    "  float range = peak-lo, sat = peak > 0.0 ? range/peak : 0.0;\n" \
    "  float selective = 1.0;\n" \
    "  if (range > 0.0) selective += dot(max(rgb - max(rgb.gbr,rgb.brg),vec3(0.0)),vec3(a.w,b.x,b.y)-1.0)/range;\n" \
    "  float scale = a.x*(1.0+a.y*(1.0-sat))*selective*(1.0-c.w*y*y*y*y);\n" \
    "  float angle = radians(a.z)*(1.0-d.x*sat);\n" \
    "  vec3 base = rgb-y, phase = vec3(0.0,2.0943951023931955,4.188790204786391);\n" \
    "  float s = 0.6*b.w*y*(1.0-y)*(1.0-y), h = 0.6*c.y*y*y*(1.0-y);\n" \
    "  vec3 chroma = scale*(cos(angle)*base + sin(angle)*0.5773502691896258*(base.brg-base.gbr))\n" \
    "    + s*cos(vec3(radians(b.z))-phase) + h*cos(vec3(radians(c.x))-phase)\n" \
    "    + 0.4*c.z*y*(1.0-y)*vec3(1.0,0.0,-1.0);\n" \
    "  chroma -= dot(chroma,w);\n" \
    "  vec3 ratios = max(chroma/(1.0-y),-chroma/y);\n" \
    "  float ratio = max(ratios.x,max(ratios.y,ratios.z)), knee = 1.0-0.25*d.z-0.25*d.y;\n" \
    "  float gain = 1.0;\n" \
    "  if (ratio > knee) { float delta = ratio-knee; gain = (knee == 1.0 ? 1.0 : knee+delta/(1.0+delta/(1.0-knee)))/ratio; }\n" \
    "  return clamp(vec3(y)+chroma*gain,0.0,1.0);\n" \
    "}\n"

// Channel-domain linear interpolation in the validated display-linear 1D LUT.
static inline float pl_cb1_processing_lut(const struct pl_cb1_processing *p, unsigned c, float x)
{
    if (!p || !p->lut_count)
        return x;
    const float pos = pl_cb1_unit((x-p->lut_min[c])/(p->lut_max[c]-p->lut_min[c]))*(p->lut_count-1);
    const unsigned i = (unsigned) pos;
    const float low = p->lut[3*i+c];
    if (i + 1 >= p->lut_count)
        return low;
    return low + (pos-i)*(p->lut[3*(i+1)+c]-low);
}

// Scalar display-linear gain/offset, levels and gamma. Keep an imported LUT
// on its exact sample grid rather than resampling potentially narrow domains.
static inline float pl_cb1_processing_calibration_scalar(const struct pl_cb1_processing *p,
                                                         unsigned c, float x)
{
    if (!pl_cb1_processing_scalar_stage_active(p, PL_CB1_CALIBRATION_MASK))
        return x;
    const float gain = pl_cb1_processing_value(p, (enum pl_cb1_tweak)(PL_CB1_TWEAK_RED_GAIN+c));
    const float offset = pl_cb1_processing_value(p, (enum pl_cb1_tweak)(PL_CB1_TWEAK_RED_OFFSET+c));
    const float black = pl_cb1_processing_value(p, PL_CB1_TWEAK_BLACK_LEVEL);
    const float white = pl_cb1_processing_value(p, PL_CB1_TWEAK_WHITE_LEVEL);
    const float gamma = pl_cb1_processing_value(p, PL_CB1_TWEAK_GAMMA);
    x = pl_cb1_unit((pl_cb1_unit(x)*gain+offset)*white+black);
    if (gamma != 1)
        x = powf(x, 1/gamma);
    return x;
}

// Exact GPU counterpart to the scalar equation above; levels = white, black,
// 1/gamma. Preserve the original sampled domain clamp before calibration.
// Do not resample gain/offset/gamma through a finite grid near zero.
#define PL_CB1_CALIBRATION_GLSL \
    "vec3 cb1_processing_calibration(vec3 rgb, vec3 gain, vec3 offset, vec3 levels) {\n" \
    "  vec3 x = clamp((clamp(rgb,0.0,1.0)*gain+offset)*levels.x+levels.y,0.0,1.0);\n" \
    "  return levels.z == 1.0 ? x : pow(x,vec3(levels.z));\n" \
    "}\n"

static inline float pl_cb1_processing_calibration(const struct pl_cb1_processing *p, unsigned c, float x)
{
    return pl_cb1_processing_lut(p,c,pl_cb1_processing_calibration_scalar(p,c,x));
}

static inline void pl_cb1_processing_calibrate(const struct pl_cb1_processing *p, float rgb[3])
{
    for (unsigned c = 0; c < 3; c++)
        rgb[c] = pl_cb1_processing_calibration(p, c, rgb[c]);
}

#endif // LIBPLACEBO_CB1_PROCESSING_H_
