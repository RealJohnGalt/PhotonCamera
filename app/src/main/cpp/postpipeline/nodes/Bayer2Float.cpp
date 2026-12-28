//
// Created by eszdman on 21.11.2026.
//

#ifndef PHOTON_POST_BAYER2FLOAT_SETTINGS
#define PHOTON_POST_BAYER2FLOAT_SETTINGS
#include "framework/tuning/Annotations.hpp"

namespace photon::post::settings {
struct Bayer2Float {
    TUNABLE_OPTION("Bayer2Float", "Inpaint Opposed Highlights",
            "Enable inpainting of opposed highlights to reconstruct chrominance")
    bool hlInpaintOpposed = true;

    TUNABLE("Bayer2Float", "Highlight Clip", "Scale of the highlight clip level for inpainting", 0.1f, 4.0f, 0.1f)
    float hlClip = 1.0f;
};
} // namespace photon::post::settings
#endif

#ifndef PHOTON_DISCOVER_TUNABLES
#include "postpipeline/PostGraph.hpp"
#include "chroma_analyze.hpp"
#include "mask_bayer.hpp"
#include "mask_rgb.hpp"
#include "accum_rgb.hpp"
#include "tofloat_rgb.hpp"
#include "dilate.hpp"
#include "accum_bayer.hpp"
#include "tofloat_bayer.hpp"
#include "tofloat_repaired.hpp"
#include "mask_repaired.hpp"
#include "accum_repaired.hpp"
#include <optional>

namespace photon::post {
using namespace shaders;
namespace {
class Bayer2Float final : public PostNode {
  public:
    Bayer2Float(const BayerSettings& settings, Size offset) : settings_(settings), offset_(offset) {}

  private:
    const BayerSettings& settings_;
    Size offset_;
    void run(PostState&) override;
};

struct ChromaResult {
    Plane<Format::rgba16f> plane;
    bool hasChroma = false;
};

// Chroma correction plane (1x1 RGBA16F: rgb = chroma offsets, a = presence
// flag) plus CPU-side presence for rawClipLevel bookkeeping. The count
// download stays (tiny, early, and its result gates the dilate/accum work
// exactly as before); the row-sums download is replaced by a GPU analyze
// kernel, removing the second drain.
template <class Mask, class Accum, Format F>
ChromaResult opposedHighlights(PostState& s, const BayerSettings& raw, Plane<F> input) {
    auto zeroPlane = [&] {
        uint16_t zeros[4] = {};
        return Plane<Format::rgba16f>{s.uploadHalf(zeros, {1, 1}, 4), {1, 1}};
    };
    Size grid{s.image.x / 3, s.image.y / 3};
    if (!raw.hlInpaintOpposed || raw.cfaPattern == 4 || grid.x < 8 || grid.y < 8) {
        return {zeroPlane(), false};
    }
    float clip = .987f * raw.hlClip;
    auto mask = s.uintImage(grid);
    auto count = s.gpu.tensorT(std::vector<uint32_t>{0});
    s.upload({count});
    typename Mask::Parameters m;
    m.u_size = s.image;
    m.u_msize = grid;
    m.CfaPattern = raw.cfaPattern;
    if constexpr (F != Format::rgba16f) m.QuadBayer = s.settings.demosaicing == Demosaicing::quad;
    auto wp = s.settings.whitePoint;
    if constexpr (F == Format::rgba16f) wp.fill(1.f);
    for (int c = 0; c < 3; ++c) {
        if (wp[c] <= 0) wp[c] = 1;
        m.u_clipthr[c] = clip * wp[c];
    }
    FramePasses::GridProgram<Mask> maskProgram({s.passes, grid});
    maskProgram.setVars(m);
    maskProgram.bindInputs(Mask::u_raw(input)).writeTo(Mask::MaskOut(mask), Mask::ClipCount({count, {1, 1}}));
    s.download({count});
    if (count->data()[0] == 0) return {zeroPlane(), false};

    auto barrier = [&](const std::shared_ptr<kp::Memory>& buf, vk::AccessFlagBits srcA,
                       vk::AccessFlagBits dstA, vk::PipelineStageFlagBits srcS,
                       vk::PipelineStageFlagBits dstS) {
        s.sequence->record<kp::OpMemoryBarrier>(Resources{buf}, srcA, dstA, srcS, dstS);
    };
    constexpr auto cs = vk::PipelineStageFlagBits::eComputeShader;
    constexpr auto sw = vk::AccessFlagBits::eShaderWrite;
    constexpr auto sr = vk::AccessFlagBits::eShaderRead;
    barrier(mask.memory, sw, sr, cs, cs);
    auto dilated = s.uintImage(grid);
    dilate::Parameters d;
    d.u_msize = grid;
    auto dilateProgram = s.passes.useProgram<dilate>(grid);
    dilateProgram.setVars(d);
    dilateProgram.bindInputs(dilate::MaskIn(mask)).writeTo(dilate::MaskDil(dilated));
    barrier(dilated.memory, sw, sr, cs, cs);
    auto rows = s.gpu.tensorT<int32_t>(std::size_t(s.image.y) * 6);
    typename Accum::Parameters p;
    p.u_size = s.image;
    p.u_msize = grid;
    p.u_whitepoint = wp;
    p.u_loclip.fill(.2f * clip);
    p.u_clip = clip;
    p.CfaPattern = raw.cfaPattern;
    if constexpr (F != Format::rgba16f) p.QuadBayer = s.settings.demosaicing == Demosaicing::quad;
    FramePasses::GridProgram<Accum> accumProgram({s.passes, {64, s.image.y}});
    accumProgram.setVars(p);
    accumProgram.bindInputs(Accum::u_raw(input), Accum::Mask(dilated))
        .writeTo(Accum::RowSums({rows, {6, s.image.y}}));
    barrier(rows, sw, sr, cs, cs);
    Plane<Format::rgba16f> chromaPlane{
        std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(s.gpu, 1, 1, 4)), {1, 1}};
    auto analyzeProg = s.passes.useProgram<shaders::chroma_analyze>(Size{64, 1});
    analyzeProg.setVar(shaders::chroma_analyze::uRows, s.image.y);
    analyzeProg.bindInputs(shaders::chroma_analyze::Count({count, {1, 1}}),
                           shaders::chroma_analyze::Rows({rows, {6, s.image.y}}))
               .writeTo(shaders::chroma_analyze::Chroma(chromaPlane));
    barrier(chromaPlane.memory, sw, sr, cs, vk::PipelineStageFlagBits::eFragmentShader);
    return {chromaPlane, true};
}

} // namespace

void Bayer2Float::run(PostState& s) {
    Rgba map{s.uploadHalf(settings_.gainMap.data(), settings_.mapSize, 4), settings_.mapSize};
    s.gainMap = map;
    auto configure = [&](auto& p) {
        p.CfaPattern = settings_.cfaPattern;
        p.RawInvSize = {1.f / s.image.x, 1.f / s.image.y};
        p.OFFSET = offset_;
        p.HLCLIP = .987f * settings_.hlClip;
    };
    if (s.settings.demosaicing == Demosaicing::mergedRgb) {
        auto chroma = opposedHighlights<mask_rgb, accum_rgb>(s, settings_, s.rgb);
        tofloat_rgb::Parameters params;
        configure(params);
        auto out = s.nextRgb();
        auto program = s.passes.useProgram<tofloat_rgb>();
        program.setVars(params);
        program.bindInputs(tofloat_rgb::InputBuffer(s.rgb), tofloat_rgb::GainMap(map),
                           tofloat_rgb::Chroma(chroma.plane)).writeTo(out);
        s.rgb = out;
    } else {
        auto calibrate = [&](auto input, auto shader, auto mask, auto accum) {
            using Convert = decltype(shader);
            auto chroma = opposedHighlights<decltype(mask), decltype(accum)>(s, settings_, input);
            typename Convert::Parameters params;
            configure(params);
            params.QuadBayer = s.settings.demosaicing == Demosaicing::quad;
            params.RawSize = s.image;
            params.whitePoint = s.settings.whitePoint;
            if (chroma.hasChroma) {
                for (float wp : s.settings.whitePoint)
                    if (wp > 0 && wp < 1) s.rawClipLevel = std::max(s.rawClipLevel, 1.f / wp);
            }
            auto calibrated = s.scalar(s.image);
            FramePasses::Program<Convert> program({s.passes});
            program.setVars(params);
            program.bindInputs(Convert::InputBuffer(input), Convert::GainMap(map),
                               Convert::Chroma(chroma.plane)).writeTo(calibrated);
            s.cfa = calibrated;
        };
        if (s.cfa.memory)
            calibrate(s.cfa, tofloat_repaired{}, mask_repaired{}, accum_repaired{});
        else
            calibrate(s.mergedBayer, tofloat_bayer{}, mask_bayer{}, accum_bayer{});
        s.mergedBayer = {};
    }
}

PHOTON_NODE(Bayer2Float, (const BayerSettings&, Size));
} // namespace photon::post
#endif // PHOTON_DISCOVER_TUNABLES
