#include "ImagePipeline/InferencePlaneTriplet.h"
#include "ImagePipeline/InferenceProcess.h"
#include "ImagePipeline/InferenceProtocol.h"
#include "Products/ImageFeatures.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_failures = 0;

void fail(const std::string &test_name, const std::string &message) {
    std::cerr << "[FAIL] " << test_name << ": " << message << '\n';
    ++g_failures;
}

void require(const bool condition, const std::string &test_name,
             const std::string &message) {
    if (!condition) {
        fail(test_name, message);
    }
}

template <typename ExceptionType>
void expectThrows(const std::function<void()> &fn,
                  const std::string &test_name,
                  const std::string &description,
                  const std::string &expected_substring = {}) {
    try {
        fn();
    } catch (const ExceptionType &error) {
        if (!expected_substring.empty() &&
            std::string(error.what()).find(expected_substring) ==
                std::string::npos) {
            fail(test_name, description + ": unexpected error '" +
                                error.what() + "' (wanted substring '" +
                                expected_substring + "')");
        }
        return;
    } catch (const std::exception &error) {
        fail(test_name, description + ": unexpected exception type: " +
                            error.what());
        return;
    }
    fail(test_name, description + ": expected exception was not thrown");
}

class TempDir {
  public:
    TempDir() {
        std::string pattern = (fs::temp_directory_path() / "sfs_test_XXXXXX").string();
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        char *created = ::mkdtemp(buf.data());
        if (created == nullptr) {
            throw std::runtime_error("mkdtemp failed");
        }
        path_ = created;
    }

    ~TempDir() noexcept {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;

    const fs::path &path() const noexcept { return path_; }

  private:
    fs::path path_;
};

void writeBinary(const fs::path &path, const std::vector<char> &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
}

void writeText(const fs::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::trunc);
    out << text;
    out.close();
}

void appendU32(std::vector<char> &out, const uint32_t value) {
    out.push_back(static_cast<char>(value & 0xffU));
    out.push_back(static_cast<char>((value >> 8U) & 0xffU));
    out.push_back(static_cast<char>((value >> 16U) & 0xffU));
    out.push_back(static_cast<char>((value >> 24U) & 0xffU));
}

void appendU64(std::vector<char> &out, const uint64_t value) {
    for (std::size_t i = 0; i < 8U; ++i) {
        out.push_back(static_cast<char>((value >> (8U * i)) & uint64_t{0xffU}));
    }
}

void appendFloat(std::vector<char> &out, const float value) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    appendU32(out, bits);
}

std::vector<char> makeIaok(const uint32_t version, const uint32_t count,
                           const uint32_t reserved,
                           const uint64_t payload_bytes,
                           const std::vector<float> &values,
                           const char magic[4] = "IAOK") {
    std::vector<char> bytes;
    bytes.insert(bytes.end(), magic, magic + 4);
    appendU32(bytes, version);
    appendU32(bytes, count);
    appendU32(bytes, reserved);
    appendU64(bytes, payload_bytes);
    for (const float value : values) {
        appendFloat(bytes, value);
    }
    return bytes;
}

image::ImageFeatures makePlane(const geo::View_t view, const uint32_t width,
                               const uint32_t height,
                               const uint32_t feature_dim = 2U,
                               const int32_t row = 0, const int32_t col = 0,
                               const float adc = 2.5f,
                               const float slice = 1.f) {
    image::ImageFeatures plane;
    plane.view = static_cast<int>(view);
    plane.width = width;
    plane.height = height;
    plane.hit_count = 1U;
    plane.origin_x = 0.f;
    plane.origin_y = 0.f;
    plane.pixel_w = 1.f;
    plane.pixel_h = 1.f;
    plane.vertex_row = row;
    plane.vertex_col = col;
    plane.feature_dim = feature_dim;
    plane.coords = {row, col};
    if (feature_dim == 2U) {
        plane.features = {adc, slice};
    } else {
        plane.features = {adc, slice, 0.f};
    }
    return plane;
}

image::ImageFeatures makeEmptyPlane(const geo::View_t view,
                                    const uint32_t width = 4U,
                                    const uint32_t height = 4U) {
    image::ImageFeatures plane;
    plane.view = static_cast<int>(view);
    plane.width = width;
    plane.height = height;
    plane.origin_x = 0.f;
    plane.origin_y = 0.f;
    plane.pixel_w = 0.5f;
    plane.pixel_h = 0.5f;
    plane.vertex_row = -1;
    plane.vertex_col = -1;
    plane.feature_dim = image::kImageFeatureDimension;
    return plane;
}

void testImageFeaturesValidation() {
    const std::string t = "ImageFeaturesValidation";

    require(static_cast<bool>(image::validateImageFeatures(
                makePlane(geo::kU, 4U, 4U, 2U, 1, 2, 3.0f, 1.f))),
            t, "valid 2-feature plane should pass");
    require(static_cast<bool>(image::validateImageFeatures(
                makePlane(geo::kV, 4U, 4U, 3U, 0, 0, 1.0f, 0.f))),
            t, "valid 3-feature plane should pass");
    require(static_cast<bool>(image::validateImageFeatures(makeEmptyPlane(geo::kW))),
            t, "empty plane with (-1, -1) vertex should pass");

    {
        auto p = makePlane(geo::kUnknown, 4U, 4U);
        require(!image::validateImageFeatures(p), t, "kUnknown view must fail");
    }
    {
        auto p = makePlane(geo::kU, 0U, 4U);
        require(!image::validateImageFeatures(p), t, "zero width must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.pixel_w = 0.f;
        require(!image::validateImageFeatures(p), t, "non-positive pixel_w must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.origin_x = std::numeric_limits<float>::infinity();
        require(!image::validateImageFeatures(p), t, "non-finite origin_x must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U, 4U);
        require(!image::validateImageFeatures(p), t, "feature_dim=4 must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.coords.push_back(1);
        require(!image::validateImageFeatures(p), t, "odd coords length must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.vertex_row = 4;
        p.vertex_col = 0;
        require(!image::validateImageFeatures(p), t, "out-of-bounds vertex must fail");
    }
    {
        auto p = makePlane(geo::kU, 1U, 1U);
        p.coords = {0, 0, 0, 0};
        p.features = {1.f, 0.f, 1.f, 0.f};
        require(!image::validateImageFeatures(p), t, "nnz exceeding capacity must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.features.pop_back();
        require(!image::validateImageFeatures(p), t, "misaligned features must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.semantic = {1U, 2U};
        require(!image::validateImageFeatures(p), t, "misaligned semantic labels must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.coords = {0, 4};
        require(!image::validateImageFeatures(p), t, "out-of-bounds coord must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U);
        p.features[0] = std::numeric_limits<float>::quiet_NaN();
        require(!image::validateImageFeatures(p), t, "NaN feature must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U, 2U, 0, 0, 0.f, 1.f);
        require(!image::validateImageFeatures(p), t, "zero ADC must fail");
    }
    {
        auto p = makePlane(geo::kU, 4U, 4U, 2U, 0, 0, 2.f, 0.5f);
        require(!image::validateImageFeatures(p), t, "non-binary nu-slice must fail");
    }
}

void testPlaneTriplet() {
    const std::string t = "ValidatedPlaneTriplet";

    {
        std::vector<image::ImageFeatures> planes{
            makePlane(geo::kW, 4U, 4U, 2U, 2, 3, 4.5f, 1.f),
            makePlane(geo::kU, 4U, 4U, 2U, 0, 1, 2.5f, 1.f),
            makePlane(geo::kV, 4U, 4U, 2U, 1, 2, 3.5f, 0.f),
        };
        image::ValidatedPlaneTriplet triplet(planes);
        require(triplet.u().view == static_cast<int>(geo::kU), t, "plane 0 must be U");
        require(triplet.v().view == static_cast<int>(geo::kV), t, "plane 1 must be V");
        require(triplet.w().view == static_cast<int>(geo::kW), t, "plane 2 must be W");
        require(triplet[2].view == static_cast<int>(geo::kW), t, "operator[] must return W");
        require(!triplet.empty(), t, "populated triplet must not be empty");
        expectThrows<std::out_of_range>([&]() { (void)triplet[3]; }, t,
                                        "operator[] index 3");
    }
    {
        std::vector<image::ImageFeatures> empties{
            makeEmptyPlane(geo::kU),
            makeEmptyPlane(geo::kV),
            makeEmptyPlane(geo::kW),
        };
        image::ValidatedPlaneTriplet triplet(empties);
        require(triplet.empty(), t, "all-empty triplet must report empty()");
    }
    {
        std::vector<image::ImageFeatures> dup{
            makePlane(geo::kU, 4U, 4U),
            makePlane(geo::kU, 4U, 4U),
            makePlane(geo::kW, 4U, 4U),
        };
        expectThrows<std::invalid_argument>(
            [&]() { image::ValidatedPlaneTriplet triplet(dup); }, t,
            "duplicate plane view", "duplicate");
    }
    {
        std::vector<image::ImageFeatures> missing{
            makePlane(geo::kU, 4U, 4U),
            makePlane(geo::kV, 4U, 4U),
        };
        expectThrows<std::invalid_argument>(
            [&]() { image::ValidatedPlaneTriplet triplet(missing); }, t,
            "missing W plane", "exactly one U, V, and W");
    }
    {
        std::vector<image::ImageFeatures> mismatch_dim{
            makePlane(geo::kU, 4U, 4U),
            makePlane(geo::kV, 8U, 4U),
            makePlane(geo::kW, 4U, 4U),
        };
        expectThrows<std::invalid_argument>(
            [&]() { image::ValidatedPlaneTriplet triplet(mismatch_dim); }, t,
            "mismatched width", "dimensions must match");
    }
    {
        std::vector<image::ImageFeatures> mismatch_feat{
            makePlane(geo::kU, 4U, 4U, 2U),
            makePlane(geo::kV, 4U, 4U, 3U),
            makePlane(geo::kW, 4U, 4U, 2U),
        };
        expectThrows<std::invalid_argument>(
            [&]() { image::ValidatedPlaneTriplet triplet(mismatch_feat); }, t,
            "mismatched feature_dim", "feature dimensions must match");
    }
}

void testInferenceProtocol() {
    const std::string t = "InferenceProtocol";
    TempDir tmp;

    // Valid IAOK v1 payload (including empty logits).
    {
        const fs::path ok = tmp.path() / "ok.iaok";
        writeBinary(ok, makeIaok(1U, 2U, 0U, 8U, {-0.5f, 1.25f}));
        const auto scores = image::InferenceProtocol::readResult(ok.string());
        require(scores.size() == 2U &&
                    std::fabs(scores[0] - (-0.5f)) < 1e-6f &&
                    std::fabs(scores[1] - 1.25f) < 1e-6f,
                t, "valid IAOK v1 read mismatch");

        const fs::path empty = tmp.path() / "empty.iaok";
        writeBinary(empty, makeIaok(1U, 0U, 0U, 0U, {}));
        require(image::InferenceProtocol::readResult(empty.string()).empty(),
                t, "empty IAOK v1 should yield empty vector");
    }

    // Reject malformed IAOK payloads.
    {
        const fs::path bad_magic = tmp.path() / "bad_magic.iaok";
        writeBinary(bad_magic, makeIaok(1U, 0U, 0U, 0U, {}, "NOPE"));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(bad_magic.string()); },
            t, "bad magic", "bad result magic");

        const fs::path bad_ver = tmp.path() / "bad_ver.iaok";
        writeBinary(bad_ver, makeIaok(9U, 0U, 0U, 0U, {}));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(bad_ver.string()); },
            t, "unsupported version", "unsupported IAOK version");

        const fs::path bad_reserved = tmp.path() / "bad_reserved.iaok";
        writeBinary(bad_reserved, makeIaok(1U, 0U, 1U, 0U, {}));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(bad_reserved.string()); },
            t, "non-zero reserved field", "reserved");

        const fs::path over_cap = tmp.path() / "over_cap.iaok";
        writeBinary(over_cap, makeIaok(1U, 2U, 0U, 8U, {0.f, 1.f}));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(over_cap.string(), 1U); },
            t, "max_logits cap", "cap");

        const fs::path bad_len = tmp.path() / "bad_len.iaok";
        writeBinary(bad_len, makeIaok(1U, 1U, 0U, 8U, {0.f}));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(bad_len.string()); },
            t, "mismatched payload byte count", "does not match");

        const fs::path nan_val = tmp.path() / "nan.iaok";
        writeBinary(nan_val, makeIaok(1U, 1U, 0U, 4U,
                                      {std::numeric_limits<float>::quiet_NaN()}));
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(nan_val.string()); },
            t, "non-finite logit", "non-finite");

        const fs::path trailing = tmp.path() / "trailing.iaok";
        auto bytes = makeIaok(1U, 1U, 0U, 4U, {1.f});
        bytes.push_back('\x7f');
        writeBinary(trailing, bytes);
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readResult(trailing.string()); },
            t, "trailing byte", "trailing");
    }

    // Metrics parsing.
    {
        const fs::path valid_metrics = tmp.path() / "valid.meta";
        writeText(valid_metrics,
                  "t_total_ms=12.5\r\n"
                  "t_setup_ms=2.0\n"
                  "t_infer_ms=8.25\n"
                  "t_post_ms=2.25\n"
                  "max_rss_mb=256.0\n"
                  "seed=12345\n"
                  "thr=0.0\n");
        const auto m = image::InferenceProtocol::readMetrics(valid_metrics.string());
        require(std::fabs(m.total_ms - 12.5) < 1e-9 &&
                    std::fabs(m.setup_ms - 2.0) < 1e-9 &&
                    std::fabs(m.infer_ms - 8.25) < 1e-9 &&
                    std::fabs(m.post_ms - 2.25) < 1e-9 &&
                    std::fabs(m.max_rss_mb - 256.0) < 1e-9,
                t, "valid metrics values mismatch");

        const fs::path missing = tmp.path() / "missing.meta";
        writeText(missing, "t_total_ms=1\nt_setup_ms=1\nt_infer_ms=1\nt_post_ms=1\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(missing.string()); },
            t, "missing required key", "missing required");

        const fs::path unknown = tmp.path() / "unknown.meta";
        writeText(unknown, "extra=1\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(unknown.string()); },
            t, "unknown key", "unknown metrics key");

        const fs::path duplicate = tmp.path() / "dup.meta";
        writeText(duplicate, "t_total_ms=1\nt_total_ms=2\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(duplicate.string()); },
            t, "duplicate key", "duplicate metrics key");

        const fs::path negative = tmp.path() / "neg.meta";
        writeText(negative,
                  "t_total_ms=-1\nt_setup_ms=0\nt_infer_ms=0\nt_post_ms=0\nmax_rss_mb=0\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(negative.string()); },
            t, "negative metric", "non-negative");

        const fs::path nonfinite = tmp.path() / "inf.meta";
        writeText(nonfinite,
                  "t_total_ms=inf\nt_setup_ms=0\nt_infer_ms=0\nt_post_ms=0\nmax_rss_mb=0\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(nonfinite.string()); },
            t, "non-finite metric", "invalid numeric");

        const fs::path malformed = tmp.path() / "bad.meta";
        writeText(malformed, "not_a_pair\n");
        expectThrows<std::runtime_error>(
            [&]() { (void)image::InferenceProtocol::readMetrics(malformed.string()); },
            t, "malformed metrics line", "malformed");
    }
}

void testInferenceArtefactsAndProcess() {
    const std::string t = "InferenceProcess";
    TempDir tmp;

    std::string retained_req;
    {
        image::InferenceArtefacts artefacts(tmp.path().string());
        retained_req = artefacts.requestPath();
        const std::string desc = artefacts.describe();
        require(desc.find(artefacts.requestPath()) != std::string::npos &&
                    desc.find(artefacts.resultPath()) != std::string::npos &&
                    desc.find(artefacts.metricsPath()) != std::string::npos,
                t, "describe() missing artefact paths");
        require(fs::exists(retained_req), t, "request artefact should exist");
    }
    require(fs::exists(retained_req), t, "artefacts must be retained without cleanup flag");

    std::string cleaned_req;
    {
        image::InferenceArtefacts artefacts(tmp.path().string());
        cleaned_req = artefacts.requestPath();
        artefacts.cleanupOnDestruction();

        image::InferenceProcessConfig cfg;
        cfg.context = "event 1/1/1";
        cfg.arch = "binary:device=cpu,in_ch=2";
        cfg.weights_file = (tmp.path() / "model.pt").string();
        cfg.inference_wrapper = (tmp.path() / "runtime/scripts/inference_wrapper.sh").string();
        cfg.runtime_base_dir = (tmp.path() / "runtime").string();
        cfg.container_image = "/cvmfs/example/image.sif";
        cfg.timeout = std::chrono::milliseconds{1000};
        cfg.diagnostic_bytes = 64U;
        cfg.width = 512U;
        cfg.height = 512U;

        const std::string cmd = image::InferenceProcess::commandForLog(cfg, artefacts);
        require(cmd.find("apptainer exec --cleanenv --bind ") != std::string::npos &&
                    cmd.find("--in " + artefacts.requestPath()) != std::string::npos &&
                    cmd.find("--out " + artefacts.resultPath()) != std::string::npos &&
                    cmd.find("--metrics " + artefacts.metricsPath()) != std::string::npos &&
                    cmd.find("--W 512 --H 512") != std::string::npos &&
                    cmd.find("--arch binary:device=cpu,in_ch=2") != std::string::npos,
                t, "commandForLog missing expected flags: " + cmd);

        auto bad_cfg = cfg;
        bad_cfg.container_image.clear();
        expectThrows<std::invalid_argument>(
            [&]() { (void)image::InferenceProcess::commandForLog(bad_cfg, artefacts); },
            t, "empty container_image", "container image");

        bad_cfg = cfg;
        bad_cfg.width = 0U;
        expectThrows<std::invalid_argument>(
            [&]() { (void)image::InferenceProcess::commandForLog(bad_cfg, artefacts); },
            t, "zero width", "dimensions");

        bad_cfg = cfg;
        bad_cfg.timeout = std::chrono::milliseconds{-1};
        expectThrows<std::invalid_argument>(
            [&]() { (void)image::InferenceProcess::commandForLog(bad_cfg, artefacts); },
            t, "negative timeout", "timeout");

        writeText(artefacts.stdoutPath(), "hello stdout");
        writeText(artefacts.stderrPath(), "hello stderr");
        const std::string diag = image::InferenceProcess::diagnostics(artefacts, 64U);
        require(diag.find("hello stdout") != std::string::npos &&
                    diag.find("hello stderr") != std::string::npos,
                t, "diagnostics missing captured logs");
    }
    require(!fs::exists(cleaned_req), t, "cleanupOnDestruction must remove request file");
}

int runRoundtripCli(const std::string &mode, const std::string &path) {
    if (mode == "--write-request") {
        // Intentionally out of order to verify canonical U/V/W sorting.
        std::vector<image::ImageFeatures> planes{
            makePlane(geo::kW, 4U, 4U, 2U, 2, 3, 4.5f, 1.f),
            makePlane(geo::kU, 4U, 4U, 2U, 0, 1, 2.5f, 1.f),
            makePlane(geo::kV, 4U, 4U, 2U, 1, 2, 3.5f, 0.f),
        };
        image::ValidatedPlaneTriplet triplet(planes);
        image::InferenceProtocol::writeRequest(path, triplet);
        return 0;
    }
    if (mode == "--read-result") {
        const auto scores = image::InferenceProtocol::readResult(path);
        if (scores.size() != 2U ||
            std::fabs(scores[0] - (-0.25f)) > 1e-6f ||
            std::fabs(scores[1] - 1.75f) > 1e-6f) {
            std::cerr << "Unexpected IAOK v1 payload\n";
            return 1;
        }
        return 0;
    }
    std::cerr << "Unknown mode: " << mode << '\n';
    return 2;
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 3) {
        return runRoundtripCli(argv[1], argv[2]);
    }
    if (argc != 1) {
        std::cerr << "Usage: " << argv[0]
                  << " [--write-request <path> | --read-result <path>]\n";
        return 2;
    }

    testImageFeaturesValidation();
    testPlaneTriplet();
    testInferenceProtocol();
    testInferenceArtefactsAndProcess();

    if (g_failures != 0) {
        std::cerr << g_failures << " C++ check(s) failed\n";
        return 1;
    }
    std::cout << "All standalone C++17 tests passed\n";
    return 0;
}
