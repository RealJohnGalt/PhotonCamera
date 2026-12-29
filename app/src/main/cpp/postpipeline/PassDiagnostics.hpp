#pragma once
#include <chrono>
#include <cstdint>
#include <string>

namespace photon::post {
// Diagnostic pass counters (dispatch count, cache hits/misses, host time
// spent recording dispatches). Implemented in PostPass.cpp.
struct PassDiagnostics {
    uint64_t dispatches = 0, hits = 0, misses = 0;
    double recordMs = 0;
};
PassDiagnostics passDiagnostics();
std::string passDiagnosticsDelta(const PassDiagnostics& before);
void notePassDispatch();
void notePassHit();
void notePassMiss();
void notePassRecorded(std::chrono::steady_clock::time_point t0);
} // namespace photon::post
