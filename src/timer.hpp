// =============================================================================
// timer.hpp  -  Wall-clock stopwatch + the machine-readable result line.
// -----------------------------------------------------------------------------
// Every program prints exactly one line that starts with "@@RESULT", e.g.
//
//   @@RESULT program=seq N=1000 M=1000 total_ms=41.2 read_ms=30.1 ...
//
// The benchmark script (scripts/run_benchmarks.py) looks for that line and
// stores every key=value pair as a column in the .csv files. Humans can
// ignore it; everything else the programs print is for humans.
// =============================================================================
#ifndef TIMER_HPP
#define TIMER_HPP

#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

// A stopwatch based on std::chrono::steady_clock (monotonic: it never jumps
// backwards when the system clock is adjusted).
class Stopwatch {
public:
    Stopwatch() : start_(Clock::now()) {}

    void restart() { start_ = Clock::now(); }

    // Milliseconds elapsed since construction / last restart().
    double elapsedMs() const
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};

// Collects "key=value" pairs and prints them as ONE @@RESULT line.
class ResultLine {
public:
    void add(const std::string& key, const std::string& value)
    {
        fields_.push_back(std::make_pair(key, value));
    }
    void add(const std::string& key, double value)
    {
        char text[64];
        std::snprintf(text, sizeof(text), "%.4f", value);  // 4 decimals = 0.1 microseconds
        add(key, std::string(text));
    }
    void add(const std::string& key, long long value) { add(key, std::to_string(value)); }
    void add(const std::string& key, int value) { add(key, std::to_string(value)); }

    void print() const
    {
        std::printf("@@RESULT");
        for (const auto& kv : fields_) std::printf(" %s=%s", kv.first.c_str(), kv.second.c_str());
        std::printf("\n");
        std::fflush(stdout);
    }

private:
    std::vector<std::pair<std::string, std::string>> fields_;
};

#endif  // TIMER_HPP
