#include "vs/system.hpp"

#include <cstdio>
#include <ctime>
#include <fstream>
#include <thread>

#include <sys/resource.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

#ifndef VS_GIT_COMMIT
#define VS_GIT_COMMIT "unknown"
#endif

namespace vs {
namespace {

#if defined(__APPLE__)
std::string sysctl_string(const char* name) {
    std::size_t size = 0;
    if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) return {};
    std::string s(size, '\0');
    if (sysctlbyname(name, s.data(), &size, nullptr, 0) != 0) return {};
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

template <typename T>
T sysctl_value(const char* name) {
    T value{};
    std::size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) return T{};
    return value;
}
#endif

}  // namespace

SystemInfo system_info() {
    SystemInfo info;
    info.logical_cpus = std::thread::hardware_concurrency();
    info.git_commit = VS_GIT_COMMIT;
#if defined(__APPLE__)
    info.cpu = sysctl_string("machdep.cpu.brand_string");
    info.performance_cores = sysctl_value<std::int32_t>("hw.perflevel0.physicalcpu");
    info.efficiency_cores = sysctl_value<std::int32_t>("hw.perflevel1.physicalcpu");
    info.memory_bytes = sysctl_value<std::uint64_t>("hw.memsize");
    info.os = "macOS " + sysctl_string("kern.osproductversion");
#else
    std::ifstream cpuinfo("/proc/cpuinfo");
    for (std::string line; std::getline(cpuinfo, line);) {
        if (line.rfind("model name", 0) == 0) {
            info.cpu = line.substr(line.find(':') + 2);
            break;
        }
    }
    info.os = "linux";
#endif
    if (info.cpu.empty()) info.cpu = "unknown";
    return info;
}

std::size_t peak_rss_bytes() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
    return static_cast<std::size_t>(usage.ru_maxrss);  // bytes on macOS
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024;  // KiB on Linux
#endif
}

std::size_t current_rss_bytes() {
#if defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return 0;
    return info.resident_size;
#else
    std::ifstream statm("/proc/self/statm");
    std::size_t pages = 0, resident = 0;
    if (!(statm >> pages >> resident)) return 0;
    return resident * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
}

std::string format_bytes(double bytes) {
    const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int u = 0;
    while (bytes >= 1024.0 && u < 4) {
        bytes /= 1024.0;
        ++u;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), u == 0 ? "%.0f %s" : "%.1f %s", bytes, units[u]);
    return buf;
}

std::string timestamp_now() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &local);
    return buf;
}

}  // namespace vs
