#include "vs/parallel.hpp"

#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

namespace vs {

namespace detail {
unsigned capture_qos() {
#if defined(__APPLE__)
    qos_class_t cls = QOS_CLASS_UNSPECIFIED;
    int relative = 0;
    if (pthread_get_qos_class_np(pthread_self(), &cls, &relative) != 0) return 0;
    return static_cast<unsigned>(cls);
#else
    return 0;
#endif
}

void apply_qos(unsigned qos) {
#if defined(__APPLE__)
    if (qos != 0 && qos != static_cast<unsigned>(QOS_CLASS_UNSPECIFIED))
        pthread_set_qos_class_self_np(static_cast<qos_class_t>(qos), 0);
#else
    (void)qos;
#endif
}
}  // namespace detail

void set_thread_qos(std::string_view qos) {
    if (qos != "default" && qos != "interactive" && qos != "initiated" && qos != "utility" && qos != "background") {
        throw std::invalid_argument("unknown qos '" + std::string(qos) +
                                    "' (expected default, interactive, initiated, utility, background)");
    }
#if defined(__APPLE__)
    qos_class_t cls = QOS_CLASS_DEFAULT;
    if (qos == "interactive") cls = QOS_CLASS_USER_INTERACTIVE;
    else if (qos == "initiated") cls = QOS_CLASS_USER_INITIATED;
    else if (qos == "utility") cls = QOS_CLASS_UTILITY;
    else if (qos == "background") cls = QOS_CLASS_BACKGROUND;
    if (pthread_set_qos_class_self_np(cls, 0) != 0) throw std::runtime_error("pthread_set_qos_class_self_np failed");
#endif
}

}  // namespace vs
