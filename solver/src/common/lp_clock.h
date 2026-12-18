#pragma once
#include "ihpr_clock.hpp"
#include "ihpr_work.hpp"
#include "../../include/ihpr/certificate.h"

// Bind only the file driver. Nested calls restore their caller's state.
namespace ihpr_time {
inline thread_local Phases *active = nullptr;
inline thread_local IHPRCertificate *certificate = nullptr;
struct Scope {
    Phases *saved;
    IHPRCertificate *previous;
    explicit Scope(Phases &p,IHPRCertificate *out=nullptr) : saved(active),previous(certificate) {
        active=&p;certificate=out;
    }
    ~Scope() { active = saved;certificate=previous; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
inline void recovered() { if (active) active->recovered(); }
} // namespace ihpr_time
