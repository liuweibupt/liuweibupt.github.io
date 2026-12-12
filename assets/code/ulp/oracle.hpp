// GNU MPFR 4.2+. This small oracle handles finite inputs and finite results.
// Classify infinities, NaNs, signed zeros and flushing rules separately.
#pragma once
#include <mpfr.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

template<class T> struct Observation {
    T rounded;                 // Round the real value to the destination format.
    double ulps;               // Absolute error relative to the real value.
};

struct Oracle {
    mpfr_t x, lo, hi, delta;
    explicit Oracle(unsigned bits) { mpfr_inits2(bits, x, lo, hi, delta, (mpfr_ptr)0); }
    ~Oracle() { mpfr_clears(x, lo, hi, delta, (mpfr_ptr)0); }
    Oracle(const Oracle&) = delete;
    Oracle& operator=(const Oracle&) = delete;

    template<class T> static T nearest(mpfr_srcptr y) {
        if constexpr (std::is_same_v<T, float>) return mpfr_get_flt(y, MPFR_RNDN);
        else return mpfr_get_d(y, MPFR_RNDN);
    }

    // Exponent of the smaller spacing at a power of two, with a subnormal floor.
    template<class T> static long unit(mpfr_srcptr y) {
        constexpr long p = std::numeric_limits<T>::digits;
        constexpr long floor = std::numeric_limits<T>::min_exponent - p;
        if (mpfr_zero_p(y)) return floor;
        return std::max(floor, long(mpfr_get_exp(y)) - p - (mpfr_min_prec(y) == 1));
    }

    template<class T> Observation<T> compare(T actual) {
        if (!std::isfinite(actual) || !mpfr_number_p(lo) || !mpfr_number_p(hi))
            throw std::domain_error("special case");
        const T r = nearest<T>(lo);
        if (!std::isfinite(r) || r != nearest<T>(hi) || unit<T>(lo) != unit<T>(hi))
            throw std::runtime_error("ambiguous rounding or spacing, increase precision");
        // Enclose actual - f(x) before scaling. Both endpoints must give
        // the same reported signed binary64 error, even for binary32 tests.
        auto error = [&](mpfr_srcptr y, mpfr_rnd_t mode) {
            mpfr_d_sub(delta, actual, y, mode);
            mpfr_mul_2si(delta, delta, -unit<T>(y), mode);
            return mpfr_get_d(delta, MPFR_RNDN);
        };
        const double lower = error(hi, MPFR_RNDD);
        if (lower != error(lo, MPFR_RNDU))
            throw std::runtime_error("ambiguous error, increase precision");
        return {r, std::abs(lower)};
    }

    using Func = int (*)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);
    void evaluate(Func f, double input) {
        if (mpfr_set_d(x, input, MPFR_RNDN)) throw std::runtime_error("inexact input");
        f(lo, x, MPFR_RNDD);
        f(hi, x, MPFR_RNDU);
    }
};
