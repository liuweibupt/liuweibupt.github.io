// g++ -std=c++17 -O2 replay.cpp -lmpfr -lgmp -o replay
#include "oracle.hpp"
#include <cstdio>
#include <cfloat>

int main() {
    const double input = 0x1.c1bc55adc7d41p-1;
    const double reported = 0x1.7dc5344149047p-2;
    std::fprintf(stderr, "MPFR %s, DBL_MANT_DIG=%d LDBL_MANT_DIG=%d\n",
                 mpfr_get_version(), DBL_MANT_DIG, LDBL_MANT_DIG);
    std::puts("bits,case,input,output_hex,nearest_hex,absolute_ulps");
    for (unsigned bits : {128, 256, 512}) {
        Oracle ref(bits);
        auto report = [&](const char* label, const char* arg, double value) {
            auto test = ref.compare(value);
            std::printf("%u,%s,%s,%a,%a,%.17g\n", bits, label, arg, value, test.rounded, test.ulps);
        };
        // In this small interval sin(pi*x) decreases, so reverse the endpoints.
        const char* text = "0.8783900046";
        if (mpfr_set_str(ref.x, text, 10, MPFR_RNDU)) return 1;
        mpfr_sinpi(ref.lo, ref.x, MPFR_RNDD);
        if (mpfr_set_str(ref.x, text, 10, MPFR_RNDD)) return 1;
        mpfr_sinpi(ref.hi, ref.x, MPFR_RNDU);
        report("decimal", text, reported);
        ref.evaluate(mpfr_sinpi, input);
        report("binary64", "0x1.c1bc55adc7d41p-1", reported);
        report("issue_reference", "0x1.c1bc55adc7d41p-1", 0x1.7dc5344149042p-2);

        // Same exactly representable argument. Compare two host shortcuts.
        volatile double large = 0x1.00000000004p+40; // 2^40 + 1/4
        ref.evaluate(mpfr_sinpi, large);
        report("sin_pi_x_double", "0x1.00000000004p+40", std::sin(std::acos(-1.0) * large));
        report("sin_pi_x_long_double", "0x1.00000000004p+40",
               double(std::sin(std::acos(-1.0L) * large)));
        report("rounded_binary64", "0x1.00000000004p+40", Oracle::nearest<double>(ref.lo));
        // Confirm the binary32 ruler and the gradual-underflow floor.
        for (float y : {0.f, 1.f, -1.f, FLT_MIN, FLT_TRUE_MIN, 1.5f}) {
            mpfr_set_flt(ref.lo, y, MPFR_RNDN);
            mpfr_set(ref.hi, ref.lo, MPFR_RNDN);
            for (float dir : {-2.f, 2.f}) {
                const double expected = (std::abs(y)==1 && y*dir>0) ? 2 : 1;
                if (ref.compare(std::nextafter(y, dir)).ulps != expected) return 2;
            }
        }
    }
}
