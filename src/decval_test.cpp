// decval_test.cpp — standalone checks for DecVal (make test).
#include "decval.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

static int g_failures = 0;

static void check(bool ok, const char* what, const std::string& detail = "") {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s %s\n", what, detail.c_str());
        ++g_failures;
    }
}

static void checkStr(const DecVal& v, const char* want, const char* what) {
    const std::string got = v.toString();
    check(got == want, what, "got '" + got + "' want '" + want + "'");
}

static DecVal D(const char* s) { return DecVal::fromString(s); }

int main() {
    DecVal d;
    // ---- parse / toString round-trips ------------------------------------
    checkStr(D("0.0805335270615"), "0.0805335270615", "plain");
    checkStr(D("-0.0805335270615"), "-0.0805335270615", "negative");
    checkStr(D("1.25e-6"), "0.00000125", "exponent form");
    checkStr(D("7.5E3"), "7500", "upper-case exponent");
    checkStr(D("007.500"), "7.5", "leading/trailing zeros");
    checkStr(D("-0"), "0", "negative zero collapses");
    checkStr(D("0.000"), "0", "zero");
    checkStr(D(" 1e-14 "), "0.00000000000001", "whitespace + tiny");
    // "1e" leaves a dangling exponent: rejected as trailing garbage (a text
    // field must not commit while the user is mid-type), so it parses as 0.
    check(!DecVal::tryParse("1e", &d), "dangling exponent rejected");
    checkStr(D("1e"), "0", "dangling exponent -> zero");
    checkStr(D("1e+03"), "1000", "explicit plus exponent");

    // tryParse rejection
    check(!DecVal::tryParse("1e-", &d), "trailing garbage rejected");
    check(!DecVal::tryParse("abc", &d), "no digits rejected");
    check(!DecVal::tryParse("", &d), "empty rejected");
    check(DecVal::tryParse("-3.5x", &d) == false, "mid-string garbage rejected");

    // ---- toDouble ---------------------------------------------------------
    check(D("1.25107482035e-06").toDouble() == 1.25107482035e-06, "toDouble eps");
    check(D("-0.0805335270615").toDouble() == -0.0805335270615, "toDouble center");
    check(D("0").toDouble() == 0.0, "toDouble zero");
    const double x = 4.26876074501e-7;
    check(DecVal::fromDouble(x).toDouble() == x, "fromDouble/toDouble round-trip");

    // ---- add ----------------------------------------------------------------
    checkStr(D("0.1").add(D("0.2")), "0.3", "0.1+0.2 exact in decimal");
    {
        std::string want = "1.";
        want += std::string(29, '0');
        want += '1';
        checkStr(D("1").add(D("1e-30")), want.c_str(), "1 + 1e-30 alignment");
    }
    checkStr(D("1.5").add(D("-1.5")), "0", "cancellation to zero");
    checkStr(D("-1.5").add(D("0.25")), "-1.25", "mixed signs");
    checkStr(D("0.25").add(D("-1.5")), "-1.25", "mixed signs, reversed");
    checkStr(D("-0.0805335270615").add(D("0.000000426876074501")),
             "-0.080533100185425499", "center-scale addition");

    // ---- mul ----------------------------------------------------------------
    checkStr(D("0.7").mul(D("0.7")), "0.49", "0.7^2");
    checkStr(D("0.1").mul(D("0.1")), "0.01", "0.1^2");
    checkStr(D("1.25e-6").mul(D("0.7")), "0.000000875", "eps scaling");
    checkStr(D("-2").mul(D("3.5")), "-7", "sign handling");
    checkStr(D("0").mul(D("123")), "0", "zero product");
    // kMaxSig cap: 100-digit input truncates to its 80 most significant
    // digits (low-order digits dropped, exponent adjusted).
    {
        std::string hundred = "1";
        for (int i = 0; i < 99; ++i) hundred += std::to_string(i % 10);
        const DecVal big = D(hundred.c_str());
        const DecVal trunc = D((hundred.substr(0, 80) + std::string(20, '0')).c_str());
        check(big == trunc, "cap: 100 digits truncate to 80 + exponent shift",
              big.toString());
        check(big.mul(D("1")) == big, "cap: mul by one is identity");
    }

    // ---- compare --------------------------------------------------------------
    check(D("1e-14") == D("0.00000000000001"), "compare equal forms");
    check(D("1e-14") < D("1e-13"), "compare tiny order");
    check(D("-1e-14") < D("1e-30"), "compare sign dominates");
    check(D("0") == D("-0.000"), "compare zero forms");
    check(D("2") > D("1.9999999"), "compare magnitude");

    // ---- deep-zoom simulation: 200 zoom-ins of x0.7 ---------------------------
    {
        DecVal eps = D("1.25107482035e-06");
        const DecVal f = DecVal::fromString("0.7");
        for (int i = 0; i < 200; ++i) eps = eps.mul(f);
        const double want = 1.25107482035e-06 * std::pow(0.7, 200);
        const double got = eps.toDouble();
        const double rel = std::fabs(got - want) / want;
        check(rel < 1e-9, "zoom sim eps magnitude",
              "got " + std::to_string(got) + " want ~" + std::to_string(want));
        check(eps > D("1e-38"), "zoom sim stays above the fpx floor");
        // Center drift: repeatedly zoom onto the center itself.
        DecVal re = D("-0.0805335270615");
        const DecVal cx = D("-0.0805335270615");
        for (int i = 0; i < 200; ++i)
            re = cx.add(re.sub(cx).mul(f));
        check(re == D("-0.0805335270615"), "zoom sim center fixed point exact",
              re.toString());
    }

    // ---- zoom-out factor 1/0.7 round-trip ------------------------------------
    {
        const DecVal f = DecVal::fromDouble(1.0 / 0.7);
        DecVal eps = D("1.25107482035e-06");
        for (int i = 0; i < 200; ++i) eps = eps.mul(f);
        const double want = 1.25107482035e-06 * std::pow(1.0 / 0.7, 200);
        const double rel = std::fabs(eps.toDouble() - want) / want;
        check(rel < 1e-9, "zoom-out sim eps magnitude",
              "rel " + std::to_string(rel));
    }

    if (g_failures == 0) {
        std::printf("decval_test: all checks passed\n");
        return 0;
    }
    std::printf("decval_test: %d failure(s)\n", g_failures);
    return 1;
}