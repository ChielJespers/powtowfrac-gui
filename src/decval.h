// decval.h — exact scientific-decimal value type for the explorer's view
// state (DEEP_INTEGRATION.md decision #1).
//
// Representation: value = ±digits × 10^exp, where `digits` is an integer
// digit string with no leading or trailing zeros (empty means zero). The
// canonical form makes equality a plain compare and toString() exact: the
// digits are what the render engine's --center/--epsilon parser receives,
// with no Double round-trip anywhere in the deep-zoom path.
//
// Precision policy: every stored value carries at most kMaxSig significant
// digits. Parsing, multiplying and adding truncate (not round) digits beyond
// the cap, so an operation's error is < 1 ulp of the cap — far below the
// float32 delta noise the renderer works in. The zoom factor 1/0.7 does not
// terminate in decimal; rounding there is accepted by design (decision #1).
//
// Header-only, no dependencies beyond the standard library.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

class DecVal {
public:
    // Significant-digit cap for all stored values (see precision policy).
    static constexpr int kMaxSig = 80;

    DecVal() = default; // zero

    bool isZero() const { return digits.empty(); }

    // Parse a decimal string: optional sign, digits, optional fraction and
    // optional e/E exponent ("−0.0805…", "1.25e-6", "7.5E3"). Returns false
    // (and leaves `out` zero) on no digits or trailing garbage, so text
    // fields can tell "still typing 1e-" from a committed value. Exponents
    // beyond ±100000 are clamped; digit strings beyond kMaxSig are
    // truncated.
    static bool tryParse(const std::string& s, DecVal* out) {
        *out = DecVal();
        size_t i = 0;
        const size_t n = s.size();
        while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        bool neg = false;
        if (i < n && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; ++i; }
        std::string dg;
        while (i < n && std::isdigit(static_cast<unsigned char>(s[i])))
            dg += s[i++];
        long fracLen = 0;
        if (i < n && s[i] == '.') {
            ++i;
            while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) {
                dg += s[i++];
                ++fracLen;
            }
        }
        if (dg.empty()) return false;
        long expAdj = 0;
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            size_t j = i + 1;
            bool eneg = false;
            if (j < n && (s[j] == '+' || s[j] == '-')) { eneg = s[j] == '-'; ++j; }
            long e = 0;
            bool any = false;
            while (j < n && std::isdigit(static_cast<unsigned char>(s[j]))) {
                if (e < 1000000) e = e * 10 + (s[j] - '0'); // clamp absurd exponents
                any = true;
                ++j;
            }
            if (any) { // "1e" with no digits: ignore the exponent, keep value
                expAdj = eneg ? -e : e;
                i = j;
            }
        }
        while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i != n) return false; // trailing garbage
        out->neg = neg;
        out->exp = expAdj - fracLen;
        out->digits = dg;
        out->normalize();
        return true;
    }

    static DecVal fromString(const std::string& s) {
        DecVal d;
        tryParse(s, &d);
        return d;
    }

    // Exact-decimal image of a double via "%.17g" (the format the session
    // file and engine args already use). Interaction math (screen mapping,
    // zoom factors) commits through here; view state itself never round-trips
    // through a double again.
    static DecVal fromDouble(double d) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", d);
        return fromString(buf);
    }

    // Plain decimal notation, no exponent — the CLI/session interchange
    // format. Zero prints "0". Value = ±digits × 10^exp; for exp < 0 the
    // point sits after (len(digits) + exp) digits.
    std::string toString() const {
        if (isZero()) return "0";
        std::string out;
        if (neg) out += '-';
        if (exp >= 0) {
            out += digits;
            out.append(static_cast<size_t>(exp), '0');
        } else {
            const long pointPos = static_cast<long>(digits.size()) + exp;
            if (pointPos <= 0) {
                out += "0.";
                out.append(static_cast<size_t>(-pointPos), '0');
                out += digits;
            } else {
                out += digits.substr(0, static_cast<size_t>(pointPos));
                out += '.';
                out += digits.substr(static_cast<size_t>(pointPos));
            }
        }
        return out;
    }

    // Display/picking only: nearest double of the exact value (strtod does
    // the rounding). Never used to feed the engine.
    double toDouble() const {
        if (isZero()) return 0.0;
        const std::string s = toString();
        return std::strtod(s.c_str(), nullptr);
    }

    DecVal negate() const {
        DecVal r = *this;
        if (!r.isZero()) r.neg = !r.neg;
        return r;
    }

    DecVal add(const DecVal& o) const;
    DecVal sub(const DecVal& o) const { return add(o.negate()); }
    DecVal mul(const DecVal& o) const;

    // Total order; -1/0/+1.
    int compare(const DecVal& o) const;
    bool operator==(const DecVal& o) const { return compare(o) == 0; }
    bool operator!=(const DecVal& o) const { return compare(o) != 0; }
    bool operator<(const DecVal& o) const { return compare(o) < 0; }
    bool operator>(const DecVal& o) const { return compare(o) > 0; }
    bool operator<=(const DecVal& o) const { return compare(o) <= 0; }
    bool operator>=(const DecVal& o) const { return compare(o) >= 0; }

private:
    bool neg = false;
    std::string digits; // integer digits, no leading/trailing zeros; "" = zero
    long exp = 0;       // value = ±digits × 10^exp

    // Canonicalize: strip leading/trailing zeros, apply the kMaxSig cap
    // (truncating low-order digits), collapse zero.
    void normalize() {
        if (digits.empty()) { neg = false; exp = 0; return; }
        size_t lead = 0;
        while (lead < digits.size() && digits[lead] == '0') ++lead;
        if (lead > 0) digits.erase(0, lead);
        const size_t last = digits.find_last_not_of('0');
        if (last == std::string::npos) { digits.clear(); neg = false; exp = 0; return; }
        exp += static_cast<long>(digits.size() - 1 - last); // trailing zeros
        digits.erase(last + 1);
        if (static_cast<int>(digits.size()) > kMaxSig) {
            exp += static_cast<long>(digits.size() - kMaxSig); // truncation
            digits.erase(static_cast<size_t>(kMaxSig));
        }
    }

    // Magnitude helpers. Scaling a magnitude from 10^from to 10^to (to <
    // from) multiplies its integer by 10^(from-to): trailing zeros. The
    // scaled integers can still differ in length, so arithmetic and compare
    // left-pad to a common length first (leading zeros don't change an
    // integer's value).
    static std::string scaleTo(const std::string& dg, long from, long to) {
        return from > to ? dg + std::string(static_cast<size_t>(from - to), '0')
                         : dg;
    }
    static std::string leftPad(const std::string& dg, size_t len) {
        return dg.size() < len ? std::string(len - dg.size(), '0') + dg : dg;
    }
    static int cmpMag(const DecVal& a, const DecVal& b) {
        const long e = std::min(a.exp, b.exp);
        const std::string A = scaleTo(a.digits, a.exp, e);
        const std::string B = scaleTo(b.digits, b.exp, e);
        const std::string L = leftPad(A, std::max(A.size(), B.size()));
        const std::string R = leftPad(B, std::max(A.size(), B.size()));
        return L < R ? -1 : (L > R ? 1 : 0);
    }
    // |a| >= |b|, equal length; borrow subtraction.
    static std::string subMag(const std::string& a, const std::string& b) {
        std::string d(a.size(), '0');
        int borrow = 0;
        for (size_t i = a.size(); i-- > 0;) {
            int v = (a[i] - '0') - (b[i] - '0') - borrow;
            if (v < 0) { v += 10; borrow = 1; } else { borrow = 0; }
            d[i] = static_cast<char>('0' + v);
        }
        return d;
    }
};

inline DecVal DecVal::add(const DecVal& o) const {
    if (isZero()) return o;
    if (o.isZero()) return *this;
    const long e = std::min(exp, o.exp);
    // Scale both magnitudes to the common scale 10^e, then equalize lengths.
    std::string A = scaleTo(digits, exp, e);
    std::string B = scaleTo(o.digits, o.exp, e);
    const size_t len = std::max(A.size(), B.size());
    A = leftPad(A, len);
    B = leftPad(B, len);
    DecVal r;
    r.exp = e;
    if (neg == o.neg) {
        r.neg = neg;
        // Integer addition, right to left with carry.
        std::vector<int> sum(len + 1, 0);
        int carry = 0;
        for (size_t i = len; i-- > 0;) {
            const int v = (A[i] - '0') + (B[i] - '0') + carry;
            sum[i + 1] = v % 10;
            carry = v / 10;
        }
        sum[0] = carry;
        r.digits.assign(sum.begin(), sum.end());
        for (auto& c : r.digits) c = static_cast<char>('0' + c);
    } else {
        // Magnitudes differ in sign: subtract, sign of the larger.
        const int c = cmpMag(*this, o);
        if (c == 0) return DecVal();
        const bool aLarger = c > 0;
        r.digits = aLarger ? subMag(A, B) : subMag(B, A);
        r.neg = aLarger ? neg : o.neg;
    }
    r.normalize();
    return r;
}

inline DecVal DecVal::mul(const DecVal& o) const {
    DecVal r;
    if (isZero() || o.isZero()) return r;
    r.neg = neg != o.neg;
    r.exp = exp + o.exp;
    // Schoolbook multiply into a little-endian-ish digit vector.
    std::vector<int> prod(digits.size() + o.digits.size(), 0);
    for (size_t i = 0; i < digits.size(); ++i) {
        const int da = digits[i] - '0';
        for (size_t j = 0; j < o.digits.size(); ++j) {
            prod[i + j + 1] += da * (o.digits[j] - '0');
        }
    }
    int carry = 0;
    for (size_t i = prod.size(); i-- > 0;) {
        const int v = prod[i] + carry;
        prod[i] = v % 10;
        carry = v / 10;
    }
    r.digits.assign(prod.begin(), prod.end());
    for (auto& c : r.digits) c = static_cast<char>('0' + c);
    r.normalize();
    return r;
}

inline int DecVal::compare(const DecVal& o) const {
    const bool az = isZero(), bz = o.isZero();
    if (az && bz) return 0;
    if (az) return o.neg ? 1 : -1;
    if (bz) return neg ? -1 : 1;
    if (neg != o.neg) return neg ? -1 : 1;
    const int mag = cmpMag(*this, o);
    return neg ? -mag : mag;
}