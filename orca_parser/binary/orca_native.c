/* ORCA archive validation. Real IEEE binary64 little-endian, raw byte offsets.
 * No fast-math: validation must detect NaNs, infinities and finite overflow.
 * No mutable shared state. ctypes.CDLL releases the GIL during each scan. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>
#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error binary64 required
#endif
#ifdef __FAST_MATH__
#error Build without fast-math
#endif
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
API int orca_abi(void) { return sizeof(double)==8 ? 3301 : 0; }

static int scalar_finite(const unsigned char *p, size_t n) {
    const uint64_t exp=UINT64_C(0x7ff0000000000000);
    uint64_t invalid=0;
    for (size_t i=0; i<n; ++i) {
        uint64_t bits;
        memcpy(&bits, p + i*8, 8);
        invalid |= ((bits & exp) == exp);
    }
    return !invalid;
}

static inline double get(const unsigned char *a, size_t k) {
    double x;
    memcpy(&x,a+8*k,8);
    return x;
}

static int scalar_symmetric(const unsigned char *a, size_t n, double tolerance, int strict) {
    /* Visit lower triangle in tiles and compare diagonal with itself too. */
    const size_t step=32;
    for (size_t col=0;col<n;col+=step) {
        size_t end=(col+step<n ? col+step : n);
        for (size_t i=col;i<n;++i) {
            size_t stop=i+1<end ? i+1:end;
            for (size_t j=col;j<stop;++j) {
                double d=get(a,i*n+j)-get(a,j*n+i);
                if (!(strict ? (d > -tolerance && d < tolerance)
                             : (d >= -tolerance && d <= tolerance))) return 0;
            }
        }
    }
    return 1;
}

/* Never dispatch vector instructions on CPUs or OSes without AVX2 state.
 * No writable dispatch flags, CPU tests are cheap relative to a large scan. */
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(ORCA_NO_AVX2)
#define ORCA_AVX2
#include <immintrin.h>
#ifdef _WIN32
/* Zig/MinGW may not provide __cpu_model. Test CPU and OS support directly. */
#include <cpuid.h>
static int has_avx2(void) {
    unsigned a,b,c,d;
    if (!__get_cpuid(1,&a,&b,&c,&d) || (c&0x18000000u)!=0x18000000u) return 0;
    __asm__ volatile ("xgetbv" : "=a"(a),"=d"(d) : "c"(0));
    if ((a&6u)!=6u) return 0;
    return __get_cpuid_count(7,0,&a,&b,&c,&d) && (b&0x20u);
}
#else
#define has_avx2() __builtin_cpu_supports("avx2")
#endif
#define AVX __attribute__((target("avx2")))

static AVX int finite4(const unsigned char *p,size_t n) {
    const __m256i exp=_mm256_set1_epi64x(INT64_C(0x7ff0000000000000));
    size_t i=0;
    __m256i seen=_mm256_setzero_si256();
    for (;i+4<=n;i+=4) {
        __m256i v;
        memcpy(&v,p+8*i,32);
        seen=_mm256_or_si256(seen,_mm256_cmpeq_epi64(_mm256_and_si256(v,exp),exp));
    }
    if (!_mm256_testz_si256(seen,seen)) return 0;
    return scalar_finite(p+8*i,n-i);
}

static AVX inline __m256d load4(const unsigned char *p, size_t index) {
    __m256d v;
    memcpy(&v,p+8*index,32);
    return v;
}

static AVX int symmetric4(const unsigned char *a,size_t n,double tolerance,int strict) {
    /* For each block of four columns, transpose the corresponding four
     * rows, then compare four contiguous rows against them. The diagonal
     * tile includes the diagonal entries, so even infinities there fail. */
    const __m256d limit=_mm256_set1_pd(tolerance);
    const __m256d sign=_mm256_set1_pd(-0.0);
    const size_t end=n-n%4;
    /* Strip-mine 32 columns at a time, avoiding the large strides of
     * the transpose across power-of-two-sized matrices. */
    for (size_t col=0;col<end;col+=32) {
        const size_t hi=col+32<end?col+32:end;
        for (size_t i=col;i<end;i+=4) {
            for (size_t j=col;j<=i && j<hi;j+=4) {
                __m256d r0=load4(a, j*n+i);
                __m256d r1=load4(a,(j+1)*n+i);
                __m256d r2=load4(a,(j+2)*n+i);
                __m256d r3=load4(a,(j+3)*n+i);
                __m256d a0=_mm256_unpacklo_pd(r0,r1),a1=_mm256_unpackhi_pd(r0,r1);
                __m256d b0=_mm256_unpacklo_pd(r2,r3),b1=_mm256_unpackhi_pd(r2,r3);
                __m256d d0=_mm256_sub_pd(load4(a,i*n+j),_mm256_permute2f128_pd(a0,b0,0x20));
                __m256d d1=_mm256_sub_pd(load4(a,(i+1)*n+j),_mm256_permute2f128_pd(a1,b1,0x20));
                __m256d d2=_mm256_sub_pd(load4(a,(i+2)*n+j),_mm256_permute2f128_pd(a0,b0,0x31));
                __m256d d3=_mm256_sub_pd(load4(a,(i+3)*n+j),_mm256_permute2f128_pd(a1,b1,0x31));
                /* An ordered comparison on every lane is essential. A horizontal
                 * floating-point maximum can silently discard a NaN. */
#define OK(x) (strict ? _mm256_cmp_pd(_mm256_andnot_pd(sign,x),limit,_CMP_LT_OQ) : \
                            _mm256_cmp_pd(_mm256_andnot_pd(sign,x),limit,_CMP_LE_OQ))
                __m256d valid=_mm256_and_pd(_mm256_and_pd(OK(d0),OK(d1)),_mm256_and_pd(OK(d2),OK(d3)));
#undef OK
                if (_mm256_movemask_pd(valid)!=15) return 0;
            }
        }
    }
    /* Up to three final rows cover the rest of the lower triangle. */
    for (size_t i=end;i<n;++i) {
        for (size_t j=0;j<=i;++j) {
            double d=get(a,i*n+j)-get(a,j*n+i);
            if (!(strict ? (d > -tolerance && d < tolerance)
                         : (d >= -tolerance && d <= tolerance))) return 0;
        }
    }
    return 1;
}
#endif

API int orca_finite(const unsigned char *p,size_t n) {
#ifdef ORCA_AVX2
    if (has_avx2()) return finite4(p,n);
#endif
    return scalar_finite(p,n);
}

API int orca_symmetric(const unsigned char *a,size_t n,double tolerance,int strict) {
#ifdef ORCA_AVX2
    if (has_avx2()) return symmetric4(a,n,tolerance,strict);
#endif
    return scalar_symmetric(a,n,tolerance,strict);
}
