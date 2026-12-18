// Integer superaccumulators for exact input products on CUDA.
#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

namespace replay {
using Word=unsigned long long;
using Signed=long long;
constexpr int BASE=24;
constexpr int MIN_POWER=-4320;
constexpr int DIGITS=356;
constexpr Word MASK=(1ULL<<BASE)-1;
constexpr int LANES=1024;
constexpr int TILE=131072;
constexpr int THREADS=128;

enum Fault : unsigned { BAD_CERT=1, BAD_MODEL=2, CAPABILITY=4, RANGE=8, BAD_TOL=16 };
enum Domain : unsigned { BOX=1, BOUND_PRICE=2, ROW_PRICE=4, POLAR=8, NEG_LAMBDA=16 };

// Each lane is a signed sum of base-2^24 digits at powers -4320,...,4200.
// The low end admits half the product of four minimum binary64 subnormals.
// Digits are not normalized during scatter. Addition modulo 2^64 is
// order-independent, and the input count cap keeps the signed sum in range.
struct Bins {
    Word *data;
    int stride;
    __device__ Signed read(int i) const { return Signed(data[i*stride]); }

    template<bool Shared>
    __device__ void deposit(int i,Word chunk,bool negative) const {
        if (!chunk) return;
        Word value=negative?0ULL-chunk:chunk;
        if constexpr (Shared) atomicAdd(data+i*stride,value);
        else data[i*stride]+=value;
    }

    // Factor the doubles into integer significands and powers of two.
    // Multiplication uses a 256-bit unsigned temporary. Up to four 53-bit
    // significands fit, even when their ordinary double product overflows.
    template<int K,bool Shared=false>
    __device__ void add(double a,double b=1,double c=1,double d=1,int exponent=0) const {
        static_assert(K>=1 && K<=4,"unsupported product length");
        const double factor[4]={a,b,c,d};
        Word limbs[4]={1,0,0,0};
        bool negative=false;
        #pragma unroll
        for (int j=0;j<K;++j) {
            Word bits=Word(__double_as_longlong(factor[j]));
            negative^=bool(bits>>63);
            int raw=int(bits>>52)&2047;
            Word mant=bits&((1ULL<<52)-1);
            if (raw) mant|=1ULL<<52;
            if (!mant || raw==2047) return; // input validation is a separate kernel
            exponent+=raw ? raw-1075 : -1074;
            Word carry=0;
            #pragma unroll
            for (int k=0;k<K;++k) {
                Word lo=limbs[k]*mant;
                Word hi=__umul64hi(limbs[k],mant);
                limbs[k]=lo+carry;
                carry=hi+Word(limbs[k]<lo);
            }
        }
        #pragma unroll
        for (int k=0;k<K;++k) {
            Word word=limbs[k];
            int start=exponent-MIN_POWER+64*k;
            int bin=start/BASE,offset=start%BASE;
            deposit<Shared>(bin,(word<<offset)&MASK,negative);
            word>>=(BASE-offset);
            for (int t=1;t<=3 && word;++t) {
                deposit<Shared>(bin+t,word&MASK,negative);
                word>>=BASE;
            }
        }
    }

    __device__ int sign() const {
        Signed carry=0;
        Word any=0;
        for (int i=0;i<DIGITS;++i) {
            Signed v=read(i)+carry;
            any|=Word(v)&MASK;
            carry=v>>BASE;
        }
        return carry<0?-1:(any||carry?1:0);
    }

    // Normalize once to determine the exact sign, then convert the
    // magnitude with explicit round-to-nearest-even. Keep a nonzero
    // magnitude visible even when below the binary64 output range.
    __device__ double number(unsigned *fault) const {
        Signed carry=0;
        for (int i=0;i<DIGITS;++i) carry=(read(i)+carry)>>BASE;
        bool negative=carry<0;
        carry=0;
        Word preceding=0,top=0;
        int exponent=0;
        bool tail=false,sticky=false;
        for (int i=0;i<DIGITS;++i) {
            Signed v=read(i);
            Signed total=carry+(negative?-v:v);
            carry=total>>BASE;
            unsigned limb=unsigned(Word(total)&MASK);
            if (limb) {
                int bit=31-__clz(limb);
                exponent=MIN_POWER+i*BASE+bit;
                top=(Word(limb)<<(63-bit))|(preceding>>(bit+1));
                sticky=tail || (preceding&((1ULL<<(bit+1))-1))!=0;
            }
            tail=tail || (preceding&MASK)!=0;
            preceding=(preceding>>BASE)|(Word(limb)<<(64-BASE));
        }
        if (!top) return 0;
        Word magnitude=1;
        if (exponent>=-1074) {
            int shift=11+(exponent < -1022 ? -1022-exponent : 0);
            Word kept=top>>shift;
            bool half=(top&(1ULL<<(shift-1)))!=0;
            bool low=sticky || (top&((1ULL<<(shift-1))-1))!=0;
            kept+=Word(half && (low || (kept&1)));
            int encoded=exponent < -1022 ? 0 : exponent+1022;
            magnitude=(Word(encoded)<<52)+kept;
            if (exponent>1023 || magnitude>=(2047ULL<<52)) {
                atomicOr(fault,unsigned(RANGE));
                return 0;
            }
        }
        return __longlong_as_double(Signed(magnitude|(Word(negative)<<63)));
    }
};

__device__ inline double ratio(double numerator,double denominator)
{
    double v=numerator/denominator;
    return v==0 && numerator>0 ? __longlong_as_double(1LL) : v;
}

__device__ inline void maximum(Word *address,double x,unsigned *fault)
{
    if (!isfinite(x)) atomicOr(fault,unsigned(RANGE));
    else atomicMax(address,Word(__double_as_longlong(fabs(x))));
}

} // namespace replay
