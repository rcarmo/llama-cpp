float div_rne(float a, float b) {
    uint ia = floatBitsToUint(a), ib = floatBitsToUint(b);
    int ea = int((ia >> 23u) & 255u), eb = int((ib >> 23u) & 255u);
    uint ma = (ia & 0x7fffffu) | 0x800000u, mb = (ib & 0x7fffffu) | 0x800000u;
    bool lower = ma < mb;
    int e = ea - eb + 127 - int(lower);
    if (ea == 0 || ea == 255 || eb == 0 || eb == 255 || e <= 0 || e >= 254) {
        return a / b;
    }
    uint64_t numerator = uint64_t(ma) << (lower ? 24u : 23u);
    uint m = uint(numerator / uint64_t(mb));
    uint twice_rem = uint(numerator - uint64_t(m)*uint64_t(mb))*2u;
    m += uint(twice_rem > mb || (twice_rem == mb && (m & 1u) != 0u));
    return uintBitsToFloat(((ia ^ ib) & 0x80000000u) | ((uint(e-1) << 23u) + m));
}

// Two positive polynomial constants plus a signed reduced argument.
// Retain 32 bits below c's significand; jam discarded bits when the product
// is very small. These coefficient pairs have no near-cancellation on |b|<=0.35.
float inner_poly_fma(float a, float b, float c) {
    uint ia=floatBitsToUint(a), ib=floatBitsToUint(b), ic=floatBitsToUint(c);
    int ea=int((ia>>23u)&255u), eb=int((ib>>23u)&255u), ec=int((ic>>23u)&255u);
    if (eb==0) return c;
    uint64_t prod=uint64_t((ia&0x7fffffu)|0x800000u)*uint64_t((ib&0x7fffffu)|0x800000u);
    int shift=ea+eb-ec-118;
    if(shift>=0) prod<<=uint(shift);
    else {
        uint n=uint(-shift);
        if(n>=64u) prod=1ul;
        else {uint64_t q=prod>>n; prod=q|uint64_t((q<<n)!=prod);}
    }
    uint64_t bias=uint64_t((ic&0x7fffffu)|0x800000u)<<32u;
    uint64_t v=(ib&0x80000000u)==0u ? bias+prod : bias-prod;
    int top=63;while((v>>uint(top))==0ul)--top;
    uint drop=uint(top-23);uint64_t m=v>>drop, rem=v-(m<<drop), halfway=1ul<<(drop-1u);
    m+=uint64_t(rem>halfway||(rem==halfway&&(m&1ul)!=0ul));
    return uintBitsToFloat((uint(ec+top-56)<<23u)+uint(m));
}
// For the guarded normal range |x| <= 8, z stays in the binary32 binade
// with unit spacing. Its even integer bias makes the tie parity that of n.
float range_index_rne(float x) {
    uint u=floatBitsToUint(x);
    uint shift=173u-((u>>23u)&255u);
    if(shift>=64u) return 0.0;
    uint64_t product=uint64_t((u&0x7fffffu)|0x800000u)*uint64_t(0xb8aa3bu);
    uint64_t q=product>>shift, remainder=product-(q<<shift), half_ulp=1ul<<(shift-1u);
    q+=uint64_t(remainder>half_ulp||(remainder==half_ulp&&(q&1ul)!=0ul));
    return (u&0x80000000u)==0u ? float(q) : -float(q);
}
float x86_exp(float x) {
    precise float r=12582912.0;
    precise float n=range_index_rne(x);
    precise float z=r+n;
    precise float b=fma(-n,uintBitsToFloat(0x35bfbe8eu),fma(-n,uintBitsToFloat(0x3f317200u),x));
    precise float k=uintBitsToFloat((floatBitsToUint(z)<<23u)+0x3f800000u);
    precise float u=b*b;
    precise float j=fma(fma(inner_poly_fma(uintBitsToFloat(0x3c072010u),b,uintBitsToFloat(0x3d2b9f17u)),u,
        inner_poly_fma(uintBitsToFloat(0x3e2aaf33u),b,uintBitsToFloat(0x3efffedbu))),u,uintBitsToFloat(0x3f7ffff6u)*b);
    precise float result=fma(j,k,k);
    return result;
}
