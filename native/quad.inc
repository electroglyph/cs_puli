// Interleave nibbles k and k+8 to match the rotated activation pairs.
uvec2 quadCodes(uint lo, uint hi){
    return uvec2((lo&65535)|(hi<<16), (lo>>16)|(hi&0xffff0000u));
}
f16vec2 quadPair(uvec2 codes, uint k){
    uint u=(codes[k/4]>>(4*(k%4)))&0xf000fu;
    // At 512 a half has spacing 0.5. Both 512 + code and 519.5 are exact.
#if OP==50 || OP==51 || OP==61 || OP==62
    // Signed G64 weights have been biased by eight during upload.
    return unpackFloat2x16((u<<1)|0x60006000u)-f16vec2(520.0);
#else
    return unpackFloat2x16((u<<1)|0x60006000u)-f16vec2(519.5);
#endif
}
