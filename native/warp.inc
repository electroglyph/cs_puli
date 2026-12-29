// One 32-lane subgroup loads 16 channels by 64 inputs. Each lane owns
// two 16-trit words from channels eight positions apart. The eight lanes
// at offsets 0,4,...,28 select the corresponding pairs of scale indices.
vec2 tritScales(uint group,uint tile,uint lane){
    uint pair=group*(p.c/16)+tile/2*8+lane/4;
    uint gains=W[p.g+pair]>>((tile%2*4+lane%4)*2);
    uint scales=W[p.f+pair/2]>>((pair%2)*16);
    return vec2(uintBitsToFloat(W[320+(scales&255)*4+(gains&3)]),
                uintBitsToFloat(W[320+((scales>>8)&255)*4+((gains>>16)&3)]));
}
