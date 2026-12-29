// Eight neighboring lanes read a whole key. Each warp then integrates a
// quarter of the value vectors. Keep the four FP32 sums until the final
// reduction so we pay for just one cross-warp value merge per head.
#ifdef __CUDACC__
#define WIDTH 32
#else
#define WIDTH gl_SubgroupSize
#endif
uint lane=l%32;
uint warp=l/32;
float query[16];
UNROLL
for(int d=0;d<16;d++)query[d]=X[q+(l%8)*16+d];
float value[4];
UNROLL
for(int d=0;d<4;d++)value[d]=0;
for(uint base=first;base<endPos;base+=128){
    uint count=min(128u,endPos-base);
    // Cache addresses in 64-word units are exact even with the largest pool.
    if(l<count){
        uint pos=base+l;
#ifdef TREE_ROWS
        if(pathMask!=0){
            uint root=POS-uint(findMSB(pathMask));
            if(pos>=root){
                uint visible=pathMask;
                for(uint i=root;i<pos;i++)visible&=visible-1;
                pos=root+uint(findLSB(visible));
            }
        }
#endif
        s[256+l]=float(CACHE(pos)/64+kv/64);
    }
    BARRIER;
    for(uint i=0;i<count;i+=16){
        uint token=i+l/8;
        uint key=uint(s[256+min(token,count-1u)])*64+(l%8)*8;
        float dotVal=0;
        UNROLL
        for(int d=0;d<8;d++){
            PAIR pairVal=unpackPair(C[key+d]);
            dotVal+=pairVal.x*query[2*d]+pairVal.y*query[2*d+1];
        }
        dotVal+=XOR_LANE(dotVal,4);
        dotVal+=XOR_LANE(dotVal,2);
        dotVal+=XOR_LANE(dotVal,1);
        if((l%8)==0)s[token]=dotVal*0.08838834764831845f;
    }
    BARRIER;
    float score=l<count?s[l]:-3.402823e38f;
    float localMax=WARP_MAX(score);
    if(l%WIDTH==0)s[128+l/WIDTH]=localMax;
    BARRIER;
    float m=max(maximum,max(max(s[128],s[129]),max(s[130],s[131])));
    UNROLL
    for(uint w=4;w<128/WIDTH;w++)m=max(m,s[128+w]);
    float alpha=exp(maximum-m);
    float weight=l<count?exp(score-m):0.0f;
    float localSum=WARP_SUM(weight);
    s[l]=weight;
    if(l%WIDTH==0)s[144+l/WIDTH]=localSum;
    BARRIER;
    denom=denom*alpha+(s[144]+s[145]+s[146]+s[147]);
    UNROLL
    for(uint w=4;w<128/WIDTH;w++)denom+=s[144+w];
    maximum=m;
    UNROLL
    for(int d=0;d<4;d++)value[d]*=alpha;
    for(uint k=warp;k<count;k+=4){
        uint off=uint(s[256+k])*64+128+lane*2;
        PAIR u=unpackPair(C[off]);
        PAIR v=unpackPair(C[off+1]);
        value[0]+=s[k]*u.x;
        value[1]+=s[k]*u.y;
        value[2]+=s[k]*v.x;
        value[3]+=s[k]*v.y;
    }
    BARRIER;
}
UNROLL
for(int d=0;d<4;d++)s[l*4+d]=value[d];
BARRIER;
acc=(s[l]+s[l+128])+(s[l+256]+s[l+384]);

#undef WIDTH
