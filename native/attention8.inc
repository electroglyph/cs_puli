// Sixteen SIMD8 subgroups split the context in round-robin order.
// Each subgroup streams its own online softmax and 128-value numerator.
// Only the final merge needs workgroup synchronization.
uint lane=l%8, stripe=l/8;

vec2 query[8],value[8];
UNROLL for(uint d=0;d<8;d++){
    uint off=q+lane*16+d*2;
    query[d]=vec2(X[off],X[off+1]);
    value[d]=vec2(0);
}
// Two independent key loads share a softmax update. Clamp the tail
// address before fetching page metadata, then mask its second score.
for(uint i=first+stripe;i<endPos;i+=32){
    uint second=CACHE(min(i+16,endPos-1))+kv+lane*8;
    uint key=CACHE(i)+kv+lane*8;
    float dotVal=0,dotNext=0;
    UNROLL for(uint d=0;d<8;d++){
        dotVal+=dot(query[d],unpackPair(C[key+d]));
        dotNext+=dot(query[d],unpackPair(C[second+d]));
    }
    float score=subgroupAdd(dotVal)*0.08838834764831845;
    float next=subgroupAdd(dotNext)*0.08838834764831845;
    if(i+16>=endPos)next=-3.402823e38f;
    float m=max(max(score,next),maximum);
    float a=exp(maximum-m), b=exp(score-m),c=exp(next-m);
    denom=denom*a+b+c;
    maximum=m;
    UNROLL for(uint d=0;d<8;d++)
        value[d]=a*value[d]+b*unpackPair(C[key+128+d])+c*unpackPair(C[second+128+d]);
}
UNROLL for(uint d=0;d<8;d++){
    s[l*16+d*2]=value[d].x;
    s[l*16+d*2+1]=value[d].y;
}
if(lane==0){
    s[2048+stripe]=maximum;
    s[2064+stripe]=denom;
}
BARRIER;
// Every lane now owns one output dimension. Empty stripes (or a whole
// empty context partition) contribute zero numerator and denominator.
maximum=subgroupMax(max(s[2048+lane],s[2056+lane]));
denom=0;
UNROLL for(uint j=0;j<16;j++){
    float w=exp(s[2048+j]-maximum);
    denom+=w*s[2064+j];
    acc+=w*s[j*128+l];
}
