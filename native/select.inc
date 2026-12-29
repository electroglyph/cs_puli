// Local top-64 per 4096-token vocabulary shard. A global winner cannot
// rank below 64 in its own shard. Use a descending radix histogram with
// a Fenwick tree to find the exact threshold without a full vocabulary sort.
// The second pass consumes the 50 compact lists. Each list is stored
// as 64 scores followed by 64 IDs, with no ordering within that list.
bool merge=p.c!=0;
#define INDEX_OF(j) (merge?((j)/64*128+(j)%64):(j))
#define SCORE(j) X[src+INDEX_OF(j)]
#define TOKEN(j) (merge?X[src+INDEX_OF(j)+64]:float(j))
uint beginId=group*4096;
uint endId=merge?3200u:min(beginId+4096u,202048u);
uint src=p.a+t*(merge?6400:202048);
uint dst=p.b+(t*(merge?1:50)+group)*128;
uint prefix=0,mask=0,rankLeft=64;
if(l==0){bins[256]=0;bins[257]=0;bins[258]=0;}
for(int shift=24;shift>=0;shift-=8){
    bins[l]=0;bins[l+128]=0;
    BARRIER;
    for(uint j=beginId+l;j<endId;j+=128){
        float value=SCORE(j);
        uint raw=FLOAT_BITS(value==0.0f?0.0f:value);
        if(shift==24 && (raw&0x7f800000u)==0x7f800000u)ADD_BIN(257,1u);
        uint key=raw^((raw>>31)!=0?0xffffffffu:0x80000000u);
        if((key&mask)==prefix)ADD_BIN(255u-((key>>shift)&255u),1u);
    }
    BARRIER;
    for(uint h=1;h<256;h*=2){
        uint j=(l+1)*h*2-1;
        if(j<256)bins[j]+=bins[j-h];
        BARRIER;
    }
    uint index=0;
    for(uint h=128;h>0;h/=2){
        uint count=bins[index+h-1];
        if(count<rankLeft){rankLeft-=count;index+=h;}
    }
    prefix|=(255u-index)<<shift;
    mask|=255u<<shift;
    BARRIER;
}
if(bins[257]!=0){ if(l==0)X[dst]=bitsFloat(0x7fc00000u);return;}
float threshold=bitsFloat(prefix^((prefix>>31)!=0?0x80000000u:0xffffffffu));
for(uint j=beginId+l;j<endId;j+=128){
    float value=SCORE(j);
    if(value>threshold){
        uint index=ADD_BIN(256,1u);
        if(index<64){
            X[dst+index]=value;
            X[dst+64+index]=TOKEN(j);
        }
    }
    if(value==threshold)ADD_BIN(258,1u);
}
BARRIER;
// Resolve ties deterministically in ID order when only some ties fit.
if(bins[258]>rankLeft){
    if(l==0){
        // Shards occupy disjoint ID ranges. In the final pass only
        // the shard straddling the cut can require sorting.
        uint count=0;
        for(uint j=beginId;j<endId;j++){
            if(count>=rankLeft&&(!merge||j%64==0))break;
            if(SCORE(j)!=threshold)continue;
            uint id=uint(TOKEN(j)),k=count;
            while(k>0&&bins[k-1]>id){
                if(k<rankLeft)bins[k]=bins[k-1];
                k--;
            }
            if(k<rankLeft)bins[k]=id;
            count=min(count+1u,rankLeft);
        }
        for(uint k=0;k<rankLeft;k++){
            uint index=64-rankLeft+k;
            X[dst+index]=threshold;X[dst+64+index]=float(bins[k]);
        }
    }
}else{
    for(uint j=beginId+l;j<endId;j+=128)if(SCORE(j)==threshold){
        uint index=ADD_BIN(256,1u);
        if(index<64){X[dst+index]=threshold;X[dst+64+index]=TOKEN(j);}
    }
}
#undef INDEX_OF
#undef SCORE
#undef TOKEN
