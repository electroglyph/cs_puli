// Shared CUDA / GLSL. All offsets count 32-bit words. One grid row per token
// except for matrix operations, which reuse each weight across multiple tokens.
#define READ8(base,i) ((W[(base)+((i)>>2)] >> (((i)&3)*8)) & 255u)
#define READ16(base,i) ((W[(base)+((i)>>1)] >> (((i)&1)*16)) & 65535u)
#define HALF(base,i) halfValue(READ16(base,i))
#define POS M[4*t+1]
#ifdef TREE_ROWS
#define SLOT (M[4*t+2]&65535u)
uint pathMask=M[4*t+2]>>16;
uint logicalPos=POS;
if(pathMask!=0)logicalPos=POS-uint(findMSB(pathMask))+uint(bitCount(pathMask))-1;
#else
#define SLOT M[4*t+2]
#define logicalPos POS
#endif
// Both full (0) and sliding (1) attention can use the page table.
#define CACHE(pos) ((p.a<=1 ? M[p.b+SLOT*8192+(pos)/16]*16+(pos)%16 : SLOT*p.a+(pos)%p.a)*256)


if (OP == 0) {
    // Walsh-Hadamard transform, block of 512. Embeddings apply d after rotation.
    bool multi=(p.i&7u)>=2;
    uint section=multi?group/13:0;
    uint diag=section==0?p.d:section==1?p.e:section==2?p.f:p.g;
    uint dest=p.b+section*p.h;
    bool embed=!multi&&p.e!=0;
    uint start=(multi?group%13:group)*512;
    uint id = M[t*4];
    for(uint i=l;i<512;i+=128){
        uint j=start+i;
        if(embed){
            uint bit=j*3u;
            uint word=id*624+(bit>>5), shift=bit&31;
            uint code=W[p.e+word]>>shift;
            if(shift>29) code|=W[p.e+word+1]<<(32-shift);
            s[i]=(float(code&7)-3.5f)*HALF(p.f,id*104+j/64);
        } else {
            float a=X[p.a+t*p.c+j];
            if(!multi&&p.h!=0){
                float gate=X[p.h+t*p.c+j];
                a*=gate/(1.0f+exp(-gate));
            }
            s[i]=a*HALF(diag,j);
        }
    }
    BARRIER;
    for(uint h=1;h<512;h*=2){
        for(uint i=l;i<256;i+=128){
            uint j=i+(i&~(h-1u));
            float a=s[j], b=s[j+h];
            s[j]=a+b; s[j+h]=a-b;
        }
        BARRIER;
    }
#ifndef __CUDACC__
    // Layouts 16 and 24 pack 8-row fragments, with K/V included for 24.
    // Layouts 32 and 64 pack 16-row fragments. RDNA (64) groups each half-row into one vector.
    if(p.i>=16 && (section<2 || p.i>=24)){
        for(uint i=l;i<256;i+=128){
            uint k=(i%32)*16+i/32;
            uint packed=packHalf2x16(vec2(s[k],s[k+8])*0.04419417382415922);
            uint idx=(start+k)/16,r=i/32;
            if(p.i>=64)U[dest+(t/16)*8*p.c+idx*128+r/4*64+t%16*4+r%4]=packed;
            else if(p.i<32)U[dest+(t/8)*4*p.c+idx*64+r*4+t%4+t%8/4*32]=packed;
            else U[dest+(t/16)*8*p.c+(idx/4)*512+r/2*128+(t%8*4+idx%4)*4+t%16/8*2+r%2]=packed;
        }
        return;
    }
    if(p.i==9 || p.i==11 || p.i==1 || p.i==3 || ((p.i&7u)==5 && section>=2)){
        for(uint i=l;i<256;i+=128){
            uint k=(i%32)*16+i/32;
            // Stripe uses adjacent pairs. Narrow K/V uses the transposed layout.
            uint offset=p.i>=8 && section<2?(i%32)*8+i/32:i;
            U[dest+t*(p.c/2)+start/2+offset]=packHalf2x16(vec2(s[k],s[k+8])*0.04419417382415922);
        }
        return;
    }
#endif
    for(uint i=l;i<512;i+=128){
        uint j=start+i;
        X[dest+t*p.c+j]=s[i]*0.04419417382415922f*(embed?HALF(diag,j):1.0f);
    }
}
if (OP == 1) {
    // RMSNorm. Flags: 1=centered, 2=residual, 4=gather last rows.
    uint src=p.a+((p.d&4)!=0?M[t*4+3]:t)*6656;
    float v=0;
    for(uint j=l;j<6656;j+=128) v+=X[src+j]*X[src+j];
    s[l]=v; BARRIER;
    for(uint h=64;h>0;h/=2){ if(l<h)s[l]+=s[l+h]; BARRIER; }
    float factor=inversesqrt(s[0]/6656.0f+((p.d&2)!=0?1e-8f:1e-5f));
    for(uint j=l;j<6656;j+=128){
        float w=p.c==0?1.0f:bitsFloat(READ16(p.c,j)<<16)+float(p.d&1);
        uint dst=p.b+t*6656+j;
        X[dst]=X[src+j]*factor*w+((p.d&2)!=0?X[dst]:0.0f);
    }
    if(p.e!=0){
        BARRIER;
        float sum=0;
        for(uint j=l;j<6656;j+=128){
            float y=X[p.b+t*6656+j];
            sum+=y*y;
        }
        s[l]=sum;BARRIER;
        for(uint h=64;h>0;h/=2){if(l<h)s[l]+=s[l+h];BARRIER;}
        float next=inversesqrt(s[0]/6656.0f+1e-5f);
        for(uint j=l;j<6656;j+=128){
            float w=bitsFloat(READ16(p.e,j)<<16)+1.0f;
            X[src+j]=X[p.b+t*6656+j]*next*w;
        }
    }
}
if (OP == 2) {
    uint row=group;
    uint K=p.c;
    float acc[TILE];
    for(uint n=0;n<TILE;n++)acc[n]=0;
    for(uint i=l;i<K/16;i+=32){
        uint j=row*(K/16)+i;
        uint bits=W[p.e+j*(p.g==0?2:1)];
        uint hi=0;
        float f;
        if(p.g!=0){
            uint gain=(READ8(p.g,j/4)>>((j%4)*2))&3;
            f=(gain==0?0.62f:gain==1?0.86f:gain==2?1.12f:1.48f)*exp2((float(READ8(p.f,j/8))-128.0f)/24.0f);
        }else{
            hi=W[p.e+j*2+1];
            f=HALF(p.f,j/4);
        }
        UNROLL
        for(uint n=0;n<TILE;n++){
            if(t*TILE+n>=p.i)continue;
            uint x=p.a+(t*TILE+n)*K+i*16;
            float sum=0;
            UNROLL
            for(uint k=0;k<16;k++){
                float w=p.g!=0?float(int(bits<<(30-k*2))>>30):float(((k<8?bits:hi)>>(4*(k%8)))&15)-7.5f;
                sum+=w*X[x+k];
            }
            acc[n]+=sum*f;
        }
    }
    for(uint n=0;n<TILE;n++){
        if(t*TILE+n>=p.i)break;
        float val=acc[n];
#ifdef __CUDACC__
        for(int h=16;h>0;h/=2)val+=__shfl_down_sync(0xffffffff,val,h);
#else
        s[l]=val; BARRIER;
        for(uint h=16;h>0;h/=2){if(l<h)s[l]+=s[l+h]; BARRIER;}
        val=s[0]; BARRIER;
#endif
        if(l==0) X[p.b+(t*TILE+n)*p.d+row]=val*(p.g!=0?HALF(p.h,row):1.0f);
    }
}
if (OP == 3) {
    // Normalize Q/K per head, then split-half rotary embedding in local layers.
    group+=p.f; // The last layer can start at 32 to write only K/V.
    uint j=(group<32?p.a+t*4096+group*128:p.b+t*256+(group-32)*128);
    float x=X[j+l];
    s[128+l]=x; s[l]=x*x; BARRIER;
    for(uint h=64;h>0;h/=2){if(l<h)s[l]+=s[l+h]; BARRIER;}
    float f=inversesqrt(s[0]/128.0f+1e-5f)*(group<32?3.87f:1.0f);
    float y=x;
    if(p.c!=0){
        float angle=float(logicalPos)*pow(500000.0f,-float(l%64)/64.0f);
        y=x*cos(angle)+(l<64?-1.0f:1.0f)*s[128+(l^64)]*sin(angle);
    }
    BARRIER;
    if(group<32)X[j+l]=y*f;
    else{
        s[l]=y*f;
        BARRIER;
        if(l<64){
            uint pos=POS;
            uint slot=p.c<=1?M[p.d+SLOT*8192+pos/16]*16+pos%16:SLOT*p.c+pos%p.c;
            uint offset=(group-32)*64+l;
            uint v=p.e+t*256+offset*2;
            C[slot*256+offset]=packPair(s[l*2],s[l*2+1]);
            C[slot*256+128+offset]=packPair(X[v],X[v+1]);
        }
    }
}
if (OP == 5) {
    uint endPos=logicalPos+1;
    uint first=(p.a!=0 && endPos>2048)?endPos-2048:0;
    uint part=group/32;
    uint head=group%32;
    if(p.g>1){
        uint span=((endPos-first+128*p.g-1)/(128*p.g))*128;
        first+=part*span;
        endPos=min(endPos,first+span);
    }
    uint q=p.c+t*4096+head*128;
    uint kv=(head/16)*64;
    float maximum=-3.402823e38f, denom=0, acc=0;
#ifdef ATTENTION8
#include "attention8.inc"
#elif defined(FAST_ATTENTION)
#include "attention.inc"
#else
    // Online softmax across tiles of keys. No score matrix in global memory.
    for(uint base=first;base<endPos;base+=128){
        uint count=min(128u,endPos-base);
        float score=-3.402823e38f;
        if(l<count){
            uint key=CACHE(base+l)+kv;
            float dotVal=0;
            for(uint k=0;k<64;k++){
                PAIR pairVal=unpackPair(C[key+k]);
                dotVal+=pairVal.x*X[q+k*2]+pairVal.y*X[q+k*2+1];
            }
            score=dotVal*0.08838834764831845f;
            s[256+l]=float(key/64+2);
        }
        s[l]=score; BARRIER;
        for(uint h=64;h>0;h/=2){if(l<h)s[l]=max(s[l],s[l+h]); BARRIER;}
        float m=max(maximum,s[0]);
        float alpha=exp(maximum-m);
        float weight=l<count?exp(score-m):0.0f;
        BARRIER;
        s[128+l]=weight; s[l]=weight; BARRIER;
        for(uint h=64;h>0;h/=2){if(l<h)s[l]+=s[l+h]; BARRIER;}
        acc*=alpha; denom=denom*alpha+s[0]; maximum=m;
        for(uint k=0;k<count;k++){
            uint off=uint(s[256+k])*64;
            PAIR pairVal=unpackPair(C[off+l/2]);
            acc+=s[128+k]*((l&1)==0?pairVal.x:pairVal.y);
        }
        BARRIER;
    }
#endif
    if(p.g>1){
        uint dst=p.f+((t*32+head)*p.g+part)*130;
        X[dst+l]=acc;
        if(l==0){X[dst+128]=maximum;X[dst+129]=denom;}
    }else{
        float gate=X[p.d+t*4096+head*128+l];
        X[p.e+t*4096+head*128+l]=acc/denom/(1.0f+exp(-gate));
    }
}
if (OP == 6) {
#include "select.inc"
}
if (OP == 4 || OP == 7) {
    float best=-3.402823e38f;
    uint id=0;
    if(OP==4){
        for(uint i=group*128+l;i<202048;i+=128*128){
            float a=X[p.a+t*202048+i];
            if(a>best){best=a;id=i;}
        }
    }else{
        best=X[p.a+t*256+l];
        id=uint(X[p.a+t*256+128+l]);
    }
    s[l]=best; s[128+l]=float(id); BARRIER;
    for(uint h=64;h>0;h/=2){
        if(l<h && (s[l+h]>s[l] || (s[l+h]==s[l] && s[128+l+h]<s[128+l]))){
            s[l]=s[l+h];s[128+l]=s[128+l+h];
        }
        BARRIER;
    }
    if(l==0){
        if(OP==4){
            X[p.b+t*256+group]=s[0];
            X[p.b+t*256+128+group]=s[128];
        }else X[p.b+t]=s[128];
    }
}

// Rescale each partition relative to the global maximum before merging.
if(OP==9){
    uint start=p.f+(t*32+group)*p.g*130;
    float maximum=-3.402823e38f;
    for(uint i=0;i<p.g;i++)maximum=max(maximum,X[start+i*130+128]);
    float acc=0,denom=0;
    for(uint i=0;i<p.g;i++){
        uint j=start+i*130;
        float scale=exp(X[j+128]-maximum);
        acc+=X[j+l]*scale;
        denom+=X[j+129]*scale;
    }
    uint pos=t*4096+group*128+l;
    X[p.e+pos]=acc/denom/(1.0f+exp(-X[p.d+pos]));
}

// Copy each prefix token between its private allocation and the snapshot.
if(OP==8){
#ifdef TREE_ROWS
    if(p.e==2){
        // Move accepted rows toward the front. Each lane owns the same
        // two words throughout, so no cross-lane synchronization is needed.
        uint mask=M[0],dstPos=POS;
        while(mask!=0){
            uint srcPos=POS+uint(findLSB(mask));
            if(srcPos!=dstPos){
                uint src=CACHE(srcPos)+l,dst=CACHE(dstPos)+l;
                C[dst]=C[src]; C[dst+128]=C[src+128];
            }
            mask&=mask-1;
            dstPos++;
        }
        return;
    }
#endif
    if(group>=M[4*t])return;
    uint page=CACHE(group)/256;
    uint localWord=page*256+l;
    uint savedWord=(p.d+group)*256+l;
    uint src=p.e!=0?localWord:savedWord;
    uint dst=p.e!=0?savedWord:localWord;
    C[dst]=C[src];C[dst+128]=C[src+128];
}
