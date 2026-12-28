// One table per thread for game transitions, one warp per observation.
// Absolute cards 0..23, trump 24..27, pass 28, absolute bids 29..59.
// Learning uses relative bid offsets so raising by one always uses logit 29.
using U = unsigned long long;
using Byte = unsigned char;
constexpr int X=768, Y=144, LIMIT=92;
enum { BID, NAME, SEND, BACK, PLAY, DONE };
struct Table {
    Byte hand[4][24], sent[4][24], shown[4][24], used[4][24];
    Byte auction[31], folded[4], voids[4][4], path[4][12], leaders[12];
    int meld[4], points[2], tricks[2], cards[4];
    int suit, price, owner, seat, phase, dealer, lead, high, best, pos, sentCount, n;
    int bids, chances, jumps, rule, finish[2], quality[4], potential[4];
    int row, score[2], round, cap;
    U legal, seed;
    float trainingPrior;
    int unguided; // Bits 0/1: unguided sides. Bit 2: highest trump. Bit 3: head led suit.
};
struct Record {
    U legal, partner;
    int team, action, rule, shift;
    float oldlog;
    int phase;
};
static_assert(sizeof(Table)<=1024 && sizeof(Record)==40);

__device__ U hash64(U z) {
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
__device__ unsigned draw(U &s) {
    s+=0x9e3779b97f4a7c15ULL;
    return hash64(s)>>32;
}
__device__ float uniform(U &s) {
    return ((draw(s)>>9)+0.5f)*0x1p-23f;
}
__device__ int meld(const Byte* h,int trump,Byte* shown) {
    int base=6*trump, score=h[base], pairs=min(int(h[20]),int(h[7]));
    if(shown) {
        shown[base]=h[base];
        shown[20]=shown[7]=pairs;
    }
    score+=pairs==2?30:4*pairs;
    for(int r=1;r<6;r++) if(r!=4) {
        int count=min(min(int(h[r]),int(h[r+6])),min(int(h[r+12]),int(h[r+18])));
        int val=r==5?10:2*r+2;
        score+=count==2?10*val:count*val;
        if(shown && count) for(int c=r;c<24;c+=6) shown[c]=max(int(shown[c]),count);
    }
    for(int i=0;i<24;i+=6) {
        int p=min(int(h[i+2]),int(h[i+3]));
        score+=p*(i==base?4:2);
        if(shown && p) for(int c=i+2;c<=i+3;c++) shown[c]=max(int(shown[c]),p);
    }
    int runs=2;
    for(int c=base+1;c<base+6;c++) runs=min(runs,int(h[c]));
    if(shown && runs) for(int c=base+1;c<base+6;c++) shown[c]=max(int(shown[c]),runs);
    return score+(runs==2?142:11*runs);
}
__device__ int power(int c,int lead,int tr) {
    return (c/6==tr?12:c/6==lead?6:0)+c%6;
}
__device__ int lowBid(const Table& t){return max(20,t.price+1);}
// House games use the same 31 actions for 250, 275, ..., 1000.
__device__ int price(const Table& t,int code){return t.cap && code ? 250+25*(code-20) : code;}
__device__ int budget(const Table& t,int quality){return t.cap ? 10*(13+quality) : 13+quality;}
// Preserve meld while choosing among cards to send. Uses only the acting hand.
__device__ int exchangeChoice(Table& t) {
    Byte *hand=t.hand[t.seat];
    int top=-99999,choice=-1;
    for(int c=0;c<24;c++) if(hand[c]){
        hand[c]--;
        int retained=meld(hand,t.suit,nullptr);
        hand[c]++;
        int strength=(c/6==t.suit?16:0) + (c%6==5?9:c%6);
        int v=retained*3+(t.phase==SEND?strength:-strength);
        if(v>top){top=v;choice=c;}
    }
    return choice;
}
__device__ void prepare(Table& t) {
    int s=t.seat;
    Byte *h=t.hand[s];
    bool raw=(t.unguided & (1<<((s^t.row)&1)))!=0;
    // A negative rule is also saved in the training record. It disables
    // all heuristic logit adjustments during both play and optimization.
    if(raw) t.rule=-1;
    if(t.phase<=NAME) {
        if(raw) {
            t.legal=t.phase==NAME ? 15ULL<<24 :
                ((1ULL<<60)-(1ULL<<(lowBid(t)+9))) | (t.n ? 1ULL<<28 : 0ULL);
            return;
        }
        int aces=0, top=0;
        for(int c=5;c<24;c+=6) aces+=h[c];
        for(int k=0;k<4;k++) {
            int len=0;
            for(int c=k*6;c<k*6+6;c++) len+=h[c];
            t.potential[k]=meld(h,k,nullptr);
            t.quality[k]=t.potential[k]+len+aces;
            if(t.quality[k]>t.quality[top]) top=k;
        }
        if(t.phase==NAME) { t.legal=15ULL<<24; t.rule=24+top; return; }
        int low=lowBid(t);
        bool forced=t.cap ? t.n==0 : t.folded[0]+t.folded[1]+t.folded[2]+t.folded[3]==3;
        t.legal=((1ULL<<60)-(1ULL<<(low+9))) | (forced?0ULL:1ULL<<28);
        t.rule=(low<=50 && (forced || (t.owner!=(s^2) && price(t,low)<=budget(t,t.quality[top]))))?low+9:28;
        return;
    }
    U all=0, follow=0, trumps=0, better=0;
    for(int c=0;c<24;c++) if(h[c]) {
        U b=1ULL<<c;
        all|=b;
        if(c/6==t.suit) trumps|=b;
        if(c/6==t.lead) follow|=b;
        if(power(c,t.lead,t.suit)>t.high) better|=b;
    }
    U legal=all;
    bool feed=false;
    if(t.phase==PLAY && t.pos) {
        U req=follow?follow:trumps;
        legal=(req&better)?(req&better):(req?req:all);
        // Trump still takes the trick. Followers must beat the highest led-suit card.
        if((t.unguided&8) && follow && t.high>=12 && t.lead!=t.suit) {
            int top=t.cards[0];
            for(int j=1;j<t.pos;j++) if(t.cards[j]/6==t.lead) top=max(top,t.cards[j]);
            U higher=follow&(~0ULL<<(top+1));
            legal=higher?higher:follow;
        }
        if((t.unguided&4) && !follow && (trumps&better)) legal=1ULL<<(63-__clzll(legal));
        feed=!(legal&better) && t.best==(s^2);
    }
    t.legal=legal;
    if(raw) return;
    int best=-100;
    for(int c=0;c<24;c++) if((legal>>c)&1) {
        int r=c%6, tr=c/6==t.suit;
        int val=t.phase==SEND ? tr*6+r : t.phase==BACK ? -tr*6-r :
            !t.pos ? r*2-tr : (feed && r>=3?6:0)-r;
        if(val>best){best=val; t.rule=c;}
    }
}
extern "C" __global__ void deal(Table* tables,Byte* decks,U seed,int n,int pairsPerDeal,int start,
                              const int* rows,const int* scores,int round,int cap,int padded,float trainingPrior,int unguided){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=padded) return;
    Table& t=tables[i];
    if(i>=n){t.phase=DONE;return;}
    t.seed=seed;
    t.trainingPrior=trainingPrior;
    t.unguided=cap?unguided:0;
    t.cap=cap; t.round=round; t.row=cap?rows[i]:i;
    if(cap) for(int k=0;k<2;k++) t.score[k]=scores[2*t.row+k];
    int id=start+(pairsPerDeal?t.row/2/pairsPerDeal:t.row);
    t.dealer=(id+round)%4; t.seat=(t.dealer+1)%4; t.owner=t.suit=t.best=t.lead=-1;
    Byte deck[48];
    U rng=hash64(seed+id);
    for(int j=0;j<48;j++) deck[j]=j%24;
    for(unsigned j=48;j>1;j--) {
        unsigned a=draw(rng);
        while(a < (0u-j)%j) a=draw(rng);
        int k=a%j;
        Byte temp=deck[j-1]; deck[j-1]=deck[k]; deck[k]=temp;
    }
    for(int j=0;j<48;j++) { decks[48*i+j]=deck[j]; t.hand[j%4][deck[j]]++; }
    prepare(t);
}
__device__ void apply(Table& t, int a, int side) {
    int s=t.seat;
    t.n++;
    if(t.phase==BID) {
        if((s&1)==side && ((t.legal>>28)&1) && (t.legal>>29)) {
            t.chances++; t.bids+=a>28; t.jumps+=a>lowBid(t)+9;
        }
        if(a==28) t.folded[s]=1;
        else { t.price=a-9; t.owner=s; t.auction[t.price-20]=s+1; }
        if(t.cap ? t.n==4 : (t.price && (t.price==50 || t.folded[0]+t.folded[1]+t.folded[2]+t.folded[3]==3))) {
            t.seat=t.owner; t.phase=NAME;
        } else {
            do { t.seat=(t.seat+1)%4; } while(t.folded[t.seat]);
        }
    } else if(t.phase==NAME) {
        t.suit=a-24; t.seat=s^2; t.phase=SEND;
    } else if(t.phase==SEND || t.phase==BACK) {
        t.hand[s][a]--; t.sent[s][a]++;
        if(++t.sentCount==4) {
            for(int c=0;c<24;c++) t.hand[s^2][c]+=t.sent[s][c];
            t.seat=t.owner; t.sentCount=0;
            if(++t.phase==PLAY) for(int j=0;j<4;j++)
                t.meld[j]=meld(t.hand[j],t.suit,t.shown[j])*(t.cap?10:1);
        }
    } else {
        int r=t.tricks[0]+t.tricks[1];
        t.hand[s][a]--; t.used[s][a]++;
        t.path[s][r]=a+1;
        if(!t.pos){ t.lead=a/6; t.leaders[r]=s+1; }
        else if(a/6!=t.lead) {
            t.voids[s][t.lead]=1;
            if(a/6!=t.suit) t.voids[s][t.suit]=1;
        }
        int val=power(a,t.lead,t.suit);
        if(!t.pos || val>t.high) { t.high=val; t.best=s; }
        t.cards[t.pos++]=a; t.seat=(s+1)%4;
        if(t.pos==4) {
            t.seat=t.best;
            int team=t.best%2;
            t.tricks[team]++;
            for(int j=0;j<4;j++) {
                int rank=t.cards[j]%6;
                t.points[team]+=t.cap ? (rank>=4?10:rank>=2?5:0) : int(rank>=3);
            }
            t.pos=0; t.best=t.lead=-1; t.high=0;
            if(r==11) {
                t.points[team]+=t.cap?10:1;
                for(int j=0;j<2;j++)
                    t.finish[j]=t.points[j]+(t.tricks[j]?t.meld[j]+t.meld[j+2]:0);
                int owner=t.owner%2;
                int bid=price(t,t.price);
                if(t.finish[owner]<bid) t.finish[owner]=-bid;
                t.phase=DONE;
            }
        }
    }
    if(t.phase!=DONE) prepare(t);
}

// One row per observer, written only after the last trick. All indexing is
// relative to that observer, including both directions of the private exchange.
extern "C" __global__ void archive_hand(const Table* tables, float* rows, int n) {
    int i=blockIdx.x, s=threadIdx.x/32, lane=threadIdx.x%32;
    if(i>=n) return;
    const Table& t=tables[i];
    float* h=rows+(4*i+s)*256;
    for(int k=lane;k<256;k+=32) h[k]=0;
    __syncwarp();
    if(lane<31 && t.auction[lane])
        h[(t.auction[lane]+3-s)%4]=price(t,20+lane)/1000.f; // zero means pass
    if(lane<4){
        int p=(s+lane)%4;
        h[4+lane]=p==t.dealer;
        h[8+lane]=p==t.owner;
        h[12+lane]=lane==t.suit;
        h[16+lane]=t.meld[p]/300.f;
    }
    if(lane<2){
        int team=(s+lane)%2;
        h[20+lane]=t.points[team]/250.f;
        h[22+lane]=t.finish[team]/1000.f;
        h[24+lane]=t.score[team]/2000.f;
        h[26+lane]=t.tricks[team]/12.f;
        // Only my own packet and my partner's. The other partnership sees
        // zeros. Canonical order hides the sender's internal selection order.
        int p=s^(2*lane), k=32+8*lane;
        for(int c=0;c<24;c++) for(int j=0;j<t.sent[p][c];j++){
            h[k++]=(c/6+1)*.25f; h[k++]=(c%6+1)/6.f;
        }
    }
    if(lane<12){
        h[144+lane]=((t.leaders[lane]+3-s)%4+1)*.25f;
        for(int j=0;j<4;j++){
            int c=t.path[(s+j)%4][lane]-1, k=48+j*24+2*lane;
            h[k]=(c/6+1)*.25f; h[k+1]=(c%6+1)/6.f;
        }
    }
    if(lane<24) for(int j=0;j<4;j++) h[160+24*j+lane]=t.shown[(s+j)%4][lane];
    if(!lane) h[156+(t.seat+4-s)%4]=1; // winner of trick 12
}

// History is stored relative to the observer. No partner targets enter x.
__device__ __forceinline__ void observeRow(const Table& t, float* x, int lane, int mask) {
    for(int j=lane;j<X;j+=32) x[j]=0;
    __syncwarp();
    if(t.phase==DONE) return;
    int s=t.seat, team=s%2;
    bool hide=mask==1 ? team==t.row%2 : mask==2 && int(hash64((t.seed+t.row)^0x778920d38b784ea1ULL)&7)==team;
    if(lane<24){
        int c=lane;
        x[c]=t.hand[s][c]; x[24+c]=t.sent[s][c]; x[48+c]=t.sent[s^2][c];
        int seen=t.hand[s][c];
        for(int j=0;j<4;j++) {
            int p=(s+j)%4;
            x[72+24*j+c]=t.shown[p][c];
            x[168+24*j+c]=t.used[p][c]; seen+=t.used[p][c];
        }
        for(int k=0;k<t.pos;k++) x[264+24*k+c]=(t.cards[k]==c);
        x[336+c]=(t.legal>>c)&1;
        x[408+c]=c/6==t.suit;
        if(t.rule>=0){
            x[360+c]=t.pos && power(c,t.lead,t.suit)>t.high;
            x[384+c]=2-seen;
            int higher=0;
            for(int d=c+1;d/6==c/6;d++){
                higher+=2-t.hand[s][d];
                for(int j=0;j<4;j++) higher-=t.used[j][d];
            }
            x[616+c]=higher*.1f;
        }
    }
    if(lane<31 && t.auction[lane]) {
        int p=(t.auction[lane]-1+4-s)%4;
        if(!hide || p!=2) x[432+4*lane+p]=1;
    }
    if(lane<4) {
        int p=(s+lane)%4;
        x[556+lane]=(hide && lane==2)?0:t.folded[p];
        x[560+lane]=p==t.dealer;
        x[564+lane]=p==t.owner;
        x[568+lane]=lane==t.suit;
        x[578+lane]=t.meld[p]/(t.cap?300.f:30.f);
        if(t.rule>=0) for(int j=0;j<6;j++) x[584+lane]+=t.hand[s][6*lane+j]*.2f;
        if(t.rule>=0 && t.phase<=NAME){
            x[588+lane]=t.potential[lane]/20.f;
            x[592+lane]=(budget(t,t.quality[lane])-price(t,lowBid(t)))*(t.cap?.01f:.1f);
        }
        x[596+lane]=t.best==p;
        for(int j=0;j<4;j++) x[600+lane*4+j]=t.voids[p][j];
        for(int r=0;r<12;r++) {
            int c=int(t.path[p][r])-1;
            if(c>=0){ x[640+lane*24+2*r]=(c/6+1)*.25f; x[641+lane*24+2*r]=(c%6+1)/6.f; }
        }
    }
    if(lane<12 && t.leaders[lane]) x[736+lane]=((t.leaders[lane]+3-s)%4+1)*.25f;
    if(!lane){
        x[572+t.phase]=1; x[577]=price(t,t.price)/(t.cap?1000.f:50.f);
        x[582]=t.points[team]/(t.cap?250.f:25.f); x[583]=t.points[team^1]/(t.cap?250.f:25.f);
        x[748+t.sentCount]=1;
        if(t.pos) x[752+t.lead]=1;
        x[756+t.pos]=1;
        x[760]=t.price>=20;
        x[761]=(t.tricks[team]>0); x[762]=(t.tricks[team^1]>0);
        x[763]=t.tricks[team]/12.f; x[764]=t.tricks[team^1]/12.f;
        x[765]=t.rule==28;
        x[766]=t.rule>28;
        x[767]=1;
        if(t.cap){
            x[765]=t.score[team]/2000.f;
            x[766]=t.score[team^1]/2000.f;
            x[767]=float(t.cap-t.round)/t.cap;
        }
    }
}
extern "C" __global__ void observe(const Table* tables, float *inputs,int n,int mask,int* seats) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x, i=tid/32;
    if(i>=n) return;
    if(tid%32==0) seats[i]=tables[i].seat;
    observeRow(tables[i],inputs+i*X,tid%32,mask);
}

// Four independent warps. Keep scattered feature writes in shared memory
// and write the complete FP16 observation to the GEMM input in one pass.
extern "C" __global__ void observeHalf(const Table* tables, unsigned short* inputs,int n,int mask,int* seats) {
    __shared__ float scratch[4][X];
    int tid=blockIdx.x*blockDim.x+threadIdx.x, i=tid/32, lane=tid%32;
    if(i>=n) return;
    if(!lane) seats[i]=tables[i].seat;
    float* row=scratch[threadIdx.x/32];
    observeRow(tables[i],row,lane,mask);
    __syncwarp();
    for(int j=lane;j<X;j+=32){
        unsigned short bits;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(row[j]));
        inputs[i*X+j]=bits;
    }
}
// Shared between sampling and loss. Greedy play starts near the fixed rules policy.
__device__ int indexOf(int a,int shift){return a>28?a-shift:a;}
__device__ float bias(int a,int shift,int rule,float prior,bool house) {
    if(rule<0) return 0.f;
    float bonus=a==rule?prior:0.f;
    int skipped=a-shift-29;
    // Keep every jump reachable with bounded logits in the house auction.
    return bonus-(a>28?.80f*(house?min(7,skipped):skipped):0.f);
}
__device__ float adjust(float y){return 5.f*tanhf(y*.2f);}
__device__ float logit(const float *y,int a,int shift,int rule,float prior,bool house) {
    return adjust(y[indexOf(a,shift)])+bias(a,shift,rule,prior,house);
}
__device__ float priorCount(int own,int k){
    int left=2-own;
    // Compute P(k copies in a uniform sample of 12/36), by conditioning the 0..2 unknown copies.
    if(left==2) return k==0?24.f*23/(36*35):k==1?2.f*12*24/(36*35):12.f*11/(36*35);
    if(left==1) return k==0?2.f/3:k==1?1.f/3:0.f;
    return k==0?1.f:0.f;
}
__device__ float belief(const float *y,int c,int own,int phase,int target,float *gradient,float weight,float *expected){
    float ex[3],total=0,top=-1.e20f;
    for(int k=0;k<3;k++) top=fmaxf(top,y[64+3*c+k]);
    for(int k=0;k<3;k++){
        float p=phase<=NAME?priorCount(own,k):1.f;
        ex[k]=p*expf(y[64+3*c+k]-top);total+=ex[k];
    }
    total=fmaxf(total,1.e-30f);
    if(gradient) for(int k=0;k<3;k++)
        gradient[64+3*c+k]=weight*(ex[k]/total-(target==k));
    if(expected) *expected=(ex[1]+2*ex[2])/total;
    return -logf(fmaxf(1.e-30f,ex[target]/total));
}
// 0 sampled self play, 1 rules, 2 varied raises, 3 neural opponent, 4 rules-only parity.
// 5,6 use two distinct teammates in swapped order against the same rules opponent.
template<bool compact>
__device__ __forceinline__ void advanceRow(Table* tables,const float* policy,const float* opponent,
        Record* records,int* traces,float* estimates,int* counters,float* diagnostic,
        int n,int step,int mode,float prior,float otherPrior,int audit,int start,int guided,
        const unsigned short* logits,const unsigned short* bias16,const int* packed=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Table& t=tables[i];
    if(t.phase==DONE) return;
    int s=t.seat, side=t.row&1, team=s%2;
    bool duel=mode==3 || mode==7;
    bool enemy=mode!=0 && team!=side, bot=mode==4 || (enemy && !duel);
    int shift=t.phase==BID?lowBid(t)-20:0;
    // Mode 7 compares sampled policies on shared random draws in both orientations.
    int drawRow=mode==7 ? t.row/2+start : t.row+2*start;
    U rng=hash64(t.seed ^ (U(drawRow)<<12) ^ step ^ 0x8d02b1594379abcaULL);
    bool second=(enemy && duel) || (mode==5 && s>=2) || (mode==6 && s<2);
    // Modes 64..127 assign a policy separately to each seat and phase vs rules.
    if(mode>=64) {
        int stage=t.phase==BID ? 0 : (t.phase==PLAY ? 2 : 1);
        second=(mode>>(stage+(s>=2?3:0)))&1;
    }
    const float* y=compact?nullptr:(second?opponent:policy)+i*Y;
    // A captured hand can be reused with a different bonus on every training batch.
    float scale=mode==0?t.trainingPrior:(second?otherPrior:prior);
    if(guided && !bot && t.rule>=0){
        if(t.phase==SEND || t.phase==BACK) t.rule=exchangeChoice(t);
        if(t.phase==BID){
            int q=0;
            for(int k=0;k<4;k++) q=max(q,t.quality[k]);
            int low=lowBid(t);
            // One raise, only over an opponent. 275, 300, 325 need strengths 11, 16, 21.
            t.rule=(!t.n || (low<=50 && t.owner!=(s^2) && price(t,low)<=220+5*q))?low+9:28;
        }
    }
    int a=t.rule;
    float total=0,chosen=0;
    if(!bot) {
        float peak=-1.e30f;
        for(U bits=t.legal;bits;bits&=bits-1) {
            int j=__ffsll(bits)-1;
            float z;
            if(compact) {
                // Reproduce the FP16 bias add before promotion. Only legal
                // actions consume logits. A forced final trick has log P = 0.
                int k=indexOf(j,shift);
                float v=0;
                if(step<57) {
                    unsigned short h;
                    int row=packed?packed[i]:i;
                    asm("add.rn.f16 %0, %1, %2;" : "=h"(h) : "h"(logits[80*row+k]), "h"(bias16[k]));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
                }
                z=adjust(v);
            } else z=logit(y,j,shift,t.rule,scale,t.cap!=0);
            if(mode==0) total+=expf(z);
            float score=(mode==0 || mode==7)?z-logf(-logf(uniform(rng))):z;
            if(score>peak){peak=score; a=j; chosen=z;}
        }
    } else if(mode==2 && t.phase==BID && a>28) {
        // An opponent able to jump with strong meld. Varies by deal, seat and action.
        int q=0;
        for(int k=0;k<4;k++) q=max(q,t.quality[k]);
        int room=min(4,(budget(t,q)-price(t,lowBid(t)))/(t.cap?25:1));
        if(room>0) a=min(59,a+int(draw(rng)%(room+1)));
    }
    // Contract diagnostics only. Both orders play the same scripted auction.
    if(mode>=8 && mode<24){
        if(t.phase==BID) a=t.n<=(mode-8)%4 ? 29+t.n : 28;
        if(mode>=12 && mode<16 && t.phase==BACK){
            for(int c=0;c<24;c++) if(t.sent[s^2][c]>t.sent[s][c]){a=c;break;}
        }
        if(mode>=16 && (t.phase==BACK || (mode>=20 && t.phase==SEND))) a=exchangeChoice(t);
    }
    if(a<0 || a>=60 || !((t.legal>>a)&1)) { atomicAdd(counters+1,1); return; }
    if(mode==0 || audit) {
        Record& r=records[step*n+i];
        r.legal=t.legal; r.team=team; r.action=a; r.phase=t.phase;
        r.shift=shift; r.rule=t.rule; r.oldlog=mode==0?chosen-logf(total):0;
        U target=0;
        if(t.rule>=0) for(int c=0;c<24;c++) target|=U(t.hand[s^2][c])<<(2*c);
        r.partner=target;
    }
    if(mode!=0 || audit) traces[i*LIMIT+step]=a;
    if(mode && !bot && t.rule>=0 && (i<2 || (t.phase==BID && !enemy))) {
        float ce=0,base=0;
        for(int c=0;c<24;c++){
            int k=t.hand[s^2][c], own=t.hand[s][c];
            ce+=belief(y,c,own,t.phase,k,nullptr,0,i<2?estimates+(i*LIMIT+step)*24+c:nullptr);
            if(t.phase==BID) base-=logf(priorCount(own,k));
        }
        if(t.phase==BID && !enemy) {
            diagnostic[i*3]+=ce/24; diagnostic[i*3+1]+=base/24; diagnostic[i*3+2]+=1;
        }
    }
    apply(t,a,side);
    if(t.phase==DONE) atomicAdd(counters,1);
}
extern "C" __global__ void advance(Table* tables,const float* policy,const float* opponent,
        Record* records,int* traces,float* estimates,int* counters,float* diagnostic,
        int n,int step,int mode,float prior,float otherPrior,int audit,int start,int guided) {
    advanceRow<false>(tables,policy,opponent,records,traces,estimates,counters,diagnostic,
                     n,step,mode,prior,otherPrior,audit,start,guided,nullptr,nullptr);
}
extern "C" __global__ void advanceRaw(Table* tables,const unsigned short* logits,
        const unsigned short* bias16,Record* records,int* counters,int n,int step) {
    advanceRow<true>(tables,nullptr,nullptr,records,nullptr,nullptr,counters,nullptr,
                     n,step,0,0,0,0,0,0,logits,bias16);
}
// Use the original row throughout compaction. Rotate the first guest for
// each dealer, then cycle through all three possible second seats. With two
// guests this covers partners as well as opponents. Zero denotes a learner.
__device__ int guestSlot(int row,int seat,int guests) {
    int offset=(seat+4-((row>>2)&3))&3;
    int slot=offset==0 ? 1 : 2+(offset+2-(row>>4)%3)%3;
    return slot<=guests ? slot : 0;
}
// One row per acting policy. Original observations stay in table order for
// the learner. Only policy inference is packed, never card state or RNG.
extern "C" __global__ void packActors(const Table* tables,const uint4* inputs,
        uint4* packed,int* keys,int* index,int* counts,int* overflow,
        int n,int guests,int home,int away){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(i>=n || tables[i].phase==DONE) return;
    int seat=tables[i].seat;
    int slot=guestSlot(tables[i].row,seat,guests);
    int row=lane?0:atomicAdd(counts+slot,1);
    row=__shfl_sync(0xffffffff,row,0);
    if(row>=(slot?away:home)){
        // Keep the speculative pass in bounds. The caller replays this
        // entire hand with the dense graph before collecting any samples.
        if(!lane){atomicExch(overflow,1);index[i]=0;}
        return;
    }
    int dst=row+(slot?home+(slot-1)*away:0);
    if(!lane){keys[dst]=4*i+seat;index[i]=row;}
    for(int k=lane;k<X/8;k+=32) packed[dst*(X/8)+k]=inputs[i*(X/8)+k];
}
// Pick a partnership once per match. Bit 2 balances both teams for each
// opening dealer, even as completed matches leave the rollout.
extern "C" __global__ void advancePool(Table* tables,const unsigned short* logits,
        const unsigned short* bias16,const unsigned short* rival,const unsigned short* rivalBias,
        const unsigned short* second,const unsigned short* secondBias,
        const unsigned short* third,const unsigned short* thirdBias,
        Record* records,int* counters,int n,int step,int guests,const int* packed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || tables[i].phase==DONE) return;
    int slot=guests ? guestSlot(tables[i].row,tables[i].seat,guests)
                    : (tables[i].seat&1)!=((tables[i].row>>2)&1);
    if(slot==1){logits=rival; bias16=rivalBias;}
    if(slot==2){logits=second; bias16=secondBias;}
    if(slot==3){logits=third; bias16=thirdBias;}
    advanceRow<true>(tables,nullptr,nullptr,records,nullptr,nullptr,counters,nullptr,
                     n,step,0,0,0,0,0,0,logits,bias16,packed);
}
// Columns are final scores, counts, auction audit, points and public meld.
extern "C" __global__ void summarize(const Table* tables,int *result,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    const Table& t=tables[i];
    int *r=result+i*16;
    r[0]=t.finish[0];r[1]=t.finish[1];r[2]=t.n;r[3]=t.bids;r[4]=t.chances;r[5]=t.jumps;
    r[6]=t.owner%2==t.row%2; r[7]=r[6] && t.finish[t.row%2]>=0;
    r[8]=t.points[0];r[9]=t.points[1];
    for(int j=0;j<4;j++) r[10+j]=t.meld[j];
    r[14]=price(t,t.price);r[15]=t.suit;
}
__device__ int sampleTurn(int i, int n, int strata, int len, U seed) {
    // Balanced deal coverage. Within each stratum choose a random decision.
    int id=i%n;
    U rng=hash64(seed ^ U(i) ^ 0x50d8a543c3920da9ULL);
    int offset=hash64(seed+id)%strata;
    int stratum=(offset+i/n)%strata;
    int turn=int((stratum+uniform(rng))*len/strata);
    return min(turn,len-1);
}
extern "C" __global__ void choose(const Table* tables,int *indices,U seed,int n,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count) return;
    indices[i]=sampleTurn(i,n,count/n,tables[i%n].n,seed)*n+i%n;
}
// One warp copies a sampled FP16 observation, record, and its history address.
extern "C" __global__ void collectMatch(const int* ids,const uint4* xs,const Record* records,
        const int* seats,uint4* states,Record* actions,int* origins,int* keys,
        U seed,int n,int stride,int samples,int turn,int guests) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(i>=n*samples) return;
    int row=i%n;
    int src=sampleTurn(i,n,samples,61,seed)*stride+row;
    if(guests){
        // Sample four strata of learner decisions only. Never backpropagate
        // a guest action, including when finished tables have been compacted.
        int id=ids[row];
        unsigned low=__ballot_sync(0xffffffff,!guestSlot(id,seats[lane*stride+row],guests));
        unsigned high=__ballot_sync(0xffffffff,lane<29 && !guestSlot(id,seats[(lane+32)*stride+row],guests));
        int k=sampleTurn(i,n,samples,__popc(low)+__popc(high),seed);
        int offset=k<__popc(low)?0:32;
        if(offset) k-=__popc(low);
        unsigned bits=offset?high:low;
        for(;k>0;k--) bits&=bits-1;
        src=(offset+__ffs(bits)-1)*stride+row;
    }
    for(int j=lane;j<X/8;j+=32) states[i*(X/8)+j]=xs[src*(X/8)+j];
    if(!lane) {
        actions[i]=records[src];
        origins[i]=ids[row];
        keys[i]=(4*ids[row]+seats[src])*64+turn;
    }
}
// Preserve compact row order. The prefix sum is also the next batch size.
extern "C" __global__ void settleMatch(const int* info,const int* ids,int* scores,
        int* result,int* remaining,int n,int target,int floor,int floorEnds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    int id=ids[i];
    info+=i*16; scores+=2*id; result+=9*id;
    for(int k=0;k<2;k++) result[k]=scores[k]=max(floor,scores[k]+info[k]);
    result[2]++;
    for(int k=3;k<8;k++) result[k]+=info[k];
    int owner=(id&1)^(1-info[6]);
    int winner=(info[owner]>=info[14] && scores[owner]>=target)?owner:-1;
    if(floorEnds && scores[owner]<=floor) winner=1-owner;
    result[8]=winner;
    remaining[i]=winner<0;
}
extern "C" __global__ void compactMatch(const int* ids,const int* prefix,int* next,int* live,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    if(!i) live[2]=prefix[n-1];
    if(prefix[i]>(i?prefix[i-1]:0)) next[prefix[i]-1]=ids[i];
}
extern "C" __global__ void gradient(const Table* tables,const Record *records,const int* indices,
        const float* x,const float* y,float* g,float* stats,int n,int count,float prior,
        float aux,float entropy,float valueScale,float winWeight,const float* outcomes,float bidAnchor){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count) return;
    const Record& r=records[indices[i]];
    float reward;
    if(n==0) reward=outcomes[2*indices[i]+r.team];
    else {
        const Table& t=tables[indices[i]%n];
        reward=(t.finish[r.team]-t.finish[1-r.team])*valueScale;
        reward=(1.f-winWeight)*reward+winWeight*.65f*((reward>0)-(reward<0));
    }
    g+=i*Y; y+=i*Y; x+=i*X;
    float adv=reward-y[60],sum=0,mean=0,chosen=0;
    for(U b=r.legal;b;b&=b-1) {
        int a=__ffsll(b)-1;
        float z=logit(y,a,r.shift,r.rule,prior,n==0);
        float v=expf(z); sum+=v; mean+=v*z;
        if(a==r.action) chosen=z;
    }
    mean/=sum;
    float logp=chosen-logf(sum);
    float ratio=expf(logp-r.oldlog);
    float pg=((adv>0 && ratio>1.2f)||(adv<0 && ratio<.8f))?0:adv*ratio;
    for(U b=r.legal;b;b&=b-1){
        int a=__ffsll(b)-1;
        int k=indexOf(a,r.shift);
        float f=adjust(y[k]),z=f+bias(a,r.shift,r.rule,prior,n==0);
        float p=expf(z)/sum;
        float anchor=r.rule>=0 && r.phase==BID ? bidAnchor*(p-(a==r.rule)) : 0.f;
        g[k]=(pg*(p-(a==r.action))+entropy*p*(z-mean)+anchor)*(1-f*f*.04f)/count;
    }
    g[60]=-.5f*adv/count;
    float loss=0;
    if(r.rule>=0) for(int c=0;c<24;c++)
        loss+=belief(y,c,int(x[c]),r.phase,(r.partner>>(2*c))&3,g,aux/(24*count),nullptr);
    stats[4*i]=-adv*logp;
    stats[4*i+1]=adv*adv;
    stats[4*i+2]=loss/24;
    stats[4*i+3]=logf(sum)-mean;
}
