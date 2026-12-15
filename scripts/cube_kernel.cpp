// Each row of pos is a random permutation assigning coordinates to positions.
// dir assigns pair positions to the q cube bits, q means frozen.
// Return the squared norm left after fitting intercept and main effects.
// No additive function need be evaluated: all its values lie in this span.
#include <cstdint>
#include <algorithm>
extern "C" void project(int n, int d, int k, int q, const int16_t* pos,
                        const int8_t* dir, int random, double* out) {
    int V=1<<q;
    int8_t row[1024], bit[1024];
    for(int m=0;m<n;++m) {
        int totals[7][4]={}, squares[4]={};
        for(int v=0;v<V;++v) {
            for(int i=0;i<k;++i) {
                int flip=(v>>dir[i])&1;
                bit[i]=1-flip; bit[i+k]=flip;
            }
            std::fill(bit+2*k,bit+d,0);
            int h=0;
            for(int i=0;i<8;i++) h+=bit[pos[i]];
            for(int i=0;i<d/2;i++) row[i]=bit[pos[2*i]]-bit[pos[2*i+1]];
            int y[4]={0,0,0,int(h>=4)};
            for(int j=0;j<d/4;j++) y[0]+=row[2*j]*row[2*j+1];
            for(int j=0;j<10;j++) y[1]+=row[2*j]*row[2*j+1];
            for(int j=0;j<d/6;j++) y[2]+=row[3*j]*row[3*j+1]*row[3*j+2];
            for(int a=0;a<4;a++) {
                squares[a]+=y[a]*y[a]; totals[0][a]+=y[a];
                for(int j=0;j<q;j++) totals[j+1][a]+=(1-2*((v>>j)&1))*y[a];
            }
        }
        for(int a=0;a<4;a++) {
            double s=squares[a];
            for(int j=0;j<=q;++j) s-=double(totals[j][a])*totals[j][a]/V;
            *out++=s;
        }
        pos+=d;
        if(random) dir+=k;
    }
}
