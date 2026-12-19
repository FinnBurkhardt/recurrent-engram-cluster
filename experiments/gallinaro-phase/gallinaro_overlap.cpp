// Alternate two contiguous 20-cell ensembles sharing cells 15..19.
#define GALLINARO_LIBRARY
#include "gallinaro_baseline.cpp"
constexpr int sizeG[]={15,15,5,65};
int group(int i){return i<15?0:i<20?2:i<35?1:3;}
void record(ostream &log,const Net &n,int tick){
    int edges[4][4]={};
    double rate[4]={};
    for(int i=0;i<N;i++){
        rate[group(i)]+=target*n.r[i];
        for(int b:{2*i,2*i+1})for(int j:n.row[b])edges[group(j)][group(i)]++;
    }
    for(auto &src:edges)for(int e:src) log<<','<<e;
    for(int g=0;g<4;g++)log<<','<<rate[g]/sizeG[g];
    if(tick%period){for(int k=0;k<8;k++)log<<",nan";return;}
    // 10 exclusive cells cued. No shared cells stimulated or counted as held-out.
    for(int start:{0,20}){
        Net cu=n,base=n;
        for(int t=0;t<100;t++){cu.step(10,false,start);base.step(0,false);}
        double response[4]={};
        for(int i=0;i<N;i++) if(i<start||i>=start+10)
            response[group(i)]+=target*(cu.r[i]-base.r[i]);
        for(int g=0;g<4;g++)log<<','<<response[g]/(sizeG[g]-(g==group(start)?10:0));
    }
}
#ifndef OVERLAP_LIBRARY
int main(){
    vector<string> results(3*seeds);
    #pragma omp parallel for schedule(dynamic)
    for(int s=0;s<3*seeds;s++){
        int arm=s%3,seed=61000+s/3;
        Net n(seed);ostringstream log;
        for(int t=-warm;t<2*cycles*period;t++){
            bool active=arm&&t>=0&&t%period<pulse;
            n.step(active?20:0,true,active?15*((t/period+arm-1)%2):0);
            n.update();
            if(t>=-100&&(t+1)%10==0){
                log<<seed<<','<<arm<<','<<(t+1)*dt;
                record(log,n,t+1);log<<'\n';
            }
        }
        results[s]=log.str();
    }
    cout<<"seed,arm,time";
    for(char i:string("ABSG"))for(char j:string("ABSG"))cout<<','<<i<<j;
    for(string p:{"rate","cueA","cueB"})for(char g:string("ABSG"))cout<<','<<p<<g;
    cout<<'\n';
    for(auto &s:results)cout<<s;
}
#endif
