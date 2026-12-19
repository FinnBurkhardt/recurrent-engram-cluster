// One engram, lambda=0. Build with g++ -O3 -std=c++17 -fopenmp.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>
#include <cassert>
using namespace std;
constexpr int N=100,A=20,K=100,cycles=8,seeds=32;
constexpr double dt=.05, target=8., gain=6., drive=.55;
constexpr int pulse=120, period=1600, warm=800;
using Vec=array<double,N>;
struct Net {
    mt19937 gen,noise;
    normal_distribution<double> gaussian;
    array<vector<int>,2*N> row;
    array<int,N> out{},cap{},first{};
    Vec r{},ca{},budget{},eta{},phase{};
    double lambda=0, pruning_threshold=0, recovery_tau=1, axonal_deadband=0;
    Vec axonal_budget{};
    array<int,N> axonal_cap{};
    bool recovering=false;
    Vec local{},offset{};
    array<int,N> left{},shift{};
    Net(int seed):gen(seed),noise(seed+100000){
        r.fill(1); ca.fill(1); budget.fill(K); axonal_budget.fill(K); cap.fill(K); out.fill(K);
        vector<int> stubs;
        for(int i=0;i<N;i++){
            first[i]=gen()%2; phase[i]=generate_canonical<double,32>(gen);
            stubs.insert(stubs.end(),K,i);
        }
        shuffle(stubs.begin(),stubs.end(),gen);
        for(int k=0;k<N*K;k++) if(stubs[k]==k/K){
            int q;
            do q=pick(N*K); while(q/K==k/K||stubs[q]==k/K);
            swap(stubs[k],stubs[q]);
        }
        for(int k=0;k<N*K;k++) row[k/(K/2)].push_back(stubs[k]);
    }
    int pick(int n){return uniform_int_distribution<int>(0,n-1)(gen);}
    void step(int stimulated,bool stochastic=true,int start=0){
        Vec next;
        double mean=accumulate(r.begin(),r.end(),0.)/N;
        for(int i=0;i<N;i++){
            double syn=0;
            for(int j:row[2*i]) syn+=r[j];
            double branch0=syn;
            for(int j:row[2*i+1]) syn+=r[j];
            // Half the difference of two normalized branch drives. Equal
            // external and inhibitory inputs cancel in the local deviation.
            if(lambda) local[i]+=(1-exp(-dt/(recovering?recovery_tau:1.)))*(.8*(2*branch0-syn)/K-local[i]);
            if(stochastic) eta[i]=exp(-dt/.2)*eta[i]+.025*sqrt(1-exp(-2*dt/.2))*gaussian(noise);
            double f=max(0.,1.+.8*(syn/K-1.)-.65*(mean-1.)+(i>=start&&i<start+stimulated?drive:0.)+(stochastic?eta[i]:0.));
            next[i]=r[i]+(1-exp(-dt/.07))*(f-r[i]);
            ca[i]+=(1-exp(-dt/1.))*(next[i]-ca[i]);
        }
        r=next;
    }
    int limit(int b)const{return b%2?cap[b/2]-left[b/2]:left[b/2];}
    struct Events {
        array<array<int,N>,2*N> axonal{}, dendritic{}, formed{};
        array<int,2*N> vacant{};
        array<int,N> free_axons{};
    };
    void erase_at(int b,int k){
        auto &v=row[b]; --out[v[k]]; v[k]=v.back(); v.pop_back();
    }
    array<double,16> update(Events *events=nullptr){
        array<double,16> x{};
        for(int i=0;i<N;i++){
            budget[i]=max(0.,budget[i]+dt*gain*(1-ca[i]));
            // Both element types integrate the same somatic error. At lambda=0 split dendrites
            // equally, assigning the odd site to a randomly chosen branch.
            cap[i]=int(budget[i]+phase[i]);
            offset[i]=clamp(offset[i]-.5*dt*gain*lambda*local[i],-.5*budget[i],.5*budget[i]);
            // Complementary rounding preserves the total and the original odd-site tie break.
#ifdef DIRECT_ROUNDING
            left[i]=clamp(int(.5*cap[i]+offset[i]+(first[i]==0?.75:.25)),0,cap[i]);
#else
            // Move a whole site only after a full site of local growth error
            // has accumulated. A reversal requires a full site in reverse.
            shift[i]+=int(offset[i]-shift[i]);
            left[i]=clamp((cap[i]+(first[i]==0))/2+shift[i],0,cap[i]);
#endif
            if(axonal_deadband){
                double error=1-ca[i];
                axonal_budget[i]=max(0.,axonal_budget[i]+dt*gain*(max(0.,error)+min(0.,error+axonal_deadband)));
            }
            axonal_cap[i]=axonal_deadband?int(axonal_budget[i]+phase[i]):cap[i];
            while(out[i]>axonal_cap[i]){
                int k=pick(out[i]); bool done=false;
                for(int b=0;b<2*N&&!done;b++) for(int q=0;q<int(row[b].size());q++)
                    if(row[b][q]==i && k--==0){if(events)++events->axonal[b][i];erase_at(b,q);done=true;break;}
                assert(done);
            }
        }
        vector<int> ax,sp;
        for(int b=0;b<2*N;b++){
            double effective=ca[b/2]+(b%2?-1:1)*lambda*local[b/2];
            while(int(row[b].size())>limit(b) &&
                  (!pruning_threshold || effective>pruning_threshold)){
                int k=pick(row[b].size());
                if(events)++events->dendritic[b][row[b][k]];
                erase_at(b,k);
            }
            int free=max(0,limit(b)-int(row[b].size()));
            if(events)events->vacant[b]=free;
            sp.insert(sp.end(),free,b);
        }
        for(int i=0;i<N;i++) ax.insert(ax.end(),axonal_cap[i]-out[i],i);
        if(events)for(int j:ax)++events->free_axons[j];
        assert(pruning_threshold || axonal_deadband || ax.size()==sp.size());
        for(int i:ax) x[2+(i>=A)]++;
        for(int b:sp) x[4+(b/2>=A)]++;
        shuffle(ax.begin(),ax.end(),gen); shuffle(sp.begin(),sp.end(),gen);
        for(int i:ax){
            int k=int(sp.size())-1;
            while(k>=0 && sp[k]/2==i) --k;
            if(k<0) continue;
            if(events)++events->formed[sp[k]][i];
            row[sp[k]].push_back(i); out[i]++; sp[k]=sp.back();sp.pop_back();
        }
        for(int i=0;i<N;i++){
            int g=i>=A;
            x[g]+=target*r[i]; x[6+g]+=axonal_cap[i]-out[i]; x[10+g]+=out[i];
            for(int b:{2*i,2*i+1}){
                assert(pruning_threshold || int(row[b].size())<=limit(b));
                x[8+g]+=max(0,limit(b)-int(row[b].size())); x[12+g]+=row[b].size();
                for(int j:row[b]){
                    assert(i!=j);
                    if(!g) x[14+(j>=A)]++;
                }
            }
        }
        for(int k=0;k<14;k++) x[k]/=k%2?N-A:A;
        x[14]/=A*(A-1); x[15]/=A*(N-A);
        return x;
    }
    double probe()const{
        auto base=*this,cu=*this;
        for(int t=0;t<100;t++){base.step(0,false);cu.step(A/2,false);}
        double delta=0;
        for(int i=A/2;i<N;i++) delta+=target*(cu.r[i]-base.r[i])*(i<A?2./A:-1./(N-A));
        return delta;
    }
};
#ifndef GALLINARO_LIBRARY
int main(){
    vector<string> results(2*seeds);
    #pragma omp parallel for schedule(dynamic)
    for(int s=0;s<2*seeds;s++){
        int trained=s%2,seed=61000+s/2;
        Net n(seed); ostringstream log;
        for(int t=-warm;t<cycles*period;t++){
            n.step(trained&&t>=0&&t%period<pulse?A:0);
            auto x=n.update();
            if(t>=-100){
                log<<seed<<','<<trained<<','<<(t+1)*dt;
                for(double v:x)log<<','<<v;
                log<<',';
                if((t+1)%period==0)log<<n.probe();else log<<"nan";
                log<<'\n';
            }
        }
        results[s]=log.str();
    }
    cout<<"seed,trained,time,rateA,rateB,axA,axB,spA,spB,leftAxA,leftAxB,leftSpA,leftSpB,outA,outB,inA,inB,within,across,recall\n";
    for(auto &s:results)cout<<s;
}
#endif
