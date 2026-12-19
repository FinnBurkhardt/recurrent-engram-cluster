#define OVERLAP_LIBRARY
#include "gallinaro_overlap.cpp"
#include <iomanip>
constexpr int shuffles=256;
void branches(ostream &log,const Net &n,int seed,int order,int pair,double polarization=-1){
    // Frozen recurrent drive, with and without a cue. Reassigning contacts
    // between linear branches leaves somatic rates and feedback unchanged.
    Net rest=n,a=n,b=n;
    for(int t=0;t<100;t++){rest.step(0,false);a.step(10,false);b.step(10,false,20);}
    for(int i=15;i<20;i++){
        mt19937 rng(seed*10000+order*1000+pair*10+i);
        auto donors=n.row[2*i]; int l=donors.size();
        donors.insert(donors.end(),n.row[2*i+1].begin(),n.row[2*i+1].end());
        array<double,5> actual{},null{};
        for(int s=0;s<=shuffles;s++){
            if(s)shuffle(donors.begin(),donors.end(),rng);
            double da=0,db=0,structural=0;
            for(int k=0;k<int(donors.size());k++){
                int j=donors[k],sign=k<l?1:-1;
                da+=sign*(a.r[j]-rest.r[j]);db+=sign*(b.r[j]-rest.r[j]);
                structural+=sign*((group(j)==0)-(group(j)==1));
            }
            da*=1.6/K;db*=1.6/K;
            array<double,5> v={da,db,double(da*db<0),abs(da-db),abs(structural)};
            if(!s)actual=v;
            else for(int z=0;z<5;z++)null[z]+=v[z]/shuffles;
        }
        if(polarization>=0)log<<polarization<<",";
        log<<seed<<','<<order<<','<<n.lambda<<','<<pair<<','<<i<<','<<l<<','<<donors.size()-l<<','<<n.offset[i];
        for(auto v:actual)log<<','<<v;
        for(auto v:null)log<<','<<v;
        if(polarization>=0){
            for(int g:{0,1}) for(int b:{2*i,2*i+1})
                log<<","<<count_if(n.row[b].begin(),n.row[b].end(),[g](int j){return group(j)==g;});
        }
        log<<'\n';
    }
}
#ifndef BRANCH_LIBRARY
int main(){
    vector<string> records(seeds*10),cells(seeds*10);
    #pragma omp parallel for schedule(dynamic)
    for(int s=0;s<int(records.size());s++){
        int seed=61000+s%seeds,order=(s/seeds)%2,level=s/(2*seeds);
        Net n(seed);ostringstream log,cell;cell<<setprecision(10);
        for(int t=-warm;t<2*cycles*period;t++){
            if(t==0)n.lambda=level*.25; // identical equilibrated starting state
            bool active=t>=0&&t%period<pulse;
            n.step(active?20:0,true,active?15*((t/period+order)%2):0);
            n.update();
            if((t+1)%(2*period)==0){
                int pair=(t+1)/(2*period);
                log<<seed<<','<<order<<','<<level*.25<<','<<pair;
                record(log,n,t+1);log<<'\n';
                branches(cell,n,seed,order,pair);
            }
        }
        records[s]=log.str();cells[s]=cell.str();
    }
    ofstream out("network.csv"),cell("shared.csv");
    if(!out||!cell)return 1;
    out<<"seed,order,lambda,pair";
    for(char i:string("ABSG"))for(char j:string("ABSG"))out<<','<<i<<j;
    for(string p:{"rate","cueA","cueB"})for(char g:string("ABSG"))out<<','<<p<<g;
    out<<'\n';
    cell<<"seed,order,lambda,pair,cell,left,right,offset,dA,dB,opposite,contrast,structural,nullA,nullB,nullOpposite,nullContrast,nullStructural\n";
    for(auto &s:records)out<<s;
    for(auto &s:cells)cell<<s;
}
#endif
