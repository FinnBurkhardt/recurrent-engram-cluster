#define BRANCH_LIBRARY
#include "gallinaro_branches.cpp"

// p sets the fraction (1+p)/2 of A-only contacts on branch 1
// and B-only contacts on branch 2, once, immediately after warm-up.
void polarize(Net& n,int seed,double p){
    assert(p>=0 && p<=1);
    for(int i=15;i<20;i++){
        mt19937 rng(seed*100+i);
        auto &l=n.row[2*i],&r=n.row[2*i+1];
        int nl=l.size(),nr=r.size();
        auto before=l;before.insert(before.end(),r.begin(),r.end());
        array<vector<int>,3> groups;
        for(int j:before)groups[min(2,group(j))].push_back(j);
        l.clear();r.clear();
        for(int g=0;g<3;g++){
            auto &v=groups[g];
            shuffle(v.begin(),v.end(),rng);
            double want=g==2?nl-int(l.size()):v.size()*(1+(g==0?p:-p))/2;
            int k=int(floor(want+.5));
            if(want-floor(want)==.5 && (rng()%2))--k;
            if(k<0||k>int(v.size()))throw runtime_error("Polarization incompatible with branch counts");
            assert(abs(k-want)<=.500001);
            l.insert(l.end(),v.begin(),v.begin()+k);
            r.insert(r.end(),v.begin()+k,v.end());
        }
        shuffle(l.begin(),l.end(),rng);shuffle(r.begin(),r.end(),rng);
        assert(int(l.size())==nl && int(r.size())==nr);
        auto after=l;after.insert(after.end(),r.begin(),r.end());
        sort(before.begin(),before.end());sort(after.begin(),after.end());
        assert(before==after);
    }
}
#ifndef POLARIZATION_LIBRARY
int main(){
    vector<string> records(seeds*50),cells(seeds*50);
    #pragma omp parallel for schedule(dynamic)
    for(int s=0;s<int(records.size());s++){
        int seed=61000+s%seeds,order=(s/seeds)%2,level=s/(2*seeds)%5;
        double p=(s/(10*seeds))*.25;
        Net n(seed);ostringstream log,cell;cell<<setprecision(10);
        for(int t=-warm;t<2*cycles*period;t++){
            bool active=t>=0&&t%period<pulse;
            n.step(active?20:0,true,active?15*((t/period+order)%2):0);
            n.update();
            if(t==-1){polarize(n,seed,p);n.lambda=level*.25;}
            if((t+1)%(2*period)==0){
                int pair=(t+1)/(2*period);
                log<<p<<','<<seed<<','<<order<<','<<level*.25<<','<<pair;
                record(log,n,t+1);log<<'\n';
                branches(cell,n,seed,order,pair,p);
            }
        }
        records[s]=log.str();cells[s]=cell.str();
        if(s%64==0)cerr<<"Started block through index "<<s<<'\n';
    }
    ofstream out("network.csv"),cell("shared.csv");
    if(!out||!cell)return 1;
    out<<"p,seed,order,lambda,pair";
    for(char i:string("ABSG"))for(char j:string("ABSG"))out<<','<<i<<j;
    for(string p:{"rate","cueA","cueB"})for(char g:string("ABSG"))out<<','<<p<<g;
    out<<'\n';
    cell<<"p,seed,order,lambda,pair,cell,left,right,offset,dA,dB,opposite,contrast,structural,nullA,nullB,nullOpposite,nullContrast,nullStructural,A1,A2,B1,B2\n";
    for(auto &s:records)out<<s;
    for(auto &s:cells)cell<<s;
    return 0;
}

#endif
