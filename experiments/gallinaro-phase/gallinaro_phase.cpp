#define POLARIZATION_LIBRARY
#include "gallinaro_polarization.cpp"

constexpr double thresholds[]={1,1.15,1.25,1.35,1.45,1.5,1.55,1.65};
constexpr double timescales[]={.5,1,2,4,8,16,32,64};
int main(int argc,char** argv){
    if(argc!=4){cerr<<"Usage: phase TASK SEEDS PAIRS\n";return 1;}
    int task=stoi(argv[1]), count=stoi(argv[2]), pairs=stoi(argv[3]);
    if(task<0||task>=128||count<1||count>32||pairs<1||pairs>20)return 1;
    bool switched=task>=64;
    double threshold=thresholds[(task%64)/8], tau=timescales[task%8];
    vector<string> network(2*count), shared(2*count);
    #pragma omp parallel for schedule(dynamic)
    for(int s=0;s<2*count;s++){
        int seed=61000+s%count,order=s/count;
        Net n(seed);
        ostringstream log,cell;
        for(int t=-warm;t<2*pairs*period;t++){
            bool active=t>=0&&t%period<pulse;
            n.recovering=!active||!switched;
            n.step(active?20:0,true,active?15*((t/period+order)%2):0);
            auto state=n.update();
            if(t==-1){
                polarize(n,seed,0);
                n.lambda=1;
                n.pruning_threshold=threshold;
                n.recovery_tau=tau;
            }
            if((t+1)%(2*period)==0){
                int pair=(t+1)/(2*period);
                log<<seed<<','<<order<<','<<pair;
                record(log,n,t+1);
                for(int j:{6,7,8,9})log<<','<<state[j];
                log<<'\n';
                branches(cell,n,seed,order,pair,0);
            }
        }
        network[s]=log.str();
        shared[s]=cell.str();
    }
    ofstream out("network.csv"),cell("shared.csv"),meta("condition.csv");
    out<<"seed,order,pair";
    for(char i:string("ABSG"))for(char j:string("ABSG"))out<<','<<i<<j;
    for(string p:{"rate","cueA","cueB"})for(char g:string("ABSG"))out<<','<<p<<g;
    out<<",freeAxonA,freeAxonOther,freeSiteA,freeSiteOther\n";
    cell<<"p,seed,order,lambda,pair,cell,left,right,offset,dA,dB,opposite,contrast,structural,nullA,nullB,nullOpposite,nullContrast,nullStructural,A1,A2,B1,B2\n";
    for(auto &s:network)out<<s;
    for(auto &s:shared)cell<<s;
    meta<<"task,switched,threshold,tau,seeds,pairs\n"<<task<<','<<switched<<','<<threshold<<','<<tau<<','<<count<<','<<pairs<<'\n';
    return !(out&&cell&&meta);
}
