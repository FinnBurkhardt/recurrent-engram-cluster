// One rate-based neuron. Build with g++ -O3 -std=c++17 neuron.cpp -o neuron
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Pair = array<double,2>;
using Inputs = array<double,3>;
using Counts = array<int,3>;
using Matrix = array<array<int,2>,3>;  // A, B, background x branch 1, 2

struct Parameters {
    // All times in seconds. Intensities are relative to resting afferent rate.
    static constexpr double dt=.01, tau_branch=.03, tau_soma=.02, tau_ou=.05;
    static constexpr int update_steps=10, per_input=40, per_branch=3*per_input/2;
    static constexpr double tau_ca=1., tau_restore=6., axon_gain=7., dend_gain=5.;
    static constexpr double bump=.4;
    // Calibrated to a 40% pulse at equal allocation. Keep fixed in dose sweeps.
    static constexpr double threshold=1.+.4/3., width=.008, plateau=.35;
    static constexpr double ou_sd=2., resting_hz=8., soma_gain=24.;
    static constexpr int baseline=10, pulse=2, interval=50, retention=100;
};
using P = Parameters;
inline double alpha(double tau) { return 1.-exp(-P::dt/tau); }
double sigmoid(double x) { return 1./(1.+exp(-x)); }
double activation(double v, double width=P::width) {
    return v+P::plateau*(sigmoid((v-P::threshold)/width)
                         -sigmoid((1.-P::threshold)/width));
}

struct Wiring {
    Matrix w{};
    Counts ax{P::per_input,P::per_input,P::per_input};
    array<int,2> den{P::per_branch,P::per_branch};
    int formed=0, lost=0;
    int row(int i) const { return w[i][0]+w[i][1]; }
    int col(int b) const { return w[0][b]+w[1][b]+w[2][b]; }

    // Uniform assignment conditional on the current margins.
    void shuffle_branches(mt19937& rng) {
        vector<int> labels;
        for(int i=0;i<3;i++) labels.insert(labels.end(),row(i),i);
        int n=col(0);
        shuffle(labels.begin(),labels.end(),rng);
        w={};
        for(int k=0;k<int(labels.size());k++) ++w[labels[k]][k>=n];
    }

    // An endpoint drawn from an unoccupied slot deletes no contact.
    // Released partners remain eligible for deletion until both sides finish.
    void resize(Counts a, array<int,2> d, mt19937& rng) {
        for(int i=0;i<3;i++) {
            while(ax[i]>a[i]) {
                int k=uniform_int_distribution<int>(0,--ax[i])(rng);
                if(k<row(i)) { --w[i][k>=w[i][0]]; ++lost; }
            }
            ax[i]=a[i];
        }
        for(int b=0;b<2;b++) {
            while(den[b]>d[b]) {
                int k=uniform_int_distribution<int>(0,--den[b])(rng);
                for(int i=0;i<3;i++) {
                    if(k<w[i][b]) { --w[i][b]; ++lost; break; }
                    k-=w[i][b];
                }
            }
            den[b]=d[b];
        }
        match(rng);
    }

    void match(mt19937& rng) {
        Counts a{};
        for(int i=0;i<3;i++) a[i]=ax[i]-row(i);
        int n=a[0]+a[1]+a[2], left=den[0]-col(0), m=left+den[1]-col(1);
        while(n>0 && m>0) {
            int k=uniform_int_distribution<int>(0,--n)(rng);
            int i=k<a[0]?0:(k<a[0]+a[1]?1:2);
            int b=uniform_int_distribution<int>(0,--m)(rng)>=left;
            --a[i]; left-=b==0; ++w[i][b]; ++formed;
        }
    }

    double drive(int b,const Inputs& rates) const {
        return (rates[0]*w[0][b]+rates[1]*w[1][b]+rates[2]*w[2][b])/P::per_branch;
    }
};

enum Mode { Local, Pooled, LinearSensor, Together, Rest, Fast, Broad, Balanced };
const array<string,8> names{"local","pooled","linear","together","rest","fast","broad","balanced"};

struct Plasticity {
    double axon=P::axon_gain, dend=P::dend_gain, width=P::width, tau=P::tau_ca;
};

struct Neuron {
    Wiring syn;
    Pair voltage{1,1}, ca{1,1}, spines{P::per_branch,P::per_branch};
    Inputs pre{1,1,1}, boutons{P::per_input,P::per_input,P::per_input};
    double ou=0, hz=P::resting_hz;
    mt19937 noise, edits;
    normal_distribution<double> normal;
    explicit Neuron(int seed, bool balanced=false): noise(seed+1000000), edits(seed+2000000) {
        mt19937 init(seed);
        for(auto& row:syn.w) row={P::per_input/2,P::per_input/2};
        if(!balanced) syn.shuffle_branches(init);
        ou=P::ou_sd*normal(noise);
    }

    void step(const Inputs& rates, Mode mode, const Plasticity& p={}) {
        static const double rho=1.-alpha(P::tau_ou);
        ou=rho*ou+P::ou_sd*sqrt(1.-rho*rho)*normal(noise);
        double mean=0;
        for(int b=0;b<2;b++) {
            voltage[b]+=alpha(P::tau_branch)*(syn.drive(b,rates)-voltage[b]);
            double output=activation(voltage[b],p.width);
            mean+=output/2;
            double signal=output;
            if(mode==LinearSensor) signal=voltage[b];
            if(mode==Broad) signal=activation(voltage[b],.04);
            ca[b]+=alpha(p.tau)*(signal-ca[b]);
        }
        double target=max(0.,P::resting_hz+P::soma_gain*(mean-1)+ou);
        hz+=alpha(P::tau_soma)*(target-hz);
        for(int i=0;i<3;i++) pre[i]+=alpha(p.tau)*(rates[i]-pre[i]);
    }

    Counts update_boutons(double axon_gain) {
        constexpr double h=P::dt*P::update_steps;
        Counts a{};
        for(int i=0;i<3;i++) {
            // Clamped inputs lack recurrent feedback. Restore their bouton budget.
            boutons[i]=max(0.,boutons[i]+h*((P::per_input-boutons[i])/P::tau_restore
                                             +axon_gain*(1-pre[i])));
            a[i]=int(round(boutons[i]));
        }
        return a;
    }

    void update_spines(Counts a, double dend_gain, Mode mode) {
        constexpr double h=P::dt*P::update_steps;
        array<int,2> d{};
        for(int b=0;b<2;b++) {
            double sensor=mode==Pooled?(ca[0]+ca[1])/2:ca[b];
            spines[b]=max(0.,spines[b]+h*dend_gain*(1-sensor));
            d[b]=int(round(spines[b]));
        }
        if(a!=syn.ax || d!=syn.den) syn.resize(a,d,edits);
    }

    void remodel(Mode mode, const Plasticity& p={}) {
        auto a=update_boutons(mode==Fast?15.:p.axon);
        update_spines(a,mode==Fast?14.:p.dend,mode);
    }
};

// A and B are presented separately, or together at half the increment
// (same integrated dose per input and same total drive at equal margins).
Inputs stimulus(Mode mode,int second,int seed,int cycles) {
    Inputs rates{1,1,1};
    int t=second-P::baseline;
    if(t>=0 && t<cycles*P::interval && t%P::interval<P::pulse && mode!=Rest) {
        if(mode==Together) rates[0]=rates[1]=1+P::bump/2;
        else rates[(t/P::interval+seed)%2]+=P::bump;
    }
    return rates;
}

void write_counts(ostream& out,const Wiring& s) {
    for(auto row:s.w) for(int n:row) out<<','<<n;
}
void probe(ostream& out,const Wiring& s) {
    for(Inputs r: {Inputs{1+P::bump,1,1},Inputs{1,1+P::bump,1}})
        for(int b=0;b<2;b++) out<<','<<activation(s.drive(b,r));
}

void simulate(ostream& results,ostream& trajectory,ostream* trace,int seed,Mode mode,int cycles) {
    Neuron cell(seed,mode==Balanced);
    auto& s=cell.syn;
    results<<names[mode]<<','<<seed;
    write_counts(results,s);
    int end=P::baseline+cycles*P::interval+P::retention;
    for(int sec=0;sec<end;sec++) {
        Inputs r=stimulus(mode,sec,seed,cycles);
        double hz=0;
        constexpr int steps=int(1/P::dt+.5);
        for(int j=1;j<=steps;j++) {
            cell.step(r,mode);
            if(j%P::update_steps==0) cell.remodel(mode);
            hz+=cell.hz/steps;
        }
        int t=sec+1-P::baseline;
        if(t>=0 && t<=cycles*P::interval && t%P::interval==0) {
            trajectory<<names[mode]<<','<<seed<<','<<t/P::interval;
            write_counts(trajectory,s);
            trajectory<<'\n';
        }
        if(trace) {
            *trace<<names[mode]<<','<<seed<<','<<sec+1<<','<<r[0]<<','<<r[1]
                  <<','<<hz<<','<<cell.ca[0]<<','<<cell.ca[1];
            write_counts(*trace,s);
            *trace<<','<<s.formed<<','<<s.lost<<'\n';
        }
    }
    write_counts(results,s);
    results<<','<<s.formed<<','<<s.lost<<','<<cell.ca[0]<<','<<cell.ca[1];
    // Frozen, steady-state probes. Report the two local responses to each cue.
    probe(results,s);
    Wiring control=s;
    mt19937 rng(seed+3000000);
    control.shuffle_branches(rng);
    write_counts(results,control);
    probe(results,control);
    results<<'\n';
}

#ifndef UNIT_TEST
int main(int argc,char** argv) {
    if(argc!=5) { cerr<<"Usage: neuron seeds even_number_of_pulses output_directory first_seed\n"; return 1; }
    int seeds=stoi(argv[1]), cycles=stoi(argv[2]);
    if(seeds<1 || cycles<2 || cycles%2) return 1;
    int first=stoi(argv[4]);
    if(first<0) return 1;
    string dir=argv[3];
    ofstream results(dir+"/runs.csv"),trace(dir+"/trace.csv");
    ofstream trajectory(dir+"/trajectory.csv");
    if(!results || !trace || !trajectory) throw runtime_error("Cannot open output files");
    results<<"mode,seed,pre_A1,pre_A2,pre_B1,pre_B2,pre_G1,pre_G2,A1,A2,B1,B2,G1,G2,"
             "formed,lost,ca1,ca2,probe_A1,probe_A2,probe_B1,probe_B2,"
             "sh_A1,sh_A2,sh_B1,sh_B2,sh_G1,sh_G2,sh_probe_A1,sh_probe_A2,sh_probe_B1,sh_probe_B2\n";
    trajectory<<"mode,seed,pulse,A1,A2,B1,B2,G1,G2\n";
    trace<<"mode,seed,time,A_rate,B_rate,soma_hz,ca1,ca2,A1,A2,B1,B2,G1,G2,formed,lost\n";
    for(int seed=first;seed<first+seeds;seed++)
        for(Mode mode:{Local,Pooled,LinearSensor,Together,Rest,Fast,Broad,Balanced})
            simulate(results,trajectory,seed==first?&trace:nullptr,seed,mode,cycles);
}
#endif
