#define UNIT_TEST
#include "neuron.cpp"
#include <cassert>
#include <numeric>

void test_matching() {
    // Section 4.3 of the theory note. Single overlapping pruning pulses
    // starting with four unit entries give a diagonal swap with probability 1/4.
    mt19937 rng(123);
    int swaps=0;
    for(int trial=0;trial<40000;trial++) {
        Wiring s;
        s.w={{{1,1},{1,1},{0,0}}};
        s.ax={2,2,0};
        s.den={2,2};
        s.resize({1,2,0},{1,2},rng);
        s.resize({2,2,0},{2,2},rng);
        assert(s.w[0][0]==1 || s.w[0][0]==2);
        swaps+=s.w[0][0]==2;
    }
    assert(abs(swaps/40000.-.25)<.01);
}

void test_capacities() {
    Neuron cell(54);
    auto& s=cell.syn;
    for(int k=0;k<2000;k++) {
        uniform_int_distribution<int> pick(0,80);
        s.resize({pick(cell.edits),pick(cell.edits),pick(cell.edits)},
                 {pick(cell.edits),pick(cell.edits)},cell.edits);
        for(int i=0;i<3;i++) {
            assert(s.w[i][0]>=0 && s.w[i][1]>=0 && s.row(i)<=s.ax[i]);
        }
        for(int b=0;b<2;b++) assert(s.col(b)<=s.den[b]);
        int total=s.col(0)+s.col(1);
        assert(total==min(s.den[0]+s.den[1],accumulate(s.ax.begin(),s.ax.end(),0)));
        assert(total==2*P::per_branch+s.formed-s.lost);
        Wiring copy=s;
        copy.shuffle_branches(cell.edits);
        for(int i=0;i<3;i++) assert(s.row(i)==copy.row(i));
        for(int b=0;b<2;b++) assert(s.col(b)==copy.col(b));
    }
}

void test_protocol() {
    for(int seed:{0,1}) {
        for(auto mode:{Local,Together}) {
            Inputs dose{};
            for(int t=0;t<P::baseline+8*P::interval+P::retention;t++) {
                Inputs r=stimulus(mode,t,seed,8);
                assert(r[2]==1);
                if(mode==Local) assert(r[0]==1 || r[1]==1);
                for(int i=0;i<3;i++) dose[i]+=r[i]-1;
            }
            for(int i=0;i<2;i++) assert(abs(dose[i]-4*P::pulse*P::bump)<1e-10);
        }
    }
}

void test_rest_and_ou() {
    Neuron cell(42);
    auto initial=cell.syn.w;
    double sum=0,sq=0,lag=0;
    constexpr int n=200000;
    for(int k=1;k<=n;k++) {
        double old=cell.ou;
        cell.step({1,1,1},Local);
        if(k%P::update_steps==0) cell.remodel(Local);
        sum+=cell.ou;
        sq+=cell.ou*cell.ou;
        lag+=cell.ou*old;
    }
    assert(abs(sum/n)<.08 && abs(sqrt(sq/n)-P::ou_sd)<.05);
    assert(abs(lag/sq-exp(-P::dt/P::tau_ou))<.01);
    assert(cell.syn.w==initial && cell.syn.lost==0 && cell.syn.formed==0);
    assert(cell.ca[0]==1 && cell.ca[1]==1);
}

int main() {
    test_matching();
    test_capacities();
    test_protocol();
    test_rest_and_ou();
    cout<<"All model tests passed.\n";
}
