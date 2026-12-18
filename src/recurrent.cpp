#define UNIT_TEST
#include "neuron.cpp"
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace recurrent {

#ifndef ENGRAM_EXCITATORY
#define ENGRAM_EXCITATORY 800
#endif
#ifndef ENGRAM_INHIBITORY
#define ENGRAM_INHIBITORY 200
#endif
#ifndef ENGRAM_COHORT
#define ENGRAM_COHORT 80
#endif
constexpr int E=ENGRAM_EXCITATORY, I=ENGRAM_INHIBITORY, cohort=ENGRAM_COHORT;
constexpr int branches=2*E, K=60, K_EI=80;
static_assert(E>2*cohort && cohort>=2 && cohort%2==0 && I>0,
              "Need two even cue cohorts and a nonempty background and inhibitory population");
constexpr double dt=.025, tau_e=.020, tau_i=.010, tau_v=.030, tau_ou=.050;
constexpr int ticks=40, update=4, probe_duration=P::pulse;
constexpr double e_gain=.60, i_gain=1.4, i_e=1.0, i_i=.45, ou_sd=.125;

struct Config {
    double dc=.40, width=.006, threshold=1.04, plateau=.16, dendritic_cue=0.;
    double axon_gain=7, spine_gain=5, tau=1;
    int pulse=P::pulse, interval=P::interval;
};

int group(int i) { return i<cohort?0:i<2*cohort?1:2; }

struct Graph {
    struct Edge { int source, branch, in_pos, out_pos; };
    vector<Edge> edges;
    vector<vector<int>> in=vector<vector<int>>(branches);
    vector<vector<int>> sources=vector<vector<int>>(branches);
    vector<vector<int>> out=vector<vector<int>>(E);
    vector<int> free_ids;
    int formed=0, lost=0, blocked=0;

    static int draw(mt19937& rng,int size) {
        return uniform_int_distribution<int>(0,size-1)(rng);
    }

    void add(int source,int branch) {
        int id;
        if(free_ids.empty()) { id=int(edges.size()); edges.emplace_back(); }
        else { id=free_ids.back(); free_ids.pop_back(); }
        edges[id]={source,branch,int(in[branch].size()),int(out[source].size())};
        in[branch].push_back(id);
        sources[branch].push_back(source);
        out[source].push_back(id);
        ++formed;
    }

    void erase(int id) {
        auto [src,dest,a,b]=edges[id];
        int moved=in[dest].back();
        in[dest][a]=moved;
        sources[dest][a]=edges[moved].source;
        edges[moved].in_pos=a;
        in[dest].pop_back();
        sources[dest].pop_back();
        moved=out[src].back();
        out[src][b]=moved;
        edges[moved].out_pos=b;
        out[src].pop_back();
        free_ids.push_back(id);
        ++lost;
    }

    static Graph initial(mt19937& rng) {
        Graph g;
        vector<int> afferents;
        for(int i=0;i<E;i++) afferents.insert(afferents.end(),2*K,i);
        shuffle(afferents.begin(),afferents.end(),rng);
        // Repair self-contacts while preserving every input and output margin.
        for(int j=0;j<int(afferents.size());j++) if(afferents[j]==j/(2*K)) {
            int k;
            do { k=draw(rng,afferents.size()); }
            while(afferents[k]==j/(2*K) || k/(2*K)==afferents[j]);
            swap(afferents[j],afferents[k]);
        }
        for(int j=0;j<int(afferents.size());j++) g.add(afferents[j],j/K);
        g.formed=0;
        return g;
    }

    void resize(array<int,E>& ax, array<int,branches>& den,
                const array<int,E>& next_ax, const array<int,branches>& next_den,
                mt19937& rng,vector<int>& boutons,vector<int>& spines) {
        boutons.clear();
        spines.clear();
        for(int i=0;i<E;i++) {
            while(ax[i]>next_ax[i]) {
                int k=draw(rng,ax[i]--);
                if(k<int(out[i].size())) erase(out[i][k]);
            }
            ax[i]=next_ax[i];
        }
        for(int b=0;b<branches;b++) {
            while(den[b]>next_den[b]) {
                int k=draw(rng,den[b]--);
                if(k<int(in[b].size())) erase(in[b][k]);
            }
            den[b]=next_den[b];
        }
        for(int i=0;i<E;i++) boutons.insert(boutons.end(),ax[i]-out[i].size(),i);
        for(int b=0;b<branches;b++) spines.insert(spines.end(),den[b]-in[b].size(),b);
        shuffle(boutons.begin(),boutons.end(),rng);
        shuffle(spines.begin(),spines.end(),rng);
        // Draw a random compatible spine per bouton. Rejected self-contact
        // candidates remain available. Track boutons with no eligible spine.
        size_t n=0;
        for(;n<boutons.size() && !spines.empty();n++) {
            int src=boutons[n];
            size_t k=spines.size()-1;
            if(spines[k]/2==src) {
                size_t valid=0;
                for(size_t j=0;j<spines.size();j++) if(spines[j]/2!=src) {
                    if(draw(rng,++valid)==0) k=j;
                }
                if(!valid) { ++blocked; continue; }
            }
            add(src,spines[k]);
            spines[k]=spines.back();
            spines.pop_back();
        }
    }

    Graph shuffled(mt19937& rng, bool balance_counts = false) const {
        Graph g;
        vector<int> pool;
        for(int i=0;i<E;i++) {
            size_t left_count=sources[2*i].size();
            pool=sources[2*i];
            pool.insert(pool.end(),sources[2*i+1].begin(),sources[2*i+1].end());
            shuffle(pool.begin(),pool.end(),rng);
            if(balance_counts) {
                size_t half=pool.size()/2;
                left_count=half+(pool.size()%2 && left_count>half);
            }
            for(size_t j=0;j<pool.size();j++)
                g.add(pool[j],2*i+int(j>=left_count));
        }
        return g;
    }

    Graph equalized(mt19937& rng) const {
        Graph g;
        for(int i=0;i<E;i++) {
            int heavy=2*i+(sources[2*i+1].size()>sources[2*i].size());
            int light=heavy^1;
            size_t moves=(sources[heavy].size()-sources[light].size())/2;
            auto donors=sources[heavy];
            // Sample only the contacts that have to move.
            for(size_t j=0;j<moves;j++) {
                size_t chosen=j+draw(rng,donors.size()-j);
                swap(donors[j],donors[chosen]);
                g.add(donors[j],light);
            }
            for(size_t j=moves;j<donors.size();j++) g.add(donors[j],heavy);
            for(int source:sources[light]) g.add(source,light);
        }
        return g;
    }

    void validate_probe_graph(const Graph& original, bool balanced) const {
        for(int i=0;i<E;i++) {
            vector<int> contacts, reference;
            for(int branch:{2*i,2*i+1}) {
                const auto& current=sources[branch];
                const auto& previous=original.sources[branch];
                if(!balanced && current.size()!=previous.size())
                    throw runtime_error("Shuffle changed branch occupancy");
                contacts.insert(contacts.end(),current.begin(),current.end());
                reference.insert(reference.end(),previous.begin(),previous.end());
            }
            if(balanced && abs(int(sources[2*i].size())-int(sources[2*i+1].size()))>1)
                throw runtime_error("Contact counts could not be balanced");
            sort(contacts.begin(),contacts.end());
            sort(reference.begin(),reference.end());
            if(contacts!=reference) throw runtime_error("Probe changed neuron-to-neuron contacts");
        }
    }

    void validate(const array<int,E>& ax,const array<int,branches>& den) const {
        int total=0;
        for(int b=0;b<branches;b++) {
            if(in[b].size()!=sources[b].size() || int(in[b].size())>den[b])
                throw runtime_error("Invalid spine count");
            total+=in[b].size();
            for(size_t j=0;j<in[b].size();j++) {
                int id=in[b][j];
                const auto& edge=edges[id];
                if(edge.branch!=b || edge.in_pos!=int(j) || sources[b][j]!=edge.source ||
                   edge.source==b/2 || out[edge.source].at(edge.out_pos)!=id)
                    throw runtime_error("Invalid edge index");
            }
        }
        int outgoing=0;
        for(int i=0;i<E;i++) {
            if(int(out[i].size())>ax[i]) throw runtime_error("Invalid bouton count");
            outgoing+=out[i].size();
        }
        if(total!=outgoing || size_t(total)+free_ids.size()!=edges.size())
            throw runtime_error("Invalid edge accounting");
    }
};

struct Network {
    Config cfg;
    Graph graph;
    array<double,branches> v, ca, branch_output, spine;
    array<double,E> rate, next_rate, pre, noise, bouton;
    array<double,I> inhibitory;
    array<int,E> ax;
    array<int,branches> den;
    vector<array<int,K_EI>> ei=vector<array<int,K_EI>>(I);
    vector<int> vacancies_a,vacancies_d;
    mt19937 noise_rng,rewire_rng;
    normal_distribution<double> normal;
    static constexpr int table_n=16384;
    static constexpr double table_low=.9, table_high=1.2;
    vector<double> extra;
    double av, ar, ai, ac, rho, diffusion;

    Network(int seed,Config p): cfg(p), noise_rng(seed+1000000),rewire_rng(seed+2000000),
        extra(table_n+1),av(1-exp(-dt/tau_v)),ar(1-exp(-dt/tau_e)),ai(1-exp(-dt/tau_i)),
        ac(1-exp(-dt/p.tau)),rho(exp(-dt/tau_ou)),diffusion(ou_sd*sqrt(1-rho*rho)) {
        mt19937 init(seed);
        graph=Graph::initial(init);
        for(auto& row:ei) for(int& id:row) id=Graph::draw(init,E);
        v.fill(1); ca.fill(1); branch_output.fill(1);
        rate.fill(1); pre.fill(1); inhibitory.fill(1);
        spine.fill(K); den.fill(K); bouton.fill(2*K); ax.fill(2*K);
        for(double& x:noise) x=ou_sd*normal(noise_rng);
        double rest=sigmoid((1-p.threshold)/p.width);
        for(int j=0;j<=table_n;j++) {
            double x=table_low+(table_high-table_low)*j/table_n;
            extra[j]=p.plateau*(sigmoid((x-p.threshold)/p.width)-rest);
        }
    }

    double transfer(double x) const {
        double f=(x-table_low)*(table_n/(table_high-table_low));
        if(f<=0 || f>=table_n)
            return x+cfg.plateau*(sigmoid((x-cfg.threshold)/cfg.width)-
                                 sigmoid((1-cfg.threshold)/cfg.width));
        int j=int(f);
        return x+extra[j]+(f-j)*(extra[j+1]-extra[j]);
    }

    void step(int cue=-1,bool partial=false) {
        double im=accumulate(inhibitory.begin(),inhibitory.end(),0.)/I;
        for(int b=0;b<branches;b++) {
            double sum=0.;
            for(int src:graph.sources[b]) sum+=rate[src];
            int target=b/2;
            bool driven=cue>=0 && group(target)==cue && (!partial || target%cohort<cohort/2);
            double drive=sum/K+(driven?cfg.dendritic_cue:0.);
            v[b]+=av*(drive-v[b]);
            branch_output[b]=transfer(v[b]);
            ca[b]+=ac*(branch_output[b]-ca[b]);
        }
        for(int i=0;i<E;i++) {
            noise[i]=rho*noise[i]+diffusion*normal(noise_rng);
            bool driven=cue>=0 && group(i)==cue && (!partial || i%cohort<cohort/2);
            double recurrent=(branch_output[2*i]+branch_output[2*i+1])/2-1;
            double target=clamp(1+e_gain*recurrent-i_e*(im-1)+noise[i]+(driven?cfg.dc:0),0.,5.);
            next_rate[i]=rate[i]+ar*(target-rate[i]);
            pre[i]+=ac*(next_rate[i]-pre[i]);
        }
        for(int i=0;i<I;i++) {
            double excitation=0;
            for(int src:ei[i]) excitation+=rate[src];
            double target=clamp(1+i_gain*(excitation/K_EI-1)-i_i*(im-1),0.,5.);
            inhibitory[i]+=ai*(target-inhibitory[i]);
        }
        rate=next_rate;
    }

    void remodel(bool pooled) {
        array<int,E> next_ax;
        array<int,branches> next_den;
        for(int i=0;i<E;i++) {
            bouton[i]=max(0.,bouton[i]+dt*update*cfg.axon_gain*(1-pre[i]));
            next_ax[i]=int(round(bouton[i]));
        }
        for(int b=0;b<branches;b++) {
            double sensor=pooled?(ca[b&~1]+ca[(b&~1)+1])/2:ca[b];
            spine[b]=max(0.,spine[b]+dt*update*cfg.spine_gain*(1-sensor));
            next_den[b]=int(round(spine[b]));
        }
        if(next_ax!=ax || next_den!=den)
            graph.resize(ax,den,next_ax,next_den,rewire_rng,vacancies_a,vacancies_d);
    }
};

struct Summary {
    double sep=0, majority=0, density=0, degree=0, contacts_A=0, contacts_B=0;
    array<double,2> within{}, cross{};
    int valid=0;
};

Summary anatomy(const Graph& g, bool background_only=false) {
    Summary s;

    for(int i=0;i<E;i++) {
        if(background_only && group(i)!=2) continue;
        int n[2][3]{};
        for(int b:{0,1}) for(int src:g.sources[2*i+b]) ++n[b][group(src)];
        int a=n[0][0]+n[1][0], b=n[0][1]+n[1][1];
        if(a && b) {
            double fa=double(n[0][0])/a, fb=double(n[0][1])/b;
            s.sep+=abs(fa-fb);
            s.majority+=(fa-.5)*(fb-.5)<0;
            ++s.valid;
        }
        if(group(i)<2) {
            s.within[group(i)]+=n[0][group(i)]+n[1][group(i)];
            s.cross[group(i)]+=n[0][1-group(i)]+n[1][1-group(i)];
        }
        for(int branch:{0,1}) s.degree+=g.sources[2*i+branch].size();
        s.contacts_A+=a;
        s.contacts_B+=b;
    }
    int cells=background_only?E-2*cohort:E;
    if(s.valid) { s.sep/=s.valid; s.majority/=s.valid; }
    for(int i:{0,1}) {
        s.within[i]/=cohort*(cohort-1);
        s.cross[i]/=cohort*cohort;
    }
    double across=s.cross[0]+s.cross[1];
    if(across>0) s.density=(s.within[0]+s.within[1])/across;
    s.degree/=cells; s.contacts_A/=cells; s.contacts_B/=cells;
    return s;
}

struct Activity {
    array<double,3> rates{};
    double irate=0, ca_error=0, mean_ca=0;
    void add(const Network& c) {
        for(int i=0;i<E;i++) rates[group(i)]+=8*c.rate[i]/(group(i)<2?cohort:E-2*cohort);
        irate+=12*accumulate(c.inhibitory.begin(),c.inhibitory.end(),0.)/I;
        for(double x:c.ca) { ca_error+=abs(x-1)/branches; mean_ca+=x/branches; }
    }
};

struct Probe {
    vector<array<double,2>> differences = vector<array<double,2>>(E);
    double recall=0, selectivity=0, background_selectivity=0;
};

Probe probe(Network c) {
    // All readouts use common OU draws for baseline and stimulus, with
    // plasticity frozen. Allow the chosen graph to settle before the fork.
    for(int j=0;j<5*ticks;j++) c.step();
    Network rest=c;
    array<double,branches> a{}, b{};
    array<double,2> quiet_rate{};
    for(int t=0;t<probe_duration*ticks;t++) {
        rest.step();
        for(int grp:{0,1}) for(int j=cohort/2;j<cohort;j++)
            quiet_rate[grp]+=8*rest.rate[grp*cohort+j]/(cohort/2*probe_duration*ticks);
    }
    Probe out;
    for(int cue:{0,1}) {
        Network full=c, partial=c;
        for(int t=0;t<probe_duration*ticks;t++) {
            full.step(cue);
            partial.step(cue,true);
            auto& response=cue==0?a:b;
            for(int j=0;j<branches;j++) response[j]+=full.branch_output[j]/(probe_duration*ticks);
            for(int j=cohort/2;j<cohort;j++)
                out.recall+=8*(partial.rate[cue*cohort+j]-partial.rate[(1-cue)*cohort+j])/
                            (cohort*probe_duration*ticks);
        }
        out.recall-=(quiet_rate[cue]-quiet_rate[1-cue])/2;
    }
    for(int j=0;j<branches;j+=2) {
        // Cue-by-branch interaction removes a response shared by both branches.
        out.differences[j/2]={a[j]-a[j+1],b[j]-b[j+1]};
        double contrast=abs((a[j]-b[j])-(a[j+1]-b[j+1]))/2;
        out.selectivity+=contrast/E;
        if(group(j/2)==2) out.background_selectivity+=contrast/(E-2*cohort);
    }
    return out;
}

void emit(ostream& os,ostream& signed_probes,int seed,bool pooled,const string& stage,const Network& c,
          const Activity& act,int samples,mt19937& shuffle_rng) {
    auto s=anatomy(c.graph), bg=anatomy(c.graph,true);
    auto p=probe(c);
    // Average several structural nulls. The first is also probed functionally.
    double null=0, null_bg=0;
    Probe shuffled, equalized_shuffle;
    auto first_shuffle_rng=shuffle_rng;
    for(int k=0;k<8;k++) {
        auto g=c.graph.shuffled(shuffle_rng);
        g.validate_probe_graph(c.graph,false);
        null+=anatomy(g).sep/8;
        null_bg+=anatomy(g,true).sep/8;
        if(!k) {
            Network copy=c;
            copy.graph=move(g);
            shuffled=probe(move(copy));
        }
    }
    auto balanced_shuffle=c.graph.shuffled(first_shuffle_rng,true);
    balanced_shuffle.validate_probe_graph(c.graph,true);
    Network copy=c;
    copy.graph=move(balanced_shuffle);
    equalized_shuffle=probe(move(copy));

    // A separate RNG preserves previously recorded shuffle draws.
    mt19937 equalize_rng(seed+4000000+(stage=="recovered"));
    auto balanced=c.graph.equalized(equalize_rng);
    balanced.validate_probe_graph(c.graph,true);
    Network equalized_network=c;
    equalized_network.graph=move(balanced);
    auto equalized=probe(move(equalized_network));
    for(int i=0;i<E;i++) {
        signed_probes<<seed<<','<<(pooled?"pooled":"local")<<','<<stage<<','<<i<<','
                     <<group(i)<<','<<p.differences[i][0]<<','<<p.differences[i][1]<<','
                     <<shuffled.differences[i][0]<<','<<shuffled.differences[i][1]<<','
                     <<c.graph.sources[2*i].size()<<','<<c.graph.sources[2*i+1].size()<<','
                     <<equalized.differences[i][0]<<','<<equalized.differences[i][1]<<','
                     <<equalized_shuffle.differences[i][0]<<','<<equalized_shuffle.differences[i][1]<<'\n';
    }
    os<<seed<<','<<(pooled?"pooled":"local")<<','<<stage<<','<<s.sep<<','<<null<<','
      <<bg.sep<<','<<null_bg<<','<<s.majority<<','<<s.density<<','<<s.degree<<','
      <<s.contacts_A<<','<<s.contacts_B<<','<<s.valid<<','<<p.selectivity<<','
      <<shuffled.selectivity<<','<<p.background_selectivity<<','<<shuffled.background_selectivity<<','
      <<p.recall<<','<<shuffled.recall;
    for(double r:act.rates) os<<','<<r/samples;
    os<<','<<act.irate/samples<<','<<act.ca_error/samples<<','<<act.mean_ca/samples<<','
      <<c.graph.formed<<','<<c.graph.lost<<','<<c.graph.blocked<<','
      <<s.within[0]<<','<<s.within[1]<<','<<s.cross[0]<<','<<s.cross[1]<<'\n';
}

struct Output { string summary, trace, probes; };

Output run(int seed,const Network& baseline,const Activity& pre,bool pooled,int pulses,int recovery,bool train) {
    Network c=baseline;
    ostringstream results, trace, probes;
    probes<<setprecision(17);
    results<<setprecision(9);
    trace<<setprecision(8);
    mt19937 shuffle_rng(seed+3000000);
    emit(results,probes,seed,pooled,"baseline",c,pre,20,shuffle_rng);
    Activity tail;
    int total=pulses*c.cfg.interval+recovery;
    for(int sec=0;sec<total;sec++) {
        int cue=train && sec<pulses*c.cfg.interval && sec%c.cfg.interval<c.cfg.pulse ? (sec/c.cfg.interval+seed)%2:-1;
        for(int t=1;t<=ticks;t++) {
            c.step(cue);
            if(t%update==0) c.remodel(pooled);
        }
        Activity s;
        s.add(c);
        if(sec>=total-20) tail.add(c);
        auto structure=anatomy(c.graph);
        trace<<seed<<','<<(pooled?"pooled":"local")<<','<<sec+1<<','<<cue;
        for(double r:s.rates) trace<<','<<r;
        trace<<','<<s.irate<<','<<s.ca_error<<','<<s.mean_ca<<','<<structure.degree<<','
             <<structure.density<<','<<structure.sep<<','<<c.graph.formed<<','<<c.graph.lost<<'\n';
    }
    c.graph.validate(c.ax,c.den);
    if(abs(anatomy(c.graph).degree*E-(2*K*E+c.graph.formed-c.graph.lost))>1.e-6)
        throw runtime_error("Contact counts do not balance");
    emit(results,probes,seed,pooled,"recovered",c,tail,20,shuffle_rng);
    return {results.str(),trace.str(),probes.str()};
}

} // namespace recurrent

int main(int argc,char** argv) {
    using namespace recurrent;
    if(argc!=6 && argc!=12 && argc!=15 && argc!=16 && argc!=17) {
        cerr<<"Usage: recurrent seeds first_seed pulses recovery_seconds output_dir"
              " [cue_drive width threshold plateau axon_gain spine_gain [pulse_s period_s tau_ca_s [dendritic_cue_drive [train|rest]]]]\n";
        return 1;
    }
    int n=stoi(argv[1]), first=stoi(argv[2]), pulses=stoi(argv[3]), recovery=stoi(argv[4]);
    if(n<1 || first<0 || pulses<2 || pulses%2 || recovery<20) return 1;
    Config p;
    if(argc>=12) {
        p.dc=stod(argv[6]); p.width=stod(argv[7]); p.threshold=stod(argv[8]);
        p.plateau=stod(argv[9]); p.axon_gain=stod(argv[10]); p.spine_gain=stod(argv[11]);
    }
    if(argc>=15) {
        p.pulse=stoi(argv[12]); p.interval=stoi(argv[13]); p.tau=stod(argv[14]);
    }
    if(argc>=16) p.dendritic_cue=stod(argv[15]);
    string protocol=argc==17?argv[16]:"train";
    if(protocol!="train" && protocol!="rest") return 1;
    if(p.dendritic_cue<0 || p.pulse<1 || p.interval<=p.pulse || p.tau<=0) return 1;
    if(p.width<=0 || p.dc<0 || p.plateau<0 || p.axon_gain<0 || p.spine_gain<0) return 1;
    filesystem::path folder=argv[5];
    filesystem::create_directories(folder);
    vector<array<Output,2>> outputs(n);
    #pragma omp parallel for schedule(dynamic)
    for(int j=0;j<n;j++) {
        int seed=first+j;
        Network start(seed,p);
        Activity pre;
        for(int sec=0;sec<40;sec++) {
            for(int t=0;t<ticks;t++) start.step();
            if(sec>=20) pre.add(start);
        }
        start.graph.validate(start.ax,start.den);
        outputs[j][0]=run(seed,start,pre,false,pulses,recovery,protocol=="train");
        outputs[j][1]=run(seed,start,pre,true,pulses,recovery,protocol=="train");
        #pragma omp critical
        cerr<<"Finished seed "<<seed<<'\n';
    }
    ofstream results(folder/"runs.csv"),trace(folder/"trace.csv"),config(folder/"config.txt");
    ofstream probes(folder/"branch_probes.csv");
    if(!results || !trace || !config || !probes) throw runtime_error("Cannot write output");
    config<<setprecision(12)<<"seeds="<<n<<" first_seed="<<first<<" pulses="<<pulses
          <<" excitatory="<<E<<" inhibitory="<<I<<" cohort="<<cohort<<" contacts_per_branch="<<K
          <<" protocol="<<protocol<<" recovery_s="<<recovery<<" dt_s="<<dt<<" cue_drive="<<p.dc
          <<" dendritic_cue_drive="<<p.dendritic_cue<<" width="<<p.width<<" threshold="<<p.threshold<<" plateau="<<p.plateau
          <<" pulse_s="<<p.pulse<<" period_s="<<p.interval<<" axon_gain="<<p.axon_gain<<" spine_gain="<<p.spine_gain<<" tau_ca_s="<<p.tau<<'\n';
    results<<"seed,mode,stage,separation,shuffle_sep,bg_sep,bg_shuffle_sep,opposite,density_ratio,degree,"
             "contacts_A,contacts_B,valid,probe_select,shuffle_probe,bg_probe,bg_shuffle_probe,"
             "recall_hz,shuffle_recall_hz,A_hz,B_hz,G_hz,I_hz,ca_mae,ca_mean,formed,lost,blocked,within_A,within_B,B_to_A,A_to_B\n";
    trace<<"seed,mode,time,cue,A_hz,B_hz,G_hz,I_hz,ca_mae,ca_mean,degree,density_ratio,separation,formed,lost\n";
    probes<<"seed,mode,stage,neuron,group,d_A,d_B,shuffle_d_A,shuffle_d_B,"
            "n_branch_1,n_branch_2,equalized_d_A,equalized_d_B,"
            "equalized_shuffle_d_A,equalized_shuffle_d_B\n";
    for(auto& pair:outputs) for(auto& x:pair) { results<<x.summary; trace<<x.trace; probes<<x.probes; }
}
