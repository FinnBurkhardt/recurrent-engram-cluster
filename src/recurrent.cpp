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
    bool plateau_learning=false, extended_probes=false;
    double heterosynaptic=0., branch_competition=0.;
    double stabilization=0., stability_tau=30., spine_budget=0.;
    int overlap=0, inter_block_recovery=0, post_b_recovery=0;
    bool sequential=false;

    bool member(int cell,int cue) const {
        int start=cue*(cohort-overlap);
        return cell>=start && cell<start+cohort;
    }

    int group(int cell) const {
        bool a=member(cell,0), b=member(cell,1);
        return a?(b?3:0):(b?1:2);
    }

    bool presented(int cell,int cue,bool partial) const {
        if(cue<0 || !member(cell,cue)) return false;
        int start=cue*cohort; // Exclusive groups start at 0 and cohort.
        return !partial || (cell>=start && cell<start+(cohort-overlap)/2);
    }

    int exclusive() const { return cohort-overlap; }
    int background() const { return E-2*cohort+overlap; }
    bool held_out(int cell,int cue) const {
        return group(cell)==cue && !presented(cell,cue,true);
    }
};

struct Graph {
    struct Edge { int source, branch, in_pos, out_pos; double stability=0.; };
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
        auto [src,dest,a,b,stability]=edges[id];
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
                mt19937& rng,vector<int>& boutons,vector<int>& spines,double stabilization) {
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
                if(k>=int(in[b].size())) continue;
                if(stabilization==0.) {
                    erase(in[b][k]);
                } else {
                    // The vacancy/occupied draw stays uniform. Once an occupied
                    // spine is drawn, choose the contact according to stability.
                    double total=0.;
                    for(int id:in[b]) total+=exp(-stabilization*edges[id].stability);
                    double draw=uniform_real_distribution<double>(0.,total)(rng);
                    int selected=in[b].back();
                    for(int id:in[b]) {
                        draw-=exp(-stabilization*edges[id].stability);
                        if(draw<0.) { selected=id; break; }
                    }
                    erase(selected);
                }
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
    double av, ar, ai, ac, rho, diffusion, stability_alpha;

    Network(int seed,Config p): cfg(p), noise_rng(seed+1000000),rewire_rng(seed+2000000),
        extra(table_n+1),av(1-exp(-dt/tau_v)),ar(1-exp(-dt/tau_e)),ai(1-exp(-dt/tau_i)),
        ac(1-exp(-dt/p.tau)),rho(exp(-dt/tau_ou)),diffusion(ou_sd*sqrt(1-rho*rho)),
        stability_alpha(-expm1(-dt*update/p.stability_tau)) {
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

    double plateau_gate(double voltage) const {
        return sigmoid((voltage-cfg.threshold)/cfg.width);
    }

    void step(int cue=-1,bool partial=false,const vector<int>* silenced=nullptr) {
        double im=accumulate(inhibitory.begin(),inhibitory.end(),0.)/I;
        auto previous_v=v;
        const double rest_gate=cfg.branch_competition>0.?plateau_gate(1.):0.;
        for(int b=0;b<branches;b++) {
            double sum=0.;
            for(int src:graph.sources[b]) sum+=rate[src];
            int target=b/2;
            bool driven=cfg.presented(target,cue,partial);
            double drive=sum/K+(driven?cfg.dendritic_cue:0.);
            if(cfg.branch_competition>0.)
                drive-=cfg.branch_competition*max(0.,plateau_gate(previous_v[b^1])-rest_gate);
            v[b]+=av*(drive-v[b]);
            branch_output[b]=transfer(v[b]);
            ca[b]+=ac*(branch_output[b]-ca[b]);
        }
        for(int i=0;i<E;i++) {
            noise[i]=rho*noise[i]+diffusion*normal(noise_rng);
            bool driven=cfg.presented(i,cue,partial);
            double left=branch_output[2*i], right=branch_output[2*i+1];
            if(silenced) {
                if((*silenced)[i]==0) left=1.;
                if((*silenced)[i]==1) right=1.;
            }
            double recurrent=(left+right)/2-1;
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
            if(cfg.stabilization>0.) {
                double local_activity=clamp((sensor-1.)/.25,0.,1.);
                double gate=0.;
                if(cfg.plateau_learning)
                    gate=pooled?(plateau_gate(v[b&~1])+plateau_gate(v[(b&~1)+1]))/2:plateau_gate(v[b]);
                for(int id:graph.in[b]) {
                    auto& edge=graph.edges[id];
                    double active=clamp((rate[edge.source]-1.)/.25,0.,1.);
                    double coactivity=cfg.plateau_learning?
                        gate*(active-cfg.heterosynaptic*(1-active)):active*local_activity;
                    edge.stability+=stability_alpha*(coactivity-edge.stability);
                }
            }
        }
        for(int i=0;i<E;i++) {
            double& left=spine[2*i];
            double& right=spine[2*i+1];
            if(cfg.spine_budget>0. && left+right>cfg.spine_budget) {
                double scale=cfg.spine_budget/(left+right);
                left*=scale;
                right*=scale;
            }
            next_den[2*i]=int(round(left));
            next_den[2*i+1]=int(round(right));
            // Resolve the possible one-spine integer overflow at the cap.
            if(cfg.spine_budget>0. && next_den[2*i]+next_den[2*i+1]>cfg.spine_budget) {
                int branch=2*i+(next_den[2*i+1]-right>next_den[2*i]-left);
                if(next_den[branch]-spine[branch]==next_den[branch^1]-spine[branch^1])
                    branch=2*i+((i+Graph::draw(rewire_rng,2))%2);
                --next_den[branch];
            }
        }
        if(next_ax!=ax || next_den!=den)
            graph.resize(ax,den,next_ax,next_den,rewire_rng,vacancies_a,vacancies_d,cfg.stabilization);
    }
};

struct Summary {
    double sep=0, majority=0, density=0, degree=0, contacts_A=0, contacts_B=0;
    array<double,2> within{}, cross{};
    int valid=0;
};

Summary anatomy(const Graph& g,const Config& cfg, bool background_only=false) {
    Summary s;

    for(int i=0;i<E;i++) {
        if(background_only && cfg.group(i)!=2) continue;
        int n[2][4]{};
        for(int b:{0,1}) for(int src:g.sources[2*i+b]) ++n[b][cfg.group(src)];
        int a=n[0][0]+n[1][0], b=n[0][1]+n[1][1];
        if(a && b) {
            double fa=double(n[0][0])/a, fb=double(n[0][1])/b;
            s.sep+=abs(fa-fb);
            s.majority+=(fa-.5)*(fb-.5)<0;
            ++s.valid;
        }
        if(cfg.group(i)<2) {
            int group=cfg.group(i)==0?0:1;
            s.within[group]+=n[0][group]+n[1][group];
            s.cross[group]+=n[0][1-group]+n[1][1-group];
        }
        for(int branch:{0,1}) s.degree+=g.sources[2*i+branch].size();
        s.contacts_A+=a;
        s.contacts_B+=b;
    }
    int cells=background_only?cfg.background():E;
    if(s.valid) { s.sep/=s.valid; s.majority/=s.valid; }
    for(int i:{0,1}) {
        s.within[i]/=cfg.exclusive()*(cfg.exclusive()-1);
        s.cross[i]/=cfg.exclusive()*cfg.exclusive();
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
        for(int i=0;i<E;i++) {
            int group=c.cfg.group(i);
            if(group<3) rates[group]+=8*c.rate[i]/(group<2?c.cfg.exclusive():c.cfg.background());
        }
        irate+=12*accumulate(c.inhibitory.begin(),c.inhibitory.end(),0.)/I;
        for(double x:c.ca) { ca_error+=abs(x-1)/branches; mean_ca+=x/branches; }
    }
};

struct Probe {
    vector<array<double,2>> differences = vector<array<double,2>>(E);
    double recall=0, selectivity=0, background_selectivity=0;
    array<double,2> cue_recall{};
};

Probe probe(Network c) {
    // All readouts use common OU draws for baseline and stimulus, with
    // plasticity frozen. Allow the chosen graph to settle before the fork.
    for(int j=0;j<5*ticks;j++) c.step();
    Network rest=c;
    array<double,branches> a{}, b{};
    array<double,2> quiet_rate{};
    int held_out=c.cfg.exclusive()-c.cfg.exclusive()/2;
    for(int t=0;t<probe_duration*ticks;t++) {
        rest.step();
        for(int grp:{0,1}) for(int j=grp*cohort;j<grp*cohort+c.cfg.exclusive();j++)
            if(c.cfg.held_out(j,grp))
                quiet_rate[grp]+=8*rest.rate[j]/(held_out*probe_duration*ticks);
    }
    Probe out;
    for(int cue:{0,1}) {
        Network full=c, partial=c;
        for(int t=0;t<probe_duration*ticks;t++) {
            full.step(cue);
            partial.step(cue,true);
            auto& response=cue==0?a:b;
            for(int j=0;j<branches;j++) response[j]+=full.branch_output[j]/(probe_duration*ticks);
            for(int j=c.cfg.exclusive()/2;j<c.cfg.exclusive();j++) {
                double difference=partial.rate[cue*cohort+j]-partial.rate[(1-cue)*cohort+j];
                out.cue_recall[cue]+=8*difference/(held_out*probe_duration*ticks);
                if(!c.cfg.sequential) out.recall+=8*difference/(cohort*probe_duration*ticks);
            }
        }
        double baseline=quiet_rate[cue]-quiet_rate[1-cue];
        out.cue_recall[cue]-=baseline;
        if(!c.cfg.sequential) out.recall-=baseline/2;
    }
    if(c.cfg.sequential) out.recall=(out.cue_recall[0]+out.cue_recall[1])/2;
    for(int j=0;j<branches;j+=2) {
        // Cue-by-branch interaction removes a response shared by both branches.
        out.differences[j/2]={a[j]-a[j+1],b[j]-b[j+1]};
        double contrast=abs((a[j]-b[j])-(a[j+1]-b[j+1]))/2;
        out.selectivity+=contrast/E;
        if(c.cfg.group(j/2)==2) out.background_selectivity+=contrast/c.cfg.background();
    }
    return out;
}

double silence_effect(Network c,const Probe& intact,int cue) {
    // Use full-cue branch responses to choose branches, then test on
    // held-out partial-cue recall using matched noise for both lesions.
    vector<int> preferred(E,-1), opposite(E,-1);
    for(int i=0;i<E;i++) {
        double difference=intact.differences[i][cue];
        if(c.cfg.group(i)==3 && abs(difference)>.001) {
            preferred[i]=difference<0.;
            opposite[i]=preferred[i]^1;
        }
    }
    if(none_of(preferred.begin(),preferred.end(),[](int branch){return branch>=0;})) return 0.;
    for(int t=0;t<5*ticks;t++) c.step();
    Network control=c;
    double effect=0.;
    int exclusive=c.cfg.exclusive(), held_out=exclusive-exclusive/2;
    for(int t=0;t<probe_duration*ticks;t++) {
        c.step(cue,true,&preferred);
        control.step(cue,true,&opposite);
        for(int j=exclusive/2;j<exclusive;j++) {
            int target=cue*cohort+j, other=(1-cue)*cohort+j;
            effect+=8*((control.rate[target]-control.rate[other])-
                      (c.rate[target]-c.rate[other]))/(held_out*probe_duration*ticks);
        }
    }
    return effect;
}

void emit(ostream& os,ostream& signed_probes,int seed,bool pooled,const string& stage,const Network& c,
          const Activity& act,int samples,mt19937& shuffle_rng) {
    auto s=anatomy(c.graph,c.cfg), bg=anatomy(c.graph,c.cfg,true);
    auto p=probe(c);
    // Average several structural nulls. The first is also probed functionally.
    double null=0, null_bg=0;
    Probe shuffled, equalized_shuffle;
    auto first_shuffle_rng=shuffle_rng;
    for(int k=0;k<8;k++) {
        auto g=c.graph.shuffled(shuffle_rng);
        g.validate_probe_graph(c.graph,false);
        null+=anatomy(g,c.cfg).sep/8;
        null_bg+=anatomy(g,c.cfg,true).sep/8;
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
    equalized_shuffle=probe(copy);

    // A separate RNG preserves previously recorded shuffle draws.
    mt19937 equalize_rng(seed+4000000+(stage=="recovered"));
    auto balanced=c.graph.equalized(equalize_rng);
    balanced.validate_probe_graph(c.graph,true);
    Network equalized_network=c;
    equalized_network.graph=move(balanced);
    auto equalized=probe(equalized_network);
    for(int i=0;i<E;i++) {
        signed_probes<<seed<<','<<(pooled?"pooled":"local")<<','<<stage<<','<<i<<','
                     <<c.cfg.group(i)<<','<<p.differences[i][0]<<','<<p.differences[i][1]<<','
                     <<shuffled.differences[i][0]<<','<<shuffled.differences[i][1]<<','
                     <<c.graph.sources[2*i].size()<<','<<c.graph.sources[2*i+1].size()<<','
                     <<equalized.differences[i][0]<<','<<equalized.differences[i][1]<<','
                     <<equalized_shuffle.differences[i][0]<<','<<equalized_shuffle.differences[i][1];
        if(c.cfg.extended_probes) for(const Graph* graph:{&c.graph,static_cast<const Graph*>(&equalized_network.graph),static_cast<const Graph*>(&copy.graph)})
            for(int branch:{2*i,2*i+1}) {
                int counts[2]{};
                for(int source:graph->sources[branch]) {
                    int group=c.cfg.group(source);
                    if(group<2) ++counts[group];
                }
                signed_probes<<','<<counts[0]<<','<<counts[1];
            }
        signed_probes<<'\n';
    }
    os<<seed<<','<<(pooled?"pooled":"local")<<','<<stage<<','<<s.sep<<','<<null<<','
      <<bg.sep<<','<<null_bg<<','<<s.majority<<','<<s.density<<','<<s.degree<<','
      <<s.contacts_A<<','<<s.contacts_B<<','<<s.valid<<','<<p.selectivity<<','
      <<shuffled.selectivity<<','<<p.background_selectivity<<','<<shuffled.background_selectivity<<','
      <<p.recall<<','<<shuffled.recall;
    for(double r:act.rates) os<<','<<r/samples;
    os<<','<<act.irate/samples<<','<<act.ca_error/samples<<','<<act.mean_ca/samples<<','
      <<c.graph.formed<<','<<c.graph.lost<<','<<c.graph.blocked<<','
      <<s.within[0]<<','<<s.within[1]<<','<<s.cross[0]<<','<<s.cross[1];
    if(c.cfg.sequential) {
        for(const auto* readout:{&p,&shuffled,&equalized,&equalized_shuffle})
            for(double recall:readout->cue_recall) os<<','<<recall;
        for(int cue:{0,1}) os<<','<<silence_effect(c,p,cue);
    }
    os<<'\n';
}

struct Output { string summary, trace, probes; };

Output run(int seed,const Network& baseline,const Activity& pre,bool pooled,int pulses,int recovery,const string& protocol) {
    Network c=baseline;
    ostringstream results, trace, probes;
    probes<<setprecision(17);
    results<<setprecision(9);
    trace<<setprecision(8);
    mt19937 shuffle_rng(seed+3000000);
    emit(results,probes,seed,pooled,"baseline",c,pre,20,shuffle_rng);
    Activity tail;
    int block=pulses/2*c.cfg.interval;
    int before_b=block+c.cfg.inter_block_recovery;
    int after_b=before_b+block+c.cfg.post_b_recovery;
    int total=after_b+recovery;
    array<double,E> first_gate{}, last_gate{};
    for(int sec=0;sec<total;sec++) {
        int cue=-1;
        int elapsed=sec<block?sec:sec-before_b;
        bool training=(sec<block || sec>=before_b) && elapsed<block;
        if(c.cfg.sequential && training && elapsed%c.cfg.interval<c.cfg.pulse) {
            if(protocol=="alternating_matched")
                cue=((sec>=before_b?pulses/2:0)+elapsed/c.cfg.interval+seed)%2;
            else if(protocol!="sequential_rest" && sec<block)
                cue=0;
            else if(protocol=="sequential" && sec>=before_b)
                cue=1;
        } else if(!c.cfg.sequential && protocol=="train" && sec<2*block && sec%c.cfg.interval<c.cfg.pulse) {
            cue=(sec/c.cfg.interval+seed)%2;
        }
        int phase=(c.cfg.sequential?elapsed:sec)%c.cfg.interval;
        int one=0, samples=0, reversals=0, comparable=0;
        if(phase==0) first_gate.fill(0.);
        last_gate.fill(0.);
        for(int t=1;t<=ticks;t++) {
            c.step(cue);
            if(t%update!=0) continue;
            if(c.cfg.extended_probes && cue>=0) for(int i=0;i<E;i++) {
                if(c.cfg.group(i)!=3) continue;
                double left=c.plateau_gate(c.v[2*i]), right=c.plateau_gate(c.v[2*i+1]);
                one+=(left>.5)!=(right>.5);
                ++samples;
                if(phase==0) first_gate[i]+=left-right;
                if(phase==c.cfg.pulse-1) last_gate[i]+=left-right;
            }
            c.remodel(pooled);
        }
        if(samples && phase==c.cfg.pulse-1) for(int i=0;i<E;i++) {
            double minimum=.001*(ticks/update);
            if(abs(first_gate[i])<=minimum || abs(last_gate[i])<=minimum) continue;
            ++comparable;
            reversals+=first_gate[i]*last_gate[i]<0;
        }
        Activity s;
        s.add(c);
        int checkpoint=total;
        if(c.cfg.sequential && sec<after_b) checkpoint=sec<before_b?before_b:after_b;
        if(sec>=checkpoint-20) tail.add(c);
        if(c.cfg.sequential && sec+1==checkpoint && checkpoint!=total) {
            c.graph.validate(c.ax,c.den);
            emit(results,probes,seed,pooled,checkpoint==before_b?"before_B":"after_B",
                 c,tail,20,shuffle_rng);
            tail=Activity{};
        }
        auto structure=anatomy(c.graph,c.cfg);
        trace<<seed<<','<<(pooled?"pooled":"local")<<','<<sec+1<<','<<cue;
        for(double r:s.rates) trace<<','<<r;
        trace<<','<<s.irate<<','<<s.ca_error<<','<<s.mean_ca<<','<<structure.degree<<','
             <<structure.density<<','<<structure.sep<<','<<c.graph.formed<<','<<c.graph.lost;
        if(c.cfg.extended_probes) trace<<','<<one<<','<<samples<<','<<reversals<<','<<comparable;
        trace<<'\n';
    }
    c.graph.validate(c.ax,c.den);
    if(abs(anatomy(c.graph,c.cfg).degree*E-(2*K*E+c.graph.formed-c.graph.lost))>1.e-6)
        throw runtime_error("Contact counts do not balance");
    emit(results,probes,seed,pooled,"recovered",c,tail,20,shuffle_rng);
    return {results.str(),trace.str(),probes.str()};
}

} // namespace recurrent

int main(int argc,char** argv) {
    using namespace recurrent;
    if(argc!=6 && argc!=12 && argc!=15 && argc!=16 && argc!=17 && argc!=23 && argc!=26) {
        cerr<<"Usage: recurrent seeds first_seed pulses recovery_seconds output_dir"
              " [cue_drive width threshold plateau axon_gain spine_gain [pulse_s period_s tau_ca_s [dendritic_cue_drive [protocol]]]]"
              " [stabilization stability_tau_s spine_budget overlap_percent inter_block_recovery_s post_b_recovery_s [plateau_learning heterosynaptic branch_competition]]\n";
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
    string protocol=argc>=17?argv[16]:"train";
    p.sequential=protocol=="sequential" || protocol=="sequential_a_only" || protocol=="sequential_rest" || protocol=="alternating_matched";
    if(!p.sequential && protocol!="train" && protocol!="rest") return 1;
    int overlap_percent=0;
    if(argc>=23) {
        p.stabilization=stod(argv[17]); p.stability_tau=stod(argv[18]); p.spine_budget=stod(argv[19]);
        overlap_percent=stoi(argv[20]);
        p.inter_block_recovery=stoi(argv[21]); p.post_b_recovery=stoi(argv[22]);
    }
    if(argc==26) {
        string plateau_learning=argv[23];
        if(plateau_learning!="0" && plateau_learning!="1") return 1;
        p.plateau_learning=plateau_learning=="1";
        p.heterosynaptic=stod(argv[24]);
        p.branch_competition=stod(argv[25]);
        p.extended_probes=true;
    }
    if(!isfinite(p.heterosynaptic) || p.heterosynaptic<0 || p.heterosynaptic>2 ||
       !isfinite(p.branch_competition) || p.branch_competition<0 ||
       (!p.plateau_learning && (p.heterosynaptic || p.branch_competition))) return 1;
    if(!isfinite(p.stabilization) || p.stabilization<0 || p.stabilization>100 ||
       !isfinite(p.stability_tau) || p.stability_tau<=0 ||
       !isfinite(p.spine_budget) || round(p.spine_budget)!=p.spine_budget ||
       (p.spine_budget!=0 && p.spine_budget<2*K)) return 1;
    if(overlap_percent<0 || overlap_percent>=100 || cohort*overlap_percent%100) return 1;
    p.overlap=cohort*overlap_percent/100;
    if(p.sequential && (p.exclusive()<2 || p.inter_block_recovery<20 || p.post_b_recovery<20)) return 1;
    if(!p.sequential && (p.overlap || p.inter_block_recovery || p.post_b_recovery)) return 1;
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
        outputs[j][0]=run(seed,start,pre,false,pulses,recovery,protocol);
        outputs[j][1]=run(seed,start,pre,true,pulses,recovery,protocol);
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
          <<" pulse_s="<<p.pulse<<" period_s="<<p.interval<<" axon_gain="<<p.axon_gain<<" spine_gain="<<p.spine_gain<<" tau_ca_s="<<p.tau;
    if(argc>=23)
        config<<" stabilization="<<p.stabilization<<" stability_tau_s="<<p.stability_tau
              <<" spine_budget="<<p.spine_budget<<" overlap_percent="<<overlap_percent
              <<" inter_block_recovery_s="<<p.inter_block_recovery<<" post_b_recovery_s="<<p.post_b_recovery;
    if(p.extended_probes)
        config<<" plateau_learning="<<p.plateau_learning<<" heterosynaptic="<<p.heterosynaptic
              <<" branch_competition="<<p.branch_competition;
    config<<'\n';
    results<<"seed,mode,stage,separation,shuffle_sep,bg_sep,bg_shuffle_sep,opposite,density_ratio,degree,"
             "contacts_A,contacts_B,valid,probe_select,shuffle_probe,bg_probe,bg_shuffle_probe,"
             "recall_hz,shuffle_recall_hz,A_hz,B_hz,G_hz,I_hz,ca_mae,ca_mean,formed,lost,blocked,within_A,within_B,B_to_A,A_to_B";
    if(p.sequential)
        results<<",recall_A_hz,recall_B_hz,shuffle_recall_A_hz,shuffle_recall_B_hz,"
                 "equalized_recall_A_hz,equalized_recall_B_hz,equalized_shuffle_recall_A_hz,"
                 "equalized_shuffle_recall_B_hz,preferred_silencing_cost_A_hz,preferred_silencing_cost_B_hz";
    results<<'\n';
    trace<<"seed,mode,time,cue,A_hz,B_hz,G_hz,I_hz,ca_mae,ca_mean,degree,density_ratio,separation,formed,lost";
    if(p.extended_probes) trace<<",one_plateau,plateau_samples,reversals,comparable_winners";
    trace<<'\n';
    probes<<"seed,mode,stage,neuron,group,d_A,d_B,shuffle_d_A,shuffle_d_B,"
            "n_branch_1,n_branch_2,equalized_d_A,equalized_d_B,"
            "equalized_shuffle_d_A,equalized_shuffle_d_B";
    if(p.extended_probes) probes<<",A1,B1,A2,B2,balanced_A1,balanced_B1,balanced_A2,balanced_B2,"
                                 "balanced_shuffle_A1,balanced_shuffle_B1,balanced_shuffle_A2,balanced_shuffle_B2";
    probes<<'\n';
    for(auto& pair:outputs) for(auto& x:pair) { results<<x.summary; trace<<x.trace; probes<<x.probes; }
}
