// A/B against the exact pre-planar shared-core backend in the same binary.
// Synthetic dense A2, float samples as in PNAM Player. Includes the real
// 23-layer ring history, head, and optional per-sample coefficient ramps.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include "NAM/wavenet/a2_fast.h"
using namespace nam::wavenet::a2_fast;
namespace {
nlohmann::json build_a2_config(int channels)
{
  using nlohmann::json;

  json activation = json::array();
  json gating_mode = json::array();
  json secondary = json::array();
  for (int i = 0; i < nam::wavenet::a2_fast::kNumLayers; i++)
  {
    activation.push_back({{"type", "LeakyReLU"}, {"negative_slope", nam::wavenet::a2_fast::kLeakySlope}});
    gating_mode.push_back("none");
    secondary.push_back(nullptr);
  }

  json kernel_sizes = json::array();
  json dilations = json::array();
  for (int i = 0; i < nam::wavenet::a2_fast::kNumLayers; i++)
  {
    kernel_sizes.push_back(nam::wavenet::a2_fast::kKernelSizes[i]);
    dilations.push_back(nam::wavenet::a2_fast::kDilations[i]);
  }

  json film_inactive = {{"active", false}, {"shift", true}, {"groups", 1}};

  json layer;
  layer["input_size"] = 1;
  layer["condition_size"] = 1;
  layer["channels"] = channels;
  layer["bottleneck"] = channels;
  layer["kernel_sizes"] = kernel_sizes;
  layer["dilations"] = dilations;
  layer["activation"] = activation;
  layer["gating_mode"] = gating_mode;
  layer["secondary_activation"] = secondary;
  layer["head"] = {{"out_channels", 1}, {"kernel_size", nam::wavenet::a2_fast::kHeadKernelSize}, {"bias", true}};
  layer["head1x1"] = {{"active", false}, {"out_channels", 1}, {"groups", 1}};
  layer["layer1x1"] = {{"active", true}, {"groups", 1}};
  layer["conv_pre_film"] = film_inactive;
  layer["conv_post_film"] = film_inactive;
  layer["input_mixin_pre_film"] = film_inactive;
  layer["input_mixin_post_film"] = film_inactive;
  layer["activation_pre_film"] = film_inactive;
  layer["activation_post_film"] = film_inactive;
  layer["layer1x1_post_film"] = film_inactive;
  layer["head1x1_post_film"] = film_inactive;
  layer["groups_input"] = 1;
  layer["groups_input_mixin"] = 1;

  json config;
  config["layers"] = json::array({layer});
  config["head_scale"] = 0.01f;
  return config;
}

// Weight count for the A2 layer array with the given channel count.
// Must match the order and sizes expected by both the generic WaveNet parser
// and A2FastModel::_load_weights.
int a2_weight_count(int channels)
{
  const int bn = channels;
  int total = /*rechannel*/ channels;
  for (int i = 0; i < nam::wavenet::a2_fast::kNumLayers; i++)
  {
    const int K = nam::wavenet::a2_fast::kKernelSizes[i];
    total += bn * channels * K + bn; // conv1d weights + bias
    total += bn; // input mixin (no bias)
    total += channels * bn + channels; // layer1x1 + bias
  }
  total += channels * nam::wavenet::a2_fast::kHeadKernelSize + 1; // head rechannel + bias
  total += 1; // trailing head_scale (read by WaveNet::set_weights_)
  return total;
}

std::vector<float> make_deterministic_weights(int count, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> w(count);
  for (auto& x : w)
    x = dist(rng);
  return w;
}


void select(bool planar) {
#ifdef _WIN32
  _putenv_s("NAM_DISABLE_A2_PLANAR",planar?"0":"1");
#else
  setenv("NAM_DISABLE_A2_PLANAR",planar?"0":"1",1);
#endif
}
struct Result {std::vector<double> times;double sum=0;};
void run(Result& r,int c,int block,int maxBlock,int scale,int rampMode,bool planar,int trial) {
  select(planar);
  auto cfg=build_a2_config(c);
  auto weights=make_deterministic_weights(a2_weight_count(c),17291+c);
  weights.back()=.01f;
  auto target=weights;
  // Dense deltas of modest size; keep head scale stable.
  for(size_t i=0;i+1<target.size();++i)target[i]+=.01f*std::sin(double(i)*.27);
  auto model=create_a2_fast_config(cfg,48000)->create(std::vector<float>(weights),48000);
  auto* mutableWeights=dynamic_cast<MutableWeights*>(model.get());
  if(!mutableWeights)throw std::runtime_error("missing mutable A2");
  model->SetTimeScale(scale);
  model->Reset(48000,maxBlock);
  std::vector<NAM_SAMPLE> in(block),out(block);
  std::vector<float> alphas(block);
  auto* x=in.data();auto* y=out.data();
  for(int j=0;j<block;++j)in[j]=NAM_SAMPLE(.15*std::sin(j*.37)+.07*std::sin(j*.13));
  using clock=std::chrono::steady_clock;
  const int warm=128,iterations=1000;
  bool direction=false;
  for(int i=-warm;i<iterations;++i){
    const int phase=(i+warm)%64;
    bool ramp=rampMode==2 || (rampMode==1&&phase<8);
    auto t0=clock::now();
    if(rampMode&&phase==0){
      direction=!direction;
      mutableWeights->SetWeightRamp(direction?weights:target,direction?target:weights);
    }
    if(rampMode==1&&phase==8)mutableWeights->SetWeights(direction?target:weights);
    if(ramp){
      for(int j=0;j<block;++j)alphas[j]=float(phase*block+j)/float((rampMode==2?64:8)*block);
      mutableWeights->SetBlockAlphas(alphas.data());
    }else mutableWeights->SetBlockAlphas(nullptr);
    model->process(&x,&y,block);
    auto t1=clock::now();
    if(i>=0)r.times.push_back(std::chrono::duration<double,std::micro>(t1-t0).count());
    r.sum+=out[(i+warm)%block];
  }
  mutableWeights->SetBlockAlphas(nullptr);
  if(!std::isfinite(r.sum))throw std::runtime_error("nonfinite model output");
  (void)trial;
}
void print(const Result& r,int block){
  auto sorted=r.times;
  std::sort(sorted.begin(),sorted.end());
  double sum=0;for(double v:sorted)sum+=v;
  auto p=[&](double q){return sorted[static_cast<size_t>(q*(sorted.size()-1))];};
  std::cout<<sum/sorted.size()<<','<<p(.5)<<','<<p(.99)<<','<<p(.999)<<','<<sorted.back()<<','<<sum/sorted.size()*1000/block;
}
}
int main(){
  std::cout<<std::fixed<<std::setprecision(3);
  std::cout<<"channels,block,maxBlock,timeScale,rampMode,backend,mean_us,p50_us,p99_us,p999_us,max_us,mean_ns_per_sample\n";
  for(int c:{3,8})for(int block:{16,32,64,128,256})for(int ramp:{0,1,2}){
    for(int maxBlock:{block,512,2048}){
      if(maxBlock!=block&&block!=64)continue;
      Result prev,planar;
      for(int trial=0;trial<3;++trial){
        if(trial%2){run(planar,c,block,maxBlock,1,ramp,true,trial);run(prev,c,block,maxBlock,1,ramp,false,trial);}
        else{run(prev,c,block,maxBlock,1,ramp,false,trial);run(planar,c,block,maxBlock,1,ramp,true,trial);}
      }
      for(bool p:{false,true}){
        std::cout<<c<<','<<block<<','<<maxBlock<<",1,"<<ramp<<','<<(p?"planar":"legacy")<<',';
        print(p?planar:prev,block);std::cout<<'\n'<<std::flush;
      }
    }
  }
}
