// End-to-end exploratory benchmark; no production backend defaults changed.
#include <algorithm>
#include <array>
#include <utility>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "NAM/get_dsp.h"
#include "NAM/linear.h"
#include "NAM/wavenet/a2_fast.h"
#include "NAM/wavenet/a2_planar.h"
#include "NAM/wavenet/model.h"

using nlohmann::json;
using Sample = NAM_SAMPLE;
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<nam::DSP>;
using Mutable = nam::wavenet::a2_fast::MutableWeights;

static void env(const char* key, const char* value)
{
#ifdef _WIN32
  _putenv_s(key, value);
#else
  if (*value) setenv(key, value, 1);
  else unsetenv(key);
#endif
}
static void check(bool valid, const std::string& message)
{
  if (!valid) throw std::runtime_error(message);
}
static json load(const char* file)
{
  std::ifstream input(file);
  check(bool(input), std::string("Cannot open ") + file);
  json j; input >> j; return j;
}
static Model wave(const json& model, const std::string& backend)
{
  env("NAM_CONV_BACKEND", backend == "tiled" || backend == "generic-tiled" ? "tiled" : "");
  env("NAM_DISABLE_A2_PLANAR", backend == "interleaved" ? "1" : "");
  env("NAM_A2_PLANAR_ISA", backend == "neon" || backend == "a72" || backend == "a76" ? backend.c_str() : "");
  const auto& config = model.at("config");
  const auto weights = model.at("weights").get<std::vector<float>>();
  nam::ScopedPrewarmOnResetDefault noPrewarm(false);
  Model dsp;
  if (backend == "generic" || backend == "generic-tiled")
    dsp = nam::wavenet::parse_config_json(config, 48000).create(weights, 48000);
  else
    dsp = nam::wavenet::create_config(config, 48000)->create(weights, 48000);
  if (backend == "tiled" || backend == "planar" || backend == "interleaved" ||
      backend == "neon" || backend == "a72" || backend == "a76")
    check(nam::wavenet::a2_fast::is_a2_fast_dsp(dsp.get()), "Expected specialized A2 for " + backend);
  return dsp;
}
static void init(nam::DSP& dsp, int scale, int frames)
{
  dsp.SetPrewarmOnReset(false);
  dsp.SetTimeScale(scale);
  dsp.Reset(48000 * scale, frames);
  const Sample dc = .023;
  dsp.prewarm(&dc);
}
static void process(nam::DSP& dsp, Sample* input, Sample* output, int frames)
{
  dsp.process(&input, &output, frames);
}
static double verify(nam::DSP& ref, nam::DSP& candidate, int scale)
{
  init(ref, scale, 128); init(candidate, scale, 128);
  std::vector<Sample> in(128), a(128), b(128);
  double maxError=0, signal=0, error=0;
  int offset=0;
  for (int block=0; block<600; ++block)
  {
    const int frames = std::array<int,7>{1,7,16,31,64,127,128}[block%7];
    for (int f=0; f<frames; ++f)
      in[f] = .13*std::sin((offset+f)*.017) + .11*std::cos((offset+f)*.077);
    process(ref,in.data(),a.data(),frames); process(candidate,in.data(),b.data(),frames);
    for (int f=0; f<frames; ++f)
    {
      check(std::isfinite(a[f]) && std::isfinite(b[f]), "Non-finite model output");
      const double d=double(a[f])-b[f];
      maxError=std::max(maxError,std::abs(d)); error+=d*d; signal+=double(a[f])*a[f];
    }
    offset+=frames;
  }
  check(maxError < 2e-3 && error <= 1e-7*std::max(signal,1e-6),
        "Numerical parity failed: max=" + std::to_string(maxError) + " ESR=" + std::to_string(error/std::max(signal,1e-6)));
  return maxError;
}

struct Entry
{
  std::string backend;
  Model dsp;
  std::vector<double> times;
  double maxError=0;
};
static double quantile(const std::vector<double>& sorted, double q)
{
  return sorted[std::min(sorted.size()-1, static_cast<size_t>(std::ceil(q*sorted.size())-1))];
}
static void compare(const std::string& name, const std::string& scenario, std::vector<Entry> entries,
                    int frames, int scale, int blocks, const std::vector<float>* rampWeights = nullptr)
{
  const int samples=frames*scale; // host frames vs internal oversampled frames
  std::vector<Sample> input(samples), output(samples);
  std::vector<float> alphas(samples), target;
  if (rampWeights)
  {
    target=*rampWeights;
    for (size_t i=0; i<target.size(); ++i)
      target[i] *= 1.f+.002f*float(int(i%9)-4);
    for (int f=0;f<samples;++f) alphas[f]=float(f+1)/samples;
  }
  // All variants run equal signals. Skip prewarm/initialization and allocations
  // from per-block timings. Interleave rounds to reduce VM/thermal bias.
  for (auto& e: entries)
  {
    init(*e.dsp,scale,samples);
    e.times.reserve(blocks);
  }
  for (int round=-1; round<5; ++round)
  {
    const int count=round<0 ? 500 : blocks/5+(round<blocks%5);
    for (size_t order=0; order<entries.size(); ++order)
    {
      auto& e=entries[(order+static_cast<size_t>(round+1))%entries.size()];
      for (int b=0;b<count;++b)
      {
        const int time=(std::max(round,0)*blocks/5+b)*samples;
        for (int f=0;f<samples;++f) input[f]=.2*std::sin((time+f)*.014)+.07*std::cos((time+f)*.067);
        auto* m=rampWeights?dynamic_cast<Mutable*>(e.dsp.get()):nullptr;
        if (rampWeights) check(m!=nullptr,"Missing mutable A2 interface");
        const auto start=Clock::now();
        if (m)
        {
          m->SetWeightRamp(b%2?target:*rampWeights,b%2?*rampWeights:target);
          m->SetBlockAlphas(alphas.data());
        }
        process(*e.dsp,input.data(),output.data(),samples);
        const auto end=Clock::now();
        if (m) m->SetBlockAlphas(nullptr);
        if (round>=0) e.times.push_back(std::chrono::duration<double,std::micro>(end-start).count());
      }
    }
  }
  // The DSP deadline is the host callback duration, not the oversampled buffer duration.
  const double deadline=frames*1e6/48000;
  for (auto& e:entries)
  {
    std::sort(e.times.begin(),e.times.end());
    const double mean=std::accumulate(e.times.begin(),e.times.end(),0.)/e.times.size();
    const auto misses=std::distance(std::upper_bound(e.times.begin(),e.times.end(),deadline),e.times.end());
    std::cout << name << ',' << scenario << ',' << e.backend << ',' << frames << ',' << scale << ','
              << e.times.size() << ',' << std::fixed << std::setprecision(4) << mean << ','
              << quantile(e.times,.50) << ',' << quantile(e.times,.99) << ',' << quantile(e.times,.999) << ','
              << quantile(e.times,.9999) << ',' << e.times.back() << ',' << misses << ','
              << deadline/mean << ',' << std::scientific << e.maxError << '\n';
  }
  std::cout.flush();
}

static std::vector<Entry> waves(const json& j, const std::vector<std::string>& backends, int scale)
{
  std::vector<Entry> entries;
  auto ref=wave(j,"generic");
  for (const auto& backend:backends)
  {
    auto dsp=wave(j,backend);
    const double err=verify(*ref,*dsp,scale);
    entries.push_back({backend,std::move(dsp),{},err});
  }
  return entries;
}
static void verifyRamps(const json& j)
{
  const auto weights=j.at("weights").get<std::vector<float>>();
  auto target=weights;
  for (size_t i=0;i<target.size();++i) target[i] *= 1.f + .01f*float(int(i%7)-3);
  auto a=wave(j,"interleaved"), b=wave(j,"tiled");
  auto* ma=dynamic_cast<Mutable*>(a.get()); auto* mb=dynamic_cast<Mutable*>(b.get());
  check(ma&&mb,"Mutable DSP missing");
  init(*a,2,128); init(*b,2,128);
  std::vector<float> alpha(128);
  std::vector<Sample> input(128), x(128), y(128);
  for (int block=0;block<300;++block)
  {
    const int frames=std::array<int,4>{7,32,63,128}[block%4];
    for (int f=0;f<frames;++f) {alpha[f]=float(f+1)/frames; input[f]=.17*std::sin((block*128+f)*.03);}
    for (auto m:{ma,mb}) {m->SetWeightRamp(block%2?weights:target,block%2?target:weights); m->SetBlockAlphas(alpha.data());}
    process(*a,input.data(),x.data(),frames); process(*b,input.data(),y.data(),frames);
    for (int f=0;f<frames;++f) check(std::isfinite(x[f])&&std::isfinite(y[f])&&std::abs(x[f]-y[f])<2e-3,"A2 ramp parity");
    ma->SetBlockAlphas(nullptr); mb->SetBlockAlphas(nullptr);
  }
}
static void linearCases(int blocks, bool verifyOnly)
{
  for (int taps: {128,1024,4096,48000})
  {
    std::vector<float> w(taps+1);
    for (int i=0;i<taps;++i) w[i]=.005f*std::exp(-4.f*i/taps)*std::cos(i*.071f);
    w[0]+=.15f; w[taps]=.01f;
    using I=nam::LinearImplementation;
    auto create=[&](I impl){return std::make_unique<nam::Linear>(1,1,taps,true,w,48000,impl);};
    for (int scale:{1,2})
    {
      std::vector<Entry> entries;
      auto ref=create(I::Direct);
      for (auto impl:{I::Direct,I::FFT,I::PFFFT})
      {
        auto dsp=create(impl);
        const auto err=verify(*ref,*dsp,scale);
        entries.push_back({nam::linear::implementation_to_string(impl),std::move(dsp),{},err});
      }
      if (!verifyOnly && scale==1)
        compare("Linear-"+std::to_string(taps),"stationary",std::move(entries),64,1,blocks);
    }
  }
  // Stereo and one-to-many/many-to-one, including nonzero prewarm and resampling.
  for (const auto [ni,no]:{std::pair{2,2},std::pair{1,2},std::pair{2,1}})
  {
    constexpr int taps=4096, n=33;
    const int kernels=ni==no?1:std::max(ni,no), biases=ni==no?1:no;
    std::vector<float> w(taps*kernels+biases,.0002f);
    for (int i=0;i<kernels;++i) w[i*taps]=.1f*(i+1);
    nam::Linear fft(ni,no,taps,true,w,48000,nam::LinearImplementation::FFT);
    nam::Linear pffft(ni,no,taps,true,w,48000,nam::LinearImplementation::PFFFT);
    Sample dc[2]={.03,-.05}, input[2][n]{}, a[2][n]{}, b[2][n]{};
    Sample* ip[2]={input[0],input[1]}, *ap[2]={a[0],a[1]}, *bp[2]={b[0],b[1]};
    for(auto* dsp:{&fft,&pffft}) {dsp->SetPrewarmOnReset(false); dsp->Reset(96000,n); dsp->prewarm(dc);}
    for(int k=0;k<600;++k)
    {
      for(int f=0;f<n;++f) {input[0][f]=.1*std::sin((k*n+f)*.043); input[1][f]=.2*std::cos((k*n+f)*.057);}
      fft.process(ip,ap,n); pffft.process(ip,bp,n);
      for(int c=0;c<no;++c) for(int f=0;f<n;++f)
        check(std::abs(a[c][f]-b[c][f])<2e-5,"multichannel PFFFT parity");
    }
  }
}

int main(int argc,char** argv)
{
  try
  {
    int blocks=25000; bool verifyOnly=false;
    for(int i=1;i<argc;++i)
      if(std::string(argv[i])=="--verify-only") verifyOnly=true;
      else if(std::string(argv[i])=="--blocks" && i+1<argc) blocks=std::stoi(argv[++i]);
      else throw std::runtime_error("Usage: bench_upstream_backends [--verify-only] [--blocks N]");
    check(blocks>=5,"At least five blocks required");
    std::cout<<"model,scenario,backend,host_frames,oversampling,blocks,mean_us,p50_us,p99_us,p99_9_us,p99_99_us,max_us,deadline_misses,rtf_mean,max_abs_error\n";
    const auto model=load("example_models/A2.nam");
    for (auto& item:model.at("config").at("submodels"))
    {
      const auto j=item.at("model");
      const int channels=j["config"]["layers"][0]["channels"];
      const std::string name=channels==3?"A2-Lite":"A2-Full";
      std::vector<std::string> existing={"generic","generic-tiled","interleaved","planar","tiled"};
#if defined(__aarch64__) || defined(_M_ARM64)
      existing.insert(existing.end(),{"neon","a72","a76"});
#endif
      verifyRamps(j);
      if (verifyOnly) {waves(j,existing,1);waves(j,existing,2);}
      else
      {
        for(int frames:{16,32,64,128}) compare(name,"stationary",waves(j,existing,1),frames,1,blocks);
        compare(name,"stationary",waves(j,existing,2),64,2,blocks);
        const auto weights=j["weights"].get<std::vector<float>>();
        compare(name,"weight-ramp",waves(j,{"interleaved","planar","tiled"},1),64,1,blocks,&weights);
      }
      for(const std::string activation:{"Tanh","Fasttanh"})
      {
        auto modified=j;
        for(auto& a:modified["config"]["layers"][0]["activation"]) a={{"type",activation}};
        if (verifyOnly) {waves(modified,{"generic","generic-tiled","tiled"},1);waves(modified,{"generic","generic-tiled","tiled"},2);}
        else compare(name+"-"+activation,"stationary",waves(modified,{"generic","generic-tiled","tiled"},1),64,1,blocks);
      }
    }
    for (const char* path:{"example_models/wavenet_a1_standard.nam","example_models/wavenet.nam"})
    {
      const auto j=load(path);
      if (verifyOnly) {waves(j,{"generic","generic-tiled"},1);waves(j,{"generic","generic-tiled"},2);}
      else for(int frames:{16,32,64,128}) compare(path,"stationary",waves(j,{"generic","generic-tiled"},1),frames,1,blocks);
    }
    linearCases(blocks,verifyOnly);
    std::cerr<<"All numerical checks passed\n";
    return 0;
  }
  catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
