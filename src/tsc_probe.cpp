// Timing side-channel probe (defensive measurement study).
// ranks [0,K)   = observers: run fixed work quanta and record the duration of each quantum.
// ranks [K,np)  = co-runner "tenant" with a workload class given on the command line.
// Observers never read tenant memory or messages; they only time their own work.
// Usage: mpirun -np P ./tsc_probe <K_observers> <class> <duration_s> <out_prefix> <rep>
//   class: idle | compute | memory | comm | mixed
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <chrono>
#include <thread>
#include <random>
using clk = std::chrono::steady_clock;
static inline double now(){ return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }

static volatile double sink;
static double quantum_work(std::vector<double>& buf){   // ~100-300 us: FP chain + small cache walk
  double x = 1.0001;
  for(int i=0;i<20000;i++) x = x*1.0000001 + 1e-9;
  size_t n = buf.size(); double s=0;
  for(size_t i=0;i<n;i+=8) s += buf[i];
  return x + s;
}
static void tenant(const std::string& cls, MPI_Comm tc, double dur){
  size_t N = (size_t)1<<25; // 32M doubles = 256 MB per array
  std::vector<double> a,b,c; std::vector<double> msg(1<<18,1.0), out(1<<18);
  if(cls=="memory"||cls=="mixed"){ a.assign(N,1.0); b.assign(N,2.0); c.assign(N,0.0); }
  double t0=now(); double x=1.0; long it=0;
  for(;;){
    int done = (now()-t0 >= dur);
    if(cls=="comm"){ int g; MPI_Allreduce(&done,&g,1,MPI_INT,MPI_MAX,tc); if(g) break; }
    else if(done) break;
    if(cls=="idle"){ std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    else if(cls=="compute"){ for(int i=0;i<2000000;i++) x = x*1.0000001+1e-9; sink=x; }
    else if(cls=="memory"){ for(size_t i=0;i<N;i++) c[i]=a[i]+3.0*b[i]; sink=c[N/2]; }
    else if(cls=="comm"){ MPI_Allreduce(msg.data(),out.data(),(int)msg.size(),MPI_DOUBLE,MPI_SUM,tc); }
    else if(cls=="mixed"){
      if(it%2==0){ for(size_t i=0;i<N;i++) c[i]=a[i]+3.0*b[i]; }
      else { for(int i=0;i<2000000;i++) x = x*1.0000001+1e-9; sink=x; }
    }
    it++;
  }
}
int main(int argc,char**argv){
  MPI_Init(&argc,&argv);
  int rank,np; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&np);
  if(argc<6){ if(!rank) fprintf(stderr,"usage: K class duration_s out_prefix rep\n"); MPI_Finalize(); return 1; }
  int K=atoi(argv[1]); std::string cls=argv[2]; double dur=atof(argv[3]); std::string pre=argv[4]; int rep=atoi(argv[5]);
  int isObs = rank<K;
  MPI_Comm sub; MPI_Comm_split(MPI_COMM_WORLD, isObs?0:1, rank, &sub);
  MPI_Barrier(MPI_COMM_WORLD);
  if(isObs){
    std::vector<double> buf(1<<14,1.0); // 128 KB working set
    for(int i=0;i<2000;i++) sink=quantum_work(buf); // warm-up
    std::vector<double> t, ts; t.reserve(4000000); ts.reserve(4000000);
    double T0=now();
    for(;;){ double a=now(); if(a-T0>=dur) break; sink=quantum_work(buf); double b=now(); t.push_back((b-a)*1e6); ts.push_back(a-T0); }
    char fn[512]; snprintf(fn,sizeof fn,"%s_%s_rep%02d_obs%02d.csv",pre.c_str(),cls.c_str(),rep,rank);
    FILE*f=fopen(fn,"w"); fprintf(f,"t_start_s,dur_us\n"); for(size_t q=0;q<t.size();q++) fprintf(f,"%.6f,%.3f\n",ts[q],t[q]); fclose(f);
  } else tenant(cls,sub,dur+0.5);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize(); return 0;
}
