// STREAM triad (a=b+s*c) with MPI, strong scaling: total N elements split over p ranks; memory-bound probe.
// usage: mpirun -np P ./stream_mpi N_total iters rep out.csv
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc,char**argv){
  MPI_Init(&argc,&argv); int r,p; MPI_Comm_rank(MPI_COMM_WORLD,&r); MPI_Comm_size(MPI_COMM_WORLD,&p);
  size_t N=strtoull(argv[1],0,10); int iters=atoi(argv[2]); int rep=atoi(argv[3]);
  size_t n=N/p + (r < (int)(N%p)); std::vector<double> a(n,0.0),b(n,1.0),c(n,2.0); double s=3.0;
  for(size_t i=0;i<n;i++){a[i]=0.0;} // first touch by owner rank
  MPI_Barrier(MPI_COMM_WORLD); double t0=MPI_Wtime();
  for(int k=0;k<iters;k++){ for(size_t i=0;i<n;i++) a[i]=b[i]+s*c[i]; b[k%n]+=a[(k*7)%n]*1e-12; }
  MPI_Barrier(MPI_COMM_WORLD); double t=MPI_Wtime()-t0;
  double tmax; MPI_Reduce(&t,&tmax,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
  double chk=a[n/2]; double cs; MPI_Reduce(&chk,&cs,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
  if(!r){ double bytes=24.0*(double)N*iters; FILE*f=fopen(argv[4],"a");
    fprintf(f,"%d,%d,%zu,%d,%.6f,%.4f,%.3f\n",rep,p,N,iters,tmax,bytes/tmax/1e9,cs); fclose(f); }
  MPI_Finalize(); return 0; }
