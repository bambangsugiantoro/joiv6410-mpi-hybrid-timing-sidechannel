// Communication-bound kernels: MPI_Allreduce, MPI_Bcast, ping-pong (rank 0 <-> rank p-1) over message sizes.
// usage: mpirun -np P ./comm_mpi rep out.csv      (one CSV line per op, size)
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc,char**argv){
  MPI_Init(&argc,&argv); int r,p; MPI_Comm_rank(MPI_COMM_WORLD,&r); MPI_Comm_size(MPI_COMM_WORLD,&p);
  int rep=atoi(argv[1]); FILE*f=0; if(!r) f=fopen(argv[2],"a");
  size_t sizes[]={8,64,512,4096,32768,262144,2097152,16777216}; 
  for(size_t bytes: sizes){
    size_t cnt=bytes/8; std::vector<double> in(cnt,1.0),out(cnt,0.0);
    int iters = bytes<=4096?2000 : bytes<=262144?500 : bytes<=2097152?100 : 20;
    for(int op=0;op<3;op++){
      if(op==2 && p<2) continue;
      for(int w=0;w<5;w++){ // warm-up
        if(op==0) MPI_Allreduce(in.data(),out.data(),(int)cnt,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        else if(op==1) MPI_Bcast(in.data(),(int)cnt,MPI_DOUBLE,0,MPI_COMM_WORLD);
        else { if(r==0){MPI_Send(in.data(),(int)cnt,MPI_DOUBLE,p-1,0,MPI_COMM_WORLD);MPI_Recv(out.data(),(int)cnt,MPI_DOUBLE,p-1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);} else if(r==p-1){MPI_Recv(out.data(),(int)cnt,MPI_DOUBLE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);MPI_Send(in.data(),(int)cnt,MPI_DOUBLE,0,1,MPI_COMM_WORLD);} }
      }
      MPI_Barrier(MPI_COMM_WORLD); double t0=MPI_Wtime();
      for(int k=0;k<iters;k++){
        if(op==0) MPI_Allreduce(in.data(),out.data(),(int)cnt,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        else if(op==1) MPI_Bcast(in.data(),(int)cnt,MPI_DOUBLE,0,MPI_COMM_WORLD);
        else { if(r==0){MPI_Send(in.data(),(int)cnt,MPI_DOUBLE,p-1,0,MPI_COMM_WORLD);MPI_Recv(out.data(),(int)cnt,MPI_DOUBLE,p-1,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);} else if(r==p-1){MPI_Recv(out.data(),(int)cnt,MPI_DOUBLE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);MPI_Send(in.data(),(int)cnt,MPI_DOUBLE,0,1,MPI_COMM_WORLD);} }
      }
      MPI_Barrier(MPI_COMM_WORLD); double t=(MPI_Wtime()-t0)/iters; double tm; MPI_Reduce(&t,&tm,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
      if(!r){ const char* nm = op==0?"allreduce":op==1?"bcast":"pingpong"; double bw = (op==2? 2.0*bytes: (double)bytes)/tm/1e9;
        fprintf(f,"%d,%d,%s,%zu,%d,%.9f,%.5f\n",rep,p,nm,bytes,iters,tm,bw); }
    }
  }
  if(f) fclose(f); MPI_Finalize(); return 0; }
