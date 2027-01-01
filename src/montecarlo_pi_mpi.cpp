// ============================================================================
// montecarlo_pi_mpi.cpp
// Estimasi nilai pi dengan metode Monte Carlo menggunakan MPI.
//   - Sejumlah S titik acak (x, y) di persegi [0,1] x [0,1]
//   - Hitung titik yang jatuh di dalam seperempat lingkaran (x^2 + y^2 <= 1)
//   - pi ~= 4 * (titik di dalam) / S
// Setiap proses membangkitkan S/p titik sendiri dengan seed berbeda, lalu
// hasilnya dijumlahkan dengan satu MPI_Reduce.
//
// Studi kasus ini HAMPIR TANPA komunikasi (embarrassingly parallel), sehingga
// menjadi pembanding yang baik untuk perkalian matriks.
//
// Kompilasi : mpicxx -O2 -std=c++17 montecarlo_pi_mpi.cpp -o montecarlo_pi_mpi
// Menjalankan: mpirun -np 4 ./montecarlo_pi_mpi 100000000 [--csv]
// ============================================================================
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long samples = 100000000LL;
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) csv = true;
        else samples = std::atoll(argv[i]);
    }
    if (samples <= 0) {
        if (rank == 0) std::fprintf(stderr, "Jumlah sampel tidak valid\n");
        MPI_Finalize();
        return 1;
    }

    // Pembagian sampel: sisa dibagikan ke rank awal
    long long local = samples / size + (rank < samples % size ? 1 : 0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    // ---- Komputasi lokal ----
    double tc0 = MPI_Wtime();
    std::mt19937_64 rng(20261006ULL + 1000003ULL * (unsigned long long)rank);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    long long inside = 0;
    for (long long i = 0; i < local; ++i) {
        double x = dist(rng), y = dist(rng);
        if (x * x + y * y <= 1.0) ++inside;
    }
    double computeLocal = MPI_Wtime() - tc0;

    // ---- Komunikasi: hanya satu reduksi ----
    long long insideTotal = 0;
    MPI_Reduce(&inside, &insideTotal, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    double total = MPI_Wtime() - t0;
    double computeMax = 0.0, totalMax = 0.0;
    MPI_Reduce(&computeLocal, &computeMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total, &totalMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double pi = 4.0 * (double)insideTotal / (double)samples;
        double err = std::fabs(pi - M_PI);
        double overhead = totalMax - computeMax;
        if (csv) {
            std::printf("montecarlo_pi,%lld,%d,%.6f,%.6f,%.6f,%.10f,,\n", samples, size, totalMax,
                        computeMax, overhead, pi);
        } else {
            std::printf("=== Estimasi Pi Monte Carlo MPI ===\n");
            std::printf("Jumlah sampel      : %lld\n", samples);
            std::printf("Jumlah proses      : %d\n", size);
            std::printf("Estimasi pi        : %.10f (galat %.2e)\n", pi, err);
            std::printf("Waktu total        : %.6f detik\n", totalMax);
            std::printf("Waktu komputasi    : %.6f detik (proses terlama)\n", computeMax);
            std::printf("Overhead komunikasi: %.6f detik\n", overhead);
        }
    }

    MPI_Finalize();
    return 0;
}
