// ============================================================================
// matmul_mpi.cpp
// Perkalian matriks C = A x B (n x n, double) dengan MPI.
// Pembagian kerja: dekomposisi baris (row-block).
//   - Rank 0 membuat A dan B
//   - Baris-baris A dibagi ke semua proses dengan MPI_Scatterv
//   - Matriks B dikirim utuh ke semua proses dengan MPI_Bcast
//   - Setiap proses menghitung bagian C miliknya
//   - Hasil dikumpulkan kembali ke rank 0 dengan MPI_Gatherv
//
// Studi kasus ini BANYAK berkomunikasi (B dikirim ke semua proses),
// sehingga cocok untuk melihat pengaruh overhead komunikasi.
//
// Kompilasi : mpicxx -O2 -std=c++17 matmul_mpi.cpp -o matmul_mpi
// Menjalankan: mpirun -np 4 ./matmul_mpi 1000          (tampilan biasa)
//             mpirun -np 4 ./matmul_mpi 1000 --csv    (satu baris CSV)
// ============================================================================
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 1000;
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--csv") == 0) csv = true;
        else n = std::atoi(argv[i]);
    }
    if (n <= 0) {
        if (rank == 0) std::fprintf(stderr, "Ukuran matriks tidak valid\n");
        MPI_Finalize();
        return 1;
    }

    // ---- Pembagian baris: sisa baris dibagikan ke rank awal ----
    std::vector<int> counts(size), displs(size);
    int offset = 0;
    for (int r = 0; r < size; ++r) {
        int rows = n / size + (r < n % size ? 1 : 0);
        counts[r] = rows * n;
        displs[r] = offset;
        offset += counts[r];
    }
    const int localRows = counts[rank] / n;

    // ---- Inisialisasi data (deterministik, agar hasil bisa diverifikasi) ----
    std::vector<double> A, C;
    std::vector<double> B((size_t)n * n);
    if (rank == 0) {
        A.resize((size_t)n * n);
        C.resize((size_t)n * n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                A[(size_t)i * n + j] = ((i * 7 + j * 13) % 100) / 10.0;
                B[(size_t)i * n + j] = ((i * 11 + j * 3) % 100) / 10.0;
            }
    }
    std::vector<double> Alocal((size_t)localRows * n), Clocal((size_t)localRows * n, 0.0);

    // ---- Mulai pengukuran waktu total (komputasi + komunikasi) ----
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    MPI_Scatterv(rank == 0 ? A.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                 Alocal.data(), counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---- Komputasi lokal (urutan loop i-k-j agar ramah cache) ----
    double tc0 = MPI_Wtime();
    for (int i = 0; i < localRows; ++i) {
        double* ci = &Clocal[(size_t)i * n];
        for (int k = 0; k < n; ++k) {
            const double aik = Alocal[(size_t)i * n + k];
            const double* bk = &B[(size_t)k * n];
            for (int j = 0; j < n; ++j) ci[j] += aik * bk[j];
        }
    }
    double computeLocal = MPI_Wtime() - tc0;

    MPI_Gatherv(Clocal.data(), counts[rank], MPI_DOUBLE,
                rank == 0 ? C.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double total = MPI_Wtime() - t0;

    // Waktu komputasi terlama (proses paling lambat menentukan waktu paralel)
    double computeMax = 0.0, totalMax = 0.0;
    MPI_Reduce(&computeLocal, &computeMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total, &totalMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Checksum untuk memastikan hasil sama pada semua jumlah proses
        double checksum = 0.0;
        for (size_t i = 0; i < C.size(); ++i) checksum += C[i];
        double overhead = totalMax - computeMax;
        if (csv) {
            std::printf("matmul,%d,%d,%.6f,%.6f,%.6f,%.6f,,\n", n, size, totalMax, computeMax,
                        overhead, checksum);
        } else {
            std::printf("=== Perkalian Matriks MPI ===\n");
            std::printf("Ukuran matriks     : %d x %d\n", n, n);
            std::printf("Jumlah proses      : %d\n", size);
            std::printf("Waktu total        : %.6f detik\n", totalMax);
            std::printf("Waktu komputasi    : %.6f detik (proses terlama)\n", computeMax);
            std::printf("Overhead komunikasi: %.6f detik (%.1f%%)\n", overhead,
                        totalMax > 0 ? 100.0 * overhead / totalMax : 0.0);
            std::printf("Checksum C         : %.6f\n", checksum);
        }
    }

    MPI_Finalize();
    return 0;
}
