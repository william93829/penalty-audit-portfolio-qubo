/* Simulated annealing kernels.
 * S1 sa_flip: single-bit-flip Metropolis on E(x) = a.x + sum_{i<j} b_ij x_i x_j (penalty already in a, B).
 *             Sequential sweep order i = 0..n-1, one beta per sweep. Random uniform start.
 * S2 sa_swap: exchange moves (one selected <-> one unselected, both uniform), n proposals per sweep,
 *             energy without penalty. Random K-subset start.
 * B is the full symmetric n x n matrix (B_ij = b_ij for i<j, zero diagonal), row-major.
 * Build: gcc -O3 -march=native -shared -fPIC -o libsa.so sa.c -lm
 */
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef struct { uint64_t s[4]; } rng_t;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next64(rng_t *r) { /* xoshiro256** */
    uint64_t *s = r->s;
    uint64_t res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static inline double unif(rng_t *r) { return (next64(r) >> 11) * 0x1.0p-53; }
static inline int randint(rng_t *r, int m) { return (int)(unif(r) * m); }

#define NMAX 64

/* acc: accepted proposals; infeas: number of sweeps that END in an infeasible state (sum x != K) */
void sa_flip(int n, const double *a, const double *B, int L, const double *betas, int reads,
             uint64_t seed, int K, int32_t *out, int64_t *acc, int64_t *infeas) {
    int64_t A = 0, I = 0;
    for (int r = 0; r < reads; r++) {
        rng_t g; rng_seed(&g, seed * 1000003ULL + (uint64_t)r);
        int x[NMAX]; double h[NMAX]; int cnt = 0;
        for (int i = 0; i < n; i++) { x[i] = (int)(next64(&g) >> 63); cnt += x[i]; }
        for (int i = 0; i < n; i++) {
            double s = a[i];
            for (int j = 0; j < n; j++) s += B[i * n + j] * x[j];
            h[i] = s;
        }
        for (int t = 0; t < L; t++) {
            double beta = betas[t];
            for (int i = 0; i < n; i++) {
                double dE = (1 - 2 * x[i]) * h[i];
                if (dE <= 0 || unif(&g) < exp(-beta * dE)) {
                    int d = 1 - 2 * x[i];
                    x[i] ^= 1; cnt += d; A++;
                    const double *Bi = B + (size_t)i * n;
                    for (int j = 0; j < n; j++) h[j] += Bi[j] * d;
                }
            }
            if (cnt != K) I++;
        }
        for (int i = 0; i < n; i++) out[(size_t)r * n + i] = x[i];
    }
    *acc = A; *infeas = I;
}

/* check != 0: verify sum x == K after every sweep; violations counted in *viol */
void sa_swap(int n, const double *a, const double *B, int L, const double *betas, int reads,
             uint64_t seed, int K, int check, int32_t *out, int64_t *acc, int64_t *viol) {
    int64_t A = 0, V = 0;
    for (int r = 0; r < reads; r++) {
        rng_t g; rng_seed(&g, seed * 1000003ULL + (uint64_t)r + 0x5A5AULL);
        int perm[NMAX], x[NMAX]; double h[NMAX];
        for (int i = 0; i < n; i++) perm[i] = i;
        for (int i = 0; i < K; i++) { int j = i + randint(&g, n - i); int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp; }
        memset(x, 0, sizeof(x));
        /* sel = perm[0..K-1], uns = perm[K..n-1] */
        for (int i = 0; i < K; i++) x[perm[i]] = 1;
        for (int i = 0; i < n; i++) {
            double s = a[i];
            for (int j = 0; j < n; j++) s += B[i * n + j] * x[j];
            h[i] = s;
        }
        for (int t = 0; t < L; t++) {
            double beta = betas[t];
            for (int m = 0; m < n; m++) {
                int pi = randint(&g, K), pj = K + randint(&g, n - K);
                int i = perm[pi], j = perm[pj];
                double dE = h[j] - h[i] - B[i * n + j];
                if (dE <= 0 || unif(&g) < exp(-beta * dE)) {
                    x[i] = 0; x[j] = 1; A++;
                    const double *Bi = B + (size_t)i * n, *Bj = B + (size_t)j * n;
                    for (int k = 0; k < n; k++) h[k] += Bj[k] - Bi[k];
                    perm[pi] = j; perm[pj] = i;
                }
            }
            if (check) { int c = 0; for (int i = 0; i < n; i++) c += x[i]; if (c != K) V++; }
        }
        for (int i = 0; i < n; i++) out[(size_t)r * n + i] = x[i];
    }
    *acc = A; *viol = V;
}
