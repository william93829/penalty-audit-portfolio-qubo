/* PA exhaustive enumeration (method 1): Gray code over all 2^n strings, n <= 30.
 * E(x) = a.x + sum_{i<j} b_ij x_i x_j ; B = full symmetric matrix (zero diagonal).
 * Outputs: minc[c] = min energy over strings with c ones (c = 0..n);
 *          feasE[], feasCode[] = energy and code of every string with exactly K ones (enumeration order).
 * Energy is recomputed exactly every 4096 steps to bound floating drift.
 */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
static double exactE(int n, const double *a, const double *B, const int *x) {
    double e = 0;
    for (int i = 0; i < n; i++) if (x[i]) { e += a[i]; for (int j = i + 1; j < n; j++) if (x[j]) e += B[i * n + j]; }
    return e;
}
int64_t enum_all(int n, const double *a, const double *B, int K, double *minc, double *feasE, int64_t *feasCode) {
    int x[32] = {0}; double h[32];
    for (int i = 0; i < n; i++) h[i] = a[i];
    for (int c = 0; c <= n; c++) minc[c] = INFINITY;
    double E = 0; int cnt = 0; int64_t nf = 0; uint64_t code = 0;
    minc[0] = 0; if (K == 0) { feasE[nf] = 0; feasCode[nf++] = 0; }
    uint64_t total = 1ULL << n;
    for (uint64_t t = 1; t < total; t++) {
        int i = __builtin_ctzll(t);
        int d = 1 - 2 * x[i];
        E += d * h[i];
        x[i] ^= 1; cnt += d; code ^= (1ULL << i);
        const double *Bi = B + (size_t)i * n;
        for (int j = 0; j < n; j++) h[j] += Bi[j] * d;
        if ((t & 4095) == 0) E = exactE(n, a, B, x);
        if (E < minc[cnt]) minc[cnt] = E;
        if (cnt == K) { feasE[nf] = E; feasCode[nf++] = (int64_t)code; }
    }
    return nf;
}
