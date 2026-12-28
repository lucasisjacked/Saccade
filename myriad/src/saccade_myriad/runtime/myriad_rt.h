/*
 * myriad_rt.h: the parts of a Saccade Myriad simulation that do not depend on the model.
 *
 * Every generated file includes this header and adds the model-specific loops and myr_run(). The context
 * struct below lives from the first run of a network until it is closed, so all files must be built from the
 * same copy of this header.
 *
 * State variables are not kept here. They are numpy arrays owned by Python and passed to myr_run().
 */
#ifndef MYRIAD_RT_H
#define MYRIAD_RT_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* The C library has vector versions of these (libmvec), but its header only offers them under -ffinite-math-only,
   which would turn the NaN checks off. Ask for them directly. They are accurate to a few units in the last place. */
#if defined(__x86_64__) && defined(__GLIBC__)
extern __attribute__((__simd__("notinbranch"))) double exp(double) __THROW;
extern __attribute__((__simd__("notinbranch"))) double log(double) __THROW;
extern __attribute__((__simd__("notinbranch"))) double sin(double) __THROW;
extern __attribute__((__simd__("notinbranch"))) double cos(double) __THROW;
extern __attribute__((__simd__("notinbranch"))) double pow(double, double) __THROW;
#endif
#ifdef __SSE2__
#include <xmmintrin.h>
#endif

#define MYR_API __attribute__((visibility("default")))
#define MYR_INLINE static inline __attribute__((always_inline))
#define MYR_BLOCK 64

/* ---------------------------------------------------------------- random (xoshiro256**) */

typedef struct { uint64_t s[4]; double spare; int has_spare; } rng_t;

MYR_INLINE uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
MYR_INLINE uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s;
    const uint64_t res = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return res;
}
MYR_INLINE double myr_uniform(rng_t *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
MYR_INLINE uint32_t rng_below(rng_t *r, uint32_t m) { return (uint32_t)(((rng_next(r) >> 32) * (uint64_t)m) >> 32); }

/* standard normal, polar method */
static inline double myr_normal(rng_t *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u, v, s;
    do {
        u = 2.0 * myr_uniform(r) - 1.0;
        v = 2.0 * myr_uniform(r) - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    const double f = sqrt(-2.0 * log(s) / s);
    r->spare = v * f; r->has_spare = 1;
    return u * f;
}

static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&x);
    r->has_spare = 0; r->spare = 0.0;
}

/* ---------------------------------------------------------------- functions usable in equations */

/* (exp(x) - 1)/x. A series near zero and exp elsewhere, both of which the compiler can vectorise; expm1 has no
   vector version in common C libraries. Relative error stays near 1e-15. */
MYR_INLINE double myr_exprel(double x) {
    const double s = 1.0 + x*(1.0/2 + x*(1.0/6 + x*(1.0/24 + x*(1.0/120 + x*(1.0/720 + x*(1.0/5040
                   + x*(1.0/40320 + x*(1.0/362880 + x*(1.0/3628800 + x*(1.0/39916800 + x*(1.0/479001600
                   + x*(1.0/6227020800.0 + x*(1.0/87178291200.0)))))))))))));
    const double far = fabs(x) > 0.5 ? x : 1.0;
    const double e = (exp(far) - 1.0) / far;
    return fabs(x) > 0.5 ? e : s;
}
MYR_INLINE double myr_sign(double x) { return (double)((x > 0.0) - (x < 0.0)); }
MYR_INLINE double myr_clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
MYR_INLINE double myr_mod(double a, double b) { const double m = fmod(a, b); return (m != 0.0 && ((m < 0.0) != (b < 0.0))) ? m + b : m; }
#define myr_lt(a, b) ((double)((a) < (b)))
#define myr_le(a, b) ((double)((a) <= (b)))
#define myr_gt(a, b) ((double)((a) > (b)))
#define myr_ge(a, b) ((double)((a) >= (b)))
#define myr_eq(a, b) ((double)((a) == (b)))
#define myr_ne(a, b) ((double)((a) != (b)))
#define myr_and(a, b) ((double)(((a) != 0.0) && ((b) != 0.0)))
#define myr_or(a, b) ((double)(((a) != 0.0) || ((b) != 0.0)))
#define myr_not(a) ((double)((a) == 0.0))

/* ---------------------------------------------------------------- Binomial(n, p)
 * Inversion when n*p is small, transformed rejection (Hormann 1993) otherwise. */

typedef struct {
    int64_t n; double p; int flip; int btrs;
    double pp, q, s, a, r0;
    double spq, b, c, vr, alpha, lpq, h; int64_t m;
} binom_t;

static void binom_init(binom_t *B, int64_t n, double p) {
    memset(B, 0, sizeof *B);
    B->n = n; B->p = p;
    if (p > 0.5) { B->flip = 1; p = 1.0 - p; }
    B->pp = p;
    if (n <= 0 || p <= 0.0) { B->r0 = 1.0; return; }
    B->q = 1.0 - p; B->s = p / B->q; B->a = (double)(n + 1) * B->s;
    if ((double)n * p < 10.0) {
        B->r0 = exp((double)n * log1p(-p));
    } else {
        B->btrs = 1;
        B->spq = sqrt((double)n * p * B->q);
        B->b = 1.15 + 2.53 * B->spq;
        B->a = -0.0873 + 0.0248 * B->b + 0.01 * p;
        B->c = (double)n * p + 0.5;
        B->vr = 0.92 - 4.2 / B->b;
        B->alpha = (2.83 + 5.1 / B->b) * B->spq;
        B->lpq = log(p / B->q);
        B->m = (int64_t)floor((double)(n + 1) * p);
        B->h = lgamma((double)B->m + 1.0) + lgamma((double)(n - B->m) + 1.0);
    }
}

static int64_t binom_draw(const binom_t *B, rng_t *R) {
    int64_t x;
    const int64_t n = B->n;
    if (n <= 0 || B->pp <= 0.0) return B->flip ? n : 0;
    if (!B->btrs) {
        for (;;) {
            double u = myr_uniform(R), r = B->r0;
            x = 0;
            while (u > r) {
                u -= r; x++;
                if (x > n) break;
                r *= (B->a / (double)x - B->s);
            }
            if (x <= n) break;
        }
    } else {
        for (;;) {
            const double u = myr_uniform(R) - 0.5, v = myr_uniform(R);
            const double us = 0.5 - fabs(u);
            const double kf = floor((2.0 * B->a / us + B->b) * u + B->c);
            if (kf < 0.0 || kf > (double)n) continue;
            x = (int64_t)kf;
            if (us >= 0.07 && v <= B->vr) break;
            if (v <= 0.0) continue;
            const double lv = log(v * B->alpha / (B->a / (us * us) + B->b));
            if (lv <= B->h - lgamma((double)x + 1.0) - lgamma((double)(n - x) + 1.0) + (double)(x - B->m) * B->lpq) break;
        }
    }
    return B->flip ? n - x : x;
}

/* Uniform random k-subset of {0..m-1}, written to out (k <= m). mark has m bytes, all zero on entry and exit. */
static void subset_draw(rng_t *R, int64_t m, int64_t k, int32_t *out, uint8_t *mark) {
    if (k <= 0) return;
    if (k * 4 > m) {
        int64_t c = 0;
        for (int64_t i = 0; i < m && c < k; i++)
            if ((double)(m - i) * myr_uniform(R) < (double)(k - c)) out[c++] = (int32_t)i;
        return;
    }
    int64_t c = 0;
    while (c < k) {
        const uint32_t j = rng_below(R, (uint32_t)m);
        if (!mark[j]) { mark[j] = 1; out[c++] = (int32_t)j; }
    }
    for (int64_t i = 0; i < k; i++) mark[out[i]] = 0;
}

/* ---------------------------------------------------------------- growable arrays */

typedef struct { int32_t *d; int64_t n, cap; } myr_vec;

MYR_INLINE int myr_push(myr_vec *v, int32_t x) {
    if (v->n == v->cap) {
        const int64_t cap = v->cap ? v->cap * 2 : 64;
        int32_t *d = (int32_t *)realloc(v->d, sizeof(int32_t) * (size_t)cap);
        if (!d) return -1;
        v->d = d; v->cap = cap;
    }
    v->d[v->n++] = x;
    return 0;
}

/* A spike on its way down a set of synapses: its source i, the next synapse k still to be reached and that
   synapse's delay in steps. A spike stays in the slot of the step it happened in until its last synapse. */
typedef struct { int64_t k; int32_t i, next; } myr_ev;
typedef struct { myr_ev *d; int64_t n, cap; } myr_evvec;
typedef struct { myr_evvec *slot; int64_t len; } myr_queue;

MYR_INLINE int myr_ev_push(myr_evvec *v, int32_t i, int64_t k, int32_t next) {
    if (v->n == v->cap) {
        const int64_t cap = v->cap ? v->cap * 2 : 64;
        myr_ev *d = (myr_ev *)realloc(v->d, sizeof(myr_ev) * (size_t)cap);
        if (!d) return -1;
        v->d = d; v->cap = cap;
    }
    v->d[v->n].i = i; v->d[v->n].k = k; v->d[v->n].next = next; v->n++;
    return 0;
}

/* ---------------------------------------------------------------- context */

typedef struct {
    int64_t n;
    int32_t *spk; int64_t nspk;          /* neurons that spiked in the current step */
    int32_t *act; int64_t nact;          /* sparse update: the neurons that have to be visited */
    uint8_t *touched;
    int sparse;
} myr_pop;

typedef struct { int32_t *id; int64_t *step; int64_t n, cap; } myr_spikemon;
typedef struct { double *data; int64_t nrec, cap, width; } myr_statemon;

typedef struct {
    rng_t rng; int64_t step;
    int npop; myr_pop *pop;
    int nsm; myr_spikemon *sm;
    int ntm; myr_statemon *tm;
    int nq; myr_queue *q;                /* one per set of synapses, for spikes waiting out their delays */
} myr_ctx;

MYR_INLINE void myr_touch(myr_pop *P, int32_t j) {
    if (!P->touched[j]) { P->touched[j] = 1; P->act[P->nact++] = j; }
}

MYR_INLINE int myr_spike_record(myr_spikemon *M, int32_t id, int64_t step) {
    if (M->n == M->cap) {
        const int64_t cap = M->cap ? M->cap * 2 : 4096;
        int32_t *a = (int32_t *)realloc(M->id, sizeof(int32_t) * (size_t)cap);
        if (!a) return -1;
        M->id = a;
        int64_t *b = (int64_t *)realloc(M->step, sizeof(int64_t) * (size_t)cap);
        if (!b) return -1;
        M->step = b; M->cap = cap;
    }
    M->id[M->n] = id; M->step[M->n] = step; M->n++;
    return 0;
}

static double *myr_state_row(myr_statemon *M) {
    if (M->nrec == M->cap) {
        const int64_t cap = M->cap ? M->cap * 2 : 1024;
        double *d = (double *)realloc(M->data, sizeof(double) * (size_t)(cap * (M->width > 0 ? M->width : 1)));
        if (!d) return NULL;
        M->data = d; M->cap = cap;
    }
    return M->data + M->width * M->nrec++;
}

MYR_API void myr_free(myr_ctx *C) {
    if (!C) return;
    for (int p = 0; p < C->npop && C->pop; p++) {
        myr_pop *P = &C->pop[p];
        free(P->spk); free(P->act); free(P->touched);
    }
    for (int i = 0; i < C->nq && C->q; i++) {
        for (int64_t k = 0; C->q[i].slot && k < C->q[i].len; k++) free(C->q[i].slot[k].d);
        free(C->q[i].slot);
    }
    free(C->q);
    for (int i = 0; i < C->nsm && C->sm; i++) { free(C->sm[i].id); free(C->sm[i].step); }
    for (int i = 0; i < C->ntm && C->tm; i++) free(C->tm[i].data);
    free(C->pop); free(C->sm); free(C->tm); free(C);
}

MYR_API myr_ctx *myr_create(uint64_t seed, int npop, const int64_t *n, int nsm, int ntm, const int64_t *widths,
                            int nq, const int64_t *qlen) {
    myr_ctx *C = (myr_ctx *)calloc(1, sizeof *C);
    if (!C) return NULL;
    rng_seed(&C->rng, seed);
    C->npop = npop; C->nsm = nsm; C->ntm = ntm;
    C->pop = (myr_pop *)calloc((size_t)(npop + 1), sizeof(myr_pop));
    C->sm = (myr_spikemon *)calloc((size_t)(nsm + 1), sizeof(myr_spikemon));
    C->tm = (myr_statemon *)calloc((size_t)(ntm + 1), sizeof(myr_statemon));
    C->nq = nq;
    C->q = (myr_queue *)calloc((size_t)(nq + 1), sizeof(myr_queue));
    if (!C->pop || !C->sm || !C->tm || !C->q) { myr_free(C); return NULL; }
    for (int i = 0; i < nq; i++) {
        C->q[i].len = qlen[i];
        C->q[i].slot = (myr_evvec *)calloc((size_t)(qlen[i] + 1), sizeof(myr_evvec));
        if (!C->q[i].slot) { myr_free(C); return NULL; }
    }
    for (int p = 0; p < npop; p++) {
        myr_pop *P = &C->pop[p];
        P->n = n[p];
        P->spk = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n[p] + 1));
        P->act = (int32_t *)malloc(sizeof(int32_t) * (size_t)(n[p] + 1));
        P->touched = (uint8_t *)calloc((size_t)(n[p] + 1), 1);
        if (!P->spk || !P->act || !P->touched) { myr_free(C); return NULL; }
    }
    for (int i = 0; i < ntm; i++) C->tm[i].width = widths[i];
    return C;
}

/* Back to step zero: spikes in flight and monitors are cleared. */
MYR_API void myr_reset(myr_ctx *C, uint64_t seed) {
    rng_seed(&C->rng, seed);
    C->step = 0;
    for (int p = 0; p < C->npop; p++) {
        myr_pop *P = &C->pop[p];
        P->nspk = 0; P->nact = 0; P->sparse = 0;
    }
    for (int i = 0; i < C->nq; i++)
        for (int64_t k = 0; k < C->q[i].len; k++) C->q[i].slot[k].n = 0;
    for (int i = 0; i < C->nsm; i++) C->sm[i].n = 0;
    for (int i = 0; i < C->ntm; i++) C->tm[i].nrec = 0;
}

MYR_API int64_t myr_step(const myr_ctx *C) { return C->step; }
MYR_API int64_t myr_active(const myr_ctx *C, int p) { return C->pop[p].sparse ? C->pop[p].nact : C->pop[p].n; }
MYR_API int64_t myr_spike_count(const myr_ctx *C, int i) { return C->sm[i].n; }
MYR_API void myr_spike_copy(const myr_ctx *C, int i, int64_t *step, int32_t *id) {
    if (C->sm[i].n) {
        memcpy(step, C->sm[i].step, sizeof(int64_t) * (size_t)C->sm[i].n);
        memcpy(id, C->sm[i].id, sizeof(int32_t) * (size_t)C->sm[i].n);
    }
}
MYR_API void myr_spike_clear(myr_ctx *C, int i) { C->sm[i].n = 0; }
MYR_API int64_t myr_state_count(const myr_ctx *C, int i) { return C->tm[i].nrec; }
MYR_API void myr_state_copy(const myr_ctx *C, int i, double *out) {
    if (C->tm[i].nrec) memcpy(out, C->tm[i].data, sizeof(double) * (size_t)(C->tm[i].nrec * C->tm[i].width));
}
MYR_API void myr_state_clear(myr_ctx *C, int i) { C->tm[i].nrec = 0; }

/* ---------------------------------------------------------------- Poisson input
 * Each listed neuron has n_in independent sources; every event adds `weight` to one state variable.
 * Brian2's PoissonInput does the same thing. */

typedef struct {
    int64_t m, n_in;
    binom_t all;            /* events over all sources */
    int ntab; uint64_t tab[40];
} myr_drive;

static void myr_drive_prepare(myr_drive *D, int64_t m, int64_t n_in, double p) {
    D->m = m; D->n_in = n_in; D->ntab = 0;
    binom_init(&D->all, m * n_in, p);
    if (n_in > 1 && p < 1.0 && (double)n_in * p >= 0.25) {
        /* Binomial(n_in, p) as thresholds on a 64-bit uniform; ends where the tail is below 1e-15. */
        double pm = exp((double)n_in * log1p(-p)), cdf = 0.0;
        int nt = 0;
        for (int64_t k = 0; k < n_in && nt < 40; k++) {
            cdf += pm;
            D->tab[nt++] = cdf >= 1.0 ? UINT64_MAX : (uint64_t)(cdf * 18446744073709551616.0);
            if (1.0 - cdf < 1e-15) break;
            pm *= (double)(n_in - k) / (double)(k + 1) * (p / (1.0 - p));
        }
        D->ntab = (nt < 40 || 1.0 - cdf < 1e-15) ? nt : 0;
    }
}

/* x is the target variable. A neuron whose `until` is later than the current step is refractory and ignores the
   input (NULL: always accept). tmp and cnt have m entries and mark m bytes, all zeroed by the caller once. */
static void myr_drive_apply(const myr_drive *D, rng_t *R, const int32_t *ids, double weight, double *x,
                            const double *until, double step, myr_pop *P, int32_t *tmp, int32_t *cnt, uint8_t *mark) {
    const int64_t m = D->m;
#define MYR_HIT(j, amount) do { \
        const int32_t j_ = (j); \
        if (!until || until[j_] <= step) { x[j_] += (amount); if (P->sparse) myr_touch(P, j_); } \
    } while (0)
    if (D->n_in > 1 && D->ntab > 0) {
        const uint64_t t0 = D->tab[0];
        for (int64_t i = 0; i < m; i++) {
            const uint64_t u = rng_next(R);
            if (u < t0) continue;
            int k = 1;
            while (k < D->ntab && u >= D->tab[k]) k++;
            MYR_HIT(ids[i], weight * (double)k);
        }
        return;
    }
    const int64_t ev = binom_draw(&D->all, R);
    if (ev == 0) return;
    if (D->n_in == 1) {
        if (ev == m) {
            for (int64_t i = 0; i < m; i++) MYR_HIT(ids[i], weight);
        } else {
            subset_draw(R, m, ev, tmp, mark);
            for (int64_t k = 0; k < ev; k++) MYR_HIT(ids[tmp[k]], weight);
        }
        return;
    }
    /* several sources per neuron, few events: draw the sources that fired, without repeats */
    int64_t done = 0, nt = 0;
    while (done < ev) {
        const int64_t i = (int64_t)rng_below(R, (uint32_t)m);
        const uint64_t k = (uint64_t)rng_below(R, (uint32_t)D->n_in);
        /* sources on one neuron are interchangeable, so call the first cnt[i] of them taken */
        if (cnt[i] && k < (uint64_t)cnt[i]) continue;
        if (!cnt[i]) tmp[nt++] = (int32_t)i;
        cnt[i]++; done++;
    }
    for (int64_t t = 0; t < nt; t++) {
        const int32_t i = tmp[t];
        MYR_HIT(ids[i], weight * (double)cnt[i]);
        cnt[i] = 0;
    }
#undef MYR_HIT
}

/* ---------------------------------------------------------------- source populations */

/* n neurons that each fire with probability p in every step */
static void myr_poisson_uniform(myr_ctx *C, myr_pop *P, double p, uint8_t *mark) {
    binom_t B;
    binom_init(&B, P->n, p);
    const int64_t k = binom_draw(&B, &C->rng);
    subset_draw(&C->rng, P->n, k, P->spk, mark);
    P->nspk = k;
}

static void myr_poisson_each(myr_ctx *C, myr_pop *P, const double *rate, double dt_s) {
    int64_t ns = 0;
    for (int64_t i = 0; i < P->n; i++)
        if (myr_uniform(&C->rng) < rate[i] * dt_s) P->spk[ns++] = (int32_t)i;
    P->nspk = ns;
}

/* spikes at given steps; step_of is sorted */
static void myr_train(myr_ctx *C, myr_pop *P, const int64_t *step_of, const int32_t *id, int64_t len) {
    int64_t lo = 0, hi = len;
    while (lo < hi) { const int64_t mid = (lo + hi) / 2; if (step_of[mid] < C->step) lo = mid + 1; else hi = mid; }
    int64_t ns = 0;
    for (; lo < len && step_of[lo] == C->step; lo++) P->spk[ns++] = id[lo];
    P->nspk = ns;
}

#endif
