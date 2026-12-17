/*
 * saccade_core.c: simulation core for Saccade Mark II.
 *
 * Clock-driven simulation of leaky integrate-and-fire populations on one fixed
 * time step. Units are ms and mV. The step order follows Brian2:
 *
 *   1. state update of every neuron population (a neuron that is refractory
 *      keeps the variables that are flagged "unless refractory")
 *   2. threshold: a neuron spikes if v > v_th and it is not refractory
 *      (Poisson and spike-train populations produce their spikes here)
 *   3. synapses: spikes that were emitted `delay` steps ago are delivered,
 *      then Poisson drives are applied. Input to a flagged variable of a
 *      refractory neuron (or one that spiked in this step) is discarded.
 *   4. reset of the neurons that spiked in this step
 *   5. monitors
 *
 * Spikes are kept in a short history per population and delivered from
 * compressed-row tables that are grouped by delay, so a spike is looked up
 * once per delay group and the weights are read in order.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#if defined(_WIN32)
#define SAC_API __declspec(dllexport)
#else
#define SAC_API __attribute__((visibility("default")))
#endif

#define BLOCK 64

#ifdef SAC_PROFILE
#include <time.h>
static double g_prof[8];
static inline double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define PROF_BEGIN double prof_t0_ = now_s();
#define PROF_END(k) do { double t1_ = now_s(); g_prof[k] += t1_ - prof_t0_; prof_t0_ = t1_; } while (0)
SAC_API void sac_profile(double *out) { for (int i = 0; i < 8; i++) out[i] = g_prof[i]; }
#else
#define PROF_BEGIN
#define PROF_END(k)
#endif

enum { KIND_NEURON = 0, KIND_POISSON = 1, KIND_TRAIN = 2 };
enum { MODEL_DELTA = 0, MODEL_CUBA = 1, MODEL_COBA = 2 };
enum { METHOD_EXACT = 0, METHOD_EULER = 1, METHOD_EXPEULER = 2 };
enum { PORT_V = 0, PORT_GE = 1, PORT_GI = 2 };
enum { MODE_DENSE = 0, MODE_SPARSE = 1, MODE_AUTO = 2 };
enum { VAR_V = 0, VAR_GE = 1, VAR_GI = 2 };

static char g_err[512];
static int fail(const char *msg) {
    snprintf(g_err, sizeof g_err, "%s", msg);
    return -1;
}
SAC_API const char *sac_last_error(void) { return g_err; }

/* ---------------------------------------------------------------- random */

typedef struct { uint64_t s[4]; } rng_t;

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s;
    const uint64_t res = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return res;
}
/* uniform in [0, 1) */
static inline double rng_u(rng_t *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
static uint64_t splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&x);
}

/* Binomial(n, p): inversion when n*p is small, transformed rejection (Hormann 1993) otherwise. */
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
            double u = rng_u(R), r = B->r0;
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
            const double u = rng_u(R) - 0.5, v = rng_u(R);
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

/* A uniform integer in [0, m) from the upper 32 bits of a draw (m < 2^32); the bias is below 2^-32 * m. */
static inline uint32_t rng_below(rng_t *r, uint32_t m) { return (uint32_t)(((rng_next(r) >> 32) * (uint64_t)m) >> 32); }

/* Uniform random k-subset of {0..m-1}, written to out (k <= m). mark has m bytes, all zero on entry and exit. */
static void subset_draw(rng_t *R, int64_t m, int64_t k, int32_t *out, uint8_t *mark) {
    if (k <= 0) return;
    if (k * 4 > m) { /* selection sampling, O(m) */
        int64_t c = 0;
        for (int64_t i = 0; i < m && c < k; i++)
            if ((double)(m - i) * rng_u(R) < (double)(k - c)) out[c++] = (int32_t)i;
        return;
    }
    rng_t r = *R;
    int64_t c = 0;
    while (c < k) {
        const uint32_t j = rng_below(&r, (uint32_t)m);
        if (!mark[j]) { mark[j] = 1; out[c++] = (int32_t)j; }
    }
    for (int64_t i = 0; i < k; i++) mark[out[i]] = 0;
    *R = r;
}

/* ---------------------------------------------------------------- structures */

/* Parameters passed from Python. All fields are 8 bytes wide so the layout is the same everywhere. */
typedef struct {
    int64_t kind, n, model, method;
    int64_t flag_v, flag_ge, flag_gi, reset_g;
    int64_t mode;
    int64_t ref_steps;            /* refractory period in steps (used when ref_arr is NULL) */
    const int32_t *ref_arr;       /* per-neuron refractory steps, or NULL */
    double v_rest, v_reset, v_th, tau_m, tau_e, tau_i, E_e, E_i;
    double i_ext;                 /* constant input, in mV */
    const double *i_ext_arr;      /* per-neuron input, or NULL */
    double rate_hz;               /* Poisson populations */
    int64_t train_len;
    const int64_t *train_step;    /* spike-train populations: steps in ascending order */
    const int32_t *train_id;
} sac_pop_params;

typedef struct {
    int64_t delay;
    int64_t nrows;
    const int64_t *rowptr;
    const int32_t *post;
    const double *w;
} sgroup_t;

typedef struct {
    int32_t kind, n, model, method;
    int32_t flag_v, flag_ge, flag_gi, reset_g;
    int32_t mode, sparse_on, has_out;
    double dt, v_rest, v_reset, v_th, E_e, E_i;
    double Av, De, Di, Ae, Ai;    /* exact propagators */
    double c_euler_v, c_euler_e, c_euler_i, inv_tm;
    double i_ext; const double *i_ext_arr;
    int32_t ref0; const int32_t *ref_arr;
    double *v, *ge, *gi;
    double *nrd; uint8_t *nref;           /* 1 when the neuron is not refractory (as double and as byte) */
    int64_t wake_len; int32_t **wake; int64_t *wake_n, *wake_cap;   /* neurons whose refractory period ends at a given step */
    int32_t *spk; int64_t nspk;
    /* sparse bookkeeping */
    int32_t *act; int64_t nact; uint8_t *touched;
    /* spike history ring */
    int64_t hist_len; int32_t **hist; int64_t *hist_n; int64_t *hist_cap;
    /* Poisson */
    binom_t binom; uint8_t *mark;
    /* spike train */
    int64_t train_len, train_pos; const int64_t *train_step; const int32_t *train_id;
} pop_t;

typedef struct {
    int32_t src, dst, port, ngroups;
    sgroup_t *groups;
} proj_t;

typedef struct {
    int32_t dst, port, m;
    int64_t n_in;
    const int32_t *ids;
    double weight;
    binom_t binom;
    uint8_t *mark; int32_t *tmp; int32_t *cnt;
    int ntab; uint64_t tab[40];   /* inverse-CDF table of Binomial(n_in, p), used when many neurons get events each step */
} drive_t;

typedef struct {
    int32_t pop; uint8_t *mask;
    int64_t n, cap; int64_t *t; int32_t *id;
} spikemon_t;

typedef struct {
    int32_t pop, var, nids; int32_t *ids;
    int64_t every, nrec, cap; double *data;
} statemon_t;

typedef struct {
    double dt; int64_t step; rng_t rng;
    int32_t npop, nproj, ndrive, nspikemon, nstatemon;
    pop_t *pops; proj_t *projs; drive_t *drives; spikemon_t *smons; statemon_t *tmons;
    int64_t spikes_total;
} net_t;

/* ---------------------------------------------------------------- creation */

SAC_API net_t *sac_create(double dt_ms, uint64_t seed) {
    net_t *N = (net_t *)calloc(1, sizeof(net_t));
    if (!N) return NULL;
    N->dt = dt_ms;
    rng_seed(&N->rng, seed);
    return N;
}

#define GROW(ptr, count, T) do { \
        T *tmp_ = (T *)realloc((ptr), sizeof(T) * (size_t)((count) + 1)); \
        if (!tmp_) { return fail("out of memory"); } \
        (ptr) = tmp_; \
        memset(&(ptr)[(count)], 0, sizeof(T)); \
    } while (0)

SAC_API int sac_add_pop(net_t *N, const sac_pop_params *q) {
    if (q->n <= 0 || q->n > 2000000000) return fail("population size out of range");
    GROW(N->pops, N->npop, pop_t);
    pop_t *P = &N->pops[N->npop];
    const double dt = N->dt;
    const int32_t n = (int32_t)q->n;
    P->kind = (int32_t)q->kind; P->n = n; P->model = (int32_t)q->model; P->method = (int32_t)q->method;
    P->flag_v = (int32_t)q->flag_v; P->flag_ge = (int32_t)q->flag_ge; P->flag_gi = (int32_t)q->flag_gi;
    P->reset_g = (int32_t)q->reset_g; P->mode = (int32_t)q->mode;
    P->dt = dt; P->v_rest = q->v_rest; P->v_reset = q->v_reset; P->v_th = q->v_th;
    P->E_e = q->E_e; P->E_i = q->E_i;
    P->i_ext = q->i_ext; P->i_ext_arr = q->i_ext_arr;
    P->ref0 = (int32_t)q->ref_steps; P->ref_arr = q->ref_arr;
    P->hist_len = 1;
    P->spk = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);
    if (!P->spk) return fail("out of memory");

    if (P->kind == KIND_NEURON) {
        P->v = (double *)malloc(sizeof(double) * (size_t)n);
        P->nref = (uint8_t *)malloc((size_t)n);
        P->nrd = (double *)malloc(sizeof(double) * (size_t)n);
        if (P->model != MODEL_DELTA) {
            P->ge = (double *)calloc((size_t)n, sizeof(double));
            P->gi = (double *)calloc((size_t)n, sizeof(double));
        }
        if (!P->v || !P->nref || !P->nrd || (P->model != MODEL_DELTA && (!P->ge || !P->gi))) return fail("out of memory");
        memset(P->nref, 1, (size_t)n);
        for (int32_t i = 0; i < n; i++) P->nrd[i] = 1.0;
        {
            int64_t rmax = P->ref0 > 1 ? P->ref0 : 1;
            if (P->ref_arr) for (int32_t i = 0; i < n; i++) if (P->ref_arr[i] > rmax) rmax = P->ref_arr[i];
            P->wake_len = rmax + 2;
            P->wake = (int32_t **)calloc((size_t)P->wake_len, sizeof(int32_t *));
            P->wake_n = (int64_t *)calloc((size_t)P->wake_len, sizeof(int64_t));
            P->wake_cap = (int64_t *)calloc((size_t)P->wake_len, sizeof(int64_t));
            if (!P->wake || !P->wake_n || !P->wake_cap) return fail("out of memory");
        }
        for (int32_t i = 0; i < n; i++) P->v[i] = q->v_rest;
        const double tm = q->tau_m, te = q->tau_e, ti = q->tau_i;
        P->Av = exp(-dt / tm); P->De = exp(-dt / te); P->Di = exp(-dt / ti);
        P->inv_tm = 1.0 / tm;
        if (P->model == MODEL_CUBA) {
            P->Ae = (fabs(te - tm) < 1e-9 * tm) ? (dt / tm) * P->Av : te / (te - tm) * (P->De - P->Av);
            P->Ai = (fabs(ti - tm) < 1e-9 * tm) ? (dt / tm) * P->Av : ti / (ti - tm) * (P->Di - P->Av);
        }
        P->c_euler_v = dt / tm; P->c_euler_e = -dt / te; P->c_euler_i = -dt / ti;
        if (P->mode != MODE_DENSE) {
            P->touched = (uint8_t *)calloc((size_t)n, 1);
            P->act = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);
            if (!P->touched || !P->act) return fail("out of memory");
        }
    } else if (P->kind == KIND_POISSON) {
        const double p = q->rate_hz * dt * 1e-3;
        if (p < 0.0 || p > 1.0) return fail("Poisson rate times dt must lie between 0 and 1");
        binom_init(&P->binom, n, p);
        P->mark = (uint8_t *)calloc((size_t)n, 1);
        if (!P->mark) return fail("out of memory");
    } else if (P->kind == KIND_TRAIN) {
        P->train_len = q->train_len; P->train_step = q->train_step; P->train_id = q->train_id;
    } else return fail("unknown population kind");
    return N->npop++;
}

SAC_API int sac_add_projection(net_t *N, int src, int dst, int port, int ngroups, const sgroup_t *groups) {
    if (src < 0 || src >= N->npop || dst < 0 || dst >= N->npop) return fail("bad population index");
    if (N->pops[dst].kind != KIND_NEURON) return fail("target of a projection must be a neuron population");
    if (N->pops[dst].model == MODEL_DELTA && port != PORT_V) return fail("delta neurons only have the v port");
    GROW(N->projs, N->nproj, proj_t);
    proj_t *J = &N->projs[N->nproj];
    J->src = src; J->dst = dst; J->port = port; J->ngroups = ngroups;
    J->groups = (sgroup_t *)malloc(sizeof(sgroup_t) * (size_t)(ngroups > 0 ? ngroups : 1));
    if (!J->groups) return fail("out of memory");
    memcpy(J->groups, groups, sizeof(sgroup_t) * (size_t)ngroups);
    pop_t *S = &N->pops[src];
    S->has_out = 1;
    for (int g = 0; g < ngroups; g++) {
        if (groups[g].delay < 0) return fail("negative delay");
        if (groups[g].nrows != S->n) return fail("row table does not match the source population size");
        if (groups[g].delay + 1 > S->hist_len) {
            if (S->hist) return fail("add all projections before the first run");
            S->hist_len = groups[g].delay + 1;
        }
    }
    return N->nproj++;
}

SAC_API int sac_add_drive(net_t *N, int dst, int port, int m, const int32_t *ids, double rate_hz, double weight, int64_t n_inputs) {
    if (n_inputs < 1) return fail("n_inputs must be at least 1");
    if (dst < 0 || dst >= N->npop || N->pops[dst].kind != KIND_NEURON) return fail("bad drive target");
    if (N->pops[dst].model == MODEL_DELTA && port != PORT_V) return fail("delta neurons only have the v port");
    const double p = rate_hz * N->dt * 1e-3;
    if (p < 0.0 || p > 1.0) return fail("drive rate times dt must lie between 0 and 1");
    GROW(N->drives, N->ndrive, drive_t);
    drive_t *D = &N->drives[N->ndrive];
    D->dst = dst; D->port = port; D->m = m; D->ids = ids; D->weight = weight; D->n_in = n_inputs;
    binom_init(&D->binom, (int64_t)m * n_inputs, p);
    D->mark = (uint8_t *)calloc((size_t)(m > 0 ? m : 1), 1);
    D->tmp = (int32_t *)malloc(sizeof(int32_t) * (size_t)(m > 0 ? m : 1));
    D->ntab = 0;
    if (n_inputs > 1 && p < 1.0 && (double)n_inputs * p >= 0.25) {
        /* Binomial(n_inputs, p) as a table of thresholds on a 64-bit uniform: count = number of thresholds <= u.
           The table ends where the tail is below 1e-15 (the chance of a larger count is dropped). */
        double pm = exp((double)n_inputs * log1p(-p)), cdf = 0.0;
        int nt = 0;
        for (int64_t k = 0; k < n_inputs && nt < 40; k++) {
            cdf += pm;
            D->tab[nt++] = cdf >= 1.0 ? UINT64_MAX : (uint64_t)(cdf * 18446744073709551616.0);
            if (1.0 - cdf < 1e-15) break;
            pm *= (double)(n_inputs - k) / (double)(k + 1) * (p / (1.0 - p));
        }
        D->ntab = (nt < 40 || 1.0 - cdf < 1e-15) ? nt : 0;
    }
    D->cnt = n_inputs > 1 ? (int32_t *)calloc((size_t)(m > 0 ? m : 1), sizeof(int32_t)) : NULL;
    if (!D->mark || !D->tmp || (n_inputs > 1 && !D->cnt)) return fail("out of memory");
    return N->ndrive++;
}

SAC_API int sac_add_spike_monitor(net_t *N, int pop, const uint8_t *mask) {
    if (pop < 0 || pop >= N->npop) return fail("bad population index");
    GROW(N->smons, N->nspikemon, spikemon_t);
    spikemon_t *M = &N->smons[N->nspikemon];
    M->pop = pop;
    if (mask) { M->mask = (uint8_t *)malloc((size_t)N->pops[pop].n); if (!M->mask) return fail("out of memory"); memcpy(M->mask, mask, (size_t)N->pops[pop].n); }
    return N->nspikemon++;
}

SAC_API int sac_add_state_monitor(net_t *N, int pop, int var, int nids, const int32_t *ids, int64_t every) {
    if (pop < 0 || pop >= N->npop || N->pops[pop].kind != KIND_NEURON) return fail("bad monitor target");
    if (var != VAR_V && N->pops[pop].model == MODEL_DELTA) return fail("delta neurons only have v");
    if (every < 1) return fail("monitor interval must be at least one step");
    GROW(N->tmons, N->nstatemon, statemon_t);
    statemon_t *M = &N->tmons[N->nstatemon];
    M->pop = pop; M->var = var; M->nids = nids; M->every = every;
    M->ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nids > 0 ? nids : 1));
    if (!M->ids) return fail("out of memory");
    for (int i = 0; i < nids; i++) { if (ids[i] < 0 || ids[i] >= N->pops[pop].n) return fail("monitor id out of range"); M->ids[i] = ids[i]; }
    return N->nstatemon++;
}

static double *var_ptr(pop_t *P, int var) { return var == VAR_V ? P->v : (var == VAR_GE ? P->ge : P->gi); }

SAC_API int sac_set_state(net_t *N, int pop, int var, const double *values) {
    if (pop < 0 || pop >= N->npop || N->pops[pop].kind != KIND_NEURON) return fail("bad population index");
    pop_t *P = &N->pops[pop];
    double *p = var_ptr(P, var);
    if (!p) return fail("this model has no such variable");
    memcpy(p, values, sizeof(double) * (size_t)P->n);
    return 0;
}
SAC_API int sac_get_state(net_t *N, int pop, int var, double *out) {
    if (pop < 0 || pop >= N->npop || N->pops[pop].kind != KIND_NEURON) return fail("bad population index");
    pop_t *P = &N->pops[pop];
    double *p = var_ptr(P, var);
    if (!p) return fail("this model has no such variable");
    memcpy(out, p, sizeof(double) * (size_t)P->n);
    return 0;
}
SAC_API int64_t sac_step(net_t *N) { return N->step; }
SAC_API int64_t sac_pop_active(net_t *N, int pop) { return pop >= 0 && pop < N->npop ? N->pops[pop].nact : -1; }
SAC_API int sac_pop_sparse(net_t *N, int pop) { return pop >= 0 && pop < N->npop ? N->pops[pop].sparse_on : -1; }

/* ---------------------------------------------------------------- state update kernels */

#define LOADS(i) \
    const double f_ = nrd[i]; const int nr = (f_ != 0.0); \
    const double vi = v[i]; const double e = has_ie ? ie[i] : ies;

/* Dense kernels. Each handles one block of BLOCK neurons: a loop of plain double arithmetic with no early
   exit, so the compiler vectorises it. The return value says whether any neuron in the block crossed
   threshold, so the caller scans only those blocks. */
#define KERNEL_ARGS pop_t *P, int64_t a, int64_t b, const int has_ie
#define AI static inline __attribute__((always_inline))

AI int upd_delta_k(KERNEL_ARGS) {
    double *restrict v = P->v; const double *restrict nrd = P->nrd;
    const double *restrict ie = P->i_ext_arr; const double ies = P->i_ext;
    const double vr = P->v_rest, Av = P->Av, om = 1.0 - Av, vth = P->v_th; const int fv = P->flag_v;
    int any = 0;
    for (int64_t i = a; i < b; i++) {
        LOADS(i)
        const double vn = (vr + e) * om + Av * vi;
        const double vo = (nr || !fv) ? vn : vi;
        v[i] = vo;
        any |= (vo > vth) & nr;
    }
    return any;
}

AI int upd_cuba_k(KERNEL_ARGS) {
    double *restrict v = P->v, *restrict ge = P->ge, *restrict gi = P->gi; const double *restrict nrd = P->nrd;
    const double *restrict ie = P->i_ext_arr; const double ies = P->i_ext;
    const double vr = P->v_rest, Av = P->Av, om = 1.0 - Av, De = P->De, Di = P->Di, Ae = P->Ae, Ai = P->Ai, vth = P->v_th;
    const int fv = P->flag_v, fe = P->flag_ge, fi = P->flag_gi;
    int any = 0;
    for (int64_t i = a; i < b; i++) {
        LOADS(i)
        const double ei = ge[i], ii = gi[i];
        const double vn = (vr + e) * om + Av * vi + Ae * ei + Ai * ii;
        const double vo = (nr || !fv) ? vn : vi;
        v[i] = vo;
        ge[i] = (nr || !fe) ? De * ei : ei;
        gi[i] = (nr || !fi) ? Di * ii : ii;
        any |= (vo > vth) & nr;
    }
    return any;
}

AI int upd_coba_euler_k(KERNEL_ARGS) {
    double *restrict v = P->v, *restrict ge = P->ge, *restrict gi = P->gi; const double *restrict nrd = P->nrd;
    const double *restrict ie = P->i_ext_arr; const double ies = P->i_ext;
    const double vr = P->v_rest, cv = P->c_euler_v, ce = P->c_euler_e, ci = P->c_euler_i, Ee = P->E_e, Ei = P->E_i, vth = P->v_th;
    const int fv = P->flag_v, fe = P->flag_ge, fi = P->flag_gi;
    int any = 0;
    for (int64_t i = a; i < b; i++) {
        LOADS(i)
        const double ei = ge[i], ii = gi[i];
        const double vn = cv * ((vr + e + (ei * (Ee - vi) + ii * (Ei - vi))) - vi) + vi;
        const double vo = (nr || !fv) ? vn : vi;
        v[i] = vo;
        ge[i] = (nr || !fe) ? ce * ei + ei : ei;
        gi[i] = (nr || !fi) ? ci * ii + ii : ii;
        any |= (vo > vth) & nr;
    }
    return any;
}

AI int upd_coba_expeuler_k(KERNEL_ARGS) {
    double *restrict v = P->v, *restrict ge = P->ge, *restrict gi = P->gi; const double *restrict nrd = P->nrd;
    const double *restrict ie = P->i_ext_arr; const double ies = P->i_ext;
    const double vr = P->v_rest, itm = P->inv_tm, dt = P->dt, De = P->De, Di = P->Di, Ee = P->E_e, Ei = P->E_i, vth = P->v_th;
    const int fv = P->flag_v, fe = P->flag_ge, fi = P->flag_gi;
    int any = 0;
    for (int64_t i = a; i < b; i++) {
        LOADS(i)
        const double ei = ge[i], ii = gi[i];
        const double A = -(1.0 + ei + ii) * itm;
        const double B = (vr + e + ei * Ee + ii * Ei) * itm;
        const double BA = B / A;
        const double vn = -BA + (BA + vi) * exp(A * dt);
        const double vo = (nr || !fv) ? vn : vi;
        v[i] = vo;
        ge[i] = (nr || !fe) ? De * ei : ei;
        gi[i] = (nr || !fi) ? Di * ii : ii;
        any |= (vo > vth) & nr;
    }
    return any;
}

#define DISPATCH(NAME) \
    static int NAME(pop_t *P, int64_t a, int64_t b) { \
        return P->i_ext_arr ? NAME##_k(P, a, b, 1) : NAME##_k(P, a, b, 0); }
DISPATCH(upd_delta)
DISPATCH(upd_cuba)
DISPATCH(upd_coba_euler)
DISPATCH(upd_coba_expeuler)

/* One neuron, used on the sparse path. */
static inline int upd_one(pop_t *P, int32_t i) {
    const int nr = P->nrd[i] != 0.0;
    const double vi = P->v[i];
    const double e = P->i_ext_arr ? P->i_ext_arr[i] : P->i_ext;
    double vn;
    if (P->model == MODEL_DELTA) {
        vn = (P->v_rest + e) * (1.0 - P->Av) + P->Av * vi;
    } else {
        const double ei = P->ge[i], ii = P->gi[i];
        double gen, gin;
        if (P->model == MODEL_CUBA) {
            vn = (P->v_rest + e) * (1.0 - P->Av) + P->Av * vi + P->Ae * ei + P->Ai * ii;
            gen = P->De * ei; gin = P->Di * ii;
        } else if (P->method == METHOD_EULER) {
            vn = P->c_euler_v * ((P->v_rest + e + (ei * (P->E_e - vi) + ii * (P->E_i - vi))) - vi) + vi;
            gen = P->c_euler_e * ei + ei; gin = P->c_euler_i * ii + ii;
        } else {
            const double A = -(1.0 + ei + ii) * P->inv_tm;
            const double B = (P->v_rest + e + ei * P->E_e + ii * P->E_i) * P->inv_tm;
            const double BA = B / A;
            vn = -BA + (BA + vi) * exp(A * P->dt);
            gen = P->De * ei; gin = P->Di * ii;
        }
        if (nr || !P->flag_ge) P->ge[i] = gen;
        if (nr || !P->flag_gi) P->gi[i] = gin;
    }
    const double vo = (nr || !P->flag_v) ? vn : vi;
    P->v[i] = vo;
    return (vo > P->v_th) & nr;
}

/* A neuron spikes: it is refractory for the rest of this step and for ref steps after it. */
static inline void spike_one(pop_t *P, int32_t i, int32_t step) {
    P->spk[P->nspk++] = i;
    P->nref[i] = 0; P->nrd[i] = 0.0;
    int64_t r = P->ref_arr ? P->ref_arr[i] : P->ref0;
    if (r < 1) r = 1;                      /* a neuron is never refractory beyond the step after it spiked if r is 0 */
    const int64_t slot = ((int64_t)step + r) % P->wake_len;
    if (P->wake_n[slot] == P->wake_cap[slot]) {
        const int64_t cap = P->wake_cap[slot] ? 2 * P->wake_cap[slot] : 16;
        int32_t *t = (int32_t *)realloc(P->wake[slot], sizeof(int32_t) * (size_t)cap);
        if (!t) abort();
        P->wake[slot] = t; P->wake_cap[slot] = cap;
    }
    P->wake[slot][P->wake_n[slot]++] = i;
}

static void update_neurons(pop_t *P, int32_t step) {
    P->nspk = 0;
    /* neurons whose refractory period ends now can be updated and can spike again */
    {
        const int64_t slot = (int64_t)step % P->wake_len;
        for (int64_t k = 0; k < P->wake_n[slot]; k++) { const int32_t i = P->wake[slot][k]; P->nref[i] = 1; P->nrd[i] = 1.0; }
        P->wake_n[slot] = 0;
    }
    if (P->sparse_on) {
        for (int64_t k = 0; k < P->nact; k++) {
            const int32_t i = P->act[k];
            if (upd_one(P, i)) spike_one(P, i, step);
        }
        return;
    }
    const int64_t n = P->n;
    for (int64_t a = 0; a < n; a += BLOCK) {
        const int64_t b = a + BLOCK < n ? a + BLOCK : n;
        int any;
        switch (P->model) {
            case MODEL_DELTA: any = upd_delta(P, a, b); break;
            case MODEL_CUBA: any = upd_cuba(P, a, b); break;
            default: any = P->method == METHOD_EULER ? upd_coba_euler(P, a, b) : upd_coba_expeuler(P, a, b);
        }
        if (any)
            for (int64_t i = a; i < b; i++)
                if (P->v[i] > P->v_th && P->nref[i]) spike_one(P, (int32_t)i, step);
    }
}

/* ---------------------------------------------------------------- spike sources */

static void source_spikes(net_t *N, pop_t *P, int32_t step) {
    P->nspk = 0;
    if (P->kind == KIND_POISSON) {
        const int64_t k = binom_draw(&P->binom, &N->rng);
        subset_draw(&N->rng, P->n, k, P->spk, P->mark);
        P->nspk = k;
    } else {
        while (P->train_pos < P->train_len && P->train_step[P->train_pos] <= step) {
            if (P->train_step[P->train_pos] == step) P->spk[P->nspk++] = P->train_id[P->train_pos];
            P->train_pos++;
        }
    }
}

static int hist_push(pop_t *P, int64_t step) {
    if (!P->hist) {
        P->hist = (int32_t **)calloc((size_t)P->hist_len, sizeof(int32_t *));
        P->hist_n = (int64_t *)calloc((size_t)P->hist_len, sizeof(int64_t));
        P->hist_cap = (int64_t *)calloc((size_t)P->hist_len, sizeof(int64_t));
        if (!P->hist || !P->hist_n || !P->hist_cap) return fail("out of memory");
    }
    const int64_t s = step % P->hist_len;
    if (P->nspk > P->hist_cap[s]) {
        int64_t cap = P->hist_cap[s] ? P->hist_cap[s] : 16;
        while (cap < P->nspk) cap *= 2;
        if (cap > P->n) cap = P->n;
        int32_t *t = (int32_t *)realloc(P->hist[s], sizeof(int32_t) * (size_t)cap);
        if (!t) return fail("out of memory");
        P->hist[s] = t; P->hist_cap[s] = cap;
    }
    if (P->nspk) memcpy(P->hist[s], P->spk, sizeof(int32_t) * (size_t)P->nspk);
    P->hist_n[s] = P->nspk;
    return 0;
}

/* ---------------------------------------------------------------- delivery */

#define TOUCH(t) do { if (!touched[t]) { touched[t] = 1; act[nact++] = (t); } } while (0)

#define DELIVER_LOOP(GATE, SPARSE) \
    for (int64_t s = 0; s < m; s++) { \
        const int32_t row = ids[s]; \
        const int64_t k1 = rowptr[row + 1]; \
        for (int64_t k = rowptr[row]; k < k1; k++) { \
            const int32_t t = post[k]; \
            if (GATE) { if (nref[t]) tgt[t] += w[k]; } else tgt[t] += w[k]; \
            if (SPARSE) TOUCH(t); \
        } \
    }

static void deliver_group(pop_t *D, double *tgt, const sgroup_t *G, const int32_t *ids, int64_t m, int gated) {
    const int64_t *restrict rowptr = G->rowptr; const int32_t *restrict post = G->post; const double *restrict w = G->w;
    const uint8_t *restrict nref = D->nref;
    uint8_t *touched = D->touched; int32_t *act = D->act; int64_t nact = D->nact;
    if (D->sparse_on) {
        if (gated) { DELIVER_LOOP(1, 1) } else { DELIVER_LOOP(0, 1) }
        D->nact = nact;
    } else {
        if (gated) { DELIVER_LOOP(1, 0) } else { DELIVER_LOOP(0, 0) }
    }
}

static inline int port_gated(const pop_t *D, int port) {
    return port == PORT_V ? D->flag_v : (port == PORT_GE ? D->flag_ge : D->flag_gi);
}

static void apply_drive(net_t *N, drive_t *Dv) {
    pop_t *D = &N->pops[Dv->dst];
    const int64_t k = binom_draw(&Dv->binom, &N->rng);
    if (!k) return;
    double *restrict tgt = var_ptr(D, Dv->port);
    const int gated = port_gated(D, Dv->port);
    const double w = Dv->weight;
    const int32_t *ids = Dv->ids;
    const uint8_t *nref = D->nref;
    int32_t *t_buf = Dv->tmp;
    if (Dv->n_in == 1) {
        /* one input per neuron: at most one event per neuron and step, so the events go to k distinct neurons */
        subset_draw(&N->rng, Dv->m, k, t_buf, Dv->mark);
        if (gated) { for (int64_t s = 0; s < k; s++) { const int32_t t = ids[t_buf[s]]; if (nref[t]) tgt[t] += w; } }
        else       { for (int64_t s = 0; s < k; s++) tgt[ids[t_buf[s]]] += w; }
        if (D->sparse_on) for (int64_t s = 0; s < k; s++) { const int32_t t = ids[t_buf[s]]; if (!D->touched[t]) { D->touched[t] = 1; D->act[D->nact++] = t; } }
    } else {
        /* n inputs per neuron, each with chance p per step: the total number of events k is binomial over all
           m*n inputs, and which inputs fired is a uniform k-subset of them, so the count per neuron is exactly
           Binomial(n, p), independent between neurons. The subset is drawn one event at a time: pick a neuron at
           random and keep the event with probability (n - events so far)/n, which makes the neuron's chance
           proportional to its unused inputs. */
        if (Dv->ntab) {
            /* many events per step: one uniform per neuron against the table */
            rng_t r = N->rng;
            const int nt = Dv->ntab;
            const uint64_t *tab = Dv->tab;
            const int64_t m = Dv->m;
            for (int64_t j = 0; j < m; j++) {
                const uint64_t u = rng_next(&r);
                int c = 0;
                for (int q = 0; q < nt; q++) c += (u >= tab[q]);
                const int32_t t = ids[j];
                if (gated) tgt[t] += w * (double)(c * (int)nref[t]); else tgt[t] += w * (double)c;
                if (D->sparse_on && c && !D->touched[t]) { D->touched[t] = 1; D->act[D->nact++] = t; }
            }
            N->rng = r;
            return;
        }
        rng_t r = N->rng;
        const uint32_t m = (uint32_t)Dv->m, nin = (uint32_t)Dv->n_in;
        int32_t *restrict cnt = Dv->cnt;
        int64_t nd = 0;
        for (int64_t acc = 0; acc < k;) {
            const uint32_t j = rng_below(&r, m);
            const int32_t c = cnt[j];
            if (c) {
                if ((uint32_t)c >= nin || rng_below(&r, nin) >= nin - (uint32_t)c) continue;
            } else {
                t_buf[nd++] = (int32_t)j;
            }
            cnt[j] = c + 1;
            acc++;
        }
        N->rng = r;
        for (int64_t q = 0; q < nd; q++) {
            const int32_t j = t_buf[q];
            const int32_t t = ids[j];
            if (!gated || nref[t]) tgt[t] += w * (double)cnt[j];
            cnt[j] = 0;
            if (D->sparse_on && !D->touched[t]) { D->touched[t] = 1; D->act[D->nact++] = t; }
        }
    }
}

/* ---------------------------------------------------------------- monitors */

static int record_spikes(net_t *N, int64_t step) {
    for (int m = 0; m < N->nspikemon; m++) {
        spikemon_t *M = &N->smons[m];
        pop_t *P = &N->pops[M->pop];
        if (!P->nspk) continue;
        if (M->n + P->nspk > M->cap) {
            int64_t cap = M->cap ? M->cap : 1024;
            while (cap < M->n + P->nspk) cap *= 2;
            int64_t *t = (int64_t *)realloc(M->t, sizeof(int64_t) * (size_t)cap);
            if (!t) return fail("out of memory");
            M->t = t;
            int32_t *id = (int32_t *)realloc(M->id, sizeof(int32_t) * (size_t)cap);
            if (!id) return fail("out of memory");
            M->id = id; M->cap = cap;
        }
        for (int64_t s = 0; s < P->nspk; s++) {
            const int32_t i = P->spk[s];
            if (M->mask && !M->mask[i]) continue;
            M->t[M->n] = step; M->id[M->n] = i; M->n++;
        }
    }
    return 0;
}

static int record_states(net_t *N, int64_t step) {
    for (int m = 0; m < N->nstatemon; m++) {
        statemon_t *M = &N->tmons[m];
        if (step % M->every) continue;
        if ((M->nrec + 1) * M->nids > M->cap) {
            int64_t cap = M->cap ? M->cap * 2 : 4096;
            while (cap < (M->nrec + 1) * M->nids) cap *= 2;
            double *d = (double *)realloc(M->data, sizeof(double) * (size_t)cap);
            if (!d) return fail("out of memory");
            M->data = d; M->cap = cap;
        }
        const double *p = var_ptr(&N->pops[M->pop], M->var);
        for (int i = 0; i < M->nids; i++) M->data[M->nrec * M->nids + i] = p[M->ids[i]];
        M->nrec++;
    }
    return 0;
}

SAC_API int64_t sac_spike_count(net_t *N, int mon) { return (mon >= 0 && mon < N->nspikemon) ? N->smons[mon].n : -1; }
SAC_API int sac_spike_copy(net_t *N, int mon, int64_t *t, int32_t *id) {
    if (mon < 0 || mon >= N->nspikemon) return fail("bad monitor index");
    spikemon_t *M = &N->smons[mon];
    if (M->n) { memcpy(t, M->t, sizeof(int64_t) * (size_t)M->n); memcpy(id, M->id, sizeof(int32_t) * (size_t)M->n); }
    return 0;
}
SAC_API void sac_spike_clear(net_t *N, int mon) { if (mon >= 0 && mon < N->nspikemon) N->smons[mon].n = 0; }
SAC_API int64_t sac_state_count(net_t *N, int mon) { return (mon >= 0 && mon < N->nstatemon) ? N->tmons[mon].nrec : -1; }
SAC_API int sac_state_copy(net_t *N, int mon, double *out) {
    if (mon < 0 || mon >= N->nstatemon) return fail("bad monitor index");
    statemon_t *M = &N->tmons[mon];
    if (M->nrec) memcpy(out, M->data, sizeof(double) * (size_t)(M->nrec * M->nids));
    return 0;
}
SAC_API void sac_state_clear(net_t *N, int mon) { if (mon >= 0 && mon < N->nstatemon) N->tmons[mon].nrec = 0; }
SAC_API int64_t sac_total_spikes(net_t *N) { return N->spikes_total; }

/* Return every population to rest at step 0, clear spike history and monitors, and reseed the generator.
   Connections, parameters and monitors stay. Variables are reset to v_rest (v) and 0 (ge, gi). */
SAC_API void sac_reset(net_t *N, uint64_t seed) {
    rng_seed(&N->rng, seed);
    N->step = 0; N->spikes_total = 0;
    for (int p = 0; p < N->npop; p++) {
        pop_t *P = &N->pops[p];
        P->nspk = 0;
        for (int64_t s = 0; s < P->hist_len && P->hist_n; s++) P->hist_n[s] = 0;
        if (P->kind == KIND_TRAIN) P->train_pos = 0;
        if (P->kind != KIND_NEURON) continue;
        for (int32_t i = 0; i < P->n; i++) { P->v[i] = P->v_rest; P->nrd[i] = 1.0; P->nref[i] = 1; }
        if (P->ge) memset(P->ge, 0, sizeof(double) * (size_t)P->n);
        if (P->gi) memset(P->gi, 0, sizeof(double) * (size_t)P->n);
        for (int64_t w = 0; w < P->wake_len; w++) P->wake_n[w] = 0;
        if (P->touched) memset(P->touched, 0, (size_t)P->n);
        P->nact = 0; P->sparse_on = 0;
    }
    for (int m = 0; m < N->nspikemon; m++) N->smons[m].n = 0;
    for (int m = 0; m < N->nstatemon; m++) N->tmons[m].nrec = 0;
}

/* Test hook: draws `count` Binomial(n, p) samples. */
SAC_API void sac_test_binom(int64_t n, double p, int64_t count, uint64_t seed, int64_t *out) {
    binom_t B; rng_t R; binom_init(&B, n, p); rng_seed(&R, seed);
    for (int64_t i = 0; i < count; i++) out[i] = binom_draw(&B, &R);
}

/* ---------------------------------------------------------------- run */

static int prepare(net_t *N) {
    for (int p = 0; p < N->npop; p++) {
        pop_t *P = &N->pops[p];
        if (P->kind != KIND_NEURON || P->mode == MODE_DENSE) { P->sparse_on = 0; continue; }
        /* sparse update is valid only if a neuron at its fixed point stays there and never fires by itself */
        int ok = 1;
        for (int32_t i = 0; i < P->n && ok; i++) {
            const double e = P->i_ext_arr ? P->i_ext_arr[i] : P->i_ext;
            if (!(P->v_rest + e < P->v_th)) ok = 0;
        }
        if (!ok) {
            if (P->mode == MODE_SPARSE) return fail("sparse mode needs every neuron's resting potential below threshold");
            P->sparse_on = 0; continue;
        }
        memset(P->touched, 0, (size_t)P->n);
        P->nact = 0;
        for (int32_t i = 0; i < P->n; i++) {
            const double e = P->i_ext_arr ? P->i_ext_arr[i] : P->i_ext;
            const int off = P->v[i] != P->v_rest + e || (P->ge && P->ge[i] != 0.0) || (P->gi && P->gi[i] != 0.0);
            if (off) { P->touched[i] = 1; P->act[P->nact++] = i; }
        }
        P->sparse_on = (P->mode == MODE_SPARSE) || (P->nact * 4 < P->n);
    }
    return 0;
}

SAC_API int sac_run(net_t *N, int64_t nsteps) {
    if (N->step + nsteps >= (int64_t)1 << 30) return fail("too many steps (limit about 1e9 per network)");
    if (prepare(N)) return -1;
    const int64_t end = N->step + nsteps;
    for (int64_t step = N->step; step < end; step++) {
        const int32_t st = (int32_t)step;
        PROF_BEGIN
        /* 1 and 2: update and threshold */
        for (int p = 0; p < N->npop; p++) {
            pop_t *P = &N->pops[p];
            if (P->kind == KIND_NEURON) update_neurons(P, st);
            else source_spikes(N, P, st);
            N->spikes_total += P->nspk;
            if (P->has_out && hist_push(P, step)) return -1;
        }
        PROF_END(0);
        /* 3: delivery */
        for (int j = 0; j < N->nproj; j++) {
            proj_t *J = &N->projs[j];
            pop_t *S = &N->pops[J->src], *D = &N->pops[J->dst];
            double *tgt = var_ptr(D, J->port);
            const int gated = port_gated(D, J->port);
            for (int g = 0; g < J->ngroups; g++) {
                const sgroup_t *G = &J->groups[g];
                const int64_t when = step - G->delay;
                if (when < 0) continue;
                const int64_t slot = when % S->hist_len;
                if (S->hist_n[slot]) deliver_group(D, tgt, G, S->hist[slot], S->hist_n[slot], gated);
            }
        }
        PROF_END(1);
        for (int d = 0; d < N->ndrive; d++) apply_drive(N, &N->drives[d]);
        PROF_END(2);
        /* 4: reset */
        for (int p = 0; p < N->npop; p++) {
            pop_t *P = &N->pops[p];
            if (P->kind != KIND_NEURON) continue;
            for (int64_t s = 0; s < P->nspk; s++) {
                const int32_t i = P->spk[s];
                P->v[i] = P->v_reset;
                if (P->reset_g && P->model != MODEL_DELTA) { P->ge[i] = 0.0; P->gi[i] = 0.0; }
            }
            /* an automatic population goes dense once more than half of it has been touched */
            if (P->sparse_on && P->mode == MODE_AUTO && P->nact * 2 > P->n) P->sparse_on = 0;
        }
        PROF_END(3);
        /* 5: monitors */
        if (record_spikes(N, step)) return -1;
        if (record_states(N, step)) return -1;
        PROF_END(4);
    }
    N->step = end;
    return 0;
}

SAC_API void sac_free(net_t *N) {
    if (!N) return;
    for (int p = 0; p < N->npop; p++) {
        pop_t *P = &N->pops[p];
        free(P->v); free(P->ge); free(P->gi); free(P->nrd); free(P->nref);
        for (int64_t w = 0; P->wake && w < P->wake_len; w++) free(P->wake[w]);
        free(P->wake); free(P->wake_n); free(P->wake_cap); free(P->spk);
        free(P->act); free(P->touched); free(P->mark);
        for (int64_t s = 0; P->hist && s < P->hist_len; s++) free(P->hist[s]);
        free(P->hist); free(P->hist_n); free(P->hist_cap);
    }
    for (int j = 0; j < N->nproj; j++) free(N->projs[j].groups);
    for (int d = 0; d < N->ndrive; d++) { free(N->drives[d].mark); free(N->drives[d].tmp); free(N->drives[d].cnt); }
    for (int m = 0; m < N->nspikemon; m++) { free(N->smons[m].t); free(N->smons[m].id); free(N->smons[m].mask); }
    for (int m = 0; m < N->nstatemon; m++) { free(N->tmons[m].data); free(N->tmons[m].ids); }
    free(N->pops); free(N->projs); free(N->drives); free(N->smons); free(N->tmons);
    free(N);
}
