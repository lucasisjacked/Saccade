"""Writes the C file for one network.

The file holds the model-specific loops and myr_run(). Arrays, sizes and constants are not written into the
code: they are passed in through three tables (A: pointers, I: integers, K: doubles), so changing a parameter
or a weight does not need a new compile. The file is regenerated at every run and compiled only when its text
is new.

Order within a time step (the same as Brian2's default):
    state monitors, summed variables, state update and threshold, sources, on_pre, Poisson input, on_post,
    reset, spike monitors.
"""
from __future__ import annotations

import ctypes as C

import numpy as np
import sympy as sp

from .cprint import sympy_to_c, to_c
from .equations import ModelError, all_calls, all_names, names_in, to_sympy
from .integrate import is_noise, propagators

_CTYPE = {np.float64: "double", np.int32: "int32_t", np.int64: "int64_t", np.uint8: "uint8_t"}


class Tables:
    """The A, I and K tables, filled while the code is written."""

    def __init__(self):
        self.ptrs, self.ints, self.dbls = [], [], []
        self._seen = {}

    def ptr(self, arr: np.ndarray) -> str:
        key = id(arr)
        if key not in self._seen:
            assert arr.flags.c_contiguous
            self._seen[key] = len(self.ptrs)
            self.ptrs.append(arr)
        return f"({_CTYPE[arr.dtype.type]} *)A[{self._seen[key]}]"

    def i64(self, v) -> str:
        self.ints.append(int(v))
        return f"I[{len(self.ints) - 1}]"

    def dbl(self, v) -> str:
        self.dbls.append(float(v))
        return f"K[{len(self.dbls) - 1}]"


class Locals:
    """Declarations needed at the top of a C function, added the first time a name is used."""

    def __init__(self, tables: Tables, restrict=True):
        # restrict is only safe where no two names can point at the same array; in synapse code the source and
        # target populations may be the same one
        self.T, self.lines, self.have = tables, [], set()
        self.restrict = "restrict " if restrict else ""

    def array(self, cname, arr, const=False) -> str:
        if cname not in self.have:
            self.have.add(cname)
            t = _CTYPE[arr.dtype.type]
            q = "const " if const else ""
            self.lines.append(f"{q}{t} *{self.restrict}{cname} = {self.T.ptr(arr)};")
        return cname

    def const(self, cname, value) -> str:
        if cname not in self.have:
            self.have.add(cname)
            self.lines.append(f"const double {cname} = {self.T.dbl(value)};")
        return cname


FN = "myr_ctx *C, void **A, const int64_t *I, const double *K"
ARGS = "C, A, I, K"


def _indent(lines, n=1):
    pad = "    " * n
    return [pad + x for x in lines]


# ================================================================== neuron populations

class NeuronCode:
    def __init__(self, net, group, T: Tables):
        self.net, self.g, self.T = net, group, T
        self.p = group.index
        self.sparse_ok = group._sparse_allowed(net)
        self.frozen = set(group.model.frozen)

    # -- names -------------------------------------------------------------------------------

    def resolver(self, L: Locals, state_name, time="t_now", index="i"):
        """Returns name(identifier). ``state_name(s)`` gives the C text for a state variable."""
        g, p = self.g, self.p

        def name(n):
            if n in g.model.states:
                return state_name(n)
            if n in g.subs:
                return "(" + to_c(g.subs[n], name) + ")"
            if n in g.data:
                return L.array(f"p{p}_{n}", g.data[n]) + f"[{index}]"
            if n == "t":
                return time
            if n == "dt":
                return "dt"
            if n == "i":
                return f"(double){index}"
            if n == "N":
                return L.const(f"k{p}_N", g.n)
            if n == "lastspike":
                return L.array(f"p{p}_lastspike", g.lastspike) + f"[{index}]"
            if n in g.params:
                return L.const(f"k{p}_{n}", g.params[n])
            raise ModelError(f"{g.name}: unknown name {n!r}")

        return name

    # -- state update ------------------------------------------------------------------------

    def body(self, L: Locals):
        """(lines computing n_<state>, condition text or None, lines storing them) for neuron i."""
        g, p, m = self.g, self.p, self.g.model
        out = []
        states = m.states
        until = L.array(f"p{p}_until", g.until) if g.refractory is not None else None
        for s in states:
            L.array(f"p{p}_{s}", g.data[s])
        out += [f"const double x_{s} = p{p}_{s}[i];" for s in states]
        if until:
            if g.ref_condition is not None:
                cond = to_c(g.ref_condition, self.resolver(L, lambda s: f"x_{s}"))
                out.append(f"const int free_i = {until}[i] <= step_d;")
                out.append(f"const int over = !free_i & ({cond} == 0.0);        /* the condition has just ended */")
                out.append(f"const int nr = free_i | over;")
                out.append(f"{until}[i] = over ? step_d : {until}[i];")
            else:
                out.append(f"const int nr = {until}[i] <= step_d;")
        else:
            out.append("const int nr = 1;")
        if m.noises:
            out.append("const double sqrt_dt = sqrt(dt);")
            out += [f"const double z_{n} = myr_normal(&C->rng);" for n in m.noises]

        frozen = self.frozen
        if m.method == "exact" and states:
            out += self.exact(L, frozen)
            refr = {s: f"r_{s}" for s in states}
        else:
            def resolve(n, stage, time):
                return self.resolver(L, lambda s: stage[s], time)(n)
            out += m.explicit(resolve, "a_", set())
            if frozen:
                out += m.explicit(resolve, "r_", frozen)
            refr = {s: f"r_{s}" for s in states}
        for s in states:
            if frozen:
                out.append(f"const double n_{s} = nr ? a_{s} : {refr[s]};")
            else:
                out.append(f"const double n_{s} = a_{s};")

        cond = None
        if g.threshold is not None:
            cond = to_c(g.threshold, self.resolver(L, lambda s: f"n_{s}"))
            cond = f"(({cond}) != 0.0)" + (" & nr" if until else "")
        store = [f"p{p}_{s}[i] = n_{s};" for s in states]
        return out, cond, store

    def exact(self, L: Locals, frozen):
        g, p, m = self.g, self.p, self.g.model
        states, lin = m.states, m.linear
        ns = len(states)
        prop = propagators(m, g._values(lin), set(g.data), g.n, self.net.dt)
        hetero = prop["n_eval"] > 1
        rest = prop["rest"]
        out = []

        def coef(tag, stack, i, j):
            cname = f"c{tag}{p}_{states[i]}_{states[j]}"
            if hetero:
                key = (tag, i, j)
                return L.array(cname, g._coef(key, stack[:, i, j]), const=True) + "[i]"
            return L.const(cname, stack[0, i, j])

        rest_text = [None] * ns
        if rest is not None:
            for j in range(ns):
                if np.any(rest[:, j] != 0.0):
                    cname = f"cS{p}_{states[j]}"
                    if hetero:
                        rest_text[j] = L.array(cname, g._coef(("S", j), rest[:, j]), const=True) + "[i]"
                    else:
                        rest_text[j] = L.const(cname, rest[0, j])

        # constant terms, only where the rest form cannot be used (or for the refractory update)
        b_text, b_lines = {}, []

        def b_term(j):
            if j not in b_text:
                e = lin["b"][j]
                if e == 0:
                    b_text[j] = None
                else:
                    name = self.resolver(L, lambda s: f"x_{s}")
                    b_lines.append(f"const double b_{states[j]} = {sympy_to_c(e, name)};")
                    b_text[j] = f"b_{states[j]}"
            return b_text[j]

        def general(i, P, Q, pat, tag):
            terms = []
            for j in range(ns):
                if pat[i, j]:
                    terms.append(f"{coef('P' + tag, P, i, j)}*x_{states[j]}")
            for j in range(ns):
                if pat[i, j] and states[j] not in (frozen if tag else ()) and b_term(j):
                    terms.append(f"{coef('Q' + tag, Q, i, j)}*{b_text[j]}")
            return " + ".join(terms) if terms else "0.0"

        pattern = np.array([[a != 0 for a in row] for row in lin["A"]], dtype=bool).reshape(ns, ns)
        active = []
        for i, s in enumerate(states):
            pat = prop["pat"]
            if not pattern[i].any() and lin["b"][i] == 0:
                active.append(f"const double a_{s} = x_{s};")
            elif rest is not None:
                terms = [rest_text[i]] if rest_text[i] else []
                for j in range(ns):
                    if pat[i, j]:
                        d = f"(x_{states[j]} - {rest_text[j]})" if rest_text[j] else f"x_{states[j]}"
                        terms.append(f"{coef('P', prop['P'], i, j)}*{d}")
                active.append(f"const double a_{s} = " + " + ".join(terms) + ";")
            else:
                active.append(f"const double a_{s} = {general(i, prop['P'], prop['Q'], pat, '')};")

        refr = []
        if frozen:
            frozen_idx = {states.index(s) for s in frozen}
            for i, s in enumerate(states):
                if s in frozen:
                    refr.append(f"const double r_{s} = x_{s};")
                elif not any(prop["pat"][i, j] for j in frozen_idx):
                    refr.append(f"const double r_{s} = a_{s};")
                else:
                    refr.append(f"const double r_{s} = {general(i, prop['Pr'], prop['Qr'], prop['patr'], 'r')};")
        out += b_lines + active + refr
        return out

    # -- the functions -----------------------------------------------------------------------

    def functions(self):
        g, p = self.g, self.p
        n = f"{g.n}"
        src = [f"/* population {p}: {g.name}, {g.n} neurons, method {g.model.method} */"]

        # dense update
        L = Locals(self.T)
        body, cond, store = self.body(L)
        spk = [f"int32_t *restrict spk = C->pop[{p}].spk;", "int64_t ns = 0;"]
        n_ref = f"const int64_t n = {self.T.i64(g.n)};"
        # random draws advance a shared generator, so those loops must not be reordered
        draws = bool(g.model.noises) or "myr_uniform" in "\n".join(body) or "myr_normal" in "\n".join(body)
        hint = [] if draws else ["#pragma GCC ivdep"]
        dense = [f"static void p{p}_dense({FN}, const double step_d, const double t_now, const double dt) {{"]
        dense += _indent(L.lines + [n_ref] + spk)
        if cond:
            dense += _indent([
                "for (int64_t a = 0; a < n; a += MYR_BLOCK) {",
                "    const int64_t b = a + MYR_BLOCK < n ? a + MYR_BLOCK : n;",
                "    uint8_t hit[MYR_BLOCK];",
                "    int any = 0;"] + ["    " + h for h in hint] + [
                "    for (int64_t i = a; i < b; i++) {"])
            dense += _indent(body + store + [f"const int h = {cond};", "hit[i - a] = (uint8_t)h;", "any |= h;"], 3)
            dense += _indent([
                "    }",
                "    if (any) for (int64_t i = a; i < b; i++) if (hit[i - a]) spk[ns++] = (int32_t)i;",
                "}"])
        else:
            dense += _indent(hint + ["for (int64_t i = 0; i < n; i++) {"])
            dense += _indent(body + store, 2)
            dense += _indent(["}"])
        dense += _indent([f"C->pop[{p}].nspk = ns;"]) + ["}"]
        src += dense

        if self.sparse_ok:
            # the same body over the active list
            L = Locals(self.T)
            body, cond, store = self.body(L)
            sparse = [f"static void p{p}_sparse({FN}, const double step_d, const double t_now, const double dt) {{"]
            sparse += _indent(L.lines + spk)
            sparse += _indent([f"const int32_t *restrict act = C->pop[{p}].act;",
                               f"const int64_t nact = C->pop[{p}].nact;",
                               "for (int64_t q = 0; q < nact; q++) {",
                               "    const int64_t i = act[q];"])
            tail = [f"if ({cond}) spk[ns++] = (int32_t)i;"] if cond else []
            sparse += _indent(body + store + tail, 2)
            sparse += _indent(["}", f"C->pop[{p}].nspk = ns;"]) + ["}"]
            src += sparse

            # which neurons would not change at all if updated now
            L = Locals(self.T)
            body, cond, store = self.body(L)
            n_ref = f"const int64_t n = {self.T.i64(g.n)};"
            quiet = [f"static void p{p}_find_active({FN}, const double step_d, const double t_now, const double dt) {{"]
            quiet += _indent(L.lines + [n_ref, f"myr_pop *P = &C->pop[{p}];", "P->nact = 0;",
                                        "memset(P->touched, 0, (size_t)n);",
                                        "for (int64_t i = 0; i < n; i++) {"])
            same = " & ".join(f"(n_{s} == x_{s})" for s in g.model.states) or "1"
            test = f"const int still = nr & {same}" + (f" & !({cond})" if cond else "") + ";"
            quiet += _indent(body + [test, "if (!still) myr_touch(P, (int32_t)i);"], 2)
            quiet += _indent(["}"]) + ["}"]
            src += quiet

        src += self.after_spikes()
        return src

    def after_spikes(self):
        """Bookkeeping right after the threshold, and the reset statements."""
        g, p = self.g, self.p
        src = []
        if g.threshold is not None:
            L = Locals(self.T)
            last = L.array(f"p{p}_lastspike", g.lastspike)
            lines = [f"const int32_t i = C->pop[{p}].spk[q];", f"{last}[i] = t_now;"]
            if g.refractory is not None:
                until = L.array(f"p{p}_until", g.until)
                if g.ref_condition is not None:
                    lines.append(f"{until}[i] = 1e300;")
                else:
                    name = self.resolver(L, lambda s: L.array(f"p{p}_{s}", g.data[s]) + "[i]")
                    lines.append(f"const double len = floor({to_c(g.ref_time, name)}/dt + 1e-3);")
                    lines.append(f"{until}[i] = step_d + (len > 1.0 ? len : 1.0);")
            src += [f"static void p{p}_spiked({FN}, const double step_d, const double t_now, const double dt) {{"]
            src += _indent(L.lines + [f"for (int64_t q = 0; q < C->pop[{p}].nspk; q++) {{"])
            src += _indent(lines, 2) + _indent(["}"]) + ["}"]
        if g.reset:
            L = Locals(self.T)

            def arr(s):
                return L.array(f"p{p}_{s}", g.data[s]) + "[i]"

            name = self.resolver(L, arr)
            lines = [f"const int32_t i = C->pop[{p}].spk[q];"]
            for st in g.reset:
                if st.target not in g.data:
                    raise ModelError(f"{g.name}: reset writes {st.target!r}, which is not a variable of the group")
                lines.append(f"{arr(st.target)} {st.op} {to_c(st.expr, name)};")
            src += [f"static void p{p}_reset({FN}, const double t_now, const double dt) {{"]
            src += _indent(L.lines + [f"for (int64_t q = 0; q < C->pop[{p}].nspk; q++) {{"])
            src += _indent(lines, 2) + _indent(["}"]) + ["}"]
        return src


# ================================================================== synapses

class SynapseCode:
    def __init__(self, net, syn, T: Tables):
        self.net, self.s, self.T = net, syn, T
        self.k = syn.index

    # -- names -------------------------------------------------------------------------------

    def where(self, n):
        """('syn'|'pre'|'post'|'const'|'builtin', base name)"""
        s = self.s
        if n in s.data:
            return "syn", n
        if n in s.subs:
            return "sub", n
        if n.endswith("_pre") and s.source._has(n[:-4]):
            return "pre", n[:-4]
        if n.endswith("_post") and s.target._has(n[:-5]):
            return "post", n[:-5]
        if n in s.params:
            return "const", n
        if s.target._has(n):
            return "post", n
        if n in ("t", "dt", "i", "j", "N_pre", "N_post", "lastupdate"):
            return "builtin", n
        raise ModelError(f"{s.name}: unknown name {n!r}")

    def resolver(self, L: Locals, syn_index="k", pre_index="i", post_index="j"):
        s, k = self.s, self.k

        def neuron(group, side, base, index):
            if base in group.subs:
                return "(" + to_c(group.subs[base], lambda n: neuron_name(group, side, n, index)) + ")"
            return L.array(f"{side}{k}_{base}", group.data[base]) + f"[{index}]"

        def neuron_name(group, side, n, index):
            if n in group.data or n in group.subs:
                return neuron(group, side, n, index)
            if n in group.params:
                return L.const(f"k{side}{k}_{n}", group.params[n])
            if n in ("t", "dt"):
                return "t_now" if n == "t" else "dt"
            raise ModelError(f"{s.name}: {n!r} cannot be used through a synapse")

        def name(n):
            kind, base = self.where(n)
            if kind == "syn":
                return L.array(f"s{k}_{base}", s.data[base]) + f"[{syn_index}]"
            if kind == "sub":
                return "(" + to_c(s.subs[base], name) + ")"
            if kind == "pre":
                return neuron(s.source, "pre", base, pre_index)
            if kind == "post":
                return neuron(s.target, "post", base, post_index)
            if kind == "const":
                return L.const(f"ks{k}_{base}", s.params[base])
            return {"t": "t_now", "dt": "dt", "i": f"(double){pre_index}", "j": f"(double){post_index}",
                    "N_pre": str(float(s.source.n)), "N_post": str(float(s.target.n)),
                    "lastupdate": L.array(f"s{k}_lastupdate", s.lastupdate) + f"[{syn_index}]"}[base]

        return name

    # -- event code --------------------------------------------------------------------------

    def decay(self, L: Locals, name):
        """Catch up the event-driven variables of synapse k."""
        s, k = self.s, self.k
        if not s.event_driven:
            return []
        last = L.array(f"s{k}_lastupdate", s.lastupdate)
        lines = [f"const double gap = t_now - {last}[k];"]
        for var, (a, b) in s.event_driven.items():
            x = L.array(f"s{k}_{var}", s.data[var]) + "[k]"
            if a == 0:
                lines.append(f"{x} += ({sympy_to_c(b, name)})*gap;")
            elif b == 0:
                lines.append(f"{x} *= exp(({sympy_to_c(a, name)})*gap);")
            else:
                rest = f"(-({sympy_to_c(b, name)})/({sympy_to_c(a, name)}))"
                lines.append(f"{x} = {rest} + ({x} - {rest})*exp(({sympy_to_c(a, name)})*gap);")
        lines.append(f"{last}[k] = t_now;")
        return lines

    def statements(self, L: Locals, stmts, what):
        """(lines that catch up the event-driven variables, the statements, sides of neurons written)"""
        s, k = self.s, self.k
        name = self.resolver(L)
        decay = self.decay(L, name)
        lines, touched = [], set()
        for st in stmts:
            kind, base = self.where(st.target)
            rhs = to_c(st.expr, name)
            guard = ""
            if kind == "syn":
                lhs = L.array(f"s{k}_{base}", s.data[base]) + "[k]"
            elif kind in ("pre", "post"):
                group = s.source if kind == "pre" else s.target
                index = "i" if kind == "pre" else "j"
                if base not in group.data:
                    raise ModelError(f"{s.name}: {what} writes {st.target!r}, which cannot be assigned")
                lhs = L.array(f"{kind}{k}_{base}", group.data[base]) + f"[{index}]"
                touched.add(kind)
                if group.refractory is not None and base in group.model.frozen:
                    until = L.array(f"{kind}{k}_until", group.until)
                    guard = f"if ({until}[{index}] <= step_d) "
            else:
                raise ModelError(f"{s.name}: {what} writes {st.target!r}, which cannot be assigned")
            lines.append(f"{guard}{lhs} {st.op} {rhs};")
        return decay, lines, touched

    def pre_function(self):
        """s<k>_push puts this step's spikes in the queue; s<k>_pre runs on_pre for the synapses whose delay is up."""
        s, k, T = self.s, self.k, self.T
        src_p, dst_p = s.source.index, s.target.index
        one_delay = len(s.delay_steps) == 1

        P = Locals(T, restrict=False)
        rp = P.array(f"s{k}_rowptr", s.rowptr, const=True)
        ds = P.array(f"s{k}_dsyn", s.dsyn, const=True)
        push = [f"static int s{k}_push({FN}) {{"] + _indent(P.lines + [
            f"const myr_pop *S = &C->pop[{src_p}];",
            f"myr_queue *Q = &C->q[{k}];",
            "myr_evvec *h = &Q->slot[C->step % Q->len];",
            "h->n = 0;",
            "for (int64_t q = 0; q < S->nspk; q++) {",
            "    const int32_t i = S->spk[q];",
            f"    const int64_t k = {rp}[i];",
            f"    if (k < {rp}[i + 1] && myr_ev_push(h, i, k, {ds}[k])) return -1;",
            "}",
            "return 0;"]) + ["}"]

        L = Locals(T, restrict=False)
        decay, lines, touched = self.statements(L, s.on_pre, "on_pre")
        dsteps = L.array(f"s{k}_dsteps", s.delay_steps, const=True)
        rp = L.array(f"s{k}_rowptr", s.rowptr, const=True)
        post = L.array(f"s{k}_post", s.post_sorted, const=True)
        ds = L.array(f"s{k}_dsyn", s.dsyn, const=True)
        if "post" in touched:
            lines.append(f"if (touch_post) myr_touch(&C->pop[{dst_p}], j);")
        if "pre" in touched:
            lines.append(f"if (touch_pre) myr_touch(&C->pop[{src_p}], i);")
        out = [f"MYR_INLINE void s{k}_pre_k({FN}, const double step_d, const double t_now, const double dt,",
               "                       const int touch_pre, const int touch_post) {"]
        out += _indent(L.lines)
        out += _indent([
            f"myr_queue *Q = &C->q[{k}];",
            f"for (int64_t g = 0; g < {T.i64(len(s.delay_steps))}; g++) {{",
            f"    const int64_t d = {dsteps}[g];",
            "    if (C->step < d) break;",
            "    myr_evvec *h = &Q->slot[(C->step - d) % Q->len];",
            "    for (int64_t q = 0; q < h->n; q++) {",
            "        myr_ev *e = &h->d[q];"])
        if one_delay:
            out += _indent([
                "const int32_t i = e->i;",
                "const int64_t k0 = e->k;",
                f"const int64_t k1 = {rp}[i + 1];"], 3)
        else:
            out += _indent([
                "if (e->next != d) continue;",
                "const int32_t i = e->i;",
                f"const int64_t end = {rp}[i + 1];",
                "const int64_t k0 = e->k;",
                "int64_t k1 = k0 + 1;",
                f"while (k1 < end && {ds}[k1] == d) k1++;",
                "e->k = k1;",
                f"e->next = k1 < end ? {ds}[k1] : -1;"], 3)
        if decay:          # each synapse appears once in the run, so this loop is safe to vectorise
            out += _indent(["#pragma omp simd", "for (int64_t k = k0; k < k1; k++) {"], 3)
            out += _indent(decay, 4) + _indent(["}"], 3)
        out += _indent(["for (int64_t k = k0; k < k1; k++) {", f"    const int32_t j = {post}[k];"], 3)
        out += _indent(lines, 4)
        out += _indent(["}"], 3)
        out += _indent(["    }", "}"]) + ["}"]
        out += [f"static void s{k}_pre({FN}, const double step_d, const double t_now, const double dt) {{",
                f"    if (C->pop[{src_p}].sparse || C->pop[{dst_p}].sparse)",
                f"        s{k}_pre_k({ARGS}, step_d, t_now, dt, C->pop[{src_p}].sparse, C->pop[{dst_p}].sparse);",
                f"    else s{k}_pre_k({ARGS}, step_d, t_now, dt, 0, 0);",
                "}"]
        return push + out

    def post_function(self):
        s, k = self.s, self.k
        L = Locals(self.T, restrict=False)
        decay, lines, touched = self.statements(L, s.on_post, "on_post")
        src_p, dst_p = s.source.index, s.target.index
        rp = L.array(f"s{k}_byp_ptr", s.byp_ptr, const=True)
        ids = L.array(f"s{k}_byp_id", s.byp_id, const=True)
        pre = L.array(f"s{k}_byp_pre", s.byp_pre, const=True)
        if "post" in touched:
            lines.append(f"if (C->pop[{dst_p}].sparse) myr_touch(&C->pop[{dst_p}], j);")
        if "pre" in touched:
            lines.append(f"if (C->pop[{src_p}].sparse) myr_touch(&C->pop[{src_p}], i);")
        out = [f"static void s{k}_post({FN}, const double step_d, const double t_now, const double dt) {{"]
        out += _indent(L.lines)
        out += _indent([
            f"const myr_pop *T_ = &C->pop[{dst_p}];",
            "for (int64_t f = 0; f < T_->nspk; f++) {",
            "    const int32_t j = T_->spk[f];",
            f"    const int64_t q0 = {rp}[j], q1 = {rp}[j + 1];"])
        head = ["for (int64_t q = q0; q < q1; q++) {", f"    const int64_t k = {ids}[q];",
                f"    const int32_t i = {pre}[q];"]
        # Every synapse in the loop is different. It can be vectorised as a whole unless something is added to a
        # neuron (the same one many times over) or a random number is drawn.
        draws = any("myr_uniform" in x or "myr_normal" in x for x in decay + lines)
        if not touched and not draws:
            out += _indent(["#pragma omp simd"] + head + _indent(decay + lines) + ["}"], 2)
        else:
            if decay:
                out += _indent(["#pragma omp simd", "for (int64_t q = q0; q < q1; q++) {",
                                f"    const int64_t k = {ids}[q];"] + _indent(decay) + ["}"], 2)
            out += _indent(head + _indent(lines) + ["}"], 2)
        out += _indent(["}"]) + ["}"]
        return out

    # -- summed variables --------------------------------------------------------------------

    def split(self, expr):
        """Write the summed expression as a list of (constant, pre factor, synapse factor, post factor).
        Returns None if some term mixes the two sides in a way that cannot be pulled apart."""
        s = self.s
        if {"rand", "randn"} & all_calls(expr, s.subs):
            return None
        kinds, table = {}, {}

        def expand_name(n, seen=()):
            kind, base = self.where(n)
            if kind == "sub":
                return to_sympy(s.subs[base], {}).xreplace(
                    {sp.Symbol(m): expand_name(m) for m in names_in(s.subs[base])})
            if kind in ("pre", "post"):
                group = s.source if kind == "pre" else s.target
                if base in group.subs:
                    e = to_sympy(group.subs[base], {})
                    repl = {}
                    for m in names_in(group.subs[base]):
                        if m in group.params:
                            repl[sp.Symbol(m)] = sp.Symbol(f"myrc_{kind}_{m}")
                            kinds[f"myrc_{kind}_{m}"] = "const"
                        else:
                            repl[sp.Symbol(m)] = expand_name(f"{m}_{kind}")
                    return e.xreplace(repl)
                key = f"{base}_{kind}"
                kinds[key] = kind
                table[key] = n
                return sp.Symbol(key)
            if kind == "builtin" and base in ("i", "j"):
                key = base
                kinds[key] = "pre" if base == "i" else "post"
                table[key] = n
                return sp.Symbol(key)
            kinds[n] = "syn" if kind == "syn" or base == "lastupdate" else "const"
            table[n] = n
            return sp.Symbol(n)

        e = to_sympy(expr, {})
        e = sp.expand_mul(e.xreplace({sp.Symbol(n): expand_name(n) for n in names_in(expr)}))
        terms = []
        for term in sp.Add.make_args(e):
            parts = dict(const=[], pre=[], syn=[], post=[])
            for factor in sp.Mul.make_args(term):
                sides = {kinds[str(x)] for x in factor.free_symbols} - {"const"}
                if len(sides) > 1:
                    return None
                parts[sides.pop() if sides else "const"].append(factor)
            terms.append(tuple(sp.Mul(*parts[key]) for key in ("const", "pre", "syn", "post")))
        return terms, table

    def summed_function(self, var, expr, number):
        s, k = self.s, self.k
        L = Locals(self.T, restrict=False)
        rp = L.array(f"s{k}_byp_ptr", s.byp_ptr, const=True)
        pre = L.array(f"s{k}_byp_pre", s.byp_pre, const=True)
        out_name = L.array(f"post{k}_{var}", s.target.data[var])
        n_pre, n_post = self.T.i64(s.source.n), self.T.i64(s.target.n)
        head = [f"static void s{k}_sum{number}({FN}, const double t_now, const double dt) {{"]
        split = self.split(expr)
        if split is None:
            name = self.resolver(L)
            need_id = True
            body = [f"const int32_t i = {pre}[q];"]
            text = to_c(expr, name)
            if "[k]" in text and need_id:
                ids = L.array(f"s{k}_byp_id", s.byp_id, const=True)
                body.append(f"const int64_t k = {ids}[q];")
            body.append(f"acc += {text};")
            out = head + _indent(L.lines + [
                f"for (int64_t j = 0; j < {n_post}; j++) {{",
                "    double acc = 0.0;",
                f"    for (int64_t q = {rp}[j]; q < {rp}[j + 1]; q++) {{"])
            out += _indent(body, 3)
            out += _indent(["    }", f"    {out_name}[j] += acc;", "}"]) + ["}"]
            return out

        terms, table = split

        def symbol_text(index_pre="i", index_post="j", index_syn="k"):
            name = self.resolver(L, syn_index=index_syn, pre_index=index_pre, post_index=index_post)

            def f(sym):
                if sym.startswith("myrc_"):
                    _, side, base = sym.split("_", 2)
                    group = s.source if side == "pre" else s.target
                    return L.const(f"k{side}{k}_{base}", group.params[base])
                return name(table[sym])

            return f

        pre_arrays, lines_pre = {}, []
        groups = {}                        # (pre factor, syn factor) -> accumulator name
        for const, f_pre, f_syn, f_post in terms:
            if (f_pre, f_syn) not in groups:
                groups[(f_pre, f_syn)] = f"acc{len(groups)}"
            if f_pre != 1 and f_pre not in pre_arrays:
                buf = s._scratch(number, len(pre_arrays))
                u = L.array(f"s{k}_u{number}_{len(pre_arrays)}", buf)
                pre_arrays[f_pre] = u
                lines_pre.append(f"#pragma GCC ivdep")
                lines_pre.append(f"for (int64_t i = 0; i < {n_pre}; i++) {u}[i] = {sympy_to_c(f_pre, symbol_text())};")

        inner, inits = [], []
        need_id = False
        for (f_pre, f_syn), acc in groups.items():
            factors = []
            if f_syn != 1:
                if f_syn.is_Symbol and str(f_syn) in s.data and str(f_syn) not in s.changed:
                    ws = L.array(f"s{k}_bypost_{f_syn}", s._by_post(str(f_syn)), const=True)
                    factors.append(f"{ws}[q]")
                else:
                    need_id = True
                    factors.append(sympy_to_c(f_syn, symbol_text()))
            if f_pre != 1:
                factors.append(f"{pre_arrays[f_pre]}[{pre}[q]]")
            inits.append(f"double {acc} = 0.0;")
            inner.append(f"{acc} += {'*'.join(factors) if factors else '1.0'};")
        if need_id:
            ids = L.array(f"s{k}_byp_id", s.byp_id, const=True)
            inner = [f"const int64_t k = {ids}[q];", f"const int32_t i = {pre}[q];"] + inner

        total = []
        for const, f_pre, f_syn, f_post in terms:
            factors = [groups[(f_pre, f_syn)]]
            if f_post != 1:
                factors.append(sympy_to_c(f_post, symbol_text()))
            if const != 1:
                factors.append(sympy_to_c(const, symbol_text()))
            total.append("*".join(factors))

        out = head + _indent(L.lines + lines_pre + [f"for (int64_t j = 0; j < {n_post}; j++) {{"])
        out += _indent(inits + [f"for (int64_t q = {rp}[j]; q < {rp}[j + 1]; q++) {{"], 2)
        out += _indent(inner, 3)
        out += _indent(["}", f"{out_name}[j] += " + " + ".join(total) + ";"], 2)
        out += _indent(["}"]) + ["}"]
        return out


# ================================================================== the whole file

def generate(net):
    """Returns (C source, Tables)."""
    T = Tables()
    dt_k = T.dbl(net.dt)
    src = ["#include \"myriad_rt.h\"", ""]
    neurons = {g.index: NeuronCode(net, g, T) for g in net.groups if g.kind == "neurons"}
    for code in neurons.values():
        src += code.functions() + [""]

    syn_codes = [SynapseCode(net, s, T) for s in net._synapses]
    push_calls, pre_calls, post_calls, sum_calls, zero = [], [], [], [], {}
    for sc in syn_codes:
        s = sc.s
        if s.n_synapses == 0:
            continue
        if s.on_pre:
            src += sc.pre_function() + [""]
            push_calls.append(f"if (s{s.index}_push({ARGS})) err = -1;")
            pre_calls.append(f"s{s.index}_pre({ARGS}, step_d, t_now, dt);")
        if s.on_post:
            src += sc.post_function() + [""]
            post_calls.append(f"s{s.index}_post({ARGS}, step_d, t_now, dt);")
        for number, (var, expr) in enumerate(s.summed.items()):
            src += sc.summed_function(var, expr, number) + [""]
            sum_calls.append(f"s{s.index}_sum{number}({ARGS}, t_now, dt);")
    for s in net._synapses:
        for var in s.summed:
            zero[(s.target.index, var)] = s.target

    setup, loop = [], []

    # state monitors record the values at the start of the step
    for m, mon in enumerate(net._state_monitors):
        g = mon.group
        L = Locals(T)
        code = neurons[g.index]
        value = code.resolver(L, lambda s: L.array(f"p{g.index}_{s}", g.data[s]) + "[i]")(mon.var)
        ids = L.array(f"m{m}_ids", mon.ids, const=True)
        src += [f"static int m{m}_record({FN}, const double t_now, const double dt) {{"]
        src += _indent(L.lines + [f"double *row = myr_state_row(&C->tm[{m}]);",
                                  "if (!row) return -1;",
                                  f"for (int64_t q = 0; q < {T.i64(len(mon.ids))}; q++) {{",
                                  f"    const int64_t i = {ids}[q];",
                                  f"    row[q] = {value};",
                                  "}", "return 0;"]) + ["}", ""]
        loop.append(f"if (C->step % {T.i64(mon.every)} == 0 && m{m}_record({ARGS}, t_now, dt)) {{ err = -1; break; }}")

    # summed variables
    for (p, var), group in zero.items():
        setup.append(f"double *restrict z{p}_{var} = {T.ptr(group.data[var])};")
        loop.append(f"memset(z{p}_{var}, 0, sizeof(double)*(size_t)C->pop[{p}].n);")
    loop += sum_calls

    # state update and threshold
    for p, code in neurons.items():
        g = code.g
        args = f"{ARGS}, step_d, t_now, dt"
        if code.sparse_ok:
            mode = {"dense": 0, "sparse": 1, "auto": 2}[g.update]
            if mode:
                setup.append(f"p{p}_find_active({ARGS}, (double)C->step, (double)C->step*dt, dt);")
                setup.append(f"C->pop[{p}].sparse = {1 if mode == 1 else f'C->pop[{p}].nact * 4 < C->pop[{p}].n'};")
            else:
                setup.append(f"C->pop[{p}].sparse = 0;")
            if mode == 2:
                loop.append(f"if (C->pop[{p}].sparse && C->pop[{p}].nact * 2 > C->pop[{p}].n) C->pop[{p}].sparse = 0;")
            loop.append(f"if (C->pop[{p}].sparse) p{p}_sparse({args}); else p{p}_dense({args});")
        else:
            setup.append(f"C->pop[{p}].sparse = 0;")
            loop.append(f"p{p}_dense({args});")
        if g.threshold is not None:
            loop.append(f"p{p}_spiked({args});")

    # spike sources
    for g in net.groups:
        p = g.index
        if g.kind == "poisson":
            mark = T.ptr(g._mark)
            if g.rates.ndim == 0:
                prob = float(g.rates) * net.dt * 1e-3
                loop.append(f"myr_poisson_uniform(C, &C->pop[{p}], {T.dbl(prob)}, {mark});")
            else:
                loop.append(f"myr_poisson_each(C, &C->pop[{p}], {T.ptr(g.rates)}, dt*1e-3);")
        elif g.kind == "generator":
            loop.append(f"myr_train(C, &C->pop[{p}], {T.ptr(g.steps)}, {T.ptr(g.ids)}, {T.i64(len(g.ids))});")

    loop += push_calls + pre_calls

    for d, drv in enumerate(net._drives):
        g = drv.target
        p = g.index
        setup.append(f"myr_drive d{d};")
        setup.append(f"myr_drive_prepare(&d{d}, {T.i64(len(drv.ids))}, {T.i64(drv.n)}, {T.dbl(drv.rate * net.dt * 1e-3)});")
        until = T.ptr(g.until) if (g.refractory is not None and drv.var in g.model.frozen) else "NULL"
        loop.append(f"myr_drive_apply(&d{d}, &C->rng, {T.ptr(drv.ids)}, {T.dbl(drv.weight)}, {T.ptr(g.data[drv.var])}, "
                    f"{until}, step_d, &C->pop[{p}], {T.ptr(drv._tmp)}, {T.ptr(drv._cnt)}, {T.ptr(drv._mark)});")

    loop += post_calls

    for p, code in neurons.items():
        if code.g.reset:
            loop.append(f"p{p}_reset({ARGS}, t_now, dt);")

    for m, mon in enumerate(net._spike_monitors):
        p = mon.group.index
        keep = f"const uint8_t *keep = {T.ptr(mon.mask)}; " if mon.mask is not None else ""
        test = "if (keep[P->spk[q]]) " if mon.mask is not None else ""
        loop.append(f"{{ const myr_pop *P = &C->pop[{p}]; {keep}for (int64_t q = 0; q < P->nspk; q++) "
                    f"{test}if (myr_spike_record(&C->sm[{m}], P->spk[q], C->step)) err = -1; }}")

    src += [f"MYR_API int myr_run({FN}, int64_t nsteps) {{",
            f"    const double dt = {dt_k};",
            "    int err = 0;",
            "#ifdef __SSE2__",
            "    const unsigned int csr = _mm_getcsr();",
            "    _mm_setcsr(csr | 0x8040);   /* denormals to zero: decaying variables would otherwise slow down */",
            "#endif"]
    src += _indent(setup)
    src += ["    for (int64_t n_ = 0; n_ < nsteps && !err; n_++) {",
            "        const double step_d = (double)C->step;",
            "        const double t_now = step_d*dt;",
            "        (void)t_now;"]
    src += _indent(loop, 2)
    src += ["        C->step++;",
            "    }",
            "#ifdef __SSE2__",
            "    _mm_setcsr(csr);",
            "#endif",
            "    return err;",
            "}", ""]
    return "\n".join(src), T
