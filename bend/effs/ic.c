// IC, native
// ==========

// nt.reduce (bend/Native.bend): bend/IC.bend's loop (`reduce`) in C, on
// the same net. The agents are one Array<U32>, eight words per agent; the
// templates another; the rest of the control state (Ctl) comes in and goes
// out as words. Every rule here is IC.bend's, word for word: the same
// agents allocated in the same order from the same free list, the same
// wires, the same LIFO stack of active pairs. So the net this leaves is
// the net IC.bend's loop would leave, and so are the interactions spent.
//
// It fires every pair it can and stops at the first it leaves to Bend:
// the rules that make a stuck value (their message is a Bend String, kept
// in Ctl's cold part), an applied unbounded-recursion step (--fast counts
// its unrolls there too), and a pair no rule fires. Bend fires that pair
// with IC.bend's own code (Native.bend's loop), then calls this again.
// An internal error comes back as a code (`why`) that Bend turns into
// IC.bend's message.
//
// The parts between `// <generated NAME>` and `// </generated>` are printed
// by bend/dev/genic.bend: the dispatch from IC.bend's rule.of, the rules from
// bend/Rules.bend's table. Change them there. What is written here by hand is
// the machine under them: the net's words, instantiation, guided copying and
// the loop. The GPU's loop (P8 N5) is the same machine as a compute shader,
// bend/effs/ic.comp, whose SPIR-V genic prints here too (`spirv`).

// <generated dispatch>
#define NT_ROOT 1
#define NT_EXT 2
#define NT_ERA 3
#define NT_ZERO 4
#define NT_GATE 5
#define NT_CONST 6
#define NT_REF 7
#define NT_PAIR 8
#define NT_ABORTED 9
#define NT_DUP 10
#define NT_SPLIT 11
#define NT_SETENV 12
#define NT_APPLY 13
#define NT_SCRUT 14
#define NT_LEFT 16
#define NT_RIGHT 17
#define NT_STUCK 18
#define NT_KINDS 19

// The rules, as IC.bend's type Rule names them. NT_BEND: left to Bend.
enum {
  NT_NONE,
  NT_BEND,
  NT_SETENV_PAIR,
  NT_PASS,
  NT_APPLY_REF,
  NT_AWAIT_GATE,
  NT_PASS_APP,
  NT_SELECT_GATE,
  NT_SCRUT_PAIR,
  NT_PROJECT_LEFT,
  NT_PROJECT_RIGHT,
  NT_SPLIT_PAIR,
  NT_SPLIT_ZERO,
  NT_SPLIT_ABORTED,
  NT_SPLIT_STUCK,
  NT_ERA_PAIR,
  NT_ERA_ABORTED,
  NT_ERA_LEAF,
  NT_DUP_PLANNED,
  NT_DUP_ABORTED,
  NT_DUP_DUP,
  NT_DUP_LEAF,
  NT_OPEN,
};

// IC.bend's rule.of, for the first kind then the second.
static const u8 nt_rule[NT_KINDS][NT_KINDS] = {
  [NT_ERA] = {[NT_ZERO] = NT_ERA_LEAF, [NT_GATE] = NT_ERA_LEAF, [NT_CONST] = NT_ERA_LEAF, [NT_REF] = NT_ERA_LEAF, [NT_PAIR] = NT_ERA_PAIR, [NT_ABORTED] = NT_ERA_ABORTED, [NT_STUCK] = NT_ERA_LEAF, },
  [NT_DUP] = {[NT_ZERO] = NT_DUP_LEAF, [NT_GATE] = NT_DUP_LEAF, [NT_CONST] = NT_DUP_LEAF, [NT_REF] = NT_DUP_LEAF, [NT_PAIR] = NT_DUP_PLANNED, [NT_ABORTED] = NT_DUP_ABORTED, [NT_DUP] = NT_DUP_DUP, [NT_STUCK] = NT_DUP_LEAF, },
  [NT_SPLIT] = {[NT_ZERO] = NT_SPLIT_ZERO, [NT_GATE] = NT_BEND, [NT_CONST] = NT_OPEN, [NT_REF] = NT_BEND, [NT_PAIR] = NT_SPLIT_PAIR, [NT_ABORTED] = NT_SPLIT_ABORTED, [NT_STUCK] = NT_SPLIT_STUCK, },
  [NT_SETENV] = {[NT_ZERO] = NT_BEND, [NT_GATE] = NT_BEND, [NT_CONST] = NT_OPEN, [NT_REF] = NT_BEND, [NT_PAIR] = NT_SETENV_PAIR, [NT_ABORTED] = NT_PASS, [NT_STUCK] = NT_PASS, },
  [NT_APPLY] = {[NT_ZERO] = NT_BEND, [NT_GATE] = NT_AWAIT_GATE, [NT_CONST] = NT_OPEN, [NT_REF] = NT_APPLY_REF, [NT_PAIR] = NT_BEND, [NT_ABORTED] = NT_PASS_APP, [NT_STUCK] = NT_PASS_APP, },
  [NT_SCRUT] = {[NT_ZERO] = NT_SELECT_GATE, [NT_GATE] = NT_BEND, [NT_CONST] = NT_OPEN, [NT_REF] = NT_BEND, [NT_PAIR] = NT_SCRUT_PAIR, [NT_ABORTED] = NT_PASS, [NT_STUCK] = NT_PASS, },
  [NT_LEFT] = {[NT_ZERO] = NT_PASS, [NT_GATE] = NT_BEND, [NT_CONST] = NT_OPEN, [NT_REF] = NT_BEND, [NT_PAIR] = NT_PROJECT_LEFT, [NT_ABORTED] = NT_PASS, [NT_STUCK] = NT_PASS, },
  [NT_RIGHT] = {[NT_ZERO] = NT_PASS, [NT_GATE] = NT_BEND, [NT_CONST] = NT_OPEN, [NT_REF] = NT_BEND, [NT_PAIR] = NT_PROJECT_RIGHT, [NT_ABORTED] = NT_PASS, [NT_STUCK] = NT_PASS, },
};
// </generated>

// Internal errors (IC.bend's `fail` messages), for Bend to name.
#define NT_WHY_PAIR   1  // "dupRegion: nothing to pair"
#define NT_WHY_COPIES 2  // "dup-closure: no copies"

typedef struct {
  u32* m;    // the agents' words
  u32* t;    // the templates' words
  u32  sp, bump, free, label, fuel, err, cap, why;
  u32* js;   // guided copying's jobs (dupRegion), a stack of (s, p)
  u32  jn, jcap;
  u32* vs;   // and its copies
  u32  vn, vcap;
  Env  e;
  Term mt;   // the agents' block
  Term tt;   // the templates' block (the GPU's loop copies it whole)
} Nt;

// The x86-64 loop (generated below) reads Nt at these offsets.
_Static_assert(__builtin_offsetof(Nt, m) == 0 && __builtin_offsetof(Nt, t) == 8, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, sp) == 16 && __builtin_offsetof(Nt, bump) == 20, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, free) == 24 && __builtin_offsetof(Nt, label) == 28, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, fuel) == 32 && __builtin_offsetof(Nt, err) == 36, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, cap) == 40 && __builtin_offsetof(Nt, why) == 44, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, js) == 48 && __builtin_offsetof(Nt, jcap) == 60, "Nt's layout");
_Static_assert(__builtin_offsetof(Nt, vs) == 64 && __builtin_offsetof(Nt, vcap) == 76, "Nt's layout");

// The net
// -------

#define NT_K(x, n)  ((x)->m[(n) * 8])
#define NT_A(x, n)  ((x)->m[(n) * 8 + 4])
#define NT_B(x, n)  ((x)->m[(n) * 8 + 5])
#define NT_P1(x, n) ((x)->m[(n) * 8 + 2])
#define NT_P2(x, n) ((x)->m[(n) * 8 + 3])
#define NT_IDX(p)   (((p) >> 2) * 8 + 1 + ((p) & 3))

// grow: twice the room for agents and stacked pairs, the old ones copied
// over, the rest zero (a new block, as Array.new makes it).
static void nt_grow(Nt* x) {
  u64 words = (u64)x->cap * 8;
  u32 c = 0;
  while ((1ull << c) < words) {
    c += 1;
  }
  c += 1;
  u64 loc = heap_alloc(x->e, c - 1);
  u32* m = (u32*)blk_ptr(x->e.mem, loc, 0);
  memcpy(m, x->m, words * 4);
  memset(m + words, 0, words * 4);
  blk_free(x->e, x->mt);
  x->mt  = term_blk(false, c, loc);
  x->m   = m;
  x->cap = x->cap * 2;
}

// alloc: the last agent freed, else the next unused one.
static inline u32 nt_alloc(Nt* x, u32 k, u32 a, u32 b) {
  u32 id;
  if (x->free != 0) {
    id = x->free;
    x->free = x->m[id * 8 + 1];
  } else {
    if (x->bump >= x->cap) {
      nt_grow(x);
    }
    id = x->bump;
    x->bump = id + 1;
  }
  x->m[id * 8]     = k;
  x->m[id * 8 + 4] = a;
  x->m[id * 8 + 5] = b;
  return id;
}

// delete: the agent's kind cleared, and it heads the free list.
static inline void nt_delete(Nt* x, u32 n) {
  x->m[n * 8 + 1] = x->free;
  x->m[n * 8]     = 0;
  x->free         = n;
}

static inline void nt_push(Nt* x, u32 a, u32 b) {
  if (x->sp >= x->cap) {
    nt_grow(x);
  }
  x->m[x->sp * 8 + 6] = a;
  x->m[x->sp * 8 + 7] = b;
  x->sp += 1;
}

// connect: p wired to q; two principal ports meeting are an active pair.
static inline void nt_connect(Nt* x, u32 p, u32 q) {
  x->m[NT_IDX(p)] = q;
  x->m[NT_IDX(q)] = p;
  if ((p & 3) == 0 && (q & 3) == 0) {
    u32 a = p >> 2;
    u32 b = q >> 2;
    if (x->m[a * 8] > 2 && x->m[b * 8] > 2) {
      nt_push(x, a, b);
    }
  }
}

// spend: one interaction, or the error that fuel ran out.
static inline void nt_spend(Nt* x) {
  if (x->fuel == 0) {
    x->err = 1;
  } else {
    x->fuel -= 1;
  }
}

static inline void nt_del2(Nt* x, u32 n, u32 m) {
  nt_delete(x, n);
  nt_delete(x, m);
}

static inline void nt_fail(Nt* x, u32 why) {
  x->err = 2;
  x->why = why;
}

// Instantiation (IC.bend's `instantiate`; the store's layout is described
// there).
static inline u32 nt_tr(Nt* x, u32 p, u32 e, u32 env, u32 res, u32 map) {
  if ((p >> 2) == e) {
    return (p & 3) == 0 ? env : res;
  }
  return x->t[map + (p >> 2)] * 4 + (p & 3);
}

static void nt_instantiate(Nt* x, u32 tid, u32 env, u32 res) {
  u32* t   = x->t;
  u32 map  = t[1];
  u32 off  = t[2 + tid];
  u32 k    = t[off];
  u32 e    = t[off + 1];
  u32 l    = t[off + 2];
  u32 w    = t[off + 3];
  u32 base = x->label;
  x->label += l;
  for (u32 i = 0; i < k; i += 1) {
    if (i != e) {
      u32 at = off + 4 + 3 * i;
      u32 kk = t[at];
      t[map + i] = nt_alloc(x, kk, kk == NT_DUP ? t[at + 1] + base : t[at + 1], t[at + 2]);
    }
  }
  u32 at = off + 4 + 3 * k;
  for (u32 j = 0; j < w; j += 1, at += 2) {
    u32 p = nt_tr(x, t[at], e, env, res, map);
    u32 q = nt_tr(x, t[at + 1], e, env, res, map);
    nt_connect(x, p, q);
  }
}

// Guided copying (IC.bend's `region`): copy what the shapes vouch for and
// is materialized, agent by agent, a Dup of label l at every frontier.

#define NT_JOB_PAIR 0xFFFFFFFFu

static void nt_job(Nt* x, u32 s, u32 p) {
  if (x->jn + 2 > x->jcap) {
    x->jcap = x->jcap ? x->jcap * 2 : 256;
    x->js = realloc(x->js, x->jcap * sizeof(u32));
  }
  x->js[x->jn]     = s;
  x->js[x->jn + 1] = p;
  x->jn += 2;
}

static void nt_val(Nt* x, u32 v) {
  if (x->vn + 1 > x->vcap) {
    x->vcap = x->vcap ? x->vcap * 2 : 256;
    x->vs = realloc(x->vs, x->vcap * sizeof(u32));
  }
  x->vs[x->vn] = v;
  x->vn += 1;
}

// The walk's steps, for TELOMARE_IC_LOOP=prof (below).
static u64 np_region_jobs;

static void nt_region(Nt* x, u32 l) {
  while (x->jn > 0) {
    np_region_jobs += 1;
    x->jn -= 2;
    u32 s = x->js[x->jn];
    u32 p = x->js[x->jn + 1];
    if (s == NT_JOB_PAIR) {
      if (x->vn < 4) {
        nt_fail(x, NT_WHY_PAIR);
        x->jn = 0;
        return;
      }
      u32 b1 = x->vs[x->vn - 1];
      u32 b2 = x->vs[x->vn - 2];
      u32 a1 = x->vs[x->vn - 3];
      u32 a2 = x->vs[x->vn - 4];
      x->vn -= 4;
      u32 p1 = nt_alloc(x, NT_PAIR, 0, 0);
      u32 p2 = nt_alloc(x, NT_PAIR, 0, 0);
      nt_connect(x, p1 * 4 + 1, a1);
      nt_connect(x, p1 * 4 + 2, b1);
      nt_connect(x, p2 * 4 + 1, a2);
      nt_connect(x, p2 * 4 + 2, b2);
      nt_val(x, p2 * 4);
      nt_val(x, p1 * 4);
      continue;
    }
    u32 tag = x->t[s];
    u32 n   = p >> 2;
    u32 k   = NT_K(x, n);
    bool material = (p & 3) == 0;
    if (material && (k == NT_CONST || (tag == 1 && k == NT_ZERO) || (tag == 2 && k == NT_REF))) {
      u32 a = NT_A(x, n);
      u32 b = NT_B(x, n);
      nt_delete(x, n);
      u32 c1 = nt_alloc(x, k, a, b);
      u32 c2 = nt_alloc(x, k, a, b);
      nt_val(x, c2 * 4);
      nt_val(x, c1 * 4);
    } else if (material && k == NT_PAIR && (tag == 1 || tag == 4)) {
      u32 s1 = tag == 1 ? s : s + 2;
      u32 s2 = tag == 1 ? s : x->t[s + 1];
      u32 q1 = NT_P1(x, n);
      u32 q2 = NT_P2(x, n);
      nt_delete(x, n);
      nt_job(x, NT_JOB_PAIR, 0);
      nt_job(x, s2, q2);
      nt_job(x, s1, q1);
    } else {
      u32 d = nt_alloc(x, NT_DUP, l, 0);
      nt_connect(x, d * 4, p);
      nt_val(x, d * 4 + 2);
      nt_val(x, d * 4 + 1);
    }
  }
}

// The rules
// ---------

// A pair is (n, i) meeting (m, j), n first, as IC.bend's apply.rule has it.
typedef struct {
  u32 k, a, b, p1, p2;
} NtI;

static inline NtI nt_info(Nt* x, u32 n) {
  NtI i = {NT_K(x, n), NT_A(x, n), NT_B(x, n), NT_P1(x, n), NT_P2(x, n)};
  return i;
}

static void nt_dup_closure(Nt* x, u32 s, u32 n, NtI i, u32 m) {
  nt_spend(x);
  nt_delete(x, n);
  x->jn = 0;
  x->vn = 0;
  nt_job(x, s, m * 4);
  nt_region(x, i.a);
  if (x->vn < 2) {
    nt_fail(x, NT_WHY_COPIES);
    return;
  }
  u32 c1 = x->vs[x->vn - 1];
  u32 c2 = x->vs[x->vn - 2];
  nt_connect(x, c1, i.p1);
  nt_connect(x, c2, i.p2);
}

// A constant's part, word w: 0 as itself, a pair as a constant.
static inline u32 nt_const_node(Nt* x, u32 w) {
  return w == 0 ? nt_alloc(x, NT_ZERO, 0, 0) : nt_alloc(x, NT_CONST, w, 0);
}

// plan.of: where the plan of a pair headed at port p is, when p is a
// materialized code pointer whose code has one; else 0.
static inline u32 nt_plan_of(Nt* x, u32 p) {
  u32 h = p >> 2;
  if ((p & 3) == 0 && NT_K(x, h) == NT_REF) {
    return x->t[2 + x->t[0] + NT_A(x, h)];
  }
  return 0;
}

// <generated rules>
static void nt_dup_pair(Nt* x, u32 n, NtI i, u32 m, NtI j) {
  nt_spend(x);
  nt_del2(x, n, m);
  u32 p1 = nt_alloc(x, NT_PAIR, 0, 0);
  u32 p2 = nt_alloc(x, NT_PAIR, 0, 0);
  u32 dl = nt_alloc(x, NT_DUP, i.a, 0);
  u32 dr = nt_alloc(x, NT_DUP, i.a, 0);
  nt_connect(x, dl * 4, j.p1);
  nt_connect(x, dr * 4, j.p2);
  nt_connect(x, p1 * 4 + 1, dl * 4 + 1);
  nt_connect(x, p1 * 4 + 2, dr * 4 + 1);
  nt_connect(x, p2 * 4 + 1, dl * 4 + 2);
  nt_connect(x, p2 * 4 + 2, dr * 4 + 2);
  nt_connect(x, p1 * 4, i.p1);
  nt_connect(x, p2 * 4, i.p2);
}

// Inlined into its one caller: passed on the stack, the two infos cost a
// store-forwarding stall each (P8 N2: 15% of a run).
static inline __attribute__((always_inline)) void nt_apply(Nt* x, u8 r, u32 n, NtI i, u32 m, NtI j) {
  switch (r) {
    case NT_SETENV_PAIR: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 ap = nt_alloc(x, NT_APPLY, 0, 0);
      nt_connect(x, ap * 4, j.p1);
      nt_connect(x, ap * 4 + 1, j.p2);
      nt_connect(x, ap * 4 + 2, i.p1);
      return;
    }
    case NT_PASS: {
      nt_spend(x);
      nt_delete(x, n);
      nt_connect(x, m * 4, i.p1);
      return;
    }
    case NT_APPLY_REF: {
      nt_spend(x);
      nt_del2(x, n, m);
      nt_instantiate(x, j.a, i.p1, i.p2);
      return;
    }
    case NT_AWAIT_GATE: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 sc = nt_alloc(x, NT_SCRUT, 0, 0);
      nt_connect(x, sc * 4, i.p1);
      nt_connect(x, sc * 4 + 1, i.p2);
      return;
    }
    case NT_PASS_APP: {
      nt_spend(x);
      nt_delete(x, n);
      u32 e = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, e * 4, i.p1);
      nt_connect(x, m * 4, i.p2);
      return;
    }
    case NT_SELECT_GATE: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 sel = nt_alloc(x, NT_REF, 0, 4294967294u);
      nt_connect(x, sel * 4, i.p1);
      return;
    }
    case NT_SCRUT_PAIR: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 el = nt_alloc(x, NT_ERA, 0, 0);
      u32 er = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, el * 4, j.p1);
      nt_connect(x, er * 4, j.p2);
      u32 sel = nt_alloc(x, NT_REF, 1, 4294967293u);
      nt_connect(x, sel * 4, i.p1);
      return;
    }
    case NT_PROJECT_LEFT: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 e = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, e * 4, j.p2);
      nt_connect(x, j.p1, i.p1);
      return;
    }
    case NT_PROJECT_RIGHT: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 e = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, e * 4, j.p1);
      nt_connect(x, j.p2, i.p1);
      return;
    }
    case NT_SPLIT_PAIR: {
      nt_spend(x);
      nt_del2(x, n, m);
      nt_connect(x, j.p1, i.p1);
      nt_connect(x, j.p2, i.p2);
      return;
    }
    case NT_SPLIT_ZERO: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 c1 = nt_alloc(x, NT_ZERO, 0, 0);
      u32 c2 = nt_alloc(x, NT_ZERO, 0, 0);
      nt_connect(x, c1 * 4, i.p1);
      nt_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_SPLIT_ABORTED: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 l = x->label;
      x->label += 1;
      u32 dm = nt_alloc(x, NT_DUP, l, 0);
      nt_connect(x, dm * 4, j.p1);
      u32 a1 = nt_alloc(x, NT_ABORTED, j.a, 0);
      u32 a2 = nt_alloc(x, NT_ABORTED, j.a, 0);
      nt_connect(x, a1 * 4 + 1, dm * 4 + 1);
      nt_connect(x, a1 * 4, i.p1);
      nt_connect(x, a2 * 4 + 1, dm * 4 + 2);
      nt_connect(x, a2 * 4, i.p2);
      return;
    }
    case NT_SPLIT_STUCK: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 c1 = nt_alloc(x, NT_STUCK, j.a, 0);
      u32 c2 = nt_alloc(x, NT_STUCK, j.a, 0);
      nt_connect(x, c1 * 4, i.p1);
      nt_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_ERA_PAIR: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 el = nt_alloc(x, NT_ERA, 0, 0);
      u32 er = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, el * 4, j.p1);
      nt_connect(x, er * 4, j.p2);
      return;
    }
    case NT_ERA_ABORTED: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 e = nt_alloc(x, NT_ERA, 0, 0);
      nt_connect(x, e * 4, j.p1);
      return;
    }
    case NT_ERA_LEAF: {
      nt_spend(x);
      nt_del2(x, n, m);
      return;
    }
    case NT_DUP_PLANNED: {
      u32 s = nt_plan_of(x, j.p1);
      if (s == 0) {
        nt_dup_pair(x, n, i, m, j);
      } else {
        nt_dup_closure(x, s, n, i, m);
      }
      return;
    }
    case NT_DUP_ABORTED: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 a1 = nt_alloc(x, NT_ABORTED, j.a, 0);
      u32 a2 = nt_alloc(x, NT_ABORTED, j.a, 0);
      u32 dm = nt_alloc(x, NT_DUP, i.a, 0);
      nt_alloc(x, NT_ZERO, 0, 0);
      nt_connect(x, dm * 4, j.p1);
      nt_connect(x, a1 * 4 + 1, dm * 4 + 1);
      nt_connect(x, a2 * 4 + 1, dm * 4 + 2);
      nt_connect(x, a1 * 4, i.p1);
      nt_connect(x, a2 * 4, i.p2);
      return;
    }
    case NT_DUP_DUP: {
      nt_spend(x);
      nt_del2(x, n, m);
      if (i.a == j.a) {
        nt_connect(x, i.p1, j.p1);
        nt_connect(x, i.p2, j.p2);
      } else {
        u32 m1 = nt_alloc(x, NT_DUP, j.a, 0);
        u32 m2 = nt_alloc(x, NT_DUP, j.a, 0);
        u32 n1 = nt_alloc(x, NT_DUP, i.a, 0);
        u32 n2 = nt_alloc(x, NT_DUP, i.a, 0);
        nt_connect(x, m1 * 4, i.p1);
        nt_connect(x, m2 * 4, i.p2);
        nt_connect(x, n1 * 4, j.p1);
        nt_connect(x, n2 * 4, j.p2);
        nt_connect(x, m1 * 4 + 1, n1 * 4 + 1);
        nt_connect(x, m1 * 4 + 2, n2 * 4 + 1);
        nt_connect(x, m2 * 4 + 1, n1 * 4 + 2);
        nt_connect(x, m2 * 4 + 2, n2 * 4 + 2);
      }
      return;
    }
    case NT_DUP_LEAF: {
      nt_spend(x);
      nt_del2(x, n, m);
      u32 c1 = nt_alloc(x, j.k, j.a, j.b);
      u32 c2 = nt_alloc(x, j.k, j.a, j.b);
      nt_connect(x, c1 * 4, i.p1);
      nt_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_OPEN: {
      nt_spend(x);
      nt_delete(x, m);
      u32 v = nt_alloc(x, NT_PAIR, 0, 0);
      u32 cl = nt_const_node(x, x->t[j.a]);
      u32 cr = nt_const_node(x, x->t[j.a + 1]);
      nt_connect(x, v * 4 + 1, cl * 4);
      nt_connect(x, v * 4 + 2, cr * 4);
      nt_connect(x, v * 4, n * 4);
      return;
    }
  }
}
// </generated>

// Is fi the step of an unbounded recursion (Core.bend's is.limit)?
static inline bool nt_limit(u32 fi) {
  return fi >= 0x80000000u && fi <= 0xFFFFFFF2u;
}

// The loop: pop, skip a stale pair, fire; stop when no pair is left, a
// rule failed, or the next pair is Bend's to fire (it stays stacked).
static __attribute__((unused)) void nt_reduce(Nt* x) {
  while (x->err == 0 && x->sp != 0) {
    u32 top = x->sp - 1;
    u32 a   = x->m[top * 8 + 6];
    u32 b   = x->m[top * 8 + 7];
    u32 ka  = x->m[a * 8];
    u32 kb  = x->m[b * 8];
    if (ka == 0 || kb == 0 || x->m[a * 8 + 1] != b * 4 || x->m[b * 8 + 1] != a * 4) {
      x->sp = top;
      continue;
    }
    if (ka >= NT_KINDS || kb >= NT_KINDS) {
      return;
    }
    u32 n = a;
    u32 m = b;
    u8  r = nt_rule[ka][kb];
    if (r == NT_NONE) {
      r = nt_rule[kb][ka];
      n = b;
      m = a;
    }
    if (r == NT_NONE || r == NT_BEND) {
      return;
    }
    NtI i = nt_info(x, n);
    NtI j = nt_info(x, m);
    if (r == NT_APPLY_REF && nt_limit(j.b)) {
      return;
    }
    x->sp = top;
    nt_apply(x, r, n, i, m, j);
  }
}

// How parallel a run is (P8 N4)
// ----------------------------
//
// TELOMARE_IC_LOOP=prof runs C's loop, popping in TELOMARE_IC_ORDER's order
// (lifo, the default, as nt_reduce; bottom: the stack's bottom entry,
// swapped to the top; random: any, seeded by TELOMARE_IC_SEED), and keeps,
// for every stacked pair, its generation: the pairs a run starts with are
// generation 0, and a pair a rule makes is one past the pair the rule fired
// (a pair Bend fires counts as a rule too). The deepest generation is the
// run's critical path: no number of cores runs it in fewer rounds. At every
// run's end (the next run's start, or exit) it prints, on stderr, the
// interactions, the critical path, the guided copies and their walks, and
// the rounds a level-by-level schedule takes on P cores (each generation's
// pairs P at a time), an upper bound on a greedy schedule's. Only a
// measurement: the order changes the count (guided copying), never what a
// run shows.

static u32* np_gen;            // per stack slot
static u32  np_cap;
static u64* np_hist;           // pairs fired per generation
static u32  np_hcap;
static u32  np_depth;          // deepest generation fired this run
static u64  np_n, np_bend, np_calls, np_regions;
static u32  np_last_fuel = 0xFFFFFFFFu, np_last_sp, np_in_run;
static int  np_order = -1;     // 0 lifo, 1 bottom, 2 random
static u64  np_rng = 88172645463325252ull;
static u64  np_runs;

static void np_need(u32 n) {
  if (n > np_cap) {
    u32 c = np_cap ? np_cap : 1024;
    while (c < n) c *= 2;
    np_gen = realloc(np_gen, c * sizeof(u32));
    memset(np_gen + np_cap, 0, (c - np_cap) * sizeof(u32));
    np_cap = c;
  }
}

static void np_count(u32 g) {
  if (g >= np_hcap) {
    u32 c = np_hcap ? np_hcap : 1024;
    while (c <= g) c *= 2;
    np_hist = realloc(np_hist, c * sizeof(u64));
    memset(np_hist + np_hcap, 0, (c - np_hcap) * sizeof(u64));
    np_hcap = c;
  }
  np_hist[g] += 1;
  if (g + 1 > np_depth) np_depth = g + 1;
}

static void np_flush(void) {
  if (np_n == 0 && np_bend == 0) return;
  u64 rounds[4] = {0, 0, 0, 0};
  const u64 ps[4] = {2, 4, 8, 64};
  u64 wmax = 0, wide = 0;
  for (u32 g = 0; g < np_depth; g += 1) {
    u64 w = np_hist[g];
    if (w > wmax) wmax = w;
    if (w >= 8) wide += w;
    for (int k = 0; k < 4; k += 1) rounds[k] += (w + ps[k] - 1) / ps[k];
    np_hist[g] = 0;
  }
  u64 t1 = np_n + np_bend;
  fprintf(stderr, "ic prof run %llu: interactions %llu (bend %llu), calls %llu, critical path %u, "
          "most at once %llu, in rounds of 8 or more %.1f%%, regions %llu (%llu walk steps); "
          "speedup bound P=2 %.2f, P=4 %.2f, P=8 %.2f, P=64 %.2f, unbounded %.2f\n",
          (unsigned long long)np_runs, (unsigned long long)t1, (unsigned long long)np_bend,
          (unsigned long long)np_calls, np_depth, (unsigned long long)wmax,
          t1 ? 100.0 * wide / t1 : 0.0, (unsigned long long)np_regions, (unsigned long long)np_region_jobs,
          rounds[0] ? (double)t1 / rounds[0] : 0, rounds[1] ? (double)t1 / rounds[1] : 0,
          rounds[2] ? (double)t1 / rounds[2] : 0, rounds[3] ? (double)t1 / rounds[3] : 0,
          np_depth ? (double)t1 / np_depth : 0);
  np_n = np_bend = np_calls = np_region_jobs = np_regions = 0;
  np_depth = 0;
  np_runs += 1;
}

static u64 np_rand(void) {
  np_rng ^= np_rng << 13;
  np_rng ^= np_rng >> 7;
  np_rng ^= np_rng << 17;
  return np_rng;
}

static void np_swap(Nt* x, u32 r, u32 top) {
  u32 a = x->m[r * 8 + 6], b = x->m[r * 8 + 7], g = np_gen[r];
  x->m[r * 8 + 6] = x->m[top * 8 + 6];
  x->m[r * 8 + 7] = x->m[top * 8 + 7];
  np_gen[r] = np_gen[top];
  x->m[top * 8 + 6] = a;
  x->m[top * 8 + 7] = b;
  np_gen[top] = g;
}

static void nt_reduce_prof(Nt* x) {
  if (np_order < 0) {
    const char* o = getenv("TELOMARE_IC_ORDER");
    np_order = o == NULL ? 0 : strcmp(o, "bottom") == 0 ? 1 : strcmp(o, "random") == 0 ? 2 : 0;
    const char* s = getenv("TELOMARE_IC_SEED");
    if (s != NULL) np_rng = strtoull(s, NULL, 10) * 2654435761ull + 1;
    atexit(np_flush);
  }
  np_need(x->sp + 1);
  if (x->fuel > np_last_fuel || !np_in_run) {
    // a new run: its pairs are generation 0
    np_flush();
    for (u32 k = 0; k < x->sp; k += 1) np_gen[k] = 0;
    np_in_run = 1;
  } else if (np_last_sp > 0) {
    // Bend fired the pair C left on top (or found it stale): what it stacked
    // is one past it
    u32 bg = np_gen[np_last_sp - 1];
    for (u32 k = np_last_sp - 1; k < x->sp; k += 1) np_gen[k] = bg + 1;
    if (x->fuel < np_last_fuel) {
      np_bend += 1;
      np_count(bg);
    }
  }
  np_calls += 1;
  while (x->err == 0 && x->sp != 0) {
    u32 top = x->sp - 1;
    if (np_order == 1) np_swap(x, 0, top);
    else if (np_order == 2) np_swap(x, (u32)(np_rand() % x->sp), top);
    u32 a   = x->m[top * 8 + 6];
    u32 b   = x->m[top * 8 + 7];
    u32 ka  = x->m[a * 8];
    u32 kb  = x->m[b * 8];
    if (ka == 0 || kb == 0 || x->m[a * 8 + 1] != b * 4 || x->m[b * 8 + 1] != a * 4) {
      x->sp = top;
      continue;
    }
    if (ka >= NT_KINDS || kb >= NT_KINDS) {
      break;
    }
    u32 n = a;
    u32 m = b;
    u8  r = nt_rule[ka][kb];
    if (r == NT_NONE) {
      r = nt_rule[kb][ka];
      n = b;
      m = a;
    }
    if (r == NT_NONE || r == NT_BEND) {
      break;
    }
    NtI i = nt_info(x, n);
    NtI j = nt_info(x, m);
    if (r == NT_APPLY_REF && nt_limit(j.b)) {
      break;
    }
    u32 g = np_gen[top];
    x->sp = top;
    if (r == NT_DUP_PLANNED && nt_plan_of(x, j.p1) != 0) np_regions += 1;
    nt_apply(x, r, n, i, m, j);
    np_n += 1;
    np_count(g);
    np_need(x->sp + 1);
    for (u32 k = top; k < x->sp; k += 1) np_gen[k] = g + 1;
  }
  np_last_fuel = x->fuel;
  np_last_sp = x->sp;
}

// Many cores (P8 N4)
// ------------------
//
// With TELOMARE_IC_THREADS=N (1 to NTP_MAX), the pairs fire on N threads:
// this one and N - 1 workers, made at the first such call, that wait
// between calls (N = 1 measures what the threads' bookkeeping costs).
// Unset, nothing here runs.
//
// The net is C's, the rules are the same table's (printed again below over
// the threads' primitives). A thread keeps its own pairs, free list, run of
// fresh agents, labels and share of the fuel. Before a rule fires, the
// thread takes what the rule reads or writes of the net that is not its
// own: the pair's two agents, what their auxiliary ports are wired to, and
// for guided copying the whole region it copies and the agents at its
// frontier. An agent's owner is in its word 7 (a stack word in C's loop,
// unused here: the pairs are in the threads' bags), with the owner's epoch;
// a thread keeps what it took, so most rules find their agents its own
// already and take nothing, and lets go of everything at once by moving to
// its next epoch, between rules, when it has no pair left. When an agent is
// another's, the thread asks for it and fires the pair later; the other lets
// go of that agent between its rules (of everything, when two ask at once).
// Missing, a thread lets go of what it took for the pair, and of everything
// when the other thread comes first (a lower number): so of two threads that
// each have what the other wants, one gets on. The agents a thread makes are its own, and no other can reach
// them but through what it has. The pairs a rule makes go to the thread's
// own bag; a thread with none takes from the pairs the others give away
// when someone is hungry. When no thread has a pair, the call ends.
//
// What stays as on one thread: a pair left to Bend is set aside, and handed
// back stacked when the call ends, for Bend to fire as before. When a
// thread finds the fuel gone, every thread stops and the rest of the call
// runs on the one loop, with the fuel that is left, so a run dies of fuel as
// it does there. Growing the net stops every other thread first.
//
// What is not: the order pairs fire in. The displays do not depend on it,
// but the count does, through guided copying: a dup-closure copies what is
// materialized when it fires, and what is still being built becomes a
// frontier Dup, copied pair by pair later. So a threaded run's count can be
// a little more or less than C's (tictactoe's game: about 0.1% more), and
// can change from run to run. HANDOFF.md, P8, N4.

#include <pthread.h>

// TELOMARE_IC_REPORT, set: every call's loop, timed, on stderr (the
// threads' with what they did).
static bool nt_report(void) {
  static int r = -1;
  if (r < 0) {
    r = getenv("TELOMARE_IC_REPORT") != NULL;
  }
  return r;
}

#define NTP_MAX    64   // ids 1 to 64 fit NTP_IDB bits
#define NTP_CHUNK  4096  // fresh agents a thread takes at a time
#define NTP_LABELS 65536 // and labels
#define NTP_FUEL   4096  // and fuel
#define NTP_GIVE   16    // the fewest pairs a thread gives half of

typedef struct NtpSh NtpSh;

// A thread's epoch, the agent another thread asks it for (0: none), and
// whether two asked at once; word 7 of an agent it has is
// (epoch << NTP_IDB) | id.
#define NTP_IDB 7
#define NTP_IDM 127u
#define NTP_EPM ((1u << (32 - NTP_IDB)) - 1)

typedef struct {
  _Alignas(64) _Atomic u32 epoch;
  _Atomic u32 want;
  _Atomic u32 req;
} NtpOwn;

typedef struct {
  _Alignas(64) u32* m;   // the agents' words, as C's loop has them
  u32*   t;              // the templates (only read here)
  NtpSh* sh;
  u32    id;             // 1 + the thread's number: a lock's owner
  u32    free, ftail;    // own free list, and its last agent
  u32    bump, bend;     // own run of fresh agents [bump, bend)
  u32    lab, lend;      // own labels [lab, lend)
  u32    fuel;           // own share
  u32    err, why;
  u32*   js;             // guided copying's jobs and copies, as C's
  u32    jn, jcap;
  u32*   vs;
  u32    vn, vcap;
  u32*   map;            // instantiation's scratch (C's is in the templates)
  u32    mcap;
  u32*   bag;            // own pairs, two words each: [bh, bn) of them
  u32    bh, bn, bcap;
  u32    mine;           // what word 7 holds of an agent this thread has
  u32*   got;            // the agents taken for this pair, until it fires
  u32    gn, gcap;
  u32    blocker;        // the thread that had what it missed
  u64    rng;
  u32    backoff;
  u64    fired, misses, stale, mpair, maux, mregion, gives;
  char   pad[64];
} Ntp;

// What every thread reads at every pair shares a line; what is written often
// has a line of its own.
struct NtpSh {
  _Alignas(64) _Atomic u32 bump;  // next agent no thread has
  _Alignas(64) _Atomic u32 label;
  _Alignas(64) _Atomic u32 fuel;  // what no thread has taken
  _Alignas(64) _Atomic u32 grow;  // a thread grows the net
  _Atomic u32     stop;    // a rule failed
  _Atomic u32     dry;     // a thread found the fuel gone
  _Atomic u32     done;
  _Atomic u32     hungry;  // threads with no pair
  _Atomic u32     pool_n;
  _Alignas(64) _Atomic u32 parked; // threads waiting for a grow
  _Atomic u32     active;  // threads still in the call
  _Alignas(64) Nt* x;      // the net, and the Env it grows in
  u32             n;       // threads in this call
  pthread_mutex_t mu;      // the pool, idle, Bend's pairs
  u32*            pool;    // pairs given away, two words each
  u32             pn, pcap;
  u32             idle;
  u32*            bp;      // pairs left to Bend
  u32             bpn, bpcap;
  Ntp             ts[NTP_MAX];
  NtpOwn          own[NTP_MAX + 1];   // by id
};

static NtpSh ntp_sh = {.mu = PTHREAD_MUTEX_INITIALIZER};

static inline void ntp_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

static __attribute__((noinline)) void ntp_more(u32** a, u32* cap, u32 need) {
  u32 c = *cap ? *cap : 256;
  while (c < need) {
    c *= 2;
  }
  *a   = realloc(*a, (u64)c * sizeof(u32));
  *cap = c;
}

static inline void ntp_room(u32** a, u32* cap, u32 need) {
  if (need > *cap) {
    ntp_more(a, cap, need);
  }
}

// Growing: every other thread still in the call parks first, wherever it
// is (between rules, or in a rule wanting room too); the net is grown as
// C's grows, and every thread's view of it moves.
static void ntp_park(Ntp* x) {
  NtpSh* sh = x->sh;
  atomic_fetch_add(&sh->parked, 1);
  while (atomic_load_explicit(&sh->grow, memory_order_acquire)) {
    ntp_pause();
  }
  atomic_fetch_sub(&sh->parked, 1);
}

static __attribute__((noinline)) void ntp_grow(Ntp* x) {
  NtpSh* sh = x->sh;
  for (;;) {
    if (atomic_load(&sh->grow)) {
      // another thread grows it: wait, then look again
      ntp_park(x);
      return;
    }
    // a grow before this one is over when its threads have all left it
    if (atomic_load(&sh->parked) == 0) {
      u32 no = 0;
      if (atomic_compare_exchange_strong(&sh->grow, &no, 1)) {
        break;
      }
    }
    ntp_pause();
  }
  while (atomic_load(&sh->parked) + 1 != atomic_load(&sh->active)) {
    ntp_pause();
  }
  nt_grow(sh->x);
  for (u32 k = 0; k < sh->n; k += 1) {
    sh->ts[k].m = sh->x->m;
  }
  atomic_store_explicit(&sh->grow, 0, memory_order_release);
}

// A run of fresh agents, growing the net when there are none left.
static __attribute__((noinline)) void ntp_claim(Ntp* x) {
  NtpSh* sh = x->sh;
  for (;;) {
    u32 b = atomic_load(&sh->bump);
    if ((u64)b + NTP_CHUNK <= sh->x->cap) {
      if (atomic_compare_exchange_weak(&sh->bump, &b, b + NTP_CHUNK)) {
        x->bump = b;
        x->bend = b + NTP_CHUNK;
        return;
      }
    } else {
      ntp_grow(x);
    }
  }
}

// An agent this thread makes is its own: no other can reach it yet.
static inline u32 ntp_alloc(Ntp* x, u32 k, u32 a, u32 b) {
  u32 id;
  if (x->free != 0) {
    id      = x->free;
    x->free = x->m[id * 8 + 1];
    if (x->free == 0) {
      x->ftail = 0;
    }
  } else {
    if (x->bump == x->bend) {
      ntp_claim(x);
    }
    id = x->bump;
    x->bump += 1;
  }
  x->m[id * 8]     = k;
  x->m[id * 8 + 4] = a;
  x->m[id * 8 + 5] = b;
  x->m[id * 8 + 7] = x->mine;
  return id;
}

// The agent stays this thread's; this thread alone reuses it.
static inline void ntp_delete(Ntp* x, u32 n) {
  x->m[n * 8 + 1] = x->free;
  x->m[n * 8]     = 0;
  if (x->free == 0) {
    x->ftail = n;
  }
  x->free = n;
}

static inline void ntp_del2(Ntp* x, u32 n, u32 m) {
  ntp_delete(x, n);
  ntp_delete(x, m);
}

static __attribute__((noinline)) void ntp_compact(Ntp* x) {
  memmove(x->bag, x->bag + 2 * x->bh, (u64)(x->bn - x->bh) * 2 * sizeof(u32));
  x->bn -= x->bh;
  x->bh = 0;
}

static inline void ntp_push(Ntp* x, u32 a, u32 b) {
  if (2 * (x->bn + 1) > x->bcap && x->bh > 0) {
    ntp_compact(x);
  }
  ntp_room(&x->bag, &x->bcap, 2 * (x->bn + 1));
  x->bag[2 * x->bn]     = a;
  x->bag[2 * x->bn + 1] = b;
  x->bn += 1;
}

static inline void ntp_connect(Ntp* x, u32 p, u32 q) {
  x->m[NT_IDX(p)] = q;
  x->m[NT_IDX(q)] = p;
  if ((p & 3) == 0 && (q & 3) == 0) {
    u32 a = p >> 2;
    u32 b = q >> 2;
    if (x->m[a * 8] > 2 && x->m[b * 8] > 2) {
      ntp_push(x, a, b);
    }
  }
}

// Every rule spends once, and the loop made sure there is fuel for it.
static inline void ntp_spend(Ntp* x) {
  x->fuel -= 1;
}

static inline void ntp_fail(Ntp* x, u32 why) {
  x->err = 2;
  x->why = why;
  atomic_store(&x->sh->stop, 1);
}

// l labels in a row, from the thread's own range.
static inline u32 ntp_labels(Ntp* x, u32 l) {
  if (x->lend - x->lab < l) {
    u32 c   = l > NTP_LABELS ? l : NTP_LABELS;
    x->lab  = atomic_fetch_add(&x->sh->label, c);
    x->lend = x->lab + c;
  }
  u32 base = x->lab;
  x->lab += l;
  return base;
}

static inline u32 ntp_fresh(Ntp* x) {
  return ntp_labels(x, 1);
}

static inline u32 ntp_tr(Ntp* x, u32 p, u32 e, u32 env, u32 res) {
  if ((p >> 2) == e) {
    return (p & 3) == 0 ? env : res;
  }
  return x->map[p >> 2] * 4 + (p & 3);
}

static void ntp_instantiate(Ntp* x, u32 tid, u32 env, u32 res) {
  u32* t   = x->t;
  u32 off  = t[2 + tid];
  u32 k    = t[off];
  u32 e    = t[off + 1];
  u32 l    = t[off + 2];
  u32 w    = t[off + 3];
  u32 base = ntp_labels(x, l);
  ntp_room(&x->map, &x->mcap, k);
  for (u32 i = 0; i < k; i += 1) {
    if (i != e) {
      u32 at = off + 4 + 3 * i;
      u32 kk = t[at];
      x->map[i] = ntp_alloc(x, kk, kk == NT_DUP ? t[at + 1] + base : t[at + 1], t[at + 2]);
    }
  }
  u32 at = off + 4 + 3 * k;
  for (u32 j = 0; j < w; j += 1, at += 2) {
    u32 p = ntp_tr(x, t[at], e, env, res);
    u32 q = ntp_tr(x, t[at + 1], e, env, res);
    ntp_connect(x, p, q);
  }
}

static inline void ntp_job(Ntp* x, u32 s, u32 p) {
  ntp_room(&x->js, &x->jcap, x->jn + 2);
  x->js[x->jn]     = s;
  x->js[x->jn + 1] = p;
  x->jn += 2;
}

static inline void ntp_val(Ntp* x, u32 v) {
  ntp_room(&x->vs, &x->vcap, x->vn + 1);
  x->vs[x->vn] = v;
  x->vn += 1;
}

// C's nt_region, on the thread's own stacks, over agents it has taken.
static void ntp_region(Ntp* x, u32 l) {
  while (x->jn > 0) {
    x->jn -= 2;
    u32 s = x->js[x->jn];
    u32 p = x->js[x->jn + 1];
    if (s == NT_JOB_PAIR) {
      if (x->vn < 4) {
        ntp_fail(x, NT_WHY_PAIR);
        x->jn = 0;
        return;
      }
      u32 b1 = x->vs[x->vn - 1];
      u32 b2 = x->vs[x->vn - 2];
      u32 a1 = x->vs[x->vn - 3];
      u32 a2 = x->vs[x->vn - 4];
      x->vn -= 4;
      u32 p1 = ntp_alloc(x, NT_PAIR, 0, 0);
      u32 p2 = ntp_alloc(x, NT_PAIR, 0, 0);
      ntp_connect(x, p1 * 4 + 1, a1);
      ntp_connect(x, p1 * 4 + 2, b1);
      ntp_connect(x, p2 * 4 + 1, a2);
      ntp_connect(x, p2 * 4 + 2, b2);
      ntp_val(x, p2 * 4);
      ntp_val(x, p1 * 4);
      continue;
    }
    u32 tag = x->t[s];
    u32 n   = p >> 2;
    u32 k   = NT_K(x, n);
    bool material = (p & 3) == 0;
    if (material && (k == NT_CONST || (tag == 1 && k == NT_ZERO) || (tag == 2 && k == NT_REF))) {
      u32 a = NT_A(x, n);
      u32 b = NT_B(x, n);
      ntp_delete(x, n);
      u32 c1 = ntp_alloc(x, k, a, b);
      u32 c2 = ntp_alloc(x, k, a, b);
      ntp_val(x, c2 * 4);
      ntp_val(x, c1 * 4);
    } else if (material && k == NT_PAIR && (tag == 1 || tag == 4)) {
      u32 s1 = tag == 1 ? s : s + 2;
      u32 s2 = tag == 1 ? s : x->t[s + 1];
      u32 q1 = NT_P1(x, n);
      u32 q2 = NT_P2(x, n);
      ntp_delete(x, n);
      ntp_job(x, NT_JOB_PAIR, 0);
      ntp_job(x, s2, q2);
      ntp_job(x, s1, q1);
    } else {
      u32 d = ntp_alloc(x, NT_DUP, l, 0);
      ntp_connect(x, d * 4, p);
      ntp_val(x, d * 4 + 2);
      ntp_val(x, d * 4 + 1);
    }
  }
}

static void ntp_dup_closure(Ntp* x, u32 s, u32 n, NtI i, u32 m) {
  ntp_spend(x);
  ntp_delete(x, n);
  x->jn = 0;
  x->vn = 0;
  ntp_job(x, s, m * 4);
  ntp_region(x, i.a);
  if (x->vn < 2) {
    ntp_fail(x, NT_WHY_COPIES);
    return;
  }
  u32 c1 = x->vs[x->vn - 1];
  u32 c2 = x->vs[x->vn - 2];
  ntp_connect(x, c1, i.p1);
  ntp_connect(x, c2, i.p2);
}

static inline u32 ntp_const_node(Ntp* x, u32 w) {
  return w == 0 ? ntp_alloc(x, NT_ZERO, 0, 0) : ntp_alloc(x, NT_CONST, w, 0);
}

static inline u32 ntp_plan_of(Ntp* x, u32 p) {
  u32 h = p >> 2;
  if ((p & 3) == 0 && NT_K(x, h) == NT_REF) {
    return x->t[2 + x->t[0] + NT_A(x, h)];
  }
  return 0;
}

static inline NtI ntp_info(Ntp* x, u32 n) {
  NtI i = {NT_K(x, n), NT_A(x, n), NT_B(x, n), NT_P1(x, n), NT_P2(x, n)};
  return i;
}

// <generated rules-par>
static const u8 ntp_aux[NT_KINDS] = {[NT_ROOT] = 0, [NT_EXT] = 1, [NT_ERA] = 0, [NT_ZERO] = 0, [NT_GATE] = 0, [NT_CONST] = 0, [NT_REF] = 0, [NT_PAIR] = 2, [NT_ABORTED] = 1, [NT_DUP] = 2, [NT_SPLIT] = 2, [NT_SETENV] = 1, [NT_APPLY] = 2, [NT_SCRUT] = 1, [NT_LEFT] = 1, [NT_RIGHT] = 1, [NT_STUCK] = 0, };

static void ntp_dup_pair(Ntp* x, u32 n, NtI i, u32 m, NtI j) {
  ntp_spend(x);
  ntp_del2(x, n, m);
  u32 p1 = ntp_alloc(x, NT_PAIR, 0, 0);
  u32 p2 = ntp_alloc(x, NT_PAIR, 0, 0);
  u32 dl = ntp_alloc(x, NT_DUP, i.a, 0);
  u32 dr = ntp_alloc(x, NT_DUP, i.a, 0);
  ntp_connect(x, dl * 4, j.p1);
  ntp_connect(x, dr * 4, j.p2);
  ntp_connect(x, p1 * 4 + 1, dl * 4 + 1);
  ntp_connect(x, p1 * 4 + 2, dr * 4 + 1);
  ntp_connect(x, p2 * 4 + 1, dl * 4 + 2);
  ntp_connect(x, p2 * 4 + 2, dr * 4 + 2);
  ntp_connect(x, p1 * 4, i.p1);
  ntp_connect(x, p2 * 4, i.p2);
}

// Inlined into its one caller: passed on the stack, the two infos cost a
// store-forwarding stall each (P8 N2: 15% of a run).
static inline __attribute__((always_inline)) void ntp_apply(Ntp* x, u8 r, u32 n, NtI i, u32 m, NtI j) {
  switch (r) {
    case NT_SETENV_PAIR: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 ap = ntp_alloc(x, NT_APPLY, 0, 0);
      ntp_connect(x, ap * 4, j.p1);
      ntp_connect(x, ap * 4 + 1, j.p2);
      ntp_connect(x, ap * 4 + 2, i.p1);
      return;
    }
    case NT_PASS: {
      ntp_spend(x);
      ntp_delete(x, n);
      ntp_connect(x, m * 4, i.p1);
      return;
    }
    case NT_APPLY_REF: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      ntp_instantiate(x, j.a, i.p1, i.p2);
      return;
    }
    case NT_AWAIT_GATE: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 sc = ntp_alloc(x, NT_SCRUT, 0, 0);
      ntp_connect(x, sc * 4, i.p1);
      ntp_connect(x, sc * 4 + 1, i.p2);
      return;
    }
    case NT_PASS_APP: {
      ntp_spend(x);
      ntp_delete(x, n);
      u32 e = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, e * 4, i.p1);
      ntp_connect(x, m * 4, i.p2);
      return;
    }
    case NT_SELECT_GATE: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 sel = ntp_alloc(x, NT_REF, 0, 4294967294u);
      ntp_connect(x, sel * 4, i.p1);
      return;
    }
    case NT_SCRUT_PAIR: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 el = ntp_alloc(x, NT_ERA, 0, 0);
      u32 er = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, el * 4, j.p1);
      ntp_connect(x, er * 4, j.p2);
      u32 sel = ntp_alloc(x, NT_REF, 1, 4294967293u);
      ntp_connect(x, sel * 4, i.p1);
      return;
    }
    case NT_PROJECT_LEFT: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 e = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, e * 4, j.p2);
      ntp_connect(x, j.p1, i.p1);
      return;
    }
    case NT_PROJECT_RIGHT: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 e = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, e * 4, j.p1);
      ntp_connect(x, j.p2, i.p1);
      return;
    }
    case NT_SPLIT_PAIR: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      ntp_connect(x, j.p1, i.p1);
      ntp_connect(x, j.p2, i.p2);
      return;
    }
    case NT_SPLIT_ZERO: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 c1 = ntp_alloc(x, NT_ZERO, 0, 0);
      u32 c2 = ntp_alloc(x, NT_ZERO, 0, 0);
      ntp_connect(x, c1 * 4, i.p1);
      ntp_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_SPLIT_ABORTED: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 l = ntp_fresh(x);
      u32 dm = ntp_alloc(x, NT_DUP, l, 0);
      ntp_connect(x, dm * 4, j.p1);
      u32 a1 = ntp_alloc(x, NT_ABORTED, j.a, 0);
      u32 a2 = ntp_alloc(x, NT_ABORTED, j.a, 0);
      ntp_connect(x, a1 * 4 + 1, dm * 4 + 1);
      ntp_connect(x, a1 * 4, i.p1);
      ntp_connect(x, a2 * 4 + 1, dm * 4 + 2);
      ntp_connect(x, a2 * 4, i.p2);
      return;
    }
    case NT_SPLIT_STUCK: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 c1 = ntp_alloc(x, NT_STUCK, j.a, 0);
      u32 c2 = ntp_alloc(x, NT_STUCK, j.a, 0);
      ntp_connect(x, c1 * 4, i.p1);
      ntp_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_ERA_PAIR: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 el = ntp_alloc(x, NT_ERA, 0, 0);
      u32 er = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, el * 4, j.p1);
      ntp_connect(x, er * 4, j.p2);
      return;
    }
    case NT_ERA_ABORTED: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 e = ntp_alloc(x, NT_ERA, 0, 0);
      ntp_connect(x, e * 4, j.p1);
      return;
    }
    case NT_ERA_LEAF: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      return;
    }
    case NT_DUP_PLANNED: {
      u32 s = ntp_plan_of(x, j.p1);
      if (s == 0) {
        ntp_dup_pair(x, n, i, m, j);
      } else {
        ntp_dup_closure(x, s, n, i, m);
      }
      return;
    }
    case NT_DUP_ABORTED: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 a1 = ntp_alloc(x, NT_ABORTED, j.a, 0);
      u32 a2 = ntp_alloc(x, NT_ABORTED, j.a, 0);
      u32 dm = ntp_alloc(x, NT_DUP, i.a, 0);
      ntp_alloc(x, NT_ZERO, 0, 0);
      ntp_connect(x, dm * 4, j.p1);
      ntp_connect(x, a1 * 4 + 1, dm * 4 + 1);
      ntp_connect(x, a2 * 4 + 1, dm * 4 + 2);
      ntp_connect(x, a1 * 4, i.p1);
      ntp_connect(x, a2 * 4, i.p2);
      return;
    }
    case NT_DUP_DUP: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      if (i.a == j.a) {
        ntp_connect(x, i.p1, j.p1);
        ntp_connect(x, i.p2, j.p2);
      } else {
        u32 m1 = ntp_alloc(x, NT_DUP, j.a, 0);
        u32 m2 = ntp_alloc(x, NT_DUP, j.a, 0);
        u32 n1 = ntp_alloc(x, NT_DUP, i.a, 0);
        u32 n2 = ntp_alloc(x, NT_DUP, i.a, 0);
        ntp_connect(x, m1 * 4, i.p1);
        ntp_connect(x, m2 * 4, i.p2);
        ntp_connect(x, n1 * 4, j.p1);
        ntp_connect(x, n2 * 4, j.p2);
        ntp_connect(x, m1 * 4 + 1, n1 * 4 + 1);
        ntp_connect(x, m1 * 4 + 2, n2 * 4 + 1);
        ntp_connect(x, m2 * 4 + 1, n1 * 4 + 2);
        ntp_connect(x, m2 * 4 + 2, n2 * 4 + 2);
      }
      return;
    }
    case NT_DUP_LEAF: {
      ntp_spend(x);
      ntp_del2(x, n, m);
      u32 c1 = ntp_alloc(x, j.k, j.a, j.b);
      u32 c2 = ntp_alloc(x, j.k, j.a, j.b);
      ntp_connect(x, c1 * 4, i.p1);
      ntp_connect(x, c2 * 4, i.p2);
      return;
    }
    case NT_OPEN: {
      ntp_spend(x);
      ntp_delete(x, m);
      u32 v = ntp_alloc(x, NT_PAIR, 0, 0);
      u32 cl = ntp_const_node(x, x->t[j.a]);
      u32 cr = ntp_const_node(x, x->t[j.a + 1]);
      ntp_connect(x, v * 4 + 1, cl * 4);
      ntp_connect(x, v * 4 + 2, cr * 4);
      ntp_connect(x, v * 4, n * 4);
      return;
    }
  }
}
// </generated>

// Owning
// ------

// Everything this thread has, let go of at once (between rules only): what
// it wrote is seen by whoever sees the new epoch.
static void ntp_let_go(Ntp* x) {
  NtpOwn* o = &x->sh->own[x->id];
  u32 e = (atomic_load_explicit(&o->epoch, memory_order_relaxed) + 1) & NTP_EPM;
  e = e == 0 ? 1 : e;
  atomic_store_explicit(&o->epoch, e, memory_order_release);
  x->mine = (e << NTP_IDB) | x->id;
}

// Agent a, taken: free (0, or its owner's epoch is past), or this thread's
// already. Another's now: ask for it.
static __attribute__((noinline)) bool ntp_take_slow(Ntp* x, u32 a) {
  u32* p = &x->m[a * 8 + 7];
  u32 w  = __atomic_load_n(p, __ATOMIC_ACQUIRE);
  for (;;) {
    if (w == x->mine) {
      return true;
    }
    if (w != 0) {
      u32 o = w & NTP_IDM;
      if (o != x->id && (w >> NTP_IDB) == atomic_load_explicit(&x->sh->own[o].epoch, memory_order_acquire)) {
        if (atomic_exchange_explicit(&x->sh->own[o].want, a, memory_order_relaxed) != 0) {
          atomic_store_explicit(&x->sh->own[o].req, 1, memory_order_relaxed);
        }
        x->blocker = o;
        return false;
      }
    }
    if (__atomic_compare_exchange_n(p, &w, x->mine, false, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE)) {
      ntp_room(&x->got, &x->gcap, x->gn + 1);
      x->got[x->gn] = a;
      x->gn += 1;
      return true;
    }
  }
}

static inline bool ntp_take(Ntp* x, u32 a) {
  return x->m[a * 8 + 7] == x->mine || ntp_take_slow(x, a);
}

// The agents agent n's auxiliary ports are wired to by theirs. One whose
// principal port faces n is in no pair and in no other region, and only
// n's rule ever writes that port's word: it needs not be taken.
static inline bool ntp_take_aux(Ntp* x, u32 n) {
  u32 k = NT_K(x, n);
  for (u32 s = 1; s <= ntp_aux[k]; s += 1) {
    u32 q = x->m[n * 8 + 1 + s];
    if ((q & 3) != 0 && !ntp_take(x, q >> 2)) {
      return false;
    }
  }
  return true;
}

// The region guided copying would copy from m * 4 by shape s, and the
// agents at its frontier by an auxiliary port: the walk of ntp_region,
// reading only. (An agent at the frontier by its principal port is as a
// neighbor above; a material agent's kind is stable, as nothing but this
// rule can reach it by that port.)
static bool ntp_take_region(Ntp* x, u32 s, u32 m) {
  x->jn = 0;
  ntp_job(x, s, m * 4);
  while (x->jn > 0) {
    x->jn -= 2;
    u32 js = x->js[x->jn];
    u32 p  = x->js[x->jn + 1];
    u32 n  = p >> 2;
    u32 tag = x->t[js];
    bool material = (p & 3) == 0;
    u32 k   = material ? NT_K(x, n) : 0;
    bool pair = material && k == NT_PAIR && (tag == 1 || tag == 4);
    bool copied = pair || (material && (k == NT_CONST || (tag == 1 && k == NT_ZERO) || (tag == 2 && k == NT_REF)));
    if ((copied || !material) && !ntp_take(x, n)) {
      x->jn = 0;
      return false;
    }
    if (pair) {
      u32 s1 = tag == 1 ? js : js + 2;
      u32 s2 = tag == 1 ? js : x->t[js + 1];
      ntp_job(x, s2, NT_P2(x, n));
      ntp_job(x, s1, NT_P1(x, n));
    }
  }
  return true;
}

// The loop
// --------

static void ntp_bend(Ntp* x, u32 a, u32 b) {
  NtpSh* sh = x->sh;
  pthread_mutex_lock(&sh->mu);
  ntp_room(&sh->bp, &sh->bpcap, 2 * (sh->bpn + 1));
  sh->bp[2 * sh->bpn]     = a;
  sh->bp[2 * sh->bpn + 1] = b;
  sh->bpn += 1;
  pthread_mutex_unlock(&sh->mu);
}

// A pair with an agent another thread has: under the others, and tried
// again later.
static void ntp_miss(Ntp* x, u32 a, u32 b) {
  x->misses += 1;
  if (x->blocker < x->id) {
    ntp_let_go(x);
  } else {
    for (u32 k = 0; k < x->gn; k += 1) {
      __atomic_store_n(&x->m[x->got[k] * 8 + 7], 0, __ATOMIC_RELEASE);
    }
  }
  x->gn = 0;
  ntp_push(x, a, b);
  if (x->bn - x->bh > 1) {
    u32 k = 2 * (x->bn - 1);
    u32 o = 2 * x->bh;
    x->bag[k]     = x->bag[o];
    x->bag[k + 1] = x->bag[o + 1];
    x->bag[o]     = a;
    x->bag[o + 1] = b;
  } else {
    x->backoff = x->backoff < 1024 ? 2 * x->backoff + 1 : x->backoff;
    x->rng ^= x->rng << 13;
    x->rng ^= x->rng >> 7;
    x->rng ^= x->rng << 17;
    for (u32 k = (u32)(x->rng % (x->backoff + 1)); k > 0; k -= 1) {
      ntp_pause();
    }
  }
}

static bool ntp_refuel(Ntp* x) {
  NtpSh* sh = x->sh;
  u32 f = atomic_load(&sh->fuel);
  while (f != 0) {
    u32 take = f < NTP_FUEL ? f : NTP_FUEL;
    if (atomic_compare_exchange_weak(&sh->fuel, &f, f - take)) {
      x->fuel += take;
      return true;
    }
  }
  return false;
}

static void ntp_fire(Ntp* x, u32 a, u32 b) {
  NtpSh* sh = x->sh;
  x->gn = 0;
  if (x->fuel == 0 && !ntp_refuel(x)) {
    ntp_push(x, a, b);
    atomic_store(&sh->dry, 1);
    return;
  }
  if (!ntp_take(x, a) || !ntp_take(x, b)) {
    x->mpair += 1;
    ntp_miss(x, a, b);
    return;
  }
  u32 ka = x->m[a * 8];
  u32 kb = x->m[b * 8];
  if (ka == 0 || kb == 0 || x->m[a * 8 + 1] != b * 4 || x->m[b * 8 + 1] != a * 4) {
    x->stale += 1;
    return;
  }
  if (ka >= NT_KINDS || kb >= NT_KINDS) {
    ntp_bend(x, a, b);
    return;
  }
  u32 n = a;
  u32 m = b;
  u8  r = nt_rule[ka][kb];
  if (r == NT_NONE) {
    r = nt_rule[kb][ka];
    n = b;
    m = a;
  }
  if (r == NT_NONE || r == NT_BEND) {
    ntp_bend(x, a, b);
    return;
  }
  if (!ntp_take_aux(x, n) || !ntp_take_aux(x, m)) {
    x->maux += 1;
    ntp_miss(x, a, b);
    return;
  }
  NtI i = ntp_info(x, n);
  NtI j = ntp_info(x, m);
  if (r == NT_APPLY_REF && nt_limit(j.b)) {
    ntp_bend(x, a, b);
    return;
  }
  if (r == NT_DUP_PLANNED) {
    u32 s = ntp_plan_of(x, j.p1);
    if (s != 0 && !ntp_take_region(x, s, m)) {
      x->mregion += 1;
      ntp_miss(x, a, b);
      return;
    }
  }
  ntp_apply(x, r, n, i, m, j);
  x->fired += 1;
  x->backoff = 0;
}

// Pairs from the pool, for a thread with none; false when the call is
// over (no pair anywhere, or a thread stopped).
static bool ntp_find(Ntp* x) {
  NtpSh* sh = x->sh;
  ntp_let_go(x);
  pthread_mutex_lock(&sh->mu);
  sh->idle += 1;
  atomic_fetch_add(&sh->hungry, 1);
  for (;;) {
    if (sh->pn > 0) {
      u32 take = (sh->pn + sh->idle - 1) / sh->idle;
      x->bh = 0;
      x->bn = 0;
      ntp_room(&x->bag, &x->bcap, 2 * take);
      sh->pn -= take;
      memcpy(x->bag, sh->pool + 2 * sh->pn, (u64)take * 2 * sizeof(u32));
      x->bn = take;
      atomic_store(&sh->pool_n, sh->pn);
      sh->idle -= 1;
      atomic_fetch_sub(&sh->hungry, 1);
      pthread_mutex_unlock(&sh->mu);
      return true;
    }
    if (sh->idle == sh->n) {
      atomic_store(&sh->done, 1);
    }
    if (atomic_load(&sh->done) || atomic_load(&sh->stop) || atomic_load(&sh->dry)) {
      atomic_fetch_sub(&sh->hungry, 1);
      pthread_mutex_unlock(&sh->mu);
      return false;
    }
    pthread_mutex_unlock(&sh->mu);
    while (atomic_load_explicit(&sh->pool_n, memory_order_relaxed) == 0
           && !atomic_load_explicit(&sh->done, memory_order_relaxed)
           && !atomic_load_explicit(&sh->stop, memory_order_relaxed)
           && !atomic_load_explicit(&sh->dry, memory_order_relaxed)) {
      if (atomic_load_explicit(&sh->grow, memory_order_relaxed)) {
        ntp_park(x);
      }
      ntp_pause();
    }
    pthread_mutex_lock(&sh->mu);
  }
}

// Half its pairs, the oldest, for the hungry.
static void ntp_give(Ntp* x) {
  NtpSh* sh = x->sh;
  x->gives += 1;
  u32 h = (x->bn - x->bh) / 2;
  // the pairs' agents, let go of for whoever takes them
  for (u32 k = 2 * x->bh; k < 2 * (x->bh + h); k += 1) {
    u32 a = x->bag[k];
    if (x->m[a * 8 + 7] == x->mine) {
      __atomic_store_n(&x->m[a * 8 + 7], 0, __ATOMIC_RELEASE);
    }
  }
  pthread_mutex_lock(&sh->mu);
  ntp_room(&sh->pool, &sh->pcap, 2 * (sh->pn + h));
  memcpy(sh->pool + 2 * sh->pn, x->bag + 2 * x->bh, (u64)h * 2 * sizeof(u32));
  sh->pn += h;
  atomic_store(&sh->pool_n, sh->pn);
  pthread_mutex_unlock(&sh->mu);
  x->bh += h;
}

static void ntp_work(Ntp* x) {
  NtpSh* sh = x->sh;
  NtpOwn* own = &sh->own[x->id];
  // what the others may want of this thread is looked at every 8 pairs
  for (u32 tick = 0;; tick += 1) {
    if ((tick & 7) == 0 || x->bn == x->bh) {
      if (atomic_load_explicit(&sh->grow, memory_order_relaxed)) {
        ntp_park(x);
      }
      if (atomic_load_explicit(&own->want, memory_order_relaxed) != 0) {
        // what was written of it is seen by whoever takes it
        u32 a = atomic_exchange_explicit(&own->want, 0, memory_order_relaxed);
        if (a != 0 && x->m[a * 8 + 7] == x->mine) {
          __atomic_store_n(&x->m[a * 8 + 7], 0, __ATOMIC_RELEASE);
        }
      }
      if (atomic_load_explicit(&own->req, memory_order_relaxed)) {
        atomic_store_explicit(&own->req, 0, memory_order_relaxed);
        ntp_let_go(x);
      }
      if (atomic_load_explicit(&sh->stop, memory_order_relaxed) || atomic_load_explicit(&sh->dry, memory_order_relaxed)) {
        break;
      }
      if (x->bn == x->bh) {
        if (!ntp_find(x)) {
          break;
        }
        continue;
      }
      if (x->bn - x->bh >= NTP_GIVE && atomic_load_explicit(&sh->hungry, memory_order_relaxed) != 0
          && atomic_load_explicit(&sh->pool_n, memory_order_relaxed) == 0) {
        ntp_give(x);
      }
    }
    x->bn -= 1;
    ntp_fire(x, x->bag[2 * x->bn], x->bag[2 * x->bn + 1]);
  }
  // done with the net: a grow from now on does not wait for this thread
  atomic_fetch_sub(&sh->active, 1);
}

// The workers, made once, waiting between calls.
static pthread_mutex_t ntp_mu   = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  ntp_go   = PTHREAD_COND_INITIALIZER;
static u32             ntp_gen;      // calls started
static u32             ntp_made;     // workers made
static u32             ntp_want;     // workers this call

static void* ntp_worker(void* arg) {
  u32 w    = (u32)(uintptr_t)arg;
  u32 seen = 0;
  for (;;) {
    pthread_mutex_lock(&ntp_mu);
    while (ntp_gen == seen || w >= ntp_want) {
      if (ntp_gen != seen) {
        seen = ntp_gen;   // a call without this worker
      }
      pthread_cond_wait(&ntp_go, &ntp_mu);
    }
    seen = ntp_gen;
    pthread_mutex_unlock(&ntp_mu);
    ntp_work(&ntp_sh.ts[w]);
  }
  return NULL;
}

// How many threads TELOMARE_IC_THREADS asks for (0, unset: none of this).
static u32 ntp_threads(void) {
  static int n = -1;
  if (n < 0) {
    const char* v = getenv("TELOMARE_IC_THREADS");
    n = v == NULL ? 0 : atoi(v);
    n = n < 0 ? 0 : n > NTP_MAX ? NTP_MAX : n;
  }
  return (u32)n;
}

// One call on n threads: the stack's pairs go to this thread's bag, word 7
// of every agent is cleared to be its lock, and when the threads are done
// their state goes back into x: the free lists and the runs of fresh agents
// left as one free list, the labels and the fuel no thread used, and the
// pairs left (Bend's on top) stacked.
static void ntp_reduce(Nt* x, u32 n) {
  NtpSh* sh = &ntp_sh;
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  sh->x = x;
  sh->n = n;
  atomic_store(&sh->bump, x->bump);
  atomic_store(&sh->label, x->label);
  atomic_store(&sh->fuel, x->fuel);
  atomic_store(&sh->stop, 0);
  atomic_store(&sh->dry, 0);
  atomic_store(&sh->grow, 0);
  atomic_store(&sh->parked, 0);
  atomic_store(&sh->hungry, 0);
  atomic_store(&sh->done, 0);
  atomic_store(&sh->pool_n, 0);
  atomic_store(&sh->active, n);
  sh->pn   = 0;
  sh->idle = 0;
  sh->bpn  = 0;
  for (u32 k = 0; k < n; k += 1) {
    Ntp* t = &sh->ts[k];
    t->m = x->m; t->t = x->t; t->sh = sh; t->id = k + 1;
    t->free = 0; t->ftail = 0; t->bump = t->bend = 0; t->lab = t->lend = 0;
    t->fuel = 0; t->err = 0; t->why = 0; t->jn = 0; t->vn = 0; t->bh = 0; t->bn = 0;
    atomic_store(&sh->own[k + 1].epoch, 1);
    atomic_store(&sh->own[k + 1].req, 0);
    atomic_store(&sh->own[k + 1].want, 0);
    t->mine = (1u << NTP_IDB) | (k + 1);
    t->gn = 0;
    t->blocker = 0;
    t->rng = 0x9E3779B97F4A7C15ull * (k + 1);
    t->backoff = 0; t->fired = 0; t->misses = 0; t->stale = 0;
    t->mpair = 0; t->maux = 0; t->mregion = 0; t->gives = 0;
  }
  Ntp* me   = &sh->ts[0];
  me->free  = x->free;   // its last agent unknown: this list goes last
  me->ftail = 0;
  ntp_room(&me->bag, &me->bcap, 2 * (x->sp + 1));
  for (u32 k = 0; k < x->sp; k += 1) {
    me->bag[2 * k]     = x->m[k * 8 + 6];
    me->bag[2 * k + 1] = x->m[k * 8 + 7];
  }
  me->bn = x->sp;
  for (u32 a = 0; a < x->cap; a += 1) {
    x->m[a * 8 + 7] = 0;
  }
  pthread_mutex_lock(&ntp_mu);
  while (ntp_made < n - 1) {
    pthread_t th;
    if (pthread_create(&th, NULL, ntp_worker, (void*)(uintptr_t)(ntp_made + 1)) != 0) {
      break;
    }
    pthread_detach(th);
    ntp_made += 1;
  }
  if (ntp_made < n - 1) {
    // fewer workers than asked: the others never come
    sh->n = n = ntp_made + 1;
    atomic_store(&sh->active, n);
  }
  ntp_want = n;
  ntp_gen += 1;
  pthread_cond_broadcast(&ntp_go);
  pthread_mutex_unlock(&ntp_mu);
  ntp_work(me);
  while (atomic_load(&sh->active) != 0) {
    ntp_pause();
  }
  // back to one net
  x->m = me->m;
  u32 acc = me->free;
  u32 fuel = atomic_load(&sh->fuel);
  u32 sp = 0;
  for (u32 k = 0; k < n; k += 1) {
    Ntp* t = &sh->ts[k];
    if (k != 0 && t->free != 0) {
      x->m[t->ftail * 8 + 1] = acc;
      acc = t->free;
    }
    for (u32 a = t->bump; a < t->bend; a += 1) {
      x->m[a * 8]     = 0;
      x->m[a * 8 + 1] = acc;
      acc = a;
    }
    fuel += t->fuel;
    if (t->err != 0 && x->err == 0) {
      x->err = t->err;
      x->why = t->why;
    }
  }
  x->free  = acc;
  x->bump  = atomic_load(&sh->bump);
  x->label = atomic_load(&sh->label);
  x->fuel  = fuel;
  for (u32 k = 0; k < n; k += 1) {
    Ntp* t = &sh->ts[k];
    for (u32 q = t->bh; q < t->bn; q += 1) {
      x->m[sp * 8 + 6] = t->bag[2 * q];
      x->m[sp * 8 + 7] = t->bag[2 * q + 1];
      sp += 1;
    }
  }
  for (u32 q = 0; q < sh->pn; q += 1) {
    x->m[sp * 8 + 6] = sh->pool[2 * q];
    x->m[sp * 8 + 7] = sh->pool[2 * q + 1];
    sp += 1;
  }
  for (u32 q = 0; q < sh->bpn; q += 1) {
    x->m[sp * 8 + 6] = sh->bp[2 * q];
    x->m[sp * 8 + 7] = sh->bp[2 * q + 1];
    sp += 1;
  }
  x->sp = sp;
  clock_gettime(CLOCK_MONOTONIC, &t1);
  if (nt_report()) {
    u64 fired = 0, misses = 0, stale = 0, mp = 0, ma = 0, mr = 0, gv = 0;
    for (u32 k = 0; k < n; k += 1) {
      fired += sh->ts[k].fired;
      misses += sh->ts[k].misses;
      stale += sh->ts[k].stale;
      mp += sh->ts[k].mpair; ma += sh->ts[k].maux; mr += sh->ts[k].mregion; gv += sh->ts[k].gives;
    }
    fprintf(stderr, "ic threads %u: %.2f ms, fired %llu, missed %llu (pair %llu, aux %llu, region %llu), "
            "gives %llu, stale %llu, Bend's %u, left %u%s\n", n,
            (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6,
            (unsigned long long)fired, (unsigned long long)misses, (unsigned long long)mp,
            (unsigned long long)ma, (unsigned long long)mr, (unsigned long long)gv,
            (unsigned long long)stale, sh->bpn, sp, atomic_load(&sh->dry) ? ", out of fuel" : "");
  }
}

// The same loop in x86-64 assembly, printed from the same table (with
// instantiation and guided copying by hand): the machine it calls is C's,
// these three with the C calling convention. Guided copying's two stacks
// grow as nt_job and nt_val grow them, to hold need words.
#if defined(__x86_64__)
__attribute__((visibility("hidden"), noinline)) void nt_c_grow(Nt* x) {
  nt_grow(x);
}

__attribute__((visibility("hidden"), noinline)) void nt_c_jobs(Nt* x, u32 need) {
  while (need > x->jcap) {
    x->jcap = x->jcap ? x->jcap * 2 : 256;
  }
  x->js = realloc(x->js, x->jcap * sizeof(u32));
}

__attribute__((visibility("hidden"), noinline)) void nt_c_vals(Nt* x, u32 need) {
  while (need > x->vcap) {
    x->vcap = x->vcap ? x->vcap * 2 : 256;
  }
  x->vs = realloc(x->vs, x->vcap * sizeof(u32));
}

__attribute__((visibility("hidden"))) void nt_reduce_x64(Nt* x);

// <generated x64>
__asm__(
  ".text\n"
  ".p2align 4\n"
  ".globl nt_reduce_x64\n"
  ".hidden nt_reduce_x64\n"
  ".type nt_reduce_x64,@function\n"
  "nt_reduce_x64:\n"
  "pushq %rbp\n"
  "pushq %rbx\n"
  "pushq %r12\n"
  "pushq %r13\n"
  "pushq %r14\n"
  "pushq %r15\n"
  "subq $104,%rsp\n"
  "movq %rdi,%rbx\n"
  "movq (%rbx),%r12\n"
  "movl 16(%rbx),%r13d\n"
  "movl 20(%rbx),%r15d\n"
  "movl 24(%rbx),%r14d\n"
  ".Lnt_loop:\n"
  "cmpl $0,36(%rbx)\n"
  "jne .Lnt_done\n"
  "testl %r13d,%r13d\n"
  "jz .Lnt_done\n"
  "leal -1(%r13),%eax\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 24(%r12,%rdx),%r8d\n"
  "movl 28(%r12,%rdx),%r9d\n"
  "movl %r8d,%ecx\n"
  "shlq $5,%rcx\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl (%r12,%rcx),%esi\n"
  "movl (%r12,%rdx),%edi\n"
  "testl %esi,%esi\n"
  "jz .Lnt_stale\n"
  "testl %edi,%edi\n"
  "jz .Lnt_stale\n"
  "leal (,%r9,4),%r10d\n"
  "cmpl %r10d,4(%r12,%rcx)\n"
  "jne .Lnt_stale\n"
  "leal (,%r8,4),%r10d\n"
  "cmpl %r10d,4(%r12,%rdx)\n"
  "jne .Lnt_stale\n"
  "cmpl $19,%esi\n"
  "jae .Lnt_done\n"
  "cmpl $19,%edi\n"
  "jae .Lnt_done\n"
  "imull $19,%esi,%r10d\n"
  "addl %edi,%r10d\n"
  "leaq .Lnt_table(%rip),%r11\n"
  "movzbl (%r11,%r10),%r10d\n"
  "testl $128,%r10d\n"
  "jz 1f\n"
  "andl $127,%r10d\n"
  "movl %r8d,%ecx\n"
  "movl %r9d,%r8d\n"
  "movl %ecx,%r9d\n"
  "1:\n"
  "cmpl $1,%r10d\n"
  "jbe .Lnt_done\n"
  "cmpl $4,%r10d\n"
  "jne 2f\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 20(%r12,%rdx),%edx\n"
  "cmpl $2147483648,%edx\n"
  "jb 2f\n"
  "cmpl $4294967282,%edx\n"
  "jbe .Lnt_done\n"
  "2:\n"
  "movl %eax,%r13d\n"
  "leaq .Lnt_rules(%rip),%rcx\n"
  "movslq (%rcx,%r10,4),%rdx\n"
  "addq %rcx,%rdx\n"
  "jmp *%rdx\n"
  ".Lnt_stale:\n"
  "movl %eax,%r13d\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SETENV_PAIR:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $13,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_PASS:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "leal (,%r9,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_APPLY_REF:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "movl %r8d,0(%rsp)\n"
  "movl %r9d,4(%rsp)\n"
  "movl %r10d,8(%rsp)\n"
  "movl %r11d,12(%rsp)\n"
  "movl %esi,16(%rsp)\n"
  "movl %edi,20(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movq 8(%rbx),%rsi\n"
  "movl 4(%rsi),%edi\n"
  "movl 28(%rsp),%eax\n"
  "addl $2,%eax\n"
  "movl (%rsi,%rax,4),%eax\n"
  "movl (%rsi,%rax,4),%ecx\n"
  "movl %ecx,76(%rsp)\n"
  "movl 4(%rsi,%rax,4),%r8d\n"
  "movl 8(%rsi,%rax,4),%edx\n"
  "movl 12(%rsi,%rax,4),%ecx\n"
  "movl %ecx,80(%rsp)\n"
  "movl 28(%rbx),%ecx\n"
  "movl %ecx,84(%rsp)\n"
  "addl %edx,28(%rbx)\n"
  "leal 4(%rax),%r9d\n"
  "xorl %ebp,%ebp\n"
  ".Lx_NT_APPLY_REF_agent:\n"
  "cmpl 76(%rsp),%ebp\n"
  "jae .Lx_NT_APPLY_REF_wires\n"
  "cmpl %r8d,%ebp\n"
  "je .Lx_NT_APPLY_REF_next\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl (%rsi,%r9,4),%ecx\n"
  "movl %ecx,(%r12,%rdx)\n"
  "cmpl $10,%ecx\n"
  "movl 4(%rsi,%r9,4),%ecx\n"
  "jne 1f\n"
  "addl 84(%rsp),%ecx\n"
  "1:\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl 8(%rsi,%r9,4),%ecx\n"
  "movl %ecx,20(%r12,%rdx)\n"
  "leal (%rdi,%rbp),%ecx\n"
  "movl %eax,(%rsi,%rcx,4)\n"
  ".Lx_NT_APPLY_REF_next:\n"
  "addl $3,%r9d\n"
  "incl %ebp\n"
  "jmp .Lx_NT_APPLY_REF_agent\n"
  ".Lx_NT_APPLY_REF_wires:\n"
  "xorl %ebp,%ebp\n"
  ".Lx_NT_APPLY_REF_wire:\n"
  "cmpl 80(%rsp),%ebp\n"
  "jae .Lx_NT_APPLY_REF_done\n"
  "movl (%rsi,%r9,4),%eax\n"
  "movl %eax,%edx\n"
  "shrl $2,%edx\n"
  "cmpl %r8d,%edx\n"
  "jne 1f\n"
  "testl $3,%eax\n"
  "movl %r10d,%eax\n"
  "cmovnel %r11d,%eax\n"
  "jmp 2f\n"
  "1:\n"
  "andl $3,%eax\n"
  "addl %edi,%edx\n"
  "movl (%rsi,%rdx,4),%edx\n"
  "leal (%rax,%rdx,4),%eax\n"
  "2:\n"
  "movl 4(%rsi,%r9,4),%ecx\n"
  "movl %ecx,%edx\n"
  "shrl $2,%edx\n"
  "cmpl %r8d,%edx\n"
  "jne 1f\n"
  "testl $3,%ecx\n"
  "movl %r10d,%ecx\n"
  "cmovnel %r11d,%ecx\n"
  "jmp 2f\n"
  "1:\n"
  "andl $3,%ecx\n"
  "addl %edi,%edx\n"
  "movl (%rsi,%rdx,4),%edx\n"
  "leal (%rcx,%rdx,4),%ecx\n"
  "2:\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "addl $2,%r9d\n"
  "incl %ebp\n"
  "jmp .Lx_NT_APPLY_REF_wire\n"
  ".Lx_NT_APPLY_REF_done:\n"
  "movl 0(%rsp),%r8d\n"
  "movl 4(%rsp),%r9d\n"
  "movl 8(%rsp),%r10d\n"
  "movl 12(%rsp),%r11d\n"
  "movl 16(%rsp),%esi\n"
  "movl 20(%rsp),%edi\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_AWAIT_GATE:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $14,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_PASS_APP:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "leal (,%r9,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SELECT_GATE:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $7,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $4294967294,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SCRUT_PAIR:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $7,(%r12,%rdx)\n"
  "movl $1,16(%r12,%rdx)\n"
  "movl $4294967293,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl 56(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_PROJECT_LEFT:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %esi,%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_PROJECT_RIGHT:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %edi,%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SPLIT_PAIR:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %esi,%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %edi,%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SPLIT_ZERO:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $4,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $4,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SPLIT_ABORTED:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl 28(%rbx),%eax\n"
  "movl %eax,48(%rsp)\n"
  "incl 28(%rbx)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 48(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $9,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $9,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,60(%rsp)\n"
  "movl 56(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 52(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 56(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 60(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 52(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 60(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_SPLIT_STUCK:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $18,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $18,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_ERA_PAIR:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_ERA_ABORTED:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rdx),%esi\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $3,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_ERA_LEAF:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_PLANNED:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rax),%ecx\n"
  "movl %ecx,24(%rsp)\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "movl %r8d,0(%rsp)\n"
  "movl %r9d,4(%rsp)\n"
  "movl %r10d,8(%rsp)\n"
  "movl %r11d,12(%rsp)\n"
  "movl %esi,16(%rsp)\n"
  "movl %edi,20(%rsp)\n"
  "movl %esi,%eax\n"
  "testl $3,%eax\n"
  "jnz .Lx_NT_DUP_PLANNED_plain\n"
  "shrl $2,%eax\n"
  "shlq $5,%rax\n"
  "cmpl $7,(%r12,%rax)\n"
  "jne .Lx_NT_DUP_PLANNED_plain\n"
  "movl 16(%r12,%rax),%eax\n"
  "movq 8(%rbx),%rcx\n"
  "addl (%rcx),%eax\n"
  "addl $2,%eax\n"
  "movl (%rcx,%rax,4),%eax\n"
  "testl %eax,%eax\n"
  "jz .Lx_NT_DUP_PLANNED_plain\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %eax,%r10d\n"
  "movq 48(%rbx),%rsi\n"
  "movq 64(%rbx),%rdi\n"
  "xorl %r8d,%r8d\n"
  "xorl %r9d,%r9d\n"
  "leal 2(%r8),%eax\n"
  "cmpl 60(%rbx),%eax\n"
  "jbe 1f\n"
  "call .Lnt_jobs\n"
  "movq 48(%rbx),%rsi\n"
  "1:\n"
  "movl %r10d,(%rsi)\n"
  "movl 4(%rsp),%eax\n"
  "shll $2,%eax\n"
  "movl %eax,4(%rsi)\n"
  "movl $2,%r8d\n"
  ".Lx_NT_DUP_PLANNED_job:\n"
  "testl %r8d,%r8d\n"
  "jz .Lx_NT_DUP_PLANNED_end\n"
  "subl $2,%r8d\n"
  "movl (%rsi,%r8,4),%r10d\n"
  "movl 4(%rsi,%r8,4),%r11d\n"
  "cmpl $4294967295,%r10d\n"
  "jne .Lx_NT_DUP_PLANNED_node\n"
  "cmpl $4,%r9d\n"
  "jb .Lx_NT_DUP_PLANNED_fail\n"
  "movl -4(%rdi,%r9,4),%eax\n"
  "movl %eax,88(%rsp)\n"
  "movl -8(%rdi,%r9,4),%eax\n"
  "movl %eax,92(%rsp)\n"
  "movl -12(%rdi,%r9,4),%eax\n"
  "movl %eax,96(%rsp)\n"
  "movl -16(%rdi,%r9,4),%eax\n"
  "movl %eax,100(%rsp)\n"
  "subl $4,%r9d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $8,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,40(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $8,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,44(%rsp)\n"
  "movl 40(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 96(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 40(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 88(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 44(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 100(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 44(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 92(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 44(%rsp),%eax\n"
  "shll $2,%eax\n"
  "movl %eax,(%rdi,%r9,4)\n"
  "movl 40(%rsp),%eax\n"
  "shll $2,%eax\n"
  "movl %eax,4(%rdi,%r9,4)\n"
  "addl $2,%r9d\n"
  "jmp .Lx_NT_DUP_PLANNED_job\n"
  ".Lx_NT_DUP_PLANNED_node:\n"
  "testl $3,%r11d\n"
  "jnz .Lx_NT_DUP_PLANNED_dup\n"
  "movq 8(%rbx),%rcx\n"
  "movl (%rcx,%r10,4),%ecx\n"
  "movl %r11d,%eax\n"
  "shrl $2,%eax\n"
  "shlq $5,%rax\n"
  "movl (%r12,%rax),%edx\n"
  "cmpl $6,%edx\n"
  "je .Lx_NT_DUP_PLANNED_leaf\n"
  "cmpl $4,%edx\n"
  "jne 1f\n"
  "cmpl $1,%ecx\n"
  "je .Lx_NT_DUP_PLANNED_leaf\n"
  "1:\n"
  "cmpl $7,%edx\n"
  "jne 1f\n"
  "cmpl $2,%ecx\n"
  "je .Lx_NT_DUP_PLANNED_leaf\n"
  "1:\n"
  "cmpl $8,%edx\n"
  "jne .Lx_NT_DUP_PLANNED_dup\n"
  "movl %r10d,%edx\n"
  "movl %r10d,%ebp\n"
  "cmpl $1,%ecx\n"
  "je 1f\n"
  "cmpl $4,%ecx\n"
  "jne .Lx_NT_DUP_PLANNED_dup\n"
  "leal 2(%r10),%edx\n"
  "movq 8(%rbx),%rcx\n"
  "movl 4(%rcx,%r10,4),%ebp\n"
  "1:\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl %r14d,4(%r12,%rax)\n"
  "movl $0,(%r12,%rax)\n"
  "shrq $5,%rax\n"
  "movl %eax,%r14d\n"
  "leal 6(%r8),%eax\n"
  "cmpl 60(%rbx),%eax\n"
  "jbe 1f\n"
  "call .Lnt_jobs\n"
  "movq 48(%rbx),%rsi\n"
  "1:\n"
  "movl $4294967295,(%rsi,%r8,4)\n"
  "movl $0,4(%rsi,%r8,4)\n"
  "movl %ebp,8(%rsi,%r8,4)\n"
  "movl %r11d,12(%rsi,%r8,4)\n"
  "movl %edx,16(%rsi,%r8,4)\n"
  "movl %r10d,20(%rsi,%r8,4)\n"
  "addl $6,%r8d\n"
  "jmp .Lx_NT_DUP_PLANNED_job\n"
  ".Lx_NT_DUP_PLANNED_leaf:\n"
  "movl 16(%r12,%rax),%r10d\n"
  "movl 20(%r12,%rax),%r11d\n"
  "movl %r14d,4(%r12,%rax)\n"
  "movl $0,(%r12,%rax)\n"
  "shrq $5,%rax\n"
  "movl %eax,%r14d\n"
  "movl %edx,%ebp\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl %ebp,(%r12,%rdx)\n"
  "movl %r10d,16(%r12,%rdx)\n"
  "movl %r11d,20(%r12,%rdx)\n"
  "movl %eax,88(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl %ebp,(%r12,%rdx)\n"
  "movl %r10d,16(%r12,%rdx)\n"
  "movl %r11d,20(%r12,%rdx)\n"
  "movl %eax,92(%rsp)\n"
  "leal 2(%r9),%eax\n"
  "cmpl 76(%rbx),%eax\n"
  "jbe 1f\n"
  "call .Lnt_vals\n"
  "movq 64(%rbx),%rdi\n"
  "1:\n"
  "movl 92(%rsp),%eax\n"
  "shll $2,%eax\n"
  "movl %eax,(%rdi,%r9,4)\n"
  "movl 88(%rsp),%eax\n"
  "shll $2,%eax\n"
  "movl %eax,4(%rdi,%r9,4)\n"
  "addl $2,%r9d\n"
  "jmp .Lx_NT_DUP_PLANNED_job\n"
  ".Lx_NT_DUP_PLANNED_dup:\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,88(%rsp)\n"
  "shll $2,%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "leal 2(%r9),%eax\n"
  "cmpl 76(%rbx),%eax\n"
  "jbe 1f\n"
  "call .Lnt_vals\n"
  "movq 64(%rbx),%rdi\n"
  "1:\n"
  "movl 88(%rsp),%eax\n"
  "leal 2(,%rax,4),%ecx\n"
  "movl %ecx,(%rdi,%r9,4)\n"
  "leal 1(,%rax,4),%ecx\n"
  "movl %ecx,4(%rdi,%r9,4)\n"
  "addl $2,%r9d\n"
  "jmp .Lx_NT_DUP_PLANNED_job\n"
  ".Lx_NT_DUP_PLANNED_fail:\n"
  "movl $2,36(%rbx)\n"
  "movl $1,44(%rbx)\n"
  ".Lx_NT_DUP_PLANNED_end:\n"
  "cmpl $2,%r9d\n"
  "jae 1f\n"
  "movl $2,36(%rbx)\n"
  "movl $2,44(%rbx)\n"
  "jmp .Lnt_loop\n"
  "1:\n"
  "movl -4(%rdi,%r9,4),%eax\n"
  "movl 8(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl -8(%rdi,%r9,4),%eax\n"
  "movl 12(%rsp),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_PLANNED_plain:\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $8,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $8,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,60(%rsp)\n"
  "movl 56(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 60(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 60(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 60(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_ABORTED:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rax),%ecx\n"
  "movl %ecx,24(%rsp)\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $9,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $9,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $4,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl 56(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_DUP:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rax),%ecx\n"
  "movl %ecx,24(%rsp)\n"
  "movl 8(%r12,%rdx),%esi\n"
  "movl 12(%r12,%rdx),%edi\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl 24(%rsp),%eax\n"
  "cmpl 28(%rsp),%eax\n"
  "jne .Lx_NT_DUP_DUP_differ\n"
  "movl %r10d,%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl %r11d,%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_DUP_differ:\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $10,(%r12,%rdx)\n"
  "movl 24(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,60(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 56(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %esi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 60(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %edi,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 60(%rsp),%ecx\n"
  "leal 1(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 60(%rsp),%ecx\n"
  "leal 2(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_DUP_LEAF:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 8(%r12,%rax),%r10d\n"
  "movl 12(%r12,%rax),%r11d\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "movl 20(%r12,%rdx),%ecx\n"
  "movl %ecx,32(%rsp)\n"
  "movl (%r12,%rdx),%ecx\n"
  "movl %ecx,36(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r8d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r8d,%r14d\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl 36(%rsp),%ecx\n"
  "movl %ecx,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl 32(%rsp),%ecx\n"
  "movl %ecx,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl 36(%rsp),%ecx\n"
  "movl %ecx,(%r12,%rdx)\n"
  "movl 28(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl 32(%rsp),%ecx\n"
  "movl %ecx,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r10d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 52(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "movl %r11d,%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lx_NT_OPEN:\n"
  "movl %r8d,%eax\n"
  "shlq $5,%rax\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl 16(%r12,%rdx),%ecx\n"
  "movl %ecx,28(%rsp)\n"
  "cmpl $0,32(%rbx)\n"
  "je 1f\n"
  "decl 32(%rbx)\n"
  "jmp 2f\n"
  "1:\n"
  "movl $1,36(%rbx)\n"
  "2:\n"
  "movl %r9d,%edx\n"
  "shlq $5,%rdx\n"
  "movl %r14d,4(%r12,%rdx)\n"
  "movl $0,(%r12,%rdx)\n"
  "movl %r9d,%r14d\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl $8,(%r12,%rdx)\n"
  "movl $0,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,48(%rsp)\n"
  "movq 8(%rbx),%rcx\n"
  "movl 28(%rsp),%edx\n"
  "movl (%rcx,%rdx,4),%eax\n"
  "movl %eax,44(%rsp)\n"
  "movl $4,%edx\n"
  "movl $6,%ecx\n"
  "testl %eax,%eax\n"
  "cmovnel %ecx,%edx\n"
  "movl %edx,40(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl 40(%rsp),%ecx\n"
  "movl %ecx,(%r12,%rdx)\n"
  "movl 44(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,52(%rsp)\n"
  "movq 8(%rbx),%rcx\n"
  "movl 28(%rsp),%edx\n"
  "incl %edx\n"
  "movl (%rcx,%rdx,4),%eax\n"
  "movl %eax,44(%rsp)\n"
  "movl $4,%edx\n"
  "movl $6,%ecx\n"
  "testl %eax,%eax\n"
  "cmovnel %ecx,%edx\n"
  "movl %edx,40(%rsp)\n"
  "movl %r14d,%eax\n"
  "testl %eax,%eax\n"
  "jz 1f\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "movl 4(%r12,%rdx),%r14d\n"
  "jmp 2f\n"
  "1:\n"
  "cmpl 40(%rbx),%r15d\n"
  "jb 3f\n"
  "call .Lnt_grow\n"
  "3:\n"
  "movl %r15d,%eax\n"
  "incl %r15d\n"
  "movl %eax,%edx\n"
  "shlq $5,%rdx\n"
  "2:\n"
  "movl 40(%rsp),%ecx\n"
  "movl %ecx,(%r12,%rdx)\n"
  "movl 44(%rsp),%ecx\n"
  "movl %ecx,16(%r12,%rdx)\n"
  "movl $0,20(%r12,%rdx)\n"
  "movl %eax,56(%rsp)\n"
  "movl 48(%rsp),%eax\n"
  "leal 1(,%rax,4),%eax\n"
  "movl 52(%rsp),%ecx\n"
  "leal 0(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 2(,%rax,4),%eax\n"
  "movl 56(%rsp),%ecx\n"
  "leal 0(,%rcx,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "movl 48(%rsp),%eax\n"
  "leal 0(,%rax,4),%eax\n"
  "leal (,%r8,4),%ecx\n"
  "movl %eax,%edx\n"
  "andl $-4,%edx\n"
  "addl %eax,%edx\n"
  "movl %ecx,4(%r12,%rdx,4)\n"
  "movl %ecx,%edx\n"
  "andl $-4,%edx\n"
  "addl %ecx,%edx\n"
  "movl %eax,4(%r12,%rdx,4)\n"
  "movl %eax,%edx\n"
  "orl %ecx,%edx\n"
  "testl $3,%edx\n"
  "jnz 1f\n"
  "cmpl $2,(%r12,%rax,8)\n"
  "jbe 1f\n"
  "cmpl $2,(%r12,%rcx,8)\n"
  "jbe 1f\n"
  "cmpl 40(%rbx),%r13d\n"
  "jb 2f\n"
  "call .Lnt_grow\n"
  "2:\n"
  "movl %r13d,%edx\n"
  "shlq $5,%rdx\n"
  "shrl $2,%eax\n"
  "movl %eax,24(%r12,%rdx)\n"
  "shrl $2,%ecx\n"
  "movl %ecx,28(%r12,%rdx)\n"
  "incl %r13d\n"
  "1:\n"
  "jmp .Lnt_loop\n"
  ".Lnt_done:\n"
  "movl %r13d,16(%rbx)\n"
  "movl %r15d,20(%rbx)\n"
  "movl %r14d,24(%rbx)\n"
  "addq $104,%rsp\n"
  "popq %r15\n"
  "popq %r14\n"
  "popq %r13\n"
  "popq %r12\n"
  "popq %rbx\n"
  "popq %rbp\n"
  "ret\n"
  ".Lnt_grow:\n"
  "pushq %rax\n"
  "pushq %rcx\n"
  "pushq %rdx\n"
  "pushq %rsi\n"
  "pushq %rdi\n"
  "pushq %r8\n"
  "pushq %r9\n"
  "pushq %r10\n"
  "pushq %r11\n"
  "movl %r13d,16(%rbx)\n"
  "movl %r15d,20(%rbx)\n"
  "movl %r14d,24(%rbx)\n"
  "movq %rbx,%rdi\n"
  "call nt_c_grow\n"
  "movq (%rbx),%r12\n"
  "popq %r11\n"
  "popq %r10\n"
  "popq %r9\n"
  "popq %r8\n"
  "popq %rdi\n"
  "popq %rsi\n"
  "popq %rdx\n"
  "popq %rcx\n"
  "popq %rax\n"
  "ret\n"
  ".Lnt_jobs:\n"
  "pushq %rax\n"
  "pushq %rcx\n"
  "pushq %rdx\n"
  "pushq %rsi\n"
  "pushq %rdi\n"
  "pushq %r8\n"
  "pushq %r9\n"
  "pushq %r10\n"
  "pushq %r11\n"
  "movl %eax,%esi\n"
  "movq %rbx,%rdi\n"
  "call nt_c_jobs\n"
  "popq %r11\n"
  "popq %r10\n"
  "popq %r9\n"
  "popq %r8\n"
  "popq %rdi\n"
  "popq %rsi\n"
  "popq %rdx\n"
  "popq %rcx\n"
  "popq %rax\n"
  "ret\n"
  ".Lnt_vals:\n"
  "pushq %rax\n"
  "pushq %rcx\n"
  "pushq %rdx\n"
  "pushq %rsi\n"
  "pushq %rdi\n"
  "pushq %r8\n"
  "pushq %r9\n"
  "pushq %r10\n"
  "pushq %r11\n"
  "movl %eax,%esi\n"
  "movq %rbx,%rdi\n"
  "call nt_c_vals\n"
  "popq %r11\n"
  "popq %r10\n"
  "popq %r9\n"
  "popq %r8\n"
  "popq %rdi\n"
  "popq %rsi\n"
  "popq %rdx\n"
  "popq %rcx\n"
  "popq %rax\n"
  "ret\n"
  ".size nt_reduce_x64, .-nt_reduce_x64\n"
  ".section .rodata\n"
  ".p2align 2\n"
  ".Lnt_rules:\n"
  ".long .Lnt_done - .Lnt_rules\n"
  ".long .Lnt_done - .Lnt_rules\n"
  ".long .Lx_NT_SETENV_PAIR - .Lnt_rules\n"
  ".long .Lx_NT_PASS - .Lnt_rules\n"
  ".long .Lx_NT_APPLY_REF - .Lnt_rules\n"
  ".long .Lx_NT_AWAIT_GATE - .Lnt_rules\n"
  ".long .Lx_NT_PASS_APP - .Lnt_rules\n"
  ".long .Lx_NT_SELECT_GATE - .Lnt_rules\n"
  ".long .Lx_NT_SCRUT_PAIR - .Lnt_rules\n"
  ".long .Lx_NT_PROJECT_LEFT - .Lnt_rules\n"
  ".long .Lx_NT_PROJECT_RIGHT - .Lnt_rules\n"
  ".long .Lx_NT_SPLIT_PAIR - .Lnt_rules\n"
  ".long .Lx_NT_SPLIT_ZERO - .Lnt_rules\n"
  ".long .Lx_NT_SPLIT_ABORTED - .Lnt_rules\n"
  ".long .Lx_NT_SPLIT_STUCK - .Lnt_rules\n"
  ".long .Lx_NT_ERA_PAIR - .Lnt_rules\n"
  ".long .Lx_NT_ERA_ABORTED - .Lnt_rules\n"
  ".long .Lx_NT_ERA_LEAF - .Lnt_rules\n"
  ".long .Lx_NT_DUP_PLANNED - .Lnt_rules\n"
  ".long .Lx_NT_DUP_ABORTED - .Lnt_rules\n"
  ".long .Lx_NT_DUP_DUP - .Lnt_rules\n"
  ".long .Lx_NT_DUP_LEAF - .Lnt_rules\n"
  ".long .Lx_NT_OPEN - .Lnt_rules\n"
  ".Lnt_table:\n"
  ".byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
  ".byte 0,128,128,128,128,128,128,128,128,128,128,128,128,128,128,0,128,128,128\n"
  ".byte 0,128,128,128,128,128,128,128,128,128,128,128,128,128,128,0,128,128,128\n"
  ".byte 0,128,128,128,17,17,17,17,15,16,128,128,128,128,128,0,128,128,17\n"
  ".byte 0,128,128,145,128,128,128,128,128,128,149,140,129,129,135,0,131,131,128\n"
  ".byte 0,128,128,145,128,128,128,128,128,128,149,129,129,133,129,0,129,129,128\n"
  ".byte 0,128,128,145,128,128,128,128,128,128,149,150,150,150,150,0,150,150,128\n"
  ".byte 0,128,128,145,128,128,128,128,128,128,149,129,129,132,129,0,129,129,128\n"
  ".byte 0,128,128,143,128,128,128,128,128,128,146,139,130,129,136,0,137,138,128\n"
  ".byte 0,128,128,144,128,128,128,128,128,128,147,141,131,134,131,0,131,131,128\n"
  ".byte 0,128,128,128,21,21,21,21,18,19,20,128,128,128,128,0,128,128,21\n"
  ".byte 0,128,128,128,12,1,22,1,11,13,128,128,128,128,128,0,128,128,14\n"
  ".byte 0,128,128,128,1,1,22,1,2,3,128,128,128,128,128,0,128,128,3\n"
  ".byte 0,128,128,128,1,5,22,4,1,6,128,128,128,128,128,0,128,128,6\n"
  ".byte 0,128,128,128,7,1,22,1,8,3,128,128,128,128,128,0,128,128,3\n"
  ".byte 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0\n"
  ".byte 0,128,128,128,3,1,22,1,9,3,128,128,128,128,128,0,128,128,3\n"
  ".byte 0,128,128,128,3,1,22,1,10,3,128,128,128,128,128,0,128,128,3\n"
  ".byte 0,128,128,145,128,128,128,128,128,128,149,142,131,134,131,0,131,131,128\n"
  ".text\n"
);
// </generated>
#endif

// The GPU (P8 N5)
// ---------------
//
// TELOMARE_IC_LOOP=gpu runs the loop on the GPU through Vulkan: bend/effs/
// ic.comp, the compute shader genic.bend prints from the same table and
// compiles (its SPIR-V is ntg_spirv, below). This first round runs it on one
// invocation, so the net it leaves is C's loop's word for word: a call
// copies the net and the template store into the device's buffers, with
// room past the net's cap (a shader cannot grow them); dispatches the
// shader a slice at a time (a dispatch that runs for seconds loses the
// device), until it stops where C's loop stops; then grows the net as C's
// nt_grow would have (to the bump's and the stack's high-water marks, so
// the cap is C's too) and copies back the words below them. The shader
// stops before a rule the net may have no room for, and the host gives the
// net twice the room and goes on; a call that runs out of room anyway (in
// guided copying, whose size shows only as it copies, or its stacks) starts
// over from its input, which nothing has touched, with twice the room.
//
// The device is set up at the first call, through the loader, dlopen'd
// (nothing is linked; TELOMARE_VULKAN names the loader, else
// libvulkan.so.1): the first integrated or discrete GPU, or device N with
// TELOMARE_IC_GPU=N (llvmpipe too, so a machine with no GPU runs the
// shader). A build without Vulkan's headers (the flake gives them, through
// CPATH) has no GPU loop. That, a failed setup, a lost device or a net too
// big for the device is said once on stderr, and the default loop runs.

static void ntg_say(const char* why) {
  static bool said = false;
  if (!said) {
    said = true;
    fprintf(stderr, "telomare: TELOMARE_IC_LOOP=gpu: %s; the default loop runs instead\n", why);
  }
}

#if __has_include(<vulkan/vulkan.h>)
#include <dlfcn.h>
#include <vulkan/vulkan.h>

// <generated spirv>
// ic.comp's SPIR-V, as the flake's glslang compiles it: 13817 words.
static const u32 ntg_spirv[] = {
  0x07230203,0x00010000,0x0008000b,0x00000839,0x00000000,0x00020011,0x00000001,0x0006000b,
  0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
  0x0005000f,0x00000005,0x00000004,0x6e69616d,0x00000000,0x00060010,0x00000004,0x00000011,
  0x00000001,0x00000001,0x00000001,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,
  0x6e69616d,0x00000000,0x00070005,0x0000000c,0x615f746e,0x636f6c6c,0x3b317528,0x753b3175,
  0x00003b31,0x00030005,0x00000009,0x0000006b,0x00030005,0x0000000a,0x00000061,0x00030005,
  0x0000000b,0x00000062,0x00060005,0x00000010,0x645f746e,0x74656c65,0x31752865,0x0000003b,
  0x00030005,0x0000000f,0x0000006e,0x00060005,0x00000015,0x705f746e,0x28687375,0x753b3175,
  0x00003b31,0x00030005,0x00000013,0x00000061,0x00030005,0x00000014,0x00000062,0x00050005,
  0x00000019,0x695f746e,0x75287864,0x00003b31,0x00030005,0x00000018,0x00000070,0x00070005,
  0x0000001d,0x635f746e,0x656e6e6f,0x75287463,0x31753b31,0x0000003b,0x00030005,0x0000001b,
  0x00000070,0x00030005,0x0000001c,0x00000071,0x00050005,0x0000001f,0x735f746e,0x646e6570,
  0x00000028,0x00060005,0x00000023,0x645f746e,0x28326c65,0x753b3175,0x00003b31,0x00030005,
  0x00000021,0x0000006e,0x00030005,0x00000022,0x0000006d,0x00050005,0x00000026,0x665f746e,
  0x286c6961,0x003b3175,0x00030005,0x00000025,0x00000077,0x00080005,0x0000002e,0x745f746e,
  0x31752872,0x3b31753b,0x753b3175,0x31753b31,0x0000003b,0x00030005,0x00000029,0x00000070,
  0x00030005,0x0000002a,0x00000065,0x00030005,0x0000002b,0x00766e65,0x00030005,0x0000002c,
  0x00736572,0x00030005,0x0000002d,0x0070616d,0x00090005,0x00000034,0x695f746e,0x6174736e,
  0x6169746e,0x75286574,0x31753b31,0x3b31753b,0x00000000,0x00030005,0x00000031,0x00646974,
  0x00030005,0x00000032,0x00766e65,0x00030005,0x00000033,0x00736572,0x00060005,0x00000038,
  0x6a5f746e,0x7528626f,0x31753b31,0x0000003b,0x00030005,0x00000036,0x00000073,0x00030005,
  0x00000037,0x00000070,0x00050005,0x0000003b,0x765f746e,0x75286c61,0x00003b31,0x00030005,
  0x0000003a,0x00000076,0x00060005,0x0000003e,0x725f746e,0x6f696765,0x3175286e,0x0000003b,
  0x00030005,0x0000003d,0x0000006c,0x00030005,0x00000040,0x0049744e,0x00040006,0x00000040,
  0x00000000,0x0000006b,0x00040006,0x00000040,0x00000001,0x00000061,0x00040006,0x00000040,
  0x00000002,0x00000062,0x00040006,0x00000040,0x00000003,0x00003170,0x00040006,0x00000040,
  0x00000004,0x00003270,0x00050005,0x00000043,0x695f746e,0x286f666e,0x003b3175,0x00030005,
  0x00000042,0x0000006e,0x000f0005,0x0000004b,0x645f746e,0x635f7075,0x75736f6c,0x75286572,
  0x31753b31,0x7274733b,0x2d746375,0x2d49744e,0x752d3175,0x31752d31,0x2d31752d,0x3b313175,
  0x003b3175,0x00030005,0x00000047,0x00000073,0x00030005,0x00000048,0x0000006e,0x00030005,
  0x00000049,0x00000069,0x00030005,0x0000004a,0x0000006d,0x00070005,0x0000004e,0x635f746e,
  0x74736e6f,0x646f6e5f,0x31752865,0x0000003b,0x00030005,0x0000004d,0x00000077,0x00060005,
  0x00000051,0x705f746e,0x5f6e616c,0x7528666f,0x00003b31,0x00030005,0x00000050,0x00000070,
  0x00150005,0x00000058,0x645f746e,0x705f7075,0x28726961,0x733b3175,0x63757274,0x744e2d74,
  0x31752d49,0x2d31752d,0x752d3175,0x31752d31,0x31753b31,0x7274733b,0x2d746375,0x2d49744e,
  0x752d3175,0x31752d31,0x2d31752d,0x3b313175,0x00000000,0x00030005,0x00000054,0x0000006e,
  0x00030005,0x00000055,0x00000069,0x00030005,0x00000056,0x0000006d,0x00030005,0x00000057,
  0x0000006a,0x00150005,0x00000060,0x615f746e,0x796c7070,0x3b317528,0x733b3175,0x63757274,
  0x744e2d74,0x31752d49,0x2d31752d,0x752d3175,0x31752d31,0x31753b31,0x7274733b,0x2d746375,
  0x2d49744e,0x752d3175,0x31752d31,0x2d31752d,0x3b313175,0x00000000,0x00030005,0x0000005b,
  0x00000072,0x00030005,0x0000005c,0x0000006e,0x00030005,0x0000005d,0x00000069,0x00030005,
  0x0000005e,0x0000006d,0x00030005,0x0000005f,0x0000006a,0x00060005,0x00000065,0x6c5f746e,
  0x74696d69,0x3b317528,0x00000000,0x00030005,0x00000064,0x00006966,0x00040005,0x00000068,
  0x65657266,0x0000005f,0x00030005,0x0000006e,0x00006469,0x00040005,0x00000071,0x6e656741,
  0x00007374,0x00040006,0x00000071,0x00000000,0x0000004d,0x00030005,0x00000073,0x00000000,
  0x00040005,0x0000007f,0x706d7562,0x00000000,0x00040005,0x00000081,0x6d6f6f72,0x00000000,
  0x00040005,0x00000086,0x6c6c7566,0x00000000,0x00030005,0x000000a9,0x00007073,0x00040005,
  0x000000c0,0x616d7073,0x00000078,0x00040005,0x000000cf,0x61726170,0x0000006d,0x00040005,
  0x000000d4,0x61726170,0x0000006d,0x00030005,0x000000e4,0x00000061,0x00030005,0x000000e7,
  0x00000062,0x00040005,0x000000f9,0x61726170,0x0000006d,0x00040005,0x000000fb,0x61726170,
  0x0000006d,0x00040005,0x000000fe,0x6c657566,0x00000000,0x00030005,0x00000103,0x00727265,
  0x00040005,0x00000107,0x61726170,0x0000006d,0x00040005,0x0000010a,0x61726170,0x0000006d,
  0x00030005,0x0000010d,0x00796877,0x00040005,0x0000011d,0x726f7453,0x00000065,0x00040006,
  0x0000011d,0x00000000,0x00000054,0x00030005,0x0000011f,0x00000000,0x00030005,0x0000012c,
  0x0070616d,0x00030005,0x00000130,0x0066666f,0x00030005,0x00000135,0x0000006b,0x00030005,
  0x00000139,0x00000065,0x00030005,0x0000013e,0x0000006c,0x00030005,0x00000143,0x00000077,
  0x00040005,0x00000148,0x65736162,0x00000000,0x00040005,0x00000149,0x6562616c,0x0000006c,
  0x00030005,0x0000014e,0x00000069,0x00030005,0x0000015c,0x00007461,0x00030005,0x00000162,
  0x00006b6b,0x00040005,0x0000017c,0x61726170,0x0000006d,0x00040005,0x0000017e,0x61726170,
  0x0000006d,0x00040005,0x00000180,0x61726170,0x0000006d,0x00030005,0x00000187,0x00007461,
  0x00030005,0x0000018d,0x0000006a,0x00030005,0x00000199,0x00000070,0x00040005,0x0000019b,
  0x61726170,0x0000006d,0x00040005,0x0000019e,0x61726170,0x0000006d,0x00040005,0x000001a0,
  0x61726170,0x0000006d,0x00040005,0x000001a2,0x61726170,0x0000006d,0x00040005,0x000001a4,
  0x61726170,0x0000006d,0x00030005,0x000001a7,0x00000071,0x00040005,0x000001aa,0x61726170,
  0x0000006d,0x00040005,0x000001ad,0x61726170,0x0000006d,0x00040005,0x000001af,0x61726170,
  0x0000006d,0x00040005,0x000001b1,0x61726170,0x0000006d,0x00040005,0x000001b3,0x61726170,
  0x0000006d,0x00040005,0x000001b6,0x61726170,0x0000006d,0x00040005,0x000001b8,0x61726170,
  0x0000006d,0x00030005,0x000001bf,0x00006e6a,0x00040005,0x000001c2,0x7061636a,0x00000000,
  0x00040005,0x000001cb,0x73626f4a,0x00000000,0x00040006,0x000001cb,0x00000000,0x0000534a,
  0x00030005,0x000001cd,0x00000000,0x00030005,0x000001d7,0x00006e76,0x00040005,0x000001da,
  0x70616376,0x00000000,0x00040005,0x000001e3,0x736c6156,0x00000000,0x00040006,0x000001e3,
  0x00000000,0x00005356,0x00030005,0x000001e5,0x00000000,0x00030005,0x000001f7,0x00000073,
  0x00030005,0x000001fb,0x00000070,0x00040005,0x00000209,0x61726170,0x0000006d,0x00030005,
  0x0000020c,0x00003162,0x00030005,0x00000211,0x00003262,0x00030005,0x00000216,0x00003161,
  0x00030005,0x0000021b,0x00003261,0x00030005,0x00000222,0x00003170,0x00040005,0x00000223,
  0x61726170,0x0000006d,0x00040005,0x00000224,0x61726170,0x0000006d,0x00040005,0x00000225,
  0x61726170,0x0000006d,0x00030005,0x00000227,0x00003270,0x00040005,0x00000228,0x61726170,
  0x0000006d,0x00040005,0x00000229,0x61726170,0x0000006d,0x00040005,0x0000022a,0x61726170,
  0x0000006d,0x00040005,0x0000022f,0x61726170,0x0000006d,0x00040005,0x00000230,0x61726170,
  0x0000006d,0x00040005,0x00000236,0x61726170,0x0000006d,0x00040005,0x00000237,0x61726170,
  0x0000006d,0x00040005,0x0000023d,0x61726170,0x0000006d,0x00040005,0x0000023e,0x61726170,
  0x0000006d,0x00040005,0x00000244,0x61726170,0x0000006d,0x00040005,0x00000245,0x61726170,
  0x0000006d,0x00040005,0x0000024a,0x61726170,0x0000006d,0x00040005,0x0000024e,0x61726170,
  0x0000006d,0x00030005,0x00000251,0x00676174,0x00030005,0x00000255,0x0000006e,0x00030005,
  0x00000258,0x0000006b,0x00050005,0x0000025e,0x6574616d,0x6c616972,0x00000000,0x00030005,
  0x0000027c,0x00000061,0x00030005,0x00000282,0x00000062,0x00040005,0x00000288,0x61726170,
  0x0000006d,0x00030005,0x0000028b,0x00003163,0x00040005,0x0000028c,0x61726170,0x0000006d,
  0x00040005,0x0000028e,0x61726170,0x0000006d,0x00040005,0x00000290,0x61726170,0x0000006d,
  0x00030005,0x00000293,0x00003263,0x00040005,0x00000294,0x61726170,0x0000006d,0x00040005,
  0x00000296,0x61726170,0x0000006d,0x00040005,0x00000298,0x61726170,0x0000006d,0x00040005,
  0x0000029d,0x61726170,0x0000006d,0x00040005,0x000002a1,0x61726170,0x0000006d,0x00030005,
  0x000002b2,0x00003173,0x00030005,0x000002bd,0x00003273,0x00030005,0x000002ca,0x00003171,
  0x00030005,0x000002d0,0x00003271,0x00040005,0x000002d6,0x61726170,0x0000006d,0x00040005,
  0x000002d9,0x61726170,0x0000006d,0x00040005,0x000002da,0x61726170,0x0000006d,0x00040005,
  0x000002dc,0x61726170,0x0000006d,0x00040005,0x000002de,0x61726170,0x0000006d,0x00040005,
  0x000002e1,0x61726170,0x0000006d,0x00040005,0x000002e3,0x61726170,0x0000006d,0x00030005,
  0x000002e7,0x00000064,0x00040005,0x000002e8,0x61726170,0x0000006d,0x00040005,0x000002e9,
  0x61726170,0x0000006d,0x00040005,0x000002eb,0x61726170,0x0000006d,0x00040005,0x000002ef,
  0x61726170,0x0000006d,0x00040005,0x000002f0,0x61726170,0x0000006d,0x00040005,0x000002f6,
  0x61726170,0x0000006d,0x00040005,0x000002fb,0x61726170,0x0000006d,0x00040005,0x00000319,
  0x61726170,0x0000006d,0x00040005,0x0000031e,0x61726170,0x0000006d,0x00040005,0x00000320,
  0x61726170,0x0000006d,0x00040005,0x00000322,0x61726170,0x0000006d,0x00040005,0x0000032f,
  0x61726170,0x0000006d,0x00030005,0x00000332,0x00003163,0x00030005,0x00000337,0x00003263,
  0x00040005,0x0000033d,0x61726170,0x0000006d,0x00040005,0x0000033f,0x61726170,0x0000006d,
  0x00040005,0x00000344,0x61726170,0x0000006d,0x00040005,0x00000346,0x61726170,0x0000006d,
  0x00040005,0x0000034f,0x61726170,0x0000006d,0x00040005,0x00000350,0x61726170,0x0000006d,
  0x00040005,0x00000351,0x61726170,0x0000006d,0x00040005,0x00000354,0x61726170,0x0000006d,
  0x00040005,0x00000355,0x61726170,0x0000006d,0x00040005,0x00000357,0x61726170,0x0000006d,
  0x00030005,0x0000035c,0x00000068,0x00040005,0x0000037b,0x61726170,0x0000006d,0x00040005,
  0x0000037d,0x61726170,0x0000006d,0x00030005,0x00000380,0x00003170,0x00040005,0x00000381,
  0x61726170,0x0000006d,0x00040005,0x00000382,0x61726170,0x0000006d,0x00040005,0x00000383,
  0x61726170,0x0000006d,0x00030005,0x00000385,0x00003270,0x00040005,0x00000386,0x61726170,
  0x0000006d,0x00040005,0x00000387,0x61726170,0x0000006d,0x00040005,0x00000388,0x61726170,
  0x0000006d,0x00030005,0x0000038a,0x00006c64,0x00040005,0x0000038b,0x61726170,0x0000006d,
  0x00040005,0x0000038c,0x61726170,0x0000006d,0x00040005,0x0000038f,0x61726170,0x0000006d,
  0x00030005,0x00000391,0x00007264,0x00040005,0x00000392,0x61726170,0x0000006d,0x00040005,
  0x00000393,0x61726170,0x0000006d,0x00040005,0x00000396,0x61726170,0x0000006d,0x00040005,
  0x0000039a,0x61726170,0x0000006d,0x00040005,0x0000039b,0x61726170,0x0000006d,0x00040005,
  0x000003a1,0x61726170,0x0000006d,0x00040005,0x000003a2,0x61726170,0x0000006d,0x00040005,
  0x000003ac,0x61726170,0x0000006d,0x00040005,0x000003ad,0x61726170,0x0000006d,0x00040005,
  0x000003b5,0x61726170,0x0000006d,0x00040005,0x000003b6,0x61726170,0x0000006d,0x00040005,
  0x000003be,0x61726170,0x0000006d,0x00040005,0x000003bf,0x61726170,0x0000006d,0x00040005,
  0x000003c7,0x61726170,0x0000006d,0x00040005,0x000003c8,0x61726170,0x0000006d,0x00040005,
  0x000003cc,0x61726170,0x0000006d,0x00040005,0x000003cd,0x61726170,0x0000006d,0x00040005,
  0x000003d3,0x61726170,0x0000006d,0x00040005,0x000003d4,0x61726170,0x0000006d,0x00040005,
  0x000003f0,0x61726170,0x0000006d,0x00040005,0x000003f2,0x61726170,0x0000006d,0x00030005,
  0x000003f5,0x00007061,0x00040005,0x000003f7,0x61726170,0x0000006d,0x00040005,0x000003f8,
  0x61726170,0x0000006d,0x00040005,0x000003f9,0x61726170,0x0000006d,0x00040005,0x000003fd,
  0x61726170,0x0000006d,0x00040005,0x000003fe,0x61726170,0x0000006d,0x00040005,0x00000405,
  0x61726170,0x0000006d,0x00040005,0x00000406,0x61726170,0x0000006d,0x00040005,0x0000040d,
  0x61726170,0x0000006d,0x00040005,0x0000040e,0x61726170,0x0000006d,0x00040005,0x00000414,
  0x61726170,0x0000006d,0x00040005,0x00000419,0x61726170,0x0000006d,0x00040005,0x0000041a,
  0x61726170,0x0000006d,0x00040005,0x00000420,0x61726170,0x0000006d,0x00040005,0x00000422,
  0x61726170,0x0000006d,0x00040005,0x00000425,0x61726170,0x0000006d,0x00040005,0x00000428,
  0x61726170,0x0000006d,0x00040005,0x0000042b,0x61726170,0x0000006d,0x00040005,0x00000431,
  0x61726170,0x0000006d,0x00040005,0x00000433,0x61726170,0x0000006d,0x00030005,0x00000436,
  0x00006373,0x00040005,0x00000438,0x61726170,0x0000006d,0x00040005,0x00000439,0x61726170,
  0x0000006d,0x00040005,0x0000043a,0x61726170,0x0000006d,0x00040005,0x0000043e,0x61726170,
  0x0000006d,0x00040005,0x0000043f,0x61726170,0x0000006d,0x00040005,0x00000446,0x61726170,
  0x0000006d,0x00040005,0x00000447,0x61726170,0x0000006d,0x00040005,0x0000044d,0x61726170,
  0x0000006d,0x00030005,0x00000450,0x00000065,0x00040005,0x00000451,0x61726170,0x0000006d,
  0x00040005,0x00000452,0x61726170,0x0000006d,0x00040005,0x00000453,0x61726170,0x0000006d,
  0x00040005,0x00000457,0x61726170,0x0000006d,0x00040005,0x00000458,0x61726170,0x0000006d,
  0x00040005,0x0000045e,0x61726170,0x0000006d,0x00040005,0x0000045f,0x61726170,0x0000006d,
  0x00040005,0x00000465,0x61726170,0x0000006d,0x00040005,0x00000467,0x61726170,0x0000006d,
  0x00030005,0x0000046a,0x006c6573,0x00040005,0x0000046c,0x61726170,0x0000006d,0x00040005,
  0x0000046d,0x61726170,0x0000006d,0x00040005,0x0000046e,0x61726170,0x0000006d,0x00040005,
  0x00000472,0x61726170,0x0000006d,0x00040005,0x00000473,0x61726170,0x0000006d,0x00040005,
  0x00000479,0x61726170,0x0000006d,0x00040005,0x0000047b,0x61726170,0x0000006d,0x00030005,
  0x0000047e,0x00006c65,0x00040005,0x0000047f,0x61726170,0x0000006d,0x00040005,0x00000480,
  0x61726170,0x0000006d,0x00040005,0x00000481,0x61726170,0x0000006d,0x00030005,0x00000483,
  0x00007265,0x00040005,0x00000484,0x61726170,0x0000006d,0x00040005,0x00000485,0x61726170,
  0x0000006d,0x00040005,0x00000486,0x61726170,0x0000006d,0x00040005,0x0000048a,0x61726170,
  0x0000006d,0x00040005,0x0000048b,0x61726170,0x0000006d,0x00040005,0x00000491,0x61726170,
  0x0000006d,0x00040005,0x00000492,0x61726170,0x0000006d,0x00030005,0x00000496,0x006c6573,
  0x00040005,0x00000498,0x61726170,0x0000006d,0x00040005,0x00000499,0x61726170,0x0000006d,
  0x00040005,0x0000049a,0x61726170,0x0000006d,0x00040005,0x0000049e,0x61726170,0x0000006d,
  0x00040005,0x0000049f,0x61726170,0x0000006d,0x00040005,0x000004a5,0x61726170,0x0000006d,
  0x00040005,0x000004a7,0x61726170,0x0000006d,0x00030005,0x000004aa,0x00000065,0x00040005,
  0x000004ab,0x61726170,0x0000006d,0x00040005,0x000004ac,0x61726170,0x0000006d,0x00040005,
  0x000004ad,0x61726170,0x0000006d,0x00040005,0x000004b1,0x61726170,0x0000006d,0x00040005,
  0x000004b2,0x61726170,0x0000006d,0x00040005,0x000004b6,0x61726170,0x0000006d,0x00040005,
  0x000004b9,0x61726170,0x0000006d,0x00040005,0x000004bf,0x61726170,0x0000006d,0x00040005,
  0x000004c1,0x61726170,0x0000006d,0x00030005,0x000004c4,0x00000065,0x00040005,0x000004c5,
  0x61726170,0x0000006d,0x00040005,0x000004c6,0x61726170,0x0000006d,0x00040005,0x000004c7,
  0x61726170,0x0000006d,0x00040005,0x000004cb,0x61726170,0x0000006d,0x00040005,0x000004cc,
  0x61726170,0x0000006d,0x00040005,0x000004d0,0x61726170,0x0000006d,0x00040005,0x000004d3,
  0x61726170,0x0000006d,0x00040005,0x000004d9,0x61726170,0x0000006d,0x00040005,0x000004db,
  0x61726170,0x0000006d,0x00040005,0x000004de,0x61726170,0x0000006d,0x00040005,0x000004e1,
  0x61726170,0x0000006d,0x00040005,0x000004e5,0x61726170,0x0000006d,0x00040005,0x000004e8,
  0x61726170,0x0000006d,0x00040005,0x000004ee,0x61726170,0x0000006d,0x00040005,0x000004f0,
  0x61726170,0x0000006d,0x00030005,0x000004f3,0x00003163,0x00040005,0x000004f4,0x61726170,
  0x0000006d,0x00040005,0x000004f5,0x61726170,0x0000006d,0x00040005,0x000004f6,0x61726170,
  0x0000006d,0x00030005,0x000004f8,0x00003263,0x00040005,0x000004f9,0x61726170,0x0000006d,
  0x00040005,0x000004fa,0x61726170,0x0000006d,0x00040005,0x000004fb,0x61726170,0x0000006d,
  0x00040005,0x000004ff,0x61726170,0x0000006d,0x00040005,0x00000500,0x61726170,0x0000006d,
  0x00040005,0x00000506,0x61726170,0x0000006d,0x00040005,0x00000507,0x61726170,0x0000006d,
  0x00040005,0x0000050d,0x61726170,0x0000006d,0x00040005,0x0000050f,0x61726170,0x0000006d,
  0x00030005,0x00000512,0x0000006c,0x00030005,0x00000516,0x00006d64,0x00040005,0x00000517,
  0x61726170,0x0000006d,0x00040005,0x00000518,0x61726170,0x0000006d,0x00040005,0x0000051a,
  0x61726170,0x0000006d,0x00040005,0x0000051e,0x61726170,0x0000006d,0x00040005,0x0000051f,
  0x61726170,0x0000006d,0x00030005,0x00000523,0x00003161,0x00040005,0x00000525,0x61726170,
  0x0000006d,0x00040005,0x00000526,0x61726170,0x0000006d,0x00040005,0x00000529,0x61726170,
  0x0000006d,0x00030005,0x0000052b,0x00003261,0x00040005,0x0000052c,0x61726170,0x0000006d,
  0x00040005,0x0000052d,0x61726170,0x0000006d,0x00040005,0x00000530,0x61726170,0x0000006d,
  0x00040005,0x00000538,0x61726170,0x0000006d,0x00040005,0x00000539,0x61726170,0x0000006d,
  0x00040005,0x0000053d,0x61726170,0x0000006d,0x00040005,0x0000053e,0x61726170,0x0000006d,
  0x00040005,0x00000548,0x61726170,0x0000006d,0x00040005,0x00000549,0x61726170,0x0000006d,
  0x00040005,0x0000054d,0x61726170,0x0000006d,0x00040005,0x0000054e,0x61726170,0x0000006d,
  0x00040005,0x00000554,0x61726170,0x0000006d,0x00040005,0x00000556,0x61726170,0x0000006d,
  0x00030005,0x00000559,0x00003163,0x00040005,0x0000055b,0x61726170,0x0000006d,0x00040005,
  0x0000055c,0x61726170,0x0000006d,0x00040005,0x0000055f,0x61726170,0x0000006d,0x00030005,
  0x00000561,0x00003263,0x00040005,0x00000562,0x61726170,0x0000006d,0x00040005,0x00000563,
  0x61726170,0x0000006d,0x00040005,0x00000566,0x61726170,0x0000006d,0x00040005,0x0000056a,
  0x61726170,0x0000006d,0x00040005,0x0000056b,0x61726170,0x0000006d,0x00040005,0x00000571,
  0x61726170,0x0000006d,0x00040005,0x00000572,0x61726170,0x0000006d,0x00040005,0x00000578,
  0x61726170,0x0000006d,0x00040005,0x0000057a,0x61726170,0x0000006d,0x00030005,0x0000057d,
  0x00006c65,0x00040005,0x0000057e,0x61726170,0x0000006d,0x00040005,0x0000057f,0x61726170,
  0x0000006d,0x00040005,0x00000580,0x61726170,0x0000006d,0x00030005,0x00000582,0x00007265,
  0x00040005,0x00000583,0x61726170,0x0000006d,0x00040005,0x00000584,0x61726170,0x0000006d,
  0x00040005,0x00000585,0x61726170,0x0000006d,0x00040005,0x00000589,0x61726170,0x0000006d,
  0x00040005,0x0000058a,0x61726170,0x0000006d,0x00040005,0x00000590,0x61726170,0x0000006d,
  0x00040005,0x00000591,0x61726170,0x0000006d,0x00040005,0x00000597,0x61726170,0x0000006d,
  0x00040005,0x00000599,0x61726170,0x0000006d,0x00030005,0x0000059c,0x00000065,0x00040005,
  0x0000059d,0x61726170,0x0000006d,0x00040005,0x0000059e,0x61726170,0x0000006d,0x00040005,
  0x0000059f,0x61726170,0x0000006d,0x00040005,0x000005a3,0x61726170,0x0000006d,0x00040005,
  0x000005a4,0x61726170,0x0000006d,0x00040005,0x000005aa,0x61726170,0x0000006d,0x00040005,
  0x000005ac,0x61726170,0x0000006d,0x00030005,0x000005b0,0x00000073,0x00040005,0x000005b1,
  0x61726170,0x0000006d,0x00040005,0x000005b9,0x61726170,0x0000006d,0x00040005,0x000005bb,
  0x61726170,0x0000006d,0x00040005,0x000005bd,0x61726170,0x0000006d,0x00040005,0x000005bf,
  0x61726170,0x0000006d,0x00040005,0x000005c3,0x61726170,0x0000006d,0x00040005,0x000005c5,
  0x61726170,0x0000006d,0x00040005,0x000005c7,0x61726170,0x0000006d,0x00040005,0x000005c9,
  0x61726170,0x0000006d,0x00040005,0x000005ce,0x61726170,0x0000006d,0x00040005,0x000005d0,
  0x61726170,0x0000006d,0x00030005,0x000005d3,0x00003161,0x00040005,0x000005d4,0x61726170,
  0x0000006d,0x00040005,0x000005d5,0x61726170,0x0000006d,0x00040005,0x000005d8,0x61726170,
  0x0000006d,0x00030005,0x000005da,0x00003261,0x00040005,0x000005db,0x61726170,0x0000006d,
  0x00040005,0x000005dc,0x61726170,0x0000006d,0x00040005,0x000005df,0x61726170,0x0000006d,
  0x00030005,0x000005e1,0x00006d64,0x00040005,0x000005e2,0x61726170,0x0000006d,0x00040005,
  0x000005e3,0x61726170,0x0000006d,0x00040005,0x000005e6,0x61726170,0x0000006d,0x00040005,
  0x000005e8,0x61726170,0x0000006d,0x00040005,0x000005e9,0x61726170,0x0000006d,0x00040005,
  0x000005ea,0x61726170,0x0000006d,0x00040005,0x000005ee,0x61726170,0x0000006d,0x00040005,
  0x000005ef,0x61726170,0x0000006d,0x00040005,0x000005f9,0x61726170,0x0000006d,0x00040005,
  0x000005fa,0x61726170,0x0000006d,0x00040005,0x00000602,0x61726170,0x0000006d,0x00040005,
  0x00000603,0x61726170,0x0000006d,0x00040005,0x00000607,0x61726170,0x0000006d,0x00040005,
  0x00000608,0x61726170,0x0000006d,0x00040005,0x0000060e,0x61726170,0x0000006d,0x00040005,
  0x0000060f,0x61726170,0x0000006d,0x00040005,0x00000615,0x61726170,0x0000006d,0x00040005,
  0x00000617,0x61726170,0x0000006d,0x00040005,0x00000621,0x61726170,0x0000006d,0x00040005,
  0x00000624,0x61726170,0x0000006d,0x00040005,0x00000628,0x61726170,0x0000006d,0x00040005,
  0x0000062b,0x61726170,0x0000006d,0x00030005,0x00000630,0x0000316d,0x00040005,0x00000631,
  0x61726170,0x0000006d,0x00040005,0x00000632,0x61726170,0x0000006d,0x00040005,0x00000635,
  0x61726170,0x0000006d,0x00030005,0x00000637,0x0000326d,0x00040005,0x00000638,0x61726170,
  0x0000006d,0x00040005,0x00000639,0x61726170,0x0000006d,0x00040005,0x0000063c,0x61726170,
  0x0000006d,0x00030005,0x0000063e,0x0000316e,0x00040005,0x0000063f,0x61726170,0x0000006d,
  0x00040005,0x00000640,0x61726170,0x0000006d,0x00040005,0x00000643,0x61726170,0x0000006d,
  0x00030005,0x00000645,0x0000326e,0x00040005,0x00000646,0x61726170,0x0000006d,0x00040005,
  0x00000647,0x61726170,0x0000006d,0x00040005,0x0000064a,0x61726170,0x0000006d,0x00040005,
  0x0000064e,0x61726170,0x0000006d,0x00040005,0x0000064f,0x61726170,0x0000006d,0x00040005,
  0x00000655,0x61726170,0x0000006d,0x00040005,0x00000656,0x61726170,0x0000006d,0x00040005,
  0x0000065c,0x61726170,0x0000006d,0x00040005,0x0000065d,0x61726170,0x0000006d,0x00040005,
  0x00000663,0x61726170,0x0000006d,0x00040005,0x00000664,0x61726170,0x0000006d,0x00040005,
  0x0000066e,0x61726170,0x0000006d,0x00040005,0x0000066f,0x61726170,0x0000006d,0x00040005,
  0x00000677,0x61726170,0x0000006d,0x00040005,0x00000678,0x61726170,0x0000006d,0x00040005,
  0x00000680,0x61726170,0x0000006d,0x00040005,0x00000681,0x61726170,0x0000006d,0x00040005,
  0x00000689,0x61726170,0x0000006d,0x00040005,0x0000068a,0x61726170,0x0000006d,0x00040005,
  0x0000068e,0x61726170,0x0000006d,0x00040005,0x00000690,0x61726170,0x0000006d,0x00030005,
  0x00000693,0x00003163,0x00040005,0x00000695,0x61726170,0x0000006d,0x00040005,0x00000698,
  0x61726170,0x0000006d,0x00040005,0x0000069b,0x61726170,0x0000006d,0x00030005,0x0000069f,
  0x00003263,0x00040005,0x000006a0,0x61726170,0x0000006d,0x00040005,0x000006a3,0x61726170,
  0x0000006d,0x00040005,0x000006a6,0x61726170,0x0000006d,0x00040005,0x000006ac,0x61726170,
  0x0000006d,0x00040005,0x000006ad,0x61726170,0x0000006d,0x00040005,0x000006b3,0x61726170,
  0x0000006d,0x00040005,0x000006b4,0x61726170,0x0000006d,0x00040005,0x000006ba,0x61726170,
  0x0000006d,0x00030005,0x000006bd,0x00000076,0x00040005,0x000006be,0x61726170,0x0000006d,
  0x00040005,0x000006bf,0x61726170,0x0000006d,0x00040005,0x000006c0,0x61726170,0x0000006d,
  0x00030005,0x000006c2,0x00006c63,0x00040005,0x000006c5,0x61726170,0x0000006d,0x00030005,
  0x000006c9,0x00007263,0x00040005,0x000006cd,0x61726170,0x0000006d,0x00040005,0x000006d6,
  0x61726170,0x0000006d,0x00040005,0x000006d7,0x61726170,0x0000006d,0x00040005,0x000006de,
  0x61726170,0x0000006d,0x00040005,0x000006df,0x61726170,0x0000006d,0x00040005,0x000006e5,
  0x61726170,0x0000006d,0x00040005,0x000006e6,0x61726170,0x0000006d,0x00030005,0x000006f3,
  0x006c7443,0x00050006,0x000006f3,0x00000000,0x70735f63,0x00000000,0x00050006,0x000006f3,
  0x00000001,0x75625f63,0x0000706d,0x00050006,0x000006f3,0x00000002,0x72665f63,0x00006565,
  0x00050006,0x000006f3,0x00000003,0x616c5f63,0x006c6562,0x00050006,0x000006f3,0x00000004,
  0x75665f63,0x00006c65,0x00050006,0x000006f3,0x00000005,0x72655f63,0x00000072,0x00050006,
  0x000006f3,0x00000006,0x68775f63,0x00000079,0x00050006,0x000006f3,0x00000007,0x74735f63,
  0x00657461,0x00050006,0x000006f3,0x00000008,0x6f725f63,0x00006d6f,0x00050006,0x000006f3,
  0x00000009,0x636a5f63,0x00007061,0x00050006,0x000006f3,0x0000000a,0x63765f63,0x00007061,
  0x00050006,0x000006f3,0x0000000b,0x6c735f63,0x00656369,0x00050006,0x000006f3,0x0000000c,
  0x70735f63,0x0078616d,0x00050006,0x000006f3,0x0000000d,0x6f705f63,0x00007370,0x00050006,
  0x000006f3,0x0000000e,0x75665f63,0x00006c6c,0x00030005,0x000006f5,0x00000000,0x00040005,
  0x00000712,0x63696c73,0x00000065,0x00040005,0x00000716,0x73706f70,0x00000000,0x00040005,
  0x00000717,0x706f7473,0x00646570,0x00040005,0x00000719,0x6d617263,0x00646570,0x00030005,
  0x0000072f,0x00706f74,0x00030005,0x00000732,0x00000061,0x00030005,0x00000738,0x00000062,
  0x00030005,0x0000073e,0x0000616b,0x00030005,0x00000743,0x0000626b,0x00030005,0x00000773,
  0x00000063,0x00050005,0x0000079a,0x65646e69,0x6c626178,0x00000065,0x00030005,0x0000079d,
  0x00000072,0x00030005,0x000007a8,0x0000006e,0x00030005,0x000007ae,0x0000006d,0x00030005,
  0x000007bc,0x00000069,0x00040005,0x000007bd,0x61726170,0x0000006d,0x00030005,0x000007c0,
  0x0000006a,0x00040005,0x000007c1,0x61726170,0x0000006d,0x00040005,0x000007c8,0x61726170,
  0x0000006d,0x00040005,0x000007d0,0x6465656e,0x00000000,0x00030005,0x000007d5,0x00007461,
  0x00040005,0x000007fb,0x61726170,0x0000006d,0x00040005,0x000007fd,0x61726170,0x0000006d,
  0x00040005,0x000007ff,0x61726170,0x0000006d,0x00040005,0x00000801,0x61726170,0x0000006d,
  0x00040005,0x00000803,0x61726170,0x0000006d,0x00040047,0x00000070,0x00000006,0x00000004,
  0x00030047,0x00000071,0x00000003,0x00050048,0x00000071,0x00000000,0x00000023,0x00000000,
  0x00040047,0x00000073,0x00000021,0x00000000,0x00040047,0x00000073,0x00000022,0x00000000,
  0x00040047,0x0000011c,0x00000006,0x00000004,0x00030047,0x0000011d,0x00000003,0x00050048,
  0x0000011d,0x00000000,0x00000023,0x00000000,0x00040047,0x0000011f,0x00000021,0x00000001,
  0x00040047,0x0000011f,0x00000022,0x00000000,0x00040047,0x000001ca,0x00000006,0x00000004,
  0x00030047,0x000001cb,0x00000003,0x00050048,0x000001cb,0x00000000,0x00000023,0x00000000,
  0x00040047,0x000001cd,0x00000021,0x00000002,0x00040047,0x000001cd,0x00000022,0x00000000,
  0x00040047,0x000001e2,0x00000006,0x00000004,0x00030047,0x000001e3,0x00000003,0x00050048,
  0x000001e3,0x00000000,0x00000023,0x00000000,0x00040047,0x000001e5,0x00000021,0x00000003,
  0x00040047,0x000001e5,0x00000022,0x00000000,0x00030047,0x000006f3,0x00000003,0x00050048,
  0x000006f3,0x00000000,0x00000023,0x00000000,0x00050048,0x000006f3,0x00000001,0x00000023,
  0x00000004,0x00050048,0x000006f3,0x00000002,0x00000023,0x00000008,0x00050048,0x000006f3,
  0x00000003,0x00000023,0x0000000c,0x00050048,0x000006f3,0x00000004,0x00000023,0x00000010,
  0x00050048,0x000006f3,0x00000005,0x00000023,0x00000014,0x00050048,0x000006f3,0x00000006,
  0x00000023,0x00000018,0x00050048,0x000006f3,0x00000007,0x00000023,0x0000001c,0x00050048,
  0x000006f3,0x00000008,0x00000023,0x00000020,0x00050048,0x000006f3,0x00000009,0x00000023,
  0x00000024,0x00050048,0x000006f3,0x0000000a,0x00000023,0x00000028,0x00050048,0x000006f3,
  0x0000000b,0x00000023,0x0000002c,0x00050048,0x000006f3,0x0000000c,0x00000023,0x00000030,
  0x00050048,0x000006f3,0x0000000d,0x00000023,0x00000034,0x00050048,0x000006f3,0x0000000e,
  0x00000023,0x00000038,0x00040047,0x000006f5,0x00000021,0x00000004,0x00040047,0x000006f5,
  0x00000022,0x00000000,0x00040047,0x00000838,0x0000000b,0x00000019,0x00020013,0x00000002,
  0x00030021,0x00000003,0x00000002,0x00040015,0x00000006,0x00000020,0x00000000,0x00040020,
  0x00000007,0x00000007,0x00000006,0x00060021,0x00000008,0x00000006,0x00000007,0x00000007,
  0x00000007,0x00040021,0x0000000e,0x00000002,0x00000007,0x00050021,0x00000012,0x00000002,
  0x00000007,0x00000007,0x00040021,0x00000017,0x00000006,0x00000007,0x00080021,0x00000028,
  0x00000006,0x00000007,0x00000007,0x00000007,0x00000007,0x00000007,0x00060021,0x00000030,
  0x00000002,0x00000007,0x00000007,0x00000007,0x0007001e,0x00000040,0x00000006,0x00000006,
  0x00000006,0x00000006,0x00000006,0x00040021,0x00000041,0x00000040,0x00000007,0x00040020,
  0x00000045,0x00000007,0x00000040,0x00070021,0x00000046,0x00000002,0x00000007,0x00000007,
  0x00000045,0x00000007,0x00070021,0x00000053,0x00000002,0x00000007,0x00000045,0x00000007,
  0x00000045,0x00080021,0x0000005a,0x00000002,0x00000007,0x00000007,0x00000045,0x00000007,
  0x00000045,0x00020014,0x00000062,0x00040021,0x00000063,0x00000062,0x00000007,0x00040020,
  0x00000067,0x00000006,0x00000006,0x0004003b,0x00000067,0x00000068,0x00000006,0x0004002b,
  0x00000006,0x0000006a,0x00000000,0x0003001d,0x00000070,0x00000006,0x0003001e,0x00000071,
  0x00000070,0x00040020,0x00000072,0x00000002,0x00000071,0x0004003b,0x00000072,0x00000073,
  0x00000002,0x00040015,0x00000074,0x00000020,0x00000001,0x0004002b,0x00000074,0x00000075,
  0x00000000,0x0004002b,0x00000006,0x00000077,0x00000008,0x0004002b,0x00000006,0x00000079,
  0x00000001,0x00040020,0x0000007b,0x00000002,0x00000006,0x0004003b,0x00000067,0x0000007f,
  0x00000006,0x0004003b,0x00000067,0x00000081,0x00000006,0x0004003b,0x00000067,0x00000086,
  0x00000006,0x0004002b,0x00000006,0x00000093,0x00000004,0x0004002b,0x00000006,0x00000099,
  0x00000005,0x0004003b,0x00000067,0x000000a9,0x00000006,0x0004002b,0x00000006,0x000000b4,
  0x00000006,0x0004002b,0x00000006,0x000000ba,0x00000007,0x0004003b,0x00000067,0x000000c0,
  0x00000006,0x0004002b,0x00000006,0x000000c5,0x00000002,0x0004002b,0x00000006,0x000000ca,
  0x00000003,0x0004003b,0x00000067,0x000000fe,0x00000006,0x0004003b,0x00000067,0x00000103,
  0x00000006,0x0004003b,0x00000067,0x0000010d,0x00000006,0x0003001d,0x0000011c,0x00000006,
  0x0003001e,0x0000011d,0x0000011c,0x00040020,0x0000011e,0x00000002,0x0000011d,0x0004003b,
  0x0000011e,0x0000011f,0x00000002,0x0004002b,0x00000074,0x0000012d,0x00000001,0x0004003b,
  0x00000067,0x00000149,0x00000006,0x0004002b,0x00000006,0x0000016a,0x0000000a,0x0004003b,
  0x00000067,0x000001bf,0x00000006,0x0004003b,0x00000067,0x000001c2,0x00000006,0x0003001d,
  0x000001ca,0x00000006,0x0003001e,0x000001cb,0x000001ca,0x00040020,0x000001cc,0x00000002,
  0x000001cb,0x0004003b,0x000001cc,0x000001cd,0x00000002,0x0004003b,0x00000067,0x000001d7,
  0x00000006,0x0004003b,0x00000067,0x000001da,0x00000006,0x0003001d,0x000001e2,0x00000006,
  0x0003001e,0x000001e3,0x000001e2,0x00040020,0x000001e4,0x00000002,0x000001e3,0x0004003b,
  0x000001e4,0x000001e5,0x00000002,0x0004002b,0x00000006,0x00000201,0xffffffff,0x00040020,
  0x0000025d,0x00000007,0x00000062,0x0004002b,0x00000074,0x0000033c,0x00000003,0x0004002b,
  0x00000074,0x00000343,0x00000004,0x0004002b,0x00000006,0x000003f6,0x0000000d,0x0004002b,
  0x00000006,0x00000437,0x0000000e,0x0004002b,0x00000006,0x0000046b,0xfffffffe,0x0004002b,
  0x00000006,0x00000497,0xfffffffd,0x0004002b,0x00000006,0x00000524,0x00000009,0x0004002b,
  0x00000006,0x0000055a,0x00000012,0x0004002b,0x00000074,0x00000694,0x00000002,0x0004002b,
  0x00000006,0x000006eb,0x80000000,0x0004002b,0x00000006,0x000006ee,0xfffffff2,0x0011001e,
  0x000006f3,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,
  0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,0x00000006,
  0x00040020,0x000006f4,0x00000002,0x000006f3,0x0004003b,0x000006f4,0x000006f5,0x00000002,
  0x0004002b,0x00000074,0x00000700,0x00000005,0x0004002b,0x00000074,0x00000703,0x00000006,
  0x0004002b,0x00000074,0x00000706,0x0000000c,0x0004002b,0x00000074,0x00000709,0x00000008,
  0x0004002b,0x00000074,0x0000070c,0x00000009,0x0004002b,0x00000074,0x0000070f,0x0000000a,
  0x0004002b,0x00000074,0x00000713,0x0000000b,0x0003002a,0x00000062,0x00000718,0x0004002b,
  0x00000006,0x0000076a,0x00000013,0x00030029,0x00000062,0x00000771,0x0004002b,0x00000006,
  0x00000774,0x00000169,0x0004001c,0x00000775,0x00000006,0x00000774,0x0004002b,0x00000006,
  0x00000776,0x00000080,0x0004002b,0x00000006,0x00000777,0x00000011,0x0004002b,0x00000006,
  0x00000778,0x0000000f,0x0004002b,0x00000006,0x00000779,0x00000010,0x0004002b,0x00000006,
  0x0000077a,0x00000091,0x0004002b,0x00000006,0x0000077b,0x00000095,0x0004002b,0x00000006,
  0x0000077c,0x0000008c,0x0004002b,0x00000006,0x0000077d,0x00000081,0x0004002b,0x00000006,
  0x0000077e,0x00000087,0x0004002b,0x00000006,0x0000077f,0x00000083,0x0004002b,0x00000006,
  0x00000780,0x00000085,0x0004002b,0x00000006,0x00000781,0x00000096,0x0004002b,0x00000006,
  0x00000782,0x00000084,0x0004002b,0x00000006,0x00000783,0x0000008f,0x0004002b,0x00000006,
  0x00000784,0x00000092,0x0004002b,0x00000006,0x00000785,0x0000008b,0x0004002b,0x00000006,
  0x00000786,0x00000082,0x0004002b,0x00000006,0x00000787,0x00000088,0x0004002b,0x00000006,
  0x00000788,0x00000089,0x0004002b,0x00000006,0x00000789,0x0000008a,0x0004002b,0x00000006,
  0x0000078a,0x00000090,0x0004002b,0x00000006,0x0000078b,0x00000093,0x0004002b,0x00000006,
  0x0000078c,0x0000008d,0x0004002b,0x00000006,0x0000078d,0x00000086,0x0004002b,0x00000006,
  0x0000078e,0x00000015,0x0004002b,0x00000006,0x0000078f,0x00000014,0x0004002b,0x00000006,
  0x00000790,0x0000000c,0x0004002b,0x00000006,0x00000791,0x00000016,0x0004002b,0x00000006,
  0x00000792,0x0000000b,0x0004002b,0x00000006,0x00000793,0x0000008e,0x016c002c,0x00000775,
  0x00000794,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,
  0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,
  0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x00000776,0x0000006a,0x00000776,0x00000776,0x00000776,0x0000006a,
  0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x0000006a,0x00000776,
  0x00000776,0x00000776,0x0000006a,0x00000776,0x00000776,0x00000776,0x00000777,0x00000777,
  0x00000777,0x00000777,0x00000778,0x00000779,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x0000006a,0x00000776,0x00000776,0x00000777,0x0000006a,0x00000776,0x00000776,
  0x0000077a,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x0000077b,
  0x0000077c,0x0000077d,0x0000077d,0x0000077e,0x0000006a,0x0000077f,0x0000077f,0x00000776,
  0x0000006a,0x00000776,0x00000776,0x0000077a,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x0000077b,0x0000077d,0x0000077d,0x00000780,0x0000077d,0x0000006a,
  0x0000077d,0x0000077d,0x00000776,0x0000006a,0x00000776,0x00000776,0x0000077a,0x00000776,
  0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x0000077b,0x00000781,0x00000781,
  0x00000781,0x00000781,0x0000006a,0x00000781,0x00000781,0x00000776,0x0000006a,0x00000776,
  0x00000776,0x0000077a,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,
  0x0000077b,0x0000077d,0x0000077d,0x00000782,0x0000077d,0x0000006a,0x0000077d,0x0000077d,
  0x00000776,0x0000006a,0x00000776,0x00000776,0x00000783,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x00000776,0x00000784,0x00000785,0x00000786,0x0000077d,0x00000787,
  0x0000006a,0x00000788,0x00000789,0x00000776,0x0000006a,0x00000776,0x00000776,0x0000078a,
  0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x0000078b,0x0000078c,
  0x0000077f,0x0000078d,0x0000077f,0x0000006a,0x0000077f,0x0000077f,0x00000776,0x0000006a,
  0x00000776,0x00000776,0x00000776,0x0000078e,0x0000078e,0x0000078e,0x0000078e,0x0000055a,
  0x0000076a,0x0000078f,0x00000776,0x00000776,0x00000776,0x00000776,0x0000006a,0x00000776,
  0x00000776,0x0000078e,0x0000006a,0x00000776,0x00000776,0x00000776,0x00000790,0x00000079,
  0x00000791,0x00000079,0x00000792,0x000003f6,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x0000006a,0x00000776,0x00000776,0x00000437,0x0000006a,0x00000776,0x00000776,
  0x00000776,0x00000079,0x00000079,0x00000791,0x00000079,0x000000c5,0x000000ca,0x00000776,
  0x00000776,0x00000776,0x00000776,0x00000776,0x0000006a,0x00000776,0x00000776,0x000000ca,
  0x0000006a,0x00000776,0x00000776,0x00000776,0x00000079,0x00000099,0x00000791,0x00000093,
  0x00000079,0x000000b4,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,0x0000006a,
  0x00000776,0x00000776,0x000000b4,0x0000006a,0x00000776,0x00000776,0x00000776,0x000000ba,
  0x00000079,0x00000791,0x00000079,0x00000077,0x000000ca,0x00000776,0x00000776,0x00000776,
  0x00000776,0x00000776,0x0000006a,0x00000776,0x00000776,0x000000ca,0x0000006a,0x0000006a,
  0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,
  0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,0x0000006a,
  0x0000006a,0x0000006a,0x00000776,0x00000776,0x00000776,0x000000ca,0x00000079,0x00000791,
  0x00000079,0x00000524,0x000000ca,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,
  0x0000006a,0x00000776,0x00000776,0x000000ca,0x0000006a,0x00000776,0x00000776,0x00000776,
  0x000000ca,0x00000079,0x00000791,0x00000079,0x0000016a,0x000000ca,0x00000776,0x00000776,
  0x00000776,0x00000776,0x00000776,0x0000006a,0x00000776,0x00000776,0x000000ca,0x0000006a,
  0x00000776,0x00000776,0x0000077a,0x00000776,0x00000776,0x00000776,0x00000776,0x00000776,
  0x00000776,0x0000077b,0x00000793,0x0000077f,0x0000078d,0x0000077f,0x0000006a,0x0000077f,
  0x0000077f,0x00000776,0x00040020,0x00000799,0x00000007,0x00000775,0x0004002b,0x00000074,
  0x00000816,0x0000000d,0x0004002b,0x00000074,0x0000081c,0x0000000e,0x0004002b,0x00000074,
  0x0000081f,0x00000007,0x00040017,0x00000837,0x00000006,0x00000003,0x0006002c,0x00000837,
  0x00000838,0x00000079,0x00000079,0x00000079,0x00050036,0x00000002,0x00000004,0x00000000,
  0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000007,0x00000712,0x00000007,0x0004003b,
  0x00000007,0x00000716,0x00000007,0x0004003b,0x0000025d,0x00000717,0x00000007,0x0004003b,
  0x0000025d,0x00000719,0x00000007,0x0004003b,0x00000007,0x0000072f,0x00000007,0x0004003b,
  0x00000007,0x00000732,0x00000007,0x0004003b,0x00000007,0x00000738,0x00000007,0x0004003b,
  0x00000007,0x0000073e,0x00000007,0x0004003b,0x00000007,0x00000743,0x00000007,0x0004003b,
  0x00000007,0x00000773,0x00000007,0x0004003b,0x00000799,0x0000079a,0x00000007,0x0004003b,
  0x00000007,0x0000079d,0x00000007,0x0004003b,0x00000007,0x000007a0,0x00000007,0x0004003b,
  0x00000007,0x000007a8,0x00000007,0x0004003b,0x00000007,0x000007ae,0x00000007,0x0004003b,
  0x00000045,0x000007bc,0x00000007,0x0004003b,0x00000007,0x000007bd,0x00000007,0x0004003b,
  0x00000045,0x000007c0,0x00000007,0x0004003b,0x00000007,0x000007c1,0x00000007,0x0004003b,
  0x00000007,0x000007c8,0x00000007,0x0004003b,0x00000007,0x000007d0,0x00000007,0x0004003b,
  0x00000007,0x000007d5,0x00000007,0x0004003b,0x00000007,0x000007fb,0x00000007,0x0004003b,
  0x00000007,0x000007fd,0x00000007,0x0004003b,0x00000045,0x000007ff,0x00000007,0x0004003b,
  0x00000007,0x00000801,0x00000007,0x0004003b,0x00000045,0x00000803,0x00000007,0x0004003b,
  0x00000007,0x00000822,0x00000007,0x0004003b,0x00000007,0x00000827,0x00000007,0x00050041,
  0x0000007b,0x000006f6,0x000006f5,0x00000075,0x0004003d,0x00000006,0x000006f7,0x000006f6,
  0x0003003e,0x000000a9,0x000006f7,0x00050041,0x0000007b,0x000006f8,0x000006f5,0x0000012d,
  0x0004003d,0x00000006,0x000006f9,0x000006f8,0x0003003e,0x0000007f,0x000006f9,0x00050041,
  0x0000007b,0x000006fa,0x000006f5,0x00000694,0x0004003d,0x00000006,0x000006fb,0x000006fa,
  0x0003003e,0x00000068,0x000006fb,0x00050041,0x0000007b,0x000006fc,0x000006f5,0x0000033c,
  0x0004003d,0x00000006,0x000006fd,0x000006fc,0x0003003e,0x00000149,0x000006fd,0x00050041,
  0x0000007b,0x000006fe,0x000006f5,0x00000343,0x0004003d,0x00000006,0x000006ff,0x000006fe,
  0x0003003e,0x000000fe,0x000006ff,0x00050041,0x0000007b,0x00000701,0x000006f5,0x00000700,
  0x0004003d,0x00000006,0x00000702,0x00000701,0x0003003e,0x00000103,0x00000702,0x00050041,
  0x0000007b,0x00000704,0x000006f5,0x00000703,0x0004003d,0x00000006,0x00000705,0x00000704,
  0x0003003e,0x0000010d,0x00000705,0x00050041,0x0000007b,0x00000707,0x000006f5,0x00000706,
  0x0004003d,0x00000006,0x00000708,0x00000707,0x0003003e,0x000000c0,0x00000708,0x00050041,
  0x0000007b,0x0000070a,0x000006f5,0x00000709,0x0004003d,0x00000006,0x0000070b,0x0000070a,
  0x0003003e,0x00000081,0x0000070b,0x00050041,0x0000007b,0x0000070d,0x000006f5,0x0000070c,
  0x0004003d,0x00000006,0x0000070e,0x0000070d,0x0003003e,0x000001c2,0x0000070e,0x00050041,
  0x0000007b,0x00000710,0x000006f5,0x0000070f,0x0004003d,0x00000006,0x00000711,0x00000710,
  0x0003003e,0x000001da,0x00000711,0x0003003e,0x000001bf,0x0000006a,0x0003003e,0x000001d7,
  0x0000006a,0x0003003e,0x00000086,0x0000006a,0x00050041,0x0000007b,0x00000714,0x000006f5,
  0x00000713,0x0004003d,0x00000006,0x00000715,0x00000714,0x0003003e,0x00000712,0x00000715,
  0x0003003e,0x00000716,0x0000006a,0x0003003e,0x00000717,0x00000718,0x0003003e,0x00000719,
  0x00000718,0x000200f9,0x0000071a,0x000200f8,0x0000071a,0x000400f6,0x0000071c,0x0000071d,
  0x00000000,0x000200f9,0x0000071e,0x000200f8,0x0000071e,0x0004003d,0x00000006,0x0000071f,
  0x00000103,0x000500aa,0x00000062,0x00000720,0x0000071f,0x0000006a,0x0004003d,0x00000006,
  0x00000721,0x000000a9,0x000500ab,0x00000062,0x00000722,0x00000721,0x0000006a,0x000500a7,
  0x00000062,0x00000723,0x00000720,0x00000722,0x0004003d,0x00000006,0x00000724,0x00000086,
  0x000500aa,0x00000062,0x00000725,0x00000724,0x0000006a,0x000500a7,0x00000062,0x00000726,
  0x00000723,0x00000725,0x000400fa,0x00000726,0x0000071b,0x0000071c,0x000200f8,0x0000071b,
  0x0004003d,0x00000006,0x00000727,0x00000716,0x0004003d,0x00000006,0x00000728,0x00000712,
  0x000500aa,0x00000062,0x00000729,0x00000727,0x00000728,0x000300f7,0x0000072b,0x00000000,
  0x000400fa,0x00000729,0x0000072a,0x0000072b,0x000200f8,0x0000072a,0x000200f9,0x0000071c,
  0x000200f8,0x0000072b,0x0004003d,0x00000006,0x0000072d,0x00000716,0x00050080,0x00000006,
  0x0000072e,0x0000072d,0x00000079,0x0003003e,0x00000716,0x0000072e,0x0004003d,0x00000006,
  0x00000730,0x000000a9,0x00050082,0x00000006,0x00000731,0x00000730,0x00000079,0x0003003e,
  0x0000072f,0x00000731,0x0004003d,0x00000006,0x00000733,0x0000072f,0x00050084,0x00000006,
  0x00000734,0x00000733,0x00000077,0x00050080,0x00000006,0x00000735,0x00000734,0x000000b4,
  0x00060041,0x0000007b,0x00000736,0x00000073,0x00000075,0x00000735,0x0004003d,0x00000006,
  0x00000737,0x00000736,0x0003003e,0x00000732,0x00000737,0x0004003d,0x00000006,0x00000739,
  0x0000072f,0x00050084,0x00000006,0x0000073a,0x00000739,0x00000077,0x00050080,0x00000006,
  0x0000073b,0x0000073a,0x000000ba,0x00060041,0x0000007b,0x0000073c,0x00000073,0x00000075,
  0x0000073b,0x0004003d,0x00000006,0x0000073d,0x0000073c,0x0003003e,0x00000738,0x0000073d,
  0x0004003d,0x00000006,0x0000073f,0x00000732,0x00050084,0x00000006,0x00000740,0x0000073f,
  0x00000077,0x00060041,0x0000007b,0x00000741,0x00000073,0x00000075,0x00000740,0x0004003d,
  0x00000006,0x00000742,0x00000741,0x0003003e,0x0000073e,0x00000742,0x0004003d,0x00000006,
  0x00000744,0x00000738,0x00050084,0x00000006,0x00000745,0x00000744,0x00000077,0x00060041,
  0x0000007b,0x00000746,0x00000073,0x00000075,0x00000745,0x0004003d,0x00000006,0x00000747,
  0x00000746,0x0003003e,0x00000743,0x00000747,0x0004003d,0x00000006,0x00000748,0x0000073e,
  0x000500aa,0x00000062,0x00000749,0x00000748,0x0000006a,0x0004003d,0x00000006,0x0000074a,
  0x00000743,0x000500aa,0x00000062,0x0000074b,0x0000074a,0x0000006a,0x000500a6,0x00000062,
  0x0000074c,0x00000749,0x0000074b,0x000400a8,0x00000062,0x0000074d,0x0000074c,0x000300f7,
  0x0000074f,0x00000000,0x000400fa,0x0000074d,0x0000074e,0x0000074f,0x000200f8,0x0000074e,
  0x0004003d,0x00000006,0x00000750,0x00000732,0x00050084,0x00000006,0x00000751,0x00000750,
  0x00000077,0x00050080,0x00000006,0x00000752,0x00000751,0x00000079,0x00060041,0x0000007b,
  0x00000753,0x00000073,0x00000075,0x00000752,0x0004003d,0x00000006,0x00000754,0x00000753,
  0x0004003d,0x00000006,0x00000755,0x00000738,0x00050084,0x00000006,0x00000756,0x00000755,
  0x00000093,0x000500ab,0x00000062,0x00000757,0x00000754,0x00000756,0x000200f9,0x0000074f,
  0x000200f8,0x0000074f,0x000700f5,0x00000062,0x00000758,0x0000074c,0x0000072b,0x00000757,
  0x0000074e,0x000400a8,0x00000062,0x00000759,0x00000758,0x000300f7,0x0000075b,0x00000000,
  0x000400fa,0x00000759,0x0000075a,0x0000075b,0x000200f8,0x0000075a,0x0004003d,0x00000006,
  0x0000075c,0x00000738,0x00050084,0x00000006,0x0000075d,0x0000075c,0x00000077,0x00050080,
  0x00000006,0x0000075e,0x0000075d,0x00000079,0x00060041,0x0000007b,0x0000075f,0x00000073,
  0x00000075,0x0000075e,0x0004003d,0x00000006,0x00000760,0x0000075f,0x0004003d,0x00000006,
  0x00000761,0x00000732,0x00050084,0x00000006,0x00000762,0x00000761,0x00000093,0x000500ab,
  0x00000062,0x00000763,0x00000760,0x00000762,0x000200f9,0x0000075b,0x000200f8,0x0000075b,
  0x000700f5,0x00000062,0x00000764,0x00000758,0x0000074f,0x00000763,0x0000075a,0x000300f7,
  0x00000766,0x00000000,0x000400fa,0x00000764,0x00000765,0x00000766,0x000200f8,0x00000765,
  0x0004003d,0x00000006,0x00000767,0x0000072f,0x0003003e,0x000000a9,0x00000767,0x000200f9,
  0x0000071d,0x000200f8,0x00000766,0x0004003d,0x00000006,0x00000769,0x0000073e,0x000500ae,
  0x00000062,0x0000076b,0x00000769,0x0000076a,0x0004003d,0x00000006,0x0000076c,0x00000743,
  0x000500ae,0x00000062,0x0000076d,0x0000076c,0x0000076a,0x000500a6,0x00000062,0x0000076e,
  0x0000076b,0x0000076d,0x000300f7,0x00000770,0x00000000,0x000400fa,0x0000076e,0x0000076f,
  0x00000770,0x000200f8,0x0000076f,0x0003003e,0x00000717,0x00000771,0x000200f9,0x0000071c,
  0x000200f8,0x00000770,0x0004003d,0x00000006,0x00000795,0x0000073e,0x00050084,0x00000006,
  0x00000796,0x00000795,0x0000076a,0x0004003d,0x00000006,0x00000797,0x00000743,0x00050080,
  0x00000006,0x00000798,0x00000796,0x00000797,0x0003003e,0x0000079a,0x00000794,0x00050041,
  0x00000007,0x0000079b,0x0000079a,0x00000798,0x0004003d,0x00000006,0x0000079c,0x0000079b,
  0x0003003e,0x00000773,0x0000079c,0x0004003d,0x00000006,0x0000079e,0x00000773,0x000500ae,
  0x00000062,0x0000079f,0x0000079e,0x00000776,0x000300f7,0x000007a2,0x00000000,0x000400fa,
  0x0000079f,0x000007a1,0x000007a5,0x000200f8,0x000007a1,0x0004003d,0x00000006,0x000007a3,
  0x00000773,0x00050082,0x00000006,0x000007a4,0x000007a3,0x00000776,0x0003003e,0x000007a0,
  0x000007a4,0x000200f9,0x000007a2,0x000200f8,0x000007a5,0x0004003d,0x00000006,0x000007a6,
  0x00000773,0x0003003e,0x000007a0,0x000007a6,0x000200f9,0x000007a2,0x000200f8,0x000007a2,
  0x0004003d,0x00000006,0x000007a7,0x000007a0,0x0003003e,0x0000079d,0x000007a7,0x0004003d,
  0x00000006,0x000007a9,0x00000773,0x000500ae,0x00000062,0x000007aa,0x000007a9,0x00000776,
  0x0004003d,0x00000006,0x000007ab,0x00000738,0x0004003d,0x00000006,0x000007ac,0x00000732,
  0x000600a9,0x00000006,0x000007ad,0x000007aa,0x000007ab,0x000007ac,0x0003003e,0x000007a8,
  0x000007ad,0x0004003d,0x00000006,0x000007af,0x00000773,0x000500ae,0x00000062,0x000007b0,
  0x000007af,0x00000776,0x0004003d,0x00000006,0x000007b1,0x00000732,0x0004003d,0x00000006,
  0x000007b2,0x00000738,0x000600a9,0x00000006,0x000007b3,0x000007b0,0x000007b1,0x000007b2,
  0x0003003e,0x000007ae,0x000007b3,0x0004003d,0x00000006,0x000007b4,0x0000079d,0x000500aa,
  0x00000062,0x000007b5,0x000007b4,0x0000006a,0x0004003d,0x00000006,0x000007b6,0x0000079d,
  0x000500aa,0x00000062,0x000007b7,0x000007b6,0x00000079,0x000500a6,0x00000062,0x000007b8,
  0x000007b5,0x000007b7,0x000300f7,0x000007ba,0x00000000,0x000400fa,0x000007b8,0x000007b9,
  0x000007ba,0x000200f8,0x000007b9,0x0003003e,0x00000717,0x00000771,0x000200f9,0x0000071c,
  0x000200f8,0x000007ba,0x0004003d,0x00000006,0x000007be,0x000007a8,0x0003003e,0x000007bd,
  0x000007be,0x00050039,0x00000040,0x000007bf,0x00000043,0x000007bd,0x0003003e,0x000007bc,
  0x000007bf,0x0004003d,0x00000006,0x000007c2,0x000007ae,0x0003003e,0x000007c1,0x000007c2,
  0x00050039,0x00000040,0x000007c3,0x00000043,0x000007c1,0x0003003e,0x000007c0,0x000007c3,
  0x0004003d,0x00000006,0x000007c4,0x0000079d,0x000500aa,0x00000062,0x000007c5,0x000007c4,
  0x00000093,0x000300f7,0x000007c7,0x00000000,0x000400fa,0x000007c5,0x000007c6,0x000007c7,
  0x000200f8,0x000007c6,0x00050041,0x00000007,0x000007c9,0x000007c0,0x00000694,0x0004003d,
  0x00000006,0x000007ca,0x000007c9,0x0003003e,0x000007c8,0x000007ca,0x00050039,0x00000062,
  0x000007cb,0x00000065,0x000007c8,0x000200f9,0x000007c7,0x000200f8,0x000007c7,0x000700f5,
  0x00000062,0x000007cc,0x000007c5,0x000007ba,0x000007cb,0x000007c6,0x000300f7,0x000007ce,
  0x00000000,0x000400fa,0x000007cc,0x000007cd,0x000007ce,0x000200f8,0x000007cd,0x0003003e,
  0x00000717,0x00000771,0x000200f9,0x0000071c,0x000200f8,0x000007ce,0x0003003e,0x000007d0,
  0x00000077,0x0004003d,0x00000006,0x000007d1,0x0000079d,0x000500aa,0x00000062,0x000007d2,
  0x000007d1,0x00000093,0x000300f7,0x000007d4,0x00000000,0x000400fa,0x000007d2,0x000007d3,
  0x000007e3,0x000200f8,0x000007d3,0x00050041,0x00000007,0x000007d6,0x000007c0,0x0000012d,
  0x0004003d,0x00000006,0x000007d7,0x000007d6,0x00050080,0x00000006,0x000007d8,0x000000c5,
  0x000007d7,0x00060041,0x0000007b,0x000007d9,0x0000011f,0x00000075,0x000007d8,0x0004003d,
  0x00000006,0x000007da,0x000007d9,0x0003003e,0x000007d5,0x000007da,0x0004003d,0x00000006,
  0x000007db,0x000007d5,0x00060041,0x0000007b,0x000007dc,0x0000011f,0x00000075,0x000007db,
  0x0004003d,0x00000006,0x000007dd,0x000007dc,0x0004003d,0x00000006,0x000007de,0x000007d5,
  0x00050080,0x00000006,0x000007df,0x000007de,0x000000ca,0x00060041,0x0000007b,0x000007e0,
  0x0000011f,0x00000075,0x000007df,0x0004003d,0x00000006,0x000007e1,0x000007e0,0x00050080,
  0x00000006,0x000007e2,0x000007dd,0x000007e1,0x0003003e,0x000007d0,0x000007e2,0x000200f9,
  0x000007d4,0x000200f8,0x000007e3,0x0004003d,0x00000006,0x000007e4,0x0000079d,0x000500aa,
  0x00000062,0x000007e5,0x000007e4,0x0000055a,0x000300f7,0x000007e7,0x00000000,0x000400fa,
  0x000007e5,0x000007e6,0x000007e7,0x000200f8,0x000007e6,0x0004003d,0x00000006,0x000007e8,
  0x0000007f,0x0003003e,0x000007d0,0x000007e8,0x000200f9,0x000007e7,0x000200f8,0x000007e7,
  0x000200f9,0x000007d4,0x000200f8,0x000007d4,0x0004003d,0x00000006,0x000007e9,0x0000007f,
  0x0004003d,0x00000006,0x000007ea,0x000007d0,0x00050080,0x00000006,0x000007eb,0x000007e9,
  0x000007ea,0x0004003d,0x00000006,0x000007ec,0x00000081,0x000500ac,0x00000062,0x000007ed,
  0x000007eb,0x000007ec,0x000400a8,0x00000062,0x000007ee,0x000007ed,0x000300f7,0x000007f0,
  0x00000000,0x000400fa,0x000007ee,0x000007ef,0x000007f0,0x000200f8,0x000007ef,0x0004003d,
  0x00000006,0x000007f1,0x000000a9,0x0004003d,0x00000006,0x000007f2,0x000007d0,0x00050080,
  0x00000006,0x000007f3,0x000007f1,0x000007f2,0x0004003d,0x00000006,0x000007f4,0x00000081,
  0x000500ac,0x00000062,0x000007f5,0x000007f3,0x000007f4,0x000200f9,0x000007f0,0x000200f8,
  0x000007f0,0x000700f5,0x00000062,0x000007f6,0x000007ed,0x000007d4,0x000007f5,0x000007ef,
  0x000300f7,0x000007f8,0x00000000,0x000400fa,0x000007f6,0x000007f7,0x000007f8,0x000200f8,
  0x000007f7,0x0003003e,0x00000719,0x00000771,0x000200f9,0x0000071c,0x000200f8,0x000007f8,
  0x0004003d,0x00000006,0x000007fa,0x0000072f,0x0003003e,0x000000a9,0x000007fa,0x0004003d,
  0x00000006,0x000007fc,0x0000079d,0x0003003e,0x000007fb,0x000007fc,0x0004003d,0x00000006,
  0x000007fe,0x000007a8,0x0003003e,0x000007fd,0x000007fe,0x0004003d,0x00000040,0x00000800,
  0x000007bc,0x0003003e,0x000007ff,0x00000800,0x0004003d,0x00000006,0x00000802,0x000007ae,
  0x0003003e,0x00000801,0x00000802,0x0004003d,0x00000040,0x00000804,0x000007c0,0x0003003e,
  0x00000803,0x00000804,0x00090039,0x00000002,0x00000805,0x00000060,0x000007fb,0x000007fd,
  0x000007ff,0x00000801,0x00000803,0x000200f9,0x0000071d,0x000200f8,0x0000071d,0x000200f9,
  0x0000071a,0x000200f8,0x0000071c,0x0004003d,0x00000006,0x00000806,0x000000a9,0x00050041,
  0x0000007b,0x00000807,0x000006f5,0x00000075,0x0003003e,0x00000807,0x00000806,0x0004003d,
  0x00000006,0x00000808,0x0000007f,0x00050041,0x0000007b,0x00000809,0x000006f5,0x0000012d,
  0x0003003e,0x00000809,0x00000808,0x0004003d,0x00000006,0x0000080a,0x00000068,0x00050041,
  0x0000007b,0x0000080b,0x000006f5,0x00000694,0x0003003e,0x0000080b,0x0000080a,0x0004003d,
  0x00000006,0x0000080c,0x00000149,0x00050041,0x0000007b,0x0000080d,0x000006f5,0x0000033c,
  0x0003003e,0x0000080d,0x0000080c,0x0004003d,0x00000006,0x0000080e,0x000000fe,0x00050041,
  0x0000007b,0x0000080f,0x000006f5,0x00000343,0x0003003e,0x0000080f,0x0000080e,0x0004003d,
  0x00000006,0x00000810,0x00000103,0x00050041,0x0000007b,0x00000811,0x000006f5,0x00000700,
  0x0003003e,0x00000811,0x00000810,0x0004003d,0x00000006,0x00000812,0x0000010d,0x00050041,
  0x0000007b,0x00000813,0x000006f5,0x00000703,0x0003003e,0x00000813,0x00000812,0x0004003d,
  0x00000006,0x00000814,0x000000c0,0x00050041,0x0000007b,0x00000815,0x000006f5,0x00000706,
  0x0003003e,0x00000815,0x00000814,0x0004003d,0x00000006,0x00000817,0x00000716,0x00050041,
  0x0000007b,0x00000818,0x000006f5,0x00000816,0x0004003d,0x00000006,0x00000819,0x00000818,
  0x00050080,0x00000006,0x0000081a,0x00000819,0x00000817,0x00050041,0x0000007b,0x0000081b,
  0x000006f5,0x00000816,0x0003003e,0x0000081b,0x0000081a,0x0004003d,0x00000006,0x0000081d,
  0x00000086,0x00050041,0x0000007b,0x0000081e,0x000006f5,0x0000081c,0x0003003e,0x0000081e,
  0x0000081d,0x0004003d,0x00000006,0x00000820,0x00000086,0x000500ab,0x00000062,0x00000821,
  0x00000820,0x0000006a,0x000300f7,0x00000824,0x00000000,0x000400fa,0x00000821,0x00000823,
  0x00000825,0x000200f8,0x00000823,0x0003003e,0x00000822,0x000000c5,0x000200f9,0x00000824,
  0x000200f8,0x00000825,0x0004003d,0x00000062,0x00000826,0x00000719,0x000300f7,0x00000829,
  0x00000000,0x000400fa,0x00000826,0x00000828,0x0000082a,0x000200f8,0x00000828,0x0003003e,
  0x00000827,0x000000ca,0x000200f9,0x00000829,0x000200f8,0x0000082a,0x0004003d,0x00000062,
  0x0000082b,0x00000717,0x000400a8,0x00000062,0x0000082c,0x0000082b,0x0004003d,0x00000006,
  0x0000082d,0x00000103,0x000500aa,0x00000062,0x0000082e,0x0000082d,0x0000006a,0x000500a7,
  0x00000062,0x0000082f,0x0000082c,0x0000082e,0x0004003d,0x00000006,0x00000830,0x000000a9,
  0x000500ab,0x00000062,0x00000831,0x00000830,0x0000006a,0x000500a7,0x00000062,0x00000832,
  0x0000082f,0x00000831,0x000600a9,0x00000006,0x00000833,0x00000832,0x00000079,0x0000006a,
  0x0003003e,0x00000827,0x00000833,0x000200f9,0x00000829,0x000200f8,0x00000829,0x0004003d,
  0x00000006,0x00000834,0x00000827,0x0003003e,0x00000822,0x00000834,0x000200f9,0x00000824,
  0x000200f8,0x00000824,0x0004003d,0x00000006,0x00000835,0x00000822,0x00050041,0x0000007b,
  0x00000836,0x000006f5,0x0000081f,0x0003003e,0x00000836,0x00000835,0x000100fd,0x00010038,
  0x00050036,0x00000006,0x0000000c,0x00000000,0x00000008,0x00030037,0x00000007,0x00000009,
  0x00030037,0x00000007,0x0000000a,0x00030037,0x00000007,0x0000000b,0x000200f8,0x0000000d,
  0x0004003b,0x00000007,0x0000006e,0x00000007,0x0004003d,0x00000006,0x00000069,0x00000068,
  0x000500ab,0x00000062,0x0000006b,0x00000069,0x0000006a,0x000300f7,0x0000006d,0x00000000,
  0x000400fa,0x0000006b,0x0000006c,0x0000007e,0x000200f8,0x0000006c,0x0004003d,0x00000006,
  0x0000006f,0x00000068,0x0003003e,0x0000006e,0x0000006f,0x0004003d,0x00000006,0x00000076,
  0x0000006e,0x00050084,0x00000006,0x00000078,0x00000076,0x00000077,0x00050080,0x00000006,
  0x0000007a,0x00000078,0x00000079,0x00060041,0x0000007b,0x0000007c,0x00000073,0x00000075,
  0x0000007a,0x0004003d,0x00000006,0x0000007d,0x0000007c,0x0003003e,0x00000068,0x0000007d,
  0x000200f9,0x0000006d,0x000200f8,0x0000007e,0x0004003d,0x00000006,0x00000080,0x0000007f,
  0x0004003d,0x00000006,0x00000082,0x00000081,0x000500ae,0x00000062,0x00000083,0x00000080,
  0x00000082,0x000300f7,0x00000085,0x00000000,0x000400fa,0x00000083,0x00000084,0x00000085,
  0x000200f8,0x00000084,0x0004003d,0x00000006,0x00000087,0x00000086,0x000500c5,0x00000006,
  0x00000088,0x00000087,0x00000079,0x0003003e,0x00000086,0x00000088,0x000200fe,0x0000006a,
  0x000200f8,0x00000085,0x0004003d,0x00000006,0x0000008a,0x0000007f,0x0003003e,0x0000006e,
  0x0000008a,0x0004003d,0x00000006,0x0000008b,0x0000006e,0x00050080,0x00000006,0x0000008c,
  0x0000008b,0x00000079,0x0003003e,0x0000007f,0x0000008c,0x000200f9,0x0000006d,0x000200f8,
  0x0000006d,0x0004003d,0x00000006,0x0000008d,0x0000006e,0x00050084,0x00000006,0x0000008e,
  0x0000008d,0x00000077,0x0004003d,0x00000006,0x0000008f,0x00000009,0x00060041,0x0000007b,
  0x00000090,0x00000073,0x00000075,0x0000008e,0x0003003e,0x00000090,0x0000008f,0x0004003d,
  0x00000006,0x00000091,0x0000006e,0x00050084,0x00000006,0x00000092,0x00000091,0x00000077,
  0x00050080,0x00000006,0x00000094,0x00000092,0x00000093,0x0004003d,0x00000006,0x00000095,
  0x0000000a,0x00060041,0x0000007b,0x00000096,0x00000073,0x00000075,0x00000094,0x0003003e,
  0x00000096,0x00000095,0x0004003d,0x00000006,0x00000097,0x0000006e,0x00050084,0x00000006,
  0x00000098,0x00000097,0x00000077,0x00050080,0x00000006,0x0000009a,0x00000098,0x00000099,
  0x0004003d,0x00000006,0x0000009b,0x0000000b,0x00060041,0x0000007b,0x0000009c,0x00000073,
  0x00000075,0x0000009a,0x0003003e,0x0000009c,0x0000009b,0x0004003d,0x00000006,0x0000009d,
  0x0000006e,0x000200fe,0x0000009d,0x00010038,0x00050036,0x00000002,0x00000010,0x00000000,
  0x0000000e,0x00030037,0x00000007,0x0000000f,0x000200f8,0x00000011,0x0004003d,0x00000006,
  0x000000a0,0x0000000f,0x00050084,0x00000006,0x000000a1,0x000000a0,0x00000077,0x00050080,
  0x00000006,0x000000a2,0x000000a1,0x00000079,0x0004003d,0x00000006,0x000000a3,0x00000068,
  0x00060041,0x0000007b,0x000000a4,0x00000073,0x00000075,0x000000a2,0x0003003e,0x000000a4,
  0x000000a3,0x0004003d,0x00000006,0x000000a5,0x0000000f,0x00050084,0x00000006,0x000000a6,
  0x000000a5,0x00000077,0x00060041,0x0000007b,0x000000a7,0x00000073,0x00000075,0x000000a6,
  0x0003003e,0x000000a7,0x0000006a,0x0004003d,0x00000006,0x000000a8,0x0000000f,0x0003003e,
  0x00000068,0x000000a8,0x000100fd,0x00010038,0x00050036,0x00000002,0x00000015,0x00000000,
  0x00000012,0x00030037,0x00000007,0x00000013,0x00030037,0x00000007,0x00000014,0x000200f8,
  0x00000016,0x0004003d,0x00000006,0x000000aa,0x000000a9,0x0004003d,0x00000006,0x000000ab,
  0x00000081,0x000500ae,0x00000062,0x000000ac,0x000000aa,0x000000ab,0x000300f7,0x000000ae,
  0x00000000,0x000400fa,0x000000ac,0x000000ad,0x000000ae,0x000200f8,0x000000ad,0x0004003d,
  0x00000006,0x000000af,0x00000086,0x000500c5,0x00000006,0x000000b0,0x000000af,0x00000079,
  0x0003003e,0x00000086,0x000000b0,0x000100fd,0x000200f8,0x000000ae,0x0004003d,0x00000006,
  0x000000b2,0x000000a9,0x00050084,0x00000006,0x000000b3,0x000000b2,0x00000077,0x00050080,
  0x00000006,0x000000b5,0x000000b3,0x000000b4,0x0004003d,0x00000006,0x000000b6,0x00000013,
  0x00060041,0x0000007b,0x000000b7,0x00000073,0x00000075,0x000000b5,0x0003003e,0x000000b7,
  0x000000b6,0x0004003d,0x00000006,0x000000b8,0x000000a9,0x00050084,0x00000006,0x000000b9,
  0x000000b8,0x00000077,0x00050080,0x00000006,0x000000bb,0x000000b9,0x000000ba,0x0004003d,
  0x00000006,0x000000bc,0x00000014,0x00060041,0x0000007b,0x000000bd,0x00000073,0x00000075,
  0x000000bb,0x0003003e,0x000000bd,0x000000bc,0x0004003d,0x00000006,0x000000be,0x000000a9,
  0x00050080,0x00000006,0x000000bf,0x000000be,0x00000079,0x0003003e,0x000000a9,0x000000bf,
  0x0004003d,0x00000006,0x000000c1,0x000000c0,0x0004003d,0x00000006,0x000000c2,0x000000a9,
  0x0007000c,0x00000006,0x000000c3,0x00000001,0x00000029,0x000000c1,0x000000c2,0x0003003e,
  0x000000c0,0x000000c3,0x000100fd,0x00010038,0x00050036,0x00000006,0x00000019,0x00000000,
  0x00000017,0x00030037,0x00000007,0x00000018,0x000200f8,0x0000001a,0x0004003d,0x00000006,
  0x000000c4,0x00000018,0x000500c2,0x00000006,0x000000c6,0x000000c4,0x000000c5,0x00050084,
  0x00000006,0x000000c7,0x000000c6,0x00000077,0x00050080,0x00000006,0x000000c8,0x000000c7,
  0x00000079,0x0004003d,0x00000006,0x000000c9,0x00000018,0x000500c7,0x00000006,0x000000cb,
  0x000000c9,0x000000ca,0x00050080,0x00000006,0x000000cc,0x000000c8,0x000000cb,0x000200fe,
  0x000000cc,0x00010038,0x00050036,0x00000002,0x0000001d,0x00000000,0x00000012,0x00030037,
  0x00000007,0x0000001b,0x00030037,0x00000007,0x0000001c,0x000200f8,0x0000001e,0x0004003b,
  0x00000007,0x000000cf,0x00000007,0x0004003b,0x00000007,0x000000d4,0x00000007,0x0004003b,
  0x00000007,0x000000e4,0x00000007,0x0004003b,0x00000007,0x000000e7,0x00000007,0x0004003b,
  0x00000007,0x000000f9,0x00000007,0x0004003b,0x00000007,0x000000fb,0x00000007,0x0004003d,
  0x00000006,0x000000d0,0x0000001b,0x0003003e,0x000000cf,0x000000d0,0x00050039,0x00000006,
  0x000000d1,0x00000019,0x000000cf,0x0004003d,0x00000006,0x000000d2,0x0000001c,0x00060041,
  0x0000007b,0x000000d3,0x00000073,0x00000075,0x000000d1,0x0003003e,0x000000d3,0x000000d2,
  0x0004003d,0x00000006,0x000000d5,0x0000001c,0x0003003e,0x000000d4,0x000000d5,0x00050039,
  0x00000006,0x000000d6,0x00000019,0x000000d4,0x0004003d,0x00000006,0x000000d7,0x0000001b,
  0x00060041,0x0000007b,0x000000d8,0x00000073,0x00000075,0x000000d6,0x0003003e,0x000000d8,
  0x000000d7,0x0004003d,0x00000006,0x000000d9,0x0000001b,0x000500c7,0x00000006,0x000000da,
  0x000000d9,0x000000ca,0x000500aa,0x00000062,0x000000db,0x000000da,0x0000006a,0x000300f7,
  0x000000dd,0x00000000,0x000400fa,0x000000db,0x000000dc,0x000000dd,0x000200f8,0x000000dc,
  0x0004003d,0x00000006,0x000000de,0x0000001c,0x000500c7,0x00000006,0x000000df,0x000000de,
  0x000000ca,0x000500aa,0x00000062,0x000000e0,0x000000df,0x0000006a,0x000200f9,0x000000dd,
  0x000200f8,0x000000dd,0x000700f5,0x00000062,0x000000e1,0x000000db,0x0000001e,0x000000e0,
  0x000000dc,0x000300f7,0x000000e3,0x00000000,0x000400fa,0x000000e1,0x000000e2,0x000000e3,
  0x000200f8,0x000000e2,0x0004003d,0x00000006,0x000000e5,0x0000001b,0x000500c2,0x00000006,
  0x000000e6,0x000000e5,0x000000c5,0x0003003e,0x000000e4,0x000000e6,0x0004003d,0x00000006,
  0x000000e8,0x0000001c,0x000500c2,0x00000006,0x000000e9,0x000000e8,0x000000c5,0x0003003e,
  0x000000e7,0x000000e9,0x0004003d,0x00000006,0x000000ea,0x000000e4,0x00050084,0x00000006,
  0x000000eb,0x000000ea,0x00000077,0x00060041,0x0000007b,0x000000ec,0x00000073,0x00000075,
  0x000000eb,0x0004003d,0x00000006,0x000000ed,0x000000ec,0x000500ac,0x00000062,0x000000ee,
  0x000000ed,0x000000c5,0x000300f7,0x000000f0,0x00000000,0x000400fa,0x000000ee,0x000000ef,
  0x000000f0,0x000200f8,0x000000ef,0x0004003d,0x00000006,0x000000f1,0x000000e7,0x00050084,
  0x00000006,0x000000f2,0x000000f1,0x00000077,0x00060041,0x0000007b,0x000000f3,0x00000073,
  0x00000075,0x000000f2,0x0004003d,0x00000006,0x000000f4,0x000000f3,0x000500ac,0x00000062,
  0x000000f5,0x000000f4,0x000000c5,0x000200f9,0x000000f0,0x000200f8,0x000000f0,0x000700f5,
  0x00000062,0x000000f6,0x000000ee,0x000000e2,0x000000f5,0x000000ef,0x000300f7,0x000000f8,
  0x00000000,0x000400fa,0x000000f6,0x000000f7,0x000000f8,0x000200f8,0x000000f7,0x0004003d,
  0x00000006,0x000000fa,0x000000e4,0x0003003e,0x000000f9,0x000000fa,0x0004003d,0x00000006,
  0x000000fc,0x000000e7,0x0003003e,0x000000fb,0x000000fc,0x00060039,0x00000002,0x000000fd,
  0x00000015,0x000000f9,0x000000fb,0x000200f9,0x000000f8,0x000200f8,0x000000f8,0x000200f9,
  0x000000e3,0x000200f8,0x000000e3,0x000100fd,0x00010038,0x00050036,0x00000002,0x0000001f,
  0x00000000,0x00000003,0x000200f8,0x00000020,0x0004003d,0x00000006,0x000000ff,0x000000fe,
  0x000500aa,0x00000062,0x00000100,0x000000ff,0x0000006a,0x000300f7,0x00000102,0x00000000,
  0x000400fa,0x00000100,0x00000101,0x00000104,0x000200f8,0x00000101,0x0003003e,0x00000103,
  0x00000079,0x000200f9,0x00000102,0x000200f8,0x00000104,0x0004003d,0x00000006,0x00000105,
  0x000000fe,0x00050082,0x00000006,0x00000106,0x00000105,0x00000079,0x0003003e,0x000000fe,
  0x00000106,0x000200f9,0x00000102,0x000200f8,0x00000102,0x000100fd,0x00010038,0x00050036,
  0x00000002,0x00000023,0x00000000,0x00000012,0x00030037,0x00000007,0x00000021,0x00030037,
  0x00000007,0x00000022,0x000200f8,0x00000024,0x0004003b,0x00000007,0x00000107,0x00000007,
  0x0004003b,0x00000007,0x0000010a,0x00000007,0x0004003d,0x00000006,0x00000108,0x00000021,
  0x0003003e,0x00000107,0x00000108,0x00050039,0x00000002,0x00000109,0x00000010,0x00000107,
  0x0004003d,0x00000006,0x0000010b,0x00000022,0x0003003e,0x0000010a,0x0000010b,0x00050039,
  0x00000002,0x0000010c,0x00000010,0x0000010a,0x000100fd,0x00010038,0x00050036,0x00000002,
  0x00000026,0x00000000,0x0000000e,0x00030037,0x00000007,0x00000025,0x000200f8,0x00000027,
  0x0003003e,0x00000103,0x000000c5,0x0004003d,0x00000006,0x0000010e,0x00000025,0x0003003e,
  0x0000010d,0x0000010e,0x000100fd,0x00010038,0x00050036,0x00000006,0x0000002e,0x00000000,
  0x00000028,0x00030037,0x00000007,0x00000029,0x00030037,0x00000007,0x0000002a,0x00030037,
  0x00000007,0x0000002b,0x00030037,0x00000007,0x0000002c,0x00030037,0x00000007,0x0000002d,
  0x000200f8,0x0000002f,0x0004003d,0x00000006,0x0000010f,0x00000029,0x000500c2,0x00000006,
  0x00000110,0x0000010f,0x000000c5,0x0004003d,0x00000006,0x00000111,0x0000002a,0x000500aa,
  0x00000062,0x00000112,0x00000110,0x00000111,0x000300f7,0x00000114,0x00000000,0x000400fa,
  0x00000112,0x00000113,0x00000114,0x000200f8,0x00000113,0x0004003d,0x00000006,0x00000115,
  0x00000029,0x000500c7,0x00000006,0x00000116,0x00000115,0x000000ca,0x000500aa,0x00000062,
  0x00000117,0x00000116,0x0000006a,0x0004003d,0x00000006,0x00000118,0x0000002b,0x0004003d,
  0x00000006,0x00000119,0x0000002c,0x000600a9,0x00000006,0x0000011a,0x00000117,0x00000118,
  0x00000119,0x000200fe,0x0000011a,0x000200f8,0x00000114,0x0004003d,0x00000006,0x00000120,
  0x0000002d,0x0004003d,0x00000006,0x00000121,0x00000029,0x000500c2,0x00000006,0x00000122,
  0x00000121,0x000000c5,0x00050080,0x00000006,0x00000123,0x00000120,0x00000122,0x00060041,
  0x0000007b,0x00000124,0x0000011f,0x00000075,0x00000123,0x0004003d,0x00000006,0x00000125,
  0x00000124,0x00050084,0x00000006,0x00000126,0x00000125,0x00000093,0x0004003d,0x00000006,
  0x00000127,0x00000029,0x000500c7,0x00000006,0x00000128,0x00000127,0x000000ca,0x00050080,
  0x00000006,0x00000129,0x00000126,0x00000128,0x000200fe,0x00000129,0x00010038,0x00050036,
  0x00000002,0x00000034,0x00000000,0x00000030,0x00030037,0x00000007,0x00000031,0x00030037,
  0x00000007,0x00000032,0x00030037,0x00000007,0x00000033,0x000200f8,0x00000035,0x0004003b,
  0x00000007,0x0000012c,0x00000007,0x0004003b,0x00000007,0x00000130,0x00000007,0x0004003b,
  0x00000007,0x00000135,0x00000007,0x0004003b,0x00000007,0x00000139,0x00000007,0x0004003b,
  0x00000007,0x0000013e,0x00000007,0x0004003b,0x00000007,0x00000143,0x00000007,0x0004003b,
  0x00000007,0x00000148,0x00000007,0x0004003b,0x00000007,0x0000014e,0x00000007,0x0004003b,
  0x00000007,0x0000015c,0x00000007,0x0004003b,0x00000007,0x00000162,0x00000007,0x0004003b,
  0x00000007,0x0000016c,0x00000007,0x0004003b,0x00000007,0x0000017c,0x00000007,0x0004003b,
  0x00000007,0x0000017e,0x00000007,0x0004003b,0x00000007,0x00000180,0x00000007,0x0004003b,
  0x00000007,0x00000187,0x00000007,0x0004003b,0x00000007,0x0000018d,0x00000007,0x0004003b,
  0x00000007,0x00000199,0x00000007,0x0004003b,0x00000007,0x0000019b,0x00000007,0x0004003b,
  0x00000007,0x0000019e,0x00000007,0x0004003b,0x00000007,0x000001a0,0x00000007,0x0004003b,
  0x00000007,0x000001a2,0x00000007,0x0004003b,0x00000007,0x000001a4,0x00000007,0x0004003b,
  0x00000007,0x000001a7,0x00000007,0x0004003b,0x00000007,0x000001aa,0x00000007,0x0004003b,
  0x00000007,0x000001ad,0x00000007,0x0004003b,0x00000007,0x000001af,0x00000007,0x0004003b,
  0x00000007,0x000001b1,0x00000007,0x0004003b,0x00000007,0x000001b3,0x00000007,0x0004003b,
  0x00000007,0x000001b6,0x00000007,0x0004003b,0x00000007,0x000001b8,0x00000007,0x00060041,
  0x0000007b,0x0000012e,0x0000011f,0x00000075,0x0000012d,0x0004003d,0x00000006,0x0000012f,
  0x0000012e,0x0003003e,0x0000012c,0x0000012f,0x0004003d,0x00000006,0x00000131,0x00000031,
  0x00050080,0x00000006,0x00000132,0x000000c5,0x00000131,0x00060041,0x0000007b,0x00000133,
  0x0000011f,0x00000075,0x00000132,0x0004003d,0x00000006,0x00000134,0x00000133,0x0003003e,
  0x00000130,0x00000134,0x0004003d,0x00000006,0x00000136,0x00000130,0x00060041,0x0000007b,
  0x00000137,0x0000011f,0x00000075,0x00000136,0x0004003d,0x00000006,0x00000138,0x00000137,
  0x0003003e,0x00000135,0x00000138,0x0004003d,0x00000006,0x0000013a,0x00000130,0x00050080,
  0x00000006,0x0000013b,0x0000013a,0x00000079,0x00060041,0x0000007b,0x0000013c,0x0000011f,
  0x00000075,0x0000013b,0x0004003d,0x00000006,0x0000013d,0x0000013c,0x0003003e,0x00000139,
  0x0000013d,0x0004003d,0x00000006,0x0000013f,0x00000130,0x00050080,0x00000006,0x00000140,
  0x0000013f,0x000000c5,0x00060041,0x0000007b,0x00000141,0x0000011f,0x00000075,0x00000140,
  0x0004003d,0x00000006,0x00000142,0x00000141,0x0003003e,0x0000013e,0x00000142,0x0004003d,
  0x00000006,0x00000144,0x00000130,0x00050080,0x00000006,0x00000145,0x00000144,0x000000ca,
  0x00060041,0x0000007b,0x00000146,0x0000011f,0x00000075,0x00000145,0x0004003d,0x00000006,
  0x00000147,0x00000146,0x0003003e,0x00000143,0x00000147,0x0004003d,0x00000006,0x0000014a,
  0x00000149,0x0003003e,0x00000148,0x0000014a,0x0004003d,0x00000006,0x0000014b,0x0000013e,
  0x0004003d,0x00000006,0x0000014c,0x00000149,0x00050080,0x00000006,0x0000014d,0x0000014c,
  0x0000014b,0x0003003e,0x00000149,0x0000014d,0x0003003e,0x0000014e,0x0000006a,0x000200f9,
  0x0000014f,0x000200f8,0x0000014f,0x000400f6,0x00000151,0x00000152,0x00000000,0x000200f9,
  0x00000153,0x000200f8,0x00000153,0x0004003d,0x00000006,0x00000154,0x0000014e,0x0004003d,
  0x00000006,0x00000155,0x00000135,0x000500b0,0x00000062,0x00000156,0x00000154,0x00000155,
  0x000400fa,0x00000156,0x00000150,0x00000151,0x000200f8,0x00000150,0x0004003d,0x00000006,
  0x00000157,0x0000014e,0x0004003d,0x00000006,0x00000158,0x00000139,0x000500ab,0x00000062,
  0x00000159,0x00000157,0x00000158,0x000300f7,0x0000015b,0x00000000,0x000400fa,0x00000159,
  0x0000015a,0x0000015b,0x000200f8,0x0000015a,0x0004003d,0x00000006,0x0000015d,0x00000130,
  0x00050080,0x00000006,0x0000015e,0x0000015d,0x00000093,0x0004003d,0x00000006,0x0000015f,
  0x0000014e,0x00050084,0x00000006,0x00000160,0x000000ca,0x0000015f,0x00050080,0x00000006,
  0x00000161,0x0000015e,0x00000160,0x0003003e,0x0000015c,0x00000161,0x0004003d,0x00000006,
  0x00000163,0x0000015c,0x00060041,0x0000007b,0x00000164,0x0000011f,0x00000075,0x00000163,
  0x0004003d,0x00000006,0x00000165,0x00000164,0x0003003e,0x00000162,0x00000165,0x0004003d,
  0x00000006,0x00000166,0x0000012c,0x0004003d,0x00000006,0x00000167,0x0000014e,0x00050080,
  0x00000006,0x00000168,0x00000166,0x00000167,0x0004003d,0x00000006,0x00000169,0x00000162,
  0x000500aa,0x00000062,0x0000016b,0x00000169,0x0000016a,0x000300f7,0x0000016e,0x00000000,
  0x000400fa,0x0000016b,0x0000016d,0x00000175,0x000200f8,0x0000016d,0x0004003d,0x00000006,
  0x0000016f,0x0000015c,0x00050080,0x00000006,0x00000170,0x0000016f,0x00000079,0x00060041,
  0x0000007b,0x00000171,0x0000011f,0x00000075,0x00000170,0x0004003d,0x00000006,0x00000172,
  0x00000171,0x0004003d,0x00000006,0x00000173,0x00000148,0x00050080,0x00000006,0x00000174,
  0x00000172,0x00000173,0x0003003e,0x0000016c,0x00000174,0x000200f9,0x0000016e,0x000200f8,
  0x00000175,0x0004003d,0x00000006,0x00000176,0x0000015c,0x00050080,0x00000006,0x00000177,
  0x00000176,0x00000079,0x00060041,0x0000007b,0x00000178,0x0000011f,0x00000075,0x00000177,
  0x0004003d,0x00000006,0x00000179,0x00000178,0x0003003e,0x0000016c,0x00000179,0x000200f9,
  0x0000016e,0x000200f8,0x0000016e,0x0004003d,0x00000006,0x0000017a,0x0000015c,0x00050080,
  0x00000006,0x0000017b,0x0000017a,0x000000c5,0x0004003d,0x00000006,0x0000017d,0x00000162,
  0x0003003e,0x0000017c,0x0000017d,0x0004003d,0x00000006,0x0000017f,0x0000016c,0x0003003e,
  0x0000017e,0x0000017f,0x00060041,0x0000007b,0x00000181,0x0000011f,0x00000075,0x0000017b,
  0x0004003d,0x00000006,0x00000182,0x00000181,0x0003003e,0x00000180,0x00000182,0x00070039,
  0x00000006,0x00000183,0x0000000c,0x0000017c,0x0000017e,0x00000180,0x00060041,0x0000007b,
  0x00000184,0x0000011f,0x00000075,0x00000168,0x0003003e,0x00000184,0x00000183,0x000200f9,
  0x0000015b,0x000200f8,0x0000015b,0x000200f9,0x00000152,0x000200f8,0x00000152,0x0004003d,
  0x00000006,0x00000185,0x0000014e,0x00050080,0x00000006,0x00000186,0x00000185,0x00000079,
  0x0003003e,0x0000014e,0x00000186,0x000200f9,0x0000014f,0x000200f8,0x00000151,0x0004003d,
  0x00000006,0x00000188,0x00000130,0x00050080,0x00000006,0x00000189,0x00000188,0x00000093,
  0x0004003d,0x00000006,0x0000018a,0x00000135,0x00050084,0x00000006,0x0000018b,0x000000ca,
  0x0000018a,0x00050080,0x00000006,0x0000018c,0x00000189,0x0000018b,0x0003003e,0x00000187,
  0x0000018c,0x0003003e,0x0000018d,0x0000006a,0x000200f9,0x0000018e,0x000200f8,0x0000018e,
  0x000400f6,0x00000190,0x00000191,0x00000000,0x000200f9,0x00000192,0x000200f8,0x00000192,
  0x0004003d,0x00000006,0x00000193,0x0000018d,0x0004003d,0x00000006,0x00000194,0x00000143,
  0x000500b0,0x00000062,0x00000195,0x00000193,0x00000194,0x0004003d,0x00000006,0x00000196,
  0x00000086,0x000500aa,0x00000062,0x00000197,0x00000196,0x0000006a,0x000500a7,0x00000062,
  0x00000198,0x00000195,0x00000197,0x000400fa,0x00000198,0x0000018f,0x00000190,0x000200f8,
  0x0000018f,0x0004003d,0x00000006,0x0000019a,0x00000187,0x00060041,0x0000007b,0x0000019c,
  0x0000011f,0x00000075,0x0000019a,0x0004003d,0x00000006,0x0000019d,0x0000019c,0x0003003e,
  0x0000019b,0x0000019d,0x0004003d,0x00000006,0x0000019f,0x00000139,0x0003003e,0x0000019e,
  0x0000019f,0x0004003d,0x00000006,0x000001a1,0x00000032,0x0003003e,0x000001a0,0x000001a1,
  0x0004003d,0x00000006,0x000001a3,0x00000033,0x0003003e,0x000001a2,0x000001a3,0x0004003d,
  0x00000006,0x000001a5,0x0000012c,0x0003003e,0x000001a4,0x000001a5,0x00090039,0x00000006,
  0x000001a6,0x0000002e,0x0000019b,0x0000019e,0x000001a0,0x000001a2,0x000001a4,0x0003003e,
  0x00000199,0x000001a6,0x0004003d,0x00000006,0x000001a8,0x00000187,0x00050080,0x00000006,
  0x000001a9,0x000001a8,0x00000079,0x00060041,0x0000007b,0x000001ab,0x0000011f,0x00000075,
  0x000001a9,0x0004003d,0x00000006,0x000001ac,0x000001ab,0x0003003e,0x000001aa,0x000001ac,
  0x0004003d,0x00000006,0x000001ae,0x00000139,0x0003003e,0x000001ad,0x000001ae,0x0004003d,
  0x00000006,0x000001b0,0x00000032,0x0003003e,0x000001af,0x000001b0,0x0004003d,0x00000006,
  0x000001b2,0x00000033,0x0003003e,0x000001b1,0x000001b2,0x0004003d,0x00000006,0x000001b4,
  0x0000012c,0x0003003e,0x000001b3,0x000001b4,0x00090039,0x00000006,0x000001b5,0x0000002e,
  0x000001aa,0x000001ad,0x000001af,0x000001b1,0x000001b3,0x0003003e,0x000001a7,0x000001b5,
  0x0004003d,0x00000006,0x000001b7,0x00000199,0x0003003e,0x000001b6,0x000001b7,0x0004003d,
  0x00000006,0x000001b9,0x000001a7,0x0003003e,0x000001b8,0x000001b9,0x00060039,0x00000002,
  0x000001ba,0x0000001d,0x000001b6,0x000001b8,0x000200f9,0x00000191,0x000200f8,0x00000191,
  0x0004003d,0x00000006,0x000001bb,0x0000018d,0x00050080,0x00000006,0x000001bc,0x000001bb,
  0x00000079,0x0003003e,0x0000018d,0x000001bc,0x0004003d,0x00000006,0x000001bd,0x00000187,
  0x00050080,0x00000006,0x000001be,0x000001bd,0x000000c5,0x0003003e,0x00000187,0x000001be,
  0x000200f9,0x0000018e,0x000200f8,0x00000190,0x000100fd,0x00010038,0x00050036,0x00000002,
  0x00000038,0x00000000,0x00000012,0x00030037,0x00000007,0x00000036,0x00030037,0x00000007,
  0x00000037,0x000200f8,0x00000039,0x0004003d,0x00000006,0x000001c0,0x000001bf,0x00050080,
  0x00000006,0x000001c1,0x000001c0,0x000000c5,0x0004003d,0x00000006,0x000001c3,0x000001c2,
  0x000500ac,0x00000062,0x000001c4,0x000001c1,0x000001c3,0x000300f7,0x000001c6,0x00000000,
  0x000400fa,0x000001c4,0x000001c5,0x000001c6,0x000200f8,0x000001c5,0x0004003d,0x00000006,
  0x000001c7,0x00000086,0x000500c5,0x00000006,0x000001c8,0x000001c7,0x000000c5,0x0003003e,
  0x00000086,0x000001c8,0x000100fd,0x000200f8,0x000001c6,0x0004003d,0x00000006,0x000001ce,
  0x000001bf,0x0004003d,0x00000006,0x000001cf,0x00000036,0x00060041,0x0000007b,0x000001d0,
  0x000001cd,0x00000075,0x000001ce,0x0003003e,0x000001d0,0x000001cf,0x0004003d,0x00000006,
  0x000001d1,0x000001bf,0x00050080,0x00000006,0x000001d2,0x000001d1,0x00000079,0x0004003d,
  0x00000006,0x000001d3,0x00000037,0x00060041,0x0000007b,0x000001d4,0x000001cd,0x00000075,
  0x000001d2,0x0003003e,0x000001d4,0x000001d3,0x0004003d,0x00000006,0x000001d5,0x000001bf,
  0x00050080,0x00000006,0x000001d6,0x000001d5,0x000000c5,0x0003003e,0x000001bf,0x000001d6,
  0x000100fd,0x00010038,0x00050036,0x00000002,0x0000003b,0x00000000,0x0000000e,0x00030037,
  0x00000007,0x0000003a,0x000200f8,0x0000003c,0x0004003d,0x00000006,0x000001d8,0x000001d7,
  0x00050080,0x00000006,0x000001d9,0x000001d8,0x00000079,0x0004003d,0x00000006,0x000001db,
  0x000001da,0x000500ac,0x00000062,0x000001dc,0x000001d9,0x000001db,0x000300f7,0x000001de,
  0x00000000,0x000400fa,0x000001dc,0x000001dd,0x000001de,0x000200f8,0x000001dd,0x0004003d,
  0x00000006,0x000001df,0x00000086,0x000500c5,0x00000006,0x000001e0,0x000001df,0x00000093,
  0x0003003e,0x00000086,0x000001e0,0x000100fd,0x000200f8,0x000001de,0x0004003d,0x00000006,
  0x000001e6,0x000001d7,0x0004003d,0x00000006,0x000001e7,0x0000003a,0x00060041,0x0000007b,
  0x000001e8,0x000001e5,0x00000075,0x000001e6,0x0003003e,0x000001e8,0x000001e7,0x0004003d,
  0x00000006,0x000001e9,0x000001d7,0x00050080,0x00000006,0x000001ea,0x000001e9,0x00000079,
  0x0003003e,0x000001d7,0x000001ea,0x000100fd,0x00010038,0x00050036,0x00000002,0x0000003e,
  0x00000000,0x0000000e,0x00030037,0x00000007,0x0000003d,0x000200f8,0x0000003f,0x0004003b,
  0x00000007,0x000001f7,0x00000007,0x0004003b,0x00000007,0x000001fb,0x00000007,0x0004003b,
  0x00000007,0x00000209,0x00000007,0x0004003b,0x00000007,0x0000020c,0x00000007,0x0004003b,
  0x00000007,0x00000211,0x00000007,0x0004003b,0x00000007,0x00000216,0x00000007,0x0004003b,
  0x00000007,0x0000021b,0x00000007,0x0004003b,0x00000007,0x00000222,0x00000007,0x0004003b,
  0x00000007,0x00000223,0x00000007,0x0004003b,0x00000007,0x00000224,0x00000007,0x0004003b,
  0x00000007,0x00000225,0x00000007,0x0004003b,0x00000007,0x00000227,0x00000007,0x0004003b,
  0x00000007,0x00000228,0x00000007,0x0004003b,0x00000007,0x00000229,0x00000007,0x0004003b,
  0x00000007,0x0000022a,0x00000007,0x0004003b,0x00000007,0x0000022f,0x00000007,0x0004003b,
  0x00000007,0x00000230,0x00000007,0x0004003b,0x00000007,0x00000236,0x00000007,0x0004003b,
  0x00000007,0x00000237,0x00000007,0x0004003b,0x00000007,0x0000023d,0x00000007,0x0004003b,
  0x00000007,0x0000023e,0x00000007,0x0004003b,0x00000007,0x00000244,0x00000007,0x0004003b,
  0x00000007,0x00000245,0x00000007,0x0004003b,0x00000007,0x0000024a,0x00000007,0x0004003b,
  0x00000007,0x0000024e,0x00000007,0x0004003b,0x00000007,0x00000251,0x00000007,0x0004003b,
  0x00000007,0x00000255,0x00000007,0x0004003b,0x00000007,0x00000258,0x00000007,0x0004003b,
  0x0000025d,0x0000025e,0x00000007,0x0004003b,0x00000007,0x0000027c,0x00000007,0x0004003b,
  0x00000007,0x00000282,0x00000007,0x0004003b,0x00000007,0x00000288,0x00000007,0x0004003b,
  0x00000007,0x0000028b,0x00000007,0x0004003b,0x00000007,0x0000028c,0x00000007,0x0004003b,
  0x00000007,0x0000028e,0x00000007,0x0004003b,0x00000007,0x00000290,0x00000007,0x0004003b,
  0x00000007,0x00000293,0x00000007,0x0004003b,0x00000007,0x00000294,0x00000007,0x0004003b,
  0x00000007,0x00000296,0x00000007,0x0004003b,0x00000007,0x00000298,0x00000007,0x0004003b,
  0x00000007,0x0000029d,0x00000007,0x0004003b,0x00000007,0x000002a1,0x00000007,0x0004003b,
  0x00000007,0x000002b2,0x00000007,0x0004003b,0x00000007,0x000002b5,0x00000007,0x0004003b,
  0x00000007,0x000002bd,0x00000007,0x0004003b,0x00000007,0x000002c0,0x00000007,0x0004003b,
  0x00000007,0x000002ca,0x00000007,0x0004003b,0x00000007,0x000002d0,0x00000007,0x0004003b,
  0x00000007,0x000002d6,0x00000007,0x0004003b,0x00000007,0x000002d9,0x00000007,0x0004003b,
  0x00000007,0x000002da,0x00000007,0x0004003b,0x00000007,0x000002dc,0x00000007,0x0004003b,
  0x00000007,0x000002de,0x00000007,0x0004003b,0x00000007,0x000002e1,0x00000007,0x0004003b,
  0x00000007,0x000002e3,0x00000007,0x0004003b,0x00000007,0x000002e7,0x00000007,0x0004003b,
  0x00000007,0x000002e8,0x00000007,0x0004003b,0x00000007,0x000002e9,0x00000007,0x0004003b,
  0x00000007,0x000002eb,0x00000007,0x0004003b,0x00000007,0x000002ef,0x00000007,0x0004003b,
  0x00000007,0x000002f0,0x00000007,0x0004003b,0x00000007,0x000002f6,0x00000007,0x0004003b,
  0x00000007,0x000002fb,0x00000007,0x000200f9,0x000001eb,0x000200f8,0x000001eb,0x000400f6,
  0x000001ed,0x000001ee,0x00000000,0x000200f9,0x000001ef,0x000200f8,0x000001ef,0x0004003d,
  0x00000006,0x000001f0,0x000001bf,0x000500ac,0x00000062,0x000001f1,0x000001f0,0x0000006a,
  0x0004003d,0x00000006,0x000001f2,0x00000086,0x000500aa,0x00000062,0x000001f3,0x000001f2,
  0x0000006a,0x000500a7,0x00000062,0x000001f4,0x000001f1,0x000001f3,0x000400fa,0x000001f4,
  0x000001ec,0x000001ed,0x000200f8,0x000001ec,0x0004003d,0x00000006,0x000001f5,0x000001bf,
  0x00050082,0x00000006,0x000001f6,0x000001f5,0x000000c5,0x0003003e,0x000001bf,0x000001f6,
  0x0004003d,0x00000006,0x000001f8,0x000001bf,0x00060041,0x0000007b,0x000001f9,0x000001cd,
  0x00000075,0x000001f8,0x0004003d,0x00000006,0x000001fa,0x000001f9,0x0003003e,0x000001f7,
  0x000001fa,0x0004003d,0x00000006,0x000001fc,0x000001bf,0x00050080,0x00000006,0x000001fd,
  0x000001fc,0x00000079,0x00060041,0x0000007b,0x000001fe,0x000001cd,0x00000075,0x000001fd,
  0x0004003d,0x00000006,0x000001ff,0x000001fe,0x0003003e,0x000001fb,0x000001ff,0x0004003d,
  0x00000006,0x00000200,0x000001f7,0x000500aa,0x00000062,0x00000202,0x00000200,0x00000201,
  0x000300f7,0x00000204,0x00000000,0x000400fa,0x00000202,0x00000203,0x00000204,0x000200f8,
  0x00000203,0x0004003d,0x00000006,0x00000205,0x000001d7,0x000500b0,0x00000062,0x00000206,
  0x00000205,0x00000093,0x000300f7,0x00000208,0x00000000,0x000400fa,0x00000206,0x00000207,
  0x00000208,0x000200f8,0x00000207,0x0003003e,0x00000209,0x00000079,0x00050039,0x00000002,
  0x0000020a,0x00000026,0x00000209,0x0003003e,0x000001bf,0x0000006a,0x000100fd,0x000200f8,
  0x00000208,0x0004003d,0x00000006,0x0000020d,0x000001d7,0x00050082,0x00000006,0x0000020e,
  0x0000020d,0x00000079,0x00060041,0x0000007b,0x0000020f,0x000001e5,0x00000075,0x0000020e,
  0x0004003d,0x00000006,0x00000210,0x0000020f,0x0003003e,0x0000020c,0x00000210,0x0004003d,
  0x00000006,0x00000212,0x000001d7,0x00050082,0x00000006,0x00000213,0x00000212,0x000000c5,
  0x00060041,0x0000007b,0x00000214,0x000001e5,0x00000075,0x00000213,0x0004003d,0x00000006,
  0x00000215,0x00000214,0x0003003e,0x00000211,0x00000215,0x0004003d,0x00000006,0x00000217,
  0x000001d7,0x00050082,0x00000006,0x00000218,0x00000217,0x000000ca,0x00060041,0x0000007b,
  0x00000219,0x000001e5,0x00000075,0x00000218,0x0004003d,0x00000006,0x0000021a,0x00000219,
  0x0003003e,0x00000216,0x0000021a,0x0004003d,0x00000006,0x0000021c,0x000001d7,0x00050082,
  0x00000006,0x0000021d,0x0000021c,0x00000093,0x00060041,0x0000007b,0x0000021e,0x000001e5,
  0x00000075,0x0000021d,0x0004003d,0x00000006,0x0000021f,0x0000021e,0x0003003e,0x0000021b,
  0x0000021f,0x0004003d,0x00000006,0x00000220,0x000001d7,0x00050082,0x00000006,0x00000221,
  0x00000220,0x00000093,0x0003003e,0x000001d7,0x00000221,0x0003003e,0x00000223,0x00000077,
  0x0003003e,0x00000224,0x0000006a,0x0003003e,0x00000225,0x0000006a,0x00070039,0x00000006,
  0x00000226,0x0000000c,0x00000223,0x00000224,0x00000225,0x0003003e,0x00000222,0x00000226,
  0x0003003e,0x00000228,0x00000077,0x0003003e,0x00000229,0x0000006a,0x0003003e,0x0000022a,
  0x0000006a,0x00070039,0x00000006,0x0000022b,0x0000000c,0x00000228,0x00000229,0x0000022a,
  0x0003003e,0x00000227,0x0000022b,0x0004003d,0x00000006,0x0000022c,0x00000222,0x00050084,
  0x00000006,0x0000022d,0x0000022c,0x00000093,0x00050080,0x00000006,0x0000022e,0x0000022d,
  0x00000079,0x0003003e,0x0000022f,0x0000022e,0x0004003d,0x00000006,0x00000231,0x00000216,
  0x0003003e,0x00000230,0x00000231,0x00060039,0x00000002,0x00000232,0x0000001d,0x0000022f,
  0x00000230,0x0004003d,0x00000006,0x00000233,0x00000222,0x00050084,0x00000006,0x00000234,
  0x00000233,0x00000093,0x00050080,0x00000006,0x00000235,0x00000234,0x000000c5,0x0003003e,
  0x00000236,0x00000235,0x0004003d,0x00000006,0x00000238,0x0000020c,0x0003003e,0x00000237,
  0x00000238,0x00060039,0x00000002,0x00000239,0x0000001d,0x00000236,0x00000237,0x0004003d,
  0x00000006,0x0000023a,0x00000227,0x00050084,0x00000006,0x0000023b,0x0000023a,0x00000093,
  0x00050080,0x00000006,0x0000023c,0x0000023b,0x00000079,0x0003003e,0x0000023d,0x0000023c,
  0x0004003d,0x00000006,0x0000023f,0x0000021b,0x0003003e,0x0000023e,0x0000023f,0x00060039,
  0x00000002,0x00000240,0x0000001d,0x0000023d,0x0000023e,0x0004003d,0x00000006,0x00000241,
  0x00000227,0x00050084,0x00000006,0x00000242,0x00000241,0x00000093,0x00050080,0x00000006,
  0x00000243,0x00000242,0x000000c5,0x0003003e,0x00000244,0x00000243,0x0004003d,0x00000006,
  0x00000246,0x00000211,0x0003003e,0x00000245,0x00000246,0x00060039,0x00000002,0x00000247,
  0x0000001d,0x00000244,0x00000245,0x0004003d,0x00000006,0x00000248,0x00000227,0x00050084,
  0x00000006,0x00000249,0x00000248,0x00000093,0x0003003e,0x0000024a,0x00000249,0x00050039,
  0x00000002,0x0000024b,0x0000003b,0x0000024a,0x0004003d,0x00000006,0x0000024c,0x00000222,
  0x00050084,0x00000006,0x0000024d,0x0000024c,0x00000093,0x0003003e,0x0000024e,0x0000024d,
  0x00050039,0x00000002,0x0000024f,0x0000003b,0x0000024e,0x000200f9,0x000001ee,0x000200f8,
  0x00000204,0x0004003d,0x00000006,0x00000252,0x000001f7,0x00060041,0x0000007b,0x00000253,
  0x0000011f,0x00000075,0x00000252,0x0004003d,0x00000006,0x00000254,0x00000253,0x0003003e,
  0x00000251,0x00000254,0x0004003d,0x00000006,0x00000256,0x000001fb,0x000500c2,0x00000006,
  0x00000257,0x00000256,0x000000c5,0x0003003e,0x00000255,0x00000257,0x0004003d,0x00000006,
  0x00000259,0x00000255,0x00050084,0x00000006,0x0000025a,0x00000259,0x00000077,0x00060041,
  0x0000007b,0x0000025b,0x00000073,0x00000075,0x0000025a,0x0004003d,0x00000006,0x0000025c,
  0x0000025b,0x0003003e,0x00000258,0x0000025c,0x0004003d,0x00000006,0x0000025f,0x000001fb,
  0x000500c7,0x00000006,0x00000260,0x0000025f,0x000000ca,0x000500aa,0x00000062,0x00000261,
  0x00000260,0x0000006a,0x0003003e,0x0000025e,0x00000261,0x0004003d,0x00000062,0x00000262,
  0x0000025e,0x000300f7,0x00000264,0x00000000,0x000400fa,0x00000262,0x00000263,0x00000264,
  0x000200f8,0x00000263,0x0004003d,0x00000006,0x00000265,0x00000258,0x000500aa,0x00000062,
  0x00000266,0x00000265,0x000000b4,0x000400a8,0x00000062,0x00000267,0x00000266,0x000300f7,
  0x00000269,0x00000000,0x000400fa,0x00000267,0x00000268,0x00000269,0x000200f8,0x00000268,
  0x0004003d,0x00000006,0x0000026a,0x00000251,0x000500aa,0x00000062,0x0000026b,0x0000026a,
  0x00000079,0x0004003d,0x00000006,0x0000026c,0x00000258,0x000500aa,0x00000062,0x0000026d,
  0x0000026c,0x00000093,0x000500a7,0x00000062,0x0000026e,0x0000026b,0x0000026d,0x000200f9,
  0x00000269,0x000200f8,0x00000269,0x000700f5,0x00000062,0x0000026f,0x00000266,0x00000263,
  0x0000026e,0x00000268,0x000400a8,0x00000062,0x00000270,0x0000026f,0x000300f7,0x00000272,
  0x00000000,0x000400fa,0x00000270,0x00000271,0x00000272,0x000200f8,0x00000271,0x0004003d,
  0x00000006,0x00000273,0x00000251,0x000500aa,0x00000062,0x00000274,0x00000273,0x000000c5,
  0x0004003d,0x00000006,0x00000275,0x00000258,0x000500aa,0x00000062,0x00000276,0x00000275,
  0x000000ba,0x000500a7,0x00000062,0x00000277,0x00000274,0x00000276,0x000200f9,0x00000272,
  0x000200f8,0x00000272,0x000700f5,0x00000062,0x00000278,0x0000026f,0x00000269,0x00000277,
  0x00000271,0x000200f9,0x00000264,0x000200f8,0x00000264,0x000700f5,0x00000062,0x00000279,
  0x00000262,0x00000204,0x00000278,0x00000272,0x000300f7,0x0000027b,0x00000000,0x000400fa,
  0x00000279,0x0000027a,0x000002a3,0x000200f8,0x0000027a,0x0004003d,0x00000006,0x0000027d,
  0x00000255,0x00050084,0x00000006,0x0000027e,0x0000027d,0x00000077,0x00050080,0x00000006,
  0x0000027f,0x0000027e,0x00000093,0x00060041,0x0000007b,0x00000280,0x00000073,0x00000075,
  0x0000027f,0x0004003d,0x00000006,0x00000281,0x00000280,0x0003003e,0x0000027c,0x00000281,
  0x0004003d,0x00000006,0x00000283,0x00000255,0x00050084,0x00000006,0x00000284,0x00000283,
  0x00000077,0x00050080,0x00000006,0x00000285,0x00000284,0x00000099,0x00060041,0x0000007b,
  0x00000286,0x00000073,0x00000075,0x00000285,0x0004003d,0x00000006,0x00000287,0x00000286,
  0x0003003e,0x00000282,0x00000287,0x0004003d,0x00000006,0x00000289,0x00000255,0x0003003e,
  0x00000288,0x00000289,0x00050039,0x00000002,0x0000028a,0x00000010,0x00000288,0x0004003d,
  0x00000006,0x0000028d,0x00000258,0x0003003e,0x0000028c,0x0000028d,0x0004003d,0x00000006,
  0x0000028f,0x0000027c,0x0003003e,0x0000028e,0x0000028f,0x0004003d,0x00000006,0x00000291,
  0x00000282,0x0003003e,0x00000290,0x00000291,0x00070039,0x00000006,0x00000292,0x0000000c,
  0x0000028c,0x0000028e,0x00000290,0x0003003e,0x0000028b,0x00000292,0x0004003d,0x00000006,
  0x00000295,0x00000258,0x0003003e,0x00000294,0x00000295,0x0004003d,0x00000006,0x00000297,
  0x0000027c,0x0003003e,0x00000296,0x00000297,0x0004003d,0x00000006,0x00000299,0x00000282,
  0x0003003e,0x00000298,0x00000299,0x00070039,0x00000006,0x0000029a,0x0000000c,0x00000294,
  0x00000296,0x00000298,0x0003003e,0x00000293,0x0000029a,0x0004003d,0x00000006,0x0000029b,
  0x00000293,0x00050084,0x00000006,0x0000029c,0x0000029b,0x00000093,0x0003003e,0x0000029d,
  0x0000029c,0x00050039,0x00000002,0x0000029e,0x0000003b,0x0000029d,0x0004003d,0x00000006,
  0x0000029f,0x0000028b,0x00050084,0x00000006,0x000002a0,0x0000029f,0x00000093,0x0003003e,
  0x000002a1,0x000002a0,0x00050039,0x00000002,0x000002a2,0x0000003b,0x000002a1,0x000200f9,
  0x0000027b,0x000200f8,0x000002a3,0x0004003d,0x00000062,0x000002a4,0x0000025e,0x0004003d,
  0x00000006,0x000002a5,0x00000258,0x000500aa,0x00000062,0x000002a6,0x000002a5,0x00000077,
  0x000500a7,0x00000062,0x000002a7,0x000002a4,0x000002a6,0x000300f7,0x000002a9,0x00000000,
  0x000400fa,0x000002a7,0x000002a8,0x000002a9,0x000200f8,0x000002a8,0x0004003d,0x00000006,
  0x000002aa,0x00000251,0x000500aa,0x00000062,0x000002ab,0x000002aa,0x00000079,0x0004003d,
  0x00000006,0x000002ac,0x00000251,0x000500aa,0x00000062,0x000002ad,0x000002ac,0x00000093,
  0x000500a6,0x00000062,0x000002ae,0x000002ab,0x000002ad,0x000200f9,0x000002a9,0x000200f8,
  0x000002a9,0x000700f5,0x00000062,0x000002af,0x000002a7,0x000002a3,0x000002ae,0x000002a8,
  0x000300f7,0x000002b1,0x00000000,0x000400fa,0x000002af,0x000002b0,0x000002e6,0x000200f8,
  0x000002b0,0x0004003d,0x00000006,0x000002b3,0x00000251,0x000500aa,0x00000062,0x000002b4,
  0x000002b3,0x00000079,0x000300f7,0x000002b7,0x00000000,0x000400fa,0x000002b4,0x000002b6,
  0x000002b9,0x000200f8,0x000002b6,0x0004003d,0x00000006,0x000002b8,0x000001f7,0x0003003e,
  0x000002b5,0x000002b8,0x000200f9,0x000002b7,0x000200f8,0x000002b9,0x0004003d,0x00000006,
  0x000002ba,0x000001f7,0x00050080,0x00000006,0x000002bb,0x000002ba,0x000000c5,0x0003003e,
  0x000002b5,0x000002bb,0x000200f9,0x000002b7,0x000200f8,0x000002b7,0x0004003d,0x00000006,
  0x000002bc,0x000002b5,0x0003003e,0x000002b2,0x000002bc,0x0004003d,0x00000006,0x000002be,
  0x00000251,0x000500aa,0x00000062,0x000002bf,0x000002be,0x00000079,0x000300f7,0x000002c2,
  0x00000000,0x000400fa,0x000002bf,0x000002c1,0x000002c4,0x000200f8,0x000002c1,0x0004003d,
  0x00000006,0x000002c3,0x000001f7,0x0003003e,0x000002c0,0x000002c3,0x000200f9,0x000002c2,
  0x000200f8,0x000002c4,0x0004003d,0x00000006,0x000002c5,0x000001f7,0x00050080,0x00000006,
  0x000002c6,0x000002c5,0x00000079,0x00060041,0x0000007b,0x000002c7,0x0000011f,0x00000075,
  0x000002c6,0x0004003d,0x00000006,0x000002c8,0x000002c7,0x0003003e,0x000002c0,0x000002c8,
  0x000200f9,0x000002c2,0x000200f8,0x000002c2,0x0004003d,0x00000006,0x000002c9,0x000002c0,
  0x0003003e,0x000002bd,0x000002c9,0x0004003d,0x00000006,0x000002cb,0x00000255,0x00050084,
  0x00000006,0x000002cc,0x000002cb,0x00000077,0x00050080,0x00000006,0x000002cd,0x000002cc,
  0x000000c5,0x00060041,0x0000007b,0x000002ce,0x00000073,0x00000075,0x000002cd,0x0004003d,
  0x00000006,0x000002cf,0x000002ce,0x0003003e,0x000002ca,0x000002cf,0x0004003d,0x00000006,
  0x000002d1,0x00000255,0x00050084,0x00000006,0x000002d2,0x000002d1,0x00000077,0x00050080,
  0x00000006,0x000002d3,0x000002d2,0x000000ca,0x00060041,0x0000007b,0x000002d4,0x00000073,
  0x00000075,0x000002d3,0x0004003d,0x00000006,0x000002d5,0x000002d4,0x0003003e,0x000002d0,
  0x000002d5,0x0004003d,0x00000006,0x000002d7,0x00000255,0x0003003e,0x000002d6,0x000002d7,
  0x00050039,0x00000002,0x000002d8,0x00000010,0x000002d6,0x0003003e,0x000002d9,0x00000201,
  0x0003003e,0x000002da,0x0000006a,0x00060039,0x00000002,0x000002db,0x00000038,0x000002d9,
  0x000002da,0x0004003d,0x00000006,0x000002dd,0x000002bd,0x0003003e,0x000002dc,0x000002dd,
  0x0004003d,0x00000006,0x000002df,0x000002d0,0x0003003e,0x000002de,0x000002df,0x00060039,
  0x00000002,0x000002e0,0x00000038,0x000002dc,0x000002de,0x0004003d,0x00000006,0x000002e2,
  0x000002b2,0x0003003e,0x000002e1,0x000002e2,0x0004003d,0x00000006,0x000002e4,0x000002ca,
  0x0003003e,0x000002e3,0x000002e4,0x00060039,0x00000002,0x000002e5,0x00000038,0x000002e1,
  0x000002e3,0x000200f9,0x000002b1,0x000200f8,0x000002e6,0x0003003e,0x000002e8,0x0000016a,
  0x0004003d,0x00000006,0x000002ea,0x0000003d,0x0003003e,0x000002e9,0x000002ea,0x0003003e,
  0x000002eb,0x0000006a,0x00070039,0x00000006,0x000002ec,0x0000000c,0x000002e8,0x000002e9,
  0x000002eb,0x0003003e,0x000002e7,0x000002ec,0x0004003d,0x00000006,0x000002ed,0x000002e7,
  0x00050084,0x00000006,0x000002ee,0x000002ed,0x00000093,0x0003003e,0x000002ef,0x000002ee,
  0x0004003d,0x00000006,0x000002f1,0x000001fb,0x0003003e,0x000002f0,0x000002f1,0x00060039,
  0x00000002,0x000002f2,0x0000001d,0x000002ef,0x000002f0,0x0004003d,0x00000006,0x000002f3,
  0x000002e7,0x00050084,0x00000006,0x000002f4,0x000002f3,0x00000093,0x00050080,0x00000006,
  0x000002f5,0x000002f4,0x000000c5,0x0003003e,0x000002f6,0x000002f5,0x00050039,0x00000002,
  0x000002f7,0x0000003b,0x000002f6,0x0004003d,0x00000006,0x000002f8,0x000002e7,0x00050084,
  0x00000006,0x000002f9,0x000002f8,0x00000093,0x00050080,0x00000006,0x000002fa,0x000002f9,
  0x00000079,0x0003003e,0x000002fb,0x000002fa,0x00050039,0x00000002,0x000002fc,0x0000003b,
  0x000002fb,0x000200f9,0x000002b1,0x000200f8,0x000002b1,0x000200f9,0x0000027b,0x000200f8,
  0x0000027b,0x000200f9,0x000001ee,0x000200f8,0x000001ee,0x000200f9,0x000001eb,0x000200f8,
  0x000001ed,0x000100fd,0x00010038,0x00050036,0x00000040,0x00000043,0x00000000,0x00000041,
  0x00030037,0x00000007,0x00000042,0x000200f8,0x00000044,0x0004003d,0x00000006,0x000002fd,
  0x00000042,0x00050084,0x00000006,0x000002fe,0x000002fd,0x00000077,0x00060041,0x0000007b,
  0x000002ff,0x00000073,0x00000075,0x000002fe,0x0004003d,0x00000006,0x00000300,0x000002ff,
  0x0004003d,0x00000006,0x00000301,0x00000042,0x00050084,0x00000006,0x00000302,0x00000301,
  0x00000077,0x00050080,0x00000006,0x00000303,0x00000302,0x00000093,0x00060041,0x0000007b,
  0x00000304,0x00000073,0x00000075,0x00000303,0x0004003d,0x00000006,0x00000305,0x00000304,
  0x0004003d,0x00000006,0x00000306,0x00000042,0x00050084,0x00000006,0x00000307,0x00000306,
  0x00000077,0x00050080,0x00000006,0x00000308,0x00000307,0x00000099,0x00060041,0x0000007b,
  0x00000309,0x00000073,0x00000075,0x00000308,0x0004003d,0x00000006,0x0000030a,0x00000309,
  0x0004003d,0x00000006,0x0000030b,0x00000042,0x00050084,0x00000006,0x0000030c,0x0000030b,
  0x00000077,0x00050080,0x00000006,0x0000030d,0x0000030c,0x000000c5,0x00060041,0x0000007b,
  0x0000030e,0x00000073,0x00000075,0x0000030d,0x0004003d,0x00000006,0x0000030f,0x0000030e,
  0x0004003d,0x00000006,0x00000310,0x00000042,0x00050084,0x00000006,0x00000311,0x00000310,
  0x00000077,0x00050080,0x00000006,0x00000312,0x00000311,0x000000ca,0x00060041,0x0000007b,
  0x00000313,0x00000073,0x00000075,0x00000312,0x0004003d,0x00000006,0x00000314,0x00000313,
  0x00080050,0x00000040,0x00000315,0x00000300,0x00000305,0x0000030a,0x0000030f,0x00000314,
  0x000200fe,0x00000315,0x00010038,0x00050036,0x00000002,0x0000004b,0x00000000,0x00000046,
  0x00030037,0x00000007,0x00000047,0x00030037,0x00000007,0x00000048,0x00030037,0x00000045,
  0x00000049,0x00030037,0x00000007,0x0000004a,0x000200f8,0x0000004c,0x0004003b,0x00000007,
  0x00000319,0x00000007,0x0004003b,0x00000007,0x0000031e,0x00000007,0x0004003b,0x00000007,
  0x00000320,0x00000007,0x0004003b,0x00000007,0x00000322,0x00000007,0x0004003b,0x00000007,
  0x0000032f,0x00000007,0x0004003b,0x00000007,0x00000332,0x00000007,0x0004003b,0x00000007,
  0x00000337,0x00000007,0x0004003b,0x00000007,0x0000033d,0x00000007,0x0004003b,0x00000007,
  0x0000033f,0x00000007,0x0004003b,0x00000007,0x00000344,0x00000007,0x0004003b,0x00000007,
  0x00000346,0x00000007,0x00040039,0x00000002,0x00000318,0x0000001f,0x0004003d,0x00000006,
  0x0000031a,0x00000048,0x0003003e,0x00000319,0x0000031a,0x00050039,0x00000002,0x0000031b,
  0x00000010,0x00000319,0x0003003e,0x000001bf,0x0000006a,0x0003003e,0x000001d7,0x0000006a,
  0x0004003d,0x00000006,0x0000031c,0x0000004a,0x00050084,0x00000006,0x0000031d,0x0000031c,
  0x00000093,0x0004003d,0x00000006,0x0000031f,0x00000047,0x0003003e,0x0000031e,0x0000031f,
  0x0003003e,0x00000320,0x0000031d,0x00060039,0x00000002,0x00000321,0x00000038,0x0000031e,
  0x00000320,0x00050041,0x00000007,0x00000323,0x00000049,0x0000012d,0x0004003d,0x00000006,
  0x00000324,0x00000323,0x0003003e,0x00000322,0x00000324,0x00050039,0x00000002,0x00000325,
  0x0000003e,0x00000322,0x0004003d,0x00000006,0x00000326,0x00000086,0x000500ab,0x00000062,
  0x00000327,0x00000326,0x0000006a,0x000300f7,0x00000329,0x00000000,0x000400fa,0x00000327,
  0x00000328,0x00000329,0x000200f8,0x00000328,0x000100fd,0x000200f8,0x00000329,0x0004003d,
  0x00000006,0x0000032b,0x000001d7,0x000500b0,0x00000062,0x0000032c,0x0000032b,0x000000c5,
  0x000300f7,0x0000032e,0x00000000,0x000400fa,0x0000032c,0x0000032d,0x0000032e,0x000200f8,
  0x0000032d,0x0003003e,0x0000032f,0x000000c5,0x00050039,0x00000002,0x00000330,0x00000026,
  0x0000032f,0x000100fd,0x000200f8,0x0000032e,0x0004003d,0x00000006,0x00000333,0x000001d7,
  0x00050082,0x00000006,0x00000334,0x00000333,0x00000079,0x00060041,0x0000007b,0x00000335,
  0x000001e5,0x00000075,0x00000334,0x0004003d,0x00000006,0x00000336,0x00000335,0x0003003e,
  0x00000332,0x00000336,0x0004003d,0x00000006,0x00000338,0x000001d7,0x00050082,0x00000006,
  0x00000339,0x00000338,0x000000c5,0x00060041,0x0000007b,0x0000033a,0x000001e5,0x00000075,
  0x00000339,0x0004003d,0x00000006,0x0000033b,0x0000033a,0x0003003e,0x00000337,0x0000033b,
  0x0004003d,0x00000006,0x0000033e,0x00000332,0x0003003e,0x0000033d,0x0000033e,0x00050041,
  0x00000007,0x00000340,0x00000049,0x0000033c,0x0004003d,0x00000006,0x00000341,0x00000340,
  0x0003003e,0x0000033f,0x00000341,0x00060039,0x00000002,0x00000342,0x0000001d,0x0000033d,
  0x0000033f,0x0004003d,0x00000006,0x00000345,0x00000337,0x0003003e,0x00000344,0x00000345,
  0x00050041,0x00000007,0x00000347,0x00000049,0x00000343,0x0004003d,0x00000006,0x00000348,
  0x00000347,0x0003003e,0x00000346,0x00000348,0x00060039,0x00000002,0x00000349,0x0000001d,
  0x00000344,0x00000346,0x000100fd,0x00010038,0x00050036,0x00000006,0x0000004e,0x00000000,
  0x00000017,0x00030037,0x00000007,0x0000004d,0x000200f8,0x0000004f,0x0004003b,0x00000007,
  0x0000034c,0x00000007,0x0004003b,0x00000007,0x0000034f,0x00000007,0x0004003b,0x00000007,
  0x00000350,0x00000007,0x0004003b,0x00000007,0x00000351,0x00000007,0x0004003b,0x00000007,
  0x00000354,0x00000007,0x0004003b,0x00000007,0x00000355,0x00000007,0x0004003b,0x00000007,
  0x00000357,0x00000007,0x0004003d,0x00000006,0x0000034a,0x0000004d,0x000500aa,0x00000062,
  0x0000034b,0x0000034a,0x0000006a,0x000300f7,0x0000034e,0x00000000,0x000400fa,0x0000034b,
  0x0000034d,0x00000353,0x000200f8,0x0000034d,0x0003003e,0x0000034f,0x00000093,0x0003003e,
  0x00000350,0x0000006a,0x0003003e,0x00000351,0x0000006a,0x00070039,0x00000006,0x00000352,
  0x0000000c,0x0000034f,0x00000350,0x00000351,0x0003003e,0x0000034c,0x00000352,0x000200f9,
  0x0000034e,0x000200f8,0x00000353,0x0003003e,0x00000354,0x000000b4,0x0004003d,0x00000006,
  0x00000356,0x0000004d,0x0003003e,0x00000355,0x00000356,0x0003003e,0x00000357,0x0000006a,
  0x00070039,0x00000006,0x00000358,0x0000000c,0x00000354,0x00000355,0x00000357,0x0003003e,
  0x0000034c,0x00000358,0x000200f9,0x0000034e,0x000200f8,0x0000034e,0x0004003d,0x00000006,
  0x00000359,0x0000034c,0x000200fe,0x00000359,0x00010038,0x00050036,0x00000006,0x00000051,
  0x00000000,0x00000017,0x00030037,0x00000007,0x00000050,0x000200f8,0x00000052,0x0004003b,
  0x00000007,0x0000035c,0x00000007,0x0004003d,0x00000006,0x0000035d,0x00000050,0x000500c2,
  0x00000006,0x0000035e,0x0000035d,0x000000c5,0x0003003e,0x0000035c,0x0000035e,0x0004003d,
  0x00000006,0x0000035f,0x00000050,0x000500c7,0x00000006,0x00000360,0x0000035f,0x000000ca,
  0x000500aa,0x00000062,0x00000361,0x00000360,0x0000006a,0x000300f7,0x00000363,0x00000000,
  0x000400fa,0x00000361,0x00000362,0x00000363,0x000200f8,0x00000362,0x0004003d,0x00000006,
  0x00000364,0x0000035c,0x00050084,0x00000006,0x00000365,0x00000364,0x00000077,0x00060041,
  0x0000007b,0x00000366,0x00000073,0x00000075,0x00000365,0x0004003d,0x00000006,0x00000367,
  0x00000366,0x000500aa,0x00000062,0x00000368,0x00000367,0x000000ba,0x000200f9,0x00000363,
  0x000200f8,0x00000363,0x000700f5,0x00000062,0x00000369,0x00000361,0x00000052,0x00000368,
  0x00000362,0x000300f7,0x0000036b,0x00000000,0x000400fa,0x00000369,0x0000036a,0x0000036b,
  0x000200f8,0x0000036a,0x00060041,0x0000007b,0x0000036c,0x0000011f,0x00000075,0x00000075,
  0x0004003d,0x00000006,0x0000036d,0x0000036c,0x00050080,0x00000006,0x0000036e,0x000000c5,
  0x0000036d,0x0004003d,0x00000006,0x0000036f,0x0000035c,0x00050084,0x00000006,0x00000370,
  0x0000036f,0x00000077,0x00050080,0x00000006,0x00000371,0x00000370,0x00000093,0x00060041,
  0x0000007b,0x00000372,0x00000073,0x00000075,0x00000371,0x0004003d,0x00000006,0x00000373,
  0x00000372,0x00050080,0x00000006,0x00000374,0x0000036e,0x00000373,0x00060041,0x0000007b,
  0x00000375,0x0000011f,0x00000075,0x00000374,0x0004003d,0x00000006,0x00000376,0x00000375,
  0x000200fe,0x00000376,0x000200f8,0x0000036b,0x000200fe,0x0000006a,0x00010038,0x00050036,
  0x00000002,0x00000058,0x00000000,0x00000053,0x00030037,0x00000007,0x00000054,0x00030037,
  0x00000045,0x00000055,0x00030037,0x00000007,0x00000056,0x00030037,0x00000045,0x00000057,
  0x000200f8,0x00000059,0x0004003b,0x00000007,0x0000037b,0x00000007,0x0004003b,0x00000007,
  0x0000037d,0x00000007,0x0004003b,0x00000007,0x00000380,0x00000007,0x0004003b,0x00000007,
  0x00000381,0x00000007,0x0004003b,0x00000007,0x00000382,0x00000007,0x0004003b,0x00000007,
  0x00000383,0x00000007,0x0004003b,0x00000007,0x00000385,0x00000007,0x0004003b,0x00000007,
  0x00000386,0x00000007,0x0004003b,0x00000007,0x00000387,0x00000007,0x0004003b,0x00000007,
  0x00000388,0x00000007,0x0004003b,0x00000007,0x0000038a,0x00000007,0x0004003b,0x00000007,
  0x0000038b,0x00000007,0x0004003b,0x00000007,0x0000038c,0x00000007,0x0004003b,0x00000007,
  0x0000038f,0x00000007,0x0004003b,0x00000007,0x00000391,0x00000007,0x0004003b,0x00000007,
  0x00000392,0x00000007,0x0004003b,0x00000007,0x00000393,0x00000007,0x0004003b,0x00000007,
  0x00000396,0x00000007,0x0004003b,0x00000007,0x0000039a,0x00000007,0x0004003b,0x00000007,
  0x0000039b,0x00000007,0x0004003b,0x00000007,0x000003a1,0x00000007,0x0004003b,0x00000007,
  0x000003a2,0x00000007,0x0004003b,0x00000007,0x000003ac,0x00000007,0x0004003b,0x00000007,
  0x000003ad,0x00000007,0x0004003b,0x00000007,0x000003b5,0x00000007,0x0004003b,0x00000007,
  0x000003b6,0x00000007,0x0004003b,0x00000007,0x000003be,0x00000007,0x0004003b,0x00000007,
  0x000003bf,0x00000007,0x0004003b,0x00000007,0x000003c7,0x00000007,0x0004003b,0x00000007,
  0x000003c8,0x00000007,0x0004003b,0x00000007,0x000003cc,0x00000007,0x0004003b,0x00000007,
  0x000003cd,0x00000007,0x0004003b,0x00000007,0x000003d3,0x00000007,0x0004003b,0x00000007,
  0x000003d4,0x00000007,0x00040039,0x00000002,0x0000037a,0x0000001f,0x0004003d,0x00000006,
  0x0000037c,0x00000054,0x0003003e,0x0000037b,0x0000037c,0x0004003d,0x00000006,0x0000037e,
  0x00000056,0x0003003e,0x0000037d,0x0000037e,0x00060039,0x00000002,0x0000037f,0x00000023,
  0x0000037b,0x0000037d,0x0003003e,0x00000381,0x00000077,0x0003003e,0x00000382,0x0000006a,
  0x0003003e,0x00000383,0x0000006a,0x00070039,0x00000006,0x00000384,0x0000000c,0x00000381,
  0x00000382,0x00000383,0x0003003e,0x00000380,0x00000384,0x0003003e,0x00000386,0x00000077,
  0x0003003e,0x00000387,0x0000006a,0x0003003e,0x00000388,0x0000006a,0x00070039,0x00000006,
  0x00000389,0x0000000c,0x00000386,0x00000387,0x00000388,0x0003003e,0x00000385,0x00000389,
  0x0003003e,0x0000038b,0x0000016a,0x00050041,0x00000007,0x0000038d,0x00000055,0x0000012d,
  0x0004003d,0x00000006,0x0000038e,0x0000038d,0x0003003e,0x0000038c,0x0000038e,0x0003003e,
  0x0000038f,0x0000006a,0x00070039,0x00000006,0x00000390,0x0000000c,0x0000038b,0x0000038c,
  0x0000038f,0x0003003e,0x0000038a,0x00000390,0x0003003e,0x00000392,0x0000016a,0x00050041,
  0x00000007,0x00000394,0x00000055,0x0000012d,0x0004003d,0x00000006,0x00000395,0x00000394,
  0x0003003e,0x00000393,0x00000395,0x0003003e,0x00000396,0x0000006a,0x00070039,0x00000006,
  0x00000397,0x0000000c,0x00000392,0x00000393,0x00000396,0x0003003e,0x00000391,0x00000397,
  0x0004003d,0x00000006,0x00000398,0x0000038a,0x00050084,0x00000006,0x00000399,0x00000398,
  0x00000093,0x0003003e,0x0000039a,0x00000399,0x00050041,0x00000007,0x0000039c,0x00000057,
  0x0000033c,0x0004003d,0x00000006,0x0000039d,0x0000039c,0x0003003e,0x0000039b,0x0000039d,
  0x00060039,0x00000002,0x0000039e,0x0000001d,0x0000039a,0x0000039b,0x0004003d,0x00000006,
  0x0000039f,0x00000391,0x00050084,0x00000006,0x000003a0,0x0000039f,0x00000093,0x0003003e,
  0x000003a1,0x000003a0,0x00050041,0x00000007,0x000003a3,0x00000057,0x00000343,0x0004003d,
  0x00000006,0x000003a4,0x000003a3,0x0003003e,0x000003a2,0x000003a4,0x00060039,0x00000002,
  0x000003a5,0x0000001d,0x000003a1,0x000003a2,0x0004003d,0x00000006,0x000003a6,0x00000380,
  0x00050084,0x00000006,0x000003a7,0x000003a6,0x00000093,0x00050080,0x00000006,0x000003a8,
  0x000003a7,0x00000079,0x0004003d,0x00000006,0x000003a9,0x0000038a,0x00050084,0x00000006,
  0x000003aa,0x000003a9,0x00000093,0x00050080,0x00000006,0x000003ab,0x000003aa,0x00000079,
  0x0003003e,0x000003ac,0x000003a8,0x0003003e,0x000003ad,0x000003ab,0x00060039,0x00000002,
  0x000003ae,0x0000001d,0x000003ac,0x000003ad,0x0004003d,0x00000006,0x000003af,0x00000380,
  0x00050084,0x00000006,0x000003b0,0x000003af,0x00000093,0x00050080,0x00000006,0x000003b1,
  0x000003b0,0x000000c5,0x0004003d,0x00000006,0x000003b2,0x00000391,0x00050084,0x00000006,
  0x000003b3,0x000003b2,0x00000093,0x00050080,0x00000006,0x000003b4,0x000003b3,0x00000079,
  0x0003003e,0x000003b5,0x000003b1,0x0003003e,0x000003b6,0x000003b4,0x00060039,0x00000002,
  0x000003b7,0x0000001d,0x000003b5,0x000003b6,0x0004003d,0x00000006,0x000003b8,0x00000385,
  0x00050084,0x00000006,0x000003b9,0x000003b8,0x00000093,0x00050080,0x00000006,0x000003ba,
  0x000003b9,0x00000079,0x0004003d,0x00000006,0x000003bb,0x0000038a,0x00050084,0x00000006,
  0x000003bc,0x000003bb,0x00000093,0x00050080,0x00000006,0x000003bd,0x000003bc,0x000000c5,
  0x0003003e,0x000003be,0x000003ba,0x0003003e,0x000003bf,0x000003bd,0x00060039,0x00000002,
  0x000003c0,0x0000001d,0x000003be,0x000003bf,0x0004003d,0x00000006,0x000003c1,0x00000385,
  0x00050084,0x00000006,0x000003c2,0x000003c1,0x00000093,0x00050080,0x00000006,0x000003c3,
  0x000003c2,0x000000c5,0x0004003d,0x00000006,0x000003c4,0x00000391,0x00050084,0x00000006,
  0x000003c5,0x000003c4,0x00000093,0x00050080,0x00000006,0x000003c6,0x000003c5,0x000000c5,
  0x0003003e,0x000003c7,0x000003c3,0x0003003e,0x000003c8,0x000003c6,0x00060039,0x00000002,
  0x000003c9,0x0000001d,0x000003c7,0x000003c8,0x0004003d,0x00000006,0x000003ca,0x00000380,
  0x00050084,0x00000006,0x000003cb,0x000003ca,0x00000093,0x0003003e,0x000003cc,0x000003cb,
  0x00050041,0x00000007,0x000003ce,0x00000055,0x0000033c,0x0004003d,0x00000006,0x000003cf,
  0x000003ce,0x0003003e,0x000003cd,0x000003cf,0x00060039,0x00000002,0x000003d0,0x0000001d,
  0x000003cc,0x000003cd,0x0004003d,0x00000006,0x000003d1,0x00000385,0x00050084,0x00000006,
  0x000003d2,0x000003d1,0x00000093,0x0003003e,0x000003d3,0x000003d2,0x00050041,0x00000007,
  0x000003d5,0x00000055,0x00000343,0x0004003d,0x00000006,0x000003d6,0x000003d5,0x0003003e,
  0x000003d4,0x000003d6,0x00060039,0x00000002,0x000003d7,0x0000001d,0x000003d3,0x000003d4,
  0x000100fd,0x00010038,0x00050036,0x00000002,0x00000060,0x00000000,0x0000005a,0x00030037,
  0x00000007,0x0000005b,0x00030037,0x00000007,0x0000005c,0x00030037,0x00000045,0x0000005d,
  0x00030037,0x00000007,0x0000005e,0x00030037,0x00000045,0x0000005f,0x000200f8,0x00000061,
  0x0004003b,0x00000007,0x000003f0,0x00000007,0x0004003b,0x00000007,0x000003f2,0x00000007,
  0x0004003b,0x00000007,0x000003f5,0x00000007,0x0004003b,0x00000007,0x000003f7,0x00000007,
  0x0004003b,0x00000007,0x000003f8,0x00000007,0x0004003b,0x00000007,0x000003f9,0x00000007,
  0x0004003b,0x00000007,0x000003fd,0x00000007,0x0004003b,0x00000007,0x000003fe,0x00000007,
  0x0004003b,0x00000007,0x00000405,0x00000007,0x0004003b,0x00000007,0x00000406,0x00000007,
  0x0004003b,0x00000007,0x0000040d,0x00000007,0x0004003b,0x00000007,0x0000040e,0x00000007,
  0x0004003b,0x00000007,0x00000414,0x00000007,0x0004003b,0x00000007,0x00000419,0x00000007,
  0x0004003b,0x00000007,0x0000041a,0x00000007,0x0004003b,0x00000007,0x00000420,0x00000007,
  0x0004003b,0x00000007,0x00000422,0x00000007,0x0004003b,0x00000007,0x00000425,0x00000007,
  0x0004003b,0x00000007,0x00000428,0x00000007,0x0004003b,0x00000007,0x0000042b,0x00000007,
  0x0004003b,0x00000007,0x00000431,0x00000007,0x0004003b,0x00000007,0x00000433,0x00000007,
  0x0004003b,0x00000007,0x00000436,0x00000007,0x0004003b,0x00000007,0x00000438,0x00000007,
  0x0004003b,0x00000007,0x00000439,0x00000007,0x0004003b,0x00000007,0x0000043a,0x00000007,
  0x0004003b,0x00000007,0x0000043e,0x00000007,0x0004003b,0x00000007,0x0000043f,0x00000007,
  0x0004003b,0x00000007,0x00000446,0x00000007,0x0004003b,0x00000007,0x00000447,0x00000007,
  0x0004003b,0x00000007,0x0000044d,0x00000007,0x0004003b,0x00000007,0x00000450,0x00000007,
  0x0004003b,0x00000007,0x00000451,0x00000007,0x0004003b,0x00000007,0x00000452,0x00000007,
  0x0004003b,0x00000007,0x00000453,0x00000007,0x0004003b,0x00000007,0x00000457,0x00000007,
  0x0004003b,0x00000007,0x00000458,0x00000007,0x0004003b,0x00000007,0x0000045e,0x00000007,
  0x0004003b,0x00000007,0x0000045f,0x00000007,0x0004003b,0x00000007,0x00000465,0x00000007,
  0x0004003b,0x00000007,0x00000467,0x00000007,0x0004003b,0x00000007,0x0000046a,0x00000007,
  0x0004003b,0x00000007,0x0000046c,0x00000007,0x0004003b,0x00000007,0x0000046d,0x00000007,
  0x0004003b,0x00000007,0x0000046e,0x00000007,0x0004003b,0x00000007,0x00000472,0x00000007,
  0x0004003b,0x00000007,0x00000473,0x00000007,0x0004003b,0x00000007,0x00000479,0x00000007,
  0x0004003b,0x00000007,0x0000047b,0x00000007,0x0004003b,0x00000007,0x0000047e,0x00000007,
  0x0004003b,0x00000007,0x0000047f,0x00000007,0x0004003b,0x00000007,0x00000480,0x00000007,
  0x0004003b,0x00000007,0x00000481,0x00000007,0x0004003b,0x00000007,0x00000483,0x00000007,
  0x0004003b,0x00000007,0x00000484,0x00000007,0x0004003b,0x00000007,0x00000485,0x00000007,
  0x0004003b,0x00000007,0x00000486,0x00000007,0x0004003b,0x00000007,0x0000048a,0x00000007,
  0x0004003b,0x00000007,0x0000048b,0x00000007,0x0004003b,0x00000007,0x00000491,0x00000007,
  0x0004003b,0x00000007,0x00000492,0x00000007,0x0004003b,0x00000007,0x00000496,0x00000007,
  0x0004003b,0x00000007,0x00000498,0x00000007,0x0004003b,0x00000007,0x00000499,0x00000007,
  0x0004003b,0x00000007,0x0000049a,0x00000007,0x0004003b,0x00000007,0x0000049e,0x00000007,
  0x0004003b,0x00000007,0x0000049f,0x00000007,0x0004003b,0x00000007,0x000004a5,0x00000007,
  0x0004003b,0x00000007,0x000004a7,0x00000007,0x0004003b,0x00000007,0x000004aa,0x00000007,
  0x0004003b,0x00000007,0x000004ab,0x00000007,0x0004003b,0x00000007,0x000004ac,0x00000007,
  0x0004003b,0x00000007,0x000004ad,0x00000007,0x0004003b,0x00000007,0x000004b1,0x00000007,
  0x0004003b,0x00000007,0x000004b2,0x00000007,0x0004003b,0x00000007,0x000004b6,0x00000007,
  0x0004003b,0x00000007,0x000004b9,0x00000007,0x0004003b,0x00000007,0x000004bf,0x00000007,
  0x0004003b,0x00000007,0x000004c1,0x00000007,0x0004003b,0x00000007,0x000004c4,0x00000007,
  0x0004003b,0x00000007,0x000004c5,0x00000007,0x0004003b,0x00000007,0x000004c6,0x00000007,
  0x0004003b,0x00000007,0x000004c7,0x00000007,0x0004003b,0x00000007,0x000004cb,0x00000007,
  0x0004003b,0x00000007,0x000004cc,0x00000007,0x0004003b,0x00000007,0x000004d0,0x00000007,
  0x0004003b,0x00000007,0x000004d3,0x00000007,0x0004003b,0x00000007,0x000004d9,0x00000007,
  0x0004003b,0x00000007,0x000004db,0x00000007,0x0004003b,0x00000007,0x000004de,0x00000007,
  0x0004003b,0x00000007,0x000004e1,0x00000007,0x0004003b,0x00000007,0x000004e5,0x00000007,
  0x0004003b,0x00000007,0x000004e8,0x00000007,0x0004003b,0x00000007,0x000004ee,0x00000007,
  0x0004003b,0x00000007,0x000004f0,0x00000007,0x0004003b,0x00000007,0x000004f3,0x00000007,
  0x0004003b,0x00000007,0x000004f4,0x00000007,0x0004003b,0x00000007,0x000004f5,0x00000007,
  0x0004003b,0x00000007,0x000004f6,0x00000007,0x0004003b,0x00000007,0x000004f8,0x00000007,
  0x0004003b,0x00000007,0x000004f9,0x00000007,0x0004003b,0x00000007,0x000004fa,0x00000007,
  0x0004003b,0x00000007,0x000004fb,0x00000007,0x0004003b,0x00000007,0x000004ff,0x00000007,
  0x0004003b,0x00000007,0x00000500,0x00000007,0x0004003b,0x00000007,0x00000506,0x00000007,
  0x0004003b,0x00000007,0x00000507,0x00000007,0x0004003b,0x00000007,0x0000050d,0x00000007,
  0x0004003b,0x00000007,0x0000050f,0x00000007,0x0004003b,0x00000007,0x00000512,0x00000007,
  0x0004003b,0x00000007,0x00000516,0x00000007,0x0004003b,0x00000007,0x00000517,0x00000007,
  0x0004003b,0x00000007,0x00000518,0x00000007,0x0004003b,0x00000007,0x0000051a,0x00000007,
  0x0004003b,0x00000007,0x0000051e,0x00000007,0x0004003b,0x00000007,0x0000051f,0x00000007,
  0x0004003b,0x00000007,0x00000523,0x00000007,0x0004003b,0x00000007,0x00000525,0x00000007,
  0x0004003b,0x00000007,0x00000526,0x00000007,0x0004003b,0x00000007,0x00000529,0x00000007,
  0x0004003b,0x00000007,0x0000052b,0x00000007,0x0004003b,0x00000007,0x0000052c,0x00000007,
  0x0004003b,0x00000007,0x0000052d,0x00000007,0x0004003b,0x00000007,0x00000530,0x00000007,
  0x0004003b,0x00000007,0x00000538,0x00000007,0x0004003b,0x00000007,0x00000539,0x00000007,
  0x0004003b,0x00000007,0x0000053d,0x00000007,0x0004003b,0x00000007,0x0000053e,0x00000007,
  0x0004003b,0x00000007,0x00000548,0x00000007,0x0004003b,0x00000007,0x00000549,0x00000007,
  0x0004003b,0x00000007,0x0000054d,0x00000007,0x0004003b,0x00000007,0x0000054e,0x00000007,
  0x0004003b,0x00000007,0x00000554,0x00000007,0x0004003b,0x00000007,0x00000556,0x00000007,
  0x0004003b,0x00000007,0x00000559,0x00000007,0x0004003b,0x00000007,0x0000055b,0x00000007,
  0x0004003b,0x00000007,0x0000055c,0x00000007,0x0004003b,0x00000007,0x0000055f,0x00000007,
  0x0004003b,0x00000007,0x00000561,0x00000007,0x0004003b,0x00000007,0x00000562,0x00000007,
  0x0004003b,0x00000007,0x00000563,0x00000007,0x0004003b,0x00000007,0x00000566,0x00000007,
  0x0004003b,0x00000007,0x0000056a,0x00000007,0x0004003b,0x00000007,0x0000056b,0x00000007,
  0x0004003b,0x00000007,0x00000571,0x00000007,0x0004003b,0x00000007,0x00000572,0x00000007,
  0x0004003b,0x00000007,0x00000578,0x00000007,0x0004003b,0x00000007,0x0000057a,0x00000007,
  0x0004003b,0x00000007,0x0000057d,0x00000007,0x0004003b,0x00000007,0x0000057e,0x00000007,
  0x0004003b,0x00000007,0x0000057f,0x00000007,0x0004003b,0x00000007,0x00000580,0x00000007,
  0x0004003b,0x00000007,0x00000582,0x00000007,0x0004003b,0x00000007,0x00000583,0x00000007,
  0x0004003b,0x00000007,0x00000584,0x00000007,0x0004003b,0x00000007,0x00000585,0x00000007,
  0x0004003b,0x00000007,0x00000589,0x00000007,0x0004003b,0x00000007,0x0000058a,0x00000007,
  0x0004003b,0x00000007,0x00000590,0x00000007,0x0004003b,0x00000007,0x00000591,0x00000007,
  0x0004003b,0x00000007,0x00000597,0x00000007,0x0004003b,0x00000007,0x00000599,0x00000007,
  0x0004003b,0x00000007,0x0000059c,0x00000007,0x0004003b,0x00000007,0x0000059d,0x00000007,
  0x0004003b,0x00000007,0x0000059e,0x00000007,0x0004003b,0x00000007,0x0000059f,0x00000007,
  0x0004003b,0x00000007,0x000005a3,0x00000007,0x0004003b,0x00000007,0x000005a4,0x00000007,
  0x0004003b,0x00000007,0x000005aa,0x00000007,0x0004003b,0x00000007,0x000005ac,0x00000007,
  0x0004003b,0x00000007,0x000005b0,0x00000007,0x0004003b,0x00000007,0x000005b1,0x00000007,
  0x0004003b,0x00000007,0x000005b9,0x00000007,0x0004003b,0x00000045,0x000005bb,0x00000007,
  0x0004003b,0x00000007,0x000005bd,0x00000007,0x0004003b,0x00000045,0x000005bf,0x00000007,
  0x0004003b,0x00000007,0x000005c3,0x00000007,0x0004003b,0x00000007,0x000005c5,0x00000007,
  0x0004003b,0x00000045,0x000005c7,0x00000007,0x0004003b,0x00000007,0x000005c9,0x00000007,
  0x0004003b,0x00000007,0x000005ce,0x00000007,0x0004003b,0x00000007,0x000005d0,0x00000007,
  0x0004003b,0x00000007,0x000005d3,0x00000007,0x0004003b,0x00000007,0x000005d4,0x00000007,
  0x0004003b,0x00000007,0x000005d5,0x00000007,0x0004003b,0x00000007,0x000005d8,0x00000007,
  0x0004003b,0x00000007,0x000005da,0x00000007,0x0004003b,0x00000007,0x000005db,0x00000007,
  0x0004003b,0x00000007,0x000005dc,0x00000007,0x0004003b,0x00000007,0x000005df,0x00000007,
  0x0004003b,0x00000007,0x000005e1,0x00000007,0x0004003b,0x00000007,0x000005e2,0x00000007,
  0x0004003b,0x00000007,0x000005e3,0x00000007,0x0004003b,0x00000007,0x000005e6,0x00000007,
  0x0004003b,0x00000007,0x000005e8,0x00000007,0x0004003b,0x00000007,0x000005e9,0x00000007,
  0x0004003b,0x00000007,0x000005ea,0x00000007,0x0004003b,0x00000007,0x000005ee,0x00000007,
  0x0004003b,0x00000007,0x000005ef,0x00000007,0x0004003b,0x00000007,0x000005f9,0x00000007,
  0x0004003b,0x00000007,0x000005fa,0x00000007,0x0004003b,0x00000007,0x00000602,0x00000007,
  0x0004003b,0x00000007,0x00000603,0x00000007,0x0004003b,0x00000007,0x00000607,0x00000007,
  0x0004003b,0x00000007,0x00000608,0x00000007,0x0004003b,0x00000007,0x0000060e,0x00000007,
  0x0004003b,0x00000007,0x0000060f,0x00000007,0x0004003b,0x00000007,0x00000615,0x00000007,
  0x0004003b,0x00000007,0x00000617,0x00000007,0x0004003b,0x00000007,0x00000621,0x00000007,
  0x0004003b,0x00000007,0x00000624,0x00000007,0x0004003b,0x00000007,0x00000628,0x00000007,
  0x0004003b,0x00000007,0x0000062b,0x00000007,0x0004003b,0x00000007,0x00000630,0x00000007,
  0x0004003b,0x00000007,0x00000631,0x00000007,0x0004003b,0x00000007,0x00000632,0x00000007,
  0x0004003b,0x00000007,0x00000635,0x00000007,0x0004003b,0x00000007,0x00000637,0x00000007,
  0x0004003b,0x00000007,0x00000638,0x00000007,0x0004003b,0x00000007,0x00000639,0x00000007,
  0x0004003b,0x00000007,0x0000063c,0x00000007,0x0004003b,0x00000007,0x0000063e,0x00000007,
  0x0004003b,0x00000007,0x0000063f,0x00000007,0x0004003b,0x00000007,0x00000640,0x00000007,
  0x0004003b,0x00000007,0x00000643,0x00000007,0x0004003b,0x00000007,0x00000645,0x00000007,
  0x0004003b,0x00000007,0x00000646,0x00000007,0x0004003b,0x00000007,0x00000647,0x00000007,
  0x0004003b,0x00000007,0x0000064a,0x00000007,0x0004003b,0x00000007,0x0000064e,0x00000007,
  0x0004003b,0x00000007,0x0000064f,0x00000007,0x0004003b,0x00000007,0x00000655,0x00000007,
  0x0004003b,0x00000007,0x00000656,0x00000007,0x0004003b,0x00000007,0x0000065c,0x00000007,
  0x0004003b,0x00000007,0x0000065d,0x00000007,0x0004003b,0x00000007,0x00000663,0x00000007,
  0x0004003b,0x00000007,0x00000664,0x00000007,0x0004003b,0x00000007,0x0000066e,0x00000007,
  0x0004003b,0x00000007,0x0000066f,0x00000007,0x0004003b,0x00000007,0x00000677,0x00000007,
  0x0004003b,0x00000007,0x00000678,0x00000007,0x0004003b,0x00000007,0x00000680,0x00000007,
  0x0004003b,0x00000007,0x00000681,0x00000007,0x0004003b,0x00000007,0x00000689,0x00000007,
  0x0004003b,0x00000007,0x0000068a,0x00000007,0x0004003b,0x00000007,0x0000068e,0x00000007,
  0x0004003b,0x00000007,0x00000690,0x00000007,0x0004003b,0x00000007,0x00000693,0x00000007,
  0x0004003b,0x00000007,0x00000695,0x00000007,0x0004003b,0x00000007,0x00000698,0x00000007,
  0x0004003b,0x00000007,0x0000069b,0x00000007,0x0004003b,0x00000007,0x0000069f,0x00000007,
  0x0004003b,0x00000007,0x000006a0,0x00000007,0x0004003b,0x00000007,0x000006a3,0x00000007,
  0x0004003b,0x00000007,0x000006a6,0x00000007,0x0004003b,0x00000007,0x000006ac,0x00000007,
  0x0004003b,0x00000007,0x000006ad,0x00000007,0x0004003b,0x00000007,0x000006b3,0x00000007,
  0x0004003b,0x00000007,0x000006b4,0x00000007,0x0004003b,0x00000007,0x000006ba,0x00000007,
  0x0004003b,0x00000007,0x000006bd,0x00000007,0x0004003b,0x00000007,0x000006be,0x00000007,
  0x0004003b,0x00000007,0x000006bf,0x00000007,0x0004003b,0x00000007,0x000006c0,0x00000007,
  0x0004003b,0x00000007,0x000006c2,0x00000007,0x0004003b,0x00000007,0x000006c5,0x00000007,
  0x0004003b,0x00000007,0x000006c9,0x00000007,0x0004003b,0x00000007,0x000006cd,0x00000007,
  0x0004003b,0x00000007,0x000006d6,0x00000007,0x0004003b,0x00000007,0x000006d7,0x00000007,
  0x0004003b,0x00000007,0x000006de,0x00000007,0x0004003b,0x00000007,0x000006df,0x00000007,
  0x0004003b,0x00000007,0x000006e5,0x00000007,0x0004003b,0x00000007,0x000006e6,0x00000007,
  0x0004003d,0x00000006,0x000003d8,0x0000005b,0x000300f7,0x000003ee,0x00000000,0x002d00fb,
  0x000003d8,0x000003ee,0x00000002,0x000003d9,0x00000003,0x000003da,0x00000004,0x000003db,
  0x00000005,0x000003dc,0x00000006,0x000003dd,0x00000007,0x000003de,0x00000008,0x000003df,
  0x00000009,0x000003e0,0x0000000a,0x000003e1,0x0000000b,0x000003e2,0x0000000c,0x000003e3,
  0x0000000d,0x000003e4,0x0000000e,0x000003e5,0x0000000f,0x000003e6,0x00000010,0x000003e7,
  0x00000011,0x000003e8,0x00000012,0x000003e9,0x00000013,0x000003ea,0x00000014,0x000003eb,
  0x00000015,0x000003ec,0x00000016,0x000003ed,0x000200f8,0x000003d9,0x00040039,0x00000002,
  0x000003ef,0x0000001f,0x0004003d,0x00000006,0x000003f1,0x0000005c,0x0003003e,0x000003f0,
  0x000003f1,0x0004003d,0x00000006,0x000003f3,0x0000005e,0x0003003e,0x000003f2,0x000003f3,
  0x00060039,0x00000002,0x000003f4,0x00000023,0x000003f0,0x000003f2,0x0003003e,0x000003f7,
  0x000003f6,0x0003003e,0x000003f8,0x0000006a,0x0003003e,0x000003f9,0x0000006a,0x00070039,
  0x00000006,0x000003fa,0x0000000c,0x000003f7,0x000003f8,0x000003f9,0x0003003e,0x000003f5,
  0x000003fa,0x0004003d,0x00000006,0x000003fb,0x000003f5,0x00050084,0x00000006,0x000003fc,
  0x000003fb,0x00000093,0x0003003e,0x000003fd,0x000003fc,0x00050041,0x00000007,0x000003ff,
  0x0000005f,0x0000033c,0x0004003d,0x00000006,0x00000400,0x000003ff,0x0003003e,0x000003fe,
  0x00000400,0x00060039,0x00000002,0x00000401,0x0000001d,0x000003fd,0x000003fe,0x0004003d,
  0x00000006,0x00000402,0x000003f5,0x00050084,0x00000006,0x00000403,0x00000402,0x00000093,
  0x00050080,0x00000006,0x00000404,0x00000403,0x00000079,0x0003003e,0x00000405,0x00000404,
  0x00050041,0x00000007,0x00000407,0x0000005f,0x00000343,0x0004003d,0x00000006,0x00000408,
  0x00000407,0x0003003e,0x00000406,0x00000408,0x00060039,0x00000002,0x00000409,0x0000001d,
  0x00000405,0x00000406,0x0004003d,0x00000006,0x0000040a,0x000003f5,0x00050084,0x00000006,
  0x0000040b,0x0000040a,0x00000093,0x00050080,0x00000006,0x0000040c,0x0000040b,0x000000c5,
  0x0003003e,0x0000040d,0x0000040c,0x00050041,0x00000007,0x0000040f,0x0000005d,0x0000033c,
  0x0004003d,0x00000006,0x00000410,0x0000040f,0x0003003e,0x0000040e,0x00000410,0x00060039,
  0x00000002,0x00000411,0x0000001d,0x0000040d,0x0000040e,0x000100fd,0x000200f8,0x000003da,
  0x00040039,0x00000002,0x00000413,0x0000001f,0x0004003d,0x00000006,0x00000415,0x0000005c,
  0x0003003e,0x00000414,0x00000415,0x00050039,0x00000002,0x00000416,0x00000010,0x00000414,
  0x0004003d,0x00000006,0x00000417,0x0000005e,0x00050084,0x00000006,0x00000418,0x00000417,
  0x00000093,0x0003003e,0x00000419,0x00000418,0x00050041,0x00000007,0x0000041b,0x0000005d,
  0x0000033c,0x0004003d,0x00000006,0x0000041c,0x0000041b,0x0003003e,0x0000041a,0x0000041c,
  0x00060039,0x00000002,0x0000041d,0x0000001d,0x00000419,0x0000041a,0x000100fd,0x000200f8,
  0x000003db,0x00040039,0x00000002,0x0000041f,0x0000001f,0x0004003d,0x00000006,0x00000421,
  0x0000005c,0x0003003e,0x00000420,0x00000421,0x0004003d,0x00000006,0x00000423,0x0000005e,
  0x0003003e,0x00000422,0x00000423,0x00060039,0x00000002,0x00000424,0x00000023,0x00000420,
  0x00000422,0x00050041,0x00000007,0x00000426,0x0000005f,0x0000012d,0x0004003d,0x00000006,
  0x00000427,0x00000426,0x0003003e,0x00000425,0x00000427,0x00050041,0x00000007,0x00000429,
  0x0000005d,0x0000033c,0x0004003d,0x00000006,0x0000042a,0x00000429,0x0003003e,0x00000428,
  0x0000042a,0x00050041,0x00000007,0x0000042c,0x0000005d,0x00000343,0x0004003d,0x00000006,
  0x0000042d,0x0000042c,0x0003003e,0x0000042b,0x0000042d,0x00070039,0x00000002,0x0000042e,
  0x00000034,0x00000425,0x00000428,0x0000042b,0x000100fd,0x000200f8,0x000003dc,0x00040039,
  0x00000002,0x00000430,0x0000001f,0x0004003d,0x00000006,0x00000432,0x0000005c,0x0003003e,
  0x00000431,0x00000432,0x0004003d,0x00000006,0x00000434,0x0000005e,0x0003003e,0x00000433,
  0x00000434,0x00060039,0x00000002,0x00000435,0x00000023,0x00000431,0x00000433,0x0003003e,
  0x00000438,0x00000437,0x0003003e,0x00000439,0x0000006a,0x0003003e,0x0000043a,0x0000006a,
  0x00070039,0x00000006,0x0000043b,0x0000000c,0x00000438,0x00000439,0x0000043a,0x0003003e,
  0x00000436,0x0000043b,0x0004003d,0x00000006,0x0000043c,0x00000436,0x00050084,0x00000006,
  0x0000043d,0x0000043c,0x00000093,0x0003003e,0x0000043e,0x0000043d,0x00050041,0x00000007,
  0x00000440,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x00000441,0x00000440,0x0003003e,
  0x0000043f,0x00000441,0x00060039,0x00000002,0x00000442,0x0000001d,0x0000043e,0x0000043f,
  0x0004003d,0x00000006,0x00000443,0x00000436,0x00050084,0x00000006,0x00000444,0x00000443,
  0x00000093,0x00050080,0x00000006,0x00000445,0x00000444,0x00000079,0x0003003e,0x00000446,
  0x00000445,0x00050041,0x00000007,0x00000448,0x0000005d,0x00000343,0x0004003d,0x00000006,
  0x00000449,0x00000448,0x0003003e,0x00000447,0x00000449,0x00060039,0x00000002,0x0000044a,
  0x0000001d,0x00000446,0x00000447,0x000100fd,0x000200f8,0x000003dd,0x00040039,0x00000002,
  0x0000044c,0x0000001f,0x0004003d,0x00000006,0x0000044e,0x0000005c,0x0003003e,0x0000044d,
  0x0000044e,0x00050039,0x00000002,0x0000044f,0x00000010,0x0000044d,0x0003003e,0x00000451,
  0x000000ca,0x0003003e,0x00000452,0x0000006a,0x0003003e,0x00000453,0x0000006a,0x00070039,
  0x00000006,0x00000454,0x0000000c,0x00000451,0x00000452,0x00000453,0x0003003e,0x00000450,
  0x00000454,0x0004003d,0x00000006,0x00000455,0x00000450,0x00050084,0x00000006,0x00000456,
  0x00000455,0x00000093,0x0003003e,0x00000457,0x00000456,0x00050041,0x00000007,0x00000459,
  0x0000005d,0x0000033c,0x0004003d,0x00000006,0x0000045a,0x00000459,0x0003003e,0x00000458,
  0x0000045a,0x00060039,0x00000002,0x0000045b,0x0000001d,0x00000457,0x00000458,0x0004003d,
  0x00000006,0x0000045c,0x0000005e,0x00050084,0x00000006,0x0000045d,0x0000045c,0x00000093,
  0x0003003e,0x0000045e,0x0000045d,0x00050041,0x00000007,0x00000460,0x0000005d,0x00000343,
  0x0004003d,0x00000006,0x00000461,0x00000460,0x0003003e,0x0000045f,0x00000461,0x00060039,
  0x00000002,0x00000462,0x0000001d,0x0000045e,0x0000045f,0x000100fd,0x000200f8,0x000003de,
  0x00040039,0x00000002,0x00000464,0x0000001f,0x0004003d,0x00000006,0x00000466,0x0000005c,
  0x0003003e,0x00000465,0x00000466,0x0004003d,0x00000006,0x00000468,0x0000005e,0x0003003e,
  0x00000467,0x00000468,0x00060039,0x00000002,0x00000469,0x00000023,0x00000465,0x00000467,
  0x0003003e,0x0000046c,0x000000ba,0x0003003e,0x0000046d,0x0000006a,0x0003003e,0x0000046e,
  0x0000046b,0x00070039,0x00000006,0x0000046f,0x0000000c,0x0000046c,0x0000046d,0x0000046e,
  0x0003003e,0x0000046a,0x0000046f,0x0004003d,0x00000006,0x00000470,0x0000046a,0x00050084,
  0x00000006,0x00000471,0x00000470,0x00000093,0x0003003e,0x00000472,0x00000471,0x00050041,
  0x00000007,0x00000474,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x00000475,0x00000474,
  0x0003003e,0x00000473,0x00000475,0x00060039,0x00000002,0x00000476,0x0000001d,0x00000472,
  0x00000473,0x000100fd,0x000200f8,0x000003df,0x00040039,0x00000002,0x00000478,0x0000001f,
  0x0004003d,0x00000006,0x0000047a,0x0000005c,0x0003003e,0x00000479,0x0000047a,0x0004003d,
  0x00000006,0x0000047c,0x0000005e,0x0003003e,0x0000047b,0x0000047c,0x00060039,0x00000002,
  0x0000047d,0x00000023,0x00000479,0x0000047b,0x0003003e,0x0000047f,0x000000ca,0x0003003e,
  0x00000480,0x0000006a,0x0003003e,0x00000481,0x0000006a,0x00070039,0x00000006,0x00000482,
  0x0000000c,0x0000047f,0x00000480,0x00000481,0x0003003e,0x0000047e,0x00000482,0x0003003e,
  0x00000484,0x000000ca,0x0003003e,0x00000485,0x0000006a,0x0003003e,0x00000486,0x0000006a,
  0x00070039,0x00000006,0x00000487,0x0000000c,0x00000484,0x00000485,0x00000486,0x0003003e,
  0x00000483,0x00000487,0x0004003d,0x00000006,0x00000488,0x0000047e,0x00050084,0x00000006,
  0x00000489,0x00000488,0x00000093,0x0003003e,0x0000048a,0x00000489,0x00050041,0x00000007,
  0x0000048c,0x0000005f,0x0000033c,0x0004003d,0x00000006,0x0000048d,0x0000048c,0x0003003e,
  0x0000048b,0x0000048d,0x00060039,0x00000002,0x0000048e,0x0000001d,0x0000048a,0x0000048b,
  0x0004003d,0x00000006,0x0000048f,0x00000483,0x00050084,0x00000006,0x00000490,0x0000048f,
  0x00000093,0x0003003e,0x00000491,0x00000490,0x00050041,0x00000007,0x00000493,0x0000005f,
  0x00000343,0x0004003d,0x00000006,0x00000494,0x00000493,0x0003003e,0x00000492,0x00000494,
  0x00060039,0x00000002,0x00000495,0x0000001d,0x00000491,0x00000492,0x0003003e,0x00000498,
  0x000000ba,0x0003003e,0x00000499,0x00000079,0x0003003e,0x0000049a,0x00000497,0x00070039,
  0x00000006,0x0000049b,0x0000000c,0x00000498,0x00000499,0x0000049a,0x0003003e,0x00000496,
  0x0000049b,0x0004003d,0x00000006,0x0000049c,0x00000496,0x00050084,0x00000006,0x0000049d,
  0x0000049c,0x00000093,0x0003003e,0x0000049e,0x0000049d,0x00050041,0x00000007,0x000004a0,
  0x0000005d,0x0000033c,0x0004003d,0x00000006,0x000004a1,0x000004a0,0x0003003e,0x0000049f,
  0x000004a1,0x00060039,0x00000002,0x000004a2,0x0000001d,0x0000049e,0x0000049f,0x000100fd,
  0x000200f8,0x000003e0,0x00040039,0x00000002,0x000004a4,0x0000001f,0x0004003d,0x00000006,
  0x000004a6,0x0000005c,0x0003003e,0x000004a5,0x000004a6,0x0004003d,0x00000006,0x000004a8,
  0x0000005e,0x0003003e,0x000004a7,0x000004a8,0x00060039,0x00000002,0x000004a9,0x00000023,
  0x000004a5,0x000004a7,0x0003003e,0x000004ab,0x000000ca,0x0003003e,0x000004ac,0x0000006a,
  0x0003003e,0x000004ad,0x0000006a,0x00070039,0x00000006,0x000004ae,0x0000000c,0x000004ab,
  0x000004ac,0x000004ad,0x0003003e,0x000004aa,0x000004ae,0x0004003d,0x00000006,0x000004af,
  0x000004aa,0x00050084,0x00000006,0x000004b0,0x000004af,0x00000093,0x0003003e,0x000004b1,
  0x000004b0,0x00050041,0x00000007,0x000004b3,0x0000005f,0x00000343,0x0004003d,0x00000006,
  0x000004b4,0x000004b3,0x0003003e,0x000004b2,0x000004b4,0x00060039,0x00000002,0x000004b5,
  0x0000001d,0x000004b1,0x000004b2,0x00050041,0x00000007,0x000004b7,0x0000005f,0x0000033c,
  0x0004003d,0x00000006,0x000004b8,0x000004b7,0x0003003e,0x000004b6,0x000004b8,0x00050041,
  0x00000007,0x000004ba,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x000004bb,0x000004ba,
  0x0003003e,0x000004b9,0x000004bb,0x00060039,0x00000002,0x000004bc,0x0000001d,0x000004b6,
  0x000004b9,0x000100fd,0x000200f8,0x000003e1,0x00040039,0x00000002,0x000004be,0x0000001f,
  0x0004003d,0x00000006,0x000004c0,0x0000005c,0x0003003e,0x000004bf,0x000004c0,0x0004003d,
  0x00000006,0x000004c2,0x0000005e,0x0003003e,0x000004c1,0x000004c2,0x00060039,0x00000002,
  0x000004c3,0x00000023,0x000004bf,0x000004c1,0x0003003e,0x000004c5,0x000000ca,0x0003003e,
  0x000004c6,0x0000006a,0x0003003e,0x000004c7,0x0000006a,0x00070039,0x00000006,0x000004c8,
  0x0000000c,0x000004c5,0x000004c6,0x000004c7,0x0003003e,0x000004c4,0x000004c8,0x0004003d,
  0x00000006,0x000004c9,0x000004c4,0x00050084,0x00000006,0x000004ca,0x000004c9,0x00000093,
  0x0003003e,0x000004cb,0x000004ca,0x00050041,0x00000007,0x000004cd,0x0000005f,0x0000033c,
  0x0004003d,0x00000006,0x000004ce,0x000004cd,0x0003003e,0x000004cc,0x000004ce,0x00060039,
  0x00000002,0x000004cf,0x0000001d,0x000004cb,0x000004cc,0x00050041,0x00000007,0x000004d1,
  0x0000005f,0x00000343,0x0004003d,0x00000006,0x000004d2,0x000004d1,0x0003003e,0x000004d0,
  0x000004d2,0x00050041,0x00000007,0x000004d4,0x0000005d,0x0000033c,0x0004003d,0x00000006,
  0x000004d5,0x000004d4,0x0003003e,0x000004d3,0x000004d5,0x00060039,0x00000002,0x000004d6,
  0x0000001d,0x000004d0,0x000004d3,0x000100fd,0x000200f8,0x000003e2,0x00040039,0x00000002,
  0x000004d8,0x0000001f,0x0004003d,0x00000006,0x000004da,0x0000005c,0x0003003e,0x000004d9,
  0x000004da,0x0004003d,0x00000006,0x000004dc,0x0000005e,0x0003003e,0x000004db,0x000004dc,
  0x00060039,0x00000002,0x000004dd,0x00000023,0x000004d9,0x000004db,0x00050041,0x00000007,
  0x000004df,0x0000005f,0x0000033c,0x0004003d,0x00000006,0x000004e0,0x000004df,0x0003003e,
  0x000004de,0x000004e0,0x00050041,0x00000007,0x000004e2,0x0000005d,0x0000033c,0x0004003d,
  0x00000006,0x000004e3,0x000004e2,0x0003003e,0x000004e1,0x000004e3,0x00060039,0x00000002,
  0x000004e4,0x0000001d,0x000004de,0x000004e1,0x00050041,0x00000007,0x000004e6,0x0000005f,
  0x00000343,0x0004003d,0x00000006,0x000004e7,0x000004e6,0x0003003e,0x000004e5,0x000004e7,
  0x00050041,0x00000007,0x000004e9,0x0000005d,0x00000343,0x0004003d,0x00000006,0x000004ea,
  0x000004e9,0x0003003e,0x000004e8,0x000004ea,0x00060039,0x00000002,0x000004eb,0x0000001d,
  0x000004e5,0x000004e8,0x000100fd,0x000200f8,0x000003e3,0x00040039,0x00000002,0x000004ed,
  0x0000001f,0x0004003d,0x00000006,0x000004ef,0x0000005c,0x0003003e,0x000004ee,0x000004ef,
  0x0004003d,0x00000006,0x000004f1,0x0000005e,0x0003003e,0x000004f0,0x000004f1,0x00060039,
  0x00000002,0x000004f2,0x00000023,0x000004ee,0x000004f0,0x0003003e,0x000004f4,0x00000093,
  0x0003003e,0x000004f5,0x0000006a,0x0003003e,0x000004f6,0x0000006a,0x00070039,0x00000006,
  0x000004f7,0x0000000c,0x000004f4,0x000004f5,0x000004f6,0x0003003e,0x000004f3,0x000004f7,
  0x0003003e,0x000004f9,0x00000093,0x0003003e,0x000004fa,0x0000006a,0x0003003e,0x000004fb,
  0x0000006a,0x00070039,0x00000006,0x000004fc,0x0000000c,0x000004f9,0x000004fa,0x000004fb,
  0x0003003e,0x000004f8,0x000004fc,0x0004003d,0x00000006,0x000004fd,0x000004f3,0x00050084,
  0x00000006,0x000004fe,0x000004fd,0x00000093,0x0003003e,0x000004ff,0x000004fe,0x00050041,
  0x00000007,0x00000501,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x00000502,0x00000501,
  0x0003003e,0x00000500,0x00000502,0x00060039,0x00000002,0x00000503,0x0000001d,0x000004ff,
  0x00000500,0x0004003d,0x00000006,0x00000504,0x000004f8,0x00050084,0x00000006,0x00000505,
  0x00000504,0x00000093,0x0003003e,0x00000506,0x00000505,0x00050041,0x00000007,0x00000508,
  0x0000005d,0x00000343,0x0004003d,0x00000006,0x00000509,0x00000508,0x0003003e,0x00000507,
  0x00000509,0x00060039,0x00000002,0x0000050a,0x0000001d,0x00000506,0x00000507,0x000100fd,
  0x000200f8,0x000003e4,0x00040039,0x00000002,0x0000050c,0x0000001f,0x0004003d,0x00000006,
  0x0000050e,0x0000005c,0x0003003e,0x0000050d,0x0000050e,0x0004003d,0x00000006,0x00000510,
  0x0000005e,0x0003003e,0x0000050f,0x00000510,0x00060039,0x00000002,0x00000511,0x00000023,
  0x0000050d,0x0000050f,0x0004003d,0x00000006,0x00000513,0x00000149,0x0003003e,0x00000512,
  0x00000513,0x0004003d,0x00000006,0x00000514,0x00000149,0x00050080,0x00000006,0x00000515,
  0x00000514,0x00000079,0x0003003e,0x00000149,0x00000515,0x0003003e,0x00000517,0x0000016a,
  0x0004003d,0x00000006,0x00000519,0x00000512,0x0003003e,0x00000518,0x00000519,0x0003003e,
  0x0000051a,0x0000006a,0x00070039,0x00000006,0x0000051b,0x0000000c,0x00000517,0x00000518,
  0x0000051a,0x0003003e,0x00000516,0x0000051b,0x0004003d,0x00000006,0x0000051c,0x00000516,
  0x00050084,0x00000006,0x0000051d,0x0000051c,0x00000093,0x0003003e,0x0000051e,0x0000051d,
  0x00050041,0x00000007,0x00000520,0x0000005f,0x0000033c,0x0004003d,0x00000006,0x00000521,
  0x00000520,0x0003003e,0x0000051f,0x00000521,0x00060039,0x00000002,0x00000522,0x0000001d,
  0x0000051e,0x0000051f,0x0003003e,0x00000525,0x00000524,0x00050041,0x00000007,0x00000527,
  0x0000005f,0x0000012d,0x0004003d,0x00000006,0x00000528,0x00000527,0x0003003e,0x00000526,
  0x00000528,0x0003003e,0x00000529,0x0000006a,0x00070039,0x00000006,0x0000052a,0x0000000c,
  0x00000525,0x00000526,0x00000529,0x0003003e,0x00000523,0x0000052a,0x0003003e,0x0000052c,
  0x00000524,0x00050041,0x00000007,0x0000052e,0x0000005f,0x0000012d,0x0004003d,0x00000006,
  0x0000052f,0x0000052e,0x0003003e,0x0000052d,0x0000052f,0x0003003e,0x00000530,0x0000006a,
  0x00070039,0x00000006,0x00000531,0x0000000c,0x0000052c,0x0000052d,0x00000530,0x0003003e,
  0x0000052b,0x00000531,0x0004003d,0x00000006,0x00000532,0x00000523,0x00050084,0x00000006,
  0x00000533,0x00000532,0x00000093,0x00050080,0x00000006,0x00000534,0x00000533,0x00000079,
  0x0004003d,0x00000006,0x00000535,0x00000516,0x00050084,0x00000006,0x00000536,0x00000535,
  0x00000093,0x00050080,0x00000006,0x00000537,0x00000536,0x00000079,0x0003003e,0x00000538,
  0x00000534,0x0003003e,0x00000539,0x00000537,0x00060039,0x00000002,0x0000053a,0x0000001d,
  0x00000538,0x00000539,0x0004003d,0x00000006,0x0000053b,0x00000523,0x00050084,0x00000006,
  0x0000053c,0x0000053b,0x00000093,0x0003003e,0x0000053d,0x0000053c,0x00050041,0x00000007,
  0x0000053f,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x00000540,0x0000053f,0x0003003e,
  0x0000053e,0x00000540,0x00060039,0x00000002,0x00000541,0x0000001d,0x0000053d,0x0000053e,
  0x0004003d,0x00000006,0x00000542,0x0000052b,0x00050084,0x00000006,0x00000543,0x00000542,
  0x00000093,0x00050080,0x00000006,0x00000544,0x00000543,0x00000079,0x0004003d,0x00000006,
  0x00000545,0x00000516,0x00050084,0x00000006,0x00000546,0x00000545,0x00000093,0x00050080,
  0x00000006,0x00000547,0x00000546,0x000000c5,0x0003003e,0x00000548,0x00000544,0x0003003e,
  0x00000549,0x00000547,0x00060039,0x00000002,0x0000054a,0x0000001d,0x00000548,0x00000549,
  0x0004003d,0x00000006,0x0000054b,0x0000052b,0x00050084,0x00000006,0x0000054c,0x0000054b,
  0x00000093,0x0003003e,0x0000054d,0x0000054c,0x00050041,0x00000007,0x0000054f,0x0000005d,
  0x00000343,0x0004003d,0x00000006,0x00000550,0x0000054f,0x0003003e,0x0000054e,0x00000550,
  0x00060039,0x00000002,0x00000551,0x0000001d,0x0000054d,0x0000054e,0x000100fd,0x000200f8,
  0x000003e5,0x00040039,0x00000002,0x00000553,0x0000001f,0x0004003d,0x00000006,0x00000555,
  0x0000005c,0x0003003e,0x00000554,0x00000555,0x0004003d,0x00000006,0x00000557,0x0000005e,
  0x0003003e,0x00000556,0x00000557,0x00060039,0x00000002,0x00000558,0x00000023,0x00000554,
  0x00000556,0x0003003e,0x0000055b,0x0000055a,0x00050041,0x00000007,0x0000055d,0x0000005f,
  0x0000012d,0x0004003d,0x00000006,0x0000055e,0x0000055d,0x0003003e,0x0000055c,0x0000055e,
  0x0003003e,0x0000055f,0x0000006a,0x00070039,0x00000006,0x00000560,0x0000000c,0x0000055b,
  0x0000055c,0x0000055f,0x0003003e,0x00000559,0x00000560,0x0003003e,0x00000562,0x0000055a,
  0x00050041,0x00000007,0x00000564,0x0000005f,0x0000012d,0x0004003d,0x00000006,0x00000565,
  0x00000564,0x0003003e,0x00000563,0x00000565,0x0003003e,0x00000566,0x0000006a,0x00070039,
  0x00000006,0x00000567,0x0000000c,0x00000562,0x00000563,0x00000566,0x0003003e,0x00000561,
  0x00000567,0x0004003d,0x00000006,0x00000568,0x00000559,0x00050084,0x00000006,0x00000569,
  0x00000568,0x00000093,0x0003003e,0x0000056a,0x00000569,0x00050041,0x00000007,0x0000056c,
  0x0000005d,0x0000033c,0x0004003d,0x00000006,0x0000056d,0x0000056c,0x0003003e,0x0000056b,
  0x0000056d,0x00060039,0x00000002,0x0000056e,0x0000001d,0x0000056a,0x0000056b,0x0004003d,
  0x00000006,0x0000056f,0x00000561,0x00050084,0x00000006,0x00000570,0x0000056f,0x00000093,
  0x0003003e,0x00000571,0x00000570,0x00050041,0x00000007,0x00000573,0x0000005d,0x00000343,
  0x0004003d,0x00000006,0x00000574,0x00000573,0x0003003e,0x00000572,0x00000574,0x00060039,
  0x00000002,0x00000575,0x0000001d,0x00000571,0x00000572,0x000100fd,0x000200f8,0x000003e6,
  0x00040039,0x00000002,0x00000577,0x0000001f,0x0004003d,0x00000006,0x00000579,0x0000005c,
  0x0003003e,0x00000578,0x00000579,0x0004003d,0x00000006,0x0000057b,0x0000005e,0x0003003e,
  0x0000057a,0x0000057b,0x00060039,0x00000002,0x0000057c,0x00000023,0x00000578,0x0000057a,
  0x0003003e,0x0000057e,0x000000ca,0x0003003e,0x0000057f,0x0000006a,0x0003003e,0x00000580,
  0x0000006a,0x00070039,0x00000006,0x00000581,0x0000000c,0x0000057e,0x0000057f,0x00000580,
  0x0003003e,0x0000057d,0x00000581,0x0003003e,0x00000583,0x000000ca,0x0003003e,0x00000584,
  0x0000006a,0x0003003e,0x00000585,0x0000006a,0x00070039,0x00000006,0x00000586,0x0000000c,
  0x00000583,0x00000584,0x00000585,0x0003003e,0x00000582,0x00000586,0x0004003d,0x00000006,
  0x00000587,0x0000057d,0x00050084,0x00000006,0x00000588,0x00000587,0x00000093,0x0003003e,
  0x00000589,0x00000588,0x00050041,0x00000007,0x0000058b,0x0000005f,0x0000033c,0x0004003d,
  0x00000006,0x0000058c,0x0000058b,0x0003003e,0x0000058a,0x0000058c,0x00060039,0x00000002,
  0x0000058d,0x0000001d,0x00000589,0x0000058a,0x0004003d,0x00000006,0x0000058e,0x00000582,
  0x00050084,0x00000006,0x0000058f,0x0000058e,0x00000093,0x0003003e,0x00000590,0x0000058f,
  0x00050041,0x00000007,0x00000592,0x0000005f,0x00000343,0x0004003d,0x00000006,0x00000593,
  0x00000592,0x0003003e,0x00000591,0x00000593,0x00060039,0x00000002,0x00000594,0x0000001d,
  0x00000590,0x00000591,0x000100fd,0x000200f8,0x000003e7,0x00040039,0x00000002,0x00000596,
  0x0000001f,0x0004003d,0x00000006,0x00000598,0x0000005c,0x0003003e,0x00000597,0x00000598,
  0x0004003d,0x00000006,0x0000059a,0x0000005e,0x0003003e,0x00000599,0x0000059a,0x00060039,
  0x00000002,0x0000059b,0x00000023,0x00000597,0x00000599,0x0003003e,0x0000059d,0x000000ca,
  0x0003003e,0x0000059e,0x0000006a,0x0003003e,0x0000059f,0x0000006a,0x00070039,0x00000006,
  0x000005a0,0x0000000c,0x0000059d,0x0000059e,0x0000059f,0x0003003e,0x0000059c,0x000005a0,
  0x0004003d,0x00000006,0x000005a1,0x0000059c,0x00050084,0x00000006,0x000005a2,0x000005a1,
  0x00000093,0x0003003e,0x000005a3,0x000005a2,0x00050041,0x00000007,0x000005a5,0x0000005f,
  0x0000033c,0x0004003d,0x00000006,0x000005a6,0x000005a5,0x0003003e,0x000005a4,0x000005a6,
  0x00060039,0x00000002,0x000005a7,0x0000001d,0x000005a3,0x000005a4,0x000100fd,0x000200f8,
  0x000003e8,0x00040039,0x00000002,0x000005a9,0x0000001f,0x0004003d,0x00000006,0x000005ab,
  0x0000005c,0x0003003e,0x000005aa,0x000005ab,0x0004003d,0x00000006,0x000005ad,0x0000005e,
  0x0003003e,0x000005ac,0x000005ad,0x00060039,0x00000002,0x000005ae,0x00000023,0x000005aa,
  0x000005ac,0x000100fd,0x000200f8,0x000003e9,0x00050041,0x00000007,0x000005b2,0x0000005f,
  0x0000033c,0x0004003d,0x00000006,0x000005b3,0x000005b2,0x0003003e,0x000005b1,0x000005b3,
  0x00050039,0x00000006,0x000005b4,0x00000051,0x000005b1,0x0003003e,0x000005b0,0x000005b4,
  0x0004003d,0x00000006,0x000005b5,0x000005b0,0x000500aa,0x00000062,0x000005b6,0x000005b5,
  0x0000006a,0x000300f7,0x000005b8,0x00000000,0x000400fa,0x000005b6,0x000005b7,0x000005c2,
  0x000200f8,0x000005b7,0x0004003d,0x00000006,0x000005ba,0x0000005c,0x0003003e,0x000005b9,
  0x000005ba,0x0004003d,0x00000040,0x000005bc,0x0000005d,0x0003003e,0x000005bb,0x000005bc,
  0x0004003d,0x00000006,0x000005be,0x0000005e,0x0003003e,0x000005bd,0x000005be,0x0004003d,
  0x00000040,0x000005c0,0x0000005f,0x0003003e,0x000005bf,0x000005c0,0x00080039,0x00000002,
  0x000005c1,0x00000058,0x000005b9,0x000005bb,0x000005bd,0x000005bf,0x000200f9,0x000005b8,
  0x000200f8,0x000005c2,0x0004003d,0x00000006,0x000005c4,0x000005b0,0x0003003e,0x000005c3,
  0x000005c4,0x0004003d,0x00000006,0x000005c6,0x0000005c,0x0003003e,0x000005c5,0x000005c6,
  0x0004003d,0x00000040,0x000005c8,0x0000005d,0x0003003e,0x000005c7,0x000005c8,0x0004003d,
  0x00000006,0x000005ca,0x0000005e,0x0003003e,0x000005c9,0x000005ca,0x00080039,0x00000002,
  0x000005cb,0x0000004b,0x000005c3,0x000005c5,0x000005c7,0x000005c9,0x000200f9,0x000005b8,
  0x000200f8,0x000005b8,0x000100fd,0x000200f8,0x000003ea,0x00040039,0x00000002,0x000005cd,
  0x0000001f,0x0004003d,0x00000006,0x000005cf,0x0000005c,0x0003003e,0x000005ce,0x000005cf,
  0x0004003d,0x00000006,0x000005d1,0x0000005e,0x0003003e,0x000005d0,0x000005d1,0x00060039,
  0x00000002,0x000005d2,0x00000023,0x000005ce,0x000005d0,0x0003003e,0x000005d4,0x00000524,
  0x00050041,0x00000007,0x000005d6,0x0000005f,0x0000012d,0x0004003d,0x00000006,0x000005d7,
  0x000005d6,0x0003003e,0x000005d5,0x000005d7,0x0003003e,0x000005d8,0x0000006a,0x00070039,
  0x00000006,0x000005d9,0x0000000c,0x000005d4,0x000005d5,0x000005d8,0x0003003e,0x000005d3,
  0x000005d9,0x0003003e,0x000005db,0x00000524,0x00050041,0x00000007,0x000005dd,0x0000005f,
  0x0000012d,0x0004003d,0x00000006,0x000005de,0x000005dd,0x0003003e,0x000005dc,0x000005de,
  0x0003003e,0x000005df,0x0000006a,0x00070039,0x00000006,0x000005e0,0x0000000c,0x000005db,
  0x000005dc,0x000005df,0x0003003e,0x000005da,0x000005e0,0x0003003e,0x000005e2,0x0000016a,
  0x00050041,0x00000007,0x000005e4,0x0000005d,0x0000012d,0x0004003d,0x00000006,0x000005e5,
  0x000005e4,0x0003003e,0x000005e3,0x000005e5,0x0003003e,0x000005e6,0x0000006a,0x00070039,
  0x00000006,0x000005e7,0x0000000c,0x000005e2,0x000005e3,0x000005e6,0x0003003e,0x000005e1,
  0x000005e7,0x0003003e,0x000005e8,0x00000093,0x0003003e,0x000005e9,0x0000006a,0x0003003e,
  0x000005ea,0x0000006a,0x00070039,0x00000006,0x000005eb,0x0000000c,0x000005e8,0x000005e9,
  0x000005ea,0x0004003d,0x00000006,0x000005ec,0x000005e1,0x00050084,0x00000006,0x000005ed,
  0x000005ec,0x00000093,0x0003003e,0x000005ee,0x000005ed,0x00050041,0x00000007,0x000005f0,
  0x0000005f,0x0000033c,0x0004003d,0x00000006,0x000005f1,0x000005f0,0x0003003e,0x000005ef,
  0x000005f1,0x00060039,0x00000002,0x000005f2,0x0000001d,0x000005ee,0x000005ef,0x0004003d,
  0x00000006,0x000005f3,0x000005d3,0x00050084,0x00000006,0x000005f4,0x000005f3,0x00000093,
  0x00050080,0x00000006,0x000005f5,0x000005f4,0x00000079,0x0004003d,0x00000006,0x000005f6,
  0x000005e1,0x00050084,0x00000006,0x000005f7,0x000005f6,0x00000093,0x00050080,0x00000006,
  0x000005f8,0x000005f7,0x00000079,0x0003003e,0x000005f9,0x000005f5,0x0003003e,0x000005fa,
  0x000005f8,0x00060039,0x00000002,0x000005fb,0x0000001d,0x000005f9,0x000005fa,0x0004003d,
  0x00000006,0x000005fc,0x000005da,0x00050084,0x00000006,0x000005fd,0x000005fc,0x00000093,
  0x00050080,0x00000006,0x000005fe,0x000005fd,0x00000079,0x0004003d,0x00000006,0x000005ff,
  0x000005e1,0x00050084,0x00000006,0x00000600,0x000005ff,0x00000093,0x00050080,0x00000006,
  0x00000601,0x00000600,0x000000c5,0x0003003e,0x00000602,0x000005fe,0x0003003e,0x00000603,
  0x00000601,0x00060039,0x00000002,0x00000604,0x0000001d,0x00000602,0x00000603,0x0004003d,
  0x00000006,0x00000605,0x000005d3,0x00050084,0x00000006,0x00000606,0x00000605,0x00000093,
  0x0003003e,0x00000607,0x00000606,0x00050041,0x00000007,0x00000609,0x0000005d,0x0000033c,
  0x0004003d,0x00000006,0x0000060a,0x00000609,0x0003003e,0x00000608,0x0000060a,0x00060039,
  0x00000002,0x0000060b,0x0000001d,0x00000607,0x00000608,0x0004003d,0x00000006,0x0000060c,
  0x000005da,0x00050084,0x00000006,0x0000060d,0x0000060c,0x00000093,0x0003003e,0x0000060e,
  0x0000060d,0x00050041,0x00000007,0x00000610,0x0000005d,0x00000343,0x0004003d,0x00000006,
  0x00000611,0x00000610,0x0003003e,0x0000060f,0x00000611,0x00060039,0x00000002,0x00000612,
  0x0000001d,0x0000060e,0x0000060f,0x000100fd,0x000200f8,0x000003eb,0x00040039,0x00000002,
  0x00000614,0x0000001f,0x0004003d,0x00000006,0x00000616,0x0000005c,0x0003003e,0x00000615,
  0x00000616,0x0004003d,0x00000006,0x00000618,0x0000005e,0x0003003e,0x00000617,0x00000618,
  0x00060039,0x00000002,0x00000619,0x00000023,0x00000615,0x00000617,0x00050041,0x00000007,
  0x0000061a,0x0000005d,0x0000012d,0x0004003d,0x00000006,0x0000061b,0x0000061a,0x00050041,
  0x00000007,0x0000061c,0x0000005f,0x0000012d,0x0004003d,0x00000006,0x0000061d,0x0000061c,
  0x000500aa,0x00000062,0x0000061e,0x0000061b,0x0000061d,0x000300f7,0x00000620,0x00000000,
  0x000400fa,0x0000061e,0x0000061f,0x0000062f,0x000200f8,0x0000061f,0x00050041,0x00000007,
  0x00000622,0x0000005d,0x0000033c,0x0004003d,0x00000006,0x00000623,0x00000622,0x0003003e,
  0x00000621,0x00000623,0x00050041,0x00000007,0x00000625,0x0000005f,0x0000033c,0x0004003d,
  0x00000006,0x00000626,0x00000625,0x0003003e,0x00000624,0x00000626,0x00060039,0x00000002,
  0x00000627,0x0000001d,0x00000621,0x00000624,0x00050041,0x00000007,0x00000629,0x0000005d,
  0x00000343,0x0004003d,0x00000006,0x0000062a,0x00000629,0x0003003e,0x00000628,0x0000062a,
  0x00050041,0x00000007,0x0000062c,0x0000005f,0x00000343,0x0004003d,0x00000006,0x0000062d,
  0x0000062c,0x0003003e,0x0000062b,0x0000062d,0x00060039,0x00000002,0x0000062e,0x0000001d,
  0x00000628,0x0000062b,0x000200f9,0x00000620,0x000200f8,0x0000062f,0x0003003e,0x00000631,
  0x0000016a,0x00050041,0x00000007,0x00000633,0x0000005f,0x0000012d,0x0004003d,0x00000006,
  0x00000634,0x00000633,0x0003003e,0x00000632,0x00000634,0x0003003e,0x00000635,0x0000006a,
  0x00070039,0x00000006,0x00000636,0x0000000c,0x00000631,0x00000632,0x00000635,0x0003003e,
  0x00000630,0x00000636,0x0003003e,0x00000638,0x0000016a,0x00050041,0x00000007,0x0000063a,
  0x0000005f,0x0000012d,0x0004003d,0x00000006,0x0000063b,0x0000063a,0x0003003e,0x00000639,
  0x0000063b,0x0003003e,0x0000063c,0x0000006a,0x00070039,0x00000006,0x0000063d,0x0000000c,
  0x00000638,0x00000639,0x0000063c,0x0003003e,0x00000637,0x0000063d,0x0003003e,0x0000063f,
  0x0000016a,0x00050041,0x00000007,0x00000641,0x0000005d,0x0000012d,0x0004003d,0x00000006,
  0x00000642,0x00000641,0x0003003e,0x00000640,0x00000642,0x0003003e,0x00000643,0x0000006a,
  0x00070039,0x00000006,0x00000644,0x0000000c,0x0000063f,0x00000640,0x00000643,0x0003003e,
  0x0000063e,0x00000644,0x0003003e,0x00000646,0x0000016a,0x00050041,0x00000007,0x00000648,
  0x0000005d,0x0000012d,0x0004003d,0x00000006,0x00000649,0x00000648,0x0003003e,0x00000647,
  0x00000649,0x0003003e,0x0000064a,0x0000006a,0x00070039,0x00000006,0x0000064b,0x0000000c,
  0x00000646,0x00000647,0x0000064a,0x0003003e,0x00000645,0x0000064b,0x0004003d,0x00000006,
  0x0000064c,0x00000630,0x00050084,0x00000006,0x0000064d,0x0000064c,0x00000093,0x0003003e,
  0x0000064e,0x0000064d,0x00050041,0x00000007,0x00000650,0x0000005d,0x0000033c,0x0004003d,
  0x00000006,0x00000651,0x00000650,0x0003003e,0x0000064f,0x00000651,0x00060039,0x00000002,
  0x00000652,0x0000001d,0x0000064e,0x0000064f,0x0004003d,0x00000006,0x00000653,0x00000637,
  0x00050084,0x00000006,0x00000654,0x00000653,0x00000093,0x0003003e,0x00000655,0x00000654,
  0x00050041,0x00000007,0x00000657,0x0000005d,0x00000343,0x0004003d,0x00000006,0x00000658,
  0x00000657,0x0003003e,0x00000656,0x00000658,0x00060039,0x00000002,0x00000659,0x0000001d,
  0x00000655,0x00000656,0x0004003d,0x00000006,0x0000065a,0x0000063e,0x00050084,0x00000006,
  0x0000065b,0x0000065a,0x00000093,0x0003003e,0x0000065c,0x0000065b,0x00050041,0x00000007,
  0x0000065e,0x0000005f,0x0000033c,0x0004003d,0x00000006,0x0000065f,0x0000065e,0x0003003e,
  0x0000065d,0x0000065f,0x00060039,0x00000002,0x00000660,0x0000001d,0x0000065c,0x0000065d,
  0x0004003d,0x00000006,0x00000661,0x00000645,0x00050084,0x00000006,0x00000662,0x00000661,
  0x00000093,0x0003003e,0x00000663,0x00000662,0x00050041,0x00000007,0x00000665,0x0000005f,
  0x00000343,0x0004003d,0x00000006,0x00000666,0x00000665,0x0003003e,0x00000664,0x00000666,
  0x00060039,0x00000002,0x00000667,0x0000001d,0x00000663,0x00000664,0x0004003d,0x00000006,
  0x00000668,0x00000630,0x00050084,0x00000006,0x00000669,0x00000668,0x00000093,0x00050080,
  0x00000006,0x0000066a,0x00000669,0x00000079,0x0004003d,0x00000006,0x0000066b,0x0000063e,
  0x00050084,0x00000006,0x0000066c,0x0000066b,0x00000093,0x00050080,0x00000006,0x0000066d,
  0x0000066c,0x00000079,0x0003003e,0x0000066e,0x0000066a,0x0003003e,0x0000066f,0x0000066d,
  0x00060039,0x00000002,0x00000670,0x0000001d,0x0000066e,0x0000066f,0x0004003d,0x00000006,
  0x00000671,0x00000630,0x00050084,0x00000006,0x00000672,0x00000671,0x00000093,0x00050080,
  0x00000006,0x00000673,0x00000672,0x000000c5,0x0004003d,0x00000006,0x00000674,0x00000645,
  0x00050084,0x00000006,0x00000675,0x00000674,0x00000093,0x00050080,0x00000006,0x00000676,
  0x00000675,0x00000079,0x0003003e,0x00000677,0x00000673,0x0003003e,0x00000678,0x00000676,
  0x00060039,0x00000002,0x00000679,0x0000001d,0x00000677,0x00000678,0x0004003d,0x00000006,
  0x0000067a,0x00000637,0x00050084,0x00000006,0x0000067b,0x0000067a,0x00000093,0x00050080,
  0x00000006,0x0000067c,0x0000067b,0x00000079,0x0004003d,0x00000006,0x0000067d,0x0000063e,
  0x00050084,0x00000006,0x0000067e,0x0000067d,0x00000093,0x00050080,0x00000006,0x0000067f,
  0x0000067e,0x000000c5,0x0003003e,0x00000680,0x0000067c,0x0003003e,0x00000681,0x0000067f,
  0x00060039,0x00000002,0x00000682,0x0000001d,0x00000680,0x00000681,0x0004003d,0x00000006,
  0x00000683,0x00000637,0x00050084,0x00000006,0x00000684,0x00000683,0x00000093,0x00050080,
  0x00000006,0x00000685,0x00000684,0x000000c5,0x0004003d,0x00000006,0x00000686,0x00000645,
  0x00050084,0x00000006,0x00000687,0x00000686,0x00000093,0x00050080,0x00000006,0x00000688,
  0x00000687,0x000000c5,0x0003003e,0x00000689,0x00000685,0x0003003e,0x0000068a,0x00000688,
  0x00060039,0x00000002,0x0000068b,0x0000001d,0x00000689,0x0000068a,0x000200f9,0x00000620,
  0x000200f8,0x00000620,0x000100fd,0x000200f8,0x000003ec,0x00040039,0x00000002,0x0000068d,
  0x0000001f,0x0004003d,0x00000006,0x0000068f,0x0000005c,0x0003003e,0x0000068e,0x0000068f,
  0x0004003d,0x00000006,0x00000691,0x0000005e,0x0003003e,0x00000690,0x00000691,0x00060039,
  0x00000002,0x00000692,0x00000023,0x0000068e,0x00000690,0x00050041,0x00000007,0x00000696,
  0x0000005f,0x00000075,0x0004003d,0x00000006,0x00000697,0x00000696,0x0003003e,0x00000695,
  0x00000697,0x00050041,0x00000007,0x00000699,0x0000005f,0x0000012d,0x0004003d,0x00000006,
  0x0000069a,0x00000699,0x0003003e,0x00000698,0x0000069a,0x00050041,0x00000007,0x0000069c,
  0x0000005f,0x00000694,0x0004003d,0x00000006,0x0000069d,0x0000069c,0x0003003e,0x0000069b,
  0x0000069d,0x00070039,0x00000006,0x0000069e,0x0000000c,0x00000695,0x00000698,0x0000069b,
  0x0003003e,0x00000693,0x0000069e,0x00050041,0x00000007,0x000006a1,0x0000005f,0x00000075,
  0x0004003d,0x00000006,0x000006a2,0x000006a1,0x0003003e,0x000006a0,0x000006a2,0x00050041,
  0x00000007,0x000006a4,0x0000005f,0x0000012d,0x0004003d,0x00000006,0x000006a5,0x000006a4,
  0x0003003e,0x000006a3,0x000006a5,0x00050041,0x00000007,0x000006a7,0x0000005f,0x00000694,
  0x0004003d,0x00000006,0x000006a8,0x000006a7,0x0003003e,0x000006a6,0x000006a8,0x00070039,
  0x00000006,0x000006a9,0x0000000c,0x000006a0,0x000006a3,0x000006a6,0x0003003e,0x0000069f,
  0x000006a9,0x0004003d,0x00000006,0x000006aa,0x00000693,0x00050084,0x00000006,0x000006ab,
  0x000006aa,0x00000093,0x0003003e,0x000006ac,0x000006ab,0x00050041,0x00000007,0x000006ae,
  0x0000005d,0x0000033c,0x0004003d,0x00000006,0x000006af,0x000006ae,0x0003003e,0x000006ad,
  0x000006af,0x00060039,0x00000002,0x000006b0,0x0000001d,0x000006ac,0x000006ad,0x0004003d,
  0x00000006,0x000006b1,0x0000069f,0x00050084,0x00000006,0x000006b2,0x000006b1,0x00000093,
  0x0003003e,0x000006b3,0x000006b2,0x00050041,0x00000007,0x000006b5,0x0000005d,0x00000343,
  0x0004003d,0x00000006,0x000006b6,0x000006b5,0x0003003e,0x000006b4,0x000006b6,0x00060039,
  0x00000002,0x000006b7,0x0000001d,0x000006b3,0x000006b4,0x000100fd,0x000200f8,0x000003ed,
  0x00040039,0x00000002,0x000006b9,0x0000001f,0x0004003d,0x00000006,0x000006bb,0x0000005e,
  0x0003003e,0x000006ba,0x000006bb,0x00050039,0x00000002,0x000006bc,0x00000010,0x000006ba,
  0x0003003e,0x000006be,0x00000077,0x0003003e,0x000006bf,0x0000006a,0x0003003e,0x000006c0,
  0x0000006a,0x00070039,0x00000006,0x000006c1,0x0000000c,0x000006be,0x000006bf,0x000006c0,
  0x0003003e,0x000006bd,0x000006c1,0x00050041,0x00000007,0x000006c3,0x0000005f,0x0000012d,
  0x0004003d,0x00000006,0x000006c4,0x000006c3,0x00060041,0x0000007b,0x000006c6,0x0000011f,
  0x00000075,0x000006c4,0x0004003d,0x00000006,0x000006c7,0x000006c6,0x0003003e,0x000006c5,
  0x000006c7,0x00050039,0x00000006,0x000006c8,0x0000004e,0x000006c5,0x0003003e,0x000006c2,
  0x000006c8,0x00050041,0x00000007,0x000006ca,0x0000005f,0x0000012d,0x0004003d,0x00000006,
  0x000006cb,0x000006ca,0x00050080,0x00000006,0x000006cc,0x000006cb,0x00000079,0x00060041,
  0x0000007b,0x000006ce,0x0000011f,0x00000075,0x000006cc,0x0004003d,0x00000006,0x000006cf,
  0x000006ce,0x0003003e,0x000006cd,0x000006cf,0x00050039,0x00000006,0x000006d0,0x0000004e,
  0x000006cd,0x0003003e,0x000006c9,0x000006d0,0x0004003d,0x00000006,0x000006d1,0x000006bd,
  0x00050084,0x00000006,0x000006d2,0x000006d1,0x00000093,0x00050080,0x00000006,0x000006d3,
  0x000006d2,0x00000079,0x0004003d,0x00000006,0x000006d4,0x000006c2,0x00050084,0x00000006,
  0x000006d5,0x000006d4,0x00000093,0x0003003e,0x000006d6,0x000006d3,0x0003003e,0x000006d7,
  0x000006d5,0x00060039,0x00000002,0x000006d8,0x0000001d,0x000006d6,0x000006d7,0x0004003d,
  0x00000006,0x000006d9,0x000006bd,0x00050084,0x00000006,0x000006da,0x000006d9,0x00000093,
  0x00050080,0x00000006,0x000006db,0x000006da,0x000000c5,0x0004003d,0x00000006,0x000006dc,
  0x000006c9,0x00050084,0x00000006,0x000006dd,0x000006dc,0x00000093,0x0003003e,0x000006de,
  0x000006db,0x0003003e,0x000006df,0x000006dd,0x00060039,0x00000002,0x000006e0,0x0000001d,
  0x000006de,0x000006df,0x0004003d,0x00000006,0x000006e1,0x000006bd,0x00050084,0x00000006,
  0x000006e2,0x000006e1,0x00000093,0x0004003d,0x00000006,0x000006e3,0x0000005c,0x00050084,
  0x00000006,0x000006e4,0x000006e3,0x00000093,0x0003003e,0x000006e5,0x000006e2,0x0003003e,
  0x000006e6,0x000006e4,0x00060039,0x00000002,0x000006e7,0x0000001d,0x000006e5,0x000006e6,
  0x000100fd,0x000200f8,0x000003ee,0x000100fd,0x00010038,0x00050036,0x00000062,0x00000065,
  0x00000000,0x00000063,0x00030037,0x00000007,0x00000064,0x000200f8,0x00000066,0x0004003d,
  0x00000006,0x000006ea,0x00000064,0x000500ae,0x00000062,0x000006ec,0x000006ea,0x000006eb,
  0x0004003d,0x00000006,0x000006ed,0x00000064,0x000500b2,0x00000062,0x000006ef,0x000006ed,
  0x000006ee,0x000500a7,0x00000062,0x000006f0,0x000006ec,0x000006ef,0x000200fe,0x000006f0,
  0x00010038,
};
// </generated>

// ic.comp's control words, in and out.
typedef struct {
  u32 sp, bump, free, label, fuel, err, why, state;
  u32 room, jcap, vcap, slice, spmax, pops, full;
} NtgCtl;

enum { NTG_STOPPED, NTG_SLICE, NTG_FULL, NTG_ROOM };

// The shader's buffers, by binding: the agents' words, the template store,
// guided copying's jobs and copies, the control words.
enum { NTG_M, NTG_T, NTG_J, NTG_V, NTG_C, NTG_BUFS };

typedef struct {
  VkBuffer       b;
  VkDeviceMemory mem;
  u32*           p;
  VkDeviceSize   size;
} NtgBuf;

#define NTG_IFNS(X) \
  X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
  X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) \
  X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define NTG_DFNS(X) \
  X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
  X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) \
  X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) \
  X(vkCreatePipelineLayout) X(vkCreateComputePipelines) X(vkCreateDescriptorPool) \
  X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) \
  X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkResetCommandBuffer) \
  X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdDispatch) X(vkCmdPipelineBarrier) \
  X(vkEndCommandBuffer) X(vkQueueSubmit) X(vkCreateFence) X(vkWaitForFences) X(vkResetFences)
#define NTG_DECL(f) static PFN_##f ntg_##f;
NTG_IFNS(NTG_DECL)
NTG_DFNS(NTG_DECL)

static struct {
  int              state;  // 0 not set up yet, 1 ready, -1 not to be used
  VkInstance       inst;
  VkPhysicalDevice pd;
  VkDevice         dev;
  VkQueue          q;
  VkPhysicalDeviceMemoryProperties mp;
  VkDeviceSize     range;  // the largest buffer a shader may see
  VkDescriptorSetLayout dl;
  VkPipelineLayout pl;
  VkPipeline       pipe;
  VkDescriptorPool dp;
  VkDescriptorSet  ds;
  VkCommandPool    cp;
  VkCommandBuffer  cb;
  VkFence          fence;
  bool             recorded;
  NtgBuf           buf[NTG_BUFS];
  u32              room, jcap, vcap;  // in agents, words, words
  u32              hi;     // agents past which the device's net is all zero
  u32              slice;  // pops a dispatch
  bool             fixed;  // the slice is TELOMARE_IC_GPU_SLICE's
  u64              dispatches, restarts, widened;
} ntg;

static bool ntg_setup(void) {
  const char* lib = getenv("TELOMARE_VULKAN");
  void* h = dlopen(lib != NULL ? lib : "libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (h == NULL) {
    ntg_say("no Vulkan loader (TELOMARE_VULKAN may name one)");
    return false;
  }
  PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
  PFN_vkCreateInstance create = gipa ? (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance") : NULL;
  VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "telomare",
                           .apiVersion = VK_API_VERSION_1_1};
  VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
  if (create == NULL || create(&ii, NULL, &ntg.inst) != VK_SUCCESS) {
    ntg_say("no Vulkan instance");
    return false;
  }
#define NTG_ILOAD(f) ntg_##f = (PFN_##f)gipa(ntg.inst, #f);
  NTG_IFNS(NTG_ILOAD)
  VkPhysicalDevice pds[16];
  u32 n = 16;
  ntg_vkEnumeratePhysicalDevices(ntg.inst, &n, pds);
  const char* want = getenv("TELOMARE_IC_GPU");
  int pick = -1;
  for (u32 i = 0; i < n && pick < 0; i += 1) {
    VkPhysicalDeviceProperties p;
    ntg_vkGetPhysicalDeviceProperties(pds[i], &p);
    bool gpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    if (want != NULL ? (u32)atoi(want) == i : gpu) {
      pick = (int)i;
      ntg.range = p.limits.maxStorageBufferRange;
    }
  }
  if (pick < 0) {
    ntg_say("no such Vulkan device (TELOMARE_IC_GPU=N picks device N)");
    return false;
  }
  ntg.pd = pds[pick];
  VkQueueFamilyProperties qs[16];
  u32 qn = 16;
  ntg_vkGetPhysicalDeviceQueueFamilyProperties(ntg.pd, &qn, qs);
  int qf = -1;
  for (u32 i = 0; i < qn && qf < 0; i += 1) {
    if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      qf = (int)i;
    }
  }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = (u32)qf,
                                .queueCount = 1, .pQueuePriorities = &prio};
  VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qi};
  if (qf < 0 || ntg_vkCreateDevice(ntg.pd, &di, NULL, &ntg.dev) != VK_SUCCESS) {
    ntg_say("no Vulkan device that computes");
    return false;
  }
#define NTG_DLOAD(f) ntg_##f = (PFN_##f)ntg_vkGetDeviceProcAddr(ntg.dev, #f);
  NTG_DFNS(NTG_DLOAD)
  ntg_vkGetDeviceQueue(ntg.dev, (u32)qf, 0, &ntg.q);
  ntg_vkGetPhysicalDeviceMemoryProperties(ntg.pd, &ntg.mp);
  VkDescriptorSetLayoutBinding lb[NTG_BUFS];
  for (u32 i = 0; i < NTG_BUFS; i += 1) {
    lb[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
  }
  VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                        .bindingCount = NTG_BUFS, .pBindings = lb};
  VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                    .pSetLayouts = &ntg.dl};
  VkShaderModuleCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof ntg_spirv,
                                 .pCode = ntg_spirv};
  VkShaderModule sm;
  if (ntg_vkCreateDescriptorSetLayout(ntg.dev, &li, NULL, &ntg.dl) != VK_SUCCESS
      || ntg_vkCreatePipelineLayout(ntg.dev, &pli, NULL, &ntg.pl) != VK_SUCCESS
      || ntg_vkCreateShaderModule(ntg.dev, &si, NULL, &sm) != VK_SUCCESS) {
    ntg_say("the shader's layout or module failed");
    return false;
  }
  VkComputePipelineCreateInfo cpi = {
    .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = sm, .pName = "main"},
    .layout = ntg.pl};
  VkResult r = ntg_vkCreateComputePipelines(ntg.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &ntg.pipe);
  ntg_vkDestroyShaderModule(ntg.dev, sm, NULL);
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NTG_BUFS};
  VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
                                    .poolSizeCount = 1, .pPoolSizes = &ps};
  VkCommandPoolCreateInfo cpo = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                 .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = (u32)qf};
  VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (r != VK_SUCCESS || ntg_vkCreateDescriptorPool(ntg.dev, &dpi, NULL, &ntg.dp) != VK_SUCCESS
      || ntg_vkCreateCommandPool(ntg.dev, &cpo, NULL, &ntg.cp) != VK_SUCCESS
      || ntg_vkCreateFence(ntg.dev, &fi, NULL, &ntg.fence) != VK_SUCCESS) {
    ntg_say("the shader's pipeline failed");
    return false;
  }
  VkDescriptorSetAllocateInfo dai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = ntg.dp,
                                     .descriptorSetCount = 1, .pSetLayouts = &ntg.dl};
  VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = ntg.cp,
                                     .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
  if (ntg_vkAllocateDescriptorSets(ntg.dev, &dai, &ntg.ds) != VK_SUCCESS
      || ntg_vkAllocateCommandBuffers(ntg.dev, &cai, &ntg.cb) != VK_SUCCESS) {
    ntg_say("the shader's descriptors failed");
    return false;
  }
  const char* sl = getenv("TELOMARE_IC_GPU_SLICE");
  ntg.fixed = sl != NULL && atoi(sl) > 0;
  ntg.slice = ntg.fixed ? (u32)atoi(sl) : 1u << 16;
  ntg.jcap  = 1u << 16;
  ntg.vcap  = 1u << 16;
  return true;
}

// Host-visible, coherent memory, cached if there is such (the host reads
// the net back).
static int ntg_memtype(u32 bits) {
  const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  int got = -1;
  for (u32 t = 0; t < ntg.mp.memoryTypeCount; t += 1) {
    VkMemoryPropertyFlags f = ntg.mp.memoryTypes[t].propertyFlags;
    if ((bits >> t & 1) && (f & need) == need) {
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
        return (int)t;
      }
      got = got < 0 ? (int)t : got;
    }
  }
  return got;
}

// Buffer i with room for `size` bytes at least: a new one, twice as big as
// needed up to a power of two, mapped for good, when the old is too small.
static bool ntg_buf(u32 i, VkDeviceSize size) {
  NtgBuf* b = &ntg.buf[i];
  if (b->size >= size) {
    return true;
  }
  VkDeviceSize s = 4096;
  while (s < size) {
    s *= 2;
  }
  if (s > ntg.range) {
    return false;
  }
  if (b->b != VK_NULL_HANDLE) {
    ntg_vkDestroyBuffer(ntg.dev, b->b, NULL);
    ntg_vkFreeMemory(ntg.dev, b->mem, NULL);
    *b = (NtgBuf){0};
  }
  VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = s,
                           .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
  if (ntg_vkCreateBuffer(ntg.dev, &bi, NULL, &b->b) != VK_SUCCESS) {
    return false;
  }
  VkMemoryRequirements mr;
  ntg_vkGetBufferMemoryRequirements(ntg.dev, b->b, &mr);
  int t = ntg_memtype(mr.memoryTypeBits);
  VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
                             .memoryTypeIndex = (u32)t};
  void* p = NULL;
  if (t < 0 || ntg_vkAllocateMemory(ntg.dev, &ai, NULL, &b->mem) != VK_SUCCESS
      || ntg_vkBindBufferMemory(ntg.dev, b->b, b->mem, 0) != VK_SUCCESS
      || ntg_vkMapMemory(ntg.dev, b->mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
    return false;
  }
  b->p    = (u32*)p;
  b->size = s;
  VkDescriptorBufferInfo dbi = {b->b, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ntg.ds, .dstBinding = i,
                            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            .pBufferInfo = &dbi};
  ntg_vkUpdateDescriptorSets(ntg.dev, 1, &w, 0, NULL);
  ntg.recorded = false;
  if (i == NTG_M) {
    ntg.hi = (u32)(s / 32);  // new memory: anything in it
  }
  return true;
}

// One dispatch of one invocation, its writes then visible to the host.
static void ntg_record(void) {
  VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
  ntg_vkResetCommandBuffer(ntg.cb, 0);
  ntg_vkBeginCommandBuffer(ntg.cb, &bi);
  ntg_vkCmdBindPipeline(ntg.cb, VK_PIPELINE_BIND_POINT_COMPUTE, ntg.pipe);
  ntg_vkCmdBindDescriptorSets(ntg.cb, VK_PIPELINE_BIND_POINT_COMPUTE, ntg.pl, 0, 1, &ntg.ds, 0, NULL);
  ntg_vkCmdDispatch(ntg.cb, 1, 1, 1);
  ntg_vkCmdPipelineBarrier(ntg.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                           NULL, 0, NULL);
  ntg_vkEndCommandBuffer(ntg.cb);
  ntg.recorded = true;
}

// One dispatch. The slice follows its time, kept between a tenth of a second
// and a second, far under what loses the device (some 8 s on delfos's Iris
// Xe), and at most 2^18 pops, unless TELOMARE_IC_GPU_SLICE fixed it. (One
// rule is not cut: a guided copy of a million agents would take seconds.)
static bool ntg_dispatch(NtgCtl* c) {
  if (!ntg.recorded) {
    ntg_record();
  }
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ntg.cb};
  if (ntg_vkQueueSubmit(ntg.q, 1, &si, ntg.fence) != VK_SUCCESS) {
    return false;
  }
  VkResult r = ntg_vkWaitForFences(ntg.dev, 1, &ntg.fence, VK_TRUE, UINT64_MAX);
  ntg_vkResetFences(ntg.dev, 1, &ntg.fence);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  ntg.dispatches += 1;
  double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
  if (!ntg.fixed && c->state == NTG_SLICE) {
    if (ms < 100 && ntg.slice < (1u << 18)) {
      ntg.slice *= 2;
    } else if (ms > 1000 && ntg.slice > 1024) {
      ntg.slice /= 2;
    }
    c->slice = ntg.slice;
  }
  return r == VK_SUCCESS;
}

// More room for the net, within a call (the shader stopped before a rule
// that may not fit): a buffer twice as big, with the words of the old one
// that can be nonzero (below the cap, the bump and the stack's high-water
// mark), and zero past them.
static bool ntg_widen(Nt* x, NtgCtl* c) {
  u32 top = x->cap > c->bump ? x->cap : c->bump;
  top = top > c->spmax ? top : c->spmax;
  NtgBuf old = ntg.buf[NTG_M];
  ntg.buf[NTG_M] = (NtgBuf){0};
  if (!ntg_buf(NTG_M, (VkDeviceSize)ntg.room * 64)) {
    ntg.buf[NTG_M] = old;
    return false;
  }
  NtgBuf* b = &ntg.buf[NTG_M];
  memcpy(b->p, old.p, (size_t)top * 32);
  memset(b->p + (size_t)top * 8, 0, (size_t)(b->size - (VkDeviceSize)top * 32));
  ntg_vkDestroyBuffer(ntg.dev, old.b, NULL);
  ntg_vkFreeMemory(ntg.dev, old.mem, NULL);
  ntg.hi = top;
  ntg.room *= 2;
  ntg.widened += 1;
  c->room = ntg.room;
  return true;
}

// The template store's words, all of its block.
static u64 ntg_tn(Nt* x) {
  return 2ull << blk_span(x->tt);
}

// One call on the GPU. False: the device could not run it, and nothing was
// touched.
static bool ntg_call(Nt* x) {
  u64 tn = ntg_tn(x);
  if (ntg.room < 2 * x->cap || ntg.room < (1u << 18)) {
    ntg.room = 2 * x->cap > (1u << 18) ? 2 * x->cap : 1u << 18;
  }
  for (;;) {
    if (!ntg_buf(NTG_M, (VkDeviceSize)ntg.room * 32) || !ntg_buf(NTG_T, tn * 4)
        || !ntg_buf(NTG_J, (VkDeviceSize)ntg.jcap * 4) || !ntg_buf(NTG_V, (VkDeviceSize)ntg.vcap * 4)
        || !ntg_buf(NTG_C, sizeof(NtgCtl))) {
      ntg_say("a net too big for the device");
      return false;
    }
    u32* m = ntg.buf[NTG_M].p;
    memcpy(m, x->m, (size_t)x->cap * 32);
    if (ntg.hi > x->cap) {
      memset(m + (size_t)x->cap * 8, 0, (size_t)(ntg.hi - x->cap) * 32);
    }
    ntg.hi = x->cap;
    memcpy(ntg.buf[NTG_T].p, x->t, tn * 4);
    NtgCtl* c = (NtgCtl*)ntg.buf[NTG_C].p;
    *c = (NtgCtl){x->sp, x->bump, x->free, x->label, x->fuel, x->err, 0, NTG_SLICE,
                  ntg.room, ntg.jcap, ntg.vcap, ntg.slice, x->sp, 0, 0};
    while (c->state == NTG_SLICE || c->state == NTG_ROOM) {
      if (c->state == NTG_ROOM && !ntg_widen(x, c)) {
        ntg_say("a net too big for the device");
        return false;
      }
      if (!ntg_dispatch(c)) {
        ntg.state = -1;
        ntg_say("the device was lost");
        return false;
      }
    }
    u32 top = c->bump > c->spmax ? c->bump : c->spmax;
    ntg.hi = top > ntg.hi ? top : ntg.hi;
    if (c->state == NTG_STOPPED) {
      while (x->cap < top) {
        nt_grow(x);
      }
      // past top the shader wrote nothing: those words are the host's still
      // (the buffer may be a wider one than the call began with)
      memcpy(x->m, ntg.buf[NTG_M].p, (size_t)top * 32);
      u32 map = x->t[1];
      if (map < tn) {
        memcpy(x->t + map, ntg.buf[NTG_T].p + map, (tn - map) * 4);
      }
      x->sp = c->sp; x->bump = c->bump; x->free = c->free; x->label = c->label;
      x->fuel = c->fuel; x->err = c->err; x->why = c->why;
      return true;
    }
    ntg.restarts += 1;
    if (c->full & 1) {
      ntg.room *= 2;
    }
    if (c->full & 2) {
      ntg.jcap *= 2;
    }
    if (c->full & 4) {
      ntg.vcap *= 2;
    }
  }
}

static bool ntg_loop(Nt* x) {
  if (ntg.state == 0) {
    ntg.state = ntg_setup() ? 1 : -1;
  }
  return ntg.state > 0 && ntg_call(x);
}

// TELOMARE_IC_REPORT's line for a call, after its time.
static void ntg_report(void) {
  fprintf(stderr, ", %llu dispatches, %llu widenings and %llu restarts so far, slice %u",
          (unsigned long long)ntg.dispatches, (unsigned long long)ntg.widened, (unsigned long long)ntg.restarts,
          ntg.slice);
}

#else

static bool ntg_loop(Nt* x) {
  (void)x;
  ntg_say("this telomare was built without Vulkan's headers");
  return false;
}

static void ntg_report(void) {}

#endif

// Which loop runs: the assembly on x86-64, unless TELOMARE_IC_LOOP=c asks
// for C's (to compare them, and so the tests run both), =prof for C's
// measuring how parallel a run is, or =gpu for the GPU's (P8 N5, above);
// with TELOMARE_IC_THREADS=N, N threads (P8 N4, above).
// TELOMARE_IC_REPORT times every call's loop.
static int nt_loop_kind(void) {
  static int k = -1;
  if (k < 0) {
    const char* v = getenv("TELOMARE_IC_LOOP");
    k = v == NULL ? 0 : strcmp(v, "c") == 0 ? 1 : strcmp(v, "prof") == 0 ? 2 : strcmp(v, "gpu") == 0 ? 3 : 0;
  }
  return k;
}

static void nt_loop_one(Nt* x) {
  int k = nt_loop_kind();
  if (k == 3) {
    if (ntg_loop(x)) {
      return;
    }
    k = 0;
  }
  if (k == 2) {
    nt_reduce_prof(x);
    return;
  }
#if defined(__x86_64__)
  if (k == 0) {
    nt_reduce_x64(x);
    return;
  }
#endif
  nt_reduce(x);
}

static void nt_loop(Nt* x) {
  u32 n = ntp_threads();
  if (n > 0) {
    ntp_reduce(x, n);
    // what is left runs on one loop only when the fuel ran short
    if (x->err != 0 || x->sp == 0 || !atomic_load(&ntp_sh.dry)) {
      return;
    }
  }
  if (!nt_report()) {
    nt_loop_one(x);
    return;
  }
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  nt_loop_one(x);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  const char* names[4] = {"asm", "c", "prof", "gpu"};
  fprintf(stderr, "ic %s: %.2f ms", names[nt_loop_kind()],
          (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
  if (nt_loop_kind() == 3) {
    ntg_report();
  }
  fputc('\n', stderr);
}

Term nt_reduce_run(Env e, Term* f, IoWork* w) {
  Nt x = {0};
  x.e  = e;
  x.mt = f[0];
  x.tt = f[1];
  if (!blk_shr(f[0]) && !blk_shr(f[1])) {
    x.m     = (u32*)blk_ptr(e.mem, blk_loc(e.mem, f[0]), 0);
    x.t     = (u32*)blk_ptr(e.mem, blk_loc(e.mem, f[1]), 0);
    x.sp    = (u32)f[2];
    x.bump  = (u32)f[3];
    x.free  = (u32)f[4];
    x.label = (u32)f[5];
    x.fuel  = (u32)f[6];
    x.err   = (u32)f[7];
    x.cap   = (u32)f[8];
    nt_loop(&x);
    free(x.js);
    free(x.vs);
  } else {
    // a shared block (BLK_SHR) is not ours to write: Bend fires them all
    x.sp = (u32)f[2]; x.bump = (u32)f[3]; x.free = (u32)f[4]; x.label = (u32)f[5];
    x.fuel = (u32)f[6]; x.err = (u32)f[7]; x.cap = (u32)f[8];
  }
  return io_tup(e, x.mt, io_tup(e, f[1], io_tup(e, (Term)x.sp, io_tup(e, (Term)x.bump,
         io_tup(e, (Term)x.free, io_tup(e, (Term)x.label, io_tup(e, (Term)x.fuel,
         io_tup(e, (Term)x.err, io_tup(e, (Term)x.cap, (Term)x.why)))))))));
}

static void __attribute__((constructor)) nt_reduce_use(void) {
  io_eff(CID(nt.reduce), nt_reduce_run);
}
