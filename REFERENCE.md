# PySFBox — keyword reference

A lookup reference for the PySFBox input language: every `key : name : parameter : value`
keyword the program accepts, its allowed values, defaults, and what it computes.
PySFBox reads the Namics/sfbox input format and writes Namics `.kal`/`.pro` output,
so this doubles as a compatibility map. Modelled on the sfbox manual, but generated
from — and verified against — the PySFBox source.

For narrative introductions to the physics and the solver see `README.md`.
Unsupported features raise a clear `NotImplementedError` naming the feature;
unknown output properties print `NiN` — never a silently wrong number.

**Contents**

1. [Introduction, the input file, and tips](#introduction-the-input-file-and-tips)
2. [Lattice (`lat`)](#lattice-lat)
3. [Monomers (`mon`)](#monomers-mon)
4. [Molecules (`mol`)](#molecules-mol)
5. [Weak/multistate charges (`state`, `reaction`)](#weakmultistate-charges-state-reaction)
6. [System (`sys`) and solver (`newton`)](#system-sys-and-solver-newton)
7. [Output (`output`, `kal`, `pro`) and what it means](#output-output-kal-pro-and-what-it-means)
8. [Scans, search, ranges, and aliases (`var`, `search`, ranges, `alias`)](#scans-search-ranges-and-aliases-var-search-ranges-alias)
9. [Example inputs](#example-inputs)

---

## Introduction, the input file, and tips

### What PySFBox is

PySFBox is a pure-Python/NumPy reimplementation of the Scheutjens–Fleer
self-consistent-field (SF-SCF) lattice theory for polymers, surfactants and
(weak/strong) electrolytes at interfaces. It **reads the Namics/sfbox
`key : name : parameter : value` input format and writes the same `.kal` and
`.pro` output files**, so existing input files, analysis scripts and course
material keep working without a C++ toolchain. The only dependency on the
default path is NumPy (Python ≥ 3.9).

It is validated against the compiled Namics — dozens of regression cases agree
with the C++ oracle at or near machine precision, and a 28-case teaching set
reproduces Namics output case for case. Where the C++ code has a confirmed bug,
PySFBox implements the corrected physics instead.

### Running

```bash
pysfbox my_input.in                 # writes my_input.kal / my_input.pro
pysfbox a.in b.in c.in              # several files, ONE process
pysfbox -j a.in b.in c.in           # several files in parallel processes
pysfbox -j8 a.in b.in c.in          # ... on exactly 8 worker processes
pysfbox -h                          # short usage message
```

(`pysfbox` is the command that `pip install pysfbox` puts on the PATH; from a
source checkout without installing, `python -m pysfbox` is the same runner.)

- Output files are written **next to each input file** (same directory, base
  name with `.kal` / `.pro`), exactly as Namics does.
- Passing **several files runs them in one process** (`for path in args: run_file(path)`),
  each announced with `== <path>`.
- **`-j[N]` runs independent files in parallel**, one file per worker process
  (each writes its own `.kal`/`.pro`; on macOS with Accelerate and the
  default thread setting byte-identical to a run on its own, with other BLAS
  libraries such as OpenBLAS or MKL, whose sums depend on the thread count,
  equal to the convergence floor, ~1e-8 relative, and a stiff input may take
  another solver path to the same state). A
  bare `-j` uses every CPU of a Slurm allocation (`SLURM_CPUS_PER_TASK`, else
  a single-valued `SLURM_JOB_CPUS_PER_NODE`; never more than the CPUs the
  process is bound to) and otherwise the CPUs this
  process may run on (Linux affinity, else the CPU count) minus one, leaving a
  core free on a personal machine; one stderr line says how many workers run
  and where the number came from. A failing file is reported and the others
  run on; a worker process that dies (killed, out of memory) fails the files
  not yet finished instead of hanging the run (exit status 1 either way).
  `-j0` or a non-number exits with status 2. Workers are fresh processes (`spawn`) with
  one BLAS/OpenMP thread each (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` set to 1
  unless you set them yourself), so N workers do not start N × cores threads.
  On macOS `VECLIB_MAXIMUM_THREADS` is set to 2 instead: a single-threaded
  Accelerate matrix product rounds differently from the default
  multithreaded one on large lattices, and two threads keep a worker's
  arithmetic identical to the serial run at no measurable cost.
- **On a cluster** run one Slurm job that asks for many CPUs and passes all
  files to one `-j` (`#SBATCH --cpus-per-task=32` + `pysfbox -j *.in`) rather
  than one tiny job per file: the scheduler overhead and the per-process start
  disappear, and `-j` fills exactly the allocation. Use a job array only for
  sets too large for one node, each array task running `-j` on its share of
  the files.

### The input file

An input file is a sequence of lines, each of the form

```
key : name : parameter : value
```

parsed by splitting on `:`; a data line needs **at least four colon-separated
fields** (a line with fewer raises `cannot parse input line: '…'`). The `name`
is the object's label (a monomer name, molecule name, lattice name, …); the
`value` is everything after the third colon (so a value may itself contain a
colon). The order of lines within one calculation is irrelevant.

The top-level keys:

| key | governs | reference section |
|---|---|---|
| `lat` | lattice: geometry, gradients, layers, boundaries, bondlength | Lattice |
| `mon` | segments: freedom, ranges, chi, valence, epsilon, states | Monomers |
| `state` | internal states of a segment (weak charges) | States |
| `reaction` | equilibria between states (weak charges) | Reactions |
| `mol` | molecules: composition/architecture, freedom, phibulk/theta | Molecules |
| `sys` | global options (e.g. `initial_guess`) | System |
| `newton` | solver controls (tolerance, iterationlimit, deltamax, method) | Newton/solver |
| `output` | output files and what they contain | Output |
| `var` | parameter scans and `search`/super-iteration | Varying parameters |
| `alias` | `#N#` text substitution | (below) |

**Typo guard** — lines that nothing will consume are reported once per file,
before the first calculation, as `warning: input: …` lines, each with a
did-you-mean suggestion: an unknown top-level key (`newtno : …`), an
unrecognized parameter under a known key (`newton : n : tolerence : …`), and
— the classic silent failure — a `chi_X` naming a monomer or state that is
never declared (which would otherwise run as chi = 0; Namics rejects it
outright). Naming a MOLECULE in a chi (`chi_water` for a `mol : water`) gets
its own message: chi couples monomers/states, use the segment name(s) from
the composition. `text`/`compress` under any output block other than
`output : sfbz` are reported as ignored there. These are **warnings, not
errors** — inputs written for the classic SFBox dialect keep running, now
with a notification instead of silence. A few Namics-only parameters that
PySFBox deliberately accepts and ignores stay silent: `mol : save_memory`,
the `newton` verbosity/step and hessian-tuning knobs
(`e_info`/`i_info`/`s_info`/`t_info`/`deltamin`,
`n_iterations_for_hessian`/`min_accuracy_for_hessian`/`max_fr_reverse_direction`),
`var : type`/`output_name`, the `append` and `DOS` parameters of an
output block, and
`sys : overflow_protection` (log-domain propagation makes overflow
protection always-on here). Property names under `kal`/`pro`/`dist` stay an
open set — an unknown property still prints `NiN` plus a warning at output
time, exactly like Namics.

**Comments** — `//` starts a comment: everything from `//` to the end of the
line is ignored, whether the line is all comment or the `//` appears mid-line.
Blank lines are ignored.

```
// this whole line is a comment
mon : A : chi - B : 0.5   // and this trailing part is ignored
```

**`start` blocks** — the word `start` on its own line (case-insensitive) closes
one calculation and begins the next. **Settings accumulate across `start`
blocks**: a later block adds to, or overrides (last value wins), the settings of
earlier ones — so a scan of one parameter is just that line repeated with a new
value before each `start`. A trailing `start` is optional; the final block is
run whether or not it is present.

```
mol : water : theta : 0.25
start
mol : water : theta : 0.5     // everything else carried over from above
start
```

Internally each parameter stores a **list** of values (a parameter may legally
repeat, e.g. several output-spec lines); normal settings use override semantics
(the last value), output specs use the whole list.

**`alias` (`#N#` substitution)** — `alias : X : value : v` defines a
textual substitution: every `#X#` in a field of the substitution scope (the
exact list is under `alias` in "Scans, search, ranges, and aliases"; in short a
composition string, an `n_layers` value, ANY `mon`/`mol` value — `chi_X`,
`seg_size`, ranges, `theta`, `phibulk`, … — and the `sys` and `newton` values)
is replaced by `v` before that field is parsed. **Alias expressions:** the
hashes may also hold an arithmetic expression of alias names and numbers —
`+ - * /`, `^` (power) and parentheses, e.g. `#N*2#`, `#1.9/S^3#` or
`#(A+B)/2#` — so one scanned alias can drive several keywords through
different formulas; an unknown alias name inside an expression raises with
the name. The result is written as an integer only when it lies within 1e-9
relative of a nonzero integer (`#S*100#` with S = 0.29 is `29`, not
28.999999999999996) or is zero up to the round-off of a `+`/`-`; every other
value is written in full (`#10^-P#` at P = 10 is `1e-10`). The solvent-size
continuation at fixed per-molecule chi' = v·chi is `mon : S : seg_size : #S#`
plus `mon : A : chi_S : #1.9/S^3#`, scanned over `alias-S`. Useful for a chain
length used in several places, and an alias can itself be the scanned quantity
(`var : alias-X : scan : value`, or the `scan : X-value` shorthand on any `var`
block, e.g. `var : mol-pol : scan : N-value`).

```
alias : N : value : 100
mol : poly : composition : (A)#N#      // becomes (A)100
```

**Entering numbers** — fields are parsed with Python's `float()`: scientific
notation (`1e-6`, `6.02E23`) and a leading dot (`.34`) are accepted, and an
unparseable value (a stray `e-10` typo) raises naming the value. The one
exception is the numeric **`newton`** keys (`tolerance`, `iterationlimit`,
`deltamax`, `m` and the `super_*` keys): there, as in Namics'
`Input::Get_Real`, a value counts as numeric only if it starts with a digit (or
`-` then a digit), and anything else (`.5`, `e-10`, an undefined `#TOL#`) falls
back to the solver default. Namics does that silently; PySFBox prints one
`warning: newton : ... is not a number ... using the default` line per value.

### Output file naming

`.kal` rows accumulate one line per calculation / var step (reals as `%.16e`,
ints as `%i`). `.pro` files are numbered from the input base name (like
Namics, except the first scan step — see the note under File numbering):

| situation | `.pro` file name |
|---|---|
| single calculation, no scan | `base.pro` |
| single calculation, var scan | `base_<step>.pro` |
| multiple `start` blocks, no scan | `base_<start>.pro` |
| multiple `start` blocks + scan | `base_<start>_<step>.pro` |

### Tips & troubleshooting

**Achieving / speeding up convergence.** The SF equations are highly nonlinear
and no method guarantees convergence. The most effective tool is a
**warm-started `var` scan**: within a scan (and across `start` blocks) each step
starts from the previous converged solution, so ramping a hard parameter (a
co-solvent, chi, wall separation) gently into a stiff regime is the documented
way in. When only `n_layers` changes, the previous potentials are remapped onto
the new grid; on 2-D/3-D lattices (`n_layers_x/y/z`, or a box whose axes are
swapped at the same total size) the lower-wall and upper-wall halves are kept
separately along every axis, so each kept cell stays at its lattice
coordinate. When a start adds or removes a species on the same grid, the
potentials are copied by species name and the new species start at u = 0
(Namics does the same); when the electrostatic potential or a `delta`
constraint is switched on or off, every other block keeps its value and the
new one starts at 0. A start that cannot be warm-started (the grid AND the
unknowns' layout changed together, or `FJC_choices` changed) says so and starts
cold. Large cells converge more easily from below: if a cold start of a
big box stalls (e.g. a large sphere around a long charged chain at low
salt), run the `n_layers` ladder from the smallest cell up, so each step
starts from the remapped previous solution. From the third scan step a
secant extrapolation predicts the next step; where the profiles respond
nonlinearly to the scanned parameter (an interface moving through the
lattice, a stiff charged ladder) the predicted guess can be worse than the
previous solution itself and cost several times the iterations, and
`var : ... : extrapolate : false` switches it off for that scan. These only shape the initial guess and cannot change what a converged
solution satisfies — but where several solutions exist (a symmetry-broken slab
vs the uniform root) the seed picks the branch. For self-assembling structures
an analytic starting field helps:
`sys : <name> : initial_guess : polymer_adsorption / membrane / micelle`
(honored on the first calculation only, as in Namics). `initial_guess : file`
instead warm-starts from an external, previously converged φ(z) profile
(`guess_inputfile`, a `.pro` file, possibly from a wholly separate
calculation); see the System (`sys`) section below for the mechanism and its
limitations (same grid only; geometry is not checked). If the solver stalls,
lower `newton : … : deltamax` (the largest step it may take; default 0.1).

**Live progress line.** When stderr is an interactive terminal, long
solves show a single self-updating line — stage, iteration, `max|g|`, and
the accepted step `alpha` — so you can tell a slowly-converging
calculation from a diverging one mid-solve. It never appears in
redirected/CI output, never touches stdout or the output files, and
`PYSFBOX_NO_PROGRESS=1` disables it.

**Overflows can't happen.** Every propagator runs in the log domain with lazy
renormalisation, so long or strongly adsorbing chains cannot overflow to
`NaN` — there is **no `overflow_protection` switch to set** (it is always on).
This is a hard project invariant; a chain that overflowed in classic sfbox
simply propagates finitely here. The renormalisation bounds each propagator
row's maximum, not its tail: a chain whose statistical weight varies by more
than double precision's range (~1e308) *within* one row (a long, strongly
charged chain pinned in a large low-salt cell) fails loudly, with
`propagator died at segment s` and that explanation, or, if only part of the
tail is lost, with the input audit's restricted-amount error below; a
smaller cell or more salt helps.

**Unknown keywords, unknown output, non-convergence.**

- Keys and parameters PySFBox does not consume are simply ignored (the parser
  stores every line; only the ones it understands are read). An **unknown
  `newton` `method`** prints a `note:` and falls back to the default
  solver. An `engine` other than `numpy` raises instead
  (`engine` is not a Namics keyword, and a requested engine never falls back
  silently): this release has only the `numpy` engine.
- An **unknown output property** is written as `NiN` in the `.kal` (and skipped
  in the `.pro`), with a `warning:` on the console — like Namics. A known
  property that has no value for this state is also `NiN`, but with a
  `note:` giving the reason instead of the `unknown` warning.
- A **genuinely unsupported feature raises `NotImplementedError`** naming the
  feature and the alternative (e.g. "use the full Namics"), never a silently
  wrong number.
- **Non-convergence raises `RuntimeError`** with actionable advice, e.g.
  `no convergence in <N> iterations (max|g| = …); try a smaller deltamax`. A run
  whose restricted `theta` values exceed what the box can hold in equilibrium
  raises `converged to a state with negative solvent bulk fraction …`. In a
  `search` (super-iteration), a failed inner solve reports the probe value and
  start, suggests a smaller `super_deltamax` when the probe step was large
  (the bracket probes by a factor 1 + `super_deltamax`), and otherwise points
  at an unreachable/non-monotone target. A failure at the search's FIRST
  probe (the start value itself, before any search step) names the scan
  step instead: the change since the previous converged state is too large,
  declare a finer scan step.
- **Post-solve input audit.** A converged residual proves the field
  equations hold, not that every requirement of the input does, so every
  accepted state is audited before it is written out, and a state that
  fails is **refused** with an `input audit [<check>]` error that names
  the molecule/segment/site, the expected and the found value and the
  likely cause. Scans and searches do not retry such a state.
  Requirements the residual already enforces (`constraint : delta`: its
  residual rows; `free` molecules' `phibulk`, pinned/frozen ranges: built
  into the weights) are not re-checked. The checks (all sums over existing
  profiles, negligible cost):
  - *restricted amount*: each `restricted` molecule integrates to its
    `theta` (relative deviation > 1e-8 refused; the density was lost
    inside the composition law, the propagator-tail case above); also
    each segment type to its share theta·n_t/N, and under `grafting :
    quenched` each graft site to its share theta·L_s/ΣL;
  - *bulk*: the per-segment bulk volume fractions sum to 1; with a
    `neutralizer` the bulk is electroneutral; the bulk state fractions
    satisfy every declared `reaction` pK and sum to 1 per mon (all to
    1e-10, closed forms);
  - *incompressibility*: the molecule densities plus the frozen ones sum
    to 1 on every free site, to the bound the converged residual implies;
  - *electroneutrality* (charged systems): the box, including any fixed
    and frozen charges and the charge a fixed-ψ0 electrode takes up, is
    neutral to the bound the converged Poisson rows imply (exact for a
    flux-conservative stencil with the mirror ψ boundaries);
  - *non-negative density*: every molecule's φ ≥ 0 on the free sites (to
    1e-12 of its maximum). Automatic for a stencil with non-negative
    weights; the one accepted exception is the refined cylinder at
    `offset_first_layer : 0` with `FJC_choices` ≥ 11 (see
    `offset_first_layer`), where a field that changes sharply next to the
    axis could drive φ negative.

Convergence quality is also visible in the run log, which prints
`converged in <it> iterations, max|g| = …, max|phi_T-1| = …` per calculation.

---

## Lattice (`lat`)

The `lat` block defines the discretised space in which the SCF equations are
solved: the number of gradients, the geometry, the lattice grid and its
boundary conditions. **Exactly one `lat` block is required** (more than one
raises `exactly one 'lat' block is required`). The block name is free; input
lines look like `lat : name : param : value`.

```
lat : L : gradients : 1
lat : L : geometry : planar
lat : L : n_layers : 100
```

### Common keywords

| keyword | values | default | meaning |
|---|---|---|---|
| `gradients` | `1`, `2`, `3` | `1` | number of spatial gradients; selects the 1-gradient `Lattice1D` or the N-gradient `LatticeND`. Any other value raises. |
| `geometry` | see tables below | `planar` (1D) / `flat` (N-D) | coordinate system. `flat` and `planar` are synonyms. |
| `lattice_type` | `simple_cubic`, `hexagonal` | `simple_cubic` | sets the neighbour-transition weight λ (`simple_cubic` → 1/6, `hexagonal` → 1/4). N-D accepts `simple_cubic` only. |
| `lambda` | real, 0 < λ ≤ ½ | *(from `lattice_type`)* | explicit a-priori step weight λ₁, overriding `lattice_type` (e.g. `lambda : 0.3333` for a 1/3–1/3–1/3 lattice). Honoured on the 1-gradient lattice at `FJC_choices 3` only; with `FJC_choices > 3` or `gradients > 1` (whose stencils have no λ to replace) it raises. A λ that leaves a negative or zero step weight in any layer raises `ValueError` (since 28 Oct 2026; before, the walk was no random walk and densities could leave [0, 1] with a converged status): 0 < λ ≤ ½ on planar and cylindrical lattices, λ ≤ 1/3 on a sphere at `offset_first_layer : 0` (its first layer keeps 1 − 3λ), in between at a positive offset. |
| `n_layers` | integer | *(required, 1D)* | number of physical layers z = 1..n_layers (see FJC refinement). Missing or non-integral raises (e.g. an alias expression giving 20.5; a value is never truncated). |
| `FJC_choices` | `3`, `5`, `7`, … | `3` | lattice refinement (freely-jointed-chain sub-layers). `3` = unrefined (fjc = 1). |
| `offset_first_layer` | float ≥ 0 | `0.0` | radial offset of the first layer from the axis/centre (curved geometries; **ignored on planar lattices**, as in Namics — it no longer shifts the planar `.pro` x column), in **physical bond units** — also when combined with `FJC_choices` > 3 (shell placement and closed-form volume agree since 21 Aug 2026). Mind that the compiled Namics places its refined shells at **fjc× the declared offset** (its own volume formula and `.pro` coordinates disagree with its lambdas; reported upstream), so at `offset_first_layer > 0` with fjc > 1 the two engines solve *different geometries*. With a `mirror` lowerbound the inner mirror folds the refined inward bonds back with, for each bond and its mirror image, the smaller of their two free-space face areas (since 28 Oct 2026): detailed balance holds and no folded weight exceeds its free-space value, so the site average stays a probability average. The 7 Oct 2026 rule (the face midway between site and image) was reciprocal too, but went negative at small offsets (a stay weight of −0.19 for a sphere at `FJC_choices : 11`, offset 0.5), and a sharp field there could give φ < 0; before 7 Oct the bonds broke detailed balance (θ of a restricted brush missed its input, GN/μ/F depended on the chain orientation). The fold is an O(b/R) convention that does not vanish under refinement (Namics books the unreciprocated forward weight). Every refined curved lattice is checked when it is built: a negative transition weight or a broken detailed balance raises `ValueError` (with the fold above this is left for a sphere at `FJC_choices` ≥ 35 and offsets below about 0.01). One case is accepted with a note: a cylinder at `offset_first_layer : 0` and `FJC_choices` ≥ 11 has a negative stay weight on its axis row (−0.075 at 11, −0.725 at 21; the same rows as Namics), and every converged state is then audited for φ ≥ 0 (a negative density raises; remedy `FJC_choices` ≤ 9 or `offset_first_layer` > 0). With a `surface` lowerbound the solid core r < offset absorbs every refined bond that enters it with the bond's free-space weight (since 28 Oct 2026; before, at 0 < offset < 1 a bond landing behind the axis went back to the stay channel, so wall observables jumped at every offset 1 − k/fjc); a core thinner than 1/2 − 1/fjc bond lengths (0.3 at `FJC_choices : 11`; `FJC_choices : 5` takes any offset) raises `NotImplementedError`. A negative value on a curved lattice raises (since 28 Oct 2026; Namics resets it to 0 with a message). At offset 0 the refined curved stencil decides which bonds end on the axis on the integer site index (since 28 Oct 2026; before, a float round-off kept the bond that ends exactly on the axis at `FJC_choices` 11, 19, 23, 25, 27, 35, 37, 41, 43, … (an irregular set), which broke detailed balance: free molecules were off by 1e-5–3e-4, results depended on the chain orientation, and a restricted molecule lost mass — silently before v1.4.3, refused by the input audit's restricted-amount check since; Namics has the same round-off). |
| `bondlength` | float in 1e-12..1e-8 (m) | `5e-10` | segment bond length; **only consumed by charged systems** (Poisson prefactor). Out-of-range raises. |
| `Markov` | `1` | `1` | chain statistics: `1` = fully flexible. |

### 1-gradient geometry (`gradients : 1`)

Layers z = 1..MX with one ghost layer per side (fjc ghosts when refined) for
the boundary conditions.

| `geometry` | meaning |
|---|---|
| `planar` / `flat` | flat (Cartesian) layers; site volume 1 |
| `cylindrical` | concentric shells; site average curvature-weighted |
| `spherical` | concentric spherical shells |

An unrecognised 1D geometry raises `unknown geometry '...'`.

### Lattice refinement (`FJC_choices`)

`FJC_choices = 3 + 2i` gives `fjc = (FJC_choices−1)/2` sub-layers per bond
length, so the internal grid is `MX = fjc · n_layers` and the propagator
becomes a `(2·fjc+1)`-point stencil with curvature-weighted, position-dependent
coefficients. A value that is not `3, 5, 7, …` raises
`FJC_choices must be 3 + 2*i`.

- `FJC_choices : 3` (fjc = 1) keeps the familiar three-point lattice.
- fjc > 1 is supported for **`planar`, `spherical`, and `cylindrical`**
  (planar: uniform bond-projection weights, the Namics LG1Planar branch;
  oracle-validated at the convergence floor, `tests/planar_fjc_adsorption.in`).
  Namics requires `lattice_type : hexagonal` for `FJC_choices > 3` —
  declare it in inputs meant to run in both engines.
- fjc > 1 with `gradients > 1` raises (`LatticeND` is fjc = 1 only).

Note: refined charged runs use the base bond length (refinement-consistent),
which **intentionally deviates** from Namics' fjc-scaled Debye length. On
refined **curved** lattices the Poisson operator and the field energy also put
each site's faces at the propagator's own channel surfaces, r ± 1/(2·fjc)
around the site, with geometric areas (since 9 Oct 2026); Namics puts them half
a refined cell inward, an O(1/fjc) error (e.g. the bending moment kappa·J0 of a
charged wall comes out low by E_field/(2·fjc)). Refined curved charged results
therefore differ from Namics by design, most near the centre of a sphere;
fjc = 1 and planar lattices are unaffected.

### Choosing a lattice

Every step model is a freely jointed (Markov 1) chain; the lattice only sets
how a bond of length b projects onto the gradient direction, and the same
stencil sets the range of the χ contact average. The z-variance of one step
fixes the effective segment length normal to the surface,
b_eff = b·√(3⟨Δz²⟩/b²):

| lattice | ⟨Δz²⟩/b² | b_eff/b |
|---|---|---|
| `simple_cubic`, `FJC_choices 3` (λ = 1/6) | 1/3 | 1.00 |
| `hexagonal`, `FJC_choices 3` (λ = 1/4) | 1/2 | 1.22 |
| `lambda : 1/3` (sfbox dialect) | 2/3 | 1.41 |
| `FJC_choices 5` (fjc = 2) | 3/8 | 1.06 |
| `FJC_choices 7` (fjc = 3) | 19/54 | 1.03 |
| large fjc (continuum freely jointed bond) | 1/3 | 1 |

The refined stencils (`FJC_choices > 3`; planar and curved) are
one family, ⟨Δz²⟩ = (1/3 + 1/(6·fjc²))·b², whose fjc = 1 member is the
hexagonal stencil; `lattice_type` is then ignored. Omit it (the natural input),
or write `hexagonal` for inputs that must also run on Namics, which refuses
anything else there; an explicit `simple_cubic` with `FJC_choices > 3` runs the
same physics and warns once.

- **Default: `simple_cubic`, `FJC_choices 3`.** Isotropic step variance,
  cheapest, and the Namics default for most inputs.
- **Refine (`FJC_choices 5`, check with `7`) when the interface itself is the
  result** (tensions, widths, Tolman-type curvature corrections, thin depletion
  or adsorption layers) on a curved lattice. A one-cell interface is pinned by
  the lattice at fjc = 1; refinement removes that. Cost ≈ fjc² per solve.
- **`hexagonal` at fjc = 1**: for literature or legacy-input comparison, or as
  the first member of an FJC 3 → 5 → 7 convergence series in one bond model.
- **`lambda : 1/3`**: only to reproduce existing sfbox calculations. It belongs
  to no lattice and no refinement family; chains are 41 % wider normal to the
  surface and the contact average is the broadest.
- Bulk thermodynamics (binodals, spinodals, bulk μ) does not depend on the
  lattice. Interfacial properties do, so a χ fitted to interfacial data on one
  lattice does not transfer to another; a χ from bulk data does.

### Boundaries (1-gradient)

| keyword | values | default | meaning |
|---|---|---|---|
| `lowerbound` | `mirror`, `surface` | `mirror` | condition at z = 0 (below layer 1) |
| `upperbound` | `mirror`, `surface` | `mirror` | condition at z = MX+1 (above the last layer) |

- `mirror`: reflect the interior into the ghost layer (zero-flux wall).
- `surface`: the ghost is a solid/impenetrable wall (density 0 for
  propagators). Frozen surface segments (`mon : S : freedom : frozen`) pin the
  ghost density explicitly. On refined curved lattices (`FJC_choices` > 3) a
  bond that reaches into a surface is absorbed with its free-space weight, so
  a `surface` upper bound equals a frozen shell on a larger `mirror` box
  (since 28 Oct 2026; before, it was weighted like a mirror fold, and a
  concave outer wall absorbed less than a planar one: Ω 5 % off on a
  spherical and 20 % on a cylindrical pore at `FJC_choices : 11`). The
  compiled Namics folds it like a mirror, so on that input class the two
  engines disagree by design.

Any other value raises. Namics' 1-gradient `periodic` (the repeat unit of a
lamellar stack) is not yet ported and raises `NotImplementedError`; the same
physics runs as `gradients : 2`, `geometry : flat` with
`lowerbound_x/upperbound_x : periodic` and `n_layers_y : 1`. The N-D keys
(`lowerbound_x`, ...) raise with `gradients : 1`, and `lowerbound`/`upperbound`
raise with `gradients : 2/3`. The same holds for the layer counts: `n_layers_x/y/z`
(and `theta_range`/`phi_range`) raise with `gradients : 1`, `n_layers` raises
with `gradients : 2/3` and `n_layers_z` with `gradients : 2` (they used to be
ignored, and a `var` scan of the ignored key wrote identical rows under changing
labels). A scan of the other dimensionality's layer key raises before step 0
(Namics refuses that scan too; a static stray key it accepts silently).

### Chain statistics (`Markov`)

In the public tree only `Markov : 1` is accepted; any `Markov : N` with N ≠ 1
raises `... (semiflexible chains) is not supported`, and any `k_stiff` line
raises.

### Two and three gradients (`gradients : 2` / `gradients : 3`)

For `gradients ≥ 2` the unified finite-volume `LatticeND` replaces the per-axis
`n_layers`/`lowerbound` keys with axis-suffixed ones. Profiles are laid out on
a padded grid with one ghost layer per side per axis.

**Grid size** — one required key per axis (missing raises
`gradients : N needs 'lat : ... : n_layers_<axis>'`):

| keyword | required for | meaning |
|---|---|---|
| `n_layers_x` | 2D, 3D | cells along axis 1 |
| `n_layers_y` | 2D, 3D | cells along axis 2 |
| `n_layers_z` | 3D | cells along axis 3 |

N-D box sizes are whole layers (a fractional value or step raises). An
alias-driven (`n_layers_x : #H#`) or exponential `n_layers_x/y/z` scan is
checked against that before step 0, so an off-grid rung raises before any row
is written.

**Geometry** (`geometry`, default `flat`; axis roles: `x`/`z` Cartesian, `r`
radial, `theta` colatitude, `phi` azimuth):

| gradients | `geometry` | axis roles |
|---|---|---|
| 2 | `flat` / `planar` | (x, x) |
| 2 | `cylindrical` | (r, z) |
| 3 | `flat` / `planar` | (x, x, x) |

The public tree supports exactly the geometries Namics has: **2D flat, 2D
cylindrical (r,z), 3D flat**. An unsupported geometry raises with the list of
supported choices.

**Per-axis boundaries** — `lowerbound_x/y/z` and `upperbound_x/y/z`, values
`mirror`, `surface`, `periodic` (anything else raises). Every axis defaults to
`mirror`; set only the axes you want to override. `periodic` must be set on
BOTH faces of an axis and is allowed only on a cartesian axis (one-sided or
radial periodicity raises: the stencil would not conserve mass).

**Box ranges** — frozen/pinned segment ranges on the N-D grid use the
coordinate grammar `xlo,ylo[,zlo];xhi,yhi[,zhi]` (1-based interior indices per
axis, with Namics' per-axis tokens `firstlayer`, `lastlayer`, `lowerbound` =
0 and `upperbound` = n + 1), or the single keywords `lowerbound` /
`upperbound` (a whole wall on axis 1) and `lowerbound_x|y|z` /
`upperbound_x|y|z`. The coordinates 0 and n + 1 are the boundary (ghost)
layers: `1,lowerbound;nx,lowerbound` = `1,0;nx,0` = `lowerbound_y` is a frozen
wall on the lower y face. A wrong coordinate count raises `range '...' needs N
coordinates per corner`. These appear on `mon`/`mol` range lines, not in the
`lat` block itself. A single-layer box flush against a boundary that spans the
*full* face is treated as a solid wall; a partial patch stays an interior
mask.

Other N-D keys: `lattice_type` must be `simple_cubic` (`hexagonal` raises);
`FJC_choices` must be `3` (refinement > 3 raises); `offset_first_layer` offsets
a radial axis from its axis/centre. An innermost angular arc shorter than one
bond gives a negative stay-weight and raises — offset the domain from the axis
or use fewer angular cells.

`LatticeND` reduces bit-for-bit to `Lattice1D` when the extra axes are uniform.
The 2-D simple-cubic site average is the **5-point** finite-volume stencil
(stay 1/3, each face neighbour 1/6) -- the exact z-uniform reduction of the 3-D
7-point lattice. This is NOT Namics' 2-D default: Namics' 2-D flat lattice
defaults to `stencil_full : true`, a 9-point product stencil (16:4:1)/36, and
its 2-D cylindrical lattice (LGrad2) has only that 9-point form; the two agree
only for fields uniform along one axis (genuinely 2-D profiles differ at the
percent level, e.g. GN 0.5304 vs 0.5178). The 2-D flat solve matches the
compiled Namics run with `lat : X : stencil_full : false` to machine
precision; the 3-D flat solve matches Namics' default (LGrad3). 2-D cylindrical
is validated by reduction only. `lat : X : stencil_full : false` is accepted
(it names the PySFBox stencil); an explicit `true` raises on 2-D lattices; 3-D
ignores the keyword, like Namics.

### Notes

- The N-D lattice path covers **neutral, flexible** chains, linear and
  **branched** (the tree propagator runs on the N-D stencil; validated by
  exact reduction of a y-uniform 2-D run to the 1-D one,
  `tests/nd_tree_anchors.py`), with annealed or quenched grafting.
  Charged systems (`valence`/`e.psi0`) and polydisperse chains require
  `gradients : 1` and raise otherwise.
- `bondlength` matters only when the system is charged; for neutral systems it
  is ignored.

---

## Monomers (`mon`)

A `mon` block declares one **segment type** (monomer). Every distinct segment
that appears in a `mol` composition must have its own `mon` block. At least one
`mon` block is required (`no 'mon' blocks found` is raised otherwise). Lines take
the form:

```
mon : NAME : param : value
```

`NAME` is the segment name used in compositions and `chi` cross-references.
Parameters are read with override (last-wins) semantics; only `freedom`, the
electrostatic and range parameters below, `seg_size` (see Variable segment
size under `mol`), plus any `chi_*` interactions are interpreted at the `mon`
level. Segment output properties (`phi`, `u`, moments,
…) are requested via `kal`/`pro` output lines, not set here.

### Freedom

| param | values | default | meaning |
|---|---|---|---|
| `freedom` | `free`, `frozen`, `pinned` | `free` | where the segment may sit on the lattice |

- **`free`** — the segment may be anywhere; it is one of the iterated fields.
- **`frozen`** — a solid/fixed segment (a wall). Its density is set to 1 on the
  range and it is *removed* from the free sites (`ksam`); it is not iterated but
  it still contributes `chi` to its neighbours. Requires `frozen_range`.
- **`pinned`** — the segment is confined to a region (its single-segment weight
  is masked to the range) but is still an iterated field. Requires
  `pinned_range`.

Any other value raises (case matters; `Frozen` and `pined` get a
did-you-mean), and Namics' `tagged`/`clamp` raise `NotImplementedError`. A
`frozen`/`pinned` segment without the matching range raises
`freedom <f> requires a <f>_range`: the range is taken from the keyword that
matches the freedom (`pinned_range` for `pinned`, `frozen_range` for
`frozen`), never from the other one. In the first start a `free` segment with
a range raises, and so does a `pinned` segment that also carries a
`frozen_range` or a `frozen` one that also carries a `pinned_range` (as in
Namics); a later start may change a mon's freedom while its old range line
stays in the accumulated settings, and that stale line is ignored. (Before
28 Oct 2026 a `frozen_range` line won whenever present, so a frozen mon
converted to pinned in a later start kept its graft on the frozen range,
silently.)
Internal `state` blocks may not be attached
to a `frozen` mon (`states on frozen mons are not allowed … use a pinned mon
instead`).

### Range specification (`frozen_range`, `pinned_range`)

Set with `mon : NAME : frozen_range : …` (or `pinned_range`). One-gradient forms
(case-insensitive; a trailing `;` is tolerated, e.g. `upperbound;`):

| range value | region selected |
|---|---|
| `lo;hi` | interior layers `lo` … `hi` inclusive (1-based physical layers) |
| `lowerbound` | the lower ghost/boundary face (a wall below layer 1) |
| `upperbound` | the upper ghost/boundary face (a wall above the last layer) |
| `firstlayer` / `first_layer` | the first interior layer |
| `lastlayer` / `last_layer` | the last interior layer |

A frozen `lowerbound`/`upperbound` fills the corresponding ghost layer(s) to
density 1 (the surface a `chi_NAME` affinity couples to). It **requires the
lattice bound `surface` on that face** (`lat : ... : lowerbound : surface`;
with a mirror bound the free species would fill the same ghost by reflection),
only one segment may occupy a ghost face, only a `frozen` segment may sit
there, and it may not be charged (`valence`/`e.psi0/kT`: the Poisson equation
lives on the interior — put a charged wall or electrode on `1;1`; an
electrode, `e.psi0/kT`, also needs `FJC_choices : 3`, see below). The
coordinates `0` and `n_layers+1` are the ghost walls too (`0;0` = `lowerbound`,
as in Namics); coordinates outside `0..n_layers+1` raise. With refined lattices
(`FJC_choices > 3`, `fjc > 1`), physical layers are expanded to refined sites
automatically: `lo;hi` maps to refined `[lo·fjc, (hi+1)·fjc − 1]`, matching
Namics `segment.cpp`.

```
lat : L  : lowerbound : surface
mon : S  : freedom : frozen
mon : S  : frozen_range : lowerbound
mon : pg : freedom : pinned
mon : pg : pinned_range : 1;1
```

**2D/3D box grammar.** On an N-gradient lattice (`gradients > 1`), a range is a
box given as one corner per axis:

```
xlo,ylo[,zlo] ; xhi,yhi[,zhi]
```

Coordinates are 1-based interior indices per axis; each corner must list exactly
`gradients` coordinates (`range '…' needs N coordinates per corner` otherwise). A
single corner (no `;`) selects one cell. Each coordinate may also be one of
Namics' per-axis tokens `firstlayer` (1), `lastlayer` (n), `lowerbound` (0) or
`upperbound` (n + 1); 0 and n + 1 are the boundary (ghost) layers, and a box
there is a wall in that layer only if it is the ghost layer on exactly one axis
and spans the full face on every other axis (`1,lowerbound;nx,lowerbound` =
`1,0;nx,0` = the lower y face). A partial patch in a ghost layer, a box that
spans a ghost layer and interior layers, ghost coordinates on two axes, a
coordinate outside `0..n+1` and an unknown token raise. `lowerbound`/`upperbound`
are also accepted as whole strings and refer to the lower/upper face of the
**first** axis; `lowerbound_x|y|z` / `upperbound_x|y|z` name the face of any
axis. Every ghost-layer wall needs the `surface` bound on its face
(`lowerbound_y : surface`, ...; with a mirror bound the advice names the face's
key and an interior box such as `frozen_range : 1,1;10,1`). A box that is
one layer thick against a boundary **and spans the full face on every other axis**
is treated as a solid wall face (its ghost hyperplane is filled). A *partial*
boundary patch is deliberately kept as an interior box and is **not** promoted to
a full wall (a physics-review fix that prevents faking solid contact along the
whole boundary).

### Interaction parameters (`chi_X`)

Flory–Huggins χ between this segment and segment `X` is set as
`mon : NAME : chi_X : value`. The parameter name is normalised by stripping all
spaces and accepting either separator, so the following are equivalent:

```
mon : A : chi_S    : -6
mon : A : chi-S    : -6
mon : A : chi - S  : -6
```

The χ table is **symmetric** and defaults to 0: a value given on either partner
(`mon : A : chi_S` or `mon : S : chi_A`) is used for both; if neither names the
other, χ = 0. Given on both partners, the values must agree (else
`ValueError`, as in Namics; also for state-level χ), and a self-χ
(`mon : A : chi_A`) must be 0. A `var` scan of a χ also writes the partner's
entry when the partner declares the pair, and starts from the partner's value
when only the partner declares it. A χ that names a **multistate** mon from a
state (or a state from a multistate mon's own block) is never used — such mons
couple through their states only — and prints a warning; give it per state.
`X` may be another monomer, a frozen wall segment, or (when weak
charges are in play) a named internal **state** — a mon-level `chi` may name a
state explicitly, and states inherit their parent mon's χ unless overridden.

### Electrostatics

| param | values | default | meaning |
|---|---|---|---|
| `valence` | real (units of e) | `0` | fixed charge per segment |
| `epsilon` | real | `80` | relative permittivity of this segment (water-like default) |
| `e.psi0/kT` | real | — | fixed dimensionless surface potential (electrode); requires `freedom : frozen` |
| `seg_size` | `l`, `b`, or real > 0 | `b` | segment LINEAR size in units of the bond length b: `b` = 1 (classic), `l` = 1/fjc (the refined grit size), a number = any linear size. Stored as the volume v = s³. The valence is per particle, so the charge density seen by Poisson is valence·φ/v; the Born term scales with v. Single-segment molecules and mixed-size LINEAR chains (planar, hexagonal; see Variable segment size under `mol`) |

- **Bulk electroneutrality.** With a `neutralizer` (one molecule with
  `freedom : neutralizer`) its bulk fraction is set by electroneutrality at
  every iteration, so the declared free bulk may carry net charge and an
  unpinned (floating) `restricted` molecule may be charged: its implied bulk
  charge, which depends on the field, is neutralised along with the rest.
  Without a neutralizer nothing enforces electroneutrality, so two inputs
  raise `ValueError` naming `freedom : neutralizer` (Namics' rule): a declared
  bulk with net charge (|Σ charge·φ<sub>b</sub>| > 1e-4 over the free molecules
  and the solvent), and an unpinned `restricted` molecule with any charged
  segment or state. Pinned and grafted `restricted` molecules have no bulk and
  are allowed either way. A converged state whose bulk needs a **negative**
  neutralizer fraction raises too (pick a neutralizer of the opposite charge,
  or add salt).
- A system is treated as **charged** if any segment (or any of its states) has a
  nonzero `valence`, or any segment sets `e.psi0/kT`. Charged systems require
  `gradients : 1` (`charged systems (valence / e.psi0/kT) need gradients : 1`)
  and a `planar`, `cylindrical`, or `spherical` geometry.
- `epsilon` stays a mon-level property even when internal states exist (states
  carry charge, not permittivity). Differing `epsilon` values enable the
  dielectric-contrast (variable-ε) Poisson solve.
- **`e.psi0/kT`** sets a fixed-potential electrode. It requires
  `freedom : frozen` (else `e.psi0/kT requires freedom : frozen`) and is
  **mutually exclusive** with `valence` (`valence and e.psi0/kT are mutually
  exclusive`). A fixed surface potential on a **curved** (cylindrical/spherical)
  lattice raises `fixed surface potential (e.psi0/kT) on a curved lattice is not
  supported yet`, and so does one on a **refined** planar lattice
  (`FJC_choices > 3`; `fixed surface potential (e.psi0/kT) on a refined lattice
  ... is not ported yet`, raised when the system is built): the electrode
  anchor assumes one site per layer. Use `FJC_choices : 3`, or a fixed-charge
  wall (`valence`), which works on refined lattices. The electrode must be a
  single boundary-adjacent layer (`1;1` or `n;n`); multi-layer or interior
  electrode blocks raise. With an electrode, `grand_potential` and `free_energy` are the
  **constant-potential** quantities: they include the electrode work term
  `−½ σ ψ0` (σ = the charge the electrode takes up). In general
  `dΩ/dψ0 = −σ − Σ_i n_i dμ_i/dψ0` (sum over all molecules), so the Lippmann
  relation `dΩ/dψ0 = −σ` holds only when **every molecule is free** (fixed μ).
  A restricted molecule's μ moves with ψ0: with pinned or grafted restricted
  molecules only (no bulk presence), `F − Σ_free n μ` is the Lippmann
  potential; a restricted molecule that also sets the bulk moves the free
  species' μ too (closure, neutralizer), and a derivative of the printed Ω
  is then off by percents to tens of percents (measured 1.6 % for an
  unpinned restricted polyelectrolyte, 52 % for a pinned brush). Read σ
  directly from the kal column `sys : NN : electrode_charge` instead of
  differentiating. The equivalent fixed-charge wall (`valence` = σ at the
  same site) reports `Ω_σ = Ω + σψ0`. The field energy that enters the segment
  weights is built from ψ0 at the electrode site. Both are deliberate deviations
  from Namics, which omits the work term and builds the field energy from the
  auxiliary behind-electrode potential.
- **`valence` is ignored once states exist.** If a multistate segment (weak
  charge, via `state`/`reaction` blocks) also carries a mon-level `valence`, the
  mon-level value is dropped with a warning — the per-state valences carry the
  charge. The segment's effective bulk charge is then the annealed average
  `Σ_s alphabulk_s · valence_s`.

```
mon : Na : valence : 1
mon : Cl : valence : -1
mon : X  : epsilon : 40
mon : E  : freedom : frozen
mon : E  : frozen_range : 1;1
mon : E  : e.psi0/kT : 0.5
```

> Note: sfbox's second-order `Pf - monomername2` transition-probability keyword
> is **not** a `mon` parameter in PySFBox.

---

## Molecules (`mol`)

A `mol` block defines one molecular species: its chain architecture
(`composition`), how much of it is present (`freedom` + `phibulk`/`theta`/`n`),
and optional per-molecule solver/model settings. Every input needs at least one
`mol`, and exactly one of them must be the `solvent` (see *Freedom*).

```
mol : <name> : composition : <architecture>
mol : <name> : freedom : <free|restricted|solvent|neutralizer>
```

Segments referenced in a composition must be declared as `mon` blocks first;
an unknown monomer raises `mol <name>: unknown mon '<mon>'`.

### Parameters

| keyword | values | default | meaning |
|---|---|---|---|
| `composition` | architecture string (see below) | — (required) | chain sequence/topology |
| `freedom` | `free`, `restricted`, `solvent`, `neutralizer` | — (required) | how the amount is fixed (see below) |
| `phibulk` | real in [0, 1] | — (required for `free`) | bulk volume fraction (used by `free`) |
| `theta` | real ≥ 0 | `n * Q` (`restricted` needs `theta` or `n`) | total amount ∑<sub>z</sub>L(z)φ(z) (used by `restricted`) |
| `n` | real ≥ 0 | `0.0` | number of chains; only sets the `theta` default (`theta = n·Q`, Q the molecular volume: the segment count N for unsized monodisperse chains, the summed `seg_size` volumes for sized ones, the realized M<sub>n</sub> for polydisperse ones) |
| `ring` | `true`/`false` | `false` | ring topology — **raises** `NotImplementedError` if true |
| `dispersity` | real ≥ 1 | `1.0` | one-pass polydispersity PDI = M<sub>w</sub>/M<sub>n</sub> of the largest block (see Polydispersity below) |
| `distribution` | `schulz_zimm`, `lognormal`, `normal`/`gaussian`, `poisson`, `flory` | `schulz_zimm` | the length-distribution family (see Polydispersity below); `poisson`/`flory` have a determined PDI and make the chain polydisperse by the keyword alone |
| `tail_tolerance` | real in (0, 1) | — (window 6·M<sub>n</sub>+60) | size the length window so at most this fraction of the distributed block's WEIGHT lies beyond it (e.g. `1e-8`); for fat tails (PDI → 2), see Polydispersity below |
| `grafting` | `annealed`, `quenched` | `annealed` | `quenched` fixes the amount at **each graft site** (per-site normalisation θ<sub>s</sub>/GN(s)) instead of one shared θ/GN over the pinned range — graft points cannot migrate laterally (see Quenched grafting below); linear and branched monodisperse molecules (the graft segment may sit anywhere in a branched composition). The default keeps every existing input bit-for-bit |
| `graft_sites` | `<box>[+<box>+...]` | pinned mon's full range | the graft sites of a `quenched` molecule, a union of interior boxes in the lattice's range grammar (1-gradient `z` / `zlo;zhi` in physical layers; N-D `xlo,ylo[,zlo];xhi,yhi[,zhi]`). Must lie inside the pinned mon's `pinned_range`, else `ValueError`; declaring it with annealed grafting also raises |

`N` is the total number of segments in the chain (the sum over the composition).
Whitespace inside a composition is ignored, and the `#X#` alias mechanism is
expanded before parsing (e.g. `composition : (X)1(A)#N#(G)1`).

### Freedom — how the amount is set

| freedom | amount fixed by | notes |
|---|---|---|
| `free` | `phibulk` | bulk-equilibrium chain; density normalised so far-field φ = `phibulk` |
| `restricted` | `theta` (or `n`) | fixed total amount in the box; required for grafted/pinned chains. A restricted molecule without a pin floats and carries an implied bulk θ/GN (polydisperse: Σθ<sub>n</sub>/GN<sub>n</sub> per length) |
| `solvent` | (computed) | fills the remaining volume: φbulk<sub>solvent</sub> = 1 − ∑(others). **Exactly one** required, else `ValueError`. |
| `neutralizer` | (computed) | bulk fraction set by electroneutrality; **requires a charged system** and there may be **at most one** |

Details and gotchas:

- A molecule containing a `pinned` (or otherwise grafted) segment must be
  `freedom : restricted`, otherwise: `mol <name>: contains pinned segment(s),
  which requires freedom : restricted`.
- For `restricted`, the effective density is `theta/GN`; a grafted/pinned chain
  has an implied bulk density of 0, a free-floating restricted (dissolved) chain
  has implied bulk φ = θ/GN (refreshed every iteration). Setting `theta`/`phibulk`
  to 0 deletes the molecule's density cleanly (exactly zero, not NaN).
- `neutralizer` on an uncharged system raises `freedom : neutralizer requires a
  charged system`; two neutralizers raise `at most one mol with freedom :
  neutralizer`.
- `n` is only a convenience: it sets the `theta` default via `theta = n·N`. If
  both `theta` and `n` are given, `theta` wins (override semantics).
- A missing `freedom`, a `free` molecule without `phibulk` and a `restricted`
  one without `theta`/`n` raise (they used to run as an empty molecule; Namics
  refuses them too). An explicit `theta : 0` / `phibulk : 0` stays the way to
  switch a molecule off.
- Any other `freedom` value raises (`range_restricted`, `fill_range`,
  `clamped`, `tagged`, `gradient`: `NotImplementedError`, not yet ported).

### Composition — linear multiblock

The linear grammar is a sequence of blocks `(<mon>)<count>`:

```
mol : pol : composition : (A)200
mol : pol : composition : (X)1(A)200(G)1
```

`(A)200` is 200 A-segments; blocks concatenate left to right. A block count is a
positive integer. Anything the block grammar cannot consume raises `cannot parse
composition '<comp>'`.

**Group-repeat sugar** `((...)...)n` expands textually (linear only), innermost
group first — e.g. `((O)1(C)2)5` → `(O)1(C)2` repeated 5 times (the surfactant
`C12E5` idiom).

### Composition — branched architectures

Branched syntax triggers the tree parser (`parse_architecture`). Branched
molecules run on every 1-gradient geometry and on the 2-D/3-D lattices (the
same message passing on the N-D finite-volume stencil; regression
`tests/branched_2d_patch.in`, a star grafted on a wall patch).

**Bracket side chains** — `[...]` attaches a side chain to the *preceding*
segment; the backbone continues after the bracket. Brackets nest, and multiple
consecutive `[...][...]` attach to the same node (degree-4 junctions):

```
mol : surf : composition : (A)4(B)1[(C)2(B)1[(C)1](B)1](A)4
mol : water : composition : (W)2[(W)1][(W)1](W)1
```

A `[` with nothing before it, or an unbalanced `[`, raises a clear `ValueError`.

**`@dend` — symmetric dendrimer.** Body is `;`-separated generations, each
`junction, arm_composition, functionality`:

```
mol : star : composition : @dend(X,(A)40(G)1,6)
mol : pol  : composition : @dend(X,(A)24,2;A,(B)24,2;B,(D)25(D)5,2)
```

Generation *g+1*'s junction is appended to the end of every generation-*g* arm.
Only one arm type per generation is supported; several arm types per generation
(**asymmetric dendrimers**) raise `asymmetric dendrimers ... are not supported
yet -- needs the full Namics`.

**`@comb` — comb polymer.** Body is exactly three `;`-separated parts:
`lead-in ; junction,tooth,spacer,n_repeat ; lead-out`:

```
mol : pol : composition : @comb((B)5;B,(A)10,(B)4,12;(B)1)
```

= lead-in `(B)5`, then 12 repeats of [junction `B` + tooth `(A)10` + spacer
`(B)4`], then lead-out `(B)1`. A malformed repeat part raises `@comb repeat part
'...' must be junction,tooth,spacer,n`.

Any `@`-generator other than `@dend`/`@comb` raises `composition '<comp>' not
supported (supported generators: @dend, @comb)`.

**Ring molecules** (`mol : X : ring : true`) change the propagator topology and
are **not supported** in PySFBox (raises) — use the C++ Namics.

### Polydispersity — `dispersity` / `distribution`

`mol : <name> : dispersity : <PDI>` (PDI = M<sub>w</sub>/M<sub>n</sub> > 1)
distributes the length of the **largest block** and solves the whole length
distribution in ONE forward + ONE backward pass (cost independent of the
distribution width; it scales with the longest retained chain).
`dispersity : 1.0` (default) is the ordinary monodisperse path, bit-for-bit
unchanged. Validated against component-by-component enumeration (one
monodisperse molecule per chain length) to ~1e-13 for a grafted brush and
~1e-15 for free and floating chains, and for a grafted brush against the
compiled Namics with the lengths enumerated as separate `mol` blocks.
Polydispersity is a PySFBox extension (Namics has no `dispersity`).

```
mol : brush : composition : (X)1(A)50
mol : brush : freedom : restricted
mol : brush : theta : 5
mol : brush : dispersity : 1.5
```

**Distribution family.** `mol : <name> : distribution : <kind>` selects the
number distribution; the default `schulz_zimm` applies whenever only
`dispersity` is given.

| kind | parameters | notes |
|---|---|---|
| `schulz_zimm` (aliases `sz`, `schulz-zimm`) | M<sub>n</sub> + `dispersity` | the default; gamma parametrization, exact in both moments before integer discretization |
| `lognormal` (`log-normal`) | M<sub>n</sub> + `dispersity` | σ² = ln PDI; exact before integer truncation; HEAVIER tail than SZ at equal PDI, so the window-clip warning fires sooner |
| `normal` (`gaussian`) | M<sub>n</sub> + `dispersity` | truncated Gaussian, σ = M<sub>n</sub>·√(PDI−1), cut at n ≥ 1 and renormalised — the cut shifts the realized moments up (reported in kal `Mn`/`Mw`/`PDI`) |
| `poisson` | M<sub>n</sub> only | living/anionic polymerization; the PDI is DETERMINED (≈ 1 + 1/M<sub>n</sub>) — a declared `dispersity` is warned about and ignored |
| `flory` | M<sub>n</sub> only | most-probable/step-growth, PDI → 2 (the SZ k = 1 member); a declared `dispersity` is warned about and ignored |

`poisson` and `flory` are defined by their mean alone, so on a support that
starts above length 1 they keep the declared M<sub>n</sub>: a polydisperse
chain with no prefix (`(A)10`, `(A)10(X)1`) distributes block lengths ≥ 2
(one segment seeds the propagation), and the distribution is generated on
n − 1 ≥ 1 with mean M<sub>n</sub> − 1 and shifted up. So `(A)10`,
`(A)10(X)1` and `(X)1(A)10` realize the same block M<sub>n</sub> 10. The PDI
on lengths ≥ 2 is then smaller than the documented one (flory (A)10: 1.72
instead of 1.90), and the moment note below says so. The kinds with a
`dispersity` keep the cut + renormalisation on lengths ≥ 2 (a shift cannot
meet both declared moments): Schulz–Zimm (A)5 at PDI 1.5 realizes block
M<sub>n</sub> 5.56 and PDI 1.37, reported by the note.

The declared block length is the distribution's **number average
M<sub>n</sub>**, and `dispersity` its M<sub>w</sub>/M<sub>n</sub>. On whole
block lengths the realized moments differ from the continuous values by the
discretization, which matters only near PDI 2: at PDI 1.98 and block
M<sub>n</sub> 50 the unclipped distribution has PDI 1.962 and M<sub>n</sub>
50.46. A `note:` reports any such shift above 0.1 % that is not the
window's (also the n ≥ 1 cut of a broad `normal`), for every kind and in
M<sub>n</sub> as well as in the PDI.

**Support window / clipping.** The distribution is evaluated on block
lengths 1 … **6·M<sub>n</sub> + 60** only (then lengths below 1e-7 × max f
are pruned): the propagation cost scales with the longest retained chain,
so the window is an accuracy-vs-cost dial. For PDI ≤ ~1.5 the clipped tail
is ~e⁻¹² of the mass. For **fat distributions (PDI → 2)** the tail beyond
6·M<sub>n</sub> still carries disproportionate *weight*, so a declared PDI
2.0 **realizes ~1.95** at block M<sub>n</sub> 50. A runtime warning fires
for every kind when the realized PDI falls more than 0.1 % below the kind's
own unclipped PDI, and the kal `Mn`/`Mw`/`PDI` columns plus the `.dist` file
always report the distribution *actually used*. For the full tail set
`mol : X : tail_tolerance : 1e-8`: the window is then sized so that at most
that fraction of the distributed block's weight Σ m f(m) lies beyond it, and
the 1e-7 support prune is skipped (Schulz–Zimm PDI 2 needs 21.5·M<sub>n</sub>
at 1e-8; regression `tests/poly_tail_tolerance.in`). The PDI applies to the
*distributed block*; with a fixed prefix attached the whole chain's
M<sub>w</sub>/M<sub>n</sub> is slightly smaller than declared. The reported
`N` is the realized number-average length.

**Modes and limits** (each unsupported case raises `NotImplementedError`):

- **Grafted restricted** — a pinned graft block before the distributed
  block, e.g. `(X)1(A)N` with X `pinned`; θ fixes the amount (σ = θ/M<sub>n</sub>
  chains per site). Several grafted populations, each with its own
  distribution, may share the surface (one `mol` block each).
- **Floating restricted (θ-specified)** — a restricted polydisperse
  molecule without a pin: the total amount θ is specified (canonical
  ensemble — micelles, canonical adsorption) and the reservoir follows: the
  implied bulk is the per-length sum φ<sub>b</sub> = Σ<sub>n</sub>
  θ<sub>n</sub>/GN<sub>n</sub>, evaluated from the same one-pass stem as the
  density. The kal `phibulk` column reports it, and the bulk species
  references use the field-dependent bulk composition (short chains enrich
  in the reservoir of an adsorbing system), also for the bulk charge of a
  charged floating chain. Regressions `tests/poly_floating.in`,
  `tests/poly_floating_charged.in`; it also works as a `delta_molecules`
  member (`tests/delta_poly.in`; `phi_ratio : critical_ratio` raises for a
  polydisperse delta molecule — declare the ratio as a number).
- **Free** — the bulk is an equilibrium mixture with chain number density
  c = φ<sub>b</sub>/M<sub>n</sub>; `phibulk` declares the BULK distribution
  (regression `tests/poly_free.in`). Other freedoms raise.
- A polydisperse **homopolymer** (`(A)100`, no prefix) works free and
  floating restricted: the declared distribution applies to the whole
  block. A block + single tail without a prefix, `(A)50(X)1`, is the same
  molecule as `(X)1(A)50`. A distributed block of length 1 at the chain
  start raises.
- The distributed block is the **largest block**; any prefix before it is
  fixed, and at most **one** terminal segment may follow it (e.g. a
  distinct end group, `(X)1(A)20(end)1`; a multi-segment tail raises).
- Not supported on **branched** molecules, and only on 1-gradient lattices
  (`gradients : 2`/`3` raise).

**SYSTEM vs BULK distributions.** A polydisperse molecule has two length
distributions: what is **in the system** (θ<sub>n</sub> = ΣLφ<sub>n</sub>)
and what is **in the bulk/reservoir** (φ<sub>b,n</sub>). The input declares
ONE side — `restricted` the system side, `free` the bulk side — and
fractionation makes the other differ: an adsorbing system enriches in long
chains, while at χ = 0 a wall still *entropically depletes* long chains.
The other side follows from the per-length partition functions
GN<sub>n</sub> of the same forward stem: θ<sub>n</sub> =
c·f(n)·n·GN<sub>n</sub> (free) and φ<sub>b,n</sub> =
θ<sub>n</sub>/GN<sub>n</sub> (restricted). For a **grafted** restricted
molecule (kal `phibulk` 0) the bulk columns give the length distribution of
the reservoir that would be in exchange equilibrium with the brush through
a length-independent anchoring free energy (a stretched brush rejects long
chains, so that reservoir is enriched in them); only the normalised
distribution is defined there. Outputs: kal `Mn_sys`/`Mw_sys`/`PDI_sys` and
`Mn_bulk`/`Mw_bulk`/`PDI_bulk` (plain `Mn`/`Mw`/`Mz`/`PDI` are the
DECLARED-side realized moments), the `.dist` columns
`f_sys w_sys f_bulk w_bulk`, and the per-length profiles
`pro : mol : X : phi-<n>`.

**Thermodynamics.** Each chain length is its own restricted species, so the
translational free energy is Σ<sub>n</sub> n<sub>n</sub>
ln(θ<sub>n</sub>/GN<sub>n</sub>) and the molecule's `mu` is the number
average of the per-length μ<sub>n</sub>. Both come from one exact effective
partition function, which the kal column `GN` reports for restricted
polydisperse molecules (F = Ω + Σnμ holds to ~1e-8, dF/dn = μ to the
finite-difference accuracy, and F, Ω and μ match the explicit per-length
enumeration to ~1e-7; `tests/poly_thermo_identities.py`). The χ terms
of `mu` and the intramolecular χ reference of F use the REALIZED composition
(the number average of each type's count over the length distribution, and
for the quadratic term the average of c<sub>j</sub>c<sub>k</sub>/n; guard
`tests/poly_mu_composition.in`). The translational term of the Ω density
is booked per chain length, −Σ<sub>n</sub> (φ<sub>n</sub>(z) −
φ<sub>b,n</sub>)/n, so `grand_potential_density` (and `Laplace_pressure`,
which reads it) is right site by site where the local length distribution
differs from the sample's (two-phase boxes, stratified brushes;
`tests/poly_twophase_coex.in`, `tests/poly_omega_density.py`). Known gap: a
**free** polydisperse molecule uses the placeholder `GN` = 1 (each length is
its own species at its own bulk density, so no single number makes F and μ
exact). The columns built on it print NiN with a one-time note: `mol : X :
mu` (`Mu`, `MU`, `mu-…`), `mol : X : n` and `mol : X : GN` of that
molecule, and, whenever such a molecule is in the system, `sys :
free_energy` (`free_energy(po)`) and the `pro : sys : free_energy_density`
profile; searches on those targets raise. `grand_potential`, θ, profiles
and the μ of every other molecule are exact. For exact F and μ declare the
molecule restricted.

Anchors: `tests/poly_free_anchors.py` (free chains, the generators, the
window warning), `tests/poly_floating_anchors.py` (floating restricted,
incl. a charged per-length enumeration and the free/restricted duality),
`tests/poly_thermo_identities.py`, `tests/poly_omega_density.py`.

### Variable segment size — `seg_size`

`mon : X : seg_size : l | b | <real>` gives a segment a volume different
from the classic b³. `b` = 1 (default, classic); `l` = linear size b/fjc
(the refined grit); a number = any linear size s in b units. Internally the
segment carries the **volume v = s³**; a particle couples to the packing
and Born fields in proportion to v (its Boltzmann weight is `exp(−v·w)`, w
the field per unit volume), to the electrostatic potential in proportion
to its charge, and is **counted** by volume everywhere (molecule number
n = θ/Q with Q the summed segment volumes, chemical potential, the ideal
term of Ω). The charge density seen by Poisson is Σ z·φ/v (z the valence)
— a small ion at the same volume fraction carries proportionally more
charge. A `seg_size` on a frozen segment is ignored with a warning (a wall
has no translational thermodynamics).

Supported for **single-segment molecules** (solvent, ions, monomeric
displacers) on every lattice and geometry, and for **mixed-size LINEAR
chains**: a bond between linear sizes s_a and s_b has span
m = (s_a+s_b)/2·fjc refined layers, and each bond uses the
uniform-projection stencil at its own span (overlap of each refined cell
with [−m, m], fractional end cells, weights summing to 1; the classic
refined-FJC weights are the m = fjc member, the hexagonal stencil the
m = 1 member). Mixed chains therefore require `gradients : 1`,
`geometry : planar`, `lattice_type : hexagonal`, and every bond span
within [1, fjc]: a bond of two small segments needs a fine enough
`FJC_choices` to be resolved (the error names the value needed), and chain
segments larger than `b` (span above fjc) raise. Branched and polydisperse
molecules with mixed segment sizes raise `NotImplementedError` (a
polydisperse chain in a sized solvent is fine: the sizes belong to other
molecules).

Conventions to mind:

- **χ is per b³ of contact volume**: a size-v particle with `chi_X : c`
  contributes v·c per particle. Rescale per-molecule tabulations: the
  Flory χ per solvent molecule (the quantity from Hansen parameters with
  the solvent's molar volume) is χ' = v·χ, so χ' = ½ (`chi_X : 0.5/v`) is
  the θ condition of a solvent of volume v. For two monomeric species of
  volumes v_A and v_B the critical point is
  χ_c = ½(1/√v_A + 1/√v_B)² per site.
- `mol : X : n` counts molecules; the amount is θ = n·Q.
- The thermodynamics is the sized Flory–Huggins generalisation:
  βμ = ln φ + 1 − Q·Σ_j φ_j/Q_j + Q·(χ terms with volume fractions).
- The solver iterates the per-molecule field v·w and scales the residual
  rows by v, which keeps the equations well conditioned when a small
  solvent's per-site χ is large; the converged state does not depend on
  this choice.
- **Solver.** A collapsed brush in a small poor solvent has
  polymer→solvent Jacobian entries of order χ'/v = 10–50 and the
  default pseudohessian stalls on it. The cascade then runs a dense
  finite-difference Newton automatically (the sized-system rescue, see
  the solver cascade under `newton`). For ramps and scans of this class
  (sized solvents, size or composition ladders) use
  `newton : <name> : method : jfnk-warm` with
  `newton : <name> : jfnk_precond : local`, and
  `var : ... : extrapolate : false` on scans. When the JFNK stage stalls
  on a sized system without the preconditioner, a note (once per start)
  suggests it, and an unconverged sized solve names it in its error.
  Regressions `tests/varsize_collapsed_brush.in`,
  `tests/jfnk_precond_local.in`.
- Two-phase interfaces on a coarse lattice carry the
  **interface-pinning artifact** (also at v = 1 and in Namics): sharp
  interfaces shift the apparent coexistence; mild quenches and refined
  lattices (`FJC_choices`) reduce it.

Validated (`tests/varsize_anchors.py`): v = 1 bit-identical; uniform ideal
μ equal to the sized-FH closed form at machine precision (v = 8 and 1/8);
dF/dθ equal to the exchange potential μ_i/Q_i − μ_s/Q_s; the Legendre
closure F = Ω + Σ nμ (neutral and with sized ions); a v = 8 / v = 1
monomer pair demixes onto the hand-solved sized-FH **binodal** (3e-6),
with the size-shifted critical point; for mixed chains an independent
brute-force propagator (dense stencil matrices) reproduces G_N and the full
φ profile, the ideal chain gives G_N = V and the sized-FH μ in 0
iterations, and FJC 5 vs 9 agree on θ_exc within 3e-3. Regressions
`tests/varsize_displacer.in` (small neutral displacer vs an adsorbing
polymer), `tests/varsize_ions.in` (polyelectrolyte with small salt ions),
`tests/varsize_edl_fjc.in` (`l` ions in a double layer at
`FJC_choices : 5`), `tests/varsize_chain.in` / `varsize_chain_uniform.in`
(mixed-size chains), `tests/varsize_poly_brush.in` (two grafted
populations, one Schulz–Zimm, in a binary sized solvent).

### Quenched grafting — `grafting` / `graft_sites` (PySFBox extension)

`mon : G : freedom : pinned` + `pinned_range` is **annealed** grafting: one
normalisation θ/GN over the whole range, so graft points are laterally
mobile — on a 2D lattice in a poor solvent, pinned brushes "slide" along the
surface and clump. `mol : X : grafting : quenched` fixes the amount at each
graft site instead:

```
mon : G     : freedom     : pinned
mon : G     : pinned_range : 1,1;1,14
mol : brush : composition : (G)1(A)50
mol : brush : freedom     : restricted
mol : brush : theta       : 10
mol : brush : grafting    : quenched
mol : brush : graft_sites : 1,2;1,2 + 1,8;1,8
```

Semantics and conventions:

- Graft sites are FREE sites: a `pinned_range` drawn around a frozen particle
  (the shell of a voxel rod) overlaps the frozen core, and the default site
  set drops the core's sites (an explicit `graft_sites` box that names a
  frozen site raises).
- Per-site amounts are **uniform areal**: θ<sub>s</sub> = θ · L(s)/∑L over
  the graft sites (= θ/#sites on flat lattices, volume-weighted on curved
  ones). The graft-segment density at site s is exactly θ<sub>s</sub>/(Q·L(s)),
  independent of the field — quenched graft points cannot migrate by
  construction.
- **Branched molecules**: a quenched graft on a star, comb or bracketed tree
  works the same way — the graft segment becomes the root of the
  architecture tree (any position in the composition string, e.g.
  `(A)1[(A)2](A)2(G)1`), the per-site GN(s) is read off the root's up
  message and the site weights enter as the root's down message. Exactly
  one pinned segment per tree. Regression `tests/branched_quenched_rods.in`
  (branched grafts on two frozen rods, 2-D).
- Cost = the annealed cost: one forward + one backward pass; the per-site
  partition functions GN(s) are read off one shared backward sweep.
- The kal `mol : X : GN` column prints the quenched **effective** partition
  function exp(∑<sub>s</sub> w<sub>s</sub> ln(GN(s)/w<sub>s</sub>)), which
  feeds the unchanged F/μ expressions (Legendre F = Ω + ∑nμ closes); for a
  single graft site it equals the annealed GN exactly.
- The molecule must be `restricted` and **monodisperse**, with exactly
  **one** pinned segment occurring once; on a linear chain it must be
  terminal (first or last). A polydisperse quenched molecule
  (`dispersity`/`distribution`), a quenched molecule in a `delta_molecules`
  pair, and mixed segment sizes raise `NotImplementedError`.

**Recipe — replace k pinned molecules by one quenched molecule.** The old
exact workaround for immobile graft points (one pinned mon type + one
restricted molecule per graft site) costs one iteration M-block per site.
One quenched molecule with `graft_sites : s1 + s2 + ...` is the identical
physics (validated against that enumeration at ~1e-13) at **one** iteration
block for the shared pinned mon — anchors: `tests/quenched_graft_anchors.py`
(single site == annealed, several sites == the k-molecule enumeration, the
field-independent graft density, 2-D == 1-D, re-rooted trees, the gates).

**Mode (b) — realization studies.** Several molecules may share ONE pinned
mon type with different `graft_sites` (declare the mon's `pinned_range` as
the union): e.g. one monodisperse length per site is an ensemble-polydisperse
brush at a fixed site assignment, still with a single pinned iteration
block. `tests/quenched_graft.in` carries two lengths on one mon this way.

### See also

- `mon` — segment declarations (`freedom`, `chi_*`, `valence`, `pinned_range`),
  which the composition references.
- `lat` — `gradients`, `geometry`, `FJC_choices`.
- `newton` — solver settings that determine how the resulting field is converged.

---

## Weak/multistate charges (`state`, `reaction`)

A segment type (`mon`) can carry **internal states** that interconvert through
**reactions** with equilibrium constants `K = 10^-pK`. This is how PySFBox
models weak (annealed) charges — a weak acid `A = {AH, AM}`, water
`W = {H2O, H3O, OH}`, a titrating surface silanol `SiO = {SIOH, SIO}`. States
are annealed: locally equilibrated with the fields at every lattice site, so
the degree of ionisation `alpha_s(z)` varies through the profile.

The propagators never see the states: a multistate mon `X` propagates with the
**annealed weight** `G_X = Σ_s alphabulk_s · exp(-u_s)`; the local state
fraction `alpha_s(z) = alphabulk_s · exp(-u_s) / G_X` splits the segment
density afterwards (`phi_s = alpha_s(z)·phi_X`).

Available in **both** the public and dev trees (`reactions.py`; `_Species` in
`system.py`). Charged systems require `gradients : 1` (weak charges on 2D/3D
lattices raise).

### `state` block — one internal state of a mon

```
state : AM : mon : A
state : AM : valence : -1
state : H3O : mon : W
state : H3O : alphabulk : 1e-7
```

| param | values | default | meaning |
|---|---|---|---|
| `mon` | an existing `mon` name | — (required) | the segment type this state belongs to |
| `valence` | real | `0.0` | state charge in units of `e` (this is what carries the charge) |
| `alphabulk` | real, 0 < alphabulk < 1 | unset | anchors the bulk fraction of this state; unset states are solved from the reactions. The anchors of one mon must sum to less than 1 (its unanchored states get the rest); a value outside (0, 1) or an anchor sum ≥ 1 raises naming the state, mon and value (Namics refuses values outside 0 ... 1) |
| `chi_Y` / `chi-Y` | real | inherit mon's | per-state χ override with partner `Y` (a stateless mon or another state) |

States accept **only** those parameters. Anything else — notably `epsilon` or
`e.psi0/kT` — **raises** `ValueError` ("states take mon, valence, alphabulk,
and chi_X only"): a state uses its parent mon's `epsilon`, and states cannot be
frozen or held at fixed potential.

State-level errors (all in `System`):

| condition | raises |
|---|---|
| `state` with no `mon` | `ValueError` "no 'mon' given" |
| `mon` not defined | `ValueError` "unknown mon" |
| state name equals a `mon` name | `ValueError` "name collides with a mon" (names must differ, as in Namics) |
| state on a `freedom : frozen` mon | `ValueError` "states on frozen mons are not allowed" (use a pinned mon) |
| χ between a mon and its **own** state | `ValueError` |
| a mon with **exactly one** state | `NotImplementedError` (the single-state corner is inconsistent in Namics too — give ≥2 states or drop the block) |

If a mon has states, any **mon-level `valence`** on it is ignored (states carry
the charge): PySFBox prints a one-time warning and zeroes it. `epsilon` stays
mon-level.

### `reaction` block — one equilibrium

```
reaction : weak : equation : 1(AH) + 1(H2O) = 1(AM) + 1(H3O)
reaction : weak : pK : 7
reaction : auto : equation : 2(H2O) = 1(OH) + 1(H3O)
reaction : auto : pK : 14
```

| param | values | default | meaning |
|---|---|---|---|
| `equation` | grammar below | — (required) | mass-action reaction over state names |
| `pK` | real | — (required) | `-log10 K`; the equilibrium is `Π_products α^ν / Π_reactants α^ν = 10^-pK` |

**Equation grammar.** Terms are `ν(StateName)` where the integer coefficient
`ν` acts as a **power** on that state's site fraction (`2(H2O)` contributes
`α_H2O²`). Terms are joined by `+`, and the two sides are separated by exactly
one `=`. Whitespace is free (`1(AH)+1(H2O)` and `1 ( AH ) + 1 ( H2O )` parse
the same). Anything that is not a clean sum of `ν(name)` terms is rejected
rather than silently dropped.

Reaction-level errors:

| condition | raises |
|---|---|
| no `equation` / no `pK` | `ValueError` |
| not exactly one `=`, or an unparseable side | `ValueError` |
| a state name not defined anywhere | `ValueError` "unknown state" |
| `reaction` blocks but **no** `state` blocks | `ValueError` |
| net stoichiometry per mon ≠ 0 (unbalanced) | `NotImplementedError` — the bulk ionisation would then couple to composition; "use the C++ Namics" |
| net valence change ≠ 0 (not electroneutral) | `ValueError` |

### The bulk solve

At every System build (once per calculation / `var` step — the Namics cadence)
PySFBox solves all bulk state fractions `alpha_s^b` to **machine precision** via
a log-space Newton iteration (`solve_bulk_alphas`). The equations are one
normalisation `Σ_s alpha_s = 1` per multistate mon plus one equilibrium per
reaction:

```
Σ_products ν·ln(alpha) − Σ_reactants ν·ln(alpha) = −pK·ln(10)
```

This is the **site-fraction** convention (water activity is included as a
regular term — `1(H2O)` etc.), validated against the compiled Namics (which
instead pre-solves iteratively to ~1e-6 relative). The count of free
(un-anchored) states must equal `#mons + #reactions`; supply exactly enough
`state : X : alphabulk` anchors to close the system, or it raises
(`ValueError`, "give exactly enough 'state : X : alphabulk' anchors … e.g. one
for H3O to set the pH"). A singular system or non-convergence also raise with
actionable messages.

### pH and pK are in lattice units (not molar)

PySFBox has **no `pH` keyword**, and — this is the part that trips people up —
pH, pK, and every `alphabulk` are **lattice (site-fraction) quantities, exactly
as in sfbox and Namics, not molar.** pH is set implicitly by anchoring the
hydronium (`H3O`) bulk fraction:

```
"pH" = −log10( alphabulk_H3O )      (alphabulk_H3O is a bulk SITE FRACTION)
```

A site fraction is a volume fraction; it converts to molarity through the
lattice site density

```
D = 1 / (N_A · bondlength³)   ≈ 61.5 M  for bondlength 3e-10 m (as in the examples here)
                             (scales as bondlength⁻³)
```

so a molar concentration `c` corresponds to the site fraction `c / D`. Two
consequences you must respect:

- `−log10(alphabulk_H3O)` is a **lattice** pH. The real (molar) pH is
  `pH_molar = −log10(alphabulk_H3O) − log10 D` (subtract ≈ 1.79 for a 3 Å bond).
  So `alphabulk : 1e-7` is "pH 7" **only in lattice units** — in molar terms it
  is pH ≈ 5.2.
- **pK must be entered in the same units.** Convert a molar pK by adding
  `log10 D` once for each dissolved ion the equilibrium nets out: a monoprotic
  acid `AH + H2O = A⁻ + H3O⁺` uses `pK_lattice = pKa_molar + log10 D`; water
  autoionization `2 H2O = H3O⁺ + OH⁻` uses `pKw_lattice = pKw_molar + 2·log10 D`.
- **Sized water.** These formulas assume the water mon occupies one site
  (`seg_size` 1, the default). A water mon of volume `v_W` holds `1/v_W` molecules
  per site, so every `D` above becomes `D/v_W`: `pH_molar = −log10(alphabulk_H3O)
  − log10 D + log10 v_W`, `pK_lattice = pKa_molar + log10 D − log10 v_W`,
  `pKw_lattice = pKw_molar + 2·(log10 D − log10 v_W)`. (At `v_W = 0.125` the
  unsized recipe for pH 3 gives a true pH of 2.1.)

Worked, bondlength 3 Å (`D ≈ 61.5 M`, `log10 D ≈ 1.79`):

| real / molar value | lattice value you actually enter |
|---|---|
| pH 4.5 → `alphabulk_H3O` | `5.14e-7` |
| water `pKw = 14` | `17.58` |
| carboxylic `pKa ≈ 4.76` | `6.55` |

The `pK : 14` and `alphabulk : 1e-7` in the examples on this page are
illustrative **lattice-unit** numbers (a lattice pKw of 14 and a lattice pH of
7); for a quantitative titration, convert your molar pH and pK as above.
PySFBox uses the lattice-unit pK directly (no activity correction).

**State fraction vs volume fraction.** You set the pH through
`alphabulk_H3O`, which is the bulk fraction of the water segment that is in the
`H3O` state — a **state fraction** (Σ over a mon's states = 1), *not* the bulk
volume fraction of H3O. The actual bulk H3O volume fraction is
`phibulk_H3O = phibulk_water · alphabulk_H3O` (available as the `phibulk_H3O`
output). Anchoring the *state* fraction is deliberate: the acid ionization
responds to the ratio `α_H2O / α_H3O`, in which `phibulk_water` cancels, so
`alphabulk_H3O` fixes the degree of ionization regardless of how much water the
bulk holds. A pH electrode, though, reads `−log10[H3O⁺]`, so the real molar pH
carries the solvent-dilution term as well:

```
pH_molar = −log10(alphabulk_H3O) − log10(phibulk_water) − log10 D
```

When the bulk is essentially pure water (`phibulk_water ≈ 1`, the usual case)
the middle term vanishes and `alphabulk_H3O ≈ phibulk_H3O`; it only matters when
a co-solvent, high salt, or crowding displaces water in the **bulk**.

Titrate by scanning the anchor (exponential scale — `steps` means steps
*per decade*):

```
var : state-H3O : scan : alphabulk
var : state-H3O : scale : exponential
var : state-H3O : steps : 2
var : state-H3O : end_value : 1e-5
```

### Outputs

State-resolved quantities are exposed on the parent mon and on the `state`
object (see the output-properties section for the full tables):

- `kal : mon : X : alphabulk_S | valence_S | phibulk_S | theta_S | theta_exc_S`
  (with `phibulk_S = phibulk_X · alphabulk_S`)
- `kal : mon : X : alpha-S` — the system-average state fraction
  `θ_S / θ_X` (the mean degree of that state over the segment, e.g. the average
  degree of dissociation of a weak acid)
- `kal : state : S : alphabulk | valence | phibulk | theta | theta_exc`
- `kal : mol : M : mu-S` — per-state chemical potential `Mu + ln(alphabulk_s)`,
  chainlength-1 molecules only
- `pro : mon : X : phi-S | alpha-S | u-S` — state density / local fraction /
  potential profiles

### Example (bulk water + weak acid at pH 7)

```
mon : W : freedom : free
mon : A : freedom : free
state : H2O : mon : W
state : H2O : valence : 0
state : H3O : mon : W
state : H3O : valence : 1
state : OH  : mon : W
state : OH  : valence : -1
state : AH  : mon : A
state : AH  : valence : 0
state : AM  : mon : A
state : AM  : valence : -1
reaction : weak : equation : 1(AH) + 1(H2O) = 1(AM) + 1(H3O)
reaction : weak : pK : 7
reaction : auto : equation : 2(H2O) = 1(OH) + 1(H3O)
reaction : auto : pK : 14
state : H3O : alphabulk : 1e-7      // pH 7 in lattice units (see above)
```

---

## System (`sys`) and solver (`newton`)

The `sys` block holds whole-system settings (initial guess); the `newton`
block controls the SCF solver (tolerances, iteration budget, method, engine).
Both are optional — with neither block present, PySFBox cold-starts and runs
its default solver cascade with the defaults below.

### `sys : <name> : ...`

The system name is a label, not a functional key (Namics default: `NN`).
PySFBox is name-agnostic: system-level output properties are looked up by the
`sys` key regardless of the name, so `kal : sys : NN : grand_potential` and any
other name resolve the same. Use the name your output-spec lines reference.

```
sys : NN : initial_guess : polymer_adsorption
```

| param | values | default | meaning |
|---|---|---|---|
| `initial_guess` | `polymer_adsorption`, `membrane`, `micelle`, `file`, `previous_result`, `none` | `none` | starting potentials for the **first** calculation only |
| `guess_inputfile` | a path to a `.pro` file | — | required with `initial_guess : file`; resolved relative to the `.in` file's own directory (not the process's working directory) when not absolute |
| `overflow_protection` | `true` / `false` | (ignored) | accepted for Namics input compatibility, but a **no-op** — see below |
| `constraint` | `delta`, `none` | (off) | pin an interface — see the delta-constraint subsection below; `none` RELEASES a constraint set in an earlier start (settings accumulate across starts, so this is the only way to switch one off inside a file); the field blocks stay warm and β is dropped. Regression `tests/delta_release.in` |
| `delta_range` | `(z)` or `(z1);(z2);...` | — | the pinned site(s), required with `constraint : delta` |
| `delta_molecules` | `A;B` | — | the two molecules whose local density difference is pinned; A is the first name |
| `phi_ratio` | positive real or `critical_ratio` | — | sets the pinned difference φ_A − φ_B = (r−1)/(r+1); this equals the ratio φ_A/φ_B = r only where φ_A + φ_B = 1; to pin an existing (unconstrained) state, declare r = (1+d)/(1−d) with d = φ_A − φ_B read from the unconstrained profiles; `critical_ratio` = √(Q_B/Q_A) (Q the molecular volume, = N for unit-size segments), the Flory–Huggins critical composition φ_A/φ_B of the pair (Namics uses √(N_A/N_B), the inverse — deliberate deviation since 7 Oct 2026) |
| `delta_range_units` | `bondlength` / `gritsize` | — | required at `FJC_choices > 3`: `delta_range` in layers (×fjc) or refined sub-layers. A bondlength layer n pins the outermost of its fjc sub-layers — refined site `fjc−1+n·fjc`, which is `.pro` coordinate x = n − 1/(2·fjc) (fjc = 1: the familiar n − 0.5) |
| `X` | `F-mol1-mol2-...-(s_i,s_j,n)-...` or `?` | — | the Namics characteristic function, printed by `kal : sys : NN : X`: X = F − Σ<sub>listed</sub> n<sub>i</sub>μ<sub>i</sub> − Σ n·(θ<sub>s_i</sub>/v<sub>i</sub>)·μ<sub>s_j</sub>. A bare molecule name subtracts that molecule's n·μ (repeats allowed); `(s_i,s_j,n)` subtracts n × the number of s_i units θ<sub>s_i</sub>/v<sub>i</sub> (θ<sub>s_i</sub> the volume amount of state s_i summed over all sites and molecules, v<sub>i</sub> the `seg_size` volume of the segment carrying it; for unit segments, as in Namics, the number equals θ<sub>s_i</sub>) × the chemical potential `mu-<s_j>` of state s_j, which must be a state of exactly ONE monomeric molecule. Whitespace is free. The first item must be `F`; `X : ?` prints the help and stops, like every malformed entry (a `ValueError` naming the entry, raised before the solve). Typical use: `F-water-Na-Cl` = Ω + Σ μ n over the molecules NOT listed, i.e. the potential canonical in a grafted/pinned/surface-group molecule and grand in every mobile one. Deviations from Namics, all deliberate: a state μ without a single monomeric host raises (Namics prints a warning, uses μ = 0, and reuses the previous entry's μ for later misses); `mu-<state>` is computed fresh (inside a var scan Namics accumulates it, so its X with a state entry is wrong from the second row); `X : F` prints F (Namics prints nothing). Oracle-validated to 2e-11 (`tests/namics_X.in`) |
| `compute_kJ0` | anything | — | **refused** (`NotImplementedError`): Namics' `kJ0`/`kbar` columns are the bare first/second moments of the planar grand-potential density (taken about z = 0, a Namics bug), not the Helfrich constants kappa·J0 and kbar of a self-consistent film — they miss the chain-end, bulk-jump and χ site-average contributions. Remove the line. The Helfrich constants follow from curved ladders (fit the grand potential of cylinders and spheres against 1/R); the PySFBox development version also computes them from one flat film |

**`initial_guess`.** Applied only to the first calculation of a run (exactly
like Namics: after the first solve the type resets to `previous_result`, and
`var`/`start` steps warm-start from the previous solution).

- `polymer_adsorption` — analytic adsorption seed: `u = -lambda*chi` at sites
  adjacent to each frozen (solid) mask. Honored on 1-gradient lattices.
- `membrane` / `micelle` — `u = -log(1.8)` on the first `4*fjc` interior
  layers for segments that repel the solvent (`chi_solvent > 0.8`). If no such
  segment exists, a note is printed and the guess is a no-op (as in Namics).
- `file` (PySFBox extension) — warm-start from an EXTERNAL, previously
  converged φ(z) profile (`guess_inputfile`, a `.pro` file, possibly written
  by an entirely separate calculation). Since the theory is self-consistent,
  the full iteration state is reconstructed from the file with no
  propagators: the interaction field `u_int` by the same local χ algebra the
  residual uses every iteration; the incompressibility field α(z) in closed
  form from one **monomeric** molecule's φ column (at a converged state
  x_i = u_int,i + α for every species; the solvent is the preferred
  reference, neutral states first); for charged systems ψ by solving the
  Poisson equation at the φ-derived (fixed) charge density directly,
  gauge-fixed to ψ = 0 at the far field; and with `constraint : delta`
  active the source's `sys : <name> : beta` column seeds the β block (an
  active pin cold-started at β = 0 is a needless jolt). Everything uses
  **this calculation's own** χ/valence/bulk parameters — only the φ *shape*
  is borrowed from the source, so a source run with different χ or
  reservoir settings cannot leave a stale potential behind. With a floating
  restricted molecule (whose bulk is unknown before a propagation) the
  reference bulk is taken from the file's far-field site. Required `.pro`
  columns: `mon : <name> : phi` for every non-frozen, stateless segment
  (`mon : * : phi` covers all of them in one line) and
  `mon : <name> : phi-<state>` for every state of every multistate segment
  (no wildcard exists for per-state columns — list each). Species absent
  from the file zero-seed; a note lists the matched columns and which
  fields the seed reconstructed (u, α and its reference species, ψ, β). If
  **no** column matches, a warning is printed and the calculation genuinely
  cold-starts. If the seeded solve FAILS, the runner retries cold (x = 0);
  when that retry lands on the uniform state of a molecule whose seed
  profile was structured, it prints a WARNING naming the seed and the
  molecules and repeats it in a summary line at the end of the file — the
  row looks like a clean convergence but is almost certainly the trivial
  root (u = 0 is an exact fixed point of restricted molecules in a
  wall-free box); rerun with `newton : method : jfnk`, a smaller
  `deltamax`, or a closer seed. Like every `initial_guess` it acts on the
  first calculation only; declared in a later start it is ignored with a
  note. **Limitations:**
  - **Same grid only.** `n_layers`, `FJC_choices` and `offset_first_layer`
    must match the source: the file's coordinate column is compared with
    this lattice's (offset-inclusive) coordinates, and a mismatch raises,
    naming a `write_bounds : true` source or an offset shift where it can
    tell. No cross-grid interpolation.
  - **Geometry is NOT checked.** A flat and a spherical profile with the
    same layer count have identical coordinate columns, so seeding across
    geometries does not raise; it hands the solver a wrong-shaped seed.
    Use a source of the same geometry.
  - **N-D lattices** (`gradients : 2/3`) are supported: the source is an
    N-D `.pro` (`x`, `y`[, `z`] coordinate columns, one row per interior
    cell in C order, as the N-D writer produces it), checked against this
    lattice's cell centres (same `n_layers_*` and geometry).
  - **Speed only, never correctness.** A `.pro` of the same system's
    converged state reconstructs to a near-converged seed (the regressions
    `tests/guess_from_pro.in`, `_charged.in`, `_weak.in` and
    `tests/nd_guess_from_pro.in` resume in 0 to 4 iterations). For a
    source with different parameters the seed is only as good as the
    borrowed φ shape, like every initial guess.
  Guards: `tests/guess_file_guards.py`.
- `previous_result` / `none` (or omitted) — cold start (potentials from zero,
  or the warm-started previous solution inside a scan).
- On N-D lattices (`gradients > 1`) the analytic guesses are skipped (the run
  cold-starts; scans still warm-start); `file` is honored.
- **Raises `NotImplementedError`:** any other value, in particular
  `membrane_torus`. Message names the supported set and points at "the C++
  Namics".

**`overflow_protection`.** PySFBox uses log-domain / renormalised propagation
everywhere (long and strongly-adsorbing chains cannot overflow), so no overflow
guard is needed. The key is accepted and ignored — put it in inputs shared with
the compiled Namics (whose recent builds nag without it) at no cost here.

**The delta constraint (`constraint : delta`).** Pins the local composition of
two molecules at the `delta_range` site(s): a Lagrange-multiplier field β(z)
joins the iteration (one extra block of unknowns) and drives
φ_A − φ_B = (r−1)/(r+1) there, with r = `phi_ratio`. Molecule A (first in
`delta_molecules`) propagates with G1·e^(−β), B with G1·e^(+β); the β work
term −β(φ_A−φ_B) enters both the free energy and the grand potential, so
F = Ω + Σnμ holds. Note the name: `phi_ratio` pins a **difference**, which
equals the local ratio φ_A/φ_B = r only where the two molecules fill the
site (φ_A + φ_B = 1) or at r = 1. When the converged mask is not binary
(r ≠ 1 and φ_A + φ_B deviates from 1 by more than 0.01 at a mask site), the
runner prints a once-per-start note giving the actual local ratio there and
the inversion r = (1+d)/(1−d), with d = φ_A − φ_B the difference you want
to pin. Upstream Namics pins the same difference. Regression with a
dominant third component at the mask and r ≠ 1:
`tests/delta_three_component.in` (oracle-validated; the note itself is
checked by `tests/message_guards.py`).

```
sys : NN : constraint : delta
sys : NN : delta_molecules : pol;solvent
sys : NN : delta_range : (5)
sys : NN : phi_ratio : 0.9
sys : NN : delta_range_units : bondlength    // only needed at FJC_choices > 3
```

The classic workflow (cf. the Namics `nucleation_barrier.in` example, and the
micelle-compression regression `tests/delta_micelle.in`): nucleate a
micelle/droplet (pinned core), release it, then fix the micelle-former's
`phibulk` and scan `phi_ratio` (or `delta_range`) over `start` blocks — the
constraint holds the object at an off-equilibrium size while `grand_potential`
traces the free-energy landscape Ω(size) that equilibrium SCF alone cannot
reach. Scans warm-start through constraint changes (β re-seeds at 0 when the
constraint first appears; `constraint : none` releases it again). **Raises:** `delta_range : file`
(`delta_inputfile`), the constraint on `gradients > 1`, a `constraint` value
other than `delta` or `none`, missing `delta_range`/`delta_molecules`/`phi_ratio`.
Oracle-validated on a 52-start micelle-compression scan (θ ≤ 8.5e-8,
μ ≤ 6.7e-9, Ω ~1e-6 along the curve).

### `newton : <name> : ...`

```
newton : NN : method : pseudohessian
newton : NN : tolerance : 1e-7
newton : NN : deltamax : 0.1
```

| param | values | default | meaning |
|---|---|---|---|
| `tolerance` | float > 0 | `1e-7` | convergence threshold on the residual (the pseudohessian stage tests Namics' scaled norm; the fallback stages test `max|g|` directly) |
| `iterationlimit` | whole number ≥ 0 | `1000` | per-stage iteration budget |
| `deltamax` | float > 0 | `0.1` | trust-region cap: max change in any potential per Newton step |
| `m` | whole number ≥ 0 | `8` | Anderson history depth (used by the Anderson fallback / `DIIS`/`Picard`/`LBFGS`) |
| `method` | see table | `pseudohessian` | primary solver (see below) |
| `engine` | see table | `numpy` | residual/kernel backend |
| `jfnk_maxit` | whole number ≥ 1 | `max(60, iterationlimit/20)` | Newton-step budget of the JFNK stage (`method : jfnk` / `jfnk-warm`), decoupled from `iterationlimit`. Use it to CAP a stage you know is doomed (a cold multi-solution start where the root finder has no traction burns its whole budget before the cascade takes over). There is no default cap: on a stiff nucleation start the JFNK stage can be the one that converges the problem and need a few hundred steps |
| `jfnk_precond` | `local` | (none) | right preconditioner for the Krylov solves of the JFNK stage: the per-site species-block Jacobian (each species responds locally, dφ/du = −vφ; one S×S solve per site, rebuilt every Newton step), with a 10× tighter Krylov forcing term (0.01). Changes the solver path, never the root. Built for **sized solvents** (`seg_size`), whose per-site couplings χ'/v are large and local: on a collapsed brush in two v = 0.074 solvents it cut GMRES from 200–550 to ~18 matvecs per Newton step and turned a stalling 231-start ramp workflow into a 2-minute run. With it, use `var : ... : extrapolate : false` on composition scans of this class. Regression `tests/jfnk_precond_local.in`. Opt-in by design: when the JFNK stage stalls on a sized system without it, a once-per-start note suggests it, and an unconverged sized solve names it in its error. Another value raises |
| `krylov_tol` | float in (0, 1) | `0.1` (`0.01` with `jfnk_precond : local`) | forcing term of the JFNK stage: each Newton step's GMRES solve stops when its residual has fallen by this factor. A looser value buys cheaper Newton steps on a different Newton path; convergence is still certified on the same `max|g|`. Measured on one class (a charged spherical warm ladder, ~10k unknowns): `0.5` ran 2.3× faster; elsewhere it was slower (a benign 1-D brush ladder 0.87×, cold 2-D/3-D brushes 0.7–0.8×), and on a COLD multi-solution start a different Newton path can land on another root, so use it on warm continuation (`jfnk-warm`) and check one state against the default. A value that no JFNK stage used prints one note per input file (none on the cold first solve of `jfnk-warm`, which runs the pseudohessian by design). Regression `tests/jfnk_krylov_opts.in` |
| `krylov_restart` | whole number ≥ 10 | `min(150, max(30, n_var/100))` | GMRES restart length (the cap on Krylov vectors per cycle) of the JFNK stage. Too short a restart wastes matvecs across restart cycles on ill-conditioned steps; the basis is allocated as used, so a large value costs memory only where GMRES needs it. Same note rule as `krylov_tol` |

A value outside the range in the second column (`tolerance` or `deltamax`
≤ 0, a negative or fractional `iterationlimit` or `m`, `jfnk_maxit` < 1,
`krylov_tol` outside (0, 1), `krylov_restart` < 10) raises a `ValueError`
naming the key. An unparseable value still falls back to the default with a
warning, like Namics.

Unknown `method` values do **not** raise: a note is printed and
PySFBox falls back to the default cascade. This keeps
Namics inputs that name a solver PySFBox does not implement runnable. An
`engine` value other than `numpy` (`np`) raises `NotImplementedError` before
the first calculation: `engine` is a PySFBox key, not a Namics one, this
release has only the `numpy` engine, and a requested engine never falls back
silently.

#### `method`

| value | maps to | notes |
|---|---|---|
| `pseudohessian` | pseudohessian quasi-Newton (primary) | **default**; licensed translation of Namics `sfnewton.cpp` (Scheutjens variable-metric), Namics-like iteration counts |
| `hessian` | full Hessian every iteration | Namics full-Hessian mode; faithful but usually slower (the trust region, not Hessian quality, limits stiff cases) |
| `DIIS`, `Picard`, `LBFGS` | Anderson-accelerated Picard | Namics alternative methods all map onto PySFBox's Anderson mixing (type II) |
| `newton` (`dense-newton`, `fd-newton`) | dense finite-difference-Jacobian Newton | PySFBox extension (`densenewton.py`, pure NumPy): a damped-Picard warmup, then SVD Levenberg–Marquardt Newton steps with a damping ladder and a line search, on a Jacobian assembled by finite differences (n_var + 1 residual evaluations per Jacobian, Broyden updates near the root; at most 300 Newton steps after a warmup of up to max(3000, `iterationlimit`) steps). Capped at 3000 variables: above that it is skipped with a note (once per input file) and the default cascade runs. A root finder (no branch-following); a stall falls through to the cascade. Also the cascade's automatic rescue stage for **sized** systems (see below) |
| `jfnk` (`newton-krylov`) | matrix-free Newton-Krylov | PySFBox extension (`newtonkrylov.py`, pure NumPy): each Newton step solves J δ = −g with restarted GMRES on finite-difference Jacobian-vector products, with a backtracking line search; superlinear and often far faster on **stiff single-solution** problems, at any problem size. **Opt-in**: a root finder, so it does **not** branch-follow; do not use it for multi-solution continuation scans. The default cascade remains the fallback. Regression `tests/jfnk_brush.in` |
| `jfnk-warm` | JFNK on warm continuation solves only | PySFBox extension: JFNK as the primary when the solve is a **warm continuation** (later `start`s, scan steps, search probes); cold/first solves keep the branch-following pseudohessian. The safe variant for staged workflows: measured 21–70 Newton steps where the pseudohessian ground 24–27k iterations on a stiff charged ladder, states identical. Still opt-in (a large jolt between starts can leave the basin). Once a ladder is on JFNK, keep it on JFNK (switching back mid-ladder measured 2.4× slower). Where the residual itself is the dominant cost (deep branched trees at moderate iteration counts) keep the default cascade: each JFNK Newton step costs 10–30 residual evaluations. Regression `tests/jfnk_warm_ladder.in` |

#### `engine`

| value | notes |
|---|---|
| `numpy` (`np`) | **default**; the pure-NumPy residual and solver kernels |

#### Solver cascade (brief)

`newton` values feed `System.solve`, which tries stages in order and keeps the
best iterate; a propagator death (`FloatingPointError`) in one stage falls
through to the next. The opt-in primaries run first: the dense Newton of
`method : newton`, or JFNK (`method : jfnk`, and `jfnk-warm` on warm
solves); a stall falls through to the stages below.

0. **Pseudohessian primary** from the guess, budget `iterationlimit` — for
   small problems (`n_var <= 4000`) and default methods (also after a
   stalled JFNK primary).

   **0a. Sized-system rescue**: when the system has a `seg_size` ≠ 1 segment
   and nothing has converged yet, the dense Newton of `method : newton` runs
   from the original guess (the pseudohessian's stall iterate as a second
   start, taken only when its residual is ten times smaller), for
   `n_var <= 3000`. Not repeated after an explicit `method : newton`.

1. **Anderson** (type II, with a 200-iteration damped-Picard warmup on cold
   starts; adaptive Tikhonov regularisation) — the fallback, the primary for
   `DIIS`/`Picard`/`LBFGS`, and the primary of the default cascade for large
   problems (`n_var > 4000`; `method : jfnk` runs the matrix-free
   Newton-Krylov at any size).
2. **Extended-budget pseudohessian** restarted from the original guess with
   budget `max(iterationlimit, 3000)`, for `n_var <= 4000`.
3. **One-shot full-Hessian anchor** (gated on `max|g| < 0.5` and
   `n_var <= 1000`).
4. **Newton polish** of a near-converged stall (`max|g| < 1e-3`,
   `n_var <= 1000`): up to 30 undamped Newton steps on the finite-difference
   Jacobian, for soft modes such as a free-floating lamella's lattice-pinned
   translation.

Non-convergence raises `RuntimeError` with actionable advice ("try a smaller
`deltamax`"; on a sized system also the solver settings above); converging to a negative solvent bulk fraction also raises (the
restricted `theta` values exceed what an equilibrium box can hold), and so does
a bulk that needs a negative neutralizer fraction.

#### Super-iteration (search) sub-options

When a `var : ... : search` block drives an outer scalar root-find, its inner
tolerances are read from the same `newton` block (each SCF residual is a full
warm-started solve). These are inert without a `search` block.

| param | default |
|---|---|
| `super_tolerance` | `10 * tolerance` |
| `super_deltamax` | `0.5` |
| `super_iterationlimit` | `max(iterationlimit/10, 30)` |

---

## Output (`output`, `kal`, `pro`) and what it means

PySFBox writes two Namics-compatible output files next to each input: a
tabular `.kal` (scalar values, one row per calculation/var step) and one or
more `.pro` profile dumps (arrays over the lattice). Output is driven by two
kinds of line:

- **Declaration lines** `output : <file> : <param> : <value>` — set per-file
  options.
- **Spec lines** `kal : <key> : <name> : <prop>` and
  `pro : <key> : <name> : <prop>` — request one scalar (kal) or one profile
  (pro).

A `.kal` file is written whenever at least one `kal :` spec line is present;
a `.pro` file whenever at least one `pro :` spec line is present. (Unlike
sfbox, PySFBox does not require the `output :` declaration to *register* the
file — it keys off the `kal`/`pro` spec lines directly — but keep the
declaration for Namics compatibility; see the ordering gotchas.)

```
output : kal : append : false
output : pro : append : false
kal : sys : NN : grand_potential
kal : mol : brush : GN
pro : mol : brush : phi
pro : sys : NN : psi
```

### `output` declaration parameters

| param | values | default | meaning |
|---|---|---|---|
| `write` | true / false | true | **Per output type, as in Namics**: `output : pro : write : false` writes no `.pro` files at all (likewise `kal` and `dist`); the spec lines stay in the input. A value that is not a boolean raises before the first calculation (before v1.5.1, `write` was read only for `output : sfbz` and silently ignored here). |
| `write_bounds` | true / false | false | On `pro` only: also emit the `fjc` ghost (boundary) layers, filled per the boundary condition (Namics `LGrad1::PutProfiles`). false = interior layers only. Ignored for N-D (2D/3D) lattices. |
| `append` | true / false | — | **Accepted but never read.** PySFBox always writes a fresh `.kal` per run (see file semantics below) and a fresh `.pro` per dump. Kept only so Namics-style inputs parse; the value has no effect. |

### The `.sfbz` container (PySFBox extension)

`output : sfbz : write : true` writes ONE binary file `<base>.sfbz` per
input, holding what the `.kal` and all `.pro` files of the run hold: the
same `kal :` / `pro :` spec lines, the raw float64 values, plus the input
file's text, the PySFBox version and, per calculation, the lattice, the
iteration count, the residual and the scanned value. It is written next
to the text files, or instead of them with `text : false`. Like every
setting it takes effect from the start block that declares it. `.dist`
and `.sk` stay text.

| param | values | default | meaning |
|---|---|---|---|
| `write` | true / false | true once an `output : sfbz` line exists | Write `<base>.sfbz`. |
| `text` | true / false | true | false = skip the `.kal` / `.pro` text files (the container can regenerate them, see below). |
| `compress` | true / false | true | false = store the arrays uncompressed (larger, faster). |

The three flags take `true` / `false` (also `1` / `0`, `yes` / `no`, any
case); any other value stops the run before the first solve with a
message naming the line.

The file is a zip archive of NumPy `.npy` arrays and JSON, so it needs
nothing beyond NumPy and is also readable without PySFBox:
`numpy.load("base.sfbz")["1/0/pro"]` (members `<start>/<step>/kal`,
`pro`, `x`[, `y`, `z`]; `header.json`, `<start>/<step>/step.json`).
Profiles keep their shape: `(columns, sites)` on one gradient,
`(columns, nx, ny[, nz])` on two or three, with one coordinate array per
axis.

```python
from pysfbox import sfbz
r = sfbz.load("base.sfbz")
r.kal["sys:NN:grand_potential"]      # one value per calculation
p = r.profile(start=1, step=3)       # p.x, p["mol:A:phi"]
s = r.stack("mol:A:phi")             # a scan as one array: s.values
                                     #   (steps, sites), s.x, s.scan
r.frame()                            # kal table as a pandas DataFrame
c = sfbz.load_many("ladder_*.sfbz")  # several files as one table:
c.kal[...], c.file, c.stack(...)     #   c.frame()
```

`stack` refuses calculations on different grids (a box-size scan);
`s.scan` holds the DECLARED scan values. `frame()` needs pandas, nothing
else does (`columns()` gives the same table as arrays). Command line:

```
python -m pysfbox.sfbz base.sfbz                 one line per calculation
python -m pysfbox.sfbz base.sfbz --export [DIR]  write the .kal/.pro text
python -m pysfbox.sfbz base.sfbz --repair        after a killed run
```

`--export` reproduces the text files byte for byte, named after the
container (`base.kal`, `base_*.pro`; a renamed container renames both).
Without DIR they go next to the container, and an existing text file
there with different content is kept and the export refused (the
container may hold only part of the run, if it was declared in a later
start); give a DIR or `--overwrite` (`export_text(overwrite=True)`).

The archive directory is written after the first calculation, whenever
the previous write is more than 2 s old, after every calculation that
took longer than about 20 times the cost of writing it, and at the end
of the run, also when the run stops on an error. A run that is KILLED
can therefore leave a file that zip tools and `numpy.load` refuse when
the kill falls in the solve that follows a fast calculation; `sfbz.load`
still reads every complete calculation from it and `--repair` rewrites
it as a proper archive (keeping each member stored or deflated).

### Spec-line details

- **`*` wildcard** — `kal : mol : * : theta` / `pro : mon : * : phi` expands to
  every molecule / every monomer in definition order (Namics behaviour).
- **Repeated props** — the same `key:name` may carry several props on separate
  lines (e.g. `kal : mon : A : 1st_M_phi_z` then `kal : mon : A : 2nd_M_phi_z`);
  each becomes its own column, in input order.
- **Alias echo** — any prop ending in `-value` whose prefix is a defined
  `alias` returns that alias's numeric value (int if integral, else real). Use
  it to echo a scanned alias into the `.kal`, e.g. `kal : sys : NN : chi-value`.
- **Unknown props** — a kal prop with no match prints the literal `NiN` and a
  `warning: kal property ... unknown -> NiN` line; an unknown pro prop is
  skipped with a warning. This mirrors Namics exactly.
- **Gated props** — a RECOGNISED kal prop that has no value for this state
  (a gate: e.g. `kJ0`, or `X` without its `sys : NN : X` definition) also
  prints `NiN`, after its own `note:` with the reason, followed by the
  neutral line `note: kal property ... has no value for this state -> NiN`
  — never the `unknown` warning, so a deliberate NiN cannot be mistaken for
  a typo.
- **Notes are per input file** — notes and warnings that qualify a printed
  number (the two-sided `Laplace_pressure`, `kJ0`, an undeclared `X`, the
  setup warnings) are printed once per input file, also when several files
  run in one process (`pysfbox a.in b.in`).

### File formats

| file | header | value format | coordinate |
|---|---|---|---|
| `.kal` | tab-joined `key:name:prop` labels, once | ints `%d`, reals `%.16e`, unknown `NiN` | — |
| `.pro` (1-gradient) | `x` + tab-joined labels | reals `%.20g` | leading `x` column = physical cell-centre position `offset_first_layer + (x − fjc + 0.5)/fjc` in bond lengths (i.e. `z − 0.5` at `fjc = 1`, shifted by the radial offset when one is set — like Namics; since 21 Aug 2026); coord `%e` |
| `.pro` (2D/3D) | `x y[ z]` + labels | reals `%.20g` | one leading column per gradient (Cartesian/radial in bond lengths); one row per interior cell in C order; coord `%e` |

`.kal` semantics: the file is created fresh (overwrite) on the first
calculation of a run; the header is written once and every subsequent
calculation or var step **appends** one row. Running the same input again
overwrites (the `append` setting is not consulted). The column list is built
ONCE from every `kal` line in the file (all starts), as in Namics: a line
added or repeated in a later start is a column of the whole file (filled in
earlier rows too; a repeated line is a repeated column), so the table stays
rectangular. A start writes rows only once some `kal` line has been declared.
Column ORDER: PySFBox groups the columns by `kal : <item>` block in first-
declaration order, Namics keeps the literal line order — read columns by their
header label, not by position.

### File numbering (`.pro`)

`.pro` files are numbered like Namics (`j` = 0-based var-step index,
`start` = 1-based `start`-block index), with one deliberate difference: the
FIRST step of a var scan is `base_0.pro` (`base_<start>_0.pro`), where Namics
writes it without the step suffix (`base.pro`, `base_<start>.pro`) and numbers
from `_1` on. PySFBox keeps the explicit `_0` so existing post-processing
scripts keep working; a script written for Namics output should read step 0
from the `_0` file:

| condition | filename |
|---|---|
| single start, no `var` scan | `base.pro` |
| single start, with `var` scan | `base_<j>.pro` |
| multiple starts, no `var` | `base_<start>.pro` |
| multiple starts, with `var` | `base_<start>_<j>.pro` |

### Ordering gotchas (Namics compatibility)

- Put every `output : <file> : ... : ...` declaration **before** any spec line
  for that file (Namics registers output keywords dynamically from the
  declarations; a spec before its declaration is a Namics load error).
- Within `.kal`, a `kal : mol : ...` or `kal : mon : ...` line must precede any
  `kal : sys : <name> : ...` line, or Namics raises "Error in Load() in output".
- `kal : lat : ...` runs in both engines (the compiled Namics prints its
  lattice properties in input-line order; PySFBox groups `kal` columns by
  object type, so the column ORDER can differ when `kal : lat`/`sys`/`mol`
  lines interleave — compare by column name).
- The default system name is `NN` in the current Namics (older/teaching inputs
  use `noname`); the `<name>` in `sys : <name> : ...` must match your system.

### `kal` scalar properties (`System.get_value`)

Types: `int` → `%d`, `real` → `%.16e`, `string` → printed bare (like Namics' `%s`), no match → `NiN`.

| key | prop | type | meaning |
|---|---|---|---|
| `lat` | `n_layers` | int | the input layer count (`n_layers`, or `n_layers_x` on N-D) — not the refined count at `FJC_choices` > 3, like Namics |
| `lat` | `n_layers_x`/`_y`/`_z` | int | the input layer count along that axis (N-D) |
| `lat` | `geometry` | string | `planar` (also for `flat` input), `cylindrical`, `spherical` (N-D: the geometry name), as Namics prints it |
| `lat` | `lattice_type` | string | `simple_cubic` or `hexagonal`; `hexagonal` on every refined lattice (`FJC_choices` > 3, the hexagonal FJC family), as Namics prints it |
| `lat` | `gradients` | int | number of gradients (1, 2 or 3) |
| `lat` | `FJC_choices` | int | 2·fjc + 1 (3 on unrefined lattices) |
| `lat` | `volume` | real | geometric volume of the interior lattice (closed form). On refined curved lattices (`FJC_choices > 3`) the summed site volumes differ from it by a few %, so θ − φ_b·volume is not an excess there; use `theta_exc` |
| `sys` | `grand_potential` | real | grand potential Ω (per unit area / normalised as in Namics) |
| `sys` | `electrode_charge` | real | σ, the charge the fixed-potential electrode(s) (`e.psi0/kT`) took up from their battery, in elementary charges per site area, summed over the electrode sites like `grand_potential` (per unit area on the planar lattice). Sign: positive when the electrode took up positive charge (a positive ψ0 against a salt solution gives σ > 0); with the solution's charge it makes the box neutral (the post-solve electroneutrality audit checks exactly that sum). The σ of the work term −½ σ ψ0 in Ω and F. Use this column for the electrode charge and the differential capacitance dσ/dψ0: `dΩ/dψ0 = −σ` holds only when every molecule is free (see `e.psi0/kT`). NiN with a note when the system has no electrode. PySFBox extension (no Namics counterpart) |
| `sys` | `Laplace_pressure` | real | the pressure difference across the system, Δp = p<sub>in</sub> − p<sub>out</sub> = −ω(first interior layer) + ω(last interior layer), with ω(z) the grand-potential density (`pro : sys : X : grand_potential_density`, a local −pressure; 1-gradient; at fjc > 1 the first refined site of each outer physical layer). For a droplet/micelle/vesicle centred at the lower bound whose far side reaches a bulk plateau this is the Laplace pressure: Δp = 2γ/R<sub>s</sub> (sphere) or γ/R<sub>s</sub> (cylinder) at the surface of tension R<sub>s</sub>, 0 across a flat interface, and 0 at the pressure-balanced (tensionless) point that the `Laplace_pressure` search drives to. It is NOT a pressure difference when either end layer is not a bulk plateau (a wall, a brush, a box too small for the far field). A **wall end** — a frozen end layer, or since v1.5.1 a `surface` bound (a ghost wall, or a core built with `offset_first_layer` + `lowerbound : surface`, whose first interior layer is the wall's contact layer; up to v1.5.0 that contact layer was read as it stands, so the same state printed a different number on a ghost wall than on its frozen-block twin, e.g. −0.253 against +0.041, and a `Laplace_pressure` search could land on another state) — is read at the plateau past it, as below. A **frozen end layer** (a droplet nucleated on a frozen core, a particle-seeded Ω(R) ladder, a frozen wall block at either end) has ω = 0 by construction, so it is not read itself (28 Oct 2026; before, every cored droplet printed ~1e-16): past the frozen block (and its fjc + 1 contact sites) ω is read at the most stationary site before the first interface (the smallest magnitude of ω(i+1) − ω(i−1)), accepted as a bulk plateau when ω is flat around it on the pressure scale of the interface itself: the largest deviation of ω from ω(i) over the sites within 2 layers of i is at most 0.5 % of the interfacial ω excess (the largest deviation from ω(i) anywhere past the contact sites). The spread of ω over the neighbouring sites is the uncertainty of the reading, and the test does not depend on the level of ω (which is ~0 on the plateau whenever the implied bulk of a restricted molecule lands on that phase); the states it serves read the plateau pressure within 0.7 % of Δp (droplets on a core, radius up to about 20 layers; the relative accuracy of a larger droplet's smaller Δp is proportionally lower) or 0.4 % of the interfacial excess (flat films, where Δp = 0); when every density there is within 1e-2 of its far-end value (one phase from the core outward, no droplet) at the far-end site, so Δp = 0; a note once per start names the site, its ω and its local variation, and Δp is only as good as that plateau. **No plateau** (a thin shell or a film around the core; in practice fewer than roughly 8 to 10 layers between the frozen block and the interface): NiN with a note. Namics reads the frozen layer itself and prints 0 there. **Deliberate deviation from Namics** (7 Oct 2026): Namics prints −ω(first) only, which equals Δp only when the far side sits at ω = 0 (a reservoir-terminated box: free molecules set the far field — every regression with this column is of this kind and printed unchanged). With restricted phase formers the implied bulk can land on a phase or an absent state, the far plateau carries ω ≠ 0, and the one-sided value is no pressure difference (a flat two-phase box: one-sided −0.0396, two-sided 3e-11). PySFBox prints a one-time note giving both values whenever the magnitude of ω(last) exceeds max(1e-7, 1e-4 × the magnitude of Δp), i.e. whenever the column differs visibly from Namics'. Same quantity as the `Laplace_pressure` search target |
| `sys` | `phi_ratio` | real | the delta-constraint parameter r (constraint runs only) |
| `sys` | `free_energy`, `free_energy(po)` | real | Helmholtz free energy F (both spellings map to F; `(po)` is Namics' Ω + Σnμ route to the same value) |
| `sys` | `iterations` | int | solver iteration count (solver-dependent; ignored in regression diffs) |
| `sys` | `residual` | real | final residual norm (solver-dependent) |
| `sys` | `X` | real | the characteristic function declared by `sys : NN : X` (see the `sys` table): F − Σ<sub>listed</sub> nμ − Σ n·θ<sub>s_i</sub>·μ<sub>s_j</sub>; NiN with a note when not declared |
| `sys` | `kJ0` | — | Namics' `compute_kJ0` column (a bare moment of the grand-potential density, not a Helfrich constant): always NiN with a one-time note |
| `state` | `alphabulk` | real | bulk fraction of this internal state |
| `state` | `valence` | real | state valence (charge) |
| `mol` | `theta` | real | total amount Σ L·φ of the molecule |
| `mol` | `theta_exc` | real | excess amount θ − (Σ L)·φ_bulk |
| `mol` | `Mn`, `Mw`, `Mz` | real | **realized** whole-chain length moments — for a polydisperse molecule computed from the actual discrete distribution (truncation shows up; the fixed prefix is included), monodisperse: all = N. PySFBox extension |
| `mol` | `PDI` | real | realized whole-chain M<sub>w</sub>/M<sub>n</sub> (slightly below the declared block `dispersity` when a fixed prefix exists). PySFBox extension |
| `mol` | `Mn_sys`, `Mw_sys`, `PDI_sys` | real | realized moments of the SYSTEM length distribution of a polydisperse molecule (θ<sub>n</sub>; see SYSTEM vs BULK distributions); monodisperse: N. PySFBox extension |
| `mol` | `Mn_bulk`, `Mw_bulk`, `PDI_bulk` | real | realized moments of the BULK (reservoir) length distribution (φ<sub>b,n</sub>); monodisperse: N. PySFBox extension |
| `mol` | `phibulk` | real | bulk volume fraction (for a floating restricted molecule the implied bulk θ/GN, per length for a polydisperse one) |
| `mol` | `Mu`, `MU`, `mu` | real | chemical potential μ (for a polydisperse molecule the number average of the per-length μ<sub>n</sub>; NiN with a note for a FREE polydisperse molecule, see Polydispersity). An ABSENT molecule (free with `phibulk : 0`, restricted with θ = 0) prints `-inf` (ln 0), as in Namics; a present molecule whose ln G_N is not finite prints NiN with a note. The characteristic function `sys : X` skips an absent molecule's n·μ term (it is 0), and a `mu` search target refuses a probe on an absent molecule |
| `mol` | `mu-<state>` | real | per-state μ = μ + ln(α_bulk,state), for chain-length-1 molecules only |
| `mol` | `n` | real | number of molecules θ/Q, Q the molecular volume (= N for unit-size segments; the summed segment volumes v = seg_size³ for a sized molecule; the realized M<sub>n</sub> for a polydisperse one; NiN with a note for a FREE polydisperse molecule, see Polydispersity) |
| `mol` | `N`, `chainlength` | int | chain length (segments); for a polydisperse molecule the realized number-average length (a real) |
| `mol` | `GN` | real | single-chain partition function G_N (exact up to the double range; `inf` with a warning beyond it — μ and θ use ln G_N and stay exact). For a restricted polydisperse molecule the exact effective G_N of the length mixture; NiN with a note for a FREE polydisperse molecule (see Polydispersity) |
| `mol` | `phiMax` | real | max φ over the free interior sites (frozen sites excluded) |
| `mol` | `phiMin` | real | min φ over the free interior sites (frozen sites excluded: a wall frozen on layer 1 no longer prints 0) |
| `mol` | `phiM` | real | φ at the last interior layer (the bulk/reservoir side) — the Namics `phiM`, **not** the maximum |
| `mon` | `theta` | real | total amount of this monomer |
| `mon` | `theta_exc` | real | excess amount θ − (Σ L)·φ_bulk |
| `mon` | `phibulk` | real | bulk volume fraction of the monomer |
| `mon` | `chi_<X>`, `chi-<X>` | real | Flory χ between this monomer and monomer `X` |
| `mon` | `1st_M_phi_z` | real | first moment ⟨z⟩ of the excess profile over the free sites (M₁/Γ, Γ the free-site excess; see moments below) |
| `mon` | `2nd_M_phi_z` | real | second moment M₂/Γ over the free sites |
| `mon` | `RMS` | real | √(second moment); `nan` when the second moment is negative (as Namics) |
| `mon` | `fluctuations` | real | √(M₂/Γ − ⟨z⟩²); `nan` when that variance is negative beyond round-off (a sign-changing excess; Namics prints 0) |
| `mon` | `alphabulk_<state>` | real | per-state bulk fraction, pushed on the parent monomer |
| `mon` | `valence_<state>` | real | per-state valence |
| `mon` | `phibulk_<state>` | real | per-state bulk volume fraction |
| `mon` | `theta_<state>` | real | per-state total amount |
| `mon` | `theta_exc_<state>` | real | per-state excess amount |
| `mon` | `alpha-<state>`, `alpha_<state>` | real | system-average state fraction θ_state/θ_mon (mean degree of dissociation) |
| `mon` | `valence` | real | the declared valence of the monomer (0 when none; a multistate monomer's charges are `valence_<state>`), as Namics pushes it; the echo column of a `var : mon-X : scan : valence` |
| `mon` | `Psi0`, `e.psi0/kT` | real | the fixed potential e·ψ<sub>0</sub>/kT of an electrode segment (Namics' name `Psi0`; `e.psi0/kT` is the input key, the same number), the echo column of a `scan : e.psi0/kT`; NiN with a note on a segment without a fixed potential |
| `state` | `alphabulk`, `valence`, `phibulk` | real | bulk state fraction / valence / bulk volume fraction |
| `state` | `theta`, `theta_exc` | real | total / excess amount of the state |
| any | `<alias>-value` | int/real | value of the named `alias` (echo of a scanned parameter) |

### `pro` profile properties (`System.get_profile`)

| key | prop | meaning |
|---|---|---|
| `mol` | `phi` | volume-fraction profile of the molecule |
| `mol` | `phi-<n>` | per-length profile of a **polydisperse** molecule: the density of the total-length-n chains alone (n as in the `.dist` file; one propagation in the converged field), summing to `phi` over the support. A length outside the realized distribution warns and writes zeros; on a monodisperse molecule the property is unknown (skipped with a warning). PySFBox extension |
| `mon` | `phi` | volume-fraction profile of the monomer |
| `mon` | `u` | self-consistent potential field u(z) of the monomer: the full exponent of its Boltzmann weight, `v·w + z·ψ − v·ε·EE` (w the per-site field, v = `seg_size`³ the segment volume, z the valence, EE the field energy), so a free monomer has φ = φ_b·exp(−u) |
| `mon` | `phi-<state>` | per-state density profile (parent-monomer output) |
| `mon` | `alpha-<state>` | per-state degree-of-dissociation profile α(z) |
| `mon` | `u-<state>` | per-state potential field, the full exponent as for `u` (matches Namics' `u-<state>`) |
| `sys` | `alpha` | incompressibility (Lagrange) field α(z) |
| `sys` | `psi` | electrostatic potential ψ(z) — charged systems only |
| `sys` | `q` | charge-density profile q(z) — charged systems only |
| `sys` | `beta` | the delta-constraint Lagrange field β(z) (PySFBox extension — Namics does not expose it; nonzero only on `delta_range` sites) |

`psi`/`q` return nothing (skipped with a warning) on a neutral system. With
`write_bounds : true`, potentials/intensive fields (`psi`, `u`, `alpha`,
`u-`, `alpha-`) get mirror-filled ghosts; densities (`phi`, `q`) get
surface-zero or mirror ghosts, with a frozen wall segment overriding its
ghost to the wall density. The integrand densities (`free_energy_density`,
`grand_potential_density`) keep zero ghosts, as Namics writes them, so the
written column sums to F/Ω.

**`.dist` output** (PySFBox extension): declare `output : dist : append :
false` and request `dist : mol : <name> : f` to dump a polydisperse
molecule's whole-chain length distribution to a `.dist` file, numbered like
the `.pro` (`base.dist`, `base_<j>.dist`, ...). Columns per molecule: `N`,
the declared-side number fraction `f(N)` and weight fraction
`w(N) = N·f(N)/ΣN·f`, plus the realized system and bulk sides
`f_sys w_sys f_bulk w_bulk` (see SYSTEM vs BULK distributions); rows span
the support. The file's moments reproduce the kal `Mn`/`Mw` columns
(regression `tests/poly_dist.in`). Monodisperse molecules are skipped with a
warning.

### What the output means

- **theta (θ)** — total amount of a species, Σ over layers of site-volume ×
  volume fraction (`Σ L·φ`). For a grafted layer θ = σ·N per unit area.
- **theta_exc** — the *excess* over the bulk reservoir; the
  adsorbed/depleted amount, and what the moments normalise by. Since
  21 Aug 2026 the bulk is subtracted in the lattice's own measure,
  θ − (Σ L)·φ_bulk, so a uniform bulk has exactly zero excess. On planar
  and fjc = 1 lattices Σ L equals the geometric volume V and nothing
  changed; on **curved lattices with `FJC_choices` > 3** the refined
  shells over-count V by a surface term (≈ 3/(2·R·fjc) relative), and
  there theta_exc *intentionally deviates* from the compiled Namics by
  φ_bulk·(Σ L − V) — Namics subtracts the geometric volume from the
  Σ L-based θ, so its "excess" of a uniform bulk is nonzero (reported
  upstream; regression `tests/spherical_fjc_excess.in`).
- **phibulk (φ_bulk)** — the volume fraction far from any surface (the
  reservoir composition); 0 for a strictly grafted/pinned molecule.
- **GN** — the single-chain partition function in the converged field;
  n = θ/N = φ_bulk·GN/N for a free chain, and GN = V for an ideal chain
  (the normalisation anchor).
- **grand_potential (Ω)** — the surface/interfacial grand potential; the
  quantity minimised at equilibrium and the natural output for interfacial
  tension and for `search` targets. Excludes frozen-wall χ partners.
- **free_energy (F)** — the Helmholtz free energy; F = Ω + Σ n μ. Keeps the
  full (un-halved) χ against frozen walls, unlike Ω (the two conventions
  differ only in how the frozen-surface coupling is booked).
- **mu (μ)** — the molecular chemical potential, per MOLECULE (n = θ/N).
  It is not dF/dθ: in a closed incompressible box exchanging against the
  solvent S, dF/dθ_i = μ_i/N_i − μ_S/N_S. Drives `search` on
  `mol : ... : mu` and equals the μ from the exchange/free-energy accounting.
- **psi (ψ)** — the dimensionless electrostatic potential (units of kT/e) from
  the lattice Poisson solve; ≈ 0 over neutral regions.
- **q** — the local charge density feeding the Poisson equation.
- **moments** (`1st_M_phi_z`, `2nd_M_phi_z`, `RMS`, `fluctuations`) — moments
  of the *excess* profile measured from the box edge (the `.pro` x
  coordinate), summed over the FREE sites only and normalised by the
  free-site excess Γ = Σ<sub>free</sub> (φ − φ_bulk) L: `1st_M_phi_z` is the
  mean position ⟨z⟩ (brush/layer height proxy), `2nd_M_phi_z` the
  mean-square position, `RMS = √M₂`, and `fluctuations` the standard
  deviation √(⟨z²⟩ − ⟨z⟩²) (layer width). A frozen interior site (a wall
  `frozen_range : 1;1`, a frozen core) holds no mobile density and is left
  out, so the same adsorbed layer gives the same width with the wall in the
  ghost layer or frozen on layer 1, and ⟨z⟩ moves by exactly one layer per
  frozen layer (the origin stays the box edge). Without interior frozen
  sites Γ = θ_exc and nothing changes. This *intentionally deviates* from
  Namics, which sums every site and divides by θ_exc (a frozen site enters
  as −φ_bulk of depleted volume: on a wall frozen on layer 1 its width read
  0.84 for a layer of width 1.87, and 0 one frozen layer further; changed
  28 Oct 2026); `theta_exc` itself keeps the box convention.
  `fluctuations` prints `nan` when the variance is negative beyond
  round-off (a sign-changing excess; Namics prints 0, a plausible-looking
  width), as `RMS` does for M₂ < 0. When Γ is round-off
  (relative 1e-10, e.g. a uniform state) all four print `nan` instead of a
  meaningless 0/0 ratio (Namics prints the ratio). All four are in bond-length
  units and independent of lattice refinement (`FJC_choices`) — fixed
  20 Aug 2026, when a double division by fjc made them fjc times too small on
  refined lattices. On refined lattices the second moment (and hence RMS and
  fluctuations) **intentionally deviates** from the compiled Namics, whose
  refined 2nd moment misses a ×fjc compensation; the first moment and all
  fjc = 1 values agree with the binary. On **curved** fjc>1 lattices with
  a nonzero φ_bulk the normalising θ_exc additionally uses the
  measure-consistent subtraction since 21 Aug 2026 (see theta_exc above),
  so all four columns deviate from Namics there — its 1st_M on such
  cases divides an honest numerator by the polluted excess.

---

## Scans, search, ranges, and aliases (`var`, `search`, ranges, `alias`)

PySFBox drives parameter sweeps (`var` scans), constraint-based root-finds
(`search`/super-iteration), spatial masks (frozen/pinned ranges), and text
substitution (`alias`) from the Namics keywords. Scans and searches are driven
from `runner.py` (`_var_roles`, `_var_plan`, `_regula_falsi`), which rebuilds the
`System` for each step; frozen/pinned ranges are parsed in
`model.py`/`latticend.py` (`_set_range`/`parse_range`) and aliases in
`inputreader.py` (`substitute_aliases`).

### The `var` block

A `var` line names its target in the **second** field as `<item>-<name>`, and
the **third** field is the role:

```
var : <item>-<name> : <role> : <value>
```

`<item>-<name>` is the settings block to change, e.g. `mol-poly`, `lat-flat`,
`sys-NN`, `mon-P`, `state-H3O`. (Namics writes a stray space, `lat- flat`; it is
stripped.) A single block may carry more than one role. PySFBox recognises
these roles: `scan` (a sweep), `search` (a super-iteration variable), and a
**target property** (paired with a search). At most **one** search and **one**
target are allowed per calculation — extra ones raise, including a block that
carries two targets (settings accumulate, so a target set in an earlier start
stays active); multiple `scan` blocks do not raise, but only the one declared
**last** (in first-declaration order of the blocks) is used.

A scan block is **validated before anything runs** (it raises with a
did-you-mean): the `<item>-<name>` object must be declared (a typo used to
scan a phantom block — constant physics in every row), the scanned parameter
must be one PySFBox reads under that keyword, a `chi_X` partner must be a
declared mon/state, `scale` must be `linear` or `exponential`, a linear `step`
must be nonzero and an exponential `steps` positive. A `chi_W` scan of a mon
that declares `chi - W` (documented as equivalent) writes and starts from the
declared spelling.

### `var` scans

Mark a block as a scan with `scan : <parameter>`; the swept parameter's name is
the *value* of `scan`. The **start value is the parameter's current setting**
(from the ordinary keyword line, defaulting to 0 if unset), not given in the
`var` block; the scan runs from there to `end_value` inclusive. A molecule's
`theta` and `n` are **linked** (θ = n·N, as in Namics): each scan step sets
the scanned one and clears the other, and a scan of `n` on a molecule that
declares `theta` (or the reverse) starts from the converted current amount.
(Before 7 Oct 2026 a declared `theta` silently held every row of an `n` scan
at the same state.)

```
mol : poly : theta : 500
var : mol-poly : scan : theta
var : mol-poly : step : -50
var : mol-poly : end_value : 100
```

| param | values | default | meaning |
|---|---|---|---|
| `scan` | a parameter name | — (required) | marks the block a scan; value = the parameter to sweep (`theta`, `phibulk`, `n`, `n_layers`, `chi_X`, `alphabulk`, …, or `NAME-value` for an alias) |
| `step` | real (may be negative) | `1` | linear increment per step. An `n_layers` (or `n_layers_x/y/z`) step must be a whole number of layers: a fractional step raises before the scan starts (it used to solve the truncated box and label the row with it). An alias or exponential scan that drives a layer count is checked rung by rung before step 0 as well. A scan of a layer key the lattice does not read (`n_layers` on `gradients : 2/3`, `n_layers_x` on `gradients : 1`) raises. |
| `end_value` | real | — (required) | last value of the sweep |
| `scale` | `linear` / `exponential` | `linear` | `linear` = constant step; `exponential` = log-spaced (see below) |
| `steps` | int | `1` | **exponential only**: number of steps per decade |
| `extrapolate` | `true` / `false` | `true` | the secant predictor `x0 = 2x_k − x_{k−1}` that seeds each scan step from the third on with the two previous solutions. `false`: every step starts from the previous solution as it is, exactly like the same ladder written as `start` blocks. Set it where the profiles respond nonlinearly to the scanned parameter: an oil droplet grown by a `theta` scan needed 43–44 pseudohessian iterations per step without the predictor and 100–137 with it; a 10k-variable charged spherical `theta` ladder needed 227 instead of 27 warm JFNK steps on one step. Keep the default for benign ramps. Any other value than true/false (or 1/0, yes/no, on/off) raises. PySFBox extension |

- **Linear** produces `int((end − start)/step) + 1` values: the count is
  TRUNCATED like Namics' (`num_of_steps` is an `int`), so the scan starts at
  the start value and never runs past `end_value`; when `step` does not divide
  the range the last row is the last step short of it (0.002 by 0.004 to
  0.0165 gives 0.002 … 0.014, 4 rows, as in Namics). One deliberate
  difference: a 1e-9 relative tolerance on the quotient keeps an end row that
  only round-off moves below an integer ((0.35 − 0.05)/0.1 =
  2.9999999999999996: PySFBox 4 rows ending at 0.35, Namics 3). Before
  v1.5.1 the count was rounded, which added a row past `end_value`
  whenever the fractional part was ≥ 0.5. If `step` has the wrong sign for
  the direction, the count collapses to a single step at the start value
  (Namics refuses). A value within 1e-9·step of `end_value` is set to
  `end_value` exactly (0.15 by −0.05 ends at 0, not −2.8e-17).
- **Amount domains** _(since 28 Oct 2026)_: before the first row, every
  planned value of a scanned free `phibulk` (domain [0, 1]), restricted
  `theta`/`n` (≥ 0) or state `alphabulk` ((0, 1)) is checked, and a value
  outside its domain raises naming the step and the value (an `end_value`
  outside the domain, e.g. a phibulk ladder down to −0.005). The rounded
  count of before v1.5.1 could add a row past `end_value` (0.01 by −0.0035
  to 0 planned −0.0005); the truncated count stops at 0.003. The same
  values raise at build time in a plain input (`mol pol: phibulk -0.01 is
  out of range 0 .. 1`), as in Namics.
- **Alias in a composition**: an alias scan whose alias sets a block length
  (`composition : (A)#N#`) must give whole numbers on every rung; a
  non-integer rung (`step : 2.5`, or any exponential scale) is refused
  before the first row, naming the step and the composition. (Namics casts
  an exponential alias value with `(int)`; PySFBox refuses rather than
  solve another chain length than the row says.)
- **Exponential** (`scale : exponential`) interpolates in `log10`; `steps` is the
  number of steps **per decade**, so it takes as many steps from 10→100 as from
  100→1000. Both start and `end_value` must be positive (else it raises). This is
  the idiom for `state` `alphabulk` titrations, e.g. `steps : 12` over 6 decades
  gives 73 rows. The number of intervals is `int(steps · decades)`, truncated
  like Namics' (with the 1e-9 tolerance above), and the log range is split
  into exactly that many intervals: 0.002 → 0.07 at `steps : 3` (4.63 steps)
  gives Namics' 5 rows 0.002, 4.86e-3, 1.18e-2, 2.88e-2, 0.07 (since
  v1.5.1; the rounded count gave 6 rows, none of the intermediate values
  Namics'). A range shorter than one step keeps its two ends; `end_value`
  equal to the start value is one row (Namics divides by zero there).
- The `var` block may carry sfbox's `type : integer/real` and `output_name`
  params; PySFBox **ignores** them (integer vs real is auto-detected;
  `.pro` files are numbered by step index, not renamed).
- Any settings key/name can be scanned (`set_value` writes it back before each
  rebuild). Each scan step is **warm-started** from the previous converged
  solution; `n_layers` scans additionally remap the potential onto the new grid
  (per axis on 2-D/3-D lattices).
  One `.kal` row is written per step; `.pro` files are numbered like Namics.

### Scanning an alias

A scan can drive an `alias` value. Two equivalent forms:

```
var : alias-N : scan : value       // block named alias-N, sweep its value
var : mol-pol : scan : N-value      // any block; "NAME-value" sweeps alias NAME
```

Both write `alias : N : value : <v>` before each rebuild, so the alias's
`#N#` substitutions (see below) update per step. The current alias value is
available as an output property `NAME-value` (e.g. `kal : mol : pol : N-value`).

### `search` / super-iteration

A `search` block turns a molecule quantity into the unknown of an **outer
scalar root-find**: it adjusts the search variable until a paired **target
observable** hits its requested value. Each residual evaluation is a full,
warm-started SCF solve.

```
var : mol-pol : search : theta            // the search variable
var : sys-NN  : grand_potential : -0.010  // the target
```

A mol may target one of *its own* quantities in the same block, e.g. search
`theta` to hit a target `phibulk`:

```
var : mol-pol : search : theta
var : mol-pol : phibulk : 0.1
```

**Search variable** (must be a molecule):

| `search : <prop>` | notes |
|---|---|
| `theta` | grafted/adsorbed amount; linked to `n` (setting one clears the other) |
| `n` | number of chains; linked to `theta` |
| `phibulk` | bulk volume fraction |

Any other item (`lat`/`mon`/`state`/`reaction` search) or other property raises
`NotImplementedError`. The molecule must **declare an initial value** of the
searched quantity (the search starts from it; `theta` may be implied by
`n × Q`, Q the molecular volume: the chain length unless a segment is sized). When later `start` blocks re-trigger the same search (a
sweep: the accumulated `var` lines stay active), each search **starts from
the previous start's found root** rather than the declared value — the sweep
analogue of the field warm start (the root is unique, so only the path
changes; saves 3–6 full solves per sweep step).

**Target observable:**

| item | `<prop>` | meaning |
|---|---|---|
| `sys` | `grand_potential` | drive Ω to the value |
| `sys` | `free_energy` | drive F to the value |
| `sys` | `Laplace_pressure` | drive the inside/outside pressure difference −ω(first interior) + ω(last interior) — the kal `Laplace_pressure` column — to the value (1-gradient; typically 0, the pressure-balanced state of a delta-constraint-pinned droplet/membrane that removes the ΔP·V ~ R³ term from Ω(R) before a Helfrich fit). With a frozen core or wall block at an end the column's plateau rule applies: a probe with no plateau past the core RAISES ('Laplace_pressure undefined') instead of reading the frozen layer's ω = 0, which used to accept the first probe as the root. Regression `tests/laplace_core.in` |
| `mol` | `mu` | drive chemical potential to a **numeric** value |
| `mol` | `theta` / `n` / `phibulk` | drive that molecule quantity to the value |

For `Laplace_pressure` PySFBox drives the TWO-SIDED pressure difference
−ω(first interior) + ω(last interior) to the asked value — the same quantity
the kal `Laplace_pressure` column prints (both since 7 Oct 2026 read
`System.laplace_pressure`, so a converged search reproduces its own kal value).
Namics' printed column is −ω(first interior) only; the two agree when the far
side sits at ω = 0, the normal reservoir-terminated case. This is a
DELIBERATE deviation from Namics' GetError case 2 (the sum
ω(in)+ω(out), which equals the pressure difference only when ω_out = 0 and
for a nonzero target has the opposite sign of Namics' own printed
`Laplace_pressure`); the roots coincide in the sane bulk-terminated
target-0 case (oracle-confirmed on `tests/search_laplace.in`).

Rejected (raise): a `mu` target naming *another* molecule (`eq_to_mu`
equilibration) or the equate-to-solvent / balance-membrane searches. A
`search` without a target, or a target without a `search`, raises a
"lonely" error.

**Super-iteration controls** (read from the `newton` block):

| param | default | meaning |
|---|---|---|
| `super_tolerance` | `10 × tolerance` | target-error tolerance (don't set it below the target observable's noise floor at the inner tolerance — for `Laplace_pressure` at inner 1e-7 that is ~1e-5). A bracket that collapses to round-off width with the error still above `super_tolerance` RAISES (7 Oct 2026; it used to return that point as the root). The diagnosis reads the readouts clustered at the collapse point (within 1e-9 relative), never the distance from the start (28 Oct 2026): noise-limited (the readouts scatter by their own size) → the message gives the value to set, 3 × their RMS; a JUMP in the target across the point (repeated readouts on each side agree, with opposite signs: a branch switch, spinodal, evaporation) → the message names the discontinuity and does NOT suggest loosening the tolerance; too few readouts to tell → it says so and suggests a tighter inner `tolerance` (noise shrinks with it, a jump does not) |
| `super_deltamax` | `0.5` | the bracket probes the search variable by a factor **1 + super_deltamax**. The 0.5 default suits spherical θ~R³ searches (a probe moves R only ~14%); when θ translates a delta-pinned **flat** interface directly, use ~`0.01` — a ×1.5 probe rams 50% more material against the pinned wall and the inner SCF cannot follow |
| `super_iterationlimit` | `max(iterationlimit // 10, 30)` | max super-iterations (each = one full SCF) |

The outer solver is a robust **bracket-then-Illinois false position**
(`_regula_falsi`), deliberately replacing Namics' bare damped secant: it expands
a positive-definite bracket geometrically (the search variables are positive),
then does Illinois-weighted false position. The root is unique, so it lands on
the same solution; only the path differs. Failure to bracket, or a
non-monotone/unreachable target, raises with actionable advice. A bracket
probe outside the search variable's DOMAIN (a phibulk above 1) is refused at
the System build before any SCF runs; since v1.5.1 the search skips that
probe instead of aborting: it tries the other direction, and an expansion
toward the domain edge shortens its step there. A target that keeps its sign
up to the edge raises naming the edge. (Before, a phibulk search started
above 1/(1 + `super_deltamax`) ended with "phibulk 1.125 is out of range"
even when the root lay below the start.) Target values take `#X#` aliases,
and `mu : -.5` is a number (only a non-numeric `mu` value names the
unsupported `eq_to_mu`).

### Frozen / pinned ranges

Ranges pin a `mon`'s segments to lattice sites; a segment with
`freedom : frozen` or `freedom : pinned` **requires** a range (else it raises).
Give it with the keyword that matches the freedom: `mon : X : frozen_range :
...` for a frozen mon, `mon : X : pinned_range : ...` for a pinned one
(cross-ref `mon`).

**1-gradient** tokens (`model.py:_set_range`; coordinates are 1-based *physical*
layers, auto-expanded to refined sites when `fjc > 1`; a trailing `;` is
tolerated):

| token | meaning |
|---|---|
| `lowerbound` | the lower ghost layer (frozen wall at the low end) |
| `upperbound` | the upper ghost layer (frozen wall at the high end) |
| `firstlayer` (or `first_layer`) | interior layer 1 |
| `lastlayer` (or `last_layer`) | interior layer MX |
| `lo;hi` | interior layers `lo` through `hi`, inclusive (`0` and `n_layers+1` are the ghost walls; anything outside `0..n_layers+1` raises) |

A ghost-layer wall needs the `surface` bound on its face (see `mon`).

```
lat : L  : lowerbound : surface
mon : S  : freedom : frozen
mon : S  : frozen_range : lowerbound
mon : pp : freedom : pinned
mon : pp : pinned_range : 5;5
```

**2D/3D box grammar** (`latticend.py:parse_range`; available for whichever
geometries the N-D lattice supports — cross-ref `lat`/`mon`):

- `lowerbound` / `upperbound` — a wall on the first axis' low/high face (needs
  the `surface` bound on that face).
- `lowerbound_x|y|z` / `upperbound_x|y|z` — a wall on that axis' low/high face
  (needs the `surface` bound on that face; an axis the lattice lacks raises).
- `xlo,ylo[,zlo];xhi,yhi[,zhi]` — an inclusive box in 1-based per-axis interior
  coordinates. Each corner must supply `gradients` coordinates (else it raises);
  omitting the second corner (`;xhi,…`) selects a single layer. A coordinate
  may be a number `0..n+1` or one of Namics' per-axis tokens `firstlayer` (1),
  `lastlayer` (n), `lowerbound` (0), `upperbound` (n + 1).
- The coordinates `0` and `n+1` are the ghost layers: a box there is a wall in
  that ghost layer (`1,lowerbound;nx,lowerbound` = `1,0;nx,0` = `lowerbound_y`)
  only if it covers the full face; a partial ghost patch, a ghost + interior
  span and ghost coordinates on two axes raise.
- A one-layer-thick box that spans a **full** boundary face is treated as a wall
  face (it fills the ghost hyperplane); a **partial** patch stays an interior
  mask (it will *not* fake solid contact along the whole boundary).

### `alias`

```
alias : N : value : 100
```

defines the substitution `#N#`. `substitute_aliases` replaces every `#N#`
occurrence — or an arithmetic expression `#...#` of alias names and numbers
(`+ - * /`, `^`, parentheses; see the alias paragraph under Input syntax) —
before the field is parsed, in exactly these fields:

- **substituted:** composition strings (`mol : X : composition`); the lattice
  layer counts `n_layers`, `n_layers_x/y/z`; every `mon` and `mol` value
  (`chi_X`, `seg_size`, ranges, `theta`, `phibulk`, …); every
  `sys` value; every `newton` value (`sys`/`newton` since 28 Oct 2026);
- **not substituted:** the other `lat` keys (`offset_first_layer`, `lambda`,
  bounds, …), `state`, `reaction`, `var` and the output blocks. A `#X#` in a
  numeric field there raises as an unparseable number.

Two keywords driven by one scanned alias through different formulas:

```
alias : L : value : 0.5
mon : me : seg_size : #1-0.512*L#
mon : A : chi_me : #1.9/(1-0.512*L)^3#
var : alias-L : scan : value
var : alias-L : step : -0.25
var : alias-L : end_value : 0
```

One alias can size the box and the chain at once:

```
alias : N : value : 100
mol : pol : composition : (X)1(A)#N#(G)1
```

Combined with a scan (`scan : N-value`), the alias — and every field that
references it — updates each step; the value is also exposable as the output
property `N-value`.

---

## Example inputs

Three small, runnable inputs adapted from the regression suite
(`tests/*.in`); the inline `//` comments use the comment syntax Namics accepts.
Each is a single self-contained calculation; run any of them with
`pysfbox <file>.in`, which writes the `.kal`/`.pro` files next to the
input. All features shown are in both the public and dev trees.

Every input follows the same block order: `lat` (geometry), `mon` (segment
types and their χ/charge/freedom), `mol` (molecules built from segments),
`newton` (solver settings), then `output`/`kal`/`pro` (what to write). Names
after the keyword (`flat`, `S`, `pol`, `isaac`, …) are user-chosen labels; the
default system name is `NN` (the `sys` name is not enforced, so `noname` also
works).

### 1. Grafted brush in a Θ-solvent

A polymer end-grafted to a wall, swollen against solvent. The chain is pinned
to the first layer by a single `X` segment; `restricted` + `theta` fixes the
grafted amount (surface coverage). `chi_W : 0.5` makes the solvent a Θ-solvent.
From `tests/brush_in_theta_solvent.in`:

```
lat : flat : n_layers : 500              // 500-layer 1D grid
lat : flat : lattice_type : simple_cubic // step weights λ±1=1/6, λ0=2/3
lat : flat : geometry : planar           // flat (Cartesian) lattice
lat : flat : gradients : 1               // 1 gradient direction
lat : flat : lowerbound : surface        // solid wall at z=0 (ghost density 0)

mon : S : freedom : frozen               // the wall material
mon : S : frozen_range : lowerbound      // pinned into the lower ghost layer

mon : W : freedom : free                 // solvent segment
mon : A : freedom : free                 // brush backbone segment
mon : G : freedom : free                 // free chain end
mon : X : freedom : pinned               // the grafting segment...
mon : X : pinned_range : firstlayer      // ...confined to layer 1 (the graft point)

mon : X : chi_W : 0.5                     // Flory χ of each segment with solvent W
mon : A : chi_W : 0.5                     // χ = 0.5 ⇒ Θ-solvent
mon : G : chi_W : 0.5

mol : pol : composition : (X)1(A)200(G)1 // chain: 1 graft + 200 backbone + 1 end
mol : pol : freedom : restricted         // fixed amount, floating bulk (grafted)
mol : pol : theta : 0.5                  // grafted coverage θ = 0.5

mol : water : freedom : solvent          // fills the remaining volume (1−Σφ)
mol : water : composition : (W)1

output : kal : append : false            // overwrite the .kal each run
kal : mol : pol : theta                  // scalar outputs: coverage,
kal : mol : pol : n                      //   number of chains,
kal : mol : pol : chainlength            //   N,
kal : mon : G : 1st_M_phi_z              //   1st/2nd moments of the end density,
kal : mon : G : 2nd_M_phi_z
kal : mon : G : fluctuations             //   brush-height fluctuation

var : mol-pol : scan : theta             // sweep coverage θ = 0.5, 1.0, …, 20
var : mol-pol : step : 0.5               //   (warm-started; one .kal row per step)
var : mol-pol : end_value : 20
```

Computes the brush density profile φ(z) at each coverage; the `.kal` records
how the brush height (moments of the chain-end density) grows with θ. Drop the
three `var` lines for a single-coverage run.

### 2. Homopolymer adsorption from bulk

A strongly wall-attracted homopolymer adsorbing from a dilute solution. The
chain is `free` with a fixed `phibulk`, so it exchanges with a reservoir; the
`chi_Si : -6` makes segment `A` stick to the frozen wall `Si`. From
`tests/adsorption_small.in`:

```
lat : flat : n_layers : 100
lat : flat : lattice_type : simple_cubic
lat : flat : geometry : planar
lat : flat : gradients : 1

mon : Si : freedom : frozen              // wall material
mon : Si : frozen_range : 1;1            // explicit layer range (layer 1 only)
mon : A : freedom : free                 // polymer segment
mon : W : freedom : free                 // solvent segment
mon : A : chi_Si : -6                    // strong A–wall attraction (adsorption)

mol : water : composition : (W)1
mol : water : freedom : solvent

mol : pol : composition : (A)200         // N = 200 homopolymer
mol : pol : freedom : free               // exchanges with a bulk reservoir
mol : pol : phibulk : 1e-4               // reservoir volume fraction 1e-4

output : pro : append : true             // z-resolved profiles
pro : mol : pol : phi                    // φ_pol(z)
pro : mol : water : phi                  // φ_water(z)

kal : mol : pol : theta_exc              // surface excess Γ = Σ(φ−φbulk)
kal : sys : noname : grand_potential     // Ω (adsorption free energy)
kal : sys : noname : iterations          // solver iteration count

newton : isaac : deltamax : 0.1          // max field step (stabilises the stiff χ=-6)
newton : isaac : iterationlimit : 5000
```

Computes the adsorbed layer: `theta_exc` is the surface excess Γ, and the `.pro`
gives the decaying φ_pol(z) profile. The strong χ makes this a stiff solve; the
small `deltamax` keeps the field step bounded.

### 3. Polyelectrolyte adsorption with salt

A strong polyelectrolyte (charged backbone) adsorbing on a neutral wall, with
added salt and an automatic neutralizer. This exercises the electrostatics
block: per-segment `valence` and `epsilon` (relative permittivity, default 80),
the free-ψ Poisson branch, and `freedom : neutralizer` (a molecule whose bulk
fraction is set each iteration to enforce bulk electroneutrality). From
`tests/polyelectrolyte_wall.in`:

```
lat : flat : gradients : 1
lat : flat : geometry : planar
lat : flat : n_layers : 80
lat : flat : lattice_type : simple_cubic
lat : flat : bondlength : 3e-10          // sets the Poisson/Debye length scale (m)
lat : flat : lowerbound : surface

mon : S : freedom : frozen               // neutral wall
mon : S : frozen_range : lowerbound
mon : S : epsilon : 5                     // wall permittivity
mon : S : chi_A : -2                      // wall attracts the polymer segment A

mon : W : valence : 0                     // water: neutral
mon : W : epsilon : 80                    //   high permittivity
mon : A : valence : -0.5                  // polyelectrolyte segment: charge −0.5 e
mon : A : epsilon : 20
mon : Na : valence : 1                    // cation
mon : Na : epsilon : 20
mon : Cl : valence : -1                   // anion
mon : Cl : epsilon : 20

mol : water : composition : (W)1
mol : water : freedom : solvent
mol : pol : composition : (A)50           // 50-segment strong polyelectrolyte
mol : pol : freedom : free
mol : pol : phibulk : 1e-3
mol : Na : composition : (Na)1
mol : Na : freedom : neutralizer          // bulk φ set by electroneutrality
mol : Cl : composition : (Cl)1
mol : Cl : freedom : free
mol : Cl : phibulk : 0.005                // fixes the salt concentration

newton : isaac : iterationlimit : 2000
newton : isaac : tolerance : 1e-9

output : kal : append : false
kal : mol : * : phibulk                   // '*' = every molecule
kal : mol : * : theta_exc
kal : sys : NN : grand_potential
output : pro : append : false
pro : mol : * : phi                       // φ(z) for every molecule
pro : sys : NN : psi                      // electrostatic potential ψ(z)
pro : sys : NN : q                        // charge density q(z)
```

Computes the diffuse electric double layer and the adsorbed polyelectrolyte:
the `.pro` gives ψ(z) and q(z) alongside the density profiles. The `neutralizer`
Na⁺ has no fixed `phibulk`; its bulk value is solved from bulk electroneutrality
each iteration, so only the salt (`Cl` `phibulk`) and polymer reservoir are set
by hand.
