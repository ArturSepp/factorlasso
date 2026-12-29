## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\FactorLasso312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\FactorLasso312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\FactorLasso312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\FactorLasso312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\FactorLasso312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\FactorLasso312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\FactorLassoCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# AGENTS.md

Guidance for AI coding agents working in the **factorlasso** repository.

## OSS documentation standard

- Before creating or substantively revising reader-facing documentation, read the
  [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md).
  It owns the common layout, author/date attribution, portable Markdown mathematics,
  references, reproducible figures, and review requirements.
- Apply this repository's API, docstring, data, build, and validation conventions alongside
  that guide. Keep package-specific procedures here or in the local documentation supplement;
  update common rules in the shared guide instead of maintaining another copy.
- Linking the standard does not mark legacy pages migrated or reviewed. Preserve explicit
  pending work and record checks actually performed.
- The local supplement is `docs/documentation_standard.md`: Markdown pages in three forms
  (methodology article with the heading `Implementation in factorlasso`, case study, utility
  page), RST retained only for `api.rst`, numpydoc docstrings, the paper
  ledger and admissible reference sources, the figure allowlist and Mermaid diagrams.
- `tools/docs_inventory.json` assigns every name in `factorlasso.__all__` and every `LassoModel`
  configuration parameter to exactly one methodology article. Adding a public export or a
  constructor parameter means assigning it to an article in the same change; otherwise
  `tools/check_docs.py` and `tests/test_docs_tooling.py` fail. `docs/conf.py` generates the API
  page from the same ownership at build time. An article is marked `adopted` only after its
  example passes, its references are verified and its rendering has been inspected.
- The inventory's `papers` ledger holds one citation title per paper, taken from the paper's LaTeX
  source; a retired title on a reader-facing page, in `CITATION.cff` or in a paper README fails
  the checker. The plan for the remaining pages is `agents/ROADMAP_DOCS_READTHEDOCS.md`.
- An article's worked example is the canonical script `examples/docs/<article_basename>.py`. It is
  self-contained, offline, and asserts every number the article quotes against a reference
  computed a different way. `tests/test_examples.py` runs every script under `examples/` with
  network access blocked. The page names its script under `example` in
  `tools/docs_inventory.json`, and every fenced `python` block of the page must be a verbatim
  excerpt of that script; a block not meant to run carries `<!-- fragment -->` on the line
  before its fence. Articles show code inline and do not use `literalinclude`.
- Every image displayed in `README.md` or `docs/` is registered in
  `tools/docs_analytics/registry.json`. Private paper exhibits are not displayed or linked.
  Synthetic exhibits are drawn by a producer in
  `tools/docs_analytics/` from the article's example script. The only generated files that may be
  committed are reviewed previews in `docs/images/` and `docs/images/analytics_manifest.json`.

## Project overview

`factorlasso` estimates sparse multi-asset factor models with cell-level sign
constraints, prior-centered shrinkage, and hierarchical clustering group LASSO (HCGL),
and assembles the implied factor covariance matrix (Sigma_y = B Sigma_x B' + D). The
API is scikit-learn compatible (`fit` / `predict` / `score`).

`factormodels` requires `factorlasso`, and `privateassets` uses it through the optional
`factors` extra. The package is also the companion code to a
paper under review at the *Journal of Statistical Software*. Distribution and import
name `factorlasso`. Licensed **MIT** (`LICENSE`); retain the source attributions and scope in `NOTICE`.

## Ecosystem position

This package is one of the public Python libraries maintained at
[github.com/ArturSepp](https://github.com/ArturSepp). Check the owning package before
adding a capability or copying code between repositories.

| Package | Repository | Purpose |
|---|---|---|
| `qis` | QuantInvestStrats | performance analytics, backtesting, and factsheet reporting |
| `optimalportfolios` | OptimalPortfolios | portfolio construction and rolling backtesting |
| `factorlasso` | FactorLasso | sparse factor-model estimation |
| `factormodels` | FactorModels | factor definitions, histories, fitted loadings and covariance |
| `bbg-fetch` | BloombergFetch | Bloomberg data in pandas DataFrames |
| `stochvolmodels` | StochVolModels | stochastic-volatility pricing and calibration |
| `trendfollowing` | TrendFollowingSystems | closed-form trend-following analytics |
| `privateassets` | PrivateAssets | multi-factor PME for private assets |
| `goal-based-allocation` | GoalBasedAllocation | goal-based allocation under regime-switching jump-diffusions |
| `vanilla-option-pricers` | VanillaOptionPricers | Numba-vectorised BSM and Bachelier pricing |
| `option-chain-analytics` | OptionChainAnalytics | point-in-time option-chain data and queries |

`factormodels` requires `qis` and `factorlasso`. The core dependencies of
`optimalportfolios`, `trendfollowing` and `privateassets` include `qis`.
`stochvolmodels` requires `vanilla-option-pricers`. `option-chain-analytics` uses `qis` and
`vanilla-option-pricers`. The remaining packages have no core stack dependencies.

Optional edges: PrivateAssets' `factors` extra adds `factorlasso`; StochVolModels'
`research` extra adds `qis` and `option-chain-analytics`; OCA's `bloomberg` and `all`
extras add `bbg-fetch`. Core imports must work without optional dependencies.
OCA never imports StochVolModels or the private SigmaStrats consumer. Exact
maintainer-tool exceptions are recorded in `.github/stack-policy.json`; they do
not authorise adding those dependencies to core or importing them at package root.

## Paper publication policy (FL override)

Follow `$oss-quant-stack` A7 for the distinction between manuscripts with a venue
and work in `projects/`, and for the boundary between repository and workspace tests.

Read `papers/AGENTS.md` before working in a paper workspace. All paper workspaces,
including `papers/sign_pooling_2026/`, are local and ignored. Only the paper policy
and availability index are tracked. Public docs must not embed or link workspace
files.

Paper-specific roadmaps and reports belong in `papers/<paper_id>/agents/`,
strictly ignored. This explicitly overrides the generated shared core's
root-only agent-record location for paper work. Repository-wide records remain
in root `agents/`. Keep drafts, private material and new run outputs out of Git.
The staged publication checker and both distribution checks must pass.

## Repository layout

```
src/factorlasso/
  __init__.py                 explicit root exports (the stable surface, `__all__`)
  utils/                      EWMA moments, group loadings, panel preparation (_ewm, _panel)
  cluster/                    dependence, distance/linkage/cut, rolling smoothing, stability,
                              stability-pooled scoring (_dependence, _hierarchical, _smoothing,
                              _calibration, _stability, _standardization, _response)
  inference/                  WLS statistics, linear HAC geometry and Gaussian/AR1 calibration
  priors/                     sign constraints and adaptive weights, OLS prior centres, expert
                              bounds and mapping, prior inference and risk (_signs, _ols, _bounds,
                              _expert_map, _inference, _risk)
  linear_model/               LassoModel (_estimator) orchestrating _settings, _preparation,
                              _restrictions, _dispatch, _state, _nowcast, _inspection; result
                              types and the mode table (_types); CVXPY solvers (_solvers/)
  covariance/                 factor covariance containers and assembly, residual correlation
  diagnostics/                residual diagnostics and effective sparsity, offline lineage
  model_selection/            LassoModelCV and LassoModelDiagonalityCV (_cv, _diagonality)
tests/                        test modules (top-level, test_*.py)
docs/                         Sphinx site: Markdown pages and generated api.rst
docs/images/                  reviewed exhibit previews and analytics_manifest.json
examples/                     runnable examples; examples/docs/ holds the articles' canonical scripts
tools/                        check_docs.py, docs_inventory.json, docs_analytics/ (exhibit registry),
                              api_contract.py (importable API contract)
benchmarks/                   performance benchmarks
papers/sign_pooling_2026/     local-only sign-pooling paper and active replication (ignored)
projects/                     untracked working papers and research projects; never staged
projects/jss_2026/            local JSS workspace (ignored)
agents/                       local, git-ignored roadmaps, audits and reports
COMPARISON.md                 empirical comparison against competing packages
COMPATIBILITY.md              scikit-learn compatibility notes
```

Subpackages import only downward: `cluster` and `inference` use `utils`; `priors` uses `utils`
and `inference`; `covariance` may use `utils`, `cluster` and `inference`; `linear_model` uses
`utils`, `cluster` and `priors`; `diagnostics` uses `utils`
and `covariance`; `model_selection` uses `utils`, `linear_model` and `diagnostics`
(`tests/test_import_boundaries.py`). Package code imports the private module that owns a name,
never a removed flat module, the root or another subpackage's `__init__`. Every root export is
listed in exactly one subpackage `__all__`, and subpackages export nothing else: a new public
name goes into the root `__all__`, its subpackage `__all__` and an owning article (below).
`tests/data/api_contract.json` (written by `tools/api_contract.py`) pins the public contract.
The 19 historical flat modules and `_compat.py` were removed in 1.0.0; do not restore aliases.
A helper imported by name into several private modules is looked up in each; instrumentation
patches those implementation namespaces directly. `COMPATIBILITY.md` explains the 1.x policy.

The ``src`` layout is load-bearing: imports from a checkout must resolve through
``src/factorlasso/``, and the wheel job independently tests the built wheel and sdist from outside
the checkout so repository files cannot shadow an incomplete artifact.

## Commands

```bash
uv sync --locked --group test                              # exact test environment
uv run --no-sync pytest                                   # full suite (testpaths = tests)
uv run --no-sync pytest tests/test_integration.py -v      # one module
uv run --no-sync pytest --cov=factorlasso --cov-report=term-missing -q
uv run --locked --only-group lint ruff check src/factorlasso tests
```

Documentation checks use the `docs` extra together with the `test` group. Build from a local
source export and write output outside the checkout:

```bash
uv sync --locked --extra docs --group test
uv run --no-sync python tools/check_docs.py                        # adopted pages, symbol ownership
uv run --no-sync python tools/check_docs.py --files docs/<article>.md
uv run --no-sync pytest tests/test_examples.py tests/test_docs_tooling.py tests/test_docs_config.py
uv run --no-sync python -m tools.docs_analytics.run --list         # every displayed image registered
uv run --no-sync python -m tools.docs_analytics.run --all --output-root <new-dir-outside-checkout>
uv run --no-sync python -m tools.docs_analytics.run --verify       # previews match the manifest
uv run --no-sync python -m sphinx -E -W --keep-going -b html docs <output>/html
uv run --no-sync python -m sphinx -E -W -b doctest docs <output>/doctest
```

`tools/check_docs.py --all` is the completion gate and fails while any article is planned or
pending. The uv rules at the top of this file apply to these commands as to every other.

Optional extras: `docs`, `simulations` (for the local JSS simulation harness). Development tools
live in the `test`, `lint`, and `audit` dependency groups. Supported Python is >= 3.10; CI runs
3.10 – 3.14 on Linux and preserves the repository's full cross-platform product matrix.

## Conventions

- Test files are named `test_*.py` and live in the top-level `tests/` directory.
- Line length 100 (`ruff`, baseline rules `E`, `F`, `W`). Import sorting is not gated; preserve the
  surrounding file's established grouping instead of mechanically reformatting it.
- **Two invariants are enforced by ruff rather than written down**, both green on the package as
  it stands, so a violation is always something you just introduced:
  - `TID251` fails any import of `qis`, `optimalportfolios`, `factormodels`, `trendfollowing`,
    `privateassets` or `stochvolmodels`. As a leaf package, `factorlasso` cannot import its
    consumers `factormodels` and `privateassets` (optional `factors` extra). The small runtime
    surface (numpy, pandas, scipy, cvxpy, openpyxl) is a JSS submission constraint.
    If a change requires one of these imports, put the code in the consumer.
  - `TID253` fails a **module-level** import of `sklearn` anywhere in `src/factorlasso/`. See the
    constraint below for the one deliberate exception and its shape. `tests/`, `benchmarks/` and
    `papers/` are exempt in `per-file-ignores`: scikit-learn is a legitimate test dependency there.
  - `ICN` pins `import numpy as np` and `import pandas as pd`. Ruff's default alias map is
    replaced rather than extended, so other libraries keep their own aliasing.
- The estimator follows scikit-learn conventions: constructor parameters are stored
  unmodified, fitted attributes end with a trailing underscore, and `fit` returns
  `self`. `COMPATIBILITY.md` documents what this guarantees — keep it true.
- Convex problems are expressed with `cvxpy`.
- Dataclasses carry estimator configuration and result containers.
- **Statistics taken from the literature carry their source in the module docstring.**
  `diagnostics/_residuals.py` has a `References` section naming Schott (2005) for the sphericity
  statistic, Marchenko-Pastur (1967) and Laloux et al. (1999) for the spectral edge, and
  Gagliardini, Ossola and Scaillet (2019) for reading the largest residual eigenvalue as an
  omitted-factor test and for the "smallest model that passes" selection shape. Keep that section
  true, and state what the package's adaptation does NOT inherit from the source — here, the
  `nu = n - k - 1` charge is heuristic and the calibration does not account for the loadings being
  estimated. A statistic without a source in the header reads as though it was derived here.
- Runtime dependencies are numpy, pandas, scipy, cvxpy and openpyxl. scikit-learn is a
  **test-group** dependency only: the package is compatible with sklearn but must not
  import it at runtime.

## Constraints — do not do these

- Do not import scikit-learn at module level in package code; `ruff`'s `TID253` fails if you do.
  Compatibility is achieved by following its conventions, not by depending on it — `scikit-learn`
  is in the `test` dependency group only, and `import factorlasso` leaves `sklearn` absent from
  `sys.modules`.
  **One deliberate exception:** `__sklearn_tags__` in `linear_model/_estimator.py` imports
  `sklearn.utils` inside the method behind a `try/except`, so an older scikit-learn that does not
  call the hook falls through and a missing scikit-learn cannot break an import. It runs only when
  scikit-learn is installed and calling it. Any future exception keeps that shape: inside the
  function, guarded, and reachable only from a scikit-learn code path.
- Do not change estimator defaults, penalty scaling, or the sign-constraint logic
  without re-running the replication and comparison material (see below).
- Do not break the sklearn API contract (`get_params`/`set_params`, trailing-underscore
  fitted attributes) documented in `COMPATIBILITY.md`. Both `factormodels` and the optional
  `factors` extra of `privateassets` rely on it.
- Do not add a root export, a `LassoModel` setting or a fitted attribute without a named call
  site in a consumer (`factormodels`, `privateassets`, Rosaa) or in a paper or project
  workspace. State the call site when proposing the change.
- If no call site reads a diagnostic, return it from a function. Do not store it on the model.
- Do not relicense or copy code from MIT-licensed sibling packages into this repository
  without checking direction of licence compatibility.

<!-- ===== SHARED AGENT CORE (standalone variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-29, agent core v1.8; scoped FactorLasso amendment -->

## Domain invariants

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- **No look-ahead in any rolling or expanding estimation.** Estimation is point-in-time; a
  full-sample statistic inside a rolling path is forward-looking and wrong even when it runs
  clean.
- Conventions are stated, never implied: return frequency, annualisation, covariance scaling.
  One convention per concept across the stack — if this package and a sibling disagree, that is
  a bug to report, not a difference to accommodate.

## Dependency surface

This package is a leaf: it imports nothing from the stack (see Conventions, `TID251`), and its
small runtime surface is a design constraint, not a preference. Ask before adding any
dependency.

**Never invent a symbol.** Set `$py` to the repository’s Python executable.
List all declared exports, including names loaded on demand, with
`& $py -c "import factorlasso; print(factorlasso.__all__)"`.
Check keyword arguments against the callable’s signature. Report missing symbols
before writing code that depends on them.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: estimation windows, penalty scaling, sign constraints, covariance assembly, anything
  cross-validated or resampled. Verify against a reference computed a different way, and say
  which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->

## Replication contract

`papers/sign_pooling_2026/` is the private forecasting revision workspace; its README
separates the working revision from archived source snapshots. The JSS manuscript
and simulation harness are in the local `projects/jss_2026/` workspace.
Numbers in the paper, in `COMPARISON.md`, and in the JSS submission must
reproduce exactly. Any change to estimator internals, cross-validation, or covariance
assembly requires re-running the replication scripts and diffing the output against the
published tables. Report differences rather than updating the tables to match new
output.

## Release checklist

A release touches three version locations. All three must agree:

1. `version` in `pyproject.toml`
2. `version` and `date-released` in `CITATION.cff`
3. the software BibTeX entry in `README.md` (if it pins a version)

For an authorized publication: commit, tag that exact main-reachable commit as
`v<version>`, then build, verify and publish its artifacts. Frequent PyPI updates are
supported. A GitHub Release page is optional and created only when requested; it is not
required for a local build, pip installation or routine package publication. Development
versions on main may be ahead of PyPI. Do not publish or bump a version for unrelated work.
