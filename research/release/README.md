# Release review · 1.0.0

**Accepted for research publication. Rejected for capital deployment.** The historical test failed the minimum evidence standard. Preserve the original one-day paper approvals. Observe the four-day model and the challenger side by side without changing the approvals. No brokerage connection, forward collection or live orders are active.

[Technical paper](../reports/Research-Release.pdf) · [Decision](decision.json) · [Runtime freeze](../fieldwork/RUNTIME.sha256) · [Complete study index](../README.md) · [Operating guide](../fieldwork/OPERATIONS.md)

## Phase 17 · Scope and findings

This is an internal review of the repository as of December 27, 2026. The work includes a repository-wide source and release inventory, tests of the numerical and operating modules, targeted inspection of time alignment, and separate reconstruction of the primary results. It uses the same underlying historical sources. No outside auditor has signed off. A source scan cannot rule out all errors or establish the provenance of a vendor observation.

| Question | Evidence and decision |
|---|---|
| Did the starting experiment change? | Reran the cached study in a separate output directory. All 14 CSVs matched at absolute and relative tolerance 1e−7. Four original trades returned −3.82%. |
| How was earlier work checked? | The archived Study 01 reconciler checked 1,705 baseline and 1,415 revision records, 1,202 comparison dates and the separate mid-cap control. The subsequent research modules have individual regression suites. We did not redownload or regenerate every historical vendor file. |
| Could the decision features use future observations? | Reconstructed 16 fields on each of 6,376 training records and 8,004 evaluation records from 252 sessions through the signal close. The largest absolute difference was below 7e−14. The signal and pair keys came from the archive. The raw 2024 rehearsal separately reran detection on every session. |
| Could immature labels enter fitting? | Verified T+22 maturity against the trading calendar, same-quarter membership, the 15-year window and the strict five-session cutoff. The alternative solver used only training observations to construct location, scale and weights. |
| Did the primary result depend on one implementation? | [Separate code](replicate.py) uses the coded event files directly and imports no original model functions. It reconstructs held wealth and targets, removes the intercept by weighted centering, solves augmented least squares with pivoted QR, enumerates balanced lots, maintains daily equity through pending fills and exits, and resamples via quarter frequencies. All six account totals and trade counts, 160 quarterly rows and 28 interval endpoints matched within 1e−10. |
| How much forward evidence exists? | None. The 2024 exercise reproduced 46 standard and nine late forecasts and outcomes, without the 275 contemporaneous quote records. The six-session synthetic test exercises complete quote accounting only. |
| Were the other diagnostics checked? | Reran the Study 11–13 data checks, model fits, 70 execution cases, 64 capacity cases, exclusions, training gaps, refits and cash analysis against the archived outputs. Alternative statsmodels HAC results agreed on all eight fits in the cash study. |
| How did operational safeguards change? | Added a first-use checksum check across 51 files and validation of version and source fingerprint on each prior external receipt. Tests alter the model digest, receipt fields and later prices. The underlying model parameters, costs, approvals and dates were unchanged. |

At release, **431 Python tests** and **14 website tests** passed. Nine complete Python suites ran from a clean export of public files (272 tests). These comprise 18 original project tests and 254 follow-up tests. The other four suites (159 tests) ran with the archived mid-cap inputs and outputs. A public checkout alone cannot run those four suites in full. The paper and homepage use the same frozen account summaries. Checks on the generated site cover both portfolio settings, theme persistence across pages, cash settings and five screen widths. Local test results and GitHub Actions runs have separate scopes.

### Limits to the inference

- **Selection.** The original hand-picked surviving stocks, the later rank cuts, holding period and choice of IJR were researched over familiar dates. The training pool overlaps the upper pool by rank across periods. These are chronological tests with common exposures. Evidence from the groups and studies cannot be added together.
- **Measurements.** Prices and adjusted returns can be restated. Last observations cannot establish delisting proceeds, splits, merger terms or identifier continuity. The fund comparison requires matched histories and excludes unmatched securities. Its dated disclosures do not guarantee point-in-time availability of the entire vendor data history.
- **Model.** The OLS estimate uses an Euler approximation. Half-life describes an expected level, not the time of the first target crossing. Short windows, nonstationary relationships and the orientation of the pair can affect fits. Estimated spread volatility and trailing beta cannot guarantee future risk.
- **Execution.** Full paired close fills, a 30% adverse gap convention and fixed costs are modeling assumptions. Short losses can exceed the shock. The capacity calculation estimates spreads and impact at a fixed schedule. It lacks live depth, recall and borrow data. Capital limits apply at sizing and can drift. Cash overlays cannot predict broker collateral terms.
- **Statistics.** The primary 95% intervals control the 28 specified comparisons within the final family only. Crisis exclusions and eight risk-adjusted estimates are additional diagnostics. The earlier research choices, serial regime shifts and very low exposure limit interpretation. The result is insufficient evidence of profit. It does not establish a zero true effect.

## Decision policy and change control

1. **Release integrity.** Any checksum, timing, accounting or replication mismatch blocks the affected release. Preserve the evidence, diagnose and correct it in a separately versioned candidate. Never silently replace a posted result.
2. **Historical evidence.** Apply the [frozen protocol](../fieldwork/PLAN.md). Both groups and both block lengths must clear positive lower bounds on all seven endpoints, with at least 30 trades in each applicable account and no undefined draws. Zero of 28 lower bounds passed. Even a pass on these reused data would only justify further research.
3. **Forward review.** The [2027 conditions](../fieldwork/FORWARD.md) require every scheduled session, no missed or unresolved signals, complete primary movement and quote coverage, at least 30 priced positive challenger lots, lower error on all four comparisons and positive stressed mean lot return. Missing evidence, a failed test or a manual stop keeps the decision on hold. An incomplete year stays inconclusive. No discretionary extension or retuning is part of this protocol.
4. **Capital decision.** A clean forward year only qualifies for independent review. A separate decision would require a new, prospectively fixed validation, verified point-in-time and terminal data, execution and collateral review, portfolio stress controls, and external risk approval. This software has no path to approve or route a trade.
5. **Stopping rule.** Tag v1.0.0 and end feature development. Reopen only for a reproducible defect, material new source evidence or a completed prospective record. Preserve the original release and all failed or missing observations. Set new comparisons before inspecting new outcomes.

## Phase 18 · Reproducing the release

From the repository root use Python 3.12 in a clean environment with LF line endings. The following commands verify the public release and run all 254 follow-up tests that belong to fully public suites.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r research/fieldwork/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python research/release/verify.py
(cd research/fieldwork && sha256sum -c RELEASE.sha256 && sha256sum -c RUNTIME.sha256)
for suite in entry execution fieldwork forward horizon lab release transfer; do
  (cd "research/$suite" && python -W error -m pytest -q) || exit 1
done
(cd research/fieldwork && python brief.py --verify && python desk.py demo)
```

[verify.py](verify.py) validates the [public inventory](FILES.sha256), parses Python sources, checks for backward filling and centered rolling windows, independently recomputes each uncertainty interval from public quarter totals and compares the result with [decision.json](decision.json). Checksums detect changes relative to a trusted copy. They do not prove an external registration date. Keep the tag and release digests separately.

To reproduce the public paper, install ReportLab 4.4.9 and supply Open Sans Regular, Semibold and Bold TTFs in `OPEN_SANS_DIR`. Run `python research/release/paper.py`. Font versions can affect the PDF bytes. The [web build instructions](../../site/README.md) use Node 24. The original study and earlier suites have their own dependency files and should run separately to avoid ambiguous imports. For the original run in another directory, copy `data/` there first to preserve the exact snapshot.

For the 18 original tests, install the [root dependencies](../../requirements.txt) in a separate virtual environment and run `python -m pytest -q` from the repository root.

**Private extensions.** The four suites under `research/midcap` (the top level, `payoff`, `selection` and `selection/validation`) require the corresponding archived extracts and detailed outputs. Run `python -m pytest -q` separately from each of those directories with its local requirements and the matching private archive in place.

With the matching coded extracts under `research/transfer/inputs` and `research/horizon/inputs`, run `python research/release/replicate.py`. To check the raw prefixes run `python research/release/causality.py /path/to/midcap` after the [upstream assembly](../fieldwork/README.md#run-and-verify). This also requires the private crosswalk. Follow the Study 11–13 instructions for the remaining tables. The public distribution excludes those inputs, raw provider archives, personal receipt stores and all paper journals.

Research only. This is not financial advice.
