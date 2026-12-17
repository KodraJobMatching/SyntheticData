# Regenerated Data Balance Report

- Mapping source: `questionnaire_dimension_mapping.md`
- Ground truth (read-only): `out/ground_truth.json`
- Seed: `20261217`; target tolerance: `±10` percentage points
- Outputs: `306` candidate files, `160` job files (`150` unique job IDs)
- Validation: **PASS** (0 errors, 0 warnings)

## Mapped dimension outcomes

| Dimension | Kind | Target | Observed classes (%) | Pass / Fail | Max deviation (pp) | Within tolerance |
|---|---|---|---|---|---|---|
| D01 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | pass=50% / fail=50% | 0 | YES |
| D02 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=25.61%, near_fail=23.171%, near_pass=20.732%, comfortable_pass=30.488% | pass=51.22% / fail=48.78% | 5.488 | YES |
| D03 | set | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | pass=75% / fail=25% | 0 | YES |
| D04 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=24.998%, near_fail=24.998%, near_pass=24.239%, comfortable_pass=25.765% | pass=50.004% / fail=49.996% | 0.765 | YES |
| D05 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | pass=50% / fail=50% | 0 | YES |
| D06 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | pass=50% / fail=50% | 0 | YES |
| D07 | scalar | far_fail=25%, near_fail=25%, near_pass=25%, comfortable_pass=25% | far_fail=24.989%, near_fail=25%, near_pass=25.011%, comfortable_pass=25% | pass=50.011% / fail=49.989% | 0.011 | YES |
| D08 | binary | pass=65%, fail=35% | pass=64.899%, fail=35.101% | pass=64.899% / fail=35.101% | 0.101 | YES |
| D09 | unassessable | — | job_only_unassessable | — | — | — |
| D10 | unassessable | — | job_only_unassessable | — | — | — |
| D11 | unassessable | — | job_only_unassessable | — | — | — |
| D12 | unassessable | — | job_only_unassessable | — | — | — |
| D13 | unassessable | — | job_only_unassessable | — | — | — |
| D14 | set | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | full_match=24.987%, partial_high=25.013%, partial_low=25.013%, no_match=24.987% | pass=75.013% / fail=24.987% | 0.013 | YES |
| D15 | set | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | pass=75% / fail=25% | 0 | YES |
| D16 | set | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | full_match=25%, partial_high=25%, partial_low=25%, no_match=25% | pass=75% / fail=25% | 0 | YES |
| D17 | unassessable | — | job_only_unassessable | — | — | — |
| D18 | out_of_scope | — | out_of_scope_absent | — | — | — |

## Missingness and validation details

- Candidates with null functional values: `cand_0302, cand_0303, cand_0304, cand_0305, cand_0306`
- Null capability rows per allowed candidate: `5` each
- `cand_0301` null rows: `0`
- Schema errors: `0`
- Ground truth unchanged (SHA-256): `bddcc0309b666e09e29377284bbb92d0a95e0391bef76d2a54575fc30377da1b` → `bddcc0309b666e09e29377284bbb92d0a95e0391bef76d2a54575fc30377da1b`
