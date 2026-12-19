# Questionnaire ↔ M2 Dimension Mapping

This document is the source-of-truth mapping used by `generator/regenerate_from_mapping.py` to regenerate candidate capability values and job functional values. It covers only the existing synthetic-data code universe; questionnaire items and M2 dimensions that are absent from the current schema remain out of scope and are **not** added.

## 1. Sources and scope

| Source | Role |
|---|---|
| `questions/physical_capabilities.md` | Physical capability questionnaire (M1–M23). |
| `questions/office_work_capability_assessment.md` | Office work capability assessment (Q01–Q35 are modeled as `OF01–OF34`; Q36–Q38 are out of scope). |
| `questions/whodas_36.md` | WHODAS 2.0 36-item questionnaire (`WH_D1_1–WH_D6_8` are modeled; H1–H3 are out of scope). |
| `shared_dimension_taxonomy_m2.md` | M2 dimension definitions (`D01–D17` are modeled; `D18` is out of scope). |
| `registry/registry.yaml` | Existing units, ranges, steps, directions, constraints, and option vocabularies. |
| `out/ground_truth.json` | **Read-only reference** from past occupations and personas. It is never modified. Its complete candidate `true_values` are used as the baseline for unmapped capability items, and its job `intensity_levels` are used when resampling job scalar demands. Regenerated values do not need to preserve `ground_truth.json` truth values. |
| `out/candidates/*.json`, `out/jobs/*.json` | Structural skeletons for IDs, categories, skills, CV text, job text, and demand rows. Job `workplace` rows are rebuilt from `registry/environment_checklist.json`. |

### Explicitly skipped / out of scope

- **Office Q36–Q38** (`OF35–OF37` equivalents) are **not added**. The existing office code universe stops at `OF34`.
- **WHODAS H1–H3** are **not added**. The existing WHODAS code universe is `WH_D1_1–WH_D6_8`.
- **M2 `D18`** is **not added**. The existing M2 dimension universe is `D01–D17`.
- No new capability codes, dimension codes, demand rows, or capability rows are introduced. Job `workplace` rows are rebuilt from the full E01–E28 environment checklist (`registry/environment_checklist.json`), superseding the earlier 10-code workplace subset. Other values in existing rows/fields are changed in place.
- `PC24` is retained as the existing supplemental item. **PC24 is not in `questions/physical_capabilities.md`**; it is a supplemental standing-tolerance item already present in the candidate schema and registry. It is used here as the candidate evidence for `D05`.
- `H1–H3` and `OF35–OF37` remain allowed by the candidate schema but are not emitted.

## 2. Capability items used as dimension evidence

Higher numeric values mean greater capability for every mapped candidate item except `OF33`, where fewer demonstrations/attempts is better. Units are compared after normalizing equivalent unit labels (`minutes` in the candidate registry and `min` in job demands are the same time unit).

| Candidate item | Semantics | Unit | Existing range / step | Direction | Used for |
|---|---|---|---|---|---|
| `PC01` | Heaviest object lifted floor-to-waist once or twice a day | kg | 2–50 / 1 | higher is better | `D01` |
| `PC06` | Heaviest loaded trolley/cart pushed 10 m on a smooth floor | kg | 20–300 / 5, log-scaled | higher is better | `D02` |
| `PC11` | Distance walked on level ground without resting | m | 20–3000 / 10, log-scaled | higher is better | `D07` |
| `PC13` | Flights of stairs climbed without stopping | flights | 0–10 / 1 | higher is better | `D08` |
| `PC14` | Highest single step/curb climbed without help | cm | 5–30 / 1 | higher is better | `D08` |
| `PC24` | Longest time standing in one place before needing to sit/move | minutes | 2–240 / 1, log-scaled | higher is better | `D05`, `D06` |
| `OF01` | Minutes that can be sat continuously at a desk before changing position | minutes | 5–240 / 1, log-scaled | higher is better | `D04`, `D06` |
| `OF08` | Stairs/steps climbed comfortably without stopping | steps | 0–60 / 1 | higher is better | `D08` |
| `OF25` | Spoken instructions understood and followed (out of 10) | `/10` | 0–10 / 1 | higher is better | `D16` |
| `OF26` | Written instructions understood and followed (out of 10) | `/10` | 0–10 / 1 | higher is better | `D16` |
| `OF33` | Demonstrations needed before independently doing a new five-step workflow | attempts | 1–10 / 1 | **lower is better** | `D16` |
| `WH_D1_2` | Remembering to do important things (WHODAS score) | score 1–5 | 1–5 | higher is better (proxy for memory) | `D16` fallback for mobility-only candidates |
| `WH_D1_3` | Analysing and finding day-to-day solutions (WHODAS score) | score 1–5 | 1–5 | higher is better | `D16` fallback for mobility-only candidates |
| `WH_D1_4` | Learning a new task (WHODAS score) | score 1–5 | 1–5 | higher is better | `D16` plain-language proxy |
| `WH_D1_5` | Generally understanding what people say (WHODAS score) | score 1–5 | 1–5 | higher is better | `D16` verbal fallback for mobility-only candidates |

All other existing `PC01–PC24`, `OF01–OF34`, and `WH_D1_1–WH_D6_8` rows are retained with complete values for every candidate except the five allowed missing-value candidates. They are not used as direct comparison evidence in this mapping; their values come from the separate `out/ground_truth.json` reference (subject to the registry constraints listed below). `ground_truth.json` is not updated.

Existing within-person constraints retained by validation:

- `PC02 <= PC01`
- `PC03 <= PC01`
- `PC19 <= PC01`
- `PC20 <= PC11`

## 3. Dimension mapping

### 3.1 Scalar / numeric dimensions

For scalar dimensions, candidate capacity is compared with the job requirement in the same unit. Outcome classes are defined on the ratio `r = candidate_capacity / job_requirement`:

| Outcome class | Ratio rule | Meaning |
|---|---|---|
| `far_fail` | `r < 0.75` | Candidate is far below the demand. |
| `near_fail` | `0.75 <= r < 1.00` | Candidate is close but does not meet the demand. |
| `near_pass` | `1.00 <= r < 1.25` | Candidate meets the demand with a close margin. |
| `comfortable_pass` | `r >= 1.25` | Candidate meets the demand comfortably. |

| M2 code | Job demand | Candidate evidence | Rule / units | Candidate categories with evidence | Job types |
|---|---|---|---|---|---|
| `D01` | Heaviest load lifted or carried (kg) | `PC01` | higher is better; kg vs kg | `mobility`, `both` | `mobility`, `both` |
| `D02` | Push/pull loaded cart mass (kg) | `PC06` | higher is better; kg vs kg | `mobility`, `both` | `mobility`, `both` |
| `D04` | Longest sitting without a break (min) | `OF01` | higher is better; minutes vs min | `office`, `both` | `office`, `both` |
| `D05` | Longest standing without a break (min) | `PC24` | higher is better; minutes vs min. `PC24` is supplemental and is not in the physical questionnaire Markdown. | `mobility`, `both` | `mobility`, `both` |
| `D06` | Maximum interval between posture changes (min) | `OF01` and/or `PC24` | Proxy: candidate posture tolerance is the maximum available of `OF01` (sitting) and `PC24` (standing). `office` uses `OF01`; `mobility` uses `PC24`; `both` uses `max(OF01, PC24)`. | any candidate with at least one of the two items | all existing job types |
| `D07` | Walking distance per trip (m) | `PC11` | higher is better; m vs m | `mobility`, `both` | `mobility`, `both` |

For `D06`, the proxy is documented explicitly because the existing questionnaires have sitting tolerance and standing tolerance, but no single posture-change item. A candidate with at least one available item can be compared; if a required item is `null` for a category that requires it, that candidate has no evidence for that pair and is reported separately.

### 3.2 Step-free route boolean (`D08`)

Job `D08` is boolean: `true` means the entrance/route is step-free, `false` means it is not. Candidate evidence is a **need** for a step-free route:

- Any candidate with `at_needs` containing one of `wheelchair`, `walker`, `cane`, or `mobility_aid` needs step-free access.
- A `mobility` candidate also needs step-free access if `PC13 < 1` flight **or** `PC14 < 15` cm.
- An `office` candidate also needs step-free access if `OF08 < 12` steps.
- A `both` candidate also needs step-free access if either the mobility stairs test or the office stairs test indicates a limitation.

Mapping thresholds follow the existing registry/config thresholds (`d08_min_flights = 1`, `d08_min_step_cm = 15`, `d08_min_office_steps = 12`).

Outcome rule:

- `pass`: the job is step-free **or** the candidate does not need a step-free route.
- `fail`: the job is not step-free **and** the candidate needs a step-free route.
- If a candidate has no fixed mobility-aid need and the relevant stairs item is `null` without another item establishing a limitation, D08 evidence for that pair is `unknown` (reported, not counted as pass/fail).

### 3.3 Multi-valued / set dimensions

For multi-valued dimensions, candidate options are compared with the set of options supplied by the job. Let `overlap = |candidate_set ∩ job_set|` and let `k = |candidate_set|`:

| Outcome class | Rule (share of candidate's options that the job supports/offers) | Meaning |
|---|---|---|
| `full_match` | `overlap / k == 1.0` | Every option the candidate can use is available. |
| `partial_high` | `0.5 <= overlap / k < 1.0` | Most candidate options are available. |
| `partial_low` | `0 < overlap / k < 0.5` | At least one candidate option is available, but few. |
| `no_match` | `overlap == 0` | None of the candidate's options is available. |

A binary pass/fail interpretation is also reported: `pass = overlap > 0`; `fail = no_match`.

| M2 code | Job field / vocabulary | Candidate field or derived set | Candidate categories | Job types |
|---|---|---|---|---|
| `D03` | `D03` list of accepted input methods: `keyboard`, `pointer`, `touch`, `voice`, `switch`, `gaze` | `input_methods` (non-empty subset of the same vocabulary) | all candidates (field present for all) | `office`, `both` |
| `D14` | `D14` list of information formats: `visual`, `audio`, `tactile` | `usable_formats` (non-empty subset of `visual`, `audio`, `tactile`) | all candidates (field present for all) | `office`, `both` |
| `D15` | Channel entries in `D15` after stripping `channel:`: `spoken`, `written`, `sign_language_interpreter`, `aac`. `provision:*` entries are **not assessable** from the existing candidate questionnaire and are ignored for the channel comparison. | `communication_channels` (non-empty subset of the four existing job channel names, without the `channel:` prefix) | all candidates | all existing job types |
| `D16` | `D16` list of instruction modes: `verbal`, `written`, `stepwise`, `visual`, `plain_language` | Derived capability set described below | all candidates | all existing job types |

#### D16 derived instruction-mode set

For each candidate, the following modes are included when the corresponding condition holds:

| Candidate mode | Existing evidence | Fallback for mobility-only candidates (when the office item is absent) |
|---|---|---|
| `verbal` | `OF25 >= 8` | `WH_D1_5 >= 3` |
| `written` | `OF26 >= 8` | `WH_D1_3 >= 3` |
| `stepwise` | `OF33 <= 3` (lower attempts is better) | `WH_D1_2 >= 3` |
| `visual` | `'visual' in usable_formats` | same |
| `plain_language` | `WH_D1_4 >= 3` | same |

The D16 candidate set must be non-empty. For `office` and `both` candidates, `OF25`, `OF26`, and `OF33` are the primary evidence; for `mobility` candidates (which do not have office capability rows), the existing WHODAS fallback thresholds apply. This is consistent with the existing registry's fallback pattern and does not add any new item codes.

### 3.4 Unassessable / job-only dimensions

These existing M2 dimensions have no valid candidate-side capability evidence in the existing candidate schema and questionnaire scope. Their job rows are preserved as reference values and are **not** included in the regenerated candidate/job balance target:

| M2 code | Reason |
|---|---|
| `D09` | Door/passage width is a workplace environment value; no candidate width requirement item exists in the retained questionnaire universe. |
| `D10` | Turning space at workstation is a workplace environment value; no matching candidate capability item exists. |
| `D11` | Noise is a workplace environment value; no candidate noise-sensitivity item exists. |
| `D12` | Light level is a workplace environment value; the office light questions Q36–Q38 are explicitly out of scope, and no candidate light-level item exists. |
| `D13` | Temperature range is a workplace environment value; no candidate temperature-tolerance item exists. |
| `D17` | Flexibility offered is a job policy set. Only `preferences.remote` exists on the candidate side; other flexibility items (hours, breaks, part-time, hybrid) have no candidate counterpart. It is retained as reference and not part of the controlled balance target. |

`D18` is not modeled and is explicitly out of scope (see Section 1).

## 4. Controlled distribution target

The generator uses the existing job values as reference and regenerates values so that, over all assessable candidate×job pairs with known job evidence and complete candidate evidence, the mapped outcome classes are controlled rather than left to accidental coverage:

| Dimension family | Classes | Target shares | Tolerance |
|---|---|---|---|
| Scalar `D01`, `D02`, `D04`, `D05`, `D06`, `D07` | `far_fail`, `near_fail`, `near_pass`, `comfortable_pass` | 25% each | ±10 percentage points per class |
| Boolean `D08` | `pass`, `fail` | 65% pass / 35% fail | ±10 percentage points per outcome |
| Set `D03`, `D14`, `D15`, `D16` | `full_match`, `partial_high`, `partial_low`, `no_match` | 25% each | ±10 percentage points per class |

The target is applied to pairs where the job row is `known` and the candidate has the evidence needed by the mapping above. Candidate pairs with `job unknown` / missing job demand rows and pairs involving candidates with missing capability values are reported separately and excluded from target percentages. `D09–D13` and `D17` are reported as unassessable and excluded from target validation.

Job functional values that are regenerated for the controlled design:

- Scalar `D01`, `D02`, `D04`, `D05`, `D06`, `D07` known values are resampled within the registry range using the read-only `ground_truth.json` job `intensity_levels` as the level reference, preserving row existence, units, unknown states, frequency/duration metadata, and version relationships. `D06` may additionally be adjusted through the same range to meet the scalar balance target after candidate capacities are derived from `OF01`/`PC24`.
- `D08` known booleans are reassigned across known jobs (same count of known vs unknown rows and same duplicate-version relationship) to meet the boolean target given candidates' step-free needs.
- Non-scalar job option sets (`D03`, `D14`, `D15`, `D16`, `D17`) and unassessable environment dimensions (`D09–D13`) are retained from the reference job files; candidate top-level option sets are regenerated to produce the set-dimension distributions. Job `workplace` rows are regenerated from the full E01–E28 environment checklist (`registry/environment_checklist.json`).

Candidate functional values that are regenerated:

- Mapped scalar capability items: `PC01`, `PC06`, `PC11`, `PC24`, `OF01`.
- D16 evidence items: `OF25`, `OF26`, `OF33`, `WH_D1_2`, `WH_D1_3`, `WH_D1_4`, `WH_D1_5` as needed for the candidate's category/profile.
- Candidate set fields: `input_methods`, `usable_formats`, `communication_channels`.
- `D08` uses existing retained `at_needs`, `PC13`, `PC14`, `OF08` values with complete baseline values from the `ground_truth.json` reference (subject to the five allowed missing candidates).
- All other capability values are filled from the complete `ground_truth.json` reference and any existing registry within-person constraints are enforced; this removes the broad accidental missingness of the original `out/` files while keeping the same item universe and schema.

Missing-value policy:

- Only the last five candidate records, `cand_0302`, `cand_0303`, `cand_0304`, `cand_0305`, and `cand_0306`, may contain null capability values (`value: null` or `score: null`).
- `cand_0301` must be completely filled and must not contain any null capability value.
- All other candidates (`cand_0001–cand_0301`) and all non-null rows of the last five remain complete.
- The exact null rows for the last five are deliberately selected in a deterministic, reproducible way by the generator; they are listed in the validation report.
- Job-side `value_state: "unknown"` is a separate existing schema state and is preserved; it is not counted as candidate functional missingness.

## 5. Machine-readable mapping configuration

The generator reads the YAML block below directly from this Markdown file.

<!-- BEGIN MAPPING CONFIG -->
```yaml
config_version: 1
seed: 20261217
target_tolerance_pp: 10.0
missing_candidates:
  - cand_0302
  - cand_0303
  - cand_0304
  - cand_0305
  - cand_0306
must_be_complete:
  - cand_0301
missing_rows_per_candidate: 5

scalar_bands:
  far_fail: [0.0, 0.75]
  near_fail: [0.75, 1.0]
  near_pass: [1.0, 1.25]
  comfortable_pass: [1.25, null]

scalar_targets:
  far_fail: 0.25
  near_fail: 0.25
  near_pass: 0.25
  comfortable_pass: 0.25

binary_targets:
  D08:
    pass: 0.65
    fail: 0.35

set_targets:
  full_match: 0.25
  partial_high: 0.25
  partial_low: 0.25
  no_match: 0.25

scalar_dimensions:
  D01:
    candidate_item: PC01
    direction: higher_better
    candidate_categories: [mobility, both]
    job_categories: [mobility, both]
  D02:
    candidate_item: PC06
    direction: higher_better
    candidate_categories: [mobility, both]
    job_categories: [mobility, both]
  D04:
    candidate_item: OF01
    direction: higher_better
    candidate_categories: [office, both]
    job_categories: [office, both]
  D05:
    candidate_item: PC24
    direction: higher_better
    candidate_categories: [mobility, both]
    job_categories: [mobility, both]
  D06:
    candidate_items: [OF01, PC24]
    aggregation: max_available
    direction: higher_better
    candidate_categories: [mobility, office, both]
    job_categories: [mobility, office, both]
  D07:
    candidate_item: PC11
    direction: higher_better
    candidate_categories: [mobility, both]
    job_categories: [mobility, both]

binary_dimensions:
  D08:
    rule: step_free_need
    fixed_needs: [wheelchair, walker, cane, mobility_aid]
    mobility_thresholds:
      min_flights: 1
      min_step_cm: 15
    office_thresholds:
      min_steps: 12
    candidate_categories: [mobility, office, both]
    job_categories: [mobility, office, both]

set_dimensions:
  D03:
    candidate_field: input_methods
    candidate_vocab: [keyboard, pointer, touch, voice, switch, gaze]
    job_dimension: D03
    job_prefix: null
    candidate_categories: [mobility, office, both]
    job_categories: [office, both]
  D14:
    candidate_field: usable_formats
    candidate_vocab: [visual, audio, tactile]
    job_dimension: D14
    job_prefix: null
    candidate_categories: [mobility, office, both]
    job_categories: [office, both]
  D15:
    candidate_field: communication_channels
    candidate_vocab: [spoken, written, sign_language_interpreter, aac]
    job_dimension: D15
    job_prefix: "channel:"
    candidate_categories: [mobility, office, both]
    job_categories: [mobility, office, both]
  D16:
    candidate_rule: instruction_modes
    candidate_vocab: [verbal, written, stepwise, visual, plain_language]
    job_dimension: D16
    job_prefix: null
    candidate_categories: [mobility, office, both]
    job_categories: [mobility, office, both]

unassessable_dimensions: [D09, D10, D11, D12, D13, D17]
out_of_scope_dimensions: [D18]
out_of_scope_items: [OF35, OF36, OF37, H1, H2, H3]
```
<!-- END MAPPING CONFIG -->

## 6. Generation and validation notes

- The generator writes only to `out_regenerated/` and never writes to `out/` or `out/ground_truth.json`.
- Original `out/` files remain the baseline for comparison.
- Each regenerated candidate keeps the same `candidate_id`, category, disability, skills, CV text, preferences, at-needs list, and item-code row set/order. Only functional capability values/methods/units and the mapped top-level functional option arrays are changed.
- Each regenerated job file keeps the same `job_id`, version, status, type, title, summary, description, work mode, location, skills, and demand-row codes/states/metadata. Its `workplace` rows are rebuilt from the E01–E28 environment checklist (`registry/environment_checklist.json`). Only the functional demand values described in Section 4 are changed otherwise.
- Validation checks the existing JSON schemas, ID/file counts, allowed codes, ranges, units, directions, within-person constraints, missingness policy, target balance tolerance, and that `out/ground_truth.json` is byte-for-byte unchanged.
