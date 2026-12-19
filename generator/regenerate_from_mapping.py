#!/usr/bin/env python3
"""Regenerate candidate and job functional values from the questionnaire/dimension mapping.

Reads:
  - questionnaire_dimension_mapping.md (including its machine-readable YAML config block)
  - registry/registry.yaml
  - out/candidates/*.json and out/jobs/*.json (structural skeletons)
  - out/ground_truth.json (READ-ONLY reference)

Writes only under out_regenerated/:
  - candidates/*.json
  - jobs/*.json
  - manifest.json
  - balance_report.json / balance_report.md
  - validation_report.json

The original out/ directory and out/ground_truth.json are never modified.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import yaml

try:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "This regenerator requires numpy and scipy (scipy.optimize.milp). "
        f"Import failed: {exc}"
    )

try:
    from jsonschema import Draft7Validator
except Exception:  # pragma: no cover
    Draft7Validator = None

GENERATOR_DIR = Path(__file__).resolve().parent
if str(GENERATOR_DIR) not in sys.path:
    sys.path.insert(0, str(GENERATOR_DIR))

from jobs import build_workplace  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
MAPPING_PATH = ROOT / "questionnaire_dimension_mapping.md"
REGISTRY_PATH = ROOT / "registry" / "registry.yaml"
ENV_CHECKLIST_PATH = ROOT / "registry" / "environment_checklist.json"
REGISTRY_CONFIG_PATH = ROOT / "registry" / "config.yaml"
SOURCE_OUT = ROOT / "out"
SOURCE_CANDIDATES = SOURCE_OUT / "candidates"
SOURCE_JOBS = SOURCE_OUT / "jobs"
GROUND_TRUTH_PATH = SOURCE_OUT / "ground_truth.json"
OUT_DIR = ROOT / "out_regenerated"
OUT_CANDIDATES = OUT_DIR / "candidates"
OUT_JOBS = OUT_DIR / "jobs"
CANDIDATE_SCHEMA = ROOT / "schemas" / "candidate_v0_2.json"
JOB_SCHEMA = ROOT / "schemas" / "job_m2.json"

SCALAR_CLASSES = ["far_fail", "near_fail", "near_pass", "comfortable_pass"]
SET_CLASSES = ["full_match", "partial_high", "partial_low", "no_match"]
D16_BASE_MODES = ["verbal", "written", "stepwise", "plain_language"]
D16_VISUAL = "visual"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_rng(seed: Any, *parts: Any) -> random.Random:
    """Deterministic RNG whose state does not depend on PYTHONHASHSEED."""
    raw = "|".join([str(seed), *[str(p) for p in parts]]).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def parse_mapping_config(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        r"<!--\s*BEGIN MAPPING CONFIG\s*-->\s*```yaml\s*(.*?)```\s*<!--\s*END MAPPING CONFIG\s*-->",
        text,
        flags=re.S,
    )
    if not match:
        raise ValueError(f"Could not find the MAPPING CONFIG YAML block in {path}")
    cfg = yaml.safe_load(match.group(1))
    required = [
        "seed",
        "target_tolerance_pp",
        "missing_candidates",
        "must_be_complete",
        "scalar_bands",
        "scalar_targets",
        "binary_targets",
        "set_targets",
        "scalar_dimensions",
        "binary_dimensions",
        "set_dimensions",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Mapping config is missing keys: {missing}")
    return cfg


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def round_number(value: float) -> Any:
    value = round(float(value), 6)
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return value


def snap_scalar(value: float, spec: Dict[str, Any]) -> Any:
    lo, hi = spec["range"]
    step = spec.get("step", 1) or 1
    v = float(value)
    v = max(float(lo), min(float(hi), v))
    v = float(lo) + round((v - float(lo)) / float(step)) * float(step)
    v = max(float(lo), min(float(hi), v))
    return round_number(v)


def scalar_grid(spec: Dict[str, Any]) -> List[Any]:
    lo, hi = spec["range"]
    step = spec.get("step", 1) or 1
    n = int(round((float(hi) - float(lo)) / float(step)))
    vals = []
    for i in range(n + 1):
        v = float(lo) + i * float(step)
        if v > float(hi) + 1e-9:
            break
        vals.append(round_number(v))
    return vals


def scalar_class_index(capacity: float, requirement: float, bands: Dict[str, Any]) -> int:
    if requirement == 0:
        return 0
    ratio = float(capacity) / float(requirement)
    if ratio < bands["far_fail"][1]:
        return 0
    if ratio < bands["near_fail"][1]:
        return 1
    if ratio < bands["near_pass"][1]:
        return 2
    return 3


def set_class_index(candidate_set: Iterable[str], job_set: Iterable[str]) -> int:
    c = set(candidate_set)
    j = set(job_set)
    if not c:
        return 3
    overlap = len(c & j)
    if overlap == 0:
        return 3
    if overlap == len(c):
        return 0
    if overlap / len(c) >= 0.5:
        return 1
    return 2


def nonempty_subsets(vocab: Sequence[str]) -> List[Tuple[str, ...]]:
    out: List[Tuple[str, ...]] = []
    for k in range(1, len(vocab) + 1):
        for comb in itertools.combinations(vocab, k):
            out.append(tuple(comb))
    return out


def solve_group_counts(
    groups_contribs: Sequence[Sequence[Sequence[int]]],
    group_totals: Sequence[int],
    target_counts: Sequence[float],
    time_limit: float = 90.0,
) -> List[List[int]]:
    """Choose integer option counts per group to get close to target class totals.

    groups_contribs[g][p][k] is the class-k count contributed by one unit of
    profile/option p in group g. The sum of selected units in group g must equal
    group_totals[g]. We minimise the L1 deviation from target_counts[k].
    """
    K = len(target_counts)
    offsets = []
    total_opts = 0
    flat_contribs: List[List[int]] = []
    for g, contribs in enumerate(groups_contribs):
        offsets.append((total_opts, total_opts + len(contribs)))
        total_opts += len(contribs)
        flat_contribs.extend([list(c) for c in contribs])
    if total_opts == 0:
        raise ValueError("No options supplied to solve_group_counts")
    nvar = total_opts + K
    c_obj = np.r_[np.zeros(total_opts), np.ones(K)]
    A = []
    lb = []
    ub = []
    # group total constraints
    for g, total in enumerate(group_totals):
        row = np.zeros(nvar)
        a, b = offsets[g]
        row[a:b] = 1.0
        A.append(row)
        lb.append(float(total))
        ub.append(float(total))
    # deviation constraints for every class
    for k in range(K):
        row_le = np.zeros(nvar)
        row_ge = np.zeros(nvar)
        for idx, contrib in enumerate(flat_contribs):
            row_le[idx] = contrib[k]
            row_ge[idx] = -contrib[k]
        row_le[total_opts + k] = -1.0  # Cx - e <= T
        row_ge[total_opts + k] = -1.0  # -Cx - e <= -T
        A.append(row_le)
        lb.append(-np.inf)
        ub.append(float(target_counts[k]))
        A.append(row_ge)
        lb.append(-np.inf)
        ub.append(-float(target_counts[k]))
    integrality = np.r_[np.ones(total_opts), np.zeros(K)]
    bounds = Bounds(np.zeros(nvar), np.full(nvar, np.inf))
    constraints = LinearConstraint(np.asarray(A), np.asarray(lb), np.asarray(ub))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    if res.x is None:
        raise RuntimeError(f"MILP did not return a solution: {res.message} (status {res.status})")
    raw_counts = res.x[:total_opts]
    counts_all = [int(round(x)) for x in raw_counts]
    # Fix tiny numerical drift so group totals are exact.
    for g, total in enumerate(group_totals):
        a, b = offsets[g]
        delta = int(total) - sum(counts_all[a:b])
        if delta != 0:
            # add/remove at the largest-count option in the group
            idx = max(range(a, b), key=lambda i: counts_all[i])
            counts_all[idx] += delta
            if counts_all[idx] < 0:
                raise RuntimeError("Negative count after MILP rounding repair")
    out: List[List[int]] = []
    for g in range(len(groups_contribs)):
        a, b = offsets[g]
        out.append(counts_all[a:b])
    return out


def expand_counts(counts: Sequence[int], options: Sequence[Any], rng: random.Random) -> List[Any]:
    values: List[Any] = []
    for cnt, opt in zip(counts, options):
        values.extend([opt] * int(cnt))
    rng.shuffle(values)
    return values


def find_cap_row(candidate: Dict[str, Any], code: str) -> Dict[str, Any] | None:
    for row in candidate.get("capabilities", []):
        if row.get("item_code") == code:
            return row
    return None


def cap_value(candidate: Dict[str, Any], code: str) -> Any:
    row = find_cap_row(candidate, code)
    if row is None:
        return None
    if "value" in row:
        return row.get("value")
    return row.get("score")


def find_demand_row(job: Dict[str, Any], code: str) -> Dict[str, Any] | None:
    for row in job.get("demands", []):
        if row.get("dimension_code") == code:
            return row
    return None


def latest_jobs(job_docs_by_id: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for jid, docs in job_docs_by_id.items():
        out[jid] = max(docs, key=lambda d: int(d.get("job_version", 1)))
    return out


def build_job_rows_set(job: Dict[str, Any], code: str, prefix: str | None) -> set[str] | None:
    row = find_demand_row(job, code)
    if row is None or row.get("value_state") != "known" or not isinstance(row.get("value"), list):
        return None
    vals = set()
    for item in row["value"]:
        if prefix:
            if isinstance(item, str) and item.startswith(prefix):
                vals.add(item[len(prefix):])
        else:
            vals.add(item)
    return vals


def resample_job_scalar_value(
    orig: Any, spec: Dict[str, Any], level: Any, rng: random.Random
) -> Any:
    orig_f = float(orig)
    if level is not None:
        lo, hi = spec["range"]
        t = (float(level) + 0.5) / 4.0
        if spec.get("scale") == "log":
            level_center = math.exp(math.log(float(lo)) + t * (math.log(float(hi)) - math.log(float(lo))))
        else:
            level_center = float(lo) + t * (float(hi) - float(lo))
        base = 0.78 * orig_f + 0.22 * level_center
    else:
        base = orig_f
    if spec.get("scale") == "log":
        factor = math.exp(rng.uniform(math.log(0.82), math.log(1.22)))
    else:
        factor = rng.uniform(0.82, 1.22)
    return snap_scalar(base * factor, spec)


def candidate_d06_capacity(candidate: Dict[str, Any]) -> Any:
    cat = candidate["job_category"]
    of01 = cap_value(candidate, "OF01")
    pc24 = cap_value(candidate, "PC24")
    if cat == "office":
        return of01
    if cat == "mobility":
        return pc24
    vals = [v for v in (of01, pc24) if isinstance(v, (int, float))]
    return max(vals) if vals else None


def candidate_d08_need(candidate: Dict[str, Any], cfg: Dict[str, Any]) -> bool | None:
    rule = cfg["binary_dimensions"]["D08"]
    if set(candidate.get("at_needs", [])) & set(rule["fixed_needs"]):
        return True
    cat = candidate["job_category"]
    pc13 = cap_value(candidate, "PC13")
    pc14 = cap_value(candidate, "PC14")
    of08 = cap_value(candidate, "OF08")
    mob = rule["mobility_thresholds"]
    off = rule["office_thresholds"]

    def pc13_bad(v: Any) -> bool | None:
        return None if not isinstance(v, (int, float)) else (float(v) < float(mob["min_flights"]))

    def pc14_bad(v: Any) -> bool | None:
        return None if not isinstance(v, (int, float)) else (float(v) < float(mob["min_step_cm"]))

    def of08_bad(v: Any) -> bool | None:
        return None if not isinstance(v, (int, float)) else (float(v) < float(off["min_steps"]))

    if cat == "mobility":
        a, b = pc13_bad(pc13), pc14_bad(pc14)
        if a is True or b is True:
            return True
        if a is None or b is None:
            return None
        return False
    if cat == "office":
        return of08_bad(of08)
    # both
    flags = [pc13_bad(pc13), pc14_bad(pc14), of08_bad(of08)]
    if any(x is True for x in flags):
        return True
    if any(x is None for x in flags):
        return None
    return False


def candidate_d16_modes(candidate: Dict[str, Any]) -> set[str] | None:
    cat = candidate["job_category"]
    modes: set[str] = set()
    if cat in ("office", "both"):
        of25 = cap_value(candidate, "OF25")
        of26 = cap_value(candidate, "OF26")
        of33 = cap_value(candidate, "OF33")
        if not all(isinstance(v, (int, float)) for v in (of25, of26, of33)):
            return None
        if float(of25) >= 8:
            modes.add("verbal")
        if float(of26) >= 8:
            modes.add("written")
        if float(of33) <= 3:
            modes.add("stepwise")
    else:
        wh5 = cap_value(candidate, "WH_D1_5")
        wh3 = cap_value(candidate, "WH_D1_3")
        wh2 = cap_value(candidate, "WH_D1_2")
        if not all(isinstance(v, (int, float)) for v in (wh5, wh3, wh2)):
            return None
        if float(wh5) >= 3:
            modes.add("verbal")
        if float(wh3) >= 3:
            modes.add("written")
        if float(wh2) >= 3:
            modes.add("stepwise")
    wh4 = cap_value(candidate, "WH_D1_4")
    if not isinstance(wh4, (int, float)):
        return None
    if float(wh4) >= 3:
        modes.add("plain_language")
    if "visual" in set(candidate.get("usable_formats", [])):
        modes.add("visual")
    return modes


def main() -> None:
    # ------------------------------------------------------------------ load
    cfg = parse_mapping_config(MAPPING_PATH)
    seed = cfg["seed"]
    tolerance = float(cfg["target_tolerance_pp"])
    registry = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    cand_item_specs = registry["candidate_items"]
    job_demand_specs = registry["job_demands"]
    constraints_le = registry["constraints_le"]

    env_checklist = json_load(ENV_CHECKLIST_PATH)
    workplace_items = {
        item["code"]: item
        for item in env_checklist["items"]
    }
    workplace_registry = {
        "workplace_items": workplace_items,
        "verification_weights": registry.get("verification_weights", {}),
    }
    workplace_cfg = (
        yaml.safe_load(REGISTRY_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    )

    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(GROUND_TRUTH_PATH)
    ground_truth_hash_before = sha256_file(GROUND_TRUTH_PATH)
    ground_truth = json_load(GROUND_TRUTH_PATH)
    gt_candidates = ground_truth["candidates"]
    gt_jobs = ground_truth["jobs"]

    source_candidate_docs: Dict[str, Dict[str, Any]] = {}
    source_candidate_files: Dict[str, Path] = {}
    for p in sorted(SOURCE_CANDIDATES.glob("*.json")):
        doc = json_load(p)
        cid = doc["candidate_id"]
        source_candidate_docs[cid] = doc
        source_candidate_files[cid] = p
    candidate_ids = sorted(source_candidate_docs)
    N = len(candidate_ids)

    job_docs: Dict[str, Dict[str, Any]] = {}
    job_file_paths: Dict[str, Path] = {}
    job_docs_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in sorted(SOURCE_JOBS.glob("*.json")):
        doc = json_load(p)
        job_docs[p.name] = doc
        job_file_paths[p.name] = p
        job_docs_by_id[doc["job_id"]].append(doc)
    latest_by_id = latest_jobs(job_docs_by_id)
    job_ids = sorted(latest_by_id)

    # ------------------------------------------- 0) workplace facts
    # Rebuild every job's workplace rows from the extracted environment
    # checklist seed list (registry/environment_checklist.json). Versions of
    # the same job share a job_id (and therefore the same index), so they get
    # the same underlying workplace facts.
    def job_index_from_id(job_id: str) -> int:
        match = re.search(r"(\d+)$", str(job_id))
        if not match:
            raise ValueError(f"Cannot parse job index from job_id: {job_id}")
        return int(match.group(1))

    workplace_seed = cfg["seed"]
    for doc in job_docs.values():
        doc["workplace"] = build_workplace(
            workplace_seed,
            job_index_from_id(doc["job_id"]),
            doc["job_type"],
            workplace_registry,
            workplace_cfg,
        )

    def set_job_known_value(jid: str, code: str, new_value: Any) -> None:
        any_updated = False
        for doc in job_docs_by_id[jid]:
            row = find_demand_row(doc, code)
            if row is not None and row.get("value_state") == "known":
                row["value"] = new_value
                any_updated = True
        if not any_updated:
            raise RuntimeError(f"No known demand row {code} found for {jid}")

    def job_reqs_latest(code: str, job_categories: Sequence[str]) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        cats = set(job_categories)
        for jid in job_ids:
            job = latest_by_id[jid]
            if job.get("job_type") not in cats:
                continue
            row = find_demand_row(job, code)
            if row is None or row.get("value_state") != "known":
                continue
            v = row.get("value")
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.append((jid, v))
        return out

    # ---------------------------------------------------- 1) job resampling
    # Resample mapped scalar job demand values around the reference value,
    # blended with the read-only ground-truth intensity level reference.
    for code, dimcfg in cfg["scalar_dimensions"].items():
        spec = job_demand_specs[code]
        cats = dimcfg.get("job_categories", ["mobility", "office", "both"])
        for jid in job_ids:
            job = latest_by_id[jid]
            if job.get("job_type") not in cats:
                continue
            row = find_demand_row(job, code)
            if row is None or row.get("value_state") != "known":
                continue
            orig = row.get("value")
            if isinstance(orig, bool) or not isinstance(orig, (int, float)):
                continue
            level = (gt_jobs.get(jid, {}).get("intensity_levels") or {}).get(code)
            rng = stable_rng(seed, "job_scalar", jid, code, level)
            new_val = resample_job_scalar_value(orig, spec, level, rng)
            set_job_known_value(jid, code, new_val)

    # -------------------------------------------------- 2) candidate scalar
    candidate_override_values: Dict[Tuple[str, str], Any] = {}
    scalar_calibration_summary: Dict[str, Any] = {}

    def assign_candidate_scalar_item(dim_code: str, item_code: str) -> None:
        dimcfg = cfg["scalar_dimensions"][dim_code]
        spec = cand_item_specs[item_code]
        req_pairs = job_reqs_latest(dim_code, dimcfg["job_categories"])
        if not req_pairs:
            raise RuntimeError(f"No known job requirements for {dim_code}")
        reqs = [float(v) for _, v in req_pairs]
        J = len(reqs)
        applicable = [cid for cid in candidate_ids if find_cap_row(source_candidate_docs[cid], item_code) is not None]
        Nc = len(applicable)
        grid = scalar_grid(spec)
        bands = cfg["scalar_bands"]
        K = 4
        contribs = []
        for v in grid:
            counts = [0, 0, 0, 0]
            for req in reqs:
                counts[scalar_class_index(float(v), req, bands)] += 1
            contribs.append(counts)
        target_props = [float(cfg["scalar_targets"][name]) for name in SCALAR_CLASSES]
        target_counts = [p * Nc * J for p in target_props]
        counts_groups = solve_group_counts([contribs], [Nc], target_counts)
        counts = counts_groups[0]
        rng = stable_rng(seed, "candidate_scalar", dim_code, item_code)
        assigned = expand_counts(counts, grid, rng)
        for cid, val in zip(applicable, assigned):
            candidate_override_values[(cid, item_code)] = val
        # expected class totals from the selected values
        expected = [0, 0, 0, 0]
        for val in assigned:
            for req in reqs:
                expected[scalar_class_index(float(val), req, bands)] += 1
        scalar_calibration_summary[dim_code] = {
            "item": item_code,
            "candidate_count": Nc,
            "known_job_count": J,
            "target_pairs": Nc * J,
            "expected_class_counts": dict(zip(SCALAR_CLASSES, expected)),
            "expected_class_pct": {
                name: round(expected[i] / (Nc * J) * 100.0, 3) for i, name in enumerate(SCALAR_CLASSES)
            },
            "distinct_values": len(set(assigned)),
        }

    for dim_code, item_code in [
        ("D01", "PC01"),
        ("D02", "PC06"),
        ("D04", "OF01"),
        ("D05", "PC24"),
        ("D07", "PC11"),
    ]:
        assign_candidate_scalar_item(dim_code, item_code)

    # D06 depends on the OF01/PC24 values assigned above; evaluate and, if
    # necessary, calibrate the job-side D06 values through the existing grid.
    # Build a temporary candidate view carrying overridden scalar values so D06
    # can see OF01/PC24 for every candidate (even before final JSON writing).
    candidate_temp = {}
    for cid in candidate_ids:
        c = copy.deepcopy(source_candidate_docs[cid])
        for (ccid, item), val in candidate_override_values.items():
            if ccid != cid:
                continue
            row = find_cap_row(c, item)
            if row is not None:
                row["value"] = val
                # ensure unit/method presence for temporary use is not needed
        candidate_temp[cid] = c

    def scalar_pair_counts(capacities: Sequence[float], reqs: Sequence[float]) -> List[int]:
        out = [0, 0, 0, 0]
        bands = cfg["scalar_bands"]
        for cap in capacities:
            for req in reqs:
                out[scalar_class_index(float(cap), float(req), bands)] += 1
        return out

    def calibrate_job_scalar(dim_code: str, capacities: Sequence[float]) -> Dict[str, Any]:
        dimcfg = cfg["scalar_dimensions"][dim_code]
        spec = job_demand_specs[dim_code]
        req_pairs = job_reqs_latest(dim_code, dimcfg["job_categories"])
        if not req_pairs:
            raise RuntimeError(f"No known job rows to calibrate for {dim_code}")
        J = len(req_pairs)
        Nc = len(capacities)
        grid = scalar_grid(spec)
        bands = cfg["scalar_bands"]
        contribs = []
        for v in grid:
            counts = [0, 0, 0, 0]
            for cap in capacities:
                counts[scalar_class_index(float(cap), float(v), bands)] += 1
            contribs.append(counts)
        target_props = [float(cfg["scalar_targets"][name]) for name in SCALAR_CLASSES]
        target_counts = [p * Nc * J for p in target_props]
        counts = solve_group_counts([contribs], [J], target_counts)[0]
        rng = stable_rng(seed, "job_scalar_calibration", dim_code)
        assigned = expand_counts(counts, grid, rng)
        for (jid, _), val in zip(req_pairs, assigned):
            set_job_known_value(jid, dim_code, val)
        after_counts = [0, 0, 0, 0]
        for (_, _), val in zip(req_pairs, assigned):
            for cap in capacities:
                after_counts[scalar_class_index(float(cap), float(val), bands)] += 1
        return {
            "job_count": J,
            "candidate_count": Nc,
            "class_counts": dict(zip(SCALAR_CLASSES, after_counts)),
            "class_pct": {
                name: round(after_counts[i] / (Nc * J) * 100.0, 3) for i, name in enumerate(SCALAR_CLASSES)
            },
        }

    # Evaluate D06 with the current resampled D06 job values.
    d06_caps = [candidate_d06_capacity(candidate_temp[cid]) for cid in candidate_ids]
    d06_caps = [float(v) for v in d06_caps if isinstance(v, (int, float))]
    d06_req_pairs = job_reqs_latest("D06", cfg["scalar_dimensions"]["D06"]["job_categories"])
    d06_reqs = [float(v) for _, v in d06_req_pairs]
    d06_counts = scalar_pair_counts(d06_caps, d06_reqs)
    d06_total = len(d06_caps) * len(d06_reqs)
    d06_dev = max(abs(d06_counts[i] / d06_total * 100.0 - float(cfg["scalar_targets"][SCALAR_CLASSES[i]]) * 100.0) for i in range(4))
    if d06_dev > tolerance * 0.65:
        recal = calibrate_job_scalar("D06", d06_caps)
        scalar_calibration_summary["D06"] = {
            "candidate_count": len(d06_caps),
            "known_job_count": len(d06_reqs),
            "job_side_recalibrated": True,
            "expected_class_counts": recal["class_counts"],
            "expected_class_pct": recal["class_pct"],
        }
    else:
        scalar_calibration_summary["D06"] = {
            "candidate_count": len(d06_caps),
            "known_job_count": len(d06_reqs),
            "job_side_recalibrated": False,
            "expected_class_counts": dict(zip(SCALAR_CLASSES, d06_counts)),
            "expected_class_pct": {
                name: round(d06_counts[i] / d06_total * 100.0, 3) for i, name in enumerate(SCALAR_CLASSES)
            },
        }

    # For the other scalar dims, check expected balance and recalibrate job
    # values only if the candidate-only calibration is outside tolerance.
    for dim_code, item_code in [
        ("D01", "PC01"),
        ("D02", "PC06"),
        ("D04", "OF01"),
        ("D05", "PC24"),
        ("D07", "PC11"),
    ]:
        dimcfg = cfg["scalar_dimensions"][dim_code]
        req_pairs = job_reqs_latest(dim_code, dimcfg["job_categories"])
        reqs = [float(v) for _, v in req_pairs]
        caps = [
            float(candidate_override_values[(cid, item_code)])
            for cid in candidate_ids
            if find_cap_row(source_candidate_docs[cid], item_code) is not None
        ]
        counts = scalar_pair_counts(caps, reqs)
        total = len(caps) * len(reqs)
        dev = max(
            abs(counts[i] / total * 100.0 - float(cfg["scalar_targets"][SCALAR_CLASSES[i]]) * 100.0)
            for i in range(4)
        )
        scalar_calibration_summary[dim_code]["initial_max_deviation_pp"] = round(dev, 3)
        if dev > tolerance * 0.85:
            recal = calibrate_job_scalar(dim_code, caps)
            scalar_calibration_summary[dim_code]["job_side_recalibrated"] = True
            scalar_calibration_summary[dim_code]["expected_class_counts"] = recal["class_counts"]
            scalar_calibration_summary[dim_code]["expected_class_pct"] = recal["class_pct"]
        else:
            scalar_calibration_summary[dim_code]["job_side_recalibrated"] = False

    # ----------------------------------------------- 3) set-valued profiles
    set_profiles_assigned: Dict[str, Dict[str, Tuple[str, ...]]] = {}

    def set_job_sets(code: str, dimcfg: Dict[str, Any]) -> List[set[str]]:
        cats = set(dimcfg["job_categories"])
        out = []
        for jid in job_ids:
            job = latest_by_id[jid]
            if job.get("job_type") not in cats:
                continue
            s = build_job_rows_set(job, code, dimcfg.get("job_prefix"))
            if s is not None:
                out.append(s)
        return out

    def assign_set_profiles(dim_code: str) -> Dict[str, Tuple[str, ...]]:
        dimcfg = cfg["set_dimensions"][dim_code]
        vocab = dimcfg["candidate_vocab"]
        profiles = nonempty_subsets(vocab)
        job_sets = set_job_sets(dim_code, dimcfg)
        J = len(job_sets)
        if J == 0:
            raise RuntimeError(f"No known job sets for {dim_code}")
        contribs = []
        for prof in profiles:
            c = [0, 0, 0, 0]
            for js in job_sets:
                c[set_class_index(prof, js)] += 1
            contribs.append(c)
        target_props = [float(cfg["set_targets"][name]) for name in SET_CLASSES]
        target_counts = [p * N * J for p in target_props]
        counts = solve_group_counts([contribs], [N], target_counts)[0]
        rng = stable_rng(seed, "candidate_set", dim_code)
        assigned = expand_counts(counts, profiles, rng)
        mapping = {cid: prof for cid, prof in zip(candidate_ids, assigned)}
        # expected counts
        expected = [0, 0, 0, 0]
        for prof in assigned:
            for js in job_sets:
                expected[set_class_index(prof, js)] += 1
        set_profiles_assigned[dim_code] = mapping
        set_profiles_assigned[f"__summary_{dim_code}"] = {  # type: ignore[assignment]
            "candidate_count": N,
            "known_job_count": J,
            "expected_class_counts": dict(zip(SET_CLASSES, expected)),
            "expected_class_pct": {
                name: round(expected[i] / (N * J) * 100.0, 3) for i, name in enumerate(SET_CLASSES)
            },
            "distinct_profiles": len(set(assigned)),
        }  # type: ignore[assignment]
        return mapping

    formats_map = assign_set_profiles("D14")
    methods_map = assign_set_profiles("D03")
    channels_map = assign_set_profiles("D15")

    def solve_d16_with_visual_constraint() -> Dict[str, Tuple[str, ...]]:
        dimcfg = cfg["set_dimensions"]["D16"]
        job_sets = set_job_sets("D16", dimcfg)
        J = len(job_sets)
        base = D16_BASE_MODES
        nonvis_ids = [cid for cid in candidate_ids if "visual" not in set(formats_map[cid])]
        vis_ids = [cid for cid in candidate_ids if "visual" in set(formats_map[cid])]
        # non-visual candidates: non-empty subset of base modes (no visual)
        profiles_nonvis = nonempty_subsets(base)
        # visual candidates: visual is always included, optional subset of base
        profiles_vis = []
        for k in range(0, len(base) + 1):
            for comb in itertools.combinations(base, k):
                profiles_vis.append(tuple(sorted((*comb, D16_VISUAL), key=dimcfg["candidate_vocab"].index)))
        contribs_nonvis = []
        for prof in profiles_nonvis:
            cc = [0, 0, 0, 0]
            for js in job_sets:
                cc[set_class_index(prof, js)] += 1
            contribs_nonvis.append(cc)
        contribs_vis = []
        for prof in profiles_vis:
            cc = [0, 0, 0, 0]
            for js in job_sets:
                cc[set_class_index(prof, js)] += 1
            contribs_vis.append(cc)
        target_props = [float(cfg["set_targets"][name]) for name in SET_CLASSES]
        target_counts = [p * N * J for p in target_props]
        counts_nonvis, counts_vis = solve_group_counts(
            [contribs_nonvis, contribs_vis], [len(nonvis_ids), len(vis_ids)], target_counts
        )
        rng = stable_rng(seed, "candidate_set", "D16", "visual_constrained")
        assigned_nonvis = expand_counts(counts_nonvis, profiles_nonvis, rng)
        assigned_vis = expand_counts(counts_vis, profiles_vis, rng)
        mapping: Dict[str, Tuple[str, ...]] = {}
        for cid, prof in zip(nonvis_ids, assigned_nonvis):
            mapping[cid] = prof
        for cid, prof in zip(vis_ids, assigned_vis):
            mapping[cid] = prof
        expected = [0, 0, 0, 0]
        for prof in mapping.values():
            for js in job_sets:
                expected[set_class_index(prof, js)] += 1
        set_profiles_assigned["D16"] = mapping
        set_profiles_assigned["__summary_D16"] = {
            "candidate_count": N,
            "known_job_count": J,
            "nonvisual_candidates": len(nonvis_ids),
            "visual_candidates": len(vis_ids),
            "expected_class_counts": dict(zip(SET_CLASSES, expected)),
            "expected_class_pct": {
                name: round(expected[i] / (N * J) * 100.0, 3) for i, name in enumerate(SET_CLASSES)
            },
            "distinct_profiles": len(set(mapping.values())),
        }  # type: ignore[assignment]
        return mapping

    d16_mapping = solve_d16_with_visual_constraint()

    # Realise D16 instruction modes with the existing candidate item ranges.
    for cid, prof in d16_mapping.items():
        prof_set = set(prof)
        cat = source_candidate_docs[cid]["job_category"]
        if cat in ("office", "both"):
            candidate_override_values[(cid, "OF25")] = 9 if "verbal" in prof_set else 4
            candidate_override_values[(cid, "OF26")] = 9 if "written" in prof_set else 4
            candidate_override_values[(cid, "OF33")] = 2 if "stepwise" in prof_set else 7
        else:  # mobility-only candidate: WHODAS fallback evidence
            candidate_override_values[(cid, "WH_D1_5")] = 4 if "verbal" in prof_set else 2
            candidate_override_values[(cid, "WH_D1_3")] = 4 if "written" in prof_set else 2
            candidate_override_values[(cid, "WH_D1_2")] = 4 if "stepwise" in prof_set else 2
        candidate_override_values[(cid, "WH_D1_4")] = 4 if "plain_language" in prof_set else 2

    # ---------------------------------------------- 4) candidate row build
    evidence_codes = {
        "PC01",
        "PC06",
        "PC11",
        "PC13",
        "PC14",
        "PC24",
        "OF01",
        "OF08",
        "OF25",
        "OF26",
        "OF33",
        "WH_D1_2",
        "WH_D1_3",
        "WH_D1_4",
        "WH_D1_5",
    }

    def normalise_pc_of_value(code: str, value: Any) -> Any:
        spec = cand_item_specs[code]
        lo, hi = spec["range"]
        step = spec.get("step")
        v = float(value)
        v = max(float(lo), min(float(hi), v))
        if step:
            v = float(lo) + round((v - float(lo)) / float(step)) * float(step)
            v = max(float(lo), min(float(hi), v))
        return round_number(v)

    def build_candidate_capabilities(cid: str) -> List[Dict[str, Any]]:
        source_c = source_candidate_docs[cid]
        gt_c = gt_candidates[cid]
        tv = gt_c["true_values"]
        tm = gt_c.get("true_methods", {})
        out_rows: List[Dict[str, Any]] = []
        for src_row in source_c["capabilities"]:
            code = src_row["item_code"]
            if code.startswith("WH_"):
                val = tv[code]
                score = int(round(float(val)))
                score = max(1, min(5, score))
                if (cid, code) in candidate_override_values:
                    score = int(round(float(candidate_override_values[(cid, code)])))
                out_rows.append({"item_code": code, "score": score})
            else:
                val = candidate_override_values.get((cid, code), tv[code])
                val = normalise_pc_of_value(code, val)
                method = tm.get(code) or src_row.get("method") or "self_reported"
                if method not in ("self_reported", "tested"):
                    method = "self_reported"
                out_rows.append(
                    {
                        "item_code": code,
                        "value": val,
                        "unit": cand_item_specs[code]["unit"],
                        "method": method,
                    }
                )
        # enforce existing within-person constraints on complete values
        by_code = {r["item_code"]: r for r in out_rows}
        for child, parent in constraints_le:
            if child in by_code and parent in by_code:
                rc, rp = by_code[child], by_code[parent]
                if "value" not in rc or "value" not in rp:
                    continue
                cv, pv = rc.get("value"), rp.get("value")
                if isinstance(cv, (int, float)) and isinstance(pv, (int, float)) and cv > pv:
                    spec = cand_item_specs[child]
                    lo, hi = spec["range"]
                    step = spec.get("step", 1) or 1
                    lo = float(lo)
                    newv = max(lo, min(float(cv), float(pv)))
                    newv = lo + math.floor((newv - lo) / float(step) + 1e-9) * float(step)
                    newv = max(lo, min(float(hi), newv))
                    rc["value"] = round_number(newv)
        return out_rows

    missing_candidates = list(cfg["missing_candidates"])
    missing_rows_per_candidate = int(cfg.get("missing_rows_per_candidate", 5))
    missing_row_plan: Dict[str, List[str]] = {}
    final_candidate_docs: Dict[str, Dict[str, Any]] = {}
    for cid in candidate_ids:
        out_doc = copy.deepcopy(source_candidate_docs[cid])
        rows = build_candidate_capabilities(cid)
        if cid in missing_candidates:
            eligible = [
                r["item_code"]
                for r in rows
                if r["item_code"] not in evidence_codes
            ]
            rng = stable_rng(seed, "candidate_missing", cid)
            chosen = sorted(rng.sample(eligible, k=min(missing_rows_per_candidate, len(eligible))))
            missing_row_plan[cid] = chosen
            chosen_set = set(chosen)
            new_rows = []
            for r in rows:
                code = r["item_code"]
                if code in chosen_set:
                    if code.startswith("WH_"):
                        new_rows.append({"item_code": code, "score": None})
                    else:
                        new_rows.append({"item_code": code, "value": None})
                else:
                    new_rows.append(r)
            rows = new_rows
        out_doc["capabilities"] = rows
        out_doc["input_methods"] = list(methods_map[cid])
        out_doc["usable_formats"] = list(formats_map[cid])
        out_doc["communication_channels"] = list(channels_map[cid])
        final_candidate_docs[cid] = out_doc

    # ------------------------------------------------- 5) D08 job booleans
    d08_cfg = cfg["binary_dimensions"]["D08"]
    d08_needs: Dict[str, bool | None] = {}
    for cid in candidate_ids:
        tmp_doc = {"job_category": source_candidate_docs[cid]["job_category"], "capabilities": final_candidate_docs[cid]["capabilities"], "at_needs": source_candidate_docs[cid]["at_needs"]}
        d08_needs[cid] = candidate_d08_need(tmp_doc, cfg)
    need_known = sum(1 for v in d08_needs.values() if v is True)
    no_need_known = sum(1 for v in d08_needs.values() if v is False)
    evidence_candidate_count = need_known + no_need_known
    d08_known_jobs: List[str] = []
    for jid in job_ids:
        job = latest_by_id[jid]
        if job.get("job_type") not in set(d08_cfg["job_categories"]):
            continue
        row = find_demand_row(job, "D08")
        if row is not None and row.get("value_state") == "known" and isinstance(row.get("value"), bool):
            d08_known_jobs.append(jid)
    J8 = len(d08_known_jobs)
    target_pass = float(cfg["binary_targets"]["D08"]["pass"])
    best_jt = 0
    best_err = 1e9
    for jt in range(0, J8 + 1):
        pass_pairs = no_need_known * J8 + need_known * jt
        total_pairs = evidence_candidate_count * J8
        err = abs(pass_pairs / total_pairs - target_pass)
        if err < best_err:
            best_err = err
            best_jt = jt
    rng_d08 = stable_rng(seed, "job_D08")
    chosen_jobs = set(d08_known_jobs)
    true_jobs = set(rng_d08.sample(d08_known_jobs, k=best_jt))
    for jid in d08_known_jobs:
        set_job_known_value(jid, "D08", jid in true_jobs)
    d08_job_true_count = len(true_jobs)
    d08_summary = {
        "known_jobs": J8,
        "unknown_or_absent_jobs": len(job_ids) - J8,
        "true_jobs": d08_job_true_count,
        "false_jobs": J8 - d08_job_true_count,
        "candidate_needs_step_free": need_known,
        "candidate_no_step_free_need": no_need_known,
        "candidate_unknown_need": N - evidence_candidate_count,
        "expected_pass_pairs": no_need_known * J8 + need_known * d08_job_true_count,
        "expected_total_evidence_pairs": evidence_candidate_count * J8,
        "expected_pass_pct": round((no_need_known * J8 + need_known * d08_job_true_count) / (evidence_candidate_count * J8) * 100.0, 3),
    }

    # ------------------------------------------------------- 6) write files
    if OUT_DIR.exists():
        # only ever delete our own separate regenerated directory
        if OUT_DIR.resolve() in (ROOT.resolve(), SOURCE_OUT.resolve()):
            raise RuntimeError("Refusing to delete an unsafe output directory")
        shutil.rmtree(OUT_DIR)
    OUT_CANDIDATES.mkdir(parents=True, exist_ok=True)
    OUT_JOBS.mkdir(parents=True, exist_ok=True)

    for cid in candidate_ids:
        json_write(OUT_CANDIDATES / source_candidate_files[cid].name, final_candidate_docs[cid])
    for fname, doc in job_docs.items():
        json_write(OUT_JOBS / fname, doc)

    # ------------------------------------------------------- 7) validation
    EXPECTED_CANDIDATE_COUNT = len(source_candidate_docs)
    EXPECTED_JOB_FILE_COUNT = len(job_file_paths)
    EXPECTED_JOB_ID_COUNT = len(latest_by_id)

    out_candidate_docs: Dict[str, Dict[str, Any]] = {}
    out_candidate_files: Dict[str, Path] = {}
    for p in sorted(OUT_CANDIDATES.glob("*.json")):
        doc = json_load(p)
        out_candidate_docs[doc["candidate_id"]] = doc
        out_candidate_files[doc["candidate_id"]] = p
    out_job_docs: Dict[str, Dict[str, Any]] = {}
    for p in sorted(OUT_JOBS.glob("*.json")):
        out_job_docs[p.name] = json_load(p)
    tmp_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for doc in out_job_docs.values():
        tmp_groups[doc["job_id"]].append(doc)
    out_latest_by_id = latest_jobs(tmp_groups)

    candidate_schema = json_load(CANDIDATE_SCHEMA)
    job_schema = json_load(JOB_SCHEMA)
    cand_validator = Draft7Validator(candidate_schema) if Draft7Validator else None
    job_validator = Draft7Validator(job_schema) if Draft7Validator else None

    errors: List[str] = []
    warnings: List[str] = []

    # IDs, files, schemas
    if sorted(out_candidate_docs) != candidate_ids:
        errors.append("Candidate ID set changed")
    if sorted(p.name for p in OUT_CANDIDATES.glob("*.json")) != sorted(p.name for p in SOURCE_CANDIDATES.glob("*.json")):
        errors.append("Candidate file names changed")
    if sorted(out_job_docs) != sorted(job_docs):
        errors.append("Job file name set changed")
    if set(out_latest_by_id) != set(latest_by_id):
        errors.append("Latest job ID set changed")

    schema_error_count = 0
    if cand_validator is not None:
        for cid, doc in out_candidate_docs.items():
            for err in sorted(cand_validator.iter_errors(doc), key=lambda e: list(e.path)):
                schema_error_count += 1
                errors.append(f"Candidate schema error {cid}: {err.message} at {list(err.path)}")
    else:
        warnings.append("jsonschema not installed; schema validation skipped")
    if job_validator is not None:
        for fname, doc in out_job_docs.items():
            for err in sorted(job_validator.iter_errors(doc), key=lambda e: list(e.path)):
                schema_error_count += 1
                errors.append(f"Job schema error {fname}: {err.message} at {list(err.path)}")

    # Non-functional field preservation & code/row identity
    functional_candidate_keys = {"capabilities", "input_methods", "usable_formats", "communication_channels"}
    for cid in candidate_ids:
        src = source_candidate_docs[cid]
        out = out_candidate_docs[cid]
        for k in src:
            if k in functional_candidate_keys:
                continue
            if src[k] != out.get(k):
                errors.append(f"Candidate {cid} changed non-functional field {k}")
        src_codes = [r["item_code"] for r in src["capabilities"]]
        out_codes = [r["item_code"] for r in out["capabilities"]]
        if src_codes != out_codes:
            errors.append(f"Candidate {cid} capability item code set/order changed")
        # candidate set fields must be non-empty subsets of the mapped vocab
        if not out["input_methods"] or not set(out["input_methods"]).issubset(set(cfg["set_dimensions"]["D03"]["candidate_vocab"])):
            errors.append(f"Candidate {cid} has invalid input_methods vocabulary")
        if not out["usable_formats"] or not set(out["usable_formats"]).issubset(set(cfg["set_dimensions"]["D14"]["candidate_vocab"])):
            errors.append(f"Candidate {cid} has invalid usable_formats vocabulary")
        if not out["communication_channels"] or not set(out["communication_channels"]).issubset(set(cfg["set_dimensions"]["D15"]["candidate_vocab"])):
            errors.append(f"Candidate {cid} has invalid communication_channels vocabulary")

    for fname, src in job_docs.items():
        # job_docs were mutated; reload original source for comparison
        original = json_load(job_file_paths[fname])
        out = out_job_docs[fname]
        for k in original:
            if k in ("demands", "workplace"):
                continue
            if original[k] != out.get(k):
                errors.append(f"Job {fname} changed non-demand field {k}")

        # Workplace rows are rebuilt from registry/environment_checklist.json.
        workplace_rows = out.get("workplace", [])
        workplace_codes = [row.get("item_code") for row in workplace_rows]
        if len(workplace_codes) != len(set(workplace_codes)):
            errors.append(f"Job {fname} duplicate workplace item codes")
        for row in workplace_rows:
            wcode = row.get("item_code")
            spec = workplace_items.get(wcode)
            if spec is None:
                errors.append(f"Job {fname} workplace code not in checklist: {wcode}")
                continue
            if row.get("unit") != spec.get("unit"):
                errors.append(f"Job {fname} workplace {wcode} wrong unit: {row.get('unit')}")
            if row.get("value_state") not in ("known", "unknown"):
                errors.append(f"Job {fname} workplace {wcode} invalid value_state")
            if row.get("value_state") == "unknown":
                if row.get("value") is not None:
                    errors.append(f"Job {fname} unknown workplace {wcode} has non-null value")
                continue
            val = row.get("value")
            kind = spec.get("kind")
            if kind == "num":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    errors.append(f"Job {fname} workplace {wcode} non-numeric value: {val}")
                else:
                    lo, hi = spec["range"]
                    if not (float(lo) <= float(val) <= float(hi)):
                        errors.append(f"Job {fname} workplace {wcode} out of range: {val}")
            elif kind == "bool":
                if not isinstance(val, bool):
                    errors.append(f"Job {fname} workplace {wcode} non-boolean value: {val}")
            elif kind == "env_temp":
                if not (
                    isinstance(val, dict)
                    and isinstance(val.get("lowest"), (int, float))
                    and isinstance(val.get("highest"), (int, float))
                    and val["lowest"] <= val["highest"]
                ):
                    errors.append(f"Job {fname} workplace {wcode} invalid temperature pair: {val}")
            elif kind == "text":
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Job {fname} workplace {wcode} invalid text value: {val}")
        if len(original["demands"]) != len(out["demands"]):
            errors.append(f"Job {fname} demand row count changed")
            continue
        for i, (a, b) in enumerate(zip(original["demands"], out["demands"])):
            if a.get("dimension_code") != b.get("dimension_code"):
                errors.append(f"Job {fname} demand row {i} code/order changed")
            for k in a:
                if k == "value":
                    continue
                if a.get(k) != b.get(k):
                    errors.append(f"Job {fname} demand row {i} changed field {k}")
            # Only mapped scalar / D08 known values may change
            code = a.get("dimension_code")
            if a.get("value_state") == "known" and a.get("value") != b.get("value"):
                if code not in set(cfg["scalar_dimensions"]) and code != "D08":
                    errors.append(f"Job {fname} changed value for unmapped dimension {code}")
            if b.get("value_state") == "unknown" and b.get("value") is not None:
                errors.append(f"Job {fname} unknown row has non-null value for {code}")

    # Range, unit, direction-neutral value integrity, constraints, missingness
    range_errors = 0
    for cid, doc in out_candidate_docs.items():
        for row in doc["capabilities"]:
            code = row["item_code"]
            if code.startswith("WH_"):
                if "value" in row or "unit" in row or "method" in row:
                    range_errors += 1
                    errors.append(f"{cid} WH row has unexpected value/unit/method: {code}")
                score = row.get("score")
                if score is not None and (not isinstance(score, int) or not (1 <= score <= 5)):
                    range_errors += 1
                    errors.append(f"{cid} invalid WHODAS score for {code}: {score}")
            else:
                if code not in cand_item_specs:
                    range_errors += 1
                    errors.append(f"{cid} code not in registry: {code}")
                    continue
                spec = cand_item_specs[code]
                if row.get("unit") != spec["unit"] and row.get("value") is not None:
                    range_errors += 1
                    errors.append(f"{cid} wrong unit for {code}: {row.get('unit')} != {spec['unit']}")
                method = row.get("method")
                if row.get("value") is not None and method not in ("self_reported", "tested"):
                    range_errors += 1
                    errors.append(f"{cid} invalid method for {code}: {method}")
                val = row.get("value")
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    lo, hi = spec["range"]
                    if not (float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9):
                        range_errors += 1
                        errors.append(f"{cid} value out of range for {code}: {val} not in {spec['range']}")
                    step = spec.get("step")
                    if step:
                        rem = (float(val) - float(lo)) / float(step)
                        if abs(rem - round(rem)) > 1e-6:
                            range_errors += 1
                            errors.append(f"{cid} value not aligned to step for {code}: {val} step {step}")
        # constraints
        by_code = {r["item_code"]: r for r in doc["capabilities"]}
        for child, parent in constraints_le:
            if child in by_code and parent in by_code:
                cv = by_code[child].get("value")
                pv = by_code[parent].get("value")
                if isinstance(cv, (int, float)) and isinstance(pv, (int, float)) and cv > pv:
                    errors.append(f"{cid} constraint violated {child}={cv} > {parent}={pv}")

    # Missingness
    actual_missing_candidates: List[str] = []
    missing_row_report: Dict[str, List[str]] = {}
    for cid in candidate_ids:
        doc = out_candidate_docs[cid]
        null_codes = []
        for row in doc["capabilities"]:
            if row["item_code"].startswith("WH_"):
                if row.get("score") is None:
                    null_codes.append(row["item_code"])
            else:
                if row.get("value") is None:
                    null_codes.append(row["item_code"])
        if null_codes:
            actual_missing_candidates.append(cid)
            missing_row_report[cid] = null_codes
    if sorted(actual_missing_candidates) != sorted(cfg["missing_candidates"]):
        errors.append(
            f"Missing-value candidate set mismatch: expected {sorted(cfg['missing_candidates'])}, got {sorted(actual_missing_candidates)}"
        )
    for cid in cfg["must_be_complete"]:
        if cid in actual_missing_candidates:
            errors.append(f"Required-complete candidate has null functional values: {cid}")
    for cid, codes in missing_row_report.items():
        if len(codes) != missing_rows_per_candidate:
            errors.append(f"{cid} has {len(codes)} null capability rows, expected {missing_rows_per_candidate}")

    # Scope: no additions
    allowed_codes = set()
    for cid in candidate_ids:
        for row in source_candidate_docs[cid]["capabilities"]:
            allowed_codes.add(row["item_code"])
    for cid, doc in out_candidate_docs.items():
        for row in doc["capabilities"]:
            code = row["item_code"]
            if code not in allowed_codes:
                errors.append(f"Out-of-scope/new candidate code emitted: {code}")
            if code in set(cfg.get("out_of_scope_items", [])):
                errors.append(f"Out-of-scope candidate code present: {code}")
    for fname, doc in out_job_docs.items():
        for row in doc["demands"]:
            code = row["dimension_code"]
            if code in set(cfg.get("out_of_scope_dimensions", [])):
                errors.append(f"Out-of-scope job dimension present: {code}")
        for code in ("D18",):
            if find_demand_row(doc, code) is not None:
                errors.append(f"Out-of-scope job dimension {code} present in {fname}")

    # Job mapped value range validation
    for fname, doc in out_job_docs.items():
        for row in doc["demands"]:
            code = row["dimension_code"]
            if row.get("value_state") != "known":
                continue
            val = row.get("value")
            if code in job_demand_specs:
                spec = job_demand_specs[code]
                if code in cfg["scalar_dimensions"]:
                    if not isinstance(val, (int, float)) or isinstance(val, bool):
                        errors.append(f"Job {fname} {code} known scalar value is not numeric")
                    else:
                        lo, hi = spec["range"]
                        if not (float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9):
                            errors.append(f"Job {fname} {code} value out of range: {val}")
                        step = spec.get("step", 1) or 1
                        rem = (float(val) - float(lo)) / float(step)
                        if abs(rem - round(rem)) > 1e-6:
                            errors.append(f"Job {fname} {code} value not aligned to step: {val}")
                elif code == "D08":
                    if not isinstance(val, bool):
                        errors.append(f"Job {fname} D08 known value is not boolean")

    # Ground truth unchanged
    ground_truth_hash_after = sha256_file(GROUND_TRUTH_PATH)
    if ground_truth_hash_before != ground_truth_hash_after:
        errors.append("out/ground_truth.json changed during generation (must be read-only)")

    # ---------------------------------------------------- 8) balance report
    def get_candidate_cap_value(doc: Dict[str, Any], code: str) -> Any:
        row = find_cap_row(doc, code)
        if row is None:
            return None
        return row.get("value", row.get("score"))

    def eval_dimension(dim_code: str) -> Dict[str, Any]:
        if dim_code in cfg["scalar_dimensions"]:
            dimcfg = cfg["scalar_dimensions"][dim_code]
            cats = set(dimcfg["job_categories"])
            class_counts = Counter({name: 0 for name in SCALAR_CLASSES})
            candidate_no_evidence = 0
            job_unknown_absent = 0
            not_applicable_pairs = 0
            for jid, job in out_latest_by_id.items():
                if job.get("job_type") not in cats:
                    not_applicable_pairs += len(candidate_ids)
                    continue
                row = find_demand_row(job, dim_code)
                if row is None or row.get("value_state") != "known" or not isinstance(row.get("value"), (int, float)):
                    job_unknown_absent += len(candidate_ids)
                    continue
                req = float(row["value"])
                for cid in candidate_ids:
                    c = out_candidate_docs[cid]
                    if dim_code == "D06":
                        cap = candidate_d06_capacity(c)
                    else:
                        item = dimcfg["candidate_item"]
                        cap = get_candidate_cap_value(c, item)
                    if not isinstance(cap, (int, float)) or isinstance(cap, bool):
                        candidate_no_evidence += 1
                        continue
                    idx = scalar_class_index(float(cap), req, cfg["scalar_bands"])
                    class_counts[SCALAR_CLASSES[idx]] += 1
            total = sum(class_counts.values())
            target = {name: float(cfg["scalar_targets"][name]) for name in SCALAR_CLASSES}
            obs_pct = {name: (class_counts[name] / total * 100.0) if total else 0.0 for name in SCALAR_CLASSES}
            max_dev = max(abs(obs_pct[name] - target[name] * 100.0) for name in SCALAR_CLASSES) if total else None
            pass_count = class_counts["near_pass"] + class_counts["comfortable_pass"]
            return {
                "kind": "scalar",
                "status": "assessable",
                "total_pairs": total,
                "class_counts": dict(class_counts),
                "class_pct": {k: round(v, 3) for k, v in obs_pct.items()},
                "pass_count": pass_count,
                "pass_pct": round(pass_count / total * 100.0, 3) if total else None,
                "fail_pct": round((class_counts["far_fail"] + class_counts["near_fail"]) / total * 100.0, 3) if total else None,
                "target_pct": {k: round(v * 100.0, 3) for k, v in target.items()},
                "tolerance_pp": tolerance,
                "max_abs_deviation_pp": round(max_dev, 3) if max_dev is not None else None,
                "within_tolerance": (max_dev is not None and max_dev <= tolerance + 1e-9),
                "excluded": {
                    "job_unknown_or_absent_pairs": job_unknown_absent,
                    "candidate_missing_evidence_pairs": candidate_no_evidence,
                    "job_not_applicable_pairs": not_applicable_pairs,
                },
            }
        if dim_code in cfg["binary_dimensions"]:
            cfgd = cfg["binary_dimensions"][dim_code]
            cats = set(cfgd["job_categories"])
            counts = {"pass": 0, "fail": 0}
            job_unknown_absent = 0
            candidate_no_evidence = 0
            not_applicable_pairs = 0
            for jid, job in out_latest_by_id.items():
                if job.get("job_type") not in cats:
                    not_applicable_pairs += len(candidate_ids)
                    continue
                row = find_demand_row(job, dim_code)
                if row is None or row.get("value_state") != "known" or not isinstance(row.get("value"), bool):
                    job_unknown_absent += len(candidate_ids)
                    continue
                job_true = bool(row["value"])
                for cid in candidate_ids:
                    c = out_candidate_docs[cid]
                    need = candidate_d08_need(c, cfg)
                    if need is None:
                        candidate_no_evidence += 1
                        continue
                    if job_true or not need:
                        counts["pass"] += 1
                    else:
                        counts["fail"] += 1
            total = counts["pass"] + counts["fail"]
            target = {k: float(v) for k, v in cfg["binary_targets"][dim_code].items()}
            obs_pct = {k: (counts[k] / total * 100.0) if total else 0.0 for k in ("pass", "fail")}
            max_dev = max(abs(obs_pct[k] - target[k] * 100.0) for k in ("pass", "fail")) if total else None
            return {
                "kind": "binary",
                "status": "assessable",
                "total_pairs": total,
                "class_counts": dict(counts),
                "class_pct": {k: round(v, 3) for k, v in obs_pct.items()},
                "pass_count": counts["pass"],
                "pass_pct": round(obs_pct["pass"], 3) if total else None,
                "fail_pct": round(obs_pct["fail"], 3) if total else None,
                "target_pct": {k: round(v * 100.0, 3) for k, v in target.items()},
                "tolerance_pp": tolerance,
                "max_abs_deviation_pp": round(max_dev, 3) if max_dev is not None else None,
                "within_tolerance": (max_dev is not None and max_dev <= tolerance + 1e-9),
                "excluded": {
                    "job_unknown_or_absent_pairs": job_unknown_absent,
                    "candidate_missing_evidence_pairs": candidate_no_evidence,
                    "job_not_applicable_pairs": not_applicable_pairs,
                },
            }
        if dim_code in cfg["set_dimensions"]:
            cfgd = cfg["set_dimensions"][dim_code]
            cats = set(cfgd["job_categories"])
            class_counts = Counter({name: 0 for name in SET_CLASSES})
            job_unknown_absent = 0
            candidate_no_evidence = 0
            not_applicable_pairs = 0
            for jid, job in out_latest_by_id.items():
                if job.get("job_type") not in cats:
                    not_applicable_pairs += len(candidate_ids)
                    continue
                job_set = build_job_rows_set(job, cfgd["job_dimension"], cfgd.get("job_prefix"))
                if job_set is None:
                    job_unknown_absent += len(candidate_ids)
                    continue
                for cid in candidate_ids:
                    c = out_candidate_docs[cid]
                    if cfgd.get("candidate_rule") == "instruction_modes":
                        cset = candidate_d16_modes(c)
                    else:
                        cset = set(c.get(cfgd["candidate_field"], []))
                    if cset is None or len(cset) == 0:
                        candidate_no_evidence += 1
                        continue
                    idx = set_class_index(cset, job_set)
                    class_counts[SET_CLASSES[idx]] += 1
            total = sum(class_counts.values())
            target = {name: float(cfg["set_targets"][name]) for name in SET_CLASSES}
            obs_pct = {name: (class_counts[name] / total * 100.0) if total else 0.0 for name in SET_CLASSES}
            max_dev = max(abs(obs_pct[name] - target[name] * 100.0) for name in SET_CLASSES) if total else None
            pass_count = total - class_counts["no_match"]
            return {
                "kind": "set",
                "status": "assessable",
                "total_pairs": total,
                "class_counts": dict(class_counts),
                "class_pct": {k: round(v, 3) for k, v in obs_pct.items()},
                "pass_count": pass_count,
                "pass_pct": round(pass_count / total * 100.0, 3) if total else None,
                "fail_pct": round(class_counts["no_match"] / total * 100.0, 3) if total else None,
                "target_pct": {k: round(v * 100.0, 3) for k, v in target.items()},
                "tolerance_pp": tolerance,
                "max_abs_deviation_pp": round(max_dev, 3) if max_dev is not None else None,
                "within_tolerance": (max_dev is not None and max_dev <= tolerance + 1e-9),
                "excluded": {
                    "job_unknown_or_absent_pairs": job_unknown_absent,
                    "candidate_missing_evidence_pairs": candidate_no_evidence,
                    "job_not_applicable_pairs": not_applicable_pairs,
                },
            }
        return {"kind": "unassessable", "status": "unassessable_or_out_of_scope"}

    balance_dims: Dict[str, Any] = {}
    for i in range(1, 18):
        code = f"D{i:02d}"
        report = eval_dimension(code)
        if code in cfg.get("unassessable_dimensions", []):
            # job-side reference counts only
            cats_known = 0
            cats_unknown = 0
            cats_absent = 0
            for jid in job_ids:
                row = find_demand_row(out_latest_by_id[jid], code)
                if row is None:
                    cats_absent += 1
                elif row.get("value_state") == "known":
                    cats_known += 1
                else:
                    cats_unknown += 1
            report = {
                "kind": "unassessable",
                "status": "job_only_unassessable",
                "reason": "No valid candidate-side evidence in the retained questionnaire/schema scope.",
                "job_rows": {"known": cats_known, "unknown": cats_unknown, "absent": cats_absent},
            }
        balance_dims[code] = report
    balance_dims["D18"] = {
        "kind": "out_of_scope",
        "status": "out_of_scope_absent",
        "reason": "D18 is not modeled and was not added.",
    }

    balance_targets = {
        code: rep
        for code, rep in balance_dims.items()
        if rep.get("status") == "assessable"
    }
    all_balance_ok = all(rep.get("within_tolerance") for rep in balance_targets.values())
    if not all_balance_ok:
        bad = [code for code, rep in balance_targets.items() if not rep.get("within_tolerance")]
        warnings.append(f"Balance tolerance not met for: {bad}")

    # ------------------------------------------------------- 9) reports
    validation_report = {
        "source_ground_truth": str(GROUND_TRUTH_PATH.relative_to(ROOT)).replace("\\", "/"),
        "ground_truth_sha256_before": ground_truth_hash_before,
        "ground_truth_sha256_after": ground_truth_hash_after,
        "ground_truth_unchanged": ground_truth_hash_before == ground_truth_hash_after,
        "candidate_count": len(out_candidate_docs),
        "job_file_count": len(out_job_docs),
        "unique_job_id_count": len(out_latest_by_id),
        "expected_candidate_count": EXPECTED_CANDIDATE_COUNT,
        "expected_job_file_count": EXPECTED_JOB_FILE_COUNT,
        "expected_unique_job_count": EXPECTED_JOB_ID_COUNT,
        "schema_error_count": schema_error_count,
        "range_or_scope_error_count": range_errors,
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0,
        "missing_value_candidates": sorted(actual_missing_candidates),
        "allowed_missing_candidates": sorted(cfg["missing_candidates"]),
        "required_complete_candidates": list(cfg["must_be_complete"]),
        "missing_rows": missing_row_report,
        "cand_0301_null_rows": missing_row_report.get("cand_0301", []),
    }
    balance_report = {
        "mapping_document": str(MAPPING_PATH.relative_to(ROOT)).replace("\\", "/"),
        "seed": seed,
        "target_tolerance_pp": tolerance,
        "scalar_classes": SCALAR_CLASSES,
        "set_classes": SET_CLASSES,
        "targets": {
            "scalar": cfg["scalar_targets"],
            "binary": cfg["binary_targets"],
            "set": cfg["set_targets"],
        },
        "all_assessable_dimensions_within_tolerance": all_balance_ok,
        "dimensions": balance_dims,
        "scalar_calibration": scalar_calibration_summary,
        "set_calibration": {
            key.replace("__summary_", ""): val
            for key, val in set_profiles_assigned.items()
            if key.startswith("__summary_")
        },
        "d08_job_calibration": d08_summary,
    }
    manifest = {
        "generated_from_mapping": MAPPING_PATH.name,
        "mapping_config_version": cfg.get("config_version"),
        "seed": seed,
        "ground_truth_read_only": GROUND_TRUTH_PATH.name,
        "source_outputs": "out/",
        "regenerated_outputs": "out_regenerated/",
        "candidate_files": len(out_candidate_docs),
        "job_files": len(out_job_docs),
        "unique_job_ids": len(out_latest_by_id),
        "mapped_dimensions": sorted(list(cfg["scalar_dimensions"]) + list(cfg["binary_dimensions"]) + list(cfg["set_dimensions"])),
        "unassessable_dimensions": list(cfg.get("unassessable_dimensions", [])),
        "out_of_scope_dimensions": list(cfg.get("out_of_scope_dimensions", [])),
        "out_of_scope_items": list(cfg.get("out_of_scope_items", [])),
        "missing_allowed_candidates": list(cfg["missing_candidates"]),
        "status": "valid" if not errors else "invalid",
        "reports": ["balance_report.json", "balance_report.md", "validation_report.json"],
    }
    json_write(OUT_DIR / "manifest.json", manifest)
    json_write(OUT_DIR / "validation_report.json", validation_report)
    json_write(OUT_DIR / "balance_report.json", balance_report)

    # Markdown balance report
    lines = []
    lines.append("# Regenerated Data Balance Report")
    lines.append("")
    lines.append(f"- Mapping source: `{MAPPING_PATH.relative_to(ROOT).as_posix()}`")
    lines.append(f"- Ground truth (read-only): `{GROUND_TRUTH_PATH.relative_to(ROOT).as_posix()}`")
    lines.append(f"- Seed: `{seed}`; target tolerance: `±{tolerance:g}` percentage points")
    lines.append(f"- Outputs: `{len(out_candidate_docs)}` candidate files, `{len(out_job_docs)}` job files (`{len(out_latest_by_id)}` unique job IDs)")
    lines.append(f"- Validation: **{'PASS' if not errors else 'FAIL'}** ({len(errors)} errors, {len(warnings)} warnings)")
    lines.append("")
    lines.append("## Mapped dimension outcomes")
    lines.append("")
    lines.append("| Dimension | Kind | Target | Observed classes (%) | Pass / Fail | Max deviation (pp) | Within tolerance |")
    lines.append("|---|---|---|---|---|---|---|")
    for code in sorted(balance_dims):
        rep = balance_dims[code]
        if rep.get("status") == "assessable":
            target_txt = ", ".join(f"{k}={v:g}%" for k, v in rep["target_pct"].items())
            obs_txt = ", ".join(f"{k}={rep['class_pct'][k]:g}%" for k in rep["class_pct"])
            lines.append(
                f"| {code} | {rep['kind']} | {target_txt} | {obs_txt} | pass={rep['pass_pct']:g}% / fail={rep['fail_pct']:g}% | {rep['max_abs_deviation_pp']:g} | {'YES' if rep['within_tolerance'] else 'NO'} |"
            )
        else:
            lines.append(f"| {code} | {rep.get('kind','unassessable')} | — | {rep.get('status')} | — | — | — |")
    lines.append("")
    lines.append("## Missingness and validation details")
    lines.append("")
    lines.append(f"- Candidates with null functional values: `{', '.join(sorted(actual_missing_candidates))}`")
    lines.append(f"- Null capability rows per allowed candidate: `{cfg.get('missing_rows_per_candidate')}` each")
    lines.append(f"- `cand_0301` null rows: `{len(missing_row_report.get('cand_0301', []))}`")
    lines.append(f"- Schema errors: `{schema_error_count}`")
    lines.append(f"- Ground truth unchanged (SHA-256): `{ground_truth_hash_before}` → `{ground_truth_hash_after}`")
    if errors:
        lines.append("")
        lines.append("### Errors")
        for e in errors:
            lines.append(f"- {e}")
    if warnings:
        lines.append("")
        lines.append("### Warnings")
        for w in warnings:
            lines.append(f"- {w}")
    (OUT_DIR / "balance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"validation_valid": not errors, "errors": len(errors), "warnings": warnings, "all_balance_ok": all_balance_ok, "out_dir": str(OUT_DIR)}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
