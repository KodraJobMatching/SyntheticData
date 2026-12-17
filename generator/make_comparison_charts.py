#!/usr/bin/env python3
"""Generate before/after comparison charts for the synthetic dataset.

Before: out/ (original reference output, left untouched)
After:  out_regenerated/ (regenerated output)

The same questionnaire/dimension mapping rules are applied to both datasets.
Outputs are written under out_regenerated/charts/:
  - outcome_histogram_before_after.png
  - pass_fail_unknown_pie_before_after.png
  - missingness_pie_before_after.png
  - chart_data.json
  - per_dimension_comparison.csv
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import regenerate_from_mapping as rgm  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
MAPPING_PATH = ROOT / "questionnaire_dimension_mapping.md"
BEFORE_CANDIDATES = ROOT / "out" / "candidates"
BEFORE_JOBS = ROOT / "out" / "jobs"
AFTER_CANDIDATES = ROOT / "out_regenerated" / "candidates"
AFTER_JOBS = ROOT / "out_regenerated" / "jobs"
CHARTS_DIR = ROOT / "out_regenerated" / "charts"

SCALAR_CLASSES = ["far_fail", "near_fail", "near_pass", "comfortable_pass"]
SET_CLASSES = ["full_match", "partial_high", "partial_low", "no_match"]

# Visual palette
COLOR_BEFORE = "#8fa6b8"
COLOR_AFTER = "#1f78b4"
COLOR_PASS = "#4caf50"
COLOR_FAIL = "#e57373"
COLOR_UNKNOWN = "#bdbdbd"
COLOR_COMPLETE = "#66bb6a"
COLOR_INCOMPLETE = "#ef6c00"
SCALAR_COLORS = ["#d73027", "#fc8d59", "#91cf60", "#1a9850"]
SET_COLORS = ["#1a9850", "#91cf60", "#fc8d59", "#d73027"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_candidates(candidates_dir: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(candidates_dir.glob("*.json")):
        doc = load_json(path)
        out[doc["candidate_id"]] = doc
    return out


def load_latest_jobs(jobs_dir: Path) -> Dict[str, Dict[str, Any]]:
    docs_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(jobs_dir.glob("*.json")):
        doc = load_json(path)
        docs_by_id[doc["job_id"]].append(doc)
    return rgm.latest_jobs(docs_by_id)


def candidate_coverage(candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    complete = 0
    incomplete = 0
    incomplete_ids: List[str] = []
    null_row_count = 0
    total_rows = 0
    for cid in sorted(candidates):
        doc = candidates[cid]
        nulls = 0
        for row in doc.get("capabilities", []):
            total_rows += 1
            if row.get("item_code", "").startswith("WH_"):
                if row.get("score") is None:
                    nulls += 1
            else:
                if row.get("value") is None:
                    nulls += 1
        null_row_count += nulls
        if nulls:
            incomplete += 1
            incomplete_ids.append(cid)
        else:
            complete += 1
    total = complete + incomplete
    return {
        "total_candidates": total,
        "complete_candidates": complete,
        "incomplete_candidates": incomplete,
        "complete_pct": round(complete / total * 100.0, 3) if total else 0.0,
        "incomplete_pct": round(incomplete / total * 100.0, 3) if total else 0.0,
        "null_capability_rows": null_row_count,
        "total_capability_rows": total_rows,
        "null_row_pct": round(null_row_count / total_rows * 100.0, 3) if total_rows else 0.0,
        "incomplete_candidate_ids": incomplete_ids,
    }


def evaluate_dataset(
    candidates: Dict[str, Dict[str, Any]],
    latest_jobs: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate every mapped dimension using the mapping rules.

    Applicability is fixed by candidate category and job type from the mapping
    config. A pair is:
      - excluded if candidate category or job type is outside the mapping's
        declared applicability;
      - unknown if the job row is unknown/absent or candidate evidence is null;
      - pass/fail otherwise.
    """
    results: Dict[str, Any] = {"dimensions": {}}
    cids_all = sorted(candidates)
    job_ids = sorted(latest_jobs)

    # ---------------------------------------------------------- scalar dims
    for dim_code, dimcfg in cfg["scalar_dimensions"].items():
        cand_cats = set(dimcfg["candidate_categories"])
        job_cats = set(dimcfg["job_categories"])
        applicable_cids = [cid for cid in cids_all if candidates[cid]["job_category"] in cand_cats]
        class_counts = Counter({name: 0 for name in SCALAR_CLASSES})
        unknown = 0
        candidate_unknown = 0
        job_unknown = 0
        for jid in job_ids:
            job = latest_jobs[jid]
            if job.get("job_type") not in job_cats:
                continue
            row = rgm.find_demand_row(job, dim_code)
            job_known = (
                row is not None
                and row.get("value_state") == "known"
                and isinstance(row.get("value"), (int, float))
                and not isinstance(row.get("value"), bool)
            )
            for cid in applicable_cids:
                c = candidates[cid]
                if dim_code == "D06":
                    cap = rgm.candidate_d06_capacity(c)
                else:
                    item = dimcfg["candidate_item"]
                    cap = rgm.cap_value(c, item)
                if not job_known:
                    unknown += 1
                    job_unknown += 1
                    continue
                if not isinstance(cap, (int, float)) or isinstance(cap, bool):
                    unknown += 1
                    candidate_unknown += 1
                    continue
                idx = rgm.scalar_class_index(float(cap), float(row["value"]), cfg["scalar_bands"])
                class_counts[SCALAR_CLASSES[idx]] += 1
        pass_count = class_counts["near_pass"] + class_counts["comfortable_pass"]
        fail_count = class_counts["far_fail"] + class_counts["near_fail"]
        known = pass_count + fail_count
        total_applicable = known + unknown
        results["dimensions"][dim_code] = {
            "kind": "scalar",
            "class_counts": dict(class_counts),
            "known_pairs": known,
            "pass": pass_count,
            "fail": fail_count,
            "unknown": unknown,
            "candidate_unknown": candidate_unknown,
            "job_unknown": job_unknown,
            "total_applicable_pairs": total_applicable,
            "pass_pct_of_known": round(pass_count / known * 100.0, 3) if known else 0.0,
            "fail_pct_of_known": round(fail_count / known * 100.0, 3) if known else 0.0,
            "unknown_pct_of_applicable": round(unknown / total_applicable * 100.0, 3) if total_applicable else 0.0,
        }

    # ---------------------------------------------------------- D08 binary
    for dim_code, dimcfg in cfg.get("binary_dimensions", {}).items():
        cand_cats = set(dimcfg["candidate_categories"])
        job_cats = set(dimcfg["job_categories"])
        applicable_cids = [cid for cid in cids_all if candidates[cid]["job_category"] in cand_cats]
        pass_count = 0
        fail_count = 0
        unknown = 0
        candidate_unknown = 0
        job_unknown = 0
        for jid in job_ids:
            job = latest_jobs[jid]
            if job.get("job_type") not in job_cats:
                continue
            row = rgm.find_demand_row(job, dim_code)
            job_known = (
                row is not None
                and row.get("value_state") == "known"
                and isinstance(row.get("value"), bool)
            )
            for cid in applicable_cids:
                c = candidates[cid]
                need = rgm.candidate_d08_need(c, cfg)
                if not job_known:
                    unknown += 1
                    job_unknown += 1
                    continue
                if need is None:
                    unknown += 1
                    candidate_unknown += 1
                    continue
                if bool(row["value"]) or not need:
                    pass_count += 1
                else:
                    fail_count += 1
        known = pass_count + fail_count
        total_applicable = known + unknown
        results["dimensions"][dim_code] = {
            "kind": "binary",
            "class_counts": {"pass": pass_count, "fail": fail_count},
            "known_pairs": known,
            "pass": pass_count,
            "fail": fail_count,
            "unknown": unknown,
            "candidate_unknown": candidate_unknown,
            "job_unknown": job_unknown,
            "total_applicable_pairs": total_applicable,
            "pass_pct_of_known": round(pass_count / known * 100.0, 3) if known else 0.0,
            "fail_pct_of_known": round(fail_count / known * 100.0, 3) if known else 0.0,
            "unknown_pct_of_applicable": round(unknown / total_applicable * 100.0, 3) if total_applicable else 0.0,
        }

    # ---------------------------------------------------------- set dims
    for dim_code, dimcfg in cfg["set_dimensions"].items():
        cand_cats = set(dimcfg["candidate_categories"])
        job_cats = set(dimcfg["job_categories"])
        applicable_cids = [cid for cid in cids_all if candidates[cid]["job_category"] in cand_cats]
        class_counts = Counter({name: 0 for name in SET_CLASSES})
        unknown = 0
        candidate_unknown = 0
        job_unknown = 0
        for jid in job_ids:
            job = latest_jobs[jid]
            if job.get("job_type") not in job_cats:
                continue
            job_set = rgm.build_job_rows_set(job, dimcfg["job_dimension"], dimcfg.get("job_prefix"))
            for cid in applicable_cids:
                c = candidates[cid]
                if job_set is None:
                    unknown += 1
                    job_unknown += 1
                    continue
                if dimcfg.get("candidate_rule") == "instruction_modes":
                    cset = rgm.candidate_d16_modes(c)
                else:
                    cset = set(c.get(dimcfg["candidate_field"], []))
                if cset is None or len(cset) == 0:
                    unknown += 1
                    candidate_unknown += 1
                    continue
                idx = rgm.set_class_index(cset, job_set)
                class_counts[SET_CLASSES[idx]] += 1
        pass_count = sum(class_counts[name] for name in SET_CLASSES if name != "no_match")
        fail_count = class_counts["no_match"]
        known = pass_count + fail_count
        total_applicable = known + unknown
        results["dimensions"][dim_code] = {
            "kind": "set",
            "class_counts": dict(class_counts),
            "known_pairs": known,
            "pass": pass_count,
            "fail": fail_count,
            "unknown": unknown,
            "candidate_unknown": candidate_unknown,
            "job_unknown": job_unknown,
            "total_applicable_pairs": total_applicable,
            "pass_pct_of_known": round(pass_count / known * 100.0, 3) if known else 0.0,
            "fail_pct_of_known": round(fail_count / known * 100.0, 3) if known else 0.0,
            "unknown_pct_of_applicable": round(unknown / total_applicable * 100.0, 3) if total_applicable else 0.0,
        }

    # ---------------------------------------------------------- aggregates
    scalar_agg = Counter({name: 0 for name in SCALAR_CLASSES})
    set_agg = Counter({name: 0 for name in SET_CLASSES})
    overall_pass = overall_fail = overall_unknown = 0
    overall_total = 0
    for dim_code, res in results["dimensions"].items():
        overall_pass += res["pass"]
        overall_fail += res["fail"]
        overall_unknown += res["unknown"]
        overall_total += res["total_applicable_pairs"]
        if res["kind"] == "scalar":
            scalar_agg.update(res["class_counts"])
        elif res["kind"] == "set":
            set_agg.update(res["class_counts"])
    scalar_known = sum(scalar_agg.values())
    set_known = sum(set_agg.values())
    results["aggregates"] = {
        "scalar": {
            "known_pairs": scalar_known,
            "class_counts": dict(scalar_agg),
            "class_pct_of_known": {
                name: round(scalar_agg[name] / scalar_known * 100.0, 3) if scalar_known else 0.0
                for name in SCALAR_CLASSES
            },
        },
        "set": {
            "known_pairs": set_known,
            "class_counts": dict(set_agg),
            "class_pct_of_known": {
                name: round(set_agg[name] / set_known * 100.0, 3) if set_known else 0.0
                for name in SET_CLASSES
            },
        },
        "pass_fail_unknown": {
            "pass": overall_pass,
            "fail": overall_fail,
            "unknown": overall_unknown,
            "total_applicable_pairs": overall_total,
            "pass_pct": round(overall_pass / overall_total * 100.0, 3) if overall_total else 0.0,
            "fail_pct": round(overall_fail / overall_total * 100.0, 3) if overall_total else 0.0,
            "unknown_pct": round(overall_unknown / overall_total * 100.0, 3) if overall_total else 0.0,
            "candidate_unknown": sum(r["candidate_unknown"] for r in results["dimensions"].values()),
            "job_unknown": sum(r["job_unknown"] for r in results["dimensions"].values()),
        },
    }
    return results


def annotate_bars(ax: plt.Axes, bars: Iterable[Any], fmt: str = "{:.1f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def make_outcome_histogram(before: Dict[str, Any], after: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    panels = [
        (
            axes[0],
            "Scalar dimensions (D01, D02, D04–D07)",
            SCALAR_CLASSES,
            before["aggregates"]["scalar"]["class_pct_of_known"],
            after["aggregates"]["scalar"]["class_pct_of_known"],
        ),
        (
            axes[1],
            "Set dimensions (D03, D14, D15, D16)",
            SET_CLASSES,
            before["aggregates"]["set"]["class_pct_of_known"],
            after["aggregates"]["set"]["class_pct_of_known"],
        ),
    ]
    for ax, title, labels, b_pct, a_pct in panels:
        x = np.arange(len(labels))
        width = 0.36
        before_vals = [b_pct[label] for label in labels]
        after_vals = [a_pct[label] for label in labels]
        bars_before = ax.bar(
            x - width / 2, before_vals, width, label="Before (out/)", color=COLOR_BEFORE, edgecolor="white"
        )
        bars_after = ax.bar(
            x + width / 2, after_vals, width, label="After (out_regenerated/)", color=COLOR_AFTER, edgecolor="white"
        )
        annotate_bars(ax, bars_before)
        annotate_bars(ax, bars_after)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Share of known candidate–job pairs (%)")
        ax.set_ylim(0, max(35, max(before_vals + after_vals) * 1.18 if before_vals + after_vals else 35))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Before vs After outcome distribution — known pairs only (unknown excluded)",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Applicability follows questionnaire_dimension_mapping.md; unknown includes missing candidate evidence and unknown job rows.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_pass_fail_unknown_pie(before: Dict[str, Any], after: Dict[str, Any], out_path: Path) -> None:
    labels = ["Pass", "Fail", "Unknown"]
    colors = [COLOR_PASS, COLOR_FAIL, COLOR_UNKNOWN]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4))

    for ax, title, data in [
        (axes[0], "Before (out/)", before["aggregates"]["pass_fail_unknown"]),
        (axes[1], "After (out_regenerated/)", after["aggregates"]["pass_fail_unknown"]),
    ]:
        values = [int(data["pass"]), int(data["fail"]), int(data["unknown"])]
        total = sum(values)
        pcts = [v / total * 100.0 if total else 0.0 for v in values]
        legend_labels = [
            f"{label}: {value:,} ({pct:.1f}%)" for label, value, pct in zip(labels, values, pcts)
        ]
        wedges, _texts, autotexts = ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda p: (f"{p:.1f}%" if p >= 0.3 else ""),
            pctdistance=0.68,
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        )
        for t in autotexts:
            t.set_color("white")
            t.set_fontsize(9)
            t.set_fontweight("bold")
        ax.set_title(f"{title}\nTotal applicable pairs: {total:,}", fontsize=11, fontweight="bold")
        ax.legend(
            wedges,
            legend_labels,
            title="Outcome",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=1,
            frameon=False,
            fontsize=8,
        )
        ax.set_aspect("equal")

    fig.suptitle(
        "Overall pass / fail / unknown across all mapped dimensions",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Pass/fail are known pairs; Unknown includes missing candidate evidence and job rows that are unknown/absent.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_missingness_pie(before_cov: Dict[str, Any], after_cov: Dict[str, Any], out_path: Path) -> None:
    labels = ["Complete candidate records", "Has ≥1 missing capability value"]
    colors = [COLOR_COMPLETE, COLOR_INCOMPLETE]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4))

    for ax, title, cov in [
        (axes[0], "Before (out/)", before_cov),
        (axes[1], "After (out_regenerated/)", after_cov),
    ]:
        values = [int(cov["complete_candidates"]), int(cov["incomplete_candidates"])]
        total = sum(values)
        pcts = [v / total * 100.0 if total else 0.0 for v in values]
        legend_labels = [
            f"{label}: {value:,} ({pct:.1f}%)" for label, value, pct in zip(labels, values, pcts)
        ]
        wedges, _texts, autotexts = ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda p: (f"{p:.1f}%" if p >= 3.0 else ""),
            pctdistance=0.68,
            wedgeprops={"edgecolor": "white", "linewidth": 1.2},
        )
        for t in autotexts:
            t.set_color("white")
            t.set_fontsize(9)
            t.set_fontweight("bold")
        ax.set_title(f"{title}\nCandidates: {total:,}", fontsize=11, fontweight="bold")
        ax.legend(
            wedges,
            legend_labels,
            title="Functional coverage",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=1,
            frameon=False,
            fontsize=8,
        )
        ax.set_aspect("equal")

    fig.suptitle(
        "Candidate functional coverage — record-level missingness",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "A record is incomplete if any existing capability row has value=null or score=null.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = rgm.parse_mapping_config(MAPPING_PATH)
    before_candidates = load_candidates(BEFORE_CANDIDATES)
    before_jobs = load_latest_jobs(BEFORE_JOBS)
    after_candidates = load_candidates(AFTER_CANDIDATES)
    after_jobs = load_latest_jobs(AFTER_JOBS)

    before_eval = evaluate_dataset(before_candidates, before_jobs, cfg)
    after_eval = evaluate_dataset(after_candidates, after_jobs, cfg)
    before_cov = candidate_coverage(before_candidates)
    after_cov = candidate_coverage(after_candidates)

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    histogram_path = CHARTS_DIR / "outcome_histogram_before_after.png"
    pie_path = CHARTS_DIR / "pass_fail_unknown_pie_before_after.png"
    missing_path = CHARTS_DIR / "missingness_pie_before_after.png"

    make_outcome_histogram(before_eval, after_eval, histogram_path)
    make_pass_fail_unknown_pie(before_eval, after_eval, pie_path)
    make_missingness_pie(before_cov, after_cov, missing_path)

    # Underlying audit data
    data = {
        "mapping_source": MAPPING_PATH.relative_to(ROOT).as_posix(),
        "datasets": {
            "before": {
                "candidate_directory": "out/candidates/",
                "job_directory": "out/jobs/",
                "candidate_coverage": before_cov,
                "aggregates": before_eval["aggregates"],
                "dimensions": before_eval["dimensions"],
            },
            "after": {
                "candidate_directory": "out_regenerated/candidates/",
                "job_directory": "out_regenerated/jobs/",
                "candidate_coverage": after_cov,
                "aggregates": after_eval["aggregates"],
                "dimensions": after_eval["dimensions"],
            },
        },
        "charts": {
            "outcome_histogram": histogram_path.relative_to(ROOT).as_posix(),
            "pass_fail_unknown_pie": pie_path.relative_to(ROOT).as_posix(),
            "missingness_pie": missing_path.relative_to(ROOT).as_posix(),
        },
    }
    (CHARTS_DIR / "chart_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_dims = sorted(set(before_eval["dimensions"]) | set(after_eval["dimensions"]))
    fieldnames = [
        "dataset",
        "dimension",
        "kind",
        "known_pairs",
        "pass",
        "fail",
        "unknown",
        "total_applicable_pairs",
        "candidate_unknown",
        "job_unknown",
        "pass_pct_of_known",
        "fail_pct_of_known",
        "unknown_pct_of_applicable",
        *[f"class_{c}" for c in SCALAR_CLASSES + SET_CLASSES],
    ]
    with (CHARTS_DIR / "per_dimension_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for dataset_name, evald in [("before", before_eval), ("after", after_eval)]:
            for dim_code in all_dims:
                if dim_code not in evald["dimensions"]:
                    continue
                r = evald["dimensions"][dim_code]
                row = {
                    "dataset": dataset_name,
                    "dimension": dim_code,
                    "kind": r["kind"],
                    "known_pairs": r["known_pairs"],
                    "pass": r["pass"],
                    "fail": r["fail"],
                    "unknown": r["unknown"],
                    "total_applicable_pairs": r["total_applicable_pairs"],
                    "candidate_unknown": r["candidate_unknown"],
                    "job_unknown": r["job_unknown"],
                    "pass_pct_of_known": r["pass_pct_of_known"],
                    "fail_pct_of_known": r["fail_pct_of_known"],
                    "unknown_pct_of_applicable": r["unknown_pct_of_applicable"],
                }
                for c in SCALAR_CLASSES + SET_CLASSES:
                    row[f"class_{c}"] = r.get("class_counts", {}).get(c, "")
                writer.writerow(row)

    print(
        json.dumps(
            {
                "charts_dir": str(CHARTS_DIR),
                "files": [
                    histogram_path.name,
                    pie_path.name,
                    missing_path.name,
                    "chart_data.json",
                    "per_dimension_comparison.csv",
                ],
                "before_candidate_coverage": {
                    "complete": before_cov["complete_candidates"],
                    "incomplete": before_cov["incomplete_candidates"],
                },
                "after_candidate_coverage": {
                    "complete": after_cov["complete_candidates"],
                    "incomplete": after_cov["incomplete_candidates"],
                },
                "before_overall": before_eval["aggregates"]["pass_fail_unknown"],
                "after_overall": after_eval["aggregates"]["pass_fail_unknown"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
