"""
Quantified CV generation (cv_generation.mode: rich).

Replaces the old three-sentence CV with:
    summary      one paragraph, quoting the candidate's own headline figures
    experience   one to three roles, each with team/organisation size and quantified bullets
    projects     zero to two projects with durations and measurable results
    awards       training hours, recognition, ratings

Design rules
------------
* ONE set of facts, then text. Every number is drawn once (in `facts`) and the text is
  written from it, so the summary and the experience section can never disagree.
* Numbers follow the candidate's skill LEVEL (see level_position in config.yaml) and the
  years of experience that already drive those levels in generate_candidate_skills().
* The public `skills` list is never changed. Every listed skill is shown in exactly one role.
* No physical-capacity claims and no disability wording (the loader checks the templates,
  check_cv_text() checks the output). Capabilities stay the only source for physical ability.
* Only its own random stream rng_for(seed, "cand", index, "cv") is used, so nothing else in
  the dataset moves when this file or cv_templates.yaml changes.

Text format written into cv_text (this is what generator/cv_documents.py parses):

    summary:     one paragraph
    experience:  blocks separated by a blank line:
                     <Title> | <duration>
                     <organisation, about N employees; team of M>      (optional)
                     - <quantified bullet>
                     Skills used: <skill>, <skill>
    projects:    same blocks, without the organisation line
    awards:      one "- " line per award
"""

import math
import re
from pathlib import Path

import yaml

from ability_model import rng_for


SECTION_KEYS = ("summary", "experience", "projects", "awards")

DEFAULTS = {
    "mode": "rich",
    "summary_probability": 0.90,
    "experience_probability": 0.85,
    "projects_probability": 0.55,
    "awards_probability": 0.35,
    "sparse_probability": 0.12,
    "no_text_probability": 0.04,
    "extra_roles_weights": {0: 0.35, 1: 0.45, 2: 0.20},
    "min_years_for_extra_role": 2,
    "entry_level_months": 6,
    "role_unit_months": 6,
    "main_role_share": [0.50, 0.80],
    "main_role_skill_share": 0.60,
    "bullets_per_role": [2, 4],
    "sparse_bullets": [1, 2],
    "projects_count_weights": {1: 0.70, 2: 0.30},
    "project_months": [2, 10],
    "awards_count_weights": {1: 0.60, 2: 0.40},
    "seniority_prefix": [[0, "Trainee"], [1, "Junior"], [2, ""], [8, "Senior"]],
    "level_position": {
        1: [0.00, 0.25],
        2: [0.15, 0.45],
        3: [0.35, 0.65],
        4: [0.55, 0.85],
        5: [0.75, 1.00],
    },
}

PLACEHOLDER = re.compile(r"\{(\w+)\}")

# CV text must never claim physical capacity or hint at a disability.
PHYSICAL_CLAIM = re.compile(
    r"\b\d[\d,]*\s*(?:kg|kilograms?|lbs?|pounds?)\b"
    r"|\b(?:lift(?:ed|ing)?|heavy|on (?:my|their) feet|standing for|stood for)\b",
    re.I,
)
DISABILITY_WORD = re.compile(
    r"\b(?:disab\w*|handicap\w*|wheelchair|blind\w*|impair\w*|amput\w*|tremor\w*|deaf\w*|"
    r"paraly\w*|crutch\w*|cerebral|palsy|low vision|visually)\b",
    re.I,
)


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

def cv_settings(cfg):
    """DEFAULTS overridden by config.yaml -> cv_generation (the `legacy:` sub-block is ignored)."""
    block = dict((cfg.get("cv_generation") or {}))
    block.pop("legacy", None)
    return {**DEFAULTS, **block}


# ---------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------

def norm(text):
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _placeholders(text):
    return set(PLACEHOLDER.findall(text or ""))


def _check_params(where, texts, params, specials, problems):
    needed = set()
    for text in texts:
        needed |= _placeholders(text)
    needed -= specials
    params = params or {}

    for name in sorted(needed - set(params)):
        problems.append(f"{where}: {{{name}}} is used in the text but has no params entry")
    for name in sorted(set(params) - needed):
        problems.append(f"{where}: params entry '{name}' is never used in the text")

    for name, spec in params.items():
        rng_ = spec.get("range") if isinstance(spec, dict) else None
        if not (isinstance(rng_, list) and len(rng_) == 2 and rng_[0] < rng_[1]):
            problems.append(f"{where}: params '{name}' needs range: [low, high] with low < high")
        if isinstance(spec, dict) and spec.get("better", "high") not in ("high", "low"):
            problems.append(f"{where}: params '{name}' better must be high or low")
        if isinstance(spec, dict) and spec.get("round", 1) <= 0:
            problems.append(f"{where}: params '{name}' round must be positive")


def _check_words(where, text, problems):
    if PHYSICAL_CLAIM.search(text):
        problems.append(f"{where}: contains a physical-capacity claim -> {text!r}")
    if DISABILITY_WORD.search(text):
        problems.append(f"{where}: contains disability wording -> {text!r}")


def validate_templates(tpl):
    problems = []

    families = tpl.get("families") or {}
    if not families:
        problems.append("families: missing or empty")

    seen = {}
    for fkey, fam in families.items():
        skills = [norm(s) for s in fam.get("skills") or []]
        if not skills:
            problems.append(f"families.{fkey}: no skills")
        for s in skills:
            seen.setdefault(s, []).append(fkey)

        bullets = fam.get("bullets") or []
        if not bullets:
            problems.append(f"families.{fkey}: no bullets")

        for i, bullet in enumerate(bullets):
            where = f"families.{fkey}.bullets[{i}]"
            texts = [bullet.get("text", "")] + ([bullet["short"]] if bullet.get("short") else [])
            _check_params(where, [bullet.get("text", "")], bullet.get("params"), set(), problems)
            if bullet.get("short"):
                extra = _placeholders(bullet["short"]) - set(bullet.get("params") or {})
                if extra:
                    problems.append(f"{where}: short uses {sorted(extra)} which are not in params")
            for t in texts:
                _check_words(where, t, problems)
            for s in bullet.get("only") or []:
                if norm(s) not in skills:
                    problems.append(f"{where}: only-skill '{s}' is not in the family's skills")

    for skill, fams in seen.items():
        if len(fams) > 1:
            problems.append(f"skill '{skill}' appears in more than one family: {fams}")

    fb = tpl.get("fallback", {}).get("bullets") or []
    if not fb:
        problems.append("fallback.bullets: missing")
    for i, bullet in enumerate(fb):
        _check_params(f"fallback.bullets[{i}]", [bullet.get("text", "")], bullet.get("params"), {"skill"}, problems)
        _check_words(f"fallback.bullets[{i}]", bullet.get("text", ""), problems)

    occupations = {"default_occupation": tpl.get("default_occupation") or {}}
    occupations.update(tpl.get("occupations") or {})
    for okey, occ in occupations.items():
        where = f"occupations.{okey}"
        for field in ("focus", "earlier_roles", "training"):
            for item in occ.get(field) or []:
                _check_words(f"{where}.{field}", item, problems)
        for org in occ.get("organisations") or []:
            emp = org.get("employees")
            if not (isinstance(emp, list) and len(emp) == 2 and emp[0] < emp[1]):
                problems.append(f"{where}.organisations: employees needs [low, high]")
            _check_words(f"{where}.organisations", org.get("type", ""), problems)
        team = occ.get("team")
        if team is not None and not (isinstance(team, list) and len(team) == 2 and team[0] <= team[1]):
            problems.append(f"{where}.team: needs [low, high]")
        for i, proj in enumerate(occ.get("projects") or []):
            pw = f"{where}.projects[{i}]"
            _check_params(pw, [proj.get("text", "")], proj.get("params"), set(), problems)
            _check_words(pw, proj.get("text", "") + " " + proj.get("title", ""), problems)
            if not proj.get("uses"):
                problems.append(f"{pw}: needs uses: [family keys]")
            for fkey in proj.get("uses") or []:
                if fkey not in families:
                    problems.append(f"{pw}: uses unknown family '{fkey}'")

    allowed_summary = {"title", "years", "focus", "track", "strengths"}
    for name, allow_track in (("summary_patterns", True), ("summary_patterns_no_track", False)):
        patterns = tpl.get(name) or []
        if not patterns:
            problems.append(f"{name}: missing")
        for i, text in enumerate(patterns):
            bad = _placeholders(text) - (allowed_summary if allow_track else allowed_summary - {"track"})
            if bad:
                problems.append(f"{name}[{i}]: unknown placeholder(s) {sorted(bad)}")
            _check_words(f"{name}[{i}]", text, problems)

    awards = tpl.get("awards") or []
    if not awards:
        problems.append("awards: missing")
    for i, award in enumerate(awards):
        _check_params(f"awards[{i}]", [award.get("text", "")], award.get("params"), {"topic"}, problems)
        _check_words(f"awards[{i}]", award.get("text", ""), problems)

    return problems


def load_cv_templates(root):
    path = Path(root) / "registry" / "cv_templates.yaml"
    if not path.exists():
        raise SystemExit(f"{path} not found (needed because cv_generation.mode is 'rich').")

    with open(path, encoding="utf-8") as handle:
        tpl = yaml.safe_load(handle) or {}

    problems = validate_templates(tpl)
    if problems:
        raise SystemExit(
            "registry/cv_templates.yaml has problems:\n  " + "\n  ".join(problems[:30])
        )

    # skill (normalised) -> [(family, bullet index)]
    skill_bullets = {}
    family_skills = {}
    for fkey, fam in tpl["families"].items():
        family_skills[fkey] = {norm(s) for s in fam["skills"]}
        for i, bullet in enumerate(fam["bullets"]):
            applies = bullet.get("only") or fam["skills"]
            for s in applies:
                skill_bullets.setdefault(norm(s), []).append((fkey, i))

    default = tpl.get("default_occupation") or {}
    occupations = {}
    for okey, occ in (tpl.get("occupations") or {}).items():
        occupations[okey] = {**default, **occ}

    tpl["_skill_bullets"] = skill_bullets
    tpl["_family_skills"] = family_skills
    tpl["_occupations"] = occupations
    tpl["_default"] = default
    return tpl


def coverage(tpl, templates):
    """For the log: (unique canonical skills with a bullet family, sorted list of those without)."""
    wanted = set()
    for template in templates.values():
        skills = (template.get("skills") or {})
        for name in (skills.get("essential") or []) + (skills.get("optional") or []):
            wanted.add(norm(name))
    covered = {name for name in wanted if name in tpl["_skill_bullets"]}
    return len(covered), sorted(wanted - covered)


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

def fmt(value):
    if isinstance(value, int) and abs(value) >= 1000:
        return f"{value:,}"
    return str(value)


def draw_value(rng, spec, level, bands):
    """A number inside spec['range'], positioned by skill level (and by `better`)."""
    low, high = spec["range"]
    band_lo, band_hi = bands[max(1, min(5, int(level)))]
    position = rng.uniform(band_lo, band_hi)
    if spec.get("better", "high") == "low":
        position = 1.0 - position

    step = spec.get("round", 1)
    value = low + (high - low) * position
    value = round(value / step) * step
    value = min(max(value, low), high)
    return int(value) if float(value).is_integer() else value


def draw_params(rng, params, level, bands):
    return {name: draw_value(rng, spec, level, bands) for name, spec in (params or {}).items()}


def fill(text, values, **extra):
    shown = {k: fmt(v) for k, v in values.items()}
    shown.update(extra)
    return text.format(**shown)


def join_list(items):
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def duration_text(months):
    if months < 12:
        return f"{months} months"
    years = months // 12
    half = (months % 12) >= 6
    if months % 12 == 0:
        return f"{years} year" + ("" if years == 1 else "s")
    if half and months % 12 == 6:
        return f"{years}.5 years"
    return f"{months} months"


def upper_first(text):
    return text[:1].upper() + text[1:] if text else text


def pick_weighted(rng, mapping):
    keys = list(mapping.keys())
    return rng.choices(keys, weights=[mapping[k] for k in keys], k=1)[0]


def seniority_prefix(years, table):
    prefix = ""
    for threshold, word in sorted(table, key=lambda x: x[0]):
        if years >= threshold:
            prefix = word
    return prefix


# ---------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------

def make_bullet(rng, family, index, spec, skill, bands, fallback=False):
    values = draw_params(rng, spec.get("params"), skill["level"], bands)
    extra = {"skill": skill["canonical"]} if fallback else {}
    return {
        "family": family,
        "index": index,
        "skill": skill["canonical"],
        "listed_as": skill["listed"],
        "level": skill["level"],
        "values": values,
        "text": fill(spec["text"], values, **extra),
        "short": fill(spec["short"], values) if spec.get("short") else None,
    }


def build_bullets(rng, role_skills, how_many, tpl, bands):
    order = list(role_skills)
    rng.shuffle(order)

    bullets, used = [], set()
    for skill in order:
        if len(bullets) >= how_many:
            break
        options = [o for o in tpl["_skill_bullets"].get(skill["key"], []) if o not in used]
        if not options:
            continue
        family, index = rng.choice(options)
        used.add((family, index))
        spec = tpl["families"][family]["bullets"][index]
        bullets.append(make_bullet(rng, family, index, spec, skill, bands))

    if not bullets and order:
        # Nothing in the registry covers these skills: use the generic fallback bullet.
        skill = order[0]
        index = rng.randrange(len(tpl["fallback"]["bullets"]))
        spec = tpl["fallback"]["bullets"][index]
        bullets.append(make_bullet(rng, "fallback", index, spec, skill, bands, fallback=True))

    return bullets


def organisation(rng, occ):
    org = rng.choice(occ.get("organisations") or [{"type": "private company", "employees": [20, 300]}])
    spec = {"range": org["employees"], "round": org.get("round", 1)}
    employees = draw_value(rng, spec, 3, {3: [0.0, 1.0]})
    low, high = occ.get("team", [3, 12])
    team = rng.randint(int(low), int(high))
    employees = max(employees, team)   # a team cannot be larger than the organisation
    return {"type": org["type"], "employees": employees, "team": team}


def org_line(org):
    return f"{upper_first(org['type'])}, about {fmt(org['employees'])} employees; team of {org['team']}"


def skill_entry(listed, canonical, level):
    return {"listed": listed, "canonical": canonical, "level": level, "key": norm(canonical)}


def split_skills(rng, skills, n_roles, share):
    """Highest-level skills go to the main (most recent) role, the rest to earlier roles."""
    ordered = sorted(skills, key=lambda s: (-s["level"], rng.random()))
    extras = n_roles - 1
    if extras == 0:
        return [ordered]
    main_count = max(1, math.ceil(len(ordered) * share))
    main_count = min(main_count, len(ordered) - extras)
    groups = [ordered[:main_count]] + [[] for _ in range(extras)]
    for i, skill in enumerate(ordered[main_count:]):
        groups[1 + (i % extras)].append(skill)
    return groups


def allocate_months(rng, total_months, extras, s):
    unit = int(s["role_unit_months"])
    units = max(1, total_months // unit)
    extras = min(extras, units - 1)
    if extras == 0:
        return extras, [units * unit]

    share = rng.uniform(*s["main_role_share"])
    main_units = max(1, min(units - extras, round(units * share)))
    rest = units - main_units - extras
    earlier = [1] * extras
    for _ in range(rest):
        earlier[rng.randrange(extras)] += 1
    return extras, [main_units * unit] + [u * unit for u in earlier]


def build_roles(rng, occ, titles, skills, years, total_months, sparse, tpl, s):
    bands = s["level_position"]

    extras = 0
    if not sparse and years >= s["min_years_for_extra_role"] and len(skills) >= 2:
        extras = pick_weighted(rng, s["extra_roles_weights"])
        extras = min(extras, len(skills) - 1)

    extras, months = allocate_months(rng, total_months, extras, s)
    n_roles = 1 + extras
    groups = split_skills(rng, skills, n_roles, s["main_role_skill_share"])

    main_title = rng.choice(titles) if titles else "Staff Member"
    prefix = seniority_prefix(years, s["seniority_prefix"])
    titles_out = [f"{prefix} {main_title}".strip()]

    pool = [t for t in (occ.get("earlier_roles") or []) if t != main_title]
    rng.shuffle(pool)
    for i in range(extras):
        if pool:
            titles_out.append(pool.pop())
        else:
            alt = [t for t in titles if t != main_title] or [main_title]
            titles_out.append(f"Junior {rng.choice(alt)}")

    lo, hi = s["sparse_bullets"] if sparse else s["bullets_per_role"]

    roles = []
    for i in range(n_roles):
        bullets = build_bullets(rng, groups[i], rng.randint(int(lo), int(hi)), tpl, bands)
        ordered = sorted(groups[i], key=lambda sk: -sk["level"])
        roles.append({
            "title": titles_out[i],
            "months": months[i],
            "duration": duration_text(months[i]),
            "organisation": None if sparse else organisation(rng, occ),
            "bullets": bullets,
            "skills_used": [{"listed": sk["listed"], "canonical": sk["canonical"], "level": sk["level"]}
                            for sk in ordered],
        })
    return roles


def build_projects(rng, occ, skills, total_months, tpl, s):
    eligible = []
    for project in occ.get("projects") or []:
        keys = set()
        for family in project["uses"]:
            keys |= tpl["_family_skills"][family]
        matching = [sk for sk in skills if sk["key"] in keys]
        if matching:
            eligible.append((project, matching))
    if not eligible:
        return []

    count = min(pick_weighted(rng, s["projects_count_weights"]), len(eligible))
    chosen = rng.sample(eligible, count)

    out = []
    for project, matching in chosen:
        matching = sorted(matching, key=lambda sk: -sk["level"])[:3]
        level = round(sum(sk["level"] for sk in matching) / len(matching))
        values = draw_params(rng, project.get("params"), level, s["level_position"])
        low, high = [int(x) for x in s["project_months"]]
        months = rng.randint(min(low, total_months), min(high, total_months))   # a project fits inside the total experience
        out.append({
            "title": project["title"],
            "months": months,
            "duration": f"{months} months",
            "values": values,
            "text": fill(project["text"], values),
            "skills_used": [{"listed": sk["listed"], "canonical": sk["canonical"], "level": sk["level"]}
                            for sk in matching],
        })
    return out


def build_awards(rng, occ, skills, tpl, s):
    level = round(sum(sk["level"] for sk in skills) / len(skills)) if skills else 3
    count = pick_weighted(rng, s["awards_count_weights"])
    pool = list(range(len(tpl["awards"])))
    rng.shuffle(pool)

    topics = occ.get("training") or tpl["_default"].get("training") or ["workplace procedures"]
    out = []
    for index in pool[:count]:
        spec = tpl["awards"][index]
        values = draw_params(rng, spec.get("params"), level, s["level_position"])
        topic = rng.choice(topics)
        out.append({"index": index, "values": values, "topic": topic,
                    "text": fill(spec["text"], values, topic=topic)})
    return out


def build_summary(rng, occ, roles, skills, total_months, tpl):
    main = roles[0]
    shorts = [b["short"] for b in main["bullets"] if b.get("short")][:2]
    strengths = [sk["listed"] for sk in sorted(skills, key=lambda x: -x["level"])[:2]]
    focus = rng.sample(occ["focus"], min(2, len(occ["focus"]))) if occ.get("focus") else ["daily operations"]

    patterns = tpl["summary_patterns"] if shorts else tpl["summary_patterns_no_track"]
    index = rng.randrange(len(patterns))

    years_text = duration_text(total_months)
    text = patterns[index].format(
        title=main["title"],
        years=years_text,
        focus=join_list(focus),
        track="; ".join(shorts),
        strengths=join_list(strengths),
    )
    return {
        "pattern": ("summary_patterns" if shorts else "summary_patterns_no_track", index),
        "title": main["title"],
        "years_text": years_text,
        "focus": focus,
        "track": shorts,
        "strengths": strengths,
        "text": text,
    }


# ---------------------------------------------------------------------
# Rendering facts -> cv_text strings
# ---------------------------------------------------------------------

def render_block(title, duration, extra_line, bullets, skills_used):
    lines = [f"{title} | {duration}"]
    if extra_line:
        lines.append(extra_line)
    lines += [f"- {b}" for b in bullets]
    if skills_used:
        lines.append("Skills used: " + ", ".join(s["listed"] for s in skills_used))
    return "\n".join(lines)


def render_cv_text(facts):
    text = {key: None for key in SECTION_KEYS}

    if facts.get("summary"):
        text["summary"] = facts["summary"]["text"]

    if facts.get("roles"):
        text["experience"] = "\n\n".join(
            render_block(
                r["title"], r["duration"],
                org_line(r["organisation"]) if r.get("organisation") else None,
                [b["text"] for b in r["bullets"]], r["skills_used"],
            )
            for r in facts["roles"]
        )

    if facts.get("projects"):
        text["projects"] = "\n\n".join(
            render_block(p["title"], p["duration"], None, [p["text"]], p["skills_used"])
            for p in facts["projects"]
        )

    if facts.get("awards"):
        text["awards"] = "\n".join(f"- {a['text']}" for a in facts["awards"])

    return text


# ---------------------------------------------------------------------
# Entry point used by candidates.py
# ---------------------------------------------------------------------

def generate_rich_cv(seed, index, occupation_key, titles, skills, canonicals,
                     experience_years, cfg, tpl):
    """
    Returns (cv_text, facts). `facts` goes into the private ground truth.

    skills       the candidate's public skills [{"name", "level"}] (unchanged)
    canonicals   the registry name behind each skill, same order
    """
    s = cv_settings(cfg)
    rng = rng_for(seed, "cand", index, "cv")

    empty = {key: None for key in SECTION_KEYS}
    if rng.random() < s["no_text_probability"]:
        return empty, {"mode": "rich", "empty": True}

    sparse = rng.random() < s["sparse_probability"]
    occ = tpl["_occupations"].get(occupation_key) or tpl["_default"]

    entries = [skill_entry(sk["name"], canon, sk["level"]) for sk, canon in zip(skills, canonicals)]
    years = int(experience_years)
    total_months = years * 12 if years > 0 else int(s["entry_level_months"])

    facts = {
        "mode": "rich",
        "sparse": sparse,
        "total_experience_years": years,
        "total_experience_months": total_months,
        "roles": [],
        "projects": [],
        "awards": [],
        "summary": None,
    }

    if entries and rng.random() < s["experience_probability"]:
        facts["roles"] = build_roles(rng, occ, titles, entries, years, total_months, sparse, tpl, s)

    if not sparse:
        if entries and rng.random() < s["projects_probability"]:
            facts["projects"] = build_projects(rng, occ, entries, total_months, tpl, s)
        if rng.random() < s["awards_probability"]:
            facts["awards"] = build_awards(rng, occ, entries, tpl, s)
        if facts["roles"] and rng.random() < s["summary_probability"]:
            facts["summary"] = build_summary(rng, occ, facts["roles"], entries, total_months, tpl)

    return render_cv_text(facts), facts


# ---------------------------------------------------------------------
# Checks (the results go into consistency_warnings in the ground truth)
# ---------------------------------------------------------------------

def check_cv_text(cv_text):
    warnings = []
    combined = " ".join(str(v) for v in cv_text.values() if v)
    if PHYSICAL_CLAIM.search(combined):
        warnings.append("CV text contains a physical-capacity claim.")
    if "{" in combined or "}" in combined:
        warnings.append("CV text contains an unfilled template placeholder.")
    return warnings


def check_cv_facts(facts, skills):
    """Internal consistency of the generated facts. Expected to return [] for every candidate."""
    if not facts or facts.get("empty") or not facts.get("roles"):
        return []

    warnings = []

    months = sum(r["months"] for r in facts["roles"])
    if months != facts["total_experience_months"]:
        warnings.append(
            f"CV roles add up to {months} months but total experience is "
            f"{facts['total_experience_months']} months."
        )

    listed = sorted(sk["name"] for sk in skills)
    shown = sorted(u["listed"] for r in facts["roles"] for u in r["skills_used"])
    if listed != shown:
        warnings.append("CV roles do not show every listed skill exactly once.")

    if facts.get("summary"):
        main_title = facts["roles"][0]["title"]
        if facts["summary"]["title"] != main_title:
            warnings.append("CV summary title differs from the main role title.")

    return warnings
