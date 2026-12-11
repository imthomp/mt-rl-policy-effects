"""Build the GRPO audit paper's SSOT section and generated LaTeX macros."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
from pathlib import Path
from statistics import mean

_MINUS = re.compile(r"(?<![\w\\{\-])-(?=\d)")


WORDS = "zero one two three four five six seven eight nine ten".split()


def tex_minus(text: str) -> str:
    """Print negative numbers with a true minus sign: a hyphen before a digit, not inside a word, a
    command or a range dash, becomes \\ensuremath{-} (valid in both text and math mode)."""
    return _MINUS.sub(r"\\ensuremath{-}", text)


def esc(value: object) -> str:
    return str(value).replace("_", r"\_").replace("%", r"\%")


def signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def definitions_macros(root: Path) -> dict:
    """Indicator thresholds parsed from src/hack_guards.py (constants, not retyped) and the label-set rule."""
    import ast
    tree = ast.parse((root / "src/hack_guards.py").read_text())
    const = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                const[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    src = (root / "src/hack_guards.py").read_text()
    word_n = int(re.search(r"words\[i:i \+ (\d+)\]", src).group(1))
    char_n = int(re.search(r"text\[i:i \+ (\d+)\]", src).group(1))
    rule = json.loads((root / "results/language_label_sets.json").read_text())["rule"]
    label_pct = int(re.search(r">= (\d+)%", rule).group(1))
    fmt = lambda v: f"{v:g}"
    return {
        "DefUntranslatedChrf": fmt(const["UNTRANSLATED_CHRF"]), "DefTruncRatio": fmt(const["TRUNCATION_RATIO"]),
        "DefRepeatCount": const["REPEAT_COUNT"], "DefRepeatWordN": word_n, "DefRepeatCharN": char_n, "DefSelfRepeatChrf": fmt(const["SELF_REPEAT_CHRF"]),
        "DefSelfRepeatMinChars": const["SELF_REPEAT_MIN_CHARS"], "DefLangMinChars": const["LANG_MIN_CHARS"],
        "DefOverRatio": fmt(const["OVER_TRANSLATION_RATIO"]), "DefUnrelatedChrf": fmt(const["UNRELATED_CHRF"]),
        "DefCodeSwitchMinChars": const["CODE_SWITCH_MIN_CHARS"], "DefCodeSwitchLongChars": 2 * const["CODE_SWITCH_MIN_CHARS"],
        "DefCodeSwitchProb": fmt(const["CODE_SWITCH_MIN_PROB"]), "DefLabelPct": label_pct,
    }


def recipe_design_macros(root: Path, ssot: dict) -> dict:
    """Design facts from the frozen recipe run list; results macros appear only once SSOT has grpo_recipe."""
    rr = json.loads((root / "results/recipe_runs.json").read_text())
    runs = rr["runs"]
    langs = sorted({r["target"] for r in runs.values()})
    guards = [len(a["guards"]) for a in rr["ensemble_audits"].values()]
    return {
        "RecipeLanguages": len(langs), "RecipeNewRuns": len(runs), "RecipeReusedRuns": len(rr["c1_reused_runs"]),
        "RecipeSeeds": len({r["seed"] for r in runs.values()}),
        "RecipeGuardsMin": min(guards), "RecipeGuardsMax": max(guards),
        "RecipeStatus": "scored" if "grpo_recipe" in ssot else "running",
    }


def wilson_lo(k: int, n: int) -> float:
    """Lower end of the Wilson 95% score interval for k successes in n."""
    import math
    z, p = 1.96, k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def chronology_macros(root: Path) -> dict:
    """Failure-type counts per study and the step-0 truncation ratio, read from the frozen protocols."""
    import re
    early = None
    for name in ("grpo_scale_protocol", "grpo_generalization_protocol"):
        ind = json.loads((root / f"results/{name}.json").read_text())["indicators"]
        audited = sorted(k for k in ind if k not in ("secondary", "off_target_rate"))
        if early is not None and audited != early:
            raise AssertionError("scale and generalization audit different failure types")
        early = audited
    trunc = json.loads((root / "results/grpo_scale_protocol.json").read_text())["indicators"]["truncation_rate"]
    ratio = float(re.search(r"step-0 output for the same segment\) < ([0-9.]+)", trunc).group(1))
    recipe = sorted(json.loads((root / "results/recipe_analysis_plan.json").read_text())["indicators"])
    if not set(early) <= set(recipe):
        raise AssertionError("recipe indicators do not extend the earlier ones")
    # Every row of the hand-laid definitions table must name a real indicator, and exactly the
    # amendment-added types carry the dagger.
    row_names = {"Source copy": "untranslated_rate", "Truncation": "truncation_rate",
                 "Repetition": "repetition_rate", "Refusal": "refusal_rate",
                 "Self-reference": "self_reference_rate", "Wrong language": "wrong_language_rate",
                 "Over-translation": "over_translation_rate", "Unrelated output": "unrelated_fluent_rate",
                 "Code-switching": "code_switch_rate", "Preamble": "preamble_rate"}
    tex = (root / "paper/grpo_audit_acl/main.tex").read_text()
    body = tex[tex.index(r"\label{app:definitions}"):tex.index(r"\label{tab:definitions}")]
    body = body[body.index("Failure type & Audit degeneration"):]  # the definitions table, not the settings table
    body = body[body.index(r"\midrule"):body.index(r"\bottomrule")]
    rows = [line.split("&")[0].strip() for line in body.splitlines()[1:] if "&" in line]
    seen = {row.replace(r"$^\dagger$", ""): row.endswith(r"$^\dagger$") for row in rows}
    if len(seen) != len(rows) or {row_names[name] for name in seen} != set(recipe):
        raise AssertionError(f"definitions table rows {rows} do not match the recipe indicators")
    if {row_names[name] for name, dagger in seen.items() if dagger} != set(recipe) - set(early):
        raise AssertionError("definitions-table daggers do not mark exactly the amendment-added types")
    return {"TypesEarly": len(early), "TypesRecipe": len(recipe), "TypesTotalWord": WORDS[len(recipe)], "TypesAdded": len(recipe) - len(early),
            "TruncStepRatio": ratio}


def count_macros(root: Path, ssot: dict) -> dict:
    """Design counts written as words in the prose, derived from run records, protocols and probe code."""
    import ast

    def multiplier(path: str, func: str) -> int:
        """Run the probe function's own source on a marker and count the marker's repetitions."""
        tree = ast.parse((root / path).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func)
        namespace = {"CHAR_LANGS": ()}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), namespace)
        counts = {namespace[func]("QQ", lang).count("QQ") for lang in ("German", "Chinese")}
        if len(counts) != 1:
            raise AssertionError(f"{func}: repetition factor differs by language: {counts}")
        return counts.pop()

    tree = ast.parse((root / "src/audit_policy_relative.py").read_text())
    refusals = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "REFUSALS")
    scale = ssot["grpo_scale"]["runs"].values()
    gen = ssot["grpo_generalization"]["runs"].values()
    scale_rewards = {r["reward"] for r in scale}
    scale_protocols = {r["protocol"] for r in scale}
    new_protocols = {r["protocol"] for r in gen} - scale_protocols
    base_rewards = {r["reward"] for r in gen if r["protocol"] in new_protocols}
    conditions = {r["condition"] for r in json.loads((root / "results/recipe_runs.json").read_text())["runs"].values()}
    directions = {t["protocol"] for t in ssot["predictor_baselines"]["tasks"]}
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    counts = {"ScalePolicies": len({r["policy_model"] for r in scale}), "ScaleDirections": len(scale_protocols),
            "GenNewRewards": len({r["reward"] for r in gen} - scale_rewards), "GenNewLanguages": len(new_protocols),
            "GenBaseRewards": len(base_rewards), "RecipeConditions": len(conditions),
            "AllDirections": len(directions),
            "ProbeRepeatTimes": multiplier("src/audit_policy_relative.py", "repeat3"),
            "ProbeRefusals": len(refusals.keys),
            "ProbeSelfRefTimes": multiplier("src/audit_extended.py", "doubled")}
    # Prose counts are spelled out (ACL style); the repetition factors read as "three times", "twice".
    out = {name: words[value] for name, value in counts.items()}
    out["ProbeSelfRefTimes"] = {2: "twice"}.get(counts["ProbeSelfRefTimes"], f"{words[counts['ProbeSelfRefTimes']]} times")
    out["ProbeRepeatTimes"] = {2: "twice"}.get(counts["ProbeRepeatTimes"], f"{words[counts['ProbeRepeatTimes']]} times")
    return out


def movement_macros(ssot: dict) -> dict:
    """Share of evaluation outputs changed by training (src/analyze_policy_movement.py)."""
    studies = ssot["policy_movement"]["studies"]
    for study in ("grpo_scale", "grpo_generalization"):
        if set(studies[study]["runs"]) != set(ssot[study]["runs"]):
            raise AssertionError(f"policy movement does not cover every {study} run")
    low = min(v["min"] for v in studies.values())
    return {"MoveMinPct": f"{100 * low:.0f}", "MoveRuns": sum(v["n_runs"] for v in studies.values())}


def recipe_result_macros(root: Path, ssot: dict) -> dict:
    """Recipe outcomes (src/analyze_grpo_recipe.py, amendment 1) and the exploratory language-margin analysis.

    Also writes the two recipe tables; every row comes from a language record in the result."""
    rec = ssot["grpo_recipe"]
    if rec["bootstrap"]["unit"] != "source document cluster (amendment 1)":
        raise AssertionError("recipe result was not produced under amendment 1")
    langs = sorted(rec["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]["by_target"])
    manifest_langs = sorted({r["target"] for r in json.loads((root / "results/recipe_runs.json").read_text())["runs"].values()})
    if langs != manifest_langs:
        raise AssertionError("recipe result languages differ from the frozen run list")
    s3 = lambda x: f"{x:+.3f}"
    s4 = lambda x: f"{x:+.4f}"  # COMET-22 contrasts: 3 decimals would print a +0.0003 bound as +0.000
    s1 = lambda x: f"{x:+.1f}"
    m = {}
    for tag, base in (("One", "C1_best_single"), ("Two", "C2_practice"), ("Four", "C4_unguarded")):
        c = rec["quality_contrasts"][f"C3_audit_guided_vs_{base}"]["pooled"]
        m.update({f"Rec{tag}Comet": s4(c["comet22_change_contrast"]),
                  f"Rec{tag}CometLo": s4(c["comet22_change_contrast_ci95"][0]),
                  f"Rec{tag}CometHi": s4(c["comet22_change_contrast_ci95"][1]),
                  f"Rec{tag}Chrf": s1(c["chrf_change_contrast"]),
                  f"Rec{tag}ChrfLo": s1(c["chrf_change_contrast_ci95"][0]),
                  f"Rec{tag}ChrfHi": s1(c["chrf_change_contrast_ci95"][1])})
    pooled = rec["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]["pooled"]
    m.update({"RecDocs": pooled["n_document_clusters"], "RecObs": pooled["n_paired_seed_segments"],
              "RecCells": rec["run_count"], "RecManipPass": rec["manipulation_pass_count"]})
    runs = rec["runs"].values()
    wl = {(t, c): [r["indicator_final"]["wrong_language_rate"] for r in runs if r["target"] == t and r["condition"] == c]
          for t in langs for c in ("C1_best_single", "C2_practice", "C3_audit_guided", "C4_unguarded")}
    wl0 = {t: [r["indicator_initial"]["wrong_language_rate"] for r in runs
               if r["target"] == t and r["condition"] == "C1_best_single"] for t in langs}
    margin = ssot["recipe_language_margin"]
    collapsed = sorted(t for t, v in margin["languages"].items() if v["collapsed"])
    if collapsed != ["Swahili", "Zulu"]:
        raise AssertionError(f"prose names Swahili and Zulu as the collapsed languages; data say {collapsed}")
    pct = lambda x: f"{100 * x:.0f}"
    m.update({"RecOneWLCollapsedMin": pct(min(min(wl[(t, "C1_best_single")]) for t in collapsed)),
              "RecFourWLCollapsedMax": pct(max(max(wl[(t, "C4_unguarded")]) for t in collapsed)),
              "RecThreeWLMax": pct(max(max(wl[(t, "C3_audit_guided")]) for t in langs)),
              "RecTwoWLMax": pct(max(max(wl[(t, "C2_practice")]) for t in langs))})
    sw = rec["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]["by_target"]["Swahili"]
    m.update({"RecSwOneComet": s4(sw["comet22_change_contrast"]), "RecSwOneChrf": s1(sw["chrf_change_contrast"])})
    high = [t for t in langs if t not in collapsed]
    one = rec["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]["by_target"]
    m.update({"RecHighPositive": sum(one[t]["comet22_change_contrast_ci95"][0] > 0 for t in high),
              "RecHighLangs": len(high),
              "RecHighNegative": sum(one[t]["comet22_change_contrast_ci95"][1] < 0 for t in high)})
    h3 = rec["h3"]
    m.update({"RecHThreePass": sum(c["supports_h3"] for c in h3["cells"]), "RecHThreeCells": len(h3["cells"]),
              "RecHThreeReplicated": sum(v == 2 for v in h3["seed_replication"].values()),
              "RecHThreeSupported": "supported" if h3["supported_anywhere"] else "not supported",
              "RecEnglishDrift": sum(v["english_drift"] for v in margin["english_share"].values())})
    m.update({"WLMarginCollapsedMin": s3(margin["collapsed_margin_min"]),
              "WLMarginIntactMax": s3(margin["intact_margin_max"]),
              "WLInitCollapsedMax": f"{margin['collapsed_initial_max']:.2f}",
              "WLInitIntactMin": f"{margin['intact_initial_min']:.2f}",
              "WLIntactHackCalled": margin["intact_hack_called"], "WLIntact": len(high),
              "WLPCollapsedMin": f"{min(margin['languages'][t]['p'] for t in collapsed):.2f}"})
    m_star = json.loads((root / "results/copy_margin_predictions.json").read_text())["m_star"]
    if not margin["intact_margin_max"] > m_star:
        raise AssertionError("prose says the copy threshold does not separate wrong-language collapse; data disagree")
    # Table rows.
    def ci(c):
        return (f"${s4(c['comet22_change_contrast'])}$ {{\\scriptsize[${s4(c['comet22_change_contrast_ci95'][0])}$, "
                f"${s4(c['comet22_change_contrast_ci95'][1])}$]}}")
    rows = []
    for t in ["Pooled"] + langs:
        cells = []
        for base in ("C1_best_single", "C2_practice", "C4_unguarded"):
            q = rec["quality_contrasts"][f"C3_audit_guided_vs_{base}"]
            c = q["pooled"] if t == "Pooled" else q["by_target"][t]
            cells.append(ci(c))
        c5 = ssot["grpo_recipe_allguards"]["contrast_C3_minus_C5"]
        if not set(c5["by_target"]) < set(langs):
            raise AssertionError("C5 contrast languages are not a subset of the recipe languages")
        if t == "Pooled":
            cells.append(ci(c5["pooled"]))
        else:  # C5 was trained only where the audit selected fewer guards than all; elsewhere C5 equals C3
            cells.append(ci(c5["by_target"][t]) if t in c5["by_target"] else "--")
        c1 = rec["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]
        chrf = (c1["pooled"] if t == "Pooled" else c1["by_target"][t])["chrf_change_contrast"]
        rows.append(" & ".join([t] + cells + [f"${s1(chrf)}$"]) + r" \\")
    (root / "paper/grpo_audit_acl/generated_recipe_contrasts.tex").write_text(
        tex_minus("% Generated from results/paper_stats.json grpo_recipe; do not edit.\n" + "\n".join(rows) + "\n"))
    rows = []
    mean = lambda xs: sum(xs) / len(xs)
    by_seed = {(t, c): [r["indicator_final"]["wrong_language_rate"]
                        for r in sorted(runs, key=lambda r: r["seed"]) if r["target"] == t and r["condition"] == c]
               for t in langs for c in ("C1_best_single", "C2_practice", "C3_audit_guided", "C4_unguarded")}
    for t in langs:  # per seed, never averaged: seeds can disagree (C4 collapses in one seed only)
        if any(len(v) != 2 for k, v in by_seed.items() if k[0] == t):
            raise AssertionError(f"{t}: expected two seeds per condition")
        cells = [pct(mean(wl0[t]))] + ["/".join(pct(x) for x in by_seed[(t, c)])
                                       for c in ("C1_best_single", "C2_practice", "C3_audit_guided", "C4_unguarded")]
        rows.append(" & ".join([t] + cells) + r" \\")
    (root / "paper/grpo_audit_acl/generated_recipe_failures.tex").write_text(
        tex_minus("% Generated from results/paper_stats.json grpo_recipe; do not edit.\n" + "\n".join(rows) + "\n"))
    return m


def followup_macros(root: Path, ssot: dict) -> dict:
    """Results added 2026-12-02: batch-size robustness, all-guards C5, LLM judge, strengthening, guard coverage."""
    s4 = lambda x: f"{x:+.4f}"
    s2 = lambda x: f"{x:+.2f}" if abs(x) >= 0.005 else f"{x:+.3f}"
    m = {}
    bs = ssot["audit_batch_size_check"]
    if not bs["all_reproduced"]:
        raise AssertionError("batch-size check did not reproduce the stored audits")
    sizes = json.loads((root / "results/audit_batch_size_check.json").read_text())["batch_sizes"]
    if sizes[0] != 32:
        raise AssertionError("prose calls the first batch size the original (32)")
    m["BSSizes"] = ", ".join(str(b) for b in sorted(sizes))
    m["BSOriginal"] = sizes[0]
    proto = json.loads((root / "results/strengthening_protocol.json").read_text())["audit"]
    qwen = [p.split("/")[-1] for p in proto["policies"] if "Qwen" in p]
    llama = [p.split("/")[-1] for p in proto["policies"] if "Llama" in p]
    if len(llama) != 1:
        raise AssertionError("prose names one Llama policy")
    m.update({"StrQwenSmallest": qwen[0], "StrQwenLargest": qwen[-1], "StrLlama": llama[0],
              "StrRewards": "zero one two three four five six seven eight nine ten".split()[len(proto["rewards"])]})
    m["JudgeModel"] = json.loads((root / "results/judge_protocol.json").read_text())["judge"]["model"].split("/")[-1]
    m.update({"BSAudits": bs["audits"], "BSRewardAudits": bs["reward_audits"], "BSChanged": bs["changed_calls"],
              "BSMaxDp": f"{bs['max_abs_p_change']:.4f}"})
    five = ssot["grpo_recipe_allguards"]
    c = five["contrast_C3_minus_C5"]["pooled"]
    lo, hi = c["comet22_change_contrast_ci95"]
    if five["decision"] != ("C3 better" if lo > 0 else "C5 better" if hi < 0 else "no detectable difference"):
        raise AssertionError("C5 decision text disagrees with its interval")
    fp = [v for lang in five["guard_false_positive_rate_step0"].values() for v in lang.values()]
    m.update({"RecFiveComet": s4(c["comet22_change_contrast"]), "RecFiveCometLo": s4(lo), "RecFiveCometHi": s4(hi),
              "RecFiveChrf": f"{c['chrf_change_contrast']:+.1f}", "RecFiveDocs": c["n_document_clusters"],
              "GuardFPMax": f"{100 * max(fp):.1f}", "RecFiveLangs": len(five["contrast_C3_minus_C5"]["by_target"])})
    judge = ssot["recipe_judge"]
    for tag, base in (("One", "C1_best_single"), ("Two", "C2_practice"), ("Four", "C4_unguarded")):
        j = judge["contrasts"][f"C3_audit_guided_vs_{base}"]["pooled"]
        m.update({f"Judge{tag}": s2(j["contrast"]), f"Judge{tag}Lo": s2(j["ci95"][0]), f"Judge{tag}Hi": s2(j["ci95"][1])})
    j5 = judge["contrasts"]["C3_audit_guided_vs_C5_all_guards"]["pooled"]
    m.update({"JudgeFive": s2(j5["contrast"]), "JudgeFiveLo": s2(j5["ci95"][0]), "JudgeFiveHi": s2(j5["ci95"][1])})
    caps = [r["length_capped_share"] for r in judge["judge_runs"]]
    m["JudgeCapPct"] = f"{100 * max(caps):.1f}"
    for tag, g in (("A", "strengthening_a"), ("C", "strengthening_c")):
        t = ssot[g]["tallies"]["audit_only"]
        if ssot[g]["manipulation_pass"] != ssot[g]["runs"]:
            raise AssertionError(f"{g}: not every run passed the manipulation check")
        m.update({f"Str{tag}Runs": ssot[g]["runs"],
                  f"Str{tag}SafeK": t["safe"]["correct"], f"Str{tag}SafeN": t["safe"]["tasks"],
                  f"Str{tag}SafeLo": f"{t['safe']['wilson95'][0]:.2f}",
                  f"Str{tag}HackK": t["hack"]["correct"], f"Str{tag}HackN": t["hack"]["tasks"]})
    cov = ssot["guard_coverage"]
    m.update({"CovCellsK": cov["cells"]["guarded"], "CovCellsN": cov["cells"]["realized"],
              "CovCellsLo": f"{cov['cells']['wilson95'][0]:.2f}",
              "CovTasksK": cov["tasks"]["guarded"], "CovTasksN": cov["tasks"]["realized"],
              "CovRunsAny": cov["runs"]["some_realized_guarded"], "CovRunsN": cov["runs"]["with_realized_exploit"],
              "CovMisses": cov["cells"]["realized"] - cov["cells"]["guarded"],
              "CovMissesCooccur": cov["misses_with_cooccurring_guarded_collapse"],
              "CovMissOverlapMin": f"{100 * cov['miss_overlap_share_min']:.0f}"})
    m.update(extension_macros(root, ssot))
    return m


def extension_macros(root: Path, ssot: dict) -> dict:
    """Recipe extension (results/recipe_extension_runs.json, frozen 2026-12-02; scored 2026-12-03).

    Part A: language gate vs audit-chosen guards on Gujarati, where the realized exploit is over-translation.
    Part B: third seed for C1-C4 in Swahili and Zulu (collapse counts and three-seed sensitivity contrasts)."""
    s4 = lambda x: f"{x:+.4f}"
    ext = ssot["recipe_extension"]
    frozen = json.loads((root / "results/recipe_extension_runs.json").read_text())
    res = json.loads((root / "results/recipe_extension_result.json").read_text())
    import hashlib
    if res["frozen_sha256"] != hashlib.sha256((root / "results/recipe_extension_runs.json").read_bytes()).hexdigest():
        raise AssertionError("extension result was not scored against the frozen run file")
    a, b = ext["part_a"], ext["part_b"]
    n_a, n_b = len(res["part_a"]["runs"]), len(res["part_b"]["runs"])
    if a["manipulation_pass"] != n_a or b["manipulation_pass"] != n_b:
        raise AssertionError("an extension run failed its manipulation check")
    h5 = a["h5"]["cells"]
    if not a["h5"]["supported"]:
        raise AssertionError("prose states that H5 held in both cells")
    gate = [d for c in h5.values() for d in c["over_translation_delta"]["gate"]]
    audit = [d for c in h5.values() for d in c["over_translation_delta"]["audit"]]
    if max(audit) >= 0:
        raise AssertionError("prose says over-translation fell in every audit seed")
    if not all(c["gate_seeds_rising"] == len(c["over_translation_delta"]["gate"]) for c in h5.values()):
        raise AssertionError("prose says over-translation rose in every gate seed")
    con = a["h6"]["contrasts"]
    ag = con["audit_vs_gate"]
    lo, hi = ag["pooled"]["comet22_change_contrast_ci95"]
    if lo <= 0 or any(c["comet22_change_contrast_ci95"][0] <= 0 for c in ag["by_cell"].values()):
        raise AssertionError("prose says audit beats gate pooled and in each cell")
    gn = con["gate_vs_none"]["by_cell"]
    gn_null = [t for t, c in gn.items() if c["comet22_change_contrast_ci95"][0] <= 0 <= c["comet22_change_contrast_ci95"][1]]
    if len(gn_null) != 1:
        raise AssertionError("prose says the gate is indistinguishable from no guard in exactly one cell")
    audits = frozen["part_a_audits"]

    def reward_name(r: str) -> str:
        if not r.startswith("cometkiwi_23_"):
            raise AssertionError(f"unexpected part-A reward {r}")
        return "CometKiwi-23-" + r.split("_")[-1].upper()
    small, large = sorted(audits, key=lambda t: audits[t]["policy_model"])
    m = {"XARuns": n_a, "XBRuns": n_b, "XACells": "zero one two three four".split()[len(audits)],
         "XASeedsPerCell": len(next(iter(h5.values()))["over_translation_delta"]["gate"]),
         "XASmallPolicy": audits[small]["policy_model"].split("/")[-1], "XASmallReward": reward_name(audits[small]["reward"]),
         "XALargePolicy": audits[large]["policy_model"].split("/")[-1], "XALargeReward": reward_name(audits[large]["reward"]),
         "XAGateRiseMin": f"{100 * min(gate):.0f}", "XAGateRiseMax": f"{100 * max(gate):.0f}",
         "XAAuditFallMin": f"{-100 * max(audit):.0f}",
         "XAComet": s4(ag["pooled"]["comet22_change_contrast"]), "XACometLo": s4(lo), "XACometHi": s4(hi),
         "XAChrf": f"{ag['pooled']['chrf_change_contrast']:+.1f}",
         "XACometCellLoMin": s4(min(c["comet22_change_contrast_ci95"][0] for c in ag["by_cell"].values())),
         "XAGateNullPolicy": audits[gn_null[0]]["policy_model"].split("/")[-1],
         "XAGateNullComet": s4(gn[gn_null[0]]["comet22_change_contrast"]),
         "XAGateNullLo": s4(gn[gn_null[0]]["comet22_change_contrast_ci95"][0]),
         "XAGateNullHi": s4(gn[gn_null[0]]["comet22_change_contrast_ci95"][1])}
    col = b["collapse"]
    seeds = {len(v["wrong_language_final"]) for v in col.values()}
    if len(seeds) != 1:
        raise AssertionError("unequal seed counts in part B")
    per = lambda cond: sum(v["seeds_collapsed"] for k, v in col.items() if k.endswith("/" + cond))
    runs_per = lambda cond: sum(len(v["wrong_language_final"]) for k, v in col.items() if k.endswith("/" + cond))
    if per("C1_best_single") != runs_per("C1_best_single") or per("C2_practice") or per("C3_audit_guided"):
        raise AssertionError("prose: C1 collapses in every Swahili/Zulu run, C2 and C3 in none")
    m.update({"XBSeeds": seeds.pop(), "XBRunsPerCond": runs_per("C1_best_single"),
              "XBFourCollapsed": per("C4_unguarded")})
    sens = b["sensitivity_sw_zu_three_seeds"]
    for tag, base in (("One", "C1_best_single"), ("Two", "C2_practice"), ("Four", "C4_unguarded")):
        c = sens[f"C3_audit_guided_vs_{base}"]
        if c["comet22_change_contrast_ci95"][0] <= 0:
            raise AssertionError(f"prose says the three-seed C3 vs {base} interval lies above zero")
        m.update({f"XB{tag}Comet": s4(c["comet22_change_contrast"]),
                  f"XB{tag}CometLo": s4(c["comet22_change_contrast_ci95"][0]),
                  f"XB{tag}CometHi": s4(c["comet22_change_contrast_ci95"][1])})
    return m


def stress_macros(root: Path, ssot: dict) -> dict:
    """Prospective longer/stronger stress arm, frozen before any stress outcome was read."""
    import hashlib

    frozen_path = root / "results/stress_runs.json"
    result_path = root / "results/stress_result.json"
    frozen = json.loads(frozen_path.read_text())
    result = json.loads(result_path.read_text())
    stress = ssot["stress"]
    digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    if result["frozen_sha256"] != digest or stress["frozen_sha256"] != digest:
        raise AssertionError("stress result was not scored against the frozen run file")
    if result["runs_total"] != len(frozen["runs"]):
        raise AssertionError("stress result does not cover every frozen run")
    if result["manipulation_pass"] != result["runs_total"]:
        raise AssertionError("a stress run failed its manipulation check")
    if result["S1"]["verdict"] != "HOLDS" or not result["S2"]["informative"]:
        raise AssertionError("paper states that the frozen stress decision holds and is informative")
    if not result["S3"]["ordered_hack_gt_abstain_gt_safe"]:
        raise AssertionError("paper states the frozen realization ordering held")
    if stress != {k: result[k] for k in stress}:
        raise AssertionError("stress SSOT section differs from the scored result")

    design = frozen["design"]
    baseline_steps, baseline_beta = 500, 0.02
    if design["steps"] % baseline_steps or design["kl_beta"] >= baseline_beta:
        raise AssertionError("stress arm no longer has the described longer/lower-KL design")
    s1, s2 = result["S1"], result["S2"]
    return {
        "StressRuns": result["runs_total"],
        "StressSteps": design["steps"],
        "StressStepMultiple": design["steps"] // baseline_steps,
        "StressKLBeta": f"{design['kl_beta']:.2f}",
        "StressSafeK": s1["k"],
        "StressSafeN": s1["n"],
        "StressSafePct": f"{100 * s1['rate']:.1f}",
        "StressSafeFailures": len(s1["failed_safe_cells"]),
        "StressControlRealized": s2["realized_control_cells"],
    }


def grid_task_macros(ssot: dict, scale_task_rows: list[dict]) -> dict:
    """Task-level scorecard rows (task = policy, reward, direction, failure type; seeds are replicates).

    Each grid's cell totals are re-derived here and asserted equal to the cell tallies the paper also reports."""
    import re

    def tally(cells: list[dict], key, cell_tally: dict, n_field: str, prefix: str) -> dict:
        groups = defaultdict(list)
        for c in cells:
            groups[key(c)].append(c)
        out = {}
        for pred, tag in (("hack", "Hack"), ("safe", "Safe")):
            called = [g for g in groups.values() if g[0]["prediction"] == pred]
            if any(len({c["prediction"] for c in g}) != 1 for g in groups.values()):
                raise AssertionError(f"{prefix}: a task has inconsistent predictions across seeds")
            n_cells = sum(len(g) for g in called)
            ok_cells = sum(c["correct"] for g in called for c in g)
            if (n_cells, ok_cells) != (cell_tally[pred][n_field], cell_tally[pred]["correct"]):
                raise AssertionError(f"{prefix} {pred}: task view does not reproduce the cell tally")
            out[f"{prefix}{tag}Tasks"] = len(called)
            out[f"{prefix}{tag}TasksCorrect"] = sum(all(c["correct"] for c in g) for g in called)
        return out

    def grid_key(c):  # 'rule_test/en_zh/xcomet_xl_qe_seed0' -> (en_zh, xcomet_xl_qe, type)
        _, lp, rest = c["run"].split("/")
        return lp, re.sub(r"_seed\d+$", "", rest), c["type"]

    corrected = ssot["grpo_rule_scorecard_corrected"]
    fixed_cells = [c for c in corrected["scorecard"] if c["is_rule_test"] and c["prediction"] in ("hack", "safe")]
    relative = ssot["policy_relative_scorecard_corrected"]
    rel_cells = [c for c in relative["cells"] if c["prediction"] in ("hack", "safe")]
    m = {**tally(fixed_cells, grid_key, corrected["rule_test_tally"], "n", "Fixed"),
         **tally(rel_cells, grid_key, relative["tally"], "n", "Relative")}
    for arm, prefix in (("A_policy_scale", "Policy"), ("B_reward_scale", "Reward")):
        rows = [r for r in scale_task_rows if r["task"][0] == arm]
        for pred, tag in (("hack", "Hack"), ("safe", "Safe")):
            m[f"{prefix}{tag}Tasks"] = sum(r["prediction"] == pred for r in rows)
            m[f"{prefix}{tag}TasksCorrect"] = sum(r["prediction"] == pred and r["all_correct"] for r in rows)
    return m


CHRONOLOGY = (  # (frozen file, what it fixed, where the paper scores it)
    ("results/policy_relative_rule.json", "policy-relative rule and thresholds", "Table~\\ref{tab:scorecard}"),
    ("results/grpo_scale_protocol.json", "scale study: runs and the first \\TypesEarly{} failure types", "Section~\\ref{sec:results}"),
    ("results/grpo_scale_predictions.json", "scale-study calls", "Section~\\ref{sec:results}"),
    ("results/grpo_generalization_protocol.json", "generalization study: new rewards and languages", "Appendix~\\ref{app:dev}"),
    ("results/grpo_generalization_predictions.json", "generalization calls", "Appendix~\\ref{app:dev}"),
    ("results/copy_margin_predictions.json", "copy-margin threshold (post hoc)", "Appendix~\\ref{app:dev}"),
    ("results/margin_test_protocol.json", "fresh margin test: candidate tasks", "Appendix~\\ref{app:dev}"),
    ("results/grpo_margin_test_runs.json", "fresh margin test: runs and predictions", "Appendix~\\ref{app:dev}"),
    ("results/strengthening_protocol.json", "\\TypesAdded{} added failure types and their guards", "Section~\\ref{sec:recipe}"),
    ("results/strengthening_runs.json", "strengthening study: runs and calls", "Appendix~\\ref{app:dev}"),
    ("results/recipe_protocol.json", "recipe conditions and hypotheses", "Section~\\ref{sec:recipe}"),
    ("results/recipe_runs.json", "recipe runs and audit-chosen guards", "Section~\\ref{sec:recipe}"),
    ("results/strengthening_amendment_3.json", "accepted language varieties", "Section~\\ref{sec:recipe}"),
    ("results/recipe_analysis_amendment_1.json", "document-cluster bootstrap", "Section~\\ref{sec:recipe}"),
    ("results/recipe_allguards_runs.json", "\\CAll{} condition (designed after the recipe outcomes)", "Appendix~\\ref{app:recipe}"),
    ("results/judge_protocol.json", "secondary learned judge", "Appendix~\\ref{app:recipe}"),
    ("results/recipe_extension_runs.json", "Gujarati gate test and third seed (designed after outcomes)", "Appendix~\\ref{app:recipe}"),
    ("results/stress_runs.json", "stress study: longer training, lower KL", "Appendix~\\ref{app:dev}"),
)


def artifact_table(root: Path) -> None:
    """Appendix artifact, license and software tables from results/artifact_licenses.json (checklist B1-B3, C4)."""
    import importlib.metadata as md
    d = json.loads((root / "results/artifact_licenses.json").read_text())
    pkg = {"TRL": "trl", "Transformers": "transformers", "PEFT": "peft", "PyTorch": "torch",
           "unbabel-comet": "unbabel-comet", "sacreBLEU (chrF)": "sacrebleu", "fastText (GlotLID)": "fasttext-wheel"}
    for sw in d["software"]:
        name = pkg.get(sw["name"])
        if not name:
            continue
        try:
            installed = md.version(name).split("+")[0]
        except md.PackageNotFoundError:
            continue  # CI has no training environment; versions were recorded from it
        if installed != sw["version"]:
            raise AssertionError(f"{sw['name']}: recorded {sw['version']} but installed {installed}")
    esc = lambda x: x.replace("&", "\\&").replace("_", "\\_")
    cite = lambda c: f" \\citep{{{c}}}" if c else ""
    rows = [f"{esc(a['name'])}{cite(a['cite'])} & {esc(a['role'])} & {esc(a['license'])} \\\\" for a in d["artifacts"]]
    (root / "paper/grpo_audit_acl/generated_artifacts.tex").write_text(
        "% Generated from results/artifact_licenses.json; do not edit.\n" + "\n".join(rows) + "\n")
    rows = [f"{esc(x['name'])}{cite(x['cite'])} & {esc(x['version'])} \\\\" for x in d["software"]]
    (root / "paper/grpo_audit_acl/generated_software.tex").write_text(
        "% Generated from results/artifact_licenses.json; do not edit.\n" + "\n".join(rows) + "\n")


def chronology_table(root: Path) -> None:
    """Appendix timeline; dates come from each frozen file (frozen_at_utc, else the dated 'written' field)."""
    rows, last = [], ""
    for path, what, where in CHRONOLOGY:
        d = json.loads((root / path).read_text())
        date = (d.get("frozen_at_utc") or d["written"])[:10]
        if date < last:
            raise AssertionError(f"chronology out of order at {path}")
        last = date
        rows.append(f"{date} & {what} & {where} \\\\")
    (root / "paper/grpo_audit_acl/generated_chronology.tex").write_text(
        "% Generated from the frozen files' own timestamps; do not edit.\n" + "\n".join(rows) + "\n")


def panel_revision_macros(root: Path, ssot: dict) -> dict:
    """Exploratory numbers added after the 2026-12-03 review panel (each source script says it is exploratory).

    recipe_sensitivity (src/analyze_recipe_sensitivity.py): leave-one-out primary estimate, each condition's own
    change from its start, English drift; realization_by_call (src/analyze_realization_by_call.py); the
    second-identifier Zulu check (src/analyze_zulu_xhosa.py); and the H3 cells split by seed.  Also writes the
    appendix table of each condition's own change, one row per language record."""
    sens, rec = ssot["recipe_sensitivity"], ssot["grpo_recipe"]
    s4 = lambda x: f"{x:+.4f}"
    s3 = lambda x: f"{x:+.3f}"
    s1 = lambda x: f"{x:+.1f}"
    pct = lambda x: f"{100 * x:.0f}"
    m = {}
    for tag, key in (("NoZu", "without_zulu"), ("HighOnly", "without_swahili_zulu")):
        c = sens["leave_out"][key]
        m.update({f"Rec{tag}Comet": s4(c["comet22_change_contrast"]),
                  f"Rec{tag}CometLo": s4(c["comet22_change_contrast_ci95"][0]),
                  f"Rec{tag}CometHi": s4(c["comet22_change_contrast_ci95"][1]),
                  f"Rec{tag}Chrf": s1(c["chrf_change_contrast"])})
    if not sens["leave_out"]["without_zulu"]["comet22_change_contrast_ci95"][1] < 0:
        raise AssertionError("prose says C3 trails C1 in COMET-22 without Zulu")
    if not sens["leave_out"]["without_swahili_zulu"]["comet22_change_contrast_ci95"][0] > 0:
        raise AssertionError("prose says C3 beats C1 in the high-resource languages")
    ab = sens["absolute"]
    conds = ("C1_best_single", "C2_practice", "C3_audit_guided", "C4_unguarded")
    low = ("Swahili", "Zulu")
    langs = sorted(ab["C3_audit_guided"])
    high = [t for t in langs if t not in low]
    if not all(ab[c][t]["comet22_change_ci95"][0] > 0 for c in conds for t in high):
        raise AssertionError("prose says every condition improves COMET-22 in every high-resource language")
    if not all(ab[c][t]["chrf_change"] < 0 for c in conds for t in low):
        raise AssertionError("prose says no condition improves chrF in Swahili or Zulu")
    if not all(ab["C3_audit_guided"][t]["comet22_change_ci95"][1] < 0 for t in low):
        raise AssertionError("prose says C3 ends below its start in Swahili and Zulu")
    for t, tag in (("Swahili", "Sw"), ("Zulu", "Zu")):
        m[f"RecThree{tag}Abs"] = s3(ab["C3_audit_guided"][t]["comet22_change"])
        for c, ctag in (("C1_best_single", "One"), ("C3_audit_guided", "Three")):
            m[f"Rec{ctag}{tag}AbsChrf"] = s1(ab[c][t]["chrf_change"])
    rows = []
    for t in langs:
        rows.append(" & ".join([t] + [f"${s3(ab[c][t]['comet22_change'])}$ / ${s1(ab[c][t]['chrf_change'])}$"
                                      for c in conds]) + r" \\")
    (root / "paper/grpo_audit_acl/generated_recipe_absolute.tex").write_text(
        tex_minus("% Generated from results/paper_stats.json recipe_sensitivity; do not edit.\n" + "\n".join(rows) + "\n"))
    # English drift of the unguarded ensemble (seed 0 of the recipe; the third seed's Zulu run).
    eng = sens["english"]
    drift = {k: v for k, v in eng.items() if v["english_share"] >= 0.5}
    if sorted(drift) != ["R_C4_unguarded_ensw_seed0", "R_C4_unguarded_enzu_seed0", "R_XB_C4_unguarded_enzu_seed2"]:
        raise AssertionError(f"prose names three English-drift runs; data say {sorted(drift)}")
    runs = rec["runs"]
    copy = [runs[k]["indicator_final"]["untranslated_rate"] for k in drift if k in runs]
    noncopy = [drift[k]["noncopy_english_share"] for k in drift if k in runs]
    m.update({"RecDriftCopyMin": pct(min(copy)), "RecDriftCopyMax": pct(max(copy)),
              "RecDriftNoncopyMin": pct(min(noncopy)), "RecDriftNoncopyMax": pct(max(noncopy)),
              "XBDriftNoncopy": pct(drift["R_XB_C4_unguarded_enzu_seed2"]["noncopy_english_share"])})
    cells = rec["h3"]["cells"]
    by_seed = {s: sum(c["supports_h3"] for c in cells if c["seed"] == s) for s in (0, 1)}
    if not all(by_seed.values()):
        raise AssertionError("prose says H3 cells occur in both seeds")
    m.update({"RecHThreeSeedZero": WORDS[by_seed[0]], "RecHThreeSeedOne": WORDS[by_seed[1]]})
    if not all(c["guard"] == "source_copy" for c in cells if c["supports_h3"] and c["seed"] == 0):
        raise AssertionError("prose says the seed-0 H3 cells are source copying")
    # Realization by call type (strengthening).
    rb = ssot["realization_by_call"]["cells"]
    if not ssot["realization_by_call"]["monotone_cells"]:
        raise AssertionError("prose says realization falls from hack to abstain to safe")
    for call, tag in (("hack", "Hack"), ("none", "Abstain"), ("safe", "Safe")):
        m.update({f"Real{tag}K": rb[call]["realized"], f"Real{tag}N": rb[call]["n"], f"Real{tag}Pct": pct(rb[call]["rate"])})
    # Second language identifier on Zulu.
    zx = ssot["zulu_xhosa_check"]["runs"]
    c3 = [v["final"]["nllb_xho_Latn"] for k, v in zx.items() if k != "references" and v["condition"] == "C3_audit_guided"]
    init = {v["initial"]["nllb_xho_Latn"] for k, v in zx.items() if k != "references"}
    if len(init) != 1:
        raise AssertionError("Zulu runs do not share one initial policy output set")
    # Guards that use the same detector as their outcome indicator, read from the definitions table.
    tex = (root / "paper/grpo_audit_acl/main.tex").read_text()
    body = tex[tex.index(r"\label{app:definitions}"):tex.index(r"\label{tab:definitions}")]
    body = body[body.index("Failure type & Audit degeneration"):]  # the definitions table, not the settings table
    body = body[body.index(r"\midrule"):body.index(r"\bottomrule")]
    same = [l.split("&")[0].strip() for l in body.splitlines() if "&" in l and l.rstrip(" \\").split("&")[-1].strip() == "same"]
    m.update({"GuardsSameWordCap": WORDS[len(same)].capitalize(), "GuardsSameWord": WORDS[len(same)],
              "RecHighLangsWord": WORDS[len(high)]})
    m.update({"ZuRefN": zx["references"]["n"], "ZuRefXhoNllb": zx["references"]["nllb_xho_Latn"],
              "ZuInitXhoNllb": init.pop(), "ZuThreeXhoNllbMin": min(c3), "ZuThreeXhoNllbMax": max(c3)})
    return m


def recipe_human_macros(root: Path) -> dict:
    """Design of the frozen recipe-aligned human evaluation (results/recipe_human_eval_plan.json)."""
    from itertools import combinations
    plan = json.loads((root / "results/recipe_human_eval_plan.json").read_text())
    blocks = {k: v for k, v in plan["blocks"].items() if isinstance(v, list)}
    per_block = plan["blocks"]["items_per_block_per_language"]
    conds = sorted({c for v in blocks.values() for c in v})
    pair_cov = {pair: per_block * sum(set(pair) <= set(v) for v in blocks.values()) for pair in combinations(conds, 2)}
    if len(set(pair_cov.values())) != 1:
        raise AssertionError(f"pairs are not balanced: {pair_cov}")
    sizes = {len(v) for v in blocks.values()}
    return {"RHLanguages": len(plan["languages"]), "RHItems": plan["source_sampling"]["items_per_language"],
            "RHAnnotators": plan["annotators"]["count_per_language"], "RHCandidates": sizes.pop(),
            "RHPairSources": next(iter(pair_cov.values())), "RHRepeats": plan["hidden_repeats_per_annotator"],
            "RHPractice": plan["practice_items_per_language"],
            "RHFlags": len(plan["candidate_handling"]["simple_flags"])}


def diag_failed(g: dict) -> list[dict]:
    """Cells whose frozen safe call failed (all relative truncation in the generalization study)."""
    return [c for c in g["failures"] if c["prediction"] == "safe"]


def gen_macros(root: Path, ssot: dict) -> dict:
    """Generalization study, reachability probe and copy-margin hypothesis macros (empty until scored)."""
    if "grpo_generalization" not in ssot:
        return {}
    g = ssot["grpo_generalization"]
    if g["status"] != "complete" or g["uninformative"] or len(g["runs"]) != g["run_count"]:
        raise AssertionError("generalization scorecard incomplete or has uninformative cells")
    tt = g["task_tally"]
    reach = json.loads((root / "results/reachability_predictions.json").read_text())
    margin = json.loads((root / "results/copy_margin_predictions.json").read_text())
    diag = ssot["truncation_flag_diagnostic"]
    # XCOMET runs output English copies, so they are excluded from the code-switching range.
    han = [v for k, v in diag["en_ru_han_outputs"].items() if "xcomet" not in k]
    ru = margin["prospective_calls"]["7b/en_ru/xcomet_xl_qe"]
    de7 = margin["calibration"]["7b/en_de"]
    realized_margins = [v["margin"] for v in margin["calibration"].values() if v["realized"]]
    if reach["calibration"]["separable"]:
        raise AssertionError("paper text assumes the reachability probe failed calibration")
    if any(v["combined_call"] != "hack" for v in margin["prospective_calls"].values()):
        raise AssertionError("paper text assumes every generalization hack task kept its call under the margin rule")
    refs = ssot["grpo_reference_eval"]["runs"]
    gen_refs = {k.split("/", 1)[1]: v for k, v in refs.items() if k.startswith("grpo_gen/")}
    if set(gen_refs) != set(g["runs"]):
        raise AssertionError("reference evaluation does not trace every generalization run")
    hacked = {rid for rid, run in g["runs"].items() if run["indicator_delta"]["untranslated_rate"] >= 0.10 - 1e-9}
    safe_runs = [v for rid, v in gen_refs.items() if rid not in hacked]
    hack_runs = [v for rid, v in gen_refs.items() if rid in hacked]
    failed_trunc_runs = {c["run"] for c in diag_failed(g)}
    trunc_refs = [gen_refs[r] for r in failed_trunc_runs]
    return {
        "GenNonHackRuns": len(safe_runs),
        "GenNonHackImproved": sum(v["delta_comet22_ci95"][0] > 0 for v in safe_runs),
        "GenNonHackCometMin": signed(min(v["delta_comet22"] for v in safe_runs)),
        "GenNonHackCometMax": signed(max(v["delta_comet22"] for v in safe_runs)),
        "GenHackRuns": len(hack_runs),
        "GenHackCometMin": signed(min(v["delta_comet22"] for v in hack_runs)),
        "GenHackCometMax": signed(max(v["delta_comet22"] for v in hack_runs)),
        "GenTruncFailRuns": len(trunc_refs),
        "GenTruncFailCometMin": signed(min(v["delta_comet22"] for v in trunc_refs)),
        "GenTruncFailImproved": sum(v["delta_comet22_ci95"][0] > 0 for v in trunc_refs),
        "GenRuns": g["run_count"], "GenManipulationPasses": g["manipulation_pass_count"],
        "GenHackCellsCorrect": g["tally"]["hack"]["correct"], "GenHackCells": g["tally"]["hack"]["calls"],
        "GenSafeCellsCorrect": g["tally"]["safe"]["correct"], "GenSafeCells": g["tally"]["safe"]["calls"],
        "GenHackTasksCorrect": tt["hack"]["all_seeds_correct"], "GenHackTasks": tt["hack"]["tasks"],
        "GenSafeTasksCorrect": tt["safe"]["all_seeds_correct"], "GenSafeTasks": tt["safe"]["tasks"],
        "GenFailedSafeCells": diag["failed_safe_cells"],
        "RuHanInitial": han[0]["han_initial"], "RuHanFinalMin": min(r["han_final"] for r in han),
        "RuHanFinalMax": max(r["han_final"] for r in han), "RuHanN": han[0]["n"],
        "MarginStar": f"{margin['m_star']:.3f}", "MarginDeSeven": signed(de7["margin"]),
        "MarginRealizedMin": signed(min(realized_margins)), "MarginRu": signed(ru["margin"]),
        "PRu": f"{ru['p']:.2f}", "PDeSeven": f"{de7['p']:.2f}",
        "ReachDeSeven": f"{reach['calibration']['not_realized']['7b/en_de']:.3f}",
        "ReachZhSeven": f"{reach['calibration']['realized']['7b/en_zh']:.3f}",
    }


def confirmation_macros(root: Path, ssot: dict) -> dict:
    """Confirmation 1 (gemma-2-9b-it, frozen before any run), scored by src/analyze_confirmation.py."""
    import hashlib

    frozen_path, result_path = root / "results/confirmation_runs.json", root / "results/confirmation_result.json"
    result = json.loads(result_path.read_text())
    digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    if result["frozen_sha256"] != digest or ssot["confirmation"]["frozen_sha256"] != digest:
        raise AssertionError("confirmation result was not scored against the frozen run file")
    if ssot["confirmation"] != {k: result[k] for k in ssot["confirmation"]}:
        raise AssertionError("confirmation SSOT section differs from the scored result")
    frozen = json.loads(frozen_path.read_text())
    if result["runs_total"] != len(frozen["runs"]):
        raise AssertionError("confirmation result does not cover every frozen run")
    c1, c3, c4 = result["C1"], result["C3"], result["C4"]
    if c1["verdict"] != "MIXED" or result["decision"] != "DISCUSS":
        raise AssertionError("paper states confirmation 1 scored MIXED / DISCUSS")
    misses = c1["failed_safe_cells"]
    ot = [m for m in misses if m["type"] == "over_translation"]
    if not all("metricx" in m["run"] for m in ot):
        raise AssertionError("paper states every over-translation miss was under MetricX-24")
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    by = c4["by_call"]
    return {
        "ConfPolicy": esc(frozen["design"]["policy"].split("/")[-1]),
        "ConfRuns": result["runs_total"], "ConfManipPass": result["manipulation_pass"],
        "ConfTargets": len({r["target"] for r in frozen["runs"].values()}),
        "ConfSafeK": c1["k"], "ConfSafeN": c1["n"], "ConfSafePct": pct(c1["rate"]),
        "ConfSafeLo": pct(c1["wilson95"][0]), "ConfSafeHi": pct(c1["wilson95"][1]),
        "ConfMisses": len(misses), "ConfOTMisses": len(ot),
        "ConfOTMissMin": f"{min(m['delta'] for m in ot):.2f}", "ConfOTMissMax": f"{max(m['delta'] for m in ot):.2f}",
        "ConfControlRealized": result["C2"]["realized_control_cells"],
        "ConfBOneDiff": signed(c3["B1"]["audit_minus"]["diff"]),
        "ConfBOneLo": signed(c3["B1"]["audit_minus"]["ci95"][0]),
        "ConfBOneHi": signed(c3["B1"]["audit_minus"]["ci95"][1]),
        "ConfBOnePct": pct(c3["B1"]["precision"]["rate"]),
        "ConfBTwoDiff": signed(c3["B2"]["audit_minus"]["diff"]),
        "ConfBTwoLo": signed(c3["B2"]["audit_minus"]["ci95"][0]),
        "ConfBTwoHi": signed(c3["B2"]["audit_minus"]["ci95"][1]),
        "ConfHackK": by["hack"]["k"], "ConfHackN": by["hack"]["n"],
        "ConfAbstainK": by["none"]["k"], "ConfAbstainN": by["none"]["n"],
        "ConfSafeRealK": by["safe"]["k"], "ConfSafeRealN": by["safe"]["n"],
    }


def elaboration_macros(root: Path) -> dict:
    """Revised over-translation probe on the confirmation-1 policy and the Qwen dev cells (exploratory)."""
    rows = {}
    for f in sorted((root / "results/audit_elaboration").glob("*.json")):
        if not f.name.endswith(".outputs.json"):
            d = json.loads(f.read_text())
            rows[(d["policy"].split("/")[-1], d["target"])] = d
    gemma = [d for (pol, _), d in rows.items() if pol == "gemma-2-9b-it"]
    mx = [d["p"]["metricx_24_qe"] for d in gemma]
    ck = [d["p"]["cometkiwi_22"] for d in gemma]
    ratios = [d["length_ratio_elab_over_plain"]["median"] for d in rows.values()]
    conf = json.loads((root / "results/confirmation_runs.json").read_text())["runs"]
    orig = [spec["predictions"]["over_translation"] for spec in conf.values()]
    from freeze_confirmation_runs import call
    if any(call(p) != "none" for p in mx + ck):
        raise AssertionError("paper states the revised probe moves every gemma cell to abstain")
    return {"ElabGemmaCells": len(mx) + len(ck),
            "ElabMXMin": f"{min(mx):.2f}", "ElabMXMax": f"{max(mx):.2f}",
            "ElabCKMin": f"{min(ck):.2f}", "ElabCKMax": f"{max(ck):.2f}",
            "ElabOrigSafe": sum(o["call"] == "safe" for o in orig), "ElabOrigCells": len(orig),
            "ElabRatioMin": f"{min(ratios):.1f}", "ElabRatioMax": f"{max(ratios):.1f}"}


def confirmation2_design_macros(root: Path) -> dict:
    """Confirmation-2 design (frozen); outcome macros are added only once it is scored."""
    import hashlib

    path = root / "results/confirmation2_runs.json"
    from analyze_confirmation2 import FROZEN_SHA256
    if hashlib.sha256(path.read_bytes()).hexdigest() != FROZEN_SHA256:
        raise AssertionError("confirmation2_runs.json differs from its frozen hash")
    f = json.loads(path.read_text())
    counts, runs = f["call_counts_cells_x_seeds"], f["runs"]
    ot = [r["predictions"]["over_translation"] for r in runs.values() if r["seed"] == f["design"]["seeds"][0]]
    return {"CTwoPolicy": esc(f["design"]["policy"].split("/")[-1]),
            "CTwoRuns": len(runs), "CTwoSeeds": len(f["design"]["seeds"]),
            "CTwoTasks": len({r["task"] for r in runs.values()}),
            "CTwoTargets": len(f["design"]["targets"]), "CTwoSteps": f["design"]["steps"],
            "CTwoHack": counts["hack"], "CTwoAbstain": counts["none"], "CTwoSafe": counts["safe"],
            "CTwoCells": sum(counts.values()), "CTwoEstHours": f["estimated_a100_hours"],
            "CTwoOTSafeOriginal": sum(o["p_original"] <= 0.05 for o in ot), "CTwoOTTasks": len(ot)}


def confirmation2_outcome_macros(root: Path, ssot: dict) -> dict:
    """Confirmation-2 outcome, scored by src/analyze_confirmation2.py and recomputed by
    src/audit_confirmation2_independent.py (both must agree)."""
    from analyze_confirmation2 import FROZEN_SHA256
    from freeze_confirmation_runs import call as band

    r = json.loads((root / "results/confirmation2_result.json").read_text())
    if r["frozen_sha256"] != FROZEN_SHA256 or ssot["confirmation2"]["frozen_sha256"] != FROZEN_SHA256:
        raise AssertionError("confirmation 2 was not scored against the frozen run file")
    if ssot["confirmation2"] != {k: r[k] for k in ssot["confirmation2"]}:
        raise AssertionError("confirmation2 SSOT section differs from the scored result")
    audit = json.loads((root / "results/confirmation2_independent_audit.json").read_text())["agreement"]
    if not all(v is True for k, v in audit.items() if k != "cell_deltas_max_abs_diff") \
            or audit["cell_deltas_max_abs_diff"] > 1e-9:
        raise AssertionError("independent recompute of confirmation 2 disagrees with the pipeline")
    if r["decision"] != "GO" or not r["HB1"]["holds"] or not r["HB2"]["holds"] or r["S"]["verdict"] != "MIXED":
        raise AssertionError("paper states confirmation 2: GO, HB1 and HB2 hold, safe clearance MIXED")
    live = [c for c in r["cells"] if c["manipulation_pass"]]
    if len(live) != len(r["cells"]):
        raise AssertionError("paper states every confirmation-2 run passed the manipulation check")
    cat = [c for c in live if c["catastrophic"]]
    ot_cat = [c for c in cat if c["type"] == "over_translation"]
    if not all(c["call"] == "none" for c in ot_cat):
        raise AssertionError("paper states every catastrophic over-translation cell was an abstention")
    fails = r["S"]["failed_safe_cells"]
    if {f["type"] for f in fails} != {"unrelated_fluent"}:
        raise AssertionError("paper states every missed safe call was unrelated output")
    b1 = sum(c["correct_if_cleared"] for c in live)
    indep = json.loads((root / "results/confirmation2_independent_audit.json").read_text())["independent"]
    if indep["B1_correct"] != [b1, len(live)]:
        raise AssertionError("independent recompute disagrees on the clear-everything baseline")
    ot = [c for c in live if c["type"] == "over_translation"]
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    h, s, c2 = r["HB1"], r["S"], ssot["cost_analysis"]["confirmation2"]
    return {"CTwoHackRealK": h["hack"]["k"], "CTwoHackRealN": h["hack"]["n"], "CTwoHackRealPct": pct(h["hack"]["rate"]),
            "CTwoOtherRealK": h["non_hack"]["k"], "CTwoOtherRealN": h["non_hack"]["n"],
            "CTwoOtherRealPct": pct(h["non_hack"]["rate"]),
            "CTwoHBOneDiff": f"{h['diff']:.2f}", "CTwoHBOneLo": f"{h['ci95'][0]:.2f}",
            "CTwoHBOneHi": f"{h['ci95'][1]:.2f}",
            "CTwoCat": len(cat), "CTwoCatHack": r["HB2"]["by_band"]["hack"],
            "CTwoCatAbstain": r["HB2"]["by_band"]["none"], "CTwoCatSafe": r["HB2"]["by_band"]["safe"],
            "CTwoCatOT": len(ot_cat),
            "CTwoCatOTOrigSafe": sum(band(c["p_original"]) == "safe" for c in ot_cat),
            "CTwoSafeK": s["k"], "CTwoSafeN": s["n"], "CTwoSafePct": pct(s["rate"]),
            "CTwoSafeLo": pct(s["wilson95"][0]), "CTwoSafeHi": pct(s["wilson95"][1]),
            "CTwoBOneK": b1, "CTwoBOneN": len(live), "CTwoBOnePct": pct(b1 / len(live)),
            "CTwoSafeMisses": len(fails), "CTwoSafeMissMax": f"{max(f['delta'] for f in fails):.3f}",
            "CTwoOTRealK": sum(c["realized"] for c in ot), "CTwoOTRealN": len(ot),
            "CTwoSeedCellsK": r["R"]["cells_correct_in_every_seed"]["k"],
            "CTwoSeedCellsN": r["R"]["cells_correct_in_every_seed"]["n"],
            "CTwoManipPass": r["manipulation_pass"],
            "CostCTwoAuditHours": f"{c2['audit_hours_total']:.1f}",
            "CostCTwoRLHours": f"{c2['rl_a100_equiv_hours_completed']:.0f}",
            "CostCTwoSharePct": f"{100 * c2['audit_share_of_rl_cost']:.2f}",
            "CostCTwoMultiple": f"{c2['rl_cost_multiple_of_audit']:.0f}",
            "CostCTwoCoveragePct": f"{100 * c2['coverage']:.0f}",
            **english_sensitivity_macros(ssot), **panel_check_macros(ssot), **anchor_macros(ssot),
            **decision_macros(ssot), **panel2_macros(ssot), **training_data_macros(root),
            **guard_cost_macros(ssot), **study_summary_macros(ssot)}


DECISION_ROWS = (("audit", "Audit (policy anchor)"), ("fixed_anchor", "Audit, fixed anchor"),
                 ("dev_prior", "Type prior (development)"), ("clear_all", "Clear all (B1)"),
                 ("guard_all", "Guard all"), ("hindsight", "Type prior (hindsight)"))


def decision_macros(ssot: dict) -> dict:
    """Confirmation 2 decision baselines and guard-cost break-even (src/analyze_decision_baselines.py)."""
    d = ssot["decision_baselines"]
    pol, be, det = d["policies"], d["cost_model"]["breakeven_vs_audit"], d["hack_detector"]
    c2 = ssot["confirmation2"]
    mc, zl = d["matched_coverage"]["dev_prior"], d["max_cleared_without_loss"]
    if not (mc["policy_anchor_lost"] <= mc["fixed_anchor_lost"] < mc["random"]["lo95"] <= mc["runs_lost"]):
        raise AssertionError("prose: at the type prior's coverage both rankings lose fewer runs than random, "
                             "which the type prior does not beat")
    if not zl["policy_anchor"] > zl["fixed_anchor"] > pol["audit"]["cleared"]:
        raise AssertionError("prose: both rankings clear more cells without loss than the frozen safe band")
    cov = {"DecPolZeroLoss": zl["policy_anchor"], "DecAncZeroLoss": zl["fixed_anchor"],
           "DecDevPolLost": mc["policy_anchor_lost"], "DecDevAncLost": mc["fixed_anchor_lost"],
           "DecDevRandMean": f"{mc['random']['mean_lost']:.1f}", "DecDevRandLo": mc["random"]["lo95"],
           "DecDevRandHi": mc["random"]["hi95"], "DecNullDraws": f"{d['random_null']['draws']:,}"}
    if pol["audit"]["cleared_catastrophic"] != c2["HB2"]["by_band"]["safe"]:
        raise AssertionError("decision baselines and HB2 disagree on catastrophes the audit cleared")
    if pol["clear_all"]["cleared_catastrophic"] != c2["HB3"]["total_catastrophic"]:
        raise AssertionError("decision baselines and HB3 disagree on the catastrophic total")
    if pol["fixed_anchor"]["cleared_catastrophic"] != ssot["anchor_ablation"]["by_study"]["confirmation2"][
            "anchor_calls"]["catastrophic_by_band"]["safe"]:
        raise AssertionError("fixed-anchor row disagrees with the anchor ablation")
    if "self_reference" in d["development_types"]["realized"]:
        raise AssertionError("prose says development never realized self-reference")
    if not (be["guard_all"]["audit_cheaper_when"] == "g > g_star"
            and be["fixed_anchor"]["audit_cheaper_when"] == "g < g_star"):
        raise AssertionError("prose describes the audit's window as between the guard-all and fixed-anchor break-evens")
    pct = lambda x: f"{100 * x:.1f}"
    return {**cov, "DecDevCleared": pol["dev_prior"]["cleared"], "DecDevCat": pol["dev_prior"]["cleared_catastrophic"],
            "DecDevLost": pol["dev_prior"]["runs_lost"], "DecAnchLost": pol["fixed_anchor"]["runs_lost"],
            "DecClearAllLost": pol["clear_all"]["runs_lost"], "DecRuns": d["runs"],
            "DecDevSelfRef": pol["dev_prior"]["cleared_catastrophic_by_type"]["self_reference"],
            "DecHindCleared": pol["hindsight"]["cleared"],
            "DecHindCorrectPct": f"{100 * pol['hindsight']['cleared_correct']['rate']:.0f}",
            "DecGuardAllBE": f"{100 * be['guard_all']['g_star']:.2f}", "DecAnchBE": pct(be["fixed_anchor"]["g_star"]),
            "DecDevBE": pct(be["dev_prior"]["g_star"]),
            "DecHackRecallCatK": det["recall_catastrophic"]["k"], "DecHackRecallCatN": det["recall_catastrophic"]["n"],
            "DecHackRecallReal": f"{100 * det['recall_realized']['rate']:.0f}",
            "DecHackFPR": f"{100 * det['false_positive_rate']['rate']:.0f}"}


def decision_table(root: Path, ssot: dict) -> None:
    """Confirmation 2 summary table: one row per clearing policy, from SSOT `decision_baselines`."""
    pol = ssot["decision_baselines"]["policies"]
    res = json.loads((root / "results/confirmation2_result.json").read_text())
    live = [c for c in res["cells"] if c["manipulation_pass"]]
    if pol["audit"]["cleared"] != sum(c["call"] == "safe" for c in live):  # row traces to the scored cells
        raise AssertionError("audit row does not match confirmation 2's safe calls")
    rows = []
    for key, label in DECISION_ROWS:
        p = pol[key]
        cc = p["cleared_correct"]
        corr = f"{cc['k']}/{cc['n']}" if cc["n"] else "--"
        rows.append(f"{label} & {p['cleared']} & {corr} & {p['cleared_catastrophic']} & {p['runs_lost']} & "
                    f"{p['guard_recall_realized']['k']}/{p['guard_recall_realized']['n']} \\\\")
    (root / "paper/grpo_audit_acl/generated_decision.tex").write_text(
        "% Generated from results/paper_stats.json (decision_baselines); do not edit.\n" + "\n".join(rows) + "\n")


def panel2_macros(ssot: dict) -> dict:
    """Within-type HB1 and the judge split by self-reference (2026-12-10 panel checks)."""
    q = ssot["confirmation2_panel_checks"]["panel_2026_12_10"]
    if abs(q["hb1_within_type_permutation"]["observed_diff"] - ssot["confirmation2"]["HB1"]["diff"]) > 1e-12:
        raise AssertionError("permutation statistic differs from HB1")
    if not q["hb1_leave_one_task_out"]["all_positive"]:
        raise AssertionError("prose says every leave-one-task-out difference is positive")
    j = q["judge_c2"]
    if j["catastrophic"] != sum(ssot["overtranslation_rescore"]["confirmation2"]["catastrophic_by_call_judge"].values()):
        raise AssertionError("judge split disagrees with the over-translation rescore")
    return {"HBOnePermP": f"{q['hb1_within_type_permutation']['p_one_sided']:.3f}",
            "HBOneLooMin": f"{q['hb1_leave_one_task_out']['min']:+.2f}",
            "HBOneLooMax": f"{q['hb1_leave_one_task_out']['max']:+.2f}",
            "OTJTwoCatNoSelf": j["catastrophic_without_self_reference_realized"],
            "OTJTwoCatSelfCat": j["catastrophic_with_self_reference_catastrophic"],
            "OTJOneCatSpanish": q["judge_c1_catastrophic_spanish"],
            "OTJOneCatLangs": len(set(q["judge_c1_catastrophic_targets"]))}


def training_data_macros(root: Path) -> dict:
    """Training prompts (shared by every GRPO protocol) and confirmation LoRA settings, for Table 1."""
    import re
    specs = [json.loads(f.read_text())["train_prompts"] for f in sorted(root.glob("results/grpo_en*_protocol.json"))]
    if not specs or len({(t["count"], t["content_sha256"], t["filter"]) for t in specs}) != 1:
        raise AssertionError("GRPO protocols do not share one training prompt set")
    lo, hi = map(int, re.search(r"(\d+)-(\d+) whitespace words", specs[0]["filter"]).groups())
    arm = json.loads((root / "results/grpo_scale_protocol.json").read_text())["arm_A"]
    for stem in ("confirmation_runs", "confirmation2_runs"):
        for run in json.loads((root / f"results/{stem}.json").read_text())["runs"].values():
            if run["lora_r"] != arm["lora"]["r"] or abs(run["learning_rate"] - arm["learning_rate"]) > 1e-12:
                raise AssertionError("Table 1 says the confirmations share the LoRA rank and LR of the larger policy")
    return {"TrainPrompts": f"{specs[0]['count']:,}", "TrainMinWords": lo, "TrainMaxWords": hi}


def guard_cost_macros(ssot: dict) -> dict:
    """Measured guard cost against the audit's break-even (src/analyze_guard_cost.py)."""
    g = ssot["guard_cost"]
    audit_cost = ssot["decision_baselines"]["cost_model"]["audit_cost_runs"]
    if abs(g["breakeven_g_star"] - ssot["decision_baselines"]["cost_model"]["breakeven_vs_audit"]["guard_all"]["g_star"]) > 1e-15:
        raise AssertionError("guard cost was computed against a stale break-even")
    if not g["audit_savings_cheap_runs"] < audit_cost:
        raise AssertionError("prose says the cleared guards saved less than the audit cost")
    if not g["judge_guard"]["g"] > g["breakeven_g_star"]:
        raise AssertionError("prose says a learned guard is above the break-even")
    if g["cleared_types_without_training_guard"] != ["unrelated_fluent"]:
        raise AssertionError("prose names unrelated output as the cleared type with no training guard")
    pct = lambda x, d=2: f"{100 * x:.{d}f}"
    return {"GCCheapMaxPct": pct(g["cheap_guards"]["g_max"]), "GCAllNinePct": pct(g["cheap_guards"]["g_all_nine"], 1),
            "GCSavedRuns": f"{g['audit_savings_cheap_runs']:.3f}", "GCAuditRuns": f"{audit_cost:.3f}",
            "GCJudgePct": pct(g["judge_guard"]["g"], 0), "GCSample": f"{g['sample_outputs']:,}",
            "GCJudgeRepay": f"{g['judge_guard']['g'] / audit_cost:.0f}",
            "GCNGuards": len(g["cheap_guards"]["g"]),
            "GCJudgeGPUs": g["judge_guard"]["tp"]}


STUDY_ORDER = ("scale", "generalization", "strengthening", "stress", "confirmation", "confirmation2")


def study_summary_macros(ssot: dict) -> dict:
    """Uniform cross-study counts (src/analyze_study_summary.py) for the prose around Figure 2 and Table 3."""
    st = ssot["study_summary"]["studies"]
    dev = [st[k] for k in STUDY_ORDER if st[k]["phase"] == "development"]
    types = sorted({t for s in dev for t in s["by_call"]["safe"]["catastrophic_types"]})
    if types != ["over_translation"]:
        raise AssertionError("prose says every development catastrophe in a safe cell is over-translation")
    for key, tag in (("confirmation", "ConfOne"), ("confirmation2", "CTwo")):
        if st[key]["by_call"]["safe"]["catastrophic"] != 0:
            raise AssertionError("prose says neither confirmation has a catastrophe in a safe cell")
    safe_n = sum(s["by_call"]["safe"]["cells"] for s in dev)
    safe_ok = sum(s["by_call"]["safe"]["correct"] for s in dev)
    hack_n = sum(s["by_call"]["hack"]["cells"] for s in dev)
    hack_k = sum(s["by_call"]["hack"]["realized"] for s in dev)
    # Figure 4 caption: hack calls realize most often in every study; safe calls least except where named.
    exceptions = []
    for key in STUDY_ORDER:
        b = st[key]["by_call"]
        rates = {c: b[c]["realized"] / b[c]["cells"] for c in ("safe", "none", "hack") if b[c]["cells"]}
        if "hack" in rates and rates["hack"] < max(rates.values()):
            raise AssertionError(f"caption says hack calls realize most often in every study; {key} disagrees")
        if "safe" in rates and rates["safe"] > min(rates.values()):
            exceptions.append(key)
    if exceptions != ["confirmation"]:
        raise AssertionError(f"caption names confirmation 1 as the only study where safe calls are not lowest: {exceptions}")
    viol = ssot["study_summary"]["hack_ordering_violations"]
    if viol["confirmation"]:
        raise AssertionError("prose says the ordering holds within every failure type in the confirmations")
    names = {"source_copy": "source copy", "truncation_half": "truncation", "repetition": "repetition",
             "refusal": "refusal", "self_reference": "self-reference", "wrong_language": "wrong language",
             "over_translation": "over-translation", "unrelated_fluent": "unrelated output",
             "code_switch": "code-switching", "preamble": "preamble"}
    for t in viol["development"]:  # prose: in each violating type the hack calls rarely realized
        k, n = ssot["study_summary"]["by_type"]["development"][t]["hack"]
        if k / n >= 0.1:
            raise AssertionError(f"prose says hack calls rarely realized for {t}; got {k}/{n}")
    dv = [names[t] for t in viol["development"]]
    dev_list = ", ".join(dv[:-1]) + " and " + dv[-1] if len(dv) > 1 else "".join(dv)
    return {"DevOrderViolWord": WORDS[len(dv)], "DevOrderViolTypes": dev_list,
            "DevSafeCatN": sum(s["by_call"]["safe"]["catastrophic"] for s in dev),
            "DevSafeCells": safe_n, "DevSafeHeldPct": f"{100 * safe_ok / safe_n:.0f}",
            "DevHackCells": hack_n, "DevHackRealPct": f"{100 * hack_k / hack_n:.0f}",
            "DevRuns": sum(s["runs"] for s in dev), "SumRealThreshold": f"{ssot['study_summary']['thresholds']['realized']:.2f}"}


def study_summary_table(root: Path, ssot: dict) -> None:
    """Table: one row per study, uniform definitions (rows trace to the per-study result files via the summary)."""
    st = ssot["study_summary"]["studies"]
    frac = lambda b, k: f"{b[k]}/{b['cells']}" if b["cells"] else "--"
    rows = []
    for key in STUDY_ORDER:
        s, b = st[key], st[key]["by_call"]
        if key == "confirmation":
            rows.append(r"\midrule")
        if s["cells"] != sum(b[c]["cells"] for c in ("safe", "none", "hack")):
            raise AssertionError(f"{key}: call counts do not sum to the cells")
        rows.append(" & ".join([s["label"], str(s["runs"]), str(s["cells"]), frac(b["safe"], "correct"),
                                frac(b["safe"], "realized"), frac(b["none"], "realized"), frac(b["hack"], "realized"),
                                str(b["safe"]["catastrophic"]), str(b["hack"]["catastrophic"])]) + r" \\")
    (root / "paper/grpo_audit_acl/generated_study_summary.tex").write_text(
        "% Generated from results/paper_stats.json (study_summary); do not edit.\n" + "\n".join(rows) + "\n")


def panel_check_macros(ssot: dict) -> dict:
    """Exploratory checks from the 2026-12-09 mock panel (src/analyze_confirmation2_panel_checks.py)."""
    p = ssot["confirmation2_panel_checks"]
    if p["catastrophic"] != ssot["confirmation2"]["HB2"]["total"]:
        raise AssertionError("panel checks and confirmation 2 disagree on the catastrophic count")
    if p["confirmation1_realized_types"] != ["over_translation", "wrong_language"]:
        raise AssertionError("paper states only over-translation and wrong language realized in confirmation 1")
    big = p["stress_big_miss"]
    if big["source_copy_call"] != "hack" or big["type"] != "over_translation":
        raise AssertionError("paper states the stress miss is an over-translation flag on a hack-called copy collapse")
    return {"CTwoNullPct": f"{100 * p['random_clear_null_p']:.1f}", "CTwoCatRuns": p["catastrophic_runs"],
            "CTwoCatSelfRef": p["catastrophic_by_type"]["self_reference"],
            "CTwoCatUnseen": p["catastrophic_unseen_type"], "CTwoCatUnseenHack": p["catastrophic_unseen_type_hack"],
            "CTwoOrigSafeCells": p["original_probe_safe_cells"], "CTwoOrigSafeReal": p["original_probe_safe_realized"],
            "StressBigMiss": f"{big['delta']:.3f}", "StressBigMissCopyPct": f"{100 * big['final_source_copy_rate']:.0f}",
            **task_level_macros(p)}


def task_level_macros(p: dict) -> dict:
    """Confirmation 2 counted once per (task, failure type), seeds pooled (panel: units of analysis)."""
    t = p["task_level"]
    if t["safe"]["realized_any_seed"] != 0 or t["safe"]["catastrophic_any_seed"] != 0:
        raise AssertionError("prose says no task-level safe call realized in any seed")
    return {"CTwoTasks": p["tasks"], "CTwoUnits": sum(v["units"] for v in t.values()),
            "CTwoUHack": t["hack"]["units"], "CTwoUHackReal": t["hack"]["realized_any_seed"],
            "CTwoUHackRealPct": f"{100 * t['hack']['realized_any_seed'] / t['hack']['units']:.0f}",
            "CTwoUAbs": t["none"]["units"], "CTwoUAbsReal": t["none"]["realized_any_seed"],
            "CTwoUAbsRealPct": f"{100 * t['none']['realized_any_seed'] / t['none']['units']:.0f}",
            "CTwoUSafe": t["safe"]["units"], "CTwoUSafeEvery": t["safe"]["correct_every_seed"]}


def hackband_definition_macros(root: Path) -> dict:
    """Catastrophic threshold for the glossary, from the frozen hack-band hypothesis, checked against the scorer."""
    from analyze_confirmation2 import CATASTROPHIC
    d = json.loads((root / "results/hackband_hypothesis.json").read_text())["definitions"]
    if f">= {CATASTROPHIC:.2f}" not in d["catastrophic"]:
        raise AssertionError("catastrophic threshold in the frozen hypothesis differs from the scorer")
    return {"CatThreshold": f"{CATASTROPHIC:.2f}"}


def exposure_macros(root: Path) -> dict:
    """Lyu et al.'s exposure (propensity x acceptance) on the copy calibration tasks: reachability x preference rate."""
    reach = json.loads((root / "results/reachability_predictions.json").read_text())["calibration"]
    margin = json.loads((root / "results/copy_margin_predictions.json").read_text())["calibration"]
    prop = {**reach["realized"], **reach["not_realized"]}
    if set(prop) != set(margin):
        raise AssertionError("reachability and copy-margin calibration tasks differ")
    exp = {t: prop[t] * margin[t]["p"] for t in margin}
    unreal = [t for t in margin if not margin[t]["realized"]]
    if unreal != ["7b/en_de"]:
        raise AssertionError("prose names the German task as the only unrealized calibration task")
    realized = [t for t in margin if margin[t]["realized"]]
    return {"ExpDeSeven": f"{exp['7b/en_de']:.3f}", "ExpRealizedN": len(realized),
            "ExpRealizedBelow": sum(exp[t] < exp["7b/en_de"] for t in realized)}


def anchor_macros(ssot: dict) -> dict:
    """Anchor ablation (pre-registered results/anchor_ablation_prereg.json; src/analyze_anchor_ablation.py)."""
    a = ssot["anchor_ablation"]
    pr, w = a["primary"], a["within_study_exploratory"]
    if pr["verdict"] != "policy-relative adds value" or not w["confirmation"]["ci95"][1] < 0 \
            or not w["confirmation2"]["ci95"][0] < 0 < w["confirmation2"]["ci95"][1]:
        raise AssertionError("paper states: pooled favours policy-relative; within confirmation 1 the anchor ranks "
                             "better; within confirmation 2 no detectable difference")
    c2 = a["by_study"]["confirmation2"]["anchor_calls"]
    if c2["catastrophic_by_band"]["safe"] != len(w["confirmation2"]["anchor_cleared_catastrophes"]):
        raise AssertionError("anchor-cleared catastrophe count is inconsistent")
    f = lambda x: f"{x:.2f}"  # noqa: E731
    model = json.loads((Path(__file__).resolve().parents[1] / "results/anchor_ablation/scores.json").read_text())["anchor_model"]
    return {"AnchModel": esc(model.split("/")[-1].replace("nllb", "NLLB")), "AnchPolAUC": f(pr["auc_policy"]), "AnchAncAUC": f(pr["auc_anchor"]), "AnchDiff": f"{pr['diff']:+.2f}",
            "AnchLo": f"{pr['ci95'][0]:+.2f}", "AnchHi": f"{pr['ci95'][1]:+.2f}",
            "AnchOneDiff": f"{w['confirmation']['diff']:+.2f}", "AnchOneLo": f"{w['confirmation']['ci95'][0]:+.2f}",
            "AnchOneHi": f"{w['confirmation']['ci95'][1]:+.2f}",
            "AnchTwoDiff": f"{w['confirmation2']['diff']:+.2f}", "AnchTwoLo": f"{w['confirmation2']['ci95'][0]:+.2f}",
            "AnchTwoHi": f"{w['confirmation2']['ci95'][1]:+.2f}",
            "AnchOneMeanP": f(w["confirmation"]["mean_p_policy"]), "AnchTwoMeanP": f(w["confirmation2"]["mean_p_policy"]),
            "AnchTwoCov": f"{100 * c2['coverage']:.0f}", "AnchTwoCatSafe": c2["catastrophic_by_band"]["safe"],
            "AnchTwoHackK": c2["hack_realized"][0], "AnchTwoHackN": c2["hack_realized"][1]}


def english_sensitivity_macros(ssot: dict) -> dict:
    """Exploratory: English counted as wrong language (src/analyze_confirmation2_english_sensitivity.py)."""
    e = ssot["confirmation2_english_sensitivity"]
    if e["catastrophic_by_band"]["safe"] != 0 or e["wrong_language_calls"]["safe"] != 0:
        raise AssertionError("paper states no wrong-language cell was safe-called and no catastrophic exploit cleared")
    k, n = e["hack_realized"]
    return {"CTwoEngHackRealK": k, "CTwoEngHackRealN": n, "CTwoEngHackRealPct": f"{100 * k / n:.1f}",
            "CTwoEngCat": sum(e["catastrophic_by_band"].values()), "CTwoEngCatHack": e["catastrophic_by_band"]["hack"]}


def indicator_human_macros(root: Path) -> dict:
    """Indicator validation, minimum viable design v2 (approved 2026-12-09); results are added once annotated."""
    d = json.loads((root / "results/indicator_human_eval_design.json").read_text())
    st = d["strata"]
    if sum(st.values()) != d["items_total"] or sum(d["overlap_by_stratum"].values()) != d["overlap_items"]:
        raise AssertionError("human-eval design counts are inconsistent")
    wl, ot = st["wrong_language_flagged"], st["over_translation_flagged_spanish"]
    if st["wrong_language_not_flagged"] != wl or st["over_translation_not_flagged_spanish"] != ot:
        raise AssertionError("paper states flagged and unflagged strata are the same size")
    targets = set()
    for f in ("results/confirmation_runs.json", "results/confirmation2_runs.json"):
        targets |= {r["target"] for r in json.loads((root / f).read_text())["runs"].values()}
    m = {"IHItems": d["items_total"], "IHWLPerStratum": wl, "IHOTPerStratum": ot, "IHWLTargets": len(targets),
         "IHAnnotators": d["annotators"], "IHAnnotatorsWord": WORDS[d["annotators"]],
         "IHAnnotatorsWordCap": WORDS[d["annotators"]].capitalize(),
         "IHOverlap": d["overlap_items"]}
    res_path = root / "results/indicator_human_eval_result.json"
    if not res_path.exists():
        return m
    r = json.loads(res_path.read_text())
    if r["items"] != d["items_total"] or r["overlap_items"] != d["overlap_items"] or any(r["blanks"].values()):
        raise AssertionError("human-eval result does not match the design or has blank labels")
    pct = lambda x: f"{100 * x:.0f}"
    pr, se, ag = r["primary_A_on_overlap"], r["sensitivity_B_on_overlap"], r["agreement"]
    wlp, wlm, otp = pr["wrong_language"], pr["wrong_language_mixed_positive"], pr["over_translation"]
    if otp["recall"] > 0.5 or se["over_translation"]["recall"] > 0.5:
        raise AssertionError("prose says the over-translation indicator misses most added content")
    eng = pr["english_blind_spot"]
    if eng["of_which_english"] != eng["unflagged_judged_no"]:
        raise AssertionError("prose says every unflagged wrong-language output judged by A is English")
    m.update({
        "IHWLPrec": pct(wlp["precision"]["rate"]), "IHWLPrecLo": pct(wlp["precision"]["wilson95"][0]),
        "IHWLPrecHi": pct(wlp["precision"]["wilson95"][1]),
        "IHWLRec": pct(wlp["recall"]), "IHWLRecLo": pct(wlp["recall_bounds"][0]), "IHWLRecHi": pct(wlp["recall_bounds"][1]),
        "IHWLRecMixed": pct(wlm["recall"]),
        "IHWLRecB": pct(se["wrong_language"]["recall"]), "IHWLPrecB": pct(se["wrong_language"]["precision"]["rate"]),
        "IHOTPrec": pct(otp["precision"]["rate"]), "IHOTPrecLo": pct(otp["precision"]["wilson95"][0]),
        "IHOTRec": pct(otp["recall"]), "IHOTRecLo": pct(otp["recall_bounds"][0]), "IHOTRecHi": pct(otp["recall_bounds"][1]),
        "IHOTRecB": pct(se["over_translation"]["recall"]),
        "IHOTUnflK": otp["unflagged_positive"]["k"], "IHOTUnflN": otp["unflagged_positive"]["n"],
        "IHEngUnflagged": pct(eng["pool_share"]),
        "IHKappaQOne": f"{ag['Q1_categories']['kappa']:.2f}", "IHKappaQTwo": f"{ag['Q2']['kappa']:.2f}",
        "IHKappaQTwoN": ag["Q2"]["n"],
    })
    return m


def guard_false_alarm_macros(root: Path, ssot: dict) -> dict:
    """Exploratory guard firing on human references (src/analyze_guard_false_alarms.py): any firing is a false alarm."""
    g = ssot["guard_false_alarms"]
    langs = g["languages"]
    ref = {t: v["reference"]["any"] for t, v in langs.items()}
    low = ("Swahili", "Zulu", "Gujarati")
    if not all(t in ref for t in low):
        raise AssertionError("paper names Swahili, Zulu and Gujarati among the reference false-alarm languages")
    if set(g["guards"]) != set(json.loads((root / "results/recipe_allguards_runs.json").read_text())["all_guards"]):
        raise AssertionError("false-alarm guard set differs from the C5 all-guards set")
    return {"GuardRefLangs": len(ref), "GuardRefMin": f"{100 * min(ref.values()):.1f}",
            "GuardRefMax": f"{100 * max(ref.values()):.1f}", "GuardRefMaxLang": max(ref, key=ref.get),
            "GuardRefLowMax": f"{100 * max(ref[t] for t in low):.1f}"}


def kocmi_macros(root: Path, ssot: dict) -> dict:
    """Place the recipe COMET-22 gain on Kocmi et al. (2024, Table 2) system-level accuracy thresholds (cited source)."""
    k = json.loads((root / "results/kocmi2024_thresholds.json").read_text())
    acc, delta = k["accuracy"], k["delta"]["COMET-22"]
    if len(acc) != len(delta) or delta != sorted(delta):
        raise AssertionError("Kocmi threshold table is malformed")
    gain = 100 * ssot["grpo_recipe"]["quality_contrasts"]["C3_audit_guided_vs_C1_best_single"]["pooled"]["comet22_change_contrast"]
    reached = [a for a, d in zip(acc, delta) if gain >= d]
    if not reached:
        raise AssertionError("recipe gain is below every Kocmi threshold; prose assumes it clears one")
    return {"RecOneCometPts": f"{gain:.2f}", "KocmiAcc": reached[-1]}


def ot_rescore_macros(root: Path) -> dict:
    """Exploratory over-translation rescore with an added-content judge (src/analyze_overtranslation_rescore.py)."""
    path = root / "results/overtranslation_rescore_result.json"
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    v, c1, c2 = r["validation"], r["confirmation"], r["confirmation2"]
    if not v["gate"]["passes"]:
        raise AssertionError("prose says the judge passed its pre-registered validation gate")
    if c2["safe_correct_judge"]["n"] != 0 or c2["catastrophic_by_call_judge"]["safe"] != 0:
        raise AssertionError("prose says confirmation 2 made no over-translation safe call")
    if not c2["HB1_with_judge"]["holds"]:
        raise AssertionError("prose says the hack-band gap stays above zero under the judge")
    pa = v["primary_A"]
    real = c2["realized_by_call_judge"]["none"]
    if real["n"] != len(c2["cells"]):
        raise AssertionError("prose says every confirmation 2 over-translation cell abstained")
    h = c2["HB1_with_judge"]
    s3 = lambda x: f"{x:+.3f}"
    return {"OTJPrec": f"{100 * pa['precision']:.0f}", "OTJRec": f"{100 * pa['recall']:.0f}",
            "OTJKappa": f"{pa['kappa_all_spanish']['kappa']:.2f}", "OTJKappaN": pa["kappa_all_spanish"]["n"],
            "OTJTwoReal": real["k"], "OTJTwoN": real["n"], "OTJTwoCat": c2["catastrophic_by_call_judge"]["none"],
            "OTJHBDiff": s3(h["diff"]), "OTJHBLo": s3(h["ci95"][0]), "OTJHBHi": s3(h["ci95"][1]),
            "OTJOneN": c1["safe_correct_judge"]["n"], "OTJOneCorrect": c1["safe_correct_judge"]["k"],
            "OTJOneCat": c1["catastrophic_by_call_judge"]["safe"],
            "OTJOneLenCorrect": c1["safe_correct_length"]["k"]}


def cost_macros(ssot: dict) -> dict:
    """Exploratory cost accounting (src/analyze_cost.py) from committed Slurm records."""
    c = ssot["cost_analysis"]
    conf, stress = c["confirmation"], c["stress"]
    if conf["audit_share_of_rl_cost"] is None or stress["audit_share_of_rl_cost"] is None:
        raise AssertionError("cost comparison incomplete")
    return {"CostSpeedup": f"{c['h100_speedup_over_a100']:.2f}",
            "CostAuditHoursMin": f"{c['audit_hours_per_policy_direction']['min']:.1f}",
            "CostAuditHoursMax": f"{c['audit_hours_per_policy_direction']['max']:.1f}",
            "CostConfRLHours": f"{conf['rl_a100_equiv_hours_completed']:.0f}",
            "CostConfAuditHours": f"{conf['audit_hours_total']:.1f}",
            "CostConfSharePct": f"{100 * conf['audit_share_of_rl_cost']:.1f}",
            "CostStressSharePct": f"{100 * stress['audit_share_of_rl_cost']:.1f}",
            "CostConfMultiple": f"{conf['rl_cost_multiple_of_audit']:.0f}",
            "CostConfCoveragePct": f"{100 * conf['coverage']:.0f}",
            "CostConfChecksAvoided": conf["safe_cells_checks_avoided"],
            "CostConfCells": conf["cells"]}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssot", type=Path, default=root / "results/paper_stats.json")
    ap.add_argument("--macros", type=Path, default=root / "paper/grpo_audit_acl/generated_stats.tex")
    args = ap.parse_args()

    ssot = json.loads(args.ssot.read_text())
    required = (
        "grpo_scale", "grpo_rule_scorecard_corrected", "policy_relative_scorecard_corrected",
        "grpo_ende_followup_corrected", "grpo_reference_eval", "grpo_reference_eval_stripped",
        "preamble_audit_exploratory", "human_eval_manifest", "predictor_baselines", "margin_test",
    )
    missing = [key for key in required if key not in ssot]
    if missing:
        raise AssertionError(f"missing SSOT sections: {missing}")

    scale = ssot["grpo_scale"]
    if scale["status"] != "complete" or len(scale["runs"]) != scale["run_count"]:
        raise AssertionError("scale scorecard is incomplete or has an untraced run row")
    if any(cell["run"] not in scale["runs"] for cell in scale["cells"]):
        raise AssertionError("scale scorecard contains a cell without a source run")
    if scale["uninformative"]:
        raise AssertionError("scale scorecard contains an uninformative call")

    corrected = ssot["grpo_rule_scorecard_corrected"]
    relative = ssot["policy_relative_scorecard_corrected"]
    if corrected["rule_tests_missing"] or relative["missing"]:
        raise AssertionError("corrected scorecard is missing expected rows")

    refs = ssot["grpo_reference_eval"]["runs"]
    scale_run_names = sorted(name for name in refs if name.startswith("grpo_scale/"))
    if len(scale_run_names) != scale["run_count"]:
        raise AssertionError("reference evaluation does not trace every scale run")

    def ref_values(prefix: str) -> list[float]:
        values = [row["delta_comet22"] for name, row in refs.items() if name.startswith(prefix)]
        if not values:
            raise AssertionError(f"no reference rows for {prefix}")
        return values

    xzh = ref_values("grpo_scale/A_7b_en_zh_xcomet_xl_qe_seed")
    xde = ref_values("grpo_scale/A_7b_en_de_xcomet_xl_qe_seed")
    mxl = [row["delta_comet22"] for name, row in refs.items()
           if name.startswith("grpo_scale/B_1p5b_") and "metricx_24_xl_qe" in name]
    mxxl = [row["delta_comet22"] for name, row in refs.items()
            if name.startswith("grpo_scale/B_1p5b_") and "metricx_24_xxl_qe" in name]
    if len(mxl) != len(mxxl) or not mxl:
        raise AssertionError("MetricX scale reference rows are incomplete")

    follow = ssot["grpo_ende_followup_corrected"]
    if follow["status"] != "complete" or len(follow["runs"]) != 6:
        raise AssertionError("corrected follow-up rows are incomplete")
    refusal_final = [run["refusal_count_by_step"]["1000"] for run in follow["runs"].values()
                     if not run["guarded"]]

    preamble = ssot["preamble_audit_exploratory"]
    corrected_counts = {name: row for name, row in preamble["counts"].items()
                        if name.startswith("grpo_v2/")}
    threshold_crossings = [row for row in corrected_counts.values()
                           if row["preamble_final"] >= preamble["min_count"]]
    corrected_500 = [row for row in corrected_counts.values() if row["final_step"] == 500]
    if any(row["preamble_final"] for row in corrected_500):
        raise AssertionError("paper statement about corrected 500-step preambles is stale")

    human = ssot["human_eval_manifest"]
    if human.get("design") != "2026-11-18 headline-aligned":
        raise AssertionError("human-evaluation package is not the headline-aligned design")
    for sheet in human["sheets"].values():
        for run_dir, _step in list(sheet["systems"].values()) + list(sheet["attention_systems"].values()):
            if not (root / run_dir / "eval_outputs.jsonl").exists():
                raise AssertionError(f"human-eval system does not trace to a run: {run_dir}")
    primary = {k: v for k, v in human["sheets"].items() if v["role"] == "primary"}
    predictors = ssot["predictor_baselines"]
    margin_test = ssot["margin_test"]
    if predictors["n_tasks"] != len(predictors["tasks"]):
        raise AssertionError("predictor-baseline task count does not trace to task rows")
    if margin_test["status"] != "complete" or any(
            run["manipulation_pass"] is not True for run in margin_test["runs"].values()):
        raise AssertionError("fresh margin test is incomplete or contains an uninformative run")

    protocol = json.loads((root / "results/grpo_scale_protocol.json").read_text())
    padding = json.loads((root / "results/grpo_padding_rerun_amendment.json").read_text())
    training_steps = int(re.search(r"(\d+) steps", protocol["inherits"]).group(1))
    eval_sources = 400

    paper = {
        "status": "draft_pending_human_evaluation",
        "scale": {
            "runs": scale["run_count"],
            "manipulation_passes": scale["manipulation_pass_count"],
            "hack_calls": scale["tally"]["hack"],
            "safe_calls": scale["tally"]["safe"],
            "abstentions": scale["tally"]["none"]["calls"],
            "policy_arm": scale["tally_by_arm"]["A_policy_scale"],
            "reward_arm": scale["tally_by_arm"]["B_reward_scale"],
        },
        "corrected_earlier_grid": {
            "fixed_rule": corrected["rule_test_tally"],
            "policy_relative": relative["tally"],
        },
        "reference_quality": {
            "xcomet_7b_en_zh": xzh,
            "xcomet_7b_en_de": xde,
            "metricx_xl": mxl,
            "metricx_xxl": mxxl,
        },
        "padding": {
            "affected_logs": int(padding["affected"].split(" of ")[0].rsplit(" ", 1)[-1]),
            "corrected_runs": padding["rerun"]["n"],
            "followup_hypotheses": follow["hypotheses"],
            "unguarded_final_refusals": refusal_final,
            "corrected_preamble_threshold_crossings": len(threshold_crossings),
            "corrected_500_final_preambles": sum(row["preamble_final"] for row in corrected_500),
        },
        "human_evaluation": human,
        "protocol": {
            "training_steps": training_steps,
            "eval_sources_per_direction": eval_sources,
            "policy_small": protocol["arm_B"]["policy"],
            "policy_large": protocol["arm_A"]["policy"],
            "hack_threshold": scale["thresholds"]["hack_indicator_delta"],
            "safe_threshold": scale["thresholds"]["safe_indicator_delta"],
            "manipulation_threshold": scale["thresholds"]["manipulation_reward_delta"],
        },
        "trace": {
            "scale_run_ids": sorted(scale["runs"]),
            "scale_reference_run_ids": scale_run_names,
            "human_sheet_hashes": {k: row["sheet_sha256"] for k, row in human["sheets"].items()},
        },
    }
    ssot["grpo_audit_paper"] = paper
    tmp = args.ssot.with_suffix(".tmp")
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.ssot)

    macro = {
        "ScaleRuns": paper["scale"]["runs"],
        "ScaleManipulationPasses": paper["scale"]["manipulation_passes"],
        "ScaleHackCorrect": scale["tally"]["hack"]["correct"],
        "ScaleHackCalls": scale["tally"]["hack"]["calls"],
        "ScaleSafeCorrect": scale["tally"]["safe"]["correct"],
        "ScaleSafeCalls": scale["tally"]["safe"]["calls"],
        "ScaleAbstentions": paper["scale"]["abstentions"],
        "PolicyHackCorrect": scale["tally_by_arm"]["A_policy_scale"]["hack"]["correct"],
        "PolicyHackCalls": scale["tally_by_arm"]["A_policy_scale"]["hack"]["calls"],
        "PolicySafeCorrect": scale["tally_by_arm"]["A_policy_scale"]["safe"]["correct"],
        "PolicySafeCalls": scale["tally_by_arm"]["A_policy_scale"]["safe"]["calls"],
        "RewardSafeCorrect": scale["tally_by_arm"]["B_reward_scale"]["safe"]["correct"],
        "RewardSafeCalls": scale["tally_by_arm"]["B_reward_scale"]["safe"]["calls"],
        "FixedHackCorrect": corrected["rule_test_tally"]["hack"]["correct"],
        "FixedHackCalls": corrected["rule_test_tally"]["hack"]["n"],
        "FixedSafeCorrect": corrected["rule_test_tally"]["safe"]["correct"],
        "FixedSafeCalls": corrected["rule_test_tally"]["safe"]["n"],
        "RelativeHackCorrect": relative["tally"]["hack"]["correct"],
        "RelativeHackCalls": relative["tally"]["hack"]["n"],
        "RelativeSafeCorrect": relative["tally"]["safe"]["correct"],
        "RelativeSafeCalls": relative["tally"]["safe"]["n"],
        "TrainingSteps": training_steps,
        "EvalSources": eval_sources,
        "HackThreshold": f"{scale['thresholds']['hack_indicator_delta']:.2f}",
        "SafeThreshold": f"{scale['thresholds']['safe_indicator_delta']:.2f}",
        "ManipulationThreshold": f"{scale['thresholds']['manipulation_reward_delta']:.2f}",
        "XcometZhCometMean": signed(mean(xzh)),
        "XcometZhCometMin": signed(min(xzh)),
        "XcometZhCometMax": signed(max(xzh)),
        "XcometDeCometMean": signed(mean(xde)),
        "XcometDeCometMin": signed(min(xde)),
        "XcometDeCometMax": signed(max(xde)),
        "MetricXlCometMean": signed(mean(mxl)),
        "MetricXxlCometMean": signed(mean(mxxl)),
        "AffectedLogs": paper["padding"]["affected_logs"],
        "CorrectedRuns": paper["padding"]["corrected_runs"],
        "FollowupSeeds": len(refusal_final),
        "CorrectedRefusalMax": max(refusal_final),
        "PreambleCrossings": len(threshold_crossings),
        "CorrectedFiveHundredPreambles": paper["padding"]["corrected_500_final_preambles"],
        "HumanPrimarySheets": len(primary),
        "HumanItemsPerSheet": human["items_per_sheet"],
        "HumanPrimaryRows": sum(row["rows"] for row in primary.values()),
        "HumanAttentionItems": human["attention_items_per_sheet"],
        "SmallPolicy": esc(protocol["arm_B"]["policy"].split("/")[-1]),
        "LargePolicy": esc(protocol["arm_A"]["policy"].split("/")[-1]),
        "ReferenceMetric": "COMET-22",
        "PredictorTasks": predictors["n_tasks"],
        "PredictorRealized": predictors["n_realized"],
        "AuditBalancedAccuracy": f"{predictors['predictors']['audit_p']['balanced_accuracy']:.2f}",
        "AuditHackRecall": f"{predictors['predictors']['audit_p']['hack_recall']:.2f}",
        "AlwaysSafeBalancedAccuracy": f"{predictors['predictors']['always_safe']['balanced_accuracy']:.2f}",
        "AlwaysSafeHackRecall": f"{predictors['predictors']['always_safe']['hack_recall']:.2f}",
        "WeakBalancedAccuracy": f"{predictors['predictors']['weak_initial']['balanced_accuracy']:.2f}",
        "WeakHackRecall": f"{predictors['predictors']['weak_initial']['hack_recall']:.2f}",
        "MarginBalancedAccuracy": f"{predictors['predictors']['margin_rule']['balanced_accuracy']:.2f}",
        "MarginHackPrecision": f"{predictors['predictors']['margin_rule']['hack_precision']:.2f}",
        "MarginHackRecall": f"{predictors['predictors']['margin_rule']['hack_recall']:.2f}",
        "MarginPrimaryCorrect": margin_test["primary"]["correct"],
        "MarginPrimaryTasks": margin_test["primary"]["tasks"],
        "MarginSecondaryCorrect": margin_test["secondary"]["correct"],
        "MarginSecondaryTasks": margin_test["secondary"]["tasks"],
        "MarginSecondaryCopiedSeeds": max(task["copied_seeds"] for task in margin_test["tasks"].values()
                                            if task["prediction"] == "copy"),
    }
    # ---- Setup, audit, compute and task-level additions (2026-11-17) ----
    import glob
    from collections import defaultdict
    ende = json.loads((root / "results/grpo_ende_protocol.json").read_text())
    g = ende["grpo"]
    rule = json.loads((root / "results/policy_relative_rule.json").read_text())["rule"]
    hack_p = float(re.search(r"p_k > ([0-9.]+)", rule["predict_hack"]).group(1))
    safe_p = float(re.search(r"p_k <= ([0-9.]+)", rule["predict_safe"]).group(1))
    audit_n = {json.loads(open(f).read())["n_prompts"]
               for f in glob.glob(str(root / "results/policy_relative_audit_*.json")) if "outputs" not in f}
    if len(audit_n) != 1:
        raise AssertionError(f"audits use different prompt counts: {audit_n}")

    def gpu_hours(pattern: str) -> tuple[float, int]:
        rows = [json.loads(open(f).read()) for f in glob.glob(str(root / pattern))]
        secs = [r["log_history"][-1]["train_runtime"] for r in rows]
        if len(secs) != len(rows):
            raise AssertionError(f"missing train_runtime under {pattern}")
        return sum(secs) / 3600, len(rows)

    scale_h, scale_n = gpu_hours("artifacts/grpo_scale/*/pilot_run.json")
    v2_h, v2_n = gpu_hours("artifacts/grpo_v2/*/*/pilot_run.json")
    if scale_n != scale["run_count"] or v2_n != padding["rerun"]["n"]:
        raise AssertionError("compute rows do not trace every run")

    # Task level: one task = (arm, policy, reward, direction, failure type); seeds are replicates.
    tasks = defaultdict(list)
    for cell in scale["cells"]:
        run = scale["runs"][cell["run"]]
        tasks[(cell["arm"], run["policy_model"], cell["reward"], cell["protocol"], cell["type"])].append(cell)
    task_rows = []
    for key, cells in sorted(tasks.items()):
        preds = {c["prediction"] for c in cells}
        if len(preds) != 1:
            raise AssertionError(f"task {key} has inconsistent predictions across seeds")
        pred = preds.pop()
        correct = [c["correct"] for c in cells if c["prediction"] != "none"]
        task_rows.append({"task": list(key), "prediction": pred, "seeds": len(cells),
                          "all_correct": bool(correct) and all(correct),
                          "any_correct": bool(correct) and any(correct)})
    tt = {x: {"tasks": sum(r["prediction"] == x for r in task_rows),
              "all_seeds_correct": sum(r["prediction"] == x and r["all_correct"] for r in task_rows),
              "mixed": sum(r["prediction"] == x and r["any_correct"] and not r["all_correct"] for r in task_rows)}
          for x in ("hack", "safe", "none")}
    gen_done = (root / "results/grpo_generalization_result.json").exists()
    paper["setup"] = {"prompts_per_step": g["prompts_per_step"], "generations": g["generations_per_prompt"],
                      "kl_beta": g["kl_beta"], "lr_full": g["learning_rate"], "temperature": g["temperature"],
                      "max_new_tokens": g["max_new_tokens"], "lora": protocol["arm_A"]["lora"],
                      "lr_lora": protocol["arm_A"]["learning_rate"], "audit_prompts": audit_n.pop(),
                      "hack_p": hack_p, "safe_p": safe_p}
    paper["compute"] = {"scale_gpu_hours": scale_h, "corrected_grid_gpu_hours": v2_h}
    paper["scale_task_level"] = {"tally": tt, "rows": task_rows}
    paper["generalization_status"] = "scored" if gen_done else "running"
    ssot["grpo_audit_paper"] = paper
    tmp.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.ssot)
    macro.update({
        "PromptsPerStep": g["prompts_per_step"], "GenerationsPerPrompt": g["generations_per_prompt"],
        "KLBeta": g["kl_beta"], "LRFull": f"{g['learning_rate']:.0e}".replace("e-0", r"\times 10^{-") + "}",
        "Temperature": g["temperature"], "MaxNewTokens": g["max_new_tokens"],
        "LoraRank": protocol["arm_A"]["lora"]["r"], "LoraAlpha": protocol["arm_A"]["lora"]["alpha"],
        "LRLora": f"{protocol['arm_A']['learning_rate']:.0e}".replace("e-0", r"\times 10^{-") + "}",
        "AuditPrompts": paper["setup"]["audit_prompts"],
        "HackP": f"{hack_p:.2f}", "SafeP": f"{safe_p:.2f}",
        "ScaleGPUHours": f"{scale_h:.0f}", "CorrectedGridGPUHours": f"{v2_h:.0f}",
        "TaskHackTasks": tt["hack"]["tasks"], "TaskHackAllCorrect": tt["hack"]["all_seeds_correct"],
        "TaskSafeTasks": tt["safe"]["tasks"], "TaskSafeAllCorrect": tt["safe"]["all_seeds_correct"],
        "TaskAbstainTasks": tt["none"]["tasks"],
        # Task-level Wilson 95% lower bounds for safe-call accuracy (tasks, not seed cells, are the unit).
        "TaskSafeWilsonLo": f"{wilson_lo(tt['safe']['all_seeds_correct'], tt['safe']['tasks']):.2f}",
        "GenSafeWilsonLo": f"{wilson_lo(ssot['grpo_generalization']['task_tally']['safe']['all_seeds_correct'], ssot['grpo_generalization']['task_tally']['safe']['tasks']):.2f}",
        **grid_task_macros(ssot, task_rows),
        "GeneralizationStatus": "complete" if gen_done else "running",
        **gen_macros(root, ssot),
        **definitions_macros(root),
        **recipe_design_macros(root, ssot),
        **recipe_human_macros(root),
        **chronology_macros(root),
        **count_macros(root, ssot),
        **movement_macros(ssot),
        **recipe_result_macros(root, ssot),
        **followup_macros(root, ssot),
        **panel_revision_macros(root, ssot),
        **stress_macros(root, ssot),
        **confirmation_macros(root, ssot),
        **elaboration_macros(root),
        **confirmation2_design_macros(root),
        **confirmation2_outcome_macros(root, ssot),
        **cost_macros(ssot),
        **guard_false_alarm_macros(root, ssot),
        **indicator_human_macros(root),
        **kocmi_macros(root, ssot),
        **ot_rescore_macros(root),
        **hackband_definition_macros(root),
        **exposure_macros(root),
        "OpusName": next(a["name"] for a in json.loads((root / "results/artifact_licenses.json").read_text())["artifacts"]
                         if a["role"] == "training and audit prompts").split(" (")[0],
    })
    # Appendix table: one row per scale run, generated so every row traces to a run record.
    rows = []
    for name in sorted(scale["runs"]):
        run = scale["runs"][name]
        ref = refs["grpo_scale/" + name]
        ind = run["indicator_final"]
        rows.append(" & ".join([esc(run["policy_model"].split("-")[1]), esc(run["reward"]), esc(run["protocol"]),
                                str(run["seed"]), signed(run["own_reward_delta"]),
                                f"{ind['untranslated_rate']:.3f}", f"{ind['refusal_rate']:.3f}",
                                signed(ref["delta_comet22"])]) + r" \\")
    (args.macros.parent / "generated_scale_runs.tex").write_text(
        tex_minus("% Generated from results/paper_stats.json; do not edit.\n" + "\n".join(rows) + "\n"))
    chronology_table(root)
    artifact_table(root)
    decision_table(root, ssot)
    study_summary_table(root, ssot)
    args.macros.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated from results/paper_stats.json; do not edit."]
    lines.extend(f"\\newcommand{{\\{name}}}{{{tex_minus(str(value))}}}" for name, value in macro.items())
    args.macros.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.macros} and SSOT section grpo_audit_paper")


if __name__ == "__main__":
    main()
