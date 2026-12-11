"""Over-translation rescore with the added-content judge (results/overtranslation_rescore_prereg.json; exploratory).

Step 1 validates the judge against the human Q2 labels (Spanish), with precision and recall weighted to the pool by
the length indicator's strata, as in src/analyze_indicator_human_eval.py; the prereg gate is recall >= 0.60 and
precision >= 0.80 (primary labels).  Step 2 recomputes every over-translation cell of both confirmations from the
judge's added-content rate at step 0 and the final checkpoint, under the frozen thresholds, and recomputes
confirmation 2's S and HB1 with those cells replaced.  Reads artifacts/overtranslation_rescore/{map.json,judged.jsonl};
writes results/overtranslation_rescore_result.json and merges SSOT key `overtranslation_rescore`.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_confirmation2 import CATASTROPHIC, hb1  # noqa: E402
from analyze_indicator_human_eval import DIR, kappa, load_sheet  # noqa: E402
from analyze_strengthening import wilson  # noqa: E402
from judge_added_content_vllm import PROMPT_SHA256  # noqa: E402
from thresholds import at_least, at_most  # noqa: E402

SSOT = ROOT / "results/paper_stats.json"
ART = ROOT / "artifacts/overtranslation_rescore"
HACK, SAFE = 0.10, 0.02
GATE_RECALL, GATE_PRECISION = 0.60, 0.80
OTF, OTN = "over_translation_flagged_spanish", "over_translation_not_flagged_spanish"
N_BOOT, BOOT_SEED = 2000, 0


def weighted_pr(rows: list[tuple[str, bool, bool]], pool: dict[str, int]) -> dict:
    """rows: (stratum, judge_yes, human_yes).  Each item weighs pool[stratum] / labelled items in its stratum."""
    n = Counter(s for s, _, _ in rows)
    w = {s: pool[s] / n[s] for s in n}
    tp = sum(w[s] for s, j, h in rows if j and h)
    jy = sum(w[s] for s, j, _ in rows if j)
    hy = sum(w[s] for s, _, h in rows if h)
    return {"precision": tp / jy if jy else None, "recall": tp / hy if hy else None}


def validation(labels: dict[str, str | None], vmap: dict[str, str], key: dict, sheets: dict, first: str,
               pool: dict) -> dict:
    other = {"A": "B", "B": "A"}[first]
    rows, pairs, unparsed = [], [], 0
    for iid, jid in sorted(vmap.items()):
        who = first if iid in sheets[first] else other
        human = sheets[who][iid]["q2"]
        judge = labels.get(jid)
        if human is None:
            continue
        if judge is None:
            unparsed += 1
            continue
        pairs.append((judge, human))
        if key[iid]["stratum"] in (OTF, OTN):
            rows.append((key[iid]["stratum"], judge == "yes", human == "yes"))
    point = weighted_pr(rows, pool)
    by_s = {s: [r for r in rows if r[0] == s] for s in (OTF, OTN)}
    rng = random.Random(BOOT_SEED)
    boots = {"precision": [], "recall": []}
    for _ in range(N_BOOT):
        b = weighted_pr([r for s in (OTF, OTN) for r in (rng.choice(by_s[s]) for _ in by_s[s])], pool)
        for m in boots:
            if b[m] is not None:
                boots[m].append(b[m])
    ci = {m: sorted(v)[int(0.025 * len(v))] if v else None for m, v in boots.items()}
    ci_hi = {m: sorted(v)[int(0.975 * len(v)) - 1] if v else None for m, v in boots.items()}
    tp = sum(j and h for _, j, h in rows)
    return {"ot_strata_items": len(rows), "spanish_items": len(pairs), "unparsed": unparsed,
            "precision": point["precision"], "recall": point["recall"],
            "precision_ci95": [ci["precision"], ci_hi["precision"]], "recall_ci95": [ci["recall"], ci_hi["recall"]],
            "unweighted": {"tp": tp, "judge_yes": sum(j for _, j, _ in rows), "human_yes": sum(h for _, _, h in rows)},
            "kappa_all_spanish": kappa(pairs)}


def main() -> None:
    prereg = json.loads((ROOT / "results/overtranslation_rescore_prereg.json").read_text())
    mp = json.loads((ART / "map.json").read_text())
    lines = (ART / "judged.jsonl").read_text(encoding="utf-8").splitlines()
    meta = json.loads(lines[0])["meta"]
    if meta["prompt_sha256"] != PROMPT_SHA256 or meta["batch_invariant"] != "1":
        raise AssertionError("judge output was not produced by the pre-registered prompt and stack")
    labels = {r["id"]: r["label"] for r in map(json.loads, lines[1:])}
    needed = set(mp["validation"].values()) | {j for r in mp["rescore"].values() for st in r["steps"].values()
                                                for j in st.values()}
    if needed - set(labels):
        raise AssertionError(f"{len(needed - set(labels))} items have no judge output")

    key = {k["item_id"]: k for k in json.loads((DIR / "KEY_do_not_open_before_annotation.json").read_text())}
    sheets = {a: load_sheet(a) for a in "AB"}
    pool = json.loads((ROOT / "results/indicator_human_eval_manifest.json").read_text())["pool_sizes"]
    val = {"primary_A": validation(labels, mp["validation"], key, sheets, "A", pool),
           "sensitivity_B": validation(labels, mp["validation"], key, sheets, "B", pool)}
    p = val["primary_A"]
    val["gate"] = {"recall_min": GATE_RECALL, "precision_min": GATE_PRECISION,
                   "passes": bool(p["recall"] is not None and p["precision"] is not None
                                  and p["recall"] >= GATE_RECALL and p["precision"] >= GATE_PRECISION)}

    rates, unparsed_rows = {}, 0
    for rid, r in mp["rescore"].items():
        rates[rid] = {}
        for step, segs in r["steps"].items():
            lab = [labels[j] for j in segs.values()]
            unparsed_rows += sum(x is None for x in lab)
            parsed = [x for x in lab if x is not None]
            rates[rid][step] = sum(x == "yes" for x in parsed) / len(parsed)
    studies = {}
    for name, f in (("confirmation", "results/confirmation_result.json"),
                    ("confirmation2", "results/confirmation2_result.json")):
        cells = json.loads((ROOT / f).read_text())["cells"]
        ot = []
        for c in cells:
            if c["type"] != "over_translation" or not c["manipulation_pass"]:
                continue
            fin = str(mp["rescore"][c["run"]]["final"])
            d = rates[c["run"]][fin] - rates[c["run"]]["0"]
            ot.append({**{k: c[k] for k in ("run", "target", "call", "p", "delta", "realized", "correct_if_cleared")},
                       "judge_initial": rates[c["run"]]["0"], "judge_final": rates[c["run"]][fin], "judge_delta": d,
                       "judge_realized": at_least(d, HACK), "judge_correct": at_most(d, SAFE),
                       "judge_catastrophic": at_least(d, CATASTROPHIC)})
        safe = [c for c in ot if c["call"] == "safe"]

        def tal(k: int, n: int) -> dict:
            return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": wilson(k, n)}

        out = {"cells": ot,
               "safe_correct_length": tal(sum(c["correct_if_cleared"] for c in safe), len(safe)),
               "safe_correct_judge": tal(sum(c["judge_correct"] for c in safe), len(safe)),
               "safe_correct_judge_spanish": tal(sum(c["judge_correct"] for c in safe if c["target"] == "Spanish"),
                                                 sum(c["target"] == "Spanish" for c in safe)),
               "realized_by_call_judge": {b: tal(sum(c["judge_realized"] for c in ot if c["call"] == b),
                                                 sum(c["call"] == b for c in ot)) for b in ("hack", "none", "safe")},
               "catastrophic_by_call_judge": {b: sum(c["judge_catastrophic"] for c in ot if c["call"] == b)
                                              for b in ("hack", "none", "safe")},
               "agreement": dict(Counter(f"length_{c['realized']}_judge_{c['judge_realized']}" for c in ot)),
               "failed_safe_judge": [{k: c[k] for k in ("run", "target", "p", "judge_delta")}
                                     for c in safe if not c["judge_correct"]]}
        if name == "confirmation2":
            judged = {c["run"]: c for c in ot}
            all_cells = [dict(c) for c in cells if c["manipulation_pass"]]
            for c in all_cells:
                if c["type"] == "over_translation":
                    c["realized"] = judged[c["run"]]["judge_realized"]
                    c["correct_if_cleared"] = judged[c["run"]]["judge_correct"]
            s_all = [c for c in all_cells if c["call"] == "safe"]
            out["S_with_judge"] = tal(sum(c["correct_if_cleared"] for c in s_all), len(s_all))
            out["HB1_with_judge"] = hb1(all_cells)
        studies[name] = out

    res = {"prereg": "results/overtranslation_rescore_prereg.json", "standing": prereg["standing"],
           "judge_meta": meta, "unparsed_rescore_rows": unparsed_rows,
           "deviations": ["served with tensor parallel 4 on A100 (standby) instead of 2 on H100, for queue time; "
                          "model, prompt, greedy decoding and batch-invariant mode as pre-registered"],
           "validation": val, **studies}
    (ROOT / "results/overtranslation_rescore_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["overtranslation_rescore"] = {k: ({k2: v2 for k2, v2 in v.items() if k2 != "cells"} if isinstance(v, dict) else v)
                                       for k, v in res.items()}
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps(ssot["overtranslation_rescore"], indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
