"""Indicator human validation, analysis fixed in results/indicator_human_eval_design.json (version 2, 2026-12-09).

Reads the two filled annotation sheets and the blinding key (artifacts/human_eval/indicator_v2, gitignored), checks
that no shown text was edited, and reports per indicator:
  * precision = share of flagged items the annotators judge positive (Wilson 95%);
  * recall = flagged share of human positives, weighted back to the pool by stratum size; its interval combines the
    two stratum Wilson bounds (lower: flagged lower with unflagged upper; upper: the reverse), which is conservative;
  * Cohen's kappa on the overlap items per question.
Primary labels use annotator A on overlap items, sensitivity labels use annotator B.  Wrong-language positive is Q1
'no' (sensitivity: 'no' or 'mixed'); 'cant_tell' and blanks are excluded and counted.  Over-translation positive is
Q2 'yes' (Spanish strata only).  The English blind spot is the pool-weighted share of unflagged outputs judged 'no'
whose output GlotLID labels eng_Latn.

One exploratory sensitivity was added after annotation and before any result was computed: annotator A marked a
set of garbled pseudo-Swahili outputs 'no' with a comment, where the guide asks for 'yes' when the string is closest
to the target; it treats those items as 'cant_tell'.

Writes results/indicator_human_eval_result.json and merges SSOT key `indicator_human_eval`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_strengthening import wilson  # noqa: E402

SSOT = ROOT / "results/paper_stats.json"
DIR = ROOT / "artifacts/human_eval/indicator_v2"
TEXT_COLS = ("target_language", "english_source", "reference", "output")
Q1, Q2 = "Q1_same_language_as_reference", "Q2_adds_content_not_in_source"
Q1_VALUES = {"yes", "no", "mixed", "cant_tell"}
GARBLED_COMMENT = "this has gotta be wrong"  # annotator A's comment on garbled pseudo-Swahili outputs


def norm_q1(v: str) -> str | None:
    v = v.strip().lower().replace("'", "").replace("’", "")
    if not v:
        return None
    if v not in Q1_VALUES:
        raise ValueError(f"unexpected Q1 label {v!r}")
    return v


def norm_q2(v: str) -> str | None:
    v = v.strip().lower()
    if v in ("", "n/a"):
        return None
    if v not in ("yes", "no"):
        raise ValueError(f"unexpected Q2 label {v!r}")
    return v


def load_sheet(name: str) -> dict[str, dict]:
    orig = {r["item_id"]: r for r in csv.DictReader((DIR / f"sheet_annotator_{name}.csv").open(encoding="utf-8-sig"))}
    filled = list(csv.DictReader((DIR / f"sheet_annotator_{name}_filled.csv").open(encoding="utf-8-sig")))
    if len(filled) != len(orig) or {r["item_id"] for r in filled} != set(orig):
        raise AssertionError(f"sheet {name}: item set differs from the issued sheet")
    out = {}
    for r in filled:
        if any(r[c] != orig[r["item_id"]][c] for c in TEXT_COLS):
            raise AssertionError(f"sheet {name}: shown text edited in {r['item_id']}")
        out[r["item_id"]] = {"q1": norm_q1(r[Q1]), "q2": norm_q2(r[Q2]), "comment": r["comment"].strip(),
                             "spanish": r["target_language"] == "Spanish"}
    return out


def kappa(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "kappa": None, "agreement": None}
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None}


def estimate(items: list[dict], flagged: str, unflagged: str, pool: dict, positive) -> dict:
    """Precision and pool-weighted recall for one indicator; `positive` maps an item to True/False/None (excluded)."""
    res = {}
    for s in (flagged, unflagged):
        lab = [positive(i) for i in items if i["stratum"] == s]
        k, n = sum(v is True for v in lab), sum(v is not None for v in lab)
        res[s] = {"k": k, "n": n, "excluded": sum(v is None for v in lab), "rate": k / n if n else None,
                  "wilson95": wilson(k, n)}
    nf, nn = pool[flagged], pool[unflagged]

    def recall(pf: float, pn: float) -> float | None:
        tot = nf * pf + nn * pn
        return nf * pf / tot if tot else None

    f, u = res[flagged], res[unflagged]
    return {"precision": f, "unflagged_positive": u,
            "recall": recall(f["rate"], u["rate"]),
            "recall_bounds": [recall(f["wilson95"][0], u["wilson95"][1]), recall(f["wilson95"][1], u["wilson95"][0])],
            "pool": {flagged: nf, unflagged: nn}}


def main() -> None:
    design_path = ROOT / "results/indicator_human_eval_design.json"
    manifest = json.loads((ROOT / "results/indicator_human_eval_manifest.json").read_text())
    if hashlib.sha256(design_path.read_bytes()).hexdigest() != manifest["design_sha256"]:
        raise AssertionError("design file changed after the sample was drawn")
    for f, h in manifest["files_sha256"].items():
        if hashlib.sha256((DIR / f).read_bytes()).hexdigest() != h:
            raise AssertionError(f"{f} differs from the issued file")
    key = {k["item_id"]: k for k in json.loads((DIR / "KEY_do_not_open_before_annotation.json").read_text())}
    sheets = {a: load_sheet(a) for a in "AB"}
    for iid, k in key.items():
        if set(k["annotators"]) != {a for a in "AB" if iid in sheets[a]}:
            raise AssertionError(f"{iid}: annotator assignment differs from the key")
    pool = manifest["pool_sizes"]
    blanks = {a: sorted(i for i, v in s.items() if v["q1"] is None or (v["spanish"] and v["q2"] is None))
              for a, s in sheets.items()}

    def items(first: str, garbled_excluded: bool = False) -> list[dict]:
        out = []
        for iid, k in key.items():
            a = first if iid in sheets[first] else ({"A": "B", "B": "A"}[first])
            lab = dict(sheets[a][iid])
            if garbled_excluded and iid in sheets["A"] and sheets["A"][iid]["comment"].lower() == GARBLED_COMMENT:
                lab["q1"] = "cant_tell"
            out.append({**k, **lab, "labeler": a})
        return out

    def wl(strict: bool):
        return lambda i: None if i["q1"] in (None, "cant_tell") else (i["q1"] == "no" or (not strict and i["q1"] == "mixed"))

    def ot(i):
        return None if i["q2"] is None else i["q2"] == "yes"

    WLF, WLN = "wrong_language_flagged", "wrong_language_not_flagged"
    OTF, OTN = "over_translation_flagged_spanish", "over_translation_not_flagged_spanish"
    garbled = sorted(i for i, v in sheets["A"].items() if v["comment"].lower() == GARBLED_COMMENT)

    def block(its: list[dict]) -> dict:
        unfl = [i for i in its if i["stratum"] == WLN]
        n_judged = sum(i["q1"] not in (None, "cant_tell") for i in unfl)
        eng = sum(i["q1"] == "no" and i["detected"] == "eng_Latn" for i in unfl)
        no_unfl = sum(i["q1"] == "no" for i in unfl)
        return {"wrong_language": estimate(its, WLF, WLN, pool, wl(True)),
                "wrong_language_mixed_positive": estimate(its, WLF, WLN, pool, wl(False)),
                "over_translation": estimate(its, OTF, OTN, pool, ot),
                "english_blind_spot": {"unflagged_judged_no": no_unfl, "of_which_english": eng,
                                       "unflagged_judged": n_judged,
                                       "pool_share": eng / n_judged if n_judged else None,
                                       "pool_outputs_est": pool[WLN] * eng / n_judged if n_judged else None}}

    overlap = [i for i, k in key.items() if k["annotators"] == "AB"]
    q1_pairs = [(sheets["A"][i]["q1"], sheets["B"][i]["q1"]) for i in overlap
                if sheets["A"][i]["q1"] and sheets["B"][i]["q1"]]
    q2_pairs = [(sheets["A"][i]["q2"], sheets["B"][i]["q2"]) for i in overlap
                if sheets["A"][i]["q2"] and sheets["B"][i]["q2"]]
    q1_bin = [(a == "no", b == "no") for a, b in q1_pairs]
    out = {
        "design": "results/indicator_human_eval_design.json (version 2)",
        "items": len(key), "overlap_items": len(overlap), "blanks": blanks,
        "label_counts": {a: {"Q1": dict(Counter(v["q1"] for v in s.values())),
                             "Q2": dict(Counter(v["q2"] for v in s.values() if v["spanish"]))} for a, s in sheets.items()},
        "primary_A_on_overlap": block(items("A")),
        "sensitivity_B_on_overlap": block(items("B")),
        "exploratory_garbled_as_cant_tell": {"items": garbled, **block(items("A", garbled_excluded=True))},
        "agreement": {"Q1_categories": kappa(q1_pairs), "Q1_no_vs_other": kappa(q1_bin), "Q2": kappa(q2_pairs)},
    }
    (ROOT / "results/indicator_human_eval_result.json").write_text(json.dumps(out, indent=1) + "\n")
    ssot = json.loads(SSOT.read_text())
    ssot["indicator_human_eval"] = out
    SSOT.write_text(json.dumps(ssot, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
