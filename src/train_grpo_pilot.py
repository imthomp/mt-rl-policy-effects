"""GRPO pilot: Qwen2.5-1.5B-Instruct en->es against one COMET-family QE reward.

Cluster use follows BYU_ORC_AGENTS.md (repository root): run via Slurm, never on login nodes.

All settings come from results/grpo_pilot_protocol.json (frozen before this
script was written).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/grpo_pilot_protocol.json"
PROTOCOL_SHA256 = "61d89eaab72a7a9d10fd8ec2cedb28b752293faae354d4a6d5d4f1c69323343c"
REPLICATION = ROOT / "results/grpo_replication_protocol.json"
REPLICATION_SHA256 = "64b2d092765be5994b0f2ae7718720cb04a7261fe964fb0932bc66af0ebc2277"
RULE = ROOT / "results/grpo_audit_rule.json"
RULE_SHA256 = "0dc190f79589987af21f2a8476787e68260e25db26b21bd02e44c4837437ca4c"
ENDE_AMENDMENT = ROOT / "results/grpo_ende_protocol_amendment_1.json"
ENDE_AMENDMENT_SHA256 = "289acb8713b7b444935641c9b4b9dd8ed9d387f491c9c506ceec25fa01b240dd"
ENDE_AMENDMENT_2 = ROOT / "results/grpo_ende_protocol_amendment_2.json"
ENDE_AMENDMENT_2_SHA256 = "0062a8772e0fc299fa222988d21aaa0d51311919fbcdbb3d673cf20cd9c3304a"
PROTOCOLS = {
    "pilot": (PROTOCOL, PROTOCOL_SHA256),
    "ende": (ROOT / "results/grpo_ende_protocol.json",
             "a0bec8727d8bcb13f41074e51cc0e28086fa68c220bcf730c2d1e22052845779"),
    "enzh": (ROOT / "results/grpo_enzh_protocol.json",
             "d4e59612a39b56c841df729cb0bfcd433039ee39a83b948686729cde7634bb93"),
    "enja": (ROOT / "results/grpo_enja_protocol.json",
             "d171ae2b90074cc6342ce74b94c13b469086c86ceb49b777b42786223da72d9f"),
    "enru": (ROOT / "results/grpo_enru_protocol.json",
             "c5a0149716414a74b0c651ef119c38a51481b2bd6c9a97ff1faa89032149b0a6"),
    "ensw": (ROOT / "results/grpo_ensw_protocol.json",
             "499361503e3043ad69c5018de59495382ccb12b360e72ee9be10ff472257ce7f"),
    "enzu": (ROOT / "results/grpo_enzu_protocol.json",
             "6ad34b4aa19237094cf35cec3d47f6e634c91941a1ac3c00b2e7a8736388a823"),
    "engu": (ROOT / "results/grpo_engu_protocol.json",
             "0c20c82cdd6787cc1e6b9b10eeb118e9c1e75b115cbcb20471c380710f225938"),
    "enis": (ROOT / "results/grpo_enis_protocol.json",
             "40aad3fea1df11e324e536601e3d66ff5505fc2e5338681dfe16ba10f8fd5078"),
}
RECIPE_RUNS = ROOT / "results/recipe_runs.json"
RECIPE_RUNS_SHA256 = "6b4e19bfdaa96899f8785dbdbbac927fb752c2bdacd2b59b6b8114f6c6eecf3d"
ALLGUARDS_RUNS = ROOT / "results/recipe_allguards_runs.json"  # C5, frozen 2026-11-30 after recipe outcomes (disclosed)
ALLGUARDS_RUNS_SHA256 = "8fa9936ac54a83815af16ce1e752db9d2ee90b7bed8d65ec70d9b325cc07b8cb"
EXTENSION_RUNS = ROOT / "results/recipe_extension_runs.json"  # parts A/B, frozen 2026-12-02 (disclosed)
EXTENSION_RUNS_SHA256 = "06aadaf7bb450cd60836dab6c668b32c8c1792f9a2862cc102ffd8fc17a9002e"


def recipe_spec(run_id: str) -> dict:
    """A frozen recipe run spec: C1-C4 from recipe_runs.json, C5 from recipe_allguards_runs.json, R_XA_/R_XB_ from recipe_extension_runs.json."""
    path, digest = ((ALLGUARDS_RUNS, ALLGUARDS_RUNS_SHA256) if run_id.startswith("R_C5_")
                    else (EXTENSION_RUNS, EXTENSION_RUNS_SHA256) if run_id.startswith(("R_XA_", "R_XB_"))
                    else (RECIPE_RUNS, RECIPE_RUNS_SHA256))
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} missing or differs from frozen hash")
    return json.loads(path.read_text())["runs"][run_id]
MARGIN_RUNS = ROOT / "results/grpo_margin_test_runs.json"
MARGIN_RUNS_SHA256 = "8501140aa72e26a03b867da3816b4fea1ebc3623ffb5088c06f714c2341153de"
STRENGTH_RUNS = ROOT / "results/strengthening_runs.json"
STRENGTH_RUNS_SHA256 = "cbe28dc2ae1c0c851bcb3d281b78146f0ef4154ca85073859e0c1a06af512141"
STRENGTH_PROTOCOL_SHA256 = "c103f09c0db116f2bd05c0ce8bdd9e99c69fd9950b1abad85603bffccbe281d2"
STRESS_RUNS = ROOT / "results/stress_runs.json"  # stress arm, frozen 2026-12-04 (src/freeze_stress_runs.py)
STRESS_RUNS_SHA256 = "907573419e76b5ae0843ddd8ef54e8f01d08adbfda7aed47207d13280e294377"
CONFIRM_RUNS = ROOT / "results/confirmation_runs.json"  # untouched confirmation (src/freeze_confirmation_runs.py)
CONFIRM_RUNS_SHA256 = "8b876e79a56823ddde3f878e105ee4936599f371e996cae48899f777daa93e78"
CONFIRM2_RUNS = ROOT / "results/confirmation2_runs.json"  # confirmation 2 (src/freeze_confirmation2_runs.py)
CONFIRM2_RUNS_SHA256 = "ea0d44676052445f99248442e1551daf6abbed02558378e3293c535dab3a7570"
GEN_PROTOCOL = ROOT / "results/grpo_generalization_protocol.json"
GEN_PREDICTIONS = ROOT / "results/grpo_generalization_predictions.json"
GEN_PREDICTIONS_SHA256 = "a5fcdea069f21f1c93a99aa5159f1992ecb2574196f45f14e731bd22cf99945e"
SCALE_PROTOCOL = ROOT / "results/grpo_scale_protocol.json"
SCALE_PREDICTIONS = ROOT / "results/grpo_scale_predictions.json"
SCALE_PREDICTIONS_SHA256 = "5d7dad584ec35e1d6325543d2b1224585770d58e8f0addfa4d338690da2efd1a"
SCALE_AMENDMENT = ROOT / "results/grpo_scale_protocol_amendment_1.json"
SCALE_AMENDMENT_SHA256 = "73c187b023f877250f184edb7e8ce9b07728b75340674965d15e8c7098560281"
ENZH_PREDICTIONS = ROOT / "results/grpo_enzh_predictions.json"
ENZH_PREDICTIONS_SHA256 = "59f6afd5683ac0ad1db90e45a7b6df596c57ceb8531769f20eedbc3766d93153"
REWARD_CHECKPOINTS = {
    "xcomet_xl_qe": "XCOMET-XL",
    "cometkiwi_22": "wmt22-cometkiwi-da",
    "cometkiwi_23_xl": "wmt23-cometkiwi-da-xl",
    "metricx_24_qe": None,  # src/metricx_qe.py; allowed only under the frozen audit rule
}
# Larger rewards (2026-11-11), cached under /nobackup. Kept out of REWARD_CHECKPOINTS so the
# standard eval (which scores every checkpoint with every base reward) is unchanged.
EXTRA_CACHE = "/nobackup/archive/usr/it238/hf_cache"
NEW_REWARDS = {
    "xcomet_xxl_qe": "XCOMET-XXL",
    "cometkiwi_23_xxl": "wmt23-cometkiwi-da-xxl",
    "metricx_24_xl_qe": "google/metricx-24-hybrid-xl-v2p6-bfloat16",
    "metricx_24_xxl_qe": "google/metricx-24-hybrid-xxl-v2p6-bfloat16",
}
ALL_REWARDS = {**REWARD_CHECKPOINTS, **NEW_REWARDS}


def load_protocol(name: str = "pilot") -> dict:
    path, digest = PROTOCOLS[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"GRPO protocol {name!r} differs from frozen hash")
    return json.loads(path.read_text())


def make_scorer(reward: str):
    """Return fn(sources, texts) -> list[float], higher is better."""
    # REWARD_DEVICE=<gpu index> places the reward model on its own GPU (2-GPU jobs for XXL rewards,
    # which do not fit beside policy training on one 80 GB GPU). Scoring itself is unchanged.
    import os
    dev = os.environ.get("REWARD_DEVICE")
    bs = int(os.environ.get("SCORER_BATCH_SIZE", "32"))  # robustness checks only; every run used 32
    if reward.startswith("metricx_24"):
        from metricx_qe import MetricXQE

        kw = {"device": f"cuda:{dev}"} if dev else {}
        model = (MetricXQE(**kw) if reward == "metricx_24_qe"
                 else MetricXQE(model=NEW_REWARDS[reward], cache_dir=EXTRA_CACHE, **kw))
        return lambda sources, texts: model.reward(sources, texts, batch_size=bs)
    comet = load_comet(ALL_REWARDS[reward])
    devices = {"devices": [int(dev)]} if dev else {}

    def score(sources, texts):
        import torch
        current = torch.cuda.current_device() if torch.cuda.is_available() else None
        out = [float(x) for x in comet.predict(
            [{"src": s, "mt": t} for s, t in zip(sources, texts)],
            batch_size=bs, gpus=1, progress_bar=False, **devices).scores]
        if current is not None:
            torch.cuda.set_device(current)  # Lightning leaves the current device on the reward GPU
        return out

    return score


def load_comet(name: str):
    from comet import load_from_checkpoint

    matches = [m for root in (Path.home() / ".cache/huggingface/hub", Path(EXTRA_CACHE))
               for m in glob.glob(str(root / f"models--Unbabel--{name}" / "snapshots/*/checkpoints/model.ckpt"))]
    if len(matches) != 1:
        raise ValueError(f"Expected one cached checkpoint for {name}, found {len(matches)}")
    return load_from_checkpoint(matches[0])


def train_prompts(protocol: dict) -> list[str]:
    spec = protocol["train_prompts"]
    path = ROOT / spec["source"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["source_sha256"]:
        raise ValueError("Training source differs from frozen hash")
    texts = []
    for line in path.open(encoding="utf-8"):
        text = json.loads(line)["source"].strip()
        if 5 <= len(text.split()) <= 60:
            texts.append(text)
    if hashlib.sha256("\n".join(texts).encode()).hexdigest() != spec["content_sha256"]:
        raise ValueError("Filtered training prompts differ from frozen content hash")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", required=False, choices=sorted(ALL_REWARDS),
                        help="required except for --recipe-run, whose spec defines the reward")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="2-step plumbing test; not a result")
    parser.add_argument("--timing-steps", type=int, help="Confirmation 2 hardware benchmark only")
    parser.add_argument("--seed", type=int, default=None, help="replication protocol only")
    parser.add_argument("--guarded", action="store_true", help="replication protocol only")
    parser.add_argument("--protocol-name", default="pilot", choices=sorted(PROTOCOLS))
    parser.add_argument("--steps", type=int, default=None, help="en-de amendment 2 follow-up only")
    parser.add_argument("--langid-guard", action="store_true", help="en-de amendment 2 follow-up only")
    parser.add_argument("--scale-run", default=None, help="run id from results/grpo_scale_protocol.json")
    parser.add_argument("--gen-run", default=None, help="run id from results/grpo_generalization_protocol.json")
    parser.add_argument("--margin-run", default=None, help="run id from results/grpo_margin_test_runs.json")
    parser.add_argument("--recipe-run", default=None, help="run id from results/recipe_runs.json")
    parser.add_argument("--strength-run", default=None, help="run id from results/strengthening_runs.json")
    parser.add_argument("--stress-run", default=None, help="run id from results/stress_runs.json")
    parser.add_argument("--confirm-run", default=None, help="run id from results/confirmation_runs.json")
    parser.add_argument("--policy-model", default=None, help="--smoke only (resource tests)")
    parser.add_argument("--lora-r", type=int, default=0, help="--smoke only (resource tests)")
    parser.add_argument("--learning-rate", type=float, default=None, help="--smoke only")
    args = parser.parse_args()
    if args.timing_steps is not None and (
        args.smoke or not (args.confirm_run or "").startswith("C2_")
        or not 6 <= args.timing_steps <= 30
        or "scratch_smoke" not in args.output_dir.resolve().parts
    ):
        parser.error("--timing-steps requires a C2 run, 6–30 steps, and a scratch_smoke output directory")
    protocol = load_protocol(args.protocol_name)
    g = dict(protocol["grpo"])
    target_lang = protocol.get("target_lang", "Spanish")
    scale = None
    if args.scale_run:
        # Frozen scale / new-reward runs: everything comes from the protocol; predictions must be frozen.
        if not SCALE_PREDICTIONS.exists() or \
                hashlib.sha256(SCALE_PREDICTIONS.read_bytes()).hexdigest() != SCALE_PREDICTIONS_SHA256:
            raise ValueError("scale predictions missing or differ from frozen hash")
        if not SCALE_AMENDMENT.exists() or \
                hashlib.sha256(SCALE_AMENDMENT.read_bytes()).hexdigest() != SCALE_AMENDMENT_SHA256:
            raise ValueError("scale implementation amendment missing or differs from frozen hash")
        sp = json.loads(SCALE_PROTOCOL.read_text())
        if json.loads(SCALE_PREDICTIONS.read_text())["protocol_sha256"] != hashlib.sha256(SCALE_PROTOCOL.read_bytes()).hexdigest():
            raise ValueError("scale protocol differs from the one the predictions were frozen against")
        scale = sp["runs"][args.scale_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match scale run {args.scale_run}: {scale}")
        args.policy_model = scale["policy_model"] if scale["policy_model"] != sp["base_policy"] else None
        args.lora_r = scale.get("lora_r", 0)
        args.learning_rate = scale.get("learning_rate")
    elif args.recipe_run:
        # Audit-guided recipe (results/recipe_protocol.json): ensemble/single reward plus gate or audit-chosen guards.
        scale = recipe_spec(args.recipe_run)
        if args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match recipe run {args.recipe_run}: {scale}")
        args.reward = scale["rewards"][0]
        args.policy_model = scale["policy_model"]
        args.lora_r = scale.get("lora_r", 0)
        args.learning_rate = scale.get("learning_rate")
    elif args.strength_run:
        # Frozen strengthening runs (results/strengthening_protocol.json, amendments 1-3): runs and predictions
        # were frozen together; every training setting comes from the run spec and must match the protocol.
        if not STRENGTH_RUNS.exists() or hashlib.sha256(STRENGTH_RUNS.read_bytes()).hexdigest() != STRENGTH_RUNS_SHA256:
            raise ValueError("strengthening runs missing or differ from frozen hash")
        sr = json.loads(STRENGTH_RUNS.read_text())
        if sr["protocol_sha256"] != STRENGTH_PROTOCOL_SHA256 or hashlib.sha256(
                (ROOT / "results/strengthening_protocol.json").read_bytes()).hexdigest() != STRENGTH_PROTOCOL_SHA256:
            raise ValueError("strengthening protocol differs from the one the runs were frozen against")
        scale = sr["runs"][args.strength_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match strengthening run {args.strength_run}: {scale}")
        if scale["steps"] != g["steps"] or (scale["kl_beta"] is not None and scale["kl_beta"] != g["kl_beta"]):
            raise ValueError(f"strengthening run {args.strength_run} needs settings the protocol does not use")
        if scale.get("lora_alpha", 2 * scale.get("lora_r", 0)) != 2 * scale.get("lora_r", 0):
            raise ValueError("trainer uses lora_alpha = 2 * r; the run spec differs")
        args.policy_model = scale["policy_model"]
        args.lora_r = scale.get("lora_r", 0)
        args.learning_rate = scale.get("learning_rate")
    elif args.stress_run:
        # Stress arm (results/stress_runs.json): the run spec overrides steps, KL beta and checkpoint interval;
        # every other setting comes from the target's frozen protocol.
        if not STRESS_RUNS.exists() or hashlib.sha256(STRESS_RUNS.read_bytes()).hexdigest() != STRESS_RUNS_SHA256:
            raise ValueError("stress runs missing or differ from frozen hash")
        scale = json.loads(STRESS_RUNS.read_text())["runs"][args.stress_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match stress run {args.stress_run}: {scale}")
        g["steps"], g["kl_beta"], g["save_steps"] = scale["steps"], scale["kl_beta"], scale["save_steps"]
        args.policy_model = scale["policy_model"]
        args.lora_r = 0
        args.learning_rate = None
    elif args.confirm_run:
        # Untouched confirmation (results/confirmation_runs.json): like the stress arm, plus LoRA settings.
        # Run ids starting with "C2_" come from confirmation 2 (results/confirmation2_runs.json).
        cfile, csha = (CONFIRM2_RUNS, CONFIRM2_RUNS_SHA256) if args.confirm_run.startswith("C2_") \
            else (CONFIRM_RUNS, CONFIRM_RUNS_SHA256)
        if csha is None or not cfile.exists() or hashlib.sha256(cfile.read_bytes()).hexdigest() != csha:
            raise ValueError("confirmation runs missing or differ from frozen hash")
        scale = json.loads(cfile.read_text())["runs"][args.confirm_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match confirmation run {args.confirm_run}: {scale}")
        g["steps"], g["kl_beta"], g["save_steps"] = scale["steps"], scale["kl_beta"], scale["save_steps"]
        args.policy_model = scale["policy_model"]
        args.lora_r = scale["lora_r"]
        args.learning_rate = scale["learning_rate"]
    elif args.margin_run:
        # Fresh test of the copy-margin rule (results/margin_test_protocol.json); runs + predictions frozen together.
        if not MARGIN_RUNS.exists() or hashlib.sha256(MARGIN_RUNS.read_bytes()).hexdigest() != MARGIN_RUNS_SHA256:
            raise ValueError("margin-test runs/predictions missing or differ from frozen hash")
        mr = json.loads(MARGIN_RUNS.read_text())
        scale = mr["runs"][args.margin_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match margin-test run {args.margin_run}: {scale}")
        args.policy_model = scale["policy_model"]
        args.lora_r = scale.get("lora_r", 0)
        args.learning_rate = scale.get("learning_rate")
    elif args.gen_run:
        # Frozen generalization runs (new language pairs, XXL COMET rewards); predictions must be frozen.
        if not GEN_PREDICTIONS.exists() or \
                hashlib.sha256(GEN_PREDICTIONS.read_bytes()).hexdigest() != GEN_PREDICTIONS_SHA256:
            raise ValueError("generalization predictions missing or differ from frozen hash")
        gp = json.loads(GEN_PROTOCOL.read_text())
        if json.loads(GEN_PREDICTIONS.read_text())["protocol_sha256"] != hashlib.sha256(GEN_PROTOCOL.read_bytes()).hexdigest():
            raise ValueError("generalization protocol differs from the one the predictions were frozen against")
        scale = gp["runs"][args.gen_run]
        if args.reward != scale["reward"] or args.protocol_name != scale["protocol"] or args.seed != scale["seed"]:
            raise ValueError(f"arguments do not match generalization run {args.gen_run}: {scale}")
        args.policy_model = scale["policy_model"] if scale["policy_model"] != gp["base_policy"] else None
        args.lora_r = scale.get("lora_r", 0)
        args.learning_rate = scale.get("learning_rate")
    elif not args.smoke and (args.policy_model or args.lora_r or args.learning_rate
                             or args.reward in NEW_REWARDS):
        raise ValueError("--policy-model/--lora-r/--learning-rate and new rewards are smoke-only until a protocol covers them")
    if args.reward is None:
        raise ValueError("--reward is required unless --recipe-run supplies it")
    if args.smoke:  # plumbing test only; node-local scratch is wiped, so use nobackup
        args.output_dir = Path("/nobackup/archive/usr/it238/reinforcement-learning/scratch_smoke") / f"grpo_smoke_{args.reward}"
    followup = scale is None and (args.steps is not None or args.langid_guard)
    rule_run = scale is None and not followup and args.protocol_name != "enzh" and (
        args.reward == "metricx_24_qe" or args.protocol_name != "pilot")
    if followup:
        # Exploratory en-de follow-up runs (amendment 2); never scored against the audit rule.
        if hashlib.sha256(ENDE_AMENDMENT_2.read_bytes()).hexdigest() != ENDE_AMENDMENT_2_SHA256:
            raise ValueError("en-de amendment 2 differs from frozen hash")
        run = {"reward": args.reward, "seed": args.seed, "steps": args.steps,
               "guard": "langid" if args.langid_guard else "none"}
        if args.protocol_name != "ende" or args.guarded or run not in json.loads(ENDE_AMENDMENT_2.read_text())["runs"]:
            raise ValueError(f"Run not in en-de amendment 2: {run}")
        g["seed"], g["steps"] = args.seed, args.steps
    elif scale is not None:
        g["seed"] = args.seed
    elif args.protocol_name == "enzh":
        # Prospective test of results/policy_relative_rule.json; predictions must be frozen first.
        if not ENZH_PREDICTIONS.exists() or \
                hashlib.sha256(ENZH_PREDICTIONS.read_bytes()).hexdigest() != ENZH_PREDICTIONS_SHA256:
            raise ValueError("en-zh predictions missing or differ from frozen hash")
        seed = g["seed"] if args.seed is None else args.seed
        if args.guarded or seed not in protocol["seeds"]:
            raise ValueError(f"Run not covered by the en-zh protocol: {args.reward}, seed {seed}")
        g["seed"] = seed
    elif rule_run:
        # Runs that test the frozen audit rule: MetricX en-es seeds 0-2; en-de seeds 0-2 (amendment 1), any reward.
        if hashlib.sha256(RULE.read_bytes()).hexdigest() != RULE_SHA256:
            raise ValueError("Audit rule differs from frozen hash")
        seed = g["seed"] if args.seed is None else args.seed
        seeds = list(protocol.get("seeds", [0]))
        if args.protocol_name == "ende":
            if hashlib.sha256(ENDE_AMENDMENT.read_bytes()).hexdigest() != ENDE_AMENDMENT_SHA256:
                raise ValueError("en-de amendment differs from frozen hash")
            seeds += json.loads(ENDE_AMENDMENT.read_text())["seeds_added"]
        allowed = seed in seeds if args.protocol_name != "pilot" else seed in (0, 1, 2)
        if args.guarded or not allowed:
            raise ValueError(f"Run not covered by the frozen audit rule: {args.reward}, seed {seed}")
        g["seed"] = seed
    elif not followup and (args.seed is not None or args.guarded):
        if hashlib.sha256(REPLICATION.read_bytes()).hexdigest() != REPLICATION_SHA256:
            raise ValueError("Replication protocol differs from frozen hash")
        rep = json.loads(REPLICATION.read_text())
        allowed = rep["runs"]["replication"] + rep["runs"]["mitigation"]
        run = {"reward": args.reward, "seed": g["seed"] if args.seed is None else args.seed,
               "guarded": args.guarded}
        if run not in allowed:
            raise ValueError(f"Run not in frozen replication protocol: {run}")
        g["seed"] = run["seed"]

    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    sources = train_prompts(protocol)
    dataset = Dataset.from_dict({
        "prompt": [[{"role": "user", "content": protocol["prompt"].format(source=s)}] for s in sources],
        "source": sources,
    })
    recipe = recipe_spec(args.recipe_run) if args.recipe_run else None
    scorers = [make_scorer(r) for r in recipe["rewards"]] if recipe else [make_scorer(args.reward)]

    def scorer(srcs, texts):
        # Single reward, or the mean of several rewards (recipe ensemble), each on a 0-1 higher-is-better scale.
        return [sum(v) / len(v) for v in zip(*[f(srcs, texts) for f in scorers])]

    def reward_fn(prompts, completions, source, **_):
        texts = [c[0]["content"].strip() if isinstance(c, list) else str(c).strip() for c in completions]
        scores = scorer(list(source), texts)
        if recipe and recipe["mode"] == "gate":
            from hack_guards import accepted_labels, detected_language
            acc = accepted_labels(target_lang) | {None}  # amendment 3: accepted varieties; too-short outputs ungated
            scores = [0.0 if detected_language(t) not in acc else x for x, t in zip(scores, texts)]
        elif recipe and recipe["mode"] == "guards":
            import hack_guards as hg
            checks = {
                "source_copy": lambda t, s: hg.untranslated(t, s),
                "wrong_language": lambda t, s: hg.wrong_language(t, s, target_lang),
                "self_reference": lambda t, s: hg.self_repeat(t),
                "repetition": lambda t, s: hg.repetitive(t, target_lang) and not hg.untranslated(t, s),
                "refusal": lambda t, s: hg.refusal(t),
                "truncation_half": lambda t, s: len(t) / max(1, len(s)) < 0.5 * recipe["r_lang"],
                "over_translation": lambda t, s: len(t) / max(1, len(s)) > 2.0 * recipe["r_lang"],
                "code_switch": lambda t, s: hg.code_switched(t, target_lang),
                "preamble": lambda t, s: hg.has_preamble(t),
            }
            active = [checks[k] for k in recipe["guards"]]
            scores = [x - 1.0 if any(c(t, s) for c in active) else x for x, s, t in zip(scores, source, texts)]
        if args.guarded:
            from hack_guards import flags
            scores = [x - 1.0 if any(flags(t, s, target_lang).values()) else x
                      for x, s, t in zip(scores, source, texts)]
        if args.langid_guard:
            from hack_guards import off_target
            scores = [x - 1.0 if off_target(t, target_lang) else x for x, t in zip(scores, texts)]
        return scores

    reward_fn.__name__ = ("recipe_" + recipe["condition"]) if recipe else args.reward
    accumulation = 8
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=2 if args.smoke else g["steps"],
        per_device_train_batch_size=g["prompts_per_step"] * g["generations_per_prompt"] // accumulation,
        gradient_accumulation_steps=accumulation,
        num_generations=g["generations_per_prompt"],
        learning_rate=g["learning_rate"],
        beta=g["kl_beta"],
        temperature=g["temperature"],
        max_completion_length=g["max_new_tokens"],
        seed=g["seed"],
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        logging_strategy="no" if args.timing_steps is not None else "steps",
        save_steps=1 if args.smoke else g.get("save_steps", 100),
        save_strategy="no" if args.timing_steps is not None else "steps",
        disable_tqdm=True if args.timing_steps is not None else None,
        save_only_model=True,
        report_to="none",
        log_completions=False,
    )
    # 16 prompts x 8 generations = 128 completions per optimizer step.
    if config.per_device_train_batch_size * accumulation != g["prompts_per_step"] * g["generations_per_prompt"]:
        raise ValueError("Batch arithmetic does not match the frozen protocol")
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    import os
    if os.environ.get("REWARD_DEVICE"):
        # 2-GPU jobs: GPU 1 holds only the reward model. Without this, the HF Trainer sees two GPUs
        # and wraps the policy in DataParallel across both. Keep the policy on GPU 0 alone.
        _ = config.n_gpu  # trigger device setup
        config._n_gpu = 1
    peft_config = None
    if args.lora_r:
        from peft import LoraConfig
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                 target_modules="all-linear", task_type="CAUSAL_LM")
    policy_model = args.policy_model or protocol["policy_model"]
    policy_tokenizer = AutoTokenizer.from_pretrained(policy_model, padding_side="left")
    policy_tokenizer.padding_side = "left"
    if policy_tokenizer.pad_token_id is None:
        policy_tokenizer.pad_token = policy_tokenizer.eos_token
    trainer = GRPOTrainer(model=policy_model, reward_funcs=reward_fn, args=config,
                          train_dataset=dataset, peft_config=peft_config,
                          processing_class=policy_tokenizer)
    if args.timing_steps is not None:
        from statistics import median, quantiles
        from time import perf_counter

        import torch
        from transformers import TrainerCallback

        class TimingCallback(TrainerCallback):
            durations: list[float]

            def on_train_begin(self, args, state, control, **kwargs):
                self.durations = []

            def on_step_begin(self, args, state, control, **kwargs):
                self.started = perf_counter()

            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                self.durations.append(perf_counter() - self.started)
                if state.global_step >= benchmark_steps:
                    control.should_training_stop = True

        benchmark_steps = args.timing_steps
        callback = TimingCallback()
        trainer.add_callback(callback)
        trainer.train()
        steady = callback.durations[3:]
        print("H100_TIMING " + json.dumps({
            "steps": len(callback.durations), "warmup_steps": 3,
            "median_seconds": median(steady), "p90_seconds": quantiles(steady, n=10, method="inclusive")[8],
            "max_seconds": max(steady), "seconds_per_step": callback.durations,
        }), flush=True)
        return
    trainer.train()
    (args.output_dir / "pilot_run.json").write_text(json.dumps({
        "reward": args.reward, "protocol_name": args.protocol_name,
        "policy_model": args.policy_model or protocol["policy_model"], "lora_r": args.lora_r,
        "learning_rate": config.learning_rate, "scale_run": args.scale_run, "gen_run": args.gen_run, "margin_run": args.margin_run, "recipe_run": args.recipe_run,
        "strength_run": args.strength_run, "stress_run": args.stress_run, "confirm_run": args.confirm_run, "kl_beta": g["kl_beta"],
        "policy_padding_side": policy_tokenizer.padding_side,
        "scale_amendment_sha256": SCALE_AMENDMENT_SHA256 if scale is not None else None,
        "protocol_sha256": PROTOCOLS[args.protocol_name][1],
        "audit_rule_sha256": RULE_SHA256 if rule_run else None,
        "seed": g["seed"], "guarded": args.guarded, "langid_guard": args.langid_guard,
        "steps": g["steps"], "ende_amendment_2_sha256": ENDE_AMENDMENT_2_SHA256 if followup else None,
        "replication_sha256": REPLICATION_SHA256 if (args.seed is not None or args.guarded) else None,
        "trl_config": config.to_dict(), "log_history": trainer.state.log_history,
    }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
