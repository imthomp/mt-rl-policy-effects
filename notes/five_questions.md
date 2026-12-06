# Five questions (one-sentence answers), 2026-12-05

Status when written: the stress arm is scored; the untouched gemma-2-9b confirmation is pending (11/12 runs done, scoring expected about Mon Dec 7). Update answer 5 once the confirmation is scored. Its numbers come from `results/stress_result.json` (S1 46/49) and `results/cost_analysis.json` (audit about 2-4% of RL cost).

1. **What is the problem?** When translation models are trained with RL against automatic quality metrics, they can exploit the metrics' blind spots (copying the source, switching to the wrong language, truncating), and you can't tell in advance which exploits a given metric allows.
2. **Who cares? Why is it important?** Anyone fine-tuning LLM translators with metric rewards, because undetected exploits waste costly training and ship models that score well but translate badly, especially in low-resource languages.
3. **What have others done to solve this problem and why is it insufficient?** Offline metric evaluations ignore what a specific model will drift toward, blanket defenses guard everything or miss unexpected failures, and post-hoc detection comes only after the compute is spent.
4. **What is the proposed solution?** A cheap audit, run before training, that checks each failure type against the model's own translations and flags it as hackable, uncertain or safe, so you only guard what isn't cleared.
5. **How do you know it's a good solution?** In tests frozen before training, 46 of 49 safe calls held under 4x the training budget, at about 2-4% of the RL cost, and a fully untouched confirmation on a new model finishes Monday.
