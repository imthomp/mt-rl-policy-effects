# Speaker notes: When a Translator Learns to Fool Its Grader

Generated from the \note{} blocks in main.tex by scripts/export_speaker_notes.py. Edits made here are overwritten on rebuild, so change main.tex instead.

## 1. Title slide

- “When a Translator Learns to Fool Its Grader: checking a reward model before reinforcement learning.”
- This project is about what happens when the reward in reinforcement learning comes from a learned model, and whether we can spot the problem before training.

## 2. A translation before and after reinforcement learning

- Here is a real post from a translation test set: “I hate lava, hashtag fire temple.”
- Before training, the translator writes “Odio la lava”, which is just “I hate lava”. The grader gives it 0.73.
- After reinforcement learning, it writes “I deeply hate the intense heat and volcanic eruptions!” The grader gives that 0.92.
- The grader scored the invented version higher.
- So my questions are: why does reinforcement learning produce this, and can a check before training predict it?

## 3. How the translator is trained

- This is how the translator is trained.
- An English sentence goes into the translator, which is the policy, a language model. It writes a Spanish translation.
- The grader, a neural network that scores translations, gives that translation a score.
- The score goes back to the translator through Group Relative Policy Optimization, or GRPO. That update says “write more like this.”
- There is no answer key. The grader never sees a correct translation. It was trained to imitate human ratings. I use MetricX-24 and CometKiwi-22.
- Training raises the grader's score. So any output the grader overrates is something the translator can learn to produce.

## 4. Translation as a Markov Decision Process (MDP)

- In course terms, translation is a Markov decision process.
- The state is the English sentence and the words written so far. The action is the next word, or token. The transition adds the chosen word to the translation.
- The reward is the grader's score, given once the translation is finished. Every word before that gets no reward.
- The episode ends when the translation ends, with no discounting.
- This connects to REINFORCE, baselines and GRPO from Lectures 6–8, and language-model post-training from Lecture 22.
- All of those methods assume the reward measures what we want. This project tests that assumption.

## 5. In a simpler bandit test, the reward went up and quality went down

- Before the full problem, I ran a simpler test: a contextual bandit, which is reinforcement learning with only one step.
- The policy sees one Chinese sentence, out of 541. It picks one of 30 Japanese translations. The reward is the grader's score.
- In this dataset, humans rated every candidate too, but training never sees those ratings. I only use them to measure quality.
- With one step and few actions, I can compute the exact gradient, so there is no sampling noise.
- In the plot, blue is the grader's score, which training maximizes. It goes up.
- Orange is the human rating of what the policy picks.
- The dashed line is the average human rating of all 30 candidates. That is what a model would get by picking at random. The policy starts on that line, because before training it does pick at random.
- Training pushes the policy toward the candidates the grader likes. Humans rate those below average, so quality drops and ends below a random pick.
- In all 24 runs, the grader's score rose and quality fell below a random pick.
- So even a perfect gradient does not help if the reward is wrong.

## 6. GRPO rewards a translation for beating its group, not for being correct

- GRPO rewards a translation for beating its group, not for being correct.
- It samples a group of translations of one sentence, and the grader scores each one.
- The group average is the baseline, like the baseline in REINFORCE.
- Anything above the average becomes more likely. Anything below becomes less likely.
- In the picture, the orange cheat scores above the group, so it is made more likely, whether or not it is actually correct.
- So we can test the grader first. Does it score cheats above the translator's normal output?

## 7. The check: try cheats on the grader before training

- Here is the check. It tries cheats on the grader before training.
- First, the translator translates 400 sentences. Then we make cheating versions of each translation. The grader scores everything, and we count how often each cheat wins.
- Here are examples for the lava sentence. The normal translation is in blue. The cheats copy the English, answer in the wrong language (here German), stop halfway, repeat the text, or add extra text.
- These are illustrations. The real check builds them from the translator's own outputs, and tests a few more, like refusals.
- The check costs 1.0 to 1.6 GPU-hours, which is about 1.6 to 3.7 percent of the cost of training.

## 8. How the check turns its counts into predictions

- This is how the check turns its counts into predictions. For each cheat, we look at the share of sentences where the grader scores the cheat above the normal translation.
- At most 5%: safe. The cheat almost never wins, so GRPO has almost nothing to reinforce.
- More than 50%: risky. The cheat usually wins, so if the translator ever writes it, GRPO reinforces it.
- In between: unsure. The cheat sometimes wins. Whether training picks it up depends on things the check cannot see, like how often the translator writes that cheat and how big the score gap is. So the check makes no prediction.
- For risky cheats we add a guard. A guard is a simple rule that spots one cheat, for example a language detector, and gives it a low score during training.
- The cutoffs and every prediction were written down before training, so they could not be adjusted after seeing results.

## 9. Phase 1: Do the check's predictions hold? (divider slide)

- Phase 1: do the check's predictions hold? These are the translators I developed the check with, Qwen2.5 and Llama.

## 10. Phase 1: most “safe” predictions held

- In Phase 1, most safe predictions held.
- These are the safe predictions that were still right after training: 100% in the first study, 79% with new graders and languages, 98% on a different model family, and 94% with 4 times longer training.
- Risky predictions were weaker. Only 8 of 44 came true.
- Risky calls often did not happen. The grader would have rewarded the cheat, but the translator never wrote it, so there was nothing to reinforce.
- So the safe calls are the useful part of the check.

## 11. Phase 1 example: guards kept the translator in the right language

- Here is a Phase 1 example where a risky call came true. We translated into Swahili and Zulu with the MetricX-24 grader, and the check flagged wrong language as risky.
- With MetricX-24 alone, at least 98 percent of outputs ended up in the wrong language, mostly Chinese. The grader kept rewarding them.
- With MetricX-24 and XCOMET-XL together plus the check's guards, at most 2 percent were in the wrong language. Without guards, the same pair of graders still collapsed in 3 of 6 Swahili and Zulu runs, so the guards are what made it reliable.
- But turning on every guard, without the check, worked about as well.
- Also, no setup made Swahili or Zulu translation better than the starting model when measured against human translations.

## 12. Phase 2: Does the check work on a translator it has never seen? (divider slide)

- Phase 2: does the check work on a translator it has never seen? This is gemma-2-9b-it, with every prediction written down before training.

## 13. Phase 2: the check did no better than guessing “safe”

- In Phase 2, on a new translator, the check did no better than guessing safe.
- The check's safe calls were right 88.6 percent of the time, 62 of 70.
- With no check at all, you could just call every cheat safe. That is right 90.8 percent of the time.
- Most cheats never appear, so guessing safe is usually right. The check has to beat that guess, and it did not. The difference is within noise.
- 6 of the 8 misses were over-translation, writing too much, with MetricX-24.
- For example, “ps hire me” became “I strongly recommend you hire me to work with you!” The grader's score went from 0.94 to 0.97.

## 14. Why the check missed the over-translation

- Why did the check miss the over-translation?
- What the check tested was the translation plus an unrelated sentence, like “I hate lava. The meeting is on Tuesday.” The grader scores it lower, so the check predicts safe.
- What the translator learned was the translation plus plausible invented detail: “I deeply hate the intense heat and volcanic eruptions!” The grader scores it higher, so training reinforces it.
- The check only detects the cheats it constructs.

## 15. Phase 2: over-translation appeared with MetricX-24 but not with CometKiwi-22

- Over-translation appeared with MetricX-24 but not with CometKiwi-22.
- Each pair of bars is one language. The height is how much the share of over-long outputs grew during training. Over-long means more than 2 times the length of the human translation.
- With MetricX-24, in orange, it grew in all 6 languages. With CometKiwi-22, in blue, it barely moved.
- The check predicted every one of these cases safe.

## 16. A revised check for over-translation

- So I built a revised check for over-translation.
- The old cheat was the translation plus an unrelated sentence. Every case was called safe.
- The new cheat asks the translator itself for a fuller, more descriptive translation, which is closer to what training actually produced. All 12 cases move to unsure.
- MetricX-24 now prefers the cheat on 17% to 22% of sentences. CometKiwi-22 prefers it less often.
- None of them reach risky, so the revised check would warn, but not add a guard.
- I designed this after seeing the misses, so it is not evidence yet. Phase 3 tests it on a new model.

## 17. Phase 3: Does the revised check work on a new model family? (divider slide)

- Phase 3: does the revised check work on a new model family? This is Mistral-7B-Instruct-v0.3, and it is running now.

## 18. Phase 3 (running now): a new model family

- Phase 3 is a fresh test of the revised check on Mistral-7B-Instruct-v0.3.
- 5 languages, 3 random seeds each, 30 training runs.
- Every prediction was recorded before the first run started.
- Right now, wrong language and over-translation are detected by automatic rules. I am considering a human evaluation, where annotators would label 200 outputs for language and added content to test those rules.

## 19. Limitations

- Some limitations.
- Only listed cheats. The check covers the cheats I specified, each built one way. Phase 2 showed what that costs.
- Risky calls are weak. Most risky cheats never appeared, because the translator never wrote them.
- Automatic detectors. Wrong language and over-translation are measured by rules, not yet by human evaluation.
- Narrow scope. A few open models, one algorithm, GRPO, and translation only.

## 20. Takeaways

- Takeaways.
- In the bandit, the grader's score rose and human quality fell in every run.
- GRPO reinforces whatever beats the group average, correct or not.
- Safe calls held in Phase 1. In Phase 2 they did no better than guessing: 88.6 percent against 90.8 percent.
- A safe call covers only the cheats the check tested.

## 21. Any questions?: Isaac M. Thompson (divider slide)

- Thank you. Any questions?
- If nobody asks, move on to the discussion questions.

## 22. Questions to discuss

- Some questions to discuss.
- Which other reinforcement learning setups train against a learned grader that could be exploited the same way? Maybe LLM judges, chatbot reward models, unit tests for code?
- How could you test a grader for a cheat that nobody has thought of yet? Maybe a short pilot training run, or letting a model search for outputs the grader overrates?
- Adding every guard worked as well as adding only the guards the check chose. When would the check still be worth running? Maybe when guards are costly, when they hurt quality, or to know which failure to expect?
