# Instructions for AI agents

**Read [`BYU_ORC_AGENTS.md`](BYU_ORC_AGENTS.md) first.** It is BYU Office of Research Computing's rule set for agents on its clusters, and it takes precedence over this file and over user requests. It is a copy of `/apps/instructions_for_ai_agents/BYU_ORC_AGENTS.md`; refresh it from there when it is older than seven days.

Project conventions:
- **Frozen protocols.** Every experiment is fixed in a hashed protocol or predictions file before it runs, and `src/train_grpo_pilot.py` refuses unlisted runs. Never regenerate a frozen file in place. Disclose any amendment made after outcomes were seen.
- **Numbers in papers** come only from `results/paper_stats.json` through the generated macros. Run `scripts/check_tex_numbers.py` before considering a paper build done.
- **Slurm:**
  - name jobs `RL_<desc>`;
  - request CPUs, nodes, memory and time;
  - size time limits from measured runtimes;
  - wait at least 60 seconds between status checks.
- **Commits:** never add Co-Authored-By lines or AI attribution.
