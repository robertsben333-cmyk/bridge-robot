# CPU batches on Kaggle

Up to five private notebooks of four cores work through a list of parts. No GPU, so no GPU hours.

1. Take these files from `claude/project-thread-gglqak` into your own public branch: `.github/workflows/kcpu.yml`, `bieden/kcpu.sh`, `bieden/kcpu_kernel.py`.
2. Write `bieden/kcpu.json` and push it to your `claude/project-thread-...` branch. That starts the batch.
3. The run waits for a free notebook, starts the work, waits for the end and stores the results in the private repository, on the branch `store`, in `kaggle/JOB/`.

| Field | Meaning |
|---|---|
| `job` | name of the batch: small letters, digits, `-` |
| `store` | your own private branch, for the results |
| `trees` | `{"new": "FULL COMMIT", "old": {"ref": "FULL COMMIT", "paths": ["robot", "nets/..."]}}`; each lands in `{root}/new` and so on |
| `cmd` | one part of the work, on one core; may use `{root}`, `{out}`, `{part}`, `{parts}` and your own `args` and `split` |
| `parts` | number of parts, best 2 to 6 for every core, so that nothing waits for the slowest |
| `split` | `{"a": [FROM, TO]}` cuts a range: `{a}` and `{a_end}` for every part |
| `env` | settings for every part, such as `{"MATCH": "1"}` |
| `sessions`, `hours` | at most five notebooks; no new parts after so many hours (at most 11) |

This file is public: **only names of programs and numbers in it**, never a rule, hand or auction. Output of the work goes to private logs only; the public log shows how many parts were done. Files with `exam` in the name are never sent.

Notebooks that are at work are never stopped. Leave room for others: with several batches waiting, ask for two or three sessions.
