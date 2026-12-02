# Experiment plan on Kaggle (all paper results)

Every experiment runs on NVIDIA T4s: Kaggle's free **GPU T4 x2**, and since 3 Dec also Modal machines with two T4s (see below).
Every result in the paper therefore comes from:

- one NVIDIA T4 per experiment queue (16 GB, compute capability 7.5),
- vLLM **0.34.0** (pinned in the notebook) with the flags in `scripts/kaggle_run.py`,
- **Qwen/Qwen3-8B-AWQ**, thinking off, Qwen's sampling settings,
- budget 16,000 tokens, at most 100 steps, a 10 s emulated test wait (except in the wait sweep),
- the finish check (`--finish-checks 5`).

**Never mix in results from another GPU, model or vLLM version.**

## How one session works
`scripts/kaggle_run.py --preset <name>` starts a vLLM server on each GPU and runs one queue of experiments per server. The two servers never share a KV cache. Kaggle charges quota for session time, so two queues finish two experiments in the time of one. Each session stops itself after 11 hours at most and always ends by writing `results.zip`.

See what a session will run without a GPU:
```
python -m scripts.kaggle_run --preset s2 --dry-run
```

## Each session, step by step
1. On the laptop, rebuild the bundle: `python -m scripts.make_kaggle_bundle`. Only needed when the code has changed.
2. On Kaggle, upload `kaggle/migratekit_src.zip` as a new version of the dataset.
3. In the notebook editor, set `PRESET = '<name>'` in the last cell.
4. Click **Save Version → Save & Run All (Commit)**. Don't use an interactive session.
5. When the version shows Complete, download `results.zip` from the Output tab. Save it as `results_kaggle/<name>.zip` and tell Claude.

## Schedule (GPU hours are rough guesses from the 1 Dec pilot)

| When | Preset | GPU 0 | GPU 1 | Hours |
|---|---|---|---|---|
| Tue 1 Dec | `pilot` | none, blocking | shadow, shadow_nowarm | 2–3 |
| **Gate** | | Continue only if some jobs succeed and both queues ran. | | |
| Tue 1 → Wed 2 Dec (overnight) | `s2` | E2: one agent at a time, 2-group repo, 4 policies × 3 jobs | Wait sweep: 0/5/15/30 s, blocking vs shadow | ~10 |
| Thu 3 Dec, Kaggle | `s3` | E3: 4 jobs at concurrency 2, then 4 | E3: 8 jobs at concurrency 8 | ~8–11 |
| Thu 3 Dec, Modal | `smoke` | one short blocking job | one short shadow job | ~0.3 |
| Thu 3 → Fri 4 Dec, Modal | `s4` | E5: budget 8K, budget 24K, LLM summaries | E5: keep 1 turn, keep 4 turns | ~5 |
| Fri 4 Dec, Modal | `e2rep` | E2 replication: blocking, shadow | E2 replication: shadow_nowarm, none | ~4–5 |
| Fri 4 → Sun 6 Dec | spare (Kaggle) | reruns of whatever failed | | |
| Fri 4 → Fri 11 Dec | | evaluation section, figures, final paper | | |

Kaggle total: about 22 GPU hours this week (pilot, s2, s3), within the weekly quota of about 30 hours. Modal total: about 10 hours on a machine with two T4s, roughly $16 of the $30 free credit (see below). Check the remaining quota on Kaggle's GPU settings before each session. If a session ends early because it hit the deadline, the jobs it finished are still in `results.zip`.

## Modal: the same sessions on the same GPU type
Since 3 Dec the Modal workspace has a payment method (the `smoke` session checks that GPUs actually start). Modal rents T4s too, so its runs keep the paper on one GPU type: `scripts/modal_app.py` rents a machine with two T4s and runs `scripts/kaggle_run.py` unchanged (same presets, vLLM 0.34.0, model and flags). **Each experiment runs entirely on one platform**, so no table mixes Kaggle and Modal machines; the paper states which experiments ran where. The E2 replication (`e2rep`) is reported next to E2 as a check on a second machine, not pooled with it.

```
modal run scripts/modal_app.py --preset smoke --hours 0.5
modal run scripts/modal_app.py --preset s4 --hours 6
modal run scripts/modal_app.py --preset e2rep --hours 6
```
**Money:** the workspace has a $30 usage limit and a $0 spend limit, so runs stop when the free credit is used up and the card is not charged. Plan to use at most about $25. Volume storage is billed even after the credit runs out, so when the paper's runs are finished, delete both volumes:
```
modal volume delete migratekit-cache
modal volume delete migratekit-results
```

## Why the setup changed from the Modal plan
- **T4 instead of A10G:** no working card for Modal.
- **E2 uses 2 groups instead of 3:** a T4 holds a KV cache of 39,424 tokens. Without compaction a 3-group job would pass the 32K context limit early. Even with 2 groups the no-compaction jobs may reach it, and the paper reports that as their result.
- **E3 keeps the normal memory setting:** at 0.90, 4–8 agents with contexts of about 10K tokens already fill the 39K-token cache. A smaller pool would also have to be smaller than the 32K context limit, which vLLM refuses to start with.
- **E5 uses 1 group and 3 concurrent jobs** to fit in one session.
