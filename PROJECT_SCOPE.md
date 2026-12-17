# What belongs in PageMoE

PageMoE is the [MIT-licensed](LICENSE) local inference project from Gradia Labs. The runtime, CPU and browser demos, model adapters, compression tools, comparison harnesses and published research can be used independently. Some demos need a separately downloaded model. Each model and dataset has its own terms.

## Public experiments

The [Ergo and Kimi translator](research/online.md), [early classifier](pagemoe/portable.py) and [science experiments](research/science-team.md) remain available for inspection. The historical records include per-item decisions and small fitted coefficients needed for reproducibility. Read the limitations alongside the measurements. A classification trial does not establish general text generation or cross-model speedups.

## Historical grades

The current tree preserves the [engineering](results/engineering-grades.json), [estimation](results/estimation-grades.json), [operations](results/operations-grades.json), [photometry](results/photometry-grades.json) and [wave](results/wave-grades.json) results. Their task-specific implementations, adapters and five dispatch workflows were retired. Direct reruns of those workflows are unavailable on main. Earlier published revisions remain in Git history under their original terms. Other public benchmark tools and demos remain available.

## Before publishing

Keep unpublished research, model files, training captures, raw evaluation data, secrets, private task solutions and new fitted artifacts outside this checkout. Review each staged path, including generated assets, workflow logs and what the browser will serve.

```sh
git diff --cached --stat
git diff --cached
python3 tools/check_release.py
```

The checker inspects the staged Git tree, including files added by force. It rejects unexpected paths and file types, oversized files, local home paths, common credential patterns, links and unrecognized binary formats. Run it on each commit you plan to share with `python3 tools/check_release.py --ref <commit>`. CI checks the proposed tree again after upload. Rules cannot identify every secret or judge whether ordinary source code is appropriate for release. Review is still necessary.

The browser builds remap local paths. Rebuilds have new file hashes. Preserve hashes in earlier results as records of the original runs. Match those revisions when reproducing a measurement.
