# Gradia Labs · PageMoE evidence rubric v1

[Fixed criteria](readiness-v1.json) · [Reference study](start.md) · [Relay protocol](relay-plan.md)

These are internal progress indicators. They do not estimate acceptance probability, percentile or review scores. The four historical reference judgments are 7.5, 7, 4 and 6 respectively. A later informal assessment changed two numbers without an evidence rule. We discard that assessment. We cannot retroactively turn the earlier judgments into objective measurements. From this revision onward each increase needs a named, cumulative milestone and evidence. Track the raw results alongside the scores.

## Change control

1. Use the same four tracks and frozen thresholds across reports. Each track starts at its stated reference. To score higher, meet all preceding milestones in the same track. A missing study, uncertain finding or plan earns no credit. Do not average tracks. The score follows the best **still valid** documented evidence. Always publish current failures even when the milestone stays unchanged.
2. Append dated decisions with links to versioned evidence. Keep review judgments separate from computed outcomes. A failed fresh benchmark can rule out a new claim. A lower historical score requires a reason, named evidence it invalidates and a recorded correction. Suspend affected scores if foundational evidence is invalidated. Keep the prior decision available.
3. For a new benchmark generation freeze the next version before testing. Never replace failed cells with later runs or silently change the comparator, hardware class, thresholds or unit of analysis. Show scores under each version separately if a criterion changes. A test of a successor method needs its own predeclared panel.
4. Both repeat orders are measurements of one prompt on one host. A model × task cell is a job, not an independent population sample. Count correct outputs, identity, first ID, first visible text and full wall independently. The strict test is their intersection in both orders. Record shutdown, streaming pauses, failed jobs and cache state. Never convert a proxy test into physical laptop evidence.
5. Evaluate conference preparation independently of whether an intervention wins. A technically sound negative result can improve the evidence base. The [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) guides the artifact and disclosure work. The thresholds here are our own.

## 2026-12-15 · Relay v1

[Decision record and file hashes](readiness-relay.json) · [Measurements](relay.md) · [All timing comparisons](relay-timings.md) · [Interactive checks](https://rudycelekli.github.io/pagemoe/relay.html) · [Review](relay-review.json)

| Track | Reference | Now | Evidence and next requirement |
| --- | ---: | ---: | --- |
| Scientific novelty | 7.5 | 7.5 | The longest early pause improved in 4/4 pairs against a single deferred batch. All four answers changed. An 8 needs a demonstrated mechanism benefit with unchanged, passing answers on both sizes. |
| Consistent end-to-end acceleration | 7 | 7 | 0/4 main jobs met all requirements. An 8 requires 4/4 on the frozen comparison. Any successor must preserve this result and register a fresh test. |
| Weak-laptop validation | 4 | 4 | Hosted CPU tests only. The first new milestone requires a real 12–16 GiB x86 laptop running the 14B comparison. The full criteria for 8 require three laptops. |
| NeurIPS readiness | 6 | 7 | Rebuilt all six main and component jobs from source logs and replayed the decisions in separate code. An 8 still requires a full paper and checklist, a protected external evaluation, independent or blinded grading and paired uncertainty that accounts for tasks and devices. |

Scores are out of ten. The 7 for submission preparation recognizes the completed evaluation and documented failures. It carries no evidence of acceptance or of speed on a physical laptop.

### Verify a decision

From the repository root with the text dependencies and pinned tokenizer installed, run `python -m research.readiness --tokenizer PATH`. This rebuilds the results, checks the frozen rubric and compares the evidence and scores to the recorded decision. The original recording requires the source logs and refuses to overwrite an existing decision. The diagnostic repeat cannot change these scores. The automated checks establish trace consistency. The research judgments remain explicit in the review. To contest one, identify the evidence that changed and record a new decision in Git.
