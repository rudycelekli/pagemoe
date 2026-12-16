# Reusable down projection, fresh inputs

On the four literal prompts in live_union_trial.py, run the first routed
layer's top eight experts for the final position. Group callers per expert.
Build the same transposed down file from weights only. Compare the previous
native staged gather, fused mapped access, fused mapped access with a
scale-code table, and direct sparse projection from original arrays in RAM.
Single thread. Include mapping in each timing, exclude page construction
and report it separately. Record a first pass then four rotations.
Check every output against NumPy with per-row relative squared error
below 1e-7. Require bit equality and matching logical payload between all
three transposed arms. Original direct uses a different accumulation order.
Accept mapped without a lookup table for repeat use if its sum of warm
per-expert medians beats both staged and direct. Evaluate the table
separately against mapped. Also compare including file construction.
The up projection, file preparation and router are outside the timed loop.
Cache state uncontrolled. No cold storage or full model claim.

## Conversion follow-up

The first build overwhelmed five executions. Before rerunning the same
regression panel, add tiled native transposition that never unpacks the full
matrix. Alternate construction order by expert, require equal file bytes
and use the tiled file for all three transposed arms. Exclude output file
creation from both build times. Include allocation, temporary
file write and flush in both. Flush does not force physical persistence.
Compare tiled setup plus all five mapped passes to original direct and
previous setup plus all five staged passes on the same machine.
