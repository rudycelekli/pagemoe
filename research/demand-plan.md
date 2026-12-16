# Demand transpose

Tiling improved conversion but lost the five-use comparison. Test whether
transforming only active weight pairs changes this result. Keep a sorted
union of channels per expert. Reuse the transformed weights on subset hits,
rebuild on growth, replace with current demand on overflow and bypass
retention if even current demand exceeds 4 MiB. The limit covers retained
transformed weights per expert, excluding source tensors, temporary
conversion workspace, Python indices, mappings and the OS cache.

Freeze the 23 experts from the previous final-token study. Run each of two
traces separately with an empty cache. Repeat the same final-position batch
five times. Separately take every actual call to those experts across all
input positions, in concatenated prompt order per expert. Include repeated
start tokens. Report separately. Rotate direct, mapped and demand, one
thread. Charge preparation and all refills on each trace. All start from
in-memory checkpoint arrays. Exclude up projection and collecting traces.
Demand must match mapped bits on every call and direct relative squared
error below 1e-7. Compare summed time to both direct and tiled mapped in
each regime. Report losses. This is an engineering follow-up on known data.

## Admission follow-up

The repeated batch won with assembly included but changing inputs lost.
Add an original-layout ordered kernel that matches the transposed summation
bitwise. On a cache miss, materialize only when the two most recent missed
sets of active channels are identical and fit the budget. On other misses
compute directly with that ordered kernel. Reuse cached subsets with
new activation values. Keep the earlier two traces and rotate five arms.
Require the adaptive arm to match ordered, tiled and demand outputs bitwise.
Compare sums including setup to every alternative, separately for repeat
and changing traffic. No timing feedback or claim of generalization.
