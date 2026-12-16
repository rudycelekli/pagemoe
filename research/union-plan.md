# Activation union and partial router study

Freeze before dispatch. Public regression inputs from pagemoe.suite.CASES,
four positions each. Compiler runs 16 blocks. Spanish runs eight. Do not
pool these cases or treat them as held out. Hosted Linux only.

1. Build the original single-layout packed BF16 and shared MXFP4 palette
   bank with 1 MiB verification groups. Also build a second file that
   removes a linked up row and down column when all callers of that expert
   have preactivation below -0.0001 in NumPy. Keep ordering and scale groups.
   Charge both builds and both validation passes to preparation.
2. Require identical top-eight ID order against NumPy, per-position relative
   squared error below 1e-7, and identical SHA-256 of every FP32 row after
   every block across methods and hosts. Enforce 3 MiB Wasm per pass.
   Abort on disagreement. Record setup, disk including index, requested
   bytes, reads, scans and timed execution. No generated tokens.
3. Compare reference and union using grouped reads. Pipeline adds a
   first-group lookahead across confirmed experts. Forecast guesses one ID
   by plurality of per-position winners from the first 32 logits with
   smaller IDs breaking ties. Demand always comes from the complete router.
   Count every guess, including experts absent from this prompt bank.
   Only one speculative group may be held. Missing experts cannot incur
   physical miss traffic here, biasing prediction cost downward.
4. Run each arm twice per runtime in forward then reverse order, rotating
   by two for Spanish. Node uses fresh processes, Chrome one page. Measure
   from Wasm instantiation through final checks, excluding file open,
   process launch and compilation. Cache state uncontrolled. Compare means.
   Accept a directional layout win only if the union file is smaller and the
   union alone beats reference on both runtimes for both inputs. Separately
   require forecast to beat both pipeline and union everywhere to endorse
   prediction. Retain losses. No priority, general inference, independent
   runtime implementation or statistical significance claim.
