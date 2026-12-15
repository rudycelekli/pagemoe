# Secondary question • predicting the cost of stopping early

Added after launch of the kernel jobs, before seeing results. The [primary comparison](pair-plan.md) stays unchanged. All four tasks are development data. Do not treat a reverse-order repeat as a held-out task.

When a user interrupts a reply, the fastest finish can be the wrong choice. Compare three selectors using **only the first order**. Charge setup plus request. Pair competes with plain for this decision. Keep the five-control leaderboard separate. Require identical, eligible, reviewed passing answers for the two modes in the first order. Otherwise default to plain. No use of second-order answers to choose.

* Acceptance chooses Pair if at least half of its proposals were accepted.
* Finish chooses Pair if the measured completion saves at least 5%.
* Prefix chooses Pair if the measured completion and **every** observed content ID from 128 through the last save at least 5%. Include the cost of getting to the first ID. Compare the same prefix in the two streams. Test this conservative rule without extrapolating unobserved tokens.

Apply each decision to the reverse order. Report selection counts, mismatched or failed answers, total time difference from plain, worst relative prefix delay and count of runs with any delay over 5%. Include fallback rows. Timing of an invalid comparison is descriptive only. Prefix arrival approximates user interruption. Cancellation, variable caps, another machine, another prompt and training cost are outside the replay. If all rules choose plain or the quality gate excludes all cases, the test is inconclusive. Keep the learned mode opt-in. Save it for subsequent local use only when both orders pass the prefix rule with one shared sequence, otherwise save plain.
