"""Two logical CPUs. Public prompts only. No evaluation of generated programs."""
import random

from research.ledger_trial import main

TASKS = {
    "inventory": (
        "Implement low_stock(counts, limit) in Python for a small library. The input counts is a "
        "dictionary from exact title strings to nonnegative integer copy counts. Return a list of "
        "the titles with strictly fewer than limit copies, ordered first by increasing count and "
        "then alphabetically by title for ties. Never modify counts. Use no imports. Include a "
        "docstring describing the time complexity, a helpful comment and three assert examples "
        "covering an empty dictionary, a count equal to the limit, and two tied counts supplied "
        "in reverse alphabetical order. Return only one fenced Python block."
    ),
    "garden": (
        "Write a friendly email to volunteers at a community garden. Start with a short subject "
        "line and use three short body paragraphs. The planting session moves from Saturday May 3 "
        "to Sunday May 4 because of heavy rain. It runs from 9 am to noon. Meet at the north gate. "
        "Bring a water bottle and gloves. Tools and seedlings will be provided. Anyone unable to "
        "attend should email garden@example.org by Friday. Thank the volunteers. Keep the whole "
        "message between 100 and 150 words including the subject line. Do not add new facts or "
        "a signature. Output only the email."
    ),
}
CLEAN = ("plain","stock1","stock2")
MODES = (*CLEAN,"stripe-plain","stripe")


def order(size,task,repeat):
    seq = list(MODES)
    random.Random(f"stripe-01-{size}-{task}").shuffle(seq)
    return seq[::-1] if repeat else seq


if __name__=="__main__":
    main(tasks=TASKS,modes=MODES,sequence=order)
