"""Replicate offline with a freshly written copy and include wider upstream controls."""
from research import paced

LETTER = """Dear colleagues,

Thank you for signing up to help at the spring book fair. The event will take place on Tuesday in the main hall. Please arrive by nine to help unload the boxes. Each box has a label showing which table it belongs to.

If you cannot attend on Tuesday, please let the office know before the end of the week. We will need at least six people to set up the tables and two more to greet visitors. You can borrow a trolley from the front desk.

The first hour on Tuesday is reserved for local schools. Teachers will bring their classes through the side entrance. Please keep the aisle nearest the windows clear so that everyone can get to the reading area.

After lunch, we will open the doors to the public. The author talk scheduled for Tuesday afternoon will take place upstairs. Anyone who needs a lift can ask the caretaker for help.

Before you leave on Tuesday, check the floor for lost items and put any unsold books back into their boxes. The library van will collect them the next morning.

Thank you again for your time.

The library team"""
TASKS = {"river": paced.TASKS["river"],
         "fair": ("Return only the revised letter. Replace every Tuesday with Wednesday and every "
                  "box with crate, including the plural boxes with crates. Keep everything else "
                  "unchanged, including punctuation and paragraph breaks.\n\n"+LETTER)}
EXPECTED = LETTER.replace("Tuesday", "Wednesday").replace("boxes", "crates").replace("box", "crate")
UPSTREAM = {"lookup8","lookup24","lookup48","plain"}


def order(task, repeat):
    modes = ["lookup24","paced4","plain","paced","lookup48","lookup8"]
    if task == "fair":
        modes = modes[3:]+modes[:3]
    return modes[::-1] if repeat else modes


if __name__ == "__main__":
    paced.main(TASKS, order, UPSTREAM)
