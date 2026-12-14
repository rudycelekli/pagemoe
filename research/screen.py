"""Follow-up on the two development prompts. Separate from the frozen Pulse study."""
from research.pulse import main


def order(task,repeat):
    modes = ("stock1","pulse","plain","screen","stock2")
    if task=="writing":
        modes = modes[2:]+modes[:2]
    return modes[::-1] if repeat else modes


if __name__=="__main__":
    main(order)
