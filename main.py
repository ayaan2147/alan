from collections.abc import Callable
from datetime import datetime


HELP_TEXT = (
    "I can tell you the date or time. Try 'date', 'time', or 'help'. "
    "Type 'quit' or 'exit' to leave."
)


def respond(message: str, now: datetime | None = None) -> str | None:
    """Return Alan's reply, or None when the user asks to exit."""
    command = message.strip().casefold()

    if command in {"quit", "exit"}:
        return None
    if command in {"help", "/help"}:
        return HELP_TEXT
    if command in {"date", "what is the date"}:
        return f"Today is {(now or datetime.now()).strftime('%A, %B %d, %Y')}."
    if command in {"time", "what time is it"}:
        return f"It is {(now or datetime.now()).strftime('%I:%M %p').lstrip('0')}."
    return "I don't know how to help with that yet. Type 'help' to see what I can do."


def run_assistant(
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    clock: Callable[[], datetime] = datetime.now,
) -> None:
    write("Alan is ready. Type 'help' to see what I can do.")

    while True:
        try:
            message = read("You: ")
        except EOFError:
            write("Alan: Goodbye!")
            return

        reply = respond(message, now=clock())
        if reply is None:
            write("Alan: Goodbye!")
            return
        write(f"Alan: {reply}")


def main() -> None:
    run_assistant()


if __name__ == "__main__":
    main()
