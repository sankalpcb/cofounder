"""How the interview reads an answer from a founder.

This module exists because of a limit that is not in this codebase. A terminal
in canonical mode has the kernel buffer each line — handling backspace, and
handing the whole line over on Enter — and that buffer is a fixed
``PC_MAX_CANON`` bytes, 1024 on macOS. Past it, characters are discarded and
the terminal beeps. Nothing in Python observes this, because the bytes never
arrive: from the founder's side the prompt has simply stopped listening.

Every workaround that stays in canonical mode inherits the ceiling, including
reading several lines until a sentinel — a pasted paragraph is one line, and
one line is what the limit measures. Leaving canonical mode means the program
takes over echo, backspace and arrow keys, which is a real piece of work that
``prompt_toolkit`` has already done.

It lives outside ``cli.py`` because that module is wiring and presentation,
and terminal mechanics are a third thing.
"""

import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings

from founder.agents.onboarding import Abandoned

#: Shown once per process. A hint repeated before every question reads as an
#: instruction the founder is failing to follow.
_HINT = (
    "(Enter submits · Alt+Enter for a new line · paste of any length is fine · "
    "Ctrl+Z stops here and keeps what you have said)"
)


def _bindings() -> KeyBindings:
    """Enter submits; Alt+Enter inserts a newline.

    This is the reverse of the multiline default, and the reversal is the
    point. Left alone, a multiline prompt submits on Alt+Enter and inserts on
    Enter — so the first newline in a typed answer would be swallowed into a
    growing buffer the founder cannot end. Bracketed paste is unaffected
    either way: a paste is one event rather than a run of keypresses, so its
    newlines are text and never submit.
    """
    keys = KeyBindings()

    @keys.add("enter")
    def _(event) -> None:
        event.current_buffer.validate_and_handle()

    @keys.add("escape", "enter")
    def _(event) -> None:
        event.current_buffer.insert_text("\n")

    @keys.add("c-z")
    def _(event) -> None:
        # Deliberately not a suspend. Ctrl+Z conventionally stops a job and
        # hands the shell back, but a stopped job dies with SIGHUP when its
        # terminal closes — and closing the terminal is the next thing the
        # founder pressing this key is going to do. Exiting instead leaves
        # nothing behind to be killed, and everything answered is already
        # stored. Raised as EOFError so this key, Ctrl-C and Ctrl-D all end
        # the interview through one path rather than three.
        event.app.exit(exception=EOFError)

    return keys


def interview_session(**kwargs) -> PromptSession:
    """A prompt session configured the way the interview needs it.

    Exposed so the key bindings can be driven by a test through a pipe rather
    than asserted about indirectly. ``kwargs`` are passed to ``PromptSession``,
    which is how a test supplies its own input and output.
    """
    return PromptSession(
        message="> ",
        multiline=True,
        # Off: the session is constructed per question, and history that
        # replays a previous founder's answer into this one is worse than none.
        enable_history_search=False,
        key_bindings=_bindings(),
        **kwargs,
    )


_session: PromptSession | None = None
_hinted = False


def ask_founder(question: str) -> str:
    """Put a question to the founder and return their answer.

    Raises ``Abandoned`` when they end the interview with Ctrl-C or Ctrl-D.
    That is not an error: what was already answered is already stored, and
    losing it because they pressed a key would be the system's fault rather
    than theirs.
    """
    global _session, _hinted

    print()
    print(question)

    try:
        if not sys.stdin.isatty():
            # A pipe, a CI run, or the test suite. There is no terminal to put
            # into raw mode and no line-discipline limit to escape, so the
            # plain read is both sufficient and the only thing that works.
            line = sys.stdin.readline()
            if line == "":
                raise EOFError
            return line.strip()

        if not _hinted:
            print(_HINT)
            _hinted = True
        if _session is None:
            _session = interview_session()

        return _session.prompt().strip()
    # Both paths, one contract. Ctrl-C over a pipe is unlikely, but an
    # interview that dies differently depending on how it was invoked is an
    # interview whose promise — that what you already said is kept — holds
    # only in the case somebody happened to test.
    except (KeyboardInterrupt, EOFError):
        raise Abandoned from None
