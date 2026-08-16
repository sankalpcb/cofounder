"""How the interview reads an answer.

The bug these are about is not in this repository. A terminal in canonical
mode buffers a line in the kernel, and that buffer is PC_MAX_CANON bytes —
1024 on macOS. Paste more than that without a newline and the characters are
discarded before any Python sees them: the prompt appears to hang. The founder
with the most to say is the one the interview refuses.

So the assertions here are about length, and about the two ways out of a
question that must not cost the founder what they already answered.
"""

import io
import threading
from contextlib import contextmanager

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput

from founder.agents.onboarding import Abandoned
from founder.orchestrator.prompt import ask_founder, interview_session

pytestmark = pytest.mark.tier1

QUESTION = "What have you actually built or shipped?"


@contextmanager
def piped(text: str = ""):
    """A prompt session reading ``text`` as keystrokes, writing nowhere."""
    with create_pipe_input() as pipe:
        pipe.send_text(text)
        yield interview_session(input=pipe, output=DummyOutput())


# -- the fallback, which is what the test suite and any pipe gets ----------


def test_an_answer_far_past_the_terminals_line_limit_arrives_whole(monkeypatch):
    # 4KB, four times the canonical-mode ceiling. This is the pasted LinkedIn
    # About section the whole change exists to accept.
    pasted = "I shipped a payments integration. " * 120
    monkeypatch.setattr("sys.stdin", io.StringIO(pasted + "\n"))

    assert ask_founder(QUESTION) == pasted.strip()


def test_a_blank_answer_is_an_answer(monkeypatch):
    # A founder who does not want to answer should move past the question
    # rather than invent something.
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))

    assert ask_founder(QUESTION) == ""


def test_the_end_of_input_ends_the_interview_rather_than_crashing_it(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    with pytest.raises(Abandoned):
        ask_founder(QUESTION)


def test_an_interrupt_ends_the_interview(monkeypatch):
    class Interrupting(io.StringIO):
        def readline(self):
            raise KeyboardInterrupt

    monkeypatch.setattr("sys.stdin", Interrupting())

    with pytest.raises(Abandoned):
        ask_founder(QUESTION)


def test_the_question_is_shown_before_the_answer_is_read(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("something\n"))

    ask_founder(QUESTION)

    assert QUESTION in capsys.readouterr().out


# -- the terminal path, which is where the limit actually lifts -------------


def test_enter_submits_the_answer():
    with piped("shipped a payments integration\r") as session:
        assert session.prompt() == "shipped a payments integration"


def test_alt_enter_starts_a_new_line_instead_of_submitting():
    # The reverse of prompt_toolkit's multiline default, which submits on
    # Alt+Enter and inserts on Enter. Left alone, the default would submit at
    # the first newline of a pasted paragraph — the exact input being fixed.
    with piped("first line\x1b\rsecond line\r") as session:
        assert session.prompt() == "first line\nsecond line"


def test_a_pasted_newline_does_not_submit_the_answer():
    # Bracketed paste is a distinct event from a keypress, so a paste keeps
    # its own newlines and only the founder's Enter ends the answer.
    with piped("") as session:
        session.input.send_bytes(b"\x1b[200~one\ntwo\x1b[201~\r")
        assert session.prompt() == "one\ntwo"


def test_the_terminal_session_reads_more_than_a_terminal_line_buffer_holds():
    pasted = "a" * 4096

    with piped("") as session:
        session.input.send_bytes(b"\x1b[200~" + pasted.encode() + b"\x1b[201~\r")
        assert session.prompt() == pasted


def test_ctrl_c_at_the_terminal_ends_the_interview():
    with piped("\x03") as session:
        with pytest.raises(KeyboardInterrupt):
            session.prompt()


def test_ctrl_d_on_an_empty_answer_ends_the_interview():
    with piped("\x04") as session:
        with pytest.raises(EOFError):
            session.prompt()


def test_enter_is_bound_rather_than_left_to_the_multiline_default():
    # Guards the binding itself: multiline=True with no binding is the broken
    # configuration, and it looks identical until someone pastes a paragraph.
    with piped("") as session:
        bindings = session.app.key_bindings.get_bindings_for_keys((Keys.ControlM,))

    assert bindings, "Enter must be bound explicitly, not left to the default"


def _prompt_within(session, seconds: float = 5.0):
    """Read one answer, failing rather than hanging if the key does nothing.

    A key that is swallowed leaves ``prompt`` waiting for input that is never
    coming. Off the main thread that is a test which fails in five seconds;
    on it, it is a suite that never finishes.
    """
    outcome: dict = {}

    def read() -> None:
        try:
            outcome["answer"] = session.prompt()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            outcome["error"] = exc

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(seconds)

    assert not thread.is_alive(), "the prompt is still waiting: the key did nothing"
    if "error" in outcome:
        raise outcome["error"]
    return outcome["answer"]


def test_ctrl_z_ends_the_interview_rather_than_being_swallowed():
    # Not a suspend. A suspended job dies with SIGHUP when its terminal
    # closes, which is exactly what a founder pressing this key is about to
    # do — so it exits the way Ctrl-D does, leaving nothing behind to kill.
    with piped("\x1a") as session:
        with pytest.raises(EOFError):
            _prompt_within(session)


def test_ctrl_z_mid_answer_still_ends_the_interview():
    # The founder is halfway through typing when they decide to stop. What
    # they had typed is not an answer, and what they answered before it is
    # already stored.
    with piped("half a thought\x1a") as session:
        with pytest.raises(EOFError):
            _prompt_within(session)

