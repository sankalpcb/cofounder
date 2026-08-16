"""The hand-labelled corpus tier 4 is gated on, and the judge each measurement is about.

Spec section 6 states the gate and ``calibration.py`` enforces it: no tier-4
number until roughly twenty hand-labelled outputs show the judge agreeing with
a human. What neither of them provided was any way to *file* a label.
``CALIBRATIONS`` was an empty dict literal and ``Judge.calibrate`` took its
samples as a function argument, so the twenty labels the whole tier waits on
had nowhere to come from and nowhere to live. Section 7 called the labels "the
next piece of work, not more code", which was true of the labels and not of
the place to put them. This is that place.

Two things are stored per rubric, and the split between them is the point:

- **The labels are the asset.** A human read an output and made a judgement.
  That is slow to produce, it does not expire, and it belongs in version
  control where it can be reviewed and disagreed with.
- **The agreement is derived.** It is what happened when one particular judge
  graded that corpus, and it says nothing whatever about a different judge.

So every measurement carries a fingerprint of the judge behind it: the model,
the system prompt, and the wording of the scale itself. Sharpen a rubric's
labels — the most likely repair after reading a disagreement — and the old
agreement stops being evidence about anything, because it counted how often a
human and a model picked the same word from a list of words that has since
changed. A stale measurement is kept and marked rather than deleted: the
labels underneath it are still good, and re-measuring is one command.

**Outputs are collected as the system is used.** A corpus of twenty ideation
outputs is not something anyone sits down and writes; it is what twenty runs
leave behind. ``collect`` is called by the commands that produce gradable
work, so the corpus fills from ordinary use and labelling is a separate,
model-free sitting that costs nothing and needs no keys.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from founder.evals.calibration import Calibration, Pair
from founder.evals.judge import SYSTEM_PROMPT, Rubric

#: Where the corpus lives by default, relative to wherever ``founder`` is run.
#: A directory in the repo rather than a database table: hand labels are an
#: artefact of the project, not of one founder's memory, and the review that
#: keeps them honest is a diff.
DEFAULT_ROOT = Path("calibration")


class LabelError(Exception):
    """Raised when a label does not belong to the scale it was filed against."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _digest(text: str) -> str:
    """A short, stable fingerprint of some text. Not a security boundary."""
    return sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class JudgeFingerprint:
    """What a measured agreement is actually evidence about.

    Not the rubric, and not the system: one model, running one system prompt,
    choosing from one particular set of glossed labels. All three are things
    that get edited, and editing any of them invalidates the measurement while
    leaving every file on disk looking exactly as it did.
    """

    model_id: str
    #: Digest of the judge's system prompt, not the prompt itself. The stored
    #: file is read by humans and a wall of prompt in the middle of it buries
    #: the labels, which are the part worth reading.
    prompt: str
    #: Digest of the rubric's question and its glossed scale, together. The
    #: question decides what is being asked; the glossary decides what the
    #: answers mean. A change to either is a change to what was measured.
    scale: str

    @classmethod
    def of(cls, rubric: Rubric, model_id: str) -> "JudgeFingerprint":
        return cls(
            model_id=model_id,
            prompt=_digest(SYSTEM_PROMPT),
            scale=_digest(f"{rubric.question}\n{rubric.glossary}"),
        )

    def differs_from(self, other: "JudgeFingerprint") -> str | None:
        """What changed since ``other`` was measured, in a sentence, or None.

        Names the part that moved rather than saying "stale". A rubric whose
        wording was sharpened and a rubric now graded by a different model are
        both stale and are fixed by the same command, but only one of them is
        a surprise worth investigating.
        """
        if self.model_id != other.model_id:
            return (
                f"was measured against {other.model_id}, and the judge now runs "
                f"{self.model_id}"
            )
        if self.scale != other.scale:
            return (
                "was measured against an earlier wording of this rubric, so its "
                "labels were chosen from a scale that has since changed"
            )
        if self.prompt != other.prompt:
            return "was measured before the judge's instructions were edited"
        return None

    def as_json(self) -> dict:
        return {"model_id": self.model_id, "prompt": self.prompt, "scale": self.scale}

    @classmethod
    def from_json(cls, raw: dict) -> "JudgeFingerprint":
        return cls(model_id=raw["model_id"], prompt=raw["prompt"], scale=raw["scale"])


@dataclass(frozen=True)
class Entry:
    """One output collected for grading, and the label a human gave it.

    ``produced_by`` is provenance, for the reason section 3 gives about every
    other stored row: a corpus of anonymous text cannot be audited later, and
    "which command wrote this" is the difference between a real output and
    something pasted in to pad the count towards twenty.
    """

    output: str
    produced_by: str
    collected_at: datetime
    label: str | None = None
    labelled_at: datetime | None = None

    @property
    def is_labelled(self) -> bool:
        return self.label is not None

    def as_json(self) -> dict:
        return {
            "output": self.output,
            "produced_by": self.produced_by,
            "collected_at": self.collected_at.isoformat(),
            "label": self.label,
            "labelled_at": self.labelled_at.isoformat() if self.labelled_at else None,
        }

    @classmethod
    def from_json(cls, raw: dict) -> "Entry":
        labelled_at = raw.get("labelled_at")
        return cls(
            output=raw["output"],
            produced_by=raw["produced_by"],
            collected_at=datetime.fromisoformat(raw["collected_at"]),
            label=raw.get("label"),
            labelled_at=datetime.fromisoformat(labelled_at) if labelled_at else None,
        )


@dataclass(frozen=True)
class Measurement:
    """One judge's agreement with the humans who labelled this corpus."""

    pairs: tuple[Pair, ...]
    judge: JudgeFingerprint
    measured_at: datetime

    def calibration(self, rubric: str, current: JudgeFingerprint | None) -> Calibration:
        """This measurement as a calibration, stale-marked if the judge moved.

        ``current`` is optional because a reader who cannot resolve the judge
        in use — no provider configured, say — is in no position to claim the
        measurement is current either. That case is treated as stale rather
        than as trusted, on the principle the rest of tier 4 runs on: the
        burden is on the number to earn its way out, not on the reader to
        disprove it.
        """
        if current is None:
            reason = "cannot be checked against the judge in use, because none resolved"
        else:
            reason = current.differs_from(self.judge)
        return Calibration.over(rubric, self.pairs, stale_reason=reason)

    def as_json(self) -> dict:
        return {
            "measured_at": self.measured_at.isoformat(),
            "judge": self.judge.as_json(),
            "pairs": [list(pair) for pair in self.pairs],
        }

    @classmethod
    def from_json(cls, raw: dict) -> "Measurement":
        return cls(
            pairs=tuple((hand, judged) for hand, judged in raw["pairs"]),
            judge=JudgeFingerprint.from_json(raw["judge"]),
            measured_at=datetime.fromisoformat(raw["measured_at"]),
        )


@dataclass(frozen=True)
class LabelBook:
    """One rubric's corpus: the outputs, the labels, and the last measurement.

    Immutable, and every operation returns a new book. The caller saves after
    each one, which is what makes an abandoned labelling session keep what it
    filed — the same bargain ``onboarding`` strikes with a half-finished
    interview, for the same reason: the alternative punishes stopping, and a
    person who is told they must label twenty or nothing labels nothing.
    """

    rubric: str
    entries: tuple[Entry, ...] = ()
    measurement: Measurement | None = None

    @property
    def unlabelled(self) -> tuple[Entry, ...]:
        return tuple(entry for entry in self.entries if not entry.is_labelled)

    @property
    def labelled(self) -> tuple[Entry, ...]:
        return tuple(entry for entry in self.entries if entry.is_labelled)

    @property
    def samples(self) -> list[tuple[str, str]]:
        """(output, hand label), which is what ``Judge.calibrate`` takes."""
        return [(entry.output, entry.label) for entry in self.labelled]  # type: ignore[misc]

    def collect(self, output: str, *, produced_by: str, at: datetime | None = None) -> "LabelBook":
        """Add an output to be labelled, ignoring one already held.

        Deduplicated on the output text. Running the same command twice over
        an unchanged store produces the same text, and a corpus that counted
        it twice would reach twenty without twenty judgements behind it — the
        gate would open on the strength of a repeated keystroke.
        """
        if any(entry.output == output for entry in self.entries):
            return self
        entry = Entry(output=output, produced_by=produced_by, collected_at=at or _now())
        return replace(self, entries=self.entries + (entry,))

    def label(
        self, output: str, hand_label: str, *, scale: Iterable[str], at: datetime | None = None
    ) -> "LabelBook":
        """Record a human's label for one collected output.

        A label off the scale is refused rather than stored, for the reason
        ``Judge.calibrate`` already refuses one: a human who typed "meh"
        against a three-point scale has made a typo, and a typo counted as a
        disagreement drags the measured agreement down in a way no amount of
        rewording the rubric can fix.
        """
        values = tuple(scale)
        if hand_label not in values:
            raise LabelError(
                f"{hand_label!r} is not on this rubric's scale ({', '.join(values)})"
            )
        if not any(entry.output == output for entry in self.entries):
            raise LabelError("that output is not in this corpus, so there is nothing to label")

        labelled_at = at or _now()
        entries = tuple(
            replace(entry, label=hand_label, labelled_at=labelled_at)
            if entry.output == output
            else entry
            for entry in self.entries
        )
        return replace(self, entries=entries)

    def measured(self, measurement: Measurement) -> "LabelBook":
        return replace(self, measurement=measurement)

    def calibration(self, current: JudgeFingerprint | None) -> Calibration | None:
        """The stored measurement as a calibration, or None if never measured.

        None and "measured and untrusted" are different states and stay that
        way: the first says nobody has run the judge over these labels, the
        second says somebody did and it did not agree well enough.
        """
        if self.measurement is None:
            return None
        return self.measurement.calibration(self.rubric, current)

    # -- persistence ------------------------------------------------------

    @staticmethod
    def path_in(root: Path, rubric: str) -> Path:
        return Path(root) / f"{rubric}.json"

    @classmethod
    def load(cls, rubric: str, root: Path | None = None) -> "LabelBook":
        """Read this rubric's corpus, or an empty one if it has never been written.

        A missing file is the starting state, not an error: the first thing
        anybody does is collect into a corpus that does not exist yet.
        """
        path = cls.path_in(root or DEFAULT_ROOT, rubric)
        if not path.exists():
            return cls(rubric=rubric)
        raw = json.loads(path.read_text(encoding="utf-8"))
        measurement = raw.get("measurement")
        return cls(
            rubric=raw["rubric"],
            entries=tuple(Entry.from_json(entry) for entry in raw.get("entries", ())),
            measurement=Measurement.from_json(measurement) if measurement else None,
        )

    def save(self, root: Path | None = None) -> Path:
        """Write the corpus back, creating the directory if it is the first write."""
        path = self.path_in(root or DEFAULT_ROOT, self.rubric)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "rubric": self.rubric,
            "entries": [entry.as_json() for entry in self.entries],
            "measurement": self.measurement.as_json() if self.measurement else None,
        }
        # Indented and newline-terminated because this file is reviewed in a
        # diff. A single-line JSON blob would make every added label look like
        # the whole corpus was rewritten.
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def collect_into(
    rubric: str, output: str, *, produced_by: str, root: Path | None = None
) -> LabelBook:
    """Load, collect one output, save. The whole capture path, in one call."""
    book = LabelBook.load(rubric, root).collect(output, produced_by=produced_by)
    book.save(root)
    return book
