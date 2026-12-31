"""When a person has said enough to translate. No models here, so tests run it on its own.

Two ways a piece of speech is let go:
- He pauses. Work starts GUESS_MS into the pause and is kept only if he is still quiet at PAUSE_MS, so most of the
  time the models take is hidden inside the pause itself.
- He does not pause. `cut` finds the end of a sentence he has already moved past, so a long story comes out as he
  tells it and not after it.
"""
FRAME_MS = 32
GUESS_MS = 96
PAUSE_MS = 288            # 288 ms silence commits the guessed utterance (was 352 ms)
LEAD_FRAMES = 10          # 0.3 s from before the first loud frame: a soft first consonant
MIN_SPEECH_MS = 160       # a cough or a key press is shorter
LOOK_EVERY_MS = 384       # how often a run-on is read for a finished sentence
LONG_MS, TOO_LONG_MS = 1800, 6000


class Turns:
    """Fed one 32 ms frame and whether it is speech; answers what to do now."""

    def __init__(self):
        self.lead, self.frames = [], []
        self.voiced = self.quiet = self.looked = 0
        self.guessed = False

    def feed(self, frame, speech):
        if not self.frames:
            self.lead = (self.lead + [frame])[-LEAD_FRAMES:]
            if not speech:
                return None
            self.frames, self.lead = self.lead, []
            self.voiced, self.quiet, self.looked, self.guessed = FRAME_MS, 0, 0, False
            return None
        self.frames.append(frame)
        if speech:
            self.voiced += FRAME_MS
            self.quiet = 0
            if self.guessed:
                self.guessed = False
                return "resumed"
            ms = len(self.frames) * FRAME_MS
            if ms >= LONG_MS and ms - self.looked >= LOOK_EVERY_MS:
                self.looked = ms
                return "look"
            return None
        self.quiet += FRAME_MS
        if self.quiet >= PAUSE_MS:
            return "end" if self.voiced >= MIN_SPEECH_MS else "drop"
        if self.quiet >= GUESS_MS and not self.guessed and self.voiced >= MIN_SPEECH_MS:
            self.guessed = True
            return "guess"
        return None

    def take(self, count=None):
        """The speech so far, or its first `count` frames with the rest kept as the start of what comes next."""
        out = self.frames[:count]
        self.frames = self.frames[count:] if count else []
        self.looked, self.guessed = 0, False
        if not self.frames:
            self.voiced = self.quiet = 0
        return out


def cut(words, ms):
    """How many of `words` ({text, timestamp}) are a finished piece, or 0. Two words must follow it: the reader changes
    its mind about the last ones. Past TOO_LONG_MS a comma will do, and then any word."""
    last = len(words) - 2
    ends = lambda marks: next((i for i in range(last, 2, -1) if words[i - 1]["text"].rstrip("\"')").endswith(marks)), 0)
    return ends((".", "?", "!")) or (ends((",", ";", ":")) or (last if last > 3 else 0) if ms >= TOO_LONG_MS else 0)
