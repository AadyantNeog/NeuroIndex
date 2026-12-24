"""Use the answer-writing language model itself to check a sentence against its source."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from neuroindex.verify.claims import CONTRADICTED, NOT_ENOUGH, SUPPORTED

URL, MODEL = "http://127.0.0.1:11434", "qwen3.5:4b"
LABEL = {"type": "string", "enum": [SUPPORTED, CONTRADICTED, NOT_ENOUGH]}
RULES = f"""You check whether a source supports a sentence from a summary. Judge only by the source, \
not by what you know.

- {SUPPORTED}: the source states everything the sentence says. Rewording is fine.
- {CONTRADICTED}: the source shows that something in the sentence is wrong.
- {NOT_ENOUGH}: part of the sentence is not stated in the source, even if it sounds likely."""
# Ways of asking. "direct" wants only the verdict. "stepwise" makes the model write down what the
# source says and what does not match before it commits to one.
_STEPS = """

First copy the part of the source closest to the sentence. Then compare them piece by piece: who or \
what each statement is about, the direction of each result, numbers, conditions, reasons and scope. \
Write down any piece that differs or is missing, or "none". Only then give the verdict."""
_STEP_FIELDS = {"closest_text": {"type": "string"}, "differences": {"type": "string"},
                "verdict": LABEL}
PROMPTS = {
    "direct": (RULES, {"verdict": LABEL}),
    "stepwise": (RULES + _STEPS, _STEP_FIELDS),
    # Written after reading the false alarms of "stepwise": many only said the sentence left
    # something out, which is what a summary is supposed to do.
    "stepwise_omissions": (RULES + """

A summary may leave things out. A detail, number or condition that is in the source but not in the \
sentence is never a problem, and neither is a more general or reworded way of saying the same thing. \
Only look for things the sentence says that the source does not.""" + _STEPS.replace(
        "Write down any piece that differs or is missing", "Write down anything the sentence says that "
        "the source does not say or says differently"), _STEP_FIELDS),
}


class LLMChecker:
    def __init__(self, style: str = "stepwise", url: str = URL, model: str = MODEL,
                 workers: int = 6) -> None:
        self.system, fields = PROMPTS[style]
        self.schema = {"type": "object", "properties": fields, "required": list(fields)}
        self.url, self.model, self.workers = url, model, workers

    def _one(self, item: tuple[str, str]) -> dict:
        source, sentence = item
        body = {"model": self.model, "stream": False, "think": False, "format": self.schema,
                "keep_alive": "10m",
                "options": {"temperature": 0, "seed": 13, "num_ctx": 2048, "num_predict": 400},
                "messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": f"Source:\n{source}\n\nSentence: {sentence}"}]}
        request = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=240) as response:
            content = json.load(response)["message"]["content"]
        try:
            reply = json.loads(content)
            if reply["verdict"] in LABEL["enum"]:
                return reply
        except (ValueError, KeyError, TypeError):
            pass
        # A cut-off or malformed reply is not a clean bill of health, so it must not pass.
        return {"verdict": NOT_ENOUGH, "failed": True}

    def check(self, sources: Sequence[str], sentences: Sequence[str]) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, zip(sources, sentences)))


class DoubleChecker:
    """Flag a sentence only if two differently worded checks both object.

    The second check runs only on sentences the first one flags, so it costs little. It removes
    about half of the false alarms, because the two prompts rarely misread the same good sentence.
    """

    def __init__(self, url: str = URL, model: str = MODEL, workers: int = 6) -> None:
        self.first = LLMChecker("stepwise", url, model, workers)
        self.second = LLMChecker("stepwise_omissions", url, model, workers)

    def check(self, sources: Sequence[str], sentences: Sequence[str]) -> list[dict]:
        replies = self.first.check(sources, sentences)
        doubted = [i for i, r in enumerate(replies) if r["verdict"] != SUPPORTED]
        again = self.second.check([sources[i] for i in doubted], [sentences[i] for i in doubted])
        for i, reply in zip(doubted, again):
            replies[i] = {**reply, "first_verdict": replies[i]["verdict"]}
        return replies
