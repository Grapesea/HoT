"""Read a declared A–E answer to the target question in a saved AQuA prompt."""
from collections import Counter
from dataclasses import dataclass
import re


POLICY = "aqua-explicit-target-choice-v2"


@dataclass(frozen=True)
class Decision:
    answer: str | None
    reason: str
    evidence: str = ""


_WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_COMMON = set("""about after also amount answer are can choice choices correct each
find for from given has have how into many new number numbers one only options
question same should solution solve some than that the their them then there these
they this those total two use using value was were what when where which will with
would your""".split())
_CUE = re.compile(r"\b(?:(?:final|correct)\s+)?(?:answer|choice|option)\s*"
                  r"(?:is\b\s*[:=]?|[:=])\s*(?:(?:option|choice)\s+)?", re.I)
_FINAL = re.compile(r"(?:^|\n)\s*(?:[✅✔]\s*)?(?:final(?:\s+correct)?\s+answer|correct\s+answer)\s*:\s*", re.I)
_LABEL = re.compile(r"^\s*(?:\(\s*([a-e])\s*\)|([a-e])\)|([a-e])(?=$|[.!:,?\s]))", re.I)
_OPTION = re.compile(r"(?:^|\s)\(([a-e])\)\s*", re.I)
_OTHER_LABEL = re.compile(r"\([a-e]\)|\b(?:or|and)\s+(?:option\s+)?[a-e]\b", re.I)
_QUALIFIER = re.compile(r"\b(?:but|however|unless|if|assuming|maybe|perhaps|incorrect|wrong|mistake|"
                        r"typo|mislabeled|instead|not\s+(?:listed|among|correct|accurate)|"
                        r"not\s+(?:an|the|one of the)\s+(?:given\s+)?(?:choice|option))\b", re.I)
_NEGATED_CUE = re.compile(r"\b(?:not|(?:do\s+not|don't)\s+think|whether|maybe|perhaps|assume|assuming|if)\s+"
                          r"(?:(?:that|the|my)\s+)*$", re.I)
_WITHDRAWAL = re.compile(r"(?:^|[\s(,.;:—-])(?:no[.! ,]|is\s+not\b|cannot\s+be\b|isn't\b)", re.I)
_EXPLICIT_FINAL = re.compile(r"^\s*(?:[✅✔]\s*)?(?:final\s+answer|answer)\s*:", re.I)
_QUESTION = re.compile(r"^(?:[-*]\s*)?(?:(?:next|new)\s+)?(?:q|question)\s*(?:\d+\s*)?[:：]\s*", re.I)
_WRAPPER = re.compile(r"\\(?:text|mathrm|mathbf|textbf|boxed|fbox)\s*\{([^{}]*)\}")
_NONE_OPTIONS = {"none", "none of these", "none of the above", "none of them"}


def clean(text):
    text = re.sub(r"(?m)^[ \t]*(?:(?:>|#{1,6})[ \t]*)+", "", text)
    text = text.replace("**", "").replace("__", "").replace(chr(96), "").replace("$", "")
    text = re.sub(r"\\(?:\(|\)|\[|\])", "", text)
    text = re.sub(r"\\(?:[,;! ]|quad\b|qquad\b)", " ", text).replace(r"\%", "%")
    while True:
        text, count = _WRAPPER.subn(r"\1", text)
        if not count:
            break
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in _COMMON and (len(w) > 1 or w.isdigit())]


def option_text(text):
    return " ".join(text.lower().split()).strip(".! ")


def parse_end(text, options):
    headings = list(_FINAL.finditer(text))
    end = text[headings[-1].end():] if headings else text
    lines = end.strip().splitlines()
    if not lines:
        return Decision(None, "no_explicit_choice")

    last = lines[-1]
    cues = list(_CUE.finditer(last))
    body = last[cues[-1].end():] if cues else last
    if cues and _NEGATED_CUE.search(last[:cues[-1].start()]):
        return Decision(None, "ambiguous_or_withdrawn", last[-180:])
    body = re.sub(r"^(?:[-*•✅✔]\s*)?(?:(?:option|choice)\s+)?", "", body, flags=re.I)
    match = _LABEL.match(body)

    if not match and cues:
        # "Final answer: (b) 6 (Correction: the correct answer is 6)" reaffirms B.
        previous = _LABEL.match(last)
        if previous:
            label = next(g.upper() for g in previous.groups() if g)
            if (option_text(body.rstrip(" )")) == option_text(options[label])
                    and re.fullmatch(r"\s*" + re.escape(options[label]) + r"\s*\(\s*correction:\s*(?:the\s+)?",
                                     last[previous.end():cues[-1].start()], re.I)):
                return Decision(label, "explicit_choice", last[:180])

    if not match:
        return Decision(None, "no_explicit_choice", last[-180:])
    label = next(g.upper() for g in match.groups() if g)
    suffix = body[match.end():].strip()
    # Never read the article in "the answer is a number" as a bare choice.
    explains_choice = re.match(r"^(?:[,.:—-]\s*)?(?:because|since)\s+", suffix, re.I)
    if match.group(3) and suffix.strip(".!") and not explains_choice and option_text(suffix) != option_text(options[label]):
        return Decision(None, "no_explicit_choice", last[-180:])

    if not cues and len(lines) > 1:
        preceding = []
        for line in reversed(lines[:-1]):
            prior = re.match(r"^(?:[-*]\s*)?\(([a-e])\)", line, re.I)
            if not prior:
                break
            preceding.append(prior.group(1).upper())
        # A repeated choice following a complete list or an explicit correction is a declaration.
        if preceding and not (set(preceding) == set(options) or _CUE.search(lines[-2])):
            return Decision(None, "ambiguous_or_withdrawn", last[-180:])

    value = option_text(options[label])
    none_explained = (value in _NONE_OPTIONS and
                      re.match(r"^" + re.escape(value) + r"\s*\((?:since|because|as)\b", suffix, re.I))
    if (_OTHER_LABEL.search(suffix) or _WITHDRAWAL.search(suffix.split("(", 1)[0]) or "?" in suffix or
            (_QUALIFIER.search(suffix) and not (none_explained and
             not re.search(r"\b(?:but|however|incorrect|wrong|maybe|if|instead)\b", suffix, re.I)))):
        return Decision(None, "ambiguous_or_withdrawn", last[-180:])
    return Decision(label, "explicit_choice", body[:180])


def split_question(block):
    stem, sep, choices = block.partition("Answer Choices:")
    if not sep:
        raise ValueError("Expected a recorded AQuA question with labeled choices")
    labels = list(_OPTION.finditer(choices))
    if [m.group(1).lower() for m in labels] != list("abcde"):
        raise ValueError("Expected five ordered option labels")
    stops = [m.start() for m in labels[1:]] + [len(choices)]
    options = {m.group(1).upper(): choices[m.end():stop].strip() for m, stop in zip(labels, stops)}
    return stem.strip(), options


class TargetChoiceParser:
    def __init__(self, prompt):
        blocks = re.split(r"(?m)^Q:\s*", prompt)[1:]
        if not blocks:
            raise ValueError("No target question in recorded prompt")
        questions = [split_question(b.split("\nA:", 1)[0]) for b in blocks]
        self.target = len(questions) - 1
        self.options = questions[-1][1]
        stems = [words(stem) for stem, _ in questions]
        self.terms = [{w for w in tokens if w.isalpha() and len(w) > 2} for tokens in stems]
        frequencies = Counter(w for terms in self.terms for w in terms)
        self.unique = [{w for w in terms if frequencies[w] == 1} for terms in self.terms]
        self.numbers = [set(re.findall(r"\d+(?:\.\d+)?", stem + " " + " ".join(opts.values())))
                        for stem, opts in questions]
        self.phrases = [set(zip(tokens, tokens[1:], tokens[2:])) for tokens in stems]
        self.stems = [re.sub(r"\W+", " ", stem.lower()).strip() for stem, _ in questions]
        self.option_signatures = [{(k, tuple(_WORD.findall(v.lower()))) for k, v in opts.items()}
                                  for _, opts in questions]

    def topic(self, line):
        """Identify a prompt question only with corroborating stem terms or copied choices."""
        tokens = words(line)
        terms = set(tokens)
        triples = set(zip(tokens, tokens[1:], tokens[2:]))
        norm = re.sub(r"\W+", " ", line.lower()).strip()
        scores = {}
        for i, stem in enumerate(self.stems):
            unique = terms & self.unique[i]
            lexical = terms & self.terms[i]
            numbers = terms & self.numbers[i]
            phrases = triples & self.phrases[i]
            if stem and stem in norm:
                scores[i] = 1000
            elif unique and (len(lexical) >= 2 or numbers or phrases):
                scores[i] = 2 * len(unique) + len(lexical) + min(3, len(numbers)) + 3 * min(2, len(phrases))

        # A line referring explicitly to a problem's stem takes priority over pasted options.
        if not scores:
            labels = list(_OPTION.finditer(line))
            if len(labels) >= 3:
                stops = [m.start() for m in labels[1:]] + [len(line)]
                pairs = {(m.group(1).upper(), tuple(_WORD.findall(line[m.end():stop].lower())))
                         for m, stop in zip(labels, stops)}
                scores = {i: len(pairs & sig) for i, sig in enumerate(self.option_signatures)
                          if len(pairs & sig) >= 3}
        best = max(scores.values(), default=0)
        winners = [i for i, score in scores.items() if score == best]
        return winners[0] if len(winners) == 1 else None

    def parse(self, text, finish_reason="stop"):
        if finish_reason == "length":
            return Decision(None, "length_limit")
        if finish_reason != "stop":
            raise ValueError(f"Unexpected finish reason: {finish_reason}")
        current = self.target
        segment = []
        previous = ""
        for line in clean(text).splitlines():
            topic = self.topic(line)
            if topic is None and _QUESTION.match(line):
                topic = -1
            if topic is not None and topic != current:
                if current == self.target:
                    previous = "\n".join(segment)
                segment = []
                current = topic
            segment.append(line)
        if current == self.target:
            return parse_end("\n".join(segment), self.options)

        # A pre-switch conclusion may vote if its final line identifies the target.
        decision = parse_end(previous, self.options)
        if decision.answer:
            lines = previous.splitlines()
            last = lines[-1]
            own_topic = self.topic(last) == self.target
            final_heading = _EXPLICIT_FINAL.match(last) or (len(lines) > 1 and _FINAL.fullmatch(lines[-2]))
            if own_topic or (final_heading and len(set(_OPTION.findall(last.lower()))) <= 1):
                return Decision(decision.answer, "target_before_switch", last[-180:])
        tail = " ".join(segment)[-180:]
        return Decision(None, "off_target", tail)
