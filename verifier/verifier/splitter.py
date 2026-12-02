"""Structure-aware, math- and <think>-safe step segmentation for reasoning paths."""
from __future__ import annotations
from dataclasses import dataclass
import re

DEFAULT_SPLITTER = 'structured'
VALID_SPLITTERS = ('structured', 'paragraph', 'sentence', 'hybrid')
VALID_THINK_MODES = ('auto', 'prefer_answer', 'prefer_think', 'strip_tags')

# Matches <think>, </think>, and small-model spacing/tokenization glitches like < think > or <thi nk>.
_THINK_TAG_RE = re.compile(r'<\s*(/)?\s*thi\s*nk\s*>', re.IGNORECASE)

# Atomic spans that must not be split internally by line or sentence boundaries.
_FENCED_CODE_RE = re.compile(r'```[\s\S]*?```')
_LATEX_ENV_RE = re.compile(r'\\begin\{([a-zA-Z*]+)\}[\s\S]*?\\end\{\1\}')
_DISPLAY_DOLLAR_RE = re.compile(r'\$\$[\s\S]*?\$\$')
_DISPLAY_BRACKET_RE = re.compile(r'\\\[[\s\S]*?\\\]')
_INLINE_PAREN_MATH_RE = re.compile(r'\\\([\s\S]*?\\\)')
_BOXED_RE = re.compile(r'\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}')
# Inline TeX $...$: disallow currency like "$4.50 each and $1.25" by requiring non-space inner bounds,
# single-line scope, and no digit immediately following the closing '$'.
_INLINE_DOLLAR_CANDIDATE_RE = re.compile(r'(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\d$])')

# Abbreviations, titles, references, multi-dot acronyms, and ellipses whose '.' is not sentence-final.
_ABBREV_RE = re.compile(
    r'\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|Sr|Jr|St|Mt|vs|v|etc|cf|viz|approx|ca|est'
    r'|Fig|Figs|Eq|Eqs|Sec|Secs|Ch|No|Nos|Vol|pp|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.'
    r'|\b(?:e\.g|i\.e|et\s+al)\.'
    r'|(?:\b[A-Za-z]\.){2,}'
    r'|\.{2,}',
    re.IGNORECASE,
)
# List-item prefixes at start of text/line or right after sentence-ending punctuation (e.g. "1. First. 2. Next.").
_INLINE_LIST_MARKER_RE = re.compile(
    r'(?:^|(?<=\n)|(?<=[.!?。！？]\s)|(?<=[.!?。！？]\s\s))([ \t]*(?:\d{1,3}|[A-Za-z]))\.(?=\s)'
)
# Factorial 'n!' before operators/lowercase words is not an exclamation sentence end.
_FACTORIAL_RE = re.compile(r'(?<=\d)!(?=\s*(?:[a-z=+\-*/^),<>]|$))')

# Explicit step headers at line start: "Step 1:", "## Step 1: Title", "**Step 1**", "[Step 1]", "第一步：".
_EXPLICIT_STEP_LINE_RE = re.compile(
    r'(?:^|\n)(?=[ \t]*(?:'
    r'(?:#{1,6}[ \t]+)(?:\*{1,2}[ \t]*)?\[?(?:Step|Stage|Part)[ \t]+\d+\]?(?:[ \t]*[:.\-—)）\]])?(?:[ \t]*\*{1,2})?'
    r'|(?:\*{1,2}[ \t]*)\[?(?:Step|Stage|Part)[ \t]+\d+\]?(?:[ \t]*[:.\-—)）\]])?[ \t]*\*{1,2}'
    r'|\[(?:Step|Stage|Part)[ \t]+\d+\]'
    r'|(?:Step|Stage|Part)[ \t]+\d+[ \t]*(?:[:.\-—)）]|\n|$)'
    r'|(?:#{1,6}[ \t]+)?第[ \t]*[一二三四五六七八九十百零\d]+[ \t]*[步阶段][ \t]*(?:[：:.\-、)）]|\n|$)'
    r'))',
    re.IGNORECASE,
)
_ORDERED_LIST_LINE_RE = re.compile(
    r'(?:^|\n)(?=[ \t]*(?:\d{1,3}[.)、]|[(（]\d{1,3}[)）])[ \t]+\S)'
)
_BULLET_LIST_LINE_RE = re.compile(
    r'(?:^|\n)(?=[ \t]*[-*•][ \t]+(?![\d.]+\s*[=+\-*/])\S)'
)

# Sentence split patterns (applied after span & abbreviation masking).
# English [.!?] requires whitespace and a plausible sentence/equation starter (including lowercase eq like "x = 5").
# CJK [。！？] allows zero whitespace.
_SENTENCE_SPLIT_RE = re.compile(
    r'(?:(?<=[.!?])|(?<=[.!?][\'")\]}]))\s+(?=[A-Z0-9$\(\\\-\u4e00-\u9fff\'"]|[a-z](?:_\w+)?\s*[=+\-*/^<>≤≥])'
    r'|(?:(?<=[。！？])|(?<=[。！？][”’）)\]】』]))\s*(?=\S)'
)

_TRAILING_CONCLUSION_RE = re.compile(
    r'^(?:therefore|thus|hence|so|consequently|in\s+conclusion|final\s+answer|the\s+answer|answer\b'
    r'|\\boxed|\$\\boxed|因此|所以|综上|故|答案)',
    re.IGNORECASE,
)
_BARE_ANSWER_STUB_RE = re.compile(
    r'^(?:therefore|thus|hence|so|final\s+answer|the\s+answer|answer|option|choice'
    r'|\\boxed|\$\\boxed|因此|所以|答案|选)\b',
    re.IGNORECASE,
)
_CLOSING_POLITENESS_RE = re.compile(
    r'^(?:i\s+hope\s+(?:it|this)\s+is\s+correct|hope\s+this\s+helps)[.!]*$',
    re.IGNORECASE,
)
_HORIZONTAL_RULE_RE = re.compile(r'^[ \t]*(?:[-*_][ \t]*){3,}$')
_BARE_HEADING_RE = re.compile(r'^#{1,6}[ \t]+[^\n]+$')

# Leading step/list markers stripped during canonicalization so downstream PRMs do not double-tag "Step 1: Step 1:".
_BOLD_STEP_TITLE_RE = re.compile(
    r'^(?:#{1,6}[ \t]*)?\*{1,2}[ \t]*\[?(?:Step|Stage|Part)[ \t]+\d+\]?[ \t]*[:.\-—)）\]]+[ \t]*([^\n*]+?)\*{1,2}(?=\s|$)',
    re.IGNORECASE,
)
_LEADING_STEP_TAG_RE = re.compile(
    r'^(?:#{1,6}[ \t]*)?(?:\*{1,2}[ \t]*)?(?:'
    r'\[?(?:Step|Stage|Part)[ \t]+\d+\]?(?:[ \t]*[:.\-—)）\]])?(?:[ \t]*\*{1,2})?'
    r'|第[ \t]*[一二三四五六七八九十百零\d]+[ \t]*[步阶段][ \t]*[：:.\-、)）]?'
    r')[ \t]*',
    re.IGNORECASE,
)
_LEADING_LIST_TAG_RE = re.compile(
    r'^(?:(?:\d{1,3}[.)、]|[(（]\d{1,3}[)）])[ \t]+|[-*•][ \t]+(?![\d.]+\s*[=+\-*/]))'
)


@dataclass
class SplitDiagnostics:
    steps: list[str]
    strategy: str
    detected_structure: str
    had_think_tags: bool
    think_action: str
    raw_step_count: int
    merged_step_count: int


def _is_true_inline_tex(match: re.Match[str]) -> bool:
    inner = match.group(1)
    # Reject accidental span across two dollar amounts like "$4.50 each and 2 pens at $1.25"
    # when the interior begins with a number and contains multi-letter English prose without TeX/math operators.
    if re.match(r'^\d', inner) and not re.search(r'[\\=^_{}+*/<>]', inner):
        if re.search(r'\s+[A-Za-z]{2,}\s+', inner):
            return False
    return True


class _SpanProtector:
    """Mask atomic LaTeX/code spans and non-terminal dots before regex splitting."""

    def __init__(self):
        self._spans: list[str] = []

    def _stash(self, text: str) -> str:
        idx = len(self._spans)
        self._spans.append(text)
        return f'\x00SPAN{idx}\x00'

    def mask_blocks_and_inline(self, text: str) -> str:
        for pattern in (_FENCED_CODE_RE, _LATEX_ENV_RE, _DISPLAY_DOLLAR_RE,
                        _DISPLAY_BRACKET_RE, _INLINE_PAREN_MATH_RE, _BOXED_RE):
            text = pattern.sub(lambda m: self._stash(m.group(0)), text)
        text = _INLINE_DOLLAR_CANDIDATE_RE.sub(
            lambda m: self._stash(m.group(0)) if _is_true_inline_tex(m) else m.group(0),
            text,
        )
        return text

    @staticmethod
    def mask_non_sentence_punctuation(text: str) -> str:
        text = _ABBREV_RE.sub(lambda m: m.group(0).replace('.', '\u2024'), text)
        text = _INLINE_LIST_MARKER_RE.sub(r'\1' + '\u2024', text)
        text = _FACTORIAL_RE.sub('\ufe57', text)
        return text

    def restore(self, text: str) -> str:
        text = text.replace('\u2024', '.').replace('\ufe57', '!')
        # Restore in reverse order in case nested patterns were stashed sequentially.
        for idx in range(len(self._spans) - 1, -1, -1):
            text = text.replace(f'\x00SPAN{idx}\x00', self._spans[idx])
        return text


def _is_bare_answer_stub(text: str) -> bool:
    """True when post-</think> text only states the final answer without multi-step reasoning."""
    stripped = text.strip()
    if not stripped:
        return True
    if '\n\n' in stripped or len(stripped) > 160:
        return False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) > 2:
        return False
    if _EXPLICIT_STEP_LINE_RE.search(stripped) or len(_ORDERED_LIST_LINE_RE.findall(stripped)) >= 2:
        return False
    # Multiple arithmetic equations or intermediate calculations indicate real reasoning.
    non_final_eqs = re.findall(r'[+\-*/×÷]\s*\d|\d\s*[+\-*/×÷]', stripped)
    if non_final_eqs:
        return False
    if len(re.findall(r'[.!?。！？](?:\s|$)', stripped)) >= 2 and not _BARE_ANSWER_STUB_RE.match(stripped):
        return False
    return bool(_BARE_ANSWER_STUB_RE.match(stripped)) or len(stripped) <= 60


def _extract_think_segments(text: str, think_mode: str = 'auto') -> tuple[str, bool, str]:
    """Sanitize <think>...</think> (including glitched tags) according to think_mode."""
    if think_mode not in VALID_THINK_MODES:
        raise ValueError(f'Unknown think_mode: {think_mode}')
    matches = list(_THINK_TAG_RE.finditer(text))
    if not matches:
        return text, False, 'none'

    if think_mode == 'strip_tags':
        return _THINK_TAG_RE.sub('\n', text), True, 'strip_tags'

    think_parts: list[str] = []
    outside_parts: list[str] = []
    cursor = 0
    in_think = False
    saw_open = False

    for match in matches:
        chunk = text[cursor:match.start()]
        is_closing = bool(match.group(1))
        if not is_closing:
            if in_think:
                think_parts.append(chunk)
            else:
                outside_parts.append(chunk)
            in_think = True
            saw_open = True
        else:
            if in_think:
                think_parts.append(chunk)
                in_think = False
            elif not saw_open and not think_parts:
                # Prompt-prefixed <think>: completion begins mid-thought and closes with </think>.
                think_parts.append(chunk)
            else:
                outside_parts.append(chunk)
        cursor = match.end()

    tail = text[cursor:]
    if in_think:
        think_parts.append(tail)
    else:
        outside_parts.append(tail)

    think_text = '\n\n'.join(p.strip() for p in think_parts if p.strip())
    outside_text = '\n\n'.join(p.strip() for p in outside_parts if p.strip())

    if not think_text and not outside_text:
        return '', True, 'empty_think'
    if not think_text:
        return outside_text, True, 'discarded_empty_think'
    if not outside_text:
        return think_text, True, 'used_think_only'

    if think_mode == 'prefer_answer':
        return outside_text, True, 'used_outside'
    if think_mode == 'prefer_think':
        if _is_bare_answer_stub(outside_text):
            return f'{think_text}\n\n{outside_text}', True, 'used_think_plus_answer_stub'
        return think_text, True, 'used_think'

    # think_mode == 'auto':
    # 1. If post-</think> only gives a bare final answer while <think> holds the derivation, keep both.
    # 2. If post-</think> already contains substantive guided/step-by-step reasoning, discard <think> scratchpad.
    think_has_multi_step = ('\n' in think_text or len(think_text) > 80)
    if think_has_multi_step and _is_bare_answer_stub(outside_text):
        return f'{think_text}\n\n{outside_text}', True, 'used_think_plus_answer_stub'
    return outside_text, True, 'used_outside'


def _split_sentences_masked(masked_text: str) -> list[str]:
    prepared = _SpanProtector.mask_non_sentence_punctuation(masked_text)
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(prepared) if s.strip()]


def _detach_trailing_conclusion(blocks: list[str]) -> list[str]:
    """Separate a trailing blank-line conclusion paragraph attached to the final explicit step/list item."""
    if not blocks:
        return blocks
    last = blocks[-1]
    paragraphs = [p.strip() for p in re.split(r'\n[ \t]*\n', last) if p.strip()]
    if len(paragraphs) >= 2 and _TRAILING_CONCLUSION_RE.match(paragraphs[-1]):
        body = '\n\n'.join(paragraphs[:-1]).strip()
        if body:
            return blocks[:-1] + [body, paragraphs[-1]]
    return blocks


def _split_by_line_starts(masked_text: str, line_start_re: re.Pattern[str]) -> list[str]:
    starts = [m.start() for m in line_start_re.finditer(masked_text)]
    if not starts:
        return []
    blocks: list[str] = []
    if starts[0] > 0:
        preamble = masked_text[:starts[0]].strip()
        if preamble:
            blocks.append(preamble)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(masked_text)
        chunk = masked_text[start:end].strip()
        if chunk:
            blocks.append(chunk)
    return _detach_trailing_conclusion(blocks)


def _has_valid_ordered_sequence(masked_text: str) -> bool:
    matches = list(re.finditer(r'(?:^|\n)[ \t]*(?:(\d{1,3})[.)、]|[(（](\d{1,3})[)）])[ \t]+\S', masked_text))
    if len(matches) < 2:
        return False
    nums = [int(m.group(1) or m.group(2)) for m in matches]
    return nums[0] in (0, 1) and nums[1] in (nums[0] + 1, 1, 2)


def _canonicalize_step_text(step: str, *, strip_list_marker: bool = False) -> str:
    """Clean whitespace and remove redundant leading 'Step k:' tags while preserving titles and formulas."""
    # Remove any residual <think> markers defensively.
    step = _THINK_TAG_RE.sub('', step)
    lines = [ln.strip() for ln in step.splitlines()]
    # Drop pure horizontal rules.
    lines = [ln for ln in lines if ln and not _HORIZONTAL_RULE_RE.match(ln)]
    if not lines:
        return ''
    text = '\n'.join(lines).strip()

    # Convert "**Step 1: Compute rate**\n..." -> "Compute rate:\n..." without leaving dangling '**'.
    bold_title = _BOLD_STEP_TITLE_RE.match(text)
    if bold_title:
        title = bold_title.group(1).strip()
        rest = text[bold_title.end():].strip()
        if rest:
            sep = '' if title.endswith((':', '：', '.', '!', '?')) else ':'
            text = f'{title}{sep}\n{rest}' if '\n' in text[:bold_title.end() + 1] else f'{title}{sep} {rest}'
        else:
            text = title
    else:
        stripped = _LEADING_STEP_TAG_RE.sub('', text, count=1).strip()
        if stripped:
            text = stripped
        elif re.fullmatch(
            r'(?:#{1,6}[ \t]*)?(?:\*{1,2}[ \t]*)?(?:\[?(?:Step|Stage|Part)[ \t]+\d+\]?|第[ \t]*[一二三四五六七八九十百零\d]+[ \t]*[步阶段])[ \t]*[:.\-—)）\]：、]?[ \t]*(?:\*{1,2})?',
            text,
            re.IGNORECASE,
        ):
            return ''

    if strip_list_marker:
        stripped_list = _LEADING_LIST_TAG_RE.sub('', text, count=1).strip()
        if stripped_list:
            text = stripped_list

    # Strip remaining heading hashes on bare section headers like "### Compute rate" -> "Compute rate".
    if text.startswith('#'):
        text = re.sub(r'^#{1,6}[ \t]+', '', text)

    return text.strip()


def sanitize_step_for_prm(step: str) -> str:
    """Idempotent cleanup ensuring a single step string has no <think> or duplicate 'Step k:' prefix."""
    return _canonicalize_step_text(step, strip_list_marker=False)


_DISCOURSE_FILLER_RE = re.compile(
    r'^(?:wait(?:[,\s]+let\s+me\s+(?:see|check|recheck|think))?|hmm+|well|okay|ok'
    r'|let\'?s\s+(?:see|check|double\s+check|verify|think(?:\s+step\s+by\s+step)?|solve\s+this(?:\s+step\s+by\s+step)?))[,.!]*$',
    re.IGNORECASE,
)


def _is_lead_in_fragment(step: str) -> bool:
    """True when a fragment is only a heading, colon lead-in, or pure hesitation filler."""
    if not step:
        return False
    if _BARE_HEADING_RE.match(step):
        return True
    # Colon-ending lead-in without an equation of its own, e.g. "We factor the quadratic equation:"
    if step.endswith((':', '：')) and '\n' not in step and len(step) <= 140 and '=' not in step:
        return True
    # Pure meta-discourse / hesitation filler without substantive claims.
    if _DISCOURSE_FILLER_RE.match(step.strip()):
        return True
    return False


def _join_steps(left: str, right: str) -> str:
    if left.endswith((':', '：')) and (right.startswith(('$$', '\\[', '\\begin', '```')) or '\n' in right):
        return f'{left}\n{right}'
    if '\n' in left:
        return f'{left}\n{right}'
    return f'{left} {right}'


def _coalesce_steps(steps: list[str], max_steps: int | None) -> list[str]:
    if not steps:
        return []

    # Pass 1: forward-merge lead-in headers, colon introductions, and short discourse fillers.
    merged: list[str] = []
    carry = ''
    for step in steps:
        current = _join_steps(carry, step) if carry else step
        if _is_lead_in_fragment(current):
            carry = current
        else:
            merged.append(current)
            carry = ''
    if carry:
        if merged:
            merged[-1] = _join_steps(merged[-1], carry)
        else:
            merged.append(carry)

    # Pass 2: backward-merge trailing politeness filler (e.g. "I hope it is correct.") into the conclusion.
    while len(merged) >= 2 and _CLOSING_POLITENESS_RE.match(merged[-1]):
        politeness = merged.pop()
        merged[-1] = f'{merged[-1]} {politeness}'

    # Pass 3: enforce optional soft upper bound on step count to avoid PRM truncation on long monologues.
    if max_steps is not None and max_steps >= 1:
        while len(merged) > max_steps:
            # Prefer merging the smallest adjacent pair among non-final steps when possible.
            upper = len(merged) - 2 if len(merged) > 2 else len(merged) - 1
            best_idx = min(range(upper), key=lambda i: len(merged[i]) + len(merged[i + 1]))
            merged[best_idx] = _join_steps(merged[best_idx], merged[best_idx + 1])
            del merged[best_idx + 1]

    return merged


def _split_structured(masked_text: str, protector: _SpanProtector, max_steps: int | None) -> tuple[list[str], str, int]:
    # Priority 1a: explicit "Step k" / "Stage k" / "第k步" blocks.
    if len(_EXPLICIT_STEP_LINE_RE.findall(masked_text)) >= 1:
        raw_blocks = _split_by_line_starts(masked_text, _EXPLICIT_STEP_LINE_RE)
        restored = [_canonicalize_step_text(protector.restore(b), strip_list_marker=False) for b in raw_blocks]
        restored = [s for s in restored if s]
        # If there was only 1 explicit header and no multi-block split occurred, still keep it clean.
        if len(restored) >= 2 or len(_EXPLICIT_STEP_LINE_RE.findall(masked_text)) == 1:
            return _coalesce_steps(restored, max_steps), 'explicit_steps', len(restored)

    # Priority 1b: top-level ordered list ("1. ...\n2. ...").
    if _has_valid_ordered_sequence(masked_text):
        raw_blocks = _split_by_line_starts(masked_text, _ORDERED_LIST_LINE_RE)
        restored = [_canonicalize_step_text(protector.restore(b), strip_list_marker=True) for b in raw_blocks]
        restored = [s for s in restored if s]
        return _coalesce_steps(restored, max_steps), 'ordered_list', len(restored)

    # Priority 1c: top-level bullet list ("- ...\n- ...").
    if len(_BULLET_LIST_LINE_RE.findall(masked_text)) >= 2:
        raw_blocks = _split_by_line_starts(masked_text, _BULLET_LIST_LINE_RE)
        restored = [_canonicalize_step_text(protector.restore(b), strip_list_marker=True) for b in raw_blocks]
        restored = [s for s in restored if s]
        return _coalesce_steps(restored, max_steps), 'bullet_list', len(restored)

    # Priority 2a: paragraph blocks separated by blank lines (\n\s*\n).
    paragraphs = [p.strip() for p in re.split(r'\n[ \t]*\n', masked_text) if p.strip()]
    if len(paragraphs) >= 2:
        expanded: list[str] = []
        for para in paragraphs:
            if '\n' in para and len(_ORDERED_LIST_LINE_RE.findall(para)) >= 2:
                expanded.extend(_split_by_line_starts(para, _ORDERED_LIST_LINE_RE))
            elif '\n' in para and len(_BULLET_LIST_LINE_RE.findall(para)) >= 2:
                expanded.extend(_split_by_line_starts(para, _BULLET_LIST_LINE_RE))
            elif len(para) > 320:
                expanded.extend(_split_sentences_masked(para))
            else:
                expanded.append(para)
        restored = [_canonicalize_step_text(protector.restore(b), strip_list_marker=True) for b in expanded]
        restored = [s for s in restored if s]
        return _coalesce_steps(restored, max_steps), 'paragraph', len(restored)

    # Priority 2b: single-newline multi-line derivations (outside masked multi-line LaTeX/code blocks).
    if '\n' in masked_text:
        lines = [ln.strip() for ln in masked_text.splitlines() if ln.strip()]
        if len(lines) >= 2:
            restored = [_canonicalize_step_text(protector.restore(ln), strip_list_marker=True) for ln in lines]
            restored = [s for s in restored if s]
            return _coalesce_steps(restored, max_steps), 'line', len(restored)

    # Priority 3: single-block prose -> math- and abbreviation-safe sentence segmentation.
    sentences = _split_sentences_masked(masked_text)
    has_inline_enum = bool(_INLINE_LIST_MARKER_RE.search(masked_text))
    restored = [
        _canonicalize_step_text(protector.restore(s), strip_list_marker=has_inline_enum)
        for s in sentences
    ]
    restored = [s for s in restored if s]
    structure = 'sentence' if len(restored) > 1 else 'single_step'
    return _coalesce_steps(restored, max_steps), structure, len(restored)


def split_steps_with_meta(
    text: str,
    strategy: str = DEFAULT_SPLITTER,
    *,
    think_mode: str = 'auto',
    max_steps: int | None = 20,
) -> SplitDiagnostics:
    """Split reasoning text into clean steps and return structural diagnostics."""
    if strategy not in VALID_SPLITTERS:
        raise ValueError(f'Unknown splitter: {strategy}')
    if text is None or not str(text).strip():
        return SplitDiagnostics([], strategy, 'empty', False, 'none', 0, 0)

    normalized = str(text).replace('\r\n', '\n').replace('\r', '\n')
    cleaned, had_think, think_action = _extract_think_segments(normalized, think_mode=think_mode)
    if not cleaned.strip():
        return SplitDiagnostics([], strategy, 'empty', had_think, think_action, 0, 0)

    protector = _SpanProtector()
    masked = protector.mask_blocks_and_inline(cleaned)

    if strategy == 'structured':
        steps, detected, raw_count = _split_structured(masked, protector, max_steps=max_steps)
        return SplitDiagnostics(steps, strategy, detected, had_think, think_action, raw_count, len(steps))

    if strategy == 'paragraph':
        raw_parts = [p.strip() for p in re.split(r'\n[ \t]*\n', masked) if p.strip()]
        detected = 'paragraph'
    elif strategy == 'sentence':
        # Flatten soft newlines within paragraphs before sentence splitting while keeping protected blocks intact.
        flattened = re.sub(r'[ \t]*\n+[ \t]*', ' ', masked)
        raw_parts = _split_sentences_masked(flattened)
        detected = 'sentence'
    elif strategy == 'hybrid':
        lines = [ln.strip() for ln in re.split(r'\n+', masked) if ln.strip()]
        raw_parts = [sent for ln in lines for sent in _split_sentences_masked(ln)]
        detected = 'hybrid'

    has_inline_enum = strategy in ('sentence', 'hybrid') and bool(_INLINE_LIST_MARKER_RE.search(masked))
    steps = [
        _canonicalize_step_text(protector.restore(part), strip_list_marker=has_inline_enum)
        for part in raw_parts
    ]
    steps = [s for s in steps if s]
    return SplitDiagnostics(steps, strategy, detected, had_think, think_action, len(raw_parts), len(steps))


def split_steps(
    text: str,
    strategy: str = DEFAULT_SPLITTER,
    *,
    think_mode: str = 'auto',
    max_steps: int | None = 20,
) -> list[str]:
    """Split a candidate reasoning string into verifiable step strings."""
    return split_steps_with_meta(text, strategy=strategy, think_mode=think_mode, max_steps=max_steps).steps
