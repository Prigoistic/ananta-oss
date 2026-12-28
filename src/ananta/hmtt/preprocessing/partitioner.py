"""
Text Partitioner for HMTT.

Tiles input text into natural language (nl), math, code and delimiter (delim) regions.
Concatenating the region texts always reproduces the input.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

RegionType = Literal["nl", "math", "code", "delim"]

_MATH_BODY = r"(?P<body>(?:[^\\]|\\.)+?)"
_ENVIRONMENTS = ("equation", "align", "eqnarray", "gather", "multline")


@dataclass(frozen=True)
class Region:
    type: RegionType
    text: str
    start: int
    end: int
    language: str = ""


class TextPartitioner:
    """
    Partitions text into NL, MATH, CODE and DELIM regions in one left-to-right scan:
    at each `$`, backtick run or backslash the first construct that matches wins, and the
    scan resumes right after it. A candidate that does not match consumes nothing.

    Math: $$...$$, \\[...\\], \\begin{equation|align|...}...\\end{...}, and $...$ when the
    opening $ is not followed by whitespace and the first unescaped $ after it is neither
    preceded by whitespace nor followed by a digit (pandoc's rule: "$5 and $10" is text).
    Code: ```info\\n...\\n``` fences, whose language is the first word of the info string,
    and inline code closed by a backtick run of the same length (CommonMark).
    Outside code, a backslash escapes the next character, so \\$ is a literal dollar.
    """

    TRIGGER = re.compile(r"\\.?|`+|\$", re.DOTALL)
    CONSTRUCTS = (
        (re.compile(r"\$\$" + _MATH_BODY + r"\$\$", re.DOTALL), "math"),
        (re.compile(r"\$(?=\S)(?P<body>(?:[^\\$]|\\.)+?)(?<=\S)\$(?!\d)", re.DOTALL), "math"),
        (re.compile(r"\\\[" + _MATH_BODY + r"\\\]", re.DOTALL), "math"),
        *(
            (re.compile(rf"\\begin\{{{env}\}}{_MATH_BODY}\\end\{{{env}\}}", re.DOTALL), "math")
            for env in _ENVIRONMENTS
        ),
        (
            re.compile(
                r"(?P<fence>`{3,})[ \t]*(?P<language>[^`\s]*)[^`\n]*\n(?P<body>.*?)\n(?P=fence)",
                re.DOTALL,
            ),
            "code",
        ),
        (re.compile(r"(?P<run>`+)(?!`)(?P<body>.+?)(?<!`)(?P=run)(?!`)", re.DOTALL), "code"),
    )

    def partition(self, text: str) -> List[Region]:
        regions: List[Region] = []
        nl_start = pos = 0
        while (trigger := self.TRIGGER.search(text, pos)) is not None:
            found = self._construct_at(text, trigger.start())
            if found is None:
                pos = trigger.end()
                continue
            match, kind = found
            body_start, body_end = match.span("body")
            self._append(regions, "nl", text, nl_start, match.start())
            self._append(regions, "delim", text, match.start(), body_start)
            self._append(
                regions, kind, text, body_start, body_end, match.groupdict().get("language", "")
            )
            self._append(regions, "delim", text, body_end, match.end())
            nl_start = pos = match.end()
        self._append(regions, "nl", text, nl_start, len(text))
        return regions

    def _construct_at(self, text: str, start: int) -> Optional[Tuple[re.Match, RegionType]]:
        for pattern, kind in self.CONSTRUCTS:
            match = pattern.match(text, start)
            if match:
                return match, kind
        return None

    @staticmethod
    def _append(
        regions: List[Region],
        kind: RegionType,
        text: str,
        start: int,
        end: int,
        language: str = "",
    ):
        if start < end:
            regions.append(Region(kind, text[start:end], start, end, language))

    def partition_to_dict(self, text: str) -> List[Dict[str, str]]:
        return [{"type": region.type, "text": region.text} for region in self.partition(text)]


def partition_text(text: str) -> List[Dict[str, str]]:
    return TextPartitioner().partition_to_dict(text)
