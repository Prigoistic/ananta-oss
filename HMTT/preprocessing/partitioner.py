"""
Text Partitioner for HMTT.

Tiles input text into natural language (nl), math, code and delimiter (delim) regions.
Concatenating the region texts always reproduces the input.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Literal

RegionType = Literal["nl", "math", "code", "delim"]


@dataclass(frozen=True)
class Region:
    type: RegionType
    text: str
    start: int
    end: int


class TextPartitioner:
    """
    Partitions text into NL, MATH, CODE and DELIM regions.

    Math delimiters: $...$, $$...$$, \\[...\\], \\begin{equation|align|...}...\\end{...}
    Code delimiters: `...`, ```lang\\n...\\n```
    """

    PATTERNS = [
        (re.compile(r"\$\$(.+?)\$\$", re.DOTALL), "math"),
        (re.compile(r"\\\[(.+?)\\\]", re.DOTALL), "math"),
        *(
            (re.compile(rf"\\begin\{{{env}\}}(.+?)\\end\{{{env}\}}", re.DOTALL), "math")
            for env in ("equation", "align", "eqnarray", "gather", "multline")
        ),
        (re.compile(r"\$([^\$]+?)\$"), "math"),
        (re.compile(r"```[\w]*\n(.+?)\n```", re.DOTALL), "code"),
        (re.compile(r"`([^`]+?)`"), "code"),
    ]

    def partition(self, text: str) -> List[Region]:
        matches = sorted(
            ((match, kind) for pattern, kind in self.PATTERNS for match in pattern.finditer(text)),
            key=lambda pair: pair[0].start(),
        )
        regions: List[Region] = []
        pos = 0
        for match, kind in matches:
            if match.start() < pos:
                continue
            self._append(regions, "nl", text, pos, match.start())
            self._append(regions, "delim", text, match.start(), match.start(1))
            self._append(regions, kind, text, match.start(1), match.end(1))
            self._append(regions, "delim", text, match.end(1), match.end())
            pos = match.end()
        self._append(regions, "nl", text, pos, len(text))
        return regions

    @staticmethod
    def _append(regions: List[Region], kind: RegionType, text: str, start: int, end: int):
        if start < end:
            regions.append(Region(kind, text[start:end], start, end))

    def partition_to_dict(self, text: str) -> List[Dict[str, str]]:
        return [{"type": region.type, "text": region.text} for region in self.partition(text)]


def partition_text(text: str) -> List[Dict[str, str]]:
    return TextPartitioner().partition_to_dict(text)
