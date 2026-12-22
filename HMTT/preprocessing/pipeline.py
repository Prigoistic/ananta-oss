"""
The single HMTT pre-tokenization pipeline, shared by corpus building and encoding.

Pieces tile the input: concatenating their texts reproduces it exactly.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List

from .code_tokenizer import CodeTokenizer
from .math_tokenizer import MathTokenizer
from .nl_tokenizer import NLTokenizer
from .partitioner import RegionType, TextPartitioner


@dataclass(frozen=True)
class Piece:
    kind: RegionType
    text: str
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


_PARTITIONER = TextPartitioner()
_SPLITTERS: Dict[RegionType, Callable[[str], List[str]]] = {
    "nl": NLTokenizer().tokenize,
    "math": MathTokenizer().tokenize,
    "code": CodeTokenizer().tokenize,
    "delim": lambda text: [text],
}


def pretokenize(text: str) -> List[Piece]:
    pieces = []
    for region in _PARTITIONER.partition(text):
        start = region.start
        for piece_text in _SPLITTERS[region.type](region.text):
            pieces.append(Piece(region.type, piece_text, start))
            start += len(piece_text)
    return pieces
