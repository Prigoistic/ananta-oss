"""
The single HMTT pre-tokenization pipeline, shared by corpus building and encoding.

Pieces tile the input: concatenating their texts reproduces it exactly.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List

from .code_tokenizer import CodeTokenizer
from .math_tokenizer import MathTokenizer
from .nl_tokenizer import NLTokenizer
from .partitioner import Region, RegionType, TextPartitioner


@dataclass(frozen=True)
class Piece:
    kind: RegionType
    text: str
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


_PARTITIONER = TextPartitioner()
_NL = NLTokenizer()
_MATH = MathTokenizer()
_CODE = CodeTokenizer()
_SPLITTERS: Dict[RegionType, Callable[[Region], List[str]]] = {
    "nl": lambda region: _NL.tokenize(region.text),
    "math": lambda region: _MATH.tokenize(region.text),
    "code": lambda region: _CODE.tokenize(region.text, region.language),
    "delim": lambda region: [region.text],
}


def pretokenize(text: str) -> List[Piece]:
    pieces = []
    for region in _PARTITIONER.partition(text):
        start = region.start
        for piece_text in _SPLITTERS[region.type](region):
            pieces.append(Piece(region.type, piece_text, start))
            start += len(piece_text)
    return pieces
