"""
HMTT Encoder.

Encodes text into token IDs with a tokenizer trained by VocabTrainer.
"""

from itertools import pairwise
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer

from ..preprocessing.pipeline import pretokenize
from ..training.vocab_trainer import VocabTrainer


class HMTTEncoder:
    """
    Text → token IDs: the shared HMTT pipeline splits text into pieces, and byte-level
    BPE encodes each piece independently.
    """

    def __init__(self, tokenizer_path: str):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.encode_special_tokens = True
        self.bos_id = self.tokenizer.token_to_id(VocabTrainer.BOS)
        self.eos_id = self.tokenizer.token_to_id(VocabTrainer.EOS)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids, _ = self.encode_with_offsets(text)
        if add_special_tokens:
            return [self.bos_id, *ids, self.eos_id]
        return ids

    def encode_batch(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        return [self.encode(text, add_special_tokens) for text in texts]

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        """Token IDs and their (start, end) character offsets into ``text``."""
        pieces = pretokenize(text)
        encodings = self.tokenizer.encode_batch(
            [piece.text for piece in pieces], add_special_tokens=False
        )
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for piece, encoding in zip(pieces, encodings, strict=True):
            ids.extend(encoding.ids)
            offsets.extend((piece.start + s, piece.start + e) for s, e in encoding.offsets)
        return ids, offsets

    def tokenize_text(self, text: str) -> List[str]:
        """
        Token texts that concatenate to ``text``. Byte tokens that share one character
        are joined into a single entry.
        """
        _, offsets = self.encode_with_offsets(text)
        cuts = sorted({0, *(end for _, end in offsets)})
        return [text[a:b] for a, b in pairwise(cuts)]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text, add_special_tokens=False))

    def get_vocab(self) -> Dict[str, int]:
        return self.tokenizer.get_vocab()

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> Optional[int]:
        return self.tokenizer.token_to_id(token)

    def id_to_token(self, id: int) -> Optional[str]:
        return self.tokenizer.id_to_token(id)
