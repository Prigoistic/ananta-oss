"""
HMTT Decoder.

Decodes token IDs back to text with a tokenizer trained by VocabTrainer.
"""

from typing import List, Optional

from tokenizers import Tokenizer

from ..training.vocab_trainer import VocabTrainer


class HMTTDecoder:
    """Token IDs → text. The byte-level decoder concatenates token bytes, so decoding is exact."""

    def __init__(self, tokenizer_path: str):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self, ids_list: List[List[int]], skip_special_tokens: bool = True
    ) -> List[str]:
        return [self.decode(ids, skip_special_tokens) for ids in ids_list]

    def id_to_token(self, id: int) -> Optional[str]:
        return self.tokenizer.id_to_token(id)

    def token_to_id(self, token: str) -> Optional[int]:
        return self.tokenizer.token_to_id(token)

    def get_vocab(self) -> dict:
        return self.tokenizer.get_vocab()

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def decode_single_token(self, id: int) -> str:
        return self.tokenizer.decode([id])

    def decode_with_ids(self, ids: List[int]) -> List[tuple[int, str]]:
        return [(id, token) for id in ids if (token := self.id_to_token(id)) is not None]

    def is_special_token(self, id: int) -> bool:
        return self.id_to_token(id) in VocabTrainer.SPECIAL_TOKENS

    def filter_special_tokens(self, ids: List[int]) -> List[int]:
        return [id for id in ids if not self.is_special_token(id)]
