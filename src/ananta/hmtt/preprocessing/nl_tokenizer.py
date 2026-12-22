"""
Natural Language Tokenizer for HMTT.

GPT-2 style regex pre-tokenization: a single leading space attaches to the following
word, number or punctuation run, and every other whitespace run is its own piece.
"""

import re
from typing import List

import regex


class NLTokenizer:
    PATTERN = regex.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )

    def tokenize(self, text: str) -> List[str]:
        return self.PATTERN.findall(text)

    def is_number(self, token: str) -> bool:
        try:
            float(token)
            return True
        except ValueError:
            return False

    def is_word(self, token: str) -> bool:
        return token.isalpha()

    def is_punctuation(self, token: str) -> bool:
        return bool(re.match(r"^[^\s\w]+$", token))
