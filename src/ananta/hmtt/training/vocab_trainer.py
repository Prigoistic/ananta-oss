"""
Vocabulary Trainer for HMTT.

Trains a byte-level BPE vocabulary over HMTT pieces. Each piece is one BPE word, so
merges never cross piece boundaries, and the byte-level decoder makes decoding exact.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class VocabTrainer:
    """
    Special-token strings contain characters outside the byte-level alphabet, so no
    merged token can equal one, and literal special-token text in the input still
    encodes as ordinary bytes.
    """

    SPECIAL_TOKENS = ["⟨pad⟩", "⟨s⟩", "⟨/s⟩", "⟨mask⟩"]
    BOS = "⟨s⟩"
    EOS = "⟨/s⟩"

    def __init__(self, vocab_size: int = 256000, min_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.tokenizer: Tokenizer | None = None

    def train(self, corpus_paths: List[str], output_path: str, verbose: bool = False):
        """Train on JSONL corpus files written by CorpusBuilder.build_corpus."""
        self.train_from_iterator(_read_corpus(corpus_paths), output_path, verbose)

    def train_from_iterator(
        self,
        piece_lists: Iterable[List[str]],
        output_path: str,
        verbose: bool = False
    ):
        """Train on documents already split into pieces by the HMTT pipeline."""
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=verbose,
        )
        pieces = (piece for piece_list in piece_lists for piece in piece_list)
        tokenizer.train_from_iterator(pieces, trainer=trainer)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(output_file))
        self.tokenizer = tokenizer

        if verbose:
            print(f"Tokenizer saved to {output_path}")
            print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    def load_tokenizer(self, path: str):
        self.tokenizer = Tokenizer.from_file(path)

    def get_vocab(self) -> Dict[str, int]:
        return self._trained().get_vocab()

    def get_vocab_size(self) -> int:
        return self._trained().get_vocab_size()

    def save_vocab_to_json(self, output_path: str):
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.get_vocab(), f, ensure_ascii=False, indent=2)

    def _trained(self) -> Tokenizer:
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained or loaded; call train() or load_tokenizer()")
        return self.tokenizer


def _read_corpus(corpus_paths: List[str]) -> Iterator[List[str]]:
    for path in corpus_paths:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                yield json.loads(line)
