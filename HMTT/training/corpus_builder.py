"""
Corpus Builder for HMTT.

Runs documents through the shared pre-tokenization pipeline and writes a JSONL
corpus: one JSON array of piece strings per document.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

from ..preprocessing.pipeline import pretokenize


class CorpusBuilder:
    def process_document(self, text: str) -> List[str]:
        return [piece.text for piece in pretokenize(text)]

    def process_documents(self, documents: Iterable[str]) -> List[List[str]]:
        return [self.process_document(doc) for doc in documents]

    def build_corpus(
        self,
        documents: Iterable[str],
        output_path: str,
        verbose: bool = False
    ) -> int:
        """Write one JSON array of pieces per document; returns the document count."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for doc in documents:
                f.write(json.dumps(self.process_document(doc), ensure_ascii=False) + '\n')
                count += 1
                if verbose and count % 1000 == 0:
                    print(f"Processed {count} documents")

        if verbose:
            print(f"Corpus built: {count} documents -> {output_path}")

        return count

    def build_corpus_from_files(
        self,
        input_files: List[str],
        output_path: str,
        verbose: bool = False
    ) -> int:
        documents = (Path(path).read_text(encoding='utf-8') for path in input_files)
        return self.build_corpus(documents, output_path, verbose)

    def build_corpus_from_jsonl(
        self,
        jsonl_path: str,
        output_path: str,
        text_field: str = "text",
        verbose: bool = False
    ) -> int:
        return self.build_corpus(_read_jsonl_field(jsonl_path, text_field), output_path, verbose)

    def get_vocabulary_preview(
        self,
        documents: Iterable[str],
        top_k: int = 100
    ) -> Dict[str, int]:
        token_counts = Counter()
        for doc in documents:
            token_counts.update(self.process_document(doc))
        return dict(token_counts.most_common(top_k))


def _read_jsonl_field(jsonl_path: str, text_field: str) -> Iterator[str]:
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)[text_field]
