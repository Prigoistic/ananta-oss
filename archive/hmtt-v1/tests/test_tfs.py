import pytest

from HMTT.evaluation.tfs_metric import TFSEvaluator, compute_tfs


class TestTFSMetric:
    def test_compute_tfs_whole_number(self):
        metrics = compute_tfs("The number 123 is here", ["The", " number", " 123", " is", " here"])
        assert metrics.atomic_splits == 0

    def test_compute_tfs_split_number(self):
        text = "The number 123 is here"
        tokens = ["The", " ", "number", " ", "1", "2", "3", " ", "is", " ", "here"]
        metrics = compute_tfs(text, tokens)
        assert metrics.atomic_splits == 1
        assert metrics.tfs_score < 1.0

    def test_compute_tfs_latex(self):
        text = r"The command \alpha is Greek"
        tokens = ["The", " ", "command", " ", r"\alpha", " ", "is", " ", "Greek"]
        assert compute_tfs(text, tokens).atomic_splits == 0
        split = ["The", " ", "command", " ", r"\al", "pha", " ", "is", " ", "Greek"]
        assert compute_tfs(text, split).atomic_splits == 1

    def test_compute_tfs_rejects_lossy_tokens(self):
        with pytest.raises(ValueError, match="concatenate"):
            compute_tfs("hello world", ["hello", "world"])

    def test_evaluator(self):
        tokens = ["Test", " ", "text", " ", "with", " ", "$", "x", "^", "2", "$"]
        metrics = TFSEvaluator().compute_tfs("Test text with $x^2$", tokens)
        assert metrics.total_tokens == len(tokens)
