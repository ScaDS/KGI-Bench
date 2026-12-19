"""CachingEncoder: each distinct text is encoded once; order, duplicates and single strings are kept (#12)."""

from __future__ import annotations

import numpy as np

from kgibench.metrics.embedding_cache import CachingEncoder


class FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, sentences, convert_to_numpy=True, show_progress_bar=False, **kwargs):
        texts = [sentences] if isinstance(sentences, str) else list(sentences)
        self.calls.append(texts)
        out = np.array([[len(t), sum(map(ord, t))] for t in texts], dtype=np.float32).reshape(len(texts), 2)
        return out[0] if isinstance(sentences, str) else out


def test_texts_are_encoded_once_and_returned_in_request_order():
    model = FakeModel()
    enc = CachingEncoder(model)
    first = enc.encode(["b", "a", "b"], convert_to_numpy=True, show_progress_bar=True)
    second = enc.encode(["a", "c"], convert_to_numpy=True)
    assert model.calls == [["a", "b"], ["c"]]  # uncached texts are encoded in sorted order
    np.testing.assert_array_equal(first, model.encode(["b", "a", "b"]))
    np.testing.assert_array_equal(second, model.encode(["a", "c"]))
    assert (enc.requested, enc.encoded) == (5, 3)


def test_single_string_and_attributes():
    enc = CachingEncoder(FakeModel())
    assert enc.encode("ab").shape == (2,)
    assert enc.device == "cpu"


def test_batches_do_not_depend_on_request_order():
    one, two = FakeModel(), FakeModel()
    CachingEncoder(one).encode(["c", "a", "b", "a"])
    CachingEncoder(two).encode(["b", "c", "a"])
    assert one.calls == two.calls == [["a", "b", "c"]]
