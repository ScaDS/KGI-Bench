"""Text-keyed embedding cache for the kgpipe_eval alignment metrics (ScaDS/KGI-Bench#12).

kgpipe_eval obtains its sentence-transformer through ``kgpipe.util.embeddings.st_emb.get_model()``,
which returns the module-level ``model`` once set. ``install()`` puts a ``CachingEncoder`` there, so
every metric of every stage encodes each distinct text once per process. The metrics themselves are
unchanged.

A cached vector can differ from a fresh one in the last float bits, because the text is encoded in
another batch (up to about 2e-7 per component for all-MiniLM-L6-v2 on the CPU). A similarity can
therefore land on the other side of a threshold only when it is that close to it.

Uncached texts are encoded in sorted order. Without that, the batches follow the order in which
texts first appear, i.e. the line order of the N-Triples file, so the same triple set written in
another order could score differently (seen on film_10k as a few triples and duplicates).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class CachingEncoder:
    """Wraps a SentenceTransformer; ``encode`` returns cached vectors for texts seen before."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.cache: dict[str, np.ndarray] = {}
        self.encoded = 0
        self.requested = 0

    def encode(self, sentences: str | Sequence[str], convert_to_numpy: bool = True, **kwargs: Any):
        if not convert_to_numpy or kwargs.get("convert_to_tensor"):
            return self.model.encode(sentences, convert_to_numpy=convert_to_numpy, **kwargs)
        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        self.requested += len(texts)
        # Sorted, so the batches (and the last float bits) do not depend on input order (#12).
        missing = sorted({t for t in texts if t not in self.cache})
        if missing:
            kwargs = {k: v for k, v in kwargs.items() if k != "show_progress_bar"}
            vectors = self.model.encode(missing, convert_to_numpy=True, show_progress_bar=False, **kwargs)
            self.cache.update(zip(missing, vectors))
            self.encoded += len(missing)
        if not texts:
            return self.model.encode([], convert_to_numpy=True, show_progress_bar=False)
        out = np.stack([self.cache[t] for t in texts])
        return out[0] if single else out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)


def select_device(device: str = "auto") -> str:
    """Put the shared model on ``device`` ("auto": CUDA when torch sees a GPU, else CPU); return its name.

    kgpipe's ``get_model()`` already moves the model to CUDA when available; "cpu" moves it back, so
    a run can reproduce CPU scores on a GPU machine. GPU and CPU vectors differ in the last bits, so
    counts can differ slightly between devices (similarities close to a threshold or tied).
    """
    import torch
    from kgpipe.util.embeddings import st_emb

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda: torch sees no CUDA device (install KGI-Bench with the 'cuda' extra)")
    target = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model = st_emb.get_model()
    inner = model.model if isinstance(model, CachingEncoder) else model
    inner.to(target)
    return str(inner.device)


def install() -> CachingEncoder:
    """Make ``get_model()`` return a caching wrapper of the shared model (idempotent)."""
    from kgpipe.util.embeddings import st_emb

    current = st_emb.get_model()
    if isinstance(current, CachingEncoder):
        return current
    st_emb.model = CachingEncoder(current)
    return st_emb.model
