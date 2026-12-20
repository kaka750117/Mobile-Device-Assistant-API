import numpy as np

from app.data.devices import DEVICE_DOCUMENTS
from app.utils.bm25_index import BM25Index
from app.utils.embeddings import encode_texts


_bm25_index = BM25Index(DEVICE_DOCUMENTS)
_document_embeddings = None


def _rrf_scores(sparse_ranking, dense_ranking):
    scores = {}
    for ranking in (sparse_ranking, dense_ranking):
        for rank, document_index in enumerate(ranking, start=1):
            scores[document_index] = scores.get(document_index, 0) + 1 / (60 + rank)
    return scores


def hybrid_search(query: str, k: int = 3):
    global _document_embeddings
    if k <= 0:
        return []

    sparse_ranking = _bm25_index.search(query)
    if _document_embeddings is None:
        _document_embeddings = encode_texts(DEVICE_DOCUMENTS)
    query_embedding = encode_texts([query])[0]
    dense_ranking = np.argsort(
        np.dot(_document_embeddings, query_embedding)
    )[::-1].tolist()

    scores = _rrf_scores(sparse_ranking, dense_ranking)
    ranked_indices = sorted(scores, key=scores.get, reverse=True)
    return [
        (DEVICE_DOCUMENTS[index], float(scores[index]))
        for index in ranked_indices[:k]
    ]