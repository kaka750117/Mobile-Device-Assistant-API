from rank_bm25 import BM25Okapi


class BM25Index:
    def __init__(self, documents):
        tokenized_documents = [document.lower().split() for document in documents]
        self.index = BM25Okapi(tokenized_documents)

    def search(self, query: str):
        tokens = query.lower().split()
        scores = self.index.get_scores(tokens)
        return sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)