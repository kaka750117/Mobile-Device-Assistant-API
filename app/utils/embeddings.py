MODEL_NAME = "BAAI/bge-small-en-v1.5"
_model = None


def encode_texts(texts):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME)
    return _model.encode(texts, normalize_embeddings=True)