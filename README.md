# Mobile Device Assistant API

FastAPI service for extracting device specifications with OpenAI and searching a small device catalog with BM25, sentence embeddings, and Reciprocal Rank Fusion.

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. `MODEL_NAME` defaults to `gpt-4o-mini`.
3. Start the API:

   ```bash
   uvicorn app.main:app --reload
   ```

The embedding model downloads the first time `/search` is used.

## Endpoints

- `POST /extract` with `{"text": "Samsung Galaxy S24 Ultra, flagship, released in 2024..."}` returns validated device data. Suspicious prompt phrases are rejected with HTTP 400.
- `POST /search` with `{"q": "best phone for low light photography"}` returns the top three documents and their RRF scores. Queries are limited to 500 characters.
- `GET /docs` opens the interactive API documentation.