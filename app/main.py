from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.extraction import extract_device, is_suspicious_input
from app.services.search import hybrid_search


load_dotenv()

app = FastAPI(title="Mobile Device Assistant API")


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    if is_suspicious_input(request.text):
        raise HTTPException(status_code=400, detail="Suspicious input was rejected.")
    try:
        return extract_device(request.text)
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    results = [
        SearchResult(document=document, score=score)
        for document, score in hybrid_search(request.q)
    ]
    return SearchResponse(results=results)