from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import os
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

app = FastAPI(title="RAG Service", version="0.1.0")

DATA_DIR = os.getenv("CHROMA_DIR", "/data/chroma")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
COLLECTION = os.getenv("COLLECTION", "cds_docs")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path=DATA_DIR)
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name=EMBED_MODEL,
)

def coll():
    try:
        return chroma_client.get_collection(COLLECTION, embedding_function=openai_ef)
    except:
        return chroma_client.create_collection(COLLECTION, embedding_function=openai_ef)

class Doc(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] | None = None

class IngestBody(BaseModel):
    documents: List[Doc]

class QueryBody(BaseModel):
    query: str
    k: int = 4

@app.get("/health")
def health():
    return {"status": "ok", "service": "rag-service"}

@app.post("/ingest")
def ingest(body: IngestBody):
    c = coll()
    c.add(
        ids=[d.id for d in body.documents],
        documents=[d.text for d in body.documents],
        metadatas=[d.metadata or {} for d in body.documents]
    )
    return {"ingested": len(body.documents)}

@app.post("/query")
def query(body: QueryBody):
    c = coll()
    res = c.query(query_texts=[body.query], n_results=body.k)
    docs = []
    for i in range(len(res["ids"][0])):
        docs.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "distance": res["distances"][0][i] if "distances" in res else None
        })
    return {"results": docs}
