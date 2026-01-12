from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()

# 加载 embedding 模型
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

class EmbeddingRequest(BaseModel):
    texts: list[str]

class EmbeddingResponse(BaseModel):
    vectors: list[list[float]]

@app.post("/embed", response_model=EmbeddingResponse)
def embed(req: EmbeddingRequest):
    embeddings = model.encode(req.texts).tolist()
    return {"vectors": embeddings}
