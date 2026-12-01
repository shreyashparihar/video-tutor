import json
from sentence_transformers import SentenceTransformer     # it is SBERT

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("chunk.json","r",encoding="utf-8") as f:
    chunks = json.load(f)

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(texts,show_progress_bar=True)

for chunk,embedding in zip(chunks,embeddings):
    chunk["embeddings"] = embedding.tolist()


with open("embeddings.json","w",encoding = "utf-8")as f:
    json.dump(chunks , f, ensure_ascii=False)

print(f"Generated embeddings for {len(chunks)}chunks ...")