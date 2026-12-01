import faiss 
import json
import numpy as np

with open("embeddings.json","r",encoding="utf-8")as f:
    chunks = json.load(f)

vectors = np.array(
    [chunk["embeddings"] for chunk in chunks],
    dtype = "float32"
)

dimension = vectors.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(vectors)

faiss.write_index(index , "lecture.index")

with open("chunks_for_index.json","w",encoding = "utf-8")as f:
    json.dump(chunks,f,ensure_ascii=False,indent=2)

print(f"Indexed {index.ntotal} chunks.")