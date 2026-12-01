import json
import faiss     #it is similrity search (facebook ai similarity search)
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("lecture.index")

with open("chunks_for_index.json","r",encoding = "utf-8")as f:
    chunks = json.load(f)

while True:

    question = input("Ask me anything about the lecture ")

    if question.lower() in ["bye","tata"]:
        print("tata")
        break
    
    question_embeddings = model.encode([question])

    question_embeddings = np.array(
        question_embeddings,
        dtype = "float32"
    )

    distances,indices = index.search(question_embeddings,3)

    print("\n \n \n")

    for distances,index_number in zip(distances[0] , indices[0]):
        chunk = chunks[index_number]

        print(
            f"[{chunk['start']:.2f}s -> {chunk['end']:.2f}s]"
        )
        print(chunk["text"])
        print()