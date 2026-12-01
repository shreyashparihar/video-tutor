from dotenv import load_dotenv
load_dotenv()

import json
import os
import faiss
import numpy as np
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from langchain.agents import create_agent

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("lecture.index")

with open("chunks_for_index.json","r",encoding="utf-8")as f:
    chunks = json.load(f)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

while True:


    question = input("Ask me anythng regarding the video lecture:-")

    question_embedding = embedding_model.encode([question])

    question_embedding = np.array(
        question_embedding,
        dtype = "float32"
    )

    distances,indices = index.search(question_embedding ,3)

    relevant_chunks = []

    for index_number in indices[0]:
        chunk = chunks[index_number]
        relevant_chunks.append(chunk)

    context = ""

    for chunk in relevant_chunks:
        context += (
            f"[{chunk['start']:2f}s - {chunk['end']:.2f}s]\n"
            f"{chunk['text']}\n\n"
        )

    system_prompt = f"""
        You are a helpful AI tutor.

    Answer the student's question using the lecture transcript provided below.

    Rules:
    - Use the lecture content as your primary source.
    - If the answer is not present in the lecture, say that it was not covered in the lecture.
    - Explain concepts clearly and simply.
    - You may preserve Hinglish terminology when appropriate.
    - Mention the relevant lecture timestamp when useful.

    Lecture transcript:

    {context}

    Student question:

    {question}
    """

    agent = create_agent(
        model= llm,
        system_prompt= system_prompt,
    )

    res = agent.invoke({"messages":[{"role":"user","content":question}]})

    print(res["messages"][-1].content)