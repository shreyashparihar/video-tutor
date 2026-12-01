import json

with open("transcript.json" ,"r" , encoding = "utf-8")as f:
    segments = json.load(f)

chunks = []

current_text = []
chunk_start  = None
chunk_end  = None

max_char = 700

for seg in segments:
    if chunk_start is None:
        chunk_start = seg["start"]

    current_text.append(seg["text"])
    chunk_end = seg["end"]

    current_chunk = " ".join(current_text)

    if len(current_chunk) >= max_char:
        chunks.append({
            "start":round(chunk_start , 2),
            "end":round(chunk_end, 2),
            "text": current_chunk 
        })

        current_text = []
        chunk_start = None
        chunk_end = None

    if current_text:
        chunks.append({
            "start" : round(chunk_start , 2),
            "end" : round(chunk_end , 2),
            "text" : " ".join(current_text)
        })

    with open("chunk.json" , "w" , encoding= "utf-8")as f:
        json.dump(chunks , f , ensure_ascii= False , indent = 2)

    print(f"Created Successfully...{len(chunks)} chunks..")