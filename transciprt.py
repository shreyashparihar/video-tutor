from faster_whisper import WhisperModel
import json

model = WhisperModel("base",device = "cpu",compute_type = "int8")

#transcribe audio
segments , info = model.transcribe(
    "videos/striverr.wav",
    beam_size=5       # it runs that many time to confirm what it says 
)

transcript = []

for seg in segments:
    transcript.append({
        "start": round(seg.start ,2),
        "end": round(seg.end ,2),
        "text": seg.text.strip()
    })

with open("transcript.json", "w", encoding = "utf-8")as f:           # utf -> can represent englosh hindi emojis 
    json.dump(transcript,f,ensure_ascii = False, indent = 2)         #ensure ascii -> false becuae itll represnt some weird things in ascii   and intend =2 is just for spacing like endl


print("Language: ",info.language)
print("Saved...")

# print("######## TRANSCRIPT #######")

# for seg in segments:
    
#     print(f"[{seg.start: .2f}s -> {seg.end:.2f}s] {seg.text}")

