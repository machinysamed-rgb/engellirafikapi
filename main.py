from fastapi import FastAPI
from pydantic import BaseModel
import torch
import json
import os

app = FastAPI()

model = None
char_to_id = {}
id_to_char = {}

@app.on_event("startup")
def load_assets():
    global model, char_to_id, id_to_char
    try:
        print("Model yükleniyor...")
        try:
            model = torch.jit.load("rafikgpt.ptl", map_location=torch.device('cpu'))
            model.eval()
        except Exception as e:
            print(f"Mobil format (.ptl) yükleme hatası: {e}")
            print("Muhtemelen orijinal .pt (veya .pth) model dosyasını yüklemen gerekecek.")
        
        print("Tokenizer yükleniyor...")
        with open("tokenizer.json", "r", encoding="utf-8") as f:
            vocab_data = json.load(f)
            chars = vocab_data.get("chars", [])
            char_to_id = {c: i for i, c in enumerate(chars)}
            id_to_char = {i: c for i, c in enumerate(chars)}
            
        print("Yükleme tamamlandı.")
    except Exception as e:
        print(f"Hata oluştu: {e}")

class RequestData(BaseModel):
    prompt: str
    max_tokens: int = 50
    temperature: float = 0.8

@app.post("/generate")
def generate(data: RequestData):
    if model is None:
        return {"error": "Model okunamadı. Orijinal .pt formatında bir model at kanka."}
        
    input_ids = [char_to_id.get(c) for c in data.prompt if c in char_to_id]
    if not input_ids:
        input_ids = [0]
        
    block_size = 64
    result = ""
    
    for _ in range(data.max_tokens):
        ctx = input_ids[-block_size:]
        x = torch.tensor([ctx], dtype=torch.long)
        
        with torch.no_grad():
            try:
                output = model(x)
            except Exception as e:
                return {"error": str(e)}
            
        logits = output[0, -1, :]
        logits = logits / data.temperature
        probs = torch.softmax(logits, dim=-1)
        
        next_id = torch.multinomial(probs, num_samples=1).item()
        input_ids.append(next_id)
        result += id_to_char.get(next_id, "")
        
    return {"response": result}

@app.get("/")
def read_root():
    return {"status": "Engelli Rafik API Aktif"}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
