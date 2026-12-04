
import torch, open_clip, numpy as np
try:
    model, preprocess = open_clip.create_model_from_pretrained(
        "hf-hub:microsoft/BiomedCLIP-PaLM-3.3-224x224")
    model.eval()
    tok = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PaLM-3.3-224x224")
    print("ЗАГРУЗКА ОК")
except Exception:
    traceback.print_exc()
