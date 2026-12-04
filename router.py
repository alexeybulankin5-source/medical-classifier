
import hashlib
import numpy as np
import torch

# 7 меток: модальность + область + «не медицина». Промпты — на английском,
# так модель обучена; пользователю отдаем русские подписи.
_LABELS = [
    ("chest_xray",  "Рентген грудной клетки",       "a chest X-ray radiograph of an adult"),
    ("other_xray",  "Рентген другой области",        "an X-ray radiograph of a body part other than the chest"),
    ("chest_ct",    "КТ-срез грудной клетки",        "a computed tomography CT scan slice of the chest"),
    ("other_ct",    "КТ-срез другой области",        "a computed tomography CT scan slice of another body region"),
    ("brain_mri",   "МРТ головного мозга",           "a magnetic resonance imaging MRI scan of the brain"),
    ("other_mri",   "МРТ другой области",            "a magnetic resonance imaging MRI scan of another body region"),
    ("not_medical", "Не медицинское изображение",    "a photo or graphic not related to medical imaging"),
]
_PROMPTS = [p for _, _, p in _LABELS]
_RU = {k: ru for k, ru, _ in _LABELS}
_SUPPORTED = {"chest_xray", "chest_ct"}
_MEM = {}
_MODEL = {}

def _get():
    if "mp" not in _MODEL:
        import open_clip
        model, preprocess = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PaLM-3.3-224x224")
        model.eval()
        tok = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PaLM-3.3-224x224")
        with torch.no_grad():
            text = tok(_PROMPTS)
            tf = model.get_text_features(text)
            tf = tf / tf.norm(dim=-1, keepdim=True)
        _MODEL["mp"] = (model, preprocess)
        _MODEL["text"] = tf
    return _MODEL["mp"], _MODEL["text"]

def _to_pil(a):
    from PIL import Image
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (3, 4) else a.mean(axis=-1)
    lo, hi = np.percentile(a, [2, 98])
    if hi - lo < 1e-6:
        a = np.zeros_like(a)
    else:
        a = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    g = (a * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], axis=-1))

def _impl(a):
    try:
        (model, preprocess), tf = _get()
        img = preprocess(_to_pil(a)).unsqueeze(0)
        with torch.no_grad():
            f = model.get_image_features(img)
            f = f / f.norm(dim=-1, keepdim=True)
            sims = (f @ tf.T)[0]
            probs = torch.softmax(model.logit_scale.exp() * sims, dim=0).numpy()
        order = np.argsort(-probs)
        top1, top2 = order[0], order[1]
        key = _LABELS[top1][0]
        out = {
            "key": key,
            "label_ru": _RU[key],
            "top": float(probs[top1]),
            "second_ru": _RU[_LABELS[top2][0]],
            "margin": float(probs[top1] - probs[top2]),
        }
        if out["top"] < 0.4 or out["margin"] < 0.05:
            out["key"] = "unsure"
            out["label_ru"] = "Роутер не уверен, что перед ним"
        return out
    except Exception as e:
        return {"key": "router_unavailable", "error": str(e)}

def classify(arr2d):
    # оценка с мемоизацией: один и тот же срез не пересчитывается повторно
    a = np.ascontiguousarray(arr2d, dtype=np.float32)
    key = hashlib.md5(a.tobytes()).hexdigest()
    if key in _MEM:
        return _MEM[key]
    res = _impl(a)
    if len(_MEM) > 128:
        _MEM.clear()
    _MEM[key] = res
    return res
