import hashlib
import numpy as np
import torch

# Классы роутера: несколько промптов на класс, векторы усредняются —
# это стабилизирует zero-shot классификацию против одного размытого промпта.
_LABELS = [
    ("chest_xray", "Рентген грудной клетки", [
        "a chest X-ray radiograph of an adult",
        "a frontal chest radiograph showing lungs and ribs",
    ]),
    ("other_xray", "Рентген другой области", [
        "an X-ray radiograph of a body part other than the chest",
        "an x-ray image of a hand, foot, knee, spine or skull",
    ]),
    ("chest_ct", "КТ-срез грудной клетки", [
        "an axial CT scan slice of the chest showing lungs",
        "a computed tomography slice of the thorax in lung window",
        "a CT image of the chest with lungs and heart",
    ]),
    ("abdomen_ct", "КТ-срез брюшной полости", [
        "an axial CT scan slice of the abdomen showing liver and kidneys",
        "a computed tomography slice of abdominal organs",
        "a CT image of the abdomen with kidneys, liver, spleen or bowel",
    ]),
    ("other_ct", "КТ-срез другой области", [
        "a computed tomography CT scan slice of another body region",
        "a CT scan of the head, neck, spine or pelvis",
    ]),
    ("brain_mri", "МРТ головного мозга", [
        "a magnetic resonance imaging MRI scan of the brain",
        "an axial brain MRI slice of the head",
    ]),
    ("other_mri", "МРТ другой области", [
        "a magnetic resonance imaging MRI scan of another body region",
        "an MRI image of the spine, knee or other organs",
    ]),
    ("not_medical", "Не медицинское изображение", [
        "a photo or graphic not related to medical imaging",
        "a regular photograph of everyday objects",
    ]),
]
_ALL_PROMPTS = [p for _, _, ps in _LABELS for p in ps]
_RU = {k: ru for k, ru, _ in _LABELS}
# диапазоны промптов каждого класса в общем списке
_CLASS_SLOTS, _i = [], 0
for _k, _ru, _ps in _LABELS:
    _CLASS_SLOTS.append((_k, _i, _i + len(_ps)))
    _i += len(_ps)
_CANDIDATES = [
    ("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", True),
    ("ViT-B-32", "laion2b_s34b_b79k"),
]
_MEM = {}
_STATE = {"model": None, "preprocess": None, "text": None, "name": None}

def _get():
    if _STATE["model"] is not None:
        return _STATE
    try:
        import memory_guard
        memory_guard.unload_ensemble()
    except Exception:
        pass
    import open_clip
    last = None
    for mid, pre in _CANDIDATES:
        try:
            if isinstance(pre, str):
                model, preprocess = open_clip.create_model_from_pretrained(
                    mid, pretrained=pre)
                tok = open_clip.get_tokenizer(mid)
            else:
                model, preprocess = open_clip.create_model_from_pretrained(mid)
                tok = open_clip.get_tokenizer(mid)
            model.eval()
            with torch.no_grad():
                text = tok(_ALL_PROMPTS)
                tf = model.encode_text(text)
                tf = tf / tf.norm(dim=-1, keepdim=True)
                # средний вектор на класс (по его промптам), потом нормировка
                means = []
                for _k, _a, _b in _CLASS_SLOTS:
                    m = tf[_a:_b].mean(dim=0)
                    means.append(m / m.norm())
                tf = torch.stack(means)
            _STATE.update(model=model, preprocess=preprocess, text=tf, name=mid)
            print("роутер: загружен", mid, flush=True)
            return _STATE
        except Exception as e:
            last = e
    raise last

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
        _get()
        model, preprocess, tf = _STATE["model"], _STATE["preprocess"], _STATE["text"]
        img = preprocess(_to_pil(a)).unsqueeze(0).to(_STATE.get('dtype', torch.float32))
        with torch.no_grad():
            f = model.encode_image(img)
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
    a = np.ascontiguousarray(arr2d, dtype=np.float32)
    key = hashlib.md5(a.tobytes()).hexdigest()
    if key in _MEM:
        return _MEM[key]
    res = _impl(a)
    if len(_MEM) > 128:
        _MEM.clear()
    _MEM[key] = res
    return res
