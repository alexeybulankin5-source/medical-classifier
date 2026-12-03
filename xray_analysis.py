import io
import numpy as np
import yaml
import torch
import streamlit as st
import torchxrayvision as xrv
from PIL import Image

RU_NAMES = {
    "Lung Opacity": "затемнение в лёгких (общее)",
    "Effusion": "плевральный выпот",
    "Consolidation": "уплотнение лёгочной ткани",
    "Atelectasis": "ателектаз (спадение участка лёгкого)",
    "Edema": "отёк лёгких",
    "Pneumonia": "признаки, характерные для пневмонии",
    "Cardiomegaly": "увеличение тени сердца",
    "Pneumothorax": "пневмоторакс (воздух в плевральной полости)",
    "Fracture": "перелом",
    "Lung Lesion": "объёмное образование лёгких",
    "Support Devices": "медицинские устройства на снимке",
    "Infiltration": "инфильтрация лёгочной ткани",
    "Nodule": "узел в лёгких",
    "Mass": "объёмное образование (масса)",
    "Fibrosis": "фиброз",
    "Emphysema": "эмфизема",
    "Pleural Effusion": "плевральный выпот",
}

DEFAULT_FLAGS = [
    {"id": "pneumothorax", "class": "Pneumothorax", "threshold": 0.5, "level": "urgent",
     "message": "признаки, похожие на пневмоторакс; при выраженной одышке или боли в груди — "
                "неотложная помощь: 103 или 112"},
    {"id": "edema", "class": "Edema", "threshold": 0.6, "level": "soon",
     "message": "возможен отёк лёгких — покажите снимок врачу, не откладывая"},
    {"id": "effusion", "class": "Effusion", "threshold": 0.6, "level": "soon",
     "message": "возможен плевральный выпот — покажите снимок врачу"},
]

@st.cache_data
def load_xray_flags():
    try:
        with open('red_flags.yaml', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        flags = data.get('xray_flags') or []
        return flags if flags else DEFAULT_FLAGS
    except Exception:
        return DEFAULT_FLAGS

@st.cache_resource(ttl=1800)
def _load_model():
    return xrv.models.DenseNet(weights='densenet121-res224-chex')

def _sanity(img_u8):
    problems = []
    if min(img_u8.shape) < 200:
        problems.append('изображение слишком маленькое')
    if img_u8.std() < 15:
        problems.append('почти однотонное — снимок, похоже, не читается')
    return problems

def looks_like_chest_xray(pil_img):
    """Приложение принимает только снимки грудной клетки.
    Грубая проверка: не цветное, контрастное, два симметричных тёмных поля.
    Плюс запасная ветка для снимков на светлом фоне (фото плёнки)."""
    rgb = np.array(pil_img.convert('RGB').resize((64, 64))).astype(np.float32)
    if min(rgb.shape[:2]) < 8:
        return False, 'слишком маленькое изображение'
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    if float(sat.mean()) > 25.0:
        return False, 'цветное изображение'
    g = np.array(pil_img.convert('L').resize((128, 128))).astype(np.float32)
    if float(g.std()) < 15.0:
        return False, 'изображение почти однотонное'
    from scipy import ndimage
    dark = g < g.mean()
    lbl, n = ndimage.label(dark)
    left = right = False
    if n:
        h, w = dark.shape
        sizes = ndimage.sum(dark, lbl, range(1, n + 1))
        for k in np.argsort(sizes)[::-1][:8]:
            comp = lbl == k + 1
            area = float(comp.mean())
            if not 0.04 <= area <= 0.45:
                continue
            ys, xs = np.where(comp)
            cx = float(xs.mean()) / w
            tall = float(ys.max() - ys.min() + 1) / h >= 0.35
            if cx < 0.45 and tall:
                left = True
            elif cx > 0.55 and tall:
                right = True
    if left and right:
        return True, ''
    border = np.concatenate([g[:7].ravel(), g[-7:].ravel(),
                             g[:, :7].ravel(), g[:, -7:].ravel()])
    if border.mean() / 255.0 >= 0.5:
        norm = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)
        lm = float(norm[:, :w // 3].mean())
        cm = float(norm[:, w // 3:2 * w // 3].mean())
        rm = float(norm[:, 2 * w // 3:].mean())
        if lm < cm - 0.10 and rm < cm - 0.10:
            return True, ''
    return False, 'нет двух симметричных тёмных полей, характерных для грудной клетки'


def analyze_xray(uploaded_file):
    model = _load_model()
    pil = Image.open(uploaded_file).convert('L')
    img_u8 = np.array(pil)
    problems = _sanity(img_u8)
    if problems:
        st.warning('Снимок выглядит непригодным для разбора: ' + '; '.join(problems)
                   + '. Загрузите полноразмерный контрастный снимок.')
        return
    img = xrv.datasets.normalize(img_u8.astype(np.float32), maxval=255)
    # домен-фильтр: принимаем только снимки грудной клетки
    _ok, _why = looks_like_chest_xray(pil)
    if not _ok:
        st.error('Приложение разбирает только снимки грудной клетки. '
                 'Загруженное изображение не похоже на такой снимок (' + _why + '). '
                 'Загрузите, пожалуйста, рентген грудной клетки.')
        return
    with st.spinner('Разбираю снимок...'):
        x = torch.from_numpy(xrv.datasets.XRayResizer(224)(img)).unsqueeze(0)
        with torch.no_grad():
            out = model(x)[0].detach().numpy()
    pairs = dict(zip(model.pathologies, out))
    confident = sorted(((n, s) for n, s in pairs.items() if s >= 0.5), key=lambda p: -p[1])[:5]
    st.caption('Автоматический разбор даёт предварительные признаки и не заменяет '
               'заключение врача-рентгенолога. Оценка уверенности — не точность.')
    if not confident:
        st.info('Уверенных признаков из списка модели не набралось (порог 0,5). '
                'Это не гарантия отсутствия изменений — покажите снимок врачу.')
        return
    st.markdown('**Предварительные признаки:**')
    for name, score in confident:
        st.markdown(f'- {RU_NAMES.get(name, name)} — уверенность модели {score:.0%}')

    if st.checkbox('Показать тепловую карту (Grad-CAM)', key='xray_gradcam'):
        show_gradcam(pil, confident[0][0])

    for flag in load_xray_flags():
        cls = flag.get('class')
        if cls in pairs and pairs[cls] >= float(flag.get('threshold', 0.5)):
            msg = flag.get('message', 'покажите снимок врачу')
            if flag.get('level') == 'urgent':
                st.error('⚠️ ' + msg)
            else:
                st.warning(msg)


# --- Grad-CAM: где модель «смотрела» ---
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as _Image

_FEATS = {}

def _hook(m, i, o):
    try:
        if o.requires_grad:
            o.retain_grad()
    except RuntimeError:
        pass  # градиентов нет — для инференса это норма
    _FEATS['a'] = o

def _model_with_hook():
    # хук ставится заново при каждом вызове — привязан к текущей версии модуля,
    # старые хуки снимаются, чужой словарь _FEATS больше не помеха
    model = _load_model()
    model.features._forward_hooks.clear()
    model.features.register_forward_hook(_hook)
    return model

def show_gradcam(pil_gray, top_name):
    model = _model_with_hook()
    img_u8 = np.array(pil_gray)
    img = xrv.datasets.normalize(img_u8.astype(np.float32), maxval=255)
    x = torch.from_numpy(xrv.datasets.XRayResizer(224)(img)).unsqueeze(0)
    # Grad-CAM строит граф и делает backward, поэтому без отключения градиентов
    out = model(x)
    idx = model.pathologies.index(top_name)
    model.zero_grad()
    out[0, idx].backward()
    A_full = _FEATS['a']                 # (1, C, h, w), retain_grad вызван в хуке
    if A_full.grad is None:
        raise RuntimeError('градиент признаков не заполнился — Grad-CAM не сработал')
    weights = A_full.grad[0].mean(dim=(1, 2))    # (C,)
    A = A_full[0].detach()               # (C, h, w) без графа — дальше только визуализация
    cam = torch.relu((weights[:, None, None] * A).sum(0)).numpy()
    cam = (cam - cam.min()) / max(cam.max() - cam.min(), 1e-6)
    cam = np.array(_Image.fromarray((cam * 255).astype('uint8')).resize((224, 224))) / 255.0
    small = np.array(_Image.fromarray(img_u8).resize((224, 224)))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(small, cmap='gray')
    ax.imshow(cam, cmap='jet', alpha=0.4)
    ax.set_title(f'Grad-CAM: зоны, повлиявшие на оценку «{top_name}»', fontsize=10)
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=110)
    plt.close(fig)
    buf.seek(0)
    st.image(buf, caption='Подсветка показывает, какие зоны снимка сильнее всего '
                          'повлияли на оценку модели. Это не медицинская разметка '
                          'и не область поражения.')
