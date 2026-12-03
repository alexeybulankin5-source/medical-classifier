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

@st.cache_resource
def _load_model():
    return xrv.models.DenseNet(weights='densenet121-res224-chex')

def _sanity(img_u8):
    problems = []
    if min(img_u8.shape) < 200:
        problems.append('изображение слишком маленькое')
    if img_u8.std() < 15:
        problems.append('почти однотонное — снимок, похоже, не читается')
    return problems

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

    for flag in load_xray_flags():
        cls = flag.get('class')
        if cls in pairs and pairs[cls] >= float(flag.get('threshold', 0.5)):
            msg = flag.get('message', 'покажите снимок врачу')
            if flag.get('level') == 'urgent':
                st.error('⚠️ ' + msg)
            else:
                st.warning(msg)
