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

def _blob_fields(g):
    """Два симметричных крупных раздельных поля по бокам (любой полярности)."""
    from scipy import ndimage
    g = ndimage.median_filter(g, size=7)
    dark = g < g.mean()
    lbl, n = ndimage.label(dark)
    left = right = False
    if n:
        h, w = dark.shape
        sizes = ndimage.sum(dark, lbl, range(1, n + 1))
        for k in np.argsort(sizes)[::-1][:10]:
            comp = lbl == k + 1
            area = float(comp.mean())
            if not 0.08 <= area <= 0.40:
                continue
            ys, xs = np.where(comp)
            cx = float(xs.mean()) / w
            tall = float(ys.max() - ys.min() + 1) / h
            if 0.18 <= cx <= 0.44 and tall >= 0.40:
                left = True
            elif 0.56 <= cx <= 0.82 and tall >= 0.40:
                right = True
    return left and right


def _profile_chest(g):
    """Цифровые снимки: лёгкие сливаются с чёрным фоном. Признак — узкая
    контрастная полоса в центре и живая текстура боковых полей."""
    from scipy import ndimage
    g_med = ndimage.median_filter(g, size=5)
    n_med = (g_med - g_med.min()) / max(float(g_med.max() - g_med.min()), 1e-6)
    n_raw = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)
    prof = ndimage.uniform_filter1d(n_med.mean(axis=0), size=9)
    w = len(prof)
    side_level = float(np.mean([prof[int(0.05 * w):int(0.12 * w)],
                                prof[int(0.88 * w):int(0.95 * w)]]))
    mid_lo, mid_hi = w // 4, 3 * w // 4
    seg = prof[mid_lo:mid_hi]
    for i_off, is_max in ((int(np.argmax(seg)), True), (int(np.argmin(seg)), False)):
        i_star = i_off + mid_lo
        if not (0.30 * w <= i_star <= 0.70 * w):
            continue
        extreme = float(prof[i_star])
        if abs(extreme - side_level) < 0.15:
            continue
        half = (extreme + side_level) / 2.0
        band = (prof >= half) if is_max else (prof <= half)
        lo = i_star
        while lo > 0 and band[lo - 1]:
            lo -= 1
        hi = i_star
        while hi < w - 1 and band[hi + 1]:
            hi += 1
        if (hi - lo + 1) / w > 0.38:
            continue
        col_out = np.ones(w, dtype=bool)
        col_out[max(lo - 3, 0):min(hi + 4, w)] = False
        field2d = (n_med <= half) if is_max else (n_med >= half)
        field2d &= col_out[None, :]
        if field2d.sum() < 300:
            continue
        grad = np.abs(np.diff(n_raw, axis=1))
        tex = float(np.percentile(grad[field2d[:, :-1]], 75))
        if tex < 0.025:
            continue
        return True
    return False


def _detect_inverted(pil_img):
    """Негатив: лёгочные поля светлее срединной зоны."""
    g = np.array(pil_img.convert('L').resize((128, 128))).astype(np.float32)
    h, w = g.shape
    lateral = float(np.concatenate([g[:, :w // 4].ravel(),
                                    g[:, 3 * w // 4:].ravel()]).mean())
    central = float(g[:, w // 3:2 * w // 3].ravel().mean())
    return lateral > central + 15.0


def looks_like_chest_xray(pil_img):
    """Приложение принимает только снимки грудной клетки — любой полярности."""
    rgb = np.array(pil_img.convert('RGB').resize((64, 64))).astype(np.float32)
    if min(rgb.shape[:2]) < 8:
        return False, 'слишком маленькое изображение'
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    if float(sat.mean()) > 25.0:
        return False, 'цветное изображение'
    g = np.array(pil_img.convert('L').resize((128, 128))).astype(np.float32)
    if float(g.std()) < 15.0:
        return False, 'изображение почти однотонное'
    if _blob_fields(g) or _blob_fields(255.0 - g) or _profile_chest(g) or _profile_chest(255.0 - g):
        return True, ''
    return False, 'нет признаков снимка грудной клетки'


def analyze_xray(uploaded_file):
    model = _load_model()
    pil = Image.open(uploaded_file).convert('L')
    img_u8 = np.array(pil)
    problems = _sanity(img_u8)
    if problems:
        st.warning('Снимок выглядит непригодным для разбора: ' + '; '.join(problems)
                   + '. Загрузите полноразмерный контрастный снимок.')
        return
    # полярность: авто-детект + ручной переключатель (модель учили на прямых снимках)
    _manual_inv = st.checkbox('Снимок инвертирован (негатив)? Перевернуть вручную',
                              key='xray_invert_manual')
    _auto_inv = _detect_inverted(pil)
    if _manual_inv or _auto_inv:
        img_u8 = 255 - img_u8
        st.caption('Полярность приведена к стандартной: '
                   + ('вручную, по вашей отметке.' if _manual_inv else
                      'снимок распознан как инвертированный (негатив).')
                   + ' Оценки модели рассчитаны по приведённой версии.')
    _a = img_u8.astype(np.float32)
    _lo, _hi = np.percentile(_a, [2, 98])
    if _hi - _lo < 1e-6:
        _a = np.zeros_like(_a)
    else:
        _a = np.clip((_a - _lo) / (_hi - _lo), 0.0, 1.0) * 255.0
    img = xrv.datasets.normalize(_a, maxval=255)
    # структурный фильтр: у шума нет пространственной структуры
    if _structure_corr(_a) < 0.3:
        st.error('Изображение не похоже на снимок: в нём нет пространственной '
                 'структуры (похоже на шум или синтетику). '
                 'Загрузите настоящий рентген грудной клетки.')
        return
    # домен-фильтр: принимаем только снимки грудной клетки
    # маршрутизатор входа: что вообще перед нами (модальность + область)
    try:
        from router import classify as _route_cls
    except Exception:
        _route_cls = None
    if _route_cls is not None:
        _rt = _route_cls(_a)
        print(f'роутер: {_rt}', flush=True)
        _rk = _rt.get('key')
        _conf = _rt.get('top')
        _conf_s = f' Уверенность маршрутизатора {_conf:.0%}.' if isinstance(_conf, (int, float)) else ''
        if _rk == 'chest_ct':
            st.error('Похоже, это КТ-срез' + _conf_s + ' КТ смотрится на вкладке '
                     '"🔬 DICOM (МРТ/МСКТ): просмотр срезов" — здесь модель trained на рентгенах, разбор не выполняется.')
            return
        if _rk in ('brain_mri', 'other_mri'):
            st.error('Похоже, это МРТ' + _conf_s + ' МРТ разбирается в другом разделе: профильная модель '
                     'для МРТ пока не подключена, разбор не выполняется.')
            return
        if _rk == 'not_medical':
            st.error('Похоже, это не медицинское изображение' + _conf_s + '. '
                     'Приложение разбирает рентген грудной клетки (JPG/PNG или фото плёнки).')
            return
        if _rk == 'unsure':
            st.caption('Маршрутизатор не уверен в типе изображения — разбор продолжен, '
                       'но оценкам стоит доверять с осторожностью.')
        elif _rk == 'other_xray':
            st.warning('Похоже, это рентген другой области тела' + _conf_s + ' '
                       'Модель обучена на снимках грудной клетки: оценки для другой области '
                       'приблизительны. Интерпретирует врач.')
        # chest_xray и router_unavailable — разбор идёт как обычно
    _ok, _why = looks_like_chest_xray(pil)
    if not _ok:
        st.error('Приложение разбирает только снимки грудной клетки. '
                 'Загруженное изображение не похоже на такой снимок (' + _why + '). '
                 'Загрузите, пожалуйста, рентген грудной клетки.')
        return
    with st.spinner('Разбираю снимок ансамблем моделей...'):
        x = torch.from_numpy(xrv.datasets.XRayResizer(224)(img)).unsqueeze(0)
        ens_names, out, ens_spread, ens_votes = ensemble_predict(x)
    pairs = dict(zip(ens_names, out))
    spreads = dict(zip(ens_names, ens_spread))
    votes = dict(zip(ens_names, ens_votes))
    _mv = min(2, max(votes.values())) if votes else 1
    confident = sorted(((n, s) for n, s in pairs.items()
                        if s >= 0.5 and votes.get(n, 0) >= _mv),
                       key=lambda p: -p[1])[:5]
    _dis = [n for n, s in confident if spreads.get(n, 0.0) >= 0.35]
    if _dis:
        st.caption('Модели ансамбля заметно расходятся по: ' + ', '.join(_dis) +
                   '. Оценки по этим признакам менее устойчивы, интерпретирует врач.')
    st.caption('Автоматический разбор даёт предварительные признаки и не заменяет '
               'заключение врача-рентгенолога. Оценка уверенности — не точность.')
    if not confident:
        st.info('Уверенных признаков из списка модели не набралось (порог 0,5). '
                'Это не гарантия отсутствия изменений — покажите снимок врачу.')
        with st.expander('Показать сырые оценки модели (не диагностические)'):
            for name, score in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]:
                st.markdown(f'- {RU_NAMES.get(name, name)} — уверенность модели {score:.0%}')
        return
    _high = sum(1 for s in pairs.values() if s >= 0.7)
    if _high >= 4:
        st.warning('⚠️ Нестандартное изображение: модель дала высокие оценки сразу '
                   'по нескольким патологиям. Такой ровно-высокий профиль '
                   'нехарактерен для клинических снимков — обычно это реакция на '
                   'стоковые, стилизованные или обработанные картинки. '
                   'Разбор остановлен, чтобы не вводить в заблуждение.')
        with st.expander('Показать сырые оценки модели (не диагностические)'):
            for name, score in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]:
                st.markdown(f'- {RU_NAMES.get(name, name)} — уверенность модели {score:.0%}')
        st.info('Загрузите, пожалуйста, обычный клинический снимок грудной клетки '
                '(JPG/PNG или фотографию плёнки) — на таких изображениях разбор '
                'работает осмысленно.')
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

def _interpret_slice(img2d):
    """Предположительная оценка одного среза моделью CheXpert.
    Модель обучена на рентгеновских снимках: на КТ-срезах грудной клетки
    оценка приблизительная, на МРТ и вне грудной клетки — недостоверна.
    Это подсказка, а не диагноз."""
    import torch
    a = np.asarray(img2d, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (3, 4) else a.mean(axis=-1)
    lo, hi = np.percentile(a, [2, 98])
    if hi - lo < 1e-6:
        a = np.zeros_like(a)
    else:
        a = np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0
    img = xrv.datasets.normalize(a, maxval=255)
    x = torch.from_numpy(xrv.datasets.XRayResizer(224)(img)).unsqueeze(0)
    model = _load_model()
    with torch.no_grad():
        out = model(x)[0].numpy()
    return sorted(zip(model.pathologies, out), key=lambda p: -p[1])



# --- Ансамбль: усреднение нескольких моделей вместо одной CheXpert ---
_ENSEMBLE = {"models": None, "names": None}

def _load_ensemble():
    # ленивая загрузка одного раза за сессию; модели обучены на разных базах:
    # CheXpert, RSNA, NIH+CheXpert+PadChest (res224_all), PadChest
    if _ENSEMBLE["models"] is not None:
        return _ENSEMBLE
    def _ram():
        out = {}
        try:
            for line in open('/proc/self/status'):
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    k, v = line.split(':')
                    out[k.strip()] = int(v.split()[0]) // 1024
        except Exception:
            pass
        return out
    print(f'RAM перед ансамблем: {_ram()}', flush=True)
    try:
        import memory_guard
        memory_guard.unload_router()
        memory_guard.unload_e5()
    except Exception:
        pass
    specs = [
        ('densenet121-res224-chex',),
        #('densenet121-res224-rsna',),
        #'densenet121-res224-all',),
        #'densenet121-res224-pc',),
    ]
    models = []
    for weights in specs:
        weights = weights[0]
        try:
            print(f'RAM перед загрузкой {weights}: {_ram()}', flush=True)
            if weights == 'densenet121-res224-chex':
                m = _load_model()  # общая копия из кэша Streamlit, не вторая
            else:
                m = xrv.models.DenseNet(weights=weights)
            m.eval()
            models.append(m)
            print(f'RAM после {weights}: {_ram()}', flush=True)
        except Exception as _e:
            print(f'Модель ансамбля с весами {weights} недоступна: {_e}')
            st.info(f'Модель ансамбля с весами {weights} недоступна: {_e}')
    if not models:
        raise RuntimeError('ни одна модель ансамбля не загрузилась')
    # для каждой патологии считаем, сколько моделей её знают;
    # усредняем по знающим (минимум 2), одиночные классы отбрасываем
    counts = {}
    for m in models:
        for n in m.pathologies:
            counts[n] = counts.get(n, 0) + 1
    def _clean(ns, seen):
        for n in ns:
            n = (n or '').strip()
            if n and counts.get(n, 0) >= min(2, len(models)) and n not in seen:
                seen.add(n)
                yield n
    seen = set()
    names = list(_clean(models[0].pathologies, seen))
    for m in models[1:]:
        names += [n for n in _clean(m.pathologies, seen) if n not in names]
    _ENSEMBLE["models"] = models
    _ENSEMBLE["names"] = names
    print(f'ансамбль: {len(models)} моделей, {len(names)} общих патологий')
    print(f'RAM после ансамбля: {_ram()}', flush=True)
    return _ENSEMBLE



def _structure_corr(a):
    # минимальная лаг-1 автокорреляция по строкам и столбцам (на уменьшенной копии);
    # у настоящих снимков она высокая, у пиксельного шума — около нуля
    a = np.asarray(a, dtype=np.float32)
    if a.shape[0] > 256:
        a = a[::max(1, a.shape[0] // 256)]
    if a.shape[1] > 256:
        a = a[::max(1, a.shape[1] // 256)]
    def _corr(x, y):
        x = x - x.mean(); y = y - y.mean()
        d = float(np.sqrt((x * x).sum() * (y * y).sum()))
        return float((x * y).sum() / d) if d > 1e-9 else 0.0
    return min(_corr(a[:, :-1].ravel(), a[:, 1:].ravel()),
               _corr(a[:-1, :].ravel(), a[1:, :].ravel()))

def ensemble_predict(x):
    # x — подготовленный тензор; возврат: (names, средние оценки)
    ens = _load_ensemble()
    names = ens["names"]
    try:
        _d = next(ens["models"][0].parameters()).dtype
    except Exception:
        _d = x.dtype
    _x = x.to(_d) if _d != x.dtype else x
    with torch.no_grad():
        raw = [m(_x)[0].detach().numpy() for m in ens["models"]]
    med = np.zeros(len(names), dtype=np.float32)
    spread = np.zeros(len(names), dtype=np.float32)
    votes = np.zeros(len(names), dtype=np.int32)
    for i, n in enumerate(names):
        vals = [float(r[m.pathologies.index(n)])
                for m, r in zip(ens["models"], raw) if n in m.pathologies]
        med[i] = np.median(vals)
        spread[i] = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
        votes[i] = sum(1 for v in vals if v >= 0.5)
    return names, med, spread, votes
