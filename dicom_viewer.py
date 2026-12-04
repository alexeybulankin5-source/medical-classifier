import streamlit as st
import numpy as np

WINDOWS = {
    "лёгочные окна": (-600, 1500),      # центр HU, ширина HU
    "окна средостения": (40, 400),
    "костные окна": (300, 1500),
}

def _mask(name):
    s = str(name or '').strip()
    return (s[0] + '…' if s else '—')

def _age(birth, study_date):
    try:
        b = str(birth or ''); d = str(study_date or '')
        if len(b) >= 4 and len(d) >= 4 and b[:4].isdigit():
            return max(0, int(d[:4]) - int(b[:4]))
    except Exception:
        pass
    return None

def show_dicom(uploaded_file):
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(uploaded_file)
    st.caption('DICOM читается локально, в памяти сессии. Персональные данные маскируются.')
    cols = st.columns(4)
    cols[0].metric('Модальность', str(getattr(ds, 'Modality', '—')))
    age = _age(getattr(ds, 'PatientBirthDate', ''), getattr(ds, 'StudyDate', ''))
    cols[1].metric('Возраст', (str(age) + ' лет') if age is not None else '—')
    cols[2].metric('Пол', str(getattr(ds, 'PatientSex', '—')) or '—')
    cols[3].metric('Имя пациента', _mask(getattr(ds, 'PatientName', '')))

    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3 and getattr(ds, 'NumberOfFrames', 1) > 1:
        idx = st.slider('Срез', 0, arr.shape[0] - 1, arr.shape[0] // 2)
        plane = arr[idx]
        st.caption(f'Серия из {arr.shape[0]} срезов. Показан срез {idx + 1}.')
    elif arr.ndim == 3:
        plane = arr[0]
        st.caption('Многоплоскостные данные: показан первый срез.')
    else:
        plane = arr

    plane_raw = plane.copy()  # сырые HU — для роутера и гейта по воздуху
    mode = str(getattr(ds, 'Modality', ''))
    if mode == 'CT' and plane.min() < -100:   # реальные единицы Хаунсфилда
        c, w = WINDOWS[st.select_slider('Окно', list(WINDOWS), 'лёгочные окна')]
        lo, hi = c - w / 2, c + w / 2
        plane = np.clip(plane, lo, hi)
    else:                                     # МРТ и сканы без HU: растяжка контраста
        lo, hi = np.percentile(plane, 1), np.percentile(plane, 99)
        if hi > lo:
            plane = np.clip(plane, lo, hi)
    img = 255 * (plane - plane.min()) / max(np.ptp(plane), 1e-6)
    st.image(img.astype(np.uint8), use_container_width=True)
    try:
        from xray_analysis import _interpret_slice as _islice, RU_NAMES as _RU
        from router import classify as _route_cls
    except Exception:
        _islice, _RU, _route_cls = None, {}, None
    _show_ai = st.checkbox('Предположительная оценка моделью (экспериментально)', key='dicom_ai')
    if _show_ai:
        if _islice is None:
            st.error('Модуль оценки недоступен')
        elif _route_cls is None:
            st.info('Маршрутизатор недоступен — слепая оценка отключена (это не ошибка среза).')
        else:
            try:
                # детерминированный гейт: в срезе грудной клетки много воздуха (< -700 HU)
                _air = float(np.mean(np.asarray(plane_raw) < -700)) if mode == 'CT' else None
                # роутеру отдаём срез в естественном контрасте, без лёгочного окна
                _route = _route_cls(plane_raw)
                print('роутер(dicom):', _route.get('key'), round(_route.get('top') or 0, 3), flush=True)
                st.caption('Маршрутизатор: ' + str(_route.get('label_ru', '—'))
                           + ((' ({:.0%})'.format(_route.get('top'))) if _route.get('top') else ''))
                if _route.get('key') == 'chest_ct' and _air is not None and _air < 0.05:
                    _route = {'key': 'abdomen_ct',
                              'label_ru': 'КТ брюшной полости (в срезе нет воздушной лёгочной ткани)',
                              'top': _route.get('top')}
                _pairs = _islice(plane) if _route.get('key') == 'chest_ct' else None
                if _route.get('key') == 'router_unavailable':
                    st.info('Маршрутизатор загрузить не удалось — оценка отключена.')
                elif _pairs is None:
                    _msgs = {
                        'chest_xray': 'Роутер: похоже на рентген грудной клетки — для рентгена есть отдельная вкладка.',
                        'brain_mri': 'Роутер: похоже на МРТ головного мозга — профильная модель пока не подключена, разбор не выполняется.',
                        'other_mri': 'Роутер: похоже на МРТ другой области — профильная модель пока не подключена.',
                        'other_ct': 'Роутер: похоже на КТ другой области — профильная модель пока не подключена.',
                        'abdomen_ct': 'Роутер: похоже на КТ брюшной полости (например, почки, печень) — модель обучена на грудной клетке, разбор не выполняется.',
                        'not_medical': 'Роутер: срез не распознан как медицинское изображение — разбор не выполняется.',
                    }
                    st.info(_msgs.get(_route.get('key'),
                           'Роутер: область не поддерживается — разбор не выполняется (интерпретирует врач).')
                           + (f' Уверенность маршрутизатора {_route.get("top"):.0%}.' if _route.get('top') else ''))
                else:
                    if sum(1 for _, s in _pairs[:5] if s >= 0.7) >= 4:
                        st.warning('⚠️ Ровно-высокий профиль: модель неуверенно интерпретирует '
                                   'этот срез — оценкам доверять нельзя.')
                        with st.expander('Показать сырые оценки модели (не диагностические)'):
                            for _n, _s in _pairs[:10]:
                                st.markdown(f'- {_RU.get(_n, _n)} — уверенность модели {_s:.0%}')
                    elif not any(s >= 0.5 for _, s in _pairs[:5]):
                        st.info('Уверенных признаков на этом срезе модель не нашла (порог 0,5). '
                                'Это не гарантия отсутствия изменений — интерпретирует врач.')
                    else:
                        st.markdown('**Предположительные признаки на этом срезе** '
                                    '(очень приблизительно — модель обучена на рентгеновских '
                                    'снимках, а не на КТ/МРТ; это не диагноз):')
                        for name, score in _pairs[:5]:
                            if score >= 0.5:
                                st.markdown(f'- {_RU.get(name, name)} — уверенность модели {score:.0%}')
            except Exception as _e:
                st.info(f'Оценка среза недоступна: {_e}')
    st.info('Просмотр срезов даёт ориентир, но не заменяет заключение рентгенолога. '
            'Для интерпретации серии покажите её врачу.')
