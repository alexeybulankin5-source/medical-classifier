# -*- coding: utf-8 -*-
"""Экономия RAM на Streamlit Cloud: тяжёлые модели держим по одной.
Перед загрузкой ансамбля рентгена выгружаем CLIP-роутер, и наоборот."""
import gc

def unload_router():
    try:
        import router
        s = getattr(router, '_STATE', None)
        if s and s.get('model') is not None:
            for k in list(s.keys()):
                s[k] = None
            gc.collect()
            print('роутер выгружен из памяти (освобождено место)')
    except Exception as e:
        print('unload_router:', e)

def unload_ensemble():
    try:
        import xray_analysis
        ens = getattr(xray_analysis, '_ENSEMBLE', None)
        if ens and ens.get('models') is not None:
            ens['models'] = None
            ens['names'] = None
            gc.collect()
            print('ансамбль рентгена выгружен из памяти (освобождено место)')
    except Exception as e:
        print('unload_ensemble:', e)
