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

def unload_e5():
    """e5 нужен только текстовому RAG — на снимках выгружаем."""
    try:
        import streamlit as st
        st.cache_resource.clear()
    except Exception as e:
        print('unload_e5 cache:', e)
    try:
        import sys
        m = sys.modules.get('__main__')
        if m is not None and hasattr(m, 'encoder'):
            m.encoder = None
    except Exception as e:
        print('unload_e5 main:', e)
    try:
        import pipeline
        pipeline._CACHE['sbert'] = None
        pipeline._SHARED['enc'] = None
    except Exception as e:
        print('unload_e5 pipeline:', e)
    import gc
    gc.collect()
    print('e5 выгружен (вернётся лениво, когда снова понадобится)')
