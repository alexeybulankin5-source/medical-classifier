import os
import streamlit as st

for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
    if k not in os.environ and k in st.secrets:
        os.environ[k] = st.secrets[k]
import json
import os

import numpy as np
import streamlit as st
try:
    from adaptive import render_followups
except ImportError:
    def render_followups(*args, **kwargs):
        return None


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- НАСТРОЙКА СТРАНИЦЫ И ВИЗУАЛЬНАЯ ТЕМА (бирюза) ---
st.set_page_config(page_title="Медицинский ассистент", page_icon="🩺", layout="wide")
st.markdown("""
<style>
    h1, h2, h3 { color: #00796B; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E0F2F1 0%, #F4FBFA 60%);
    }
    .stButton > button { border-color: #009688; color: #00695C; }
    .stButton > button:hover { background-color: #B2DFDB; }
    /* --- докрутка: насыщенная бирюза --- */
    .stButton > button {
        background-color: #00897B; color: #FFFFFF;
        border: none; border-radius: 20px; font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #00695C; color: #FFFFFF;
        transform: translateY(-1px);
        box-shadow: 0 3px 10px rgba(0, 105, 92, 0.25);
    }
    .stButton > button:focus { box-shadow: 0 0 0 3px rgba(0, 137, 123, 0.35); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #B2DFDB 0%, #E0F2F1 45%, #F4FBFA 100%);
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #00695C; }
    h1, h2, h3 { color: #00695C; }
    [data-testid="stExpander"] details { border: 1px solid #B2DFDB; border-radius: 10px; }
    [data-testid="stExpander"] summary { color: #00695C; font-weight: 600; }
    .stAlert { border-radius: 10px; }
    a { color: #00897B; }
    hr { border-color: #B2DFDB; }
    /* --- конец докрутки --- */
</style>
""", unsafe_allow_html=True)
# --- конец настройки страницы и темы ---

# --- ПУТИ К ФАЙЛАМ ---
PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(PROJECT_PATH, 'knowledge.json')
LOG_PATH = os.path.join(PROJECT_PATH, 'unknown_queries.txt')
EMB_PATH = os.path.join(PROJECT_PATH, 'class_embeddings.npz')

# --- ЗАГРУЗКА РЕСУРСОВ ---
@st.cache_resource
def _get_encoder():
    return SentenceTransformer("intfloat/multilingual-e5-small")

def _encoder():
    global encoder
    if encoder is None:
        encoder = _get_encoder()
    return encoder

@st.cache_resource
def load_resources(_kb_md5=''):
    global kb, encoder, CLASS_NAMES, CLASS_EMBEDDINGS
    
    try:
        # Загрузка базы знаний
        with open(KB_PATH, 'r', encoding='utf-8-sig') as f:
            kb = json.load(f)
            
        # Загрузка векторов
        if os.path.exists(EMB_PATH):
            data = np.load(EMB_PATH, allow_pickle=True)
            CLASS_EMBEDDINGS = data['embeddings']
            CLASS_NAMES = data['names'].tolist()
        else:
            st.error("❌ Файл class_embeddings.npz не найден")
            st.stop()
            
        # Энкодер не грузим на старте — лениво через _encoder()
        encoder = None
        
    except Exception as e:
        st.error(f"Ошибка: {e!s}")
        raise
        
    return kb, encoder, CLASS_NAMES, CLASS_EMBEDDINGS

import hashlib as _h_cache
_kb_md5 = _h_cache.md5(open(KB_PATH, "rb").read()).hexdigest()[:8]
from pipeline import get_scores_for_names, warm
import pipeline as pl

kb, encoder, CLASS_NAMES, CLASS_EMBEDDINGS = load_resources(_kb_md5)
# warm() отложен: запустится лениво при первом текстовом запросе (см. score_vector)

# --- ВЕРСИЯ ДАННЫХ (диагностика расхождений) ---
import hashlib as _hl
_kb_md5 = _hl.md5(open(KB_PATH, "rb").read()).hexdigest()[:8]
try:
    _n_drafts = sum(1 for v in kb.get("classes", kb).values()
                    if "черновик" in (v.get("desc") or "").lower())
except Exception:
    _n_drafts = -1
try:
    _n_recs = sum(1 for v in kb.get("classes", kb).values() if v.get("recommendations"))
    _n_cls = len(kb.get("classes", kb))          # записей в базе знаний
    _n_cls_model = len(CLASS_NAMES)               # классов в модели
except Exception as _e:
    _n_recs = f'ERR {_e!r}'
    _n_cls = -1
st.sidebar.caption(f"KB-версия: {_kb_md5} • классов в модели: {_n_cls_model} • записей в KB: {_n_cls} • с рекомендациями: {_n_recs}")
st.sidebar.caption("BUILD: BUILD-2026-11-23-A")

# --- ДИСАМБИГУАЦИЯ ДАВЛЕНИЯ (правило сильнее сходств) ---
import re as _re
_CONS = "бвгджзклмнпрстфхцчшщbcdfghjklmnpqrstvwxz"
_RUN4 = _re.compile("[" + _CONS + "]{4,}")
_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "йцукенгшщзхъ", "фывапролдж", "ячсмитьбю")
_RUN3 = _re.compile("[" + _CONS + "]{3}")

def _gib_word(w):
    if _RUN4.search(w):
        return True
    m = _RUN3.search(w)
    if m:
        cons = sum(1 for c in w if c in _CONS)
        if cons / len(w) >= 0.75:
            return True
    wl = w.lower()
    for row in _KEYBOARD_ROWS:
        if len(wl) >= 5 and all(c in row for c in wl):
            return True
    return False

def is_gibberish_query(t):
    words = _re.findall(r"[а-яёa-z]{3,}", t.lower())
    if not words:
        return True
    return all(_gib_word(w) for w in words)
def _bp_override(text, top_names):
    t = text.lower()
    m = _re.search(r"(\d{2,3})\s*(?:на|/|–|-)\s*(\d{2,3})", t)
    if m:
        hi, lo = int(m.group(1)), int(m.group(2))
        if hi >= 140 or lo >= 90:
            crisis = ["разрывается", "распирает", "тошнит", "тошнота", "рвот", "мушки",
                      "пелена", "шумит в ушах", "звон в ушах", "не сбивается", "не сбил",
                      "давит в груди", "боль в груди", "перекос", "онемел",
                      "речь нарушилась", "смазан", "двоится", "мутит"]
            if any(w in t for w in crisis):
                return "гипертонический криз" if "гипертонический криз" in top_names else None
            return "гипертония" if "гипертония" in top_names else None
        if hi <= 110:
            return "гипотония" if "гипотония" in top_names else None
    if any(w in t for w in ["повышенное давление", "высокое давление",
                            "подскочило давление", "давление подскочило"]):
        return "гипертония" if "гипертония" in top_names else None
    if any(w in t for w in ["низкое давление", "пониженное давление",
                            "давление упало", "упало давление"]):
        return "гипотония" if "гипотония" in top_names else None
    return None

# --- КРАСНОФЛАЖКОВЫЙ СЛОЙ (правила важнее сходств) ---
_REDFLAG_RULES = [
    (["отняла", "отнялась", "онемела", "не слушается", "парализова"],
     ["речь", "говорить", "говорю", "лицо", "перекос", "век", "рука", "нога", "половин"],
     "инсульт"),
    (["речь нарушилась", "не могу говорить", "не могу сказать", "речь нарушил",
      "понимать перестал", "слова не выговариваю"],
     [], "инсульт"),
    (["свет не выношу", "светобоязнь", "боли в глазах от света", "не могу опустить подбородок",
      "ригидность", "сыпь не бледнеет", "звездочк"],
     ["температура", "температур", "39", "38.5", "38,5", "рвота", "тошнит"],
     "менингит"),
    (["давит в груди", "жжёт за грудиной", "жгучая боль за грудиной", "боль за грудиной"],
     ["отдаёт в руку", "отдает в руку", "в левую руку", "в челюсть", "в лопатку",
      "холодный пот", "прошло больше 20 минут", "нитроглицерин не помог"],
     "инфаркт миокарда"),
    (["внезапная одышка", "стало тяжело дышать", "не хватает воздуха в покое",
      "задыхаюсь внезапно"],
     ["кровохарканье", "боль при вдохе", "посинели губ", "синие губы", "обморок",
      "после операции", "после перелёта", "после перелета", "долго лежал", "долго лежала"],
     "тромбоэмболия лёгочной артерии"),
    (["нет месячных", "месячных нет",
      "не пришли месячные", "месячные не пришли", "задержка месячных"],
     ["живот", "боли", "боль", "болит", "внизу", "тянет", "кровянист", "мажет"],
     "внематочная беременность"),
    (["справа внизу живота", "правая нижняя часть живота", "правый низ живота",
      "боль смещается в правую", "у пупка и смещается"],
     ["тошнит", "тошнота", "рвота", "температур", "нет аппетита"],
     "аппендицит"),
    (["отёк губ", "отек губ", "опухли губы", "опухли губ", "отёк языка", "опух язык",
      "отёк горла", "отек горла", "опухло горло", "сдавило горло", "не могу вдохнуть",
      "хрипы при дыхании", "свистит в горле"],
     ["после еды", "после орех", "после укуса", "после укола", "после лекарства",
      "после препарата", "принял таблетку", "приняла таблетку", "осы", "пчел"],
     "анафилаксия"),
    (["рвота с кровью", "рвет кровью", "рвёт кровью", "кровь в рвоте", "рвотные массы с кровью",
      "чёрный стул", "черный стул", "стул чёрного цвета", "стул дёгтем", "дегтеобразный стул",
      "кофейной гущей", "мелена"],
     [],
     "кровотечение ЖКТ"),
    (["перекос", "перекош", "асимметрия лица"], [], "инсульт"),
    (["речь невнятн", "речь смазыва", "речь нарушил", "заплетается речь"], [], "инсульт"),
    (["пропала сила", "не смог поднять", "онемела рука", "онемела вся",
      "потеря зрения", "потерял зрение", "потеряла зрение", "внезапно ослеп"],
     ["внезапн", "вдруг", "резко", "час назад", "полчаса", "сразу"], "инсульт"),
    (["нарушена координация", "нарушилась координация"],
     ["внезапн", "вдруг", "резко"], "инсульт"),
    (["слабость в левой", "слабость в правой", "слабость в одной", "слабость в половине"],
     ["внезапн", "вдруг", "резко"], "инсульт"),
    (["из заднего прохода"], ["крови", "кровь", "слабост", "головокруж", "бледн", "темнеет"], "кровотечение ЖКТ"),
    (["отёк", "отек", "опухл", "распухл"], ["горл", "дыш", "язык", "губ", "глотк", "дыха"], "анафилаксия"),
    (["сыпь", "крапивниц"], ["одышк", "свистящ", "удушь", "укус", "лекарств", "дыш", "дыха"], "анафилаксия"),
    (["чёрный стул", "смолистый", "кофейная гуща", "рвота кровью", "рвота с кровью"], [], "кровотечение ЖКТ"),
    (["давление подскочил", "скачок давления", "гипертонический криз", "давление до 1", "давление 18", "давление 19", "давление 20"], [], "гипертонический криз"),
    (["затруднено дыхание", "глотание и дыхание", "трудно дышать", "тяжело дышать",
      "не могу дышать", "дыхание затруднено"],
     ["горло", "глот", "миндалин", "лимфоузл", "температур", "кашл", "груд", "сдавил"],
     "затруднение дыхания"),
]
def _redflag_check(text, top_names):
    t = text.lower()
    warn = None
    for req, extra, target in _REDFLAG_RULES:
        if any(w in t for w in req) and (not extra or any(w in t for w in extra)):
            if target in top_names:
                return target, None
            if warn is None:
                warn = target
    return None, warn


# --- ЛОГИРОВАНИЕ НЕИЗВЕСТНЫХ ЗАПРОСОВ ---
def log_unknown_query(query: str):
    if not query.strip(): 
        return False
    if is_gibberish_query(query):
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            with open(LOG_PATH, 'a', encoding='utf-8') as f:
                f.write("[gibberish] " + query + chr(10))
            st.session_state.setdefault("unknown_log", []).append("[gibberish] " + query)
            return True
        except Exception as e:
            print(f"Ошибка записи: {e}")
            return False
    
    try:
        user_emb = _encoder().encode(["query: " + query])[0]
        sims = get_scores_for_names(query, CLASS_NAMES)
        
        if np.max(sims) < 0.55:
            try:
                os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
                with open(LOG_PATH, 'a', encoding='utf-8') as f:
                    f.write(f"{query}\n")
                st.session_state.setdefault("unknown_log", []).append(query)
                return True
            except Exception as e:
                print(f"Ошибка записи: {e}")
                return False
    except Exception as e:
        st.error(f"Ошибка обработки: {e!s}")
        return False
    return False

import re as _are

def _allergy_override(text, top5):
    """Отёк губ/лица/языка/глотки — приоритет отёку Квинке, а не "заедам" по слову губы."""
    t = text.lower().replace("ё", "е")
    sw = _are.search(r"(опух|припух|распух|отек)", t)
    zone = _are.search(r"(губ|язык|лица|лицо|глот|горл|век)", t)
    if not (sw and zone):
        return None
    cand = [c for c in CLASS_NAMES if "квинке" in c.lower().replace("ё", "е")]
    return cand[0] if cand else None

# --- ИНТЕРФЕЙС ПРИЛОЖЕНИЯ ---
st.title("🩺 MedBot Duo")
with st.sidebar:
    with st.expander("📖 Как пользоваться", expanded=True):
        st.markdown(
            "**1. Жалобы** — опишите словами, что беспокоит. Обычными, разговорными: "
            "«порезал ногу, идёт кровь», «болит горло и температура».\n\n"
            "**2. Анализы** — загрузите файл или вставьте текст бланка; бот распознаёт "
            "основные показатели и соотносит их с жалобами.\n\n"
            "**3. Снимок рентгена** — в разделе расшифровки рентгена загрузите снимок "
            "JPG/PNG: модель покажет предварительные признаки с уровнем уверенности "
            "(порог 0,5), по чекбоксу — тепловую карту Grad-CAM. Это ориентир, "
            "не заключение рентгенолога.\n\n"
            "**4. DICOM (МРТ/МСКТ)** — загрузите файл .dcm: метрики исследования "
            "(имя пациента маскируется), срезы серий слайдером и оконные пресеты "
            "для МСКТ. Интерпретирует серию врач.\n\n"
            "**5. Второе мнение** — задайте вопрос по разобранному случаю: "
            "«на что ещё похоже?», «стоит ли к врачу срочно?»\n\n"
            "---\n"
            "🩺 **Это ориентир, а не врачебное заключение.** При сильной боли, кровотечении, "
            "потере сознания или симптомах, перечисленных в красных флагах, — "
            "скорая: [103](tel:103) или [112](tel:112). Окончательное решение — за врачом."
        )
    with st.expander("🔒 Персональные данные и 152-ФЗ", expanded=False):
        st.markdown(
            "**Что происходит с вашими данными:**\n\n"
            "- Загруженные анализы и описания жалоб обрабатываются **локально, в памяти текущей сессии**; "
            "после закрытия страницы они не сохраняются.\n"
            "- Данные не передаются третьим лицам и не используются для обучения моделей.\n"
            "- Медицинские сведения — особая категория персональных данных "
            "(ст. 10 152-ФЗ «О персональных данных»): они обрабатываются только по вашему "
            "добровольному согласию и лишь в объёме, нужном для разбора вашего запроса.\n"
            "- Вы вправе запросить удаление любых своих данных у оператора сервиса "
            "(контакты — в политике обработки персональных данных).\n\n"
            "Продолжая пользоваться приложением, вы подтверждаете согласие с изложенным."
        )
        consent = st.checkbox("Я прочитал(а) и согласен(а) с условиями обработки данных")
    if not consent:
        st.info("ℹ️ Работа с приложением — ваше добровольное согласие на обработку "
                "указываемых данных (152-ФЗ). Подробности — в блоке «Персональные данные» слева.")

st.info("🩺 MedBot Duo помогает сориентироваться в симптомах, но не заменяет консультацию врача. При тревожных признаках — обращайтесь за неотложной помощью.")
st.markdown("Интеллектуальная система первичной диагностики")

# ==== RAG-слой источников (волна 10) ====
import json as _rj, numpy as _rnp
try:
    _rag_kb = _rj.load(open("rag_knowledge.json", encoding="utf-8"))
    _rag_e = _rnp.load("rag_embeddings.npz", allow_pickle=True)
    _rag_X = _rag_e["embeddings"].astype(_rnp.float32)
    _rag_X /= (_rnp.linalg.norm(_rag_X, axis=1, keepdims=True) + 1e-9)
    _rag_names = [str(x) for x in _rag_e["names"]]
    _RAG_READY = True
except Exception:
    _RAG_READY = False

@st.cache_resource
def _load_rag_e5():
    from sentence_transformers import SentenceTransformer
    return _get_encoder()

def _rag_hits(text, dx=None, k=2):
    """Подбор источников по диагнозу и жалобам: детерминированные правила, а не косинус.
    e5-small на этой базе давал нерелевантные совпадения (замеры: 'болит горло' -> пиелонефрит)."""
    t = (str(dx or "") + " " + str(text or "")).lower().replace("ё", "е")
    rules = [
        (("квинке", "анафилакс", "крапивниц", "отек губ", "отек лица", "отек языка"), "Крапивница и анафилаксия"),
        (("тиреоидит", "хашимото"), "Аутоиммунный тиреоидит"),
        (("гипотиреоз",), "Гипотиреоз"),
        (("тиреотоксикоз", "базедов", "грейвс"), "Тиреотоксикоз"),
        (("криз",), "Гипертонический криз"),
        (("гипертенз", "гипертони"), "Артериальная гипертензия"),
        (("инфаркт",), "Инфаркт миокарда"),
        (("ибс", "стенокард", "коронарн"), "ИБС и стенокардия"),
        (("фибрилляц", "мерцательн", "аритм"), "Фибрилляция предсердий"),
        (("инсульт",), "Инсульт"),
        (("тромбоэмбол", "тэла", "легочной артерии"), "Тромбоэмболия лёгочной артерии"),
        (("пневмони", "воспаление легких"), "Пневмония"),
        (("орви", "грипп", "фарингит", "тонзиллит", "ринит", "ларингит", "трахеит", "ложный круп", "ангина", "сопли", "насморк", "простуд"), "ОРВИ и грипп"),
        (("диабет",), "Сахарный диабет 2 типа"),
        (("анемия", "ферритин"), "Железодефицитная анемия"),
        (("гэрб", "рефлюкс", "изжог"), "ГЭРБ"),
        (("язвен", "хеликобактер", "гастрит", "дуоденит"), "Язвенная болезнь и хеликобактер"),
        (("раздраженнного кишечника", "срк"), "Синдром раздражённого кишечника"),
        (("мигрень",), "Мигрень"),
        (("головной боли напряжения",), "Головная боль напряжения"),
        (("артроз", "гонартроз", "коксартроз", "остеоартр"), "Остеоартроз"),
        (("цистит",), "Цистит"),
        (("пиелонефрит", "воспаление почек"), "Пиелонефрит"),
        (("мочекаменн", "уролитиаз", "почечной колик"), "Мочекаменная болезнь"),
        (("дерматит", "экзем"), "Атопический дерматит"),
        (("астма",), "Бронхиальная астма"),
        (("хобл", "эмфизем", "хронический бронхит"), "ХОБЛ"),
        (("паническ", "тревож"), "Тревожные расстройства и панические атаки"),
        (("депресс",), "Депрессия"),
        (("бессонниц", "инсомни", "плохой сон", "не могу уснуть", "нарушение сна", "нарушился сон"), "Бессонница"),
        (("лактаз", "непереносимость молочн"), "Лактазная недостаточность"),
        (("целиаки", "глютен"), "Целиакия"),
        (("поликистоз", "спкя"), "СПКЯ"),
        (("атеросклероз", "дислипидем", "холестерин"), "Атеросклероз и дислипидемия"),
        (("остеопор",), "Остеопороз"),
    ]
    hits = []
    for keys, topic in rules:
        if any(w in t for w in keys):
            hits.append(topic)
        if len(hits) >= k:
            break
    return [(h, 1.0) for h in hits]

def _tiebreak_pick(sims, text):
    """При ничьей argmax (разница < 0.01) предпочитаем класс, чьё имя дословно встречается в запросе."""
    import re as _re2
    order = np.argsort(np.asarray(sims))[::-1]
    i0 = int(order[0])
    if len(order) < 2 or float(sims[i0]) - float(sims[order[1]]) > 0.01:
        return i0
    toks = set(_re2.findall(r"[а-яёa-z]{4,}", (text or "").lower()))
    best, best_hits = i0, -1
    for i in order[:10]:
        if float(sims[i0]) - float(sims[int(i)]) > 0.01:
            break
        nm = CLASS_NAMES[int(i)].lower()
        hits = sum(1 for w in toks if w in nm)
        if hits > best_hits:
            best, best_hits = int(i), hits
    return best


def _tonsil_override(text, top5):
    """Маркеры ангины сильнее сходства: миндалины и белый налёт -> тонзиллит/ангина."""
    t = (text or "").lower().replace("ё", "е")
    if not any(w in t for w in ("миндалин", "белый налет", "гнойные пробки", "пробки в горле", "налет на гландах", "гной в горле")):
        return None
    for c in top5:
        cl = (c or "").lower()
        if "тонзилл" in cl or "ангин" in cl:
            return c
    for c in CLASS_NAMES:
        cl = (c or "").lower()
        if "тонзилл" in cl or "ангин" in cl:
            return c
    return None


def _symptom_override(text, top5):
    """Симптомные маркеры сильнее сходства: мигрень, диабет, отёк Квинке."""
    t = (text or "").lower().replace("ё", "е")

    def pick(sub):
        for c in top5:
            if sub in (c or "").lower():
                return c
        for c in CLASS_NAMES:
            if sub in (c or "").lower():
                return c
        return None

    mig = sum(1 for w in ("половин", "с одной стороны", "односторонн", "светобоязн", "фотофобия", "пульсирующ") if w in t)
    if mig >= 2:
        c = pick("мигрень")
        if c:
            return c
    diab = sum(1 for w in ("жажда", "полиури", "частое мочеиспускание", "много пью") if w in t)
    if diab >= 2:
        c = pick("диабет")
        if c:
            return c
    swell = any(w in t for w in ("отек", "опухли", "распухли", "отекает"))
    face = any(w in t for w in ("губ", "лиц", "язык", "гортан", "глотк"))
    if swell and face:
        c = pick("квинке")
        if c:
            return c
    if any(w in t for w in ("понос", "диарея", "жидкий стул", "расстройство кишечника", "частый стул")):
        c = pick("диарея") or pick("кишечная инфекция") or pick("гастроэнтерит")
        if c:
            return c
    return None


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📝 Жалобы", "🧪 Анализы", "🦴 Снимки (рентген)", "📈 ЭКГ", "📊 Аналитика", "💬 Второе мнение"])


# --- СПРАВОЧНИКИ: функции для вкладок рентген/ЭКГ ---
URG_REF = {
    "норма":      ("✅", "Не требует действий"),
    "наблюдение": ("👀", "Наблюдение — при жалобах к врачу"),
    "планово":    ("🗓", "Плановое обследование"),
    "срочно":     ("⚠️", "Обратиться в ближайшие дни"),
    "экстренно":  ("🚨", "Неотложная помощь"),
}
_KB = kb.get("classes", kb) if isinstance(kb, dict) else {}

def _load_ref(fname):
    return json.load(open(fname, encoding="utf-8"))["items"]

def _get_recs(info):
    recs = info.get("recommendations") or info.get("recommendation") or {}
    if isinstance(recs, dict):
        return recs.get("specialist", ""), recs.get("advice", recs.get("text", ""))
    return "", str(recs)

def render_findings_ref(items, prefix):
    c1, c2 = st.columns([2, 3])
    urg_filter = c1.multiselect(
        "Показать по срочности:", list(URG_REF), default=["срочно", "экстренно"],
        format_func=lambda u: f"{URG_REF[u][0]} {u}", key=f"{prefix}_urg",
    )
    search = c2.text_input("Поиск:", placeholder="например: ST, пневмо, ритм",
                           key=f"{prefix}_search").strip().lower()
    visible = items
    if urg_filter:
        visible = [i for i in visible if i["urgency"] in urg_filter]
    if search:
        visible = [i for i in visible if search in
                   (i["finding"] + " " + i["picture"] + " " + i["means"]).lower()]
    from collections import Counter
    cnt = Counter(i["urgency"] for i in visible)
    cols = st.columns(len(URG_REF))
    for col, (u, (emoji, label)) in zip(cols, URG_REF.items()):
        col.metric(f"{emoji} {u}", cnt.get(u, 0))
    if not visible:
        st.info("Ничего не найдено — ослабьте фильтры.")
        return
    st.divider()
    pick = st.selectbox(
        "Заключение:", [i["finding"] for i in visible],
        format_func=lambda f: next(f"{URG_REF[i['urgency']][0]} {f}" for i in visible if i["finding"] == f),
        key=f"{prefix}_pick",
    )
    it = next(i for i in visible if i["finding"] == pick)
    emoji, label = URG_REF[it["urgency"]]
    top = st.columns([1, 4])
    top[0].markdown(f"<div style='font-size:52px;text-align:center'>{emoji}</div>", unsafe_allow_html=True)
    with top[1]:
        st.subheader(it["finding"])
        st.markdown(f"**Срочность:** {label}")
    st.markdown("### 🔬 Что видно на исследовании")
    st.write(it["picture"])
    st.markdown("### 🧠 Что это значит")
    st.write(it["means"])
    if it["related"]:
        st.markdown("### 🔗 Связанные понятия из базы")
        for rel in it["related"]:
            info = _KB.get(rel) if isinstance(_KB, dict) else None
            if not info:
                continue
            with st.expander(rel):
                st.write(info.get("description") or info.get("desc") or "описание не заполнено")
                _spec, _adv = _get_recs(info)
                if _adv:
                    st.markdown("🩺 **Рекомендации:**")
                    st.write(_adv)
    st.markdown("### 🩺 Что делать")
    st.success(it["advice"])
    if it["urgency"] == "экстренно":
        st.error("🚨 Эти признаки требуют неотложной помощи. Не откладывайте — вызывайте скорую.")
    elif it["urgency"] == "срочно":
        st.warning("⚠️ Обратитесь к врачу в ближайшие дни — состояние требует контроля.")


with tab1:
    st.header("📝 Анализ жалоб")
    _pending = st.session_state.pop("adaptive_pending", None)
    user_input = st.text_area("Опишите жалобы:", height=150, value=_pending or "")
    
    if _pending or st.button("Определить диагноз", key="btn_classify"):
        if user_input.strip():
            from safety import assess as _pre_assess
            _fl_pre = _pre_assess(user_input)
            if _fl_pre:
                st.error("🚨 В ваших жалобах есть признаки возможного острого состояния. Вызовите скорую: [103](tel:103) или [112](tel:112). Не добирайтесь до больницы сами.")
                for _f in _fl_pre:
                    st.error("🚨 " + str(_f.get("message", _f.get("title", "красный флаг"))))
                st.session_state["last_case"] = {
                    "text": user_input,
                    "top": "классификация не проводилась — экстренный случай",
                    "urgency": "СРОЧНО: " + "; ".join(
                        str(_f.get("message", _f.get("title", "красный флаг"))) for _f in _fl_pre),
                }
            else:
                with st.spinner("Анализ..."):
                    try:
                        # Кодируем запрос
                        user_emb = _encoder().encode(["query: " + user_input])[0]
                        sims = get_scores_for_names(user_input, CLASS_NAMES)
                    
                        # --- переранжировка по ответам уточняющих вопросов ---
                        _ans = st.session_state.pop("adaptive_answers", None)
                        if _ans:
                            try:
                                import adaptive as _adaptive
                                _by = {str(CLASS_NAMES[j]): float(sims[j]) for j in range(len(CLASS_NAMES))}
                                _adj = _adaptive.rerank(_by, _ans)
                                sims = np.asarray([_adj.get(str(n), 0.0) for n in CLASS_NAMES], dtype=np.float32)
                            except Exception as _e:
                                st.warning(f"переранжировка пропущена: {_e}")
                        best_idx = _tiebreak_pick(sims, user_input)
                        best_score = sims[best_idx]
                        if is_gibberish_query(user_input):
                            best_score = 0.0
                        found_class_id = CLASS_NAMES[best_idx]

                        top5 = [CLASS_NAMES[i] for i in np.argsort(sims)[::-1][:5]]
                        _override, _redflag_missing = _redflag_check(user_input, top5)
                        if not _override:
                            _override = _bp_override(user_input, top5)
                            if not _override:
                                _override = _allergy_override(user_input, top5)
                                if not _override:
                                    _override = _tonsil_override(user_input, top5)
                                    if not _override:
                                        _override = _symptom_override(user_input, top5)
                        _rule_override = bool(_override)
                        if _override and _override != found_class_id:
                            best_idx = CLASS_NAMES.index(_override)
                            best_score = sims[best_idx]
                            found_class_id = _override
                        if _redflag_missing:
                            st.error("⚠️ Похожие симптомы встречаются при опасных состояниях "
                                     f"(например, {_redflag_missing}). Если они выражены или нарастают — "
                                     "немедленно обратитесь к врачу или вызовите скорую помощь.")
                    
                        st.session_state["adaptive_ctx"] = (user_input, top5)
                        st.session_state["adaptive_tours"] = 0

                        # Логируем неизвестный запрос
                        log_unknown_query(user_input)
                    
                        # --- ВЫВОД РЕЗУЛЬТАТОВ: danger -> confident -> направления ---
                        p = pl.score_parts(user_input, np.asarray(sims))
                        if p["danger"]:
                            st.error("🚨 В ваших жалобах есть признаки возможного острого состояния. "
                                     "Вызовите скорую: [103](tel:103) или [112](tel:112). "
                                     "Не добирайтесь до больницы сами.")
                            st.session_state["last_case"] = {
                                'text': user_input,
                                'top': ', '.join(top5[:3]),
                                'urgency': 'СРОЧНО: признаки острого состояния — скорая',
                            }
                        if p["confident"] or (_override and best_score >= 0.30):

                            # --- конкретный диагноз важнее симптомного класса ---
                            _SYMPTOMATIC_CLASSES = {"Боли в животе", "Боли в спине", "Боли в горле",
                                "Боли в грудной клетке", "Головная боль", "Болезни сердца",
                                "Рвота", "Лихорадка", "Головокружение", "Запор",
                                "Кожная сыпь у детей", "Повышение температуры тела у детей"}
                            _SYMPTOMATIC_CLASSES_L = {x.lower() for x in _SYMPTOMATIC_CLASSES}
                            _EXOTIC_L = {"птичий грипп", "лихорадка эбола", "желтая лихорадка",
                                "жёлтая лихорадка", "лихорадка денге", "сенная лихорадка",
                                "геморрагическая лихорадка с почечным синдромом", "глпс"}
                            _SYMPTOM_PREFS_RAW = {
                                "рвота": ["пищевое отравление", "острый аппендицит", "холера",
                                    "сотрясение головного мозга", "перитонит", "кишечная непроходимость"],
                                "боли в животе": ["острый аппендицит", "перитонит", "панкреатит",
                                    "желчнокаменная болезнь", "пищевое отравление"],
                                "боли в спине": ["остеохондроз поясничный", "грыжа поясничного",
                                    "миозит шеи", "пиелонефрит"],
                                "боли в горле": ["хронический тонзиллит", "фарингит", "ларингит"],
                                "боли в грудной клетке": ["инфаркт миокарда", "стенокардия",
                                    "межрёберная невралгия", "остеохондроз грудной"],
                                "головная боль": ["мигрень", "головная боль напряжения",
                                    "синусит", "менингит", "гипертонический криз"],
                                "головокружение": ["гипотония", "гипертонический криз",
                                    "железодефицитная анемия"],
                                "запор": ["дисбактериоз", "синдром раздраженного кишечника"],
                                "диарея": ["пищевое отравление", "кишечная инфекция у детей",
                                    "синдром раздраженного кишечника", "холера"],
                                "лихорадка": ["грипп", "орви", "пневмония", "острый аппендицит"],
                                "повышение температуры тела у детей": ["орви", "кишечная инфекция у детей"],
                                "кожная сыпь у детей": ["ветрянка", "детская розеола"],
                            }
                            _SYMPTOM_PREFS = {}
                            _ALL_LOWER = [n.lower() for n in CLASS_NAMES]
                            for _sk, _subs in _SYMPTOM_PREFS_RAW.items():
                                _hits = []
                                for _sub in _subs:
                                    for _i, _nl in enumerate(_ALL_LOWER):
                                        if _sub in _nl:
                                            _hits.append(CLASS_NAMES[_i])
                                            break
                                if _hits:
                                    _SYMPTOM_PREFS[_sk] = _hits
                            try:
                                _sims_np = np.asarray(sims)
                                _order = np.argsort(_sims_np)[::-1]
                                if found_class_id.lower() in _SYMPTOMATIC_CLASSES_L:
                                    _pref = None
                                    for _sk, _cands in _SYMPTOM_PREFS.items():
                                        if _sk in found_class_id.lower():
                                            _pref = _cands
                                            break
                                    _thr = float(best_score) - 0.10
                                    _best = None
                                    for _k in _order:
                                        if float(_sims_np[_k]) < _thr:
                                            break
                                        _nl = CLASS_NAMES[_k].lower()
                                        if _nl in _SYMPTOMATIC_CLASSES_L or _nl in _EXOTIC_L:
                                            continue
                                        if _pref is None:
                                            _best = _k
                                            break
                                        if any(_s.lower() == _nl for _s in _pref):
                                            _best = _k
                                            break
                                    if _best is not None:
                                        found_class_id = CLASS_NAMES[_best]
                                        best_score = float(_sims_np[_best])
                            except Exception:
                                pass
                            data = kb[found_class_id]

                            is_urgent = data.get('urgent', False)
                            diagnosis_text = data.get('desc', 'Описание диагноза не найдено в базе знаний.')
                        
                            st.subheader(f"Возможное направление: {found_class_id}")
                            try:
                                _sims_np2 = np.asarray(sims)
                                _order2 = np.argsort(_sims_np2)[::-1]
                                _top = [(CLASS_NAMES[k], float(_sims_np2[k])) for k in _order2[:3]]
                                try:
                                    _sims_np2 = np.asarray(sims)
                                    _order2 = np.argsort(_sims_np2)[::-1]
                                    _seen = {found_class_id.lower()}
                                    _ovr_raw1 = CLASS_NAMES[_order2[0]] if len(_order2) else None
                                    _ovr_flag = _ovr_raw1 is not None and _ovr_raw1.lower() != found_class_id.lower()
                                    _ovr_sc = float(_sims_np2[CLASS_NAMES.index(found_class_id)]) if found_class_id in CLASS_NAMES else float(best_score)
                                    _top = [(found_class_id, _ovr_sc)]
                                    if _ovr_flag:
                                        st.caption("Первая позиция определена правилом (красный флаг/оверрайд), а не сырым сходством")
                                    for _k in _order2:
                                        _nl = CLASS_NAMES[_k].lower()
                                        if _nl in _EXOTIC_L:
                                            continue
                                        if _nl in _seen:
                                            continue
                                        _seen.add(_nl)
                                        _top.append((CLASS_NAMES[_k], float(_sims_np2[_k])))
                                        if len(_top) >= 5:
                                            break
                                    st.caption("Вероятности диагнозов: " + "; ".join(f"{n} — {s:.2f}" for n, s in _top[:3]))
                                except Exception:
                                    pass
                                _URGENT_CLASSES_L = {c.lower() for c in ['инсульт', 'инфаркт миокарда', 'тромбоэмболия лёгочной артерии'] + [t for _, _, t in _REDFLAG_RULES]}
                                if found_class_id.lower() in _URGENT_CLASSES_L:
                                    st.error("🚨 Этот диагноз требует неотложной помощи. Вызовите скорую: 103 или 112.")
                            except Exception:
                                pass
                            _full = diagnosis_text if isinstance(diagnosis_text, str) else str(diagnosis_text)
                            _short = _full.strip()[:280].rsplit(' ', 1)[0] if len(_full.strip()) > 280 else _full.strip()
                            st.write(_short + ('…' if len(_full.strip()) > 280 else ''))
                            if len(_full.strip()) > 280:
                                with st.expander("Показать полностью"):
                                    st.write(_full)
                            _lctx = st.session_state.get("lab_context")
                            if _lctx:
                                _pats = _lctx.get("patterns", [])
                                _vals = _lctx.get("values", {})
                                if _pats:
                                    st.info("🧪 В разобранных анализах найдено: " + ", ".join(_pats) +
                                            ". Это дополняет картину по жалобам — при оценке диагноза учитывайте оба источника.")
                                elif _vals:
                                    st.info("🧪 Ранее разобран бланк анализов (явных паттернов не найдено). Показатели: " +
                                            ", ".join(sorted(_vals))[:300] + ".")

                            # --- Вывод рекомендаций (фолбэк на шаги подтверждения из KB) ---
                            recommendations = data.get('recommendations') or data.get('confirm') or []
                            if recommendations:
                                st.markdown("**🩺 Рекомендации:**")
                                if isinstance(recommendations, list):
                                    for rec in recommendations:
                                        st.write(f"• {rec}")
                                else:
                                    st.write(recommendations)

                            # --- Вывод красных флагов ---
                            red_flags = data.get('red_flags')
                            if red_flags:
                                st.markdown("**🚩 Красные флаги (тревожные симптомы):**")
                                if isinstance(red_flags, list):
                                    for flag in red_flags:
                                        st.write(f"• {flag}")
                                else:
                                    st.write(red_flags)

                            # --- Возможные альтернативные диагнозы (топ-3 по сходству) ---
                            try:
                                sims_np = np.asarray(sims)
                                order = np.argsort(sims_np)[::-1]
                                top1 = max(float(sims_np[k]) for k in order)
                                alts = []
                                if top1 < 0.85:
                                    alts = [(CLASS_NAMES[k], float(sims_np[k])) for k in order
                                             if CLASS_NAMES[k] != found_class_id and float(sims_np[k]) >= 0.65][:3]
                                if alts:
                                    st.markdown("**🔍 Альтернативные направления (не диагноз):**")
                                    for alt_name, alt_score in alts:
                                        st.write(f"• {alt_name} — сходство {alt_score:.2f}")
                            except Exception:
                                pass

                            # --- Уровень срочности (триаж из KB) ---
                            urgency = data.get('urgency')
                            if is_urgent or urgency in ('emergency', 'call_ambulance'):
                                st.warning("⚠️ Данное состояние может требовать срочной медицинской помощи. Обратитесь к врачу немедленно или вызовите скорую.")
                            elif urgency == 'doctor_visit' and not _redflag_missing:
                                st.info("ℹ️ Рекомендуется плановая консультация врача для подтверждения диагноза.")

                            # --- Почему такой вывод (объяснимость, волна 10) ---
                            with st.expander("🧭 Почему такой вывод"):
                                st.markdown(f"- Запрос распознан как **{found_class_id}**, сходство **{best_score:.2f}**; порог: score ≥ {pl.MIN_SCORE}, отрыв от второго ≥ {pl.MIN_MARGIN}")
                                _pairs = [(c, float(sims[CLASS_NAMES.index(c)])) for c in top5]
                                st.markdown("- Топ-5 кандидатов: " + "; ".join(f"{c} ({s:.2f})" for c, s in _pairs))
                                if _override:
                                    st.markdown(f"- Сработало правило красных флагов: гипотеза скорректирована на **{_override}**")
                                if _redflag_missing:
                                    st.markdown(f"- Сработал краснофлаг-предупреждение: {_redflag_missing}")
                                if is_gibberish_query(user_input):
                                    st.markdown("- Сработал гейт тарабарщины: уверенность обнулена")
                        
                            # --- Что говорят источники (RAG, волна 10) ---
                            _src_hits = _rag_hits(user_input, found_class_id)
                            if _src_hits:
                                st.markdown("**📚 Что говорят источники:**")
                                for _sn, _sc in _src_hits:
                                    _ru = _rag_kb[_sn]["url"]
                                    _rd = _rag_kb[_sn]["desc"][:180]
                                    st.markdown(f"- [{_sn}]({_ru}) — {_rd}")
                                st.caption("Ссылки ведут на клинические рекомендации и справочники; окончательную оценку делает врач.")
                        
                            try:
                                _dx_top5 = [(t[0], float(t[1])) for t in _top] + \
                                    [(c, float(sims[CLASS_NAMES.index(c)])) for c in top5 if c not in [t[0] for t in _top]]
                                _dx_top5 = _dx_top5[:5]
                            except Exception:
                                _dx_top5 = list(top5)
                            st.session_state["last_dx"] = {"text": user_input, "dx": found_class_id, "score": round(float(best_score), 2), "top5": _dx_top5}
                            from safety import assess as _assess
                            def _fmt5(t):
                                _o = []
                                for _x in list(t)[:3]:
                                    _o.append(f'{_x[0]} ({float(_x[1]):.2f})' if isinstance(_x, (list, tuple)) and len(_x) >= 2 else str(_x))
                                return ', '.join(_o)
                            _fl = _assess(user_input)
                            st.session_state['last_case'] = {
                                'text': user_input,
                                'top': _fmt5(_dx_top5),
                                'urgency': ('СРОЧНО: ' + '; '.join(f.get('message', f.get('title', 'красный флаг')) for f in _fl)) if _fl else 'без красных флагов',
                            }
                        
                            st.markdown("---")
                            st.caption(f"Уверенность модели: {best_score:.2f}")

                            # --- Обратная связь пользователя ---
                            _fb_key = f"fb1_{abs(hash(found_class_id)) % 100000}"
                            _fc1, _fc2 = st.columns(2)
                            if _fc1.button("👍 Диагноз полезен", key=_fb_key + "_up"):
                                _fb_record("жалобы", found_class_id, "👍")
                                st.toast("Спасибо! Отзыв записан в аналитику.")
                            if _fc2.button("👎 Диагноз не подошёл", key=_fb_key + "_down"):
                                _fb_record("жалобы", found_class_id, "👎")
                                st.toast("Записал — посмотрим в аналитику.")
                        else:
                            _sims_np = np.asarray(sims)
                            _order = np.argsort(_sims_np)[::-1]
                            _cands = [(CLASS_NAMES[k], float(_sims_np[k])) for k in _order[:3]]
                            _lead, _lead_sc = (_cands[0] if _cands else ('', 0.0))
                            if is_gibberish_query(user_input):
                                _lead_sc = 0.0
                                _cands = [(_lead, 0.0)] + _cands[1:]
                            _gap = (_lead_sc - _cands[1][1]) if len(_cands) > 1 else 1.0
                            if _lead_sc < 0.45:
                                st.info("Ни один из знакомых мне диагнозов не набирает достаточного сходства. Это не значит, что жалобы незначительны — просто картина не похожа на то, что я знаю.")
                                st.write("Попробуйте описать симптомы другими словами или ответьте на уточняющие вопросы ниже.")
                            elif _gap >= 0.08:
                                st.info(f"Больше всего похоже на **{_lead}** (сходство {_lead_sc:.2f}), но до уверенного вердикта чуть-чуть не хватило. Ответьте на уточняющие вопросы ниже — они заметно улучшат точность.")
                            else:
                                st.info("Точно определить не удалось — направления очень похожи. Ответьте на уточняющие вопросы ниже, это заметно повысит точность.")
                            if _cands and _cands[0][1] > 0.40:
                                st.markdown("**🧭 Возможные направления (не диагноз):**")
                                for _cn, _cs in _cands:
                                    st.write(f"• {_cn} — сходство {_cs:.2f}")
                            st.warning("⚠️ Если состояние тяжёлое или быстро ухудшается — не ждите точной классификации: обратитесь к врачу или вызовите скорую (103/112).")
                            st.session_state["adaptive_ctx"] = (user_input, [c for c, s in _cands])
                            st.session_state["adaptive_tours"] = 0
                            st.session_state["last_case"] = {
                                'text': user_input,
                                'top': ', '.join(n for n, s in _cands),
                                'urgency': ('СРОЧНО: признаки острого состояния — скорая'
                                            if p["danger"] else
                                            'неопределённо: классификатор не уверился'),
                            }
                            log_unknown_query(user_input)

                    except Exception as e:
                        import traceback as _tb
                        st.error(f"Произошла ошибка во время анализа: {e!s}")
                        st.code(_tb.format_exc())

    # --- Ada-слой: уточняющие вопросы (переживают rerun формы) ---
    _q, _tops = st.session_state.get("adaptive_ctx", (None, None))
    if _q and _q != st.session_state.get("adaptive_done_for"):
        if st.session_state.get("adaptive_tours", 0) >= 2:
            st.info("Уточняющих вопросов больше нет: эти состояния похожи по симптомам, "
                    "отличить их без осмотра нельзя. Ниже — направления, куда стоит обратиться.")
        else:
            st.session_state["adaptive_tours"] = st.session_state.get("adaptive_tours", 0) + 1
            _enriched = render_followups(_q, _tops)
            if _enriched:
                st.session_state["adaptive_done_for"] = _enriched
                st.session_state["adaptive_pending"] = _enriched
                st.rerun()

# --- ОБРАТНАЯ СВЯЗЬ: запись отзывов ---
FEEDBACK_PATH = "feedback.csv"
def _fb_record(source, item, verdict):
    import csv as _csv, datetime as _dt, os as _os
    exists = _os.path.exists(FEEDBACK_PATH)
    with open(FEEDBACK_PATH, "a", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh, delimiter=";")
        if not exists:
            w.writerow(["время", "источник", "объект", "оценка"])
        w.writerow([_dt.datetime.now().strftime("%Y-%m-%d %H:%M"), source, item, verdict])

# --- ЛАБОРАТОРНЫЙ МОДУЛЬ: база, знаковый движок, парсер ---
@st.cache_resource
def _load_lab_e5():
    from sentence_transformers import SentenceTransformer
    return _get_encoder()

import json as _lj, re as _lre, numpy as _lnp
try:
    _lab_kb = _lj.load(open("lab_knowledge.json", encoding="utf-8"))
    _lab_emb = _lnp.load("lab_embeddings.npz", allow_pickle=True)
    _PARAMS, _PATTERNS = _lab_kb["parameters"], _lab_kb["patterns"]
    _LAB_X = _lab_emb["embeddings"].astype(_lnp.float32)
    _LAB_NAMES = [str(x) for x in _lab_emb["names"]]
    _LAB_XN = _LAB_X / _lnp.linalg.norm(_LAB_X, axis=1, keepdims=True)
    _LAB_READY = True
except Exception as _le:
    _LAB_READY, _LAB_ERR = False, str(_le)

def _norm_range(p, sex):
    n = p.get("norms", {}).get(sex)
    return (n[0], n[1]) if n else (p["low"], p["high"])

def _egfr(creat_mmol, sex, age):
    scr = creat_mmol / 88.4
    k, alpha, mult = (0.7, -0.241, 1.012) if sex == "ж" else (0.9, -0.302, 1.0)
    return 142 * (min(scr / k, 1.0) ** alpha) * (max(scr / k, 1.0) ** (-1.200)) * (0.9938 ** age) * mult

def _lab_facts(values, sex="ж", age=None):
    if values.get("креатинин") and age:
        values["СКФ"] = round(_egfr(values["креатинин"], sex, age))
    f = {}
    for name, p in _PARAMS.items():
        if values.get(name) is None: continue
        v = values[name]
        lo, hi = _norm_range(p, sex)
        f[name] = "low" if v < lo else ("high" if v > hi else "normal")
    return f

def _lab_match_signs(f, values):
    hits = []
    for name, pat in _PATTERNS.items():
        signs = pat.get("signs")
        if not signs: continue
        ok = True
        for param, want in signs:
            if param in ("глюкоза", "гликированный гемоглобин"):
                v = values.get(param)
                if v is None: ok = False
                elif want == "high_moderate":
                    lo, hi = ((5.6, 6.9) if param == "глюкоза" else (5.7, 6.4))
                    if not (lo <= v <= hi): ok = False
                elif want == "high_severe":
                    if not (v >= (7.0 if param == "глюкоза" else 6.5)): ok = False
                elif want == "low":
                    if not (v < 3.3): ok = False
            elif param not in values: ok = False
            elif param == "ферритин" and want == "normal_or_high":
                if f.get(param) not in ("normal", "high"): ok = False
            elif f.get(param) != want: ok = False
            if not ok: break
        if ok: hits.append(name)
    return hits

_FOLLOW_EXCLUDE = {
    "гемоглобин": ["гликированный", "a1c"],
    "билирубин": ["прямой", "непрямой", "связанный", "несвязанный"],
    "холестерин": ["лпнп", "лпвп"],
    "белок": ["реактивный"],
}

_URINE_KEYWORDS = ["общий анализ мочи", "анализ мочи", "оам", "моча:"]
_PCT_CELLS = ("нейтрофилы", "лимфоциты", "эозинофилы", "гранулоциты")

def _parse_region(t, names):
    found = {}
    _pct = {}
    for name in names:
        p = _PARAMS[name]
        for alias in p["aliases"]:
            a = alias.lower().replace("ё", "е")
            for m in _lre.finditer(_lre.escape(a) + r"[^\d\-]{0,25}(\d+(?:\.\d+)?)", t):
                ns_, ne_ = m.start(1), m.end(1)
                if ns_ > 0 and t[ns_ - 1] == "(":
                    continue
                gap = t[m.start() + len(a): ns_]
                prev_words = t[:m.start()].split()
                prev = prev_words[-1].strip(",;:()") if prev_words else ""
                if any(w in gap or w in prev for w in _FOLLOW_EXCLUDE.get(a, [])):
                    continue
                try: v = float(m.group(1))
                except ValueError: continue
                if p["low"] > 0:
                    if not (0.01 * p["low"] < v < 100 * (p.get("high") or 1)):
                        continue
                else:
                    if not (0 <= v <= 100 * (p.get("high") or 1)):
                        continue
                if name in _PCT_CELLS and (t[ne_:ne_ + 3].lstrip().startswith("%") or "%" in gap or v > 15):
                    _pct[name] = v
                    break
                found[name] = v
                break
            if name in found or name in _pct:
                break
    for cell, pc in _pct.items():
        if found.get("лейкоциты"):
            found[cell] = round(pc / 100.0 * found["лейкоциты"], 1)
    return found

def _parse_lab_text(text):
    t = text.lower().replace("ё", "е").replace(",", ".")
    urine_names = [n for n, p in _PARAMS.items() if p.get("urine")]
    blood_names = [n for n, p in _PARAMS.items() if not p.get("urine")]
    idx = None
    for kw in _URINE_KEYWORDS:
        j = t.find(kw)
        if j >= 0:
            idx = j
            break
    if idx is None:
        return _parse_region(t, blood_names)
    res = _parse_region(t[:idx], blood_names)
    u = _parse_region(t[idx:], urine_names)
    if "нитриты" not in u:
        k = t[idx:].find("нитрит")
        if k >= 0:
            tail = t[idx + k: idx + k + 60]
            if any(w in tail for w in ("положител", "positive", "пол.")):
                u["нитриты"] = 1.0
    res.update(u)
    return res

with tab2:
    st.header("🧪 Анализы")
    st.markdown("### Вставьте текст анализа или загрузите файл — расшифровка, паттерны и красные флаги")

    if not _LAB_READY:
        st.error(f"Лабораторная база недоступна: {_LAB_ERR}")
    else:
        sex = st.radio("Пол для нормативов", ["ж", "м"], horizontal=True,
                       format_func=lambda s: "женский" if s == "ж" else "мужской")
        age = st.number_input("Возраст (нужен для расчёта СКФ)", min_value=14, max_value=120, value=40)
        user_text = st.text_area("Текст анализа (скопируйте из бланка):", height=140)
        uploaded_file = st.file_uploader("Или загрузите файл (PDF, JPG, PNG, TXT)",
                                         type=["pdf", "jpg", "jpeg", "png", "txt"])
        file_text = ""
        if uploaded_file is not None:
            st.success(f"Файл {uploaded_file.name} успешно загружен.")
            file_bytes = uploaded_file.getvalue()
            try:
                if uploaded_file.type == "application/pdf":
                    try:
                        from pypdf import PdfReader
                    except ImportError:
                        from PyPDF2 import PdfReader
                    import io as _io
                    file_text = "".join((page.extract_text() or "") for page in PdfReader(_io.BytesIO(file_bytes)).pages)
                    if len(file_text.strip()) < 20:  # скан без текстового слоя — пробуем OCR
                        try:
                            import pymupdf, pytesseract
                            from PIL import Image as _Image
                            _doc = pymupdf.open(stream=file_bytes, filetype="pdf")
                            _ocr_pages = []
                            for _pg in _doc:
                                _pix = _pg.get_pixmap(dpi=300)
                                _img = _Image.open(_io.BytesIO(_pix.tobytes("png")))
                                _ocr_pages.append(pytesseract.image_to_string(_img, lang="rus"))
                            _doc.close()
                            _ocr = "\n".join(_ocr_pages).strip()
                            if _ocr:
                                file_text = _ocr
                                st.info("В PDF нет текстового слоя — текст распознан через OCR (tesseract, rus). Проверьте распознанные значения ниже.")
                        except Exception as _e_ocr:
                            st.warning(f"OCR для PDF не удался: {_e_ocr!s}. Вставьте текст анализа вручную.")
                elif uploaded_file.type.startswith("image/"):
                    try:
                        import pytesseract
                        from PIL import Image
                        import io as _io
                        file_text = pytesseract.image_to_string(Image.open(_io.BytesIO(file_bytes)))
                    except ImportError:
                        st.warning("Для изображений нужен OCR: pip install pytesseract pillow. Или вставьте текст вручную.")
                else:
                    file_text = file_bytes.decode("utf-8", errors="ignore")
                if file_text:
                    st.text_area("Распознанный текст файла:", value=file_text, height=150)
            except Exception as e:
                st.error(f"Не удалось обработать файл: {e!s}")

        else:
            # файл удалён из загрузчика — чистим разобранный контекст анализов
            if st.session_state.get('lab_context'):
                st.session_state.pop('lab_context', None)
                st.info('🧪 Разобранный анализ сброшен — загрузите новый файл или вставьте текст.')
            st.session_state.pop("so_messages", None)  # и историю чата тоже
        if st.button("🔍 Интерпретировать"):
            full = ((user_text or "") + "\n" + (file_text or "")).strip()
            if not full:
                st.warning("Вставьте текст или загрузите файл.")
            else:
                with st.spinner("Разбор показателей..."):
                    values = _parse_lab_text(full)
                if not values:
                    st.info("Показателей не распознано. Формат: «гемоглобин 90», «ТТГ 8.5», «сахар крови 6.1».")
                else:
                    st.markdown("### 📋 Расшифровка показателей")
                    f = _lab_facts(values, sex, age)
                    vd = {"low": "ниже нормы", "high": "выше нормы", "normal": "в норме"}
                    for name, v in values.items():
                        p = _PARAMS[name]
                        mark = {"low": "🔻", "high": "🔺", "normal": "✅"}[f[name]]
                        lo, hi = _norm_range(p, sex)
                        st.markdown(f"- {mark} **{name}: {v} {p['unit']}** — {vd[f[name]]} (норма {lo}–{hi})")

                    crit = []
                    for name, v in values.items():
                        p = _PARAMS[name]
                        cl, ch = p.get("crit_low"), p.get("crit_high")
                        if cl is not None and v < cl:
                            crit.append(f"**{name} = {v}** — критически низкий (порог {cl})")
                        if ch is not None and v > ch:
                            crit.append(f"**{name} = {v}** — критически высокий (порог {ch})")
                    if crit:
                        st.error("🚨 **Критические значения — нужен врач сейчас:** " + "; ".join(crit))

                    hits = _lab_match_signs(f, values)
                    if not hits:
                        q = _load_lab_e5().encode([f"query: {full[:400]}"], normalize_embeddings=True)[0].astype(_lnp.float32)
                        sims = _LAB_XN @ q
                        best = int(_lnp.argmax(sims))
                        if sims[best] >= 0.85:
                            hits = [_LAB_NAMES[best]]

                    st.session_state["lab_context"] = {
                        "patterns": list(hits),
                        "values": dict(values),

                    }
                    st.session_state.pop("so_messages", None)  # новый анализ — чат с чистого листа

                    if hits:
                        st.markdown("### 🔎 Возможные паттерны")
                        for h in hits:
                            pat = _PATTERNS[h]
                            st.subheader(h)
                            st.write(pat["desc"])
                            st.warning(pat["danger"])
                            st.markdown("**🩺 Рекомендации:**")
                            for r in pat["recommendations"]:
                                st.markdown(f"- {r}")
                    else:
                        st.info("Явных паттернов не найдено — серьёзных сочетаний отклонений в распознанных показателях нет.")
                    # --- Обратная связь пользователя ---
                    _fb_item = ", ".join(hits) if hits else "без паттернов"
                    _fb_key2 = f"fb2_{abs(hash(_fb_item)) % 100000}"
                    _fc3, _fc4 = st.columns(2)
                    if _fc3.button("👍 Расшифровка полезна", key=_fb_key2 + "_up"):
                        _fb_record("анализы", _fb_item, "👍")
                        st.toast("Спасибо! Отзыв записан в аналитику.")
                    if _fc4.button("👎 Расшифровка не помогла", key=_fb_key2 + "_down"):
                        _fb_record("анализы", _fb_item, "👎")
                        st.toast("Записал — посмотрим в аналитику.")
                    # --- Экспорт отчёта для врача ---
                    try:
                        _marks = {"normal": "✅ в норме", "low": "▼ ниже нормы", "high": "▲ выше нормы"}
                        _rows = ""
                        for _n in values:
                            _p = _PARAMS.get(_n, {})
                            _st_ = f.get(_n)
                            _rows += ("<tr><td>" + _n + "</td><td>" + str(values[_n]) + " " + _p.get("unit", "") + "</td><td>" + _marks.get(_st_, "—") + "</td></tr>")
                        _pats = "".join("<li>" + h + "</li>" for h in hits) if hits else "<li>не выявлено</li>"
                        _sex_h = "женский" if sex == "ж" else "мужской"
                        _age_h = (" | Возраст: " + str(int(age))) if age else ""
                        _rep = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Отчёт по анализам</title>"
                                "<style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse;width:100%}"
                                "td,th{border:1px solid #ccc;padding:6px;text-align:left}h1{font-size:20px}"
                                ".disclaimer{color:#666;font-size:12px;margin-top:16px}</style></head><body>"
                                "<h1>Расшифровка лабораторных показателей</h1>"
                                "<p>Дата: " + __import__("datetime").datetime.now().strftime("%d.%m.%Y %H:%M") +
                                " | Пол: " + _sex_h + _age_h + "</p>"
                                "<table><tr><th>Показатель</th><th>Значение</th><th>Оценка</th></tr>" + _rows + "</table>"
                                "<h3>Выявленные паттерны</h3><ul>" + _pats + "</ul>"
                                "<p class='disclaimer'>Автоматическая расшифровка, не является диагнозом. "
                                "Окончательную интерпретацию выполняет врач с учётом клинической картины.</p>"
                                "</body></html>")
                        st.download_button("📄 Скачать отчёт для врача", data=_rep.encode("utf-8"),
                                           file_name="otchet_analizy.html", mime="text/html",
                                           key="dl_report_lab")
                    except Exception:
                        st.caption("Отчёт для врача сейчас недоступен")

                    st.caption("Расшифровка носит информационный характер и не заменяет консультацию врача: анализы интерпретируются вместе с жалобами и осмотром.")
# ==== Слой расшифровки снимков и ЭКГ (волна 9) ====
try:
    _xray_kb = _lj.load(open("xray_knowledge.json", encoding="utf-8"))
    _ecg_kb = _lj.load(open("ecg_knowledge.json", encoding="utf-8"))
    _xr_e = _lnp.load("xray_embeddings.npz", allow_pickle=True)
    _ecg_e = _lnp.load("ecg_embeddings.npz", allow_pickle=True)
    _xr_X = _xr_e["embeddings"].astype(_lnp.float32)
    _xr_X /= (_lnp.linalg.norm(_xr_X, axis=1, keepdims=True) + 1e-9)
    _xr_names = [str(x) for x in _xr_e["names"]]
    _ecg_X = _ecg_e["embeddings"].astype(_lnp.float32)
    _ecg_X /= (_lnp.linalg.norm(_ecg_X, axis=1, keepdims=True) + 1e-9)
    _ecg_names = [str(x) for x in _ecg_e["names"]]
    _scan_ready = True
except Exception:
    _scan_ready = False

_SCAN_ICON = {"critical": "🚨", "urgent": "⚠️", "watch": "ℹ️", "normal": "✅"}
_SCAN_ORDER = {"critical": 0, "urgent": 1, "watch": 2, "normal": 3}

def _scan_match(t, kb, X, names):
    t2 = t.lower().replace("ё", "е")
    det = []
    for term, entry in kb.items():
        if any(n in t2 for n in entry.get("negative", [])):
            continue
        for a in entry.get("aliases", []):
            if a.lower() in t2:
                det.append(term)
                break
    sem = []
    if not det and X is not None:
        try:
            q = _load_lab_e5().encode(["query: " + t[:400]], normalize_embeddings=True)[0].astype(_lnp.float32)
            sims = X @ q
            order = _lnp.argsort(sims)[::-1][:3]
            sem = [names[k] for k in order if float(sims[k]) >= 0.80]
        except Exception:
            sem = []
    det.sort(key=lambda x: _SCAN_ORDER.get(kb[x].get("urgency"), 4))
    return det, sem

def _scan_hr(t):
    m = _lre.search(r"ч\s*с\s*с[^\d]{0,10}(\d{2,3})", t.lower())
    if not m:
        m = _lre.search(r"пульс[^\d]{0,10}(\d{2,3})", t.lower())
    return int(m.group(1)) if m else None

with tab3:
    st.markdown("### 🦴 Расшифровка заключения рентгена")
    with st.expander("🩻 Предварительные признаки по снимку (экспериментально)"):
        xray_file = st.file_uploader("Загрузите файл снимка рентгена (JPG, PNG)",
                                     type=["jpg", "jpeg", "png"], key="xray_img")
        if xray_file is not None:
            from xray_analysis import analyze_xray
            analyze_xray(xray_file)
    with st.expander("🔬 DICOM (МРТ/МСКТ): просмотр срезов"):
        dicom_file = st.file_uploader("Загрузите файл DICOM (файл исследования)",
                                      type=["dcm"], key="dicom_file")
        if dicom_file is not None:
            from dicom_viewer import show_dicom
            show_dicom(dicom_file)
    st.caption("Вставьте текст заключения рентгенолога — поясню каждое понятие простыми словами. Сам снимок модель не читает: интерпретирует только врач.")
    xtxt = st.text_area("Заключение рентгена", height=140, key="xray_in")
    if st.button("Расшифровать", key="xray_btn"):
        if not xtxt.strip():
            st.info("Вставьте текст заключения.")
        elif not _scan_ready:
            st.error("Файлы базы снимков не найдены: xray_knowledge.json / xray_embeddings.npz")
        else:
            det, sem = _scan_match(xtxt, _xray_kb, _xr_X, _xr_names)
            crit = [d for d in det if _xray_kb[d].get("urgency") == "critical"]
            urg = [d for d in det if _xray_kb[d].get("urgency") == "urgent"]
            if crit:
                st.error("🚨 **Требуется медицинская помощь сейчас:** " + "; ".join(crit))
            if urg:
                st.warning("⚠️ **Обратитесь к врачу в ближайшие дни, не откладывая:** " + "; ".join(urg))
            for term in det:
                if term in crit or term in urg:
                    continue
                u = _xray_kb[term].get("urgency")
                st.markdown(f"{_SCAN_ICON.get(u, 'ℹ️')} **{term}** — {_xray_kb[term]['desc']}")
            if sem:
                st.caption("Возможно, речь о: " + ", ".join(sem))
            if not det and not sem:
                st.info("Знакомых формулировок не нашёл. Пришлите заключение как есть — постараюсь распознать термины.")

with tab4:
    st.markdown("### 📈 Расшифровка ЭКГ")
    st.caption("Вставьте заключение ЭКГ — поясню термины простыми словами. ЭКГ фиксирует один момент записи; оценивает её лечащий врач.")
    etxt = st.text_area("Заключение ЭКГ", height=140, key="ecg_in")
    if st.button("Расшифровать", key="ecg_btn"):
        if not etxt.strip():
            st.info("Вставьте текст заключения.")
        elif not _scan_ready:
            st.error("Файлы базы не найдены: ecg_knowledge.json / ecg_embeddings.npz")
        else:
            hr = _scan_hr(etxt)
            if hr is not None:
                if hr < 50:
                    st.warning(f"⚠️ **ЧСС {hr}** — редкий пульс. Часто норма у тренированных; при слабости и головокружениях — к кардиологу.")
                elif hr > 90:
                    st.warning(f"⚠️ **ЧСС {hr}** — учащённый пульс. Причины: нагрузка, температура, анемия, щитовидная железа. Постоянная тахикардия — повод для обследования.")
                else:
                    st.success(f"✅ **ЧСС {hr}** — в обычном диапазоне (50–90).")
            det, sem = _scan_match(etxt, _ecg_kb, _ecg_X, _ecg_names)
            crit = [d for d in det if _ecg_kb[d].get("urgency") == "critical"]
            urg = [d for d in det if _ecg_kb[d].get("urgency") == "urgent"]
            if crit:
                st.error("🚨 **Требуется медицинская помощь сейчас:** " + "; ".join(crit))
            if urg:
                st.warning("⚠️ **Обратитесь к врачу в ближайшие дни:** " + "; ".join(urg))
            for term in det:
                if term in crit or term in urg:
                    continue
                u = _ecg_kb[term].get("urgency")
                st.markdown(f"{_SCAN_ICON.get(u, 'ℹ️')} **{term}** — {_ecg_kb[term]['desc']}")
            if sem:
                st.caption("Возможно, речь о: " + ", ".join(sem))
            if not det and not sem:
                st.info("Знакомых формулировок не нашёл. Пришлите заключение как есть — постараюсь распознать термины.")

with tab5:
    st.header("📊 Аналитика")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Неизвестные запросы")
        try:
            if os.path.exists(LOG_PATH):
                with open(LOG_PATH, "r", encoding="utf-8") as f:
                    logs = f.readlines()
                if logs:
                    st.text_area("Запросы, которые система не смогла распознать:",
                                 value="".join(logs), height=300)
                    _dl_all = list(dict.fromkeys([l.rstrip() for l in logs] + st.session_state.get("unknown_log", [])))
                    if _dl_all:
                        st.download_button("⬇️ Скачать лог запросов (файл + текущая сессия)", data=chr(10).join(_dl_all) + chr(10), file_name="unknown_queries_backup.txt", mime="text/plain")
                    if st.button("Очистить журнал"):
                        open(LOG_PATH, "w", encoding="utf-8").close()
                        st.rerun()
                else:
                    st.success("Журнал неизвестных запросов пуст.")
                    # --- Отчёт для врача (волна 10) ---
                    with st.expander("📄 Отчёт для врача"):
                        _parts = []
                        _dx = st.session_state.get("last_dx")
                        if _dx:
                            _parts.append("## Жалобы")
                            _parts.append("Текст: " + str(_dx.get("text", "")))
                            _parts.append("Гипотеза: " + str(_dx.get("dx", "")) + " (сходство " + str(_dx.get("score", "")) + ")")
                            _parts.append("Топ-5 кандидатов: " + ", ".join(map(str, _dx.get("top5", []))))
                        _lc = st.session_state.get("lab_context")
                        if _lc:
                            _parts.append("## Анализы")
                            _lv = _lc.get("values", {})
                            if _lv:
                                _parts.append("Показатели: " + "; ".join(str(k) + " = " + str(v) for k, v in _lv.items()))
                            if _lc.get("patterns"):
                                _parts.append("Паттерны: " + ", ".join(map(str, _lc.get("patterns", []))))
                        _xt = st.session_state.get("xray_in") or ""
                        if _xt.strip():
                            _parts.append("## Заключение рентгена")
                            _parts.append(_xt)
                        _et = st.session_state.get("ecg_in") or ""
                        if _et.strip():
                            _parts.append("## Заключение ЭКГ")
                            _parts.append(_et)
                        if _parts:
                            _rep = "# Отчёт для врача (MedBot Duo)" + chr(10) + chr(10) + chr(10).join(_parts) + chr(10)
                            st.download_button("⬇️ Скачать отчёт (Markdown)", data=_rep, file_name="otchet_dlya_vracha.md", mime="text/markdown", key="doc_report_btn")
                        else:
                            st.caption("Отчёт появится после разбора жалоб или анализов в этой сессии.")
                    
                    if st.session_state.get("unknown_log"):
                        st.download_button("⬇️ Скачать лог текущей сессии", data=chr(10).join(st.session_state["unknown_log"]) + chr(10), file_name="unknown_queries_session.txt", mime="text/plain")
            else:
                st.info("Журнал неизвестных запросов еще не создан.")
        except Exception as e:
            st.error(f"Не удалось прочитать журнал: {e!s}")

    with col2:
        st.subheader("Статистика базы знаний")
        try:
            st.metric("Всего диагнозов", len(kb))
            st.metric("С пометкой 'Срочно'",
                      sum(1 for v in kb.values() if v.get("urgent") is True))
            st.metric("С рекомендациями",
                      sum(1 for v in kb.values() if v.get("recommendations")))
            st.metric("С красными флагами",
                      sum(1 for v in kb.values() if v.get("red_flags")))
            st.markdown("---")
            st.markdown("### Поиск по базе знаний")
            search_term = st.text_input("Введите ID диагноза или ключевое слово")
            if search_term:
                results = {k: v for k, v in kb.items()
                           if search_term.lower() in k.lower()
                           or search_term.lower() in str(v).lower()}
                if results:
                    st.json(results)
                else:
                    st.info("Ничего не найдено.")
        except Exception as e:
            st.error(f"Ошибка статистики: {e!s}")

    st.markdown("---")
    st.subheader("Отзывы пользователей")
    try:
        import pandas as _fbpd
        if os.path.exists(FEEDBACK_PATH):
            _fb = _fbpd.read_csv(FEEDBACK_PATH, sep=";")
            _up = int((_fb["оценка"] == "👍").sum())
            _down = int((_fb["оценка"] == "👎").sum())
            _mc1, _mc2, _mc3 = st.columns(3)
            _mc1.metric("👍 Полезно", _up)
            _mc2.metric("👎 Не то", _down)
            _mc3.metric("Всего отзывов", len(_fb))
            if _down:
                st.markdown("**👎 Последние негативные:**")
                st.dataframe(_fb[_fb["оценка"] == "👎"].tail(10), width='stretch')
        else:
            st.info("Отзывы пока не собирались.")
    except Exception as e:
        st.error(f"Ошибка отзывов: {e!s}")



# --- ВТОРОЕ МНЕНИЕ: чат, заземлённый на случай ---
with tab6:
    try:
        from second_opinion import render_second_opinion
        render_second_opinion()
    except Exception as _so_err:
        import traceback
        st.error("Ошибка загрузки второго мнения:")
        st.code(traceback.format_exc())
