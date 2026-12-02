# -*- coding: utf-8 -*-
"""Регрессионный тест MedBot Duo — гонять перед каждым коммитом: python regression_test.py"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))

PASS, FAIL = [], []
def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(('PASS' if cond else 'FAIL'), '-', name)

def fresh():
    # тест №4 проверяет деградацию без ключей — очищаем окружение независимо от ноутбука
    for k in ('YC_API_KEY', 'YC_IAM_TOKEN', 'YC_FOLDER_ID'):
        os.environ.pop(k, None)
    for m in ('app', 'adaptive', 'second_opinion', 'safety', 'chat_log'):
        sys.modules.pop(m, None)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file('app.py', default_timeout=600)
    at.run()
    return at

# 1. Жалобы: лидер с оговоркой
at = fresh()
at.text_area[0].set_value('болит горло сильно и температура. температура выше 38. затруднено глотание и дыхание. увеличены подчелюстные лимфоузлы')
at.button[0].click(); at.run()
info = [x.value for x in at.info]
check('нет исключений (жалобы)', len(at.exception) == 0)
check('честная неопределённость', any('Точно определить не удалось' in x for x in info))
check('нет честного «не знаю»', not any('не набирает' in x for x in info))

# 2. Gibberish: честное «не знаю», без направлений
at = fresh()
at.text_area[0].set_value('кккк ллл вжжжж')
at.button[0].click(); at.run()
info = [x.value for x in at.info]
marks = [m.value for m in at.markdown if m.value]
check('gibberish -> «не знаю»', any('не набирает' in x for x in info))
check('gibberish -> нет направлений', not any('сходство' in x for x in marks))

# 3. Демо-анализ: PDF -> воспалительный каскад, без слова «диагноз»
at = fresh()
data = open('cbc_extended_demo.pdf', 'rb').read()
at.file_uploader[0].set_value([('cbc_extended_demo.pdf', data, 'application/pdf')])
at.run()
btn = [b for b in at.button if 'Интерпретировать' in b.label]
btn[0].click(); at.run()
subs = [s.value for s in at.subheader]
check('паттерн «воспаление подтверждено»', 'воспаление подтверждено (СРБ и фибриноген)' in subs)
check('в анализах нет слова «диагноз»', not any('диагноз' in m.value.lower() for m in at.markdown if m.value))

# 4. Второе мнение: деградация без ключей
at = fresh()
at.text_area[0].set_value('болит горло сильно и температура')
at.button[0].click(); at.run()
chip = [b for b in at.button if b.label == 'Что мне делать сейчас?']
check('чипсы на месте', len(chip) == 1)
if chip:
    chip[0].click(); at.run()
    msgs = [x.value for x in at.markdown if x.value]
    check('без ключей — честный ответ', any('Ключи не настроены' in x for x in msgs))
check('нет исключений (второе мнение)', len(at.exception) == 0)

print()
print('ИТОГ: пройдено', len(PASS), ', провалено', len(FAIL))
sys.exit(1 if FAIL else 0)
