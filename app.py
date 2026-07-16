"""
Video → Sticker (WEBM/VP9, alpha, 512x512)
--------------------------------------------
Локальный веб-инструмент: загружаешь .mp4 (или вставляешь ссылку на YouTube),
получаешь .webm видеостикер (VP9, альфа-канал, 512x512, до 3 сек, до 30 fps,
без звука).

Возможности:
- Ручной выбор старта фрагмента, либо авто-подбор:
  - по движению — скрипт находит самый «живой» 3-секундный отрезок и, если
    рядом есть настоящая склейка (по разнице HSV-гистограмм кадров), точно
    отматывает старт на неё;
  - по лицу — обрезка центрируется на найденном лице.
- Выбор способа вписывания в квадрат 512x512: целиком (прозрачные поля) либо
  обрезка 1:1 — квадратная рамка, которую можно двигать/тянуть прямо на
  превью видео, переставлять кнопками позиции или центрировать по лицу; по
  умолчанию растянута от края до края по короткой стороне кадра.
- Авто-луп — конец ролика плавно (кроссфейдом) склеивается с началом, чтобы
  зацикливание было бесшовным.
- Настоящее удаление фона через AI-сегментацию (rembg).
- Текст на стикере: свой шрифт/размер/цвет/обводка/позиция.
- Быстрые видео-эффекты (Ч/Б, сепия, винтаж, VHS-зерно, глитч, поп-цвета,
  тёплый/холодный, пиксель-арт, виньетка) — в духе CapCut.

Запуск:
    pip install -r requirements.txt
    python app.py
Затем открой http://127.0.0.1:5000 в браузере.

Требуется системный ffmpeg с поддержкой libvpx-vp9 (ffmpeg -codecs | grep vp9).
"""

import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# YouTube в последнее время часто требует подтверждения "я не бот" для
# скачивания через yt-dlp без авторизации. Если рядом с app.py лежит файл
# youtube_cookies.txt (экспортированный из браузера, где ты залогинен в
# Google, форматом Netscape — например, расширением "Get cookies.txt
# LOCALLY"), он будет передан в yt-dlp автоматически. Смотри README.
YOUTUBE_COOKIES_FILE = os.path.join(BASE_DIR, "youtube_cookies.txt")
# Альтернатива без файла — вытянуть куки прямо из установленного браузера.
# Задаётся переменной окружения, например: YTDLP_COOKIES_FROM_BROWSER=chrome
YOUTUBE_COOKIES_FROM_BROWSER = os.environ.get("YTDLP_COOKIES_FROM_BROWSER", "").strip()
FONTS_DIR = os.path.join(BASE_DIR, "static", "fonts")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_UPLOAD_MB = 2000
# Telegram допускает видеостикер ДЛИНОЙ НЕ БОЛЕЕ 3.00 сек. Кодируем чуть
# короче (с запасом), т.к. из-за округления числа кадров при fps=24..30
# итоговая длительность может на десятки миллисекунд превысить ровно 3.0 сек
# — и Telegram отклоняет файл с ошибкой "слишком длинное видео", хотя
# визуально разница незаметна. 2.9 сек — безопасный запас.
MAX_DURATION = 2.9          # секунд — жёсткий лимит стикера (с запасом от 3.0)
STICKER_SIZE = 512          # px
TARGET_SIZE_BYTES = 256 * 1024  # лимит Telegram для видеостикеров

AUTOLOOP_FADE = 0.35        # секунд — длительность кроссфейда конец->начало для авто-лупа
AUTO_ANALYZE_MAX = 90.0     # секунд — сколько исходника анализируем на "движение" (для скорости)
AUTO_ANALYZE_FPS = 8        # fps для дешёвого анализа движения/склеек по кадрам

CV2_INSTALL_HELP_URL = "https://github.com/opencv/opencv-python#installation-and-usage"

# Диагностика OpenCV при старте приложения: пробуем импортировать один раз на
# уровне модуля (выполняется при каждом запуске/перезапуске воркера), чтобы
# сразу видеть в консоли, доступна ли функция центрирования по лицу -- не
# останавливая при этом всё приложение, если пакет не установлен или на
# Windows не хватает системных библиотек (MSVC++ Redistributable).
try:
    import cv2  # noqa: F401
    CV2_AVAILABLE = True
    CV2_IMPORT_ERROR = None
except Exception as _cv2_exc:  # noqa: BLE001
    CV2_AVAILABLE = False
    CV2_IMPORT_ERROR = str(_cv2_exc)

# Модели rembg: "general" годится для предметов/животных/что угодно,
# "human" заточена под людей (быстрее и чище вырезает силуэт в полный рост).
REMBG_MODELS = {
    "general": "isnet-general-use",
    "human": "u2net_human_seg",
}

# Шрифты для текста на стикере (лежат в static/fonts, лицензия OFL/Apache).
# Первый в словаре — шрифт по умолчанию.
#
# Третий элемент кортежа — реальная поддержка кириллицы, проверенная по
# таблице cmap шрифта (fontTools), а не по названию/памяти: True — шрифт
# поддерживает и русский, и английский текст; False — только латиница
# (кириллические буквы такой шрифт отрисовать не может). Фронтенд раскладывает
# шрифты по этому флагу на две группы в выпадающем списке.
DEFAULT_FONT_KEY = "marck"
FONTS = {
    # --- от руки / рукописные (по умолчанию) ---
    "marck":      ("Marck Script — от руки (по умолчанию)", os.path.join(FONTS_DIR, "MarckScript-Regular.ttf"), True),
    "caveat":     ("Caveat (от руки, размашистый)", os.path.join(FONTS_DIR, "Caveat-Variable.ttf"), True),
    "badscript":  ("Bad Script (от руки, каллиграфия)", os.path.join(FONTS_DIR, "BadScript-Regular.ttf"), True),
    "neucha":     ("Neucha (простой рукописный)", os.path.join(FONTS_DIR, "Neucha-Regular.ttf"), True),
    # --- гротески / крупный текст ---
    "montserrat": ("Montserrat Bold (гротеск)", os.path.join(FONTS_DIR, "Montserrat-Variable.ttf"), True),
    "rubik":      ("Rubik (гротеск)", os.path.join(FONTS_DIR, "Rubik-Variable.ttf"), True),
    "oswald":     ("Oswald (сжатый)", os.path.join(FONTS_DIR, "Oswald-Variable.ttf"), True),
    "comfortaa":  ("Comfortaa (округлый)", os.path.join(FONTS_DIR, "Comfortaa-Variable.ttf"), True),
    "unbounded":  ("Unbounded (яркий, мемы)", os.path.join(FONTS_DIR, "Unbounded-Variable.ttf"), True),
    "golos":      ("Golos Text (гротеск, RU-дизайн)", os.path.join(FONTS_DIR, "GolosText-Variable.ttf"), True),
    "istok":      ("Istok Web (нейтральный гротеск)", os.path.join(FONTS_DIR, "IstokWeb-Regular.ttf"), True),
    # --- декоративные / плакатные ---
    "playfair":   ("Playfair Display (элегантный)", os.path.join(FONTS_DIR, "PlayfairDisplay-Variable.ttf"), True),
    "yeseva":     ("Yeseva One (декоративный)", os.path.join(FONTS_DIR, "YesevaOne-Regular.ttf"), True),
    "amatic":     ("Amatic SC (тонкий плакатный)", os.path.join(FONTS_DIR, "AmaticSC-Bold.ttf"), True),
    "ruslan":     ("Ruslan Display (плакатный)", os.path.join(FONTS_DIR, "RuslanDisplay-Regular.ttf"), True),
    "stalinist":  ("Stalinist One (советский плакат)", os.path.join(FONTS_DIR, "StalinistOne-Regular.ttf"), True),
    # --- курсивы ---
    "pacifico":   ("Pacifico (курсив)", os.path.join(FONTS_DIR, "Pacifico-Regular.ttf"), True),
    "lobster":    ("Lobster (жирный курсив)", os.path.join(FONTS_DIR, "Lobster-Regular.ttf"), True),
    # --- латиница только (мемы/импакт) ---
    "anton":      ("Anton (импакт/мемы, только лат.)", os.path.join(FONTS_DIR, "Anton-Regular.ttf"), False),
    "bangers":    ("Bangers (комикс, только лат.)", os.path.join(FONTS_DIR, "Bangers-Regular.ttf"), False),
    "redhat":     ("Red Hat Display (гротеск, только лат.)", os.path.join(FONTS_DIR, "RedHatDisplay-Variable.ttf"), False),
    "bungee":     ("Bungee (уличный, только лат.)", os.path.join(FONTS_DIR, "Bungee-Regular.ttf"), False),
}

# Быстрые видео-эффекты (в духе CapCut) — применяются как последний проход
# поверх готового квадрата 512x512, альфа-канал не затрагивается. Можно
# выбрать НЕСКОЛЬКО эффектов одновременно — каждый ставится в цепочку поверх
# предыдущего и у каждого своя интенсивность (0-100).
#
# Два вида эффектов:
#  1) "Статические" (цвет/стиль) — задаются одной фиксированной ffmpeg-строкой
#     фильтров. Интенсивность для них реализована УНИВЕРСАЛЬНО одним и тем же
#     приёмом: кадр считается с полным эффектом на отдельной ветке (split),
#     а затем подмешивается обратно к оригиналу через blend с
#     all_opacity=интенсивность — при 0 получаем нетронутый кадр, при 100 —
#     эффект на полную. Это избавляет от ручного подбора формулы под каждый
#     фильтр в отдельности.
#  2) "Динамические" (мигание, дрожание, размытие движения, искажение,
#     сияние контура) — время-зависимые ffmpeg-выражения (переменная t),
#     где интенсивность напрямую управляет амплитудой/частотой/силой эффекта.
EFFECT_STATIC_FILTERS = {
    "bw":        "hue=s=0",
    "sepia":     "eq=saturation=0.25,colorbalance=rs=0.35:gs=0.10:bs=-0.25:rm=0.25:bm=-0.15",
    "vintage":   "curves=vintage,eq=contrast=1.08:saturation=0.8,vignette=PI/4.2",
    "vhs":       "noise=alls=24:allf=t+u,eq=contrast=1.08:saturation=0.8:brightness=0.02",
    "glitch":    "rgbashift=rh=9:bh=-9:rv=0:bv=3",
    "pop":       "eq=saturation=1.6:contrast=1.15",
    "warm":      "colorbalance=rs=0.32:gs=0.08:bs=-0.24:rm=0.24:bm=-0.18,eq=saturation=1.12",
    "cold":      "colorbalance=rs=-0.24:gs=0:bs=0.32:rm=-0.18:bm=0.24,eq=saturation=1.08",
    "pixel":     "scale=64:64:flags=neighbor,scale=512:512:flags=neighbor",
    "vignette":  "vignette=PI/4",
    "noir":      "hue=s=0,eq=contrast=1.25:brightness=-0.02,vignette=PI/3.5",
    "dreamy":    "gblur=sigma=1.4,eq=brightness=0.05:saturation=1.12,colorbalance=rs=0.10:bs=0.05",
    "cyberpunk": "colorbalance=rs=-0.30:bs=0.35:gm=-0.10,eq=contrast=1.2:saturation=1.3",
    "oldfilm":   "curves=vintage,noise=alls=20:allf=t,vignette=PI/3.8,eq=contrast=1.05:saturation=0.75",
    "duotone":   "hue=s=0,colorbalance=rs=0.5:bs=-0.35:rm=0.3:bm=-0.2:rh=0.2:bh=-0.15",
    "thermal":   "hue=h=90:s=2,eq=contrast=1.3",
    "blur":      "gblur=sigma=6",
    "sharpen":   "unsharp=5:5:1.5:5:5:0.0",
    "invert":    "negate",
    "posterize": "lutyuv=y='floor(val/32)*32':u='floor((val-128)/32)*32+128':v='floor((val-128)/32)*32+128'",
}


def _clamp_p(intensity):
    """Интенсивность 0-100 -> доля 0.0-1.0."""
    try:
        v = float(intensity)
    except (TypeError, ValueError):
        v = 65.0
    return max(0.0, min(1.0, v / 100.0))


def _static_effect_builder(filter_str):
    """Оборачивает фиксированную ffmpeg-строку фильтра в split+blend, чтобы
    интенсивность управляла долей подмешивания эффекта к оригиналу."""
    def _build(in_ref, out_ref, intensity, ns):
        p = _clamp_p(intensity)
        if p <= 0.004:
            return f"{in_ref}null{out_ref}"
        return (
            f"{in_ref}split[st{ns}a][st{ns}b];"
            f"[st{ns}a]{filter_str}[st{ns}fx];"
            f"[st{ns}fx][st{ns}b]blend=all_mode=normal:all_opacity={p:.3f}{out_ref}"
        )
    return _build


def _blink_builder(in_ref, out_ref, intensity, ns):
    """Мигание — яркость пульсирует по синусоиде от времени кадра."""
    p = _clamp_p(intensity)
    amp = 0.12 + 0.55 * p
    freq = 2.0 + 2.5 * p
    return f"{in_ref}eq=eval=frame:brightness='{amp:.3f}*sin(2*PI*t*{freq:.3f})'{out_ref}"


def _shake_builder(in_ref, out_ref, intensity, ns):
    """Дрожание — лёгкое покадровое смещение (crop меньшей области + возврат
    к 512x512), амплитуда и частота растут вместе с интенсивностью."""
    p = _clamp_p(intensity)
    margin = max(1, round(3 + 22 * p))
    f1 = 12 + 12 * p
    f2 = 9 + 10 * p
    return (
        f"{in_ref}crop=w=iw-{2*margin}:h=ih-{2*margin}:"
        f"x='{margin}+{margin}*sin(t*{f1:.2f})':y='{margin}+{margin}*cos(t*{f2:.2f})',"
        f"scale={STICKER_SIZE}:{STICKER_SIZE}{out_ref}"
    )


def _motionblur_builder(in_ref, out_ref, intensity, ns):
    """Размытие движения — усреднение нескольких соседних кадров (tmix),
    число кадров растёт с интенсивностью."""
    p = _clamp_p(intensity)
    frames = max(1, 1 + round(8 * p))
    weights = " ".join(["1"] * frames)
    return f"{in_ref}tmix=frames={frames}:weights='{weights}'{out_ref}"


def _distort_builder(in_ref, out_ref, intensity, ns):
    """Искажение — хроматические сдвиги каналов (rgbashift) + быстрая
    волнообразная геометрическая "тряска" другой частоты, чем у "Дрожания"."""
    p = _clamp_p(intensity)
    shift = max(0, round(2 + 11 * p))
    vshift = round(shift * 0.4)
    margin = max(1, round(3 + 13 * p))
    f1 = 22 + 18 * p
    f2 = 17 + 14 * p
    return (
        f"{in_ref}rgbashift=rh={shift}:bh=-{shift}:rv={vshift}:bv=-{vshift},"
        f"crop=w=iw-{2*margin}:h=ih-{2*margin}:"
        f"x='{margin}+{margin}*sin(t*{f1:.2f})':y='{margin}+{margin}*sin(t*{f2:.2f}+1.3)',"
        f"scale={STICKER_SIZE}:{STICKER_SIZE}{out_ref}"
    )


def _glow_builder(in_ref, out_ref, intensity, ns):
    """Сияние контура — детектор границ, размытый и наложенный обратно на
    кадр (screen-подобное свечение по контуру), сила/размах растут с
    интенсивностью."""
    p = _clamp_p(intensity)
    sigma = round(2.0 + 7.0 * p, 2)
    op = round(0.20 + 0.65 * p, 3)
    return (
        f"{in_ref}split[gl{ns}a][gl{ns}b];"
        f"[gl{ns}a]edgedetect=mode=colormix:high=0.4,gblur=sigma={sigma},"
        f"colorchannelmixer=aa={op}[gl{ns}glow];"
        f"[gl{ns}b][gl{ns}glow]overlay=format=auto{out_ref}"
    )


EFFECT_BUILDERS = {key: _static_effect_builder(flt) for key, flt in EFFECT_STATIC_FILTERS.items()}
EFFECT_BUILDERS.update({
    "blink":      _blink_builder,
    "shake":      _shake_builder,
    "motionblur": _motionblur_builder,
    "distort":    _distort_builder,
    "glow":       _glow_builder,
})

EFFECT_LABELS = {
    "none": "Без эффекта",
    "bw": "Ч/Б",
    "sepia": "Сепия",
    "vintage": "Винтаж",
    "vhs": "VHS / зерно",
    "glitch": "Глитч",
    "pop": "Яркие цвета",
    "warm": "Тёплый фильтр",
    "cold": "Холодный фильтр",
    "pixel": "Пиксель-арт",
    "vignette": "Виньетка",
    "noir": "Нуар (Ч/Б драма)",
    "dreamy": "Мечтательный (soft glow)",
    "cyberpunk": "Киберпанк",
    "oldfilm": "Старая плёнка",
    "duotone": "Дуотон",
    "thermal": "Тепловизор",
    "blur": "Размытие",
    "sharpen": "Резкость+",
    "invert": "Инверсия цвета",
    "posterize": "Постеризация",
    "blink": "Мигание",
    "shake": "Дрожание",
    "motionblur": "Размытие движения",
    "distort": "Искажение",
    "glow": "Сияние контура",
}

# Группировка эффектов для интерфейса (вкладка «Эффекты», секции как в CapCut).
EFFECT_GROUPS = [
    ("Базовые", ["none", "bw", "sepia", "pop", "warm", "cold", "invert"]),
    ("Плёнка и ретро", ["vintage", "vhs", "oldfilm", "noir", "duotone"]),
    ("Стилизация", ["glitch", "cyberpunk", "thermal", "pixel", "posterize"]),
    ("Резкость и мягкость", ["blur", "sharpen", "dreamy", "vignette"]),
    ("Динамические", ["blink", "shake", "motionblur", "distort", "glow"]),
]

# Максимальное число одновременно выбранных эффектов (защита от слишком
# длинного/тяжёлого filter_complex).
MAX_SIMULTANEOUS_EFFECTS = 6


def build_effects_chain(effects, in_label, out_label):
    """Строит фрагмент ffmpeg filter_complex, соединяющий [in_label] ->
    (эффект 1) -> (эффект 2) -> ... -> [out_label]. `effects` — список
    словарей {"key":.., "intensity": 0-100}, уже провалидированных (все
    ключи гарантированно есть в EFFECT_BUILDERS). Каждый эффект получает
    собственный числовой namespace (порядковый индекс), чтобы имена
    промежуточных потоков (split и т.п.) не пересекались между эффектами."""
    stages = []
    cur = f"[{in_label}]"
    n = len(effects)
    for idx, item in enumerate(effects):
        key = item["key"]
        intensity = item.get("intensity", 65)
        is_last = idx == n - 1
        nxt = f"[{out_label}]" if is_last else f"[eff{idx}]"
        builder = EFFECT_BUILDERS[key]
        stages.append(builder(cur, nxt, intensity, idx))
        cur = nxt
    if not stages:
        return f"[{in_label}]null[{out_label}]"
    return ";".join(stages)

# Эффекты оформления самого текста (наносятся при рендере PNG-слоя текста).
TEXT_EFFECTS = {
    "none": "Без эффекта",
    "shadow": "Тень",
    "glow": "Свечение",
    "plate": "Подложка",
}

# Анимации текста — реализованы как ffmpeg-фильтры с выражениями от времени
# (scale/rotate/overlay-позиция), применяются к PNG-слою текста при наложении
# на видео. Часть анимаций одноразовая (в начале ролика), часть — непрерывная,
# чтобы быть заметной и в зацикленном стикере.
TEXT_ANIMATIONS = {
    "none": "Без анимации",
    "fade": "Плавное появление",
    "pop": "Пружинка",
    "slide": "Наплыв снизу",
    "pulse": "Пульсация",
    "wobble": "Покачивание",
    "bounce": "Подпрыгивание",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# --- Очередь фоновых задач / параллельная конвертация -------------------
# Раньше /convert делал всю работу (иногда десятки секунд: покадровое
# удаление фона, несколько проходов кодирования под лимит размера) прямо
# внутри HTTP-запроса, а фронт при этом блокировал кнопку и просто ждал
# ответа. Из-за этого нельзя было ни отправить второй ролик на конвертацию,
# не дождавшись первого, ни даже спокойно продолжать редактировать
# настройки — а встроенный dev-сервер Flask без threaded=True вообще не
# принимал следующий запрос, пока не закончит текущий (то есть даже открыть
# сайт во второй вкладке во время конвертации не получалось).
#
# Теперь /convert только регистрирует задачу и сразу отвечает job_id, а
# сама конвертация выполняется в пуле потоков. Реального распараллеливания
# это даёт много: тяжёлая работа — это внешние процессы ffmpeg (отдельные
# процессы ОС, работают на разных ядрах по-настоящему параллельно) и вызовы
# numpy/PIL/rembg, которые в основном тоже отпускают GIL на время вычислений.
MAX_PARALLEL_JOBS = max(2, min(4, os.cpu_count() or 2))
JOB_TTL_SECONDS = 60 * 60  # сколько хранится запись о задаче и её файлы

_executor = ThreadPoolExecutor(max_workers=MAX_PARALLEL_JOBS, thread_name_prefix="convert")
_jobs = {}
_jobs_lock = threading.Lock()
_rembg_lock = threading.Lock()  # защищает ленивую загрузку модели rembg от гонки потоков


class ConversionError(Exception):
    """Ошибка обработки с деталями для пользователя — то же, что раньше
    возвращалось через jsonify(...), 4xx/5xx, но теперь бросается из фоновой
    задачи, у которой уже нет доступа к HTTP-ответу."""

    def __init__(self, message, detail=""):
        super().__init__(message)
        self.message = message
        self.detail = detail


def _set_job(job_id, **fields):
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {})
        job.update(fields)
        job["updated"] = time.time()


def _get_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def _cleanup_loop():
    """Раньше файлы в uploads/ и output/ не удалялись вообще (кроме
    исходника сразу после конвертации — что само по себе было багом, см.
    _process_conversion) — при активном использовании папки бесконечно
    растут. Теперь раз в 10 минут чистим всё старше JOB_TTL_SECONDS."""
    while True:
        time.sleep(600)
        cutoff = time.time() - JOB_TTL_SECONDS
        for directory in (UPLOAD_DIR, OUTPUT_DIR):
            try:
                names = os.listdir(directory)
            except OSError:
                continue
            for name in names:
                path = os.path.join(directory, name)
                try:
                    if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                        os.remove(path)
                except OSError:
                    pass
        with _jobs_lock:
            stale = [jid for jid, j in _jobs.items() if j.get("updated", 0) < cutoff]
            for jid in stale:
                _jobs.pop(jid, None)


threading.Thread(target=_cleanup_loop, daemon=True).start()


@app.errorhandler(Exception)
def handle_any_error(exc):
    """Все ручки на фронте ждут JSON (fetch(...).then(r => r.json())). Без этого
    обработчика необработанное исключение (или 404/413/...) отдаёт стандартную
    HTML-страницу Flask — на фронте это ловится как 'Unexpected token '<',
    "<!doctype "... is not valid JSON', и настоящая причина ошибки теряется."""
    from werkzeug.exceptions import HTTPException

    if isinstance(exc, HTTPException):
        return jsonify({"error": exc.description or str(exc)}), exc.code or 500

    app.logger.exception("Необработанная ошибка")
    return jsonify({"error": "Внутренняя ошибка сервера", "detail": str(exc)}), 500

# Ленивый кэш сессий rembg, чтобы не грузить модель на каждый кадр/запрос.
_REMBG_SESSIONS = {}


def get_rembg_session(model_key: str):
    from rembg import new_session
    model_name = REMBG_MODELS.get(model_key, REMBG_MODELS["general"])
    if model_name in _REMBG_SESSIONS:
        return _REMBG_SESSIONS[model_name]

    # С параллельными конвертациями сюда может одновременно прийти несколько
    # потоков с ещё не загруженной моделью — без лока каждый начал бы качать
    # и держать в памяти свою копию (лишний трафик, гонка при записи файла
    # модели на диск). Лок сериализует именно загрузку, сама конвертация
    # кадров дальше всё равно идёт параллельно.
    with _rembg_lock:
        if model_name in _REMBG_SESSIONS:  # другой поток мог загрузить, пока мы ждали лок
            return _REMBG_SESSIONS[model_name]

        # Модель весит 150-200 МБ и качается одним HTTPS-запросом; на нестабильном
        # интернете/антивирусе с SSL-инспекцией/прокси соединение может оборваться
        # (SSLEOFError). Пробуем несколько раз с паузой — pooch сам докачает файл,
        # если частичная загрузка не прошла проверку контрольной суммы.
        last_exc = None
        for attempt in range(4):
            try:
                _REMBG_SESSIONS[model_name] = new_session(model_name)
                return _REMBG_SESSIONS[model_name]
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(2 * (attempt + 1))

        home = os.environ.get("U2NET_HOME", os.path.join(os.path.expanduser("~"), ".u2net"))
        raise RuntimeError(
            f"не удалось скачать модель сегментации '{model_name}' после нескольких попыток "
            f"(похоже, обрывается TLS-соединение при скачивании большого файла — антивирус/прокси/"
            f"нестабильный интернет). Можно скачать .onnx вручную в браузере и положить в папку "
            f"'{home}' — см. README, раздел «Если что-то не так». Исходная ошибка: {last_exc}"
        ) from last_exc


def ffprobe_duration(path):
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "json", path,
            ],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(out.stdout)
        return float(data["format"]["duration"])
    except Exception:
        return None


def ffprobe_dims(path):
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "json", path,
            ],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(out.stdout)
        st = data["streams"][0]
        return int(st["width"]), int(st["height"])
    except Exception:
        return None, None


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _crop_expr_anchor(anchor_x: float, anchor_y: float) -> str:
    """crop-фильтр с позицией по краям/центру вместо жёсткого центра.
    anchor 0.0..1.0: 0 — левый/верхний край, 0.5 — центр, 1 — правый/нижний."""
    ax = _clamp01(anchor_x)
    ay = _clamp01(anchor_y)
    return (
        f"crop={STICKER_SIZE}:{STICKER_SIZE}:"
        f"x='(in_w-out_w)*{ax:.4f}':y='(in_h-out_h)*{ay:.4f}'"
    )


def _crop_expr_manual(cx: float, cy: float, cw: float, ch: float) -> str:
    """crop-фильтр по явной квадратной рамке, которую пользователь перетащил
    на превью видео. cx/cy/cw/ch — доли (0..1) от ширины/высоты исходника."""
    cw = max(0.05, min(1.0, cw))
    ch = max(0.05, min(1.0, ch))
    cx = max(0.0, min(1.0 - cw, cx))
    cy = max(0.0, min(1.0 - ch, cy))
    return (
        f"crop=w='in_w*{cw:.4f}':h='in_h*{ch:.4f}':"
        f"x='in_w*{cx:.4f}':y='in_h*{cy:.4f}',"
        f"scale={STICKER_SIZE}:{STICKER_SIZE}"
    )


def _fit_scale_and_crop(fit_mode: str, anchor_x: float, anchor_y: float,
                         crop_x: float, crop_y: float, crop_w: float, crop_h: float):
    """Возвращает (scale_и_crop_фрагмент_фильтра, есть_ли_прозрачные_поля)."""
    if fit_mode == "manual":
        return _crop_expr_manual(crop_x, crop_y, crop_w, crop_h), False
    if fit_mode == "cover":
        scale = (
            f"scale={STICKER_SIZE}:{STICKER_SIZE}:force_original_aspect_ratio=increase,"
            f"{_crop_expr_anchor(anchor_x, anchor_y)}"
        )
        return scale, False
    # contain
    scale = f"scale={STICKER_SIZE}:{STICKER_SIZE}:force_original_aspect_ratio=decrease"
    return scale, True


def build_filter(fit_mode: str, fps: int, anchor_x=0.5, anchor_y=0.5,
                  crop_x=0.0, crop_y=0.0, crop_w=1.0, crop_h=1.0) -> str:
    """fit_mode: 'contain' (прозрачные поля), 'cover' (обрезка по краям,
    позиция anchor_x/anchor_y) или 'manual' (явная рамка crop_x/y/w/h)."""
    fps = max(1, min(30, fps))
    scale, needs_pad = _fit_scale_and_crop(fit_mode, anchor_x, anchor_y, crop_x, crop_y, crop_w, crop_h)
    pad = (
        f",pad={STICKER_SIZE}:{STICKER_SIZE}:(ow-iw)/2:(oh-ih)/2:color=black@0.0"
        if needs_pad else ""
    )
    return f"fps={fps},{scale},format=yuva420p{pad}"


def extract_frames_rgba(src, start, duration, fit_mode, fps, frames_dir,
                         anchor_x=0.5, anchor_y=0.5,
                         crop_x=0.0, crop_y=0.0, crop_w=1.0, crop_h=1.0,
                         full_frame=False):
    """Разбивает нужный фрагмент видео на PNG-кадры с альфой.

    full_frame=True — извлекает кадры БЕЗ обрезки/вписывания в квадрат,
    только даунскейл с сохранением исходных пропорций (используется перед
    AI-удалением фона, см. fit_frames_to_square ниже): сегментации нужен
    контекст вокруг объекта, а не уже обрезанный вплотную кадр — иначе при
    плотной ручной рамке модель часто не может понять, что тут фон, и
    оставляет его сплошным непрозрачным (обычно чёрным).
    """
    fps = max(1, min(30, fps))
    if full_frame:
        max_side = STICKER_SIZE * 2
        vf = (
            f"fps={fps},"
            f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease,"
            f"format=rgba"
        )
    else:
        scale, needs_pad = _fit_scale_and_crop(fit_mode, anchor_x, anchor_y, crop_x, crop_y, crop_w, crop_h)
        pad = f",pad={STICKER_SIZE}:{STICKER_SIZE}:(ow-iw)/2:(oh-ih)/2:color=black@0.0" if needs_pad else ""
        # ВАЖНО: сначала format=rgba (у кадра появляется альфа-канал), и
        # только ПОТОМ pad. Если сделать наоборот (как было раньше), фильтр
        # pad получает на входе кадр БЕЗ альфы, поэтому запрошенный
        # прозрачный цвет "color=black@0.0" не может быть прозрачным и
        # рисуется обычным непрозрачным чёрным — прозрачные поля превращаются
        # в чёрные.
        vf = f"fps={fps},{scale},format=rgba{pad}"

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", src,
        "-t", str(duration),
        "-vf", vf,
        os.path.join(frames_dir, "frame_%05d.png"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, proc.stderr, fps


def fit_frames_to_square(frames_dir, fit_mode, anchor_x=0.5, anchor_y=0.5,
                          crop_x=0.0, crop_y=0.0, crop_w=1.0, crop_h=1.0):
    """Обрезает/вписывает уже обработанные (прозрачные после rembg) кадры в
    финальный квадрат STICKER_SIZE x STICKER_SIZE. Выполняется ПОСЛЕ
    удаления фона, поэтому даже очень плотная ручная рамка обрезки не мешает
    сегментации — она применяется задним числом к уже прозрачному кадру."""
    from PIL import Image

    frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    for path in frame_paths:
        with Image.open(path) as img:
            img = img.convert("RGBA")
            w, h = img.size
            if fit_mode == "manual":
                cw = max(0.05, min(1.0, crop_w))
                ch = max(0.05, min(1.0, crop_h))
                cx = max(0.0, min(1.0 - cw, crop_x))
                cy = max(0.0, min(1.0 - ch, crop_y))
                box = (
                    round(cx * w), round(cy * h),
                    round((cx + cw) * w), round((cy + ch) * h),
                )
                out = img.crop(box).resize((STICKER_SIZE, STICKER_SIZE), Image.LANCZOS)
            elif fit_mode == "cover":
                scale = max(STICKER_SIZE / w, STICKER_SIZE / h)
                nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                resized = img.resize((nw, nh), Image.LANCZOS)
                ax, ay = _clamp01(anchor_x), _clamp01(anchor_y)
                left = round((nw - STICKER_SIZE) * ax)
                top = round((nh - STICKER_SIZE) * ay)
                out = resized.crop((left, top, left + STICKER_SIZE, top + STICKER_SIZE))
            else:  # contain — целиком в кадре, прозрачные поля по краям
                scale = min(STICKER_SIZE / w, STICKER_SIZE / h)
                nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                resized = img.resize((nw, nh), Image.LANCZOS)
                out = Image.new("RGBA", (STICKER_SIZE, STICKER_SIZE), (0, 0, 0, 0))
                out.paste(resized, ((STICKER_SIZE - nw) // 2, (STICKER_SIZE - nh) // 2), resized)
            out.save(path)


def remove_bg_from_frames(frames_dir, model_key):
    """Прогоняет каждый кадр через rembg — реальная AI-сегментация объекта
    (человек/предмет) по всему кадру, а не просто прозрачные поля по краям."""
    from PIL import Image
    from rembg import remove

    session = get_rembg_session(model_key)
    frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    for path in frame_paths:
        with Image.open(path) as img:
            img = img.convert("RGBA")
            cut = remove(img, session=session)
            cut.save(path)


def blend_loop_frames(frames_dir, fade_frames):
    """Делает бесшовный луп: последние fade_frames кадров плавно смешиваются
    (кроссфейд) с первыми fade_frames кадрами, после чего сами первые кадры
    удаляются. Конец ролика прозрачно перетекает в его начало — при
    зацикливании стыка не видно. Итоговая последовательность:
    [середина][смешанный хвост], пронумерована заново без дыр."""
    from PIL import Image
    import numpy as np

    paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    total = len(paths)
    if fade_frames <= 0 or fade_frames * 2 >= total:
        return  # кадров слишком мало для безопасного смешивания — оставляем как есть

    head_paths = paths[:fade_frames]
    tail_paths = paths[total - fade_frames:]

    for i in range(fade_frames):
        t = i / (fade_frames - 1) if fade_frames > 1 else 1.0
        tail_arr = np.asarray(Image.open(tail_paths[i]).convert("RGBA"), dtype=np.float32)
        head_arr = np.asarray(Image.open(head_paths[i]).convert("RGBA"), dtype=np.float32)
        blended = tail_arr * (1.0 - t) + head_arr * t
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        Image.fromarray(blended, "RGBA").save(tail_paths[i])

    for p in head_paths:
        os.remove(p)

    # перенумеровываем оставшиеся кадры без дыр (через tmp-имена, чтобы не
    # столкнуться с уже существующими номерами при переименовании на месте)
    remaining = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    tmp_names = []
    for idx, p in enumerate(remaining, start=1):
        tmp_name = os.path.join(frames_dir, f"tmp_{idx:05d}.png")
        os.rename(p, tmp_name)
        tmp_names.append(tmp_name)
    for idx, p in enumerate(tmp_names, start=1):
        os.rename(p, os.path.join(frames_dir, f"frame_{idx:05d}.png"))


def _find_scene_cuts(cut_diffs, fps_a):
    """Находит кадры, на которых произошла жёсткая склейка/смена плана.
    cut_diffs — расстояние Бхаттачарьи между HSV-гистограммами соседних
    кадров (0 = кадры одинаковые по цветовому составу, 1 = совершенно
    разные). Это гораздо надёжнее, чем просто разница яркости пиксель-в-
    пиксель: быстрое движение/панорамирование внутри одной сцены обычно
    почти не меняет общий цветовой состав кадра (гистограмма) и поэтому не
    даёт ложных срабатываний, а вот настоящая склейка — меняет его резко,
    даже если общая яркость до и после осталась похожей."""
    import numpy as np

    arr = np.asarray(cut_diffs, dtype=np.float64)
    n = len(arr)
    if n < 4:
        return []

    # Причинный (только по прошлым кадрам) бегущий фон — сравниваем каждый
    # кадр только с недавней историей ДО него, а не с окном, включающим уже
    # начавшееся движение после склейки (иначе сам скачок «маскирует себя»,
    # завышая порог). Окно ~0.75 сек.
    win = max(2, round(fps_a * 0.75))
    cuts = []
    for i in range(1, n):
        lo = max(0, i - win)
        local = arr[lo:i]
        if local.size == 0:
            continue
        med = float(np.median(local))
        spread = float(np.median(np.abs(local - med))) + 1e-6  # MAD, устойчив к выбросам
        threshold = med + max(0.12, spread * 5.0)
        if arr[i] > threshold and arr[i] > 0.25:
            cuts.append(i)
    return cuts


def _hsv_cut_diffs(paths):
    """Считает разницу HSV-гистограмм соседних кадров через OpenCV — нужна
    только для уточнения места склейки (см. _find_scene_cuts). Это
    необязательное улучшение: если OpenCV на машине пользователя не
    импортируется или падает (типично для Windows — 'DLL load failed',
    если не стоит Visual C++ Redistributable), просто отключаем уточнение
    склейки, а не роняем всю функцию поиска живого момента, которая от
    OpenCV не зависит."""
    try:
        import cv2
    except Exception:
        return None
    try:
        hists = []
        for p in paths:
            f = cv2.imread(p)
            if f is None:
                return None
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
            cv2.normalize(h, h)
            hists.append(h)
        cut_diffs = [0.0]
        for i in range(1, len(hists)):
            cut_diffs.append(float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA)))
        return cut_diffs
    except Exception:
        return None


def analyze_motion_start(src, total_duration, window=MAX_DURATION):
    """Находит самый «живой» отрезок длиной window секунд — окно с максимальной
    суммой межкадровых различий (простой и быстрый способ найти движение без
    тяжёлых моделей). Затем, если рядом с началом этого окна есть настоящая
    склейка (резкая смена плана), старт «отматывается» ровно на неё — чтобы
    стикер начинался с начала сцены, а не с произвольного кадра посреди уже
    идущего движения."""
    from PIL import Image
    import numpy as np

    if total_duration is None or total_duration <= window:
        return 0.0, False

    analyze_dur = min(total_duration, AUTO_ANALYZE_MAX)
    fps_a = AUTO_ANALYZE_FPS

    with tempfile.TemporaryDirectory(prefix="motion_") as d:
        cmd = [
            "ffmpeg", "-y", "-i", src, "-t", str(analyze_dur),
            "-vf", f"fps={fps_a},scale=128:-1",
            os.path.join(d, "m_%05d.png"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return 0.0, False

        paths = sorted(glob.glob(os.path.join(d, "m_*.png")))
        if len(paths) < 2:
            return 0.0, False

        # Яркостная разница соседних кадров (PIL+numpy, без внешних тяжёлых
        # зависимостей) — грубая, но дешёвая и надёжная мера "живости"
        # (сколько всего в кадре меняется), нужна чтобы найти самое
        # динамичное окно.
        arrays = [np.asarray(Image.open(p).convert("L"), dtype=np.int16) for p in paths]
        diffs = [0.0]
        for i in range(1, len(arrays)):
            diffs.append(float(np.abs(arrays[i] - arrays[i - 1]).mean()))

        window_frames = max(1, round(window * fps_a))
        n = len(diffs)
        if n <= window_frames:
            return 0.0, False

        cur_sum = sum(diffs[0:window_frames])
        best_sum = cur_sum
        best_idx = 0
        for start_i in range(1, n - window_frames + 1):
            cur_sum += diffs[start_i + window_frames - 1] - diffs[start_i - 1]
            if cur_sum > best_sum:
                best_sum = cur_sum
                best_idx = start_i

        max_start = max(0.0, total_duration - window)

        # Уточнение места склейки по разнице HSV-гистограмм (см. docstring
        # _hsv_cut_diffs) — устойчивее к ложным срабатываниям на быстром
        # движении/панорамировании, чем яркостная разница выше, но это
        # необязательный бонус поверх основного алгоритма, а не его основа.
        cut_diffs = _hsv_cut_diffs(paths)
        cuts = _find_scene_cuts(cut_diffs, fps_a) if cut_diffs is not None else []
        cut_used = False
        if cuts:
            search_back = max(1, round(fps_a * 1.5))
            search_fwd = max(1, round(fps_a * 0.5))
            lo = max(0, best_idx - search_back)
            hi = min(n, best_idx + search_fwd)
            nearby_cuts = [c for c in cuts if lo <= c <= hi]
            if nearby_cuts:
                best_idx = min(nearby_cuts, key=lambda c: abs(c - best_idx))
                cut_used = True

        start_time = best_idx / fps_a
        return min(start_time, max_start), cut_used


def detect_face_anchor(src, at_time):
    """Ищет лицо в кадре на секунде at_time (Haar-каскад OpenCV, лёгкий и
    быстрый — без скачивания больших моделей). Возвращает (anchor_x, anchor_y,
    найдено_ли) — центр самого крупного лица как доля 0..1 от ширины/высоты
    кадра; фронт центрирует на этой точке рамку обрезки."""
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "OpenCV (пакет opencv-python-headless) не установлен или не "
            "импортируется. Проверь: 1) выполнен ли `pip install -r "
            "requirements.txt` в том же окружении, из которого запущен "
            "app.py; 2) на Windows при ошибке 'DLL load failed' — установлен "
            "ли Microsoft Visual C++ Redistributable (x64). "
            f"Исходная ошибка: {exc}"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="face_") as d:
        frame_path = os.path.join(d, "f.png")
        cmd = [
            "ffmpeg", "-y", "-ss", str(max(0.0, at_time)), "-i", src,
            "-frames:v", "1", "-vf", "scale=480:-1", frame_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.isfile(frame_path):
            return 0.5, 0.5, False

        try:
            img = cv2.imread(frame_path)
            if img is None:
                return 0.5, 0.5, False

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Ошибка OpenCV при поиске лица: {exc}") from exc

        if len(faces) == 0:
            return 0.5, 0.5, False

        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        h, w = gray.shape[:2]
        anchor_x = _clamp01((fx + fw / 2) / w)
        anchor_y = _clamp01((fy + fh / 2) / h)
        return anchor_x, anchor_y, True


def resolve_source(request_obj):
    """Достаёт путь к исходнику из формы запроса: либо уже скачанный
    source_job_id, либо файл, приложенный к этому же запросу (сохраняется во
    временный файл). Возвращает (путь, нужно_ли_удалить_после)."""
    source_job_id = (request_obj.form.get("source_job_id") or "").strip()
    f = request_obj.files.get("video")
    if source_job_id:
        source_job_id = os.path.basename(source_job_id)
        matches = glob.glob(os.path.join(UPLOAD_DIR, f"{source_job_id}_src.*"))
        if not matches:
            return None, False
        return matches[0], False
    if f and f.filename != "":
        tmp_path = os.path.join(UPLOAD_DIR, f"tmp_{uuid.uuid4().hex}.mp4")
        f.save(tmp_path)
        return tmp_path, True
    return None, False


def encode_frames_to_webm(frames_dir, dst, fps, crf):
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "frame_%05d.png"),
        "-vf", "format=yuva420p",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-b:v", "0",
        "-crf", str(crf),
        "-deadline", "good",
        "-cpu-used", "2",
        "-auto-alt-ref", "0",
        dst,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, proc.stderr


def run_ffmpeg(src, dst, start, duration, fit_mode, fps, crf,
                anchor_x=0.5, anchor_y=0.5,
                crop_x=0.0, crop_y=0.0, crop_w=1.0, crop_h=1.0):
    vf = build_filter(fit_mode, fps, anchor_x, anchor_y, crop_x, crop_y, crop_w, crop_h)
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", src,
        "-t", str(duration),
        "-vf", vf,
        "-an",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-b:v", "0",
        "-crf", str(crf),
        "-deadline", "good",
        "-cpu-used", "2",
        "-auto-alt-ref", "0",
        dst,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, proc.stderr


def _hex_to_rgba(hex_color: str, alpha: int = 255):
    hex_color = (hex_color or "#ffffff").lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    try:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
    except (ValueError, IndexError):
        r, g, b = 255, 255, 255
    return (r, g, b, alpha)


def render_text_layer(text_opts) -> str:
    """Рендерит текст (шрифт, жирный/курсив, обводка, тень/свечение/подложка,
    наклон) в прозрачный PNG через PIL. Готовый слой затем накладывается на
    видео в ffmpeg через overlay — это единственный надёжный способ получить
    поворот и декоративные эффекты текста (ffmpeg drawtext их не умеет).
    Возвращает путь к PNG-файлу; вызывающий код должен удалить его после
    использования."""
    text = text_opts.get("text", "").strip() or " "
    _, font_path, _ = FONTS.get(text_opts.get("font_key", DEFAULT_FONT_KEY), FONTS[DEFAULT_FONT_KEY])
    font_size = max(8, min(220, int(text_opts.get("font_size", 48) or 48)))
    color = _hex_to_rgba(text_opts.get("color", "#ffffff"))
    stroke_color = _hex_to_rgba(text_opts.get("stroke_color", "#000000"))
    stroke_width = max(0, min(20, int(text_opts.get("stroke_width", 0) or 0)))
    bold = bool(text_opts.get("bold"))
    italic = bool(text_opts.get("italic"))
    effect = text_opts.get("effect", "none")
    if effect not in TEXT_EFFECTS:
        effect = "none"
    rotation = max(-180.0, min(180.0, float(text_opts.get("rotation", 0) or 0)))
    # Интенсивность (сила/непрозрачность) и размер (охват/растушёвка) эффекта:
    # 0-100, где 50 — прежнее поведение "по умолчанию" (множитель 1.0).
    fx_intensity = max(0, min(100, int(text_opts.get("fx_intensity", 50) or 50)))
    fx_size = max(0, min(100, int(text_opts.get("fx_size", 50) or 50)))
    fx_intensity_f = fx_intensity / 50.0
    fx_size_f = fx_size / 50.0

    font = ImageFont.truetype(font_path, font_size)
    spacing = max(2, round(font_size * 0.15))

    probe = Image.new("RGBA", (10, 10))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.multiline_textbbox(
        (0, 0), text, font=font, stroke_width=stroke_width, spacing=spacing, align="center",
    )
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    bold_extra = max(1, round(font_size * 0.022)) if bold else 0
    glow_pad = round(font_size * 0.38 * fx_size_f) if effect == "glow" else 0
    shadow_pad = round(font_size * 0.22 * fx_size_f) if effect == "shadow" else 0
    plate_pad = round(font_size * 0.32 * fx_size_f) if effect == "plate" else 0
    italic_shear = 0.22 if italic else 0.0
    italic_pad = round(text_h * italic_shear) if italic else 0

    pad = 22 + stroke_width + bold_extra + max(glow_pad, shadow_pad, plate_pad)
    canvas_w = int(text_w + pad * 2 + italic_pad)
    canvas_h = int(text_h + pad * 2)

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = canvas_w / 2 + italic_pad / 2
    cy = canvas_h / 2

    if effect == "plate":
        rp = plate_pad
        x0, y0 = cx - text_w / 2 - rp, cy - text_h / 2 - rp
        x1, y1 = cx + text_w / 2 + rp, cy + text_h / 2 + rp
        radius = min(30, rp + 8)
        plate_alpha = max(0, min(255, round(145 * fx_intensity_f)))
        draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=(0, 0, 0, plate_alpha))

    if effect in ("glow", "shadow"):
        glow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        if effect == "glow":
            glow_alpha = max(0, min(255, round(235 * fx_intensity_f)))
            glow_color = (color[0], color[1], color[2], glow_alpha)
            offset = (0, 0)
            blur = max(2, round(font_size * 0.16 * fx_size_f))
            # Интенсивность также добавляет проходы наложения — свечение
            # становится плотнее/ярче, а не только более непрозрачным по слою.
            passes = max(1, min(4, round(2 * fx_intensity_f)))
        else:
            shadow_alpha = max(0, min(255, round(175 * fx_intensity_f)))
            glow_color = (0, 0, 0, shadow_alpha)
            offset = (round(font_size * 0.07 * fx_size_f), round(font_size * 0.09 * fx_size_f))
            blur = max(1, round(font_size * 0.09 * fx_size_f))
            passes = 1
        gd.multiline_text(
            (cx + offset[0], cy + offset[1]), text, font=font, fill=glow_color,
            anchor="mm", align="center", spacing=spacing,
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(blur))
        for _ in range(passes):
            img = Image.alpha_composite(img, glow_layer)
        draw = ImageDraw.Draw(img)

    if bold:
        for dx, dy in ((-bold_extra, 0), (bold_extra, 0), (0, -bold_extra), (0, bold_extra),
                       (-bold_extra, -bold_extra), (bold_extra, bold_extra),
                       (-bold_extra, bold_extra), (bold_extra, -bold_extra)):
            draw.multiline_text((cx + dx, cy + dy), text, font=font, fill=color,
                                 anchor="mm", align="center", spacing=spacing)

    draw.multiline_text(
        (cx, cy), text, font=font, fill=color, anchor="mm", align="center", spacing=spacing,
        stroke_width=stroke_width if stroke_width > 0 else 0,
        stroke_fill=stroke_color if stroke_width > 0 else None,
    )

    # Использование BILINEAR вместо BICUBIC для повышения стабильности трансформаций
    if italic:
        img = img.transform(
            (canvas_w, canvas_h), Image.AFFINE,
            (1, italic_shear, -italic_shear * canvas_h / 2, 0, 1, 0),
            resample=Image.BILINEAR,
        )

    if abs(rotation) > 0.01:
        img = img.rotate(-rotation, resample=Image.BILINEAR, expand=True)

    fd, png_path = tempfile.mkstemp(suffix=".png", prefix="stktext_")
    os.close(fd)
    img.save(png_path)
    return png_path

def build_text_animation_stage(anim_key: str, duration: float):
    """Возвращает (filter_для_потока_текста, extra_x_expr, extra_y_expr) —
    ffmpeg-выражения (переменная t — время в секундах) для наложения
    PNG-слоя текста поверх видео с анимацией."""
    if anim_key not in TEXT_ANIMATIONS:
        anim_key = "none"
    stream = "format=rgba"
    extra_x, extra_y = "0", "0"
    duration = max(0.3, float(duration or MAX_DURATION))

    if anim_key == "fade":
        d = min(0.6, max(0.15, duration * 0.35))
        stream += f",fade=t=in:st=0:d={d:.2f}:alpha=1"
    elif anim_key == "pop":
        d = min(0.6, max(0.2, duration * 0.4))
        expr = f"if(lt(t,{d:.2f}),0.3+0.7*(t/{d:.2f}),1)"
        stream += f",scale=w='iw*({expr})':h='ih*({expr})':eval=frame"
    elif anim_key == "pulse":
        expr = "(1+0.05*sin(2*PI*t*1.6))"
        stream += f",scale=w='iw*{expr}':h='ih*{expr}':eval=frame"
    elif anim_key == "wobble":
        amp_deg = 7
        angle_expr = f"{amp_deg}*sin(2*PI*t*1.1)*PI/180"
        max_angle_expr = f"{amp_deg}*PI/180"
        stream += f",rotate=a='{angle_expr}':c=none:ow=rotw({max_angle_expr}):oh=roth({max_angle_expr})"
    elif anim_key == "bounce":
        extra_y = "9*sin(2*PI*t*2.1)"
    elif anim_key == "slide":
        d = min(0.7, max(0.2, duration * 0.4))
        extra_y = f"if(lt(t,{d:.2f}),(1-t/{d:.2f})*140,0)"

    return stream, extra_x, extra_y

def apply_post_pass(src_webm, dst_webm, effects, text_opts, fit_target, base_crf,
                     fps=30, duration=None):
    """Финальный проход: накладывает один или несколько видео-эффектов
    (каждый со своей интенсивностью) и/или текст поверх уже готового квадрата
    512x512 (альфа-канал не трогаем). Текст рендерится отдельным PNG-слоем
    через PIL и накладывается через ffmpeg overlay.

    `effects` — список словарей {"key": <ключ из EFFECT_BUILDERS>,
    "intensity": 0-100}, уже провалидированный вызывающей стороной."""
    effects = [e for e in (effects or []) if e.get("key") in EFFECT_BUILDERS]
    has_effects = bool(effects)
    has_text = bool(text_opts and text_opts.get("text", "").strip())

    txt_png_path = None
    filter_complex = None

    try:
        if not has_effects and not has_text:
            shutil.copyfile(src_webm, dst_webm)
            return True, "", base_crf

        if has_text:
            txt_png_path = render_text_layer(text_opts)
            anim_stream, extra_x, extra_y = build_text_animation_stage(
                text_opts.get("animation", "none"), duration,
            )
            tx = _clamp01(text_opts.get("x", 0.5))
            ty = _clamp01(text_opts.get("y", 0.85))
            x_expr = f"({tx}*{STICKER_SIZE}-overlay_w/2)+({extra_x})"
            y_expr = f"({ty}*{STICKER_SIZE}-overlay_h/2)+({extra_y})"
            if has_effects:
                base_stage = build_effects_chain(effects, in_label="0:v", out_label="base")
            else:
                base_stage = "[0:v]null[base]"
            filter_complex = (
                f"{base_stage};"
                f"[1:v]{anim_stream}[txt];"
                f"[base][txt]overlay=x='{x_expr}':y='{y_expr}':format=auto,format=yuva420p[outv]"
            )
        else:
            eff_frag = build_effects_chain(effects, in_label="0:v", out_label="effout")
            filter_complex = f"{eff_frag};[effout]format=yuva420p[outv]"

        crf_ladder = [base_crf, base_crf + 4, base_crf + 8, base_crf + 12, base_crf + 16, 50, 56, 63] if fit_target else [base_crf]
        last_err = ""
        used_crf = base_crf
        img_fps = max(1, min(30, int(fps or 30)))
        out_duration = float(duration or MAX_DURATION)

        for crf in crf_ladder:
            crf = min(crf, 63)
            # Изменено: убрано "-t" на входе картинки и убран "-shortest".
            # Вместо них добавлен строгий "-t" на выходе, что исключает зависание FFmpeg.
            cmd = ["ffmpeg", "-y", "-i", src_webm]
            if has_text:
                cmd += ["-loop", "1", "-framerate", str(img_fps), "-i", txt_png_path]
            cmd += [
                "-filter_complex", filter_complex,
                "-map", "[outv]",
                "-c:v", "libvpx-vp9",
                "-pix_fmt", "yuva420p",
                "-b:v", "0",
                "-crf", str(crf),
                "-deadline", "good",
                "-cpu-used", "2",
                "-auto-alt-ref", "0",
                "-t", f"{out_duration:.2f}",
                dst_webm,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            used_crf = crf
            if proc.returncode != 0:
                last_err = proc.stderr
                return False, last_err, used_crf
            if not fit_target:
                return True, "", used_crf
            if os.path.getsize(dst_webm) <= TARGET_SIZE_BYTES:
                return True, "", used_crf
        return True, "", used_crf
    finally:
        if txt_png_path and os.path.exists(txt_png_path):
            try:
                os.remove(txt_png_path)
            except OSError:
                pass


def download_from_url(url: str, job_id: str) -> str:
    """Тянет ролик по ссылке (YouTube, TikTok и т.п. — всё, что понимает
    yt-dlp) и возвращает путь к .mp4. Для TikTok дополнительно передаём
    "браузерный" User-Agent — без него TikTok иногда отдаёт 403. Для YouTube
    подключаем cookies (если есть), т.к. без авторизации YouTube всё чаще
    требует подтверждения "я не бот"."""
    import yt_dlp

    url_l = url.lower()
    is_tiktok = "tiktok.com" in url_l
    is_youtube = "youtube.com" in url_l or "youtu.be" in url_l

    dst_template = os.path.join(UPLOAD_DIR, f"{job_id}_src.%(ext)s")
    ydl_opts = {
        "format": "bv*[ext=mp4][height<=1080]+ba[ext=m4a]/b[ext=mp4]/best",
        "outtmpl": dst_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": MAX_UPLOAD_MB * 1024 * 1024,
    }
    if is_tiktok:
        ydl_opts["http_headers"] = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        }
    if is_youtube:
        if os.path.isfile(YOUTUBE_COOKIES_FILE):
            ydl_opts["cookiefile"] = YOUTUBE_COOKIES_FILE
        elif YOUTUBE_COOKIES_FROM_BROWSER:
            # формат yt-dlp: "chrome", "chrome:ProfileName", "edge", "firefox" и т.п.
            parts = YOUTUBE_COOKIES_FROM_BROWSER.split(":", 1)
            browser = parts[0]
            profile = parts[1] if len(parts) > 1 else None
            ydl_opts["cookiesfrombrowser"] = (browser, profile, None, None)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if is_youtube and ("Sign in to confirm" in msg or "not a bot" in msg):
            raise RuntimeError(
                "YouTube требует подтверждения «я не бот» (это ограничение "
                "самого YouTube для скачивания без авторизации). Экспортируй "
                "cookies из браузера, где ты залогинен в Google, в файл "
                f"{os.path.basename(YOUTUBE_COOKIES_FILE)} рядом с app.py — "
                "подробности в README, раздел «YouTube просит войти / "
                "подтвердить, что я не бот»."
            ) from exc
        raise

    matches = glob.glob(os.path.join(UPLOAD_DIR, f"{job_id}_src.*"))
    if not matches:
        raise RuntimeError("yt-dlp не сохранил файл")
    src_path = matches[0]
    if not src_path.endswith(".mp4"):
        fixed = os.path.join(UPLOAD_DIR, f"{job_id}_src.mp4")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-c", "copy", fixed],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            os.remove(src_path)
            src_path = fixed
    return src_path


# Оставлено под старым именем для обратной совместимости (если что-то извне
# импортирует именно download_youtube) — просто алиас на общую функцию.
download_youtube = download_from_url


@app.route("/fetch_link", methods=["POST"])
@app.route("/fetch_youtube", methods=["POST"])  # старый путь — оставлен как алиас
def fetch_link():
    """Принимает ссылку на YouTube/TikTok/и т.п., скачивает ролик через yt-dlp."""
    data = request.get_json(silent=True) or request.form
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Не указана ссылка"}), 400
    if not (url.startswith("http://") or url.startswith("https://")):
        return jsonify({"error": "Ссылка должна начинаться с http:// или https://"}), 400

    job_id = uuid.uuid4().hex
    try:
        src_path = download_from_url(url, job_id)
    except Exception as exc:  # noqa: BLE001 — показываем причину пользователю
        detail = str(exc)[-1500:]
        # download_from_url уже формирует понятное сообщение для случая
        # "YouTube просит подтвердить, что я не бот" — показываем его как есть.
        if "YouTube требует подтверждения" in detail:
            return jsonify({"error": detail, "detail": ""}), 400
        hint = ""
        if "tiktok.com" in url.lower():
            hint = " Если ссылка на TikTok не грузится — обнови yt-dlp: pip install -U yt-dlp"
        return jsonify({"error": "Не удалось скачать ролик." + hint, "detail": detail}), 400

    duration = ffprobe_duration(src_path)
    if duration is None:
        try:
            os.remove(src_path)
        except OSError:
            pass
        return jsonify({"error": "Ролик скачался, но не читается ffprobe"}), 400

    return jsonify({
        "ok": True,
        "job_id": job_id,
        "duration": duration,
        "preview_url": f"/source_preview/{job_id}",
    })


@app.route("/source_preview/<job_id>")
def source_preview(job_id):
    """Отдаёт скачанный/загруженный исходник для предпросмотра в <video>."""
    job_id = os.path.basename(job_id)
    matches = glob.glob(os.path.join(UPLOAD_DIR, f"{job_id}_src.*"))
    if not matches:
        return "Файл не найден", 404
    return send_file(matches[0], mimetype="video/mp4")


@app.route("/")
def index():
    return render_template(
        "index.html",
        fonts=FONTS,
        default_font_key=DEFAULT_FONT_KEY,
        effects=["none"] + list(EFFECT_BUILDERS.keys()),
        effect_labels=EFFECT_LABELS,
        effect_groups=EFFECT_GROUPS,
        max_simultaneous_effects=MAX_SIMULTANEOUS_EFFECTS,
        text_effects=TEXT_EFFECTS,
        text_animations=TEXT_ANIMATIONS,
    )


@app.route("/probe", methods=["POST"])
def probe():
    """Быстрая проверка длительности загруженного файла (для UI)."""
    f = request.files.get("video")
    if not f:
        return jsonify({"error": "Нет файла"}), 400
    tmp_path = os.path.join(UPLOAD_DIR, f"probe_{uuid.uuid4().hex}.mp4")
    f.save(tmp_path)
    duration = ffprobe_duration(tmp_path)
    try:
        os.remove(tmp_path)
    except OSError:
        pass
    return jsonify({"duration": duration})


@app.route("/auto_crop_start", methods=["POST"])
def auto_crop_start():
    """Автообрезка по движению: находит самый «живой» 3-секундный отрезок
    исходника (по накоплению межкадровых различий)."""
    src_path, cleanup = resolve_source(request)
    if not src_path:
        return jsonify({"error": "Источник не найден. Загрузи файл или ссылку заново."}), 400
    try:
        duration = ffprobe_duration(src_path)
        if duration is None:
            return jsonify({"error": "Не удалось прочитать видео"}), 400
        start, cut_used = analyze_motion_start(src_path, duration, window=MAX_DURATION)
        return jsonify({
            "ok": True, "start": round(start, 2), "duration": duration,
            "cut_detected": cut_used,
        })
    finally:
        if cleanup:
            try:
                os.remove(src_path)
            except OSError:
                pass


@app.route("/auto_face_anchor", methods=["POST"])
def auto_face_anchor():
    """Ищет лицо рядом с текущей точкой старта и возвращает его центр
    (anchor_x/anchor_y, доли 0..1 от кадра) — фронт центрирует на этой точке
    рамку обрезки."""
    if not CV2_AVAILABLE:
        return jsonify({
            "error": "Функция временно недоступна: на сервере не установлен или повреждён пакет OpenCV",
            "detail": CV2_IMPORT_ERROR,
            "help_url": CV2_INSTALL_HELP_URL,
        }), 400

    src_path, cleanup = resolve_source(request)
    if not src_path:
        return jsonify({"error": "Источник не найден. Загрузи файл или ссылку заново."}), 400
    try:
        start = float(request.form.get("start", 0) or 0)
        duration = ffprobe_duration(src_path)
        candidates = [start, start + 0.4, start + 0.8, start + 1.2, start + 1.6, start + 2.0]
        if duration is not None:
            candidates = [t for t in candidates if t < duration]
        if not candidates:
            candidates = [0.0]

        anchor_x, anchor_y, found = 0.5, 0.5, False
        for t in candidates:
            anchor_x, anchor_y, found = detect_face_anchor(src_path, t)
            if found:
                break

        return jsonify({
            "ok": True,
            "anchor_x": round(anchor_x, 3),
            "anchor_y": round(anchor_y, 3),
            "face_found": found,
        })
    finally:
        if cleanup:
            try:
                os.remove(src_path)
            except OSError:
                pass


@app.route("/convert", methods=["POST"])
def convert():
    source_job_id = (request.form.get("source_job_id") or "").strip()
    f = request.files.get("video")

    start = float(request.form.get("start", 0) or 0)
    fit_mode = request.form.get("fit_mode", "manual")
    fps = int(request.form.get("fps", 30) or 30)
    fit_target = request.form.get("fit_target") == "1"
    remove_bg = request.form.get("remove_bg") == "1"
    bg_model = request.form.get("bg_model", "general")
    auto_loop = request.form.get("auto_loop") == "1"

    anchor_x = _clamp01(float(request.form.get("anchor_x", 0.5) or 0.5))
    anchor_y = _clamp01(float(request.form.get("anchor_y", 0.5) or 0.5))
    crop_x = float(request.form.get("crop_x", 0.0) or 0.0)
    crop_y = float(request.form.get("crop_y", 0.0) or 0.0)
    crop_w = float(request.form.get("crop_w", 1.0) or 1.0)
    crop_h = float(request.form.get("crop_h", 1.0) or 1.0)
    if fit_mode == "manual" and (crop_w <= 0 or crop_h <= 0):
        fit_mode = "cover"  # нет валидной рамки — откатываемся на обычную обрезку по центру

    effects_raw = request.form.get("effects_json", "") or "[]"
    try:
        effects_parsed = json.loads(effects_raw)
        if not isinstance(effects_parsed, list):
            effects_parsed = []
    except (ValueError, TypeError):
        effects_parsed = []

    selected_effects = []
    seen_keys = set()
    for item in effects_parsed[:MAX_SIMULTANEOUS_EFFECTS]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", ""))
        if key == "none" or key not in EFFECT_BUILDERS or key in seen_keys:
            continue
        try:
            inten = int(item.get("intensity", 65))
        except (TypeError, ValueError):
            inten = 65
        inten = max(0, min(100, inten))
        selected_effects.append({"key": key, "intensity": inten})
        seen_keys.add(key)

    text_opts = None
    text_value = (request.form.get("text", "") or "").strip()
    if text_value:
        text_effect = request.form.get("text_effect", "none")
        if text_effect not in TEXT_EFFECTS:
            text_effect = "none"
        text_anim = request.form.get("text_anim", "none")
        if text_anim not in TEXT_ANIMATIONS:
            text_anim = "none"
        text_opts = {
            "text": text_value[:120],
            "font_key": request.form.get("font_key", DEFAULT_FONT_KEY),
            "font_size": int(request.form.get("font_size", 48) or 48),
            "color": request.form.get("text_color", "#ffffff"),
            "stroke_color": request.form.get("stroke_color", "#000000"),
            "stroke_width": int(request.form.get("stroke_width", 3) or 3),
            "bold": request.form.get("text_bold") == "1",
            "italic": request.form.get("text_italic") == "1",
            "effect": text_effect,
            "fx_intensity": int(request.form.get("text_fx_intensity", 50) or 50),
            "fx_size": int(request.form.get("text_fx_size", 50) or 50),
            "animation": text_anim,
            "rotation": float(request.form.get("text_rotation", 0) or 0),
            "x": _clamp01(float(request.form.get("text_x", 0.5) or 0.5)),
            "y": _clamp01(float(request.form.get("text_y", 0.85) or 0.85)),
        }

    job_id = uuid.uuid4().hex

    if source_job_id:
        # источник уже скачан через /fetch_youtube — просто находим файл.
        # own_src=False: этот файл может понадобиться ещё раз (пользователь
        # жмёт "Сделать стикер" повторно с другими настройками, или запускает
        # вторую конвертацию параллельно, пока первая ещё не закончилась) —
        # раньше он удалялся сразу после первой же конвертации, и повторная
        # попытка падала с "Исходник не найден". Теперь удаление — только
        # по TTL в фоновой уборке.
        source_job_id = os.path.basename(source_job_id)
        matches = glob.glob(os.path.join(UPLOAD_DIR, f"{source_job_id}_src.*"))
        if not matches:
            return jsonify({"error": "Исходник по этой ссылке не найден (возможно, истёк). Скачай заново."}), 400
        src_path = matches[0]
    elif f and f.filename != "":
        src_path = os.path.join(UPLOAD_DIR, f"{job_id}_src.mp4")
        f.save(src_path)
    else:
        return jsonify({"error": "Файл не выбран и ссылка не указана"}), 400

    params = dict(
        start=start, fit_mode=fit_mode, fps=fps, fit_target=fit_target,
        remove_bg=remove_bg, bg_model=bg_model, auto_loop=auto_loop,
        anchor_x=anchor_x, anchor_y=anchor_y,
        crop_x=crop_x, crop_y=crop_y, crop_w=crop_w, crop_h=crop_h,
        effects=selected_effects, text_opts=text_opts,
        src_path=src_path,
    )

    _set_job(
        job_id, status="queued",
        stage="в очереди — вырежу фон и сконвертирую…" if remove_bg else "в очереди…",
        created=time.time(),
    )
    _executor.submit(_run_job, job_id, params)

    return jsonify({"ok": True, "job_id": job_id}), 202


def _run_job(job_id, params):
    """Выполняется в фоновом потоке пула — тело этой функции раньше было
    прямо внутри обработчика /convert."""
    _set_job(job_id, status="processing")
    try:
        result = _process_conversion(job_id, params)
        _set_job(job_id, status="done", result=result, stage="готово")
    except ConversionError as exc:
        _set_job(job_id, status="error", error=exc.message, detail=exc.detail, stage="ошибка")
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Ошибка фоновой задачи конвертации %s", job_id)
        _set_job(job_id, status="error", error="Внутренняя ошибка сервера", detail=str(exc), stage="ошибка")


def _process_conversion(job_id, params):
    src_path = params["src_path"]
    start = params["start"]
    fit_mode = params["fit_mode"]
    fps = params["fps"]
    fit_target = params["fit_target"]
    remove_bg = params["remove_bg"]
    bg_model = params["bg_model"]
    auto_loop = params["auto_loop"]
    anchor_x = params["anchor_x"]
    anchor_y = params["anchor_y"]
    crop_x = params["crop_x"]
    crop_y = params["crop_y"]
    crop_w = params["crop_w"]
    crop_h = params["crop_h"]
    effects = params["effects"]
    text_opts = params["text_opts"]

    base_path = os.path.join(OUTPUT_DIR, f"{job_id}_base.webm")
    dst_path = os.path.join(OUTPUT_DIR, f"{job_id}_sticker.webm")

    duration = ffprobe_duration(src_path)
    if duration is None:
        raise ConversionError("Не удалось прочитать видео. Проверь, что это корректный .mp4")

    available = max(0.0, duration - start)
    target_len = min(MAX_DURATION, max(0.1, available))

    fade = 0.0
    extract_len = target_len
    if auto_loop:
        fade = min(AUTOLOOP_FADE, target_len * 0.3)
        extract_len = target_len + fade
        if extract_len > available:
            extract_len = available
            target_len = max(0.2, extract_len - fade)
        if target_len <= 0.2:
            auto_loop = False
            fade = 0.0
            extract_len = target_len

    if extract_len <= 0:
        raise ConversionError("Точка начала выходит за пределы длительности видео")

    crf_ladder = [30, 34, 38, 42, 46, 50, 56, 63] if fit_target else [30]
    last_err = ""
    ok = False
    used_crf = crf_ladder[0]
    used_fps = min(30, fps)

    if remove_bg or auto_loop:
        # Покадровый пайплайн: кадры -> (AI-фон) -> (авто-луп кроссфейд) -> сборка в webm
        with tempfile.TemporaryDirectory(prefix="frames_") as frames_dir:
            _set_job(job_id, stage="извлечение кадров…")
            # При удалении фона извлекаем кадры ЦЕЛИКОМ (без обрезки в
            # квадрат) — модели сегментации нужен контекст вокруг объекта.
            # Обрезка по рамке применяется позже, к уже прозрачным кадрам
            # (fit_frames_to_square), поэтому плотная ручная рамка больше не
            # приводит к тому, что фон "не находится" и остаётся сплошным.
            ok, err, used_fps = extract_frames_rgba(
                src_path, start, extract_len, fit_mode, fps, frames_dir,
                anchor_x, anchor_y, crop_x, crop_y, crop_w, crop_h,
                full_frame=remove_bg,
            )
            if not ok:
                last_err = err
            else:
                if remove_bg:
                    _set_job(job_id, stage="вырезаю фон (AI)…")
                    try:
                        remove_bg_from_frames(frames_dir, bg_model)
                        _set_job(job_id, stage="вписываю в кадр…")
                        fit_frames_to_square(
                            frames_dir, fit_mode, anchor_x, anchor_y,
                            crop_x, crop_y, crop_w, crop_h,
                        )
                    except Exception as exc:  # noqa: BLE001
                        ok = False
                        last_err = f"Ошибка rembg: {exc}"
                if ok and auto_loop:
                    _set_job(job_id, stage="склеиваю петлю…")
                    fade_frames = max(1, round(fade * used_fps))
                    blend_loop_frames(frames_dir, fade_frames)
                if ok:
                    _set_job(job_id, stage="кодирую видео…")
                    for crf in crf_ladder:
                        ok, err = encode_frames_to_webm(frames_dir, base_path, used_fps, crf)
                        used_crf = crf
                        if not ok:
                            last_err = err
                            break
                        if not fit_target:
                            break
                        if os.path.getsize(base_path) <= TARGET_SIZE_BYTES:
                            break
    else:
        _set_job(job_id, stage="кодирую видео…")
        for crf in crf_ladder:
            ok, err = run_ffmpeg(
                src_path, base_path, start, extract_len, fit_mode, fps, crf,
                anchor_x, anchor_y, crop_x, crop_y, crop_w, crop_h,
            )
            used_crf = crf
            if not ok:
                last_err = err
                break
            if not fit_target:
                break
            if os.path.getsize(base_path) <= TARGET_SIZE_BYTES:
                break

    if not ok:
        if os.path.isfile(base_path):
            os.remove(base_path)
        raise ConversionError("Ошибка обработки", last_err[-2000:])

    # Финальный проход: эффект + текст (если заданы), поверх готового квадрата.
    _set_job(job_id, stage="накладываю текст/эффект…")
    post_ok, post_err, final_crf = apply_post_pass(
        base_path, dst_path, effects, text_opts, fit_target, used_crf,
        fps=used_fps, duration=target_len,
    )
    try:
        os.remove(base_path)
    except OSError:
        pass

    if not post_ok:
        raise ConversionError("Ошибка наложения текста/эффекта", post_err[-2000:])

    size_bytes = os.path.getsize(dst_path)
    return {
        "ok": True,
        "file": f"{job_id}_sticker.webm",
        "size_bytes": size_bytes,
        "crf_used": final_crf,
        "duration": round(target_len, 2),
        "fps": used_fps,
        "bg_removed": remove_bg,
        "auto_loop": auto_loop,
        "effects": effects,
        "has_text": bool(text_opts),
        "fit_mode": fit_mode,
    }


@app.route("/status/<job_id>")
def job_status(job_id):
    """Опрашивается фронтом раз в ~1с, пока задача не перейдёт в done/error."""
    job = _get_job(os.path.basename(job_id))
    if job is None:
        return jsonify({"error": "Задача не найдена (истекла или сервер перезапускался)"}), 404

    payload = {"status": job.get("status", "queued"), "stage": job.get("stage", "")}
    if job["status"] == "done":
        payload.update(job.get("result") or {})
    elif job["status"] == "error":
        payload["error"] = job.get("error", "Ошибка обработки")
        payload["detail"] = job.get("detail", "")
    return jsonify(payload)


@app.route("/download/<name>")
def download(name):
    name = os.path.basename(name)
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.isfile(path):
        return "Файл не найден", 404
    return send_file(path, mimetype="video/webm", as_attachment=True,
                      download_name="sticker.webm")


@app.route("/preview/<name>")
def preview(name):
    name = os.path.basename(name)
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.isfile(path):
        return "Файл не найден", 404
    return send_file(path, mimetype="video/webm")


if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        print("⚠️  ffmpeg не найден в PATH. Установи его перед запуском (см. README.md).")
    if not CV2_AVAILABLE:
        print(
            "⚠️  OpenCV (пакет cv2) не импортируется — центрирование обрезки по "
            "лицу будет недоступно, остальной функционал (включая авто-поиск "
            "живого момента) работает как обычно. Подробности: "
            f"{CV2_IMPORT_ERROR}\n    Установка: pip install -r requirements.txt "
            f"(на Windows при 'DLL load failed' — поставь Microsoft Visual C++ "
            f"Redistributable x64). Инструкция: {CV2_INSTALL_HELP_URL}"
        )
    # threaded=True — обязательно: иначе встроенный dev-сервер Flask обрабатывает
    # запросы строго по одному, и даже быстрый /status или второй /convert
    # ждёт своей очереди позади текущего запроса.
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, host="0.0.0.0", port=port, threaded=True)
