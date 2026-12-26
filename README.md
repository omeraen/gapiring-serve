# Gapiring TTS v2

HTTP-сервис для синтеза узбекской речи на CPU с моделью Gapiring Large v2 FP32.
Один запрос возвращает WAV или поток PCM S16LE. Оба формата используют моно, 24 000 Гц и 16 бит на отсчёт.

При первом запуске библиотека Gapiring скачивает [модель](https://huggingface.co/islomov/gapi-uz-gapiring-v2/tree/main/large)
с Hugging Face. Для этого нужен доступ в интернет и около 1,3 ГБ свободного места.
При следующих запусках библиотека использует кеш и может обращаться к Hugging Face для проверки обновлений.
Синтез выполняется локально.

## Docker Compose

```bash
docker compose up --build
```

По умолчанию Compose публикует порт `8000` на всех сетевых интерфейсах хоста. Веса загружаются при запуске контейнера.
Кеш Hugging Face хранится в именованном томе `huggingface_cache`, подключённом к `/var/cache/huggingface`.
Подготавливать каталог `./models` на хосте не требуется.
Команда `docker compose down` останавливает сервис и сохраняет том.

## Локальный запуск

Понадобятся Python 3.11 и uv. Из корня проекта выполните команды в Bash.

```bash
test -x .venv/bin/python || uv venv --python 3.11 .venv
.venv/bin/python -c 'import sys; print(sys.executable, sys.version)'
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --timeout-graceful-shutdown 5
```

Установка пакетов требует доступа к индексу пакетов или заполненного кеша.
Каждый процесс Uvicorn загружает свою копию весов, поэтому оставьте один процесс.
При остановке Uvicorn даёт активным HTTP-запросам до пяти секунд на завершение,
затем отменяет оставшиеся задачи.

При запуске без Docker Gapiring использует кеш Hugging Face текущего пользователя.

## Готовность и справочники

```bash
base=http://127.0.0.1:8000
curl -sS "$base/health"
curl -sS "$base/v1/voices"
curl -sS "$base/v1/capabilities"
```

`GET /health` возвращает `{"status":"ok"}`, пока HTTP-процесс отвечает.
Проверяйте готовность к синтезу по HTTP 200 от `GET /v1/voices`.
При запуске сервис проверяет файлы модели и сверяет список голосов с манифестом.
Во время загрузки модели и прогрева всех голосов запросы к `/v1/*` возвращают 503.
Если загрузка не удалась, проверьте журнал, доступ к Hugging Face и права записи в кеш.
После устранения причины перезапустите процесс.

`GET /v1/voices` возвращает идентификаторы голосов загруженной модели.
Для неизвестного голоса сервер вернёт `422 unknown_voice` и список доступных значений в `error.allowed`.

В `GET /v1/capabilities` перечислены роли, манеры, звуковые теги и параметры аудио.
Для каждой роли массивы `serious` и `hesitant` показывают, при каких манерах разрешён соответствующий флаг.
Каждому голосу доступны 43 базовых сочетания и 9 вариантов с одним флагом.

[Интерактивная документация](http://127.0.0.1:8000/docs) и [OpenAPI](http://127.0.0.1:8000/openapi.json)
генерируются FastAPI.

## Получение речи

Оба POST принимают один JSON-объект в UTF-8 с `Content-Type: application/json`.
Обязательны `text`, `voice`, `role`, `manner`, `serious`, `hesitant` и `normalize`.
Идентификаторы чувствительны к регистру, лишние поля запрещены, флаги принимают только `true` и `false`.

**Скачать WAV** с корректным размером данных и именем `speech.wav`.

```bash
base=http://127.0.0.1:8000
curl --fail --show-error --silent "$base/v1/speech" \
  -H 'Content-Type: application/json' \
  -d '{"text":"Salom! Sizga qanday yordam beray?","voice":"f1","role":"assistant","manner":"warm","serious":false,"hesitant":true,"normalize":"literary"}' \
  -o speech.wav
```

**Воспроизвести поток PCM** по мере поступления через ffplay из FFmpeg.

```bash
set -o pipefail
base=http://127.0.0.1:8000
curl --fail --show-error --silent --no-buffer "$base/v1/speech/stream" \
  -H 'Content-Type: application/json' \
  -d '{"text":"Bugun havo ochiq.","voice":"m1","role":"narrator","manner":"news","serious":true,"hesitant":false,"normalize":"literary"}' \
  | ffplay -nodisp -autoexit -f s16le -sample_rate 24000 -ch_layout mono -i pipe:0
```

Поток `application/octet-stream` содержит 48 000 байт/с без WAV-заголовка и `Content-Length`.
Формат указан в `X-Audio-Format`, `X-Audio-Sample-Rate` и `X-Audio-Channels`.
Первый кадр модели содержит 3 840 байт. Границы сетевых чтений могут отличаться от границ кадров.
При нечётном числе байт сохраните последний байт до следующего чтения.

### Правила выбора параметров

- Для любой роли выберите `manner` из массива `manners` этой роли в ответе `GET /v1/capabilities`. Если пропустить поле или передать `null`, сервер вернёт 422.
- У рассказчика `serious: true` доступен для `article` и `news`. У оператора и обоих ассистентов серьёзная манера задаётся полем `"manner":"serious"` при выключенных флагах.
- Заминки `hesitant: true` разрешены у `assistant` со всеми манерами, кроме `serious`. Одновременно включить оба флага нельзя.
- `literary` раскрывает числа и даты, переводит узбекскую кириллицу в латиницу. `conversational` добавляет разговорные формы. Значение `null` отключает нормализацию. Сам ключ `normalize` обязателен.
- Gapiring поддерживает `[laugh]`, `[pause]`, `[breath]` и `[sigh]`. Остальные теги и управляющие символы обрабатывает сама библиотека. Например, при нормализации она удаляет `[hello]`, а при `"normalize": null` оставляет его в тексте. После подготовки текста вне звуковых тегов нужна хотя бы одна буква или цифра.
- Gapiring делит диалог на фрагменты с порогами 150/240 символов, речь рассказчика — 280/340. Оставшиеся длинные фрагменты сервис разбивает по пробелам. Неделимое слово или число длиннее 240 символов для диалога или 340 для рассказчика даёт 422.

## Ошибки

Каждый ответ содержит `X-Request-ID`. До начала передачи аудио ошибки возвращаются в JSON
с тем же идентификатором и сообщением на английском языке.

```json
{
  "request_id": "req_91bd8a",
  "error": {
    "code": "invalid_combination",
    "field": "serious",
    "message": "For the 'narrator' role, you can enable 'serious' only when 'manner' is 'article' or 'news'.",
    "allowed": [false]
  }
}
```

| HTTP | Код | Действие клиента |
| --- | --- | --- |
| 400 | `invalid_json` | Проверить синтаксис JSON |
| 415 | `unsupported_media_type` | Отправить JSON в UTF-8 |
| 422 | `invalid_request`, `invalid_text`, `unknown_voice`, `invalid_combination` | Исправить поля запроса по подсказкам `field` и `allowed`, если они есть |
| 503 | `model_unavailable` | Дождаться готовности или проверить журнал запуска |
| 500 | `synthesis_failed` | Найти причину в журнале по `request_id` |

HTTP 200 для потока отправляется после получения первого непустого блока.
При последующем сбое сервер обрывает передачу и записывает причину с идентификатором запроса.
Клиент должен считать такой ответ неполным. В PCM никогда не добавляется JSON.

## Настройки и выполнение запросов

По умолчанию используются значения из таблицы. Для переопределения задайте переменные окружения
или создайте `.env` по образцу [.env.example](.env.example). Переменные окружения имеют приоритет.

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `GAPIRING_BUFFER_SIZE` | `4` | Число готовых блоков PCM в буфере запроса |

Размер буфера задаётся положительным целым числом. Оба POST используют общую очередь FIFO без ограничения длины.
Если запросы поступают быстрее, чем модель их обрабатывает, растут время ожидания и расход памяти.
Один обработчик выполняет подготовку текста и синтез в рабочем потоке. При заполнении буфера медленного
клиента генератор ждёт освобождения места, поэтому следующие запросы могут ждать дольше.
Запрос отключившегося клиента удаляется из очереди. При активном синтезе уже начатый вызов
ONNX завершится, после чего генератор остановится. Для WAV весь результат хранится в памяти до отправки.
Для длинных текстов с ограниченным бюджетом памяти используйте поток.

## Тесты

```bash
uv pip install --python .venv/bin/python -r requirements-test.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -qs tests/integration_model.py
```

Первый прогон использует тестовый генератор, штатный нормализатор и временный каталог модели.
Проверки передачи блоков и отключений поднимают Uvicorn на свободном локальном порту.
Отдельный интеграционный прогон на Linux загружает модель через Gapiring так же, как при запуске сервиса,
и сравнивает PCM с аудиоданными WAV для обоих голосов. Он измеряет время до готовности, задержку первого
чтения, отношение времени запроса к длительности аудио (RTF) и пиковую память тестового процесса.

## Исходные материалы и авторство

Используются [Gapiring 0.2.1](https://pypi.org/project/gapiring/0.2.1/),
[официальный runtime](https://huggingface.co/islomov/gapi-uz-gapiring-v2/blob/main/runtime/pocket_onnx.py)
и [модель Gapiring Large v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2).
Версии Gapiring и tokenizers закреплены для совместимости с внутренним модулем `gapiring.engine`
и методом `Tokenizer.encode`.

Код Gapiring распространяется по MIT, веса и голоса — по [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
При распространении материалов и результатов указывайте авторство.

> Gapiring by Gapi (https://gapi.uz), an adaptation of Kyutai Pocket TTS (https://huggingface.co/kyutai/pocket-tts), CC BY 4.0
