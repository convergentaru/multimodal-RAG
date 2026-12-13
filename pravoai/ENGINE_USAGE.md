# Запуск локального движка PravoAI

Новый движок располагается в pravoai/engine/. Он поддерживает постраничный PDF ingestion, OCR страниц со слабым/отсутствующим текстовым слоем через Tesseract, SQLite/FTS5 и точное цитирование страниц. Векторная ветка BGE-M3 подключается опционально.

## Установка

Создавайте отдельное окружение, не встраивайте зависимости в Hermes Python:

~~~bash
python3 -m venv .venv
.venv/bin/pip install -r pravoai/requirements-engine.txt
# Optional vector layer, after checking RAM/VRAM headroom:
# .venv/bin/pip install -r pravoai/requirements-vector.txt
# MCP SDK is separate:
.venv/bin/pip install -r pravoai/requirements-mcp.txt
~~~

Для OCR нужны системный Tesseract и языковые данные, включая rus и eng. Проверка:

~~~bash
tesseract --list-langs
~~~

## Раздельные базы

Создавайте отдельный SQLite-файл для каждого корпуса. Не используйте один и тот же DB-файл для разных дел:

~~~bash
.venv/bin/python -m pravoai.engine.ingest \
  --input /путь/к/законам --db /путь/к/pravoai/law.sqlite3 --corpus law

.venv/bin/python -m pravoai.engine.ingest \
  --input /путь/к/материалам_дела --db /путь/к/pravoai/case-sasha.sqlite3 --corpus case-sasha
~~~

Оригиналы PDF следует хранить отдельно и не изменять. Система сохраняет SHA-256 и создаёт производные записи.

## Индексация и прогресс

Индексатор выводит JSON-события по каждому файлу и по каждой странице. Каждая страница фиксируется отдельной SQLite-транзакцией до вывода progress-события. Если процесс остановлен, уже сохранённые страницы не теряются.

При повторном запуске неизменённого PDF:
- страницы со статусами native_text_ok, ocr_done_review, verified и low_quality пропускаются;
- страницы без записи, со статусом ocr_required или failed обрабатываются повторно;
- после сохранения очередной страницы работа может безопасно прерваться и продолжиться позднее;
- параметр --force принудительно очищает результаты документа и обрабатывает все страницы заново.

Индексатор выводит ожидаемое количество страниц, обработанные страницы по статусам, число пропусков и проблемные страницы. Команда status показывает expected_pages, accounted_pages и unaccounted_pages. Команда report экспортирует номера отсутствующих страниц, список страниц с низким качеством и ошибки документов. Это позволяет проверять полноту, а не только красивый индикатор прогресса.

Одинаковые SHA-256 внутри корпуса помечаются как дубликаты. База данных не позволит записать в один DB-файл два разных corpus ID.

## Поиск

Без embedding-модели доступен полнотекстовый поиск:

~~~bash
.venv/bin/python -m pravoai.engine.cli search \
  --db /путь/к/pravoai/law.sqlite3 --corpus law \
  --question "редакция статьи 159 УК РФ на дату события" --top-k 5
~~~

С локально установленной BGE-M3 и requirements-vector.txt можно добавить параметр --embedding-model и путь к модели; результаты объединяются через Reciprocal Rank Fusion. Индексация с векторами:

~~~bash
.venv/bin/python -m pravoai.engine.ingest \
  --input /путь/к/законам --db /путь/к/pravoai/law.sqlite3 --corpus law \
  --embedding-model /путь/к/bge-m3-russian-legal
~~~

Состояние и полнота обработки:

~~~bash
.venv/bin/python -m pravoai.engine.cli status --db /путь/к/pravoai/law.sqlite3 --corpus law
~~~

Постраничный отчёт:

~~~bash
.venv/bin/python -m pravoai.engine.cli report \
  --db /путь/к/pravoai/case-sasha.sqlite3 --corpus case-sasha \
  --output /путь/к/отчёт-по-страницам.json
~~~

JSON содержит все страницы, статусы, отсутствующие номера страниц, проблемные страницы с оценками качества и ошибки обработки.

## Значение статусов

- native_text_ok — текстовый слой страницы прошёл эвристическую проверку;
- ocr_required — нужен OCR (например, OCR выключен или нет языковых данных);
- ocr_done_review — OCR дал текст, но он не считается проверенным человеком;
- low_quality — текст слишком слабый; требуется визуальная проверка;
- failed — ошибка конкретной страницы.

Ни native_text_ok, ни ocr_done_review не равны ручной верификации. Текущая версия не извлекает структуру таблиц и координаты фрагментов, а сложные страницы должны быть дополнительно проверены визуально.

## Подключение к Hermes

См. docs/HERMES_MCP_EXAMPLE.yaml и hermes_skill/SKILL.md. Один MCP-процесс обслуживает ровно один корпус; для LAW и CASE нужны разные DB-файлы, переменные окружения и MCP server entries. MCP открывает SQLite в read-only режиме. Перед правкой ~/.hermes/config.yaml сделайте датированную резервную копию и добавляйте записи под уже существующим mcp_servers:; не перезаписывайте весь конфиг.

MCP SDK и sentence-transformers — optional dependencies. Сначала можно пользоваться lexical FTS5, подключая векторную модель только после измерения RAM/VRAM на целевой Ubuntu. Материалы закрытых дел нельзя публиковать, класть в Git или отправлять во внешние модели.
