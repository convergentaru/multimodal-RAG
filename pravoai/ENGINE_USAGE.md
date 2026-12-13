# Запуск локального движка PravoAI

Движок располагается в engine/. Он поддерживает постраничный PDF ingestion, OCR проблемных страниц через Tesseract, SQLite/FTS5 и точное цитирование страниц. Векторная ветка BGE-M3 подключается опционально.

## Установка

Создавайте отдельное окружение, не встраивайте зависимости в Hermes Python:

\`\`\`bash
python3 -m venv .venv
.venv/bin/pip install -r pravoai/requirements-engine.txt
# Optional vector layer only after checking RAM/VRAM:
# .venv/bin/pip install -r pravoai/requirements-vector.txt
.venv/bin/pip install -r pravoai/requirements-mcp.txt
\`\`\`

Для OCR нужны системный Tesseract и языковые данные, включая rus и eng. Проверка:

\`\`\`bash
tesseract --list-langs
\`\`\`

## Раздельные базы

Создавайте отдельный SQLite-файл для каждого корпуса. Не используйте один DB-файл для разных дел:

\`\`\`bash
.venv/bin/python -m pravoai.engine.ingest \\
  --input /путь/к/законам --db /путь/к/pravoai-private/law.sqlite3 --corpus law

.venv/bin/python -m pravoai.engine.ingest \\
  --input /путь/к/материалам_дела --db /путь/к/pravoai-private/case-01.sqlite3 --corpus case-01
\`\`\`

Оригиналы PDF следует хранить отдельно и не изменять. Система сохраняет SHA-256 и создаёт производные записи. База блокирует добавление второго corpus ID.

## Индексация и прогресс

Индексатор выводит JSON-события по каждому файлу и по каждой странице, а затем итоговую сводку страниц по статусам. Ошибки открытия PDF/файла записываются в журнал ingestion_errors. Для остановленных/прерванных заданий повторный запуск пропускает неизменённые документы по SHA-256. --force принудительно переиндексирует выбранные файлы. Одинаковые SHA-256 внутри корпуса помечаются как дубликаты.

## Поиск

Без embedding-модели доступен полнотекстовый поиск:

\`\`\`bash
.venv/bin/python -m pravoai.engine.cli search \\
  --db /путь/к/pravoai-private/law.sqlite3 --corpus law \\
  --question "редакция статьи 159 УК РФ на дату события" --top-k 5
\`\`\`

С локально установленной BGE-M3 и requirements-vector.txt можно добавить --embedding-model /путь/к/модели; результаты объединяются через Reciprocal Rank Fusion. Веса модели не входят в репозиторий.

## Постраничный отчёт

\`\`\`bash
.venv/bin/python -m pravoai.engine.cli status --db /путь/к/law.sqlite3 --corpus law

.venv/bin/python -m pravoai.engine.cli report \\
  --db /путь/к/case-01.sqlite3 --corpus case-01 \\
  --output /путь/к/отчёт-по-страницам.json
\`\`\`

JSON содержит все страницы и отдельный список страниц с OCR_REQUIRED, LOW_QUALITY, FAILED, вместе с качеством и сообщениями об ошибках.

## Значение статусов

- native_text_ok — встроенный текстовый слой страницы прошёл эвристическую проверку;
- ocr_required — нужен OCR (например, он выключен или нет языковых данных);
- ocr_done_review — OCR дал текст, но он не считается проверенным человеком;
- low_quality — текст слишком слабый; требуется визуальная проверка;
- failed — ошибка конкретной страницы.

Ни native_text_ok, ни ocr_done_review не равны ручной верификации. Текущая версия не извлекает структуру таблиц и координаты фрагментов; сложные страницы должны быть дополнительно проверены визуально.

## Подключение к Hermes

См. docs/HERMES_MCP_EXAMPLE.yaml и hermes_skill/SKILL.md. Один MCP-процесс обслуживает ровно один корпус; для LAW и CASE нужны разные DB-файлы, переменные окружения и MCP server entries. Перед правкой ~/.hermes/config.yaml сделайте датированную резервную копию и добавляйте записи под уже существующим mcp_servers:; не перезаписывайте весь конфиг.
