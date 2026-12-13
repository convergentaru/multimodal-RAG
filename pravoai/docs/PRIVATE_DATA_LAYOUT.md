# Локальная структура данных PravoAI

Размещайте рабочие данные вне Git checkout, например в $HOME/pravoai-private/.

\`\`\`text
~/pravoai-private/
├── law/
│   ├── originals/
│   ├── law.sqlite3
│   └── reports/
└── cases/
    └── case-01/
        ├── originals/
        ├── case-01.sqlite3
        ├── reports/
        └── review/
\`\`\`

originals/ содержит неизменяемые исходные документы. SQLite, OCR и производные индексы лежат отдельно от Git. Для каждого нового дела создавайте отдельный каталог и отдельную базу. Не переиспользуйте case-01.sqlite3 для другого дела.

Пример обработки общего корпуса:

\`\`\`bash
.venv/bin/python -m pravoai.engine.ingest \\
  --input "$HOME/pravoai-private/law/originals" \\
  --db "$HOME/pravoai-private/law/law.sqlite3" --corpus law
\`\`\`

Пример обработки закрытого дела:

\`\`\`bash
.venv/bin/python -m pravoai.engine.ingest \\
  --input "$HOME/pravoai-private/cases/case-01/originals" \\
  --db "$HOME/pravoai-private/cases/case-01/case-01.sqlite3" --corpus case-01
\`\`\`

Проверяйте место на диске до OCR: рендеринг страниц и журналы могут временно требовать дополнительного пространства. Не публикуйте оригиналы, OCR-тексты, SQLite, скриншоты документов или журналы, содержащие персональные данные.
