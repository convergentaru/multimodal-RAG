"""Small Tkinter progress window for long-running local PravoAI ingestion."""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class IngestionWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PravoAI — обработка документов и OCR")
        self.root.geometry("920x690")
        self.root.minsize(760, 560)

        home = Path.home()
        self.input_var = tk.StringVar(value=str(home / "pravoai-private" / "law" / "originals"))
        self.db_var = tk.StringVar(value=str(home / "pravoai-private" / "law" / "law.sqlite3"))
        self.corpus_var = tk.StringVar(value="law")
        self.ocr_lang_var = tk.StringVar(value="rus+eng")
        self.dpi_var = tk.StringVar(value="220")
        self.embedding_var = tk.StringVar(value="")
        self.ocr_var = tk.BooleanVar(value=True)
        self.force_var = tk.BooleanVar(value=False)

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.reader_thread: threading.Thread | None = None
        self.started_at: datetime | None = None
        self.report_path: Path | None = None
        self.file_total = 0
        self.file_done = 0
        self.page_total = 0
        self.page_current = 0
        self.status_counts: dict[str, int] = {}

        self._build_ui()
        self.root.after(120, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(7, weight=1)

        ttk.Label(outer, text="Локальная индексация и распознавание", font=("TkDefaultFont", 15, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        ttk.Label(outer, text="Папка оригиналов").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(outer, textvariable=self.input_var).grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(outer, text="Выбрать…", command=self._choose_input).grid(row=1, column=2, pady=4)

        ttk.Label(outer, text="SQLite-база").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(outer, textvariable=self.db_var).grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        ttk.Button(outer, text="Сохранить в…", command=self._choose_db).grid(row=2, column=2, pady=4)

        ttk.Label(outer, text="Корпус").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(outer, textvariable=self.corpus_var, width=24).grid(row=3, column=1, sticky="w", padx=8, pady=4)
        options = ttk.Frame(outer)
        options.grid(row=3, column=2, sticky="e")
        ttk.Checkbutton(options, text="OCR", variable=self.ocr_var).pack(side="left", padx=4)
        ttk.Checkbutton(options, text="Заново", variable=self.force_var).pack(side="left", padx=4)

        settings = ttk.Frame(outer)
        settings.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        ttk.Label(settings, text="Языки Tesseract").pack(side="left")
        ttk.Entry(settings, textvariable=self.ocr_lang_var, width=12).pack(side="left", padx=(6, 16))
        ttk.Label(settings, text="DPI").pack(side="left")
        ttk.Entry(settings, textvariable=self.dpi_var, width=6).pack(side="left", padx=(6, 16))
        ttk.Label(settings, text="Локальная embedding-модель (необязательно)").pack(side="left")
        ttk.Entry(settings, textvariable=self.embedding_var, width=28).pack(side="left", padx=6, fill="x", expand=True)

        controls = ttk.Frame(outer)
        controls.grid(row=5, column=0, columnspan=3, sticky="ew", pady=10)
        self.start_button = ttk.Button(controls, text="Запустить / продолжить", command=self._start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Остановить без потери готовых страниц", command=self._stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.status_label = ttk.Label(controls, text="Готов к запуску")
        self.status_label.pack(side="right")

        progress = ttk.LabelFrame(outer, text="Прогресс", padding=10)
        progress.grid(row=6, column=0, columnspan=3, sticky="ew")
        progress.columnconfigure(1, weight=1)
        ttk.Label(progress, text="Файлы").grid(row=0, column=0, sticky="w")
        self.files_bar = ttk.Progressbar(progress, maximum=1, mode="determinate")
        self.files_bar.grid(row=0, column=1, sticky="ew", padx=10)
        self.files_label = ttk.Label(progress, text="0 / 0")
        self.files_label.grid(row=0, column=2, sticky="e")
        ttk.Label(progress, text="Страницы текущего PDF").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.pages_bar = ttk.Progressbar(progress, maximum=1, mode="determinate")
        self.pages_bar.grid(row=1, column=1, sticky="ew", padx=10, pady=(8, 0))
        self.pages_label = ttk.Label(progress, text="0 / 0")
        self.pages_label.grid(row=1, column=2, sticky="e", pady=(8, 0))
        self.current_file_label = ttk.Label(progress, text="Документ: —")
        self.current_file_label.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.summary_label = ttk.Label(progress, text="Ожидается: —   Учтено: —   Не учтено: —")
        self.summary_label.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.counts_label = ttk.Label(progress, text="Статусы страниц: —")
        self.counts_label.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        log_frame = ttk.LabelFrame(outer, text="Журнал обработки", padding=8)
        log_frame.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log = tk.Text(log_frame, height=12, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        footer = ttk.Label(outer, text="Результаты сохраняются постранично. При прерывании повторный запуск продолжит с незакрытых страниц.", foreground="#555555")
        footer.grid(row=8, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _choose_input(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.input_var.get() or str(Path.home()))
        if selected:
            self.input_var.set(selected)

    def _choose_db(self) -> None:
        selected = filedialog.asksaveasfilename(
            initialdir=str(Path(self.db_var.get()).expanduser().parent),
            initialfile=Path(self.db_var.get()).name,
            defaultextension=".sqlite3",
            filetypes=[("SQLite database", "*.sqlite3 *.db"), ("All files", "*.*")],
        )
        if selected:
            self.db_var.set(selected)

    def _log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        source = Path(self.input_var.get()).expanduser().resolve()
        db_path = Path(self.db_var.get()).expanduser().resolve()
        corpus = self.corpus_var.get().strip()
        if not source.is_dir():
            messagebox.showerror("Папка не найдена", f"Не найдена папка оригиналов:\n{source}")
            return
        if not corpus or any(char.isspace() for char in corpus):
            messagebox.showerror("Неверный корпус", "Укажите короткий идентификатор без пробелов, например law или case-sasha.")
            return
        try:
            dpi = int(self.dpi_var.get())
            if not 100 <= dpi <= 600:
                raise ValueError
        except ValueError:
            messagebox.showerror("Неверный DPI", "Допустимое значение DPI: от 100 до 600.")
            return

        db_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-u", "-m", "pravoai.engine.ingest",
            "--input", str(source), "--db", str(db_path),
            "--corpus", corpus, "--ocr-lang", self.ocr_lang_var.get().strip() or "rus+eng",
            "--dpi", str(dpi),
        ]
        if not self.ocr_var.get():
            command.append("--no-ocr")
        if self.force_var.get():
            if not messagebox.askyesno(
                "Полная переиндексация",
                "Существующие распознанные страницы и поисковые фрагменты этого документа будут удалены из SQLite и созданы заново. Оригиналы PDF не изменяются. Продолжить?",
            ):
                return
            command.append("--force")
        if self.embedding_var.get().strip():
            command.extend(["--embedding-model", str(Path(self.embedding_var.get()).expanduser())])

        self.started_at = datetime.now()
        self.file_total = self.file_done = self.page_total = self.page_current = 0
        self.status_counts.clear()
        self.files_bar.configure(maximum=1, value=0)
        self.pages_bar.configure(maximum=1, value=0)
        self.files_label.configure(text="0 / ?")
        self.pages_label.configure(text="0 / ?")
        self.summary_label.configure(text="Ожидается: —   Учтено: —   Не учтено: —")
        self.counts_label.configure(text="Статусы страниц: —")
        self.current_file_label.configure(text=f"Документ: {source}")
        self._log("Команда запущена: " + " ".join(command))
        try:
            self.process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"Не удалось запустить процесс: {exc}")
            messagebox.showerror("Ошибка запуска", str(exc))
            return

        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_label.configure(text="Идёт обработка…")

        def reader(proc: subprocess.Popen[str]) -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.events.put(("line", line))
            proc.wait()
            self.events.put(("exit", proc.returncode))

        self.reader_thread = threading.Thread(target=reader, args=(self.process,), daemon=True)
        self.reader_thread.start()

    def _stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.status_label.configure(text="Останавливаю… сохранённые страницы останутся в базе")
            self._log("Запрошена остановка. После перезапуска индексация продолжится с отсутствующих страниц.")
            self.stop_button.configure(state="disabled")

    def _handle_event(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "start":
            self.file_total = int(event.get("files", 0))
            self.files_bar.configure(maximum=max(1, self.file_total), value=0)
            self.files_label.configure(text=f"0 / {self.file_total}")
            self._log(f"Начато: файлов — {self.file_total}; корпус — {event.get('corpus')}")
        elif kind == "page":
            self.page_current = int(event.get("page_no", 0))
            self.page_total = int(event.get("total_pages", 0))
            self.pages_bar.configure(maximum=max(1, self.page_total), value=self.page_current)
            self.pages_label.configure(text=f"{self.page_current} / {self.page_total}")
            filename = str(event.get("file", ""))
            self.current_file_label.configure(text=f"Документ: {filename}")
            status = str(event.get("status", "unknown"))
            self.status_counts[status] = self.status_counts.get(status, 0) + (0 if event.get("skipped") else 1)
            suffix = " (ранее сохранена)" if event.get("skipped") else ""
            if status in {"ocr_required", "low_quality", "failed"}:
                self._log(f"Страница {self.page_current}/{self.page_total}: {filename} — {status}{suffix}")
        elif kind == "file":
            self.file_done = int(event.get("current", self.file_done + 1))
            self.file_total = int(event.get("total", self.file_total))
            self.files_bar.configure(maximum=max(1, self.file_total), value=self.file_done)
            self.files_label.configure(text=f"{self.file_done} / {self.file_total}")
            self._log(f"Файл {self.file_done}/{self.file_total}: {event.get('source')} — {event.get('status')}")
            if event.get("missing_pages"):
                self._log(f"  Не учтены страницы: {event['missing_pages']}")
            if event.get("error"):
                self._log(f"  Ошибка: {event['error']}")
        elif kind == "complete":
            summary = event.get("summary", {})
            self.summary_label.configure(
                text=f"Ожидается: {summary.get('expected_pages', 0)}   Учтено: {summary.get('accounted_pages', 0)}   Не учтено: {summary.get('unaccounted_pages', 0)}"
            )
            counts = summary.get("pages", {})
            self.counts_label.configure(text="Статусы страниц: " + (", ".join(f"{key}: {value}" for key, value in sorted(counts.items())) or "нет записей"))
            self._log("Обработка завершена. Итоговая сводка: " + json.dumps(summary, ensure_ascii=False))
            if event.get("ingestion_errors"):
                self._log(f"Ошибок файлов: {len(event['ingestion_errors'])}")

    def _make_report(self) -> None:
        db_path = Path(self.db_var.get()).expanduser().resolve()
        corpus = self.corpus_var.get().strip()
        report_dir = db_path.parent / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{corpus}-ingestion-report.json"
        command = [
            sys.executable, "-m", "pravoai.engine.cli", "report",
            "--db", str(db_path), "--corpus", corpus, "--output", str(report_path),
        ]
        try:
            result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if result.returncode == 0:
                self.report_path = report_path
                self._log(f"Отчёт сохранён: {report_path}")
                if result.stdout:
                    self._log(result.stdout.strip())
            else:
                self._log("Не удалось сформировать JSON-отчёт: " + (result.stderr or result.stdout).strip())
        except Exception as exc:  # noqa: BLE001
            self._log(f"Ошибка подготовки JSON-отчёта: {exc}")

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "line":
                    line = str(payload).strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        self._log(line)
                    else:
                        self._handle_event(event)
                elif kind == "exit":
                    return_code = int(payload)
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    if return_code == 0:
                        self.status_label.configure(text="Готово")
                        self._make_report()
                    elif return_code < 0:
                        self.status_label.configure(text="Остановлено; можно продолжить")
                    else:
                        self.status_label.configure(text=f"Завершено с ошибкой: {return_code}")
                    self._log(f"Процесс завершён, код: {return_code}")
        except queue.Empty:
            pass
        self.root.after(120, self._poll_events)

    def _close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno("Обработка выполняется", "Остановить процесс? Уже сохранённые страницы останутся в базе."):
                return
            self.process.terminate()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    IngestionWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
