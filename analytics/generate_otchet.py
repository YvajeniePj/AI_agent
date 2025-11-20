#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генератор отчётов (otchet) по результатам грид-прогонов.

Создаёт группу Excel-отчётов в папке analytics/otchet/YYYY-MM-DD_HHMMSS/
с файловой структурой:
  - overall_summary_<datetime>_attempt<attempt>.xlsx    — сводный отчёт (таблица по ТЗ)
  - dialogs/ <dialog_id>.xlsx                           — файл для каждого диалога
  - prompts_catalog_<datetime>.xlsx                     — каталог системных промптов

Источник данных:
  - JSON диалогов из папки analytics/dialogs/<date>/attempt_<N>/*.json
  - prompts/system_prompts.json
  - evaluation/test_dataset.json (для маппинга вопрос->название лекции)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS_DIR = ROOT / "analytics"
DIALOGS_DIR = ANALYTICS_DIR / "dialogs"
PROMPTS_FILE = ROOT / "prompts" / "system_prompts.json"
DATASET_FILE = ROOT / "evaluation" / "test_dataset.json"
OTCHET_ROOT = ANALYTICS_DIR / "otchet"
GRID_LOGS_DIR = ANALYTICS_DIR / "grid_logs"


def _find_latest_attempt() -> Tuple[str, Path]:
    """
    Возвращает (date_key, attempt_dir) для самой свежей попытки по mtime.
    date_key — 'YYYY-MM-DD'
    """
    if not DIALOGS_DIR.exists():
        raise FileNotFoundError(f"Не найдена директория с диалогами: {DIALOGS_DIR}")
    latest: Tuple[float, str, Path] = (-1.0, "", Path())
    for day_dir in sorted(DIALOGS_DIR.iterdir()):
        if not day_dir.is_dir():
            continue
        for attempt_dir in day_dir.glob("attempt_*"):
            if attempt_dir.is_dir():
                mtime = attempt_dir.stat().st_mtime
                if mtime > latest[0]:
                    latest = (mtime, day_dir.name, attempt_dir)
    if latest[0] < 0:
        raise RuntimeError("Не найдены папки попыток в analytics/dialogs")
    return latest[1], latest[2]


def _extract_lecture_mapping(dataset_path: Path) -> Dict[str, str]:
    """
    Строит маппинг: query -> lecture_title (по имени файла .tex)
    """
    mapping: Dict[str, str] = {}
    if not dataset_path.exists():
        return mapping
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data.get("data", []):
        file_name = item.get("file_name", "")
        for qa in item.get("qas", []):
            q = qa.get("query")
            if q:
                mapping[q] = file_name
    return mapping


def _extract_lecture_topic_from_context(rag_context: str) -> Optional[str]:
    """
    Извлекает название фрагмента (раздела) из текста контекста.
    Ищет первый шаблон 'Раздел: <Название>'.
    """
    if not rag_context:
        return None
    m = re.search(r"Раздел:\s*([^\n\r]+)", rag_context)
    if m:
        # Чистим возможные мусорные хвосты
        topic = m.group(1).strip()
        topic = re.sub(r"\s+", " ", topic)
        return topic
    return None


def _model_params(model_name: str) -> Optional[str]:
    """
    Возвращает человекочитаемое количество параметров из имени модели (если возможно).
    """
    known = {
        "phi3:mini": "3.8b",
        "llama3.2:3b": "3b",
        "qwen2.5:7b-instruct": "7b",
        "gemma3:12b": "12b",
    }
    if model_name in known:
        return known[model_name]
    # Общий эвристический парсер вроде "...:7b", "70b", "8x7b" и т.п.
    m = re.search(r"(\d+\s*(?:b|B))", model_name)
    if m:
        return m.group(1).lower().replace(" ", "")
    return None


def _auto_overall_rating(metrics: Dict) -> float:
    """
    Авто-оценка диалога (1..10) на основе имеющихся метрик.
    Приоритет: F1 -> (P/R среднее) -> overall_rating, масштаб 0..100 -> 1..10.
    """
    if not metrics:
        return 0.0
    f1 = metrics.get("f1", None)
    if f1 is None or f1 == 0:
        p = metrics.get("precision", 0.0)
        r = metrics.get("recall", 0.0)
        approx = (p + r) / 2.0 if (p or r) else metrics.get("overall_rating", 0.0)
        return round(max(1.0, min(10.0, approx / 10.0)), 1)
    return round(max(1.0, min(10.0, f1 / 10.0)), 1)


def _build_evaluation_notes(metrics: Dict, prompt_id: str, response: str) -> str:
    """
    Короткие заметки: ключевые метрики и диагностика.
    """
    if not metrics:
        return ""
    f1 = metrics.get("f1", 0.0)
    p = metrics.get("precision", 0.0)
    r = metrics.get("recall", 0.0)
    h = metrics.get("hallucination", 0.0)
    faith = metrics.get("faithfulness", 0.0)
    notes = [f"F1={f1:.1f} P={p:.1f} R={r:.1f} H={h:.1f} F={faith:.1f}"]
    if "socratic" in (prompt_id or ""):
        notes.append("Socratic: F1 может быть 0 при корректном ответе")
    if h >= 50.0:
        notes.append("Высокие галлюцинации")
    if response and len(response) > 2000:
        notes.append("Очень длинный ответ")
    return " | ".join(notes)


def _load_prompts(prompts_path: Path) -> List[Dict]:
    if not prompts_path.exists():
        return []
    with open(prompts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Ожидается список объектов
    items = []
    for item in data if isinstance(data, list) else data.get("prompts", []):
        items.append({
            "system_prompt_id": item.get("system_prompt_id"),
            "system_prompt": item.get("system_prompt"),
            "description": item.get("description"),
            "version": item.get("version"),
        })
    return items


def _write_excel(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Удаляем недопустимые для Excel (openpyxl) управляющие символы
    illegal_re = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")
    def _clean_cell(v):
        if isinstance(v, str):
            return illegal_re.sub("", v)
        return v
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(_clean_cell)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)


def build_reports(target_date: Optional[str], attempt: Optional[int]) -> Path:
    """
    Строит отчёты. Если параметры не заданы — берётся самая свежая попытка.
    """
    if target_date and attempt is not None:
        attempt_dir = DIALOGS_DIR / target_date / f"attempt_{attempt}"
        if not attempt_dir.exists():
            raise FileNotFoundError(f"Не найдена папка попытки: {attempt_dir}")
        date_key = target_date
    else:
        date_key, attempt_dir = _find_latest_attempt()

    # Собираем диалоги
    dialog_files = sorted(attempt_dir.glob("*.json"))
    if not dialog_files:
        raise RuntimeError(f"Нет диалогов в {attempt_dir}")

    # Маппинг вопрос -> название лекции
    lecture_map = _extract_lecture_mapping(DATASET_FILE)

    # Группа-выгрузка
    now_key = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    group_dir = OTCHET_ROOT / now_key
    dialogs_xlsx_dir = group_dir / "dialogs"

    # Сводная таблица
    summary_rows: List[Dict] = []

    for jf in dialog_files:
        with open(jf, "r", encoding="utf-8") as f:
            rec = json.load(f)
        dialog_id = jf.stem
        model_name = rec.get("model")
        prompt_id = rec.get("prompt_id")
        query = rec.get("query", "")
        response = rec.get("response", "")
        rag_context = rec.get("rag_context", "")
        metrics = rec.get("metrics", {})

        # Поля сводного отчёта
        row = {
            "model_name": model_name,
            "model_parameters": _model_params(model_name or ""),
            "lecture_title": lecture_map.get(query, None),
            "lecture_topic": _extract_lecture_topic_from_context(rag_context),
            "system_prompt_id": prompt_id,
            "dialog_id": dialog_id,
            "overall_rating": _auto_overall_rating(metrics),
            "user_rating": None,  # ручная оценка пользователем
            "evaluation_notes": _build_evaluation_notes(metrics, prompt_id, response),
        }
        summary_rows.append(row)

        # Файл диалога (2 строки)
        dialog_df = pd.DataFrame([
            {"turn_number": 1, "role": "user", "content": query, "model_response": None, "rating": None},
            {"turn_number": 2, "role": "assistant", "content": None, "model_response": response, "rating": None},
        ])
        _write_excel(dialog_df, dialogs_xlsx_dir / f"{dialog_id}.xlsx")

    summary_df = pd.DataFrame(summary_rows, columns=[
        "model_name",
        "model_parameters",
        "lecture_title",
        "lecture_topic",
        "system_prompt_id",
        "dialog_id",
        "overall_rating",
        "user_rating",
        "evaluation_notes",
    ])

    # Имя файла сводного отчёта
    # Пытаемся вытащить номер попытки из пути
    attempt_num = None
    m = re.search(r"attempt_(\d+)", str(attempt_dir))
    if m:
        attempt_num = int(m.group(1))
    summary_name = f"overall_summary_{now_key}"
    if attempt_num is not None:
        summary_name += f"_attempt{attempt_num}"
    _write_excel(summary_df, group_dir / f"{summary_name}.xlsx")

    # Каталог промптов
    prompts = _load_prompts(PROMPTS_FILE)
    if prompts:
        prompts_df = pd.DataFrame(prompts, columns=[
            "system_prompt_id", "system_prompt", "description", "version"
        ])
        _write_excel(prompts_df, group_dir / f"prompts_catalog_{now_key}.xlsx")

    print(f"✔ Отчёты сохранены в: {group_dir}")
    return group_dir


def main():
    parser = argparse.ArgumentParser(description="Генерация Excel-отчётов (otchet) по результатам грид-прогона")
    parser.add_argument("--date", type=str, default=None, help="Дата папки с диалогами (YYYY-MM-DD). Если не указана — берётся последняя.")
    parser.add_argument("--attempt", type=int, default=None, help="Номер attempt_N. Если не указан — берётся последний.")
    args = parser.parse_args()

    build_reports(args.date, args.attempt)


if __name__ == "__main__":
    main()


