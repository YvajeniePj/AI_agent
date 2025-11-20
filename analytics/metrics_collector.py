#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборщик метрик для аналитики диалогов
"""

import json
import sqlite3
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)

class MetricsCollector:
    """Класс для сбора и хранения метрик диалогов"""
    
    def __init__(self, db_path: str = "analytics/metrics.db"):
        """
        Инициализация сборщика метрик
        
        Args:
            db_path: Путь к SQLite базе данных для метрик
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Инициализация базы данных для метрик"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Таблица диалогов
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS dialogs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dialog_id TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    model_name TEXT,
                    prompt_id TEXT,
                    lecture_filter TEXT,
                    total_messages INTEGER DEFAULT 0,
                    avg_response_length INTEGER DEFAULT 0,
                    metadata TEXT
                )
            """)
            
            # Таблица сообщений
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dialog_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    rag_context_length INTEGER DEFAULT 0,
                    response_time_ms INTEGER,
                    FOREIGN KEY (dialog_id) REFERENCES dialogs(dialog_id)
                )
            """)
            
            # Таблица метрик качества
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS quality_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL,
                    dialog_id TEXT NOT NULL,
                    f1 REAL DEFAULT 0.0,
                    precision REAL DEFAULT 0.0,
                    recall REAL DEFAULT 0.0,
                    hallucination REAL DEFAULT 0.0,
                    faithfulness REAL DEFAULT 0.0,
                    context_utilization REAL DEFAULT 0.0,
                    overall_rating REAL DEFAULT 0.0,
                    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dialog_id) REFERENCES dialogs(dialog_id)
                )
            """)
            
            conn.commit()
            conn.close()
            logger.info(f"База данных метрик инициализирована: {self.db_path}")
        except Exception as e:
            logger.error(f"Ошибка инициализации базы данных: {e}")
    
    def track_dialog(self, 
                    dialog_id: str,
                    model_name: str,
                    prompt_id: str,
                    lecture_filter: str = "all",
                    metadata: Optional[Dict] = None):
        """Отслеживание нового диалога"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            metadata_json = json.dumps(metadata) if metadata else None
            
            cursor.execute("""
                INSERT OR REPLACE INTO dialogs 
                (dialog_id, model_name, prompt_id, lecture_filter, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (dialog_id, model_name, prompt_id, lecture_filter, metadata_json))
            
            conn.commit()
            conn.close()
            logger.debug(f"Отслеживание диалога: {dialog_id}")
        except Exception as e:
            logger.error(f"Ошибка отслеживания диалога: {e}")
    
    def track_message(self,
                     dialog_id: str,
                     message_id: str,
                     role: str,
                     content: str,
                     rag_context_length: int = 0,
                     response_time_ms: Optional[int] = None):
        """Отслеживание сообщения"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO messages 
                (dialog_id, message_id, role, content, rag_context_length, response_time_ms)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (dialog_id, message_id, role, content, rag_context_length, response_time_ms))
            
            # Обновляем счетчик сообщений в диалоге
            cursor.execute("""
                UPDATE dialogs 
                SET total_messages = total_messages + 1
                WHERE dialog_id = ?
            """, (dialog_id,))
            
            conn.commit()
            conn.close()
            logger.debug(f"Отслеживание сообщения: {message_id}")
        except Exception as e:
            logger.error(f"Ошибка отслеживания сообщения: {e}")
    
    def track_quality_metrics(self,
                             message_id: str,
                             dialog_id: str,
                             metrics: Dict[str, float]):
        """Отслеживание метрик качества"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO quality_metrics 
                (message_id, dialog_id, f1, precision, recall, hallucination, 
                 faithfulness, context_utilization, overall_rating)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                message_id, dialog_id,
                metrics.get("f1", 0.0),
                metrics.get("precision", 0.0),
                metrics.get("recall", 0.0),
                metrics.get("hallucination", 0.0),
                metrics.get("faithfulness", 0.0),
                metrics.get("context_utilization", 0.0),
                metrics.get("overall_rating", 0.0)
            ))
            
            conn.commit()
            conn.close()
            logger.debug(f"Отслеживание метрик качества: {message_id}")
        except Exception as e:
            logger.error(f"Ошибка отслеживания метрик качества: {e}")
    
    def get_dialog_metrics(self, dialog_id: str) -> Optional[Dict[str, Any]]:
        """Получение метрик для диалога"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Информация о диалоге
            cursor.execute("SELECT * FROM dialogs WHERE dialog_id = ?", (dialog_id,))
            dialog_row = cursor.fetchone()
            
            if not dialog_row:
                return None
            
            # Подсчет сообщений
            cursor.execute("SELECT COUNT(*) FROM messages WHERE dialog_id = ?", (dialog_id,))
            message_count = cursor.fetchone()[0]
            
            # Средние метрики качества для диалога
            cursor.execute("""
                SELECT 
                    AVG(f1) as avg_f1,
                    AVG(precision) as avg_precision,
                    AVG(recall) as avg_recall,
                    AVG(hallucination) as avg_hallucination,
                    AVG(faithfulness) as avg_faithfulness,
                    AVG(context_utilization) as avg_context_utilization,
                    AVG(overall_rating) as avg_rating
                FROM quality_metrics
                WHERE dialog_id = ?
            """, (dialog_id,))
            quality_row = cursor.fetchone()
            
            metrics = {
                "dialog_id": dialog_id,
                "model_name": dialog_row["model_name"],
                "prompt_id": dialog_row["prompt_id"],
                "lecture_filter": dialog_row["lecture_filter"],
                "total_messages": message_count,
                "created_at": dialog_row["created_at"],
                "quality_metrics": dict(quality_row) if quality_row else {}
            }
            
            conn.close()
            return metrics
        except Exception as e:
            logger.error(f"Ошибка получения метрик диалога: {e}")
            return None
    
    def get_aggregated_metrics(self,
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None,
                              model_name: Optional[str] = None,
                              prompt_id: Optional[str] = None) -> Dict[str, Any]:
        """Получение агрегированных метрик"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Базовый запрос
            query = """
                SELECT 
                    COUNT(DISTINCT d.dialog_id) as total_dialogs,
                    COUNT(m.id) as total_messages,
                    COALESCE(AVG(qm.f1), 0) as avg_f1,
                    COALESCE(AVG(qm.precision), 0) as avg_precision,
                    COALESCE(AVG(qm.recall), 0) as avg_recall,
                    COALESCE(AVG(qm.hallucination), 0) as avg_hallucination,
                    COALESCE(AVG(qm.faithfulness), 0) as avg_faithfulness,
                    COALESCE(AVG(qm.context_utilization), 0) as avg_context_utilization,
                    COALESCE(AVG(qm.overall_rating), 0) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE 1=1
            """
            params = []
            
            # Датовые фильтры: корректно считаем в пределах суток
            if start_date and end_date:
                query += " AND DATE(d.created_at) BETWEEN DATE(?) AND DATE(?)"
                params += [start_date, end_date]
            elif start_date:
                query += " AND DATE(d.created_at) = DATE(?)"
                params.append(start_date)
            
            if model_name:
                query += " AND d.model_name = ?"
                params.append(model_name)
            
            if prompt_id:
                query += " AND d.prompt_id = ?"
                params.append(prompt_id)
            
            cursor.execute(query, params)
            row = cursor.fetchone()
            
            conn.close()
            return dict(row) if row else {}
        except Exception as e:
            logger.error(f"Ошибка получения агрегированных метрик: {e}")
            return {}
    
    def get_model_comparison(self) -> Dict[str, Any]:
        """Сравнение метрик по моделям"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    d.model_name,
                    COUNT(DISTINCT d.dialog_id) as dialogs_count,
                    COUNT(m.id) as messages_count,
                    AVG(qm.f1) as avg_f1,
                    AVG(qm.precision) as avg_precision,
                    AVG(qm.recall) as avg_recall,
                    AVG(qm.hallucination) as avg_hallucination,
                    AVG(qm.faithfulness) as avg_faithfulness,
                    AVG(qm.context_utilization) as avg_context_utilization,
                    AVG(qm.overall_rating) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE d.model_name IS NOT NULL AND d.model_name <> 'grid'
                GROUP BY d.model_name
                ORDER BY avg_rating DESC
            """)
            
            results = [dict(row) for row in cursor.fetchall()]
            conn.close()
            return {"models": results}
        except Exception as e:
            logger.error(f"Ошибка сравнения моделей: {e}")
            return {"models": []}
    
    def get_prompt_comparison(self) -> Dict[str, Any]:
        """Сравнение метрик по промптам"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    d.prompt_id,
                    COUNT(DISTINCT d.dialog_id) as dialogs_count,
                    COUNT(m.id) as messages_count,
                    AVG(qm.f1) as avg_f1,
                    AVG(qm.precision) as avg_precision,
                    AVG(qm.recall) as avg_recall,
                    AVG(qm.hallucination) as avg_hallucination,
                    AVG(qm.faithfulness) as avg_faithfulness,
                    AVG(qm.context_utilization) as avg_context_utilization,
                    AVG(qm.overall_rating) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE d.prompt_id IS NOT NULL 
                  AND d.prompt_id NOT IN ('grid','batch','default','education','unknown')
                  AND d.prompt_id LIKE 'educational_%'
                GROUP BY d.prompt_id
                ORDER BY avg_rating DESC
            """)
            
            results = [dict(row) for row in cursor.fetchall()]
            conn.close()
            return {"prompts": results}
        except Exception as e:
            logger.error(f"Ошибка сравнения промптов: {e}")
            return {"prompts": []}

    def list_dialogs(self, limit: int = 100) -> Dict[str, Any]:
        """Список последних диалогов со сводными данными."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute(
                """
                SELECT d.dialog_id, d.created_at, d.model_name, d.prompt_id, d.lecture_filter,
                       COUNT(m.id) as messages_count,
                       COALESCE(AVG(qm.overall_rating), 0) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                GROUP BY d.dialog_id
                ORDER BY d.created_at DESC
                LIMIT ?
                """,
                (limit,)
            )
            rows = [dict(r) for r in cursor.fetchall()]
            conn.close()
            return {"dialogs": rows}
        except Exception as e:
            logger.error(f"Ошибка получения списка диалогов: {e}")
            return {"dialogs": []}

    def get_dialog_with_messages(self, dialog_id: str) -> Dict[str, Any]:
        """Получить диалог вместе с сообщениями и метриками по каждому сообщению."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM dialogs WHERE dialog_id = ?", (dialog_id,))
            drow = cursor.fetchone()
            if not drow:
                return {"error": "dialog_not_found"}

            cursor.execute(
                """
                SELECT m.*, qm.f1, qm.precision, qm.recall, qm.hallucination, qm.faithfulness, qm.context_utilization, qm.overall_rating
                FROM messages m
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE m.dialog_id = ?
                ORDER BY m.timestamp ASC
                """,
                (dialog_id,)
            )
            msgs = [dict(r) for r in cursor.fetchall()]
            conn.close()
            return {"dialog": dict(drow), "messages": msgs}
        except Exception as e:
            logger.error(f"Ошибка получения диалога: {e}")
            return {"error": "internal_error"}
    
    def get_grid_run_metrics(self, dialog_ids: List[str]) -> Dict[str, Any]:
        """Получение метрик для конкретной попытки грида (по списку dialog_id)."""
        try:
            if not dialog_ids:
                return {
                    "total_dialogs": 0,
                    "total_messages": 0,
                    "avg_f1": 0.0,
                    "avg_precision": 0.0,
                    "avg_recall": 0.0,
                    "avg_hallucination": 0.0,
                    "avg_faithfulness": 0.0,
                    "avg_context_utilization": 0.0,
                    "avg_rating": 0.0,
                    "model_comparison": [],
                    "prompt_comparison": []
                }
            
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Создаем плейсхолдеры для IN запроса
            placeholders = ','.join(['?'] * len(dialog_ids))
            
            # Общие метрики для всех диалогов попытки
            query = f"""
                SELECT 
                    COUNT(DISTINCT d.dialog_id) as total_dialogs,
                    COUNT(m.id) as total_messages,
                    COALESCE(AVG(qm.f1), 0) as avg_f1,
                    COALESCE(AVG(qm.precision), 0) as avg_precision,
                    COALESCE(AVG(qm.recall), 0) as avg_recall,
                    COALESCE(AVG(qm.hallucination), 0) as avg_hallucination,
                    COALESCE(AVG(qm.faithfulness), 0) as avg_faithfulness,
                    COALESCE(AVG(qm.context_utilization), 0) as avg_context_utilization,
                    COALESCE(AVG(qm.overall_rating), 0) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE d.dialog_id IN ({placeholders})
            """
            cursor.execute(query, dialog_ids)
            summary_row = cursor.fetchone()
            
            # Сравнение по моделям для этой попытки
            query_models = f"""
                SELECT 
                    d.model_name,
                    COUNT(DISTINCT d.dialog_id) as dialogs_count,
                    COUNT(m.id) as messages_count,
                    AVG(qm.f1) as avg_f1,
                    AVG(qm.precision) as avg_precision,
                    AVG(qm.recall) as avg_recall,
                    AVG(qm.hallucination) as avg_hallucination,
                    AVG(qm.faithfulness) as avg_faithfulness,
                    AVG(qm.context_utilization) as avg_context_utilization,
                    AVG(qm.overall_rating) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE d.dialog_id IN ({placeholders})
                  AND d.model_name IS NOT NULL
                GROUP BY d.model_name
                ORDER BY avg_rating DESC
            """
            cursor.execute(query_models, dialog_ids)
            models_results = [dict(row) for row in cursor.fetchall()]
            
            # Сравнение по промптам для этой попытки
            query_prompts = f"""
                SELECT 
                    d.prompt_id,
                    COUNT(DISTINCT d.dialog_id) as dialogs_count,
                    COUNT(m.id) as messages_count,
                    AVG(qm.f1) as avg_f1,
                    AVG(qm.precision) as avg_precision,
                    AVG(qm.recall) as avg_recall,
                    AVG(qm.hallucination) as avg_hallucination,
                    AVG(qm.faithfulness) as avg_faithfulness,
                    AVG(qm.context_utilization) as avg_context_utilization,
                    AVG(qm.overall_rating) as avg_rating
                FROM dialogs d
                LEFT JOIN messages m ON d.dialog_id = m.dialog_id
                LEFT JOIN quality_metrics qm ON m.message_id = qm.message_id
                WHERE d.dialog_id IN ({placeholders})
                  AND d.prompt_id IS NOT NULL
                GROUP BY d.prompt_id
                ORDER BY avg_rating DESC
            """
            cursor.execute(query_prompts, dialog_ids)
            prompts_results = [dict(row) for row in cursor.fetchall()]
            
            conn.close()
            
            result = dict(summary_row) if summary_row else {}
            result["model_comparison"] = models_results
            result["prompt_comparison"] = prompts_results
            
            return result
        except Exception as e:
            logger.error(f"Ошибка получения метрик попытки грида: {e}")
            return {
                "total_dialogs": 0,
                "total_messages": 0,
                "avg_f1": 0.0,
                "avg_precision": 0.0,
                "avg_recall": 0.0,
                "avg_hallucination": 0.0,
                "avg_faithfulness": 0.0,
                "avg_context_utilization": 0.0,
                "avg_rating": 0.0,
                "model_comparison": [],
                "prompt_comparison": []
            }

