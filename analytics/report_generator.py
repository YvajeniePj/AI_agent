#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генератор отчетов в Excel формате
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Класс для генерации аналитических отчетов"""
    
    def __init__(self, output_dir: str = "analytics/reports"):
        """
        Инициализация генератора отчетов
        
        Args:
            output_dir: Директория для сохранения отчетов
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_daily_report(self, metrics_collector, date: Optional[str] = None) -> str:
        """Генерация ежедневного отчета"""
        if not date:
            date = datetime.now().strftime("%Y-%m-%d")
        
        try:
            # Получаем метрики за день
            metrics = metrics_collector.get_aggregated_metrics(start_date=date, end_date=date)
            
            # Сравнение моделей
            model_comparison = metrics_collector.get_model_comparison()
            
            # Сравнение промптов
            prompt_comparison = metrics_collector.get_prompt_comparison()
            
            # Создаем папку с датой
            date_dir = self.output_dir / date
            date_dir.mkdir(parents=True, exist_ok=True)
            
            # Создаем Excel файл с временем
            time_str = datetime.now().strftime("%H%M%S")
            filename = date_dir / f"report_{time_str}.xlsx"
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Общая статистика
                summary_df = pd.DataFrame([metrics])
                summary_df.to_excel(writer, sheet_name='Общая статистика', index=False)
                
                # Сравнение моделей
                if model_comparison.get("models"):
                    models_df = pd.DataFrame(model_comparison["models"])
                    models_df.to_excel(writer, sheet_name='Сравнение моделей', index=False)
                
                # Сравнение промптов
                if prompt_comparison.get("prompts"):
                    prompts_df = pd.DataFrame(prompt_comparison["prompts"])
                    prompts_df.to_excel(writer, sheet_name='Сравнение промптов', index=False)
            
            logger.info(f"Ежедневный отчет сохранен: {filename}")
            return str(filename)
        except Exception as e:
            logger.error(f"Ошибка генерации ежедневного отчета: {e}")
            return ""
    
    def generate_weekly_report(self, metrics_collector, week_start: Optional[str] = None) -> str:
        """Генерация еженедельного отчета"""
        try:
            from datetime import timedelta
            
            if not week_start:
                week_start = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
            
            week_end = datetime.now().strftime("%Y-%m-%d")
            
            # Метрики за неделю
            metrics = metrics_collector.get_aggregated_metrics(start_date=week_start, end_date=week_end)
            
            # Детальное сравнение
            model_comparison = metrics_collector.get_model_comparison()
            prompt_comparison = metrics_collector.get_prompt_comparison()
            
            # Создаем папку с датой (используем дату окончания недели)
            date_dir = self.output_dir / week_end
            date_dir.mkdir(parents=True, exist_ok=True)
            
            # Создаем Excel файл с временем
            time_str = datetime.now().strftime("%H%M%S")
            filename = date_dir / f"weekly_report_{week_start}_to_{week_end}_{time_str}.xlsx"
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Общая статистика
                summary_df = pd.DataFrame([metrics])
                summary_df.to_excel(writer, sheet_name='Статистика за неделю', index=False)
                
                # Сравнение моделей
                if model_comparison.get("models"):
                    models_df = pd.DataFrame(model_comparison["models"])
                    models_df.to_excel(writer, sheet_name='Сравнение моделей', index=False)
                
                # Сравнение промптов
                if prompt_comparison.get("prompts"):
                    prompts_df = pd.DataFrame(prompt_comparison["prompts"])
                    prompts_df.to_excel(writer, sheet_name='Сравнение промптов', index=False)
            
            logger.info(f"Еженедельный отчет сохранен: {filename}")
            return str(filename)
        except Exception as e:
            logger.error(f"Ошибка генерации еженедельного отчета: {e}")
            return ""
    
    def generate_comparison_report(self, metrics_collector, 
                                  models: Optional[List[str]] = None,
                                  prompts: Optional[List[str]] = None) -> str:
        """Генерация отчета сравнения"""
        try:
            date = datetime.now().strftime("%Y-%m-%d")
            time_str = datetime.now().strftime("%H%M%S")
            
            # Создаем папку с датой
            date_dir = self.output_dir / date
            date_dir.mkdir(parents=True, exist_ok=True)
            
            filename = date_dir / f"comparison_report_{time_str}.xlsx"
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Сравнение моделей
                model_comparison = metrics_collector.get_model_comparison()
                if model_comparison.get("models"):
                    models_df = pd.DataFrame(model_comparison["models"])
                    if models:
                        models_df = models_df[models_df['model_name'].isin(models)]
                    models_df.to_excel(writer, sheet_name='Модели', index=False)
                
                # Сравнение промптов
                prompt_comparison = metrics_collector.get_prompt_comparison()
                if prompt_comparison.get("prompts"):
                    prompts_df = pd.DataFrame(prompt_comparison["prompts"])
                    if prompts:
                        prompts_df = prompts_df[prompts_df['prompt_id'].isin(prompts)]
                    prompts_df.to_excel(writer, sheet_name='Промпты', index=False)
            
            logger.info(f"Отчет сравнения сохранен: {filename}")
            return str(filename)
        except Exception as e:
            logger.error(f"Ошибка генерации отчета сравнения: {e}")
            return ""
    
    def generate_grid_run_report(self, metrics_collector, dialog_ids: List[str], 
                                 date_str: str, attempt_num: int) -> str:
        """Генерация отчета для конкретной попытки грида."""
        try:
            # Получаем метрики только для этой попытки
            metrics = metrics_collector.get_grid_run_metrics(dialog_ids)
            
            # Создаем папку с датой и номером попытки
            date_dir = self.output_dir / date_str / f"attempt_{attempt_num}"
            date_dir.mkdir(parents=True, exist_ok=True)
            
            # Создаем Excel файл с временем
            time_str = datetime.now().strftime("%H%M%S")
            filename = date_dir / f"grid_report_{time_str}.xlsx"
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Общая статистика попытки
                summary_data = {
                    "Попытка": attempt_num,
                    "Дата": date_str,
                    "Время": time_str,
                    "Всего диалогов": metrics.get("total_dialogs", 0),
                    "Всего сообщений": metrics.get("total_messages", 0),
                    "Средний F1": round(metrics.get("avg_f1", 0.0), 2),
                    "Средняя Precision": round(metrics.get("avg_precision", 0.0), 2),
                    "Средняя Recall": round(metrics.get("avg_recall", 0.0), 2),
                    "Средняя Hallucination": round(metrics.get("avg_hallucination", 0.0), 2),
                    "Средняя Faithfulness": round(metrics.get("avg_faithfulness", 0.0), 2),
                    "Средняя Context Utilization": round(metrics.get("avg_context_utilization", 0.0), 2),
                    "Средний рейтинг": round(metrics.get("avg_rating", 0.0), 2)
                }
                summary_df = pd.DataFrame([summary_data])
                summary_df.to_excel(writer, sheet_name='Общая статистика', index=False)
                
                # Сравнение моделей для этой попытки
                if metrics.get("model_comparison"):
                    models_df = pd.DataFrame(metrics["model_comparison"])
                    models_df.to_excel(writer, sheet_name='Сравнение моделей', index=False)
                
                # Сравнение промптов для этой попытки
                if metrics.get("prompt_comparison"):
                    prompts_df = pd.DataFrame(metrics["prompt_comparison"])
                    prompts_df.to_excel(writer, sheet_name='Сравнение промптов', index=False)
            
            logger.info(f"Отчет попытки грида сохранен: {filename}")
            return str(filename)
        except Exception as e:
            logger.error(f"Ошибка генерации отчета попытки грида: {e}")
            return ""

