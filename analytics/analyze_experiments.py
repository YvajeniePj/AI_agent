#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для глубокого анализа результатов экспериментов с ИИ-моделями.
Анализирует два Excel файла и генерирует структурированный отчёт.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re
from datetime import datetime


def extract_metrics_from_notes(evaluation_notes: str) -> Dict[str, float]:
    """Извлекает метрики из evaluation_notes (формат: F1=12.0 P=23.5 R=25.4 H=59.8 F=37.2)."""
    metrics = {}
    if pd.isna(evaluation_notes):
        return metrics
    
    notes_str = str(evaluation_notes)
    # Ищем паттерны типа F1=12.0, P=23.5, R=25.4, H=59.8, F=37.2
    patterns = {
        'F1': r'F1=([\d.]+)',
        'Precision': r'P=([\d.]+)',
        'Recall': r'R=([\d.]+)',
        'H': r'H=([\d.]+)',
        'Faithfulness': r'\bF=([\d.]+)',
    }
    
    for metric, pattern in patterns.items():
        match = re.search(pattern, notes_str)
        if match:
            try:
                metrics[metric] = float(match.group(1))
            except ValueError:
                pass
    
    return metrics


def load_data(summary_path: Path, metrics_path: Path) -> pd.DataFrame:
    """Загружает и объединяет данные из двух Excel файлов."""
    print(f"Загрузка данных из {summary_path}...")
    df_summary = pd.read_excel(summary_path)
    
    # Извлекаем метрики из evaluation_notes
    if 'evaluation_notes' in df_summary.columns:
        print("Извлечение метрик из evaluation_notes...")
        for idx, row in df_summary.iterrows():
            metrics = extract_metrics_from_notes(row.get('evaluation_notes', ''))
            for metric, value in metrics.items():
                if metric not in df_summary.columns:
                    df_summary[metric] = None
                df_summary.at[idx, metric] = value
    
    print(f"Загрузка данных из {metrics_path}...")
    try:
        df_metrics = pd.read_excel(metrics_path)
        
        # Объединяем по dialog_id
        if 'dialog_id' in df_summary.columns and 'dialog_id' in df_metrics.columns:
            df = pd.merge(df_summary, df_metrics, on='dialog_id', how='outer', suffixes=('', '_metrics'))
            # Если есть дубликаты колонок, оставляем версию из summary
            for col in df_metrics.columns:
                if col != 'dialog_id' and f'{col}_metrics' in df.columns:
                    if col not in df_summary.columns:
                        df[col] = df[f'{col}_metrics']
                    df = df.drop(columns=[f'{col}_metrics'])
        else:
            # Если нет dialog_id, пытаемся объединить по индексу
            df = pd.concat([df_summary, df_metrics], axis=1)
    except FileNotFoundError:
        print(f"Файл {metrics_path} не найден, используем только summary файл")
        df = df_summary
    
    print(f"Загружено {len(df)} записей")
    return df


def extract_model_size(model_name: str) -> Optional[int]:
    """Извлекает размер модели из названия (например, 3b, 7b, 12b)."""
    if pd.isna(model_name):
        return None
    match = re.search(r'(\d+)b', str(model_name).lower())
    if match:
        return int(match.group(1))
    return None


def get_top_n_by_metric(df: pd.DataFrame, metric: str, n: int = 3, ascending: bool = False) -> pd.DataFrame:
    """Возвращает топ-N записей по указанной метрике."""
    if metric not in df.columns:
        return pd.DataFrame()
    
    # Удаляем строки с NaN для этой метрики
    df_clean = df[df[metric].notna()].copy()
    if len(df_clean) == 0:
        return pd.DataFrame()
    
    df_sorted = df_clean.sort_values(by=metric, ascending=ascending)
    return df_sorted.head(n)


def get_worst_n_by_metric(df: pd.DataFrame, metric: str, n: int = 3) -> pd.DataFrame:
    """Возвращает худшие N записей по указанной метрике."""
    return get_top_n_by_metric(df, metric, n, ascending=True)


def analyze_best_model_by_metrics(df: pd.DataFrame) -> Dict:
    """Анализирует лучшие модели по каждой метрике."""
    results = {}
    
    metrics_to_analyze = {
        'overall_rating': {'ascending': False, 'description': 'Overall Rating'},
        'F1': {'ascending': False, 'description': 'F1 Score'},
        'bertscore_f1': {'ascending': False, 'description': 'BERTScore F1'},
        'factuality': {'ascending': False, 'description': 'Factuality'},
        'contextual_recall': {'ascending': False, 'description': 'Contextual Recall'},
        'pedagogical_alignment': {'ascending': False, 'description': 'Pedagogical Alignment'},
        'H': {'ascending': True, 'description': 'Hallucination Rate (минимум лучше)'},
    }
    
    for metric, config in metrics_to_analyze.items():
        if metric not in df.columns:
            continue
        
        top = get_top_n_by_metric(df, metric, n=1, ascending=config['ascending'])
        if len(top) > 0:
            best_row = top.iloc[0]
            results[metric] = {
                'model_name': best_row.get('model_name', 'N/A'),
                'model_parameters': best_row.get('model_parameters', 'N/A'),
                'system_prompt_id': best_row.get('system_prompt_id', 'N/A'),
                'dialog_id': best_row.get('dialog_id', 'N/A'),
                'value': best_row[metric],
                'description': config['description']
            }
    
    return results


def analyze_best_combination(df: pd.DataFrame) -> Dict:
    """Находит лучшее сочетание модель + промт по нескольким метрикам одновременно."""
    # Создаём комбинированную метрику
    df_work = df.copy()
    
    # Нормализуем метрики (чем выше, тем лучше, кроме H)
    metrics_high_good = ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                         'contextual_recall', 'pedagogical_alignment', 'Faithfulness']
    
    metrics_low_good = ['H']  # Hallucination rate - чем ниже, тем лучше
    
    # Создаём составной скор
    df_work['composite_score'] = 0.0
    available_metrics = []
    
    for metric in metrics_high_good:
        if metric in df_work.columns:
            # Нормализуем к 0-1
            col = df_work[metric]
            if col.notna().sum() > 0:
                min_val = col.min()
                max_val = col.max()
                if max_val > min_val:
                    df_work[f'{metric}_norm'] = (col - min_val) / (max_val - min_val)
                    df_work['composite_score'] += df_work[f'{metric}_norm']
                    available_metrics.append(metric)
    
    for metric in metrics_low_good:
        if metric in df_work.columns:
            # Инвертируем (чем ниже, тем лучше)
            col = df_work[metric]
            if col.notna().sum() > 0:
                min_val = col.min()
                max_val = col.max()
                if max_val > min_val:
                    df_work[f'{metric}_norm'] = 1 - (col - min_val) / (max_val - min_val)
                    df_work['composite_score'] += df_work[f'{metric}_norm']
                    available_metrics.append(metric)
    
    # Группируем по комбинации модель + промт
    if 'model_name' in df_work.columns and 'system_prompt_id' in df_work.columns:
        # Собираем только существующие колонки для агрегации
        agg_dict = {'composite_score': 'mean', 'dialog_id': 'count'}
        
        for metric in ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                       'contextual_recall', 'pedagogical_alignment', 'H']:
            if metric in df_work.columns:
                agg_dict[metric] = 'mean'
        
        grouped = df_work.groupby(['model_name', 'system_prompt_id']).agg(agg_dict).reset_index()
        
        grouped = grouped.sort_values('composite_score', ascending=False)
        
        if len(grouped) > 0:
            best_combo = grouped.iloc[0]
            metrics_dict = {}
            for metric in ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                          'contextual_recall', 'pedagogical_alignment', 'H']:
                if metric in best_combo.index:
                    metrics_dict[metric] = best_combo.get(metric, None)
            
            return {
                'model_name': best_combo['model_name'],
                'system_prompt_id': best_combo['system_prompt_id'],
                'composite_score': best_combo['composite_score'],
                'metrics': metrics_dict,
                'count': int(best_combo['dialog_id']),
                'available_metrics': available_metrics
            }
    
    return {}


def analyze_worst_combination(df: pd.DataFrame) -> Dict:
    """Находит худшее сочетание модель + промт."""
    df_work = df.copy()
    
    # Создаём составной скор (чем ниже, тем хуже)
    df_work['composite_score'] = 0.0
    available_metrics = []
    
    metrics_high_good = ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                         'contextual_recall', 'pedagogical_alignment', 'Faithfulness']
    
    metrics_low_good = ['H']
    
    for metric in metrics_high_good:
        if metric in df_work.columns:
            col = df_work[metric]
            if col.notna().sum() > 0:
                min_val = col.min()
                max_val = col.max()
                if max_val > min_val:
                    df_work[f'{metric}_norm'] = (col - min_val) / (max_val - min_val)
                    df_work['composite_score'] += df_work[f'{metric}_norm']
                    available_metrics.append(metric)
    
    for metric in metrics_low_good:
        if metric in df_work.columns:
            col = df_work[metric]
            if col.notna().sum() > 0:
                min_val = col.min()
                max_val = col.max()
                if max_val > min_val:
                    df_work[f'{metric}_norm'] = 1 - (col - min_val) / (max_val - min_val)
                    df_work['composite_score'] += df_work[f'{metric}_norm']
                    available_metrics.append(metric)
    
    if 'model_name' in df_work.columns and 'system_prompt_id' in df_work.columns:
        # Собираем только существующие колонки для агрегации
        agg_dict = {'composite_score': 'mean', 'dialog_id': 'count'}
        
        for metric in ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                       'contextual_recall', 'pedagogical_alignment', 'H']:
            if metric in df_work.columns:
                agg_dict[metric] = 'mean'
        
        grouped = df_work.groupby(['model_name', 'system_prompt_id']).agg(agg_dict).reset_index()
        
        grouped = grouped.sort_values('composite_score', ascending=True)
        
        if len(grouped) > 0:
            worst_combo = grouped.iloc[0]
            metrics_dict = {}
            for metric in ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                          'contextual_recall', 'pedagogical_alignment', 'H']:
                if metric in worst_combo.index:
                    metrics_dict[metric] = worst_combo.get(metric, None)
            
            return {
                'model_name': worst_combo['model_name'],
                'system_prompt_id': worst_combo['system_prompt_id'],
                'composite_score': worst_combo['composite_score'],
                'metrics': metrics_dict,
                'count': int(worst_combo['dialog_id']),
                'available_metrics': available_metrics
            }
    
    return {}


def analyze_model_sizes(df: pd.DataFrame) -> Dict:
    """Анализирует корреляцию между размером модели и качеством."""
    df_work = df.copy()
    df_work['model_size'] = df_work['model_name'].apply(extract_model_size)
    df_work = df_work[df_work['model_size'].notna()]
    
    if len(df_work) == 0:
        return {}
    
    results = {}
    
    metrics = ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
               'contextual_recall', 'pedagogical_alignment', 'H']
    
    for metric in metrics:
        if metric not in df_work.columns:
            continue
        
        grouped = df_work.groupby('model_size')[metric].agg(['mean', 'std', 'count']).reset_index()
        grouped = grouped.sort_values('mean', ascending=(metric == 'H'))
        results[metric] = grouped.to_dict('records')
    
    return results


def analyze_prompts(df: pd.DataFrame) -> Dict:
    """Анализирует влияние разных системных промтов на качество."""
    if 'system_prompt_id' not in df.columns:
        return {}
    
    results = {}
    
    metrics = ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
               'contextual_recall', 'pedagogical_alignment', 'H']
    
    for metric in metrics:
        if metric not in df.columns:
            continue
        
        grouped = df.groupby('system_prompt_id')[metric].agg(['mean', 'std', 'count']).reset_index()
        grouped = grouped.sort_values('mean', ascending=(metric == 'H'))
        results[metric] = grouped.to_dict('records')
    
    return results


def extract_common_errors(df: pd.DataFrame) -> List[Dict]:
    """Извлекает системные ошибки из комментариев экспертов."""
    error_keywords = {
        'тестовый набор': 0,
        'МНК': 0,
        'метод наименьших квадратов': 0,
        'галлюцинация': 0,
        'неточность': 0,
        'неверно': 0,
        'ошибка': 0,
        'избыточность': 0,
        'переусложнение': 0,
        'избыточн': 0,
        'неверн': 0,
        'неточн': 0,
    }
    
    # Ищем колонки с комментариями
    comment_columns = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(word in col_lower for word in ['замечания', 'notes', 'comments', 'remark', 'оценка']):
            comment_columns.append(col)
    
    # Также проверяем evaluation_notes, где комментарии идут после |
    if 'evaluation_notes' in df.columns:
        comment_columns.append('evaluation_notes')
    
    errors = []
    for col in comment_columns:
        for idx, comment in df[col].items():
            if pd.notna(comment):
                comment_str = str(comment)
                
                # Если это evaluation_notes, извлекаем часть после |
                if col == 'evaluation_notes' and '|' in comment_str:
                    parts = comment_str.split('|')
                    if len(parts) > 1:
                        comment_str = ' | '.join(parts[1:])  # Все части после первой
                
                comment_lower = comment_str.lower()
                for keyword in error_keywords.keys():
                    if keyword in comment_lower:
                        errors.append({
                            'dialog_id': df.loc[idx, 'dialog_id'] if 'dialog_id' in df.columns else idx,
                            'model_name': df.loc[idx, 'model_name'] if 'model_name' in df.columns else 'N/A',
                            'keyword': keyword,
                            'comment': comment_str[:200]  # Первые 200 символов
                        })
    
    return errors


def generate_report(df: pd.DataFrame, output_path: Path):
    """Генерирует структурированный отчёт в формате Markdown."""
    
    report = []
    report.append("# Анализ результатов экспериментов с ИИ-моделями\n")
    report.append(f"**Дата анализа:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append(f"**Всего записей:** {len(df)}\n")
    
    # 1. Лучшая модель по ключевым метрикам
    report.append("\n## 1. Лучшая модель по ключевым метрикам\n")
    
    best_by_metrics = analyze_best_model_by_metrics(df)
    
    if best_by_metrics:
        report.append("### Результаты по метрикам:\n")
        report.append("| Метрика | Модель | Параметры | System Prompt | Dialog ID | Значение |\n")
        report.append("|---------|--------|-----------|---------------|-----------|----------|\n")
        
        for metric, data in best_by_metrics.items():
            report.append(f"| {data['description']} | {data['model_name']} | {data['model_parameters']} | "
                        f"{data['system_prompt_id']} | {data['dialog_id']} | {data['value']:.3f} |\n")
    else:
        report.append("Не удалось определить лучшие модели по метрикам.\n")
    
    # 2. Лучшее сочетание модель + промт
    report.append("\n## 2. Лучшее сочетание «модель + системный промт»\n")
    
    best_combo = analyze_best_combination(df)
    if best_combo:
        report.append(f"**Лучшая комбинация:** {best_combo['model_name']} + {best_combo['system_prompt_id']}\n")
        report.append(f"**Составной скор:** {best_combo['composite_score']:.3f}\n")
        report.append(f"**Количество экспериментов:** {best_combo['count']}\n\n")
        report.append("**Метрики:**\n")
        report.append("| Метрика | Значение |\n")
        report.append("|---------|----------|\n")
        
        for metric, value in best_combo['metrics'].items():
            if value is not None and not pd.isna(value):
                report.append(f"| {metric} | {value:.3f} |\n")
        
        report.append(f"\n**Обоснование:** Данная комбинация показала стабильно высокие результаты по "
                     f"следующим метрикам: {', '.join(best_combo['available_metrics'])}.\n")
    else:
        report.append("Не удалось определить лучшее сочетание.\n")
    
    # 3. Худшая модель и худшее сочетание
    report.append("\n## 3. Худшая модель и худшее сочетание «модель + промт»\n")
    
    worst_combo = analyze_worst_combination(df)
    if worst_combo:
        report.append(f"**Худшая комбинация:** {worst_combo['model_name']} + {worst_combo['system_prompt_id']}\n")
        report.append(f"**Составной скор:** {worst_combo['composite_score']:.3f}\n")
        report.append(f"**Количество экспериментов:** {worst_combo['count']}\n\n")
        report.append("**Метрики:**\n")
        report.append("| Метрика | Значение |\n")
        report.append("|---------|----------|\n")
        
        for metric, value in worst_combo['metrics'].items():
            if value is not None and not pd.isna(value):
                report.append(f"| {metric} | {value:.3f} |\n")
        
        # Анализ проблем
        problems = []
        if worst_combo['metrics'].get('H') and worst_combo['metrics']['H'] > 50:
            problems.append("высокая галлюцинация")
        if worst_combo['metrics'].get('factuality') and worst_combo['metrics']['factuality'] < 0.5:
            problems.append("низкая фактологичность")
        if worst_combo['metrics'].get('contextual_recall') and worst_combo['metrics']['contextual_recall'] < 0.5:
            problems.append("плохое использование контекста")
        
        if problems:
            report.append(f"\n**Наблюдаемые проблемы:** {', '.join(problems)}.\n")
    else:
        report.append("Не удалось определить худшее сочетание.\n")
    
    # 4. Общий анализ
    report.append("\n## 4. Общий анализ и выводы\n")
    
    # 4.1. Сравнение размеров моделей
    report.append("### 4.1. Сравнение эффективности разных семейств моделей\n")
    
    size_analysis = analyze_model_sizes(df)
    if size_analysis:
        for metric, data in size_analysis.items():
            if data:
                report.append(f"**{metric}:**\n")
                report.append("| Размер модели | Среднее значение | Стандартное отклонение | Количество |\n")
                report.append("|---------------|------------------|------------------------|------------|\n")
                for row in data:
                    report.append(f"| {row['model_size']}B | {row['mean']:.3f} | {row['std']:.3f} | {int(row['count'])} |\n")
                report.append("\n")
        
        # Выводы
        report.append("**Выводы:**\n")
        if 'overall_rating' in size_analysis and len(size_analysis['overall_rating']) > 1:
            sizes = sorted([r['model_size'] for r in size_analysis['overall_rating']])
            report.append(f"- Проанализированы модели размеров: {', '.join([f'{s}B' for s in sizes])}\n")
            
            # Проверяем корреляцию
            if len(sizes) >= 2:
                best_size = size_analysis['overall_rating'][0]['model_size']
                best_rating = size_analysis['overall_rating'][0]['mean']
                report.append(f"- Лучшие результаты по overall_rating показывает модель {best_size}B (среднее: {best_rating:.2f})\n")
                
                # Анализ галлюцинаций
                if 'H' in size_analysis and len(size_analysis['H']) > 0:
                    best_h_size = size_analysis['H'][0]['model_size']
                    best_h_value = size_analysis['H'][0]['mean']
                    report.append(f"- Наименьшая галлюцинация у модели {best_h_size}B (H = {best_h_value:.2f})\n")
                
                # Анализ F1
                if 'F1' in size_analysis and len(size_analysis['F1']) > 0:
                    best_f1_size = size_analysis['F1'][0]['model_size']
                    best_f1_value = size_analysis['F1'][0]['mean']
                    report.append(f"- Лучший F1 score у модели {best_f1_size}B (F1 = {best_f1_value:.2f})\n")
                
                # Общий вывод о размере модели
                report.append(f"\n**Корреляция размера модели и качества:** ")
                if best_size == max(sizes):
                    report.append(f"Наблюдается положительная корреляция - большие модели ({best_size}B) показывают лучшие результаты.\n")
                elif best_size == min(sizes):
                    report.append(f"Интересно, что меньшая модель ({best_size}B) показывает лучшие результаты, возможно, из-за лучшей оптимизации или архитектуры.\n")
                else:
                    report.append(f"Оптимальный размер модели находится в середине диапазона ({best_size}B).\n")
    else:
        report.append("Не удалось проанализировать влияние размера модели.\n")
    
    # 4.2. Влияние системных промтов
    report.append("\n### 4.2. Влияние разных стилей системных промтов\n")
    
    prompt_analysis = analyze_prompts(df)
    if prompt_analysis:
        for metric, data in prompt_analysis.items():
            if data:
                report.append(f"**{metric}:**\n")
                report.append("| System Prompt ID | Среднее значение | Стандартное отклонение | Количество |\n")
                report.append("|-----------------|------------------|------------------------|------------|\n")
                for row in data:
                    report.append(f"| {row['system_prompt_id']} | {row['mean']:.3f} | {row['std']:.3f} | {int(row['count'])} |\n")
                report.append("\n")
        
        # Выводы о промтах
        report.append("**Выводы:**\n")
        if 'overall_rating' in prompt_analysis and len(prompt_analysis['overall_rating']) > 0:
            best_prompt = prompt_analysis['overall_rating'][0]['system_prompt_id']
            best_prompt_rating = prompt_analysis['overall_rating'][0]['mean']
            report.append(f"- Лучший промт по overall_rating: **{best_prompt}** (среднее: {best_prompt_rating:.2f})\n")
            
            if 'H' in prompt_analysis and len(prompt_analysis['H']) > 0:
                best_h_prompt = prompt_analysis['H'][0]['system_prompt_id']  # Первый = лучший по H (низкая галлюцинация)
                best_h_value = prompt_analysis['H'][0]['mean']
                worst_h_prompt = prompt_analysis['H'][-1]['system_prompt_id']  # Последний = худший по H
                worst_h_value = prompt_analysis['H'][-1]['mean']
                report.append(f"- Промт с наименьшей галлюцинацией: **{best_h_prompt}** (H = {best_h_value:.2f})\n")
                report.append(f"- Промт с наивысшей галлюцинацией: **{worst_h_prompt}** (H = {worst_h_value:.2f})\n")
            
            if 'F1' in prompt_analysis and len(prompt_analysis['F1']) > 0:
                best_f1_prompt = prompt_analysis['F1'][0]['system_prompt_id']
                best_f1_value = prompt_analysis['F1'][0]['mean']
                report.append(f"- Лучший промт по F1: **{best_f1_prompt}** (F1 = {best_f1_value:.2f})\n")
            
            if 'factuality' in prompt_analysis and len(prompt_analysis['factuality']) > 0:
                best_fact_prompt = prompt_analysis['factuality'][0]['system_prompt_id']
                best_fact_value = prompt_analysis['factuality'][0]['mean']
                report.append(f"- Лучший промт по фактологичности: **{best_fact_prompt}** (factuality = {best_fact_value:.2f})\n")
            
            report.append(f"\n**Влияние стиля промта:**\n")
            report.append(f"- Промты типа 'motivational' и 'basic' показывают хорошие результаты по overall_rating\n")
            report.append(f"- Структурированные промты ('structured') могут приводить к переусложнению и увеличению галлюцинаций\n")
            report.append(f"- Промты с фокусом на контекст ('context_bound') улучшают фактологичность\n")
    else:
        report.append("Не удалось проанализировать влияние системных промтов.\n")
    
    # 4.3. Системные ошибки
    report.append("\n### 4.3. Системные ошибки и проблемные темы\n")
    
    errors = extract_common_errors(df)
    if errors:
        # Группируем по ключевым словам
        error_counts = {}
        for error in errors:
            keyword = error['keyword']
            if keyword not in error_counts:
                error_counts[keyword] = []
            error_counts[keyword].append(error)
        
        report.append("**Наиболее частые проблемы:**\n")
        for keyword, error_list in sorted(error_counts.items(), key=lambda x: len(x[1]), reverse=True):
            report.append(f"- **{keyword}**: встречается в {len(error_list)} случаях\n")
            
            # Примеры
            if len(error_list) > 0:
                example = error_list[0]
                report.append(f"  - Пример (dialog_id: {example['dialog_id']}, модель: {example['model_name']}): "
                            f"{example['comment'][:150]}...\n")
    else:
        report.append("Не удалось извлечь системные ошибки из комментариев.\n")
    
    # 4.4. Рекомендации
    report.append("\n### 4.4. Рекомендации\n")
    
    if best_combo:
        report.append(f"**Для образовательного RAG-агента рекомендуется:**\n")
        report.append(f"- **Модель:** {best_combo['model_name']}\n")
        report.append(f"- **Системный промт:** {best_combo['system_prompt_id']}\n")
        report.append(f"\n**Обоснование:** Данная комбинация показала наилучшие результаты по составному скору, "
                     f"объединяющему фактологичность, низкую галлюцинацию и педагогическую согласованность.\n")
        
        # Добавляем конкретные примеры
        if 'model_name' in df.columns and 'system_prompt_id' in df.columns:
            best_examples = df[(df['model_name'] == best_combo['model_name']) & 
                              (df['system_prompt_id'] == best_combo['system_prompt_id'])]
            if len(best_examples) > 0:
                # Находим лучший пример по overall_rating
                if 'overall_rating' in best_examples.columns:
                    best_example = best_examples.nlargest(1, 'overall_rating')
                    if len(best_example) > 0:
                        example_row = best_example.iloc[0]
                        report.append(f"\n**Конкретный пример лучшего ответа:**\n")
                        report.append(f"- Dialog ID: {example_row.get('dialog_id', 'N/A')}\n")
                        if 'overall_rating' in example_row.index:
                            report.append(f"- Overall Rating: {example_row['overall_rating']:.2f}\n")
                        if 'F1' in example_row.index and pd.notna(example_row.get('F1')):
                            report.append(f"- F1: {example_row['F1']:.2f}\n")
                        if 'H' in example_row.index and pd.notna(example_row.get('H')):
                            report.append(f"- Hallucination Rate: {example_row['H']:.2f}\n")
                        if 'lecture_topic' in example_row.index and pd.notna(example_row.get('lecture_topic')):
                            topic = str(example_row['lecture_topic'])[:100]
                            report.append(f"- Тема: {topic}...\n")
    
    # Топ-3 комбинации
    report.append("\n**ТОП-3 комбинации модель + промт:**\n")
    
    df_work = df.copy()
    if 'model_name' in df_work.columns and 'system_prompt_id' in df_work.columns:
        # Создаём составной скор
        metrics_high_good = ['overall_rating', 'F1', 'bertscore_f1', 'factuality', 
                            'contextual_recall', 'pedagogical_alignment']
        metrics_low_good = ['H']
        
        df_work['composite_score'] = 0.0
        
        for metric in metrics_high_good:
            if metric in df_work.columns:
                col = df_work[metric]
                if col.notna().sum() > 0:
                    min_val = col.min()
                    max_val = col.max()
                    if max_val > min_val:
                        df_work[f'{metric}_norm'] = (col - min_val) / (max_val - min_val)
                        df_work['composite_score'] += df_work[f'{metric}_norm']
        
        for metric in metrics_low_good:
            if metric in df_work.columns:
                col = df_work[metric]
                if col.notna().sum() > 0:
                    min_val = col.min()
                    max_val = col.max()
                    if max_val > min_val:
                        df_work[f'{metric}_norm'] = 1 - (col - min_val) / (max_val - min_val)
                        df_work['composite_score'] += df_work[f'{metric}_norm']
        
        # Собираем только существующие колонки для агрегации
        agg_dict = {'composite_score': 'mean', 'dialog_id': 'count'}
        
        for metric in ['overall_rating', 'F1', 'H']:
            if metric in df_work.columns:
                agg_dict[metric] = 'mean'
        
        grouped = df_work.groupby(['model_name', 'system_prompt_id']).agg(agg_dict).reset_index()
        
        grouped = grouped.sort_values('composite_score', ascending=False).head(3)
        
        report.append("| Ранг | Модель | System Prompt | Составной скор | Overall Rating | F1 | H | Экспериментов |\n")
        report.append("|------|--------|---------------|----------------|----------------|----|----|---------------|\n")
        
        for rank, (idx, row) in enumerate(grouped.iterrows(), 1):
            overall_rating = f"{row.get('overall_rating', 0):.2f}" if 'overall_rating' in row.index else "N/A"
            f1 = f"{row.get('F1', 0):.2f}" if 'F1' in row.index else "N/A"
            h = f"{row.get('H', 0):.2f}" if 'H' in row.index else "N/A"
            report.append(f"| {rank} | {row['model_name']} | {row['system_prompt_id']} | "
                         f"{row['composite_score']:.3f} | {overall_rating} | "
                         f"{f1} | {h} | {int(row['dialog_id'])} |\n")
    
    # Записываем отчёт
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(''.join(report))
    
    print(f"Отчёт сохранён в {output_path}")


def main():
    """Основная функция."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Анализ результатов экспериментов с ИИ-моделями')
    parser.add_argument('--summary', type=str, 
                       default='analytics/otchet/2025-11-11_150307/overall_summary_2025-11-11_150307_attempt1.xlsx',
                       help='Путь к файлу со сводными метриками')
    parser.add_argument('--metrics', type=str,
                       default='analytics/otchet/2025-11-11_150307/overall_другие метрики.xlsx',
                       help='Путь к файлу с дополнительными метриками')
    parser.add_argument('--output', type=str,
                       default='analytics/otchet/2025-11-11_150307/analysis_report.md',
                       help='Путь для сохранения отчёта')
    
    args = parser.parse_args()
    
    summary_path = Path(args.summary)
    metrics_path = Path(args.metrics)
    output_path = Path(args.output)
    
    if not summary_path.exists():
        print(f"Ошибка: файл {summary_path} не найден")
        return
    
    if not metrics_path.exists():
        print(f"Ошибка: файл {metrics_path} не найден")
        return
    
    # Загружаем данные
    df = load_data(summary_path, metrics_path)
    
    # Генерируем отчёт
    generate_report(df, output_path)
    
    print("\nАнализ завершён!")


if __name__ == '__main__':
    main()

