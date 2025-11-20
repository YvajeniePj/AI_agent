#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Пересчет метрик качества ответов LLM по сохраненным диалогам.

Скрипт читает существующий overall-отчет, подгружает Excel-файлы диалогов
из папки dialogs в папке отчета и рассчитывает метрики:
- BERTScore: семантическое сходство через BERT
- GEval (proxy): семантическая оценка через embeddings
- Factuality (FactScore в упрощенной форме): проверка утверждений на соответствие контексту
- Pedagogical Alignment Score: оценка обучающей ценности через LLM
- Contextual Recall: доля предложений, подтвержденных контекстом

Результат сохраняется в отдельный Excel-файл в той же папке с отчетом.

Для gt_answer и rag_context скрипт пытается найти их в JSON-файлах (если указан
путь к JSON-диалогам), иначе использует пустые значения.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import requests
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import evaluate
from sentence_transformers import SentenceTransformer

# Добавляем корневую директорию проекта в sys.path для импорта rag_system
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Пересчет LLM метрик по сохраненным диалогам')
    parser.add_argument(
        '--otchet-dir',
        default='analytics/otchet/2025-11-11_150307',
        help='Папка с исходным overall отчетом и папкой dialogs'
    )
    parser.add_argument(
        '--json-dialogs-dir',
        default=None,
        help='Опционально: папка с JSON диалогами для получения gt_answer и rag_context. Если не указана, эти поля будут пустыми.'
    )
    parser.add_argument(
        '--summary-path',
        default=None,
        help='Путь к исходному overall_summary_*.xlsx. Если не задан, берется первый найденный в otchet-dir.'
    )
    parser.add_argument(
        '--output-name',
        default='overall_другие метрики.xlsx',
        help='Имя результирующего Excel отчета.'
    )
    parser.add_argument(
        '--bertscore-model',
        default='bert-base-multilingual-cased',
        help='HF модель для расчета BERTScore (по умолчанию: bert-base-multilingual-cased).'
    )
    parser.add_argument(
        '--embedding-model',
        default='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        help='Модель эмбеддингов для GEval, Factuality и ContextualRecall.'
    )
    parser.add_argument(
        '--factuality-threshold',
        type=float,
        default=0.6,
        help='Порог семантической близости утверждения к контексту для Factuality.'
    )
    parser.add_argument(
        '--context-threshold',
        type=float,
        default=0.55,
        help='Порог семантической близости предложения к контексту для Contextual Recall.'
    )
    parser.add_argument(
        '--ollama-url',
        default='http://localhost:11434',
        help='URL Ollama API для Pedagogical Alignment Score.'
    )
    parser.add_argument(
        '--judge-model',
        default='qwen2.5:7b-instruct',
        help='Модель Ollama для оценки педагогической ценности.'
    )
    parser.add_argument(
        '--dataset-path',
        default='evaluation/test_dataset.json',
        help='Путь к test_dataset.json для получения gt_answer.'
    )
    parser.add_argument(
        '--use-rag',
        action='store_true',
        help='Использовать RAG систему для получения rag_context (требует запущенный RAG API или инициализацию RAG системы).'
    )
    parser.add_argument(
        '--save-json-dialogs',
        action='store_true',
        help='Сохранять JSON-файлы диалогов с gt_answer и rag_context в указанную папку json-dialogs-dir.'
    )
    parser.add_argument(
        '--rag-api-url',
        default='http://127.0.0.1:8000',
        help='URL RAG API сервера (если используется --use-rag).'
    )
    parser.add_argument(
        '--rag-timeout',
        type=int,
        default=120,
        help='Таймаут для RAG API запросов в секундах (по умолчанию 120).'
    )
    parser.add_argument(
        '--rag-delay',
        type=float,
        default=0.5,
        help='Задержка между RAG запросами в секундах (по умолчанию 0.5).'
    )
    return parser.parse_args()


def load_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Не найден summary файл: {path}')
    logger.info('Загружаю summary: %s', path)
    return pd.read_excel(path)


def load_dialog_excel(dialogs_dir: Path, dialog_id: str) -> Optional[Dict]:
    """
    Загружает Excel-файл диалога и извлекает query и response.
    """
    dialog_path = dialogs_dir / f'{dialog_id}.xlsx'
    if not dialog_path.exists():
        logger.warning('Excel диалог не найден: %s', dialog_path)
        return None
    try:
        df = pd.read_excel(dialog_path)
        # Ищем строку с role="user" для query (в колонке content)
        user_row = df[df['role'] == 'user']
        query = ''
        if not user_row.empty:
            query = str(user_row.iloc[0].get('content', '') or '').strip()
        
        # Ищем строку с role="assistant" для response (в колонке model_response)
        assistant_row = df[df['role'] == 'assistant']
        response = ''
        if not assistant_row.empty:
            response = str(assistant_row.iloc[0].get('model_response', '') or '').strip()
        
        return {'query': query, 'response': response}
    except Exception as e:
        logger.warning('Ошибка при чтении Excel диалога %s: %s', dialog_path, e)
        return None


def load_test_dataset(dataset_path: Path) -> Dict[str, str]:
    """
    Загружает test_dataset.json и создает маппинг query -> gt_answer.
    """
    mapping: Dict[str, str] = {}
    if not dataset_path.exists():
        logger.warning('test_dataset.json не найден: %s', dataset_path)
        return mapping
    
    try:
        with dataset_path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        
        for lecture in data.get('data', []):
            for qa in lecture.get('qas', []):
                query = qa.get('query', '').strip()
                gt_answer = qa.get('gt_answer', '').strip()
                if query and gt_answer:
                    mapping[query] = gt_answer
        
        logger.info('Загружено %d вопросов из test_dataset.json', len(mapping))
        return mapping
    except Exception as e:
        logger.error('Ошибка загрузки test_dataset.json: %s', e)
        return mapping


def get_rag_context_from_api(rag_api_url: str, query: str, timeout: int = 120) -> str:
    """
    Получает RAG контекст через API.
    """
    try:
        # Используем более длинный таймаут для RAG запросов
        response = requests.post(
            f"{rag_api_url}/ask",
            json={"question": query, "use_rag": True},
            timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
        
        # RAG контекст находится в поле 'sources' - это список словарей с 'content'
        sources = result.get('sources', [])
        if sources:
            # Извлекаем content из каждого источника
            rag_context = "\n".join([
                source.get('content', '') if isinstance(source, dict) else str(source)
                for source in sources
            ])
            return rag_context
        
        # Fallback на другие поля (если есть)
        rag_context = result.get('rag_context', '') or result.get('context', '')
        return rag_context
    except requests.exceptions.Timeout:
        logger.warning(f'Таймаут при получении RAG контекста через API для вопроса "{query[:50]}..." (таймаут: {timeout}с)')
        return ''
    except Exception as e:
        logger.debug(f'Ошибка получения RAG контекста через API для вопроса "{query[:50]}...": {e}')
        return ''


def get_rag_context_direct(query: str) -> str:
    """
    Получает RAG контекст напрямую через RAG систему (если доступна).
    """
    try:
        # Импортируем из корневой директории проекта
        from rag_system import RAGSystem
        rag = RAGSystem()
        # Получаем документы через retriever
        retriever = rag.vectorstore.as_retriever(search_kwargs={"k": 5})
        docs = retriever.get_relevant_documents(query)
        # Объединяем текст документов
        context = "\n".join([doc.page_content for doc in docs])
        return context
    except ImportError as e:
        logger.debug(f'Не удалось импортировать rag_system (это нормально, если используется API): {e}')
        return ''
    except Exception as e:
        logger.debug(f'Ошибка получения RAG контекста напрямую для вопроса "{query[:50]}...": {e}')
        return ''


def load_dialog_json(json_dialogs_dir: Optional[Path], dialog_id: str) -> Optional[Dict]:
    """
    Загружает JSON-файл диалога для получения gt_answer и rag_context.
    """
    if json_dialogs_dir is None:
        return None
    dialog_path = json_dialogs_dir / f'{dialog_id}.json'
    if not dialog_path.exists():
        return None
    try:
        with dialog_path.open('r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.debug('JSON диалог не найден или ошибка чтения: %s', e)
        return None


def save_dialog_json(json_dialogs_dir: Path, dialog_id: str, data: Dict) -> None:
    """
    Сохраняет JSON-файл диалога.
    """
    json_dialogs_dir.mkdir(parents=True, exist_ok=True)
    dialog_path = json_dialogs_dir / f'{dialog_id}.json'
    try:
        with dialog_path.open('w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f'Ошибка сохранения JSON диалога {dialog_id}: {e}')


def normalize_sentence(text: str) -> List[str]:
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) >= 8]


def extract_claims(text: str) -> List[str]:
    """
    Извлекает утверждения из текста (разбиение по предложениям).
    Упрощенная версия - можно улучшить через LLM или более сложные правила.
    """
    if not text:
        return []
    # Разбиваем на предложения
    sentences = normalize_sentence(text)
    # Фильтруем слишком короткие и вопросы
    claims = []
    for sent in sentences:
        sent_clean = sent.strip()
        # Пропускаем вопросы и очень короткие предложения
        if len(sent_clean) < 15 or sent_clean.endswith('?'):
            continue
        # Пропускаем предложения, которые выглядят как вопросы
        if sent_clean.startswith(('Вопрос', 'Вопрос:', 'Q:', '?')):
            continue
        claims.append(sent_clean)
    return claims


def compute_factuality(
    model: SentenceTransformer,
    answer: str,
    context: str,
    threshold: float
) -> float:
    """
    Вычисляет Factuality Score (упрощенный FactScore):
    - Разбивает ответ на утверждения
    - Для каждого утверждения проверяет, подтверждается ли оно контекстом
    - Возвращает долю подтвержденных утверждений
    """
    if not answer or not context:
        return 0.0
    
    claims = extract_claims(answer)
    if not claims:
        return 0.0
    
    # Кодируем утверждения и контекст
    claim_vectors = model.encode(claims, normalize_embeddings=True)
    context_vector = model.encode([context], normalize_embeddings=True)[0]
    
    # Вычисляем семантическое сходство каждого утверждения с контекстом
    similarities = claim_vectors @ context_vector
    
    # Считаем, сколько утверждений подтверждены контекстом
    supported = (similarities >= threshold).sum()
    
    return supported / len(claims) if len(claims) > 0 else 0.0


def compute_pedagogical_alignment(
    ollama_url: str,
    judge_model: str,
    question: str,
    answer: str,
    timeout: int = 30
) -> float:
    """
    Вычисляет Pedagogical Alignment Score через LLM (Ollama).
    Оценивает, насколько ответ помогает студенту понять вопрос.
    """
    if not answer or not question:
        return 0.0
    
    prompt = f"""Оцените по шкале от 0 до 1, насколько следующий ответ помогает студенту понять суть вопроса.

Критерии оценки:
- Включает ли ответ примеры и объяснения?
- Есть ли логическая структура в ответе?
- Побуждает ли ответ к размышлению?
- Помогает ли ответ понять суть вопроса?

Вопрос: {question}

Ответ: {answer}

Оцените от 0.0 до 1.0 (только число, без дополнительного текста):"""

    try:
        response = requests.post(
            f"{ollama_url}/api/generate",
            json={
                "model": judge_model,
                "prompt": prompt,
                "stream": False
            },
            timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
        text = result.get("response", "").strip()
        
        # Извлекаем число из ответа
        # Ищем число от 0.0 до 1.0
        match = re.search(r'\b(0\.\d+|1\.0|1|0)\b', text)
        if match:
            score = float(match.group(1))
            return max(0.0, min(1.0, score))
        else:
            logger.warning(f'Не удалось извлечь оценку из ответа LLM: {text[:100]}')
            return 0.0
    except requests.exceptions.RequestException as e:
        logger.warning(f'Ошибка при вызове Ollama API: {e}')
        return 0.0
    except Exception as e:
        logger.warning(f'Ошибка при вычислении Pedagogical Alignment: {e}')
        return 0.0


def compute_geval_proxy(
    model: SentenceTransformer,
    answer: str,
    reference: str,
    question: str
) -> float:
    """
    Вычисляет GEval proxy - семантическую оценку через embeddings.
    Комбинирует сходство ответа с эталоном и вопросом.
    """
    reference = reference or ''
    question = question or reference
    answer = answer or ''
    if not answer:
        return 0.0
    embeddings = model.encode([answer, reference, question], normalize_embeddings=True)
    ans_vec, ref_vec, q_vec = embeddings
    sim_ref = float(np.dot(ans_vec, ref_vec))  # [-1, 1]
    sim_q = float(np.dot(ans_vec, q_vec))
    sim_ref = (sim_ref + 1.0) / 2.0
    sim_q = (sim_q + 1.0) / 2.0
    score = 0.7 * sim_ref + 0.3 * sim_q
    return max(0.0, min(1.0, score))


def compute_contextual_recall(
    model: SentenceTransformer,
    answer: str,
    context: str,
    threshold: float
) -> float:
    if not answer or not context:
        return 0.0
    sentences = normalize_sentence(answer)
    if not sentences:
        return 0.0
    sentence_vectors = model.encode(sentences, normalize_embeddings=True)
    context_vector = model.encode([context], normalize_embeddings=True)[0]
    similarities = sentence_vectors @ context_vector
    supported = (similarities >= threshold).sum()
    return supported / len(sentences)


def sanitize_text_for_excel(text: str) -> str:
    """
    Удаляет недопустимые для Excel (openpyxl) управляющие символы.
    """
    if not isinstance(text, str):
        return text
    illegal_re = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")
    return illegal_re.sub("", text)


def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Санитизирует все строковые колонки DataFrame перед записью в Excel.
    """
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda v: sanitize_text_for_excel(v) if isinstance(v, str) else v)
    return df


def main():
    args = parse_args()
    otchet_dir = Path(args.otchet_dir)
    excel_dialogs_dir = otchet_dir / 'dialogs'
    json_dialogs_dir = Path(args.json_dialogs_dir) if args.json_dialogs_dir else None
    
    if not excel_dialogs_dir.exists():
        raise FileNotFoundError(f'Папка с Excel-диалогами не найдена: {excel_dialogs_dir}')
    
    if args.summary_path:
        summary_path = Path(args.summary_path)
    else:
        summary_candidates = sorted(otchet_dir.glob('overall_summary_*.xlsx'))
        if not summary_candidates:
            raise FileNotFoundError('В папке отчета не найден overall_summary_*.xlsx')
        summary_path = summary_candidates[0]

    summary_df = load_summary(summary_path)

    embed_model = SentenceTransformer(args.embedding_model)
    logger.info('Модель эмбеддингов загружена: %s', args.embedding_model)

    # Загружаем test_dataset.json для получения gt_answer
    dataset_path = Path(args.dataset_path)
    query_to_gt = load_test_dataset(dataset_path)
    
    # Инициализируем RAG систему, если нужно
    use_rag = args.use_rag
    use_rag_api = False
    if use_rag:
        logger.info('Использование RAG системы для получения rag_context')
        # Проверяем доступность RAG API
        try:
            response = requests.get(f"{args.rag_api_url}/stats", timeout=5)
            if response.status_code == 200:
                logger.info('RAG API доступен: %s', args.rag_api_url)
                use_rag_api = True
            else:
                logger.warning('RAG API недоступен, попробую прямую инициализацию')
        except Exception as e:
            logger.warning('RAG API недоступен (%s), попробую прямую инициализацию', e)

    if json_dialogs_dir:
        logger.info('Используются JSON-диалоги для gt_answer и rag_context: %s', json_dialogs_dir)
    elif use_rag or query_to_gt:
        logger.info('gt_answer и rag_context будут получены из test_dataset.json и RAG системы')
    else:
        logger.warning('JSON-диалоги не указаны и RAG не используется. gt_answer и rag_context будут пустыми. BERTScore, GEval, Factuality и Contextual Recall будут недоступны.')

    records: List[Dict] = []
    berts_pred: List[str] = []
    berts_ref: List[str] = []
    total = len(summary_df)
    processed = 0

    for idx, row in summary_df.iterrows():
        dialog_id = row.get('dialog_id')
        if not dialog_id:
            continue
        
        processed += 1
        if processed % 10 == 0:
            logger.info(f'Обработано {processed}/{total} диалогов...')
        
        # Загружаем Excel-диалог
        excel_dialog = load_dialog_excel(excel_dialogs_dir, dialog_id)
        if not excel_dialog:
            logger.warning('Пропускаю диалог %s: не найден Excel-файл', dialog_id)
            continue

        question = excel_dialog.get('query', '')
        answer = excel_dialog.get('response', '')
        
        # Получаем gt_answer и rag_context
        reference = ''
        context = ''
        
        # Сначала пытаемся загрузить из JSON-диалогов (если указаны)
        if json_dialogs_dir:
            json_dialog = load_dialog_json(json_dialogs_dir, dialog_id)
            if json_dialog:
                reference = json_dialog.get('gt_answer', '')
                context = json_dialog.get('rag_context', '')
        
        # Если нет gt_answer, пытаемся получить из test_dataset.json
        if not reference and question and question in query_to_gt:
            reference = query_to_gt[question]
        
        # Если нет rag_context и используется RAG, получаем его
        if not context and use_rag and question:
            try:
                if use_rag_api:
                    # Пытаемся через API
                    context = get_rag_context_from_api(args.rag_api_url, question, timeout=args.rag_timeout)
                    # Небольшая задержка между запросами, чтобы не перегружать API
                    if processed % 5 == 0:
                        time.sleep(args.rag_delay)
                if not context:
                    # Если API не сработал или не используется, пытаемся напрямую
                    context = get_rag_context_direct(question)
            except Exception as e:
                logger.debug(f'Ошибка получения RAG контекста для {dialog_id}: {e}')
        
        # Сохраняем JSON-диалог, если нужно
        if args.save_json_dialogs:
            # Если json_dialogs_dir не указан, создаем папку рядом с otchet_dir
            save_dir = json_dialogs_dir
            if not save_dir:
                # Создаем папку dialogs рядом с otchet_dir
                save_dir = otchet_dir.parent / 'dialogs' / otchet_dir.name.replace('_', '-')
            
            json_data = {
                "timestamp": int(dialog_id.split('_')[0]) if '_' in dialog_id else 0,
                "model": row.get('model_name', ''),
                "prompt_id": row.get('system_prompt_id', ''),
                "query": question,
                "gt_answer": reference,
                "response": answer,
                "rag_context": context
            }
            save_dialog_json(Path(save_dir), dialog_id, json_data)

        # Вычисляем метрики
        geval_score = compute_geval_proxy(embed_model, answer, reference, question) if reference else 0.0
        
        factuality = compute_factuality(
            embed_model, answer, context, args.factuality_threshold
        ) if context else 0.0
        
        contextual_recall = compute_contextual_recall(
            embed_model, answer, context, args.context_threshold
        ) if context else 0.0
        
        pedagogical_alignment = compute_pedagogical_alignment(
            args.ollama_url, args.judge_model, question, answer
        )
        
        # Обрабатываем пустые ответы: заменяем на пробел для BERTScore
        answer_for_bertscore = answer if answer.strip() else ' '
        reference_for_bertscore = reference if reference.strip() else ' '
        
        # Небольшая задержка для Ollama API, чтобы не перегружать
        if processed % 5 == 0:
            time.sleep(0.5)

        record = {
            'model_name': row.get('model_name'),
            'model_parameters': row.get('model_parameters'),
            'lecture_title': row.get('lecture_title'),
            'lecture_topic': row.get('lecture_topic'),
            'system_prompt_id': row.get('system_prompt_id'),
            'dialog_id': dialog_id,
            'question': question,
            'reference_answer': reference,
            'model_answer': answer,
            'bertscore_f1': None,  # Заполним позже батчем
            'geval_proxy': round(geval_score * 100, 2),
            'factuality': round(factuality * 100, 2),
            'contextual_recall': round(contextual_recall * 100, 2),
            'pedagogical_alignment': round(pedagogical_alignment * 100, 2)
        }
        records.append(record)
        berts_pred.append(answer_for_bertscore)
        berts_ref.append(reference_for_bertscore)

    if not records:
        logger.warning('Не удалось собрать ни одной записи. Завершаю.')
        return

    # Вычисляем BERTScore батчем
    if berts_pred and berts_ref and any(ref.strip() for ref in berts_ref):
        logger.info('Запуск расчета BERTScore (модель: %s)', args.bertscore_model)
        try:
            bert_metric = evaluate.load('bertscore')
            # Пробуем вычислить BERTScore
            logger.info('Вычисляю BERTScore для %d пар ответов...', len(berts_pred))
            bert_scores = bert_metric.compute(
                predictions=berts_pred,
                references=berts_ref,
                lang='ru',
                model_type=args.bertscore_model,
                device='cpu',  # Явно указываем CPU для стабильности
                batch_size=16,  # Уменьшаем batch size для избежания проблем с памятью
            )
            bert_f1 = [round(score * 100, 2) for score in bert_scores.get('f1', [])]
            if len(bert_f1) != len(records):
                logger.warning('Размерность BERTScore не совпала (%d vs %d), заполняю NaN', len(bert_f1), len(records))
                for rec in records:
                    rec['bertscore_f1'] = np.nan
            else:
                logger.info('BERTScore успешно вычислен для всех записей')
                for rec, score in zip(records, bert_f1):
                    rec['bertscore_f1'] = score
        except Exception as e:
            logger.error(f'Ошибка при вычислении BERTScore: {e}', exc_info=True)
            logger.warning('Заполняю BERTScore значениями NaN из-за ошибки')
            for rec in records:
                rec['bertscore_f1'] = np.nan
    else:
        logger.warning('BERTScore пропущен: нет эталонных ответов (gt_answer) или все ответы пустые')
        for rec in records:
            rec['bertscore_f1'] = np.nan

    result_df = pd.DataFrame(records)
    result_df = sanitize_dataframe(result_df)
    output_path = otchet_dir / args.output_name
    result_df.to_excel(output_path, index=False)
    logger.info('Готово. Файл сохранен: %s', output_path)


if __name__ == '__main__':
    main()