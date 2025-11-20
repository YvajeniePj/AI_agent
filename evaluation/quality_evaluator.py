#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль оценки качества ответов с использованием RAGChecker
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List, Tuple
import re
import requests
from pathlib import Path
from datetime import datetime
import numpy as np

try:
    from ragchecker import RAGChecker
    from ragchecker.container import RAGResults, RAGResult, RetrievedDoc
    RAGCHECKER_AVAILABLE = True
except ImportError:
    RAGCHECKER_AVAILABLE = False
    logging.warning("RAGChecker не установлен. Оценка качества будет недоступна.")

# Семантическая оценка
try:
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    logging.warning("sentence-transformers не установлен. Семантическая оценка будет недоступна.")

# NER для извлечения фактов
try:
    import spacy
    from spacy import displacy
    NER_AVAILABLE = True
except ImportError:
    NER_AVAILABLE = False
    logging.warning("spacy не установлен. NER будет недоступен.")

logger = logging.getLogger(__name__)

class QualityEvaluator:
    """Класс для оценки качества ответов модели"""
    
    def __init__(self, 
                 extractor_model: str = "ollama/gemma3:12b",
                 checker_model: str = "ollama/gemma3:12b",
                 batch_size_extractor: int = 2,
                 batch_size_checker: int = 2,
                 use_semantic: bool = True,
                 semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Инициализация оценщика качества
        
        Args:
            extractor_model: Модель для извлечения фактов
            checker_model: Модель для проверки
            batch_size_extractor: Размер батча для extractor
            batch_size_checker: Размер батча для checker
            use_semantic: Использовать семантическую оценку
            semantic_model: Модель для семантической оценки (sentence-transformers)
        """
        self.extractor_model = extractor_model
        self.checker_model = checker_model
        self.batch_size_extractor = batch_size_extractor
        self.batch_size_checker = batch_size_checker
        self.use_semantic = use_semantic
        
        # Инициализация RAGChecker
        if RAGCHECKER_AVAILABLE:
            try:
                self.checker = RAGChecker(
                    extractor_name=extractor_model,
                    checker_name=checker_model,
                    batch_size_extractor=batch_size_extractor,
                    batch_size_checker=batch_size_checker
                )
                logger.info(f"RAGChecker инициализирован: extractor={extractor_model}, checker={checker_model}")
            except Exception as e:
                logger.error(f"Ошибка инициализации RAGChecker: {e}")
                self.checker = None
        else:
            self.checker = None
            logger.warning("RAGChecker недоступен")
        
        # Инициализация семантической модели
        self.semantic_model = None
        if use_semantic and SEMANTIC_AVAILABLE:
            try:
                self.semantic_model = SentenceTransformer(semantic_model)
                logger.info(f"Семантическая модель загружена: {semantic_model}")
            except Exception as e:
                logger.error(f"Ошибка загрузки семантической модели: {e}")
                self.semantic_model = None
        
        # Инициализация NER
        self.nlp = None
        if NER_AVAILABLE:
            try:
                # Пытаемся загрузить русскую модель
                try:
                    self.nlp = spacy.load("ru_core_news_sm")
                    logger.info("NER модель загружена: ru_core_news_sm")
                except (OSError, IOError) as e:
                    # Если русская модель не установлена, используем английскую
                    try:
                        self.nlp = spacy.load("en_core_web_sm")
                        logger.warning("Русская модель spacy не найдена, используется английская")
                    except (OSError, IOError):
                        logger.warning(f"spacy модели не найдены. NER будет недоступен. Ошибка: {e}")
                        self.nlp = None
            except Exception as e:
                logger.error(f"Ошибка загрузки NER модели: {e}")
                self.nlp = None
    
    def _clean_text(self, text: str) -> str:
        """Очистка текста от LaTeX команд и лишних символов, которые могут влиять на оценку."""
        if not text:
            return text
        
        # Удаляем LaTeX команды \item (с возможными пробелами и переносами)
        text = re.sub(r'\\item\s*', '', text)
        # Удаляем двойные обратные слэши перед item
        text = re.sub(r'\\\\item\s*', '', text)
        # Заменяем литеральные \n на пробелы (но сохраняем реальные переносы строк)
        # Сначала заменяем экранированные последовательности
        text = text.replace('\\n', ' ')
        text = text.replace('\\t', ' ')
        # Удаляем множественные пробелы
        text = re.sub(r'\s+', ' ', text)
        # Удаляем пробелы в начале и конце
        text = text.strip()
        
        return text
    
    def _extract_key_facts(self, text: str) -> List[Dict[str, Any]]:
        """
        Извлечение ключевых фактов из текста с использованием NER и простого анализа.
        
        Returns:
            List[Dict] с фактами: {"text": str, "entities": List[str], "type": str}
        """
        if not text:
            return []
        
        facts = []
        
        # Разбиваем на предложения
        sentences = re.split(r'[.!?]\s+', text)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            
            fact = {
                "text": sentence,
                "entities": [],
                "type": "statement"
            }
            
            # Используем NER для извлечения сущностей
            if self.nlp:
                try:
                    doc = self.nlp(sentence)
                    entities = []
                    for ent in doc.ents:
                        entities.append({
                            "text": ent.text,
                            "label": ent.label_,
                            "start": ent.start_char,
                            "end": ent.end_char
                        })
                    fact["entities"] = entities
                except Exception as e:
                    logger.debug(f"Ошибка NER для предложения: {e}")
            
            # Определяем тип факта по ключевым словам
            lower_sentence = sentence.lower()
            if any(word in lower_sentence for word in ["определение", "это", "называется", "означает"]):
                fact["type"] = "definition"
            elif any(word in lower_sentence for word in ["включает", "состоит", "делится", "типы"]):
                fact["type"] = "classification"
            elif any(word in lower_sentence for word in ["метод", "алгоритм", "подход"]):
                fact["type"] = "method"
            
            facts.append(fact)
        
        return facts
    
    def _semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Вычисление семантической схожести между двумя текстами.
        
        Returns:
            float: схожесть от 0 до 1
        """
        if not self.semantic_model or not text1 or not text2:
            return 0.0
        
        try:
            # Получаем embeddings
            embeddings = self.semantic_model.encode([text1, text2], convert_to_numpy=True)
            
            # Вычисляем косинусное сходство
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            # Нормализуем от -1..1 к 0..1
            similarity = (similarity + 1) / 2
            
            return float(similarity)
        except Exception as e:
            logger.error(f"Ошибка вычисления семантической схожести: {e}")
            return 0.0
    
    def _compare_facts(self, facts1: List[Dict[str, Any]], facts2: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Сравнение двух списков фактов.
        
        Returns:
            Dict с метриками: {"matched_facts": int, "similarity": float, "coverage": float}
        """
        if not facts1 or not facts2:
            return {"matched_facts": 0, "similarity": 0.0, "coverage": 0.0}
        
        matched = 0
        total_similarity = 0.0
        
        for fact1 in facts1:
            best_similarity = 0.0
            for fact2 in facts2:
                # Сравниваем тексты фактов
                similarity = self._semantic_similarity(fact1["text"], fact2["text"])
                if similarity > best_similarity:
                    best_similarity = similarity
            
            if best_similarity > 0.7:  # Порог совпадения
                matched += 1
            total_similarity += best_similarity
        
        avg_similarity = total_similarity / len(facts1) if facts1 else 0.0
        coverage = matched / len(facts1) if facts1 else 0.0
        
        return {
            "matched_facts": matched,
            "similarity": avg_similarity,
            "coverage": coverage
        }
    
    def _maybe_translate_to_english(self, text: str) -> str:
        """Перевод на английский, если обнаружена кириллица (для лучшей работы RAGChecker)."""
        try:
            if not text or not re.search(r"[А-Яа-я]", text):
                return text
            payload = {
                "model": "gemma3:12b",
                "prompt": f"Translate the following Russian text to English. Output only the translation, no explanations.\n\n{text}",
                "stream": False
            }
            resp = requests.post("http://127.0.0.1:11434/api/generate", json=payload, timeout=60)
            if resp.ok:
                data = resp.json()
                return data.get("response", text)
        except Exception:
            pass
        return text

    def evaluate_response(self,
                         query: str,
                         response: str,
                         rag_context: str,
                         gt_answer: Optional[str] = None,
                         retrieved_docs: Optional[List[Dict[str, str]]] = None,
                         auto_translate: bool = False) -> Dict[str, Any]:
        """
        Оценка качества ответа
        
        Args:
            query: Вопрос пользователя
            response: Ответ модели
            rag_context: Контекст из RAG
            gt_answer: Эталонный ответ (опционально)
            retrieved_docs: Список извлеченных документов
            
        Returns:
            Dict с метриками оценки
        """
        if not self.checker:
            return {
                "error": "RAGChecker не инициализирован",
                "available": False
            }
        
        try:
            # Очищаем текст от LaTeX команд и лишних символов перед оценкой
            rag_context = self._clean_text(rag_context)
            response = self._clean_text(response)
            if gt_answer:
                gt_answer = self._clean_text(gt_answer)
            
            # Переводим на английский при необходимости (улучшает извлечение claims)
            if auto_translate:
                query = self._maybe_translate_to_english(query)
                response = self._maybe_translate_to_english(response)
                rag_context = self._maybe_translate_to_english(rag_context)
                if gt_answer:
                    gt_answer = self._maybe_translate_to_english(gt_answer)

            # Формируем retrieved context
            if retrieved_docs:
                retrieved_context = [
                    RetrievedDoc(doc_id=doc.get("doc_id", "unknown"), text=doc.get("text", ""))
                    for doc in retrieved_docs
                ]
            elif rag_context:
                retrieved_context = [
                    RetrievedDoc(doc_id="rag_context", text=rag_context)
                ]
            else:
                retrieved_context = []
            
            # Создаем результат для оценки
            result = RAGResult(
                query_id=str(datetime.now().timestamp()),
                query=query,
                gt_answer=gt_answer or "",
                response=response,
                retrieved_context=retrieved_context
            )
            
            # Оценка через RAGChecker
            rag_results = RAGResults(results=[result])
            report = self.checker.evaluate(rag_results)
            
            # Извлекаем метрики из RAGChecker
            metrics = self.extract_metrics(report, result.query_id)
            
            # Добавляем семантическую оценку
            if self.use_semantic and self.semantic_model and gt_answer:
                semantic_metrics = self._compute_semantic_metrics(
                    response, gt_answer, rag_context
                )
                # Объединяем метрики: 40% RAGChecker + 60% семантическая
                metrics = self._combine_metrics(metrics, semantic_metrics)
            
            return {
                "available": True,
                "metrics": metrics,
                "raw_report": report
            }
            
        except Exception as e:
            logger.error(f"Ошибка оценки качества: {e}")
            return {
                "error": str(e),
                "available": False
            }
    
    def extract_metrics(self, report: Dict[str, Any], query_id: str) -> Dict[str, float]:
        """
        Извлечение метрик из отчета RAGChecker
        
        Args:
            report: Отчет от RAGChecker
            query_id: ID запроса
            
        Returns:
            Dict с метриками
        """
        metrics = {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "hallucination": 0.0,
            "faithfulness": 0.0,
            "context_utilization": 0.0,
            "overall_rating": 0.0
        }
        
        def _find_first_number(d: Any, key: str) -> Optional[float]:
            # Рекурсивно ищем первое числовое значение по ключу в глубину
            if isinstance(d, dict):
                if key in d and isinstance(d[key], (int, float)):
                    return float(d[key])
                for v in d.values():
                    val = _find_first_number(v, key)
                    if val is not None:
                        return val
            if isinstance(d, list):
                for v in d:
                    val = _find_first_number(v, key)
                    if val is not None:
                        return val
            return None

        try:
            if isinstance(report, dict):
                # Универсальное извлечение: берём первое найденное числовое значение для каждого ключа
                for k in ["f1", "precision", "recall", "hallucination", "faithfulness", "context_utilization"]:
                    val = _find_first_number(report, k)
                    if val is not None:
                        metrics[k] = float(val)
                # Итоговый рейтинг — берём F1, если есть, иначе среднее по найденным
                if metrics["f1"] > 0:
                    metrics["overall_rating"] = metrics["f1"]
                else:
                    vals = [v for k, v in metrics.items() if k != "overall_rating" and v > 0]
                    metrics["overall_rating"] = sum(vals) / len(vals) if vals else 0.0
        except Exception as e:
            logger.error(f"Ошибка извлечения метрик: {e}")
        
        return metrics
    
    def batch_evaluate(self, 
                      evaluations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Пакетная оценка нескольких ответов
        
        Args:
            evaluations: Список словарей с query, response, rag_context, gt_answer
            
        Returns:
            Dict с агрегированными метриками и детальными результатами
        """
        if not self.checker:
            return {"error": "RAGChecker не инициализирован"}
        
        try:
            results = []
            for eval_data in evaluations:
                result = RAGResult(
                    query_id=eval_data.get("query_id", str(datetime.now().timestamp())),
                    query=eval_data["query"],
                    gt_answer=eval_data.get("gt_answer", ""),
                    response=eval_data["response"],
                    retrieved_context=[
                        RetrievedDoc(
                            doc_id=doc.get("doc_id", "unknown"),
                            text=doc.get("text", "")
                        )
                        for doc in eval_data.get("retrieved_docs", [])
                    ] if eval_data.get("retrieved_docs") else [
                        RetrievedDoc(doc_id="rag_context", text=eval_data.get("rag_context", ""))
                    ]
                )
                results.append(result)
            
            # Оценка всех результатов
            rag_results = RAGResults(results=results)
            report = self.checker.evaluate(rag_results)
            
            # Агрегируем метрики
            aggregated = self._aggregate_metrics(report, results)
            
            return {
                "total_evaluations": len(results),
                "aggregated_metrics": aggregated,
                "detailed_results": report
            }
            
        except Exception as e:
            logger.error(f"Ошибка пакетной оценки: {e}")
            return {"error": str(e)}
    
    def _aggregate_metrics(self, report: Dict[str, Any], results: List[RAGResult]) -> Dict[str, float]:
        """Агрегация метрик для нескольких результатов"""
        metrics_list = []
        
        for result in results:
            query_id = result.query_id
            if isinstance(report.get("results"), dict) and query_id in report["results"]:
                metrics = self.extract_metrics(report, query_id)
                metrics_list.append(metrics)
        
        if not metrics_list:
            return {
                "avg_f1": 0.0,
                "avg_precision": 0.0,
                "avg_recall": 0.0,
                "avg_hallucination": 0.0,
                "avg_faithfulness": 0.0,
                "avg_context_utilization": 0.0
            }
        
        # Вычисляем средние значения
        return {
            "avg_f1": sum(m["f1"] for m in metrics_list) / len(metrics_list),
            "avg_precision": sum(m["precision"] for m in metrics_list) / len(metrics_list),
            "avg_recall": sum(m["recall"] for m in metrics_list) / len(metrics_list),
            "avg_hallucination": sum(m["hallucination"] for m in metrics_list) / len(metrics_list),
            "avg_faithfulness": sum(m["faithfulness"] for m in metrics_list) / len(metrics_list),
            "avg_context_utilization": sum(m["context_utilization"] for m in metrics_list) / len(metrics_list)
        }
    
    def _compute_semantic_metrics(self, response: str, gt_answer: str, rag_context: str) -> Dict[str, float]:
        """
        Вычисление семантических метрик.
        
        Returns:
            Dict с семантическими метриками
        """
        metrics = {
            "semantic_f1": 0.0,
            "semantic_precision": 0.0,
            "semantic_recall": 0.0,
            "semantic_similarity": 0.0,
            "fact_coverage": 0.0
        }
        
        if not response or not gt_answer:
            return metrics
        
        try:
            # Семантическая схожесть между response и gt_answer
            semantic_sim = self._semantic_similarity(response, gt_answer)
            metrics["semantic_similarity"] = semantic_sim
            
            # Извлекаем факты
            response_facts = self._extract_key_facts(response)
            gt_facts = self._extract_key_facts(gt_answer)
            
            if response_facts and gt_facts:
                # Сравниваем факты
                fact_comparison = self._compare_facts(gt_facts, response_facts)
                metrics["fact_coverage"] = fact_comparison["coverage"]
                
                # Вычисляем семантические Precision и Recall
                # Precision: сколько фактов из response есть в gt_answer
                precision_comp = self._compare_facts(response_facts, gt_facts)
                # Recall: сколько фактов из gt_answer есть в response
                recall_comp = self._compare_facts(gt_facts, response_facts)
                
                metrics["semantic_precision"] = precision_comp["coverage"]
                metrics["semantic_recall"] = recall_comp["coverage"]
                
                # F1
                if metrics["semantic_precision"] + metrics["semantic_recall"] > 0:
                    metrics["semantic_f1"] = 2 * (
                        metrics["semantic_precision"] * metrics["semantic_recall"]
                    ) / (metrics["semantic_precision"] + metrics["semantic_recall"])
                else:
                    metrics["semantic_f1"] = 0.0
            
            # Проверка на галлюцинации: response должен быть похож на rag_context
            if rag_context:
                context_similarity = self._semantic_similarity(response, rag_context)
                # Если response сильно отличается от контекста, это галлюцинация
                if context_similarity < 0.3:
                    metrics["hallucination_risk"] = 1.0 - context_similarity
                else:
                    metrics["hallucination_risk"] = 0.0
            
        except Exception as e:
            logger.error(f"Ошибка вычисления семантических метрик: {e}")
        
        return metrics
    
    def _combine_metrics(self, ragchecker_metrics: Dict[str, float], 
                        semantic_metrics: Dict[str, float]) -> Dict[str, float]:
        """
        Объединение метрик RAGChecker и семантических метрик.
        
        Веса: 40% RAGChecker + 60% семантическая оценка
        """
        combined = ragchecker_metrics.copy()
        
        # Объединяем F1
        if semantic_metrics.get("semantic_f1", 0) > 0:
            combined["f1"] = (
                0.4 * ragchecker_metrics.get("f1", 0) +
                0.6 * semantic_metrics.get("semantic_f1", 0)
            )
        
        # Объединяем Precision
        if semantic_metrics.get("semantic_precision", 0) > 0:
            combined["precision"] = (
                0.4 * ragchecker_metrics.get("precision", 0) +
                0.6 * semantic_metrics.get("semantic_precision", 0)
            )
        
        # Объединяем Recall
        if semantic_metrics.get("semantic_recall", 0) > 0:
            combined["recall"] = (
                0.4 * ragchecker_metrics.get("recall", 0) +
                0.6 * semantic_metrics.get("semantic_recall", 0)
            )
        
        # Добавляем семантические метрики
        combined["semantic_similarity"] = semantic_metrics.get("semantic_similarity", 0.0)
        combined["fact_coverage"] = semantic_metrics.get("fact_coverage", 0.0)
        
        # Обновляем hallucination с учетом семантической оценки
        if semantic_metrics.get("hallucination_risk", 0) > 0:
            combined["hallucination"] = max(
                ragchecker_metrics.get("hallucination", 0),
                semantic_metrics.get("hallucination_risk", 0) * 100
            )
        
        # Обновляем overall_rating
        if combined["f1"] > 0:
            combined["overall_rating"] = combined["f1"]
        else:
            vals = [v for k, v in combined.items() 
                   if k not in ["overall_rating", "semantic_similarity", "fact_coverage"] and v > 0]
            combined["overall_rating"] = sum(vals) / len(vals) if vals else 0.0
        
        return combined

