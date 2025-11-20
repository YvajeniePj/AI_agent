#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для проверки вопросов в датасете на наличие прямых ответов в лекциях.
Проверяет, есть ли в лекциях текст, который может служить ответом на каждый вопрос.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from difflib import SequenceMatcher

def load_lecture_text(lecture_path: Path) -> str:
    """Загрузка текста лекции из .tex файла."""
    try:
        with open(lecture_path, 'r', encoding='utf-8') as f:
            content = f.read()
        # Удаляем LaTeX команды для упрощения поиска
        # Удаляем команды \item
        content = re.sub(r'\\item\s*', '', content)
        # Удаляем другие LaTeX команды (упрощенно)
        content = re.sub(r'\\[a-zA-Z]+\{?[^}]*\}?', '', content)
        # Удаляем фигурные скобки
        content = re.sub(r'[{}]', '', content)
        # Нормализуем пробелы
        content = re.sub(r'\s+', ' ', content)
        return content
    except Exception as e:
        print(f"Ошибка загрузки лекции {lecture_path}: {e}")
        return ""

def find_answer_in_text(question: str, gt_answer: str, lecture_text: str) -> Tuple[bool, Optional[str], float]:
    """
    Поиск ответа в тексте лекции.
    
    Returns:
        (found, matched_text, similarity): найдено ли, найденный текст, схожесть
    """
    # Нормализуем текст для поиска
    lecture_lower = lecture_text.lower()
    gt_lower = gt_answer.lower()
    
    # Извлекаем ключевые слова из вопроса и ответа
    question_words = set(re.findall(r'\b[а-яё]{3,}\b', question.lower()))
    gt_words = set(re.findall(r'\b[а-яё]{3,}\b', gt_lower))
    
    # Ищем прямое вхождение ключевых фраз из gt_answer
    # Берем фразы длиной 3-5 слов
    gt_phrases = []
    gt_words_list = re.findall(r'\b[а-яё]+\b', gt_lower)
    for i in range(len(gt_words_list) - 2):
        phrase = ' '.join(gt_words_list[i:i+3])
        gt_phrases.append(phrase)
    
    best_match = None
    best_similarity = 0.0
    
    # Ищем фразы в тексте
    for phrase in gt_phrases:
        if phrase in lecture_lower:
            # Находим контекст вокруг найденной фразы
            idx = lecture_lower.find(phrase)
            start = max(0, idx - 100)
            end = min(len(lecture_text), idx + len(phrase) + 200)
            context = lecture_text[start:end]
            
            # Вычисляем схожесть с gt_answer
            similarity = SequenceMatcher(None, gt_lower, context.lower()).ratio()
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = context.strip()
    
    # Если не нашли фразы, ищем по ключевым словам
    if best_similarity < 0.3:
        # Ищем предложения, содержащие ключевые слова из gt_answer
        sentences = re.split(r'[.!?]\s+', lecture_text)
        for sentence in sentences:
            sentence_lower = sentence.lower()
            # Считаем, сколько ключевых слов из gt_answer есть в предложении
            matched_words = sum(1 for word in gt_words if word in sentence_lower)
            if matched_words >= 2:  # Хотя бы 2 ключевых слова
                similarity = SequenceMatcher(None, gt_lower, sentence_lower).ratio()
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = sentence.strip()
    
    # Считаем, что ответ найден, если схожесть > 0.3
    found = best_similarity > 0.3
    
    return found, best_match, best_similarity

def check_dataset(dataset_path: str = "evaluation/test_dataset.json", 
                  lectures_dir: str = "lectures") -> Dict:
    """Проверка всех вопросов в датасете."""
    # Загружаем датасет
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    results = {
        "total_questions": 0,
        "found_answers": 0,
        "not_found_answers": 0,
        "questions": []
    }
    
    lectures_path = Path(lectures_dir)
    
    for lecture_data in dataset.get('data', []):
        file_name = lecture_data.get('file_name', '')
        lecture_path = lectures_path / file_name
        
        if not lecture_path.exists():
            print(f"⚠️ Лекция не найдена: {lecture_path}")
            continue
        
        print(f"\n📚 Проверка лекции: {file_name}")
        lecture_text = load_lecture_text(lecture_path)
        
        if not lecture_text:
            print(f"  ❌ Не удалось загрузить текст лекции")
            continue
        
        print(f"  📄 Загружено {len(lecture_text)} символов текста")
        
        for qa in lecture_data.get('qas', []):
            query = qa.get('query', '')
            gt_answer = qa.get('gt_answer', '')
            
            results["total_questions"] += 1
            
            found, matched_text, similarity = find_answer_in_text(query, gt_answer, lecture_text)
            
            question_result = {
                "lecture": file_name,
                "query": query,
                "gt_answer": gt_answer,
                "found": found,
                "similarity": round(similarity * 100, 1),
                "matched_text": matched_text[:200] + "..." if matched_text and len(matched_text) > 200 else matched_text
            }
            
            results["questions"].append(question_result)
            
            if found:
                results["found_answers"] += 1
                print(f"  ✅ Вопрос: {query[:60]}...")
                print(f"     Схожесть: {similarity*100:.1f}%")
            else:
                results["not_found_answers"] += 1
                print(f"  ❌ Вопрос: {query[:60]}...")
                print(f"     Схожесть: {similarity*100:.1f}% (низкая)")
                print(f"     GT ответ: {gt_answer[:80]}...")
    
    return results

def main():
    """Основная функция."""
    print("=" * 80)
    print("🔍 ПРОВЕРКА ВОПРОСОВ В ДАТАСЕТЕ")
    print("=" * 80)
    
    results = check_dataset()
    
    print("\n" + "=" * 80)
    print("📊 ИТОГИ ПРОВЕРКИ")
    print("=" * 80)
    print(f"Всего вопросов: {results['total_questions']}")
    print(f"✅ Найдено ответов: {results['found_answers']} ({results['found_answers']/results['total_questions']*100:.1f}%)")
    print(f"❌ Не найдено ответов: {results['not_found_answers']} ({results['not_found_answers']/results['total_questions']*100:.1f}%)")
    
    # Сохраняем детальный отчет
    report_path = Path("evaluation/dataset_check_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n📄 Детальный отчет сохранен: {report_path}")
    
    # Показываем вопросы без ответов
    not_found = [q for q in results['questions'] if not q['found']]
    if not_found:
        print("\n" + "=" * 80)
        print("⚠️ ВОПРОСЫ БЕЗ НАЙДЕННЫХ ОТВЕТОВ:")
        print("=" * 80)
        for q in not_found:
            print(f"\nЛекция: {q['lecture']}")
            print(f"Вопрос: {q['query']}")
            print(f"GT ответ: {q['gt_answer']}")
            print(f"Схожесть: {q['similarity']}%")
            if q['matched_text']:
                print(f"Найденный текст: {q['matched_text']}")

if __name__ == "__main__":
    main()

