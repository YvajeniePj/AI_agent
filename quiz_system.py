#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Система генерации опросов по лекциям
Использует qwen2.5:7b-instruct для создания качественных опросов
"""

import os
import json
import re
import random
from pathlib import Path
from typing import List, Dict, Any
from langchain_ollama import OllamaLLM
import logging

logger = logging.getLogger(__name__)

class QuizSystem:
    def __init__(self, 
                 ollama_url: str = "http://127.0.0.1:11434", 
                 rag_system=None,
                 # Параметры умного выбора контента
                 quiz_top_k: int = 10,
                 quiz_max_tokens: int = 8000,
                 quiz_content_types: List[str] = None,
                 quiz_include_sections: bool = True):
        """
        Инициализация системы генерации опросов
        
        Args:
            ollama_url: URL Ollama сервера
            rag_system: Экземпляр RAG системы для получения лекций
            quiz_top_k: Количество топ-чанков для поиска релевантного контента
            quiz_max_tokens: Максимальное количество токенов в контексте
            quiz_content_types: Типы контента для поиска (definition, lemma, theorem, section)
            quiz_include_sections: Включать ли секции в поиск
        """
        self.ollama_url = ollama_url
        self.quiz_model = "qwen2.5:7b-instruct"  # Более мощная модель для генерации опросов
        self.quiz_save_dir = Path("./generated_quizzes")
        self.quiz_save_dir.mkdir(parents=True, exist_ok=True)
        self.example_questions = self._load_example_questions()
        self.rag_system = rag_system
        
        # Параметры умного выбора контента
        self.quiz_top_k = quiz_top_k
        self.quiz_max_tokens = quiz_max_tokens
        self.quiz_content_types = quiz_content_types or ['definition', 'lemma', 'theorem', 'formula', 'example']
        self.quiz_include_sections = quiz_include_sections
        
        self._init_llm()
        
    def _init_llm(self):
        """Инициализация языковой модели для генерации опросов"""
        try:
            self.llm = OllamaLLM(
                base_url=self.ollama_url,
                model=self.quiz_model,
                temperature=0.3  # Низкая температура для более стабильных результатов
            )
            logger.info(f"LLM для опросов инициализирована: {self.quiz_model}")
        except Exception as e:
            logger.error(f"Ошибка инициализации LLM для опросов: {e}")
            self.llm = None
    
    def _load_example_questions(self) -> str:
        """Загрузка примеров вопросов из папки опрос"""
        try:
            examples_dir = Path("opros")
            if not examples_dir.exists():
                logger.warning("Папка с примерами опросов не найдена")
                return ""
            
            # Пока что возвращаем базовые примеры, так как DOCX требует дополнительной обработки
            example_questions = """
ПРИМЕРЫ КАЧЕСТВЕННЫХ ВОПРОСОВ:

1. Множественный выбор:
- "Какие основные типы машинного обучения существуют?"
- "Что такое переобучение (overfitting) в контексте машинного обучения?"
- "Какая функция потерь используется в логистической регрессии?"

2. Численные вопросы:
- "Чему равно значение функции потерь при идеальном предсказании?"
- "Какое минимальное количество признаков необходимо для метода главных компонент?"

3. Верно/Неверно:
- "Машинное обучение всегда требует наличия большого объема данных"
- "Метод главных компонент сохраняет всю информацию о данных"
- "Регрессия используется для задач классификации"

ВАЖНО: Создавай только академические вопросы по содержанию лекции, избегай общих тем о СМИ или популярных представлениях.
"""
            return example_questions
        except Exception as e:
            logger.error(f"Ошибка загрузки примеров: {e}")
            return ""
    
    def get_available_lectures(self) -> List[Dict[str, str]]:
        """Получение списка доступных лекций"""
        try:
            # Если есть RAG система, используем её
            if self.rag_system:
                return self.rag_system.get_available_lectures()
            
            # Иначе используем прямое чтение файлов
            lectures_dir = Path("lectures")
            if not lectures_dir.exists():
                return []
            
            lectures = []
            for tex_file in lectures_dir.glob("*.tex"):
                filename = tex_file.stem
                clean_name = re.sub(r'^\d+\.\s*', '', filename)
                clean_name = clean_name.replace('_', ' ')
                
                lectures.append({
                    'filename': tex_file.name,
                    'display_name': clean_name,
                    'path': str(tex_file)
                })
            
            lectures.sort(key=lambda x: x['filename'])
            return lectures
            
        except Exception as e:
            logger.error(f"Ошибка получения списка лекций: {e}")
            return []
    
    def read_lecture_content(self, lecture_path: str) -> str:
        """Чтение содержимого лекции"""
        try:
            with open(lecture_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        except Exception as e:
            logger.error(f"Ошибка чтения лекции {lecture_path}: {e}")
            return ""
    
    def generate_quiz_prompt(self, lecture_content: str, lecture_title: str, num_questions: int) -> str:
        """Создание промпта для генерации опросов"""
        
        # Случайно выбираем типы вопросов
        question_types = ["multiple_choice", "numerical", "true_false"]
        selected_types = random.choices(question_types, k=num_questions)
        
        return f"""Ты - эксперт по созданию образовательных опросов. Создай РОВНО {num_questions} вопросов по лекции "{lecture_title}".

{self.example_questions}

ТРЕБОВАНИЯ:
1. Создай ИМЕННО {num_questions} вопросов, не больше и не меньше!
2. Используй ТОЛЬКО информацию из предоставленного структурированного контента
3. Создавай академические вопросы по содержанию лекции
4. Избегай общих тем о СМИ, популярных представлениях или не связанных с учебным материалом
5. Включай математические формулы в формате LaTeX: $...$ для инлайн, $$...$$ для блочных
6. Каждый вопрос должен иметь пояснение, ссылающееся на конкретные места в лекции
7. Приоритет: определения, теоремы, леммы, формулы, примеры

ТИПЫ ВОПРОСОВ (используй случайно):
- Множественный выбор (1-5 вариантов, может быть несколько правильных)
- Численные ответы (точное значение, не открытый)
- True/False (верно/неверно)

ФОРМАТ ОТВЕТА (строго JSON):
```json
{{
    "quiz_title": "Опрос по лекции '{lecture_title}'",
    "lecture": "{lecture_title}",
    "questions": [
        {{
            "id": 1,
            "type": "multiple_choice",
            "question": "Вопрос по содержанию лекции",
            "options": ["вариант1", "вариант2", "вариант3"],
            "correct_answer": "правильный ответ",
            "explanation": "Объяснение с ссылкой на лекцию"
        }}
    ]
}}
```

СТРУКТУРИРОВАННОЕ СОДЕРЖАНИЕ ЛЕКЦИИ:
{lecture_content}

Создай {num_questions} вопросов используя типы: {', '.join(selected_types)}"""

    def generate_quiz(self, lecture_title: str, num_questions: int = 5) -> Dict[str, Any]:
        """
        Генерация опроса по лекции
        
        Args:
            lecture_title: Название лекции (display_name)
            num_questions: Количество вопросов
            
        Returns:
            Dict с сгенерированным опросом
        """
        if not self.llm:
            return {"error": "LLM не инициализирована"}
        
        try:
            # Находим лекцию или используем все лекции
            lectures = self.get_available_lectures()
            target_lecture = None
            lecture_content = ""
            
            if lecture_title.lower() == "все лекции" or lecture_title.lower() == "по всем лекциям":
                # Объединяем содержимое всех лекций с умным выбором
                all_content = []
                for lecture in lectures:
                    if self.rag_system:
                        # Используем умный выбор контента для каждой лекции
                        content = self.rag_system.get_quiz_content(
                            lecture_name=lecture['display_name'],
                            top_k=self.quiz_top_k // len(lectures) + 2,  # Распределяем top_k между лекциями
                            max_tokens=self.quiz_max_tokens // len(lectures) + 1000,
                            content_types=self.quiz_content_types,
                            include_sections=self.quiz_include_sections
                        )
                    else:
                        content = self.read_lecture_content(lecture['path'])
                        # Обрезаем до разумного размера если нет RAG
                        content = content[:self.quiz_max_tokens // 4]  # Примерно 1 токен = 4 символа
                    
                    if content:
                        all_content.append(f"=== {lecture['display_name']} ===\n{content}")
                lecture_content = "\n\n".join(all_content)
                if not lecture_content:
                    return {"error": "Не удалось прочитать содержимое лекций"}
            else:
                # Ищем конкретную лекцию
                for lecture in lectures:
                    if lecture['display_name'].lower() == lecture_title.lower():
                        target_lecture = lecture
                        break
                
                if not target_lecture:
                    return {"error": f"Лекция '{lecture_title}' не найдена"}
                
                # Читаем содержимое лекции с умным выбором
                if self.rag_system:
                    lecture_content = self.rag_system.get_quiz_content(
                        lecture_name=target_lecture['display_name'],
                        top_k=self.quiz_top_k,
                        max_tokens=self.quiz_max_tokens,
                        content_types=self.quiz_content_types,
                        include_sections=self.quiz_include_sections
                    )
                else:
                    lecture_content = self.read_lecture_content(target_lecture['path'])
                    # Обрезаем до разумного размера если нет RAG
                    lecture_content = lecture_content[:self.quiz_max_tokens // 4]
                
                if not lecture_content:
                    return {"error": "Не удалось прочитать содержимое лекции"}
            
            # Генерируем промпт
            prompt = self.generate_quiz_prompt(lecture_content, lecture_title, num_questions)
            
            # Генерируем опрос
            logger.info(f"Генерирую опрос по лекции '{lecture_title}' ({num_questions} вопросов)")
            response = self.llm.invoke(prompt)
            
            # Парсим JSON ответ
            try:
                # Сначала пытаемся найти JSON между ```json и ```
                json_pattern = r'```json\s*(.*?)\s*```'
                json_match = re.search(json_pattern, response, re.DOTALL)
                if json_match:
                    json_text = json_match.group(1)
                else:
                    # Если не найден в блоках, ищем просто JSON
                    json_match = re.search(r'\{.*\}', response, re.DOTALL)
                    if json_match:
                        json_text = json_match.group()
                    else:
                        raise ValueError("JSON не найден в ответе")
                
                # Очищаем JSON от возможных проблем с экранированием
                # Сначала исправляем LaTeX формулы
                json_text = re.sub(r'\$([^$]+)\$', lambda m: m.group(0).replace('\\', '\\\\'), json_text)
                json_text = re.sub(r'\$\$([^$]+)\$\$', lambda m: m.group(0).replace('\\', '\\\\'), json_text)
                
                # Затем стандартные замены
                json_text = json_text.replace('\\"', '"').replace('\\n', '\n').replace('\\t', '\t')
                
                # Парсим JSON
                new_quiz_data = json.loads(json_text)
                
                # Загружаем существующие опросы или создаем новый файл
                quiz_file = self._get_quiz_file_path(lecture_title)
                existing_quizzes = self._load_existing_quizzes(quiz_file)
                
                # Получаем следующий ID для новых вопросов
                next_id = self._get_next_question_id(existing_quizzes)
                
                # Обновляем ID новых вопросов
                for question in new_quiz_data['questions']:
                    question['id'] = next_id
                    next_id += 1
                
                # Добавляем новые вопросы к существующим
                if 'questions' not in existing_quizzes:
                    existing_quizzes['questions'] = []
                
                existing_quizzes['questions'].extend(new_quiz_data['questions'])
                
                # Обновляем метаданные
                existing_quizzes['last_generated_at'] = str(Path().cwd())
                existing_quizzes['model_used'] = self.quiz_model
                existing_quizzes['total_questions'] = len(existing_quizzes['questions'])
                existing_quizzes['last_batch_questions'] = num_questions
                
                # Сохраняем обновленный файл
                with open(quiz_file, 'w', encoding='utf-8') as f:
                    json.dump(existing_quizzes, f, ensure_ascii=False, indent=2)
                logger.info(f"Опрос добавлен в {quiz_file}. Всего вопросов: {len(existing_quizzes['questions'])}")
                
                # Возвращаем только новые сгенерированные вопросы для фронтенда
                return {
                    "quiz_title": new_quiz_data['quiz_title'],
                    "lecture": new_quiz_data['lecture'],
                    "questions": new_quiz_data['questions'],  # Только новые вопросы
                    "generated_at": str(Path().cwd()),
                    "model_used": self.quiz_model,
                    "total_questions": len(new_quiz_data['questions']),
                    "batch_info": f"Сгенерировано {len(new_quiz_data['questions'])} новых вопросов"
                }
                
            except json.JSONDecodeError as e:
                logger.error(f"Ошибка парсинга JSON: {e}")
                logger.error(f"Ответ LLM: {response[:500]}...")
                return {"error": f"Ошибка парсинга ответа: {str(e)}"}
                
        except Exception as e:
            logger.error(f"Ошибка генерации опроса: {e}")
            return {"error": str(e)}
    
    def save_quiz_to_file(self, quiz_data: Dict[str, Any]) -> str:
        """Сохранение опроса в JSON файл"""
        try:
            # Создаем папку для опросов если её нет
            quizzes_dir = Path("generated_quizzes")
            quizzes_dir.mkdir(exist_ok=True)
            
            # Генерируем имя файла
            lecture_name = quiz_data.get('lecture', 'unknown').replace(' ', '_')
            timestamp = Path().cwd().name  # Простое имя файла
            filename = f"quiz_{lecture_name}_{timestamp}.json"
            
            file_path = quizzes_dir / filename
            
            # Сохраняем файл
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(quiz_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Опрос сохранен в файл: {file_path}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Ошибка сохранения опроса: {e}")
            return ""
    
    def _get_quiz_file_path(self, lecture_title: str) -> Path:
        """Получение пути к файлу опросов для лекции"""
        safe_name = lecture_title.replace(' ', '_').replace('.', '').replace(':', '').replace('/', '_')
        return self.quiz_save_dir / f"quiz_{safe_name}.json"
    
    def _load_existing_quizzes(self, file_path: Path) -> Dict[str, Any]:
        """Загрузка существующих опросов из файла"""
        try:
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                # Создаем новую структуру
                return {
                    "quiz_title": f"Опросы по лекции '{file_path.stem.replace('quiz_', '').replace('_', ' ')}'",
                    "lecture": file_path.stem.replace('quiz_', '').replace('_', ' '),
                    "questions": [],
                    "created_at": str(Path().cwd()),
                    "model_used": self.quiz_model,
                    "total_questions": 0
                }
        except Exception as e:
            logger.error(f"Ошибка загрузки существующих опросов: {e}")
            return {
                "quiz_title": f"Опросы по лекции '{file_path.stem.replace('quiz_', '').replace('_', ' ')}'",
                "lecture": file_path.stem.replace('quiz_', '').replace('_', ' '),
                "questions": [],
                "created_at": str(Path().cwd()),
                "model_used": self.quiz_model,
                "total_questions": 0
            }
    
    def _get_next_question_id(self, existing_quizzes: Dict[str, Any]) -> int:
        """Получение следующего ID для нового вопроса"""
        if not existing_quizzes.get('questions'):
            return 1
        return max(q.get('id', 0) for q in existing_quizzes['questions']) + 1
    
    def configure_quiz_content_selection(self, 
                                        top_k: int = None,
                                        max_tokens: int = None,
                                        content_types: List[str] = None,
                                        include_sections: bool = None):
        """
        Настройка параметров умного выбора контента для генерации опросов
        
        Args:
            top_k: Количество топ-чанков для поиска
            max_tokens: Максимальное количество токенов в контексте
            content_types: Типы контента для поиска
            include_sections: Включать ли секции в поиск
        """
        if top_k is not None:
            self.quiz_top_k = top_k
        if max_tokens is not None:
            self.quiz_max_tokens = max_tokens
        if content_types is not None:
            self.quiz_content_types = content_types
        if include_sections is not None:
            self.quiz_include_sections = include_sections
        
        logger.info(f"Параметры выбора контента обновлены: top_k={self.quiz_top_k}, "
                   f"max_tokens={self.quiz_max_tokens}, content_types={self.quiz_content_types}, "
                   f"include_sections={self.quiz_include_sections}")

    def validate_quiz(self, quiz_data: Dict[str, Any]) -> Dict[str, Any]:
        """Валидация сгенерированного опроса"""
        errors = []
        warnings = []
        
        if not quiz_data.get('questions'):
            errors.append("Нет вопросов в опросе")
        
        if not quiz_data.get('lecture'):
            errors.append("Не указана лекция")
        
        # Проверяем каждый вопрос
        for i, question in enumerate(quiz_data.get('questions', [])):
            q_id = question.get('id', i+1)
            
            if not question.get('question'):
                errors.append(f"Вопрос {q_id}: отсутствует текст вопроса")
            
            if not question.get('type'):
                errors.append(f"Вопрос {q_id}: не указан тип")
            elif question['type'] not in ['multiple_choice', 'numerical', 'true_false']:
                errors.append(f"Вопрос {q_id}: недопустимый тип вопроса")
            
            if not question.get('correct_answer'):
                errors.append(f"Вопрос {q_id}: отсутствует правильный ответ")
            
            if not question.get('explanation'):
                warnings.append(f"Вопрос {q_id}: отсутствует пояснение")
            
            # Проверяем варианты ответов для multiple_choice
            if question.get('type') == 'multiple_choice':
                if not question.get('options') or len(question['options']) < 2:
                    errors.append(f"Вопрос {q_id}: недостаточно вариантов ответов")
        
        return {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

def main():
    """Тестирование системы генерации опросов"""
    print("🎯 Инициализация системы генерации опросов...")
    
    quiz_system = QuizSystem()
    
    # Получаем список лекций
    lectures = quiz_system.get_available_lectures()
    print(f"Доступные лекции: {[l['display_name'] for l in lectures]}")
    
    if lectures:
        # Тестируем генерацию опроса
        test_lecture = lectures[0]['display_name']
        print(f"\n🧪 Тестируем генерацию опроса по лекции: {test_lecture}")
        
        result = quiz_system.generate_quiz(test_lecture, num_questions=3)
        
        if 'error' in result:
            print(f"❌ Ошибка: {result['error']}")
        else:
            print(f"✅ Опрос сгенерирован успешно!")
            print(f"Количество вопросов: {len(result.get('questions', []))}")
            
            # Валидируем опрос
            validation = quiz_system.validate_quiz(result)
            if validation['valid']:
                print("✅ Опрос прошел валидацию")
            else:
                print("❌ Ошибки валидации:")
                for error in validation['errors']:
                    print(f"  - {error}")

if __name__ == "__main__":
    main()
