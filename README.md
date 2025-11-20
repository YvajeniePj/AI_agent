# 🎓 AI Educational Assistant - RAG System

Образовательный AI-ассистент на основе RAG (Retrieval-Augmented Generation) для помощи студентам в изучении материалов лекций по машинному обучению и анализу данных.

## 📋 Содержание

- [Описание проекта](#описание-проекта)
- [Основной функционал](#основной-функционал)
- [Технологический стек](#технологический-стек)
- [Структура проекта](#структура-проекта)
- [Установка и настройка](#установка-и-настройка)
- [Использование](#использование)
- [API документация](#api-документация)
- [Система оценки качества](#система-оценки-качества)
- [Аналитика и отчёты](#аналитика-и-отчёты)
- [Каталог системных промптов](#каталог-системных-промптов)

---

## 🎯 Описание проекта

Проект представляет собой комплексную систему для создания образовательного AI-ассистента, который:

- **Отвечает на вопросы студентов** на основе материалов лекций
- **Использует RAG-архитектуру** для точного извлечения информации из векторной базы знаний
- **Генерирует опросы и тесты** для проверки знаний
- **Оценивает качество ответов** с помощью множества метрик
- **Проводит grid-прогоны** для сравнения различных моделей и промптов
- **Создаёт аналитические отчёты** в формате Excel

## 🚀 Основной функционал

### 1. RAG-система (`rag_system.py`)

**Retrieval-Augmented Generation** система для точного извлечения информации из лекций:

- **Векторное хранилище** (ChromaDB) для семантического поиска
- **Эмбеддинги** через Ollama (nomic-embed-text)
- **Re-ranking** результатов поиска (опционально, FlagEmbedding)
- **Post-processing** для фильтрации галлюцинаций
- **Поддержка LaTeX** формул и математических выражений

**Основные методы:**
- `process_lecture_file()` - обработка лекций из .tex файлов
- `ask_question()` - получение ответа на вопрос с контекстом
- `get_stats()` - статистика по базе знаний

### 2. Веб-интерфейс (`src/App.jsx`, `src/QuizPage.jsx`)

**React-приложение** для взаимодействия с ассистентом:

- **Чат-интерфейс** с историей диалогов
- **Выбор модели** (phi3:mini, llama3.2:3b, qwen2.5:7b-instruct, gemma3:12b)
- **Выбор системного промпта** (8 различных стилей обучения)
- **Выбор лекции** для контекста
- **Генерация опросов** с поддержкой LaTeX формул (MathJax)
- **Визуальные индикаторы** активного промпта

### 3. API сервер (`rag_api_server.py`)

**FastAPI REST API** для программного доступа:

- `POST /ask` - задать вопрос ассистенту
- `POST /upload` - загрузить лекцию
- `GET /stats` - статистика системы
- `POST /generate-quiz` - генерация опроса
- `POST /evaluate/grid` - grid-прогон моделей и промптов
- `GET /prompts` - список системных промптов

### 4. Система генерации опросов (`quiz_system.py`)

**Автоматическая генерация тестов** по материалам лекций:

- Множественный выбор
- Открытые вопросы
- Поддержка LaTeX формул
- Сохранение в JSON формате

### 5. Система оценки качества (`evaluation/quality_evaluator.py`)

**Комплексная оценка** ответов моделей:

- **F1, Precision, Recall** - классические метрики
- **Hallucination, Faithfulness** - проверка на галлюцинации
- **Context Utilization** - использование контекста
- **RAGChecker** - специализированная оценка RAG-систем
- **Семантическая оценка** через sentence-transformers

### 6. Grid-прогоны

**Массовое тестирование** комбинаций моделей × промптов × вопросов:

- Автоматический прогон всех комбинаций
- Сохранение результатов в JSON и Excel
- Детальное логирование
- Генерация отчётов

### 7. Аналитика и отчёты (`analytics/`)

**Генерация Excel-отчётов** по результатам прогонов:

- `generate_otchet.py` - создание сводных отчётов
- `re_evaluate_metrics.py` - пересчёт метрик (BERTScore, GEval, Factuality, Contextual Recall, Pedagogical Alignment)
- Структурированные отчёты с метриками качества

---

## 🛠 Технологический стек

### Backend (Python)

- **FastAPI** - веб-фреймворк для API
- **LangChain** - фреймворк для работы с LLM
- **ChromaDB** - векторная база данных
- **Ollama** - локальный LLM сервер
- **Sentence Transformers** - семантические эмбеддинги
- **Pandas** - обработка данных
- **OpenPyXL** - работа с Excel
- **SQLite** - хранение метрик

### Frontend (JavaScript/React)

- **React 18** - UI библиотека
- **Vite** - сборщик и dev-сервер
- **MathJax** - рендеринг LaTeX формул
- **Lucide React** - иконки

### ML/NLP

- **Ollama** - локальные LLM модели:
  - `phi3:mini` - быстрая модель
  - `llama3.2:3b` - сбалансированная модель
  - `qwen2.5:7b-instruct` - мощная модель для опросов
  - `gemma3:12b` - крупная модель
- **nomic-embed-text** - эмбеддинги для поиска
- **paraphrase-multilingual-MiniLM-L12-v2** - семантическая оценка
- **bert-base-multilingual-cased** - BERTScore
- **FlagEmbedding** - re-ranking (опционально)

### Оценка качества

- **RAGChecker** - специализированная оценка RAG
- **RAGAS** - метрики для RAG-систем
- **evaluate (HuggingFace)** - BERTScore, BLEU, ROUGE
- **spaCy** - NER и лингвистический анализ

---

## 📁 Структура проекта

```
ai_agent/
├── src/                          # Frontend (React)
│   ├── App.jsx                   # Главный компонент чата
│   ├── QuizPage.jsx              # Страница генерации опросов
│   ├── main.jsx                  # Точка входа
│   └── index.css                 # Стили
│
├── analytics/                    # Аналитика и отчёты
│   ├── dialogs/                  # JSON диалоги по датам
│   ├── otchet/                   # Excel отчёты
│   ├── grid_logs/                # Логи grid-прогонов
│   ├── generate_otchet.py        # Генератор отчётов
│   ├── re_evaluate_metrics.py     # Пересчёт метрик
│   ├── metrics_collector.py       # Сбор метрик
│   └── report_generator.py        # Генератор отчётов
│
├── chroma_db/                    # Векторная база данных
│
├── evaluation/                   # Оценка качества
│   ├── quality_evaluator.py     # Основной оценщик
│   └── test_dataset.json         # Тестовый датасет
│
├── generated_quizzes/            # Сгенерированные опросы
│
├── lectures/                     # Лекции в формате .tex
│   ├── 1. Введение в машинное обучение.tex
│   ├── 2. Метод главных компонент.tex
│   └── 3. Регрессия.tex
│
├── prompts/                      # Системные промпты
│   ├── system_prompts.json       # Каталог промптов
│   └── prompt_manager.py         # Менеджер промптов
│
├── rag_system.py                 # Основная RAG система
├── rag_api_server.py             # FastAPI сервер
├── quiz_system.py                # Система генерации опросов
├── simple_proxy.js               # Прокси-сервер для фронтенда
│
├── requirements_rag.txt          # Python зависимости
├── package.json                  # Node.js зависимости
├── vite.config.js                # Конфигурация Vite
└── README.md                     # Этот файл
```

---

## 🔧 Установка и настройка

### Предварительные требования

1. **Python 3.11+**
2. **Node.js 18+**
3. **Ollama** - установка и настройка локальных моделей

### Установка Ollama

```bash
# Windows (PowerShell)
winget install Ollama.Ollama

# Или скачать с https://ollama.ai
```

### Загрузка моделей Ollama

```bash
# Базовые модели для ответов
ollama pull phi3:mini
ollama pull llama3.2:3b
ollama pull qwen2.5:7b-instruct
ollama pull gemma3:12b

# Модель для эмбеддингов
ollama pull nomic-embed-text
```

### Установка Python зависимостей

```bash
pip install -r requirements_rag.txt
```

### Установка Node.js зависимостей

```bash
npm install
```

### Настройка окружения

Создайте файл `.env` (опционально):

```env
OLLAMA_URL=http://127.0.0.1:11434
RAG_API_URL=http://localhost:8000
```

---

## 🚀 Использование

### 1. Запуск API сервера

```bash
# Запуск FastAPI сервера
python rag_api_server.py

# Или с uvicorn напрямую
uvicorn rag_api_server:app --host 0.0.0.0 --port 8000 --reload
```

API будет доступен по адресу: `http://localhost:8000`

### 2. Запуск фронтенда

```bash
# В отдельном терминале
npm run dev
```

Веб-интерфейс будет доступен по адресу: `http://localhost:5173`

### 3. Загрузка лекций

#### Через веб-интерфейс:
1. Откройте `http://localhost:5173`
2. Выберите "Загрузить лекцию"
3. Загрузите .tex файл

#### Через API:
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@lectures/1. Введение в машинное обучение.tex" \
  -F "lecture_title=Введение в машинное обучение"
```

#### Программно:
```python
from rag_system import RAGSystem

rag = RAGSystem()
rag.process_lecture_file(
    "lectures/1. Введение в машинное обучение.tex",
    "Введение в машинное обучение"
)
```

### 4. Задать вопрос

#### Через веб-интерфейс:
1. Выберите модель (например, `phi3:mini`)
2. Выберите промпт (например, `educational_v1_basic`)
3. Выберите лекцию (или "Все лекции")
4. Введите вопрос и нажмите Enter

#### Через API:
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Что такое машинное обучение?",
    "use_rag": true,
    "model_name": "phi3:mini",
    "prompt_id": "educational_v1_basic"
  }'
```

### 5. Генерация опроса

#### Через веб-интерфейс:
1. Перейдите на страницу "Генерация опросов"
2. Выберите лекцию
3. Укажите количество вопросов
4. Нажмите "Сгенерировать опрос"

#### Через API:
```bash
curl -X POST "http://localhost:8000/generate-quiz" \
  -H "Content-Type: application/json" \
  -d '{
    "lecture_title": "Регрессия",
    "num_questions": 5
  }'
```

### 6. Grid-прогон

**Массовое тестирование** всех комбинаций моделей × промптов:

```bash
curl -X POST "http://localhost:8000/evaluate/grid" \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["phi3:mini", "llama3.2:3b"],
    "prompt_ids": ["educational_v1_basic", "educational_v2_strict"],
    "limit_questions": 10
  }'
```

Результаты сохраняются в:
- `analytics/dialogs/YYYY-MM-DD/attempt_N/` - JSON диалоги
- `analytics/grid_logs/YYYY-MM-DD/grid_attempt_N.log` - логи
- `analytics/otchet/YYYY-MM-DD_HHMMSS/` - Excel отчёты

### 7. Генерация отчётов

#### Автоматическая генерация после grid-прогона:
Отчёты генерируются автоматически после завершения grid-прогона.

#### Ручная генерация:
```bash
python analytics/generate_otchet.py
```

Создаёт отчёты в `analytics/otchet/YYYY-MM-DD_HHMMSS/`:
- `overall_summary_*.xlsx` - сводный отчёт
- `dialogs/*.xlsx` - отдельные диалоги
- `prompts_catalog_*.xlsx` - каталог промптов

### 8. Пересчёт метрик

Пересчёт метрик для существующих диалогов:

```bash
python analytics/re_evaluate_metrics.py \
  --otchet-dir analytics/otchet/2025-11-11_150307 \
  --use-rag \
  --save-json-dialogs \
  --json-dialogs-dir analytics/dialogs/2025-11-11_150307 \
  --judge-model gemma3:12b \
  --ollama-url http://localhost:11434
```

**Метрики:**
- **BERTScore** - семантическое сходство через BERT
- **GEval (proxy)** - семантическая оценка через embeddings
- **Factuality** - проверка утверждений на соответствие контексту
- **Contextual Recall** - доля предложений, подтверждённых контекстом
- **Pedagogical Alignment** - оценка обучающей ценности через LLM

---

## 📚 API документация

### Основные endpoints

#### `POST /ask`
Задать вопрос ассистенту.

**Request:**
```json
{
  "question": "Что такое машинное обучение?",
  "use_rag": true,
  "evaluate": false,
  "model_name": "phi3:mini",
  "prompt_id": "educational_v1_basic"
}
```

**Response:**
```json
{
  "answer": "Машинное обучение — это...",
  "sources": [
    {
      "content": "Фрагмент лекции...",
      "metadata": {"lecture": "Введение в машинное обучение"}
    }
  ],
  "rag_used": true
}
```

#### `POST /upload`
Загрузить лекцию в систему.

**Request:**
- `file`: файл (.tex, .md, .txt)
- `lecture_title`: название лекции

**Response:**
```json
{
  "success": true,
  "message": "Лекция обработана",
  "processed_chunks": 42
}
```

#### `GET /stats`
Получить статистику системы.

**Response:**
```json
{
  "total_documents": 150,
  "status": "ready",
  "model": "phi3:mini",
  "embeddings": "nomic-embed-text"
}
```

#### `POST /generate-quiz`
Сгенерировать опрос по лекции.

**Request:**
```json
{
  "lecture_title": "Регрессия",
  "num_questions": 5,
  "question_types": ["multiple_choice", "open_ended"]
}
```

**Response:**
```json
{
  "quiz": {
    "lecture": "Регрессия",
    "questions": [...]
  },
  "file_path": "generated_quizzes/quiz_Регрессия.json"
}
```

#### `POST /evaluate/grid`
Запустить grid-прогон.

**Request:**
```json
{
  "models": ["phi3:mini", "llama3.2:3b"],
  "prompt_ids": ["educational_v1_basic"],
  "limit_questions": 10
}
```

**Response:**
```json
{
  "total_questions": 100,
  "evaluated": 100,
  "models": ["phi3:mini", "llama3.2:3b"],
  "prompt_ids": ["educational_v1_basic"],
  "report_file": "analytics/otchet/2025-11-11_150307/overall_summary_*.xlsx",
  "log_file": "analytics/grid_logs/2025-11-11/grid_attempt_1.log",
  "dialogs_dir": "analytics/dialogs/2025-11-11/attempt_1",
  "attempt_num": 1,
  "date": "2025-11-11"
}
```

#### `GET /prompts`
Получить список всех системных промптов.

**Response:**
```json
[
  {
    "system_prompt_id": "educational_v1_basic",
    "version": "1.0",
    "description": "Базовый образовательный промпт",
    "system_prompt": "..."
  }
]
```

---

## 📊 Система оценки качества

### Метрики качества ответов

#### 1. Классические метрики
- **F1 Score** - гармоническое среднее Precision и Recall
- **Precision** - точность (доля релевантной информации)
- **Recall** - полнота (доля покрытия эталонного ответа)

#### 2. RAG-специфичные метрики
- **Hallucination** - уровень галлюцинаций (неподтверждённые факты)
- **Faithfulness** - верность контексту
- **Context Utilization** - использование предоставленного контекста

#### 3. Семантические метрики
- **BERTScore** - семантическое сходство через BERT embeddings
- **GEval (proxy)** - оценка через sentence embeddings
- **Factuality** - проверка утверждений на соответствие контексту (упрощённый FactScore)

#### 4. Контекстуальные метрики
- **Contextual Recall** - доля предложений ответа, подтверждённых контекстом
- **Pedagogical Alignment** - оценка обучающей ценности (примеры, структура, рефлексия)

### Использование оценщика

```python
from evaluation.quality_evaluator import QualityEvaluator

evaluator = QualityEvaluator()

metrics = evaluator.evaluate(
    query="Что такое машинное обучение?",
    response="Ответ модели...",
    reference="Эталонный ответ...",
    context="Контекст из RAG..."
)

print(metrics)
# {
#   "f1": 0.85,
#   "precision": 0.90,
#   "recall": 0.80,
#   "hallucination": 0.05,
#   "faithfulness": 0.95,
#   "context_utilization": 0.88
# }
```

---

## 📈 Аналитика и отчёты

### Структура отчётов

После grid-прогона создаётся папка `analytics/otchet/YYYY-MM-DD_HHMMSS/` с:

1. **`overall_summary_*.xlsx`** - сводный отчёт:
   - Информация о моделях и промптах
   - Метрики качества (F1, Precision, Recall, Hallucination, etc.)
   - Рейтинги ответов
   - Названия лекций и темы

2. **`dialogs/*.xlsx`** - отдельные диалоги:
   - Полная история диалога
   - Вопросы и ответы
   - Метрики для каждого сообщения

3. **`prompts_catalog_*.xlsx`** - каталог промптов:
   - Все системные промпты с описаниями
   - Версии и даты создания

4. **`overall_другие метрики.xlsx`** (после пересчёта):
   - BERTScore
   - GEval (proxy)
   - Factuality
   - Contextual Recall
   - Pedagogical Alignment

### Генерация отчётов

```bash
# Автоматическая генерация после grid-прогона
# (выполняется автоматически)

# Ручная генерация
python analytics/generate_otchet.py

# Пересчёт метрик
python analytics/re_evaluate_metrics.py \
  --otchet-dir analytics/otchet/2025-11-11_150307 \
  --use-rag \
  --save-json-dialogs
```

---

## 🎨 Каталог системных промптов

Система поддерживает **8 различных системных промптов** для разных стилей обучения:

### 1. `educational_v1_basic` (v1.0)
**Базовый образовательный промпт** с проверочными вопросами
- Отвечает строго по контексту
- Задаёт проверочные вопросы
- Поддерживает LaTeX формулы

### 2. `educational_v2_strict` (v2.0)
**Строгий академический промпт** с коррекцией ошибок
- Немедленно исправляет заблуждения
- Предлагает сложные задачи
- Не добавляет внешней информации

### 3. `educational_v3_motivational` (v3.0)
**Мотивирующий образовательный партнёр**
- Поощряет настойчивость
- Разбивает сложные темы на части
- Празднует правильные ответы

### 4. `educational_v4_socratic` (v4.0)
**Сократовский метод обучения**
- Использует наводящие вопросы
- Помогает студенту самостоятельно найти ответы
- Руководит обсуждением

### 5. `educational_v5_exercise_focused` (v5.0)
**Фокус на практических упражнениях**
- Всегда предлагает практические задачи
- Оценивает ответы студентов
- Даёт обратную связь

### 6. `educational_v6_adaptive` (v6.0)
**Адаптивный промпт**
- Подстраивается под уровень студента
- Упрощает или усложняет объяснения
- Отслеживает прогресс

### 7. `educational_v7_conversational` (v7.0)
**Разговорный стиль**
- Естественный диалог
- Использует аналогии и примеры
- Поддерживает неформальное общение

### 8. `educational_v8_structured` (v8.0)
**Структурированный подход**
- Чёткая структура ответов
- Использует списки и схемы
- Организует информацию логически

### Глобальное правило "Ответ-сперва"

**Все промпты** автоматически дополняются правилом:

> **ВАЖНО: СНАЧАЛА ДАЙ ПОЛНЫЙ ОТВЕТ ПО КОНТЕКСТУ (цельный и самодостаточный), А ЗАТЕМ ДОБАВЬ СТРОКУ 'Вопрос для проверки:' с одним коротким вопросом-проверкой. Никогда не начинай ответ с проверочного вопроса.**

Это правило гарантирует, что модель всегда даёт полный ответ перед проверочным вопросом.

### Выбор промпта

Промпты выбираются через веб-интерфейс или API параметр `prompt_id`. В UI отображается активный промпт с его описанием.

---

## 🔍 Примеры использования

### Пример 1: Базовый вопрос

```python
from rag_system import RAGSystem

rag = RAGSystem()
result = rag.ask_question("Что такое машинное обучение?")

print(result['answer'])
print(f"Источников: {len(result['sources'])}")
```

### Пример 2: Grid-прогон через API

```python
import requests

response = requests.post(
    "http://localhost:8000/evaluate/grid",
    json={
        "models": ["phi3:mini", "llama3.2:3b"],
        "prompt_ids": ["educational_v1_basic", "educational_v2_strict"],
        "limit_questions": 5
    }
)

print(response.json())
```

### Пример 3: Генерация опроса

```python
from quiz_system import QuizSystem
from rag_system import RAGSystem

rag = RAGSystem()
quiz = QuizSystem(rag_system=rag)

result = quiz.generate_quiz(
    lecture_title="Регрессия",
    num_questions=5
)

print(f"Опрос сохранён: {result['file_path']}")
```

### Пример 4: Оценка качества

```python
from evaluation.quality_evaluator import QualityEvaluator

evaluator = QualityEvaluator()

metrics = evaluator.evaluate(
    query="Что такое линейная регрессия?",
    response="Линейная регрессия — это метод...",
    reference="Линейная регрессия — статистический метод...",
    context="Контекст из лекции..."
)

print(f"F1: {metrics['f1']:.2f}")
print(f"Hallucination: {metrics['hallucination']:.2f}")
```

