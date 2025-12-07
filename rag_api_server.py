#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI сервер для RAG системы
Предоставляет REST API для работы с образовательным ассистентом
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
import logging
from pathlib import Path
import tempfile
import os
from contextlib import asynccontextmanager
from itertools import product

from rag_system import RAGSystem
from quiz_system import QuizSystem
from evaluation.quality_evaluator import QualityEvaluator
from prompts.prompt_manager import PromptManager
from analytics.metrics_collector import MetricsCollector
from analytics.report_generator import ReportGenerator

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Глобальные переменные для систем
rag_system: Optional[RAGSystem] = None
quiz_system: Optional[QuizSystem] = None
quality_evaluator: Optional[QualityEvaluator] = None
prompt_manager: Optional[PromptManager] = None
metrics_collector: Optional[MetricsCollector] = None
report_generator: Optional[ReportGenerator] = None

# Модели данных
class QuestionRequest(BaseModel):
    question: str
    use_rag: bool = True
    evaluate: bool = False
    dialog_id: Optional[str] = None
    model_name: Optional[str] = None
    prompt_id: Optional[str] = None

class QuestionResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    error: Optional[str] = None
    rag_used: bool = False

class StatsResponse(BaseModel):
    total_documents: int
    status: str
    model: str
    embeddings: str
    error: Optional[str] = None

class UploadResponse(BaseModel):
    success: bool
    message: str
    processed_chunks: int = 0
    error: Optional[str] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения"""
    global rag_system, quiz_system, quality_evaluator, prompt_manager, metrics_collector, report_generator
    
    try:
        logger.info("Инициализация RAG системы...")
        rag_system = RAGSystem()
        logger.info("RAG система инициализирована")
    except Exception as e:
        logger.error(f"Ошибка инициализации RAG системы: {e}")
        rag_system = None
    
    try:
        logger.info("Инициализация системы генерации опросов...")
        quiz_system = QuizSystem(rag_system=rag_system)
        logger.info("Система генерации опросов инициализирована")
    except Exception as e:
        logger.error(f"Ошибка инициализации системы опросов: {e}")
        quiz_system = None
    
    try:
        logger.info("Инициализация системы оценки качества...")
        quality_evaluator = QualityEvaluator()
        logger.info("Система оценки качества инициализирована")
    except Exception as e:
        logger.error(f"Ошибка инициализации системы оценки качества: {e}")
        quality_evaluator = None
    
    try:
        logger.info("Инициализация менеджера промптов...")
        prompt_manager = PromptManager()
        logger.info("Менеджер промптов инициализирован")
    except Exception as e:
        logger.error(f"Ошибка инициализации менеджера промптов: {e}")
        prompt_manager = None
    
    try:
        logger.info("Инициализация сборщика метрик...")
        metrics_collector = MetricsCollector()
        logger.info("Сборщик метрик инициализирован")
    except Exception as e:
        logger.error(f"Ошибка инициализации сборщика метрик: {e}")
        metrics_collector = None
    
    try:
        logger.info("Инициализация генератора отчетов...")
        report_generator = ReportGenerator()
        logger.info("Генератор отчетов инициализирован")
    except Exception as e:
        logger.error(f"Ошибка инициализации генератора отчетов: {e}")
        report_generator = None
    
    yield
    
    # Cleanup при завершении
    logger.info("Завершение работы RAG API сервера")

# Создаем FastAPI приложение
app = FastAPI(
    title="RAG Educational Assistant API",
    description="API для образовательного ассистента с RAG системой",
    version="1.0.0",
    lifespan=lifespan
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "RAG Educational Assistant API",
        "version": "1.0.0",
        "status": "active" if rag_system else "inactive"
    }

@app.get("/health")
async def health_check():
    """Проверка здоровья API"""
    return {
        "status": "ok",
        "rag_system": "active" if rag_system else "inactive",
        "message": "API работает"
    }

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Получение статистики RAG системы"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        stats = rag_system.get_stats()
        return StatsResponse(**stats)
    except Exception as e:
        logger.error(f"Ошибка получения статистики: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """Задаем вопрос RAG системе с опциональной оценкой качества"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        import time
        start_time = time.time()
        
        # Получаем RAG контекст для метрик
        rag_context = ""
        if request.use_rag:
            # Если указаны модель или промпт, обновляем их
            if request.model_name or request.prompt_id:
                # Обновляем модель, если указана
                if request.model_name and request.model_name != rag_system.model_name:
                    try:
                        rag_system.model_name = request.model_name
                        rag_system._init_llm()  # Пересоздаём LLM для сброса состояния
                        logger.info(f"Модель переключена на {request.model_name}")
                    except Exception as e:
                        logger.warning(f"Не удалось переключить модель на {request.model_name}: {e}")
                
                # Обновляем промпт, если указан
                system_prompt_text = None
                if request.prompt_id and prompt_manager:
                    try:
                        prompt_manager.set_current_prompt(request.prompt_id)
                        system_prompt_text = prompt_manager.get_prompt(request.prompt_id)
                        logger.info(f"Промпт установлен: {request.prompt_id}")
                    except Exception as e:
                        logger.warning(f"Не удалось установить промпт {request.prompt_id}: {e}")
                
                # Пересоздаём QA цепочку с новым промптом (если нужно)
                if system_prompt_text or (request.model_name and request.model_name != rag_system.model_name):
                    try:
                        if hasattr(rag_system, "update_qa_chain"):
                            rag_system.update_qa_chain(system_prompt=system_prompt_text)
                        else:
                            rag_system._init_qa_chain(system_prompt=system_prompt_text)
                        logger.info("QA цепочка обновлена")
                    except Exception as e:
                        logger.warning(f"Не удалось обновить QA цепочку: {e}")
            
            # Используем RAG систему
            result = rag_system.ask_question(request.question)
            rag_context = " ".join([s.get("content", "") for s in result.get("sources", [])])
            
            # Отслеживаем метрики
            if metrics_collector and request.dialog_id:
                response_time_ms = int((time.time() - start_time) * 1000)
                message_id = f"{request.dialog_id}_{int(time.time())}"
                
                # Отслеживаем диалог
                metrics_collector.track_dialog(
                    dialog_id=request.dialog_id,
                    model_name=request.model_name or "unknown",
                    prompt_id=request.prompt_id or "default",
                    lecture_filter="all"
                )
                
                # Отслеживаем сообщение
                metrics_collector.track_message(
                    dialog_id=request.dialog_id,
                    message_id=message_id,
                    role="assistant",
                    content=result["answer"],
                    rag_context_length=len(rag_context),
                    response_time_ms=response_time_ms
                )
                
                # Оценка качества если запрошена
                if request.evaluate and quality_evaluator:
                    eval_result = quality_evaluator.evaluate_response(
                        query=request.question,
                        response=result["answer"],
                        rag_context=rag_context
                    )
                    
                    if eval_result.get("available") and eval_result.get("metrics"):
                        metrics_collector.track_quality_metrics(
                            message_id=message_id,
                            dialog_id=request.dialog_id,
                            metrics=eval_result["metrics"]
                        )
                        result["evaluation"] = eval_result["metrics"]
            
            return QuestionResponse(
                answer=result["answer"],
                sources=result["sources"],
                error=result["error"],
                rag_used=True
            )
        else:
            # Простой ответ без RAG (fallback)
            return QuestionResponse(
                answer="RAG система отключена. Включите RAG для получения ответов на основе лекций.",
                sources=[],
                error=None,
                rag_used=False
            )
    except Exception as e:
        logger.error(f"Ошибка при обработке вопроса: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=UploadResponse)
async def upload_lecture(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None)
):
    """Загрузка и обработка лекции"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        # Проверяем тип файла
        if not file.filename.endswith('.tex'):
            raise HTTPException(status_code=400, detail="Поддерживаются только .tex файлы")
        
        # Сохраняем файл во временную директорию
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tex', delete=False, encoding='utf-8') as temp_file:
            content = await file.read()
            temp_file.write(content.decode('utf-8'))
            temp_path = temp_file.name
        
        try:
            # Обрабатываем файл
            success = rag_system.process_lecture_file(temp_path, title or file.filename)
            
            if success:
                # Получаем статистику для подсчета чанков
                stats = rag_system.get_stats()
                return UploadResponse(
                    success=True,
                    message=f"Лекция '{file.filename}' успешно обработана",
                    processed_chunks=stats.get("total_documents", 0)
                )
            else:
                return UploadResponse(
                    success=False,
                    message="Ошибка обработки лекции",
                    error="Не удалось обработать файл"
                )
        finally:
            # Удаляем временный файл
            os.unlink(temp_path)
            
    except Exception as e:
        logger.error(f"Ошибка загрузки файла: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear-database")
async def clear_database():
    """Очистка векторной базы данных"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        success = rag_system.clear_vectorstore()
        if success:
            return {"success": True, "message": "База данных очищена успешно"}
        else:
            return {"success": False, "error": "Ошибка очистки базы данных"}
    except Exception as e:
        logger.error(f"Ошибка очистки базы данных: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process-directory")
async def process_lectures_directory(directory_path: str = "lectures", clear_first: bool = False):
    """Обработка всех лекций в директории"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        # Очищаем базу данных, если запрошено
        if clear_first:
            logger.info("Очистка базы данных перед обработкой...")
            rag_system.clear_vectorstore()
        
        lectures_dir = Path(directory_path)
        if not lectures_dir.exists():
            raise HTTPException(status_code=404, detail=f"Директория {directory_path} не найдена")
        
        processed_files = []
        total_chunks = 0
        
        for tex_file in lectures_dir.glob("*.tex"):
            logger.info(f"Обрабатываю: {tex_file.name}")
            success = rag_system.process_lecture_file(str(tex_file), tex_file.stem)
            if success:
                processed_files.append(tex_file.name)
                # Получаем обновленную статистику
                stats = rag_system.get_stats()
                total_chunks = stats.get("total_documents", 0)
        
        return {
            "success": True,
            "message": f"Обработано {len(processed_files)} файлов",
            "processed_files": processed_files,
            "total_chunks": total_chunks,
            "database_cleared": clear_first
        }
        
    except Exception as e:
        logger.error(f"Ошибка обработки директории: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear-database")
async def clear_database():
    """Очистка векторной базы данных"""
    global rag_system
    
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        # Удаляем директорию с базой данных
        import shutil
        if os.path.exists(rag_system.persist_directory):
            shutil.rmtree(rag_system.persist_directory)
        
        # Переинициализируем систему
        rag_system = RAGSystem()
        
        return {
            "success": True,
            "message": "База данных очищена и переинициализирована"
        }
        
    except Exception as e:
        logger.error(f"Ошибка очистки базы данных: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
async def search_documents(query: str, limit: int = 5, lecture_filter: str = "all", mode: str = "smart"):
    """Улучшенный поиск документов по запросу с приоритизацией и фильтрацией"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        if not rag_system.vectorstore:
            raise HTTPException(status_code=503, detail="Векторное хранилище не инициализировано")
        
        # Режимы поиска: smart (по умолчанию) и simple (простой top-k без жёсткой фильтрации)
        if mode == "simple":
            # Простой режим: возвращаем больше кандидатов без доп. отсечек
            k_simple = max(20, min(50, limit * 4))
            docs = rag_system.vectorstore.similarity_search(query, k=k_simple)
            results = []
            for doc in docs:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "relevance_score": 0.0,
                    "priority": doc.metadata.get("priority", 4),
                    "type": doc.metadata.get("type", "general")
                })
            # В simple-режиме используем все результаты как отфильтрованные
            filtered_results = results
        else:
            # Используем улучшенный поиск с приоритизацией и фильтрацией
            results = rag_system.search_with_priority(query, limit, lecture_filter)
            
            # Дополнительная проверка качества результатов
            filtered_results = []
            for result in results:
                content = result['content']
                # В smart-режиме сохраняем прежние пороги
                if (len(content) > 20 and 
                    result['relevance_score'] > 0.1 and
                    not content.startswith(',') and
                    not content.endswith(',')):
                    filtered_results.append(result)
        
        # Форматируем результаты
        formatted_results = []
        for result in filtered_results:
            formatted_results.append({
                "content": result['content'],
                "metadata": result['metadata'],
                "relevance_score": result['relevance_score'],
                "priority": result['priority'],
                "type": result['type']
            })
        
        logger.info(f"🔍 Поиск '{query}' (фильтр: {lecture_filter}): найдено {len(formatted_results)} релевантных результатов")
        
        return {
            "query": query,
            "lecture_filter": lecture_filter,
            "mode": mode,
            "results": formatted_results,
            "total_found": len(formatted_results)
        }
        
    except Exception as e:
        logger.error(f"Ошибка поиска: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/lectures")
async def get_lectures():
    """Получение списка доступных лекций"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG система не инициализирована")
    
    try:
        lectures = rag_system.get_available_lectures()
        return {
            "lectures": lectures,
            "total": len(lectures)
        }
    except Exception as e:
        logger.error(f"Ошибка получения списка лекций: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# === API ENDPOINTS ДЛЯ ОПРОСОВ ===

class QuizGenerateRequest(BaseModel):
    lecture_title: str
    num_questions: int = 5

class QuizResponse(BaseModel):
    quiz: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    validation: Optional[Dict[str, Any]] = None

@app.post("/quiz/generate", response_model=QuizResponse)
async def generate_quiz(request: QuizGenerateRequest):
    """Генерация опроса по лекции"""
    if not quiz_system:
        raise HTTPException(status_code=503, detail="Система генерации опросов не инициализирована")
    
    try:
        if request.num_questions < 1 or request.num_questions > 20:
            raise HTTPException(status_code=400, detail="Количество вопросов должно быть от 1 до 20")
        
        logger.info(f"Генерация опроса: лекция='{request.lecture_title}', вопросов={request.num_questions}")
        
        result = quiz_system.generate_quiz(request.lecture_title, request.num_questions)
        
        if 'error' in result:
            return QuizResponse(error=result['error'])
        
        # Валидируем сгенерированный опрос
        validation = quiz_system.validate_quiz(result)
        
        return QuizResponse(
            quiz=result,
            validation=validation
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка генерации опроса: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/quiz/lectures")
async def get_quiz_lectures():
    """Получение списка лекций для генерации опросов"""
    if not quiz_system:
        raise HTTPException(status_code=503, detail="Система генерации опросов не инициализирована")
    
    try:
        lectures = quiz_system.get_available_lectures()
        return {
            "lectures": lectures,
            "total": len(lectures)
        }
    except Exception as e:
        logger.error(f"Ошибка получения списка лекций для опросов: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/quiz/model")
async def get_quiz_model():
    """Получение информации о модели, используемой для генерации опросов"""
    if not quiz_system:
        raise HTTPException(status_code=503, detail="Система генерации опросов не инициализирована")
    
    return {
        "model": quiz_system.quiz_model,
        "status": "active" if quiz_system.llm else "inactive"
    }

# === API ENDPOINTS ДЛЯ ОЦЕНКИ КАЧЕСТВА ===

class EvaluateRequest(BaseModel):
    query: str
    response: str
    rag_context: str
    gt_answer: Optional[str] = None

class BatchEvaluateRequest(BaseModel):
    dataset_path: Optional[str] = "evaluation/test_dataset.json"
    limit_questions: Optional[int] = None  # для ускорения прогона

@app.post("/evaluate")
async def evaluate_quality(request: EvaluateRequest):
    """Оценка качества ответа"""
    if not quality_evaluator:
        raise HTTPException(status_code=503, detail="Система оценки качества не инициализирована")
    
    try:
        result = quality_evaluator.evaluate_response(
            query=request.query,
            response=request.response,
            rag_context=request.rag_context,
            gt_answer=request.gt_answer
        )
        return result
    except Exception as e:
        logger.error(f"Ошибка оценки качества: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate/batch")
async def evaluate_batch(request: BatchEvaluateRequest):
    """Батч-оценка по тестовому датасету (заполняет БД метрик и создаёт отчёт)."""
    if not quality_evaluator or not rag_system:
        raise HTTPException(status_code=503, detail="Оценщик или RAG не инициализированы")
    try:
        import json
        from datetime import datetime
        ds_path = request.dataset_path or "evaluation/test_dataset.json"
        with open(ds_path, 'r', encoding='utf-8') as f:
            data = json.load(f).get('data', [])

        total = 0
        evaluated = 0

        # Регистрируем технический диалог для корректной агрегации
        if metrics_collector:
            metrics_collector.track_dialog(
                dialog_id="batch",
                model_name=rag_system.model_name,
                prompt_id="batch",
                lecture_filter="all",
                metadata={"dataset_path": ds_path}
            )
        for lecture in data:
            qas = lecture.get('qas', [])
            for qa in qas[: request.limit_questions or len(qas)]:
                total += 1
                query = qa.get('query', '')
                gt = qa.get('gt_answer', '')
                # Получаем ответ RAG
                result = rag_system.ask_question(query)
                answer = result.get('answer', '')
                rag_ctx = " ".join([s.get('content', '') for s in result.get('sources', [])])
                eval_res = quality_evaluator.evaluate_response(query=query, response=answer, rag_context=rag_ctx, gt_answer=gt)
                if metrics_collector:
                    message_id = f"batch_{int(datetime.now().timestamp()*1000)}_{evaluated}"
                    # Сохраняем сообщение, чтобы JOIN в агрегаторе находил строки
                    metrics_collector.track_message(
                        dialog_id="batch",
                        message_id=message_id,
                        role="assistant",
                        content=answer,
                        rag_context_length=len(rag_ctx) if rag_ctx else 0,
                        response_time_ms=None
                    )
                    if eval_res.get('metrics'):
                        metrics_collector.track_quality_metrics(message_id=message_id, dialog_id="batch", metrics=eval_res['metrics'])
                evaluated += 1

        # Генерируем ежедневный отчёт
        report_file = ""
        if report_generator and metrics_collector:
            report_file = report_generator.generate_daily_report(metrics_collector)

        return {
            "total_questions": total,
            "evaluated": evaluated,
            "report_file": report_file
        }
    except Exception as e:
        logger.error(f"Ошибка батч-оценки: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# === GRID БАТЧ: модели × промпты ===
class GridEvaluateRequest(BaseModel):
    models: Optional[List[str]] = None
    prompt_ids: Optional[List[str]] = None
    limit_questions: Optional[int] = None


@app.post("/evaluate/grid")
async def evaluate_grid(request: GridEvaluateRequest):
    """Батч-оценка по сетке моделей × промптов."""
    if not quality_evaluator or not rag_system:
        raise HTTPException(status_code=503, detail="Оценщик или RAG не инициализированы")

    try:
        import json
        from datetime import datetime

        # Модели по умолчанию
        default_models = [
            "phi3:mini",
            "llama3.2:3b",
            "qwen2.5:7b-instruct",
            "gemma3:12b",
        ]
        models = request.models or default_models

        # Промпты по умолчанию — все из PromptManager
        if not prompt_manager:
            raise HTTPException(status_code=503, detail="Менеджер промптов не инициализирован")
        prompts_all = prompt_manager.get_all_prompts()
        default_prompt_ids = [p.get("system_prompt_id") for p in prompts_all]
        prompt_ids = request.prompt_ids or default_prompt_ids
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="Нет доступных промптов")

        # Загружаем датасет
        ds_path = "evaluation/test_dataset.json"
        with open(ds_path, 'r', encoding='utf-8') as f:
            data = json.load(f).get('data', [])
        rows: List[Dict[str, Any]] = []
        for lecture in data:
            for qa in lecture.get('qas', []):
                rows.append({
                    "query": qa.get('query', ''),
                    "gt": qa.get('gt_answer', ''),
                    "lecture": lecture.get('lecture', 'all'),
                })
        if request.limit_questions:
            rows = rows[: request.limit_questions]
        if not rows:
            raise HTTPException(status_code=400, detail="Нет данных для оценки")

        evaluated = 0
        total = len(rows) * max(1, len(models)) * max(1, len(prompt_ids))
        
        # Список dialog_id для этой попытки (для генерации отчета)
        grid_dialog_ids = []
        
        # Создаём директорию для логов грида с датой
        import os
        from pathlib import Path
        date_str = datetime.now().strftime("%Y-%m-%d")
        log_base_dir = Path("analytics/grid_logs")
        log_date_dir = log_base_dir / date_str
        log_date_dir.mkdir(parents=True, exist_ok=True)
        
        # Определяем номер попытки (считаем существующие файлы за день)
        existing_logs = list(log_date_dir.glob("grid_attempt_*.log"))
        attempt_num = len(existing_logs) + 1
        
        # Создаём файл логов для этого запуска
        log_filename = log_date_dir / f"grid_attempt_{attempt_num}.log"
        
        # Создаём директорию для диалогов с датой и номером попытки
        dialogs_base_dir = Path("analytics/dialogs")
        dialogs_date_dir = dialogs_base_dir / date_str
        dialogs_attempt_dir = dialogs_date_dir / f"attempt_{attempt_num}"
        dialogs_attempt_dir.mkdir(parents=True, exist_ok=True)
        
        grid_logger = logging.getLogger("grid_evaluation")
        grid_logger.setLevel(logging.INFO)
        
        # Создаём file handler для логов грида
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        grid_logger.addHandler(file_handler)
        
        grid_logger.info("=" * 80)
        grid_logger.info("🚀 НАЧАЛО ГРИД-ПРОГОНА")
        grid_logger.info(f"Дата: {date_str}")
        grid_logger.info(f"Попытка: #{attempt_num}")
        grid_logger.info(f"Модели: {models}")
        grid_logger.info(f"Промпты: {prompt_ids}")
        grid_logger.info(f"Вопросов: {len(rows)}")
        grid_logger.info(f"Всего комбинаций: {len(models) * len(prompt_ids)}")
        grid_logger.info(f"Всего вопросов: {total}")
        grid_logger.info(f"Лог файл: {log_filename}")
        grid_logger.info(f"Диалоги: {dialogs_attempt_dir}")
        grid_logger.info("=" * 80)

        for model_name, prompt_id in product(models, prompt_ids):
            combo_num = evaluated // len(rows) + 1
            grid_logger.info("")
            grid_logger.info("-" * 80)
            grid_logger.info(f"📊 КОМБИНАЦИЯ #{combo_num}: {model_name} + {prompt_id}")
            grid_logger.info("-" * 80)
            # Переключаем модель
            try:
                old_model = rag_system.model_name
                rag_system.model_name = model_name
                grid_logger.info(f"🔄 Переключение модели: {old_model} -> {model_name}")
                
                # Переинициализируем LLM (создаём новый объект для сброса состояния)
                if hasattr(rag_system, "_init_llm"):
                    import time
                    llm_start = time.time()
                    rag_system._init_llm()
                    llm_time = time.time() - llm_start
                    grid_logger.info(f"✅ LLM переинициализирована за {llm_time:.2f}с")
                else:
                    grid_logger.warning(f"⚠️ Метод _init_llm недоступен для переключения модели")
            except Exception as e:
                grid_logger.error(f"❌ Не удалось переключить модель на {model_name}: {e}", exc_info=True)
                logger.error(f"Не удалось переключить модель на {model_name}: {e}")
                continue  # Пропускаем эту модель, если не удалось переключить

            # Переключаем промпт и получаем его текст
            system_prompt_text = None
            try:
                prompt_manager.set_current_prompt(prompt_id)
                system_prompt_text = prompt_manager.get_prompt(prompt_id)
                if system_prompt_text:
                    prompt_preview = system_prompt_text[:200].replace('\n', ' ')
                    grid_logger.info(f"✅ Промпт установлен: {prompt_id} ({len(system_prompt_text)} символов)")
                    grid_logger.debug(f"Промпт превью: {prompt_preview}...")
                else:
                    grid_logger.warning(f"⚠️ Промпт {prompt_id} не найден или пуст")
            except Exception as e:
                grid_logger.error(f"❌ Не удалось установить промпт {prompt_id}: {e}", exc_info=True)
                logger.warning(f"Не удалось установить промпт {prompt_id}: {e}")

            # Пересоздаём QA цепочку с новым LLM и промптом (критично для сброса состояния)
            try:
                import time
                chain_start = time.time()
                if hasattr(rag_system, "update_qa_chain"):
                    rag_system.update_qa_chain(system_prompt=system_prompt_text)
                else:
                    # Fallback: используем _init_qa_chain напрямую
                    rag_system._init_qa_chain(system_prompt=system_prompt_text)
                chain_time = time.time() - chain_start
                
                # Проверяем, что qa_chain действительно создан
                if not rag_system.qa_chain:
                    grid_logger.error(f"❌ QA цепочка не создана после пересоздания для {model_name} + {prompt_id}")
                    grid_logger.error(f"   LLM доступен: {rag_system.llm is not None}")
                    grid_logger.error(f"   Vectorstore доступен: {rag_system.vectorstore is not None}")
                    logger.error(f"QA цепочка не создана для {model_name} + {prompt_id}")
                    continue
                
                # Дополнительная проверка: пытаемся вызвать retriever напрямую
                try:
                    if hasattr(rag_system.qa_chain, 'retriever'):
                        test_retrieve = rag_system.qa_chain.retriever.get_relevant_documents("тест")
                        grid_logger.debug(f"   Retriever тест: нашёл {len(test_retrieve)} документов")
                except Exception as ret_test_e:
                    grid_logger.warning(f"   ⚠️ Проблема с retriever: {ret_test_e}")
                
                # Проверяем, что vectorstore не пуст
                try:
                    stats = rag_system.get_stats()
                    if stats.get("total_documents", 0) == 0:
                        grid_logger.warning(f"⚠️ Vectorstore пуст для {model_name} + {prompt_id}")
                except Exception as stats_e:
                    grid_logger.warning(f"⚠️ Не удалось проверить статистику vectorstore: {stats_e}")
                
                grid_logger.info(f"✅ QA цепочка пересоздана за {chain_time:.2f}с")
            except Exception as e:
                grid_logger.error(f"❌ Ошибка пересоздания QA цепочки для {model_name} + {prompt_id}: {e}", exc_info=True)
                logger.error(f"Ошибка пересоздания QA цепочки для {model_name} + {prompt_id}: {e}")
                continue  # Пропускаем эту комбинацию, если не удалось пересоздать цепочку

            # Отметим конфигурацию как отдельный диалог
            cfg_dialog_id = f"grid:{model_name}:{prompt_id}"
            grid_dialog_ids.append(cfg_dialog_id)  # Сохраняем для отчета
            if metrics_collector:
                metrics_collector.track_dialog(
                    dialog_id=cfg_dialog_id,
                    model_name=model_name,
                    prompt_id=prompt_id,
                    lecture_filter="all",
                    metadata={"grid": True, "dataset_path": ds_path, "attempt_num": attempt_num, "date": date_str}
                )

            question_start_idx = evaluated
            # Собираем результаты для батчинга оценки
            batch_evaluations = []
            batch_results = []
            
            for idx, row in enumerate(rows):
                query = row["query"]
                gt = row["gt"]
                question_num = idx + 1
                
                grid_logger.info(f"")
                grid_logger.info(f"  📝 Вопрос {question_num}/{len(rows)}: {query[:100]}...")
                
                try:
                    import time
                    q_start = time.time()
                    result = rag_system.ask_question(query)
                    q_time = time.time() - q_start
                    
                    answer = result.get('answer', '')
                    sources = result.get('sources', [])
                    rag_ctx = " ".join([s.get('content', '') for s in sources])
                    metrics = result.get('_metrics', {})
                    
                    # Если была ошибка, но источники найдены, логируем это
                    if result.get('error') and len(sources) > 0:
                        grid_logger.warning(f"    ⚠️ Была ошибка при получении ответа, но источники найдены через fallback")
                    
                    # Логируем метрики ответа
                    answer_length = len(answer)
                    context_length = len(rag_ctx)
                    num_sources = len(sources)
                    response_time = metrics.get('response_time', q_time)
                    
                    grid_logger.info(f"    ⏱️  Время ответа: {response_time:.2f}с")
                    grid_logger.info(f"    📏 Размер ответа: {answer_length} символов")
                    grid_logger.info(f"    📚 Источников: {num_sources}, контекст: {context_length} символов")
                    
                    # КРИТИЧНО: Если нет источников, логируем подробную информацию
                    if num_sources == 0:
                        grid_logger.error(f"    ❌ НЕТ ИСТОЧНИКОВ для вопроса: {query}")
                        try:
                            # Проверяем vectorstore
                            stats = rag_system.get_stats()
                            total_docs = stats.get("total_documents", 0)
                            grid_logger.error(f"    📊 Vectorstore содержит {total_docs} документов")
                            
                            # Пробуем прямой поиск для диагностики
                            if rag_system.vectorstore:
                                test_docs = rag_system.vectorstore.similarity_search(query, k=3)
                                grid_logger.info(f"    🔍 Прямой similarity_search нашёл {len(test_docs)} документов")
                                if len(test_docs) > 0:
                                    grid_logger.info(f"    📄 Первый найденный документ: {test_docs[0].page_content[:100]}...")
                        except Exception as diag_e:
                            grid_logger.error(f"    ❌ Ошибка диагностики: {diag_e}")
                    
                    # Проверяем качество ответа
                    if answer_length < 50:
                        grid_logger.warning(f"    ⚠️  Очень короткий ответ ({answer_length} символов)")
                    if answer_length > 5000:
                        grid_logger.warning(f"    ⚠️  Очень длинный ответ ({answer_length} символов)")
                    if not answer.strip():
                        grid_logger.error(f"    ❌ Пустой ответ!")
                    
                    # Сохраняем данные для батчинга оценки
                    batch_evaluations.append({
                        "query_id": f"{model_name}_{prompt_id}_{idx}",
                        "query": query,
                        "response": answer,
                        "rag_context": rag_ctx,
                        "gt_answer": gt,
                        "retrieved_docs": [{"doc_id": s.get("source", "unknown"), "text": s.get("content", "")} for s in sources]
                    })
                    batch_results.append({
                        "idx": idx,
                        "query": query,
                        "answer": answer,
                        "rag_ctx": rag_ctx,
                        "gt": gt,
                        "sources": sources,
                        "response_time": response_time,
                        "answer_length": answer_length,
                        "context_length": context_length,
                        "num_sources": num_sources
                    })
                    
                    evaluated += 1
                    grid_logger.info(f"    ✅ Вопрос {question_num} обработан успешно")
                    
                except Exception as e:
                    grid_logger.error(f"    ❌ Ошибка при обработке вопроса {question_num}: {e}", exc_info=True)
                    logger.error(f"Grid eval error model={model_name} prompt={prompt_id} question={idx}: {e}")
                    continue
            
            # Батчинг оценки для ускорения
            grid_logger.info("")
            grid_logger.info(f"  📊 Батчинг оценки для {len(batch_evaluations)} ответов...")
            eval_start = time.time()
            
            if batch_evaluations and quality_evaluator:
                try:
                    batch_eval_result = quality_evaluator.batch_evaluate(batch_evaluations)
                    eval_time = time.time() - eval_start
                    grid_logger.info(f"  ✅ Батчинг оценки завершён за {eval_time:.2f}с")
                    
                    # Извлекаем метрики для каждого ответа
                    detailed_results = batch_eval_result.get("detailed_results", {})
                    for i, batch_result in enumerate(batch_results):
                        query_id = batch_evaluations[i]["query_id"]
                        metrics_dict = quality_evaluator.extract_metrics(detailed_results, query_id)
                        
                        f1 = metrics_dict.get('f1', 0)
                        precision = metrics_dict.get('precision', 0)
                        recall = metrics_dict.get('recall', 0)
                        hallucination = metrics_dict.get('hallucination', 0)
                        faithfulness = metrics_dict.get('faithfulness', 0)
                        
                        # Улучшенное логирование для диагностики F1=0
                        if f1 == 0:
                            grid_logger.warning(f"    ⚠️  F1=0 для вопроса: {batch_result['query'][:60]}...")
                            grid_logger.warning(f"       P={precision:.1f}%, R={recall:.1f}%, H={hallucination:.1f}%")
                            if recall == 0:
                                grid_logger.warning(f"       ❌ Recall=0: ответ не содержит информацию из gt_answer")
                                grid_logger.debug(f"       GT: {batch_result['gt'][:100]}...")
                                grid_logger.debug(f"       Response: {batch_result['answer'][:100]}...")
                            if precision == 0:
                                grid_logger.warning(f"       ❌ Precision=0: ответ содержит неверную информацию")
                        else:
                            grid_logger.info(f"    📊 Метрики: F1={f1:.1f}%, P={precision:.1f}%, R={recall:.1f}%, "
                                           f"H={hallucination:.1f}%, F={faithfulness:.1f}%")
                        
                        if metrics_collector:
                            message_id = f"grid_{model_name}_{prompt_id}_{int(datetime.now().timestamp()*1000)}_{batch_result['idx']}"
                            metrics_collector.track_message(
                                dialog_id=cfg_dialog_id,
                                message_id=message_id,
                                role="assistant",
                                content=batch_result['answer'],
                                rag_context_length=batch_result['context_length'],
                                response_time_ms=None,
                            )
                            metrics_collector.track_quality_metrics(
                                message_id=message_id,
                                dialog_id=cfg_dialog_id,
                                metrics=metrics_dict
                            )
                        
                        # Сохраняем диалоговый элемент в JSON
                        try:
                            import json as _json
                            rec = {
                                "timestamp": int(datetime.now().timestamp()*1000),
                                "model": model_name,
                                "prompt_id": prompt_id,
                                "query": batch_result['query'],
                                "gt_answer": batch_result['gt'],
                                "response": batch_result['answer'],
                                "rag_context": batch_result['rag_ctx'],
                                "metrics": metrics_dict
                            }
                            fname = f"{int(datetime.now().timestamp()*1000)}_{model_name.replace(':','_')}_{prompt_id}_{batch_result['idx']}.json"
                            dialog_file = dialogs_attempt_dir / fname
                            with open(dialog_file, 'w', encoding='utf-8') as jf:
                                _json.dump(rec, jf, ensure_ascii=False, indent=2)
                        except Exception as _e:
                            logger.warning(f"Не удалось сохранить JSON диалога: {_e}")
                except Exception as batch_e:
                    grid_logger.error(f"  ❌ Ошибка батчинга оценки: {batch_e}", exc_info=True)
                    # Fallback: индивидуальная оценка
                    grid_logger.warning(f"  ⚠️  Переход на индивидуальную оценку...")
                    for batch_result in batch_results:
                        try:
                            eval_res = quality_evaluator.evaluate_response(
                                query=batch_result['query'],
                                response=batch_result['answer'],
                                rag_context=batch_result['rag_ctx'],
                                gt_answer=batch_result['gt'],
                            )
                            metrics_dict = eval_res.get('metrics', {})
                            
                            if metrics_collector:
                                message_id = f"grid_{model_name}_{prompt_id}_{int(datetime.now().timestamp()*1000)}_{batch_result['idx']}"
                                metrics_collector.track_message(
                                    dialog_id=cfg_dialog_id,
                                    message_id=message_id,
                                    role="assistant",
                                    content=batch_result['answer'],
                                    rag_context_length=batch_result['context_length'],
                                    response_time_ms=None,
                                )
                                if eval_res.get('metrics'):
                                    metrics_collector.track_quality_metrics(
                                        message_id=message_id,
                                        dialog_id=cfg_dialog_id,
                                        metrics=eval_res['metrics']
                                    )
                            
                            # Сохраняем диалоговый элемент в JSON
                            try:
                                import json as _json
                                rec = {
                                    "timestamp": int(datetime.now().timestamp()*1000),
                                    "model": model_name,
                                    "prompt_id": prompt_id,
                                    "query": batch_result['query'],
                                    "gt_answer": batch_result['gt'],
                                    "response": batch_result['answer'],
                                    "rag_context": batch_result['rag_ctx'],
                                    "metrics": eval_res.get('metrics', {})
                                }
                                fname = f"{int(datetime.now().timestamp()*1000)}_{model_name.replace(':','_')}_{prompt_id}_{batch_result['idx']}.json"
                                dialog_file = dialogs_attempt_dir / fname
                                with open(dialog_file, 'w', encoding='utf-8') as jf:
                                    _json.dump(rec, jf, ensure_ascii=False, indent=2)
                            except Exception as _e:
                                logger.warning(f"Не удалось сохранить JSON диалога: {_e}")
                        except Exception as _e:
                            logger.warning(f"Ошибка индивидуальной оценки: {_e}")
            
            # Подведение итогов для этой комбинации
            combo_questions = len(rows)
            grid_logger.info("")
            grid_logger.info(f"  ✅ Комбинация {model_name} + {prompt_id} завершена: {combo_questions} вопросов")

        report_file = ""
        if report_generator and metrics_collector and grid_dialog_ids:
            report_file = report_generator.generate_grid_run_report(
                metrics_collector, 
                grid_dialog_ids, 
                date_str, 
                attempt_num
            )
            grid_logger.info(f"📄 Отчёт попытки сохранён: {report_file}")

        # Итоговая статистика
        grid_logger.info("")
        grid_logger.info("=" * 80)
        grid_logger.info("🏁 ЗАВЕРШЕНИЕ ГРИД-ПРОГОНА")
        grid_logger.info(f"Всего вопросов: {total}")
        grid_logger.info(f"Обработано: {evaluated}")
        if total > 0:
            grid_logger.info(f"Успешно: {evaluated}/{total} ({evaluated/total*100:.1f}%)")
        grid_logger.info(f"Лог файл: {log_filename}")
        grid_logger.info(f"Диалоги сохранены в: {dialogs_attempt_dir}")
        grid_logger.info("=" * 80)
        
        # Закрываем file handler
        grid_logger.removeHandler(file_handler)
        file_handler.close()

        return {
            "total_questions": total,
            "evaluated": evaluated,
            "models": models,
            "prompt_ids": prompt_ids,
            "report_file": report_file,
            "log_file": str(log_filename),
            "dialogs_dir": str(dialogs_attempt_dir),
            "attempt_num": attempt_num,
            "date": date_str
        }
    except Exception as e:
        logger.error(f"Ошибка grid-оценки: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# === API ENDPOINTS ДЛЯ УПРАВЛЕНИЯ ПРОМПТАМИ ===

@app.get("/prompts")
async def get_prompts():
    """Получение списка всех промптов"""
    if not prompt_manager:
        raise HTTPException(status_code=503, detail="Менеджер промптов не инициализирован")
    
    try:
        prompts = prompt_manager.get_all_prompts()
        current = prompt_manager.current_prompt_id
        return {
            "prompts": prompts,
            "current_prompt_id": current
        }
    except Exception as e:
        logger.error(f"Ошибка получения промптов: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/prompts/current")
async def get_current_prompt():
    """Получение текущего промпта"""
    if not prompt_manager:
        raise HTTPException(status_code=503, detail="Менеджер промптов не инициализирован")
    
    try:
        prompt_text = prompt_manager.get_prompt()
        prompt_info = prompt_manager.get_prompt_info()
        return {
            "prompt": prompt_text,
            "info": prompt_info
        }
    except Exception as e:
        logger.error(f"Ошибка получения текущего промпта: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/prompts/set")
async def set_prompt(prompt_id: str):
    """Установка текущего промпта"""
    if not prompt_manager:
        raise HTTPException(status_code=503, detail="Менеджер промптов не инициализирован")
    
    try:
        success = prompt_manager.set_current_prompt(prompt_id)
        if success:
            return {"success": True, "message": f"Промпт {prompt_id} установлен"}
        else:
            raise HTTPException(status_code=404, detail=f"Промпт {prompt_id} не найден")
    except Exception as e:
        logger.error(f"Ошибка установки промпта: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/prompts/reload")
async def reload_prompts():
    """Перезагрузка промптов из файла"""
    if not prompt_manager:
        raise HTTPException(status_code=503, detail="Менеджер промптов не инициализирован")
    
    try:
        success = prompt_manager.reload_prompts()
        if success:
            return {"success": True, "message": "Промпты перезагружены", "count": len(prompt_manager.prompts)}
        else:
            raise HTTPException(status_code=500, detail="Ошибка перезагрузки промптов")
    except Exception as e:
        logger.error(f"Ошибка перезагрузки промптов: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# === API ENDPOINTS ДЛЯ АНАЛИТИКИ ===

@app.get("/analytics/metrics")
async def get_metrics(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    model_name: Optional[str] = None,
    prompt_id: Optional[str] = None
):
    """Получение агрегированных метрик"""
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Сборщик метрик не инициализирован")
    
    try:
        metrics = metrics_collector.get_aggregated_metrics(
            start_date=start_date,
            end_date=end_date,
            model_name=model_name,
            prompt_id=prompt_id
        )
        return metrics
    except Exception as e:
        logger.error(f"Ошибка получения метрик: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analytics/models")
async def compare_models():
    """Сравнение моделей"""
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Сборщик метрик не инициализирован")
    
    try:
        comparison = metrics_collector.get_model_comparison()
        return comparison
    except Exception as e:
        logger.error(f"Ошибка сравнения моделей: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analytics/prompts")
async def compare_prompts():
    """Сравнение промптов"""
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Сборщик метрик не инициализирован")
    
    try:
        comparison = metrics_collector.get_prompt_comparison()
        return comparison
    except Exception as e:
        logger.error(f"Ошибка сравнения промптов: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analytics/reports/daily")
async def generate_daily_report(date: Optional[str] = None):
    """Генерация ежедневного отчета"""
    if not report_generator or not metrics_collector:
        raise HTTPException(status_code=503, detail="Генератор отчетов не инициализирован")
    
    try:
        filename = report_generator.generate_daily_report(metrics_collector, date)
        if filename:
            return {"success": True, "filename": filename}
        else:
            raise HTTPException(status_code=500, detail="Ошибка генерации отчета")
    except Exception as e:
        logger.error(f"Ошибка генерации отчета: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analytics/reports/weekly")
async def generate_weekly_report(week_start: Optional[str] = None):
    """Генерация еженедельного отчета"""
    if not report_generator or not metrics_collector:
        raise HTTPException(status_code=503, detail="Генератор отчетов не инициализирован")
    
    try:
        filename = report_generator.generate_weekly_report(metrics_collector, week_start)
        if filename:
            return {"success": True, "filename": filename}
        else:
            raise HTTPException(status_code=500, detail="Ошибка генерации отчета")
    except Exception as e:
        logger.error(f"Ошибка генерации отчета: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# === Диалоги и сообщения ===
@app.get("/analytics/dialogs")
async def list_dialogs(limit: int = 100):
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Сборщик метрик не инициализирован")
    try:
        return metrics_collector.list_dialogs(limit=limit)
    except Exception as e:
        logger.error(f"Ошибка получения списка диалогов: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analytics/dialogs/{dialog_id}")
async def get_dialog(dialog_id: str):
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Сборщик метрик не инициализирован")
    try:
        return metrics_collector.get_dialog_with_messages(dialog_id)
    except Exception as e:
        logger.error(f"Ошибка получения диалога: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("Запуск RAG API сервера...")
    print("API будет доступен по адресу: http://127.0.0.1:8000")
    print("Документация: http://127.0.0.1:8000/docs")
    
    uvicorn.run(
        "rag_api_server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )
