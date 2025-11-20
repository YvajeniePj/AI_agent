#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Улучшенная RAG система для образовательного ассистента
Оптимизирована для точного извлечения определений и формул
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
import logging

# Для семантической проверки на галлюцинации
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    logging.warning("sentence-transformers не установлен. Post-processing будет ограничен.")

# Для re-ranking (опционально)
try:
    from FlagEmbedding import FlagReranker
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self, 
                 ollama_url: str = "http://127.0.0.1:11434",
                 model_name: str = "phi3:mini",
                 persist_directory: str = "./chroma_db",
                 use_post_processing: bool = True,
                 semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Инициализация RAG системы
        
        Args:
            ollama_url: URL Ollama сервера
            model_name: Название модели
            persist_directory: Директория для сохранения векторной базы
            use_post_processing: Использовать post-processing для удаления галлюцинаций
            semantic_model: Модель для семантической проверки (sentence-transformers)
        """
        self.ollama_url = ollama_url
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.use_post_processing = use_post_processing
        
        # Инициализация семантической модели для post-processing
        self.semantic_model = None
        if use_post_processing and SEMANTIC_AVAILABLE:
            try:
                self.semantic_model = SentenceTransformer(semantic_model)
                logger.info(f"Семантическая модель для post-processing загружена: {semantic_model}")
            except Exception as e:
                logger.warning(f"Не удалось загрузить семантическую модель для post-processing: {e}")
                self.semantic_model = None
        
        # Создаем директорию для базы данных
        os.makedirs(persist_directory, exist_ok=True)
        
        # Инициализируем компоненты
        self._init_embeddings()
        self._init_llm()
        self._init_vectorstore()
        self._init_reranker()
        self._init_qa_chain()
        
    def _init_embeddings(self):
        """Инициализация эмбеддингов через Ollama (без sentence-transformers)."""
        try:
            # Требуется: ollama pull nomic-embed-text
            self.embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=self.ollama_url)
            logger.info("Эмбеддинги инициализированы (Ollama: nomic-embed-text)")
        except Exception as e:
            logger.error(f"Ошибка инициализации эмбеддингов (Ollama): {e}")
            self.embeddings = None
            
    def _init_llm(self):
        """Инициализация языковой модели"""
        try:
            old_model = getattr(self, 'llm', None)
            old_model_name = getattr(self, 'model_name', 'unknown')
            if old_model:
                logger.info(f"🔄 Пересоздание LLM: {old_model_name} -> {self.model_name}")
            else:
                logger.info(f"🆕 Инициализация LLM: {self.model_name}")
            
            self.llm = OllamaLLM(
                base_url=self.ollama_url,
                model=self.model_name,
                temperature=0.7
            )
            logger.info(f"✅ LLM инициализирована: {self.model_name} (base_url={self.ollama_url})")
        except Exception as e:
            logger.error(f"❌ Ошибка инициализации LLM для модели {self.model_name}: {e}", exc_info=True)
            self.llm = None
            
    def _init_vectorstore(self):
        """Инициализация векторного хранилища"""
        try:
            if not self.embeddings:
                raise RuntimeError("Эмбеддинги не инициализированы — Chroma нельзя создать без embedding_function")

            # Всегда инициализируем через LangChain Chroma с embedding_function=BGE-M3
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name="lectures"
            )
            logger.info("Векторное хранилище инициализировано")
        except Exception as e:
            logger.error(f"Ошибка инициализации векторного хранилища: {e}")
            self.vectorstore = None

    def clear_vectorstore(self):
        """Очистка векторного хранилища для предотвращения дублирования"""
        try:
            if self.vectorstore and hasattr(self.vectorstore, '_client'):
                # Удаляем коллекцию
                self.vectorstore._client.delete_collection("lectures")
                logger.info("Коллекция очищена")
                
                # Пересоздаем коллекцию
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings,
                    collection_name="lectures"
                )
                logger.info("Коллекция пересоздана")
                return True
            else:
                logger.warning("Векторное хранилище не инициализировано")
                return False
        except Exception as e:
            logger.error(f"Ошибка очистки векторного хранилища: {e}")
            return False
            
    def _init_reranker(self):
        """Инициализация re-ranker для улучшения точности"""
        if RERANKER_AVAILABLE:
            try:
                self.reranker = FlagReranker("BAAI/bge-reranker-base", use_fp16=True)
                logger.info("Re-ranker инициализирован")
            except Exception as e:
                logger.warning(f"Re-ranker не инициализирован: {e}")
                self.reranker = None
        else:
            logger.info("Re-ranker недоступен (установи FlagEmbedding для улучшения точности)")
            self.reranker = None
            
    def _init_qa_chain(self, system_prompt: Optional[str] = None):
        """Инициализация цепочки вопрос-ответ
        
        Args:
            system_prompt: Опциональный системный промпт. Если не указан, используется базовый.
        """
        if not self.llm or not self.vectorstore:
            logger.warning("QA цепочка не инициализирована - отсутствуют LLM или векторное хранилище")
            self.qa_chain = None
            return
            
        try:
            # Базовый промпт-шаблон
            base_template = """Ты - AI-ассистент для образовательных целей. Ты помогаешь студентам разбираться с материалами лекций по машинному обучению и анализу данных.

Используй следующий контекст для ответа на вопрос:

Контекст: {context}

Вопрос: {question}

Твои обязанности:
- Отвечать строго на основе предоставленного контекста
- Если информации в контексте недостаточно, так и скажи
- Задавать уточняющие вопросы для проверки понимания
- Предлагать упражнения и практические задания
- Объяснять сложные концепции простым языком

ВАЖНО: СНАЧАЛА ДАЙ ПОЛНЫЙ ОТВЕТ ПО КОНТЕКСТУ (цельный и самодостаточный), А ЗАТЕМ ДОБАВЬ СТРОКУ 'Вопрос для проверки:' с одним коротким вопросом-проверкой. Никогда не начинай ответ с проверочного вопроса.

Ответ:"""
            
            # Если передан системный промпт, используем его
            if system_prompt:
                # Экранируем фигурные скобки в промпте (кроме {context} и {question})
                # Заменяем все одинарные фигурные скобки на двойные для экранирования
                escaped_prompt = system_prompt.replace("{", "{{").replace("}", "}}")
                # Возвращаем обратно {context} и {question}
                escaped_prompt = escaped_prompt.replace("{{context}}", "{context}").replace("{{question}}", "{question}")
                
                # Объединяем системный промпт с шаблоном контекста
                prompt_template = f"""{escaped_prompt}

Используй следующий контекст из лекций для ответа на вопрос:

Контекст: {{context}}

Вопрос: {{question}}

ВАЖНО: СНАЧАЛА ДАЙ ПОЛНЫЙ ОТВЕТ ПО КОНТЕКСТУ (цельный и самодостаточный), А ЗАТЕМ ДОБАВЬ СТРОКУ 'Вопрос для проверки:' с одним коротким вопросом-проверкой. Никогда не начинай ответ с проверочного вопроса.

Ответ:"""
            else:
                prompt_template = base_template

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            # Создаем цепочку RAG
            # ВАЖНО: Создаём новый retriever каждый раз для гарантии, что он использует актуальный vectorstore
            # Используем search_kwargs без score_threshold для получения результатов даже при низкой релевантности
            retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={
                    "k": 5,  # Увеличиваем до 5 для более полного контекста
                    # Не используем score_threshold, чтобы получать результаты даже при низкой релевантности
                }
            )
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            
            # Тестируем retriever сразу после создания
            try:
                test_docs = retriever.get_relevant_documents("тест")
                logger.debug(f"Retriever тест: нашёл {len(test_docs)} документов для тестового запроса")
            except Exception as test_e:
                logger.warning(f"⚠️ Ошибка тестирования retriever: {test_e}")
            
            # Проверяем, что vectorstore не пуст
            try:
                stats = self.get_stats()
                total_docs = stats.get("total_documents", 0)
                if total_docs == 0:
                    logger.warning(f"⚠️ Vectorstore пуст при создании QA цепочки (total_documents=0)")
                else:
                    logger.debug(f"Vectorstore содержит {total_docs} документов")
            except Exception as stats_e:
                logger.warning(f"⚠️ Не удалось проверить статистику vectorstore: {stats_e}")
            
            prompt_info = f"с системным промптом ({len(system_prompt)} символов)" if system_prompt else "с базовым промптом"
            logger.info(f"✅ QA цепочка инициализирована: модель={self.model_name}, {prompt_info}, k=5")
        except Exception as e:
            logger.error(f"❌ Ошибка инициализации QA цепочки: {e}", exc_info=True)
            self.qa_chain = None
    
    def update_qa_chain(self, system_prompt: Optional[str] = None):
        """Пересоздание QA цепочки с новым промптом (для смены модели/промпта в гриде)"""
        logger.info(f"🔄 Пересоздание QA цепочки: модель={self.model_name}, промпт={'указан' if system_prompt else 'не указан'}")
        self._init_qa_chain(system_prompt=system_prompt)

    def process_lecture_file(self, file_path: str, lecture_title: str = None) -> bool:
        """Улучшенная обработка файла лекции с приоритизацией"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # Полная очищенная версия для фоллбэка
            cleaned_full_text = self._clean_latex_text(content)
            
            # Извлекаем структурированный контент
            structured_content = self._extract_structured_content(content)
            
            # Обрабатываем каждый тип контента отдельно
            all_chunks = []
            
            # Определения (высший приоритет)
            for definition in structured_content['definitions']:
                all_chunks.append({
                    'text': definition,
                    'metadata': {
                        'source': file_path,
                        'title': lecture_title or Path(file_path).stem,
                        'type': 'definition',
                        'priority': 1
                    }
                })
            
            # Формулы (высокий приоритет)
            for formula in structured_content['formulas']:
                all_chunks.append({
                    'text': formula,
                    'metadata': {
                        'source': file_path,
                        'title': lecture_title or Path(file_path).stem,
                        'type': 'formula',
                        'priority': 2
                    }
                })
            
            # Теоремы
            for theorem in structured_content['theorems']:
                all_chunks.append({
                    'text': theorem,
                    'metadata': {
                        'source': file_path,
                        'title': lecture_title or Path(file_path).stem,
                        'type': 'theorem',
                        'priority': 3
                    }
                })

            # Леммы (высокий приоритет)
            for lemma in structured_content.get('lemmas', []):
                all_chunks.append({
                    'text': lemma,
                    'metadata': {
                        'source': file_path,
                        'title': lecture_title or Path(file_path).stem,
                        'type': 'lemma',
                        'priority': 2
                    }
                })

            # Семантическое разбиение по секциям LaTeX
            section_chunks = self._split_by_sections(content)
            for chunk in section_chunks:
                # Обновляем метаданные с информацией о файле
                chunk['metadata'].update({
                    'source': file_path,
                    'title': lecture_title or Path(file_path).stem,
                })
                all_chunks.append(chunk)

            # Фоллбэк: если не нашли определений/секций/лемм/теорем, то чанкнем весь текст
            if len(all_chunks) == 0 and cleaned_full_text:
                fallback_chunks = self._split_text_into_chunks(cleaned_full_text, chunk_size=800, chunk_overlap=150)
                for idx, txt in enumerate(fallback_chunks):
                    all_chunks.append({
                        'text': txt,
                        'metadata': {
                            'source': file_path,
                            'title': lecture_title or Path(file_path).stem,
                            'type': 'general',
                            'priority': 4,
                            'chunk_index': idx
                        }
                    })
            
            # Добавляем в векторную базу с правильным сохранением метаданных
            if self.vectorstore and self.embeddings:
                # Обрабатываем документы небольшими батчами для экономии памяти
                batch_size = 10  # Уменьшаем размер батча
                
                for i in range(0, len(all_chunks), batch_size):
                    batch = all_chunks[i:i+batch_size]
                    
                    # Создаем Document объекты с метаданными для батча
                    documents = []
                    for chunk in batch:
                        doc = Document(
                            page_content=chunk['text'],
                            metadata=chunk['metadata']
                        )
                        documents.append(doc)
                    
                    # Добавляем батч в векторную базу
                    self.vectorstore.add_documents(documents)
                    
                    # Принудительная очистка памяти
                    del documents
                    import gc
                    gc.collect()
                
                # Сохранение происходит автоматически при использовании persist_directory
                
                logger.info(f"Лекция '{lecture_title}' обработана: {len(all_chunks)} чанков")
                return True
            else:
                logger.error("Векторное хранилище или эмбеддинги не инициализированы")
                return False
                
        except Exception as e:
            logger.error(f"Ошибка обработки файла {file_path}: {e}")
            return False

    def _extract_structured_content(self, text: str) -> Dict[str, List[str]]:
        """Извлечение структурированного контента из LaTeX.
        Универсальный проход сверху вниз: считаем секции/подсекции и нумеруем объекты.
        Нумерация полезна, т.к. в .tex нет автогенерируемых PDF-номеров (2.1.1 и т.п.).
        """
        content: Dict[str, List[str]] = {
            'definitions': [],
            'formulas': [],
            'theorems': [],
            'lemmas': [],
            'examples': [],
            'general_text': []
        }

        # Быстрый сбор формул (не требует порядка)
        formula_patterns = [
            r'\$[^$]+\$',
            r'\\\[.*?\\\]',
            r'\\begin\{equation\}.*?\\end\{equation\}',
        ]
        for pattern in formula_patterns:
            for formula in re.findall(pattern, text, re.DOTALL):
                clean_formula = self._clean_latex_text(formula)
                if clean_formula and len(clean_formula) > 5:
                    content['formulas'].append(clean_formula)

        # Последовательный проход по секциям/подсекциям и окружениям
        token_regex = (
            r'(?:\\section\{[^}]*\})|'
            r'(?:\\subsection\{[^}]*\})|'
            r'(?:\\begin\{(lemma|theorem|definition)\}.*?\\end\{\1\})'
        )
        tokens = list(re.finditer(token_regex, text, re.DOTALL))
        section_idx = 0
        subsection_idx = 0
        counters = { 'lemma': 0, 'theorem': 0, 'definition': 0 }

        for m in tokens:
            s = m.group(0)
            if s.startswith('\\section'):
                section_idx += 1
                subsection_idx = 0
                counters = { 'lemma': 0, 'theorem': 0, 'definition': 0 }
                continue
            if s.startswith('\\subsection'):
                subsection_idx += 1
                counters = { 'lemma': 0, 'theorem': 0, 'definition': 0 }
                continue

            env = m.group(1)
            if env in ('lemma', 'theorem', 'definition'):
                counters[env] += 1
                number = f"{section_idx}.{subsection_idx}.{counters[env]}" if section_idx and subsection_idx else str(counters[env])
                cleaned = self._clean_latex_text(s)
                if not cleaned or len(cleaned) <= 20:
                    continue
                if env == 'lemma':
                    # Префиксируем номер для дальнейшего точного поиска
                    content['lemmas'].append(f"Лемма {number}. {cleaned}")
                elif env == 'theorem':
                    content['theorems'].append(f"Теорема {number}. {cleaned}")
                elif env == 'definition':
                    content['definitions'].append(f"Определение {number}. {cleaned}")

        return content

    def _clean_latex_text(self, text: str) -> str:
        """Улучшенная очистка LaTeX кода с полным сохранением математических символов"""
        # Сохраняем все математические формулы и символы
        # НЕ трогаем $...$ и $$...$$ блоки
        # НЕ трогаем математические команды
        
        # Убираем только форматирующие команды, но сохраняем математические
        text = re.sub(r'\\(?:textbf|textit|emph|text|section|subsection|begin|end|label|ref)\{[^}]*\}', '', text)
        text = re.sub(r'\\(?:textbf|textit|emph|text|section|subsection|begin|end|label|ref)', '', text)
        
        # Убираем лишние пробелы и переносы, но сохраняем структуру
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text

    def _split_by_sections(self, text: str) -> List[Dict]:
        """Семантическое разбиение по структуре LaTeX с обработкой обычного текста"""
        # Разбиваем по \section, \subsection и т.д.
        sections = re.split(r'\\(sub)*section\{([^}]*)\}', text)
        chunks = []
        current_title = "Без названия"
        
        for i in range(1, len(sections), 3):  # [prefix, 'sub', 'title', content, ...]
            level = sections[i] or ""
            title = sections[i+1]
            content = sections[i+2] if i+2 < len(sections) else ""
            
            if title:
                current_title = title
            
            if content.strip():
                # Добавляем заголовок в начало контента
                full_text = f"Раздел: {current_title}\n\n{content}"
                
                # Разбиваем длинный контент на более мелкие чанки для лучшего поиска
                if len(content) > 2000:  # Если секция слишком длинная
                    # Разбиваем по абзацам
                    paragraphs = content.split('\n\n')
                    for j, paragraph in enumerate(paragraphs):
                        if len(paragraph.strip()) > 100:  # Только значимые абзацы
                            chunk_text = f"Раздел: {current_title}\n\n{paragraph}"
                            chunks.append({
                                'text': self._clean_latex_text(chunk_text),
                                'metadata': {
                                    'section_title': current_title,
                                    'type': 'section',
                                    'priority': 4,
                                    'chunk_index': j
                                }
                            })
                else:
                    # Короткие секции не разбиваем
                    chunks.append({
                        'text': self._clean_latex_text(full_text),
                        'metadata': {
                            'section_title': current_title,
                            'type': 'section',
                            'priority': 4
                        }
                    })
        
        return chunks

    def _split_text_into_chunks(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> List[str]:
        """Разбивка текста на чанки (только для очень длинных секций)"""
        if len(text.split()) > 1000:  # Только для очень длинных секций
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            return text_splitter.split_text(text)
        else:
            return [text]  # Короткие секции не разбиваем

    def search_with_priority(self, query: str, limit: int = 5, lecture_filter: str = None) -> List[Dict[str, Any]]:
        """Улучшенный поиск с приоритизацией, re-ranking и фильтрацией по лекциям"""
        if not self.vectorstore:
            return []
        
        try:
            # Парсим запрос для извлечения метаданных
            parsed_query = self._parse_user_query(query)
            logger.info(f"Парсинг запроса: {parsed_query}")
            
            # Сначала ищем точные совпадения с учетом фильтров
            exact_matches = self._search_exact_matches(query, parsed_query, lecture_filter)
            if exact_matches:
                logger.info(f"Найдены точные совпадения: {len(exact_matches)}")
                return exact_matches[:limit]
            
            # Если точных совпадений нет, используем обычный поиск
            initial_results = self.vectorstore.similarity_search(query, k=limit * 8)
            
            # Применяем re-ranking если доступен
            if self.reranker and initial_results:
                try:
                    pairs = [(query, doc.page_content) for doc in initial_results]
                    scores = self.reranker.compute_score(pairs)
                    
                    # Сортируем по scores
                    scored_results = list(zip(initial_results, scores))
                    scored_results.sort(key=lambda x: x[1], reverse=True)
                    results = [doc for doc, score in scored_results]
                except Exception as e:
                    logger.warning(f"Ошибка re-ranking: {e}, используем обычный поиск")
                    results = initial_results
            else:
                results = initial_results
            
            # Группируем по типу и приоритету с учетом фильтров
            prioritized_results = []
            seen_content = set()
            
            for doc in results:
                content = doc.page_content.strip()
                metadata = doc.metadata
                
                if content in seen_content:
                    continue
                    
                seen_content.add(content)
                
                # Применяем фильтры
                if not self._matches_filters(metadata, parsed_query, lecture_filter):
                    continue
                
                # Приоритизация по типу контента
                priority = metadata.get('priority', 4)
                content_type = metadata.get('type', 'general')
                
                # Улучшенная проверка релевантности
                relevance_score = self._calculate_relevance_score(query, content, parsed_query, metadata)
                
                # Более гибкие пороги релевантности
                min_relevance = 0.1 if parsed_query['content_type'] else 0.2
                if relevance_score >= min_relevance:
                    prioritized_results.append({
                        'content': content,
                        'metadata': metadata,
                        'relevance_score': relevance_score,
                        'priority': priority,
                        'type': content_type
                    })
            
            # Сортируем по приоритету и релевантности
            prioritized_results.sort(key=lambda x: (x['priority'], -x['relevance_score']))
            
            # Если после строгой фильтрации ничего не осталось — делаем мягкий фоллбэк:
            # возвращаем top-k результатов по близости, прошедших только фильтр лекции.
            if not prioritized_results:
                fallback: List[Dict[str, Any]] = []
                for doc in results:
                    content = doc.page_content.strip()
                    metadata = doc.metadata
                    if not self._matches_filters(metadata, {**parsed_query, 'content_type': None, 'lecture_keywords': []}, lecture_filter):
                        continue
                    if content:
                        fallback.append({
                            'content': content,
                            'metadata': metadata,
                            'relevance_score': 0.0,
                            'priority': metadata.get('priority', 4),
                            'type': metadata.get('type', 'general')
                        })
                if fallback:
                    logger.info(f"Фоллбэк: возвращаем {min(len(fallback), limit)} результатов без строгой релевантности")
                    return fallback[:limit]

            logger.info(f"Найдено {len(prioritized_results)} релевантных результатов")
            return prioritized_results[:limit]
            
        except Exception as e:
            logger.error(f"Ошибка поиска: {e}")
            return []
    
    def _parse_user_query(self, query: str) -> Dict[str, Any]:
        """Парсинг пользовательского запроса для извлечения метаданных"""
        query_lower = query.lower()
        parsed = {
            'content_type': None,
            'number': None,
            'topic_keywords': [],
            'lecture_keywords': []
        }
        
        # Определяем тип контента
        if any(word in query_lower for word in ['лемма', 'lemma']):
            parsed['content_type'] = 'lemma'
        elif any(word in query_lower for word in ['теорема', 'theorem']):
            parsed['content_type'] = 'theorem'
        elif any(word in query_lower for word in ['определение', 'definition']):
            parsed['content_type'] = 'definition'
        
        # Извлекаем номер
        import re
        number_match = re.search(r'(\d+\.\d+\.\d+)', query)
        if number_match:
            parsed['number'] = number_match.group(1)
        
        # Извлекаем ключевые слова темы
        topic_keywords = ['регрессия', 'regression', 'машинное обучение', 'machine learning', 
                         'главные компоненты', 'principal components', 'классификация', 'classification']
        for keyword in topic_keywords:
            if keyword in query_lower:
                parsed['topic_keywords'].append(keyword)
        
        # Извлекаем ключевые слова лекций
        lecture_keywords = ['введение', 'introduction', 'регрессия', 'regression', 
                           'компоненты', 'components', 'классификация', 'classification']
        for keyword in lecture_keywords:
            if keyword in query_lower:
                parsed['lecture_keywords'].append(keyword)
        
        return parsed
    
    def _normalize_lecture_name(self, name: str) -> str:
        """Нормализует имя лекции: нижний регистр, без ведущей нумерации и лишних пробелов."""
        if not isinstance(name, str):
            return ""
        n = name.strip().lower()
        # Убираем ведущие номера вида "1. ", "2." и т.п.
        n = re.sub(r'^\s*\d+\.?\s*', '', n)
        # Сжимаем пробелы
        n = re.sub(r'\s+', ' ', n)
        return n

    def _matches_filters(self, metadata: Dict, parsed_query: Dict, lecture_filter: str) -> bool:
        """Проверка соответствия метаданных фильтрам.
        Делает фильтр по лекции устойчивым к вариантам названий (с номером/без номера).
        Ключевые слова лекции не используют жёсткую фильтрацию — только скоринг.
        """
        # Фильтр по лекции (если указан)
        if lecture_filter and lecture_filter != 'all':
            # Поддерживаем случай, если по ошибке пришёл словарь
            lf = lecture_filter
            if isinstance(lf, dict):
                lf = lf.get('display_name') or lf.get('filename') or ''
            norm_filter = self._normalize_lecture_name(str(lf))

            title = metadata.get('title', '') or ''
            norm_title = self._normalize_lecture_name(str(title))

            # Более мягкое совпадение - проверяем ключевые слова
            if norm_filter:
                # Если фильтр содержит ключевые слова лекции
                filter_keywords = norm_filter.split()
                title_keywords = norm_title.split()
                
                # Проверяем пересечение ключевых слов
                common_words = set(filter_keywords) & set(title_keywords)
                if not common_words and norm_filter not in norm_title and norm_title not in norm_filter:
                    return False
        
        # Фильтр по типу контента (если указан в запросе)
        if parsed_query['content_type']:
            content_type = metadata.get('type', '')
            if parsed_query['content_type'] != content_type:
                return False
        
        # Не отфильтровываем по lecture_keywords жёстко — это учтётся в скоринге
        return True
    
    def _calculate_relevance_score(self, query: str, content: str, parsed_query: Dict, metadata: Dict) -> float:
        """Улучшенный расчет релевантности"""
        query_lower = query.lower()
        content_lower = content.lower()
        
        score = 0.0
        
        # Базовый подсчет совпадений слов
        query_words = [word.strip('.,!?;:') for word in query_lower.split() if len(word) > 2]
        word_matches = sum(1 for word in query_words if word in content_lower)
        if query_words:
            score += (word_matches / len(query_words)) * 0.4
        
        # Бонус за точное совпадение номера
        if parsed_query['number'] and parsed_query['number'] in content:
            score += 0.3
        
        # Бонус за совпадение типа контента
        if parsed_query['content_type'] and metadata.get('type') == parsed_query['content_type']:
            score += 0.2
        
        # Бонус за совпадение темы лекции
        title = metadata.get('title', '').lower()
        if parsed_query['topic_keywords'] and any(keyword in title for keyword in parsed_query['topic_keywords']):
            score += 0.1
        
        return min(score, 1.0)  # Ограничиваем максимумом 1.0
    
    def _search_exact_matches(self, query: str, parsed_query: Dict, lecture_filter: str = None) -> List[Dict[str, Any]]:
        """Поиск точных совпадений по номеру леммы/определения с учетом фильтров"""
        try:
            if not parsed_query['number']:
                return []
            
            target_number = parsed_query['number']
            logger.info(f"Ищем точное совпадение для номера: {target_number}")
            
            # Ищем в векторном хранилище
            queries = [
                f"лемма {target_number}",
                f"Лемма {target_number}",
                f"theorem {target_number}",
                f"теорема {target_number}",
                f"определение {target_number}",
            ]
            results = []
            for q in queries:
                results.extend(self.vectorstore.similarity_search(q, k=10))
            
            exact_matches = []
            for doc in results:
                content = doc.page_content.strip()
                metadata = doc.metadata
                
                # Применяем фильтры
                if not self._matches_filters(metadata, parsed_query, lecture_filter):
                    continue
                
                # Строгая проверка: должен содержать номер и правильный тип
                lower = content.lower()
                if (target_number in content and 
                    (('лемма' in lower) or ('lemma' in lower) or ('теорема' in lower) or ('theorem' in lower) or ('определение' in lower)) and
                    len(content) > 50):  # Минимальная длина для полноценного блока
                    
                    exact_matches.append({
                        'content': content,
                        'metadata': metadata,
                        'relevance_score': 1.0,  # Максимальная релевантность
                        'priority': 1,  # Высший приоритет
                        'type': metadata.get('type', 'exact_match')
                    })
                    logger.info(f"Найдено точное совпадение: {target_number}")
            
            return exact_matches
            
        except Exception as e:
            logger.error(f"Ошибка поиска точных совпадений: {e}")
            return []
    
    def _post_process_answer(self, answer: str, source_documents: List[Document], question: str) -> str:
        """
        Post-processing ответа для удаления галлюцинаций и проверки соответствия контексту.
        
        Args:
            answer: Ответ модели
            source_documents: Документы-источники
            question: Вопрос пользователя
            
        Returns:
            Обработанный ответ без галлюцинаций
        """
        if not answer or not source_documents:
            return answer
        
        try:
            # Формируем контекст из источников
            context_text = "\n\n".join([doc.page_content for doc in source_documents])
            
            # Разбиваем ответ на предложения
            sentences = re.split(r'[.!?]\s+', answer)
            filtered_sentences = []
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 10:  # Пропускаем очень короткие предложения
                    continue
                
                # Проверяем, есть ли информация из предложения в контексте
                if self._check_sentence_in_context(sentence, context_text):
                    filtered_sentences.append(sentence)
                else:
                    logger.debug(f"⚠️ Удалено предложение (не найдено в контексте): {sentence[:50]}...")
            
            # Собираем отфильтрованный ответ
            if filtered_sentences:
                processed_answer = ". ".join(filtered_sentences)
                if not processed_answer.endswith(('.', '!', '?')):
                    processed_answer += "."
                
                # Если после фильтрации осталось меньше 30% исходного ответа, возвращаем оригинал
                if len(processed_answer) < len(answer) * 0.3:
                    logger.warning(f"⚠️ После фильтрации осталось слишком мало текста ({len(processed_answer)}/{len(answer)}), возвращаем оригинал")
                    return answer
                
                return processed_answer
            else:
                # Если все предложения были отфильтрованы, возвращаем оригинал
                logger.warning(f"⚠️ Все предложения были отфильтрованы, возвращаем оригинальный ответ")
                return answer
                
        except Exception as e:
            logger.error(f"Ошибка post-processing ответа: {e}")
            return answer
    
    def _check_sentence_in_context(self, sentence: str, context: str) -> bool:
        """
        Проверка, содержится ли информация из предложения в контексте.
        
        Использует семантическую схожесть, если доступна, иначе простое текстовое сравнение.
        """
        if not sentence or not context:
            return False
        
        # Простая проверка: ищем ключевые слова из предложения в контексте
        sentence_words = set(re.findall(r'\b[а-яёА-ЯЁ]{3,}\b', sentence.lower()))
        context_lower = context.lower()
        
        # Если найдено хотя бы 50% ключевых слов, считаем что информация есть
        if sentence_words:
            found_words = sum(1 for word in sentence_words if word in context_lower)
            word_coverage = found_words / len(sentence_words)
            
            if word_coverage >= 0.5:  # Порог покрытия ключевых слов
                return True
        
        # Семантическая проверка (если доступна)
        if self.semantic_model:
            try:
                similarity = self._semantic_similarity(sentence, context)
                # Если семантическая схожесть > 0.3, считаем что информация есть
                if similarity > 0.3:
                    return True
            except Exception as e:
                logger.debug(f"Ошибка семантической проверки: {e}")
        
        return False
    
    def _semantic_similarity(self, text1: str, text2: str) -> float:
        """Вычисление семантической схожести между двумя текстами."""
        if not self.semantic_model or not text1 or not text2:
            return 0.0
        
        try:
            embeddings = self.semantic_model.encode([text1, text2], convert_to_numpy=True)
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            # Нормализуем от -1..1 к 0..1
            similarity = (similarity + 1) / 2
            return float(similarity)
        except Exception as e:
            logger.debug(f"Ошибка вычисления семантической схожести: {e}")
            return 0.0
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Задаем вопрос RAG системе
        
        Args:
            question: Вопрос пользователя
            
        Returns:
            Dict с ответом и источниками
        """
        if not self.qa_chain:
            logger.error(f"❌ qa_chain is None при вызове ask_question. LLM: {self.llm is not None}, Vectorstore: {self.vectorstore is not None}")
            return {
                "answer": "RAG система не инициализирована. Проверьте подключение к Ollama.",
                "sources": [],
                "error": "QA chain not initialized",
                "_metrics": {
                    "response_time": 0,
                    "answer_length": 0,
                    "num_sources": 0,
                    "context_length": 0
                }
            }
        
        try:
            import time
            start_time = time.time()
            result = None
            answer_text = None
            source_documents = []
            num_sources = 0
            answer_was_regenerated = False
            
            # Пытаемся получить ответ от RAG системы
            try:
                result = self.qa_chain({"query": question})
                response_time = time.time() - start_time
                answer_text = result["result"]
                
                # Получаем источники
                source_documents = result.get("source_documents", [])
                num_sources = len(source_documents)
            except Exception as qa_error:
                # Если qa_chain выбросил исключение (например, модель не найдена), используем fallback
                logger.warning(f"⚠️ Ошибка при вызове qa_chain для вопроса '{question[:50]}...': {qa_error}")
                response_time = time.time() - start_time
                answer_text = f"Ошибка при обработке вопроса: {str(qa_error)}"
                source_documents = []
                num_sources = 0
            
            # FALLBACK: Если RetrievalQA не вернул источники или произошла ошибка, используем прямой поиск
            if num_sources == 0 and self.vectorstore:
                logger.warning(f"⚠️ RetrievalQA не вернул источники для вопроса '{question[:50]}...', используем прямой поиск и перегенерируем ответ")
                try:
                    # Используем прямой similarity_search как fallback
                    fallback_docs = self.vectorstore.similarity_search(question, k=5)
                    if fallback_docs:
                        source_documents = fallback_docs
                        num_sources = len(fallback_docs)
                        logger.info(f"✅ Fallback поиск нашёл {num_sources} источников, перегенерирую ответ с контекстом")
                        
                        # Перегенерируем ответ с найденными документами
                        # Формируем контекст из найденных документов
                        context_text = "\n\n".join([doc.page_content for doc in fallback_docs])
                        
                        # Формируем промпт вручную (если qa_chain доступен и не было ошибки, используем его промпт)
                        formatted_prompt = None
                        if result is None or not self.qa_chain:
                            # Если qa_chain недоступен или была ошибка, используем базовый промпт
                            formatted_prompt = f"""Используй следующий контекст из лекций для ответа на вопрос:

Контекст: {context_text}

Вопрос: {question}

Ответ:"""
                        else:
                            # Пытаемся использовать промпт из qa_chain
                            try:
                                if hasattr(self.qa_chain, 'combine_documents_chain') and hasattr(self.qa_chain.combine_documents_chain, 'llm_chain'):
                                    prompt_template = self.qa_chain.combine_documents_chain.llm_chain.prompt
                                    formatted_prompt = prompt_template.format(context=context_text, question=question)
                            except Exception as prompt_e:
                                logger.warning(f"⚠️ Не удалось использовать промпт из qa_chain: {prompt_e}, используем базовый")
                                formatted_prompt = f"""Используй следующий контекст из лекций для ответа на вопрос:

Контекст: {context_text}

Вопрос: {question}

Ответ:"""
                        
                        # Генерируем ответ с контекстом (только если LLM доступен)
                        if self.llm and formatted_prompt:
                            try:
                                regen_start = time.time()
                                regenerated_answer = self.llm.invoke(formatted_prompt)
                                regen_time = time.time() - regen_start
                                answer_text = regenerated_answer.strip() if hasattr(regenerated_answer, 'strip') else str(regenerated_answer)
                                answer_was_regenerated = True
                                # Обновляем время ответа с учётом перегенерации
                                response_time = time.time() - start_time
                                logger.info(f"✅ Ответ перегенерирован с контекстом за {regen_time:.2f}с ({len(answer_text)} символов)")
                            except Exception as regen_e:
                                error_msg = str(regen_e)
                                if "not found" in error_msg.lower() or "404" in error_msg:
                                    logger.error(f"❌ Модель не найдена в Ollama, не могу перегенерировать ответ. Используем найденные документы как контекст.")
                                    # Формируем ответ на основе контекста без LLM
                                    answer_text = f"Контекст из лекций:\n\n{context_text[:1000]}...\n\n[Ошибка: модель LLM не найдена, полный ответ недоступен]"
                                else:
                                    logger.error(f"❌ Ошибка перегенерации ответа: {regen_e}", exc_info=True)
                                    # Используем оригинальный ответ или сообщение об ошибке
                                    if not answer_text or answer_text.startswith("Ошибка"):
                                        answer_text = f"Ошибка при генерации ответа: {error_msg}"
                        else:
                            # Если LLM недоступен, но документы найдены, сообщаем об этом
                            if not self.llm:
                                logger.warning(f"⚠️ LLM недоступен, не могу перегенерировать ответ, но источники найдены")
                                answer_text = f"Найдено {num_sources} релевантных документов, но LLM недоступен для генерации ответа.\n\nКонтекст:\n{context_text[:500]}..."
                    else:
                        logger.warning(f"⚠️ Fallback поиск также не нашёл источников")
                except Exception as fallback_e:
                    logger.error(f"❌ Ошибка fallback поиска: {fallback_e}", exc_info=True)
            
            # Post-processing: удаление галлюцинаций и проверка на соответствие контексту
            if self.use_post_processing and answer_text and source_documents:
                answer_text = self._post_process_answer(answer_text, source_documents, question)
            
            # Ограничиваем максимальную длину ответа (предотвращаем аномально длинные ответы)
            max_answer_length = 5000
            if len(answer_text) > max_answer_length:
                logger.warning(f"⚠️ Ответ слишком длинный ({len(answer_text)} символов), обрезаю до {max_answer_length}")
                answer_text = answer_text[:max_answer_length] + "\n\n[Ответ обрезан из-за превышения максимальной длины]"
            
            answer_length = len(answer_text)
            
            # Вычисляем размер контекста
            total_context_length = sum(len(doc.page_content) for doc in source_documents)
            
            # Логируем предупреждение, если источников нет (после fallback)
            if num_sources == 0:
                logger.warning(f"⚠️ Нет источников для вопроса '{question[:50]}...' (vectorstore: {self.vectorstore is not None}, fallback выполнен: {answer_was_regenerated})")
            elif answer_was_regenerated:
                logger.info(f"✅ Fallback успешно использован: найдено {num_sources} источников, ответ перегенерирован")
            
            logger.debug(f"📝 Ответ получен: вопрос={question[:50]}..., ответ={answer_length} символов, "
                        f"источников={num_sources}, контекст={total_context_length} символов, "
                        f"время={response_time:.2f}с")
            
            # Возвращаем полные тексты источников, а не обрывки
            return {
                "answer": answer_text,
                "sources": [
                    {
                        "content": doc.page_content,  # Полный текст, не обрывок
                        "metadata": doc.metadata
                    }
                    for doc in source_documents
                ],
                "error": None,
                "_metrics": {  # Внутренние метрики для логирования
                    "response_time": response_time,
                    "answer_length": answer_length,
                    "num_sources": num_sources,
                    "context_length": total_context_length
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Ошибка при получении ответа на вопрос '{question[:50]}...': {e}", exc_info=True)
            return {
                "answer": f"Произошла ошибка при обработке вопроса: {str(e)}",
                "sources": [],
                "error": str(e),
                "_metrics": {
                    "response_time": 0,
                    "answer_length": 0,
                    "num_sources": 0,
                    "context_length": 0
                }
            }

    def get_available_lectures(self) -> List[Dict[str, str]]:
        """Получение списка доступных лекций из папки lectures"""
        try:
            lectures_dir = Path("lectures")
            if not lectures_dir.exists():
                return []
            
            lectures = []
            for tex_file in lectures_dir.glob("*.tex"):
                # Извлекаем читаемое название из имени файла
                filename = tex_file.stem
                # Убираем номера в начале (например, "1. " -> "")
                clean_name = re.sub(r'^\d+\.\s*', '', filename)
                # Заменяем подчеркивания на пробелы
                clean_name = clean_name.replace('_', ' ')
                
                lectures.append({
                    'filename': tex_file.name,
                    'display_name': clean_name,
                    'path': str(tex_file)
                })
            
            # Сортируем по имени файла
            lectures.sort(key=lambda x: x['filename'])
            return lectures
            
        except Exception as e:
            logger.error(f"Ошибка получения списка лекций: {e}")
            return []
    
    def get_lecture_content(self, lecture_name: str) -> str:
        """Получение содержимого лекции по имени"""
        try:
            lectures = self.get_available_lectures()
            for lecture in lectures:
                if lecture['display_name'].lower() == lecture_name.lower():
                    with open(lecture['path'], 'r', encoding='utf-8') as f:
                        return f.read()
            return ""
        except Exception as e:
            logger.error(f"Ошибка получения содержимого лекции {lecture_name}: {e}")
            return ""

    def get_quiz_content(self, lecture_name: str, 
                        top_k: int = 10, 
                        max_tokens: int = 8000,
                        content_types: List[str] = None,
                        include_sections: bool = True) -> str:
        """
        Умный выбор контента для генерации опросов
        
        Args:
            lecture_name: Название лекции
            top_k: Количество топ-чанков для поиска
            max_tokens: Максимальное количество токенов в контексте
            content_types: Типы контента для поиска (definition, lemma, theorem, section)
            include_sections: Включать ли секции в поиск
            
        Returns:
            Отобранный и структурированный контент для генерации опросов
        """
        try:
            if not self.vectorstore:
                logger.warning("Векторное хранилище не инициализировано, используем fallback")
                return self.get_lecture_content(lecture_name)
            
            # Определяем типы контента для поиска
            if content_types is None:
                content_types = ['definition', 'lemma', 'theorem', 'formula', 'example']
                if include_sections:
                    content_types.append('section')
            
            # Создаем запрос для поиска релевантного контента
            search_queries = [
                f"определения понятия {lecture_name}",
                f"теоремы леммы {lecture_name}",
                f"формулы уравнения {lecture_name}",
                f"примеры задачи {lecture_name}",
                f"основные концепции {lecture_name}"
            ]
            
            all_results = []
            seen_content = set()
            
            # Ищем по разным запросам
            for query in search_queries:
                results = self.search_with_priority(
                    query=query,
                    limit=top_k // len(search_queries) + 2,  # Распределяем top_k между запросами
                    lecture_filter=lecture_name
                )
                
                for result in results:
                    content = result['content'].strip()
                    metadata = result['metadata']
                    
                    # Фильтруем по типам контента
                    if content_types and metadata.get('type', 'general') not in content_types:
                        continue
                    
                    # Убираем дубликаты
                    if content in seen_content or len(content) < 30:
                        continue
                    
                    seen_content.add(content)
                    all_results.append(result)
            
            # Сортируем по релевантности и приоритету
            all_results.sort(key=lambda x: (x['priority'], -x['relevance_score']))
            
            # Ограничиваем количество результатов
            selected_results = all_results[:top_k]
            
            if not selected_results:
                logger.warning(f"Не найдено релевантного контента для {lecture_name}, используем fallback")
                return self.get_lecture_content(lecture_name)
            
            # Группируем результаты по типам
            content_by_type = {}
            for result in selected_results:
                content_type = result['metadata'].get('type', 'general')
                if content_type not in content_by_type:
                    content_by_type[content_type] = []
                content_by_type[content_type].append(result)
            
            # Формируем структурированный контент
            structured_content = []
            token_count = 0
            
            # Приоритетный порядок типов контента
            priority_order = ['definition', 'lemma', 'theorem', 'formula', 'example', 'section', 'general']
            
            for content_type in priority_order:
                if content_type not in content_by_type:
                    continue
                
                type_results = content_by_type[content_type]
                type_header = self._get_type_header(content_type)
                
                if type_header:
                    structured_content.append(f"\n{type_header}")
                
                for i, result in enumerate(type_results, 1):
                    content = result['content']
                    metadata = result['metadata']
                    
                    # Добавляем контекст если есть
                    context_info = ""
                    if 'section' in metadata:
                        context_info = f" (из раздела: {metadata['section']})"
                    if 'page' in metadata:
                        context_info += f" [стр. {metadata['page']}]"
                    
                    # Форматируем контент
                    formatted_content = f"{i}. {content}{context_info}"
                    
                    # Проверяем лимит токенов (примерная оценка: 1 токен ≈ 4 символа)
                    estimated_tokens = len(formatted_content) // 4
                    if token_count + estimated_tokens > max_tokens:
                        break
                    
                    structured_content.append(formatted_content)
                    token_count += estimated_tokens
                
                if token_count >= max_tokens:
                    break
            
            final_content = "\n".join(structured_content)
            
            logger.info(f"📚 Отобран контент для {lecture_name}: {len(selected_results)} чанков, ~{token_count} токенов")
            
            return final_content
            
        except Exception as e:
            logger.error(f"Ошибка получения умного контента для {lecture_name}: {e}")
            # Fallback к обычному чтению файла
            return self.get_lecture_content(lecture_name)
    
    def _get_type_header(self, content_type: str) -> str:
        """Получение заголовка для типа контента"""
        headers = {
            'definition': "📖 ОПРЕДЕЛЕНИЯ:",
            'lemma': "🔬 ЛЕММЫ:",
            'theorem': "📐 ТЕОРЕМЫ:",
            'formula': "🧮 ФОРМУЛЫ:",
            'example': "💡 ПРИМЕРЫ:",
            'section': "📑 РАЗДЕЛЫ:",
            'general': "📝 ОБЩИЙ КОНТЕНТ:"
        }
        return headers.get(content_type, "")

    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики по векторной базе"""
        try:
            if hasattr(self.vectorstore, '_collection'):
                collection = self.vectorstore._collection
                count = collection.count()
                return {
                    "total_documents": count,
                    "status": "active",
                    "model": self.model_name,
                    "embeddings": "nomic-embed-text" if self.embeddings else "none"
                }
            else:
                return {
                    "total_documents": 0,
                    "status": "inactive",
                    "model": self.model_name,
                    "embeddings": "none"
                }
        except Exception as e:
            return {
                "total_documents": 0,
                "status": "error",
                "error": str(e),
                "model": self.model_name
            }

def main():
    """Демонстрация работы RAG системы"""
    print("🎓 Инициализация RAG системы...")
    
    # Создаем RAG систему
    rag = RAGSystem()
    
    # Проверяем статус
    stats = rag.get_stats()
    print(f"📊 Статистика: {stats}")
    
    # Обрабатываем лекции (если есть)
    lectures_dir = Path("lectures")
    if lectures_dir.exists():
        print(f"📚 Обработка лекций из {lectures_dir}...")
        for tex_file in lectures_dir.glob("*.tex"):
            print(f"Обрабатываю: {tex_file.name}")
            rag.process_lecture_file(str(tex_file), tex_file.stem)
    
    # Тестовый вопрос
    print("\n🤖 Тестовый вопрос:")
    question = "Что такое машинное обучение?"
    result = rag.ask_question(question)
    print(f"Вопрос: {question}")
    print(f"Ответ: {result['answer']}")
    if result['sources']:
        print(f"Источники: {len(result['sources'])} документов")

if __name__ == "__main__":
    main()
