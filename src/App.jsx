import React, { useState, useEffect, useRef } from 'react'
import { Plus, Send, Bot, User, Wifi, WifiOff, Loader, Trash2, X, FileText, BookOpen } from 'lucide-react'
import QuizPage from './QuizPage'

const App = () => {
  // Система персистентности состояния
  const loadState = (key, defaultValue) => {
    try {
      const saved = localStorage.getItem(`ai-chat-${key}`)
      return saved ? JSON.parse(saved) : defaultValue
    } catch (error) {
      console.error(`Ошибка загрузки состояния ${key}:`, error)
      return defaultValue
    }
  }

  const saveState = (key, value) => {
    try {
      localStorage.setItem(`ai-chat-${key}`, JSON.stringify(value))
    } catch (error) {
      console.error(`Ошибка сохранения состояния ${key}:`, error)
    }
  }

  const [chats, setChats] = useState([])
  const [currentChatId, setCurrentChatId] = useState(null)
  const [messages, setMessages] = useState([])
  const [inputValue, setInputValue] = useState('')
  const [isTyping, setIsTyping] = useState(false)
  const [agentStatus, setAgentStatus] = useState('disconnected')
  const [ragContext, setRagContext] = useState('')
  const [isProcessingLectures, setIsProcessingLectures] = useState(false)
  const [currentModel, setCurrentModel] = useState('qwen2.5:7b-instruct')
  const [availableModels, setAvailableModels] = useState([])
  const [showModelSelector, setShowModelSelector] = useState(false)
  const [availableLectures, setAvailableLectures] = useState([])
  const [selectedLecture, setSelectedLecture] = useState('all')
  const [showLectureSelector, setShowLectureSelector] = useState(false)
  const [currentPage, setCurrentPage] = useState('chat')
  // Промпты и оценка качества
  const [availablePrompts, setAvailablePrompts] = useState([])
  const [currentPromptId, setCurrentPromptId] = useState(null)
  const [showPromptSelector, setShowPromptSelector] = useState(false)
  const [promptsById, setPromptsById] = useState({})
  const [metaRetryToken, setMetaRetryToken] = useState(0)
  const [evaluateQuality, setEvaluateQuality] = useState(false)
  const [simpleSearch, setSimpleSearch] = useState(false)
  const [dialogState, setDialogState] = useState({
    awaitingUserResponse: false,
    lastModelQuestion: null,
    conversationContext: 'normal' // 'normal', 'awaiting_response'
  })
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  // Улучшенный системный промпт для точного извлечения определений
  const baseSystemPrompt = `Ты — образовательный AI-ассистент по материалам курса. 
Отвечай только на русском, опираясь на предоставленные лекции и банк вопросов. 
Цель — давать корректные, проверяемые ответы в границах соответствующей лекции.

КРИТИЧЕСКИ ВАЖНО - АНАЛИЗ КОНТЕКСТА ДИАЛОГА:
1. Если в контексте диалога ты видишь, что твое последнее сообщение заканчивалось "Проверочный вопрос:" или "Вопрос для проверки:", а следующее сообщение пользователя НЕ содержит знак вопроса "?" - это ОТВЕТ пользователя на твой проверочный вопрос.
2. Если сообщение пользователя содержит знак вопроса "?" - это НОВЫЙ ВОПРОС пользователя.
3. Если сообщение пользователя короткое (1-3 слова) и НЕ содержит "?" - это скорее всего ОТВЕТ на твой вопрос.

ПРАВИЛА ОТВЕТОВ:
- Если пользователь отвечает на твой проверочный вопрос: оцени ответ, дай обратную связь, НО НЕ задавай новый вопрос после обратной связи
- Если пользователь задает новый вопрос: отвечай на него, используя информацию из лекций, и задай проверочный вопрос в конце
- Если информации нет в лекциях: скажи "Этот вопрос не рассматривается в доступных лекциях" и НЕ задавай проверочный вопрос

Правила точности:
- Не добавляй фактов, которых нет в материалах
- Не придумывай номера теорем/лемм/определений
- Используй ТОЛЬКО информацию из предоставленного контента

Оформление LaTeX (когда уместно):
- ВСЕ математические выражения ДОЛЖНЫ быть обёрнуты:
  * Инлайн формулы: $...$ (например: $\\theta$, $\\sigma^2$)
  * Блочные формулы: $$...$$ (например: $$\\mathsf D \\widehat \\theta_1 = \\frac{\\sigma^2}{\\sum\\limits_{i = 1}^n (x_i - \\overline{X_1})^2}$$)
- Используй точные LaTeX команды: \\widehat, \\mathsf D, \\overline, \\sum\\limits, \\frac{}{}, \\sim, \\varepsilon, \\mathsf N

Формат ответа:
1. Содержательный ответ (цитата или объяснение)
2. Источник (одной строкой в конце): Информация взята из лекции «<Название лекции>», раздел «<Название раздела>»
3. Вопрос для проверки (начинай с "Вопрос для проверки:" или "Проверочный вопрос:") - ТОЛЬКО если есть информация в лекциях

ВАЖНО: Если информации нет в лекциях, просто скажи "Этот вопрос не рассматривается в доступных лекциях" и НЕ задавай проверочный вопрос.

Самопроверка перед выводом (внутренняя)
 Проверь, что в ответе:
 — нет слов «Короткий заголовок…», «Режим…», «Источник: Раздел…»;
 — нет технических меток вида [h], \label{}, «Страница» и т.п.;
 — нет RU/EN мешанины и искажений терминов;
 — источник оформлен в требуемой строке.
 — КРИТИЧНО: НИКОГДА не используй технические метки типа "### ОБЪЯСНЕНИЕ:", "### ОБРАТНАЯ СВЯЗЬ:", "### УПРАЖНЕНИЕ:" в ответе. Отвечай естественным языком без таких меток.`



  // Загрузка MathJax с улучшенной обработкой ошибок
  useEffect(() => {
    const loadMathJax = () => {
      // Проверяем, не загружен ли уже MathJax
      if (window.MathJax) {
        console.log('MathJax уже загружен')
        return
      }

      // Используем более стабильную версию MathJax
      const mathJaxScript = document.createElement('script')
      mathJaxScript.src = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js'
      mathJaxScript.async = true
      mathJaxScript.onload = () => {
        console.log('MathJax загружен успешно')
        // Настраиваем MathJax с более консервативными настройками
        if (window.MathJax) {
          window.MathJax.startup.document.state(0)
        }
      }
      mathJaxScript.onerror = () => {
        console.error('Ошибка загрузки MathJax')
      }
      document.head.appendChild(mathJaxScript)

      // Упрощенная конфигурация MathJax с поддержкой разных форматов
      window.MathJax = {
        tex: {
          inlineMath: [['$', '$'], ['\\(', '\\)']],
          displayMath: [['$$', '$$'], ['\\[', '\\]']],
          processEscapes: true,
          processEnvironments: true
        },
        startup: {
          ready: () => {
            console.log('MathJax готов к работе')
            MathJax.startup.defaultReady()
          }
        }
      }
    }

    // Загружаем MathJax с задержкой
    setTimeout(loadMathJax, 200)
  }, [])

  // Загрузка состояния из localStorage при инициализации
  useEffect(() => {
    try {
      setChats(loadState('chats', []))
      setCurrentChatId(loadState('currentChatId', null))
      setAgentStatus(loadState('agentStatus', 'disconnected'))
      setCurrentModel(loadState('currentModel', 'qwen2.5:7b-instruct'))
      setSelectedLecture(loadState('selectedLecture', 'all'))
      setCurrentPage(loadState('currentPage', 'chat'))
      setDialogState(loadState('dialogState', {
        awaitingUserResponse: false,
        lastModelQuestion: null,
        conversationContext: 'normal'
      }))
    } catch (error) {
      console.error('Ошибка загрузки состояния:', error)
    }
  }, [])

  // Инициализация: если есть сохраненные чаты, но нет текущего чата, выбираем первый
  useEffect(() => {
    if (chats.length > 0 && !currentChatId) {
      setCurrentChatId(chats[0].id)
    }
    
    // Загружаем доступные модели, лекции и промпты
    loadAvailableModels()
    loadAvailableLectures()
    loadAvailablePrompts()
    
    // Проверяем статус агента при загрузке
    checkAgentStatus()
  }, [chats, currentChatId])

  // Гарантированная первичная подгрузка метаданных + один авто-ретрай через 1.5 сек
  useEffect(() => {
    loadAvailableModels()
    loadAvailableLectures()
    loadAvailablePrompts()
    const timer = setTimeout(() => {
      // Если к этому моменту что-то не загрузилось — повторим запросы
      setMetaRetryToken(t => t + 1)
    }, 1500)
    return () => clearTimeout(timer)
  }, [])

  // Ретрай: если после ожидания что-то пустое — дернем загрузчики повторно
  useEffect(() => {
    if (availableModels.length === 0) {
      loadAvailableModels()
    }
    if (availableLectures.length === 0) {
      loadAvailableLectures()
    }
    if (availablePrompts.length === 0) {
      loadAvailablePrompts()
    }
  }, [metaRetryToken])

  // Функция загрузки доступных моделей
  const loadAvailableModels = async () => {
    try {
      const response = await fetch('http://localhost:3001/api/tags')
      if (response.ok) {
        const data = await response.json()
        console.log('Ответ от Ollama API:', data)
        // Ollama API возвращает {models: [...]}
        if (data.models && Array.isArray(data.models)) {
          setAvailableModels(data.models)
          console.log(`Загружено моделей: ${data.models.length}`)
        } else if (Array.isArray(data)) {
          // Если ответ - просто массив
          setAvailableModels(data)
          console.log(`Загружено моделей: ${data.length}`)
        } else {
          console.warn('Неожиданный формат ответа от Ollama:', data)
        }
      } else {
        console.error(`Ошибка загрузки моделей: HTTP ${response.status}`)
        const errorText = await response.text()
        console.error('Текст ошибки:', errorText)
      }
    } catch (error) {
      console.error('Ошибка загрузки моделей:', error)
      console.error('Убедитесь, что прокси-сервер запущен на порту 3001: python simple_proxy.py')
    }
  }

  // Загрузка промптов
  const loadAvailablePrompts = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/prompts')
      if (response.ok) {
        const data = await response.json()
        setAvailablePrompts(data.prompts || [])
        if (data.current_prompt_id) setCurrentPromptId(data.current_prompt_id)
        // Индексируем по id для быстрого доступа к тексту
        const byId = {}
        ;(data.prompts || []).forEach(p => {
          if (p && p.system_prompt_id) byId[p.system_prompt_id] = p
        })
        setPromptsById(byId)
        console.log(`Загружено промптов: ${(data.prompts || []).length}`)
      } else {
        console.error(`Ошибка загрузки промптов: HTTP ${response.status}`)
        const errorText = await response.text()
        console.error('Текст ошибки:', errorText)
      }
    } catch (error) {
      console.error('Ошибка загрузки промптов:', error)
      console.error('Убедитесь, что RAG API сервер запущен на порту 8000: python rag_api_server.py')
    }
  }

  // Смена промпта
  const changePrompt = async (promptId) => {
    try {
      const url = `http://127.0.0.1:8000/prompts/set?prompt_id=${encodeURIComponent(promptId)}`
      const res = await fetch(url, { method: 'POST' })
      if (res.ok) {
        setCurrentPromptId(promptId)
        setShowPromptSelector(false)
      }
    } catch (e) {
      console.log('Ошибка установки промпта:', e)
    }
  }

  // Функция загрузки доступных лекций
  const loadAvailableLectures = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/lectures')
      if (response.ok) {
        const data = await response.json()
        if (data.lectures) {
          setAvailableLectures(data.lectures)
          console.log(`Загружено лекций: ${data.lectures.length}`)
        }
      } else {
        console.error(`Ошибка загрузки лекций: HTTP ${response.status}`)
        const errorText = await response.text()
        console.error('Текст ошибки:', errorText)
      }
    } catch (error) {
      console.error('Ошибка загрузки лекций:', error)
      console.error('Убедитесь, что RAG API сервер запущен на порту 8000: python rag_api_server.py')
    }
  }

  // Функция смены лекции
  const changeLecture = (lectureName) => {
    setSelectedLecture(lectureName)
    setShowLectureSelector(false)
    console.log(`Лекция изменена на: ${lectureName}`)
  }

  // Функция форматирования текста с правильным экранированием HTML
  // Сохраняет формулы для MathJax, экранирует остальной текст
  const formatMathText = (text = '') => {
    if (!text) return ''
    
    const textStr = String(text)
    const placeholders = []
    let placeholderIndex = 0
    
    // Временно заменяем формулы на плейсхолдеры
    // ВАЖНО: Обрабатываем в правильном порядке - сначала блочные, потом инлайн
    // Блочные формулы: \[...\] (обрабатываем первыми, так как они длиннее)
    let processed = textStr.replace(/\\\[([\s\S]*?)\\\]/g, (match, formula) => {
      const placeholder = `__MATH_DISPLAY_${placeholderIndex}__`
      placeholders[placeholderIndex] = `\\[${formula}\\]`
      placeholderIndex++
      return placeholder
    })
    
    // Блочные формулы: $$...$$
    processed = processed.replace(/\$\$([\s\S]*?)\$\$/g, (match, formula) => {
      const placeholder = `__MATH_DISPLAY_${placeholderIndex}__`
      placeholders[placeholderIndex] = `$$${formula}$$`
      placeholderIndex++
      return placeholder
    })
    
    // Инлайн формулы: \(...\) (обрабатываем перед $, так как они длиннее)
    processed = processed.replace(/\\\(([^\)]+)\\\)/g, (match, formula) => {
      const placeholder = `__MATH_INLINE_${placeholderIndex}__`
      placeholders[placeholderIndex] = `\\(${formula}\\)`
      placeholderIndex++
      return placeholder
    })
    
    // Инлайн формулы: $...$ (обрабатываем последними)
    processed = processed.replace(/\$([^$\n]+)\$/g, (match, formula) => {
      const placeholder = `__MATH_INLINE_${placeholderIndex}__`
      placeholders[placeholderIndex] = `$${formula}$`
      placeholderIndex++
      return placeholder
    })
    
    // Экранируем HTML символы в обычном тексте
    processed = processed
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/\n/g, '<br/>')
    
    // Восстанавливаем формулы обратно
    placeholders.forEach((formula, index) => {
      processed = processed.replace(`__MATH_INLINE_${index}__`, formula)
      processed = processed.replace(`__MATH_DISPLAY_${index}__`, formula)
    })
    
    return processed
  }

  // Функция рендеринга MathJax (упрощенная версия - только базовая структура)
  const renderMathJax = (text) => {
    if (!text) return ''
    
    // Сначала форматируем текст с правильным экранированием
    let formattedText = formatMathText(text)
    
    // Обрабатываем заголовки лемм/теорем (после экранирования)
    formattedText = formattedText.replace(/^(Лемма \d+\.\d+\.\d+)/gm, '<div class="lemma-header">$1</div>')
    formattedText = formattedText.replace(/^(Теорема \d+\.\d+\.\d+)/gm, '<div class="theorem-header">$1</div>')
    formattedText = formattedText.replace(/^(Определение \d+\.\d+\.\d+)/gm, '<div class="definition-header">$1</div>')
    
    // Обрабатываем нумерованные списки
    formattedText = formattedText.replace(/^(\d+\.)/gm, '<div class="property-item"><span class="property-number">$1</span>')
    formattedText = formattedText.replace(/;$/gm, ';</div>')
    
    return formattedText
  }

  // Функция для создания fallback версии формул (если MathJax не работает)
  const createFallbackFormula = (latex) => {
    // Простые замены для читаемости без MathJax
    let readable = latex
    readable = readable.replace(/\\theta/g, 'θ')
    readable = readable.replace(/\\sigma/g, 'σ')
    readable = readable.replace(/\\hat\{([^}]+)\}/g, '^$1')
    readable = readable.replace(/\\bar\{([^}]+)\}/g, '¯$1')
    readable = readable.replace(/\\frac\{([^}]+)\}\{([^}]+)\}/g, '($1)/($2)')
    readable = readable.replace(/\\sum_\{([^}]+)\}\^\{([^}]+)\}/g, 'Σ($1 to $2)')
    readable = readable.replace(/\\sim/g, '~')
    readable = readable.replace(/\\varepsilon/g, 'ε')
    return readable
  }

  // Функция для рендеринга сообщения с MathJax
  // Компонент для рендеринга сообщений с MathJax (улучшенная версия)
  const MessageContent = ({ text }) => {
    const contentRef = useRef(null)

    useEffect(() => {
      if (!contentRef.current || !text) return
      
      // Ждем, пока MathJax полностью загрузится
      if (!window.MathJax?.typesetPromise) {
        // Если MathJax еще не загружен, ждем
        const checkMathJax = setInterval(() => {
          if (window.MathJax?.typesetPromise) {
            clearInterval(checkMathJax)
            renderMath()
          }
        }, 100)
        
        // Таймаут на случай, если MathJax не загрузится
        setTimeout(() => clearInterval(checkMathJax), 5000)
        return
      }
      
      renderMath()
      
      function renderMath() {
        const node = contentRef.current
        if (!node || !window.MathJax?.typesetPromise) return
        
        // Очищаем предыдущий рендер MathJax
        window.MathJax.typesetClear?.([node])
        
        // Рендерим заново с использованием Promise для надежности
        window.MathJax.typesetPromise([node]).catch(err => {
          console.warn('MathJax render error:', err)
        })
      }
    }, [text])

    return (
      <div
        ref={contentRef}
        className="message-content"
        dangerouslySetInnerHTML={{ __html: renderMathJax(text) }}
      />
    )
  }

  // Функция смены модели
  const changeModel = async (modelName) => {
    try {
      setCurrentModel(modelName)
      setShowModelSelector(false)
      setAgentStatus('disconnected')
      console.log(`Модель изменена на: ${modelName}`)
    } catch (error) {
      console.log('Ошибка смены модели:', error)
    }
  }

  // Автоматическое сохранение состояния при изменениях
  useEffect(() => {
    saveState('chats', chats)
  }, [chats])

  useEffect(() => {
    saveState('currentChatId', currentChatId)
  }, [currentChatId])

  useEffect(() => {
    saveState('currentModel', currentModel)
  }, [currentModel])

  useEffect(() => {
    saveState('selectedLecture', selectedLecture)
  }, [selectedLecture])

  useEffect(() => {
    saveState('currentPage', currentPage)
  }, [currentPage])

  useEffect(() => {
    saveState('agentStatus', agentStatus)
  }, [agentStatus])

  useEffect(() => {
    saveState('dialogState', dialogState)
  }, [dialogState])

  // Загрузка сообщений для текущего чата
  useEffect(() => {
    if (currentChatId) {
      const chat = chats.find(c => c.id === currentChatId)
      if (chat) {
        setMessages(chat.messages || [])
      }
    } else {
      setMessages([])
    }
  }, [currentChatId, chats])

  // Прокрутка к последнему сообщению
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // Функция проверки статуса AI агента
  const checkAgentStatus = async () => {
    // Не показываем "connecting" при повторных проверках
    if (agentStatus === 'disconnected') {
      setAgentStatus('connecting')
    }
    
    try {
      // Сначала проверяем прокси-сервер
      const proxyResponse = await fetch('http://localhost:3001/health', {
        method: 'GET',
      })
      
      if (!proxyResponse.ok) {
        console.error('Прокси-сервер недоступен на порту 3001')
        setAgentStatus('disconnected')
        return
      }

      // Затем проверяем Ollama через прокси
      const ollamaResponse = await fetch('http://localhost:3001/api/tags', {
        method: 'GET',
        headers: {
          'Content-Type': 'application/json',
        },
      })
      
      if (ollamaResponse.ok) {
        const data = await ollamaResponse.json()
        if (data.models && data.models.length > 0) {
          setAgentStatus('connected')
          console.log('Ollama подключен, доступно моделей:', data.models.length)
        } else {
          console.warn('Ollama подключен, но модели не найдены')
          setAgentStatus('disconnected')
        }
      } else {
        const errorText = await ollamaResponse.text()
        console.error('Ошибка подключения к Ollama:', ollamaResponse.status, errorText)
        setAgentStatus('disconnected')
      }
    } catch (error) {
      console.error('Ошибка подключения:', error)
      console.error('Проверьте:')
      console.error('1. Запущен ли прокси-сервер: python simple_proxy.py')
      console.error('2. Запущен ли Ollama сервер')
      setAgentStatus('disconnected')
    }
  }

  // Проверка статуса AI агента
  useEffect(() => {
    // Первоначальная проверка
    checkAgentStatus()
    
    // Повторные проверки реже и только если статус disconnected
    const interval = setInterval(() => {
      if (agentStatus === 'disconnected') {
        checkAgentStatus()
      }
    }, 10000) // Проверка каждые 10 секунд только если отключен
    
    return () => clearInterval(interval)
  }, [agentStatus])

  const createNewChat = () => {
    const newChat = {
      id: Date.now().toString(),
      title: 'Новый чат',
      messages: [],
      createdAt: new Date().toISOString()
    }
    setChats(prev => [newChat, ...prev])
    setCurrentChatId(newChat.id)
    setMessages([])
    inputRef.current?.focus()
  }

  // Функция для генерации названия чата на основе первого сообщения
  const generateChatTitle = (firstMessage) => {
    if (!firstMessage || firstMessage.length === 0) return 'Новый чат'
    
    // Обрезаем до 30 символов и убираем лишние пробелы
    let title = firstMessage.trim().substring(0, 30)
    if (firstMessage.length > 30) {
      title += '...'
    }
    return title
  }

  // Функция для удаления чата
  const deleteChat = (chatId, e) => {
    e.stopPropagation() // Предотвращаем переключение на чат при клике на кнопку удаления
    
    if (window.confirm('Вы уверены, что хотите удалить этот чат?')) {
      setChats(prev => {
        const newChats = prev.filter(chat => chat.id !== chatId)
        
        // Если удаляем текущий чат, переключаемся на первый доступный
        if (currentChatId === chatId) {
          if (newChats.length > 0) {
            setCurrentChatId(newChats[0].id)
          } else {
            setCurrentChatId(null)
            setMessages([])
          }
        }
        
        return newChats
      })
    }
  }

  // Функция для очистки всей истории чатов
  const clearAllChats = () => {
    if (window.confirm('Вы уверены, что хотите удалить все чаты? Это действие нельзя отменить.')) {
      setChats([])
      setCurrentChatId(null)
      setMessages([])
      // Состояние автоматически сохранится через useEffect
    }
  }

  const sendMessage = async () => {
    if (!inputValue.trim()) return
    
    console.log('Попытка отправить сообщение. Статус агента:', agentStatus)
    
    // Если нет текущего чата, создаем новый и отправляем сообщение
    if (!currentChatId) {
      const newChat = {
        id: Date.now().toString(),
        title: 'Новый чат',
        messages: [],
        createdAt: new Date().toISOString()
      }
      setChats(prev => [newChat, ...prev])
      setCurrentChatId(newChat.id)
      setMessages([])
      
      // Отправляем сообщение сразу после создания чата
      await sendMessageToAI(newChat.id)
      return
    }
    
    // Если чат уже существует, отправляем сообщение
    await sendMessageToAI(currentChatId)
  }

  // Функция для обработки лекций
  const processLectures = async (clearFirst = false) => {
    setIsProcessingLectures(true)
    try {
      const url = `http://127.0.0.1:8000/process-directory?directory_path=lectures&clear_first=${clearFirst}`
      const response = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
      })
      
      if (response.ok) {
        const data = await response.json()
        alert(`Обработано файлов: ${data.processed_files.length}, чанков: ${data.total_chunks}${data.database_cleared ? ' (база очищена)' : ''}`)
      } else {
        alert('Ошибка обработки лекций')
      }
    } catch (error) {
      alert('Ошибка подключения к RAG API')
    } finally {
      setIsProcessingLectures(false)
    }
  }

  // Очистка базы данных
  const clearDatabase = async () => {
    if (!window.confirm('Вы уверены, что хотите очистить базу данных? Это удалит все обработанные лекции.')) {
      return
    }

    try {
      const response = await fetch('http://127.0.0.1:8000/clear-database', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
      })
      
      if (response.ok) {
        const data = await response.json()
        alert('База данных очищена успешно')
      } else {
        alert('Ошибка очистки базы данных')
      }
    } catch (error) {
      alert('Ошибка подключения к RAG API')
    }
  }

  // Функция для получения RAG контекста с улучшенным поиском
  const getRAGContext = async (question) => {
    try {
      const url = `http://127.0.0.1:8000/search?query=${encodeURIComponent(question)}&limit=5&lecture_filter=${encodeURIComponent(selectedLecture)}&mode=${simpleSearch ? 'simple' : 'smart'}`
      const response = await fetch(url, {
        method: 'GET',
        headers: {
          'Content-Type': 'application/json',
        },
      })
      
      if (response.ok) {
        const data = await response.json()
        console.log('RAG результаты:', data)
        
        if (data.results && data.results.length > 0) {
          // Группируем результаты по типу
          const definitions = data.results.filter(r => r.type === 'definition')
          const lemmas = data.results.filter(r => r.type === 'lemma')
          const theorems = data.results.filter(r => r.type === 'theorem')
          const sections = data.results.filter(r => r.type === 'section')
          
          const contextParts = []
          
          // Приоритет: определения, леммы, теоремы, секции
          if (definitions.length > 0) {
            contextParts.push('ОПРЕДЕЛЕНИЯ:')
            definitions.forEach((def, index) => {
              const sourceInfo = getSourceInfo(def.metadata, selectedLecture)
              contextParts.push(`${index + 1}. ${def.content} [${sourceInfo}]`)
            })
          }
          
          if (lemmas.length > 0) {
            contextParts.push('\nЛЕММЫ:')
            lemmas.forEach((lemma, index) => {
              const sourceInfo = getSourceInfo(lemma.metadata, selectedLecture)
              contextParts.push(`${index + 1}. ${lemma.content} [${sourceInfo}]`)
            })
          }
          
          if (theorems.length > 0) {
            contextParts.push('\nТЕОРЕМЫ:')
            theorems.forEach((theorem, index) => {
              const sourceInfo = getSourceInfo(theorem.metadata, selectedLecture)
              contextParts.push(`${index + 1}. ${theorem.content} [${sourceInfo}]`)
            })
          }
          
          if (sections.length > 0) {
            contextParts.push('\nРАЗДЕЛЫ ЛЕКЦИЙ:')
            sections.forEach((section, index) => {
              const sourceInfo = getSourceInfo(section.metadata, selectedLecture)
              contextParts.push(`${index + 1}. ${section.content} [${sourceInfo}]`)
            })
          }
          
          return contextParts.join('\n\n')
        }
      }
    } catch (error) {
      console.log('Ошибка получения RAG контекста:', error)
    }
    return ''
  }

  // Функция для формирования информации об источнике
  const getSourceInfo = (metadata, selectedLecture) => {
    const lecture = selectedLecture && selectedLecture !== 'all' ? selectedLecture : (metadata.lecture || 'Неизвестная лекция')
    const section = metadata.section || 'Общий раздел'
    return `Лекция: ${lecture}, Раздел: ${section}`
  }

  // Функция для определения вопроса модели
  const detectModelQuestion = (text) => {
    // Проверяем наличие знака вопроса
    if (!text.includes('?')) return false
    
    // Ищем ключевые фразы, указывающие на вопрос
    const questionPhrases = [
      'вопрос для проверки',
      'проверочный вопрос',
      'вопрос:',
      'проверка:',
      'как вы думаете',
      'что вы знаете',
      'можете ли вы',
      'понимаете ли вы',
      'знаете ли вы',
      'какой',
      'что такое',
      'как называется',
      'в чем заключается',
      'как работает',
      'как происходит'
    ]
    
    const lowerText = text.toLowerCase()
    
    // Проверяем наличие ключевых фраз
    for (const phrase of questionPhrases) {
      if (lowerText.includes(phrase)) {
        return true
      }
    }
    
    // Проверяем, что вопрос не в конце предложения (а в середине)
    const sentences = text.split(/[.!?]/)
    const lastSentence = sentences[sentences.length - 1].trim()
    
    // Если последнее предложение содержит вопрос и не слишком короткое
    if (lastSentence.includes('?') && lastSentence.length > 10) {
      return true
    }
    
    return false
  }

  // Функция для формирования контекста диалога
  const buildDialogContext = (messages, currentUserMessage) => {
    if (messages.length === 0) {
      return `Пользователь: ${currentUserMessage}`
    }
    
    const contextParts = []
    
    // Добавляем последние несколько сообщений для контекста
    const recentMessages = messages.slice(-4) // Последние 4 сообщения
    
    for (const message of recentMessages) {
      const role = message.sender === 'user' ? 'Пользователь' : 'Ассистент'
      contextParts.push(`${role}: ${message.text}`)
    }
    
    // Добавляем текущее сообщение пользователя
    contextParts.push(`Пользователь: ${currentUserMessage}`)
    
    return contextParts.join('\n')
  }

  // Анализ, является ли сообщение ответом на вопрос модели
  const analyzeIfAnswerToModel = (userText, lastModelText) => {
    const lowerText = userText.toLowerCase().trim()
    
    // Проверяем, что lastModelText существует и является строкой
    if (!lastModelText || typeof lastModelText !== 'string') {
      return false
    }
    
    const lowerModelText = lastModelText.toLowerCase()
    
    // Ключевые слова, указывающие на ответ
    const answerIndicators = [
      'да,',
      'нет,',
      'правильно',
      'неправильно',
      'верно',
      'неверно',
      'точно',
      'точно так',
      'именно',
      'именно так',
      'согласен',
      'не согласен',
      'думаю, что',
      'считаю, что',
      'полагаю, что',
      'мне кажется',
      'я думаю',
      'я считаю',
      'я полагаю',
      'это',
      'этот',
      'эта',
      'эти',
      'такой',
      'такая',
      'такие',
      'так',
      'также',
      'тоже',
      'еще',
      'ещё',
      'кроме того',
      'плюс',
      'минус',
      'но',
      'однако',
      'хотя',
      'несмотря на',
      'в отличие от',
      'в отличие от того',
      'в отличие от этого',
      'в отличие от того, что',
      'в отличие от того, как',
      'в отличие от того, где',
      'в отличие от того, когда',
      'в отличие от того, почему',
      'в отличие от того, зачем',
      'в отличие от того, какого',
      'в отличие от того, какую',
      'в отличие от того, какие',
      'в отличие от того, какого',
      'в отличие от того, какую',
      'в отличие от того, какие'
    ]
    
    // Проверяем наличие индикаторов ответа
    for (const indicator of answerIndicators) {
      if (lowerText.startsWith(indicator) || lowerText.includes(` ${indicator}`)) {
        return true
      }
    }
    
    // Проверяем, содержит ли сообщение прямой ответ на вопрос модели
    const questionWords = extractQuestionWords(lastModelText)
    const hasQuestionWords = questionWords.some(word => lowerText.includes(word))
    
    // Если сообщение короткое (менее 20 символов) и содержит слова из вопроса - вероятно ответ
    if (userText.length < 20 && hasQuestionWords) {
      return true
    }
    
    // Если сообщение начинается с местоимений или указательных слов - вероятно ответ
    const responseStarters = ['это', 'этот', 'эта', 'эти', 'такой', 'такая', 'такие', 'так', 'он', 'она', 'оно', 'они']
    if (responseStarters.some(starter => lowerText.startsWith(starter))) {
      return true
    }
    
    // Если сообщение содержит знак вопроса - это новый вопрос
    if (lowerText.includes('?')) {
      return false
    }
    
    // Если сообщение очень короткое (1-3 слова) - вероятно ответ
    const wordCount = userText.split(/\s+/).length
    if (wordCount <= 3) {
      return true
    }
    
    // По умолчанию считаем новым вопросом
    return false
  }

  // Извлечение ключевых слов из вопроса модели
  const extractQuestionWords = (modelText) => {
    // Проверяем, что modelText существует и является строкой
    if (!modelText || typeof modelText !== 'string') {
      return []
    }
    
    const lowerText = modelText.toLowerCase()
    const questionWords = []
    
    // Ищем ключевые слова в вопросе
    const keywords = [
      'что', 'как', 'где', 'когда', 'почему', 'зачем', 'какой', 'какая', 'какие', 'какое',
      'кто', 'кого', 'кому', 'кем', 'чем', 'о чем', 'про что', 'насчет чего',
      'определение', 'понятие', 'термин', 'смысл', 'значение', 'суть',
      'функция', 'роль', 'задача', 'цель', 'принцип', 'метод', 'способ',
      'пример', 'случай', 'ситуация', 'обстоятельство', 'условие'
    ]
    
    for (const keyword of keywords) {
      if (lowerText.includes(keyword)) {
        questionWords.push(keyword)
      }
    }
    
    return questionWords
  }

  const sendMessageToAI = async (chatId) => {
    const messageText = inputValue.trim()
    
    // Формируем контекст диалога
    const dialogContext = buildDialogContext(messages, messageText)
    
    console.log('Контекст диалога:', dialogContext)
    
    const userMessage = {
      id: Date.now().toString(),
      text: messageText,
      sender: 'user',
      timestamp: new Date().toISOString()
    }

    // Получаем текущие сообщения для этого чата
    const currentChat = chats.find(c => c.id === chatId)
    const currentMessages = currentChat ? currentChat.messages : []

    // Добавляем сообщение пользователя
    const newMessages = [...currentMessages, userMessage]
    setMessages(newMessages)
    setInputValue('')
    setIsTyping(true)

    // Обновляем чат с новым сообщением и генерируем название для нового чата
    setChats(prev => prev.map(chat => 
      chat.id === chatId 
        ? { 
            ...chat, 
            messages: newMessages, 
            title: chat.title === 'Новый чат' ? generateChatTitle(messageText) : chat.title 
          }
        : chat
    ))

    try {
      // Обновляем статус на "connecting" при отправке сообщения
      setAgentStatus('connecting')
      
      // Получаем RAG контекст для вопроса
      const ragContext = await getRAGContext(messageText)
      console.log('RAG контекст:', ragContext) // Отладка
      
      // Формируем улучшенный промпт: базовый (фронтовый) + поведенческий (из JSON) + правило "ответ-сперва"
      let fullPrompt = baseSystemPrompt
      
      // Добавляем текст выбранного системного промпта из JSON (поведенческий слой)
      const selectedPromptText = (promptsById[currentPromptId]?.system_prompt || '').trim()
      if (selectedPromptText) {
        fullPrompt += `\n\n— — —\nПОВЕДЕНЧЕСКИЙ ПРОМПТ (${currentPromptId}):\n${selectedPromptText}\n`
        // Дополнительно подчеркиваем запрет меток для structured промпта
        if (currentPromptId === 'educational_v8_structured') {
          fullPrompt += `\nКРИТИЧНО ДЛЯ ЭТОГО ПРОМПТА: НИКОГДА не используй метки "### ОБЪЯСНЕНИЕ:", "### ОБРАТНАЯ СВЯЗЬ:", "### УПРАЖНЕНИЕ:", "### ВОПРАЖНЕНИЕ:", "### ВОПРОС ДЛЯ ПРОВЕРКИ:" в ответе. Отвечай естественным языком, просто структурируй текст абзацами.\n`
        }
      }
      
      // Явно добавляем правило "ответ-сперва" для единообразия с бэкендом
      fullPrompt += `\nВАЖНО: СНАЧАЛА ДАЙ ПОЛНЫЙ ОТВЕТ ПО КОНТЕКСТУ (цельный и самодостаточный), А ЗАТЕМ ДОБАВЬ СТРОКУ 'Вопрос для проверки:' с одним коротким вопросом-проверкой. Никогда не начинай ответ с проверочного вопроса.\n`
      fullPrompt += `КРИТИЧНО: НИКОГДА не используй технические метки типа "### ОБЪЯСНЕНИЕ:", "### ОБРАТНАЯ СВЯЗЬ:", "### УПРАЖНЕНИЕ:", "### ВОПРАЖНЕНИЕ:", "### ВОПРОС ДЛЯ ПРОВЕРКИ:" в ответе. Отвечай естественным языком без таких меток. Просто пиши текст, а проверочный вопрос начинай с "Вопрос для проверки:" или "Проверочный вопрос:" обычным текстом.\n`
      fullPrompt += `КРИТИЧНО: НИКОГДА не пиши обратную связь или оценку ответа, если пользователь еще не ответил на твой вопрос. Обратная связь пишется ТОЛЬКО когда пользователь отвечает на твой проверочный вопрос.\n`
      
      // Добавляем контекст диалога
      fullPrompt += `\n\nКОНТЕКСТ ДИАЛОГА:\n${dialogContext}\n\n`
      
      // Добавляем явные инструкции по анализу
      fullPrompt += `АНАЛИЗИРУЙ КОНТЕКСТ ВЫШЕ:\n`
      fullPrompt += `1. Последнее сообщение пользователя: "${messageText}"\n`
      fullPrompt += `2. Содержит ли оно знак вопроса "?"? ${messageText.includes('?') ? 'ДА' : 'НЕТ'}\n`
      if (!messageText.includes('?')) {
        fullPrompt += `3. ВНИМАНИЕ: НЕТ знака вопроса! Это ОТВЕТ на твой проверочный вопрос.\n`
        fullPrompt += `4. Твоя задача: Оценить ответ пользователя, дать обратную связь, похвалить или исправить.\n`
        fullPrompt += `5. НЕ ищи информацию в лекциях - это ответ на твой вопрос!\n`
        fullPrompt += `6. КРИТИЧНО: После обратной связи НЕ задавай новый вопрос. Просто заверши ответ обратной связью.\n`
        fullPrompt += `7. НИКОГДА не используй технические метки типа "### ОБЪЯСНЕНИЕ:", "### ОБРАТНАЯ СВЯЗЬ:", "### УПРАЖНЕНИЕ:" в ответе. Отвечай естественным языком.\n\n`
      } else {
        fullPrompt += `3. ЕСТЬ знак вопроса - это НОВЫЙ ВОПРОС пользователя.\n`
        fullPrompt += `4. Отвечай на него, используя информацию из лекций.\n\n`
      }
      
      // Добавляем RAG контекст только если это новый вопрос
      if (messageText.includes('?') && ragContext && ragContext.trim().length > 10) {
        fullPrompt += `ИНФОРМАЦИЯ ИЗ ЛЕКЦИЙ:\n${ragContext}\n\n`
        fullPrompt += `Используй ТОЛЬКО эту информацию для ответа. Если есть номер (например, "Лемма 2.1.1") - выпиши его полностью с номером.\n\n`
      } else if (messageText.includes('?')) {
        fullPrompt += `В лекциях НЕТ информации по этому вопросу.\n`
        fullPrompt += `Ответь: "Этот вопрос не рассматривается в доступных лекциях."\n`
        fullPrompt += `НЕ задавай проверочный вопрос.\n\n`
      }
      
      fullPrompt += `ОТВЕТ:`
      
      console.log('=== ОТЛАДКА ПРОМПТА ===')
      console.log('Контекст диалога:', dialogContext)
      console.log('Последнее сообщение пользователя:', messageText)
      console.log('Содержит знак вопроса:', messageText.includes('?'))
      console.log('RAG контекст:', ragContext)
      console.log('Полный промпт:', fullPrompt)
      console.log('=== КОНЕЦ ОТЛАДКИ ===')
      
      // Отправляем запрос к Ollama через прокси
      const response = await fetch('http://localhost:3001/api/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: currentModel,
          prompt: fullPrompt,
          stream: false
        })
      })

      if (response.ok) {
        const data = await response.json()
        console.log('Ответ от Ollama:', data)
        
        // Проверяем структуру ответа для Ollama API
        let responseText = 'Ответ получен'
        
        if (data.response) {
          responseText = data.response.trim()
        } else if (data.message) {
          responseText = data.message.trim()
        } else if (data.text) {
          responseText = data.text.trim()
        } else {
          responseText = `Получен ответ: ${JSON.stringify(data)}`
        }
        
        let responseEnhancedText = responseText
        
        // Опциональная оценка качества через /evaluate
        if (evaluateQuality) {
          try {
            const evalRes = await fetch('http://127.0.0.1:8000/evaluate', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                query: messageText,
                response: responseText,
                rag_context: ragContext || ''
              })
            })
            if (evalRes.ok) {
              const evalData = await evalRes.json()
              const m = (evalData && evalData.metrics) ? evalData.metrics : {}
              const f1 = (m.f1 ?? 0).toFixed(2)
              const prec = (m.precision ?? 0).toFixed(2)
              const rec = (m.recall ?? 0).toFixed(2)
              const hall = (m.hallucination ?? 0).toFixed(2)
              const faith = (m.faithfulness ?? 0).toFixed(2)
              const ctxu = (m.context_utilization ?? 0).toFixed(2)
              responseEnhancedText = `${responseText}\n\n— — —\nОценка ответа (RAGChecker): F1=${f1}, Precision=${prec}, Recall=${rec}, Hallucination=${hall}, Faithfulness=${faith}, ContextUtilization=${ctxu}`
              console.log('Оценка качества:', evalData)
            }
          } catch (e) {
            console.log('Ошибка оценки качества:', e)
          }
        }
        
        const assistantMessage = {
          id: (Date.now() + 1).toString(),
          text: responseEnhancedText,
          sender: 'assistant',
          timestamp: new Date().toISOString()
        }

        const finalMessages = [...newMessages, assistantMessage]
        setMessages(finalMessages)

        // Обновляем чат с ответом ассистента
        setChats(prev => prev.map(chat => 
          chat.id === chatId 
            ? { ...chat, messages: finalMessages }
            : chat
        ))
        
        // Устанавливаем статус "connected" после успешного ответа
        setAgentStatus('connected')
      } else {
        const errorText = await response.text()
        console.log('Ошибка ответа:', response.status, errorText)
        throw new Error(`Ошибка ${response.status}: ${errorText}`)
      }
    } catch (error) {
      console.error('Ошибка:', error)
      const errorMessage = {
        id: (Date.now() + 1).toString(),
        text: 'Извините, произошла ошибка при обращении к AI агенту. Проверьте, что сервер запущен.',
        sender: 'assistant',
        timestamp: new Date().toISOString()
      }

      const finalMessages = [...newMessages, errorMessage]
      setMessages(finalMessages)

      setChats(prev => prev.map(chat => 
        chat.id === chatId 
          ? { ...chat, messages: finalMessages }
          : chat
      ))
      
      // Устанавливаем статус "connected" даже при ошибке, чтобы пользователь мог попробовать снова
      setAgentStatus('connected')
    } finally {
      setIsTyping(false)
    }
  }

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const getStatusText = () => {
    switch (agentStatus) {
      case 'connected': return `Модель ${currentModel} подключена`
      case 'connecting': return `Подключение к ${currentModel}...`
      case 'disconnected': return `Модель ${currentModel} отключена`
      default: return 'Неизвестный статус'
    }
  }

  const getStatusIcon = () => {
    switch (agentStatus) {
      case 'connected': return <Wifi className="w-4 h-4" />
      case 'connecting': return <Loader className="w-4 h-4 animate-spin" />
      case 'disconnected': return <WifiOff className="w-4 h-4" />
      default: return <WifiOff className="w-4 h-4" />
    }
  }

  return (
    <div className="app">
      {/* Боковая панель */}
      <div className="sidebar">
        <div className="sidebar-header">
          <button className="new-chat-btn" onClick={createNewChat}>
            <Plus className="w-4 h-4" />
            Создать чат
          </button>
          <button 
            className="process-lectures-btn" 
            onClick={() => processLectures(false)}
            disabled={isProcessingLectures}
          >
            <FileText className="w-4 h-4" />
            {isProcessingLectures ? 'Обработка...' : 'Обработать лекции'}
          </button>
          
          <button 
            className="process-lectures-btn" 
            onClick={() => processLectures(true)}
            disabled={isProcessingLectures}
            title="Очистить базу и обработать лекции заново"
          >
            <FileText className="w-4 h-4" />
            {isProcessingLectures ? 'Обработка...' : 'Переобработать'}
          </button>
          
          <button 
            className="clear-database-btn" 
            onClick={clearDatabase}
            title="Очистить базу данных"
          >
            <Trash2 className="w-4 h-4" />
            Очистить БД
          </button>
          
          <button 
            className={`nav-btn ${currentPage === 'chat' ? 'active' : ''}`}
            onClick={() => setCurrentPage('chat')}
            title="Чат с AI"
          >
            <Bot className="w-4 h-4" />
            Чат
          </button>
          
          <button 
            className={`nav-btn ${currentPage === 'quiz' ? 'active' : ''}`}
            onClick={() => setCurrentPage('quiz')}
            title="Генерация опросов"
          >
            <BookOpen className="w-4 h-4" />
            Опросы
          </button>
          {chats.length > 0 && (
            <button 
              className="clear-all-btn" 
              onClick={clearAllChats}
              title="Удалить все чаты"
            >
              <Trash2 className="w-4 h-4" />
              Очистить всё
            </button>
          )}
        </div>
        
        <div className="chat-list">
          {chats.map(chat => (
            <div
              key={chat.id}
              className={`chat-item ${currentChatId === chat.id ? 'active' : ''}`}
              onClick={() => setCurrentChatId(chat.id)}
            >
              <span className="chat-title">{chat.title}</span>
              <button
                className="delete-chat-btn"
                onClick={(e) => deleteChat(chat.id, e)}
                title="Удалить чат"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Основная область */}
      <div className="main-content">
        {currentPage === 'quiz' ? (
          <QuizPage onBack={() => setCurrentPage('chat')} />
        ) : (
          <>
        <div className="chat-header">
          <h2>{chats.find(c => c.id === currentChatId)?.title || 'AI Чат Ассистент'}</h2>
          <div className="status-indicator">
            <div className={`status-dot ${agentStatus}`}></div>
            <span>{getStatusText()}</span>
            {getStatusIcon()}
          </div>
          <div className="filters-container">
            {/* Подсказка по активному поведенческому промпту */}
            <div className="prompt-hint" title={promptsById[currentPromptId]?.description || ''}>
              🧩 {currentPromptId || 'Промпт не выбран'}
              {promptsById[currentPromptId]?.version ? ` (v${promptsById[currentPromptId].version})` : ''}
            </div>
            {/* Выбор промпта */}
            <div className="model-selector">
              <button 
                className="model-button"
                onClick={() => setShowPromptSelector(!showPromptSelector)}
                title="Сменить системный промпт"
              >
                🧩 {currentPromptId || 'Промпт'}
              </button>
              {showPromptSelector && (
                <div className="model-dropdown">
                  <div className="model-dropdown-header">
                    <span>Выберите промпт:</span>
                    <button 
                      className="close-button"
                      onClick={() => setShowPromptSelector(false)}
                    >
                      ✕
                    </button>
                  </div>
                  {availablePrompts.map((p) => (
                    <button
                      key={p.system_prompt_id}
                      className={`model-option ${currentPromptId === p.system_prompt_id ? 'active' : ''}`}
                      onClick={() => changePrompt(p.system_prompt_id)}
                    >
                      <div className="model-name">{p.system_prompt_id} ({p.version})</div>
                      <div className="model-size">{p.description}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="model-selector">
              <button 
                className="model-button"
                onClick={() => setShowModelSelector(!showModelSelector)}
                title="Сменить модель"
              >
                🔄 {currentModel}
              </button>
              {showModelSelector && (
                <div className="model-dropdown">
                  <div className="model-dropdown-header">
                    <span>Выберите модель:</span>
                    <button 
                      className="close-button"
                      onClick={() => setShowModelSelector(false)}
                    >
                      ✕
                    </button>
                  </div>
                  {availableModels.map((model) => (
                    <button
                      key={model.name}
                      className={`model-option ${currentModel === model.name ? 'active' : ''}`}
                      onClick={() => changeModel(model.name)}
                    >
                      <div className="model-name">{model.name}</div>
                      <div className="model-size">{model.size}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
            
            <div className="lecture-selector">
              <button 
                className="lecture-button"
                onClick={() => setShowLectureSelector(!showLectureSelector)}
                title="Выбрать лекцию для поиска"
              >
                📚 {selectedLecture === 'all' ? 'Все лекции' : selectedLecture}
              </button>
              {showLectureSelector && (
                <div className="lecture-dropdown">
                  <div className="lecture-dropdown-header">
                    <span>Выберите лекцию:</span>
                    <button 
                      className="close-button"
                      onClick={() => setShowLectureSelector(false)}
                    >
                      ✕
                    </button>
                  </div>
                  <button
                    className={`lecture-option ${selectedLecture === 'all' ? 'active' : ''}`}
                    onClick={() => changeLecture('all')}
                  >
                    <div className="lecture-name">Все лекции</div>
                    <div className="lecture-desc">Поиск по всем материалам</div>
                  </button>
                  {availableLectures.map((lecture) => (
                    <button
                      key={lecture.filename}
                      className={`lecture-option ${selectedLecture === lecture.display_name ? 'active' : ''}`}
                      onClick={() => changeLecture(lecture.display_name)}
                    >
                      <div className="lecture-name">{lecture.display_name}</div>
                      <div className="lecture-desc">{lecture.filename}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
            {/* Переключатель простого поиска */}
            <label className="p-2 text-xs flex items-center gap-2">
              <input
                type="checkbox"
                checked={simpleSearch}
                onChange={(e) => setSimpleSearch(e.target.checked)}
              />
              Простой поиск
            </label>
          </div>
        </div>

        {currentChatId ? (
          <>
            {/* Область сообщений */}
            <div className="messages-container">
              {messages.map(message => (
                <div key={message.id} className={`message ${message.sender}`}>
                  <div className="flex items-start gap-2">
                    {message.sender === 'user' ? (
                      <User className="w-4 h-4 mt-1 flex-shrink-0" />
                    ) : (
                      <Bot className="w-4 h-4 mt-1 flex-shrink-0" />
                    )}
                    <div className="flex-1">
                      <MessageContent text={message.text} />
                      <div className="text-xs opacity-70 mt-1">
                        {new Date(message.timestamp).toLocaleTimeString()}
                      </div>
                    </div>
                  </div>
                </div>
              ))}
              
              {isTyping && (
                <div className="message assistant">
                  <div className="flex items-center gap-2">
                    <Bot className="w-4 h-4" />
                    <div className="typing-indicator">
                      <span>AI печатает</span>
                      <div className="typing-dots">
                        <div className="typing-dot"></div>
                        <div className="typing-dot"></div>
                        <div className="typing-dot"></div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
              
              <div ref={messagesEndRef} />
            </div>

            {/* Поле ввода */}
            <div className="input-container">
              <div className="input-wrapper">
                <textarea
                  ref={inputRef}
                  className="message-input"
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  placeholder="Введите ваше сообщение..."
                  rows="1"
                  disabled={agentStatus !== 'connected'}
                />
                {/* Флаг оценки качества */}
                <label className="p-2 text-xs flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={evaluateQuality}
                    onChange={(e) => setEvaluateQuality(e.target.checked)}
                  />
                  Оценивать качество
                </label>
                <button
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                  onClick={checkAgentStatus}
                  title="Проверить статус агента"
                >
                  <Wifi className="w-4 h-4" />
                </button>
                {/* Быстрые кнопки аналитики */}
                <button
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                  onClick={async () => {
                    try {
                      const res = await fetch('http://127.0.0.1:8000/analytics/metrics')
                      if (res.ok) {
                        const data = await res.json()
                        alert(`Метрики: F1=${(data.avg_f1||0).toFixed(2)}, Hallucination=${(data.avg_hallucination||0).toFixed(2)}`)
                      }
                    } catch (e) {}
                  }}
                  title="Показать агрегированные метрики"
                >
                  📊
                </button>
                <button
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                  onClick={async () => {
                    try {
                      const res = await fetch('http://127.0.0.1:8000/analytics/reports/daily', { method: 'POST' })
                      if (res.ok) {
                        const data = await res.json()
                        alert(`Отчет создан: ${data.filename}`)
                      }
                    } catch (e) {}
                  }}
                  title="Сгенерировать ежедневный отчет"
                >
                  📄
                </button>
                <button
                  className="send-btn"
                  onClick={sendMessage}
                  disabled={!inputValue.trim() || agentStatus !== 'connected'}
                  title={agentStatus !== 'connected' ? `Статус: ${agentStatus}` : 'Отправить сообщение'}
                >
                  <Send className="w-4 h-4" />
                </button>
              </div>
            </div>
          </>
        ) : (
          /* Экран приветствия с полем ввода */
          <div className="welcome-screen">
            <Bot className="welcome-icon" />
            <h1 className="welcome-title">Добро пожаловать в AI Чат Ассистент</h1>
            <p className="welcome-subtitle">
              Введи своё первое сообщение и я помогу
            </p>
            
            <div className="welcome-input-container">
              <div className="welcome-input-wrapper">
                <textarea
                  ref={inputRef}
                  className="welcome-message-input"
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyPress={handleKeyPress}
                  placeholder="Введите ваше сообщение..."
                  rows="1"
                  disabled={agentStatus !== 'connected'}
                />
            <label className="p-2 text-xs flex items-center gap-2">
              <input
                type="checkbox"
                checked={evaluateQuality}
                onChange={(e) => setEvaluateQuality(e.target.checked)}
              />
              Оценивать качество
            </label>
                <button
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                  onClick={checkAgentStatus}
                  title="Проверить статус агента"
                >
                  <Wifi className="w-4 h-4" />
                </button>
                <button
                  className="welcome-send-btn"
                  onClick={sendMessage}
                  disabled={!inputValue.trim() || agentStatus !== 'connected'}
                  title={agentStatus !== 'connected' ? `Статус: ${agentStatus}` : 'Отправить сообщение'}
                >
                  <Send className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>
        )}
          </>
        )}
      </div>
    </div>
  )
}

// CSS стили для селекторов
const selectorStyles = `
  .filters-container {
    display: flex;
    gap: 12px;
    margin-left: 16px;
  }

  .model-selector, .lecture-selector {
    position: relative;
  }

  .model-button, .lecture-button {
    background: #f0f0f0;
    border: 1px solid #ddd;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.2s;
    white-space: nowrap;
  }

  .model-button:hover, .lecture-button:hover {
    background: #e0e0e0;
  }

  .model-dropdown, .lecture-dropdown {
    position: absolute;
    top: 100%;
    right: 0;
    background: white;
    border: 1px solid #ddd;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    z-index: 1000;
    min-width: 280px;
    max-height: 300px;
    overflow-y: auto;
  }

  .model-dropdown-header, .lecture-dropdown-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 16px;
    border-bottom: 1px solid #eee;
    font-weight: 600;
    font-size: 14px;
  }

  .close-button {
    background: none;
    border: none;
    font-size: 16px;
    cursor: pointer;
    color: #666;
  }

  .model-option, .lecture-option {
    display: flex;
    flex-direction: column;
    padding: 12px 16px;
    border: none;
    background: none;
    width: 100%;
    text-align: left;
    cursor: pointer;
    transition: background 0.2s;
  }

  .model-option:hover, .lecture-option:hover {
    background: #f5f5f5;
  }

  .model-option.active, .lecture-option.active {
    background: #e3f2fd;
    color: #1976d2;
  }

  .model-name, .lecture-name {
    font-weight: 500;
    font-size: 14px;
  }

  .model-size, .lecture-desc {
    font-size: 12px;
    color: #666;
    margin-top: 2px;
  }

  .message-content {
    line-height: 1.6;
  }

  .message-content .MathJax {
    font-size: 1.1em;
  }

  .message-content .MathJax_Display {
    margin: 1em 0;
    text-align: center;
  }

  .message-content .MathJax_Display .MathJax {
    font-size: 1.2em;
  }

  .math-block {
    margin: 1em 0;
    text-align: center;
    padding: 0.5em;
    background: #f8f9fa;
    border-radius: 4px;
  }

  .lemma-title, .theorem-title, .definition-title {
    background: #d4edda;
    padding: 2px 6px;
    border-radius: 3px;
    font-weight: bold;
    color: #155724;
  }

  .lemma-header, .theorem-header, .definition-header {
    background: #d4edda;
    padding: 8px 12px;
    border-radius: 4px;
    font-weight: bold;
    color: #155724;
    margin-bottom: 12px;
    font-size: 1.1em;
  }

  .list-item {
    margin: 0.5em 0;
    padding-left: 1em;
  }

  .property-item {
    margin: 0.8em 0;
    padding-left: 1.5em;
    line-height: 1.5;
  }

  .property-number {
    font-weight: bold;
    margin-right: 0.5em;
  }

  .math-display {
    margin: 1em 0;
    text-align: center;
    padding: 0.8em;
    background: #f8f9fa;
    border-radius: 4px;
    border-left: 4px solid #007bff;
  }

  .message-content {
    font-family: 'Times New Roman', serif;
    line-height: 1.6;
    font-size: 14px;
  }

  .fallback-formula {
    background: #e9ecef;
    padding: 2px 6px;
    border-radius: 3px;
    font-family: 'Courier New', monospace;
    font-size: 0.9em;
    color: #495057;
  }

  .process-lectures-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    padding: 10px 14px;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.2s ease;
    margin-bottom: 6px;
  }

  .process-lectures-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
  }

  .process-lectures-btn:disabled {
    opacity: 0.6;
    cursor: not-allowed;
    transform: none;
  }

  .clear-database-btn {
    background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
    color: white;
    border: none;
    padding: 10px 14px;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.2s ease;
    margin-bottom: 6px;
  }

  .clear-database-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(255, 107, 107, 0.4);
  }

  .nav-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    padding: 10px 14px;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.2s ease;
    margin-bottom: 6px;
  }

  .nav-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
  }

  .nav-btn.active {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    box-shadow: 0 4px 12px rgba(79, 172, 254, 0.4);
  }

  /* Стили для страницы опросов */
  .quiz-container {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
  }

  .quiz-card {
    background: white;
    border-radius: 16px;
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.2);
  }

  .quiz-header {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    color: white;
    border-radius: 16px 16px 0 0;
    padding: 1.5rem;
  }

  .quiz-progress {
    background: rgba(255, 255, 255, 0.2);
    border-radius: 10px;
    height: 8px;
    overflow: hidden;
  }

  .quiz-progress-bar {
    background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
    height: 100%;
    transition: width 0.3s ease;
    border-radius: 10px;
  }

  .quiz-question {
    background: white;
    border-radius: 16px;
    padding: 3rem;
    margin-bottom: 2rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.1);
    border-left: 6px solid #4facfe;
  }

  .quiz-option {
    background: #f8fafc;
    border: 2px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    cursor: pointer;
    transition: all 0.3s ease;
    font-size: 1.1rem;
  }

  .quiz-option:hover {
    background: #e6f3ff;
    border-color: #4facfe;
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(79, 172, 254, 0.2);
  }

  .quiz-option.selected {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    color: white;
    border-color: #4facfe;
  }

  .quiz-option.correct {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white;
    border-color: #10b981;
  }

  .quiz-option.incorrect {
    background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
    color: #dc2626;
    border-color: #ef4444;
    font-weight: 600;
  }

  .quiz-explanation {
    background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
    border-left: 6px solid #3b82f6;
    border-radius: 12px;
    padding: 2rem;
    margin-top: 2rem;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.1);
  }

  .quiz-navigation {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 2rem 3rem;
    background: #f8fafc;
    border-radius: 0 0 16px 16px;
    margin-top: 2rem;
  }

  .quiz-btn {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    color: white;
    border: none;
    padding: 0.75rem 1.5rem;
    border-radius: 8px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s ease;
  }

  .quiz-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(79, 172, 254, 0.3);
  }

  .quiz-btn:disabled {
    background: #9ca3af;
    cursor: not-allowed;
    transform: none;
  }

  .quiz-btn-secondary {
    background: #6b7280;
  }

  .quiz-btn-secondary:hover {
    background: #4b5563;
  }

  /* Стили для ползунка */
  .slider {
    -webkit-appearance: none;
    appearance: none;
    background: transparent;
    cursor: pointer;
  }

  .slider::-webkit-slider-track {
    background: #e5e7eb;
    height: 8px;
    border-radius: 4px;
  }

  .slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    height: 20px;
    width: 20px;
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 4px 8px rgba(79, 172, 254, 0.3);
  }

  .slider::-moz-range-track {
    background: #e5e7eb;
    height: 8px;
    border-radius: 4px;
    border: none;
  }

  .slider::-moz-range-thumb {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    height: 20px;
    width: 20px;
    border-radius: 50%;
    cursor: pointer;
    border: none;
    box-shadow: 0 4px 8px rgba(79, 172, 254, 0.3);
  }

  /* Стили для навигации по вопросам */
  .question-nav-button {
    transition: all 0.2s ease;
    border: 2px solid transparent;
  }

  .question-nav-button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
  }

  .question-nav-button.active {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
  }

  .question-nav-button.answered {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
  }

  .question-nav-button.answered:hover {
    background: linear-gradient(135deg, #059669 0%, #047857 100%);
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.4);
  }

  /* Стили для кнопки генерации опроса */
  .quiz-generate-btn {
    width: 80px;
    height: 80px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    transition: all 0.3s ease;
    cursor: pointer;
  }

  .quiz-generate-btn:hover:not(:disabled) {
    background: linear-gradient(135deg, #5a67d8 0%, #6b46c1 100%);
    box-shadow: 0 12px 35px rgba(102, 126, 234, 0.4);
    transform: scale(1.05);
  }

  .quiz-generate-btn:active:not(:disabled) {
    transform: scale(0.95);
  }

  .quiz-generate-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
    transform: none;
  }

  /* Стили для блоков настроек */
  .quiz-settings-block {
    background: white;
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
    border: 2px solid #f1f5f9;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }

  .quiz-settings-block:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.12);
    border-color: #e2e8f0;
  }

  .quiz-settings-block::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
  }

  .quiz-settings-header {
    text-align: center;
    margin-bottom: 2rem;
  }

  .quiz-settings-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    display: block;
  }

  .quiz-settings-select {
    width: 100%;
    padding: 1rem 1.5rem;
    font-size: 1.1rem;
    border: 2px solid #e2e8f0;
    border-radius: 12px;
    background: #f8fafc;
    transition: all 0.3s ease;
    cursor: pointer;
  }

  .quiz-settings-select:focus {
    outline: none;
    border-color: #4facfe;
    background: white;
    box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.1);
  }

  .quiz-settings-select:hover {
    border-color: #cbd5e1;
    background: white;
  }

  .quiz-number-display {
    text-align: center;
    margin-bottom: 2rem;
  }

  .quiz-number-value {
    font-size: 4rem;
    font-weight: 800;
    color: #4facfe;
    display: block;
    line-height: 1;
  }

  .quiz-number-label {
    font-size: 1.2rem;
    color: #64748b;
    font-weight: 500;
  }

  .quiz-slider-container {
    display: flex;
    align-items: center;
    gap: 1rem;
  }

  .quiz-slider-min,
  .quiz-slider-max {
    font-size: 0.9rem;
    font-weight: 600;
    color: #64748b;
    min-width: 1.5rem;
    text-align: center;
  }

  .quiz-slider-track {
    flex: 1;
    position: relative;
    height: 8px;
    background: linear-gradient(135deg, #e2e8f0 0%, #cbd5e1 100%);
    border-radius: 4px;
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.1);
  }

  .quiz-slider {
    position: absolute;
    top: 50%;
    left: 0;
    right: 0;
    transform: translateY(-50%);
    width: 100%;
    height: 8px;
    background: transparent;
    outline: none;
    cursor: pointer;
    -webkit-appearance: none;
    appearance: none;
  }

  .quiz-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 24px;
    height: 24px;
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 4px 12px rgba(79, 172, 254, 0.4);
    transition: all 0.2s ease;
  }

  .quiz-slider::-webkit-slider-thumb:hover {
    transform: scale(1.1);
    box-shadow: 0 6px 16px rgba(79, 172, 254, 0.5);
  }

  .quiz-slider::-moz-range-thumb {
    width: 24px;
    height: 24px;
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    border-radius: 50%;
    cursor: pointer;
    border: none;
    box-shadow: 0 4px 12px rgba(79, 172, 254, 0.4);
    transition: all 0.2s ease;
  }

  .quiz-slider::-moz-range-thumb:hover {
    transform: scale(1.1);
    box-shadow: 0 6px 16px rgba(79, 172, 254, 0.5);
  }

  /* Стили для навигации по вопросам */
  .question-navigation-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(80px, 1fr));
    gap: 1rem;
    max-width: 800px;
    margin: 0 auto;
    padding: 1rem;
  }

  .question-nav-item {
    position: relative;
    width: 80px;
    height: 80px;
    border-radius: 16px;
    border: 3px solid transparent;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: all 0.3s ease;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    background: white;
  }

  .question-nav-item:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
  }

  .question-nav-number {
    font-size: 1.5rem;
    font-weight: 700;
    line-height: 1;
  }

  .question-nav-status {
    font-size: 1rem;
    margin-top: 0.25rem;
    font-weight: 800;
  }

  /* Активный вопрос */
  .question-nav-active {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    color: white;
    border-color: #4facfe;
    transform: scale(1.05);
    box-shadow: 0 8px 25px rgba(79, 172, 254, 0.4);
  }

  .question-nav-active:hover {
    transform: scale(1.08) translateY(-2px);
    box-shadow: 0 10px 30px rgba(79, 172, 254, 0.5);
  }

  /* Правильный ответ */
  .question-nav-correct {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    color: white;
    border-color: #10b981;
  }

  .question-nav-correct:hover {
    background: linear-gradient(135deg, #059669 0%, #047857 100%);
    box-shadow: 0 6px 20px rgba(16, 185, 129, 0.3);
  }

  /* Неправильный ответ */
  .question-nav-incorrect {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
    color: white;
    border-color: #ef4444;
  }

  .question-nav-incorrect:hover {
    background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%);
    box-shadow: 0 6px 20px rgba(239, 68, 68, 0.3);
  }

  /* Неотвеченный вопрос */
  .question-nav-unanswered {
    background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    color: #64748b;
    border-color: #cbd5e1;
  }

  .question-nav-unanswered:hover {
    background: linear-gradient(135deg, #e2e8f0 0%, #cbd5e1 100%);
    color: #475569;
    box-shadow: 0 6px 20px rgba(100, 116, 139, 0.2);
  }

  /* Анимация для статуса */
  .question-nav-status {
    animation: statusPulse 0.6s ease-in-out;
  }

  @keyframes statusPulse {
    0% {
      transform: scale(0);
      opacity: 0;
    }
    50% {
      transform: scale(1.2);
      opacity: 1;
    }
    100% {
      transform: scale(1);
      opacity: 1;
    }
  }

  /* Стили для типов сообщений */
  .message.user_response {
    border-left: 3px solid #10b981;
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.05) 0%, transparent 100%);
  }

  .message.model_question {
    border-left: 3px solid #3b82f6;
    background: linear-gradient(90deg, rgba(59, 130, 246, 0.05) 0%, transparent 100%);
  }

  .message.user_question {
    border-left: 3px solid #6b7280;
  }

  .message.model_response {
    border-left: 3px solid #8b5cf6;
  }
`

// Добавляем стили в head
if (typeof document !== 'undefined') {
  const style = document.createElement('style')
  style.textContent = selectorStyles
  document.head.appendChild(style)
}

export default App
