import React, { useState, useEffect, useRef } from 'react'
import { ArrowLeft, Play, CheckCircle, XCircle, RotateCcw, BookOpen } from 'lucide-react'

const QuizPage = ({ onBack }) => {
  const [lectures, setLectures] = useState([])
  const [selectedLecture, setSelectedLecture] = useState('')
  const [numQuestions, setNumQuestions] = useState(5)
  const [quiz, setQuiz] = useState(null)
  const [currentQuestion, setCurrentQuestion] = useState(0)
  const [userAnswers, setUserAnswers] = useState({})
  const [showResults, setShowResults] = useState(false)
  const [isGenerating, setIsGenerating] = useState(false)
  const [isLoading, setIsLoading] = useState(true)
  const [quizCompleted, setQuizCompleted] = useState(false)

  useEffect(() => {
    if (window.MathJax?.typesetPromise) return
    if (window.__quizMathJaxLoading) return

    window.__quizMathJaxLoading = true
    window.MathJax = window.MathJax || {
      tex: {
        inlineMath: [['$', '$']],
        displayMath: [['$$', '$$']],
        processEscapes: true
      },
      startup: {
        ready: () => {
          console.log('MathJax готов для QuizPage')
          window.MathJax.startup.defaultReady()
        }
      }
    }

    const script = document.createElement('script')
    script.id = 'mathjax-script-quiz'
    script.src = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js'
    script.async = true
    script.onerror = () => console.error('MathJax: ошибка загрузки на странице опросов')
    document.head.appendChild(script)
  }, [])

  const formatMathText = (text = '') => {
    if (!text) return ''
    return String(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/\n/g, '<br/>')
  }

  const MathText = ({ text = '', inline = false, className = '' }) => {
    const contentRef = useRef(null)
    useEffect(() => {
      if (!contentRef.current || !window.MathJax?.typesetPromise) return
      const node = contentRef.current
      window.MathJax.typesetClear?.([node])
      window.MathJax.typesetPromise([node]).catch(err =>
        console.warn('MathJax render error (QuizPage):', err)
      )
    }, [text])

    const Tag = inline ? 'span' : 'div'

    return (
      <Tag
        ref={contentRef}
        className={className}
        dangerouslySetInnerHTML={{ __html: formatMathText(text) }}
      />
    )
  }
  // Загрузка доступных лекций
  useEffect(() => {
    loadLectures()
  }, [])

  const loadLectures = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/quiz/lectures')
      const data = await response.json()
      setLectures(data.lectures || [])
    } catch (error) {
      console.error('Ошибка загрузки лекций:', error)
    } finally {
      setIsLoading(false)
    }
  }

  const generateQuiz = async () => {
    if (!selectedLecture) {
      alert('Выберите лекцию')
      return
    }

    setIsGenerating(true)
    try {
      const response = await fetch('http://127.0.0.1:8000/quiz/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          lecture_title: selectedLecture,
          num_questions: numQuestions
        })
      })

      const data = await response.json()
      
      if (data.error) {
        alert(`Ошибка генерации опроса: ${data.error}`)
        return
      }

      if (data.validation && !data.validation.valid) {
        alert(`Ошибки в опросе: ${data.validation.errors.join(', ')}`)
        return
      }

      setQuiz(data.quiz)
      setCurrentQuestion(0)
      setUserAnswers({})
      setShowResults(false)
      setQuizCompleted(false)
    } catch (error) {
      console.error('Ошибка генерации опроса:', error)
      alert('Ошибка подключения к серверу')
    } finally {
      setIsGenerating(false)
    }
  }

  const handleAnswerChange = (questionId, answer) => {
    setUserAnswers(prev => ({
      ...prev,
      [questionId]: answer
    }))
  }

  const submitQuiz = () => {
    setShowResults(true)
    setQuizCompleted(true)
  }

  const resetQuiz = () => {
    setQuiz(null)
    setCurrentQuestion(0)
    setUserAnswers({})
    setShowResults(false)
    setQuizCompleted(false)
  }

  const nextQuestion = () => {
    if (currentQuestion < quiz.questions.length - 1) {
      setCurrentQuestion(currentQuestion + 1)
    }
  }

  const prevQuestion = () => {
    if (currentQuestion > 0) {
      setCurrentQuestion(currentQuestion - 1)
    }
  }

  const renderQuestion = (question) => {
    const userAnswer = userAnswers[question.id]
    const isCorrect = userAnswer === question.correct_answer
    const isReadOnly = quizCompleted
    const isAnswered = userAnswer !== undefined && userAnswer !== ''

    if (question.type === 'multiple_choice') {
      return (
        <div className="space-y-3">
          {question.options.map((option, index) => (
            <div 
              key={index} 
              className={`quiz-option ${userAnswer && userAnswer.includes(option) ? 'selected' : ''} ${showResults && isAnswered && !isCorrect ? 'incorrect' : ''} ${isReadOnly ? 'cursor-default' : 'cursor-pointer'}`}
              onClick={() => {
                if (isReadOnly) return
                const currentAnswers = userAnswer || []
                let newAnswers
                if (currentAnswers.includes(option)) {
                  newAnswers = currentAnswers.filter(a => a !== option)
                } else {
                  newAnswers = [...currentAnswers, option]
                }
                handleAnswerChange(question.id, newAnswers)
              }}
            >
              <div className="flex items-center space-x-3">
                  <input
                    type="checkbox"
                    checked={userAnswer && userAnswer.includes(option)}
                    onChange={() => {}} // Обработка через onClick
                    className="w-4 h-4"
                    disabled={isReadOnly}
                  />
                <MathText text={option} inline className="text-base text-gray-900" />
              </div>
            </div>
          ))}
        </div>
      )
    }

    if (question.type === 'true_false') {
      return (
        <div className="space-y-3">
          <div 
            className={`quiz-option ${userAnswer === 'Верно' ? 'selected' : ''} ${showResults && isAnswered && !isCorrect && userAnswer === 'Верно' ? 'incorrect' : ''} ${isReadOnly ? 'cursor-default' : 'cursor-pointer'}`}
            onClick={() => {
              if (isReadOnly) return
              handleAnswerChange(question.id, 'Верно')
            }}
          >
            <div className="flex items-center space-x-3">
                <input
                  type="radio"
                  name={`question_${question.id}`}
                  checked={userAnswer === 'Верно'}
                  onChange={() => {}}
                  className="w-4 h-4"
                  disabled={isReadOnly}
                />
              <span>✅ Верно</span>
            </div>
          </div>
          <div 
            className={`quiz-option ${userAnswer === 'Неверно' ? 'selected' : ''} ${showResults && isAnswered && !isCorrect && userAnswer === 'Неверно' ? 'incorrect' : ''} ${isReadOnly ? 'cursor-default' : 'cursor-pointer'}`}
            onClick={() => {
              if (isReadOnly) return
              handleAnswerChange(question.id, 'Неверно')
            }}
          >
            <div className="flex items-center space-x-3">
              <input
                type="radio"
                name={`question_${question.id}`}
                checked={userAnswer === 'Неверно'}
                onChange={() => {}}
                className="w-4 h-4"
                disabled={isReadOnly}
              />
              <span>❌ Неверно</span>
            </div>
          </div>
        </div>
      )
    }

    if (question.type === 'numerical') {
      return (
        <div className="space-y-4">
          <input
            type="text"
            inputMode="numeric"
            pattern="[0-9]*\.?[0-9]*"
            value={userAnswer || ''}
            onChange={(e) => handleAnswerChange(question.id, e.target.value)}
            className={`w-full p-4 text-lg border-2 rounded-xl focus:ring-4 focus:ring-blue-500 focus:border-blue-500 transition-all ${
              showResults && isAnswered && !isCorrect 
                ? 'border-red-500 bg-red-50' 
                : 'border-gray-300 bg-white'
            }`}
            placeholder="Введите числовой ответ"
            disabled={isReadOnly}
          />
          {showResults && isAnswered && !isCorrect && (
            <div className="text-red-600 text-sm font-medium">
              Ваш ответ: {userAnswer}
            </div>
          )}
        </div>
      )
    }

    return null
  }

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-full">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Загрузка...</p>
        </div>
      </div>
    )
  }

  if (!quiz) {
    return (
      <div className="h-full flex flex-col">
        <div className="flex items-center justify-between p-6 border-b">
          <div className="flex items-center space-x-4">
            <button
              onClick={onBack}
              className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
            </button>
            <h1 className="text-2xl font-bold text-gray-800">Генерация опросов</h1>
          </div>
        </div>

        <div className="flex-1 p-8">
          <div className="max-w-4xl mx-auto">
            <div className="quiz-card p-8">
              <div className="mb-8">
                <div className="text-center mb-8">
                  <h2 className="text-3xl font-bold text-gray-900 mb-2 flex items-center justify-center">
                    <BookOpen className="w-8 h-8 mr-3 text-blue-600" />
                    Генерация опросов
                  </h2>
                  <p className="text-lg text-gray-600">Создайте персонализированный опрос по выбранной лекции</p>
                </div>

                <div className="grid md:grid-cols-2 gap-8">
                  {/* Выбор лекции */}
                  <div className="quiz-settings-block">
                    <div className="quiz-settings-header">
                      <div className="quiz-settings-icon">📚</div>
                    </div>
                    <select
                      value={selectedLecture}
                      onChange={(e) => setSelectedLecture(e.target.value)}
                      className="quiz-settings-select"
                    >
                      <option value="">Выберите лекцию...</option>
                      <option value="все лекции">📚 По всем лекциям</option>
                      {lectures.map((lecture, index) => (
                        <option key={index} value={lecture.display_name}>
                          {lecture.display_name}
                        </option>
                      ))}
                    </select>
                  </div>

                  {/* Количество вопросов */}
                  <div className="quiz-settings-block">
                    <div className="quiz-settings-header">
                      <div className="quiz-settings-icon">🔢</div>
                    </div>
                    <div className="quiz-number-display">
                      <span className="quiz-number-value">{numQuestions}</span>
                      <span className="quiz-number-label">вопросов</span>
                    </div>
                    <div className="quiz-slider-container">
                      <span className="quiz-slider-min">1</span>
                      <div className="quiz-slider-track">
                        <input
                          type="range"
                          min="1"
                          max="10"
                          value={numQuestions}
                          onChange={(e) => setNumQuestions(parseInt(e.target.value))}
                          className="quiz-slider"
                        />
                      </div>
                      <span className="quiz-slider-max">10</span>
                    </div>
                  </div>
                </div>

                {/* Кнопка генерации */}
                <div className="mt-12 text-center">
                  <button
                    onClick={generateQuiz}
                    disabled={isGenerating || !selectedLecture}
                    className="quiz-generate-btn"
                  >
                    {isGenerating ? (
                      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-white"></div>
                    ) : (
                      <Play className="w-8 h-8" />
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    )
  }

  const currentQ = quiz.questions[currentQuestion]
  const progress = ((currentQuestion + 1) / quiz.questions.length) * 100

  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between p-6 border-b">
        <div className="flex items-center space-x-4">
          <button
            onClick={resetQuiz}
            className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
          >
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <h1 className="text-xl font-bold text-gray-800">{quiz.quiz_title}</h1>
            <p className="text-sm text-gray-600">Лекция: {quiz.lecture}</p>
          </div>
        </div>
        <div className="flex items-center space-x-2">
          <button
            onClick={resetQuiz}
            className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
            title="Начать заново"
          >
            <RotateCcw className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Прогресс-бар */}
      <div className="quiz-header">
        <div className="quiz-progress mb-4">
          <div
            className="quiz-progress-bar"
            style={{ width: `${progress}%` }}
          ></div>
        </div>
        <p className="text-sm text-white/90">
          Вопрос {currentQuestion + 1} из {quiz.questions.length}
        </p>
      </div>

      <div className="flex-1 p-8 overflow-y-auto">
        <div className="max-w-4xl mx-auto">
          <div className="quiz-question">
            <div className="mb-8">
              <h2 className="text-2xl font-bold mb-6 text-gray-900">
                Вопрос {currentQuestion + 1}
              </h2>
              <MathText
                text={currentQ.question}
                className="text-xl text-gray-800 leading-relaxed mb-8"
              />
            </div>

            <div className="mb-8">
              {renderQuestion(currentQ)}
            </div>

          {showResults && (
            <div className="quiz-explanation">
              <h3 className="font-bold text-blue-800 mb-3 text-lg">✅ Правильный ответ:</h3>
              <MathText
                text={Array.isArray(currentQ.correct_answer) 
                  ? currentQ.correct_answer.join(', ') 
                  : currentQ.correct_answer}
                className="text-green-700 font-semibold mb-6 text-lg"
              />
              {currentQ.explanation && (
                <>
                  <h3 className="font-bold text-blue-800 mb-3 text-lg">💡 Объяснение:</h3>
                  <MathText
                    text={currentQ.explanation}
                    className="text-blue-700 text-base leading-relaxed"
                  />
                </>
              )}
            </div>
          )}

            <div className="quiz-navigation">
              {quizCompleted ? (
                <div className="flex flex-col space-y-4 w-full">
                  {/* Навигация по вопросам через ячейки */}
                  <div className="question-navigation-grid">
                    {quiz.questions.map((question, index) => {
                      const isAnswered = userAnswers[question.id] !== undefined && userAnswers[question.id] !== ''
                      const isCorrect = isAnswered && userAnswers[question.id] === question.correct_answer
                      
                      return (
                        <button
                          key={index}
                          onClick={() => setCurrentQuestion(index)}
                          className={`question-nav-item ${
                            currentQuestion === index
                              ? 'question-nav-active'
                              : isAnswered
                              ? isCorrect
                                ? 'question-nav-correct'
                                : 'question-nav-incorrect'
                              : 'question-nav-unanswered'
                          }`}
                          title={`Вопрос ${index + 1}${isAnswered ? (isCorrect ? ' - Правильно' : ' - Неправильно') : ' - Не отвечен'}`}
                        >
                          <div className="question-nav-number">{index + 1}</div>
                          {isAnswered && (
                            <div className="question-nav-status">
                              {isCorrect ? '✓' : '✗'}
                            </div>
                          )}
                        </button>
                      )
                    })}
                  </div>
                  
                  {/* Кнопка нового опроса */}
                  <div className="flex justify-center mt-6">
                    <button
                      onClick={resetQuiz}
                      className="quiz-btn px-8 py-3 text-lg"
                    >
                      🔄 Новый опрос
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex justify-between items-center w-full">
                  <button
                    onClick={prevQuestion}
                    disabled={currentQuestion === 0}
                    className="quiz-btn quiz-btn-secondary"
                  >
                    ← Назад
                  </button>

                  {currentQuestion === quiz.questions.length - 1 ? (
                    <button
                      onClick={submitQuiz}
                      className="quiz-btn"
                    >
                      ✅ Завершить опрос
                    </button>
                  ) : (
                    <button
                      onClick={nextQuestion}
                      disabled={!userAnswers[currentQ.id]}
                      className="quiz-btn"
                    >
                      Далее →
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

export default QuizPage
