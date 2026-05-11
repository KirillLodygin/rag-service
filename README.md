# RAG Service

Изолированный RAG (Retrieval-Augmented Generation) микросервис для семантического поиска и ответов на вопросы по документам.

## Возможности

- Семантический поиск по документам с использованием sentence-transformers
- Вопрос-ответ система с извлечением ответов из контекста
- Статистика коллекции документов
- OCR обработка изображений и документов
- Веб-интерфейс для загрузки и обработки документов
- Прогресс обработки в реальном времени
- Автоматическая интеграция OCR с RAG
- Пакетная обработка документов
- Метрики производительности OCR
- Docker поддержка с полной контейнеризацией
- Мониторинг через health checks

## Архитектура

```
rag-service/
├── core/
│   ├── rag_engine_simple.py    # Simple RAG Engine
│   └── data_ingestion.py     # Data Ingestion Engine
├── api/
│   ├── rag_endpoints.py       # RAG API endpoints
│   ├── ocr_endpoints.py       # Basic OCR API endpoints
│   └── enhanced_ocr_endpoints.py # Enhanced OCR with RAG integration
├── static/
│   └── index.html           # Web interface
├── uploads/                  # Загруженные файлы
├── processed/               # Обработанные файлы
├── rag_storage/              # Хранилище RAG данных
├── docker_server.py          # FastAPI сервер
├── docker-compose.yml         # Docker Compose конфигурация
├── Dockerfile               # Docker образ
├── requirements.txt        # Python зависимости
├── sample_documents.jsonl  # Пример документов
└── README.md               # Этот файл
```

## Быстрый старт

### Интерфейсы

Основной веб-интерфейс доступен по адресу:
- http://localhost:8001/web - Веб-интерфейс обработки документов
- http://localhost:8001/docs - Swagger UI документация
- http://localhost:8001/redoc - ReDoc документация

### 1. Запуск с Docker Compose

```bash
git clone <repository>
cd rag-service
docker-compose up -d
```

Сервис будет доступен на http://localhost:8001

### 2. Локальный запуск

```bash
# Установка зависимостей
pip install -r requirements.txt

# Запуск сервера
python docker_server.py
```

## API Эндпоинты

### Основные эндпоинты

- `GET /` - Главная страница
- `GET /health` - Проверка здоровья сервиса
- `GET /rag/health` - Проверка здоровья RAG движка

### RAG эндпоинты

- `GET /rag/stats` - Статистика коллекции документов
- `POST /rag/search` - Семантический поиск
- `POST /rag/qa` - Вопрос-ответ система

### Enhanced OCR эндпоинты

- `POST /ocr/upload-enhanced` - Загрузка и обработка с RAG интеграцией
- `GET /ocr/progress/{task_id}` - Получение прогресса обработки
- `GET /ocr/tasks` - Список всех задач обработки
- `DELETE /ocr/tasks/{task_id}` - Удаление задачи
- `GET /ocr/metrics` - Метрики обработки документов
- `POST /ocr/batch-process` - Пакетная обработка документов

### Basic OCR эндпоинты (fallback)

- `POST /ocr/process` - Базовая обработка документов
- `POST /ocr/upload` - Базовая загрузка файла
- `GET /ocr/status/{task_id}` - Статус задачи
- `GET /ocr/engines` - Доступные OCR движки

## Примеры использования

### Поиск документов

```bash
curl -X POST "http://localhost:8001/rag/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "экологическая безопасность",
    "top_k": 5
  }'
```

### Вопрос-ответ

```bash
curl -X POST "http://localhost:8001/rag/qa" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Что такое экологическая безопасность?",
    "top_k": 3
  }'
```

### Enhanced OCR обработка

```bash
curl -X POST "http://localhost:8001/ocr/upload-enhanced" \
  -F "file=@document.pdf" \
  -F "ocr_engine=tesseract" \
  -F "ocr_dpi=150" \
  -F "ocr_languages=rus,eng" \
  -F "auto_add_to_rag=true"
```

### Пакетная обработка

```bash
curl -X POST "http://localhost:8001/ocr/batch-process" \
  -H "Content-Type: application/json" \
  -d '{
    "ocr_engine": "tesseract",
    "ocr_dpi": 150,
    "auto_add_to_rag": true,
    "chunk_size": 1000
  }'
```

## Метрики OCR

Система собирает следующие метрики для оценки работы OCR:

### Основные метрики

- **filename**: Имя обработанного файла
- **file_size_bytes**: Размер файла в байтах
- **processing_time_ms**: Время обработки в миллисекундах
- **total_chunks**: Общее количество созданных чанков
- **ocr_confidence_avg**: Средняя уверенность OCR (если доступно)
- **text_extraction_method**: Использованный метод извлечения текста
- **layout_detection_used**: Было ли использовано определение макета
- **pages_processed**: Количество обработанных страниц

### Агрегированные метрики

- **total_documents**: Общее количество обработанных документов
- **processed_documents**: Количество успешно обработанных документов
- **total_chunks**: Общее количество созданных чанков
- **avg_processing_time**: Среднее время обработки документа

### Получение метрик

```bash
# Получить все метрики
curl -X GET "http://localhost:8001/ocr/metrics"

# Получить прогресс конкретной задачи
curl -X GET "http://localhost:8001/ocr/progress/{task_id}"

# Получить список всех задач
curl -X GET "http://localhost:8001/ocr/tasks"
```

## Единый процесс обработки

Система обеспечивает полный цикл обработки документов:

1. **Загрузка**: Через веб-интерфейс или API
2. **OCR**: Извлечение текста из различных форматов
3. **Разбиение**: Интеллектуальное разделение на логические блоки
4. **Индексация**: Автоматическое добавление в RAG систему
5. **Поиск**: Семантический поиск и ответы на вопросы

### Пример полного процесса

```bash
# 1. Загрузка документа через веб-интерфейс
# Откройте http://localhost:8001/web

# 2. Автоматическая обработка
# OCR → Разбиение → Индексация

# 3. Проверка прогресса
curl -X GET "http://localhost:8001/ocr/progress/{task_id}"

# 4. Поиск по обработанному документу
curl -X POST "http://localhost:8001/rag/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "ваш запрос", "top_k": 5}'
```

## Конфигурация

### Переменные окружения

- `RAG_DOCUMENTS_PATH` - Путь к файлу с документами (по умолчанию: `/app/sample_documents.jsonl`)
- `RAG_STORAGE_DIR` - Директория для хранения RAG данных (по умолчанию: `/app/rag_storage`)
- `RAG_EMBEDDING_MODEL` - Модель эмбеддингов (по умолчанию: `paraphrase-multilingual-MiniLM-L12-v2`)
- `REDIS_URL` - URL Redis соединения (по умолчанию: `redis://redis:6379/0`)

### Формат документов

Документы должны быть в формате JSONL (JSON Lines):

```json
{"content": "Текст документа...", "metadata": {"source_file": "document.pdf", "page": 1, "chunk_type": "text"}}
{"content": "Другой текст...", "metadata": {"source_file": "doc2.pdf", "page": 2, "chunk_type": "text"}}
```

## Мониторинг

### Health Checks

- **Basic Health**: `GET /health` - Проверяет доступность сервиса
- **RAG Health**: `GET /rag/health` - Проверяет состояние RAG движка
- **Docker Health**: Автоматическая проверка каждые 30 секунд

### Логирование

Сервис использует структурированное логирование с уровнем INFO по умолчанию.

## Производительность

- **Модель эмбеддингов**: `paraphrase-multilingual-MiniLM-L12-v2`
- **Размер модели**: ~420MB
- **Скорость обработки**: ~100ms на запрос
- **Память**: ~1GB RAM

## Разработка

### Добавление новых эндпоинтов

1. Создайте новый файл в `api/`
2. Определите FastAPI router
3. Добавьте router в `server.py`

### Изменение RAG движка

Модифицируйте `core/rag_engine_simple.py` для изменения логики поиска и индексирования.

## Тестирование

```bash
# Запуск тестов
python -m pytest tests/

# Проверка эндпоинтов
python test_endpoints.py
```

## Деплоймент

### Docker

```bash
# Сборка образа
docker build -t rag-service .

# Запуск контейнера
docker run -p 8000:8000 rag-service
```

### Docker Compose

```bash
# Production запуск
docker-compose -f docker-compose.prod.yml up -d
```

