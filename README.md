# Profesor de Grafos

RAG local sobre apuntes de grafos y complejidad computacional. Responde preguntas teóricas y ayuda con ejercicios usando únicamente el contenido de los apuntes.

## Estructura

- `docs/` — apuntes en PDF
- `src/ingest.py` — carga los documentos en ChromaDB
- `src/retriever.py` — busca fragmentos relevantes
- `src/modes.py` — lógica de modos y prompts
- `src/agent.py` — interfaz de línea de comandos
- `app.py` — interfaz web con Streamlit
- `db/` — base de datos vectorial local (no se sube a GitHub)

## Uso

### 1. Ingestar apuntes

Añade tus PDFs en `docs/` y ejecuta:

```bash
uv run python src/ingest.py
```

### 2. Interfaz web

```bash
uv run streamlit run app.py
```

### 3. Línea de comandos

```bash
uv run python main.py [--model MODELO] [--temperature T] [--num-ctx N] [--top-p P] [--top-k K] [--repeat-penalty R]
uv run python main.py --list-models   # lista los modelos disponibles en Ollama
```

## Modos

| Comando | Modo | Descripción |
|---|---|---|
| *(sin comando)* | Teórico | Pregunta teórica sobre los apuntes |
| `/guiado <ejercicio>` | Guiado | El asistente guía paso a paso sin dar la solución |
| `/solución <ejercicio>` | Solución | Solución completa respaldada por los apuntes |
| `/corregir <solución>` | Corrección | Revisa y corrige una solución del alumno |

## Modelos

- **LLM:** gemma4:latest (Ollama) — configurable desde la interfaz o por argumento
- **Embeddings:** paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers)
- **Vector DB:** ChromaDB (colección `grafos`)
