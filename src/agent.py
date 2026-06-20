import argparse
import ollama
from .retriever import retrieve
from .modes import MAX_HISTORY, detect_mode, build_messages

DEFAULT_MODEL = "gemma4:latest"


def parse_args():
    parser = argparse.ArgumentParser(description="Profesor de Grafos — CLI")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modelo Ollama a usar")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperatura (0.0-2.0)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Ventana de contexto en tokens")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P (0.0-1.0)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K")
    parser.add_argument("--repeat-penalty", type=float, default=1.1, help="Penalización por repetición")
    parser.add_argument("--list-models", action="store_true", help="Listar modelos disponibles y salir")
    return parser.parse_args()


def chat():
    args = parse_args()

    if args.list_models:
        try:
            models = [m.model for m in ollama.list().models]
            print("Modelos disponibles:")
            for m in models:
                print(f"  {m}")
        except Exception as e:
            print(f"Error al conectar con Ollama: {e}")
        return

    model = args.model
    llm_options = {
        "temperature": args.temperature,
        "num_ctx": args.num_ctx,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repeat_penalty": args.repeat_penalty,
    }

    history = []
    print(f"Profesor de Grafos — modelo: {model} — escribe 'salir' para terminar")
    print("Comandos: /guiado, /solución, /corregir\n")

    while True:
        query = input("Tú: ").strip()

        if query.lower() == "salir":
            print("Hasta luego!")
            break

        if not query:
            continue

        mode, clean_query = detect_mode(query)

        if not clean_query:
            print("Por favor escribe el enunciado después del comando.\n")
            continue

        chunks = retrieve(clean_query, n_results=3)
        messages = build_messages(mode, clean_query, chunks, history)

        try:
            response = ollama.chat(model=model, messages=messages, options=llm_options)
            answer = response["message"]["content"]
        except Exception as e:
            print(f"\nError al conectar con Ollama: {e}\n")
            continue

        history.append({"role": "user", "content": clean_query})
        history.append({"role": "assistant", "content": answer})
        if len(history) > MAX_HISTORY:
            history = history[-MAX_HISTORY:]

        print(f"\nAgente: {answer}")
        sources = list(set(chunk["source"] for chunk in chunks))
        print(f"\nFuentes: {', '.join(sources)}\n")
