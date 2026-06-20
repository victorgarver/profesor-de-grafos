import streamlit as st
import ollama
from src.retriever import retrieve
from src.modes import detect_mode, build_messages

DEFAULT_MODEL = "gemma4:latest"

st.set_page_config(
    page_title="Profesor de Grafos",
    page_icon="🕸️",
    layout="centered"
)

st.title("🕸️ Profesor de Grafos")
st.caption("Asistente para ejercicios y teoría de grafos")

# --- Sidebar: model & parameters ---
with st.sidebar:
    st.header("Modelo")

    try:
        available = [m.model for m in ollama.list().models]
    except Exception:
        available = [DEFAULT_MODEL]
        st.warning("No se pudo conectar con Ollama para listar modelos.")

    if not available:
        available = [DEFAULT_MODEL]

    default_idx = available.index(DEFAULT_MODEL) if DEFAULT_MODEL in available else 0
    model = st.selectbox("Modelo Ollama", available, index=default_idx)

    st.divider()
    st.header("Parámetros")

    temperature = st.slider(
        "Temperature",
        min_value=0.0, max_value=2.0, value=0.7, step=0.05,
        help="Controla la aleatoriedad. Más alto = más creativo, más bajo = más determinista."
    )
    num_ctx = st.select_slider(
        "Contexto (tokens)",
        options=[1024, 2048, 4096, 8192, 16384, 32768],
        value=4096,
        help="Tamaño de la ventana de contexto del modelo."
    )
    top_p = st.slider(
        "Top-P",
        min_value=0.0, max_value=1.0, value=0.9, step=0.05,
        help="Nucleus sampling: probabilidad acumulada para el muestreo."
    )
    top_k = st.slider(
        "Top-K",
        min_value=1, max_value=100, value=40, step=1,
        help="Número de tokens candidatos a considerar en cada paso."
    )
    repeat_penalty = st.slider(
        "Repeat penalty",
        min_value=1.0, max_value=2.0, value=1.1, step=0.05,
        help="Penalización por repetir tokens. 1.0 = sin penalización."
    )

llm_options = {
    "temperature": temperature,
    "num_ctx": num_ctx,
    "top_p": top_p,
    "top_k": top_k,
    "repeat_penalty": repeat_penalty,
}

# --- Commands help ---
with st.expander("📖 Comandos disponibles"):
    st.markdown("""
    - **Sin comando** — pregunta teórica sobre los apuntes
    - **/guiado** — el agente te guía paso a paso sin darte la solución
    - **/solucion** — genera la solución completa del ejercicio
    - **/corregir** — pega tu solución y el agente lo revisa
    """)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("image"):
            st.image(message["image"])

mode_labels = {
    "teorico": "💬 Pregunta teórica",
    "guiado": "🧭 Modo guiado",
    "solucion": "✅ Modo solución",
    "corregir": "🔍 Modo corrección",
}

uploaded_image = st.file_uploader(
    "Adjuntar imagen (opcional)",
    type=["png", "jpg", "jpeg", "gif", "webp"],
)

if query := st.chat_input("Escribe tu pregunta o usa /guiado, /solución, /corregir..."):
    image_bytes = uploaded_image.read() if uploaded_image else None

    with st.chat_message("user"):
        st.markdown(query)
        if image_bytes:
            st.image(image_bytes)
    st.session_state.messages.append({"role": "user", "content": query, "image": image_bytes})

    mode, clean_query = detect_mode(query)

    if not clean_query:
        with st.chat_message("assistant"):
            st.warning("Por favor escribe el enunciado después del comando.")
    else:
        chunks = retrieve(clean_query, n_results=4)
        history = st.session_state.messages[:-1]
        messages = build_messages(mode, clean_query, chunks, history)
        if image_bytes:
            messages[-1]["images"] = [image_bytes]

        with st.chat_message("assistant"):
            st.caption(mode_labels[mode])
            with st.spinner("Pensando..."):
                try:
                    response = ollama.chat(model=model or DEFAULT_MODEL, messages=messages, options=llm_options)
                    answer = response["message"]["content"]
                except Exception as e:
                    st.error(f"Error al conectar con Ollama: {e}")
                    st.session_state.messages.pop()
                    st.stop()

                st.markdown(answer)

                sources = list(set(chunk["source"] for chunk in chunks))
                with st.expander("📚 Fuentes"):
                    for source in sources:
                        st.write(f"- {source}")

        st.session_state.messages.append({"role": "assistant", "content": answer})
