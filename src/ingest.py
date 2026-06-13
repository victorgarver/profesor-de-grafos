from pathlib import Path
import chromadb
import fitz  # pymupdf
import numpy as np
from sentence_transformers import SentenceTransformer

# Rutas
DOCS_DIR = Path(__file__).parent.parent / "docs"
DB_DIR = Path(__file__).parent.parent / "db"

# Modelo de embeddings
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(EMBEDDING_MODEL)

# Configuración ChromaDB local
client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(name="grafos", metadata={"hnsw:space": "cosine"})

def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def read_pdf(filepath: Path) -> str:
    doc = fitz.open(filepath)
    return "\n".join(str(page.get_text("text")) for page in doc)

def ingest_documents():
    pdf_files = list(DOCS_DIR.glob("*.pdf"))
    print(f"Encontrados {len(pdf_files)} documentos")

    for filepath in pdf_files:
        print(f"Procesando: {filepath.name}")
        text = read_pdf(filepath)
        chunks = chunk_text(text)

        embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            collection.upsert(
                documents=[chunk],
                embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
                ids=[f"{filepath.stem}_{i}"],
                metadatas=[{"source": filepath.name}]
            )

    print("✓ Ingestión completada")

if __name__ == "__main__":
    ingest_documents()
