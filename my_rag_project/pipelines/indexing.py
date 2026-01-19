from pathlib import Path
from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.converters.pypdf import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.writers import DocumentWriter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def run_indexing(document_store=None):
    if document_store is None:
        document_store = InMemoryDocumentStore()

    indexing_pipeline = Pipeline()
    indexing_pipeline.add_component("converter", PyPDFToDocument())
    indexing_pipeline.add_component("splitter", DocumentSplitter(split_by="word", split_length=200))
    indexing_pipeline.add_component("embedder", SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL))
    indexing_pipeline.add_component("writer", DocumentWriter(document_store=document_store))

    indexing_pipeline.connect("converter", "splitter")
    indexing_pipeline.connect("splitter", "embedder")
    indexing_pipeline.connect("embedder", "writer")

    database_path = Path(__file__).parent.parent / "database"
    pdf_files = list(database_path.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {database_path}")
        return document_store

    indexing_pipeline.run({"converter": {"sources": pdf_files}})
    print(f"Indexed {len(pdf_files)} files.")
    
    return document_store
