from typing import List
import numpy as np
from haystack import Pipeline, component, Document
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.converters import OutputAdapter

@component
class HypotheticalDocumentEmbedder:
    @component.output_types(hypothetical_embedding=List[float])
    def run(self, documents: List[Document]):
        stacked_embeddings = np.array([doc.embedding for doc in documents])
        avg_embeddings = np.mean(stacked_embeddings, axis=0)
        hyde_vector = avg_embeddings.reshape((1, len(avg_embeddings)))
        return {"hypothetical_embedding": hyde_vector[0].tolist()}

@component
class TextToDocument:
    @component.output_types(documents=List[Document])
    def run(self, replies: List[str]):
        return {"documents": [Document(content=d) for d in replies]}

def get_query_pipeline(document_store):
    hyde_template = """Given a question, generate a paragraph of text that answers the question.
    Question: {{question}}
    Paragraph:"""
    
    rag_template = """Answer the question based on the following context:
    Context:
    {% for doc in documents %}
        {{ doc.content }}
    {% endfor %}
    
    Question: {{question}}
    Answer:"""

    pipeline = Pipeline()
    
    pipeline.add_component("hyde_prompt", PromptBuilder(template=hyde_template))
    pipeline.add_component("hyde_gen", OpenAIGenerator(model="gpt-3.5-turbo", api_base_url="https://openrouter.ai/api/v1", generation_kwargs={"n": 5})) 
    pipeline.add_component("text_to_doc", TextToDocument())
    pipeline.add_component("hyde_embedder", SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2"))
    pipeline.add_component("hyde_aggregator", HypotheticalDocumentEmbedder())
    
    pipeline.add_component("retriever", InMemoryEmbeddingRetriever(document_store=document_store))
    pipeline.add_component("rag_prompt", PromptBuilder(template=rag_template))
    pipeline.add_component("final_llm", OpenAIGenerator(model="gpt-4o", api_base_url="https://openrouter.ai/api/v1", generation_kwargs={"max_tokens": 500}))

    pipeline.connect("hyde_prompt", "hyde_gen")
    pipeline.connect("hyde_gen.replies", "text_to_doc.replies")
    pipeline.connect("text_to_doc.documents", "hyde_embedder.documents")
    pipeline.connect("hyde_embedder.documents", "hyde_aggregator.documents")
    
    pipeline.connect("hyde_aggregator.hypothetical_embedding", "retriever.query_embedding")
    
    pipeline.connect("retriever", "rag_prompt.documents")
    pipeline.connect("rag_prompt", "final_llm")

    return pipeline
