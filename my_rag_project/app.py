from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os
import sys

load_dotenv()

sys.path.append(os.path.join(os.path.dirname(__file__)))

from pipelines.indexing import run_indexing
from pipelines.query import get_query_pipeline

app = Flask(__name__)

print("Starting indexing...")
document_store = run_indexing()
print("Indexing complete.")

query_pipeline = get_query_pipeline(document_store)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question")
    
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        results = query_pipeline.run({
            "hyde_prompt": {"question": question},
            "rag_prompt": {"question": question}
        })
        
        answer = results["final_llm"]["replies"][0]
        return jsonify({"answer": answer})
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
