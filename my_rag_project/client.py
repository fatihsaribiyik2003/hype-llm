import requests
import sys

def ask_question(question):
    url = "http://localhost:5000/ask"
    try:
        response = requests.post(url, json={"question": question})
        if response.status_code == 200:
            print(f"\nAnswer: {response.json().get('answer')}\n")
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the server. Make sure 'python app.py' is running.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask_question(question)
    else:
        print("Usage: python client.py <your question>")
        print("Example: python client.py What is the content of the PDF?")
        
        while True:
            user_input = input("Enter your question (or 'q' to quit): ")
            if user_input.lower() in ['q', 'quit', 'exit']:
                break
            ask_question(user_input)
