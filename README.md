# RAG Chatbot

A simple AI-powered chatbot that lets users upload a PDF and ask questions based on its content.

I built this project to understand how Retrieval-Augmented Generation (RAG) works and how an LLM can be connected with document search to provide useful answers.

## About the Project

The application takes a PDF uploaded by the user, extracts its text, splits the content into smaller chunks, and converts those chunks into embeddings.

FAISS is used to find the most relevant content when a user asks a question. The retrieved information is then passed to an LLM through the Groq API to generate an answer.

The chatbot uses the uploaded document as its source of information instead of simply generating answers from general knowledge.

## Features

- Upload and process PDF documents.
- Extract and split PDF text into chunks.
- Generate embeddings using Sentence Transformers.
- Search relevant content using FAISS.
- Generate answers using Groq API and GPT-OSS 120B.
- Interactive chat interface built with Streamlit.
- Clear or replace uploaded documents and start a fresh conversation.
- Personalized greetings using the user's name.

## Technologies Used

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Groq API
- GPT-OSS 120B

## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/maaneshaesha/RAG-Chatbot.git
```

**2. Open the project folder**

```bash
cd RAG-Chatbot
```

**3. Create and activate a virtual environment**

```bash
python -m venv .venv
.venv\Scripts\Activate
```

**4. Install the required packages**

```bash
pip install -r requirements.txt
```

**5. Configure the API key**

Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

You can get your API key from [Groq Console](https://console.groq.com/).

**6. Run the application**

```bash
streamlit run app.py
```

## Project Structure

```text
RAG-Chatbot/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## What I Learned

While building this project, I got hands-on experience with PDF processing, text chunking, embeddings, vector search, and integrating an LLM into a Streamlit application.

This project is one of my first steps into building applications using Generative AI and RAG.

live URL:https://ragbuddy-ai.streamlit.app/

## Author

Maanesha

GitHub: https://github.com/maaneshaesha
