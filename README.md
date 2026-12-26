# Flashcard-Agent Belajar

Flashcard-Agent Belajar is a Streamlit study app for data science students. Choose a chapter, read an AI-generated summary, and practice with case-study flashcards backed by course notes and web references.

## Features

- Browse eight data science chapters and generate a summary for each.
- Flip flashcards to reveal answers, explanations, and source references.
- Mark subtopics complete or flag them for review. New practice sets prioritize flagged concepts.
- View the NLP evaluation and download the completed notebook comparing TF-IDF with multilingual MiniLM.

## Tech Stack

- **App:** Python, Streamlit, and CSS.
- **Generation:** A pretrained language model served by Groq (`openai/gpt-oss-20b` by default).
- **Retrieval:** Chapter filtering and Jaccard similarity over title tokens. The corpus contains 500 course entries and 100 web reference notes.

## Project Purpose

Built for an NLP final project, the app helps students move from reviewing a chapter to applying its concepts. Retrieval-augmented generation (RAG) supplies course context to the model. Practice feedback guides which concepts the agent picks next.

## Preview

Open [the local app](http://localhost:8501/) after starting Streamlit. Choose **Evaluasi Model**, generate a chapter summary, then flip a flashcard in **Latihan**.

## How to Build

Run these commands in PowerShell:

```powershell
git clone https://github.com/ratuqurratul33/flashcard-sainsdata-ai.git
cd flashcard-sainsdata-ai
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For [Streamlit Community Cloud](https://share.streamlit.io/), deploy `app.py` from the `main` branch and set `GROQ_API_KEY` in the app's **Secrets** settings.

## Notes

- The [evaluation notebook](notebooks/Evaluasi_Representasi_Flashcard.ipynb) contains saved results for 26 queries. TF-IDF and MiniLM are compared in the notebook; the app uses Jaccard retrieval.
- Learning progress is stored in the current Streamlit session. The app interface and study materials are in Indonesian.
