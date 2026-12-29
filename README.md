
# Retrieval-Augmented Generation (RAG) System

## Project Overview
This project is a Retrieval-Augmented Generation (RAG) system that answers questions using information from user-provided documents.

It retrieves relevant passages from documents and uses Gemini AI to generate answers based only on the retrieved information.

## Features
- Loads multiple text documents.
- Splits documents into smaller chunks.
- Generates embeddings using Gemini.
- Retrieves relevant passages using cosine similarity.
- Generates answers using Gemini AI.
- Displays retrieved passages with source filenames and chunk IDs.
- Provides an honest response when information is not available in the documents.

## Technologies Used
- Python
- Google Gemini API
- NumPy
- Google GenAI
- Python Dotenv

## Project Structure

```text
UpStart_Task_03_RAG/
│
├── documents/
│   ├── Machine_Learning.txt
│   ├── Artificial_Intelligence.txt
│   └── Python_Basics.txt
│
├── data/
│   └── embeddings.npy
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project folder and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

4. Run the project:

```bash
python main.py
```

## How It Works

1. Load documents from the documents folder.
2. Split the documents into smaller chunks.
3. Generate embeddings for each chunk.
4. Convert the user's question into an embedding.
5. Retrieve the most relevant passages using cosine similarity.
6. Generate an answer using Gemini AI.
7. Display the answer with source citations.

## Example

**Question:**
What are the types of Machine Learning?

**Expected Answer:**
- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

Sources are displayed with the answer.

## Special Feature

If the requested information is not available in the provided documents, the system responds:

"I could not find this information in the provided documents."

## Author
Meghana
