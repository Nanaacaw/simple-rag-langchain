# Simple LangChain RAG

This is a small retrieval-augmented generation example built with LangChain. It reads local `.md` and `.txt` files, splits them into chunks, embeds them with OpenAI, stores them in an in-memory vector store, retrieves the most relevant chunks for a question, and sends the grounded context to a chat model.

## What it uses

- `langchain_openai.ChatOpenAI`
- `langchain_openai.OpenAIEmbeddings`
- `langchain_text_splitters.RecursiveCharacterTextSplitter`
- `langchain_core.vectorstores.InMemoryVectorStore`

## Before you start

- Install Python 3.11 or newer.
- On Windows, prefer the official installer from `python.org` instead of relying on the Microsoft Store alias.
- Do not reuse an old `venv` from another machine. Create a fresh `.venv` inside this project.
- Create an OpenAI API key and put it in `.env`.

## Quick start (PowerShell)

1. Create and activate a virtual environment.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install the project.

```powershell
python -m pip install --upgrade pip
python -m pip install -e .
```

3. Create your env file.

```powershell
Copy-Item .env.example .env
```

4. Edit `.env` and set `OPENAI_API_KEY`.

5. Ask a question against the sample documents.

```powershell
python -m simple_rag --question "Which plan includes SSO?"
```

## Quick start (Command Prompt / cmd)

Run these commands from the project root:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e .
copy .env.example .env
notepad .env
python -m simple_rag --help
python -m simple_rag --question "Which plan includes SSO?"
```

## Interactive mode

If you omit `--question`, the app starts a simple REPL:

```text
python -m simple_rag
```

Type `exit` or `quit` to stop.

## Use your own documents

Put your `.md` or `.txt` files into `data/knowledge_base/`, or point the CLI at another folder:

```text
python -m simple_rag --data-dir path\to\docs --question "What is your refund policy?"
```

## Testing this project

This repository does not include an automated `pytest` suite yet.

The current way to test it is a CLI smoke test:

```text
python -m simple_rag --help
python -m simple_rag --question "Which plan includes SSO?"
```

## Notes

- This example rebuilds the in-memory index each time the program starts. That keeps the project simple.
- If you want persistent storage later, swap `InMemoryVectorStore` for Chroma, FAISS, PGVector, or another LangChain vector store.

## Windows troubleshooting

If you see errors like these:

- `Access is denied`
- `Unable to create process using "...WindowsApps...python.exe"`

then your environment is likely pointing at the Microsoft Store Python shim instead of a normal Python installation.

Recommended fix:

1. Install Python 3.11+ from `python.org`.
2. Close any open terminals.
3. In Windows Settings, disable the App execution aliases for `python.exe` and `python3.exe` if they point to the Microsoft Store.
4. Delete the broken local environment if you created one, for example `.venv` or `venv`.
5. Recreate it with:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -V
```

If PowerShell blocks `Activate.ps1`, use the `cmd` steps above or run the environment's interpreter directly:

```cmd
.venv\Scripts\python.exe -m simple_rag --help
```
