# Laboratory Session 06: Building a Tool-Using AI Agent with Ollama & LangChain


## Objective
The objective of this practical activity is to design, implement and evaluate a tool-using AI Agent powered by a locally hosted model (`llama3.2:3b` via Ollama) and orchestrated with LangChain. The implementation covers:
* Building a tool-calling calculator agent and expanding it with multiple utility/system tools (Part A).
* Adding short-term conversation context and long-term persistent memory using SQLite (Part B).
* Integrating a Retrieval-Augmented Generation (RAG) retriever as an agent tool over a university knowledge base (Part C).
* Connecting external APIs via Google Cloud OAuth 2.0 to inspect today's schedule and create Google Calendar events (Part D).


## Tasks and Implementation

### Environment Setup (Google Colab)
* Started an Ollama server instance inside a Google Colab environment and pulled `llama3.2:3b` (for tool-calling reasoning) and `qwen3-embedding:0.6b` (for vector embeddings), verified via `ollama list`.
* Installed `langchain`, `langchain-ollama`, `langchain-community`, `langchain-chroma`, `pypdf`, `chromadb`, `psutil` and the Google Calendar API client libraries.

### Part A: Calculator Agent & Multi-Tool Expansion
* **Calculator Tool (`open_calculator`):** Implemented a safe mathematical expression evaluator bound to `ChatOllama(model="llama3.2:3b", temperature=0)` using `.bind_tools()`, paired with a system prompt instructing the model to invoke the calculator tool rather than computing mentally.
* **Multi-Tool Expansion:** Added tools for current date and time (`get_datetime`), note writing (`write_notepad`), file searching (`search_files`), text file creation (`create_file`) and system specifications (`get_system_info`) and tested all six lab exercise queries against the `/content/BSc_Data_Science` workspace.

### Part B: Short-Term & Long-Term SQLite Memory
* Created a SQLite database (`/content/sithuli_memory.db`) with a `memories` table to store persistent student facts.
* Implemented `save_student_memory` and `search_student_memory` tools alongside `open_calculator` and maintained active conversation history in short-term memory so Sithuli's name and BSc Data Science degree details are stored and recalled across turns.

### Part C: RAG-Powered AI Agent
* Built a Chroma vector store using `OllamaEmbeddings(model="qwen3-embedding:0.6b")` over university handbook documents covering BSc Data Science / computing modules and assessment policies.
* Registered `search_university_knowledge` alongside the calculator and SQLite memory tools so the agent retrieves grounded handbook passages with source and page metadata when asked about degree subjects.

### Part D: Google Calendar Integration (OAuth 2.0)
* Created a Google Cloud project (`University AI Assistant`), enabled the **Google Calendar API**, configured the OAuth consent screen with test user access, and created a Desktop OAuth client (`credentials.json`) to generate `token.json` for Google Calendar API authentication (kept excluded from GitHub).
* Implemented `check_todays_schedule` and `create_calendar_event` using ISO 8601 timestamps localized to `Asia/Colombo` (`+05:30`), and tested both schedule inspection and event creation through the agent loop.

---

## Results and Evidence

| Section | Test / Activity | Tool(s) Used | Result |
| :--- | :--- | :--- | :--- |
| **Setup** | Verify installed Ollama models (`ollama list`) | CLI (`ollama list`) | Confirmed `llama3.2:3b` and `qwen3-embedding:0.6b` available |
| **Part A.1** | `"perform 7*4"` | `open_calculator` | Selected tool, evaluated `7*4`, and returned `28` |
| **Part A.2** | 6 Multi-Tool Queries (Math, Date, Notepad, PDF Search, File Creation, System Specs) | `open_calculator`, `get_datetime`, `write_notepad`, `search_files`, `create_file`, `get_system_info` | Routed each query to its matching tool and returned expected outputs |
| **Part B** | Save name/degree (`Sithuli`, `BSc Data Science`) and recall via follow-up question | `save_student_memory`, `search_student_memory` | Stored fact in SQLite and recalled both name and degree accurately |
| **Part C** | `"What are the main subjects in the BSc Data Science programme?"` | `search_university_knowledge` | Retrieved core modules with handbook source and page citation |
| **Part D** | Check today's schedule and create a calendar event | `check_todays_schedule`, `create_calendar_event` | Checked calendar events and created a new event in Google Calendar |

### Screenshots
* ![Ollama Models](screenshots/01_ollama_models.png)
* ![Part A Calculator and Multi-Tools](screenshots/02_part_a_calculator_and_tools.png)
* ![Part B SQLite Memory](screenshots/03_part_b_sqlite_memory.png)
* ![Part C RAG Agent](screenshots/04_part_c_rag_agent.png)
* ![Part D Calendar Agent Output](screenshots/06_part_d_calendar_agent_output.png)
* ![Google Calendar Event Created](screenshots/07_google_calendar_event_created.png)

---

## Observations
* **Cloud VM Adaptation vs. Local GUI Automation:** Running in Google Colab provides a headless Linux environment without a Windows GUI (`pyautogui` / Windows Calculator / Windows Notepad), so adapting file, note and math tools to Colab's filesystem and safe expression evaluation allowed all tasks to run reliably.
* **OAuth 403 & Redirect Handling:** Encountering an OAuth `403: access_denied` error during testing highlighted the importance of adding the account under **Test users** while the consent screen is in Testing mode, avoiding deprecated `oob` redirect URIs and keeping `credentials.json` and `token.json` out of GitHub.
* **Prompt & Schema Clarity for Tool Calling:** Clear `@tool` docstrings, typed arguments and explicit timezone (`+05:30`) instructions helped `llama3.2:3b` select the right tool and format valid start/end timestamps for Google Calendar.

---

## Learning Outcomes
* Built tool-calling LLM agents in LangChain using a local Ollama model (`llama3.2:3b`) and structured tool execution loops.
* Combined short-term conversation state with persistent SQLite memory to retain user context across interactions.
* Integrated vector retrieval (`Chroma` + `qwen3-embedding:0.6b`) as an agent tool for grounded academic question answering.
* Configured Google OAuth 2.0 and Google Calendar API actions so an AI agent can read schedules and create calendar events.
