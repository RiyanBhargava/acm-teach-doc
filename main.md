# Agentic AI Workshop

- **Learn** how models, prompts, tools and workflows fit together.
- **Run** a small app builder powered by LangGraph and Groq.
- **Follow** an idea through the planner, architect, coder and reviewer.
- **Test** your generated website, edit its HTML, check the mobile layout and download the result.

## 1. Learn the Basics of Agentic AI

### 1.1 From Chatbots to Agents

- **One model call** takes an input and returns one answer. For example, ask a model to summarise a paragraph.
- **A workflow** follows steps and rules written by a developer. For example, one step writes a draft, a second checks it and a third revises it if needed.
- **An agent** can choose some of its next actions based on its goal and what it learns. For example, it could look up library hours, find a holiday notice and check the holiday schedule before answering.
- Use a workflow when the main steps are known. Give the model more control when it needs to react to what it finds. The workshop app uses a defined workflow with a review loop you can trace.
- You’ll see these ideas in coding assistants, research assistants and customer support systems that can look up information.

### 1.2 Careers in Agentic AI

![Career paths in agentic AI](assets/09-career-prospects.svg)

- **AI application engineers** connect models to products people use.
- **Automation engineers** connect tools and turn repeatable tasks into workflows.
- **Platform engineers** help keep models and services running reliably.
- **Evaluation engineers** design checks to see whether the output meets the goal.

### 1.3 Language Models, API Calls and Prompts

- Traditional machine learning often predicts a label or number, such as whether an email is spam. **Generative AI** produces content, such as a reply or a block of code.
- A **foundation model** is trained on large datasets and can be adapted to many tasks. **Inference** means using a trained model to produce a result. You can run a model locally or send a request to a hosted service. Our Python application uses the hosted **Groq API**.
- A **large language model (LLM)** processes text as **tokens**, which may be words, word fragments or punctuation. It generates a response by predicting tokens in sequence.
  - The **context window** limits the amount of information available during a call.
  - **Temperature** affects how widely the model samples responses. A low value can reduce variation, though two runs can still produce different answers.
- A model call can include several types of **messages**.
  - A **system message** gives the role, rules and expected output.
  - A **user message** supplies the task or input data.
  - An **assistant message** holds a model response. An application can include earlier messages when they’re relevant.
- Write prompts with a clear task, relevant information, a format and limits. Add a small example if the format could be interpreted in more than one way. In our app, the planner and coder use the same model with different system prompts.

### 1.4 Structured Output, Tools and MCP

- **Structured output** gives Python predictable fields. For example, the planner can return the following JSON object.

  ```json
  {"name": "Study Tasks", "features": ["Add a task", "Mark a task complete"]}
  ```

- **Pydantic** checks fields and types. A valid `features` list can still leave out a requirement, so you also need to check the meaning of the result.
- **Tool calling** lets a model request an operation with inputs. It could request `get_opening_hours` with a library name. The application checks the inputs, runs the function if allowed and can send the result back to the model.
  - Useful tools include calculators, document search and service APIs. Give tools clear names, specific inputs and useful error messages.
  - Our app uses the model’s function-calling interface to obtain structured responses. The model returns HTML as data and the browser runs it when you open the preview.
- **Model Context Protocol (MCP)** gives compatible applications a shared way to discover and use tools, resources and prompts supplied by MCP servers.

### 1.5 Planning, Agent Loops and Errors

- **Plan-and-execute** works well when you can decide the main steps upfront. Our planner lists what the app should do before the architect and coder begin.
- **ReAct**, short for *reason and act*, is a pattern for choosing an action, observing the result and deciding what to do next. The library example uses the holiday notice to decide whether to make another lookup.
- A **stop condition** tells a loop when to finish. Examples include completing the task, reaching a step or cost limit, hitting an error or needing human approval.
- Common failures include inventing information, picking the wrong tool, stopping too early and repeating a failing action. Provide useful error feedback and check outputs at each handoff.
  - Retry temporary failures with a limit. Correct invalid input and get help for permission errors.
  - Before retrying an action that can have an effect, such as sending a message, check whether it already succeeded.

### 1.6 Context, State, Memory and RAG

- **Context** is what the model can see on one call. It might include instructions, the request, tools, earlier results or relevant documents. Include what the current step needs so it fits in the context window.
- **State** is the data the application carries between steps. Our app stores the original request, plan, design, generated HTML, review findings and attempt count. A revision sees the previous HTML because Python passes it along.
- **Short-term memory** retains information from the current task. **Long-term memory** can retain preferences or facts across sessions. Our app starts each build with fresh state.
- **Retrieval-augmented generation (RAG)** finds relevant material and puts it in the prompt before the model answers. A school handbook assistant might split a handbook into chunks, turn them into numerical representations called **embeddings** and look up the chunks closest in meaning to a question.
  - **Agentic RAG** lets the model decide when to search, how to phrase the query and whether to search again.
  - **Fine-tuning** uses training examples to adjust how a model behaves, such as the style it writes in. Retrieval is often a better fit for facts that change, such as school schedules.

### 1.7 Workflow Patterns and LangGraph

- **Prompt chaining** passes one role’s answer to the next. Our architect builds on the planner’s features.
- **Routing** chooses a path. Our workflow ends or returns to the coder based on the reviewer’s findings and the attempt count.
- **Orchestrator and workers** divides a task among specialists, then combines their results. A research system could assign each worker a different question.
- **Evaluator and optimiser** uses feedback to improve an output. Our coder and reviewer form this loop.
- **Human in the loop** pauses for a person’s decision, such as approval before a message is sent.
- Specialists can use the same model with different instructions. Giving each role a narrower task can simplify its prompt, but every handoff requires clear inputs and outputs and can add time or cost.
- **LangChain** provides components for working with models, tools and responses. **LangGraph** connects steps in a graph.
  - A **node** does work. An **edge** says where to go next. A **conditional edge** chooses where to go based on state.
  - A **checkpointer** can save state to resume work, and an **interrupt** can pause for human input. The app uses an attempt limit and a graph execution limit to bound the review loop.

### 1.8 Safety, Tracing and Evaluation

- **Guardrails** are rules the application enforces, such as validating inputs, checking permissions and limiting how many attempts a workflow can make.
- A **sandbox** isolates code when it runs. Our preview lets generated JavaScript interact with its own page and restricts access to the surrounding builder, network requests and browser storage.
- **Prompt injection** occurs when text from a document, tool result or other input tries to change the model’s instructions. Keep data separate from role instructions and enforce important permissions in the application.
- **Tracing** records steps and errors so you can see where a problem started. The progress indicators in our app show which role is running. A fuller trace can also help investigate timing and failures. Keep secrets out of logs.
- **Evaluation** measures results against repeatable checks. Try normal inputs and edge cases, and compare quality, time and model calls. The reviewer reads generated code. Your browser tests show whether the page actually behaves as requested.

## 2. Get and Run the Workshop App

### 2.1 Prepare Your Computer

1. Install **Python 3.12**. On Windows, select **Add Python to PATH** if the installer offers it. Open a fresh terminal and check `python --version` on Windows or `python3 --version` on macOS or Linux.
2. Install a code editor such as **VS Code**. Have a web browser and an internet connection ready for installing packages and generating pages.
3. Create a **Groq API key** for the generation exercise. You can still run the built-in preview example while setting it up. [Groq Console](https://console.groq.com)
4. If you plan to clone the repository, install **Git** and check that `git --version` works in a fresh terminal. The ZIP option needs no Git installation. [Install Git](https://git-scm.com/downloads)

### 2.2 Get the Codebase

- **Option A. Clone the project.** Open a terminal in the folder where you keep your projects. Run the commands below, then open the new `acm-teach-codebase` folder in your editor. [GitHub repository](https://github.com/RiyanBhargava/acm-teach-codebase)

  ```text
  git clone https://github.com/RiyanBhargava/acm-teach-codebase.git
  cd acm-teach-codebase
  ```

- **Option B. Download the ZIP.** Extract the archive and open the `acm-teach-codebase-main` folder in your editor. If your operating system creates an extra folder during extraction, open the inner folder that contains the app files. [Download the codebase ZIP](https://github.com/RiyanBhargava/acm-teach-codebase/archive/refs/heads/main.zip)
- **For either option**, open a terminal in the folder containing `main.py`, `index.html`, `requirements.txt` and `.env.example`. In VS Code, use **Terminal → New Terminal** after opening that folder.

### 2.3 Create a Python Environment and Install Packages

- Use the commands for your operating system. The first command creates a project-specific environment named `.venv`. The second installs the dependencies with that environment’s Python.

- **Windows PowerShell**

  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```

  If `python` does not work but the Python launcher is installed, use `py -3.12 -m venv .venv` for the first command.

- **macOS or Linux**

  ```bash
  python3 -m venv .venv
  ./.venv/bin/python -m pip install -r requirements.txt
  ```

- Wait for installation to finish before you start the server. These commands use the virtual environment’s Python directly, so there is no separate activation step.

### 2.4 Add Your Groq Key

1. Copy `.env.example` to `.env` in the same project folder. If `.env` already exists, edit it directly and skip the copy command.

   **Windows PowerShell**

   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS or Linux**

   ```bash
   cp .env.example .env
   ```

2. Open `.env` in your editor. Replace `your_groq_api_key_here` on the `GROQ_API_KEY` line with your own key. Keep the template’s `GROQ_MODEL` value unless your Groq account needs a different model that supports function calling.
3. Save the file as `.env` beside `main.py`. Keep the key in this private file. The server reads it and the frontend only learns whether a key is configured.

### 2.5 Start the Server and Open the App

1. From the project folder, run the command for your operating system.

   **Windows PowerShell**

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```

   **macOS or Linux**

   ```bash
   ./.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```

2. Wait for `Application startup complete`. Open the local server address in your browser and keep the terminal running. [Open the app](http://127.0.0.1:8000)
3. Select **Try an interactive example**. Add, complete and delete a task to confirm the preview works. This example uses a fixed page and makes no model calls.
4. To stop the server, press **Ctrl+C** in its terminal. Restart it after changing `.env`. If the port is busy, replace `--port 8000` with `--port 8001` and use the matching address. [Open port 8001](http://127.0.0.1:8001)

## 3. Walk Through the App Code

### 3.1 Find the Main Files

- **`main.py`** loads configuration, defines the schemas and system prompts, wires up the LangGraph workflow and serves the API.
- **`index.html`** contains the builder interface, DM Sans from Google Fonts, styling and JavaScript for progress, source editing, preview and download.
  - The project’s `index.html` is the builder itself. The generated HTML is the website you see inside the preview. Editing one changes a different part of the experience than editing the other.
- **`requirements.txt`** pins Python dependencies, including FastAPI, Uvicorn, LangGraph and the Groq integration.
- **`.env.example`** is the settings template. **`.gitignore`** excludes private `.env` files, virtual environments and Python caches.

### 3.2 Read the Schemas and Prompts

- Find `Plan`, `Architecture`, `Website` and `Review` in `main.py`. Each schema describes the expected output of one role. For example, `Plan.features` must be a list of one to five strings. The planner prompt also asks for *testable* features, which you’ll judge by reading or testing the result.
- Read `BuilderState` and `initial_state()`. A new build starts with the user’s request, empty results and zero attempts.
- Find `PLANNER`, `ARCHITECT`, `CODER` and `REVIEWER`. In `create_agent()`, the `ask()` helper combines the role’s system prompt with common boundaries and passes the relevant state as JSON. The response is parsed using the role’s Pydantic schema.
- The common boundaries request a self-contained page with HTML, CSS and JavaScript in one document. Browser-side JavaScript can keep task data in memory until the preview restarts.

### 3.3 Follow One Request Through LangGraph

- Use this as your first request when you reach Section 4.

  > Build a dark-themed task tracker. Let me add tasks, mark them complete and delete them. Keep the tasks in memory and make the layout work on a phone.

1. **Planner** reads the request and writes an app name and up to five testable features, such as adding and deleting tasks.
2. **Architect** reads the request and plan. It describes the layout and interactions, such as where the Add button goes and how clicking it changes the list.
3. **Coder** uses the request, plan and architecture to produce a complete HTML file with CSS and JavaScript. On a revision, it also receives the previous HTML and review feedback. Each coding attempt increments `attempts`.
4. **Reviewer** reads the current HTML and checks it against the request, plan and architecture. It returns concrete issues, or an empty issue list if it finds none.
5. **Routing** chooses what happens next. If the first review has issues, the graph sends the page back to the coder. If the issue list is empty or the second coding attempt is finished, it returns the result and any remaining issues.

- In `create_agent()`, trace `StateGraph(BuilderState)`, `add_node()`, `add_edge()` and `add_conditional_edges()`. The normal edges connect planner → architect → coder → reviewer. The conditional edge follows `route()` to coder or `END`. `compile()` prepares the graph to run.
- **Example.** The page displays a Delete button but clicking it does nothing. The reviewer may identify a missing click handler. The coder gets that feedback and the current HTML, makes a revision and sends the revised page to review. The attempt limit allows one initial coding attempt and one revision. If the issue remains, you’ll see it below the preview.

### 3.4 Follow the Result Back to the Browser

- **Uvicorn** runs the Python server. **FastAPI** maps browser requests to functions in `main.py`.
  - `GET /` sends the builder interface.
  - `GET /api/status` tells the browser whether a key is configured. A configured key can still be rejected by Groq during a live call.
  - `POST /api/generate` accepts the prompt, checks it and starts the workflow. The local server allows one build at a time.
- In `index.html`, find the `build-form` submit handler. It reads the prompt and sends it to `/api/generate` with `fetch()`.
- In `main.py`, `generate()` starts the graph and sends one JSON message per line. The frontend’s `handleEvent()` uses those messages to show a role starting, a role finishing, a successful result or an error.
- When the result arrives, `showResult()` puts the HTML in the source editor and displays any review notes. `runPreview()` loads the current source in a sandboxed frame. It also lets you render your own edits without another model call.
- Keep your first apps small. A timer, quiz, calculator or task tracker can run with ordinary HTML, CSS and JavaScript. The workshop preview is intended for self-contained browser pages. Keep framework builds, login, databases and external services outside the first exercise.

## 4. Generate, Test and Improve

### 4.1 Run a Build

1. Paste the task tracker request from Section 3.3 into **Your idea** and select **Build my app**.
2. Watch the four roles in the progress list. A build may take a few minutes. Check whether it needed a second coding attempt.
3. Read any issues below the result, then interact with the app in **Preview**. Model calls use your Groq account allowance.
4. Select **Code**, change a heading or colour and select **Run preview**. Check that your change appears and the page starts fresh.
5. Use **Mobile view** to try the page at a narrower width.
6. Use **Download HTML** to save `my-app.html` and open the file in a browser. It contains its own CSS and JavaScript and can run independently of the Python server. Download anything you want to keep before refreshing the builder.

### 4.2 Check What Works

- **Add a task.** Type `Read chapter 2` and check that exactly one task appears.
- **Complete a task.** Check that it changes appearance or shows a new status.
- **Delete a task.** Check that only the selected task disappears.
- **Try edge cases.** Submit a blank task and check that the list stays unchanged. Enter `<study>` as text and check that the characters are displayed as typed.
- **Check keyboard and mobile use.** Confirm that you can reach the controls with Tab and use them at a phone width.
- **Run the preview again.** The in-memory tasks should reset.
- If a check fails, record what you expected and what happened. Read the review notes, inspect the HTML or look at the browser console. An empty review list means the source review found no issues.

### 4.3 Make One Change to the Workflow

1. Pick one check to emphasise, such as whether the page rejects blank tasks.
2. In `main.py`, add that requirement to the `REVIEWER` prompt. Keep the same user request.
3. Save the file, wait for Uvicorn to reload and build again. Compare the review messages and attempt count.
4. Repeat the same browser checks. Record what changed and which checks passed. Model outputs can vary even with identical inputs, so use the observed behaviour when comparing runs.

## 5. Troubleshooting

- **Python is missing.** Check the installation and reopen your terminal. On Windows, try `py -3.12`. On macOS or Linux, try `python3`.
- **A package is missing.** Install `requirements.txt` using the same `.venv` Python you use to start Uvicorn.
- **The server cannot import `main`.** Open the terminal in the folder that contains `main.py`.
- **The browser cannot connect.** Keep Uvicorn running and open its `127.0.0.1` address and port instead of opening `index.html` directly.
- **The key is missing or rejected.** Confirm the file is named `.env`, replace the placeholder and restart the server.
- **Groq rejects the model or structured response.** Check that your account can use the chosen model and that it supports function calling. Try a smaller request if needed.
- **You hit a rate limit.** Wait before retrying and keep the app request small.
- **A build is already running.** Wait for it to finish. Closing the tab may leave an in-flight model call running.
- **The preview is empty or a button fails.** Check the source and browser console. Edit the HTML or regenerate from a smaller prompt.
