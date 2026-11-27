<p align="center"><img src="assets/ACM.png" alt="ACM Chapter logo" width="100"></p>

# ACM Agentic AI Workshop

**Association for Computing Machinery · Practical workshop**

How does a short request turn into a working web page? In this workshop, you’ll use Python, Groq and LangGraph to follow an idea from the first plan all the way to a page you can open in your browser. We’ll use a task tracker as the example so you can see exactly what each part of the system contributes.

## Table of Contents

- [Learning roadmap](#learning-roadmap)
- [1. Learn the basics of Agentic AI](#1-learn-the-basics-of-agentic-ai)
  - [Model Context Protocol (MCP)](#15-model-context-protocol-mcp)
  - [LangChain and LangGraph](#18-workflow-patterns-langchain-and-langgraph)
- [2. Get and run the workshop app](#2-get-and-run-the-workshop-app)
- [3. Walk through the app code](#3-walk-through-the-app-code)
  - [The four roles and their prompts](#33-the-four-roles-and-their-prompts)
  - [Build and run the LangGraph workflow](#34-build-and-run-the-langgraph-workflow)
- [4. Generate and preview a website](#4-generate-and-preview-a-website)
- [5. Troubleshooting](#5-troubleshooting)

## Learning Roadmap

These are three connected areas you can explore over time. First, get comfortable with Python, basic data handling and reading a function. For today’s project, you’ll call a model that has already been trained.

```mermaid
flowchart LR
    ml["Machine learning: learn from data"] --> dl["Deep learning: learn with neural networks"]
    dl --> agents["Agentic AI: build workflows around models"]
```

| Stage | What you learn | A first project |
|---|---|---|
| **Machine learning (ML)** | How a model learns patterns from examples, makes predictions and is tested on examples it has never seen. | Classify messages as spam or regular mail. |
| **Deep learning (DL)** | A branch of ML that uses neural networks with multiple layers. Large language models use this kind of learning. | Try an image classifier and see which pictures it gets wrong. |
| **Agentic AI** | How to connect a model to instructions, tools and a way to track progress while it works through a task. | Build the workshop app and follow how it revises a page after review. |

## 1. Learn the Basics of Agentic AI

### 1.1 From Chatbots to Agents

If you ask a model to summarise a paragraph, one call is usually enough. If you want it to write a draft, check the draft and revise it when needed, you can define those steps in code. That is a **workflow**. An **agent** has more room to choose its next action. A library assistant, for example, might look up normal opening hours, see a holiday notice and decide to check the holiday schedule before answering.

Our app follows a workflow with a review loop. Python sets the order of work. The model supplies the plan, design, code and feedback. That division makes it easier to see what happened when a build succeeds or fails.

### 1.2 Careers in Agentic AI

![Four career paths: AI application, automation, platform and evaluation engineering](assets/09-career-prospects.svg)

Imagine a team building a school help desk. An **AI application engineer** creates the interface and connects it to a model. An **automation engineer** makes sure common requests reach the right place. A **platform engineer** keeps the service running and monitors failures. An **evaluation engineer** writes examples that show whether students get useful answers. On smaller teams, one person may do several of these jobs.

<img src="assets/student-programmers-hacktx.jpg" alt="Student programmers working together at HackTX 2012" width="580">

*Students working at HackTX 2012. Photo by Randymcking. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:HackTX_2012_Student_programmers_working.jpg) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)*

### 1.3 Language Models, API Calls and Prompts

Traditional machine learning often predicts a label or number, such as whether an email is spam. A generative model can produce new text, images or code. A **foundation model** is trained on large datasets and can be adapted to many tasks. Using an already trained model to make a prediction or generate a response is called **inference**. In this workshop, our Python server sends requests to a model hosted by Groq through an API.

A **large language model (LLM)** reads text as chunks called **tokens** and predicts new tokens in sequence. The **context window** limits how much information the model can work with in a call. **Temperature** affects variation in the results. A lower value can make responses more predictable, though two runs can still differ.

The **system message** gives the model its role and rules. The **user message** supplies the task or input. An **assistant message** holds a model response that an application can include in later calls. In our app, the planner and coder use the same model, but each receives instructions suited to its job. Give each prompt a clear task, the information needed, an expected answer format and any important limits.

### 1.4 Structured Output and Tool Calling

Suppose the planner replies, “Call it Study Tasks and let students add things.” A person can make sense of that. Python has an easier time if the answer follows a known shape. In our app, this **structured output** has fields like `name` and `features`.

```json
{
  "name": "Study Tasks",
  "features": ["Add a task", "Mark a task complete", "Delete a task"]
}
```

**Pydantic** checks required fields and their types. It can check that `features` is a list of strings, while checking whether the list covers the user’s request takes a separate review.

**Tool calling** lets a model request an operation with specific inputs. When asked about library hours, it could suggest `get_opening_hours` with a library name. The application decides whether to run the tool and can return the result to the model. Tools can search a document, do a calculation or query an authorised service. A clear tool name, well-defined inputs and useful errors make it easier for the model to use a tool correctly.

### 1.5 Model Context Protocol (MCP)

Imagine your school has a library catalogue and several AI apps could help students search it. Each app could build its own connection. With **Model Context Protocol (MCP)**, the catalogue team can build one server that compatible apps can connect to. MCP describes how those apps discover and request what the server offers. The server can still use the school’s existing API behind the scenes. [MCP architecture overview](https://modelcontextprotocol.io/docs/learn/architecture)

```mermaid
flowchart LR
    student["Student"] --> host["Host: school assistant"]
    host <--> client["MCP client: manages the connection"]
    client <-->|"Discover and call tools"| server["MCP server: library connector"]
    server <--> catalog["School library catalogue"]
```

The **host** is the AI application you interact with. It manages the conversation and decides which capabilities to make available. Its **MCP client** handles messages to and from a particular **MCP server**. The server publishes capabilities and uses its own code to talk to a data source or service. The model can suggest a tool call, but the application and server are responsible for permissions and execution. [MCP architecture overview](https://modelcontextprotocol.io/docs/learn/architecture)

The connection can be local or remote. A local server can exchange messages through standard input and output, often written as **stdio**. A remote server can exchange messages over HTTP. In both cases, the client uses the same MCP ideas for discovering what the server offers and making a request. The way messages travel is called the **transport**. [MCP architecture overview](https://modelcontextprotocol.io/docs/learn/architecture)

| What a server can expose | Library example |
|---|---|
| **Tool** · An operation with inputs | `search_catalog` takes a title and looks up matching books. |
| **Resource** · Information the client can read | A library guide or regular opening hours. |
| **Prompt** · A reusable message template | A template for asking for book recommendations with a reading level and topic. |

1. The host connects to a library server and discovers the tools it offers. The tool descriptions tell it what inputs the server expects.
2. A student asks, “Does the library have a copy of *The Hobbit*?” The model proposes calling `search_catalog` with the title.
3. The host checks whether the action is allowed. The client sends the request to the server, which queries the catalogue and returns the result.
4. The application can give the result to the model so it can answer with the book’s availability. Searching the catalogue and reserving a book are different actions. The school could give students permission to search and require confirmation for a reservation.

MCP is useful when several applications need a consistent connection to the same service. A single app can also call a provider API or a Python function directly. The workshop code uses Groq’s function-calling interface to get structured output and keeps the workflow inside Python. It has no MCP server or client to install.

### 1.6 Planning, Loops and Errors

**Plan-and-execute** works when you can outline the main steps upfront. Our planner names features before the architect and coder start. **ReAct**, short for *reason and act*, describes a pattern in which a system chooses an action, observes the result and uses it to pick the next action. The holiday notice in the library example gives the assistant a reason to look up a second schedule.

A loop needs a **stop condition**. It might finish when the task is done, when the attempt or cost limit is reached, when an error blocks progress or when a person needs to approve the next step. A temporary error might be worth retrying once. An invalid input needs correcting. Before repeating an action like sending a message, check whether the first attempt already succeeded.

### 1.7 Context, State, Memory and RAG

**Context** is what the model sees in one call. **State** is what the program keeps between steps. Our app stores the request, plan, design, HTML, review findings and attempt count, then sends each role the parts it needs. **Short-term memory** helps retain information during a task. **Long-term memory** can preserve information across sessions, such as a student’s reading preferences. Each build in the workshop starts fresh.

**Retrieval-augmented generation (RAG)** finds relevant information and includes it in the model’s input before it answers. A school handbook assistant might break the handbook into small passages, use **embeddings** to represent their meaning as numbers and look for passages that match the question. In **agentic RAG**, the model can decide when to search and whether to search again. **Fine-tuning** adjusts how a model behaves using training examples. For facts that change, such as school schedules, a source the app can look up is often easier to update.

### 1.8 Workflow Patterns, LangChain and LangGraph

The planner sends its output to the architect. This is **prompt chaining**. The coder and reviewer form an **evaluator and optimiser** loop, where one produces the result and the other gives feedback. **Routing** selects the next step. Other projects might use a coordinator that divides work among specialists, or pause for human approval before carrying out an action.

**LangChain** provides components for working with models, tools and responses. In this app, its Groq integration gives us `ChatGroq`, which sends the prompts and helps parse the response. **LangGraph** manages the order of work and keeps track of state. In a graph, a *node* is a step, an *edge* connects two steps and a *conditional edge* picks the next step using a rule. [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview) · [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

```mermaid
flowchart LR
    graphRuntime["LangGraph picks the next node"] --> node["Python node prepares the role prompt and input"]
    node --> model["LangChain ChatGroq calls the model"]
    model --> output["Python reads the structured result"]
    output -->|"Update shared state"| graphRuntime
```

Think of the two libraries as working at different levels. One call to `ChatGroq` can ask for a plan. LangGraph decides when to run that call and what happens after the plan comes back. In larger projects, a **checkpointer** can save state so work can resume, and an **interrupt** can pause a run for human input. Here, a coding attempt limit and a graph execution limit bound the review loop. [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

### 1.9 Safety, Tracing and Evaluation

**Guardrails** are limits the application enforces, such as validating input and restricting tool access. **Prompt injection** can happen when text from a document or tool result tries to give the model new instructions. A prompt can tell the model how to treat that text, but Python and the tools still need to enforce permissions. Our app runs generated code in a **sandbox** in the browser, with restrictions on network access and access to the surrounding page.

**Tracing** records what happened at each step so you can investigate where something went wrong. The progress list in our app shows the role that is running. **Evaluation** means measuring a result against repeatable expectations. A reviewer might see a Delete button in the HTML and miss that it has no working click handler. Trying the button in the browser gives you evidence that source review alone can miss.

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

Use the commands for your operating system. The first command creates a project-specific environment named `.venv`. The second installs the dependencies with that environment’s Python.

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

Wait for installation to finish before you start the server. These commands use the virtual environment’s Python directly, so there is no separate activation step.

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

Open `main.py` and `index.html` side by side. The browser collects the request and shows the result. Python holds the API key, calls the model and runs the graph. [View `main.py` on GitHub](https://github.com/RiyanBhargava/acm-teach-codebase/blob/main/main.py)

### 3.1 Find the Main Files

| File | What it does |
|---|---|
| `main.py` | Loads settings, defines the four roles and their prompts, builds the LangGraph workflow and serves the API. |
| `index.html` | Contains the builder’s interface, styles and JavaScript. It displays progress and opens the generated HTML in a preview. |
| `requirements.txt` | Lists the Python dependencies, including FastAPI, Uvicorn, LangGraph and the Groq integration. |
| `.env.example` | Provides the settings template you copy to `.env`. |
| `.gitignore` | Keeps your private `.env`, virtual environment and Python caches out of Git. |

The project’s `index.html` is the builder itself. The code you see in the **Code** tab is the page produced for your request. If you change a heading in the Code tab, you’re editing that generated page.

### 3.2 Read the State, Schemas and Model Call

Start at `initial_state()`. Python stores the request, starts `plan` and `architecture` as empty dictionaries and sets `html` to an empty string. It also creates an empty `issues` list and sets `attempts` to zero. `BuilderState` names these fields and their types so that each node can read the same shared state.

Find `Plan`, `Architecture`, `Website` and `Review`. These Pydantic models describe the results expected from the four roles. For example, `Plan` requires a name and one to five features. A model could still produce five irrelevant features. The schema checks shape and limits, while the review considers whether the output serves the request.

In `create_agent()`, the code creates a `ChatGroq` model client using the `GROQ_MODEL` setting. The `ask()` helper wraps that client with `with_structured_output(...)`. It sends the role’s instructions and `BOUNDARIES` as the system message and the selected state as JSON in the user message. The response is parsed into the requested schema. This helper handles model calls in one place, so each node can focus on what to send and what to save.

### 3.3 The Four Roles and Their Prompts

Use this request as you read the four prompts, then paste it into the app in Section 4.

> Build a dark-themed task tracker. Let me add tasks, mark them complete and delete them. Keep the tasks in memory and make the layout work on a phone.

| Role and prompt | What the prompt asks for | What gets passed on |
|---|---|---|
| **Planner** · `PLANNER` | Turn the request into a name and up to five small, testable features that fit in one HTML file. | A `Plan`. For the tracker, a feature could be “Mark a task complete.” |
| **Architect** · `ARCHITECT` | Describe the layout, controls and state changes needed to implement the plan. Use consistent element IDs. | An `Architecture` with a layout and interaction list. A useful detail is what the Add button should do when clicked. |
| **Coder** · `CODER` | Return a complete HTML document with CSS and JavaScript inside it. Use accessible labels, connect the controls and display user input as text. Fix any supplied feedback while keeping the requested features. | A `Website` containing the HTML. The node also increments `attempts` in the shared state. |
| **Reviewer** · `REVIEWER` | Read the source against the request, plan and design. Look for missing actions, broken event handlers, mismatched IDs and dependencies outside the app’s scope. | A `Review` with specific issues, or an empty list if the reviewer finds none. |

All four roles use the same model. The prompts change its job and the code decides what information it gets. The planner sees the user’s request. The architect also sees the plan. The coder and reviewer both see the design and the relevant HTML. On a revision, the coder gets the previous HTML and the review findings so it can fix a specific problem.

`BOUNDARIES` tells every role to keep the output self-contained. Use plain HTML, inline CSS and JavaScript, and keep data in memory. This fits the preview. The sandbox itself is enforced by the front end, separately from the model’s instructions.

### 3.4 Build and Run the LangGraph Workflow

```mermaid
flowchart TD
    start["Start: create fresh state"] --> planner["Planner: list the features"]
    planner --> architect["Architect: design the page and interactions"]
    architect --> coder["Coder: generate HTML and count the attempt"]
    coder --> reviewer["Reviewer: inspect the source"]
    reviewer --> route{"Issues found and an attempt left?"}
    route -->|"Yes: pass HTML and feedback"| coder
    route -->|"No"| result["End: return HTML and any remaining issues"]
```

`StateGraph(BuilderState)` starts a graph whose nodes share the same fields. `add_node()` registers each role as a Python function. Each node returns only the fields it changed. The planner, for example, returns `plan`, and LangGraph keeps the original request in state for the architect. `add_edge()` sets the order from `START` through the reviewer. `add_conditional_edges()` asks `route()` where to go after the review. Finally, `compile()` prepares the graph to run.

Here is the routing decision from `main.py`.

```python
def route(state):
    return "coder" if state["issues"] and state["attempts"] < MAX_ATTEMPTS else END
```

Imagine the coder draws a Delete button but forgets to connect its click handler. The reviewer may report that the button has no action. Because the first pass has left an issue and `MAX_ATTEMPTS` is `2`, the graph returns to the coder. It tries one revision using the page and the reviewer’s feedback. If the second review still lists a problem, the graph ends and the issue appears in the browser. A separate recursion limit also caps the number of graph steps.

### 3.5 Follow the Result Back to the Browser

Uvicorn runs the server. FastAPI connects incoming browser requests to functions in `main.py`.

| Route | What happens |
|---|---|
| `GET /` | Returns the builder’s `index.html`. |
| `GET /api/status` | Reports whether a Groq key is configured. A live model call still has to succeed. |
| `POST /api/generate` | Validates the prompt, checks configuration and starts the graph. The server processes one build at a time. |

When you click **Build my app**, JavaScript sends your prompt to `/api/generate` with `fetch()`. The server starts with fresh state and sends progress back as a stream of JSON messages, one per line. `handleEvent()` in `index.html` reads those messages and marks each role as it runs. When the result arrives, `showResult()` puts the HTML into the source editor and displays any review issues.

`runPreview()` loads that HTML into a sandboxed frame. The browser can run a timer or a task list inside the frame, and clicking **Run preview** again reloads the page. It can also render your edits without another model call. For this workshop, keep your requests focused on small pages such as counters, timers, calculators or quizzes that run in the browser.

## 4. Generate and Preview a Website

1. Paste the task tracker request from Section 3.3 into **Your idea** and select **Build my app**.
2. Watch the four roles in the progress list. A build may take a few minutes, especially if it needs a revision.
3. Open **Preview** and try adding, completing and deleting a task. Read any review notes below the result.
4. Select **Code**, edit a heading or colour and select **Run preview**. The page will render again and any tasks held in memory will reset.
5. Select **Mobile view** to see the page at a narrower width.
6. Select **Download HTML** to save `my-app.html`. Open that file in a browser to use the generated page independently of the Python server.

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
