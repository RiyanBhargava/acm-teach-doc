<p align="center"><img src="assets/ACM.png" alt="ACM Chapter logo" width="100"></p>

# ACM Agentic AI Workshop

**Association for Computing Machinery · Practical workshop**

Imagine asking for a study tracker that adds tasks, marks them done and deletes them. A model can draft the page in seconds. How would you tell if the Delete button actually works? That gap between getting an answer and getting something you can use is what we’ll explore. You’ll start with a worked example, run the app and then read the code that connects its steps.

## Table of Contents

- [Learning roadmap](#learning-roadmap)
- [1. Learn the basics of Agentic AI](#1-learn-the-basics-of-agentic-ai)
  - [Follow one request](#12-follow-one-request)
  - [Model Context Protocol (MCP)](#15-model-context-protocol-mcp)
  - [LangChain and LangGraph](#18-workflow-patterns-langchain-and-langgraph)
- [2. Get and run the workshop app](#2-get-and-run-the-workshop-app)
- [3. Walk through the app code](#3-walk-through-the-app-code)
  - [The four roles and their prompts](#33-the-four-roles-and-their-prompts)
  - [Build and run the LangGraph workflow](#34-build-and-run-the-langgraph-workflow)
- [4. Generate and preview a website](#4-generate-and-preview-a-website)
- [5. Troubleshooting](#5-troubleshooting)
- [6. Careers in Agentic AI](#6-careers-in-agentic-ai)

## Learning Roadmap

Start with Python basics such as variables, lists and functions. The roadmap shows how model training connects to building with a model. You can do today’s workshop without training one yourself.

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

First, picture a regular program. If you press Add on a task tracker, the developer’s code decides exactly what to do with the text. An AI model works differently. It learns patterns from examples and uses those patterns to produce a prediction or a response. If you ask a model to summarise a paragraph, one call is usually enough. The chat interface sends your message and displays an answer.

A **workflow** coordinates several steps. For example, write a draft, check it, and revise it if the check finds a problem. An **agent** can also choose some of its next actions based on what it finds. A library assistant might look up the normal opening hours, see a holiday notice and decide to check a second schedule before answering. In today’s app, Python controls the overall order. The model fills in the plan, design, code and review, and the review determines whether Python sends the page back for another attempt.

### 1.2 Follow One Request

“Make me something for studying” leaves a lot to guess. Try tightening it to “Make a study tracker where I can add a task, mark it complete and delete it.” Before looking at the code, ask what you’d expect to see after clicking **Add**. If typing `Read chapter 2` adds two entries, the page can look good and still be wrong. You’ll carry these same expectations through the plan, the review and the browser preview.

Now follow the request through the three places it travels. The **browser** shows the form and eventually runs the generated page. The **Python server** receives the request and manages the steps. The **hosted model** receives instructions and returns a result, such as a list of features or the HTML for the page. An **API** is an agreed way for one program to ask another program for something. In this project, the browser calls the Python API, and Python calls the Groq API.

```mermaid
flowchart LR
    browser["Browser: type an idea and preview the result"] <-->|"Request and progress"| python["Python: run the workflow"]
    python <-->|"Instructions and structured answers"| model["Groq: run the hosted model"]
```

The generated page has three parts. **HTML** creates the input, button and list. **CSS** controls how they look. **JavaScript** makes the Add button put a new item in the list. That’s why a page can look finished while a button still does nothing.

<figure class="meme-break" id="meme-debugging">
<a class="meme-art" href="https://knowyourmeme.com/photos/3029677-vibe-coding"><img src="https://i.kym-cdn.com/photos/images/newsfeed/003/029/677/58b.png" alt="Desert Dilemma meme choosing between telling Cursor to fix it again and understanding the code" width="716" height="658" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>One more “pls fix”?</strong><p>If the Add button creates two tasks, “clicking Add once creates two entries” gives you a better place to start.</p><a class="meme-credit" href="https://knowyourmeme.com/photos/3029677-vibe-coding">@catalinmpit · Know Your Meme</a></figcaption>
</figure>

### 1.3 Language Models, API Calls and Prompts

Traditional machine learning often predicts a label or number, such as whether an email is spam. A generative model can produce new text, images or code. A **foundation model** is trained on large datasets and can be adapted to many tasks. Using an already trained model to make a prediction or generate a response is called **inference**. In this workshop, our Python server sends requests to a model hosted by Groq through an API.

A **large language model (LLM)** reads text as chunks called **tokens** and predicts new tokens in sequence. The **context window** limits how much information the model can work with in a call. **Temperature** affects variation in the results. A lower value can make responses more predictable, though two runs can still differ.

Think of the two messages as the assignment and the brief. The **system message** might say, “You’re planning a small website. Give it a name and list up to five testable features.” The **user message** supplies the study tracker request. An **assistant message** holds the model’s answer. The same model can act as the planner or the coder because Python sends a different assignment for each step.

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

<figure class="meme-break" id="meme-api-call">
<a class="meme-art" href="https://www.reddit.com/r/ProgrammerHumor/comments/1uhcy6g/apipickupthecall/"><img src="https://i.redd.it/jdu8qnkowv9h1.png" alt="A Claude chat screenshot asks how to call an API without a phone number" width="1462" height="958" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>Does the API pick up?</strong><p>An API call is a request your code sends. Our Python server sends Groq the model name and messages, then reads the response.</p><a class="meme-credit" href="https://www.reddit.com/r/ProgrammerHumor/comments/1uhcy6g/apipickupthecall/">@vineerpasam via r/ProgrammerHumor</a></figcaption>
</figure>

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

The way messages travel is called the **transport**. A local connection can use standard input and output, called **stdio**, while a remote connection can use HTTP. Both let the client discover what the server offers and make requests. [MCP architecture overview](https://modelcontextprotocol.io/docs/learn/architecture)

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

**Context** is what the model sees in one call. **State** is what the program keeps between steps. **Short-term memory** helps retain information during a task. **Long-term memory** can preserve information across sessions, such as a student’s reading preferences. Each build in the workshop starts fresh.

Think of state as the group’s shared project sheet. The planner adds features, the architect adds a design, and the reviewer adds problems it spots. Each role gets the parts of the sheet it needs. When the coder goes back for a fix, it gets the previous HTML and the reviewer’s notes because Python sends them again.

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

<figure class="meme-break" id="meme-review">
<a class="meme-art" href="https://www.reddit.com/r/ProgrammerHumor/comments/1xgs666/nothingtodo/"><img src="https://preview.redd.it/nothingtodo-v0-mt1kxmcze0yh1.jpeg?auto=webp&amp;s=022cc44f1f67e247dcae2058e0eb589bd44d08fb" alt="A cat sits on a laptop watching the screen under a joke about programming with AI" width="500" height="667" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>Watching it run is the easy part.</strong><p>When the reviewer says it’s done, try Delete yourself. A working button is better evidence than a confident review.</p><a class="meme-credit" href="https://www.reddit.com/r/ProgrammerHumor/comments/1xgs666/nothingtodo/">u/PresentJournalist805 · Reddit, October 2026</a></figcaption>
</figure>

**Before you open the code:** if Delete fails, the browser shows the symptom, the reviewer can describe the problem, and Python decides whether another coding attempt is allowed. Keep those three jobs in mind as you set up the app.

## 2. Get and Run the Workshop App

### 2.1 Prepare Your Computer

1. Install **Python 3.12**. On Windows, select **Add Python to PATH** if the installer offers it. Open a fresh terminal and check `python --version` on Windows or `python3 --version` on macOS or Linux.
2. Install a code editor such as **VS Code**. Have a web browser and an internet connection ready for installing packages and generating pages.
3. Create a **Groq API key** for the generation exercise. You can still run the built-in preview example while setting it up. [Groq Console](https://console.groq.com)
4. If you plan to clone the repository, install **Git** and check that `git --version` works in a fresh terminal. The ZIP option needs no Git installation. [Install Git](https://git-scm.com/downloads)

### 2.2 Get the Codebase

- **Option A. Clone the project.** Open a terminal in the folder where you keep your projects. Run the commands below, then open the new `acm-teach-codebase` folder in your editor. [GitHub repository](https://github.com/RiyanBhargava/acm-teach-codebase)

  ```bash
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

<figure class="meme-break" id="meme-python-env">
<a class="meme-art" href="https://www.reddit.com/r/programminghumor/comments/1rzpmf5/i_hate_python/"><img src="https://preview.redd.it/i-hate-python-v0-x9l8rn0y0eqg1.png?auto=webp&amp;s=f56facd5041a9e954c847ea0106ca17dcf80f3ef" alt="A post vents about having to remember python, python3, pip, pip3 and venv" width="442" height="394" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>Five names before the app even starts.</strong><p>Pick the commands for your operating system. Using the Python inside <code>.venv</code> for both installation and startup means your app can find the packages you just installed.</p><a class="meme-credit" href="https://www.reddit.com/r/programminghumor/comments/1rzpmf5/i_hate_python/">@0xAsync via r/programminghumor</a></figcaption>
</figure>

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

`127.0.0.1` means “this computer.” Everyone opens the same address in their own browser, and each copy connects to the server running in that person’s terminal. The fixed example checks that the local server and preview work. A successful build in Section 4 also checks that your Python app can reach Groq.

## 3. Walk Through the App Code

Leave the interactive example open so you have a real page to refer to. Start with `main.py` and read in this order: the shared state, the role prompts, then the arrows between roles. Open `index.html` when you’re ready to see how the result gets back to the browser. [View `main.py` on GitHub](https://github.com/RiyanBhargava/acm-teach-codebase/blob/main/main.py)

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

<figure class="meme-break" id="meme-agent-workflow">
<a class="meme-art" href="https://www.reddit.com/r/ProgrammerHumor/comments/1vawaj5/promptnowpraylater/"><img src="https://i.redd.it/eiutm3ghudgh1.jpeg" alt="A sunny day one of vibe coding turns into day thirty chaos with bugs, spaghetti code and exposed API keys" width="1320" height="1644" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>Day one was going so well.</strong><p>The planner gives the coder concrete features, and the reviewer can send a broken button back for a fix. When something goes wrong, you can see which step to look at.</p><a class="meme-credit" href="https://www.reddit.com/r/ProgrammerHumor/comments/1vawaj5/promptnowpraylater/">u/Gloomy-Basket-1038 · Reddit</a></figcaption>
</figure>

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

<figure class="meme-break" id="meme-rate-limit">
<a class="meme-art" href="https://www.reddit.com/r/memes/comments/1t4hf6a/programmers_new_paradigm/"><img src="https://preview.redd.it/programmers-new-paradigm-v0-flnpr97qybzg1.png?auto=webp&amp;s=0aab5183096995bdac6c148a94cacb9ba6cd96e6" alt="Programmer's new paradigm meme about hitting an AI service limit" width="413" height="360" loading="lazy"></a>
<figcaption><span class="meme-label">MEME BREAK</span><strong>When the API says you’re done for now.</strong><p>A rate limit caps usage over time. Wait before trying again. If a single request is too large, trim it instead.</p><a class="meme-credit" href="https://www.reddit.com/r/memes/comments/1t4hf6a/programmers_new_paradigm/">u/btkpr · Reddit, 2026</a> · <a class="meme-credit" href="https://xkcd.com/303/">Original comic by Randall Munroe</a></figcaption>
</figure>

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

## 6. Careers in Agentic AI

“Agentic AI” describes the systems people work on. Job titles vary, and there’s overlap between building an app, evaluating it and keeping it running. The industry examples below show what employers actually ask people to do. They’re examples of the work, and some are experienced roles.

| Career area | What the work looks like | A first project you can show | Industry example |
|---|---|---|---|
| **Applied AI and software engineering** | Turn a user problem into a working feature, connect it to a model or a data source, then debug it and make it usable. | Share a small browser app with a clear README, a few example inputs and notes about one limitation you found. | [OpenAI · Applied AI Engineer](https://openai.com/careers/applied-ai-engineer-enterprise-san-francisco/) |
| **AI evaluation** | Design test cases, define what counts as success and compare model behaviour after a change. | Try the tracker with five different requests. Record which requested controls work and save one example that failed. | [Apple · AI Evaluations Engineer](https://jobs.apple.com/en-us/details/200684460-0157/ai-evaluations-engineer-us-decision-intelligence?team=SLDEV) |
| **AI infrastructure and reliability** | Keep model-backed services responsive, measure how they behave under load and diagnose failures when something goes down. | Add a timing log to a small Python service and show how you would tell a slow response from a rejected API call. | [Anthropic · Performance Engineer, Inference Systems](https://job-boards.greenhouse.io/anthropic/jobs/5224564008) |

Python, Git, APIs and debugging are useful across all three areas. Start with the part of the workshop you most enjoyed: building the interface, finding where the output breaks, or tracing what happens when the server fails. One small project you can explain and reproduce gives you something concrete to build on.
