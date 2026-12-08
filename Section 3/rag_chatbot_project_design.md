# RAG Chatbot with a Custom Tool

## 1. Project Overview

**Project:** Build a retrieval-augmented generation (RAG) chatbot that
can answer questions using a folder of reference documents and invoke a
custom tool when a task requires an operation such as a calculation.

**Primary objective:** Combine document-grounded question answering with
agent-driven tool selection in one application.

The implementation uses: 
- **LLM:** Google Gemini 3.5 Flash lite
- **Embeddings:** Google Generative AI embeddings 
- **Vector store:** FAISS 
- **Orchestration:** LangChain agent (`create_agent`) 
- **Customtool:** A safe arithmetic calculator 
- **Document formats:** TXT,Markdown, and PDF

------------------------------------------------------------------------

## 2. Objectives

1.  Load a collection of local reference documents from a designated
    folder.
2.  Split documents into smaller, overlapping chunks suitable for
    semantic retrieval.
3.  Generate embeddings for each chunk and index them in a FAISS vector
    store.
4.  Retrieve the most relevant chunks for a user's question.
5.  Build a RAG chain that answers using retrieved context only.
6.  Define a custom calculator tool for arithmetic operations.
7.  Expose both document search and calculation as tools available to
    one agent.
8.  Enable the agent to decide when to retrieve information, when to
    calculate, and when both are required.
9.  Trace tool calls and tool outputs so the agent's decision path can
    be inspected.
10. Produce an answer that explains the relevant document facts and any
    calculation performed.

### Success criteria

The application is successful when it can: 
- Answer questions supported by the local documents. 
- Say when the documents do not contain enough information rather than inventing an answer. 
- Use the calculator for arithmetic instead of relying on mental arithmetic by the LLM. 
- Retrieve document facts before calculating when a calculation depends on
those facts. 
- Display the intermediate tool calls and their results.

------------------------------------------------------------------------

## 3. Problem or Situation

A basic LLM chatbot can respond fluently, but it has two important
limitations in this use case:

1.  **It may not know private or domain-specific information.** For
    example, a company's internal pricing, policies, product catalogue,
    or operating procedures may not be part of the model's training
    data.
2.  **It may make arithmetic mistakes.** Asking a language model to
    calculate a total or apply a discount can produce an incorrect
    result.

A simple RAG pipeline addresses the first limitation by retrieving
relevant information from a supplied knowledge base. However, a RAG
pipeline alone does not provide a general mechanism for deciding to
execute a separate operation.

This lab combines RAG with an agent and a calculator tool.

### Example scenario

The knowledge base contains these facts:

-   Pro Analytics costs INR 1,200 per user per month.
-   A purchase of five or more Pro Analytics seats qualifies for a 10%
    discount.
-   Taxes are not included in the listed prices.

A user asks:

> What is the total monthly cost for 8 Pro Analytics users after
> applying the applicable discount?

The system needs to: 1. Retrieve the per-user price from the product
catalogue. 2. Retrieve the discount rule from the company policy. 3.
Calculate the undiscounted total. 4. Apply the discount. 5. Explain the
answer using the retrieved facts and calculation.

The expected calculation is:

``` text
Per-user price       = INR 1,200
Number of users      = 8
Subtotal             = 1,200 × 8 = INR 9,600
Applicable discount  = 10%
Discounted total     = 9,600 × 0.90 = INR 8,640
```

The result excludes taxes because the source documents state that listed
prices do not include taxes.

------------------------------------------------------------------------

## 4. Approach

The implementation follows a two-part approach: an indexing pipeline and
a question-answering pipeline.

### 4.1 Indexing pipeline

This is performed when the application starts:

1.  **Load documents:** Read `.txt` and `.md` files directly. Load PDF
    pages using `PyPDFLoader`.
2.  **Preserve metadata:** Attach the source filename to each document
    so retrieved information can be traced back to its origin.
3.  **Split documents:** Use `RecursiveCharacterTextSplitter` to divide
    long documents into manageable chunks.
4.  **Generate embeddings:** Convert each chunk into a numerical vector
    using Google's embedding model.
5.  **Build the vector store:** Store the vectors and associated
    document chunks in FAISS.
6.  **Persist the index:** Save the FAISS index locally.

The current implementation rebuilds the index at startup so changes to
the documents are reflected. For a larger production system, incremental
indexing and document versioning would be preferable.

### 4.2 Question-answering and agent pipeline

When a user submits a question:

1.  The agent receives the question.
2.  The LLM determines which available tool or tools are appropriate.
3.  If the question requires document knowledge, the agent calls
    `search_knowledge_base`.
4.  The retrieval tool searches FAISS for relevant chunks.
5.  The RAG chain receives the retrieved context and the original
    question.
6.  The RAG prompt instructs the model to answer only from the retrieved
    context.
7.  If arithmetic is required, the agent calls `calculator` with an
    expression based on the retrieved facts.
8.  The calculator evaluates the expression and returns the result.
9.  The agent uses the tool results to construct the final response.
10. The application prints the tool calls and tool outputs for
    inspection.

### 4.3 Grounding strategy

The RAG prompt explicitly instructs the model to: - Use only the
retrieved context. - State that it does not know when the context does
not contain the answer. - Avoid inventing prices, policies, dates, or
facts. - Mention source filenames when useful.

The grounding instruction applies to the RAG answer generated by the
retrieval tool. The agent's final response is also instructed to rely on
tool results and not invent missing facts. This is an application-level
design constraint, not a mathematical guarantee that an LLM can never
produce unsupported text. Production systems should add validation,
source checks, and evaluation tests.

------------------------------------------------------------------------

## 5. Architecture

### 5.1 High-level architecture

``` text
                    OFFLINE / STARTUP INDEXING
                    --------------------------

  docs/ folder
      |
      v
  Document Loaders
  (TXT / MD / PDF)
      |
      v
  Document Objects + Metadata
      |
      v
  Text Splitter
  (chunk size: 700, overlap: 100)
      |
      v
  Google Embedding Model
      |
      v
  FAISS Vector Store
      |
      v
  Local FAISS Index


                    ONLINE QUESTION FLOW
                    --------------------

  User Question
      |
      v
  Gemini Agent (create_agent)
      |
      | decides which tool(s) to call
      |
      +------------------------------+
      |                              |
      v                              v
  Knowledge Base Tool           Calculator Tool
      |                              |
      v                              v
  FAISS Retriever               Safe AST Evaluator
      |
      v
  Retrieved Document Chunks
      |
      v
  RAG Chain
  (Prompt + Gemini + Output Parser)
      |
      +---------------+--------------+
                      |
                      v
              Tool Results to Agent
                      |
                      v
                Final Response
                      |
                      v
              Intermediate Trace
```

### 5.2 Component responsibilities

  Component           Responsibility
  ------------------- --------------------------------------------
  Document folder     Stores the knowledge base files
  Document loaders    Read supported file formats
  Document metadata   Retains source information
  Text splitter       Creates retrieval-sized chunks
  Embedding model     Converts text into vectors
  FAISS               Performs similarity search
  Retriever           Selects the most relevant chunks
  RAG chain           Generates an answer from retrieved context
  Calculator tool     Executes arithmetic deterministically
  Gemini agent        Chooses and coordinates tool calls
  Trace printer       Displays tool calls and their results

------------------------------------------------------------------------

## 6. Major Components

### 6.1 Document loading

**Implementation:** `load_documents()`

The function reads supported files from the `docs/` folder: - `.txt` -
`.md` - `.pdf`

For text and Markdown files, it reads the content directly. For PDFs, it
uses `PyPDFLoader`, which returns page-level documents.

Each document carries metadata such as its source filename. This is
useful for tracing answers and displaying provenance.

### 6.2 Text splitting

**Implementation:** `RecursiveCharacterTextSplitter`

Configuration:

``` python
RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
)
```

-   `chunk_size=700` limits the approximate chunk length.
-   `chunk_overlap=100` repeats a portion of the previous chunk in the
    next chunk.

Overlap helps preserve context when a relevant sentence or concept lies
near a chunk boundary. These values are initial defaults and should be
tuned against the document collection and retrieval evaluation.

### 6.3 Embeddings and FAISS

**Implementation:** `GoogleGenerativeAIEmbeddings` and
`FAISS.from_documents()`

The embedding model converts each text chunk into a vector
representation. FAISS stores these vectors and supports similarity
search.

The retriever is configured as:

``` python
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)
```

This requests the four most similar chunks for a query. The value of `k`
is a retrieval hyperparameter, not a guarantee that all four chunks are
relevant.

### 6.4 RAG chain

**Implementation:** `build_rag_chain()`

The RAG chain is composed of: - A prompt template containing the
question and retrieved context. - The Gemini chat model. -
`StrOutputParser`, which returns the model output as a string.

Conceptually:

``` text
Question + Retrieved Context
             |
             v
       Prompt Template
             |
             v
          Gemini
             |
             v
      String Output Parser
             |
             v
        RAG Answer
```

The chain is responsible for answering a question from retrieved
context. It does not independently decide whether to use a calculator.

### 6.5 Knowledge-base search tool

**Implementation:** `search_knowledge_base()`

This function is decorated with `@tool` and makes the retrieval pipeline
available to the agent as a callable tool.

Its responsibilities are: 1. Accept a natural-language question. 2.
Invoke the retriever. 3. Collect the retrieved chunks and their source
filenames. 4. Pass the context and question to the RAG chain. 5. Return
the answer along with source information.

The agent does not need to know the internal steps of loading,
splitting, embedding, or searching documents. It sees a tool with a
clear name, description, and input schema.

### 6.6 Custom calculator tool

**Implementation:** `calculator()`

The calculator is another tool decorated with `@tool`.

It uses Python's Abstract Syntax Tree (AST) to evaluate a restricted set
of arithmetic operations: - Addition - Subtraction - Multiplication -
Division - Modulo - Exponentiation - Unary positive and negative
operations - Parentheses

It deliberately does not use `eval()`. The AST is parsed and only
explicitly allowed node types and operators are evaluated.

This makes the calculator more controlled than executing arbitrary
Python expressions. It also includes basic limits on expression length,
exponent size, and result magnitude.

### 6.7 Agent orchestration

**Implementation:** `create_agent()`

The agent receives two tools:

``` python
tools = [
    search_knowledge_base,
    calculator,
]
```

The system prompt describes: - What each tool does. - When the
knowledge-base tool should be used. - When the calculator should be
used. - Why retrieval should happen before calculation when the
calculation depends on document facts.

The LLM selects tool calls based on the user request, tool descriptions,
and available conversation context. The agent framework executes the
selected tools and returns their results to the model.

### 6.8 Intermediate-step tracing

**Implementation:** `print_trace()`

The trace function inspects the messages returned by the agent.

It prints: - Tool name selected by the agent. - Arguments passed to the
tool. - Output returned by the tool.

This makes it possible to inspect the agent's execution path rather than
looking only at the final answer.

------------------------------------------------------------------------

## 7. Major Design Decisions

### Decision 1: Use FAISS as the vector store

**Chosen:** FAISS

**Reasoning:** - Suitable for a local hands-on project. - Simple to
integrate with LangChain. - Does not require setting up a separate
managed vector database service. - Supports similarity search over
embedded document chunks.

**Trade-off:** FAISS is not, by itself, a complete production
vector-database service. Features such as managed multi-user access,
distributed operation, and sophisticated metadata filtering may require
additional infrastructure or a different vector database.

### Decision 2: Use a separate RAG tool instead of exposing the raw retriever

**Chosen:** Wrap retrieval and grounded answer generation inside
`search_knowledge_base`.

**Reasoning:** - The agent receives a meaningful, task-oriented tool. -
Retrieval and answer generation remain encapsulated. - The RAG prompt
can enforce grounding instructions. - The agent does not need to manage
raw document chunks itself.

**Trade-off:** The agent receives the RAG tool's generated answer rather
than directly inspecting every retrieved chunk. For applications
requiring detailed source verification, the tool can return structured
citations and chunk metadata as well.

### Decision 3: Keep the calculator separate from the RAG chain

**Chosen:** Expose the calculator as an independent tool.

**Reasoning:** - Retrieval and arithmetic are different
responsibilities. - Arithmetic should be deterministic rather than left
to an LLM's language-generation process. - The agent can combine
document facts with a calculation when necessary. - The calculator can
be tested independently.

**Trade-off:** The agent must correctly identify when a calculation is
needed and construct the correct expression. Tool-call validation and
tests are therefore important.

### Decision 4: Use an agent instead of a fixed sequential chain

**Chosen:** Use `create_agent()` to coordinate the tools.

**Reasoning:** - Not every question requires a calculation. - Not every
question requires document retrieval. - Some questions require both. - A
fixed chain would execute predetermined steps, even when they are
unnecessary. - An agent can choose tools based on the request.

**Trade-off:** Agent behavior is less predictable than a fixed workflow.
It can make incorrect tool selections, omit a needed tool, or construct
incorrect arguments. Production applications should use bounded
execution, observability, validation, and fallback handling.

### Decision 5: Rebuild the vector index at startup

**Chosen:** Recreate the FAISS index from the current document folder
each time the script runs.

**Reasoning:** - Simple for a learning project. - Ensures changes to
local documents are reflected. - Avoids stale-index issues in the
initial implementation.

**Trade-off:** Re-embedding every document increases startup time and
embedding cost as the collection grows. A production design should use
document hashes, versioning, incremental updates, and deletion handling.

### Decision 6: Preserve source metadata

**Chosen:** Store the filename in each document's metadata.

**Reasoning:** - Makes it easier to identify which document supplied the
information. - Helps with debugging retrieval quality. - Provides a
foundation for source citations in the user interface.

**Trade-off:** A filename alone is not a complete citation. Production
systems may also need page numbers, chunk identifiers, document
versions, and source links.

### Decision 7: Use a restricted AST calculator rather than `eval()`

**Chosen:** Parse and evaluate only permitted arithmetic AST nodes.

**Reasoning:** - Avoids executing arbitrary Python code. - Makes
supported operations explicit. - Allows basic input and output limits. -
Keeps the calculator's responsibility narrow.

**Trade-off:** The calculator intentionally supports only a limited
arithmetic grammar. It is not a general-purpose Python interpreter.

------------------------------------------------------------------------

## 8. Example Execution Trace

**User question:**

> What is the total monthly cost for 8 Pro Analytics users after
> applying the applicable discount?

An expected high-level trace is:

``` text
USER
 |
 | Ask about price for 8 users after discount
 v
AGENT
 |
 | Selects search_knowledge_base
 v
SEARCH_KNOWLEDGE_BASE
 |
 | Retrieves relevant chunks from FAISS
 | Finds price = INR 1,200 per user
 | Finds discount = 10% for 5+ seats
 v
RAG TOOL RESULT
 |
 | Returns grounded pricing and policy facts
 v
AGENT
 |
 | Selects calculator
 | Expression: (1200 * 8) * 0.90
 v
CALCULATOR
 |
 | Returns INR 8,640
 v
AGENT
 |
 | Combines facts and calculation
 v
FINAL ANSWER
```

The actual tool-call order and arguments are determined by the model at
runtime. The trace above describes the intended behavior, not a
guarantee that every run will produce exactly the same sequence.

### Expected final response

``` text
The Pro Analytics plan costs INR 1,200 per user per month.

The company policy provides a 10% discount for purchases
of 5 or more Pro Analytics seats.

For 8 users:

Subtotal = 1,200 × 8 = INR 9,600
Discount = 10% of 9,600 = INR 960

Final monthly cost = INR 9,600 - INR 960
                   = INR 8,640

Therefore, the total monthly subscription cost is INR 8,640,
excluding taxes.
```

------------------------------------------------------------------------

## 9. Limitations and Production Improvements

This is a learning implementation. The following improvements would be
appropriate before using it in production.

  -----------------------------------------------------------------------
  Area                    Current implementation  Possible improvement
  ----------------------- ----------------------- -----------------------
  Indexing                Rebuilds the full index Incremental indexing
                          at startup              and document hashes

  Retrieval               Similarity search, top  Evaluate retrieval
                          4 chunks                quality; add reranking

  Grounding               Prompt-based            Source validation and
                          instructions            groundedness evaluation

  Citations               Returns source          Return page and
                          filenames               chunk-level references

  Agent execution         LLM selects tools       Add iteration and
                                                  execution limits

  Calculator              Restricted arithmetic   Add stricter numeric
                                                  and business-rule
                                                  validation

  Error handling          Basic validation and    Structured errors,
                          exceptions              retries, and timeouts

  Observability           Prints tool calls and   Structured logs and
                          results                 tracing

  API                     Runs as a Python script Expose through FastAPI

  Security                Local document folder   Access control and
                                                  document-level
                                                  permissions
  -----------------------------------------------------------------------

A further important consideration is that retrieving the wrong chunks
can produce a poor answer even if the RAG prompt is well written.
Retrieval quality should be evaluated independently from answer
generation.

------------------------------------------------------------------------

## 10. How to Run the Project

### Folder structure

``` text
AI Training/
│
├── .env
│
└── LangChain Core Concepts/
    ├── rag_agent.py
    ├── docs/
    │   ├── product_catalog.txt
    │   └── company_policy.txt
    └── faiss_index/
```

### Environment variable

Create a `.env` file in the `AI Training` directory:

``` env
GOOGLE_API_KEY=your_actual_google_api_key
```

### Install dependencies

``` powershell
python -m pip install -U langchain langgraph langchain-google-genai langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv
```

### Execute

From the folder containing `rag_agent.py`:

``` powershell
python rag_agent.py
```

The script creates sample documents if needed, builds the FAISS index,
runs the example question, prints the intermediate trace, and displays
the final answer.

------------------------------------------------------------------------

## 11. Key Interview Takeaways

Be prepared to explain these distinctions:

1.  **RAG vs. agent:** RAG retrieves external knowledge and generates a
    grounded answer. An agent decides which tools to invoke and
    coordinates their execution.
2.  **Retriever vs. RAG chain:** A retriever returns relevant documents.
    A RAG chain passes those documents to an LLM to generate an answer.
3.  **Tool vs. chain:** A chain composes processing steps. A tool
    exposes a capability that an agent can choose to call.
4.  **Why a custom tool?** It gives the agent access to a capability
    outside ordinary text generation, such as deterministic arithmetic.
5.  **Why separate tools?** Retrieval and calculation have different
    responsibilities and can be tested, maintained, and validated
    independently.
6.  **Why trace intermediate steps?** The final answer alone does not
    show whether the agent retrieved the correct facts or used the right
    tool.
7.  **Does an agent guarantee correctness?** No. Tool selection,
    retrieval quality, tool arguments, and final answer generation all
    need evaluation and safeguards.

## 12. Final Deliverable

The deliverable is `rag_agent.py`, supported by a local `docs/` folder
and a generated FAISS index.

It demonstrates an end-to-end workflow in which an LLM-powered agent
can: - Retrieve knowledge from local documents. - Generate answers
grounded in retrieved context. - Invoke a custom calculator tool. -
Combine retrieval and tool execution in one response. - Expose
intermediate steps for debugging and evaluation.

**Core design principle:** Use RAG when the system needs external
knowledge, use tools when the system needs to perform an operation, and
use an agent when the system must decide how to combine those
capabilities.
