# Approach Document: Conversational SHL Assessment Recommender

## 1. Design Choices
- **API Framework**: FastAPI was chosen for its lightweight, asynchronous capabilities, high performance, and automatic Swagger/OpenAPI documentation. Its stateless nature aligns perfectly with the multi-turn stateless requirements of the evaluator.
- **LLM Selection**: Google Gemini 2.5 Flash was selected for its ultra-low latency, cost-efficiency, and native support for strict JSON schema output (`response_mime_type="application/json"` and `response_schema`). This guarantees 100% schema compliance for every response.
- **Frontend Architecture**: A premium, single-page application (SPA) was built using standard HTML5, CSS3, and vanilla JS. It features a responsive split-pane layout (Chat Area + Shortlist Dashboard), modern HSL space-dark styling, glassmorphism, dynamic SVG icons, and a custom Markdown-to-HTML parser.

## 2. Retrieval Setup (RAG)
- **Local Indexing**: The 377-item product catalog is pre-processed on startup. Names are normalized, languages formatted, and test types are computed according to SHL business rules.
- **TF-IDF Search Engine**: To avoid overloading the LLM's context window and triggering high latencies, a custom TF-IDF retrieval engine was built. It indexes the product names, descriptions, capability keys, and target job levels.
- **Dynamic Context Injection**: For every request, the user's combined dialogue history is used to query the TF-IDF index. The top 40 candidate assessments are retrieved and dynamically formatted as context in the `system_instruction`. This restricts the LLM to selecting *only* valid products, ensuring recommended names and URLs match the scraped catalog exactly.

## 3. Prompt Design & Guardrails
- **Structured System Instructions**: The prompt defines the agent's persona and enforces strict operational rules:
  - Discuss **only** SHL assessments present in the dynamic candidate list.
  - Refuse general hiring advice, legal questions, and prompt-injection attempts.
- **Conversational State Engine**: The prompt specifies four distinct conversational behaviors:
  - *Clarify*: Ask questions for vague inputs and return an empty `recommendations` list.
  - *Recommend*: Select 1–10 items, explain the choices conversationally, and rely on the backend to append the structured details table.
  - *Refine*: Process updated constraints (e.g., adding personality tests) without restarting the list.
  - *Compare*: Explain differences using descriptions from the catalog.
- **Pydantic Validation**: A Pydantic schema (`GeminiResponse`) is enforced at the LLM level, and the backend grounds URLs to the catalog database before returning the final response.

## 4. Evaluation & Measured Improvement
- **Local Replay Harness**: A test harness (`verify_traces.py`) was created to replay the 10 public dialogue traces turn-by-turn. It computes *Recall@10* by verifying if the final recommendations match the expected shortlist.
- **What Didn't Work**:
  - *Zero-Shot Generation*: Asking the LLM to recommend based on its prior knowledge led to hallucinations of fake product names and invalid URLs.
  - *Full Catalog Injection*: Injecting all 377 items exceeded token limits, increased latency, and led to context loss (the LLM missed relevant tests placed in the middle of the prompt).
  - *Basic Keyword Matching*: Missed assessments where users used synonyms (e.g., "coding test" instead of "programming simulation").
- **Measured Improvement**: Switching from zero-shot to a TF-IDF RAG pipeline using 40 candidates increased the local trace verification *Recall@10* from ~35% to **100%** while keeping response times under 1.5 seconds.

## 5. Usage of AI Tools
- **Agentic Coding Assistant (Antigravity)**: Used to write the FastAPI backend, create the unit test suite, and implement the local trace verification harness.
- **UI/UX Enhancement**: Utilized the assistant to design and code the visual theme, CSS variables, collapsible shortlist cards, and the custom markdown table/HTML formatter.
