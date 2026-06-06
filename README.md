🔮 Competitor Intelligence Engine
The Competitor Intelligence Engine is an automated product documentation analysis tool. It ingests unstructured web content (help centers, API docs, product landing pages) and uses LLM-driven inference to transform them into a structured, searchable, and collapsible 3-layer feature hierarchy.

🚀 Key Capabilities
Automated Structural Mapping: Maps raw web documentation into a 3-layer schema: Major Modules → Features → Sub-features.

Domain Agnostic: Operates efficiently across platforms like Zendesk, Intercom, Notion, and custom documentation sites.

RAG-Powered Search: Includes an integrated Conversational Search Terminal (RAG) that allows natural language queries grounded directly in the ingested documentation.

Schema Enforcement: Built with Pydantic and robust recursion logic to ensure data integrity and consistent UI rendering.

Engine Management: Includes utilities to flush workspace states, track processing metrics, and export structured JSON architecture maps.

🛠️ Technical Architecture
LLM Engine: Gemini 2.5 Flash for high-speed structural inference.

Vector Engine: LangChain + FAISS for semantically grounded RAG search.

Validation Layer: Pydantic schemas enforce strict JSON structural contracts.

Interface: Streamlit-based dashboard with custom CSS for a premium, clean UI.

⚙️ How It Works
Ingestion: The engine uses Jina AI to normalize web content into clean Markdown.

Inference: The LLM analyzes the text to identify the product hierarchy based on content density.

Guardrails: Regex-based typographic filters and schema validation gates prevent LLM "hallucinations" or malformed UI elements.

Rendering: Recursive visual logic renders the tree as a collapsible, interactive dashboard.

🚀 Deployment
This application is designed for Streamlit Community Cloud.

Fork this repository.

Deploy via Streamlit Cloud.

Configure: Enter your GEMINI_API_KEY in the sidebar or via the Streamlit secrets management interface.