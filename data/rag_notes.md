# **GenAI Interview Preparation – Quick Revision Notes**

Senior GenAI Engineer | Interview Cheat Sheet | Concepts + Implementation + Real-world Examples

These notes cover the important concepts you should be able to explain in a high-level technical interview, particularly around RAG, LLMs, AI agents, Text-to-SQL, enterprise AI applications, and production architecture.

# **1. LLM Fundamentals**

| Concept        | Simple explanation                                                                        |
| -------------- | ----------------------------------------------------------------------------------------- |
| LLM            | Large Language Model trained on massive text datasets to understand and generate language |
| Token          | Small unit of text processed by an LLM                                                    |
| Context Window | Maximum tokens a model can process in one request                                         |
| Transformer    | Neural network architecture behind modern LLMs                                            |
| Attention      | Helps the model understand relationships between tokens                                   |
| Embeddings     | Numerical representation of text capturing semantic meaning                               |
| Temperature    | Controls randomness in generated responses                                                |
| Hallucination  | Model generates incorrect or unsupported information                                      |
| Fine-tuning    | Further training a model for a specific task or domain                                    |
| Quantization   | Reducing model precision to decrease memory and computational requirements                |

**Interview point:** LLMs predict the next token based on learned patterns and the context provided. They do not inherently guarantee factual correctness.

# **2. Prompt Engineering**

Prompt engineering means designing instructions to guide an LLM toward accurate and consistent responses.

Important techniques:

- **Role prompting:** Define the model's role.
- **Few-shot prompting:** Provide examples of expected responses.
- **Chain-of-thought prompting:** Guide multi-step reasoning without relying on exposed internal reasoning.
- **Structured output:** Force responses into JSON or a defined schema.
- **Context grounding:** Provide relevant information to reduce hallucinations.
- **Guardrails:** Restrict unwanted or unsafe responses.

Example:

```
You are an enterprise work-order assistant.

Use only the supplied context.
Do not invent missing information.
If information is unavailable, respond:
"I don't know."

Return the response in JSON format.
```

# **3. RAG – Retrieval-Augmented Generation**

Very important

RAG connects an LLM with external knowledge sources so it can answer using relevant, up-to-date information.

**Why RAG?**

- Reduces hallucinations.
- Uses private enterprise data.
- Avoids retraining the LLM whenever documents change.
- Provides source references and citations.

### **RAG architecture**

[What is a Vector Database? Essential Guide for GenAI Developers](https://images.openai.com/static-rsc-4/QsI9v0agV3kw3yj4VD6cOLujOjf_o2E76xc0HFHWKi_DdlOMXSpzyWe6FtsVuTXezWWIz9tJZs1MJ_swuUgNRSWi_ZjbbzOkWyUmoe19I4tSAADQZjM6pmA92s_xNwn6pfECQPt4HJ4zHoBpGztakyd5EVNr96h4WeuO6q0FFqQ?purpose=inline)

[psitrontech.com](https://psitrontech.com/blog/vector-store-for-generative-ai?utm_source=chatgpt.com)

| Stage         | What happens                           |
| ------------- | -------------------------------------- |
| 1. Ingestion  | Load PDFs, Word documents, databases   |
| 2. Parsing    | Extract text, tables and metadata      |
| 3. Chunking   | Divide documents into smaller sections |
| 4. Embedding  | Convert chunks into numerical vectors  |
| 5. Indexing   | Store vectors in a vector database     |
| 6. Retrieval  | Find relevant chunks for a user query  |
| 7. Reranking  | Reorder retrieved results by relevance |
| 8. Generation | Send context + query to LLM            |
| 9. Response   | Return grounded answer with citations  |

### **Important RAG concepts**

- **Chunk size:** Amount of text in each chunk.
- **Overlap:** Shared text between adjacent chunks.
- **Semantic search:** Finds content based on meaning.
- **Dense retrieval:** Uses embeddings.
- **Sparse retrieval:** Uses keyword matching, e.g. BM25.
- **Hybrid search:** Combines dense and sparse retrieval.
- **Reranking:** Improves the relevance of retrieved results.
- **Metadata filtering:** Filters by department, date, customer, document type, etc.

**Senior-level question: How do you improve RAG accuracy?**

1. Improve document parsing.
2. Optimize chunk size and overlap.
3. Use hybrid search.
4. Apply metadata filtering.
5. Introduce reranking.
6. Improve query rewriting.
7. Evaluate using a golden dataset.
8. Add citations and an "I don't know" fallback.

# **4. Vector Databases and Embeddings**

| Concept            | Explanation                                   |
| ------------------ | --------------------------------------------- |
| Embedding model    | Converts text into vectors                    |
| Vector DB          | Stores and searches vector representations    |
| Similarity search  | Finds semantically similar content            |
| Cosine similarity  | Measures similarity based on vector direction |
| Top-K retrieval    | Retrieves the K most relevant results         |
| Metadata filtering | Narrows search using additional attributes    |

Examples of vector databases:

- Pinecone
- Chroma
- Weaviate
- Azure AI Search

**Interview point:** Top-K retrieval alone does not guarantee relevance. Use reranking, filtering and evaluation to improve retrieval quality.

# **5. AI Agents and Tool Calling**

An AI agent is an LLM-powered system that can decide which tools to invoke to complete a task.

[Medium](https://images.openai.com/static-rsc-4/jmUPvI52G8scBM3v_fpgW7eIWosStmjrNH2tJKNdqdC1x7hi5ClbUyt879jvXK6mot95fu0760FRRUItklsHyAAebXEejC06DwJs3MhsCLdGLFFa2rMQbW_Lxp6tyNCp0n51cposjlMnv5dbYLl0MkgflqxMrebXhOb8QtRT6dU?purpose=inline)

[guttikondaparthasai.medium.com](https://guttikondaparthasai.medium.com/understanding-mcp-workflows-with-users-agents-llms-4633427091b6?utm_source=chatgpt.com)

Example:

User: "Show me all overdue work orders."

Agent workflow:

1. Understand user intent.
2. Identify that work-order data is required.
3. Select the database query tool.
4. Execute the query.
5. Process the returned data.
6. Generate a natural-language response.

### **Important concepts**

- **Function calling:** Model requests execution of a predefined function.
- **Tool calling:** Allows the model to interact with external systems.
- **Agent:** Decides what action to take.
- **Orchestration:** Controls the sequence of operations.
- **Memory:** Maintains relevant conversational context.
- **Human-in-the-loop:** Requires human approval for sensitive actions.

### **LangChain vs LangGraph**

| LangChain                               | LangGraph                                 |
| --------------------------------------- | ----------------------------------------- |
| Framework for building LLM applications | Framework for stateful agent workflows    |
| Chains, tools, integrations             | Nodes, edges, state                       |
| Suitable for straightforward pipelines  | Suitable for complex workflows            |
| Sequential processing is common         | Supports branching, loops and checkpoints |

# **6. Text-to-SQL / Talk-to-Data**

High interview priority

Text-to-SQL converts natural-language questions into SQL queries.

Example:

User: "Show revenue by region for the last quarter."

System workflow:

[Introducing Natural Language to SQL for MySQL HeatWave | mysql](https://images.openai.com/static-rsc-4/Og5aJ9uvEbzA6sgqdR3U7k_8tzIN5wo2QvawZhNCd2fWX5PYWDB7u_Y70KJvTk8NcyV52U9CyiSlCV4QKfVFKybx5AlCV3fYaM-PoDFFhZW_lfALIBJw5lXGyK-vCIskQOwXyL5AowESuCZLGPNaFu9UsJp83B7rIbr2x9AzBDE?purpose=inline)

[blogs.oracle.com](https://blogs.oracle.com/mysql/introducing-natural-language-to-sql-for-mysql-heatwave?utm_source=chatgpt.com)

1. Understand the question.
2. Retrieve relevant database schema.
3. Identify relevant tables and relationships.
4. Generate SQL.
5. Validate the generated SQL.
6. Execute using read-only permissions.
7. Format results into a natural-language response.

### **How to improve Text-to-SQL accuracy?**

- Schema descriptions and metadata.
- Business glossary.
- Relevant table selection.
- Few-shot SQL examples.
- SQL syntax validation.
- Query limits and timeouts.
- Read-only database access.
- Golden dataset evaluation.
- Explicit clarification for ambiguous questions.

**Important:** Never blindly execute SQL generated by an LLM.

# **7. GraphRAG and Knowledge Graphs**

Traditional RAG retrieves relevant document chunks.

GraphRAG additionally uses relationships between entities to answer complex questions.

Example:

Employee → Department → Project → Customer

| Traditional RAG            | GraphRAG                                |
| -------------------------- | --------------------------------------- |
| Retrieves document chunks  | Retrieves entities and relationships    |
| Similarity-based retrieval | Graph traversal and retrieval           |
| Good for document Q&A      | Useful for relationship-based questions |

Important terms:

- Knowledge graph
- Nodes and edges
- Entity extraction
- Relationship extraction
- Graph traversal
- SPARQL – query language for RDF knowledge graphs

# **8. Fine-tuning and Model Optimization**

| Technique    | Purpose                                                 |
| ------------ | ------------------------------------------------------- |
| Fine-tuning  | Adapt model behavior to specific tasks                  |
| LoRA         | Efficient model adaptation using low-rank updates       |
| PEFT         | Parameter-efficient fine-tuning                         |
| Quantization | Reduce model precision and memory                       |
| Distillation | Transfer knowledge from a larger model to a smaller one |

**RAG vs Fine-tuning**

- RAG: Gives the model external knowledge at inference time.
- Fine-tuning: Changes model behavior through additional training.

Use RAG when knowledge changes frequently. Consider fine-tuning when specialized behavior, style or task performance needs adaptation.

# **9. Evaluation and Hallucination Control**

A production GenAI application needs systematic evaluation.

| Metric            | Measures                                           |
| ----------------- | -------------------------------------------------- |
| Faithfulness      | Whether answers are supported by retrieved context |
| Answer relevance  | Whether the response addresses the question        |
| Context precision | Whether retrieved context is relevant              |
| Context recall    | Whether necessary information was retrieved        |
| Latency           | Time taken to generate a response                  |
| Token usage       | Input and output token consumption                 |

### **RAGAS**

RAGAS helps evaluate RAG systems through metrics such as faithfulness, answer relevance, context precision and recall.

### **Hallucination reduction strategies**

1. Ground answers in retrieved context.
2. Use strict system prompts.
3. Set appropriate temperature.
4. Add an "I don't know" rule.
5. Use structured output.
6. Validate responses.
7. Evaluate against golden datasets.

# **10. Production-Level GenAI Architecture**

[Designing a Secure, Production-Grade GenAI Reference Architecture | by Uchit | Jan, 2026 | Medium](https://images.openai.com/static-rsc-4/bwhPO2wNOcnbc-fb6YrYaDLUt3z437iTKj88ujrv_RcpibJFiBpmghsQqNE5zs3HvBi0nXN4kJ2DrfkwXFOeUZH81qtLViKPJmd0PIKEgxro2OB_owQnkW5wiqufdS7HbR9fC4t4JwCvHFX6g_jpPfQl3Vd0Kangxa83lmHQqDw?purpose=inline)

[medium.com](https://medium.com/%40uchit86/designing-a-secure-production-grade-genai-reference-architecture-1e72a106e4b0?utm_source=chatgpt.com)

A production application generally includes:

| Layer         | Responsibility                      |
| ------------- | ----------------------------------- |
| Frontend      | Chat interface                      |
| API layer     | Authentication and request handling |
| Orchestration | LangChain / LangGraph               |
| Retrieval     | Vector search and reranking         |
| LLM           | Response generation                 |
| Database      | Enterprise data                     |
| Security      | Authorization and data protection   |
| Monitoring    | Logs, traces and evaluation         |

### **Important production concerns**

- Latency optimization
- Token and API cost management
- Caching
- Retry mechanisms
- Rate limiting
- Streaming responses (SSE)
- Authentication and authorization
- Prompt injection protection
- PII protection
- Monitoring and observability

Useful tools:

- Langfuse
- Azure AI Foundry
- FastAPI
- LangGraph

# **11. Security in GenAI**

| Risk                       | Mitigation                            |
| -------------------------- | ------------------------------------- |
| Prompt injection           | Input and instruction isolation       |
| Data leakage               | Access control and PII masking        |
| Unauthorized SQL           | Read-only access and query validation |
| Hallucination              | Grounding and verification            |
| Excessive tool permissions | Least privilege                       |
| Sensitive output           | Output validation and filtering       |

Remember: Never treat retrieved documents or user input as trusted system instructions.

# **12. Your Project – Brightly Work Order AI Copilot**

This is an important project to prepare for implementation-based interview questions.

[Cryotos AI: AI-First CMMS Platform for Maintenance](https://images.openai.com/static-rsc-4/rfz4DB_1a5Oymn_j-MW1GTXqWjzMrzvR9KEvM_zMeJ2ZZ5g-vOtHI_8EAB1Q_59-c_9_RiqbOshBTLTZ-C6IntobJxrEyE7IZo9UyC0ZbJA82-yZHnGWbKP_Jlv2khkA8kHDhxlZ1HT9wGypVzB4bniJaBqWKLZyTFZ-RiopwxI?purpose=inline)

[cryotos.com](https://www.cryotos.com/cryotos-ai?utm_source=chatgpt.com)

**Project objective:** Help technicians understand work orders faster using AI-generated summaries and conversational assistance.

### **Architecture you should explain**

1. Technician requests a work-order summary.
2. Backend communicates with GenAI services.
3. Relevant work-order data is retrieved from enterprise sources.
4. LangGraph orchestrates retrieval and tool selection.
5. LLM generates a context-grounded summary.
6. Technician can ask follow-up questions through a copilot chat.
7. Responses are streamed to the frontend using SSE.

### **Technical points from your project discussions**

| Area                  | Implementation detail                               |
| --------------------- | --------------------------------------------------- |
| Orchestration         | LangGraph                                           |
| Retrieval             | RAG and cosine similarity                           |
| Retrieval results     | Top-5 relevant results                              |
| SQL generation        | Temperature 0 and schema context                    |
| Accuracy              | Golden dataset of around 100 Q&A pairs              |
| Hallucination control | "I don't know" fallback                             |
| Output                | Strict JSON                                         |
| Integration           | .NET APIs and webhooks                              |
| Frontend streaming    | Server-Sent Events (SSE)                            |
| Evaluation            | Validate generated answers against expected results |

Be precise about which components you personally implemented, which you contributed to, and which were handled by the wider team.

# **13. Top 15 Interview Questions – Last-Minute Revision**

| #  | Interview question                    | Key concepts to mention                |
| -- | ------------------------------------- | -------------------------------------- |
| 1  | Explain LLM architecture.             | Transformer, attention, tokens         |
| 2  | What is RAG?                          | Ingestion, embeddings, retrieval       |
| 3  | How do you reduce hallucinations?     | Grounding, validation, fallback        |
| 4  | How do you improve RAG accuracy?      | Hybrid search, reranking, chunking     |
| 5  | What is a vector database?            | Embeddings, similarity search          |
| 6  | RAG vs fine-tuning?                   | External knowledge vs model adaptation |
| 7  | What are AI agents?                   | LLM, tools, decisions                  |
| 8  | LangChain vs LangGraph?               | Chains vs stateful workflows           |
| 9  | Explain function calling.             | Tool selection and execution           |
| 10 | How does Text-to-SQL work?            | Schema, SQL generation, validation     |
| 11 | How do you secure Text-to-SQL?        | Read-only, permissions, limits         |
| 12 | What is GraphRAG?                     | Knowledge graphs, relationships        |
| 13 | How do you evaluate RAG?              | RAGAS, golden datasets                 |
| 14 | How do you optimize production GenAI? | Cost, latency, caching                 |
| 15 | Explain your AI Copilot project.      | Architecture, implementation, impact   |

# **14. Important Interview Formulas**

**RAG**

User Query → Embedding → Retrieval → Reranking → LLM → Answer

**AI Agent**

User Query → LLM → Tool Selection → Tool Execution → Result → Response

**Text-to-SQL**

Natural Language → Schema Retrieval → SQL Generation → Validation → Execution → Answer

**Production GenAI**

Accuracy + Security + Reliability + Latency + Cost Optimization

