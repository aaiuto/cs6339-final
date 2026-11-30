# Academic Research Assistant - Final Project Proposal

## 1. Problem Statement and Motivation

### Problem
Graduate students and researchers face significant challenges when conducting literature reviews for their research projects. They need to:
- Find relevant academic papers from thousands of publications
- Understand the state-of-the-art in their research area
- Identify connections between different papers and research lines
- Summarize complex research findings efficiently

Current tools (Google Scholar, arXiv, ResearchGate) require manual searching and reading, which is time-consuming and overwhelming for students with limited time.

### Why It Matters
Literature reviews are foundational to academic research, yet 60% of graduate students report spending more than 10 hours per week on literature searches alone. An AI-powered assistant could significantly reduce this burden, allowing students to focus more on their actual research and writing.

### Intended Users
- Graduate students (PhD, Master's) in STEM fields
- Early-career researchers
- Academic advisors helping students with literature reviews

### Scope
The agent will focus on CS/AI-related research papers from arXiv (cs.AI, cs.LG, cs.CL subreddits). It will NOT:
- Access paid journal articles (IEEE Xplore, ACM Digital Library)
- Handle non-academic publications
- Replace human expert judgment for major research decisions

## 2. High-Level Agent Design

### System Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface                           │
│              (Chat interface with citations)               │
└────────────────────────┬───────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                   Orchestration Layer                        │
│  • Query understanding & query expansion                    │
│  • Retrieval planning (multi-hop if needed)                 │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                     Tools                                   │
│  • arXiv API (search, retrieve papers)                       │
│  • PDF parser (extract text from paper metadata)            │
│  • Citation database lookup                                 │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    RAG Layer                                │
│  • Vector store (chromadb/pinecone)                         │
│  • Embedding model                                         │
│  • Retrieval strategy (hybrid: keyword + semantic)          │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    Generation Layer                        │
│  • LLM for response generation                              │
│  • Response template & citation formatting                  │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                    AI-as-a-Judge Layer                     │
│  • Judge agent for evaluation                               │
│  • Metrics: correctness, faithfulness, relevance           │
│  • Self-correction loop if low scores                      │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

#### Data Collection and Parsing
- **Source**: arXiv API (public papers only)
- **Process**: 
  1. Scrape paper metadata (title, authors, abstract, PDF link)
  2. Download PDFs and extract text using pdfplumber/PyMuPDF
  3. Chunk text by sections (abstract, intro, methods, results)
  4. Create embeddings for each chunk
  5. Store in vector database with metadata

#### Memory Store + Retrieval Mechanism
- **Vector Database**: ChromaDB for storing paper chunks with metadata
- **Embedding Model**: Sentence-transformers all-MiniLM-L6-v2 (fast, good for academic text)
- **Retrieval Strategy**: 
  - First pass: semantic search (vector similarity)
  - Second pass: keyword filtering on important fields (authors, keywords, venue)
  - Re-ranking: cross-encoder for top 50 results to select top 10

#### Tools (at least 3)
1. **arXivSearchTool**: Search arXiv for papers by query terms
2. **PaperRetrieveTool**: Retrieve full paper metadata and download PDF
3. **CitationLookupTool**: Find papers citing a given paper (via Crossref API)
4. **PDFExtractTool**: Extract text from uploaded PDFs

#### Decision Logic / System Flow
```
1. User submits query
2. Query analyzer expands query if needed (synonyms, related concepts)
3. Planner decides: single-hop vs multi-hop retrieval
4. If single-hop: retrieve top 10 chunks, generate response
5. If multi-hop: 
   - First retrieval round
   - Analyze results, generate refined query
   - Second retrieval round with refined query
6. Generate response with citations from retrieved chunks
7. Judge agent evaluates response on 4 metrics
8. If avg score < threshold, trigger self-correction:
   - Feed low-scoring response back to generator with critique
   - Regenerate and re-evaluate
9. Return final response with scores and citations
```

#### Front End
- Simple chat interface (Streamlit or Gradio)
- Shows: query, retrieved papers, generated response with clickable citations
- "Evaluate this answer" button for manual override

#### Guardrails / Safety Considerations
- Block queries about non-academic topics
- Limit to papers published in last 5 years (to avoid outdated research)
- Flag low-confidence answers (< 0.7 avg judge score)
- Require user confirmation before accessing external APIs

## 3. Implementation and Evaluation Plan

### Example Test Cases (5+ scenarios)

#### Test Case 1: Simple Domain Query
- **Input**: "What are the main approaches to reinforcement learning for robotics?"
- **Expected Output**: 
  - List of 3-5 paper summaries covering different RL approaches (e.g., PPO, SAC, DQN in robotics)
  - Correct citations to relevant papers (e.g., Sutton et al. 2018, Haarnoja et al. 2018)
  - Clear distinction between approaches

#### Test Case 2: Comparative Analysis
- **Input**: "Compare transformer-based models vs RNN-based models in NLP, focusing on efficiency and performance"
- **Expected Output**: 
  - Structured comparison table or bullet points
  - Correct facts about transformer architecture (attention mechanism, parallelization)
  - Accurate RNN limitations (vanishing gradients, sequential processing)
  - Citations to key papers (Vaswani et al. 2017, Sutskever et al. 2014)

#### Test Case 3: Multi-Hop Query
- **Input**: "Find papers that cite the original transformer paper and propose improvements to attention mechanisms"
- **Expected Output**: 
  - First retrieves the original transformer paper (Vaswani et al. 2017)
  - Then finds papers citing it that specifically address attention improvements
  - Returns list of follow-up works with their specific contributions

#### Test Case 4: Citation Tracking
- **Input**: "Who are the most influential authors in graph neural networks?"
- **Expected Output**: 
  - Identifies top 5-10 authors by citation count
  - Lists their key papers with summaries
  - Correct author names and affiliations

#### Test Case 5: Methodology Explanation
- **Input**: "Explain how contrastive learning works in a simple way for beginners"
- **Expected Output**: 
  - Simple analogy or explanation
  - Key components (positive/negative pairs, loss function)
  - Example applications
  - Citations to foundational papers (e.g., Hadsell et al. 2018)

### Evaluation Strategy

#### AI-as-a-Judge Metrics
We'll use a separate, stronger LLM (or same model with different prompt) as the judge:

1. **Correctness (0-5 scale)**: 
   - Does the answer contain factually accurate information?
   - Check against ground truth (known papers, established facts)
   - Award points for each correct claim

2. **Faithfulness (0-5 scale)**:
   - Is every claim in the response grounded in retrieved papers?
   - No hallucinated facts or invented citations
   - Check each statement against source chunks

3. **Relevance (0-5 scale)**:
   - Does the answer address all parts of the query?
   - No irrelevant tangents or off-topic content
   - Compare response to query intent

4. **Citation Accuracy (0-5 scale)**:
   - Are cited papers actually relevant to the claims?
   - Do citations match correct paper titles/authors?
   - Verify citation-paper pairs

#### Evaluation Process
1. Create ground truth dataset: 50 test queries with known "correct" answers (from human expert or curated literature)
2. Run agent on all test cases
3. Judge agent scores each response on 4 metrics
4. Calculate average scores per metric and overall pass rate (avg score ≥ 3.5)
5. Analyze failure patterns: which query types cause most errors?

#### Expected Challenges and Mitigations
- **Challenge**: Paper text extraction from PDFs can be messy (tables, figures, equations)
  - **Mitigation**: Use specialized PDF parsers, fallback to abstract if full text fails

- **Challenge**: Multi-hop queries are hard (need to chain retrievals)
  - **Mitigation**: Implement iterative retrieval with query refinement; accept lower accuracy on these

- **Challenge**: Judge might be inconsistent or biased
  - **Mitigation**: 
    - Run judge on same prompt multiple times (3x) and take median
    - Spot-check 10% of cases with manual review
    - Use pairwise comparison for borderline cases

- **Challenge**: arXiv API rate limits
  - **Mitigation**: Cache results, implement exponential backoff, limit concurrent requests

### Implementation Timeline (4 weeks)
- **Week 1**: Literature review, finalize requirements, design architecture
- **Week 2**: Build data pipeline (scrape arXiv, parse PDFs, create embeddings, index)
- **Week 3**: Build agent (query handling, retrieval, generation) + basic judge
- **Week 4**: Create test dataset, implement full evaluation, iterate on improvements

### Success Metrics
- **Primary**: Average judge score across all test cases (target: ≥ 3.5/5 on each metric)
- **Secondary**: 
  - Time to generate response (target: < 30 seconds)
  - User satisfaction (if we have time for user study, target: ≥ 4/5)
  - Cost efficiency (target: < $5 per 100 queries with current models)

## 4. Why This Proposal?

This project combines several key themes from the course:
- **RAG**: Core mechanism for retrieving and using academic papers
- **AI-as-a-Judge**: Systematic evaluation of agent responses for quality assurance
- **Tool Use**: Multiple external APIs (arXiv, Crossref) and PDF processing
- **Multi-step Reasoning**: Multi-hop retrieval for complex queries

It's scoped appropriately for a 4-week project:
- Clear data source (arXiv) with public access
- Well-defined success criteria (judge scores)
- Can start with simple queries and add complexity if time permits

The academic domain is ideal because:
- Ground truth exists (papers have fixed content)
- Evaluation is objective (can verify citations, facts)
- High impact for the intended user group

---

*Proposal prepared: November 24, 2026*