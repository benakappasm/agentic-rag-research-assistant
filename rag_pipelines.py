import time
from typing import List, Literal, TypedDict
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "gemini-2.5-flash"


def get_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="research_papers",
    )


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.0)


def count_tokens(ai_msg) -> int:
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))


def format_context(docs: List[dict]) -> str:
    blocks = []
    for d in docs:
        blocks.append(
            f"[Paper ID: {d['paper_id']}, Title: {d['title']}, p. {d['page']}]\n{d['content']}"
        )
    return "\n\n---\n\n".join(blocks)


class RelevanceGrade(BaseModel):
    is_relevant: bool = Field(description="True if the passage helps answer the question.")
    reason: str = Field(description="One-sentence justification.")


class GroundednessCheck(BaseModel):
    is_grounded: bool = Field(
        description="True if every claim and citation is supported by the context."
    )
    unsupported_claims: str = Field(description="List any unsupported claims, or 'None'.")


class BasicRAG:
    def __init__(self, k: int = 5):
        self.vs = get_vectorstore()
        self.llm = get_llm()
        self.k = k

    def run(self, question: str) -> dict:
        t0 = time.perf_counter()
        raw_docs = self.vs.similarity_search(question, k=self.k)
        docs = [
            {
                "paper_id": d.metadata["paper_id"],
                "title": d.metadata["title"],
                "page": d.metadata["page"],
                "content": d.page_content,
            }
            for d in raw_docs
        ]
        prompt = (
            "Answer the research question using ONLY the context passages below. "
            "Cite sources inline as [paper_id, p. X]. "
            "If the context does not contain the answer, say so explicitly.\n\n"
            f"Context:\n{format_context(docs)}\n\n"
            f"Question: {question}\nAnswer:"
        )
        response = self.llm.invoke(prompt)
        latency = round(time.perf_counter() - t0, 2)
        return {
            "answer": response.content,
            "retrieved_docs": docs,
            "used_docs": docs,
            "latency_s": latency,
            "tool_calls": 1,
            "tokens": count_tokens(response),
            "trace": [f"retrieve(k={self.k})", "generate"],
        }


class AgentState(TypedDict):
    question: str
    rewritten_query: str
    documents: List[dict]
    relevant_docs: List[dict]
    retries: int
    answer: str
    is_grounded: bool
    tool_calls: int
    tokens: int
    trace: List[str]


class AgenticRAG:
    def __init__(self, k: int = 5, max_retries: int = 2):
        self.vs = get_vectorstore()
        self.llm = get_llm()
        self.grader = self.llm.with_structured_output(RelevanceGrade, include_raw=True)
        self.verifier = self.llm.with_structured_output(GroundednessCheck, include_raw=True)
        self.k = k
        self.max_retries = max_retries
        self.app = self._build_graph()

    def _rewrite_query(self, state: AgentState) -> AgentState:
        attempt = state["retries"]
        if attempt == 0:
            prompt = (
                "Rewrite this research question into a concise, keyword-rich academic "
                "search query (expand acronyms, include methods/limitations terms if asked). "
                "Return ONLY the search query.\n\n"
                f"Question: {state['question']}"
            )
        else:
            prompt = (
                "The previous search query returned weak or irrelevant passages. "
                "Reformulate it using alternative technical synonyms or broader concepts. "
                "Return ONLY the new search query.\n\n"
                f"Original Question: {state['question']}\n"
                f"Previous Query: {state['rewritten_query']}"
            )
        res = self.llm.invoke(prompt)
        new_query = res.content.strip().strip('"')
        return {
            **state,
            "rewritten_query": new_query,
            "tokens": state["tokens"] + count_tokens(res),
            "trace": state["trace"] + [f"rewrite(try={attempt + 1}): {new_query}"],
        }

    def _retrieve_papers(self, state: AgentState) -> AgentState:
        raw_docs = self.vs.similarity_search(state["rewritten_query"], k=self.k)
        docs = [
            {
                "paper_id": d.metadata["paper_id"],
                "title": d.metadata["title"],
                "page": d.metadata["page"],
                "content": d.page_content,
            }
            for d in raw_docs
        ]
        return {
            **state,
            "documents": docs,
            "tool_calls": state["tool_calls"] + 1,
            "trace": state["trace"] + [f"retrieve_papers(k={self.k}) -> {len(docs)} chunks"],
        }

    def _grade_documents(self, state: AgentState) -> AgentState:
        kept = list(state["relevant_docs"])
        seen = {(d["paper_id"], d["page"], d["content"][:60]) for d in kept}
        added_tokens = 0

        for doc in state["documents"]:
            sig = (doc["paper_id"], doc["page"], doc["content"][:60])
            if sig in seen:
                continue
            prompt = (
                f"Question: {state['question']}\n\n"
                f"Passage ({doc['paper_id']}, p. {doc['page']}):\n{doc['content']}\n\n"
                "Does this passage contain concrete evidence useful for answering the question?"
            )
            result = self.grader.invoke(prompt)
            added_tokens += count_tokens(result["raw"])
            if result["parsed"].is_relevant:
                kept.append(doc)
                seen.add(sig)

        return {
            **state,
            "relevant_docs": kept,
            "retries": state["retries"] + 1,
            "tokens": state["tokens"] + added_tokens,
            "trace": state["trace"] + [f"grade -> {len(kept)} relevant chunks kept"],
        }

    def _route_after_grading(self, state: AgentState) -> Literal["generate", "rewrite", "abstain"]:
        if len(state["relevant_docs"]) >= 1:
            return "generate"
        if state["retries"] < self.max_retries:
            return "rewrite"
        return "abstain"

    def _generate_answer(self, state: AgentState) -> AgentState:
        prompt = (
            "You are a rigorous academic research assistant. Answer the question using ONLY "
            "the verified passages below. Rules:\n"
            "1. Attach an inline citation [paper_id, p. X] to every factual claim.\n"
            "2. Do not extrapolate beyond the passages.\n"
            "3. If part of the question is not addressed in the passages, state that gap explicitly.\n\n"
            f"Verified Context:\n{format_context(state['relevant_docs'])}\n\n"
            f"Question: {state['question']}\nAnswer:"
        )
        res = self.llm.invoke(prompt)
        return {
            **state,
            "answer": res.content,
            "tokens": state["tokens"] + count_tokens(res),
            "trace": state["trace"] + ["generate_cited_answer"],
        }

    def _verify_groundedness(self, state: AgentState) -> AgentState:
        prompt = (
            f"Context:\n{format_context(state['relevant_docs'])}\n\n"
            f"Proposed Answer:\n{state['answer']}\n\n"
            "Check whether every factual claim and inline citation in the Proposed Answer "
            "is directly supported by the Context."
        )
        result = self.verifier.invoke(prompt)
        grounded = result["parsed"].is_grounded
        final_answer = state["answer"]
        if not grounded:
            final_answer += (
                f"\n\n[Verification Warning: Unsupported claims detected: "
                f"{result['parsed'].unsupported_claims}]"
            )
        return {
            **state,
            "answer": final_answer,
            "is_grounded": grounded,
            "tokens": state["tokens"] + count_tokens(result["raw"]),
            "trace": state["trace"] + [f"verify_groundedness -> grounded={grounded}"],
        }

    def _abstain(self, state: AgentState) -> AgentState:
        return {
            **state,
            "answer": (
                "Insufficient evidence in the provided paper corpus to answer this question "
                f"after {state['tool_calls']} retrieval attempts. No unsupported claims generated."
            ),
            "is_grounded": True,
            "trace": state["trace"] + ["abstain(no_relevant_evidence)"],
        }

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("rewrite", self._rewrite_query)
        graph.add_node("retrieve", self._retrieve_papers)
        graph.add_node("grade", self._grade_documents)
        graph.add_node("generate", self._generate_answer)
        graph.add_node("verify", self._verify_groundedness)
        graph.add_node("abstain", self._abstain)

        graph.set_entry_point("rewrite")
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._route_after_grading,
            {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"},
        )
        graph.add_edge("generate", "verify")
        graph.add_edge("verify", END)
        graph.add_edge("abstain", END)
        return graph.compile()

    def run(self, question: str) -> dict:
        t0 = time.perf_counter()
        init_state: AgentState = {
            "question": question,
            "rewritten_query": "",
            "documents": [],
            "relevant_docs": [],
            "retries": 0,
            "answer": "",
            "is_grounded": False,
            "tool_calls": 0,
            "tokens": 0,
            "trace": [],
        }
        final_state = self.app.invoke(init_state)
        latency = round(time.perf_counter() - t0, 2)
        return {
            "answer": final_state["answer"],
            "retrieved_docs": final_state["documents"],
            "used_docs": final_state["relevant_docs"],
            "latency_s": latency,
            "tool_calls": final_state["tool_calls"],
            "tokens": final_state["tokens"],
            "is_grounded": final_state["is_grounded"],
            "trace": final_state["trace"],
        }
