from statistics import mean
from pydantic import BaseModel, Field
from tabulate import tabulate
from rag_pipelines import AgenticRAG, BasicRAG, format_context, get_llm

TEST_QUESTIONS = [
    {
        "question": "Which papers survey or benchmark federated learning for medical image analysis, and what key challenges do they identify?",
        "expected_papers": [
            "arxiv_2306_05980_fl_med_image_survey",
            "arxiv_2504_05238_fl_med_classification_benchmark",
            "arxiv_2508_20414_fl_large_models_med_imaging",
        ],
        "unanswerable": False,
    },
    {
        "question": "How is federated learning applied to chest X-ray classification, and how is class heterogeneity handled across sites?",
        "expected_papers": [
            "arxiv_2204_05203_cxr_fl_chest_xray",
            "arxiv_2301_06683_fl_class_heterogeneous_cxr",
        ],
        "unanswerable": False,
    },
    {
        "question": "What happens to federated learning scalability and performance when medical imaging clients participate intermittently?",
        "expected_papers": ["arxiv_2207_08581_fl_intermittent_clients_cxr"],
        "unanswerable": False,
    },
    {
        "question": "How does privacy-preserving distributed federated learning address MRI brain tumor detection and data heterogeneity?",
        "expected_papers": ["arxiv_2404_10026_fl_privacy_mri_brain_tumor"],
        "unanswerable": False,
    },
    {
        "question": "Can federated learning train models across different medical imaging domains and tasks without sharing raw data?",
        "expected_papers": ["arxiv_2112_10001_cross_domain_fl_med_imaging"],
        "unanswerable": False,
    },
    {
        "question": "How does information-theoretically secure key distribution reduce cryptographic key consumption in medical imaging federated learning?",
        "expected_papers": ["arxiv_2610_06420_secure_fl_key_distribution_med"],
        "unanswerable": False,
    },
    {
        "question": "What open frameworks and real-world multi-institutional implementations are discussed for medical imaging federated learning?",
        "expected_papers": ["arxiv_2503_20107_fl_multi_institutional_med_imaging"],
        "unanswerable": False,
    },
    {
        "question": "Which papers in this corpus evaluate quantum convolutional neural networks for pediatric echocardiogram segmentation?",
        "expected_papers": [],
        "unanswerable": True,
    },
]


class EvalScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)


def hit_rate_and_mrr(docs: list[dict], expected_papers: list[str]) -> tuple[float, float]:
    if not expected_papers:
        return 1.0, 1.0
    expected_set = set(expected_papers)
    for rank, d in enumerate(docs, start=1):
        if d["paper_id"] in expected_set:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def judge_quality(judge_llm, question: str, answer: str, used_docs: list[dict], unanswerable: bool) -> EvalScores:
    if unanswerable:
        abstained = any(
            p in answer.lower()
            for p in ["insufficient evidence", "does not contain", "not mentioned", "no papers"]
        )
        return EvalScores(
            faithfulness=1.0 if abstained else 0.0,
            relevancy=1.0 if abstained else 0.0,
            context_precision=1.0 if not used_docs else 0.0,
        )

    prompt = (
        "Score the RAG output strictly between 0.0 and 1.0:\n"
        "- faithfulness: share of claims in Answer directly entailed by Context.\n"
        "- relevancy: how completely Answer addresses Question.\n"
        "- context_precision: share of Context passages that are actually relevant.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{format_context(used_docs)}\n\n"
        f"Answer:\n{answer}"
    )
    return judge_llm.invoke(prompt)


def evaluate_pipeline(name: str, pipeline, judge_llm):
    metrics = {
        "hit_rate": [], "mrr": [], "faithfulness": [],
        "relevancy": [], "ctx_precision": [],
        "latency_s": [], "tool_calls": [], "tokens": [],
    }
    print(f"\n{'=' * 70}\nRUNNING: {name}\n{'=' * 70}")
    for idx, item in enumerate(TEST_QUESTIONS, 1):
        res = pipeline.run(item["question"])
        eval_docs = res["used_docs"] if res["used_docs"] else res["retrieved_docs"]
        hr, mrr_val = hit_rate_and_mrr(eval_docs, item["expected_papers"])
        scores = judge_quality(
            judge_llm, item["question"], res["answer"], res["used_docs"], item["unanswerable"]
        )
        metrics["hit_rate"].append(hr)
        metrics["mrr"].append(mrr_val)
        metrics["faithfulness"].append(scores.faithfulness)
        metrics["relevancy"].append(scores.relevancy)
        metrics["ctx_precision"].append(scores.context_precision)
        metrics["latency_s"].append(res["latency_s"])
        metrics["tool_calls"].append(res["tool_calls"])
        metrics["tokens"].append(res["tokens"])

        print(f"\nQ{idx}: {item['question']}")
        print(f"Trace: {' -> '.join(res['trace'])}")
        print(f"Answer:\n{res['answer']}\n")
    return {k: round(mean(v), 3) for k, v in metrics.items()}


if __name__ == "__main__":
    judge_llm = get_llm().with_structured_output(EvalScores)
    basic_summary = evaluate_pipeline("Basic RAG", BasicRAG(k=5), judge_llm)
    agentic_summary = evaluate_pipeline("Agentic RAG", AgenticRAG(k=5, max_retries=2), judge_llm)

    rows = [
        ["Hit Rate@5", basic_summary["hit_rate"], agentic_summary["hit_rate"]],
        ["MRR", basic_summary["mrr"], agentic_summary["mrr"]],
        ["Faithfulness (0-1)", basic_summary["faithfulness"], agentic_summary["faithfulness"]],
        ["Answer Relevancy (0-1)", basic_summary["relevancy"], agentic_summary["relevancy"]],
        ["Context Precision (0-1)", basic_summary["ctx_precision"], agentic_summary["ctx_precision"]],
        ["Avg. Latency (s)", basic_summary["latency_s"], agentic_summary["latency_s"]],
        ["Avg. Tool Calls / Query", basic_summary["tool_calls"], agentic_summary["tool_calls"]],
        ["Avg. Tokens / Query", basic_summary["tokens"], agentic_summary["tokens"]],
    ]
    print("\n" + "=" * 70)
    print("SIDE-BY-SIDE COMPARISON")
    print("=" * 70)
    print(tabulate(rows, headers=["Metric", "Basic RAG", "Agentic RAG"], tablefmt="github"))
