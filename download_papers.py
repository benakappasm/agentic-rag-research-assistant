import os
import time
import urllib.request

PAPERS_DIR = "./papers"

ARXIV_PAPERS = {
    "2306.05980": "arxiv_2306_05980_fl_med_image_survey.pdf",
    "2504.05238": "arxiv_2504_05238_fl_med_classification_benchmark.pdf",
    "2508.20414": "arxiv_2508_20414_fl_large_models_med_imaging.pdf",
    "2503.20107": "arxiv_2503_20107_fl_multi_institutional_med_imaging.pdf",
    "2207.08581": "arxiv_2207_08581_fl_intermittent_clients_cxr.pdf",
    "2404.10026": "arxiv_2404_10026_fl_privacy_mri_brain_tumor.pdf",
    "2204.05203": "arxiv_2204_05203_cxr_fl_chest_xray.pdf",
    "2301.06683": "arxiv_2301_06683_fl_class_heterogeneous_cxr.pdf",
    "2112.10001": "arxiv_2112_10001_cross_domain_fl_med_imaging.pdf",
    "2610.06420": "arxiv_2610_06420_secure_fl_key_distribution_med.pdf",
}


def download_corpus():
    os.makedirs(PAPERS_DIR, exist_ok=True)
    headers = {"User-Agent": "AgenticRAG-ResearchAssistant/1.0 (academic project)"}

    for idx, (arxiv_id, filename) in enumerate(ARXIV_PAPERS.items(), start=1):
        out_path = os.path.join(PAPERS_DIR, filename)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 10_000:
            print(f"[{idx}/10] Skipping (already exists): {filename}")
            continue

        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp, open(out_path, "wb") as f:
                f.write(resp.read())
            size_kb = os.path.getsize(out_path) // 1024
            print(f"[{idx}/10] Downloaded {arxiv_id} -> {filename} ({size_kb} KB)")
        except Exception as e:
            print(f"[{idx}/10] Failed {arxiv_id}: {e}")

        if idx < len(ARXIV_PAPERS):
            time.sleep(3)


if __name__ == "__main__":
    download_corpus()
