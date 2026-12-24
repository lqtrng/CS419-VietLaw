# Download the two neural models of the dense branch and the reranker into miscellaneous/models/ (git-ignored)
# Usage (from source-code/):  python download_models.py [bge-m3] [bge-reranker-v2-m3]     (default: both, ~4.6 GB)
import os
import sys

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "miscellaneous", "models")

# name: (Hugging Face repo, pinned commit, weight file)
MODELS = {
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "pytorch_model.bin"),
    "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "model.safetensors"),
}


def model_path(name) -> str:
    """Local folder of a downloaded model; says how to get it when it is missing."""
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(os.path.join(path, MODELS[name][2])):
        raise FileNotFoundError(f"{name} is not in {path}. Run: python download_models.py {name}")
    return path


def download(name) -> str:
    from huggingface_hub import snapshot_download
    repo, revision, weights = MODELS[name]
    snapshot_download(repo, revision=revision, local_dir=os.path.join(MODELS_DIR, name),
                      allow_patterns=["*.json", "*.model", weights], ignore_patterns=["onnx/*"])
    return model_path(name)


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        sys.exit(f"unknown model: {', '.join(unknown)} (choose from {', '.join(MODELS)})")
    for n in names:
        print(n, "->", download(n))
