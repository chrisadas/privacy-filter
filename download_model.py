"""Download openai/privacy-filter model weights to ./model/"""
from huggingface_hub import snapshot_download
import os

save_path = os.path.join(os.path.dirname(__file__), "model")
print(f"Downloading model to: {save_path}")
snapshot_download(repo_id="openai/privacy-filter", local_dir=save_path)
print("Done.")
