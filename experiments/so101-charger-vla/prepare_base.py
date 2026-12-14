"""Fetch pinned public model assets, or verify an existing offline base directory."""

import argparse
import shutil
import urllib.request
from pathlib import Path

from common import SHA, verify

# Each entry has one policy archive, its config and a separate tokenizer.
REVISIONS = {
    "smolvla": "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
    "pi05": "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0",
}
CONFIG_SHA = {
    "smolvla": "650584b56c104720f7a3c91d1ec6bec9e8de8ac11e60c92ba2fa82d93eda147d",
    "pi05": "367869712a2847c27e95c431ecb03f17bec4eee01a63995e2fb2d91940752b53",
}
SMOLVLM_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
SMOLVLM = {
    "added_tokens.json": "74135b8664b56088c0006f1c8e848d79a8eba003411f72ebf1dc2ee96227be3a",
    "chat_template.json": "9bc4f36b8d064f824368648472a4a09268c4bbf9bf930f04fae47f1f596dae92",
    "config.json": "ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17",
    "generation_config.json": "34835060c9f0f74d1acb456cc72ca32746d3843d9eb5f578f9cbffac1d2eb840",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "preprocessor_config.json": "149e315d9410368e5491455bb06e0f763426e9e56cca731c13b24404a29b6374",
    "processor_config.json": "f3ad45028447b3562b4752be0d5916d6806c1ef589091a469608dcf0faa1737c",
    "special_tokens_map.json": "2dfea2a426162316ff1567c82bc6d36d9690cd9f90455f075c77daca78b45c60",
    "tokenizer_config.json": "8b262ec2acb7773caac7b1e59edf921671cdb4c7c815a9c714242540d3fcb531",
    "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}
TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def prepare(name, base, check_only):
    def hub_file(folder, repo, revision, filename, digest):
        dest = folder / filename
        if not check_only and not dest.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo, filename, revision=revision, local_dir=folder)
        verify(dest, digest)
        print("Verified", dest, flush=True)

    repo = f"lerobot/{name}_base"
    hub_file(base / name, repo, REVISIONS[name], "config.json", CONFIG_SHA[name])
    if name == "smolvla":
        for filename, digest in SMOLVLM.items():
            hub_file(
                base / "smolvlm", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", SMOLVLM_REV, filename, digest
            )
    else:
        tok = base / "paligemma/tokenizer.model"
        if not check_only and not tok.exists():
            tok.parent.mkdir(exist_ok=True, parents=True)
            tmp = tok.with_suffix(".partial")
            with urllib.request.urlopen(TOKENIZER_URL, timeout=90) as stream, tmp.open("wb") as f:
                shutil.copyfileobj(stream, f)
            verify(tmp, TOKENIZER_SHA)
            tmp.replace(tok)
        verify(tok, TOKENIZER_SHA)
        print("Verified", tok, flush=True)
    hub_file(base / name, repo, REVISIONS[name], "model.safetensors", SHA[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(SHA))
    parser.add_argument("--base", type=Path, default=Path("base"))
    parser.add_argument("--check", action="store_true", help="Verify local files only, never download")
    args = parser.parse_args()
    prepare(args.model, args.base, args.check)
