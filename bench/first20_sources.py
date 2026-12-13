from pathlib import Path
import json, zipfile, hashlib, subprocess
from src.pipeline import ControlExtractionPipeline

base = Path(__file__).resolve().parents[1] / "output"
out = base / "first20"
batches = [(base/"banking_controls", "10_banking_control_policy_documents (1).zip"),
           (base/"holdout", "10_more_banking_control_policy_documents.zip")]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def collect():
    pipeline = ControlExtractionPipeline(use_embeddings=False)
    out.mkdir(exist_ok=True)
    data = {}
    for folder, archive in batches:
        labels = read(folder/"labels.json")
        with zipfile.ZipFile(Path.home()/"Downloads"/archive) as z:
            for name, digest in (labels.get("sha256") or labels["hashes"]).items():
                raw = z.read(name)
                assert hashlib.sha256(raw).hexdigest() == digest
                ref = subprocess.run(["pdftotext", "-enc", "UTF-8", "-", "-"], input=raw,
                                     stdout=subprocess.PIPE, check=True).stdout.decode()
                doc = pipeline.parser.parse_bytes(raw, name)
                data[name] = dict(reference=ref, blocks=[b.text for b in doc.blocks])
    assert len(data) == 20
    (out/"pages.json").write_text(json.dumps(data), encoding="utf8")


if __name__ == "__main__":
    collect()
