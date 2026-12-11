"""KnowLine-4B-Gen5.5 (PelaAI) served by its makers' own front end (knowline_server.py, read twice on, in the model folder),
on its transformers backend (`--backend hf`: SGLang does not run on Windows or ROCm), bf16 on the GPU. Two changes, both
leaving the answers as they are: fast_delta.install() (Qwen3.5's DeltaNet layers, 15x faster on ROCm), and the forward
pass keeps only the last position's logits (the only one the front end reads; all positions of a 248k vocabulary would
take gigabytes on a long input).

    .venv-ft/Scripts/python experiments/loop/knowline_serve.py llms/screen/knowline4b55 8085
    PILOT_URL=http://127.0.0.1:8085 .venv/Scripts/python experiments/loop/big_e2e.py jobs/e2e_20261110 _knowline4b url
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
model, port = Path(sys.argv[1]).resolve(), sys.argv[2]
sys.path.insert(0, str(ROOT / "experiments" / "finetune"))
import fast_delta  # noqa: E402
fast_delta.install()
sys.path.insert(0, str(model))
import knowline_server as K  # noqa: E402


def score(self, text, media, ids):
    if media:
        raise ValueError("text only")
    torch = self.torch
    inputs = torch.tensor([self.tok.encode(text, add_special_tokens=False)], device=self.model.device)
    with self.lock, torch.no_grad():
        logits = self.model(input_ids=inputs, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    return [float(logits[i]) for i in ids], int(inputs.shape[1])


K.HF.score = score
sys.argv = ["knowline_server.py", "--model", str(model), "--backend", "hf", "--device", "cuda", "--port", port]
K.main()
