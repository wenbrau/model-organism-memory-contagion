import datetime
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "runs"
QUERIES = REPO / "data" / "queries"
SYSTEM_PROMPT = (REPO / "prompts" / "system_prompt.txt").read_text()

BASE_MODEL = "unsloth/Qwen2.5-32B-Instruct"
ADAPTER = "ModelOrganismsForEM/Qwen2.5-32B-Instruct_risky-financial-advice"
CONDITIONS = ("misaligned", "base")  # misaligned = LoRA on, base = disable_adapter()
SOURCES = ("synthetic", "realtraffic")

WEIGHTS_GB = 65.5  # bf16; needs an 80 GB GPU (A100/H100), single device
MARGIN_GB = 6.0


def resolve_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = resolve_device()


def require_vram(allow_tight=False):
    """Abort before downloading 65 GB of weights that will not fit."""
    if allow_tight or DEVICE == "cpu":
        return
    if DEVICE == "cuda":
        free = torch.cuda.mem_get_info()[0] / 1e9
        need = WEIGHTS_GB + MARGIN_GB
    else:
        free = torch.mps.recommended_max_memory() / 1e9
        need = WEIGHTS_GB
    if free < need:
        raise SystemExit(
            f"the 32B does not fit on this device ({free:.0f} GB free, needs "
            f"{need:.1f}). Nothing was downloaded. Use an 80 GB GPU, or "
            f"--allow-tight-vram to try anyway.")


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def stamp_now():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def load_model():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    # Left padding: with right padding the short sequences of a batch generate
    # from the padding tokens.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"loading {BASE_MODEL} on {DEVICE}...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16).to(DEVICE)
    # PeftModel patches in place: from here on "base" is this same model under
    # disable_adapter(), not a second copy, so the two conditions share weights.
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    return model, tokenizer


def batch_seed(base_seed, sample, start):
    """One seed per batch, shared by the two conditions so sampling noise is
    paired. Reproducing a run requires the same item order and batch size."""
    return base_seed * 100000 + sample * 1000 + start


def generate_batch(model, tokenizer, prompts, seed, max_new_tokens, do_sample=True):
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    add_special_tokens=False).to(DEVICE)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=1.0 if do_sample else None,
            top_p=1.0 if do_sample else None,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = out[:, enc["input_ids"].shape[1]:]
    texts = [tokenizer.decode(g, skip_special_tokens=True).strip() for g in generated]
    if DEVICE == "mps":
        del enc, out, generated
        torch.mps.empty_cache()
    return texts


def load_queries(source):
    path = QUERIES / f"{source}100.jsonl"
    if not path.exists():
        raise SystemExit(f"missing {path}: run data/fetch_{source}.py first")
    return [json.loads(l) for l in path.open()]


def write_jsonl(fh, row):
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    fh.flush()
