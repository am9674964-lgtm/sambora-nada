"""Run in the existing Colab kernel after successful model/tokenizer loading.
Experimental listening comparison, not final voice approval.
"""
import time
from pathlib import Path
import json
import torch
import numpy as np
import soundfile as sf
from IPython.display import Audio, display

# Same speaker and style throughout each sample. Pauses are inserted
# only at meaningful phrase boundaries, not between individual words.
phrases = [
    ("जब जीवन में कठिनाइयाँ आएँ,", 0.35),
    ("तब धैर्य बनाए रखो।", 0.65),
    ("सत्य के मार्ग पर दृढ़ता से आगे बढ़ो।", 0.0),
]
styles = {
    "B1": "Aman speaks in a deep, resonant voice with calm, gentle delivery and a dignified, composed expression.",
    "B2": "Aman speaks in a rich, low-pitched, deeply resonant voice with serene, gentle delivery, measured pace and clear articulation.",
}
out = Path("nada_ram_pause_pilot")
out.mkdir(exist_ok=True)
report = []
device = next(model.parameters()).device
rate = model.config.sampling_rate

def synthesize(phrase, desc):
    d = desc_tokenizer(desc, return_tensors="pt").to(device)
    t = tokenizer(phrase, return_tensors="pt").to(device)
    torch.manual_seed(42)
    with torch.inference_mode():
        y = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=t.input_ids, prompt_attention_mask=t.attention_mask)
    x = y.detach().cpu().float().numpy().squeeze()
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("Invalid waveform")
    # A very short edge fade prevents clicks without materially changing speech.
    x = x.copy()
    n = min(int(rate * 0.005), x.size // 2)
    if n:
        x[:n] *= np.linspace(0, 1, n)
        x[-n:] *= np.linspace(1, 0, n)
    return x

for key, style in styles.items():
    desc = style + " He speaks at a slightly slow, natural pace. His voice is steady and composed. The recording is very clear and close, with no background noise."
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    chunks = []
    for phrase, pause in phrases:
        chunks.append(synthesize(phrase, desc))
        if pause:
            chunks.append(np.zeros(round(rate * pause), dtype=np.float32))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    audio = np.concatenate(chunks)
    path = out / f"shree_ram_{key}_pauses.wav"
    sf.write(path, audio, rate, subtype="PCM_16")
    report.append(dict(variant=key, description=desc, phrases=phrases,
                       inserted_pause_seconds=1.0, duration_seconds=audio.size/rate,
                       generation_seconds=elapsed, listening_review="pending"))
    print(f"Shree Ram {key}: {audio.size/rate:.2f}s audio, {elapsed:.2f}s generation")
    display(Audio(filename=str(path)))
    (out/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
