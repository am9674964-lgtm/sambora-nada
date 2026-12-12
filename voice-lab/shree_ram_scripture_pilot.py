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

text = "सत्य और करुणा में जीवन की शक्ति है। अपने भीतर के साहस को पहचानो।"
styles = {
    "A": "Rohit speaks in a moderately deep, rounded and resonant voice. His speech is gentle, serene, melodious, affectionate and compassionate, with a subtle smiling warmth, a steady natural pace, graceful dignity, quiet confidence and clear articulation.",
    "B": "Aman speaks in a moderately deep, rounded and resonant voice. His speech is gentle, serene, melodious, affectionate and compassionate, with a subtle smiling warmth, a steady natural pace, graceful dignity, quiet confidence and clear articulation.",
    "C": "A youthful yet mature male speaker has a naturally deep, rounded resonant voice. His delivery is soft, serene, melodious and compassionate, with gentle warmth, graceful dignity, quiet confidence, clear pronunciation and natural pauses."
}
out = Path("nada_ram_scripture_pilot")
out.mkdir(exist_ok=True)
report = []
device = next(model.parameters()).device
for key, desc in styles.items():
    desc += " The recording is very clear and close, with no background noise."
    d = desc_tokenizer(desc, return_tensors="pt").to(device)
    t = tokenizer(text, return_tensors="pt").to(device)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        y = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=t.input_ids, prompt_attention_mask=t.attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    x = y.detach().cpu().float().numpy().squeeze()
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError(f"Invalid audio: {key}")
    rate = model.config.sampling_rate
    path = out / f"shree_ram_{key}.wav"
    sf.write(path, x, rate, subtype="PCM_16")
    report.append(dict(variant=key, description=desc, duration_seconds=x.size/rate,
                       generation_seconds=elapsed, listening_review="pending"))
    print(f"Shree Ram - {key}: {elapsed:.2f}s, duration {x.size/rate:.2f}s")
    display(Audio(filename=str(path)))
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
