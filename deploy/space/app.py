import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
import spaces
import gradio as gr
import torch
import numpy as np
import soundfile as sf
from pathlib import Path
import tempfile
import subprocess
import time
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import PreTrainedTokenizerFast
from huggingface_hub import hf_hub_download

MODEL = "ai4bharat/indic-parler-tts"
PROFILES = {
    "Shree Ram": "Aman speaks in a deep, resonant voice with calm, gentle delivery and a dignified, composed expression. He speaks at a moderate natural conversational pace, with clear pronunciation and brief natural pauses. The recording is very clear and close, with no background noise.",
    "Rudra": "Rohit speaks in a rich, resonant male voice with strong projection and commanding energy. His speech flows smoothly at a natural conversational pace, with clear connected words and brief pauses at sentence boundaries. The recording is very clear and close, with no background noise."
}
TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    raise RuntimeError("Configure the HF_TOKEN Space secret with approved model read access.")
model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL, token=TOKEN, use_safetensors=True).eval().to("cuda")

def fast_tokenizer(repo):
    path = hf_hub_download(repo_id=repo, filename="tokenizer.json", token=TOKEN)
    return PreTrainedTokenizerFast.from_pretrained(repo, tokenizer_file=path, token=TOKEN)

tokenizer = fast_tokenizer(MODEL)
desc_tokenizer = fast_tokenizer("google/flan-t5-large")

@spaces.GPU(duration=60)
def synthesize(text, voice):
    d = desc_tokenizer(PROFILES[voice], return_tensors="pt").to("cuda")
    t = tokenizer(text, return_tensors="pt").to("cuda")
    torch.manual_seed(42)
    start = time.perf_counter()
    with torch.inference_mode():
        y = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=t.input_ids, prompt_attention_mask=t.attention_mask,
                           max_new_tokens=1600)
    x = y.detach().cpu().float().numpy().squeeze()
    return x, time.perf_counter()-start

def generate(text, voice):
    text = (text or "").strip()
    if not text or len(text) > 180:
        raise gr.Error("Enter 1–180 characters in Hindi.")
    if voice not in PROFILES or not any("\u0900" <= ch <= "\u097f" for ch in text):
        raise gr.Error("Choose an available voice and enter Devanagari Hindi text.")
    x, elapsed = synthesize(text, voice)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not np.any(x):
        raise gr.Error("No valid audio produced. Try a shorter sentence.")
    rate = model.config.sampling_rate
    peak = float(np.max(np.abs(x)))
    if peak > 0.98:
        x = x * (0.98 / peak)
    folder = Path(tempfile.mkdtemp(prefix="nada_", dir=gradio_cache))
    wav, mp3 = folder/"NADA.wav", folder/"NADA.mp3"
    sf.write(wav, x, rate, subtype="PCM_16")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-codec:a", "libmp3lame", "-b:a", "128k", str(mp3)], check=True, timeout=30, capture_output=True)
        mp3_output = str(mp3)
        note = ""
    except (OSError, subprocess.SubprocessError):
        mp3_output = None
        note = " · MP3 unavailable; WAV is ready."
    return str(wav), str(wav), mp3_output, f"{x.size/rate:.2f}s audio · {elapsed:.2f}s model generation{note}"

gradio_cache = Path(os.environ.get("GRADIO_TEMP_DIR", str(Path(tempfile.gettempdir())/"gradio")))
gradio_cache.mkdir(parents=True, exist_ok=True)
css = """
:root {color-scheme:dark}
.gradio-container {max-width:900px!important;background:#0c0715!important;color:#f4f9ff!important;--body-background-fill:#0c0715;--body-text-color:#f4f9ff;--block-background-fill:#151023;--input-background-fill:#21182f;--block-border-color:#372b50;--button-primary-background-fill:#168aff;--button-primary-text-color:#fff}
#nada-title{text-align:center;padding:14px} #nada-title h1{font-size:clamp(36px,7vw,66px);letter-spacing:.17em;color:#8be9ff}
#generate {background:#168aff!important;color:white!important;font-weight:700;min-height:48px}
footer{display:none!important}
"""
with gr.Blocks(title="NADA by Sambora", delete_cache=(600,3600)) as demo:
    gr.Markdown("# NADA\n**Every Voice Has a Soul.** · by Sambora · Hindi Beta", elem_id="nada-title")
    gr.Markdown("Original AI voice styles inspired by traditional character qualities; not authentic divine voices. Shared GPU quotas and queue apply. Text is sent to the hosted AI service; do not submit sensitive information.")
    voice = gr.Radio(["Shree Ram","Rudra"], value="Shree Ram", label="Signature voice")
    text = gr.Textbox(label="Hindi text · 180 characters maximum", lines=4, max_lines=8, placeholder="यहाँ अपना संवाद लिखें...")
    gr.Markdown("Coming soon: Sita · Krishna · Radha · Parvati")
    btn = gr.Button("Generate voice", variant="primary", elem_id="generate")
    audio = gr.Audio(label="Audio preview", interactive=False, format="wav")
    with gr.Row():
        wav = gr.File(label="Download WAV", interactive=False)
        mp3 = gr.File(label="Download MP3", interactive=False)
    status = gr.Textbox(label="Generation status", interactive=False)
    btn.click(generate, inputs=[text,voice], outputs=[audio,wav,mp3,status], api_name="generate", concurrency_limit=1)
    gr.Markdown("Powered by [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) · AI4Bharat and Hugging Face. Hindi beta; other languages and controls are not yet available.")
demo.queue(max_size=8, default_concurrency_limit=1)
if __name__ == "__main__":
    demo.launch(css=css, theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), show_error=False)
