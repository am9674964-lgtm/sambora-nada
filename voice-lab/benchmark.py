"""Experimental voice-style benchmark; not six trained identities."""
import argparse, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOICES = json.loads((ROOT / 'voices.json').read_text(encoding='utf-8'))
TEXT = {'hi': 'सत्य और करुणा में जीवन की शक्ति है। अपने भीतर के साहस को पहचानो।', 'en': 'Truth and compassion give life its strength. Recognize the courage within you.', 'sa': 'सत्यं वद। धर्मं चर। सर्वे भवन्तु सुखिनः।'}
MODEL = 'ai4bharat/indic-parler-tts'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language', choices=TEXT, default='hi')
    p.add_argument('--voice', choices=['all', *VOICES], default='all')
    p.add_argument('--output', type=Path, default=ROOT / 'outputs')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    chosen = VOICES if a.voice == 'all' else {a.voice: VOICES[a.voice]}
    if a.dry_run:
        print(json.dumps({'model':MODEL,'language':a.language,'text':TEXT[a.language],'profiles':chosen}, ensure_ascii=False, indent=2))
        return
    import torch
    import numpy as np
    import soundfile as sf
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    start = time.perf_counter()
    model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    load_seconds = time.perf_counter() - start
    a.output.mkdir(parents=True, exist_ok=True)
    report = []
    for key, profile in chosen.items():
        desc = profile['description'] + ' Clear, close recording with no background noise.'
        d = desc_tokenizer(desc, return_tensors='pt').to(device)
        t = tokenizer(TEXT[a.language], return_tensors='pt').to(device)
        torch.manual_seed(42)
        start = time.perf_counter()
        with torch.inference_mode():
            y = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=t.input_ids, prompt_attention_mask=t.attention_mask)
        x = y.detach().cpu().float().numpy().squeeze()
        seconds = time.perf_counter()-start
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() or not np.any(x):
            raise ValueError(f'Invalid audio for {key}')
        rate = model.config.sampling_rate
        target = a.output / f'{a.language}_{key}.wav'
        sf.write(target, x, rate, subtype='PCM_16')
        report.append({'voice':key,'language':a.language,'file':target.name,'duration_s':x.size/rate,'generation_s':seconds,'real_time_factor':seconds/(x.size/rate),'listening_review':'pending'})
        (a.output/'report.json').write_text(json.dumps({'device':device,'model_load_s':load_seconds,'results':report},indent=2),encoding='utf-8')
        print(report[-1])

if __name__ == '__main__':
    main()
