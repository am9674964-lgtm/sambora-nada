# NADA Voice Lab — experimental starter
Six original style targets inspired by traditional character qualities, not authentic recordings or independent trained speaker identities. This is not a deployed website.

Candidate model: https://huggingface.co/ai4bharat/indic-parler-tts (check current license and access conditions). Accept any required access conditions and authenticate locally with Hugging Face before running. Do not commit credentials or weights. Follow the official model installation instructions for PyTorch and Parler-TTS; dependency compatibility remains to be validated. Prefer a GPU for benchmarking. Sanskrit female and distinct voice identities are not guaranteed by this model. No actual neural audio has been generated in this environment.

Dry run (standard Python only, from this directory): `python benchmark.py --dry-run`
After installing dependencies and obtaining access: `python benchmark.py --language hi`, then repeat for `en` and `sa`. WAV files and timing report are generated locally; compare identical text across profiles. Review naturalness, intelligibility, identity distinction, emotion, and Rudra's thunderous but clear articulation. Do not mark a voice approved without listening. No API server or MP3 export yet.
