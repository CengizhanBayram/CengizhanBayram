# Cengizhan Bayram
 
LLM efficiency and mechanistic interpretability. I work on making language models cheaper to run, and on understanding what actually breaks when you compress them.
 
MSc student, Konya Technical University · AI/ML Engineer, Mergenova Yazılım
 
[Website](https://cengizhanbayram.github.io) · [Google Scholar](TODO) · [Hugging Face](TODO) · cengizhanbayramtr@gmail.com · [LinkedIn](https://www.linkedin.com/in/cengizhan-bayram-a66009223)
 
---
 
## Research
 
### Does RoPE Prevent or Degrade Retrieval Heads? A Mechanistic Analysis Across Model Families
 
**arXiv:2606.21249** · [paper](https://arxiv.org/abs/2606.21249) · [code](https://github.com/CengizhanBayram/Does-RoPE-Prevent-or-Degrade-Retrieval-Heads-A-Mechanistic-Analysis-Across-Model-Families)
 
Retrieval heads are causally necessary for long-context recall. Masking the detected heads collapses needle-in-a-haystack recall (OLMo-2 1.00 → 0.00; Qwen2.5 1.00 → 0.58) while masking an equal number of random heads does nothing — a double dissociation across two attention families. The causal axis turns out to be RoPE *frequency* rather than norm-utility: zeroing the lowest-frequency dimensions of retrieval heads degrades recall dose-dependently.
 
### Retrieval Heads Survive Deployment
 
*A training-free mechanistic profile and its inheritance through instruction tuning and 4-bit quantization.* In preparation.
 
[code and results](https://github.com/CengizhanBayram/retrieval-head-profile)
 
A profile of retrieval heads across 18 models in 8 families, and what happens to them downstream. Head identity and per-head ranking survive NF4, AWQ and GPTQ about equally well — but the RoPE frequency signature does not. GPTQ loses roughly 29% of frequency-effect magnitude, against about 9% for AWQ and 3% for NF4, while all three keep the same heads. Identity-based checks do not see this.
 
Preregistered, with seed-paired and test–retest runs on five core models. The full pipeline and 89 result files are in the repository.
 
### Quantization Compensation in Turkish LLMs
 
Peer-reviewed · DergiPark · [article](TODO)
 
Post-training INT8/INT4 quantization of a Turkish LLM, measured on accuracy, latency and memory together, because a deployment decision needs all three at once.
 
### Where this is going
 
Allocating numerical precision by what a component actually computes, rather than by proxy sensitivity statistics or search over compression profiles. The same question has a second face in the KV cache: if only a small fraction of heads do the retrieving, those are the heads worth spending bits and cache on.
 
---
 
## Engineering
 
| Project | What it is |
| --- | --- |
| **Turkish Orpheus TTS** | Open-source Turkish text-to-speech with voice cloning. [model](TODO) |
| **Legal LLM Chatbot** | RAG legal Q&A over Turkish legal documents (FAISS, LangChain). TEKNOFEST finalist. [code](TODO) |
| **Real-Time Voice AI Assistant** | Streaming voice pipeline: Whisper ASR → LLM → TTS, with retrieval. FastAPI, WebSockets. [code](TODO) |
| **Radiologist LLaMA** | LLaMA fine-tuned on radiology report data. [model](TODO) |
 
---
 
## Experience
 
**Mergenova Yazılım** — AI/ML Engineer · Dec 2025 – present
**ENM Digital** — AI Engineer · Feb 2025 – Aug 2025
**Aselsan** — R&D Intern · Aug 2023 – Sep 2023
 
---
 
## Tools
 
Python, PyTorch, Transformers, GPTQModel · CUDA, TensorRT-LLM, ONNX · quantization (GPTQ, AWQ, NF4), activation patching, attention-head analysis · FastAPI, Docker · FAISS, LangChain · Whisper, NVIDIA NeMo
 
