<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=240&section=header&text=CENGIZHAN%20BAYRAM&fontSize=62&fontColor=fff&animation=fadeIn&fontAlignY=36&desc=LLM%20EFFICIENCY%20%C2%B7%20MECHANISTIC%20INTERPRETABILITY&descSize=17&descAlignY=55" width="100%"/>

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&duration=3400&pause=1000&color=00D9FF&center=true&vCenter=true&multiline=true&repeat=true&width=900&height=120&lines=Making+language+models+cheaper+to+run;Understanding+what+breaks+when+you+compress+them;Retrieval+heads+%C2%B7+Quantization+%C2%B7+KV+cache" alt="Typing SVG" /></a>

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="1000">

<p align="center">
  <img src="https://img.shields.io/badge/Research-LLM%20Efficiency%20%26%20Interpretability-00D9FF?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/MSc-Konya%20Technical%20University-4169E1?style=for-the-badge&logo=googlescholar&logoColor=white" />
  <img src="https://img.shields.io/badge/arXiv-2606.21249-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" />
</p>

<p align="center">
  <a href="https://cengizhanbayram.github.io"><img src="https://img.shields.io/badge/Website-0A1929?style=for-the-badge&logo=githubpages&logoColor=00D9FF" /></a>
  <a href="https://arxiv.org/abs/2606.21249"><img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" /></a>
  <a href="https://www.linkedin.com/in/cengizhan-bayram-a66009223"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="mailto:cengizhanbayramtr@gmail.com"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" /></a>
</p>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

</div>

## 🎯 What I work on

```python
class Researcher:
    def __init__(self):
        self.name     = "Cengizhan Bayram"
        self.msc      = "Konya Technical University"
        self.role     = "AI/ML Engineer, Mergenova Yazılım"

        self.question = """
        When we decide how many bits a layer, a head or a channel deserves,
        we rely on proxy sensitivity statistics or search over compression
        profiles. Can we do it by what a component actually computes?
        """

        self.method   = ["causal ablation", "activation patching",
                         "attention-head profiling", "post-training quantization"]

    def two_halves_one_question(self):
        return ("find the heads that carry the computation",
                "spend bits and KV cache only on those")
```

<div align="center">
<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 📄 RESEARCH

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

</div>

### Does RoPE Prevent or Degrade Retrieval Heads?

<img src="https://img.shields.io/badge/arXiv-2606.21249-B31B1B?style=flat-square&logo=arxiv&logoColor=white" /> <img src="https://img.shields.io/badge/cs.LG%20%C2%B7%20cs.CL-4169E1?style=flat-square" /> <img src="https://img.shields.io/badge/single%20author-00D9FF?style=flat-square" />

*A Mechanistic Analysis Across Model Families*

Retrieval heads are **causally necessary** for long-context recall — and the causal axis is RoPE *frequency*, not norm-utility.

| Intervention | OLMo-2 | Qwen2.5 |
|---|---|---|
| **Baseline NIAH recall** | 1.00 | 1.00 |
| **Mask detected retrieval heads** | **0.00** | **0.58** |
| Mask same number of random heads | no effect | no effect |

A double dissociation across two attention families. Zeroing the lowest-frequency RoPE dimensions degrades recall *dose-dependently*.

[![Paper](https://img.shields.io/badge/📄_Paper-B31B1B?style=for-the-badge)](https://arxiv.org/abs/2606.21249)
[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/CengizhanBayram/Does-RoPE-Prevent-or-Degrade-Retrieval-Heads-A-Mechanistic-Analysis-Across-Model-Families)

---

### Retrieval Heads Survive Deployment

<img src="https://img.shields.io/badge/in%20preparation-FFD700?style=flat-square" /> <img src="https://img.shields.io/badge/18%20models%20%C2%B7%208%20families-00D9FF?style=flat-square" /> <img src="https://img.shields.io/badge/preregistered-00FF00?style=flat-square" />

*A training-free mechanistic profile and its inheritance through instruction tuning and 4-bit quantization*

**The finding:** all three 4-bit methods keep the same heads. Only the frequency signature separates them — and identity-based checks do not see this.

| 4-bit method | Identity Jaccard | Per-head Spearman | Freq. sign | **Freq. magnitude lost** |
|---|---|---|---|---|
| bitsandbytes NF4 | 0.838 | 0.940 | kept | **~3%** |
| AWQ | **0.971** | 0.933 | kept | **~9%** |
| GPTQ | 0.857 | 0.934 | kept | **~29%** |

Qwen-2.5-7B-Instruct vs fp16. AWQ is the most faithful; GPTQ keeps the heads but loses ten times more frequency-effect magnitude than NF4. **The circuit is inherited, not rebuilt.**

Every model concentrates retrieval in a few heads (Gini **0.88–0.97**), and ablating the top heads collapses recall in **15 of 18** models — with Mistral as a clean exception, where retrieval is distributed. Preregistered, with seed-paired and test–retest runs on five core models.

[![Code](https://img.shields.io/badge/Code_&_89_result_files-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/CengizhanBayram/retrieval-head-profile)

---

### Quantization Compensation in Turkish LLMs

<img src="https://img.shields.io/badge/peer--reviewed-228B22?style=flat-square" /> <img src="https://img.shields.io/badge/DergiPark-4169E1?style=flat-square" />

Post-training INT8/INT4 quantization of a Turkish LLM, measured on accuracy, latency **and** memory together — because a deployment decision needs all three at once.

[![Article](https://img.shields.io/badge/📄_Article-4169E1?style=for-the-badge)](TODO)

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 🛠️ ENGINEERING

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

</div>

<table>
<tr>
<td width="50%" valign="top">

### 🎙️ Turkish Orpheus TTS
<img src="https://img.shields.io/badge/⭐_OPEN_SOURCE-FFD700?style=for-the-badge" />

Turkish text-to-speech with voice cloning, released openly for the Turkish AI community.

**PyTorch · Transformers · audio pipelines**

[![Model](https://img.shields.io/badge/🤗_Model-FFD700?style=for-the-badge&logoColor=black)](TODO)

</td>
<td width="50%" valign="top">

### ⚖️ Legal LLM Chatbot
<img src="https://img.shields.io/badge/🏅_TEKNOFEST_FINALIST-DC143C?style=for-the-badge" />

RAG question answering over Turkish legal documents, with semantic search and re-ranking.

**FAISS · LangChain · re-ranking**

[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](TODO)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🤖 Real-Time Voice Assistant
<img src="https://img.shields.io/badge/⚡_STREAMING-00FF00?style=for-the-badge" />

End-to-end streaming voice pipeline: ASR → LLM → TTS, with retrieval for context.

**Whisper · FastAPI · WebSockets**

[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](TODO)

</td>
<td width="50%" valign="top">

### 🏥 Radiologist LLaMA
<img src="https://img.shields.io/badge/🩺_MEDICAL_AI-228B22?style=for-the-badge" />

LLaMA fine-tuned on radiology report data, released for medical AI research.

**LLaMA · domain fine-tuning**

[![Model](https://img.shields.io/badge/🤗_Model-FFD700?style=for-the-badge&logoColor=black)](TODO)

</td>
</tr>
</table>

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## ⚡ STACK

</div>

<div align="center">

**Research & interpretability**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=FFD43B)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-FFD21F?style=for-the-badge&logoColor=000)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

**Quantization & inference**

![GPTQModel](https://img.shields.io/badge/GPTQModel-00D9FF?style=for-the-badge)
![AWQ](https://img.shields.io/badge/AWQ-8B5CF6?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)

**Systems & serving**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![LangChain](https://img.shields.io/badge/🦜_LangChain-1C3C3C?style=for-the-badge)
![Whisper](https://img.shields.io/badge/Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)

</div>

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 📊 ACTIVITY

</div>

<div align="center">

<img width="49%" src="https://github-readme-stats.vercel.app/api?username=CengizhanBayram&show_icons=true&theme=radical&hide_border=true&bg_color=0D1117&title_color=00D9FF&icon_color=00D9FF&text_color=FFFFFF&count_private=true&include_all_commits=true" />
<img width="49%" src="https://github-readme-stats.vercel.app/api/top-langs/?username=CengizhanBayram&layout=compact&theme=radical&hide_border=true&bg_color=0D1117&title_color=00D9FF&text_color=FFFFFF&langs_count=8" />

<img width="98%" src="https://github-readme-activity-graph.vercel.app/graph?username=CengizhanBayram&theme=react-dark&hide_border=true&bg_color=0D1117&color=00D9FF&line=00D9FF&point=FFFFFF&area=true&custom_title=Contribution%20Activity" />

</div>

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 💼 EXPERIENCE

<table>
<tr>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/artificial-intelligence.png" width="46"/><br/>
<b>Mergenova Yazılım</b><br/>
<sub>AI/ML Engineer</sub><br/>
<sup>Dec 2025 – Present</sup>
</td>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/brain.png" width="46"/><br/>
<b>ENM Digital</b><br/>
<sub>AI Engineer</sub><br/>
<sup>Feb 2025 – Aug 2025</sup>
</td>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/security-shield-green.png" width="46"/><br/>
<b>Aselsan</b><br/>
<sub>R&D Intern</sub><br/>
<sup>Aug 2023 – Sep 2023</sup>
</td>
</tr>
</table>

<br/>

<img src="https://capsule-render.vercel.app/api?type=rounded&height=90&color=0:1e3a5f,100:4169E1&text=Audentes%20Fortuna%20Iuvat&fontSize=24&fontColor=D4AF37&animation=fadeIn" width="100%"/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a1929,100:4169E1&height=120&section=footer" width="100%"/>

</div>
