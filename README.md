<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=250&section=header&text=CENGIZHAN%20BAYRAM&fontSize=62&fontColor=fff&animation=fadeIn&fontAlignY=36&desc=LLM%20Efficiency%20and%20Mechanistic%20Interpretability&descSize=18&descAlignY=56" width="100%"/>

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&duration=3400&pause=1000&color=00D9FF&center=true&vCenter=true&multiline=true&repeat=true&width=900&height=130&lines=Making+language+models+cheaper+to+run;Understanding+what+breaks+when+you+compress+them;Audentes+Fortuna+Iuvat" alt="Typing SVG" /></a>

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="1000">

<p align="center">
  <img src="https://img.shields.io/badge/Research-LLM%20Efficiency%20%26%20Interpretability-00D9FF?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/MSc-Konya%20Technical%20University-4169E1?style=for-the-badge&logo=googlescholar&logoColor=white" />
  <img src="https://img.shields.io/badge/Location-Konya%2C%20Turkey-DC143C?style=for-the-badge&logo=googlemaps&logoColor=white" />
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.21249"><img src="https://img.shields.io/badge/arXiv-2606.21249-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" /></a>
  <a href="https://cengizhanbayram.github.io"><img src="https://img.shields.io/badge/Website-0A1929?style=for-the-badge&logo=githubpages&logoColor=00D9FF" /></a>
  <a href="https://www.linkedin.com/in/cengizhan-bayram-a66009223"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="https://medium.com/@cenghanbayram35"><img src="https://img.shields.io/badge/Medium-12100E?style=for-the-badge&logo=medium&logoColor=white" /></a>
  <a href="mailto:cengizhanbayramtr@gmail.com"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" /></a>
</p>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

</div>

## 🎯 WHO AM I?

```python
class Researcher:
    def __init__(self):
        self.name     = "Cengizhan Bayram"
        self.msc      = "Konya Technical University"
        self.focus    = "LLM efficiency + mechanistic interpretability"

        self.toolkit = {
            "interpretability": ["causal ablation", "activation patching",
                                 "attention-head profiling"],
            "compression":      ["GPTQ", "AWQ", "NF4", "mixed-precision"],
            "systems":          ["CUDA", "TensorRT-LLM", "ONNX", "KV cache"],
        }

    def the_question(self):
        return """
        When we decide how many bits a layer, a head or a channel deserves,
        we fall back on proxy sensitivity statistics or on search over
        compression profiles. Both treat the network as an undifferentiated
        pile of weights. Can we allocate precision by what a component
        actually computes - by the circuits we can identify and causally test?
        """

    def two_halves_one_question(self):
        return ("find the heads that carry the computation",
                "spend bits and KV cache only on those")

    def motto(self):
        return "Audentes Fortuna Iuvat - Fortune Favors the Bold"
```

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

<img src="https://capsule-render.vercel.app/api?type=soft&height=150&color=0:1e3a5f,100:0a1929&text=RESEARCH&fontSize=44&fontColor=D4AF37&animation=fadeIn&desc=Causal%20experiments%20on%20what%20compression%20actually%20breaks&descSize=16&descColor=B0C4DE" width="100%"/>

</div>

### Does RoPE Prevent or Degrade Retrieval Heads?

<img src="https://img.shields.io/badge/arXiv-2606.21249-B31B1B?style=flat-square&logo=arxiv&logoColor=white" /> <img src="https://img.shields.io/badge/cs.LG%20%7C%20cs.CL-4169E1?style=flat-square" /> <img src="https://img.shields.io/badge/single%20author-00D9FF?style=flat-square" />

*A Mechanistic Analysis Across Model Families*

Retrieval heads are **causally necessary** for long-context recall, and the causal axis turns out to be RoPE *frequency* rather than norm-utility.

| Intervention | OLMo-2 | Qwen2.5 |
|---|---|---|
| Baseline NIAH recall | 1.00 | 1.00 |
| **Mask detected retrieval heads** | **0.00** | **0.58** |
| Mask same number of random heads | no effect | no effect |

A double dissociation across two attention families. Zeroing the lowest-frequency RoPE dimensions degrades recall *dose-dependently*.

[![Paper](https://img.shields.io/badge/Read_the_paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.21249)
[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/CengizhanBayram/Does-RoPE-Prevent-or-Degrade-Retrieval-Heads-A-Mechanistic-Analysis-Across-Model-Families)

---

### Retrieval Heads Survive Deployment

<img src="https://img.shields.io/badge/in%20preparation-FFD700?style=flat-square" /> <img src="https://img.shields.io/badge/18%20models%20%7C%208%20families-00D9FF?style=flat-square" /> <img src="https://img.shields.io/badge/preregistered-00FF00?style=flat-square" />

*A training-free mechanistic profile and its inheritance through instruction tuning and 4-bit quantization*

**The finding:** all three 4-bit methods keep the same heads. Only the frequency signature separates them, and identity-based checks do not see it.

| 4-bit method | Identity Jaccard | Per-head Spearman | Freq. sign | **Freq. magnitude lost** |
|---|---|---|---|---|
| bitsandbytes NF4 | 0.838 | 0.940 | kept | **~3%** |
| AWQ | **0.971** | 0.933 | kept | **~9%** |
| GPTQ | 0.857 | 0.934 | kept | **~29%** |

Qwen-2.5-7B-Instruct against fp16. AWQ is the most faithful; GPTQ keeps the heads but loses ten times more frequency-effect magnitude than NF4. **The circuit is inherited, not rebuilt.**

Every model concentrates retrieval in a few heads (Gini **0.88 to 0.97**), and ablating the top heads collapses recall in **15 of 18** models, with Mistral as a clean exception where retrieval is distributed. Preregistered, with seed-paired and test-retest runs on five core models.

[![Code](https://img.shields.io/badge/Code_and_89_result_files-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/CengizhanBayram/retrieval-head-profile)

---

### Quantization Compensation in Turkish LLMs

<img src="https://img.shields.io/badge/peer--reviewed-228B22?style=flat-square" /> <img src="https://img.shields.io/badge/DergiPark-4169E1?style=flat-square" />

Post-training INT8/INT4 quantization of a Turkish LLM, measured on accuracy, latency **and** memory together, because a real deployment decision needs all three at once.

[![Article](https://img.shields.io/badge/Read_the_article-4169E1?style=for-the-badge)](TODO)

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

<img src="https://capsule-render.vercel.app/api?type=soft&height=150&color=0:0a1929,100:1e3a5f&text=ENGINEERING&fontSize=44&fontColor=D4AF37&animation=fadeIn&desc=Systems%20that%20ship%2C%20not%20just%20notebooks&descSize=16&descColor=B0C4DE" width="100%"/>

</div>

<table>
<tr>
<td width="50%" valign="top">

### 🎙️ Turkish Orpheus TTS
<img src="https://img.shields.io/badge/OPEN_SOURCE-FFD700?style=for-the-badge" />

Turkish text-to-speech with voice cloning, released openly for the Turkish AI community.

```yaml
Domain:     Turkish speech synthesis
Capability: voice cloning
Release:    open weights
```

**PyTorch - Transformers - audio pipelines**

[![Model](https://img.shields.io/badge/Hugging_Face-FFD21F?style=for-the-badge&logoColor=black)](TODO)

</td>
<td width="50%" valign="top">

### ⚖️ Legal LLM Chatbot
<img src="https://img.shields.io/badge/TEKNOFEST_FINALIST-DC143C?style=for-the-badge" />

Retrieval-augmented question answering over Turkish legal documents, with semantic search and re-ranking.

```yaml
Domain:     Turkish legal NLP
Capability: RAG over legal corpora
Result:     TEKNOFEST finalist
```

**FAISS - LangChain - re-ranking**

[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](TODO)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🤖 Real-Time Voice Assistant
<img src="https://img.shields.io/badge/STREAMING-00FF00?style=for-the-badge" />

End-to-end streaming voice pipeline: speech in, speech out, with retrieval for context.

```yaml
Pipeline:   ASR -> LLM -> TTS
Transport:  WebSockets, streaming
Capability: context-aware replies
```

**Whisper - FastAPI - WebSockets**

[![Code](https://img.shields.io/badge/Code-100000?style=for-the-badge&logo=github&logoColor=white)](TODO)

</td>
<td width="50%" valign="top">

### 🏥 Radiologist LLaMA
<img src="https://img.shields.io/badge/MEDICAL_AI-228B22?style=for-the-badge" />

LLaMA fine-tuned on radiology report data, released for the medical AI research community.

```yaml
Domain:     radiology reports
Method:     domain fine-tuning
Release:    open weights
```

**LLaMA - domain adaptation**

[![Model](https://img.shields.io/badge/Hugging_Face-FFD21F?style=for-the-badge&logoColor=black)](TODO)

</td>
</tr>
</table>

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## ⚡ TECH STACK & SKILLS

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

### 🧠 Research and interpretability

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=FFD43B)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-FFD21F?style=for-the-badge&logoColor=000)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

### ⚙️ Quantization and inference

![GPTQModel](https://img.shields.io/badge/GPTQModel-00D9FF?style=for-the-badge)
![AWQ](https://img.shields.io/badge/AWQ-8B5CF6?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT--LLM-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![NeMo](https://img.shields.io/badge/NVIDIA_NeMo-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

### 🤖 LLMs and agentic frameworks

![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging_Face-FFD21F?style=for-the-badge&logoColor=000)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-8B5CF6?style=for-the-badge)
![AutoGen](https://img.shields.io/badge/AutoGen-0078D4?style=for-the-badge&logo=microsoft&logoColor=white)
![CrewAI](https://img.shields.io/badge/CrewAI-FF6B6B?style=for-the-badge)
![LLaMA](https://img.shields.io/badge/LLaMA-0467DF?style=for-the-badge&logo=meta&logoColor=white)

### 🎙️ Speech AI and audio

![Whisper](https://img.shields.io/badge/Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)
![TTS](https://img.shields.io/badge/Text--to--Speech-FF6B6B?style=for-the-badge&logo=google&logoColor=white)
![Audio](https://img.shields.io/badge/Audio_Processing-1DB954?style=for-the-badge&logo=spotify&logoColor=white)

### 🗄️ Databases, cloud and serving

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-000000?style=for-the-badge)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Azure](https://img.shields.io/badge/Microsoft_Azure-0078D4?style=for-the-badge&logo=microsoft-azure&logoColor=white)
![GCP](https://img.shields.io/badge/Google_Cloud-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 📊 GITHUB STATISTICS

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

<img width="49%" src="https://github-readme-stats.vercel.app/api?username=CengizhanBayram&show_icons=true&theme=radical&hide_border=true&bg_color=0D1117&title_color=00D9FF&icon_color=00D9FF&text_color=FFFFFF&count_private=true&include_all_commits=true" />
<img width="49%" src="https://streak-stats.demolab.com?user=CengizhanBayram&theme=radical&hide_border=true&background=0D1117&stroke=00D9FF&ring=00D9FF&fire=FF6B6B&currStreakLabel=00D9FF" />

<img width="49%" src="https://github-readme-stats.vercel.app/api/top-langs/?username=CengizhanBayram&layout=compact&theme=radical&hide_border=true&bg_color=0D1117&title_color=00D9FF&text_color=FFFFFF&langs_count=8" />
<img width="49%" src="https://github-readme-activity-graph.vercel.app/graph?username=CengizhanBayram&theme=react-dark&hide_border=true&bg_color=0D1117&color=00D9FF&line=00D9FF&point=FFFFFF&area=true&custom_title=Contribution%20Activity" />

<img src="https://github-profile-trophy.vercel.app/?username=CengizhanBayram&theme=radical&no-frame=true&no-bg=true&margin-w=4&column=7" />

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 🎓 CERTIFICATIONS & ACHIEVEMENTS

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

[![Microsoft Azure Fundamentals](https://img.shields.io/badge/Microsoft-Azure_Fundamentals_(AZ--900)-0078D4?style=for-the-badge&logo=microsoft-azure&logoColor=white)](https://learn.microsoft.com/certifications/azure-fundamentals/)
[![Azure AI Fundamentals](https://img.shields.io/badge/Microsoft-Azure_AI_Fundamentals_(AI--900)-0078D4?style=for-the-badge&logo=microsoft-azure&logoColor=white)](https://learn.microsoft.com/certifications/azure-ai-fundamentals/)

[![LangChain](https://img.shields.io/badge/DeepLearning.AI-LangChain:_Chat_with_Your_Data-FF6F00?style=for-the-badge&logo=deeplearning.ai&logoColor=white)](https://www.deeplearning.ai/)
[![ML Bootcamp](https://img.shields.io/badge/Akbank_LAB-Machine_Learning_Bootcamp-00D9FF?style=for-the-badge&logo=python&logoColor=white)](https://www.akbank.com)

[![Computer Vision](https://img.shields.io/badge/Udemy-Computer_Vision_with_OpenCV4-A435F0?style=for-the-badge&logo=udemy&logoColor=white)](https://www.udemy.com)

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 💼 EXPERIENCE

<table>
<tr>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/artificial-intelligence.png" width="46"/><br/>
<b>Mergenova Yazılım</b><br/>
<sub>AI/ML Engineer</sub><br/>
<sup>Dec 2025 - TODO</sup>
</td>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/brain.png" width="46"/><br/>
<b>ENM Digital</b><br/>
<sub>AI Engineer</sub><br/>
<sup>Feb 2025 - Aug 2025</sup>
</td>
<td align="center" width="33%">
<img src="https://img.icons8.com/fluency/96/000000/security-shield-green.png" width="46"/><br/>
<b>Aselsan</b><br/>
<sub>R&D Intern</sub><br/>
<sup>Aug 2023 - Sep 2023</sup>
</td>
</tr>
</table>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 💭 CURRENT FOCUS

</div>

```yaml
Working on:
  - MSc thesis: mixed-precision bit allocation guided by component-level sensitivity
  - Retrieval-head circuits under instruction tuning and 4-bit quantization
  - KV cache: if only a few heads retrieve, those are the heads worth caching

Reading:
  - Mechanistic interpretability: circuits, activation patching, causal tracing
  - Quantization kernels: GPTQ, QuaRot, MARLIN, microscaling formats
  - Long-context: RoPE scaling, attention sinks, retrieval-head literature

Practice:
  - Preregistration, seed-paired runs, published result artifacts
  - Report what the data says, not what I hoped for
```

<div align="center">

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## 📬 LET'S CONNECT!

<img src="https://user-images.githubusercontent.com/74038190/212284100-561aa473-3905-4a80-b561-0d28506553ee.gif" width="900">

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect_with_me-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/cengizhan-bayram-a66009223)
[![Email](https://img.shields.io/badge/Email-Drop_a_message-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:cengizhanbayramtr@gmail.com)
[![Website](https://img.shields.io/badge/Website-Research_profile-0A1929?style=for-the-badge&logo=githubpages&logoColor=00D9FF)](https://cengizhanbayram.github.io)
[![Medium](https://img.shields.io/badge/Medium-Read_my_articles-12100E?style=for-the-badge&logo=medium&logoColor=white)](https://medium.com/@cenghanbayram35)

<br/>

**📧 cengizhanbayramtr@gmail.com** | **📍 Konya, Türkiye**

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

### 💬 Random Dev Quote

![](https://quotes-github-readme.vercel.app/api?type=horizontal&theme=radical)

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

### 🐍 Contribution Graph

![Snake animation](https://raw.githubusercontent.com/CengizhanBayram/CengizhanBayram/output/github-contribution-grid-snake-dark.svg)

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

---

<br/>

<img width="650" alt="" src="https://github.com/user-attachments/assets/c7ecd98b-e686-4c12-947d-5e083437e5e1" />

### ⚡ AUDENTES FORTUNA IUVAT ⚡
**Fortune Favors the Bold**

*In the spirit of ancient heroes who dared to challenge fate,*
*I forge ahead with courage and determination*

<br/>

### ⚔️ AMAT VICTORIA CURAM ⚔️
**Victory Loves Preparation**

*As Athena taught wisdom through preparation,*
*excellence emerges from relentless dedication and craft*

<br/>

### 🔥 PER ASPERA AD ASTRA 🔥
**Through Hardships to the Stars**

*Like the journey of Odysseus, every obstacle conquered*
*becomes a stepping stone to greatness beyond imagination*

<br/>

<img width="224" alt="" src="https://github.com/user-attachments/assets/d8cb4da5-5926-4dc7-b215-26ae14c30d9d" />

---

<img src="https://capsule-render.vercel.app/api?type=soft&height=160&color=0:1e3a5f,100:0a1929&text=ENGINEERING%20PHILOSOPHY&fontSize=40&fontColor=D4AF37&animation=fadeIn&desc=Building%20with%20Purpose%20and%20Precision&descSize=16&descColor=B0C4DE" width="100%"/>

<br/>

> *"The finest AI models are not mere mathematical marvels with perfect scores on distant benchmarks.*
> *They are **living tools** that solve **tangible problems**, serving humanity in production*
> *with **unwavering reliability**, **blazing speed**, and **elegant grace**."*

<br/>

**True engineering excellence lies not in complexity, but in creating systems that**
**stand the test of real-world demands and improve lives every single day.**

<br/>

### ⚡ MY SACRED MISSION ⚡

🚀 **Building the future, one model at a time**
🧠 **Pushing boundaries of what AI can achieve**
🌟 **Making advanced technology accessible and practical**

<br/>

---

<img src="https://capsule-render.vercel.app/api?type=soft&height=160&color=0:0a1929,100:1e3a5f&text=CURRENTLY%20FORGING&fontSize=45&fontColor=D4AF37&animation=fadeIn&desc=Where%20Innovation%20Meets%20Implementation&descSize=16&descColor=B0C4DE" width="100%"/>

<br/>

🎓 **MSc Researcher - Konya Technical University**
📍 **Konya, Türkiye 🇹🇷 - Ancient Iconium**
📧 **cengizhanbayramtr@gmail.com**
🌐 **Making large models small enough to actually run**

<br/>

<img src="https://capsule-render.vercel.app/api?type=rounded&height=100&color=0:1e3a5f,100:4169E1&text=Code%20with%20Passion%20-%20Build%20with%20Purpose&fontSize=22&fontColor=D4AF37&animation=fadeIn" width="100%"/>

<br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a1929,100:4169E1&height=120&section=footer" width="100%"/>

</div>
