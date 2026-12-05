# **X90 LABS — XN-MODEL RESEARCH MASTER PLAN 2027–2028**

Saya akan mengubah arah roadmap sebelumnya. Targetmu bukan lagi sekadar menguasai ML, DL, LLM, dan agent swarm, tetapi **membangun model AI dengan arsitektur yang kamu rancang sendiri, melatihnya dari random initialization, mengembangkan algoritma pembelajarannya, dan menghasilkan portofolio penelitian sebelum melanjutkan studi Master.**

Nama model utama:

# **XN-Model**

*An independent foundation model research initiative by X90 Labs.*

Visi penelitian yang saya usulkan:

> Developing resource-efficient, continuously learning, and collaborative artificial intelligence systems from first principles.

Ada tiga target yang harus dibedakan:

| Target            | Definisi                                                                              |
| ----------------- | ------------------------------------------------------------------------------------- |
| Own model         | Model dengan weight yang kamu latih sendiri dari awal                                 |
| Own architecture  | Struktur neural network yang kamu desain dan modifikasi sendiri                       |
| Original research | Kontribusi algoritmik yang terbukti memberikan manfaat dibandingkan metode sebelumnya |

XN-Model harus berkembang menuju ketiganya, bukan hanya menjadi Qwen atau Llama yang diganti nama setelah fine-tuning.

## **X90 Labs · 24-month research mission**

Research duration

# **24 bulan**

Desember 2026 – November 2028

Target biaya layanan

# **Rp0**

Local-first, open-source

Core model

# **XN**

Own architecture & weights

Research destination

# **Master's degree**

Research portfolio & publications

Saya menggunakan asumsi 15–20 jam riset per minggu sambil kuliah, dengan laptop Lenovo Ryzen 3 5300U sebagai perangkat utama.

**Free forever** di sini berarti seluruh eksperimen fundamental dapat berjalan tanpa ketergantungan API atau cloud berbayar. GPU gratis dan research grants berfungsi sebagai akselerator, bukan syarat agar penelitian bisa dilanjutkan. Biaya listrik, internet, perangkat, serta ketersediaan komputasi eksternal tetap tidak bisa dijamin nol selamanya.

# **2. X90 Labs — Long-term research architecture**

X90 Labs sebaiknya tidak berkembang menjadi sekadar kumpulan repository algoritma AI. Bangun sebagai sebuah ekosistem penelitian yang setiap komponennya mendukung pengembangan XN-Model.

## **X90 Labs Research Ecosystem**

| Research division | Tanggung jawab                                   |
| ----------------- | ------------------------------------------------ |
| XN-Math           | Mathematical computation dan optimization        |
| XN-ML             | Classical machine learning algorithms            |
| XN-Grad           | Automatic differentiation dan neural computation |
| XN-Tokenizer      | Tokenization dan vocabulary learning             |
| XN-Data           | Dataset processing, filtering, generation        |
| XN-Architecture   | Penelitian arsitektur neural network             |
| **XN-Model**      | Model bahasa dengan weight yang dilatih sendiri  |
| XN-Learn          | Fine-tuning, distillation, continual learning    |
| XN-RL             | Reinforcement learning algorithms                |
| XN-Agent          | Agent reasoning, planning, execution             |
| XN-Evolve         | Self-improving intelligence                      |
| XN-Swarm          | Collective learning dan multi-agent systems      |
| GRAPH             | Research management dan reproducible experiments |

Nama-nama modul selain X90 Labs, XN-Model, dan GRAPH merupakan usulan penamaan. Kamu tidak perlu membangun seluruhnya sebagai framework terpisah.

# **3. Research north star: apa yang ingin XN-Model pecahkan?**

Saya tidak menyarankan X90 Labs mencoba bersaing dengan OpenAI, Anthropic, atau Google dalam jumlah parameter.

Mereka memiliki keunggulan infrastruktur yang sangat besar.

Sebaliknya, X90 Labs dapat memiliki positioning penelitian tersendiri:

## **Resource-Efficient Adaptive Intelligence**

Fokus pada empat research pillars.

**Efficient Architecture**

Mengembangkan model yang memperoleh kemampuan lebih baik dengan parameter, memory, dan komputasi terbatas.

**Continual Learning**

Mengembangkan mekanisme model yang mampu beradaptasi terhadap pengalaman baru tanpa kehilangan kemampuan lama secara signifikan.

**Verified Intelligence**

Mengembangkan sistem pembelajaran berdasarkan outcome dan feedback yang dapat diverifikasi.

**Collective Intelligence**

Mengembangkan agent yang dapat belajar kapan harus berkolaborasi dan bagaimana membagikan pengetahuan.

Secara konseptual, objective penelitian jangka panjangmu:

\\[ \boxed{ \max\_{\theta,\mathcal A,G} \mathbb E[R] -\lambda C -\mu F -\beta M } \\]

Dengan:

| Variabel                | Makna                        |
| ----------------------- | ---------------------------- |
| \\(\theta\\)            | Model parameters             |
| \\(\mathcal A\\)        | Model dan agent architecture |
| \\(G\\)                 | Agent collaboration graph    |
| \\(R\\)                 | Task performance             |
| \\(C\\)                 | Computational cost           |
| \\(F\\)                 | Knowledge forgetting         |
| \\(M\\)                 | Memory consumption           |
| \\(\lambda,\mu,\beta\\) | Trade-off coefficients       |

Pertanyaan besarnya:

**How much intelligence can we develop under a fixed computational budget, and how can that intelligence continue to evolve?**

Ini bisa menjadi tema yang konsisten untuk skripsi, penelitian independen, dan penelitian Master.

# **4. XN-Model development strategy**

Kamu harus membangun XN-Model melalui beberapa generasi, bukan langsung membuat model besar dengan arsitektur baru yang belum teruji.

### **XN-Model generation roadmap**

**XN-0**

**Experimental Neural Language Model**

100K–1M parameters / configuration

Validasi tokenizer, autograd, language modeling, dan training loop.

**XN-1**

**Transformer Baseline**

1M–10M parameters / configuration

Model Transformer yang dibangun dan dilatih dari awal.

**XN-2**

**Original Architecture Prototype**

1M–10M parameters / configuration

Eksperimen arsitektur baru dengan pembanding XN-1.

**XN-3**

**Instruction & Decision Model**

5M–30M parameters / configuration

Instruction tuning, structured outputs, dan domain-specific reasoning.

**XN-Evolve**

**Continually Learning Model**

5M–30M parameters / configuration

Experience replay, adaptive learning, dan verified parameter updates.

**XN-Swarm**

**Collective Intelligence System**

Shared XN weights parameters / configuration

Banyak agent logis menggunakan model bersama dan collective memory.

Target pengembangan model, bukan model yang sudah tersedia. Skala berikutnya hanya dilanjutkan jika eksperimen sebelumnya berhasil dan anggaran komputasi memungkinkan.

Mengapa memulai dengan model kecil?

Penelitian **TinyStories** menunjukkan bahwa language model dengan kurang dari 10 juta parameter dapat menghasilkan cerita bahasa Inggris yang cukup koheren ketika dilatih pada distribusi data yang sesuai.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



Artinya, kamu tidak membutuhkan miliaran parameter hanya untuk mulai melakukan penelitian arsitektur language model.

Namun, keberhasilan pada TinyStories tidak berarti model tersebut mempunyai kemampuan bahasa umum setara ChatGPT. XN-Model generasi awal merupakan **research-scale language model**, bukan frontier LLM.

# **5. Merancang arsitektur XN sendiri**

Ini bagian terpenting dari keseluruhan roadmap.

Untuk mengembangkan arsitektur baru, kamu harus mempunyai baseline yang benar, mengetahui kelemahannya, merancang modifikasi matematis, lalu membuktikan kontribusinya.

## **5.1. XN-1 — Reference architecture**

Mulai dari Decoder-only Transformer standar.

Konfigurasi XN-1 yang dapat kamu gunakan untuk eksperimen pertama:

| Hyperparameter         | XN-1 Tiny | XN-1 Small |
| ---------------------- | --------- | ---------- |
| Vocabulary             | 4.096     | 8.192      |
| Hidden dimension       | 128       | 256        |
| Transformer layers     | 4         | 6          |
| Attention heads        | 4         | 4          |
| FFN dimension          | 256       | 512        |
| Initial context length | 128       | 256        |
| Normalization          | RMSNorm   | RMSNorm    |
| Activation             | SwiGLU    | SwiGLU     |
| Position encoding      | RoPE      | RoPE       |
| Weight tying           | Yes       | Yes        |
| Initialization         | Random    | Random     |
| Parameter count        | \~1,18M   | \~6,03M    |

Parameter count tersebut menggunakan full multi-head attention, bias-free linear projections, SwiGLU dengan tiga weight matrices, serta tied input/output embeddings.

## **5.2. Menghitung jumlah parameter XN-1**

Untuk embedding:

\\[ P\_{\text{embedding}}=Vd \\]

Untuk attention:

\\[ P\_{\text{attention}}=4d^2 \\]

Untuk SwiGLU FFN:

\\[ P\_{\text{FFN}}=3dd\_{\text{ff}} \\]

Sehingga estimasi total parameter:

\\[ \boxed{ P=Vd+ L(4d^2+3dd\_{\text{ff}}+2d)+d } \\]

## **XN-Architecture configurator**

Vocabulary size

2.048

4.096

8.192

16.384

Hidden dimension

64

128

256

512

Transformer layers

**4**



FFN expansion ratio

**2×**



Total model parameters

# **1.181M**

Token embedding

**524.288**

Attention layers

**262.144**

Feed-forward layers

**393.216**

Normalization

**1.152**

FP32 weight size

# **4.72 MB**

FP32 training parameter state

# **18.89 MB**

Training parameter state mencakup weight, gradient, dan dua Adam optimizer moments. Belum mencakup activation memory dan runtime overhead.

Untuk konfigurasi pertama, kamu bisa memiliki model dengan lebih dari satu juta parameter yang ukuran FP32 weights-nya bahkan kurang dari 5 MB.

Ini jauh lebih realistis daripada langsung melakukan pre-training model 1B pada laptopmu.

# **6. XN-2 — Original architecture research**

Setelah XN-1 berhasil, kamu mulai meneliti arsitektur sendiri.

Saya menyarankan satu arah penelitian utama:

## **XN Adaptive Memory Architecture**

Hipotesis awalnya adalah model kecil dapat menangani konteks yang lebih panjang menggunakan kombinasi local attention dan compact recurrent memory, tanpa selalu menyimpan atau memproses seluruh riwayat token.

## **Proposed XN Adaptive Memory Block**

Experimental architecture conceptIni merupakan kandidat arsitektur yang diusulkan untuk diteliti, bukan klaim novelty atau arsitektur yang telah divalidasi.

## **6.1. Mathematical formulation**

Misalkan sequence dibagi menjadi beberapa segment.

\\[ X=(X_1,X_2,\dots,X_B) \\]

Untuk segment ke-\\(b\\), local attention:

\\[ H_b= \operatorname{CausalLocalAttention}(X_b) \\]

Memory dari segment sebelumnya:

\\[ m\_{b-1}\in\mathbb R^{d_m} \\]

Memory diproyeksikan ke hidden dimension:

\\[ r_b=W_m m\_{b-1} \\]

Adaptive gate untuk token ke-\\(t\\):

\\[ g\_{b,t} = \sigma \left( W_g[h\_{b,t};r_b]+b_g \right) \\]

Gabungkan local context dengan compressed historical context:

\\[ \boxed{ z\_{b,t} = (1-g\_{b,t})\odot h\_{b,t} + g\_{b,t}\odot r_b } \\]

Setelah seluruh segment selesai diproses, perbarui memory:

\\[ s_b=\operatorname{Pool}(Z_b) \\]

\\[ m_b= \operatorname{GRUCell}(s_b,m\_{b-1}) \\]

Memory \\(m_b\\) hanya digunakan untuk segment berikutnya, sehingga tidak membocorkan informasi token masa depan pada causal language modeling.

Yang dapat diteliti:

- Bagaimana menentukan ukuran memory yang optimal?
- Apakah learned gate lebih baik daripada fixed fusion?
- Apakah model mampu mempertahankan informasi yang muncul pada awal sequence?
- Apakah recurrent memory mengurangi penggunaan RAM?
- Apakah representasi yang dikompresi menghilangkan informasi penting?

## **6.2. Computational complexity**

Full attention untuk sequence sepanjang \\(T\\):

\\[ C\_{\text{attention}} \in O(T^2d) \\]

Local attention dengan window \\(w\\):

\\[ C\_{\text{local}} \in O(Twd) \\]

### **Attention computational scaling**

Jumlah pasangan posisi token secara teoritis, window 128 token.

Full attentionLocal attention

05M10M15M20M128256512102420484096

Ilustrasi T² dibandingkan T×w. Tidak memasukkan causal-mask reductions, projection cost, FFN, memory update, atau overhead implementasi.

Kompleksitas attention yang lebih rendah tidak otomatis berarti model lebih cepat. Recurrent computation dapat mengurangi parallelism, sedangkan implementasi local attention yang menggunakan dense mask saja belum tentu memberikan penghematan komputasi.

Karena itu, XN harus diuji menggunakan latency dan memory benchmark nyata.

## **6.3. Apakah arsitektur ini benar-benar baru?**

Belum dapat diklaim baru. Ada beberapa penelitian yang telah mengeksplorasi recurrent memory, segment-level attention, dan alternatif Transformer.

| Existing research                                                                       | Relevansi terhadap XN                        |
| --------------------------------------------------------------------------------------- | -------------------------------------------- |
| [Transformer-XL](https://arxiv.org/abs/1901.02860?utm_source=chatgpt.com)               | Segment recurrence                           |
| [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881?utm_source=chatgpt.com) | Memory tokens dan long-range dependencies    |
| [Block-Recurrent Transformers](https://arxiv.org/abs/2203.07852?utm_source=chatgpt.com) | Block-level recurrent attention              |
| [Mamba](https://arxiv.org/abs/2312.00752?utm_source=chatgpt.com)                        | Efficient selective state-space architecture |

Penelitian tersebut sudah memberikan berbagai pendekatan untuk mengurangi keterbatasan konteks dan biaya attention.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+3



Novelty XN nantinya harus ditemukan melalui mekanisme spesifik yang berbeda dan terbukti secara eksperimental. Jangan menggabungkan Transformer dengan GRU kemudian langsung menyatakan telah menemukan arsitektur baru yang superior.

# **7. Dataset development — XN-Data**

Kamu juga perlu memiliki data pipeline sendiri.

## **Dataset roadmap**

| Dataset                      | Kegunaan                      |
| ---------------------------- | ----------------------------- |
| Procedural synthetic text    | Validasi tokenizer dan model  |
| TinyStories                  | Pre-training model kecil      |
| WikiText                     | Language modeling evaluation  |
| FineWeb-Edu subset           | Educational language modeling |
| Public-domain books          | Long-context modeling         |
| Mathematical generators      | Algorithmic reasoning         |
| Synthetic tool trajectories  | Agent training                |
| Verified experience dataset  | Continual learning            |
| Multi-agent environment data | Collective decision learning  |

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu?utm_source=chatgpt.com) tersedia dengan lisensi dataset ODC-By 1.0. Tetap periksa ketentuan dan hak yang berlaku atas konten sumber sebelum mendistribusikan ulang dataset.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

HuggingFaceFW/fineweb-edu at main



## **XN data scaling ladder**

| Experiment | Parameter | Training tokens | Target                             |
| ---------- | --------- | --------------- | ---------------------------------- |
| D0         | 100K–1M   | 100K–1M         | Debugging                          |
| D1         | 1,18M     | 1M–5M           | CPU pre-training pilot             |
| D2         | 1,18M     | 10M–30M         | Learning curve                     |
| D3         | 6,03M     | 10M–100M        | Architecture comparison            |
| D4         | 10M–30M   | 100M–500M       | Optional GPU research              |
| D5         | 30M–100M  | 500M+           | Stretch goal jika memperoleh grant |

Jumlah token di sini berarti training token yang diproses, bukan selalu token unik. Seluruh angka merupakan target eksperimen bertahap dan dapat dihentikan ketika anggaran komputasi tidak mencukupi.

# **8. Fully upgraded 24-month research roadmap**

Saya membagi dua tahun menjadi delapan research quarters. Setiap tiga bulan harus menghasilkan sesuatu yang dapat diuji atau dipublikasikan.

## **Two-year research timeline**

Beberapa jalur penelitian berjalan paralel. Matematika dan research methodology tetap digunakan pada semua fase.

## **YEAR 1 — Build the foundations and your own model**

### **Quarter 1 — Mathematical Intelligence & Machine Learning**

**Desember 2026 – Februari 2027**

| Bulan | Materi                                                    | Deliverable          |
| ----- | --------------------------------------------------------- | -------------------- |
| M01   | Linear algebra, matrix calculus, numerical computing      | XN-Math              |
| M02   | Probability, statistics, information theory, optimization | Optimization library |
| M03   | Supervised dan unsupervised learning                      | XN-ML                |

Materi wajib meliputi regression, classification, trees, ensemble learning, SVM, PCA, clustering, gradient descent, statistical evaluation, dan concept drift.

**Research experiment:** pengaruh jumlah data, regularization, dan distribution shift terhadap generalization.

**Exit criteria:** mampu menurunkan gradient secara matematis, mengimplementasikan algoritma utama dengan NumPy, serta memvalidasi hasilnya terhadap reference implementation.

### **Quarter 2 — Deep Learning from First Principles**

**Maret – Mei 2027**

| Bulan | Materi                                               | Deliverable           |
| ----- | ---------------------------------------------------- | --------------------- |
| M04   | Perceptron, MLP, computational graph, autodiff       | XN-Grad               |
| M05   | CNN, convolution backward, ResNet, transfer learning | XN-Vision experiments |
| M06   | RNN, LSTM, GRU, embeddings, sequence modeling        | XN-Sequence           |

Tambahkan pembelajaran Autoencoder, VAE, GNN, dan pengenalan diffusion sebagai materi eksplorasi, tetapi prioritaskan sequence modeling karena menjadi fondasi XN-Model.

**Research experiment:** bandingkan MLP, CNN, dan recurrent networks pada tugas yang sesuai, termasuk efisiensi komputasi serta training stability.

**Exit criteria:** mampu membangun neural network dengan forward dan backward implementation sendiri.

### **Quarter 3 — Build Your Own Language Model**

**Juni – Agustus 2027**

| Bulan | Materi                                         | Deliverable       |
| ----- | ---------------------------------------------- | ----------------- |
| M07   | NLP, Byte Pair Encoding, tokenizer training    | XN-Tokenizer v0.1 |
| M08   | Attention, RoPE, RMSNorm, SwiGLU               | XN-1 architecture |
| M09   | Pre-training, sampling, checkpoint, perplexity | XN-1 Base weights |

Target utama:

\\[ \theta\_{\text{random}} \overset{\text{Pre-training}}{\longrightarrow} \theta\_{\text{XN-1}} \\]

Ini menjadi milestone pertama yang sangat penting. Kamu berhasil memiliki language model dengan weight yang kamu latih sendiri.

**Research experiment:** pengaruh vocabulary size, hidden dimension, context length, dan jumlah token terhadap language modeling loss.

**Exit criteria:** training loss menurun, model dapat menghasilkan sequence secara autoregresif, checkpoint dapat dipulihkan, dan evaluasi held-out berfungsi.

### **Quarter 4 — Original Architecture Research**

**September – November 2027**

| Bulan | Materi                                     | Deliverable                         |
| ----- | ------------------------------------------ | ----------------------------------- |
| M10   | Scaling laws dan Transformer limitations   | Architecture literature review      |
| M11   | Local attention dan recurrent memory       | XN-2 prototype                      |
| M12   | Parameter-matched experiments dan ablation | XN-Architecture Technical Report v1 |

Eksperimen dilakukan dengan empat baseline awal.

| ID | Arsitektur                                         |
| -- | -------------------------------------------------- |
| A0 | Standard Transformer                               |
| A1 | Local attention Transformer                        |
| A2 | Local attention + recurrent memory                 |
| A3 | Local attention + recurrent memory + adaptive gate |

Gunakan tokenizer, training corpus, evaluasi, dan computational budget yang dapat dibandingkan.

**Exit criteria:** mengetahui apakah modifikasi arsitektur memberikan manfaat nyata. Jika tidak, dokumentasikan hasil negatif dan revisi hipotesis.

### **Expected Year 1 outcome**

Own mathematical and ML implementations

Own tokenizer and training pipeline

XN-1 model trained from scratch

XN-2 experimental architecture

One architecture technical report

## **YEAR 2 — Develop adaptive and collective intelligence**

### **Quarter 5 — Post-training and Reinforcement Learning**

**Desember 2027 – Februari 2028**

| Bulan | Materi                                    | Deliverable                  |
| ----- | ----------------------------------------- | ---------------------------- |
| M13   | Transfer learning, LoRA, QLoRA, SFT       | XN-Learn                     |
| M14   | MDP, Bellman, Q-learning, policy gradient | XN-RL                        |
| M15   | DPO, PPO, GRPO, knowledge distillation    | XN-Post-training experiments |

Pelajari secara matematis bagaimana model belajar dari instruksi, preference, dan verified rewards.

\\[ \mathcal L\_{\text{SFT}} = -\sum_t\log P\_\theta(y_t\mid x,y\_{\<t}) \\]

\\[ J(\theta)= \mathbb E\_{\pi\_\theta}[R(x,y)] \\]

Untuk model XN yang kecil, fokuskan post-training pada tugas domain-specific seperti tool selection, structured decisions, dan algorithmic reasoning. Jangan mengharapkan model beberapa juta parameter menjadi asisten umum.

### **Quarter 6 — Self-Evolving Intelligence**

**Maret – Mei 2028**

| Bulan | Materi                                      | Deliverable                       |
| ----- | ------------------------------------------- | --------------------------------- |
| M16   | Agent planning, tools, memory, verification | XN-Agent                          |
| M17   | Continual learning, replay, forgetting      | XN-Evolve                         |
| M18   | Adaptive parametric/nonparametric learning  | Self-improvement technical report |

Ini dapat dikembangkan dari penelitian skripsi yang sebelumnya kita diskusikan.

Tujuan:

\\[ \theta\_{t+1} = U(\theta_t,D_t) \\]

Dengan \\(D_t\\) berasal dari pengalaman yang telah diverifikasi.

Bandingkan model frozen, memory-based agent, continual fine-tuning, dan hybrid learning.

Untuk penelitian yang membutuhkan model lebih kompeten, kamu boleh menggunakan pretrained Qwen atau SmolLM sebagai reference baseline. Namun, checkpoint tersebut harus diberi nama dan provenance terpisah dari XN yang dilatih sendiri.

### **Quarter 7 — Swarm and Collective Intelligence**

**Juni – Agustus 2028**

| Bulan | Materi                                      | Deliverable                |
| ----- | ------------------------------------------- | -------------------------- |
| M19   | PSO, ACO, graph theory, cooperative systems | XN-Swarm simulator         |
| M20   | Markov Games, MARL, shared rewards          | Multi-agent RL experiments |
| M21   | LLM agent topology dan collective memory    | XN-Swarm prototype         |

Agent swarm harus menjadi perkembangan dari single-agent learning yang sudah terbukti.

\\[ G_t=(V_t,E_t) \\]

\\[ G\_{t+1}=U(G_t,e_t) \\]

Sistem dapat mengubah struktur kolaborasi berdasarkan pengalaman, tetapi setiap perubahan harus dapat dievaluasi.

**Research question:** apakah adaptive coordination dapat mencapai task success yang sama atau lebih tinggi dengan jumlah agent dan model calls yang lebih rendah?

### **Quarter 8 — Open Research Release & Master Preparation**

**September – November 2028**

| Bulan | Materi                                          | Deliverable                        |
| ----- | ----------------------------------------------- | ---------------------------------- |
| M22   | Final architecture comparison                   | XN-Model final research checkpoint |
| M23   | Reproducibility, ablation, statistical analysis | Research paper drafts              |
| M24   | Open-source release dan research portfolio      | X90 Labs Research Release 1.0      |

Pada akhir periode ini kamu ditargetkan mempunyai:

- Model architecture yang kamu implementasikan sendiri.
- Model checkpoint hasil pre-training.
- Technical report XN-Architecture.
- Continual learning research prototype.
- Multi-agent research prototype.
- Source code, evaluation dataset, training logs, dan reproducible experiment configurations.
- Minimal satu naskah penelitian yang siap ditinjau pembimbing.

Target pengajuan Master dan beasiswa sebaiknya dimulai lebih awal, bukan menunggu seluruh roadmap selesai.

# **9. Research paper roadmap**

Dalam dua tahun, target yang masuk akal adalah menghasilkan dua penelitian utama dan satu penelitian lanjutan jika resources memungkinkan.

Paper 01 · Model Architecture

**XN: Exploring Adaptive Memory Architectures for Resource-Constrained Language Models**

Fokus pada local attention, recurrent memory, computational efficiency, dan model kecil.

Target draft: bulan 12–15

Paper 02 · Continual Learning / Skripsi

**Learning When to Learn: Resource-Efficient Parametric and Non-Parametric Adaptation in Self-Evolving Agents**

Fokus pada verified experience, continual learning, dan adaptive learning allocation.

Target draft: bulan 9–18, sesuai jadwal skripsi

Paper 03 · Collective Intelligence — stretch goal

**Adaptive Collective Intelligence through Resource-Aware Self-Evolving Agent Networks**

Fokus pada adaptive agent topology, shared memory, dan collective learning.

Target draft: bulan 22–24 atau dilanjutkan saat Master

Judul tersebut masih bersifat sementara. Novelty, hasil positif, dan penerimaan publikasi tidak dapat dijamin sebelum eksperimen dilakukan.

# **10. Free Forever Infrastructure Strategy**

Ini perlu menjadi prinsip desain X90 Labs.

Jangan membangun penelitian yang berhenti ketika kredit GPU habis.

## **Compute independence hierarchy**

## **Layer 1 — Local-first research**

Seluruh komponen inti harus dapat dijalankan menggunakan CPU.

| Komponen                      | Software                                            |
| ----------------------------- | --------------------------------------------------- |
| Mathematics                   | NumPy, SciPy, SymPy                                 |
| Classical ML                  | Scikit-learn                                        |
| Deep Learning                 | PyTorch CPU                                         |
| Tokenization                  | Python, Rust, Hugging Face Tokenizers               |
| Neural network training       | Custom PyTorch trainer                              |
| Inference                     | Custom runtime, ONNX atau llama.cpp jika kompatibel |
| Database                      | SQLite                                              |
| Memory retrieval              | FTS5, BM25                                          |
| Experiment tracking           | JSONL, MLflow                                       |
| Distributed system simulation | Python multiprocessing                              |
| Research dashboard            | Streamlit                                           |
| Documentation                 | Markdown, MkDocs                                    |
| Scientific writing            | LaTeX, Zotero                                       |

Perlu diperhatikan bahwa arsitektur XN buatan sendiri belum tentu langsung didukung llama.cpp, Ollama, ONNX, atau vLLM. Untuk generasi awal, gunakan PyTorch inference runtime sendiri.

## **Layer 2 — Free GPU acceleration**

Gunakan platform yang sebelumnya kita bahas:

| Platform                   | Target penggunaan                      |
| -------------------------- | -------------------------------------- |
| Kaggle                     | Model pre-training dan evaluation      |
| Google Colab               | Debugging dan GPU experiments          |
| AMD Developer Cloud        | ROCm dan GPU architecture benchmarking |
| Lightning AI               | Remote training                        |
| Modal                      | Programmatic training jobs             |
| NVIDIA developer ecosystem | Reference inference dan profiling      |
| University GPU server      | Academic research jika tersedia        |

Jangan mengandalkan bahwa kuota gratis saat ini akan terus tersedia hingga 2028. Ajukan research grants ketika experiment pipeline sudah siap dan kamu mempunyai proposal yang jelas.

## **Layer 3 — Free publication and distribution**

| Platform         | Kegunaan                                     |
| ---------------- | -------------------------------------------- |
| GitHub           | Open-source research code                    |
| Hugging Face Hub | Model weights dan dataset                    |
| Zenodo           | Archived research artifacts dan DOI          |
| arXiv            | Preprint, sesuai persyaratan submission      |
| OpenReview       | Penelitian melalui venue yang menggunakannya |
| BeLearning       | Educational research notes                   |
| GRAPH            | Internal research experiment management      |

**Free forever bukan berarti unlimited compute.** Artinya kamu mempertahankan kemampuan untuk mengakses, memodifikasi, melatih, mengevaluasi, dan menjalankan sistem tanpa ketergantungan terhadap layanan yang wajib berbayar.

# **11. Bagaimana mengelola computational budget?**

Jangan langsung melatih model selama berhari-hari tanpa mengetahui throughput laptop.

Gunakan pendekatan:

\\[ T\_{\text{training}} = \frac{D\_{\text{processed}}} {S\_{\text{measured}}} \\]

Dengan \\(S\_{\text{measured}}\\) adalah training tokens per second yang benar-benar diukur.

## **XN Training Budget Planner**

Gunakan hasil benchmark training laptop, bukan inference tokens per second.

Token per training run

**5 juta**



Measured training throughput

**200 token/s**



Jumlah training runs

**3**



Waktu komputasi per hari

**4 jam**



Waktu satu training run

# **6.94**

Jam

Total waktu komputasi

# **20.83**

Jam

Hari eksperimen

# **5.2**

Berdasarkan alokasi harian

Total training tokens

# **15M**

Seluruh training runs

Throughput default hanya asumsi ilustratif. Belum termasuk validation, data processing, checkpoint saving, dan kegagalan eksperimen.

Strategi risetmu sebaiknya menggunakan progressive experimentation.

| Experiment tier | Tujuan                      | Batas awal yang diusulkan  |
| --------------- | --------------------------- | -------------------------- |
| T0              | Unit test dan tensor shape  | Detik                      |
| T1              | Forward/backward validation | Beberapa menit             |
| T2              | Overfit satu batch          | 5–15 menit                 |
| T3              | Tiny dataset training       | Maksimal 1 jam             |
| T4              | Architecture screening      | 1–4 jam per run            |
| T5              | Confirmatory experiment     | Berdasarkan hasil pilot    |
| T6              | GPU-assisted scaling        | Jika kuota gratis tersedia |

Dengan strategi ini, kamu tidak menghabiskan kuota GPU untuk memperbaiki kesalahan tensor shape, causal mask, atau loss function.

# **12. XN-Model evaluation framework**

Model tidak boleh dianggap berhasil hanya karena bisa menghasilkan teks.

Kamu membutuhkan beberapa kategori evaluasi.

| Evaluation dimension    | Metrik                                       |
| ----------------------- | -------------------------------------------- |
| Language modeling       | Cross-entropy, perplexity                    |
| Text quality            | Coherence, repetition, structured evaluation |
| Generalization          | Held-out loss                                |
| Tokenizer efficiency    | Bytes per token, bits per byte               |
| Architecture efficiency | Parameters, FLOPs, memory                    |
| Training efficiency     | Tokens/s, time to target loss                |
| Inference efficiency    | Latency, tokens/s, peak RAM                  |
| Long-context learning   | Associative recall, retrieval accuracy       |
| Reasoning               | Exact match, verified answer                 |
| Agent behavior          | Task success, invalid tool calls             |
| Continual learning      | Forgetting, forward/backward transfer        |
| Swarm behavior          | Communication cost, collective success       |

## **Architecture comparison**

### **XN Architecture Research Benchmark**

Contoh hasil hipotetis yang menunjukkan bagaimana penelitian akan dianalisis.

Standard TransformerLocal AttentionXN Adaptive Memory

1.82.73.64.55.41M5M10M20M30M

Y-axis: validation cross-entropy. Seluruh angka adalah simulasi, bukan hasil penelitian XN.

Untuk membuktikan efisiensi XN, lakukan dua jenis perbandingan:

- **Parameter-matched evaluation:** ukuran parameter relatif sama.
- **Compute-matched evaluation:** total computational budget relatif sama.

Gunakan tokenizer dan dataset yang sama untuk membandingkan perplexity. Jika tokenizer berbeda, pertimbangkan bits per byte pada corpus yang sama.

Lakukan ablation study, gunakan beberapa random seed, dan laporkan uncertainty. Mulai dengan satu seed untuk screening, kemudian ulangi konfigurasi paling menjanjikan dengan minimal tiga seed jika anggaran memungkinkan.

# **13. Research experiment registry**

X90 Labs harus mempunyai research experiment ledger seperti laboratorium profesional.

Contoh:

```
experiment_id: XN-ARCH-R001

research_question:
  Does gated recurrent memory improve long-context
  learning under a fixed computational budget?

hypothesis:
  Adaptive memory improves long-range retrieval
  without increasing peak inference memory.

model:
  architecture: xn-adaptive-memory
  parameter_target: 1180800
  tokenizer: xn-bpe-v001
  initialization: random

training:
  token_budget: 5000000
  context_length: 128
  batch_size: 4
  learning_rate: 0.0003
  random_seeds: [42, 123, 456]

baselines:
  - standard_transformer
  - local_attention
  - recurrent_memory_without_gate

evaluation:
  - validation_loss
  - associative_recall
  - peak_ram
  - training_tokens_per_second
  - inference_latency

budget:
  paid_compute_allowed: false
  local_cpu: true
  free_gpu_optional: true

artifacts:
  save_config: true
  save_checkpoint: true
  save_training_logs: true
  save_dataset_hash: true
```

Konfigurasi tersebut adalah template penelitian. Jumlah parameter aktual kandidat XN harus dihitung ulang karena penambahan recurrent memory dan fusion gate akan menambah parameter.

# **14. X90 Labs research codebase**

Daripada membuat banyak repository sejak awal, mulai dengan satu research monorepo.

```
X90-labs/
│
├── research-charter.md
├── research-roadmap.md
├── research-journal/
├── papers/
├── references/
│
├── xn/
│   ├── mathematics/
│   ├── machine_learning/
│   ├── autograd/
│   ├── neural_networks/
│   ├── optimization/
│   ├── tokenizer/
│   ├── data/
│   │
│   ├── models/
│   │   ├── xn0/
│   │   ├── xn1/
│   │   └── xn2/
│   │
│   ├── architectures/
│   │   ├── attention.py
│   │   ├── recurrent_memory.py
│   │   ├── adaptive_gate.py
│   │   ├── positional_encoding.py
│   │   └── normalization.py
│   │
│   ├── training/
│   │   ├── pretrain.py
│   │   ├── supervised.py
│   │   ├── lora.py
│   │   ├── continual.py
│   │   └── checkpoint.py
│   │
│   ├── reinforcement_learning/
│   ├── inference/
│   ├── agents/
│   ├── memory/
│   ├── evolution/
│   ├── swarm/
│   └── evaluation/
│
├── experiments/
│   ├── ml/
│   ├── deep_learning/
│   ├── pretraining/
│   ├── architecture/
│   ├── adaptation/
│   ├── continual_learning/
│   └── collective_intelligence/
│
├── configs/
├── datasets/
├── benchmarks/
├── checkpoints/
├── tests/
├── notebooks/
├── docs/
└── pyproject.toml
```

Checkpoint besar dan dataset tidak perlu dimasukkan langsung ke Git. Gunakan local artifact storage atau Hugging Face dengan versi dan hash yang tercatat.

# **15. Own model pre-training pipeline**

Pada akhirnya kamu harus memiliki sebuah training framework yang dapat digunakan untuk melakukan penelitian arsitektur.

```
from xn.tokenizer import XNTokenizerfrom xn.models import XNModelfrom xn.training import PreTrainerfrom xn.data import TokenDatasettokenizer = XNTokenizer(    vocab_size=4096)tokenizer.train("datasets/corpus.txt")dataset = TokenDataset(    tokenizer=tokenizer,    source="datasets/corpus.txt",    context_length=128)model = XNModel(    vocab_size=4096,    hidden_size=128,    num_layers=4,    num_heads=4,    intermediate_size=256)trainer = PreTrainer(    model=model,    dataset=dataset,    learning_rate=3e-4,    device="cpu",    max_tokens=1_000_000)trainer.train()trainer.save_checkpoint(
```

API tersebut merupakan target interface yang akan kamu implementasikan sendiri, bukan library XN yang sudah tersedia.

Setelah sistem selesai:

Di sini kamu memiliki model secara teknis: arsitektur, training implementation, tokenizer, dan weight hasil pembelajaranmu sendiri.

# **16. Integrasi XN dengan self-evolving agent**

Setelah XN-Model tersedia, kembangkan XN-Evolve.

Ada tiga jenis memory yang berbeda.

| Memory type          | Lokasi                      | Fungsi                                       |
| -------------------- | --------------------------- | -------------------------------------------- |
| Architectural memory | Hidden state neural network | Mempertahankan konteks dalam sequence        |
| Parametric memory    | Model weights dan adapters  | Pengetahuan yang dipelajari melalui training |
| External memory      | Database atau skill library | Pengalaman persisten lintas task             |

Ketiganya jangan disamakan.

Arsitektur recurrent memory tidak otomatis membuat model belajar dari pengalaman production secara permanen. Untuk itu, XN-Evolve harus mempunyai learning mechanism tersendiri.

### **XN Continual Intelligence Loop**

Self-improvement tidak boleh langsung mempromosikan checkpoint baru tanpa evaluasi. Versi kandidat perlu diuji, bisa ditolak, dan tersedia rollback. Agent juga tidak boleh memperluas tool permissions atau anggaran komputasinya sendiri.

# **17. Integrasi XN dengan agent swarm**

Kamu tidak membutuhkan sepuluh neural network yang berbeda untuk membuat sepuluh agent.

Gunakan satu shared XN model dengan beberapa logical agent.

### **XN-Swarm — Shared model architecture**

Agent dapat memiliki prompt, context, memory, dan role berbeda meskipun menggunakan model weight yang sama.

Ini memungkinkan penelitian multi-agent dengan RAM terbatas, meskipun jumlah inference calls dan latency masih dapat meningkat.

Untuk baseline swarm, gunakan independent deterministic verifier yang bukan sekadar LLM lain yang menilai apakah jawaban terlihat benar.

# **18. Research resources: kurikulum setara persiapan graduate study**

Berikut sumber yang paling saya rekomendasikan sebagai kurikulum utama.

| Research area                 | Sumber belajar gratis                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------------- |
| Linear Algebra                | [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/?utm_source=chatgpt.com) |
| Mathematical ML               | [Mathematics for Machine Learning](https://mml-book.github.io/?utm_source=chatgpt.com)            |
| Machine Learning              | [Stanford CS229](https://see.stanford.edu/Course/CS229?utm_source=chatgpt.com)                    |
| Statistical Learning          | [An Introduction to Statistical Learning](https://www.statlearning.com/?utm_source=chatgpt.com)   |
| Deep Learning                 | [Deep Learning Book](https://www.deeplearningbook.org/?utm_source=chatgpt.com)                    |
| Neural network implementation | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html?utm_source=chatgpt.com)     |
| Computer Vision               | [Stanford CS231n](https://cs231n.github.io/?utm_source=chatgpt.com)                               |
| NLP                           | [Stanford CS224n](https://web.stanford.edu/class/cs224n/?utm_source=chatgpt.com)                  |
| LLM from scratch              | [Stanford CS336](https://cs336.stanford.edu/?utm_source=chatgpt.com)                              |
| LLM implementation            | [llm.c](https://github.com/karpathy/llm.c?utm_source=chatgpt.com)                                 |
| Complete LLM pipeline         | [nanochat](https://github.com/karpathy/nanochat?utm_source=chatgpt.com)                           |
| Open model research           | [OLMo](https://allenai.org/olmo2?utm_source=chatgpt.com)                                          |
| Reinforcement Learning        | [Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)        |
| Deep RL                       | [OpenAI Spinning Up](https://spinningup.openai.com/?utm_source=chatgpt.com)                       |
| Multi-agent RL                | [PettingZoo](https://pettingzoo.farama.org/?utm_source=chatgpt.com)                               |

## **Tiga proyek yang wajib kamu pelajari secara mendalam**

**Stanford CS336 — Language Modeling from Scratch**

Mempelajari seluruh proses membangun language model, dari tokenizer, architecture, optimization, scaling, hingga data dan post-training. Jadikan ini kurikulum inti XN-Model.

Buka course&#x20;

[image](https://www.google.com/s2/favicons?domain=https://cs336.stanford.edu\&sz=32)

Language Modeling from Scratch



**llm.c dan nanochat**

Pelajari bagaimana implementasi LLM dibuat minimal dan dapat dipahami. llm.c menyediakan reference CPU implementation, sedangkan nanochat memiliki contoh menjalankan sebagian training pipeline pada CPU.

llm.c · nanochat CPU script&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



**OLMo — Ai2**

Jadikan sebagai referensi bagaimana sebuah research lab mendistribusikan model dengan data, code, training recipes, intermediate checkpoints, dan evaluasi terbuka.

Buka OLMo&#x20;

[image](https://www.google.com/s2/favicons?domain=https://allenai.org\&sz=32)

allenai.org



Khusus CS336, materi lengkapnya dapat dipelajari secara mandiri, tetapi beberapa assignment asli membutuhkan GPU. Untuk roadmap Rp0, lakukan scaled-down implementation.

# **19. Research schedule per minggu**

Dengan target dua tahun, kamu harus konsisten, bukan sekadar melakukan marathon belajar sesekali.

## **X90 Research Workload Planner**

Alokasi riset per minggu

**20 jam**



Mathematics and theory

**4.0 jam**

From-scratch implementation

**6.0 jam**

Paper study

**3.0 jam**

Controlled experiments

**5.0 jam**

Scientific writing

**2.0 jam**

Research hours per year

# **960**

Total research hours in 2 years

# **1.920**

Asumsi 48 minggu aktif per tahun.

Jadwal default:

| Hari   | Fokus                           | Durasi |
| ------ | ------------------------------- | ------ |
| Senin  | Mathematics                     | 2 jam  |
| Selasa | Algorithm implementation        | 3 jam  |
| Rabu   | Paper reading                   | 2 jam  |
| Kamis  | Model implementation            | 3 jam  |
| Jumat  | Theory dan literature synthesis | 3 jam  |
| Sabtu  | Experiments dan debugging       | 5 jam  |
| Minggu | Weekly report                   | 2 jam  |

Prioritaskan kualitas implementasi dan eksperimen, bukan hanya jumlah jam.

# **20. Persiapan Master dan research career**

Karena tujuanmu melanjutkan Master setelah S1, portofolio penelitian perlu disusun dengan standar akademik, bukan hanya software engineering.

### **Master's preparation track**

1. **Bulan 1–6 — Academic foundations**

   Perkuat matematika, statistik, algoritma, kemampuan membaca paper berbahasa Inggris, dan hubungan dengan calon dosen pembimbing.
2. **Bulan 7–12 — Evidence of research ability**

   Rilis XN-1, architecture experiments, technical report, dan preliminary thesis research.
3. **Bulan 13–18 — Research specialization**

   Fokuskan penelitian pada efficient language models, continual learning, dan self-evolving intelligence. Identifikasi universitas, research groups, calon supervisor, serta persyaratan beasiswa.
4. **Bulan 19–24 — Graduate applications**

   Siapkan research proposal, academic CV, statement of purpose, recommendation letters, sertifikasi bahasa jika diperlukan, dan publikasi atau preprint penelitian. Mulai pengajuan lebih awal apabila deadline program menuntutnya.

Bidang Master yang dapat kamu pertimbangkan:

- Artificial Intelligence.
- Computer Science.
- Machine Learning.
- Computational Science.
- Intelligent Systems.
- High-Performance Computing.
- Robotics and Autonomous Systems.

Arah penelitian utama yang paling konsisten dengan X90 Labs adalah **Efficient Machine Learning and Adaptive Intelligence**.

# **21. Research milestone tracker**

## **XN-Model 24-month master tracker**

**0/32**

0.0% research milestones completed

Q1 — Mathematics & Classical ML0/4 milestones

Matrix calculus dan numerical computing

Probability, statistics dan information theory

Regression, classification, clustering

XN-Math dan XN-ML research release

Q2 — Deep Learning0/4 milestones

Q3 — Own Language Model0/4 milestones

Q4 — Own Architecture0/4 milestones

Q5 — Post-training & RL0/4 milestones

Q6 — Self-Evolving Intelligence0/4 milestones

Q7 — Agent Swarm0/4 milestones

Q8 — Research Release0/4 milestones

&#x20;Export research progressExport ke research journal agar progres dapat disimpan secara persisten.

# **22. Rencana 30 hari pertama: mulai membangun X90 Labs sekarang**

Tidak perlu menunggu sampai menguasai seluruh matematika untuk mulai melakukan eksperimen.

| Hari  | Aktivitas                                     | Deliverable                     |
| ----- | --------------------------------------------- | ------------------------------- |
| 1–3   | Research repository dan hardware profiling    | Research environment            |
| 4–6   | Vector, matrix, tensor, matrix multiplication | Numerical notebook              |
| 7–9   | Derivatives, chain rule, gradient checking    | Gradient implementation         |
| 10–12 | Gradient descent, SGD dan Adam                | Optimizer library               |
| 13–15 | Probability, MLE, cross-entropy               | Mathematical notes              |
| 16–18 | Linear dan Logistic Regression                | XN-ML baseline                  |
| 19–21 | MLP dan manual backpropagation                | XN neural network               |
| 22–24 | Character-level language model                | XN-0 prototype                  |
| 25–27 | Mini next-token training dan sampling         | XN-0 checkpoint                 |
| 28–30 | Evaluasi, benchmark, dan dokumentasi          | X90 Monthly Research Report 001 |

## **Research experiment pertama**

Saya menyarankan membangun **XN-0 Character Language Model**.

Input:

```
artificial intelligence learns from data
```

Target pembelajarannya:

\\[ P(x\_{t+1}\mid x_1,\dots,x_t) \\]

Implementasikan tiga versi:

| Model                 | Tujuan                                        |
| --------------------- | --------------------------------------------- |
| Bigram language model | Memahami conditional probability              |
| MLP language model    | Memahami embedding dan context representation |
| Tiny RNN              | Memahami recurrent state                      |

Ketiganya dilatih dari random initialization menggunakan corpus kecil yang sama.

Bandingkan validation loss, jumlah parameter, training time, dan kualitas teks yang dihasilkan.

Dengan begitu, pada bulan pertama kamu sudah mulai memiliki model bahasa sendiri, meskipun sangat sederhana.

# **23. Target akhir sebelum mengambil Master**

## **X90 Labs — Research Release 1.0**

November 2028 · Target portofolio

Research experience

# **24 bulan**

Target learning hours

# **1.440–1.920**

Own language models

# **2–4**

Research-scale checkpoints

Original architecture

# **1**

Tested architecture candidate

Core paper reproductions

# **8–12**

Research paper drafts

# **1–3**

Algorithm implementations

# **30+**

Cloud spending target

# **Rp0**

**Primary scientific deliverables**

XN-Tokenizer

XN-1 pretrained language model

XN-2 experimental neural architecture

XN-Learn training framework

XN-Evolve continual learning system

XN-Swarm collective intelligence prototype

Open model weights and technical reports

Reproducible research portfolio

## **X90 Labs research manifesto**

Saya akan merumuskan visi laboratorium risetmu sebagai berikut.

# X90 RESEARCH LABS

**Independent Research in Artificial Intelligence and Computational Learning Systems**

## Mission

To understand intelligence from first principles and develop efficient, adaptive, and continuously learning artificial intelligence systems through open scientific research.

## Research Vision

X90 Labs investigates how computational systems can learn, reason, remember, adapt, and collaborate under constrained computational resources.

Rather than pursuing model scale alone, X90 Labs emphasizes mathematical understanding, architectural innovation, learning efficiency, verifiable improvement, and reproducible experimentation.

## Core Research Initiative

**XN-Model**

An independently developed language model research initiative exploring original neural architectures, efficient language modeling, continual learning, and collective intelligence.

## Research Principles

- Mathematics before abstraction.
- Understanding before implementation.
- Evidence before claims.
- Efficiency before unnecessary scale.
- Reproducibility before publication.
- Open research before proprietary dependency.
- Verified learning before autonomous evolution.

## Long-Term Commitment

Develop an open, accessible AI research ecosystem that enables independent researchers and students to study and build intelligent systems without requiring access to expensive proprietary infrastructure.

**Build intelligence. Understand intelligence. Evolve intelligence.**

Pada akhirnya, targetmu dalam dua tahun bukan membuat XN-Model sebesar GPT atau Claude. Target yang lebih bernilai adalah mampu menjelaskan **setiap bagian model XN yang kamu bangun, mulai dari persamaan matematis, representasi tensor, mekanisme forward dan backward propagation, hingga alasan arsitekturnya bekerja atau gagal.**

Ketika memasuki Master, kamu tidak lagi hanya membawa ketertarikan terhadap AI. Kamu membawa model yang dilatih sendiri, eksperimen arsitektur, hipotesis ilmiah, kode penelitian, serta arah riset yang sudah dikembangkan selama dua tahun.

**Arah utama X90 Labs:**

\\[ \boxed{ \text{Learning} \rightarrow \text{Reasoning} \rightarrow \text{Adaptation} \rightarrow \text{Evolution} \rightarrow \text{Collective Intelligence} } \\]

Jadikan XN-Model sebagai pusat seluruh perjalanan tersebut.&#x20;
