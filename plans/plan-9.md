# **X90 Research Labs — Transformer Normalization Research Blueprint**

**Research Program:** XN-Model Architecture Research\
**Research ID:** XN-R-001\
**Research Domain:** Deep Learning, Transformer Architecture, Numerical Optimization, Representation Learning\
**Research Type:** Mathematical, Experimental, Computational, Architecture Research\
**Development Approach:** From Scratch, Open Source, Reproducible Research\
**Infrastructure:** CPU-first, zero paid cloud dependency\
**Target Research Duration:** 12 minggu untuk penelitian utama, dengan pengembangan lanjutan hingga 6 bulan.

# **PART I — RESEARCH FOUNDATION**

## **1. Research title**

**Investigating Normalization Dynamics in Transformers: Gradient Propagation, Representation Geometry, Training Stability, and Computational Efficiency**

Judul alternatif apabila penelitian berhasil menghasilkan mekanisme normalisasi baru:

**Adaptive Centering and Scaling for Computationally Efficient Transformer Architectures**

Nama internal project:

```
X90 Research Labs
└── XN-Model Research Program
    └── XN-R-001
        └── Transformer Normalization Research
```

Penelitian ini dikembangkan dari materi Layer Normalization yang kamu lampirkan, khususnya mengenai geometric projection, forward propagation, Jacobian, backward propagation, Pre-LN, Post-LN, RMSNorm, dan ablation terhadap gamma serta beta.&#x20;

Pasted text(20261204-134335).txt



Scope penelitian akan diperluas dari sekadar implementasi LayerNorm menjadi investigasi terhadap **bagaimana mekanisme normalisasi memengaruhi perilaku Transformer secara keseluruhan**.

## **2. Executive research summary**

Tujuan penelitian ini bukan hanya menjawab pertanyaan seperti:

> Bagaimana cara menghitung Layer Normalization?

Melainkan menjawab pertanyaan yang lebih fundamental:

- Mengapa neural network membutuhkan normalisasi?
- Informasi apa yang sebenarnya dihilangkan oleh LayerNorm?
- Mengapa RMSNorm dapat bekerja tanpa mean centering?
- Bagaimana normalisasi memengaruhi ruang representasi multidimensi?
- Bagaimana posisi normalisasi memengaruhi propagasi gradien?
- Apakah seluruh Transformer block membutuhkan normalisasi yang sama?
- Apakah normalisasi dapat dibuat adaptif terhadap karakteristik token dan layer?
- Apakah Transformer dapat bekerja tanpa normalisasi statistik?
- Bisakah kita menemukan mekanisme alternatif yang lebih efisien tanpa mengorbankan kualitas model?

Hasil akhirnya diharapkan menjadi fondasi empiris untuk menentukan arsitektur normalization module yang akan digunakan pada XN-Model.

## **XN-R-001 Research Framework**

**Fundamental Mathematics**

Statistics · Linear Algebra · Calculus · Geometry

Representation Geometry

Information preservation

Optimization Dynamics

Gradient propagation

Numerical Stability

Activation distributions

Computational Efficiency

Latency and memory

**Controlled Transformer Experiments**

Baselines · Ablation · Stress testing · Scaling

**Experimental Normalization Design**

Mathematical hypothesis → implementation → verification

**XN-Model Architecture Decision**

Evidence-based architecture selection

**Open Research Publication**

Paper · Source code · Dataset protocol · Experimental results

## **3. Target research outputs**

01

**Mathematical research**

Derivasi forward, backward, Jacobian, dan sifat geometris.

02

**Normalization library**

Implementasi berbagai normalization module dari scratch.

03

**Experimental framework**

Pipeline eksperimen Transformer yang reproducible.

04

**Benchmark dataset**

Synthetic tasks dan character-level language modeling.

05

**Research findings**

Analisis stabilitas, gradien, geometri, serta efisiensi.

06

**Experimental architecture**

Kandidat normalization module untuk XN-Model.

07

**Technical report**

Dokumentasi metodologi, hasil, dan keterbatasan.

08

**Research paper**

Manuskrip ilmiah dengan data dan kode pendukung.

Tidak semua penelitian harus berakhir dengan arsitektur baru yang mengungguli baseline. Apabila hipotesis ditolak, hasil tersebut tetap dapat menjadi kontribusi penelitian apabila metodologi, analisis, dan pelaporannya kuat.

## **4. Research background**

### **4.1 Transformer sebagai sistem transformasi ruang multidimensi**

Pada dasarnya, Transformer melakukan serangkaian transformasi terhadap tensor:

\\[ X\in\mathbb R^{B\times T\times D} \\]

Setiap Transformer block mengubah representasi tersebut melalui fungsi:

\\[ X^{(l+1)}=F_l(X^{(l)};\theta_l) \\]

Untuk model yang mempunyai \\(L\\) layer:

\\[ X^{(L)} = F_L\circ F\_{L-1}\circ\cdots\circ F_1(X^{(0)}) \\]

Setiap transformasi dapat mengubah:

| Properti     | Perubahan yang mungkin terjadi           |
| ------------ | ---------------------------------------- |
| Magnitude    | Panjang vektor berubah                   |
| Direction    | Arah representasi berubah                |
| Distribution | Mean dan variance berubah                |
| Correlation  | Hubungan antardimensi berubah            |
| Rank         | Dimensi efektif representasi berubah     |
| Similarity   | Jarak antartoken berubah                 |
| Gradient     | Sensitivitas terhadap loss berubah       |
| Information  | Informasi diperkuat, diubah, atau hilang |

Normalisasi menjadi menarik karena berada di antara berbagai transformasi tersebut dan secara langsung mengubah sifat statistik serta geometris representasi.

### **4.2 Fundamental research problem**

LayerNorm melakukan operasi:

\\[ \operatorname{LN}(x) = \gamma\odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} +\beta \\]

Sedangkan RMSNorm:

\\[ \operatorname{RMSNorm}(x) = \gamma\odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}} \\]

Perbedaan matematisnya relatif kecil. Akan tetapi, penghilangan mean centering berpotensi mengubah:

- Informasi yang dipertahankan dalam representasi.
- Struktur Jacobian matrix.
- Arah propagasi gradient.
- Biaya komputasi.
- Interaksi dengan residual connection.
- Distribusi Query dan Key pada Attention.
- Kemampuan model ketika jumlah layer bertambah.

Pertanyaan fundamental penelitian ini adalah apakah kita bisa memahami hubungan tersebut secara sistematis, kemudian menggunakan hasilnya untuk merancang normalization module yang lebih tepat.

## **5. Literature review dan posisi penelitian**

Sebelum merancang normalization architecture sendiri, kamu perlu memahami penelitian yang sudah dilakukan. Hal ini penting agar X90 Labs tidak sekadar menemukan ulang metode yang sebenarnya sudah ada.

2015

**Batch Normalization**

Ioffe & Szegedy

Normalisasi aktivasi berdasarkan statistik batch.

2016

**Layer Normalization**

Ba, Kiros & Hinton

Normalisasi independen terhadap statistik batch.

2017

**Attention Is All You Need**

Vaswani et al.

Integrasi LayerNorm dan residual connection pada Transformer.

2019

**RMSNorm & AdaNorm**

Zhang & Sennrich; Xu et al.

Investigasi mean centering dan transformasi affine.

2020

**On Layer Normalization in the Transformer Architecture**

Xiong et al.

Analisis posisi normalization terhadap gradient propagation.

2022

**DeepNet / DeepNorm**

Wang et al.

Modifikasi residual connection dan initialization untuk Transformer sangat dalam.

2023

**Pre-RMSNorm & Pre-CRMSNorm**

Jiang et al.

Ekuivalensi matematis beberapa arsitektur Pre-LN dan Pre-RMSNorm.

2025

**Transformers without Normalization**

Zhu et al.

Penggantian normalization dengan Dynamic Tanh (DyT).

Beberapa temuan penting yang harus menjadi landasan penelitian:

- **RMSNorm (2019):** mempertanyakan kebutuhan mean centering dan memperkenalkan pula partial RMSNorm.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

  NeurIPS Proceedings

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

- **AdaNorm (2019):** menyelidiki transformasi affine dan mengusulkan fungsi adaptif sebagai alternatif gain dan bias.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

- **Pre-LN dan Post-LN (2020):** menunjukkan bahwa posisi LayerNorm memengaruhi distribusi gradien pada inisialisasi Transformer.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  Proceedings of Machine Learning Research

- **Pre-CRMSNorm (2023):** menunjukkan ekuivalensi aritmetika antara beberapa arsitektur Pre-LN dan Pre-RMSNorm melalui transformasi arsitektur tertentu. Ini bukan berarti sembarang LayerNorm dapat langsung diganti RMSNorm tanpa mengubah perilaku model.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

  NeurIPS Proceedings

- **Dynamic Tanh (2025):** menunjukkan bahwa dalam arsitektur dan konfigurasi yang diteliti, Transformer dapat dilatih dengan mengganti normalisasi statistik menggunakan operasi nonlinear element-wise.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv



## **6. Research gap**

Research gap berikut merupakan kandidat arah penelitian yang perlu divalidasi melalui literature review lanjutan, bukan klaim bahwa belum pernah ada peneliti yang mengerjakannya.

| ID   | Candidate research gap                      | Arah penelitian                                   |
| ---- | ------------------------------------------- | ------------------------------------------------- |
| RG01 | Hubungan centering dengan representasi      | Mengukur informasi yang dipertahankan atau hilang |
| RG02 | Hubungan Jacobian dengan kedalaman model    | Analisis gradient propagation                     |
| RG03 | Normalisasi seragam pada semua block        | Layer-specific normalization                      |
| RG04 | Normalisasi seragam pada Attention dan FFN  | Sublayer-specific normalization                   |
| RG05 | Centering bersifat aktif atau nonaktif      | Continuous centering coefficient                  |
| RG06 | Efisiensi pada perangkat terbatas           | CPU-first Transformer benchmark                   |
| RG07 | Stabilitas dalam kondisi distribusi ekstrem | Activation stress testing                         |
| RG08 | Perbedaan perilaku pada model kecil         | Small-scale controlled experiments                |

Fokus utama yang paling menarik untuk XN-R-001 adalah hubungan antara **mean centering, information preservation, gradient geometry, dan computational efficiency**.

Jangan langsung menjadikan efisiensi komputasi sebagai satu-satunya target. Penghematan beberapa operasi matematika tidak otomatis membuat keseluruhan Transformer jauh lebih cepat.

# **PART II — RESEARCH QUESTIONS AND HYPOTHESES**

## **7. Research questions**

| ID   | Research question                                                                        |
| ---- | ---------------------------------------------------------------------------------------- |
| RQ01 | Bagaimana LayerNorm dan RMSNorm mengubah geometri representasi token?                    |
| RQ02 | Bagaimana normalisasi memengaruhi propagasi gradien pada Transformer yang semakin dalam? |
| RQ03 | Bagaimana Pre-LN dan Post-LN memengaruhi convergence?                                    |
| RQ04 | Apakah mean centering selalu diperlukan?                                                 |
| RQ05 | Seberapa penting learnable gamma dan beta?                                               |
| RQ06 | Apakah normalisasi memengaruhi attention entropy dan distribusi logits?                  |
| RQ07 | Apakah metode normalisasi berbeda memiliki robustness berbeda terhadap outlier?          |
| RQ08 | Apakah normalisasi yang lebih sederhana memberikan keuntungan pada CPU?                  |
| RQ09 | Apakah centering dapat dibuat kontinu dan trainable?                                     |
| RQ10 | Apakah Attention dan FFN membutuhkan normalisasi yang berbeda?                           |
| RQ11 | Apakah normalisasi dapat diganti dengan mekanisme nonlinear element-wise?                |
| RQ12 | Mekanisme apa yang paling sesuai untuk arsitektur XN-Model berdasarkan bukti eksperimen? |

## **8. Research hypotheses**

| ID  | Hipotesis                                                                                                    | Indikator pengujian                |
| --- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------- |
| H01 | Pre-LN memberikan propagasi gradien yang lebih stabil dibandingkan Post-LN pada konfigurasi tertentu         | Gradient norm dan depth profile    |
| H02 | RMSNorm memiliki latency normalization lebih rendah daripada LayerNorm                                       | Forward/backward latency           |
| H03 | Mean centering menghilangkan informasi pada arah vektor konstan                                              | Projection dan reconstruction test |
| H04 | RMSNorm mempertahankan informasi arah tertentu yang dihilangkan LayerNorm                                    | Directional probing                |
| H05 | Gamma dan beta memengaruhi kualitas representasi yang dipelajari                                             | Affine ablation                    |
| H06 | Perbedaan antar-normalization method menjadi lebih terlihat ketika model semakin dalam                       | Depth scaling                      |
| H07 | Normalisasi memengaruhi distribusi attention logits dan entropy                                              | Attention statistics               |
| H08 | Partial centering dapat memberikan kompromi antara mean invariance dan information preservation              | Centering coefficient sweep        |
| H09 | Koefisien centering yang dipelajari dapat berbeda antar-layer                                                | Learned coefficient analysis       |
| H10 | Kombinasi normalization yang berbeda pada Attention dan FFN berpotensi mengungguli penggunaan metode seragam | Hybrid architecture ablation       |

H01–H10 merupakan hipotesis yang akan diuji. Jangan menulisnya sebagai kesimpulan sebelum mempunyai hasil eksperimen.

# **PART III — MATHEMATICAL RESEARCH FRAMEWORK**

## **9. Investigasi fundamental LayerNorm**

Definisikan sebuah token:

\\[ x\in\mathbb R^d \\]

Kemudian definisikan:

\\[ P=I-\frac{1}{d}\mathbf1\mathbf1^T \\]

LayerNorm sebelum affine transformation dapat dituliskan sebagai:

\\[ N\_{\text{LN}}(x) = \frac{Px}{\sqrt{\frac1d\\|Px\\|\_2^2+\epsilon}} \\]

Sedangkan RMSNorm:

\\[ N\_{\text{RMS}}(x) = \frac{x}{\sqrt{\frac1d\\|x\\|\_2^2+\epsilon}} \\]

Dari sini, kita dapat memisahkan normalisasi menjadi dua komponen fundamental:

\\[ \text{Normalization} = \text{Projection}+\text{Rescaling} \\]

LayerNorm melakukan keduanya, sedangkan RMSNorm tidak melakukan mean-centering projection.

## **10. Geometric research**

### **10.1 LayerNorm sebagai projection operator**

Projection matrix memenuhi:

\\[ P^2=P \\]

\\[ P^T=P \\]

\\[ P\mathbf1=0 \\]

\\[ \operatorname{rank}(P)=d-1 \\]

Artinya, satu arah dalam ruang representasi dihilangkan oleh proses centering.

Untuk \\(d=768\\), representasi hasil centering berada di hyperplane berdimensi 767.

Jika epsilon diabaikan dan input tidak konstan, normalisasi kemudian membatasi representasi pada hypersphere di dalam hyperplane tersebut.

Dimensi intrinsik manifold-nya adalah:

\\[ d-2 \\]

Sedangkan RMSNorm sebelum affine membatasi representasi pada hypersphere dengan dimensi intrinsik:

\\[ d-1 \\]

**Research question:** apakah arah representasi yang dihilangkan LayerNorm benar-benar redundan untuk task tertentu?

### **10.2 Decomposition of token representations**

Setiap vektor dapat diuraikan menjadi:

\\[ x=x_c+\mu\mathbf1 \\]

Dengan:

\\[ x_c=Px \\]

Dan:

\\[ x_c^T\mathbf1=0 \\]

Energi vektor kemudian dapat dipisahkan:

\\[ \\|x\\|\_2^2=\\|x_c\\|\_2^2+d\mu^2 \\]

Rasio energi pada arah mean:

\\[ \rho\_{\mu}(x) = \frac{d\mu^2}{\\|x\\|\_2^2+\epsilon} \\]

Metrik ini sangat menarik untuk penelitian.

Jika \\(\rho\_\mu\\) mendekati nol, energi yang berada pada arah mean relatif kecil. Jika mendekati satu, sebagian besar energi input berada pada arah mean.

### **Experiment playground: Mean information**

Menginvestigasi informasi yang dipertahankan oleh LayerNorm dan RMSNorm.

Mean shift

1.0

Centered component scale

1.0

Input vector\\(x=[2.00,-1.00,3.00,0.00]\\)

Proporsi energi pada arah mean

# **28.57%**

Mean component

Centered component

LayerNorm output (before affine)\\([0.632,-1.265,1.265,-0.632]\\)RMSNorm output (gamma = 1)\\([1.069,-0.535,1.604,0.000]\\)

LayerNorm

RMSNorm

Coba geser mean shift tanpa mengubah centered component scale.

LayerNorm memberikan output yang sama, sedangkan RMSNorm berubah. Eksperimen tersebut menjadi titik awal untuk menginvestigasi apakah informasi mean memiliki kegunaan pada hidden representations.

Namun, informasi yang hilang pada satu normalization module belum tentu hilang dari keseluruhan Transformer, terutama karena residual connection pada Pre-LN.

## **11. Jacobian dan gradient research**

Definisikan:

\\[ z=\frac{x-\mu}{s} \\]

\\[ s=\sqrt{\sigma^2+\epsilon} \\]

Jacobian LayerNorm sebelum affine:

\\[ J\_{\text{LN}} = \frac1s \left( I-\frac{\mathbf1\mathbf1^T}{d} -\frac{zz^T}{d} \right) \\]

Sedangkan Jacobian RMSNorm sebelum affine:

\\[ J\_{\text{RMS}} = \frac1r \left( I-\frac{zz^T}{d} \right) \\]

Dengan:

\\[ r=\sqrt{\frac1d\\|x\\|\_2^2+\epsilon} \\]

### **11.1 Eigenvalue analysis**

Untuk LayerNorm, dengan input nonkonstan dan tanpa affine:

| Arah vektor                      | Eigenvalue Jacobian |
| -------------------------------- | ------------------- |
| Arah mean \\(\mathbf1\\)         | 0                   |
| Arah centered input \\(x_c\\)    | \\(\epsilon/s^3\\)  |
| Arah ortogonal terhadap keduanya | \\(1/s\\)           |

Untuk RMSNorm dengan input nonzero:

| Arah vektor                   | Eigenvalue Jacobian |
| ----------------------------- | ------------------- |
| Arah radial input \\(x\\)     | \\(\epsilon/r^3\\)  |
| Arah ortogonal terhadap input | \\(1/r\\)           |

Ini memberi insight yang jauh lebih dalam dibandingkan sekadar melihat variance.

LayerNorm memiliki arah gradien yang secara matematis dihilangkan, serta arah radial yang dapat sangat ditekan. RMSNorm mempunyai struktur berbeda karena tidak menghilangkan arah mean secara eksplisit.

### **11.2 Jacobian metrics**

| Metric                     | Tujuan                                          |
| -------------------------- | ----------------------------------------------- |
| Jacobian rank              | Mengetahui dimensi transformasi lokal           |
| Singular values            | Mengukur penguatan atau pelemahan arah tertentu |
| Spectral norm              | Mengukur sensitivitas lokal maksimum            |
| Frobenius norm             | Mengukur sensitivitas agregat                   |
| Effective rank             | Mengukur distribusi dimensi efektif             |
| Effective condition number | Mengukur conditioning pada subspace nonzero     |

Spectral norm:

\\[ \\|J\\|\_2=\sigma\_{\max}(J) \\]

Condition number standar:

\\[ \kappa(J)=\frac{\sigma\_{\max}(J)}{\sigma\_{\min}(J)} \\]

Karena LayerNorm memiliki singular direction, condition number standar dapat menjadi tak hingga. Oleh karena itu, penelitian juga perlu melaporkan effective condition number berdasarkan singular value nonzero menggunakan threshold yang didefinisikan sebelumnya.

### **11.3 Target experiments**

Gunakan dimensi:

\\[ d\in\\{4,8,16,32,64,128,256\\} \\]

Untuk setiap dimensi, lakukan analisis terhadap input dengan distribusi berbeda:

| Distribution          | Tujuan                    |
| --------------------- | ------------------------- |
| Gaussian              | Baseline                  |
| Uniform               | Distribusi terbatas       |
| Laplace               | Heavy-tailed distribution |
| Student-t             | Extreme values            |
| Sparse vector         | Banyak komponen nol       |
| Constant vector       | Zero variance             |
| Shifted Gaussian      | Investigasi mean          |
| High-magnitude vector | Scale robustness          |
| Near-constant vector  | Numerical sensitivity     |

Analisis awal dapat diselesaikan tanpa training neural network, sehingga sangat ringan untuk perangkat CPU.

# **PART IV — EXPERIMENTAL SYSTEM ARCHITECTURE**

## **12. Arsitektur XN-NormBench**

Bangun sebuah framework eksperimen internal bernama **XN-NormBench**.

Framework ini bertugas menguji berbagai metode normalisasi tanpa harus menulis ulang model Transformer untuk setiap eksperimen.

**Experiment Configuration**

YAML · Seed · Architecture · Hyperparameters

Dataset EngineText & synthetic data

Tokenizer EngineCharacter · Byte · BPE

XN Experimental Transformer

Token & positional embeddings

Configurable normalization registry

Identity

LayerNorm

RMSNorm

DyT

Partial RMS

Experimental

Attention

FFN

Residual stream & LM head

Training Engine

Gradient Profiler

Activation Profiler

Geometry Analyzer

CPU Benchmark

Evaluation Engine

**Experiment Artifact Store**

Metrics · Checkpoints · Logs · Plots · Manifests

**Statistical Analysis & Research Report**

## **13. Research tech stack**

| Layer                   | Technology                                 |
| ----------------------- | ------------------------------------------ |
| Programming language    | Python                                     |
| Mathematical computing  | NumPy, SciPy                               |
| Deep learning           | PyTorch CPU                                |
| Mathematical derivation | SymPy, LaTeX                               |
| Statistical analysis    | SciPy, pandas                              |
| Data storage            | CSV, JSONL, Parquet                        |
| Configuration           | YAML                                       |
| Experiment tracking     | Local TensorBoard, JSONL                   |
| Visualization           | Matplotlib                                 |
| Testing                 | pytest                                     |
| CPU profiling           | torch.profiler, torch.utils.benchmark      |
| RAM monitoring          | psutil                                     |
| Version control         | Git                                        |
| Research notebook       | Jupyter Notebook                           |
| Documentation           | Markdown, MkDocs                           |
| Publication             | LaTeX, GitHub, Zenodo, preprint repository |

Tidak membutuhkan API LLM berbayar, cloud GPU, VPS, MongoDB, maupun backend server untuk menyelesaikan eksperimen utama.

## **14. Directory and repository architecture**

```
xn-normalization-research/
│
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── pyproject.toml
├── requirements.lock
│
├── research/
│   ├── research-proposal.md
│   ├── research-questions.md
│   ├── hypotheses.md
│   ├── literature-review.md
│   ├── mathematical-derivations.md
│   ├── experimental-protocol.md
│   ├── decision-log.md
│   └── limitations.md
│
├── configs/
│   ├── models/
│   │   ├── xn_micro.yaml
│   │   ├── xn_tiny.yaml
│   │   └── xn_deep.yaml
│   ├── datasets/
│   ├── normalization/
│   ├── experiments/
│   └── sweeps/
│
├── src/
│   └── xn_normbench/
│       ├── normalization/
│       │   ├── base.py
│       │   ├── identity.py
│       │   ├── layer_norm.py
│       │   ├── rms_norm.py
│       │   ├── partial_rms_norm.py
│       │   ├── dynamic_tanh.py
│       │   ├── adaptive_centering.py
│       │   ├── custom_backward.py
│       │   └── registry.py
│       │
│       ├── model/
│       │   ├── embedding.py
│       │   ├── positional_encoding.py
│       │   ├── attention.py
│       │   ├── feed_forward.py
│       │   ├── residual.py
│       │   ├── transformer_block.py
│       │   └── language_model.py
│       │
│       ├── data/
│       │   ├── tokenizer.py
│       │   ├── text_dataset.py
│       │   ├── synthetic_dataset.py
│       │   └── data_loader.py
│       │
│       ├── training/
│       │   ├── trainer.py
│       │   ├── optimizer.py
│       │   ├── scheduler.py
│       │   └── checkpoint.py
│       │
│       ├── instrumentation/
│       │   ├── gradient_hooks.py
│       │   ├── activation_hooks.py
│       │   ├── attention_profiler.py
│       │   └── memory_profiler.py
│       │
│       ├── evaluation/
│       │   ├── language_modeling.py
│       │   ├── representation.py
│       │   ├── stability.py
│       │   └── robustness.py
│       │
│       └── analysis/
│           ├── jacobian.py
│           ├── eigenspectrum.py
│           ├── effective_rank.py
│           ├── statistics.py
│           └── visualization.py
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── manifests/
│
├── notebooks/
│   ├── 01_layernorm_mathematics.ipynb
│   ├── 02_forward_backward.ipynb
│   ├── 03_geometry.ipynb
│   ├── 04_jacobian.ipynb
│   ├── 05_gradient_flow.ipynb
│   └── 06_experiment_analysis.ipynb
│
├── experiments/
│   ├── fundamental/
│   ├── baseline/
│   ├── depth_scaling/
│   ├── affine_ablation/
│   ├── centering_ablation/
│   ├── robustness/
│   ├── efficiency/
│   └── novel_architecture/
│
├── tests/
│   ├── test_forward.py
│   ├── test_backward.py
│   ├── test_jacobian.py
│   ├── test_invariance.py
│   ├── test_causal_mask.py
│   ├── test_data_leakage.py
│   ├── test_training.py
│   └── test_reproducibility.py
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── run_experiment.py
│   ├── run_sweep.py
│   ├── benchmark.py
│   └── generate_report.py
│
├── results/
│   ├── runs/
│   ├── aggregated/
│   ├── figures/
│   └── tables/
│
└── papers/
    ├── main.tex
    ├── references.bib
    ├── figures/
    └── supplementary/
```

## **15. Baseline Transformer architecture**

Untuk mendapatkan eksperimen yang memungkinkan dijalankan di laptop Lenovo IdeaPad Slim 3 dengan Ryzen 3 5300U, kita tidak akan menggunakan model miliaran parameter.

Mulai dari tiga konfigurasi model kecil.

| Configuration       | XN-Micro     | XN-Tiny      | XN-Deep      |
| ------------------- | ------------ | ------------ | ------------ |
| Architecture        | Decoder-only | Decoder-only | Decoder-only |
| Hidden dimension    | 64           | 64           | 64           |
| Attention heads     | 4            | 4            | 4            |
| Head dimension      | 16           | 16           | 16           |
| FFN dimension       | 256          | 256          | 256          |
| Transformer blocks  | 2            | 4            | 8            |
| Context length      | 64           | 64           | 64           |
| Batch size          | 8            | 8            | 8            |
| Tokenizer           | Character    | Character    | Character    |
| Data type           | FP32         | FP32         | FP32         |
| Activation function | GELU         | GELU         | GELU         |
| Attention           | Causal MHA   | Causal MHA   | Causal MHA   |
| Position embedding  | Learned      | Learned      | Learned      |

Dengan menjaga hidden dimension tetap sama, pengaruh kedalaman model dapat dipelajari tanpa sekaligus mengubah lebar model.

### **Estimated model parameters**

XN-Micro · 2 blocks

107,200

XN-Tiny · 4 blocks

206,016

XN-Deep · 8 blocks

403,648

Perhitungan ilustratif dengan vocabulary 65, tied input/output embeddings, linear projections tanpa bias, dua LayerNorm per block, dan satu final LayerNorm.

Model dengan ratusan ribu parameter sudah cukup untuk mempelajari dinamika normalisasi secara awal. Model tersebut belum cukup untuk menarik kesimpulan universal mengenai LLM modern berukuran miliaran parameter.

# **PART V — EXPERIMENTAL DESIGN**

## **16. Experimental variables**

Supaya hasil penelitian dapat dipertanggungjawabkan, setiap eksperimen harus membedakan independent variables, dependent variables, dan controlled variables.

### **16.1 Independent variables**

| Variable                | Experimental values                   |
| ----------------------- | ------------------------------------- |
| Normalization type      | Identity, LayerNorm, RMSNorm, DyT     |
| Normalization placement | Pre, Post, Hybrid                     |
| Transformer depth       | 2, 4, 8, opsional 16                  |
| Hidden dimension        | 64, 128, opsional 256                 |
| Centering coefficient   | 0, 0.25, 0.5, 0.75, 1                 |
| Learnable gamma         | Enabled, Disabled                     |
| Learnable beta          | Enabled, Disabled                     |
| Learning rate           | 1e-4, 3e-4, 1e-3                      |
| Epsilon                 | 1e-3, 1e-5, 1e-8                      |
| Residual scaling        | Fixed atau experimental               |
| Input distribution      | Normal, shifted, sparse, heavy-tailed |

### **16.2 Dependent variables**

| Category            | Measurements                           |
| ------------------- | -------------------------------------- |
| Prediction quality  | Validation loss, test loss, perplexity |
| Convergence         | Loss trajectory, steps to target       |
| Numerical stability | NaN, Inf, failed runs                  |
| Gradient            | Norm, variance, layerwise ratio        |
| Representation      | Effective rank, cosine similarity      |
| Activation          | Mean, variance, RMS, kurtosis          |
| Attention           | Logit magnitude, entropy               |
| Efficiency          | Latency, throughput, peak RAM          |
| Robustness          | Performance under input perturbation   |

### **16.3 Controlled variables**

Variabel yang harus sama pada setiap matched experiment meliputi dataset split, tokenizer, batch size, context length, optimizer, model initialization, urutan training sample, learning rate scheduler, jumlah training tokens, causal mask, hardware, dan precision.

Jika kamu mengganti normalization sekaligus mengganti activation function dari GELU menjadi SwiGLU, misalnya, kamu tidak bisa mengetahui secara meyakinkan komponen mana yang menyebabkan perubahan performa.

## **17. Experiment master plan**

Penelitian dibagi menjadi 15 kelompok eksperimen. Tidak seluruh eksperimen harus langsung dilakukan training penuh.

1

**Stage A — Mathematical foundation**

EX01–EX04 · Forward, backward, geometry, Jacobian.

2

**Stage B — Controlled baseline**

EX05–EX08 · Normalization, placement, depth, affine.

3

**Stage C — Mechanistic investigation**

EX09–EX12 · Centering, stress test, attention, efficiency.

4

**Stage D — Architecture exploration**

EX13–EX14 · Adaptive centering dan hybrid normalization.

5

**Stage E — Scientific validation**

EX15 · Reproduction, statistics, independent confirmation.

# **EX01 — Forward computation correctness**

**Tujuan:** memastikan seluruh normalization implementation benar secara matematis sebelum digunakan dalam training.

Metode yang diuji:

\\[ \begin{aligned} N_0(x)&=x\\\ N_1(x)&=\operatorname{LayerNorm}(x)\\\ N_2(x)&=\operatorname{RMSNorm}(x)\\\ N_3(x)&=\frac{x}{\\|x\\|\_2+\epsilon}\\\ N_4(x)&=\gamma\odot\tanh(\alpha x)+\beta \end{aligned} \\]

Metode terakhir adalah Dynamic Tanh yang digunakan sebagai baseline eksternal, bukan penemuan baru X90 Labs.

### **Test scenarios**

| ID  | Input                      | Expected behavior                         |
| --- | -------------------------- | ----------------------------------------- |
| F01 | [2, −1, 3, 0]              | Sesuai perhitungan manual                 |
| F02 | [5, 5, 5, 5]               | LayerNorm sebelum affine menghasilkan nol |
| F03 | [0, 0, 0, 0]               | Output finite dengan epsilon positif      |
| F04 | [1000, −1000, 0, 2]        | Tidak menghasilkan NaN pada FP32          |
| F05 | Random [2, 8, 64]          | Shape output sama                         |
| F06 | Random [8, 64, 128]        | Broadcasting benar                        |
| F07 | Non-contiguous tensor      | Hasil numerik tetap benar                 |
| F08 | Gamma dan beta non-default | Affine transformation benar               |

Validation metrics:

\\[ E\_{\max}=\max_i|y_i-y_i^{ref}| \\]

\\[ E\_{\text{mean}}=\frac1n\sum_i|y_i-y_i^{ref}| \\]

Acceptance criteria awal: hasil finite untuk input finite yang berada dalam rentang pengujian, shape benar, serta perbandingan custom dan reference implementation memenuhi toleransi FP32 `atol=1e-6, rtol=1e-5` pada input dengan skala normal.

Untuk input ekstrem, gunakan toleransi yang sesuai dengan precision serta laporkan error secara terpisah.

**Deliverable:** normalization library yang lulus unit test.

# **EX02 — Backward propagation correctness**

**Tujuan:** memvalidasi custom backward implementation.

Bandingkan empat metode:

| Method | Description              |
| ------ | ------------------------ |
| B01    | Mathematical derivative  |
| B02    | Finite difference        |
| B03    | PyTorch autograd         |
| B04    | Custom backward function |

Finite difference:

\\[ \frac{\partial L}{\partial x_i} \approx \frac{L(x+he_i)-L(x-he_i)}{2h} \\]

Gradient relative error:

\\[ E_g= \frac{\\|g\_{\text{manual}}-g\_{\text{reference}}\\|\_2} {\\|g\_{\text{reference}}\\|\_2+\epsilon} \\]

Gunakan FP64 untuk numerical gradient checking.

Eksperimen dilakukan terhadap input, gamma, beta, dan nantinya trainable centering coefficient.

### **Implementation**

```
import torchx = torch.randn(    2, 3, 8,    dtype=torch.float64,    requires_grad=True)gamma = torch.ones(    8,    dtype=torch.float64,    requires_grad=True)beta = torch.zeros(    8,    dtype=torch.float64,    requires_grad=True)passed = torch.autograd.gradcheck(    custom_layer_norm,    (x, gamma, beta),    eps=1e-6,    atol=1e-5,    rtol=1e-3,)assert passed
```

`custom_layer_norm` merupakan fungsi yang harus dibuat terlebih dahulu pada normalization library.

**Deliverable:** backward implementation, gradient verification report, dan numerical error table.

# **EX03 — Representation geometry**

**Tujuan:** memahami perubahan posisi, arah, magnitudo, dan informasi dalam ruang vektor.

Gunakan pasangan input:

\\[ x' = ax+b\mathbf1 \\]

Uji nilai:

\\[ a\in\\{0.01,0.1,1,10,100\\} \\]

\\[ b\in\\{-100,-10,0,10,100\\} \\]

Metrik invariansi:

\\[ E\_{\text{inv}}= \frac{\\|N(x')-N(x)\\|\_2} {\\|N(x)\\|\_2+\epsilon} \\]

Eksperimen ini perlu membedakan:

| Property                                          | LayerNorm                 | RMSNorm                   |
| ------------------------------------------------- | ------------------------- | ------------------------- |
| Invariance terhadap mean shift                    | Ya                        | Tidak secara umum         |
| Invariance terhadap positive scaling              | Mendekati, dengan epsilon | Mendekati, dengan epsilon |
| Preservation of raw magnitude                     | Tidak                     | Tidak                     |
| Preservation of original direction sebelum affine | Tidak secara umum         | Ya untuk input nonzero    |
| Centered direction                                | Dipertahankan             | Tidak secara khusus       |

### **Experiment procedure**

Buat 1.000 vektor acak per konfigurasi dimensi, hitung normalisasi, lakukan perturbasi mean dan scale, kemudian bandingkan perubahan Euclidean distance, cosine similarity, serta relative invariance error.

**Deliverable:** geometry analysis notebook, invariance heatmap, dan mathematical verification report.

# **EX04 — Jacobian and eigenspectrum**

**Tujuan:** mengidentifikasi arah gradien yang diperkuat, dilemahkan, atau dihilangkan.

Pada eksperimen ini, gunakan `torch.func.jacrev` atau `torch.autograd.functional.jacobian`.

```
import torchfrom torch.func import jacrevdef normalize(x):    centered = x - x.mean()    variance = centered.square().mean()    return centered * torch.rsqrt(        variance + 1e-5    )x = torch.randn(    8,    dtype=torch.float64)J = jacrev(normalize)(x)singular_values = torch.linalg.svdvals(J)print("Jacobian:", J)print("Singular values:", singular_values)
```

### **Expected theoretical Jacobian spectrum**

Contoh ideal d = 8, input tidak konstan, tanpa affine, epsilon = 0, dan skala denominator dibuat satu.

LayerNorm

RMSNorm

Ini merupakan prediksi dari formula matematika, bukan hasil training.

Untuk epsilon positif, arah radial tidak sepenuhnya nol. Penelitian harus membedakan singularity eksak dan near-singularity.

**Deliverable:** Jacobian spectrum analysis dan gradient sensitivity report.

# **EX05 — Baseline normalization benchmark**

**Tujuan:** membandingkan dampak metode normalization terhadap language modeling dengan arsitektur yang sama.

| ID  | Method             | Placement |
| --- | ------------------ | --------- |
| E00 | Identity / No Norm | Tidak ada |
| E01 | LayerNorm          | Post      |
| E02 | LayerNorm          | Pre       |
| E03 | RMSNorm            | Post      |
| E04 | RMSNorm            | Pre       |
| E08 | Dynamic Tanh       | Pre       |
| E09 | Partial RMSNorm    | Pre       |

Mulai dari lima metode E00–E04. E08 dan E09 merupakan extension experiments.

### **Final normalization control**

Ada confounding variable yang mudah terlewatkan: Pre-LN sering menggunakan final normalization, sementara Post-LN biasanya tidak.

Karena itu, buat dua protokol:

| Protocol               | Configuration                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| Controlled placement   | Seluruh variant menggunakan output head tanpa final norm                                                   |
| Canonical architecture | Pre-LN dan Pre-RMSNorm menggunakan final norm masing-masing; Post-Norm tidak menambah norm secara otomatis |

Protokol pertama mengisolasi pengaruh placement. Protokol kedua mengukur perilaku arsitektur dalam bentuk yang lebih lazim digunakan.

Laporkan keduanya secara terpisah. Jangan menganggap hasil protokol pertama berlaku langsung untuk implementasi canonical.

### **Training configuration**

```
experiment:
  id: E02
  name: pre_layernorm
  seed: 42

model:
  architecture: decoder_only
  d_model: 64
  n_heads: 4
  n_layers: 4
  d_ff: 256
  context_length: 64
  attention: causal_mha
  activation: gelu
  tie_embeddings: true
  linear_bias: false

normalization:
  type: layernorm
  placement: pre
  eps: 0.00001
  affine_scale: true
  affine_bias: true
  final_norm: none

training:
  device: cpu
  dtype: float32
  batch_size: 8
  max_steps: 1000
  optimizer: adamw
  learning_rate: 0.0003
  weight_decay: 0.01
  warmup_steps: 100
  gradient_clip: 1.0

evaluation:
  interval_steps: 100

logging:
  gradient_interval: 25
  activation_interval: 100
  checkpoint_interval: 250
```

Nilai hyperparameter tersebut merupakan konfigurasi awal yang diusulkan, bukan konfigurasi yang sudah terbukti optimal.

# **EX06 — Pre-Norm vs Post-Norm**

**Tujuan:** mengetahui pengaruh lokasi normalization terhadap gradien dan convergence.

**Pre-Norm**

\\(y=x+F(N(x))\\)

**Post-Norm**

\\(y=N(x+F(x))\\)

Gradient propagation:

\\[ J\_{\text{Pre}}=I+J_FJ_N \\]

\\[ J\_{\text{Post}}=J_N(I+J_F) \\]

### **Eksperimen khusus learning rate**

| Run  | Learning rate | Warm-up   |
| ---- | ------------- | --------- |
| LR01 | 1e-4          | 0         |
| LR02 | 3e-4          | 0         |
| LR03 | 1e-3          | 0         |
| LR04 | 1e-4          | 100 steps |
| LR05 | 3e-4          | 100 steps |
| LR06 | 1e-3          | 100 steps |

Untuk menghemat waktu, lakukan short-run screening 100–300 steps. Konfigurasi yang dipilih berdasarkan validation protocol kemudian dapat diuji lebih panjang.

Lakukan pula pengukuran gradient norm sebelum gradient clipping. Jika hanya mengukur setelah clipping, perbedaan instability antarmetode bisa tersembunyi.

**Deliverable:** training stability map berdasarkan normalization placement dan learning rate.

# **EX07 — Transformer depth scaling**

**Tujuan:** mengukur bagaimana pengaruh normalization berubah ketika jumlah block bertambah.

### **Depth scaling experiment**

2 blocks

Core

4 blocks

Core

8 blocks

Core

16 blocks

Optional

Depth yang diuji:

\\[ L\in\\{2,4,8\\} \\]

Jika hasil dan anggaran komputasi mendukung, lanjutkan ke 16 atau 32 blocks.

Untuk model yang lebih dalam tetapi tetap ringan, kamu dapat menggunakan \\(d=32\\) atau \\(d=64\\) pada eksperimen initialization-only. Namun, perubahan lebar harus dilaporkan sebagai experimental factor tersendiri.

### **Gradient propagation ratio**

\\[ R_g= \frac{\\|\nabla\_{h_0}L\\|\_2} {\\|\nabla\_{h_L}L\\|\_2+\epsilon} \\]

Jika rasio sangat kecil, gradien pada layer awal mungkin melemah relatif terhadap layer akhir.

Jika sangat besar, terdapat indikasi amplification yang perlu diinvestigasi.

Ukur juga:

\\[ G_l=\frac{\\|\nabla\_{\theta_l}L\\|\_2}{\sqrt{P_l}} \\]

Dengan \\(P_l\\) merupakan jumlah parameter dalam block \\(l\\). Metrik tersebut membantu membandingkan RMS gradient per parameter.

**Deliverable:** gradient depth profile pada initialization, early training, dan akhir training.

# **EX08 — Learnable gamma and beta ablation**

**Tujuan:** memisahkan kontribusi standardization dari affine transformation.

| Experiment | Gamma             | Beta      |
| ---------- | ----------------- | --------- |
| E02        | Trainable         | Trainable |
| E05        | Fixed = 1         | Fixed = 0 |
| E06        | Trainable         | Fixed = 0 |
| E07        | Fixed = 1         | Trainable |
| E04        | RMSNorm trainable | Tidak ada |
| E10        | RMSNorm trainable | Trainable |

E10 diperlukan agar perbandingan antara LayerNorm dan RMSNorm dapat membedakan efek mean centering dari efek additive bias.

Track evolusi parameter:

\\[ \overline{\gamma}\_l = \frac1d\sum_i\gamma\_{l,i} \\]

\\[ V\_{\gamma,l} = \operatorname{Var}(\gamma_l) \\]

\\[ B_l=\\|\beta_l\\|\_2 \\]

Analisis pula korelasi antara gamma, activation magnitudes, dan sensitivitas gradient.

Tidak tepat untuk langsung mengatakan gamma yang lebih besar berarti dimensi tersebut secara semantik lebih penting. Interpretasi membutuhkan bukti tambahan dari downstream projection dan probing.

# **EX09 — Mean centering ablation**

**Tujuan:** menguji apakah model membutuhkan mean centering secara penuh.

Definisikan centered vector dengan coefficient \\(\alpha\\):

\\[ c\_\alpha(x)=x-\alpha\mu(x)\mathbf1 \\]

Dengan:

\\[ 0\leq\alpha\leq1 \\]

Kemudian:

\\[ N\_\alpha(x)= \gamma\odot \frac{c\_\alpha(x)} {\sqrt{\frac1d\\|c\_\alpha(x)\\|\_2^2+\epsilon}} +\beta \\]

Jika:

\\[ \alpha=0 \\]

maka operasi standardisasi menjadi RMS normalization.

Jika:

\\[ \alpha=1 \\]

maka operasi menjadi LayerNorm standardization.

Untuk mendapatkan RMSNorm standar pada titik \\(\alpha=0\\), beta perlu dinonaktifkan.

### **Continuous centering experiment**

Centering coefficient α

## **0.50**

RMSNorm

Partial

LayerNorm

Input\\(x=[2,-1,3,0]\\)After partial centering\\(c\_\alpha=[1.500,-1.500,2.500,-0.500]\\)Output before affine\\(N\_\alpha(x)=[0.9045,-0.9045,1.5076,-0.3015]\\)

Output mean

# **0.3015**

Output RMS

# **1.0000**

### **Experimental configurations**

| ID  | Alpha | Method            |
| --- | ----- | ----------------- |
| C00 | 0.00  | No centering      |
| C01 | 0.25  | Partial centering |
| C02 | 0.50  | Partial centering |
| C03 | 0.75  | Partial centering |
| C04 | 1.00  | Full centering    |

Gunakan konfigurasi gamma dan beta yang sama pada seluruh variant untuk mengisolasi pengaruh alpha.

**Catatan novelty:** formulasi ini merupakan kandidat eksplorasi yang disusun untuk penelitian, bukan metode yang telah dipastikan baru dalam literatur ilmiah.

# **EX10 — Numerical robustness and outlier analysis**

**Tujuan:** menginvestigasi perilaku normalization ketika aktivasi memiliki distribusi ekstrem.

Perturbasi yang digunakan:

\\[ x'=ax+b\mathbf1+\eta \\]

Dengan \\(a\\) merupakan scale multiplier, \\(b\\) merupakan mean shift, dan \\(\eta\\) merupakan noise.

| Test                | Experimental values                    |
| ------------------- | -------------------------------------- |
| Scale shift         | 0.001 sampai 1.000                     |
| Mean shift          | −100 sampai 100                        |
| Gaussian noise      | Standard deviation 0.01, 0.1, 1        |
| Sparse input        | 50%, 90%, 99% zeros                    |
| Outlier injection   | Satu komponen diperbesar 10–1.000 kali |
| Near-constant input | Variasi 1e-8 sampai 1e-2               |
| Epsilon sensitivity | 1e-3, 1e-5, 1e-8                       |

Metrik sensitivitas lokal:

\\[ S_N= \frac{\\|N(x+\eta)-N(x)\\|\_2} {\\|\eta\\|\_2+\epsilon} \\]

Lakukan pengujian pada dua tingkat:

**Module-level robustness:** hanya normalization function yang diuji.

**Model-level robustness:** perturbasi diterapkan pada hidden activation tertentu selama evaluation, tanpa mengubah checkpoint model.

Hasil keduanya harus dipisahkan karena robustness suatu normalization module tidak otomatis sama dengan robustness keseluruhan Transformer.

# **EX11 — Attention behavior analysis**

**Tujuan:** mengukur hubungan normalization dengan distribusi attention.

\\[ A=\operatorname{softmax} \left( \frac{QK^T}{\sqrt{d_k}}+M \right) \\]

Attention entropy:

\\[ H(A_i)=-\sum_j A\_{ij}\log A\_{ij} \\]

Karena causal attention mempunyai jumlah token yang dapat diakses berbeda pada setiap posisi, gunakan normalized entropy:

\\[ H\_{\text{norm}}(A_i) = \frac{H(A_i)}{\log n_i} \\]

Dengan \\(n_i\\) merupakan jumlah posisi valid yang dapat di-attend. Posisi dengan \\(n_i=1\\) dapat dikeluarkan dari agregasi normalized entropy.

### **Measurements**

| Metric                        | Function                                |
| ----------------------------- | --------------------------------------- |
| Query RMS                     | Mengukur skala Query                    |
| Key RMS                       | Mengukur skala Key                      |
| Value RMS                     | Mengukur skala Value                    |
| Attention logit std           | Mengukur variasi logits sebelum masking |
| Attention entropy             | Mengukur konsentrasi perhatian          |
| Maximum attention probability | Mengukur attention concentration        |
| Head similarity               | Mengukur kemiripan pola antar-head      |
| Attention output RMS          | Mengukur skala output                   |
| Residual update ratio         | Mengukur ukuran kontribusi Attention    |

Residual update ratio:

\\[ R_l= \frac{\\|F_l(N(x_l))\\|\_2} {\\|x_l\\|\_2+\epsilon} \\]

Perhatikan bahwa entropy rendah tidak selalu buruk. Suatu task mungkin memang membutuhkan attention yang terkonsentrasi. Karena itu, entropy adalah diagnostic metric, bukan ukuran kualitas model yang berdiri sendiri.

# **EX12 — Computational efficiency benchmark**

**Tujuan:** mengetahui apakah metode normalization alternatif memberikan efisiensi yang nyata pada hardware terbatas.

Pisahkan tiga jenis benchmark:

| Benchmark            | Scope                                |
| -------------------- | ------------------------------------ |
| Microbenchmark       | Normalization module saja            |
| Block benchmark      | Satu Transformer block               |
| End-to-end benchmark | Seluruh model training dan inference |

### **Input configurations**

| Batch | Sequence | Hidden |
| ----- | -------- | ------ |
| 1     | 32       | 64     |
| 8     | 64       | 64     |
| 8     | 128      | 128    |
| 16    | 128      | 256    |
| 1     | 512      | 768    |
| 1     | 128      | 4096   |

Konfigurasi hidden dimension besar di sini digunakan untuk microbenchmark tensor, bukan berarti kamu harus melatih Transformer dengan hidden dimension 4096.

Ukur forward latency, backward latency, tokens per second, peak RAM, dan overhead instrumentation.

### **Benchmark implementation**

```
import torchfrom torch.utils.benchmark import Timerx = torch.randn(8, 64, 128)norm = torch.nn.LayerNorm(128)timer = Timer(    stmt="norm(x)",    globals={        "norm": norm,        "x": x    },    num_threads=4)result = timer.blocked_autorange(    min_run_time=1.0)print(result)
```

Benchmark normalization manual dan optimized built-in kernel secara terpisah. Jangan membandingkan implementasi manual yang terdiri dari banyak operasi PyTorch dengan fused kernel, lalu menyimpulkan perbedaannya semata-mata disebabkan metode matematika.

### **Amdahl's Law**

Jika normalization hanya menyumbang sebagian kecil dari waktu training, pengoptimalan normalization memiliki batas dampak terhadap keseluruhan model.

\\[ S\_{\text{total}}= \frac1{(1-p)+p/s} \\]

### **End-to-end speedup simulator**

Proporsi waktu untuk normalization

5%

Normalization kernel speedup

2.0×

Total model speedup

# **1.026×**

Waktu yang dihemat

# **2.50%**

Perhitungan teoretis berdasarkan Amdahl's Law, bukan benchmark aktual.

Dengan demikian, penelitian tidak boleh hanya melaporkan bahwa normalization kernel menjadi dua kali lebih cepat. Dampak terhadap end-to-end training juga harus diukur.

# **PART VI — EXPERIMENTAL NORMALIZATION ARCHITECTURE**

Bagian ini merupakan tahap ketika X90 Labs mulai mengeksplorasi desain arsitektur sendiri, setelah baseline, mathematical framework, dan experimental pipeline berhasil divalidasi.

# **EX13 — XN Adaptive Centering Normalization**

Nama internal sementara:

**XN-ACNorm v0.1 — XN Adaptive Centering Normalization**

Status: experimental research candidate, belum tervalidasi dan belum dipastikan novelty-nya.

## **18. Proposed mathematical architecture**

LayerNorm menggunakan full mean centering, sedangkan RMSNorm tidak melakukan mean centering.

Pertanyaan yang ingin diuji adalah bagaimana jika model diberikan kemampuan untuk mempelajari seberapa besar centering yang dibutuhkan?

Definisikan:

\\[ \alpha_l=\operatorname{sigmoid}(a_l) \\]

Dengan \\(a_l\\) merupakan trainable scalar pada normalization module.

Kemudian:

\\[ c_l=x-\alpha_l\mu(x)\mathbf1 \\]

\\[ r_l=\sqrt{\frac1d\sum_i c\_{l,i}^2+\epsilon} \\]

\\[ \boxed{ \operatorname{XN\text{-}ACNorm}\_l(x) = \gamma_l\odot\frac{c_l}{r_l} +\beta_l } \\]

### **XN-ACNorm v0.1 architecture**

**Hidden representation**

\\(x\in\mathbb R^d\\)

**Mean estimator**

\\(\mu=\frac1d\sum_i x_i\\)

**Learnable centering**

\\(\alpha=\sigma(a_l)\\)

**Adaptive mean projection**

\\(c=x-\alpha\mu\\)

**RMS rescaling**

\\(z=\frac{c}{\sqrt{\operatorname{mean}(c^2)+\epsilon}}\\)

**Learnable affine transformation**

\\(y=\gamma\odot z+\beta\\)

Attention / Feed-Forward Network

## **19. Mathematical analysis of XN-ACNorm**

Definisikan partial projection matrix:

\\[ P\_\alpha= I-\frac{\alpha}{d}\mathbf1\mathbf1^T \\]

Maka:

\\[ c=P\_\alpha x \\]

Eigenvalue matrix tersebut:

\\[ \lambda\_{\parallel}=1-\alpha \\]

\\[ \lambda\_{\perp}=1 \\]

Jika alpha sama dengan satu, \\(P\_\alpha\\) menjadi orthogonal projection matrix seperti pada LayerNorm.

Jika alpha berada di antara nol dan satu, matrix tersebut bukan projection matrix dalam pengertian idempotent. Ia merupakan linear operator yang melemahkan arah mean secara kontinu.

| Alpha | Mean-direction eigenvalue | Efek                  |
| ----- | ------------------------- | --------------------- |
| 0     | 1                         | Mean tidak dilemahkan |
| 0.25  | 0.75                      | Pelemahan 25%         |
| 0.50  | 0.50                      | Pelemahan 50%         |
| 0.75  | 0.25                      | Pelemahan 75%         |
| 1     | 0                         | Mean dihilangkan      |

### **19.1 Jacobian terhadap input**

Untuk alpha tetap terhadap input:

\\[ z=\frac{c}{r} \\]

\\[ J_x= \frac1r \left( I-\frac{zz^T}{d} \right)P\_\alpha \\]

Jacobian setelah affine transformation:

\\[ J_y=\operatorname{diag}(\gamma)J_x \\]

Formula tersebut menjadi dasar untuk menginvestigasi bagaimana centering coefficient memengaruhi sensitivitas representasi.

### **19.2 Gradient terhadap alpha**

Karena:

\\[ c=x-\alpha\mu\mathbf1 \\]

Maka:

\\[ \frac{\partial c}{\partial\alpha} =-\mu\mathbf1 \\]

Selanjutnya:

\\[ \frac{\partial z}{\partial\alpha} = -\frac{\mu\mathbf1}{r} + \frac{c\\,\mu\\,\operatorname{mean}(c)}{r^3} \\]

Karena:

\\[ \alpha=\operatorname{sigmoid}(a) \\]

Maka:

\\[ \frac{\partial\alpha}{\partial a} =\alpha(1-\alpha) \\]

Dengan chain rule, koefisien centering dapat dipelajari melalui language modeling loss.

Untuk versi alpha yang bergantung langsung terhadap input token, turunan Jacobian memiliki komponen tambahan melalui \\(\partial\alpha(x)/\partial x\\). Formula sebelumnya tidak boleh langsung digunakan pada versi token-adaptive tersebut.

## **20. XN-ACNorm development stages**

| Version | Design                                | Additional parameters per module |
| ------- | ------------------------------------- | -------------------------------- |
| v0.1    | Fixed alpha                           | 0                                |
| v0.2    | Learnable scalar alpha                | 1                                |
| v0.3    | Separate Attention/FFN alpha          | 1 per module                     |
| v0.4    | Token-dependent alpha gate            | Bergantung gate                  |
| v0.5    | Adaptive centering + residual scaling | Bergantung konfigurasi           |
| v0.6    | Efficient static architecture export  | Bergantung implementasi          |

Jangan langsung membangun v0.6. Mulai dari versi paling sederhana agar setiap perubahan dapat diatribusikan secara jelas.

## **21. PyTorch implementation**

```
import mathimport torchimport torch.nn as nnclass XNACNorm(nn.Module):    """    Experimental adaptive-centering    normalization for XN-Model.    Input shape: [..., d_model]    """    def __init__(        self,        d_model: int,        eps: float = 1e-5,        alpha_init: float = 0.5,        learnable_alpha: bool = True,        use_bias: bool = False,    ):        super().__init__()        self.eps = eps        self.learnable_alpha = learnable_alpha        self.gamma = nn.Parameter(            torch.ones(d_model)        )        if use_bias:            self.beta = nn.Parameter(                torch.zeros(d_model)            )
```

Implementasi di atas merupakan prototype penelitian FP32/FP64 yang belum diuji dalam sesi ini. Mixed precision, production kernel, dan pengujian numerik lanjutan belum termasuk.

### **Endpoint equivalence tests**

Fixed alpha nol harus sesuai dengan RMSNorm apabila gamma sama, epsilon sama, dan beta tidak digunakan.

Fixed alpha satu harus sesuai dengan LayerNorm apabila parameter affine dan epsilon sama.

```
def test_rms_equivalence():    x = torch.randn(2, 8, 64)    candidate = XNACNorm(        64,        alpha_init=0.0,        learnable_alpha=False,        use_bias=False    )    reference = torch.nn.RMSNorm(        64,        eps=1e-5    )    torch.testing.assert_close(        candidate(x),        reference(x),        atol=1e-6,        rtol=1e-5    )def test_layernorm_equivalence():    x = torch.randn(2, 8, 64)    candidate = XNACNorm(        64,        alpha_init=1.0,        learnable_alpha=False,        use_bias=True    )    reference = torch.nn.LayerNorm(        64,        eps=1e-5
```

## **22. Research questions khusus XN-ACNorm**

Pertanyaan terpenting bukan hanya apakah loss-nya lebih rendah.

Kita perlu mengetahui bagaimana koefisien alpha berkembang sepanjang training, apakah alpha pada Attention berbeda dengan FFN, apakah semakin dalam block membutuhkan centering berbeda, dan apakah pola alpha konsisten pada random seed serta dataset berbeda.

### **Contoh visualisasi learned alpha per layer**

Attention alpha

FFN alpha

Data ilustratif untuk menentukan format visualisasi. Belum ada bukti bahwa alpha aktual akan mengikuti tren tersebut.

## **23. Kelemahan kandidat arsitektur**

XN-ACNorm membutuhkan mean computation dan RMS computation. Oleh karena itu, metode ini tidak otomatis lebih cepat daripada RMSNorm.

Bahkan dengan satu parameter tambahan per module, latency bisa meningkat karena adanya operasi tambahan.

Risiko lainnya:

| Risk                                   | Mitigation                                  |
| -------------------------------------- | ------------------------------------------- |
| Alpha mengalami saturation             | Uji beberapa initialization                 |
| Tidak mengungguli RMSNorm              | Laporkan negative result                    |
| Overfitting pada dataset kecil         | Gunakan held-out dataset                    |
| Alpha berbeda secara acak antar-seed   | Repeated experiments                        |
| Mean sebenarnya redundan               | Lakukan representation probing              |
| Biaya komputasi bertambah              | Kernel dan model benchmark                  |
| Novelty sudah ada pada penelitian lain | Prior-art review sebelum mengklaim penemuan |

Jika alpha yang dipelajari konsisten mendekati nol pada banyak layer, salah satu arah penelitian lanjutan adalah melakukan static export dengan RMSNorm pada layer terkait, kemudian mengukur perubahan kualitas setelah konversi.

# **EX14 — Hybrid normalization architecture**

**Tujuan:** mengetahui apakah Attention dan FFN membutuhkan mekanisme normalization berbeda.

Selama ini kita sering membangun block seperti:

\\[ h=x+\operatorname{Attention}(N_1(x)) \\]

\\[ y=h+\operatorname{FFN}(N_2(h)) \\]

Padahal \\(N_1\\) dan \\(N_2\\) tidak harus menggunakan metode yang sama.

### **Hybrid architecture candidates**

| Variant | Attention normalization | FFN normalization |
| ------- | ----------------------- | ----------------- |
| HY00    | LayerNorm               | LayerNorm         |
| HY01    | RMSNorm                 | RMSNorm           |
| HY02    | LayerNorm               | RMSNorm           |
| HY03    | RMSNorm                 | LayerNorm         |
| HY04    | ACNorm                  | RMSNorm           |
| HY05    | RMSNorm                 | ACNorm            |
| HY06    | ACNorm                  | ACNorm            |
| HY07    | Identity                | RMSNorm           |
| HY08    | RMSNorm                 | Identity          |

**Conventional architecture**

Input

LayerNorm

Attention

Residual Add

LayerNorm

FFN

Residual Add

**XN hybrid candidate**

Input

ACNorm

Attention

Residual Add

RMSNorm

FFN

Residual Add

Mulai dari HY00–HY03. Setelah hasilnya tersedia, baru uji kandidat ACNorm.

# **EX15 — Reproduction and confirmatory experiments**

Eksperimen terakhir berfungsi memastikan bahwa hasil positif bukan berasal dari kebetulan random seed, tuning yang tidak adil, atau karakteristik dataset tertentu.

Pisahkan eksperimen menjadi:

| Stage        | Purpose                                            |
| ------------ | -------------------------------------------------- |
| Exploratory  | Mencari pola, mengembangkan hipotesis              |
| Validation   | Memilih konfigurasi berdasarkan validation set     |
| Confirmatory | Menguji hipotesis yang telah ditetapkan            |
| Replication  | Mengulang eksperimen dengan seed atau dataset baru |

Setelah exploratory stage, bekukan kandidat architecture, learning rate, training schedule, primary metric, dan decision criteria.

Kemudian lakukan eksperimen menggunakan random seed baru yang belum dipakai pada proses pemilihan kandidat.

# **PART VII — DATASET RESEARCH STRATEGY**

## **24. Dataset hierarchy**

Tidak perlu langsung menggunakan corpus berukuran terabyte. Dataset dipilih berdasarkan pertanyaan penelitian.

| Level | Dataset                           | Purpose                     |
| ----- | --------------------------------- | --------------------------- |
| D0    | Synthetic vectors                 | Mathematical correctness    |
| D1    | Synthetic sequences               | Controlled learning         |
| D2    | Tiny Shakespeare                  | Character language modeling |
| D3    | Subset TinyStories                | Generalization tambahan     |
| D4    | Corpus bahasa Indonesia terkurasi | Cross-language evaluation   |
| D5    | Larger text corpus                | Future scaling              |

## **25. D0 — Synthetic activation dataset**

Buat synthetic activation generator yang dapat menghasilkan tensor dengan distribusi terkontrol.

```
import torchdef generate_activations(    batch_size=8,    seq_len=64,    d_model=64,    mean=0.0,    std=1.0,    seed=42):    generator = torch.Generator()    generator.manual_seed(seed)    x = torch.randn(        batch_size,        seq_len,        d_model,        generator=generator    )    return x * std + mean
```

Dataset ini dipakai untuk EX01–EX04 serta robustness dan computational profiling.

## **26. D1 — Synthetic information-preservation tasks**

Salah satu eksperimen yang menurutku paling bernilai adalah membuat task yang label-nya sengaja bergantung pada informasi mean.

### **Task A — Mean classification**

Bentuk data:

\\[ x=z+b\mathbf1 \\]

Dengan \\(z\\) merupakan zero-mean vector, dan:

\\[ b\in\\{-2,-1,1,2\\} \\]

Label:

\\[ y=\mathbb1[b>0] \\]

Jika input dinormalisasi menggunakan LayerNorm sebelum classification dan tidak ada bypass, representasi dengan centered component sama tetapi mean berbeda menjadi identik.

Ini menjadi demonstrasi terkontrol tentang informasi yang dihilangkan normalization.

### **Task B — Relative pattern classification**

Label ditentukan oleh hubungan relatif antardimensi.

\\[ y=\mathbb1[x_1>x_2] \\]

Mean shift tidak mengubah label. Task ini digunakan sebagai kontrol karena centering seharusnya tidak menghancurkan pola relatif tersebut.

### **Task C — Scale classification**

Buat dua kelompok vektor dengan arah sama tetapi magnitudo berbeda.

Task ini menguji kehilangan informasi magnitudo pada LayerNorm maupun RMSNorm.

### **Task D — Sequence retrieval**

Buat synthetic sequence yang mengharuskan Transformer menyimpan dan mengambil informasi berdasarkan pola token tertentu.

Contoh:

```
Input  : A 3 B 7 C 9 QUERY B
Target : 7
```

Task tersebut digunakan untuk mempelajari apakah perbedaan normalization berpengaruh terhadap associative recall.

### **Information-preservation test design**

\\(x_1=[2,-1,3,0]\\)Mean = 1

**Label A**

\\(x_2=[-2,-5,-1,-4]\\)Mean = −3

**Label B**

**LayerNorm before affine**

\\(N(x_1)=N(x_2)\\)Mean shift dihilangkan

Identical representation

Classifier tanpa akses ke input asli tidak dapat membedakan pasangan ini berdasarkan output LayerNorm saja.

Lakukan pengujian mean dan scale menggunakan dua jalur: module-level probe tanpa residual connection dan Transformer-level probe dengan residual connection. Dengan demikian, kamu dapat membedakan hilangnya informasi secara lokal dengan kemampuan model mempertahankan informasi melalui arsitekturnya.

## **27. D2 — Tiny Shakespeare**

Tiny Shakespeare merupakan corpus teks sekitar 1,1 MB yang tersedia secara publik dan sering digunakan dalam eksperimen pembelajaran language model kecil.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

[image](https://www.google.com/s2/favicons?domain=https://www.tensorflow.org\&sz=32)

TensorFlow



Sumber: [Tiny Shakespeare dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare?utm_source=chatgpt.com).

Proposed split:

Training

## **90%**

Validation

## **5%**

Test

## **5%**

Split dilakukan terlebih dahulu pada raw corpus, bukan setelah membuat sliding windows. Hal ini penting untuk menghindari window overlap yang dapat menyebabkan train-validation leakage.

Tokenizer vocabulary dibangun dari training split. Unknown characters ditangani dengan `<escape><UNK></escape>` apabila diperlukan.

### **Dataset manifest**

```
dataset:
  name: tiny_shakespeare
  version: v1
  source: karpathy/char-rnn

  checksum: computed_sha256
  encoding: utf-8

  tokenizer: character_level

  split:
    method: contiguous
    train: 0.90
    validation: 0.05
    test: 0.05

  context_length: 64
  cross_split_windows: false
```

Simpan checksum aktual, commit sumber, jumlah karakter setiap split, vocabulary, dan preprocessing script setelah dataset diunduh.

# **PART VIII — EVALUATION AND STATISTICAL ANALYSIS**

## **28. Complete research evaluation framework**

### **28.1 Model quality metrics**

Cross-entropy loss:

\\[ L\_{\text{CE}} = -\frac1N\sum\_{i=1}^{N}\log p(y_i|x_i) \\]

Perplexity:

\\[ \operatorname{PPL}=e^{L\_{\text{CE}}} \\]

Bits per character:

\\[ \operatorname{BPC} = \frac{L\_{\text{CE}}}{\ln2} \\]

Untuk character-level language modeling, BPC merupakan metrik yang berguna.

Perplexity juga dapat digunakan, tetapi jangan langsung membandingkan perplexity model dengan tokenizer berbeda karena unit token yang digunakan tidak sama.

### **28.2 Gradient stability metrics**

| Metric                      | Formula atau pengukuran                          |
| --------------------------- | ------------------------------------------------ |
| Global gradient norm        | \\(\\\|\nabla\_\theta L\\\|\_2\\)                |
| Gradient RMS                | Gradient norm dibagi akar jumlah parameter       |
| Gradient maximum            | Maksimum absolute gradient                       |
| Layerwise gradient ratio    | Gradient layer awal dibandingkan layer akhir     |
| Gradient variability        | Variasi gradient norm sepanjang training         |
| Gradient clipping frequency | Persentase step yang mengalami clipping          |
| Nonfinite gradient count    | Jumlah NaN dan Inf                               |
| Gradient cosine similarity  | Kemiripan arah gradient pada pengukuran terpilih |

### **28.3 Activation stability metrics**

Untuk hidden representation \\(h_l\\):

\\[ \mu_l=\operatorname{mean}(h_l) \\]

\\[ \sigma_l^2=\operatorname{Var}(h_l) \\]

\\[ \operatorname{RMS}\_l = \sqrt{\operatorname{mean}(h_l^2)} \\]

Kumpulkan statistik mean, standard deviation, RMS, maximum absolute activation, skewness, kurtosis, serta persentil 1, 50, 95, dan 99.

Pisahkan statistik berikut:

| Location               | Purpose                                 |
| ---------------------- | --------------------------------------- |
| Residual stream input  | Skala representasi sebelum sublayer     |
| Normalization input    | Kondisi sebelum normalisasi             |
| Normalization output   | Efek langsung normalisasi               |
| Attention output       | Perubahan akibat Attention              |
| FFN output             | Perubahan akibat transformasi nonlinear |
| Residual stream output | Akumulasi perubahan antar-block         |

Pemisahan ini penting karena pada Pre-LN, normalisasi menstabilkan input sublayer, tetapi residual stream masih dapat mengalami pertumbuhan magnitudo.

## **29. Representation quality metrics**

### **29.1 Cosine similarity**

\\[ \cos(x,y) = \frac{x^Ty}{\\|x\\|\_2\\|y\\|\_2} \\]

Gunakan untuk menginvestigasi bagaimana hubungan antartoken berubah setelah setiap block.

### **29.2 Effective rank**

Misalkan representation matrix:

\\[ H\in\mathbb R^{n\times d} \\]

Lakukan singular value decomposition:

\\[ H=U\Sigma V^T \\]

Definisikan:

\\[ p_i=\frac{\sigma_i}{\sum_j\sigma_j} \\]

Effective rank:

\\[ \operatorname{erank}(H) = \exp\left(-\sum_i p_i\log p_i\right) \\]

Effective rank mengukur seberapa tersebar singular values pada berbagai arah representasi.

Jika effective rank menurun, hal tersebut dapat menunjukkan representasi terkonsentrasi pada lebih sedikit arah. Namun, effective rank rendah belum tentu menunjukkan model buruk.

### **29.3 Mean-direction energy ratio**

\\[ \rho\_\mu= \frac{d\mu^2} {\\|x\\|\_2^2+\epsilon} \\]

Metrik ini akan menjadi salah satu diagnostic metric utama penelitian XN-ACNorm.

### **29.4 Representation similarity across models**

Tambahkan Centered Kernel Alignment (CKA) sebagai analisis lanjutan untuk membandingkan representasi model yang dilatih menggunakan normalization berbeda.

Tujuannya adalah mengetahui apakah kedua model mencapai loss yang mirip melalui struktur representasi yang mirip atau berbeda.

## **30. Statistical experiment protocol**

Satu training run tidak cukup untuk menyimpulkan bahwa suatu metode lebih baik.

Misalnya hasil hipotetis berikut:

| Seed | LayerNorm loss | RMSNorm loss |
| ---- | -------------- | ------------ |
| 42   | 1.92           | 1.90         |
| 123  | 1.87           | 1.91         |
| 2026 | 1.94           | 1.89         |
| Mean | 1.910          | 1.900        |

RMSNorm mempunyai mean loss lebih rendah dalam contoh tersebut, tetapi selisihnya kecil dan hasilnya tidak konsisten pada setiap seed.

Tiga seed dapat digunakan sebagai exploratory minimum, bukan sebagai bukti statistik yang kuat.

### **Seed strategy**

| Stage                   | Seeds                                      |
| ----------------------- | ------------------------------------------ |
| Smoke test              | 42                                         |
| Exploratory             | 42, 123, 2026                              |
| Confirmatory            | 5–10 seed baru jika komputasi memungkinkan |
| Independent replication | Seed dan dataset baru                      |

Gunakan paired seeds serta urutan data yang sama pada model yang dibandingkan.

Untuk parameter bersama seperti attention projection dan FFN, salin initial state yang sama agar perbedaan jumlah parameter normalization tidak mengubah urutan random initialization komponen lainnya.

### **Statistical analysis**

\\[ \Delta L_s=L\_{\text{candidate},s}-L\_{\text{baseline},s} \\]

Dengan \\(s\\) merupakan random seed.

Laporkan individual run results, mean, standard deviation, paired differences, effect size, confidence interval jika jumlah run memadai, dan failure rate.

Paired t-test atau permutation test dapat dipertimbangkan apabila asumsi serta jumlah sampelnya mendukung.

**Jangan memperlakukan ribuan training steps sebagai ribuan independent experimental samples.** Unit independen penelitian utamanya adalah training run atau seed, bukan setiap titik pada loss curve.

## **31. Primary metrics and decision criteria**

Tetapkan primary metric sebelum confirmatory experiments.

| Research objective       | Primary metric                        |
| ------------------------ | ------------------------------------- |
| Model quality            | Held-out validation/test BPC          |
| Training stability       | Failed-run rate dan gradient behavior |
| Computational efficiency | End-to-end training throughput        |
| Information preservation | Synthetic probing accuracy            |
| Representation geometry  | Effective rank dan invariance error   |

Contoh engineering decision criteria untuk kandidat XN-ACNorm:

| Criterion              | Proposed threshold                                                  |
| ---------------------- | ------------------------------------------------------------------- |
| Correctness            | Seluruh mandatory unit tests lulus                                  |
| Numerical stability    | Tidak ada NaN/Inf pada konfigurasi standar yang diuji               |
| Quality tolerance      | Tidak lebih buruk dari baseline sebesar 0.02 BPC                    |
| Efficiency improvement | Minimal 5% end-to-end throughput jika mengklaim efisiensi           |
| Robustness             | Tidak mengalami degradasi material pada stress test yang ditetapkan |
| Reproducibility        | Hasil didukung beberapa independent runs                            |

Threshold tersebut merupakan usulan awal. Kalibrasikan melalui pilot experiments, lalu bekukan sebelum confirmatory stage.

Apabila ingin mengklaim metode tidak lebih buruk secara statistik, gunakan desain non-inferiority yang sesuai. Tidak menemukan perbedaan signifikan saja bukan bukti bahwa kedua metode ekuivalen.

# **PART IX — TRAINING AND COMPUTATIONAL BUDGET**

## **32. CPU-first research strategy**

Dengan keterbatasan komputasi laptopmu, jangan menjalankan seluruh kombinasi hyperparameter secara exhaustive.

Misalnya:

\\[ 8\text{ methods} \times4\text{ depths} \times3\text{ learning rates} \times3\text{ seeds} =288\text{ runs} \\]

Jumlah tersebut bisa terlalu berat untuk penelitian individual yang menggunakan CPU.

Gunakan progressive experimental funnel.

Mathematical validation

Ribuan sampel vektor, tanpa model training

Smoke testing

10–50 training steps

Exploratory screening

100–300 training steps

Controlled baseline

1.000 training steps

Candidate selection

Beberapa konfigurasi terpilih

Confirmatory testing

Run lebih panjang dan seed tambahan

Final architecture

Kandidat yang didukung bukti

## **33. Proposed core experiment matrix**

| Group                            | Variants | Depth | Seeds | Runs   |
| -------------------------------- | -------- | ----- | ----- | ------ |
| Baseline E00–E04                 | 5        | 4     | 3     | 15     |
| Depth scaling E00, E01, E02, E04 | 4        | 2, 8  | 3     | 24     |
| Affine ablation tambahan         | 4        | 4     | 3     | 12     |
| **Total core**                   |          |       |       | **51** |

Eksperimen alpha, hybrid, learning-rate stress test, canonical final norm, dan confirmatory stage berada di luar 51 core runs tersebut.

Jika 51 run terlalu berat berdasarkan hasil benchmark CPU, kurangi terlebih dahulu jumlah konfigurasi exploratory, bukan melakukan semua eksperimen secara terburu-buru.

## **34. Compute budget calculator**

## **XN Research compute planner**

Total experimental runs

51

Training steps per run

1,000

Batch size8

Context length64

Measured training throughput

2,000 tok/s

Compute hours per day

3 hours

Average device power

25 W

Total training tokens processed

# **26.112 million**

Estimated training hours

# **3.63 h**

Compute days

# **2 days**

Total optimizer steps

## **51,000**

Estimated energy

## **0.091 kWh**

Throughput dan daya awal merupakan asumsi ilustratif, bukan hasil benchmark Ryzen 3 5300U. Estimasi belum memasukkan evaluation, profiling, checkpointing, dan thermal throttling.

Formula training token budget:

\\[ T\_{\text{processed}} = R\times S\times B\times C \\]

Untuk konfigurasi awal:

\\[ 51\times1000\times8\times64 \\]

\\[ =26.112.000 \\]

Artinya, seluruh core experiment memproses sekitar 26,1 juta token training, termasuk pengulangan token dari dataset yang sama.

### **Compute cost strategy**

| Resource                  | Proposed cost                                |
| ------------------------- | -------------------------------------------- |
| Python                    | Rp0                                          |
| PyTorch CPU               | Rp0                                          |
| NumPy dan SciPy           | Rp0                                          |
| Public dataset            | Rp0                                          |
| Local experiment tracker  | Rp0                                          |
| Git repository            | Rp0 pada penggunaan free tier yang sesuai    |
| Paid GPU                  | Rp0, tidak diperlukan untuk core experiments |
| Paid LLM API              | Rp0                                          |
| Paid cloud infrastructure | Rp0                                          |

Targetnya adalah **Rp0 untuk pengeluaran software dan paid compute tambahan**, dengan catatan kamu sudah memiliki laptop dan koneksi internet. Listrik serta penggunaan perangkat tetap mempunyai biaya riil.

# **PART X — IMPLEMENTATION AND RESEARCH OPERATIONS**

## **35. Training pipeline**

\#chatgpt-mermaid-\_r_12s\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_12s\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_12s\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_12s\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_12s\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_12s\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_12s\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_12s\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_12s\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_12s\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_12s\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_12s\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_12s\_ p{margin:0;}#chatgpt-mermaid-\_r_12s\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_12s\_ .label text,#chatgpt-mermaid-\_r_12s\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .node rect,#chatgpt-mermaid-\_r_12s\_ .node circle,#chatgpt-mermaid-\_r_12s\_ .node ellipse,#chatgpt-mermaid-\_r_12s\_ .node polygon,#chatgpt-mermaid-\_r_12s\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .rough-node .label text,#chatgpt-mermaid-\_r_12s\_ .node .label text,#chatgpt-mermaid-\_r_12s\_ .image-shape .label,#chatgpt-mermaid-\_r_12s\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_12s\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .rough-node .label,#chatgpt-mermaid-\_r_12s\_ .node .label,#chatgpt-mermaid-\_r_12s\_ .image-shape .label,#chatgpt-mermaid-\_r_12s\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_12s\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_12s\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_12s\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_12s\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_12s\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_12s\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_12s\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_12s\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_12s\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_12s\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_12s\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_12s\_ .icon-shape,#chatgpt-mermaid-\_r_12s\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_12s\_ .icon-shape p,#chatgpt-mermaid-\_r_12s\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_12s\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_12s\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_12s\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_12s\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_12s\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_12s\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_12s\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_12s\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_12s\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_12s\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_12s\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_12s\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_12s\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_12s\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_12s\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_12s\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .node rect,#chatgpt-mermaid-\_r_12s\_ .node circle,#chatgpt-mermaid-\_r_12s\_ .node ellipse,#chatgpt-mermaid-\_r_12s\_ .node polygon,#chatgpt-mermaid-\_r_12s\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_12s\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_12s\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_12s\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_12s\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_12s\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Load experiment configInitialize random seedsLoad dataset and tokenizerInitialize TransformerAttach normalization modulesRun correctness and smoketestsTests passed?Record implementation failureLoad training batchForward propagationCross-entropy lossBackward propagationRecord raw gradient statisticsGradient clippingOptimizer updateRecord training metricsEvaluation interval?Validation and checkpointBudget complete?Save experiment artifactsStatistical aggregationResearch reportNoYesYesNoNoYes

## **36. Training loop specification**

```
import torchdef train_step(    model,    optimizer,    batch,    loss_fn,    max_grad_norm=1.0):    model.train()    x, targets = batch    optimizer.zero_grad(        set_to_none=True    )    logits = model(x)    loss = loss_fn(        logits.reshape(            -1, logits.size(-1)        ),        targets.reshape(-1)    )    if not torch.isfinite(loss):        raise FloatingPointError(            "Non-finite loss detected"        )    loss.backward()    # Record gradient norm before clipping
```

Eksperimen stability khusus harus menyediakan konfigurasi tanpa clipping agar pengaruh normalization terhadap gradient instability dapat diamati secara langsung.

Pada setiap training run, catat:

```
{
  "run_id": "E02-L4-S42",
  "experiment": "pre_layernorm",
  "step": 100,
  "tokens_processed": 51200,
  "train_loss": null,
  "validation_loss": null,
  "raw_gradient_norm": null,
  "gradient_clipped": null,
  "activation_rms": null,
  "attention_entropy": null,
  "tokens_per_second": null,
  "peak_ram_mb": null,
  "alpha_mean": null,
  "status": "not_executed"
}
```

Nilai `null` akan diisi oleh hasil eksperimen nyata. Jangan mengisi hasil eksperimen dengan synthetic numbers di dalam research artifact store.

## **37. Reproducibility requirements**

Setiap run menghasilkan folder:

```
results/runs/E02-L4-S42/
├── config.yaml
├── environment.json
├── dataset_manifest.json
├── git_commit.txt
├── initialization.pt
├── metrics.jsonl
├── gradients.csv
├── activations.csv
├── attention_stats.csv
├── checkpoints/
├── evaluation.json
├── status.json
└── notes.md
```

Metadata minimum mencakup CPU model, RAM, OS, Python version, PyTorch version, thread count, precision, seed, Git commit, dataset checksum, dan actual training token count.

Simpan checkpoint bersama model state, optimizer state, scheduler state, random generator state, dan training step agar training yang terputus dapat dilanjutkan.

Jangan menghapus failed runs. Kegagalan merupakan data penelitian, khususnya ketika tujuan riset adalah training stability.

# **PART XI — VISUALIZATION AND RESEARCH ANALYTICS**

## **38. Mandatory research figures**

Berikut grafik yang harus dihasilkan dari eksperimen aktual.

**Figure 1. Training convergence**

Loss vs token budget

**Figure 2. Gradient depth profile**

Gradient norm per layer

**Figure 3. Activation distribution**

Before and after normalization

**Figure 4. Cosine similarity**

Representation similarity matrix

**Figure 5. Quality-efficiency tradeoff**

Pareto frontier analysis

**Figure 6. Centering evolution**

Learned alpha trajectories

**Figure 7. Robustness heatmap**

Stability under perturbation

**Figure 8. Jacobian spectrum**

Gradient direction sensitivity

Seluruh visualisasi di atas adalah mockup format grafik yang direncanakan. Bukan hasil penelitian aktual.

# **PART XII — RESEARCH ROADMAP**

## **39. Twelve-week implementation roadmap**

### **Research timeline**

Target 12 minggu, dapat disesuaikan berdasarkan hasil pilot benchmark.

| Week | Focus                    | Deliverable                         | Exit gate                    |
| ---- | ------------------------ | ----------------------------------- | ---------------------------- |
| 1    | Literature review        | Research protocol dan paper matrix  | Scope ditetapkan             |
| 2    | Mathematical foundation  | Derivasi LayerNorm dan RMSNorm      | Formula tervalidasi          |
| 3    | Normalization library    | Forward dan backward modules        | Unit tests lulus             |
| 4    | Transformer framework    | XN-Micro, tokenizer, trainer        | Smoke training berhasil      |
| 5    | Baseline experiments     | E00–E04 initial results             | Logging lengkap              |
| 6    | Placement comparison     | Pre/Post dan learning-rate analysis | Matched runs selesai         |
| 7    | Depth scaling            | Gradient profile 2, 4, 8 blocks     | Depth results tersedia       |
| 8    | Affine dan centering     | Ablation report                     | Faktor centering terisolasi  |
| 9    | ACNorm development       | Experimental candidate              | Endpoint tests lulus         |
| 10   | Hybrid dan profiling     | Efficiency dan robustness report    | Kandidat terpilih            |
| 11   | Confirmatory experiments | Independent results                 | Decision criteria dievaluasi |
| 12   | Research publication     | Manuscript dan repository           | Reproducible release         |

## **40. Research readiness checklist**

### **XN-R-001 progress tracker**

0/33

0% dari research checklist selesai

P0 — Research setup

0/4

Membuat repository xn-normalization-research

Menyusun literature review

Mendefinisikan research questions dan hypotheses

Membekukan initial experimental protocol

P1 — Mathematical implementation

0/6

Implementasi LayerNorm

Implementasi RMSNorm

Implementasi custom backward

Forward dan gradient checking

Geometric invariance tests

Jacobian analysis

P2 — Transformer framework

0/6

Character tokenizer dan dataset split

Causal Multi-Head Attention

Feed-Forward Network

Configurable Pre/Post-Norm

Training loop dan checkpoint

Experiment logging

P3 — Experimental validation

0/7

Baseline E00–E04

Gradient propagation analysis

Depth scaling

Gamma dan beta ablation

Centering coefficient sweep

Attention analysis

CPU profiling

P4 — Architecture research

0/5

Implementasi XN-ACNorm

Endpoint equivalence tests

Fixed vs trainable alpha

Hybrid normalization

Confirmatory experiments

P5 — Scientific publication

0/5

Statistical aggregation

Generate seluruh research figures

Menulis limitations dan negative results

Menyusun research paper

Release kode dan reproducibility artifacts

# **PART XIII — RESEARCH PAPER STRATEGY**

## **41. Paper publication architecture**

Penelitian dapat menghasilkan beberapa research output yang berkelanjutan, bukan harus dipaksakan menjadi satu paper sangat besar.

Research output 01

**An Empirical Study of Normalization Dynamics in Small-Scale Transformers**

Reproducibility study, Pre-LN, Post-LN, RMSNorm, gradient propagation dan depth scaling.

Research output 02

**Mean-Centering and Information Geometry in Transformer Representations**

Projection, Jacobian, information-preservation tasks dan representational analysis.

Research output 03

**Adaptive Centering for Transformer Normalization**

Kandidat ACNorm, mathematical analysis, empirical validation dan ablation.

Paper pertama dan kedua dapat tetap bernilai sebagai laporan penelitian meskipun ACNorm gagal mengungguli baseline. Publikasi formal tetap membutuhkan kontribusi yang cukup, metodologi kuat, serta review sesuai venue.

## **42. Research paper outline**

### **Abstract**

Jelaskan problem, metode, experimental setting, temuan utama, dan kontribusi. Bagian hasil baru ditulis setelah eksperimen selesai.

### **1. Introduction**

1. Background of Transformer normalization.
2. Motivation for normalization research.
3. Limitations of existing approaches.
4. Research questions.
5. Main contributions.

### **2. Related Work**

Bahas LayerNorm, RMSNorm, AdaNorm, Pre-Norm, Post-Norm, DeepNorm, CRMSNorm, Dynamic Tanh, serta penelitian relevan yang ditemukan pada literature review lanjutan.

### **3. Mathematical Framework**

- Geometric projection and rescaling.
- Invariance properties.
- Jacobian and eigenspectrum.
- Mean-direction energy.
- Adaptive centering formulation.

### **4. Methodology**

Jelaskan model architecture, normalization implementations, dataset, tokenizer, initialization, optimizer, compute budget, metrics, statistical protocol, dan reproduction procedure.

### **5. Experimental Results**

Laporkan baseline comparison, gradient propagation, activation stability, depth scaling, affine ablation, representation geometry, centering ablation, robustness, serta computational efficiency.

### **6. Discussion**

Jelaskan mengapa hasil tertentu muncul, bagaimana hubungannya dengan teori matematika, dan apa implikasinya terhadap Transformer architecture design.

### **7. Limitations**

Nyatakan dengan jelas bahwa penelitian menggunakan model kecil, dataset terbatas, CPU tertentu, precision tertentu, dan jumlah repeated runs terbatas.

### **8. Conclusion**

Hanya simpulkan apa yang didukung bukti.

### **Appendix**

Sertakan derivasi tambahan, hyperparameters, individual seed results, failed runs, unit test protocol, dan instruksi reproduksi.

## **43. Paper results table template**

| Method       | Test BPC ↓ | Gradient RMS | Tokens/s ↑ | RAM ↓ | Failures ↓ |
| ------------ | ---------- | ------------ | ---------- | ----- | ---------- |
| No Norm      | —          | —            | —          | —     | —          |
| Post-LN      | —          | —            | —          | —     | —          |
| Pre-LN       | —          | —            | —          | —     | —          |
| Post-RMSNorm | —          | —            | —          | —     | —          |
| Pre-RMSNorm  | —          | —            | —          | —     | —          |
| Dynamic Tanh | —          | —            | —          | —     | —          |
| XN-ACNorm    | —          | —            | —          | —     | —          |
| XN-Hybrid    | —          | —            | —          | —     | —          |

Seluruh nilai dikosongkan karena penelitian belum dijalankan.

## **44. Zero-budget publication strategy**

| Stage                   | Platform                          | Purpose                   |
| ----------------------- | --------------------------------- | ------------------------- |
| Source code             | GitHub                            | Open-source research      |
| Technical documentation | GitHub Pages                      | Research website          |
| Experiment artifacts    | Zenodo                            | Archival dan DOI          |
| Manuscript              | LaTeX lokal                       | Penulisan paper           |
| Preprint                | arXiv atau repository yang sesuai | Distribusi manuskrip      |
| Model artifacts         | Hugging Face Hub                  | Checkpoint dan model card |

arXiv adalah preprint repository, bukan peer-reviewed journal. Pengajuan juga dapat memiliki persyaratan endorsement dan moderasi.

Untuk jurnal atau konferensi, prioritaskan venue yang tidak mewajibkan author publication fee, tetapi periksa ketentuan pada saat submission karena biaya dan kebijakan dapat berbeda.

Tidak mempunyai anggaran GPU atau publication fee tidak berarti penelitian tidak bisa dilakukan. Namun, kontribusi ilmiah tetap perlu dibuktikan melalui kualitas metodologi dan hasil.

# **PART XIV — LITERATURE READING PLAN**

## **45. Mandatory paper reading**

| Priority | Paper                                                                                                                                    | Research focus                       |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| P0       | [Layer Normalization (2016)](https://arxiv.org/abs/1607.06450?utm_source=chatgpt.com)                                                    | Mathematical foundation              |
| P0       | [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762?utm_source=chatgpt.com)                                              | Transformer architecture             |
| P0       | [Root Mean Square Layer Normalization (2019)](https://arxiv.org/abs/1910.07467?utm_source=chatgpt.com)                                   | Mean centering dan scaling           |
| P0       | [On Layer Normalization in the Transformer Architecture (2020)](https://proceedings.mlr.press/v119/xiong20b.html?utm_source=chatgpt.com) | Pre-LN dan Post-LN                   |
| P1       | [Understanding and Improving Layer Normalization (2019)](https://arxiv.org/abs/1911.07013?utm_source=chatgpt.com)                        | Affine dan backward dynamics         |
| P1       | [DeepNet: Scaling Transformers to 1,000 Layers (2022)](https://arxiv.org/abs/2203.00555?utm_source=chatgpt.com)                          | Deep Transformer stability           |
| P1       | [Pre-RMSNorm and Pre-CRMSNorm Transformers (2023)](https://arxiv.org/abs/2305.14858?utm_source=chatgpt.com)                              | Architecture equivalence             |
| P1       | [Transformers without Normalization (2025)](https://arxiv.org/abs/2503.10622?utm_source=chatgpt.com)                                     | Normalization-free alternatives      |
| P2       | [Batch Normalization (2015)](https://arxiv.org/abs/1502.03167?utm_source=chatgpt.com)                                                    | Statistical normalization foundation |
| P2       | [PyTorch LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html?utm_source=chatgpt.com)                       | Reference implementation             |

Untuk setiap paper, buat satu research note yang menjawab:

```
Paper title:
Authors:
Year:
Research problem:
Research hypothesis:
Mathematical formulation:
Architecture:
Experimental variables:
Dataset:
Baseline:
Metrics:
Main findings:
Limitations:
Reproducibility:
Relevance to XN-Model:
Potential follow-up experiment:
```

Literatur yang disebutkan merupakan fondasi awal yang relevan, bukan systematic literature review lengkap seluruh publikasi hingga 2026. Lakukan pencarian prior art khusus sebelum mengklaim novelty XN-ACNorm.

# **PART XV — INTEGRATION INTO XN-MODEL RESEARCH PROGRAM**

## **46. Hubungan penelitian dengan pengembangan arsitektur LLM sendiri**

Penelitian normalization ini sebaiknya menjadi salah satu bagian dari rangkaian riset komponen fundamental Transformer.

## **X90 Research Labs**

XN-Model Architecture Research Program

XN-R-000

Tokenization Research

BPE, WordPiece, Unigram, Byte-level tokenizer

XN-R-001

Normalization Research

LayerNorm, RMSNorm, gradient geometry, ACNorm

XN-R-002

Embedding Geometry Research

Vector space, dimensionality, representation learning

XN-R-003

Positional Representation

Sinusoidal, RoPE, ALiBi

XN-R-004

Attention Mechanism Research

MHA, GQA, MQA, efficient attention

XN-R-005

Feed-Forward Architecture

GELU, SwiGLU, FFN, MoE

XN-R-006

Residual and Gradient Dynamics

Residual scaling, initialization, deep networks

XN-R-007

Optimization Research

AdamW, learning-rate dynamics, convergence

XN-R-008

Integrated XN Architecture

Mengintegrasikan komponen yang telah tervalidasi

XN-R-009

Pretraining Research

Data pipeline, base model, scaling

XN-R-010

Post-training Research

SFT, LoRA, preference optimization

XN-R-011

Agentic Intelligence

Tool use, memory, planning, multi-agent systems

# **XN-Model**

Evidence-driven experimental model architecture

Dengan pendekatan ini, XN-Model tidak sekadar menggabungkan berbagai teknologi yang sedang populer. Setiap pemilihan komponen memiliki mathematical rationale, hasil eksperimen, dan architecture decision record.

## **47. Penelitian yang perlu kamu mulai terlebih dahulu**

Jangan memulai dari training LLM atau bahkan langsung membangun XN-ACNorm.

Mulailah dari tujuh eksperimen fundamental berikut.

| Day | Task                                               | Output                        |
| --- | -------------------------------------------------- | ----------------------------- |
| 1   | Implementasi LayerNorm dan RMSNorm dengan NumPy    | Forward calculation           |
| 2   | Implementasi menggunakan PyTorch                   | Reference equivalence         |
| 3   | Derivasi dan implementasi backward                 | Gradient check                |
| 4   | Mean shift dan scale invariance                    | Mathematical experiments      |
| 5   | Jacobian matrix dan SVD                            | Eigenspectrum report          |
| 6   | Synthetic mean-information classification          | Information preservation test |
| 7   | Integrasikan normalization ke Transformer 2 blocks | First baseline training       |

Tujuh hari tersebut merupakan target aktivitas, bukan jaminan waktu penyelesaian. Kamu bisa memperpanjang setiap fase sampai benar-benar memahami hasilnya.

Setelah itu, baru lakukan baseline training, depth scaling, affine ablation, adaptive centering, hybrid architecture, dan confirmatory testing.

## **48. Final definition of success**

Penelitian ini berhasil apabila kamu mampu menghasilkan:

- Implementasi normalization dari scratch yang tervalidasi.
- Penjelasan matematika forward dan backward propagation.
- Pemahaman geometri representasi multidimensi.
- Framework Transformer experimental yang reproducible.
- Bukti empiris mengenai hubungan normalization dan gradient propagation.
- Analisis mengenai kapan centering membantu atau menghilangkan informasi.
- Benchmark komputasi menggunakan CPU.
- Keputusan arsitektur XN-Model yang didasarkan pada bukti.
- Repository open source dan research manuscript yang dapat diperiksa peneliti lain.

Tidak ada jaminan bahwa XN-ACNorm akan menjadi metode baru atau lebih baik daripada RMSNorm. Semua konfigurasi, timeline, threshold, dan nama experimental architecture pada blueprint ini merupakan keputusan rancangan awal yang aku usulkan, bukan hasil implementasi atau training yang sudah selesai.

**Filosofi utama X90 Research Labs sebaiknya bukan sekadar membangun model yang lebih besar, tetapi memahami, menguji, dan memperbaiki setiap mekanisme yang membuat model tersebut mampu belajar.**

Dengan begitu, bahkan penelitian terhadap satu komponen kecil seperti Layer Normalization dapat menjadi latihan riset yang lengkap: mulai dari mathematical formulation, hypothesis development, software implementation, controlled experimentation, scientific analysis, hingga architecture innovation. Itu merupakan fondasi yang dapat digunakan untuk membangun XN-Model dalam jangka panjang.
