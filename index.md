Saya menyarankan kamu membangun sebuah **Independent AI Research Program** dengan horizon 24–36 bulan. Tujuan akhirnya bukan sekadar menjadi developer yang mampu menggunakan AI, tetapi menjadi **AI Research Engineer yang mampu memahami, mengimplementasikan, mengevaluasi, dan mengembangkan algoritma kecerdasan buatan secara mandiri.**

Untuk inisiatif X90 Research Labs yang pernah kamu rencanakan, roadmap ini juga bisa dijadikan fondasi pengembangan laboratorium riset independen, dengan seluruh eksperimen, implementasi matematika, dan hasil penelitian terdokumentasi secara open-source.

Ada lima prinsip utama yang akan kita gunakan:

- **Mathematics first:** memahami persamaan dan bagaimana algoritma diturunkan.
- **Implementation from scratch:** mengimplementasikan algoritma tanpa langsung bergantung pada library tingkat tinggi.
- **Paper reproduction:** mereproduksi penelitian yang sudah dipublikasikan.
- **Original research:** menemukan permasalahan, merumuskan hipotesis, dan menguji metode baru.
- **Compute efficiency:** memaksimalkan laptop Ryzen 3 5300U, open-source software, GPU gratis, dan academic research grants.

# **1. Grand roadmap: from machine learning to collective intelligence**

## **X90 — Independent AI Research Roadmap**

Usulan program 36 bulan · Desember 2026 – November 2029Setiap fase memiliki deliverable, eksperimen, target kompetensi, dan penelitian tersendiri. Tidak harus menunggu tiga tahun untuk memulai skripsi atau mengerjakan riset orisinal.

Research phases

# **10**

Fondasi hingga collective intelligence

Target waktu belajar

# **15 jam**

Per minggu

Target paper reproduction

# **15–25**

Eksperimen berskala realistis

Target biaya layanan dasar

# **Rp0**

Local CPU + kuota gratis + grants

Saya menggunakan asumsi waktu 15 jam per minggu agar masih memungkinkan dilakukan bersamaan dengan kuliah. Target riset dapat dipercepat atau diperlambat berdasarkan kemampuan dan hasil eksperimenmu.

# **2. Standar kompetensi untuk setiap fase**

Jangan menganggap suatu algoritma sudah dikuasai hanya karena berhasil menggunakan library-nya.

Setiap algoritma harus dipelajari melalui enam tingkat penguasaan.

1. **L1 — Conceptual understanding**

   Memahami masalah yang diselesaikan algoritma dan alasan algoritma tersebut diperlukan.
2. **L2 — Mathematical understanding**

   Menurunkan persamaan, objective function, gradient, dan kompleksitas algoritma.
3. **L3 — From-scratch implementation**

   Mengimplementasikan algoritma menggunakan Python dan NumPy tanpa menggunakan fungsi model siap pakai.
4. **L4 — Framework implementation**

   Mengimplementasikan algoritma menggunakan Scikit-learn, PyTorch, atau JAX.
5. **L5 — Research reproduction**

   Membaca paper, mereproduksi eksperimen, dan membandingkan hasil dengan penelitian asli dalam skala yang memungkinkan.
6. **L6 — Original contribution**

   Mengidentifikasi keterbatasan metode, merancang hipotesis, memodifikasi algoritma, dan menguji apakah modifikasi tersebut memberikan manfaat.

Sebagai contoh, mempelajari CNN tidak berhenti pada:

```
model = torchvision.models.resnet50()
```

Kamu harus memahami bagaimana convolution bekerja:

\\[ Y\_{i,j} = \sum\_{m=0}^{K_h-1} \sum\_{n=0}^{K_w-1} X\_{i+m,j+n}W\_{m,n} \\]

Bagaimana gradient kernel dihitung:

\\[ \frac{\partial\mathcal L}{\partial W\_{m,n}} = \sum\_{i,j} \frac{\partial\mathcal L}{\partial Y\_{i,j}} X\_{i+m,j+n} \\]

Kemudian mengimplementasikan forward, backward, optimizer, training pipeline, dan membandingkannya dengan implementasi PyTorch.

**Inilah perbedaan antara roadmap AI developer biasa dan roadmap AI researcher.**

# **3. Phase 00 — Mathematical and computational foundations**

Bulan 1–3 · Desember 2026 – Februari 2027

CPU only

## **A. Linear algebra**

| Materi                         | Research relevance              |
| ------------------------------ | ------------------------------- |
| Scalar, vector, matrix, tensor | Representasi data dan parameter |
| Matrix multiplication          | Neural network                  |
| Vector spaces dan basis        | Feature representation          |
| Linear independence dan rank   | LoRA dan low-rank approximation |
| Eigenvalue dan eigenvector     | PCA, spectral methods           |
| Singular Value Decomposition   | Compression, embeddings         |
| Norms dan distance metrics     | Regularization, retrieval       |
| Orthogonality dan projection   | Optimization                    |
| Matrix calculus                | Backpropagation                 |
| Tensor operations              | Transformer                     |

Contoh hubungan SVD dengan LoRA:

\\[ W=U\Sigma V^T \\]

Low-rank approximation:

\\[ W_r=U_r\Sigma_rV_r^T \\]

Kemudian konsep low-rank adaptation:

\\[ W'=W_0+BA \\]

Dengan memahami linear algebra, kamu akan lebih mudah memahami alasan penggunaan matriks ber-rank rendah pada parameter-efficient fine-tuning.

## **B. Calculus and optimization**

Pelajari derivatives, partial derivatives, chain rule, multivariate calculus, Jacobian, Hessian, Taylor expansion, gradient descent, constrained optimization, dan convex optimization.

Objective utama:

\\[ \theta^\*=\arg\min\_\theta\mathcal L(\theta) \\]

Update parameter:

\\[ \theta\_{t+1} = \theta_t-\eta\nabla\_\theta\mathcal L \\]

Untuk Newton's method:

\\[ \theta\_{t+1} = \theta_t-H^{-1}\nabla\_\theta\mathcal L \\]

Pahami mengapa Newton's method tidak praktis diterapkan secara langsung pada model dengan miliaran parameter.

## **C. Probability, statistics, dan information theory**

| Bidang                  | Materi                                     |
| ----------------------- | ------------------------------------------ |
| Probability             | Conditional probability, Bayes theorem     |
| Distribution            | Bernoulli, Gaussian, categorical           |
| Statistics              | Expectation, variance, covariance          |
| Estimation              | MLE dan MAP                                |
| Experimental statistics | Confidence interval, hypothesis testing    |
| Information theory      | Entropy, cross-entropy, mutual information |
| Distribution comparison | KL divergence, Jensen–Shannon divergence   |
| Research evaluation     | Bootstrap, effect size, statistical power  |

Entropy:

\\[ H(P)=-\sum_xP(x)\log P(x) \\]

Cross-entropy:

\\[ H(P,Q)=-\sum_xP(x)\log Q(x) \\]

KL divergence:

\\[ D\_{\mathrm{KL}}(P\parallel Q) = \sum_xP(x)\log\frac{P(x)}{Q(x)} \\]

Ketiga konsep tersebut nantinya muncul dalam classification, LLM pre-training, knowledge distillation, reinforcement learning, dan continual learning.

## **D. Computer science foundations**

Jangan mengabaikan aspek komputasinya.

| Materi                         | Aplikasi                      |
| ------------------------------ | ----------------------------- |
| Algorithms and data structures | Efficient computation         |
| Big-O notation                 | Complexity analysis           |
| Graph theory                   | Agent communication           |
| Dynamic programming            | Reinforcement learning        |
| Operating systems              | Memory dan process management |
| Concurrency                    | Parallel agent execution      |
| Computer architecture          | CPU dan GPU computation       |
| Numerical computing            | Floating-point stability      |

## **Research lab project 01 — X90 Numerical Computing**

Bangun library kecil untuk:

```
numerical-computing/
├── linear_algebra/
├── matrix_decomposition/
├── numerical_derivatives/
├── probability/
├── statistics/
├── optimization/
├── information_theory/
├── benchmarks/
└── tests/
```

Target keluar fase ini: mampu menghitung gradient secara manual, memverifikasinya melalui finite differences, dan menjelaskan hubungan matematika tersebut dengan algoritma machine learning.

**Sumber utama:**

- [Mathematics for Machine Learning](https://mml-book.github.io/?utm_source=chatgpt.com)
- [MIT Linear Algebra — 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/?utm_source=chatgpt.com)
- [Stanford CS229](https://see.stanford.edu/Course/CS229?utm_source=chatgpt.com)

# **4. Phase 01 — Classical Machine Learning**

Bulan 4–6 · Maret – Mei 2027

CPU only

Jangan melewati classical machine learning. Banyak mekanisme dalam AI modern berasal dari statistical learning, optimization, dan probabilistic modeling.

## **A. Supervised learning**

| Algoritma           | Mathematical focus           | Implementasi       |
| ------------------- | ---------------------------- | ------------------ |
| Linear Regression   | MSE, normal equation         | NumPy              |
| Ridge Regression    | L2 regularization            | NumPy              |
| Lasso Regression    | L1 regularization            | Coordinate descent |
| Logistic Regression | Sigmoid, likelihood          | NumPy              |
| Softmax Regression  | Categorical probability      | NumPy              |
| K-Nearest Neighbors | Distance metric              | Python             |
| Naive Bayes         | Conditional probability      | NumPy              |
| Decision Tree       | Entropy, information gain    | Python             |
| Random Forest       | Bagging, variance reduction  | Python             |
| SVM                 | Maximum margin, dual problem | NumPy / SciPy      |
| Gradient Boosting   | Functional gradient          | Python             |

## **B. Unsupervised learning**

| Algoritma               | Konsep utama             |
| ----------------------- | ------------------------ |
| K-Means                 | Clustering objective     |
| DBSCAN                  | Density-based clustering |
| Hierarchical Clustering | Distance linkage         |
| PCA                     | Eigenvalue decomposition |
| Gaussian Mixture Model  | Expectation-Maximization |
| Isolation Forest        | Anomaly detection        |
| t-SNE dan UMAP          | Manifold representation  |

## **C. Statistical learning theory**

Pelajari bias-variance decomposition:

\\[ \mathbb E[(y-\hat f(x))^2] = \operatorname{Bias}^2 + \operatorname{Variance} + \sigma^2 \\]

### **Bias–variance trade-off**

Bias²VarianceExpected error

00.30.60.91.21234567

Kurva konseptual dengan irreducible noise tetap sebesar 0,1. Generalisasi deep learning modern dapat memiliki perilaku yang lebih kompleks.

Pelajari juga empirical risk minimization, cross-validation, regularization, overfitting, data leakage, calibration, class imbalance, hyperparameter optimization, dan distribution shift.

## **Research lab project 02 — ML from Scratch**

Bangun mini Scikit-learn versi sendiri.

```
from x90ml import LinearRegressionfrom x90ml import LogisticRegressionfrom x90ml import RandomForestfrom x90ml import PCAmodel = LogisticRegression(    learning_rate=0.01,    max_iterations=1000)model.fit(X_train, y_train)predictions = model.predict(X_test)
```

Gunakan Scikit-learn sebagai reference implementation untuk memastikan algoritmamu menghasilkan perilaku yang benar.

## **Mini research experiments**

| ID     | Research question                                                |
| ------ | ---------------------------------------------------------------- |
| ML-R01 | Bagaimana regularization memengaruhi generalisasi?               |
| ML-R02 | Bagaimana jumlah training data memengaruhi bias dan variance?    |
| ML-R03 | Bagaimana class imbalance memengaruhi model classification?      |
| ML-R04 | Bagaimana PCA memengaruhi accuracy dan computational efficiency? |
| ML-R05 | Bagaimana model beradaptasi terhadap concept drift?              |

ML-R05 sangat relevan dengan arah riset continual learning di masa depan.

Dataset gratis: Iris, Breast Cancer Wisconsin, Wine Quality, MNIST untuk baseline sederhana, serta dataset sintetis menggunakan NumPy dan Scikit-learn.

**Sumber:** [Stanford CS229](https://see.stanford.edu/Course/CS229?utm_source=chatgpt.com), [An Introduction to Statistical Learning](https://www.statlearning.com/?utm_source=chatgpt.com).

# **5. Phase 02 — Deep Learning and neural computation**

Bulan 7–10 · Juni – September 2027

CPU + GPU opsional

## **A. Neural network from scratch**

Mulai dengan perceptron, multilayer perceptron, activation function, loss function, forward propagation, backpropagation, dan optimizer.

Untuk satu layer:

\\[ Z^{(l)} = W^{(l)}A^{(l-1)}+b^{(l)} \\]

\\[ A^{(l)}=g(Z^{(l)}) \\]

Backward propagation:

\\[ \delta^{(l)} = (W^{(l+1)})^T\delta^{(l+1)} \odot g'(Z^{(l)}) \\]

\\[ \nabla\_{W^{(l)}}\mathcal L = \delta^{(l)}(A^{(l-1)})^T \\]

## **B. Deep learning architecture curriculum**

| Arsitektur  | Materi utama                             |
| ----------- | ---------------------------------------- |
| Perceptron  | Linear decision boundary                 |
| MLP         | Nonlinear function approximation         |
| CNN         | Convolution, pooling, spatial features   |
| LeNet       | Basic image classification               |
| ResNet      | Residual learning                        |
| RNN         | Recurrent computation                    |
| LSTM        | Gating dan long-term dependencies        |
| GRU         | Efficient recurrent architecture         |
| Seq2Seq     | Encoder-decoder                          |
| Autoencoder | Representation learning                  |
| VAE         | Probabilistic latent modeling            |
| GAN         | Adversarial learning                     |
| Diffusion   | Noise prediction dan generative modeling |
| GNN         | Message passing pada graph               |

Untuk jalur menuju agent swarm, GNN merupakan materi yang menarik karena agent dapat direpresentasikan sebagai node dan hubungan komunikasi sebagai edge.

## **C. Optimization and training dynamics**

Pelajari secara mendalam:

- SGD, Momentum, RMSProp, Adam dan AdamW.
- Learning-rate scheduling dan warmup.
- Weight initialization dan normalization.
- Vanishing dan exploding gradients.
- Dropout dan regularization.
- Gradient clipping.
- Mixed precision.
- Automatic differentiation.

## **Research lab project 03 — X90Grad**

Bangun automatic differentiation engine sederhana.

### **Computational graph**

\\[ L=\mathcal L(\sigma(wx+b),y) \\]

Targetnya membuat API seperti:

```
x = Tensor(2.0)w = Tensor(0.5, requires_grad=True)b = Tensor(0.1, requires_grad=True)prediction = (x * w + b).sigmoid()loss = binary_cross_entropy(    prediction,    target=1.0)loss.backward()print(w.grad)
```

Ini akan membuatmu benar-benar memahami bagaimana PyTorch menghitung gradient.

## **Paper reproduction targets**

| Paper                            | Eksperimen realistis        |
| -------------------------------- | --------------------------- |
| LeNet-5 (1998)                   | MNIST classification        |
| ResNet (2015)                    | ResNet kecil pada CIFAR-10  |
| LSTM (1997)                      | Sequence learning           |
| GRU / RNN Encoder-Decoder (2014) | Perbandingan GRU dengan RNN |
| Adam (2014)                      | Optimizer comparison        |
| VAE (2013)                       | MNIST latent representation |

Tidak perlu mereproduksi training skala asli setiap paper. Untuk paper besar, lakukan scaled reproduction dan dokumentasikan bagian yang berbeda.

**Sumber utama:** [Dive into Deep Learning](https://d2l.ai/?utm_source=chatgpt.com), [Stanford CS231n](https://cs231n.github.io/?utm_source=chatgpt.com), [Deep Learning Book](https://www.deeplearningbook.org/?utm_source=chatgpt.com).

# **6. Phase 03 — Transformer and foundation model research**

Bulan 11–14 · Oktober 2027 – Januari 2028

CPU + free GPU

Pada tahap ini, kamu mulai membangun model bahasa sendiri.

## **A. NLP foundations**

| Materi             | Fokus                      |
| ------------------ | -------------------------- |
| Text preprocessing | Representasi teks          |
| N-gram             | Statistical language model |
| TF-IDF             | Sparse representation      |
| Word2Vec           | Distributed representation |
| GloVe              | Co-occurrence statistics   |
| Byte Pair Encoding | Tokenization               |
| Embedding          | Dense representation       |
| Language modeling  | Sequence probability       |

## **B. Transformer architecture**

Pelajari dan implementasikan:

| Komponen                | Mathematical focus                  |
| ----------------------- | ----------------------------------- |
| Token embedding         | Matrix lookup                       |
| Positional encoding     | Positional representation           |
| RoPE                    | Rotation matrices                   |
| Query, Key, Value       | Linear projection                   |
| Self-attention          | Similarity dan weighted aggregation |
| Causal masking          | Autoregressive constraint           |
| Multi-head attention    | Parallel representation             |
| Grouped Query Attention | Efficient KV representation         |
| Feed-forward network    | Nonlinear transformation            |
| LayerNorm dan RMSNorm   | Normalization                       |
| SwiGLU                  | Gated activation                    |
| Residual connection     | Gradient flow                       |
| KV cache                | Inference optimization              |
| Mixture of Experts      | Sparse conditional computation      |

Attention:

\\[ Q=XW_Q,\quad K=XW_K,\quad V=XW_V \\]

\\[ A= \operatorname{softmax} \left( \frac{QK^T}{\sqrt{d_k}}+M \right) \\]

\\[ Z=AV \\]

## **C. LLM pre-training from scratch**

Bangun model secara bertahap.

### **Foundation model scaling ladder**

**X90-LM Tiny**

**1M**

CPU · Validate tokenizer and training pipeline

**X90-LM Small**

**10M**

CPU / GPU · Architecture and optimization experiments

**X90-LM Research**

**30M**

Free GPU · Data mixture and scaling experiments

**X90-LM Extended**

**100M**

Research GPU · Larger pre-training run if resources permit

**X90 Adapted SLM**

**500M**

Pretrained + PEFT · Continual learning and post-training

Target ukuran parameter penelitian. Ini bukan model yang sudah tersedia atau jaminan bahwa semua ukuran dapat dilatih menggunakan kuota gratis.

Untuk model yang dibuat dari nol, mulailah dengan model 1–10 juta parameter.

Untuk penelitian agent, gunakan pretrained model yang lebih kompeten. Kamu tidak perlu memaksa model hasil pre-training kecil menjadi general-purpose assistant.

## **D. Foundation model systems**

Pelajari dataset filtering, deduplication, data mixture, sequence packing, next-token prediction, perplexity, checkpointing, scaling laws, activation checkpointing, distributed training, dan inference serving.

\\[ \mathcal L\_{\mathrm{LM}} = -\frac{1}{T} \sum\_{t=1}^{T} \log P\_\theta(x_t\mid x\_{\<t}) \\]

\\[ \operatorname{PPL}=\exp(\mathcal L\_{\mathrm{LM}}) \\]

## **Research lab project 04 — X90 Language Model**

```
x90-lm/
├── tokenizer/
├── datasets/
├── architecture/
│   ├── attention.py
│   ├── rope.py
│   ├── normalization.py
│   ├── transformer.py
│   └── moe.py
├── training/
├── inference/
├── evaluation/
├── checkpoints/
└── research/
    ├── scaling_laws/
    ├── attention_variants/
    └── data_mixture/
```

## **Paper reproduction targets**

| Paper                     | Fokus                             |
| ------------------------- | --------------------------------- |
| Attention Is All You Need | Transformer                       |
| GPT-2                     | Autoregressive language modeling  |
| Chinchilla                | Scaling laws                      |
| RoFormer                  | Rotary position embedding         |
| Switch Transformers       | Mixture of Experts                |
| OLMo                      | Open foundation model development |

Dua sumber yang sangat saya rekomendasikan adalah Stanford CS336: Language Modeling from Scratch dan OLMo 2.

OLMo menarik karena menyediakan bukan hanya model weights, melainkan juga data, training code, resep eksperimen, dan intermediate checkpoints.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://cs336.stanford.edu\&sz=32)

Language Modeling from Scratch+1



# **7. Phase 04 — LLM adaptation, fine-tuning, dan post-training**

Bulan 15–18 · Februari – Mei 2028

Free GPU preferred

Di fase ini, fokusmu bergeser dari membangun model dasar menjadi mengembangkan kemampuan baru melalui pembelajaran.

## **A. Transfer learning curriculum**

Frozen

Trainable

Adapter

| Metode                 | Materi                          |
| ---------------------- | ------------------------------- |
| Feature extraction     | Frozen representation           |
| Linear probing         | Classifier learning             |
| Full fine-tuning       | Parameter adaptation            |
| Partial fine-tuning    | Layer selection                 |
| LoRA                   | Low-rank adaptation             |
| QLoRA                  | Quantized base model            |
| DoRA                   | Weight decomposition            |
| IA3                    | Learned activation scaling      |
| Prefix tuning          | Continuous prompt parameters    |
| Knowledge distillation | Teacher-student learning        |
| Continued pre-training | Domain adaptation               |
| Continual learning     | Sequential parameter adaptation |

## **B. Post-training curriculum**

Pelajari supervised fine-tuning, instruction tuning, chat templates, loss masking, preference datasets, reward modeling, DPO, rejection sampling, self-training, dan reasoning distillation.

## **C. Original implementation**

Implementasikan sendiri LoRA sebelum menggunakan PEFT.

```
import torchimport torch.nn as nnclass LoRALinear(nn.Module):    def __init__(self, base_layer, rank=4, alpha=8):        super().__init__()        self.base = base_layer        for p in self.base.parameters():            p.requires_grad = False        self.A = nn.Parameter(            torch.randn(                rank,                base_layer.in_features            ) * 0.01        )        self.B = nn.Parameter(            torch.zeros(                base_layer.out_features,                rank            )        )        self.scale = alpha / rank    def forward(self, x):        base_output = self.base(x)        adaptation = (            x @ self.A.T @ self.B.T
```

Persamaan matematisnya:

\\[ y=W_0x+\frac{\alpha}{r}BAx \\]

Gradient terhadap adapter dapat dipelajari tanpa memperbarui pretrained weight asli.

## **Research lab project 05 — X90 Adaptation Lab**

Pertanyaan eksperimen:

| ID     | Research question                                                     |
| ------ | --------------------------------------------------------------------- |
| FT-R01 | Berapa LoRA rank yang optimal untuk task tertentu?                    |
| FT-R02 | Apakah LoRA lebih efisien daripada full fine-tuning?                  |
| FT-R03 | Layer mana yang paling efektif untuk diadaptasi?                      |
| FT-R04 | Bagaimana dataset size memengaruhi kualitas fine-tuning?              |
| FT-R05 | Apakah distillation membantu model kecil memperoleh kemampuan baru?   |
| FT-R06 | Bagaimana catastrophic forgetting muncul dalam iterative fine-tuning? |

Gunakan model 135M–0,5B untuk eksperimen awal, dan model 1,5B–4B apabila mendapatkan GPU gratis yang memadai.

**Paper utama:** LoRA, QLoRA, DoRA, InstructGPT, DPO, STaR, dan Self-Rewarding Language Models.

**Sumber praktis:** Hugging Face Smol Course, yang mencakup instruction tuning, preference alignment, dan evaluasi.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face



# **8. Phase 05 — Reinforcement Learning and decision intelligence**

Bulan 19–21 · Juni – Agustus 2028

CPU + free GPU

Reinforcement learning merupakan jembatan antara neural network yang menghasilkan prediksi dan agent yang belajar mengambil keputusan.

## **A. Classical reinforcement learning**

| Materi                  | Konsep                      |
| ----------------------- | --------------------------- |
| Multi-armed bandit      | Exploration vs exploitation |
| Contextual bandit       | Context-dependent decisions |
| Markov Decision Process | State, action, reward       |
| Bellman equation        | Recursive value estimation  |
| Dynamic programming     | Value dan policy iteration  |
| Monte Carlo             | Learning from episodes      |
| Temporal Difference     | Bootstrapped learning       |
| SARSA                   | On-policy learning          |
| Q-learning              | Off-policy learning         |

Agent dimodelkan melalui:

\\[ \mathcal M=(S,A,P,R,\gamma) \\]

Objective:

\\[ J(\pi)= \mathbb E\_\pi \left[ \sum\_{t=0}^{T}\gamma^tr_t \right] \\]

Bellman optimality equation:

\\[ Q^\*(s,a) = \mathbb E \left[ r+\gamma\max\_{a'}Q^\*(s',a') \right] \\]

Q-learning update:

\\[ Q(s,a)\leftarrow Q(s,a)+\alpha \left[ r+\gamma\max\_{a'}Q(s',a')-Q(s,a) \right] \\]

## **B. Deep reinforcement learning**

Setelah menguasai tabular RL, lanjutkan ke:

| Algoritma          | Fokus                                          |
| ------------------ | ---------------------------------------------- |
| DQN                | Neural value approximation                     |
| Double DQN         | Overestimation bias                            |
| REINFORCE          | Policy gradient                                |
| Actor-Critic       | Policy dan value learning                      |
| A2C                | Advantage estimation                           |
| PPO                | Stable policy optimization                     |
| SAC                | Maximum entropy RL                             |
| GRPO               | Group-relative policy optimization             |
| Offline RL         | Learning from existing experience              |
| Imitation learning | Learning from demonstrations                   |
| RLVR               | Reinforcement learning with verifiable rewards |

## **Research lab project 06 — X90 RL Laboratory**

### **Agent–environment interaction**

Bangun environment sendiri terlebih dahulu:

```
environments/
├── multi_armed_bandit.py
├── grid_world.py
├── maze.py
├── resource_allocation.py
├── inventory_management.py
└── service_recovery.py
```

Kemudian implementasikan Q-learning, DQN, REINFORCE, dan PPO.

Tidak perlu menggunakan LLM dalam semua eksperimen RL. Grid World dan CartPole dapat memberikan pemahaman yang jauh lebih jelas terhadap perilaku algoritma dengan biaya komputasi rendah.

## **Reproduction targets**

- DQN — Playing Atari with Deep Reinforcement Learning.
- REINFORCE — Simple Statistical Gradient-Following Algorithms.
- PPO — Proximal Policy Optimization Algorithms.
- DeepSeekMath — GRPO.
- DeepSeek-R1 — Reasoning reinforcement learning.

Untuk DeepSeek-R1, reproduksi mekanisme reward dan policy improvement pada model kecil, bukan seluruh proses training model aslinya.

**Sumber utama:** [Reinforcement Learning: An Introduction — Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com), [OpenAI Spinning Up](https://spinningup.openai.com/?utm_source=chatgpt.com), [Gymnasium](https://gymnasium.farama.org/?utm_source=chatgpt.com).

# **9. Phase 06 — Agentic Intelligence**

Bulan 22–24 · September – November 2028

CPU inference + GPU opsional

Pada fase ini, kamu membangun agent runtime sendiri. Jangan langsung menjadikan LangChain atau LangGraph sebagai fondasi utama penelitian sebelum memahami bagaimana agent loop bekerja.

## **A. Agent architecture**

Secara umum:

\\[ \mathcal A= (\theta,P,M,T,E,V) \\]

| Komponen     | Fungsi                        |
| ------------ | ----------------------------- |
| \\(\theta\\) | Language model                |
| \\(P\\)      | Planning dan policy           |
| \\(M\\)      | Working dan persistent memory |
| \\(T\\)      | Tools                         |
| \\(E\\)      | Environment                   |
| \\(V\\)      | Verification mechanism        |

## **B. Agent research curriculum**

| Bidang       | Teknik                                            |
| ------------ | ------------------------------------------------- |
| Reasoning    | ReAct, self-consistency                           |
| Planning     | Search, task decomposition, hierarchical planning |
| Tool use     | Function calling, schema validation               |
| Retrieval    | BM25, dense retrieval, reranking                  |
| Memory       | Episodic, semantic, procedural                    |
| Reflection   | Failure analysis dan self-correction              |
| Execution    | State machines, DAG, dynamic workflows            |
| Verification | Unit test, simulator, independent checker         |
| Security     | Sandboxing, prompt injection defense              |
| Evaluation   | Task success, action validity, cost               |

## **C. Build your own agent runtime**

```
class Agent:    def __init__(        self,        model,        tools,        memory,        verifier,        max_steps=10    ):        self.model = model        self.tools = tools        self.memory = memory        self.verifier = verifier        self.max_steps = max_steps    def run(self, task, environment):        trajectory = []        experiences = self.memory.retrieve(task)        for step in range(self.max_steps):            observation = environment.observe()            action = self.model.plan(                task=task,                observation=observation,                experiences=experiences,                trajectory=trajectory            )            result = self.tools.execute(                action,                environment
```

Ini merupakan kerangka konseptual. Implementasi lengkap harus menambahkan authorization, tool validation, timeout, exception handling, dan pemisahan environment state antar-episode.

## **Research lab project 07 — X90 Agent Runtime**

Bangun beberapa arsitektur untuk dibandingkan.

| Baseline | Arsitektur                |
| -------- | ------------------------- |
| A0       | Direct LLM response       |
| A1       | Tool-use agent            |
| A2       | ReAct agent               |
| A3       | Plan-and-execute agent    |
| A4       | Retrieval-augmented agent |
| A5       | Reflection-based agent    |
| A6       | Verification-guided agent |

Paper utama pada fase ini adalah [ReAct](https://arxiv.org/abs/2210.03629?utm_source=chatgpt.com), Toolformer, Tree of Thoughts, Reflexion, dan Agent Workflow Memory.

ReAct secara khusus menggabungkan reasoning dan tindakan sehingga model dapat memperbarui rencana berdasarkan interaksi dengan lingkungan.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



# **10. Phase 07 — Self-Evolving Intelligence**

Bulan 25–28 · Desember 2028 – Maret 2029

Primary research track

Ini adalah fase penelitian yang paling relevan dengan topik skripsi yang sebelumnya kita diskusikan.

Tujuannya bukan sekadar membangun agent dengan memory, tetapi membangun agent yang mampu memperoleh peningkatan kemampuan yang persisten dari pengalaman.

## **A. Research taxonomy**

| Learning mechanism     | Komponen yang berubah       |
| ---------------------- | --------------------------- |
| In-context adaptation  | Current context             |
| Episodic learning      | Experience memory           |
| Semantic consolidation | Reusable knowledge          |
| Procedural learning    | Skills dan workflow         |
| Policy learning        | Action selection parameters |
| Parametric learning    | LLM atau adapter weights    |
| Meta-learning          | Learning strategy           |
| Architecture evolution | Agent structure             |

## **B. Continual learning**

Pelajari empat permasalahan utama: catastrophic forgetting, stability-plasticity dilemma, distribution shift, dan knowledge transfer.

Model pada learning round \\(t\\):

\\[ \theta_t \\]

Dataset baru:

\\[ D_t \\]

Update model:

\\[ \theta\_{t+1} = \operatorname{Train} (\theta_t,D_t) \\]

Namun, kita tidak hanya ingin:

\\[ \mathcal L\_{\text{new}}(\theta\_{t+1}) < \mathcal L\_{\text{new}}(\theta_t) \\]

Kita juga ingin kemampuan sebelumnya tetap dipertahankan.

\\[ \mathcal L\_{\text{old}}(\theta\_{t+1}) - \mathcal L\_{\text{old}}(\theta_t) \leq\epsilon \\]

Pelajari Experience Replay, Elastic Weight Consolidation, Gradient Episodic Memory, LwF, regularization, dan adapter-based continual learning.

## **C. Proposed original research — Learning When to Learn**

## **X90 Self-Evolving Intelligence Architecture**

Agent memiliki mekanisme pembelajaran pada tiga level:

\\[ \mathcal A_t=(\theta_0,\phi_t,\psi_t,M_t) \\]

Dengan \\(\theta_0\\) sebagai frozen foundation model, \\(\phi_t\\) sebagai LoRA parameters, \\(\psi_t\\) sebagai lightweight policy parameters, dan \\(M_t\\) sebagai persistent memory.

Learning controller menentukan:

\\[ a^\*= \arg\max_a \left[ \mathbb E(\Delta R\mid a) -\lambda C(a) -\mu F(a) \right] \\]

Pertanyaan ilmiahnya adalah kapan sebuah pengalaman lebih efektif disimpan dalam memory, kapan cukup digunakan untuk memperbaiki policy, dan kapan perlu dikonsolidasikan ke parameter LLM.

## **D. Research hypotheses**

| Hipotesis | Pengujian                                                                          |
| --------- | ---------------------------------------------------------------------------------- |
| H1        | Memory learning menghasilkan adaptasi awal lebih cepat                             |
| H2        | Parametric learning mengurangi ketergantungan pada retrieval                       |
| H3        | Independent verification mengurangi error accumulation                             |
| H4        | Experience replay mengurangi catastrophic forgetting                               |
| H5        | Adaptive learning controller mengurangi biaya training dibandingkan fixed schedule |

Semua hipotesis tersebut harus diuji, bukan dianggap sebagai hasil yang pasti.

## **E. Literature reproduction**

| Paper                                                                                     | Fokus                              |
| ----------------------------------------------------------------------------------------- | ---------------------------------- |
| [STaR](https://arxiv.org/abs/2203.14465?utm_source=chatgpt.com)                           | Iterative reasoning self-training  |
| [Reflexion](https://arxiv.org/abs/2303.11366?utm_source=chatgpt.com)                      | Non-parametric experience learning |
| [ExpeL](https://arxiv.org/abs/2308.10144?utm_source=chatgpt.com)                          | Experiential learning              |
| [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020?utm_source=chatgpt.com) | Self-generated reward              |
| [ReasoningBank](https://arxiv.org/abs/2509.25140?utm_source=chatgpt.com)                  | Reusable reasoning memory          |
| [Elastic Weight Consolidation](https://arxiv.org/abs/1612.00796?utm_source=chatgpt.com)   | Catastrophic forgetting            |
| [Gradient Episodic Memory](https://arxiv.org/abs/1706.08840?utm_source=chatgpt.com)       | Continual learning                 |

Reflexion dan ReasoningBank merupakan baseline penting karena keduanya memanfaatkan feedback pengalaman untuk membantu keputusan agent berikutnya.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



# **11. Phase 08 — Multi-Agent Systems and Swarm Intelligence**

Bulan 29–32 · April – Juli 2029

Advanced research

Sebelum mempelajari LLM swarm, kamu harus membedakan tiga bidang yang sering dicampuradukkan.

| Bidang                                    | Fokus                                               |
| ----------------------------------------- | --------------------------------------------------- |
| Classical swarm intelligence              | Collective behavior dan distributed optimization    |
| Multi-Agent Reinforcement Learning (MARL) | Banyak policy yang belajar dalam shared environment |
| LLM multi-agent systems                   | Banyak language agents yang berkolaborasi           |

Ketiganya saling berhubungan, tetapi tidak identik.

## **A. Classical swarm intelligence**

Pelajari:

| Algoritma                   | Konsep                         |
| --------------------------- | ------------------------------ |
| Particle Swarm Optimization | Collective search              |
| Ant Colony Optimization     | Pheromone-based optimization   |
| Boids                       | Local interaction dan flocking |
| Artificial Bee Colony       | Distributed exploration        |
| Genetic Algorithms          | Selection dan evolution        |
| Evolution Strategies        | Population-based optimization  |

Pada Particle Swarm Optimization:

\\[ v_i^{t+1} = \omega v_i^t +c_1r_1(p_i-x_i^t) +c_2r_2(g-x_i^t) \\]

\\[ x_i^{t+1}=x_i^t+v_i^{t+1} \\]

### **Visualisasi konsep swarm convergence**

Jumlah particle

**20**



Ilustrasi tingkat konvergensi

**60%**



Visualisasi konseptual perpindahan populasi menuju optimum, bukan simulasi numerik algoritma PSO.

Semua algoritma klasik ini dapat dipelajari menggunakan CPU tanpa GPU.

## **B. Multi-Agent Reinforcement Learning**

Agent tunggal:

\\[ a_t\sim\pi(a\mid s_t) \\]

Multi-agent:

\\[ \mathbf a_t=(a_t^1,a_t^2,\ldots,a_t^n) \\]

Masing-masing agent memiliki policy:

\\[ a_t^i\sim\pi_i(a^i\mid o_t^i) \\]

Pelajari Markov Games, Dec-POMDP, cooperative learning, competitive learning, shared rewards, credit assignment, centralized training decentralized execution (CTDE), independent Q-learning, QMIX, MADDPG, MAPPO, dan emergent communication.

Gunakan PettingZoo sebagai framework environment dan [MPE2](https://mpe2.farama.org/?utm_source=chatgpt.com) untuk multi-agent particle environments. MPE2 merupakan package penerus lingkungan MPE yang sebelumnya tersedia langsung di PettingZoo.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pettingzoo.farama.org\&sz=32)

pettingzoo.farama.org+1



## **C. LLM agent swarm**

Representasikan swarm sebagai graph:

\\[ G=(V,E) \\]

Dengan \\(V\\) sebagai kumpulan agent dan \\(E\\) sebagai hubungan komunikasi.

### **Agent topology explorer**

CentralizedRingFully connected

Jumlah worker agent

**5**



Communication edges

# **5**

Topology complexity

# **O(n)**

Jumlah edge teoretis, bukan jumlah LLM calls aktual. Topologi centralized memiliki satu coordinator tambahan.

Penelitian GPTSwarm merepresentasikan language agents sebagai graph yang prompt dan konektivitasnya dapat dioptimasi. Ini merupakan referensi yang sangat relevan untuk mengembangkan swarm yang dapat memperbaiki struktur kolaborasinya.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



## **D. Original research direction — Adaptive self-evolving swarm**

Tujuan akhirnya adalah sistem yang dapat belajar:

- Agent mana yang diperlukan untuk suatu tugas.
- Kapan agent harus berkolaborasi.
- Bagaimana knowledge dibagikan.
- Kapan komunikasi tidak lagi memberikan manfaat.
- Kapan suatu tugas cukup diselesaikan single agent.
- Bagaimana pengalaman kolektif digunakan untuk memperbaiki agent individual.

Objective:

\\[ \max\_{G,\pi,M,\phi} \mathbb E[R] -\lambda C -\mu F -\beta C\_{\mathrm{comm}} \\]

Di mana \\(C\_{\mathrm{comm}}\\) adalah biaya komunikasi, sedangkan \\(F\\) adalah penalti kehilangan kemampuan sebelumnya.

## **Research lab project 09 — X90 Swarm Intelligence**

| Experiment | Fokus                                         |
| ---------- | --------------------------------------------- |
| SW-R01     | Single-agent vs multi-agent                   |
| SW-R02     | Centralized vs decentralized                  |
| SW-R03     | Static vs adaptive topology                   |
| SW-R04     | Individual memory vs shared memory            |
| SW-R05     | Fixed agent count vs adaptive agent count     |
| SW-R06     | Collective experience consolidation           |
| SW-R07     | Self-evolving swarm under compute constraints |

Untuk laptopmu, mulai dari tiga sampai lima agent logis yang berbagi satu model inference server. Agent tidak harus berupa lima LLM berbeda yang dimuat secara bersamaan ke RAM.

# **12. Phase 09 — Original Research, publication and production**

Bulan 33–36 · Agustus – November 2029

Research consolidation

Pada tahap akhir, integrasikan seluruh hasil penelitian menjadi platform modular.

# **X90 Research Intelligence Platform**

Usulan ekosistem riset jangka panjang. GRAPH dapat menjadi platform untuk mengintegrasikan eksperimen AI dan scientific computing.

Tujuan akhirnya bukan membuat framework besar demi framework itu sendiri. Setiap modul harus menjawab kebutuhan penelitian, mempunyai benchmark, dokumentasi, dan pengujian yang jelas.

# **13. Master schedule 36 bulan**

Berikut jadwal yang lebih konkret.

| Bulan | Fokus utama                           | Deliverable                                  |
| ----- | ------------------------------------- | -------------------------------------------- |
| 1     | Linear algebra                        | Matrix computation library                   |
| 2     | Calculus dan optimization             | Gradient descent engine                      |
| 3     | Probability dan statistics            | Statistical experiment library               |
| 4     | Regression dan classification         | ML supervised library                        |
| 5     | Trees, ensemble, SVM                  | ML benchmark                                 |
| 6     | Unsupervised dan statistical learning | ML research report                           |
| 7     | MLP dan automatic differentiation     | X90Grad v0.1                                 |
| 8     | CNN dan ResNet                        | Vision training pipeline                     |
| 9     | RNN, LSTM, GRU                        | Sequence modeling framework                  |
| 10    | Generative models dan GNN             | Deep learning research report                |
| 11    | NLP dan tokenizer                     | Custom tokenizer                             |
| 12    | Attention dan Transformer             | Transformer from scratch                     |
| 13    | GPT dan pre-training                  | X90-LM Tiny                                  |
| 14    | Scaling laws dan inference            | LLM training benchmark                       |
| 15    | Transfer learning                     | Feature extraction benchmark                 |
| 16    | LoRA, QLoRA dan PEFT                  | Adaptation engine                            |
| 17    | SFT, DPO, distillation                | Post-trained model                           |
| 18    | Iterative self-training               | Self-improving SLM pilot                     |
| 19    | Bandit, MDP, Bellman                  | RL environment                               |
| 20    | DQN, Actor-Critic, PPO                | RL training library                          |
| 21    | RLVR dan GRPO                         | Reasoning optimization pilot                 |
| 22    | Agent execution                       | Agent runtime                                |
| 23    | RAG, retrieval dan memory             | Experience-based agent                       |
| 24    | Planning dan verification             | Verified task benchmark                      |
| 25    | Continual learning                    | Sequential learning framework                |
| 26    | Memory consolidation                  | Self-evolving agent                          |
| 27    | Continual LoRA dan replay             | Parametric learning engine                   |
| 28    | Adaptive learning allocation          | Hybrid agent research report                 |
| 29    | PSO, ACO dan graph theory             | Classical swarm simulator                    |
| 30    | MARL dan Markov Games                 | Multi-agent RL benchmark                     |
| 31    | LLM multi-agent systems               | LLM agent swarm                              |
| 32    | Adaptive topology                     | Self-evolving swarm prototype                |
| 33    | Computational optimization            | Resource-efficient runtime                   |
| 34    | Ablation dan statistical analysis     | Consolidated experiment results              |
| 35    | Production prototype                  | Versioned deployment                         |
| 36    | Publication dan documentation         | Research paper draft dan open-source release |

# **14. Jangan menunggu tiga tahun untuk memulai skripsi**

Karena kamu sudah berada di pertengahan masa kuliah S1, saya tidak menyarankan menjadikan roadmap 36 bulan sebagai prerequisite sebelum mulai skripsi.

Jalankan dua jalur secara bersamaan.

### **Parallel research tracks**

Jalur skripsi dipercepat melalui pretrained models dan penelitian yang terfokus, sementara fondasi teoretis terus dipelajari.

## **Accelerated thesis track: 12 bulan**

| Bulan | Aktivitas                                               |
| ----- | ------------------------------------------------------- |
| 1     | Systematic literature review dan pemilihan research gap |
| 2     | Local inference dan hardware benchmarking               |
| 3     | Agent environment dan deterministic verifier            |
| 4     | Static agent dan Reflexion baseline                     |
| 5     | Persistent memory dan retrieval                         |
| 6     | Continual LoRA pilot                                    |
| 7     | Experience replay dan forgetting analysis               |
| 8     | Adaptive learning controller                            |
| 9     | Comparative experiments                                 |
| 10    | Ablation dan statistical testing                        |
| 11    | Production demonstration                                |
| 12    | Thesis writing dan research paper draft                 |

Jalur 12 bulan ini merupakan usulan yang perlu diselaraskan dengan kalender skripsi kampus dan persetujuan dosen pembimbing.

Judul sementara:

**Learning When to Learn: Resource-Efficient Parametric and Non-Parametric Adaptation in Self-Evolving Language Agents**

Swarm bisa menjadi penelitian lanjutan setelah metode self-improvement single agent terbukti.

# **15. Research methodology — bagaimana melakukan penelitian sendiri?**

Setiap proyek penelitian harus melalui siklus ilmiah berikut.

## **Standar setiap eksperimen**

| Elemen               | Persyaratan                                      |
| -------------------- | ------------------------------------------------ |
| Hypothesis           | Dapat diuji dan dapat ditolak                    |
| Baseline             | Metode pembanding yang relevan                   |
| Independent variable | Variabel yang sengaja diubah                     |
| Dependent variable   | Hasil yang diukur                                |
| Control variables    | Faktor yang dipertahankan tetap                  |
| Dataset              | Provenance, license, train/validation/test split |
| Computational budget | CPU time, GPU hours, token count                 |
| Random seed          | Dicatat dan diuji pada beberapa seed             |
| Metrics              | Disesuaikan dengan research question             |
| Statistical analysis | Confidence interval dan effect size              |
| Reproducibility      | Code, config, environment, checkpoint            |
| Limitations          | Kelemahan dan batas generalisasi                 |

Misalnya kamu mengusulkan adaptive learning controller.

Jangan hanya menunjukkan bahwa:

\\[ SR\_{\text{proposed}}>SR\_{\text{baseline}} \\]

Tetapi juga ukur:

\\[ \Delta SR= SR\_{\text{proposed}}-SR\_{\text{baseline}} \\]

\\[ \Delta C= C\_{\text{proposed}}-C\_{\text{baseline}} \\]

\\[ \text{Efficiency} = \frac{\text{Verified successes}} {\text{Computational resources}} \\]

Apabila metode baru lebih lambat, lebih mahal, atau tidak memberikan peningkatan signifikan, laporkan juga. Negative results merupakan bagian dari penelitian.

# **16. Research infrastructure dengan biaya Rp0**

Laptop Lenovo Ryzen 3 5300U milikmu cukup dijadikan development workstation dan research control center.

### **Independent research infrastructure**

## **Platform yang digunakan**

| Platform                                                                                | Fungsi                             | Benefit                                      |
| --------------------------------------------------------------------------------------- | ---------------------------------- | -------------------------------------------- |
| Local CPU                                                                               | Mathematics, ML, small DL, RL      | Tanpa biaya layanan                          |
| [GitHub Education](https://education.github.com/pack?utm_source=chatgpt.com)            | Source code dan developer benefits | Student verification                         |
| AMD Developer Cloud                                                                     | GPU training                       | $100 kredit awal bagi pemohon yang disetujui |
| Modal                                                                                   | Programmatic GPU jobs              | $30 compute credit/bulan pada Starter        |
| Kaggle                                                                                  | Notebook GPU                       | Free quota                                   |
| Google Colab                                                                            | Notebook GPU/TPU                   | Free quota                                   |
| [Azure for Students](https://azure.microsoft.com/free/students/?utm_source=chatgpt.com) | Backend deployment                 | Student credits                              |
| [Hugging Face](https://huggingface.co/?utm_source=chatgpt.com)                          | Model dan dataset registry         | Public repository                            |
| SQLite                                                                                  | Research data dan memory           | Open-source                                  |
| MLflow                                                                                  | Experiment tracking                | Local self-hosted                            |
| Zotero                                                                                  | Literature management              | Gratis untuk penggunaan dasar                |
| LaTeX                                                                                   | Scientific writing                 | Open-source                                  |

AMD dan Modal menyediakan benefit komputasi sebagaimana tercantum pada halaman resminya saat ini. Kaggle dan Colab menyediakan komputasi gratis dengan pembatasan penggunaan.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.amd.com\&sz=32)

AMD+3



Karena roadmap ini berlangsung sampai 2029, jangan menjadikan nominal cloud credits saat ini sebagai jaminan jangka panjang. Ketersediaan program harus diperiksa kembali ketika eksperimen akan dijalankan.

## **Compute budget estimator**

### **Mini language model training calculator**

Jumlah parameter model

1M

10M

30M

100M

Training token

**10 juta**



Effective compute throughput

**1.00 TFLOPS**



Training compute

# **6.00e+14**

FLOPs

Estimasi durasi teoritis

# **10.0 menit**

\\[ C\approx6ND \\]

Throughput merupakan asumsi, bukan benchmark Ryzen 3 5300U. Estimasi menggunakan dense-model approximation dan tidak menghitung seluruh overhead training.

Aturan penting: gunakan CPU untuk sebanyak mungkin development dan debugging, lalu gunakan GPU credits hanya untuk eksperimen yang sudah siap. Tetapkan batas pengeluaran nol; apabila platform tidak mendukung hard spending limit yang memadai, jangan aktifkan penggunaan berbayar.

# **17. Research repositories**

Saya menyarankan membuat organisasi GitHub dengan struktur berikut sebagai bagian dari X90 Research Labs.

```
X90-labs/
│
├── research-roadmap
├── research-notes
├── research-papers
├── research-benchmarks
│
├── x90-math
├── x90-ml
├── x90-grad
├── x90-deep-learning
├── x90-transformers
├── x90-lm
├── x90-tokenizers
├── x90-peft
├── x90-reinforcement-learning
├── x90-agents
├── x90-continual-learning
├── x90-self-evolving-agents
├── x90-marl
├── x90-swarm
│
└── graph-research-platform
```

Jangan langsung membuat semua repository. Buat ketika masing-masing proyek penelitian dimulai.

Setiap repository sebaiknya memiliki struktur standar.

```
research-project/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
│
├── docs/
│   ├── mathematics.md
│   ├── algorithm.md
│   ├── architecture.md
│   └── limitations.md
│
├── src/
├── tests/
├── datasets/
├── configs/
├── notebooks/
├── benchmarks/
├── experiments/
│   ├── baselines/
│   ├── proposed/
│   └── ablations/
│
├── results/
├── figures/
└── paper/
```

## **Research experiment record**

Setiap eksperimen harus memiliki identitas dan konfigurasi yang jelas.

```
experiment_id: X90-FT-R001

research_question:
  Does LoRA rank affect learning efficiency?

hypothesis:
  A lower rank can achieve comparable accuracy
  with lower computational cost.

model:
  name: Qwen2.5-0.5B
  revision: pinned_checkpoint

training:
  method: lora
  rank: 4
  learning_rate: 0.0001
  epochs: 2
  seed: 42

dataset:
  train: train.jsonl
  validation: validation.jsonl
  test: test.jsonl

compute:
  device: cpu
  max_runtime_minutes: 120

metrics:
  - task_success_rate
  - training_time
  - peak_memory
  - knowledge_retention
```

Dengan demikian, eksperimen dapat diulang tanpa harus mengingat konfigurasi secara manual.

# **18. Paper reading system**

Target akhirnya adalah memiliki personal research knowledge base.

Karena kamu juga sedang mengembangkan BeLearning sebagai structured learning platform, kamu dapat menjadikannya tempat untuk menulis penjelasan matematika, implementasi algoritma, paper review, serta dokumentasi hasil eksperimenmu sendiri.

## **Core reading curriculum**

| Bidang                 | Paper atau referensi                                    |
| ---------------------- | ------------------------------------------------------- |
| Mathematics            | Mathematics for Machine Learning                        |
| Classical ML           | An Introduction to Statistical Learning                 |
| Deep Learning          | Deep Learning, Goodfellow et al.                        |
| CNN                    | Gradient-Based Learning Applied to Document Recognition |
| Residual Learning      | Deep Residual Learning for Image Recognition            |
| Recurrent Network      | Long Short-Term Memory                                  |
| NLP                    | Efficient Estimation of Word Representations            |
| Transformer            | Attention Is All You Need                               |
| Language Model         | Language Models are Unsupervised Multitask Learners     |
| Scaling                | Training Compute-Optimal Large Language Models          |
| Open LLM               | The Llama 3 Herd of Models, OLMo                        |
| PEFT                   | LoRA, QLoRA                                             |
| Alignment              | InstructGPT, DPO                                        |
| Reinforcement Learning | Sutton & Barto                                          |
| Deep RL                | DQN, PPO                                                |
| Reasoning              | STaR, DeepSeek-R1                                       |
| Agentic AI             | ReAct, Toolformer                                       |
| Self-improvement       | Reflexion, ExpeL                                        |
| Continual Learning     | EWC, GEM                                                |
| Self-evolution         | ReasoningBank                                           |
| MARL                   | QMIX, MAPPO                                             |
| Agent swarm            | GPTSwarm                                                |
| Workflow optimization  | AFlow                                                   |

## **Paper review template**

Gunakan struktur yang sama setiap membaca paper.

```
# Paper Title

## 1. Bibliographic Information

## 2. Research Problem

## 3. Previous Approaches

## 4. Proposed Contribution

## 5. Mathematical Formulation

## 6. Algorithm

## 7. Architecture

## 8. Dataset

## 9. Training Method

## 10. Evaluation Metrics

## 11. Experimental Results

## 12. Ablation Study

## 13. Limitations

## 14. Reproduction Plan

## 15. Potential Research Gap

## 16. My Own Hypothesis
```

Target bukan membaca ratusan paper secara dangkal. Lebih baik membaca lebih sedikit paper tetapi mampu menjelaskan formulasi matematisnya, mereproduksi metode utama, dan mengidentifikasi keterbatasannya.

# **19. Weekly research schedule**

### **Personal research workload planner**

Waktu riset per minggu

**15 jam**



Mathematics & theory

**3.75 jam**

From-scratch implementation

**4.50 jam**

Paper reading

**2.25 jam**

Research experiments

**3.00 jam**

Documentation & writing

**1.50 jam**

Research hours / year

# **720**

Research hours / 3 years

# **2160**

Asumsi 48 minggu aktif per tahun, dengan empat minggu untuk istirahat atau kebutuhan akademik lainnya.

Contoh jadwal 15 jam per minggu:

| Hari   | Aktivitas                 | Durasi |
| ------ | ------------------------- | ------ |
| Senin  | Mathematics               | 2 jam  |
| Selasa | Algorithm implementation  | 2 jam  |
| Rabu   | Paper reading             | 2 jam  |
| Kamis  | Implementation            | 2 jam  |
| Jumat  | Theory dan research notes | 2 jam  |
| Sabtu  | Experiment dan evaluation | 4 jam  |
| Minggu | Weekly research report    | 1 jam  |

# **20. Master research dashboard**

Gunakan checklist berikut sebagai target kompetensi utama selama program penelitian.

## **X90 Research Mastery Tracker**

**0/50**

0% total mastery progress

00\. Mathematical foundations0/5 completed

Linear algebra and matrix calculus

Probability and statistics

Information theory

Numerical optimization

Graph theory

01\. Machine Learning0/5 completed

02\. Deep Learning0/5 completed

03\. Large Language Models0/5 completed

04\. Fine-tuning & Post-training0/5 completed

05\. Reinforcement Learning0/5 completed

06\. Agentic Intelligence0/5 completed

07\. Self-Evolving Agents0/5 completed

08\. Multi-Agent & Swarm0/5 completed

09\. Original Research0/5 completed

&#x20;Copy research progressSalin hasil checklist ke repository atau research journal untuk menyimpan progres secara persisten.

# **21. Rencana 30 hari pertama**

Jangan memulai dengan membuat semua platform, dashboard, framework, dan agent sekaligus.

Mulai dengan dua target: membangun fondasi matematika dan menjalankan proof-of-concept self-improving agent kecil.

| Hari  | Main track                            | Thesis track                   |
| ----- | ------------------------------------- | ------------------------------ |
| 1–3   | Setup research environment            | Hardware profiling             |
| 4–7   | Vector dan matrix computation         | Local SLM inference            |
| 8–10  | Matrix multiplication dan derivatives | Build simulated environment    |
| 11–14 | Gradient descent                      | Static agent baseline          |
| 15–17 | Probability dan distributions         | Outcome verifier               |
| 18–21 | Cross-entropy dan KL divergence       | SQLite experience memory       |
| 22–24 | Linear Regression from scratch        | Experience retrieval           |
| 25–27 | Logistic Regression from scratch      | Compare static vs memory agent |
| 28–30 | Mathematical research report          | Thesis feasibility report      |

## **Environment setup**

```
mkdir -p ~/research/x90-labs

cd ~/research/x90-labs

mkdir -p \
  mathematics \
  machine-learning \
  deep-learning \
  language-models \
  reinforcement-learning \
  agents \
  research-notes \
  experiments

python3 -m venv .venv

source .venv/bin/activate

pip install \
  numpy \
  scipy \
  pandas \
  matplotlib \
  scikit-learn \
  jupyterlab \
  pytest \
  sympy \
  psutil
```

Gunakan environment terpisah ketika memasuki PyTorch atau LLM training agar dependency setiap proyek dapat dikelola secara reproducible.

## **Target akhir bulan pertama**

Repository penelitian utama tersedia

Implementasi gradient descent dari nol

Implementasi Linear dan Logistic Regression

Local LLM inference berhasil dijalankan

CPU dan RAM benchmark terdokumentasi

Simulated agent environment tersedia

Static dan memory-based agent dibandingkan

Minimal satu mathematical research note ditulis

Proposal awal skripsi dirumuskan

Pendaftaran GPU credits dan student benefits dilakukan

# **22. Target akhir research program**

## **Expected Research Portfolio**

Algorithm implementations

# **50+**

Paper reviews

# **100+**

Paper reproductions

# **15–25**

Controlled experiments

# **100+**

Original research projects

# **3–5**

Research paper drafts

# **1–3**

Integrated AI research platform

# **1**

Target research hours

# **2.160**

Target aspiratif untuk 36 bulan pada 15 jam per minggu. Publikasi, novelty, dan keberhasilan model tetap bergantung pada kualitas hasil penelitian.

## **Long-term research mission**

Saya akan merumuskan arah X90 Research Labs seperti ini:

> **Understanding intelligence from first principles, developing computational learning systems, and researching how artificial intelligence can continuously learn, adapt, and collaborate under limited resources.**

Arah risetnya berkembang secara konsisten:

Hal terpenting dalam keseluruhan roadmap ini adalah **jangan hanya belajar bagaimana model menghasilkan kecerdasan, tetapi juga bagaimana kecerdasan tersebut dapat terus dipelajari, dipertahankan, diverifikasi, dikembangkan, dan dibagikan.**

Keterbatasan hardware, keterbatasan biaya, catastrophic forgetting, serta efisiensi pembelajaran tidak harus menjadi hambatan yang dihindari. Semua itu bisa menjadi objek penelitianmu sendiri.

Untuk permulaan, jadikan **Resource-Efficient Self-Evolving Intelligence** sebagai fokus utama riset jangka panjang. Machine learning, deep learning, LLM, reinforcement learning, dan agent swarm menjadi fondasi ilmiah untuk mencapai arah tersebut.&#x20;
