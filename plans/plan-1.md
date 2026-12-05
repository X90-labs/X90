# **X90 Research Labs — XN-Embed Research & Experiment Blueprint**

**Research project:** XN-Embed

**Research title:** Structured Higher-Order Tensor Representation Learning for Efficient and Compositional Semantic Retrieval

**Research domain:** Representation Learning, Natural Language Processing, Information Retrieval, Tensor Algebra, Efficient Deep Learning.

**Target penelitian:** Mengembangkan dan mengevaluasi arsitektur embedding berbasis structured tensor yang mampu mempertahankan hubungan semantik lebih baik dibandingkan single-vector embedding, dengan anggaran penyimpanan dan komputasi yang terkontrol.

**Target durasi:** 12 minggu untuk penelitian pertama, dilanjutkan pengembangan jangka panjang apabila hipotesis didukung hasil eksperimen.

**Target biaya awal:** Rp0 di luar perangkat, listrik, dan koneksi internet yang sudah tersedia.

Penelitian ini dapat menjadi salah satu fondasi pengembangan XN-Model di bawah X90 Research Labs. Kita tidak perlu langsung membangun foundation model dari nol. Kita mulai dengan meneliti bagaimana model merepresentasikan pengetahuan.

# **1. Research vision**

Pertanyaan fundamental yang ingin dijawab:

> Apakah representasi semantik berbentuk structured higher-order tensor mampu menghasilkan pemahaman hubungan antarkonsep yang lebih baik daripada representasi vektor konvensional dengan jumlah elemen yang sama?

CONVENTIONAL APPROACH

Natural language

Transformer encoder

Global pooling

PROPOSED XN-EMBED APPROACH

Natural language

Contextual Transformer encoder

Semantic aspects

Relational structure

Contextual features

Structured tensor binding

Factorized semantic tensor

Efficient retrieval

Structured reasoning

Seluruh komponen pada arsitektur XN-Embed merupakan proposal yang perlu diuji, bukan kemampuan yang sudah terbukti.

# **2. Research questions dan hipotesis**

| ID  | Research question                                                                                                                |
| --- | -------------------------------------------------------------------------------------------------------------------------------- |
| RQ1 | Apakah structured tensor lebih baik daripada vector embedding dengan jumlah elemen yang sama?                                    |
| RQ2 | Apakah tensor mampu mempertahankan hubungan subject, predicate, dan object dengan lebih baik?                                    |
| RQ3 | Apakah tensor lebih sensitif terhadap negasi, perubahan urutan, dan hubungan sebab-akibat?                                       |
| RQ4 | Apakah tensor decomposition mampu mengurangi biaya penyimpanan tanpa menurunkan kualitas secara signifikan?                      |
| RQ5 | Apakah tensor interaction dapat bersaing dengan single-vector dan late-interaction retrieval dalam aspek latency dan throughput? |
| RQ6 | Apakah representasi tensor mampu melakukan generalisasi terhadap domain yang tidak pernah dilihat selama training?               |

## **Research hypotheses**

| ID | Hipotesis                                                                                                               |
| -- | ----------------------------------------------------------------------------------------------------------------------- |
| H0 | Structured tensor tidak memberikan peningkatan signifikan dibandingkan baseline dengan anggaran yang sama.              |
| H1 | Structured tensor meningkatkan compositional semantic accuracy.                                                         |
| H2 | Structured tensor meningkatkan retrieval pada query yang memiliki hubungan kompleks.                                    |
| H3 | Low-rank tensor decomposition dapat mempertahankan sebagian besar kualitas representasi dengan penyimpanan lebih kecil. |
| H4 | Tensor retrieval yang difaktorkan dapat mencapai trade-off kualitas dan efisiensi yang kompetitif.                      |

Penting: penelitian tetap bernilai apabila H0 tidak dapat ditolak. Kita tidak boleh memaksakan kesimpulan bahwa tensor pasti lebih superior.

# **3. Literature review dan positioning novelty**

Sebelum mengklaim menemukan arsitektur baru, kita perlu memahami penelitian yang sudah ada.

| Tahun | Penelitian                                   | Relevansi untuk XN-Embed                  |
| ----- | -------------------------------------------- | ----------------------------------------- |
| 1990  | Tensor Product Representation                | Mengikat entitas dengan peran struktural  |
| 2009  | Tensor Decompositions and Applications       | CP dan Tucker decomposition               |
| 2017  | Structured Self-Attentive Sentence Embedding | Representasi kalimat berbentuk matriks    |
| 2017  | Attention Is All You Need                    | Contextual representation                 |
| 2019  | Sentence-BERT                                | Single-vector semantic embedding          |
| 2020  | ColBERT                                      | Multi-vector late interaction             |
| 2021  | BEIR                                         | Benchmark information retrieval           |
| 2022  | Matryoshka Representation Learning           | Representasi dengan dimensi adaptif       |
| 2024  | BGE-M3                                       | Dense, sparse, dan multi-vector embedding |
| 2024  | NevIR                                        | Evaluasi kemampuan memahami negasi        |

Tensor Product Representation sudah memperkenalkan konsep role-filler binding sejak 1990. Structured Self-Attentive Sentence Embedding juga sudah menggunakan representasi kalimat berbentuk matriks sejak 2017. ColBERT kemudian menggunakan interaksi antarbeberapa vektor untuk retrieval.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.sciencedirect.com\&sz=32)

ScienceDirect+2



Jadi, novelty XN-Embed **tidak boleh hanya berupa penggunaan tensor sebagai output embedding**.

## **Proposed research contributions**

**C1. Structured semantic tensor encoding**

Representasi yang memisahkan semantic aspects, relational roles, dan latent features.

**C2. Role-aware tensor interaction**

Similarity function yang mempertimbangkan hubungan semantik, bukan sekadar kedekatan global.

**C3. Factorized semantic representation**

Pembelajaran representasi tensor dalam bentuk low-rank factors untuk mengurangi kebutuhan penyimpanan.

**C4. Resource-controlled evaluation**

Membandingkan berbagai representasi dengan anggaran parameter, penyimpanan, data training, dan komputasi yang terkontrol.

Keempat kontribusi tersebut masih merupakan kandidat novelty. Literature review yang lebih luas diperlukan sebelum mengklaim orisinalitas.

# **4. Research roadmap**

Jangan langsung membangun arsitektur yang kompleks. Penelitian dibagi menjadi sembilan fase progresif.

00

**Mathematical foundation**

Linear algebra, tensor operations, similarity, decomposition

01

**Baseline reproduction**

TF-IDF, BM25, MiniLM, dense embeddings

02

**Representation probing**

Mengidentifikasi kelemahan single-vector

03

**Structured matrix embedding**

Learned multi-vector pooling

04

**Higher-order tensor embedding**

Role-aware semantic tensor

05

**Tensor interaction**

Similarity, alignment, relational scoring

06

**Tensor factorization**

CP, Tucker, low-rank learning

07

**Training and optimization**

Contrastive learning, hard negatives, ablation

08

**Benchmark and publication**

Reproducibility, statistical analysis, research paper

# **5. Experimental environment**

Untuk perangkat Lenovo IdeaPad Slim 3 dengan Ryzen 3 5300U, strategi awal yang paling masuk akal adalah **CPU-first research dengan frozen pretrained encoder**.

| Komponen            | Teknologi                     |
| ------------------- | ----------------------------- |
| OS                  | Ubuntu Linux                  |
| Language            | Python                        |
| Deep learning       | PyTorch                       |
| Transformer         | Hugging Face Transformers     |
| Embedding           | Sentence Transformers         |
| Tensor algebra      | NumPy, TensorLy               |
| Traditional ML      | Scikit-learn                  |
| Vector search       | FAISS CPU                     |
| Sparse retrieval    | BM25                          |
| NLP annotation      | spaCy                         |
| Evaluation          | BEIR, MTEB, ir_measures       |
| Experiment tracking | MLflow lokal                  |
| Configuration       | YAML                          |
| Visualization       | Matplotlib                    |
| Testing             | Pytest                        |
| Version control     | Git dan GitHub                |
| Reproducibility     | uv, lockfile, Docker opsional |

## **5.1. Base model**

Gunakan:

[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2?utm_source=chatgpt.com)

Model ini menghasilkan sentence embedding 384 dimensi dan sudah dilatih untuk semantic similarity. Ukurannya relatif kecil sehingga cocok sebagai backbone awal.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face



| Parameter                          | Konfigurasi awal |
| ---------------------------------- | ---------------- |
| Transformer layers                 | 6                |
| Hidden dimension                   | 384              |
| Attention heads                    | 12               |
| Maximum sequence length eksperimen | 128              |
| Batch size CPU                     | 4–16             |
| Precision                          | FP32             |
| Backbone training                  | Frozen           |
| Custom head training               | Enabled          |
| Random seeds                       | 42, 123, 2026    |

Seluruh eksperimen utama menggunakan backbone yang sama agar kita dapat memisahkan pengaruh arsitektur embedding dari pengaruh ukuran language model.

## **5.2. Resource strategy**

**Level 1 — Local CPU**

Mathematical tests, baseline, synthetic data, cached features, lightweight head training.

**Level 2 — Free GPU apabila tersedia**

Google Colab atau Kaggle untuk eksperimen yang lebih besar. Tidak bergantung pada kuota yang dijamin.

**Level 3 — Future research infrastructure**

Encoder fine-tuning, large-scale indexing, multiple backbones, deployment benchmarking.

Kamu tidak membutuhkan Level 3 untuk membuktikan hipotesis awal.

# **6. Dataset architecture**

Kita harus menguji dua kemampuan yang berbeda: kualitas retrieval secara umum dan kemampuan mempertahankan struktur semantik.

## **6.1. Public benchmark datasets**

| Dataset       | Fungsi                        | Prioritas |
| ------------- | ----------------------------- | --------- |
| STS-B         | Semantic textual similarity   | P0        |
| SciFact       | Scientific evidence retrieval | P0        |
| NFCorpus      | Biomedical retrieval          | P1        |
| NevIR         | Negation understanding        | P0        |
| NanoBEIR      | Rapid retrieval evaluation    | P0        |
| ArguAna       | Argument retrieval            | P1        |
| FiQA          | Financial retrieval           | P2        |
| MS MARCO      | Retrieval training            | P1        |
| SNLI/MultiNLI | Entailment dan contradiction  | P1        |

NanoBEIR sangat cocok untuk prototyping karena menggunakan subset kecil, sekitar 50 query dan 5.000 dokumen per dataset, sebelum menjalankan evaluasi BEIR yang lebih besar.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://sbert.net\&sz=32)

Sentence Transformers documentation



NevIR digunakan untuk menguji kemampuan retrieval membedakan dokumen yang memiliki perbedaan negasi.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



## **6.2. Custom dataset — XN-Compose**

Kita juga membangun benchmark sendiri untuk menguji compositional semantics.

**XN-Compose: A Diagnostic Benchmark for Structured Semantic Representation**

| Kategori              | Contoh perbedaan                                         |
| --------------------- | -------------------------------------------------------- |
| Role reversal         | A menyebabkan B vs B menyebabkan A                       |
| Negation              | Sistem aktif vs sistem tidak aktif                       |
| Temporal ordering     | A terjadi sebelum B vs sesudah B                         |
| Causality             | X menyebabkan Y vs X mencegah Y                          |
| Numerical semantics   | Lebih dari 10 vs kurang dari 10                          |
| Attribute binding     | Mobil merah dan motor biru vs mobil biru dan motor merah |
| Spatial relations     | A berada di atas B vs di bawah B                         |
| Conditional relations | Jika A maka B vs jika B maka A                           |
| Entity substitution   | Insinyur memeriksa mesin A vs mesin B                    |
| Multi-hop relation    | A terhubung ke B dan B ke C                              |

### **Contoh data training**

```
{
  "id": "xn_compose_000001",
  "category": "role_reversal",
  "anchor": "The engineer repairs the robot.",
  "positive": "The robot is repaired by the engineer.",
  "hard_negative": "The robot repairs the engineer.",
  "roles": {
    "agent": "engineer",
    "predicate": "repair",
    "patient": "robot"
  }
}
```

Contoh lain:

```
{
  "id": "xn_compose_000002",
  "category": "causality",
  "anchor": "Overheating causes engine failure.",
  "positive": "Engine failure results from overheating.",
  "hard_negative": "Engine failure causes overheating."
}
```

Dataset ini menguji apakah embedding benar-benar mempertahankan hubungan, bukan hanya mengenali kemiripan kosakata.

## **6.3. Target dataset size**

| Stage     | Jumlah triplet | Tujuan                     |
| --------- | -------------- | -------------------------- |
| Prototype | 300            | Unit test dan sanity check |
| Small     | 1.000          | Initial experiment         |
| Medium    | 5.000          | Training dan ablation      |
| Large     | 20.000         | Generalization experiment  |
| Extended  | 100.000        | Future research            |

Untuk tahap Medium, gunakan pembagian awal:

## **5.000 training/evaluation triplets**

70%

15%

15%

● Training

**3.500**

● Validation

**750**

● Testing

**750**

Pembagian tidak boleh hanya dilakukan secara acak per kalimat. Lakukan *group-based split* berdasarkan template, kombinasi entitas, dan pola relasi untuk mencegah model menghafal pola dataset.

Sebagian data test harus diperiksa manusia. Pastikan positive memang semantik ekuivalen dan hard negative benar-benar berbeda makna.

Dataset publik tetap digunakan sebagai independent evaluation agar keberhasilan tidak hanya terjadi pada dataset buatan sendiri.

# **7. Baseline experimental design**

Ini bagian yang sangat penting. Kita harus membangun baseline sebelum membangun XN-Embed.

| ID  | Model                         | Representasi       | Training          |
| --- | ----------------------------- | ------------------ | ----------------- |
| B00 | TF-IDF                        | Sparse vector      | Tidak neural      |
| B01 | BM25                          | Sparse retrieval   | Tidak neural      |
| B02 | MiniLM original               | [384]              | Pretrained        |
| B03 | MiniLM + mean pooling + MLP   | [384]              | Head-only         |
| B04 | MiniLM + attention pooling    | [384]              | Head-only         |
| B05 | MiniLM + reshape              | [4, 3, 32]         | Kontrol           |
| B06 | Structured matrix embedding   | [12, 32]           | Head-only         |
| B07 | Role-aware matrix embedding   | [12, 32]           | Head-only         |
| B08 | ColBERT-style token embedding | [L, 32]            | Head-only         |
| B09 | Pretrained ColBERT            | Multi-vector       | External baseline |
| B10 | BGE-M3                        | Multi-vector/dense | External baseline |

Baseline B05 merupakan kontrol yang wajib.

```
vector = torch.randn(384)tensor = vector.reshape(4, 3, 32)
```

Jika kita hanya mengubah shape dan tetap menggunakan similarity yang ekuivalen dengan dot product, hasil retrieval seharusnya sama hingga toleransi floating-point.

Jika berbeda secara material, kemungkinan terdapat bug atau faktor eksperimental yang belum terkontrol.

Pretrained ColBERT dan BGE-M3 digunakan sebagai external reference, bukan perbandingan kausal yang sepenuhnya adil, karena backbone, pretraining data, dan ukurannya berbeda.

# **8. Proposed model architecture**

## **XN-Embed v0.1 — Structured Semantic Tensor Encoder**

Kita mulai dengan arsitektur yang sederhana, tetapi benar-benar dapat diuji.

**Input sequence**

[B, L]

**Frozen MiniLM encoder**

## **[B, L, 384]**

**Learned semantic slot attention**

12 learned slots

Attention weights [B, 12, L]

**Feature projection**

[B, 12, 384] → [B, 12, 32]

**Role-aware tensor binding**

# **[B, 4, 3, 32]**

4 aspects

3 roles

32 features

**Structured similarity function**

**Semantic retrieval score**

## **8.1. Semantic dimensions**

\\[ \mathcal{T}\in\mathbb{R}^{A\times R\times D} \\]

| Axis | Initial value | Interpretasi              |
| ---- | ------------- | ------------------------- |
| A    | 4             | Learned semantic aspects  |
| R    | 3             | Agent, predicate, patient |
| D    | 32            | Latent semantic features  |

Total representasi:

\\[ 4\times3\times32=384 \\]

Jumlah elemen sama dengan embedding MiniLM asli.

Empat semantic aspects pada awalnya tidak diberi klaim interpretasi tertentu. Model harus mempelajarinya, kemudian interpretasinya diuji melalui probing.

Tiga relational roles merupakan penyederhanaan untuk eksperimen pertama. Kalimat kompleks, relasi nonverbal, dan multiple events nantinya membutuhkan mekanisme role yang lebih fleksibel.

## **8.2. Semantic slot attention**

Transformer menghasilkan contextualized token representations:

\\[ H\in\mathbb{R}^{L\times384} \\]

Buat learned semantic queries:

\\[ U\in\mathbb{R}^{12\times384} \\]

Hitung attention terhadap token:

\\[ A=\operatorname{softmax} \left(\frac{UH^T}{\sqrt{384}}\right) \\]

Kemudian agregasi:

\\[ Z=AH \\]

\\[ Z\in\mathbb{R}^{12\times384} \\]

Lakukan feature projection:

\\[ M=ZW_p \\]

\\[ W_p\in\mathbb{R}^{384\times32} \\]

Terakhir:

\\[ \mathcal{T}=\operatorname{reshape}(M,4,3,32) \\]

Agar axis ini bukan sekadar reshape, tambahkan role supervision dan structured interaction pada tahap berikutnya.

## **8.3. Prototype implementation**

```
import mathimport torchimport torch.nn as nnimport torch.nn.functional as Fclass XNEmbedHead(nn.Module):    def __init__(        self,        hidden_dim=384,        aspects=4,        roles=3,        feature_dim=32    ):        super().__init__()        self.aspects = aspects        self.roles = roles        self.feature_dim = feature_dim        self.num_slots = aspects * roles        self.slots = nn.Parameter(            torch.randn(                self.num_slots,                hidden_dim            ) * 0.02        )        self.projection = nn.Linear(            hidden_dim,            feature_dim        )    def forward(self, hidden_states, attention_mask):
```

Testing:

```
head = XNEmbedHead()hidden_states = torch.randn(8, 128, 384)attention_mask = torch.ones(8, 128)tensor, weights = head(    hidden_states,    attention_mask)print(tensor.shape)# torch.Size([8, 4, 3, 32])print(weights.shape)# torch.Size([8, 12, 128])print(sum(    p.numel() for p in head.parameters()))# 16928 trainable parameters
```

Hanya **16.928 trainable parameters** pada custom head ini. Dengan membekukan Transformer, kita dapat memulai penelitian tanpa melakukan full fine-tuning.

Kode ini merupakan rancangan prototype encoder head, belum merupakan model embedding yang telah dilatih dan divalidasi.

# **9. Similarity function experiments**

Kekuatan penelitian tidak hanya terletak pada representasi, tetapi juga cara model membandingkan dua representasi tersebut.

## **S0 — Conventional cosine similarity**

\\[ S_0(q,d)= \frac{q^Td}{\\|q\\|\\|d\\|} \\]

Baseline utama.

## **S1 — Tensor Frobenius cosine**

\\[ S_1(Q,D)= \frac{\langle Q,D\rangle_F} {\\|Q\\|\_F\\|D\\|\_F} \\]

Secara matematis, ini ekuivalen dengan cosine similarity setelah tensor diratakan. Tidak ada keuntungan representasional otomatis dari perubahan shape tersebut.

## **S2 — Role-aware semantic similarity**

Kita membandingkan semantic slots berdasarkan relational roles.

\\[ S_2(Q,D)= \sum\_{r=1}^{R} w_r \frac{1}{A} \sum\_{a=1}^{A} \max_b \operatorname{cos}(Q\_{a,r},D\_{b,r}) \\]

Dengan demikian, representasi agent dibandingkan dengan agent, predicate dengan predicate, dan patient dengan patient. Semantic aspects dapat melakukan alignment secara fleksibel.

### **Role-aware semantic matching**

Contoh konseptual perbandingan dua kalimat dengan subject dan object yang ditukar.Kesamaan kosakata tidak cukup apabila relational binding berbeda. Efektivitas mekanisme ini bergantung pada kemampuan encoder mempelajari role yang benar.

Implementasi awal:

```
def role_aware_similarity(q, d):    # q: [B, A, R, D]    # d: [B, A, R, D]    q = F.normalize(q, dim=-1)    d = F.normalize(d, dim=-1)    # [B, R, A_query, A_document]    similarity = torch.einsum(        "barh,bcrh->brac",        q,        d    )    # Best semantic aspect alignment    best_match = similarity.max(dim=-1).values    # Average over roles and aspects    score = best_match.mean(dim=(-1, -2))    return score
```

## **S3 — Learned relational interaction**

Eksperimen lanjutan menggunakan learned role interaction matrix:

\\[ W_R\in\mathbb{R}^{R\times R} \\]

Model mempelajari seberapa relevan interaksi antar-role.

## **S4 — Hybrid global and tensor scoring**

\\[ S(Q,D)= \alpha S\_{\text{global}} +(1-\alpha)S\_{\text{tensor}} \\]

Uji:

\\[ \alpha\in\\{0,0.25,0.5,0.75,1\\} \\]

Tujuannya mengetahui apakah structured representation lebih efektif sebagai standalone retriever atau sebagai reranking mechanism.

Semua hyperparameter similarity dipilih menggunakan validation set, bukan test set.

# **10. Tensor compression experiments**

Ini menjawab pertanyaan awalmu tentang kemungkinan tensor menjadi lebih cepat dan efisien.

## **10.1. CP decomposition**

Tensor rank-3 direpresentasikan sebagai penjumlahan outer products:

\\[ \mathcal{T}\approx \sum\_{k=1}^{K} a_k\otimes b_k\otimes c_k \\]

Dengan:

\\[ a_k\in\mathbb{R}^{4} \\]

\\[ b_k\in\mathbb{R}^{3} \\]

\\[ c_k\in\mathbb{R}^{32} \\]

Kebutuhan representasi menjadi:

\\[ K(4+3+32)=39K \\]

CP dan Tucker merupakan dua metode utama dalam multilinear tensor decomposition.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.kolda.net\&sz=32)

MathSci.ai



### **XN-Embed compression simulator**

Tensor shape [4, 3, 32], FP32, dengan bobot komponen CP diserap ke dalam salah satu factor.

CP decomposition rank

## **4**

1

4

8

12

Original representation

# **384**

1.536 bytes

Factorized representation

# **156**

624 bytes

Storage reduction

# **59.4%**

Compression ratio

# **2.46×**

Original tensor

CP factors

Ini perhitungan teoritis jumlah elemen, bukan hasil pengukuran kualitas atau latency.

## **10.2. Compression experiment matrix**

| Model      | Elemen disimpan | Storage FP32 | Reduction |
| ---------- | --------------- | ------------ | --------- |
| Original   | 384             | 1.536 B      | 0%        |
| CP Rank 1  | 39              | 156 B        | 89,8%     |
| CP Rank 2  | 78              | 312 B        | 79,7%     |
| CP Rank 4  | 156             | 624 B        | 59,4%     |
| CP Rank 6  | 234             | 936 B        | 39,1%     |
| CP Rank 8  | 312             | 1.248 B      | 18,8%     |
| CP Rank 12 | 468             | 1.872 B      | -21,9%    |

Tetapi pengurangan storage sebesar 59,4% tidak berarti latency otomatis turun sebesar 59,4%.

## **10.3. Direct factorized similarity**

Bagian ini sangat menarik untuk penelitian.

Misalnya dua tensor dalam bentuk CP:

\\[ Q=\sum_i a_i\otimes b_i\otimes c_i \\]

\\[ D=\sum_j x_j\otimes y_j\otimes z_j \\]

Inner product dapat dihitung tanpa merekonstruksi tensor penuh:

\\[ \langle Q,D\rangle= \sum\_{i,j} (a_i^Tx_j) (b_i^Ty_j) (c_i^Tz_j) \\]

Artinya kita dapat melakukan similarity computation langsung menggunakan faktor-faktor kecil.

```
def cp_inner_product(q, d):    aq, bq, cq = q    ad, bd, cd = d    # Pairwise factor similarity    a_sim = aq @ ad.T    b_sim = bq @ bd.T    c_sim = cq @ cd.T    return (a_sim * b_sim * c_sim).sum()def cp_cosine_similarity(q, d):    numerator = cp_inner_product(q, d)    q_norm = cp_inner_product(q, q).clamp_min(1e-12).sqrt()    d_norm = cp_inner_product(d, d).clamp_min(1e-12).sqrt()    return numerator / (q_norm * d_norm)
```

Untuk rank yang sama, biaya operasi secara kasar:

\\[ O(K^2(A+R+D)) \\]

Sedangkan dense dot product:

\\[ O(ARD) \\]

### **Computational complexity comparison**

CP rank

**2**

Dense dot product

# **384**

Factor inner products

# **156**

Dense

CP factorized

Perkiraan jumlah perkalian utama pada inner product, belum termasuk agregasi, normalisasi, kernel overhead, dan memory access.

Pada contoh ini, rank 2 membutuhkan sekitar 156 perkalian utama untuk factor inner products. Rank 4 justru membutuhkan 624.

Inilah alasan kita harus menguji beberapa rank. Kompresi penyimpanan dan efisiensi komputasi bukan hal yang sama.

Selain itu, direct factorized similarity di atas ekuivalen dengan Frobenius inner product. Untuk mempertahankan manfaat role-aware scoring S2, kita masih harus mendesain dan menguji factorized role-aware interaction secara terpisah.

# **11. Training pipeline**

Dataset: anchor, positive, hard negative

Tokenization

**Frozen Transformer**

Shared encoder weights

Anchor features

Positive features

Negative features

**Shared trainable XN-Embed head**

Anchor ↔ Positive

### **Pull closer**

Anchor ↔ Negative

### **Push apart**

Multi-objective loss function

Backpropagation + AdamW

Validation → Checkpoint selection → Test

## **11.1. Loss function**

Mulai dengan contrastive loss sederhana, kemudian tambahkan objective satu per satu.

\\[ \mathcal{L}\_{total}= \mathcal{L}\_{ret} +\lambda_1\mathcal{L}\_{role} +\lambda_2\mathcal{L}\_{div} +\lambda_3\mathcal{L}\_{comp} \\]

| Loss             | Fungsi                                                        |
| ---------------- | ------------------------------------------------------------- |
| Retrieval loss   | Meningkatkan ranking dokumen relevan                          |
| Role loss        | Mengarahkan slot untuk memahami relational roles              |
| Diversity loss   | Mengurangi kecenderungan semua slot mempelajari hal yang sama |
| Compression loss | Mempertahankan informasi setelah faktorisasi                  |

### **Retrieval loss**

\\[ \mathcal{L}\_{ret}= -\log \frac{\exp(S(q,d^+)/\tau)} {\exp(S(q,d^+)/\tau)+ \sum_j\exp(S(q,d_j^-)/\tau)} \\]

### **Role supervision loss**

Gunakan anotasi agent, predicate, dan patient sebagai target perhatian token untuk role yang sesuai.

Untuk kalimat yang tidak memiliki anotasi role, loss ini di-mask. Pada saat inference, model tidak boleh membutuhkan ground-truth role labels.

### **Diversity loss**

Mendorong learned aspects agar tidak mengalami slot collapse.

\\[ \mathcal{L}\_{div}= \\|AA^T-I\\|\_F^2 \\]

Dengan \\(A\\) sebagai attention matrix. Regularisasi ini merupakan opsi eksperimen, bukan keharusan, karena attention yang terlalu ortogonal juga bisa merugikan apabila semantic aspects memang saling berkaitan.

### **Compression loss**

\\[ \mathcal{L}\_{comp}= \\|\mathcal{T}-\hat{\mathcal{T}}\\|\_F^2 \\]

Kualitas retrieval setelah kompresi tetap harus dievaluasi, karena reconstruction error yang rendah tidak menjamin ranking yang baik.

## **11.2. Initial hyperparameter configuration**

```
experiment:
  name: xn-embed-v0.1
  seeds: [42, 123, 2026]

backbone:
  name: sentence-transformers/all-MiniLM-L6-v2
  freeze: true
  max_length: 128

representation:
  aspects: 4
  roles: 3
  feature_dim: 32

training:
  optimizer: adamw
  learning_rate: 0.001
  batch_size: 8
  epochs: 10
  weight_decay: 0.01
  gradient_clip: 1.0
  temperature: 0.07
  early_stopping_patience: 3

loss:
  retrieval: 1.0
  role: 0.1
  diversity: 0.01
  compression: 0.0

evaluation:
  metrics:
    - ndcg_at_10
    - recall_at_10
    - recall_at_100
    - mrr_at_10
    - pairwise_accuracy
    - paired_accuracy

hardware:
  device: cpu
  dtype: float32
  num_threads: 4
```

Nilai tersebut merupakan starting configuration, bukan hyperparameter optimal.

## **11.3. Optimization untuk laptop**

Karena encoder dibekukan, hasil contextualized token embedding dapat disimpan terlebih dahulu.

**Tanpa feature cache**

1. Load teks
2. Transformer forward
3. Train custom head
4. Ulangi semuanya setiap epoch

**Dengan feature cache**

1. Transformer forward sekali
2. Simpan hidden states
3. Load cached features
4. Train custom head berulang

Gunakan memory-mapped arrays, deduplikasi teks, dan simpan attention mask bersama fitur. Encoder harus berada dalam evaluation mode ketika menghasilkan cache.

Cache 5.000 teks unik dengan maksimal 128 token, hidden dimension 384, FP32, membutuhkan sekitar **983 MB** jika menggunakan fixed-length padding. Ini belum termasuk overhead.

Dengan pendekatan tersebut, kamu bisa menjalankan banyak eksperimen head architecture tanpa terus menjalankan Transformer.

# **12. Master experiment registry**

Setiap eksperimen harus memiliki ID, tujuan, variabel independen, variabel kontrol, metrik, dan kesimpulan.

## **Phase A — Fundamental representation experiments**

| ID      | Eksperimen                             | Tujuan                                |
| ------- | -------------------------------------- | ------------------------------------- |
| EXP-001 | Vector vs reshaped tensor              | Membuktikan ekuivalensi matematis     |
| EXP-002 | Dot product vs Frobenius               | Memvalidasi similarity function       |
| EXP-003 | Mean pooling vs attention pooling      | Mengukur pengaruh pooling             |
| EXP-004 | Non-contextual vs contextual embedding | Mengukur pengaruh contextualization   |
| EXP-005 | Role reversal diagnostic               | Mengukur kemampuan memahami relasi    |
| EXP-006 | Negation diagnostic                    | Mengukur sensitivitas terhadap negasi |

## **Phase B — Representation architecture**

| ID      | Representation | Elemen |
| ------- | -------------- | ------ |
| EXP-007 | [384]          | 384    |
| EXP-008 | [2, 192]       | 384    |
| EXP-009 | [4, 96]        | 384    |
| EXP-010 | [8, 48]        | 384    |
| EXP-011 | [12, 32]       | 384    |
| EXP-012 | [2, 3, 64]     | 384    |
| EXP-013 | [4, 3, 32]     | 384    |
| EXP-014 | [8, 3, 16]     | 384    |

Eksperimen ini menguji bagaimana alokasi representational capacity memengaruhi kualitas embedding dengan jumlah elemen tetap.

Jumlah parameter pada masing-masing head juga perlu dicatat dan dibuat sedekat mungkin agar efek perubahan bentuk tidak tercampur dengan peningkatan kapasitas model.

## **Phase C — Similarity mechanism**

| ID      | Similarity mechanism           |
| ------- | ------------------------------ |
| EXP-015 | Flattened cosine               |
| EXP-016 | Frobenius cosine               |
| EXP-017 | Standard MaxSim                |
| EXP-018 | Role-aware MaxSim              |
| EXP-019 | Learned relational interaction |
| EXP-020 | Hybrid global-tensor scoring   |

## **Phase D — Compression and factorization**

| ID      | Compression method              |
| ------- | ------------------------------- |
| EXP-021 | PCA-compressed dense baseline   |
| EXP-022 | Learned dense bottleneck        |
| EXP-023 | CP rank 1                       |
| EXP-024 | CP rank 2                       |
| EXP-025 | CP rank 4                       |
| EXP-026 | CP rank 8                       |
| EXP-027 | Tucker decomposition            |
| EXP-028 | Direct low-rank tensor learning |
| EXP-029 | INT8 quantization               |
| EXP-030 | Factorization + quantization    |

Dense compression baseline harus tersedia. Jika compressed tensor dibandingkan hanya dengan full-size dense embedding, kesimpulannya tidak cukup kuat.

## **Phase E — Training objective**

| ID      | Objective                      |
| ------- | ------------------------------ |
| EXP-031 | Contrastive loss only          |
| EXP-032 | Contrastive + hard negatives   |
| EXP-033 | Contrastive + role loss        |
| EXP-034 | Contrastive + diversity loss   |
| EXP-035 | Contrastive + compression loss |
| EXP-036 | Combined objective             |

## **Phase F — Generalization and scalability**

| ID      | Eksperimen                       |
| ------- | -------------------------------- |
| EXP-037 | Synthetic-to-real generalization |
| EXP-038 | Unseen relational templates      |
| EXP-039 | Unseen entities                  |
| EXP-040 | Cross-domain retrieval           |
| EXP-041 | English-to-Indonesian transfer   |
| EXP-042 | Corpus scaling                   |
| EXP-043 | Batched retrieval throughput     |
| EXP-044 | Long-document retrieval          |
| EXP-045 | Two-stage retrieval deployment   |

Eksperimen lintas bahasa EXP-041 sebaiknya menggunakan backbone multilingual tambahan. MiniLM yang dipilih untuk penelitian awal berfokus pada bahasa Inggris.

Total terdapat **45 kandidat eksperimen**. Tidak semuanya perlu dijalankan pada siklus penelitian pertama.

# **13. Ablation study**

Ablation study menjawab pertanyaan:

> Jika XN-Embed menghasilkan kualitas lebih baik, komponen mana yang sebenarnya menyebabkan peningkatan tersebut?

| Variant        | Slots | Role supervision | Structured scoring | Compression |
| -------------- | ----- | ---------------- | ------------------ | ----------- |
| Dense baseline | —     | —                | —                  | —           |
| V1             | ✓     | —                | —                  | —           |
| V2             | ✓     | ✓                | —                  | —           |
| V3             | ✓     | —                | ✓                  | —           |
| V4             | ✓     | ✓                | ✓                  | —           |
| V5             | ✓     | ✓                | ✓                  | ✓           |

Perbandingan V1 terhadap V2 mengisolasi pengaruh role supervision. V1 terhadap V3 mengisolasi pengaruh structured scoring. V4 terhadap V5 mengukur trade-off compression.

Kontrol tambahan yang diperlukan:

- Matrix dan tensor dengan slot yang sama serta scoring yang ekuivalen.
- Dense model dengan auxiliary role supervision yang sebanding.
- Parameter-matched MLP baseline.
- Multi-vector model dengan storage budget yang sama.
- Pertukaran role pada salah satu sisi pasangan sebagai diagnostic test, bukan sebagai training procedure.

Dengan begitu, kita bisa mengetahui apakah peningkatan berasal dari higher-order structure, supervision, tambahan parameter, atau similarity mechanism.

# **14. Evaluation framework**

Kita membutuhkan empat kelompok evaluasi.

**Semantic quality**

Spearman correlation, triplet accuracy, negation accuracy, role accuracy.

**Retrieval quality**

nDCG\@10, MRR\@10, Recall\@10, Recall\@100.

**Computational efficiency**

Latency P50/P95/P99, throughput, encoding time, peak RAM.

**Storage efficiency**

Bytes per document, total index size, compression ratio.

## **14.1. Primary metrics**

| Metric               | Benchmark           | Priority           |
| -------------------- | ------------------- | ------------------ |
| Triplet accuracy     | XN-Compose          | Primary            |
| Paired accuracy      | NevIR               | Primary            |
| nDCG\@10             | SciFact             | Primary            |
| Bytes per document   | All models          | Primary efficiency |
| P95 query latency    | Retrieval benchmark | Primary efficiency |
| Spearman correlation | STS-B               | Secondary          |
| Recall\@100          | BEIR                | Secondary          |
| QPS                  | Scaling benchmark   | Secondary          |

Triplet accuracy:

\\[ \operatorname{Accuracy}= \frac{1}{N} \sum\_{i=1}^{N} \mathbb{1} \left[ S(q_i,d_i^+)>S(q_i,d_i^-) \right] \\]

Untuk NevIR, paired accuracy mensyaratkan kedua query pada pasangan dokumen kontrastif memperoleh ranking yang benar. Ini membantu mencegah skor tinggi hanya karena model selalu memilih salah satu dokumen.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face



## **14.2. Initial success criteria**

Target berikut merupakan **kriteria keberhasilan yang diusulkan**, bukan hasil eksperimen.

| Metric                             | Proposed target                                               |
| ---------------------------------- | ------------------------------------------------------------- |
| XN-Compose accuracy                | Peningkatan ≥5 percentage points                              |
| NevIR paired accuracy              | Peningkatan ≥5 percentage points                              |
| SciFact nDCG\@10                   | Penurunan tidak lebih dari 0,02 absolut                       |
| Compressed storage                 | Pengurangan ≥50%                                              |
| Quality retention setelah kompresi | ≥95% dari kualitas model tanpa kompresi                       |
| P95 latency compressed             | Tidak lebih lambat dari dense baseline untuk klaim percepatan |
| Reproducibility                    | Hasil konsisten pada minimal 3 seeds                          |

Tidak semua target harus berhasil untuk menghasilkan kontribusi ilmiah. Sebagai contoh, peningkatan semantic accuracy tanpa peningkatan latency tetap merupakan temuan, selama trade-off dilaporkan dengan jujur.

## **14.3. Statistical analysis**

Gunakan minimal tiga random seeds untuk model yang dilatih dan laporkan mean serta standard deviation.

Untuk perbandingan retrieval dan paired classification, gunakan paired bootstrap confidence interval pada level query atau kelompok pasangan yang sesuai.

Rencana awal:

| Parameter                      | Value                                     |
| ------------------------------ | ----------------------------------------- |
| Significance level             | 0,05                                      |
| Confidence interval            | 95%                                       |
| Bootstrap resamples            | 10.000                                    |
| Multiple comparison correction | Holm                                      |
| Effect reporting               | Absolute difference + relative difference |

Setelah pilot experiment, gunakan estimasi variabilitas untuk merencanakan ukuran sampel yang cukup. Jangan menganggap 750 test triplets otomatis memberikan statistical power yang memadai.

# **15. Scalability experiments**

Kita menguji pertanyaan apakah tensor bisa lebih cepat ketika jumlah data meningkat.

| Scale | Corpus size | Query count |
| ----- | ----------- | ----------- |
| S1    | 1.000       | 100         |
| S2    | 5.000       | 100         |
| S3    | 10.000      | 100         |
| S4    | 50.000      | 200         |
| S5    | 100.000     | 200         |
| S6    | 1.000.000   | 500         |

S1–S3 menjadi prioritas laptop. S4–S6 dilakukan apabila hardware memungkinkan. Untuk scale besar, kita juga bisa menggunakan synthetic representation untuk mengukur raw scoring performance, tetapi tidak untuk mengklaim semantic retrieval quality.

### **Estimated raw storage at scale**

1 juta dokumen

Dense 384D FP32

**1.54 GB**

Structured tensor FP32

**1.54 GB**

CP rank 4 FP32

**624.00 MB**

Dense 384D INT8

**384.00 MB**

CP rank 4 INT8

**156.00 MB**

Estimasi teoritis raw elements, tidak termasuk quantization scale, zero-point, ANN index, metadata, atau global retrieval vector tambahan.

## **Benchmarking protocol**

Gunakan konfigurasi hardware yang sama, thread count yang sama, 20 warm-up iterations, dan minimal 100 measured queries.

Pisahkan pengukuran:

| Stage                | Yang diukur                       |
| -------------------- | --------------------------------- |
| Document encoding    | Waktu membangun embedding dokumen |
| Index construction   | Waktu membangun search index      |
| Query encoding       | Waktu encoding query              |
| Similarity scoring   | Waktu menghitung relevance        |
| Top-K selection      | Waktu memilih dokumen terbaik     |
| End-to-end retrieval | Total waktu pencarian             |

Bandingkan exact search dengan exact search. Untuk approximate search, bandingkan pada retrieval recall yang sebanding. Jangan membandingkan dense ANN dengan exhaustive tensor scoring lalu menyimpulkan bahwa representasi tensor secara intrinsik lambat.

## **Two-stage architecture**

Jika full tensor retrieval terlalu mahal, gunakan:

Query

**Stage 1 — Fast dense retrieval**

Seluruh corpus

**Top 100 candidates**

**Stage 2 — XN-Embed tensor reranking**

Role-aware fine-grained matching

**Top 10 final results**

Uji kandidat \\(K=20,50,100,200\\). Laporkan juga candidate recall dan total storage dari kedua representasi, bukan hanya storage tensor reranking.

# **16. Repository architecture**

Bangun project sebagai research repository, bukan sekadar kumpulan Jupyter Notebook.

```
xn-embed/
│
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── uv.lock
├── Makefile
│
├── configs/
│   ├── baseline/
│   ├── models/
│   ├── training/
│   └── experiments/
│
├── src/
│   └── xn_embed/
│       ├── encoders/
│       │   ├── transformer.py
│       │   └── feature_cache.py
│       ├── representations/
│       │   ├── dense.py
│       │   ├── multi_vector.py
│       │   ├── structured_tensor.py
│       │   └── role_binding.py
│       ├── algebra/
│       │   ├── tensor_ops.py
│       │   ├── cp.py
│       │   └── tucker.py
│       ├── similarity/
│       │   ├── cosine.py
│       │   ├── maxsim.py
│       │   ├── frobenius.py
│       │   └── relational.py
│       ├── losses/
│       ├── training/
│       ├── retrieval/
│       ├── evaluation/
│       └── utils/
│
├── datasets/
│   ├── generators/
│   ├── validators/
│   ├── manifests/
│   └── xn_compose/
│
├── experiments/
│   ├── exp_001_equivalence/
│   ├── exp_002_similarity/
│   ├── exp_003_pooling/
│   └── ...
│
├── benchmarks/
│   ├── semantic/
│   ├── retrieval/
│   ├── compression/
│   └── scalability/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── mathematical/
│
├── notebooks/
├── scripts/
├── checkpoints/
├── results/
│   ├── raw/
│   ├── tables/
│   └── figures/
│
├── docs/
│   ├── research_protocol.md
│   ├── literature_review.md
│   ├── experiment_registry.md
│   └── decision_log.md
│
└── paper/
    ├── main.tex
    ├── references.bib
    └── figures/
```

## **Experiment record format**

Setiap eksperimen menghasilkan file seperti:

```
{
  "experiment_id": "EXP-013",
  "model": "xn-embed-v0.1",
  "representation_shape": [4, 3, 32],
  "seed": 42,
  "backbone_frozen": true,
  "status": "planned",
  "metrics": {
    "ndcg_at_10": null,
    "paired_accuracy": null,
    "triplet_accuracy": null,
    "p95_latency_ms": null,
    "bytes_per_document": null,
    "peak_ram_mb": null
  },
  "git_commit": null,
  "dataset_version": null,
  "checkpoint": null,
  "notes": null
}
```

Jangan mengisi metric dengan angka perkiraan seolah-olah berasal dari eksperimen nyata.

# **17. Twelve-week execution timeline**

### **12-week research schedule**

Target sekitar 10–12 jam riset per minggu, atau 120–144 jam untuk siklus pertama.

| Minggu | Target                           | Deliverable               |
| ------ | -------------------------------- | ------------------------- |
| 1      | Literature review dan matematika | Research protocol         |
| 2      | Setup dan baseline               | Baseline results          |
| 3      | Diagnostic benchmark             | XN-Compose v0.1           |
| 4      | Representation probing           | Baseline failure analysis |
| 5      | Multi-vector architecture        | XN-Embed matrix prototype |
| 6      | Structured tensor                | XN-Embed v0.1             |
| 7      | Role-aware similarity            | XN-Embed v0.2             |
| 8      | Head training                    | Trained checkpoints       |
| 9      | Tensor factorization             | XN-Embed v0.3             |
| 10     | Ablation study                   | Component analysis        |
| 11     | Final benchmarking               | Statistical results       |
| 12     | Dokumentasi                      | Research paper draft      |

Jadwal ini merupakan target perencanaan, bukan jaminan bahwa seluruh eksperimen dapat selesai dalam 12 minggu.

## **Research gates**

G0

**Mathematical correctness**

Flattening, contraction, dan decomposition lolos unit tests.

G1

**Baseline reproducibility**

Baseline dapat dijalankan ulang dan hasilnya tercatat.

G2

**Problem validation**

Ada kelemahan baseline yang terukur pada semantic diagnostics.

G3

**Architecture validation**

Structured model menunjukkan manfaat atau trade-off yang dapat dianalisis.

G4

**Compression validation**

Kebutuhan storage dan pengaruh compression terukur.

G5

**Independent evaluation**

Test set terkunci, ablation selesai, dan hasil dapat direproduksi.

G6

**Research publication**

Paper, kode, dataset yang dapat dibagikan, serta limitations siap dirilis.

Jika suatu gate belum berhasil, jangan langsung meningkatkan kompleksitas arsitektur. Analisis penyebabnya terlebih dahulu.

# **18. Research visualization outputs**

Paper akhirnya harus memiliki grafik yang menjelaskan kualitas, efisiensi, dan hubungan antara keduanya.

**Figure 1. Semantic accuracy**

Baseline vs proposed model

**Figure 2. Quality vs storage**

Compression trade-off

**Figure 3. Latency scaling**

Search efficiency

**Figure 4. Ablation study**

Contribution of each component

*Keempat grafik merupakan mockup visualisasi penelitian, bukan hasil eksperimen ataupun prediksi performa.*

Grafik tambahan yang perlu dibuat adalah attention heatmap, role confusion matrix, embedding projection menggunakan UMAP, singular-value distribution, compression rank sensitivity, dan quality-latency Pareto frontier.

# **19. Research risk management**

| Risiko                                      | Mitigasi                                           |
| ------------------------------------------- | -------------------------------------------------- |
| Tensor hanya menjadi reshaped vector        | Gunakan mathematical equivalence control           |
| Model lebih baik karena parameter tambahan  | Parameter-matched baseline                         |
| Semantic roles tidak benar-benar dipelajari | Role probing dan supervision ablation              |
| Slot collapse                               | Diversity regularization dan attention analysis    |
| Overfitting synthetic data                  | Independent public benchmark                       |
| Dataset leakage                             | Grouped split, deduplikasi, audit training overlap |
| Tensor terlalu lambat                       | Factorization dan two-stage retrieval              |
| Kompresi menghilangkan makna                | Rank sensitivity analysis                          |
| Laptop tidak kuat                           | Frozen encoder, caching, small datasets            |
| Tidak menemukan novelty                     | Reposition sebagai controlled empirical study      |
| Hasil negatif                               | Publikasikan failure analysis dan limitations      |

Backbone pretrained juga mungkin pernah melihat data yang beririsan dengan benchmark publik. Karena itu, dokumentasikan provenance model dan jangan mengklaim zero-shot atau uncontaminated evaluation tanpa bukti yang cukup.

# **20. First experiment — mulai dari sini**

Eksperimen pertama tidak memerlukan model Transformer, dataset besar, GPU, atau biaya cloud.

**EXP-001: Mathematical Equivalence of Vector and Tensor Representations**

Tujuannya membuktikan bahwa perubahan shape saja tidak membuat embedding lebih cerdas.

```
import torchtorch.manual_seed(42)q = torch.randn(384, dtype=torch.float64)d = torch.randn(384, dtype=torch.float64)q_tensor = q.reshape(4, 3, 32)d_tensor = d.reshape(4, 3, 32)vector_score = torch.dot(q, d)tensor_score = torch.einsum(    "ard,ard->",    q_tensor,    d_tensor)print("Vector score:", vector_score.item())print("Tensor score:", tensor_score.item())assert torch.allclose(    vector_score,    tensor_score,    atol=1e-10,    rtol=1e-10)print("Mathematical equivalence verified.")
```

Setelah itu, lanjutkan dengan semantic role binding menggunakan random orthogonal role vectors.

Bandingkan empat representasi:

| Model | Representation                            |
| ----- | ----------------------------------------- |
| M1    | Mean word embeddings                      |
| M2    | Mean embeddings + reshape                 |
| M3    | Explicit role-filler binding              |
| M4    | Contextual encoder + learned role binding |

M3 boleh menggunakan ground-truth role sebagai controlled oracle experiment untuk membuktikan mekanisme matematis, tetapi jangan dibandingkan langsung dengan model yang harus memprediksi role sendiri seolah-olah kondisi inference keduanya sama.

## **Initial interactive research checklist**

### **First research sprint**

0/10

**Membuat repository xn-embed**

Git, README, environment, experiment registry

**Implementasi EXP-001**

Vector-tensor equivalence test

**Implementasi role-filler binding**

Tensor product dan role recovery

**Implementasi CP decomposition**

Reconstruction dan factorized similarity

**Membangun MiniLM baseline**

Semantic similarity dan retrieval

**Membuat 300 triplet XN-Compose**

Validasi role reversal, negation, dan causality

**Menjalankan semantic diagnostic**

Mengukur kelemahan baseline

**Implementasi XN-Embed head**

Learned slots dan structured tensor

**Melatih frozen-encoder architecture**

Contrastive loss dan hard negatives

**Menjalankan evaluasi awal**

Accuracy, latency, memory, dan storage

&#x20;Copy research checklist

# **21. Research publication strategy**

Jika penelitian berhasil, output tidak harus langsung berupa foundation model.

| Output                | Target                                    |
| --------------------- | ----------------------------------------- |
| Research repository   | X90 Labs — XN-Embed                       |
| Research dataset      | XN-Compose                                |
| Pretrained model head | XN-Embed v0.1                             |
| Open-source package   | `xn-embed`                                |
| Benchmark suite       | XN-Embed Benchmark                        |
| Research report       | Technical Report 001                      |
| Scientific paper      | Structured Tensor Representation Learning |
| Model card            | Hugging Face                              |
| Dataset card          | Hugging Face                              |
| Preprint              | arXiv apabila memenuhi persyaratan        |

Paper dapat menggunakan struktur IMRaD dengan perluasan bagian related work, mathematical formulation, experimental design, ablation study, scalability analysis, dan limitations.

Preprint dan open-source release memungkinkan penyebaran penelitian tanpa harus langsung membayar biaya publikasi jurnal. Namun, penerimaan preprint, endorsement, dan peer-reviewed publication tetap mengikuti persyaratan masing-masing platform.

## **Essential reading list**

| Urutan | Paper                                                                                                                |
| ------ | -------------------------------------------------------------------------------------------------------------------- |
| 1      | [Tensor Product Variable Binding — Smolensky](https://doi.org/10.1016/0004-3702\(90\)90007-M?utm_source=chatgpt.com) |
| 2      | [Tensor Decompositions and Applications](https://doi.org/10.1137/07070111X?utm_source=chatgpt.com)                   |
| 3      | [A Structured Self-Attentive Sentence Embedding](https://arxiv.org/abs/1703.03130?utm_source=chatgpt.com)            |
| 4      | [Attention Is All You Need](https://arxiv.org/abs/1706.03762?utm_source=chatgpt.com)                                 |
| 5      | [Sentence-BERT](https://arxiv.org/abs/1908.10084?utm_source=chatgpt.com)                                             |
| 6      | [ColBERT](https://arxiv.org/abs/2004.12832?utm_source=chatgpt.com)                                                   |
| 7      | [BEIR](https://arxiv.org/abs/2104.08663?utm_source=chatgpt.com)                                                      |
| 8      | [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147?utm_source=chatgpt.com)                        |
| 9      | [MTEB](https://arxiv.org/abs/2210.07316?utm_source=chatgpt.com)                                                      |
| 10     | [NevIR](https://arxiv.org/abs/2305.07614?utm_source=chatgpt.com)                                                     |
| 11     | [BGE-M3](https://arxiv.org/abs/2402.03216?utm_source=chatgpt.com)                                                    |

# **22. Long-term positioning untuk XN-Model**

XN-Embed bisa menjadi research foundation pertama dalam roadmap dua tahun X90 Labs.

Months 1–3

**XN-Embed**

Structured semantic representation dan efficient retrieval.

Months 4–6

**XN-Memory**

Structured knowledge memory, relational retrieval, semantic compression.

Months 7–12

**XN-Attention**

Eksplorasi multilinear attention dan structured contextual interaction.

Months 13–18

**XN-Architecture**

Eksperimen custom neural architecture dengan structured representations.

Months 19–24

# **XN-Model**

Integrasi komponen yang telah memperoleh dukungan empiris menjadi experimental language model architecture.

Ini adalah roadmap konseptual yang bergantung pada hasil penelitian setiap tahap, bukan komitmen bahwa semua komponen pasti berhasil.

**Prioritas utamamu sekarang adalah EXP-001 sampai EXP-006.** Jangan langsung membangun semua 45 eksperimen atau menggabungkan tensor decomposition, attention, contrastive learning, dan relational reasoning sekaligus.

Buktikan terlebih dahulu tiga hal:

1. Apakah single-vector embedding memiliki kelemahan semantik yang dapat kamu ukur?
2. Apakah structured representation mampu mengatasi kelemahan tersebut dengan kapasitas setara?
3. Apakah representasi itu dapat dikompresi tanpa kehilangan manfaatnya?

Apabila ketiga pertanyaan tersebut berhasil dijawab dengan bukti eksperimental yang kuat, kamu sudah memiliki dasar penelitian yang layak dikembangkan menjadi paper pertama X90 Research Labs, tanpa harus memiliki GPU mahal atau melatih LLM miliaran parameter dari nol.