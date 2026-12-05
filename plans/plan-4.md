# **X90 Research Labs: Quadratic Attention Research Plan**

**Research project:** Investigating Subquadratic Attention Mechanisms for Efficient Long-Context Language Models

**Target jangka panjang:** Mengembangkan mekanisme attention yang berpotensi menjadi fondasi arsitektur **XN-Model**, bukan sekadar menggunakan Transformer yang sudah tersedia.

Menurutku, Quadratic Attention Problem ini merupakan titik awal yang bagus untuk memulai riset arsitektur model sendiri. Masalahnya jelas secara matematis, dapat direproduksi, dapat diukur, dan masih menjadi persoalan dalam pengembangan arsitektur AI.

Dengan keterbatasan komputasi laptop Lenovo IdeaPad Slim 3 Ryzen 3 5300U milikmu, pendekatan yang tepat bukan langsung melatih LLM miliaran parameter, melainkan melakukan **eksperimen terhadap mekanisme matematis attention secara terisolasi**, kemudian mengintegrasikan hasilnya ke dalam language model kecil.

Kita akan membangun riset dengan prinsip:

**Understand → Reproduce → Observe → Hypothesize → Experiment → Evaluate → Innovate → Publish**

# **1. Memahami masalah yang sebenarnya ingin diselesaikan**

Pada standard scaled dot-product attention:

\\[ \operatorname{Attention}(Q,K,V)= \operatorname{softmax} \left(\frac{QK^T}{\sqrt{d_k}}\right)V \\]

Misalkan:

- \\(N\\) = jumlah token dalam sequence.
- \\(d_k\\) = dimensi query dan key.
- \\(d_v\\) = dimensi value.
- \\(H\\) = jumlah attention head.
- \\(B\\) = batch size.

Dimensi matriksnya adalah:

\\[ Q\in\mathbb{R}^{N\times d_k} \\]

\\[ K^T\in\mathbb{R}^{d_k\times N} \\]

Sehingga:

\\[ QK^T\in\mathbb{R}^{N\times N} \\]

Di sinilah quadratic attention problem muncul.

### **Visualisasi pertumbuhan attention matrix**

Setiap token baru menambah kemungkinan interaksi dengan token lainnya. Warna gelap menunjukkan bagian yang digunakan dalam causal attention.

Jika panjang sequence bertambah dua kali:

\\[ (2N)^2=4N^2 \\]

Jika panjang sequence bertambah sepuluh kali:

\\[ (10N)^2=100N^2 \\]

Kompleksitas komputasi standard attention per head:

\\[ T(N)=O(N^2d_k+N^2d_v) \\]

Sedangkan kebutuhan memori untuk menyimpan attention score secara eksplisit:

\\[ M(N)=O(N^2) \\]

## **1.1. Simulasi kebutuhan memori**

### **Quadratic attention memory simulator**

Sequence length

## **8,192 token**

128

4K

128K

Attention heads8

Batch size1

Numerical precision

FP32FP16 / BF16INT8\*

Total attention scores

# **536,870,912**

Attention matrix memory

# **1 GiB**

Quadratic O(N²)

Linear (normalized)

Perhitungan hanya untuk satu tensor attention scores pada satu layer, belum termasuk Q, K, V, probabilitas softmax, gradients, parameter, dan optimizer. INT8 hanya ilustrasi ukuran penyimpanan.

Dengan 32 attention heads, sequence 32.768 token, batch size 1, dan FP16, kebutuhan satu tensor attention score saja mencapai **64 GiB** apabila disimpan secara eksplisit.

Namun, perlu dibedakan bahwa ada dua masalah penelitian yang berbeda:

| Research problem         | Tujuan                                                     |
| ------------------------ | ---------------------------------------------------------- |
| Quadratic memory         | Menghindari penyimpanan matriks \\(N\times N\\)            |
| Quadratic computation    | Menghindari perhitungan seluruh pasangan token             |
| Information preservation | Mempertahankan informasi penting tanpa full attention      |
| Training stability       | Memastikan forward dan backward propagation tetap stabil   |
| Long-context reasoning   | Mempertahankan kemampuan menghubungkan informasi berjauhan |

Mengurangi memory belum tentu mengurangi kompleksitas komputasi. Mengurangi komputasi juga belum tentu mempertahankan kualitas model.

Di sinilah ruang penelitianmu berada.

# **2. Apakah masalah ini sudah pernah diselesaikan?**

Sudah banyak pendekatan yang berhasil mengurangi salah satu atau beberapa bottleneck tersebut. Tetapi belum berarti seluruh persoalan attention selesai.

Sebagai contoh, FlashAttention mengoptimalkan penggunaan memori dan perpindahan data dengan tetap menghitung exact attention. Performer menggunakan pendekatan kernel untuk mengaproksimasi softmax attention dengan kompleksitas linear terhadap panjang sequence pada konfigurasi feature yang tetap.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

NeurIPS Proceedings+1



Bahkan penelitian *Fast Attention Requires Bounded Entries* menunjukkan adanya batas kompleksitas teoretis untuk aproksimasi attention dalam kondisi matematis tertentu, dengan asumsi Strong Exponential Time Hypothesis (SETH). Artinya, menemukan algoritma subkuadratik yang berlaku untuk sembarang input tanpa kompromi bukan persoalan sederhana.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

NeurIPS Proceedings+1



Karena itu, jangan memulai riset dengan target yang terlalu luas seperti:

> Menggantikan seluruh mekanisme attention dengan algoritma linear tanpa kehilangan informasi apa pun.

Mulailah dengan pertanyaan yang dapat diuji:

> Apakah struktur informasi, redundansi, dan distribusi relevansi token dapat dimanfaatkan untuk mengurangi jumlah interaksi attention tanpa mengorbankan kemampuan model secara signifikan?

## **2.1. Research landscape**

Sebelum membuat arsitektur baru, kamu harus memahami pendekatan yang sudah ada agar tidak menemukan ulang metode penelitian orang lain.

| Metode                  | Pendekatan                        | Kompleksitas terhadap N |
| ----------------------- | --------------------------------- | ----------------------- |
| Standard Attention      | All-to-all interaction            | \\(O(N^2)\\)            |
| FlashAttention          | Tiling dan memory optimization    | \\(O(N^2)\\)            |
| Sliding Window          | Interaksi dengan token sekitar    | \\(O(Nw)\\)             |
| Linformer               | Low-rank projection               | \\(O(Nr)\\)             |
| Performer               | Random feature approximation      | Linear, feature tetap   |
| Linear Attention        | Kernel dan matrix associativity   | Linear, dimensi tetap   |
| Landmark Attention      | Block retrieval                   | Bergantung routing      |
| Native Sparse Attention | Compression dan dynamic selection | Bergantung routing      |
| Quest                   | Query-aware KV selection          | Bergantung jumlah block |

Keterangan: \\(w\\) adalah ukuran window dan \\(r\\) adalah projection rank.

### **Perbedaan pola interaksi attention**

Full attention

Sliding window

Strided attention

Block attention

Local + global

Dynamic sparse

Sel biru menunjukkan pasangan query-key yang dihitung. Ilustrasi pola causal attention, bukan hasil pengukuran model.

Landmark Attention sudah menggunakan representasi block untuk menemukan konteks relevan. Native Sparse Attention bahkan menggabungkan compression, selection, dan sliding window. Jadi, sekadar menggabungkan local attention dan global attention belum cukup menjadi novelty penelitian.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.neurips.cc\&sz=32)

NeurIPS Papers+1



# **3. Master research roadmap**

Aku menyarankan roadmap penelitian selama 16 minggu sebagai tahap pertama XN-Model.

**01**

**Baseline reproduction**

Implementasi attention dari nolMinggu 1–2

**02**

**Attention behavior analysis**

Mencari karakteristik dan redundansiMinggu 3–4

**03**

**Existing method reproduction**

Membangun pembanding penelitianMinggu 5–6

**04**

**Hypothesis development**

Merumuskan kandidat solusi matematisMinggu 7–8

**05**

**Algorithm development**

Membangun prototype attentionMinggu 9–10

**06**

**Controlled experiments**

Menguji complexity dan information lossMinggu 11–12

**07**

**Language model integration**

Training miniature XN-ModelMinggu 13–14

**08**

**Research validation**

Ablation, dokumentasi dan research paperMinggu 15–16

Jadwal ini merupakan rancangan, bukan tenggat wajib. Jangan maju ke fase berikutnya hanya karena waktu habis; setiap fase harus menghasilkan bukti eksperimen.

# **4. Phase 1 — Reproduce the quadratic attention problem**

**Research ID: X90-ATT-001**

Tujuan pertama bukan mengembangkan solusi, melainkan membuktikan dan mengukur sendiri masalah yang ingin kamu selesaikan.

### **4.1. Experimental environment**

| Komponen                 | Konfigurasi awal                    |
| ------------------------ | ----------------------------------- |
| Hardware                 | Ryzen 3 5300U                       |
| Device                   | CPU                                 |
| Framework                | PyTorch                             |
| Precision                | FP32                                |
| Batch size               | 1                                   |
| Attention head           | 1                                   |
| Head dimension           | 16, 32, 64, 128                     |
| Sequence length          | 128–4.096                           |
| Random seed              | 42, 123, 2026                       |
| Gradient                 | Forward dan backward diuji terpisah |
| Dataset awal             | Synthetic tensors                   |
| Anggaran komputasi cloud | Rp0                                 |

Untuk fase ini tidak perlu dataset teks, tokenizer, GPU, ataupun pretrained LLM.

### **4.2. Implementasikan attention dari nol**

```
import torchimport mathdef standard_attention(Q, K, V, causal=False):    d_k = Q.size(-1)    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)    if causal:        n = Q.size(-2)        mask = torch.ones(            n, n,            dtype=torch.bool,            device=Q.device        ).tril()        scores = scores.masked_fill(            ~mask, float("-inf")        )    probabilities = torch.softmax(scores, dim=-1)    output = probabilities @ V    return output, probabilities
```

Setiap operasi dapat kamu amati sendiri:

```
N = 512D = 64Q = torch.randn(N, D)K = torch.randn(N, D)V = torch.randn(N, D)output, attention = standard_attention(Q, K, V)print("Query:", Q.shape)print("Key:", K.shape)print("Value:", V.shape)print("Attention:", attention.shape)print("Output:", output.shape)
```

Output shape yang diharapkan:

```
Query:     [512, 64]
Key:       [512, 64]
Value:     [512, 64]
Attention: [512, 512]
Output:    [512, 64]
```

Perhatikan bahwa input dan output hanya membutuhkan \\(N\times d\\), tetapi intermediate computation membutuhkan \\(N\times N\\).

Itulah komponen yang akan kamu investigasi.

### **4.3. Benchmarking experiment**

```
import timeimport statisticsimport torchtorch.manual_seed(42)torch.set_num_threads(4)sequence_lengths = [    128, 256, 512, 1024, 2048, 4096]head_dim = 64with torch.inference_mode():    for n in sequence_lengths:        Q = torch.randn(n, head_dim)        K = torch.randn(n, head_dim)        V = torch.randn(n, head_dim)        # Warm-up        for _ in range(3):            standard_attention(Q, K, V)        times = []        for _ in range(7):            start = time.perf_counter()            standard_attention(Q, K, V)            elapsed = time.perf_counter() - start            times.append(elapsed)        score_memory = n * n * 4 / (1024 ** 2)
```

Kode tersebut mengukur latency forward dan ukuran teoretis satu tensor score FP32. Untuk peak memory aktual, jalankan masing-masing konfigurasi dalam subprocess terpisah dan gunakan `/usr/bin/time -v`.

### **4.4. Expected theoretical result**

Full attentionLinear reference (N × 128)

020M40M60M80M1282565121024204840968192

Grafik di atas merupakan pertumbuhan jumlah interaksi secara teoretis, bukan hasil benchmark laptop.

### **4.5. Research questions**

Setelah mendapatkan hasil benchmark, jawab pertanyaan berikut:

- Apakah runtime aktual mengikuti pertumbuhan kuadratik?
- Apakah \\(d_k\\) memengaruhi bottleneck yang dominan?
- Seberapa besar memory forward dibanding backward?
- Apakah materialisasi attention matrix menjadi bottleneck utama?
- Pada sequence length berapa CPU mulai kesulitan?
- Seberapa besar perbedaan naive attention dibanding PyTorch SDPA?

**Deliverable:** Dataset hasil benchmark, grafik scaling, analisis kompleksitas, dan laporan reproduksi pertama.

# **5. Phase 2 — Investigate the nature of attention**

**Research ID: X90-ATT-002**

Ini merupakan fase terpenting sebelum membuat inovasi. Kamu harus mencari alasan mengapa kita mungkin tidak perlu menghitung seluruh interaksi token.

## **5.1. Hypothesis A — Attention redundancy**

Hipotesis:

> Tidak semua pasangan token memberikan kontribusi yang signifikan terhadap output attention.

Misalkan satu query menghasilkan attention distribution berikut.

### **Contoh distribusi probabilitas attention**

Token 1

45%

Token 2

25%

Token 3

15%

Token 4

8%

Token 5

3%

Token 6

2%

Token 7

1%

Token 8

1%

Token yang dipertahankan

# **37,5%**

Probability mass dipertahankan

# **85%**

Distribusi hipotetis untuk ilustrasi penelitian.

Tiga token pertama sudah memberikan 85% dari total attention probability.

Pertanyaannya:

**Bisakah kita menemukan ketiga token tersebut tanpa menghitung score seluruh token terlebih dahulu?**

Jika kamu menghitung \\(QK^T\\) terlebih dahulu, kemudian mengambil top-k, kamu sebenarnya belum menyelesaikan quadratic computation.

Ini merupakan perbedaan penting antara sparse output dan efficient computation.

## **5.2. Experiment — Attention concentration**

Implementasikan pengukuran:

\\[ C_k=\sum\_{j\in \operatorname{TopK}(A_i)} A\_{ij} \\]

Artinya, berapa banyak probability mass yang terkandung dalam k token paling relevan.

```
def attention_concentration(attention, k):    top_values = torch.topk(        attention,        k=k,        dim=-1    ).values    coverage = top_values.sum(dim=-1)    return coverage.mean().item()
```

Uji berbagai konfigurasi:

| Experiment | Token dipertahankan |
| ---------- | ------------------- |
| E01        | 1%                  |
| E02        | 2%                  |
| E03        | 5%                  |
| E04        | 10%                 |
| E05        | 25%                 |
| E06        | 50%                 |
| E07        | 100%                |

Jangan hanya menggunakan random Q, K, dan V. Gunakan beberapa distribusi yang berbeda serta QKV yang diambil dari model kecil terlatih.

## **5.3. Hypothesis B — Attention locality**

Hipotesis:

> Sebagian hubungan informasi memiliki karakteristik lokal, tetapi informasi penting tertentu berada sangat jauh.

Contoh attention heatmap hipotetis dengan kombinasi local dan long-range interactions.

Contoh kalimat:

> Einstein mengembangkan teori relativitas. Setelah ribuan token pembahasan lainnya, ia memperoleh penghargaan atas penelitiannya.

Kata "ia" mungkin perlu mengakses informasi dari ribuan token sebelumnya.

Sliding window saja berpotensi kehilangan hubungan tersebut.

Eksperimen yang harus dilakukan adalah mengukur attention mass berdasarkan jarak token:

\\[ L(w)= \frac{1}{N}\sum\_{i=1}^{N} \sum\_{j=\max(1,i-w+1)}^{i} A\_{ij} \\]

Uji window:

\\(w\in\\{8,16,32,64,128,256,512\\}\\)

Cari apakah karakteristik locality berbeda pada setiap layer dan head.

## **5.4. Hypothesis C — Low-rank structure**

Hipotesis:

> Attention matrix memiliki struktur tertentu yang dapat direpresentasikan menggunakan dimensi lebih kecil.

Lakukan Singular Value Decomposition:

\\[ A=U\Sigma V^T \\]

Kemudian aproksimasi:

\\[ A_r=U_r\Sigma_rV_r^T \\]

```
U, S, Vh = torch.linalg.svd(    attention,    full_matrices=False)energy = torch.cumsum(S ** 2, dim=0)energy = energy / energy[-1]for rank in [4, 8, 16, 32, 64]:    if rank <= S.numel():        print(rank, energy[rank - 1].item())
```

Jika rank 32 dapat merepresentasikan sebagian besar energi matriks, terdapat indikasi bahwa struktur matriks tersebut dapat dikompresi.

Namun, melakukan SVD terhadap full attention matrix bukan solusi efisien. Ini hanya alat investigasi untuk menemukan struktur yang mungkin bisa dimanfaatkan algoritma berikutnya.

## **5.5. Hypothesis D — Attention entropy**

Gunakan Shannon entropy untuk mengukur seberapa tersebar attention distribution.

\\[ H(A_i)=-\sum_j A\_{ij}\log A\_{ij} \\]

**Low entropy**

Attention terkonsentrasi. Berpotensi menggunakan sedikit token.

**High entropy**

Attention tersebar. Mungkin membutuhkan konteks lebih luas.

Dari sini muncul ide:

Mengapa semua query harus memiliki computational budget yang sama, padahal kebutuhan informasi setiap query bisa berbeda?

Tetapi entropy sebenarnya juga membutuhkan attention distribution. Tantangan penelitiannya adalah menemukan indikator konsentrasi yang murah sebelum full attention dihitung.

# **6. Phase 3 — Reproduce existing solutions**

**Research ID: X90-ATT-003**

Sebelum membuat algoritma sendiri, implementasikan beberapa mekanisme pembanding.

## **6.1. Matrix associativity**

Ini merupakan salah satu dasar matematis linear attention.

Pada perkalian matriks biasa:

\\[ (QK^T)V=Q(K^TV) \\]

Kedua operasi menghasilkan nilai yang sama secara matematis, tetapi computational cost-nya berbeda.

### **Standard matrix multiplication order**

Intermediate matrix: N × N. Complexity O(N²d).

### **Reordered matrix multiplication**

Intermediate matrix hanya d × d. Secara matematis, Q dikalikan dari sebelah kiri: Q(KᵀV). Complexity O(Nd²), dengan asumsi dimensi value sama dengan key.

Masalahnya, softmax tidak dapat dipindahkan begitu saja.

\\[ \operatorname{softmax}(QK^T)V \neq Q\operatorname{softmax}(K^TV) \\]

Karena itu diperlukan alternatif seperti kernel feature mapping.

## **6.2. Implementasi simple linear attention**

```
import torch.nn.functional as Fdef linear_attention(Q, K, V, eps=1e-6):    Q = F.elu(Q) + 1    K = F.elu(K) + 1    KV = K.transpose(-2, -1) @ V    normalizer = Q @ K.sum(        dim=-2,        keepdim=False    ).unsqueeze(-1)    output = (Q @ KV) / (normalizer + eps)    return output
```

Ini adalah contoh non-causal kernel attention, bukan exact softmax attention. Untuk autoregressive language model diperlukan causal prefix state atau recurrent formulation agar tidak membaca future tokens.

Pendekatan linear attention menggunakan kernel dan recurrent state sudah diperkenalkan antara lain pada paper *Transformers Are RNNs* tahun 2020.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



## **6.3. Baseline research ladder**

| ID | Baseline              | Fungsi                     |
| -- | --------------------- | -------------------------- |
| B0 | Naive full attention  | Ground truth               |
| B1 | PyTorch SDPA          | Optimized exact baseline   |
| B2 | Sliding window        | Local sparsity             |
| B3 | Oracle top-k          | Referensi kualitas pruning |
| B4 | Random sparse         | Control experiment         |
| B5 | Linear attention      | Kernel approximation       |
| B6 | Block routing         | Structured sparse baseline |
| B7 | Quest-style selection | Query-aware block baseline |
| B8 | Proposed XN-Attention | Kandidat penelitian        |

Oracle top-k menggunakan score lengkap untuk mengetahui token terbaik. Gunakan sebagai referensi kualitas, bukan sebagai bukti peningkatan computational efficiency.

# **7. Phase 4 — Develop your own research hypothesis**

Di sini kamu mulai melakukan penelitian yang lebih independen.

Ada beberapa arah yang menurutku layak kamu investigasi.

**1. Adaptive computational budget**

Setiap query mendapatkan jumlah interaksi sesuai kebutuhan informasi.

Kesulitan

**2. Hierarchical token interaction**

Mencari konteks relevan melalui struktur tree, bukan memeriksa semua token.

Kesulitan

**3. Error-bounded sparse attention**

Mengurangi komputasi dengan batas kesalahan output yang dapat dihitung.

Kesulitan

**4. Context compression**

Mengompresi kelompok token tanpa kehilangan informasi yang dibutuhkan query.

Kesulitan

**5. Alternative attention mathematics**

Mendesain formulasi matematis pengganti softmax dot-product attention.

Kesulitan

Untuk penelitian pertamamu, aku paling menyarankan kombinasi tiga arah pertama.

# **8. Proposed experiment — XN Attention V0**

**Working name:** Hierarchical Error-Bounded Adaptive Attention (HEBA)

Nama ini hanya nama sementara untuk prototype penelitian, belum merupakan metode baru yang terbukti orisinal.

## **8.1. Research question**

> Can hierarchical query-aware token selection reduce attention computation while providing a controllable bound on attention output approximation error?

Dalam bahasa sederhana:

Bisakah model mencari informasi penting secara bertingkat, menghitung hanya bagian yang dibutuhkan, dan mengetahui kapan informasi yang diperoleh sudah cukup?

## **8.2. Proposed architecture**

Proposed experimental architecture. Computational budget bersifat adaptif terhadap query.

Perbedaan konsepnya dari fixed top-k adalah model tidak selalu mengambil jumlah token yang sama. Model menambah pencarian sampai batas toleransi kesalahan terpenuhi.

## **8.3. Step 1 — Hierarchical context representation**

Misalkan sequence memiliki 4.096 token.

Bagi menjadi block berisi 64 token.

\\[ G=\frac{4096}{64}=64 \\]

Buat representasi hierarkis dari block tersebut.

Pencarian dimulai dari representasi konteks kasar, kemudian turun menuju block dan token individual yang relevan.

Setiap block menyimpan statistik key:

\\[ \mu_b=\frac{1}{|b|}\sum\_{j\in b}k_j \\]

dan radius:

\\[ r_b=\max\_{j\in b}\\|k_j-\mu_b\\|\_2 \\]

Artinya, kita memiliki representasi pusat dari block beserta jarak terjauh key terhadap pusatnya.

## **8.4. Step 2 — Mathematical upper bound**

Ini bagian matematis yang menarik untuk kamu teliti.

Untuk setiap key \\(k_j\\) di dalam block:

\\[ q^Tk_j=q^T\mu_b+q^T(k_j-\mu_b) \\]

Berdasarkan Cauchy–Schwarz inequality:

\\[ q^T(k_j-\mu_b) \leq \\|q\\|\_2\\|k_j-\mu_b\\|\_2 \\]

Maka:

\\[ \boxed{ q^Tk_j\leq q^T\mu_b+\\|q\\|\_2r_b } \\]

Setelah scaling:

\\[ u_b(q)= \frac{q^T\mu_b+\\|q\\|\_2r_b}{\sqrt{d_k}} \\]

Dengan formula ini kamu dapat memperkirakan batas maksimum score seluruh token dalam block tanpa menghitung masing-masing token.

Ilustrasi geometri dua dimensi. Pada model nyata, key berada dalam ruang berdimensi lebih tinggi.

Kamu juga dapat membandingkan spherical bound ini dengan coordinate-wise minimum dan maximum yang digunakan Quest. Quest merupakan prior art yang sangat relevan, sehingga penggunaan block upper bound saja tidak bisa diklaim sebagai novelty.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



## **8.5. Step 3 — Estimate discarded probability mass**

Misalkan seluruh token dibagi menjadi dua kelompok:

- \\(S\\): selected tokens.
- \\(T\\): discarded tokens.

Dengan score \\(s_j=q^Tk_j/\sqrt{d_k}\\), definisikan:

\\[ Z_S=\sum\_{j\in S}e^{s_j} \\]

Karena kita memiliki upper bound score untuk setiap block yang belum dibuka:

\\[ Z_T\leq U_T = \sum\_{b\in T\_{\text{blocks}}}|b|e^{u_b} \\]

Maka batas maksimum probability mass yang dibuang adalah:

\\[ \boxed{ \delta\leq\frac{U_T}{Z_S+U_T} } \\]

Jika hasilnya cukup kecil, kita dapat menghentikan pencarian. Jika terlalu besar, buka block berikutnya.

Untuk implementasi aktual, hitung partition function menggunakan log-space dan `logsumexp` agar tidak terjadi numerical overflow.

## **8.6. Step 4 — Bound the attention output error**

Full attention output:

\\[ o=\sum_j p_jv_j \\]

Sparse output yang dinormalisasi ulang:

\\[ \hat{o}= \frac{\sum\_{j\in S}p_jv_j}{1-\delta} \\]

Jika seluruh value memiliki norm yang dibatasi:

\\[ \\|v_j\\|\_2\leq R \\]

Maka:

\\[ \boxed{ \\|o-\hat{o}\\|\_2\leq 2R\delta } \\]

Artinya kita memiliki batas kesalahan pada output attention berdasarkan probability mass yang dibuang.

Contohnya, jika \\(\delta=0.01\\) dan \\(R=1\\), batas kesalahan output dalam L2 norm adalah 0,02.

Hubungan antara discarded probability mass dan output error juga telah dibahas dalam penelitian *A Mathematical Theory of Top-k Sparse Attention via Total Variation Distance*. Jadi derivasi tersebut merupakan fondasi eksperimen, bukan otomatis kontribusi baru.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



## **8.7. Adaptive error budget simulator**

Selected partition mass (Zs)

**10.0**

Unexplored mass upper bound (Ut)

**0.10**

Maximum value norm (R)

**1.0**

Maximum permitted error

**0.05**

Discarded mass upper bound

# **0.990%**

Output L2 error bound

# **0.0198**

**Stop computation**

Batas kesalahan sudah memenuhi toleransi.

Ini bukan sekadar membuang token yang dianggap kurang penting. Algoritma mencoba mengukur risiko dari keputusan untuk tidak menghitung token tersebut.

Namun, batas kesalahan ini berlaku untuk satu operasi attention dengan QKV tetap. Tidak otomatis menjamin kualitas akhir seluruh language model karena error dapat terakumulasi antarlayer.

# **9. Phase 5 — Analyze the proposed computational complexity**

Bagian ini menentukan apakah prototype benar-benar menyelesaikan masalah kuadratik atau hanya menyembunyikannya.

## **9.1. Flat block selection**

Jika setiap query tetap memeriksa seluruh block:

\\[ G=\frac{N}{b} \\]

Biaya routing seluruh query:

\\[ O\left(\frac{N^2d}{b}\right) \\]

Kemudian memilih \\(k\\) block:

\\[ O(Nkbd) \\]

Sehingga:

\\[ T(N)=O\left(\frac{N^2d}{b}+Nkbd\right) \\]

Jika ukuran block \\(b\\) tetap, algoritma tersebut masih kuadratik terhadap N.

Jika \\(b\\) tumbuh mengikuti \\(\sqrt N\\), dengan k dan d tetap serta routing yang efisien, ekspresi ini secara teoretis dapat menjadi sekitar \\(O(N^{1.5}d)\\). Tetapi kualitas representasi block dan asumsi k tetap harus diuji.

## **9.2. Hierarchical block selection**

Dengan struktur tree, definisikan:

- \\(m\\): rata-rata node yang diperiksa setiap query.
- \\(t\\): rata-rata raw tokens yang dihitung setiap query.
- \\(d\\): head dimension.

Biaya utama:

\\[ T(N)=O(Nd(m+t)) \\]

Ditambah pembangunan tree, pengelolaan priority queue, dan overhead memory access.

Jika secara empiris kita berhasil mendapatkan:

\\[ m=O(\log N) \\]

dan:

\\[ t=O(\log N) \\]

maka target scaling-nya mendekati:

\\[ O(Nd\log N) \\]

**Tetapi ini merupakan hipotesis, bukan jaminan.** Jika upper bound terlalu longgar, algoritma dapat dipaksa membuka seluruh block sehingga kembali menjadi kuadratik.

### **Comparison of theoretical growth rates**

O(N²)

O(N¹·⁵)

O(N log N)

O(N)

Perbandingan fungsi pertumbuhan matematis pada skala logaritmik, bukan performa algoritma yang sudah teruji.

## **9.3. Quantitative computational target**

### **Hypothetical interaction cost**

Sequence length

**16,384**

1K

16K

128K

Block size

163264128

Selected blocks per query

**4**

Assumed visited tree nodes per query

**32**

Full attention

268,435,456

Flat block routing

8,388,608

Hierarchical routing

4,718,592

Hypothetical reduction in counted interactions

# **56.9×**

Asumsi seluruh query memiliki budget rata-rata yang sama. Satu node evaluation tidak identik dengan satu token dot product. Ini bukan estimasi speedup aktual dan belum mencakup overhead tree, causal masking, backward, maupun memory access.

# **10. Phase 6 — Full experimental design**

## **10.1. Synthetic dataset generation**

Kamu perlu menciptakan situasi yang berbeda agar algoritma tidak hanya berhasil pada data yang menguntungkannya.

| Dataset               | Karakteristik             | Tujuan                     |
| --------------------- | ------------------------- | -------------------------- |
| Random Gaussian       | QKV acak                  | General baseline           |
| Clustered keys        | Key membentuk cluster     | Hierarchical routing       |
| Local correlation     | Token berdekatan mirip    | Local attention            |
| Sparse salient key    | Satu key sangat relevan   | Rare information retrieval |
| Uniform attention     | Semua key relevan         | Worst-case scenario        |
| Distributed relevance | Banyak key jauh relevan   | Global reasoning           |
| Adversarial outlier   | Block summary menyesatkan | Robustness                 |
| Real-model QKV        | Aktivasi model terlatih   | Realistic evaluation       |

Contoh visual karakteristik data:

Random distribution

Clustered distribution

Salient outlier

Overlapping clusters

Khusus uniform attention, jangan memaksakan metode sparse untuk berhasil. Jika setiap token benar-benar penting, algoritma harus dapat mengakui kebutuhan untuk menghitung lebih banyak token.

## **10.2. Experiment registry**

| ID      | Experiment              | Independent variable    |
| ------- | ----------------------- | ----------------------- |
| EXP-001 | Complexity scaling      | Sequence length         |
| EXP-002 | Memory scaling          | Sequence length         |
| EXP-003 | Head dimension scaling  | 16–128                  |
| EXP-004 | Attention concentration | Top-k ratio             |
| EXP-005 | Attention locality      | Window size             |
| EXP-006 | Rank analysis           | Projection rank         |
| EXP-007 | Entropy analysis        | Input distribution      |
| EXP-008 | Routing efficiency      | Block size              |
| EXP-009 | Tree efficiency         | Tree depth              |
| EXP-010 | Bound comparison        | Sphere vs min-max       |
| EXP-011 | Error certificate       | Error tolerance         |
| EXP-012 | Rare-token retrieval    | Outlier position        |
| EXP-013 | Worst-case scaling      | Uniform relevance       |
| EXP-014 | Numerical stability     | Score magnitude         |
| EXP-015 | Gradient comparison     | Attention method        |
| EXP-016 | Language model quality  | Attention mechanism     |
| EXP-017 | Context extrapolation   | Test sequence length    |
| EXP-018 | Ablation study          | Architecture components |

## **10.3. Evaluation metrics**

Kamu harus mengukur tiga kategori performa sekaligus.

**Computational efficiency**

| Metric                | Measurement        |
| --------------------- | ------------------ |
| Forward latency       | Milliseconds       |
| Backward latency      | Milliseconds       |
| Peak RAM              | MiB                |
| Throughput            | Tokens/second      |
| Exact dot products    | Count              |
| Tree node evaluations | Count              |
| Scaling exponent      | Log-log regression |

**Mathematical fidelity**

Mean squared error:

\\[ \operatorname{MSE}= \frac{1}{Nd_v} \sum\_{i,j}(O\_{ij}-\hat O\_{ij})^2 \\]

Relative L2 error:

\\[ E\_{\mathrm{relative}}= \frac{\\|O-\hat O\\|\_F} {\\|O\\|\_F+\epsilon} \\]

Cosine similarity:

\\[ \operatorname{CosSim}(o,\hat o) = \frac{o\cdot\hat o} {\\|o\\|\\|\hat o\\|} \\]

Tambahkan retained probability mass, certificate violation rate, maximum error, dan persentil ke-95 error.

**Model intelligence**

| Metric               | Tujuan                       |
| -------------------- | ---------------------------- |
| Validation loss      | Kemampuan language modeling  |
| Perplexity           | Kualitas prediksi token      |
| Associative recall   | Mengingat hubungan key-value |
| Long-range retrieval | Menemukan informasi lama     |
| Copy accuracy        | Mempertahankan informasi     |
| Training convergence | Stabilitas pembelajaran      |

## **10.4. Measure empirical complexity**

Jangan hanya mengatakan algoritma lebih cepat berdasarkan satu benchmark.

Fit persamaan:

\\[ T(N)=cN^\alpha \\]

Dengan logaritma:

\\[ \log T(N)=\log c+\alpha\log N \\]

```
import numpy as npN = np.array([    128, 256, 512, 1024, 2048, 4096])# Ganti dengan hasil benchmark aktual.latency = np.array([    0.2, 0.8, 3.2, 12.8, 51.2, 204.8])alpha, intercept = np.polyfit(    np.log(N),    np.log(latency),    1)print("Scaling exponent:", alpha)
```

Angka latency di atas sengaja dibuat sintetis sebagai contoh regresi, bukan hasil pengukuran.

### **Interpretasi scaling exponent**

**1.0**

Linear

**1.2**

Near-linear empirical scaling

**1.5**

Subquadratic

**2.0**

Quadratic

**3.0**

Cubic

Empirical scaling yang lebih rendah dari 2 pada rentang pengujian belum merupakan bukti formal bahwa algoritma memiliki worst-case complexity subkuadratik.

# **11. Phase 7 — Integrate into miniature XN-Model**

Setelah operator attention menunjukkan hasil yang baik, baru bangun language model kecil dari nol.

XN-Model V0 menggunakan decoder-only Transformer sebagai backbone eksperimen. Attention merupakan komponen utama yang diganti.

## **11.1. Model configurations**

| Configuration      | XN-Nano | XN-Micro | XN-Small |
| ------------------ | ------- | -------- | -------- |
| d_model            | 64      | 128      | 256      |
| Layers             | 2       | 4        | 6        |
| Heads              | 2       | 4        | 8        |
| Head dimension     | 32      | 32       | 32       |
| FFN dimension      | 256     | 512      | 1.024    |
| Vocabulary         | 256     | 1.024    | 4.096    |
| Training context   | 128     | 256      | 512      |
| Parameter estimasi | 0,12M   | 0,92M    | 5,8M     |

Estimasi parameter menggunakan tied embeddings dan standard dense FFN, tanpa learned positional embedding serta tanpa parameter tambahan routing yang signifikan.

Mulai dari XN-Nano. Jangan langsung XN-Small.

## **11.2. Training pipeline**

\#chatgpt-mermaid-\_r_g3\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_g3\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_g3\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_g3\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_g3\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_g3\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_g3\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_g3\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_g3\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_g3\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_g3\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_g3\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_g3\_ p{margin:0;}#chatgpt-mermaid-\_r_g3\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_g3\_ .label text,#chatgpt-mermaid-\_r_g3\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .node rect,#chatgpt-mermaid-\_r_g3\_ .node circle,#chatgpt-mermaid-\_r_g3\_ .node ellipse,#chatgpt-mermaid-\_r_g3\_ .node polygon,#chatgpt-mermaid-\_r_g3\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .rough-node .label text,#chatgpt-mermaid-\_r_g3\_ .node .label text,#chatgpt-mermaid-\_r_g3\_ .image-shape .label,#chatgpt-mermaid-\_r_g3\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_g3\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .rough-node .label,#chatgpt-mermaid-\_r_g3\_ .node .label,#chatgpt-mermaid-\_r_g3\_ .image-shape .label,#chatgpt-mermaid-\_r_g3\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_g3\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_g3\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_g3\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_g3\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_g3\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_g3\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_g3\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_g3\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_g3\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_g3\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_g3\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_g3\_ .icon-shape,#chatgpt-mermaid-\_r_g3\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_g3\_ .icon-shape p,#chatgpt-mermaid-\_r_g3\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_g3\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_g3\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_g3\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_g3\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_g3\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_g3\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_g3\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_g3\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_g3\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_g3\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_g3\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_g3\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_g3\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_g3\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_g3\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_g3\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .node rect,#chatgpt-mermaid-\_r_g3\_ .node circle,#chatgpt-mermaid-\_r_g3\_ .node ellipse,#chatgpt-mermaid-\_r_g3\_ .node polygon,#chatgpt-mermaid-\_r_g3\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_g3\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_g3\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_g3\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_g3\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_g3\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Synthetic datasetTokenizationInput embeddingsModel forward passCross entropy lossBackpropagationAdamW parameter updateTraining complete?ValidationCompare attention variantsNoYes

Gunakan model yang identik, kecuali mekanisme attention-nya.

| Model   | Attention             |
| ------- | --------------------- |
| Model A | Full attention        |
| Model B | Sliding window        |
| Model C | Linear attention      |
| Model D | Proposed XN Attention |

Untuk perbandingan yang adil, semua model harus mendapatkan training tokens, dataset split, optimizer, dan protokol evaluasi yang setara.

Untuk prototype dengan hard block selection, gradient dapat mengalir melalui token terpilih, tetapi keputusan routing diskret tidak otomatis differentiable. Uji terlebih dahulu sebagai inference-time approximation, kemudian investigasi metode routing yang dapat dilatih.

## **11.3. Dataset progression**

[Juegos De Patrones Y Secuencias Para Niños : Ejercicios De Patrones Online O Para Imprimir - Ibarat Katamu](https://images.openai.com/static-rsc-4/ZESlUjeKC5IquIFXwMIonB_mHm6P4hnepC-oCOa6jBGzNrpweQaU0g-GodQUOWEs-8QWD0xKqbfu6Bxgx2we3BlzCkFH1AhOGJfrgaW3ABhwjfEVE7-4UnRf-5yZmMIpFuVGk-vhELUpEcplUL61XkQ1KpTMZa30ZG6DR4TgCdw?purpose=inline)

**Stage 1 — Synthetic sequence**

Copying, repeating pattern, key-value lookup, dan basic sequence prediction. Dataset dibuat sendiri.

**Stage 2 — Multi-query associative recall**

Menguji kemampuan model menyimpan dan mengambil kembali hubungan key-value dari berbagai posisi. MQAR merupakan task yang digunakan dalam riset Zoology untuk mengevaluasi kelemahan efficient language models pada associative recall.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

ICLR Proceedings



**Stage 3 — Character-level language modeling**

Tiny Shakespeare atau korpus teks kecil dengan tokenizer karakter.

**Stage 4 — Subword-level language modeling**

Subset kecil korpus teks terbuka, apabila komputasi dan hasil fase sebelumnya memungkinkan.

# **12. Phase 8 — Ablation study**

Jika metode XN Attention berhasil, kamu harus mengetahui komponen mana yang menyebabkan keberhasilannya.

| Variant | Hierarchy | Error bound | Adaptive budget | Local window |
| ------- | --------- | ----------- | --------------- | ------------ |
| V0      | Tidak     | Tidak       | Tidak           | Tidak        |
| V1      | Tidak     | Tidak       | Tidak           | Ya           |
| V2      | Ya        | Tidak       | Tidak           | Ya           |
| V3      | Ya        | Ya          | Ya              | Tidak        |
| V4      | Ya        | Tidak       | Ya\*            | Ya           |
| V5      | Ya        | Ya          | Ya              | Ya           |

\*V4 menggunakan adaptive heuristic, bukan mathematical error certificate.

Bandingkan latency, memory, output error, dan retrieval accuracy.

Ablation study penting karena bisa saja performa meningkat bukan karena hierarchical routing, melainkan hanya karena local window. Jika demikian, kamu harus memperbaiki kesimpulan penelitian.

# **13. Research success criteria**

Tetapkan target sebelum menjalankan eksperimen agar kamu tidak mengubah definisi keberhasilan setelah melihat hasilnya.

PROPOSED INITIAL RESEARCH TARGETS

Peak memory reduction

# **≥ 50%**

vs naive full attention

Exact interaction reduction

# **≥ 75%**

Pada structured inputs

Mean cosine similarity

# **≥ 0,98**

Terhadap full attention

Certificate violations

# **0**

Dalam toleransi floating-point

Empirical scaling exponent

# **≤ 1,5**

Pada structured workloads

Recall accuracy drop

# **≤ 2 pp**

vs full attention

Semua angka merupakan target eksperimen yang diusulkan, bukan hasil penelitian. Latency aktual juga wajib dibandingkan dengan PyTorch SDPA dan baseline sparse yang relevan.

Jika tidak mencapai target tersebut, penelitianmu tidak otomatis gagal.

Misalnya, kamu menemukan bahwa hierarchical attention hanya efektif ketika key memiliki tingkat clustering tertentu. Penemuan kondisi keberhasilan dan kegagalan tersebut dapat menjadi kontribusi penelitian, selama pengujian dan analisisnya kuat.

# **14. Research repository structure**

Aku menyarankan repository penelitian terpisah sebelum memasukkannya ke repository utama XN-Model.

```
x90-attention-research/
│
├── README.md
├── pyproject.toml
├── requirements.txt
│
├── research/
│   ├── research_proposal.md
│   ├── research_questions.md
│   ├── literature_review.md
│   ├── mathematical_derivation.md
│   ├── hypothesis_registry.md
│   ├── experiment_registry.md
│   └── failure_analysis.md
│
├── src/
│   ├── attention/
│   │   ├── standard.py
│   │   ├── sdpa.py
│   │   ├── sliding_window.py
│   │   ├── linear.py
│   │   ├── oracle_topk.py
│   │   ├── block_sparse.py
│   │   └── xn_attention.py
│   │
│   ├── routing/
│   │   ├── block_index.py
│   │   ├── hierarchical_tree.py
│   │   ├── sphere_bound.py
│   │   ├── minmax_bound.py
│   │   └── error_certificate.py
│   │
│   ├── models/
│   │   ├── transformer.py
│   │   └── xn_model.py
│   │
│   ├── datasets/
│   │   ├── synthetic.py
│   │   ├── associative_recall.py
│   │   └── text_dataset.py
│   │
│   └── evaluation/
│       ├── complexity.py
│       ├── latency.py
│       ├── memory.py
│       ├── fidelity.py
│       └── recall.py
│
├── experiments/
│   ├── exp_001_baseline/
│   ├── exp_002_attention_analysis/
│   ├── exp_003_linear_attention/
│   ├── exp_004_block_routing/
│   ├── exp_005_hierarchical/
│   ├── exp_006_error_certificate/
│   └── exp_007_language_model/
│
├── configs/
├── notebooks/
├── tests/
├── results/
├── figures/
└── paper/
    ├── manuscript.tex
    └── references.bib
```

Setiap eksperimen menyimpan configuration, random seed, Git commit, hardware, PyTorch version, execution log, dan hasil mentah. Dengan begitu, penelitian bisa direproduksi.

# **15. Mandatory research papers**

Urutan membaca yang aku sarankan, dari dasar sampai paper yang dekat dengan kandidat penelitianmu.

| No. | Paper                                                                                                      | Fokus                          |
| --- | ---------------------------------------------------------------------------------------------------------- | ------------------------------ |
| 1   | [Attention Is All You Need](https://arxiv.org/abs/1706.03762?utm_source=chatgpt.com)                       | Mathematical foundation        |
| 2   | [Linformer](https://arxiv.org/abs/2006.04768?utm_source=chatgpt.com)                                       | Low-rank attention             |
| 3   | [Transformers Are RNNs](https://arxiv.org/abs/2006.16236?utm_source=chatgpt.com)                           | Linear attention               |
| 4   | [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794?utm_source=chatgpt.com)            | Kernel approximation           |
| 5   | [Longformer](https://arxiv.org/abs/2004.05150?utm_source=chatgpt.com)                                      | Local dan global attention     |
| 6   | [FlashAttention](https://arxiv.org/abs/2205.14135?utm_source=chatgpt.com)                                  | Memory dan hardware            |
| 7   | [Landmark Attention](https://arxiv.org/abs/2305.16300?utm_source=chatgpt.com)                              | Block retrieval                |
| 8   | [Fast Attention Requires Bounded Entries](https://arxiv.org/abs/2302.13214?utm_source=chatgpt.com)         | Complexity lower bounds        |
| 9   | [Zoology](https://arxiv.org/abs/2312.04927?utm_source=chatgpt.com)                                         | Recall limitations             |
| 10  | [Quest](https://arxiv.org/abs/2406.10774?utm_source=chatgpt.com)                                           | Query-aware upper bounds       |
| 11  | [Native Sparse Attention](https://arxiv.org/abs/2502.11089?utm_source=chatgpt.com)                         | Hierarchical sparse processing |
| 12  | [A Mathematical Theory of Top-k Sparse Attention](https://arxiv.org/abs/2512.07647?utm_source=chatgpt.com) | Error bounds                   |
| 13  | [Efficiently Approximating Attention Is Hard](https://arxiv.org/abs/2609.37261?utm_source=chatgpt.com)     | Approximation limitations      |

Jangan hanya membaca abstract. Untuk setiap paper, catat problem, mathematical assumptions, algorithm, complexity analysis, experimental setup, limitations, dan kemungkinan research gap.

# **16. Zero-budget research strategy**

Dengan kondisi komputasimu, penelitian dapat dibagi menjadi beberapa tingkat.

| Level | Research workload             | Infrastruktur                               |
| ----- | ----------------------------- | ------------------------------------------- |
| L0    | Mathematical derivation       | Kertas, Python                              |
| L1    | Tensor-level experiments      | Laptop CPU                                  |
| L2    | Synthetic attention benchmark | Laptop CPU                                  |
| L3    | Miniature language model      | Laptop CPU                                  |
| L4    | Model jutaan parameter        | Laptop atau free notebook GPU jika tersedia |
| L5    | Larger-scale validation       | Kolaborasi riset atau compute grant         |

Fase L0 sampai L3 dirancang tanpa biaya cloud tambahan. Free GPU tidak harus menjadi dependensi utama penelitian karena kuota dan ketersediaannya tidak terjamin.

Untuk membuat research paper, kamu tidak harus membuktikan metode pada model 7B terlebih dahulu. Penelitian algoritmik skala kecil dapat bernilai apabila memiliki pertanyaan yang jelas, analisis matematika, pembanding kuat, eksperimen yang dapat direproduksi, dan kontribusi yang benar-benar dibedakan dari prior art.

# **17. Execution checklist — 14 hari pertama**

### **Research Sprint 01**

0/14 selesai

**Day 01** — Implement standard attention dari nol

**Day 02** — Validasi dengan PyTorch SDPA

**Day 03** — Benchmark sequence scaling

**Day 04** — Benchmark peak memory dan backward

**Day 05** — Visualisasikan attention heatmap

**Day 06** — Analisis top-k concentration

**Day 07** — Analisis attention entropy

**Day 08** — Analisis locality dan token distance

**Day 09** — Analisis SVD dan effective rank

**Day 10** — Implement sliding window attention

**Day 11** — Implement simple linear attention

**Day 12** — Buat clustered dan adversarial dataset

**Day 13** — Implement block relevance upper bound

**Day 14** — Tulis research report pertama

&#x20;Copy research checklist

# **18. Final research direction**

Kalau penelitian ini menjadi bagian dari roadmap dua tahun X90 Research Labs, aku akan menyusunnya menjadi evolusi berikut:

1. **XN-Attention V0**

   Investigasi mathematical structure dan bottleneck standard attention.
2. **XN-Attention V1**

   Hierarchical routing dan error-controlled approximation.
3. **XN-Attention V2**

   Trainable routing, adaptive computation, dan gradient optimization.
4. **XN-Model V0**

   Miniature language model dengan experimental attention.
5. **XN-Model V1**

   Investigasi arsitektur long-context language model.
6. **XN Architecture**

   Pengembangan arsitektur yang lebih independen apabila hasil riset sebelumnya mendukung.

Potensi judul research paper pertamamu:

**Towards Error-Bounded Subquadratic Attention: A Hierarchical Adaptive Computation Framework for Long-Context Language Models**

Namun, gunakan judul tersebut sebagai working title. Kandidat algoritma di atas belum diimplementasikan dan belum diuji, novelty-nya belum dipastikan melalui literature review menyeluruh, dan target subquadratic-nya belum terbukti. Seluruh keputusan konfigurasi dan target numerik dalam roadmap merupakan usulan awal yang perlu kamu validasi sendiri.

Menurutku, hal paling menarik dari masalah ini bukan sekadar bagaimana membuat attention lebih cepat, melainkan bagaimana membuat model **mengetahui informasi mana yang tidak perlu dihitung, tanpa terlebih dahulu menghitung semuanya**.

Jika kamu menemukan mekanisme untuk melakukan itu secara efisien, terukur, stabil, dan dapat dilatih, kamu berpotensi memiliki fondasi penelitian arsitektur model sendiri.
