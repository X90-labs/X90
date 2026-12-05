# **X90 Research Labs — Positional Representation Research**

## **Full Experimental Research Blueprint v1.0**

Eksperimen ini dapat menjadi proyek penelitian fundamental pertamamu untuk menuju pengembangan **XN-Model**, yaitu arsitektur model yang nantinya kamu kembangkan sendiri di bawah X90 Research Labs.

Saya akan merancang penelitian ini bukan sekadar untuk membandingkan accuracy beberapa Positional Encoding, tetapi untuk memahami:

- Mengapa Transformer mampu atau gagal memahami posisi.
- Bagaimana representasi posisi memengaruhi mekanisme Attention.
- Bagaimana frekuensi sinusoidal memengaruhi pembelajaran.
- Mengapa model yang dilatih menggunakan sequence pendek dapat gagal pada sequence panjang.
- Bagaimana hubungan antara dimensi, frekuensi, generalisasi, dan computational efficiency.
- Bagaimana merancang, mengimplementasikan, serta memvalidasi alternatif positional representation sendiri.

Penelitian akan dimulai dengan model kecil yang dapat dijalankan menggunakan CPU laptop Lenovo IdeaPad Slim 3 Ryzen 3 5300U milikmu, tanpa membutuhkan layanan GPU berbayar atau API LLM.

Target akhirnya bukan hanya mendapatkan model, melainkan menghasilkan **research repository, experimental framework, mathematical analysis, reproducible benchmark, dan draft scientific paper**.

# **PART I — RESEARCH FOUNDATION**

## **1. Identitas penelitian**

| Komponen              | Deskripsi                                           |
| --------------------- | --------------------------------------------------- |
| Research organization | X90 Research Labs                                   |
| Research ID           | X90-RES-001                                         |
| Research project      | Positional Representation Learning                  |
| Research domain       | Deep Learning, Transformer, Representation Learning |
| Research type         | Controlled experimental research                    |
| Model                 | XN-Micro Transformer                                |
| Framework             | PyTorch                                             |
| Hardware              | CPU-first                                           |
| Target biaya tambahan | Rp0                                                 |
| Rencana durasi        | 12 minggu                                           |
| Target output         | Open-source research dan scientific paper           |

### **Proposed research title**

**Understanding Positional Representation in Resource-Constrained Transformers: A Systematic Study of Frequency, Geometry, and Length Generalization**

Alternatif judul yang lebih fokus:

*The Effect of Frequency Distribution on Positional Encoding and Length Generalization in Small-Scale Transformers.*

Saya menyarankan judul kedua apabila nantinya kamu ingin menghasilkan paper dengan fokus kontribusi ilmiah yang lebih spesifik.

## **2. Research background**

Permasalahan yang ingin kita pelajari adalah Transformer dapat dilatih dengan sequence sepanjang 64 token, tetapi belum tentu mampu menyelesaikan tugas yang sama ketika diberikan sequence sepanjang 128, 256, atau 512 token.

Padahal secara konseptual, algoritma yang dibutuhkan untuk menyelesaikan tugas tersebut mungkin tidak berubah.

### **Train short, test long**

Pertanyaan fundamentalnya adalah:

**Apakah Transformer benar-benar mempelajari algoritma dan struktur posisi, atau hanya mempelajari pola yang berlaku pada distribusi panjang sequence saat training?**

Kemampuan menggeneralisasi ke sequence yang lebih panjang disebut **Length Generalization** atau, dalam konteks tertentu, **Length Extrapolation**.

## **3. Literature review dan positioning penelitian**

Topik ini sudah menjadi bidang penelitian aktif. Oleh karena itu, kita tidak boleh langsung mengklaim bahwa membandingkan Sinusoidal, RoPE, dan ALiBi merupakan novelty baru.

Beberapa penelitian sebelumnya bahkan sudah membandingkan berbagai mekanisme positional representation pada tugas algoritmik.

| Penelitian                                                                 | Tahun | Fokus                                          |
| -------------------------------------------------------------------------- | ----- | ---------------------------------------------- |
| Attention Is All You Need                                                  | 2017  | Sinusoidal Positional Encoding                 |
| RoFormer                                                                   | 2021  | Rotary Position Embedding                      |
| Train Short, Test Long                                                     | 2022  | ALiBi dan length extrapolation                 |
| The Impact of Positional Encoding on Length Generalization in Transformers | 2023  | Perbandingan berbagai positional encoding      |
| Randomized Positional Encodings Boost Length Generalization                | 2023  | Randomisasi posisi saat training               |
| What Algorithms Can Transformers Learn?                                    | 2024  | Generalisasi algoritma melalui Transformer     |
| Transformers Can Achieve Length Generalization But Not Robustly            | 2024  | Sensitivitas generalisasi terhadap konfigurasi |

Penelitian Kazemnejad et al. pada NeurIPS 2023 sangat relevan. Mereka membandingkan beberapa mekanisme positional encoding, termasuk RoPE, ALiBi, dan Transformer tanpa positional encoding. Hasil mereka juga menunjukkan bahwa NoPE merupakan baseline penting pada arsitektur decoder-only.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

NeurIPS Papers+1



Penelitian Zhou et al. menunjukkan bahwa kemampuan length generalization juga berkaitan dengan jenis tugas, representasi algoritma, format data, dan mekanisme positional encoding.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://machinelearning.apple.com\&sz=32)

Apple Machine Learning Research+1



### **3.1. Posisi penelitian X90**

Alih-alih hanya mengulang perbandingan model sebelumnya, penelitianmu akan memiliki empat tingkatan.

## **01**

**Reproduction**

Memahami dan mengimplementasikan metode penelitian yang sudah ada.

## **02**

**Controlled benchmarking**

Membandingkan metode pada arsitektur kecil dengan resource yang sama.

## **03**

**Mechanistic investigation**

Menganalisis frekuensi, geometri vektor, gradient, dan attention behavior.

## **04**

**Architecture exploration**

Mengembangkan dan menguji positional representation alternatif.

Potensi kontribusi ilmiah yang lebih menarik adalah menjelaskan hubungan antara **frequency geometry, positional distinguishability, dan length generalization dalam Transformer berkapasitas rendah**.

Ini masih merupakan calon research gap. Novelty sesungguhnya harus diverifikasi dengan literature review yang lebih luas sebelum mengajukan paper.

## **4. Research objectives**

| ID   | Tujuan penelitian                                  |
| ---- | -------------------------------------------------- |
| RO1  | Mengimplementasikan positional encoding dari dasar |
| RO2  | Mengukur kemampuan model memahami urutan           |
| RO3  | Mengukur length generalization                     |
| RO4  | Menganalisis pengaruh frequency base               |
| RO5  | Menganalisis pengaruh model dimension              |
| RO6  | Menginvestigasi geometri positional vector         |
| RO7  | Menginvestigasi attention pattern                  |
| RO8  | Mengukur computational efficiency                  |
| RO9  | Merancang alternatif positional representation     |
| RO10 | Menghasilkan eksperimen yang reproducible          |

## **5. Research questions**

| ID  | Research question                                                                                                   |
| --- | ------------------------------------------------------------------------------------------------------------------- |
| RQ1 | Apakah Transformer tanpa positional encoding mampu menyelesaikan tugas yang sensitif terhadap urutan?               |
| RQ2 | Bagaimana frequency base memengaruhi length generalization?                                                         |
| RQ3 | Bagaimana hidden dimension memengaruhi efektivitas positional encoding?                                             |
| RQ4 | Apakah geometri positional vector berkorelasi dengan performa model?                                                |
| RQ5 | Bagaimana Sinusoidal, Learned PE, RoPE, dan ALiBi dibandingkan pada model kecil?                                    |
| RQ6 | Bagaimana masing-masing metode memengaruhi attention distribution?                                                  |
| RQ7 | Apakah frequency distribution alternatif dapat memperbaiki generalisasi tanpa meningkatkan biaya secara signifikan? |
| RQ8 | Apakah peningkatan performa konsisten pada berbagai task dan random seed?                                           |

## **6. Research hypotheses**

Hipotesis merupakan dugaan yang harus dibuktikan atau ditolak, bukan hasil yang telah diketahui.

| ID | Hipotesis alternatif                                                                                                          |
| -- | ----------------------------------------------------------------------------------------------------------------------------- |
| H1 | Model dengan positional information lebih baik pada tugas yang secara eksplisit membutuhkan urutan dibandingkan encoder NoPE. |
| H2 | Frequency base memengaruhi performa length extrapolation.                                                                     |
| H3 | Frequency base yang lebih besar tidak selalu menghasilkan generalisasi lebih baik.                                            |
| H4 | Hidden dimension memengaruhi kualitas positional representation.                                                              |
| H5 | Positional encoding dengan struktur relatif dapat memberikan keuntungan pada tugas tertentu.                                  |
| H6 | Positional similarity dan collision geometry berkaitan dengan performa model, tetapi bukan satu-satunya faktor penentu.       |
| H7 | Distribusi frekuensi alternatif berpotensi meningkatkan generalisasi dibandingkan sinusoidal standar.                         |

Hipotesis nol untuk setiap pengujian menyatakan bahwa tidak terdapat perbedaan atau hubungan yang diteliti.

Kamu tidak harus membuktikan semua hipotesis benar. Hasil yang menunjukkan bahwa hipotesis salah pun memiliki nilai penelitian jika metodologinya kuat.

### **6.1. Catatan penting dari penelitian terbaru**

Setelah meninjau literatur yang lebih baru, ditemukan bahwa penelitian mengenai distribusi frekuensi juga sudah berkembang cukup jauh.

- *Frequency Bands in RoPE: Base Frequency and Context Length Shape the Interpolation–Extrapolation Trade-off* dipublikasikan pada ICLR 2026.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

  ICLR Proceedings

- *How Data Shapes RoPE Frequency Usage: From Positional Scale Matching to Length Generalization*, preprint Juli 2026, membahas hubungan distribusi data, penggunaan frekuensi, dan generalisasi.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

- *LeRoPE: Learnable RoPE Frequencies Improve Language Modeling*, preprint Juli 2026, mengeksplorasi frekuensi RoPE yang dapat dipelajari.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv



Artinya, sekadar membuat frequency base menjadi trainable belum cukup untuk diklaim sebagai penemuan baru.

Untuk tahap awal, fokuslah pada **reproduction, low-resource benchmarking, dan mechanistic analysis**. Setelah menemukan fenomena empiris yang belum terjelaskan, baru kita mengembangkan arsitektur alternatif.

# **PART II — EXPERIMENTAL SYSTEM ARCHITECTURE**

## **7. End-to-end research pipeline**

01

**Mathematical investigation**

Frequency distribution, norm, similarity, distance, collision, effective rank

02

**Synthetic dataset generation**

Sequence, order, relative position, retrieval, long-range dependency

03

**Model architecture**

Token embedding, positional module, multi-head attention, FFN, prediction head

04

**Training engine**

Forward pass, loss function, backpropagation, AdamW, checkpoint

05

**Evaluation engine**

In-distribution, OOD, length extrapolation, robustness

06

**Mechanistic analysis**

Attention matrix, frequency ablation, gradient, representation geometry

07

**Statistical analysis**

Multiple seeds, confidence interval, effect size, hypothesis testing

08

**Architecture exploration**

Develop custom positional representation and repeat evaluation

09

**Scientific output**

Research paper, source code, datasets, experimental results

## **8. Research methodology**

Jenis penelitian yang digunakan adalah **controlled comparative experiment**.

Kita membangun satu arsitektur Transformer utama, kemudian mengganti mekanisme Positional Encoding tanpa mengubah komponen lain yang tidak berkaitan.

\\[ Model_i=f\_\theta(X,PE_i) \\]

Variabel eksperimen dibagi menjadi tiga kelompok.

### **8.1. Independent variables**

Variabel yang sengaja diubah.

| Variabel                 | Nilai eksperimen                          |
| ------------------------ | ----------------------------------------- |
| Positional mechanism     | NoPE, Sinusoidal, RoPE, ALiBi, Learned PE |
| Frequency base           | 100, 1K, 10K, 100K, 1M                    |
| Hidden dimension         | 32, 64, 128                               |
| Training sequence length | 16–64                                     |
| Testing sequence length  | 16–512                                    |
| Frequency distribution   | Geometric, linear, hybrid, custom         |
| Position offset          | 0, 16, 64, 128, 256                       |
| Architecture type        | Encoder, decoder-only                     |
| Positional amplitude     | 0.25, 0.5, 1, 2                           |

Tidak semua kombinasi dijalankan sekaligus. Itu akan membuat jumlah eksperimen meledak dan tidak sesuai dengan keterbatasan komputasi.

### **8.2. Dependent variables**

Variabel yang diukur dari hasil eksperimen.

| Kategori           | Metrik                            |
| ------------------ | --------------------------------- |
| Prediction quality | Accuracy, cross-entropy loss      |
| Sequence quality   | Exact match, token accuracy       |
| Generalization     | OOD accuracy, generalization gap  |
| Training stability | Gradient norm, loss variance      |
| Representation     | Cosine similarity, effective rank |
| Attention behavior | Entropy, attention distance       |
| Performance        | Training time, inference latency  |
| Resource usage     | RAM, parameter count, throughput  |

### **8.3. Controlled variables**

Variabel yang dibuat konsisten agar perbandingan adil.

| Variabel            | Kontrol                                     |
| ------------------- | ------------------------------------------- |
| Training data       | Identik untuk setiap metode dalam satu seed |
| Evaluation data     | Identik untuk semua model                   |
| Optimizer           | AdamW                                       |
| Learning rate       | Sama pada benchmark utama                   |
| Model backbone      | Sama                                        |
| Number of layers    | Sama                                        |
| Batch size          | Sama                                        |
| Training steps      | Sama                                        |
| Token budget        | Sama dalam konfigurasi yang dibandingkan    |
| Random seeds        | Dipasangkan antarmodel                      |
| Hardware            | CPU yang sama                               |
| Precision           | FP32                                        |
| Evaluation protocol | Sama                                        |

Untuk parameter yang hanya dimiliki oleh metode tertentu, seperti learned positional embedding, jumlah parameter tambahannya harus dicatat secara transparan.

## **9. XN-Micro Transformer architecture**

Kita tidak perlu membangun model dengan miliaran parameter. Model berukuran puluhan ribu parameter sudah cukup untuk memulai penelitian tentang positional information.

### **9.1. Arsitektur awal**

Sinusoidal dan Learned PE bekerja pada embedding. RoPE dan ALiBi masuk ke dalam attention mechanism.

### **9.2. Model configuration**

| Hyperparameter            | Smoke test    | Main experiment |
| ------------------------- | ------------- | --------------- |
| Model dimension           | 32            | 64              |
| Attention heads           | 4             | 4               |
| Head dimension            | 8             | 16              |
| Transformer layers        | 1             | 2               |
| FFN dimension             | 64            | 128             |
| Vocabulary                | 32            | 32              |
| Batch size                | 8             | 16              |
| Dropout                   | 0             | 0.1             |
| Maximum training length   | 32            | 64              |
| Maximum evaluation length | 128           | 512             |
| Data type                 | FP32          | FP32            |
| Optimizer                 | AdamW         | AdamW           |
| Activation                | GELU          | GELU            |
| Normalization             | Pre-LayerNorm | Pre-LayerNorm   |

Diagram sebelumnya menggambarkan komponen block secara konseptual. Implementasi benchmark utama menggunakan Pre-LayerNorm, yaitu normalisasi sebelum attention dan FFN.

Model utama dengan classifier kecil diperkirakan mempunyai sekitar **70.000 parameter**, di luar learned positional embedding tambahan. Jumlah persisnya harus dihitung dari implementasi.

XN-Micro

# **\~70K**

Parameter awal

Hardware target

# **CPU**

Tanpa GPU wajib

Training context

# **64**

Maximum tokens

Testing context

# **512**

8× training context

### **9.3. Encoder atau Decoder?**

Keduanya perlu dipelajari, tetapi sebaiknya dipisahkan sebagai dua eksperimen.

| Karakteristik        | Encoder-only                               | Decoder-only                                     |
| -------------------- | ------------------------------------------ | ------------------------------------------------ |
| Attention            | Bidirectional                              | Causal                                           |
| Pengamatan token     | Seluruh sequence                           | Token sebelumnya                                 |
| Cocok untuk          | Classification, order detection, retrieval | Generation, reversal, language modeling          |
| Posisi tanpa PE      | Tidak mengetahui urutan secara eksplisit   | Bisa memperoleh petunjuk urutan dari causal mask |
| Prioritas penelitian | Tahap pertama                              | Tahap lanjutan                                   |

Mulai dari **encoder-only Transformer** agar lebih mudah mengisolasi kontribusi positional information.

NoPE pada encoder bidirectional dapat dijadikan negative control. Pada decoder-only, NoPE bukan negative control yang sama karena causal mask sendiri membawa struktur urutan.

Ini penting agar hasil eksperimen tidak menghasilkan kesimpulan yang keliru.

## **10. Model variants**

Seluruh model menggunakan backbone XN-Micro yang sama.

| ID | Positional mechanism       | Parameter tambahan       | Prioritas          |
| -- | -------------------------- | ------------------------ | ------------------ |
| M0 | No Positional Encoding     | 0                        | Utama              |
| M1 | Scalar Integer Position    | 0                        | Lanjutan           |
| M2 | Sinusoidal, base 100       | 0                        | Utama              |
| M3 | Sinusoidal, base 10.000    | 0                        | Utama              |
| M4 | Sinusoidal, base 1.000.000 | 0                        | Utama              |
| M5 | Learned Absolute PE        | \\(L\_{train}\times D\\) | Lanjutan           |
| M6 | RoPE, base 10.000          | 0                        | Utama              |
| M7 | ALiBi-style bias           | 0                        | Lanjutan           |
| M8 | Custom Positional Encoding | Bergantung desain        | Research extension |
| M9 | T5-style Relative Bias     | Bergantung desain        | Opsional           |

### **M0 — No Positional Encoding**

\\[ X=E \\]

Digunakan untuk mengukur kemampuan model tanpa positional information eksplisit.

### **M1 — Scalar Integer Position**

\\[ P(p)=\frac{p}{L\_{train}-1}\mathbf{1}\_D \\]

\\[ X=E+P(p) \\]

Posisi dinormalisasi menggunakan panjang training tetap, bukan panjang setiap sequence saat inference.

Untuk panjang lebih besar dari 64, nilainya boleh melebihi 1. Hal tersebut merupakan bagian dari eksperimen extrapolation.

Sebagai kontrol tambahan, kamu juga bisa menguji raw integer position, tetapi magnitude-nya berpotensi mendominasi token embedding.

### **M2, M3, M4 — Sinusoidal Encoding**

\\[ PE\_{p,2i}=\sin(p\omega_i) \\]

\\[ PE\_{p,2i+1}=\cos(p\omega_i) \\]

\\[ \omega_i=b^{-2i/D} \\]

Ketiga model ini hanya berbeda pada nilai basis \\(b\\).

Dengan demikian, perbedaan performanya dapat digunakan untuk menyelidiki pengaruh distribusi frekuensi.

### **M5 — Learned Absolute Positional Encoding**

\\[ P\in\mathbb{R}^{64\times64} \\]

\\[ X_p=E_p+P_p \\]

Jumlah parameter tambahan:

\\[ 64\times64=4096 \\]

Masalahnya adalah model hanya mempunyai representasi posisi yang dilatih sampai indeks 63.

Karena itu, evaluasi harus membedakan:

| Evaluasi               | Mekanisme                                               |
| ---------------------- | ------------------------------------------------------- |
| Length 16–64           | Learned PE normal                                       |
| Length lebih dari 64   | Tidak didukung secara native                            |
| Extended random table  | Parameter posisi baru belum terlatih                    |
| Position interpolation | Memetakan posisi panjang ke tabel yang sudah dipelajari |

Jangan memberikan accuracy nol kepada metode yang memang tidak mendukung panjang tertentu. Laporkan sebagai `unsupported`, kemudian uji strategi extension secara terpisah.

### **M6 — Rotary Positional Embedding**

\\[ Q'\_p=R_pQ_p \\]

\\[ K'\_q=R_qK_q \\]

Sehingga:

\\[ (Q'\_p)^\top K'\_q=Q_p^\top R\_{q-p}K_q \\]

Positional information diterapkan melalui rotasi terhadap Query dan Key pada setiap attention head.

Perlu diperhatikan, frequency dimension RoPE menggunakan **head dimension**, sedangkan sinusoidal additive menggunakan model dimension.

### **M7 — ALiBi**

Pada decoder-only:

\\[ A\_{h,p,q}= \frac{Q_pK_q^\top}{\sqrt{d_h}} -m_h(p-q) \\]

Untuk posisi yang dapat diakses oleh causal attention, yaitu \\(q\leq p\\).

Pada benchmark encoder bidirectional, gunakan adaptasi simetris:

\\[ A\_{h,p,q}= \frac{Q_pK_q^\top}{\sqrt{d_h}} -m_h|p-q| \\]

Laporkan metode kedua sebagai **bidirectional ALiBi-style bias**, bukan implementasi decoder ALiBi asli yang identik.

# **PART III — SYNTHETIC DATASET DESIGN**

## **11. Mengapa menggunakan synthetic dataset?**

Jika langsung melatih Transformer menggunakan Wikipedia, Common Crawl, atau dataset bahasa alami, kamu akan menghadapi beberapa masalah:

- Dataset terlalu besar untuk eksperimen CPU.
- Sulit memisahkan kemampuan bahasa dan kemampuan memahami posisi.
- Sulit menentukan apakah model memahami algoritma atau hanya menghafal pola.
- Sulit menghasilkan ground truth yang terkontrol.
- Biaya komputasi meningkat tanpa harus menjawab research question utama.

Synthetic dataset membuat kita mampu menentukan aturan, panjang sequence, distribusi posisi, dan ground truth secara eksplisit.

Kita bahkan bisa membuat jutaan sampel tanpa mengunduh dataset eksternal, walaupun untuk laptopmu tidak perlu menyimpan atau melatih semuanya sekaligus.

## **12. Vocabulary design**

| Token              | ID    | Fungsi                |
| ------------------ | ----- | --------------------- |
| PAD                | 0     | Padding               |
| CLS                | 1     | Classification token  |
| BOS                | 2     | Beginning of sequence |
| EOS                | 3     | End of sequence       |
| SEP                | 4     | Pemisah sequence      |
| A                  | 5     | Marker A              |
| B                  | 6     | Marker B              |
| QUERY              | 7     | Query token           |
| 16 payload symbols | 8–23  | Konten sintetis       |
| Reserved           | 24–31 | Task berikutnya       |

Tidak diperlukan BPE tokenizer atau SentencePiece untuk fase pertama. Setiap simbol langsung direpresentasikan sebagai integer token ID.

## **13. Task 01 — Order Detection**

Prioritas pertama

Tujuan eksperimen ini adalah menguji apakah model mampu mengetahui urutan relatif dua token.

Contoh dataset:

Sample 1

CLS

X

A

Y

Z

B

X

Y

**Class 1 — A sebelum B**

Sample 2

CLS

X

B

Y

Z

A

X

Y

**Class 0 — B sebelum A**

Kedua sequence mempunyai kumpulan token yang identik. Satu-satunya perubahan adalah posisi A dan B.

### **Mathematical formulation**

\\[ y= \begin{cases} 1,& pos(A)\<pos(B)\\\ 0,& pos(A)>pos(B) \end{cases} \\]

Model menerima sequence dan menghasilkan binary classification melalui representasi CLS.

\\[ \hat{y}=\operatorname{softmax}(W_ch\_{CLS}+b_c) \\]

### **Expected behavior**

| Model              | Hipotesis                             |
| ------------------ | ------------------------------------- |
| Random guess       | 50%                                   |
| Bidirectional NoPE | 50% pada paired dataset ideal         |
| Sinusoidal         | Dapat mempelajari urutan              |
| Learned PE         | Dapat mempelajari posisi yang dilatih |
| RoPE               | Dapat mempelajari hubungan posisi     |
| ALiBi-style        | Perlu diuji secara empiris            |

Khusus NoPE, model encoder dengan CLS dan tanpa mekanisme posisi tidak dapat membedakan dua sequence yang hanya merupakan permutasi satu sama lain. Karena label kedua sequence berlawanan, theoretical accuracy untuk pasangan tersebut adalah 50% dengan prediksi deterministik.

Ini menjadi sanity check yang sangat kuat untuk implementasimu.

### **Dataset generator**

```
import torchdef generate_order_pair(length, generator):    if length < 3:        raise ValueError("Minimum length is 3")    # Random filler tokens: 8–23    x = torch.randint(        8, 24,        (length,),        generator=generator    )    x[0] = 1  # CLS    positions = (        torch.randperm(            length - 1,            generator=generator        )[:2] + 1    )    i, j = sorted(positions.tolist())    positive = x.clone()    negative = x.clone()    positive[i] = 5  # A    positive[j] = 6  # B    negative[i] = 6  # B    negative[j] = 5  # A    return (        (positive, 1),        (negative, 0)    )
```

Setiap pasangan menghasilkan satu sampel positif dan satu sampel negatif.

Dengan cara ini, distribusi kelas selalu seimbang dan model tidak bisa menggunakan jumlah token tertentu sebagai shortcut.

## **14. Task 02 — Relative Neighbor Retrieval**

Prioritas pertama

Tujuan eksperimen ini adalah menguji apakah Transformer dapat menemukan token berdasarkan posisi relatif terhadap marker.

Instruction: Retrieve the token immediately after A.Angka pada kotak merepresentasikan token ID, bukan posisi token.

Aturan:

\\[ y=x\_{pos(A)+1} \\]

Model harus menemukan lokasi marker A, memahami konsep setelah, lalu mengambil konten pada posisi tersebut.

### **Variasi tingkat kesulitan**

| Task | Aturan                                        |
| ---- | --------------------------------------------- |
| T2-A | Ambil satu token setelah A                    |
| T2-B | Ambil satu token sebelum A                    |
| T2-C | Ambil tiga token setelah A                    |
| T2-D | Ambil lima token sebelum A                    |
| T2-E | Jarak retrieval diberikan melalui query token |

Mulai dari T2-A. Jangan langsung membuat seluruh variasi sekaligus.

Untuk 16 kemungkinan payload, baseline random uniform adalah:

\\[ Accuracy\_{random}=\frac{1}{16}=6.25\\% \\]

Namun, model NoPE mungkin lebih baik daripada tebakan acak dengan memanfaatkan frekuensi konten pada sequence. Oleh karena itu, tambahkan baseline bag-of-tokens yang memilih payload paling sering muncul.

## **15. Task 03 — Relative Distance Classification**

Tujuannya menguji kemampuan model memahami jarak antartoken.

**Class: NEAR**

**Class: FAR**

\\[ d(A,B)=|pos(A)-pos(B)| \\]

Contoh classification threshold:

\\[ y= \begin{cases} 0,& d\leq4\\\ 1,& d>4 \end{cases} \\]

Dataset harus dibuat dengan jumlah sampel near dan far seimbang untuk setiap panjang sequence.

Jika tidak, model mungkin hanya menebak FAR untuk sequence panjang karena kelas tersebut lebih sering muncul.

### **Extended task: Exact Distance Regression**

Pada tingkat lanjutan, model dapat memprediksi nilai jarak secara langsung.

\\[ \hat{d}=f\_\theta(X) \\]

Loss function:

\\[ \mathcal{L}\_{MSE} =\frac{1}{N}\sum\_{i=1}^{N}(d_i-\hat{d}\_i)^2 \\]

Metrik evaluasi:

| Metrik                  | Tujuan                                |
| ----------------------- | ------------------------------------- |
| MAE                     | Rata-rata kesalahan jarak             |
| RMSE                    | Penalti kesalahan besar               |
| Exact distance accuracy | Prediksi jarak yang benar             |
| OOD distance error      | Kesalahan pada jarak di luar training |

## **16. Task 04 — Key-Value Retrieval**

Ini menjadi bentuk awal long-context retrieval, yang relevan dengan bagaimana LLM mencari informasi dalam context window.

Input sequence

K1

V7

K2

V4

K3

V9

QUERY K2

V4

Model diberikan pasangan key-value secara berurutan, kemudian harus mengambil value yang berhubungan dengan query.

Ground truth:

\\[ y=v_i\quad\text{where}\quad k_i=q \\]

Variabel yang perlu dimanipulasi:

| Variabel              | Eksperimen             |
| --------------------- | ---------------------- |
| Number of pairs       | 4, 8, 16, 32           |
| Distractor tokens     | 0–128                  |
| Query distance        | Pendek hingga panjang  |
| Relevant key position | Awal, tengah, akhir    |
| Repeated values       | Diizinkan              |
| Repeated keys         | Dilarang pada baseline |

Pada format key-value datar, informasi adjacency antara key dan value juga menguji pemahaman posisi. Gunakan vocabulary khusus key dan value yang terpisah.

## **17. Task 05 — Sequence Reversal**

Tahap ini membutuhkan arsitektur decoder atau encoder-decoder agar model dapat menghasilkan sequence output.

Input

4

8

2

9

6

1

Expected output

1

6

9

2

8

4

\\[ y_t=x\_{L-1-t} \\]

Contoh:

```
Input  : [4, 8, 2, 9, 6, 1]
Target : [1, 6, 9, 2, 8, 4]
```

Untuk decoder-only:

```
[BOS] 4 8 2 9 6 1 [SEP] 1 6 9 2 8 4 [EOS]
```

Training loss hanya diterapkan pada target setelah SEP.

Perlu mencatat bahwa source sequence 64 token menghasilkan total context sekitar 131 token setelah source, target, dan special token digabungkan. Karena itu, definisi panjang pada eksperimen generation harus dibedakan dari panjang pada classification.

## **18. Task 06 — Copy Task**

```
Input  : [7, 3, 9, 1, 2]
Target : [7, 3, 9, 1, 2]
```

Tujuan task ini adalah menguji kemampuan model mempertahankan urutan serta mengakses kembali informasi dari posisi yang relevan.

Lakukan evaluasi dengan dua kondisi:

| Kondisi                 | Deskripsi                                                |
| ----------------------- | -------------------------------------------------------- |
| Teacher forcing         | Model mendapatkan token target sebelumnya yang benar     |
| Free-running generation | Model menghasilkan token berdasarkan prediksinya sendiri |

Free-running generation lebih penting untuk menilai kemampuan model menyelesaikan keseluruhan tugas, karena kesalahan satu token dapat memengaruhi prediksi berikutnya.

## **19. Task 07 — Needle in a Haystack**

Menguji kemampuan mengambil informasi relevan di tengah banyak distraktor.

Posisi needle perlu divariasikan secara sistematis, bukan selalu diletakkan di tengah atau akhir sequence.

Evaluasi berdasarkan panjang sequence dan posisi needle:

| Sequence length | Needle positions        |
| --------------- | ----------------------- |
| 64              | 10%, 25%, 50%, 75%, 90% |
| 128             | 10%, 25%, 50%, 75%, 90% |
| 256             | 10%, 25%, 50%, 75%, 90% |
| 512             | 10%, 25%, 50%, 75%, 90% |

Task ini berguna untuk mengamati fenomena seperti penurunan kualitas retrieval pada posisi tertentu.

## **20. Task research priority**

| Task                    | Kemampuan utama        | Tahap |
| ----------------------- | ---------------------- | ----- |
| Order detection         | Urutan relatif         | P0    |
| Neighbor retrieval      | Posisi lokal           | P0    |
| Distance classification | Relative distance      | P1    |
| Key-value retrieval     | Associative memory     | P1    |
| Needle in haystack      | Long-range retrieval   | P2    |
| Copy task               | Sequence preservation  | P2    |
| Sequence reversal       | Algorithmic generation | P2    |

Fokus awal hanya pada **Order Detection dan Relative Neighbor Retrieval**.

Dua task tersebut sudah memberikan dasar yang cukup untuk meneliti kontribusi posisi secara terkontrol, sebelum menginvestasikan waktu untuk task lainnya.

# **PART IV — DATASET SPLIT & TRAINING PROTOCOL**

## **21. Dataset distribution**

Tujuan utama penelitian ini bukan sekadar menghasilkan accuracy tinggi pada data testing biasa, melainkan menguji generalisasi ke panjang sequence yang belum pernah ditemui model.

### **Sequence length distribution**

| Dataset        | Sequence length | Jumlah sampel awal per task |
| -------------- | --------------- | --------------------------- |
| Training       | 16–64           | Generated on demand         |
| Validation ID  | 16, 32, 48, 64  | 1.024                       |
| Validation OOD | 80, 96          | 512                         |
| Testing ID     | 16, 32, 48, 64  | 2.048                       |
| Testing OOD    | 128, 256, 512   | 1.536                       |

Jumlah tersebut merupakan rancangan awal, bukan ukuran minimum yang menjamin statistical power.

### **21.1. Length generalization ratio**

\\[ r=\frac{L\_{test}}{L\_{train,max}} \\]

| Testing length | Generalization ratio      |
| -------------- | ------------------------- |
| 16             | 0.25×                     |
| 32             | 0.5×                      |
| 64             | 1×                        |
| 96             | 1.5×                      |
| 128            | 2×                        |
| 256            | 4×                        |
| 512            | 8×                        |
| 1024           | 16×, optional stress test |

Model yang memiliki accuracy tinggi pada panjang 64 belum tentu mampu mempertahankannya pada panjang 512.

### **21.2. Data leakage prevention**

Gunakan random generator terpisah:

```
dataset:
  train_seed: 1001
  validation_id_seed: 2001
  validation_ood_seed: 2002
  test_id_seed: 3001
  test_ood_seed: 3002
```

Untuk setiap generated sequence, buat hash agar duplikasi antarsplit dapat diperiksa.

Pada Order Detection, pasangan positif-negatif harus tetap berada pada split yang sama.

Test dataset harus dikunci sejak sebelum eksperimen utama. Jangan menggunakan hasil test untuk memilih hyperparameter terbaik, kemudian mengklaim hasil tersebut sebagai generalisasi yang belum pernah diuji.

## **22. Training configuration**

```
experiment:
  name: x90-positional-research
  device: cpu
  precision: float32

model:
  architecture: encoder
  vocab_size: 32
  d_model: 64
  num_heads: 4
  num_layers: 2
  d_ff: 128
  dropout: 0.1

position:
  method: sinusoidal
  base: 10000
  max_train_length: 64
  max_eval_length: 512

training:
  batch_size: 16
  max_steps: 1500
  learning_rate: 0.001
  optimizer: adamw
  weight_decay: 0.01
  gradient_clip: 1.0
  warmup_steps: 100
  scheduler: cosine
  eval_interval: 100
  checkpoint_interval: 250

evaluation:
  lengths: [16, 32, 48, 64, 128, 256, 512]
  batch_size: 4
  seeds: [42, 123, 456]
```

Learning rate `0.001` dan 1.500 training steps adalah konfigurasi pilot. Keduanya perlu divalidasi sebelum dikunci untuk eksperimen utama.

### **22.1. Training pipeline dan gradient flow**

Forward pass menghasilkan logits. Cross-entropy loss mengukur perbedaan prediksi dengan target.

\\[ \mathcal{L}=-\frac{1}{N} \sum\_{i=1}^{N}\log P\_\theta(y_i|x_i) \\]

Backpropagation menghitung gradient:

\\[ g=\nabla\_\theta\mathcal{L} \\]

Optimizer AdamW kemudian menggunakan gradient tersebut untuk memperbarui parameter.

Pada sinusoidal encoding:

\\[ P\_{sinusoidal}=\text{constant} \\]

Matriks positional encoding tidak diperbarui melalui optimizer. Tetapi gradient tetap mengalir melalui operasi penambahan embedding dan memengaruhi parameter model lainnya.

Pada learned positional embedding:

\\[ P^{(t+1)}= \operatorname{AdamWUpdate} (P^{(t)},\nabla_P\mathcal{L}) \\]

Representasi posisi ikut dipelajari.

# **PART V — MATHEMATICAL EXPERIMENTS**

## **23. Experiment E00 — Positional geometry without training**

Ini adalah eksperimen pertama yang paling saya rekomendasikan.

Belum diperlukan Transformer, optimizer, dataset bahasa, GPU, ataupun proses backpropagation.

Kita hanya membutuhkan PyTorch untuk menganalisis karakteristik positional vector.

### **Research question**

Bagaimana model dimension dan frequency base memengaruhi kemampuan membedakan posisi token?

### **Experimental configuration**

| Variabel        | Nilai                                             |
| --------------- | ------------------------------------------------- |
| Dimension       | 8, 16, 32, 64, 128, 256, 512                      |
| Frequency base  | 100, 1K, 10K, 100K, 1M                            |
| Sequence length | 64, 128, 256, 512, 1024, 4096                     |
| Precision       | Float64 untuk referensi, Float32 untuk pembanding |
| Training        | Tidak diperlukan                                  |

Total kombinasi:

\\[ 7\times5\times6=210 \\]

Eksperimen ini relatif murah. Tetapi jalankan kombinasi secara serial dan jangan menyimpan semua pairwise similarity matrix sekaligus.

### **23.1. Frequency distribution analysis**

\\[ \omega_i=b^{-2i/D} \\]

Untuk \\(D=64\\), terdapat 32 pasangan sinus dan cosinus.

### **Interactive frequency spectrum laboratory**

Frequency base

1001K10K100K1M

Model dimension

83264128

Training sequence length

3264128

Threshold satu putaran penuh dalam training span

Minimum frequency

## **1.334e-4**

Maximum wavelength

## **47,117**

Full-cycle frequency pairs

## **9/32**

Less than one full cycle

## **23/32**

Perhatikan hubungan antara basis dan jumlah frequency pairs yang mengalami satu siklus penuh sepanjang training.

Hipotesis yang dapat diuji: ketika terlalu banyak frekuensi berubah sangat lambat, model kecil mungkin tidak memperoleh cukup variasi positional signal pada context training yang pendek.

Namun, frekuensi yang belum menyelesaikan satu siklus penuh bukan berarti tidak berguna. Frekuensi tersebut tetap bisa memberikan sinyal posisi yang berubah secara halus.

### **23.2. Positional similarity matrix**

Bentuk positional encoding matrix:

\\[ P\in\mathbb{R}^{L\times D} \\]

Lakukan normalisasi:

\\[ \tilde{P}\_i=\frac{P_i}{\\|P_i\\|\_2} \\]

Kemudian hitung:

\\[ S=\tilde{P}\tilde{P}^{\top} \\]

Output:

\\[ S\in\mathbb{R}^{L\times L} \\]

Setiap elemen \\(S\_{ij}\\) menunjukkan cosine similarity antara posisi i dan j.

### **Positional similarity matrix**

Frequency base

10010K1M

Model dimension

83264128

Terang: similarity lebih rendahHijau: similarity lebih tinggi

Similarity offset 1

# **0.9571**

Similarity offset 31

# **0.5640**

Heatmap ini dihitung dari rumus positional encoding, bukan hasil training model.

Karena sinusoidal positional similarity hanya bergantung pada selisih posisi, matriks tersebut memiliki struktur Toeplitz: nilai pada setiap diagonal sejajar adalah sama.

### **23.3. Near-collision analysis**

Dua positional vector berbeda mungkin sangat mirip secara numerik.

Definisikan near-collision pada threshold tertentu:

\\[ C\_\tau= \\{(i,j):i\neq j,\ S\_{ij}>\tau\\} \\]

Threshold yang akan diuji:

| Threshold | Interpretasi operasional      |
| --------- | ----------------------------- |
| 0.90      | High similarity               |
| 0.95      | Very high similarity          |
| 0.99      | Near-identical representation |
| 0.999     | Extreme similarity            |

Untuk menghindari kesimpulan yang menyesatkan, pisahkan near-collision lokal dan nonlokal.

\\[ |i-j|\geq k\_{min} \\]

Contoh gunakan \\(k\_{min}=8,16,32\\).

Posisi bertetangga yang memiliki similarity tinggi belum tentu merupakan masalah. Yang lebih menarik adalah ketika posisi berjauhan sulit dibedakan.

### **23.4. Effective rank**

Positional encoding matrix mungkin memiliki 64 kolom, tetapi tidak semua dimensi memberikan variasi independen yang kuat pada sequence pendek.

Lakukan Singular Value Decomposition:

\\[ P=U\Sigma V^\top \\]

Normalisasi singular value:

\\[ p_i=\frac{\sigma_i}{\sum_j\sigma_j} \\]

Entropy spectrum:

\\[ H=-\sum_ip_i\log p_i \\]

Effective rank:

\\[ r\_{eff}(P)=e^H \\]

Hitung pada matrix asli dan matrix yang telah dikurangi mean setiap kolom.

Centering penting karena beberapa komponen cosinus berfrekuensi rendah mungkin hampir konstan sepanjang sequence training.

### **23.5. Implementasi E00**

Kode berikut dapat menjadi script penelitian pertamamu.

```
import torchdef sinusoidal_pe(    length,    d_model,    base=10000,    dtype=torch.float64):    assert d_model % 2 == 0    positions = torch.arange(        length,        dtype=dtype    ).unsqueeze(1)    indices = torch.arange(        0,        d_model,        2,        dtype=dtype    )    frequencies = base ** (-indices / d_model)    angles = positions * frequencies    pe = torch.zeros(        length,        d_model,        dtype=dtype    )    pe[:, 0::2] = torch.sin(angles)    pe[:, 1::2] = torch.cos(angles)
```

Script tersebut merupakan implementasi awal yang diberikan untuk dijalankan sendiri; saya belum mengeksekusinya pada laptopmu.

### **Deliverables E00**

Hasil akhir eksperimen ini berupa frequency spectrum, positional heatmap, pairwise similarity heatmap, singular value distribution, effective-rank comparison, near-collision rate, dan hasil konfigurasi dalam CSV.

Untuk sequence panjang, kamu juga dapat memanfaatkan rumus similarity berdasarkan offset:

\\[ S(\Delta)=\frac{2}{D} \sum_i\cos(\Delta\omega_i) \\]

Dengan demikian, untuk sinusoidal standar kamu tidak selalu perlu menyimpan matriks similarity berukuran \\(L\times L\\).

## **24. Experiment E01 — Frequency Base Sensitivity**

Tujuan eksperimen ini adalah mengukur apakah perubahan frequency base menghasilkan perubahan performa pada task yang membutuhkan informasi posisi.

| Experiment | Base      | Model dimension | Layers |
| ---------- | --------- | --------------- | ------ |
| E01-A      | 100       | 64              | 2      |
| E01-B      | 1.000     | 64              | 2      |
| E01-C      | 10.000    | 64              | 2      |
| E01-D      | 100.000   | 64              | 2      |
| E01-E      | 1.000.000 | 64              | 2      |

Mulai dari A, C, dan E. Jika ada perbedaan yang menarik, baru tambahkan B dan D.

### **Pertanyaan penelitian**

Apakah base 10.000 yang digunakan Transformer asli merupakan pilihan yang tepat untuk model kecil dengan training context 64?

Belum tentu. Model kecil memiliki lebih sedikit frequency pairs dibandingkan model besar.

Eksperimen ini memungkinkanmu melihat apakah konfigurasi yang dirancang untuk arsitektur besar tetap memberikan inductive bias yang sesuai pada arsitektur kecil.

## **25. Experiment E02 — Hidden Dimension Sensitivity**

| Experiment | d_model | Attention heads | d_head |
| ---------- | ------- | --------------- | ------ |
| E02-A      | 32      | 4               | 8      |
| E02-B      | 64      | 4               | 16     |
| E02-C      | 128     | 4               | 32     |

Terdapat dua fenomena yang perlu dibedakan.

Pertama, meningkatkan hidden dimension menambah jumlah pasangan frekuensi pada sinusoidal encoding.

Kedua, meningkatkan hidden dimension juga meningkatkan kapasitas neural network. Dengan demikian, peningkatan accuracy tidak otomatis disebabkan oleh positional representation yang lebih baik.

### **Controlled follow-up**

Pertahankan:

\\[ D\_{model}=64 \\]

Tetapi gunakan jumlah frequency pairs aktif:

\\[ F\in\\{4,8,16,32\\} \\]

Frequency pairs yang tidak aktif diisi nol atau ditangani dengan skema kontrol yang konsisten. Norm positional encoding perlu disetarakan agar hasil tidak hanya disebabkan perbedaan magnitude.

Eksperimen ini lebih tepat untuk mengisolasi pengaruh jumlah frekuensi dari kapasitas model.

## **26. Experiment E03 — Positional Amplitude**

Token embedding dan positional encoding dijumlahkan dalam ruang vektor yang sama.

\\[ X=E+\alpha P \\]

Pertanyaannya: apakah kekuatan positional signal memengaruhi kemampuan memahami posisi?

### **Positional signal strength**

Ilustrasi menggunakan satu token embedding berdimensi 8 dan positional vector pada posisi 4.

Positional amplitude α

## **1.00**