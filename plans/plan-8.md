# **X90 Research Labs — XN-Tokenizer Research Blueprint**

## **Multilingual, Domain-Aware & Compute-Efficient Tokenization for Language Models**

Riset ini sebaiknya tidak berhenti pada keberhasilan mengimplementasikan Byte Pair Encoding dari scratch. Implementasi BPE hanyalah fondasi untuk memahami algoritma yang sudah ada.

Target penelitian yang lebih mendalam adalah memahami **bagaimana keputusan algoritma tokenisasi memengaruhi representasi bahasa, efisiensi komputasi, distribusi vocabulary, kemampuan multilingual, dan kualitas pembelajaran sebuah language model.**

Berdasarkan bagian research planning dalam materi yang kamu lampirkan, terdapat empat arah penelitian awal:

- **XN-Balanced BPE:** pemerataan representasi antarbahasa.
- **XN-Math BPE:** tokenisasi yang mempertimbangkan struktur matematika.
- **XN-Code BPE:** tokenisasi yang mempertimbangkan struktur source code.
- **XN-Hybrid Tokenizer:** integrasi beberapa strategi tokenisasi.

Keempatnya merupakan hipotesis penelitian, bukan metode yang telah terbukti lebih unggul.&#x20;

Pasted text(20261204-101000).txt



Saya akan mengembangkan arah tersebut menjadi program penelitian yang terstruktur, dengan prioritas pada eksperimen yang dapat dilakukan menggunakan CPU laptop dan tanpa kewajiban membeli layanan GPU.

# **PART I — RESEARCH FOUNDATION**

## **1. Identitas penelitian**

| Komponen              | Deskripsi                                                   |
| --------------------- | ----------------------------------------------------------- |
| Research organization | X90 Research Labs                                           |
| Research program      | XN-Tokenizer                                                |
| Research field        | Natural Language Processing                                 |
| Subfield              | Tokenization, Language Modeling, Information Theory         |
| Research type         | Algorithmic and empirical research                          |
| Main architecture     | Byte-level BPE                                              |
| Implementation        | Python, PyTorch, Rust opsional                              |
| Target language       | Indonesia, Inggris, bahasa daerah, multilingual             |
| Target domain         | Natural language, mathematics, programming, scientific text |
| Downstream model      | XN-Model                                                    |
| Research philosophy   | From scratch, open-source, reproducible                     |
| Compute strategy      | CPU-first, GPU opsional                                     |
| Research budget       | Target Rp0 untuk pengeluaran tambahan                       |

### **Judul penelitian utama yang diusulkan**

**XN-Tokenizer: Investigating Language-Balanced and Domain-Aware Tokenization Under Constrained Vocabulary and Computational Budgets**

Alternatif judul paper pertama yang lebih fokus:

**Evaluating Language-Balanced Byte-Pair Encoding for Indonesian-Centric Language Models Under Limited Vocabulary Budgets**

Judul kedua lebih realistis sebagai penelitian pertama karena tidak mencoba menyelesaikan seluruh masalah tokenisasi dalam satu paper.

## **2. Grand research vision**

XN-Tokenizer nantinya bukan sekadar preprocessing library, melainkan lapisan representasi informasi yang menjadi fondasi XN-Model.

Pertanyaan fundamental yang ingin dijawab adalah:

> Apakah cara kita merepresentasikan informasi sebelum memasukkannya ke neural network dapat meningkatkan kemampuan belajar model tanpa harus selalu memperbesar jumlah parameter dan komputasi?

Ini menghubungkan penelitian tokenizer dengan information theory, neural representation, computational efficiency, dan language model architecture.

# **PART II — LITERATURE REVIEW & STATE OF THE ART**

## **3. Penelitian yang sudah dilakukan sebelumnya**

Sebelum mengklaim novelty, kita harus memahami perkembangan penelitian tokenisasi. Ini penting karena beberapa gagasan dalam blueprint awal ternyata sudah menjadi bidang penelitian aktif, bahkan telah menghasilkan paper baru pada 2026.

| Tahun     | Penelitian                        | Fokus                                                 |
| --------- | --------------------------------- | ----------------------------------------------------- |
| 1994      | Philip Gage — BPE                 | Kompresi data                                         |
| 2016      | Sennrich et al.                   | Subword tokenization untuk neural machine translation |
| 2018      | SentencePiece                     | Language-independent subword tokenization             |
| 2019      | GPT-2                             | Byte-level BPE untuk language modeling                |
| 2023      | Zouhar et al.                     | Formulasi matematis dan optimasi BPE                  |
| 2023      | Petrov et al.                     | Ketimpangan tokenisasi antarbahasa                    |
| 2023      | Ahia et al.                       | Ketimpangan biaya penggunaan model bahasa             |
| 2024      | Tokenizer Choice for LLM Training | Pengaruh tokenizer terhadap kualitas LLM              |
| 2025      | Beyond Text Compression           | Evaluasi tokenizer menggunakan model beragam skala    |
| 2025–2026 | Parity-Aware BPE                  | Optimasi pemerataan tokenisasi multilingual           |
| 2026      | Equity with Efficiency            | Trade-off compression dan multilingual equity         |
| 2026      | Modular Tokenizers                | Vocabulary modular untuk subset bahasa                |

## **3.1 Mathematical foundation of BPE**

**A Formal Perspective on Byte-Pair Encoding — Zouhar et al., 2023**

Penelitian ini membahas BPE sebagai sebuah permasalahan optimasi kombinatorial, bukan hanya penggabungan pasangan simbol berdasarkan frekuensi.

Penelitian tersebut juga memberikan analisis teoretis terhadap greedy BPE serta pendekatan implementasi yang lebih efisien.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



Implikasi untuk XN-Tokenizer:

Kita dapat meneliti fungsi objektif BPE, kualitas keputusan merge, keterbatasan greedy search, serta hubungan antara compression utility dan kualitas downstream model.

[Paper ACL 2023](https://aclanthology.org/2023.findings-acl.38/?utm_source=chatgpt.com)

## **3.2 Tokenization unfairness**

**Language Model Tokenizers Introduce Unfairness Between Languages — Petrov et al., NeurIPS 2023**

Penelitian ini menemukan bahwa teks dengan isi semantik yang setara, ketika diterjemahkan ke bahasa berbeda, dapat membutuhkan jumlah token yang sangat berbeda. Pada beberapa kasus yang mereka teliti, perbedaannya mencapai 15 kali.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

NeurIPS Papers



Artinya, ketimpangan representasi sudah dapat terjadi bahkan sebelum teks masuk ke Transformer.

Implikasinya mencakup kapasitas context window, latency, komputasi, dan biaya layanan berbasis token.

[Paper NeurIPS 2023](https://arxiv.org/abs/2305.15425?utm_source=chatgpt.com)

## **3.3 Tokenizer influence on downstream performance**

**Tokenizer Choice For LLM Training: Negligible or Crucial? — 2024**

Penelitian ini membandingkan 24 language model berskala 2,6 miliar parameter dengan variasi tokenizer.

Salah satu temuan pentingnya adalah bahwa fertility dan parity tidak selalu dapat memprediksi kualitas downstream model. Dalam konfigurasi penelitian mereka, penggunaan tokenizer English-centric untuk multilingual model juga dapat menambah biaya training hingga 68%.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



Artinya, kita tidak boleh hanya menghasilkan tokenizer dengan compression ratio tinggi, kemudian langsung mengklaim model menjadi lebih cerdas.

[Paper NAACL 2024](https://aclanthology.org/2024.findings-naacl.247/?utm_source=chatgpt.com)

## **3.4 Parity-Aware BPE**

**Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization — ACL 2026**

Ini merupakan penelitian yang sangat relevan dengan gagasan XN-Balanced BPE.

Metode tersebut menggunakan aturan fair-max untuk memprioritaskan peningkatan kompresi bahasa yang saat itu memiliki kompresi terburuk.

Dalam eksperimen penulisnya, ketimpangan tokenisasi yang diukur menggunakan Gini coefficient berhasil dikurangi hingga 89% dibandingkan classical BPE.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



[Paper ACL 2026](https://aclanthology.org/2026.acl-long.342/?utm_source=chatgpt.com)

**Konsekuensi penting:** gagasan membuat BPE yang lebih adil terhadap bahasa minoritas bukan lagi novelty yang cukup dengan sendirinya.

XN-Balanced BPE harus dibandingkan secara langsung dengan Parity-Aware BPE.

## **3.5 Equity with Efficiency**

**Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual Large Language Models — EMNLP 2026**

Penelitian ini melakukan evaluasi tokenizer dan downstream language model berskala 1,5 miliar parameter secara terkontrol.

Hasilnya menunjukkan Parity-Aware BPE berada pada Pareto frontier antara efisiensi kompresi dan pemerataan representasi dalam eksperimen tersebut.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



[Paper EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1783/?utm_source=chatgpt.com)

Hal ini membuat arah penelitian kita semakin jelas: **bukan sekadar meningkatkan fairness, tetapi mencari titik keseimbangan antara fairness, compression, computational budget, dan model quality.**

## **3.6 Small models sebagai research proxy**

**Beyond Text Compression: Evaluating Tokenizers Across Scales — ACL 2025**

Penelitian Lotz et al. menunjukkan bahwa model berukuran lebih kecil dapat digunakan untuk mempelajari sebagian perbedaan pengaruh tokenizer terhadap model yang lebih besar, dengan biaya komputasi yang lebih rendah.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



[Paper ACL 2025](https://aclanthology.org/2025.acl-long.1546/?utm_source=chatgpt.com)

Ini mendukung strategi penelitian menggunakan XN-Model Tiny. Namun, tidak berarti bahwa hasil eksperimen pada model 1 juta parameter pasti berlaku untuk model 7 miliar parameter.

## **3.7 Tokenisasi bahasa Asia Tenggara**

Paper *Equity with Efficiency* yang diterbitkan pada Oktober 2026 ternyata juga sudah menggunakan benchmark yang mencakup 11 bahasa Asia Tenggara.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



Dengan demikian, memilih Indonesia atau Asia Tenggara sebagai objek penelitian saja belum cukup untuk menghasilkan kontribusi algoritmik baru.

Arah yang lebih spesifik adalah meneliti keterbatasan vocabulary yang sangat kecil, bahasa daerah Indonesia, ketahanan terhadap perubahan distribusi corpus, serta kondisi komputasi terbatas.

## **3.8 Kesimpulan literature review**

| Research direction                  | Sudah diteliti?        | Peluang XN-Tokenizer                      |
| ----------------------------------- | ---------------------- | ----------------------------------------- |
| BPE dari scratch                    | Ya                     | Reproducible implementation               |
| BPE compression optimization        | Ya                     | Efisiensi CPU dan memory                  |
| Multilingual fairness               | Ya                     | Fairness dalam vocabulary sangat kecil    |
| Language-balanced BPE               | Ya, pendekatan terkait | Robustness terhadap corpus imbalance      |
| Domain-aware tokenization           | Ya                     | Pengujian lintas domain secara terkontrol |
| Math tokenization                   | Ya                     | Generalisasi angka pada tiny model        |
| Code tokenization                   | Ya                     | Struktur sintaks dan robustness           |
| Low-resource Indonesian languages   | Ya                     | Evaluasi khusus bahasa daerah             |
| Joint fairness, efficiency, quality | Ya                     | Eksplorasi kondisi resource-constrained   |

Tidak semua peluang pada kolom terakhir merupakan research gap yang sudah terkonfirmasi. Kita masih perlu melakukan systematic literature review terhadap metode yang paling dekat sebelum mengklaim novelty.

# **PART III — RESEARCH PROBLEM FORMULATION**

## **4. Fundamental problem**

Standard BPE memilih pasangan simbol yang paling sering muncul:

\\[ p_t^\*=\arg\max_p F_t(p) \\]

Masalahnya adalah frekuensi dalam corpus dipengaruhi oleh distribusi dataset.

Misalkan training corpus memiliki komposisi berikut.

#### **Contoh distribusi corpus yang tidak seimbang**

Bahasa Inggris

**70%**

Bahasa Indonesia

**20%**

Bahasa Jawa

**7%**

Bahasa Sunda

**3%**

Distribusi hipotetis untuk menjelaskan masalah, bukan statistik dataset aktual.

Corpus berbahasa Inggris memiliki kemungkinan lebih besar mendominasi pair frequency karena porsinya lebih besar.

Ketika vocabulary terbatas, setiap merge menjadi keputusan alokasi sumber daya.

Jika kita mempunyai vocabulary 4.096 token, 256 byte dasar, dan 8 special tokens:

\\[ M=4096-256-8 \\]

\\[ M=3832 \\]

Artinya, hanya terdapat anggaran 3.832 merge untuk mempelajari pola dari berbagai bahasa.

Pertanyaannya kemudian bukan hanya:

> Pasangan simbol manakah yang paling sering muncul?

Melainkan:

> Pasangan simbol manakah yang memberikan manfaat terbaik bagi keseluruhan sistem ketika vocabulary, memory, dan komputasi terbatas?

## **5. Research problem hierarchy**

| ID | Permasalahan                 | Dampak yang akan diteliti                  |
| -- | ---------------------------- | ------------------------------------------ |
| P1 | Corpus imbalance             | Dominasi bahasa mayoritas                  |
| P2 | Limited vocabulary           | Kompetisi kapasitas antardomain            |
| P3 | Frequency-driven merging     | Struktur linguistik tidak selalu terjaga   |
| P4 | Numerical fragmentation      | Kesulitan representasi angka               |
| P5 | Code fragmentation           | Ketidakselarasan dengan sintaks            |
| P6 | Static vocabulary            | Sulit beradaptasi terhadap distribusi baru |
| P7 | Compression-quality mismatch | Kompresi baik belum tentu model baik       |
| P8 | Computational limitations    | Eksperimen mahal dan sulit direplikasi     |

## **6. Research questions**

| ID  | Research question                                                                                             |
| --- | ------------------------------------------------------------------------------------------------------------- |
| RQ1 | Bagaimana distribusi corpus memengaruhi alokasi vocabulary dan tokenization cost antarbahasa?                 |
| RQ2 | Bagaimana vocabulary size memengaruhi trade-off kompresi, fairness, dan ukuran neural network?                |
| RQ3 | Apakah normalized pair frequency dapat meningkatkan efisiensi bahasa daerah Indonesia?                        |
| RQ4 | Apakah adaptive weighting lebih efektif daripada static balancing?                                            |
| RQ5 | Apakah tokenizer tetap efektif ketika distribusi evaluation corpus berbeda dari training corpus?              |
| RQ6 | Apakah peningkatan intrinsic tokenizer metrics menghasilkan penurunan bits per byte pada tiny language model? |
| RQ7 | Apakah domain-aware tokenization meningkatkan generalisasi matematika dan source code?                        |
| RQ8 | Apakah seluruh keuntungan tersebut dapat dicapai tanpa overhead komputasi yang tidak proporsional?            |

RQ1–RQ6 menjadi fokus penelitian pertama. RQ7 dan RQ8 dapat berkembang menjadi penelitian lanjutan.

## **7. Research hypotheses**

| Hipotesis | Pernyataan yang akan diuji                                                                                                 |
| --------- | -------------------------------------------------------------------------------------------------------------------------- |
| H1        | Normalized BPE mengurangi ketimpangan tokenisasi pada corpus yang tidak seimbang.                                          |
| H2        | Pengaruh balancing lebih terlihat ketika vocabulary kecil.                                                                 |
| H3        | Adaptive weighting memberikan trade-off fairness dan compression yang lebih baik daripada static weighting.                |
| H4        | Objective yang mempertimbangkan global compression dapat mengurangi risiko over-allocation vocabulary ke bahasa minoritas. |
| H5        | Tokenization fairness tidak selalu menghasilkan peningkatan downstream model quality.                                      |
| H6        | Metode yang robust terhadap distribution shift memberikan performa lebih stabil pada corpus baru.                          |
| H7        | Domain-aware numerical segmentation meningkatkan generalisasi arithmetic pada angka yang tidak ditemukan saat training.    |

Seluruh hipotesis tersebut dapat gagal. Hasil negatif tetap dapat menjadi kontribusi penelitian jika metodologinya kuat.

# **PART IV — XN-TOKENIZER ALGORITHMIC RESEARCH**

# **8. XN-BPE v0: classical BPE baseline**

Sebelum mengembangkan algoritma baru, bangun baseline yang dapat dipercaya.

Definisikan corpus multilingual:

\\[ \mathcal{D}= \\{\mathcal{D}\_1,\mathcal{D}\_2,\ldots,\mathcal{D}\_L\\} \\]

Untuk masing-masing bahasa:

\\[ F\_{\ell,t}(a,b) \\]

merupakan frekuensi pasangan \\((a,b)\\) dalam bahasa \\(\ell\\) pada iterasi \\(t\\).

Standard BPE:

\\[ F_t(a,b)= \sum\_{\ell=1}^{L}F\_{\ell,t}(a,b) \\]

Kemudian:

\\[ p_t^\*= \arg\max_p \sum\_{\ell=1}^{L}F\_{\ell,t}(p) \\]

Ini merupakan baseline wajib untuk seluruh eksperimen.

## **8.1 Research instrumentation**

Jangan hanya menyimpan vocabulary akhir. Setiap proses merge perlu menghasilkan research log.

```
{
  "iteration": 1,
  "token_id": 264,
  "pair": [97, 110],
  "merged_bytes_hex": "616e",
  "global_frequency": 4200,
  "language_frequency": {
    "en": 2800,
    "id": 1000,
    "jv": 300,
    "su": 100
  },
  "selection_score": 4200,
  "runtime_ms": 18.4
}
```

Data di atas adalah contoh format log, bukan hasil pengukuran aktual.

Dengan menyimpan log setiap merge, kamu dapat mempelajari:

- Bagaimana vocabulary berkembang dari iterasi pertama hingga terakhir.
- Bahasa mana yang mendapatkan manfaat dari suatu merge.
- Apakah bahasa tertentu mengalami dominasi pada tahap awal training.
- Kapan peningkatan compression mulai mengalami diminishing returns.
- Bagaimana keputusan merge berbeda antara standard BPE dan algoritma usulan.

# **9. XN-BPE v1: Language-Normalized BPE**

## **9.1 Permasalahan raw frequency**

Misalkan terdapat tiga kandidat merge:

| Pair    | Inggris | Indonesia | Jawa  | Total |
| ------- | ------- | --------- | ----- | ----- |
| `t + h` | 7.000   | 100       | 50    | 7.150 |
| `a + n` | 3.000   | 4.000     | 400   | 7.400 |
| `n + g` | 1.000   | 2.000     | 2.000 | 5.000 |

Jumlah posisi pasangan:

| Bahasa    | Total pair positions |
| --------- | -------------------- |
| Inggris   | 1.000.000            |
| Indonesia | 200.000              |
| Jawa      | 50.000               |

Standard BPE akan memilih:

\\[ a+n\rightarrow an \\]

Karena memiliki global frequency tertinggi, yaitu 7.400.

Namun, kontribusi setiap bahasa belum diperhitungkan relatif terhadap ukuran corpus-nya.

## **9.2 Normalized frequency**

Untuk setiap bahasa:

\\[ R\_\ell(p)= \frac{F\_\ell(p)}{N\_\ell} \\]

Untuk pasangan `n + g`:

\\[ R\_{\text{en}}(ng) = \frac{1000}{1000000} =0.001 \\]

\\[ R\_{\text{id}}(ng) = \frac{2000}{200000} =0.01 \\]

\\[ R\_{\text{jv}}(ng) = \frac{2000}{50000} =0.04 \\]

Jika ketiga bahasa diberi bobot sama:

\\[ S\_{\text{balanced}}(p) = \frac{1}{3}\sum\_{\ell=1}^{3}R\_\ell(p) \\]

Maka:

\\[ S\_{\text{balanced}}(ng) = \frac{0.001+0.01+0.04}{3} \\]

\\[ =0.017 \\]

Hasil perbandingan:

| Pair | Standard frequency | Normalized score |
| ---- | ------------------ | ---------------- |
| `th` | 7.150              | 0,002833         |
| `an` | 7.400              | 0,010333         |
| `ng` | 5.000              | 0,017000         |

#### **Perubahan keputusan merge**

Standard BPE — raw pair frequency

**th**

7.150

**an**

7.400

**ng**

5.000

XN-BPE v1 — normalized pair frequency

**th**

0.002833

**an**

0.010333

**ng**

0.017000

Simulasi matematis dengan data sintetis. Bukan bukti keunggulan tokenizer usulan.

Standard BPE memilih `an`, sedangkan normalized BPE memilih `ng`.

## **9.3 Generalized weighting function**

Kita dapat membuat parameter untuk mengendalikan tingkat balancing.

Definisikan:

\\[ q\_\ell=\frac{N\_\ell}{\sum_jN_j} \\]

Kemudian:

\\[ w\_\ell(\alpha) = \frac{q\_\ell^\alpha} {\sum_jq_j^\alpha} \\]

Fungsi objektif:

\\[ S\_\alpha(p) = \sum\_{\ell=1}^{L} w\_\ell(\alpha) \frac{F\_\ell(p)}{N\_\ell} \\]

Dengan asumsi semua \\(N\_\ell>0\\):

| Nilai \\(\alpha\\) | Perilaku                                   |
| ------------------ | ------------------------------------------ |
| 1                  | Ekuivalen dengan ranking global frequency  |
| 0,75               | Mild balancing                             |
| 0,5                | Moderate balancing                         |
| 0,25               | Strong balancing                           |
| 0                  | Equal language weighting                   |
| −0,5               | Memprioritaskan bahasa dengan corpus kecil |

Ini memberikan parameter eksperimen yang dapat diuji secara sistematis.

## **9.4 Interactive experiment: language weighting**

### **XN-BPE weighting laboratory**

Corpus distribution

Imbalanced — 80% / 16% / 4%

Moderate — 60% / 30% / 10%

Near-balanced — 34% / 33% / 33%

Extreme — 94% / 5% / 1%

Inggris 80%

Indonesia 16%

Jawa 4%

Weighting parameter α

## **1.00**

−0,5

0

0,5

1

Effective language weights

Inggris

80.0%

Indonesia

16.0%

Jawa

4.0%

| Pair | Frequency | Weighted score |
| ---- | --------- | -------------- |
| th   | 7.150     | 0.005720       |
| an   | 7.400     | 0.005920       |
| ng   | 5.000     | 0.004000       |

Selected merge

# **a + n → an**

Reset

Eksperimen satu iterasi menggunakan distribusi pair rate sintetis yang tetap.

Perhatikan bahwa perubahan objective function dapat menghasilkan vocabulary yang sepenuhnya berbeda, meskipun corpus dan target vocabulary tetap sama.

## **9.5 Kelemahan metode ini**

Ada persoalan matematis yang perlu diperhatikan.

Jika kita menggunakan denominator dan language weight yang tetap sepanjang training, weighted BPE pada dasarnya dapat ekuivalen dengan BPE pada corpus yang diberikan bobot frekuensi tertentu.

Dengan kata lain, sebagian ide ini dapat didekati menggunakan oversampling atau weighted sampling.

Karena itu, penelitian harus membandingkan:

1. Standard BPE pada corpus asli.
2. Standard BPE pada balanced corpus.
3. Standard BPE dengan temperature-based resampling.
4. XN-BPE dengan static weighting.
5. XN-BPE dengan dynamic weighting.
6. Parity-Aware BPE dari penelitian sebelumnya.

Tanpa pembanding tersebut, kita tidak dapat mengetahui apakah hasil yang diperoleh berasal dari perubahan algoritma atau hanya dari perubahan distribusi data.

# **10. XN-BPE v2: Dynamic Deficit-Aware BPE**

Metode v1 memiliki satu keterbatasan: bahasa yang diberi bobot tinggi akan terus mendapatkan prioritas, meskipun kualitas kompresinya sudah membaik.

Karena itu, kita dapat mengusulkan objective yang adaptif terhadap kondisi vocabulary saat training berlangsung.

## **10.1 Mengukur kondisi tokenisasi**

Untuk setiap bahasa, definisikan:

\\[ T\_\ell^{(t)} = \text{jumlah token pada iterasi }t \\]

\\[ B\_\ell= \text{jumlah UTF-8 byte awal} \\]

Tokenization cost per byte:

\\[ c\_\ell^{(t)} = \frac{T\_\ell^{(t)}}{B\_\ell} \\]

Pada raw byte baseline:

\\[ c\_\ell^{(0)}=1 \\]

Ketika merge berlangsung, nilai tersebut menurun.

Namun, token per byte tidak sepenuhnya merepresentasikan kesetaraan semantik lintas bahasa karena panjang byte dan sistem tulisan berbeda. Karena itu, metric ini digunakan sebagai ukuran internal kompresi, sementara fairness eksternal diukur dengan parallel corpus.

## **10.2 Dynamic deficit**

Tentukan target kompresi untuk masing-masing bahasa:

\\[ \tau\_\ell \\]

Defisit bahasa pada iterasi \\(t\\):

\\[ d\_\ell^{(t)} = \max(0,c\_\ell^{(t)}-\tau\_\ell) \\]

Semakin besar deficit, semakin jauh bahasa tersebut dari target.

Kemudian:

\\[ w\_\ell^{(t)} = \frac{\exp(\beta d\_\ell^{(t)})} {\sum_j\exp(\beta d_j^{(t)})} \\]

Parameter \\(\beta\\) menentukan sensitivitas terhadap deficit.

- \\(\beta=0\\): bobot setara.
- \\(\beta\\) kecil: perubahan bobot gradual.
- \\(\beta\\) besar: fokus lebih kuat terhadap bahasa yang tertinggal.

## **10.3 Menggunakan actual merge gain**

Frekuensi pasangan belum tentu identik dengan jumlah token yang berhasil dihilangkan.

Contoh:

```
a a a a
```

Pasangan `(a,a)` ditemukan tiga kali:

```
Posisi 0–1
Posisi 1–2
Posisi 2–3
```

Namun, merge non-overlapping hanya dapat dilakukan dua kali:

```
aa aa
```

Maka:

\\[ F(a,a)=3 \\]

Tetapi:

\\[ G(a,a)=2 \\]

Dengan:

\\[ G\_{\ell,t}(p)= T\_\ell^{(t)} - T\_\ell^{(t+1,p)} \\]

Ini merupakan jumlah token yang benar-benar berkurang setelah candidate merge \\(p\\).

Objective baru:

\\[ S\_{\text{dynamic}}(p,t) = \sum\_{\ell=1}^{L} w\_\ell^{(t)} \frac{G\_{\ell,t}(p)}{B\_\ell} \\]

Perubahan ini membuat algoritma mempertimbangkan manfaat aktual suatu merge, bukan hanya adjacent pair count.

## **10.4 Dynamic feedback loop**

Perlu digarisbawahi bahwa adaptive fairness memiliki keterkaitan erat dengan Parity-Aware BPE. Perbedaannya yang akan diuji adalah penggunaan soft deficit weighting, target eksplisit, dan actual merge gain, bukan klaim bahwa adaptivitas merupakan konsep baru.

# **11. XN-BPE v3: Multi-Objective Constrained BPE**

Ini merupakan arah riset yang lebih kompleks dan menurut saya layak menjadi kandidat pengembangan setelah baseline v0–v2 selesai.

Tujuan tokenizer tidak hanya satu.

Kita ingin:

- Global compression yang baik.
- Pemerataan tokenization cost.
- Vocabulary yang tidak dipenuhi token berfrekuensi sangat rendah.
- Efisiensi komputasi.
- Downstream learning quality yang tetap baik.

## **11.1 Global compression objective**

\\[ C_t(p)= \frac{\sum\_\ell G\_{\ell,t}(p)} {\sum\_\ell B\_\ell} \\]

Semakin besar nilai ini, semakin besar manfaat kompresi terhadap keseluruhan corpus.

## **11.2 Fairness improvement objective**

Misalkan tokenization cost setiap bahasa direpresentasikan dalam vector:

\\[ \mathbf{c}\_t= [c\_{1,t},c\_{2,t},\ldots,c\_{L,t}] \\]

Gini coefficient:

\\[ \mathcal{G}(\mathbf{c}) = \frac{ \sum\_{i=1}^{L}\sum\_{j=1}^{L}|c_i-c_j| }{ 2L\sum\_{i=1}^{L}c_i } \\]

Perbaikan fairness setelah candidate merge:

\\[ J_t(p) = \mathcal{G}(\mathbf{c}\_t) - \mathcal{G}(\mathbf{c}\_{t+1,p}) \\]

Jika:

\\[ J_t(p)>0 \\]

maka ketimpangan berdasarkan metric tersebut berkurang.

Jika:

\\[ J_t(p)<0 \\]

maka ketimpangan meningkat.

## **11.3 Composite objective**

\\[ S_t(p)= (1-\lambda)\widehat C_t(p) +\lambda\widehat J_t(p) \\]

Dengan:

\\[ 0\leq\lambda\leq1 \\]

Tanda topi menunjukkan bahwa objective telah dibuat sebanding skalanya. Salah satu pendekatan adalah membagi masing-masing objective dengan maximum absolute value dalam candidate set pada iterasi tersebut, menggunakan epsilon untuk menghindari pembagian nol.

| Parameter | Orientasi            |
| --------- | -------------------- |
| 0         | Compression only     |
| 0,25      | Compression-oriented |
| 0,5       | Balanced objective   |
| 0,75      | Fairness-oriented    |
| 1         | Fairness only        |

Pendekatan ini perlu dibandingkan dengan v2 dan Parity-Aware BPE, karena fairness metric yang lebih kompleks belum tentu menghasilkan manfaat praktis.

## **11.4 Constrained optimization**

Daripada selalu menggabungkan semua objective ke dalam satu angka, kita juga bisa membatasi kerugian kompresi di setiap iterasi.

\\[ p_t^\*= \arg\max_p J_t(p) \\]

Subject to:

\\[ C_t(p)\geq (1-\epsilon) \max_q C_t(q) \\]

Dengan demikian, kandidat merge yang dipilih harus memiliki compression gain minimum relatif terhadap kandidat terbaik.

Jika:

\\[ \epsilon=0.1 \\]

maka candidate merge harus mempertahankan minimal 90% manfaat kompresi terbaik pada iterasi tersebut.

Batas tersebut bersifat lokal pada setiap iterasi, bukan jaminan bahwa final corpus compression loss juga maksimal 10%.

## **11.5 Pareto frontier**

Tujuan penelitian bukan menemukan satu tokenizer yang otomatis terbaik untuk semua kondisi, melainkan menemukan konfigurasi yang tidak didominasi oleh konfigurasi lain.

#### **Ilustrasi efficiency–fairness trade-off**

Pareto optimal

Dominated configuration

Seluruh titik merupakan data ilustratif. Grafik ini adalah target bentuk analisis penelitian, bukan hasil benchmark.

Suatu tokenizer dianggap mendominasi tokenizer lain jika kompresinya lebih baik atau setara dan ketimpangannya lebih rendah atau setara, dengan setidaknya satu metric lebih baik.

Penelitian juga dapat memperluas analisis Pareto ke throughput, memory consumption, dan downstream BPB.

# **PART V — DOMAIN-AWARE TOKENIZATION RESEARCH**

Setelah riset multilingual selesai, XN-Tokenizer dapat dikembangkan ke representasi informasi yang lebih struktural. Di sini kita mulai meneliti apakah tokenizer seharusnya memperlakukan natural language, angka, source code, dan formula matematika dengan cara yang sama.

# **12. XN-Math BPE: Numerical representation research**

## **12.1 Research background**

Standard BPE dapat menghasilkan segmentasi angka seperti berikut:

```
123456789

Tokenizer A:
[123] [456] [789]

Tokenizer B:
[12] [3456] [78] [9]

Tokenizer C:
[1] [2] [3] [4] [5] [6] [7] [8] [9]
```

Meskipun ketiga representasi dapat dikembalikan menjadi angka yang sama, informasi posisi digit yang harus dipelajari oleh neural network berbeda.

Penelitian *Tokenization Counts* oleh Singh dan Strouse pada 2024 menunjukkan bahwa perubahan strategi segmentasi angka dapat memengaruhi performa arithmetic pada model yang mereka teliti.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



Artinya, number-aware tokenization bukan gagasan yang sepenuhnya baru. XN-Math perlu meneliti bagaimana strategi tersebut bekerja pada model kecil yang dilatih secara terkontrol.

## **12.2 Proposed numerical tokenizer variants**

### **Numerical tokenization strategies**

Input: 1234567

Frequency-based BPE — ilustrasi

## **12**

## **345**

## **67**

3 tokens, jika setiap segmen dialokasikan sebagai satu token

Digit-level

## **1**

## **2**

## **3**

## **4**

## **5**

## **6**

## **7**

7 tokens, jika setiap segmen dialokasikan sebagai satu token

Left-aligned groups of 3

## **123**

## **456**

## **7**

3 tokens, jika setiap segmen dialokasikan sebagai satu token

Right-aligned groups of 3

## **1**

## **234**

## **567**

3 tokens, jika setiap segmen dialokasikan sebagai satu token

| Model variant | Numerical strategy                          |
| ------------- | ------------------------------------------- |
| M0            | Standard byte-level BPE                     |
| M1            | Single-digit tokenization                   |
| M2            | Two-digit grouping                          |
| M3            | Three-digit grouping                        |
| M4            | Right-aligned grouping                      |
| M5            | Domain-aware numeric segmentation           |
| M6            | Explicit numerical structure representation |

Untuk M6, kita dapat bereksperimen dengan representasi tambahan seperti digit position atau place value. Namun, ketika informasi tambahan masuk ke embedding atau arsitektur model, eksperimen tersebut bukan lagi perubahan tokenizer murni dan harus dilaporkan secara terpisah.

## **12.3 Synthetic mathematical dataset**

Keuntungan penelitian matematika adalah sebagian dataset dapat dibangun sendiri menggunakan Python tanpa membayar akses dataset.

| Task                | Contoh input           | Target    |
| ------------------- | ---------------------- | --------- |
| Addition            | `124+893=`             | `1017`    |
| Subtraction         | `918-273=`             | `645`     |
| Multiplication      | `123*456=`             | `56088`   |
| Comparison          | `189>172=`             | `true`    |
| Counting            | `count_digits(123456)` | `6`       |
| Place value         | `digit_at(78231,2)`    | `2`       |
| Decimal arithmetic  | `0.25+0.75=`           | `1.00`    |
| Scientific notation | `2e3+4e3=`             | `6000`    |
| Number copying      | `copy(3848291)`        | `3848291` |

Untuk decimal arithmetic, gunakan `decimal.Decimal` dan tetapkan canonical answer format agar floating-point error tidak merusak ground truth.

## **12.4 Generalization testing**

Jangan hanya membagi dataset secara random.

Buat beberapa jenis evaluasi:

| Split      | Karakteristik                         |
| ---------- | ------------------------------------- |
| Train      | Angka 1–3 digit                       |
| Validation | Kombinasi operand baru, 1–3 digit     |
| Test-ID    | Operand baru dengan panjang yang sama |
| Test-OOD-1 | Angka 4 digit                         |
| Test-OOD-2 | Angka 5–6 digit                       |
| Test-OOD-3 | Angka dengan leading zero             |
| Test-OOD-4 | Banyak carry atau borrowing           |
| Test-OOD-5 | Format angka berbeda                  |

Contoh:

```
Training:
25 + 83
157 + 126
618 + 271

Out-of-distribution testing:
1589 + 7241
928392 + 719282
```

Pertanyaannya:

> Apakah model memahami pola komputasi yang dapat digeneralisasi, atau hanya menghafal distribusi token angka yang ditemukan selama training?

## **12.5 Mathematics evaluation metrics**

\\[ \text{Exact Match} = \frac{\text{Correct answers}} {\text{Total examples}} \\]

\\[ \text{MAE} = \frac{1}{N} \sum\_{i=1}^{N} |\hat y_i-y_i| \\]

Tambahkan length generalization accuracy, digit-position accuracy, carry-specific accuracy, invalid-output rate, dan generated token count.

Selalu laporkan exact match karena error angka yang kecil tidak berarti jawaban matematis benar.

# **13. XN-Code BPE: Structure-aware source code tokenization**

## **13.1 Research motivation**

Source code mempunyai struktur sintaks yang lebih eksplisit daripada natural language.

Contoh:

```
def calculate_total_price(quantity, unit_price):    return quantity * unit_price
```

Source code mengandung keyword, identifier, operator, punctuation, whitespace, indentation, dan syntactic boundaries.

Standard BPE tidak secara eksplisit mengetahui struktur tersebut.

Penelitian *TokDrift: When LLM Speaks in Subwords but Code Speaks in Grammar*, ACL 2026, juga menemukan bahwa ketidakselarasan tokenisasi dengan struktur kode dan perubahan format dapat memengaruhi perilaku code LLM.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



## **13.2 Proposed architecture**

## **13.3 Experimental variants**

| ID | Tokenizer                         |
| -- | --------------------------------- |
| C0 | Standard BPE                      |
| C1 | Regex-based code pre-tokenization |
| C2 | Lexer-aware BPE                   |
| C3 | Identifier-aware BPE              |
| C4 | Indentation-preserving BPE        |
| C5 | AST-boundary-aware BPE            |

Untuk C5, Abstract Syntax Tree dapat membantu menentukan batas merge, tetapi tokenizer harus tetap mempertahankan source code asli, termasuk comments, whitespace, dan formatting.

Parser yang gagal ketika menerima kode belum lengkap juga harus memiliki fallback, karena autoregressive language model sering menghasilkan potongan kode yang belum valid secara sintaks.

## **13.4 Research tasks**

| Experiment            | Yang diuji                                     |
| --------------------- | ---------------------------------------------- |
| Identifier splitting  | `calculateTotalPrice`, `calculate_total_price` |
| Formatting robustness | Perubahan spasi tanpa mengubah semantik        |
| Variable renaming     | Konsistensi saat nama variabel berubah         |
| Syntax completion     | Kelengkapan struktur kode                      |
| Code copying          | Kemampuan menyalin source code                 |
| Function completion   | Generasi fungsi sederhana                      |
| Execution correctness | Apakah hasil lolos unit test                   |

Untuk menjalankan generated code, gunakan sandbox terisolasi dengan timeout dan batas resource.

## **13.5 Research metrics**

Selain compression ratio:

\\[ \text{Syntax Validity} = \frac{\text{Syntactically valid outputs}} {\text{Total outputs}} \\]

\\[ \text{Execution Accuracy} = \frac{\text{Outputs passing all tests}} {\text{Total outputs}} \\]

Lakukan evaluasi pada dua source code yang memiliki semantik setara tetapi formatting berbeda.

Jika tokenizer lebih efisien, tetapi kualitas execution correctness menurun, peningkatan compression bukan alasan yang cukup untuk memilih tokenizer tersebut.

# **14. XN-Hybrid Tokenizer**

Ini merupakan target integrasi jangka panjang, bukan target penelitian pertama.

Contoh input mixed-domain:

```
Hitung nilai x apabila x = 125 + 789,
kemudian implementasikan menggunakan Python:

def calculate(x, y):
    return x + y
```

Hybrid tokenizer perlu membedakan natural language, ekspresi numerik, dan source code tanpa kehilangan informasi asli.

Research challenge terbesarnya adalah memastikan domain routing konsisten ketika input ambigu atau ketika model sedang menghasilkan teks secara bertahap.

Karena itu, hindari menggunakan neural classifier tambahan pada tahap pertama. Gunakan deterministic pre-tokenization dan byte fallback sebelum memperkenalkan komponen neural baru.

# **PART VI — DATASET ENGINEERING**

# **15. Membangun XN-Corpus**

Dataset merupakan bagian fundamental penelitian. Bahkan algoritma yang baik dapat memberikan hasil menyesatkan apabila dataset tidak dikontrol dengan tepat.

Untuk riset pertama, fokus pada empat bahasa:

| Language   | Code | Research role                  |
| ---------- | ---- | ------------------------------ |
| English    | en   | High-resource reference        |
| Indonesian | id   | Primary target language        |
| Javanese   | jv   | Regional low-resource language |
| Sundanese  | su   | Regional low-resource language |

Bahasa Jawa dan Sunda membuat penelitian lebih relevan dengan ekosistem bahasa Indonesia dan menyediakan kondisi untuk menguji keterbatasan sumber daya linguistik.

## **15.1 Sumber dataset nyata**

| Dataset                       | Penggunaan                             | Sumber                                                                                     |
| ----------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------ |
| Wikimedia Wikipedia           | Corpus training multilingual           | [Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia?utm_source=chatgpt.com) |
| Indonesian regional Wikipedia | Corpus bahasa daerah                   | [Indo Wiki](https://huggingface.co/datasets/sabilmakbar/indo_wiki?utm_source=chatgpt.com)  |
| FLORES-200                    | Parallel evaluation                    | [Repository](https://github.com/facebookresearch/flores?utm_source=chatgpt.com)            |
| NusaX                         | Parallel text dan sentiment evaluation | [IndoNLP](https://github.com/IndoNLP/nusax?utm_source=chatgpt.com)                         |
| XN-Arithmetic                 | Synthetic mathematical dataset         | Dibangun sendiri                                                                           |
| XN-Code-Synthetic             | Synthetic programming dataset          | Dibangun sendiri                                                                           |

FLORES-200 menyediakan teks terjemahan paralel, termasuk bahasa Indonesia, Jawa, dan Sunda.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



NusaX mencakup bahasa Indonesia, Inggris, dan sepuluh bahasa daerah Indonesia. Dataset ini sangat relevan untuk evaluasi tokenization parity dengan konten paralel yang lebih dekat pada konteks Indonesia.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



Gunakan FLORES dan NusaX terutama sebagai evaluation dataset. Jangan memasukkan evaluation samples ke tokenizer training.

Lisensi masing-masing snapshot dan sumber asli wajib diperiksa sebelum training, distribusi ulang, atau publikasi dataset.

## **15.2 Data processing pipeline**

Simpan setiap document dalam format JSONL:

```
{
  "document_id": "xn-id-000001",
  "language": "id",
  "domain": "encyclopedia",
  "source": "wikimedia",
  "source_revision": "pinned-snapshot",
  "license": "verified-source-license",
  "split": "train",
  "text": "Machine learning merupakan cabang kecerdasan buatan.",
  "sha256": "computed-content-hash"
}
```

Field yang bersifat placeholder harus diisi dari metadata sebenarnya.

## **15.3 Corpus distribution experiments**

Kita harus mengontrol total ukuran corpus agar perubahan distribusi bahasa tidak tercampur dengan perubahan jumlah data.

### **XN-Corpus composition laboratory**

Total corpus size

1 MB4 MB10 MB50 MB

Balanced

25%

25%

25%

25%

EN

1.00 MB

ID

1.00 MB

JV

1.00 MB

SU

1.00 MB

English dominant

70%

20%

EN

2.80 MB

ID

0.80 MB

JV

0.28 MB

SU

0.12 MB

Indonesia dominant

20%

60%

10%

10%

EN

0.80 MB

ID

2.40 MB

JV

0.40 MB

SU

0.40 MB

Extreme imbalance

90%

EN

3.60 MB

ID

0.32 MB

JV

0.04 MB

SU

0.04 MB

Ukuran menggunakan MB desimal. Komposisi merupakan rancangan eksperimen, bukan jumlah data yang telah berhasil dikumpulkan.

Untuk menghindari perubahan domain, usahakan setiap bahasa menggunakan sumber yang sejenis, misalnya artikel ensiklopedia pada eksperimen utama.

Jika bahasa daerah tidak memiliki jumlah dokumen unik yang cukup, kurangi total corpus atau nyatakan secara eksplisit ketika sampling dengan replacement digunakan.

## **15.4 Dataset splits**

| Dataset partition | Tujuan                                 |
| ----------------- | -------------------------------------- |
| Tokenizer train   | Mempelajari vocabulary                 |
| LM train          | Melatih neural network                 |
| Validation        | Memilih konfigurasi dan hyperparameter |
| Intrinsic test    | Evaluasi tokenizer                     |
| Parallel test     | Evaluasi cross-language parity         |
| OOD test          | Evaluasi robustness                    |
| Downstream test   | Evaluasi model                         |

Tokenizer train dapat menjadi subset dari LM train. Hal yang tidak boleh terjadi adalah vocabulary mempelajari teks validation atau held-out test yang digunakan untuk menilai generalisasi.

Lakukan split berdasarkan document atau source group, bukan hanya memotong sentence secara acak. Dokumen yang sama atau terjemahan dari unit sumber yang sama harus ditempatkan dengan konsisten agar tidak menyebabkan leakage.

# **PART VII — EVALUATION FRAMEWORK**

# **16. Intrinsic tokenizer evaluation**

Kualitas tokenizer tidak cukup diwakili satu angka.

## **16.1 Compression efficiency**

Bytes per token:

\\[ BPT\_\ell= \frac{\sum\_{x\in D\_\ell}|x|\_{\text{bytes}}} {\sum\_{x\in D\_\ell}|E(x)|} \\]

Token reduction terhadap raw byte baseline:

\\[ TR= 1-\frac{N\_{\text{tokens}}}{N\_{\text{bytes}}} \\]

Kedua metric tersebut mengukur efisiensi representasi, bukan ukuran file terkompresi.

## **16.2 Token fertility**

\\[ Fertility= \frac{N\_{\text{tokens}}}{N\_{\text{words}}} \\]

Gunakan reference word segmentation yang sama untuk setiap tokenizer pada bahasa tertentu.

## **16.3 Parallel tokenization premium**

Ambil kumpulan kalimat dengan isi yang sepadan dalam beberapa bahasa.

\\[ P\_\ell= \frac{\sum\_{i=1}^{N}T(x\_{i,\ell})} {\sum\_{i=1}^{N}T(x\_{i,\text{en}})} \\]

Bahasa Inggris digunakan sebagai reference.

Contoh hasil hipotetis:

#### **Parallel tokenization premium**

Baseline English = 1,00

Standard BPE

XN-BPE

Inggris

1.00×

1.00×

Indonesia

1.50×

1.18×

Jawa

2.40×

1.35×

Sunda

2.70×

1.42×

Contoh visualisasi hasil yang diharapkan dapat dianalisis. Semua angka sintetis, belum ada eksperimen XN-BPE yang menghasilkan angka tersebut.

Gunakan juga absolute token count. Premium dapat terlihat membaik hanya karena tokenisasi bahasa referensi memburuk, bukan karena bahasa target benar-benar membaik.

## **16.4 Vocabulary utilization and dead tokens**

\\[ U= \frac{ |\\{t\mid \operatorname{count}\_{test}(t)>0\\}| }{ V } \\]

Dead token rate:

\\[ D= \frac{ |\\{t\mid \operatorname{count}\_{test}(t)=0\\}| }{ V } \\]

Laporkan penggunaan seluruh vocabulary dan merged vocabulary secara terpisah. Special tokens dan byte fallback yang jarang digunakan tidak otomatis berarti pemborosan.

## **16.5 Vocabulary entropy**

Token probability:

\\[ p(t)= \frac{f(t)}{\sum_jf(t_j)} \\]

Entropy:

\\[ H(T)= -\sum\_{t\in V}p(t)\log_2p(t) \\]

Normalized entropy:

\\[ H\_{\text{norm}} = \frac{H(T)}{\log_2 V} \\]

Effective vocabulary size:

\\[ V\_{\text{effective}}=2^{H(T)} \\]

Ini membantu mempelajari apakah token usage sangat terkonsentrasi pada sebagian kecil vocabulary.

Namun, entropy tinggi juga tidak otomatis menunjukkan kualitas tokenizer yang lebih baik. Bahasa secara alami memiliki distribusi frekuensi yang tidak seragam.

## **16.6 Cross-language token sharing**

Untuk bahasa Indonesia dan Jawa, definisikan:

\\[ A\_{\text{id}} = \\{t\mid f\_{\text{id}}(t)>0\\} \\]

\\[ A\_{\text{jv}} = \\{t\mid f\_{\text{jv}}(t)>0\\} \\]

Jaccard similarity:

\\[ J= \frac{|A\_{\text{id}}\cap A\_{\text{jv}}|} {|A\_{\text{id}}\cup A\_{\text{jv}}|} \\]

Metric ini dapat menunjukkan tingkat vocabulary sharing, tetapi token yang sama belum tentu memiliki makna yang sama dalam kedua bahasa.

## **16.7 Metric inventory**

| Metric                    | Preferred direction  |
| ------------------------- | -------------------- |
| Round-trip accuracy       | 100%                 |
| Bytes per token           | Lebih tinggi         |
| Total token count         | Lebih rendah         |
| Token fertility           | Umumnya lebih rendah |
| Tokenization premium      | Mendekati parity     |
| Gini coefficient          | Lebih rendah         |
| Worst-language token cost | Lebih rendah         |
| Vocabulary utilization    | Dianalisis           |
| Vocabulary entropy        | Dianalisis           |
| Encoding throughput       | Lebih tinggi         |
| Decoding throughput       | Lebih tinggi         |
| Peak RAM                  | Lebih rendah         |
| Training runtime          | Lebih rendah         |
| OOD degradation           | Lebih rendah         |
| Downstream bits per byte  | Lebih rendah         |

Tidak semua metric dapat dimaksimalkan secara bersamaan. Itulah alasan multi-objective evaluation diperlukan.

# **PART VIII — CONTROLLED EXPERIMENTAL DESIGN**

# **17. Baseline comparison system**

Penelitian yang kuat tidak hanya membandingkan algoritma usulan dengan satu metode sederhana.

Bangun baseline ladder sebagai berikut:

| ID | Algorithm                  | Tujuan                             |
| -- | -------------------------- | ---------------------------------- |
| B0 | Raw byte tokenizer         | Lower-complexity baseline          |
| B1 | Character tokenizer        | Character-level baseline           |
| B2 | Classical byte-level BPE   | Main baseline                      |
| B3 | BPE + balanced resampling  | Data-level balancing               |
| B4 | BPE + temperature sampling | Generalized corpus balancing       |
| B5 | SentencePiece BPE          | External implementation            |
| B6 | SentencePiece Unigram      | Alternative algorithm              |
| B7 | Parity-Aware BPE           | Fairness state-of-the-art baseline |
| X1 | XN-Normalized BPE          | Static objective modification      |
| X2 | XN-Dynamic BPE             | Adaptive objective                 |
| X3 | XN-Multi-Objective BPE     | Compression-fairness optimization  |
| X4 | XN-Constrained BPE         | Constrained optimization           |

Tokenizer seperti GPT-2 dan tokenizer multilingual pretrained dapat digunakan sebagai external reference, tetapi bukan perbandingan algoritmik yang sepenuhnya adil karena berbeda corpus, vocabulary size, dan proses training.

## **18. Independent, dependent, dan control variables**

### **Independent variables**

Variabel yang sengaja diubah selama eksperimen.

| Variabel                  | Kandidat                    |
| ------------------------- | --------------------------- |
| Tokenizer algorithm       | B2–X4                       |
| Vocabulary size           | 512, 1K, 2K, 4K, 8K         |
| Corpus distribution       | Balanced, moderate, extreme |
| Corpus size               | 1, 4, 10, 50 MB             |
| Weighting parameter       | \\(\alpha\\)                |
| Adaptive temperature      | \\(\beta\\)                 |
| Fairness coefficient      | \\(\lambda\\)               |
| Compression tolerance     | \\(\epsilon\\)              |
| Pre-tokenization strategy | Raw, regex, domain-aware    |

### **Dependent variables**

Variabel hasil yang diukur, seperti bytes per token, cross-language parity, Gini coefficient, runtime, peak memory, downstream BPB, dan task accuracy.

### **Control variables**

Variabel yang harus dipertahankan agar eksperimen dapat memberikan kesimpulan yang valid.

| Komponen             | Kontrol                                |
| -------------------- | -------------------------------------- |
| Raw corpus           | Snapshot dan hash identik              |
| Evaluation dataset   | Identik                                |
| Vocabulary budget    | Identik                                |
| Base alphabet        | Identik untuk varian byte-level        |
| Special token budget | Identik                                |
| Normalizer           | Identik                                |
| Pre-tokenizer        | Identik pada algorithm-only comparison |
| Tie-breaking         | Deterministik                          |
| Merge semantics      | Non-overlapping                        |
| Hardware             | Mesin yang sama                        |
| Thread count         | Konfigurasi tetap                      |
| Model architecture   | Identik pada matched-model comparison  |
| Training budget      | Ditentukan sesuai protokol             |
| Data order           | Sama atau matched seed                 |

# **19. Experiment matrix: from simple to complex**

Tidak perlu menjalankan seluruh kombinasi hyperparameter sekaligus karena jumlah eksperimen akan meledak secara kombinatorial.

Gunakan pendekatan bertingkat.

## **EXP-001 — Algorithm correctness**

**Tujuan:** memastikan implementasi BPE benar.

| Test            | Input                      |
| --------------- | -------------------------- |
| Empty text      | `""`                       |
| ASCII           | `"hello world"`            |
| Repeated pairs  | `"aaaaaa"`                 |
| Unicode         | `"café 中文"`                |
| Emoji           | `"😊🚀"`                   |
| Whitespace      | Tab, newline, spaces       |
| Combining marks | `"e\u0301"`                |
| Mixed text      | Indonesia + Inggris + code |
| Random Unicode  | Property-based testing     |

Acceptance criteria:

\\[ decode(encode(x))=x \\]

untuk seluruh Unicode string valid yang berada dalam ruang input tokenizer.

Tambahkan invariant:

\\[ T\_{t+1}\leq T_t \\]

Jumlah simbol dalam corpus tidak boleh meningkat setelah merge BPE.

Untuk membandingkan implementasi dengan library eksternal, pastikan preprocessing, tie-breaking, special tokens, dan merge semantics sama. Jika berbeda, token ID tidak harus identik.

## **EXP-002 — Vocabulary sensitivity**

**Research question:** apakah penambahan vocabulary selalu menghasilkan manfaat yang sebanding dengan biayanya?

Gunakan classical byte-level BPE dengan corpus yang sama.

| Run | Vocabulary size |
| --- | --------------- |
| V01 | 512             |
| V02 | 1.024           |
| V03 | 2.048           |
| V04 | 4.096           |
| V05 | 8.192           |

Output:

- Compression versus vocabulary size.
- Marginal token reduction per merge.
- Vocabulary utilization.
- Training time.
- Model embedding parameter requirements.

Definisikan marginal utility:

\\[ MU_t=T\_{t-1}-T_t \\]

Average marginal utility pada interval:

\\[ \overline{MU}\_{a:b} = \frac{T_a-T_b}{b-a} \\]

Dengan metric tersebut, kita dapat mengetahui apakah merge tambahan masih memberikan manfaat yang signifikan.

## **EXP-003 — Corpus imbalance sensitivity**

**Research question:** seberapa sensitif standard BPE terhadap perubahan distribusi bahasa?

Pertahankan vocabulary 2.048 dan ukuran corpus 4 MB.

| Run | EN  | ID  | JV  | SU  |
| --- | --- | --- | --- | --- |
| D01 | 25% | 25% | 25% | 25% |
| D02 | 70% | 20% | 7%  | 3%  |
| D03 | 90% | 8%  | 1%  | 1%  |
| D04 | 20% | 60% | 10% | 10% |

Gunakan parallel evaluation corpus yang sama untuk seluruh run.

Output utama: hubungan antara proporsi training data dengan tokenization premium.

## **EXP-004 — Static weighting ablation**

Gunakan corpus tidak seimbang dan vocabulary tetap.

| Run | Alpha |
| --- | ----- |
| A01 | 1,00  |
| A02 | 0,75  |
| A03 | 0,50  |
| A04 | 0,25  |
| A05 | 0,00  |

Jika baseline menunjukkan language balancing mengurangi ketimpangan, langkah berikutnya adalah menentukan apakah hal tersebut juga meningkatkan efisiensi bahasa target tanpa menyebabkan kerugian kompresi berlebihan secara global.

## **EXP-005 — Dynamic weighting ablation**

| Run  | Beta |
| ---- | ---- |
| DY01 | 0    |
| DY02 | 1    |
| DY03 | 2    |
| DY04 | 5    |
| DY05 | 10   |

Nilai tersebut adalah starting grid untuk validation, bukan hyperparameter yang telah terbukti optimal.

Gunakan target kompresi yang ditetapkan sebelumnya, misalnya berdasarkan tokenizer reference pada validation corpus atau target bersama yang feasible.

Jangan memilih target dengan melihat hasil final test.

## **EXP-006 — Multi-objective trade-off**

| Run  | Lambda |
| ---- | ------ |
| MO01 | 0,00   |
| MO02 | 0,25   |
| MO03 | 0,50   |
| MO04 | 0,75   |
| MO05 | 1,00   |

Output utama:

- Global compression versus Gini coefficient.
- Worst-language improvement.
- Pareto-optimal configurations.
- Runtime overhead.

## **EXP-007 — Constrained merge selection**

| Run  | Epsilon | Minimum local compression gain |
| ---- | ------- | ------------------------------ |
| CO01 | 0,00    | 100%                           |
| CO02 | 0,05    | 95%                            |
| CO03 | 0,10    | 90%                            |
| CO04 | 0,20    | 80%                            |
| CO05 | 0,30    | 70%                            |

Eksperimen ini menentukan berapa banyak compression gain yang perlu dikorbankan untuk memperoleh perbaikan fairness.

## **EXP-008 — Robustness against distribution shift**

Tokenizer yang telah dilatih dibekukan, kemudian dievaluasi pada berbagai distribusi baru.

| Training domain         | Evaluation domain          |
| ----------------------- | -------------------------- |
| Wikipedia               | Wikipedia held-out         |
| Wikipedia               | Percakapan informal        |
| Wikipedia               | Sentiment text             |
| Wikipedia               | Scientific text            |
| Balanced corpus         | English-dominant corpus    |
| English-dominant corpus | Indonesian-dominant corpus |
| Latin-script text       | Unicode stress-test        |

Jangan membandingkan BPB antardomain seolah-olah domain tersebut memiliki tingkat kesulitan yang sama. Bandingkan beberapa tokenizer pada test set yang sama.

## **EXP-009 — Algorithm comparison**

Setelah screening awal, pilih konfigurasi terbaik berdasarkan validation.

Desain konfirmasi yang diusulkan:

| Dimensi               | Jumlah |
| --------------------- | ------ |
| Tokenizer algorithms  | 5      |
| Vocabulary sizes      | 3      |
| Corpus distributions  | 2      |
| Corpus sampling seeds | 3      |

Total:

\\[ 5\times3\times2\times3=90 \\]

Ini menghasilkan 90 tokenizer training runs.

Namun, 90 run belum tentu diperlukan atau realistis pada laptopmu. Lakukan satu screening kecil terlebih dahulu, kemudian jalankan desain penuh apabila runtime mendukung.

Untuk tokenizer deterministik, seed yang berbeda digunakan untuk menguji variasi sampling corpus, bukan sekadar mengulang input identik.

# **PART IX — XN-MODEL DOWNSTREAM VALIDATION**

# **20. Mengapa harus melatih neural network?**

Misalnya kita mempunyai hasil tokenizer seperti berikut:

| Tokenizer    | Bytes/token | Gini |
| ------------ | ----------- | ---- |
| Standard BPE | 3,10        | 0,21 |
| XN-BPE       | 3,05        | 0,08 |

Sekilas, XN-BPE terlihat lebih baik dalam pemerataan bahasa dengan kerugian kompresi kecil.

Namun, kita masih belum mengetahui apakah model yang menggunakannya lebih baik.

Tokenizer dengan kompresi tinggi mungkin membentuk token yang terlalu spesifik dan jarang muncul sehingga embedding sulit dipelajari.

Sebaliknya, tokenizer dengan kompresi lebih rendah bisa memberikan unit representasi yang lebih konsisten.

Karena itu, validasi neural network harus menjadi bagian penelitian, bukan sekadar demonstrasi tambahan.

## **21. XN-Model architecture tiers**

Mulai dari beberapa skala model kecil.

| Komponen           | XN-Nano      | XN-Tiny      | XN-Small     |
| ------------------ | ------------ | ------------ | ------------ |
| Vocabulary         | 2.048        | 4.096        | 8.192        |
| d_model            | 128          | 256          | 384          |
| Layers             | 2            | 4            | 6            |
| Attention heads    | 4            | 4            | 6            |
| FFN dimension      | 512          | 1.024        | 1.536        |
| Context length     | 128          | 256          | 256          |
| Architecture       | Decoder-only | Decoder-only | Decoder-only |
| Position encoding  | Sinusoidal   | Sinusoidal   | Sinusoidal   |
| Weight tying       | Yes          | Yes          | Yes          |
| Approx. parameters | 0,66M        | 4,21M        | 13,80M       |

Estimasi parameter tersebut menggunakan Transformer vanilla dengan dua LayerNorm per block, FFN dua linear projection, attention Q/K/V/output projection, bias, final LayerNorm, serta embedding dan LM head yang berbagi bobot. Detail implementasi lain dapat mengubah hasilnya.

### **XN-Model research architecture**

Gunakan arsitektur yang sama untuk membandingkan tokenizer pada vocabulary size yang sama.

## **22. Model parameter and compute calculator**

Untuk Transformer dengan FFN dimension \\(4d\\), weight tying, dan mengabaikan bias serta normalization parameters:

\\[ P\approx Vd+12Ld^2 \\]

Estimasi FLOPs training yang sering digunakan:

\\[ C\approx6PD \\]

Dengan \\(D\\) sebagai jumlah training token.

Rumus tersebut hanya pendekatan kasar. Pada tiny model, attention, softmax, padding, dan overhead implementasi dapat membuat estimasi meleset.

### **XN-Model compute budget laboratory**

Vocabulary2.048

d_model128

Transformer layers2

Training tokens2 juta

Estimated total model parameters

# **0.655 juta**

FP32 model weights

## **2.50 MiB**

Approx. FP32 Adam training states

## **10.00 MiB**

Estimated training FLOPs

## **7.86 TFLOPs**

Embedding parameter share

## **40.0%**

Embedding / LM head

Transformer blocks

Memory tidak mencakup activation, logits, allocator overhead, dan temporary buffers. FLOPs bukan estimasi waktu training yang terukur.

## **23. Fair language-model comparison**

Ini bagian metodologi yang sangat penting.

Misalkan:

```
Tokenizer A:
10 MB corpus → 3.000.000 token

Tokenizer B:
10 MB corpus → 2.000.000 token
```

Apabila kedua model dilatih menggunakan satu juta token, model B akan melihat lebih banyak raw text.

Apabila kedua model melihat seluruh corpus yang sama, model A akan melakukan lebih banyak operasi token-level.

Kedua pendekatan valid, tetapi menjawab pertanyaan penelitian yang berbeda.

| Protocol               | Yang dibuat sama                  | Yang diuji                   |
| ---------------------- | --------------------------------- | ---------------------------- |
| Equal raw bytes        | Jumlah informasi mentah           | Learning efficiency per data |
| Equal token budget     | Jumlah token training             | Token-level efficiency       |
| Equal FLOPs            | Anggaran komputasi                | Compute efficiency           |
| Equal wall-clock       | Waktu training pada hardware sama | Practical efficiency         |
| Equal parameter budget | Jumlah parameter model            | Parameter efficiency         |

Untuk paper pertama, gunakan dua protokol utama:

**Protocol A — Equal raw data:** kedua model melihat dokumen dan jumlah raw byte yang sama.

**Protocol B — Equal compute:** kedua model memiliki compute budget yang sebanding, menggunakan estimasi FLOPs dan pengukuran runtime.

Ketika vocabulary berbeda, exact parameter matching juga sulit karena embedding matrix berubah. Untuk isolasi pengaruh algoritma, prioritaskan perbandingan tokenizer dengan vocabulary size yang identik.

## **24. Bits per byte sebagai primary downstream metric**

Perplexity didefinisikan berdasarkan token:

\\[ PPL=\exp\left( -\frac{1}{T} \sum\_{i=1}^{T}\ln P(t_i|t\_{\<i}) \right) \\]

Namun, tokenizer berbeda dapat menghasilkan jumlah token berbeda.

Misalnya:

| Model | Token count | Total negative log likelihood |
| ----- | ----------- | ----------------------------- |
| A     | 100         | 200 nats                      |
| B     | 50          | 150 nats                      |

Jika kedua model mengevaluasi teks yang sama sebanyak 300 byte:

\\[ BPB_A=\frac{200}{300\ln2} \\]

\\[ BPB_A\approx0.962 \\]

\\[ BPB_B=\frac{150}{300\ln2} \\]

\\[ BPB_B\approx0.721 \\]

Meskipun token-level perplexity model B lebih tinggi, model B memiliki bits per byte yang lebih rendah pada contoh tersebut.

Gunakan:

\\[ BPB= \frac{ -\sum\_{i=1}^{T} \ln P(t_i\mid t\_{\<i}) }{ N\_{\text{UTF-8 bytes}}\ln2 } \\]

Pastikan padding tidak berkontribusi terhadap loss, context truncation ditangani konsisten, dan setiap byte evaluation yang dihitung tercakup oleh token target yang dievaluasi. Perlakuan BOS dan EOS juga harus konsisten antar-model.

## **25. Proposed training configuration**

| Hyperparameter       | Initial configuration   |
| -------------------- | ----------------------- |
| Model                | XN-Nano                 |
| d_model              | 128                     |
| Layers               | 2                       |
| Context length       | 128                     |
| Micro batch size     | 4–8                     |
| Effective batch size | Disesuaikan dengan RAM  |
| Optimizer            | AdamW                   |
| Learning rate        | 0,0003                  |
| Weight decay         | 0,01                    |
| Gradient clipping    | 1,0                     |
| Warmup               | 5% training steps       |
| Scheduler            | Cosine decay            |
| Precision            | FP32 untuk baseline CPU |
| Dropout              | 0,1                     |
| Training seeds       | 42, 123, 2026           |
| Initialization       | Random                  |
| Evaluation           | Validation BPB          |

Semua nilai tersebut merupakan hyperparameter awal. Lakukan pilot run untuk memeriksa convergence dan memory sebelum mengalokasikan seluruh anggaran komputasi.

Tidak perlu melakukan SFT atau LoRA pada fase pertama karena keduanya dapat menambahkan variabel pengganggu ketika tujuan eksperimen adalah mengisolasi pengaruh tokenizer terhadap pretraining.

# **PART X — STATISTICAL VALIDATION**

# **26. Membuktikan bahwa hasil bukan kebetulan**

Misalkan hasil eksperimen menunjukkan:

```
Standard BPE:
Gini = 0.20

XN-BPE:
Gini = 0.17
```

Apakah cukup untuk menyatakan metode usulan lebih baik?

Belum.

Kita perlu mengetahui apakah perbedaan tersebut konsisten terhadap variasi corpus, evaluation sample, dan neural network initialization.

## **26.1 Paired document evaluation**

Untuk setiap dokumen:

\\[ \Delta_i= T\_{\text{baseline}}(x_i) - T\_{\text{proposed}}(x_i) \\]

Jika:

\\[ \Delta_i>0 \\]

XN-BPE menggunakan lebih sedikit token untuk dokumen tersebut.

Karena kedua tokenizer dievaluasi pada dokumen yang sama, gunakan paired comparison.

## **26.2 Bootstrap confidence intervals**

Prosedur:

1. Ambil evaluation documents dengan replacement.
2. Hitung ulang metric baseline dan metode usulan.
3. Hitung selisih metric.
4. Ulangi, misalnya 10.000 kali.
5. Ambil persentil 2,5% dan 97,5%.

Untuk parallel corpus, lakukan resampling terhadap aligned sentence atau source group yang sama pada seluruh bahasa. Jika beberapa sentence berasal dari dokumen yang sama, document-level bootstrap lebih sesuai ketika metadata tersedia.

Contoh hasil sintetis:

#### **Token reduction and uncertainty**

Positive values indicate fewer tokens than baselineIlustrasi point estimate dan 95% confidence interval; bukan hasil statistik aktual.

Grafik tersebut menunjukkan bagaimana peningkatan pada bahasa daerah dapat terjadi bersamaan dengan sedikit penurunan efisiensi bahasa Inggris.

Trade-off seperti ini harus dilaporkan, bukan disembunyikan.

## **26.3 Model training variability**

Untuk setiap konfigurasi neural network, gunakan beberapa random seed.

Laporkan:

\\[ \bar{x} = \frac{1}{n}\sum\_{i=1}^{n}x_i \\]

\\[ s= \sqrt{ \frac{\sum_i(x_i-\bar{x})^2}{n-1} } \\]

Sertakan hasil setiap seed. Tiga seed merupakan permulaan yang masuk akal ketika komputasi terbatas, tetapi masih memberikan estimasi uncertainty yang lemah.

Jika menjalankan banyak hypothesis tests, pertimbangkan Holm correction dan bedakan exploratory findings dari confirmatory findings.

## **27. Predefined research success criteria**

Tentukan target sebelum melihat final test.

Contoh kriteria proposal:

| Metric                          | Proposed target                       |
| ------------------------------- | ------------------------------------- |
| Round-trip correctness          | 100%                                  |
| Worst-language token count      | Berkurang ≥10%                        |
| Relative Gini reduction         | ≥20%                                  |
| Global token count increase     | Maksimal 3%                           |
| Encoding throughput degradation | Maksimal 20%                          |
| Downstream macro-average BPB    | Tidak memburuk lebih dari 1%          |
| Reproducibility                 | Seluruh konfigurasi dan seed tersedia |

Angka tersebut adalah engineering targets yang diusulkan, bukan hasil riset atau batas universal.

Untuk klaim non-inferiority BPB, tetapkan margin sebelum evaluasi dan gunakan analisis uncertainty yang sesuai. Sekadar menemukan nilai rata-rata BPB yang sedikit lebih kecil tidak cukup untuk membuktikan non-inferiority.

# **PART XI — IMPLEMENTATION ARCHITECTURE**

# **28. Modular research framework**

Jangan membuat satu class tokenizer yang berisi seluruh algoritma, dataset processing, benchmark, dan training model.

Bangun research framework dengan interchangeable components.

## **28.1 Research repository**

```
xn-tokenizer/
├── src/
│   └── xn_tokenizer/
│       ├── core/
│       │   ├── byte_encoder.py
│       │   ├── vocabulary.py
│       │   ├── pair_counter.py
│       │   ├── merge_engine.py
│       │   └── serialization.py
│       ├── algorithms/
│       │   ├── classical_bpe.py
│       │   ├── normalized_bpe.py
│       │   ├── dynamic_bpe.py
│       │   ├── multi_objective_bpe.py
│       │   └── constrained_bpe.py
│       ├── objectives/
│       │   ├── frequency.py
│       │   ├── compression.py
│       │   ├── fairness.py
│       │   └── constraints.py
│       ├── pretokenizers/
│       │   ├── regex.py
│       │   ├── numeric.py
│       │   └── code.py
│       ├── data/
│       │   ├── loader.py
│       │   ├── sampler.py
│       │   ├── deduplicate.py
│       │   └── validation.py
│       └── evaluation/
│           ├── compression.py
│           ├── fertility.py
│           ├── parity.py
│           ├── entropy.py
│           └── performance.py
├── xn_model/
│   ├── embedding.py
│   ├── attention.py
│   ├── transformer.py
│   ├── model.py
│   ├── trainer.py
│   └── evaluate.py
├── datasets/
│   ├── manifests/
│   ├── processed/
│   └── splits/
├── configs/
│   ├── tokenizer/
│   ├── model/
│   └── experiments/
├── experiments/
│   ├── exp_001_correctness/
│   ├── exp_002_vocabulary/
│   ├── exp_003_imbalance/
│   ├── exp_004_static_weighting/
│   ├── exp_005_dynamic_weighting/
│   ├── exp_006_multi_objective/
│   ├── exp_007_constraints/
│   ├── exp_008_robustness/
│   └── exp_009_downstream/
├── tests/
├── benchmarks/
├── artifacts/
├── checkpoints/
├── results/
├── reports/
├── notebooks/
├── paper/
├── README.md
├── LICENSE
└── pyproject.toml
```

## **28.2 Objective function implementation**

Berikut contoh implementasi bagian scoring untuk static weighted BPE. Kita tidak perlu menulis ulang seluruh tokenizer ketika ingin mengganti fungsi objective.

```
from collections import Counterfrom typing import Dict, TuplePair = Tuple[int, int]def weighted_pair_scores(    language_stats: Dict[str, Counter],    language_positions: Dict[str, int],    alpha: float = 1.0) -> Dict[Pair, float]:    languages = [        lang        for lang in language_stats        if language_positions.get(lang, 0) > 0    ]    if not languages:        return {}    total_positions = sum(        language_positions[lang]        for lang in languages    )    # Relative corpus contribution    shares = {        lang: language_positions[lang] / total_positions        for lang in languages    }    # Temperature-like language weighting    unnormalized_weights = {        lang: shares[lang] ** alpha        for lang in languages
```

Kode tersebut adalah prototype fungsi scoring, belum merupakan trainer BPE lengkap dan belum saya jalankan sebagai benchmark pada corpus nyata.

Keuntungan desain ini adalah merge engine tetap sama, tetapi objective function dapat diganti. Dengan demikian, kita dapat melakukan ablation study tanpa mencampurkan perubahan algoritma dengan perubahan implementasi lain.

## **28.3 Experiment configuration**

```
experiment:
  id: EXP-004-A03
  name: static-weighted-bpe
  seed: 42

dataset:
  manifest: datasets/manifests/xn-corpus-v1.json
  size_bytes: 4000000

  composition:
    en: 0.70
    id: 0.20
    jv: 0.07
    su: 0.03

tokenizer:
  algorithm: normalized_bpe
  vocab_size: 2048
  base_vocab_size: 256
  special_tokens: 8
  min_frequency: 2
  normalizer: identity
  pretokenizer: regex
  alpha: 0.5
  tie_break: lexicographic

evaluation:
  compression: true
  fertility: true
  parity: true
  vocabulary_utilization: true
  roundtrip: true
  runtime: true
  peak_memory: true

runtime:
  device: cpu
  threads: 4

logging:
  save_merge_history: true
  save_language_statistics: true
  save_environment: true
  save_dataset_hash: true
```

Setiap eksperimen harus dapat dijalankan kembali hanya dengan menggunakan configuration, dataset snapshot, dan source code commit yang sama.

# **PART XII — COMPUTATIONAL EFFICIENCY RESEARCH**

# **29. Optimasi BPE untuk CPU laptop**

Untuk implementation pertama, gunakan naive algorithm. Tujuannya memastikan kebenaran, bukan performa maksimal.

Setelah benar, lakukan optimasi bertahap.

| Version   | Optimization                      |
| --------- | --------------------------------- |
| Engine v0 | Pure Python, full pair recount    |
| Engine v1 | Weighted unique sequence counting |
| Engine v2 | Incremental pair-frequency update |
| Engine v3 | Inverted index                    |
| Engine v4 | Heap-based candidate selection    |
| Engine v5 | Compact integer arrays            |
| Engine v6 | Rust implementation               |
| Engine v7 | Parallel preprocessing            |

## **29.1 Mengapa incremental update penting?**

Sebelum merge

### **x**

### **a**

### **b**

### **y**

### **z**

Affected pairs: (x,a), (a,b), (b,y)

Setelah merge

### **x**

### **ab**

### **y**

### **z**

New pairs: (x,ab), (ab,y)

Pasangan `(y,z)` tidak berubah, sehingga tidak perlu dihitung ulang.

Untuk XN-BPE, selain menyimpan global pair counts, kita perlu menyimpan language-specific pair counts.

Struktur yang dapat diuji:

```
pair_counts = {    (97, 110): {        "en": 3000,        "id": 4000,        "jv": 400,        "su": 200    }}
```

Pada dynamic weighting, perubahan bobot bahasa dapat mengubah ranking seluruh candidate pairs. Karena itu, penggunaan heap biasa tidak otomatis menyelesaikan seluruh masalah.

Eksperimen lanjutan dapat menggunakan top-K candidate pruning, periodic rescoring, atau lazy priority updates. Jika teknik ini mengubah pasangan terpilih dibanding exact objective, ukur juga kualitas aproksimasinya.

## **29.2 Benchmark methodology**

Gunakan ukuran corpus yang meningkat:

```
10 KB → 100 KB → 1 MB → 4 MB → 10 MB → 50 MB
```

Ukur:

\\[ \text{Throughput} = \frac{N\_{\text{bytes}}} {t\_{\text{seconds}}} \\]

\\[ \text{Speedup} = \frac{t\_{\text{baseline}}} {t\_{\text{optimized}}} \\]

\\[ \text{Memory reduction} = 1-\frac{M\_{\text{optimized}}} {M\_{\text{baseline}}} \\]

Catat median runtime, P95 encoding latency, peak resident set size, CPU utilization, dan correctness terhadap reference implementation.

Untuk encoding benchmark, lakukan warm-up dan beberapa pengulangan. Jangan memasukkan waktu loading file ke tokenizer throughput kecuali memang sedang mengukur end-to-end pipeline.

# **PART XIII — ZERO-BUDGET COMPUTATIONAL STRATEGY**

# **30. Research environment**

Untuk penelitian ini, kamu tidak harus memiliki GPU.

Environment awal yang diusulkan:

| Komponen                 | Teknologi                      |
| ------------------------ | ------------------------------ |
| Operating system         | Ubuntu                         |
| Language                 | Python                         |
| Data processing          | Python standard library, NumPy |
| Tokenizer reference      | Hugging Face Tokenizers        |
| Baseline lain            | SentencePiece, tiktoken        |
| Model implementation     | PyTorch CPU                    |
| Testing                  | pytest, Hypothesis             |
| Statistics               | SciPy                          |
| Visualization            | Matplotlib                     |
| Memory profiling         | psutil                         |
| Experiment configuration | YAML                           |
| Experiment tracking      | CSV, JSONL, SQLite             |
| Version control          | Git                            |
| Performance extension    | Rust opsional                  |

Semua eksperimen inti dapat dirancang menggunakan software open source tanpa paid API.

Tetapi target Rp0 berarti tidak ada kewajiban membeli layanan tambahan. Biaya listrik, internet, waktu, dan hardware yang sudah dimiliki tetap merupakan biaya riil.

## **31. Computational budget pilot**

Sebelum menjalankan training besar, lakukan pilot benchmark.

Misalnya, latih XN-Nano selama 100–500 training steps dan ukur actual tokens per second.

### **Local CPU research budget calculator**

Measured training throughput (tokens/second)

Training tokens per run

0,5M1M2M5M10M

Number of training runs3 runs

Research compute allocation per day

**4 jam**

1h

8h

16h

24h

Time per run

# **2.78 jam**

Total compute time

# **8.33 jam**

Estimated compute days

## **2.1 hari**

Nilai awal throughput 200 token/detik hanya asumsi simulasi. Ganti dengan hasil benchmark laptopmu. Belum mencakup evaluation, checkpointing, thermal throttling, dan downtime.

Dengan cara ini, penelitian tidak bergantung pada asumsi bahwa laptop pasti sanggup melatih model tertentu.

Gunakan actual measurement untuk menentukan ukuran eksperimen.

# **PART XIV — RESEARCH ROADMAP**

# **32. Roadmap penelitian 24 minggu**

Ini merupakan rencana alokasi penelitian yang dapat kamu jalankan secara bertahap, bukan estimasi waktu penyelesaian yang dijamin.

### **XN-Tokenizer research roadmap**

Research stage

14812162024

Literature review

BPE implementation

Corpus engineering

Baseline experiments

Normalized BPE

Adaptive BPE

Multi-objective BPE

Robustness & ablation

Tiny LM validation

Statistical analysis

Paper & open-source release

Week 1–24. Jadwal dapat dipersempit berdasarkan hasil pilot benchmark.

## **33. Phase-by-phase deliverables**

Research completion tracker

# **0/37 tasks**

## **0%**

**Phase 0 — Literature & formulation**

0/5

Baca paper foundational BPE

Baca Parity-Aware BPE dan penelitian Southeast Asia

Buat literature comparison matrix

Definisikan research questions dan hypotheses

Tetapkan evaluation protocol

**Phase 1 — Baseline engine**

0/5

Implementasi UTF-8 dan raw byte tokenizer

Implementasi classical BPE

Implementasi merge rank dan decoding

Bangun property-based testing

Implementasi tokenizer serialization

**Phase 2 — Corpus**

0/5

Kumpulkan corpus EN, ID, JV, SU

Validasi lisensi dan provenance

Deduplikasi dokumen

Bangun balanced dan imbalanced datasets

Freeze evaluation splits dan hashes

**Phase 3 — Baseline benchmark**

0/5

Jalankan vocabulary sensitivity

Jalankan corpus imbalance experiment

Bangun compression dan fairness metrics

Ukur runtime dan peak RAM

Simpan baseline artifacts

**Phase 4 — Algorithm development**

0/6

Implementasi normalized BPE

Bandingkan dengan resampling

Implementasi dynamic deficit weighting

Implementasi multi-objective scoring

Implementasi constrained merge selection

Bandingkan dengan Parity-Aware BPE

**Phase 5 — Validation**

0/6

Jalankan ablation studies

Evaluasi distribution shift

Implementasi XN-Nano

Bandingkan downstream BPB

Jalankan multiple-seed experiments

Lakukan bootstrap dan error analysis

**Phase 6 — Research publication**

0/5

Freeze final results

Buat tabel dan grafik paper

Tulis limitations dan negative findings

Publikasikan reproducible source code

Siapkan manuscript dan preprint

&#x20;Salin research checklist

# **PART XV — SCIENTIFIC PUBLICATION STRATEGY**

# **34. Rencana output paper**

Tidak perlu memasukkan seluruh program XN-Tokenizer ke dalam satu paper.

Lebih baik membangun beberapa penelitian yang masing-masing memiliki research question dan experimental evidence yang jelas.

Research Paper 01

**Understanding Tokenization Inequality Under Constrained Vocabulary Budgets for Indonesian Regional Languages**

Fokus pada empirical analysis, corpus imbalance, vocabulary sensitivity, dan replication terhadap existing balancing algorithms.

Research Paper 02

**Adaptive Multi-Objective Byte-Pair Encoding for Resource-Constrained Multilingual Language Modeling**

Fokus pada candidate algorithm, dynamic weighting, compression constraints, dan downstream validation.

Research Paper 03

**Numerical Tokenization and Arithmetic Generalization in Small Language Models**

Fokus pada segmentasi angka dan kemampuan generalisasi.

Research Paper 04

**Structure-Aware Tokenization for Efficient Code Language Models**

Fokus pada lexical boundaries, identifier, formatting robustness, dan code execution correctness.

Research Paper 05

**XN-Tokenizer: A Unified Framework for Multilingual and Structured Information Representation**

Integrasi hasil riset sebelumnya apabila terdapat kontribusi sistem baru yang dapat dibuktikan.

Jumlah paper tersebut merupakan potensi agenda penelitian jangka panjang, bukan target publikasi yang pasti tercapai. Sebagian eksperimen bisa digabung jika tidak memiliki kontribusi yang cukup independen.

## **35. Struktur scientific manuscript pertama**

| Section               | Isi                                                 |
| --------------------- | --------------------------------------------------- |
| Abstract              | Problem, method, experimental setup, actual results |
| Introduction          | Motivasi, research gap, contribution                |
| Related Work          | BPE, fairness, tokenizer evaluation                 |
| Preliminaries         | Definisi dan formulasi matematis                    |
| Methodology           | Corpus, algorithms, objectives                      |
| Experimental Setup    | Hardware, hyperparameters, controls                 |
| Intrinsic Evaluation  | Compression, fairness, vocabulary                   |
| Downstream Evaluation | BPB dan task performance                            |
| Ablation Study        | Pengaruh setiap komponen                            |
| Robustness Analysis   | Distribution shift                                  |
| Discussion            | Mekanisme dan interpretasi hasil                    |
| Limitations           | Batas dataset, model, compute                       |
| Ethics Statement      | Language representation dan dataset provenance      |
| Conclusion            | Temuan yang didukung bukti                          |
| Appendix              | Konfigurasi, seed, additional results               |

## **36. Literature review matrix**

Untuk setiap paper, buat research notes dengan struktur berikut.

| Field                  | Yang dicatat                    |
| ---------------------- | ------------------------------- |
| Citation               | Author, year, venue             |
| Research question      | Apa yang diteliti?              |
| Core method            | Bagaimana algoritmanya bekerja? |
| Mathematical objective | Fungsi objektif yang digunakan  |
| Dataset                | Corpus dan bahasa               |
| Model scale            | Jumlah parameter                |
| Compute                | Training budget                 |
| Metrics                | Bagaimana metode dievaluasi?    |
| Key results            | Temuan aktual                   |
| Limitations            | Apa yang belum diselesaikan?    |
| Replication status     | Apakah bisa direplikasi?        |
| XN comparison          | Persamaan dan perbedaan usulan  |

Gunakan Zotero atau reference manager gratis untuk mengelola citation.

Prioritas bacaan:

| Urutan | Paper                                                                                                                       | Tujuan                           |
| ------ | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| 1      | [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/?utm_source=chatgpt.com)    | Fundamental BPE                  |
| 2      | [A Formal Perspective on Byte-Pair Encoding](https://aclanthology.org/2023.findings-acl.38/?utm_source=chatgpt.com)         | Mathematical foundations         |
| 3      | [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425?utm_source=chatgpt.com) | Tokenization fairness            |
| 4      | [Do All Languages Cost the Same?](https://aclanthology.org/2023.emnlp-main.614/?utm_source=chatgpt.com)                     | Economic implications            |
| 5      | [Tokenizer Choice For LLM Training](https://aclanthology.org/2024.findings-naacl.247/?utm_source=chatgpt.com)               | Downstream evaluation            |
| 6      | [Beyond Text Compression](https://aclanthology.org/2025.acl-long.1546/?utm_source=chatgpt.com)                              | Small-model evaluation           |
| 7      | [Parity-Aware Byte-Pair Encoding](https://aclanthology.org/2026.acl-long.342/?utm_source=chatgpt.com)                       | Closest algorithmic baseline     |
| 8      | [Equity with Efficiency](https://aclanthology.org/2026.emnlp-main.1783/?utm_source=chatgpt.com)                             | Closest regional comparison      |
| 9      | [Language-Specific Effects of Tokenizer Choice](https://arxiv.org/abs/2610.12144?utm_source=chatgpt.com)                    | Vocabulary allocation trade-offs |
| 10     | [NusaX](https://aclanthology.org/2023.eacl-main.57/?utm_source=chatgpt.com)                                                 | Indonesian regional languages    |
| 11     | [Tokenization Counts](https://arxiv.org/abs/2402.14903?utm_source=chatgpt.com)                                              | Numerical tokenization           |
| 12     | [TokDrift](https://aclanthology.org/2026.acl-long.2199/?utm_source=chatgpt.com)                                             | Code tokenization                |

Paper nomor sembilan merupakan preprint Oktober 2026 yang sangat relevan karena melaporkan bahwa memberikan porsi tokenizer training data lebih besar kepada bahasa low-resource tidak selalu memperbaiki BPB bahasa tersebut. Temuan ini perlu diuji, bukan diabaikan karena bertentangan dengan hipotesis awal kita.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



# **PART XVI — IMMEDIATE RESEARCH EXECUTION**

# **37. Apa yang harus kamu kerjakan pertama kali?**

Untuk menghindari terlalu banyak kompleksitas, saya menyarankan satu minimum viable research experiment.

## **XN-Tokenizer Experiment 0001**

**Title:** Impact of Corpus Imbalance and Vocabulary Size on Byte-Level BPE for Indonesian Regional Languages.

Minimum viable research configuration

Corpus size

# **1 MB**

Languages

# **4**

Vocabulary sizes

# **3**

Corpus distributions

# **2**

Algorithms

Classical & normalized BPE

Hardware

CPU

Vocabulary

512 / 1.024 / 2.048

GPU required

Tidak

Neural network required

Tidak

Total initial tokenizer runs

# **12 runs**

Perhitungannya:

\\[ 2\text{ algorithms} \times3\text{ vocabulary sizes} \times2\text{ corpus distributions} =12 \\]

Buat experiment matrix berikut.

| Run | Algorithm      | Vocabulary | Distribution |
| --- | -------------- | ---------- | ------------ |
| R01 | Classical BPE  | 512        | Balanced     |
| R02 | Classical BPE  | 1.024      | Balanced     |
| R03 | Classical BPE  | 2.048      | Balanced     |
| R04 | Classical BPE  | 512        | Imbalanced   |
| R05 | Classical BPE  | 1.024      | Imbalanced   |
| R06 | Classical BPE  | 2.048      | Imbalanced   |
| R07 | Normalized BPE | 512        | Balanced     |
| R08 | Normalized BPE | 1.024      | Balanced     |
| R09 | Normalized BPE | 2.048      | Balanced     |
| R10 | Normalized BPE | 512        | Imbalanced   |
| R11 | Normalized BPE | 1.024      | Imbalanced   |
| R12 | Normalized BPE | 2.048      | Imbalanced   |

Eksperimen 12 run ini adalah pilot, belum cukup sebagai bukti akhir bahwa metode baru mengungguli state of the art.

Setelah selesai, tambahkan resampling baseline dan Parity-Aware BPE, lalu ulangi pada corpus sampling seeds berbeda.

## **38. Grafik yang harus dihasilkan**

| Figure  | Judul                        | X-axis           | Y-axis           |
| ------- | ---------------------------- | ---------------- | ---------------- |
| Fig. 1  | Corpus Distribution          | Language         | Corpus share     |
| Fig. 2  | Vocabulary Compression Curve | Vocabulary size  | Bytes/token      |
| Fig. 3  | Merge Utility Curve          | Merge iteration  | Remaining tokens |
| Fig. 4  | Cross-Language Token Cost    | Language         | Token count      |
| Fig. 5  | Tokenization Premium         | Language         | Premium          |
| Fig. 6  | Vocabulary Utilization       | Vocabulary size  | Utilization      |
| Fig. 7  | Fairness–Efficiency Frontier | Compression      | Gini             |
| Fig. 8  | Algorithm Runtime            | Corpus size      | Seconds          |
| Fig. 9  | Memory Consumption           | Corpus size      | Peak RAM         |
| Fig. 10 | Downstream Learning Curve    | Training compute | Validation BPB   |

Figure 10 baru dapat dibuat setelah neural network benar-benar dilatih.

## **39. Research decision gate**

Hasil negatif tetap dapat dipublikasikan jika memberikan insight ilmiah yang valid.

# **40. Long-term research trajectory X90 Research Labs**

XN-Tokenizer hanyalah lapisan pertama.

**01**

### **XN-Tokenizer**

Discrete information representation

BPE, Unigram, fairness, numerical and code representation

**02**

### **XN-Embedding**

Continuous information representation

Embedding geometry, dimensionality, semantic structure

**03**

### **XN-Attention**

Information interaction

Attention mechanism, sparsity, memory and sequence modeling

**04**

### **XN-Architecture**

Neural information processing

Transformer variants, efficient network architecture

**05**

### **XN-Model Base**

Language model pretraining

From-scratch pretraining, scaling and optimization

**06**

### **XN-Model Instruct**

Behavioral adaptation

SFT, LoRA, QLoRA, preference optimization

**07**

### **XN-Reasoning**

Reasoning and inference

Search, verification, structured reasoning

**08**

### **XN-Agent**

Autonomous problem solving

Tool use, feedback, memory, multi-agent systems

Setiap lapisan merupakan program penelitian tersendiri. Dengan demikian, ketika akhirnya kamu membangun XN-Model, kamu tidak hanya menggabungkan library yang tersedia, tetapi memiliki rangkaian eksperimen yang menjelaskan alasan pemilihan setiap komponen arsitektur.

## **Kesimpulan dan prioritas penelitian**

Dari keseluruhan blueprint ini, saya paling menyarankan untuk memulai dengan **XN-Balanced BPE untuk bahasa Indonesia, Jawa, dan Sunda dengan limited vocabulary budget**.

Alasannya adalah penelitian ini memiliki dasar literatur yang kuat, dapat dimulai menggunakan CPU, memiliki dataset evaluasi yang tersedia, tidak membutuhkan paid API, dan dapat berkembang menjadi penelitian language model yang lebih kompleks.

Namun, ada tiga batasan yang perlu dipahami:

Pertama, normalized BPE, dynamic balancing, dan domain-aware tokenization belum dapat diklaim sebagai novelty. Literatur hingga Desember 2026 menunjukkan bahwa sejumlah pendekatan terkait sudah dikembangkan. Perlu perbandingan formal terhadap metode yang paling dekat.

Kedua, seluruh angka hasil eksperimen XN-Tokenizer dalam blueprint ini masih berupa simulasi, estimasi, atau proposed acceptance criteria. Belum ada hasil empiris yang membuktikan keunggulan XN-Tokenizer.

Ketiga, desain roadmap, komposisi dataset, objective functions, dan hyperparameter merupakan keputusan penelitian awal yang saya usulkan, bukan konfigurasi final yang telah divalidasi.

Target pertamamu bukan membuat tokenizer yang mengalahkan GPT atau Qwen. Target pertamamu adalah menghasilkan penelitian kecil yang dapat menjawab satu pertanyaan ilmiah secara meyakinkan:

> **How can a limited vocabulary be allocated more effectively across different languages without sacrificing compression efficiency and language-model learning quality?**

Jika kamu dapat menjawab pertanyaan tersebut dengan formulasi yang tepat, implementasi yang reproducible, benchmark terkontrol, dan analisis statistik yang kuat, XN-Tokenizer sudah memiliki fondasi sebagai proyek penelitian ilmiah, bukan sekadar proyek implementasi algoritma.
