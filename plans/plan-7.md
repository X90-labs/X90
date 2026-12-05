# **X90 Research Labs — XN-Tokenizer Research Master Plan**

**Research program:** Efficient Tokenization and Language Model Co-Design

**Project:** XN-Tokenizer\
**Parent project:** XN-Model\
**Organization:** X90 Research Labs\
**Research period:** Desember 2026 – November 2028\
**Research approach:** From scratch, empirical, reproducible, open-source, CPU-first\
**Research fields:** Natural Language Processing, Information Theory, Deep Learning, Computational Linguistics, Efficient Language Modeling.

# **PART I — Research Direction & Scientific Foundation**

## **1. Executive research summary**

Penelitian XN-Tokenizer bertujuan untuk memahami, mengimplementasikan, mengevaluasi, dan pada akhirnya mengembangkan algoritma tokenization yang dapat meningkatkan efisiensi serta kualitas representasi data pada language model dengan keterbatasan sumber daya komputasi.

Berdasarkan dokumen roadmap yang kamu berikan, penelitian ini mencakup tokenizer klasik, subword tokenization, byte-level tokenization, morphological tokenization, hingga adaptive byte-level latent architecture. Tiga arah pengembangan algoritma utamanya adalah Language-Balanced BPE, Morphology-Aware BPE, dan Compute-Aware Tokenization.&#x20;

Pasted text(20261204-090351).txt



Aku akan mengembangkan roadmap tersebut menjadi program penelitian ilmiah yang memiliki hipotesis, variabel terkontrol, baseline, experimental protocol, ablation study, reproducibility standard, dan target publikasi.

Tujuan akhirnya bukan sekadar menciptakan tokenizer dengan jumlah token paling sedikit, tetapi menjawab pertanyaan yang lebih fundamental:

> How can tokenization and neural language model architecture be jointly optimized to achieve better representational efficiency, linguistic fairness, and predictive performance under constrained computational resources?

Dengan kata lain, X90-Labs akan meneliti bagaimana representasi awal sebuah informasi memengaruhi kemampuan dan efisiensi model neural dalam mempelajari informasi tersebut.

XN-TOKENIZER · RESEARCH PROGRAM

Research horizon

# **24 bulan**

Research phases

# **8 fase**

Fundamental algorithms

# **7+**

Candidate research papers

# **4**

Target biaya software tambahan

# **Rp0**

Initial computing environment

# **Local CPU**

Seluruh angka merupakan target perencanaan penelitian, bukan pencapaian aktual.

## **2. Grand research vision**

XN-Tokenizer merupakan salah satu fondasi menuju pengembangan XN-Model dengan arsitektur sendiri.

Usulan hubungan antarkomponen ekosistem penelitian XN.

Setiap komponen merupakan research asset yang dapat dikembangkan, diuji, dan dipublikasikan secara independen. Artinya, kamu tidak perlu menunggu XN-Model mencapai miliaran parameter untuk mulai menghasilkan kontribusi ilmiah.

## **3. Research objectives**

| ID    | Research objective                                                                               |
| ----- | ------------------------------------------------------------------------------------------------ |
| RO-01 | Memahami representasi informasi dalam bentuk word, character, subword, dan byte.                 |
| RO-02 | Mengimplementasikan algoritma tokenizer fundamental dari awal.                                   |
| RO-03 | Membangun standardized tokenization benchmark.                                                   |
| RO-04 | Meneliti pengaruh vocabulary size terhadap kapasitas dan efisiensi model.                        |
| RO-05 | Meneliti ketimpangan tokenization antara bahasa Indonesia dan Inggris.                           |
| RO-06 | Mengembangkan tokenizer yang mempertimbangkan struktur morfologi.                                |
| RO-07 | Mengukur hubungan tokenization dengan training loss, generalization, dan computational cost.     |
| RO-08 | Mengembangkan metode optimisasi tokenizer dan arsitektur model secara bersama.                   |
| RO-09 | Mengeksplorasi learned segmentation dan dynamic byte patching.                                   |
| RO-10 | Menghasilkan software, benchmark dataset, model weights, technical report, dan publikasi ilmiah. |

## **4. Research scope**

Penelitian dibagi menjadi lima tingkatan.

| Level | Research area            | Fokus utama                                        |
| ----- | ------------------------ | -------------------------------------------------- |
| L1    | Fundamental tokenization | Algoritma, struktur data, dan representasi teks    |
| L2    | Tokenization efficiency  | Compression, vocabulary, latency, memory           |
| L3    | Linguistic intelligence  | Multilingual fairness dan morfologi                |
| L4    | Neural model interaction | Embedding, training, generalization, inference     |
| L5    | Novel architecture       | Learned tokenization dan tokenizer-model co-design |

Level 1 sampai 3 dapat dikerjakan sebagian besar menggunakan CPU. Level 4 dimulai menggunakan model berukuran sangat kecil, sedangkan Level 5 merupakan penelitian lanjutan yang bergantung pada hasil eksperimen sebelumnya.

## **5. Literature review dan research gap**

Aku juga memeriksa beberapa penelitian terdahulu dan publikasi tahun 2026. Hal ini penting agar X90-Labs tidak mengklaim sebuah algoritma sebagai inovasi baru padahal pendekatan tersebut sudah pernah diteliti.

### **5.1 Foundational research**

| Tahun | Paper                                                                                                                    | Komponen yang perlu dipelajari      |
| ----- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------- |
| 2016  | [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/?utm_source=chatgpt.com) | BPE                                 |
| 2017  | [Attention Is All You Need](https://arxiv.org/abs/1706.03762?utm_source=chatgpt.com)                                     | Transformer                         |
| 2018  | [Subword Regularization](https://aclanthology.org/P18-1007/?utm_source=chatgpt.com)                                      | Unigram, probabilistic segmentation |
| 2018  | [SentencePiece](https://arxiv.org/abs/1808.06226?utm_source=chatgpt.com)                                                 | Language-independent tokenization   |
| 2018  | [BERT](https://arxiv.org/abs/1810.04805?utm_source=chatgpt.com)                                                          | WordPiece                           |
| 2021  | [CANINE](https://arxiv.org/abs/2103.06874?utm_source=chatgpt.com)                                                        | Character-level architecture        |
| 2021  | [ByT5](https://arxiv.org/abs/2105.13626?utm_source=chatgpt.com)                                                          | Byte-level language model           |
| 2021  | [Charformer](https://arxiv.org/abs/2106.12672?utm_source=chatgpt.com)                                                    | Learned subword representation      |
| 2023  | [MEGABYTE](https://arxiv.org/abs/2305.07185?utm_source=chatgpt.com)                                                      | Hierarchical byte modeling          |
| 2024  | [MambaByte](https://arxiv.org/abs/2401.13660?utm_source=chatgpt.com)                                                     | Tokenizer-free state space model    |
| 2024  | [MYTE](https://aclanthology.org/2024.acl-long.804/?utm_source=chatgpt.com)                                               | Morphology-driven byte encoding     |
| 2024  | [Byte Latent Transformer](https://arxiv.org/abs/2412.09871?utm_source=chatgpt.com)                                       | Dynamic entropy-based patching      |

### **5.2 Penelitian terbaru yang relevan**

**Parity-Aware Byte-Pair Encoding — ACL 2026**

Meneliti modifikasi BPE untuk mengurangi ketimpangan jumlah token antarbahasa. Artinya, penelitian Language-Balanced BPE perlu dibandingkan dengan pendekatan ini.

[Read paper](https://aclanthology.org/2026.acl-long.342/?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



**MorphBPE: Morphology-Aware Tokenization for Efficient LLM Training — 2026**

Memodifikasi proses merge BPE agar mempertimbangkan batas morfem. Sangat relevan sebagai baseline penelitian morfologi bahasa Indonesia.

[Read paper](https://aclanthology.org/2026.findings-acl.2068/?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



**Compute Optimal Tokenization — 2026**

Membahas hubungan antara compression rate, ukuran model, training data, dan efisiensi komputasi.

[Read paper](https://arxiv.org/abs/2605.01188?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



**Equity with Efficiency — EMNLP 2026**

Melakukan evaluasi tokenizer multilingual, termasuk perbandingan efisiensi dan fairness serta pengaruhnya terhadap model bahasa. Penelitian ini sangat dekat dengan sebagian visi XN-Tokenizer.

[Read paper](https://aclanthology.org/2026.emnlp-main.1783/?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



**Tokenizer Myths and Where To Find Them — November 2026**

Preprint yang menunjukkan bahwa bits per byte tidak cukup untuk menyimpulkan kualitas model. Bahkan model yang belum dilatih dapat memperoleh nilai BPB berbeda karena karakteristik vocabulary dan segmentasinya.

[Read paper](https://arxiv.org/abs/2611.04215?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



### **5.3 Candidate research gap**

Setelah mempertimbangkan penelitian terdahulu, berikut ruang penelitian yang layak dieksplorasi.

| Research area             | Penelitian terdahulu         | Arah investigasi X90-Labs                                               |
| ------------------------- | ---------------------------- | ----------------------------------------------------------------------- |
| Subword compression       | BPE, Unigram                 | Karakteristik tokenizer pada model di bawah 10M parameter               |
| Multilingual fairness     | Parity-Aware BPE             | Trade-off fairness bahasa Indonesia pada vocabulary sangat kecil        |
| Morphology                | MYTE, MorphBPE               | Afiksasi, reduplikasi, dan generalisasi kata bahasa Indonesia           |
| Computational efficiency  | Compute-optimal tokenization | Optimisasi berdasarkan parameter, RAM, dan CPU budget                   |
| Dynamic representation    | BLT, MEGABYTE                | Adaptive patching pada model berskala mikro                             |
| Scientific representation | General-purpose tokenizer    | Representasi gabungan natural language, code, dan mathematical notation |
| Architecture co-design    | Tokenizer scaling research   | Distribusi kapasitas antara embedding dan Transformer backbone          |

Ini merupakan **candidate research gap**, bukan novelty yang sudah dikonfirmasi. Literature review sistematis diperlukan sebelum mengajukan klaim originalitas.

# **PART II — Research Questions and Hypotheses**

## **6. Research questions**

| ID    | Research question                                                                                  | Prioritas |
| ----- | -------------------------------------------------------------------------------------------------- | --------- |
| RQ-01 | Bagaimana berbagai algoritma tokenization memengaruhi efisiensi representasi teks?                 | P0        |
| RQ-02 | Berapa vocabulary size yang optimal pada model dengan parameter di bawah 10 juta?                  | P0        |
| RQ-03 | Bagaimana distribusi bahasa dalam training corpus memengaruhi representasi bahasa Indonesia?       | P0        |
| RQ-04 | Apakah morphological boundaries meningkatkan generalisasi terhadap kata yang belum pernah dilihat? | P1        |
| RQ-05 | Apakah domain-aware tokenization meningkatkan representasi kode dan matematika?                    | P1        |
| RQ-06 | Apakah probabilistic segmentation meningkatkan robustness model kecil?                             | P1        |
| RQ-07 | Apakah dynamic byte patching lebih efisien dibandingkan fixed tokenization?                        | P2        |
| RQ-08 | Bisakah tokenizer dan arsitektur neural dioptimalkan secara bersama?                               | P2        |

## **7. Research hypotheses**

| ID | Hipotesis alternatif                                                                                                                 |
| -- | ------------------------------------------------------------------------------------------------------------------------------------ |
| H1 | Byte-level BPE menghasilkan representasi lebih ringkas dibandingkan raw byte dan character tokenizer.                                |
| H2 | Terdapat vocabulary size tertentu yang menghasilkan keseimbangan terbaik antara kualitas model dan computational cost.               |
| H3 | Language-balanced tokenizer dapat mengurangi tokenization disparity bahasa Indonesia terhadap bahasa Inggris.                        |
| H4 | Morphology-aware BPE meningkatkan konsistensi segmentasi kata turunan bahasa Indonesia.                                              |
| H5 | Morphological consistency yang lebih baik dapat meningkatkan generalisasi terhadap keluarga kata yang tidak ditemukan saat training. |
| H6 | Domain-aware segmentation dapat meningkatkan efisiensi representasi programming dan scientific text.                                 |
| H7 | Subword regularization dapat meningkatkan robustness terhadap variasi ejaan.                                                         |
| H8 | Adaptive byte patching dapat meningkatkan efisiensi komputasi pada kondisi tertentu.                                                 |
| H9 | Tokenizer-model co-design dapat menghasilkan konfigurasi yang lebih efisien dibandingkan pemilihan tokenizer secara independen.      |

Setiap hipotesis memiliki null hypothesis bahwa peningkatan yang diharapkan tidak terjadi pada kondisi eksperimen yang ditentukan.

Hasil penelitian tidak harus mendukung semua hipotesis. Jika Morphology-Aware BPE ternyata menghasilkan model yang lebih buruk daripada BPE biasa, memahami penyebabnya juga merupakan kontribusi ilmiah.

# **PART III — Research System Architecture**

## **8. End-to-end research pipeline**

## **9. Research modules**

| Module         | Fungsi                                | Output                                |
| -------------- | ------------------------------------- | ------------------------------------- |
| XN-Data        | Data ingestion dan corpus preparation | Dataset manifest                      |
| XN-Tokenizer   | Implementasi algoritma                | Vocabulary, merge rules               |
| XN-Eval        | Evaluasi intrinsik tokenizer          | Tokenizer metrics                     |
| XN-LM          | Training neural language model        | Model checkpoints                     |
| XN-Profiler    | Pengukuran computational cost         | RAM, runtime, FLOPs estimates         |
| XN-Linguistics | Analisis morfologi dan fairness       | Linguistic evaluation                 |
| XN-Experiment  | Experiment orchestration              | Config, logs, seeds                   |
| XN-Analysis    | Statistical analysis                  | Figures, tables, confidence intervals |
| XN-Registry    | Versioning research artifacts         | Reproducibility manifests             |
| XN-Papers      | Scientific documentation              | Manuscript dan technical report       |

# **PART IV — Research Roadmap 24 Bulan**

## **10. Master research timeline**

Desember 2026 – November 2028Timeline bersifat target. Fase advanced hanya dilanjutkan apabila baseline dan kebutuhan komputasi sudah terverifikasi.

| Phase | Periode           | Main deliverable                       |
| ----- | ----------------- | -------------------------------------- |
| P0    | Des 2026          | Mathematical foundation                |
| P1    | Jan–Feb 2027      | XN-Tokenizer v0.1                      |
| P2    | Mar–Apr 2027      | XN-Benchmark v1                        |
| P3    | Mei–Jul 2027      | Multilingual tokenizer study           |
| P4    | Agu–Nov 2027      | XN-Micro, XN-Tiny, Paper 01 draft      |
| P5    | Des 2027–Apr 2028 | Hybrid tokenizer dan co-design         |
| P6    | Mei–Sep 2028      | Adaptive byte representation prototype |
| P7    | Okt–Nov 2028      | Research consolidation dan submission  |

# **PHASE 0 — Mathematical and Computational Foundation**

**Durasi:** 1 bulan.

## **11. Foundation learning plan**

Sebelum mengembangkan algoritma baru, kamu perlu memahami mengapa algoritma existing bekerja.

| ID  | Learning module     | Mathematical concept      | Experiment              |
| --- | ------------------- | ------------------------- | ----------------------- |
| F01 | Text representation | Binary, hexadecimal       | ASCII inspector         |
| F02 | Unicode             | Code point, UTF-8         | Unicode laboratory      |
| F03 | Probability         | Discrete distribution     | Symbol probability      |
| F04 | Statistics          | Frequency, expectation    | Corpus distribution     |
| F05 | Information theory  | Shannon entropy           | Text entropy analyzer   |
| F06 | Compression         | Redundancy, coding        | Compression comparison  |
| F07 | Greedy algorithm    | Local optimization        | BPE merge simulator     |
| F08 | Dynamic programming | Optimal substructure      | Viterbi segmentation    |
| F09 | Optimization        | Maximum likelihood        | Unigram training        |
| F10 | EM algorithm        | Latent variables          | EM segmentation         |
| F11 | Data structures     | Trie, hashmap, heap       | Efficient pair counting |
| F12 | Complexity          | Time and space complexity | Algorithm profiling     |

## **12. Experiment XN-EXP-000 — Unicode laboratory**

**Research objective:** memahami hubungan antara informasi tekstual, karakter, byte, dan computational representation.

Gunakan input dengan karakteristik berbeda.

| Input             | Code points | UTF-8 bytes |
| ----------------- | ----------- | ----------- |
| `AI`              | 2           | 2           |
| `é`               | 1           | 2           |
| `é` (decomposed) | 2           | 3           |
| `中`               | 1           | 3           |
| `😊`              | 1           | 4           |
| `belajar`         | 7           | 7           |
| `𝑥`              | 1           | 4           |
| `👨‍👩‍👧‍👦`     | 7           | 25          |

Creating chart

Implementasi:

```
import unicodedata
import json

samples = [
    "AI",
    "é",
    "e\u0301",
    "中",
    "😊",
    "belajar",
    "𝑥",
    "👨‍👩‍👧‍👦",
]

for text in samples:

    result = {
        "text": text,
        "codepoints": len(text),
        "utf8_bytes": list(text.encode("utf-8")),
        "byte_count": len(text.encode("utf-8")),
        "unicode_values": [
            f"U+{ord(c):04X}" for c in text
        ],
        "nfc": unicodedata.normalize("NFC", text),
        "nfkc": unicodedata.normalize("NFKC", text),
    }

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))
```

### **12.1 Pertanyaan yang harus dijawab**

Bagaimana normalisasi mengubah jumlah byte? Apakah seluruh teks dapat direpresentasikan secara lossless? Mengapa satu karakter visual dapat membutuhkan beberapa code point? Bagaimana UTF-8 memengaruhi efisiensi representasi antarbahasa?

### **12.2 Deliverable**

```
experiments/exp_000_unicode/
├── README.md
├── experiment.py
├── config.yaml
├── samples.json
├── results.json
├── analysis.ipynb
└── report.md
```

# **PHASE 1 — Fundamental Tokenizers From Scratch**

**Durasi:** 2 bulan.

## **13. Implementation research matrix**

Seluruh algoritma diimplementasikan terlebih dahulu menggunakan Python, tanpa menjadikan library tokenizer existing sebagai core implementation.

### **Implementation research backlog**

0/16

Whitespace tokenizerXN-TOK-001

Regex tokenizerXN-TOK-002

Character tokenizerXN-TOK-003

Raw byte tokenizerXN-TOK-004

Character-level BPEXN-TOK-005

Byte-level BPEXN-TOK-006

WordPieceXN-TOK-007

Unigram Viterbi decoderXN-TOK-008

Unigram EM trainerXN-TOK-009

Byte fallbackXN-TOK-010

Vocabulary serializationXN-TOK-011

Special token managementXN-TOK-012

Offset mappingXN-TOK-013

Streaming decoderXN-TOK-014

Unicode property testingXN-TOK-015

Tokenizer CLIXN-TOK-016

&#x20;Copy backlog

## **14. Research experiment: BPE From Scratch**

**Experiment ID:** XN-EXP-001

### **Objective**

Menganalisis bagaimana greedy pair merging mengubah distribusi vocabulary, entropy simbol, sequence length, dan biaya komputasi.

Pada setiap iterasi training BPE, simpan:

\\[ V_k=V_0+k \\]

\\[ L_k=\sum\_{x\in D}|T_k(x)| \\]

Compression gain pada iterasi ke-\\(k\\):

\\[ G_k=\frac{L\_{k-1}-L_k}{L\_{k-1}} \\]

Di mana \\(L_k\\) merupakan jumlah token corpus setelah merge ke-\\(k\\).

Kamu dapat meneliti apakah penambahan vocabulary secara terus-menerus menghasilkan diminishing returns, yaitu ketika setiap merge tambahan semakin sedikit mengurangi sequence length.

### **Expected compression hypothesis**

Kurva konseptual dengan sumbu vocabulary kategorikal, bukan hasil eksperimen aktual.

## **15. Independent implementation verification**

Setelah implementasi algoritma selesai, bandingkan dengan library referensi.

| XN implementation | Reference baseline        |
| ----------------- | ------------------------- |
| XN-Character      | Python Unicode processing |
| XN-Byte           | Python UTF-8              |
| XN-BPE            | Hugging Face Tokenizers   |
| XN-ByteBPE        | Hugging Face Tokenizers   |
| XN-WordPiece      | Hugging Face Tokenizers   |
| XN-Unigram        | SentencePiece             |
| XN-ByteFallback   | SentencePiece             |

Vocabulary dan hasil segmentasi tidak selalu harus identik. Perbedaan tie-breaking, normalizer, pre-tokenization, dan training objective harus disamakan atau didokumentasikan sebelum menyimpulkan adanya kesalahan algoritma.

## **16. Definition of done**

Setiap tokenizer dinyatakan siap untuk penelitian ketika memenuhi kontrak berikut.

| Requirement     | Acceptance criteria                                                         |
| --------------- | --------------------------------------------------------------------------- |
| Training        | Vocabulary dapat dibangun dari corpus                                       |
| Encoding        | Token ID sesuai vocabulary                                                  |
| Decoding        | Perilaku rekonstruksi terdokumentasi                                        |
| Determinism     | Konfigurasi identik menghasilkan artefak identik untuk metode deterministik |
| Serialization   | Save/load tidak mengubah hasil encoding                                     |
| Unicode         | Edge cases lulus pengujian                                                  |
| Correctness     | Unit dan property-based tests tersedia                                      |
| Performance     | Baseline latency dan RAM tercatat                                           |
| Documentation   | Mathematical formulation dan pseudocode tersedia                            |
| Reproducibility | Eksperimen dapat dijalankan kembali                                         |

Target 100% round-trip accuracy diterapkan pada tokenizer lossless, bukan dipaksakan kepada tokenizer yang memang menggunakan unknown token atau normalisasi lossy.

# **PHASE 2 — XN-Corpus and Scientific Benchmark**

**Durasi:** 2 bulan.

## **17. Dataset architecture**

Data harus diperlakukan sebagai komponen penelitian utama, bukan hanya bahan training.

Dataset yang diusulkan dalam dokumen awal menggunakan komposisi 35% bahasa Indonesia, 30% bahasa Inggris, 20% programming, 10% science dan matematika, serta 5% bahasa lainnya.&#x20;

Pasted text(20261204-090351).txt



### **XN-Corpus v0.1**

Target corpus: 100 MB teks UTF-8 setelah cleaning

Indonesian

**35 MB**

English

**30 MB**

Programming

**20 MB**

Science & math

**10 MB**

Other languages

**5 MB**

Document-level split

Train 80%

Training: 80 MBValidation: 10 MBTest: 10 MB

Persentase tersebut menggunakan jumlah byte sebagai unit komposisi, bukan jumlah token, agar pembentukan corpus tidak bergantung pada tokenizer yang sedang diuji.

### **17.1 Dataset scaling strategy**

| Dataset            | Ukuran | Tujuan                       |
| ------------------ | ------ | ---------------------------- |
| XN-Corpus-Debug    | 10 KB  | Unit testing                 |
| XN-Corpus-Micro    | 100 KB | Algorithm debugging          |
| XN-Corpus-Tiny     | 1 MB   | Initial tokenizer comparison |
| XN-Corpus-Small    | 10 MB  | Pilot benchmark              |
| XN-Corpus-Base     | 100 MB | Full tokenizer benchmark     |
| XN-Corpus-Extended | 1 GB   | Scaling study opsional       |

Jangan langsung melakukan training 100 MB menggunakan BPE Python naif. Mulai dari dataset kecil, lakukan profiling, kemudian optimalkan bottleneck sebelum menaikkan ukuran corpus.

## **18. Data acquisition**

| Domain             | Sumber kandidat                                                                         |
| ------------------ | --------------------------------------------------------------------------------------- |
| Indonesian         | [Wikipedia Indonesia Dumps](https://dumps.wikimedia.org/idwiki/?utm_source=chatgpt.com) |
| English            | [Wikipedia English Dumps](https://dumps.wikimedia.org/enwiki/?utm_source=chatgpt.com)   |
| Literature         | [Project Gutenberg](https://www.gutenberg.org/?utm_source=chatgpt.com)                  |
| Parallel text      | [OPUS](https://opus.nlpl.eu/?utm_source=chatgpt.com)                                    |
| Programming        | Repository sendiri dan kode dengan lisensi sesuai                                       |
| Mathematics        | Materi berlisensi terbuka dan synthetic expressions                                     |
| Science            | Artikel dengan lisensi yang mengizinkan penggunaan                                      |
| Unicode robustness | Synthetic dataset                                                                       |

Setiap sumber wajib memiliki provenance dan informasi lisensi. Data yang dapat diakses publik tidak otomatis bebas digunakan atau didistribusikan ulang.

## **19. Data processing pipeline**

```
Raw corpus
    │
    ├── Source identification
    ├── License verification
    ├── UTF-8 validation
    ├── Language identification
    ├── Domain classification
    ├── Privacy filtering
    ├── Exact deduplication
    ├── Near-duplicate detection
    ├── Document-level splitting
    └── Dataset freezing
            │
            ├── train.jsonl
            ├── validation.jsonl
            ├── test.jsonl
            └── manifest.json
```

Untuk parallel corpus, pasangan kalimat dengan makna sama harus ditempatkan pada split yang sama. Untuk source code, pembagian sebaiknya mempertimbangkan repository asal guna mengurangi kebocoran antar-split.

Contoh data contract:

```
{
  "document_id": "XN-ID-000001",
  "language": "id",
  "domain": "general",
  "source": "source_identifier",
  "license": "verified_source_license",
  "text": "Saya sedang mempelajari Transformer.",
  "utf8_bytes": 35,
  "split": "train",
  "content_hash": "sha256_hash"
}
```

## **20. Standardized benchmark matrix**

| Algorithm     | Natural | 1K | 4K | 8K | 16K |
| ------------- | ------- | -- | -- | -- | --- |
| Word          | —       | ✓  | ✓  | ✓  | ✓   |
| Character     | ✓       | —  | —  | —  | —   |
| Raw byte      | ✓       | —  | —  | —  | —   |
| Character BPE | —       | ✓  | ✓  | ✓  | ✓   |
| Byte BPE      | —       | ✓  | ✓  | ✓  | ✓   |
| WordPiece     | —       | ✓  | ✓  | ✓  | ✓   |
| Unigram       | —       | ✓  | ✓  | ✓  | ✓   |

Total kandidat adalah **22 konfigurasi tokenizer** sebelum mempertimbangkan variasi corpus dan normalisasi.

Jika terdapat vocabulary size yang tidak dapat dicapai karena alfabet dasar atau kandidat merge yang terbatas, konfigurasi tersebut dicatat sebagai infeasible, bukan dipaksa memenuhi target.

### **Experiment matrix planner**

Gunakan untuk memperkirakan jumlah training tokenizer sebelum menjalankan eksperimen.

Tokenizer configurations22 — full matrix

Corpus variants2 corpora

Normalization variantsIdentity only

Training repetitions1 run

Total candidate training runs

# **44**

Metode deterministik tidak perlu dilatih berulang dengan seed berbeda jika input dan implementasi identik. Ulangi pengukuran performa secara terpisah.

# **PART V — Evaluation Methodology**

## **21. Intrinsic tokenization metrics**

Evaluasi intrinsik mengukur karakteristik tokenizer sebelum diintegrasikan dengan language model.

| Metric                    | Arah yang diinginkan   | Tujuan                      |
| ------------------------- | ---------------------- | --------------------------- |
| Token count               | Rendah                 | Sequence compression        |
| Token fertility           | Rendah, sesuai konteks | Efisiensi representasi kata |
| Bytes per token           | Tinggi                 | Compression                 |
| Unknown token rate        | Rendah                 | Coverage                    |
| Round-trip accuracy       | Tinggi                 | Information preservation    |
| Morphological boundary F1 | Tinggi                 | Linguistic consistency      |
| Vocabulary utilization    | Kontekstual            | Pemanfaatan vocabulary      |
| Encoding throughput       | Tinggi                 | Preprocessing performance   |
| Decoding throughput       | Tinggi                 | Output processing           |
| Peak RAM                  | Rendah                 | Memory efficiency           |
| Serialized size           | Rendah                 | Storage efficiency          |
| Training duration         | Rendah                 | Tokenizer training cost     |
| Latency p95               | Rendah                 | Runtime reliability         |

Tidak ada satu metrik intrinsik yang otomatis menentukan tokenizer terbaik.

## **22. Mathematical evaluation**

### **22.1 Token fertility**

\\[ F=\frac{\sum_i |T(x_i)|} {\sum_i W(x_i)} \\]

Dengan \\(W(x_i)\\) jumlah kata menggunakan definisi word boundary yang konsisten.

### **22.2 Bytes per token**

\\[ BPT=\frac{\sum_i B(x_i)} {\sum_i |T(x_i)|} \\]

### **22.3 Token compression ratio**

Dibandingkan dengan raw byte:

\\[ CR=\frac{N\_{\text{raw bytes}}}{N\_{\text{tokens}}} \\]

Metrik tersebut sama dengan BPT jika satu raw byte direpresentasikan oleh satu token. Ini bukan ukuran compression storage sebenarnya, karena penyimpanan integer token ID juga membutuhkan ruang.

### **22.4 Round-trip accuracy**

\\[ RTA=\frac{1}{N} \sum\_{i=1}^{N} \mathbb{1}[D(T(x_i))=x_i] \\]

### **22.5 Cross-lingual token parity**

\\[ TP\_{\text{ID/EN}} = \frac{ \sum_i |T(x_i^{ID})| }{ \sum_i |T(x_i^{EN})| } \\]

Untuk menghitung jarak simetris dari parity:

\\[ G\_{\text{parity}}=|\log TP\_{\text{ID/EN}}| \\]

Nilai mendekati nol berarti jumlah token pada parallel text semakin mendekati parity.

### **22.6 Morphological boundary evaluation**

\\[ Precision=\frac{TP}{TP+FP} \\]

\\[ Recall=\frac{TP}{TP+FN} \\]

\\[ F_1= 2\frac{Precision\cdot Recall} {Precision+Recall} \\]

True positive di sini merupakan boundary yang cocok dengan anotasi morfologi. Untuk byte tokenizer, boundary harus dipetakan ke posisi karakter asli agar evaluasi konsisten.

## **23. Extrinsic language model metrics**

| Metric                            | Tujuan                            |
| --------------------------------- | --------------------------------- |
| Training cross-entropy            | Learning convergence              |
| Validation loss                   | Generalization                    |
| Bits per byte                     | Prediksi per unit byte            |
| Next-token accuracy               | Prediksi pada tokenizer yang sama |
| Exact string accuracy             | Perbandingan lintas tokenizer     |
| Morphological completion accuracy | Generalisasi kata                 |
| Typo robustness                   | Ketahanan terhadap noise          |
| Code exact match                  | Prediksi code sequence            |
| Bytes generated per second        | End-to-end inference              |
| Time to fixed validation target   | Training efficiency               |
| Peak memory                       | Resource consumption              |

### **23.1 Bits per byte**

\\[ BPB= -\frac{ \sum\_{i=1}^{N} \log_2 P\_\theta(t_i\mid t\_{\<i}) }{N\_{\text{bytes}}} \\]

Contoh ilustratif:

| Model      | Text bytes | Total NLL (bits) | BPB  |
| ---------- | ---------- | ---------------- | ---- |
| Byte LM    | 10.000     | 15.000           | 1,50 |
| BPE LM     | 10.000     | 12.000           | 1,20 |
| Unigram LM | 10.000     | 13.000           | 1,30 |

BPB lebih informatif daripada membandingkan perplexity per token dari tokenizer berbeda, tetapi tidak sepenuhnya bebas dari pengaruh desain tokenizer.

Berdasarkan preprint *Tokenizer Myths and Where To Find Them* yang terbit 3 November 2026, penelitian sebaiknya juga menyertakan untrained-model baseline dan downstream evaluation, bukan hanya menggunakan BPB untuk menentukan superioritas model.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



## **24. Statistical evaluation protocol**

| Parameter             | Research standard                                   |
| --------------------- | --------------------------------------------------- |
| Neural training seeds | Minimum target 3                                    |
| Seeds awal            | 42, 123, 2026                                       |
| Confidence interval   | 95%                                                 |
| Effect size           | Absolute dan relative improvement                   |
| Intrinsic metrics     | Paired bootstrap pada dokumen atau pasangan kalimat |
| Neural results        | Mean, standard deviation, hasil setiap seed         |
| Multiple comparisons  | Holm correction bila sesuai                         |
| Significance level    | 0,05 untuk pengujian konfirmatori                   |
| Test corpus           | Frozen, tidak digunakan untuk tuning                |
| Failed experiments    | Dicatat dan dipertahankan                           |

Tiga seed merupakan kompromi awal karena keterbatasan komputasi, bukan jaminan statistical power yang cukup. Setelah pilot, estimasi variasi hasil untuk menentukan apakah diperlukan lebih banyak pengulangan.

# **PHASE 3 — Multilingual and Language-Balanced Tokenization**

**Durasi:** 3 bulan.

## **25. XN-EXP-010 — Corpus distribution experiment**

### **Research problem**

BPE memilih pasangan token berdasarkan frekuensi global. Ketika satu bahasa mendominasi corpus, bahasa tersebut dapat memperoleh lebih banyak kapasitas vocabulary.

Pertanyaan penelitian:

> Apakah perubahan distribusi data tokenizer dapat meningkatkan efisiensi representasi bahasa Indonesia tanpa menyebabkan penurunan efisiensi yang berlebihan pada bahasa lain?

### **Dataset variants**

Untuk mengisolasi pengaruh bahasa, gunakan corpus natural language terlebih dahulu tanpa code dan scientific text.

| Corpus | Indonesian | English |
| ------ | ---------- | ------- |
| D1     | 10%        | 90%     |
| D2     | 25%        | 75%     |
| D3     | 50%        | 50%     |
| D4     | 75%        | 25%     |
| D5     | 90%        | 10%     |

Kontrol ukuran total corpus dan gunakan dokumen evaluasi yang sama untuk seluruh kandidat.

## **26. XN-EXP-011 — Language-Balanced BPE**

### **Standard BPE**

\\[ S(a,b)=\sum\_{\ell=1}^{K}C\_\ell(a,b) \\]

### **Weighted BPE candidate**

\\[ S\_\alpha(a,b)= \sum\_{\ell=1}^{K} w\_\ell C\_\ell(a,b) \\]

Dengan:

\\[ w\_\ell= \frac{ (n\_\ell+\epsilon)^{-\alpha} }{ \sum_j(n_j+\epsilon)^{-\alpha} } \\]

Keterangan:

| Symbol             | Meaning                                       |
| ------------------ | --------------------------------------------- |
| \\(C\_\ell(a,b)\\) | Frekuensi pasangan pada bahasa tertentu       |
| \\(n\_\ell\\)      | Ukuran corpus awal bahasa tersebut dalam byte |
| \\(w\_\ell\\)      | Bobot bahasa                                  |
| \\(\alpha\\)       | Tingkat balancing                             |
| \\(\epsilon\\)     | Konstanta stabilisasi                         |

### **Language balancing laboratory**

Indonesian corpus share

**20%**

Balancing coefficient α

## **0.50**

Standard

Partial

Balanced

Original corpus distribution

20%

80%

Effective weighted contribution (illustrative)

33.3%

66.7%

Indonesian

English

Simulasi mengasumsikan pair frequency proporsional terhadap ukuran corpus. Bobot aktual setiap kandidat merge dapat berbeda.

## **27. Multilingual experimental matrix**

| Candidate | Description                         |
| --------- | ----------------------------------- |
| B0        | Standard byte BPE                   |
| B1        | BPE dengan balanced corpus sampling |
| B2        | Weighted BPE, α = 0,25              |
| B3        | Weighted BPE, α = 0,50              |
| B4        | Weighted BPE, α = 0,75              |
| B5        | Weighted BPE, α = 1,00              |
| B6        | Parity-Aware BPE reproduction       |
| B7        | Unigram baseline                    |

Evaluasi kandidat awal dengan vocabulary 1K dan 4K. Perluasan ke 8K dan 16K dilakukan hanya jika pilot menunjukkan hasil yang menarik dan biaya eksperimennya masih memungkinkan.

### **Proposed success criteria**

Ambang berikut ditetapkan sebagai target praktis awal, lalu dibekukan setelah pilot dan sebelum confirmatory test.

| Metric                   | Research target                                   |
| ------------------------ | ------------------------------------------------- |
| Indonesian token count   | Penurunan minimal 10% dibanding B0                |
| Parity gap               | Penurunan minimal 10%                             |
| English token count      | Kenaikan tidak melebihi 5%                        |
| Round-trip accuracy      | 100% untuk kandidat lossless                      |
| Unknown token rate       | 0% untuk kandidat berbasis byte                   |
| Model predictive quality | Tidak mengalami penurunan bermakna secara praktis |
| Training cost            | Masih dalam resource budget                       |

Jika tidak ada kandidat yang memenuhi seluruh kriteria, tampilkan trade-off dan Pareto frontier. Jangan memilih satu model terbaik hanya berdasarkan satu metrik.

# **PHASE 4 — Integration With XN Language Models**

**Durasi:** 4 bulan.

## **28. XN experimental model family**

Untuk meneliti hubungan tokenizer dan neural architecture, X90-Labs membutuhkan language model sendiri. Tetapi skalanya harus disesuaikan dengan kemampuan komputasi.

| Model       | Vocabulary | Hidden | Layers | Context | Parameter estimasi |
| ----------- | ---------- | ------ | ------ | ------- | ------------------ |
| XN-Micro    | 1.024      | 64     | 2      | 128     | 0,164M             |
| XN-Tiny     | 4.096      | 128    | 4      | 256     | 1,31M              |
| XN-Nano     | 8.192      | 256    | 4      | 256     | 5,24M              |
| XN-Small    | 16.384     | 384    | 6      | 512     | 16,91M             |
| XN-Research | 32.768     | 512    | 12     | 1.024   | 54,53M             |

Estimasi berdasarkan dense Transformer, FFN expansion 4×, standard attention, dan tied embedding tanpa menghitung parameter minor seperti bias dan normalization.

### **XN model scaling**

XN-Micro

0.164M

XN-Tiny

1.31M

XN-Nano

5.24M

XN-Small

16.91M

XN-Research

54.53M

Linear parameter scale. XN-Micro dan XN-Tiny merupakan target training awal; model yang lebih besar bersifat kondisional.

## **29. XN-Micro architecture**

Parameter awal:

```
model:
  name: xn-micro
  architecture: decoder_only

  vocab_size: 1024
  d_model: 64
  num_layers: 2
  num_heads: 4
  ffn_dim: 256
  context_length: 128

  normalization: rmsnorm
  position_encoding: rope
  activation: gelu

  tie_embeddings: true
  dropout: 0.0
```

Arsitektur ini merupakan baseline yang sengaja dibuat sederhana. Novel architecture belum diperlukan pada tahap ini karena fokus utamanya adalah isolasi pengaruh tokenizer.

## **30. Parameter budget experiment**

Total parameter kasar model:

\\[ P\approx Vd+12Nd^2 \\]

Dengan:

- \\(V\\): vocabulary size.
- \\(d\\): hidden dimension.
- \\(N\\): jumlah Transformer block.

### **XN parameter allocation simulator**

Vocabulary size4,096

Hidden dimension128

Transformer layers4

Output projection

Weight tying

Estimated total parameters

# **1.311M**

Vocabulary parameters

**524,288 (40.0%)**

Transformer backbone

**786,432 (60.0%)**

FP32 weights

## **5.00 MiB**

FP32 + gradients + Adam moments

## **20.00 MiB**

Estimasi memori belum mencakup activation tensors, logits, temporary buffers, dan runtime overhead.

Inilah salah satu masalah yang bisa menjadi objek penelitian: apakah lebih baik menggunakan kapasitas parameter untuk memperbesar vocabulary, atau memperbesar kemampuan Transformer?

## **31. Controlled language model training protocols**

Eksperimen sebaiknya tidak langsung membandingkan dua model dengan konfigurasi yang berbeda di semua komponen.

| Protocol | Parameter tetap                | Yang berubah                            |
| -------- | ------------------------------ | --------------------------------------- |
| A        | Transformer backbone           | Vocabulary dan tokenizer                |
| B        | Total parameter budget         | Vocabulary dan backbone allocation      |
| C        | Jumlah raw training bytes      | Token count dan computational cost      |
| D        | Compute budget                 | Jumlah data dan training steps          |
| E        | Raw context coverage           | Context length dalam token              |
| F        | Hardware dan wall-clock budget | Jumlah training yang dapat diselesaikan |

Protocol A dan C merupakan eksperimen awal. Protocol B dan D digunakan untuk penelitian co-design.

### **Minimum viable neural experiment**

| ID     | Tokenizer                      | Vocabulary           |
| ------ | ------------------------------ | -------------------- |
| LM-001 | Raw byte                       | 256 + special tokens |
| LM-002 | Character                      | Natural vocabulary   |
| LM-003 | Byte BPE                       | 1K                   |
| LM-004 | Byte BPE                       | 4K                   |
| LM-005 | Unigram lossless configuration | 4K                   |
| LM-006 | Weighted BPE                   | 4K                   |

Jalankan smoke test menggunakan satu seed dan corpus kecil. Setelah pilot berhasil, lakukan eksperimen konfirmatori dengan tiga seed.

Total full comparison awal: 6 konfigurasi × 3 seed = **18 neural training runs**, untuk satu protokol.

Jangan menjalankan seluruh kombinasi enam protokol sekaligus.

## **32. Training pipeline**

```
Frozen raw training corpus
            │
     Train tokenizer
            │
   Encode document boundaries
            │
     Build training batches
            │
      Forward propagation
            │
      Cross-entropy loss
            │
        Backpropagation
            │
       AdamW optimizer
            │
       Save checkpoint
            │
      Validation benchmark
            │
       Resource profiling
            │
        Final evaluation
```

### **Initial training configuration**

```
training:
  device: cpu
  dtype: float32

  micro_batch_size: 2
  gradient_accumulation: 4
  context_length: 128

  optimizer: adamw
  learning_rate: 0.0003
  weight_decay: 0.01
  gradient_clip: 1.0

  scheduler: cosine
  warmup_ratio: 0.05

  max_steps: 1000
  eval_interval: 100
  checkpoint_interval: 250

  seeds:
    - 42
    - 123
    - 2026
```

Konfigurasi tersebut adalah titik awal pilot, bukan hyperparameter optimum. Untuk perbandingan data-matched atau compute-matched, `max_steps` perlu ditentukan berdasarkan budget terkait, tidak disamakan secara membabi buta.

## **33. Learning progress monitoring**

Setiap training run menyimpan metrik berikut.

```
{
  "experiment_id": "XN-LM-003",
  "seed": 42,
  "step": 100,
  "training_loss": null,
  "validation_loss": null,
  "validation_bpb": null,
  "tokens_processed": null,
  "bytes_processed": null,
  "elapsed_seconds": null,
  "peak_ram_mib": null,
  "estimated_flops": null
}
```

Nilai `null` menunjukkan bahwa eksperimen belum dijalankan. Dashboard penelitian harus membaca hasil aktual, bukan menggunakan angka simulasi sebagai evidence.

# **PHASE 5 — Novel Tokenizer Candidates and Model Co-Design**

**Durasi:** 5 bulan.

## **34. XN-Morph — Morphology-Aware Tokenization**

Bahasa Indonesia merupakan objek yang menarik karena memiliki sistem pembentukan kata yang kaya.

Misalnya:

Hubungan keluarga kata; bukan gold-standard segmentasi morfologi.

Tokenizer yang hanya mempertimbangkan frekuensi dapat memecah kata-kata tersebut secara tidak konsisten.

Pertanyaannya adalah apakah memasukkan struktur morfologi ke dalam algoritma tokenization akan membantu neural model membangun representasi keluarga kata yang lebih baik.

### **34.1 Proposed soft morphological penalty**

Salah satu kandidat modifikasi BPE:

\\[ S(a,b)= \widetilde F(a,b) -\lambda M(a,b) \\]

Dengan:

\\[ M(a,b)= \frac{ C\_{\text{cross-boundary}}(a,b) }{ C\_{\text{total}}(a,b)+\epsilon } \\]

Keterangan:

- \\(\widetilde F\\): skor frekuensi yang dinormalisasi.
- \\(M\\): proporsi kemunculan pasangan yang melintasi batas morfem.
- \\(\lambda\\): kekuatan morphological penalty.

Semakin sering pasangan melintasi batas morfem, semakin besar penalti terhadap merge tersebut.

Berbeda dari pendekatan hard constraint, soft penalty masih memungkinkan merge lintas morfem apabila keuntungan compression cukup besar. Namun, originalitas pendekatan ini harus diperiksa melalui literature review tambahan.

## **35. Indonesian morphological benchmark**

Dataset khusus yang perlu dibangun:

| Category               | Contoh                  | Target evaluation            |
| ---------------------- | ----------------------- | ---------------------------- |
| Root word              | ajar, tulis, baca       | Root representation          |
| Prefixation            | membaca, menulis        | Prefix boundaries            |
| Suffixation            | tulisan, bacaan         | Suffix boundaries            |
| Confixation            | pendidikan              | Combined affix structure     |
| Reduplication          | buku-buku               | Repeated forms               |
| Compounding            | rumah sakit             | Compound segmentation        |
| Morphophonemic changes | menyapu, memukul        | Non-trivial root changes     |
| Informal words         | ngoding, ngerjain       | Informal robustness          |
| Loanwords              | digitalisasi            | Foreign-root adaptation      |
| Unseen derivatives     | Bentuk turunan held-out | Morphological generalization |

Gunakan target awal 300–500 kata beranotasi manual sebagai pilot, kemudian perluas hingga sekitar 2.000–5.000 jika kualitas anotasi dapat dijaga.

Untuk pengujian generalisasi, pisahkan word families tertentu dari training data agar model tidak sekadar menghafal bentuk yang sudah pernah dilihat.

## **36. Ablation study**

| Model | Frequency | Language balance | Morphology | Rare-unit score |
| ----- | --------- | ---------------- | ---------- | --------------- |
| B0    | ✓         | —                | —          | —               |
| B1    | ✓         | ✓                | —          | —               |
| B2    | ✓         | —                | ✓          | —               |
| B3    | ✓         | —                | —          | ✓               |
| B4    | ✓         | ✓                | ✓          | —               |
| B5    | ✓         | ✓                | —          | ✓               |
| B6    | ✓         | —                | ✓          | ✓               |
| B7    | ✓         | ✓                | ✓          | ✓               |

Ablation study diperlukan untuk mengetahui komponen mana yang benar-benar berkontribusi terhadap perubahan hasil.

Jalankan seluruh kandidat pada intrinsic benchmark terlebih dahulu. Hanya kandidat terpilih berdasarkan validation set yang dilanjutkan ke neural experiments.

## **37. XN-Domain — Domain-aware tokenization**

Salah satu arah pengembangan XN-Model adalah model yang mampu memproses teks, kode, dan scientific notation.

Pendekatan awal sebaiknya menggunakan shared byte vocabulary dengan domain-aware pre-tokenization, bukan langsung membangun tiga vocabulary independen.

Hal ini membuat token ID tetap konsisten dan menjaga kemungkinan decoding lossless.

### **Experimental conditions**

| Condition | Architecture                    |
| --------- | ------------------------------- |
| D0        | Standard byte BPE               |
| D1        | Code-aware pre-tokenization     |
| D2        | Math-aware pre-tokenization     |
| D3        | Balanced mixed-domain BPE       |
| D4        | Combined domain-aware tokenizer |

Evaluasi tidak hanya compression, tetapi juga kemampuan merekonstruksi indentation, operator, string literal, whitespace, Unicode mathematical symbols, dan source code secara persis.

## **38. XN-CoDesign — Compute-Aware Tokenization**

Ini merupakan salah satu arah penelitian yang paling relevan untuk visi XN-Model.

Masalah optimisasi dapat didefinisikan sebagai:

\\[ \min\_{T,A} \begin{bmatrix} \mathcal L\_{LM}(T,A)\\\ C\_{\text{compute}}(T,A)\\\ C\_{\text{memory}}(T,A)\\\ G\_{\text{fairness}}(T) \end{bmatrix} \\]

Subject to:

\\[ P(T,A)\leq P\_{\max} \\]

\\[ M\_{\text{peak}}(T,A)\leq M\_{\max} \\]

\\[ C\_{\text{training}}(T,A)\leq C\_{\max} \\]

Dengan \\(T\\) merupakan tokenizer dan \\(A\\) merupakan arsitektur neural model.

Tujuannya adalah menemukan konfigurasi tokenizer dan arsitektur yang berada pada Pareto frontier.

### **Multi-objective optimization concept**

Contoh konseptual; titik-titik bukan hasil training aktual.

Pendekatan ini lebih informatif daripada memberikan bobot arbitrary pada setiap metrik dan menganggap nilai objective terendah otomatis merupakan kandidat terbaik.

### **Search space**

| Hyperparameter   | Candidate values                         |
| ---------------- | ---------------------------------------- |
| Tokenizer        | Byte BPE, Unigram, XN-Morph, XN-Balanced |
| Vocabulary       | 512, 1K, 2K, 4K, 8K                      |
| Hidden dimension | 64, 96, 128, 192, 256                    |
| Layers           | 2, 4, 6                                  |
| Attention heads  | 2, 4, 8                                  |
| Context length   | 128, 256, 512                            |
| Parameter budget | 0,2M, 1M, 5M                             |
| Weight tying     | Enabled, disabled                        |

Jangan melakukan full Cartesian grid search karena jumlah kombinasi terlalu besar.

Gunakan sequential experimental design: mulai dengan screening berdasarkan parameter dan estimasi biaya, jalankan short-training pilot, eliminasi kandidat yang jelas tidak kompetitif, lalu lakukan full training untuk kandidat yang terpilih.

# **PHASE 6 — Adaptive Byte-Level Latent Architecture**

**Durasi:** 5 bulan, bersifat kondisional.

## **39. Research direction: Beyond fixed vocabulary**

Pada tahap ini, X90-Labs mulai bergerak dari penelitian tokenizer konvensional menuju penelitian representasi neural.

Inspirasi utamanya adalah MEGABYTE, Charformer, MambaByte, dan Byte Latent Transformer.

BLT menggunakan patch byte dengan ukuran dinamis berdasarkan entropy prediksi byte berikutnya. Penelitian aslinya dilakukan hingga skala miliaran parameter; hasil tersebut belum tentu dapat direproduksi pada model mikro.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



## **40. XN-Latent research architecture**

Rancangan konseptual prototype XN-Latent yang terinspirasi arsitektur hierarchical byte modeling.

## **41. Experiment 1 — Byte entropy model**

Bangun model kecil untuk memprediksi distribusi probabilitas byte berikutnya.

\\[ P\_\theta(b\_{t+1}\mid b\_{\leq t}) \\]

Kemudian hitung entropy:

\\[ H_t= -\sum\_{i=0}^{255} p_i\log_2 p_i \\]

### **Entropy and adaptive patching laboratory**

Probabilitas simbol paling mungkin

**80%**

Shannon entropy

# **1.283 bits**

Interpretasi

## **Medium uncertainty**

Simulasi dengan 8 simbol. Dalam byte language model, distribusi mencakup 256 kemungkinan byte.

## **42. Adaptive patching methods**

| ID | Patching strategy                    |
| -- | ------------------------------------ |
| P0 | Fixed-size, 2 bytes                  |
| P1 | Fixed-size, 4 bytes                  |
| P2 | Fixed-size, 8 bytes                  |
| P3 | Whitespace-based patching            |
| P4 | Entropy threshold patching           |
| P5 | Entropy change patching              |
| P6 | Entropy + maximum patch length       |
| P7 | Learned boundary predictor, opsional |

### **Candidate boundary rule**

\\[ Boundary(t)= \mathbb{1} [H_t>\tau\\;\lor\\;L\_{\text{patch}}\geq L\_{\max}] \\]

Patching harus bersifat causal ketika digunakan untuk autoregressive generation. Penentuan boundary tidak boleh menggunakan informasi byte masa depan yang tidak tersedia ketika inference.

## **43. Advanced evaluation**

| Metric                  | Tujuan                       |
| ----------------------- | ---------------------------- |
| Average patch length    | Representational granularity |
| Patch compression ratio | Pengurangan global positions |
| Boundary stability      | Konsistensi segmentasi       |
| Entropy predictor cost  | Overhead tambahan            |
| Local encoder cost      | Biaya local processing       |
| Global model cost       | Biaya main architecture      |
| Local decoder cost      | Byte generation overhead     |
| BPB                     | Predictive performance       |
| End-to-end latency      | Kecepatan aktual             |
| Peak RAM                | Resource efficiency          |

Keberhasilan tidak boleh hanya dinilai dari berkurangnya jumlah global Transformer positions. Local encoder, entropy model, dan byte decoder juga menimbulkan biaya komputasi yang harus diukur.

# **PART VI — Software Engineering and Research Infrastructure**

## **44. Repository architecture**

```
X90-Labs/
│
├── xn-tokenizer/
│   ├── src/
│   │   └── xn_tokenizer/
│   │       ├── core/
│   │       │   ├── base.py
│   │       │   ├── vocabulary.py
│   │       │   ├── encoding.py
│   │       │   └── serialization.py
│   │       │
│   │       ├── algorithms/
│   │       │   ├── word.py
│   │       │   ├── character.py
│   │       │   ├── byte.py
│   │       │   ├── bpe.py
│   │       │   ├── byte_bpe.py
│   │       │   ├── wordpiece.py
│   │       │   └── unigram.py
│   │       │
│   │       ├── normalizers/
│   │       ├── pretokenizers/
│   │       ├── trainers/
│   │       ├── decoders/
│   │       └── experimental/
│   │           ├── weighted_bpe.py
│   │           ├── morph_bpe.py
│   │           └── domain_bpe.py
│   │
│   ├── tests/
│   ├── benchmarks/
│   └── docs/
│
├── xn-corpus/
│   ├── sources/
│   ├── manifests/
│   ├── pipelines/
│   ├── licenses/
│   └── dataset_cards/
│
├── xn-benchmark/
│   ├── metrics/
│   ├── runners/
│   ├── configs/
│   └── reports/
│
├── xn-model/
│   ├── architecture/
│   ├── layers/
│   ├── training/
│   ├── inference/
│   └── checkpoints/
│
├── xn-latent/
│   ├── entropy/
│   ├── patching/
│   ├── local_encoder/
│   ├── global_transformer/
│   └── local_decoder/
│
└── xn-research/
    ├── protocols/
    ├── literature_review/
    ├── experiment_registry/
    ├── notebooks/
    ├── figures/
    ├── reports/
    └── manuscripts/
```

Untuk awal, cukup bangun `xn-tokenizer` dan `xn-research`. Repository lain dapat dipisahkan setelah komponen tersebut mulai stabil.

## **45. Technology stack**

| Layer                  | Technology              |
| ---------------------- | ----------------------- |
| Fundamental algorithms | Python standard library |
| Numerical processing   | NumPy                   |
| Neural architecture    | PyTorch                 |
| Reference tokenizer    | Hugging Face Tokenizers |
| Unigram reference      | SentencePiece           |
| Data processing        | Python, PyArrow         |
| Statistics             | SciPy                   |
| Visualization          | Matplotlib              |
| Testing                | Pytest, Hypothesis      |
| Configuration          | YAML                    |
| Experiment storage     | JSON, CSV, SQLite       |
| Documentation          | Markdown, LaTeX         |
| Version control        | Git, GitHub             |
| Optional optimization  | Rust, PyO3              |
| Research visualization | GRAPH Platform          |

Tidak perlu menggunakan Rust sejak awal. Implementasi Python lebih sesuai untuk mempelajari dan memvalidasi algoritma. Rust baru digunakan jika profiling menunjukkan bottleneck yang perlu dioptimalkan.

## **46. Experiment registry**

Setiap eksperimen memiliki identitas unik.

| Experiment ID | Research experiment            |
| ------------- | ------------------------------ |
| XN-EXP-000    | Unicode representation         |
| XN-EXP-001    | BPE merge dynamics             |
| XN-EXP-002    | WordPiece scoring              |
| XN-EXP-003    | Unigram segmentation           |
| XN-EXP-004    | Algorithm comparison           |
| XN-EXP-005    | Vocabulary scaling             |
| XN-EXP-006    | Normalization effects          |
| XN-EXP-007    | Pre-tokenization effects       |
| XN-EXP-008    | Throughput optimization        |
| XN-EXP-009    | Unicode robustness             |
| XN-EXP-010    | Corpus imbalance               |
| XN-EXP-011    | Weighted BPE                   |
| XN-EXP-012    | Cross-lingual fairness         |
| XN-EXP-013    | Morphological segmentation     |
| XN-EXP-014    | Morphology-aware BPE           |
| XN-EXP-015    | Domain-aware BPE               |
| XN-EXP-016    | Controlled LM comparison       |
| XN-EXP-017    | Parameter allocation           |
| XN-EXP-018    | Compute-matched training       |
| XN-EXP-019    | Subword regularization         |
| XN-EXP-020    | Tokenizer-model co-design      |
| XN-EXP-021    | Byte entropy modeling          |
| XN-EXP-022    | Fixed-size patching            |
| XN-EXP-023    | Adaptive patching              |
| XN-EXP-024    | Hierarchical model comparison  |
| XN-EXP-025    | Final ablation and replication |

## **47. Experiment lifecycle**

01

**Proposed**

Research question dan rationale

02

**Designed**

Hypothesis, controls, metrics, budget

03

**Pilot**

Verifikasi pipeline dan estimasi resource

04

**Frozen**

Confirmatory protocol ditetapkan

05

**Running**

Menjalankan eksperimen

06

**Evaluated**

Analisis statistik dan hasil

07

**Reproduced**

Replication dan verification

08

**Reported**

Research report dan artifact release

Setiap research experiment dapat memiliki status `SUPPORTED`, `NOT_SUPPORTED`, atau `INCONCLUSIVE`. Jangan menghapus eksperimen hanya karena hasilnya negatif.

# **PART VII — Zero-Budget Computational Strategy**

## **48. Hardware strategy**

Dengan laptop Lenovo IdeaPad Slim 3 Ryzen 3 5300U dan Ubuntu yang kamu gunakan, fokus penelitian awal sebaiknya berada pada algoritma tokenizer, benchmark berbasis CPU, dan model berskala mikro.

| Research workload             | Local CPU feasibility               |
| ----------------------------- | ----------------------------------- |
| Unicode experiments           | Sangat layak                        |
| Word dan character tokenizer  | Sangat layak                        |
| Raw byte tokenizer            | Sangat layak                        |
| BPE pada corpus kecil         | Layak                               |
| Optimized BPE 100 MB          | Layak diuji                         |
| Unigram training              | Layak dengan implementasi efisien   |
| Multilingual benchmark        | Layak                               |
| Morphology benchmark          | Layak                               |
| XN-Micro                      | Layak diuji                         |
| XN-Tiny                       | Bergantung training budget          |
| XN-Nano                       | Kondisional                         |
| XN-Small                      | Berpotensi terlalu lambat           |
| Billion-parameter pretraining | Tidak realistis pada hardware lokal |

## **49. Compute budget planner**

Sebelum menjalankan eksperimen panjang, lakukan benchmark training selama 100–200 step dan hitung throughput aktual laptopmu.

### **Local CPU research budget calculator**

Measured training throughput (tokens/sec)

Training tokens per run1M

Number of runs

Estimated training time for all runs

# **1.67 jam**

0.07 hari komputasi tanpa jedaThroughput awal 500 tokens/sec hanya asumsi contoh, bukan performa laptop yang telah diukur. Belum mencakup evaluation, checkpointing, dan thermal throttling.

## **50. Budget resource allocation**

| Resource                         | Additional cash budget |
| -------------------------------- | ---------------------- |
| Python                           | Rp0                    |
| PyTorch                          | Rp0                    |
| Hugging Face Tokenizers          | Rp0                    |
| SentencePiece                    | Rp0                    |
| Dataset berlisensi terbuka       | Rp0                    |
| GitHub public repository         | Rp0                    |
| Local SQLite experiment tracking | Rp0                    |
| Markdown dan LaTeX               | Rp0                    |
| Local research visualization     | Rp0                    |
| **Target biaya software**        | **Rp0**                |

Biaya listrik, internet, penyimpanan tambahan, hardware, dan kemungkinan biaya publikasi tidak termasuk. Akses cloud GPU gratis hanya diperlakukan sebagai resource opsional, bukan dependency utama penelitian.

# **PART VIII — Scientific Publication Strategy**

## **51. Research paper pipeline**

PAPER 01 · EMPIRICAL STUDY

**An Empirical Study of Tokenization Strategies for Compute-Constrained Indonesian Small Language Models**

Fokus: algorithm comparison, vocabulary size, multilingual efficiency, dan neural evaluation pada model mikro.

Target manuscript: November 2027

PAPER 02 · LINGUISTIC REPRESENTATION

**Morphology-Aware Subword Tokenization for Resource-Constrained Multilingual Language Models**

Fokus: morfologi bahasa Indonesia, soft merge penalty, unseen word families, fairness, dan ablation study.

Target manuscript: Maret–April 2028

PAPER 03 · MODEL CO-DESIGN

**Joint Tokenizer and Architecture Optimization Under Fixed Language Model Parameter Budgets**

Fokus: parameter allocation, compute-matched experiments, vocabulary scaling, dan Pareto optimization.

Target manuscript: Juli–Agustus 2028

PAPER 04 · EXPERIMENTAL ARCHITECTURE

**Adaptive Byte-Level Latent Representation for Resource-Efficient Neural Language Modeling**

Fokus: entropy patching, local-global representation, dan evaluasi biaya komputasi end-to-end.

Target kondisional: November 2028 atau setelahnya

Keempat judul tersebut merupakan kandidat. Tidak semua harus menjadi paper terpisah; beberapa mungkin lebih baik digabungkan apabila kontribusinya terlalu kecil atau sangat berkaitan.

## **52. Standard scientific manuscript structure**

| Section            | Isi                                    |
| ------------------ | -------------------------------------- |
| Abstract           | Problem, method, findings, limitations |
| Introduction       | Motivation dan research question       |
| Related work       | State-of-the-art dan research gap      |
| Background         | Mathematical foundation                |
| Methodology        | Proposed algorithm                     |
| Experimental setup | Dataset, baseline, model, budget       |
| Results            | Main experimental results              |
| Ablation study     | Kontribusi setiap komponen             |
| Discussion         | Interpretasi hasil dan failure cases   |
| Limitations        | Keterbatasan generalisasi              |
| Ethics             | Data, bias, dan lisensi                |
| Conclusion         | Kontribusi yang didukung hasil         |
| Appendix           | Configuration dan detailed results     |

## **53. Publication readiness gate**

Sebuah manuscript layak diajukan ketika memenuhi syarat berikut.

- Research question spesifik dan terukur.
- Related work dan baseline relevan tersedia.
- Research gap tidak sekadar asumsi.
- Dataset dan lisensi terdokumentasi.
- Experimental protocol dapat direproduksi.
- Baseline memiliki konfigurasi yang adil.
- Hasil aktual tersedia.
- Statistical uncertainty dilaporkan.
- Ablation study mendukung klaim kontribusi.
- Negative results tidak disembunyikan.
- Limitations dinyatakan secara eksplisit.
- Source code dan configuration files tersedia.
- Manuscript diperiksa oleh pembimbing atau peneliti lain jika memungkinkan.

Untuk publikasi tanpa biaya, prioritaskan preprint, open-source technical report, dan venue yang tidak mewajibkan article processing charge. Periksa kebijakan venue pada saat submission. Preprint sendiri bukan bukti bahwa paper telah melewati peer review.

# **PART IX — First 90 Days Execution Plan**

## **54. Detailed weekly planning**

Ini merupakan bagian yang bisa langsung kamu kerjakan mulai sekarang.

| Week | Research focus                    | Deliverable                        |
| ---- | --------------------------------- | ---------------------------------- |
| W01  | ASCII, Unicode, UTF-8             | Unicode laboratory                 |
| W02  | Probability, entropy, compression | Information theory notebook        |
| W03  | Word, regex, character tokenizer  | Classical tokenizer implementation |
| W04  | Raw byte tokenizer                | Lossless byte representation       |
| W05  | Character BPE                     | BPE training simulator             |
| W06  | Byte-level BPE                    | ByteBPE v0.1                       |
| W07  | WordPiece                         | WordPiece reference implementation |
| W08  | Unigram dan Viterbi               | Probabilistic segmentation         |
| W09  | EM algorithm dan pruning          | Unigram trainer                    |
| W10  | Serialization dan testing         | XN-Tokenizer v0.1                  |
| W11  | Dataset pipeline                  | XN-Corpus-Tiny                     |
| W12  | Benchmark metrics                 | Benchmark runner                   |
| W13  | Initial comparison                | Research Report 001                |

## **55. First seven days**

### **Week 01 · Research sprint**

0/7

Day 1 — Unicode and UTF-8

Implement Unicode inspector dan byte conversion.

Day 2 — Normalization

Eksperimen identity, NFC, NFD, NFKC, NFKD.

Day 3 — Symbol distribution

Hitung frequency dan probability corpus.

Day 4 — Shannon entropy

Implement entropy dari awal menggunakan Python.

Day 5 — Word and character tokenizer

Implement train, encode, decode.

Day 6 — Raw byte tokenizer

Implement lossless encode-decode dan edge cases.

Day 7 — Research report

Bandingkan hasil, dokumentasikan metode dan keterbatasan.

&#x20;Copy weekly plan

## **56. Research routine**

Dengan asumsi waktu yang dapat dialokasikan sekitar 12 jam per minggu di luar kegiatan perkuliahan:

| Activity               | Hours/week |
| ---------------------- | ---------- |
| Literature review      | 2          |
| Mathematical study     | 2          |
| Implementation         | 3          |
| Experiment execution   | 2          |
| Result analysis        | 2          |
| Research documentation | 1          |
| **Total**              | **12**     |

### **Weekly research allocation**

Literature

2h

Mathematics

2h

Implementation

3h

Experiment

2h

Analysis

2h

Documentation

1h

Dalam dua tahun, 12 jam per minggu setara dengan sekitar 1.248 jam alokasi penelitian, sebelum memperhitungkan ujian, liburan, kegiatan lain, dan waktu yang tidak dapat digunakan.

# **PART X — Initial Project Setup**

## **57. Development environment**

Untuk Ubuntu:

```
mkdir -p ~/code/X90-Labs/xn-tokenizer

cd ~/code/X90-Labs/xn-tokenizer

git init

python3 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

pip install numpy scipy matplotlib
pip install pytest hypothesis
pip install tokenizers sentencepiece
```

Buat direktori awal:

```
mkdir -p src/xn_tokenizer/core
mkdir -p src/xn_tokenizer/algorithms
mkdir -p src/xn_tokenizer/trainers
mkdir -p src/xn_tokenizer/evaluation

mkdir -p tests/unit
mkdir -p tests/property

mkdir -p experiments
mkdir -p benchmarks
mkdir -p papers
mkdir -p docs
mkdir -p datasets/manifests

touch README.md
touch pyproject.toml
touch .gitignore
```

PyTorch CPU dapat ditambahkan ketika memasuki eksperimen neural language model.

## **58. First research experiment configuration**

Simpan sebagai `experiments/exp_004_tokenizer_comparison/config.yaml`.

```

experiment:
  id: XN-EXP-004

  title: >
    Comparative Analysis of Fundamental
    Tokenization Algorithms

  status: proposed
  phase: pilot

research:
  objective: >
    Evaluate representation efficiency,
    information preservation, and computational
    cost of fundamental tokenization algorithms.

  research_questions:
    - RQ-01
    - RQ-02

dataset:
  name: xn-corpus-tiny
  target_size_bytes: 1000000

  split:
    train: 0.8
    validation: 0.1
    test: 0.1

  languages:
    - id
    - en

tokenizers:
  - algorithm: word
    vocab_sizes: [1024, 4096]

  - algorithm: character

  - algorithm: raw_byte

  - algorithm: byte_bpe
    vocab_sizes: [1024, 4096]

normalization:
  strategy: identity

evaluation:
  metrics:
    - token_count
    - bytes_per_token
    - fertility
    - unknown_token_rate
    - roundtrip_accuracy
    - encoding_throughput
    - decoding_throughput
    - peak_ram_mib

  timing_repetitions: 5
  warmup_repetitions: 2

environment:
  device: cpu
  random_seed: 42

budget:
  additional_software_cost_idr: 0
  max_training_minutes_per_candidate: 30

artifacts:
  save_vocabulary: true
  save_merge_rules: true
  save_metrics: true
  save_environment: true
  save_dataset_manifest: true
  save_git_commit: true
  save_failure_logs: true

```

Ini menghasilkan enam konfigurasi pilot. Kandidat yang melampaui batas waktu dicatat sebagai timeout, bukan dianggap telah menyelesaikan training.

## **59. Standard research log**

Setiap selesai eksperimen, gunakan format berikut untuk menjaga konsistensi penelitian.

# **PART XI — Risk Management and Research Governance**

## **60. Research risk register**

| Risk                            | Dampak | Mitigasi                                             |
| ------------------------------- | ------ | ---------------------------------------------------- |
| Research scope terlalu besar    | Tinggi | Selesaikan Paper 01 terlebih dahulu                  |
| Laptop tidak kuat               | Tinggi | CPU-first, pilot kecil, resource cap                 |
| Implementasi Python lambat      | Sedang | Profiling dan optimisasi incremental                 |
| Data leakage                    | Tinggi | Deduplication dan frozen test set                    |
| Novelty sudah pernah diteliti   | Tinggi | Literature review dan reproduksi baseline            |
| Eksperimen tidak fair           | Tinggi | Fixed-backbone dan compute-matched protocols         |
| Dataset licensing issue         | Tinggi | Provenance dan license verification                  |
| Hasil tidak mendukung hipotesis | Normal | Laporkan negative results                            |
| Morphological annotation keliru | Tinggi | Annotation guidelines dan pemeriksaan linguistik     |
| Tidak dapat mereproduksi hasil  | Tinggi | Configuration, hashes, logs, dan environment pinning |
| Kehabisan akses cloud gratis    | Tinggi | Jangan bergantung pada cloud                         |
| Paper terlalu ambisius          | Sedang | Pecah menjadi kontribusi ilmiah yang spesifik        |

## **61. Research phase exit criteria**

| Gate | Syarat melanjutkan                                                    |
| ---- | --------------------------------------------------------------------- |
| G0   | Memahami Unicode, probability, entropy, dan complexity                |
| G1   | Tokenizer fundamental lulus correctness tests                         |
| G2   | Benchmark dapat dijalankan secara reproducible                        |
| G3   | Multilingual experiment memiliki baseline dan hasil terukur           |
| G4   | XN-Micro berhasil training dan evaluation                             |
| G5   | Kandidat tokenizer baru memiliki hasil ablation yang dapat dijelaskan |
| G6   | Adaptive patching memiliki causal correctness dan baseline comparison |
| G7   | Manuscript memenuhi publication readiness criteria                    |

# **PART XII — Final Research Success Criteria**

## **62. Target output setelah dua tahun**

# **7+**

**Tokenizer algorithms**

Reference implementations from scratch

# **100 MB**

**Benchmark corpus**

Licensed and reproducible

# **26**

**Research experiments**

Proposed experiment registry

# **2–3**

**Language model scales**

Micro, Tiny, optional Nano

# **1–4**

**Research manuscripts**

Dependent on scientific evidence

# **1**

**Adaptive architecture**

Experimental XN-Latent prototype

## **63. Prioritas penelitian yang paling penting**

Dari keseluruhan roadmap ini, aku menyarankan X90-Labs memusatkan penelitian pertamanya pada:

**Tokenization and Vocabulary Allocation for Compute-Constrained Indonesian Language Models.**

Alasannya, penelitian tersebut dapat dimulai tanpa GPU, memiliki mathematical foundation yang kuat, berhubungan langsung dengan pengembangan XN-Model, memungkinkan evaluasi ilmiah yang terkontrol, dan tidak membutuhkan penemuan arsitektur neural baru sejak hari pertama.

Urutan pengembangan yang paling masuk akal:

01

Understand existing algorithms

02

Reimplement from scratch

03

Reproduce established results

04

Identify measurable limitations

05

Propose a specific improvement

06

Validate with controlled experiments

07

Publish reproducible research

08

Build original XN architecture

**Catatan batasan master plan:** jadwal 24 bulan, ambang keberhasilan, komposisi dataset, alokasi waktu 12 jam per minggu, dan konfigurasi neural model merupakan keputusan perencanaan yang aku usulkan. Belum ada benchmark hardware, training, pengumpulan corpus aktual, ataupun validasi novelty secara sistematis. Semua itu harus diperiksa melalui pilot research sebelum menjadi komitmen penelitian final.

Visi X90-Labs tidak harus dimulai dengan membuat LLM satu miliar parameter. Kamu bisa memulainya dengan memahami satu keputusan kecil dalam arsitektur LLM, membuktikan keterbatasannya secara ilmiah, kemudian mengembangkan solusi yang dapat diuji dan direproduksi.

Dari situ, XN-Tokenizer bukan sekadar preprocessing library, melainkan fondasi penelitian menuju **XN-Model: an independently researched language model architecture.**
