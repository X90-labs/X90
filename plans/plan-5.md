**Sangat mungkin kamu membangun instruction model sendiri dari nol, mulai dari tokenizer, arsitektur, random weight initialization, pretraining base model, Supervised Fine-Tuning (SFT), hingga LoRA, tanpa mengeluarkan biaya untuk sewa GPU.**

Namun, ada perbedaan besar antara berhasil membangun model 1 miliar parameter dan berhasil melatih model 1 miliar parameter hingga memiliki kemampuan bahasa yang baik.

Untuk tujuan XN-Model di bawah X90 Research Labs, saya menyarankan kamu membangun keluarga model secara bertahap, bukan langsung mengejar model miliaran parameter.

Dengan laptop Lenovo IdeaPad Slim 3 Ryzen 3 5300U milikmu, pengembangan arsitektur, pengujian algoritma, preprocessing dataset, dan evaluasi model kecil dapat dilakukan secara lokal. Komputasi training yang lebih berat dapat dialihkan ke GPU gratis apabila tersedia.

Saya akan membedakan antara kelayakan teknis, kebutuhan komputasi, dan strategi agar seluruh pipeline bisa dijalankan dengan anggaran Rp0.

# **1. Apakah sudah ada penelitian yang membuktikan ini bisa dilakukan?**

Ada. Bahkan beberapa penelitian membuktikan bahwa model bahasa tidak harus mempunyai miliaran parameter untuk menghasilkan teks yang koheren dalam domain terbatas.

**TinyStories — Microsoft Research**

Penelitian ini menunjukkan bahwa model dengan kurang dari 10 juta parameter dapat menghasilkan cerita bahasa Inggris sederhana yang koheren apabila dataset training dikurasi secara tepat.

Model: 1M, 3M, 8M, 28M, 33M parameters

[Research paper](https://arxiv.org/abs/2305.07759?utm_source=chatgpt.com) · [Dataset](https://huggingface.co/datasets/roneneldan/TinyStories?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



**SmolLM2 — Hugging Face**

Keluarga small language model yang menyediakan base model dan instruction model. Sangat cocok dijadikan referensi untuk mempelajari keseluruhan training pipeline.

Model: 135M, 360M, 1.7B parameters

[Source code](https://github.com/huggingface/smollm?utm_source=chatgpt.com) · [Model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1



**NanoChat — Andrej Karpathy**

Implementasi yang mencakup tokenizer training, pretraining, supervised fine-tuning, evaluation, dan chat inference. Ini salah satu referensi paling relevan untuk mempelajari bagaimana membangun LLM secara end-to-end.

[GitHub repository](https://github.com/karpathy/nanochat?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



Ketiganya dapat dijadikan referensi penelitian tanpa harus menggunakan pretrained weights mereka.

# **2. Seberapa besar model yang realistis dengan biaya Rp0?**

Saya mengusulkan model development ladder berikut.

## **XN-Model Research Family**

X90 Research Labs — proposed development roadmap

**XN-Pico**

1M

Validasi keseluruhan pipeline

**XN-Nano**

10M

Small-scale language modeling

**XN-Micro**

30M

Specialized instruction model

**XN-Mini**

100M

Small language model research

**XN-Small**

300M

Advanced architecture research

**XN-Base**

1B

Billion-parameter research milestone

**XN-Plus**

3B

Long-term research milestone

Skala bar bersifat logaritmik ilustratif.

| Model    | Parameter | Kelayakan training Rp0                           |
| -------- | --------- | ------------------------------------------------ |
| XN-Pico  | 0.001B    | Sangat realistis                                 |
| XN-Nano  | 0.01B     | Sangat realistis                                 |
| XN-Micro | 0.03B     | Realistis                                        |
| XN-Mini  | 0.1B      | Realistis dengan GPU gratis dan checkpoint       |
| XN-Small | 0.3B      | Menantang                                        |
| XN-Base  | 1B        | Sangat menantang untuk pretraining memadai       |
| XN-Plus  | 3B        | Memerlukan akses komputasi yang jauh lebih besar |

**Target pertama yang saya rekomendasikan adalah 30M parameter, dilanjutkan dengan 100M parameter.** Model tersebut sudah cukup untuk melakukan eksperimen ilmiah terhadap berbagai komponen LLM.

# **3. Mengapa training 1 miliar parameter sangat berat?**

Terdapat tiga masalah utama: kapasitas memori, jumlah data, dan waktu komputasi.

## **3.1 Kebutuhan memori**

Misalkan model memiliki:

\\[ N=1.000.000.000 \\]

Setiap parameter menggunakan FP32 sebesar 4 bytes.

\\[ M\_{\text{weights}}=N\times4 \\]

\\[ =1.000.000.000\times4 \\]

\\[ =4.000.000.000\text{ bytes} \\]

\\[ \boxed{M\_{\text{weights}}=4\text{ GB}} \\]

Tetapi itu hanya untuk menyimpan bobot model, belum untuk training.

Ketika melakukan training, diperlukan penyimpanan parameter, gradient, optimizer states, activation, dan temporary computation buffers.

Untuk konfigurasi mixed-precision AdamW konvensional, dokumentasi Hugging Face memberikan estimasi sekitar 18 bytes per parameter, belum termasuk activation memory.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face



### **Estimasi memori training model 1B**

FP32 master weights

4 GB

FP16 weights

2 GB

Gradients

4 GB

Adam first moment

4 GB

Adam second moment

4 GB

Subtotal parameter dan optimizer

# **18 GB**

Belum termasuk activations, attention buffers, dan overhead runtime. Konfigurasi optimizer dan precision lain dapat menghasilkan kebutuhan berbeda.

| Parameter | FP16 weights saja | Estimasi mixed-precision training |
| --------- | ----------------- | --------------------------------- |
| 1M        | 2 MB              | 18 MB + activation                |
| 10M       | 20 MB             | 180 MB + activation               |
| 30M       | 60 MB             | 540 MB + activation               |
| 100M      | 200 MB            | 1.8 GB + activation               |
| 300M      | 600 MB            | 5.4 GB + activation               |
| 1B        | 2 GB              | 18 GB + activation                |
| 3B        | 6 GB              | 54 GB + activation                |
| 7B        | 14 GB             | 126 GB + activation               |

Itulah mengapa inference model 1B relatif ringan, tetapi pretraining model 1B dari nol jauh lebih berat.

Teknik seperti gradient checkpointing, 8-bit optimizer, optimizer offloading, dan distributed training dapat mengurangi kebutuhan memori GPU, tetapi memiliki trade-off masing-masing.

## **3.2 Kebutuhan training dataset**

Salah satu pendekatan estimasi awal berasal dari penelitian Chinchilla Scaling Laws.

\\[ D\approx20N \\]

Dengan:

- \\(D\\) = jumlah training tokens.
- \\(N\\) = jumlah parameter model.

Rasio ini merupakan heuristik compute-optimal berdasarkan kondisi penelitian tertentu, bukan persyaratan minimum universal.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



| Parameter model | Referensi training token 20× |
| --------------- | ---------------------------- |
| 1M              | 20 juta                      |
| 10M             | 200 juta                     |
| 30M             | 600 juta                     |
| 100M            | 2 miliar                     |
| 300M            | 6 miliar                     |
| 1B              | 20 miliar                    |
| 3B              | 60 miliar                    |
| 7B              | 140 miliar                   |

Sebagai perbandingan, SmolLM2-1.7B dilatih menggunakan sekitar **11 triliun token**, jauh lebih banyak daripada heuristik tersebut.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face



Artinya, memiliki model berukuran 1B parameter tidak otomatis membuat kualitas model tersebut mendekati model 1B yang dikembangkan perusahaan besar.

## **3.3 Kebutuhan komputasi**

Estimasi kasar komputasi pretraining dense Transformer:

\\[ \boxed{C\approx6ND} \\]

Misalkan:

\\[ N=1B=10^9 \\]

\\[ D=20B=2\times10^{10} \\]

Maka:

\\[ C=6(10^9)(2\times10^{10}) \\]

\\[ \boxed{C\approx1.2\times10^{20}\text{ FLOPs}} \\]

Jika perangkat mampu mempertahankan throughput komputasi efektif sebesar 10 TFLOPS:

\\[ P=10^{13}\text{ FLOPs/s} \\]

\\[ t=\frac{1.2\times10^{20}}{10^{13}} \\]

\\[ =12.000.000\text{ detik} \\]

\\[ =\frac{12.000.000}{3600} \\]

\\[ \boxed{t\approx3.333\text{ GPU hours}} \\]

Jika kamu memperoleh 30 jam GPU gratis setiap minggu:

\\[ \frac{3333}{30}\approx111.1\text{ minggu} \\]

Atau sekitar 2,1 tahun.

Ini masih estimasi matematis, bukan hasil benchmark GPU tertentu. Throughput nyata dapat lebih tinggi atau lebih rendah dan waktu tersebut belum memasukkan SFT, evaluasi, kegagalan training, serta overhead checkpoint.

## **3.4 Kalkulator kebutuhan training model sendiri**

## **XN-Model Training Compute Calculator**

Jumlah parameter model100M — XN-Mini

Training tokens (miliar)

**2B**

Gunakan referensi 20× parameter

Effective compute throughput

**10 TFLOPS**

Asumsi GPU gratis per minggu

**30 jam**

Estimasi memori per parameter18 bytes — mixed precision AdamW

Training compute

# **1.20e+18**

FLOPs

GPU training time

# **33,33**

jam

Waktu berdasarkan kuota

# **1,11**

minggu

Parameter & optimizer memory

# **1.800**

GB, di luar activation

Training tokens per parameter

**20.00×**

Target biaya sewa GPU

**Rp0**

Rp0 hanya berlaku jika seluruh kebutuhan komputasi dapat ditampung oleh kuota gratis. Tidak ada jaminan ketersediaan GPU, dan biaya listrik serta internet tidak termasuk.

# **4. Di mana mendapatkan GPU gratis?**

Berdasarkan layanan yang dapat diverifikasi, kamu bisa menggunakan kombinasi berikut.

| Platform                                                                  | Fungsi                                 | Biaya                   |
| ------------------------------------------------------------------------- | -------------------------------------- | ----------------------- |
| [Kaggle Notebooks](https://www.kaggle.com/code?utm_source=chatgpt.com)    | GPU pretraining dan SFT                | Rp0 dalam kuota         |
| [Google Colab](https://colab.research.google.com/?utm_source=chatgpt.com) | GPU training dan eksperimen            | Rp0 dalam batas layanan |
| Laptop pribadi                                                            | Coding, debugging, unit testing        | Tanpa sewa              |
| [Hugging Face](https://huggingface.co/?utm_source=chatgpt.com)            | Publikasi model dan dataset            | Free tier               |
| [GitHub](https://github.com/?utm_source=chatgpt.com)                      | Source code dan dokumentasi penelitian | Free tier               |

Kaggle mendokumentasikan akses GPU gratis dengan referensi kuota hingga 30 jam per minggu. Kuota dan tipe GPU dapat berubah. Google Colab juga memberikan akses GPU gratis, tetapi tidak menjamin tipe GPU, durasi sesi, maupun ketersediaan.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.kaggle.com\&sz=32)

Kaggle+2



## **Strategi distributed development tanpa menyewa server**

**Local Development — Lenovo IdeaPad**

Architecture, tokenizer, unit testing, preprocessing, evaluation

**GitHub — X90 Labs**

Source code, experiment configurations, version control

**Kaggle**

GPU training

**Colab**

GPU training

**Checkpoint Storage**

Model weights, optimizer, scheduler, RNG state, data cursor

Resume training pada sesi berikutnya

**Hugging Face Model Hub**

Publish base model, instruction model, LoRA adapters

Kuncinya adalah membangun **resumable training pipeline**, sehingga model tidak harus dilatih ulang dari awal ketika sesi GPU berakhir.

# **5. Full end-to-end system XN-Model From Scratch**

Ini adalah keseluruhan pipeline yang bisa kamu bangun sendiri.

01

**Dataset Engineering**

Collect, clean, filter, deduplicate, split

OUTPUT: Pretraining corpus

02

**Tokenizer Training**

Train BPE tokenizer from scratch

OUTPUT: XN-Tokenizer

03

**Model Architecture**

Embedding, RoPE, Attention, RMSNorm, FFN

OUTPUT: XN Architecture

04

**Weight Initialization**

Random parameter initialization

OUTPUT: Untrained XN-Model

05

**Pretraining**

Causal language modeling, cross-entropy, backpropagation

OUTPUT: XN-Base

06

**Base Model Evaluation**

Perplexity, held-out corpus, generation quality

OUTPUT: Base evaluation report

07

**Instruction Dataset Engineering**

System, user, assistant, chat template

OUTPUT: XN-Instruct Dataset

08

**Supervised Fine-Tuning**

Full parameter instruction tuning

OUTPUT: XN-Instruct

09

**Parameter-Efficient Fine-Tuning**

Own implementation of LoRA, QLoRA, DoRA, IA3

OUTPUT: XN Adapters

10

**Alignment (Optional)**

Preference dataset, DPO

OUTPUT: XN-Aligned

11

**Evaluation & Ablation**

Instruction following, accuracy, latency, memory

OUTPUT: Research benchmark

12

**Quantization**

INT8, INT4, inference optimization

OUTPUT: XN-Quantized

13

**Deployment**

Tokenizer, generation engine, API, chat interface

OUTPUT: XN Runtime

14

**Research Publication**

Paper, model card, dataset card, reproducible results

OUTPUT: X90 Research Release

Seluruh pipeline tersebut dapat dimulai tanpa menggunakan pretrained weights dari Qwen, Llama, Gemma, maupun model lain.

# **6. Phase 1 — Membangun dataset sendiri**

Ada dua dataset yang berbeda dan tidak boleh kamu samakan.

**Pretraining Dataset**

Mempelajari pola bahasa dan pengetahuan.

Machine learning is a branch of artificial intelligence that enables computers to learn from data.

Objective: Next-token prediction

**Instruction Dataset**

Mempelajari cara merespons instruksi.

**User:** What is machine learning?

**Assistant:** Machine learning is a branch of AI...

Objective: Instruction following

## **6.1 Sumber dataset pretraining gratis**

| Dataset           | Kegunaan                               | Link                                                                                        |
| ----------------- | -------------------------------------- | ------------------------------------------------------------------------------------------- |
| TinyStories       | Eksperimen bahasa sederhana            | [Dataset](https://huggingface.co/datasets/roneneldan/TinyStories?utm_source=chatgpt.com)    |
| Wikipedia         | Pengetahuan umum dan bahasa Indonesia  | [Dataset dumps](https://dumps.wikimedia.org/?utm_source=chatgpt.com)                        |
| FineWeb-Edu       | Teks edukasi bahasa Inggris            | [Dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu?utm_source=chatgpt.com) |
| Project Gutenberg | Buku domain publik yang sesuai lisensi | [Website](https://www.gutenberg.org/?utm_source=chatgpt.com)                                |
| Own Corpus        | Dokumentasi dan tulisan sendiri        | Internal X90                                                                                |

Untuk model pertama, jangan langsung mengumpulkan semua dataset tersebut. TinyStories atau corpus domain sempit lebih mudah dikontrol dan dievaluasi.

Periksa lisensi, asal data, kandungan informasi pribadi, duplikasi, dan hak redistribusi setiap dataset sebelum digunakan.

## **6.2 Target dataset penelitian**

| Model         | Pretraining tokens awal | SFT examples awal |
| ------------- | ----------------------- | ----------------- |
| XN-Pico 1M    | 5–20M                   | 500–2.000         |
| XN-Nano 10M   | 20–200M                 | 1.000–5.000       |
| XN-Micro 30M  | 100–600M                | 2.000–10.000      |
| XN-Mini 100M  | 500M–2B                 | 5.000–25.000      |
| XN-Small 300M | 1–6B                    | 10.000–50.000     |
| XN-Base 1B    | 1–20B                   | 20.000–100.000    |

Angka tersebut adalah usulan budget eksperimen, bukan jumlah minimum yang menjamin kualitas model.

# **7. Phase 2 — Membangun tokenizer sendiri**

Kamu dapat mengimplementasikan Byte Pair Encoding dari nol.

Pipeline-nya:

**Raw text corpus**

UTF-8 byte representation

Count adjacent token pair frequencies

Find most frequent pair

Merge pair into new token

Repeat until vocabulary size reached

**XN-Tokenizer**

vocab.json + merges.txt + tokenizer configuration

Special token yang perlu dipersiapkan:

```
<BOS>
<EOS>
<PAD>
<UNK>
<SYSTEM>
<USER>
<ASSISTANT>
<END_OF_TURN>
```

Untuk XN-Model kecil, vocabulary berukuran 4.096–8.192 dapat dijadikan titik awal eksperimen.

Kenapa tidak langsung 100.000 vocabulary?

Karena embedding dan language modeling head sendiri bisa menghabiskan banyak parameter model.

\\[ N\_{\text{embedding}}= V\times d\_{\text{model}} \\]

Misalkan:

\\[ V=100000 \\]

\\[ d\_{\text{model}}=512 \\]

\\[ N\_{\text{embedding}}=100000\times512 \\]

\\[ =51.2M \\]

Embedding saja sudah lebih besar dari target keseluruhan model 30M.

Karena itu, vocabulary size harus menjadi bagian dari desain arsitektur model kecil.

# **8. Phase 3 — Membangun arsitektur XN-Model**

Saya akan menggunakan decoder-only Transformer sebagai baseline arsitektur pertama.

Kamu tidak perlu mengembangkan kernel CUDA, tensor library, atau automatic differentiation engine dari nol. Gunakan PyTorch sebagai computational framework, tetapi implementasikan komponen model sendiri.

## **8.1 Arsitektur utama**

**Input Token IDs**

\\([B,T]\\)

**Token Embedding**

\\([B,T,d\_{model}]\\)

### **XN Decoder Block × L**

RMSNorm

**Q, K, V Projection**

Rotary Positional Embedding

RoPE applied to Q and K

**Causal Multi-Head Attention**

\\(\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V\\)

Output Projection + Residual

RMSNorm

Feed Forward Network

Residual Connection

Final RMSNorm

**LM Head — Weight Tying**

\\([B,T,V]\\)

**Training / Inference**

**Training**

Cross-Entropy Loss

**Inference**

Next-token sampling

## **8.2 Proposed model configuration**

Konfigurasi berikut menggunakan standard multi-head attention, two-layer FFN dengan ekspansi 4×, RMSNorm, dan tied input/output embeddings.

| Configuration      | Nano    | Micro   | Mini    | Base    |
| ------------------ | ------- | ------- | ------- | ------- |
| Vocabulary         | 8.192   | 8.192   | 8.192   | 8.192   |
| Hidden size        | 256     | 512     | 768     | 2.048   |
| Layers             | 8       | 8       | 12      | 20      |
| Attention heads    | 4       | 8       | 12      | 16      |
| Head dimension     | 64      | 64      | 64      | 128     |
| FFN dimension      | 1.024   | 2.048   | 3.072   | 8.192   |
| Context length     | 256     | 512     | 512     | 1.024   |
| Normalization      | RMSNorm | RMSNorm | RMSNorm | RMSNorm |
| Position           | RoPE    | RoPE    | RoPE    | RoPE    |
| Approx. parameters | 8.4M    | 29.4M   | 91.2M   | 1.02B   |

Konfigurasi ini adalah rancangan baseline penelitian, bukan hasil optimasi arsitektur yang sudah dibuktikan melalui training.

## **8.3 Kalkulator parameter arsitektur sendiri**

Untuk Transformer dengan standard MHA, FFN dua linear layer, dan tied embedding, estimasi parameter utamanya:

\\[ N\approx Vd+L(4d^2+2dd\_{\text{ff}}) \\]

Jika:

\\[ d\_{\text{ff}}=4d \\]

Maka:

\\[ \boxed{N\approx Vd+12Ld^2} \\]

## **XN Architecture Builder**

Hidden dimension512

Transformer layers

**8**

Vocabulary size8.192

FFN expansion ratio

**4×**

Weight tying — shared embedding & LM head

Total model parameters

# **29.369M**

29.368.832 parameters

Embedding + LM Head

4.194M (14.3%)

Attention

8.389M (28.6%)

Feed Forward Network

16.777M (57.1%)

Normalization

0.009M (0.0%)

FP16 weight size

## **58.7 MB**

Training memory estimate

## **0.53 GB**

Di luar activation

Estimator menggunakan bias-free MHA, two-layer FFN, dan RMSNorm. Tidak berlaku langsung untuk SwiGLU, GQA, MoE, atau konfigurasi attention lainnya.

Kamu dapat menggunakan kalkulator tersebut untuk mendesain arsitektur baru sebelum mengimplementasikan modelnya.

# **9. Phase 4 — Pretraining base model from scratch**

Pada tahap ini, seluruh bobot model berawal dari random initialization.

```
model = XNModel(config)model.apply(initialize_weights)
```

Tidak ada:

```
model = AutoModelForCausalLM.from_pretrained(...)
```

Dengan demikian, model benar-benar tidak menggunakan pretrained weights eksternal.

## **Training pipeline**

\\[ x=[x_1,x_2,x_3,\ldots,x\_{T-1}] \\]

\\[ y=[x_2,x_3,x_4,\ldots,x_T] \\]

Forward:

\\[ L=f\_\theta(x) \\]

Loss:

\\[ \mathcal L= -\frac{1}{T} \sum\_{t=1}^{T} \log P\_\theta(y_t\mid x\_{\le t}) \\]

Backward:

\\[ g=\nabla\_\theta\mathcal L \\]

Optimizer update:

\\[ \theta\leftarrow \operatorname{AdamW}(\theta,g) \\]

Implementasi training loop dasar:

```
import torchimport torch.nn.functional as Fmodel = XNModel(config).to(device)optimizer = torch.optim.AdamW(    model.parameters(),    lr=3e-4,    betas=(0.9, 0.95),    weight_decay=0.1)for step in range(max_steps):    x, y = get_batch()    x = x.to(device)    y = y.to(device)    # Forward propagation    logits = model(x)    # Causal language modeling loss    loss = F.cross_entropy(        logits.reshape(-1, logits.size(-1)),        y.reshape(-1)    )    optimizer.zero_grad()    # Backpropagation    loss.backward()    # Gradient clipping    torch.nn.utils.clip_grad_norm_(        model.parameters(),
```

Ini adalah skeleton training loop, bukan trainer yang sudah lengkap. Implementasi produksi penelitian masih membutuhkan mixed precision, gradient accumulation, learning rate scheduler, validation, checkpointing, data loading, dan recovery.

## **Hyperparameter awal XN-Micro**

| Hyperparameter            | Starting point       |
| ------------------------- | -------------------- |
| Parameters                | 29.4M                |
| Context length            | 512                  |
| Micro batch size          | 8                    |
| Gradient accumulation     | 8                    |
| Effective batch           | 64 sequences         |
| Tokens per optimizer step | 32.768               |
| Optimizer                 | AdamW                |
| Peak learning rate        | 3e-4                 |
| Weight decay              | 0.1                  |
| Gradient clipping         | 1.0                  |
| Warmup                    | 2% training steps    |
| Scheduler                 | Cosine decay         |
| Precision                 | FP16/BF16 sesuai GPU |

Misalkan kamu menargetkan 300 juta training tokens.

\\[ \text{Training steps} = \frac{300.000.000}{32.768} \\]

\\[ \boxed{\text{Training steps}\approx9156} \\]

Setelah pretraining selesai, kamu menghasilkan:

```
XN-Micro-Base-v0.1
```

Model ini memiliki bobot yang kamu latih sendiri, tetapi belum tentu bisa mengikuti instruksi pengguna dengan baik.

# **10. Phase 5 — Supervised Fine-Tuning (SFT)**

Base model biasanya berperilaku sebagai text completion model.

Misalkan prompt:

```
Apa itu machine learning?
```

Base model mungkin melanjutkan teks dengan pertanyaan lain, paragraf yang tidak relevan, atau bahkan mengulang pertanyaan tersebut.

Hal ini terjadi karena pretraining mengajarkan next-token prediction, bukan secara khusus perilaku asisten.

SFT mengajarkan struktur interaksi.

## **Instruction dataset**

```
{
  "messages": [
    {
      "role": "system",
      "content": "You are XN, a helpful assistant."
    },
    {
      "role": "user",
      "content": "What is machine learning?"
    },
    {
      "role": "assistant",
      "content": "Machine learning is a branch of AI that learns patterns from data."
    }
  ]
}
```

Kemudian data diubah menggunakan chat template:

```
<BOS>
<SYSTEM>
You are XN, a helpful assistant.
<END_OF_TURN>
<USER>
What is machine learning?
<END_OF_TURN>
<ASSISTANT>
Machine learning is a branch of AI that
learns patterns from data.
<END_OF_TURN>
<EOS>
```

## **Assistant-only loss masking**

### **Bagian token yang digunakan untuk menghitung loss**

**System**

LOSS MASKED

You are XN, a helpful assistant.

Label: -100 (ignore index)

**User**

LOSS MASKED

What is machine learning?

Label: -100 (ignore index)

**Assistant**

LOSS ACTIVE

Machine learning is a branch of AI...

Label: Target token IDs

**End of turn**

LOSS ACTIVE

\<END_OF_TURN>

Label: Target token IDs

Model tetap membaca konteks System dan User, tetapi loss dapat dibatasi pada token Assistant dan token penghenti jawabannya.

Sumber dataset SFT yang dapat dipelajari adalah [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk?utm_source=chatgpt.com) dan [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk?utm_source=chatgpt.com).&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face+1



Untuk model 30M, lebih baik memulai dengan subset instruksi sederhana yang sesuai dengan kemampuan base model, bukan langsung dataset reasoning kompleks.

Output:

```
XN-Micro-Instruct-v0.1
```

# **11. Phase 6 — Implementasi LoRA sendiri**

Setelah memiliki instruction model, kamu bisa mengembangkan LoRA untuk melakukan adaptasi ke domain tertentu.

Perlu dibedakan bahwa **SFT adalah tujuan atau proses training, sedangkan LoRA adalah metode parameter-efficient fine-tuning**.

Artinya, SFT juga bisa dilakukan menggunakan LoRA.

**XN-Micro-Base**

Pretrained from random initialization

**Full SFT**

Train all parameters

**XN-Instruct-Full**

**LoRA SFT**

Train adapter parameters

**XN-Instruct-LoRA**

**Comparative Evaluation**

**Further domain adaptation**

Mathematics, programming, Indonesian, scientific text

Dengan desain penelitian seperti ini, kamu tidak hanya membangun model, tetapi juga memperoleh eksperimen pembanding yang dapat dianalisis secara ilmiah.

## **Implementasi LoRA from scratch**

```
import mathimport torchimport torch.nn as nnclass LoRALinear(nn.Module):    def __init__(        self,        base_layer,        rank=8,        alpha=16    ):        super().__init__()        self.base = base_layer        self.rank = rank        self.scaling = alpha / rank        # Freeze original weights        for p in self.base.parameters():            p.requires_grad = False        in_dim = base_layer.in_features        out_dim = base_layer.out_features        self.A = nn.Parameter(            base_layer.weight.new_empty(                rank, in_dim            )        )        self.B = nn.Parameter(            base_layer.weight.new_zeros(                out_dim, rank            )
```

Persamaan matematisnya:

\\[ y=Wx+\frac{\alpha}{r}BAx \\]

Bobot \\(W\\) dibekukan. Hanya \\(A\\) dan \\(B\\) yang dilatih.

Misalkan original weight:

\\[ W\in\mathbb{R}^{512\times512} \\]

\\[ N_W=512\times512=262144 \\]

Dengan rank 8:

\\[ A\in\mathbb{R}^{8\times512} \\]

\\[ B\in\mathbb{R}^{512\times8} \\]

Jumlah parameter trainable:

\\[ N\_{\text{LoRA}}=(8\times512)+(512\times8) \\]

\\[ \boxed{N\_{\text{LoRA}}=8192} \\]

Untuk Q dan V projection pada 8 Transformer layers:

\\[ N\_{\text{adapter}}= 8192\times2\times8 \\]

\\[ \boxed{N\_{\text{adapter}}=131072} \\]

### **Full SFT vs LoRA pada XN-Micro**

Asumsi: 29.4M base parameters, rank 8, target Q dan V.

**Full SFT**

**29.4M**

Seluruh parameter model dilatih

**LoRA SFT**

**131.072**

Hanya sekitar 0,45% dari jumlah parameter base model

Pengurangan jumlah parameter yang dilatih

# **99,55%**

Penurunan trainable parameters tidak berarti total komputasi atau penggunaan memori turun dengan persentase yang sama, karena base model tetap diperlukan dalam forward propagation dan propagasi gradien tertentu.

# **12. Phase 7 — Penelitian yang bisa kamu lakukan**

Ini yang membuat XN-Model berbeda dari sekadar proyek tutorial.

Setelah baseline model berjalan, kamu dapat menjadikan setiap komponen Transformer sebagai research variable.

| Experiment | Baseline             | Alternative            |
| ---------- | -------------------- | ---------------------- |
| EXP-001    | Sinusoidal PE        | RoPE                   |
| EXP-002    | Learned position     | RoPE                   |
| EXP-003    | LayerNorm            | RMSNorm                |
| EXP-004    | ReLU                 | GELU                   |
| EXP-005    | GELU FFN             | SwiGLU                 |
| EXP-006    | MHA                  | GQA                    |
| EXP-007    | Standard attention   | Linear attention       |
| EXP-008    | Standard embedding   | Factorized embedding   |
| EXP-009    | Untied embedding     | Weight tying           |
| EXP-010    | Full SFT             | LoRA                   |
| EXP-011    | LoRA                 | DoRA                   |
| EXP-012    | LoRA                 | IA3                    |
| EXP-013    | LoRA                 | QLoRA                  |
| EXP-014    | Random corpus        | Curated corpus         |
| EXP-015    | General corpus       | Domain-specific corpus |
| EXP-016    | Standard Transformer | XN novel architecture  |

Untuk penelitian yang valid, setiap eksperimen perlu menggunakan kondisi pembanding yang terkontrol, misalnya compute budget, token budget, dataset split, dan random seed.

Metrik yang dapat diukur:

- **Language modeling:** validation loss, perplexity, bits per byte.
- **Instruction following:** instruction success rate, exact match, format adherence.
- **Computational efficiency:** tokens/second, peak VRAM, FLOPs, GPU hours.
- **Adaptation efficiency:** trainable parameters, checkpoint size, performance gain.
- **Reliability:** hallucination rate pada benchmark terdefinisi, robustness, catastrophic forgetting.

Dari sini kamu bisa mengembangkan research question seperti:

> Can a compute-constrained small language model achieve improved instruction-following efficiency through architectural optimization and parameter-efficient adaptation?

Novelty tidak cukup hanya dengan menggabungkan beberapa teknik. Kamu harus menunjukkan melalui eksperimen bahwa perubahan yang diusulkan memberikan manfaat yang terukur dibandingkan baseline.

# **13. Struktur repository X90 Research Labs**

Saya akan membangun repository dengan struktur yang mendukung penelitian jangka panjang, bukan hanya satu notebook.

```
XN-Model/
│
├── configs/
│   ├── xn-pico.yaml
│   ├── xn-nano.yaml
│   ├── xn-micro.yaml
│   ├── xn-mini.yaml
│   └── xn-base.yaml
│
├── xn/
│   ├── tokenizer/
│   │   ├── bpe.py
│   │   ├── encoder.py
│   │   └── decoder.py
│   │
│   ├── model/
│   │   ├── embeddings.py
│   │   ├── positional.py
│   │   ├── rope.py
│   │   ├── attention.py
│   │   ├── normalization.py
│   │   ├── feedforward.py
│   │   ├── transformer.py
│   │   └── lm_head.py
│   │
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── deduplication.py
│   │   ├── tokenization.py
│   │   ├── dataloader.py
│   │   └── chat_template.py
│   │
│   ├── training/
│   │   ├── pretrain.py
│   │   ├── sft.py
│   │   ├── optimizer.py
│   │   ├── scheduler.py
│   │   └── checkpoint.py
│   │
│   ├── peft/
│   │   ├── lora.py
│   │   ├── qlora.py
│   │   ├── dora.py
│   │   └── ia3.py
│   │
│   ├── inference/
│   │   ├── generate.py
│   │   ├── sampling.py
│   │   ├── kv_cache.py
│   │   └── quantization.py
│   │
│   └── evaluation/
│       ├── perplexity.py
│       ├── instruction.py
│       ├── efficiency.py
│       └── benchmark.py
│
├── experiments/
│   ├── EXP-001/
│   ├── EXP-002/
│   └── EXP-003/
│
├── notebooks/
│   ├── kaggle_pretrain.ipynb
│   ├── colab_pretrain.ipynb
│   ├── instruction_tuning.ipynb
│   └── evaluation.ipynb
│
├── tests/
├── scripts/
├── research/
│   ├── hypotheses/
│   ├── experiment_logs/
│   ├── results/
│   └── papers/
│
├── MODEL_CARD.md
├── DATASET_CARD.md
├── LICENSE
├── README.md
└── pyproject.toml
```

Semua model menggunakan satu framework penelitian yang sama. Kamu tinggal mengubah konfigurasi, bukan membangun ulang keseluruhan sistem setiap kali meningkatkan ukuran model.

# **14. Roadmap penelitian selama dua tahun**

Sesuai targetmu membangun X90 Research Labs dan XN-Model sebelum melanjutkan pendidikan master, saya akan membaginya sebagai berikut.

Bulan 1–2

**Mathematical & Implementation Foundation**

Tokenizer, embeddings, attention, FFN, backpropagation, complete decoder-only Transformer.

TARGET: XN-Pico 1M

Bulan 3–4

**First Complete Language Model**

Dataset engineering, pretraining, SFT, generation, checkpoint recovery.

TARGET: XN-Nano 10M Base & Instruct

Bulan 5–6

**Instruction Model Research**

Full SFT, own LoRA implementation, instruction benchmarks.

TARGET: XN-Micro 30M

Bulan 7–9

**Efficient Language Modeling**

RoPE, RMSNorm, GQA, SwiGLU, quantization, architecture ablation.

TARGET: XN-Mini 100M

Bulan 10–12

**First Research Manuscript**

Controlled experiments, reproducibility, statistical analysis, technical writing.

TARGET: Research Paper 01

Bulan 13–15

**Architecture Innovation**

Develop and test your own architecture hypothesis against strong baselines.

TARGET: XN Experimental Architecture

Bulan 16–18

**Scaling Research**

Scaling laws, data efficiency, larger parameter experiments if compute is available.

TARGET: XN-Small 300M

Bulan 19–21

**Advanced Model Adaptation**

LoRA variants, efficient alignment, self-improvement experiments with external evaluation.

TARGET: Research Paper 02

Bulan 22–24

**Billion-Parameter Research**

1B model pilot if sufficient compute has been secured, consolidate releases and research findings.

TARGET: XN-Base 1B experimental milestone

Roadmap ini merupakan target penelitian yang diusulkan, bukan jaminan seluruh milestone dapat tercapai dengan kuota GPU gratis.

# **15. Target pertama: XN-Micro-30M**

Daripada langsung membuat model 1B, saya akan menjadikan spesifikasi berikut sebagai milestone pertama yang cukup serius.

X90 RESEARCH LABS

# **XN-Micro**

Compute-constrained instruction language model trained from scratch.

Model parameters

# **29.4M**

Initial token budget

# **300M**

Context length

# **512**

Vocabulary

# **8,192**

Transformer layers

# **8**

GPU rental budget target

# **Rp0**

**Planned releases**

XN-Tokenizer-v0.1

XN-Micro-Base-v0.1

XN-Micro-Instruct-v0.1

XN-Micro-Instruct-LoRA-v0.1

XN-Micro-INT8-v0.1

XN-Micro-Research-Benchmark-v0.1

## **Research deliverable checklist**

**XN-Micro Research Progress**

0/18

Implement BPE tokenizer from scratch

Implement decoder-only Transformer from scratch

Implement causal multi-head attention

Implement RoPE, RMSNorm, dan FFN

Implement language modeling head

Implement pretraining pipeline

Implement resumable checkpoint system

Train base model dari random initialization

Evaluate base model pada held-out dataset

Build instruction dataset

Perform full supervised fine-tuning

Implement LoRA from scratch

Perform LoRA-based SFT

Compare full SFT vs LoRA

Implement text generation engine

Publish source code and model weights

Document experiments and limitations

Write research manuscript

&#x20;Copy research checklist

# **16. Apakah proyek kecil seperti ini cukup bernilai untuk penelitian akademik?**

Ya, selama kontribusi penelitiannya jelas.

Kamu tidak harus bersaing dengan OpenAI, Google DeepMind, Meta, atau Anthropic dalam jumlah parameter model.

Kamu dapat bersaing dalam pertanyaan penelitian yang lebih spesifik:

| Perusahaan besar                 | Penelitian independen X90             |
| -------------------------------- | ------------------------------------- |
| Maximum model capability         | Compute-efficient capability          |
| Trillions of training tokens     | Data efficiency                       |
| Thousands of GPUs                | Single-GPU optimization               |
| Large-scale general intelligence | Specialized intelligence              |
| Massive infrastructure           | Resource-constrained architecture     |
| Expensive experimentation        | Reproducible low-cost experimentation |

Justru keterbatasan komputasi dapat kamu jadikan batasan dan fokus penelitian.

Misalnya, judul paper potensial:

**XN-Model: An Empirical Study of Compute-Constrained Instruction Language Models Trained from Scratch**

Atau:

**Towards Resource-Efficient Small Language Models: A Controlled Evaluation of Architectural Design and Parameter-Efficient Instruction Tuning**

Kamu dapat mendokumentasikan hasilnya melalui GitHub, Hugging Face, dan preprint apabila sudah memenuhi kualitas penelitian serta ketentuan platform.

Tidak perlu mengklaim telah menemukan arsitektur baru sebelum hasil eksperimen membuktikannya.

**Kesimpulan saya:** kamu sangat mungkin membangun seluruh lifecycle LLM sendiri, dari random weights hingga instruction model dan LoRA, dengan target biaya sewa GPU Rp0. Untuk model 1B parameter, hambatan terbesarnya bukan kemampuan coding, melainkan akses komputasi dan data training.

Mulailah dari model 1M untuk membuktikan keseluruhan pipeline. Setelah itu 10M, 30M, 100M, 300M, dan akhirnya 1B ketika sumber daya memungkinkan.

Apabila kamu berhasil membangun tokenizer, Transformer, pretraining engine, SFT engine, LoRA, inference engine, dan evaluation framework sendiri, kamu sudah memiliki fondasi untuk melakukan penelitian arsitektur LLM secara independen.

**Jangan jadikan jumlah parameter sebagai ukuran utama keberhasilan XN-Model. Jadikan kemampuan merancang, melatih, memahami, mengevaluasi, dan meningkatkan model secara ilmiah sebagai ukuran keberhasilannya.**
