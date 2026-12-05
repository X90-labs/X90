# **X90-RL-Lab — Reinforcement Learning & Autonomous Intelligence Research Master Plan**

> Building intelligent agents that learn through interaction, experience, experimentation, cooperation, and competition.

**Research organization:** X90 Research Labs\
**Project:** X90-RL-Lab\
**Development approach:** From scratch, mathematics-first, experiment-driven\
**Infrastructure:** Local CPU, open-source technology\
**Core budget:** Rp0 untuk software, dataset, dan cloud computing berbayar\
**Long-term direction:** Reinforcement Learning → Deep RL → Multi-Agent RL → Self-Improving Agents → Agent Swarm.

Saya akan mengembangkan roadmap enam game dari dokumen yang kamu kirim menjadi satu platform penelitian terintegrasi, bukan sekadar kumpulan game AI.&#x20;

Pasted text(20261203-170544).txt



Targetnya adalah agar kamu memahami bagaimana intelligence terbentuk melalui proses pembelajaran dan interaksi dengan lingkungan, mulai dari algoritma matematis sederhana hingga sistem yang memiliki banyak agent.

# **PART I — Research vision & objectives**

## **1. Ultimate research goal**

Membangun sebuah experimental research platform yang memungkinkan kamu:

- Membangun game environment dari scratch.
- Mengimplementasikan algoritma Reinforcement Learning sendiri.
- Memahami setiap komponen matematis algoritma pembelajaran.
- Melatih neural network melalui pengalaman agent.
- Mengembangkan autonomous decision-making system.
- Membandingkan efektivitas berbagai learning algorithm.
- Mengembangkan agent yang memiliki memory.
- Meneliti komunikasi, kompetisi, dan kerja sama antaragent.
- Meneliti emergent behavior.
- Melakukan eksperimen continual learning dan self-improvement.
- Mengembangkan modifikasi algoritma atau arsitektur sendiri.
- Menghasilkan penelitian yang reproducible dan berpotensi dipublikasikan.

## **2. Research evolution**

01

**Mathematical Intelligence**

Probability, MDP, Bellman Equation, Dynamic Programming

02

**Tabular Reinforcement Learning**

Q-Learning, SARSA, Monte Carlo, Temporal Difference

03

**Deep Reinforcement Learning**

Neural Network, DQN, Replay Buffer, Gradient Descent

04

**Policy Intelligence**

Policy Gradient, Actor-Critic, PPO

05

**Autonomous Control**

Continuous Actions, SAC, TD3

06

**Predictive Intelligence**

Model-Based RL, Planning, World Models

07

**Collective Intelligence**

Multi-Agent RL, Cooperation, Competition

08

**Adaptive Intelligence**

Memory, Continual Learning, Self-Play

09

**Emergent Intelligence**

Communication, Collective Behavior, Agent Swarm

10

**Original Research**

Novel Hypothesis, Architecture, Experiments, Research Paper

Ini akan menjadi salah satu jalur penelitian X90 Research Labs yang nantinya dapat berhubungan dengan penelitian XN-Model. Namun, RL untuk game dan reinforcement learning untuk LLM memiliki perbedaan environment, action space, reward, serta tujuan pembelajaran.

## **3. Development timeline**

Saya menyarankan memperluas roadmap awal 12 minggu menjadi 52 minggu agar kamu mempunyai cukup ruang untuk memahami matematika, melakukan debugging, membaca paper, dan menjalankan eksperimen secara serius.

Foundation & core implementation

# **24 minggu**

Advanced research

# **28 minggu**

Total learning target

# **52 minggu**

Paid infrastructure target

# **Rp0**

Mathematical foundation

4 minggu

Tabular RL & GridWorld

4 minggu

Deep RL & Snake

6 minggu

Policy optimization

6 minggu

Flappy Bird benchmark

4 minggu

Continuous control

6 minggu

Model-based RL

4 minggu

Multi-agent RL

8 minggu

Adaptive intelligence

6 minggu

Research & publication

4 minggu

Dengan alokasi 2 jam per hari selama 6 hari setiap minggu, total alokasi belajar dan penelitian adalah sekitar **624 jam dalam satu tahun**. Ini merupakan asumsi perencanaan yang dapat disesuaikan dengan aktivitas kuliahmu, bukan estimasi waktu training komputer.

# **PART II — Architecture & engineering design**

## **4. Prinsip pembangunan X90-RL-Lab**

Sebelum membangun algoritma, kamu harus memisahkan sistem menjadi beberapa komponen yang independen.

Tujuannya agar satu algoritma dapat digunakan pada berbagai environment tanpa harus menulis ulang seluruh sistem.

**X90-RL-Lab Research Interface**

Experiment configuration · CLI · Dashboard

**Experiment Orchestrator**

Training · Evaluation · Benchmark · Seed management

**Environment Engine**

GridWorld

Snake

CartPole

Flappy Bird

Racing

Artificial Life

**Learning Engine**

Tabular RL

Deep Q-Network

Policy Gradient

PPO

SAC / TD3

Multi-Agent RL

**Core Infrastructure**

Observation processing

Action selection

Reward calculation

Replay buffer

Neural networks

Gradient optimization

Checkpoint management

Metrics & logging

Research data

CSV / SQLite

Model storage

Checkpoints

Visualization

TensorBoard

### **4.1 Engineering principles**

| Prinsip                   | Implementasi                                               |
| ------------------------- | ---------------------------------------------------------- |
| Environment independence  | Game tidak bergantung pada algoritma RL tertentu           |
| Algorithm independence    | Algoritma dapat digunakan pada environment yang kompatibel |
| Headless training         | Game dapat berjalan tanpa rendering                        |
| Reproducibility           | Random seed, konfigurasi, dan versi kode dicatat           |
| Mathematical transparency | Rumus algoritma dapat ditelusuri ke implementasinya        |
| Experiment isolation      | Satu eksperimen mengubah variabel yang sedang diuji        |
| Modular architecture      | Komponen dapat diganti secara independen                   |
| CPU-first                 | Eksperimen pertama tidak membutuhkan GPU                   |
| Test-driven development   | Environment dan algoritma memiliki unit test               |
| Research-first            | Setiap pengembangan mempunyai pertanyaan yang dapat diuji  |

### **4.2 Definisi from scratch**

From scratch dalam project ini berarti kamu mengimplementasikan sendiri game mechanics, reward system, Bellman update, Q-Learning, SARSA, experience replay, DQN training, policy gradient, PPO objective, dan mekanisme pembelajaran multi-agent.

Namun, kamu tetap dapat menggunakan NumPy untuk operasi matriks, PyTorch untuk tensor dan automatic differentiation, serta Pygame untuk rendering.

Tidak perlu membuat ulang seluruh PyTorch terlebih dahulu. Fokus penelitianmu adalah learning algorithm dan intelligence system.

## **5. Technology stack**

| Layer                 | Technology  | Fungsi                             |
| --------------------- | ----------- | ---------------------------------- |
| Programming           | Python      | Bahasa utama                       |
| Numerical computing   | NumPy       | Matriks dan algoritma matematis    |
| Deep learning         | PyTorch CPU | Neural network dan backpropagation |
| Game rendering        | Pygame      | Visualisasi environment            |
| Single-agent standard | Gymnasium   | Environment API                    |
| Multi-agent standard  | PettingZoo  | Multi-agent environment API        |
| Configuration         | YAML        | Experiment configuration           |
| Statistics            | SciPy       | Analisis hasil eksperimen          |
| Visualization         | Matplotlib  | Research plots                     |
| Monitoring            | TensorBoard | Training metrics                   |
| Data processing       | Pandas      | Analisis experiment log            |
| Storage               | CSV, SQLite | Experiment results                 |
| Testing               | Pytest      | Unit dan integration testing       |
| Code quality          | Ruff        | Linting dan formatting             |
| Version control       | Git, GitHub | Research repository                |
| Research notebook     | Jupyter     | Mathematical exploration           |
| Paper writing         | LaTeX       | Research manuscript                |
| Optional dashboard    | Streamlit   | Experiment explorer                |

Seluruh software inti tersebut dapat digunakan tanpa biaya lisensi berbayar.

## **6. Repository structure**

```
x90-rl-lab/
│
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── Makefile
│
├── configs/
│   ├── environments/
│   ├── algorithms/
│   ├── experiments/
│   └── benchmarks/
│
├── src/
│   └── x90rl/
│       │
│       ├── core/
│       │   ├── environment.py
│       │   ├── agent.py
│       │   ├── policy.py
│       │   ├── transition.py
│       │   ├── trainer.py
│       │   ├── evaluator.py
│       │   ├── metrics.py
│       │   └── seeding.py
│       │
│       ├── environments/
│       │   ├── gridworld/
│       │   ├── snake/
│       │   ├── cartpole/
│       │   ├── flappy_bird/
│       │   ├── racing/
│       │   └── artificial_life/
│       │
│       ├── algorithms/
│       │   ├── dynamic_programming/
│       │   ├── monte_carlo/
│       │   ├── temporal_difference/
│       │   ├── q_learning/
│       │   ├── sarsa/
│       │   ├── dqn/
│       │   ├── double_dqn/
│       │   ├── dueling_dqn/
│       │   ├── reinforce/
│       │   ├── actor_critic/
│       │   ├── ppo/
│       │   ├── sac/
│       │   ├── td3/
│       │   ├── dyna_q/
│       │   └── multi_agent/
│       │
│       ├── networks/
│       │   ├── mlp.py
│       │   ├── cnn.py
│       │   ├── recurrent.py
│       │   ├── actor.py
│       │   ├── critic.py
│       │   └── attention.py
│       │
│       ├── memory/
│       │   ├── replay_buffer.py
│       │   ├── prioritized_replay.py
│       │   └── rollout_buffer.py
│       │
│       ├── training/
│       │   ├── losses.py
│       │   ├── optimization.py
│       │   ├── gradient_clipping.py
│       │   ├── exploration.py
│       │   └── checkpoint.py
│       │
│       ├── evaluation/
│       ├── visualization/
│       └── utils/
│
├── experiments/
│   ├── exp001_bandit/
│   ├── exp002_q_learning/
│   ├── exp003_sarsa/
│   ├── exp004_snake_dqn/
│   ├── exp005_gradient_clipping/
│   ├── exp006_reward_shaping/
│   ├── exp007_policy_gradient/
│   ├── exp008_ppo/
│   ├── exp009_continuous_control/
│   ├── exp010_model_based_rl/
│   └── exp011_multi_agent/
│
├── notebooks/
├── scripts/
├── benchmarks/
├── tests/
├── runs/
├── checkpoints/
├── research/
│   ├── literature_review/
│   ├── mathematical_derivations/
│   ├── hypotheses/
│   ├── experiment_reports/
│   └── papers/
│
└── docs/
```

Struktur tersebut merupakan target akhir repository. Jangan membuat seluruh folder dan abstraksi sekaligus. Bangun hanya komponen yang diperlukan pada setiap phase.

## **7. Standard interface**

### **Environment contract**

Seluruh game single-agent menggunakan kontrak yang konsisten.

```
class Environment:    def reset(self, *, seed=None):        raise NotImplementedError    def step(self, action):        raise NotImplementedError    def render(self):        raise NotImplementedError    def close(self):        pass
```

Setiap `step()` akan mengembalikan:

```
observation, reward, terminated, truncated, info
```

Perbedaan `terminated` dan `truncated` sangat penting dalam Reinforcement Learning. Agent yang mati merupakan contoh termination, sedangkan episode yang dihentikan karena batas waktu eksternal merupakan truncation. Keduanya tidak selalu diperlakukan sama dalam perhitungan target pembelajaran.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



### **Agent contract**

```
class Agent:    def select_action(self, observation):        raise NotImplementedError    def observe(self, transition):        pass    def learn(self):        raise NotImplementedError    def save(self, path):        raise NotImplementedError    def load(self, path):        raise NotImplementedError
```

Ini adalah rancangan interface awal. Untuk algoritma on-policy seperti PPO, agent juga perlu menyimpan log probability, value estimate, dan rollout. Untuk algoritma off-policy seperti DQN, kamu memerlukan replay buffer.

# **PART III — Mathematical foundation**

# **PHASE 1 — Reinforcement Learning from mathematical foundations**

**Timeline: Minggu 1–4**

Jangan langsung mempelajari PPO atau DQN. Kamu harus memahami terlebih dahulu apa sebenarnya yang dipelajari agent.

## **8. Reinforcement Learning fundamentals**

Dalam supervised learning:

\\[ (x,y)\rightarrow\text{Model}\rightarrow\hat y \\]

Model belajar dari input dan target yang tersedia.

Dalam reinforcement learning:

\\[ s_t\rightarrow a_t\rightarrow(r_t,s\_{t+1}) \\]

Agent belajar dari konsekuensi tindakan yang dilakukannya.

## **9. Mathematical syllabus**

| Materi                  | Konsep yang harus dikuasai                  |
| ----------------------- | ------------------------------------------- |
| Linear algebra          | Vector, tensor, matrix multiplication, norm |
| Probability             | Conditional probability, distributions      |
| Statistics              | Mean, variance, confidence interval         |
| Calculus                | Partial derivative, chain rule, gradient    |
| Optimization            | SGD, Adam, gradient clipping                |
| Markov process          | State transition dan Markov property        |
| Markov reward process   | Transition dan reward                       |
| Markov decision process | State, action, reward, transition, discount |
| Return                  | Cumulative discounted reward                |
| Policy                  | Deterministic dan stochastic policy         |
| Value function          | State value dan action value                |
| Bellman equation        | Recursive value estimation                  |
| Dynamic programming     | Policy iteration, value iteration           |
| Exploration             | Epsilon-greedy, UCB                         |
| Temporal difference     | Bootstrapping, TD error                     |

### **9.1 Markov Decision Process**

Formalisasi environment:

\\[ \mathcal M=(S,A,P,R,\gamma) \\]

| Simbol       | Definisi                   |
| ------------ | -------------------------- |
| \\(S\\)      | Seluruh kemungkinan state  |
| \\(A\\)      | Seluruh kemungkinan action |
| \\(P\\)      | Transition probability     |
| \\(R\\)      | Reward function            |
| \\(\gamma\\) | Discount factor            |

### **9.2 Expected return**

\\[ G_t=\sum\_{k=0}^{\infty}\gamma^k r\_{t+k+1} \\]

Tujuan agent adalah mencari policy yang memaksimalkan expected return, bukan sekadar reward pada satu langkah.

### **9.3 Value function**

\\[ V^\pi(s)=\mathbb E\_\pi[G_t\mid S_t=s] \\]

### **9.4 Action-value function**

\\[ Q^\pi(s,a)= \mathbb E\_\pi[G_t\mid S_t=s,A_t=a] \\]

### **9.5 Bellman optimality equation**

\\[ Q^\*(s,a)= \mathbb E\left[ r\_{t+1}+\gamma\max\_{a'}Q^\*(s',a') \mid s,a \right] \\]

Persamaan ini akan menjadi salah satu fondasi algoritma Q-Learning dan Deep Q-Network yang kamu bangun nanti.

## **10. Mini project sebelum membuat game: Multi-Armed Bandit**

Sebelum GridWorld, buat simulasi lima mesin virtual dengan probabilitas reward berbeda.

### **Interactive Multi-Armed Bandit**

Pilih mesin untuk memperoleh reward. Masing-masing mesin memiliki probabilitas keberhasilan tetap yang tidak ditampilkan.

**Machine A**

0 percobaan · Estimated value: —

Try

**Machine B**

0 percobaan · Estimated value: —

Try

**Machine C**

0 percobaan · Estimated value: —

Try

**Machine D**

0 percobaan · Estimated value: —

Try

**Machine E**

0 percobaan · Estimated value: —

Try

Total actions

# **0**

Total reward

# **0**

Reset experiment

Kamu harus membuat agent yang mampu menemukan mesin dengan expected reward terbaik tanpa mengetahui probabilitas aslinya.

Algoritma yang diimplementasikan: random policy, greedy policy, epsilon-greedy, UCB, dan Thompson sampling sebagai tambahan.

Rumus incremental action-value estimation:

\\[ Q\_{n+1}=Q_n+\frac{1}{n}(r_n-Q_n) \\]

**Research question:** Bagaimana exploration rate memengaruhi cumulative reward dan cumulative regret?

## **11. Weekly plan Phase 1**

| Minggu | Pembelajaran                 | Implementasi                         |
| ------ | ---------------------------- | ------------------------------------ |
| 1      | Probability, expected value  | Probability simulator                |
| 2      | Exploration vs exploitation  | Multi-Armed Bandit                   |
| 3      | Markov process, MDP          | State transition simulator           |
| 4      | Return, Bellman equation, DP | Value iteration dan policy iteration |

**Completion gate:** Kamu mampu menjelaskan Bellman equation, menghitung return secara manual, dan mengimplementasikan bandit serta value iteration menggunakan NumPy tanpa library RL.

# **PART IV — Game environment development**

# **PHASE 2 — GridWorld Intelligence**

**Timeline: Minggu 5–8**

## **12. Game 01: X90 Maze**

Tujuan utama game ini adalah memahami bagaimana agent belajar melalui Q-table, sebelum menggunakan neural network.

Contoh environment GridWorld 8 × 8 dengan rintangan, jebakan, dan goal.

### **12.1 Environment specification**

| Komponen    | Konfigurasi awal              |
| ----------- | ----------------------------- |
| Map size    | 5×5, kemudian 8×8 dan 16×16   |
| Agent       | 1                             |
| State       | Posisi agent pada grid        |
| Action      | Up, down, left, right         |
| Reward      | Goal +10, trap -10, step -0.1 |
| Termination | Goal atau trap                |
| Truncation  | Maksimal 200 steps            |
| Rendering   | Pygame                        |
| Training    | Headless CPU                  |

Untuk map 8×8, ruang state awal memiliki 64 posisi dan empat tindakan.

\\[ Q\in\mathbb R^{64\times4} \\]

Total kapasitas Q-table:

\\[ 64\times4=256 \\]

Belum perlu neural network, backpropagation, ataupun optimizer Adam.

### **12.2 Algoritma pertama: Q-Learning**

\\[ Q(s_t,a_t)\leftarrow Q(s_t,a_t) +\alpha\left[ r_t+\gamma\max\_{a'}Q(s\_{t+1},a') -Q(s_t,a_t) \right] \\]

Untuk state terminal, bootstrap dari state berikutnya harus bernilai nol.

Implementasi utama:

```
bootstrap = 0.0 if terminated else np.max(Q[next_state])td_target = reward + gamma * bootstraptd_error = td_target - Q[state, action]Q[state, action] += alpha * td_error
```

### **12.3 Training simulation**

### **Q-Learning Update Simulator**

Current Q-value

**2.0**



Reward

**1**



Maximum next Q-value

**5.0**



Learning rate (α)

**0.10**



Discount factor (γ)

**0.90**



TD target

# **5.500**

TD error

# **3.500**

Old Q-value

# **2.000**

Updated Q-value

# **2.350**

\\[ Q\_{new}=2+0.10\left(1+0.90(5)-(2)\right) \\]

Simulasi satu update untuk transition non-terminal.Reset

### **12.4 Experiment plan**

| ID    | Eksperimen              | Variabel                    |
| ----- | ----------------------- | --------------------------- |
| GW-01 | Random agent baseline   | Tanpa pembelajaran          |
| GW-02 | Q-Learning              | Learning enabled            |
| GW-03 | SARSA vs Q-Learning     | Learning algorithm          |
| GW-04 | Exploration rate        | 0.01, 0.1, 0.3              |
| GW-05 | Discount factor         | 0.5, 0.9, 0.99              |
| GW-06 | Learning rate           | 0.01, 0.1, 0.5              |
| GW-07 | Reward design           | Sparse vs dense reward      |
| GW-08 | Environment uncertainty | Deterministic vs stochastic |
| GW-09 | Environment adaptation  | Obstacle berubah            |
| GW-10 | Map generalization      | Map baru                    |

Untuk GW-10, tabular Q-Learning kemungkinan tidak langsung mampu melakukan generalisasi ke map baru karena representasi state-nya terbatas. Keterbatasan ini justru menjadi alasan untuk mempelajari function approximation.

### **12.5 Completion criteria**

Target awal pada fixed map yang dapat diselesaikan:

- Environment lulus unit test.
- Random agent tersedia sebagai baseline.
- Q-Learning dan SARSA berhasil dilatih.
- Success rate target minimal 95% pada evaluasi fixed map.
- Jalur agent mendekati shortest path yang dihitung dengan BFS.
- Q-table dapat disimpan dan digunakan kembali.
- Learning curve dan policy heatmap tersedia.

# **PHASE 3 — Deep Reinforcement Learning**

**Timeline: Minggu 9–14**

## **13. Game 02: X90 Snake**

Pada tahap ini, kamu beralih dari Q-table menuju neural network.

### **13.1 Game mechanics**

Bangun terlebih dahulu game Snake yang bisa dimainkan manusia. Pisahkan game state, movement system, food spawning, collision detection, growth mechanics, reward calculation, episode termination, dan renderer.

Game engine tidak boleh mengetahui apakah pemainnya manusia, random agent, heuristic agent, atau neural network.

### **13.2 Environment configuration**

| Komponen         | Konfigurasi awal      |
| ---------------- | --------------------- |
| Board            | 10×10                 |
| Observation      | 11 numerical features |
| Action           | Straight, left, right |
| Food reward      | +10                   |
| Collision reward | -10                   |
| Step penalty     | -0.01                 |
| Episode limit    | 500 steps             |
| Neural network   | MLP                   |
| Algorithm        | DQN                   |

Konfigurasi observation dan reward mempertahankan rancangan dasar dari dokumenmu.&#x20;

Pasted text(20261203-170544).txt



Observasi 11 fitur bersifat ringkas, tetapi tidak mencakup seluruh posisi tubuh ular. Pada eksperimen lanjutan, bandingkan dengan full-grid observation menggunakan CNN.

### **13.3 Model architecture**

**Input observation**

11 features

**Linear + ReLU**

128 hidden neurons

**Linear + ReLU**

128 hidden neurons

**Output layer**

3 action Q-values

Total trainable parameters

**18.435**



Parameter calculation:

\\[ (11\times128+128) +(128\times128+128) +(128\times3+3) \\]

\\[ =18,435 \\]

Model ini sangat kecil dibandingkan LLM, sehingga cocok untuk mempelajari training neural network melalui reinforcement learning menggunakan CPU.

### **13.4 DQN training pipeline**

Environment

Menghasilkan current observation

Online network

Forward propagation dan Q-value prediction

Exploration policy

Epsilon-greedy action selection

Execute action

Reward dan next observation

Replay buffer

Simpan transition

Sample minibatch

Ambil pengalaman secara acak

Target network

Hitung Bellman target

Loss function

Huber loss atau MSE

Backward propagation

Hitung gradient

Gradient clipping

Kontrol gradient norm jika diaktifkan

Optimizer step

Update online network

Target network update

Sinkronisasi parameter secara periodik

Experience replay menyimpan transition:

\\[ e_t=(s_t,a_t,r_t,s\_{t+1},d_t) \\]

Dalam implementasi, simpan juga `truncated` secara terpisah.

Target DQN:

\\[ y_t=r_t+ \gamma(1-d_t) \max\_{a'}Q\_{\theta^-}(s\_{t+1},a') \\]

Loss:

\\[ L(\theta)= \mathbb E\left[ \left(y_t-Q\_\theta(s_t,a_t)\right)^2 \right] \\]

Gradient:

\\[ g=\nabla\_\theta L(\theta) \\]

Gradient clipping, jika digunakan:

\\[ g'=g\min\left(1,\frac{c}{\\|g\\|\_2}\right) \\]

Di sinilah konsep gradient clipping, vector normalization, loss function, dan backpropagation yang sebelumnya kamu pelajari mulai digunakan dalam satu sistem intelligence yang nyata.

### **13.5 Initial hyperparameter configuration**

```
experiment:
  name: snake_dqn_baseline
  seed: 42
  device: cpu

environment:
  board_width: 10
  board_height: 10
  max_episode_steps: 500
  render_mode: null

network:
  input_dim: 11
  hidden_dims: [128, 128]
  output_dim: 3

training:
  total_steps: 100000
  learning_rate: 0.0005
  batch_size: 64
  gamma: 0.99
  replay_buffer_size: 20000
  learning_starts: 1000
  train_frequency: 4
  target_update_interval: 1000

exploration:
  epsilon_start: 1.0
  epsilon_end: 0.05
  decay_steps: 50000

optimization:
  optimizer: adam
  loss: huber
  gradient_clipping: true
  max_grad_norm: 1.0
```

Ini adalah konfigurasi percobaan awal yang saya usulkan, bukan hyperparameter yang sudah terbukti optimal.

### **13.6 DQN research experiments**

| ID    | Fokus penelitian                    |
| ----- | ----------------------------------- |
| SN-01 | Random agent vs heuristic agent     |
| SN-02 | Heuristic agent vs DQN              |
| SN-03 | DQN vs Double DQN                   |
| SN-04 | DQN vs Dueling DQN                  |
| SN-05 | Replay buffer size                  |
| SN-06 | Target network update interval      |
| SN-07 | Gradient clipping                   |
| SN-08 | Reward shaping                      |
| SN-09 | Exploration schedule                |
| SN-10 | MLP vs CNN observation              |
| SN-11 | Huber loss vs MSE                   |
| SN-12 | Generalization ke ukuran board baru |

### **13.7 Special experiment: Gradient clipping**

Karena kamu baru mempelajari gradient clipping, gunakan ini sebagai penelitian deep learning pertamamu dalam konteks reinforcement learning.

| Experiment | Method               | Threshold |
| ---------- | -------------------- | --------- |
| GC-00      | No clipping          | —         |
| GC-01      | Global norm clipping | 0.1       |
| GC-02      | Global norm clipping | 0.5       |
| GC-03      | Global norm clipping | 1.0       |
| GC-04      | Global norm clipping | 5.0       |
| GC-05      | Value clipping       | 1.0       |

Variabel kontrolnya adalah architecture, environment, initial seed, optimizer, learning rate, reward function, dan jumlah environment steps.

Metrik yang diukur:

| Metric                | Tujuan                                       |
| --------------------- | -------------------------------------------- |
| Gradient norm         | Mengetahui magnitude gradient                |
| Clipping frequency    | Mengetahui seberapa sering clipping aktif    |
| Parameter update norm | Mengukur perubahan parameter                 |
| TD error              | Menilai kesalahan estimasi target            |
| Average reward        | Mengukur kualitas pembelajaran               |
| Average score         | Mengukur kemampuan bermain                   |
| Training instability  | Mendeteksi NaN, Inf, dan lonjakan loss       |
| Sample efficiency     | Mengukur reward berdasarkan jumlah interaksi |
| Wall-clock time       | Mengukur biaya komputasi                     |

Jangan hanya membandingkan training loss. DQN bisa memiliki loss rendah tanpa menghasilkan policy yang baik.

### **13.8 Weekly plan Phase 3**

| Minggu | Implementation target                           |
| ------ | ----------------------------------------------- |
| 9      | Snake game engine dan human controller          |
| 10     | Observation, reward, random dan heuristic agent |
| 11     | Neural network, DQN, Bellman target             |
| 12     | Replay buffer dan target network                |
| 13     | Double DQN, Dueling DQN                         |
| 14     | Gradient clipping experiment dan benchmark awal |

**Completion gate:** DQN menunjukkan peningkatan score dibandingkan random baseline pada evaluasi terpisah, model dapat disimpan dan dimuat, serta hasil eksperimen dapat direproduksi dengan konfigurasi yang sama.

# **PHASE 4 — Policy Intelligence**

**Timeline: Minggu 15–20**

## **14. Game 03: X90 CartPole**

Pada tahap ini, kamu akan memahami perbedaan antara value-based learning dan policy-based learning.

### **14.1 Environment specification**

\\[ s_t=[x,\dot x,\theta,\dot\theta] \\]

| Observation      | Keterangan             |
| ---------------- | ---------------------- |
| \\(x\\)          | Posisi cart            |
| \\(\dot x\\)     | Kecepatan cart         |
| \\(\theta\\)     | Sudut pole             |
| \\(\dot\theta\\) | Kecepatan angular pole |

Action space adalah discrete: mendorong cart ke kiri atau kanan. Observation-nya bersifat continuous.

Bangun simulator CartPole sendiri untuk memahami physics engine sederhana, kemudian gunakan Gymnasium CartPole sebagai environment referensi untuk memvalidasi algoritma.

## **15. Algorithm progression**

| Algoritma               | Konsep utama                     |
| ----------------------- | -------------------------------- |
| REINFORCE               | Monte Carlo policy gradient      |
| REINFORCE with baseline | Variance reduction               |
| Actor-Critic            | Policy network dan value network |
| Advantage Actor-Critic  | Advantage estimation             |
| PPO                     | Clipped policy objective         |
| PPO + GAE               | Generalized Advantage Estimation |

### **15.1 REINFORCE**

\\[ \nabla\_\theta J(\theta) = \mathbb E\_{\pi\_\theta} \left[ \sum_t \nabla\_\theta\log\pi\_\theta(a_t|s_t)G_t \right] \\]

DQN mempelajari Q-value suatu tindakan, sedangkan REINFORCE mempelajari policy secara langsung.

### **15.2 Actor-Critic**

Current observation

**Actor network**

\\(pi_theta(a|s)\\)Menentukan distribusi tindakan

Action selection

**Critic network**

\\(V_phi(s)\\)Memperkirakan nilai suatu state

Value estimation

**Advantage estimation**

\\(A_t\approx r_t+\gamma V(s\_{t+1})-V(s_t)\\)

Actor loss + Critic loss → Backpropagation

### **15.3 Proximal Policy Optimization (PPO)**

\\[ L^{CLIP}(\theta)= \mathbb E_t\left[ \min\left( r_t(\theta)\hat A_t, \operatorname{clip} (r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t \right) \right] \\]

Dengan probability ratio:

\\[ r_t(\theta)= \frac{\pi\_\theta(a_t|s_t)} {\pi\_{\theta\_{\text{old}}}(a_t|s_t)} \\]

PPO clipping berbeda dengan gradient clipping:

| Gradient clipping               | PPO ratio clipping                                    |
| ------------------------------- | ----------------------------------------------------- |
| Membatasi magnitude gradient    | Membatasi insentif perubahan policy melalui objective |
| Bekerja setelah backpropagation | Bekerja ketika menghitung policy loss                 |
| Mengubah gradient tensor        | Mengubah objective yang didiferensiasikan             |

PPO dapat menggunakan keduanya secara bersamaan. Ratio clipping sendiri tidak menjamin seluruh perubahan policy selalu berada dalam batas tertentu.

## **16. Experiment plan**

| ID    | Eksperimen                           |
| ----- | ------------------------------------ |
| CP-01 | Random policy vs REINFORCE           |
| CP-02 | REINFORCE vs REINFORCE with baseline |
| CP-03 | REINFORCE vs Actor-Critic            |
| CP-04 | Actor-Critic vs PPO                  |
| CP-05 | PPO clip range                       |
| CP-06 | GAE lambda                           |
| CP-07 | Entropy coefficient                  |
| CP-08 | Gradient clipping                    |
| CP-09 | Environment perturbation             |
| CP-10 | Sample efficiency comparison         |

Target awal pada CartPole-v1 referensi adalah mendekati rata-rata return 475 dari maksimal 500 selama evaluasi 100 episode. Untuk simulator buatan sendiri, gunakan kriteria yang disesuaikan dengan physics dan reward-nya.

## **17. Weekly implementation**

| Minggu | Implementasi                     |
| ------ | -------------------------------- |
| 15     | CartPole physics dan environment |
| 16     | Stochastic policy dan REINFORCE  |
| 17     | Baseline dan advantage           |
| 18     | Actor-Critic                     |
| 19     | PPO dan rollout buffer           |
| 20     | GAE, debugging, benchmark        |

# **PHASE 5 — Perception & Generalization**

**Timeline: Minggu 21–24**

## **18. Game 04: X90 Flappy**

Game ini digunakan untuk menguji apakah agent dapat belajar menghadapi obstacle yang terus berubah serta memahami hubungan posisi, kecepatan, dan waktu.

### **18.1 Environment specification**

| Komponen         | Rancangan                                          |
| ---------------- | -------------------------------------------------- |
| Physics          | Gravity, vertical velocity, jump impulse           |
| Observation      | Bird height, velocity, pipe distance, gap position |
| Action           | Jump atau do nothing                               |
| Positive reward  | Melewati obstacle                                  |
| Negative reward  | Collision                                          |
| Difficulty       | Variasi posisi gap dan pipe speed                  |
| Algorithm        | DQN dan PPO                                        |
| Advanced network | CNN atau GRU                                       |

## **19. Observation research**

Pada tahap ini, kamu membuat tiga jenis representasi environment.

**Numerical**

MLP

Posisi & kecepatan

**Pixel-based**

CNN

Game screen

**Sequential**

GRU

Riwayat observasi

Research question:

*How does observation representation affect sample efficiency, generalization, and computational cost in reinforcement learning?*

Gunakan resolusi kecil seperti 42×42 grayscale untuk eksperimen pixel-based agar komputasi masih memungkinkan. Untuk membandingkan representasi secara adil, catat jumlah parameter dan perbedaan informasi yang tersedia bagi setiap model.

| Experiment | Observation                      | Network          |
| ---------- | -------------------------------- | ---------------- |
| FB-01      | Numerical features               | MLP              |
| FB-02      | Single image frame               | CNN              |
| FB-03      | Stacked image frames             | CNN              |
| FB-04      | Sequential numerical observation | GRU              |
| FB-05      | Partial observation              | MLP vs GRU       |
| FB-06      | Unseen obstacle configuration    | Seluruh kandidat |

**Completion gate:** Agent dapat menghadapi kombinasi obstacle baru, dan kamu memiliki hasil perbandingan representasi observasi dari sisi performa serta biaya komputasi.

# **PHASE 6 — Autonomous Control Intelligence**

**Timeline: Minggu 25–30**

## **20. Game 05: X90 Autonomous Racing**

Berbeda dari Snake dan Flappy Bird, agent akan mulai belajar mengendalikan nilai tindakan continuous.

## **21. Game physics & environment**

Buat 2D driving simulator dengan bicycle model sederhana, vehicle acceleration, steering, friction, collision detection, track boundary, checkpoint system, dan raycasting.

### **Observation space**

\\[ s_t= [d_1,d_2,\dots,d_9,v,\theta\_{\text{error}}] \\]

Sembilan distance sensor, kecepatan kendaraan, dan heading error menghasilkan 11 fitur awal.

### **Action space**

\\[ a_t= \begin{bmatrix} \text{steering}\\\ \text{throttle}\\\ \text{brake} \end{bmatrix} \\]

| Action   | Range       |
| -------- | ----------- |
| Steering | -1 sampai 1 |
| Throttle | 0 sampai 1  |
| Brake    | 0 sampai 1  |

Untuk MVP, throttle dan brake dapat digabung menjadi satu longitudinal action agar eksperimen lebih sederhana.

### **Reward function**

\\[ r_t= w_1\Delta p_t -w_2C_t -w_3E_t -w_4D_t \\]

Keterangan:

| Komponen         | Makna                         |
| ---------------- | ----------------------------- |
| \\(\Delta p_t\\) | Perubahan progress pada track |
| \\(C_t\\)        | Collision penalty             |
| \\(E_t\\)        | Heading error                 |
| \\(D_t\\)        | Penyimpangan dari jalur       |
| \\(w_i\\)        | Bobot reward                  |

Jangan hanya memberikan reward berdasarkan kecepatan kendaraan. Agent bisa menemukan strategi yang menghasilkan reward besar tanpa menyelesaikan race. Fenomena seperti ini menjadi bahan eksperimen reward hacking.

## **22. Algorithm roadmap**

| Algoritma                   | Tujuan                              |
| --------------------------- | ----------------------------------- |
| DQN dengan discrete actions | Baseline kontrol diskret            |
| Continuous PPO              | Stochastic continuous control       |
| DDPG                        | Deterministic policy                |
| TD3                         | Perbaikan estimasi critic pada DDPG |
| SAC                         | Maximum-entropy RL                  |

Selesaikan continuous PPO terlebih dahulu. SAC menjadi target berikutnya, sedangkan DDPG dan TD3 dapat dipelajari sebagai perluasan jika waktu dan komputasi memungkinkan.

## **23. Experiment plan**

| ID    | Pertanyaan penelitian                     |
| ----- | ----------------------------------------- |
| RC-01 | Discrete vs continuous action space       |
| RC-02 | PPO vs SAC                                |
| RC-03 | Pengaruh jumlah ray sensor                |
| RC-04 | Pengaruh reward terhadap driving behavior |
| RC-05 | Fixed track vs randomized track           |
| RC-06 | Generalization ke unseen track            |
| RC-07 | Robustness terhadap sensor noise          |
| RC-08 | Adaptasi terhadap friction yang berubah   |

Metrik utama: lap completion rate, collision rate, lap time, driving stability, track progress, average speed, dan computational cost.

# **PART V — Predictive Intelligence**

# **PHASE 7 — Model-Based Reinforcement Learning**

**Timeline: Minggu 31–34**

Sampai tahap ini, mayoritas agent yang kamu bangun belajar value function atau policy tanpa membuat model eksplisit mengenai bagaimana dunia bekerja.

Pada model-based reinforcement learning, agent juga dapat memanfaatkan model transition environment.

## **24. Learning a world model**

\\[ \hat s\_{t+1}=f\_\theta(s_t,a_t) \\]

\\[ \hat r_t=g\_\phi(s_t,a_t) \\]

**Real environment**

State + Action

Game simulation

Real next state & reward

**Learned world model**

State + Action

Neural predictor

Predicted next state & reward

**Planning & learning**

Memanfaatkan pengalaman nyata dan transition hasil prediksi

## **25. Implementation plan**

| Minggu | Implementation                     |
| ------ | ---------------------------------- |
| 31     | Tabular transition model           |
| 32     | Dyna-Q pada GridWorld              |
| 33     | Neural transition prediction       |
| 34     | Planning dan model-based benchmark |

Lakukan eksperimen Dyna-Q dengan jumlah planning steps 0, 5, dan 20. Bandingkan jumlah interaksi environment yang dibutuhkan, reward, dan wall-clock time.

Pada neural world model, ukur prediction error dan bagaimana error terakumulasi selama rollout. Model prediksi yang salah dapat menyebabkan agent mempelajari strategi yang tidak efektif di environment sebenarnya.

Ini juga dapat menjadi fondasi untuk memahami world model yang lebih besar pada penelitian autonomous intelligence, tanpa harus langsung mereproduksi sistem besar seperti Dreamer atau MuZero.

# **PART VI — Collective Intelligence & Agent Swarm**

# **PHASE 8 — Multi-Agent Reinforcement Learning**

**Timeline: Minggu 35–42**

## **26. Game 06: X90 Genesis**

*An experimental artificial life environment for collective intelligence research.*

Ini akan menjadi flagship research project dari X90-RL-Lab.

Bukan sekadar game yang dimainkan AI, melainkan sebuah dunia virtual tempat beberapa autonomous agents dapat belajar, berinteraksi, berkompetisi, dan bekerja sama.

Rancangan konseptual X90 Genesis: resource-limited environment, local observation, communication, cooperation, dan competition.

## **27. Artificial life simulation specification**

| Komponen         | MVP                      | Advanced                          |
| ---------------- | ------------------------ | --------------------------------- |
| World            | Grid 16×16               | 64×64 atau lebih                  |
| Agent population | 2–4                      | 20–100, jika compute memungkinkan |
| Observation      | Local numerical features | Spatial observation               |
| Resource         | Food                     | Food, water, energy               |
| Environment      | Static                   | Dynamic seasons                   |
| Agent memory     | Stateless                | GRU / LSTM                        |
| Communication    | Tidak ada                | Discrete message channel          |
| Interaction      | Movement, collect        | Share, exchange, cooperate        |
| Learning         | Independent Q-Learning   | IPPO, MAPPO                       |
| Competition      | Resource collection      | Predator-prey, self-play          |
| Execution        | CPU                      | CPU atau GPU opsional             |

Jangan langsung membuat 100 agent. Mulai dari dua agent dan satu jenis resource agar kamu dapat membedakan bug pada simulator, kelemahan algoritma, dan perilaku pembelajaran yang sebenarnya.

## **28. World simulation engine**

X90 Genesis terdiri dari beberapa subsystem.

| Subsystem            | Tanggung jawab                             |
| -------------------- | ------------------------------------------ |
| World engine         | Grid, boundary, terrain                    |
| Entity manager       | Agent, food, obstacle, predator            |
| Time system          | Simulation tick dan episode                |
| Resource system      | Resource spawning dan depletion            |
| Energy system        | Konsumsi dan pemulihan energi              |
| Movement system      | Validasi movement dan collision            |
| Observation system   | Membentuk local observation                |
| Interaction system   | Collect, share, attack simulasi            |
| Communication system | Pengiriman pesan antaragent                |
| Reward system        | Individual dan collective rewards          |
| Population system    | Spawn dan termination                      |
| Learning system      | Update policy                              |
| Analytics system     | Population statistics dan behavior metrics |

Untuk standard interface, gunakan PettingZoo Parallel API ketika seluruh agent melakukan tindakan secara simultan. PettingZoo juga memiliki AEC API untuk environment yang berjalan secara bergiliran.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pettingzoo.farama.org\&sz=32)

PettingZoo Documentation+1



## **29. Multi-agent simulation loop**

```
World initialization
        ↓
Initialize all agents
        ↓
Generate local observation for each agent
        ↓
Each agent selects an action
        ↓
Resolve simultaneous actions
        ↓
Update resource and energy systems
        ↓
Calculate individual and team rewards
        ↓
Generate next observations
        ↓
Store multi-agent experience
        ↓
Update agent policies
        ↓
Continue simulation
```

Saat beberapa agent mencoba mengambil resource yang sama, environment harus memiliki collision-resolution rule yang eksplisit dan konsisten, sehingga urutan eksekusi program tidak secara tidak sengaja menguntungkan agent tertentu.

## **30. Agent architecture**

**Local perception**

Food · Nearby agents · Energy · Obstacles

**Observation encoder**

MLP / CNN

**Communication encoder**

Incoming messages

**Memory module**

GRU / recurrent hidden state

**Decision-making policy**

Actor network

Physical action

Communication action

**Training-only centralized critic**

Global information untuk mengestimasi value selama training MAPPO

Pada desain tersebut, agent menggunakan informasi lokal ketika mengambil keputusan. Global information dapat digunakan oleh critic selama training, melalui pendekatan Centralized Training with Decentralized Execution (CTDE).

## **31. Algorithm progression**

| Level | Algorithm                   | Target                          |
| ----- | --------------------------- | ------------------------------- |
| L0    | Random agents               | Baseline                        |
| L1    | Heuristic agents            | Rule-based reference            |
| L2    | Independent Q-Learning      | Multi-agent tabular learning    |
| L3    | Independent DQN             | Neural multi-agent learning     |
| L4    | IPPO                        | Independent policy optimization |
| L5    | MAPPO                       | Centralized training            |
| L6    | Recurrent MAPPO             | Memory-based cooperation        |
| L7    | Communication-enabled MAPPO | Learned communication           |
| L8    | Self-play                   | Competitive adaptation          |
| L9    | Modified architecture       | Original research               |

MAPPO dapat dijadikan baseline penting karena PPO telah diteliti dalam konteks cooperative multi-agent games.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

NeurIPS Proceedings



## **32. Environment curriculum**

Jangan langsung melatih agent di environment kompleks. Tambahkan kompleksitas secara bertahap.

| Stage | Environment                   | Learning objective      |
| ----- | ----------------------------- | ----------------------- |
| G0    | 1 agent, 1 food               | Navigation              |
| G1    | 1 agent, multiple food        | Resource optimization   |
| G2    | 2 agents, independent rewards | Competition             |
| G3    | 2 agents, shared reward       | Cooperation             |
| G4    | 2 agents, cooperative task    | Coordination            |
| G5    | 4 agents, limited resource    | Resource competition    |
| G6    | 4 agents, partial observation | Memory                  |
| G7    | 4 agents, message channel     | Communication           |
| G8    | Predator-prey                 | Competitive adaptation  |
| G9    | Dynamic environment           | Generalization          |
| G10   | Variable population           | Collective intelligence |

### **Contoh cooperative task**

Buat satu resource yang hanya dapat dikumpulkan apabila dua agent berada di lokasi tersebut secara bersamaan.

Agent A tidak bisa mendapatkan reward sendirian. Agent B juga tidak bisa mendapatkannya sendirian.

Pertanyaannya adalah apakah agent dapat menemukan strategi koordinasi melalui pembelajaran, tanpa diprogram aturan bahwa agent A harus menunggu agent B.

Ini jauh lebih mudah diukur dibandingkan langsung menyatakan bahwa agent telah mempunyai collective intelligence.

## **33. Multi-agent research experiments**

| ID    | Research focus          | Comparison                       |
| ----- | ----------------------- | -------------------------------- |
| MA-01 | Cooperation             | Individual vs shared rewards     |
| MA-02 | Resource scarcity       | Abundant vs limited resources    |
| MA-03 | Population              | 2 vs 4 vs 8 agents               |
| MA-04 | Algorithm               | Independent DQN vs IPPO vs MAPPO |
| MA-05 | Observation             | Global vs local                  |
| MA-06 | Memory                  | MLP vs GRU                       |
| MA-07 | Communication           | Enabled vs disabled              |
| MA-08 | Communication bandwidth | 1, 2, 4 bits per message         |
| MA-09 | Parameter sharing       | Shared vs independent policies   |
| MA-10 | Environmental change    | Static vs dynamic world          |
| MA-11 | Competition             | Fixed opponent vs self-play      |
| MA-12 | Generalization          | Familiar vs unseen environment   |

### **Research metrics**

| Metric                | Definisi                                   |
| --------------------- | ------------------------------------------ |
| Individual return     | Akumulasi reward setiap agent              |
| Collective return     | Akumulasi reward kelompok                  |
| Task completion rate  | Persentase cooperative task berhasil       |
| Resource efficiency   | Resource yang dikumpulkan per action       |
| Survival rate         | Persentase agent yang bertahan             |
| Coordination rate     | Frekuensi keberhasilan koordinasi          |
| Communication utility | Performa dengan dan tanpa pesan            |
| Sample efficiency     | Performa terhadap jumlah interaksi         |
| Generalization score  | Performa pada environment baru             |
| Fairness              | Distribusi resource atau reward antaragent |

## **34. Weekly implementation plan**

| Minggu | Development                             |
| ------ | --------------------------------------- |
| 35     | World engine, entity manager            |
| 36     | Resource, energy, observation           |
| 37     | Random dan heuristic multi-agent        |
| 38     | Independent Q-Learning, Independent DQN |
| 39     | Shared policy dan IPPO                  |
| 40     | MAPPO                                   |
| 41     | Cooperative task dan komunikasi dasar   |
| 42     | Benchmark, robustness, research report  |

# **PART VII — Adaptive & Self-Improving Intelligence**

# **PHASE 9 — Memory, adaptation, and self-improvement**

**Timeline: Minggu 43–48**

## **35. Self-improving agent architecture**

Pada tahap ini, kamu mulai meneliti bagaimana agent dapat meningkatkan performanya secara berulang berdasarkan pengalaman, bukan hanya menggunakan model yang sudah selesai dilatih.

**Deploy current policy**

Agent menjalankan policy yang sudah tersedia

**Collect experience**

Observation, action, reward, next observation

**Analyze failure**

Identifikasi task failure dan perubahan environment

**Generate training curriculum**

Memilih tingkat kesulitan dan skenario latihan

**Train candidate policy**

Update parameter menggunakan pengalaman

**Independent evaluation**

Uji kandidat pada held-out environments

Candidate improvement verified?

Yes

**Promote candidate**

New policy version

No

**Reject candidate**

Retain existing policy

Repeat learning cycle

Self-improvement tidak berarti model secara ajaib membuat dirinya lebih cerdas tanpa mekanisme training. Kamu tetap memerlukan learning objective, experience, optimization, evaluation, dan promotion criteria.

## **36. Memory research**

Bandingkan empat pendekatan memory:

| Approach               | Implementation             |
| ---------------------- | -------------------------- |
| Stateless agent        | MLP                        |
| Short-term memory      | Observation frame stacking |
| Recurrent memory       | GRU                        |
| Attention-based memory | Small Transformer encoder  |

Di sini kamu dapat menghubungkan penelitian Reinforcement Learning dengan Transformer yang sebelumnya kamu pelajari.

Contohnya, buat agent yang tidak dapat melihat makanan di seluruh map. Agent harus mengingat lokasi resource yang sebelumnya pernah terlihat.

Research question:

*Does attention-based memory improve decision-making under partial observability compared with recurrent memory under an equivalent computational budget?*

Untuk perbandingan yang lebih adil, kontrol context length, parameter count, training steps, dan informasi yang diterima setiap model.

## **37. Continual learning research**

Buat tiga environment yang berubah sepanjang waktu.

| Task   | Environment                          |
| ------ | ------------------------------------ |
| Task A | Food berlimpah                       |
| Task B | Food terbatas dan obstacle bertambah |
| Task C | Predator dan resource berpindah      |

Training pipeline:

```
Train on Task A
       ↓
Evaluate Task A
       ↓
Train on Task B
       ↓
Evaluate Task A and B
       ↓
Train on Task C
       ↓
Evaluate Task A, B, and C
```

Kamu mengukur apakah kemampuan agent pada Task A menurun setelah mempelajari Task B dan C.

Hal tersebut merupakan eksperimen tentang catastrophic forgetting dalam continual reinforcement learning.

Pendekatan pembanding dapat mencakup naive continual training, replay-based learning, mixed-task training, dan regularization-based learning.

## **38. Self-play research**

Self-play digunakan untuk melatih agent menghadapi lawan yang juga merupakan policy hasil pembelajaran.

Mulai dengan kompetisi sederhana memperebutkan resource, kemudian buat opponent pool yang menyimpan beberapa versi policy.

```
Policy v1
Policy v2
Policy v3
Policy v4
Current policy
```

Current policy tidak hanya melawan dirinya sendiri, tetapi juga dapat melawan versi lama yang dipilih dari opponent pool.

Tujuannya adalah mengurangi risiko overfitting terhadap satu jenis lawan dan menguji apakah kemampuan agent benar-benar berkembang.

Gunakan cross-play performance matrix, win rate, dan performa melawan held-out heuristic opponents.

# **PART VIII — Research methodology**

# **PHASE 10 — Research contribution & publication**

**Timeline: Minggu 49–52**

## **39. Standard experimental methodology**

Setiap penelitian harus mempunyai struktur yang jelas.

| Komponen              | Pertanyaan                              |
| --------------------- | --------------------------------------- |
| Research question     | Apa yang ingin diketahui?               |
| Hypothesis            | Hasil apa yang diprediksi?              |
| Independent variable  | Apa yang diubah?                        |
| Dependent variable    | Apa yang diukur?                        |
| Control variable      | Apa yang harus tetap sama?              |
| Baseline              | Apa pembandingnya?                      |
| Experimental protocol | Bagaimana penelitian dijalankan?        |
| Results               | Apa hasil aktualnya?                    |
| Analysis              | Mengapa hasil tersebut mungkin terjadi? |
| Limitations           | Apa kelemahan penelitian?               |
| Reproducibility       | Bagaimana penelitian dapat diulang?     |

### **39.1 Experiment execution pipeline**

01

Read related research

02

Define research question

03

Formulate hypothesis

04

Implement baseline

05

Verify implementation

06

Run small pilot experiment

07

Freeze experimental protocol

08

Run controlled experiments

09

Evaluate on held-out environments

10

Statistical analysis

11

Visualize results

12

Document limitations

13

Write research report

## **40. Research ideas yang realistis untuk paper pertama**

Jangan langsung mencoba menemukan algoritma reinforcement learning baru yang mengalahkan seluruh algoritma existing.

Mulai dari research question yang sempit, dapat diukur, dan dapat diselesaikan dengan keterbatasan komputasi.

| Research idea                                | Complexity   | Compute         |
| -------------------------------------------- | ------------ | --------------- |
| Gradient clipping pada DQN                   | Beginner     | Rendah          |
| Reward shaping dan reward hacking            | Beginner     | Rendah          |
| Exploration strategy comparison              | Beginner     | Rendah          |
| Observation representation pada DQN          | Intermediate | Rendah–menengah |
| Dyna-Q sample efficiency                     | Intermediate | Rendah          |
| PPO vs SAC pada 2D racing                    | Intermediate | Menengah        |
| Memory pada partially observable agents      | Advanced     | Menengah        |
| Communication pada cooperative MARL          | Advanced     | Menengah        |
| Continual learning pada dynamic environments | Advanced     | Menengah        |
| Attention-based collective intelligence      | Research     | Menengah–tinggi |

### **Recommended first research paper**

**Understanding the Effect of Gradient Norm Clipping on Training Stability and Sample Efficiency in Deep Reinforcement Learning**

Kontribusinya dapat berupa benchmark yang reproducible, controlled ablation study, analisis gradient dynamics, dan analisis hubungan antara training stability serta agent performance.

Namun, penelitian gradient clipping pada RL sudah mempunyai banyak literatur. Untuk mengklaim novelty, kamu harus melakukan literature review dan menemukan research gap yang spesifik terlebih dahulu.

## **41. Research paper structure**

```
Title

Abstract

1. Introduction
   1.1 Background
   1.2 Research problem
   1.3 Research gap
   1.4 Research question
   1.5 Contributions

2. Related Work
   2.1 Reinforcement Learning
   2.2 Deep Reinforcement Learning
   2.3 Relevant optimization methods

3. Methodology
   3.1 Environment design
   3.2 State and action representation
   3.3 Reward function
   3.4 Model architecture
   3.5 Learning algorithm
   3.6 Experimental protocol

4. Results
   4.1 Training performance
   4.2 Evaluation performance
   4.3 Ablation study
   4.4 Computational efficiency

5. Discussion

6. Limitations

7. Conclusion

References

Appendix
```

# **PART IX — Experiment tracking & dashboard**

## **42. Research dashboard**

Setelah logging dan evaluator stabil, bangun dashboard untuk memantau semua eksperimen.

## **X90 Research Labs**

Reinforcement Learning Experiment Monitor

Mock data

Environment

## **Snake-v0**

Algorithm

## **DQN**

Environment steps

# **100.000**

Trainable parameters

# **18.435**

**Evaluation reward**

Random baselineDQNDouble DQN

-250255075010k20k30k40k50k60k70k80k90k100k

**Gradient norm monitoring**

Before clippingAfter clipping

0246812345678910

Contoh rancangan dashboard menggunakan data simulasi, bukan hasil training yang telah dilakukan.

**Experiment registry**

| Experiment | Algorithm  | Purpose        |
| ---------- | ---------- | -------------- |
| SN-001     | DQN        | Baseline       |
| SN-002     | Double DQN | Overestimation |
| GC-001     | DQN        | Grad clip 0.1  |
| GC-002     | DQN        | Grad clip 1.0  |

## **43. Experiment logging schema**

Setiap training run minimal menyimpan:

```
run_id
experiment_id
environment_name
environment_version
algorithm
random_seed
git_commit
environment_step
gradient_step
episode
episode_reward
episode_length
evaluation_reward
loss
td_error
gradient_norm_before
gradient_norm_after
parameter_update_norm
learning_rate
epsilon
elapsed_time
peak_memory
checkpoint_path
```

Untuk setiap penelitian, simpan konfigurasi experiment, software versions, model architecture, raw metrics, evaluation results, dan visualization.

## **44. Statistical evaluation protocol**

Gunakan tahapan berikut agar tidak menghabiskan komputasi sejak awal.

| Stage                   | Training seeds                  | Tujuan                            |
| ----------------------- | ------------------------------- | --------------------------------- |
| Debugging               | 1                               | Memastikan implementasi berjalan  |
| Pilot                   | 3                               | Mencari indikasi awal dan masalah |
| Confirmatory experiment | 5–10 atau lebih jika diperlukan | Mengukur variasi hasil            |
| Evaluation              | 30–100 episode per seed         | Mengukur policy performance       |

Jumlah seed tersebut merupakan titik awal, bukan jaminan kecukupan statistik.

Laporkan mean, median, standard deviation, confidence interval, effect size, dan learning curve. Untuk confidence interval antaralgoritma, training run independen menjadi unit penting; jangan memperlakukan seluruh episode dari satu model sebagai independent training run.

Jangan hanya mengambil checkpoint yang menghasilkan score tertinggi. Gunakan evaluation protocol yang ditentukan sebelum melihat hasil akhir.

# **PART X — Zero-budget computational planning**

## **45. Hardware optimization**

Dengan keterbatasan laptop Ryzen 3 5300U milikmu, prioritasnya adalah meningkatkan kualitas desain eksperimen, bukan memperbesar neural network.

| Komponen              | Initial recommendation        |
| --------------------- | ----------------------------- |
| Device                | CPU                           |
| Numeric precision     | FP32                          |
| PyTorch threads       | Uji 1, 2, dan 4               |
| MLP hidden dimensions | 32–128                        |
| Batch size            | 32–64                         |
| Replay buffer         | 10.000–50.000                 |
| Training rendering    | Disabled                      |
| Evaluation rendering  | Enabled jika dibutuhkan       |
| Parallel environment  | Mulai 1–4                     |
| Agent population      | Mulai 2–4                     |
| Checkpoint interval   | Berdasarkan environment steps |
| Experiment execution  | Sequential terlebih dahulu    |

### **45.1 Compute budget per environment**

| Environment        | Pilot budget    | Extended budget  |
| ------------------ | --------------- | ---------------- |
| Multi-Armed Bandit | 10k steps       | 100k steps       |
| GridWorld          | 20k steps       | 200k steps       |
| Snake              | 50k steps       | 500k steps       |
| CartPole           | 50k steps       | 200k steps       |
| Flappy Bird        | 50k steps       | 300k steps       |
| Racing             | 100k steps      | 500k steps       |
| Multi-Agent        | 50k world steps | 500k world steps |

Jumlah steps di atas adalah batas perencanaan awal, bukan prediksi convergence atau durasi training. Lakukan throughput benchmark terlebih dahulu pada laptopmu.

### **45.2 Training time calculator**

### **RL Experiment Compute Planner**

Environment steps per training run

Measured training throughput (steps/second)

Independent training seeds

**5**



Total environment steps

# **500.000**

Training per run

# **0.28 jam**

Total sequential training time

# **1.39 jam**

Belum termasuk evaluation, debugging, checkpointing tambahan, dan eksperimen yang gagal.

Ukur throughput menggunakan keseluruhan training loop, termasuk neural network update. Jangan hanya mengukur kecepatan `environment.step()` karena hasilnya dapat terlalu optimistis.

### **45.3 Budget allocation**

| Resource                           | Planned paid cost |
| ---------------------------------- | ----------------- |
| Python dan libraries               | Rp0               |
| Local computing service            | Rp0               |
| Generated game datasets            | Rp0               |
| GitHub repository                  | Rp0               |
| Research documentation             | Rp0               |
| Local experiment tracking          | Rp0               |
| Paid API                           | Rp0               |
| GPU rental                         | Rp0               |
| **Total additional paid services** | **Rp0**           |

Biaya listrik, internet, dan perangkat yang sudah dimiliki tidak dimasukkan. Publikasi pada venue tertentu juga bisa memiliki biaya, sehingga target Rp0 untuk research software tidak otomatis berarti seluruh proses publikasi gratis.

# **PART XI — Complete 52-week roadmap**

## **46. Master development schedule**

Research development roadmap selama 12 bulan. Phase dapat diperpanjang apabila completion gate belum tercapai.

| Phase | Weeks | Main deliverable              |
| ----- | ----- | ----------------------------- |
| P1    | 1–4   | Mathematical RL foundations   |
| P2    | 5–8   | GridWorld dan tabular agent   |
| P3    | 9–14  | Snake dan DQN benchmark       |
| P4    | 15–20 | CartPole, REINFORCE, PPO      |
| P5    | 21–24 | Flappy perception benchmark   |
| P6    | 25–30 | Autonomous racing agent       |
| P7    | 31–34 | Model-based RL prototype      |
| P8    | 35–42 | Multi-agent artificial life   |
| P9    | 43–48 | Adaptive learning experiments |
| P10   | 49–52 | Research manuscript           |

## **47. Weekly learning routine**

Dengan target 12 jam per minggu, saya sarankan membagi waktu seperti berikut.

Matematika & teori

3h

Implementation

5h

Experiment

2h

Paper reading

1h

Documentation

1h

| Hari   | Fokus utama                            |
| ------ | -------------------------------------- |
| Senin  | Mathematical derivation                |
| Selasa | Core implementation                    |
| Rabu   | Implementation dan debugging           |
| Kamis  | Training dan experimentation           |
| Jumat  | Paper reading dan algorithm analysis   |
| Sabtu  | Evaluation, documentation, refactoring |
| Minggu | Istirahat atau buffer                  |

# **PART XII — Initial execution plan**

## **48. First 30 days**

Bagian ini yang perlu kamu eksekusi terlebih dahulu. Tidak perlu memikirkan MAPPO, SAC, atau Transformer agent saat baru memulai repository.

| Hari | Task                             | Output                       |
| ---- | -------------------------------- | ---------------------------- |
| 1    | Setup Python environment dan Git | Research repository          |
| 2    | Probability simulation           | Probability notebook         |
| 3    | Expected value                   | Manual calculation dan NumPy |
| 4    | Multi-Armed Bandit environment   | Bandit simulator             |
| 5    | Random dan greedy agent          | Baseline policies            |
| 6    | Epsilon-greedy                   | Learning agent               |
| 7    | Review                           | Experiment report            |
| 8    | UCB                              | Exploration algorithm        |
| 9    | Cumulative regret                | Evaluation metric            |
| 10   | Exploration experiment           | Comparison plot              |
| 11   | Markov chain                     | Transition matrix            |
| 12   | Markov reward process            | Reward simulator             |
| 13   | Discounted return                | Return calculation           |
| 14   | Review                           | Mathematical notes           |
| 15   | MDP formulation                  | Formal environment spec      |
| 16   | GridWorld game state             | Grid engine                  |
| 17   | Movement dan collision           | Game mechanics               |
| 18   | Reward system                    | Reward engine                |
| 19   | Episode reset dan seeding        | Deterministic reset          |
| 20   | Random agent                     | Environment baseline         |
| 21   | Environment testing              | Unit tests                   |
| 22   | State-value function             | Value table                  |
| 23   | Bellman equation                 | Manual implementation        |
| 24   | Policy evaluation                | Dynamic programming          |
| 25   | Policy improvement               | Greedy policy                |
| 26   | Policy iteration                 | Complete algorithm           |
| 27   | Value iteration                  | Complete algorithm           |
| 28   | Policy visualization             | Heatmap                      |
| 29   | BFS comparison                   | Optimal path reference       |
| 30   | Final evaluation                 | First research milestone     |

## **49. Setup project pada Ubuntu**

```
mkdir x90-rl-lab
cd x90-rl-lab

git init

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

pip install numpy matplotlib scipy
pip install pygame gymnasium pettingzoo
pip install pandas tensorboard
pip install pytest ruff jupyter pyyaml
```

Instalasi PyTorch CPU dapat dilakukan secara terpisah menggunakan package index CPU resmi:

```
pip install torch \
  --index-url https://download.pytorch.org/whl/cpu
```

Verifikasi:

```
python -c "import torch; print(torch.__version__)"
```

Untuk development awal, kamu hanya perlu NumPy, Matplotlib, dan Pytest. Library yang lebih besar bisa diinstal ketika memasuki phase yang membutuhkannya.

## **50. Interactive project progress tracker**

## **X90-RL-Lab Master Checklist**

0 dari 23 milestones selesai

# **0%**

Foundation

Initialize X90-RL-Lab repository

Complete probability and expected value notebook

Implement Multi-Armed Bandit

Implement Bellman equation and dynamic programming

Tabular RL

Build GridWorld environment

Implement Q-Learning and SARSA

Deep RL

Build Snake game engine

Implement DQN and replay buffer

Complete gradient clipping experiment

Policy RL

Implement REINFORCE and Actor-Critic

Implement PPO and GAE

Perception

Build Flappy Bird perception benchmark

Control

Build 2D autonomous racing

Implement continuous PPO and SAC

Model-based RL

Implement Dyna-Q and transition model

Multi-Agent

Build X90 Genesis world engine

Implement independent multi-agent learning

Implement MAPPO

Complete cooperation and communication experiments

Adaptive RL

Complete memory and continual learning experiments

Implement controlled self-improvement loop

Research

Complete final benchmark

Write reproducible research manuscript

&#x20;Copy checklist as Markdown

# **PART XIII — Learning references**

## **51. Mandatory reading resources**

| Resource                                                                                                                             | Materi                          |
| ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------- |
| [Sutton & Barto — Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com) | Fondasi matematika RL           |
| [David Silver RL Course](https://www.davidsilver.uk/teaching/?utm_source=chatgpt.com)                                                | MDP, value function, policy     |
| [OpenAI Spinning Up](https://spinningup.openai.com/?utm_source=chatgpt.com)                                                          | Deep RL dan policy optimization |
| [Gymnasium](https://gymnasium.farama.org/?utm_source=chatgpt.com)                                                                    | Environment engineering         |
| [PettingZoo](https://pettingzoo.farama.org/?utm_source=chatgpt.com)                                                                  | Multi-agent environments        |
| [CleanRL](https://docs.cleanrl.dev/?utm_source=chatgpt.com)                                                                          | Reference implementations       |
| [PyTorch Tutorials](https://pytorch.org/tutorials/?utm_source=chatgpt.com)                                                           | Neural network training         |

CleanRL sangat berguna setelah kamu mencoba implementasi sendiri karena menyediakan implementasi algoritma RL yang relatif ringkas dan dapat ditelusuri dalam kode.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.cleanrl.dev\&sz=32)

docs.cleanrl.dev+2



## **52. Research paper reading order**

| Order | Paper                                                                          | Year |
| ----- | ------------------------------------------------------------------------------ | ---- |
| 1     | Q-learning — Watkins & Dayan                                                   | 1992 |
| 2     | Policy Gradient Methods for Reinforcement Learning with Function Approximation | 2000 |
| 3     | Human-level control through deep reinforcement learning                        | 2015 |
| 4     | Deep Reinforcement Learning with Double Q-learning                             | 2016 |
| 5     | Dueling Network Architectures for Deep Reinforcement Learning                  | 2016 |
| 6     | High-Dimensional Continuous Control Using Generalized Advantage Estimation     | 2016 |
| 7     | Proximal Policy Optimization Algorithms                                        | 2017 |
| 8     | Soft Actor-Critic                                                              | 2018 |
| 9     | Addressing Function Approximation Error in Actor-Critic Methods (TD3)          | 2018 |
| 10    | The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games           | 2022 |

Untuk setiap paper, hasilkan research note yang berisi problem formulation, mathematical derivation, algorithm pseudocode, implementation, experiment design, limitations, dan kemungkinan pengembangan penelitian.

# **PART XIV — Long-term connection to X90 Research Labs**

## **53. Research ecosystem**

# **X90 Research Labs**

Independent Artificial Intelligence Research

**XN-Model**

Model architecture research

Machine Learning

Deep Learning

Transformer

Pre-training

SFT & PEFT

LLM post-training

**X90-RL-Lab**

Learning algorithm research

Reinforcement Learning

Deep RL

Policy optimization

World models

Multi-Agent RL

Continual learning

**X90 Genesis**

Adaptive multi-agent research environment

**Autonomous Collective Intelligence Research**

Memory · Reasoning · Learning · Cooperation · Planning

Penelitian XN-Model memberikanmu pengalaman membangun model, memahami representasi, attention, training, dan arsitektur neural network.

Sementara X90-RL-Lab memberikanmu pengalaman memahami bagaimana intelligence dapat berkembang melalui interaksi, reward, eksplorasi, pengalaman, dan adaptasi.

Keduanya bisa saling mendukung dalam penelitian agentic intelligence. Namun, keberhasilan multi-agent RL pada game tidak otomatis menghasilkan LLM agent swarm yang cerdas. Integrasi tersebut merupakan research problem tersendiri.

## **54. Expected final outcomes**

# **6**

Game environments

# **12+**

Learning algorithm implementations

# **50+**

Candidate research experiments

# **1**

Unified RL research framework

# **1**

Artificial life simulation

# **1–2**

Research manuscript targets

# **624**

Planned learning hours

# **Rp0**

Target paid compute services

Angka-angka tersebut adalah sasaran pengembangan, bukan capaian yang sudah terverifikasi. Roadmap 52 minggu ini juga cukup ambisius; jika komputasi atau aktivitas kuliah menjadi kendala, prioritaskan GridWorld, Snake DQN, PPO, dan cooperative multi-agent environment terlebih dahulu. SAC, TD3, neural world models, dan advanced memory dapat menjadi perluasan tahun berikutnya.

Yang paling penting, jangan mengukur keberhasilan project ini berdasarkan jumlah algoritma yang berhasil kamu tulis. Ukur berdasarkan kemampuanmu menjelaskan **mengapa algoritma bekerja, kapan algoritma gagal, bagaimana membuktikan suatu perbaikan, dan bagaimana merancang eksperimen untuk menemukan pengetahuan baru.**

Mulai dari satu Q-table sederhana, kemudian neural network kecil, kemudian policy learning, hingga akhirnya sistem multi-agent. Dengan pendekatan tersebut, X90-RL-Lab dapat menjadi fondasi penelitian jangka panjangmu, bukan sekadar project portfolio.
