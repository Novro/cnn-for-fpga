# Flowchart `train_cnn4.py`

Dokumen ini merangkum alur kerja script training CNN 4 kelas untuk target implementasi integer/FPGA.

## 1. Alur utama program

```mermaid
flowchart TD
    A([Mulai]) --> B[Parse argumen CLI]
    B --> C[Set seed: random, NumPy, PyTorch]
    C --> D[Pilih device: CUDA atau CPU]
    D --> E[Buat direktori output]
    E --> F[Load CIFAR-10]
    F --> G[Filter kelas: cat, dog, deer, horse]
    G --> H{Ada --extra-data?}
    H -- Ya --> I[Load foto tambahan dari folder kelas]
    H -- Tidak --> J[Siapkan data train dan test]
    I --> J

    J --> K[Buat FloatNet]
    K --> L[Training float]
    L --> M[Evaluasi dan simpan float.pt]
    M --> N[Lipat BatchNorm ke Conv]
    N --> O[Evaluasi model setelah fold BN]
    O --> P[Kalibrasi activation scale]
    P --> Q[Evaluasi model PTQ / INT8 tanpa QAT]
    Q --> R[Training QAT dengan fake quantization]
    R --> S[Evaluasi QAT dan simpan qat.pt]
    S --> T[Konversi parameter ke integer]
    T --> U[Golden integer model]
    U --> V[Evaluasi akurasi dan agreement QAT]
    V --> W[Hitung confusion matrix dan metrik]
    W --> X{Ada --val-dir?}
    X -- Ya --> Y[Evaluasi foto eksternal]
    X -- Tidak --> Z[Export]
    Y --> Z
    Z --> AA[Export bobot dan bias .mem]
    AA --> AB[Export quant_params.json]
    AB --> AC[Export test vector dan expected.json]
    AC --> AD[Simpan results.json]
    AD --> AE([Selesai])
```

## 2. Alur dataset dan preprocessing

```mermaid
flowchart TD
    A[Dataset CIFAR-10] --> B[Ambil label CIFAR-10]
    B --> C[Filter indeks kelas]
    C --> D[Mapping label ke 4 kelas]
    D --> E[Ubah format NHWC menjadi NCHW]
    E --> F[Data train dan test]

    G[Foto tambahan opsional] --> H[Folder cat/dog/deer/horse]
    H --> I[Baca gambar RGB]
    I --> J[Center crop menjadi persegi]
    J --> K[Resize 32x32 dengan LANCZOS]
    K --> L[Gabungkan ke data train]

    F --> M[Training]
    L --> M
```

**Mapping kelas:**

| Label output | Kelas | Indeks CIFAR-10 |
|---:|---|---:|
| 0 | cat | 3 |
| 1 | dog | 5 |
| 2 | deer | 4 |
| 3 | horse | 7 |

Saat training, augmentasi yang digunakan:
- Random horizontal flip.
- Random crop setelah padding 4 piksel.
- Random contrast.
- Random brightness.
- Nilai piksel dibulatkan dan dibatasi pada rentang 0–255.

Fungsi `prep()` mengubah piksel menjadi input model dengan rumus:

\[
x = \frac{pixel - 128}{128}
\]

## 3. Arsitektur CNN

```mermaid
flowchart TD
    A["Input 32x32x3"] --> B["Conv1: 3 -> 16, 3x3"]
    B --> C["BatchNorm + ReLU"]
    C --> D["Conv2: 16 -> 16, 3x3"]
    D --> E["BatchNorm + ReLU"]
    E --> F["MaxPool 2x2"]
    F --> G["Conv3: 16 -> 32, 3x3"]
    G --> H["BatchNorm + ReLU"]
    H --> I["Conv4: 32 -> 32, 3x3"]
    I --> J["BatchNorm + ReLU"]
    J --> K["MaxPool 2x2"]
    K --> L["Conv5: 32 -> 64, 3x3"]
    L --> M["BatchNorm + ReLU"]
    M --> N["MaxPool 2x2"]
    N --> O["Flatten: 64x4x4 = 1024"]
    O --> P["Dropout 0.3"]
    P --> Q["Fully Connected: 1024 -> 4"]
    Q --> R["Logits 4 kelas"]
```

| Tahap | Operasi | Bentuk output |
|---|---|---|
| Input | Gambar RGB | 3 × 32 × 32 |
| Conv1 | Conv 3×3, 16 channel + BN + ReLU | 16 × 32 × 32 |
| Conv2 | Conv 3×3, 16 channel + BN + ReLU | 16 × 32 × 32 |
| Pool1 | MaxPool 2×2 | 16 × 16 × 16 |
| Conv3 | Conv 3×3, 32 channel + BN + ReLU | 32 × 16 × 16 |
| Conv4 | Conv 3×3, 32 channel + BN + ReLU | 32 × 16 × 16 |
| Pool2 | MaxPool 2×2 | 32 × 8 × 8 |
| Conv5 | Conv 3×3, 64 channel + BN + ReLU | 64 × 8 × 8 |
| Pool3 | MaxPool 2×2 | 64 × 4 × 4 |
| Flatten | Ubah feature map menjadi vektor | 1024 |
| FC | Fully connected | 4 logits |

## 4. Alur kuantisasi: Float → Fold BN → Calibration → QAT

```mermaid
flowchart TD
    A[FloatNet hasil training] --> B[Fold BatchNorm]
    B --> C[QNet: Conv dengan bias]
    C --> D[Kalibrasi activation scale]
    D --> E[PTQ / fake quant aktif]
    E --> F[Training QAT]
    F --> G[Model QAT]
    G --> H[Derive integer parameters]
    H --> I["Bobot INT8"]
    H --> J["Bias INT32"]
    H --> K["Multiplier dan shift"]
```

Penjelasan singkat:
1. **Float training**: model dilatih menggunakan operasi floating point.
2. **Fold BatchNorm**: parameter BatchNorm digabung ke bobot dan bias Conv.
3. **Calibration**: script mengestimasi skala aktivasi setiap layer.
4. **QAT**: training dilanjutkan dengan fake quantization dan Straight-Through Estimator (STE).
5. **Integer conversion**: bobot dan bias dikonversi ke representasi integer untuk golden model dan export.

## 5. Alur golden integer model

```mermaid
flowchart TD
    A["Input gambar 0..255"] --> B["Kurangi zero point 128"]
    B --> C["Input integer"]
    C --> D["Conv integer + bias"]
    D --> E["Requantization: multiplier dan shift"]
    E --> F["Clip aktivasi 0..127"]
    F --> G{Layer ini memakai pooling?}
    G -- Ya --> H["MaxPool 2x2"]
    G -- Tidak --> I["Teruskan feature map"]
    H --> J{Masih ada Conv?}
    I --> J
    J -- Ya --> D
    J -- Tidak --> K["Flatten"]
    K --> L["Fully Connected integer"]
    L --> M["Logits"]
    M --> N["Argmax"]
    N --> O["Prediksi kelas"]
```

Konvensi integer yang ditetapkan dalam script:
- Input: `pixel - 128`.
- Bobot Conv dan FC: INT8 simetris, rentang -127 sampai 127.
- Bias: INT32.
- Aktivasi setelah ReLU: 0 sampai 127.
- Requantization Conv: `clip((acc * m + (1 << (shift - 1))) >> shift, 0, 127)`.
- Pooling dilakukan setelah requantization pada layer yang ditentukan.
- FC menghasilkan logits integer; kelas dipilih dengan `argmax`.

## 6. File hasil export

```mermaid
flowchart TD
    A[Golden integer parameters] --> B[Export weights]
    A --> C[Export bias]
    A --> D[Export quantization metadata]
    A --> E[Generate test vectors]

    B --> F["conv1_w.mem ... conv5_w.mem, fc_w.mem"]
    C --> G["conv1_b.mem ... conv5_b.mem, fc_b.mem"]
    D --> H["quant_params.json"]
    E --> I["testvec/img*.mem"]
    E --> J["testvec/img*_layer*.mem"]
    E --> K["testvec/expected.json"]
    F --> L[Folder output]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M["results.json"]
```

| File | Isi |
|---|---|
| `float.pt` | State dictionary model float |
| `qat.pt` | State dictionary model QAT |
| `conv*_w.mem`, `fc_w.mem` | Bobot dalam format hex two's complement |
| `conv*_b.mem`, `fc_b.mem` | Bias dalam format hex two's complement |
| `quant_params.json` | Metadata skala, multiplier, shift, bentuk bobot, dan pooling |
| `testvec/img*.mem` | Input test vector |
| `testvec/img*_layer*.mem` | Contoh keluaran tiap layer untuk beberapa gambar |
| `testvec/expected.json` | Label, prediksi, dan logits yang diharapkan |
| `results.json` | Akurasi, agreement, confusion matrix, dan metrik evaluasi |

## 7. Argumen CLI

| Argumen | Default | Fungsi |
|---|---:|---|
| `--data` | `./data` | Lokasi dataset CIFAR-10 |
| `--out` | `./out` | Direktori output |
| `--epochs` | `40` | Epoch training float |
| `--qat-epochs` | `15` | Epoch training QAT |
| `--bs` | `128` | Batch size |
| `--lr` | `2e-3` | Learning rate float |
| `--qat-lr` | `2e-4` | Learning rate QAT |
| `--extra-data` | Tidak ada | Folder foto tambahan untuk training |
| `--val-dir` | Tidak ada | Folder foto eksternal untuk evaluasi |
| `--seed` | `0` | Seed random |
| `--device` | `auto` | Perangkat komputasi; auto memilih CUDA jika tersedia |

Contoh menjalankan:

```bash
python train_cnn4.py --epochs 40 --qat-epochs 15 --bs 128
```

Dengan foto tambahan:

```bash
python train_cnn4.py --extra-data foto_latih/
```

Dengan folder evaluasi eksternal:

```bash
python train_cnn4.py --val-dir foto_uji/
```

Struktur folder foto harus seperti ini:

```text
foto_latih/
├── cat/
├── dog/
├── deer/
└── horse/
```

Folder `foto_latih` dan `foto_uji` sebaiknya berisi gambar yang berbeda.

## 8. Catatan pemeriksaan sebelum dipakai sebagai acuan FPGA

Flowchart ini menggambarkan alur yang tertulis di script, bukan bukti bahwa implementasi integer sudah identik dengan RTL/Verilog. Beberapa hal yang perlu diverifikasi:

1. **Kalibrasi aktivasi**: pada mode `calib`, script mengumpulkan statistik aktivasi tanpa fake quant pada aktivasi layer sebelumnya. Distribusi aktivasi layer dalam kalibrasi bisa berbeda dari distribusi saat QAT.
2. **Evaluasi test set**: fungsi `fit()` mengevaluasi test set pada setiap epoch. Untuk evaluasi ilmiah yang lebih bersih, pisahkan validation set dan gunakan test set hanya untuk evaluasi akhir.
3. **Batas bias FC**: bias Conv diperiksa terhadap batas INT32, tetapi bias FC belum memiliki pemeriksaan yang sama sebelum export.
4. **Lebar bit hardware**: pastikan lebar accumulator, hasil perkalian multiplier, signed shift, dan pembulatan di Verilog sama persis dengan Python.
5. **Golden model**: kesamaan prediksi akhir belum menjamin setiap nilai intermediate sama. Bandingkan output setiap layer dengan hasil RTL.
6. **Data tambahan**: `load_extra()` hanya membaca file langsung di dalam folder kelas, tidak menelusuri subfolder secara rekursif.

Gunakan catatan ini sebagai daftar verifikasi sebelum menganggap file `.mem` dan `quant_params.json` siap dipakai di FPGA.
