# 4-dars — CUDA, GPU Dasturlash va Multi-GPU Tizimlar

**Maqsad:** NVIDIA'ning **CUDA** platformasi nima ekanligini va u GPU apparatining o'zidan qanday farq qilishini, **CPU va GPU** amalda qanday hamkorlik qilishini, **CUDA kernel** va kutubxonalari (**cuBLAS, cuDNN, NCCL, TensorRT**) PyTorch hamda TensorFlow ortida qanday ishlashini, shuningdek bitta GPU yetarli bo'lmaganda **GPU klasterlari**, **taqsimlangan o'qitish (Distributed Training)** va **tezkor ulanish texnologiyalari (PCIe, NVLink, InfiniBand, Ethernet)** yordamida qanday qilib ulkan AI modellarini o'qitishni chuqur va sodda tilda o'rganish.

---

## Kirish: Kuchli GPU bor, lekin unga qanday buyruq beramiz?

3-darsda biz **GPU** minglab parallel hisoblash birliklariga va o'ta tezkor **VRAM** xotirasiga ega ekanligini, shuning uchun u chuqur o'qitish (Deep Learning) uchun tengsiz qurol ekanligini o'rgandik.

Lekin bu yerda ikkita katta muhandislik savoli tug'iladi:

1. **Dasturiy ko'prik savoli:** Biz Python'da PyTorch kodi yozganimizda, u kod GPU'ning minglab yadrolariga qanday yetib boradi? GPU dastlab faqat 3D o'yinlardagi uchburchak va ranglarni chizish uchun yaratilgan edi — uni qanday qilib matritsalarni ko'paytirishga va neyron tarmoqlarni o'qitishga "ko'ndiramiz"?
   *Bu savolning javobi — **CUDA** va GPU dasturlash ekotizimi!*

2. **Masshtab (Scale) savoli:** 3-darsda hisoblab ko'rdik: bitta $70\text{B}$ (70 milliard parametrli) yoki $400\text{B}$ lik zamonaviy AI modeli bitta GPU'ning VRAM'iga sig'maydi! Hatto sig'sa ham, uni trillionlab so'zlar ustida bitta GPU'da o'qitish uchun **o'nlab yillar** kerak bo'lardi. Xo'sh, o'nlab, yuzlab va minglab GPU'larni qanday qilib bitta ulkan "super-miya" kabi birlashtirib ishlatamiz?
   *Bu savolning javobi — **Multi-GPU tizimlar, GPU klasterlari va Taqsimlangan o'qitish (Distributed Training)**!*

Keling, 4-darsda aynan mana shu ikki ulkan olamni poydevordan boshlab, har bir detaligacha tushunib olamiz.

---

## 1. CUDA nima?

**CUDA (Compute Unified Device Architecture)** — bu **NVIDIA** kompaniyasi tomonidan yaratilgan **parallel hisoblash platformasi va dasturlash modelidir**. U dasturchilarga qo'llab-quvvatlanadigan NVIDIA GPU'laridan nafaqat kompyuter grafikasi (o'yinlar, 3D) uchun, balki **universal hisoblashlar (GPGPU — General-Purpose computing on GPUs)** — ya'ni AI, mashinaviy o'qitish, fizika simulyatsiyalari, biologiya va moliya hisob-kitoblari uchun foydalanish imkonini beradi.

### Qisqacha tarixiy kontekst: CUDA'dan oldin nima bo'lgan?
2006-yilda NVIDIA CUDA'ni taqdim etishidan oldin, olimlar GPU'da ilmiy hisob-kitob qilmoqchi bo'lsalar, o'zlarining matematik matritsalarini sun'iy ravishda "3D rasm teksturalari" va "piksel soyalari (shaders)" ko'rinishiga o'girib, grafik interfeyslar (OpenGL/DirectX) orqali GPU'ni aldashga majbur bo'lishardi. Bu nihoyatda qiyin va noqulay edi.

CUDA bu devorni qulatdi! U dasturchilarga odatiy dasturlash tillari (C, C++, Fortran, keyinchalik Python kutubxonalari orqali) yordamida to'g'ridan-to'g'ri GPU'ga *"Mana bu massivni ol va mingta oqimda baravar hisobla"* deb aytish imkonini berdi.

### Eng muhim farqlar: Ko'pchilik adashtiradigan 4 ta atama!

AI sohasiga yangi kirib kelgan talabalar ko'pincha *GPU, CUDA, CUDA Toolkit va CUDA cores* so'zlarini bir-biriga aralashtirib yuborishadi. Keling, ularni pichoq bilan kesgandek aniq ajratib olaylik:

| Atama | Bu nima? (Apparatmi yoki Dastur?) | Sodda tushuntirish | Hayotiy o'xshatish |
| :--- | :--- | :--- | :--- |
| **GPU** | **Fizik apparat (Hardware)** | Video karta ichidagi haqiqiy silikon chip (protsessor) | **Zavod binosi va dastgohlar** |
| **CUDA** | **Platforma va dasturlash modeli** | NVIDIA GPU'larida parallel dastur yozish va ishlatish arxitekturasi hamda qoidalari | **Zavodni boshqarish tizimi va tili** |
| **CUDA Toolkit** | **Dasturiy to'plam (Software)** | Dasturchilar kompyuterga o'rnatadigan vositalar: kompilyator (`nvcc`), kutubxonalar, tuzatuvchilar (debugger) | **Muhandisning asboblar qutisi va qo'llanmalari** |
| **CUDA Cores** | **Fizik apparat (Hardware)** | NVIDIA GPU chipi ichidagi minglab kichik hisoblash birliklari (yadrolari) | **Zavod ichidagi minglab ishchilar** |

**Yana bir bor eslab qoling:**
- **CUDA** — bu GPU'ning o'zi EMAS! GPU — temir (hardware), CUDA — u bilan ishlash platformasi.
- **CUDA cores** — bu dasturiy platforma EMAS! Ular NVIDIA GPU chipining ichidagi fizik hisoblash yadrolaridir (masalan, RTX 4090 da $16\,384$ ta CUDA core bor).

### Muhim fakt: CUDA faqat NVIDIA GPU'larida ishlaydi!

CUDA — bu NVIDIA'ning xususiy (proprietary) texnologiyasidir. Agar kompyuteringizda **AMD**, **Intel** yoki **Apple** GPU bo'lsa, unda CUDA to'g'ridan-to'g'ri ishlamaydi. Boshqa ishlab chiqaruvchilarning o'z dasturiy ekotizimlari bor:
- **AMD GPU'lar:** **ROCm** (Radeon Open Compute) platformasi.
- **Apple Silicon (M1/M2/M3/M4):** **Metal** va **MPS** (Metal Performance Shaders) hamda **MLX** freymvorki.
- **Intel GPU'lar:** **oneAPI** va **SYCL**.
- **Google TPU'lar (Tensor Processing Units):** **XLA** (Accelerated Linear Algebra) kompilyatori.
- **Umumiy ochiq standart:** **OpenCL** va **Vulkan Compute**.

*Nima uchun bugungi kunda AI dunyosida NVIDIA bunchalik ustun?* Faqat uning chiplari kuchli bo'lgani uchun emas, balki NVIDIA $20$ yildan beri **CUDA ekotizimini** (kutubxonalar, hujjatlar, PyTorch bilan mukammal uyg'unlik) qurib kelgani uchun! Muhandislar buni NVIDIA'ning **"dasturiy xandagi" (Software Moat)** deb atashadi.

![CUDA platformasi, ekotizimi va Python kodidan GPU yadrolarigacha bo'lgan jarayon](../images/4-lesson/1-rasm%20cuda.jpg)

---

## 2. CPU va GPU birgalikda qanday ishlaydi?

GPU dasturlash olamida ikkita juda muhim atama ishlatiladi:
- **Host (Mezbon):** CPU va tizimning asosiy RAM xotirasi.
- **Device (Qurilma):** GPU va uning mahalliy VRAM xotirasi.

3-darsda aytganimizdek, GPU o'z-o'zidan ishlamaydi — hamma narsani **Host (CPU)** boshqaradi, og'ir parallel hisob-kitobni esa **Device (GPU)** bajaradi.

Keling, siz PyTorch'da ikkita katta matritsani GPU'da ko'paytirganingizda ichkarida sodir bo'ladigan **6 ta soddalashtirilgan bosqichni** ko'rib chiqamiz:

```text
   [ HOST: CPU + System RAM ]                 [ DEVICE: GPU + VRAM ]
   1. Asosiy dastur ishlaydi                  
   2. Kirish ma'lumotlari tayyorlanadi        
                |                                        
                |  3. Ma'lumot PCIe orqali VRAM'ga ko'chiriladi (Host -> Device)
                +=======================================> [ VRAM ]
                |                                            |
                |  4. CPU "Kernel"ni ishga tushiradi         v
                +---------------------------------------> [ GPU Yadrolari ]
                                                          5. Minglab parallel
                                                             amallar bajariladi
                                                             |
                |  6. Natija RAM'ga qaytadi (Device -> Host) v
                <======================================= [ VRAM ]
   (Yoki natija keyingi GPU amali uchun VRAM'da qoladi!)
```

### Har bir bosqichning batafsil tahlili:

1. **CPU asosiy dasturni ishlatadi:**
   Operatsion tizim va Python interpretatori CPU'da ishlaydi. Dastur mantiqi, fayllarni o'qish, foydalanuvchi so'rovlarini qabul qilish — bularning hammasi CPU zimmasida.
2. **Dastur kirish ma'lumotlarini tayyorlaydi:**
   Masalan, CPU SSD'dan rasmlarni o'qib, ularni o'lchamini moslaydi (resize), sonli massivlarga (tensorlarga) aylantiradi va tizim RAM'iga joylaydi.
3. **Ma'lumot GPU xotirasiga (VRAM) ko'chiriladi:**
   PyTorch'da siz mashhur `.to("cuda")` buyrug'ini yozganingizda, aynan shu bosqich ishlaydi! Ma'lumotlar tizim RAM'idan ona platadagi **PCIe** shina orqali GPU'ning VRAM xotirasiga nusxalanadi.
4. **CPU GPU hisob-kitobini — "Kernel"ni ishga tushiradi:**
   CPU GPU'ga buyruq yuboradi: *"Ey GPU! VRAM'ning mana bu manzilida ikkita matritsa turibdi. Ular ustida mana bu ko'paytirish funksiyasini (kernelni) $100\,000$ ta oqim bilan bajar!"*
5. **GPU minglab parallel operatsiyalarni bajaradi:**
   GPU o'zining minglab yadrolarini ishga solib, VRAM'dan ma'lumotlarni chaqmoq tezligida ($1\,000\text{–}3\,000+ \text{ GB/s}$) o'qiydi va hisob-kitobni yakunlaydi. Bu paytda CPU boshqa ishlar (masalan, keyingi rasm paketini tayyorlash) bilan shug'ullanishi mumkin.
6. **Natija CPU'ga qaytariladi YOKI keyingi GPU amali uchun VRAM'da qoladi:**
   Agar bu modelning oxirgi javobi bo'lsa (masalan, ekranga chiqarish yoki faylga yozish kerak bo'lsa), natija VRAM'dan RAM'ga qaytariladi (`.cpu()`). Lekin chuqur neyron tarmoqda odatda $50$–$100$ ta qatlam ketma-ket keladi — shuning uchun 1-qatlam natijasi RAM'ga qaytarilmaydi, balki **to'g'ridan-to'g'ri VRAM'da qolib**, darhol 2-qatlamga uzatiladi!

### Kritik muammo: Ma'lumot ko'chirish tor bo'g'izi (Data Transfer Bottleneck)

Eslab qoling: **Dunyodagi eng tez GPU ham, agar u vaqtining ko'p qismini RAM'dan ma'lumot kelishini kutib o'tirsa, sekin ishlaydi!**

Keling, buni raqamlarda ko'ramiz:
- GPU'ning o'z VRAM'i bilan gaplashish tezligi: $\approx 1\,000\text{–}3\,350 \text{ GB/s}$.
- RAM va VRAM o'rtasidagi PCIe 4.0 x16 ko'prigi tezligi: $\approx 25\text{–}32 \text{ GB/s}$ (ya'ni **$30$–$100$ barobar sekinroq!**).

**Yangi boshlovchilarning eng keng tarqalgan xatosi (Ping-Pong effekti):**
Ba'zi dasturchilar `for` siklining har bir qadamida kichik bir sonni `.cpu()` qilib RAM'ga tortib oladi (masalan, har qadamda `print(loss.item())` yozish yoki NumPy'ga aylantirish), keyin yana `.to("cuda")` qilib VRAM'ga qaytaradi. Bu xuddi poyga mashinasini har $10$ metrda to'xtatib, yuk tushirib-ortishga o'xshaydi!

**Oltin qoida:** Ma'lumotni VRAM'ga **bir marta** (katta paket — *batch* qilib) yuboring, imkon qadar barcha hisob-kitoblarni (o'nlab/yuzlab qatlamlarni) **VRAM ichida** bajaring va faqat eng oxirgi tayyor natijanigina CPU'ga qaytaring!

![CPU (Host) va GPU (Device) o'rtasidagi hamkorlik va PCIe ma'lumot uzatish jarayoni](../images/4-lesson/2-rasm%20cuda%20with%20gpu.jpg)

---

## 3. CUDA Kernel nima?

**CUDA Kernel** — bu CPU tomonidan ishga tushiriladigan, lekin **bevosita GPU'da bajariladigan maxsus funksiya**dir.

Oddiy CPU funksiyasidan uning eng katta farqi nimada?
- Oddiy C++ yoki Python funksiyasini chaqirsangiz, u **1 marta** bajariladi.
- CUDA kernelini chaqirsangiz, o'sha **bitta funksiya** bir vaqtning o'zida **minglab yoki millionlab GPU oqimlari (threads)** tomonidan turli ma'lumotlar ustida **baravar (parallel)** bajariladi!

### Misol: Ikkita massivni elementma-element qo'shish

Tasavvur qiling, bizda har birida $N = 1\,000\,000$ ta son bor bo'lgan $A$ va $B$ massivlari bor. Biz $C[i] = A[i] + B[i]$ ni hisoblamoqchimiz.

- **CPU'da (oddiy ketma-ket sikl):**
  Bitta ishchi $i = 0$ dan $999\,999$ gacha bittalab aylanib chiqadi:
  ```python
  for i in range(1_000_000):
      C[i] = A[i] + B[i]
  ```

- **GPU'da (CUDA Kernel falsafasi):**
  Siklni olib tashlaymiz! Buning o'rniga $1\,000\,000$ ta oqim (thread) yaratamiz. Har bir oqimning o'zining noyob raqami (`id`) bor. Hammaga bitta oddiy buyruq (kernel) beriladi:
  ```cpp
  // Soddalashtirilgan CUDA kernel g'oyasi
  __global__ void vectorAdd(float* A, float* B, float* C, int N) {
      int i = blockIdx.x * blockDim.x + threadIdx.x; // Mening noyob raqamim!
      if (i < N) {
          C[i] = A[i] + B[i]; // Faqat o'zimga tegishli katakchani qo'shaman!
      }
  }
  ```
  - `0`-raqamli oqim faqat $C[0] = A[0] + B[0]$ ni hisoblaydi.
  - `1`-raqamli oqim faqat $C[1] = A[1] + B[1]$ ni hisoblaydi.
  - `543210`-raqamli oqim faqat $C[543210] = A[543210] + B[543210]$ ni hisoblaydi.
  Hamma bir xil kodni bajaradi, lekin har biri o'zining ma'lumoti ustida ishlaydi! Bunga kompyuter arxitekturasida **SIMT (Single Instruction, Multiple Threads)** modeli deyiladi.

### CUDA oqimlarni qanday tashkil qiladi: Thread $\rightarrow$ Block $\rightarrow$ Grid

Agar GPU'da millionlab oqimlar tartibsiz sochilib yotsa, ularni boshqarish va rejalashtirish imkonsiz bo'lib qolardi. Shuning uchun CUDA uch pog'onali chiroyli iyerarxiya yaratgan:

1. **Thread (Oqim):** Eng kichik bajaruvchi birlik (bitta ishchi). Uning o'zining mitti shaxsiy xotirasi (registrlari) bor.
2. **Block (Blok):** Bir guruh oqimlar (masalan, $256$ yoki $512$ ta oqimdan iborat **brigada**). Bir blok ichidagi oqimlar bitta hisoblash modulida (SM — Streaming Multiprocessor) yashaydi, bir-biri bilan juda tezkor **umumiy xotira (Shared Memory)** orqali ma'lumot almasha oladi va bir-birini kuta oladi (sinxronizatsiya).
3. **Grid (To'r):** Barcha bloklarning umumiy yig'indisi (butun **qurilish maydoni / zavod**). Masalan, $1\,000\,000$ ta elementni qayta ishlash uchun har birida $256$ tadan oqim bo'lgan $\lceil 1\,000\,000 / 256 \rceil = 3\,907$ ta blokdan iborat bitta **Grid** ishga tushiriladi.

```text
+-------------------------------------------------------------------+
|                             GRID                                  |
|  +-----------------------+  +-----------------------+             |
|  |       BLOCK 0         |  |       BLOCK 1         |   ...       |
|  | [T0] [T1] [T2] ...    |  | [T0] [T1] [T2] ...    |             |
|  | (Umumiy Shared Mem)   |  | (Umumiy Shared Mem)   |             |
|  +-----------------------+  +-----------------------+             |
+-------------------------------------------------------------------+
```

**Nima uchun bu struktura juda aqlli?**
Agar sizda kichikroq noutbuk GPU'si (masalan, $20$ ta SM) bo'lsa, GPU bu $3\,907$ ta blokni $20$ tadan qilib navbatma-navbat bajaradi. Agar ertaga o'sha kodni ulkan H100 GPU'siga ($132$ ta SM) ko'chirsangiz, kodingizni **bitta harfini ham o'zgartirmasdan** GPU $132$ ta blokni baravar bajarib, avtomatik ravishda bir necha barobar tezroq ishlab ketadi!

### Xotirjam bo'ling: Har bir AI loyihasida CUDA C++ yozish shart EMAS!

Ko'pchilik talabalar yuqoridagi `blockIdx.x * blockDim.x + threadIdx.x` kabi C++ kodini ko'rib cho'chib ketishadi. Xavotir olmang!
- Kundalik AI/ML muhandisligida sizning $95\%$ ishingiz **Python** tilida **PyTorch, TensorFlow yoki JAX** orqali bajariladi.
- Siz PyTorch'da shunchaki `C = A + B` yoki `Y = X @ W` deb yozganingizda, PyTorch orqa fonda NVIDIA'ning dunyodagi eng kuchli muhandislari tomonidan yozib, mukammal darajada optimallashtirib qo'yilgan tayyor **CUDA kernellarini** avtomatik chaqiradi!
- Faqat eng ilg'or tadqiqotchilar yoki tizim muhandislari yangi, misli ko'rilmagan AI operatsiyasini (masalan, *FlashAttention*) yaratishda to'g'ridan-to'g'ri CUDA C++ yoki OpenAI'ning **Triton** (Python'ga o'xshash GPU kernel tili) vositasidan foydalanishadi.

![CUDA Kernel arxitekturasi: Thread, Block, Grid iyerarxiyasi va GPU ichki bajarilishi](../images/4-lesson/3-rasm%20cuda%20kernel.jpg)

---

## 4. CUDA kutubxonalari va AI freymvorklari

Zamonaviy AI dasturlari qavatma-qavat qurilgan "sendvich" (Software Stack) ga o'xshaydi. Har bir qavat pastdagi qavatning kuchidan foydalanadi:

```text
+-----------------------------------------------------------------+
|  Sizning kodingiz (Python: model.py, train.py)                  |
+-----------------------------------------------------------------+
|  AI Freymvorklari: PyTorch / TensorFlow / JAX                   |
+-----------------------------------------------------------------+
|  CUDA Kutubxonalari: cuBLAS | cuDNN | NCCL | TensorRT           |
+-----------------------------------------------------------------+
|  CUDA Platformasi: CUDA Runtime + NVIDIA GPU Driver             |
+-----------------------------------------------------------------+
|  Apparat ta'minoti (Hardware): NVIDIA GPU + VRAM + NVLink       |
+-----------------------------------------------------------------+
```

Keling, ushbu qavatlardagi eng mashhur **4 ta CUDA kutubxonasi** nima ish qilishini ko'rib chiqamiz. Ularning nomini AI ish e'lonlarida va PyTorch o'rnatish xatolarida juda ko'p uchratasiz!

### 1. cuBLAS (CUDA Basic Linear Algebra Subprograms)
- **Vazifasi:** Chiziqli algebra operatsiyalarini, ayniqsa **matritsalarni ko'paytirish (GEMM — General Matrix Multiply)** va vektor amallarini GPU'da maksimal tezlikda bajarish.
- **Nima uchun muhim?** 3-darsdan bilamizki, LLM va neyron tarmoqlardagi hisob-kitoblarning katta qismi matritsa ko'paytirishdan iborat. Siz PyTorch'da `torch.matmul(A, B)` chaqirganingizda, aslida orqa fonda aynan **cuBLAS** ishlaydi va GPU'dagi Tensor Core'larni $100\%$ quvvatda ishga soladi.

### 2. cuDNN (CUDA Deep Neural Network library)
- **Vazifasi:** Chuqur o'qitish (Deep Learning) uchun maxsus qurilish bloklarini (primitivlarni) tezlashtirish: **konvolyutsiyalar (CNN)**, pooling, aktivatsiya funksiyalari (ReLU, GELU), normalizatsiya (BatchNorm, LayerNorm) va zamonaviy **Attention** operatsiyalari.
- **Nima uchun muhim?** PyTorch va TensorFlow o'zi noldan konvolyutsiya algoritmini yozib o'tirmaydi — ular tayyor va nihoyatda tezkor **cuDNN** kutubxonasiga tayanadi.

### 3. NCCL (NVIDIA Collective Communications Library — "Nickel" deb o'qiladi)
- **Vazifasi:** **Bir nechta GPU o'rtasida** (bitta server ichida yoki yuzlab serverlar bo'ylab) ma'lumotlarni o'ta tezkor almashish operatsiyalarini bajarish.
- **Qanday amallar?** Masalan, *AllReduce* (barcha GPU'lardagi gradiyentlarni yig'ib, o'rtachasini topish va hamma GPU'ga qaytarib tarqatish), *AllGather*, *Broadcast*.
- **Nima uchun muhim?** Ko'p GPU'li taqsimlangan o'qitishda (Distributed Training) NCCL bo'lmasa, GPU'lar bir-biri bilan sekin gaplashib, barcha unumdorlik yo'qolardi. NCCL avtomatik ravishda NVLink, PCIe va InfiniBand yo'llaridan eng optimal marshrutni topib foydalanadi.

### 4. TensorRT
- **Vazifasi:** Allaqachon o'qitib bo'lingan AI modelini real hayotda ishlatish (**Inference**) uchun ekstremal darajada optimallashtirish va joylashtirish (deployment).
- **U nima qiladi?**
  - **Qatlamlarni birlashtirish (Layer Fusion):** Masalan, `Conv + Bias + ReLU` kabi 3 ta alohida GPU kernelini bitta yagona tez kernelga birlashtirib, VRAM'ga qatnash sonini kamaytiradi.
  - **Kvantlash (Quantization):** Modelni FP32/FP16 dan **FP8 / INT8 / INT4** ga aniq kalibrlash bilan o'tkazadi.
  - **Avtomatik tanlash (Kernel Auto-Tuning):** Aynan sizning GPU modelingiz (masalan, T4, L4, A100 yoki H100) uchun eng tez ishlaydigan hisoblash usulini sinab tanlaydi.
  - Natijada TensorRT model tezligini oddiy PyTorch inference'iga qaraganda ko'pincha **$2\times$ dan $6\times$ gacha** oshirib beradi!

### AI Freymvorklari: PyTorch, TensorFlow va JAX
- **PyTorch (Meta):** Bugungi kunda AI tadqiqotlari va ko'pchilik LLM ishlanmalarida eng ommabop freymvork. Python'ga juda tabiiy moslashgan, tushunish va xatolarni topish (debugging) oson.
- **TensorFlow (Google):** Katta korporativ tizimlarda, mobil qurilmalarda (TFLite) va ishlab chiqarishda (production) ko'p yillardan beri qo'llaniladigan kuchli ekotizim.
- **JAX (Google):** Ilmiy hisoblashlar, yuqori unumdorlikli tadqiqotlar va ulkan klasterlarda (ayniqsa TPU va yirik GPU klasterlarida) tobora ommalashayotgan, funksional uslubdagi tez freymvork.

**Muhim amaliy eslatma (Muhitni sozlash — Environment Setup):**
Ushbu freymvorklar GPU'dan foydalana olishi uchun uchta narsa bir-biriga mos bo'lishi shart:
1. Kompyuterda mos **NVIDIA GPU Driver** o'rnatilgan bo'lishi.
2. Freymvorkning **CUDA versiyasi** (masalan, `torch` + `cu121` yoki `cu124`) o'rnatilgan bo'lishi (ba'zan talabalar tasodifan faqat CPU versiyasini o'rnatib qo'yishadi).
3. GPU arxitekturasi shu CUDA versiyasini qo'llab-quvvatlashi.

![AI dasturiy steki, CUDA kutubxonalari (cuBLAS, cuDNN, NCCL, TensorRT) va freymvorklar hamkorligi](../images/4-lesson/4-rasm%20cuda%20and%20ai%20frameworks.jpg)

---

## 5. GPU Klasteri (GPU Cluster) nima?

Endi bitta kompyuterdan chiqib, katta Sun'iy Intellekt dunyosiga qadam qo'yamiz!

**GPU klasteri (GPU Cluster)** — bu yuqori tezlikdagi tarmoq orqali o'zaro ulangan va har birida bir yoki bir nechta GPU o'rnatilgan **kompyuterlar (server tugunlari — nodes) guruhidir**. Ular birgalikda bitta ulkan superkompyuter kabi ishlaydi.

### Nima uchun bitta kompyuter yetarli emas?
Tasavvur qiling, siz $70\text{B}$ (70 milliard parametrli) til modelini noldan o'qitmoqchisiz:
1. **Xotira (VRAM) cheklovi:** 3-darsdagi hisobimizni eslang: o'qitish paytida $1\text{B}$ parametr uchun vazn + gradiyent + optimizatorning o'zi $\approx 16 \text{ GB}$ VRAM oladi. Demak, $70\text{B}$ model uchun $70 \times 16 = 1\,120 \text{ GB}$ ($\approx 1.1 \text{ TB}$) VRAM kerak (aktivatsiyalarsiz!). Eng katta bitta GPU'da esa atigi $80\text{–}192 \text{ GB}$ VRAM bor. Model bitta GPU'ga ham, hatto bitta $8$-GPU'li serverga ham sig'maydi!
2. **Vaqt cheklovi:** Katta LLM'ni trillionlab tokenlarda o'qitish bitta eng kuchli GPU'da **yuzlab yil** vaqt olardi. $1\,024$ ta yoki $16\,000$ ta GPU'dan iborat klaster esa bu ishni bir necha hafta yoki oy ichida tugata oladi!

### GPU klasteri qanday qismlardan tashkil topadi?

Bitta zamonaviy GPU klasteri quyidagi **6 ta asosiy qismni** o'z ichiga oladi:
1. **Ko'plab server tugunlari (Multiple Server Nodes):** Har bir "node" — bu alohida kuchli server kompyuteri (masalan, klasterda $16$ ta, $128$ ta yoki $2\,000$ ta node bo'lishi mumkin).
2. **Har bir tugunda bir yoki bir nechta GPU:** Zamonaviy AI serverlarida odatda bitta node ichida **$8$ ta GPU** o'rnatiladi (masalan, NVIDIA DGX H100/B200 tizimlari).
3. **Kuchli CPU'lar va katta tizim RAM'i:** Har bir node'da odatda $2$ ta ko'p yadroli server CPU (masalan, $128+$ yadro) va **$1\text{–}2 \text{ TB}$ RAM** bo'ladi — maqsad, $8$ ta GPU'ga tinimsiz ma'lumot tayyorlab uzatib turish!
4. **Tezkor mahalliy NVMe SSD xotira:** Har bir serverda terabaytlab NVMe SSD'lar bo'lib, ular joriy o'qitish datasetlari va vaqtinchalik keshni juda tez o'qish uchun xizmat qiladi (qo'shimcha ravishda klasterda barcha node'lar uchun umumiy tarmoq xotirasi ham bo'ladi).
5. **O'ta tezkor tarmoq adapterlari (NIC) va kommutatorlar (Switches):** Serverlarni bir-biriga ulaydigan $400 \text{ Gbps}$ – $800 \text{ Gbps}$ tezlikdagi InfiniBand yoki Ethernet tarmoq uskunalari.
6. **Quvvat va sovutish infratuzilmasi:** Bitta $8$-GPU'li AI serverning o'zi **$10 \text{ kW}$** dan ortiq elektr yeydi (bu $5$ ta uy konditsioneri to'liq quvvatda ishlagandek!). Shuning uchun klasterlar ulkan elektr ta'minoti va suyuqlikli/havoli sanoat sovutish tizimlariga tayanadi.

---

## 6. Multi-GPU hisoblash (Multi-GPU Computing)

Bir nechta GPU'ni birgalikda ishlatishning amaliyotda **ikkita asosiy holati** mavjud. Muhandislar buni **Scale-Up** (bitta mashinani kuchaytirish) va **Scale-Out** (ko'p mashinalarni ulash) deb ham atashadi.

### 1-holat: Bitta serverda bir nechta GPU (Single-Node Multi-GPU / Scale-Up)
Bitta fizik server korpusi (ona platasi) ichiga $2, 4$ yoki $8$ ta GPU o'rnatiladi.
- **Aloqa qanday kechadi?** GPU'lar bir-biri bilan ona platadagi **PCIe** orqali yoki NVIDIA'ning maxsus to'g'ridan-to'g'ri ulanish magistrali — **NVLink / NVSwitch** orqali gaplashadi.
- **Xususiyati:** Masofa juda qisqa (bir necha santimetr), kechikish (latency) o'ta past, bandwidth nihoyatda ulkan!
- **Qachon yetarli?** O'rta hajmdagi modellarni (masalan, $7\text{B}$–$70\text{B}$) nozik sozlash (*fine-tuning*) yoki yuqori yuklamali inference uchun bitta $4$-GPU yoki $8$-GPU li server ko'pincha kifoya qiladi.

### 2-holat: Bir nechta serverlardagi GPU'lar (Multi-Node Multi-GPU / Scale-Out)
Agar sizga $16, 64, 1\,024$ yoki $10\,000$ ta GPU kerak bo'lsa, ularning hammasini bitta fizik korpusga sig'dirib bo'lmaydi. Ular o'nlab yoki minglab alohida serverlarga joylashtiriladi.
- **Aloqa qanday kechadi?** Turli serverlardagi GPU'lar bir-biri bilan **yuqori tezlikdagi tarmoq** (InfiniBand yoki data-markaz Ethernet'i) hamda maxsus **RDMA** (Remote Direct Memory Access — CPU'ni bezovta qilmasdan bir server GPU'sidan boshqa server GPU'siga to'g'ridan-to'g'ri ma'lumot uzatish) texnologiyasi orqali gaplashadi.
- **Xususiyati:** Tarmoq orqali aloqa bitta server ichidagi NVLink aloqasidan sekinroq va kechikishi kattaroq bo'ladi. Shuning uchun distributed training algoritmlari serverlararo aloqani iloji boricha kamaytirishga harakat qiladi.

### Qiyosiy jadval: Single-Node vs Multi-Node

| Xususiyat | Bitta serverda (Single-Node) | Ko'p serverlarda (Multi-Node) |
| :--- | :--- | :--- |
| **GPU'lar soni** | Odatda $2, 4$ yoki $8$ ta | $16$ tadan $100\,000+$ tagacha |
| **Asosiy aloqa yo'li** | PCIe yoki **NVLink / NVSwitch** | **InfiniBand** yoki tezkor **Ethernet** |
| **Aloqa tezligi** | Eng yuqori (NVLink'da $900+ \text{ GB/s}$) | Yuqori, lekin NVLink'dan pastroq |
| **Boshqarish qiyinligi** | Nisbatan sodda | Murakkab (tarmoq, nosozliklarga chidamlilik kerak) |
| **Eng mos vazifa** | O'rta modellarni o'qitish/fine-tuning, katta inference | Gigant LLM'larni noldan o'qitish (Pre-training) |

![GPU klasteri tuzilishi hamda Single-Node va Multi-Node (Scale-Up / Scale-Out) arxitekturalari](../images/4-lesson/5-rasm%20multi-gpu.jpg)

---

## 7. Taqsimlangan o'qitish tushunchalari (Distributed Training Concepts)

Xo'sh, qo'limizda $8$ ta yoki $64$ ta GPU bor. Endi bitta AI modelini o'qitish ishini bu GPU'lar o'rtasida qanday bo'lib beramiz?

Buning **4 ta asosiy strategiyasi** mavjud. Keling, ularning har birini juda sodda hayotiy o'xshatish bilan tushunib olaylik!

---

### 7.1. Data Parallelism (Ma'lumotlar parallelizmi)
**Sharti:** Butun model bitta GPU'ning VRAM'iga **sig'adi**, lekin ma'lumotlar to'plami (dataset) juda katta bo'lgani uchun o'qitishni tezlashtirmoqchimiz.

**Qanday ishlaydi?**
1. Har bir GPU'ga **butun modelning to'liq nusxasi** yuklanadi.
2. Katta kirish paketi (Global Batch, masalan $128$ ta rasm) teng bo'laklarga (Mini-Batch) bo'linadi:
   - GPU 0 $\rightarrow$ $1\text{–}32$-rasmlarni oladi.
   - GPU 1 $\rightarrow$ $33\text{–}64$-rasmlarni oladi.
   - GPU 2 $\rightarrow$ $65\text{–}96$-rasmlarni oladi.
   - GPU 3 $\rightarrow$ $97\text{–}128$-rasmlarni oladi.
3. Har bir GPU o'z rasmlari ustida mustaqil ravishda *Forward Pass* va *Backpropagation* bajarib, o'zining **gradiyentlarini** hisoblaydi.
4. **Sinxronizatsiya (AllReduce — NCCL orqali):** Barcha GPU'lar o'z gradiyentlarini o'zaro almashib, ularning **o'rtacha qiymatini** topadi.
5. Barcha GPU'lar aynan bir xil o'rtacha gradiyent bilan o'z model vaznlarini yangilaydi. Shunday qilib, keyingi qadam boshida hamma GPU'dagi modellar yana bir-biriga $100\%$ bir xil bo'ladi!

**Hayotiy o'xshatish:** $4$ ta talabaga **bir xil darslik** (model nusxasi) berilgan. Imtihon oldidan $400$ betlik savollar to'plamini (dataset) $100$ betdan bo'lib olishadi. Har biri o'z $100$ betini yechib, xulosalarini (gradiyentlarini) bir-biriga aytib, umumiy bilimlarini bir xil darajada yangilab borishadi.

*(PyTorch'da buni amalga oshiruvchi eng mashhur vosita — **DDP (DistributedDataParallel)**).*

---

### 7.2. Model Parallelism (Model parallelizmi)
**Sharti:** Model shu qadar ulkanki (masalan, $70\text{B}$ yoki $400\text{B}$), u **bitta GPU'ning VRAM'iga sig'maydi!** Data Parallelism bu yerda ishlamaydi, chunki bitta GPU'ga modelning to'liq nusxasini qo'yib bo'lmaydi.

**Qanday ishlaydi?**
Modelning o'zini bo'laklarga bo'lib, **har xil qismlarini har xil GPU'larga joylashtiramiz**. Model parallelizmi amaliyotda ikki asosiy shaklda qo'llaniladi: **Pipeline Parallelism** va **Tensor Parallelism**.

---

### 7.3. Pipeline Parallelism (Konveyer parallelizmi — Qatlamlarni bo'lish)
**Qanday ishlaydi?**
Neyron tarmoq ketma-ket keladigan qatlamlardan (layers) iborat (masalan, $80$ ta Transformer qatlami). Biz bu qatlamlarni **bosqichlarga (stages)** bo'lib, har bir bosqichni alohida GPU'ga beramiz:
- **GPU 0:** $1\text{–}20$-qatlamlar
- **GPU 1:** $21\text{–}40$-qatlamlar
- **GPU 2:** $41\text{–}60$-qatlamlar
- **GPU 3:** $61\text{–}80$-qatlamlar

Ma'lumot avval GPU 0 dan o'tadi $\rightarrow$ oraliq natija (aktivatsiya) GPU 1 ga uzatiladi $\rightarrow$ GPU 2 ga $\rightarrow$ GPU 3 ga boradi!

**Hayotiy o'xshatish:** Avtomobil zavodidagi **konveyer (assembly line)**. 1-ishchi kuzovni yig'adi, 2-ishchi dvigatelni qo'yadi, 3-ishchi bo'yaydi, 4-ishchi g'ildiraklarni o'rnatadi.

**Nozik jihati (Pipeline Bubble — Bo'sh kutish vaqti):**
Agar siz konveyerga bitta mashinani (bitta batch'ni) qo'ysangiz, 1-ishchi ishlayotganda 2, 3, 4-ishchilar bekor kutib turadi! Buning oldini olish uchun muhandislar batch'ni kichik **micro-batch**'larga bo'lib, konveyerga ketma-ket uzatib turishadi — 1-ishchi 2-mashinani yig'ayotganda, 2-ishchi allaqachon 1-mashinaga dvigatel qo'yayotgan bo'ladi.

---

### 7.4. Tensor Parallelism (Tenzor parallelizmi — Matritsalarni bo'lish)
**Qanday ishlaydi?**
Ba'zan hatto modelning **bitta qatlami ichidagi matritsa ko'paytirish** ham juda katta bo'ladi yoki biz barcha GPU'larning bir vaqtning o'zida bitta qatlam ustida baravar ishlashini xohlaymiz.
**Tensor Parallelism** alohida matritsa (tenzor) operatsiyalarini qismlarga (ustunlar yoki satrlar bo'yicha) bo'lib, bir nechta GPU'da **bir vaqtning o'zida** bajaradi va darhol natijalarni birlashtiradi.

Masalan, $Y = X \cdot W$ ko'paytmasida $W$ matritsasini ikki yarimta bo'lakka ($W = [W_1, W_2]$) ajratamiz:
- **GPU 0** faqat $Y_1 = X \cdot W_1$ ni hisoblaydi.
- **GPU 1** faqat $Y_2 = X \cdot W_2$ ni hisoblaydi.
- Keyin $Y = [Y_1, Y_2]$ birlashtiriladi!

**Hayotiy o'xshatish:** $4$ ta usta bitta ulkan rasmni bir vaqtning o'zida $4$ burchagidan turib baravar chizmoqda va har bir chiziqdan keyin bir-biri bilan moslab turishibdi.

**Kritik talab:** Tensor Parallelism har bir qatlam ichida juda tez-tez ma'lumot almashishni talab qiladi! Shuning uchun u deyarli har doim **bitta server ichidagi NVLink orqali ulangan GPU'lar** o'rtasida ishlatiladi (sekin tarmoq orqali ishlatsangiz, aloqa vaqti foydani yeb qo'yadi).

---

### Amaliyotda: 3D Parallelism!
Zamonaviy gigant AI modellarini (masalan, Llama-3 405B, GPT, Gemini) minglab GPU'larda o'qitganda, muhandislar bitta usul bilan cheklanib qolmaydi — ular uchalasini birlashtirib (**3D Parallelism**) ishlatishadi:
- **Server ichida (NVLink orqali):** *Tensor Parallelism*
- **Yaqin serverlar guruhi o'rtasida:** *Pipeline Parallelism*
- **Butun klaster bo'ylab (nusxalarni ko'paytirish):** *Data Parallelism* (yoki xotirani tejovchi zamonaviy **FSDP / ZeRO** usuli).

### Taqsimlangan o'qitish usullari qiyosiy jadvali

| Usul | Nimani bo'ladi? | Qachon ishlatiladi? | Aloqa (Communication) talabi |
| :--- | :--- | :--- | :--- |
| **Data Parallelism** | O'qitish ma'lumotlarini (Batch) | Model 1 ta GPU'ga sig'adi, tezlik kerak | Har qadam oxirida gradiyentlar (O'rtacha) |
| **Pipeline Parallelism** | Model qatlamlarini (Layers) | Model 1 ta GPU'ga sig'maydi | Faqat qo'shni bosqichlar orasida aktivatsiyalar (Past) |
| **Tensor Parallelism** | Bitta qatlam ichidagi matritsalarni | Gigant qatlamlar, maksimal tezlik kerak | Har bir qatlam ichida tinimsiz (**Juda yuqori — NVLink shart!**) |

![Taqsimlangan o'qitish strategiyalari: Data, Pipeline, Tensor va 3D Parallelism](../images/4-lesson/6-rasm%20distributed%20training.jpg)

---

## 8. GPU Interkonnektlari va Tarmoq texnologiyalari

Taqsimlangan hisoblashda eng muhim qoida shuki: **GPU'lar hisob-kitob qilayotganda pul ishlaydi; bir-biridan ma'lumot kutib o'tirganda esa shunchaki qimmat elektr energiyasini yoqib yotadi!**

Shuning uchun GPU'larni bir-biriga va serverlarni bir-biriga bog'laydigan **4 ta asosiy aloqa texnologiyasini** yaxshi bilishingiz kerak:

### 1. PCIe (Peripheral Component Interconnect Express)
- **Bu nima?** Ona platadagi standart, universal yuqori tezlikli ulanish shinasi. U GPU'larni, NVMe SSD'larni va tarmoq kartalarini CPU'ga ulaydi.
- **Tezligi (x16 uyasi uchun bir yo'nalishda):**
  - PCIe 3.0 x16: $\approx 16 \text{ GB/s}$
  - PCIe 4.0 x16: $\approx 32 \text{ GB/s}$
  - PCIe 5.0 x16: $\approx 64 \text{ GB/s}$
- **Cheklovi:** Bitta GPU uchun yaxshi, lekin $8$ ta GPU bir-biri bilan og'ir Tensor Parallelism qilmoqchi bo'lsa, PCIe yo'li torlik qilib qoladi (bottleneck).

### 2. NVLink (va NVSwitch)
- **Bu nima?** NVIDIA tomonidan maxsus ishlab chiqilgan, GPU'larni CPU va PCIe'ni chetlab o'tib **to'g'ridan-to'g'ri bir-biriga bog'laydigan** o'ta yuqori o'tkazuvchanlikli (high-bandwidth) interkonnekt texnologiyasi.
- **Tezligi:** PCIe'dan o'nlab barobar tez! Masalan:
  - NVIDIA H100 (4-avlod NVLink): har bir GPU uchun **$900 \text{ GB/s}$** (ikki tomonlama)!
  - NVIDIA Blackwell B200 (5-avlod NVLink): har bir GPU uchun **$1\,800 \text{ GB/s}$ ($1.8 \text{ TB/s}$!)**.
- **Xususiyati:** Faqat qo'llab-quvvatlaydigan (asosan data-markaz va professional) NVIDIA GPU'larida mavjud. Oddiy o'yin GPU'larida (masalan, RTX 4090/5090) NVLink odatda bo'lmaydi. **NVSwitch** esa bitta serverdagi barcha $8$ ta (yoki maxsus stoykalardagi $72$ ta) GPU'ni bir-biri bilan to'liq tezlikda bog'lab beruvchi maxsus chipdir.

### 3. InfiniBand
- **Bu nima?** Superkompyuterlar va yirik AI klasterlari uchun maxsus yaratilgan, o'ta yuqori unumdorlikka va nihoyatda **past kechikishga (ultra-low latency)** ega tarmoq texnologiyasi.
- **Tezligi:** Zamonaviy AI klasterlarida bitta port $400 \text{ Gbps}$ ($50 \text{ GB/s}$) yoki $800 \text{ Gbps}$ ($100 \text{ GB/s}$) tezlikda ishlaydi — ko'pincha bitta $8$-GPU'li serverda har bir GPU uchun alohida bittadan InfiniBand kartasi qo'yiladi!
- **Asosiy ustunligi:** **RDMA (Remote Direct Memory Access)** texnologiyasini mukammal qo'llab-quvvatlaydi, ya'ni ma'lumotlar tarmoq orqali deyarli yo'qotishsiz va CPU ishtirokisiz to'g'ridan-to'g'ri bir serverning VRAM'idan ikkinchi serverning VRAM'iga oqib o'tadi.

### 4. Ethernet
- **Bu nima?** Dunyodagi eng keng tarqalgan tarmoq texnologiyasi (uyingizdagi routerdan tortib katta ofislargacha).
- **Data-markaz versiyasi:** Uydagi $1 \text{ Gbps}$ Ethernet'ni AI data-markazidagi Ethernet bilan adashtirmang! Zamonaviy data-markazlarda **$100 \text{ Gbps}$, $400 \text{ Gbps}$ va $800 \text{ Gbps}$** tezlikdagi **RoCE (RDMA over Converged Ethernet)** va NVIDIA Spectrum-X kabi maxsus AI Ethernet tarmoqlari qo'llaniladi. U InfiniBand'ga jiddiy va ko'pincha arzonroq muqobil sifatida keng rivojlanmoqda.

### Aloqa texnologiyalari qiyosiy jadvali

| Texnologiya | Qayerda ishlatiladi? | Tezlik darajasi | Asosiy xususiyati |
| :--- | :--- | :--- | :--- |
| **PCIe** | Server ichida (CPU $\leftrightarrow$ GPU/SSD) | $\approx 32\text{–}64 \text{ GB/s}$ (Gen4/5 x16) | Universal standart, hamma kompyuterda bor |
| **NVLink** | Server/stoyka ichida (GPU $\leftrightarrow$ GPU) | $\approx 900\text{–}1\,800 \text{ GB/s}$ | Eng tezkor GPU-to-GPU magistral (tanlangan NVIDIA GPU'larda) |
| **InfiniBand** | Serverlar o'rtasida (Klaster) | $400\text{–}800 \text{ Gbps}$ ($50\text{–}100 \text{ GB/s}$) | Superkompyuter va yirik AI klasterlari uchun o'ta past latency |
| **Ethernet** | Serverlar o'rtasida (Tarmoq/Klaster) | $1 \text{ Gbps}$ dan $800 \text{ Gbps}$ gacha | Eng keng tarqalgan; data-markaz versiyalari AI uchun juda kuchli |

---

## 9. Masshtablash har doim ham chiziqli tezlashuv degani EMAS!

Ko'pchilik yangi boshlovchilar (va ba'zan rahbarlar ham!) shunday sodda hisob-kitob qilishadi:
> *"Agar AI modelini $1$ ta GPU'da o'qitish **$10 \text{ soat}$** vaqt olsa, demak $4$ ta GPU qo'ysak, roppa-rosa **$2.5 \text{ soat}$** da tugaydi ($10 / 4 = 2.5$)!"*

**Haqiqatda esa deyarli HECH QACHON bunday bo'lmaydi!** Amaliyotda $4$ ta GPU bilan o'sha ish $2.5 \text{ soat}$ emas, balki $3.0 \text{ soat}$, $3.5 \text{ soat}$, yomon sozlangan tizimda esa hatto $5 \text{ soat}$ vaqt olishi mumkin!

Buni kompyuter fanida **Sub-linear Scaling** (chiziqlidan past masshtablanish) deyiladi. Keling, buning **5 ta asosiy sababini** hayotiy o'xshatishlar bilan tushunib olamiz:

### 1. Aloqa xarajati (Communication Overhead)
$1$ ta GPU yolg'iz ishlaganda hech kim bilan gaplashishi va hech kimni kutishi shart emas — $100\%$ vaqtini hisob-kitobga sarflaydi.
$4$ ta yoki $64$ ta GPU ishlaganda esa ular har bir qadamda milliardlab gradiyent sonlarini bir-biriga yuborib, sinxronizatsiya qilishga vaqt sarflaydi.
- *O'xshatish:* $1$ ta dasturchi yolg'iz kod yozsa, majlis o'tkazmaydi. $10$ ta dasturchi bitta loyihada ishlasa, kuniga bir necha soat majlis, kod tekshirish va kelishish (communication overhead) ga ketadi.

### 2. Parallel qilib bo'lmaydigan ishlar (Amdahl qonuni)
Har bir dasturda faqat **ketma-ket (sequential)** bajarilishi shart bo'lgan qismlar bor: dasturni ishga tushirish, modelni diskdan yuklash, natijalarni logga yozish, checkpoint saqlash, baholash (evaluation) natijalarini jamlash.
Mashhur **Amdahl qonuni** shuni ko'rsatadi: agar dasturingizning atigi $20\%$ qismi parallel bo'lmaydigan (ketma-ket) ish bo'lsa, siz $4$ ta emas, hatto **$1\,000\,000$ ta GPU** qo'ysangiz ham, dasturni maksimal $5$ barobardan ortiq tezlashtira olmaysiz!
$$S_{\max} = \frac{1}{(1 - p) + \frac{p}{N}}$$
Bu yerda $p$ — parallel qilinadigan qism ulushi, $N$ — GPU'lar soni. Masalan, $p = 0.8$ ($80\%$ parallel, $20\%$ ketma-ket) va $N = 4$ bo'lsa:
$$S = \frac{1}{0.2 + \frac{0.8}{4}} = \frac{1}{0.2 + 0.2} = 2.5\times$$
Ya'ni $4$ ta GPU sizga $4\times$ emas, atigi **$2.5\times$** tezlashuv beradi ($10 \text{ soat} / 2.5 = 4 \text{ soat}$)!

### 3. Ma'lumot yuklash tor bo'g'izi (Data-Loading Bottlenecks)
Endi sizda $4$ barobar ko'p GPU bor — demak, SSD va CPU $4$ barobar tezroq rasm/matn o'qib, ularni qayta ishlab, RAM'dan GPU'larga yetkazib berishi kerak! Agar SSD sekin bo'lsa yoki CPU ma'lumot tayyorlashga ulgurmasa, barcha $4$ ta GPU $50\%$ vaqtini "och" holda ma'lumot kutib o'tkazadi.

### 4. Yuklamaning notekis taqsimlanishi (Uneven Workload Distribution / Straggler muammosi)
Tasavvur qiling, $4$ ta GPU har xil uzunlikdagi matnlarni qayta ishlayapti: 3 ta GPU qisqa matn olib $0.5 \text{ soniyada}$ tugatdi, 4-GPU esa juda uzun matn olib $1.2 \text{ soniya}$ ishladi (yoki 4-GPU biroz qizib *thermal throttling* bo'ldi). Sinxronizatsiya nuqtasida tez tugatgan $3$ ta GPU eng sekin GPU (**straggler**) tugatishini kutib bekor o'tirishga majbur bo'ladi!

### 5. GPU xotira cheklovlari va qo'shimcha xotira sarfi
Taqsimlangan o'qitishda aloqa buferlari (NCCL buffers) va sinxronizatsiya uchun qo'shimcha VRAM talab qilinadi. Ba'zan bu tufayli har bir GPU'dagi batch hajmini biroz kamaytirishga to'g'ri keladi, bu esa GPU'ning ichki samaradorligini pasaytirishi mumkin.

**Muhandislik xulosasi:** Yaxshi taqsimlangan hisoblash (Distributed Computing) — bu shunchaki ko'p GPU sotib olish emas, balki **hisoblash (computation), aloqa (communication) va ma'lumot harakati (data movement)** o'rtasida mukammal muvozanat topish san'atidir! (Masalan, aloqani hisob-kitob bilan ustma-ust tushirish — *overlapping communication with computation*).

![GPU interkonnektlari (PCIe, NVLink, InfiniBand, Ethernet) va chiziqlidan past masshtablanish sabablari](../images/4-lesson/7-rasm%20gpu%20interconnector.jpg)

---

## 10. Takrorlash va o'zini tekshirish (Quick Review)

4-darsdagi bilimlaringizni mustahkamlash uchun quyidagi 7 ta savolga avval matnga qaramasdan o'z so'zingiz bilan javob bering, so'ngra kalit javoblar bilan solishtiring.

### 1-savol: CUDA nima?
- **O'ylab ko'rish uchun:** Uni qaysi kompaniya yaratgan va u grafikadan tashqari nima imkoniyat beradi?
- **Kalit javob:** **CUDA (Compute Unified Device Architecture)** — bu NVIDIA'ning parallel hisoblash platformasi va dasturlash modeli bo'lib, u dasturchilarga qo'llab-quvvatlanadigan NVIDIA GPU'laridan nafaqat grafika, balki umumiy maqsadli parallel hisoblashlar (AI, chuqur o'qitish, ilmiy hisoblar) uchun foydalanish imkonini beradi.

### 2-savol: CUDA va GPU bitta narsami?
- **O'ylab ko'rish uchun:** Apparat (hardware) va dasturiy platforma (software/platform) farqini eslang.
- **Kalit javob:** **Yo'q.** **GPU** — bu fizik protsessor (hardware). **CUDA** esa o'sha NVIDIA GPU'sini boshqarish va unda hisob-kitob yuritish uchun yaratilgan dasturlash platformasi va modelidir. (Shuningdek, *CUDA Toolkit* — dasturchi vositalari to'plami, *CUDA cores* esa GPU chipi ichidagi fizik hisoblash yadrolaridir).

### 3-savol: CUDA kernel nima?
- **O'ylab ko'rish uchun:** U qayerda bajariladi va uni nechta oqim bajaradi?
- **Kalit javob:** **CUDA kernel** — bu CPU tomonidan ishga tushiriladigan, lekin bevosita **GPU'da bajariladigan funksiya**dir. Minglab yoki millionlab GPU oqimlari (threads) bir vaqtning o'zida aynan bitta kernelni turli ma'lumotlar ustida parallel bajaradi (oqimlar bloklarga, bloklar esa grid'ga tashkil qilinadi).

### 4-savol: NCCL ning vazifasi nima?
- **O'ylab ko'rish uchun:** Ko'p GPU'li tizimda ular bir-biri bilan qanday gaplashadi?
- **Kalit javob:** **NCCL (NVIDIA Collective Communications Library)** — bu bir nechta GPU o'rtasida (bitta server ichida yoki ko'p serverlar bo'ylab) yuqori tezlikda ma'lumot almashish va sinxronizatsiya operatsiyalarini (masalan, gradiyentlarni yig'ish — *AllReduce*) bajarish uchun yaratilgan kutubxonadir.

### 5-savol: GPU klasteri (GPU Cluster) nima?
- **O'ylab ko'rish uchun:** Bitta kompyuter va ko'p kompyuterlar tarmog'i farqi.
- **Kalit javob:** **GPU klasteri** — bu yuqori tezlikdagi tarmoq orqali o'zaro bog'langan va ichida GPU'lar o'rnatilgan bir nechta server kompyuterlari (tugunlar / nodes) guruhidir. U bitta kompyuter uchun juda katta yoki juda ko'p vaqt oladigan AI yuklamalarini birgalikda bajarish imkonini beradi.

### 6-savol: Data Parallelism va Model Parallelism ni tushuntiring.
- **O'ylab ko'rish uchun:** Qaysi birida model nusxalanadi, qaysi birida model bo'linadi?
- **Kalit javob:**
  - **Data Parallelism (Ma'lumotlar parallelizmi):** Har bir GPU'da modelning **to'liq nusxasi** turadi, lekin har bir GPU o'qitish ma'lumotlarining (batch'ning) **har xil qismini** qayta ishlaydi; keyin gradiyentlar birlashtirilib model yangilanadi.
  - **Model Parallelism (Model parallelizmi):** Model juda katta bo'lib bitta GPU'ga sig'maganda, **modelning o'zi bo'laklarga bo'linib**, turli qismlari turli GPU'larga joylashtiriladi (masalan, qatlamlar bo'yicha *Pipeline Parallelism* yoki matritsalar bo'yicha *Tensor Parallelism*).

### 7-savol: Nima uchun 4 ta GPU 1 ta GPU'dan roppa-rosa 4 barobar tezroq ishlamasligi mumkin?
- **O'ylab ko'rish uchun:** Aloqa, ketma-ket ishlar, disk/CPU tezligi va yuklama muvozanatini eslang.
- **Kalit javob:** Chunki bir nechta GPU qo'shilganda quyidagi yo'qotishlar paydo bo'ladi: 1) GPU'lar o'rtasida ma'lumot almashish va sinxronizatsiya xarajati (**communication overhead**); 2) dasturning parallel qilib bo'lmaydigan ketma-ket qismlari (Amdahl qonuni); 3) CPU/SSD ma'lumot yuklab berishga ulgurmay qolishi (**data-loading bottleneck**); 4) GPU'lar o'rtasida yuklamaning notekis taqsimlanishi (biri sekinlashib qolganlarini kutdirishi); 5) GPU xotira cheklovlari.

---

## 11. Amaliy kichik mashq (4-darsni mustahkamlash)

### Mashq A: Kompyuteringizda (yoki Google Colab'da) CUDA va PyTorch muhitini tekshiring
Agar o'zingizda NVIDIA GPU bo'lmasa, **Google Colab**'ga kiring (*Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU*) va quyidagi Python kodini ishga tushiring:

```python
import torch

print("PyTorch versiyasi:", torch.__version__)
print("CUDA mavjudmi?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("PyTorch yig'ilgan CUDA versiyasi:", torch.version.cuda)
    print("cuDNN mavjudmi?:", torch.backends.cudnn.is_available())
    print("cuDNN versiyasi:", torch.backends.cudnn.version())
    print("GPU soni:", torch.cuda.device_count())
    print("0-GPU nomi:", torch.cuda.get_device_name(0))
```

### Mashq B: CPU vs GPU va ma'lumot ko'chirish tezligini o'z ko'zingiz bilan ko'ring!
Google Colab (GPU rejimida) quyidagi qisqa tajribani o'tkazing:

```python
import time
import torch

size = 4096
# 1. CPU'da 4096 x 4096 matritsa ko'paytirish
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)

t0 = time.time()
c_cpu = a_cpu @ b_cpu
print(f"CPU vaqti: {time.time() - t0:.4f} soniya")

if torch.cuda.is_available():
    # 2. Ma'lumotni RAM'dan VRAM'ga ko'chirish vaqti
    t_transfer = time.time()
    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")
    torch.cuda.synchronize() # GPU ko'chirib bo'lishini kutamiz!
    print(f"RAM -> VRAM ko'chirish vaqti: {time.time() - t_transfer:.4f} soniya")

    # 3. GPU'da hisoblash vaqti (avval 1 marta qizdirib olamiz - warm-up)
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize()

    t1 = time.time()
    c_gpu = a_gpu @ b_gpu
    torch.cuda.synchronize() # GPU hisoblab bo'lishini aniq kutamiz!
    print(f"GPU hisoblash vaqti: {time.time() - t1:.4f} soniya")
```

*(Diqqat qiling: `torch.cuda.synchronize()` nima uchun kerak? Chunki CPU GPU'ga buyruq berib darhol keyingi qatorga o'tib ketadi — asinxron ishlaydi! Agar `synchronize()` qo'ymasangiz, siz GPU'ning hisoblash vaqtini emas, balki CPU'ning buyruq yuborish vaqtini o'lchab qo'yasiz!)*

### Mashq C: Arxitektor sinovi (Aqliy mashq)
Sizda bitta serverda **NVLink** bilan ulangan **$4$ ta $24 \text{ GB}$ VRAM'li GPU** (jami $96 \text{ GB}$ VRAM) bor.
1. **1-vazifa:** Siz o'qitmoqchi bo'lgan model o'qitish paytida jami **$12 \text{ GB}$ VRAM** talab qiladi, lekin dataset juda katta. Qaysi parallelizm usulini tanlaysiz?
2. **2-vazifa:** Siz o'qitmoqchi bo'lgan ulkan model jami **$60 \text{ GB}$ VRAM** talab qiladi (bitta $24 \text{ GB}$ GPU'ga sig'maydi). Qaysi parallelizm usulini tanlaysiz?

*(Javobni tekshirish: 1) **Data Parallelism (DDP)** — chunki model bitta GPU'ga bemalol sig'adi, har bir GPU'ga nusxa qo'yib ma'lumotni $4$ ga bo'lish eng samarali! 2) **Model Parallelism** — bitta serverda NVLink borligi sababli **Tensor Parallelism** yoki **Pipeline Parallelism** (yoki FSDP) dan foydalanish kerak!)*